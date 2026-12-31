# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Pinned-host-memory FP16 AllReduce for PCIe-only SM70 (Tesla V100) groups.

Target file: python/sglang/srt/distributed/device_communicators/tsuki_sm70_host_allreduce.py

On a single-node PCIe-only host (no NVLink, no GPU P2P) the P2P/NVLink
custom all-reduce disables itself for groups larger than two ranks, and
every tensor-parallel all-reduce falls back to NCCL's ring -- roughly
42-110 us of PCIe synchronization latency at decode sizes. This module
trades the fabric for host memory instead:

* Every rank opens (or creates) the same ``/dev/shm`` segment, sized for
  a ``K = 32``-slot ring of ``max_bytes`` (16 KiB default) per rank, and
  registers it with ``cudaHostRegister(Portable | Mapped)`` plus
  ``cudaHostGetDevicePointer``. All ranks map the same physical host
  pages, so no IPC handle exchange, P2P or NVLink is needed.
* One CUDA kernel (``tsuki_luna_host_allreduce_fp16_kernel``, compiled
  lazily with ``-arch=sm_70``) runs the whole exchange: each rank
  vector-stores its input (``uint4`` = 8 halfs) into its own slot region,
  publishes a volatile system flag, spins until every rank has published
  the same sequence number, then reads every rank's region, accumulates
  in FP32 and stores the FP16 result.
* A device-side ``d_seq`` counter per communicator sequences the ring, so
  the kernel carries no host-side state and stays 100% CUDA-graph capture
  & replay safe: capture records the kernel, replay just advances the
  counter. Single-stream contract: one communicator must never be
  replayed from two streams at the same time -- concurrent rounds would
  race on the sequence word and on the ring slot, so every ``all_reduce``
  call on a given instance has to come from one serialized stream.
* The flag wait is bounded: a lane that has not seen every peer flag
  within 30 seconds aborts the round and records the timeout in a
  host-visible error slot, so the host can raise instead of hanging.

The extension is compiled lazily and cached. When nvcc is missing, the
build fails, HIP is active, CUDA is unavailable, no visible device is
SM70, or ``SGLANG_DISABLE_TSUKI_SM70_HOST_AR`` is set, the loader returns
None and callers keep their NCCL fallback.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import logging
import mmap
import os
import shutil
import tempfile
import uuid
from typing import List, Optional, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

# Tsukinokan/luna family watermark on the JIT extension name and entry point.
_TSUKI_HOST_AR_EXT_NAME = "tsukinokan_sm70_host_allreduce"
_TSUKI_HOST_AR_EXT_FN = "tsuki_sm70_host_allreduce_fp16"

# Escape hatch: SGLANG_DISABLE_TSUKI_SM70_HOST_AR=1 keeps the host-memory
# path off entirely; callers then stay on their NCCL fallback.
_TSUKI_HOST_AR_DISABLE_ENV = "SGLANG_DISABLE_TSUKI_SM70_HOST_AR"

# The ring: K = 32 slots, each holding one max_bytes region per rank.
_TSUKI_SLOT_COUNT = 32
_TSUKI_SLOT_MASK = _TSUKI_SLOT_COUNT - 1
_TSUKI_MAX_WORLD_SIZE = 8
_TSUKI_SUPPORTED_WORLD_SIZES = (2, 4, 8)
# Measured crossover on same-NUMA 4x V100: host AR wins through 16 KiB,
# NCCL wins larger tensors. Allow an override for other PCIe/memory systems.
_TSUKI_DEFAULT_MAX_BYTES = 16384
_TSUKI_MAX_CONFIG_BYTES = 262144
_TSUKI_HOST_AR_MAX_BYTES_ENV = "SGLANG_TSUKI_SM70_HOST_AR_MAX_BYTES"


def tsuki_sm70_host_ar_max_bytes() -> int:
    value = os.environ.get(_TSUKI_HOST_AR_MAX_BYTES_ENV)
    if value is None:
        return _TSUKI_DEFAULT_MAX_BYTES
    try:
        n = int(value)
        if 16 <= n <= _TSUKI_MAX_CONFIG_BYTES and n % 16 == 0:
            return n
    except ValueError:
        pass
    logger.warning("Invalid %s=%r; using %d", _TSUKI_HOST_AR_MAX_BYTES_ENV,
                   value, _TSUKI_DEFAULT_MAX_BYTES)
    return _TSUKI_DEFAULT_MAX_BYTES

# The flag region precedes the data region inside the same registered
# segment: one uint32 per (slot, rank), indexed [slot * 8 + rank].
_TSUKI_FLAG_ENTRY_BYTES = 4
_TSUKI_FLAG_BYTES = _TSUKI_SLOT_COUNT * _TSUKI_MAX_WORLD_SIZE * _TSUKI_FLAG_ENTRY_BYTES

# Trailing error slot: two uint32 words (error code, timed-out peer mask)
# that the kernel writes on a spin timeout, so the host can raise instead
# of waiting on a flag that never arrives.
_TSUKI_ERROR_BYTES = 8

# cudaHostRegister wants page-aligned ends. mmap already returns a
# page-aligned base, so the registered size is rounded up to whole pages.
_TSUKI_PAGE_SIZE = 4096

_TSUKI_HOST_REGISTER_PORTABLE = 1
_TSUKI_HOST_REGISTER_MAPPED = 2

# The host entry point is declared once here and reused verbatim as the
# pybind forward declaration *and* as the CUDA definition, so the two sides
# can never drift apart (load_inline binds cpp_sources against cuda_sources).
_TSUKI_HOST_AR_CPP_SOURCES = (
    "void tsuki_sm70_host_allreduce_fp16("
    "torch::Tensor tsuki_inp, torch::Tensor tsuki_out, torch::Tensor tsuki_d_seq, "
    "int64_t tsuki_host_base, int64_t tsuki_rank, int64_t tsuki_world_size, "
    "int64_t tsuki_max_bytes);\n"
)

_TSUKI_HOST_AR_CUDA_SOURCES = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

// Tsukinokan/luna family watermark: every kernel, helper and constant
// below carries the tsuki/luna naming of the SM70 host-memory allreduce.

constexpr int kTsukiLunaSlotCount = 32;
constexpr uint32_t kTsukiLunaSlotMask = 31u;
constexpr int kTsukiLunaMaxWorldSize = 8;
constexpr int kTsukiLunaFlagBytes =
    kTsukiLunaSlotCount * kTsukiLunaMaxWorldSize * 4;
constexpr int kTsukiLunaThreads = 1024;
// Hard ceiling on one round's flag wait. 30s is far beyond any healthy
// TP skew; hitting it means a peer rank died or stopped calling.
constexpr uint64_t kTsukiLunaSpinTimeoutNs = 30000000000ull;

__device__ __forceinline__ uint64_t tsuki_luna_globaltimer_ns() {
  uint64_t tsuki_t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tsuki_t));
  return tsuki_t;
}

// One-block launch on purpose: every thread reads d_seq[0] before any
// thread writes it (the write sits behind __syncthreads()), so the
// sequence word cannot be observed mid-update without any timing
// assumption between concurrently resident blocks.
__global__ void tsuki_luna_host_allreduce_fp16_kernel(
    const uint4* __restrict__ tsuki_inp,
    uint4* __restrict__ tsuki_out,
    const char* __restrict__ tsuki_host_base,
    int* __restrict__ tsuki_d_seq,
    const int tsuki_rank,
    const int tsuki_world_size,
    const int tsuki_max_bytes,
    const int tsuki_num_uint4)
{
  // (1) Read the sequence word and derive this round's ring slot.
  const uint32_t tsuki_seq = static_cast<uint32_t>(tsuki_d_seq[0]) + 1u;
  const uint32_t tsuki_slot = tsuki_seq & kTsukiLunaSlotMask;

  char* tsuki_slot_base = const_cast<char*>(tsuki_host_base) + kTsukiLunaFlagBytes
      + static_cast<ptrdiff_t>(tsuki_slot) * tsuki_world_size * tsuki_max_bytes;
  uint4* tsuki_my_region = reinterpret_cast<uint4*>(
      tsuki_slot_base + static_cast<ptrdiff_t>(tsuki_rank) * tsuki_max_bytes);

  // (2) Vector-store this rank's input (uint4 = 8 halfs) into the mapped
  // host slot region.
  for (int tsuki_i = threadIdx.x; tsuki_i < tsuki_num_uint4; tsuki_i += blockDim.x) {
    tsuki_my_region[tsuki_i] = tsuki_inp[tsuki_i];
  }

  // (3) Writer-side memory ordering, canonical fence-before-barrier form:
  // every thread first pushes its OWN slot-region stores out to system
  // scope with __threadfence_system(), and only then do all threads cross
  // the block barrier. Because every data store is fenced BEFORE the
  // barrier, thread 0 can only publish the flag after every data store in
  // this block is system-visible -- a peer that observes the flag can
  // never observe stale slot data. (The previous barrier-then-fence order
  // let thread 0 publish while slower peers' stores were still in flight.)
  __threadfence_system();
  __syncthreads();

  // Volatile system-scope view of the flag region. The const char* base
  // goes through an explicit const_cast first, so the qualifier drop is
  // spelled out and nvcc stays warning-free (no implicit const removal).
  volatile uint32_t* tsuki_flags = reinterpret_cast<volatile uint32_t*>(
      const_cast<char*>(tsuki_host_base));

  // (4) Thread 0 advances the sequence word and publishes this rank's
  // volatile system flag. Every thread read d_seq[0] in step (1) before
  // the barrier above, so this single-threaded device-memory write can
  // never be observed mid-update. The trailing __threadfence_system()
  // pushes the flag store out to system scope before thread 0 proceeds.
  if (threadIdx.x == 0) {
    tsuki_d_seq[0] = static_cast<int>(tsuki_seq);
    tsuki_flags[tsuki_slot * kTsukiLunaMaxWorldSize + tsuki_rank] = tsuki_seq;
    __threadfence_system();
  }

  // (5) Lanes 0..world_size-1 spin on the volatile system read of each
  // rank's flag, bounded by a hard deadline; on expiry the round aborts
  // with a diagnosable error instead of spinning forever.
  //
  // Reader-side acquire semantics on SM70/Volta: the flags are read with
  // plain volatile (ld.volatile) loads rather than PTX ld.acquire.sys.
  // The acquire form exists on Volta and CUDA 12.8, but volatile +
  // explicit fences is the most conservative pattern that is unambiguously
  // correct on SM70 and free of toolchain-specific acquire-qualifier risk.
  // The __syncthreads() below keeps the block together after the spin, and
  // the __threadfence_system() after it acts as the acquire-side fence:
  // it orders every later data read after the flag reads, so the mapped
  // host data region can never be consumed stale.
  __shared__ uint32_t tsuki_timeout_mask;
  if (threadIdx.x == 0) {
    tsuki_timeout_mask = 0u;
  }
  __syncthreads();

  if (threadIdx.x < tsuki_world_size) {
    const int tsuki_peer = static_cast<int>(threadIdx.x);
    const uint64_t tsuki_deadline =
        tsuki_luna_globaltimer_ns() + kTsukiLunaSpinTimeoutNs;
    while (tsuki_flags[tsuki_slot * kTsukiLunaMaxWorldSize + tsuki_peer] != tsuki_seq) {
      if (tsuki_luna_globaltimer_ns() > tsuki_deadline) {
        atomicOr(&tsuki_timeout_mask, 1u << tsuki_peer);
        break;
      }
    }
  }
  __syncthreads();

  // Acquire-equivalent ordering point (see the comment above): a system
  // fence so the step-(6) data reads are guaranteed to observe the peer
  // stores that were published before the flags this block just read.
  __threadfence_system();

  if (tsuki_timeout_mask != 0u) {
    if (threadIdx.x == 0) {
      // Abort the round: record the timeout in the host-visible error slot
      // and leave the output untouched; the host raises on its next call.
      uint32_t* tsuki_error_slot = reinterpret_cast<uint32_t*>(
          const_cast<char*>(tsuki_host_base) + kTsukiLunaFlagBytes
              + static_cast<ptrdiff_t>(kTsukiLunaSlotCount) * tsuki_world_size
                    * tsuki_max_bytes);
      tsuki_error_slot[0] = 1u;  // error code: spin timeout
      tsuki_error_slot[1] = tsuki_timeout_mask;
      __threadfence_system();
    }
    return;
  }

  // (6) Read every rank's region of this slot, accumulate in FP32 and
  // store the FP16 result.
  for (int tsuki_i = threadIdx.x; tsuki_i < tsuki_num_uint4; tsuki_i += blockDim.x) {
    float tsuki_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int tsuki_peer = 0; tsuki_peer < tsuki_world_size; ++tsuki_peer) {
      const uint4* tsuki_peer_region = reinterpret_cast<const uint4*>(
          tsuki_slot_base + static_cast<ptrdiff_t>(tsuki_peer) * tsuki_max_bytes);
      const uint4 tsuki_value = tsuki_peer_region[tsuki_i];
      const __half* tsuki_halfs = reinterpret_cast<const __half*>(&tsuki_value);
      #pragma unroll
      for (int tsuki_j = 0; tsuki_j < 8; ++tsuki_j) {
        tsuki_acc[tsuki_j] += __half2float(tsuki_halfs[tsuki_j]);
      }
    }
    uint4 tsuki_result;
    __half* tsuki_result_halfs = reinterpret_cast<__half*>(&tsuki_result);
    #pragma unroll
    for (int tsuki_j = 0; tsuki_j < 8; ++tsuki_j) {
      tsuki_result_halfs[tsuki_j] = __float2half(tsuki_acc[tsuki_j]);
    }
    tsuki_out[tsuki_i] = tsuki_result;
  }
}

}  // namespace

void tsuki_sm70_host_allreduce_fp16(
    torch::Tensor tsuki_inp,
    torch::Tensor tsuki_out,
    torch::Tensor tsuki_d_seq,
    int64_t tsuki_host_base,
    int64_t tsuki_rank,
    int64_t tsuki_world_size,
    int64_t tsuki_max_bytes)
{
  const c10::cuda::CUDAGuard tsuki_device_guard(tsuki_inp.device());
  const int tsuki_num_uint4 = static_cast<int>(tsuki_inp.numel() / 8);
  if (tsuki_num_uint4 <= 0) {
    return;
  }
  tsuki_luna_host_allreduce_fp16_kernel<<<1, kTsukiLunaThreads, 0,
      at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(tsuki_inp.data_ptr()),
      reinterpret_cast<uint4*>(tsuki_out.data_ptr()),
      reinterpret_cast<const char*>(tsuki_host_base),
      reinterpret_cast<int*>(tsuki_d_seq.data_ptr()),
      static_cast<int>(tsuki_rank),
      static_cast<int>(tsuki_world_size),
      static_cast<int>(tsuki_max_bytes),
      tsuki_num_uint4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def _tsuki_host_ar_env_disabled() -> bool:
    """True when SGLANG_DISABLE_TSUKI_SM70_HOST_AR opts the path out."""
    tsuki_value = os.environ.get(_TSUKI_HOST_AR_DISABLE_ENV, "").strip().lower()
    return tsuki_value in ("1", "true", "yes", "on")


@functools.lru_cache(maxsize=1)
def _tsuki_host_ar_nvcc_available() -> bool:
    """True when an nvcc binary is on PATH. Cached; never raises."""
    return shutil.which("nvcc") is not None


@functools.lru_cache(maxsize=8)
def _tsuki_host_ar_is_sm70_device_index(index: int) -> bool:
    """True when CUDA device *index* reports compute capability 7.0 (V100)."""
    try:
        tsuki_major, tsuki_minor = torch.cuda.get_device_capability(index)
    except Exception:
        return False
    return tsuki_major == 7 and tsuki_minor == 0


def _tsuki_host_ar_stream_capturing() -> bool:
    """True while a CUDA Graph capture is in progress on the current stream."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


# Module-global handle set only on a successful build. It lets the hot path
# skip even calling into the cached builder while a CUDA Graph is capturing
# (compiling inside a capture would poison it). None = not built (yet).
_tsuki_host_ar_loaded_ext = None


@contextlib.contextmanager
def _tsuki_sm70_jit_build_lock(ext_name: str):
    """Serialize cold JIT builds across TP worker processes on POSIX."""
    try:
        import fcntl
    except ImportError:
        yield
        return

    tsuki_lock_path = os.path.join(tempfile.gettempdir(), f".{ext_name}.lock")
    with open(tsuki_lock_path, "a+") as tsuki_lock_fh:
        fcntl.flock(tsuki_lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(tsuki_lock_fh.fileno(), fcntl.LOCK_UN)


def _tsuki_host_ar_build_ext():
    """Compile (once) and return the host-memory allreduce extension, or None.

    None is returned -- never an exception -- when the escape-hatch env var
    is set, nvcc is missing, the build fails, HIP is active, CUDA is
    unavailable, or no visible device is SM70, so every caller keeps its
    NCCL fallback unchanged.
    """
    global _tsuki_host_ar_loaded_ext
    if _tsuki_host_ar_loaded_ext is not None:
        return _tsuki_host_ar_loaded_ext
    if _tsuki_host_ar_env_disabled():
        return None
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if not _tsuki_host_ar_nvcc_available():
        return None
    try:
        tsuki_device_index = torch.cuda.current_device()
    except Exception:
        return None
    if not _tsuki_host_ar_is_sm70_device_index(tsuki_device_index):
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with _tsuki_sm70_jit_build_lock(_TSUKI_HOST_AR_EXT_NAME):
            tsuki_ext = load_inline(
                name=_TSUKI_HOST_AR_EXT_NAME,
                cpp_sources=_TSUKI_HOST_AR_CPP_SOURCES,
                cuda_sources=_TSUKI_HOST_AR_CUDA_SOURCES,
                functions=[_TSUKI_HOST_AR_EXT_FN],
                # Omit explicit -std=c++XX so load_inline inherits PyTorch's
                # ABI-matching C++ standard (PyTorch/ATen on CUDA 12.8 requires
                # C++20; older PyTorch 2.x defaults to C++17).
                extra_cuda_cflags=["-O3", "-arch=sm_70"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "tsuki SM70 host allreduce build failed; falling back to NCCL: %s", exc
        )
        return None
    _tsuki_host_ar_loaded_ext = tsuki_ext
    return tsuki_ext


def _ext_or_none():
    """Cached extension handle, or None while a capture is in flight."""
    if _tsuki_host_ar_loaded_ext is not None:
        return _tsuki_host_ar_loaded_ext
    if _tsuki_host_ar_stream_capturing():
        # Never start (or resume) a build inside a graph capture; the caller
        # just keeps its fallback path for this capture.
        return None
    return _tsuki_host_ar_build_ext()


def _tsuki_host_ar_cudart():
    """Load libcudart and declare the host-register entry points we need."""
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        find_loaded_library,
    )

    tsuki_candidates: List[Optional[str]] = [find_loaded_library("libcudart")]
    tsuki_candidates += ["libcudart.so.12", "libcudart.so.11.0", "libcudart.so"]
    tsuki_last_error: Optional[BaseException] = None
    for tsuki_lib_name in tsuki_candidates:
        if not tsuki_lib_name:
            continue
        try:
            tsuki_lib = ctypes.CDLL(tsuki_lib_name)
        except OSError as tsuki_error:
            tsuki_last_error = tsuki_error
            continue
        tsuki_lib.cudaHostRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        tsuki_lib.cudaHostRegister.restype = ctypes.c_int
        tsuki_lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        tsuki_lib.cudaHostUnregister.restype = ctypes.c_int
        tsuki_lib.cudaHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        tsuki_lib.cudaHostGetDevicePointer.restype = ctypes.c_int
        return tsuki_lib
    raise RuntimeError(f"cannot load libcudart: {tsuki_last_error}")


def _tsuki_ceil_page(size: int) -> int:
    return ((size + _TSUKI_PAGE_SIZE - 1) // _TSUKI_PAGE_SIZE) * _TSUKI_PAGE_SIZE


def _tsuki_normalize_device(device: Union[int, str, torch.device]) -> torch.device:
    """Resolve any device reference to a concrete ``cuda:N`` torch.device."""
    if isinstance(device, int):
        tsuki_device = torch.device(f"cuda:{device}")
    elif isinstance(device, str):
        tsuki_device = torch.device(device)
    else:
        tsuki_device = device
    if not isinstance(tsuki_device, torch.device) or tsuki_device.type != "cuda":
        raise ValueError(
            f"tsuki SM70 host allreduce requires a CUDA device, got {device!r}"
        )
    if tsuki_device.index is None:
        tsuki_device = torch.device(f"cuda:{torch.cuda.current_device()}")
    return tsuki_device


class TsukiSm70HostAllreduce:
    """Pinned-host-memory FP16 allreduce for PCIe-only SM70 groups.

    All ranks share one ``/dev/shm`` segment registered with
    ``cudaHostRegister(Portable | Mapped)``; the single-block kernel
    exchanges the data through that host memory with volatile system
    flags, so the path needs no P2P, no NVLink and no IPC handle exchange.
    The device-side ``d_seq`` counter makes the ring CUDA-graph safe.

    :meth:`all_reduce` returns ``None`` for inputs the kernel cannot serve
    -- wrong dtype, non-contiguous, unaligned, empty or larger than
    ``max_bytes`` -- so callers can fall back to NCCL. A round that times
    out waiting for a peer raises ``RuntimeError`` instead of hanging.

    Single-stream contract: the device-side ``d_seq`` word is advanced by
    the kernel itself, so one instance must never be called from two
    streams concurrently (no concurrent multi-stream replay on the same
    communicator). Serialize every ``all_reduce`` on a single stream.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: Union[int, str, torch.device],
        max_bytes: int = _TSUKI_DEFAULT_MAX_BYTES,
    ) -> None:
        self._tsuki_group = group
        self._tsuki_device = _tsuki_normalize_device(device)
        self._tsuki_rank = dist.get_rank(group=group)
        self._tsuki_world_size = dist.get_world_size(group=group)
        if self._tsuki_world_size not in _TSUKI_SUPPORTED_WORLD_SIZES:
            raise ValueError(
                "tsuki SM70 host allreduce supports world sizes "
                f"{_TSUKI_SUPPORTED_WORLD_SIZES}, got {self._tsuki_world_size}"
            )
        if max_bytes <= 0 or max_bytes % 16 != 0:
            raise ValueError(
                f"max_bytes must be a positive multiple of 16, got {max_bytes}"
            )
        self._tsuki_max_bytes = max_bytes

        # Two-phase initialization. Phase 1 performs only rank-local work
        # and then reaches a group-wide consensus. Phase 2 is entered only
        # when every rank passed phase 1, so the path broadcast and the
        # second consensus have an identical collective sequence on all
        # ranks. Rank-local failures are recorded rather than raised at
        # their origin: every rank must still reach the next consensus.
        self._tsuki_ext = None
        self._tsuki_cudart = None
        self._tsuki_shm_path: Optional[str] = None
        self._tsuki_shm_fd: Optional[int] = None
        self._tsuki_shm_map: Optional[mmap.mmap] = None
        self._tsuki_host_ptr: Optional[int] = None
        self._tsuki_device_ptr: Optional[int] = None
        self._tsuki_d_seq: Optional[torch.Tensor] = None
        self._tsuki_closed = False
        self._tsuki_init_error: Optional[BaseException] = None

        # Phase 1: local allocation / extension / CUDA runtime setup, with
        # no collective that a disabled rank could skip.
        try:
            self._tsuki_d_seq = torch.zeros(
                1, dtype=torch.int32, device=self._tsuki_device
            )
            self._tsuki_ext = _ext_or_none()
            if self._tsuki_ext is None:
                raise RuntimeError(
                    "tsuki SM70 host allreduce extension unavailable "
                    "(nvcc / SM70 device / JIT build / "
                    f"{_TSUKI_HOST_AR_DISABLE_ENV} escape hatch)"
                )
            self._tsuki_cudart = _tsuki_host_ar_cudart()
        except Exception as e:
            self._tsuki_init_error = e
            self._tsuki_release_resources(unlink=False)

        # Phase 1 consensus. This is unconditional: every rank reaches it
        # regardless of its local outcome. If the collective itself fails,
        # release local resources before propagating.
        try:
            tsuki_phase1_ok = self._tsuki_consensus_init_ok()
        except Exception:
            self._tsuki_release_resources(unlink=(self._tsuki_rank == 0))
            raise
        if not tsuki_phase1_ok:
            self._tsuki_release_resources(unlink=(self._tsuki_rank == 0))
            tsuki_local_detail = (
                str(self._tsuki_init_error)
                if self._tsuki_init_error is not None
                else "unknown"
            )
            raise RuntimeError(
                "tsuki SM70 host allreduce initialization aborted: at least "
                "one rank in the group failed phase 1 local init (this rank "
                f"{self._tsuki_rank} local detail: {tsuki_local_detail}); "
                "the group keeps the NCCL fallback"
            ) from self._tsuki_init_error

        # Phase 2: only now may all ranks jointly enter the collective
        # path broadcast. A local open/map/register failure is recorded and
        # resources released, but every rank still reaches consensus 2.
        if self._tsuki_init_error is None:
            try:
                self._tsuki_open_shared_region()
                self._tsuki_register_host_memory()
            except Exception as e:
                self._tsuki_init_error = e
                self._tsuki_release_resources(unlink=False)

        try:
            tsuki_phase2_ok = self._tsuki_consensus_init_ok()
        except Exception:
            self._tsuki_release_resources(unlink=(self._tsuki_rank == 0))
            raise
        if not tsuki_phase2_ok:
            self._tsuki_release_resources(unlink=(self._tsuki_rank == 0))
            tsuki_local_detail = (
                str(self._tsuki_init_error)
                if self._tsuki_init_error is not None
                else "unknown"
            )
            raise RuntimeError(
                "tsuki SM70 host allreduce initialization aborted: at least "
                "one rank in the group failed phase 2 shared-memory init "
                f"(this rank {self._tsuki_rank} local detail: {tsuki_local_detail}); "
                "the group keeps the NCCL fallback"
            ) from self._tsuki_init_error

        # Success: phase 2 consensus doubles as the init barrier. Rank 0
        # unlinks the directory entry now; open fds/mappings keep pages
        # alive until close().
        if self._tsuki_rank == 0 and self._tsuki_shm_path:
            try:
                os.unlink(self._tsuki_shm_path)
            except OSError:
                pass

    # -- properties used by the CustomAllreduce integration ----------------

    @property
    def device(self) -> torch.device:
        return self._tsuki_device

    @property
    def max_bytes(self) -> int:
        return self._tsuki_max_bytes

    @property
    def world_size(self) -> int:
        return self._tsuki_world_size

    # -- shared-memory lifecycle -------------------------------------------

    def _tsuki_total_bytes(self) -> int:
        return (
            _TSUKI_FLAG_BYTES
            + _TSUKI_SLOT_COUNT * self._tsuki_world_size * self._tsuki_max_bytes
            + _TSUKI_ERROR_BYTES
        )

    def _tsuki_open_shared_region(self) -> None:
        """Create/open the shared segment every rank maps identically.

        Rank 0 attempts creation BEFORE the path broadcast, so a local
        creation failure is known before any peer blocks on the
        broadcast; the failure then rides the init consensus instead of
        stranding the peers.
        """
        tsuki_total = self._tsuki_total_bytes()
        tsuki_names: List[Optional[str]] = [None]
        tsuki_create_error: Optional[BaseException] = None
        if self._tsuki_rank == 0:
            tsuki_shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
            tsuki_path = os.path.join(
                tsuki_shm_dir,
                f"tsuki_luna_host_ar_{os.getpid()}_{uuid.uuid4().hex[:12]}",
            )
            # Record the path first so cleanup can unlink it even if a
            # later setup step fails.
            self._tsuki_shm_path = tsuki_path
            try:
                tsuki_fd = os.open(tsuki_path, os.O_CREAT | os.O_RDWR, 0o600)
            except Exception as e:
                tsuki_create_error = e
            else:
                try:
                    os.ftruncate(tsuki_fd, tsuki_total)
                except Exception as e:
                    os.close(tsuki_fd)
                    tsuki_create_error = e
                else:
                    tsuki_names[0] = tsuki_path
        # The broadcast always runs, even when rank 0 failed to create the
        # file: a failed rank 0 still participates, so peers never block on
        # a broadcast whose source never calls it.
        tsuki_src_rank = dist.get_process_group_ranks(self._tsuki_group)[0]
        dist.broadcast_object_list(tsuki_names, src=tsuki_src_rank, group=self._tsuki_group)
        tsuki_path = tsuki_names[0]
        if tsuki_create_error is not None or not tsuki_path:
            raise RuntimeError(
                "rank 0 could not create the shared memory segment"
                + (f": {tsuki_create_error}" if tsuki_create_error else "")
            )
        self._tsuki_shm_path = tsuki_path
        self._tsuki_shm_fd = os.open(tsuki_path, os.O_RDWR)
        try:
            self._tsuki_shm_map = mmap.mmap(self._tsuki_shm_fd, tsuki_total)
        except Exception:
            os.close(self._tsuki_shm_fd)
            self._tsuki_shm_fd = None
            raise
        # Freshly created tmpfs pages already read as zero; the explicit
        # memset keeps the flag invariant deterministic for reused files.
        try:
            tsuki_view = (ctypes.c_char * tsuki_total).from_buffer(self._tsuki_shm_map)
            ctypes.memset(tsuki_view, 0, tsuki_total)
        except Exception:
            pass

    def _tsuki_register_host_memory(self) -> None:
        """Pin + map the shared segment on this rank.

        The old barrier + rank-0 unlink moved out of here: the init
        consensus collective in __init__ is the group-wide barrier, and
        the unlink decision (success vs. unified abort) is made there.
        """
        tsuki_cudart = self._tsuki_cudart
        tsuki_total = self._tsuki_total_bytes()
        tsuki_total_padded = _tsuki_ceil_page(tsuki_total)
        tsuki_host_arr = (ctypes.c_char * 1).from_buffer(self._tsuki_shm_map)
        tsuki_host_ptr = ctypes.addressof(tsuki_host_arr)

        tsuki_err = tsuki_cudart.cudaHostRegister(
            ctypes.c_void_p(tsuki_host_ptr),
            ctypes.c_size_t(tsuki_total_padded),
            ctypes.c_uint(
                _TSUKI_HOST_REGISTER_PORTABLE | _TSUKI_HOST_REGISTER_MAPPED
            ),
        )
        if tsuki_err != 0:
            raise RuntimeError(f"cudaHostRegister failed with error {tsuki_err}")
        try:
            tsuki_device_ptr = ctypes.c_void_p()
            tsuki_err = tsuki_cudart.cudaHostGetDevicePointer(
                ctypes.byref(tsuki_device_ptr),
                ctypes.c_void_p(tsuki_host_ptr),
                ctypes.c_uint(0),
            )
            if tsuki_err != 0 or not tsuki_device_ptr.value:
                raise RuntimeError(
                    f"cudaHostGetDevicePointer failed with error {tsuki_err}"
                )
        except Exception:
            tsuki_cudart.cudaHostUnregister(ctypes.c_void_p(tsuki_host_ptr))
            raise
        self._tsuki_host_ptr = tsuki_host_ptr
        self._tsuki_device_ptr = tsuki_device_ptr.value

    def _tsuki_consensus_init_ok(self) -> bool:
        """MIN reduction of local init_ok across the whole group.

        Every rank calls this exactly once -- whether its local init
        succeeded or failed -- so the collective always completes and no
        rank is ever stranded. The reduction rides the group's own
        backend: a CPU int32 tensor for CPU-backend groups (e.g. Gloo),
        a device int32 tensor for NCCL groups. If the collective itself
        fails, the exception propagates and init fails for the group.
        """
        tsuki_local_ok = 1 if self._tsuki_init_error is None else 0
        tsuki_flag = torch.tensor([tsuki_local_ok], dtype=torch.int32)
        try:
            tsuki_backend = dist.get_backend(group=self._tsuki_group)
        except Exception:
            tsuki_backend = ""
        if tsuki_backend.startswith("nccl"):
            # NCCL collectives require a CUDA tensor on the group device.
            tsuki_flag = tsuki_flag.to(self._tsuki_device)
        dist.all_reduce(tsuki_flag, op=dist.ReduceOp.MIN, group=self._tsuki_group)
        return bool(tsuki_flag.item())

    def _tsuki_release_resources(self, unlink: bool) -> None:
        """Best-effort teardown of whatever this rank opened (idempotent).

        unlink=False keeps the shared file on disk so peers that are
        still opening it are not stranded; the file is removed jointly
        once the group consensus is known (rank 0 unlinks after a
        successful init, or after a unified abort).
        """
        self._tsuki_closed = True
        try:
            if self._tsuki_host_ptr is not None and self._tsuki_cudart is not None:
                self._tsuki_cudart.cudaHostUnregister(
                    ctypes.c_void_p(self._tsuki_host_ptr)
                )
        except Exception:
            pass
        self._tsuki_host_ptr = None
        self._tsuki_device_ptr = None
        try:
            if self._tsuki_shm_map is not None:
                self._tsuki_shm_map.close()
        except Exception:
            pass
        self._tsuki_shm_map = None
        try:
            if self._tsuki_shm_fd is not None:
                os.close(self._tsuki_shm_fd)
        except Exception:
            pass
        self._tsuki_shm_fd = None
        if unlink and self._tsuki_shm_path is not None:
            try:
                os.unlink(self._tsuki_shm_path)
            except OSError:
                pass
        self._tsuki_shm_path = None

    # -- spin-timeout error reporting ---------------------------------------

    def _tsuki_error_slot_offset(self) -> int:
        # Must match the kernel: flags, then per-rank slot regions, then
        # the two-word error slot at the very end of the segment.
        return (
            _TSUKI_FLAG_BYTES
            + _TSUKI_SLOT_COUNT * self._tsuki_world_size * self._tsuki_max_bytes
        )

    def _tsuki_read_error_slot(self) -> Tuple[int, int]:
        """(error code, timed-out peer mask); (0, 0) when unavailable."""
        if self._tsuki_closed or self._tsuki_shm_map is None:
            return (0, 0)
        try:
            tsuki_view = (ctypes.c_uint32 * 2).from_buffer(
                self._tsuki_shm_map, self._tsuki_error_slot_offset()
            )
            return (int(tsuki_view[0]), int(tsuki_view[1]))
        except Exception:
            return (0, 0)

    def _tsuki_check_error_slot(self) -> None:
        """Raise RuntimeError if an earlier round timed out waiting for a peer."""
        tsuki_code, tsuki_mask = self._tsuki_read_error_slot()
        if tsuki_code == 0:
            return
        tsuki_peers = [
            i for i in range(self._tsuki_world_size) if (tsuki_mask >> i) & 1
        ]
        raise RuntimeError(
            f"tsuki SM70 host allreduce: rank {self._tsuki_rank} spin "
            f"timeout waiting for peers {tsuki_peers}; a peer rank has "
            "stopped calling the host-memory allreduce"
        )

    # -- the allreduce itself ----------------------------------------------

    def all_reduce(self, inp: torch.Tensor) -> Optional[torch.Tensor]:
        """All-reduce *inp*, or None when this input is not servable.

        Single-stream contract: the kernel advances the device-side
        ``d_seq`` word itself, so this instance must never be called from
        two streams concurrently (no concurrent multi-stream replay on
        one communicator). Serialize every call on a single stream.

        Raises RuntimeError if an earlier round timed out waiting for a peer.
        The error slot is sticky: the timed-out round's output is
        undefined, and the error is raised again on the next call to
        this instance.
        """
        if self._tsuki_closed or self._tsuki_ext is None:
            return None
        # Surface a peer spin timeout from an earlier round before queuing
        # another kernel into a stream that may already be wedged.
        self._tsuki_check_error_slot()
        if inp.dtype != torch.float16 or not inp.is_contiguous():
            return None
        if not inp.is_cuda or inp.device != self._tsuki_device:
            return None
        tsuki_num_bytes = inp.numel() * inp.element_size()
        if tsuki_num_bytes <= 0 or tsuki_num_bytes > self._tsuki_max_bytes:
            return None
        if tsuki_num_bytes % 16 != 0 or inp.data_ptr() % 16 != 0:
            return None
        tsuki_out = torch.empty_like(inp)
        self._tsuki_ext.tsuki_sm70_host_allreduce_fp16(
            inp,
            tsuki_out,
            self._tsuki_d_seq,
            self._tsuki_device_ptr,
            self._tsuki_rank,
            self._tsuki_world_size,
            self._tsuki_max_bytes,
        )
        return tsuki_out

    # -- teardown -----------------------------------------------------------

    def close(self) -> None:
        """Unregister, unmap and unlink the shared segment (idempotent)."""
        if self._tsuki_closed:
            return
        tsuki_code, tsuki_mask = self._tsuki_read_error_slot()
        if tsuki_code != 0:
            logger.warning(
                "[AR] Tsuki SM70 host allreduce closing with a pending spin "
                "timeout (error code %d, peers mask %d)",
                tsuki_code,
                tsuki_mask,
            )
        self._tsuki_release_resources(unlink=True)


def _tsuki_warmup_host_allreduce(tsuki_ext) -> None:
    """One tiny single-rank launch so capture never hits lazy module load.

    Runs outside CUDA graph capture only: a world-size-1 launch exercises
    the kernel's store/fence/flag/spin/read/store phases on registered
    host memory without needing any peer rank.
    """
    tsuki_device = torch.device("cuda", torch.cuda.current_device())
    tsuki_max_bytes = 256
    # Cover the kernel's error slot too: it sits after the full 32-slot
    # data region (FLAG_BYTES + SLOT_COUNT * max_bytes).
    tsuki_total = _tsuki_ceil_page(
        _TSUKI_FLAG_BYTES + _TSUKI_SLOT_COUNT * tsuki_max_bytes + _TSUKI_ERROR_BYTES
    )
    tsuki_host = torch.empty(tsuki_total, dtype=torch.uint8, device="cpu", pin_memory=True)
    tsuki_host_ptr = tsuki_host.data_ptr()
    tsuki_device_ptr = tsuki_host_ptr
    try:
        tsuki_cudart = _tsuki_host_ar_cudart()
        tsuki_dev_ptr = ctypes.c_void_p()
        if (
            tsuki_cudart.cudaHostGetDevicePointer(
                ctypes.byref(tsuki_dev_ptr),
                ctypes.c_void_p(tsuki_host_ptr),
                ctypes.c_uint(0),
            )
            == 0
            and tsuki_dev_ptr.value
        ):
            tsuki_device_ptr = tsuki_dev_ptr.value
    except Exception:
        pass
    tsuki_inp = torch.zeros(64, dtype=torch.float16, device=tsuki_device)
    tsuki_out = torch.empty_like(tsuki_inp)
    tsuki_d_seq = torch.zeros(1, dtype=torch.int32, device=tsuki_device)
    tsuki_ext.tsuki_sm70_host_allreduce_fp16(
        tsuki_inp,
        tsuki_out,
        tsuki_d_seq,
        tsuki_device_ptr,
        0,
        1,
        tsuki_max_bytes,
    )
    torch.cuda.synchronize(tsuki_device)
    if not torch.equal(tsuki_out, tsuki_inp):
        raise RuntimeError("tsuki SM70 host allreduce warmup produced a mismatch")


def warmup_tsuki_sm70_host_allreduce() -> bool:
    """Warm up and cache the host-memory allreduce extension.

    Builds the extension once and launches one tiny allreduce (when not
    capturing) so graph capture never hits lazy CUDA module loading or a
    first JIT kernel launch. Failure returns False so the group can
    decline the backend consistently.
    """
    tsuki_ext = _ext_or_none()
    if tsuki_ext is None:
        return False
    if _tsuki_host_ar_stream_capturing():
        # Extension already cached and a capture is in flight: report
        # availability without launching anything into the capture.
        return True
    try:
        _tsuki_warmup_host_allreduce(tsuki_ext)
    except Exception as exc:
        logger.warning("[AR] SM70 host allreduce warmup failed: %s", exc)
        return False
    return True


__all__ = [
    "TsukiSm70HostAllreduce",
    "warmup_tsuki_sm70_host_allreduce",
]
