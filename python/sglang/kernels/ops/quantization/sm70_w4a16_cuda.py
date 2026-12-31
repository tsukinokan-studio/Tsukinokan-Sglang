# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""SM70 (Tesla V100) CUDA fast-paths for the decode/verify dense GEMMs.

Target path: python/sglang/kernels/ops/quantization/sm70_w4a16_cuda.py

Hand-written "__ldg" + "uint4" (128-bit) kernels replace the dense GEMM
bottlenecks that the V100 microbenchmarks isolated:

* sm70_w4a16_exllama_gemv(): ExLlama-shuffled W4A16 GEMV for 1 <= M <= 8. It
  reads the very same [N, K/8] words, nibble shuffle, "+1" qzeros offset and
  ZP_BIAS fallback as gptq_triton._gptq_w4a16_dequant_kernel /
  _gptq_w4a16_skinny_gemm_kernel, but streams the weights with 128-bit loads and
  folds the K reduction in registers instead of round-tripping Split-K partials
  through HBM. Offline microbenchmark on V100 SM70 (dense GEMV, fp16 A):

      shape              Triton split-K    CUDA path    speedup
      M4 N2048 K2048       135.1 us          14.8 us      9.11x
      M4 N4096 K2048       263.1 us          27.4 us      9.60x

* sm70_fp16_skinny_gemv(): fp16 [M, K] @ [N, K].T for tiny N, which cuBLAS
  serves with a "cutlass::Kernel2" tile that grossly under-utilises the machine
  at N <= 32. Measured on V100 SM70 for M4 N4 K8192: 85.8 us -> 5.1 us (16.94x)
  versus F.linear.

* sm70_w4a16_exllama_dequant_cuda(): Wave 1-A dense path for M > 8 (CONC
  verify steps, prefill). One-shot unpack of the ExLlama-shuffled W4A16
  weights into a contiguous [N, K] fp16 buffer -- identical nibble shuffle,
  "+1" qzeros bias and zp_bias fallback as the GEMV above -- then cuBLAS FP16
  Tensor Core HGEMM, which beats the fused split-K Triton GEMM once M spans
  several M-tiles.

All kernels are CUDA-Graph capture/replay safe by construction: no host
.item()/.cpu() reads, no device synchronization, no global tensor cache, and
every shape-dependent decision (block count, split-K) is made from host-side
metadata only.

The extension is compiled lazily through torch.utils.cpp_extension.load_inline
and cached. When nvcc is missing, the compiler rejects -arch=sm_70, the visible
devices are not SM70, or the build fails for any other reason, the loader
returns None, every sm70_*_supported() check reports False, and the callers keep
their Triton / cuBLAS paths unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import os
import shutil
import tempfile

import torch

_EXT_NAME = "tsukinokan_sm70_speed_patch_a_zpfix_n8"
_W4A16_EXT_FN = "sm70_w4a16_exllama_gemv_cuda"
_SKINNY_EXT_FN = "sm70_fp16_skinny_gemv_cuda"
_DEQUANT_EXT_FN = "sm70_w4a16_exllama_dequant_cuda"

# The two host entry points are declared once and reused verbatim as the pybind
# forward declarations *and* as the CUDA definitions, so the two sides can never
# drift apart (load_inline binds cpp_sources against cuda_sources byte-for-byte).
_SIG_W4A16 = """torch::Tensor sm70_w4a16_exllama_gemv_cuda(
    torch::Tensor a,
    torch::Tensor qweight,
    torch::Tensor scales,
    c10::optional<torch::Tensor> qzeros,
    int64_t group_size,
    int64_t zp_bias)"""

_SIG_SKINNY = """torch::Tensor sm70_fp16_skinny_gemv_cuda(
    torch::Tensor a,
    torch::Tensor w_nk)"""

_SIG_DEQUANT = """torch::Tensor sm70_w4a16_exllama_dequant_cuda(
    torch::Tensor qweight,
    torch::Tensor scales,
    c10::optional<torch::Tensor> qzeros,
    int64_t group_size,
    int64_t zp_bias)"""

_CUDA_CPP_SOURCES = _SIG_W4A16 + ";\n\n" + _SIG_SKINNY + ";\n" + _SIG_DEQUANT + ";\n"

_CUDA_KERNEL_PART_1 = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

// One thread block owns 4 output columns (one per warp); every warp walks its
// column's packed words lane-by-lane and folds its partial with warp shuffles.
constexpr int kWarpsPerBlock = 4;
constexpr int kWarpLanes = 32;
constexpr int kBlockThreads = kWarpsPerBlock * kWarpLanes;

// V100 SM70 has 80 SMs: once cdiv(N, 4) >= 80 the one-pass kernel already fills
// the machine, so a Split-K partial buffer plus its reduce launch is pure
// overhead. Below that, aim for 160 CTAs (2 resident CTAs per SM).
constexpr int kMinDirectBlocks = 80;
constexpr int kSplitTargetCtas = 160;
constexpr int kMaxSplitK = 16;

// One row slice of A (or of the fp16 weight): 8 consecutive fp16 values == one
// uint4, i.e. a single 128-bit load.
struct Half8 {
  union {
    uint4 vec;
    __half2 h2[4];
  };
};

__device__ __forceinline__ int exllama_nibble_shift(int j) {
  // ExLlama-shuffled GPTQ word: the k offset j (0..7) inside the 8-wide group
  // lives at bit shift (j / 2) * 4 + (j % 2) * 16. This is the exact shift
  // table of _gptq_w4a16_dequant_kernel / _gptq_w4a16_skinny_gemm_kernel.
  return (j >> 1) * 4 + (j & 1) * 16;
}

__device__ __forceinline__ int group_index_of(int k_base, int group_size, int group_shift) {
  // group_size is a power of two for every GPTQ group size in practice
  // ({32, 64, 128, 256}, and -1 -> K whenever K is a power of two).
  return group_shift >= 0 ? (k_base >> group_shift) : (k_base / group_size);
}

// Fold each row's lane partials, then write either the fp16 result or one fp32
// Split-K slab. Only lane 0 of each warp writes, so no atomics are needed.
template <int MAX_M, bool SPLITK>
__device__ __forceinline__ void warp_reduce_and_store(
    float (&acc)[MAX_M],
    int M,
    int N,
    int n,
    int lane,
    int split,
    __half* __restrict__ out,
    float* __restrict__ partials) {
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
#pragma unroll
    for (int offset = kWarpLanes >> 1; offset > 0; offset >>= 1) {
      acc[m] += __shfl_down_sync(0xffffffffu, acc[m], offset);
    }
  }
  if (lane != 0) {
    return;
  }
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      if (SPLITK) {
        partials[static_cast<int64_t>(split) * M * N + static_cast<int64_t>(m) * N + n] = acc[m];
      } else {
        out[static_cast<int64_t>(m) * N + n] = __float2half_rn(acc[m]);
      }
    }
  }
}

// Fixed ascending split order, so a given partial buffer always reduces to
// bit-identical fp16 output.
__global__ void sm70_splitk_reduce_kernel(
    const float* __restrict__ partials,
    __half* __restrict__ out,
    int64_t elems,
    int split_k) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < elems;
       i += stride) {
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      sum += partials[static_cast<int64_t>(s) * elems + i];
    }
    out[i] = __float2half_rn(sum);
  }
}

template <int MAX_M, bool SPLITK>
__global__ void sm70_w4a16_exllama_gemv_kernel(
    const __half* __restrict__ a,
    const int32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    __half* __restrict__ out,
    float* __restrict__ partials,
    int M,
    int N,
    int K,
    int K8,
    int num_groups,
    int group_size,
    int group_shift,
    int zp_bias,
    int chunk_span) {
  const int n = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  if (n >= N) {
    // Warp-uniform exit: n is constant inside a warp, so no partial warp dies.
    return;
  }
  const int lane = threadIdx.x & (kWarpLanes - 1);
  const int split = SPLITK ? blockIdx.y : 0;
  const int chunk_begin = SPLITK ? split * chunk_span : 0;
  const int chunk_end = SPLITK ? min(K8, chunk_begin + chunk_span) : K8;

  const int64_t weight_row = static_cast<int64_t>(n) * K8;
  const int64_t scale_row = static_cast<int64_t>(n) * num_groups;
  const int64_t zero_row = static_cast<int64_t>(n >> 3) * num_groups;
  const int zero_shift = 4 * (n & 7);

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    acc[m] = 0.0f;
  }

  for (int chunk = chunk_begin + lane; chunk < chunk_end; chunk += kWarpLanes) {
    const int k_base = chunk * 8;
    const int group_idx = group_index_of(k_base, group_size, group_shift);
    const __half scale = __ldg(scales + scale_row + group_idx);
    int zero_point = zp_bias;
    if (qzeros != nullptr) {
      // gptq_triton_kernels already normalizes GPTQ v1 qzeros (+1) and leaves
      // GPTQ v2 as the true zero point.
      const int32_t zero_word = __ldg(qzeros + zero_row + group_idx);
      zero_point = int((zero_word >> zero_shift) & 0xF);
    }
    const uint32_t word =
        __ldg(reinterpret_cast<const uint32_t*>(qweight) + weight_row + chunk);

    // Dequantize the eight nibbles exactly like the Triton reference: the
    // (q - zero) offset is applied in the scale's own (fp16) precision, and
    // only the product is accumulated, in fp32.
    float weight[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int q = int((word >> exllama_nibble_shift(j)) & 0xFu);
      weight[j] = __half2float(__hmul(__int2half_rn(q - zero_point), scale));
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        Half8 a_frag;
        a_frag.vec =
            __ldg(reinterpret_cast<const uint4*>(a + static_cast<int64_t>(m) * K + k_base));
        float dot = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 a_val = __half22float2(a_frag.h2[p]);
          dot = fmaf(a_val.x, weight[2 * p], dot);
          dot = fmaf(a_val.y, weight[2 * p + 1], dot);
        }
        acc[m] += dot;
      }
    }
  }

  warp_reduce_and_store<MAX_M, SPLITK>(acc, M, N, n, lane, split, out, partials);
}

// ---------------------------------------------------------------------------
// Tsukinokan moon-family dense dequant (Wave 1-A): unpack the ExLlama-shuffled
// W4A16 weights into a contiguous [N, K] fp16 buffer so the M > 8 dense GEMM
// can be handed to cuBLAS FP16 Tensor Core HGEMM. The per-nibble math is
// identical to sm70_w4a16_exllama_gemv_kernel: same shift table, same "+1"
// qzeros bias, same zp_bias fallback, same fp16 (q - zero) * scale product.
// ---------------------------------------------------------------------------

// Unpack one ExLlama word into eight fp16 values packed as four half2.
__device__ __forceinline__ uint4 tsuki_unpack_word8(
    uint32_t word, int zero_point, __half scale) {
  Half8 tsuki_frag;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int tsuki_q0 = int((word >> exllama_nibble_shift(2 * p)) & 0xFu);
    const int tsuki_q1 = int((word >> exllama_nibble_shift(2 * p + 1)) & 0xFu);
    tsuki_frag.h2[p] = __halves2half2(
        __hmul(__int2half_rn(tsuki_q0 - zero_point), scale),
        __hmul(__int2half_rn(tsuki_q1 - zero_point), scale));
  }
  return tsuki_frag.vec;
}

__global__ void tsuki_w4a16_exllama_dequant_kernel(
    const int32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const int32_t* __restrict__ qzeros,
    __half* __restrict__ out,
    int N,
    int K,
    int K8,
    int num_groups,
    int group_size,
    int group_shift,
    int zp_bias) {
  const int64_t luna_work_items = static_cast<int64_t>(N) * K8;
  const int64_t luna_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (luna_idx >= luna_work_items) {
    return;
  }
  const int n = static_cast<int>(luna_idx / K8);
  const int k8 = static_cast<int>(luna_idx - static_cast<int64_t>(n) * K8);
  const int k_base = k8 * 8;
  const int group_idx = group_index_of(k_base, group_size, group_shift);

  int luna_zero_point = zp_bias;
  if (qzeros != nullptr) {
    // gptq_triton_kernels already normalizes GPTQ v1 qzeros (+1) and leaves
    // GPTQ v2 as the true zero point.
    const int32_t zero_word = __ldg(
        qzeros + static_cast<int64_t>(n >> 3) * num_groups + group_idx);
    luna_zero_point = int((zero_word >> (4 * (n & 7))) & 0xF);
  }
  const __half tsuki_scale =
      __ldg(scales + static_cast<int64_t>(n) * num_groups + group_idx);
  const uint32_t tsuki_word =
      __ldg(reinterpret_cast<const uint32_t*>(qweight) + luna_idx);

  const uint4 tsuki_frag =
      tsuki_unpack_word8(tsuki_word, luna_zero_point, tsuki_scale);
  // One 128-bit store per packed word: fully coalesced along K.
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(n) * K + k_base) =
      tsuki_frag;
}

template <int MAX_M, bool SPLITK>
__global__ void sm70_fp16_skinny_gemv_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    float* __restrict__ partials,
    int M,
    int N,
    int K,
    int K8,
    int chunk_span) {
  const int n = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
  if (n >= N) {
    return;
  }
  const int lane = threadIdx.x & (kWarpLanes - 1);
  const int split = SPLITK ? blockIdx.y : 0;
  const int chunk_begin = SPLITK ? split * chunk_span : 0;
  const int chunk_end = SPLITK ? min(K8, chunk_begin + chunk_span) : K8;
  const int64_t weight_row = static_cast<int64_t>(n) * K;

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    acc[m] = 0.0f;
  }

  for (int chunk = chunk_begin + lane; chunk < chunk_end; chunk += kWarpLanes) {
    const int k_base = chunk * 8;
    Half8 w_frag;
    w_frag.vec = __ldg(reinterpret_cast<const uint4*>(w + weight_row + k_base));
    float w_val[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 wv = __half22float2(w_frag.h2[p]);
      w_val[2 * p] = wv.x;
      w_val[2 * p + 1] = wv.y;
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        Half8 a_frag;
        a_frag.vec =
            __ldg(reinterpret_cast<const uint4*>(a + static_cast<int64_t>(m) * K + k_base));
        float dot = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 a_val = __half22float2(a_frag.h2[p]);
          dot = fmaf(a_val.x, w_val[2 * p], dot);
          dot = fmaf(a_val.y, w_val[2 * p + 1], dot);
        }
        acc[m] += dot;
      }
    }
  }

  warp_reduce_and_store<MAX_M, SPLITK>(acc, M, N, n, lane, split, out, partials);
}

// log2(value) when value is a power of two, else -1 (fall back to division).
int power_of_two_shift(int64_t value) {
  if (value <= 0 || (value & (value - 1)) != 0) {
    return -1;
  }
  int shift = 0;
  while ((int64_t{1} << shift) != value) {
    ++shift;
  }
  return shift;
}

int64_t ceil_div(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

// Split-K fills 160 CTAs when cdiv(N, 4) cannot cover the 80 SMs on its own,
// and never picks a split whose K chunk would be empty (clamped to >= 1 split,
// which simply takes the one-pass path).
int64_t pick_split_k(int64_t n_blocks, int64_t k_chunks) {
  if (n_blocks >= kMinDirectBlocks) {
    return 1;
  }
  return std::min<int64_t>(
      kMaxSplitK,
      std::min<int64_t>(
          std::max<int64_t>(1, kSplitTargetCtas / n_blocks),
          std::max<int64_t>(1, k_chunks / kWarpLanes)));
}

void launch_splitk_reduce(
    const float* partials,
    __half* out,
    int64_t elems,
    int64_t split_k,
    cudaStream_t stream) {
  constexpr int kReduceThreads = 256;
  const int64_t blocks = std::min<int64_t>(ceil_div(elems, kReduceThreads), 2048);
  sm70_splitk_reduce_kernel<<<static_cast<unsigned>(blocks), kReduceThreads, 0, stream>>>(
      partials, out, elems, static_cast<int>(split_k));
}

struct W4A16Args {
  const __half* a;
  const int32_t* qweight;
  const __half* scales;
  const int32_t* qzeros;
  __half* out;
  float* partials;
  int M;
  int N;
  int K;
  int K8;
  int num_groups;
  int group_size;
  int group_shift;
  int zp_bias;
  int chunk_span;
  dim3 grid;
  bool splitk;
};

template <int MAX_M>
void launch_w4a16_gemv(const W4A16Args& args, cudaStream_t stream) {
  if (args.splitk) {
    sm70_w4a16_exllama_gemv_kernel<MAX_M, true><<<args.grid, kBlockThreads, 0, stream>>>(
        args.a,
        args.qweight,
        args.scales,
        args.qzeros,
        args.out,
        args.partials,
        args.M,
        args.N,
        args.K,
        args.K8,
        args.num_groups,
        args.group_size,
        args.group_shift,
        args.zp_bias,
        args.chunk_span);
  } else {
    sm70_w4a16_exllama_gemv_kernel<MAX_M, false><<<args.grid, kBlockThreads, 0, stream>>>(
        args.a,
        args.qweight,
        args.scales,
        args.qzeros,
        args.out,
        args.partials,
        args.M,
        args.N,
        args.K,
        args.K8,
        args.num_groups,
        args.group_size,
        args.group_shift,
        args.zp_bias,
        args.chunk_span);
  }
}

// Template instantiations 1, 4 and 8 keep the unrolled row loop tight for the
// decode (M == 1) and small-verify (M <= 4, M <= 8) buckets.
void dispatch_w4a16_gemv(const W4A16Args& args, cudaStream_t stream) {
  if (args.M <= 1) {
    launch_w4a16_gemv<1>(args, stream);
  } else if (args.M <= 4) {
    launch_w4a16_gemv<4>(args, stream);
  } else {
    launch_w4a16_gemv<8>(args, stream);
  }
}

struct SkinnyArgs {
  const __half* a;
  const __half* w;
  __half* out;
  float* partials;
  int M;
  int N;
  int K;
  int K8;
  int chunk_span;
  dim3 grid;
  bool splitk;
};

template <int MAX_M>
void launch_fp16_skinny_gemv(const SkinnyArgs& args, cudaStream_t stream) {
  if (args.splitk) {
    sm70_fp16_skinny_gemv_kernel<MAX_M, true><<<args.grid, kBlockThreads, 0, stream>>>(
        args.a,
        args.w,
        args.out,
        args.partials,
        args.M,
        args.N,
        args.K,
        args.K8,
        args.chunk_span);
  } else {
    sm70_fp16_skinny_gemv_kernel<MAX_M, false><<<args.grid, kBlockThreads, 0, stream>>>(
        args.a,
        args.w,
        args.out,
        args.partials,
        args.M,
        args.N,
        args.K,
        args.K8,
        args.chunk_span);
  }
}

void dispatch_fp16_skinny_gemv(const SkinnyArgs& args, cudaStream_t stream) {
  if (args.M <= 1) {
    launch_fp16_skinny_gemv<1>(args, stream);
  } else if (args.M <= 4) {
    launch_fp16_skinny_gemv<4>(args, stream);
  } else {
    launch_fp16_skinny_gemv<8>(args, stream);
  }
}

}  // namespace
"""

_CUDA_KERNEL_PART_3 = _SIG_W4A16 + r""" {
  TORCH_CHECK(a.is_cuda(), "sm70_w4a16_exllama_gemv: a must be a CUDA tensor");
  TORCH_CHECK(qweight.is_cuda(), "sm70_w4a16_exllama_gemv: qweight must be a CUDA tensor");
  TORCH_CHECK(scales.is_cuda(), "sm70_w4a16_exllama_gemv: scales must be a CUDA tensor");
  TORCH_CHECK(qweight.device() == a.device(), "sm70_w4a16_exllama_gemv: qweight device mismatch");
  TORCH_CHECK(scales.device() == a.device(), "sm70_w4a16_exllama_gemv: scales device mismatch");
  TORCH_CHECK(a.scalar_type() == at::kHalf, "sm70_w4a16_exllama_gemv: a must be fp16");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "sm70_w4a16_exllama_gemv: scales must be fp16");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "sm70_w4a16_exllama_gemv: qweight must be int32");
  TORCH_CHECK(a.dim() == 2 && qweight.dim() == 2 && scales.dim() == 2, "sm70_w4a16_exllama_gemv: 2D tensors required");
  TORCH_CHECK(a.is_contiguous() && qweight.is_contiguous() && scales.is_contiguous(), "sm70_w4a16_exllama_gemv: contiguous tensors required");
  TORCH_CHECK(reinterpret_cast<int64_t>(a.data_ptr()) % 16 == 0, "sm70_w4a16_exllama_gemv: a needs a 16-byte aligned base for uint4 loads");
  const bool has_zp = qzeros.has_value();
  if (has_zp) {
    TORCH_CHECK(qzeros->is_cuda() && qzeros->device() == a.device(), "sm70_w4a16_exllama_gemv: qzeros device mismatch");
    TORCH_CHECK(qzeros->scalar_type() == at::kInt && qzeros->dim() == 2 && qzeros->is_contiguous(), "sm70_w4a16_exllama_gemv: qzeros must be 2D contiguous int32");
  }

  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = qweight.size(0);
  const int64_t K8 = qweight.size(1);
  TORCH_CHECK(M >= 1 && M <= 8, "sm70_w4a16_exllama_gemv: 1 <= M <= 8 required, got M=", M);
  TORCH_CHECK(N >= 1, "sm70_w4a16_exllama_gemv: N must be >= 1, got N=", N);
  TORCH_CHECK(K % 8 == 0 && K8 == K / 8, "sm70_w4a16_exllama_gemv: K must be a multiple of 8 and qweight must be [N, K/8]");
  const int64_t effective_group_size = group_size == -1 ? K : group_size;
  TORCH_CHECK(effective_group_size > 0 && effective_group_size % 8 == 0 && K % effective_group_size == 0, "sm70_w4a16_exllama_gemv: group size must be positive, divide K, and be a multiple of 8");
  const int64_t num_groups = K / effective_group_size;
  TORCH_CHECK(scales.size(0) == N && scales.size(1) == num_groups, "sm70_w4a16_exllama_gemv: scales must be [N, num_groups] with num_groups = K / group_size");
  if (has_zp) {
    TORCH_CHECK(qzeros->size(0) == (N + 7) / 8 && qzeros->size(1) == num_groups, "sm70_w4a16_exllama_gemv: qzeros must be [ceil(N/8), num_groups]");
  }

  auto out = torch::empty({M, N}, a.options());
  const int64_t n_blocks = ceil_div(N, kWarpsPerBlock);
  const int64_t split_k = pick_split_k(n_blocks, K8);
  const int64_t chunk_span = ceil_div(K8, split_k);
  const int64_t actual_splits = ceil_div(K8, chunk_span);
  const bool splitk = actual_splits > 1;

  torch::Tensor partials;
  float* partials_ptr = nullptr;
  if (splitk) {
    partials = torch::empty({actual_splits, M, N}, a.options().dtype(at::kFloat));
    partials_ptr = partials.data_ptr<float>();
  }

  W4A16Args args;
  args.a = reinterpret_cast<const __half*>(a.data_ptr<at::Half>());
  args.qweight = qweight.data_ptr<int32_t>();
  args.scales = reinterpret_cast<const __half*>(scales.data_ptr<at::Half>());
  args.qzeros = has_zp ? qzeros->data_ptr<int32_t>() : nullptr;
  args.out = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  args.partials = partials_ptr;
  args.M = static_cast<int>(M);
  args.N = static_cast<int>(N);
  args.K = static_cast<int>(K);
  args.K8 = static_cast<int>(K8);
  args.num_groups = static_cast<int>(num_groups);
  args.group_size = static_cast<int>(effective_group_size);
  args.group_shift = power_of_two_shift(effective_group_size);
  args.zp_bias = static_cast<int>(zp_bias);
  args.chunk_span = static_cast<int>(chunk_span);
  args.splitk = splitk;
  args.grid = dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(splitk ? actual_splits : 1));

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device());
  dispatch_w4a16_gemv(args, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (splitk) {
    launch_splitk_reduce(partials_ptr, args.out, M * N, actual_splits, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

""" + _SIG_SKINNY + r""" {
  TORCH_CHECK(a.is_cuda() && w_nk.is_cuda(), "sm70_fp16_skinny_gemv: a and w_nk must be CUDA tensors");
  TORCH_CHECK(w_nk.device() == a.device(), "sm70_fp16_skinny_gemv: w_nk device mismatch");
  TORCH_CHECK(a.scalar_type() == at::kHalf && w_nk.scalar_type() == at::kHalf, "sm70_fp16_skinny_gemv: a and w_nk must be fp16");
  TORCH_CHECK(a.dim() == 2 && w_nk.dim() == 2, "sm70_fp16_skinny_gemv: 2D tensors required");
  TORCH_CHECK(a.is_contiguous() && w_nk.is_contiguous(), "sm70_fp16_skinny_gemv: contiguous tensors required");
  TORCH_CHECK(reinterpret_cast<int64_t>(a.data_ptr()) % 16 == 0, "sm70_fp16_skinny_gemv: a needs a 16-byte aligned base for uint4 loads");
  TORCH_CHECK(reinterpret_cast<int64_t>(w_nk.data_ptr()) % 16 == 0, "sm70_fp16_skinny_gemv: w_nk needs a 16-byte aligned base for uint4 loads");

  const int64_t M = a.size(0);
  const int64_t K = a.size(1);
  const int64_t N = w_nk.size(0);
  TORCH_CHECK(M >= 1 && M <= 8, "sm70_fp16_skinny_gemv: 1 <= M <= 8 required, got M=", M);
  TORCH_CHECK(N >= 1 && N <= 32, "sm70_fp16_skinny_gemv: 1 <= N <= 32 required, got N=", N);
  TORCH_CHECK(K >= 1024 && K % 8 == 0 && w_nk.size(1) == K, "sm70_fp16_skinny_gemv: K must be >= 1024, a multiple of 8, and w_nk must be [N, K]");
  const int64_t K8 = K / 8;

  auto out = torch::empty({M, N}, a.options());
  const int64_t n_blocks = ceil_div(N, kWarpsPerBlock);
  const int64_t split_k = pick_split_k(n_blocks, K8);
  const int64_t chunk_span = ceil_div(K8, split_k);
  const int64_t actual_splits = ceil_div(K8, chunk_span);
  const bool splitk = actual_splits > 1;

  torch::Tensor partials;
  float* partials_ptr = nullptr;
  if (splitk) {
    partials = torch::empty({actual_splits, M, N}, a.options().dtype(at::kFloat));
    partials_ptr = partials.data_ptr<float>();
  }

  SkinnyArgs args;
  args.a = reinterpret_cast<const __half*>(a.data_ptr<at::Half>());
  args.w = reinterpret_cast<const __half*>(w_nk.data_ptr<at::Half>());
  args.out = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  args.partials = partials_ptr;
  args.M = static_cast<int>(M);
  args.N = static_cast<int>(N);
  args.K = static_cast<int>(K);
  args.K8 = static_cast<int>(K8);
  args.chunk_span = static_cast<int>(chunk_span);
  args.splitk = splitk;
  args.grid = dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(splitk ? actual_splits : 1));

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device());
  dispatch_fp16_skinny_gemv(args, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (splitk) {
    launch_splitk_reduce(partials_ptr, args.out, M * N, actual_splits, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
""" + _SIG_DEQUANT + r""" {
  TORCH_CHECK(qweight.is_cuda(), "sm70_w4a16_exllama_dequant: qweight must be a CUDA tensor");
  TORCH_CHECK(scales.is_cuda(), "sm70_w4a16_exllama_dequant: scales must be a CUDA tensor");
  TORCH_CHECK(qweight.device() == scales.device(), "sm70_w4a16_exllama_dequant: qweight/scales device mismatch");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "sm70_w4a16_exllama_dequant: qweight must be int32");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "sm70_w4a16_exllama_dequant: scales must be fp16");
  TORCH_CHECK(qweight.dim() == 2 && scales.dim() == 2, "sm70_w4a16_exllama_dequant: 2D tensors required");
  TORCH_CHECK(qweight.is_contiguous() && scales.is_contiguous(), "sm70_w4a16_exllama_dequant: contiguous tensors required");
  const bool has_zp = qzeros.has_value();
  if (has_zp) {
    TORCH_CHECK(qzeros->is_cuda() && qzeros->device() == qweight.device(), "sm70_w4a16_exllama_dequant: qzeros device mismatch");
    TORCH_CHECK(qzeros->scalar_type() == at::kInt && qzeros->dim() == 2 && qzeros->is_contiguous(), "sm70_w4a16_exllama_dequant: qzeros must be 2D contiguous int32");
  }

  const int64_t N = qweight.size(0);
  const int64_t K8 = qweight.size(1);
  const int64_t K = K8 * 8;
  TORCH_CHECK(N >= 1 && K8 >= 1, "sm70_w4a16_exllama_dequant: N and K/8 must both be >= 1");
  const int64_t effective_group_size = group_size == -1 ? K : group_size;
  TORCH_CHECK(effective_group_size > 0 && effective_group_size % 8 == 0 && K % effective_group_size == 0, "sm70_w4a16_exllama_dequant: group size must be positive, divide K, and be a multiple of 8");
  const int64_t num_groups = K / effective_group_size;
  TORCH_CHECK(scales.size(0) == N && scales.size(1) == num_groups, "sm70_w4a16_exllama_dequant: scales must be [N, num_groups] with num_groups = K / group_size");
  if (has_zp) {
    TORCH_CHECK(qzeros->size(0) == (N + 7) / 8 && qzeros->size(1) == num_groups, "sm70_w4a16_exllama_dequant: qzeros must be [ceil(N/8), num_groups]");
  }

  auto out = torch::empty({N, K}, qweight.options().dtype(at::kHalf));
  TORCH_CHECK(reinterpret_cast<int64_t>(out.data_ptr()) % 16 == 0, "sm70_w4a16_exllama_dequant: dequantized buffer needs a 16-byte aligned base for uint4 stores");

  constexpr int kDequantThreads = 256;
  const int64_t blocks = ceil_div(N * K8, kDequantThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(qweight.get_device());
  tsuki_w4a16_exllama_dequant_kernel<<<static_cast<unsigned>(blocks), kDequantThreads, 0, stream>>>(
      qweight.data_ptr<int32_t>(),
      reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
      has_zp ? qzeros->data_ptr<int32_t>() : nullptr,
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      static_cast<int>(N),
      static_cast<int>(K),
      static_cast<int>(K8),
      static_cast<int>(num_groups),
      static_cast<int>(effective_group_size),
      power_of_two_shift(effective_group_size),
      static_cast<int>(zp_bias));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
"""

# One translation unit: kernels and launch helpers first, host entry points last.
_CUDA_KERNEL_SOURCE = _CUDA_KERNEL_PART_1 + _CUDA_KERNEL_PART_3
# ---------------------------------------------------------------------------
# Lazy, cached extension build (graceful fallback everywhere)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _nvcc_available() -> bool:
    """True when an nvcc binary is on PATH. Cached; never raises."""
    return shutil.which("nvcc") is not None


@functools.lru_cache(maxsize=8)
def _is_sm70_device_index(index: int) -> bool:
    """True when CUDA device *index* reports compute capability 7.0 (V100)."""
    try:
        major, minor = torch.cuda.get_device_capability(index)
    except Exception:
        return False
    return major == 7 and minor == 0


def _is_sm70_device(device) -> bool:
    """Capability check for a torch.device / int / None device reference."""
    if device is None or torch.version.hip is not None:
        return False
    try:
        if isinstance(device, int):
            index = device
        else:
            if device.type != "cuda":
                return False
            index = device.index
            if index is None:
                index = torch.cuda.current_device()
        return _is_sm70_device_index(index)
    except Exception:
        return False


def _any_sm70_device() -> bool:
    try:
        return any(_is_sm70_device_index(i) for i in range(torch.cuda.device_count()))
    except Exception:
        return False


def _is_stream_capturing() -> bool:
    """True while a CUDA Graph capture is in progress on the current stream."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


# Module-global handle set only on a successful build. It lets the hot path
# skip even calling into the cached builder while a CUDA Graph is capturing
# (compiling inside a capture would poison it). None = not built (yet).
_loaded_ext = None


@functools.lru_cache(maxsize=1)
@contextmanager
def sm70_jit_build_lock(ext_name: str):
    """Serialize cold JIT builds across TP worker processes on POSIX."""
    try:
        import fcntl
    except ImportError:
        yield
        return

    lock_path = os.path.join(tempfile.gettempdir(), f".{ext_name}.lock")
    with open(lock_path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _build_ext():
    """Compile (once) and return the SM70 extension, or None if unavailable.

    None is returned -- never an exception -- when nvcc is missing, the build
    fails, HIP is active, CUDA is unavailable, or no visible device is SM70,
    so every caller keeps its Triton / cuBLAS fallback unchanged.
    """
    global _loaded_ext
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if not _nvcc_available():
        return None
    if not _any_sm70_device():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with sm70_jit_build_lock(_EXT_NAME):
            ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_CUDA_CPP_SOURCES,
                cuda_sources=_CUDA_KERNEL_SOURCE,
                functions=[_W4A16_EXT_FN, _SKINNY_EXT_FN, _DEQUANT_EXT_FN],
                extra_cuda_cflags=["-O3", "-arch=sm_70"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception:
        return None
    _loaded_ext = ext
    return ext


def _warmup_tsuki_dequant_and_hgemm(ext) -> None:
    """One-shot launch of the dequant kernel + a tiny cuBLAS HGEMM.

    Runs only outside CUDA graph capture so neither lazy CUDA module loading
    nor cuBLAS handle/workspace initialization can hit a later capture.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    tsuki_qweight = torch.zeros((8, 64), dtype=torch.int32, device=device)
    tsuki_scales = torch.full((8, 1), 0.01, dtype=torch.float16, device=device)
    tsuki_zeros = torch.full((1, 1), 7, dtype=torch.int32, device=device)
    w_fp16 = getattr(ext, _DEQUANT_EXT_FN)(
        tsuki_qweight, tsuki_scales, tsuki_zeros, 64, 8
    )
    a = torch.zeros((16, 64), dtype=torch.float16, device=device)
    torch.nn.functional.linear(a, w_fp16)


def warmup_sm70_w4a16_cuda() -> bool:
    """Warm up and cache the SM70 W4A16/skinny-GEMV extension outside graph capture.

    Also launches the dequant kernel and one tiny cuBLAS HGEMM once (when not
    capturing) so graph capture never hits lazy CUDA module loading or cuBLAS
    handle/workspace initialization for the Wave 1-A dense path.
    """
    ext = _ext_or_none()
    if ext is None:
        return False
    if _is_stream_capturing():
        # Extension already cached and a capture is in flight: report
        # availability without launching anything into the capture.
        return True
    try:
        _warmup_tsuki_dequant_and_hgemm(ext)
    except Exception:
        pass  # Warmup is best-effort; callers keep their fallback paths.
    return True


def _ext_or_none():
    if _loaded_ext is not None:
        return _loaded_ext
    if _is_stream_capturing():
        # Never start (or resume) a build inside a graph capture; the caller
        # just keeps its fallback path for this capture.
        return None
    return _build_ext()


# ---------------------------------------------------------------------------
# Public capability checks (cheap host-side predicates, never raise)
# ---------------------------------------------------------------------------


def sm70_w4a16_supported(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    qzeros: "torch.Tensor | None" = None,
) -> bool:
    """True when sm70_w4a16_exllama_gemv() can run on these exact tensors."""
    if torch.version.hip is not None:
        return False
    if not a.is_cuda or not _is_sm70_device(a.device):
        return False
    if _ext_or_none() is None:
        return False
    if a.dtype is not torch.float16 or scales.dtype is not torch.float16:
        return False
    if a.ndim != 2 or qweight.ndim != 2 or scales.ndim != 2:
        return False
    m, k = a.shape
    n, k8 = qweight.shape
    if not (1 <= m <= 8) or k % 8 != 0 or k8 != k // 8 or n < 1:
        return False
    if a.data_ptr() % 16 != 0:
        return False
    if (
        not a.is_contiguous()
        or not qweight.is_contiguous()
        or not scales.is_contiguous()
    ):
        return False
    effective_group_size = k if group_size == -1 else int(group_size)
    if (
        effective_group_size <= 0
        or effective_group_size % 8 != 0
        or k % effective_group_size != 0
    ):
        return False
    num_groups = k // effective_group_size
    if int(scales.shape[0]) != n or int(scales.shape[1]) != num_groups:
        return False
    if qzeros is not None:
        if (
            not qzeros.is_contiguous()
            or qzeros.ndim != 2
            or qzeros.dtype is not torch.int32
        ):
            return False
        if (
            int(qzeros.shape[0]) != (n + 7) // 8
            or int(qzeros.shape[1]) != num_groups
        ):
            return False
    return True


def can_use_sm70_w4a16_exllama_matmul(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    qzeros: "torch.Tensor | None" = None,
) -> bool:
    """True when the SM70 dequant + cuBLAS HGEMM dense path fits these tensors.

    Same envelope as sm70_w4a16_supported() but for M > 8 and K >= 512: the
    one-shot dequant to fp16 plus cuBLAS FP16 Tensor Core matmul only beats the
    fused split-K Triton GEMM once M spans several M-tiles (CONC verify steps,
    prefill).
    """
    if torch.version.hip is not None:
        return False
    if not a.is_cuda or not _is_sm70_device(a.device):
        return False
    if _ext_or_none() is None:
        return False
    if a.dtype is not torch.float16 or scales.dtype is not torch.float16:
        return False
    if a.ndim != 2 or qweight.ndim != 2 or scales.ndim != 2:
        return False
    m, k = a.shape
    n, k8 = qweight.shape
    if m <= 8 or k < 512 or k % 8 != 0 or k8 != k // 8 or n < 1:
        return False
    if qweight.dtype is not torch.int32:
        return False
    if (
        not a.is_contiguous()
        or not qweight.is_contiguous()
        or not scales.is_contiguous()
    ):
        return False
    if a.data_ptr() % 16 != 0:
        return False
    effective_group_size = k if group_size == -1 else int(group_size)
    if (
        effective_group_size <= 0
        or effective_group_size % 8 != 0
        or k % effective_group_size != 0
    ):
        return False
    num_groups = k // effective_group_size
    if int(scales.shape[0]) != n or int(scales.shape[1]) != num_groups:
        return False
    if qzeros is not None:
        if (
            not qzeros.is_contiguous()
            or qzeros.ndim != 2
            or qzeros.dtype is not torch.int32
        ):
            return False
        if (
            int(qzeros.shape[0]) != (n + 7) // 8
            or int(qzeros.shape[1]) != num_groups
        ):
            return False
    return True


def sm70_fp16_skinny_supported(a: torch.Tensor, w_nk: torch.Tensor) -> bool:
    """True when sm70_fp16_skinny_gemv() can compute a @ w_nk.t() here."""
    if torch.version.hip is not None:
        return False
    if not a.is_cuda or not _is_sm70_device(a.device):
        return False
    if _ext_or_none() is None:
        return False
    if a.dtype is not torch.float16 or w_nk.dtype is not torch.float16:
        return False
    if a.ndim != 2 or w_nk.ndim != 2:
        return False
    if not a.is_contiguous() or not w_nk.is_contiguous():
        return False
    if w_nk.device != a.device:
        return False
    m, k = a.shape
    n, k_w = w_nk.shape
    if not (1 <= m <= 8) or not (1 <= n <= 32):
        return False
    if k < 1024 or k % 8 != 0 or int(k_w) != int(k):
        return False
    if a.data_ptr() % 16 != 0 or w_nk.data_ptr() % 16 != 0:
        return False
    return True


# ---------------------------------------------------------------------------
# Public entry points (CUDA-Graph capture/replay safe)
# ---------------------------------------------------------------------------


def sm70_w4a16_exllama_gemv(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = -1,
    qzeros: "torch.Tensor | None" = None,
    zp_bias: int = 8,
) -> torch.Tensor:
    """fp16 [M, K] @ ExLlama-shuffled int4 [N, K/8].T -> fp16 [M, N], 1 <= M <= 8.

    Mirrors gptq_triton.gptq_w4a16_skinny_gemm exactly: same nibble shuffle
    ((j // 2) * 4 + (j % 2) * 16), same "+1" offset when qzeros is provided,
    same zp_bias fallback otherwise. Calls sm70_w4a16_supported() first so a
    mistake degrades to an exception here rather than a silent wrong answer;
    callers are expected to gate on the supported check and fall back.
    """
    if not sm70_w4a16_supported(a, qweight, scales, group_size, qzeros):
        raise RuntimeError(
            "sm70_w4a16_exllama_gemv: inputs outside the SM70 fast-path envelope"
        )
    ext = _ext_or_none()
    if ext is None:
        raise RuntimeError(
            "sm70_w4a16_exllama_gemv: SM70 CUDA extension is not available"
        )
    return getattr(ext, _W4A16_EXT_FN)(
        a, qweight, scales, qzeros, int(group_size), int(zp_bias)
    )


def sm70_w4a16_exllama_matmul(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    qzeros: "torch.Tensor | None" = None,
    zp_bias: int = 8,
) -> torch.Tensor:
    """ExLlama W4A16 dense GEMM for M > 8 on SM70 via dequant + cuBLAS HGEMM.

    Dequantizes the [N, K/8] ExLlama-shuffled weights once into a contiguous
    [N, K] fp16 buffer (tsuki_w4a16_exllama_dequant_kernel), then runs
    torch.nn.functional.linear on the SM70 FP16 Tensor Core path. Mirrors the
    GEMV entry point's semantics exactly: same nibble shuffle, same "+1"
    qzeros bias, same zp_bias fallback.
    """
    if not can_use_sm70_w4a16_exllama_matmul(
        a, qweight, scales, group_size, qzeros
    ):
        raise RuntimeError(
            "sm70_w4a16_exllama_matmul: inputs outside the SM70 fast-path envelope"
        )
    ext = _ext_or_none()
    if ext is None:
        raise RuntimeError(
            "sm70_w4a16_exllama_matmul: SM70 CUDA extension is not available"
        )
    w_fp16 = getattr(ext, _DEQUANT_EXT_FN)(
        qweight, scales, qzeros, int(group_size), int(zp_bias)
    )
    return torch.nn.functional.linear(a, w_fp16)


def sm70_fp16_skinny_gemv(a: torch.Tensor, w_nk: torch.Tensor) -> torch.Tensor:
    """fp16 [M, K] @ [N, K].T -> fp16 [M, N] for tiny N (gate projections).

    Drop-in replacement for F.linear(a, w_nk) when 1 <= M <= 8 and N <= 32,
    where cuBLAS picks a tile shape that idles most of the V100.
    """
    if not sm70_fp16_skinny_supported(a, w_nk):
        raise RuntimeError(
            "sm70_fp16_skinny_gemv: inputs outside the SM70 fast-path envelope"
        )
    ext = _ext_or_none()
    if ext is None:
        raise RuntimeError(
            "sm70_fp16_skinny_gemv: SM70 CUDA extension is not available"
        )
    return getattr(ext, _SKINNY_EXT_FN)(a, w_nk)


def sm70_fp16_skinny_or_matmul(a: torch.Tensor, w_nk: torch.Tensor) -> torch.Tensor:
    """Use the SM70 skinny FP16 GEMV when eligible, else fall back to torch.matmul."""
    a_c = a if a.is_contiguous() else a.contiguous()
    w_c = w_nk if w_nk.is_contiguous() else w_nk.contiguous()
    if sm70_fp16_skinny_supported(a_c, w_c):
        return sm70_fp16_skinny_gemv(a_c, w_c)
    return torch.matmul(a, w_nk.t())
