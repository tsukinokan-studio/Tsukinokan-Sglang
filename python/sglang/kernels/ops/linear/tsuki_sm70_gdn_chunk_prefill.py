# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Wave 3: standalone SM70 (Tesla V100) GDN chunk-prefill forward kernel.

Target path: python/sglang/kernels/ops/linear/tsuki_sm70_gdn_chunk_prefill.py

This module is fully self-contained (stdlib + torch only) and ships one
hand-written CUDA JIT kernel under the ``tsukinokan_sm70_gdn_chunk_prefill``
extension:

* ``tsuki_sm70_gdn_chunk_prefill_cuda`` -- single-launch chunk-prefill forward
  for the gated delta rule (GDN) at K=V=128. One CTA per (v-head, sequence,
  z column group) walks the entire token sequence in one kernel launch: the
  [V, K] fp32 recurrent state lives in per-thread registers and is reduced
  across WIDTH=16 lanes with warp shuffles, so no intermediate h/w/u HBM
  buffers and no chunk boundaries are ever materialized. Two template
  instantiations are available: the wide COLS=4 (4 * (128 / 16) = 32 floats
  per thread) and the narrow COLS=2 (16 floats per thread, half the register
  pressure) that doubles the column groups so small head*sequence counts
  still saturate all 80 V100 SMs; tsuki_select_launch_config picks between
  them from host-side metadata only.

Semantics contract (matches sglang's fla ``chunk_gated_delta_rule`` and the
flash_qla SM70 GDN reference ``gdn_forward.cu``):

* ``g`` is the *log-space* decay per (token, v-head); the kernel applies
  ``gate = __expf(g_t)`` (fast natural-exp device intrinsic, fp32; matches
  the flash_qla SM70 reference ``gdn_forward.cu``).
* ``beta`` is a per (token, v-head) scalar, fp32.
* Per token t the recurrence is
  ``S_t = gate_t * S_{t-1} + beta_t * (v_t - gate_t * (S_{t-1} @ k_t)) (x) k_t``
  and ``o_t = (S_t @ q_t) * scale`` (output taken from the *updated* state).
* ``use_qk_l2norm_in_kernel`` normalizes q/k rows in fp32
  (``x / sqrt(sum(x^2) + 1e-6)``) inside the kernel before the recurrence;
  the normalized values stay in fp32 (no intermediate fp16 rounding).
* GQA mapping: ``hq = hv // (HV // HQ)``.
* Varlen: flattened [1, T, H, D] q/k/v with ``cu_seqlens`` [N + 1]; each
  sequence's state slot is ``initial_state_indices[n]`` and a ``-1``
  sentinel means "zero initial state, no write-back" for that sequence.
* ``initial_state`` is [N, Hv, V, K]; the slot stride may exceed the packed
  [Hv, V, K] page (envelope-strided pools), matching fla's
  ``has_packed_slots`` contract. ``inplace_update=True`` writes the final
  state back into the slot (respecting the slot stride and the pool dtype).

The extension is compiled lazily through ``torch.utils.cpp_extension.load_inline``
and cached. When nvcc is missing, the compiler rejects ``-arch=sm_70``, the
visible devices are not SM70, or the build fails for any other reason, the
loader returns None, ``tsuki_sm70_gdn_chunk_prefill_supported()`` reports
False, and the public function falls back to a pure-PyTorch reference
implementation so callers keep working on any device.
``SGLANG_DISABLE_TSUKI_SM70_GDN_CHUNK=1`` is an explicit escape hatch that
forces the fallback path.

All kernels are CUDA Graph capture/replay safe by construction: no host
``.item()``/``.cpu()`` reads, no device synchronization, and every
shape-dependent decision is made from host-side metadata only.
"""

from __future__ import annotations

import functools
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Optional, Tuple

import logging

import torch

logger = logging.getLogger(__name__)

# One-shot path logging: the fast path and the fallback each log exactly once,
# so the hot path pays no log I/O after the first call.
_tsuki_chunk_path_logged = {"fast": False, "fallback": False}


def _log_tsuki_chunk_prefill_path_once(kind: str) -> None:
    """Emit a single info log per path kind (fast/fallback); no hot-path I/O."""
    if not _tsuki_chunk_path_logged.get(kind, False):
        _tsuki_chunk_path_logged[kind] = True
        if kind == "fast":
            logger.info(
                "tsuki SM70 GDN chunk-prefill: standalone CUDA fast path active"
            )
        else:
            logger.info(
                "tsuki SM70 GDN chunk-prefill: falling back to PyTorch reference"
            )


_EXT_NAME = "tsukinokan_sm70_gdn_chunk_prefill"
_CUDA_ARCH = "sm_70"

# Tsukinokan/moon-family watermark on the JIT extension name.
# Escape hatch: SGLANG_DISABLE_TSUKI_SM70_GDN_CHUNK forces the fallback path.
_ENV_DISABLE = "SGLANG_DISABLE_TSUKI_SM70_GDN_CHUNK"
# Optional tuning knob that pins the column-groups-per-block (cpb) launch
# parameter; the COLS template width is still chosen by the launch selector.
_ENV_COLUMN_GROUPS = "SGLANG_TSUKI_SM70_GDN_CHUNK_COLUMN_GROUPS_PER_BLOCK"

# The host entry point is declared once and reused verbatim as the pybind
# forward declaration *and* as the CUDA definition, so the two sides can
# never drift apart (load_inline binds cpp_sources against cuda_sources
# byte-for-byte).
_SIG_CHUNK_PREFILL = """std::vector<torch::Tensor> tsuki_sm70_gdn_chunk_prefill_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    c10::optional<torch::Tensor> initial_state,
    c10::optional<torch::Tensor> initial_state_indices,
    c10::optional<torch::Tensor> cu_seqlens,
    double scale,
    bool use_qk_l2norm_in_kernel,
    bool inplace_update,
    c10::optional<torch::Tensor> track_state,
    c10::optional<torch::Tensor> track_chunk_idx)"""

_CUDA_KERNEL_SOURCE = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace {

// ---------------------------------------------------------------------------
// Tsukinokan/moon-family device helpers
// ---------------------------------------------------------------------------

// Butterfly warp reduction: every lane receives the sum. Deterministic on
// SM70 (fixed shuffle order, no atomics), which is what makes a replay of the
// same inputs bit-identical.
__device__ __forceinline__ float tsuki_warp_reduce_sum(float value) {
  value += __shfl_xor_sync(0xFFFFFFFF, value, 16);
  value += __shfl_xor_sync(0xFFFFFFFF, value, 8);
  value += __shfl_xor_sync(0xFFFFFFFF, value, 4);
  value += __shfl_xor_sync(0xFFFFFFFF, value, 2);
  value += __shfl_xor_sync(0xFFFFFFFF, value, 1);
  return value;
}

// Subgroup (WIDTH lanes) reduction: lane 0 of each subgroup receives the sum.
__device__ __forceinline__ float tsuki_luna_subgroup_sum(float value, int width) {
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffU, value, offset, width);
  }
  return value;
}

__device__ __forceinline__ float tsuki_luna_subgroup_broadcast(float value, int width) {
  return __shfl_sync(0xffffffffU, value, 0, width);
}

// dtype-agnostic state accessors (fp32/fp16/bf16 state pools).
template <typename state_t>
__device__ __forceinline__ float tsuki_luna_load_state(const state_t* ptr, int64_t index) {
  return static_cast<float>(ptr[index]);
}

template <>
__device__ __forceinline__ float tsuki_luna_load_state<__half>(const __half* ptr, int64_t index) {
  return __half2float(ptr[index]);
}

template <>
__device__ __forceinline__ float tsuki_luna_load_state<__nv_bfloat16>(const __nv_bfloat16* ptr,
                                                                      int64_t index) {
  return __bfloat162float(ptr[index]);
}

template <typename state_t>
__device__ __forceinline__ void tsuki_luna_store_state(state_t* ptr, int64_t index, float value) {
  ptr[index] = static_cast<state_t>(value);
}

template <>
__device__ __forceinline__ void tsuki_luna_store_state<__half>(__half* ptr, int64_t index, float value) {
  ptr[index] = __float2half(value);
}

template <>
__device__ __forceinline__ void tsuki_luna_store_state<__nv_bfloat16>(__nv_bfloat16* ptr, int64_t index,
                                                                      float value) {
  ptr[index] = __float2bfloat16(value);
}

// int32/int64 index readers: the index arrays are read once per CTA, so the
// dtype is a runtime branch rather than an extra template dimension.
__device__ __forceinline__ int64_t tsuki_luna_load_index(const int32_t* p32,
                                                         const int64_t* p64,
                                                         int64_t i) {
  return p64 != nullptr ? static_cast<int64_t>(p64[i]) : static_cast<int64_t>(p32[i]);
}

// Launch-shape selector for the chunk-prefill kernel. The grid is
// (v_heads, num_sequences, z): the z dimension tiles the V=128 state columns
// into (128 / COLS) column groups, packed groups_per_warp=2 per warp and
// column_groups_per_block (cpb) warps per CTA, so the total CTA count is
// v_heads * num_sequences * ceil(128 / (COLS * 2 * cpb)). On an 80-SM V100
// the grid needs >= ~128 CTAs to saturate the device, so the selector picks
// the narrow COLS=2 instantiation (16 state floats per thread -- half the
// register pressure of COLS=4 -- and 64 column groups, i.e. 32
// warp-column-groups per v-head) whenever the head*sequence count is too
// small for the wide tiling to fill the device.
// SGLANG_TSUKI_SM70_GDN_CHUNK_COLUMN_GROUPS_PER_BLOCK pins cpb (1/2/4/8)
// without touching the COLS choice.
struct tsuki_launch_config {
  int cols;                     // template COLS: 2 or 4
  int column_groups_per_block;  // blockDim.y (cpb)
};

tsuki_launch_config tsuki_select_launch_config(int v_heads, int num_sequences) {
  const char* raw = std::getenv("SGLANG_TSUKI_SM70_GDN_CHUNK_COLUMN_GROUPS_PER_BLOCK");
  int forced_groups = 0;
  if (raw != nullptr && raw[0] != '\0') {
    forced_groups = std::atoi(raw);
    TORCH_CHECK(forced_groups == 1 || forced_groups == 2 || forced_groups == 4 ||
                    forced_groups == 8,
                "SGLANG_TSUKI_SM70_GDN_CHUNK_COLUMN_GROUPS_PER_BLOCK must be one of "
                "1, 2, 4, 8");
  }

  const int64_t head_units = static_cast<int64_t>(v_heads) * num_sequences;
  tsuki_launch_config config;
  if (head_units <= 16) {
    // Few head*sequence units: COLS=2 doubles the column groups (64), so a
    // single-warp CTA (cpb=1 -- no cross-warp stalls, zero wasted warps)
    // still launches >= 128 CTAs (z=32) at half the state registers.
    config.cols = 2;
    config.column_groups_per_block = 1;
  } else if (head_units <= 32) {
    // Moderate head*sequence count: COLS=4 with cpb=1 already reaches 16
    // z-groups per head (>= 128 total CTAs).
    config.cols = 4;
    config.column_groups_per_block = 1;
  } else {
    // Many head*sequence units: with COLS=4, cpb=1 gives 16 z-groups per
    // head, so total_ctas = 16 * head_units >= 128 for any head_units > 32.
    config.cols = 4;
    config.column_groups_per_block = 1;
  }
  if (forced_groups != 0) {
    config.column_groups_per_block = forced_groups;
  }
  return config;
}

// ---------------------------------------------------------------------------
// Single-launch chunk-prefill GDN forward (SM70 / Tesla V100)
// ---------------------------------------------------------------------------
// Grid: (v_heads, sequences, z column groups), block: (32, cpb). Each
// WIDTH=16-thread subgroup owns COLS columns of the [V, K] state; each lane
// holds rows_per_lane = K / WIDTH = 8 rows, so the full [128, 128] fp32 state
// is spread over COLS * 8 registers per thread (32 for COLS=4, 16 for the
// narrow COLS=2 instantiation). The token loop runs to completion inside
// this one kernel: zero intermediate h/w/u HBM buffers.
template <typename scalar_t, typename state_t, int K, int V, int COLS, int WIDTH,
          bool USE_QK_L2NORM, bool IS_VARLEN>
__global__ void tsuki_luna_moon_gdn_chunk_prefill_kernel(
    const scalar_t* __restrict__ q,        // [B, T, Hq, K] / varlen [1, T, Hq, K]
    const scalar_t* __restrict__ k,        // [B, T, Hq, K]
    const scalar_t* __restrict__ v,        // [B, T, Hv, V]
    const float* __restrict__ g,           // [B, T, Hv] log-space decay
    const float* __restrict__ beta,        // [B, T, Hv]
    const state_t* __restrict__ initial_state,  // [N, Hv, V, K] or null
    const int32_t* __restrict__ indices_i32,    // [N], -1 sentinel, or null
    const int64_t* __restrict__ indices_i64,    // [N], -1 sentinel, or null
    int64_t state_slot_stride,                  // elements per slot
    int64_t state_pool_size,                   // number of slots in the pool
    const int32_t* __restrict__ cu_i32,         // [N + 1] or null
    const int64_t* __restrict__ cu_i64,         // [N + 1] or null
    scalar_t* __restrict__ output,        // [B, T, Hv, V]
    float* __restrict__ track_state,      // [N, Hv, V, K] fp32 snapshot or null
    const int32_t* __restrict__ track_chunk_i32,  // [N] chunk idx or null
    const int64_t* __restrict__ track_chunk_i64,  // [N] chunk idx or null
    int64_t track_slot_stride,            // elements per sequence in track_state
    int tokens,
    int q_heads,
    int v_heads,
    float scale,
    int inplace_update) {
  static_assert(K % WIDTH == 0);
  constexpr int subgroups_per_warp = 32 / WIDTH;
  constexpr int rows_per_lane = K / WIDTH;

  const int hv = blockIdx.x;
  const int n = blockIdx.y;
  const int subgroup = threadIdx.x / WIDTH;
  const int lane = threadIdx.x % WIDTH;
  const int group_base =
      (blockIdx.z * blockDim.y + threadIdx.y) * subgroups_per_warp + subgroup;
  const int col_base = group_base * COLS;
  const int hq = hv / (v_heads / q_heads);

  int seq_start = 0;
  int seq_end = tokens;
  if (IS_VARLEN) {
    seq_start = static_cast<int>(tsuki_luna_load_index(cu_i32, cu_i64, n));
    seq_end = static_cast<int>(tsuki_luna_load_index(cu_i32, cu_i64, n + 1));
  }

  // Resolve this sequence's state slot once; -1 (or no state) means zero.
  int64_t slot = -1;
  if (initial_state != nullptr) {
    if (indices_i32 != nullptr || indices_i64 != nullptr) {
      slot = tsuki_luna_load_index(indices_i32, indices_i64, n);
    } else {
      slot = static_cast<int64_t>(n);
    }
  }
  // Bounds-check the slot so a stale/corrupt positive index can never read or
  // write out of bounds: an out-of-range slot degrades to a zero initial state
  // and no write-back instead of an OOB access.
  const bool has_state =
      (initial_state != nullptr) && (slot >= 0) && (slot < state_pool_size);

  float state_shard[COLS][rows_per_lane];
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int col = col_base + c;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      float value = 0.0F;
      if (col < V && has_state) {
        const int64_t state_index =
            slot * state_slot_stride + (static_cast<int64_t>(hv) * V + col) * K + row;
        value = tsuki_luna_load_state(initial_state, state_index);
      }
      state_shard[c][r] = value;
    }
  }

  int64_t track_token = -1;
  if (track_state != nullptr &&
      (track_chunk_i32 != nullptr || track_chunk_i64 != nullptr)) {
    const int64_t tc =
        tsuki_luna_load_index(track_chunk_i32, track_chunk_i64, n);
    if (tc >= 0) {
      // Match chunk_delta_h: store state BEFORE processing chunk `tc` (64 tok/chunk).
      track_token = static_cast<int64_t>(seq_start) + tc * 64;
    }
  }

  for (int t = seq_start; t < seq_end; ++t) {
    if (static_cast<int64_t>(t) == track_token) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const int col = col_base + c;
        if (col < V) {
#pragma unroll
          for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r * WIDTH + lane;
            const int64_t ts_idx =
                static_cast<int64_t>(n) * track_slot_stride +
                (static_cast<int64_t>(hv) * V + col) * K + row;
            track_state[ts_idx] = state_shard[c][r];
          }
        }
      }
    }
    // Varlen inputs are flattened [1, T, H, D]: the global token index t
    // addresses them directly. Batch inputs address token t of batch n.
    const int64_t tok_base =
        IS_VARLEN ? static_cast<int64_t>(t)
                  : (static_cast<int64_t>(n) * tokens + t);
    const int64_t gate_index = tok_base * v_heads + hv;
    float gate_value = 0.0F;
    float beta_value = 0.0F;
    if (threadIdx.x == 0) {
      const float gate_raw = g[gate_index];
      gate_value = __expf(gate_raw);
      beta_value = beta[gate_index];
    }
    gate_value = __shfl_sync(0xffffffffU, gate_value, 0);
    beta_value = __shfl_sync(0xffffffffU, beta_value, 0);

    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    float q_norm = 0.0F;
    float k_norm = 0.0F;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      const int64_t qk_index = (tok_base * q_heads + hq) * K + row;
      const float q_value = static_cast<float>(q[qk_index]);
      const float k_value = static_cast<float>(k[qk_index]);
      q_reg[r] = q_value;
      k_reg[r] = k_value;
      if (USE_QK_L2NORM) {
        q_norm += q_value * q_value;
        k_norm += k_value * k_value;
      }
    }
    if (USE_QK_L2NORM) {
      q_norm = tsuki_luna_subgroup_broadcast(
          tsuki_luna_subgroup_sum(q_norm, WIDTH), WIDTH);
      k_norm = tsuki_luna_subgroup_broadcast(
          tsuki_luna_subgroup_sum(k_norm, WIDTH), WIDTH);
      const float q_inv = rsqrtf(q_norm + 1.0e-6F);
      const float k_inv = rsqrtf(k_norm + 1.0e-6F);
#pragma unroll
      for (int r = 0; r < rows_per_lane; ++r) {
        q_reg[r] *= q_inv;
        k_reg[r] *= k_inv;
      }
    }

    float kv_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      kv_partial[c] = 0.0F;
    }
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        kv_partial[c] += state_shard[c][r] * k_reg[r];
      }
    }

    float delta[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const int col = col_base + c;
      const float kv_col = tsuki_luna_subgroup_sum(kv_partial[c], WIDTH);
      float delta_value = 0.0F;
      if (lane == 0 && col < V) {
        const int64_t v_index = (tok_base * v_heads + hv) * V + col;
        delta_value =
            (static_cast<float>(v[v_index]) - gate_value * kv_col) * beta_value;
      }
      delta[c] = tsuki_luna_subgroup_broadcast(delta_value, WIDTH);
    }

    float attn_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      attn_partial[c] = 0.0F;
    }
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const float new_state =
            fmaf(k_reg[r], delta[c], gate_value * state_shard[c][r]);
        state_shard[c][r] = new_state;
        attn_partial[c] += new_state * q_reg[r];
      }
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      attn_partial[c] = tsuki_luna_subgroup_sum(attn_partial[c], WIDTH);
    }
    if (lane == 0) {
      const int64_t out_base = (tok_base * v_heads + hv) * V;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const int col = col_base + c;
        if (col < V) {
          output[out_base + col] = static_cast<scalar_t>(attn_partial[c] * scale);
        }
      }
    }
  }

  // Final state write-back (inplace_update). Each (slot, hv, v-tile) is owned
  // by exactly one CTA, so in-place updates are race-free; a -1 sentinel slot
  // never writes.
  if (inplace_update && has_state) {
    state_t* write_base = const_cast<state_t*>(initial_state);
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const int col = col_base + c;
#pragma unroll
      for (int r = 0; r < rows_per_lane; ++r) {
        const int row = r * WIDTH + lane;
        if (col < V) {
          const int64_t state_index =
              slot * state_slot_stride + (static_cast<int64_t>(hv) * V + col) * K + row;
          tsuki_luna_store_state(write_base, state_index, state_shard[c][r]);
        }
      }
    }
  }
}

template <typename scalar_t, typename state_t>
void tsuki_luna_launch_chunk_prefill(
    const scalar_t* q,
    const scalar_t* k,
    const scalar_t* v,
    const float* g,
    const float* beta,
    const state_t* initial_state,
    const int32_t* indices_i32,
    const int64_t* indices_i64,
    int64_t state_slot_stride,
    int64_t state_pool_size,
    const int32_t* cu_i32,
    const int64_t* cu_i64,
    scalar_t* output,
    float* track_state,
    const int32_t* track_chunk_i32,
    const int64_t* track_chunk_i64,
    int64_t track_slot_stride,
    int tokens,
    int q_heads,
    int v_heads,
    float scale,
    bool use_qk_l2norm_in_kernel,
    bool inplace_update,
    bool is_varlen,
    int num_sequences,
    cudaStream_t stream) {
  constexpr int K = 128;
  constexpr int V = 128;
  constexpr int width = 16;
  constexpr int groups_per_warp = 32 / width;
  const tsuki_launch_config launch_config =
      tsuki_select_launch_config(v_heads, num_sequences);
  const int cols = launch_config.cols;
  const int column_groups_per_block = launch_config.column_groups_per_block;
  const dim3 block(32, column_groups_per_block);
  const int groups = (V + cols - 1) / cols;
  const int z =
      (groups + column_groups_per_block * groups_per_warp - 1) /
      (column_groups_per_block * groups_per_warp);
  const dim3 grid(static_cast<unsigned>(v_heads),
                  static_cast<unsigned>(num_sequences),
                  static_cast<unsigned>(z));
  auto tsuki_launch_with_cols = [&](auto cols_tag) {
    constexpr int cols_c = decltype(cols_tag)::value;
    if (is_varlen) {
      if (use_qk_l2norm_in_kernel) {
        tsuki_luna_moon_gdn_chunk_prefill_kernel<scalar_t, state_t, K, V, cols_c, width, true, true>
            <<<grid, block, 0, stream>>>(q, k, v, g, beta, initial_state, indices_i32,
                                         indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
                                         output, track_state, track_chunk_i32, track_chunk_i64,
                                         track_slot_stride, tokens, q_heads, v_heads, scale,
                                         inplace_update ? 1 : 0);
      } else {
        tsuki_luna_moon_gdn_chunk_prefill_kernel<scalar_t, state_t, K, V, cols_c, width, false, true>
            <<<grid, block, 0, stream>>>(q, k, v, g, beta, initial_state, indices_i32,
                                         indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
                                         output, track_state, track_chunk_i32, track_chunk_i64,
                                         track_slot_stride, tokens, q_heads, v_heads, scale,
                                         inplace_update ? 1 : 0);
      }
    } else {
      if (use_qk_l2norm_in_kernel) {
        tsuki_luna_moon_gdn_chunk_prefill_kernel<scalar_t, state_t, K, V, cols_c, width, true, false>
            <<<grid, block, 0, stream>>>(q, k, v, g, beta, initial_state, indices_i32,
                                         indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
                                         output, track_state, track_chunk_i32, track_chunk_i64,
                                         track_slot_stride, tokens, q_heads, v_heads, scale,
                                         inplace_update ? 1 : 0);
      } else {
        tsuki_luna_moon_gdn_chunk_prefill_kernel<scalar_t, state_t, K, V, cols_c, width, false, false>
            <<<grid, block, 0, stream>>>(q, k, v, g, beta, initial_state, indices_i32,
                                         indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
                                         output, track_state, track_chunk_i32, track_chunk_i64,
                                         track_slot_stride, tokens, q_heads, v_heads, scale,
                                         inplace_update ? 1 : 0);
      }
    }
  };
  if (cols == 2) {
    tsuki_launch_with_cols(std::integral_constant<int, 2>{});
  } else {
    tsuki_launch_with_cols(std::integral_constant<int, 4>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

""" + _SIG_CHUNK_PREFILL + r""" {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && g.is_cuda() &&
                  beta.is_cuda(),
              "tsuki_sm70_gdn_chunk_prefill: all tensors must be CUDA");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() &&
                  q.scalar_type() == v.scalar_type() &&
                  (q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16 ||
                   q.scalar_type() == at::kFloat),
              "tsuki_sm70_gdn_chunk_prefill: q/k/v must be fp16, bf16, or fp32 of one dtype");
  TORCH_CHECK(g.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat,
              "tsuki_sm70_gdn_chunk_prefill: g and beta must be fp32");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  g.is_contiguous() && beta.is_contiguous(),
              "tsuki_sm70_gdn_chunk_prefill: contiguous tensors required");

  const int64_t batch = q.size(0);
  const int64_t tokens = q.size(1);
  const int64_t q_heads = q.size(2);
  const int64_t k_dim = q.size(3);
  TORCH_CHECK(q.sizes() == k.sizes(), "tsuki_sm70_gdn_chunk_prefill: q and k shapes must match");
  TORCH_CHECK(v.size(0) == batch && v.size(1) == tokens,
              "tsuki_sm70_gdn_chunk_prefill: v must have shape [B, T, Hv, V]");
  const int64_t v_heads = v.size(2);
  const int64_t v_dim = v.size(3);
  TORCH_CHECK(k_dim == 128 && v_dim == 128,
              "tsuki_sm70_gdn_chunk_prefill: K=V=128 required");
  TORCH_CHECK(q_heads > 0 && v_heads % q_heads == 0,
              "tsuki_sm70_gdn_chunk_prefill: Hv must be divisible by Hq");
  TORCH_CHECK(g.dim() == 3 && g.size(0) == batch && g.size(1) == tokens &&
                  g.size(2) == v_heads && beta.sizes() == g.sizes(),
              "tsuki_sm70_gdn_chunk_prefill: g/beta must have shape [B, T, Hv]");

  const bool is_varlen = cu_seqlens.has_value();
  int64_t num_sequences;
  if (is_varlen) {
    TORCH_CHECK(batch == 1,
                "tsuki_sm70_gdn_chunk_prefill: varlen inputs must have batch size 1");
    const auto& cu = *cu_seqlens;
    TORCH_CHECK(cu.is_cuda() && cu.device() == q.device() &&
                    (cu.scalar_type() == at::kInt || cu.scalar_type() == at::kLong) &&
                    cu.is_contiguous() && cu.numel() >= 2,
                "tsuki_sm70_gdn_chunk_prefill: cu_seqlens must be [N+1] int32/int64 on q's device");
    num_sequences = cu.numel() - 1;
  } else {
    num_sequences = batch;
  }

  const void* initial_ptr = nullptr;
  at::ScalarType state_dtype = torch::kFloat32;
  int64_t state_slot_stride = 0;
  int64_t state_pool_size = 0;
  if (initial_state.has_value() && initial_state.value().defined()) {
    const auto& h0 = *initial_state;
    TORCH_CHECK(h0.is_cuda() && h0.device() == q.device(),
                "tsuki_sm70_gdn_chunk_prefill: initial_state must be on q's device");
    TORCH_CHECK(h0.scalar_type() == torch::kFloat32 ||
                    h0.scalar_type() == torch::kHalf ||
                    h0.scalar_type() == torch::kBFloat16,
                "tsuki_sm70_gdn_chunk_prefill: initial_state must be fp32, fp16, or bf16");
    const bool has_indices =
        initial_state_indices.has_value() && initial_state_indices.value().defined();
    TORCH_CHECK(h0.dim() == 4 &&
                    (has_indices ? h0.size(0) >= 1 : h0.size(0) == num_sequences) &&
                    h0.size(1) == v_heads && h0.size(2) == 128 && h0.size(3) == 128,
                "tsuki_sm70_gdn_chunk_prefill: initial_state must have shape [N_or_pool, Hv, V, K]");
    TORCH_CHECK(h0.stride(1) == 128 * 128 && h0.stride(2) == 128 && h0.stride(3) == 1 &&
                    h0.stride(0) >= h0.size(1) * h0.stride(1),
                "tsuki_sm70_gdn_chunk_prefill: initial_state slots must be contiguous "
                "[Hv, V, K] pages with a non-overlapping slot stride");
    initial_ptr = h0.data_ptr();
    state_dtype = h0.scalar_type();
    state_slot_stride = h0.stride(0);
    state_pool_size = h0.size(0);
  }

  const int32_t* indices_i32 = nullptr;
  const int64_t* indices_i64 = nullptr;
  if (initial_state_indices.has_value() &&
      initial_state_indices.value().defined()) {
    const auto& idx = *initial_state_indices;
    TORCH_CHECK(idx.is_cuda() && idx.device() == q.device() &&
                    (idx.scalar_type() == at::kInt || idx.scalar_type() == at::kLong) &&
                    idx.is_contiguous() && idx.dim() == 1 &&
                    idx.size(0) == num_sequences,
                "tsuki_sm70_gdn_chunk_prefill: initial_state_indices must be "
                "[N] int32/int64 on q's device (a -1 entry means no state)");
    if (idx.scalar_type() == at::kInt) {
      indices_i32 = idx.data_ptr<int>();
    } else {
      indices_i64 = idx.data_ptr<int64_t>();
    }
  }

  const int32_t* cu_i32 = nullptr;
  const int64_t* cu_i64 = nullptr;
  if (is_varlen) {
    const auto& cu = *cu_seqlens;
    if (cu.scalar_type() == at::kInt) {
      cu_i32 = cu.data_ptr<int32_t>();
    } else {
      cu_i64 = cu.data_ptr<int64_t>();
    }
  }

  float* track_ptr = nullptr;
  const int32_t* track_chunk_i32 = nullptr;
  const int64_t* track_chunk_i64 = nullptr;
  int64_t track_slot_stride = 0;
  const bool has_track_state =
      track_state.has_value() && track_state.value().defined();
  const bool has_track_chunk =
      track_chunk_idx.has_value() && track_chunk_idx.value().defined();
  TORCH_CHECK(has_track_state == has_track_chunk,
              "tsuki_sm70_gdn_chunk_prefill: track_state and track_chunk_idx "
              "must be passed together");
  if (has_track_state) {
    const auto& ts = *track_state;
    const auto& tc = *track_chunk_idx;
    TORCH_CHECK(ts.is_cuda() && ts.device() == q.device() &&
                    ts.scalar_type() == torch::kFloat32 && ts.is_contiguous() &&
                    ts.dim() == 4 && ts.size(0) == num_sequences &&
                    ts.size(1) == v_heads && ts.size(2) == 128 &&
                    ts.size(3) == 128,
                "tsuki_sm70_gdn_chunk_prefill: track_state must be contiguous "
                "fp32 [N, Hv, 128, 128] on q's device");
    TORCH_CHECK(tc.is_cuda() && tc.device() == q.device() &&
                    (tc.scalar_type() == at::kInt ||
                     tc.scalar_type() == at::kLong) &&
                    tc.is_contiguous() && tc.dim() == 1 &&
                    tc.size(0) == num_sequences,
                "tsuki_sm70_gdn_chunk_prefill: track_chunk_idx must be "
                "contiguous [N] int32/int64 on q's device");
    track_ptr = ts.data_ptr<float>();
    track_slot_stride = ts.stride(0);
    if (tc.scalar_type() == at::kInt) {
      track_chunk_i32 = tc.data_ptr<int32_t>();
    } else {
      track_chunk_i64 = tc.data_ptr<int64_t>();
    }
  }

  auto output = torch::empty_like(v);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(q.get_device()).stream();

  const int64_t tokens_i = static_cast<int64_t>(tokens);
  const int64_t q_heads_i = static_cast<int64_t>(q_heads);
  const int64_t v_heads_i = static_cast<int64_t>(v_heads);
  const int64_t num_sequences_i = static_cast<int64_t>(num_sequences);
  TORCH_CHECK(tokens_i <= static_cast<int64_t>(std::numeric_limits<int>::max()) &&
                  q_heads_i <= static_cast<int64_t>(std::numeric_limits<int>::max()) &&
                  v_heads_i <= static_cast<int64_t>(std::numeric_limits<int>::max()) &&
                  num_sequences_i <= static_cast<int64_t>(std::numeric_limits<int>::max()),
              "tsuki_sm70_gdn_chunk_prefill: shapes exceed the int32 kernel limits");
  const int tokens_arg = static_cast<int>(tokens_i);
  const int q_heads_arg = static_cast<int>(q_heads_i);
  const int v_heads_arg = static_cast<int>(v_heads_i);
  const int num_sequences_arg = static_cast<int>(num_sequences_i);

  if (q.scalar_type() == at::kHalf) {
    if (state_dtype == torch::kFloat32) {
      tsuki_luna_launch_chunk_prefill<at::Half, float>(
          reinterpret_cast<const at::Half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const at::Half*>(k.data_ptr<at::Half>()),
          reinterpret_cast<const at::Half*>(v.data_ptr<at::Half>()), g.data_ptr<float>(),
          beta.data_ptr<float>(),
          initial_ptr == nullptr ? nullptr : reinterpret_cast<const float*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          reinterpret_cast<at::Half*>(output.data_ptr<at::Half>()),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg,
          q_heads_arg, v_heads_arg, static_cast<float>(scale),
          use_qk_l2norm_in_kernel, inplace_update, is_varlen, num_sequences_arg, stream);
    } else if (state_dtype == torch::kHalf) {
      tsuki_luna_launch_chunk_prefill<at::Half, at::Half>(
          reinterpret_cast<const at::Half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const at::Half*>(k.data_ptr<at::Half>()),
          reinterpret_cast<const at::Half*>(v.data_ptr<at::Half>()), g.data_ptr<float>(),
          beta.data_ptr<float>(),
          initial_ptr == nullptr
              ? nullptr
              : reinterpret_cast<const at::Half*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          reinterpret_cast<at::Half*>(output.data_ptr<at::Half>()),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg,
          q_heads_arg, v_heads_arg, static_cast<float>(scale),
          use_qk_l2norm_in_kernel, inplace_update, is_varlen, num_sequences_arg, stream);
    } else {
      tsuki_luna_launch_chunk_prefill<at::Half, at::BFloat16>(
          reinterpret_cast<const at::Half*>(q.data_ptr<at::Half>()),
          reinterpret_cast<const at::Half*>(k.data_ptr<at::Half>()),
          reinterpret_cast<const at::Half*>(v.data_ptr<at::Half>()), g.data_ptr<float>(),
          beta.data_ptr<float>(),
          initial_ptr == nullptr
              ? nullptr
              : reinterpret_cast<const at::BFloat16*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          reinterpret_cast<at::Half*>(output.data_ptr<at::Half>()),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg,
          q_heads_arg, v_heads_arg, static_cast<float>(scale),
          use_qk_l2norm_in_kernel, inplace_update, is_varlen, num_sequences_arg, stream);
    }
  } else if (q.scalar_type() == at::kBFloat16) {
    if (state_dtype == torch::kFloat32) {
      tsuki_luna_launch_chunk_prefill<at::BFloat16, float>(
          reinterpret_cast<const at::BFloat16*>(q.data_ptr<at::BFloat16>()),
          reinterpret_cast<const at::BFloat16*>(k.data_ptr<at::BFloat16>()),
          reinterpret_cast<const at::BFloat16*>(v.data_ptr<at::BFloat16>()),
          g.data_ptr<float>(), beta.data_ptr<float>(),
          initial_ptr == nullptr ? nullptr : reinterpret_cast<const float*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          reinterpret_cast<at::BFloat16*>(output.data_ptr<at::BFloat16>()),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg,
          q_heads_arg, v_heads_arg, static_cast<float>(scale),
          use_qk_l2norm_in_kernel, inplace_update, is_varlen, num_sequences_arg, stream);
    } else if (state_dtype == torch::kHalf) {
      tsuki_luna_launch_chunk_prefill<at::BFloat16, at::Half>(
          reinterpret_cast<const at::BFloat16*>(q.data_ptr<at::BFloat16>()),
          reinterpret_cast<const at::BFloat16*>(k.data_ptr<at::BFloat16>()),
          reinterpret_cast<const at::BFloat16*>(v.data_ptr<at::BFloat16>()),
          g.data_ptr<float>(), beta.data_ptr<float>(),
          initial_ptr == nullptr
              ? nullptr
              : reinterpret_cast<const at::Half*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          reinterpret_cast<at::BFloat16*>(output.data_ptr<at::BFloat16>()),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg,
          q_heads_arg, v_heads_arg, static_cast<float>(scale),
          use_qk_l2norm_in_kernel, inplace_update, is_varlen, num_sequences_arg, stream);
    } else {
      tsuki_luna_launch_chunk_prefill<at::BFloat16, at::BFloat16>(
          reinterpret_cast<const at::BFloat16*>(q.data_ptr<at::BFloat16>()),
          reinterpret_cast<const at::BFloat16*>(k.data_ptr<at::BFloat16>()),
          reinterpret_cast<const at::BFloat16*>(v.data_ptr<at::BFloat16>()),
          g.data_ptr<float>(), beta.data_ptr<float>(),
          initial_ptr == nullptr
              ? nullptr
              : reinterpret_cast<const at::BFloat16*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          reinterpret_cast<at::BFloat16*>(output.data_ptr<at::BFloat16>()),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg,
          q_heads_arg, v_heads_arg, static_cast<float>(scale),
          use_qk_l2norm_in_kernel, inplace_update, is_varlen, num_sequences_arg, stream);
    }
  } else {
    if (state_dtype == torch::kFloat32) {
      tsuki_luna_launch_chunk_prefill<float, float>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
          g.data_ptr<float>(), beta.data_ptr<float>(),
          initial_ptr == nullptr ? nullptr : reinterpret_cast<const float*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          output.data_ptr<float>(),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg, q_heads_arg, v_heads_arg,
          static_cast<float>(scale), use_qk_l2norm_in_kernel, inplace_update,
          is_varlen, num_sequences_arg, stream);
    } else if (state_dtype == torch::kHalf) {
      tsuki_luna_launch_chunk_prefill<float, at::Half>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
          g.data_ptr<float>(), beta.data_ptr<float>(),
          initial_ptr == nullptr
              ? nullptr
              : reinterpret_cast<const at::Half*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          output.data_ptr<float>(),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg, q_heads_arg, v_heads_arg,
          static_cast<float>(scale), use_qk_l2norm_in_kernel, inplace_update,
          is_varlen, num_sequences_arg, stream);
    } else {
      tsuki_luna_launch_chunk_prefill<float, at::BFloat16>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
          g.data_ptr<float>(), beta.data_ptr<float>(),
          initial_ptr == nullptr
              ? nullptr
              : reinterpret_cast<const at::BFloat16*>(initial_ptr),
          indices_i32, indices_i64, state_slot_stride, state_pool_size, cu_i32, cu_i64,
          output.data_ptr<float>(),
          track_ptr, track_chunk_i32, track_chunk_i64, track_slot_stride,
          tokens_arg, q_heads_arg, v_heads_arg,
          static_cast<float>(scale), use_qk_l2norm_in_kernel, inplace_update,
          is_varlen, num_sequences_arg, stream);
    }
  }

  torch::Tensor final_state;
  if (inplace_update && initial_state.has_value() &&
      initial_state.value().defined()) {
    final_state = *initial_state;
  }
  return {output, final_state};
}
"""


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


def _disabled_by_env() -> bool:
    """True when SGLANG_DISABLE_TSUKI_SM70_GDN_CHUNK forces the fallback."""
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


# Module-global handle set only on a successful build. It lets the hot path
# skip even calling into the cached builder while a CUDA Graph is capturing
# (compiling inside a capture would poison it). None = not built (yet).
_loaded_ext = None


@functools.lru_cache(maxsize=1)
@contextmanager
def _tsuki_jit_build_lock(ext_name: str):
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
    """Compile (once) and return the SM70 chunk-prefill extension, or None.

    None is returned -- never an exception -- when the env escape hatch is
    set, nvcc is missing, the build fails, HIP is active, CUDA is unavailable,
    or no visible device is SM70, so every caller keeps its fallback path.
    """
    global _loaded_ext
    if _disabled_by_env():
        return None
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if not _nvcc_available():
        return None
    if not _any_sm70_device():
        return None
    try:
        from torch.utils.cpp_extension import load_inline

        with _tsuki_jit_build_lock(_EXT_NAME):
            ext = load_inline(
                name=_EXT_NAME,
                cpp_sources=_SIG_CHUNK_PREFILL + ";",
                cuda_sources=_CUDA_KERNEL_SOURCE,
                functions=["tsuki_sm70_gdn_chunk_prefill_cuda"],
                extra_cuda_cflags=["-O3", f"-arch={_CUDA_ARCH}"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception as exc:
        logger.warning(
            "tsuki SM70 GDN chunk prefill build failed; staying on fallback: %s", exc
        )
        return None
    _loaded_ext = ext
    return ext


def _ext_or_none():
    if _loaded_ext is not None:
        return _loaded_ext
    if _is_stream_capturing():
        # Never start (or resume) a build inside a graph capture; the caller
        # just keeps its fallback path for this capture.
        return None
    return _build_ext()


def _warmup_tsuki_luna_chunk_prefill(ext) -> None:
    """One-shot launch of the chunk-prefill kernel on tiny dummy tensors.

    Runs only outside CUDA graph capture so neither lazy CUDA module loading
    nor first-launch JIT overhead can hit a later capture. Covers the varlen
    + L2-norm + in-place-update launch and the batch-mode no-state variant so
    both template families pay their first-launch cost up front.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    tsuki_q = torch.zeros((1, 2, 1, 128), dtype=torch.float16, device=device)
    tsuki_k = torch.zeros((1, 2, 1, 128), dtype=torch.float16, device=device)
    tsuki_v = torch.zeros((1, 2, 1, 128), dtype=torch.float16, device=device)
    tsuki_g = torch.zeros((1, 2, 1), dtype=torch.float32, device=device)
    tsuki_beta = torch.zeros((1, 2, 1), dtype=torch.float32, device=device)
    tsuki_state = torch.zeros((1, 1, 128, 128), dtype=torch.float32, device=device)
    tsuki_indices = torch.zeros((1,), dtype=torch.int32, device=device)
    tsuki_cu = torch.tensor([0, 2], dtype=torch.int32, device=device)
    ext.tsuki_sm70_gdn_chunk_prefill_cuda(
        tsuki_q,
        tsuki_k,
        tsuki_v,
        tsuki_g,
        tsuki_beta,
        tsuki_state,
        tsuki_indices,
        tsuki_cu,
        128.0**-0.5,
        True,
        True,
        None,
        None,
    )
    ext.tsuki_sm70_gdn_chunk_prefill_cuda(
        tsuki_q,
        tsuki_k,
        tsuki_v,
        tsuki_g,
        tsuki_beta,
        None,
        None,
        None,
        128.0**-0.5,
        False,
        False,
        None,
        None,
    )


def warmup_tsuki_sm70_gdn_chunk_prefill() -> bool:
    """Build (if needed) and warm the SM70 chunk-prefill kernel.

    Returns True when the extension is available (and warmed, unless a capture
    is already in flight), False when the extension could not be built or the
    env escape hatch is set. When a CUDA Graph capture is in progress and the
    extension is not yet built, this returns False without starting a build
    (compiling inside a capture would poison it).
    """
    if _disabled_by_env():
        return False
    ext = _ext_or_none()
    if ext is None:
        return False
    if _is_stream_capturing():
        # Extension already cached and a capture is in flight: report
        # availability without launching anything into the capture.
        return True
    try:
        _warmup_tsuki_luna_chunk_prefill(ext)
    except Exception:
        pass  # Warmup is best-effort; callers keep their fallback paths.
    return True


# ---------------------------------------------------------------------------
# Pure-PyTorch reference implementation (fallback + test oracle)
# ---------------------------------------------------------------------------


def _tsuki_luna_reference_chunk_prefill(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    initial_state_indices,
    cu_seqlens,
    use_qk_l2norm_in_kernel,
    inplace_update,
):
    """fp32 sequential GDN recurrence; valid on any device, any dtype.

    Mirrors fla's ``fused_recurrent_gated_delta_rule`` semantics (and the CUDA
    kernel's recurrence): decay first, then the beta-weighted delta update,
    with the output taken from the updated state. Note: unlike the CUDA path,
    this reference reads ``initial_state_indices``/``cu_seqlens`` on the host
    (device sync), so it is intended for correctness testing and non-graph
    fallback use only.
    """
    B, T, H, K = q.shape
    _, _, HV, V = v.shape
    device = q.device
    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    if use_qk_l2norm_in_kernel:
        qf = qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf / torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf * scale
    head_map = torch.arange(HV, device=device, dtype=torch.long) // (HV // H)

    if cu_seqlens is None:
        tsuki_sequences = [(b, 0, T) for b in range(B)]
    else:
        tsuki_cu = cu_seqlens.tolist()
        tsuki_sequences = [
            (i, tsuki_cu[i], tsuki_cu[i + 1]) for i in range(len(tsuki_cu) - 1)
        ]

    outputs = torch.empty((B, T, HV, V), dtype=v.dtype, device=device)
    for seq_i, start, end in tsuki_sequences:
        # Varlen inputs are flattened (B == 1): the batch index for g/v is
        # always 0, while the state slot is indexed by the sequence position.
        b = 0 if cu_seqlens is not None else seq_i
        if initial_state is not None:
            if initial_state_indices is not None:
                slot = int(initial_state_indices[seq_i])
            else:
                slot = seq_i
        else:
            slot = -1
        if slot >= 0:
            state = initial_state[slot].to(torch.float32)
        else:
            state = torch.zeros((HV, V, K), dtype=torch.float32, device=device)
        for t in range(start, end):
            state = state * torch.exp(g[b, t].to(torch.float32))[:, None, None]
            kf_t = kf[b, t][head_map]
            pred = torch.einsum("hvk,hk->hv", state, kf_t)
            delta = (v[b, t].to(torch.float32) - pred) * beta[b, t].to(torch.float32)[:, None]
            state = state + delta[:, :, None] * kf_t[:, None, :]
            qf_t = qf[b, t][head_map]
            outputs[b, t] = torch.einsum("hvk,hk->hv", state, qf_t).to(v.dtype)
        if inplace_update and slot >= 0:
            initial_state[slot] = state.to(initial_state.dtype)

    final_state = initial_state if (inplace_update and initial_state is not None) else None
    return outputs, final_state


# ---------------------------------------------------------------------------
# Public capability check (cheap host-side predicate, never raises)
# ---------------------------------------------------------------------------


def tsuki_sm70_gdn_chunk_prefill_supported(
    q,
    k,
    v,
    g,
    beta,
    initial_state=None,
    initial_state_indices=None,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel: bool = False,
    inplace_update: bool = True,
    track_state=None,
    track_chunk_idx=None,
) -> bool:
    """True when the CUDA chunk-prefill kernel can run on these tensors."""
    if _disabled_by_env():
        return False
    if torch.version.hip is not None:
        return False
    if not torch.cuda.is_available():
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda and g.is_cuda and beta.is_cuda):
        return False
    if not _is_sm70_device(q.device):
        return False
    if _ext_or_none() is None:
        return False
    if q.dtype is not torch.float16 or k.dtype is not torch.float16:
        return False
    if v.dtype is not torch.float16:
        return False
    if g.dtype is not torch.float32 or beta.dtype is not torch.float32:
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or q.shape != k.shape:
        return False
    if q.shape[-1] != 128 or v.shape[-1] != 128:
        return False
    batch, tokens, q_heads, _ = q.shape
    _, _, v_heads, _ = v.shape
    if v.shape[0] != batch or v.shape[1] != tokens:
        return False
    if q_heads == 0 or v_heads % q_heads != 0:
        return False
    if g.shape != (batch, tokens, v_heads) or beta.shape != (batch, tokens, v_heads):
        return False
    if not (
        q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and g.is_contiguous()
        and beta.is_contiguous()
    ):
        return False
    if cu_seqlens is not None:
        if batch != 1:
            return False
        if not cu_seqlens.is_cuda or cu_seqlens.device != q.device:
            return False
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            return False
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            return False
        if not cu_seqlens.is_contiguous():
            return False
        num_sequences = cu_seqlens.numel() - 1
    else:
        num_sequences = batch
    if initial_state is not None:
        if not initial_state.is_cuda:
            return False
        if initial_state.device != q.device:
            return False
        if initial_state.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return False
        if initial_state.ndim != 4:
            return False
        if initial_state_indices is None:
            if initial_state.shape[0] != num_sequences:
                return False
        elif initial_state.shape[0] < 1:
            return False
        if initial_state.shape[1] != v_heads:
            return False
        if initial_state.shape[2] != 128 or initial_state.shape[3] != 128:
            return False
        # Envelope-tolerant slot stride: each slot's [Hv, V, K] page must be
        # contiguous (mirrors fla's has_packed_slots).
        if not (
            initial_state.is_contiguous()
            or (
                initial_state.stride(1) == 128 * 128
                and initial_state.stride(2) == 128
                and initial_state.stride(3) == 1
                and initial_state.stride(0) >= 128 * 128 * v_heads
            )
        ):
            return False
    if initial_state_indices is not None:
        if not initial_state_indices.is_cuda or initial_state_indices.device != q.device:
            return False
        if initial_state_indices.dtype not in (torch.int32, torch.int64):
            return False
        if initial_state_indices.ndim != 1:
            return False
        if initial_state_indices.shape[0] != num_sequences:
            return False
        if not initial_state_indices.is_contiguous():
            return False
    if (track_state is None) != (track_chunk_idx is None):
        return False
    if track_state is not None:
        if not track_state.is_cuda or track_state.device != q.device:
            return False
        if track_state.dtype is not torch.float32 or not track_state.is_contiguous():
            return False
        if track_state.shape != (num_sequences, v_heads, 128, 128):
            return False
        if not track_chunk_idx.is_cuda or track_chunk_idx.device != q.device:
            return False
        if track_chunk_idx.dtype not in (torch.int32, torch.int64):
            return False
        if track_chunk_idx.ndim != 1 or track_chunk_idx.shape[0] != num_sequences:
            return False
        if not track_chunk_idx.is_contiguous():
            return False
    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def tsuki_sm70_gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    inplace_update: bool = True,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Single-launch SM70 chunk-prefill forward for the gated delta rule.

    Processes the whole token sequence in ONE kernel launch with the [V, K]
    fp32 recurrent state kept in per-thread registers (no intermediate
    h/w/u HBM buffers), matching fla ``chunk_gated_delta_rule`` semantics:

    Args:
        q: [B, T, Hq, 128] fp16 CUDA contiguous queries.
        k: [B, T, Hq, 128] fp16 CUDA contiguous keys (same shape as q).
        v: [B, T, Hv, 128] fp16 CUDA contiguous values, HV % Hq == 0.
        g: [B, T, Hv] fp32 CUDA contiguous log-space decay (gate = exp(g)).
        beta: [B, T, Hv] fp32 CUDA contiguous per-head betas.
        scale: attention scale (typically head_k_dim ** -0.5), applied to q.
        initial_state: optional [N, Hv, V, K] fp32/fp16/bf16 state pool; the
            slot stride may exceed the packed page (envelope-strided pools).
        initial_state_indices: optional [N] int32/int64 slot per sequence;
            a -1 entry means zero initial state and no write-back.
        cu_seqlens: optional [N + 1] int32/int64 for flattened varlen inputs
            (requires B == 1).
        use_qk_l2norm_in_kernel: normalize q/k rows in fp32 inside the kernel.
        inplace_update: write the final state back into ``initial_state``.

    Returns:
        (output, final_state) where output is [B, T, Hv, V] in v's dtype and
        final_state is ``initial_state`` (updated in place) when
        ``inplace_update=True`` and a state pool was given, else None. Falls
        back to a pure-PyTorch reference when the CUDA path is unavailable
        (non-SM70 device, missing nvcc, build failure, env escape hatch) or a
        CUDA Graph capture is in flight before the first build.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if not tsuki_sm70_gdn_chunk_prefill_supported(
        q,
        k,
        v,
        g,
        beta,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        inplace_update=inplace_update,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
    ):
        _log_tsuki_chunk_prefill_path_once("fallback")
        return _tsuki_luna_reference_chunk_prefill(
            q,
            k,
            v,
            g,
            beta,
            float(scale),
            initial_state,
            initial_state_indices,
            cu_seqlens,
            use_qk_l2norm_in_kernel,
            inplace_update,
        )
    _log_tsuki_chunk_prefill_path_once("fast")
    ext = _ext_or_none()
    output, final_state = ext.tsuki_sm70_gdn_chunk_prefill_cuda(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        initial_state_indices,
        cu_seqlens,
        float(scale),
        bool(use_qk_l2norm_in_kernel),
        bool(inplace_update),
        track_state,
        track_chunk_idx,
    )
    if final_state is None:
        final_state = None
    return output, final_state
