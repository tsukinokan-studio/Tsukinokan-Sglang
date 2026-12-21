# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Wave 4: standalone SM70 (Tesla V100) sampling & speculative-verify kernels.

Target path: python/sglang/kernels/ops/sampling/tsuki_sm70_sampling.py

This module is fully self-contained (stdlib + torch only) and ships three
hand-written CUDA JIT kernels under the ``tsukinokan_sm70_sampling``
extension:

* ``tsuki_sm70_top_k_renorm_probs`` -- exact top-k thresholding + renorm for
  ``[bs, V]`` fp32 probability rows with V <= 512K. One CTA per row, 1024
  threads. The k-th largest value is found by a four-pass 8-bit radix pivot
  search over order-preserving float keys (per-warp integer histograms merged
  in a fixed warp order, so the result is bit-deterministic), then a
  mask/sum pass and a divide pass replace the Triton fallback's
  torch.sort + two-kernel pipeline. Target: < 0.15 ms for bs=1..16,
  V=248320 (the Triton fallback measured 0.425 ms / 1.260 ms).

* ``tsuki_sm70_top_p_renorm_probs`` -- exact top-p thresholding + renorm with
  the same pivot semantics as FlashInfer / the Triton fallback: the smallest
  value v with mass(probs <= v) >= 1 - top_p, keeping all ties at the pivot.
  The pivot is found by a deterministic binary search over the 32-bit key
  space: each step computes mass(probs <= mid) with a fixed-order block
  reduction, so replays and TP ranks agree bit for bit.

* ``tsuki_sm70_tree_speculative_sampling_target_only`` -- the CUDA
  ``tree_speculative_sampling_target_only`` behavior (matching
  sglang's jit/include/sgl_kernel/speculative/sampling.cuh reference) with
  one CTA per request and no multi-launch overhead: thread 0 walks the draft
  tree (accept/reject, draft_probs write-back), then the whole block samples
  the bonus token from relu(q - p) by a fixed-order block reduction and a
  per-thread contiguous-chunk CDF inversion.

Semantics contract (matches sglang's Triton port and the FlashInfer kernels):

* Renorm outputs are fresh fp32 tensors; kept entries are divided by the
  kept-row sum (an all-zero row yields 0/0 -> NaN, exactly like the Triton
  fallback and FlashInfer).
* Tree verify mutates ``predicts``, ``accept_index``, ``accept_token_num``
  and ``draft_probs`` in place and returns None. ``threshold_acc`` is clamped
  to >= 1e-9 like the Triton wrapper.
* All kernels are CUDA Graph capture/replay safe: no host reads, no device
  synchronization, every shape decision from host-side metadata only.

The extension is compiled lazily through ``torch.utils.cpp_extension.load_inline``
and cached. When nvcc is missing, the compiler rejects ``-arch=sm_70``, the
visible devices are not SM70, or the build fails for any other reason, the
loader returns None, every ``tsuki_sm70_*_supported()`` check reports False,
and the public functions fall back to the Triton implementations so callers
keep working on any device.
"""

from __future__ import annotations

import functools
import os
import shutil
import tempfile
from contextlib import contextmanager

import torch

_EXT_NAME = "tsukinokan_sm70_sampling"

# The host entry points are declared once and reused verbatim as the pybind
# forward declarations *and* as the CUDA definitions, so the two sides can
# never drift apart (load_inline binds cpp_sources against cuda_sources
# byte-for-byte).
_SIG_TOP_K = """torch::Tensor tsuki_sm70_top_k_renorm_probs_cuda(
    torch::Tensor probs,
    torch::Tensor top_ks)"""

_SIG_TOP_P = """torch::Tensor tsuki_sm70_top_p_renorm_probs_cuda(
    torch::Tensor probs,
    torch::Tensor top_ps)"""

_SIG_TREE = """void tsuki_sm70_tree_speculative_sampling_target_only_cuda(
    torch::Tensor predicts,
    torch::Tensor accept_index,
    torch::Tensor accept_token_num,
    torch::Tensor candidates,
    torch::Tensor retrive_index,
    torch::Tensor retrive_next_token,
    torch::Tensor retrive_next_sibling,
    torch::Tensor uniform_samples,
    torch::Tensor uniform_samples_for_final_sampling,
    torch::Tensor target_probs,
    torch::Tensor draft_probs,
    double threshold_single,
    double threshold_acc)"""

_CUDA_CPP_SOURCES = (
    _SIG_TOP_K + ";\n\n" + _SIG_TOP_P + ";\n\n" + _SIG_TREE + ";"
)

_CUDA_KERNEL_SOURCE = r"""
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_runtime.h>

#include <cstdint>

namespace {

// ---------------------------------------------------------------------------
// Tsukinokan/moon-family device helpers
// ---------------------------------------------------------------------------

// Order-preserving uint32 key for any fp32 value: non-negative floats keep
// their bit pattern with the sign bit set, negatives are bitwise-complemented,
// so float ordering matches uint32 ordering exactly (including -0.0 < +0.0).
__device__ __forceinline__ uint32_t tsuki_moon_order_key(float x) {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Fixed-order block sum: warp shuffle reduction, then a serial (ascending
// warp index) fold of the per-warp sums by thread 0. Deterministic by
// construction; identical inputs always produce identical bits.
__device__ __forceinline__ float tsuki_luna_block_reduce_sum(
    float val, float* red, int nw) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    red[wid] = val;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.0f;
    for (int w = 0; w < nw; ++w) {
      s += red[w];
    }
    red[0] = s;
  }
  __syncthreads();
  return red[0];
}

// Phase 2+3 of both renorm kernels: mask with the pivot, accumulate the kept
// sum with a fixed-order block reduction, then divide by it.
template <int BLOCK_THREADS>
__device__ __forceinline__ void tsuki_luna_mask_and_renorm(
    const float* __restrict__ probs, float* __restrict__ out,
    int64_t row_off, int vocab, uint32_t pivot, float* red, int nw) {
  float local = 0.0f;
  for (int64_t i = threadIdx.x; i < vocab; i += BLOCK_THREADS) {
    float x = probs[row_off + i];
    float kept = (tsuki_moon_order_key(x) >= pivot) ? x : 0.0f;
    out[row_off + i] = kept;
    local += kept;
  }
  float total = tsuki_luna_block_reduce_sum(local, red, nw);
  for (int64_t i = threadIdx.x; i < vocab; i += BLOCK_THREADS) {
    out[row_off + i] = out[row_off + i] / total;
  }
}

// ---------------------------------------------------------------------------
// Top-k: four-pass 8-bit radix pivot search over order-preserving keys
// ---------------------------------------------------------------------------

template <int BLOCK_THREADS>
__global__ void tsuki_luna_topk_renorm_kernel(
    const float* __restrict__ probs, float* __restrict__ out,
    const int* __restrict__ top_ks, int vocab, int num_rows) {
  constexpr int NW = BLOCK_THREADS / 32;
  extern __shared__ float smem_raw[];
  // Layout: int hist[NW][256] | int merged[256] | int winner | int winner_above
  //         | float red[NW]
  int* hist = reinterpret_cast<int*>(smem_raw);
  int* merged = hist + NW * 256;
  int* winner_slot = merged + 256;
  int* winner_above_slot = winner_slot + 1;
  float* red = reinterpret_cast<float*>(winner_above_slot + 1);

  const int row = blockIdx.x;
  if (row >= num_rows) {
    return;
  }
  const int64_t row_off = static_cast<int64_t>(row) * vocab;
  int k = top_ks[row];
  k = k < 1 ? 1 : (k > vocab ? vocab : k);
  int remaining = k;

  uint32_t lo = 0u;
  uint32_t hi = 0xFFFFFFFFu;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    for (int i = threadIdx.x; i < NW * 256; i += BLOCK_THREADS) {
      hist[i] = 0;
    }
    __syncthreads();

    // One contiguous segment per warp; integer atomicAdd keeps the per-warp
    // bin sums deterministic regardless of atomic order (integer addition is
    // associative), and the merge below folds warps in ascending order.
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t seg = (vocab + NW - 1) / NW;
    const int64_t begin = static_cast<int64_t>(wid) * seg;
    const int64_t end = begin + seg < vocab ? begin + seg : vocab;
    for (int64_t i = begin + lane; i < end; i += 32) {
      uint32_t key = tsuki_moon_order_key(probs[row_off + i]);
      if (key >= lo && key <= hi) {
        atomicAdd(&hist[wid * 256 + ((key >> shift) & 0xFF)], 1);
      }
    }
    __syncthreads();

    if (threadIdx.x < 256) {
      int s = 0;
      for (int w = 0; w < NW; ++w) {
        s += hist[w * 256 + threadIdx.x];
      }
      merged[threadIdx.x] = s;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      int acc = 0;
      int win = -1;
      for (int b = 255; b >= 0; --b) {
        if (acc + merged[b] >= remaining) {
          win = b;
          break;
        }
        acc += merged[b];
      }
      winner_slot[0] = win;
      // Elements strictly above the winning bucket in this pass; the next
      // pass searches for the (remaining - acc)-th largest within it.
      winner_above_slot[0] = acc;
    }
    __syncthreads();

    const int win = winner_slot[0];
    remaining -= winner_above_slot[0];
    // Narrow to the winning byte: keep the fixed prefix, set the winning byte,
    // and free every bit below it.
    const uint32_t byte_mask = (0xFFu << shift);
    const uint32_t base =
        (lo & ~byte_mask) | (static_cast<uint32_t>(win) << shift);
    lo = base;
    hi = base | ((1u << shift) - 1u);
  }
  const uint32_t pivot = lo;

  tsuki_luna_mask_and_renorm<BLOCK_THREADS>(
      probs, out, row_off, vocab, pivot, red, NW);
}

// ---------------------------------------------------------------------------
// Top-p: deterministic binary search over the 32-bit key space
// ---------------------------------------------------------------------------

template <int BLOCK_THREADS>
__global__ void tsuki_luna_topp_kernel(
    const float* __restrict__ probs, float* __restrict__ out,
    const float* __restrict__ top_ps, int vocab, int num_rows) {
  constexpr int NW = BLOCK_THREADS / 32;
  extern __shared__ float smem_raw[];
  // Layout: float red[NW]. The binary-search bounds live in shared memory so
  // every thread sees the same [lo, hi] after each iteration.
  float* red = smem_raw;
  __shared__ uint32_t s_lo;
  __shared__ uint32_t s_hi;

  const int row = blockIdx.x;
  if (row >= num_rows) {
    return;
  }
  const int64_t row_off = static_cast<int64_t>(row) * vocab;
  const float target = 1.0f - top_ps[row];

  if (threadIdx.x == 0) {
    s_lo = 0u;
    s_hi = 0xFFFFFFFFu;
  }
  __syncthreads();
  for (int iter = 0; iter < 32; ++iter) {
    const uint32_t lo = s_lo;
    const uint32_t hi = s_hi;
    const uint32_t mid = lo + ((hi - lo) >> 1);
    // Deterministic mass(probs <= mid): per-thread strided accumulation,
    // then the fixed-order block reduction.
    float local = 0.0f;
    for (int64_t i = threadIdx.x; i < vocab; i += BLOCK_THREADS) {
      float x = probs[row_off + i];
      if (tsuki_moon_order_key(x) <= mid) {
        local += x;
      }
    }
    float mass = tsuki_luna_block_reduce_sum(local, red, NW);
    if (threadIdx.x == 0) {
      if (mass >= target) {
        s_hi = mid;
      } else {
        s_lo = mid + 1;
      }
    }
    __syncthreads();
  }
  const uint32_t pivot = s_lo;

  tsuki_luna_mask_and_renorm<BLOCK_THREADS>(
      probs, out, row_off, vocab, pivot, red, NW);
}

// ---------------------------------------------------------------------------
// Tree speculative sampling (target-only), one CTA per request
// ---------------------------------------------------------------------------

template <int BLOCK_THREADS>
__global__ void tsuki_luna_tree_spec_kernel(
    int32_t* __restrict__ predicts, int32_t* __restrict__ accept_index,
    int32_t* __restrict__ accept_token_num,
    const int64_t* __restrict__ candidates,
    const int64_t* __restrict__ retrive_index,
    const int64_t* __restrict__ retrive_next_token,
    const int64_t* __restrict__ retrive_next_sibling,
    const float* __restrict__ uniform_samples,
    const float* __restrict__ uniform_samples_for_final_sampling,
    const float* __restrict__ target_probs, float* __restrict__ draft_probs,
    int num_spec_tokens, int num_draft_tokens, int vocab,
    float threshold_single, float threshold_acc) {
  const int row = blockIdx.x;
  const int64_t tree_base = static_cast<int64_t>(row) * num_draft_tokens;
  const int64_t accept_base = static_cast<int64_t>(row) * num_spec_tokens;

  // Shared layout (dynamic): int walk_cur_row, int walk_num_accepted,
  // int walk_use_draft, int walk_last_accepted, int first_hit, int last_valid,
  // float red[NW], int chunk_sums[BLOCK_THREADS].
  extern __shared__ float smem_raw[];
  int* meta = reinterpret_cast<int*>(smem_raw);
  constexpr int NW = BLOCK_THREADS / 32;
  float* red = reinterpret_cast<float*>(meta + 6);
  int* chunk_sums = reinterpret_cast<int*>(red + NW);

  __shared__ int s_first_hit;
  __shared__ int s_last_valid;

  if (threadIdx.x == 0) {
    // ---- Tree walk (mirrors the CUDA reference and the Triton port) ----
    float prob_acc = 0.0f;
    int cur_row = 0;
    float coin = uniform_samples[tree_base];
    int last_accepted = static_cast<int>(retrive_index[tree_base]);
    accept_index[accept_base] = last_accepted;
    int num_accepted = 0;
    for (int j = 1; j < num_spec_tokens; ++j) {
      int cur_index = static_cast<int>(
          retrive_next_token[tree_base + cur_row]);
      while (cur_index != -1) {
        const int draft_index =
            static_cast<int>(retrive_index[tree_base + cur_index]);
        const int draft_token =
            static_cast<int>(candidates[tree_base + cur_index]);
        const int64_t row_off =
            (tree_base + cur_row) * static_cast<int64_t>(vocab);
        const float target_prob = target_probs[row_off + draft_token];
        prob_acc += target_prob;
        const bool accept =
            target_prob > 0.0f &&
            (coin < (prob_acc / threshold_acc) ||
             target_prob >= threshold_single);
        if (accept) {
          prob_acc = 0.0f;
          cur_row = cur_index;
          coin = uniform_samples[tree_base + cur_index];
          predicts[last_accepted] = draft_token;
          ++num_accepted;
          accept_index[accept_base + num_accepted] = draft_index;
          last_accepted = draft_index;
          break;
        } else {
          draft_probs[row_off + draft_token] = target_prob;
          cur_index =
              static_cast<int>(retrive_next_sibling[tree_base + cur_index]);
        }
      }
      if (cur_index == -1) {
        break;
      }
    }
    accept_token_num[row] = num_accepted;
    meta[0] = cur_row;
    meta[1] = num_accepted;
    meta[2] = (num_accepted != num_spec_tokens - 1) ? 1 : 0;
    meta[3] = last_accepted;
  }
  if (threadIdx.x == 1) {
    s_first_hit = vocab;
    s_last_valid = -1;
  }
  __syncthreads();

  const int cur_row = meta[0];
  const int num_accepted = meta[1];
  const bool use_draft = meta[2] != 0;
  const int last_accepted = meta[3];
  const int64_t row_off =
      (tree_base + cur_row) * static_cast<int64_t>(vocab);

  // ---- Phase 1: residual norm over relu(q - p) ----
  float local = 0.0f;
  for (int64_t i = threadIdx.x; i < vocab; i += BLOCK_THREADS) {
    const float q = target_probs[row_off + i];
    const float p = use_draft ? draft_probs[row_off + i] : 0.0f;
    local += fmaxf(q - p, 0.0f);
  }
  const float total = tsuki_luna_block_reduce_sum(local, red, NW);
  const float u = __fmul_rn(uniform_samples_for_final_sampling[row], total);

  // ---- Phase 2: contiguous per-thread chunks, exclusive prefix, CDF walk ----
  const int chunk = (vocab + BLOCK_THREADS - 1) / BLOCK_THREADS;
  const int64_t start = static_cast<int64_t>(threadIdx.x) * chunk;
  const int64_t end = start + chunk < vocab ? start + chunk : vocab;
  float my_sum = 0.0f;
  for (int64_t i = start; i < end; ++i) {
    const float q = target_probs[row_off + i];
    const float p = use_draft ? draft_probs[row_off + i] : 0.0f;
    my_sum += fmaxf(q - p, 0.0f);
  }
  chunk_sums[threadIdx.x] = __float_as_int(my_sum);
  __syncthreads();
  if (threadIdx.x == 0) {
    float run = 0.0f;
    for (int t = 0; t < BLOCK_THREADS; ++t) {
      const float s = __int_as_float(chunk_sums[t]);
      chunk_sums[t] = __float_as_int(run);
      run += s;
    }
  }
  __syncthreads();

  int first_hit = -1;
  int last_valid = -1;
  float run = __int_as_float(chunk_sums[threadIdx.x]);
  for (int64_t i = start; i < end; ++i) {
    const float q = target_probs[row_off + i];
    const float p = use_draft ? draft_probs[row_off + i] : 0.0f;
    const float val = fmaxf(q - p, 0.0f);
    if (val > 0.0f) {
      last_valid = static_cast<int>(i);
      run += val;
      if (run > u && first_hit == -1) {
        first_hit = static_cast<int>(i);
      }
    }
  }
  if (first_hit >= 0) {
    atomicMin(&s_first_hit, first_hit);
  }
  if (last_valid >= 0) {
    atomicMax(&s_last_valid, last_valid);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int sampled_id = -1;
    if (s_first_hit < vocab) {
      sampled_id = s_first_hit;
    } else if (s_last_valid >= 0) {
      sampled_id = s_last_valid;
    } else {
      sampled_id = vocab - 1;
    }
    predicts[last_accepted] = sampled_id;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------

torch::Tensor tsuki_sm70_top_k_renorm_probs_cuda(
    torch::Tensor probs, torch::Tensor top_ks) {
  TORCH_CHECK(probs.is_cuda() && probs.scalar_type() == at::kFloat &&
                  probs.dim() == 2 && probs.is_contiguous(),
              "tsuki_sm70_top_k_renorm_probs: probs must be a contiguous "
              "fp32 [bs, V] CUDA tensor");
  TORCH_CHECK(top_ks.is_cuda() && top_ks.scalar_type() == at::kInt &&
                  top_ks.dim() == 1 && top_ks.size(0) == probs.size(0) &&
                  top_ks.is_contiguous(),
              "tsuki_sm70_top_k_renorm_probs: top_ks must be a contiguous "
              "int32 [bs] CUDA tensor");
  const int64_t num_rows = probs.size(0);
  if (num_rows == 0) {
    return torch::empty_like(probs);
  }
  const int vocab = static_cast<int>(probs.size(1));
  TORCH_CHECK(vocab > 0, "tsuki_sm70_top_k_renorm_probs: vocab must be positive");
  torch::Tensor out = torch::empty_like(probs);
  constexpr int kThreads = 1024;
  // int hist[NW][256] + int merged[256] + int winner + int winner_above +
  // float red[NW]
  const size_t smem =
      (static_cast<size_t>(kThreads / 32) * 256 + 256 + 2) * sizeof(int) +
      (kThreads / 32) * sizeof(float);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(probs.get_device());
  tsuki_luna_topk_renorm_kernel<kThreads><<<static_cast<unsigned>(num_rows),
                                            kThreads, smem, stream>>>(
      probs.data_ptr<float>(), out.data_ptr<float>(),
      top_ks.data_ptr<int>(), vocab, static_cast<int>(num_rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor tsuki_sm70_top_p_renorm_probs_cuda(
    torch::Tensor probs, torch::Tensor top_ps) {
  TORCH_CHECK(probs.is_cuda() && probs.scalar_type() == at::kFloat &&
                  probs.dim() == 2 && probs.is_contiguous(),
              "tsuki_sm70_top_p_renorm_probs: probs must be a contiguous "
              "fp32 [bs, V] CUDA tensor");
  TORCH_CHECK(top_ps.is_cuda() && top_ps.scalar_type() == at::kFloat &&
                  top_ps.dim() == 1 && top_ps.size(0) == probs.size(0) &&
                  top_ps.is_contiguous(),
              "tsuki_sm70_top_p_renorm_probs: top_ps must be a contiguous "
              "fp32 [bs] CUDA tensor");
  const int64_t num_rows = probs.size(0);
  if (num_rows == 0) {
    return torch::empty_like(probs);
  }
  const int vocab = static_cast<int>(probs.size(1));
  TORCH_CHECK(vocab > 0, "tsuki_sm70_top_p_renorm_probs: vocab must be positive");
  torch::Tensor out = torch::empty_like(probs);
  constexpr int kThreads = 1024;
  // float red[NW]
  const size_t smem = (kThreads / 32) * sizeof(float);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(probs.get_device());
  tsuki_luna_topp_kernel<kThreads><<<static_cast<unsigned>(num_rows),
                                     kThreads, smem, stream>>>(
      probs.data_ptr<float>(), out.data_ptr<float>(),
      top_ps.data_ptr<float>(), vocab, static_cast<int>(num_rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void tsuki_sm70_tree_speculative_sampling_target_only_cuda(
    torch::Tensor predicts, torch::Tensor accept_index,
    torch::Tensor accept_token_num, torch::Tensor candidates,
    torch::Tensor retrive_index, torch::Tensor retrive_next_token,
    torch::Tensor retrive_next_sibling, torch::Tensor uniform_samples,
    torch::Tensor uniform_samples_for_final_sampling,
    torch::Tensor target_probs, torch::Tensor draft_probs,
    double threshold_single, double threshold_acc) {
  TORCH_CHECK(predicts.is_cuda() && predicts.scalar_type() == at::kInt &&
                  predicts.is_contiguous(),
              "tree_speculative_sampling_target_only: predicts must be "
              "contiguous int32 CUDA");
  TORCH_CHECK(accept_index.is_cuda() && accept_index.scalar_type() == at::kInt &&
                  accept_index.is_contiguous(),
              "tree_speculative_sampling_target_only: accept_index must be "
              "contiguous int32 CUDA");
  TORCH_CHECK(accept_token_num.is_cuda() &&
                  accept_token_num.scalar_type() == at::kInt &&
                  accept_token_num.is_contiguous(),
              "tree_speculative_sampling_target_only: accept_token_num must "
              "be contiguous int32 CUDA");
  TORCH_CHECK(candidates.is_cuda() && candidates.scalar_type() == at::kLong &&
                  candidates.is_contiguous(),
              "tree_speculative_sampling_target_only: candidates must be "
              "contiguous int64 CUDA");
  TORCH_CHECK(retrive_index.is_cuda() && retrive_index.scalar_type() == at::kLong &&
                  retrive_index.is_contiguous(),
              "tree_speculative_sampling_target_only: retrive_index must be "
              "contiguous int64 CUDA");
  TORCH_CHECK(retrive_next_token.is_cuda() &&
                  retrive_next_token.scalar_type() == at::kLong &&
                  retrive_next_token.is_contiguous(),
              "tree_speculative_sampling_target_only: retrive_next_token "
              "must be contiguous int64 CUDA");
  TORCH_CHECK(retrive_next_sibling.is_cuda() &&
                  retrive_next_sibling.scalar_type() == at::kLong &&
                  retrive_next_sibling.is_contiguous(),
              "tree_speculative_sampling_target_only: retrive_next_sibling "
              "must be contiguous int64 CUDA");
  TORCH_CHECK(uniform_samples.is_cuda() &&
                  uniform_samples.scalar_type() == at::kFloat &&
                  uniform_samples.is_contiguous(),
              "tree_speculative_sampling_target_only: uniform_samples must "
              "be contiguous fp32 CUDA");
  TORCH_CHECK(uniform_samples_for_final_sampling.is_cuda() &&
                  uniform_samples_for_final_sampling.scalar_type() == at::kFloat &&
                  uniform_samples_for_final_sampling.is_contiguous(),
              "tree_speculative_sampling_target_only: "
              "uniform_samples_for_final_sampling must be contiguous fp32 CUDA");
  TORCH_CHECK(target_probs.is_cuda() && target_probs.scalar_type() == at::kFloat &&
                  target_probs.is_contiguous(),
              "tree_speculative_sampling_target_only: target_probs must be "
              "contiguous fp32 CUDA");
  TORCH_CHECK(draft_probs.is_cuda() && draft_probs.scalar_type() == at::kFloat &&
                  draft_probs.is_contiguous(),
              "tree_speculative_sampling_target_only: draft_probs must be "
              "contiguous fp32 CUDA");

  const int64_t bs = target_probs.size(0);
  const int64_t num_draft_tokens = target_probs.size(1);
  const int64_t vocab = target_probs.size(2);
  const int64_t num_spec_tokens = accept_index.size(1);
  if (bs == 0) {
    return;
  }
  TORCH_CHECK(num_draft_tokens > 0 && num_spec_tokens > 0 && vocab > 0,
              "tree_speculative_sampling_target_only: draft, speculative "
              "and vocab sizes must be positive");

  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  // int meta[4] + int first_hit + int last_valid + float red[NW] +
  // int chunk_sums[BLOCK_THREADS]
  const size_t smem =
      (6 + kWarps + kThreads) * sizeof(int);
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(target_probs.get_device());
  const float ts = static_cast<float>(threshold_single);
  const float ta = threshold_acc < 1e-9 ? 1e-9f : static_cast<float>(threshold_acc);
  tsuki_luna_tree_spec_kernel<kThreads><<<static_cast<unsigned>(bs),
                                          kThreads, smem, stream>>>(
      predicts.data_ptr<int32_t>(), accept_index.data_ptr<int32_t>(),
      accept_token_num.data_ptr<int32_t>(), candidates.data_ptr<int64_t>(),
      retrive_index.data_ptr<int64_t>(),
      retrive_next_token.data_ptr<int64_t>(),
      retrive_next_sibling.data_ptr<int64_t>(),
      uniform_samples.data_ptr<float>(),
      uniform_samples_for_final_sampling.data_ptr<float>(),
      target_probs.data_ptr<float>(), draft_probs.data_ptr<float>(),
      static_cast<int>(num_spec_tokens),
      static_cast<int>(num_draft_tokens), static_cast<int>(vocab), ts, ta);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    """Compile (once) and return the SM70 sampling extension, or None if
    unavailable. None is returned -- never an exception -- when nvcc is
    missing, the build fails, HIP is active, CUDA is unavailable, or no
    visible device is SM70, so every caller keeps its fallback path."""
    global _loaded_ext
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
                cpp_sources=_CUDA_CPP_SOURCES,
                cuda_sources=_CUDA_KERNEL_SOURCE,
                functions=[
                    "tsuki_sm70_top_k_renorm_probs_cuda",
                    "tsuki_sm70_top_p_renorm_probs_cuda",
                    "tsuki_sm70_tree_speculative_sampling_target_only_cuda",
                ],
                extra_cuda_cflags=["-O3", "-arch=sm_70"],
                extra_cflags=["-O3"],
                verbose=False,
            )
    except Exception:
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


# ---------------------------------------------------------------------------
# Operand normalization helpers (host-side, cheap)
# ---------------------------------------------------------------------------


def _normalize_top_ks(probs: torch.Tensor, maybe_top_k_arr, top_k_val):
    """int32 [bs] device tensor of per-row k values, matching the Triton
    fallback's clamping contract (k < 1 -> 1, k > V -> V happens in-kernel)."""
    batch_size = probs.shape[0]
    if maybe_top_k_arr is not None:
        if not isinstance(maybe_top_k_arr, torch.Tensor):
            raise TypeError(
                "maybe_top_k_arr must be a torch.Tensor or None, got "
                f"{type(maybe_top_k_arr).__name__}"
            )
        top_ks = maybe_top_k_arr.to(device=probs.device, dtype=torch.int32).reshape(-1)
        if top_ks.numel() == 1:
            top_ks = top_ks.expand(batch_size)
        elif top_ks.numel() != batch_size:
            raise ValueError(
                f"top_k must be scalar or have one value per row, got "
                f"{top_ks.numel()} values for {batch_size} rows"
            )
        return top_ks.contiguous()
    if top_k_val is None:
        raise TypeError("top_k must be given as maybe_top_k_arr or top_k_val")
    return torch.full(
        (batch_size,), int(top_k_val), device=probs.device, dtype=torch.int32
    )


def _normalize_top_ps(probs: torch.Tensor, maybe_top_p_arr, top_p_val):
    """fp32 [bs] device tensor of per-row p values, mirroring the Triton
    fallback's validation contract."""
    batch_size = probs.shape[0]
    if maybe_top_p_arr is not None:
        if not isinstance(maybe_top_p_arr, torch.Tensor):
            raise TypeError(
                "maybe_top_p_arr must be a torch.Tensor or None, got "
                f"{type(maybe_top_p_arr).__name__}"
            )
        top_ps = maybe_top_p_arr.to(device=probs.device, dtype=torch.float32).reshape(-1)
        if top_ps.numel() == 1:
            top_ps = top_ps.expand(batch_size)
        elif top_ps.numel() != batch_size:
            raise ValueError(
                f"top_p must be scalar or have one value per row, got "
                f"{top_ps.numel()} values for {batch_size} rows"
            )
        return top_ps.contiguous()
    if top_p_val is None:
        raise TypeError("top_p must be given as maybe_top_p_arr or top_p_val")
    if not 0.0 < float(top_p_val) <= 1.0:
        raise ValueError("top_p values must be in (0, 1]")
    return torch.full(
        (batch_size,), float(top_p_val), device=probs.device, dtype=torch.float32
    )


# ---------------------------------------------------------------------------
# Public capability checks (cheap host-side predicates, never raise)
# ---------------------------------------------------------------------------


def tsuki_sm70_sampling_extension_available() -> bool:
    """True once the ``tsukinokan_sm70_sampling`` extension is built and cached."""
    return _loaded_ext is not None


def tsuki_sm70_top_k_renorm_supported(probs, maybe_top_k_arr=None, top_k_val=None) -> bool:
    """True when the CUDA top-k renorm kernel can run on these operands."""
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if not (
        probs.is_cuda
        and probs.dtype is torch.float32
        and probs.ndim == 2
        and probs.is_contiguous()
    ):
        return False
    if probs.shape[0] == 0 or probs.shape[1] == 0:
        return False
    if not _is_sm70_device(probs.device):
        return False
    if _ext_or_none() is None:
        return False
    if maybe_top_k_arr is not None:
        if not isinstance(maybe_top_k_arr, torch.Tensor):
            return False
        numel = maybe_top_k_arr.numel()
        if numel != probs.shape[0] and numel != 1:
            return False
    elif top_k_val is None:
        return False
    return True


def tsuki_sm70_top_p_renorm_supported(probs, maybe_top_p_arr=None, top_p_val=None) -> bool:
    """True when the CUDA top-p renorm kernel can run on these operands."""
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if not (
        probs.is_cuda
        and probs.dtype is torch.float32
        and probs.ndim == 2
        and probs.is_contiguous()
    ):
        return False
    if probs.shape[0] == 0 or probs.shape[1] == 0:
        return False
    if not _is_sm70_device(probs.device):
        return False
    if _ext_or_none() is None:
        return False
    if maybe_top_p_arr is not None:
        if not isinstance(maybe_top_p_arr, torch.Tensor):
            return False
        numel = maybe_top_p_arr.numel()
        if numel != probs.shape[0] and numel != 1:
            return False
    elif top_p_val is None:
        return False
    else:
        if not 0.0 < float(top_p_val) <= 1.0:
            return False
    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def tsuki_sm70_top_k_renorm_probs(probs, maybe_top_k_arr=None, top_k_val=None):
    """Exact top-k thresholding + renormalization for [bs, V] fp32 probs.

    Keeps the k highest probabilities per row (all ties at the k-th value),
    zeroes the rest and divides by the kept-row sum -- the same pivot and
    results as FlashInfer's ``top_k_renorm_probs`` and the Triton fallback,
    with a fixed-order reduction so replays and TP ranks agree bit for bit.

    Falls back to the Triton implementation whenever the CUDA path cannot
    serve the call (non-SM70 device, missing nvcc, build failure, unsupported
    operands, CUDA graph capture before first build).
    """
    if tsuki_sm70_top_k_renorm_supported(probs, maybe_top_k_arr, top_k_val):
        ext = _ext_or_none()
        if ext is not None:
            top_ks = _normalize_top_ks(probs, maybe_top_k_arr, top_k_val)
            return ext.tsuki_sm70_top_k_renorm_probs_cuda(probs, top_ks)
    from sglang.kernels.ops.sampling.renorm_triton import top_k_renorm_probs_triton

    return top_k_renorm_probs_triton(
        probs, maybe_top_k_arr if maybe_top_k_arr is not None else top_k_val
    )


def tsuki_sm70_top_p_renorm_probs(probs, maybe_top_p_arr=None, top_p_val=None):
    """Exact top-p thresholding + renormalization for [bs, V] fp32 probs.

    Pivot: the smallest value v with mass(probs <= v) >= 1 - top_p; keep all
    ties at the pivot and divide by the kept-row sum -- the same contract as
    FlashInfer's ``top_p_renorm_probs`` and the Triton fallback, with a
    deterministic binary-search pivot and fixed-order reductions.

    Falls back to the Triton implementation whenever the CUDA path cannot
    serve the call.
    """
    if tsuki_sm70_top_p_renorm_supported(probs, maybe_top_p_arr, top_p_val):
        ext = _ext_or_none()
        if ext is not None:
            top_ps = _normalize_top_ps(probs, maybe_top_p_arr, top_p_val)
            return ext.tsuki_sm70_top_p_renorm_probs_cuda(probs, top_ps)
    from sglang.kernels.ops.sampling.renorm_triton import top_p_renorm_probs_triton

    return top_p_renorm_probs_triton(
        probs, maybe_top_p_arr if maybe_top_p_arr is not None else top_p_val
    )


def tsuki_sm70_tree_speculative_sampling_target_only(
    predicts: torch.Tensor,  # mutable
    accept_index: torch.Tensor,  # mutable
    accept_token_num: torch.Tensor,  # mutable
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,  # mutable
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    deterministic: bool = True,  # not used: CUDA reductions are fixed-order
) -> None:
    """Non-greedy tree verify on SM70 without FlashInfer.

    Same operand contract, mutation set and mathematical behavior as
    ``target_only_sampling.tree_speculative_sampling_target_only_triton``
    (and the CUDA ``sampling.cuh`` reference): one CTA per request walks the
    draft tree, writes the rejection mass into ``draft_probs``, and samples
    the bonus token from relu(q - p) by CDF inversion. Deterministic by
    construction (fixed-order block reductions), independent of the
    ``deterministic`` flag, which is accepted for signature parity only.

    Falls back to the Triton implementation whenever the CUDA path cannot
    serve the call.
    """
    if _tsuki_tree_spec_supported(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
    ):
        ext = _ext_or_none()
        if ext is not None:
            ext.tsuki_sm70_tree_speculative_sampling_target_only_cuda(
                predicts,
                accept_index,
                accept_token_num,
                candidates,
                retrive_index,
                retrive_next_token,
                retrive_next_sibling,
                uniform_samples,
                uniform_samples_for_final_sampling,
                target_probs,
                draft_probs,
                float(threshold_single),
                max(float(threshold_acc), 1e-9),
            )
            return
    from sglang.kernels.ops.speculative.target_only_sampling import (
        tree_speculative_sampling_target_only_triton,
    )

    tree_speculative_sampling_target_only_triton(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        deterministic=deterministic,
    )


def _tsuki_tree_spec_supported(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    retrive_next_token,
    retrive_next_sibling,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
) -> bool:
    """Cheap host-side predicate mirroring the Triton wrapper's operand checks."""
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if not _is_sm70_device(target_probs.device):
        return False
    if _ext_or_none() is None:
        return False
    if target_probs.ndim != 3 or target_probs.dtype is not torch.float32:
        return False
    bs, num_draft_tokens, vocab = target_probs.shape
    if bs == 0 or num_draft_tokens <= 0 or vocab <= 0:
        return False
    num_spec_tokens = accept_index.shape[-1]
    if num_spec_tokens <= 0:
        return False
    device = target_probs.device
    tree = (bs, num_draft_tokens)
    rows = (bs, num_draft_tokens, vocab)
    for tensor, shape, dtype in (
        (predicts, (bs * num_draft_tokens,), torch.int32),
        (accept_index, (bs, num_spec_tokens), torch.int32),
        (accept_token_num, (bs,), torch.int32),
        (candidates, tree, torch.int64),
        (retrive_index, tree, torch.int64),
        (retrive_next_token, tree, torch.int64),
        (retrive_next_sibling, tree, torch.int64),
        (uniform_samples, tree, torch.float32),
        (uniform_samples_for_final_sampling, (bs,), torch.float32),
        (target_probs, rows, torch.float32),
        (draft_probs, rows, torch.float32),
    ):
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            return False
        if tensor.device != device or not tensor.is_contiguous():
            return False
    return True


def warmup_tsuki_sm70_sampling() -> bool:
    """Build (if needed) and warm all three SM70 sampling kernels outside
    graph capture. Returns True when the extension is available (and warmed,
    unless a capture is already in flight), False when it could not be built.
    """
    ext = _ext_or_none()
    if ext is None:
        return False
    if _is_stream_capturing():
        # Extension already cached and a capture is in flight: nothing to do.
        return True
    device = torch.device("cuda", torch.cuda.current_device())
    # Renorm warmup on a tiny vocabulary.
    tsuki_probs = torch.full((2, 1024), 0.5, dtype=torch.float32, device=device)
    tsuki_top_ks = torch.full((2,), 128, dtype=torch.int32, device=device)
    tsuki_top_ps = torch.full((2,), 0.9, dtype=torch.float32, device=device)
    ext.tsuki_sm70_top_k_renorm_probs_cuda(tsuki_probs, tsuki_top_ks)
    ext.tsuki_sm70_top_p_renorm_probs_cuda(tsuki_probs, tsuki_top_ps)
    # Tree-verify warmup on a tiny 3-node draft chain.
    tsuki_bs, tsuki_draft, tsuki_vocab = 1, 4, 256
    tsuki_predicts = torch.zeros(
        tsuki_bs * tsuki_draft, dtype=torch.int32, device=device
    )
    tsuki_accept_index = torch.zeros(
        (tsuki_bs, tsuki_draft), dtype=torch.int32, device=device
    )
    tsuki_accept_num = torch.zeros(tsuki_bs, dtype=torch.int32, device=device)
    tsuki_candidates = torch.zeros(
        (tsuki_bs, tsuki_draft), dtype=torch.int64, device=device
    )
    tsuki_retrive_index = torch.zeros(
        (tsuki_bs, tsuki_draft), dtype=torch.int64, device=device
    )
    tsuki_next_token = torch.full(
        (tsuki_bs, tsuki_draft), -1, dtype=torch.int64, device=device
    )
    tsuki_next_sibling = torch.full(
        (tsuki_bs, tsuki_draft), -1, dtype=torch.int64, device=device
    )
    tsuki_uniform = torch.full(
        (tsuki_bs, tsuki_draft), 0.5, dtype=torch.float32, device=device
    )
    tsuki_uniform_final = torch.full(
        (tsuki_bs,), 0.5, dtype=torch.float32, device=device
    )
    tsuki_target = torch.full(
        (tsuki_bs, tsuki_draft, tsuki_vocab),
        1.0 / tsuki_vocab,
        dtype=torch.float32,
        device=device,
    )
    tsuki_draft_probs = torch.zeros(
        (tsuki_bs, tsuki_draft, tsuki_vocab), dtype=torch.float32, device=device
    )
    ext.tsuki_sm70_tree_speculative_sampling_target_only_cuda(
        tsuki_predicts,
        tsuki_accept_index,
        tsuki_accept_num,
        tsuki_candidates,
        tsuki_retrive_index,
        tsuki_next_token,
        tsuki_next_sibling,
        tsuki_uniform,
        tsuki_uniform_final,
        tsuki_target,
        tsuki_draft_probs,
        1.0,
        1.0,
    )
    return True


__all__ = [
    "tsuki_sm70_top_k_renorm_probs",
    "tsuki_sm70_top_p_renorm_probs",
    "tsuki_sm70_tree_speculative_sampling_target_only",
    "tsuki_sm70_sampling_extension_available",
    "tsuki_sm70_top_k_renorm_supported",
    "tsuki_sm70_top_p_renorm_supported",
    "warmup_tsuki_sm70_sampling",
]
