# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""SM70 (Tesla V100) split-V radix-select top-K kernel (Tsukinokan/moon family).

Replaces ``torch.topk`` in ``kernels/ops/sampling/topk.py`` when FlashInfer is
unavailable (e.g. DFlash2 candidate selector over ``vocab=202,048`` on V100).

Design:
  * Fast path (fp16, ``chunk <= 16384`` elements/split, ``K <= 64``):
    Each 512-thread CTA loads its entire chunk **once** into registers via
    16-byte ``uint4`` loads (<= 4 loads = 16 regs/thread), runs a 2049-bin
    11-bit MSB histogram (bin 2048 = NaN) in 8 KB smem directly from registers,
    and extracts <= K winners with deterministic lowest-id tie-break and zero
    second global memory read.
  * General path (fp32, bf16, or huge V): 2/4-pass 256-bin radix-select.
  * Merge kernel: shared-memory parallel bitonic sort merges up to ``2048``
    (``splits * K``) candidates with zero local memory and deterministic
    lowest-id tie-break, writing all ``K`` outputs in parallel.
  * Fixed per-(device, stream) workspace keeps CUDA graph captures safe.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import shutil
import threading
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = ["tsuki_sm70_radix_topk"]

_CUDA_ARCH = "sm_70"
_build_lock = threading.Lock()
_ENV_DISABLE = "SGLANG_DISABLE_TSUKI_SM70_TOPK"

_TSUKI_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace tsukinokan_topk {
namespace {

constexpr int kBlockThreads = 256;
constexpr int kFastThreads = 512;
constexpr int kMaxRegU4 = 4;  // 512 * 4 * 8 = 16,384 fp16 elements / split
constexpr int kMaxK = 64;
constexpr int kMaxSplits = 32;
constexpr int kMaxWsRows = 64;
constexpr int64_t kFixedWsPairs =
    static_cast<int64_t>(kMaxWsRows) * kMaxSplits * kMaxK;  // 128K pairs

__device__ __forceinline__ uint32_t tsuki_ord_f16(uint16_t b) {
  if ((b & 0x7fffu) > 0x7c00u) return 0x10000u;  // NaN above +inf
  if ((b & 0x7fffu) == 0u) b = 0u;              // fold -0.0 into +0.0
  return (b & 0x8000u) ? static_cast<uint32_t>(~b & 0xffffu)
                       : static_cast<uint32_t>(b ^ 0x8000u);
}

__device__ __forceinline__ uint32_t tsuki_ord_bf16(uint16_t b) {
  if ((b & 0x7fffu) > 0x7f80u) return 0x10000u;
  if ((b & 0x7fffu) == 0u) b = 0u;
  return (b & 0x8000u) ? static_cast<uint32_t>(~b & 0xffffu)
                       : static_cast<uint32_t>(b ^ 0x8000u);
}

__device__ __forceinline__ uint64_t tsuki_ord_f32(uint32_t b) {
  if ((b & 0x7fffffffu) > 0x7f800000u) return 0x100000000ULL;
  if ((b & 0x7fffffffu) == 0u) b = 0u;
  return (b & 0x80000000u) ? static_cast<uint64_t>(~b)
                           : static_cast<uint64_t>(b ^ 0x80000000u);
}

// Fast single-HBM-read FP16 split kernel: holds <= 16,384 fp16 values entirely
// in registers (4 x uint4 / thread across 512 threads), runs one 2049-bin
// histogram (bin = ord >> 5; 2048 = NaN) in 8 KB shared memory, and writes
// exact <= K winners (lowest-id tie-break).
__global__ void __launch_bounds__(kFastThreads)
tsuki_luna_topk_fp16_reg_split_kernel(
    const uint16_t* __restrict__ scores,
    uint64_t* __restrict__ split_keys,
    int32_t* __restrict__ split_ids,
    int V,
    int K,
    int splits) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t row_off = static_cast<int64_t>(row) * V;
  const uint16_t* row_ptr = scores + row_off;

  // Align split boundaries to 8-element (16-byte) units when base is aligned.
  const int chunk_u4 = ((V + 7) / 8 + splits - 1) / splits;
  const int start = split * chunk_u4 * 8;
  const int end = min(V, start + chunk_u4 * 8);
  const int out_base = (row * splits + split) * K;

  if (start >= end) {
    if (tid < K) {
      split_keys[out_base + tid] = 0ULL;
      split_ids[out_base + tid] = -1;
    }
    return;
  }

  __shared__ uint32_t s_hist[2049];
  __shared__ uint32_t s_sub[32];
  __shared__ int s_hi_cut;
  __shared__ int s_rem_hi;
  __shared__ uint32_t s_cut;
  __shared__ int s_eq_need;
  __shared__ int s_all_eq_fit;
  __shared__ int s_out_cnt;

  for (int i = tid; i < 2049; i += kFastThreads) s_hist[i] = 0;
  if (tid < 32) s_sub[tid] = 0;
  if (tid == 0) {
    s_out_cnt = 0;
    s_all_eq_fit = 0;
  }
  __syncthreads();

  // ---- Single HBM read into 4 x uint4 (16 32-bit regs/thread, zero dynamic
  // indexing so nvcc keeps values strictly in registers without local spills).
  uint4 reg_v[kMaxRegU4];
  const bool row_aligned =
      (reinterpret_cast<uintptr_t>(row_ptr + start) & 15u) == 0u;

  auto load_and_hist_word = [&](uint32_t w, int idx0) {
    if (idx0 < end) {
      const uint32_t ord0 = tsuki_ord_f16(static_cast<uint16_t>(w & 0xffffu));
      atomicAdd(&s_hist[(ord0 == 0x10000u) ? 2048u : (ord0 >> 5)], 1u);
    }
    if (idx0 + 1 < end) {
      const uint32_t ord1 = tsuki_ord_f16(static_cast<uint16_t>(w >> 16));
      atomicAdd(&s_hist[(ord1 == 0x10000u) ? 2048u : (ord1 >> 5)], 1u);
    }
  };

#pragma unroll
  for (int it = 0; it < kMaxRegU4; ++it) {
    const int idx0 = start + (it * kFastThreads + tid) * 8;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (idx0 < end) {
      if (row_aligned && idx0 + 8 <= end) {
        v = *reinterpret_cast<const uint4*>(row_ptr + idx0);
      } else {
        uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (idx0 + j < end) tmp[j] = row_ptr[idx0 + j];
        }
        v.x = static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16);
        v.y = static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16);
        v.z = static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16);
        v.w = static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16);
      }
      load_and_hist_word(v.x, idx0);
      load_and_hist_word(v.y, idx0 + 2);
      load_and_hist_word(v.z, idx0 + 4);
      load_and_hist_word(v.w, idx0 + 6);
    }
    reg_v[it] = v;
  }
  __syncthreads();

  if (tid == 0) {
    int above = 0;
    int chosen = 0;
    for (int b = 2048; b >= 0; --b) {
      const int c = static_cast<int>(s_hist[b]);
      if (above + c >= K) {
        chosen = b;
        break;
      }
      above += c;
    }
    s_hi_cut = chosen;
    s_rem_hi = K - above;
    if (chosen == 2048) {
      s_cut = 0x10000u;
      s_eq_need = K;
      s_all_eq_fit = (static_cast<int>(s_hist[2048]) == K) ? 1 : 0;
    }
  }
  __syncthreads();

  const int hi_cut = s_hi_cut;
  if (hi_cut != 2048) {
    auto sub_word = [&](uint32_t w, int idx0) {
      if (idx0 < end) {
        const uint32_t ord = tsuki_ord_f16(static_cast<uint16_t>(w & 0xffffu));
        const int bin = (ord == 0x10000u) ? 2048 : static_cast<int>(ord >> 5);
        if (bin > hi_cut) {
          const int pos = atomicAdd(&s_out_cnt, 1);
          if (pos < K) {
            split_keys[out_base + pos] = static_cast<uint64_t>(ord);
            split_ids[out_base + pos] = idx0;
          }
        } else if (bin == hi_cut) {
          atomicAdd(&s_sub[ord & 31u], 1u);
        }
      }
      if (idx0 + 1 < end) {
        const uint32_t ord = tsuki_ord_f16(static_cast<uint16_t>(w >> 16));
        const int bin = (ord == 0x10000u) ? 2048 : static_cast<int>(ord >> 5);
        if (bin > hi_cut) {
          const int pos = atomicAdd(&s_out_cnt, 1);
          if (pos < K) {
            split_keys[out_base + pos] = static_cast<uint64_t>(ord);
            split_ids[out_base + pos] = idx0 + 1;
          }
        } else if (bin == hi_cut) {
          atomicAdd(&s_sub[ord & 31u], 1u);
        }
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxRegU4; ++it) {
      const int idx0 = start + (it * kFastThreads + tid) * 8;
      if (idx0 < end) {
        sub_word(reg_v[it].x, idx0);
        sub_word(reg_v[it].y, idx0 + 2);
        sub_word(reg_v[it].z, idx0 + 4);
        sub_word(reg_v[it].w, idx0 + 6);
      }
    }
    __syncthreads();
    if (tid == 0) {
      int above = 0;
      int sub = 0;
      const int need = s_rem_hi;
      for (int s = 31; s >= 0; --s) {
        const int c = static_cast<int>(s_sub[s]);
        if (above + c >= need) {
          sub = s;
          break;
        }
        above += c;
      }
      s_cut = (static_cast<uint32_t>(hi_cut) << 5) | static_cast<uint32_t>(sub);
      s_eq_need = need - above;
      s_all_eq_fit = (static_cast<int>(s_sub[sub]) == (need - above)) ? 1 : 0;
    }
    __syncthreads();
  }

  const uint32_t cut = s_cut;
  const int need_eq = s_eq_need;
  const bool all_eq_fit = (s_all_eq_fit != 0);

  // Fast path: every ord == cut fits into K (no tie-breaking needed).
  if (all_eq_fit) {
    auto emit_fit_word = [&](uint32_t w, int idx0) {
      if (idx0 < end) {
        const uint32_t ord = tsuki_ord_f16(static_cast<uint16_t>(w & 0xffffu));
        const int bin = (ord == 0x10000u) ? 2048 : static_cast<int>(ord >> 5);
        if (bin == hi_cut && ord >= cut) {
          const int pos = atomicAdd(&s_out_cnt, 1);
          if (pos < K) {
            split_keys[out_base + pos] = static_cast<uint64_t>(ord);
            split_ids[out_base + pos] = idx0;
          }
        }
      }
      if (idx0 + 1 < end) {
        const uint32_t ord = tsuki_ord_f16(static_cast<uint16_t>(w >> 16));
        const int bin = (ord == 0x10000u) ? 2048 : static_cast<int>(ord >> 5);
        if (bin == hi_cut && ord >= cut) {
          const int pos = atomicAdd(&s_out_cnt, 1);
          if (pos < K) {
            split_keys[out_base + pos] = static_cast<uint64_t>(ord);
            split_ids[out_base + pos] = idx0 + 1;
          }
        }
      }
    };
#pragma unroll
    for (int it = 0; it < kMaxRegU4; ++it) {
      const int idx0 = start + (it * kFastThreads + tid) * 8;
      if (idx0 < end) {
        emit_fit_word(reg_v[it].x, idx0);
        emit_fit_word(reg_v[it].y, idx0 + 2);
        emit_fit_word(reg_v[it].z, idx0 + 4);
        emit_fit_word(reg_v[it].w, idx0 + 6);
      }
    }
    __syncthreads();
    if (tid == 0) {
      const int filled = min(K, s_out_cnt);
      for (int j = filled; j < K; ++j) {
        split_keys[out_base + j] = 0ULL;
        split_ids[out_base + j] = -1;
      }
    }
    return;
  }

  // Tie-break path: reuse s_hist[0..511] as a 16,384-bit local-index bitset so
  // tied elements are emitted in strictly monotonic index order even with uint4.
  s_hist[tid] = 0u;
  __syncthreads();

  auto emit_gt_and_mark_eq = [&](uint32_t w, int idx0) {
    if (idx0 < end) {
      const uint32_t ord = tsuki_ord_f16(static_cast<uint16_t>(w & 0xffffu));
      if (hi_cut != 2048 && static_cast<int>(ord >> 5) == hi_cut && ord > cut) {
        const int pos = atomicAdd(&s_out_cnt, 1);
        if (pos < K) {
          split_keys[out_base + pos] = static_cast<uint64_t>(ord);
          split_ids[out_base + pos] = idx0;
        }
      } else if (ord == cut) {
        const int local = idx0 - start;
        atomicOr(&s_hist[local >> 5], 1u << (local & 31));
      }
    }
    if (idx0 + 1 < end) {
      const uint32_t ord = tsuki_ord_f16(static_cast<uint16_t>(w >> 16));
      if (hi_cut != 2048 && static_cast<int>(ord >> 5) == hi_cut && ord > cut) {
        const int pos = atomicAdd(&s_out_cnt, 1);
        if (pos < K) {
          split_keys[out_base + pos] = static_cast<uint64_t>(ord);
          split_ids[out_base + pos] = idx0 + 1;
        }
      } else if (ord == cut) {
        const int local = idx0 + 1 - start;
        atomicOr(&s_hist[local >> 5], 1u << (local & 31));
      }
    }
  };
#pragma unroll
  for (int it = 0; it < kMaxRegU4; ++it) {
    const int idx0 = start + (it * kFastThreads + tid) * 8;
    if (idx0 < end) {
      emit_gt_and_mark_eq(reg_v[it].x, idx0);
      emit_gt_and_mark_eq(reg_v[it].y, idx0 + 2);
      emit_gt_and_mark_eq(reg_v[it].z, idx0 + 4);
      emit_gt_and_mark_eq(reg_v[it].w, idx0 + 6);
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int base_out = s_out_cnt;
    const int n_words = ((end - start) + 31) >> 5;
    int written = 0;
    for (int w = 0; w < n_words && written < need_eq; ++w) {
      uint32_t mask = s_hist[w];
      while (mask && written < need_eq) {
        const int bit = __ffs(mask) - 1;
        mask &= (mask - 1u);
        const int pos = base_out + written;
        if (pos < K) {
          split_keys[out_base + pos] = static_cast<uint64_t>(cut);
          split_ids[out_base + pos] = start + (w << 5) + bit;
        }
        written++;
      }
    }
    const int filled = min(K, base_out + written);
    for (int j = filled; j < K; ++j) {
      split_keys[out_base + j] = 0ULL;
      split_ids[out_base + j] = -1;
    }
  }
}

template <int kDtype>
__device__ __forceinline__ uint64_t tsuki_load_ord(const void* row, int idx) {
  if constexpr (kDtype == 0) {
    return tsuki_ord_f16(reinterpret_cast<const uint16_t*>(row)[idx]);
  } else if constexpr (kDtype == 1) {
    return tsuki_ord_f32(reinterpret_cast<const uint32_t*>(row)[idx]);
  } else {
    return tsuki_ord_bf16(reinterpret_cast<const uint16_t*>(row)[idx]);
  }
}

template <int kDtype, int kPasses>
__global__ void __launch_bounds__(kBlockThreads)
tsuki_luna_topk_split_kernel(
    const void* __restrict__ scores,
    uint64_t* __restrict__ split_keys,
    int32_t* __restrict__ split_ids,
    int V,
    int K,
    int splits) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;
  const int64_t row_bytes = static_cast<int64_t>(row) * V * (kDtype == 1 ? 4 : 2);
  const void* row_ptr = static_cast<const char*>(scores) + row_bytes;
  const int chunk = (V + splits - 1) / splits;
  const int start = split * chunk;
  const int end = min(V, start + chunk);
  const int out_base = (row * splits + split) * K;
  if (start >= end) {
    for (int i = tid; i < K; i += kBlockThreads) {
      split_keys[out_base + i] = 0ULL;
      split_ids[out_base + i] = -1;
    }
    return;
  }
  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_nan_cnt;
  __shared__ uint64_t s_prefix;
  __shared__ int s_remaining;
  __shared__ int s_have_nan_cut;
  __shared__ int s_out_cnt;
  __shared__ int s_eq_need;
  __shared__ int s_warp_cnt[8];
  constexpr int kNanBit = (kDtype == 1) ? 32 : 16;
  constexpr uint64_t kNanVal = (1ULL << kNanBit);
  if (tid == 0) {
    s_nan_cnt = 0;
    s_prefix = 0;
    s_remaining = K;
    s_have_nan_cut = 0;
    s_out_cnt = 0;
    s_eq_need = 0;
  }
  __syncthreads();
  uint32_t local_nan = 0;
  for (int i = start + tid; i < end; i += kBlockThreads) {
    if (tsuki_load_ord<kDtype>(row_ptr, i) == kNanVal) local_nan++;
  }
  if (local_nan) atomicAdd(&s_nan_cnt, local_nan);
  __syncthreads();
  if (s_nan_cnt >= static_cast<uint32_t>(K)) {
    if (tid == 0) {
      s_have_nan_cut = 1;
      s_prefix = kNanVal;
      s_eq_need = K;
    }
    __syncthreads();
  } else {
    if (tid == 0) {
      s_remaining = K - static_cast<int>(s_nan_cnt);
      s_prefix = 0;
    }
    __syncthreads();
    uint64_t prefix = 0;
    uint64_t mask = 0;
    int rem = s_remaining;
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
      const int shift = (kPasses - 1 - p) * 8;
      s_hist[tid] = 0;
      __syncthreads();
      for (int i = start + tid; i < end; i += kBlockThreads) {
        const uint64_t ord = tsuki_load_ord<kDtype>(row_ptr, i);
        if (ord != kNanVal && (ord & mask) == prefix) {
          atomicAdd(&s_hist[(ord >> shift) & 0xffu], 1u);
        }
      }
      __syncthreads();
      if (tid == 0) {
        int above = 0;
        int chosen = 0;
        for (int b = 255; b >= 0; --b) {
          int c = static_cast<int>(s_hist[b]);
          if (above + c >= rem) {
            chosen = b;
            break;
          }
          above += c;
        }
        s_prefix = prefix | (static_cast<uint64_t>(chosen) << shift);
        s_remaining = rem - above;
      }
      __syncthreads();
      prefix = s_prefix;
      mask |= (0xffULL << shift);
      rem = s_remaining;
    }
    if (tid == 0) s_eq_need = rem;
    __syncthreads();
  }
  const uint64_t cut = s_prefix;
  if (!s_have_nan_cut) {
    for (int i = start + tid; i < end; i += kBlockThreads) {
      const uint64_t ord = tsuki_load_ord<kDtype>(row_ptr, i);
      if (ord > cut) {
        const int pos = atomicAdd(&s_out_cnt, 1);
        if (pos < K) {
          split_keys[out_base + pos] = ord;
          split_ids[out_base + pos] = i;
        }
      }
    }
    __syncthreads();
  }
  const int need_eq = s_eq_need;
  int eq_written = 0;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int base = start; base < end && eq_written < need_eq; base += kBlockThreads) {
    const int i = base + tid;
    const bool match = (i < end) && (tsuki_load_ord<kDtype>(row_ptr, i) == cut);
    const unsigned m = __ballot_sync(0xffffffffu, match);
    if (lane == 0) s_warp_cnt[warp] = __popc(m);
    __syncthreads();
    int w_off = 0, total_wave = 0;
    for (int w = 0; w < 8; ++w) {
      if (w < warp) w_off += s_warp_cnt[w];
      total_wave += s_warp_cnt[w];
    }
    if (match) {
      const int rank = eq_written + w_off + __popc(m & ((1u << lane) - 1u));
      if (rank < need_eq) {
        const int pos = s_out_cnt + rank;
        if (pos < K) {
          split_keys[out_base + pos] = cut;
          split_ids[out_base + pos] = i;
        }
      }
    }
    eq_written += total_wave;
    __syncthreads();
  }
  if (tid == 0) {
    const int filled = min(K, s_out_cnt + eq_written);
    for (int j = filled; j < K; ++j) {
      split_keys[out_base + j] = 0ULL;
      split_ids[out_base + j] = -1;
    }
  }
}

__device__ __forceinline__ bool tsuki_topk_better(
    uint64_t ka, int32_t ia, uint64_t kb, int32_t ib) {
  if (ia < 0) return false;
  if (ib < 0) return true;
  return (ka > kb) || (ka == kb && ia < ib);
}

// Parallel shared-memory bitonic sort merge for total = splits * K <= 2048.
// Zero local stack frames, same latency profile across K=16..64.
template <int kDtype>
__global__ void __launch_bounds__(256)
tsuki_luna_topk_bitonic_merge_kernel(
    const void* __restrict__ scores,
    const uint64_t* __restrict__ split_keys,
    const int32_t* __restrict__ split_ids,
    void* __restrict__ out_vals,
    int64_t* __restrict__ out_ids,
    int V,
    int K,
    int splits,
    int n_pow2) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int total = splits * K;
  const int base = row * total;
  const int64_t row_bytes = static_cast<int64_t>(row) * V * (kDtype == 1 ? 4 : 2);
  const void* row_ptr = static_cast<const char*>(scores) + row_bytes;

  __shared__ uint64_t s_k[kMaxSplits * kMaxK];
  __shared__ int32_t s_id[kMaxSplits * kMaxK];

  for (int i = tid; i < n_pow2; i += 256) {
    if (i < total) {
      s_k[i] = split_keys[base + i];
      s_id[i] = split_ids[base + i];
    } else {
      s_k[i] = 0ULL;
      s_id[i] = -1;
    }
  }
  __syncthreads();

  const int half = n_pow2 >> 1;
  for (int size = 2; size <= n_pow2; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int mask_lo = stride - 1;
      for (int pair = tid; pair < half; pair += 256) {
        const int i = ((pair & ~mask_lo) << 1) | (pair & mask_lo);
        const int j = i ^ stride;
        const bool want_desc = ((i & size) == 0);
        const uint64_t ki = s_k[i];
        const int32_t ii = s_id[i];
        const uint64_t kj = s_k[j];
        const int32_t ij = s_id[j];
        const bool swap = want_desc ? tsuki_topk_better(kj, ij, ki, ii)
                                    : tsuki_topk_better(ki, ii, kj, ij);
        if (swap) {
          s_k[i] = kj;
          s_id[i] = ij;
          s_k[j] = ki;
          s_id[j] = ii;
        }
      }
      __syncthreads();
    }
  }

  if (tid < K) {
    const int32_t gid = s_id[tid];
    const int64_t oid = static_cast<int64_t>(gid >= 0 ? gid : 0);
    const int out_idx = row * K + tid;
    out_ids[out_idx] = oid;
    if constexpr (kDtype == 0 || kDtype == 2) {
      reinterpret_cast<uint16_t*>(out_vals)[out_idx] =
          reinterpret_cast<const uint16_t*>(row_ptr)[oid];
    } else {
      reinterpret_cast<uint32_t*>(out_vals)[out_idx] =
          reinterpret_cast<const uint32_t*>(row_ptr)[oid];
    }
  }
}

}  // namespace
}  // namespace tsukinokan_topk

using namespace tsukinokan_topk;

std::tuple<at::Tensor, at::Tensor> tsukinokan_sm70_radix_topk_launch(
    const at::Tensor& scores, int64_t k) {
  const int m = static_cast<int>(scores.size(0));
  const int v = static_cast<int>(scores.size(1));
  const int ki = static_cast<int>(k);
  const auto st = scores.scalar_type();
  const c10::cuda::CUDAGuard guard(scores.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const bool use_fp16_reg =
      (st == at::kHalf) && (v <= kMaxSplits * kFastThreads * kMaxRegU4 * 8);
  int splits;
  if (use_fp16_reg) {
    const int min_splits = (v + 16383) / 16384;
    splits = 80 / (m > 0 ? m : 1);
    // Keep splits * K <= 1024 for wide K so bitonic merge stays in 1024 mode.
    if (ki >= 48 && min_splits <= 16 && splits > 16) splits = 16;
    if (splits < min_splits) splits = min_splits;
    if (splits > kMaxSplits) splits = kMaxSplits;
  } else {
    splits = 80 / (m > 0 ? m : 1);
    if (splits < 1) splits = 1;
    if (splits > kMaxSplits) splits = kMaxSplits;
    const int max_useful = (v + 2047) / 2048;
    if (splits > max_useful) splits = max_useful > 0 ? max_useful : 1;
  }

  const int64_t need_pairs = static_cast<int64_t>(m) * splits * ki;
  static std::mutex ws_mu;
  static std::unordered_map<uint64_t, std::pair<at::Tensor, at::Tensor>> ws_map;
  const uint64_t ws_key =
      (static_cast<uint64_t>(static_cast<uint8_t>(scores.get_device())) << 56) ^
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &cap);
  const bool capturing = (cap != cudaStreamCaptureStatusNone);

  at::Tensor ws_k, ws_i;
  if (need_pairs <= kFixedWsPairs) {
    std::lock_guard<std::mutex> lock(ws_mu);
    auto it = ws_map.find(ws_key);
    if (it != ws_map.end()) {
      ws_k = it->second.first;
      ws_i = it->second.second;
    } else if (!capturing) {
      ws_k = at::empty({kFixedWsPairs}, scores.options().dtype(at::kLong));
      ws_i = at::empty({kFixedWsPairs}, scores.options().dtype(at::kInt));
      ws_map.emplace(ws_key, std::make_pair(ws_k, ws_i));
    }
  }
  if (!ws_k.defined()) {
    ws_k = at::empty({need_pairs}, scores.options().dtype(at::kLong));
    ws_i = at::empty({need_pairs}, scores.options().dtype(at::kInt));
  }

  auto out_vals = at::empty({m, ki}, scores.options());
  auto out_ids = at::empty({m, ki}, scores.options().dtype(at::kLong));
  dim3 grid_split(m, splits);
  uint64_t* sk = reinterpret_cast<uint64_t*>(ws_k.data_ptr<int64_t>());
  int32_t* si = ws_i.data_ptr<int32_t>();
  int n_pow2 = 2;
  const int total_cand = splits * ki;
  while (n_pow2 < total_cand) n_pow2 <<= 1;

  if (use_fp16_reg) {
    tsuki_luna_topk_fp16_reg_split_kernel<<<grid_split, kFastThreads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(scores.data_ptr()), sk, si, v, ki, splits);
    tsuki_luna_topk_bitonic_merge_kernel<0><<<m, 256, 0, stream>>>(
        scores.data_ptr(), sk, si, out_vals.data_ptr(), out_ids.data_ptr<int64_t>(), v, ki, splits, n_pow2);
  } else if (st == at::kHalf) {
    tsuki_luna_topk_split_kernel<0, 2><<<grid_split, kBlockThreads, 0, stream>>>(
        scores.data_ptr(), sk, si, v, ki, splits);
    tsuki_luna_topk_bitonic_merge_kernel<0><<<m, 256, 0, stream>>>(
        scores.data_ptr(), sk, si, out_vals.data_ptr(), out_ids.data_ptr<int64_t>(), v, ki, splits, n_pow2);
  } else if (st == at::kFloat) {
    tsuki_luna_topk_split_kernel<1, 4><<<grid_split, kBlockThreads, 0, stream>>>(
        scores.data_ptr(), sk, si, v, ki, splits);
    tsuki_luna_topk_bitonic_merge_kernel<1><<<m, 256, 0, stream>>>(
        scores.data_ptr(), sk, si, out_vals.data_ptr(), out_ids.data_ptr<int64_t>(), v, ki, splits, n_pow2);
  } else {
    tsuki_luna_topk_split_kernel<2, 2><<<grid_split, kBlockThreads, 0, stream>>>(
        scores.data_ptr(), sk, si, v, ki, splits);
    tsuki_luna_topk_bitonic_merge_kernel<2><<<m, 256, 0, stream>>>(
        scores.data_ptr(), sk, si, out_vals.data_ptr(), out_ids.data_ptr<int64_t>(), v, ki, splits, n_pow2);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(out_vals, out_ids);
}
"""

_TSUKI_CPP_SRC = r"""
#include <torch/extension.h>
std::tuple<at::Tensor, at::Tensor> tsukinokan_sm70_radix_topk_launch(
    const at::Tensor& scores, int64_t k);
"""

_EXT_NAME = (
    "sglang_tsukinokan_sm70_topk_v3_s"
    + hashlib.sha1((_TSUKI_CUDA_SRC + _TSUKI_CPP_SRC).encode("utf-8")).hexdigest()[:10]
)

_CAPABILITY_CACHE: Dict[int, Tuple[int, ...]] = {}


def _disabled() -> bool:
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in ("1", "true", "yes", "on")


def _capability_of(device: torch.device) -> Tuple[int, ...]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _CAPABILITY_CACHE.get(idx)
    if cap is None:
        try:
            cap = tuple(torch.cuda.get_device_capability(idx))
        except Exception:
            return ()
        _CAPABILITY_CACHE[idx] = cap
    return cap


@functools.lru_cache(maxsize=1)
def _compile_ext() -> Optional[Any]:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if shutil.which("nvcc") is None:
        return None
    if _capability_of(torch.device("cuda", torch.cuda.current_device())) != (7, 0):
        return None
    try:
        from torch.utils.cpp_extension import load_inline
    except Exception:
        return None
    with _build_lock:
        try:
            return load_inline(
                name=_EXT_NAME,
                cpp_sources=_TSUKI_CPP_SRC,
                cuda_sources=_TSUKI_CUDA_SRC,
                functions=["tsukinokan_sm70_radix_topk_launch"],
                extra_cuda_cflags=["-O3", "-arch=" + _CUDA_ARCH],
                extra_cflags=["-O3"],
                with_cuda=True,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("tsuki sm70 topk v2: build failed (%s)", exc)
            return None


def _get_ext() -> Optional[Any]:
    if _disabled():
        return None
    if _compile_ext.cache_info().currsize > 0:
        return _compile_ext()
    try:
        if torch.cuda.is_current_stream_capturing():
            return None
    except Exception:
        pass
    return _compile_ext()


def tsuki_sm70_radix_topk(
    scores: torch.Tensor, k: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return ``(values, int64 indices)`` descending on SM70, or ``None`` to fall back."""
    if (
        _disabled()
        or not scores.is_cuda
        or scores.ndim != 2
        or scores.dtype not in (torch.float16, torch.float32, torch.bfloat16)
        or not (1 <= k <= 64)
        or scores.shape[0] < 1
        or scores.shape[0] > 64
        or scores.shape[1] < 2048
        or k > scores.shape[1]
        or _capability_of(scores.device) != (7, 0)
    ):
        return None
    ext = _get_ext()
    if ext is None:
        return None
    try:
        return ext.tsukinokan_sm70_radix_topk_launch(scores.contiguous(), int(k))
    except Exception as exc:
        logger.debug("tsuki sm70 topk v2: launch failed (%s)", exc)
        return None
