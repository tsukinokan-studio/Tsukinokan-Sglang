# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Opt-in 1-hop GPU P2P AllReduce for PCIe-switched TP=2 SM80/SM86 pairs.

Ported from the ``v100`` SM70 implementation with native Ampere FP16 + BF16
support and dynamic ``-arch=sm_{major}{minor}`` compilation. Enabled only via
``--Tsukinokan-Sglang-sm8x-p2p-allreduce`` (default OFF; zero impact on
default SGLang behavior).

* Each rank pushes its own tensor straight into the peer's local HBM ring
  slot (1 PCIe write, 0 PCIe reads), publishes a per-block release-sys flag
  into peer HBM, polls its own local HBM flag with acquire-sys semantics, and
  reduces local ``inp`` + staged peer data in-register.
* A device-side ``d_seq`` counter (advanced strictly by the last block via
  ``d_done`` atomic) makes the small-payload ring path CUDA-graph capture and
  replay safe with zero host state. Single-stream contract per communicator.
* Each block bounds its spin with a 30 s ``globaltimer`` deadline and records
  any timeout into a host-visible mapped error word before returning.
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Optional, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

_DEFAULT_MAX_BYTES = 1048576
_MAX_CONFIG_BYTES = 1048576
_DEFAULT_DMA_MAX_BYTES = 56 * 1024 * 1024
_MAX_DMA_CONFIG_BYTES = 64 * 1024 * 1024
_SLOT_COUNT = 16
_MAX_BLOCKS = 32
_MAX_SAND_ROWS = 128
_SUPPORTED_CAPS = ((8, 0), (8, 6))
_loaded_exts: dict[Tuple[int, int], object] = {}

_CPP_SOURCES = r"""
void tsuki_sm8x_p2p_ar(
    torch::Tensor inp, torch::Tensor out, torch::Tensor d_seq,
    torch::Tensor d_done, int64_t err_dev_ptr,
    int64_t my_buf, int64_t peer_buf, int64_t my_flag, int64_t peer_flag,
    int64_t max_bytes, bool is_bf16);
std::vector<torch::Tensor> tsuki_sm8x_p2p_ar_sandwich_norm(
    torch::Tensor inp, torch::Tensor residual,
    torch::Tensor w_post, torch::Tensor w_next,
    double eps_post, double eps_next, bool inplace_res, bool use_i8,
    bool is_bf16, torch::Tensor d_seq, torch::Tensor d_done,
    int64_t err_dev_ptr, int64_t my_buf, int64_t peer_buf,
    int64_t my_flag, int64_t peer_flag, int64_t max_bytes);
void tsuki_sm8x_p2p_dma_ar(
    torch::Tensor inp, torch::Tensor out, int64_t err_dev_ptr,
    int64_t my_buf, int64_t peer_buf, int64_t my_flag, int64_t peer_flag,
    int64_t peer_dev, int64_t seq_pair, int64_t dma_max_bytes,
    bool use_i8, bool is_bf16);
std::vector<torch::Tensor> tsuki_sm8x_p2p_ag_pair(
    torch::Tensor a, torch::Tensor b,
    torch::Tensor d_seq, torch::Tensor d_done, int64_t err_dev_ptr,
    int64_t my_buf, int64_t peer_buf, int64_t my_flag, int64_t peer_flag,
    int64_t max_bytes, int64_t rank);
void tsuki_sm8x_p2p_enable_peer(int64_t peer);
int64_t tsuki_sm8x_p2p_alloc_ipc(int64_t bytes, torch::Tensor handle_out_cpu);
int64_t tsuki_sm8x_p2p_open_ipc(torch::Tensor handle_in_cpu);
void tsuki_sm8x_p2p_close_ipc(int64_t peer_ptr);
void tsuki_sm8x_p2p_free(int64_t local_ptr);
std::vector<int64_t> tsuki_sm8x_p2p_alloc_host_err();
void tsuki_sm8x_p2p_free_host_err(int64_t host_ptr);
"""

_CUDA_SOURCES = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kSlotMask = 15u;
constexpr int kMaxBlocks = 32;
constexpr int kBlockThreads = 256;
constexpr int kSandWarps = kBlockThreads / 32;
constexpr int kSandMaxU4PerThread = 4;  // 256 * 4 * 8 = 8192 elements
constexpr uint64_t kSpinTimeoutNs = 30000000000ull;

template <typename Vec2>
struct Vec2Ops;

template <>
struct Vec2Ops<__half2> {
  __device__ __forceinline__ static float2 to_f2(__half2 v) {
    return __half22float2(v);
  }
  __device__ __forceinline__ static __half2 from_f2(float x, float y) {
    return __halves2half2(__float2half_rn(x), __float2half_rn(y));
  }
  __device__ __forceinline__ static __half2 add2(__half2 a, __half2 b) {
    return __hadd2(a, b);
  }
};

template <>
struct Vec2Ops<__nv_bfloat162> {
  __device__ __forceinline__ static float2 to_f2(__nv_bfloat162 v) {
    return __bfloat1622float2(v);
  }
  __device__ __forceinline__ static __nv_bfloat162 from_f2(float x, float y) {
    return __halves2bfloat162(__float2bfloat16_rn(x), __float2bfloat16_rn(y));
  }
  __device__ __forceinline__ static __nv_bfloat162 add2(
      __nv_bfloat162 a, __nv_bfloat162 b) {
#if __CUDA_ARCH__ >= 800
    return __hadd2(a, b);
#else
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    return __halves2bfloat162(
        __float2bfloat16_rn(fa.x + fb.x), __float2bfloat16_rn(fa.y + fb.y));
#endif
  }
};

__device__ __forceinline__ uint64_t tsuki_p2p_timer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint4 tsuki_ldcv_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 tsuki_ldcv_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t tsuki_ld_acq_sys_u32(volatile uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void tsuki_st_rel_sys_u32(
    volatile uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;"
               :: "l"(ptr), "r"(val)
               : "memory");
}

__device__ __forceinline__ float tsuki_p2p_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float tsuki_p2p_block_sum(float v, float* s_red) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = tsuki_p2p_warp_sum(v);
  if (lane == 0) {
    s_red[wid] = v;
  }
  __syncthreads();
  float acc = (threadIdx.x < kSandWarps) ? s_red[threadIdx.x] : 0.0f;
  if (wid == 0) {
    acc = tsuki_p2p_warp_sum(acc);
    if (lane == 0) {
      s_red[0] = acc;
    }
  }
  __syncthreads();
  const float out = s_red[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ float tsuki_p2p_warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float tsuki_p2p_block_max(float v, float* s_red) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = tsuki_p2p_warp_max(v);
  if (lane == 0) {
    s_red[wid] = v;
  }
  __syncthreads();
  float acc = (threadIdx.x < kSandWarps) ? s_red[threadIdx.x] : 0.0f;
  if (wid == 0) {
    acc = tsuki_p2p_warp_max(acc);
    if (lane == 0) {
      s_red[0] = acc;
    }
  }
  __syncthreads();
  const float out = s_red[0];
  __syncthreads();
  return out;
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_push_ar_kernel(
    const uint4* __restrict__ inp,
    uint4* __restrict__ out,
    uint32_t* __restrict__ d_seq,
    int* __restrict__ d_done,
    uint32_t* __restrict__ d_err,
    uint4* my_data,
    uint4* peer_data,
    volatile uint32_t* my_flags,
    volatile uint32_t* peer_flags,
    int slot_uint4,
    int n_uint4) {
  __shared__ uint32_t s_seq;
  __shared__ uint32_t s_timed_out;
  if (threadIdx.x == 0) {
    s_seq = (*static_cast<volatile uint32_t*>(d_seq)) + 1u;
    s_timed_out = 0u;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t slot = seq & kSlotMask;

  __threadfence();
  if (threadIdx.x == 0) {
    if (atomicAdd(d_done, 1) == static_cast<int>(gridDim.x) - 1) {
      *d_done = 0;
      *d_seq = seq;
    }
  }

  uint4* dst = peer_data + static_cast<size_t>(slot) * slot_uint4;
  const uint4* src_peer = my_data + static_cast<size_t>(slot) * slot_uint4;
  const int tid = blockIdx.x * kBlockThreads + threadIdx.x;
  const int stride = gridDim.x * kBlockThreads;

  for (int i = tid; i < n_uint4; i += stride) {
    dst[i] = inp[i];
  }
  __syncthreads();
  __threadfence_system();

  if (threadIdx.x == 0) {
    const uint32_t fidx = slot * kMaxBlocks + blockIdx.x;
    tsuki_st_rel_sys_u32(peer_flags + fidx, seq);
    const uint64_t deadline = tsuki_p2p_timer_ns() + kSpinTimeoutNs;
    uint32_t seen = 0u;
    uint32_t spin = 0u;
    while ((seen = tsuki_ld_acq_sys_u32(my_flags + fidx)) != seq) {
      if ((++spin & 255u) == 0u && tsuki_p2p_timer_ns() > deadline) {
        s_timed_out = 1u;
        tsuki_st_rel_sys_u32(
            d_err, 0x80000000u | (seq << 16) | (blockIdx.x << 8) | (seen & 0xffu));
        break;
      }
    }
  }
  __syncthreads();
  if (s_timed_out != 0u) {
    return;
  }

  for (int i = tid; i < n_uint4; i += stride) {
    const uint4 a = inp[i];
    const uint4 b = tsuki_ldcv_u4(src_peer + i);
    const Vec2* ha = reinterpret_cast<const Vec2*>(&a);
    const Vec2* hb = reinterpret_cast<const Vec2*>(&b);
    uint4 r;
    Vec2* hr = reinterpret_cast<Vec2*>(&r);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      hr[j] = Vec2Ops<Vec2>::add2(ha[j], hb[j]);
    }
    out[i] = r;
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_push_ar_sandwich_norm_kernel(
    const uint4* __restrict__ inp,
    const uint4* __restrict__ res_in,
    uint4* __restrict__ res_out,
    uint4* __restrict__ y_out,
    const uint4* __restrict__ w_post,
    const uint4* __restrict__ w_next,
    uint32_t* __restrict__ d_seq,
    int* __restrict__ d_done,
    uint32_t* __restrict__ d_err,
    uint4* my_data,
    uint4* peer_data,
    volatile uint32_t* my_flags,
    volatile uint32_t* peer_flags,
    int slot_uint4,
    int rows,
    int n_u4,
    float inv_n,
    float eps_post,
    float eps_next) {
  __shared__ uint32_t s_seq;
  __shared__ uint32_t s_timed_out;
  __shared__ float s_red[kSandWarps];
  if (threadIdx.x == 0) {
    s_seq = (*static_cast<volatile uint32_t*>(d_seq)) + 1u;
    s_timed_out = 0u;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t slot = seq & kSlotMask;

  __threadfence();
  if (threadIdx.x == 0) {
    if (atomicAdd(d_done, 1) == static_cast<int>(gridDim.x) - 1) {
      *d_done = 0;
      *d_seq = seq;
    }
  }

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t row_off = static_cast<int64_t>(row) * n_u4;
    const uint4* inp_row = inp + row_off;
    uint4* dst_row = peer_data + static_cast<size_t>(slot) * slot_uint4 + row_off;
#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        dst_row[idx] = inp_row[idx];
      }
    }
  }
  __syncthreads();
  __threadfence_system();

  if (threadIdx.x == 0) {
    const uint32_t fidx = slot * kMaxBlocks + blockIdx.x;
    tsuki_st_rel_sys_u32(peer_flags + fidx, seq);
    const uint64_t deadline = tsuki_p2p_timer_ns() + kSpinTimeoutNs;
    uint32_t seen = 0u;
    uint32_t spin = 0u;
    while ((seen = tsuki_ld_acq_sys_u32(my_flags + fidx)) != seq) {
      if ((++spin & 255u) == 0u && tsuki_p2p_timer_ns() > deadline) {
        s_timed_out = 1u;
        tsuki_st_rel_sys_u32(
            d_err, 0x81000000u | (seq << 16) | (blockIdx.x << 8) | (seen & 0xffu));
        break;
      }
    }
  }
  __syncthreads();
  if (s_timed_out != 0u) {
    return;
  }

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t row_off = static_cast<int64_t>(row) * n_u4;
    const uint4* inp_row = inp + row_off;
    const uint4* ri_row = res_in + row_off;
    uint4* ro_row = res_out + row_off;
    uint4* yo_row = y_out + row_off;
    const uint4* src_peer_row = my_data + static_cast<size_t>(slot) * slot_uint4 + row_off;
    uint4 rx[kSandMaxU4PerThread];
    uint4 rr[kSandMaxU4PerThread];
    float sq1 = 0.0f;
#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        const uint4 a = inp_row[idx];
        const uint4 b = tsuki_ldcv_u4(src_peer_row + idx);
        rr[it] = ri_row[idx];
        const Vec2* ha = reinterpret_cast<const Vec2*>(&a);
        const Vec2* hb = reinterpret_cast<const Vec2*>(&b);
        uint4 sum_v;
        Vec2* hs = reinterpret_cast<Vec2*>(&sum_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const Vec2 s = Vec2Ops<Vec2>::add2(ha[j], hb[j]);
          hs[j] = s;
          const float2 f = Vec2Ops<Vec2>::to_f2(s);
          sq1 += f.x * f.x + f.y * f.y;
        }
        rx[it] = sum_v;
      }
    }
    const float rstd1 = rsqrtf(tsuki_p2p_block_sum(sq1, s_red) * inv_n + eps_post);

    float sq2 = 0.0f;
#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        const uint4 wp = __ldg(w_post + idx);
        const Vec2* hx = reinterpret_cast<const Vec2*>(&rx[it]);
        const Vec2* hr = reinterpret_cast<const Vec2*>(&rr[it]);
        const Vec2* hw = reinterpret_cast<const Vec2*>(&wp);
        uint4 ro_vec;
        Vec2* ho = reinterpret_cast<Vec2*>(&ro_vec);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fx = Vec2Ops<Vec2>::to_f2(hx[j]);
          const float2 fr = Vec2Ops<Vec2>::to_f2(hr[j]);
          const float2 fw = Vec2Ops<Vec2>::to_f2(hw[j]);
          const float2 nxf = Vec2Ops<Vec2>::to_f2(
              Vec2Ops<Vec2>::from_f2(fx.x * rstd1 * fw.x, fx.y * rstd1 * fw.y));
          const Vec2 rv = Vec2Ops<Vec2>::from_f2(fr.x + nxf.x, fr.y + nxf.y);
          ho[j] = rv;
          const float2 rf = Vec2Ops<Vec2>::to_f2(rv);
          sq2 += rf.x * rf.x + rf.y * rf.y;
        }
        rr[it] = ro_vec;
        ro_row[idx] = ro_vec;
      }
    }
    const float rstd2 = rsqrtf(tsuki_p2p_block_sum(sq2, s_red) * inv_n + eps_next);

#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        const uint4 wn = __ldg(w_next + idx);
        const Vec2* ho = reinterpret_cast<const Vec2*>(&rr[it]);
        const Vec2* hw = reinterpret_cast<const Vec2*>(&wn);
        uint4 yo_vec;
        Vec2* hy = reinterpret_cast<Vec2*>(&yo_vec);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fo = Vec2Ops<Vec2>::to_f2(ho[j]);
          const float2 fw = Vec2Ops<Vec2>::to_f2(hw[j]);
          hy[j] = Vec2Ops<Vec2>::from_f2(fo.x * rstd2 * fw.x, fo.y * rstd2 * fw.y);
        }
        yo_row[idx] = yo_vec;
      }
    }
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_push_ar_sandwich_norm_i8_kernel(
    const uint4* __restrict__ inp,
    const uint4* __restrict__ res_in,
    uint4* __restrict__ res_out,
    uint4* __restrict__ y_out,
    const uint4* __restrict__ w_post,
    const uint4* __restrict__ w_next,
    uint32_t* __restrict__ d_seq,
    int* __restrict__ d_done,
    uint32_t* __restrict__ d_err,
    uint8_t* my_data_b,
    uint8_t* peer_data_b,
    volatile uint32_t* my_flags,
    volatile uint32_t* peer_flags,
    int slot_bytes,
    int rows,
    int n_u4,
    float inv_n,
    float eps_post,
    float eps_next) {
  __shared__ uint32_t s_seq;
  __shared__ uint32_t s_timed_out;
  __shared__ float s_red[kSandWarps];
  if (threadIdx.x == 0) {
    s_seq = (*static_cast<volatile uint32_t*>(d_seq)) + 1u;
    s_timed_out = 0u;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t slot = seq & kSlotMask;

  __threadfence();
  if (threadIdx.x == 0) {
    if (atomicAdd(d_done, 1) == static_cast<int>(gridDim.x) - 1) {
      *d_done = 0;
      *d_seq = seq;
    }
  }

  const int row_i8_stride_bytes = n_u4 * 8 + 16;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t row_off = static_cast<int64_t>(row) * n_u4;
    const uint4* inp_row = inp + row_off;
    uint8_t* dst_row_b = peer_data_b + static_cast<size_t>(slot) * slot_bytes +
                         static_cast<size_t>(row) * row_i8_stride_bytes;
    uint2* dst_q = reinterpret_cast<uint2*>(dst_row_b);
    float* dst_sc = reinterpret_cast<float*>(dst_row_b + n_u4 * 8);
    uint4 rx[kSandMaxU4PerThread];
    float amax = 0.0f;
#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        const uint4 vx = inp_row[idx];
        rx[it] = vx;
        const Vec2* hx = reinterpret_cast<const Vec2*>(&vx);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = Vec2Ops<Vec2>::to_f2(hx[j]);
          amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
      }
    }
    const float row_max = tsuki_p2p_block_max(amax, s_red);
    const float send_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (threadIdx.x == 0) *dst_sc = send_sc;
#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        const Vec2* hx = reinterpret_cast<const Vec2*>(&rx[it]);
        uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float2 f = Vec2Ops<Vec2>::to_f2(hx[j]);
          const int q0 = max(-127, min(127, __float2int_rn(f.x * inv_sc)));
          const int q1 = max(-127, min(127, __float2int_rn(f.y * inv_sc)));
          p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (j * 16));
          p0 |= (static_cast<uint32_t>(q1 & 0xFF) << (j * 16 + 8));
        }
#pragma unroll
        for (int j = 2; j < 4; ++j) {
          const float2 f = Vec2Ops<Vec2>::to_f2(hx[j]);
          const int q0 = max(-127, min(127, __float2int_rn(f.x * inv_sc)));
          const int q1 = max(-127, min(127, __float2int_rn(f.y * inv_sc)));
          p1 |= (static_cast<uint32_t>(q0 & 0xFF) << ((j - 2) * 16));
          p1 |= (static_cast<uint32_t>(q1 & 0xFF) << ((j - 2) * 16 + 8));
        }
        dst_q[idx] = make_uint2(p0, p1);
      }
    }
  }
  __syncthreads();
  __threadfence_system();

  if (threadIdx.x == 0) {
    const uint32_t fidx = slot * kMaxBlocks + blockIdx.x;
    tsuki_st_rel_sys_u32(peer_flags + fidx, seq);
    const uint64_t deadline = tsuki_p2p_timer_ns() + kSpinTimeoutNs;
    uint32_t seen = 0u;
    uint32_t spin = 0u;
    while ((seen = tsuki_ld_acq_sys_u32(my_flags + fidx)) != seq) {
      if ((++spin & 255u) == 0u && tsuki_p2p_timer_ns() > deadline) {
        s_timed_out = 1u;
        tsuki_st_rel_sys_u32(
            d_err, 0x82000000u | (seq << 16) | (blockIdx.x << 8) | (seen & 0xffu));
        break;
      }
    }
  }
  __syncthreads();
  if (s_timed_out != 0u) return;

  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    const int64_t row_off = static_cast<int64_t>(row) * n_u4;
    const uint4* inp_row = inp + row_off;
    const uint4* ri_row = res_in + row_off;
    uint4* ro_row = res_out + row_off;
    uint4* yo_row = y_out + row_off;
    const uint8_t* src_row_b = my_data_b + static_cast<size_t>(slot) * slot_bytes +
                               static_cast<size_t>(row) * row_i8_stride_bytes;
    const uint2* src_q = reinterpret_cast<const uint2*>(src_row_b);
    const float* src_sc = reinterpret_cast<const float*>(src_row_b + n_u4 * 8);
    if (threadIdx.x == 0) {
      float v;
      asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(src_sc) : "memory");
      s_red[0] = v;
    }
    __syncthreads();
    const float peer_sc = s_red[0];
    __syncthreads();
    uint4 rx[kSandMaxU4PerThread];
    uint4 rr[kSandMaxU4PerThread];
    float sq1 = 0.0f;
#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        const uint4 ax = inp_row[idx];
        rr[it] = ri_row[idx];
        const uint2 qb = tsuki_ldcv_u2(src_q + idx);
        const Vec2* ha = reinterpret_cast<const Vec2*>(&ax);
        uint4 sum_v;
        Vec2* hs = reinterpret_cast<Vec2*>(&sum_v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t w = (j < 2) ? qb.x : qb.y;
          const int sh = (j & 1) * 16;
          const int b0 = static_cast<int8_t>((w >> sh) & 0xFFu);
          const int b1 = static_cast<int8_t>((w >> (sh + 8)) & 0xFFu);
          const float2 fa = Vec2Ops<Vec2>::to_f2(ha[j]);
          const Vec2 sv = Vec2Ops<Vec2>::from_f2(
              fa.x + static_cast<float>(b0) * peer_sc,
              fa.y + static_cast<float>(b1) * peer_sc);
          hs[j] = sv;
          const float2 sf = Vec2Ops<Vec2>::to_f2(sv);
          sq1 += sf.x * sf.x + sf.y * sf.y;
        }
        rx[it] = sum_v;
      }
    }
    const float rstd1 = rsqrtf(tsuki_p2p_block_sum(sq1, s_red) * inv_n + eps_post);

    float sq2 = 0.0f;
#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        const uint4 wp = __ldg(w_post + idx);
        const Vec2* hx = reinterpret_cast<const Vec2*>(&rx[it]);
        const Vec2* hr = reinterpret_cast<const Vec2*>(&rr[it]);
        const Vec2* hw = reinterpret_cast<const Vec2*>(&wp);
        uint4 ro_vec;
        Vec2* ho = reinterpret_cast<Vec2*>(&ro_vec);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fx = Vec2Ops<Vec2>::to_f2(hx[j]);
          const float2 fr = Vec2Ops<Vec2>::to_f2(hr[j]);
          const float2 fw = Vec2Ops<Vec2>::to_f2(hw[j]);
          const float2 nxf = Vec2Ops<Vec2>::to_f2(
              Vec2Ops<Vec2>::from_f2(fx.x * rstd1 * fw.x, fx.y * rstd1 * fw.y));
          const Vec2 rv = Vec2Ops<Vec2>::from_f2(fr.x + nxf.x, fr.y + nxf.y);
          ho[j] = rv;
          const float2 rf = Vec2Ops<Vec2>::to_f2(rv);
          sq2 += rf.x * rf.x + rf.y * rf.y;
        }
        rr[it] = ro_vec;
        ro_row[idx] = ro_vec;
      }
    }
    const float rstd2 = rsqrtf(tsuki_p2p_block_sum(sq2, s_red) * inv_n + eps_next);

#pragma unroll
    for (int it = 0; it < kSandMaxU4PerThread; ++it) {
      const int idx = threadIdx.x + it * kBlockThreads;
      if (idx < n_u4) {
        const uint4 wn = __ldg(w_next + idx);
        const Vec2* ho = reinterpret_cast<const Vec2*>(&rr[it]);
        const Vec2* hw = reinterpret_cast<const Vec2*>(&wn);
        uint4 yo_vec;
        Vec2* hy = reinterpret_cast<Vec2*>(&yo_vec);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fo = Vec2Ops<Vec2>::to_f2(ho[j]);
          const float2 fw = Vec2Ops<Vec2>::to_f2(hw[j]);
          hy[j] = Vec2Ops<Vec2>::from_f2(fo.x * rstd2 * fw.x, fo.y * rstd2 * fw.y);
        }
        yo_row[idx] = yo_vec;
      }
    }
  }
}

__global__ void tsuki_p2p_dma_flag_kernel(
    volatile uint32_t* my_flag,
    volatile uint32_t* peer_flag,
    uint32_t* __restrict__ d_err,
    uint32_t seq) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    tsuki_st_rel_sys_u32(peer_flag, seq);
    const uint64_t deadline = tsuki_p2p_timer_ns() + kSpinTimeoutNs;
    uint32_t seen = 0u;
    while ((seen = tsuki_ld_acq_sys_u32(my_flag)) != seq) {
      if (tsuki_p2p_timer_ns() > deadline) {
        tsuki_st_rel_sys_u32(d_err, 0x90000000u | (seq << 8) | (seen & 0xffu));
        break;
      }
    }
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_add_u4_kernel(
    const uint4* __restrict__ a_ptr,
    const uint4* __restrict__ b_ptr,
    uint4* __restrict__ out_ptr,
    int64_t n_uint4) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
  for (int64_t i = tid; i < n_uint4; i += stride) {
    const uint4 a = a_ptr[i];
    const uint4 b = tsuki_ldcv_u4(b_ptr + i);
    const Vec2* ha = reinterpret_cast<const Vec2*>(&a);
    const Vec2* hb = reinterpret_cast<const Vec2*>(&b);
    uint4 r;
    Vec2* hr = reinterpret_cast<Vec2*>(&r);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      hr[j] = Vec2Ops<Vec2>::add2(ha[j], hb[j]);
    }
    out_ptr[i] = r;
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_dma_quant_i8_kernel(
    const uint4* __restrict__ inp,
    uint8_t* __restrict__ out_b,
    int rows,
    int n_u4) {
  __shared__ float s_red[kSandWarps];
  const int row = blockIdx.x;
  const int row_bytes = n_u4 * 8 + 16;
  const uint4* ri = inp + static_cast<int64_t>(row) * n_u4;
  uint8_t* rb = out_b + static_cast<int64_t>(row) * row_bytes;
  uint2* rq = reinterpret_cast<uint2*>(rb);
  float* rsc = reinterpret_cast<float*>(rb + n_u4 * 8);
  uint4 rx[kSandMaxU4PerThread];
  float amax = 0.0f;
#pragma unroll
  for (int it = 0; it < kSandMaxU4PerThread; ++it) {
    const int idx = threadIdx.x + it * kBlockThreads;
    if (idx < n_u4) {
      const uint4 vx = ri[idx];
      rx[it] = vx;
      const Vec2* hx = reinterpret_cast<const Vec2*>(&vx);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = Vec2Ops<Vec2>::to_f2(hx[j]);
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
  }
  const float rmax = tsuki_p2p_block_max(amax, s_red);
  const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
  const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  if (threadIdx.x == 0) *rsc = sc;
#pragma unroll
  for (int it = 0; it < kSandMaxU4PerThread; ++it) {
    const int idx = threadIdx.x + it * kBlockThreads;
    if (idx < n_u4) {
      const Vec2* hx = reinterpret_cast<const Vec2*>(&rx[it]);
      uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 f = Vec2Ops<Vec2>::to_f2(hx[j]);
        p0 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f.x * inv))) & 0xFF) << (j * 16));
        p0 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f.y * inv))) & 0xFF) << (j * 16 + 8));
      }
#pragma unroll
      for (int j = 2; j < 4; ++j) {
        const float2 f = Vec2Ops<Vec2>::to_f2(hx[j]);
        p1 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f.x * inv))) & 0xFF) << ((j - 2) * 16));
        p1 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f.y * inv))) & 0xFF) << ((j - 2) * 16 + 8));
      }
      rq[idx] = make_uint2(p0, p1);
    }
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_dma_deq_add_i8_kernel(
    const uint4* __restrict__ inp,
    const uint8_t* __restrict__ peer_b,
    uint4* __restrict__ out,
    int rows,
    int n_u4) {
  const int row = blockIdx.x;
  const int row_bytes = n_u4 * 8 + 16;
  const uint4* ri = inp + static_cast<int64_t>(row) * n_u4;
  uint4* ro = out + static_cast<int64_t>(row) * n_u4;
  const uint8_t* rb = peer_b + static_cast<int64_t>(row) * row_bytes;
  const uint2* rq = reinterpret_cast<const uint2*>(rb);
  float psc;
  asm volatile("ld.global.cv.f32 %0, [%1];"
               : "=f"(psc)
               : "l"(rb + n_u4 * 8)
               : "memory");
  for (int idx = threadIdx.x; idx < n_u4; idx += kBlockThreads) {
    const uint4 ax = ri[idx];
    const uint2 qb = tsuki_ldcv_u2(rq + idx);
    const Vec2* ha = reinterpret_cast<const Vec2*>(&ax);
    uint4 res;
    Vec2* hr = reinterpret_cast<Vec2*>(&res);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = (j < 2) ? qb.x : qb.y;
      const int sh = (j & 1) * 16;
      const int b0 = static_cast<int8_t>((w >> sh) & 0xFFu);
      const int b1 = static_cast<int8_t>((w >> (sh + 8)) & 0xFFu);
      const float2 fa = Vec2Ops<Vec2>::to_f2(ha[j]);
      hr[j] = Vec2Ops<Vec2>::from_f2(
          fa.x + static_cast<float>(b0) * psc,
          fa.y + static_cast<float>(b1) * psc);
    }
    ro[idx] = res;
  }
}

__global__ __launch_bounds__(128)
void tsuki_p2p_ag_pair_kernel(
    const uint8_t* __restrict__ a_in,
    const uint8_t* __restrict__ b_in,
    uint8_t* __restrict__ a_out,
    uint8_t* __restrict__ b_out,
    uint32_t* __restrict__ d_seq,
    uint32_t* __restrict__ d_err,
    uint8_t* my_buf,
    uint8_t* peer_buf,
    volatile uint32_t* my_flags,
    volatile uint32_t* peer_flags,
    int slot_bytes,
    int a_bytes,
    int b_bytes,
    int rows,
    int rank) {
  __shared__ uint32_t s_seq;
  __shared__ uint32_t s_timed_out;
  if (threadIdx.x == 0) {
    s_seq = (*static_cast<volatile uint32_t*>(d_seq)) + 1u;
    *d_seq = s_seq;
    s_timed_out = 0u;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t slot = seq & kSlotMask;
  uint8_t* dst = peer_buf + static_cast<size_t>(slot) * slot_bytes;
  const uint8_t* src_p = my_buf + static_cast<size_t>(slot) * slot_bytes;
  const int a_row_b = a_bytes / rows;
  const int b_row_b = b_bytes / rows;
  const int total_b = a_bytes + b_bytes;
  for (int i = threadIdx.x * 4; i < total_b; i += 128 * 4) {
    uint32_t v;
    if (i < a_bytes) v = *reinterpret_cast<const uint32_t*>(a_in + i);
    else v = *reinterpret_cast<const uint32_t*>(b_in + (i - a_bytes));
    *reinterpret_cast<uint32_t*>(dst + i) = v;
  }
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0) {
    const uint32_t fidx = slot * kMaxBlocks;
    tsuki_st_rel_sys_u32(peer_flags + fidx, seq);
    const uint64_t deadline = tsuki_p2p_timer_ns() + kSpinTimeoutNs;
    uint32_t seen = 0u;
    uint32_t spin = 0u;
    while ((seen = tsuki_ld_acq_sys_u32(my_flags + fidx)) != seq) {
      if ((++spin & 255u) == 0u && tsuki_p2p_timer_ns() > deadline) {
        s_timed_out = 1u;
        tsuki_st_rel_sys_u32(d_err, 0x83000000u | (seq << 16) | (seen & 0xffu));
        break;
      }
    }
  }
  __syncthreads();
  if (s_timed_out != 0u) return;
  const int my_off = rank;
  const int peer_off = 1 - rank;
  for (int i = threadIdx.x * 4; i < a_bytes; i += 128 * 4) {
    const int r = i / a_row_b;
    const int c = i - r * a_row_b;
    const uint32_t vm = *reinterpret_cast<const uint32_t*>(a_in + i);
    uint32_t vp;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(vp) : "l"(src_p + i) : "memory");
    *reinterpret_cast<uint32_t*>(a_out + (r * 2 + my_off) * a_row_b + c) = vm;
    *reinterpret_cast<uint32_t*>(a_out + (r * 2 + peer_off) * a_row_b + c) = vp;
  }
  for (int i = threadIdx.x * 4; i < b_bytes; i += 128 * 4) {
    const int r = i / b_row_b;
    const int c = i - r * b_row_b;
    const uint32_t vm = *reinterpret_cast<const uint32_t*>(b_in + i);
    uint32_t vp;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(vp) : "l"(src_p + a_bytes + i) : "memory");
    *reinterpret_cast<uint32_t*>(b_out + (r * 2 + my_off) * b_row_b + c) = vm;
    *reinterpret_cast<uint32_t*>(b_out + (r * 2 + peer_off) * b_row_b + c) = vp;
  }
}

}  // namespace

void tsuki_sm8x_p2p_enable_peer(int64_t peer) {
  const cudaError_t e = cudaDeviceEnablePeerAccess(static_cast<int>(peer), 0);
  if (e == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
  } else {
    TORCH_CHECK(e == cudaSuccess, "cudaDeviceEnablePeerAccess failed: ",
                cudaGetErrorString(e));
  }
}

int64_t tsuki_sm8x_p2p_alloc_ipc(int64_t bytes, torch::Tensor handle_out_cpu) {
  TORCH_CHECK(!handle_out_cpu.is_cuda() && handle_out_cpu.dtype() == at::kByte &&
                  handle_out_cpu.is_contiguous() &&
                  handle_out_cpu.numel() >= static_cast<int64_t>(sizeof(cudaIpcMemHandle_t)),
              "handle_out_cpu must be a contiguous CPU uint8 tensor >= sizeof(cudaIpcMemHandle_t)");
  void* ptr = nullptr;
  TORCH_CHECK(cudaMalloc(&ptr, static_cast<size_t>(bytes)) == cudaSuccess,
              "cudaMalloc failed for SM8x P2P ring");
  TORCH_CHECK(cudaMemset(ptr, 0, static_cast<size_t>(bytes)) == cudaSuccess,
              "cudaMemset failed for SM8x P2P ring");
  cudaIpcMemHandle_t h;
  TORCH_CHECK(cudaIpcGetMemHandle(&h, ptr) == cudaSuccess,
              "cudaIpcGetMemHandle failed");
  std::memcpy(handle_out_cpu.data_ptr<uint8_t>(), &h, sizeof(h));
  return reinterpret_cast<int64_t>(ptr);
}

int64_t tsuki_sm8x_p2p_open_ipc(torch::Tensor handle_in_cpu) {
  TORCH_CHECK(!handle_in_cpu.is_cuda() && handle_in_cpu.dtype() == at::kByte &&
                  handle_in_cpu.is_contiguous() &&
                  handle_in_cpu.numel() >= static_cast<int64_t>(sizeof(cudaIpcMemHandle_t)),
              "handle_in_cpu must be a contiguous CPU uint8 tensor");
  cudaIpcMemHandle_t h;
  std::memcpy(&h, handle_in_cpu.data_ptr<uint8_t>(), sizeof(h));
  void* ptr = nullptr;
  TORCH_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess,
              "cudaIpcOpenMemHandle failed");
  return reinterpret_cast<int64_t>(ptr);
}

void tsuki_sm8x_p2p_close_ipc(int64_t peer_ptr) {
  if (peer_ptr != 0) {
    cudaIpcCloseMemHandle(reinterpret_cast<void*>(peer_ptr));
  }
}

void tsuki_sm8x_p2p_free(int64_t local_ptr) {
  if (local_ptr != 0) {
    cudaFree(reinterpret_cast<void*>(local_ptr));
  }
}

std::vector<int64_t> tsuki_sm8x_p2p_alloc_host_err() {
  void* host_ptr = nullptr;
  const cudaError_t e1 = cudaHostAlloc(&host_ptr, 64, cudaHostAllocMapped);
  TORCH_CHECK(e1 == cudaSuccess, "cudaHostAlloc mapped failed: ", cudaGetErrorString(e1));
  std::memset(host_ptr, 0, 64);
  void* dev_ptr = nullptr;
  const cudaError_t e2 = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
  if (e2 != cudaSuccess) {
    cudaFreeHost(host_ptr);
    TORCH_CHECK(false, "cudaHostGetDevicePointer failed: ", cudaGetErrorString(e2));
  }
  return {reinterpret_cast<int64_t>(host_ptr), reinterpret_cast<int64_t>(dev_ptr)};
}

void tsuki_sm8x_p2p_free_host_err(int64_t host_ptr) {
  if (host_ptr != 0) {
    cudaFreeHost(reinterpret_cast<void*>(host_ptr));
  }
}

void tsuki_sm8x_p2p_ar(
    torch::Tensor inp,
    torch::Tensor out,
    torch::Tensor d_seq,
    torch::Tensor d_done,
    int64_t err_dev_ptr,
    int64_t my_buf,
    int64_t peer_buf,
    int64_t my_flag,
    int64_t peer_flag,
    int64_t max_bytes,
    bool is_bf16) {
  const c10::cuda::CUDAGuard guard(inp.device());
  const int64_t n_uint4 = inp.numel() / 8;
  if (n_uint4 <= 0) {
    return;
  }
  const int64_t nbytes = inp.numel() * 2;
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel(),
              "p2p_ar requires contiguous matching inp/out");
  TORCH_CHECK(nbytes <= max_bytes && (nbytes & 15) == 0,
              "p2p_ar payload exceeds slot max_bytes or is unaligned");
  TORCH_CHECK(err_dev_ptr != 0 && my_buf != 0 && peer_buf != 0 && my_flag != 0 && peer_flag != 0,
              "p2p_ar received null IPC/err pointer");
  const int slot_u4 = static_cast<int>(max_bytes / 16);
  const int num_blocks = (nbytes <= 32768) ? 4 : 8;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (is_bf16) {
    tsuki_p2p_push_ar_kernel<__nv_bfloat162><<<num_blocks, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(inp.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
        d_done.data_ptr<int>(),
        reinterpret_cast<uint32_t*>(err_dev_ptr),
        reinterpret_cast<uint4*>(my_buf),
        reinterpret_cast<uint4*>(peer_buf),
        reinterpret_cast<volatile uint32_t*>(my_flag),
        reinterpret_cast<volatile uint32_t*>(peer_flag),
        slot_u4,
        static_cast<int>(n_uint4));
  } else {
    tsuki_p2p_push_ar_kernel<__half2><<<num_blocks, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(inp.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
        d_done.data_ptr<int>(),
        reinterpret_cast<uint32_t*>(err_dev_ptr),
        reinterpret_cast<uint4*>(my_buf),
        reinterpret_cast<uint4*>(peer_buf),
        reinterpret_cast<volatile uint32_t*>(my_flag),
        reinterpret_cast<volatile uint32_t*>(peer_flag),
        slot_u4,
        static_cast<int>(n_uint4));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> tsuki_sm8x_p2p_ar_sandwich_norm(
    torch::Tensor inp,
    torch::Tensor residual,
    torch::Tensor w_post,
    torch::Tensor w_next,
    double eps_post,
    double eps_next,
    bool inplace_res,
    bool use_i8,
    bool is_bf16,
    torch::Tensor d_seq,
    torch::Tensor d_done,
    int64_t err_dev_ptr,
    int64_t my_buf,
    int64_t peer_buf,
    int64_t my_flag,
    int64_t peer_flag,
    int64_t max_bytes) {
  const c10::cuda::CUDAGuard guard(inp.device());
  const int64_t rows = inp.size(0);
  const int64_t n = inp.size(1);
  auto y_out = torch::empty_like(inp);
  auto res_out = inplace_res ? residual : torch::empty_like(residual);
  if (rows == 0 || n == 0) {
    return {res_out, y_out};
  }
  TORCH_CHECK(rows <= 128 && rows * n * 2 <= max_bytes && (n & 7) == 0 && n <= 8192,
              "p2p_ar_sandwich_norm shape exceeds ring buffer bounds");
  TORCH_CHECK(err_dev_ptr != 0 && my_buf != 0 && peer_buf != 0 && my_flag != 0 && peer_flag != 0,
              "p2p_ar_sandwich_norm received null IPC/err pointer");
  const int n_u4 = static_cast<int>(n / 8);
  const unsigned n_blocks = static_cast<unsigned>(rows < kMaxBlocks ? rows : kMaxBlocks);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float inv_n = 1.0f / static_cast<float>(n);
  const float ep = static_cast<float>(eps_post);
  const float en = static_cast<float>(eps_next);
  if (use_i8 && rows * (n_u4 * 8 + 16) <= max_bytes) {
    if (is_bf16) {
      tsuki_p2p_push_ar_sandwich_norm_i8_kernel<__nv_bfloat162>
          <<<n_blocks, kBlockThreads, 0, stream>>>(
              reinterpret_cast<const uint4*>(inp.data_ptr()),
              reinterpret_cast<const uint4*>(residual.data_ptr()),
              reinterpret_cast<uint4*>(res_out.data_ptr()),
              reinterpret_cast<uint4*>(y_out.data_ptr()),
              reinterpret_cast<const uint4*>(w_post.data_ptr()),
              reinterpret_cast<const uint4*>(w_next.data_ptr()),
              reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
              d_done.data_ptr<int>(),
              reinterpret_cast<uint32_t*>(err_dev_ptr),
              reinterpret_cast<uint8_t*>(my_buf),
              reinterpret_cast<uint8_t*>(peer_buf),
              reinterpret_cast<volatile uint32_t*>(my_flag),
              reinterpret_cast<volatile uint32_t*>(peer_flag),
              static_cast<int>(max_bytes), static_cast<int>(rows), n_u4, inv_n, ep, en);
    } else {
      tsuki_p2p_push_ar_sandwich_norm_i8_kernel<__half2>
          <<<n_blocks, kBlockThreads, 0, stream>>>(
              reinterpret_cast<const uint4*>(inp.data_ptr()),
              reinterpret_cast<const uint4*>(residual.data_ptr()),
              reinterpret_cast<uint4*>(res_out.data_ptr()),
              reinterpret_cast<uint4*>(y_out.data_ptr()),
              reinterpret_cast<const uint4*>(w_post.data_ptr()),
              reinterpret_cast<const uint4*>(w_next.data_ptr()),
              reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
              d_done.data_ptr<int>(),
              reinterpret_cast<uint32_t*>(err_dev_ptr),
              reinterpret_cast<uint8_t*>(my_buf),
              reinterpret_cast<uint8_t*>(peer_buf),
              reinterpret_cast<volatile uint32_t*>(my_flag),
              reinterpret_cast<volatile uint32_t*>(peer_flag),
              static_cast<int>(max_bytes), static_cast<int>(rows), n_u4, inv_n, ep, en);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {res_out, y_out};
  }
  const int slot_u4 = static_cast<int>(max_bytes / 16);
  if (is_bf16) {
    tsuki_p2p_push_ar_sandwich_norm_kernel<__nv_bfloat162>
        <<<n_blocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(inp.data_ptr()),
            reinterpret_cast<const uint4*>(residual.data_ptr()),
            reinterpret_cast<uint4*>(res_out.data_ptr()),
            reinterpret_cast<uint4*>(y_out.data_ptr()),
            reinterpret_cast<const uint4*>(w_post.data_ptr()),
            reinterpret_cast<const uint4*>(w_next.data_ptr()),
            reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
            d_done.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(err_dev_ptr),
            reinterpret_cast<uint4*>(my_buf),
            reinterpret_cast<uint4*>(peer_buf),
            reinterpret_cast<volatile uint32_t*>(my_flag),
            reinterpret_cast<volatile uint32_t*>(peer_flag),
            slot_u4, static_cast<int>(rows), n_u4, inv_n, ep, en);
  } else {
    tsuki_p2p_push_ar_sandwich_norm_kernel<__half2>
        <<<n_blocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(inp.data_ptr()),
            reinterpret_cast<const uint4*>(residual.data_ptr()),
            reinterpret_cast<uint4*>(res_out.data_ptr()),
            reinterpret_cast<uint4*>(y_out.data_ptr()),
            reinterpret_cast<const uint4*>(w_post.data_ptr()),
            reinterpret_cast<const uint4*>(w_next.data_ptr()),
            reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
            d_done.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(err_dev_ptr),
            reinterpret_cast<uint4*>(my_buf),
            reinterpret_cast<uint4*>(peer_buf),
            reinterpret_cast<volatile uint32_t*>(my_flag),
            reinterpret_cast<volatile uint32_t*>(peer_flag),
            slot_u4, static_cast<int>(rows), n_u4, inv_n, ep, en);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {res_out, y_out};
}

void tsuki_sm8x_p2p_dma_ar(
    torch::Tensor inp,
    torch::Tensor out,
    int64_t err_dev_ptr,
    int64_t my_buf,
    int64_t peer_buf,
    int64_t my_flag,
    int64_t peer_flag,
    int64_t peer_dev,
    int64_t seq_pair,
    int64_t dma_max_bytes,
    bool use_i8,
    bool is_bf16) {
  const c10::cuda::CUDAGuard guard(inp.device());
  const int64_t n_uint4 = inp.numel() / 8;
  if (n_uint4 <= 0) {
    return;
  }
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel(),
              "p2p_dma_ar requires contiguous matching inp/out");
  TORCH_CHECK(dma_max_bytes > 0 && err_dev_ptr != 0 && my_buf != 0 && peer_buf != 0 &&
                  my_flag != 0 && peer_flag != 0,
              "p2p_dma_ar invalid buffer bounds or null pointer");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const uint32_t seq = static_cast<uint32_t>(seq_pair);
  uint32_t* err_ptr = reinterpret_cast<uint32_t*>(err_dev_ptr);
  volatile uint32_t* my_f = reinterpret_cast<volatile uint32_t*>(my_flag);
  volatile uint32_t* peer_f = reinterpret_cast<volatile uint32_t*>(peer_flag);
  if (use_i8 && inp.dim() == 2 && (inp.size(1) & 7) == 0 && inp.size(1) <= 8192) {
    const int64_t rows64 = inp.size(0);
    const int64_t n_u4_64 = inp.size(1) / 8;
    const size_t i8_bytes = static_cast<size_t>(rows64) * static_cast<size_t>(n_u4_64 * 8 + 16);
    const size_t send_off = 28u * 1024u * 1024u;
    TORCH_CHECK(static_cast<size_t>(dma_max_bytes) >= 2u * send_off && i8_bytes <= send_off,
                "p2p_dma_ar i8 payload exceeds disjoint 28MiB staging buffer");
    const int rows = static_cast<int>(rows64);
    const int n_u4 = static_cast<int>(n_u4_64);
    uint8_t* send_buf = reinterpret_cast<uint8_t*>(my_buf) + send_off;
    if (is_bf16) {
      tsuki_p2p_dma_quant_i8_kernel<__nv_bfloat162><<<rows, kBlockThreads, 0, stream>>>(
          reinterpret_cast<const uint4*>(inp.data_ptr()), send_buf, rows, n_u4);
    } else {
      tsuki_p2p_dma_quant_i8_kernel<__half2><<<rows, kBlockThreads, 0, stream>>>(
          reinterpret_cast<const uint4*>(inp.data_ptr()), send_buf, rows, n_u4);
    }
    tsuki_p2p_dma_flag_kernel<<<1, 32, 0, stream>>>(my_f, peer_f, err_ptr, seq);
    const cudaError_t e = cudaMemcpyPeerAsync(
        reinterpret_cast<void*>(peer_buf),
        static_cast<int>(peer_dev),
        send_buf,
        inp.get_device(),
        i8_bytes,
        stream);
    TORCH_CHECK(e == cudaSuccess, "cudaMemcpyPeerAsync i8 failed: ", cudaGetErrorString(e));
    tsuki_p2p_dma_flag_kernel<<<1, 32, 0, stream>>>(my_f + 16, peer_f + 16, err_ptr, seq);
    if (is_bf16) {
      tsuki_p2p_dma_deq_add_i8_kernel<__nv_bfloat162><<<rows, kBlockThreads, 0, stream>>>(
          reinterpret_cast<const uint4*>(inp.data_ptr()),
          reinterpret_cast<const uint8_t*>(my_buf),
          reinterpret_cast<uint4*>(out.data_ptr()), rows, n_u4);
    } else {
      tsuki_p2p_dma_deq_add_i8_kernel<__half2><<<rows, kBlockThreads, 0, stream>>>(
          reinterpret_cast<const uint4*>(inp.data_ptr()),
          reinterpret_cast<const uint8_t*>(my_buf),
          reinterpret_cast<uint4*>(out.data_ptr()), rows, n_u4);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const int64_t nbytes = n_uint4 * 16;
  TORCH_CHECK(nbytes <= dma_max_bytes, "p2p_dma_ar payload exceeds dma_max_bytes");
  tsuki_p2p_dma_flag_kernel<<<1, 32, 0, stream>>>(my_f, peer_f, err_ptr, seq);
  const cudaError_t e = cudaMemcpyPeerAsync(
      reinterpret_cast<void*>(peer_buf),
      static_cast<int>(peer_dev),
      inp.data_ptr(),
      inp.get_device(),
      static_cast<size_t>(nbytes),
      stream);
  TORCH_CHECK(e == cudaSuccess, "cudaMemcpyPeerAsync failed: ", cudaGetErrorString(e));
  tsuki_p2p_dma_flag_kernel<<<1, 32, 0, stream>>>(my_f + 16, peer_f + 16, err_ptr, seq);
  const int64_t est = (n_uint4 + kBlockThreads - 1) / kBlockThreads;
  const int blocks = static_cast<int>(est < 80 ? est : 80);
  if (is_bf16) {
    tsuki_p2p_add_u4_kernel<__nv_bfloat162><<<blocks, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(inp.data_ptr()),
        reinterpret_cast<const uint4*>(my_buf),
        reinterpret_cast<uint4*>(out.data_ptr()), n_uint4);
  } else {
    tsuki_p2p_add_u4_kernel<__half2><<<blocks, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(inp.data_ptr()),
        reinterpret_cast<const uint4*>(my_buf),
        reinterpret_cast<uint4*>(out.data_ptr()), n_uint4);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> tsuki_sm8x_p2p_ag_pair(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor d_seq,
    torch::Tensor d_done,
    int64_t err_dev_ptr,
    int64_t my_buf,
    int64_t peer_buf,
    int64_t my_flag,
    int64_t peer_flag,
    int64_t max_bytes,
    int64_t rank) {
  (void)d_done;
  const c10::cuda::CUDAGuard guard(a.device());
  const int64_t a_bytes64 = a.numel() * a.element_size();
  const int64_t b_bytes64 = b.numel() * b.element_size();
  TORCH_CHECK(a_bytes64 + b_bytes64 <= max_bytes && err_dev_ptr != 0 &&
                  my_buf != 0 && peer_buf != 0 && my_flag != 0 && peer_flag != 0,
              "p2p_ag_pair payload exceeds ring buffer or null pointer");
  auto a_out = torch::empty({a.size(0), a.size(1) * 2}, a.options());
  auto b_out = torch::empty({b.size(0), b.size(1) * 2}, b.options());
  tsuki_p2p_ag_pair_kernel<<<1, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(a.data_ptr()),
      reinterpret_cast<const uint8_t*>(b.data_ptr()),
      reinterpret_cast<uint8_t*>(a_out.data_ptr()),
      reinterpret_cast<uint8_t*>(b_out.data_ptr()),
      reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
      reinterpret_cast<uint32_t*>(err_dev_ptr),
      reinterpret_cast<uint8_t*>(my_buf),
      reinterpret_cast<uint8_t*>(peer_buf),
      reinterpret_cast<volatile uint32_t*>(my_flag),
      reinterpret_cast<volatile uint32_t*>(peer_flag),
      static_cast<int>(max_bytes),
      static_cast<int>(a_bytes64),
      static_cast<int>(b_bytes64),
      static_cast<int>(a.size(0)),
      static_cast<int>(rank));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {a_out, b_out};
}
"""


@contextmanager
def _build_lock(name: str):
    try:
        import fcntl
    except ImportError:
        yield
        return
    path = os.path.join(tempfile.gettempdir(), f".{name}.lock")
    with open(path, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@functools.lru_cache(maxsize=1)
def _nvcc_available() -> bool:
    return shutil.which("nvcc") is not None


def _p2p_ext_or_none(device: Optional[Union[int, torch.device]] = None):
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    cap = torch.cuda.get_device_capability(device)
    if cap not in _SUPPORTED_CAPS:
        return None
    ext = _loaded_exts.get(cap)
    if ext is not None:
        return ext
    if not _nvcc_available() or torch.cuda.is_current_stream_capturing():
        return None
    ext_name = f"tsukinokan_sm8x_p2p_allreduce_sm{cap[0]}{cap[1]}_v1"
    try:
        from torch.utils.cpp_extension import load_inline

        with _build_lock(ext_name):
            ext = load_inline(
                name=ext_name,
                cpp_sources=_CPP_SOURCES,
                cuda_sources=_CUDA_SOURCES,
                functions=[
                    "tsuki_sm8x_p2p_ar",
                    "tsuki_sm8x_p2p_ar_sandwich_norm",
                    "tsuki_sm8x_p2p_dma_ar",
                    "tsuki_sm8x_p2p_ag_pair",
                    "tsuki_sm8x_p2p_enable_peer",
                    "tsuki_sm8x_p2p_alloc_ipc",
                    "tsuki_sm8x_p2p_open_ipc",
                    "tsuki_sm8x_p2p_close_ipc",
                    "tsuki_sm8x_p2p_free",
                    "tsuki_sm8x_p2p_alloc_host_err",
                    "tsuki_sm8x_p2p_free_host_err",
                ],
                extra_cuda_cflags=["-O3", f"-arch=sm_{cap[0]}{cap[1]}"],
                extra_cflags=["-O3"],
                verbose=False,
            )
        _loaded_exts[cap] = ext
    except Exception as exc:
        logger.warning("tsuki SM%d%d P2P allreduce build failed: %s", cap[0], cap[1], exc)
        return None
    return ext


def warmup_tsuki_sm8x_p2p_allreduce(
    device: Optional[Union[int, torch.device]] = None,
) -> bool:
    return _p2p_ext_or_none(device) is not None


def _gather_group_objects(group: ProcessGroup, rank: int, obj):
    """Exchange small metadata via broadcast_object_list (Gloo + inference_mode safe)."""
    world_size = dist.get_world_size(group=group)
    ranks = sorted(dist.get_process_group_ranks(group=group))
    slots = [[obj] if i == rank else [None] for i in range(world_size)]
    for i, src_rank in enumerate(ranks):
        dist.broadcast_object_list(slots[i], src=src_rank, group=group, device="cpu")
    return [slot[0] for slot in slots]


class TsukiSm8xP2pAllreduce:
    """Direct 1-hop GPU P2P FP16/BF16 AllReduce for TP=2 SM80/SM86 PCIe pairs."""

    def __init__(
        self,
        group: ProcessGroup,
        device: Union[int, str, torch.device],
        *,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        dma_max_bytes: int = _DEFAULT_DMA_MAX_BYTES,
        use_i8: bool = False,
    ) -> None:
        self._group = group
        self._device = (
            torch.device(f"cuda:{device}")
            if isinstance(device, int)
            else torch.device(device)
        )
        self._rank = dist.get_rank(group=group)
        self._world_size = dist.get_world_size(group=group)
        if self._world_size != 2:
            raise ValueError(
                f"SM8x P2P allreduce requires world_size=2, got {self._world_size}"
            )
        if max_bytes <= 0 or max_bytes % 16 != 0 or max_bytes > _MAX_CONFIG_BYTES:
            raise ValueError(f"invalid max_bytes={max_bytes}")
        if (
            dma_max_bytes < 0
            or dma_max_bytes % 16 != 0
            or dma_max_bytes > _MAX_DMA_CONFIG_BYTES
        ):
            raise ValueError(f"invalid dma_max_bytes={dma_max_bytes}")
        self._max_bytes = int(max_bytes)
        self._dma_max_bytes = int(dma_max_bytes)
        self._use_i8 = bool(use_i8)
        self._ext = _p2p_ext_or_none(self._device)
        if self._ext is None:
            raise RuntimeError("SM8x P2P allreduce extension unavailable")
        self._my_buf = 0
        self._peer_buf = 0
        self._my_flag = 0
        self._peer_flag = 0
        self._dma_my_buf = 0
        self._dma_peer_buf = 0
        self._dma_my_flag = 0
        self._dma_peer_flag = 0
        self._dma_seq = 0
        self._peer_idx = -1
        self._d_seq = torch.zeros(1, dtype=torch.int32, device=self._device)
        self._d_done = torch.zeros(1, dtype=torch.int32, device=self._device)
        self._err_host = 0
        self._err_dev = 0
        self._err_view = None
        self._closed = False

        local_idx = (
            self._device.index
            if self._device.index is not None
            else torch.cuda.current_device()
        )
        all_idx = _gather_group_objects(group, self._rank, local_idx)
        peer_idx = int(all_idx[1 - self._rank])
        if (
            peer_idx == local_idx
            or peer_idx < 0
            or peer_idx >= torch.cuda.device_count()
        ):
            raise RuntimeError(
                f"invalid peer device index {peer_idx} for local cuda:{local_idx}"
            )
        if not torch.cuda.can_device_access_peer(local_idx, peer_idx):
            raise RuntimeError(
                f"direct P2P unavailable between cuda:{local_idx} and cuda:{peer_idx}"
            )
        self._peer_idx = peer_idx

        with torch.cuda.device(self._device):
            self._ext.tsuki_sm8x_p2p_enable_peer(peer_idx)
            self._err_host, self._err_dev = (
                int(p) for p in self._ext.tsuki_sm8x_p2p_alloc_host_err()
            )
            self._err_view = ctypes.c_uint32.from_address(self._err_host)
            buf_bytes = (
                _SLOT_COUNT * self._max_bytes + _SLOT_COUNT * _MAX_BLOCKS * 4 + 4096
            )
            h_local_cpu = torch.zeros(64, dtype=torch.uint8)
            try:
                self._my_buf = int(
                    self._ext.tsuki_sm8x_p2p_alloc_ipc(buf_bytes, h_local_cpu)
                )
                all_handles = _gather_group_objects(
                    group, self._rank, bytes(h_local_cpu.numpy().tobytes())
                )
                peer_handle_cpu = torch.frombuffer(
                    bytearray(all_handles[1 - self._rank]), dtype=torch.uint8
                )
                self._peer_buf = int(
                    self._ext.tsuki_sm8x_p2p_open_ipc(peer_handle_cpu)
                )
                self._my_flag = self._my_buf + _SLOT_COUNT * self._max_bytes
                self._peer_flag = self._peer_buf + _SLOT_COUNT * self._max_bytes
                if self._dma_max_bytes > 0:
                    dma_bytes = self._dma_max_bytes + 4096
                    dh_local_cpu = torch.zeros(64, dtype=torch.uint8)
                    self._dma_my_buf = int(
                        self._ext.tsuki_sm8x_p2p_alloc_ipc(dma_bytes, dh_local_cpu)
                    )
                    all_dh = _gather_group_objects(
                        group, self._rank, bytes(dh_local_cpu.numpy().tobytes())
                    )
                    peer_dh_cpu = torch.frombuffer(
                        bytearray(all_dh[1 - self._rank]), dtype=torch.uint8
                    )
                    self._dma_peer_buf = int(
                        self._ext.tsuki_sm8x_p2p_open_ipc(peer_dh_cpu)
                    )
                    self._dma_my_flag = self._dma_my_buf + self._dma_max_bytes
                    self._dma_peer_flag = self._dma_peer_buf + self._dma_max_bytes
                dist.barrier(group=group)
                self._run_startup_self_test()
            except Exception:
                self.close()
                raise

    def _run_startup_self_test(self) -> None:
        """Verify live TP=2 P2P link and ring kernel with a 256-byte payload."""
        probe = torch.full(
            (128,), float(self._rank + 1), dtype=torch.float16, device=self._device
        )
        out = torch.empty_like(probe)
        self._ext.tsuki_sm8x_p2p_ar(
            probe,
            out,
            self._d_seq,
            self._d_done,
            self._err_dev,
            self._my_buf,
            self._peer_buf,
            self._my_flag,
            self._peer_flag,
            self._max_bytes,
            False,
        )
        torch.cuda.synchronize(self._device)
        self.check_error()
        if not torch.allclose(out, torch.full_like(out, 3.0), rtol=0.0, atol=0.0):
            raise RuntimeError("SM8x TP2 P2P allreduce self-test value mismatch")
        dist.barrier(group=self._group)

    @property
    def mode(self) -> str:
        return "pcie_tp2"

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_ar_bytes(self) -> int:
        return (
            self._dma_max_bytes
            if self._dma_max_bytes > self._max_bytes
            else self._max_bytes
        )

    def check_error(self) -> None:
        if self._err_view is not None:
            err = self._err_view.value
            if err != 0:
                raise RuntimeError(
                    f"SM8x P2P allreduce peer timeout/error on cuda:{self._device.index}: 0x{err:08x}"
                )

    def can_all_reduce(
        self, inp: torch.Tensor, *, is_capturing: bool = False
    ) -> bool:
        if self._closed or self._ext is None:
            return False
        if (
            inp.dtype not in (torch.float16, torch.bfloat16)
            or not inp.is_cuda
            or not inp.is_contiguous()
            or inp.device != self._device
        ):
            return False
        n_elem = inp.numel()
        if n_elem == 0 or (n_elem & 7) != 0 or (inp.data_ptr() & 15) != 0:
            return False
        nbytes = n_elem * 2
        if nbytes <= self._max_bytes:
            return True
        return (
            not is_capturing
            and self._dma_my_buf != 0
            and nbytes <= self._dma_max_bytes
        )

    def all_reduce(self, inp: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.can_all_reduce(
            inp, is_capturing=torch.cuda.is_current_stream_capturing()
        ):
            return None
        self.check_error()
        nbytes = inp.numel() * 2
        is_bf16 = inp.dtype is torch.bfloat16
        if nbytes <= self._max_bytes:
            out = torch.empty_like(inp)
            self._ext.tsuki_sm8x_p2p_ar(
                inp,
                out,
                self._d_seq,
                self._d_done,
                self._err_dev,
                self._my_buf,
                self._peer_buf,
                self._my_flag,
                self._peer_flag,
                self._max_bytes,
                is_bf16,
            )
            return out
        self._dma_seq = (self._dma_seq + 1) & 0x00FFFFFF
        if self._dma_seq == 0:
            self._dma_seq = 1
        out = torch.empty_like(inp)
        use_i8_dma = (
            self._use_i8
            and inp.ndim == 2
            and (inp.shape[1] & 7) == 0
            and inp.shape[1] <= 8192
            and self._dma_max_bytes >= 56 * 1024 * 1024
            and inp.shape[0] * (inp.shape[1] + 16) <= 28 * 1024 * 1024
        )
        self._ext.tsuki_sm8x_p2p_dma_ar(
            inp,
            out,
            self._err_dev,
            self._dma_my_buf,
            self._dma_peer_buf,
            self._dma_my_flag,
            self._dma_peer_flag,
            self._peer_idx,
            self._dma_seq,
            self._dma_max_bytes,
            use_i8_dma,
            is_bf16,
        )
        return out

    def all_gather_pair(self, a: torch.Tensor, b: torch.Tensor):
        if self._closed or self._ext is None:
            return None
        self.check_error()
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.shape[0] != b.shape[0]
            or a.shape[0] <= 0
            or not a.is_cuda
            or not b.is_cuda
            or not a.is_contiguous()
            or not b.is_contiguous()
            or a.device != self._device
            or b.device != self._device
        ):
            return None
        a_b = a.numel() * a.element_size()
        b_b = b.numel() * b.element_size()
        if (
            a_b + b_b == 0
            or a_b + b_b > self._max_bytes
            or ((a.element_size() * a.shape[1]) & 3) != 0
            or ((b.element_size() * b.shape[1]) & 3) != 0
            or ((a.data_ptr() | b.data_ptr()) & 3) != 0
        ):
            return None
        a_out, b_out = self._ext.tsuki_sm8x_p2p_ag_pair(
            a,
            b,
            self._d_seq,
            self._d_done,
            self._err_dev,
            self._my_buf,
            self._peer_buf,
            self._my_flag,
            self._peer_flag,
            self._max_bytes,
            self._rank,
        )
        return a_out, b_out

    def all_reduce_sandwich_norm(
        self,
        inp: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        w_next: torch.Tensor,
        eps_post: float,
        eps_next: float,
        *,
        inplace_res: bool = True,
    ):
        if self._closed or self._ext is None:
            return None
        self.check_error()
        dt = inp.dtype
        if (
            inp.ndim != 2
            or dt not in (torch.float16, torch.bfloat16)
            or residual.dtype is not dt
            or w_post.dtype is not dt
            or w_next.dtype is not dt
            or not inp.is_cuda
            or not inp.is_contiguous()
            or not residual.is_contiguous()
            or not w_post.is_contiguous()
            or not w_next.is_contiguous()
            or inp.shape != residual.shape
            or w_post.shape != (inp.shape[1],)
            or w_next.shape != (inp.shape[1],)
            or inp.device != self._device
            or residual.device != self._device
            or w_post.device != self._device
            or w_next.device != self._device
        ):
            return None
        rows, n = inp.shape
        if not (1 <= rows <= _MAX_SAND_ROWS) or n == 0 or (n & 7) != 0 or n > 8192:
            return None
        if rows * n * 2 > self._max_bytes:
            return None
        if (
            (
                inp.data_ptr()
                | residual.data_ptr()
                | w_post.data_ptr()
                | w_next.data_ptr()
            )
            & 15
        ) != 0:
            return None
        res_out, y_out = self._ext.tsuki_sm8x_p2p_ar_sandwich_norm(
            inp,
            residual,
            w_post,
            w_next,
            float(eps_post),
            float(eps_next),
            inplace_res,
            self._use_i8,
            dt is torch.bfloat16,
            self._d_seq,
            self._d_done,
            self._err_dev,
            self._my_buf,
            self._peer_buf,
            self._my_flag,
            self._peer_flag,
            self._max_bytes,
        )
        return res_out, y_out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._err_view is not None:
            err = self._err_view.value
            if err != 0:
                logger.error(
                    "SM8x P2P allreduce recorded peer timeout/error on cuda:%s: 0x%08x",
                    self._device.index,
                    err,
                )
            self._err_view = None
        if self._ext is not None:
            if self._dma_peer_buf:
                self._ext.tsuki_sm8x_p2p_close_ipc(self._dma_peer_buf)
                self._dma_peer_buf = 0
            if self._dma_my_buf:
                self._ext.tsuki_sm8x_p2p_free(self._dma_my_buf)
                self._dma_my_buf = 0
            if self._peer_buf:
                self._ext.tsuki_sm8x_p2p_close_ipc(self._peer_buf)
                self._peer_buf = 0
            if self._my_buf:
                self._ext.tsuki_sm8x_p2p_free(self._my_buf)
                self._my_buf = 0
            if self._err_host:
                self._ext.tsuki_sm8x_p2p_free_host_err(self._err_host)
                self._err_host = 0
                self._err_dev = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "TsukiSm8xP2pAllreduce",
    "warmup_tsuki_sm8x_p2p_allreduce",
]
