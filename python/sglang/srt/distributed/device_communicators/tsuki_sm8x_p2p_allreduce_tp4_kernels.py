# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026-2027 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""CUDA/C++ JIT sources for TP=4 SM80/SM86 topology-aware P2P AllReduce."""

_TP4_FUNCTIONS = (
    "tsuki_sm8x_p2p_tp4_hier_ring",
    "tsuki_sm8x_p2p_tp4_hier_dma",
    "tsuki_sm8x_p2p_tp4_1shot_ring",
    "tsuki_sm8x_p2p_tp4_rhd_ring",
    "tsuki_sm8x_p2p_tp4_rhd_dma_i8",
    "tsuki_sm8x_p2p_tp4_enable_peer",
    "tsuki_sm8x_p2p_tp4_alloc_ipc",
    "tsuki_sm8x_p2p_tp4_open_ipc",
    "tsuki_sm8x_p2p_tp4_close_ipc",
    "tsuki_sm8x_p2p_tp4_free",
    "tsuki_sm8x_p2p_tp4_alloc_host_err",
    "tsuki_sm8x_p2p_tp4_free_host_err",
)

_CPP_SOURCES = r"""
void tsuki_sm8x_p2p_tp4_hier_ring(
    torch::Tensor inp, torch::Tensor out, torch::Tensor d_seq,
    torch::Tensor d_done, int64_t err_dev_ptr,
    int64_t my_base, int64_t nv_peer_base, int64_t pcie_peer_base,
    int64_t half_slot_bytes, int64_t logical_rank, int64_t timeout_ns,
    bool is_bf16);
void tsuki_sm8x_p2p_tp4_hier_dma(
    torch::Tensor inp, torch::Tensor out, int64_t err_dev_ptr,
    int64_t my_dma_base, int64_t nv_peer_dma_base, int64_t pcie_peer_dma_base,
    int64_t nv_peer_dev, int64_t pcie_peer_dev, int64_t dma_half_bytes,
    int64_t logical_rank, int64_t seq_val, int64_t timeout_ns,
    bool use_i8, bool is_bf16);
void tsuki_sm8x_p2p_tp4_1shot_ring(
    torch::Tensor inp, torch::Tensor out, torch::Tensor d_seq,
    torch::Tensor d_done, int64_t err_dev_ptr,
    int64_t my_base, int64_t peer0_base, int64_t peer1_base, int64_t peer2_base,
    int64_t oneshot_off, int64_t flags_off, int64_t oneshot_slot_bytes,
    int64_t logical_rank, int64_t timeout_ns, bool is_bf16);
void tsuki_sm8x_p2p_tp4_rhd_ring(
    torch::Tensor inp, torch::Tensor out, torch::Tensor d_seq,
    torch::Tensor d_done, int64_t err_dev_ptr,
    int64_t my_base, int64_t peer_a_base, int64_t peer_b_base,
    int64_t q_slot_bytes, int64_t flags_off, int64_t logical_rank,
    int64_t timeout_ns, bool is_bf16);
void tsuki_sm8x_p2p_tp4_rhd_dma_i8(
    torch::Tensor inp, torch::Tensor out, int64_t err_dev_ptr,
    int64_t my_dma_base, int64_t peer_a_dma_base, int64_t peer_b_dma_base,
    int64_t peer_a_dev, int64_t peer_b_dev,
    int64_t dma_a_bytes, int64_t dma_b_bytes,
    int64_t logical_rank, int64_t seq_val, int64_t timeout_ns, bool is_bf16);
void tsuki_sm8x_p2p_tp4_enable_peer(int64_t peer);
int64_t tsuki_sm8x_p2p_tp4_alloc_ipc(int64_t bytes, torch::Tensor handle_out_cpu);
int64_t tsuki_sm8x_p2p_tp4_open_ipc(torch::Tensor handle_in_cpu);
void tsuki_sm8x_p2p_tp4_close_ipc(int64_t peer_ptr);
void tsuki_sm8x_p2p_tp4_free(int64_t local_ptr);
std::vector<int64_t> tsuki_sm8x_p2p_tp4_alloc_host_err();
void tsuki_sm8x_p2p_tp4_free_host_err(int64_t host_ptr);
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

constexpr uint32_t kSlotCount = 16u;
constexpr uint32_t kSlotMask = 15u;
constexpr uint32_t kMaxBlocks = 32u;
constexpr uint32_t kFlagStrideU32 = kSlotCount * kMaxBlocks;  // 512 u32 = 2048 B
constexpr int kBlockThreads = 256;
constexpr int kI8Warps = kBlockThreads / 32;
constexpr int kI8MaxU4PerThread = 4;  // 256 * 4 * 8 = 8192 elements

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

__device__ __forceinline__ uint64_t tp4_timer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint4 tp4_ldcv_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 tp4_ldcv_u2(const uint2* ptr) {
  uint2 v;
  asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t tp4_ld_acq_sys_u32(volatile uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void tp4_st_rel_sys_u32(
    volatile uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;"
               :: "l"(ptr), "r"(val)
               : "memory");
}

template <typename Vec2>
__device__ __forceinline__ uint4 tp4_add_u4(uint4 a, uint4 b) {
  const Vec2* ha = reinterpret_cast<const Vec2*>(&a);
  const Vec2* hb = reinterpret_cast<const Vec2*>(&b);
  uint4 r;
  Vec2* hr = reinterpret_cast<Vec2*>(&r);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    hr[j] = Vec2Ops<Vec2>::add2(ha[j], hb[j]);
  }
  return r;
}

__device__ __forceinline__ float tp4_warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float tp4_block_max(float v, float* s_red) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = tp4_warp_max(v);
  if (lane == 0) {
    s_red[wid] = v;
  }
  __syncthreads();
  float acc = (threadIdx.x < kI8Warps) ? s_red[threadIdx.x] : 0.0f;
  if (wid == 0) {
    acc = tp4_warp_max(acc);
    if (lane == 0) {
      s_red[0] = acc;
    }
  }
  __syncthreads();
  const float out = s_red[0];
  __syncthreads();
  return out;
}

__device__ __forceinline__ uint32_t tp4_advance_seq(
    uint32_t* __restrict__ d_seq,
    int* __restrict__ d_done,
    uint32_t* s_seq,
    uint32_t* s_timed_out) {
  if (threadIdx.x == 0) {
    uint32_t next = (*static_cast<volatile uint32_t*>(d_seq)) + 1u;
    if (next == 0u) {
      next = 1u;
    }
    *s_seq = next;
    *s_timed_out = 0u;
  }
  __syncthreads();
  const uint32_t seq = *s_seq;
  __threadfence();
  if (threadIdx.x == 0) {
    if (atomicAdd(d_done, 1) == static_cast<int>(gridDim.x) - 1) {
      *d_done = 0;
      *d_seq = seq;
    }
  }
  return seq;
}

__device__ __forceinline__ bool tp4_barrier_pair(
    volatile uint32_t* my_flag,
    volatile uint32_t* peer_flag,
    uint32_t* __restrict__ d_err,
    uint32_t seq,
    uint64_t timeout_ns,
    uint32_t err_tag,
    uint32_t* s_timed_out) {
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0) {
    tp4_st_rel_sys_u32(peer_flag, seq);
    const uint64_t deadline = tp4_timer_ns() + timeout_ns;
    uint32_t seen = 0u;
    uint32_t spin = 0u;
    while ((seen = tp4_ld_acq_sys_u32(my_flag)) != seq) {
      if ((++spin & 255u) == 0u && tp4_timer_ns() > deadline) {
        *s_timed_out = 1u;
        tp4_st_rel_sys_u32(
            d_err, err_tag | ((seq & 0xffu) << 16) | (blockIdx.x << 8) | (seen & 0xffu));
        break;
      }
    }
  }
  __syncthreads();
  return *s_timed_out == 0u;
}

__host__ __device__ __forceinline__ void tp4_quarter_layout(
    int64_t total, int64_t q_len[4], int64_t q_off[4]) {
  const int64_t base = total / 4;
  const int64_t rem = total % 4;
  q_len[0] = base + (rem >= 1 ? 1 : 0);
  q_len[1] = base + (rem >= 3 ? 1 : 0);
  q_len[2] = base + (rem >= 2 ? 1 : 0);
  q_len[3] = base;
  q_off[0] = 0;
  q_off[1] = q_len[0];
  q_off[2] = q_off[1] + q_len[1];
  q_off[3] = q_off[2] + q_len[2];
}

// ---------------------------------------------------------------------------
// 1. Hierarchical 2x2 NVLink ring kernel (NVL RS -> PCIe 1-hop -> NVL AG)
// Layout from base: [nv_rs (16 slots) | pcie (16 slots) | nv_ag (16 slots) | flags]
// ---------------------------------------------------------------------------
template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_hier_2x2_ring_kernel(
    const uint4* __restrict__ inp,
    uint4* __restrict__ out,
    uint32_t* __restrict__ d_seq,
    int* __restrict__ d_done,
    uint32_t* __restrict__ d_err,
    uint8_t* my_base,
    uint8_t* nv_peer_base,
    uint8_t* pcie_peer_base,
    int64_t half_slot_bytes,
    int64_t n_uint4,
    int logical_rank,
    uint64_t timeout_ns) {
  __shared__ uint32_t s_seq;
  __shared__ uint32_t s_timed_out;
  const uint32_t seq = tp4_advance_seq(d_seq, d_done, &s_seq, &s_timed_out);
  const uint32_t slot = seq & kSlotMask;
  const uint32_t fidx = slot * kMaxBlocks + blockIdx.x;

  const int64_t nv_rs_off = 0;
  const int64_t pcie_off = static_cast<int64_t>(kSlotCount) * half_slot_bytes;
  const int64_t nv_ag_off = 2 * pcie_off;
  const int64_t flags_off = 3 * pcie_off;
  const int64_t slot_off = static_cast<int64_t>(slot) * half_slot_bytes;

  uint4* nv_peer_rs = reinterpret_cast<uint4*>(nv_peer_base + nv_rs_off + slot_off);
  const uint4* my_nv_rs = reinterpret_cast<const uint4*>(my_base + nv_rs_off + slot_off);
  uint4* pcie_peer_buf = reinterpret_cast<uint4*>(pcie_peer_base + pcie_off + slot_off);
  const uint4* my_pcie_buf = reinterpret_cast<const uint4*>(my_base + pcie_off + slot_off);
  uint4* nv_peer_ag = reinterpret_cast<uint4*>(nv_peer_base + nv_ag_off + slot_off);
  const uint4* my_nv_ag = reinterpret_cast<const uint4*>(my_base + nv_ag_off + slot_off);

  volatile uint32_t* my_f = reinterpret_cast<volatile uint32_t*>(my_base + flags_off);
  volatile uint32_t* nv_f = reinterpret_cast<volatile uint32_t*>(nv_peer_base + flags_off);
  volatile uint32_t* pc_f = reinterpret_cast<volatile uint32_t*>(pcie_peer_base + flags_off);

  const int64_t mid = n_uint4 / 2;
  const int my_half = logical_rank & 1;
  const int64_t my_off = my_half ? mid : 0;
  const int64_t my_len = my_half ? (n_uint4 - mid) : mid;
  const int64_t other_off = my_half ? 0 : mid;
  const int64_t other_len = my_half ? mid : (n_uint4 - mid);

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;

  // Stage 1: NVLink Reduce-Scatter push.
  for (int64_t i = tid; i < other_len; i += stride) {
    nv_peer_rs[i] = inp[other_off + i];
  }
  if (!tp4_barrier_pair(
          my_f + fidx, nv_f + fidx, d_err, seq, timeout_ns, 0xa0000000u, &s_timed_out)) {
    return;
  }

  // Stage 2: Local NVL reduce + parallel PCIe 1-hop push (0.5M/GPU).
  for (int64_t i = tid; i < my_len; i += stride) {
    const uint4 s1 = tp4_add_u4<Vec2>(inp[my_off + i], tp4_ldcv_u4(my_nv_rs + i));
    out[my_off + i] = s1;
    pcie_peer_buf[i] = s1;
  }
  if (!tp4_barrier_pair(
          my_f + kFlagStrideU32 + fidx,
          pc_f + kFlagStrideU32 + fidx,
          d_err,
          seq,
          timeout_ns,
          0xa1000000u,
          &s_timed_out)) {
    return;
  }

  // Stage 3: PCIe reduce + NVLink All-Gather push.
  for (int64_t i = tid; i < my_len; i += stride) {
    const uint4 full = tp4_add_u4<Vec2>(out[my_off + i], tp4_ldcv_u4(my_pcie_buf + i));
    out[my_off + i] = full;
    nv_peer_ag[i] = full;
  }
  if (!tp4_barrier_pair(
          my_f + 2 * kFlagStrideU32 + fidx,
          nv_f + 2 * kFlagStrideU32 + fidx,
          d_err,
          seq,
          timeout_ns,
          0xa2000000u,
          &s_timed_out)) {
    return;
  }

  for (int64_t i = tid; i < other_len; i += stride) {
    out[other_off + i] = tp4_ldcv_u4(my_nv_ag + i);
  }
}

// ---------------------------------------------------------------------------
// 2. Pure PCIe TP=4 staggered 1-shot ring kernel (cyclic 1-to-1 push order)
// ---------------------------------------------------------------------------
template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_tp4_1shot_ring_kernel(
    const uint4* __restrict__ inp,
    uint4* __restrict__ out,
    uint32_t* __restrict__ d_seq,
    int* __restrict__ d_done,
    uint32_t* __restrict__ d_err,
    uint8_t* my_base,
    uint8_t* peer0_base,
    uint8_t* peer1_base,
    uint8_t* peer2_base,
    int64_t oneshot_off,
    int64_t flags_off,
    int64_t oneshot_slot_bytes,
    int64_t n_uint4,
    int logical_rank,
    uint64_t timeout_ns) {
  __shared__ uint32_t s_seq;
  __shared__ uint32_t s_timed_out;
  const uint32_t seq = tp4_advance_seq(d_seq, d_done, &s_seq, &s_timed_out);
  const uint32_t slot = seq & kSlotMask;
  const uint32_t fidx = slot * kMaxBlocks + blockIdx.x;

  uint8_t* peers[3] = {peer0_base, peer1_base, peer2_base};
  const int64_t slot_u4 = oneshot_slot_bytes / 16;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;

  // Cyclic destination order avoids 3-to-1 Root Complex incast.
#pragma unroll
  for (int step = 1; step <= 3; ++step) {
    const int dst_r = (logical_rank + step) & 3;
    const int dst_p_idx = (dst_r < logical_rank) ? dst_r : (dst_r - 1);
    const int dst_sub = (logical_rank < dst_r) ? logical_rank : (logical_rank - 1);
    uint4* dst = reinterpret_cast<uint4*>(peers[dst_p_idx] + oneshot_off) +
                 (static_cast<int64_t>(slot) * 3 + dst_sub) * slot_u4;
    for (int64_t i = tid; i < n_uint4; i += stride) {
      dst[i] = inp[i];
    }
  }
  __syncthreads();
  __threadfence_system();

  // Flag arrays 4..6 are reserved for 1-shot sub-slots 0..2.
  if (threadIdx.x == 0) {
#pragma unroll
    for (int step = 1; step <= 3; ++step) {
      const int dst_r = (logical_rank + step) & 3;
      const int dst_p_idx = (dst_r < logical_rank) ? dst_r : (dst_r - 1);
      const int dst_sub = (logical_rank < dst_r) ? logical_rank : (logical_rank - 1);
      volatile uint32_t* pf = reinterpret_cast<volatile uint32_t*>(
                                  peers[dst_p_idx] + flags_off) +
                              (4 + dst_sub) * kFlagStrideU32 + fidx;
      tp4_st_rel_sys_u32(pf, seq);
    }
    volatile uint32_t* mf =
        reinterpret_cast<volatile uint32_t*>(my_base + flags_off) +
        4 * kFlagStrideU32;
    const uint64_t deadline = tp4_timer_ns() + timeout_ns;
    uint32_t spin = 0u;
    while (true) {
      const uint32_t s0 = tp4_ld_acq_sys_u32(mf + fidx);
      const uint32_t s1 = tp4_ld_acq_sys_u32(mf + kFlagStrideU32 + fidx);
      const uint32_t s2 = tp4_ld_acq_sys_u32(mf + 2 * kFlagStrideU32 + fidx);
      if (s0 == seq && s1 == seq && s2 == seq) {
        break;
      }
      if ((++spin & 255u) == 0u && tp4_timer_ns() > deadline) {
        s_timed_out = 1u;
        const uint32_t bad = (s0 != seq) ? s0 : ((s1 != seq) ? s1 : s2);
        tp4_st_rel_sys_u32(
            d_err, 0xb0000000u | ((seq & 0xffu) << 16) | (blockIdx.x << 8) | (bad & 0xffu));
        break;
      }
    }
  }
  __syncthreads();
  if (s_timed_out != 0u) {
    return;
  }

  const uint4* my_os = reinterpret_cast<const uint4*>(my_base + oneshot_off) +
                       static_cast<int64_t>(slot) * 3 * slot_u4;
  for (int64_t i = tid; i < n_uint4; i += stride) {
    uint4 v[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r == logical_rank) {
        v[r] = inp[i];
      } else {
        const int sub = (r < logical_rank) ? r : (r - 1);
        v[r] = tp4_ldcv_u4(my_os + static_cast<int64_t>(sub) * slot_u4 + i);
      }
    }
    const uint4 s01 = tp4_add_u4<Vec2>(v[0], v[1]);
    const uint4 s23 = tp4_add_u4<Vec2>(v[2], v[3]);
    out[i] = tp4_add_u4<Vec2>(s01, s23);
  }
}

// ---------------------------------------------------------------------------
// 3. Pure PCIe TP=4 Recursive Halving-Doubling (RHD) ring kernel (1.5M/GPU)
// Sub-slots in 2-quarter buffers (rs1, ag2) are keyed strictly by (quarter & 1).
// Every stage uses identical per-quarter (tid, stride) indexing (no cross-block races).
// ---------------------------------------------------------------------------
template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_p2p_tp4_rhd_ring_kernel(
    const uint4* __restrict__ inp,
    uint4* __restrict__ out,
    uint32_t* __restrict__ d_seq,
    int* __restrict__ d_done,
    uint32_t* __restrict__ d_err,
    uint8_t* my_base,
    uint8_t* peer_a_base,
    uint8_t* peer_b_base,
    int64_t q_slot_bytes,
    int64_t flags_off,
    int64_t n_uint4,
    int logical_rank,
    uint64_t timeout_ns) {
  __shared__ uint32_t s_seq;
  __shared__ uint32_t s_timed_out;
  const uint32_t seq = tp4_advance_seq(d_seq, d_done, &s_seq, &s_timed_out);
  const uint32_t slot = seq & kSlotMask;
  const uint32_t fidx = slot * kMaxBlocks + blockIdx.x;

  const int64_t q_slot_u4 = q_slot_bytes / 16;
  const int64_t rs1_off = 0;
  const int64_t rs2_off = static_cast<int64_t>(kSlotCount) * 2 * q_slot_bytes;
  const int64_t ag1_off = rs2_off + static_cast<int64_t>(kSlotCount) * q_slot_bytes;
  const int64_t ag2_off = ag1_off + static_cast<int64_t>(kSlotCount) * q_slot_bytes;

  const uint4* my_rs1 = reinterpret_cast<const uint4*>(my_base + rs1_off) +
                        static_cast<int64_t>(slot) * 2 * q_slot_u4;
  uint4* pa_rs1 = reinterpret_cast<uint4*>(peer_a_base + rs1_off) +
                  static_cast<int64_t>(slot) * 2 * q_slot_u4;
  const uint4* my_rs2 = reinterpret_cast<const uint4*>(my_base + rs2_off) +
                        static_cast<int64_t>(slot) * q_slot_u4;
  uint4* pb_rs2 = reinterpret_cast<uint4*>(peer_b_base + rs2_off) +
                  static_cast<int64_t>(slot) * q_slot_u4;
  const uint4* my_ag1 = reinterpret_cast<const uint4*>(my_base + ag1_off) +
                        static_cast<int64_t>(slot) * q_slot_u4;
  uint4* pb_ag1 = reinterpret_cast<uint4*>(peer_b_base + ag1_off) +
                  static_cast<int64_t>(slot) * q_slot_u4;
  const uint4* my_ag2 = reinterpret_cast<const uint4*>(my_base + ag2_off) +
                        static_cast<int64_t>(slot) * 2 * q_slot_u4;
  uint4* pa_ag2 = reinterpret_cast<uint4*>(peer_a_base + ag2_off) +
                  static_cast<int64_t>(slot) * 2 * q_slot_u4;

  volatile uint32_t* my_f = reinterpret_cast<volatile uint32_t*>(my_base + flags_off);
  volatile uint32_t* pa_f = reinterpret_cast<volatile uint32_t*>(peer_a_base + flags_off);
  volatile uint32_t* pb_f = reinterpret_cast<volatile uint32_t*>(peer_b_base + flags_off);

  int64_t q_len[4];
  int64_t q_off[4];
  tp4_quarter_layout(n_uint4, q_len, q_off);

  const int my_q = logical_rank;
  const int pb_q = logical_rank ^ 1;
  const int o0 = logical_rank ^ 2;
  const int o1 = logical_rank ^ 3;

  const int64_t my_sub = static_cast<int64_t>(my_q & 1) * q_slot_u4;
  const int64_t pb_sub = static_cast<int64_t>(pb_q & 1) * q_slot_u4;
  const int64_t o0_sub = static_cast<int64_t>(o0 & 1) * q_slot_u4;
  const int64_t o1_sub = static_cast<int64_t>(o1 & 1) * q_slot_u4;

  const int64_t tid = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;

  // RS1: push o0, o1 to peer_a = r ^ 2.
  for (int64_t i = tid; i < q_len[o0]; i += stride) {
    pa_rs1[o0_sub + i] = inp[q_off[o0] + i];
  }
  for (int64_t i = tid; i < q_len[o1]; i += stride) {
    pa_rs1[o1_sub + i] = inp[q_off[o1] + i];
  }
  if (!tp4_barrier_pair(
          my_f + fidx, pa_f + fidx, d_err, seq, timeout_ns, 0xc0000000u, &s_timed_out)) {
    return;
  }

  // RS2: reduce my_q locally, push reduced pb_q to peer_b = r ^ 1.
  for (int64_t i = tid; i < q_len[my_q]; i += stride) {
    out[q_off[my_q] + i] = tp4_add_u4<Vec2>(inp[q_off[my_q] + i], tp4_ldcv_u4(my_rs1 + my_sub + i));
  }
  for (int64_t i = tid; i < q_len[pb_q]; i += stride) {
    pb_rs2[i] = tp4_add_u4<Vec2>(inp[q_off[pb_q] + i], tp4_ldcv_u4(my_rs1 + pb_sub + i));
  }
  if (!tp4_barrier_pair(
          my_f + kFlagStrideU32 + fidx,
          pb_f + kFlagStrideU32 + fidx,
          d_err,
          seq,
          timeout_ns,
          0xc1000000u,
          &s_timed_out)) {
    return;
  }

  // AG1: finish my_q, push to peer_b (ag1) and overlap half of AG2 push to peer_a (ag2).
  for (int64_t i = tid; i < q_len[my_q]; i += stride) {
    const uint4 final_v = tp4_add_u4<Vec2>(out[q_off[my_q] + i], tp4_ldcv_u4(my_rs2 + i));
    out[q_off[my_q] + i] = final_v;
    pb_ag1[i] = final_v;
    pa_ag2[my_sub + i] = final_v;
  }
  if (!tp4_barrier_pair(
          my_f + 2 * kFlagStrideU32 + fidx,
          pb_f + 2 * kFlagStrideU32 + fidx,
          d_err,
          seq,
          timeout_ns,
          0xc2000000u,
          &s_timed_out)) {
    return;
  }

  // AG2: receive pb_q from peer_b, forward to peer_a (ag2), wait peer_a, copy o0/o1.
  for (int64_t i = tid; i < q_len[pb_q]; i += stride) {
    const uint4 v = tp4_ldcv_u4(my_ag1 + i);
    out[q_off[pb_q] + i] = v;
    pa_ag2[pb_sub + i] = v;
  }
  if (!tp4_barrier_pair(
          my_f + 3 * kFlagStrideU32 + fidx,
          pa_f + 3 * kFlagStrideU32 + fidx,
          d_err,
          seq,
          timeout_ns,
          0xc3000000u,
          &s_timed_out)) {
    return;
  }

  for (int64_t i = tid; i < q_len[o0]; i += stride) {
    out[q_off[o0] + i] = tp4_ldcv_u4(my_ag2 + o0_sub + i);
  }
  for (int64_t i = tid; i < q_len[o1]; i += stride) {
    out[q_off[o1] + i] = tp4_ldcv_u4(my_ag2 + o1_sub + i);
  }
}

// ---------------------------------------------------------------------------
// 4. DMA barrier + elementwise / per-row symmetric INT8 helpers (no aliasing)
// ---------------------------------------------------------------------------
__global__ void tsuki_tp4_dma_flag_kernel(
    volatile uint32_t* my_flag,
    volatile uint32_t* peer_flag,
    uint32_t* __restrict__ d_err,
    uint32_t seq,
    uint64_t timeout_ns,
    uint32_t err_tag) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    tp4_st_rel_sys_u32(peer_flag, seq);
    const uint64_t deadline = tp4_timer_ns() + timeout_ns;
    uint32_t seen = 0u;
    uint32_t spin = 0u;
    while ((seen = tp4_ld_acq_sys_u32(my_flag)) != seq) {
      if ((++spin & 255u) == 0u && tp4_timer_ns() > deadline) {
        tp4_st_rel_sys_u32(d_err, err_tag | ((seq & 0xffffu) << 8) | (seen & 0xffu));
        break;
      }
    }
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_tp4_add_u4_kernel(
    const uint4* __restrict__ a_ptr,
    const uint4* __restrict__ b_ptr,
    uint4* __restrict__ out_ptr,
    int64_t n_uint4) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
  for (int64_t i = tid; i < n_uint4; i += stride) {
    out_ptr[i] = tp4_add_u4<Vec2>(a_ptr[i], tp4_ldcv_u4(b_ptr + i));
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_tp4_add_inplace_u4_kernel(
    uint4* __restrict__ inout_ptr,
    const uint4* __restrict__ peer_ptr,
    int64_t n_uint4) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
  for (int64_t i = tid; i < n_uint4; i += stride) {
    inout_ptr[i] = tp4_add_u4<Vec2>(inout_ptr[i], tp4_ldcv_u4(peer_ptr + i));
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_tp4_dma_quant_i8_kernel(
    const uint4* __restrict__ inp,
    uint8_t* __restrict__ out_b,
    int rows,
    int n_u4) {
  __shared__ float s_red[kI8Warps];
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t row_bytes = static_cast<int64_t>(n_u4) * 8 + 16;
  const uint4* ri = inp + static_cast<int64_t>(row) * n_u4;
  uint8_t* rb = out_b + static_cast<int64_t>(row) * row_bytes;
  uint2* rq = reinterpret_cast<uint2*>(rb);
  float* rsc = reinterpret_cast<float*>(rb + static_cast<int64_t>(n_u4) * 8);
  uint4 rx[kI8MaxU4PerThread];
  float amax = 0.0f;
#pragma unroll
  for (int it = 0; it < kI8MaxU4PerThread; ++it) {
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
  const float rmax = tp4_block_max(amax, s_red);
  const float sc = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
  const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
  if (threadIdx.x == 0) {
    *rsc = sc;
  }
#pragma unroll
  for (int it = 0; it < kI8MaxU4PerThread; ++it) {
    const int idx = threadIdx.x + it * kBlockThreads;
    if (idx < n_u4) {
      const Vec2* hx = reinterpret_cast<const Vec2*>(&rx[it]);
      uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 f = Vec2Ops<Vec2>::to_f2(hx[j]);
        p0 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f.x * inv))) & 0xFF)
               << (j * 16));
        p0 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f.y * inv))) & 0xFF)
               << (j * 16 + 8));
      }
#pragma unroll
      for (int j = 2; j < 4; ++j) {
        const float2 f = Vec2Ops<Vec2>::to_f2(hx[j]);
        p1 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f.x * inv))) & 0xFF)
               << ((j - 2) * 16));
        p1 |= (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f.y * inv))) & 0xFF)
               << ((j - 2) * 16 + 8));
      }
      rq[idx] = make_uint2(p0, p1);
    }
  }
}

template <typename Vec2>
__device__ __forceinline__ uint4 tp4_deq_add_vec(uint4 ax, uint2 qb, float psc) {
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
  return res;
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_tp4_dma_deq_add_i8_kernel(
    const uint4* __restrict__ inp,
    const uint8_t* __restrict__ peer_b,
    uint4* __restrict__ out,
    int rows,
    int n_u4) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t row_bytes = static_cast<int64_t>(n_u4) * 8 + 16;
  const uint4* ri = inp + static_cast<int64_t>(row) * n_u4;
  uint4* ro = out + static_cast<int64_t>(row) * n_u4;
  const uint8_t* rb = peer_b + static_cast<int64_t>(row) * row_bytes;
  const uint2* rq = reinterpret_cast<const uint2*>(rb);
  float psc;
  asm volatile("ld.global.cv.f32 %0, [%1];"
               : "=f"(psc)
               : "l"(rb + static_cast<int64_t>(n_u4) * 8)
               : "memory");
  for (int idx = threadIdx.x; idx < n_u4; idx += kBlockThreads) {
    ro[idx] = tp4_deq_add_vec<Vec2>(ri[idx], tp4_ldcv_u2(rq + idx), psc);
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_tp4_dma_deq_add_inplace_i8_kernel(
    uint4* __restrict__ inout,
    const uint8_t* __restrict__ peer_b,
    int rows,
    int n_u4) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t row_bytes = static_cast<int64_t>(n_u4) * 8 + 16;
  uint4* ro = inout + static_cast<int64_t>(row) * n_u4;
  const uint8_t* rb = peer_b + static_cast<int64_t>(row) * row_bytes;
  const uint2* rq = reinterpret_cast<const uint2*>(rb);
  float psc;
  asm volatile("ld.global.cv.f32 %0, [%1];"
               : "=f"(psc)
               : "l"(rb + static_cast<int64_t>(n_u4) * 8)
               : "memory");
  for (int idx = threadIdx.x; idx < n_u4; idx += kBlockThreads) {
    ro[idx] = tp4_deq_add_vec<Vec2>(ro[idx], tp4_ldcv_u2(rq + idx), psc);
  }
}

template <typename Vec2>
__global__ __launch_bounds__(kBlockThreads)
void tsuki_tp4_dma_deq_copy_i8_kernel(
    const uint8_t* __restrict__ peer_b,
    uint4* __restrict__ out,
    int rows,
    int n_u4) {
  const int row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t row_bytes = static_cast<int64_t>(n_u4) * 8 + 16;
  uint4* ro = out + static_cast<int64_t>(row) * n_u4;
  const uint8_t* rb = peer_b + static_cast<int64_t>(row) * row_bytes;
  const uint2* rq = reinterpret_cast<const uint2*>(rb);
  float psc;
  asm volatile("ld.global.cv.f32 %0, [%1];"
               : "=f"(psc)
               : "l"(rb + static_cast<int64_t>(n_u4) * 8)
               : "memory");
  for (int idx = threadIdx.x; idx < n_u4; idx += kBlockThreads) {
    const uint2 qb = tp4_ldcv_u2(rq + idx);
    uint4 res;
    Vec2* hr = reinterpret_cast<Vec2*>(&res);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t w = (j < 2) ? qb.x : qb.y;
      const int sh = (j & 1) * 16;
      const int b0 = static_cast<int8_t>((w >> sh) & 0xFFu);
      const int b1 = static_cast<int8_t>((w >> (sh + 8)) & 0xFFu);
      hr[j] = Vec2Ops<Vec2>::from_f2(
          static_cast<float>(b0) * psc, static_cast<float>(b1) * psc);
    }
    ro[idx] = res;
  }
}

void launch_add_u4(
    const uint4* a, const uint4* b, uint4* out, int64_t n_u4, bool is_bf16,
    cudaStream_t stream) {
  if (n_u4 <= 0) {
    return;
  }
  const int64_t est = (n_u4 + kBlockThreads - 1) / kBlockThreads;
  const int blocks = static_cast<int>(est < 80 ? est : 80);
  if (is_bf16) {
    tsuki_tp4_add_u4_kernel<__nv_bfloat162><<<blocks, kBlockThreads, 0, stream>>>(
        a, b, out, n_u4);
  } else {
    tsuki_tp4_add_u4_kernel<__half2><<<blocks, kBlockThreads, 0, stream>>>(
        a, b, out, n_u4);
  }
}

void launch_add_inplace_u4(
    uint4* inout, const uint4* peer, int64_t n_u4, bool is_bf16,
    cudaStream_t stream) {
  if (n_u4 <= 0) {
    return;
  }
  const int64_t est = (n_u4 + kBlockThreads - 1) / kBlockThreads;
  const int blocks = static_cast<int>(est < 80 ? est : 80);
  if (is_bf16) {
    tsuki_tp4_add_inplace_u4_kernel<__nv_bfloat162>
        <<<blocks, kBlockThreads, 0, stream>>>(inout, peer, n_u4);
  } else {
    tsuki_tp4_add_inplace_u4_kernel<__half2>
        <<<blocks, kBlockThreads, 0, stream>>>(inout, peer, n_u4);
  }
}

void launch_quant_i8(
    const uint4* inp, uint8_t* out_b, int rows, int n_u4, bool is_bf16,
    cudaStream_t stream) {
  if (rows <= 0) {
    return;
  }
  if (is_bf16) {
    tsuki_tp4_dma_quant_i8_kernel<__nv_bfloat162>
        <<<rows, kBlockThreads, 0, stream>>>(inp, out_b, rows, n_u4);
  } else {
    tsuki_tp4_dma_quant_i8_kernel<__half2>
        <<<rows, kBlockThreads, 0, stream>>>(inp, out_b, rows, n_u4);
  }
}

void launch_deq_add_i8(
    const uint4* inp, const uint8_t* peer_b, uint4* out, int rows, int n_u4,
    bool is_bf16, cudaStream_t stream) {
  if (rows <= 0) {
    return;
  }
  if (is_bf16) {
    tsuki_tp4_dma_deq_add_i8_kernel<__nv_bfloat162>
        <<<rows, kBlockThreads, 0, stream>>>(inp, peer_b, out, rows, n_u4);
  } else {
    tsuki_tp4_dma_deq_add_i8_kernel<__half2>
        <<<rows, kBlockThreads, 0, stream>>>(inp, peer_b, out, rows, n_u4);
  }
}

void launch_deq_add_inplace_i8(
    uint4* inout, const uint8_t* peer_b, int rows, int n_u4,
    bool is_bf16, cudaStream_t stream) {
  if (rows <= 0) {
    return;
  }
  if (is_bf16) {
    tsuki_tp4_dma_deq_add_inplace_i8_kernel<__nv_bfloat162>
        <<<rows, kBlockThreads, 0, stream>>>(inout, peer_b, rows, n_u4);
  } else {
    tsuki_tp4_dma_deq_add_inplace_i8_kernel<__half2>
        <<<rows, kBlockThreads, 0, stream>>>(inout, peer_b, rows, n_u4);
  }
}

void launch_deq_copy_i8(
    const uint8_t* peer_b, uint4* out, int rows, int n_u4,
    bool is_bf16, cudaStream_t stream) {
  if (rows <= 0) {
    return;
  }
  if (is_bf16) {
    tsuki_tp4_dma_deq_copy_i8_kernel<__nv_bfloat162>
        <<<rows, kBlockThreads, 0, stream>>>(peer_b, out, rows, n_u4);
  } else {
    tsuki_tp4_dma_deq_copy_i8_kernel<__half2>
        <<<rows, kBlockThreads, 0, stream>>>(peer_b, out, rows, n_u4);
  }
}

}  // namespace

void tsuki_sm8x_p2p_tp4_enable_peer(int64_t peer) {
  const cudaError_t e = cudaDeviceEnablePeerAccess(static_cast<int>(peer), 0);
  if (e == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
  } else {
    TORCH_CHECK(e == cudaSuccess, "cudaDeviceEnablePeerAccess failed: ",
                cudaGetErrorString(e));
  }
}

int64_t tsuki_sm8x_p2p_tp4_alloc_ipc(int64_t bytes, torch::Tensor handle_out_cpu) {
  TORCH_CHECK(!handle_out_cpu.is_cuda() && handle_out_cpu.dtype() == at::kByte &&
                  handle_out_cpu.is_contiguous() &&
                  handle_out_cpu.numel() >= static_cast<int64_t>(sizeof(cudaIpcMemHandle_t)),
              "handle_out_cpu must be a contiguous CPU uint8 tensor >= sizeof(cudaIpcMemHandle_t)");
  void* ptr = nullptr;
  TORCH_CHECK(cudaMalloc(&ptr, static_cast<size_t>(bytes)) == cudaSuccess,
              "cudaMalloc failed for SM8x TP4 P2P buffer");
  TORCH_CHECK(cudaMemset(ptr, 0, static_cast<size_t>(bytes)) == cudaSuccess,
              "cudaMemset failed for SM8x TP4 P2P buffer");
  cudaIpcMemHandle_t h;
  TORCH_CHECK(cudaIpcGetMemHandle(&h, ptr) == cudaSuccess,
              "cudaIpcGetMemHandle failed");
  std::memcpy(handle_out_cpu.data_ptr<uint8_t>(), &h, sizeof(h));
  return reinterpret_cast<int64_t>(ptr);
}

int64_t tsuki_sm8x_p2p_tp4_open_ipc(torch::Tensor handle_in_cpu) {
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

void tsuki_sm8x_p2p_tp4_close_ipc(int64_t peer_ptr) {
  if (peer_ptr != 0) {
    cudaIpcCloseMemHandle(reinterpret_cast<void*>(peer_ptr));
  }
}

void tsuki_sm8x_p2p_tp4_free(int64_t local_ptr) {
  if (local_ptr != 0) {
    cudaFree(reinterpret_cast<void*>(local_ptr));
  }
}

std::vector<int64_t> tsuki_sm8x_p2p_tp4_alloc_host_err() {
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

void tsuki_sm8x_p2p_tp4_free_host_err(int64_t host_ptr) {
  if (host_ptr != 0) {
    cudaFreeHost(reinterpret_cast<void*>(host_ptr));
  }
}

void tsuki_sm8x_p2p_tp4_hier_ring(
    torch::Tensor inp,
    torch::Tensor out,
    torch::Tensor d_seq,
    torch::Tensor d_done,
    int64_t err_dev_ptr,
    int64_t my_base,
    int64_t nv_peer_base,
    int64_t pcie_peer_base,
    int64_t half_slot_bytes,
    int64_t logical_rank,
    int64_t timeout_ns,
    bool is_bf16) {
  const c10::cuda::CUDAGuard guard(inp.device());
  const int64_t n_uint4 = inp.numel() / 8;
  if (n_uint4 <= 0) {
    return;
  }
  const int64_t nbytes = n_uint4 * 16;
  const int64_t mid = n_uint4 / 2;
  const int64_t max_half_bytes = (n_uint4 - mid) * 16;
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel(),
              "tp4_hier_ring requires contiguous matching inp/out");
  TORCH_CHECK(inp.data_ptr() != out.data_ptr(),
              "tp4_hier_ring requires out-of-place output");
  TORCH_CHECK(half_slot_bytes > 0 && max_half_bytes <= half_slot_bytes &&
                  (inp.numel() & 7) == 0,
              "tp4_hier_ring payload exceeds half_slot_bytes or is unaligned");
  TORCH_CHECK(err_dev_ptr != 0 && my_base != 0 && nv_peer_base != 0 &&
                  pcie_peer_base != 0 && timeout_ns > 0 &&
                  logical_rank >= 0 && logical_rank < 4,
              "tp4_hier_ring received invalid pointer/rank/timeout");
  const int num_blocks = (nbytes <= 32768) ? 4 : ((nbytes <= 262144) ? 8 : 16);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (is_bf16) {
    tsuki_p2p_hier_2x2_ring_kernel<__nv_bfloat162>
        <<<num_blocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(inp.data_ptr()),
            reinterpret_cast<uint4*>(out.data_ptr()),
            reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
            d_done.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(err_dev_ptr),
            reinterpret_cast<uint8_t*>(my_base),
            reinterpret_cast<uint8_t*>(nv_peer_base),
            reinterpret_cast<uint8_t*>(pcie_peer_base),
            half_slot_bytes,
            n_uint4,
            static_cast<int>(logical_rank),
            static_cast<uint64_t>(timeout_ns));
  } else {
    tsuki_p2p_hier_2x2_ring_kernel<__half2>
        <<<num_blocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(inp.data_ptr()),
            reinterpret_cast<uint4*>(out.data_ptr()),
            reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
            d_done.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(err_dev_ptr),
            reinterpret_cast<uint8_t*>(my_base),
            reinterpret_cast<uint8_t*>(nv_peer_base),
            reinterpret_cast<uint8_t*>(pcie_peer_base),
            half_slot_bytes,
            n_uint4,
            static_cast<int>(logical_rank),
            static_cast<uint64_t>(timeout_ns));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tsuki_sm8x_p2p_tp4_hier_dma(
    torch::Tensor inp,
    torch::Tensor out,
    int64_t err_dev_ptr,
    int64_t my_dma_base,
    int64_t nv_peer_dma_base,
    int64_t pcie_peer_dma_base,
    int64_t nv_peer_dev,
    int64_t pcie_peer_dev,
    int64_t dma_half_bytes,
    int64_t logical_rank,
    int64_t seq_val,
    int64_t timeout_ns,
    bool use_i8,
    bool is_bf16) {
  const c10::cuda::CUDAGuard guard(inp.device());
  const int64_t n_uint4 = inp.numel() / 8;
  if (n_uint4 <= 0) {
    return;
  }
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel(),
              "tp4_hier_dma requires contiguous matching inp/out");
  TORCH_CHECK(inp.data_ptr() != out.data_ptr(),
              "tp4_hier_dma requires out-of-place output");
  TORCH_CHECK(dma_half_bytes > 0 && err_dev_ptr != 0 && my_dma_base != 0 &&
                  nv_peer_dma_base != 0 && pcie_peer_dma_base != 0 &&
                  timeout_ns > 0 && logical_rank >= 0 && logical_rank < 4,
              "tp4_hier_dma invalid pointer/bounds/rank/timeout");

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const uint32_t seq = static_cast<uint32_t>(seq_val);
  const uint64_t tns = static_cast<uint64_t>(timeout_ns);
  const int my_dev = inp.get_device();
  const int nv_dev = static_cast<int>(nv_peer_dev);
  const int pc_dev = static_cast<int>(pcie_peer_dev);
  const int my_half = static_cast<int>(logical_rank) & 1;

  uint32_t* err_ptr = reinterpret_cast<uint32_t*>(err_dev_ptr);
  uint8_t* my_nv = reinterpret_cast<uint8_t*>(my_dma_base);
  uint8_t* nv_peer_nv = reinterpret_cast<uint8_t*>(nv_peer_dma_base);
  uint8_t* my_pc = reinterpret_cast<uint8_t*>(my_dma_base) + dma_half_bytes;
  uint8_t* pc_peer_pc = reinterpret_cast<uint8_t*>(pcie_peer_dma_base) + dma_half_bytes;

  volatile uint32_t* my_nv_f =
      reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(my_dma_base) + 2 * dma_half_bytes);
  volatile uint32_t* nv_peer_f =
      reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(nv_peer_dma_base) + 2 * dma_half_bytes);
  volatile uint32_t* my_pc_f = my_nv_f + 64;
  volatile uint32_t* pc_peer_f =
      reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(pcie_peer_dma_base) + 2 * dma_half_bytes) + 64;

  const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp.data_ptr());
  uint4* out_u4 = reinterpret_cast<uint4*>(out.data_ptr());

  if (use_i8) {
    TORCH_CHECK(inp.dim() == 2 && (inp.size(1) & 7) == 0 && inp.size(1) >= 16 &&
                    inp.size(1) <= 8192 && inp.size(0) >= 2,
                "tp4_hier_dma i8 requires 2D tensor with hidden in [16..8192] % 8 == 0");
    const int64_t rows = inp.size(0);
    const int64_t n_u4 = inp.size(1) / 8;
    const int64_t rows_0 = rows / 2;
    const int64_t rows_1 = rows - rows_0;
    const int64_t my_r0 = my_half ? rows_0 : 0;
    const int64_t my_rows = my_half ? rows_1 : rows_0;
    const int64_t other_r0 = my_half ? 0 : rows_0;
    const int64_t other_rows = my_half ? rows_0 : rows_1;
    const int64_t row_f16_bytes = n_u4 * 16;
    const int64_t row_i8_bytes = n_u4 * 8 + 16;
    const int64_t max_rows = rows_0 > rows_1 ? rows_0 : rows_1;
    const int64_t min_rows = rows_0 < rows_1 ? rows_0 : rows_1;
    TORCH_CHECK(max_rows * row_i8_bytes <= min_rows * row_f16_bytes &&
                    max_rows * row_f16_bytes <= dma_half_bytes &&
                    max_rows * row_i8_bytes <= dma_half_bytes,
                "tp4_hier_dma i8 payload exceeds scratch or dma_half_bytes");

    const size_t my_f16_bytes = static_cast<size_t>(my_rows * row_f16_bytes);
    const size_t other_f16_bytes = static_cast<size_t>(other_rows * row_f16_bytes);
    const size_t my_i8_bytes = static_cast<size_t>(my_rows * row_i8_bytes);
    uint8_t* scratch_b = reinterpret_cast<uint8_t*>(out_u4 + other_r0 * n_u4);

    tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
        my_nv_f, nv_peer_f, err_ptr, seq, tns, 0xd0000000u);
    TORCH_CHECK(
        cudaMemcpyPeerAsync(
            nv_peer_nv, nv_dev, inp_u4 + other_r0 * n_u4, my_dev,
            other_f16_bytes, stream) == cudaSuccess,
        "hier_dma i8 NVL RS memcpy failed");
    tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
        my_nv_f + 16, nv_peer_f + 16, err_ptr, seq, tns, 0xd1000000u);
    launch_add_u4(
        inp_u4 + my_r0 * n_u4,
        reinterpret_cast<const uint4*>(my_nv),
        out_u4 + my_r0 * n_u4,
        my_rows * n_u4,
        is_bf16,
        stream);
    launch_quant_i8(
        out_u4 + my_r0 * n_u4,
        scratch_b,
        static_cast<int>(my_rows),
        static_cast<int>(n_u4),
        is_bf16,
        stream);
    tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
        my_pc_f, pc_peer_f, err_ptr, seq, tns, 0xd2000000u);
    TORCH_CHECK(
        cudaMemcpyPeerAsync(
            pc_peer_pc, pc_dev, scratch_b, my_dev, my_i8_bytes, stream) == cudaSuccess,
        "hier_dma i8 PCIe memcpy failed");
    tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
        my_pc_f + 16, pc_peer_f + 16, err_ptr, seq, tns, 0xd3000000u);
    launch_deq_add_inplace_i8(
        out_u4 + my_r0 * n_u4,
        my_pc,
        static_cast<int>(my_rows),
        static_cast<int>(n_u4),
        is_bf16,
        stream);
    tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
        my_nv_f + 32, nv_peer_f + 32, err_ptr, seq, tns, 0xd4000000u);
    TORCH_CHECK(
        cudaMemcpyPeerAsync(
            nv_peer_nv, nv_dev, out_u4 + my_r0 * n_u4, my_dev,
            my_f16_bytes, stream) == cudaSuccess,
        "hier_dma i8 NVL AG memcpy failed");
    tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
        my_nv_f + 48, nv_peer_f + 48, err_ptr, seq, tns, 0xd5000000u);
    TORCH_CHECK(
        cudaMemcpyAsync(
            out_u4 + other_r0 * n_u4, my_nv, other_f16_bytes,
            cudaMemcpyDeviceToDevice, stream) == cudaSuccess,
        "hier_dma i8 NVL AG local copy failed");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int64_t mid = n_uint4 / 2;
  const int64_t my_off = my_half ? mid : 0;
  const int64_t my_len = my_half ? (n_uint4 - mid) : mid;
  const int64_t other_off = my_half ? 0 : mid;
  const int64_t other_len = my_half ? mid : (n_uint4 - mid);
  const int64_t max_len = my_len > other_len ? my_len : other_len;
  TORCH_CHECK(max_len * 16 <= dma_half_bytes,
              "tp4_hier_dma payload exceeds dma_half_bytes");

  const size_t my_bytes = static_cast<size_t>(my_len * 16);
  const size_t other_bytes = static_cast<size_t>(other_len * 16);

  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_nv_f, nv_peer_f, err_ptr, seq, tns, 0xd0000000u);
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          nv_peer_nv, nv_dev, inp_u4 + other_off, my_dev, other_bytes, stream) == cudaSuccess,
      "hier_dma NVL RS memcpy failed");
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_nv_f + 16, nv_peer_f + 16, err_ptr, seq, tns, 0xd1000000u);
  launch_add_u4(
      inp_u4 + my_off,
      reinterpret_cast<const uint4*>(my_nv),
      out_u4 + my_off,
      my_len,
      is_bf16,
      stream);
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_pc_f, pc_peer_f, err_ptr, seq, tns, 0xd2000000u);
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          pc_peer_pc, pc_dev, out_u4 + my_off, my_dev, my_bytes, stream) == cudaSuccess,
      "hier_dma PCIe memcpy failed");
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_pc_f + 16, pc_peer_f + 16, err_ptr, seq, tns, 0xd3000000u);
  launch_add_inplace_u4(
      out_u4 + my_off,
      reinterpret_cast<const uint4*>(my_pc),
      my_len,
      is_bf16,
      stream);
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_nv_f + 32, nv_peer_f + 32, err_ptr, seq, tns, 0xd4000000u);
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          nv_peer_nv, nv_dev, out_u4 + my_off, my_dev, my_bytes, stream) == cudaSuccess,
      "hier_dma NVL AG memcpy failed");
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_nv_f + 48, nv_peer_f + 48, err_ptr, seq, tns, 0xd5000000u);
  TORCH_CHECK(
      cudaMemcpyAsync(
          out_u4 + other_off, my_nv, other_bytes,
          cudaMemcpyDeviceToDevice, stream) == cudaSuccess,
      "hier_dma NVL AG local copy failed");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tsuki_sm8x_p2p_tp4_1shot_ring(
    torch::Tensor inp,
    torch::Tensor out,
    torch::Tensor d_seq,
    torch::Tensor d_done,
    int64_t err_dev_ptr,
    int64_t my_base,
    int64_t peer0_base,
    int64_t peer1_base,
    int64_t peer2_base,
    int64_t oneshot_off,
    int64_t flags_off,
    int64_t oneshot_slot_bytes,
    int64_t logical_rank,
    int64_t timeout_ns,
    bool is_bf16) {
  const c10::cuda::CUDAGuard guard(inp.device());
  const int64_t n_uint4 = inp.numel() / 8;
  if (n_uint4 <= 0) {
    return;
  }
  const int64_t nbytes = n_uint4 * 16;
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel(),
              "tp4_1shot_ring requires contiguous matching inp/out");
  TORCH_CHECK(inp.data_ptr() != out.data_ptr(),
              "tp4_1shot_ring requires out-of-place output");
  TORCH_CHECK(nbytes <= oneshot_slot_bytes && (inp.numel() & 7) == 0,
              "tp4_1shot_ring payload exceeds oneshot_slot_bytes or is unaligned");
  TORCH_CHECK(err_dev_ptr != 0 && my_base != 0 && peer0_base != 0 &&
                  peer1_base != 0 && peer2_base != 0 && timeout_ns > 0 &&
                  logical_rank >= 0 && logical_rank < 4,
              "tp4_1shot_ring received invalid pointer/rank/timeout");
  const int num_blocks = (nbytes <= 32768) ? 4 : 8;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (is_bf16) {
    tsuki_p2p_tp4_1shot_ring_kernel<__nv_bfloat162>
        <<<num_blocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(inp.data_ptr()),
            reinterpret_cast<uint4*>(out.data_ptr()),
            reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
            d_done.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(err_dev_ptr),
            reinterpret_cast<uint8_t*>(my_base),
            reinterpret_cast<uint8_t*>(peer0_base),
            reinterpret_cast<uint8_t*>(peer1_base),
            reinterpret_cast<uint8_t*>(peer2_base),
            oneshot_off,
            flags_off,
            oneshot_slot_bytes,
            n_uint4,
            static_cast<int>(logical_rank),
            static_cast<uint64_t>(timeout_ns));
  } else {
    tsuki_p2p_tp4_1shot_ring_kernel<__half2>
        <<<num_blocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(inp.data_ptr()),
            reinterpret_cast<uint4*>(out.data_ptr()),
            reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
            d_done.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(err_dev_ptr),
            reinterpret_cast<uint8_t*>(my_base),
            reinterpret_cast<uint8_t*>(peer0_base),
            reinterpret_cast<uint8_t*>(peer1_base),
            reinterpret_cast<uint8_t*>(peer2_base),
            oneshot_off,
            flags_off,
            oneshot_slot_bytes,
            n_uint4,
            static_cast<int>(logical_rank),
            static_cast<uint64_t>(timeout_ns));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tsuki_sm8x_p2p_tp4_rhd_ring(
    torch::Tensor inp,
    torch::Tensor out,
    torch::Tensor d_seq,
    torch::Tensor d_done,
    int64_t err_dev_ptr,
    int64_t my_base,
    int64_t peer_a_base,
    int64_t peer_b_base,
    int64_t q_slot_bytes,
    int64_t flags_off,
    int64_t logical_rank,
    int64_t timeout_ns,
    bool is_bf16) {
  const c10::cuda::CUDAGuard guard(inp.device());
  const int64_t n_uint4 = inp.numel() / 8;
  if (n_uint4 <= 0) {
    return;
  }
  const int64_t nbytes = n_uint4 * 16;
  int64_t q_len[4];
  int64_t q_off[4];
  tp4_quarter_layout(n_uint4, q_len, q_off);
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel(),
              "tp4_rhd_ring requires contiguous matching inp/out");
  TORCH_CHECK(inp.data_ptr() != out.data_ptr(),
              "tp4_rhd_ring requires out-of-place output");
  TORCH_CHECK(q_slot_bytes > 0 && q_len[0] * 16 <= q_slot_bytes &&
                  (inp.numel() & 7) == 0,
              "tp4_rhd_ring payload exceeds q_slot_bytes or is unaligned");
  TORCH_CHECK(err_dev_ptr != 0 && my_base != 0 && peer_a_base != 0 &&
                  peer_b_base != 0 && timeout_ns > 0 &&
                  logical_rank >= 0 && logical_rank < 4,
              "tp4_rhd_ring received invalid pointer/rank/timeout");
  const int num_blocks = (nbytes <= 32768) ? 4 : ((nbytes <= 262144) ? 8 : 16);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (is_bf16) {
    tsuki_p2p_tp4_rhd_ring_kernel<__nv_bfloat162>
        <<<num_blocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(inp.data_ptr()),
            reinterpret_cast<uint4*>(out.data_ptr()),
            reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
            d_done.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(err_dev_ptr),
            reinterpret_cast<uint8_t*>(my_base),
            reinterpret_cast<uint8_t*>(peer_a_base),
            reinterpret_cast<uint8_t*>(peer_b_base),
            q_slot_bytes,
            flags_off,
            n_uint4,
            static_cast<int>(logical_rank),
            static_cast<uint64_t>(timeout_ns));
  } else {
    tsuki_p2p_tp4_rhd_ring_kernel<__half2>
        <<<num_blocks, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(inp.data_ptr()),
            reinterpret_cast<uint4*>(out.data_ptr()),
            reinterpret_cast<uint32_t*>(d_seq.data_ptr<int>()),
            d_done.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(err_dev_ptr),
            reinterpret_cast<uint8_t*>(my_base),
            reinterpret_cast<uint8_t*>(peer_a_base),
            reinterpret_cast<uint8_t*>(peer_b_base),
            q_slot_bytes,
            flags_off,
            n_uint4,
            static_cast<int>(logical_rank),
            static_cast<uint64_t>(timeout_ns));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void tsuki_sm8x_p2p_tp4_rhd_dma_i8(
    torch::Tensor inp,
    torch::Tensor out,
    int64_t err_dev_ptr,
    int64_t my_dma_base,
    int64_t peer_a_dma_base,
    int64_t peer_b_dma_base,
    int64_t peer_a_dev,
    int64_t peer_b_dev,
    int64_t dma_a_bytes,
    int64_t dma_b_bytes,
    int64_t logical_rank,
    int64_t seq_val,
    int64_t timeout_ns,
    bool is_bf16) {
  const c10::cuda::CUDAGuard guard(inp.device());
  TORCH_CHECK(inp.dim() == 2 && inp.is_contiguous() && out.is_contiguous() &&
                  inp.numel() == out.numel() && inp.data_ptr() != out.data_ptr(),
              "tp4_rhd_dma_i8 requires contiguous 2D out-of-place inp/out");
  const int64_t rows = inp.size(0);
  const int64_t hidden = inp.size(1);
  TORCH_CHECK(rows >= 4 && hidden >= 16 && (hidden & 7) == 0 && hidden <= 8192,
              "tp4_rhd_dma_i8 invalid shape");
  TORCH_CHECK(err_dev_ptr != 0 && my_dma_base != 0 && peer_a_dma_base != 0 &&
                  peer_b_dma_base != 0 && dma_a_bytes > 0 && dma_b_bytes > 0 &&
                  timeout_ns > 0 && logical_rank >= 0 && logical_rank < 4,
              "tp4_rhd_dma_i8 invalid pointer/bounds/rank/timeout");

  const int64_t n_u4 = hidden / 8;
  const int64_t row_f16_bytes = n_u4 * 16;
  const int64_t row_i8_bytes = n_u4 * 8 + 16;
  int64_t r_len[4];
  int64_t r_off[4];
  tp4_quarter_layout(rows, r_len, r_off);
  const int64_t q_i8_max = r_len[0] * row_i8_bytes;
  const int64_t half_0 = r_len[0] + r_len[1];
  const int64_t half_1 = r_len[2] + r_len[3];
  const int64_t max_half = half_0 > half_1 ? half_0 : half_1;
  const int64_t min_half = half_0 < half_1 ? half_0 : half_1;
  TORCH_CHECK(row_i8_bytes <= row_f16_bytes &&
                  max_half * row_i8_bytes <= min_half * row_f16_bytes &&
                  2 * q_i8_max <= dma_a_bytes && q_i8_max <= dma_b_bytes,
              "tp4_rhd_dma_i8 payload exceeds scratch or DMA buffer");

  const int r = static_cast<int>(logical_rank);
  const int my_q = r;
  const int pb_q = r ^ 1;
  const int o0 = r ^ 2;
  const int o1 = r ^ 3;
  const int64_t o_min_off = r_off[o0] < r_off[o1] ? r_off[o0] : r_off[o1];

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const uint32_t seq = static_cast<uint32_t>(seq_val);
  const uint64_t tns = static_cast<uint64_t>(timeout_ns);
  const int my_dev = inp.get_device();
  const int pa_dev = static_cast<int>(peer_a_dev);
  const int pb_dev = static_cast<int>(peer_b_dev);

  uint32_t* err_ptr = reinterpret_cast<uint32_t*>(err_dev_ptr);
  uint8_t* my_dma_a = reinterpret_cast<uint8_t*>(my_dma_base);
  uint8_t* pa_dma_a = reinterpret_cast<uint8_t*>(peer_a_dma_base);
  uint8_t* my_dma_b = reinterpret_cast<uint8_t*>(my_dma_base) + dma_a_bytes;
  uint8_t* pb_dma_b = reinterpret_cast<uint8_t*>(peer_b_dma_base) + dma_a_bytes;

  const int64_t f_off = dma_a_bytes + dma_b_bytes;
  volatile uint32_t* my_fa = reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(my_dma_base) + f_off);
  volatile uint32_t* pa_fa = reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(peer_a_dma_base) + f_off);
  volatile uint32_t* my_fb = my_fa + 64;
  volatile uint32_t* pb_fb =
      reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(peer_b_dma_base) + f_off) + 64;

  const uint4* inp_u4 = reinterpret_cast<const uint4*>(inp.data_ptr());
  uint4* out_u4 = reinterpret_cast<uint4*>(out.data_ptr());
  uint8_t* out_bytes = reinterpret_cast<uint8_t*>(out.data_ptr());
  uint8_t* scratch_ptr = out_bytes + o_min_off * row_f16_bytes;
  uint8_t* o0_scratch = out_bytes + r_off[o0] * row_f16_bytes;
  uint8_t* o1_scratch = out_bytes + r_off[o1] * row_f16_bytes;

  const int64_t my_sub_b = static_cast<int64_t>(my_q & 1) * q_i8_max;
  const int64_t pb_sub_b = static_cast<int64_t>(pb_q & 1) * q_i8_max;
  const int64_t o0_sub_b = static_cast<int64_t>(o0 & 1) * q_i8_max;
  const int64_t o1_sub_b = static_cast<int64_t>(o1 & 1) * q_i8_max;

  // Stage 1: RS1 (quantize o0, o1 into disjoint out[o0], out[o1] and push to peer_a).
  launch_quant_i8(
      inp_u4 + r_off[o0] * n_u4, o0_scratch, static_cast<int>(r_len[o0]),
      static_cast<int>(n_u4), is_bf16, stream);
  launch_quant_i8(
      inp_u4 + r_off[o1] * n_u4, o1_scratch, static_cast<int>(r_len[o1]),
      static_cast<int>(n_u4), is_bf16, stream);
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_fa, pa_fa, err_ptr, seq, tns, 0xe0000000u);
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          pa_dma_a + o0_sub_b, pa_dev, o0_scratch, my_dev,
          static_cast<size_t>(r_len[o0] * row_i8_bytes), stream) == cudaSuccess,
      "rhd_dma_i8 RS1 o0 memcpy failed");
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          pa_dma_a + o1_sub_b, pa_dev, o1_scratch, my_dev,
          static_cast<size_t>(r_len[o1] * row_i8_bytes), stream) == cudaSuccess,
      "rhd_dma_i8 RS1 o1 memcpy failed");
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_fa + 16, pa_fa + 16, err_ptr, seq, tns, 0xe1000000u);

  // Stage 2: RS2 (deq-add my_q and pb_q, quantize pb_q into scratch_ptr, push to peer_b).
  launch_deq_add_i8(
      inp_u4 + r_off[my_q] * n_u4, my_dma_a + my_sub_b,
      out_u4 + r_off[my_q] * n_u4, static_cast<int>(r_len[my_q]),
      static_cast<int>(n_u4), is_bf16, stream);
  launch_deq_add_i8(
      inp_u4 + r_off[pb_q] * n_u4, my_dma_a + pb_sub_b,
      out_u4 + r_off[pb_q] * n_u4, static_cast<int>(r_len[pb_q]),
      static_cast<int>(n_u4), is_bf16, stream);
  launch_quant_i8(
      out_u4 + r_off[pb_q] * n_u4, scratch_ptr, static_cast<int>(r_len[pb_q]),
      static_cast<int>(n_u4), is_bf16, stream);
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_fb, pb_fb, err_ptr, seq, tns, 0xe2000000u);
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          pb_dma_b, pb_dev, scratch_ptr, my_dev,
          static_cast<size_t>(r_len[pb_q] * row_i8_bytes), stream) == cudaSuccess,
      "rhd_dma_i8 RS2 memcpy failed");
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_fb + 16, pb_fb + 16, err_ptr, seq, tns, 0xe3000000u);

  // Stage 3: AG1 (finish my_q, quantize once into scratch_ptr, push to peer_b).
  launch_deq_add_inplace_i8(
      out_u4 + r_off[my_q] * n_u4, my_dma_b,
      static_cast<int>(r_len[my_q]), static_cast<int>(n_u4), is_bf16, stream);
  launch_quant_i8(
      out_u4 + r_off[my_q] * n_u4, scratch_ptr, static_cast<int>(r_len[my_q]),
      static_cast<int>(n_u4), is_bf16, stream);
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_fb + 32, pb_fb + 32, err_ptr, seq, tns, 0xe4000000u);
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          pb_dma_b, pb_dev, scratch_ptr, my_dev,
          static_cast<size_t>(r_len[my_q] * row_i8_bytes), stream) == cudaSuccess,
      "rhd_dma_i8 AG1 memcpy failed");
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_fb + 48, pb_fb + 48, err_ptr, seq, tns, 0xe5000000u);

  // Stage 4: AG2 (reuse pb_q INT8 bytes without re-quantizing, push both to peer_a).
  const size_t my_i8_bytes = static_cast<size_t>(r_len[my_q] * row_i8_bytes);
  const size_t pb_i8_bytes = static_cast<size_t>(r_len[pb_q] * row_i8_bytes);
  uint8_t* pb_i8_ptr = scratch_ptr + my_i8_bytes;
  TORCH_CHECK(
      cudaMemcpyAsync(
          pb_i8_ptr, my_dma_b, pb_i8_bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess,
      "rhd_dma_i8 AG2 D2D pack failed");
  launch_deq_copy_i8(
      my_dma_b, out_u4 + r_off[pb_q] * n_u4,
      static_cast<int>(r_len[pb_q]), static_cast<int>(n_u4), is_bf16, stream);
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_fa + 32, pa_fa + 32, err_ptr, seq, tns, 0xe6000000u);
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          pa_dma_a + my_sub_b, pa_dev, scratch_ptr, my_dev,
          my_i8_bytes, stream) == cudaSuccess,
      "rhd_dma_i8 AG2 my_q memcpy failed");
  TORCH_CHECK(
      cudaMemcpyPeerAsync(
          pa_dma_a + pb_sub_b, pa_dev, pb_i8_ptr, my_dev,
          pb_i8_bytes, stream) == cudaSuccess,
      "rhd_dma_i8 AG2 pb_q memcpy failed");
  tsuki_tp4_dma_flag_kernel<<<1, 32, 0, stream>>>(
      my_fa + 48, pa_fa + 48, err_ptr, seq, tns, 0xe7000000u);
  launch_deq_copy_i8(
      my_dma_a + o0_sub_b, out_u4 + r_off[o0] * n_u4,
      static_cast<int>(r_len[o0]), static_cast<int>(n_u4), is_bf16, stream);
  launch_deq_copy_i8(
      my_dma_a + o1_sub_b, out_u4 + r_off[o1] * n_u4,
      static_cast<int>(r_len[o1]), static_cast<int>(n_u4), is_bf16, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
