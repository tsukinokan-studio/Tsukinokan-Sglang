# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
# Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
"""Opt-in single-launch SM80/SM86 CUDA verify attention for MQA/GQA (D=128).

Ported from the ``v100`` SM70 cooperative verify kernel with native Ampere
FP16 + BF16 support, dynamic ``-arch=sm_{major}{minor}`` compilation, and
non-causal sliding-window upper-bound parity with ``extend_attention_fwd``.
Enabled only via ``--Tsukinokan-Sglang-sm8x-verify-mqa`` (default OFF; zero
impact on default SGLang behavior).

* One CTA per ``(batch, q_head, q_pos)`` with 8 cooperating warps (256 threads)
  merging partial online-softmax states inside shared memory (zero global
  split workspace, zero ``stage2`` kernel launch) for ``avg_prefix <= 256``.
* 4-token unrolled prefetch per warp (4x MLP on ``kv_indices`` + K/V loads).
* Branchless FP8 E4M3FN -> FP32 decode via ``__half2`` (exact for all finite
  E4M3FN normals and subnormals; compiled without ``--use_fast_math`` so FTZ
  never flushes subnormals).
* 100% CUDA-Graph capture/replay safe (no host reads, no device syncs).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Optional, Tuple, Union

import torch

logger = logging.getLogger(__name__)

_COOP_PREFIX_CAP = 256
_SUPPORTED_CAPS = ((8, 0), (8, 6))
_loaded_exts: dict[Tuple[int, int], object] = {}

_CPP_SOURCES = r"""
void tsuki_sm8x_verify_mqa_d128_cuda(
    torch::Tensor q_ext,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor o_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t l_ext,
    int64_t sliding_window,
    bool is_causal,
    bool kv_fp8,
    bool is_bf16);
"""

_CUDA_SOURCES = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr float kNegInf = -1e30f;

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
};

template <>
struct Vec2Ops<__nv_bfloat162> {
  __device__ __forceinline__ static float2 to_f2(__nv_bfloat162 v) {
    return __bfloat1622float2(v);
  }
  __device__ __forceinline__ static __nv_bfloat162 from_f2(float x, float y) {
    return __halves2bfloat162(__float2bfloat16_rn(x), __float2bfloat16_rn(y));
  }
};

__device__ __forceinline__ float tsuki_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float2 tsuki_e4m3x2_to_f2(uint32_t b0, uint32_t b1) {
  const uint16_t h0 = static_cast<uint16_t>(((b0 & 0x80u) << 8) | ((b0 & 0x7fu) << 7));
  const uint16_t h1 = static_cast<uint16_t>(((b1 & 0x80u) << 8) | ((b1 & 0x7fu) << 7));
  const __half2 packed = __halves2half2(
      *reinterpret_cast<const __half*>(&h0),
      *reinterpret_cast<const __half*>(&h1));
  const float2 f = __half22float2(packed);
  return make_float2(f.x * 256.0f, f.y * 256.0f);
}

template <typename Vec2, bool KV_FP8, bool HAS_SW, bool IS_CAUSAL, bool IDX_I64, bool QO_I64>
__global__ __launch_bounds__(kThreads)
void tsuki_verify_mqa_d128_coop_kernel(
    const void* __restrict__ q_ext_raw,
    const void* __restrict__ k_ext_raw,
    const void* __restrict__ v_ext_raw,
    void* __restrict__ o_ext_raw,
    const void* __restrict__ k_buf,
    const void* __restrict__ v_buf,
    const void* __restrict__ qo_indptr,
    const int32_t* __restrict__ kv_indptr,
    const void* __restrict__ kv_indices,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t o_s0, int64_t o_s1,
    int64_t kb_s0, int64_t kb_s1,
    int64_t vb_s0, int64_t vb_s1,
    int kv_group,
    int sliding_window,
    float qk_scale_log2,
    float sm_scale_log2,
    float v_scale) {
  const int bs_idx = blockIdx.x;
  const int q_head = blockIdx.y;
  const int l_pos = blockIdx.z;
  const int kv_head = q_head / kv_group;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int q_start = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[bs_idx])
      : static_cast<const int32_t*>(qo_indptr)[bs_idx];
  const int q_end = QO_I64
      ? static_cast<int>(static_cast<const int64_t*>(qo_indptr)[bs_idx + 1])
      : static_cast<const int32_t*>(qo_indptr)[bs_idx + 1];
  const int q_len = q_end - q_start;
  if (l_pos >= q_len) {
    return;
  }
  const int kv_start = kv_indptr[bs_idx];
  const int pref_len = kv_indptr[bs_idx + 1] - kv_start;

  const uint16_t* q_ext = static_cast<const uint16_t*>(q_ext_raw);
  const uint16_t* k_ext = static_cast<const uint16_t*>(k_ext_raw);
  const uint16_t* v_ext = static_cast<const uint16_t*>(v_ext_raw);
  uint16_t* o_ext = static_cast<uint16_t*>(o_ext_raw);

  const Vec2* qp = reinterpret_cast<const Vec2*>(
      q_ext + static_cast<int64_t>(q_start + l_pos) * q_s0 + q_head * q_s1);
  const float2 qf0 = Vec2Ops<Vec2>::to_f2(qp[lane * 2]);
  const float2 qf1 = Vec2Ops<Vec2>::to_f2(qp[lane * 2 + 1]);
  const float q0 = qf0.x, q1 = qf0.y, q2 = qf1.x, q3 = qf1.y;

  int p_lo = 0;
  if constexpr (HAS_SW) {
    const int win_lo = pref_len + l_pos - sliding_window;
    if (win_lo > 0) p_lo = win_lo;
  }

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  float m_i = kNegInf;
  float l_i = 0.0f;

  const uint8_t* kb_u8 = static_cast<const uint8_t*>(k_buf) + kv_head * kb_s1;
  const uint8_t* vb_u8 = static_cast<const uint8_t*>(v_buf) + kv_head * vb_s1;
  const uint16_t* kb_h = static_cast<const uint16_t*>(k_buf) + kv_head * kb_s1;
  const uint16_t* vb_h = static_cast<const uint16_t*>(v_buf) + kv_head * vb_s1;

  constexpr int kStep = kWarps * 4;
  for (int base = p_lo; base < pref_len; base += kStep) {
    const int n0 = base + wid;
    int64_t loc_lane = 0;
    if (lane < 4) {
      const int nl = n0 + lane * kWarps;
      if (nl < pref_len) {
        loc_lane = IDX_I64
            ? static_cast<const int64_t*>(kv_indices)[kv_start + nl]
            : static_cast<int64_t>(
                  static_cast<const int32_t*>(kv_indices)[kv_start + nl]);
      }
    }
    int64_t locs[4];
    bool val[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      locs[t] = __shfl_sync(0xffffffffu, loc_lane, t);
      val[t] = (n0 + t * kWarps) < pref_len;
    }

    uint32_t kw[4], vw[4];
    Vec2 kh0[4], kh1[4], vh0[4], vh1[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (val[t]) {
        if constexpr (KV_FP8) {
          kw[t] = __ldg(reinterpret_cast<const uint32_t*>(
              kb_u8 + locs[t] * kb_s0 + lane * 4));
          vw[t] = __ldg(reinterpret_cast<const uint32_t*>(
              vb_u8 + locs[t] * vb_s0 + lane * 4));
        } else {
          const Vec2* kp = reinterpret_cast<const Vec2*>(kb_h + locs[t] * kb_s0);
          const Vec2* vp = reinterpret_cast<const Vec2*>(vb_h + locs[t] * vb_s0);
          kh0[t] = __ldg(kp + lane * 2);
          kh1[t] = __ldg(kp + lane * 2 + 1);
          vh0[t] = __ldg(vp + lane * 2);
          vh1[t] = __ldg(vp + lane * 2 + 1);
        }
      }
    }

    float sc[4];
    float k_v[4][4];
    float v_v[4][4];
    float m_blk = m_i;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (val[t]) {
        if constexpr (KV_FP8) {
          const float2 kf0 = tsuki_e4m3x2_to_f2(kw[t] & 0xffu, (kw[t] >> 8) & 0xffu);
          const float2 kf1 = tsuki_e4m3x2_to_f2((kw[t] >> 16) & 0xffu, kw[t] >> 24);
          const float2 vf0 = tsuki_e4m3x2_to_f2(vw[t] & 0xffu, (vw[t] >> 8) & 0xffu);
          const float2 vf1 = tsuki_e4m3x2_to_f2((vw[t] >> 16) & 0xffu, vw[t] >> 24);
          k_v[t][0] = kf0.x; k_v[t][1] = kf0.y; k_v[t][2] = kf1.x; k_v[t][3] = kf1.y;
          v_v[t][0] = vf0.x; v_v[t][1] = vf0.y; v_v[t][2] = vf1.x; v_v[t][3] = vf1.y;
        } else {
          const float2 kf0 = Vec2Ops<Vec2>::to_f2(kh0[t]);
          const float2 kf1 = Vec2Ops<Vec2>::to_f2(kh1[t]);
          const float2 vf0 = Vec2Ops<Vec2>::to_f2(vh0[t]);
          const float2 vf1 = Vec2Ops<Vec2>::to_f2(vh1[t]);
          k_v[t][0] = kf0.x; k_v[t][1] = kf0.y; k_v[t][2] = kf1.x; k_v[t][3] = kf1.y;
          v_v[t][0] = vf0.x; v_v[t][1] = vf0.y; v_v[t][2] = vf1.x; v_v[t][3] = vf1.y;
        }
        sc[t] = tsuki_warp_sum(
            q0 * k_v[t][0] + q1 * k_v[t][1] + q2 * k_v[t][2] + q3 * k_v[t][3]) *
            qk_scale_log2;
        if (sc[t] > m_blk) m_blk = sc[t];
      } else {
        sc[t] = kNegInf;
      }
    }

    if (m_blk > kNegInf) {
      const float alpha = (m_i > kNegInf) ? exp2f(m_i - m_blk) : 0.0f;
      acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha;
      l_i *= alpha;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (val[t]) {
          const float p = exp2f(sc[t] - m_blk);
          l_i += p;
          acc0 += p * v_v[t][0];
          acc1 += p * v_v[t][1];
          acc2 += p * v_v[t][2];
          acc3 += p * v_v[t][3];
        }
      }
      m_i = m_blk;
    }
  }

  if (v_scale != 1.0f) {
    acc0 *= v_scale; acc1 *= v_scale; acc2 *= v_scale; acc3 *= v_scale;
  }

  if (wid == 0) {
    int ext_end = IS_CAUSAL ? (l_pos + 1) : q_len;
    int ext_lo = 0;
    if constexpr (HAS_SW) {
      const int win_lo = l_pos - sliding_window;
      if (win_lo > 0) ext_lo = win_lo;
      if constexpr (!IS_CAUSAL) {
        const int win_hi = l_pos + sliding_window + 1;
        if (win_hi < ext_end) ext_end = win_hi;
      }
    }
    for (int e = ext_lo; e < ext_end; ++e) {
      const Vec2* kp = reinterpret_cast<const Vec2*>(
          k_ext + static_cast<int64_t>(q_start + e) * k_s0 + kv_head * k_s1);
      const Vec2* vp = reinterpret_cast<const Vec2*>(
          v_ext + static_cast<int64_t>(q_start + e) * v_s0 + kv_head * v_s1);
      const float2 kf0 = Vec2Ops<Vec2>::to_f2(kp[lane * 2]);
      const float2 kf1 = Vec2Ops<Vec2>::to_f2(kp[lane * 2 + 1]);
      const float2 vf0 = Vec2Ops<Vec2>::to_f2(vp[lane * 2]);
      const float2 vf1 = Vec2Ops<Vec2>::to_f2(vp[lane * 2 + 1]);
      const float s = tsuki_warp_sum(
          q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y) * sm_scale_log2;
      const float m_new = fmaxf(m_i, s);
      const float alpha = (m_i > kNegInf) ? exp2f(m_i - m_new) : 0.0f;
      const float p = exp2f(s - m_new);
      m_i = m_new;
      l_i = l_i * alpha + p;
      acc0 = acc0 * alpha + p * vf0.x;
      acc1 = acc1 * alpha + p * vf0.y;
      acc2 = acc2 * alpha + p * vf1.x;
      acc3 = acc3 * alpha + p * vf1.y;
    }
  }

  __shared__ float s_m[kWarps];
  __shared__ float s_l[kWarps];
  __shared__ float s_acc[kWarps][128];
  if (lane == 0) {
    s_m[wid] = m_i;
    s_l[wid] = l_i;
  }
  s_acc[wid][lane * 4 + 0] = acc0;
  s_acc[wid][lane * 4 + 1] = acc1;
  s_acc[wid][lane * 4 + 2] = acc2;
  s_acc[wid][lane * 4 + 3] = acc3;
  __syncthreads();

  if (wid == 0) {
    float m_all = kNegInf;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      if (s_l[w] > 0.0f && s_m[w] > m_all) m_all = s_m[w];
    }
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float l_all = 0.0f;
    if (m_all > kNegInf) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        if (s_l[w] > 0.0f) {
          const float wt = exp2f(s_m[w] - m_all);
          l_all += wt * s_l[w];
          o0 += wt * s_acc[w][lane * 4 + 0];
          o1 += wt * s_acc[w][lane * 4 + 1];
          o2 += wt * s_acc[w][lane * 4 + 2];
          o3 += wt * s_acc[w][lane * 4 + 3];
        }
      }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    Vec2* op = reinterpret_cast<Vec2*>(
        o_ext + static_cast<int64_t>(q_start + l_pos) * o_s0 + q_head * o_s1);
    op[lane * 2] = Vec2Ops<Vec2>::from_f2(o0 * inv_l, o1 * inv_l);
    op[lane * 2 + 1] = Vec2Ops<Vec2>::from_f2(o2 * inv_l, o3 * inv_l);
  }
}

}  // namespace

void tsuki_sm8x_verify_mqa_d128_cuda(
    torch::Tensor q_ext,
    torch::Tensor k_ext,
    torch::Tensor v_ext,
    torch::Tensor o_ext,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    double sm_scale,
    double k_scale,
    double v_scale,
    int64_t l_ext,
    int64_t sliding_window,
    bool is_causal,
    bool kv_fp8,
    bool is_bf16) {
  const int bs = static_cast<int>(qo_indptr.size(0) - 1);
  if (bs <= 0 || l_ext <= 0) {
    return;
  }
  const int device = q_ext.get_device();
  c10::cuda::OptionalCUDAGuard guard(device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const int num_q_heads = static_cast<int>(q_ext.size(1));
  const int num_kv_heads = static_cast<int>(k_ext.size(1));
  const int kv_group = num_q_heads / num_kv_heads;
  const float log2e = 1.4426950408889634f;
  const float sm_s = static_cast<float>(sm_scale) * log2e;
  const float qk_s = kv_fp8 ? (sm_s * static_cast<float>(k_scale)) : sm_s;
  const float v_s = kv_fp8 ? static_cast<float>(v_scale) : 1.0f;
  const bool has_sw = (sliding_window > 0);
  const bool idx_i64 = (kv_indices.scalar_type() == at::kLong);
  const bool qo_i64 = (qo_indptr.scalar_type() == at::kLong);
  const dim3 grid(
      static_cast<unsigned>(bs),
      static_cast<unsigned>(num_q_heads),
      static_cast<unsigned>(l_ext));

#define TSUKI_L_COOP(VEC, FP8, SW, CS, I64, Q64)                                  \
  tsuki_verify_mqa_d128_coop_kernel<VEC, FP8, SW, CS, I64, Q64>                   \
      <<<grid, kThreads, 0, stream>>>(                                            \
          q_ext.data_ptr(), k_ext.data_ptr(), v_ext.data_ptr(), o_ext.data_ptr(), \
          k_buf.data_ptr(), v_buf.data_ptr(),                                     \
          qo_indptr.data_ptr(), kv_indptr.data_ptr<int32_t>(), kv_indices.data_ptr(), \
          q_ext.stride(0), q_ext.stride(1), k_ext.stride(0), k_ext.stride(1),     \
          v_ext.stride(0), v_ext.stride(1), o_ext.stride(0), o_ext.stride(1),     \
          k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),     \
          kv_group, static_cast<int>(sliding_window), qk_s, sm_s, v_s)
#define TSUKI_D_Q64(VEC, FP8, SW, CS, I64) \
  if (qo_i64) { TSUKI_L_COOP(VEC, FP8, SW, CS, I64, true); } \
  else { TSUKI_L_COOP(VEC, FP8, SW, CS, I64, false); }
#define TSUKI_D_I64(VEC, FP8, SW, CS) \
  if (idx_i64) { TSUKI_D_Q64(VEC, FP8, SW, CS, true); } \
  else { TSUKI_D_Q64(VEC, FP8, SW, CS, false); }
#define TSUKI_D_CS(VEC, FP8, SW) \
  if (is_causal) { TSUKI_D_I64(VEC, FP8, SW, true); } \
  else { TSUKI_D_I64(VEC, FP8, SW, false); }
#define TSUKI_D_SW(VEC, FP8) \
  if (has_sw) { TSUKI_D_CS(VEC, FP8, true); } \
  else { TSUKI_D_CS(VEC, FP8, false); }
#define TSUKI_D_FP8(VEC) \
  if (kv_fp8) { TSUKI_D_SW(VEC, true); } \
  else { TSUKI_D_SW(VEC, false); }

  if (is_bf16) {
    TSUKI_D_FP8(__nv_bfloat162);
  } else {
    TSUKI_D_FP8(__half2);
  }
#undef TSUKI_D_FP8
#undef TSUKI_D_SW
#undef TSUKI_D_CS
#undef TSUKI_D_I64
#undef TSUKI_D_Q64
#undef TSUKI_L_COOP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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


def _ext_or_none(device: Optional[Union[int, torch.device]] = None):
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    cap = torch.cuda.get_device_capability(device)
    if cap not in _SUPPORTED_CAPS:
        return None
    ext = _loaded_exts.get(cap)
    if ext is not None:
        return ext
    if shutil.which("nvcc") is None or torch.cuda.is_current_stream_capturing():
        return None
    ext_name = f"tsukinokan_sm8x_verify_mqa_sm{cap[0]}{cap[1]}_v1"
    try:
        from torch.utils.cpp_extension import load_inline

        with _build_lock(ext_name):
            ext = load_inline(
                name=ext_name,
                cpp_sources=_CPP_SOURCES,
                cuda_sources=_CUDA_SOURCES,
                functions=["tsuki_sm8x_verify_mqa_d128_cuda"],
                extra_cuda_cflags=["-O3", f"-arch=sm_{cap[0]}{cap[1]}"],
                extra_cflags=["-O3"],
                verbose=False,
            )
        _loaded_exts[cap] = ext
    except Exception as exc:
        logger.warning("tsuki SM%d%d verify MQA build failed: %s", cap[0], cap[1], exc)
        return None
    return ext


def warmup_tsuki_sm8x_verify_mqa(
    device: Optional[Union[int, torch.device]] = None,
) -> bool:
    return _ext_or_none(device) is not None


def try_tsuki_sm8x_verify_mqa(
    q_ext: torch.Tensor,
    k_ext: torch.Tensor,
    v_ext: torch.Tensor,
    o_ext: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    max_len_extend: int,
    sliding_window_size: int = -1,
    is_causal: bool = True,
    logit_cap: float = 0.0,
    sinks: Optional[torch.Tensor] = None,
    custom_mask: Optional[torch.Tensor] = None,
    window_kv_offsets: Optional[torch.Tensor] = None,
    xai_temperature_len: int = -1,
) -> bool:
    if (
        sinks is not None
        or (logit_cap and logit_cap > 0)
        or (xai_temperature_len > 0)
        or custom_mask is not None
        or window_kv_offsets is not None
        or not (1 <= max_len_extend <= 65535)
    ):
        return False
    if (
        not q_ext.is_cuda
        or q_ext.ndim != 3
        or k_ext.ndim != 3
        or v_ext.ndim != 3
        or o_ext.ndim != 3
        or k_buf.ndim != 3
        or v_buf.ndim != 3
    ):
        return False
    if (
        q_ext.shape[2] != 128
        or k_ext.shape[2] != 128
        or v_ext.shape[2] != 128
        or k_buf.shape[2] != 128
        or v_buf.shape[2] != 128
        or q_ext.shape != o_ext.shape
        or q_ext.shape[0] != k_ext.shape[0]
        or q_ext.shape[0] != v_ext.shape[0]
        or k_ext.shape[1] != v_ext.shape[1]
        or k_buf.shape[1] != k_ext.shape[1]
        or v_buf.shape[1] != v_ext.shape[1]
        or q_ext.shape[1] % k_ext.shape[1] != 0
    ):
        return False
    dev = q_ext.device
    if (
        k_ext.device != dev
        or v_ext.device != dev
        or o_ext.device != dev
        or k_buf.device != dev
        or v_buf.device != dev
        or qo_indptr.device != dev
        or kv_indptr.device != dev
        or kv_indices.device != dev
    ):
        return False
    dt = q_ext.dtype
    if (
        dt not in (torch.float16, torch.bfloat16)
        or k_ext.dtype is not dt
        or v_ext.dtype is not dt
        or o_ext.dtype is not dt
    ):
        return False
    if (
        q_ext.stride(2) != 1
        or k_ext.stride(2) != 1
        or v_ext.stride(2) != 1
        or o_ext.stride(2) != 1
        or k_buf.stride(2) != 1
        or v_buf.stride(2) != 1
        or not qo_indptr.is_contiguous()
        or not kv_indptr.is_contiguous()
        or not kv_indices.is_contiguous()
        or (
            (q_ext.data_ptr() | k_ext.data_ptr() | v_ext.data_ptr() | o_ext.data_ptr())
            & 3
        )
        != 0
        or ((k_buf.data_ptr() | v_buf.data_ptr()) & 3) != 0
        or (
            (
                q_ext.stride(0)
                | q_ext.stride(1)
                | k_ext.stride(0)
                | k_ext.stride(1)
                | v_ext.stride(0)
                | v_ext.stride(1)
                | o_ext.stride(0)
                | o_ext.stride(1)
            )
            & 1
        )
        != 0
        or ((k_buf.stride(0) | k_buf.stride(1) | v_buf.stride(0) | v_buf.stride(1)) & 3)
        != 0
    ):
        return False
    bs = qo_indptr.shape[0] - 1
    if (
        bs <= 0
        or kv_indptr.shape[0] != qo_indptr.shape[0]
        or kv_indices.dtype not in (torch.int64, torch.int32)
        or qo_indptr.dtype not in (torch.int32, torch.int64)
        or kv_indptr.dtype is not torch.int32
    ):
        return False
    if kv_indices.shape[0] / bs > _COOP_PREFIX_CAP:
        return False
    kv_fp8 = k_buf.dtype in (torch.uint8, torch.float8_e4m3fn)
    if kv_fp8:
        if v_buf.dtype != k_buf.dtype:
            return False
    elif k_buf.dtype is not dt or v_buf.dtype is not dt:
        return False
    ext = _ext_or_none(dev)
    if ext is None:
        return False
    ext.tsuki_sm8x_verify_mqa_d128_cuda(
        q_ext,
        k_ext,
        v_ext,
        o_ext,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        float(sm_scale),
        float(k_scale),
        float(v_scale),
        int(max_len_extend),
        int(sliding_window_size),
        bool(is_causal),
        bool(kv_fp8),
        dt is torch.bfloat16,
    )
    return True


__all__ = [
    "try_tsuki_sm8x_verify_mqa",
    "warmup_tsuki_sm8x_verify_mqa",
]
