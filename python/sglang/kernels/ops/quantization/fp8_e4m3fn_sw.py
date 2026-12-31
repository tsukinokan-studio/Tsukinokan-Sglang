# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Tsukinokan Studio

"""Software IEEE/OCP FP8 E4M3FN bitwise conversion helpers for pre-Ada GPUs (< SM89).

Shared across Triton kernels running on SM80/SM86 where Triton lacks native
`fp8e4nv` hardware conversion instructions.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def needs_sw_fp8_e4m3(t: torch.Tensor) -> bool:
    """Return True on pre-Ada CUDA GPUs (< SM89) lacking native fp8e4nv."""
    if t.dtype != torch.float8_e4m3fn or not t.is_cuda:
        return False
    major, minor = torch.cuda.get_device_capability(t.device)
    return (major, minor) < (8, 9)


@triton.jit
def decode_fp8_e4m3fn(raw_u8):
    """Exact IEEE 754 FP8 E4M3FN -> fp32 bitcast decode (< SM89 without fp8e4nv)."""
    raw = raw_u8.to(tl.int32)
    sign = (raw >> 7) & 1
    exp = (raw >> 3) & 0xF
    mant = raw & 0x7
    sub_abs = mant.to(tl.float32) * (1.0 / 512.0)
    sub_val = tl.where(sign != 0, -sub_abs, sub_abs)
    norm_bits = (sign << 31) | ((exp + 120) << 23) | (mant << 20)
    norm_val = norm_bits.to(tl.float32, bitcast=True)
    val = tl.where(exp == 0, sub_val, norm_val)
    return tl.where((exp == 15) & (mant == 7), float("nan"), val)


@triton.jit
def encode_fp8_e4m3fn(val_f32):
    """Exact OCP FP8 E4M3FN fp32 -> uint8 encode with RN-even and satfinite to +/-448."""
    x = val_f32.to(tl.float32)
    bits = x.to(tl.int32, bitcast=True)
    sign = (bits >> 31) & 1
    abs_bits = bits & 0x7FFFFFFF
    f_exp = (bits >> 23) & 0xFF
    f_mant = bits & 0x7FFFFF
    is_nan = (f_exp == 0xFF) & (f_mant != 0)

    # Normal E4M3FN range (|x| >= 2^-6 = 0.015625, fp32 biased exp >= 121).
    lsb = (f_mant >> 20) & 1
    rounded = f_mant + 0x7FFFF + lsb
    carry = rounded >> 23
    norm_exp = (f_exp - 120) + carry
    norm_mant = (rounded >> 20) & 0x7
    sat = (abs_bits >= 0x43E00000) | (norm_exp > 15) | ((norm_exp == 15) & (norm_mant == 7))
    norm_mag = tl.where(sat, 0x7E, (norm_exp << 3) | norm_mant)

    # Subnormal range (|x| < 2^-6): multiply by 512 (exact) and round-to-nearest-even.
    scaled = tl.abs(x) * 512.0
    q = tl.floor(scaled)
    frac = scaled - q
    q_int = q.to(tl.int32)
    round_up = (frac > 0.5) | ((frac == 0.5) & ((q_int & 1) != 0))
    sub_mag = q_int + tl.where(round_up, 1, 0)

    mag = tl.where(f_exp >= 121, norm_mag, sub_mag)
    packed = (sign << 7) | mag
    return tl.where(is_nan, 0x7F, packed).to(tl.uint8)
