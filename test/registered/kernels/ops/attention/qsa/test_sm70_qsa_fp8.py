# SPDX-License-Identifier: Apache-2.0
"""SM70 must unpack E4M3FN to FP16 and avoid native FP8 loads in split-K."""

import os
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (7, 0),
    "Requires CUDA SM70",
)
class TestSM70QSAFP8(CustomTestCase):
    def test_prefill_default_fp16(self):
        from sglang.srt.layers.attention.qsa.sparse_attn import pack_qsa_prefill_kv

        # Transfer only bytes. CPU PyTorch provides an independent FP16 oracle.
        raw = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 256)
        k, v = raw.repeat(2, 1, 1), raw.flip(-1).repeat(2, 1, 1)
        k[0].zero_()
        v[0].zero_()
        packed = pack_qsa_prefill_kv(
            k=k.cuda().view(torch.float8_e4m3fn),
            v=v.cuda().view(torch.float8_e4m3fn),
            req_to_token=torch.tensor([[1]], device="cuda", dtype=torch.int32),
            req_indices=torch.tensor([0], device="cuda", dtype=torch.int32),
            cu_k=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            total_k=1,
            max_k=1,
        )
        for actual, source in zip(packed, (k, v)):
            expected = source[1:].view(torch.float8_e4m3fn).half()
            self.assertEqual(actual.dtype, torch.float16)
            actual = actual.cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
            zeros = expected == 0
            self.assertTrue(
                torch.equal(actual[zeros].signbit(), expected[zeros].signbit())
            )

    def test_hmma_fp8_prefill_bytes(self):
        from sglang.srt.layers.attention.qsa.tsuki_sm70_qsa_sparse_hmma import (
            tsuki_sm70_qsa_sparse_prefill_hmma as prefill,
        )

        # With a single visible slot, the output is exactly the decoded value.
        raw = torch.arange(256, dtype=torch.uint8)
        q = torch.zeros((1, 4, 256), dtype=torch.float16, device="cuda")
        k = torch.zeros((2, 4, 1, 256), dtype=torch.uint8, device="cuda")
        v = k.clone()
        v[1, 2, 0] = raw.cuda()
        out = prefill(
            q,
            k,
            v,
            torch.tensor([[6]], device="cuda"),
            torch.tensor([0, 1], device="cuda"),
            torch.tensor([1], device="cuda"),
            1 / 16,
        )
        expected = raw.view(torch.float8_e4m3fn).half().expand(out.shape)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0, equal_nan=True)

    def test_hmma_fp8_prefill_layouts(self):
        from sglang.srt.layers.attention.qsa.tsuki_sm70_qsa_sparse_hmma import (
            tsuki_sm70_qsa_sparse_prefill_hmma as prefill,
        )

        gen = torch.Generator().manual_seed(575)
        kv = torch.randn(2, 29, 4, 1, 256, generator=gen).to(torch.float8_e4m3fn)
        q = torch.randn(17, 4, 256, generator=gen).half().cuda()
        slots = torch.randint(0, 116, (17, 65), generator=gen)
        slots[:, 4::13] = -1
        slots[0].fill_(-1)
        args = (
            slots.cuda(),
            torch.tensor([0, 7, 17], device="cuda"),
            torch.tensor([9, 112], device="cuda"),
            1 / 16,
        )
        # Compare the contiguous fast path with FP16 HMMA, plus two cases
        # requiring the original gather (padded page strides and byte offset).
        expected = prefill(q, *kv.half().cuda(), *args)
        raw = kv.view(torch.uint8).cuda()
        padded = raw.new_empty((2, 29, 5, 1, 256))[:, :, :4].copy_(raw)
        unaligned = raw.new_empty(raw.numel() + 1)[1:].view_as(raw).copy_(raw)
        for pool in (raw, padded, unaligned):
            actual = prefill(q, *pool.view(torch.float8_e4m3fn), *args)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue((expected[0] == 0).all().item())

    def test_paged_fp8_verify_splits(self):
        from sglang.srt.layers.attention.qsa.tsuki_sm70_qsa_paged_decode import (
            tsuki_sm70_qsa_paged_decode as decode,
        )

        gen = torch.Generator().manual_seed(18)
        kv = torch.randn(2, 4096, 1, 256, generator=gen).to(torch.float8_e4m3fn)
        q = torch.randn(40, 4, 256, generator=gen).half().cuda()
        slots = torch.randint(0, 4096, (40, 4096), dtype=torch.int32, generator=gen)
        lengths = torch.tensor([1, 32, 113, 2048, 4096] * 8, dtype=torch.int32)
        ids = torch.arange(2051, dtype=torch.int32).repeat(40, 1)
        ids.masked_fill_(ids >= lengths[:, None], -1)
        args = (
            q,
            *kv.view(torch.uint8).cuda().view(torch.float8_e4m3fn),
            slots.cuda(),
            torch.arange(40, dtype=torch.int32, device="cuda"),
            ids.cuda(),
            lengths.cuda(),
            1 / 16,
        )
        expected = decode(*args, num_splits=1)
        actual = decode(*args, num_splits=32)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

    @patch.dict(os.environ, {"SGLANG_DISABLE_TSUKI_SM70_QSA_DECODE": "1"})
    def test_splitk_triton_matches_fp16(self):
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            sparse_gqa_decode_splitk_triton,
        )

        gen = torch.Generator().manual_seed(70)
        # Two nonempty splits and a masked tail. Quantize on CPU only.
        kv = torch.randn(2, 97, 1, 256, generator=gen).to(torch.float8_e4m3fn)
        q = torch.randn(1, 4, 256, generator=gen).half().cuda()
        indices = torch.arange(128, dtype=torch.int32, device="cuda")[None, :]
        indices[:, 97:] = -1
        slots = torch.arange(96, -1, -1, dtype=torch.int32, device="cuda")[None, :]

        def decode(k, v):
            return sparse_gqa_decode_splitk_triton(
                q,
                k,
                v,
                slots,
                torch.tensor([0], dtype=torch.int32, device="cuda"),
                indices,
                torch.tensor([97], dtype=torch.int32, device="cuda"),
                scale=256**-0.5,
                num_splits=2,
            )

        expected = decode(*kv.half().cuda())
        actual = decode(*kv.view(torch.uint8).cuda().view(torch.float8_e4m3fn))
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
