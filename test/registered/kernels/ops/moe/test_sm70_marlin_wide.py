"""SM70 wide Marlin MoE regression test.

Forces the 64-row wide kernel and checks fixed per-expert counts around
every 16-row tile boundary against an independent fp32 reference.
"""

import os
import random
import unittest
from unittest import mock

import torch
from sglang.kernels.ops.moe import tsuki_sm70_marlin_moe
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

COUNTS = [1, 15, 16, 17, 31, 32, 33, 48, 49, 63, 64, 65]
GROUP_SIZE = 128


def _capability():
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability()


def _routing(num_experts, top_k, seed):
    valid = [e for e, c in enumerate(COUNTS) for _ in range(c)]
    invalid = [
        -1 if i % 3 == 0 else num_experts if i % 3 == 1 else num_experts + 1
        for i in range(3 * len(valid))
    ]
    ids = valid + invalid
    random.Random(seed + top_k).shuffle(ids)
    assert len(ids) % top_k == 0
    return torch.tensor(ids, device="cuda", dtype=torch.int32)


def _inputs(num_experts, n_out, k_in, top_k, *, seed, weight_dtype, with_zp):
    ids = _routing(num_experts, top_k, seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    A = torch.randn(
        ids.numel() // top_k, k_in, generator=gen, device="cuda", dtype=torch.float16
    )
    groups = k_in // GROUP_SIZE
    nib = torch.randint(
        0,
        16,
        (num_experts, n_out, k_in),
        generator=gen,
        device="cuda",
        dtype=torch.int32,
    )
    B = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).to(torch.uint8).contiguous()
    scale = (
        torch.rand(num_experts, n_out, groups, generator=gen, device="cuda") * 0.05
        + 0.01
    ).to(torch.float16)
    B_zp = None
    if with_zp:
        zp = torch.randint(
            0,
            16,
            (num_experts, n_out, groups),
            generator=gen,
            device="cuda",
            dtype=torch.int32,
        )
        zp[:, 0, :] = 0
        zp[:, 1, :] = 15
        zp[:, 2, :] = 15
        zp[:, 3, :] = 0
        B_zp = (zp[:, 0::2, :] | (zp[:, 1::2, :] << 4)).to(torch.uint8).contiguous()
    weights = (torch.rand(ids.numel(), generator=gen, device="cuda") * 0.5 + 0.1).to(
        weight_dtype
    )
    return A, B, scale, B_zp, ids, weights


def _reference(
    A, B, scale, B_zp, ids, weights, num_experts, n_out, k_in, top_k, mul_routed_weight
):
    k_idx = torch.arange(k_in, device=A.device)
    n_idx = torch.arange(n_out, device=A.device)
    g_idx = k_idx // GROUP_SIZE
    nib = (B.to(torch.int32)[:, :, k_idx // 2] >> ((k_idx % 2) * 4)) & 0xF
    if B_zp is not None:
        gathered = B_zp.to(torch.int32)[:, n_idx // 2, :][:, :, g_idx]
        zp = ((gathered >> ((n_idx % 2) * 4).unsqueeze(-1)) & 0xF).to(torch.float32)
    else:
        zp = torch.full((num_experts, n_out, k_in), 8.0, device=A.device)
    dequant = (
        ((nib.float() - zp) * scale.float()[:, :, g_idx]).to(torch.float16).float()
    )
    out = torch.zeros(ids.numel(), n_out, device=A.device, dtype=torch.float16)
    for expert in range(num_experts):
        idx = (ids == expert).nonzero(as_tuple=True)[0]
        if idx.numel():
            rows = A.float()[idx // top_k] @ dequant[expert].t()
            if mul_routed_weight:
                rows = rows * weights[idx].float().unsqueeze(1)
            out[idx] = rows.to(torch.float16)
    return out


@unittest.skipUnless(_capability() == (7, 0), "SM70 wide kernel requires a Tesla V100")
class TestSm70MarlinWide(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._env = mock.patch.dict(os.environ, {"TSUKI_SM70_MOE_WIDE_THRESHOLD": "1"})
        cls._env.start()
        cls.addClassCleanup(cls._env.stop)
        if not tsuki_sm70_marlin_moe.warmup_tsuki_sm70_marlin_moe():
            raise AssertionError("SM70 extension build failed on a V100 device")

    def _run(
        self,
        *,
        label,
        n_out,
        k_in,
        top_k,
        weight_dtype,
        with_zp,
        mul_routed_weight,
        seed,
    ):
        num_experts = len(COUNTS)
        A, B, scale, B_zp, ids, weights = _inputs(
            num_experts,
            n_out,
            k_in,
            top_k,
            seed=seed,
            weight_dtype=weight_dtype,
            with_zp=with_zp,
        )
        cpu = ids.cpu()
        valid = cpu[(cpu >= 0) & (cpu < num_experts)]
        self.assertEqual(
            torch.bincount(valid, minlength=num_experts).tolist(),
            COUNTS,
            f"{label}: per-expert counts",
        )
        self.assertEqual(
            int(cpu.numel() - valid.numel()),
            3 * int(valid.numel()),
            f"{label}: invalid pairs must be 75 percent",
        )
        self.assertGreaterEqual(ids.numel(), num_experts)
        C = torch.full(
            (ids.numel(), n_out), float("nan"), device="cuda", dtype=torch.float16
        )
        kwargs = {
            "weight_format": "uint4",
            "group_size": GROUP_SIZE,
            "top_k": top_k,
            "mul_routed_weight": mul_routed_weight,
            "b_zeros": B_zp,
            "topk_weights": weights,
            "c": C,
        }
        self.assertTrue(
            tsuki_sm70_marlin_moe.can_use_tsuki_sm70_marlin_moe(
                A, B, scale, ids, **kwargs
            ),
            f"{label}: support gate refused",
        )
        self.assertIs(
            tsuki_sm70_marlin_moe.tsuki_sm70_marlin_moe(A, B, scale, ids, **kwargs),
            C,
            f"{label}: launch returned None",
        )
        torch.cuda.synchronize()
        ref = _reference(
            A,
            B,
            scale,
            B_zp,
            ids,
            weights,
            num_experts,
            n_out,
            k_in,
            top_k,
            mul_routed_weight,
        )
        invalid = (ids < 0) | (ids >= num_experts)
        self.assertTrue(
            torch.equal(C[invalid], torch.zeros_like(C[invalid])),
            f"{label}: invalid rows must be exactly zero",
        )
        self.assertTrue(torch.isfinite(C).all().item(), f"{label}: non-finite output")
        err = (C.float() - ref.float()).abs()
        tol = 1e-2 + 1e-2 * ref.float().abs()
        self.assertEqual(
            int((err > tol).sum().item()),
            0,
            f"{label}: mismatch against fp32 reference",
        )

    def _check_fp16_draft(self, *, down):
        """Check both draft projections with a fresh routing map at replay."""
        n, k, top_k = (2048, 512, 1) if down else (1024, 2048, 8)
        ids = _routing(64, 8, 89414).view(-1, 8)
        ids.masked_fill_(ids >= 64, -1)
        if down:
            ids = ids.long()
        gen = torch.Generator(device="cuda").manual_seed(861)
        kwargs = {"device": "cuda", "dtype": torch.float16}
        x = torch.randn(ids.numel() // top_k, k, generator=gen, **kwargs)
        w = torch.empty(64, n, k, **kwargs)
        w.normal_(std=k**-0.5, generator=gen)
        prob = torch.rand(ids.shape, device="cuda", generator=gen)
        out = torch.full((*ids.shape, n), float("nan"), **kwargs)
        launch = tsuki_sm70_marlin_moe.try_launch_sm70_fp16_moe

        # These inputs must fall back without launching a kernel or writing C.
        self.assertFalse(launch(x, w, out, prob, ids, top_k, not down))
        self.assertFalse(launch(x, w, out, prob.half(), ids, top_k, down))
        self.assertFalse(launch(x, w, out[:-1], prob, ids, top_k, down))
        self.assertFalse(launch(x, w, out, prob, ids.t(), top_k, down))
        self.assertTrue(torch.isnan(out).all().item())

        def check():
            ref = torch.zeros_like(out).view(-1, n)
            for expert in range(len(COUNTS)):
                pairs = (ids.flatten() == expert).nonzero().flatten()
                rows = x[pairs // top_k].float() @ w[expert].float().T
                if down:
                    rows *= prob.flatten()[pairs, None]
                ref[pairs] = rows.half()
            self.assertTrue(torch.isfinite(out).all().item())
            self.assertEqual(torch.count_nonzero(out[ids == -1]).item(), 0)
            torch.testing.assert_close(out, ref.view_as(out), atol=4e-3, rtol=1e-3)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertTrue(launch(x, w, out, prob, ids, top_k, down))
        torch.cuda.current_stream().wait_stream(stream)
        check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.assertTrue(launch(x, w, out, prob, ids, top_k, down))
        ids.copy_(ids.roll(1, 0))
        out.fill_(float("nan"))
        graph.replay()
        check()

    def test_fp16_draft_gate_up(self):
        self._check_fp16_draft(down=False)

    def test_fp16_draft_down(self):
        self._check_fp16_draft(down=True)

    def test_gate_up_wide(self):
        self._run(
            label="gate/up N=1024 K=2048 top_k=8",
            n_out=1024,
            k_in=2048,
            top_k=8,
            weight_dtype=torch.bfloat16,
            with_zp=True,
            mul_routed_weight=False,
            seed=86343,
        )

    def test_down_wide(self):
        self._run(
            label="down N=2048 K=512 top_k=1",
            n_out=2048,
            k_in=512,
            top_k=1,
            weight_dtype=torch.float32,
            with_zp=False,
            mul_routed_weight=True,
            seed=86344,
        )


if __name__ == "__main__":
    unittest.main()
