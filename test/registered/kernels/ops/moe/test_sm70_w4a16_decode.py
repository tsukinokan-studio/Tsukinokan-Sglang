"""SM70 (Tesla V100) fused-MoE W4A16 decode must reproduce the Triton int4 output.

`sm70_moe_w4a16_cuda.try_launch_sm70_w4a16_moe` replaces the int4 branch of
`fused_moe_kernel_gptq_awq` for small-batch decode.  These tests unpack the
packed int4 weights into fp16 with plain torch (the same fp32-math-then-fp16
rounding the kernel performs), dot in fp32, and check the CUDA kernel matches
that reference, never itself, for the shapes and features the gate accepts:

* down-projection K=512 with `mul_routed_weight` on (fp32 weights),
* gate/up K=2048 with bf16 weights and mixed out-of-range expert ids,
* an atypical K=352 (partial trailing group) with N=101 and the default zp=8,
* asymmetric packed zero points including forced 0/15 edge nibbles,
* CUDA-graph capture and replay of the launch.

Everything is gated on a real (7, 0) device and a successfully built extension,
so the test skips off-V100 instead of silently passing.
"""

import unittest

import torch

from sglang.kernels.ops.moe.sm70_moe_w4a16_cuda import (
    SM70_W4A16_MAX_PAIRS,
    sm70_w4a16_ext,
    sm70_moe_w4a16_supported,
    try_launch_sm70_w4a16_moe,
    warmup_sm70_w4a16_ext,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=100, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _cuda_capability():
    if not torch.cuda.is_available():
        return None
    try:
        return tuple(torch.cuda.get_device_capability())
    except Exception:
        return None


def _make_inputs(
    num_experts,
    n_out,
    k_in,
    group_size,
    num_rows,
    top_k,
    *,
    seed=0,
    weight_dtype=torch.float32,
    expert_ids=None,
    zero_points=None,
):
    """Build one W4A16 invocation's tensors plus a zero-point spec.

    `zero_points` is an optional `[E, N, G]` int tensor of per-column and
    per-group zero-point nibbles; it gets packed the way the kernel reads it
    (even n in bits [0:3], odd n in bits [4:7] of `B_zp[e, n // 2, g]`).
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    A = torch.randn(
        num_rows, k_in, generator=gen, device="cuda", dtype=torch.float16
    )
    num_groups = (k_in + group_size - 1) // group_size
    nib = torch.randint(
        0,
        16,
        (num_experts, n_out, k_in),
        generator=gen,
        device="cuda",
        dtype=torch.int32,
    )
    # Even k in bits [0:3], odd k in bits [4:7] of each packed byte.
    B = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).to(torch.uint8).contiguous()
    B_scale = (
        torch.rand(
            num_experts, n_out, num_groups, generator=gen, device="cuda"
        )
        * 0.05
        + 0.01
    ).to(torch.float16)
    B_zp = None
    if zero_points is not None:
        even = zero_points[:, 0::2, :]
        odd = zero_points[:, 1::2, :]
        if n_out % 2 == 1:
            odd = torch.nn.functional.pad(odd, (0, 0, 0, 1))
        B_zp = (even | (odd << 4)).to(torch.uint8).contiguous()
    if expert_ids is None:
        ids = torch.randint(
            0,
            num_experts,
            (num_rows * top_k,),
            generator=gen,
            device="cuda",
            dtype=torch.int32,
        )
    else:
        ids = torch.tensor(expert_ids, device="cuda", dtype=torch.int32)
    weights = (
        torch.rand(num_rows * top_k, generator=gen, device="cuda") * 0.5 + 0.1
    ).to(weight_dtype)
    return A, B, B_scale, B_zp, ids, weights


def _launch(
    A,
    B,
    C,
    B_scale,
    B_zp,
    topk_weights,
    topk_ids,
    group_size,
    top_k,
    mul_routed_weight,
):
    launched = try_launch_sm70_w4a16_moe(
        A,
        B,
        C,
        B_scale,
        B_zp,
        topk_weights,
        topk_ids,
        group_size=group_size,
        top_k=top_k,
        mul_routed_weight=mul_routed_weight,
        use_int4_w4a16=True,
        use_int8_w8a16=False,
        block_shape=[16, group_size],
        compute_type=torch.float16,
    )
    torch.cuda.synchronize()
    return launched


def _reference_output(
    A,
    B,
    B_scale,
    B_zp,
    topk_ids,
    topk_weights,
    num_experts,
    n_out,
    k_in,
    group_size,
    top_k,
    mul_routed_weight,
):
    """Unpack int4 weights into fp16 exactly like the kernel, then dot in fp32.

    Dequantization is `(nibble - zp) * scale` in fp32 rounded to fp16,
    matching the kernel's `__half2float(__float2half_rn(...))`; out-of-range
    experts get an exactly zeroed row.
    """
    k_idx = torch.arange(k_in, device=A.device)
    n_idx = torch.arange(n_out, device=A.device)
    g_idx = k_idx // group_size
    packed = B.to(torch.int32)[:, :, k_idx // 2]
    nib = (packed >> ((k_idx % 2) * 4)) & 0xF
    if B_zp is not None:
        gathered = B_zp.to(torch.int32)[:, n_idx // 2, :][:, :, g_idx]
        zp = (gathered >> ((n_idx % 2) * 4).unsqueeze(-1)) & 0xF
        zp = zp.to(torch.float32)
    else:
        zp = torch.full((num_experts, n_out, k_in), 8.0, device=A.device)
    scale = B_scale.to(torch.float32)[:, :, g_idx]
    dequant = ((nib.to(torch.float32) - zp) * scale).to(torch.float16)
    dequant = dequant.to(torch.float32)
    A32 = A.to(torch.float32)
    out = torch.empty(
        topk_ids.numel(), n_out, device=A.device, dtype=torch.float16
    )
    for p in range(topk_ids.numel()):
        expert = int(topk_ids[p])
        if expert < 0 or expert >= num_experts:
            out[p].zero_()
            continue
        row = A32[p // top_k] @ dequant[expert].t()
        if mul_routed_weight:
            row = row * topk_weights[p].float()
        out[p] = row.to(torch.float16)
    return out


@unittest.skipUnless(
    _cuda_capability() == (7, 0),
    "SM70 fast path requires a Tesla V100 (compute capability 7.0)",
)
class TestSm70MoeW4A16Decode(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not warmup_sm70_w4a16_ext():
            raise unittest.SkipTest(
                "the SM70 CUDA extension could not be built in this environment"
            )
        assert sm70_w4a16_ext() is not None

    def _assert_matches(self, out, ref, label):
        self.assertTrue(
            torch.isfinite(out).all().item(),
            f"{label}: output contains non-finite values",
        )
        ref32 = ref.float()
        err = (out.float() - ref32).abs()
        tol = 1e-2 + 1e-2 * ref32.abs()
        bad = int((err > tol).sum().item())
        self.assertEqual(
            bad,
            0,
            f"{label}: {bad}/{ref32.numel()} entries differ from the "
            "torch reference beyond fp16 tolerance",
        )

    def test_gate_accepts_valid_and_rejects_unsupported(self):
        A, B, B_scale, B_zp, ids, weights = _make_inputs(
            1, 8, 32, 32, 1, 1, seed=101
        )
        C = torch.empty(1, 8, device="cuda", dtype=torch.float16)
        base = dict(
            group_size=32,
            top_k=1,
            mul_routed_weight=False,
            use_int4_w4a16=True,
            use_int8_w8a16=False,
            block_shape=[16, 32],
            compute_type=torch.float16,
        )

        def supported(**overrides):
            kwargs = dict(base)
            kwargs.update(overrides)
            return sm70_moe_w4a16_supported(
                A, B, C, B_scale, B_zp, weights, ids, **kwargs
            )

        self.assertTrue(supported())
        # Shared Triton int8 branch.
        self.assertFalse(supported(use_int8_w8a16=True))
        # c_sorted changes the C row mapping.
        self.assertFalse(supported(c_sorted=True))
        # group_size must agree with block_shape[1].
        self.assertFalse(supported(block_shape=[16, 64]))
        # K must be a multiple of 32.
        A_odd = torch.randn(1, 33, device="cuda", dtype=torch.float16)
        B_odd = torch.empty(1, 8, 16, device="cuda", dtype=torch.uint8)
        self.assertFalse(
            sm70_moe_w4a16_supported(
                A_odd, B_odd, C, B_scale, B_zp, weights, ids, **base
            )
        )
        # More pairs than the fast path covers must fall back to Triton.
        big_ids = torch.zeros(
            SM70_W4A16_MAX_PAIRS + 1, device="cuda", dtype=torch.int32
        )
        big_a = torch.randn(
            SM70_W4A16_MAX_PAIRS + 1, 32, device="cuda", dtype=torch.float16
        )
        big_weights = weights.new_zeros(SM70_W4A16_MAX_PAIRS + 1)
        self.assertFalse(
            sm70_moe_w4a16_supported(
                big_a, B, C, B_scale, B_zp, big_weights, big_ids, **base
            )
        )

    def test_k512_down_projection_matches_reference(self):
        E, N, K, G, M, top_k = 4, 1024, 512, 128, 1, 2
        A, B, B_scale, B_zp, ids, weights = _make_inputs(
            E, N, K, G, M, top_k, seed=1
        )
        self.assertIsNone(B_zp)
        C = torch.full(
            (M * top_k, N), float("nan"), device="cuda", dtype=torch.float16
        )
        launched = _launch(
            A, B, C, B_scale, None, weights, ids, G, top_k, mul_routed_weight=True
        )
        self.assertTrue(launched, "fast path refused the K=512 down projection")
        ref = _reference_output(
            A, B, B_scale, None, ids, weights, E, N, K, G, top_k, True
        )
        self._assert_matches(
            C, ref, "K=512 down projection, mul_routed_weight=True, fp32 weights"
        )

    def test_k2048_gate_up_mixed_experts_bf16_weights(self):
        E, N, K, G, M, top_k = 4, 1024, 2048, 128, 2, 4
        # -1, 4 (== E) and 5 are all out of range and must produce zeroed rows.
        expert_ids = [2, -1, 3, 4, 0, 1, 5, 2]
        A, B, B_scale, B_zp, ids, weights = _make_inputs(
            E,
            N,
            K,
            G,
            M,
            top_k,
            seed=2,
            weight_dtype=torch.bfloat16,
            expert_ids=expert_ids,
        )
        C = torch.full(
            (M * top_k, N), float("nan"), device="cuda", dtype=torch.float16
        )
        launched = _launch(
            A, B, C, B_scale, None, weights, ids, G, top_k, mul_routed_weight=True
        )
        self.assertTrue(launched, "fast path refused the K=2048 gate/up invocation")
        ref = _reference_output(
            A, B, B_scale, None, ids, weights, E, N, K, G, top_k, True
        )
        for p in (1, 3, 6):
            self.assertTrue(
                torch.equal(C[p], torch.zeros_like(C[p])),
                f"pair {p} (expert {expert_ids[p]}) must write an exactly zeroed row",
            )
        valid = torch.tensor([0, 2, 4, 5, 7], device="cuda")
        self._assert_matches(
            C[valid], ref[valid], "K=2048 gate/up, bf16 weights, mixed experts"
        )

    def test_atypical_k_default_zero_point(self):
        # K=352 leaves a 96-element trailing group; N=101 leaves the last
        # n-tile partially empty; B_zp=None exercises the Triton zp=8 default.
        E, N, K, G, M, top_k = 3, 101, 352, 128, 2, 2
        A, B, B_scale, B_zp, ids, weights = _make_inputs(
            E, N, K, G, M, top_k, seed=3
        )
        C = torch.full(
            (M * top_k, N), float("nan"), device="cuda", dtype=torch.float16
        )
        launched = _launch(
            A, B, C, B_scale, None, weights, ids, G, top_k, mul_routed_weight=False
        )
        self.assertTrue(launched, "fast path refused the atypical K=352 invocation")
        ref = _reference_output(
            A, B, B_scale, None, ids, weights, E, N, K, G, top_k, False
        )
        self._assert_matches(C, ref, "K=352 partial group, N=101, default zero point")

    def test_asymmetric_zero_point_and_weight_toggle(self):
        E, N, K, G, M, top_k = 3, 256, 512, 64, 2, 2
        gen = torch.Generator(device="cuda").manual_seed(4)
        zp_nib = torch.randint(
            0, 16, (E, N, G), generator=gen, device="cuda", dtype=torch.int32
        )
        # Force edge values and even/odd asymmetry: a dropped (n % 2) * 4 shift
        # or a spurious +1 bias on the zero point turns these rows red.
        zp_nib[:, 0, :] = 0
        zp_nib[:, 1, :] = 15
        zp_nib[:, 2, :] = 15
        zp_nib[:, 3, :] = 0
        A, B, B_scale, B_zp, ids, weights = _make_inputs(
            E,
            N,
            K,
            G,
            M,
            top_k,
            seed=5,
            weight_dtype=torch.float16,
            zero_points=zp_nib,
        )
        self.assertIsNotNone(B_zp)
        C = torch.full(
            (M * top_k, N), float("nan"), device="cuda", dtype=torch.float16
        )
        launched = _launch(
            A, B, C, B_scale, B_zp, weights, ids, G, top_k, mul_routed_weight=True
        )
        self.assertTrue(
            launched,
            "fast path refused the asymmetric zero-point invocation",
        )
        ref = _reference_output(
            A, B, B_scale, B_zp, ids, weights, E, N, K, G, top_k, True
        )
        self._assert_matches(
            C, ref, "asymmetric zero points, mul_routed_weight=True, fp16 weights"
        )
        # Same inputs, weight multiplication off.
        C2 = torch.full(
            (M * top_k, N), float("nan"), device="cuda", dtype=torch.float16
        )
        launched = _launch(
            A, B, C2, B_scale, B_zp, weights, ids, G, top_k, mul_routed_weight=False
        )
        self.assertTrue(launched, "fast path refused the no-weight invocation")
        ref2 = _reference_output(
            A, B, B_scale, B_zp, ids, weights, E, N, K, G, top_k, False
        )
        self._assert_matches(
            C2, ref2, "asymmetric zero points, mul_routed_weight=False"
        )

    def test_cuda_graph_capture_and_replay(self):
        E, N, K, G, M, top_k = 2, 512, 512, 128, 2, 2
        A, B, B_scale, B_zp, ids, weights = _make_inputs(
            E, N, K, G, M, top_k, seed=6
        )
        C = torch.full(
            (M * top_k, N), float("nan"), device="cuda", dtype=torch.float16
        )
        # One uncaptured launch first so nothing is compiled inside the capture.
        first_launch = _launch(
            A,
            B,
            C,
            B_scale,
            B_zp,
            weights,
            ids,
            G,
            top_k,
            mul_routed_weight=True,
        )
        self.assertTrue(
            first_launch,
            "an uncaptured warmup launch must be served by the fast path",
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launched = try_launch_sm70_w4a16_moe(
                A,
                B,
                C,
                B_scale,
                B_zp,
                weights,
                ids,
                group_size=G,
                top_k=top_k,
                mul_routed_weight=True,
                use_int4_w4a16=True,
                use_int8_w8a16=False,
                block_shape=[16, G],
                compute_type=torch.float16,
            )
        self.assertTrue(
            launched,
            "the fast path must serve the launch during CUDA graph capture",
        )
        graph.replay()
        torch.cuda.synchronize()
        ref = _reference_output(
            A, B, B_scale, B_zp, ids, weights, E, N, K, G, top_k, True
        )
        self._assert_matches(C, ref, "CUDA graph replay with unchanged inputs")
        # Mutate the activations in place: a replay must recompute, not reuse.
        A2 = torch.randn_like(A)
        A.copy_(A2)
        graph.replay()
        torch.cuda.synchronize()
        ref2 = _reference_output(
            A2, B, B_scale, B_zp, ids, weights, E, N, K, G, top_k, True
        )
        self._assert_matches(C, ref2, "CUDA graph replay after in-place input change")


if __name__ == "__main__":
    unittest.main()
