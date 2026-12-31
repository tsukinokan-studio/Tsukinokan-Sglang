"""CUDA graph and FP32 epilogue checks for the dense SM70 NVFP4 prefill path."""

import unittest

import torch
from sglang.kernels.ops.quantization.tsuki_sm70_marlin_gemm import (
    tsuki_sm70_marlin_nvfp4_gemm,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0),
    "requires SM70",
)
class TestSm70Nvfp4Prefill(CustomTestCase):
    def test_high_amplitude_global_scale_and_replay(self):
        # The unscaled sum exceeds fp16 range. Keep the scale on the GPU and
        # change it after capture to catch both early casts and stale scalars.
        n, k = 256, 2048
        weight = torch.full((n, k // 8), 0x77777777, dtype=torch.int32, device="cuda")
        scale = torch.full((n, k // 16), 0x7E, dtype=torch.uint8, device="cuda")
        alpha = torch.tensor([1.0 / 2048], device="cuda")
        a = torch.full((129, k), 0.5, device="cuda", dtype=torch.float16)

        def gemm():
            return tsuki_sm70_marlin_nvfp4_gemm(a, weight, scale, alpha)

        self.assertTrue(torch.all(gemm() == 1344).item())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = gemm()
        alpha.mul_(0.5)
        a.neg_()
        graph.replay()
        self.assertTrue(torch.all(out == -672).item())

    def test_packed_order_and_column_tiles(self):
        # More than one 160 MiB work tile. Check the transition and final
        # columns without constructing a second full dequantized weight.
        m, n, k = 128, 10368, 8192
        rng = torch.Generator(device="cuda").manual_seed(343)
        a = torch.randn(m, k, dtype=torch.float16, device="cuda", generator=rng)
        weight = torch.randint(
            -(2**31), 2**31, (n, k // 8), device="cuda", dtype=torch.int32, generator=rng
        )
        scales = torch.randint(
            1, 126, (n, k // 16), device="cuda", dtype=torch.uint8, generator=rng
        )
        alpha = torch.tensor([0.000891234], device="cuda")
        output = tsuki_sm70_marlin_nvfp4_gemm(a, weight, scales, alpha)
        codes = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device="cuda",
        )
        boundary = (160 << 20) // (2 * k + 4 * m) // 128 * 128
        cols = [0, 1, boundary - 1, boundary, n - 1]
        shifts = torch.arange(8, device="cuda") * 4
        unpacked = codes[(weight[cols, :, None] >> shifts) & 15]
        s = scales[cols].view(torch.float8_e4m3fn).float()
        b = (unpacked.reshape(len(cols), -1, 16) * s[..., None]).reshape(len(cols), k)
        expected = ((a.float() @ b.T) * alpha).half()
        torch.testing.assert_close(output[:, cols], expected, rtol=2e-3, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
