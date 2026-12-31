"""SM70 MQA prefill must see causal tokens across an arbitrary cache gather."""

import unittest
import warnings
from unittest.mock import patch

import torch
from sglang.kernels.ops.attention.extend_attention import sm70_mqa_prefill
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSm70MqaPrefill(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "CUDA")
    def test_qsa_partial_last_chunk(self):
        from sglang.srt.layers.attention.qsa import tsuki_sm70_qsa_prefill as qsa

        rng = torch.Generator(device="cuda").manual_seed(47)
        opts = dict(device="cuda", dtype=torch.float16, generator=rng)
        q = torch.randn(47, 4, 128, **opts)
        k = torch.randn(64, 1, 128, **opts)
        starts = torch.arange(47, device="cuda")
        args = q, k, starts, starts + 17
        score = qsa.tsuki_sm70_qsa_indexer_prefill_cublas
        expected = score(*args)
        with patch.object(qsa, "_tsuki_prefill_chunk_rows", return_value=16):
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="An output .* was resized.*")
                actual = score(*args)
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)

    def test_window_and_causal_alignment(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = torch.Generator(device=device).manual_seed(825)
        scale = 3.87 / 128

        def rand(*shape):
            return torch.randn(*shape, device=device, dtype=torch.float16, generator=rng)

        for prefix, length, window in (
            (0, 128, -1),
            (0, 129, 127),
            (11, 137, -1),
            (127, 128, 127),
            (2047, 314, 2047),
            (0, 4096, 2047),
            (0, 5061, 2047),
            (4099, 962, -1),
            (0, 5120, -1),
            (2047, 2049, 2047),
            (131, 2153, 127),
        ):
            with self.subTest(prefix=prefix, length=length, window=window):
                q = rand(length, 4, 128)
                k, v = rand(length, 1, 128), rand(length, 1, 128)
                kb, vb = rand(2 * prefix, 1, 128), rand(2 * prefix, 1, 128)
                idx = torch.randperm(2 * prefix, generator=rng, device=device)[:prefix]
                output = torch.empty_like(q)
                sm70_mqa_prefill(
                    q, k, v, output, kb, vb, idx, scale=scale, sliding_window_size=window
                )
                keys = torch.cat([kb[idx, 0], k[:, 0]]).float()
                values = torch.cat([vb[idx, 0], v[:, 0]]).float()
                # Independent row slices expose off-by-one errors at both ends.
                rows = {0, 1, length // 2, length - 1}
                for boundary in range(512, length, 512):
                    rows.update((boundary - 1, boundary))
                for row in sorted(rows):
                    stop = prefix + row + 1
                    start = max(0, stop - 1 - window) if window > 0 else 0
                    scores = q[row].float() @ keys[start:stop].T
                    ref = (scores * scale).softmax(-1) @ values[start:stop]
                    torch.testing.assert_close(
                        output[row].float(), ref, atol=1e-3, rtol=5e-3
                    )


if __name__ == "__main__":
    unittest.main()
