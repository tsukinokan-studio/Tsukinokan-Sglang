# SPDX-License-Identifier: Apache-2.0
"""Volta paged MQA tiling, short-row elision and changing graph inputs."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (7, 0),
    "Requires CUDA SM70",
)
class TestSM70MQADecode(CustomTestCase):
    def test_mixed_lengths_graph_replay(self):
        from sglang.srt.layers.attention.qsa.triton_sm70_mqa import triton_qsa_mqa_decode

        # At eight rows, 8192 is the first grid-stride boundary for D=128.
        width = 16517
        heads, dim, page_size = 4, 128, 16
        gen = torch.Generator(device="cuda").manual_seed(253)
        opts = {"device": "cuda", "dtype": torch.float16, "generator": gen}
        q = torch.randn(8, heads, dim, **opts)
        cache = torch.randn(131, page_size, 1, dim, **opts)
        table = torch.randint(
            -1, 132, (8, 1029), device="cuda", dtype=torch.int64, generator=gen
        )
        lengths = torch.tensor(
            [0, 1, 31, 32, 512, 513, 8193, width], device="cuda", dtype=torch.int32
        )

        def run(threshold):
            return triton_qsa_mqa_decode(
                q, cache, table, lengths, width, min_scored_len=threshold
            )

        def verify(out, threshold):
            for i, length in enumerate(lengths.tolist()):
                if threshold and length <= threshold:
                    continue
                end = min(length, table.shape[1] * page_size)
                pos = torch.arange(end, device="cuda")
                pages = table[i, pos // page_size].clamp(0, cache.shape[0] - 1)
                keys = cache[pages, pos % page_size, 0]
                ref = (q[i].float() @ keys.float().T).relu().sum(0) / dim**0.5
                torch.testing.assert_close(out[i, :end], ref, atol=2e-5, rtol=2e-5)
                if not threshold:
                    self.assertTrue(torch.isneginf(out[i, end:]).all().item())

        verify(run(0), 0)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(512)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run(512)
        for _ in range(2):
            lengths.copy_(lengths.flip(0))
            q.neg_()
            graph.replay()
            verify(output, 512)


if __name__ == "__main__":
    unittest.main()
