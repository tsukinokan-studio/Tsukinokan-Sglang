"""CPU regression tests for the pre-SM75 MoE alignment fallback."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    _moe_align_block_size_pre_sm75,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSM70MoEAlignment(CustomTestCase):
    @staticmethod
    def _align(routes):
        topk_ids = torch.tensor(routes, dtype=torch.int32, device="cpu")
        # Two experts plus the inactive bucket, with two routes per block.
        sorted_ids = topk_ids.new_full((8,), -1)
        expert_ids = topk_ids.new_empty((4,))
        total = topk_ids.new_full((1,), -1)
        starts = topk_ids.new_full((4,), -1)
        _moe_align_block_size_pre_sm75(
            topk_ids,
            3,
            2,
            sorted_ids,
            expert_ids,
            total,
            starts,
            ignore_invalid_expert=True,
        )
        count = total.item()
        blocks = expert_ids[: count // 2].tolist()
        return sorted_ids.tolist(), blocks, count, starts.tolist()

    def test_mixed_routes_preserve_original_indices(self):
        """Dropping inactive routes must not renumber the flattened top-k slots."""
        ids, experts, total, starts = self._align([[-1, 1], [0, 1]])
        self.assertEqual(total, 4)
        self.assertEqual(experts, [0, 1])
        self.assertEqual(starts, [0, 0, 2, 4])
        self.assertEqual(ids[:total], [2, 4, 1, 3])  # 4 is the padding sentinel.

    def test_all_invalid_routes(self):
        """An empty local partition publishes no blocks and only padding."""
        ids, experts, total, starts = self._align([[-1, -1], [-1, -1]])
        self.assertEqual(total, 0)
        self.assertEqual(experts, [])
        self.assertEqual(starts, [0, 0, 0, 0])
        self.assertEqual(ids, [4] * 8)


if __name__ == "__main__":
    unittest.main()
