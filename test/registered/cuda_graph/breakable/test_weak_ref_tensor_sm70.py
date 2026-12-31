"""SM70 weak_ref_tensor: offset views, empty tensors, CUDA Graph replay."""

import sys
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestWeakRefTensorSM70(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 0):
            raise unittest.SkipTest("CUDA SM70 (7, 0) required")
        from sglang.srt.model_executor.runner_backend_utils.weak_ref_tensor import (
            weak_ref_tensor,
        )

        cls.weak_ref_tensor = staticmethod(weak_ref_tensor)

    def _check(self, alias, source):
        self.assertIsInstance(alias, torch.Tensor)
        self.assertIsNot(alias, source)
        self.assertEqual(alias.shape, source.shape)
        self.assertEqual(alias.stride(), source.stride())
        self.assertEqual(alias.dtype, source.dtype)
        self.assertEqual(alias.device, source.device)
        if source.numel():
            self.assertEqual(alias.data_ptr(), source.data_ptr())
        torch.testing.assert_close(alias, source)

    def test_offset_noncontiguous_empty_and_alive(self):
        base = torch.arange(25, device="cuda", dtype=torch.float32).reshape(5, 5)
        view = base[1:4, 2:5]
        before = sys.getrefcount(view)
        alias = self.weak_ref_tensor(view)
        self.assertEqual(sys.getrefcount(view), before)
        self._check(alias, view)
        self.assertEqual(alias.storage_offset(), 0)  # offset folded into data_ptr
        alias[0, 0] = 777.0
        torch.cuda.synchronize()
        self.assertEqual(base[1, 2].item(), 777.0)
        base[3, 4] = 888.0
        torch.cuda.synchronize()
        self.assertEqual(alias[2, 2].item(), 888.0)
        del alias
        base.add_(1.0)
        torch.cuda.synchronize()
        self.assertEqual((base[1, 2].item(), base[3, 4].item()), (778.0, 889.0))
        empty = torch.empty((0, 4), device="cuda", dtype=torch.float32)
        self._check(self.weak_ref_tensor(empty), empty)
        empty_view = base[3:3, :]
        self._check(self.weak_ref_tensor(empty_view), empty_view)

    def test_cuda_graph_replay_uses_live_storage(self):
        base = torch.arange(36, device="cuda", dtype=torch.float32).reshape(6, 6)
        view = base[1:5, 2:6]
        out = torch.empty_like(view)
        alias_view = self.weak_ref_tensor(view)
        alias_out = self.weak_ref_tensor(out)
        for _ in range(3):
            alias_out.copy_(alias_view).add_(1.0)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.cuda.graph(graph):
            alias_out.copy_(alias_view).add_(1.0)
        torch.cuda.synchronize()
        view.fill_(20.0)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.full_like(out, 21.0))
        base[2, 3] = 99.0
        graph.replay()
        torch.cuda.synchronize()
        expected = torch.full_like(out, 21.0)
        expected[1, 1] = 100.0
        torch.testing.assert_close(out, expected)
        del alias_view, alias_out
        torch.cuda.synchronize()
        self.assertEqual(out[1, 1].item(), 100.0)


if __name__ == "__main__":
    unittest.main()
