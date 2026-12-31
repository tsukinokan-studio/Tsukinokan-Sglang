"""CPU-only regression checks for the SM70 host all-reduce dispatch policy."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce as car
import sglang.srt.distributed.device_communicators.custom_all_reduce_utils as ar_utils
import sglang.srt.distributed.device_communicators.tsuki_sm70_host_allreduce as host_ar
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSm70HostAllreducePolicy(unittest.TestCase):
    def test_configurable_crossover(self):
        env = "SGLANG_TSUKI_SM70_HOST_AR_MAX_BYTES"
        with patch.dict(os.environ):
            os.environ.pop(env, None)
            self.assertEqual(host_ar.tsuki_sm70_host_ar_max_bytes(), 16384)
            for value, expected in (
                ("32768", 32768), ("262144", 262144), ("16", 16),
                ("17", 16384), ("0", 16384), ("262160", 16384),
                ("not-an-int", 16384),
            ):
                os.environ[env] = value
                with self.subTest(value=value):
                    self.assertEqual(host_ar.tsuki_sm70_host_ar_max_bytes(), expected)

    def test_consensus_rejects_one_failed_rank(self):
        group = object()

        def simulated_reduce(flag, *, op, group):
            self.assertEqual(op, car.dist.ReduceOp.MIN)
            flag.fill_(0)

        with patch.object(car.dist, "all_reduce", side_effect=simulated_reduce):
            self.assertFalse(car.CustomAllreduce._tsuki_consensus_active(group, True))

    def test_consensus_accepts_all_ranks(self):
        with patch.object(car.dist, "all_reduce") as reduce:
            self.assertTrue(car.CustomAllreduce._tsuki_consensus_active(object(), True))
            self.assertEqual(reduce.call_args.kwargs["op"], car.dist.ReduceOp.MIN)

    def test_preflight_rejects_before_constructor(self):
        comm = object.__new__(car.CustomAllreduce)
        comm.disabled = True
        comm._ptr = 0
        comm._tsuki_host_ar = None
        comm.use_amd_deterministic_impl = False
        with (
            patch.object(car, "_is_cuda", True),
            patch.object(comm, "_tsuki_host_ar_eligible_group", return_value=False),
            patch.object(comm, "_tsuki_consensus_active", return_value=False),
            patch.object(host_ar, "TsukiSm70HostAllreduce") as constructor,
        ):
            comm._tsuki_init_host_ar(object(), torch.device("cuda", 0))
            constructor.assert_not_called()
            self.assertIsNone(comm._tsuki_host_ar)

    def test_host_dispatch_respects_cap_and_disable(self):
        comm = object.__new__(car.CustomAllreduce)
        comm.disabled = False
        comm._ptr = 0
        close = Mock()
        comm._tsuki_host_ar = SimpleNamespace(
            max_bytes=16384, device=torch.device("cpu"), close=close
        )
        self.assertTrue(comm.should_custom_ar(torch.empty(8192, dtype=torch.float16)))
        self.assertFalse(comm.should_custom_ar(torch.empty(8200, dtype=torch.float16)))
        self.assertFalse(comm.should_custom_ar(torch.empty(8192, dtype=torch.float32)))
        self.assertFalse(comm.should_custom_ar(torch.empty(7, dtype=torch.float16)))
        comm.disabled = True
        self.assertFalse(comm.should_custom_ar(torch.empty(8192, dtype=torch.float16)))
        comm.close()
        close.assert_called_once_with()

    def test_peer_rejection_prevents_legacy_dispatch(self):
        cpu_group = object()
        for results, expected in (([0], None), ([1, 0], None), ([1, 1], True)):
            votes = iter(results)

            def reduce_vote(flag, *, op, group):
                self.assertIs(group, cpu_group)
                self.assertEqual(op, car.dist.ReduceOp.MIN)
                self.assertEqual(flag.item(), 1)
                flag.fill_(next(votes))

            with (
                self.subTest(results=results),
                patch.object(ar_utils, "_is_cuda", True),
                patch.object(ar_utils, "_is_hip", False),
                patch.object(car.dist, "get_backend", return_value="gloo"),
                patch.object(car.dist, "get_rank", return_value=0),
                patch.object(car.dist, "get_world_size", return_value=4),
                patch.object(car.dist, "all_reduce", side_effect=reduce_vote),
                patch.object(ar_utils, "in_the_same_node_as", return_value=[True] * 4),
                patch.object(
                    ar_utils, "gather_physical_device_ids", return_value=list(range(4))
                ),
                patch.object(ar_utils, "is_full_nvlink", return_value=True),
                patch.object(ar_utils, "can_p2p", return_value=True) as p2p,
            ):
                self.assertIs(
                    ar_utils.can_use_custom_all_reduce_with_nvlink(
                        cpu_group, torch.device("cuda", 0), [4], "CustomAllreduce"
                    ),
                    expected,
                )
                self.assertEqual(p2p.call_count, results[0])
                self.assertEqual(list(votes), [])


if __name__ == "__main__":
    unittest.main()
