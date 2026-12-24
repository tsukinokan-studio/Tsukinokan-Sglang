"""CPU-only regression checks for the SM70 host all-reduce dispatch policy."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce as car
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
        comm._tsuki_host_ar = SimpleNamespace(max_bytes=16384, device=torch.device("cpu"))
        self.assertTrue(comm.should_custom_ar(torch.empty(8192, dtype=torch.float16)))
        self.assertFalse(comm.should_custom_ar(torch.empty(8200, dtype=torch.float16)))
        self.assertFalse(comm.should_custom_ar(torch.empty(8192, dtype=torch.float32)))
        self.assertFalse(comm.should_custom_ar(torch.empty(7, dtype=torch.float16)))
        comm.disabled = True
        self.assertFalse(comm.should_custom_ar(torch.empty(8192, dtype=torch.float16)))


if __name__ == "__main__":
    unittest.main()
