"""Check SM70 GDN column tilings against each other on the same sequence."""

import unittest

import torch
from sglang.kernels.ops.linear import tsuki_sm70_gdn_chunk_prefill as gdn
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0),
    "requires V100",
)
class TestSm70GdnPrefill(CustomTestCase):
    def test_single_sequence_matches_packed_batch(self):
        self.assertTrue(gdn.warmup_tsuki_sm70_gdn_chunk_prefill())
        rng = torch.Generator(device="cuda").manual_seed(412)
        length = 65
        inputs = [
            torch.randn(
                1, length, h, 128, generator=rng, device="cuda", dtype=torch.float16
            )
            * 0.02
            for h in (4, 4, 8)
        ]
        inputs += [
            -torch.rand(1, length, 8, generator=rng, device="cuda"),
            torch.rand(1, length, 8, generator=rng, device="cuda"),
        ]
        initial = torch.randn(1, 8, 128, 128, generator=rng, device="cuda") * 0.1

        def run(count, norm):
            packed = [torch.cat([x] * count, dim=1) for x in inputs]
            state = initial.repeat(count, 1, 1, 1)
            kwargs = {
                "initial_state": state,
                "initial_state_indices": torch.arange(
                    count, device="cuda", dtype=torch.int32
                ),
                "cu_seqlens": torch.arange(count + 1, device="cuda", dtype=torch.int32)
                * length,
                "use_qk_l2norm_in_kernel": norm,
                "inplace_update": True,
            }
            self.assertTrue(
                gdn.tsuki_sm70_gdn_chunk_prefill_supported(*packed, **kwargs)
            )
            output, _ = gdn.tsuki_sm70_gdn_chunk_prefill(*packed, **kwargs)
            self.assertTrue(torch.isfinite(output).all().item())
            self.assertTrue(torch.isfinite(state).all().item())
            self.assertFalse(torch.equal(initial, state[:1]))
            return output, state

        for norm in (False, True):
            output, state = run(1, norm)
            # Eight local value heads select COLS=1, 2, 4 for 1, 2, 3 sequences.
            for count in (2, 3):
                with self.subTest(norm=norm, count=count):
                    batch_output, batch_state = run(count, norm)
                    self.assertTrue(
                        torch.equal(batch_output, output.repeat(1, count, 1, 1))
                    )
                    self.assertTrue(
                        torch.equal(batch_state, state.repeat(count, 1, 1, 1))
                    )


if __name__ == "__main__":
    unittest.main()
