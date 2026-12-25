# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Lossless tuple-verify Mamba budget solver must not collapse marginal budgets.

Regression guard: when ``_linear_lossless_verify_enabled()`` is True, solving
first with the pessimistic full-state snapshot cost (D * per_req) and only
refunding ``capped_reqs`` collapses ``max_mamba_cache_size`` below ``ratio``
for ``mamba_budget`` in ``5..13x per_req`` (with D=4, ratio=4), falsely
aborting startup with ``max_mamba_cache_size <= 0`` or ``max_num_reqs=0``.
This test turns red if that pessimistic collapse returns, if surplus budget
above ``max_running_requests`` stops being preserved for the KV pool, or if
the hybrid state-cache error messages drop diagnostic fields.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MIB = 1 << 20
GIB = 1 << 30
PER_REQ_BYTES = 100 * MIB
TUPLE_ROW_BYTES = 4 * MIB
DRAFT_TOKENS = 4
MAMBA_RATIO = 4
MAX_REQS = 4
MAMBA_FULL_MEMORY_RATIO = 0.5


def _make_configurator():
    cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    cfg.pp_size = 1
    cfg.attn_dp_size = 1
    cfg.allocate_intermediate_ssm = True
    cfg.extra_mamba_cache_bytes_per_req = 0
    cfg.extra_mamba_cache_bytes_per_request_row = 0
    cfg.post_capture_mamba_active = False
    cfg.post_capture_kv_active = False
    cfg.hybrid_gdn_config = object()
    cfg.hybrid_kda_config = None
    cfg.spec_algorithm = SimpleNamespace(is_none=lambda: False)
    cfg.model_config = SimpleNamespace(context_len=16384)
    cfg.mambaish_config = SimpleNamespace(
        mamba2_cache_params=SimpleNamespace(
            layers=[0],
            mamba_cache_per_req=PER_REQ_BYTES,
        )
    )
    return cfg


def _run_budget_solve(mamba_budget_multiplier: float, *, max_reqs: int = MAX_REQS):
    cfg = _make_configurator()
    # mamba_budget = total_rest_memory * r / (1 + r)
    mamba_budget_gb = (mamba_budget_multiplier * PER_REQ_BYTES) / GIB
    total_rest_memory = (
        mamba_budget_gb * (1 + MAMBA_FULL_MEMORY_RATIO) / MAMBA_FULL_MEMORY_RATIO
    )
    schedule = SimpleNamespace(
        max_mamba_cache_size=None,
        max_running_requests=max_reqs,
        mamba_full_memory_ratio=MAMBA_FULL_MEMORY_RATIO,
        disable_overlap_schedule=True,
    )
    memory = SimpleNamespace(disable_radix_cache=False, enable_unified_memory=False)
    exec_cfg = SimpleNamespace(
        mamba=SimpleNamespace(
            decode_state_free_radix=False,
            enable_linear_replayssm_spec=False,
            enable_mamba_extra_buffer=False,
        )
    )
    disagg = SimpleNamespace(disaggregation_mode="null", enable_pd_role_switch=False)
    spec = SimpleNamespace(speculative_num_draft_tokens=DRAFT_TOKENS)

    def _override(_reason, **kwargs):
        for key, value in kwargs.items():
            setattr(schedule, key, value)

    context = SimpleNamespace(override=_override)
    with (
        patch.object(kcc, "get_schedule", return_value=schedule),
        patch.object(kcc, "get_memory", return_value=memory),
        patch.object(kcc, "get_exec", return_value=exec_cfg),
        patch.object(kcc, "get_disagg", return_value=disagg),
        patch.object(kcc, "get_spec", return_value=spec),
        patch.object(kcc, "get_context", return_value=context),
        patch.object(
            kcc, "max_speculative_num_draft_tokens", return_value=DRAFT_TOKENS
        ),
        patch.object(kcc, "_pd_prefill_skips_mamba_spec_state", return_value=False),
        patch.object(kcc.KVCacheConfigurator, "fused_entry_bytes", return_value=None),
        patch.object(
            kcc.KVCacheConfigurator, "_replayssm_spec_model", return_value=False
        ),
        patch.object(
            kcc.KVCacheConfigurator, "_mamba2_replayssm_spec", return_value=False
        ),
        patch.object(
            kcc.KVCacheConfigurator, "_req_pool_pre_alloc_size", return_value=0
        ),
        patch.object(
            kcc.KVCacheConfigurator,
            "_calculate_mamba_ratio",
            return_value=MAMBA_RATIO,
        ),
        patch.object(
            kcc.KVCacheConfigurator,
            "_linear_lossless_verify_enabled",
            return_value=True,
        ),
        patch.object(
            kcc.KVCacheConfigurator,
            "_spec_intermediate_bytes",
            side_effect=lambda rows, _per_req, _scale: rows * TUPLE_ROW_BYTES,
        ),
    ):
        cfg._handle_max_mamba_cache(total_rest_memory)
        resolved_reqs = cfg.resolve_max_num_reqs(token_capacity=65536)
    return cfg, schedule.max_mamba_cache_size, resolved_reqs


class TestMambaLosslessVerifyBudget(CustomTestCase):
    def test_lossless_verify_marginal_budgets_succeed(self):
        for multiplier, expected_slots, expected_reqs in [
            (6.0, 4, 1),
            (8.5, 4, 1),
            (11.0, 8, 2),
        ]:
            with self.subTest(multiplier=multiplier):
                _, max_slots, resolved_reqs = _run_budget_solve(multiplier)
                self.assertEqual(max_slots, expected_slots)
                self.assertEqual(resolved_reqs, expected_reqs)

    def test_lossless_verify_large_budget_preserves_kv_headroom(self):
        multiplier = 60.0
        mamba_budget_bytes = multiplier * PER_REQ_BYTES
        expected_pessimistic_slots = int(
            (mamba_budget_bytes - PER_REQ_BYTES * (1 + DRAFT_TOKENS))
            // (PER_REQ_BYTES * (1 + DRAFT_TOKENS / MAMBA_RATIO))
        )
        _, max_slots, resolved_reqs = _run_budget_solve(multiplier, max_reqs=4)
        self.assertEqual(max_slots, expected_pessimistic_slots)
        self.assertEqual(resolved_reqs, 4)

    def test_mamba_budget_error_messages_include_diagnostics(self):
        with self.assertRaises(RuntimeError) as raised:
            _run_budget_solve(3.0)
        msg = str(raised.exception)
        for token in (
            "mamba_budget=",
            "mamba_cache_per_req=",
            "mamba_full_memory_ratio=",
            "spec_draft_tokens=4",
            "--mamba-full-memory-ratio",
        ):
            self.assertIn(token, msg)

        cfg = _make_configurator()
        cfg._last_mamba_budget_gb = 0.85
        cfg._last_mamba_per_req_bytes = PER_REQ_BYTES
        schedule = SimpleNamespace(
            max_mamba_cache_size=3,
            max_running_requests=MAX_REQS,
            mamba_full_memory_ratio=MAMBA_FULL_MEMORY_RATIO,
        )
        memory = SimpleNamespace(enable_unified_memory=False)
        spec = SimpleNamespace(speculative_num_draft_tokens=DRAFT_TOKENS)
        with (
            patch.object(kcc, "get_schedule", return_value=schedule),
            patch.object(kcc, "get_memory", return_value=memory),
            patch.object(kcc, "get_spec", return_value=spec),
            patch.object(
                kcc, "max_speculative_num_draft_tokens", return_value=DRAFT_TOKENS
            ),
            patch.object(
                kcc.KVCacheConfigurator,
                "_calculate_mamba_ratio",
                return_value=MAMBA_RATIO,
            ),
        ):
            with self.assertRaises(RuntimeError) as raised_req:
                cfg.resolve_max_num_reqs(token_capacity=65536)
        req_msg = str(raised_req.exception)
        for token in (
            "mamba_budget=0.85 GB",
            "per_req=100.00 MB",
            "mamba_full_memory_ratio=",
            "spec_draft_tokens=4",
            "--mamba-full-memory-ratio",
        ):
            self.assertIn(token, req_msg)


if __name__ == "__main__":
    unittest.main()
