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
"""VRAM tiering of the default prefill CUDA graph config.

The auto tier selects capture buckets by device VRAM so that small
cards never pay the prefill graph's fixed per-bucket memory reservation,
while large cards get the full uncapped BREAKABLE default. The VRAM
boundaries and env override are the contract pinned here.

    python -m pytest test/registered/unit/model_executor/test_tsukinokan_prefill_cuda_graph_tiers.py -v
"""

import unittest
from unittest.mock import patch

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    default_prefill_phase_config,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPrefillCudaGraphTiers(CustomTestCase):
    def test_non_cuda_is_disabled(self):
        with (
            patch(
                "sglang.srt.utils.is_cuda",
            ) as is_cuda,
            patch(
                "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib"
            ) as detect,
        ):
            is_cuda.return_value = False
            detect.return_value = 80.0
            cfg = default_prefill_phase_config()
        self.assertEqual(cfg.backend, Backend.DISABLED)
        detect.assert_not_called()

    def test_small_vram_is_disabled(self):
        with (
            patch("sglang.srt.utils.is_cuda", return_value=True),
            patch(
                "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                return_value=16.0,
            ),
        ):
            cfg = default_prefill_phase_config()
        self.assertEqual(cfg.backend, Backend.DISABLED)
        self.assertIsNone(cfg.bs)

    def test_unknown_vram_falls_back_to_light_tier(self):
        with (
            patch("sglang.srt.utils.is_cuda", return_value=True),
            patch(
                "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                return_value=None,
            ),
        ):
            cfg = default_prefill_phase_config()
        self.assertEqual(cfg.backend, Backend.BREAKABLE)
        self.assertEqual(cfg.max_bs, 512)
        self.assertEqual(cfg.bs, [32, 128, 256, 512])

    def test_light_tier_covers_20_to_24_gib(self):
        for vram in (20.0, 24.0):
            with self.subTest(vram=vram):
                with (
                    patch("sglang.srt.utils.is_cuda", return_value=True),
                    patch(
                        "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                        return_value=vram,
                    ),
                ):
                    cfg = default_prefill_phase_config()
                self.assertEqual(cfg.backend, Backend.BREAKABLE)
                self.assertEqual(cfg.max_bs, 512)
                self.assertEqual(cfg.bs, [32, 128, 256, 512])

    def test_medium_tier_covers_32_to_48_gib(self):
        for vram in (32.0, 48.0):
            with self.subTest(vram=vram):
                with (
                    patch("sglang.srt.utils.is_cuda", return_value=True),
                    patch(
                        "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                        return_value=vram,
                    ),
                ):
                    cfg = default_prefill_phase_config()
                self.assertEqual(cfg.backend, Backend.BREAKABLE)
                self.assertEqual(cfg.max_bs, 1024)
                self.assertEqual(cfg.bs, [32, 64, 128, 256, 512, 1024])

    def test_large_vram_gets_uncapped_breakable(self):
        with (
            patch("sglang.srt.utils.is_cuda", return_value=True),
            patch(
                "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                return_value=80.0,
            ),
        ):
            cfg = default_prefill_phase_config()
        self.assertEqual(cfg.backend, Backend.BREAKABLE)
        self.assertIsNone(cfg.bs)
        self.assertIsNone(cfg.max_bs)

    def test_env_override_wins_over_vram_tier(self):
        with (
            patch("sglang.srt.utils.is_cuda", return_value=True),
            patch(
                "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                return_value=80.0,
            ),
            patch.dict("os.environ", {"SGLANG_ENABLE_PREFILL_CUDA_GRAPH": "0"}),
        ):
            self.assertEqual(
                default_prefill_phase_config().backend, Backend.DISABLED
            )

        with (
            patch("sglang.srt.utils.is_cuda", return_value=True),
            patch(
                "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                return_value=12.0,
            ),
            patch.dict("os.environ", {"SGLANG_ENABLE_PREFILL_CUDA_GRAPH": "1"}),
        ):
            cfg = default_prefill_phase_config()
        self.assertEqual(cfg.backend, Backend.BREAKABLE)
        self.assertIsNone(cfg.bs)

    def test_default_bs_lists_are_fresh_copies(self):
        with (
            patch("sglang.srt.utils.is_cuda", return_value=True),
            patch(
                "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                return_value=20.0,
            ),
        ):
            cfg1 = CudaGraphConfig()
            cfg1.prefill.bs.append(999)
            cfg2 = CudaGraphConfig()
        self.assertEqual(cfg2.prefill.bs, [32, 128, 256, 512])

    def test_to_dict_emits_empty_diffs_for_auto_tier_defaults(self):
        with (
            patch("sglang.srt.utils.is_cuda", return_value=True),
            patch(
                "sglang.srt.model_executor.cuda_graph_config._detect_cuda_vram_gib",
                return_value=80.0,
            ),
        ):
            self.assertEqual(CudaGraphConfig().to_dict(), {"decode": {}, "prefill": {}})


if __name__ == "__main__":
    unittest.main()