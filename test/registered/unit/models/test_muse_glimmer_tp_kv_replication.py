"""Regression tests for TP KV-head replication in MuseGlimmerAttention.

Covers the unfused quantized Q/K/V path using load-time sharding via
``ColumnParallelLinear(..., parallel_group=ReplicatedParallelGroup(...))``:

- TP1/TP2/TP4/TP8 rank -> KV-head mapping matches ``QKVParallelLinear``.
- Unfused replicated projections produce identical Q/K/V outputs to the fused
  BF16 ``QKVParallelLinear`` path for matching weights.
- NVFP4 (``ModelOptFp4Config`` W4A4/W4A16 and ``ModelOptMixedPrecisionConfig``)
  independent K/V packed weights, ``weight_scale``, scalar ``weight_scale_2``
  (both ``[1]`` and ``[]``), ``maybe_remap_kv_scale_name``, and Marlin padding
  dimensions on Muse-Glimmer-1.5-30B dimensions (``hidden=6656, kv=2, d=128``).
- FP8 (per-tensor and block-wise) sharding and ``head_dim < block_n`` boundary.
- Error inputs (non-divisible TP / KV / Q heads) and untouched BF16 path.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.muse_glimmer import MuseGlimmerConfig
from sglang.srt.layers.linear import LinearBase, QKVParallelLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4A16LinearMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader.weight_utils import maybe_remap_kv_scale_name
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerAttention,
    MuseGlimmerForCausalLM,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _UnfusedUnquantizedConfig(QuantizationConfig):
    """Triggers MuseGlimmerAttention's unfused q/k/v path with BF16 linears."""

    def get_name(self):
        return "test_unfused_unquantized"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_scaled_act_names(self):
        return []

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None


def _make_config(
    hidden_size: int = 256,
    num_attention_heads: int = 16,
    num_key_value_heads: int = 2,
    head_dim: int = 16,
) -> MuseGlimmerConfig:
    return MuseGlimmerConfig(
        vocab_size=128,
        bos_token_id=0,
        eos_token_id=1,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=1,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=64,
        layer_types=["full_attention"],
        no_rope_layers=[0],
        use_qk_norm=False,
        use_attn_output_gate=False,
    )


def _marlin_padded_nk(part_size_n: int, part_size_k: int):
    return min(
        (
            ((part_size_n + 63) // 64 * 64, (part_size_k + 127) // 128 * 128),
            ((part_size_n + 127) // 128 * 128, (part_size_k + 63) // 64 * 64),
        ),
        key=lambda nk: (nk[0] * nk[1], nk[0] + nk[1]),
    )


class TestMuseGlimmerTPKVReplication(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )
        torch.manual_seed(0)

    def _build_attention(self, config, quant_config, tp_size, tp_rank):
        with parallel_scope(
            tp_size=tp_size,
            tp_rank=tp_rank,
            attn_tp_size=tp_size,
            attn_tp_rank=tp_rank,
            moe_tp_size=tp_size,
            moe_tp_rank=tp_rank,
        ):
            return MuseGlimmerAttention(
                config,
                layer_id=0,
                quant_config=quant_config,
                prefix="model.layers.0.self_attn",
            )

    def _make_nvfp4_config(self, is_w4a16: bool) -> ModelOptFp4Config:
        cfg = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=[],
            packed_modules_mapping=MuseGlimmerForCausalLM.packed_modules_mapping,
        )
        cfg.is_w4a16 = is_w4a16
        return cfg

    def test_tp_mapping_and_weight_parity_against_qkv_parallel(self):
        config = _make_config(
            hidden_size=256,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=16,
        )
        q_full = torch.randn(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            dtype=torch.bfloat16,
        )
        k_full = torch.randn(
            config.num_key_value_heads * config.head_dim,
            config.hidden_size,
            dtype=torch.bfloat16,
        )
        v_full = torch.randn(
            config.num_key_value_heads * config.head_dim,
            config.hidden_size,
            dtype=torch.bfloat16,
        )
        x = torch.randn(5, config.hidden_size, dtype=torch.bfloat16)

        expected_kv_head_indices = {
            1: [None],
            2: [None, None],
            4: [0, 0, 1, 1],
            8: [0, 0, 0, 0, 1, 1, 1, 1],
        }

        for tp_size, exp_indices in expected_kv_head_indices.items():
            unfused_k_outputs = []
            unfused_v_outputs = []
            for tp_rank in range(tp_size):
                with self.subTest(tp_size=tp_size, tp_rank=tp_rank):
                    attn_unfused = self._build_attention(
                        config, _UnfusedUnquantizedConfig(), tp_size, tp_rank
                    ).to(torch.bfloat16)
                    attn_fused = self._build_attention(
                        config, None, tp_size, tp_rank
                    ).to(torch.bfloat16)

                    expected_replicated = config.num_key_value_heads < tp_size
                    expected_replicas = (
                        tp_size // config.num_key_value_heads
                        if expected_replicated
                        else 1
                    )
                    expected_num_kv_heads = (
                        2 if tp_size == 1 else 1
                    )

                    self.assertTrue(attn_unfused.unfused_qkv)
                    self.assertFalse(attn_fused.unfused_qkv)
                    self.assertIsInstance(attn_fused.qkv_proj, QKVParallelLinear)
                    self.assertEqual(
                        attn_unfused.kv_head_replicated, expected_replicated
                    )
                    self.assertEqual(attn_unfused.kv_head_replicas, expected_replicas)
                    self.assertEqual(
                        attn_unfused.kv_head_index, exp_indices[tp_rank]
                    )
                    self.assertEqual(attn_unfused.num_kv_heads, expected_num_kv_heads)
                    self.assertEqual(
                        attn_unfused.attn.tp_k_head_num, expected_num_kv_heads
                    )
                    self.assertEqual(
                        attn_unfused.attn.tp_q_head_num,
                        config.num_attention_heads // tp_size,
                    )
                    self.assertEqual(attn_unfused.attn.head_dim, config.head_dim)
                    self.assertEqual(
                        attn_unfused.k_proj.output_size_per_partition,
                        expected_num_kv_heads * config.head_dim,
                    )
                    self.assertEqual(
                        attn_unfused.v_proj.output_size_per_partition,
                        expected_num_kv_heads * config.head_dim,
                    )

                    # Load identical full tensors through real weight_loader paths.
                    attn_unfused.q_proj.weight.weight_loader(
                        attn_unfused.q_proj.weight, q_full
                    )
                    attn_unfused.k_proj.weight.weight_loader(
                        attn_unfused.k_proj.weight, k_full
                    )
                    attn_unfused.v_proj.weight.weight_loader(
                        attn_unfused.v_proj.weight, v_full
                    )
                    attn_fused.qkv_proj.weight.weight_loader(
                        attn_fused.qkv_proj.weight, q_full, "q"
                    )
                    attn_fused.qkv_proj.weight.weight_loader(
                        attn_fused.qkv_proj.weight, k_full, "k"
                    )
                    attn_fused.qkv_proj.weight.weight_loader(
                        attn_fused.qkv_proj.weight, v_full, "v"
                    )

                    # Exact weight shard parity against QKVParallelLinear.
                    q_f_w, k_f_w, v_f_w = attn_fused.qkv_proj.weight.data.split(
                        [
                            attn_fused.q_size,
                            attn_fused.kv_size,
                            attn_fused.kv_size,
                        ],
                        dim=0,
                    )
                    self.assertTrue(
                        torch.equal(attn_unfused.q_proj.weight.data, q_f_w)
                    )
                    self.assertTrue(
                        torch.equal(attn_unfused.k_proj.weight.data, k_f_w)
                    )
                    self.assertTrue(
                        torch.equal(attn_unfused.v_proj.weight.data, v_f_w)
                    )

                    # Numerical parity on the forward projection outputs.
                    captured_unfused = {}
                    captured_fused = {}

                    class _CaptureAttn(torch.nn.Module):
                        def __init__(self, store):
                            super().__init__()
                            self.store = store

                        def forward(self, q, k, v, _fb):
                            self.store["q"] = q
                            self.store["k"] = k
                            self.store["v"] = v
                            return q

                    class _IdentityProj(torch.nn.Module):
                        def forward(self, y):
                            return y, None

                    attn_unfused.attn = _CaptureAttn(captured_unfused)
                    attn_unfused.o_proj = _IdentityProj()
                    attn_fused.attn = _CaptureAttn(captured_fused)
                    attn_fused.o_proj = _IdentityProj()
                    positions = torch.arange(x.shape[0])
                    attn_unfused(positions, x, None)
                    attn_fused(positions, x, None)

                    for key in ("q", "k", "v"):
                        self.assertEqual(
                            captured_unfused[key].shape, captured_fused[key].shape
                        )
                        self.assertTrue(
                            torch.allclose(
                                captured_unfused[key],
                                captured_fused[key],
                                atol=0,
                                rtol=0,
                            ),
                            f"Mismatch in {key} for tp_size={tp_size}, tp_rank={tp_rank}",
                        )
                    unfused_k_outputs.append(captured_unfused["k"])
                    unfused_v_outputs.append(captured_unfused["v"])

            if tp_size == 4:
                self.assertTrue(torch.equal(unfused_k_outputs[0], unfused_k_outputs[1]))
                self.assertTrue(torch.equal(unfused_k_outputs[2], unfused_k_outputs[3]))
                self.assertFalse(torch.equal(unfused_k_outputs[0], unfused_k_outputs[2]))
                self.assertTrue(torch.equal(unfused_v_outputs[0], unfused_v_outputs[1]))
                self.assertTrue(torch.equal(unfused_v_outputs[2], unfused_v_outputs[3]))
                self.assertFalse(torch.equal(unfused_v_outputs[0], unfused_v_outputs[2]))

    def test_nvfp4_independent_kv_weights_scales_and_mixed_precision(self):
        config = _make_config(
            hidden_size=256,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
        )
        kv_total_n = config.num_key_value_heads * config.head_dim  # 256
        k_weight_full = torch.cat(
            [
                torch.full((128, config.hidden_size // 2), 0x11, dtype=torch.uint8),
                torch.full((128, config.hidden_size // 2), 0x22, dtype=torch.uint8),
            ],
            dim=0,
        )
        v_weight_full = torch.cat(
            [
                torch.full((128, config.hidden_size // 2), 0x33, dtype=torch.uint8),
                torch.full((128, config.hidden_size // 2), 0x44, dtype=torch.uint8),
            ],
            dim=0,
        )
        k_scale_full = torch.cat(
            [
                torch.full((128, config.hidden_size // 16), 1.0, dtype=torch.float32),
                torch.full((128, config.hidden_size // 16), 2.0, dtype=torch.float32),
            ],
            dim=0,
        ).to(torch.float8_e4m3fn)
        v_scale_full = torch.cat(
            [
                torch.full((128, config.hidden_size // 16), 3.0, dtype=torch.float32),
                torch.full((128, config.hidden_size // 16), 4.0, dtype=torch.float32),
            ],
            dim=0,
        ).to(torch.float8_e4m3fn)

        for is_w4a16, expected_method, scale2_shape in (
            (False, ModelOptFp4LinearMethod, (1,)),
            (True, ModelOptNvFp4A16LinearMethod, ()),
        ):
            quant_cfg = self._make_nvfp4_config(is_w4a16=is_w4a16)
            for tp_size in (1, 2, 4, 8):
                for tp_rank in range(tp_size):
                    with self.subTest(
                        is_w4a16=is_w4a16, tp_size=tp_size, tp_rank=tp_rank
                    ):
                        attn = self._build_attention(
                            config, quant_cfg, tp_size, tp_rank
                        )
                        self.assertIsInstance(attn.k_proj.quant_method, expected_method)
                        self.assertIsInstance(attn.v_proj.quant_method, expected_method)

                        exp_rows = kv_total_n if tp_size == 1 else config.head_dim
                        self.assertEqual(
                            tuple(attn.k_proj.weight.shape),
                            (exp_rows, config.hidden_size // 2),
                        )
                        self.assertEqual(
                            tuple(attn.k_proj.weight_scale.shape),
                            (exp_rows, config.hidden_size // 16),
                        )
                        self.assertEqual(
                            tuple(attn.k_proj.weight_scale_2.shape), (1,)
                        )

                        k_s2 = torch.tensor(0.25, dtype=torch.float32).reshape(
                            scale2_shape
                        )
                        v_s2 = torch.tensor(0.5, dtype=torch.float32).reshape(
                            scale2_shape
                        )
                        attn.k_proj.weight.weight_loader(
                            attn.k_proj.weight, k_weight_full
                        )
                        attn.k_proj.weight_scale.weight_loader(
                            attn.k_proj.weight_scale, k_scale_full
                        )
                        attn.k_proj.weight_scale_2.weight_loader(
                            attn.k_proj.weight_scale_2, k_s2
                        )
                        attn.v_proj.weight.weight_loader(
                            attn.v_proj.weight, v_weight_full
                        )
                        attn.v_proj.weight_scale.weight_loader(
                            attn.v_proj.weight_scale, v_scale_full
                        )
                        attn.v_proj.weight_scale_2.weight_loader(
                            attn.v_proj.weight_scale_2, v_s2
                        )

                        if tp_size == 1:
                            exp_k_w, exp_k_s = k_weight_full, k_scale_full
                            exp_v_w, exp_v_s = v_weight_full, v_scale_full
                        else:
                            head_idx = tp_rank // (tp_size // 2)
                            lo = head_idx * config.head_dim
                            hi = lo + config.head_dim
                            exp_k_w, exp_k_s = k_weight_full[lo:hi], k_scale_full[lo:hi]
                            exp_v_w, exp_v_s = v_weight_full[lo:hi], v_scale_full[lo:hi]

                        self.assertTrue(torch.equal(attn.k_proj.weight.data, exp_k_w))
                        self.assertTrue(
                            torch.equal(attn.k_proj.weight_scale.data, exp_k_s)
                        )
                        self.assertTrue(torch.equal(attn.v_proj.weight.data, exp_v_w))
                        self.assertTrue(
                            torch.equal(attn.v_proj.weight_scale.data, exp_v_s)
                        )
                        self.assertEqual(
                            attn.k_proj.weight_scale_2.item(), 0.25
                        )
                        self.assertEqual(
                            attn.v_proj.weight_scale_2.item(), 0.5
                        )

        # Verify ModelOptMixedPrecisionConfig (actual Muse-Glimmer-1.5-30B-NVFP4 format)
        # resolves k_proj/v_proj to NVFP4 and matches real checkpoint shard shapes.
        real_cfg = _make_config(
            hidden_size=6656,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
        )
        hf_quant_cfg = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "exclude_modules": [],
            "quantized_layers": {
                "model.layers.0.self_attn.q_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
                "model.layers.0.self_attn.k_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
                "model.layers.0.self_attn.v_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
                "model.layers.0.self_attn.o_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
            },
        }
        mixed_cfg = ModelOptMixedPrecisionConfig.from_config(hf_quant_cfg)
        mixed_cfg.packed_modules_mapping = MuseGlimmerForCausalLM.packed_modules_mapping
        attn_tp4 = self._build_attention(real_cfg, mixed_cfg, tp_size=4, tp_rank=2)
        self.assertIsInstance(attn_tp4.k_proj.quant_method, ModelOptFp4LinearMethod)
        self.assertIsInstance(attn_tp4.v_proj.quant_method, ModelOptFp4LinearMethod)
        self.assertEqual(attn_tp4.kv_head_index, 1)
        self.assertEqual(tuple(attn_tp4.k_proj.weight.shape), (128, 3328))
        self.assertEqual(tuple(attn_tp4.k_proj.weight_scale.shape), (128, 416))
        self.assertEqual(tuple(attn_tp4.k_proj.weight_scale_2.shape), (1,))
        self.assertEqual(tuple(attn_tp4.v_proj.weight.shape), (128, 3328))
        self.assertEqual(tuple(attn_tp4.v_proj.weight_scale.shape), (128, 416))
        self.assertEqual(tuple(attn_tp4.v_proj.weight_scale_2.shape), (1,))
        self.assertEqual(attn_tp4.attn.tp_q_head_num, 8)
        self.assertEqual(attn_tp4.attn.tp_k_head_num, 1)
        self.assertEqual(_marlin_padded_nk(128, 6656), (128, 6656))

        # Verify ModelOpt KV scale remapping remains intact.
        params_dict = {
            "model.layers.0.self_attn.attn.k_scale": object(),
            "model.layers.0.self_attn.attn.v_scale": object(),
        }
        self.assertEqual(
            maybe_remap_kv_scale_name(
                "model.layers.0.self_attn.k_proj.k_scale", params_dict
            ),
            "model.layers.0.self_attn.attn.k_scale",
        )
        self.assertEqual(
            maybe_remap_kv_scale_name(
                "model.layers.0.self_attn.v_proj.v_scale", params_dict
            ),
            "model.layers.0.self_attn.attn.v_scale",
        )

    def test_fp8_per_tensor_and_block_boundary(self):
        config = _make_config(
            hidden_size=256,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
        )
        fp8_per_tensor = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
        )
        k_w = torch.cat(
            [
                torch.full((128, 256), 1.0, dtype=torch.float32),
                torch.full((128, 256), 2.0, dtype=torch.float32),
            ],
            dim=0,
        ).to(torch.float8_e4m3fn)
        for tp_rank in range(4):
            with self.subTest(format="fp8_per_tensor", tp_rank=tp_rank):
                attn = self._build_attention(
                    config, fp8_per_tensor, tp_size=4, tp_rank=tp_rank
                )
                self.assertEqual(tuple(attn.k_proj.weight.shape), (128, 256))
                attn.k_proj.weight.weight_loader(attn.k_proj.weight, k_w)
                head_idx = tp_rank // 2
                self.assertTrue(
                    torch.equal(
                        attn.k_proj.weight.data,
                        k_w[head_idx * 128 : (head_idx + 1) * 128],
                    )
                )

        # Block FP8 with block_n=128 works cleanly for head_dim=128.
        fp8_block = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        block_scale_full = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32
        )
        for tp_rank in range(4):
            with self.subTest(format="fp8_block", tp_rank=tp_rank):
                attn_block = self._build_attention(
                    config, fp8_block, tp_size=4, tp_rank=tp_rank
                )
                self.assertEqual(tuple(attn_block.k_proj.weight.shape), (128, 256))
                self.assertEqual(
                    tuple(attn_block.k_proj.weight_scale_inv.shape), (1, 2)
                )
                attn_block.k_proj.weight_scale_inv.weight_loader(
                    attn_block.k_proj.weight_scale_inv, block_scale_full
                )
                head_idx = tp_rank // 2
                self.assertTrue(
                    torch.equal(
                        attn_block.k_proj.weight_scale_inv.data,
                        block_scale_full[head_idx : head_idx + 1],
                    )
                )

        # Block FP8 with head_dim=64 (< block_n=128) is an explicit boundary.
        small_head_cfg = _make_config(
            hidden_size=256,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=64,
        )
        with self.assertRaises(ValueError):
            self._build_attention(small_head_cfg, fp8_block, tp_size=4, tp_rank=0)

    def test_invalid_tp_divisibility_and_bf16_unchanged(self):
        for tp_size, num_q, num_kv in (
            (3, 12, 2),
            (4, 16, 3),
            (4, 6, 2),
        ):
            with self.subTest(tp_size=tp_size, num_q=num_q, num_kv=num_kv):
                cfg = _make_config(
                    hidden_size=256,
                    num_attention_heads=num_q,
                    num_key_value_heads=num_kv,
                    head_dim=16,
                )
                with self.assertRaises(AssertionError):
                    self._build_attention(
                        cfg, _UnfusedUnquantizedConfig(), tp_size=tp_size, tp_rank=0
                    )

        bf16_attn = self._build_attention(
            _make_config(), None, tp_size=4, tp_rank=2
        )
        self.assertFalse(bf16_attn.unfused_qkv)
        self.assertFalse(bf16_attn.kv_head_replicated)
        self.assertIsInstance(bf16_attn.qkv_proj, QKVParallelLinear)
        self.assertEqual(bf16_attn.num_kv_heads, 1)


if __name__ == "__main__":
    unittest.main(verbosity=3)
