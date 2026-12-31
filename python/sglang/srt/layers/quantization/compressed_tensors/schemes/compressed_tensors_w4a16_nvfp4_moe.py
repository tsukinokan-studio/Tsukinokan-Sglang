# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (
    register_w4a16_moe_weights,
)
from sglang.srt.layers.utils.common import set_weight_attrs

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsW4A16Nvfp4MoE"]

NVFP4_GROUP_SIZE = 16

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )


class CompressedTensorsW4A16Nvfp4MoE(CompressedTensorsMoEScheme):
    """Weight-only NVFP4 MoE via the FP4 Marlin runner: fp4 experts, bf16/fp16
    activations.

    Serves nvfp4a16 (no ``input_activations``) and, on a pre-Blackwell GPU, an
    nvfp4 w4a4 checkpoint whose activation quantization is dropped. The Marlin
    MoE kernel is weight-only, so the input global scales are dropped after
    loading -- but a w4a4 checkpoint still ships them, and the expert loader
    raises KeyError on a tensor with no registered destination, so they must be
    registered first.

    w13 stays in the checkpoint's native [w1; w3] order, which is what
    silu_and_mul in fused_marlin_moe.py expects. _load_w13 reads
    load_up_proj_weight_first off layer.quant_method rather than off the scheme,
    so that order comes from the flag's default and must not be overridden here.
    """

    def __init__(self, has_input_global_scale: bool = False):
        # True for a w4a4 checkpoint being served weight-only.
        self.has_input_global_scale = has_input_global_scale
        self.group_size = NVFP4_GROUP_SIZE

    @classmethod
    def get_min_capability(cls) -> int:
        # SM70 (Tesla V100): standalone tsuki expert-grouped NVFP4 MoE kernel.
        from sglang.srt.layers.quantization.marlin_utils import (
            tsuki_sm70_marlin_moe_available,
        )

        if tsuki_sm70_marlin_moe_available():
            return 70
        # FP4 Marlin is weight-only and needs no FP4 tensor cores.
        return 80

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        w13_num_shards = register_w4a16_moe_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            extra_weight_attrs,
            scale_dtype=torch.float8_e4m3fn,
        )

        tensor_attrs = dict(extra_weight_attrs)
        tensor_attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value

        # w13 carries one global scale per shard (gate, up); w2 one per expert.
        w13_weight_global_scale = torch.nn.Parameter(
            torch.empty(num_experts, w13_num_shards, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_global_scale", w13_weight_global_scale)
        set_weight_attrs(w13_weight_global_scale, tensor_attrs)

        w2_weight_global_scale = torch.nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        layer.register_parameter("w2_weight_global_scale", w2_weight_global_scale)
        set_weight_attrs(w2_weight_global_scale, tensor_attrs)

        if self.has_input_global_scale:
            w13_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, w13_num_shards, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w13_input_global_scale", w13_input_global_scale)
            set_weight_attrs(w13_input_global_scale, tensor_attrs)

            w2_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w2_input_global_scale", w2_input_global_scale)
            set_weight_attrs(w2_input_global_scale, tensor_attrs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.MARLIN, moe_runner_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_nvfp4_layer_for_marlin,
        )

        # The activation scales are meaningless for a weight-only kernel.
        if self.has_input_global_scale:
            delattr(layer, "w13_input_global_scale")
            delattr(layer, "w2_input_global_scale")

        # prepare_moe_nvfp4_layer_for_marlin reads `w13/w2_weight` and
        # `w13/w2_weight_scale_2`; compressed-tensors uses the `_packed` and
        # `_global_scale` names.
        layer.w13_weight = torch.nn.Parameter(
            layer.w13_weight_packed.data, requires_grad=False
        )
        delattr(layer, "w13_weight_packed")
        layer.w2_weight = torch.nn.Parameter(
            layer.w2_weight_packed.data, requires_grad=False
        )
        delattr(layer, "w2_weight_packed")

        # Marlin takes one w13 global scale per expert. Collapsing gate/up to the
        # gate scale while keeping the up group scales would silently change the
        # dequantized up weights, so mismatched scales are rejected rather than
        # approximated. llm-compressor fuses these global scales when exporting.
        w13_global_scale = layer.w13_weight_global_scale.data
        if w13_global_scale.dim() > 1:
            mismatched = (w13_global_scale != w13_global_scale[:, :1]).any(dim=1)
            if mismatched.any():
                experts = mismatched.nonzero().flatten().tolist()
                raise ValueError(
                    "NVFP4 weight-only MoE requires the gate and up projections "
                    "of each expert to share one weight_global_scale; experts "
                    f"{experts[:8]}{'...' if len(experts) > 8 else ''} differ. "
                    "Re-export the checkpoint with fused global scales."
                )
            w13_global_scale = w13_global_scale[:, 0]
        # compressed-tensors stores the global scale as a divisor (1/scale),
        # while Marlin's weight_scale_2 is the scale itself. Skipping the
        # inversion overflows the bf16 bias multiply to inf, zeroing all logits.
        layer.w13_weight_scale_2 = torch.nn.Parameter(
            (1 / w13_global_scale).contiguous(), requires_grad=False
        )
        delattr(layer, "w13_weight_global_scale")

        layer.w2_weight_scale_2 = torch.nn.Parameter(
            (1 / layer.w2_weight_global_scale.data).contiguous(), requires_grad=False
        )
        delattr(layer, "w2_weight_global_scale")

        from sglang.srt.layers.quantization.marlin_utils import (
            _tsuki_sm70_capability,
            tsuki_sm70_marlin_moe_available,
        )

        if _tsuki_sm70_capability() and tsuki_sm70_marlin_moe_available():
            # Keep the inverted FP32 global scales (1 / checkpoint divisor) and
            # keep E4M3FN group scales natively (1 B/group) for the SM70 MoE kernel.
            layer.w13_weight = torch.nn.Parameter(
                layer.w13_weight.data.contiguous(), requires_grad=False
            )
            layer.w2_weight = torch.nn.Parameter(
                layer.w2_weight.data.contiguous(), requires_grad=False
            )
            # Keep E4M3FN group scales natively (1 B/group) so the SM70 MoE
            # kernel saves 50% scale VRAM and HBM2 bandwidth.
            layer.w13_weight_scale = torch.nn.Parameter(
                layer.w13_weight_scale.data.contiguous(),
                requires_grad=False,
            )
            layer.w2_weight_scale = torch.nn.Parameter(
                layer.w2_weight_scale.data.contiguous(),
                requires_grad=False,
            )
            layer.w13_weight_scale_2 = torch.nn.Parameter(
                layer.w13_weight_scale_2.data.to(torch.float32).reshape(-1).contiguous(),
                requires_grad=False,
            )
            layer.w2_weight_scale_2 = torch.nn.Parameter(
                layer.w2_weight_scale_2.data.to(torch.float32).reshape(-1).contiguous(),
                requires_grad=False,
            )
            layer.workspace = None
            layer._tsuki_sm70_nvfp4_moe = True
            return

        layer._tsuki_sm70_nvfp4_moe = False
        # check_moe_marlin_supports_layer is deliberately not called: its
        # `group_size in [-1, 32, 64, 128]` test rejects NVFP4's group_size=16
        # outright, so it would disable this path on every layer. The helper
        # below checks the group size and hidden_size, and pads the
        # intermediate size to a width the kernel tiles.
        prepare_moe_nvfp4_layer_for_marlin(layer, group_size=self.group_size)

    def _run_tsuki_sm70_nvfp4_moe(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.kernels.ops.moe.tsuki_sm70_marlin_moe import (
            TSUKI_MOE_FORMAT_NVFP4,
            tsuki_sm70_marlin_moe,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardCombineInput,
        )

        runner_config = layer.moe_runner_config
        if runner_config.no_combine or runner_config.apply_router_weight_on_input:
            raise RuntimeError(
                "The tsuki SM70 NVFP4 MoE fast path does not support "
                "no_combine / apply_router_weight_on_input."
            )
        activation = self.moe_runner_config.activation
        if activation not in (
            "silu",
            "gelu",
            "gelu_tanh",
            "gelu_pytorch_tanh",
            "relu2",
        ):
            raise NotImplementedError(
                "The tsuki SM70 NVFP4 MoE fast path does not support "
                f"activation='{activation}'."
            )
        hidden_states = dispatch_output.hidden_states
        if hidden_states.dtype is not torch.float16:
            raise RuntimeError(
                "compressed-tensors NVFP4 MoE on SM70 requires FP16 activations "
                "(V100 has no BF16 tensor cores)."
            )
        w13_bias = getattr(layer, "w13_bias", None)
        if w13_bias is None:
            w13_bias = getattr(layer, "w13_weight_bias", None)
        w2_bias = getattr(layer, "w2_bias", None)
        if w2_bias is None:
            w2_bias = getattr(layer, "w2_weight_bias", None)
        expert_map = layer.dispatcher.local_expert_mapping

        topk_output = dispatch_output.topk_output
        if not hasattr(topk_output, "topk_weights"):
            from sglang.srt.layers.moe.moe_runner.marlin import (
                _fused_unpack_packed_topk,
            )
            from sglang.srt.layers.moe.topk import StandardTopKOutput

            tsuki_topk_ids, tsuki_topk_weights = _fused_unpack_packed_topk(
                topk_output.packed_topk_ids
            )
            topk_output = StandardTopKOutput(
                topk_weights=tsuki_topk_weights,
                topk_ids=tsuki_topk_ids,
                router_logits=topk_output.router_logits,
            )
        tsuki_topk_ids = topk_output.topk_ids.reshape(-1).to(torch.int32)
        if expert_map is not None:
            tsuki_topk_ids = expert_map[tsuki_topk_ids.long()].to(torch.int32)
        tsuki_topk_weights = topk_output.topk_weights.reshape(-1).to(torch.float32)
        tsuki_m = hidden_states.shape[0]
        tsuki_num_pairs = tsuki_topk_ids.numel()
        if tsuki_m == 0 or tsuki_num_pairs == 0:
            return StandardCombineInput(
                hidden_states=torch.zeros(
                    (tsuki_m, hidden_states.shape[1]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
            )
        tsuki_top_k = tsuki_num_pairs // tsuki_m
        tsuki_c13 = tsuki_sm70_marlin_moe(
            hidden_states,
            layer.w13_weight,
            layer.w13_weight_scale,
            tsuki_topk_ids,
            weight_format=TSUKI_MOE_FORMAT_NVFP4,
            group_size=self.group_size,
            top_k=tsuki_top_k,
            mul_routed_weight=False,
            global_scale=layer.w13_weight_scale_2,
            topk_weights=None,
            bias=w13_bias,
        )
        if tsuki_c13 is None:
            raise RuntimeError(
                "tsuki SM70 NVFP4 MoE GEMM1 could not serve this invocation."
            )
        if runner_config.is_gated:
            from sglang.kernels.ops.activation.activation import (
                gelu_and_mul,
                gelu_tanh_and_mul,
                silu_and_mul,
            )

            if activation == "silu":
                tsuki_act = silu_and_mul(tsuki_c13)
            elif activation in ("gelu_tanh", "gelu_pytorch_tanh"):
                tsuki_act = gelu_tanh_and_mul(tsuki_c13)
            elif activation == "gelu":
                tsuki_act = gelu_and_mul(tsuki_c13)
            else:
                gate, up = tsuki_c13.split(tsuki_c13.shape[1] // 2, dim=1)
                tsuki_act = torch.relu(gate).square() * up
        elif activation == "silu":
            tsuki_act = torch.nn.functional.silu(tsuki_c13)
        elif activation in ("gelu_tanh", "gelu_pytorch_tanh"):
            tsuki_act = torch.nn.functional.gelu(tsuki_c13, approximate="tanh")
        elif activation == "gelu":
            tsuki_act = torch.nn.functional.gelu(tsuki_c13)
        else:
            from sglang.kernels.ops.activation.activation import relu2

            tsuki_act = relu2(tsuki_c13)
        del tsuki_c13

        tsuki_c2 = tsuki_sm70_marlin_moe(
            tsuki_act,
            layer.w2_weight,
            layer.w2_weight_scale,
            tsuki_topk_ids,
            weight_format=TSUKI_MOE_FORMAT_NVFP4,
            group_size=self.group_size,
            top_k=1,
            mul_routed_weight=True,
            global_scale=layer.w2_weight_scale_2,
            topk_weights=tsuki_topk_weights,
            bias=w2_bias,
        )
        del tsuki_act
        if tsuki_c2 is None:
            raise RuntimeError(
                "tsuki SM70 NVFP4 MoE GEMM2 could not serve this invocation."
            )
        tsuki_out = tsuki_c2.reshape(
            tsuki_m, tsuki_top_k, hidden_states.shape[1]
        ).sum(dim=1)
        if runner_config.routed_scaling_factor is not None:
            tsuki_out = tsuki_out * runner_config.routed_scaling_factor
        return StandardCombineInput(hidden_states=tsuki_out.to(hidden_states.dtype))

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if getattr(layer, "_tsuki_sm70_nvfp4_moe", False):
            return self._run_tsuki_sm70_nvfp4_moe(layer, dispatch_output)
        from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo

        expert_map = layer.dispatcher.local_expert_mapping
        global_num_experts = (
            layer.dispatcher.num_experts if expert_map is not None else -1
        )
        quant_info = MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight,
            w2_qweight=layer.w2_weight,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
            w13_global_scale=layer.w13_weight_scale_2,
            w2_global_scale=layer.w2_weight_scale_2,
            expert_map=expert_map,
            global_num_experts=global_num_experts,
        )
        return self.runner.run(dispatch_output, quant_info)
