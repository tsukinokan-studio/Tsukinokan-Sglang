# Copyright 2025 SGLang Team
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
# Copyright (c) 2026 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/

import ctypes
import ctypes.util
import logging
import os
import re
from typing import ClassVar, Iterable, List, Optional, Set, Tuple, Union

import torch
import triton
import triton.language as tl
from torch import nn
from transformers import (
    Gemma4TextConfig,
    PretrainedConfig,
    PreTrainedModel,
)

from sglang.kernels.ops.layernorm.gemma4_fused_ops import (
    gemma_dual_rmsnorm_residual_scalar,
    gemma_qkv_rmsnorm,
    gemma_rmsnorm_residual_scalar,
)
from sglang.kernels.ops.moe.gemma4_routing import (
    gemma4_fused_routing,
    gemma_routing_post_topk,
)
from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.environ import envs
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.communication import gemma4_ar_fusion
from sglang.srt.layers.layer_boundary import (
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
)
from sglang.srt.layers.layer_boundary.output import OutputTransform
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.add_norm import REPLACE_AT_EXIT
from sglang.srt.layers.layernorm import Gemma4RMSNorm, RMSNorm
from sglang.srt.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    _resolve_linear_group,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.expert_executor import MoeExpertExecutorContext
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.utils import reads_scoped_fused_shards
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from sglang.srt.models.gemma3_causal import Gemma3MLP, Gemma3TextScaledWordEmbedding
from sglang.srt.models.utils import configure_eagle3_capture
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_lora,
    get_parallel,
    get_server_args,
)
from sglang.srt.utils import is_cpu, is_xpu

logger = logging.getLogger(__name__)

_is_cpu = is_cpu()
_is_xpu = is_xpu()
if _is_cpu:
    gemma_qkv_rmsnorm = torch.ops.sgl_kernel.gemma_qkv_rmsnorm_cpu
    gemma_rmsnorm_residual_scalar = (
        torch.ops.sgl_kernel.gemma_rmsnorm_residual_scalar_cpu
    )
    gemma_dual_rmsnorm_residual_scalar = (
        torch.ops.sgl_kernel.gemma_dual_rmsnorm_residual_scalar_cpu
    )
    gemma4_fused_routing = torch.ops.sgl_kernel.gemma4_fused_routing_cpu
    gemma_routing_post_topk = torch.ops.sgl_kernel.gemma_routing_post_topk_cpu


# Aligned with HF's implementation, using sliding window inclusive with the last token
# SGLang assumes exclusive
def get_attention_sliding_window_size(config):
    return config.sliding_window - 1


Gemma4MLP = Gemma3MLP
Gemma4TextScaledWordEmbedding = Gemma3TextScaledWordEmbedding


class Gemma4GGUFEmbedding(VocabParallelEmbedding):
    def __init__(self, num_embeddings, embedding_dim, embed_scale, quant_config):
        super().__init__(num_embeddings, embedding_dim, quant_config=quant_config)
        self.embed_scale = embed_scale

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale


def make_gemma4_embedding(
    num_embeddings, embedding_dim, padding_idx, *, embed_scale, quant_config
):
    if quant_config is None or quant_config.get_name() != "gguf":
        return Gemma4TextScaledWordEmbedding(
            num_embeddings, embedding_dim, padding_idx, embed_scale=embed_scale
        )
    return Gemma4GGUFEmbedding(num_embeddings, embedding_dim, embed_scale, quant_config)


def load_tied_lm_head(
    loaded_weight, *, params_dict, loaded_params, head_param_name="lm_head.weight"
):
    """Load a tied embedding into an lm_head the runtime could not alias.

    No-op when this rank holds no lm_head.
    """
    head_param = params_dict.get(head_param_name)
    if head_param is None:
        return
    wl = getattr(head_param, "weight_loader", default_weight_loader)
    wl(head_param, loaded_weight)
    loaded_params.add(head_param_name)


def pp_filter_load_weight(
    name,
    loaded_weight,
    *,
    pp_group,
    start_layer,
    end_layer,
    params_dict,
    loaded_params,
    tie_word_embeddings,
    embed_weight_name,
    first_rank_only_patterns=(),
    last_rank_only_prefixes=(),
    head_param_name="lm_head.weight",
):
    """Shared PP filter for Gemma4 load_weights paths.

    Returns True if the caller should ``continue`` (handled or skipped),
    False otherwise.  No-op when ``pp_group.world_size == 1``.

    Handles three concerns in order:
      1. Drop transformer-layer weights outside [start_layer, end_layer).
      2. Route the tied ``embed_tokens.weight`` to ``lm_head`` on the last
         rank (under PP, embed and lm_head live on different ranks so they
         can't be tied via module aliasing).
      3. Skip rank-local module weights on the wrong rank.
    """
    if pp_group.world_size <= 1:
        return False

    layer_id = get_layer_id(name)
    if layer_id is not None and (layer_id < start_layer or layer_id >= end_layer):
        return True

    if tie_word_embeddings and pp_group.is_last_rank and name == embed_weight_name:
        load_tied_lm_head(
            loaded_weight,
            params_dict=params_dict,
            loaded_params=loaded_params,
            head_param_name=head_param_name,
        )
        return True

    if not pp_group.is_first_rank and any(p in name for p in first_rank_only_patterns):
        return True

    if not pp_group.is_last_rank and any(
        name.startswith(p) for p in last_rank_only_prefixes
    ):
        return True

    return False


class Gemma4Router(nn.Module):
    """Router for Gemma4 MoE that preprocesses input before projection.

    Applies RMSNorm (no learned weight), root_size scaling
    (hidden_size^{-0.5}), then a learned per-dimension scale before
    projecting to expert logits.

    This preprocessing is applied ONLY to the router's input, not to
    the expert MLPs' input.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size

        # RMSNorm without learned weight — scale is folded into norm weight
        # after loading so forward is a single fused norm kernel.
        self.norm = Gemma4RMSNorm(
            self.hidden_size, eps=config.rms_norm_eps, with_scale=False
        )
        # Per-dimension learned scale, applied after norm + root_size
        self.scale = nn.Parameter(torch.ones(self.hidden_size))
        # Constant 1/sqrt(hidden_size) scaling factor
        self.register_buffer(
            "root_size",
            torch.tensor(self.hidden_size**-0.5),
            persistent=False,
        )
        # Project to expert logits; replicated across TP for consistent routing
        self.proj = ReplicatedLinear(
            self.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("proj", prefix),
        )
        self._scale_fused = False

    def fuse_scale(self):
        """Fold scale * root_size into norm.weight so forward needs no extra mul."""
        self.norm.with_scale = True
        fused = (self.scale * self.root_size).to(self.norm.weight.dtype)
        self.norm.weight.data.copy_(fused)
        self._scale_fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw router logits [T, E]."""
        if not self._scale_fused:
            self.fuse_scale()
        x = self.norm(x)
        router_logits, _ = self.proj(x)
        return router_logits


class Gemma4MoE(nn.Module):
    """Mixture of Experts for Gemma4.

    Wraps MoE implementation with custom routing. The router projection is
    external (Gemma4Router) — this class only handles expert dispatch.

    Gemma4 routing: softmax over ALL experts → top-k → renormalize.
    per_expert_scale is folded into routing weights for mathematical
    correctness with MoE's fused kernel.
    """

    def __init__(
        self,
        hidden_size: int,
        layer_id: int,
        config: Gemma4TextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        activation: str = "gelu",
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = hidden_size
        self.num_experts = config.num_experts
        parallel = get_parallel()

        # Per-expert output scale folded into routing weights so that
        # MoE's fused kernel computes: Σ_e (expert_e * w_e * scale_e)
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))

        # Capture param directly to avoid closing over self in the routing closure.
        per_expert_scale = self.per_expert_scale

        def routing_function(
            hidden_states: torch.Tensor,
            gating_output: torch.Tensor,
            topk: int,
            renormalize: bool,  # always True for Gemma4; softmax identity only holds when renormalizing
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # softmax(all)[topk] / sum(softmax(all)[topk]) = softmax(topk_logits),
            # so we softmax only the top-k logits (fewer kernel launches).
            if (
                (gating_output.is_cuda or _is_cpu)
                and gating_output.dim() == 2
                and gating_output.dtype
                in (torch.float16, torch.bfloat16, torch.float32)
            ):
                return gemma4_fused_routing(gating_output, per_expert_scale, topk)

            topk_logits, topk_ids = torch.topk(gating_output, k=topk, dim=-1)

            # Fused: softmax + per_expert_scale gather + mul + casts in one kernel
            if _is_cpu or topk_logits.is_cuda or topk_logits.is_xpu:
                return gemma_routing_post_topk(topk_logits, topk_ids, per_expert_scale)

            topk_weights = torch.nn.functional.softmax(topk_logits, dim=-1)
            topk_weights = topk_weights * per_expert_scale[topk_ids].to(
                topk_weights.dtype
            )
            return topk_weights.to(torch.float32), topk_ids.to(torch.int32)

        self.topk = TopK(
            top_k=config.top_k_experts,
            layer_id=layer_id,
            custom_routing_function=routing_function,
        )

        num_redundant_experts = get_exec().moe.ep_num_redundant_experts
        experts_prefix = add_prefix("experts", prefix)
        experts_type = get_moe_impl_class(
            quant_config,
            context=MoeExpertExecutorContext(
                model_family="gemma4",
                layer_id=layer_id,
                num_experts=config.num_experts,
                num_redundant_experts=num_redundant_experts,
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size,
                top_k=config.top_k_experts,
                activation=activation,
                reduce_results=reduce_results,
                quant_config=quant_config,
                prefix=experts_prefix,
                tp_size=parallel.tp_size,
                moe_tp_size=parallel.moe_tp_size,
                moe_ep_size=parallel.moe_ep_size,
            ),
        )

        self.experts = experts_type(
            num_experts=config.num_experts + num_redundant_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            layer_id=layer_id,
            top_k=config.top_k_experts,
            quant_config=quant_config,
            prefix=experts_prefix,
            activation=activation,
            reduce_results=reduce_results,
        )
        self.topk.bind_runner_backend(self.experts.runner_backend)

    def forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        topk_output = self.topk(hidden_states, router_logits)
        hidden_states = self.experts(hidden_states, topk_output)
        return hidden_states.view(num_tokens, hidden_dim)


class Gemma4Attention(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: Gemma4TextConfig,
        head_dim: int,
        max_position_embeddings: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        self.layer_id = layer_id
        self.config = config
        tp_size = get_parallel().tp_size

        layer_type = config.layer_types[layer_id]
        self.sliding_window = (
            get_attention_sliding_window_size(config)
            if layer_type == "sliding_attention"
            else -1
        )

        if layer_type == "sliding_attention":
            self.total_num_heads = getattr(
                config, "swa_num_attention_heads", config.num_attention_heads
            )
            self.total_num_kv_heads = getattr(
                config, "swa_num_key_value_heads", config.num_key_value_heads
            )
        else:
            self.total_num_heads = config.num_attention_heads
            self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size

        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)

        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0

        hidden_size = config.hidden_size
        self.head_dim = head_dim

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        self.q_norm = Gemma4RMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
        )
        self.k_norm = Gemma4RMSNorm(
            self.head_dim,
            eps=config.rms_norm_eps,
        )
        self.v_norm = Gemma4RMSNorm(
            self.head_dim, eps=config.rms_norm_eps, scale_shift=0.0, with_scale=False
        )

        if layer_type in config.rope_parameters:
            rope_parameters = dict(config.rope_parameters[layer_type])
        else:
            rope_parameters = dict(
                rope_type="default",
                rope_theta=10000.0,
            )

        # KV sharing logic
        num_kv_shared_layers = getattr(config, "num_kv_shared_layers", 0)
        first_kv_shared_layer_idx = config.num_hidden_layers - num_kv_shared_layers
        self.is_kv_shared_layer = (
            layer_id >= first_kv_shared_layer_idx and num_kv_shared_layers > 0
        )

        self.kv_shared_layer_index = None
        if num_kv_shared_layers > 0 and self.layer_id >= first_kv_shared_layer_idx:
            prev_layers = config.layer_types[:first_kv_shared_layer_idx]
            current_layer_type = config.layer_types[self.layer_id]
            if current_layer_type not in prev_layers:
                raise ValueError(
                    f"KV sharing layer {self.layer_id} has type '{current_layer_type}' "
                    f"but no matching type found in layers 0..{first_kv_shared_layer_idx - 1}. "
                    f"Available types: {set(prev_layers)}"
                )
            self.kv_shared_layer_index = (
                len(prev_layers) - 1 - prev_layers[::-1].index(current_layer_type)
            )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_parameters.get("rope_theta", 10000.0),
            rope_scaling={"rope_type": rope_parameters.get("rope_type", "default")},
            partial_rotary_factor=rope_parameters.get("partial_rotary_factor", 1.0),
            is_neox_style=True,
        )

        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            1,  # scaling factor
            num_kv_heads=self.num_kv_heads,
            layer_id=(
                self.kv_shared_layer_index if self.is_kv_shared_layer else self.layer_id
            ),
            graph_layer_id=self.layer_id,
            logit_cap=0.0,
            sliding_window_size=self.sliding_window,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        output_tensor: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """``output_tensor``: optional caller-owned storage for o_proj's result."""
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # Fused Q/K/V RMSNorm: replaces three separate norm kernels with one.
        # Preconditions for the fused path: q_norm/k_norm use the
        # standard norm*weight (scale_shift==0) and v_norm has weight=ones
        # (with_scale=False) — the canonical Gemma4 attention configuration.
        is_kv_shared = (
            self.is_kv_shared_layer and self.kv_shared_layer_index is not None
        )
        can_fuse_qkv_norm = (
            (q.is_cuda or q.is_xpu or _is_cpu)
            and self.q_norm.scale_shift == 0.0
            and self.k_norm.scale_shift == 0.0
            and not self.v_norm.with_scale
        )
        if can_fuse_qkv_norm:
            if is_kv_shared:
                gemma_qkv_rmsnorm(
                    q,
                    None,
                    None,
                    self.q_norm.weight.data,
                    None,
                    num_q_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    eps=self.q_norm.eps,
                )
                k = None
                v = None
            else:
                gemma_qkv_rmsnorm(
                    q,
                    k,
                    v,
                    self.q_norm.weight.data,
                    self.k_norm.weight.data,
                    num_q_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    eps=self.q_norm.eps,
                )
                # Match the original norm path's output shapes: q stays 2D,
                # k/v become 3D so the subsequent `.flatten(-2, -1)` works.
                # Use reshape (not view) since k/v are strided slice views of
                # the qkv buffer and may not satisfy view's contiguity rules.
                k = k.reshape(-1, self.num_kv_heads, self.head_dim)
                v = v.reshape(-1, self.num_kv_heads, self.head_dim)
        else:
            q = q.unflatten(-1, (self.num_heads, self.head_dim))
            q = self.q_norm(q)
            q = q.flatten(-2, -1)
            if is_kv_shared:
                k = None
                v = None
            else:
                k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
                k = self.k_norm(k)
                v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
                v = self.v_norm(v)

        # Apply rotary embedding. Layers whose attention kernel takes fp8 q get
        # it straight from the RoPE kernel (no separate cast).
        q_dtype = get_attn_backend().fp8_query_dtype(self.attn, forward_batch)
        q_out = torch.empty_like(q, dtype=q_dtype) if q_dtype is not None else None
        # Passed only when set, so other callers and platforms see the old call.
        rope_kwargs = {} if q_out is None else {"q_out": q_out}
        if k is not None:
            k = k.flatten(-2, -1)
            # Unfused with the KV-cache write: fusing it regressed accuracy.
            q, k = self.rotary_emb(positions, q, k, **rope_kwargs)
            k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
        else:
            # Rotary embedding requires a key input; use zeros since KV is shared from another layer
            dummy_k = torch.zeros_like(q[:, : self.kv_size])
            q, _ = self.rotary_emb(positions, q, dummy_k, **rope_kwargs)
        if q_out is not None:
            q = q_out

        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        attn_output = self.attn(
            q,
            k,
            v,
            forward_batch=forward_batch,
            save_kv_cache=not self.is_kv_shared_layer,
        )
        if attn_output.dim() == 3:
            attn_output = attn_output.flatten(-2, -1)
        # pass output_tensor only when given: LoRA-wrapped layers do not take it
        kwargs = {} if output_tensor is None else {"output_tensor": output_tensor}
        output, _ = self.o_proj(attn_output, **kwargs)

        return output


class Gemma4DecoderLayer(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hidden_size_per_layer_input = (
            getattr(config, "hidden_size_per_layer_input", None) or 0
        )

        self.layer_id = layer_id

        # Gemma 4 uses different head dimensions for sliding vs full attention
        layer_type = config.layer_types[layer_id]
        self.is_full_attention = layer_type == "full_attention"
        if self.is_full_attention:
            head_dim = config.head_dim  # following sglang naming
        else:
            head_dim = getattr(config, "swa_head_dim", config.head_dim)

        self.self_attn = Gemma4Attention(
            layer_id=layer_id,
            config=config,
            max_position_embeddings=config.max_position_embeddings,
            head_dim=head_dim,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )

        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        is_kv_shared_layer = self.layer_id >= first_kv_shared_layer_idx > 0
        use_double_wide_mlp = (
            getattr(config, "use_double_wide_mlp", False) and is_kv_shared_layer
        )
        layer_intermediate_size = config.intermediate_size * (
            2 if use_double_wide_mlp else 1
        )

        self.mlp = Gemma4MLP(
            hidden_size=self.hidden_size,
            intermediate_size=layer_intermediate_size,
            hidden_activation=config.hidden_activation,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
            reduce_results=False,
        )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # Per-Layer Embedding (PLE) components — present in each decoder layer
        if self.hidden_size_per_layer_input > 0:
            # Gate: projects hidden_states → per-layer dim for gating
            self.per_layer_input_gate = ReplicatedLinear(
                self.hidden_size,
                self.hidden_size_per_layer_input,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("per_layer_input_gate", prefix),
            )
            # Projection: projects gated per-layer input back → hidden size
            self.per_layer_projection = ReplicatedLinear(
                self.hidden_size_per_layer_input,
                self.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("per_layer_projection", prefix),
            )
            self.post_per_layer_input_norm = Gemma4RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.per_layer_input_gate = None
            self.per_layer_projection = None
            self.post_per_layer_input_norm = None

        # Parallel MoE
        self.enable_moe_block = self._enable_moe_block(config)
        if self.enable_moe_block:
            self.router = Gemma4Router(
                config,
                quant_config=quant_config,
                prefix=add_prefix("router", prefix),
            )
            self.moe = Gemma4MoE(
                hidden_size=self.hidden_size,
                layer_id=layer_id,
                config=config,
                quant_config=quant_config,
                prefix=add_prefix("moe", prefix),
                activation=(
                    "gelu_tanh"
                    if _is_xpu and config.hidden_activation == "gelu_pytorch_tanh"
                    else "gelu"
                ),
                reduce_results=False,
            )

            self.post_feedforward_layernorm_1 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.pre_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.router = None
            self.moe = None
            self.post_feedforward_layernorm_1 = None
            self.post_feedforward_layernorm_2 = None
            self.pre_feedforward_layernorm_2 = None

        self.register_buffer("layer_scalar", torch.ones(1), persistent=True)
        self.has_ple = self.hidden_size_per_layer_input > 0
        self.prefix = prefix
        attn, ffn = self.stage_facts(
            config, layer_id, post_attention_layernorm=self.post_attention_layernorm
        )
        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.pre_feedforward_layernorm),
        )

    @staticmethod
    def _enable_moe_block(config: PretrainedConfig) -> bool:
        return getattr(config, "enable_moe_block", False)

    @classmethod
    def stage_facts(
        cls,
        config: PretrainedConfig,
        layer_id: int,
        *,
        post_attention_layernorm=None,
    ):
        """The stages a Gemma 4 layer declares, from the config alone: the
        model's shared declaration function, which the layer declares with
        too (see make_layers). The attention's output norm is its output
        transform."""
        enable_moe_block = cls._enable_moe_block(config)
        return (
            declare_attn(output_transform=OutputTransform(post_attention_layernorm)),
            declare_ffn(
                sparse=enable_moe_block,
                next_layer_sparse=enable_moe_block,
                update=REPLACE_AT_EXIT,
            ),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor,
        forward_batch: ForwardBatch,
        capture_output=None,
        **kwargs,
    ) -> torch.Tensor:
        # Gemma4 residual pattern following JAX implementation:
        # 1. input_norm(x) -> attn -> post_attn_norm -> ADD residual
        # 2. pre_ff_norm -> mlp -> post_ff_norm -> ADD residual
        #
        # The FFN input runs post_attn_norm(h), then pre_ff_norm(h, residual)
        # with gemma_fused_add_rmsnorm, which computes:
        #   residual = h + residual (in-place)
        #   h = gemma_norm(residual)
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, capture=capture_output
        )
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        residual = residual_batch.written_residual(forward_batch)
        hidden_states = self._next_stream(
            hidden_states, residual, per_layer_input, forward_batch
        )
        return self.ffn_boundary.finish(hidden_states, forward_batch)

    def _next_stream(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        per_layer_input: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """The next stream from the FFN input and the residual the FFN input
        wrote. Each part's TP sum is completed by the FFN boundary before its
        post-FFN norm."""

        if self.enable_moe_block:
            # For MoE: router and pre_ff_norm_2 need the unfused residual
            # (which is now updated to post_attn_out + old_residual)
            moe_input = residual

            # Dense MLP branch
            hidden_states_1 = self.ffn_boundary.sum_part(
                self.mlp(hidden_states), forward_batch, SumGroup.TP
            )

            # MoE branch: router sees residual (= post_attn_out + old_residual)
            router_logits = self.router(moe_input)
            hidden_states_2 = self.pre_feedforward_layernorm_2(moe_input)
            hidden_states_2 = self.ffn_boundary.sum_part(
                self.moe(hidden_states_2, router_logits),
                forward_batch,
                SumGroup.MOE_OUTPUT,
            )

            # Fused: (rmsnorm(rmsnorm(h1,w1) + rmsnorm(h2,w2), w3) + residual) * scalar
            if (
                not self.has_ple
                and (hidden_states_1.is_cuda or hidden_states_1.is_xpu or _is_cpu)
                and hidden_states_1.dim() == 2
            ):
                norm1 = self.post_feedforward_layernorm_1
                norm2 = self.post_feedforward_layernorm_2
                norm3 = self.post_feedforward_layernorm
                hidden_states = gemma_dual_rmsnorm_residual_scalar(
                    hidden_states_1,
                    norm1.weight.data,
                    hidden_states_2,
                    norm2.weight.data,
                    norm3.weight.data,
                    residual,
                    self.layer_scalar,
                    norm1.variance_epsilon,
                    norm2.variance_epsilon,
                    norm3.variance_epsilon,
                )
                return hidden_states

            hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states_1)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)

            # Combine branches
            hidden_states = hidden_states_1 + hidden_states_2
        else:
            hidden_states = self.ffn_boundary.sum_part(
                self.mlp(hidden_states), forward_batch, SumGroup.TP
            )

        if (
            not self.has_ple
            and self.moe is None
            and (hidden_states.is_cuda or hidden_states.is_xpu or _is_cpu)
            and hidden_states.dim() == 2
        ):
            # Fused: (post_ff_norm(h) + residual) * layer_scalar in one kernel
            norm = self.post_feedforward_layernorm
            hidden_states = gemma_rmsnorm_residual_scalar(
                hidden_states,
                norm.weight.data,
                residual,
                self.layer_scalar,
                norm.variance_epsilon,
            )
        else:
            hidden_states = self.post_feedforward_layernorm(hidden_states)
            hidden_states = hidden_states + residual

            if self.has_ple and per_layer_input is not None:
                gate, _ = self.per_layer_input_gate(hidden_states)
                gate = torch.nn.functional.gelu(gate, approximate="tanh")
                gated_per_layer = gate * per_layer_input
                per_layer_contribution, _ = self.per_layer_projection(gated_per_layer)
                per_layer_contribution = self.post_per_layer_input_norm(
                    per_layer_contribution
                )
                hidden_states = hidden_states + per_layer_contribution

            hidden_states = hidden_states * self.layer_scalar
        return hidden_states


def _declare_k_eq_v_qkv_shards(
    config: Gemma4TextConfig,
    quant_config: Optional[QuantizationConfig],
    layers_prefix: str,
) -> None:
    # K=V layers ship only q_proj and k_proj; load_weights copies K into V.
    if not config.attention_k_eq_v:
        return
    if not reads_scoped_fused_shards(quant_config):
        return
    scoped = {}
    for i, layer_type in enumerate(config.layer_types):
        if layer_type == "full_attention":
            attn = f"{layers_prefix}.{i}.self_attn"
            scoped[f"{attn}.qkv_proj"] = [f"{attn}.q_proj", f"{attn}.k_proj"]
    # Scoped keys first: AutoRound takes the first key found in the layer name.
    quant_config.update_packed_modules_mapping(
        {**scoped, **quant_config.packed_modules_mapping}
    )


# cudaDeviceAttr cudaDevAttrCanUseHostPointerForRegisteredMem (91): "Device can
# access host registered memory at the same virtual address as the CPU", which
# is precisely the condition this gather relies on. The unified-addressing
# attribute is not consulted: it is weaker, and the numeric enum value has
# moved between headers, so only 91 (verified against the CUDA Runtime API
# reference) is hardcoded here.
_CUDA_DEV_ATTR_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM = 91

_cudart_library_cache = None
_cudart_lookup_failed = False
_INT_VIEW_OF = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _load_cudart_library():
    """The ``libcudart`` this process already loaded, for the two runtime
    queries the PLE offload makes at init. None when it cannot be found, which
    only costs the UVA gather: the staging fallback needs no runtime calls."""
    global _cudart_library_cache, _cudart_lookup_failed
    if _cudart_lookup_failed:
        return None
    if _cudart_library_cache is not None:
        return _cudart_library_cache
    candidates = []
    try:
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            find_loaded_library,
        )

        candidates.append(find_loaded_library("libcudart"))
    except Exception:  # noqa: BLE001 - Linux-only, and optional anyway
        pass
    candidates.append(ctypes.util.find_library("cudart"))
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(torch_lib):
        candidates.extend(
            os.path.join(torch_lib, name)
            for name in sorted(os.listdir(torch_lib))
            if name.startswith("libcudart.so")
        )
    for path in candidates:
        if not path:
            continue
        try:
            _cudart_library_cache = ctypes.CDLL(path)
            return _cudart_library_cache
        except OSError:
            continue
    _cudart_lookup_failed = True
    return None


def _cuda_device_attribute(lib, attribute: int, device_index: int) -> Optional[int]:
    """``cudaDeviceGetAttribute``; None when it cannot be queried. Never fatal:
    an unknown attribute only means the UVA gather stays disabled."""
    value = ctypes.c_int()
    try:
        query = getattr(lib, "cudaDeviceGetAttribute")
        query.restype = ctypes.c_int
        query.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        if int(query(ctypes.byref(value), attribute, device_index)) != 0:
            return None
    except Exception:  # noqa: BLE001
        return None
    return value.value


@triton.jit
def _gather_gemma4_ple_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    num_rows,
    row_dim,
    BLOCK_D: tl.constexpr,
):
    """Copy one packed PLE row per token out of the pinned host table.

    ``weight_ptr`` is the table's *host* address: under unified virtual
    addressing the device reads page-locked host memory through that same
    pointer, so the gather needs no D2H copy of ``ids`` and no host-side
    ``index_select``. A token outside the table looks up row 0 (the pad row),
    which is what the non-offloaded lookup does with its mask. Row offsets are
    int64: E2B's table is 2.35e9 elements and overflows int32.
    """
    token = tl.program_id(0).to(tl.int64)
    token_id = tl.load(ids_ptr + token).to(tl.int64)
    bound = num_rows.to(tl.int64)
    row = tl.where((token_id >= 0) & (token_id < bound), token_id, 0)
    offsets = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offsets < row_dim
    table = weight_ptr.to(tl.int64).to(tl.pointer_type(output_ptr.dtype.element_ty))
    values = tl.load(table + row * row_dim + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + token * row_dim + offsets, values, mask=mask)


class Gemma4PinnedHostPleTable(nn.Module):
    """CPU-pinned PLE table that the device reads directly where UVA allows it.

    ``--ple-offload-embedding`` keeps the per-layer embedding table
    (E2B: 262144 x 8960 fp16 ~ 4.7 GiB) out of device memory. Two routes turn
    that table into a step's PLE rows:

    ``uva_lookup_enabled`` (preferred)
        Under unified virtual addressing the device reads page-locked host
        memory at the address the CPU uses, so ``gather_rows()`` launches one
        Triton kernel that copies the rows out of the pinned table using the
        ``input_ids`` that are already on the GPU. Nothing returns to the host:
        no ``input_ids.to("cpu")`` (that D2H sync is what stalled the overlap
        scheduler and cost 5-7% TPOT), no CPU ``index_select``, and
        ``prepare()`` does no work at all. The kernel reads the same
        ``input_ids`` the word embedding already reads inside a CUDA graph, so
        capture and replay are exactly as safe as they are there.

    staging fallback
        Where the init probe refuses the UVA route, ``prepare()`` gathers the
        requested rows on CPU and streams them into a static GPU staging buffer
        on a dedicated CUDA stream (``non_blocking=True``); the forward then
        reads the staging buffer, so CUDA graphs capture the lookup without any
        host-side work inside the graph. Its two pinned host slots form a small
        ring so an in-flight host->device copy is never overwritten by the next
        step's CPU gather; a slot is only reused after its copy-completion event
        has fired (``query()`` is free in the common case where the copy
        already finished).

    The embedding scale (``sqrt(hidden_size_per_layer_input)``) is baked into
    the host table at load time, so both routes emit pre-scaled rows and the
    forward needs no extra multiply; both copy table rows verbatim, so a token's
    PLE row is the same bits either way. Downstream RMSNorm / projection keep
    their FP32-accumulation paths on FP16 devices (e.g. the SM70 Triton
    kernels).
    """

    # None picks the route with the init probe below; False always stages on
    # the host; True demands the UVA gather and fails the boot when this
    # host/device pair cannot do it. For tests and A/B measurements.
    FORCE_UVA_LOOKUP: ClassVar[Optional[bool]] = None

    # Column tile per program: 1024 fp16 = 2 KiB per read, which is enough
    # concurrent PCIe traffic to keep the link busy on a one-token decode step.
    _GATHER_BLOCK_D = 1024
    _GATHER_NUM_WARPS = 4

    def __init__(
        self,
        num_rows: int,
        row_dim: int,
        dtype: torch.dtype,
        embed_scale: float,
    ) -> None:
        super().__init__()
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Gemma 4 PLE offload requires a CUDA device for the async "
                "host->device staging stream."
            )
        from sglang.srt.layers.ple_host_table import allocate_ple_host_table

        self.num_rows = int(num_rows)
        self.row_dim = int(row_dim)
        self.embed_scale = float(embed_scale)
        # Page-locked host table: the whole point of the offload is that this
        # never touches device memory.
        host_table = allocate_ple_host_table(
            shape=(self.num_rows, self.row_dim), dtype=dtype, backend="pinned"
        )
        self.weight = nn.Parameter(host_table, requires_grad=False)
        self._device = torch.device("cuda", torch.cuda.current_device())
        self._staging_capacity = envs.SGLANG_GEMMA4_PLE_STAGING_TOKENS.get()
        # Static GPU staging buffer: fixed address, so CUDA graphs can read it
        # directly; never reallocated (a captured graph holds the address). Both
        # routes write the step's gathered rows here.
        self._staging_buffer = torch.empty(
            (self._staging_capacity, self.row_dim), dtype=dtype, device=self._device
        )
        # The staging fallback's pinned gather ring, allocated on first use so
        # the UVA route never pins the extra host memory.
        self._host_slots: Optional[List[torch.Tensor]] = None
        self._copy_stream = torch.cuda.Stream(device=self._device)
        self._slot_events = [torch.cuda.Event() for _ in range(2)]
        self._slot_index = 0
        self._active_rows: Optional[torch.Tensor] = None
        self._overflow_logged = False
        self._gather_block_d = min(
            self._GATHER_BLOCK_D, triton.next_power_of_2(self.row_dim)
        )
        self._gather_col_blocks = triton.cdiv(self.row_dim, self._gather_block_d)
        self._uva_lookup = self._init_uva_lookup()

    def load_checkpoint_weight(self, loaded_weight: torch.Tensor) -> None:
        """Fill the pinned host table from a checkpoint tensor, host-to-host.

        The table never routes through device memory: the copy (with any dtype
        conversion, e.g. bf16 checkpoint -> fp16 V100 runtime) happens on CPU,
        and ``embed_scale`` is baked in at the same time so the gathered rows
        come out pre-scaled (sqrt(hidden_size_per_layer_input)).
        """
        target = self.weight.data
        source = loaded_weight
        if source.device.type != "cpu":
            source = source.detach().cpu()
        if source.dtype != target.dtype:
            source = source.to(dtype=target.dtype)
        target.copy_(source)
        if self.embed_scale != 1.0:
            target.mul_(self.embed_scale)

    @property
    def uva_lookup_enabled(self) -> bool:
        """True when the device reads the pinned table itself (no host staging)."""
        return bool(self._uva_lookup)

    def prepare(self, input_ids: Optional[torch.Tensor]) -> None:
        """Stage this step's PLE rows: CPU gather + async host->device copy.

        Called by the ModelRunner's ``prepare_for_forward`` hook before every
        forward / CUDA-graph replay, outside the graph. The compute stream
        waits on the copy-completion event, so the model may read the staging
        buffer immediately.

        On the UVA route this is a no-op: ``gather_rows`` reads the rows on the
        device, so there is no ``input_ids.to("cpu")`` sync to stall the
        overlap scheduler and nothing to copy.
        """
        if input_ids is None:
            return
        if self._uva_lookup and input_ids.is_cuda:
            return
        num_tokens = input_ids.shape[0]
        if num_tokens == 0:
            return
        ids = input_ids if input_ids.device.type == "cpu" else input_ids.to("cpu")
        if ids.dtype != torch.long:
            ids = ids.long()
        # Out-of-vocab tokens look up row 0 (the pad row), matching the mask in
        # the non-offloaded lookup path (and the clamp in the UVA kernel).
        if int(ids.min()) < 0 or int(ids.max()) >= self.num_rows:
            ids = torch.where(
                (ids >= 0) & (ids < self.num_rows), ids, torch.zeros_like(ids)
            )
        slots = self._ensure_host_slots()
        slot = self._slot_index
        self._slot_index = (slot + 1) % len(slots)
        event = self._slot_events[slot]
        # Reuse a slot only after its previous H2D copy completed; query() is
        # free in the common case (the copy already finished).
        if event.query() is False:
            event.synchronize()
        if num_tokens <= self._staging_capacity:
            host_rows = slots[slot][:num_tokens]
        else:
            # Eager-only overflow (no CUDA graph can exceed the staging
            # capacity): a one-shot pageable host buffer.
            if not self._overflow_logged:
                self._overflow_logged = True
                logger.warning(
                    "Gemma 4 PLE offload: %d tokens exceed the %d-row staging "
                    "capacity; using a temporary host buffer for this step.",
                    num_tokens,
                    self._staging_capacity,
                )
            host_rows = torch.empty(
                (num_tokens, self.row_dim), dtype=self.weight.dtype, device="cpu"
            )
        torch.index_select(self.weight, 0, ids, out=host_rows)
        if num_tokens <= self._staging_capacity:
            gpu_rows = self._staging_buffer[:num_tokens]
        else:
            gpu_rows = torch.empty(
                (num_tokens, self.row_dim),
                dtype=self.weight.dtype,
                device=self._device,
            )
        stream = self._copy_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            gpu_rows.copy_(host_rows, non_blocking=True)
            event.record(stream)
        self._active_rows = gpu_rows
        torch.cuda.current_stream().wait_event(event)

    def gather_rows(self, input_ids: torch.Tensor) -> torch.Tensor:
        """This step's packed PLE rows, ``[tokens, row_dim]`` and pre-scaled.

        On the UVA route the rows are copied out of the pinned host table by a
        kernel that reads ``input_ids`` on the device and does the out-of-range
        clamping itself, so this is safe inside CUDA-graph capture and replay
        and never touches the host. Otherwise they are the rows ``prepare()``
        staged for this step.
        """
        ids = input_ids.reshape(-1)
        num_tokens = int(ids.numel())
        if num_tokens == 0:
            return self._staging_buffer[:0]
        if not self._uva_lookup:
            return self.rows(num_tokens)
        if not ids.is_cuda:
            # A caller that hands us host ids (warmup, tests): gather where the
            # ids are and copy the rows over. Correct, just not the fast route.
            rows = torch.index_select(self.weight, 0, self._clamp_to_rows(ids))
            return rows.to(self._device)
        if num_tokens <= self._staging_capacity:
            rows = self._staging_buffer[:num_tokens]
        else:
            # Past the staging capacity: a fresh buffer. Eagerly that is a
            # one-shot allocation; inside a capture it comes from the graph's
            # own pool, so replay keeps the address.
            rows = torch.empty(
                (num_tokens, self.row_dim),
                dtype=self.weight.dtype,
                device=self._device,
            )
        self._launch_gather(ids, rows)
        return rows

    def rows(self, num_tokens: int) -> torch.Tensor:
        """The staged PLE rows for ``num_tokens`` tokens (pre-scaled)."""
        rows = self._active_rows
        if rows is None or rows.shape[0] < num_tokens:
            if num_tokens <= self._staging_capacity:
                rows = self._staging_buffer[:num_tokens]
            else:
                rows = torch.empty(
                    (num_tokens, self.row_dim),
                    dtype=self.weight.dtype,
                    device=self._device,
                )
        return rows[:num_tokens]

    # -- route selection ----------------------------------------------------

    def _ensure_host_slots(self) -> List[torch.Tensor]:
        """The pinned ring the staging fallback gathers into. The UVA route
        never calls this, so it never pins the extra host memory."""
        if self._host_slots is None:
            self._host_slots = [
                torch.empty(
                    (self._staging_capacity, self.row_dim),
                    dtype=self.weight.dtype,
                    device="cpu",
                    pin_memory=True,
                )
                for _ in range(2)
            ]
        return self._host_slots

    def _clamp_to_rows(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(torch.long)
        return torch.where(
            (ids >= 0) & (ids < self.num_rows), ids, torch.zeros_like(ids)
        )

    def _launch_gather(self, ids: torch.Tensor, rows: torch.Tensor) -> None:
        if ids.dtype not in (torch.int32, torch.int64):
            ids = ids.to(torch.int64)
        _gather_gemma4_ple_from_pinned_kernel[(rows.shape[0], self._gather_col_blocks)](
            # The table's raw host address, exactly as the Qwen4-Exp PLE gather
            # passes its host table: under UVA that is also the device's
            # address for these pages, so no cudaHostGetDevicePointer
            # translation is needed (and it returns the same value anyway).
            self.weight.data_ptr(),
            ids,
            rows,
            self.num_rows,
            self.row_dim,
            BLOCK_D=self._gather_block_d,
            num_warps=self._GATHER_NUM_WARPS,
        )

    def _init_uva_lookup(self) -> bool:
        mode = self.FORCE_UVA_LOOKUP
        if mode is False:
            logger.info(
                "Gemma 4 PLE offload: staging rows on the host per step (forced)"
            )
            return False
        supported, reason = self._probe_uva_host_lookup()
        if supported:
            logger.info(
                "Gemma 4 PLE offload: the device reads the pinned table "
                "directly (%s); no per-step host staging or D2H sync",
                reason,
            )
            return True
        if mode is True:
            raise RuntimeError(
                "Gemma 4 PLE offload: UVA host lookup was required but is "
                f"unavailable ({reason}). Unset FORCE_UVA_LOOKUP to stage rows "
                "on the host instead."
            )
        logger.info(
            "Gemma 4 PLE offload: staging rows on the host per step (%s)", reason
        )
        return False

    def _probe_uva_host_lookup(self) -> Tuple[bool, str]:
        """May the device read this table's pages at ``weight.data_ptr()``?

        Every check fails *cleanly*: the probe kernel only runs once the runtime
        says the pointer is device-accessible at that address, because
        dereferencing memory the device cannot reach faults the CUDA context
        instead of raising.
        """
        if torch.version.cuda is None:
            return False, "not a CUDA build"
        device_index = self._device.index
        try:
            major = torch.cuda.get_device_capability(device_index)[0]
        except Exception as exc:  # noqa: BLE001
            return False, f"capability query failed ({exc})"
        if major < 2:
            return False, f"sm_{major}0 has no unified virtual addressing"
        lib = _load_cudart_library()
        if lib is None:
            return False, "libcudart not found"
        if (
            _cuda_device_attribute(
                lib,
                _CUDA_DEV_ATTR_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
                device_index,
            )
            == 0
        ):
            # Windows/WDDM and pre-UVA setups land here: the device cannot read
            # page-locked host memory at the CPU address. Refuse before any
            # kernel touches it, which would fault the whole context.
            return False, "device cannot read page-locked host memory"
        # The check that settles it, and it cannot crash: the runtime answers
        # with an error code when the table is not device-accessible, and UVA is
        # exactly the case where the device pointer it hands back equals the
        # host pointer.
        try:
            device_ptr = ctypes.c_void_p()
            get_device_pointer = getattr(lib, "cudaHostGetDevicePointer")
            get_device_pointer.restype = ctypes.c_int
            get_device_pointer.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_uint,
            ]
            rc = int(
                get_device_pointer(
                    ctypes.byref(device_ptr),
                    ctypes.c_void_p(self.weight.data_ptr()),
                    0,
                )
            )
        except Exception as exc:  # noqa: BLE001
            return False, f"cudaHostGetDevicePointer unavailable ({exc})"
        if rc != 0:
            self._clear_cudart_error(lib)
            return False, f"cudaHostGetDevicePointer returned {rc}"
        if not device_ptr.value:
            return False, "cudaHostGetDevicePointer returned a null pointer"
        if device_ptr.value != self.weight.data_ptr():
            return False, "host and device addresses differ (no UVA)"
        ok, detail = self._probe_gather_kernel()
        if not ok:
            return False, detail
        return True, "page-locked table readable from the device"

    @staticmethod
    def _clear_cudart_error(lib) -> None:
        """A failed runtime call leaves the last error set, which torch's next
        launch check would raise; read it here to clear it."""
        try:
            lib.cudaGetLastError()
        except Exception:  # noqa: BLE001
            pass

    def _probe_gather_kernel(self) -> Tuple[bool, str]:
        """Read a few rows through the very kernel the forward will use and
        compare them with the host table, bit for bit. A few KiB, once per boot;
        it also compiles the kernel now, so nothing compiles during a capture.
        """
        last_row = min(1, self.num_rows - 1)
        bits = _INT_VIEW_OF[self.weight.dtype.itemsize]
        try:
            ids = torch.tensor(
                [last_row, -1, self.num_rows], dtype=torch.int64, device=self._device
            )
            rows = torch.empty(
                (3, self.row_dim), dtype=self.weight.dtype, device=self._device
            )
            self._launch_gather(ids, rows)
            torch.cuda.synchronize()
            # Compare bits, not values: a row may hold NaN payloads.
            table = self.weight.data
            for got, want in (
                (rows[0], table[last_row]),
                (rows[1], table[0]),  # id -1 clamps to the pad row
                (rows[2], table[0]),  # id == num_rows clamps too
            ):
                want_bits = want.detach().reshape(-1).view(bits)
                if not torch.equal(got.cpu().view(bits), want_bits):
                    return False, "the rows the device read differ from the table"
        except Exception as exc:  # noqa: BLE001
            return False, f"probe gather failed ({exc})"
        return True, "probe gather matched the table"


class Gemma4TextModel(PreTrainedModel):
    def __init__(
        self,
        config: Gemma4TextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config)
        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.padding_idx = getattr(config, "pad_token_id", None)
        self.pp_group = get_parallel().pp_group

        # Token / per-layer embedding tables and the per-layer projection only
        # produce activations consumed at the model entry, so they live on the
        # first PP rank only.  Other ranks substitute PPMissingLayer so that
        # parameter iteration still works (load_weights skips them explicitly).
        self.hidden_size = config.hidden_size
        self.hidden_size_per_layer_input = (
            getattr(config, "hidden_size_per_layer_input", None) or 0
        )
        self.vocab_size_per_layer_input = (
            getattr(config, "vocab_size_per_layer_input", None) or config.vocab_size
        )

        # PLE-enabled variants (E2B/E4B) forward `per_layer_inputs` through
        # the PP proxy, but cuda_graph_runner hardcodes the proxy schema to
        # {hidden_states, residual} and silently drops any extra keys at
        # replay time.  Empirically this corrupts E4B output to garbage on
        # non-first PP ranks (eager path produces correct output and
        # GSM8K ~0.92, cuda-graph path emits token soup).  Refuse the
        # combination until the runner becomes schema-aware; users can run
        # PP + PLE eagerly with CUDA graphs disabled on both phases.
        if self.pp_group.world_size > 1 and self.hidden_size_per_layer_input > 0:
            sa = get_server_args()
            if sa is not None and not cuda_graph_fully_disabled():
                raise ValueError(
                    "Pipeline parallelism is currently incompatible with "
                    "per-layer-input (PLE) embeddings under CUDA graph: "
                    "the runner's PP proxy schema is hardcoded to "
                    "{hidden_states, residual} and silently drops "
                    "per_layer_inputs, corrupting per-layer contributions on "
                    "non-first PP ranks. Workarounds: (a) pass "
                    "--cuda-graph-backend-decode disabled "
                    "--cuda-graph-backend-prefill disabled to fall back to "
                    "eager execution, or (b) use tensor parallelism "
                    "(--tp-size) instead of PP."
                )

        if self.pp_group.is_first_rank:
            self.embed_tokens = make_gemma4_embedding(
                config.vocab_size,
                config.hidden_size,
                self.padding_idx,
                embed_scale=self.config.hidden_size**0.5,  # embedded normalizer
                quant_config=quant_config,
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.ple_offload_enabled = False
        if (
            self.pp_group.is_first_rank
            and self.hidden_size_per_layer_input
            and self.hidden_size_per_layer_input > 0
        ):
            if bool(getattr(config, "ple_offload_embedding", False)):
                if quant_config is not None:
                    raise ValueError(
                        "PLE offload (--ple-offload-embedding) requires an "
                        "unquantized PLE table; drop the quantization config "
                        "or the offload flag."
                    )
                # Pre-Ampere (e.g. V100) runs the fp16 code path; keep the
                # table in the runtime dtype even if a bf16 default sneaks in.
                ple_dtype = torch.get_default_dtype()
                if (
                    torch.cuda.is_available()
                    and torch.cuda.get_device_capability()[0] < 8
                    and ple_dtype == torch.bfloat16
                ):
                    ple_dtype = torch.float16
                self.ple_offload_enabled = True
                self.embed_tokens_per_layer = Gemma4PinnedHostPleTable(
                    num_rows=self.vocab_size_per_layer_input,
                    row_dim=config.num_hidden_layers
                    * self.hidden_size_per_layer_input,
                    dtype=ple_dtype,
                    embed_scale=self.hidden_size_per_layer_input**0.5,
                )
            else:
                self.embed_tokens_per_layer = make_gemma4_embedding(
                    self.vocab_size_per_layer_input,
                    config.num_hidden_layers * self.hidden_size_per_layer_input,
                    self.padding_idx,
                    embed_scale=self.hidden_size_per_layer_input**0.5,
                    quant_config=quant_config,
                )

            self.per_layer_model_projection = ReplicatedLinear(
                self.hidden_size,
                config.num_hidden_layers * self.hidden_size_per_layer_input,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("per_layer_model_projection", prefix),
            )

            self.per_layer_projection_norm = RMSNorm(
                self.hidden_size_per_layer_input,
                config.rms_norm_eps,
            )
            self.per_layer_input_scale = torch.rsqrt(torch.tensor(2.0))
            self.per_layer_projection_scale = torch.tensor(
                config.hidden_size**-0.5,
            )
        else:
            self.embed_tokens_per_layer = None
            self.per_layer_model_projection = None
            self.per_layer_projection_norm = None
            self.per_layer_input_scale = None
            self.per_layer_projection_scale = None

        _declare_k_eq_v_qkv_shards(config, quant_config, add_prefix("layers", prefix))
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: Gemma4DecoderLayer(
                layer_id=idx,
                config=config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
            stage_facts=lambda idx: Gemma4DecoderLayer.stage_facts(config, idx),
        )

        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.layers_to_capture = []
        self._ar_fusion = self._maybe_init_ar_fusion(config)
        self.post_init()

    # Block-FP8 linears that take the fused site's pre-quantized (fp8, scales)
    # input (see compressed_tensors_w8a8_fp8.apply_weights). The FlashInfer hybrid
    # qualifies because it hands a pre-quantized (input_scale != None) call back to
    # DeepGEMM, so on H20 -- where ``auto`` resolves to it -- enabling this fusion
    # still works instead of being dropped.
    _AR_FUSION_LINEARS = (
        "deepgemm_w8a8_block_fp8_linear_with_fallback",
        "flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback",
        "triton_w8a8_block_fp8_linear",
    )

    @classmethod
    def _ar_fusion_linear_reason(cls, layers) -> Optional[str]:
        """Why a layer's qkv_proj or gate_up_proj cannot take the fused site's
        output, or None when every consumer in ``layers`` can."""
        for i, layer in enumerate(layers):
            for name, proj in (
                ("qkv_proj", layer.self_attn.qkv_proj),
                ("gate_up_proj", layer.mlp.gate_up_proj),
            ):
                scheme = getattr(proj, "scheme", None)
                linear = getattr(scheme, "w8a8_block_fp8_linear", None)
                linear_name = getattr(getattr(linear, "func", linear), "__name__", "")
                if linear_name not in cls._AR_FUSION_LINEARS:
                    return (
                        f"layer {i} {name}: block-FP8 linear "
                        f"{linear_name or 'missing'} takes no pre-quantized input"
                    )
                # The fused site emits per-token-group scales, one per K/128
                # columns; a [*, 32] weight layout would read them as K/32.
                block = getattr(scheme, "weight_block_size", None)
                if block is not None and list(block)[1] != 128:
                    return (
                        f"layer {i} {name}: weight scales are K/{list(block)[1]}, "
                        f"the fused site produces K/128"
                    )
        return None

    def _maybe_init_ar_fusion(
        self, config
    ) -> Optional["gemma4_ar_fusion.Gemma4ArFusion"]:
        """The fused all-reduce sites (layers/communication/gemma4_ar_fusion.py)
        when requested and this model fits them."""
        if not gemma4_ar_fusion.requested():
            return None
        layers = self.layers[self.start_layer : self.end_layer]
        dtype = layers[0].input_layernorm.weight.dtype
        linear_reason = self._ar_fusion_linear_reason(layers)
        reasons = [
            why
            for bad, why in (
                (self.pp_group.world_size != 1, "pipeline parallel"),
                (self.hidden_size_per_layer_input > 0, "per-layer embeddings"),
                (Gemma4DecoderLayer._enable_moe_block(config), "MoE block"),
                # the kernel reads bf16 residual rows and norm weights
                (dtype != torch.bfloat16, f"dtype {dtype} (needs bfloat16)"),
                # the adapter GEMMs take a bf16 tensor, not (fp8, scales)
                (get_lora().enable_lora, "LoRA"),
                (linear_reason is not None, linear_reason),
            )
            if bad
        ]
        if reasons:
            logger.warning("SGLANG_GEMMA4_AR_FUSION=1 ignored: %s", ", ".join(reasons))
            return None
        return gemma4_ar_fusion.Gemma4ArFusion.create(
            config.hidden_size, config.rms_norm_eps
        )

    def _ar_fusion_applies(
        self, forward_batch, num_tokens, per_layer_inputs, pp_proxy_tensors
    ) -> bool:
        mode = forward_batch.forward_mode
        return (
            (mode in (ForwardMode.DECODE, ForwardMode.EXTEND) or mode.is_mixed())
            and self._ar_fusion.applies(num_tokens)
            and per_layer_inputs is None
            and pp_proxy_tensors is None
            and not self.layers_to_capture
            and not get_forward().sp_active
        )

    def _forward_ar_fusion(
        self, positions, forward_batch, input_embeds
    ) -> torch.Tensor:
        """The layer stack with every TP all-reduce + epilogue as one fused site.

        This rank keeps only its own rows of the residual stream; each site
        returns the next GEMM's FP8 input for all rows. o_proj and down_proj
        write their partial sums straight into the site's symmetric buffer. Rounded
        to bf16 where Hugging Face's layer rounds.
        """
        fusion = self._ar_fusion
        kind = "decode" if forward_batch.forward_mode.is_decode() else "extend"
        if kind not in fusion.used:
            fusion.used.add(kind)
            logger.info(
                "gemma4 all-reduce fusion: first fused %s forward (%d tokens)",
                kind,
                input_embeds.shape[0],
            )
        num_tokens = input_embeds.shape[0]
        row0, rows = fusion.rows(num_tokens)
        # Safe to overwrite between sites: a site returns only after every rank
        # has read this buffer (the kernel's closing barrier).
        partial_out = fusion.partial_out(num_tokens)
        residual = input_embeds[row0 : row0 + rows].clone()
        x = self.layers[self.start_layer].input_layernorm(input_embeds)
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            h = layer.self_attn(
                positions=positions,
                hidden_states=x,
                forward_batch=forward_batch,
                output_tensor=partial_out,
            )
            x = fusion.site(
                h,
                residual,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                None,
            )
            h = layer.mlp(x, output_tensor=partial_out)
            if idx + 1 < self.end_layer:
                x = fusion.site(
                    h,
                    residual,
                    layer.post_feedforward_layernorm.weight,
                    self.layers[idx + 1].input_layernorm.weight,
                    layer.layer_scalar,
                )
            else:
                x = fusion.final(
                    h,
                    residual,
                    layer.post_feedforward_layernorm.weight,
                    layer.layer_scalar,
                )
        return self.norm(x)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def prepare_ple_inputs(self, input_ids: Optional[torch.Tensor]) -> None:
        """Stage this step's PLE rows for the offload path (no-op otherwise).

        On the UVA route there is nothing to prepare: the rows are gathered on
        the device by ``get_per_layer_inputs``, so this hook no longer has to
        sync ``input_ids`` to the host in front of the overlap scheduler.
        """
        if self.ple_offload_enabled:
            self.embed_tokens_per_layer.prepare(input_ids)

    @property
    def ple_uva_lookup_enabled(self) -> bool:
        """True when the offloaded PLE table is gathered by the device itself.

        Multimodal wrappers use this to skip host-side staging -- and its
        ``input_ids.to("cpu")`` sync -- in their own ``prepare_for_forward``.
        """
        return bool(
            self.ple_offload_enabled
            and getattr(self.embed_tokens_per_layer, "uva_lookup_enabled", False)
        )

    def get_per_layer_inputs(self, input_ids: torch.LongTensor) -> torch.Tensor:
        if self.embed_tokens_per_layer is None:
            return None

        if self.ple_offload_enabled:
            # Offload path: on the UVA route the kernel copies the rows out of
            # the pinned host table itself (no per-step D2H sync of input_ids);
            # otherwise prepare_ple_inputs() staged this step's rows on the
            # host. embed_scale is baked into the host table, so no extra
            # multiply is needed here.
            rows = self.embed_tokens_per_layer.gather_rows(input_ids)
            return rows.reshape(
                *input_ids.shape,
                self.config.num_hidden_layers,
                self.hidden_size_per_layer_input,
            )

        # Handle out-of-vocab tokens for PLE (vocab_size_per_layer_input may
        # be smaller than the main vocab_size). Following Gemma3n pattern.
        per_layer_inputs_mask = torch.logical_and(
            input_ids >= 0,
            input_ids < self.vocab_size_per_layer_input,
        )
        per_layer_inputs_tokens = torch.where(
            per_layer_inputs_mask, input_ids, torch.zeros_like(input_ids)
        )

        # Get packed per-layer embeddings: (num_tokens, total_ple_dim)
        per_layer_embeds = self.embed_tokens_per_layer(per_layer_inputs_tokens)

        # Apply embed_scale (sqrt of per-layer hidden dim)
        # Already done in embedding layer
        # per_layer_embeds = per_layer_embeds * self.embed_scale_per_layer

        # Reshape to (num_tokens, num_layers, hidden_size_per_layer_input)
        per_layer_embeds = per_layer_embeds.reshape(
            *input_ids.shape,
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )
        return per_layer_embeds

    def project_per_layer_inputs(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project inputs_embeds and combine with per_layer_inputs.

        Following HF/Gemma3n reference:
        1. Project inputs_embeds: hidden_size → total_ple_dim
        2. Scale by hidden_size^{-0.5} (Gemma4ScaledLinear w_scale)
        3. Reshape to (num_tokens, num_layers, per_layer_dim)
        4. Normalize with per_layer_projection_norm
        5. Combine: (projection + per_layer_inputs) * 1/sqrt(2)
        """
        if self.per_layer_model_projection is None:
            return None

        # Project from hidden_size to total_ple_dim
        per_layer_projection, _ = self.per_layer_model_projection(inputs_embeds)

        # Apply w_scale (HF: Gemma4ScaledLinear with w_scale=hidden_size^{-0.5})
        per_layer_projection = per_layer_projection * self.per_layer_projection_scale

        # Reshape to (num_tokens, num_layers, hidden_size_per_layer_input)
        per_layer_projection = per_layer_projection.reshape(
            *inputs_embeds.shape[:-1],
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )

        # Normalize
        per_layer_projection = self.per_layer_projection_norm(per_layer_projection)

        if per_layer_inputs is None:
            return per_layer_projection

        # Combine: (projection + per_layer_inputs) * scale
        return (per_layer_projection + per_layer_inputs) * self.per_layer_input_scale

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        per_layer_inputs: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        **kwargs,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]], PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                if input_ids is None:
                    raise ValueError("input_ids or input_embeds is required")
                input_embeds = self.embed_tokens(input_ids)
            # Prefill graphs supply embeddings and IDs for the per-layer table.
            if per_layer_inputs is None and input_ids is not None:
                per_layer_inputs = self.get_per_layer_inputs(input_ids)
            per_layer_inputs = self.project_per_layer_inputs(
                input_embeds, per_layer_inputs
            )
            if self._ar_fusion is not None and self._ar_fusion_applies(
                forward_batch, input_embeds.shape[0], per_layer_inputs, pp_proxy_tensors
            ):
                return self._forward_ar_fusion(positions, forward_batch, input_embeds)
            hidden_states = input_embeds
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None, (
                "pp_proxy_tensors is required on non-first PP ranks"
            )
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )
            # PLE inputs were computed on rank 0 and forwarded along the
            # pipeline; non-PLE models simply omit the key.
            per_layer_inputs = pp_proxy_tensors.tensors.get("per_layer_inputs", None)

        aux_hidden_states = AuxHiddenStateList()
        num_layers = self.config.num_hidden_layers

        for layer_idx in range(self.start_layer, self.end_layer):
            if per_layer_inputs is not None:
                per_layer_input = per_layer_inputs[:, layer_idx, :]
            else:
                per_layer_input = None
            hidden_states = self.layers[layer_idx](
                positions=positions,
                hidden_states=hidden_states,
                per_layer_input=per_layer_input,
                forward_batch=forward_batch,
                capture_output=aux_hidden_states.capture
                if layer_idx in self.layers_to_capture
                else None,
                **kwargs,
            )

        if not self.pp_group.is_last_rank:
            # Each layer writes the whole stream at its FFN exit, so it goes as
            # hidden_states alone. cuda_graph_runner allocates a fixed PP-proxy
            # schema of {hidden_states, residual} and KeyErrors if a model
            # omits a key, so a zero placeholder fills the residual; the
            # receiving stage never reads it.
            proxy = residual_batch.to_pp(hidden_states, forward_batch).tensors
            proxy["residual"] = torch.zeros_like(hidden_states)
            if per_layer_inputs is not None:
                proxy["per_layer_inputs"] = per_layer_inputs
            return PPProxyTensors(proxy)

        # Capture the output of the last layer if requested.
        # layers_to_capture uses +1 offset, so num_layers means
        # "output of the last layer" which is only available after the loop.
        if num_layers in self.layers_to_capture:
            aux_hidden_states.append(hidden_states)

        hidden_states = residual_batch.final_norm(
            hidden_states, forward_batch, self.norm
        )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states


class Gemma4ForCausalLM(PreTrainedModel):
    config_class = Gemma4TextConfig
    # Linear weights are not read or rewritten before process_weights_after_loading
    # (QuantizationConfig.model_quantize_while_loading).
    quantize_while_loading = True
    base_model_prefix = "language_model"
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_rep"}

    # BitandBytes specific attributes
    default_bitsandbytes_target_modules = [
        ".gate_proj.",
        ".down_proj.",
        ".up_proj.",
        ".q_proj.",
        ".k_proj.",
        ".v_proj.",
        ".o_proj.",
    ]
    bitsandbytes_stacked_params_mapping = {
        # shard_name, weight_name, index
        "q_proj": ("qkv_proj", 0),
        "k_proj": ("qkv_proj", 1),
        "v_proj": ("qkv_proj", 2),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    def __init__(
        self,
        config: Gemma4TextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config)
        self.pp_group = get_parallel().pp_group
        self.config = config
        self.quant_config = quant_config
        self._shared_vocab_tp_group = _resolve_linear_group("tp")

        self.model = Gemma4TextModel(
            config=config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.logits_processor = LogitsProcessor(config)

        # tie_word_embeddings ties lm_head to embed_tokens, but with PP those
        # tensors live on opposite ranks (first vs last).  In the PP > 1 case
        # we materialize a real ParallelLMHead on the last rank and route the
        # checkpoint's embed_tokens.weight into it during load_weights.
        if self.pp_group.world_size == 1 and self.config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        elif self.pp_group.is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("lm_head", prefix),
            )
        else:
            self.lm_head = PPMissingLayer()

        self.capture_aux_hidden_states = False
        self.post_init()

    def tie_weights(self, *args, **kwargs):
        # HF's PreTrainedModel.tie_weights uses ``_tied_weights_keys`` to bind
        # ``lm_head.weight`` to ``model.embed_tokens.weight``.  Under PP those
        # tensors live on different ranks (embed on first, head on last) and
        # the missing side is a PPMissingLayer with no ``weight`` attribute,
        # which makes the default tie_weights crash.  load_weights routes the
        # checkpoint embedding into lm_head explicitly, so the tie is a no-op
        # here when PP is active.
        if self.pp_group.world_size > 1:
            return
        if isinstance(self.model.embed_tokens, Gemma4GGUFEmbedding):
            # The head already shares the packed embedding module.
            return
        super().tie_weights(*args, **kwargs)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def prepare_for_forward(self, forward_batch: ForwardBatch) -> None:
        # Stage the PLE rows (CPU gather + async host->device copy on a
        # dedicated stream) before the forward / CUDA-graph replay reads them.
        # No-op without --ple-offload-embedding.
        if self.model.ple_offload_enabled:
            self.model.prepare_ple_inputs(forward_batch.input_ids)

    def get_attention_sliding_window_size(self):
        return get_attention_sliding_window_size(self.config)

    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def get_dflash_noise_embedding_scale(self) -> float:
        # DFlash drafts are trained on the raw embedding table (SpecForge, vLLM),
        # while embed_tokens multiplies by sqrt(hidden_size) in forward. Read it
        # from the config: under PP the draft sits on the last stage, where
        # embed_tokens is a PPMissingLayer.
        return 1.0 / self.config.hidden_size**0.5

    def set_dflash_layers_to_capture(self, layer_ids: list[int]):
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = [val + 1 for val in layer_ids]

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        per_layer_inputs: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        **kwargs,
    ) -> Union[LogitsProcessor, PPProxyTensors]:
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            per_layer_inputs,
            pp_proxy_tensors=pp_proxy_tensors,
            **kwargs,
        )

        if not self.pp_group.is_last_rank:
            # `hidden_states` here is actually a PPProxyTensors handed off to
            # the next stage; logits processing only happens on the last rank.
            return hidden_states

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def _get_k_eq_v_layers(self) -> set:
        """Return set of layer indices where attention_k_eq_v applies (full-attention layers)."""
        if not getattr(self.config, "attention_k_eq_v", False):
            return set()
        return {
            i for i, lt in enumerate(self.config.layer_types) if lt == "full_attention"
        }

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        fused_expert_params_mapping = [
            # (param_name, ckpt_weight_name, shard_ids)
            # gate_up_proj is fused [E, 2*I, H] — chunk into w1 (gate) + w3 (up)
            ("experts.w13_weight", "experts.gate_up_proj", ("w1", "w3")),
            ("experts.w2_weight", "experts.down_proj", ("w2",)),
        ]
        # Dense subclasses (e.g. the Gemma4 MTP assistant) reuse this.
        num_experts = getattr(self.config, "num_experts", None) or 0

        # Per-expert checkpoint format used by compressed-tensors / FP8
        # (e.g. RedHatAI/*-FP8-Dynamic) and by ModelOpt NVFP4
        # (e.g. nvidia/Gemma-4-*-NVFP4). Each expert is stored as a
        # separate key with shape (out, in):
        #   experts.<id>.{gate,up,down}_proj.{weight,weight_scale,
        #                                     weight_scale_2,input_scale}
        # `make_expert_params_mapping` emits tuples whose `weight_name` ends
        # in a trailing dot, so the standard `name.replace(weight_name,
        # param_name)` collapses every suffix uniformly to the fused
        # FusedMoE params (experts.w13_*, experts.w2_*).
        per_expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts,
            )
            if num_experts
            else []
        )

        k_eq_v_layers = self._get_k_eq_v_layers()

        params_dict = dict(self.named_parameters())
        params_dict.update(dict(self.named_buffers()))
        non_persistent_buffers: Set[str] = set()
        for mod_name, mod in self.named_modules():
            for buf_name in getattr(mod, "_non_persistent_buffers_set", set()):
                full = f"{mod_name}.{buf_name}" if mod_name else buf_name
                non_persistent_buffers.add(full)

        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            name = name.replace("model.language_model.", "model.")

            # HF has router.per_expert_scale and experts.* on the decoder layer;
            # remap into our moe.* subtree since Gemma4MoE owns both.
            name = name.replace(".router.per_expert_scale", ".moe.per_expert_scale")
            if ".experts." in name and ".moe.experts." not in name:
                name = name.replace(".experts.", ".moe.experts.")

            if pp_filter_load_weight(
                name,
                loaded_weight,
                pp_group=self.pp_group,
                start_layer=self.model.start_layer,
                end_layer=self.model.end_layer,
                params_dict=params_dict,
                loaded_params=loaded_params,
                tie_word_embeddings=self.config.tie_word_embeddings,
                embed_weight_name="model.embed_tokens.weight",
                first_rank_only_patterns=(
                    "embed_tokens",
                    "per_layer_model_projection",
                    "per_layer_projection_norm",
                ),
                last_rank_only_prefixes=("model.norm.", "lm_head."),
            ):
                continue

            # --ple-offload-embedding: stream the PLE table straight into the
            # CPU pinned host tensor (host-to-host copy, never via VRAM), and
            # bake in embed_scale at the same time.
            if (
                name == "model.embed_tokens_per_layer.weight"
                and self.model.ple_offload_enabled
            ):
                self.model.embed_tokens_per_layer.load_checkpoint_weight(
                    loaded_weight
                )
                loaded_params.add(name)
                continue

            # attention_k_eq_v: full-attention layers have no v_proj in the
            # checkpoint (K and V share weights).  When we see a k_proj weight
            # for one of these layers, load it into both the "k" and "v" shards
            # of the fused QKV so the forward produces v_raw == k_raw.
            should_dup_k_to_v = (
                ".k_proj." in name
                and k_eq_v_layers
                and (m := re.search(r"layers\.(\d+)\.", name)) is not None
                and int(m.group(1)) in k_eq_v_layers
            )

            # MoE expert weights checked first (gate_up_proj contains "up_proj"
            # which would false-match the stacked dense MLP mapping).
            orig_name = name

            # 1) Per-expert checkpoint layout (compressed-tensors FP8 like
            #    RedHatAI/*-FP8-Dynamic, ModelOpt NVFP4 like
            #    nvidia/Gemma-4-*-NVFP4): experts.<id>.{gate,up,down}_proj.*
            #    The trailing dot in `weight_name` lets a single mapping fold
            #    weight, weight_scale, weight_scale_2, and input_scale into
            #    their corresponding fused FusedMoE params (experts.w13_*,
            #    experts.w2_*).
            for (
                param_name,
                weight_name,
                expert_id,
                shard_id,
            ) in per_expert_params_mapping:
                if weight_name not in orig_name:
                    continue
                name = orig_name.replace(weight_name, param_name)
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(
                    param,
                    loaded_weight,
                    name,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
                loaded_params.add(name)
                break
            else:
                # 2) BF16 fused checkpoint layout: experts.gate_up_proj is a
                #    [E, 2*I, H] tensor that needs per-expert chunking into
                #    w1 (gate) and w3 (up).
                for param_name, weight_name, shard_ids in fused_expert_params_mapping:
                    name = orig_name
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    for i in range(num_experts):
                        chunks = loaded_weight[i].chunk(len(shard_ids), dim=0)
                        for chunk, sid in zip(chunks, shard_ids):
                            weight_loader(param, chunk, name, sid, i)
                    loaded_params.add(name)
                    break
                else:
                    for param_name, weight_name, shard_id in stacked_params_mapping:
                        name = orig_name
                        if weight_name not in name:
                            continue
                        name = name.replace(weight_name, param_name)
                        if name not in params_dict:
                            continue
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        weight_loader(param, loaded_weight, shard_id)
                        if should_dup_k_to_v:
                            weight_loader(param, loaded_weight, "v")
                        loaded_params.add(name)
                        break
                    else:
                        name = orig_name
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        name = maybe_remap_kv_scale_name(name, params_dict)
                        if name is None:
                            continue
                        if name not in params_dict:
                            continue
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                        loaded_params.add(name)
        unloaded_params = params_dict.keys() - loaded_params
        if unloaded_params:
            param_names = set(dict(self.named_parameters()).keys())
            buckets = {
                logging.WARNING: (
                    "Some weights are not initialized from checkpoints",
                    lambda p: p in param_names,
                ),
                logging.INFO: (
                    "Persistent buffers not in checkpoint (using default init)",
                    lambda p: p not in param_names and p not in non_persistent_buffers,
                ),
                logging.DEBUG: (
                    "Non-persistent buffers not in checkpoint (expected)",
                    lambda p: p in non_persistent_buffers,
                ),
            }
            for level, (msg, pred) in buckets.items():
                names = sorted(p for p in unloaded_params if pred(p))
                if names:
                    logger.log(level, "%s: %s", msg, names)
        return loaded_params

    def _shard_weight(
        self, weight: torch.Tensor, *, draft_embedding=None
    ) -> torch.Tensor:
        group = self._shared_vocab_tp_group
        if draft_embedding is not None:
            group = (
                draft_embedding.tp_group
                if isinstance(draft_embedding, VocabParallelEmbedding)
                else None
            )
        tp_rank, tp_size = get_group_rank_size(group)
        if tp_size <= 1:
            return weight
        shard_size = (weight.shape[0] + tp_size - 1) // tp_size
        return weight[tp_rank * shard_size : (tp_rank + 1) * shard_size]

    def get_embed_and_head(self, *, draft_embedding=None):
        if self.pp_group.world_size > 1:
            # Under PP, embed_tokens lives on the first rank and lm_head on
            # the last; neither rank holds both tensors, so we can't return
            # the pair locally without a cross-stage gather.  Callers (RL
            # weight sync, remote weight loader) currently assume a
            # single-rank view — fail loudly rather than dereference a
            # PPMissingLayer.
            raise NotImplementedError(
                "get_embed_and_head() is not implemented for Gemma4ForCausalLM "
                "under pipeline parallelism. embed_tokens lives on the first "
                "PP rank and lm_head on the last; use --pp-size 1 if you "
                "need this API."
            )
        embed = self._shard_weight(
            self.model.embed_tokens.weight, draft_embedding=draft_embedding
        )
        head = self._shard_weight(self.lm_head.weight, draft_embedding=draft_embedding)
        return embed, head

    def get_embed_and_head_for_draft(self, draft_embedding):
        return self.get_embed_and_head(draft_embedding=draft_embedding)

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        configure_eagle3_capture(self, layer_ids)


EntryClass = Gemma4ForCausalLM
