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

import logging
from array import array
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_position_ids,
    get_vision_window_index,
)

from sglang.media_input.vision_grid import permute_inv
from sglang.srt.distributed.communication_op import tensor_model_parallel_all_reduce
from sglang.srt.distributed.parallel_state import get_tp_group
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    ReplicatedParallelGroup,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.qk_norm import apply_qk_norm
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    require_vision_tower,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.auto_loader import STANDARD_STACKED_MAPPING, WeightsMapper
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from sglang.srt.runtime_context import get_parallel, should_skip_vision_tower
from sglang.srt.utils import is_cpu, is_cuda

_is_cuda = is_cuda()
_is_cpu = is_cpu()

if _is_cuda:
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
elif _is_cpu:
    _fused_sigmoid_mul_cpu = torch.ops.sgl_kernel.fused_sigmoid_mul_cpu

    def fused_sigmoid_mul(x, gate, inplace=True):
        if not inplace:
            x = x.clone()
        _fused_sigmoid_mul_cpu(x, gate)
        return x


logger = logging.getLogger(__name__)

# The four per-layer norms whose checkpoint weight is an offset from 1.0.
_OFFSET_NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attn_norm.weight",
    "post_attention_layernorm.weight",
    "post_ffn_norm.weight",
)

_VISION_WEIGHT_PREFIXES = (
    "vision_encoder.",
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
    "perception_emb_norm.",
)

# Shared by _vendor_weight_name and hf_to_sglang_mapper;
# a rule missing from one silently breaks the other.
_VENDOR_TO_SGLANG = WeightsMapper(
    orig_to_new_prefix={
        "model.language_model.": "model.",
        # The vision modules hang off the entry class, not off ``model``.
        "model.vision_": "vision_",
    },
    # Only the first matching substring is applied; keep these non-overlapping.
    orig_to_new_substr={
        "post_attention_layernorm": "post_attn_norm",
        "pre_feedforward_layernorm": "post_attention_layernorm",
        "post_feedforward_layernorm": "post_ffn_norm",
        "self_attn.gate_proj": "self_attn.output_gate_proj",
    },
)


def _vendor_weight_name(name: str) -> str:
    return _VENDOR_TO_SGLANG.apply_list([name])[0]


def get_attention_sliding_window_size(config) -> int:
    return config.sliding_window - 1


class MuseGlimmerMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        if config.hidden_act != "silu":
            raise ValueError(
                f"Muse Glimmer expects hidden_act=silu, got {config.hidden_act}"
            )
        self.act_fn = SiluAndMul()
        self._tsuki_fused_silu_gate_up = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = gate_up if self._tsuki_fused_silu_gate_up else self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class MuseGlimmerAttention(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        tp_size = get_parallel().tp_size
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size

        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.scaling = config.qk_scale_factor / self.head_dim

        self.use_rope = config.no_rope_layers[layer_id] == 1
        self.is_sliding = config.layer_types[layer_id] == "sliding_attention"
        self.use_qk_norm = config.use_qk_norm
        self.use_output_gate = config.use_attn_output_gate

        # Split q/k/v; one module holds one quant format.
        self.unfused_qkv = quant_config is not None
        self.kv_head_replicated = (
            self.unfused_qkv and self.total_num_kv_heads < tp_size
        )
        if self.unfused_qkv:
            if self.kv_head_replicated:
                # Replicate KV heads across consecutive ranks via load-time
                # sharding (same mapping QKVParallelLinear applies), avoiding
                # duplicated K/V weights, GEMM compute, and forward slicing.
                self.kv_head_replicas = tp_size // self.total_num_kv_heads
                self.kv_head_index = get_parallel().tp_rank // self.kv_head_replicas
                kv_parallel_group = ReplicatedParallelGroup(
                    "tp", self.kv_head_replicas
                )
            else:
                self.kv_head_replicas = 1
                self.kv_head_index = None
                kv_parallel_group = None
            self.q_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("q_proj", prefix),
            )
            self.k_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_kv_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("k_proj", prefix),
                parallel_group=kv_parallel_group,
            )
            self.v_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_kv_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("v_proj", prefix),
                parallel_group=kv_parallel_group,
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                config.hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("qkv_proj", prefix),
            )
        if self.use_output_gate:
            self.output_gate_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("output_gate_proj", prefix),
            )
        self._tsuki_qkvg_w_buf: Optional[torch.Tensor] = None
        self._tsuki_qkvg_s_buf: Optional[torch.Tensor] = None
        self._tsuki_qkvg_checked = False
        self._tsuki_qkvg_weight: Optional[torch.Tensor] = None
        self._tsuki_qkvg_scale: Optional[torch.Tensor] = None
        self._tsuki_qkvg_gs: Optional[torch.Tensor] = None
        self._tsuki_qkvg_fn = None
        self._tsuki_qkvg_repacked = 0
        if (
            _is_cuda
            and self.unfused_qkv
            and self.use_output_gate
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (7, 0)
        ):
            self._prebind_tsuki_qkvg_storage()
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        self.qk_norm = (
            RMSNorm(
                hidden_size=self.head_dim,
                eps=config.rms_norm_eps,
                has_weight=False,
            )
            if self.use_qk_norm
            else None
        )

        # Reference RoPE pairs adjacent elements (GPT-J), not NeoX.
        self.rotary_emb = (
            get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=config.max_position_embeddings,
                base=config.rope_theta,
                is_neox_style=config.rope_is_neox_style,
            )
            if self.use_rope
            else None
        )

        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=(
                get_attention_sliding_window_size(config) if self.is_sliding else -1
            ),
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def _prebind_tsuki_qkvg_storage(self) -> None:
        """Back q/k/v/gate NVFP4 weights with one contiguous tensor before o_proj/MLP
        allocation so post-load fusion performs zero copies and zero fragmentation."""
        projs = (self.q_proj, self.k_proj, self.v_proj, self.output_gate_proj)
        if not all(
            hasattr(p, "weight")
            and hasattr(p, "weight_scale")
            and hasattr(p, "quant_config")
            and p.bias is None
            and p.weight.is_cuda
            and p.weight.dtype is torch.uint8
            and p.weight_scale.dtype is torch.float8_e4m3fn
            and getattr(p.quant_config, "group_size", None) == 16
            for p in projs
        ):
            return
        w_cols = projs[0].weight.shape[1]
        s_cols = projs[0].weight_scale.shape[1]
        if not all(
            p.weight.shape[1] == w_cols and p.weight_scale.shape[1] == s_cols
            for p in projs
        ):
            return
        total_rows = sum(p.weight.shape[0] for p in projs)
        dev = projs[0].weight.device
        w_buf = torch.empty((total_rows, w_cols), dtype=torch.uint8, device=dev)
        s_buf = torch.empty(
            (total_rows, s_cols), dtype=torch.float8_e4m3fn, device=dev
        )
        row = 0
        for p in projs:
            n = p.weight.shape[0]
            p.weight.data = w_buf[row : row + n]
            p.weight_scale.data = s_buf[row : row + n]
            row += n
        self._tsuki_qkvg_w_buf = w_buf
        self._tsuki_qkvg_s_buf = s_buf

    def _try_fuse_tsuki_qkvg(self) -> None:
        self._tsuki_qkvg_checked = True
        if not (self.unfused_qkv and self.use_output_gate and _is_cuda):
            return
        projs = (self.q_proj, self.k_proj, self.v_proj, self.output_gate_proj)
        if not all(
            getattr(p, "_tsuki_sm70_nvfp4", False)
            and p.bias is None
            and p.quant_config.group_size == 16
            for p in projs
        ):
            return
        gs0 = projs[0].weight_global_scale
        if not all(torch.equal(gs0, p.weight_global_scale) for p in projs[1:]):
            return
        from sglang.kernels.ops.quantization.tsuki_sm70_marlin_gemm import (
            tsuki_sm70_marlin_nvfp4_gemm,
            tsuki_sm70_marlin_nvfp4_repack,
        )

        if self._tsuki_qkvg_w_buf is not None and self._tsuki_qkvg_s_buf is not None:
            w_u8 = self._tsuki_qkvg_w_buf
            s_fp8 = self._tsuki_qkvg_s_buf
        else:
            w_u8 = torch.cat([p.weight.data for p in projs], dim=0).contiguous()
            s_fp8 = torch.cat([p.weight_scale.data for p in projs], dim=0).contiguous()
        self._tsuki_qkvg_repacked = (
            1 if tsuki_sm70_marlin_nvfp4_repack(w_u8, s_fp8, pair_silu=False) else 0
        )
        self._tsuki_qkvg_weight = w_u8.view(torch.int32)
        self._tsuki_qkvg_scale = s_fp8
        self._tsuki_qkvg_gs = gs0.detach().contiguous()
        self._tsuki_qkvg_fn = tsuki_sm70_marlin_nvfp4_gemm
        for p in projs:
            p.weight = None
            p.weight_scale = None
            p.weight_global_scale = None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        gate = None
        used_fused_qkr = False
        if self._tsuki_qkvg_fn is not None:
            x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
            if not x2d.is_contiguous():
                x2d = x2d.contiguous()
            qkvg = self._tsuki_qkvg_fn(
                a=x2d,
                qweight=self._tsuki_qkvg_weight,
                scales_fp8=self._tsuki_qkvg_scale,
                global_scale=self._tsuki_qkvg_gs,
                group_size=16,
                repacked=self._tsuki_qkvg_repacked,
            )
            q, k, v, gate = qkvg.split(
                [self.q_size, self.kv_size, self.kv_size, self.q_size], dim=-1
            )
            if self.qk_norm is not None and self.head_dim == 128:
                from sglang.kernels.ops.layernorm.tsuki_sm70_muse_fused import (
                    tsuki_sm70_qknorm_rope_vcopy,
                )

                use_rope = self.rotary_emb is not None
                cs = self.rotary_emb.cos_sin_cache if use_rope else None
                is_neox = bool(self.rotary_emb.is_neox_style) if use_rope else False
                fused_qkv = tsuki_sm70_qknorm_rope_vcopy(
                    q,
                    k,
                    v,
                    positions if use_rope else None,
                    cs,
                    self.qk_norm.variance_epsilon,
                    self.head_dim,
                    use_rope,
                    is_neox=is_neox,
                )
                if fused_qkv is not None:
                    q, k, v = fused_qkv
                    used_fused_qkr = True
        elif self.unfused_qkv:
            q, _ = self.q_proj(hidden_states)
            k, _ = self.k_proj(hidden_states)
            v, _ = self.v_proj(hidden_states)
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if not used_fused_qkr:
            if self.qk_norm is not None:
                q, k = apply_qk_norm(
                    q,
                    k,
                    q_norm=self.qk_norm,
                    k_norm=self.qk_norm,
                    head_dim=self.head_dim,
                )

            if self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)

        attn_out = self.attn(q, k, v, forward_batch)

        if self.use_output_gate:
            if gate is None:
                gate, _ = self.output_gate_proj(hidden_states)
            if _is_cuda or _is_cpu:
                attn_out = fused_sigmoid_mul(attn_out, gate, inplace=True)
            else:
                attn_out = torch.sigmoid(gate) * attn_out

        out, _ = self.o_proj(attn_out)
        return out


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MuseGlimmerAttention(
            config,
            layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.post_attn_norm = RMSNorm(config.hidden_size, eps=config.post_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = MuseGlimmerMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )
        self.post_ffn_norm = RMSNorm(config.hidden_size, eps=config.post_norm_eps)
        self._tsuki_p2p_ca_comm = None

    def _tsuki_ar_sandwich(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        w_post: RMSNorm,
        w_next: RMSNorm,
        inplace_res: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        ca = self._tsuki_p2p_ca_comm
        if ca is not None:
            p2p = ca._tsuki_p2p_ar
            if p2p is not None and not ca.disabled:
                res = p2p.all_reduce_sandwich_norm(
                    x,
                    residual,
                    w_post.weight.data,
                    w_next.weight.data,
                    w_post.variance_epsilon,
                    w_next.variance_epsilon,
                    inplace_res=inplace_res,
                )
                if res is not None:
                    return res
            x = tensor_model_parallel_all_reduce(x)
        if _is_cuda:
            from sglang.kernels.ops.layernorm.tsuki_sm70_muse_fused import (
                tsuki_sm70_sandwich_norm,
            )

            sand = tsuki_sm70_sandwich_norm(
                x,
                residual,
                w_post.weight.data,
                w_next.weight.data,
                w_post.variance_epsilon,
                w_next.variance_epsilon,
                inplace_res=inplace_res,
            )
            if sand is not None:
                return sand
        return residual + w_post(x), None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        pre_normed: Optional[torch.Tensor] = None,
        next_norm: Optional[RMSNorm] = None,
        inplace_res: bool = True,
    ):
        residual = hidden_states
        attn_in = (
            pre_normed if pre_normed is not None else self.input_layernorm(hidden_states)
        )
        attn_out = self.self_attn(positions, attn_in, forward_batch)
        if (
            self.post_attn_norm.has_weight
            and self.post_attention_layernorm.has_weight
            and (_is_cuda or self._tsuki_p2p_ca_comm is not None)
        ):
            residual, mlp_in = self._tsuki_ar_sandwich(
                attn_out,
                residual,
                self.post_attn_norm,
                self.post_attention_layernorm,
                inplace_res=inplace_res,
            )
            if mlp_in is None:
                mlp_in = self.post_attention_layernorm(residual)
        else:
            if self._tsuki_p2p_ca_comm is not None:
                attn_out = tensor_model_parallel_all_reduce(attn_out)
            residual = residual + self.post_attn_norm(attn_out)
            mlp_in = self.post_attention_layernorm(residual)

        mlp_out = self.mlp(mlp_in)
        if (
            next_norm is not None
            and self.post_ffn_norm.has_weight
            and next_norm.has_weight
            and (_is_cuda or self._tsuki_p2p_ca_comm is not None)
        ):
            return self._tsuki_ar_sandwich(
                mlp_out,
                residual,
                self.post_ffn_norm,
                next_norm,
                inplace_res=True,
            )

        if self._tsuki_p2p_ca_comm is not None:
            mlp_out = tensor_model_parallel_all_reduce(mlp_out)
        hidden_states = residual + self.post_ffn_norm(mlp_out)
        if next_norm is not None:
            return hidden_states, None
        return hidden_states


class MuseGlimmerModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.embed_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps, has_weight=False)
            if config.normalize_tok_embeddings
            else None
        )
        self.layers = nn.ModuleList(
            [
                MuseGlimmerDecoderLayer(
                    config,
                    i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        # Reference MuseGlimmerFinalRMSNorm: weight is the scale, not an offset.
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.layers_to_capture: List[int] = []

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)

        aux_hidden_states = []
        pre_normed = None
        num_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            is_cap = i in self.layers_to_capture
            if is_cap:
                aux_hidden_states.append(hidden_states)
            next_norm = self.layers[i + 1].input_layernorm if i + 1 < num_layers else self.norm
            hidden_states, pre_normed = layer(
                positions,
                hidden_states,
                forward_batch,
                pre_normed=pre_normed,
                next_norm=next_norm,
                inplace_res=(not is_cap and i > 0),
            )

        hidden_states = pre_normed if pre_normed is not None else self.norm(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


def muse_glimmer_bilinear_pos_embed_lookup(
    grid_thw: torch.Tensor, num_grid_per_side: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear resample of the position-embedding grid; returns (indices, weights) to gather-and-sum."""
    side = num_grid_per_side
    device = grid_thw.device
    index_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]

    for t, h, w in grid_thw.tolist():
        # Matches the trainer reference, which samples the position grid with
        # `meshgrid(pos_h, pos_w, indexing="xy")`: height and width swap roles.
        t, h, w = int(t), int(w), int(h)
        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5

        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()

        h_floor_valid = (h_floor >= 0) & (h_floor <= side - 1)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil <= side - 1)
        w_floor_valid = (w_floor >= 0) & (w_floor <= side - 1)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil <= side - 1)
        h_floor = h_floor.clamp(0, side - 1)
        h_ceil = h_ceil.clamp(0, side - 1)
        w_floor = w_floor.clamp(0, side - 1)
        w_ceil = w_ceil.clamp(0, side - 1)

        h_floor_offset = h_floor * side
        h_ceil_offset = h_ceil * side
        corner_indices = [
            (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
            (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
        ]
        corner_weights = [
            (
                (1 - h_frac)[:, None]
                * (1 - w_frac)[None, :]
                * (h_floor_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                (1 - h_frac)[:, None]
                * w_frac[None, :]
                * (h_floor_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * (1 - w_frac)[None, :]
                * (h_ceil_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * w_frac[None, :]
                * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
        ]
        for corner in range(4):
            index_parts[corner].append(corner_indices[corner].repeat(t))
            weight_parts[corner].append(corner_weights[corner].repeat(t))

    indices = torch.stack([torch.cat(part) for part in index_parts])
    weights = torch.stack([torch.cat(part) for part in weight_parts])
    return indices, weights


class MuseGlimmerVisionPatchEmbedder(nn.Module):
    """Linear patch projection plus a bilinearly resampled learned position grid."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.num_grid_per_side = config.pos_emb_height
        self.patch_embedding = ReplicatedLinear(
            config.patch_temporal * 3 * config.patch_size**2,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedding", prefix),
        )
        self.position_embedding_table = nn.Embedding(
            config.pos_emb_height * config.pos_emb_width, config.hidden_size
        )

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        embeddings, _ = self.patch_embedding(pixel_values)
        indices, weights = muse_glimmer_bilinear_pos_embed_lookup(
            grid_thw, self.num_grid_per_side
        )
        indices = indices.to(embeddings.device)
        weights = weights.to(device=embeddings.device, dtype=torch.float32)
        num_patches = embeddings.shape[0]
        num_corners = indices.shape[0]
        chunk_size = 4096
        for start in range(0, num_patches, chunk_size):
            end = min(start + chunk_size, num_patches)
            chunk_pos = torch.zeros(
                (end - start, embeddings.shape[1]),
                dtype=torch.float32,
                device=embeddings.device,
            )
            for corner in range(num_corners):
                chunk_pos.add_(
                    self.position_embedding_table(indices[corner, start:end]).float()
                    * weights[corner, start:end, None]
                )
            embeddings[start:end].add_(chunk_pos.to(embeddings.dtype))
        return embeddings


class MuseGlimmerVisionRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (total_patches, 2) laid out as (width, height).
        freqs = position_ids.float()[:, :, None] * self.inv_freq[None, None, :]
        freq = torch.cat([freqs[:, 0], freqs[:, 1]], dim=-1)
        return freq.cos(), freq.sin()


# Muse Glimmer's ViT reaches ~193k at layer-49 mlp.fc2 (beyond FP16 max 65,504).
# Under FP16, keep the residual stream and LayerNorms in FP32 and scale fc2's
# activation by 1/64 before the FP16 Tensor Core GEMM (leaving quantized weights
# and scales untouched), unscaling and adding bias in FP32.
_VISION_FC2_SCALE = 64.0
_VISION_FC2_INV_SCALE = 1.0 / _VISION_FC2_SCALE


def _layer_norm_fp32(layer: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(
        x,
        layer.normalized_shape,
        layer.weight.float(),
        layer.bias.float(),
        layer.eps,
    )


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            skip_bias_add=True,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.hidden_act]

    def forward(
        self, x: torch.Tensor, fp32_residual: bool = False
    ) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        if fp32_residual:
            # Scale activation rather than weights to avoid FP16 subnormal loss
            # on weight_scale_inv; bias is added in FP32 after unscaling.
            x, bias = self.fc2(x * _VISION_FC2_INV_SCALE)
            out = x.float() * _VISION_FC2_SCALE
            if bias is not None:
                out = out + bias.float()
            return out
        x, bias = self.fc2(x)
        if bias is not None:
            x = x + bias
        return x


class MuseGlimmerVisionEncoderLayer(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = VisionAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            projection_size=config.num_attention_heads * config.head_dim,
            use_qkv_parallel=True,
            qkv_bias=True,
            proj_bias=True,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.mlp = MuseGlimmerVisionMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        forward_metadata: VisionAttentionMetadata,
        fp32_residual: bool = False,
    ) -> torch.Tensor:
        if fp32_residual:
            normed = _layer_norm_fp32(self.norm1, hidden_states).to(
                self.norm1.weight.dtype
            )
            attn_out = self.attn(
                normed,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                forward_metadata=forward_metadata,
            )
            hidden_states = hidden_states + attn_out.float()
            normed = _layer_norm_fp32(self.norm2, hidden_states).to(
                self.norm2.weight.dtype
            )
            return hidden_states + self.mlp(normed, fp32_residual=True)
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            forward_metadata=forward_metadata,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class MuseGlimmerVisionModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.merge_size = config.merge_size
        self.patch_size = config.patch_size
        # Square position grid; the window is the full extent of that grid.
        self.window_size = config.pos_emb_height * config.patch_size
        self.attention_types = config.attention_types

        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(
            config,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedder", prefix),
        )
        self.rotary_emb = MuseGlimmerVisionRotaryEmbedding(
            config.head_dim, config.rope_theta
        )
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList(
            [
                MuseGlimmerVisionEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    @property
    def dtype(self) -> torch.dtype:
        return self.ln_pre.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.ln_pre.weight.device

    def pixel_shuffle(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Fold each ``merge_size x merge_size`` patch block into one wider token."""
        factor = self.merge_size
        dim = hidden_states.shape[-1]
        outputs = []
        offset = 0

        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            num_tokens = t * h * w
            chunk = hidden_states[offset : offset + num_tokens]
            offset += num_tokens

            num_out_per_frame = (h // factor) * (w // factor)
            block_perm = torch.arange(h * w, device=hidden_states.device)
            block_perm = (
                block_perm.view(h // factor, factor, w // factor, factor)
                .permute(0, 2, 1, 3)
                .reshape(-1)
            )
            if t > 1:
                frame_offsets = (
                    torch.arange(t, device=hidden_states.device) * h * w
                ).view(t, 1)
                block_perm = (block_perm.unsqueeze(0) + frame_offsets).reshape(-1)

            merged = chunk[block_perm].view(t * num_out_per_frame, factor * factor, dim)
            merged = (
                merged.permute(0, 2, 1)
                .contiguous()
                .view(t * num_out_per_frame, dim * factor * factor)
            )
            outputs.append(merged)

        return torch.cat(outputs, dim=0)

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_states = self.patch_embedder(pixel_values, grid_thw)
        fp32_residual = self.dtype == torch.float16
        if fp32_residual:
            hidden_states = _layer_norm_fp32(self.ln_pre, hidden_states.float())
        else:
            hidden_states = self.ln_pre(hidden_states)

        cu_seqlens = get_vision_cu_seqlens(grid_thw).to(self.device)
        window_index, cu_window_seqlens = get_vision_window_index(
            grid_thw,
            spatial_merge_size=1,
            window_size=self.window_size,
            patch_size=self.patch_size,
        )
        window_index = window_index.to(self.device)
        cu_window_seqlens = cu_window_seqlens.to(self.device)

        # The reference offsets patch coordinates by 1 and orders them (w, h).
        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1)
        position_ids = (position_ids.flip(-1) + 1).to(self.device)

        hidden_states = hidden_states[window_index]
        cos, sin = self.rotary_emb(position_ids[window_index])
        position_embeddings = (
            cos.to(self.dtype),
            sin.to(self.dtype),
        )

        metadata_by_type = {
            "full_attention": prepare_vision_attention_metadata(
                cu_seqlens, device=self.device
            ),
            "window_attention": prepare_vision_attention_metadata(
                cu_window_seqlens, device=self.device
            ),
        }
        cu_seqlens_by_type = {
            "full_attention": cu_seqlens,
            "window_attention": cu_window_seqlens,
        }

        hidden_states = hidden_states.unsqueeze(0)
        for i, layer in enumerate(self.layers):
            attention_type = self.attention_types[i]
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens_by_type[attention_type],
                position_embeddings=position_embeddings,
                forward_metadata=metadata_by_type[attention_type],
                fp32_residual=fp32_residual,
            )
        hidden_states = hidden_states.squeeze(0)

        hidden_states = hidden_states[permute_inv(window_index)]
        if fp32_residual:
            hidden_states = _layer_norm_fp32(self.ln_post, hidden_states).to(self.dtype)
        else:
            hidden_states = self.ln_post(hidden_states)
        return self.pixel_shuffle(hidden_states, grid_thw)


class MuseGlimmerVisionAdapter(nn.Module):
    """Two-layer projector between the shuffled ViT output and the decoder width."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        sharded_size = config.padded_projector_hidden_size
        self.fc1 = ColumnParallelLinear(
            config.out_hidden_size,
            sharded_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            sharded_size,
            config.projector_hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.projector_hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return self.act(x)


class MuseGlimmerForCausalLM(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    checkpoint_uses_vendor_names = False

    builds_vision_tower = False

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.checkpoint_norms_are_absolute = (
            quant_config is not None and quant_config.get_name() == "gguf"
        )

        if config.output_soft_cap_temp is not None:
            config.final_logit_softcapping = config.output_soft_cap_temp

        self.model = MuseGlimmerModel(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            # Pad vocab to 128-align for the MXFP8 kernel.
            padding_size=128,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(
            config, logit_scale=config.output_multiplier
        )
        self.capture_aux_hidden_states = False

    def get_attention_sliding_window_size(self):
        return get_attention_sliding_window_size(self.config)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        num_layers = len(self.model.layers)
        bad = [i for i in layer_ids if not 0 <= i < num_layers]
        if bad:
            raise ValueError(
                f"DFLASH target layer ids {bad} are out of range for a "
                f"{num_layers}-layer Muse Glimmer target."
            )
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = list(layer_ids)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = STANDARD_STACKED_MAPPING.mappings
        params_dict = dict(self.named_parameters())
        loaded = 0

        for name, loaded_weight in weights:
            # SGLang derives RoPE itself; the checkpoint ships a cached freqs buffer.
            if "rotary_emb.freqs" in name or "rotary_emb.inv_freq" in name:
                continue
            if not self.builds_vision_tower and name.removeprefix("model.").startswith(
                _VISION_WEIGHT_PREFIXES
            ):
                continue

            if self.checkpoint_uses_vendor_names:
                name = _vendor_weight_name(name)

            # Fold the reference's +1; model.norm is exempt.
            if not self.checkpoint_norms_are_absolute and name.endswith(
                _OFFSET_NORM_SUFFIXES
            ):
                loaded_weight = loaded_weight + 1.0

            # ModelOpt holds KV scales on self_attn, not self_attn.attn.
            if name.endswith((".k_scale", ".v_scale")):
                remapped = maybe_remap_kv_scale_name(name, params_dict)
                if remapped is None:
                    continue
                name = remapped

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "output_gate_proj" in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded += 1
                break
            else:
                if name not in params_dict:
                    logger.warning(
                        "Muse Glimmer: unexpected checkpoint weight %s", name
                    )
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded += 1

        logger.info("Muse Glimmer: loaded %d weight tensors", loaded)

    def tsuki_fuse_post_load(self) -> None:
        """Fuse per-layer SM70 NVFP4 q/k/v/gate outside CUDA-graph pools."""
        fused = 0
        for layer in self.model.layers:
            attn = layer.self_attn
            if not attn._tsuki_qkvg_checked:
                attn._try_fuse_tsuki_qkvg()
                if attn._tsuki_qkvg_fn is not None:
                    fused += 1
        if fused:
            torch.cuda.empty_cache()
            logger.info("Muse Glimmer: fused SM70 NVFP4 q/k/v/gate on %d layers", fused)
        tp_group = get_tp_group()
        ca = tp_group.ca_comm
        p2p = ca._tsuki_p2p_ar if ca is not None else None
        if (
            tp_group.world_size == 2
            and p2p is not None
            and not ca.disabled
            and self.model.norm.has_weight
            and self.config.hidden_size <= 8192
            and (self.config.hidden_size & 7) == 0
        ):
            fused_ar = 0
            for layer in self.model.layers:
                o_proj = layer.self_attn.o_proj
                down_proj = layer.mlp.down_proj
                if (
                    layer._tsuki_p2p_ca_comm is None
                    and o_proj.bias is None
                    and down_proj.bias is None
                    and o_proj.reduce_results
                    and down_proj.reduce_results
                    and layer.post_attn_norm.has_weight
                    and layer.post_attention_layernorm.has_weight
                    and layer.post_ffn_norm.has_weight
                ):
                    o_proj.reduce_results = False
                    down_proj.reduce_results = False
                    layer._tsuki_p2p_ca_comm = ca
                    fused_ar += 1
            if fused_ar:
                logger.info(
                    "Muse Glimmer: fused SM70 P2P AR+sandwich_norm on %d layers",
                    fused_ar,
                )


class MuseGlimmerForConditionalGeneration(MuseGlimmerForCausalLM):
    """Vendor multimodal HF export: the MuseGlimmerForCausalLM decoder plus the image tower."""

    # Only this class reads vendor-named checkpoints, so only it needs the mapper.
    hf_to_sglang_mapper = _VENDOR_TO_SGLANG
    checkpoint_uses_vendor_names = True
    builds_vision_tower = True
    vision_weight_prefixes = _VISION_WEIGHT_PREFIXES

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.language_model_only = bool(config.language_model_only)
        if should_skip_vision_tower(config):
            self.builds_vision_tower = False
            self.vision_tower = None
            self.vision_adapter = None
            self.vision_projection = None
            self.perception_emb_norm = None
            return
        if config.vision_config is None:
            raise ValueError(
                "MuseGlimmerForConditionalGeneration needs a vision_config; a checkpoint "
                "with no vision tower should declare MuseGlimmerForCausalLM instead."
            )
        self.vision_tower = MuseGlimmerVisionModel(
            config.vision_config,
            quant_config=quant_config,
            prefix=add_prefix("vision_tower", prefix),
        )
        self.vision_adapter = MuseGlimmerVisionAdapter(
            config,
            quant_config=quant_config,
            prefix=add_prefix("vision_adapter", prefix),
        )
        self.vision_projection = ReplicatedLinear(
            config.projector_hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("vision_projection", prefix),
        )
        self.perception_emb_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        vision_tower = require_vision_tower(self.vision_tower, type(self).__name__)
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        image_grid_thw = torch.cat([item.image_grid_thw for item in items], dim=0).cpu()
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert image_grid_thw.dim() == 2, image_grid_thw.dim()

        features = vision_tower(pixel_values, image_grid_thw)
        features = self.vision_adapter(features)
        features, _ = self.vision_projection(features)
        return self.perception_emb_norm(features)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        if self.language_model_only:
            # Embed here: prefill BCG captures input_embeds.
            if input_embeds is None:
                input_embeds = self.get_input_embeddings()(input_ids)
                if forward_batch.input_embeds is not None:
                    forward_batch.input_embeds.copy_(input_embeds)
                    input_embeds = forward_batch.input_embeds
            hidden_states = self.model(None, positions, forward_batch, input_embeds)
        else:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model,
                multimodal_model=self,
                positions=positions,
            )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )


EntryClass = [MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration]
