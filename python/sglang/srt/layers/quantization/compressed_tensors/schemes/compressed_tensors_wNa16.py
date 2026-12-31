# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/

# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging
from typing import Callable, Optional

import torch
from compressed_tensors.quantization import ActivationOrdering

# yapf conflicts with isort for this block
# yapf: disable
from sglang.srt.layers.parameter import (
    BasevLLMParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
    RowvLLMParameter,
    permute_param_layout_,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsLinearScheme,
)
from sglang.srt.layers.quantization.marlin_utils import (
    MarlinLinearLayerConfig,
    apply_gptq_marlin_linear,
    marlin_is_k_full,
    marlin_make_empty_g_idx,
    marlin_make_workspace,
    marlin_permute_scales,
    marlin_repeat_scales_on_all_ranks,
    marlin_sort_g_idx,
    marlin_zero_points,
    tsuki_sm70_marlin_gemm_available,
)
from sglang.srt.layers.quantization.utils import (
    get_scalar_types,
    replace_parameter,
    unpack_cols,
)
from sglang.srt.utils import get_device_capability, is_cuda

_is_cuda = is_cuda()

if _is_cuda:
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack


ScalarType, scalar_types = get_scalar_types()

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsWNA16", "XPUCompressedTensorsWNA16"]
WNA16_SUPPORTED_TYPES_MAP = {
    4: scalar_types.uint4b8,
    8: scalar_types.uint8b128
}
WNA16_ZP_SUPPORTED_TYPES_MAP = {4: scalar_types.uint4, 8: scalar_types.uint8}
WNA16_SUPPORTED_BITS = list(WNA16_SUPPORTED_TYPES_MAP.keys())

# Marlin repack and GEMM tile the output (N) dimension by 64 columns.  A
# checkpoint whose intermediate size is not a multiple of 64 (for example the
# 8608-wide Gemma-4-31B AWQ checkpoint) is padded up to the next tile here; the
# extra columns are dropped again in apply_weights().
MARLIN_TILE_N = 64

# Marlin GEMM thread configs (gptq_marlin.cuh) pair (thread_k, thread_n) as
# (64, 256), (64, 128) and (128, 64), so K has to be 64-aligned, and a padded
# width that is only 64-aligned leaves (128, 64) as the usable config.
MARLIN_GEMM_THREAD_K = 64
MARLIN_GEMM_THREAD_N = 128


def _tsuki_sm70_w4a16_device() -> bool:
    """True when this worker is an SM70 (Tesla V100) CUDA device."""
    if not _is_cuda:
        return False
    try:
        tsuki_major, tsuki_minor = get_device_capability()
    except Exception:
        return False
    return tsuki_major == 7 and tsuki_minor == 0


def _tsuki_convert_packing_to_exllama(packed: torch.Tensor) -> torch.Tensor:
    """Repack compressed-tensors int4 words into the ExLlama layout.

    The checkpoint stores value k of a row at bits 4 * (k % 8) of word k // 8
    (LSB-first sequential). The tsuki SM70 kernel's FORMAT 0 reads logical
    value j from bit (j >> 1) * 4 + (j & 1) * 16 instead, i.e. slot s of the
    converted word holds checkpoint value [0, 2, 4, 6, 1, 3, 5, 7][s]. This is
    a one-time load-time conversion; the kernel then streams the words with no
    per-call repack.
    """
    from sglang.srt.model_loader.rust_loader import rust_repack_ct_to_sm70_exllama

    rust_out = rust_repack_ct_to_sm70_exllama(packed)
    if rust_out is not None:
        return rust_out

    tsuki_shifts = torch.tensor(
        [0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=packed.device
    )
    tsuki_perm = torch.tensor(
        [0, 2, 4, 6, 1, 3, 5, 7], dtype=torch.long, device=packed.device
    )
    # Chunk along rows to cap temporary VRAM at ~16 MB on 16GB V100.
    rows = packed.shape[0]
    row_chunk = max(1, (2 * 1024 * 1024) // max(1, packed.shape[1] * 8))
    out = torch.empty_like(packed, memory_format=torch.contiguous_format)
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        tsuki_nibbles = (packed[r0:r1].unsqueeze(-1) >> tsuki_shifts) & 0xF
        tsuki_out_nibbles = tsuki_nibbles[..., tsuki_perm]
        out[r0:r1] = (tsuki_out_nibbles << tsuki_shifts.unsqueeze(0)).sum(
            dim=-1, dtype=torch.int32
        )
    return out


def _check_marlin_supports_padded_shape(
    size_n: int, size_k: int, full_k: int, group_size: int
) -> None:
    """Reject shapes that no Marlin GEMM thread config covers.

    `size_n` is the padded width, so it is always a multiple of MARLIN_TILE_N.
    K must still be aligned to the smallest thread_k, and a width that is only
    64-aligned leaves (128, 64) as the single usable config.
    """
    k_tile = size_k % MARLIN_GEMM_THREAD_K == 0
    k_wide = size_k % MARLIN_GEMM_THREAD_N == 0
    n_wide = size_n % MARLIN_GEMM_THREAD_N == 0
    if not k_tile or not (n_wide or k_wide):
        raise ValueError(
            f"No Marlin thread config for input_size_per_partition = {size_k} "
            f"(K) and output_size_per_partition = {size_n} (N): K must be a "
            f"multiple of {MARLIN_GEMM_THREAD_K}, and either N or K must be a "
            f"multiple of {MARLIN_GEMM_THREAD_N}. Consider reducing "
            "tensor_parallel_size or running with --quantization gptq."
        )
    if group_size < full_k and size_k % group_size != 0:
        raise ValueError(
            f"input_size_per_partition = {size_k} is not divisible by "
            f"group_size = {group_size}. Consider reducing tensor_parallel_size "
            "or running with --quantization gptq."
        )


def _pad_marlin_n(t: torch.Tensor, size_n: int) -> torch.Tensor:
    if t.shape[-1] == size_n:
        return t
    pad = torch.zeros(
        (*t.shape[:-1], size_n - t.shape[-1]), dtype=t.dtype, device=t.device
    )
    return torch.cat((t, pad), dim=-1)


_tsuki_sm70_marlin_gemm_fn = None


class CompressedTensorsWNA16(CompressedTensorsLinearScheme):
    _kernel_backends_being_used: set[str] = set()

    def __init__(self,
                 strategy: str,
                 num_bits: int,
                 group_size: Optional[int] = None,
                 symmetric: Optional[bool] = True,
                 actorder: Optional[ActivationOrdering] = None):

        self.pack_factor = 32 // num_bits
        self.strategy = strategy
        self.symmetric = symmetric
        self.group_size = -1 if group_size is None else group_size
        self.has_g_idx = actorder == ActivationOrdering.GROUP

        if self.group_size == -1 and self.strategy != "channel":
            raise ValueError("Marlin kernels require group quantization or "
                             "channelwise quantization, but found no group "
                             "size and strategy is not channelwise.")

        if num_bits not in WNA16_SUPPORTED_TYPES_MAP:
            raise ValueError(
                f"Unsupported num_bits = {num_bits}. "
                f"Supported num_bits = {WNA16_SUPPORTED_TYPES_MAP.keys()}")

        self.quant_type = (WNA16_ZP_SUPPORTED_TYPES_MAP[num_bits]
                           if not self.symmetric else
                           WNA16_SUPPORTED_TYPES_MAP[num_bits])

    @classmethod
    def get_min_capability(cls) -> int:
        # SM70 (Tesla V100): the standalone tsuki SM70 W4A16 kernel serves
        # 4-bit W4A16 without Marlin (the generic Marlin path needs
        # __CUDA_ARCH__ >= 800). Everything else stays Ampere+.
        if tsuki_sm70_marlin_gemm_available():
            return 70
        # ampere and up
        return 80

    def create_weights(self, layer: torch.nn.Module, output_size: int,
                       input_size: int, output_partition_sizes: list[int],
                       input_size_per_partition: int,
                       params_dtype: torch.dtype, weight_loader: Callable,
                       **kwargs):

        output_size_per_partition = sum(output_partition_sizes)

        self.kernel_config = MarlinLinearLayerConfig(
            full_weight_shape=(input_size, output_size),
            partition_weight_shape=(
                input_size_per_partition,
                output_size_per_partition,
            ),
            weight_type=self.quant_type,
            act_type=params_dtype,
            group_size=self.group_size,
            zero_points=not self.symmetric,
            has_g_idx=self.has_g_idx
        )

        # If group_size is -1, we are in channelwise case.
        group_size = self.group_size if self.group_size != -1 else input_size
        row_parallel = (input_size != input_size_per_partition)
        partition_scales = not marlin_repeat_scales_on_all_ranks(
            self.has_g_idx, self.group_size, row_parallel)

        scales_and_zp_size = input_size // group_size

        if partition_scales:
            assert input_size_per_partition % group_size == 0
            scales_and_zp_size = input_size_per_partition // group_size

        weight = PackedvLLMParameter(input_dim=1,
                                     output_dim=0,
                                     weight_loader=weight_loader,
                                     packed_factor=self.pack_factor,
                                     packed_dim=1,
                                     data=torch.empty(
                                         output_size_per_partition,
                                         input_size_per_partition //
                                         self.pack_factor,
                                         dtype=torch.int32,
                                     ))

        weight_scale_args = {
            "weight_loader":
            weight_loader,
            "data":
            torch.empty(
                output_size_per_partition,
                scales_and_zp_size,
                dtype=params_dtype,
            )
        }

        zeros_args = {
            "weight_loader":
            weight_loader,
            "data":
            torch.zeros(
                output_size_per_partition // self.pack_factor,
                scales_and_zp_size,
                dtype=torch.int32,
            )
        }

        if not partition_scales:
            weight_scale = ChannelQuantScaleParameter(output_dim=0,
                                                      **weight_scale_args)

            if not self.symmetric:
                qzeros = PackedColumnParameter(output_dim=0,
                                               packed_dim=0,
                                               packed_factor=self.pack_factor,
                                               **zeros_args)
        else:
            weight_scale = GroupQuantScaleParameter(output_dim=0,
                                                    input_dim=1,
                                                    **weight_scale_args)
            if not self.symmetric:
                qzeros = PackedvLLMParameter(input_dim=1,
                                             output_dim=0,
                                             packed_dim=0,
                                             packed_factor=self.pack_factor,
                                             **zeros_args)

        # A 2D array defining the original shape of the weights
        # before packing
        weight_shape = BasevLLMParameter(data=torch.empty(2,
                                                          dtype=torch.int64),
                                         weight_loader=weight_loader)

        layer.register_parameter("weight_packed", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_shape", weight_shape)
        # Set once process_weights_after_loading repacks for the kernel.
        layer.wna16_repacked = False

        if not self.symmetric:
            layer.register_parameter("weight_zero_point", qzeros)

        # group index (for activation reordering)
        if self.has_g_idx:
            weight_g_idx = RowvLLMParameter(data=torch.empty(
                input_size_per_partition,
                dtype=torch.int32,
            ),
                                            input_dim=0,
                                            weight_loader=weight_loader)
            layer.register_parameter("weight_g_idx", weight_g_idx)

    def dequantize_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        """The dense ``[out, in]`` weight of ``layer``, in the scale dtype.

        Reads the checkpoint layout of ``weight_packed`` / ``weight_scale``,
        so it must run before ``process_weights_after_loading`` repacks them
        for the kernel (MLA's post-load step builds its absorbed weights from
        it). Loaders that copy already-repacked tensors are refused.
        """
        if layer.wna16_repacked:
            raise NotImplementedError(
                "Cannot dequantize a compressed-tensors WNA16 weight after "
                "process_weights_after_loading has repacked it for the kernel.")
        if not self.symmetric or self.has_g_idx:
            raise NotImplementedError(
                "Dequantizing a compressed-tensors WNA16 weight supports "
                "symmetric quantization without activation reordering only.")
        num_bits = 32 // self.pack_factor
        packed = layer.weight_packed.data  # [N, K // pack_factor] int32
        scale = layer.weight_scale.data  # [N, K // group_size]
        shifts = torch.arange(0, 32, num_bits, dtype=torch.int32,
                              device=packed.device)
        codes = (packed.unsqueeze(-1) >> shifts) & ((1 << num_bits) - 1)
        codes = codes.reshape(packed.shape[0], -1)  # [N, K]
        in_features = codes.shape[1]
        group_size = (in_features
                      if self.group_size == -1 else self.group_size)
        assert scale.shape[1] * group_size == in_features, (
            f"weight_scale {tuple(scale.shape)} does not cover {in_features} "
            f"inputs in groups of {group_size}")
        # (code - offset) and its product with the scale round once, as in fp32.
        weight = (codes - (1 << (num_bits - 1))).to(scale.dtype)
        return weight * scale.repeat_interleave(group_size, dim=1)

    def _is_tsuki_sm70_w4a16(self) -> bool:
        """True when this 4-bit W4A16 layer can run on the standalone SM70 kernel."""
        return (
            _tsuki_sm70_w4a16_device()
            and self.pack_factor == 8
            and not self.has_g_idx
            and tsuki_sm70_marlin_gemm_available()
        )

    def _prepare_w4a16_for_tsuki_sm70(
        self, layer: torch.nn.Module, c: MarlinLinearLayerConfig
    ) -> None:
        """SM70 fast-path weight prep for W4A16 (Q4 QAT).

        The generic Marlin repack is a no-op below SM80, so the standalone
        tsuki kernel consumes the checkpoint layout directly: convert the
        packed int32 weights once from the compressed-tensors sequential nibble
        order to the ExLlama order the kernel reads, keep the FP16 group scales,
        and store no Marlin workspace.
        """
        tsuki_weight = layer.weight_packed.data
        if tsuki_weight.dtype is not torch.int32:
            raise RuntimeError(
                "The tsuki SM70 W4A16 fast path expects int32 packed weights."
            )
        tsuki_scales = layer.weight_scale.data
        if tsuki_scales.dtype is not torch.float16:
            raise RuntimeError(
                "The tsuki SM70 W4A16 fast path expects FP16 group scales; "
                f"got {tsuki_scales.dtype}."
            )
        if not self.symmetric:
            tsuki_zp = layer.weight_zero_point.data
            if tsuki_zp.dtype is not torch.int32:
                raise RuntimeError(
                    "The tsuki SM70 asymmetric W4A16 fast path expects int32 "
                    f"weight_zero_point; got {tsuki_zp.dtype}."
                )
            n_out = c.partition_weight_shape[1]
            if tsuki_zp.shape[0] != (n_out + 7) // 8:
                raise NotImplementedError(
                    "compressed-tensors asymmetric W4A16 on SM70 requires "
                    f"weight_zero_point rows == ceil(N/8)={(n_out + 7) // 8}, "
                    f"got {tsuki_zp.shape[0]}."
                )
            layer.weight_zero_point.data = tsuki_zp.contiguous()
        layer.weight_packed.data = _tsuki_convert_packing_to_exllama(
            tsuki_weight
        ).contiguous()
        layer.weight_scale.data = tsuki_scales.contiguous()
        layer._tsuki_sm70_w4a16 = True

    def _apply_w4a16_tsuki_sm70(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """SM70 fast path: dense W4A16 via the standalone tsuki kernel."""
        global _tsuki_sm70_marlin_gemm_fn
        if _tsuki_sm70_marlin_gemm_fn is None:
            from sglang.kernels.ops.quantization.tsuki_sm70_marlin_gemm import (
                tsuki_sm70_marlin_gemm,
            )

            _tsuki_sm70_marlin_gemm_fn = tsuki_sm70_marlin_gemm
        tsuki_sm70_marlin_gemm = _tsuki_sm70_marlin_gemm_fn

        c = self.kernel_config
        tsuki_x = x.reshape(-1, x.shape[-1])
        if tsuki_x.dtype is not torch.float16:
            raise RuntimeError(
                "compressed-tensors W4A16 on SM70 requires FP16 activations "
                "(V100 has no BF16 tensor cores)."
            )
        # Channelwise checkpoints store one scale per row over the full K; the
        # tsuki kernel takes the effective per-rank group size.
        tsuki_group_size = (
            c.group_size if c.group_size != -1 else c.partition_weight_shape[0]
        )
        tsuki_out = tsuki_sm70_marlin_gemm(
            a=tsuki_x,
            qweight=layer.weight_packed.data,
            scales=layer.weight_scale.data,
            group_size=tsuki_group_size,
            qzeros=None if self.symmetric else layer.weight_zero_point.data,
            zp_bias=8 if self.symmetric else 0,
            qzeros_add1=False,
        )
        if tsuki_out.shape != (tsuki_x.shape[0], c.partition_weight_shape[1]):
            raise RuntimeError(
                "tsuki SM70 W4A16 GEMM returned an unexpected shape: "
                f"{tuple(tsuki_out.shape)}."
            )
        tsuki_out = tsuki_out.reshape(x.shape[:-1] + (tsuki_out.shape[-1],))
        if bias is not None:
            tsuki_out = tsuki_out + bias
        return tsuki_out

    # Checkpoints are serialized in compressed-tensors format, which is
    # different from the format the kernel may want. Handle repacking here.
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.wna16_repacked = True
        # Default names since marlin requires empty parameters for these,
        # TODO: remove this requirement from marlin (allow optional tensors)
        self.w_q_name = "weight_packed"
        self.w_s_name = "weight_scale"
        self.w_zp_name = "weight_zero_point"
        self.w_gidx_name = "weight_g_idx"

        device = getattr(layer, self.w_q_name).device
        c = self.kernel_config

        if self._is_tsuki_sm70_w4a16():
            self._prepare_w4a16_for_tsuki_sm70(layer, c)
            return

        size_n = c.partition_weight_shape[1]
        size_n_padded = -(-size_n // MARLIN_TILE_N) * MARLIN_TILE_N
        layer.marlin_size_n_padded = (
            size_n_padded if size_n_padded != size_n else None
        )

        # Validate the shape Marlin will actually see.  The tail columns of the
        # last 64-wide tile are zero padded by the transforms below and are
        # discarded after the GEMM, so they do not constrain the checkpoint
        # shape (see sgl-project/sglang#43342); the K tile and the GEMM thread
        # config still do.
        _check_marlin_supports_padded_shape(
            size_n_padded,
            c.partition_weight_shape[0],
            c.full_weight_shape[0],
            c.group_size,
        )

        row_parallel = c.partition_weight_shape[0] != c.full_weight_shape[0]
        self.is_k_full = marlin_is_k_full(c.has_g_idx, row_parallel)

        # Allocate marlin workspace.
        self.workspace = marlin_make_workspace(device)

        def _transform_param(
            layer: torch.nn.Module, name: Optional[str], fn: Callable
        ) -> None:
            if name is not None and getattr(layer, name, None) is not None:

                old_param = getattr(layer, name)
                new_param = fn(old_param)
                # replace the parameter with torch.nn.Parameter for TorchDynamo
                # compatibility
                replace_parameter(
                    layer, name, torch.nn.Parameter(new_param.data, requires_grad=False)
                )

        def transform_w_q(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
            x.data = gptq_marlin_repack(
                _pad_marlin_n(x.data, size_n_padded).contiguous(),
                perm=layer.g_idx_sort_indices,
                size_k=c.partition_weight_shape[0],
                size_n=size_n_padded,
                num_bits=c.weight_type.size_bits,
            )
            return x

        def transform_w_s(x):
            assert isinstance(x, BasevLLMParameter)
            permute_param_layout_(x, input_dim=0, output_dim=1)
            x.data = marlin_permute_scales(
                _pad_marlin_n(x.data, size_n_padded).contiguous(),
                size_k=c.partition_weight_shape[0],
                size_n=size_n_padded,
                group_size=c.group_size,
            )
            return x

        if c.has_g_idx:
            g_idx, g_idx_sort_indices = marlin_sort_g_idx(
                getattr(layer, self.w_gidx_name)
            )
            _transform_param(layer, self.w_gidx_name, lambda _: g_idx)
            layer.g_idx_sort_indices = g_idx_sort_indices
        else:
            setattr(layer, self.w_gidx_name, marlin_make_empty_g_idx(device))
            layer.g_idx_sort_indices = marlin_make_empty_g_idx(device)

        if c.zero_points:
            grouped_k = (
                c.partition_weight_shape[0] // c.group_size if c.group_size != -1 else 1
            )
            _transform_param(
                layer,
                self.w_zp_name,
                lambda x: marlin_zero_points(
                    _pad_marlin_n(
                        unpack_cols(
                            x.t(),
                            c.weight_type.size_bits,
                            grouped_k,
                            size_n,
                        ),
                        size_n_padded,
                    ),
                    size_k=grouped_k,
                    size_n=size_n_padded,
                    num_bits=c.weight_type.size_bits,
                ),
            )
        else:
            setattr(layer, self.w_zp_name, marlin_make_empty_g_idx(device))
        _transform_param(layer, self.w_q_name, transform_w_q)
        _transform_param(layer, self.w_s_name, transform_w_s)

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor,
                      bias: Optional[torch.Tensor]) -> torch.Tensor:
        if getattr(layer, "_tsuki_sm70_w4a16", False):
            return self._apply_w4a16_tsuki_sm70(layer, x, bias)
        c = self.kernel_config

        def _get_weight_params(
            layer: torch.nn.Module,
        ) -> tuple[
            torch.Tensor,  # w_q
            torch.Tensor,  # w_s
            Optional[torch.Tensor],  # w_zp,
            Optional[torch.Tensor],  # w_gidx
        ]:
            return (
                getattr(layer, self.w_q_name),
                getattr(layer, self.w_s_name),
                getattr(layer, self.w_zp_name or "", None),
                getattr(layer, self.w_gidx_name or "", None),
            )

        w_q, w_s, w_zp, w_gidx = _get_weight_params(layer)

        size_n = c.partition_weight_shape[1]
        size_n_padded = getattr(layer, "marlin_size_n_padded", None) or size_n

        def _marlin_linear(bias: Optional[torch.Tensor]) -> torch.Tensor:
            # `process_weights_after_loading` will ensure w_zp and w_gidx are not
            #  None for marlin
            return apply_gptq_marlin_linear(
                input=x,
                weight=w_q,
                weight_scale=w_s,
                weight_zp=w_zp,  # type: ignore
                g_idx=w_gidx,  # type: ignore
                g_idx_sort_indices=layer.g_idx_sort_indices,
                workspace=self.workspace,
                wtype=c.weight_type,
                input_size_per_partition=c.partition_weight_shape[0],
                output_size_per_partition=size_n_padded,
                is_k_full=self.is_k_full,
                bias=bias,
            )

        if size_n_padded == size_n:
            return _marlin_linear(bias)

        # Drop the zero-padded tail tile, then add the caller's real-width bias.
        out = _marlin_linear(None)[..., :size_n]
        if bias is not None:
            return out + bias
        # Narrowing the padded rows leaves a non-contiguous view, which the
        # fused gate/up activations reject, so materialise the real width.
        return out.contiguous()


class XPUCompressedTensorsWNA16(CompressedTensorsWNA16):
    """WNA16 on Intel XPU: Using torch's int4pack op."""

    def __init__(self,
                 strategy: str,
                 num_bits: int,
                 group_size: Optional[int] = None,
                 symmetric: Optional[bool] = True,
                 actorder: Optional[ActivationOrdering] = None):
        super().__init__(strategy, num_bits, group_size, symmetric, actorder)

        from sglang.srt.hardware_backend.xpu.quantization.compressed_tensors_wna16_kernels import (
            CompressedTensorsWNA16XPULinearKernel,
        )
        from sglang.srt.hardware_backend.xpu.quantization.int4pack_utils import (
            SUPPORTED_GROUP_SIZES,
        )

        # _weight_int4pack_mm_with_scales_and_zeros cannot express any of these,
        # so reject at construction rather than after the weights are loaded.
        if num_bits != 4:
            raise NotImplementedError(
                f"compressed-tensors WNA16 on XPU supports 4-bit weights only, "
                f"got num_bits={num_bits}.")
        if self.group_size not in SUPPORTED_GROUP_SIZES:
            raise NotImplementedError(
                f"compressed-tensors WNA16 on XPU requires group_size in "
                f"{SUPPORTED_GROUP_SIZES}, got {self.group_size} "
                "(channelwise/-1 is out of scope).")
        if not self.symmetric:
            raise NotImplementedError(
                "compressed-tensors WNA16 on XPU only supports symmetric weight "
                "quantization; this checkpoint carries a weight zero-point.")
        if self.has_g_idx:
            raise NotImplementedError(
                "compressed-tensors WNA16 on XPU does not support activation "
                "reordering (actorder=group).")

        self.kernel = CompressedTensorsWNA16XPULinearKernel(
            group_size=self.group_size)

    @classmethod
    def get_min_capability(cls) -> int:
        # TODO: torch.xpu.get_device_capability
        return 20

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.wna16_repacked = True
        self.kernel.process_weights_after_loading(layer)

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor,
                      bias: Optional[torch.Tensor]) -> torch.Tensor:
        return self.kernel.apply(layer, x, bias)
