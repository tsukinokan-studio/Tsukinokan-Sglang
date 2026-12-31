from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.moe import MoeRunner
from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo
from sglang.srt.layers.quantization.marlin_utils import (
    apply_awq_marlin_linear,
    awq_to_marlin_zero_points,
    marlin_make_empty_g_idx,
    marlin_make_workspace,
    marlin_moe_permute_scales,
    marlin_permute_scales,
    moe_awq_to_marlin_zero_points,
)
from sglang.srt.layers.quantization.utils import replace_parameter
from sglang.srt.utils import is_hip, is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.quantization.base_config import QuantizationConfig

awq_marlin_moe_repack = None
awq_marlin_repack = None


def _unsupported_awq_dequantize(*args, **kwargs):
    raise RuntimeError("AWQ GPU kernels are unavailable on the current platform.")


awq_dequantize = _unsupported_awq_dequantize

if is_xpu():
    try:
        from sgl_kernel import awq_dequantize
    except ImportError:
        pass
elif is_hip():
    try:
        from sglang.kernels.ops.quantization.awq_triton import (
            awq_dequantize_triton as awq_dequantize,
        )
    except ImportError:
        pass
else:
    try:
        from sglang.kernels.ops.quantization.awq_dequantize import awq_dequantize
        from sglang.kernels.ops.quantization.awq_marlin_repack import (
            awq_marlin_moe_repack,
            awq_marlin_repack,
        )
        from sglang.srt.utils.custom_op import register_custom_op_from_extern

        awq_dequantize = register_custom_op_from_extern(
            awq_dequantize,
            fake_impl=lambda qweight, scales, qzeros: qweight.new_empty(
                qweight.shape[:-1] + (qweight.shape[-1] * 8,), dtype=scales.dtype
            ),
        )
    except ImportError:
        try:
            from sglang.kernels.ops.quantization.awq_triton import (
                awq_dequantize_triton as awq_dequantize,
            )
        except ImportError:
            pass


def _is_sm70_cuda_device(device: torch.device) -> bool:
    if torch.version.hip is not None or device.type != "cuda":
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return (major, minor) == (7, 0)


def _tsuki_repack_awq_to_sm70_exllama(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack AutoAWQ ``[K, N//8]`` weights into SM70 ExLlama ``[N, K//8]`` layout.

    AutoAWQ packs output columns in ``[0, 4, 1, 5, 2, 6, 3, 7]`` nibble order
    along dim 1 for both ``qweight`` and ``qzeros`` (no ``+1`` zero-point bias).
    Uses pure-Rust E5 CPU repack when active (zero GPU temp VRAM spike), else
    processes K in bounded GPU chunks.
    """
    from sglang.srt.model_loader.rust_loader import rust_repack_awq_to_sm70_exllama

    rust_res = rust_repack_awq_to_sm70_exllama(qweight, scales, qzeros, group_size)
    if rust_res is not None:
        return rust_res

    device = qweight.device
    k, n8 = qweight.shape
    n = n8 * 8
    num_groups = k // group_size
    out_qw = torch.empty((n, k // 8), dtype=torch.int32, device=device)

    awq_shifts = torch.tensor(
        [0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=device
    )
    seq_shifts = torch.tensor(
        [0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32, device=device
    )
    # ExLlama shift for logical k offset j (0..7): (j // 2) * 4 + (j % 2) * 16.
    exl_shifts = torch.tensor(
        [0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=device
    )

    k_chunk = 256  # multiple of 8; temp buffer is ~256 * N * 4B
    for k0 in range(0, k, k_chunk):
        k1 = min(k, k0 + k_chunk)
        # [ck, n8, 8] -> [ck, n] nibbles in 0..15
        nib = ((qweight[k0:k1].unsqueeze(-1) >> awq_shifts) & 0xF).reshape(k1 - k0, n)
        # [n, ck // 8, 8] -> pack with ExLlama shifts -> [n, ck // 8]
        nib_t = nib.t().reshape(n, (k1 - k0) // 8, 8)
        packed = (nib_t << exl_shifts).sum(dim=-1, dtype=torch.int32)
        out_qw[:, k0 // 8 : k1 // 8].copy_(packed)

    # qzeros: [num_groups, n8] AWQ order -> [n8, num_groups] LSB-first sequential.
    qz_nib = (qzeros.unsqueeze(-1) >> awq_shifts) & 0xF  # [G, n8, 8]
    out_qz = (qz_nib << seq_shifts).sum(dim=-1, dtype=torch.int32).t().contiguous()
    out_scales = scales.t().contiguous()
    return out_qw, out_scales, out_qz


class AWQLinearKernel:
    def __init__(self, quant_config: Optional[QuantizationConfig] = None):
        self.quant_config = quant_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.qweight = torch.nn.Parameter(layer.qweight.data, requires_grad=False)
        layer.qzeros = torch.nn.Parameter(layer.qzeros.data, requires_grad=False)
        layer.scales = torch.nn.Parameter(layer.scales.data, requires_grad=False)
        layer._tsuki_sm70_awq = False

        if (
            self.quant_config is not None
            and self.quant_config.weight_bits == 4
            and _is_sm70_cuda_device(layer.qweight.device)
            and layer.qweight.dtype is torch.int32
            and layer.qzeros.dtype is torch.int32
            and layer.scales.dtype is torch.float16
        ):
            k = layer.qweight.shape[0]
            group_size = k if self.quant_config.group_size == -1 else int(self.quant_config.group_size)
            if (
                group_size > 0
                and k % 16 == 0
                and k % group_size == 0
                and layer.qzeros.shape[0] == k // group_size
                and layer.qzeros.shape[1] == layer.qweight.shape[1]
            ):
                from sglang.srt.layers.quantization.marlin_utils import (
                    tsuki_sm70_marlin_gemm_available,
                )

                if tsuki_sm70_marlin_gemm_available():
                    qw, sc, qz = _tsuki_repack_awq_to_sm70_exllama(
                        layer.qweight.data,
                        layer.scales.data,
                        layer.qzeros.data,
                        group_size,
                    )
                    replace_parameter(layer, "qweight", qw)
                    replace_parameter(layer, "scales", sc)
                    replace_parameter(layer, "qzeros", qz)
                    layer._tsuki_sm70_group_size = group_size
                    layer._tsuki_sm70_awq = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if getattr(layer, "_tsuki_sm70_awq", False):
            from sglang.kernels.ops.quantization.tsuki_sm70_marlin_gemm import (
                can_use_tsuki_sm70_marlin,
                tsuki_sm70_marlin_gemm,
            )

            reshaped_x = x.reshape(-1, x.shape[-1])
            if not reshaped_x.is_contiguous():
                reshaped_x = reshaped_x.contiguous()
            group_size = layer._tsuki_sm70_group_size
            if can_use_tsuki_sm70_marlin(
                reshaped_x,
                layer.qweight,
                layer.scales,
                group_size=group_size,
                qzeros=layer.qzeros,
            ):
                out = tsuki_sm70_marlin_gemm(
                    reshaped_x,
                    layer.qweight,
                    layer.scales,
                    group_size=group_size,
                    qzeros=layer.qzeros,
                    zp_bias=0,
                    qzeros_add1=False,
                )
                if bias is not None:
                    out.add_(bias)
                return out.reshape(x.shape[:-1] + (out.shape[-1],))

        qweight = layer.qweight
        scales = layer.scales
        qzeros = layer.qzeros
        pack_factor = self.quant_config.pack_factor
        out_shape = x.shape[:-1] + (qweight.shape[-1] * pack_factor,)
        reshaped_x = x.reshape(-1, x.shape[-1])
        out = awq_dequantize(qweight, scales, qzeros)
        out = torch.matmul(reshaped_x, out)

        if bias is not None:
            out.add_(bias)
        return out.reshape(out_shape)


class AWQMarlinLinearKernel:
    def __init__(self, quant_config: Optional[QuantizationConfig] = None):
        self.quant_config = quant_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        device = layer.qweight.device
        layer.qweight = torch.nn.Parameter(layer.qweight.data, requires_grad=False)
        layer.qzeros = torch.nn.Parameter(layer.qzeros.data, requires_grad=False)
        layer.scales = torch.nn.Parameter(layer.scales.data, requires_grad=False)

        layer.workspace = marlin_make_workspace(device)

        marlin_qweight = awq_marlin_repack(
            layer.qweight,
            size_k=layer.input_size_per_partition,
            size_n=layer.output_size_per_partition,
            num_bits=self.quant_config.quant_type.size_bits,
        )
        replace_parameter(layer, "qweight", marlin_qweight)

        marlin_scales = marlin_permute_scales(
            layer.scales,
            size_k=layer.input_size_per_partition,
            size_n=layer.output_size_per_partition,
            group_size=self.quant_config.group_size,
        )
        replace_parameter(layer, "scales", marlin_scales)

        marlin_zp = awq_to_marlin_zero_points(
            layer.qzeros,
            size_k=layer.num_groups,
            size_n=layer.output_size_per_partition,
            num_bits=self.quant_config.quant_type.size_bits,
        )
        replace_parameter(layer, "qzeros", marlin_zp)

        layer.g_idx = marlin_make_empty_g_idx(device)
        layer.g_idx_sort_indices = marlin_make_empty_g_idx(device)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return apply_awq_marlin_linear(
            input=x,
            weight=layer.qweight,
            weight_scale=layer.scales,
            weight_zp=layer.qzeros,
            g_idx=layer.g_idx,
            g_idx_sort_indices=layer.g_idx_sort_indices,
            workspace=layer.workspace,
            quant_type=self.quant_config.quant_type,
            output_size_per_partition=layer.output_size_per_partition,
            input_size_per_partition=layer.input_size_per_partition,
            bias=bias,
        )


class AWQMoEKernel:
    def __init__(self, quant_config: Optional[QuantizationConfig] = None):
        self.quant_config = quant_config
        self.runner: Optional[MoeRunner] = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        num_experts = layer.w13_qweight.shape[0]
        device = layer.w13_qweight.device

        layer.w13_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty((num_experts, 0), dtype=torch.int32, device=device),
            requires_grad=False,
        )
        layer.w2_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty((num_experts, 0), dtype=torch.int32, device=device),
            requires_grad=False,
        )

        marlin_w13_qweight = awq_marlin_moe_repack(
            layer.w13_qweight,
            layer.w13_g_idx_sort_indices,
            size_k=layer.w13_qweight.shape[1],
            size_n=layer.w13_qweight.shape[2] * self.quant_config.pack_factor,
            num_bits=self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w13_qweight", marlin_w13_qweight)

        marlin_w2_qweight = awq_marlin_moe_repack(
            layer.w2_qweight,
            layer.w2_g_idx_sort_indices,
            size_k=layer.w2_qweight.shape[1],
            size_n=layer.w2_qweight.shape[2] * self.quant_config.pack_factor,
            num_bits=self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w2_qweight", marlin_w2_qweight)

        # w13 is (hidden_size -> 2 * intermediate_size_per_partition), so its
        # scale permutation must key off the *input* dim, not the w2 K dim.
        marlin_w13_scales = marlin_moe_permute_scales(
            s=layer.w13_scales,
            size_k=layer.hidden_size,
            size_n=layer.w13_scales.shape[2],
            group_size=self.quant_config.group_size,
        )
        replace_parameter(layer, "w13_scales", marlin_w13_scales)

        marlin_w2_scales = marlin_moe_permute_scales(
            s=layer.w2_scales,
            size_k=layer.intermediate_size_per_partition,
            size_n=layer.w2_scales.shape[2],
            group_size=self.quant_config.group_size,
        )
        replace_parameter(layer, "w2_scales", marlin_w2_scales)

        marlin_w13_zp = moe_awq_to_marlin_zero_points(
            layer.w13_qzeros,
            size_k=layer.w13_qzeros.shape[1],
            size_n=layer.w13_qzeros.shape[2] * self.quant_config.pack_factor,
            num_bits=self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w13_qzeros", marlin_w13_zp)

        marlin_w2_zp = moe_awq_to_marlin_zero_points(
            layer.w2_qzeros,
            size_k=layer.w2_qzeros.shape[1],
            size_n=layer.w2_qzeros.shape[2] * self.quant_config.pack_factor,
            num_bits=self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w2_qzeros", marlin_w2_zp)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if self.runner is None:
            raise RuntimeError("moe runner is not initialized")

        quant_info = MarlinMoeQuantInfo(
            w13_qweight=layer.w13_qweight,
            w2_qweight=layer.w2_qweight,
            w13_scales=layer.w13_scales,
            w2_scales=layer.w2_scales,
            w13_g_idx_sort_indices=layer.w13_g_idx_sort_indices,
            w2_g_idx_sort_indices=layer.w2_g_idx_sort_indices,
            w13_qzeros=layer.w13_qzeros,
            w2_qzeros=layer.w2_qzeros,
            weight_bits=self.quant_config.weight_bits,
        )
        return self.runner.run(dispatch_output, quant_info)
