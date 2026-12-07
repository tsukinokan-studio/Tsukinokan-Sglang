ARG BASE_IMAGE=lmsysorg/sglang:qwen4
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.source="https://github.com/tsukinokan-studio/Tsukinokan-Sglang" \
      org.opencontainers.image.description="Tsukinokan-Sglang optimized for < SM89 (Ampere & legacy NVIDIA GPUs) with FP8 PLE bit-decode, fused QSA decode, and topology auto-tuning." \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.url="https://tsukinokan.com/"

COPY python/sglang/srt/models/qwen4_exp.py /sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py
COPY python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py /sgl-workspace/sglang/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
COPY python/sglang/srt/layers/attention/qsa/sparse_attn.py /sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa/sparse_attn.py
COPY python/sglang/srt/arg_groups/fields/spec.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/fields/spec.py
COPY python/sglang/srt/arg_groups/field_order.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/field_order.py
COPY python/sglang/srt/arg_groups/speculative_hook.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/speculative_hook.py
COPY python/sglang/srt/speculative/adaptive_spec_params.py /sgl-workspace/sglang/python/sglang/srt/speculative/adaptive_spec_params.py
COPY python/sglang/srt/model_executor/model_runner_components/load_model_utils.py /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/load_model_utils.py
COPY python/sglang/srt/configs/model_config.py /sgl-workspace/sglang/python/sglang/srt/configs/model_config.py
COPY python/sglang/srt/model_executor/model_runner.py /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py
COPY python/sglang/srt/arg_groups/model_override_base.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/model_override_base.py
COPY python/sglang/kernels/ops/attention/extend_attention.py /sgl-workspace/sglang/python/sglang/kernels/ops/attention/extend_attention.py
COPY python/sglang/kernels/ops/quantization/gptq_triton.py /sgl-workspace/sglang/python/sglang/kernels/ops/quantization/gptq_triton.py
COPY python/sglang/srt/layers/quantization/gptq/gptq.py /sgl-workspace/sglang/python/sglang/srt/layers/quantization/gptq/gptq.py
COPY python/sglang/srt/hardware_backend/gpu/quantization/gptq_triton_kernels.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/gpu/quantization/gptq_triton_kernels.py
COPY python/sglang/srt/layers/layernorm.py /sgl-workspace/sglang/python/sglang/srt/layers/layernorm.py
COPY python/sglang/srt/layers/activation.py /sgl-workspace/sglang/python/sglang/srt/layers/activation.py
COPY python/sglang/srt/layers/sampler.py /sgl-workspace/sglang/python/sglang/srt/layers/sampler.py
COPY scripts/preflight_check.py /usr/local/bin/tsukinokan-preflight

RUN chmod +x /usr/local/bin/tsukinokan-preflight && \
    python3 -m py_compile \
      /sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa/sparse_attn.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/fields/spec.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/field_order.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/speculative_hook.py \
      /sgl-workspace/sglang/python/sglang/srt/speculative/adaptive_spec_params.py \
      /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/load_model_utils.py \
      /sgl-workspace/sglang/python/sglang/srt/configs/model_config.py \
      /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/model_override_base.py \
      /sgl-workspace/sglang/python/sglang/kernels/ops/attention/extend_attention.py \
      /sgl-workspace/sglang/python/sglang/kernels/ops/quantization/gptq_triton.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/quantization/gptq/gptq.py \
      /sgl-workspace/sglang/python/sglang/srt/hardware_backend/gpu/quantization/gptq_triton_kernels.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/layernorm.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/activation.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/sampler.py \
      /usr/local/bin/tsukinokan-preflight
