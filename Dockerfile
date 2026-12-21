ARG BASE_IMAGE=lmsysorg/sglang:dev
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.source="https://github.com/tsukinokan-studio/Tsukinokan-Sglang" \
      org.opencontainers.image.description="Tsukinokan-Sglang optimized for < SM89 (Ampere & legacy NVIDIA GPUs) with FP8 PLE bit-decode, fused QSA decode, and topology auto-tuning." \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.url="https://tsukinokan.com/"

COPY python/sglang/launch_server.py /sgl-workspace/sglang/python/sglang/launch_server.py
COPY python/sglang/srt/utils/tsukinokan_topology.py /sgl-workspace/sglang/python/sglang/srt/utils/tsukinokan_topology.py
COPY python/sglang/srt/models/qwen4_exp.py /sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py
COPY python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py /sgl-workspace/sglang/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
COPY python/sglang/srt/layers/attention/qsa/sparse_attn.py /sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa/sparse_attn.py
COPY python/sglang/srt/arg_groups/fields/spec.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/fields/spec.py
COPY python/sglang/srt/arg_groups/field_order.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/field_order.py
COPY python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py
COPY python/sglang/srt/arg_groups/speculative_hook.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/speculative_hook.py
COPY python/sglang/srt/speculative/adaptive_spec_params.py /sgl-workspace/sglang/python/sglang/srt/speculative/adaptive_spec_params.py
COPY python/sglang/srt/speculative/eagle_worker_v2.py /sgl-workspace/sglang/python/sglang/srt/speculative/eagle_worker_v2.py
COPY python/sglang/srt/model_executor/cuda_graph_config.py /sgl-workspace/sglang/python/sglang/srt/model_executor/cuda_graph_config.py
COPY python/sglang/srt/arg_groups/memory_hook.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/memory_hook.py
COPY python/sglang/srt/multimodal/cache/prefix_identity.py /sgl-workspace/sglang/python/sglang/srt/multimodal/cache/prefix_identity.py
COPY python/sglang/srt/multimodal/processors/qwen_vl.py /sgl-workspace/sglang/python/sglang/srt/multimodal/processors/qwen_vl.py
COPY python/sglang/srt/entrypoints/openai/serving_chat.py /sgl-workspace/sglang/python/sglang/srt/entrypoints/openai/serving_chat.py
COPY python/sglang/srt/utils/patch_tokenizer.py /sgl-workspace/sglang/python/sglang/srt/utils/patch_tokenizer.py
COPY python/sglang/srt/environ.py /sgl-workspace/sglang/python/sglang/srt/environ.py
COPY python/sglang/srt/arg_groups/model_overrides/gemma4.py /sgl-workspace/sglang/python/sglang/srt/arg_groups/model_overrides/gemma4.py
COPY python/sglang/srt/model_executor/model_runner_components/load_model_utils.py /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/load_model_utils.py
COPY python/sglang/srt/models/gemma4_causal.py /sgl-workspace/sglang/python/sglang/srt/models/gemma4_causal.py
COPY python/sglang/srt/models/gemma4_mm.py /sgl-workspace/sglang/python/sglang/srt/models/gemma4_mm.py
COPY scripts/preflight_check.py /usr/local/bin/tsukinokan-preflight

RUN chmod +x /usr/local/bin/tsukinokan-preflight && \
    python3 -m py_compile \
      /sgl-workspace/sglang/python/sglang/launch_server.py \
      /sgl-workspace/sglang/python/sglang/srt/utils/tsukinokan_topology.py \
      /sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa/sparse_attn.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/fields/spec.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/field_order.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/speculative_hook.py \
      /sgl-workspace/sglang/python/sglang/srt/speculative/adaptive_spec_params.py \
      /sgl-workspace/sglang/python/sglang/srt/speculative/eagle_worker_v2.py \
      /sgl-workspace/sglang/python/sglang/srt/model_executor/cuda_graph_config.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/memory_hook.py \
      /sgl-workspace/sglang/python/sglang/srt/multimodal/cache/prefix_identity.py \
      /sgl-workspace/sglang/python/sglang/srt/multimodal/processors/qwen_vl.py \
      /sgl-workspace/sglang/python/sglang/srt/entrypoints/openai/serving_chat.py \
      /sgl-workspace/sglang/python/sglang/srt/utils/patch_tokenizer.py \
      /sgl-workspace/sglang/python/sglang/srt/environ.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/model_overrides/gemma4.py \
      /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/load_model_utils.py \
      /sgl-workspace/sglang/python/sglang/srt/models/gemma4_causal.py \
      /sgl-workspace/sglang/python/sglang/srt/models/gemma4_mm.py \
      /usr/local/bin/tsukinokan-preflight && \
    /usr/local/bin/tsukinokan-preflight --self-test
