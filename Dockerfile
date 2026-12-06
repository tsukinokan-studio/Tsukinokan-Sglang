ARG BASE_IMAGE=lmsysorg/sglang@sha256:b947d019f7e5bff4a22208398ef01175f24a55b29ca3c2cb338f72d2f9cf7be5
FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.source="https://github.com/tsukinokan-studio/Tsukinokan-Sglang" \
      org.opencontainers.image.description="Tsukinokan-Sglang optimized for < SM89 (Ampere & legacy NVIDIA GPUs) with FP8 PLE bit-decode, fused QSA decode, and topology auto-tuning." \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.url="https://tsukinokan.com/"

COPY python/sglang/srt/models/qwen4_exp.py /sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py
COPY python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py /sgl-workspace/sglang/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
COPY python/sglang/srt/layers/attention/qsa/sparse_attn.py /sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa/sparse_attn.py
COPY scripts/preflight_check.py /usr/local/bin/tsukinokan-preflight

RUN chmod +x /usr/local/bin/tsukinokan-preflight && \
    python3 -m py_compile \
      /sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py \
      /sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa/sparse_attn.py \
      /usr/local/bin/tsukinokan-preflight
