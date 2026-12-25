# syntax=docker/dockerfile:1

# Toolchain base: verified dev image (linux/amd64, CUDA 13.4.1, Rust + uv,
# SGLANG_BUILD_COMMIT=2e64d25d13, flashinfer 0.7.7, editable sglang install).
ARG BASE_IMAGE=lmsysorg/sglang:dev@sha256:04b1f2ec123df7d081be35d6bc333cc01bf75668b47d7fd5029cd20c7b9dd2d1
FROM ${BASE_IMAGE}

# Build provenance; CI injects the commit under test via --build-arg.
ARG TSUKINOKAN_BUILD_COMMIT=unknown
ENV SGLANG_BUILD_COMMIT=${TSUKINOKAN_BUILD_COMMIT} \
    SGLANG_BUILD_URL="" \
    SGLANG_IMAGE_TAG=""

# flashinfer pin that python/pyproject.toml must declare; drift fails the build.
ENV FLASHINFER_VERSION=0.7.8

# Compatible sgl-nvidia-mega commit paired with our synced sglang tree
# (uses enable_megakernel, current_platform.is_cuda(), and dynamic RESOLUTION_STEP).
# Do not pin to docker/mega-release-ref.txt (77360f1f predates upstream #53202).
ARG SGL_NVIDIA_MEGA_REPO=https://github.com/sgl-project/sgl-nvidia-mega.git
ARG SGL_NVIDIA_MEGA_COMMIT=f6147569b0d86d9836130bece83beec113d7e440

LABEL org.opencontainers.image.source="https://github.com/tsukinokan-studio/Tsukinokan-Sglang" \
      org.opencontainers.image.description="Tsukinokan-Sglang optimized for < SM89 (Ampere & legacy NVIDIA GPUs) with FP8 PLE bit-decode, fused QSA decode, and topology auto-tuning." \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.url="https://tsukinokan.com/"

WORKDIR /sgl-workspace/sglang

# Drop the base image's stale editable sglang (2e64d25d13) and its source
# trees first: its RECORD points into the old tree, so uninstalling before
# COPY can never remove files from the new tree.
# Replace the base image's stale sgl-nvidia-mega (9a9e6a16, which read removed
# cfg.enable_nvidia_megakernel after upstream #53202) with a pinned compatible
# commit so one image supports both < SM89 (inert) and SM103 (--enable-megakernel).
RUN uv pip uninstall sglang && \
    rm -rf /sgl-workspace/sglang/python /sgl-workspace/sglang/rust /sgl-workspace/sglang/proto \
           /sgl-workspace/sgl-nvidia-mega /sgl-workspace/sgl-nvidia-mega.commit && \
    mkdir -p /sgl-workspace/sgl-nvidia-mega && \
    git -C /sgl-workspace/sgl-nvidia-mega init && \
    git -C /sgl-workspace/sgl-nvidia-mega remote add origin "${SGL_NVIDIA_MEGA_REPO}" && \
    git -C /sgl-workspace/sgl-nvidia-mega fetch --depth 1 origin "${SGL_NVIDIA_MEGA_COMMIT}" && \
    git -C /sgl-workspace/sgl-nvidia-mega checkout --detach FETCH_HEAD && \
    git -C /sgl-workspace/sgl-nvidia-mega rev-parse HEAD > /sgl-workspace/sgl-nvidia-mega.commit && \
    uv pip install --no-deps -e /sgl-workspace/sgl-nvidia-mega

# Replace the base checkout with the full python/rust/proto trees plus the
# version helper and the license/readme files the build metadata needs.
COPY python/ /sgl-workspace/sglang/python/
COPY rust/ /sgl-workspace/sglang/rust/
COPY proto/ /sgl-workspace/sglang/proto/
COPY scripts/release/get_version_tag.py /sgl-workspace/sglang/scripts/release/get_version_tag.py
COPY LICENSE /sgl-workspace/sglang/LICENSE
COPY README.md /sgl-workspace/sglang/README.md

# Drift gate: python/pyproject.toml must pin exactly the expected
# flashinfer_python[cu13] version (0.7.7 -> 0.7.8 relative to the base image).
RUN set -eux; \
    grep -F "\"flashinfer_python[cu13]==${FLASHINFER_VERSION}\"" python/pyproject.toml; \
    # setuptools resolves readme/license relative to python/; mirror root copies.
    cp LICENSE python/LICENSE; \
    cp README.md python/README.md

# Rebuild every Rust extension (sglang-bench, sglang-mm, sglang-server,
# sglang-radix-tree) against the image's installed torch: no build isolation,
# no dependency churn, same torch as runtime. Cargo target dirs are
# cache-mounted to keep image layers small; CARGO_BUILD_JOBS=2 caps memory.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cargo/git \
    --mount=type=cache,target=/sgl-workspace/sglang/rust/target \
    --mount=type=cache,target=/sgl-workspace/sglang/rust/sglang-radix-tree/target \
    set -eux; \
    uv pip install "setuptools>=61" "setuptools-rust>=1.11" "setuptools-scm>=8" wheel; \
    CARGO_BUILD_JOBS=2 uv pip install --no-build-isolation --no-deps --reinstall-package sglang -e ./python; \
    # Align flashinfer with the pyproject pin. flashinfer-python resolves from
    # the default index (as in the base image); cubin is CUDA-version-agnostic
    # and comes from the flashinfer index.
    uv pip install --no-deps "flashinfer-python[cu13]==${FLASHINFER_VERSION}"; \
    uv pip install --no-deps "flashinfer-cubin==${FLASHINFER_VERSION}" --index-url https://flashinfer.ai/whl; \
    # jit-cache is CUDA-specific: align the meta-package and every preinstalled
    # per-arch flashinfer-jit-cache-sm* provider to FLASHINFER_VERSION so the
    # runtime loader does not reject mismatched 0.7.7+cu134 wheels.
    JIT_PKGS=$(python3 -c '
import os
from importlib.metadata import distributions
ver = os.environ["FLASHINFER_VERSION"]
names = sorted({
    d.metadata["Name"].lower().replace("_", "-")
    for d in distributions()
    if d.metadata["Name"]
    and (
        d.metadata["Name"].lower().replace("_", "-") == "flashinfer-jit-cache"
        or d.metadata["Name"].lower().replace("_", "-").startswith("flashinfer-jit-cache-sm")
    )
})
print(" ".join(f"{n}=={ver}" for n in names))
'); \
    if [ -n "${JIT_PKGS}" ]; then \
        uv pip install --no-deps ${JIT_PKGS} --index-url https://flashinfer.ai/whl/cu134; \
    fi; \
    # foundry-core is an optional dependency; only re-pin when installed.
    if uv pip show foundry-core >/dev/null 2>&1; then \
        uv pip install --no-deps "foundry-core>=0.1,<0.2"; \
    fi

# Build-time verification (CPU only; no GPU, no model download, no service):
# - sglang resolves from the freshly copied tree
# - ServerArgs dummy resolve exercises the argument pipeline
# - import three CPU modules and locate fp4_compressed_kv via find_spec
# - the rebuilt Rust extensions load against the image's torch
RUN python3 - <<'PY'
import importlib.util
import os

commit = os.environ.get("SGLANG_BUILD_COMMIT", "unknown")
print(f"SGLANG_BUILD_COMMIT={commit}")

import sglang
expected_root = "/sgl-workspace/sglang/python/sglang"
assert sglang.__file__ and sglang.__file__.startswith(expected_root + os.sep), (
    f"sglang resolves to {sglang.__file__}, expected under {expected_root}"
)
print(f"sglang resolves to {sglang.__file__}")

from importlib.metadata import distributions, entry_points
from unittest.mock import patch

mega_eps = [
    ep.name
    for ep in entry_points(group="sglang.srt.plugins")
    if ep.name == "nvidia_megakernel"
]
assert mega_eps, "expected nvidia_megakernel plugin to be registered"
print(f"nvidia_megakernel plugin registered: {mega_eps}")

from sglang.srt.arg_groups.resolution_hooks import _HOOKS, run_hook
from sglang.srt.kernel_plugins.nvidia.binding import handle_nvidia_megakernel
from sglang.srt.platforms import current_platform
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import ServerArgs

load_plugins()
registered_steps = [
    step for step in ("handle_nvidia_megakernel", "resolve_megakernel") if _HOOKS.get(step)
]
assert registered_steps, (
    f"sgl-nvidia-mega registered no megakernel resolution hook; _HOOKS keys={sorted(_HOOKS)}"
)
print(f"nvidia_megakernel resolution hooks registered: {registered_steps}")

sa = ServerArgs(model_path="dummy", device="cpu")
sa.resolve_once()
assert hasattr(sa, "enable_megakernel"), "ServerArgs missing enable_megakernel field"
with patch.object(current_platform, "is_cuda", return_value=True):
    run_hook(handle_nvidia_megakernel, sa)
print(f"ServerArgs resolved and CUDA megakernel hook verified: device={getattr(sa, 'device', None)} model_path={getattr(sa, 'model_path', None)}")

expected_fi = os.environ["FLASHINFER_VERSION"]
mismatched_jit = []
for dist in distributions():
    raw_name = dist.metadata["Name"] or ""
    name = raw_name.lower().replace("_", "-")
    if name == "flashinfer-jit-cache" or name.startswith("flashinfer-jit-cache-sm"):
        ver = dist.version
        if not (ver == expected_fi or ver.startswith(expected_fi + "+")):
            mismatched_jit.append((name, ver))
assert not mismatched_jit, (
    f"flashinfer-jit-cache version drift vs {expected_fi}: {mismatched_jit}"
)
print(f"flashinfer-jit-cache packages aligned to {expected_fi}")

# The four modules the overlay image was missing. Three are pure Python and
# import cleanly on CPU; fp4_compressed_kv pulls in torch/triton, so verify
# it with find_spec only to avoid hardware kernel init in a CPU-only build.
importable = [
    "sglang.srt.arg_groups.auto_kv_sizing",
    "sglang.srt.entrypoints.openai.tool_call_constraint_cache",
    "sglang.srt.entrypoints.search.web_tools",
]
for name in importable:
    __import__(name)
    print(f"import ok: {name}")

fp4 = "sglang.kernels.ops.quantization.fp4_compressed_kv"
assert importlib.util.find_spec(fp4) is not None, f"missing module: {fp4}"
print(f"located (torch/triton module, import skipped in CPU build): {fp4}")

# The rebuilt Rust extensions must load against the installed torch.
rust_extensions = [
    "sglang.srt.rust_extensions._bench",
    "sglang.srt.rust_extensions._multimodal",
    "sglang.srt.rust_extensions._server",
    "sglang.srt.mem_cache.rust_tree_core.mem_cache",
]
for name in rust_extensions:
    __import__(name)
    print(f"rust extension loaded: {name}")

print("build-time checks passed")
PY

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