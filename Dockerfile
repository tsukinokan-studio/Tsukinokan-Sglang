# syntax=docker/dockerfile:1

# Toolchain base: latest upstream nightly dev image (lmsysorg/sglang-nightly:dev,
# nightly-dev-20261227-27d4cdf4; linux/amd64, CUDA 13.4.1, Rust + uv, flashinfer 0.7.8).
ARG BASE_IMAGE=lmsysorg/sglang-nightly:dev@sha256:693125be474141922d0c757ae3722913a5254db027bc2aadf24d187a21759203
FROM ${BASE_IMAGE}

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
RUN uv pip uninstall sglang && \
    rm -rf /sgl-workspace/sglang/python /sgl-workspace/sglang/rust /sgl-workspace/sglang/proto

# Build the Rust extensions in their own cacheable layer before copying the
# full python/ tree, so normal Python-only edits reuse the compiled .so files
# from GHCR buildcache instead of spending ~20 min recompiling with LTO.
COPY rust/ /sgl-workspace/sglang/rust/
COPY proto/ /sgl-workspace/sglang/proto/
COPY scripts/release/get_version_tag.py /sgl-workspace/sglang/scripts/release/get_version_tag.py
COPY LICENSE /sgl-workspace/sglang/LICENSE
COPY NOTICE /sgl-workspace/sglang/NOTICE
COPY README.md /sgl-workspace/sglang/README.md
COPY python/pyproject.toml python/setup.py /sgl-workspace/sglang/python/
COPY python/sglang/srt/rust_extensions/torch_build.py /sgl-workspace/sglang/python/sglang/srt/rust_extensions/torch_build.py
COPY python/sglang/srt/multimodal/media_networks.json /sgl-workspace/sglang/python/sglang/srt/multimodal/media_networks.json
COPY python/sglang/srt/utils/auth_levels.json /sgl-workspace/sglang/python/sglang/srt/utils/auth_levels.json

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cargo/git \
    --mount=type=cache,target=/sgl-workspace/sglang/rust/target \
    --mount=type=cache,target=/sgl-workspace/sglang/rust/sglang-radix-tree/target \
    set -eux; \
    cp LICENSE python/LICENSE; \
    cp NOTICE python/NOTICE; \
    cp README.md python/README.md; \
    mkdir -p \
      python/sglang/srt/rust_extensions \
      python/sglang/srt/mem_cache/rust_tree_core \
      python/sglang/srt/mem_cache/storage/tsuki_l3; \
    uv pip install "setuptools>=61" "setuptools-rust>=1.11" "setuptools-scm>=8" wheel; \
    (cd python && CARGO_BUILD_JOBS=2 python3 setup.py build_rust --inplace); \
    mkdir -p /sgl-workspace/rust-so; \
    find python/sglang -name '*.so' -exec cp --parents {} /sgl-workspace/rust-so/ \; ; \
    test "$(find /sgl-workspace/rust-so -name '*.so' | wc -l)" -ge 5

# Ensure sgl-nvidia-mega matches the pinned compatible commit so one image
# supports both < SM89 (inert) and SM103 (--enable-megakernel).
# Skip delete+reinstall when the base image already ships this exact commit.
RUN set -eux; \
    CUR="$(git -C /sgl-workspace/sgl-nvidia-mega rev-parse HEAD 2>/dev/null || true)"; \
    if [ "${CUR}" = "${SGL_NVIDIA_MEGA_COMMIT}" ] && uv pip show sgl-nvidia-mega >/dev/null 2>&1; then \
        echo "sgl-nvidia-mega already at ${SGL_NVIDIA_MEGA_COMMIT}; skipping reinstall"; \
        printf '%s\n' "${CUR}" > /sgl-workspace/sgl-nvidia-mega.commit; \
    else \
        rm -rf /sgl-workspace/sgl-nvidia-mega /sgl-workspace/sgl-nvidia-mega.commit; \
        mkdir -p /sgl-workspace/sgl-nvidia-mega; \
        git -C /sgl-workspace/sgl-nvidia-mega init; \
        git -C /sgl-workspace/sgl-nvidia-mega remote add origin "${SGL_NVIDIA_MEGA_REPO}"; \
        git -C /sgl-workspace/sgl-nvidia-mega fetch --depth 1 origin "${SGL_NVIDIA_MEGA_COMMIT}"; \
        git -C /sgl-workspace/sgl-nvidia-mega checkout --detach FETCH_HEAD; \
        git -C /sgl-workspace/sgl-nvidia-mega rev-parse HEAD > /sgl-workspace/sgl-nvidia-mega.commit; \
        uv pip install --no-deps -e /sgl-workspace/sgl-nvidia-mega; \
    fi

# Align flashinfer and optional foundry-core BEFORE COPY python/ so Python-only
# edits never invalidate heavy FlashInfer layers; skip installs when versions
# already match FLASHINFER_VERSION to avoid duplicate overlay layers.
RUN --mount=type=cache,target=/root/.cache/uv python3 - <<'PY'
import os
import re
import subprocess
from importlib.metadata import PackageNotFoundError, distributions, version

ver = os.environ["FLASHINFER_VERSION"]


def ok(v: str) -> bool:
    return v == ver or v.startswith(ver + "+")


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def missing_spec(pkg: str, spec: str) -> list[str]:
    try:
        cur = version(pkg)
    except PackageNotFoundError:
        return [spec]
    return [] if ok(cur) else [spec]


py_pkgs = missing_spec("flashinfer-python", f"flashinfer-python[cu13]=={ver}")
cubin_pkgs = missing_spec("flashinfer-cubin", f"flashinfer-cubin=={ver}")

jit_pkgs: list[str] = []
seen_jit: set[str] = set()
for dist in distributions():
    raw_name = dist.metadata["Name"] or ""
    name = raw_name.lower().replace("_", "-")
    if name == "flashinfer-jit-cache" or name.startswith("flashinfer-jit-cache-sm"):
        if name in seen_jit:
            continue
        seen_jit.add(name)
        if not ok(dist.version):
            jit_pkgs.append(f"{name}=={ver}")

if py_pkgs:
    run(["uv", "pip", "install", "--no-deps", *py_pkgs])
if cubin_pkgs:
    run([
        "uv", "pip", "install", "--no-deps", *cubin_pkgs,
        "--index-url", "https://flashinfer.ai/whl",
    ])
if jit_pkgs:
    run([
        "uv", "pip", "install", "--no-deps", *sorted(jit_pkgs),
        "--index-url", "https://flashinfer.ai/whl/cu134",
    ])
if not (py_pkgs or cubin_pkgs or jit_pkgs):
    print(f"flashinfer packages already aligned to {ver}; skipping install")

# foundry-core is an optional dependency; only re-pin when installed and out of range.
try:
    fc_ver = version("foundry-core")
except PackageNotFoundError:
    fc_ver = None
if fc_ver is not None:
    m = re.match(r"^(\d+)\.(\d+)", fc_ver)
    if m is None or not ((0, 1) <= (int(m.group(1)), int(m.group(2))) < (0, 2)):
        run(["uv", "pip", "install", "--no-deps", "foundry-core>=0.1,<0.2"])
PY

# Copy the full python/ tree after the cached Rust and FlashInfer layers.
COPY python/ /sgl-workspace/sglang/python/

# Drift gate: python/pyproject.toml must pin exactly the expected
# flashinfer_python[cu13] version.
RUN set -eux; \
    grep -F "\"flashinfer_python[cu13]==${FLASHINFER_VERSION}\"" python/pyproject.toml; \
    # setuptools resolves readme/license/notice relative to python/; mirror root copies.
    cp LICENSE python/LICENSE; \
    cp NOTICE python/NOTICE; \
    cp README.md python/README.md

# Install editable sglang reusing the prebuilt Rust extensions (no rebuild).
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eux; \
    SGLANG_BUILD_RUST_EXTS=none uv pip install --no-build-isolation --no-deps --reinstall-package sglang -e ./python; \
    cp -a /sgl-workspace/rust-so/python/. /sgl-workspace/sglang/python/; \
    rm -rf /sgl-workspace/rust-so

# Build provenance; CI injects the commit under test via --build-arg.
# Declared after the heavy build layers so changing the commit SHA does not
# invalidate the cached Rust extensions or FlashInfer layers in GHCR buildcache.
ARG TSUKINOKAN_BUILD_COMMIT=unknown
ENV SGLANG_BUILD_COMMIT=${TSUKINOKAN_BUILD_COMMIT} \
    SGLANG_BUILD_URL="" \
    SGLANG_IMAGE_TAG=""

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
    "sglang.srt.mem_cache.storage.tsuki_l3._core",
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
      /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/tsuki_sm8x_p2p_allreduce.py \
      /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/tsuki_sm8x_p2p_allreduce_tp4.py \
      /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/tsuki_sm8x_p2p_allreduce_tp4_kernels.py \
      /sgl-workspace/sglang/python/sglang/kernels/ops/layernorm/tsuki_sm8x_muse_fused.py \
      /sgl-workspace/sglang/python/sglang/kernels/ops/attention/tsuki_sm8x_verify_mqa.py \
      /sgl-workspace/sglang/python/sglang/kernels/ops/attention/dsa/tsuki_sm8x_mqa_logits.py \
      /sgl-workspace/sglang/python/sglang/kernels/ops/attention/dsa/sparse_mqa_indexer.py \
      /sgl-workspace/sglang/python/sglang/kernels/ops/attention/dsa/triton_sparse_mqa.py \
      /sgl-workspace/sglang/python/sglang/srt/models/mistral_large_5_indexer.py \
      /sgl-workspace/sglang/python/sglang/srt/arg_groups/nemotron_shortcut_hook.py \
      /sgl-workspace/sglang/python/sglang/srt/managers/scheduler_components/shm_tag_exchange.py \
      /usr/local/bin/tsukinokan-preflight && \
    /usr/local/bin/tsukinokan-preflight --self-test
