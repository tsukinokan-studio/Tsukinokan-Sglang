# syntax=docker/dockerfile:1
# ============================================================================
# Tsukinokan-Sglang - v100 branch image (Tesla V100 / SM70 target)
#
# CUDA 12.8 toolkit + PyTorch cu126 wheels + TORCH_CUDA_ARCH_LIST=7.0.
#
# This branch is intentionally independent from the CUDA 13 upstream base:
# the image is built from source on a clean CUDA 12.8 toolkit, so it ships
# no CUDA 13 / cu130 components. The V100 runtime path uses Triton JIT
# kernels compiled for sm_70 and a float16 code path; the CUDA-13-only
# Python extras (flashinfer[cu13], humming-kernels[cu13], cutlass-dsl[cu13],
# nvshmem4py-cu13, cuda-python>=13) are excluded at install time.
#
# sglang's pyproject.toml pins a newer CUDA-13 torch stack (torch==2.15.0 /
# torchaudio==2.11.1 / torchvision==0.29.2), while the download.pytorch.org
# cu126 index stops at torch==2.14.1+cu126 / torchvision==0.29.1+cu126 /
# torchaudio==2.11.0+cu126 -- the latest CUDA-12 build that still carries
# sm_70 (Volta) kernels. The sed step below strips those exact pins before
# installing sglang so pip keeps the preinstalled cu126 wheels.
#
# VERIFICATION: the cu126 wheels pinned below (torch 2.14.1+cu126,
# torchvision 0.29.1+cu126, torchaudio 2.11.0+cu126) are published on
# download.pytorch.org/whl/cu126 (checked 2026-12-22); the SM70 hard gate
# below verifies sm_70 at build time.
# ============================================================================

ARG CUDA_VERSION=12.8.1
ARG UV_VERSION=latest
ARG PYTHON_VERSION=3.12

# PyTorch stack: cu126 local variant of the versions sglang pins.
ARG TORCH_VERSION=2.14.1+cu126
ARG TORCHVISION_VERSION=0.29.1+cu126
ARG TORCHAUDIO_VERSION=2.11.0+cu126
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04 AS base

ARG PYTHON_VERSION
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG TORCH_INDEX_URL

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="7.0" \
    PATH="/usr/local/cuda/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

LABEL org.opencontainers.image.source="https://github.com/tsukinokan-studio/Tsukinokan-Sglang" \
      org.opencontainers.image.description="Tsukinokan-Sglang v100 branch: Tesla V100 (SM70) target on CUDA 12.8 + PyTorch cu128, Triton JIT + float16 runtime." \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.url="https://tsukinokan.com/"

# --- Python 3.12 venv (uv-managed, matching the repo image pattern) ---
ARG UV_VERSION
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/sglang
RUN --mount=type=cache,target=/root/.cache/uv \
    uv --version \
    && uv python install ${PYTHON_VERSION} \
    && uv venv --seed --python ${PYTHON_VERSION} /opt/sglang \
    && uv pip install --upgrade pip \
    && uv pip install "setuptools>=61" "wheel" "setuptools-scm>=8" \
    && /opt/sglang/bin/python -VV
ENV PATH="/opt/sglang/bin:${PATH}"

# --- System build dependencies ---
RUN --mount=type=cache,target=/var/cache/apt,id=v100-apt \
    apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential cmake git curl wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# --- PyTorch cu126 wheels; the cu126 build carries sm_70 (Volta) kernels ---
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
      "torch==${TORCH_VERSION}" \
      "torchvision==${TORCHVISION_VERSION}" \
      "torchaudio==${TORCHAUDIO_VERSION}" \
      --index-strategy unsafe-best-match \
      --index-url ${TORCH_INDEX_URL} \
      --extra-index-url https://pypi.org/simple

# --- Install sglang from the v100 source tree (already contains the SM70
#     patches). CUDA-13-only dependencies are stripped from a temporary copy
#     of pyproject.toml before the install.
COPY python/ /tmp/sglang_src/
RUN SGLANG_KERNEL_SPEC=$(grep -oE 'sglang-kernel==[^",]+' /tmp/sglang_src/pyproject.toml | head -n1) \
    && /opt/sglang/bin/python -m pip freeze \
         | grep -E '^(torch|torchvision|torchaudio|triton)==' > /tmp/v100_constraints.txt \
    && cat /tmp/v100_constraints.txt \
    && sed -i \
      -e '/cuda-python>=13\.0/d' \
      -e '/flashinfer_python\[cu13\]/d' \
      -e '/humming-kernels\[cu13\]/d' \
      -e '/nvidia-cutlass-dsl\[cu13\]/d' \
      -e '/nvshmem4py-cu13/d' \
      -e '/"torch==/d' \
      -e '/"torchaudio==/d' \
      -e '/"torchvision==/d' \
      -e '/"torchcodec==/d' \
      -e '/"sgl-fa3==/d' \
      -e '/"sgl-flash-mla==/d' \
      -e '/"sgl-deep-ep==/d' \
      -e '/"sgl-deep-gemm==/d' \
      -e '/"sglang-kernel==/d' \
      /tmp/sglang_src/pyproject.toml \
    && SGLANG_BUILD_RUST_EXTS=none \
       SETUPTOOLS_SCM_PRETEND_VERSION=0.0.7.post70 \
       /opt/sglang/bin/python -m pip install --no-build-isolation \
         -c /tmp/v100_constraints.txt \
         --extra-index-url https://pypi.org/simple \
         /tmp/sglang_src \
    && if [ -n "${SGLANG_KERNEL_SPEC}" ]; then \
         /opt/sglang/bin/python -m pip install --no-cache-dir --no-deps "${SGLANG_KERNEL_SPEC}"; \
       fi \
    && /opt/sglang/bin/python -m pip install --no-cache-dir --no-deps "sentencepiece==0.2.1" \
    && rm -rf /tmp/sglang_src /tmp/v100_constraints.txt

# --- Remove CUDA-13-only wheels that cannot run on the CUDA 12.8 / SM70
#     (Tesla V100) target. The sglang source tree pulls these Hopper+ /
#     CUDA-13 AOT packages in by default, but they all link against
#     lib*.so.13 and ship no SM70 build; the V100 kernel path uses the
#     Triton/JIT backends instead (triton_sm70_* op modules).
#     torchcodec's PyPI default wheel is CUDA-13-linked too, and no
#     0.17.0+cu126/cu128 build exists on download.pytorch.org (its cu126
#     and cu128 indexes stop at 0.9.1), so video decoding falls back to
#     decord (installed below). torch_memory_saver keeps its cu12 hooks;
#     only the unused cu13 hook binaries are removed. Triton's CUDA-13
#     cupti-blackwell profiling variant (150 MB, used only on Blackwell+
#     GPUs per triton/profiler/profile.py) is removed as well, so the
#     image ships no .so.13 file at all. sglang-kernel is handled in the
#     next step: the package stays (sglang imports its wrappers at module
#     level) but its CUDA-13 binaries are stripped and its loader neutered.
RUN /opt/sglang/bin/python -m pip uninstall -y \
      torchcodec \
      sgl-fa3 \
      sgl-flash-mla \
      sgl-deep-ep \
      sgl-deep-gemm \
    && rm -f /opt/sglang/lib/python3.12/site-packages/torch_memory_saver_hook_mode_*_cu13.abi3.so \
    && rm -rf /opt/sglang/lib/python3.12/site-packages/triton/backends/nvidia/lib/cupti-blackwell \
    && /opt/sglang/bin/python -m pip install --no-cache-dir "decord==0.6.0"

# --- Keep the sglang-kernel Python package but strip every CUDA-13 AOT
#     binary (sm90/sm100 common_ops + the cp311 infllm_ops): no SM70 build
#     exists. The loader is patched to return None instead of raising when
#     no common_ops binary is present, so `import sgl_kernel` succeeds and
#     the Triton/JIT backends serve the V100 runtime path.
RUN find /opt/sglang/lib/python3.12/site-packages/sgl_kernel -type f \( -name '*.so' -o -name '*.so.*' \) -delete \
    && /opt/sglang/bin/python - <<'PYEOF'
p = "/opt/sglang/lib/python3.12/site-packages/sgl_kernel/load_utils.py"
with open(p, encoding="utf-8") as f:
    s = f.read()
old = '    logger.debug(error_msg)\n    raise ImportError(error_msg)'
new = ('    logger.debug(error_msg)\n'
       '    # No AOT common_ops for this GPU (e.g. SM70 / CUDA 12.8): return\n'
       '    # None so the package stays importable; the Triton/JIT backends\n'
       '    # serve such devices instead.\n'
       '    logger.info("[sgl_kernel] AOT kernels disabled: no common_ops for this GPU")\n'
       '    return None')
assert s.count(old) == 1, s.count(old)
with open(p, "w", encoding="utf-8", newline="\n") as f:
    f.write(s.replace(old, new))
print("sgl_kernel loader patched for SM70")
PYEOF

# --- SM70 hard gate: fail the build unless nvcc is CUDA 12.8 and the
#     installed PyTorch reports sm_70 in its compiled architecture list.
RUN set -eu; \
    nvcc --version; \
    if ! nvcc --version | grep -q "release 12.8"; then echo "ERROR: expected nvcc CUDA 12.8"; exit 1; fi; \
    /opt/sglang/bin/python -c "import torch; a = torch.cuda.get_arch_list(); print('torch arch list:', a); assert 'sm_70' in a, 'sm_70 missing from torch arch list: ' + str(a); print('SM70 gate passed: nvcc 12.8 + sm_70 in torch arch list')"; \
    if find /opt/sglang/lib/python3.12/site-packages -type f \( -name '*.so' -o -name '*.so.*' \) \
         -exec readelf -d {} + 2>/dev/null \
       | grep -E '\.so\.13\]|\[libcufft\.so\.12\]'; then \
      echo 'ERROR: CUDA 13 soname dependency found in site-packages'; exit 1; \
    fi; \
    echo 'No CUDA 13 soname dependencies in site-packages'

WORKDIR /sgl-workspace
COPY scripts/preflight_check.py /usr/local/bin/tsukinokan-preflight
RUN chmod +x /usr/local/bin/tsukinokan-preflight
