# syntax=docker/dockerfile:1
# ============================================================================
# Tsukinokan-Sglang - v100 branch image (Tesla V100 / SM70 target)
#
# Multi-stage slim runtime (~8-9 GB uncompressed):
#   - Builder: CUDA 12.8 devel + pinned Rust 1.92 (fat LTO, opt-level 3,
#     codegen-units=1, `-C target-cpu=${RUST_TARGET_CPU}`, default x86-64-v3
#     for Xeon E5 v3/v4+; override to x86-64-v2 for E5 v1/v2 or native).
#   - Runtime: ubuntu:22.04 + g++/ninja + slim CUDA 12.8 JIT toolchain (~370 MB:
#     bin/ + nvvm/ + include/ + cudart + stubs + symlinks to nvidia/*/lib,
#     dropping 3.4 GB static .a archives and ~2.5 GB duplicate .so files)
#     + PyTorch cu126 (sm_70) + all 5 Rust extensions + zero CUDA 13 sonames.
#   - Keeps torch/triton/nvcc/cudnn/cublas intact so both Rust-only SGLang
#     serving AND PyTorch SFT/LoRA/QLoRA fine-tuning work in the same image.
#   - Unifies JIT/Triton/SGLang caches under /cache for fast container restarts.
# ============================================================================

ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=22.04
ARG UV_VERSION=latest
ARG PYTHON_VERSION=3.12
ARG RUST_VERSION=1.92
# E5 v3/v4 (Haswell/Broadwell): x86-64-v3 (AVX2+FMA+BMI2, no AVX-512 SIGILL).
# For E5 v1/v2 (Sandy/Ivy Bridge), pass --build-arg RUST_TARGET_CPU=x86-64-v2.
ARG RUST_TARGET_CPU=x86-64-v3
ARG RUST_LTO=fat
ARG CARGO_BUILD_JOBS=2

# PyTorch stack: cu126 local variant carrying sm_70 (Volta) kernels.
ARG TORCH_VERSION=2.14.1+cu126
ARG TORCHVISION_VERSION=0.29.1+cu126
ARG TORCHAUDIO_VERSION=2.11.0+cu126
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ============================================================================
# Stage 1: builder (full CUDA 12.8 devel + Rust toolchain)
# ============================================================================
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG PYTHON_VERSION
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG TORCH_INDEX_URL
ARG RUST_VERSION
ARG RUST_TARGET_CPU
ARG RUST_LTO
ARG CARGO_BUILD_JOBS

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="7.0" \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH="/opt/sglang/bin:/usr/local/cargo/bin:/usr/local/cuda/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

# --- Python 3.12 venv (uv-managed) ---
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
    && uv pip install "setuptools>=61" "setuptools-rust>=1.11" "setuptools-scm>=8" wheel \
    && /opt/sglang/bin/python -VV

# --- System build dependencies ---
RUN --mount=type=cache,target=/var/cache/apt,id=v100-apt \
    apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential cmake git curl wget ca-certificates pkg-config libbz2-dev \
    && rm -rf /var/lib/apt/lists/*

# --- Rust toolchain (pinned to rust/rust-toolchain.toml for edition 2024) ---
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --no-modify-path --profile minimal --default-toolchain "${RUST_VERSION}" \
    && rustc --version \
    && cargo --version

# --- PyTorch cu126 wheels; the cu126 build carries sm_70 (Volta) kernels ---
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
      "torch==${TORCH_VERSION}" \
      "torchvision==${TORCHVISION_VERSION}" \
      "torchaudio==${TORCHAUDIO_VERSION}" \
      --index-strategy unsafe-best-match \
      --index-url ${TORCH_INDEX_URL} \
      --extra-index-url https://pypi.org/simple

# --- Build all 5 Rust extensions in their own cacheable layer BEFORE copying
#     the full python/ tree, so Python-only edits reuse compiled .so files from
#     GHCR buildcache instead of recompiling with fat LTO.
WORKDIR /sgl-workspace/sglang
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

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/sgl-workspace/sglang/rust/target \
    --mount=type=cache,target=/sgl-workspace/sglang/rust/sglang-radix-tree/target \
    set -eux; \
    cp LICENSE python/LICENSE; \
    cp NOTICE python/NOTICE; \
    cp README.md python/README.md; \
    mkdir -p \
      python/sglang/srt/rust_extensions \
      python/sglang/srt/mem_cache/rust_tree_core \
      python/sglang/srt/mem_cache/storage/tsuki_l3 \
      python/sglang/srt/model_loader; \
    (cd python && \
      SETUPTOOLS_SCM_PRETEND_VERSION=0.0.7.post70 \
      CARGO_INCREMENTAL=0 \
      CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS}" \
      CARGO_PROFILE_RELEASE_OPT_LEVEL=3 \
      CARGO_PROFILE_RELEASE_LTO="${RUST_LTO}" \
      CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
      CARGO_PROFILE_RELEASE_STRIP=symbols \
      RUSTFLAGS="-C target-cpu=${RUST_TARGET_CPU}" \
      /opt/sglang/bin/python setup.py build_rust --inplace); \
    mkdir -p /sgl-workspace/rust-so; \
    find python/sglang -name '*.so' -exec cp --parents {} /sgl-workspace/rust-so/ \; ; \
    find /sgl-workspace/rust-so -name '*.so' | sort; \
    test "$(find /sgl-workspace/rust-so -name '*.so' | wc -l)" -ge 6

# --- Install sglang + strip CUDA-13 & SM90+ packages in one clean layer ---
COPY LICENSE NOTICE /usr/share/doc/tsukinokan-sglang/
COPY python/ /tmp/sglang_src/
RUN set -eux; \
    SGLANG_KERNEL_SPEC=$(grep -oE 'sglang-kernel==[^",]+' /tmp/sglang_src/pyproject.toml | head -n1); \
    /opt/sglang/bin/python -m pip freeze \
      | grep -E '^(torch|torchvision|torchaudio|triton)==' > /tmp/v100_constraints.txt; \
    cat /tmp/v100_constraints.txt; \
    sed -i \
      -e '/cuda-python>=13\.0/d' \
      -e '/flashinfer_python\[cu13\]/d' \
      -e '/humming-kernels\[cu13\]/d' \
      -e '/nvidia-cutlass-dsl/d' \
      -e '/nvidia-mathdx==/d' \
      -e '/tilelang==/d' \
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
      /tmp/sglang_src/pyproject.toml; \
    SGLANG_BUILD_RUST_EXTS=none \
      SETUPTOOLS_SCM_PRETEND_VERSION=0.0.7.post70 \
      /opt/sglang/bin/python -m pip install --no-build-isolation --no-cache-dir \
        -c /tmp/v100_constraints.txt \
        --extra-index-url https://pypi.org/simple \
        /tmp/sglang_src; \
    SGL_SITE=$(/opt/sglang/bin/python -c 'import sglang, os; print(os.path.dirname(sglang.__file__))'); \
    cp -a /sgl-workspace/rust-so/python/sglang/. "${SGL_SITE}/"; \
    if [ -n "${SGLANG_KERNEL_SPEC}" ]; then \
      /opt/sglang/bin/python -m pip install --no-cache-dir --no-deps "${SGLANG_KERNEL_SPEC}"; \
    fi; \
    /opt/sglang/bin/python -m pip install --no-cache-dir --no-deps "sentencepiece==0.2.1" "decord==0.6.0"; \
    /opt/sglang/bin/python -m pip uninstall -y \
      torchcodec \
      sgl-fa3 \
      sgl-flash-mla \
      sgl-deep-ep \
      sgl-deep-gemm \
      nvidia-cutlass-dsl \
      nvidia-cutlass-dsl-libs-base \
      nvidia-cutlass-dsl-libs-core \
      nvidia-cutlass-dsl-libs-cu12 \
      nvidia-mathdx \
      tilelang \
      nvidia-cuda-nvcc-cu12 \
      jedi || true; \
    SITE_ROOT=$(/opt/sglang/bin/python -c 'import site; print(site.getsitepackages()[0])'); \
    rm -f "${SITE_ROOT}"/torch_memory_saver_hook_mode_*_cu13.abi3.so; \
    rm -rf "${SITE_ROOT}/triton/backends/nvidia/lib/cupti-blackwell"; \
    rm -rf "${SITE_ROOT}/nvidia/cuda_nvcc" "${SITE_ROOT}/nvidia/mathdx" "${SITE_ROOT}/nvidia_cutlass_dsl" "${SITE_ROOT}/tilelang"; \
    find "${SITE_ROOT}/sgl_kernel" -type f \( -name '*.so' -o -name '*.so.*' \) -delete; \
    /opt/sglang/bin/python -c 'import site; p = site.getsitepackages()[0] + "/sgl_kernel/load_utils.py"; s = open(p, encoding="utf-8").read(); old = "    logger.debug(error_msg)\n    raise ImportError(error_msg)"; new = "    logger.debug(error_msg)\n    logger.info(\"[sgl_kernel] AOT kernels disabled: no common_ops for this GPU\")\n    return None"; assert s.count(old) == 1, s.count(old); open(p, "w", encoding="utf-8", newline="\n").write(s.replace(old, new)); print("sgl_kernel loader patched for SM70")'; \
    rm -rf /tmp/sglang_src /tmp/v100_constraints.txt /sgl-workspace/rust-so /sgl-workspace/sglang

# --- Assemble slim CUDA 12.8 JIT toolchain (~370 MB vs 6.6 GB devel):
#     Keep bin/ (nvcc/ptxas/fatbinary), nvvm/ (cicc/libdevice), include/,
#     cudart + stubs, and zero-byte symlinks to site-packages/nvidia/*/lib so
#     load_inline links against the exact cu126 wheels torch uses.
RUN set -eux; \
    SRC=/usr/local/cuda-12.8; \
    DST=/opt/cuda-jit; \
    mkdir -p "${DST}/targets/x86_64-linux/lib"; \
    cp -a "${SRC}/bin" "${DST}/bin"; \
    cp -a "${SRC}/nvvm" "${DST}/nvvm"; \
    cp -a "${SRC}/targets/x86_64-linux/include" "${DST}/targets/x86_64-linux/include"; \
    cp -a "${SRC}/targets/x86_64-linux/lib/stubs" "${DST}/targets/x86_64-linux/lib/stubs"; \
    cp -a "${SRC}/targets/x86_64-linux/lib"/libcudart.so* "${DST}/targets/x86_64-linux/lib/"; \
    cp -a "${SRC}/targets/x86_64-linux/lib/libcudadevrt.a" "${DST}/targets/x86_64-linux/lib/"; \
    cp -a "${SRC}/targets/x86_64-linux/lib/libcudart_static.a" "${DST}/targets/x86_64-linux/lib/"; \
    if [ -f "${SRC}/version.json" ]; then cp -a "${SRC}/version.json" "${DST}/"; fi; \
    ln -s targets/x86_64-linux/include "${DST}/include"; \
    ln -s targets/x86_64-linux/lib "${DST}/lib64"; \
    SITE_ROOT=$(/opt/sglang/bin/python -c 'import site; print(site.getsitepackages()[0])'); \
    for so in \
      cublas/lib/libcublas.so.12 \
      cublas/lib/libcublasLt.so.12 \
      cufft/lib/libcufft.so.11 \
      curand/lib/libcurand.so.10 \
      cusolver/lib/libcusolver.so.11 \
      cusparse/lib/libcusparse.so.12 \
      nvrtc/lib/libnvrtc.so.12 \
      cuda_nvrtc/lib/libnvrtc.so.12 \
      nvjitlink/lib/libnvJitLink.so.12; do \
      if [ -f "${SITE_ROOT}/nvidia/${so}" ]; then \
        base=$(basename "${so}"); \
        unver="${base%%.so.*}.so"; \
        ln -sf "${SITE_ROOT}/nvidia/${so}" "${DST}/targets/x86_64-linux/lib/${base}"; \
        ln -sf "${base}" "${DST}/targets/x86_64-linux/lib/${unver}"; \
      fi; \
    done; \
    du -sh "${DST}"

# ============================================================================
# Stage 2: slim runtime (no Rust toolchain, no cmake, no .a static archives)
# ============================================================================
FROM ubuntu:${UBUNTU_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="7.0" \
    CUDA_MODULE_LOADING=LAZY \
    PATH="/opt/sglang/bin:/usr/local/cuda/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64" \
    # Conservative OpenMP/BLAS defaults prevent 72-thread thrashing per TP
    # worker on dual Xeon E5 hosts while leaving cores free for Rust tokio/rayon.
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    # Unified persistent cache root: mount one volume at /cache so container
    # restarts and flag changes reuse compiled Triton/CUDA JIT artifacts.
    XDG_CACHE_HOME=/cache \
    SGLANG_CACHE_DIR=/cache/sglang \
    TRITON_CACHE_DIR=/cache/triton \
    TORCH_EXTENSIONS_DIR=/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor

LABEL org.opencontainers.image.source="https://github.com/tsukinokan-studio/Tsukinokan-Sglang" \
      org.opencontainers.image.description="Tsukinokan-Sglang v100 branch (slim ~8-9 GB): Tesla V100 (SM70) CUDA 12.8 JIT + PyTorch cu126 + Rust-only E5-tuned frontend/cache." \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.url="https://tsukinokan.com/"

# Minimal runtime + C++ compiler for SM70 load_inline JIT (no rustup/cmake).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       g++ make ninja-build binutils libc6-dev libgomp1 libbz2-1.0 \
       zlib1g libexpat1 libffi8 libsqlite3-0 libglib2.0-0 \
       ca-certificates git tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /cache /sgl-workspace

COPY --from=builder /opt/python /opt/python
COPY --from=builder /opt/sglang /opt/sglang
COPY --from=builder /opt/cuda-jit /usr/local/cuda-12.8
COPY --from=builder /usr/share/doc/tsukinokan-sglang /usr/share/doc/tsukinokan-sglang
COPY scripts/preflight_check.py /usr/local/bin/tsukinokan-preflight

RUN ln -s /usr/local/cuda-12.8 /usr/local/cuda \
    && chmod +x /usr/local/bin/tsukinokan-preflight

WORKDIR /sgl-workspace

# --- SM70 + Rust + slim-deps hard gate ---
RUN set -eu; \
    nvcc --version; \
    nvcc --version | grep -q "release 12.8"; \
    cd /tmp; \
    /opt/sglang/bin/python -c 'import torch; a=torch.cuda.get_arch_list(); print("torch arch list:", a); assert "sm_70" in a, a; mods=("sglang.srt.rust_extensions._bench","sglang.srt.rust_extensions._multimodal","sglang.srt.rust_extensions._server","sglang.srt.mem_cache.rust_tree_core.mem_cache","sglang.srt.mem_cache.storage.tsuki_l3._core","sglang.srt.model_loader._weight_loader","sglang.launch_server","sglang.srt.server_args","decord"); [print("OK:", m, getattr(__import__(m, fromlist=["*"]), "__file__", "")) for m in mods]; print("SM70 + Rust-only gate passed")'; \
    if find /opt/sglang/lib/python3.12/site-packages -type f \( -name '*.so' -o -name '*.so.*' \) \
         -exec readelf -d {} + 2>/dev/null \
       | grep -E '\.so\.13\]|\[libcufft\.so\.12\]'; then \
      echo 'ERROR: CUDA 13 soname dependency found in site-packages'; exit 1; \
    fi; \
    echo 'No CUDA 13 soname dependencies in site-packages'

# Build provenance declared last so changing commit SHA does not invalidate
# the cached Rust LTO, PyTorch, or pip layers in GHCR buildcache.
ARG TSUKINOKAN_BUILD_COMMIT=unknown
ENV SGLANG_BUILD_COMMIT=${TSUKINOKAN_BUILD_COMMIT} \
    SGLANG_BUILD_URL="" \
    SGLANG_IMAGE_TAG=""
