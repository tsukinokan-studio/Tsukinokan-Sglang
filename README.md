<div align="center">

<p>
  <img src="assets/tsukinokan-banner.svg" alt="Tsukinokan-Sglang" width="760" />
</p>

<h1>Tsukinokan-Sglang</h1>

<p><strong>Make &lt; SM89 &amp; Legacy NVIDIA GPUs Fast Again · High-Speed SGLang Distribution</strong></p>

<p>
  <a href="https://tsukinokan-sglang.tsukinokan.com/"><img src="https://img.shields.io/badge/Website-tsukinokan--sglang.tsukinokan.com-60a5fa?style=flat-square" alt="Website"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3b82f6?style=flat-square" alt="License"></a>
</p>

<p>
  <a href="https://tsukinokan-sglang.tsukinokan.com/">🌙 Website &amp; One-Click Installer</a> ·
  <a href="#quick-start">⚡ Quick Start</a> ·
  <a href="#core-sm86-optimizations">🛠️ SM86 Kernels</a> ·
  <a href="#topology-auto-tuning">🔀 Topology</a> ·
  <a href="https://tsukinokan-sglang.tsukinokan.com/">📖 Parameters &amp; Docs</a> ·
  <a href="https://tsukinokan-sglang.tsukinokan.com/#doc/qwen4-35b-a3b-w4a16-autoround-fp8ple">🚀 Qwen4 Deployment Guide</a>
</p>

<p>
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.ja.md">日本語</a>
</p>

</div>

---

> 🌙 **Interactive Installer, Full Parameters &amp; Model Releases**
>
> Visit our official site **[https://tsukinokan-sglang.tsukinokan.com/](https://tsukinokan-sglang.tsukinokan.com/)** for the interactive **Get Started in Seconds** command builder, complete CLI parameter &amp; Doc reference, and release notes for **`TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE`**.

---

## Overview

**Tsukinokan-Sglang** is an SGLang distribution built to make **`< SM89` NVIDIA GPUs (Ampere SM86 and older architectures)** run faster and error-free on models like **`TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE`**.

- Three verified SM86 Triton/QSA patches (fixing `< SM89` `fp8e4nv` errors via software IEEE 754 FP8 E4M3FN decoding + `3.96×–4.87×` faster fused QSA decode)
- Direct `docker run` / `python3 -m sglang.launch_server` launch (use the [website command builder](https://tsukinokan-sglang.tsukinokan.com/) for custom configs) with persistent `/root/.cache` JIT caching and HiCache L2/L3 (Host RAM + NVMe)
- Built-in runtime topology auto-tuning (`python/sglang/srt/utils/tsukinokan_topology.py`) and preflight checker (`scripts/preflight_check.py`) for PCIe-only and NVLink multi-GPU servers

- **Project Website:** <https://tsukinokan-sglang.tsukinokan.com/>
- **Tsukinokan Studio:** <https://tsukinokan.com/>
- **Container Image:** `ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest`

---

## Core SM86 Optimizations

### 1. FP8 PLE Bitwise Decode (`python/sglang/srt/models/qwen4_exp.py`)
[`python/sglang/srt/models/qwen4_exp.py`](python/sglang/srt/models/qwen4_exp.py) performs **bitwise IEEE 754 FP8 E4M3FN → fp32 → bf16** decoding inside `_gather_ple_embedding_from_pinned_kernel` for pre-Ada GPUs (`< SM89`) lacking native Triton `fp8e4nv`.

### 2. Fused SM86 QSA Paged Decode (`python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`)
[`python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`](python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py) routes `major < 9` GPUs cleanly via `_should_use_triton_packed_decode` and `_forward_triton_fused_sparse` directly to the fused Split-KV Triton kernel, avoiding per-layer `compact_kv` HBM scratch copies.

### 3. IEEE FP8 E4M3FN &amp; Split-KV QSA Kernels (`python/sglang/srt/layers/attention/qsa/sparse_attn.py`)
[`python/sglang/srt/layers/attention/qsa/sparse_attn.py`](python/sglang/srt/layers/attention/qsa/sparse_attn.py) implements exact integer-bitcast IEEE 754 FP8 E4M3FN → fp32 decoding (`_decode_fp8_e4m3fn`), unlocking `--kv-cache-dtype fp8_e4m3` on SM86 (`< SM89`), and reaches **`0.047–0.056 ms`/layer** (`3.96×–4.87×` kernel speedup vs the 5-op compact path).

### 4. Batch-Size Auto-MTP (`--speculative-adaptive-max-bs N`)
Pass `--speculative-algorithm NEXTN --speculative-adaptive-max-bs 5` to `sglang.launch_server` to automatically enable speculative MTP when `batch_size < N` (e.g. `~160 tok/s` at `c=1`) and drop drafting to `0` steps when `batch_size >= N` (preserving `~1005 tok/s` at `c=16` on `< SM89` GPUs). *Note: MTP weights remain resident in GPU memory.*

---

## Deployment Guide

See the official [Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE deployment guide](https://tsukinokan-sglang.tsukinokan.com/#doc/qwen4-35b-a3b-w4a16-autoround-fp8ple) and [Tsukinokan Custom Flags & Modified Defaults](https://tsukinokan-sglang.tsukinokan.com/#doc/tsukinokan-defaults) for complete setup instructions.

---

## Topology Auto-Tuning

`main` and `dev` include built-in startup topology auto-tuning (`python/sglang/srt/utils/tsukinokan_topology.py`, disable with `TSUKINOKAN_AUTO_TOPOLOGY=0`) plus `scripts/preflight_check.py`, which automatically parse `nvidia-smi topo -m`:

- **`pairwise_nvlink` / `island_nvlink`** (e.g. 4-GPU `0↔2` / `1↔3` or 8-GPU `2×4` islands): reorders `CUDA_VISIBLE_DEVICES` (and selects whole islands when `world < gpu_count`), sets `NCCL_P2P_LEVEL=NVL` while keeping NVLink P2P enabled, sets `NCCL_MIN_NCHANNELS=4` on cross-NUMA (`SYS`) hosts, and keeps intra-NVLink CustomAllReduce enabled.
- **`pcie_only`** (e.g. 4-GPU PCIe-only Ampere systems): enables `NCCL_IB_DISABLE=1` and `NCCL_SHM_DISABLE=0` on single-node multi-GPU hosts, adds `NCCL_MIN_NCHANNELS=4` on cross-NUMA `SYS` links, disables CustomAllReduce when `TP > 2`, and applies `NCCL_P2P_DISABLE=1` + `NCCL_CUMEM_ENABLE=0` only when `--attn-dp-size > 1`.

---

## Prefill CUDA Graph Policy (`v0.0.6+`)

Tsukinokan-Sglang now **auto-selects the Prefill CUDA Graph tier from per-GPU VRAM** while keeping Decode CUDA Graph enabled (see the [Prefill CUDA Graph Memory Policy doc](https://tsukinokan-sglang.tsukinokan.com/#doc/prefill-cuda-graph)). This avoids the `< SM89` driver-memory exhaustion seen with upstream's fixed `breakable` prefill capture.

- **`<= 16 GB`**: **disabled** (0 MB, avoids OOM).
- **`18–26 GB`** (e.g. RTX 3080 20G / 3090 / 4090): **breakable**, 4 light buckets `[32, 128, 256, 512]` (~128 MB/GPU).
- **`28–48 GB`** (e.g. V100 32G / A100 40G / L40S): **breakable**, 6 medium buckets `[32, 64, 128, 256, 512, 1024]` (~192 MB/GPU).
- **`> 48 GB`** (e.g. A100 80G / H100 / H200): **breakable**, full upstream bucket set.
- **Override**: set `SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1`, disable entirely with `--disable-prefill-cuda-graph` (**never** `--disable-cuda-graph`), or pin a fixed bucket list with `--cuda-graph-bs-prefill ...`.

---

## Quick Start

Use the interactive command generator at **[https://tsukinokan-sglang.tsukinokan.com/](https://tsukinokan-sglang.tsukinokan.com/)** or run directly:

```bash
# Pull the prebuilt SM86 image (use :dev for Qwen4)
docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev

# Launch with persistent /root/.cache & fp8_e4m3 KV
docker run -d --name tsukinokan-sglang --gpus all --ipc=host --network=host --ulimit memlock=-1 \
  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \
  -v ./cache/sglang:/root/.cache \
  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \
  python3 -m sglang.launch_server \
    --model-path /models \
    --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \
    --attention-backend triton --ple-offload-embedding \
    --trust-remote-code --mem-fraction-static 0.78 \
    --host 127.0.0.1 --port 19080

# Run preflight checker
python3 scripts/preflight_check.py --tp 4 --kv-cache-dtype fp8_e4m3
```

- Before allowing remote access, configure authentication and isolate the service on a private network. Use `--trust-remote-code` only with trusted models pinned to a specific revision.
- On SM86 with FA2 installed, set `SGLANG_OPT_USE_SM86_QSA_FUSED_DECODE=1` to experimentally prefer Triton fused QSA decode over FA2. The flag is off by default and leaves the existing Triton fallback unchanged when FA2 is unavailable. No speedup is guaranteed.

---

## Repository Branches

> **Notice (as of 2026/12/21):** Upstream `sgl-project/sglang` `main` now includes Qwen4 support, and the **`dev`** branch tracks `upstream/main` with `< SM89` patches (`ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev`).

- **`main`**: `< SM89` optimizations (FP8 PLE bitwise decode, fused QSA paged decode, IEEE FP8 E4M3FN, topology auto-tuning) + project website (`website/`, auto-deployed to <https://tsukinokan-sglang.tsukinokan.com/>) (builds `ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest`)
- **`dev`**: Day-0 upstream `main` tracking branch + `< SM89` Qwen4/runtime patches (the Dockerfile pins the base image by digest and installs SGLang from the current source tree to build `ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev`)
- **`v100`**: Tesla V100 (SM70) preview & adaptation branch (builds `ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100`; follows the `dev` fast-track model with `main` + SM70 FP16 / Triton Split-K W4A16 patches, without Day-0 new-model base; not yet fully tested on real V100 hardware)

> **Note on Upstream & Fork Network:** This repository is built directly on top of [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (Apache-2.0) and continues to track upstream SGLang. It is not in the GitHub Fork network simply because we forgot to create it via the Fork button when initializing the repo—not intentionally detached, and since packages and releases are already live, we kept it as-is.

## Attribution

This fork includes SM70 optimizations by [Tsukinokan Studio](https://tsukinokan-sglang.tsukinokan.com/) and builds on [SGLang](https://github.com/sgl-project/sglang). When redistributing, retain applicable attribution notices and mark modified files as required by [Apache 2.0, Section 4](LICENSE). See [NOTICE](NOTICE). A link to this project is appreciated but optional.
