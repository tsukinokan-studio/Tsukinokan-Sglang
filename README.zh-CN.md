<div align="center">

<p>
  <img src="assets/tsukinokan-banner.svg" alt="Tsukinokan-Sglang" width="760" />
</p>

<h1>Tsukinokan-Sglang</h1>

<p><strong>让 &lt; SM89 老架构 N 卡再次起飞 · 更快更稳的 SGLang 推理发行版</strong></p>

<p>
  <a href="https://tsukinokan-sglang.tsukinokan.com/"><img src="https://img.shields.io/badge/官网-tsukinokan--sglang.tsukinokan.com-60a5fa?style=flat-square" alt="Website"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3b82f6?style=flat-square" alt="License"></a>
</p>

<p>
  <a href="https://tsukinokan-sglang.tsukinokan.com/">🌙 项目官网 &amp; 一键启动生成器</a> ·
  <a href="#快速启动">⚡ 快速启动</a> ·
  <a href="#核心-sm86-底层优化">🛠️ SM86 优化</a> ·
  <a href="#多卡拓扑自适应">🔀 拓扑调优</a> ·
  <a href="https://tsukinokan-sglang.tsukinokan.com/">📖 参数与文档</a> ·
  <a href="https://tsukinokan-sglang.tsukinokan.com/#doc/qwen4-35b-a3b-w4a16-autoround-fp8ple">🚀 Qwen4 部署指南</a>
</p>

<p>
  <a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.ja.md">日本語</a>
</p>

</div>

---

> 🌙 **一键启动命令生成器、完整参数文档与最新量化模型发布**
>
> 请访问项目官网 **[https://tsukinokan-sglang.tsukinokan.com/](https://tsukinokan-sglang.tsukinokan.com/)**，支持按硬件/上下文/并行模式一键生成启动脚本，并查看完整 CLI 参数说明与 **`TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE`** 模型发布动态。

---

## 项目简介

**Tsukinokan-Sglang** 专为 **`< SM89` 老架构 NVIDIA GPU（Ampere SM86 及更早架构）** 打造，彻底解决原版 SGLang 在缺少 `fp8e4nv` 硬件指令的老卡上的报错问题，并大幅提升 **`TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE`** 的推理速度：

- 内置 3 项实机验证的 `< SM89` 补丁（软件 IEEE 754 FP8 E4M3FN 解码防报错 + 融合 QSA 算子 **`3.96×–4.87×`** 提速）
- 开箱即用的生产启动脚本（`scripts/launch.sh`），支持持久化 `/root/.cache` JIT 缓存与 HiCache（内存 + NVMe）混合缓存
- 拓扑自适应与环境自检工具（`scripts/preflight_check.py`），自动适配纯 PCIe 多卡与两两 NVLink 多卡设备

- **项目官网：** <https://tsukinokan-sglang.tsukinokan.com/>
- **月之馆主站：** <https://tsukinokan.com/>
- **Docker 镜像：** `ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest`

---

## 核心 SM86 底层优化

### 1. FP8 PLE 整数位解码（`python/sglang/srt/models/qwen4_exp.py`）
在缺少原生 Triton `fp8e4nv` 的 `< SM89` GPU 上，于 `_gather_ple_embedding_from_pinned_kernel` 内实现 **IEEE 754 FP8 E4M3FN → fp32 → bf16** 位级解码，直接解锁 FP8 PLE 锁页内存卸载。

### 2. 融合 Split-KV QSA Paged Decode（`python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`）
对 `major < 9` GPU 通过 `_should_use_triton_packed_decode` 与 `_forward_triton_fused_sparse` 直接路由至融合 Split-KV Triton 内核，省去逐层 `compact_kv` 显存拷贝与临时张量分配。

### 3. IEEE FP8 E4M3FN 解码与 Split-KV 算子（`python/sglang/srt/layers/attention/qsa/sparse_attn.py`）
通过整数 bitcast 实现精确的 IEEE 754 FP8 E4M3FN → fp32 解码（`_decode_fp8_e4m3fn`），在 SM86 上解锁 `--kv-cache-dtype fp8_e4m3`；单层微基准降至 **`0.047–0.056 ms`/层**（相比 5-op 路径提速 **`3.96×–4.87×`**）。

### 4. 按并发阈值自动开关 MTP（`--speculative-adaptive-max-bs N`）
传入 `--speculative-algorithm NEXTN --speculative-adaptive-max-bs 5`（或 `ENABLE_MTP=1 MTP_MAX_BS=5 scripts/launch.sh`）后，并发 `< N` 自动开启 MTP（如 `c=1` 提速至 `~160 tok/s`），并发 `>= N` 自动退化为 `0` 步关闭 MTP（保住 `c=16` 的 `~1005 tok/s` 高吞吐，避免算力饱和掉速）。*注：MTP 权重仍常驻显存。*

---

## 部署指南

完整部署说明请参阅官方 [Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 部署指南](https://tsukinokan-sglang.tsukinokan.com/#doc/qwen4-35b-a3b-w4a16-autoround-fp8ple) 与 [Tsukinokan 额外参数与修改的默认行为总览](https://tsukinokan-sglang.tsukinokan.com/#doc/tsukinokan-defaults)。

---

## 多卡拓扑自适应

`main` 分支已直接合并拓扑自适应：`scripts/preflight_check.py` 与 `scripts/launch.sh`（默认 `AUTO_TOPOLOGY=1`）会自动解析 `nvidia-smi topo -m`：

- **两两 NVLink（如 4 卡 `0↔1`、`2↔3` 桥接）**：自动推荐 `TP=2 + ATTN_DP_SIZE=2 + EP=4`，自动重排 `CUDA_VISIBLE_DEVICES` 让 NVLink 配对相邻，设置 `NCCL_P2P_LEVEL=NVL` 保留 NVLink 内核 P2P，并放行 `CustomAllReduce`。
- **纯 PCIe 多卡（如 4× SM86 PCIe）**：检测跨 NUMA（`SYS`）连接，开启 `NCCL_SHM_DISABLE=0`，在 `TP > 2` 时禁用 `CustomAllReduce`，并仅在开启 `ATTN_DP_SIZE > 1` 时自动注入 `NCCL_P2P_DISABLE=1` 与 `NCCL_CUMEM_ENABLE=0`。

---

## Prefill CUDA Graph 策略（`v0.0.6+`）

Tsukinokan-Sglang 默认**关闭 Prefill CUDA Graph 捕获，并完整保留 Decode CUDA Graph 加速**（详见 [Prefill CUDA Graph 显存策略文档](https://tsukinokan-sglang.tsukinokan.com/#doc/prefill-cuda-graph)）。上游默认的 `breakable` 分段 Prefill 图会捕获约 50 档（`bs=4..4096`），在 `< SM89` 显卡上易在 `cuGraphInstantiateWithFlags` 阶段耗尽驱动显存。

- **默认行为**：Decode CUDA Graph **开启**，Prefill CUDA Graph **关闭**。
- **手动开启并限档**：`--cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 512`（或 `--cuda-graph-bs-prefill 16 64 256 1024`，或设置 `SGLANG_ENABLE_PREFILL_CUDA_GRAPH=1`）。
- **旧镜像/上游镜像**：请使用 `--disable-prefill-cuda-graph`，**切勿使用 `--disable-cuda-graph`**。

---

## 快速启动

推荐直接使用 **[https://tsukinokan-sglang.tsukinokan.com/](https://tsukinokan-sglang.tsukinokan.com/)** 网页端一键生成启动命令，或按以下方式运行：

```bash
git clone https://github.com/tsukinokan-studio/Tsukinokan-Sglang.git
cd Tsukinokan-Sglang

# 拉取预构建 SM86 镜像
docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest

# 默认持久化 /root/.cache 与 fp8_e4m3 KV 启动
MODEL_DIR=/path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \
  scripts/launch.sh

# 开启 40GB 主机内存 + NVMe HiCache
ENABLE_HICACHE=1 HICACHE_SIZE=10 scripts/launch.sh

# 运行启动前自检
python3 scripts/preflight_check.py --tp 4 --kv-cache-dtype fp8_e4m3
```

---

## 分支说明

> **提示（截至 2026/12/07 东京时间）：** 上游 `sgl-project/sglang` `main`（`v1.0.0`）暂不支持 Qwen4。在本项目运行 Qwen4（如 `Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE`）的用户，请拉取 **`dev`** 分支（`git clone -b dev ...`）或使用镜像 **`ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev`**。

- **`main`**：`< SM89` 优化（FP8 PLE 位级解码、融合 QSA paged decode、IEEE FP8 E4M3FN、拓扑自适应）+ 项目官网（`website/`，自动部署至 <https://tsukinokan-sglang.tsukinokan.com/>）（自动构建 `ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest`）
- **`dev`**：Qwen4 与 Day-0 新模型预览分支（基于上游 `qwen4` 基础镜像 + SM86 补丁，自动构建 `ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev`）
- **`v100`**：Tesla V100（SM70） (CUDA 12.8 / cu128)抢先适配分支（自动构建 `ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100`；按 `dev` 同款快速迭代方式跟进 `main` + SM70 FP16 / Triton Split-K W4A16 补丁，仅不含 Day-0 新模型基座；尚未在真实 V100 硬件上充分测试）

> **关于上游与 Fork 网络的说明：** 本仓库基于 [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（Apache-2.0）构建并持续跟进上游主线。未出现在 GitHub 官方 Fork 网络中只是建库时忘记通过 Fork 按钮创建，并非故意脱离；由于镜像包和发布流水线已上线，便直接沿用当前仓库了。
