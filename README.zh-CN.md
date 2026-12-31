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
- 支持直接使用 `docker run` / `python3 -m sglang.launch_server` 启动（可在[官网命令生成器](https://tsukinokan-sglang.tsukinokan.com/)一键生成参数），搭配持久化 `/root/.cache` JIT 缓存与 HiCache（内存 + NVMe）混合缓存
- 内置启动期 GPU 拓扑自适应（`python/sglang/srt/utils/tsukinokan_topology.py`）与环境自检工具（`scripts/preflight_check.py`），自动适配纯 PCIe 多卡与 NVLink 多卡设备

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
在 `sglang.launch_server` 中传入 `--speculative-algorithm NEXTN --speculative-adaptive-max-bs 5` 后，并发 `< N` 自动开启 MTP（如 `c=1` 提速至 `~160 tok/s`），并发 `>= N` 自动退化为 `0` 步关闭 MTP（保住 `c=16` 的 `~1005 tok/s` 高吞吐，避免算力饱和掉速）。*注：MTP 权重仍常驻显存。*

---

## 部署指南

完整部署说明请参阅官方 [Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 部署指南](https://tsukinokan-sglang.tsukinokan.com/#doc/qwen4-35b-a3b-w4a16-autoround-fp8ple) 与 [Tsukinokan 额外参数与修改的默认行为总览](https://tsukinokan-sglang.tsukinokan.com/#doc/tsukinokan-defaults)。

---

## 多卡拓扑自适应

项目已内置启动期 GPU 拓扑自适应（`python/sglang/srt/utils/tsukinokan_topology.py`，可通过 `TSUKINOKAN_AUTO_TOPOLOGY=0` 关闭）与 `scripts/preflight_check.py`，自动解析 `nvidia-smi topo -m`：

- **两两 / 岛状 NVLink（如 4 卡 `0↔2`、`1↔3` 或 8 卡 `2×4` 岛）**：自动重排 `CUDA_VISIBLE_DEVICES`（且在 `world < gpu_count` 时整岛优先选卡），设置 `NCCL_P2P_LEVEL=NVL` 并保持 NVLink P2P 开启，跨 NUMA（`SYS`）主机补 `NCCL_MIN_NCHANNELS=4`，并放行 `CustomAllReduce`。
- **纯 PCIe 多卡（如 4× SM86 PCIe）**：单机多卡开启 `NCCL_IB_DISABLE=1` 与 `NCCL_SHM_DISABLE=0`，跨 NUMA 补 `NCCL_MIN_NCHANNELS=4`，在 `TP > 2` 时禁用 `CustomAllReduce`，并仅在开启 `--attn-dp-size > 1` 时自动注入 `NCCL_P2P_DISABLE=1` 与 `NCCL_CUMEM_ENABLE=0`。

---

## Prefill CUDA Graph 策略（`v0.0.6+`）

Tsukinokan-Sglang 现在会**依据每卡显存（VRAM）自动为 Prefill CUDA Graph 选择分层档位**，并完整保留 Decode CUDA Graph 加速（详见 [Prefill CUDA Graph 显存策略文档](https://tsukinokan-sglang.tsukinokan.com/#doc/prefill-cuda-graph)），避免了 `< SM89` 显卡上上游固定 `breakable` 分段捕获导致的驱动显存耗尽。

- **`<= 16 GB`**：**关闭**（0 MB，避免 OOM）。
- **`18–26 GB`**（如 RTX 3080 20G / 3090 / 4090）：**breakable**，4 档轻量图 `[32, 128, 256, 512]`（约 128 MB/卡）。
- **`28–48 GB`**（如 V100 32G / A100 40G / L40S）：**breakable**，6 档中档图 `[32, 64, 128, 256, 512, 1024]`（约 192 MB/卡）。
- **`> 48 GB`**（如 A100 80G / H100 / H200）：**breakable**，捕获完整上游档位。
- **覆盖方式**：设置 `SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1`，或用 `--disable-prefill-cuda-graph` 完全关闭（**切勿使用 `--disable-cuda-graph`**），或用 `--cuda-graph-bs-prefill ...` 手动指定固定档位。

---

## 快速启动

推荐直接使用 **[https://tsukinokan-sglang.tsukinokan.com/](https://tsukinokan-sglang.tsukinokan.com/)** 网页端一键生成启动命令，或按以下方式运行：

```bash
# 拉取预构建 SM86 镜像（运行 Qwen4 请使用 :dev）
docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev

# 默认持久化 /root/.cache 与 fp8_e4m3 KV 启动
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

# 运行启动前自检
python3 scripts/preflight_check.py --tp 4 --kv-cache-dtype fp8_e4m3
```

- 开放远程访问前，请先配置身份认证并隔离服务网络。仅对可信且已固定版本的模型使用 `--trust-remote-code`。
- SM86 上已安装 FA2 时，可设置 `SGLANG_OPT_USE_SM86_QSA_FUSED_DECODE=1` 实验性地优先选择 Triton 融合 QSA 解码。该开关默认关闭，不改变缺少 FA2 时回退到 Triton 的行为。不保证提速。

---

## 分支说明

> **提示（截至 2026/12/07 东京时间）：** 上游 `sgl-project/sglang` `main`（`v1.0.0`）暂不支持 Qwen4。在本项目运行 Qwen4（如 `Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE`）的用户，请拉取 **`dev`** 分支（`git clone -b dev ...`）或使用镜像 **`ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev`**。

- **`main`**：`< SM89` 优化（FP8 PLE 位级解码、融合 QSA paged decode、IEEE FP8 E4M3FN、拓扑自适应）+ 项目官网（`website/`，自动部署至 <https://tsukinokan-sglang.tsukinokan.com/>）（自动构建 `ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest`）
- **`dev`**：Qwen4 与 Day-0 新模型预览分支（Dockerfile 通过 digest 固定基础镜像，并从当前源码安装 SGLang，自动构建 `ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev`）
- **`v100`**：Tesla V100（SM70）抢先适配分支（自动构建 `ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100`；按 `dev` 同款快速迭代方式跟进 `main` + SM70 FP16 / Triton Split-K W4A16 补丁，仅不含 Day-0 新模型基座；尚未在真实 V100 硬件上充分测试）

> **关于上游与 Fork 网络的说明：** 本仓库基于 [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（Apache-2.0）构建并持续跟进上游主线。未出现在 GitHub 官方 Fork 网络中只是建库时忘记通过 Fork 按钮创建，并非故意脱离；由于镜像包和发布流水线已上线，便直接沿用当前仓库了。

## 署名与再分发

本项目基于 [SGLang](https://github.com/sgl-project/sglang)，包含 [Tsukinokan Studio](https://tsukinokan-sglang.tsukinokan.com/) 开发的 SM70 优化。再分发时，请按 [Apache 2.0 第四条](LICENSE) 保留适用的署名信息并标明修改过的文件，详见 [NOTICE](NOTICE)。欢迎附上项目链接，链接为自愿提供。
