import type { Lang } from "./i18n";

export type { Lang };

export type DeployMode = "uv" | "pip" | "docker" | "script" | "preflight";
export type CudaVersion = "cu129" | "cu130";
export type GpuProfile = "sm86_4x" | "ampere";
export type ContextProfile = "1m_fp8" | "1m_hicache" | "256k_bf16" | "128k_bf16";
export type ParallelProfile = "tp4_ep4" | "dp2_tp2_ep4" | "tp4_ep4_mtp";

export const RELEASE_VERSION = "v0.0.1";
export const RELEASE_WHL_URL = `https://github.com/tsukinokan-studio/Tsukinokan-Sglang/releases/download/${RELEASE_VERSION}/sglang-${RELEASE_VERSION.slice(1)}-py3-none-any.whl`;

export function buildInstallCommand(opts: {
  deploy: DeployMode;
  cuda: CudaVersion;
  gpu: GpuProfile;
  context: ContextProfile;
  parallel: ParallelProfile;
}): string {
  const { deploy, cuda, gpu, context, parallel } = opts;

  if (deploy === "uv" || deploy === "pip") {
    const installer = deploy === "uv" ? "uv pip install" : "pip install";
    const indexStrategy =
      deploy === "uv" ? " --index-strategy unsafe-best-match" : "";

    if (cuda === "cu130") {
      return `${installer} "${RELEASE_WHL_URL}" sglang-kernel --extra-index-url https://sgl-project.github.io/whl/cu130/ --extra-index-url https://download.pytorch.org/whl/cu130${indexStrategy}`;
    }

    return `${installer} "sglang[all]" --extra-index-url https://sgl-project.github.io/whl/cu129/ --extra-index-url https://download.pytorch.org/whl/cu129${indexStrategy} && ${installer} --no-deps --force-reinstall "${RELEASE_WHL_URL}"`;
  }

  if (deploy === "preflight") {
    const kvFlag =
      context === "1m_fp8" || context === "1m_hicache"
        ? "--kv-cache-dtype fp8_e4m3"
        : "--kv-cache-dtype bfloat16";
    const tp = gpu === "sm86_4x" ? 4 : 4;
    const ep = parallel === "dp2_tp2_ep4" ? 4 : 4;
    return [
      "git clone https://github.com/tsukinokan-studio/Tsukinokan-Sglang.git",
      "cd Tsukinokan-Sglang",
      `python3 scripts/preflight_check.py --tp ${tp} --ep ${ep} ${kvFlag}`,
    ].join("\n");
  }

  if (deploy === "script") {
    const envs: string[] = [];
    if (context === "1m_hicache") {
      envs.push("ENABLE_HICACHE=1", "HICACHE_SIZE=10");
    } else if (context === "256k_bf16") {
      envs.push("CONTEXT_LENGTH=262144", "KV_CACHE_DTYPE=bfloat16");
    } else if (context === "128k_bf16") {
      envs.push("CONTEXT_LENGTH=131072", "KV_CACHE_DTYPE=bfloat16");
    }
    if (parallel === "dp2_tp2_ep4") {
      envs.push("ATTN_DP_SIZE=2");
    } else if (parallel === "tp4_ep4_mtp") {
      envs.push("ENABLE_MTP=1");
    }
    const prefix = envs.length ? `${envs.join(" ")} ` : "";
    return [
      "git clone https://github.com/tsukinokan-studio/Tsukinokan-Sglang.git",
      "cd Tsukinokan-Sglang",
      `${prefix}scripts/run_qwen4_rtx30.sh`,
    ].join("\n");
  }

  // Docker (GHCR)
  const ctxLen =
    context === "256k_bf16"
      ? "262144"
      : context === "128k_bf16"
        ? "131072"
        : "1048576";
  const kvDtype =
    context === "1m_fp8" || context === "1m_hicache" ? "fp8_e4m3" : "bfloat16";

  const dockerLines = [
    "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest",
    "",
    "docker run -d --name tsukinokan-sglang-qwen4 \\",
    "  --gpus all --ipc=host --ulimit memlock=-1 --restart=always \\",
    "  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\",
    "  -e NCCL_IB_DISABLE=1 \\",
  ];

  if (parallel === "dp2_tp2_ep4") {
    dockerLines.push(
      "  -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 \\"
    );
  }

  dockerLines.push(
    "  -v /path/to/models:/models \\",
    "  -v /path/to/sglang_cache:/root/.cache \\"
  );

  if (context === "1m_hicache") {
    dockerLines.push("  -v /path/to/hicache:/hicache \\");
  }

  dockerLines.push(
    "  -p 19080:19080 \\",
    "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest \\",
    "  python3 -m sglang.launch_server \\",
    "    --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
    "    --served-model-name Qwen4-35B-A3B \\",
    "    --tp 4 --ep 4 --host 0.0.0.0 --port 19080 \\",
    `    --context-length ${ctxLen} --kv-cache-dtype ${kvDtype} \\`,
    "    --mem-fraction-static 0.78 --mamba-full-memory-ratio 0.25 \\"
  );

  if (parallel === "dp2_tp2_ep4") {
    dockerLines.push("    --attn-dp-size 2 \\");
  }
  if (context === "1m_hicache") {
    dockerLines.push(
      "    --enable-hierarchical-cache --hicache-size 10 \\",
      "    --hicache-write-policy write_through \\",
      "    --hicache-storage-backend file \\",
      "    --hicache-storage-backend-config '{\"path\":\"/hicache\"}' \\"
    );
  }
  if (parallel === "tp4_ep4_mtp") {
    dockerLines.push(
      "    --speculative-algorithm NEXTN --speculative-num-steps 3 \\",
      "    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \\"
    );
  }

  dockerLines.push(
    `    --cuda-graph-max-bs-prefill ${gpu === "sm86_4x" ? "2048" : "4096"} --tool-call-parser qwen4`
  );

  return dockerLines.join("\n");
}

export interface BenchmarkRow {
  runtime: string;
  kv: string;
  vram: string;
  c1: string;
  prefill: string;
  recall: string;
  c4: string;
  c8: string;
  c16: string;
  highlight?: boolean;
}

export const BENCHMARKS: BenchmarkRow[] = [
  {
    runtime: "SGLang TP=4 + EP=4 (fp8_e4m3 + HiCache 40GB RAM + NVMe)",
    kv: "1,299,136 GPU (1.24×) + 1,355,328 Host L2",
    vram: "17.4–17.8 GiB",
    c1: "125.1 tok/s (0.07s)",
    prefill: "5,381 tok/s (3.97s)",
    recall: "19,244 tok/s (1.11s)",
    c4: "366.7 tok/s",
    c8: "641.5 tok/s",
    c16: "987.4 tok/s",
    highlight: true,
  },
  {
    runtime: "SGLang TP=4 + EP=4 (fp8_e4m3 + HiCache + NEXTN MTP steps=3)",
    kv: "1,158,016 GPU (1.10×) + Host L2 + NVMe",
    vram: "18.1–18.5 GiB",
    c1: "162.1–204.0 tok/s",
    prefill: "4,931 tok/s (4.33s)",
    recall: "—",
    c4: "270.3 tok/s",
    c8: "570.3 tok/s",
    c16: "614.8 tok/s",
  },
  {
    runtime: "SGLang TP=4 + EP=4 (fp8_e5m2, no HiCache)",
    kv: "1,299,136 (1.24×)",
    vram: "17.3–17.7 GiB",
    c1: "125.6 tok/s (0.07s)",
    prefill: "5,477 tok/s (3.90s)",
    recall: "—",
    c4: "370.5 tok/s",
    c8: "638.1 tok/s",
    c16: "929.8 tok/s",
  },
  {
    runtime: "SGLang TP=4 + --attn-dp-size 2 + EP=4 (fp8_e5m2)",
    kv: "1,214,528 × 2 (~2.43M)",
    vram: "17.6–17.7 GiB",
    c1: "97.2 tok/s (0.08s)",
    prefill: "2,650 tok/s (8.06s)",
    recall: "—",
    c4: "321.2 tok/s",
    c8: "608.5 tok/s",
    c16: "883.5 tok/s",
  },
  {
    runtime: "vLLM baseline TP=4 + EP=4 (fp8_e4m3)",
    kv: "1,651,748 (1.58×)",
    vram: "18.0–18.1 GiB",
    c1: "135.9 tok/s (0.15s)",
    prefill: "5,202 tok/s (4.11s)",
    recall: "—",
    c4: "379.2 tok/s",
    c8: "659.2 tok/s",
    c16: "1,004.9 tok/s",
  },
  {
    runtime: "vLLM DP=2 + TP=2 + EP=4 (fp8_e4m3)",
    kv: "1,410,437 × 2 (~2.82M)",
    vram: "17.1–17.3 GiB",
    c1: "109.2 tok/s (0.19s)",
    prefill: "4,186 tok/s (5.10s)",
    recall: "—",
    c4: "334.0 tok/s",
    c8: "591.4 tok/s",
    c16: "1,012.6 tok/s",
  },
];

export interface DocSection {
  id: string;
  titleZh: string;
  titleEn: string;
  bodyZh: string[];
  bodyEn: string[];
  code?: string;
}

export const DOC_SECTIONS: DocSection[] = [
  {
    id: "quickstart",
    titleZh: "1. 快速安装与一键启动",
    titleEn: "1. Quick Start & One-Click Launcher",
    bodyZh: [
      "Tsukinokan-Sglang 为 < SM89（Ampere SM86 及老架构 NVIDIA GPU）提供开箱即用的高性能推理镜像与启动脚本，彻底解决缺少原生 fp8e4nv 指令导致的报错问题。",
      "推荐使用仓库内置的 scripts/run_qwen4_rtx30.sh，默认启用 fp8_e4m3 KV Cache，并持久化挂载 /root/.cache 避免每次重启重复编译 TileLang/Triton 内核。",
    ],
    bodyEn: [
      "Tsukinokan-Sglang provides a ready-to-run runtime image and launcher for < SM89 (Ampere SM86 and legacy NVIDIA GPUs), resolving native fp8e4nv errors while delivering faster kernels.",
      "Use scripts/run_qwen4_rtx30.sh to launch with fp8_e4m3 KV cache and persistent /root/.cache JIT caching.",
    ],
    code: [
      "git clone https://github.com/tsukinokan-studio/Tsukinokan-Sglang.git",
      "cd Tsukinokan-Sglang",
      "",
      "# 默认 fp8_e4m3 KV + 持久化 /root/.cache 启动",
      "MODEL_DIR=/path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  scripts/run_qwen4_rtx30.sh",
      "",
      "# 开启 HiCache（主机内存 + NVMe 持久化）",
      "ENABLE_HICACHE=1 HICACHE_SIZE=10 scripts/run_qwen4_rtx30.sh",
    ].join("\n"),
  },
  {
    id: "tp-ep-guard",
    titleZh: "2. 为什么必须开启 --tp 4 --ep 4",
    titleEn: "2. Why --tp 4 --ep 4 Is Required",
    bodyZh: [
      "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 单个 MoE 专家的 moe_intermediate_size = 512，而 AutoRound 量化分组 group_size = 128。",
      "若仅开 --tp 4 而不开专家并行（EP），每张卡上的专家维度会被切为 512 / 4 = 128，恰好撞上单个量化分组边界，导致 Marlin INT4 down_proj 反量化损坏并输出乱码。开启 --tp 4 --ep 4 后，256 颗专家整颗分配给 4 张卡（每卡 64 颗完整专家），100% 连贯且吞吐最高。",
    ],
    bodyEn: [
      "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE has moe_intermediate_size = 512 with AutoRound group_size = 128.",
      "Pure TP=4 shards each expert to 512 / 4 = 128 == group_size, corrupting Marlin INT4 dequantization and producing gibberish. Enabling --tp 4 --ep 4 keeps whole experts intact per rank (64 experts/GPU).",
    ],
    code: "python3 scripts/preflight_check.py --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3",
  },
  {
    id: "sm86-kernels",
    titleZh: "3. SM86 核心内核优化",
    titleEn: "3. Core SM86 Kernel Optimizations",
    bodyZh: [
      "FP8 PLE 整数位解码（python/sglang/srt/models/qwen4_exp.py）：为缺少原生 fp8e4nv 指令的 < SM89 GPU 实现 IEEE 754 FP8 E4M3FN → fp32 → bf16 位级解码。",
      "融合 Split-KV QSA Paged Decode（python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py 与 sparse_attn.py）：绕过逐层 compact_kv HBM 拷贝与临时张量分配，SM86 单层微基准从 0.22–0.24ms 降至 0.047–0.056ms（3.96×–4.87× 加速），同时解锁 --kv-cache-dtype fp8_e4m3。",
    ],
    bodyEn: [
      "FP8 PLE Bitwise Decode (python/sglang/srt/models/qwen4_exp.py): Software IEEE 754 FP8 E4M3FN → fp32 → bf16 decode for < SM89 GPUs.",
      "Fused Split-KV QSA Paged Decode (qwen_sparse_attn_backend.py & sparse_attn.py): Eliminates per-layer compact_kv HBM scratch copies, achieving 0.047–0.056 ms/layer (3.96×–4.87× kernel speedup) and unlocking --kv-cache-dtype fp8_e4m3.",
    ],
  },
  {
    id: "hicache-jit",
    titleZh: "4. 持久化 JIT 与 HiCache L2/L3",
    titleEn: "4. Persistent JIT & HiCache L2/L3",
    bodyZh: [
      "首次无缓存执行 21.4K Prefill 会触发 TileLang QSA 内核 JIT 编译（约 9.3–11.1 秒）。持久化挂载 /root/.cache 后，热态 21.4K 冷 Prefill 稳定达到 5,381–5,477 tok/s（约 3.9 秒）。",
      "启用 HiCache（--hicache-size 10 表示每卡分配 10GB 主机内存，4 卡合计 40GB L2 + NVMe L3 文件后端）后，容器重启仍可从 NVMe 召回完整 Full KV + QSA Indexer + Mamba 检查点，21.3K 召回仅需 1.110s（等效 19,244 tok/s）。",
    ],
    bodyEn: [
      "First-ever 21.4K prefill triggers TileLang QSA JIT compilation (~9.3–11.1s). Mounting /root/.cache persistently brings warm uncached 21.4K prefill to 5,381–5,477 tok/s (~3.9s).",
      "With HiCache (40GB Host RAM L2 + NVMe L3 file backend), cold-container recall of 21.3K cached tokens across KV + QSA + Mamba completes in 1.110s (19,244 tok/s effective).",
    ],
  },
  {
    id: "mtp-guide",
    titleZh: "5. MTP (NEXTN) 投机采样取舍指南",
    titleEn: "5. MTP (NEXTN) Trade-offs",
    bodyZh: [
      "单路（C1）开启 NEXTN MTP (steps=3) 可显著提升单路生成速度（平均接受 2.26–2.37 tokens）。",
      "但在多并发场景下，MoE 路由激活密度与无效草稿校验会导致总吞吐下降，且额外占用显存。建议：纯单路低并发可设 ENABLE_MTP=1；多并发网关默认保持关闭。",
    ],
    bodyEn: [
      "Enabling NEXTN MTP (steps=3) significantly boosts single-stream (C1) decode (2.26–2.37 avg accept).",
      "However, at higher concurrency, higher MoE expert activation and rejected draft verify work reduce total throughput and consume extra VRAM. Keep MTP off for multi-concurrency serving.",
    ],
  },
  {
    id: "troubleshooting",
    titleZh: "6. 自检与常见排障",
    titleEn: "6. Preflight & Troubleshooting",
    bodyZh: [
      "消费级 PCIe 多卡运行 --attn-dp-size 2 创建 2 卡 NCCL 子通信域时可能触发 205 CUDA_ERROR_MAP_FAILED。请设置 NCCL_P2P_DISABLE=1 与 NCCL_CUMEM_ENABLE=0（scripts/run_qwen4_rtx30.sh 会在 ATTN_DP_SIZE > 1 时自动注入）。",
      "运行 scripts/preflight_check.py 可在启动前自动校验 SM 架构、TP/EP 对齐与 KV 精度支持。",
    ],
    bodyEn: [
      "When running --attn-dp-size 2 on consumer PCIe GPUs, set NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0 to prevent CUDA error 205 (CUDA_ERROR_MAP_FAILED). scripts/run_qwen4_rtx30.sh handles this automatically when ATTN_DP_SIZE > 1.",
      "Run scripts/preflight_check.py before launch to validate SM capability, TP/EP alignment, and KV cache dtype support.",
    ],
    code: [
      "# 模拟 SM86 自检",
      "python3 scripts/preflight_check.py --simulate-sm 86 --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3",
      "",
      "# 查询已启动的 OpenAI 兼容接口",
      "curl http://127.0.0.1:19080/v1/models",
    ].join("\n"),
  },
];

export interface BlogPost {
  slug: string;
  date: string;
  tag: string;
  titleZh: string;
  titleEn: string;
  summaryZh: string;
  summaryEn: string;
  highlightsZh: string[];
  highlightsEn: string[];
  link?: {
    labelZh: string;
    labelEn: string;
    href: string;
  };
  code?: string;
}

export const BLOG_POSTS: BlogPost[] = [
  {
    slug: "qwen4-35b-a3b-w4a16-autoround-fp8ple",
    date: "2026-12-07",
    tag: "Model release",
    titleZh: "推荐量化模型：Qwen4-35B-A3B W4A16 AutoRound + FP8 PLE",
    titleEn: "Recommended Quant: Qwen4-35B-A3B W4A16 AutoRound + FP8 PLE",
    summaryZh:
      "我们发布的 TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 采用 4-bit AutoRound（group_size=128）完整保留 256 个 MoE 专家与 moe_intermediate_size=512，并将约 20GB FP8 PLE 权重卸载至锁页主机内存，配合 Tsukinokan-Sglang 在 < SM89 老卡上也能高速稳定运行。",
    summaryEn:
      "TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE uses 4-bit AutoRound (group_size=128) while preserving all 256 MoE experts and moe_intermediate_size=512, offloading ~20GB FP8 PLE weights to pinned host RAM for fast, stable inference on < SM89 GPUs.",
    highlightsZh: [
      "4-bit AutoRound：group_size=128，保留完整 256 个 MoE 专家与 moe_intermediate_size=512。",
      "FP8 PLE offload：约 20GB PLE 权重常驻锁页主机内存，大幅减轻多卡显存压力。",
      "配合 --tp 4 --ep 4 保持量化分组对齐，推理 100% 连贯且吞吐更高。",
      "完美适配 Tsukinokan-Sglang 的 < SM89 软件 FP8 位解码与融合 QSA 快路径。",
    ],
    highlightsEn: [
      "4-bit AutoRound with group_size=128, preserving all 256 MoE experts and moe_intermediate_size=512.",
      "FP8 PLE offload keeps ~20GB PLE weights in pinned host RAM, reducing multi-GPU VRAM pressure.",
      "Runs cleanly with --tp 4 --ep 4 to preserve quantization-group alignment.",
      "Natively accelerated by Tsukinokan-Sglang's < SM89 FP8 bitwise decode and fused QSA kernels.",
    ],
    link: {
      labelZh: "前往 Hugging Face 下载模型",
      labelEn: "Download on Hugging Face",
      href: "https://huggingface.co/TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
    },
    code: [
      "# Hugging Face: https://huggingface.co/TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
      "MODEL_DIR=/path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "ENABLE_HICACHE=1 HICACHE_SIZE=10 \\",
      "  scripts/run_qwen4_rtx30.sh",
    ].join("\n"),
  },
  {
    slug: "tsukinokan-sglang-sm86",
    date: "2026-12-07",
    tag: "SM86 runtime",
    titleZh: "Tsukinokan-Sglang < SM89：FP8 位级解码与融合 QSA 快路径",
    titleEn: "Tsukinokan-Sglang < SM89: FP8 Bitwise Decode & Fused QSA",
    summaryZh:
      "针对缺少硬件 fp8e4nv 的 < SM89 老架构显卡，qwen4_exp.py 的 FP8 PLE 位级解码彻底消除编译报错；Fused Split-KV QSA Paged Decode 将单层延迟从 0.22–0.24ms 降至 0.047–0.056ms（3.96×–4.87× 提速）；纯 PCIe 与两两 NVLink 拓扑自适应已合并至 `main`。",
    summaryEn:
      "Built for < SM89 GPUs lacking hardware fp8e4nv, qwen4_exp.py eliminates FP8 compilation errors while Fused Split-KV QSA Paged Decode cuts per-layer latency from 0.22–0.24ms to 0.047–0.056ms (3.96×–4.87× faster). Topology auto-tuning for PCIe-only and pairwise-NVLink rigs is now merged into `main`.",
    highlightsZh: [
      "FP8 PLE bitwise decode（python/sglang/srt/models/qwen4_exp.py）：在 < SM89 GPU 上完成 IEEE 754 E4M3FN → fp32 → bf16 位级解码。",
      "Fused Split-KV QSA Paged Decode：移除逐层 compact_kv 显存拷贝，单层降至 0.047–0.056ms（3.96×–4.87×）。",
      "解锁 --kv-cache-dtype fp8_e4m3，并保持位级一致的 decode 语义。",
      "拓扑自适应 launcher 已合并至 `main`：非 NVLink 与 pairwise-NVLink 拓扑自动匹配 --tp 2 --attn-dp-size 2 与 NCCL_P2P_LEVEL=NVL。",
    ],
    highlightsEn: [
      "FP8 PLE bitwise decode in qwen4_exp.py performs IEEE 754 E4M3FN → fp32 → bf16 decoding on < SM89 GPUs.",
      "Fused Split-KV QSA Paged Decode removes per-layer compact_kv scratch copies, cutting latency to 0.047–0.056ms (3.96×–4.87×).",
      "Unlocks --kv-cache-dtype fp8_e4m3 with bitwise-consistent decode semantics.",
      "Topology-aware launcher is merged into `main` and automatically tunes --tp 2 --attn-dp-size 2 and NCCL_P2P_LEVEL=NVL for pairwise-NVLink rigs.",
    ],
    code: [
      "# Pairwise-NVLink example",
      "NCCL_P2P_LEVEL=NVL \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 2 --attn-dp-size 2 --ep 4",
    ].join("\n"),
  },
];
