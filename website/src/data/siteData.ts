import type { Lang } from "./i18n";

export type { Lang };

export type DeployMode = "uv" | "pip" | "docker" | "preflight";
export type CudaVersion = "cu129" | "cu130";
export type BuildBranch = "main" | "dev" | "v100";
export type PlatformType = "cuda";
export type PrefillCudaGraphPreset = "auto" | "off" | "light" | "medium";

export interface BranchReleaseInfo {
  tag: string;
  whlUrl: string;
}

export const RELEASE_VERSION = "v0.0.7";
export const RELEASE_WHL_URL = `https://github.com/tsukinokan-studio/Tsukinokan-Sglang/releases/download/${RELEASE_VERSION}/sglang-${RELEASE_VERSION.slice(1)}-py3-none-any.whl`;

export const DEFAULT_BRANCH_RELEASES: Record<BuildBranch, BranchReleaseInfo> = {
  main: {
    tag: "v0.0.7",
    whlUrl:
      "https://github.com/tsukinokan-studio/Tsukinokan-Sglang/releases/download/v0.0.7/sglang-0.0.7-py3-none-any.whl",
  },
  dev: {
    tag: "v0.0.7-dev",
    whlUrl:
      "https://github.com/tsukinokan-studio/Tsukinokan-Sglang/releases/download/v0.0.7-dev/sglang-0.0.7.dev0-py3-none-any.whl",
  },
  v100: {
    tag: "v0.0.7-v100",
    whlUrl:
      "https://github.com/tsukinokan-studio/Tsukinokan-Sglang/releases/download/v0.0.7-v100/sglang-0.0.7.post70-py3-none-any.whl",
  },
};

export const DEPLOY_GUIDE_SLUG = "qwen4-35b-a3b-w4a16-autoround-fp8ple";
export const TSUKINOKAN_DEFAULTS_SLUG = "tsukinokan-defaults";

export interface GuideCode {
  titleZh: string;
  titleEn: string;
  codeZh: string;
  codeEn: string;
}

export interface GuideSection {
  id: string;
  titleZh: string;
  titleEn: string;
  bodyZh: string[];
  bodyEn: string[];
  link?: { labelZh: string; labelEn: string; href: string };
  codes?: GuideCode[];
}

export interface DeployGuide {
  slug: string;
  titleZh: string;
  titleEn: string;
  subtitleZh: string;
  subtitleEn: string;
  hfUrl: string;
  sections: GuideSection[];
}

export const DEPLOY_GUIDE: DeployGuide = {
  slug: DEPLOY_GUIDE_SLUG,
  titleZh: "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 部署指南",
  titleEn: "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE Deployment Guide",
  subtitleZh:
    "在 < SM89（Ampere SM86 及更早 NVIDIA GPU）上使用 Tsukinokan-Sglang（dev 分支 / :dev 镜像）运行 Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE：模型概览、为什么必须开启 --tp 4 --ep 4、FP8 PLE 主机内存卸载，以及推荐启动命令。",
  subtitleEn:
    "Run Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE on < SM89 (Ampere SM86 and older NVIDIA GPUs) with Tsukinokan-Sglang (dev branch / :dev image): model overview, why --tp 4 --ep 4 is mandatory, FP8 PLE host offload, and recommended launch commands.",
  hfUrl: "https://huggingface.co/TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
  sections: [
    {
      id: "guide-overview",
      titleZh: "模型概览与 Hugging Face",
      titleEn: "Model Overview & Hugging Face",
      bodyZh: [
        "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 是 TSUKINOKAN-STUDIO 发布的 4-bit AutoRound 量化 MoE 模型：256 个 MoE 专家完整保留（moe_intermediate_size = 512，量化 group_size = 128），并将约 20GB FP8 PLE 权重卸载至锁页主机内存。",
        "本页是独立部署指南：说明为什么必须开启 --tp 4 --ep 4、FP8 PLE 主机卸载与 < SM89 加速如何工作，以及推荐启动命令。",
      ],
      bodyEn: [
        "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE is a 4-bit AutoRound-quantized MoE model published by TSUKINOKAN-STUDIO: all 256 MoE experts are preserved intact (moe_intermediate_size = 512, quantization group_size = 128), with ~20GB of FP8 PLE weights offloaded to pinned host RAM.",
        "This page is the standalone deployment guide: it explains why --tp 4 --ep 4 is mandatory, how FP8 PLE host offload and < SM89 acceleration work, and the recommended launch commands.",
      ],
      link: {
        labelZh: "前往 Hugging Face 下载模型",
        labelEn: "Download on Hugging Face",
        href: "https://huggingface.co/TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
      },
    },
    {
      id: "guide-tp-ep",
      titleZh: "为什么必须开启 --tp 4 --ep 4",
      titleEn: "Why --tp 4 --ep 4 Is Mandatory",
      bodyZh: [
        "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 单个 MoE 专家的 moe_intermediate_size = 512，而 AutoRound 量化分组 group_size = 128。若仅开 TP=4 而不开专家并行（EP），每卡专家维度会被切为 512 / 4 = 128，刚好撞上单组边界导致 Marlin INT4 down_proj 反量化损坏并输出乱码。开启 --tp 4 --ep 4 后每卡保留 64 颗完整专家，推理 100% 连贯且吞吐最高。",
      ],
      bodyEn: [
        "The moe_intermediate_size of a single MoE expert in Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE is 512, while the AutoRound quantization group_size = 128. With only TP=4 and no expert parallelism (EP), each GPU's expert dimension is sharded to 512 / 4 = 128, which exactly hits the single-group boundary, corrupting Marlin INT4 down_proj dequantization and producing gibberish. Enabling --tp 4 --ep 4 keeps 64 intact experts per GPU, with 100% coherent inference and peak throughput.",
      ],
    },
    {
      id: "guide-fp8-ple",
      titleZh: "FP8 PLE 主机卸载与 < SM89 加速",
      titleEn: "FP8 PLE Host Offload & < SM89 Acceleration",
      bodyZh: [
        "约 20GB FP8 PLE 权重常驻锁页主机内存（pinned host RAM），大幅减轻多卡显存压力。",
        "Tsukinokan-Sglang 为 < SM89 GPU 提供 IEEE 754 E4M3FN → fp32 → bf16 位级 FP8 解码，配合融合 Split-KV QSA 快路径（支持 --kv-cache-dtype fp8_e4m3），在老架构显卡上实现高速稳定推理。",
      ],
      bodyEn: [
        "~20GB of FP8 PLE weights stay resident in pinned host RAM, greatly reducing multi-GPU VRAM pressure.",
        "Tsukinokan-Sglang provides bitwise IEEE 754 E4M3FN → fp32 → bf16 FP8 decoding for < SM89 GPUs without native fp8e4nv instructions, paired with the fused Split-KV QSA fast path (--kv-cache-dtype fp8_e4m3) for fast, stable inference on legacy GPUs.",
      ],
    },
    {
      id: "guide-launch",
      titleZh: "推荐启动命令",
      titleEn: "Recommended Launch Commands",
      bodyZh: [
        "以下两种启动方式均启用 --tp 4 --ep 4，请将模型路径指向 Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 权重目录。",
      ],
      bodyEn: [
        "Both launch methods below enable --tp 4 --ep 4; point the model path at the Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE weights directory.",
      ],
      codes: [
        {
          titleZh: "docker run",
          titleEn: "docker run",
          codeZh: [
            "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev",
            "",
            "# 默认 fp8_e4m3 KV + 持久化 /root/.cache 启动",
            "docker run -d --name tsukinokan-sglang --gpus all --ipc=host --ulimit memlock=-1 --network=host \\",
            "  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \\",
            "  -v ./cache/sglang:/root/.cache \\",
            "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \\",
            "  python3 -m sglang.launch_server \\",
            "    --model-path /models --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
            "    --attention-backend triton --ple-offload-embedding \\",
            "    --trust-remote-code --mem-fraction-static 0.78 \\",
            "    --host 127.0.0.1 --port 19080",
          ].join("\n"),
          codeEn: [
            "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev",
            "",
            "# Launch with default fp8_e4m3 KV cache and persistent /root/.cache",
            "docker run -d --name tsukinokan-sglang --gpus all --ipc=host --ulimit memlock=-1 --network=host \\",
            "  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \\",
            "  -v ./cache/sglang:/root/.cache \\",
            "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \\",
            "  python3 -m sglang.launch_server \\",
            "    --model-path /models --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
            "    --attention-backend triton --ple-offload-embedding \\",
            "    --trust-remote-code --mem-fraction-static 0.78 \\",
            "    --host 127.0.0.1 --port 19080",
          ].join("\n"),
        },
        {
          titleZh: "sglang serve",
          titleEn: "sglang serve",
          codeZh: [
            "python3 -m sglang.launch_server \\",
            "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
            "  --tp 4 --ep 4 \\",
            "  --host 127.0.0.1 --port 19080",
          ].join("\n"),
          codeEn: [
            "python3 -m sglang.launch_server \\",
            "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
            "  --tp 4 --ep 4 \\",
            "  --host 127.0.0.1 --port 19080",
          ].join("\n"),
        },
      ],
    },
    {
      id: "guide-branch-image",
      titleZh: "分支 / 镜像提示",
      titleEn: "Branch / Image Notice",
      bodyZh: [
        "截至 2026-12-07（东京时间），上游 sglang main 暂不支持 Qwen4，请使用 dev 分支或 ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev 镜像；main / :latest 构建目前面向 < SM89 优化运行时。",
      ],
      bodyEn: [
        "As of 2026-12-07 (Tokyo time), upstream sglang main does not yet support Qwen4 — please use the dev branch or the ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev image; the main / :latest builds currently target the < SM89 optimized runtime.",
      ],
    },
  ],
};

export function buildInstallCommand(opts: {  deploy: DeployMode;
  cuda: CudaVersion;
  build?: BuildBranch;
  prefillGraph?: PrefillCudaGraphPreset;
  whlUrl?: string;
}): string {
  const { deploy, cuda, build = "main", prefillGraph = "auto", whlUrl } = opts;
  const resolvedWhlUrl = whlUrl || DEFAULT_BRANCH_RELEASES[build].whlUrl;
  const dockerTag = build === "main" ? "latest" : build;
  const cloneBranchFlag = build === "main" ? "" : ` -b ${build}`;

  if (deploy === "uv" || deploy === "pip") {
    const installer = deploy === "uv" ? "uv pip install" : "pip install";

    if (cuda === "cu130") {
      const lines = [
        `${installer} \\`,
        `  "${resolvedWhlUrl}" \\`,
        "  sglang-kernel \\",
        "  --extra-index-url https://sgl-project.github.io/whl/cu130/ \\",
        deploy === "uv"
          ? "  --extra-index-url https://download.pytorch.org/whl/cu130 \\"
          : "  --extra-index-url https://download.pytorch.org/whl/cu130",
      ];
      if (deploy === "uv") {
        lines.push("  --index-strategy unsafe-best-match");
      }
      return lines.join("\n");
    }

    const lines = [
      `${installer} "sglang[all]" \\`,
      "  --extra-index-url https://sgl-project.github.io/whl/cu129/ \\",
      deploy === "uv"
        ? "  --extra-index-url https://download.pytorch.org/whl/cu129 \\"
        : "  --extra-index-url https://download.pytorch.org/whl/cu129",
    ];
    if (deploy === "uv") {
      lines.push("  --index-strategy unsafe-best-match");
    }
    return [
      ...lines,
      "",
      `${installer} --no-deps --force-reinstall \\`,
      `  "${resolvedWhlUrl}"`,
    ].join("\n");
  }

  if (deploy === "preflight") {
    const preflightCmd =
      build === "v100"
        ? "python3 scripts/preflight_check.py --simulate-sm 70"
        : "python3 scripts/preflight_check.py";
    return [
      `git clone${cloneBranchFlag} https://github.com/tsukinokan-studio/Tsukinokan-Sglang.git`,
      "cd Tsukinokan-Sglang",
      preflightCmd,
    ].join("\n");
  }

  const dockerComment =
    build === "dev"
      ? "# :dev image: Qwen4 & Day-0 preview"
      : build === "v100"
        ? "# :v100 image: Tesla V100 (SM70) preview (note: Qwen4 currently requires :dev)"
        : "# :latest image: < SM89 optimized runtime (note: Qwen4 currently requires :dev)";
  const modelArg =
    build === "dev"
      ? "    --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\"
      : build === "v100"
        ? "    --model-path /models/Qwen2.5-7B-Instruct-GPTQ-Int4 --dtype float16 --kv-cache-dtype float16 --attention-backend triton \\"
        : "    --model-path /models/Qwen2.5-7B-Instruct-GPTQ-Int4 \\";
  const prefillGraphFlag =
    prefillGraph === "off"
      ? "    --disable-prefill-cuda-graph \\"
      : prefillGraph === "light"
        ? "    --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512 \\"
        : prefillGraph === "medium"
          ? "    --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 64 128 256 512 1024 \\"
          : "";
  return [
    dockerComment,
    `docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:${dockerTag}`,
    "",
    "docker run --gpus all --ipc=host --ulimit memlock=-1 \\",
    "  -p 127.0.0.1:19080:19080 \\",
    "  -v /path/to/models:/models \\",
    `  ghcr.io/tsukinokan-studio/tsukinokan-sglang:${dockerTag} \\`,
    "  python3 -m sglang.launch_server \\",
    modelArg,
    ...(prefillGraphFlag ? [prefillGraphFlag] : []),
    "    --host 0.0.0.0 --port 19080",
  ].join("\n");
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
  codeZh?: string;
  codeEn?: string;
}

export function getLocalizedCode(
  item: { code?: string; codeZh?: string; codeEn?: string },
  contentIsZh: boolean
): string | undefined {
  return contentIsZh ? (item.codeZh ?? item.code) : (item.codeEn ?? item.code);
}

export const DOC_SECTIONS: DocSection[] = [
  {
    id: TSUKINOKAN_DEFAULTS_SLUG,
    titleZh: "0. Tsukinokan 额外参数与修改的默认行为总览",
    titleEn: "0. Tsukinokan Custom Flags & Modified Defaults",
    bodyZh: [
      "本页汇总 Tsukinokan-Sglang 相比上游 SGLang 额外新增的启动参数、默认行为改动与运行时自动优化（独立链接：#doc/tsukinokan-defaults）：",
      "1. Prefill CUDA Graph VRAM 自适应分层（v0.0.6+，cuda_graph_config.py / memory_hook.py）：default_prefill_backend() 依据每卡显存自动选档，同时完整保留 Decode CUDA Graph 加速——<= 16GB 直接 disabled（0MB，避免 OOM）；18–26GB（如 RTX 3080 20G / 3090 / 4090）自动启用 breakable 并捕获 4 档轻量图 [32, 128, 256, 512]（约 128MB/卡）；28–48GB（如 V100 32G / A100 40G / L40S）自动启用 breakable 并捕获 6 档中档图 [32, 64, 128, 256, 512, 1024]（约 192MB/卡）；> 48GB（如 A100 80G / H100 / H200）自动捕获完整上游档位。可通过环境变量 SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1 或 CLI 参数 --disable-prefill-cuda-graph / --cuda-graph-bs-prefill ... 覆盖自动选择；显式开启时非 MLA Prefill 图显存预留也由 8 MB/档提升至 32 MB/档。",
      "2. 动态 MTP 并发阈值 --speculative-adaptive-max-bs N（spec.py / adaptive_spec_params.py / eagle_worker_v2.py）：Tsukinokan 额外新增 CLI 参数（SM86 甜蜜点推荐设为 5）。batch_size < N 时自动走 NEXTN MTP 加速单路生成，batch_size >= N 时自动退化为 0 步跳过 draft 保住高并发吞吐（注意 MTP 权重仍常驻显存）。",
      "3. < SM89 软件 FP8 位级解码与默认 PLE 卸载（qwen4_exp.py / qwen_sparse_attn_backend.py / sparse_attn.py）：CUDA + bfloat16 下默认自动开启 --ple-offload-embedding（将 ~20GB FP8 PLE 权重卸载至锁页主机内存）；通过软件 IEEE 754 E4M3FN 位级解码与 Fused Split-KV QSA Paged Decode，在 < SM89 显卡上解锁 --kv-cache-dtype fp8_e4m3。",
      "4. GPU 拓扑与 NCCL 自动调优（tsukinokan_topology.py / launch_server.py）：启动时自动解析 nvidia-smi topo -m（设置 TSUKINOKAN_AUTO_TOPOLOGY=0 可关闭）：纯 PCIe 且 TP > 2 时自动禁用 CustomAllReduce；两两/岛状 NVLink 时自动重排 CUDA_VISIBLE_DEVICES 并注入 NCCL_P2P_LEVEL=NVL（保持 P2P 开启）；纯 PCIe 且 --attn-dp-size > 1 时自动注入 NCCL_P2P_DISABLE=1 与 NCCL_CUMEM_ENABLE=0。",
      "5. Tesla V100（SM70）v100 分支专属改动：cu126 PyTorch 运行时、强制 float16 路径，以及 Triton Split-K W4A16 / RoPE / RMSNorm / SiLU / GPTQ 回退实现。",
    ],
    bodyEn: [
      "This page summarizes all custom CLI flags, modified defaults, and runtime auto-tuning added in Tsukinokan-Sglang compared to upstream SGLang (permalink: #doc/tsukinokan-defaults):",
      "1. Prefill CUDA Graph VRAM-Aware Auto-Tiering (v0.0.6+, cuda_graph_config.py / memory_hook.py): default_prefill_backend() now selects a tier based on per-GPU VRAM while keeping Decode CUDA Graph active — <= 16GB is disabled (0 MB, avoids OOM); 18–26GB (e.g. RTX 3080 20G / 3090 / 4090) auto-enables breakable with 4 light buckets [32, 128, 256, 512] (~128 MB/GPU); 28–48GB (e.g. V100 32G / A100 40G / L40S) auto-enables breakable with 6 medium buckets [32, 64, 128, 256, 512, 1024] (~192 MB/GPU); > 48GB (e.g. A100 80G / H100 / H200) captures the full upstream bucket set. Override the auto-selection with SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1 or the CLI flags --disable-prefill-cuda-graph / --cuda-graph-bs-prefill ...; non-MLA prefill graph memory reserve is raised from 8 MB to 32 MB per bucket when enabled.",
      "2. Adaptive MTP Concurrency Threshold --speculative-adaptive-max-bs N (spec.py / adaptive_spec_params.py / eagle_worker_v2.py): Custom CLI flag (recommended N=5 on SM86). Runs NEXTN MTP when batch_size < N for fast single-stream decode and drops drafting to 0 steps when batch_size >= N to preserve high-concurrency throughput (MTP weights remain resident in VRAM).",
      "3. < SM89 Software FP8 Bitwise Decode & Auto PLE Offload (qwen4_exp.py / qwen_sparse_attn_backend.py / sparse_attn.py): Automatically enables --ple-offload-embedding on CUDA + bfloat16 (~20GB FP8 PLE in pinned host RAM) and unlocks --kv-cache-dtype fp8_e4m3 on < SM89 via IEEE 754 E4M3FN bitwise decode and Fused Split-KV QSA Paged Decode.",
      "4. GPU Topology & NCCL Auto-Tuning (tsukinokan_topology.py / launch_server.py): Parses nvidia-smi topo -m on startup (disable via TSUKINOKAN_AUTO_TOPOLOGY=0): disables CustomAllReduce on PCIe-only TP > 2, reorders CUDA_VISIBLE_DEVICES and sets NCCL_P2P_LEVEL=NVL (keeping P2P enabled) on NVLink topologies, and injects NCCL_P2P_DISABLE=1 + NCCL_CUMEM_ENABLE=0 on PCIe-only --attn-dp-size > 1.",
      "5. Tesla V100 (SM70) v100 Branch Extras: cu126 PyTorch runtime, float16 routing, and Triton Split-K W4A16 / RoPE / RMSNorm / SiLU / GPTQ fallbacks.",
    ],
    codeZh: [
      "# Prefill CUDA Graph 按显存自动分层（默认）：<=16G 关闭，18-26G 用 4 档，28-48G 用 6 档，>48G 用完整上游档位",
      "",
      "# 手动关闭 Prefill CUDA Graph",
      "--disable-prefill-cuda-graph",
      "",
      "# 手动指定固定档位（覆盖自动分层）",
      "--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512",
      "",
      "# 动态 MTP 甜蜜点阈值（< 5 路开启 MTP，>= 5 路自动跳过）",
      "--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --speculative-adaptive-max-bs 5",
      "",
      "# 关闭自动 GPU 拓扑调优（如需完全手动控制 NCCL）",
      "TSUKINOKAN_AUTO_TOPOLOGY=0 sglang serve ...",
    ].join("\n"),
    codeEn: [
      "# Prefill CUDA Graph auto-selects a tier by VRAM (default): off for <=16G, 4 buckets for 18-26G, 6 buckets for 28-48G, full upstream set for >48G",
      "",
      "# Manually disable Prefill CUDA Graph",
      "--disable-prefill-cuda-graph",
      "",
      "# Manually pin a fixed bucket list (overrides auto-tiering)",
      "--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512",
      "",
      "# Adaptive MTP threshold (MTP on for batch_size < 5, skipped for >= 5)",
      "--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --speculative-adaptive-max-bs 5",
      "",
      "# Disable automatic GPU topology & NCCL tuning",
      "TSUKINOKAN_AUTO_TOPOLOGY=0 sglang serve ...",
    ].join("\n"),
  },
  {
    id: "quickstart",
    titleZh: "1. 快速安装与直接启动",
    titleEn: "1. Quick Start & Direct Launch",
    bodyZh: [
      "Tsukinokan-Sglang 为 < SM89（Ampere SM86 及老架构 NVIDIA GPU）提供开箱即用的高性能推理镜像，彻底解决缺少原生 fp8e4nv 指令导致的报错问题。",
      "推荐直接使用 docker run 或 python3 -m sglang.launch_server 启动（也可使用首页一键命令生成器），启用 fp8_e4m3 KV Cache 并持久化挂载 /root/.cache 避免每次重启重复编译 TileLang/Triton 内核。",
    ],
    bodyEn: [
      "Tsukinokan-Sglang provides a ready-to-run runtime image for < SM89 (Ampere SM86 and legacy NVIDIA GPUs), resolving native fp8e4nv errors while delivering faster kernels.",
      "Launch directly with docker run or python3 -m sglang.launch_server (or generate the command on the homepage) using fp8_e4m3 KV cache and persistent /root/.cache JIT caching.",
    ],
    codeZh: [
      "# 拉取预构建镜像（Qwen4 使用 :dev）",
      "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev",
      "",
      "# 默认 fp8_e4m3 KV + 持久化 /root/.cache 启动",
      "docker run -d --name tsukinokan-sglang --gpus all --ipc=host --ulimit memlock=-1 --network=host \\",
      "  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \\",
      "  -v ./cache/sglang:/root/.cache \\",
      "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \\",
      "  python3 -m sglang.launch_server \\",
      "    --model-path /models --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "    --attention-backend triton --ple-offload-embedding \\",
      "    --trust-remote-code --mem-fraction-static 0.78 \\",
      "    --host 127.0.0.1 --port 19080",
    ].join("\n"),
    codeEn: [
      "# Pull the prebuilt image (use :dev for Qwen4)",
      "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev",
      "",
      "# Launch with default fp8_e4m3 KV cache and persistent /root/.cache",
      "docker run -d --name tsukinokan-sglang --gpus all --ipc=host --ulimit memlock=-1 --network=host \\",
      "  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \\",
      "  -v ./cache/sglang:/root/.cache \\",
      "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \\",
      "  python3 -m sglang.launch_server \\",
      "    --model-path /models --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "    --attention-backend triton --ple-offload-embedding \\",
      "    --trust-remote-code --mem-fraction-static 0.78 \\",
      "    --host 127.0.0.1 --port 19080",
    ].join("\n"),
  },
  {
    id: "topology-parallelism",
    titleZh: "快速开始 · 拓扑与并行示例",
    titleEn: "Quick Start · Topology & Parallelism Examples",
    bodyZh: [
      "四卡 SM86 机器优先使用 TP4 + EP4，保持 MoE 专家完整并启用专家并行。",
      "纯 PCIe 或两两 NVLink 拓扑可使用 DP2 + TP2 + EP4；tsukinokan_topology.py 会自动处理拓扑重排与 NCCL 参数（遇到消费级 PCIe NCCL CUDA 205 时会自动注入 NCCL_P2P_DISABLE=1 与 NCCL_CUMEM_ENABLE=0）。",
      "需要跨重启复用 KV 时可开启 HiCache（--enable-hierarchical-cache --hicache-size 10 --hicache-storage-backend file）。",
    ],
    bodyEn: [
      "On a four-GPU SM86 machine, prefer TP4 + EP4 so MoE experts stay intact while expert parallelism is enabled.",
      "For PCIe-only or pairwise-NVLink topologies, use DP2 + TP2 + EP4; tsukinokan_topology.py handles island ordering and NCCL defaults automatically (setting NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0 on PCIe-only DP attention).",
      "Enable HiCache for KV reuse across restarts with --enable-hierarchical-cache --hicache-size 10 --hicache-storage-backend file.",
    ],
    codeZh: [
      "# TP4 + EP4",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --host 127.0.0.1 --port 19080",
      "",
      "# DP2 + TP2 + EP4",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 2 --attn-dp-size 2 --ep 4 \\",
      "  --host 127.0.0.1 --port 19080",
      "",
      "# HiCache",
      "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/hicache \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --enable-hierarchical-cache \\",
      "  --hicache-size 10 --hicache-storage-backend file \\",
      "  --host 127.0.0.1 --port 19080",
    ].join("\n"),
    codeEn: [
      "# TP4 + EP4",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --host 127.0.0.1 --port 19080",
      "",
      "# DP2 + TP2 + EP4",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 2 --attn-dp-size 2 --ep 4 \\",
      "  --host 127.0.0.1 --port 19080",
      "",
      "# HiCache",
      "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/hicache \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --enable-hierarchical-cache \\",
      "  --hicache-size 10 --hicache-storage-backend file \\",
      "  --host 127.0.0.1 --port 19080",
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
    titleZh: "5. MTP (NEXTN) 取舍与自动阈值参数",
    titleEn: "5. MTP (NEXTN) & Auto-Threshold Flag",
    bodyZh: [
      "单路（C1）开启 NEXTN MTP (steps=3) 可显著提升单路生成速度（实测从 115 tok/s 提至 ~160 tok/s）；但 8/16 并发下 verify 开销会拉低总吞吐。",
      "新增 --speculative-adaptive-max-bs N：并发 < N 自动开启 MTP，并发 >= N 自动退化为 0 步关闭 MTP（SM86 推荐设为 5，兼顾单并发提速与高并发 ~1005 tok/s 吞吐；注：MTP 权重仍常驻显存）。",
    ],
    bodyEn: [
      "Enabling NEXTN MTP (steps=3) boosts single-stream (C1) decode from ~115 tok/s to ~160 tok/s, while at c=8/16 draft verification reduces aggregate throughput.",
      "Use --speculative-adaptive-max-bs N: automatically runs MTP when batch_size < N and drops drafting to 0 steps when batch_size >= N (recommended N=5 for SM86; MTP weights remain resident in VRAM).",
    ],
    code: "--speculative-algorithm NEXTN --speculative-adaptive-max-bs 5",
  },
  {
    id: "troubleshooting",
    titleZh: "6. 自检与常见排障",
    titleEn: "6. Preflight & Troubleshooting",
    bodyZh: [
      "消费级 PCIe 多卡运行 --attn-dp-size 2 创建 2 卡 NCCL 子通信域时可能触发 205 CUDA_ERROR_MAP_FAILED。请设置 NCCL_P2P_DISABLE=1 与 NCCL_CUMEM_ENABLE=0（tsukinokan_topology.py 会在纯 PCIe + --attn-dp-size > 1 时自动注入）。",
      "运行 scripts/preflight_check.py 可在启动前自动校验 SM 架构、TP/EP 对齐与 KV 精度支持。",
    ],
    bodyEn: [
      "When running --attn-dp-size 2 on consumer PCIe GPUs, set NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0 to prevent CUDA error 205 (CUDA_ERROR_MAP_FAILED). tsukinokan_topology.py injects this automatically on PCIe-only --attn-dp-size > 1.",
      "Run scripts/preflight_check.py before launch to validate SM capability, TP/EP alignment, and KV cache dtype support.",
    ],
    codeZh: [
      "# 模拟 SM86 自检",
      "python3 scripts/preflight_check.py --simulate-sm 86 --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3",
      "",
      "# 查询已启动的 OpenAI 兼容接口",
      "curl http://127.0.0.1:19080/v1/models",
    ].join("\n"),
    codeEn: [
      "# Simulate SM86 preflight check",
      "python3 scripts/preflight_check.py --simulate-sm 86 --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3",
      "",
      "# Query the running OpenAI-compatible API",
      "curl http://127.0.0.1:19080/v1/models",
    ].join("\n"),
  },
  {
    id: "prefill-cuda-graph",
    titleZh: "7. Prefill CUDA Graph 显存策略（v0.0.6+）",
    titleEn: "7. Prefill CUDA Graph Memory Policy (v0.0.6+)",
    bodyZh: [
      "Tsukinokan-Sglang v0.0.6+ 会依据每卡显存（VRAM）自动为 Prefill CUDA Graph 选择分层档位（cuda_graph_config.py / memory_hook.py），同时完整保留 Decode CUDA Graph 加速。",
      "自动分档规则：<= 16 GB 直接 disabled（0 MB，避免 OOM）；18–26 GB（如 RTX 3080 20G / 3090 / 4090）自动启用 breakable 并捕获 4 档轻量图 [32, 128, 256, 512]（约 128 MB/卡）；28–48 GB（如 V100 32G / A100 40G / L40S）自动启用 breakable 并捕获 6 档中档图 [32, 64, 128, 256, 512, 1024]（约 192 MB/卡）；> 48 GB（如 A100 80G / H100 / H200）自动捕获完整上游档位。",
      "如需覆盖自动选择，可设置环境变量 SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1，或使用 CLI 参数 --disable-prefill-cuda-graph 关闭，或用 --cuda-graph-bs-prefill ... 手动指定固定档位。切勿使用 --disable-cuda-graph（会同时关闭 Decode 图）。",
    ],
    bodyEn: [
      "Tsukinokan-Sglang v0.0.6+ automatically selects a Prefill CUDA Graph tier based on per-GPU VRAM (cuda_graph_config.py / memory_hook.py) while keeping Decode CUDA Graph active.",
      "Auto-tiering rules: <= 16 GB is disabled (0 MB, avoids OOM); 18–26 GB (e.g. RTX 3080 20G / 3090 / 4090) auto-enables breakable with 4 light buckets [32, 128, 256, 512] (~128 MB/GPU); 28–48 GB (e.g. V100 32G / A100 40G / L40S) auto-enables breakable with 6 medium buckets [32, 64, 128, 256, 512, 1024] (~192 MB/GPU); > 48 GB (e.g. A100 80G / H100 / H200) captures the full upstream bucket set.",
      "To override the auto-selection, set SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1, disable it with --disable-prefill-cuda-graph, or pin a fixed bucket list with --cuda-graph-bs-prefill .... Never use --disable-cuda-graph, which also disables Decode graphs.",
    ],
    codeZh: [
      "# 按显存自动分层（默认行为，无需额外参数）",
      "",
      "# 完全关闭 Prefill CUDA Graph",
      "--disable-prefill-cuda-graph",
      "",
      "# 或手动指定固定档位（覆盖自动分层）",
      "--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512",
    ].join("\n"),
    codeEn: [
      "# Auto-tier by VRAM (default behavior, no extra flags needed)",
      "",
      "# Fully disable Prefill CUDA Graph",
      "--disable-prefill-cuda-graph",
      "",
      "# Or pin a fixed bucket list (overrides auto-tiering)",
      "--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512",
    ].join("\n"),
  },
];

export interface BlogPost {
  slug: string;
  date: string;
  tag: string;
  guideSlug?: string;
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
  codeZh?: string;
  codeEn?: string;
}

export const BLOG_POSTS: BlogPost[] = [
  {
    slug: DEPLOY_GUIDE_SLUG,
    guideSlug: DEPLOY_GUIDE_SLUG,
    date: "2026-12-07",
    tag: "Deployment Guide",
    titleZh: "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 部署指南",
    titleEn: "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE Deployment Guide",
    summaryZh:
      "我们发布的 TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 采用 4-bit AutoRound（group_size=128）完整保留 256 个 MoE 专家与 moe_intermediate_size=512，并将约 20GB FP8 PLE 权重卸载至锁页主机内存，配合 Tsukinokan-Sglang（dev 分支 / :dev 镜像）在 < SM89 老卡上也能高速稳定运行。",
    summaryEn:
      "TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE uses 4-bit AutoRound (group_size=128) while preserving all 256 MoE experts and moe_intermediate_size=512, offloading ~20GB FP8 PLE weights to pinned host RAM for fast, stable inference on < SM89 GPUs via Tsukinokan-Sglang (dev branch / :dev image).",
    highlightsZh: [
      "为什么必须开启 --tp 4 --ep 4：Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 单个 MoE 专家的 moe_intermediate_size = 512，而 AutoRound 量化分组 group_size = 128。若仅开 TP=4 而不开专家并行（EP），每卡专家维度会被切为 512 / 4 = 128，刚好撞上单组边界导致 Marlin INT4 down_proj 反量化损坏并输出乱码。开启 --tp 4 --ep 4 后每卡保留 64 颗完整专家，推理 100% 连贯且吞吐最高。",
      "FP8 PLE offload：约 20GB PLE 权重常驻锁页主机内存，大幅减轻多卡显存压力。",
      "完美适配 Tsukinokan-Sglang 的 < SM89 软件 FP8 位解码与融合 QSA 快路径（支持 --kv-cache-dtype fp8_e4m3）。",
      "截至 2026/12/07 东京时间，上游 sglang main 暂不支持 Qwen4，请拉取 dev 分支或 ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev 镜像。",
    ],
    highlightsEn: [
      "Why --tp 4 --ep 4 is required: each MoE expert has moe_intermediate_size = 512 with AutoRound group_size = 128. Pure TP=4 shards each expert to 512 / 4 = 128 == group_size, corrupting Marlin INT4 down_proj dequantization and producing gibberish. Enabling --tp 4 --ep 4 keeps 64 intact experts per GPU for 100% coherent output and peak throughput.",
      "FP8 PLE offload keeps ~20GB PLE weights in pinned host RAM, reducing multi-GPU VRAM pressure.",
      "Natively accelerated by Tsukinokan-Sglang's < SM89 FP8 bitwise decode and fused QSA kernels (--kv-cache-dtype fp8_e4m3).",
      "As of 2026/12/07 (Tokyo time), upstream sglang main does not yet support Qwen4 — please pull the dev branch or ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev image.",
    ],
    link: {
      labelZh: "前往 Hugging Face 下载模型",
      labelEn: "Download on Hugging Face",
      href: "https://huggingface.co/TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
    },
    code: [
      "# Hugging Face: https://huggingface.co/TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
      "python3 -m sglang.launch_server \\",
      "  --model-path /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "  --enable-hierarchical-cache --hicache-size 10 --hicache-storage-backend file",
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
    codeZh: [
      "# 两两 NVLink 拓扑示例",
      "NCCL_P2P_LEVEL=NVL \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 2 --attn-dp-size 2 --ep 4",
    ].join("\n"),
    codeEn: [
      "# Pairwise-NVLink example",
      "NCCL_P2P_LEVEL=NVL \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 2 --attn-dp-size 2 --ep 4",
    ].join("\n"),
  },
];
