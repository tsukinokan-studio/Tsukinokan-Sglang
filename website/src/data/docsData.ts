import { LauncherState } from "./launcher";

export type DocCategoryId =
  | "getting-started"
  | "cli-and-features"
  | "architecture"
  | "model-guides";

export type DocExtraWidget =
  | "branch-matrix"
  | "flags-all"
  | "flags-rust-only"
  | "v100-removed-envs"
  | "tsuki-l3-kv"
  | "qwen4-benchmarks";

export interface DocCategory {
  id: DocCategoryId;
  titleZh: string;
  titleEn: string;
  descZh: string;
  descEn: string;
}

export interface DocCodeSample {
  titleZh: string;
  titleEn: string;
  codeZh: string;
  codeEn: string;
}

export interface DocPage {
  id: string;
  category: DocCategoryId;
  titleZh: string;
  titleEn: string;
  navLabelZh: string;
  navLabelEn: string;
  summaryZh: string;
  summaryEn: string;
  keywords: string[];
  calloutZh?: string;
  calloutEn?: string;
  bodyZh: string[];
  bodyEn: string[];
  bulletsZh?: string[];
  bulletsEn?: string[];
  widgets?: DocExtraWidget[];
  codes?: DocCodeSample[];
  link?: {
    labelZh: string;
    labelEn: string;
    href: string;
  };
  launcherPreset?: Partial<LauncherState>;
}

export const DOC_CATEGORIES: DocCategory[] = [
  {
    id: "getting-started",
    titleZh: "快速开始",
    titleEn: "Getting Started",
    descZh: "分支镜像矩阵、Docker 首选启动与启动前自检",
    descEn: "Branch matrix, Docker quick-start, and preflight checks",
  },
  {
    id: "cli-and-features",
    titleZh: "指令与特性大全",
    titleEn: "CLI & Features",
    descZh: "全部 --Tsukinokan-Sglang-* 可选开关、默认改动与 Rust 前端参数",
    descEn: "All opt-in --Tsukinokan-Sglang-* flags, defaults, and Rust frontend",
  },
  {
    id: "architecture",
    titleZh: "核心优化与架构",
    titleEn: "Architecture & Kernels",
    descZh: "SM80/SM86 内核、拓扑与 P2P 通信、tsuki_l3、Prefill 图与 MTP",
    descEn: "SM80/SM86 kernels, topology/P2P, tsuki_l3, Prefill graph, and MTP",
  },
  {
    id: "model-guides",
    titleZh: "模型部署指南案例",
    titleEn: "Model Deployment Guides",
    descZh: "Mistral 5、Qwen4、Gemma 4、Muse Glimmer 与 V100 SM70 专题",
    descEn: "Recipes for Mistral 5, Qwen4, Gemma 4, Muse Glimmer, and V100",
  },
];

export const DOC_PAGES: DocPage[] = [
  // 1. Getting Started
  {
    id: "quickstart",
    category: "getting-started",
    titleZh: "快速安装与分支镜像矩阵",
    titleEn: "Quick Start & Branch Image Matrix",
    navLabelZh: "快速安装与镜像",
    navLabelEn: "Quick Start & Images",
    summaryZh:
      "推荐直接使用 GHCR Docker 镜像启动：包含预编译 Rust 扩展、正确的 CUDA / PyTorch 组合与持久化缓存挂载路径。",
    summaryEn:
      "Docker via GHCR is the recommended deployment path with prebuilt Rust extensions and verified CUDA/PyTorch stacks.",
    keywords: [
      "docker",
      "ghcr",
      "dev",
      "sm86-slim",
      "v100",
      "main",
      "cu134",
      "cu126",
      "cuda",
      "install",
      "uv",
      "pip",
    ],
    calloutZh:
      "核心版本事实：dev / sm86-slim / main 统一使用 CUDA 13.4.1 + PyTorch cu134（torch 2.15.0）；v100 (SM70) 使用 CUDA 12.8.1 JIT + PyTorch cu126（torch 2.14.1，保留 sm_70 内核），且已强制全栈 Rust 化迁移——SGLANG_RUST_SERVER 等 5 个旧 Rust 开关 env 不可用，传入将直接阻断启动。",
    calloutEn:
      "Verified stacks: dev / sm86-slim / main use CUDA 13.4.1 + PyTorch cu134 (torch 2.15.0); v100 (SM70) uses CUDA 12.8.1 JIT + PyTorch cu126 (torch 2.14.1, retains sm_70) with mandatory always-on Rust — setting SGLANG_RUST_SERVER or the other 4 removed Rust env vars aborts startup.",
    bodyZh: [
      "Tsukinokan-Sglang 不是单一模型的临时分支。dev 分支面向 Ampere SM80/SM86、Ada SM89、Hopper SM90 及更新卡，提供完整上游能力、纯 Rust tsuki_l3 与默认关闭的 --Tsukinokan-Sglang-* 优化开关。",
      "推送到 dev 时，GitHub Actions 会并行自动构建 :dev（全量，含 FlashInfer 0.7.8）与 :sm86-slim（RTX 3080/3090 与 A100 精简运行时，剥离 Hopper/Blackwell DSL 依赖）。",
      "纯 Python .whl 不会包含预编译 Rust .so（HTTP 前端与 tsuki_l3），因此生产与日常使用建议优先选择 Docker 镜像。",
    ],
    bodyEn: [
      "Tsukinokan-Sglang is a general-purpose fork, not Qwen4-exclusive. The dev branch targets SM80/SM86/SM89/SM90+ with full upstream compatibility, pure Rust tsuki_l3, and opt-in --Tsukinokan-Sglang-* flags.",
      "Pushes to dev automatically build :dev (full image with FlashInfer 0.7.8) and :sm86-slim (slim Ampere runtime stripping Hopper/Blackwell DSLs) in parallel.",
      "Pure Python .whl packages omit compiled Rust .so extensions (HTTP server and tsuki_l3), so Docker images are strongly recommended.",
    ],
    widgets: ["branch-matrix"],
    codes: [
      {
        titleZh: "RTX 3080 / 3090 快速启动（:sm86-slim）",
        titleEn: "Quick Start on RTX 3080 / 3090 (:sm86-slim)",
        codeZh: [
          "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:sm86-slim",
          "docker run --gpus all --ipc=host --ulimit memlock=-1 \\",
          "  -e SGLANG_RUST_SERVER=1 \\",
          "  -p 127.0.0.1:19080:19080 \\",
          "  -v /path/to/models:/models:ro \\",
          "  -v ./cache/sglang:/cache \\",
          "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:sm86-slim \\",
          "  python3 -m sglang.launch_server \\",
          "    --model-path /models/<your-model> \\",
          "    --attention-backend triton \\",
          "    --host 0.0.0.0 --port 19080",
        ].join("\n"),
        codeEn: [
          "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:sm86-slim",
          "docker run --gpus all --ipc=host --ulimit memlock=-1 \\",
          "  -e SGLANG_RUST_SERVER=1 \\",
          "  -p 127.0.0.1:19080:19080 \\",
          "  -v /path/to/models:/models:ro \\",
          "  -v ./cache/sglang:/cache \\",
          "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:sm86-slim \\",
          "  python3 -m sglang.launch_server \\",
          "    --model-path /models/<your-model> \\",
          "    --attention-backend triton \\",
          "    --host 0.0.0.0 --port 19080",
        ].join("\n"),
      },
    ],
    launcherPreset: { branch: "sm86-slim", gpu: "rtx3090_24g" },
  },
  {
    id: "preflight-troubleshooting",
    category: "getting-started",
    titleZh: "启动自检与常见排障",
    titleEn: "Preflight Check & Troubleshooting",
    navLabelZh: "自检与常见排障",
    navLabelEn: "Preflight & Troubleshooting",
    summaryZh:
      "在拉起大模型服务前校验 SM 架构、TP/EP 量化分组对齐、KV 精度与消费级多卡 NCCL 常见报错。",
    summaryEn:
      "Validate SM capability, TP/EP quantization alignment, KV dtype support, and common consumer multi-GPU NCCL errors.",
    keywords: [
      "preflight",
      "troubleshoot",
      "205",
      "CUDA_ERROR_MAP_FAILED",
      "NCCL_P2P_DISABLE",
      "NCCL_CUMEM_ENABLE",
      "shm",
      "dev/shm",
      "rust",
    ],
    bodyZh: [
      "消费级 PCIe 多卡运行 --attn-dp-size 2 创建 2 卡 NCCL 子通信域时，可能触发 CUDA error 205 (CUDA_ERROR_MAP_FAILED)。请保持自动拓扑开启（默认），或手动注入 NCCL_P2P_DISABLE=1 与 NCCL_CUMEM_ENABLE=0。",
      "Docker 启动务必保留 --ipc=host 与 --ulimit memlock=-1：前者保证多卡 NCCL/共享内存与 --Tsukinokan-Sglang-shm-req-broadcast 正常通信，后者避免锁页内存（如 PLE offload / HiCache L2）分配失败。",
      "若容器使用 :sm86-slim 或 :v100，缓存卷挂载路径为 /cache；使用全量 :dev 或 :latest 时缓存卷挂载路径为 /root/.cache。",
    ],
    bodyEn: [
      "Consumer PCIe multi-GPU setups running --attn-dp-size 2 can hit CUDA error 205 (CUDA_ERROR_MAP_FAILED). Keep auto-topology enabled (default) or set NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0.",
      "Always include --ipc=host and --ulimit memlock=-1 with docker run to support NCCL/SHM IPC and pinned host memory (PLE offload / HiCache L2).",
      "Mount your persistent cache volume at /cache for :sm86-slim and :v100, and at /root/.cache for :dev and :latest.",
    ],
    codes: [
      {
        titleZh: "运行自检与健康探测",
        titleEn: "Run preflight check & health probe",
        codeZh: [
          "# 模拟 SM86 校验 TP/EP 与 fp8_e4m3 KV 支持",
          "python3 scripts/preflight_check.py --simulate-sm 86 --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3",
          "",
          "# 验证服务已监听",
          "curl http://127.0.0.1:19080/v1/models",
        ].join("\n"),
        codeEn: [
          "# Simulate SM86 check for TP/EP and fp8_e4m3 KV cache",
          "python3 scripts/preflight_check.py --simulate-sm 86 --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3",
          "",
          "# Probe the OpenAI-compatible API",
          "curl http://127.0.0.1:19080/v1/models",
        ].join("\n"),
      },
    ],
  },

  // 2. CLI & Features
  {
    id: "cli-flags-all",
    category: "cli-and-features",
    titleZh: "全部自定义指令与特性总览",
    titleEn: "Complete Custom CLI Flags Reference",
    navLabelZh: "全部自定义参数",
    navLabelEn: "All Custom Flags",
    summaryZh:
      "汇总 dev 分支 18 个 + v100 分支专用 1 个 --Tsukinokan-Sglang-* 参数（全部默认关闭/保持上游行为），支持按分类、适用入口与关键字即时筛选复制。",
    summaryEn:
      "Filterable reference for all 18 dev flags plus the v100-only flag (all opt-in with upstream defaults), with one-click flag copy.",
    keywords: [
      "Tsukinokan-Sglang",
      "flags",
      "cli",
      "arguments",
      "options",
      "sse",
      "sm8x",
      "hicache",
      "shm",
      "radix",
      "lpm",
      "compact",
      "v100-py-compat",
    ],
    calloutZh:
      "所有 --Tsukinokan-Sglang-* 参数均默认关闭（或 0 / null），未显式传入时 100% 保持上游 SGLang 行为；如需交互组合命令请点击右上角「在启动计算器中打开」。",
    calloutEn:
      "Every --Tsukinokan-Sglang-* flag defaults to OFF (or 0 / null) to preserve upstream SGLang behavior. Open the Launch Calculator to compose commands visually.",
    bodyZh: [
      "下表按分支与代码真实定义自动生成，标注了每个参数的适用入口（仅 Rust / 通用）、支持分支、默认值与旧别名。",
    ],
    bodyEn: [
      "Generated directly from the verified branch flag catalog, showing frontend scope, supported branches, defaults, and legacy aliases.",
    ],
    widgets: ["flags-all"],
    launcherPreset: { branch: "dev" },
  },
  {
    id: "modified-defaults",
    category: "cli-and-features",
    titleZh: "相比上游修改的默认行为",
    titleEn: "Modified Default Behaviors vs Upstream",
    navLabelZh: "默认行为改动",
    navLabelEn: "Modified Defaults",
    summaryZh:
      "逐项列出未传任何自定义参数时，Tsukinokan-Sglang 与上游 SGLang 的全部自动策略差异及退出开关。",
    summaryEn:
      "Exact list of automatic behaviors that differ from upstream SGLang without extra flags, plus how to disable each one.",
    keywords: [
      "defaults",
      "tsukinokan_topology",
      "cuda_graph_config",
      "nemotron_shortcut_hook",
      "ple-offload-embedding",
      "marlin",
      "gemma4",
      "qwen4",
    ],
    bodyZh: [
      "以下 4 项是代码层面实际启用的默认策略（可通过对应环境变量或 CLI 参数回退至上游行为）：",
    ],
    bodyEn: [
      "These 4 policies are active by default in code and can each be overridden with the documented env var or CLI flag:",
    ],
    bulletsZh: [
      "拓扑自适应（tsukinokan_topology.py，设 TSUKINOKAN_AUTO_TOPOLOGY=0 关闭）：自动重排 CUDA_VISIBLE_DEVICES；单机多卡设 NCCL_IB_DISABLE=1、NCCL_SHM_DISABLE=0；跨 NUMA 设 NCCL_MIN_NCHANNELS=4；NVLink 设 NCCL_P2P_LEVEL=NVL（2×2 NVLink 同 NUMA 跨岛 TP>2 留空）；纯 PCIe + --attn-dp-size > 1 设 NCCL_P2P_DISABLE=1、NCCL_CUMEM_ENABLE=0；TP 超出 NVLink 岛或纯 PCIe TP>2 时关闭 CustomAllReduce（除非开启 sm8x-p2p-allreduce 且 TP∈{2,4}）。",
      "Prefill CUDA Graph 显存分层（cuda_graph_config.py，设 SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1 覆盖）：<= 16.5 GiB 关闭；None 或 <= 26.5 GiB 使用轻量 4 档 [32, 128, 256, 512]；<= 49.0 GiB 使用中档 6 档 [32, 64, 128, 256, 512, 1024]；> 49.0 GiB 使用完整上游档位（Decode Graph 始终保留）。",
      "Mistral 5 自动选 Marlin（nemotron_shortcut_hook.py）：CUDA 80 <= device_sm < 100 时，Mistral 5（mistral5_mx）自动选择 marlin 及 speculative_moe_runner_backend=marlin，避免默认命中 flashinfer_cutedsl（SM100+）。",
      "PLE Offload 默认差异：Qwen4（model_overrides/qwen4_exp.py）在 CUDA+BF16 下默认开启 --ple-offload-embedding；Gemma 4（model_overrides/gemma4.py）保持默认关闭（按需手动开启）。",
    ],
    bulletsEn: [
      "Auto-topology (tsukinokan_topology.py; disable with TSUKINOKAN_AUTO_TOPOLOGY=0): reorders CUDA_VISIBLE_DEVICES; sets NCCL_IB_DISABLE=1 and NCCL_SHM_DISABLE=0 on single-node multi-GPU; NCCL_MIN_NCHANNELS=4 across NUMA; NCCL_P2P_LEVEL=NVL on NVLink (unset on same-NUMA cross-island TP>2); NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0 on PCIe-only --attn-dp-size > 1; disables CustomAllReduce when TP exceeds NVLink island or PCIe TP>2 (unless sm8x-p2p-allreduce with TP in {2,4}).",
      "Prefill CUDA Graph VRAM tiers (cuda_graph_config.py; override with SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1): <= 16.5 GiB off; None or <= 26.5 GiB light [32,128,256,512]; <= 49.0 GiB medium [32,64,128,256,512,1024]; > 49.0 GiB full upstream (Decode graph always kept).",
      "Mistral 5 auto-Marlin (nemotron_shortcut_hook.py): on CUDA 80 <= device_sm < 100, mistral5_mx auto-selects marlin (and speculative_moe_runner_backend=marlin) instead of SM100+ flashinfer_cutedsl.",
      "PLE offload defaults: Qwen4 (qwen4_exp.py) defaults --ple-offload-embedding ON on CUDA+BF16; Gemma 4 (gemma4.py) keeps it opt-in (default OFF).",
    ],
  },
  {
    id: "rust-http-frontend",
    category: "cli-and-features",
    titleZh: "Rust HTTP 入口与仅 Rust 可用参数",
    titleEn: "Rust HTTP Frontend & Rust-Only Flags",
    navLabelZh: "Rust HTTP 入口",
    navLabelEn: "Rust HTTP Frontend",
    summaryZh:
      "区分 dev / sm86-slim / main 的 SGLANG_RUST_SERVER=1 与 v100 默认常开 Rust 入口，并汇总仅 Rust 生效的参数。",
    summaryEn:
      "How to enable the Rust HTTP frontend across branches and which flags require it.",
    keywords: [
      "rust",
      "SGLANG_RUST_SERVER",
      "sse",
      "keepalive",
      "web_search",
      "grpc-port",
      "ssl-port",
      "skip-tokenizer-init",
      "workers",
    ],
    calloutZh:
      "重要差异：dev / sm86-slim / main 中 SGLANG_RUST_SERVER 默认为 False，需显式传入 -e SGLANG_RUST_SERVER=1；v100 分支已完成强制全栈 Rust 化迁移，SGLANG_RUST_SERVER 等 5 个旧环境变量已写入 REMOVED_ENVS（设置即报错阻断启动），--Tsukinokan-Sglang-rust-server-auto-workers 亦不可用（内置 E5 自适应）。",
    calloutEn:
      "Important: dev / sm86-slim / main default SGLANG_RUST_SERVER to False (pass -e SGLANG_RUST_SERVER=1); v100 completed mandatory always-on Rust migration — SGLANG_RUST_SERVER and 4 other Rust toggle env vars live in REMOVED_ENVS (setting them aborts startup), and --Tsukinokan-Sglang-rust-server-auto-workers is unavailable (built-in E5 auto-sizing).",
    bodyZh: [
      "Python 侧 SSE 心跳补丁已移除；流式保活、web_search 静默忽略、cgroup 多核线程池伸缩以及上游的 gRPC / 独立 TLS 端口均只在 Rust HTTP 入口生效。",
      "直接返回 SSE 流而不阻塞等待 first_chunk，显著改善高并发与长上下文排队下的首包响应和 CPU 占用。",
    ],
    bodyEn: [
      "Python-side SSE keepalive hooks have been removed. Stream heartbeats, web_search tolerance, cgroup worker sizing, gRPC, and separate TLS listeners all live in the Rust frontend.",
      "The Rust frontend flushes SSE responses immediately without blocking on first_chunk.",
    ],
    widgets: ["flags-rust-only", "v100-removed-envs"],
    codes: [
      {
        titleZh: "dev / sm86-slim 开启 Rust HTTP 与 SSE 保活",
        titleEn: "Enable Rust HTTP + SSE keepalive on dev / sm86-slim",
        codeZh: [
          "SGLANG_RUST_SERVER=1 \\",
          "python3 -m sglang.launch_server \\",
          "  --model-path /models/<your-model> \\",
          "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
          "  --Tsukinokan-Sglang-ignore-unsupported-web-tools \\",
          "  --Tsukinokan-Sglang-rust-server-auto-workers",
        ].join("\n"),
        codeEn: [
          "SGLANG_RUST_SERVER=1 \\",
          "python3 -m sglang.launch_server \\",
          "  --model-path /models/<your-model> \\",
          "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
          "  --Tsukinokan-Sglang-ignore-unsupported-web-tools \\",
          "  --Tsukinokan-Sglang-rust-server-auto-workers",
        ].join("\n"),
      },
    ],
    launcherPreset: {
      branch: "dev",
      rustHttpEnabled: true,
      flags: {
        sseKeepaliveSec: 20,
        ignoreWebTools: true,
        rustAutoWorkers: true,
        rustHttpWorkers: 0,
        sm8xMuseFused: false,
        sm8xVerifyMqa: false,
        sm8xTritonMqaLogits: false,
        sm8xP2pAllreduce: false,
        sm8xP2pAllreduceI8: false,
        hicacheLoadBackRetry: 0,
        hicacheDrainTimeoutMs: 0,
        hicacheKvOnly: false,
        hicacheL3RetryAdmission: false,
        compactCgBuffers: false,
        lpmMatchCache: false,
        shmReqBroadcast: false,
        radixParallelThreads: 0,
        specAdaptiveMaxBs: 0,
        v100PyCompat: false,
      },
    },
  },

  // 3. Architecture & Optimizations
  {
    id: "sm8x-kernels",
    category: "architecture",
    titleZh: "SM80 / SM86 通用算子与内核优化",
    titleEn: "Universal SM80 / SM86 Operator & Kernel Optimizations",
    navLabelZh: "SM80/SM86 通用算子",
    navLabelEn: "SM80/SM86 Kernels",
    summaryZh:
      "面向 Ampere 及更早显卡的共享 FP8 软件编解码、Marlin MXFP4、融合 Split-KV QSA 与 3 个可选 SM8x 内核开关。",
    summaryEn:
      "Shared software FP8 codec, Marlin MXFP4, fused Split-KV QSA, and 3 opt-in SM80/SM86 kernel flags.",
    keywords: [
      "sm80",
      "sm86",
      "fp8",
      "e4m3fn",
      "marlin",
      "mxfp4",
      "qsa",
      "muse-fused",
      "verify-mqa",
      "triton-mqa-logits",
    ],
    bodyZh: [
      "共享 FP8 E4M3FN 软件编解码（python/sglang/kernels/ops/quantization/fp8_e4m3fn_sw.py）：在缺乏硬件 fp8e4nv 的 < SM89 显卡上复用于 QSA 与 Sparse MQA，完成位级 IEEE 754 E4M3FN ↔ fp32/bf16 RN-even 编解码。",
      "融合 Split-KV QSA Paged Decode：跳过逐层 compact_kv HBM 拷贝，单层微基准从 0.22–0.24 ms 降至 0.047–0.056 ms（3.96×–4.87×），解锁 --kv-cache-dtype fp8_e4m3。",
      "3 个默认关闭的可选内核开关：--Tsukinokan-Sglang-sm8x-muse-fused（Muse Glimmer 融合 sandwich-norm / QK-norm+RoPE+V-copy）、--Tsukinokan-Sglang-sm8x-verify-mqa（单发射 8-warp 验证 MQA/GQA，avg_prefix <= 256）、--Tsukinokan-Sglang-sm8x-triton-mqa-logits（融合 packed/paged Triton FP8 MQA logits，替代 < SM90 纯 PyTorch 索引回退）。",
    ],
    bodyEn: [
      "Shared FP8 E4M3FN codec (fp8_e4m3fn_sw.py): reused by QSA and Sparse MQA modules on < SM89 GPUs lacking hardware fp8e4nv.",
      "Fused Split-KV QSA Paged Decode eliminates per-layer compact_kv HBM copies (0.047–0.056 ms/layer, 3.96x–4.87x speedup) and unlocks --kv-cache-dtype fp8_e4m3.",
      "3 opt-in kernel flags (default OFF): sm8x-muse-fused, sm8x-verify-mqa (single-launch 8-warp cooperative verify), and sm8x-triton-mqa-logits (fused packed/paged FP8 MQA logits).",
    ],
  },
  {
    id: "topology-p2p",
    category: "architecture",
    titleZh: "多卡拓扑自适应与 SM8x P2P AllReduce",
    titleEn: "Topology Auto-Tuning & SM8x P2P AllReduce",
    navLabelZh: "拓扑与 P2P 通信",
    navLabelEn: "Topology & P2P",
    summaryZh:
      "覆盖单卡、PCIe 同/跨 NUMA、2×2 NVLink 混合与全互联 NVLink 的自动 NCCL 策略及可选 GPU P2P AllReduce。",
    summaryEn:
      "Automatic NCCL policies across single-GPU, PCIe, 2x2 NVLink, and full-NVLink rigs plus opt-in P2P AllReduce.",
    keywords: [
      "topology",
      "nvlink",
      "pcie",
      "numa",
      "nccl",
      "allreduce",
      "p2p",
      "int8",
      "rhd",
      "2x2",
    ],
    bodyZh: [
      "启动时 tsukinokan_topology.py 会解析 nvidia-smi topo -m，在不影响全互联 NVLink（full_nvlink=True）性能的前提下，针对纯 PCIe、跨 NUMA 与 2×2 混合 NVLink 自动注入安全且合理的 NCCL 环境变量。",
      "--Tsukinokan-Sglang-sm8x-p2p-allreduce（默认关闭）支持 TP=2 PCIe 对、TP=4 混合 2×2 NVLink 分层与 TP=4 纯 PCIe 错峰 1-shot/RHD AllReduce（CUDA Graph 安全，带 256B 启动自检）。",
      "叠加 --Tsukinokan-Sglang-sm8x-p2p-allreduce-i8 可开启有损按行对称 INT8 压缩以压低 PCIe 等待；由于属于有损压缩，建议上线前用实际业务提示词回归对比精度。",
    ],
    bodyEn: [
      "tsukinokan_topology.py inspects nvidia-smi topo -m at launch and tunes NCCL safely for PCIe, cross-NUMA, and 2x2 NVLink topologies.",
      "--Tsukinokan-Sglang-sm8x-p2p-allreduce (opt-in) supports TP=2 PCIe pairs, TP=4 2x2 NVLink hierarchical, and TP=4 pure-PCIe staggered 1-shot/RHD with CUDA Graph safety and a 256B self-test.",
      "Adding --Tsukinokan-Sglang-sm8x-p2p-allreduce-i8 turns on lossy per-row symmetric INT8 compression to reduce PCIe wait time; validate accuracy before production use.",
    ],
    launcherPreset: {
      gpu: "rtx3090_24g",
      branch: "sm86-slim",
      topology: "nvlink_2x2_same_numa",
      gpuCount: 4,
      tp: 2,
      attnDp: 2,
      ep: 4,
    },
  },
  {
    id: "tsuki-l3-hicache",
    category: "architecture",
    titleZh: "纯 Rust tsuki_l3 存储引擎与 HiCache 稳定性",
    titleEn: "Pure Rust tsuki_l3 & HiCache Stability",
    navLabelZh: "tsuki_l3 与 HiCache",
    navLabelEn: "tsuki_l3 & HiCache",
    summaryZh:
      "目录级硬配额 max_gb、预分配 Segment、O_DIRECT、S3-FIFO 原地淘汰与 4 个 HiCache 稳定性防丢开关。",
    summaryEn:
      "Hard directory quota, pre-allocated segments, O_DIRECT, S3-FIFO eviction, and 4 HiCache stability switches.",
    keywords: [
      "tsuki_l3",
      "hicache",
      "l3",
      "o_direct",
      "s3fifo",
      "blake3",
      "max_gb",
      "write_back",
      "load_back",
    ],
    calloutZh:
      "tsuki_l3 目前在 dev / sm86-slim 镜像中预编译提供（rust/sglang-tsuki-l3）；使用 --hicache-storage-backend tsuki_l3 即可启用，并搭配 4 个默认关闭的防丢/防空转开关按需加固。",
    calloutEn:
      "tsuki_l3 ships prebuilt in :dev and :sm86-slim images (rust/sglang-tsuki-l3). Enable via --hicache-storage-backend tsuki_l3 alongside the 4 opt-in stability flags.",
    bodyZh: [
      "tsuki_l3 通过独立预分配大文件 Segment 与 64 分片内存索引，将目录配额与整盘 statvfs 百分比彻底解耦，避免 L3 溢出误伤宿主机其它服务。",
      "支持可选校验 16 B keyed BLAKE3 payload_mac，损坏槽位自动降级为缓存未命中（miss）而不会污染推理输出；每隔 snapshot_interval_writes 次写入原子持久化 index.snap 实现秒级重启恢复。",
    ],
    bodyEn: [
      "tsuki_l3 decouples directory quotas from filesystem statvfs percentages using pre-allocated segments and a 64-shard index.",
      "Optional 16-byte keyed BLAKE3 payload_mac checks safely degrade corrupt slots to misses, and index.snap persists atomically for fast restarts.",
    ],
    widgets: ["tsuki-l3-kv"],
    codes: [
      {
        titleZh: "启用 tsuki_l3 + 稳定性防丢开关示例",
        titleEn: "Enable tsuki_l3 with stability flags",
        codeZh: [
          "--enable-hierarchical-cache \\",
          "  --hicache-size 10 \\",
          "  --hicache-storage-backend tsuki_l3 \\",
          "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/nvme/tsuki_l3\",\"max_gb\":200,\"o_direct\":true,\"eviction\":\"s3fifo\"}' \\",
          "  --Tsukinokan-Sglang-hicache-load-back-retry-limit 4 \\",
          "  --Tsukinokan-Sglang-hicache-write-back-drain-timeout-ms 500 \\",
          "  --Tsukinokan-Sglang-hicache-write-back-kv-only-fallback \\",
          "  --Tsukinokan-Sglang-hicache-l3-prefetch-retry-on-admission",
        ].join("\n"),
        codeEn: [
          "--enable-hierarchical-cache \\",
          "  --hicache-size 10 \\",
          "  --hicache-storage-backend tsuki_l3 \\",
          "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/nvme/tsuki_l3\",\"max_gb\":200,\"o_direct\":true,\"eviction\":\"s3fifo\"}' \\",
          "  --Tsukinokan-Sglang-hicache-load-back-retry-limit 4 \\",
          "  --Tsukinokan-Sglang-hicache-write-back-drain-timeout-ms 500 \\",
          "  --Tsukinokan-Sglang-hicache-write-back-kv-only-fallback \\",
          "  --Tsukinokan-Sglang-hicache-l3-prefetch-retry-on-admission",
        ].join("\n"),
      },
    ],
    launcherPreset: {
      branch: "dev",
      hiCacheEnabled: true,
      hiCacheSizeGb: 10,
      l3Backend: "tsuki_l3",
      l3RootDir: "/nvme/tsuki_l3",
      l3MaxGb: 200,
    },
  },
  {
    id: "prefill-cuda-graph",
    category: "architecture",
    titleZh: "Prefill CUDA Graph 显存自适应策略",
    titleEn: "Prefill CUDA Graph VRAM Policy",
    navLabelZh: "Prefill CUDA Graph",
    navLabelEn: "Prefill CUDA Graph",
    summaryZh:
      "按每卡显存自动选择 Prefill 图捕获档位，同时完整保留 Decode CUDA Graph 加速。",
    summaryEn:
      "Automatically tiers Prefill CUDA Graph capture buckets by per-GPU VRAM while keeping Decode CUDA Graph active.",
    keywords: ["prefill", "cuda graph", "breakable", "vram", "compact-cg-buffers"],
    bodyZh: [
      "cuda_graph_config.py 的 default_prefill_phase_config() 会依据检测到的单卡显存自动选择档位：",
      "可以通过环境变量 SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1、--disable-prefill-cuda-graph 或 --cuda-graph-bs-prefill 覆盖自动选择；切勿使用 --disable-cuda-graph（会连带关闭 Decode 图）。",
    ],
    bodyEn: [
      "default_prefill_phase_config() in cuda_graph_config.py selects a tier automatically from per-GPU VRAM:",
      "Override via SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1, --disable-prefill-cuda-graph, or --cuda-graph-bs-prefill. Never use --disable-cuda-graph (disables Decode graphs too).",
    ],
    bulletsZh: [
      "<= 16.5 GiB（如 V100 16G）：disabled（0 MB，避免 OOM）。",
      "未检测到显存（None）或 <= 26.5 GiB（如 RTX 3080 20G / 3090 / 4090）：breakable 轻量 4 档 [32, 128, 256, 512]。",
      "<= 49.0 GiB（如 V100 32G / A100 40G / L40S）：breakable 中档 6 档 [32, 64, 128, 256, 512, 1024]。",
      "> 49.0 GiB（如 A100 80G / H100）：完整上游 breakable 档位。",
    ],
    bulletsEn: [
      "<= 16.5 GiB (e.g. V100 16G): disabled (0 MB, avoids OOM).",
      "None or <= 26.5 GiB (e.g. RTX 3080 20G / 3090 / 4090): breakable light [32, 128, 256, 512].",
      "<= 49.0 GiB (e.g. V100 32G / A100 40G / L40S): breakable medium [32, 64, 128, 256, 512, 1024].",
      "> 49.0 GiB (e.g. A100 80G / H100): full upstream breakable buckets.",
    ],
  },
  {
    id: "mtp-adaptive",
    category: "architecture",
    titleZh: "MTP (NEXTN) 取舍与自适应并发阈值",
    titleEn: "MTP (NEXTN) & Adaptive Threshold",
    navLabelZh: "MTP 自适应阈值",
    navLabelEn: "MTP Adaptive",
    summaryZh:
      "在低并发加速单路生成、在高并发自动跳过 draft 保护总吞吐。",
    summaryEn:
      "Accelerate low-concurrency streams and automatically skip drafting under high load.",
    keywords: ["mtp", "nextn", "speculative", "adaptive", "max-bs"],
    bodyZh: [
      "单路（C1）开启 NEXTN MTP (steps=3) 可大幅提升单流输出速度，但在 c=8/16 等高并发场景下 verify 开销会拉低总吞吐。",
      "使用规范参数 --Tsukinokan-Sglang-speculative-adaptive-max-bs N（旧名 --speculative-adaptive-max-bs 仍兼容）：batch_size < N 时走 NEXTN draft，>= N 时退化为 0 步跳过 draft（MTP 权重仍常驻显存）。SM86 推荐设为 5。",
    ],
    bodyEn: [
      "NEXTN MTP (steps=3) speeds up single-stream decode, while draft verification reduces aggregate throughput at c=8/16.",
      "Use --Tsukinokan-Sglang-speculative-adaptive-max-bs N (legacy alias --speculative-adaptive-max-bs): drafts when batch_size < N and skips when >= N (weights stay resident). N=5 is recommended on SM86.",
    ],
    codes: [
      {
        titleZh: "自适应 MTP 示例",
        titleEn: "Adaptive MTP example",
        codeZh:
          "--speculative-algorithm NEXTN --Tsukinokan-Sglang-speculative-adaptive-max-bs 5",
        codeEn:
          "--speculative-algorithm NEXTN --Tsukinokan-Sglang-speculative-adaptive-max-bs 5",
      },
    ],
  },

  // 4. Model Deployment Guides
  {
    id: "model-mistral5",
    category: "model-guides",
    titleZh: "Mistral 5 / DSA 部署指南（SM80/SM86）",
    titleEn: "Mistral 5 / DSA Deployment Guide (SM80/SM86)",
    navLabelZh: "Mistral 5 / DSA",
    navLabelEn: "Mistral 5 / DSA",
    summaryZh:
      "无需手动切换后端：SM80–SM99 自动选用 marlin，配合软件 FP8 E4M3FN 索引与可选 Triton MQA logits 内核。",
    summaryEn:
      "Automatic Marlin selection on SM80–SM99, software FP8 E4M3FN indexing, and optional fused Triton MQA logits.",
    keywords: [
      "mistral",
      "mistral5",
      "nemochonk",
      "dsa",
      "marlin",
      "mxfp4",
      "triton-mqa-logits",
    ],
    bodyZh: [
      "nemotron_shortcut_hook.py 已在 CUDA 80 <= device_sm < 100 时为 mistral5_mx 自动选择 marlin（及 speculative_moe_runner_backend=marlin），避免默认尝试 SM100+ flashinfer_cutedsl 启动报错。",
      "sparse_mqa_indexer.py 与 triton_sparse_mqa.py 在 < SM89 复用共享 fp8_e4m3fn_sw.py，并跳过 < SM90 的 32 头冗余填充。",
      "长上下文 prefill 如需进一步替代纯 PyTorch MQA logits 回退，可按需开启 --Tsukinokan-Sglang-sm8x-triton-mqa-logits（建议在 3090 实机对比延迟与精度）。",
    ],
    bodyEn: [
      "nemotron_shortcut_hook.py auto-selects marlin on CUDA 80 <= device_sm < 100 for mistral5_mx so launch no longer hits SM100+ flashinfer_cutedsl errors.",
      "sparse_mqa_indexer.py and triton_sparse_mqa.py reuse fp8_e4m3fn_sw.py on < SM89 and skip 32-head padding on < SM90.",
      "Opt into --Tsukinokan-Sglang-sm8x-triton-mqa-logits to replace the < SM90 PyTorch MQA logits fallback (benchmark on your hardware).",
    ],
    codes: [
      {
        titleZh: "Mistral 5 / SM86 推荐启动参数",
        titleEn: "Mistral 5 / SM86 launch example",
        codeZh: [
          "docker run --gpus all --ipc=host --ulimit memlock=-1 \\",
          "  -e SGLANG_RUST_SERVER=1 \\",
          "  -p 127.0.0.1:19080:19080 \\",
          "  -v ./cache/sglang:/cache \\",
          "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:sm86-slim \\",
          "  python3 -m sglang.launch_server \\",
          "    --model-path mistralai/NemoChonk-Nano-95B-A7B-Preview \\",
          "    --tp 4 --ep 4 \\",
          "    --attention-backend triton \\",
          "    --Tsukinokan-Sglang-sm8x-triton-mqa-logits \\",
          "    --host 0.0.0.0 --port 19080",
        ].join("\n"),
        codeEn: [
          "docker run --gpus all --ipc=host --ulimit memlock=-1 \\",
          "  -e SGLANG_RUST_SERVER=1 \\",
          "  -p 127.0.0.1:19080:19080 \\",
          "  -v ./cache/sglang:/cache \\",
          "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:sm86-slim \\",
          "  python3 -m sglang.launch_server \\",
          "    --model-path mistralai/NemoChonk-Nano-95B-A7B-Preview \\",
          "    --tp 4 --ep 4 \\",
          "    --attention-backend triton \\",
          "    --Tsukinokan-Sglang-sm8x-triton-mqa-logits \\",
          "    --host 0.0.0.0 --port 19080",
        ].join("\n"),
      },
    ],
    launcherPreset: {
      gpu: "rtx3090_24g",
      branch: "sm86-slim",
      modelPreset: "mistral5",
      modelPath: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
      tp: 4,
      ep: 4,
      attentionBackend: "triton",
    },
  },
  {
    id: "model-qwen4",
    category: "model-guides",
    titleZh: "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 部署指南",
    titleEn: "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE Guide",
    navLabelZh: "Qwen4-35B-A3B",
    navLabelEn: "Qwen4-35B-A3B",
    summaryZh:
      "为什么必须开启 --tp 4 --ep 4、默认 FP8 PLE 卸载以及 4×RTX 3080 20GB 实测吞吐基准。",
    summaryEn:
      "Why --tp 4 --ep 4 is mandatory, default FP8 PLE offload, and 4x RTX 3080 20GB benchmarks.",
    keywords: ["qwen4", "autoround", "fp8ple", "tp4", "ep4", "benchmark", "512"],
    calloutZh:
      "强制约束：单个 MoE 专家的 moe_intermediate_size = 512，AutoRound group_size = 128。纯 --tp 4 会将专家切为 512 / 4 = 128，恰好撞上单组边界导致 Marlin INT4 down_proj 反量化损坏并输出乱码；请务必同时开启 --ep 4。",
    calloutEn:
      "Mandatory: moe_intermediate_size = 512 and AutoRound group_size = 128. Pure --tp 4 shards experts to 128 == group_size, corrupting Marlin INT4 down_proj dequantization. Always add --ep 4.",
    bodyZh: [
      "Qwen4 模型配置在 CUDA+BF16 下默认开启 --ple-offload-embedding，将约 20 GB FP8 PLE 权重卸载至锁页主机内存，显著缓解 20–24 GB 显卡显存压力。",
      "以下为 4×RTX 3080 20GB 上的历史实测对比基准（HiCache 行使用当时 file L3 基线）：",
    ],
    bodyEn: [
      "Qwen4 defaults --ple-offload-embedding ON for CUDA+BF16, placing ~20 GB of FP8 PLE weights in pinned host RAM to relieve 20–24 GB GPU VRAM.",
      "Reference throughput numbers measured on 4x RTX 3080 20GB (HiCache rows use the historical file L3 baseline):",
    ],
    widgets: ["qwen4-benchmarks"],
    link: {
      labelZh: "前往 Hugging Face 下载模型",
      labelEn: "Download on Hugging Face",
      href: "https://huggingface.co/TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
    },
    codes: [
      {
        titleZh: "Qwen4 TP=4 + EP=4 + FP8 KV + tsuki_l3",
        titleEn: "Qwen4 TP=4 + EP=4 + FP8 KV + tsuki_l3",
        codeZh: [
          "SGLANG_RUST_SERVER=1 \\",
          "python3 -m sglang.launch_server \\",
          "  --model-path TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
          "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
          "  --enable-hierarchical-cache --hicache-size 10 --hicache-storage-backend tsuki_l3 \\",
          "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/nvme/tsuki_l3\",\"max_gb\":200}' \\",
          "  --host 0.0.0.0 --port 19080",
        ].join("\n"),
        codeEn: [
          "SGLANG_RUST_SERVER=1 \\",
          "python3 -m sglang.launch_server \\",
          "  --model-path TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
          "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
          "  --enable-hierarchical-cache --hicache-size 10 --hicache-storage-backend tsuki_l3 \\",
          "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/nvme/tsuki_l3\",\"max_gb\":200}' \\",
          "  --host 0.0.0.0 --port 19080",
        ].join("\n"),
      },
    ],
    launcherPreset: {
      gpu: "rtx3080_20g",
      branch: "dev",
      modelPreset: "qwen4",
      modelPath: "TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
      tp: 4,
      ep: 4,
      kvCacheDtype: "fp8_e4m3",
    },
  },
  {
    id: "model-gemma4",
    category: "model-guides",
    titleZh: "Gemma 4 部署说明",
    titleEn: "Gemma 4 Deployment Notes",
    navLabelZh: "Gemma 4",
    navLabelEn: "Gemma 4",
    summaryZh: "注意 Gemma 4 与 Qwen4 的默认 PLE offload 行为差异。",
    summaryEn: "Key default PLE offload difference between Gemma 4 and Qwen4.",
    keywords: ["gemma4", "gemma", "ple", "offload"],
    bodyZh: [
      "根据 model_overrides/gemma4.py，Gemma 4 保持 --ple-offload-embedding 默认关闭（opt-in），而 Qwen4 默认开启。",
      "如果在 20–24 GB 显存多卡上运行较大规模 Gemma 4 变体遇到显存吃紧，请显式传入 --ple-offload-embedding 或启用 HiCache 缓解 KV 压力。",
    ],
    bodyEn: [
      "Per model_overrides/gemma4.py, Gemma 4 keeps --ple-offload-embedding opt-in (default OFF), unlike Qwen4.",
      "If VRAM is tight on 20–24 GB GPUs, explicitly pass --ple-offload-embedding or enable HiCache.",
    ],
    launcherPreset: {
      branch: "dev",
      modelPreset: "gemma4",
      modelPath: "/models/gemma-4",
    },
  },
  {
    id: "model-muse-glimmer",
    category: "model-guides",
    titleZh: "Muse Glimmer 部署指南",
    titleEn: "Muse Glimmer Deployment Guide",
    navLabelZh: "Muse Glimmer",
    navLabelEn: "Muse Glimmer",
    summaryZh: "可选 SM80/SM86 融合 sandwich-norm / QK-norm+RoPE+V-copy 与 TP=2 P2P AllReduce 加速。",
    summaryEn: "Opt-in SM80/SM86 fused sandwich-norm / QK-norm+RoPE+V-copy and TP=2 P2P AllReduce.",
    keywords: ["muse", "glimmer", "sm8x-muse-fused", "sandwich-norm", "p2p-allreduce"],
    bodyZh: [
      "在 SM80/SM86（RTX 3080/3090、A100）上部署 Muse Glimmer 时，可按需开启 --Tsukinokan-Sglang-sm8x-muse-fused，将 sandwich-norm 与 QK-norm+RoPE+V-copy (D=128) 融合并预绑定连续 Q/K/V/Gate 存储。",
      "若在 TP=2 PCIe 对上运行，可进一步叠加 --Tsukinokan-Sglang-sm8x-p2p-allreduce 加速跨卡归约。",
    ],
    bodyEn: [
      "On SM80/SM86 GPUs, opt into --Tsukinokan-Sglang-sm8x-muse-fused to fuse sandwich-norm and QK-norm+RoPE+V-copy (D=128).",
      "For TP=2 PCIe pairs, you can also enable --Tsukinokan-Sglang-sm8x-p2p-allreduce.",
    ],
    launcherPreset: {
      gpu: "rtx3090_24g",
      branch: "sm86-slim",
      modelPreset: "muse_glimmer",
      modelPath: "/models/Muse-Glimmer",
    },
  },
  {
    id: "model-v100-sm70",
    category: "model-guides",
    titleZh: "Tesla V100 (SM70) 专用部署指南",
    titleEn: "Tesla V100 (SM70) Dedicated Guide",
    navLabelZh: "V100 (SM70)",
    navLabelEn: "V100 (SM70)",
    summaryZh:
      "已强制全栈 Rust 化迁移：必须使用 v100 分支（CUDA 12.8.1 JIT + PyTorch cu126），5 个旧 Rust 开关 env 已移除且传入即阻断启动。",
    summaryEn:
      "Mandatory always-on Rust migration: requires v100 (CUDA 12.8.1 JIT + PyTorch cu126); 5 legacy Rust env toggles are removed and abort startup if set.",
    keywords: ["v100", "sm70", "volta", "cu126", "12.8", "v100-py-compat", "weight-loader", "REMOVED_ENVS", "SGLANG_RUST_SERVER"],
    calloutZh:
      "强约束（v100/environ.py）：1）禁止混用 CUDA 13.x / cu128+ wheel，必须使用 PyTorch cu126（2.14.1+cu126）+ CUDA 12.8.1 JIT；2）v100 已强制全栈 Rust 化，下方 REMOVED_ENVS 中的 SGLANG_RUST_SERVER 等 5 个旧 env 不可用（设置后 validate_removed_options 会直接报错终止启动），CLI 参数 --Tsukinokan-Sglang-rust-server-auto-workers 亦不可用。",
    calloutEn:
      "Hard constraints (v100/environ.py): (1) Do not install cu128+/cu13x wheels — use PyTorch cu126 (2.14.1+cu126) + CUDA 12.8.1 JIT; (2) v100 enforces always-on Rust — setting SGLANG_RUST_SERVER or the other 4 REMOVED_ENVS entries below aborts startup via validate_removed_options, and --Tsukinokan-Sglang-rust-server-auto-workers is unavailable.",
    bodyZh: [
      "v100 镜像挂载缓存目录为 /cache，默认内置 6 个 Rust 扩展（相比 dev 额外包含 sglang-weight-loader 以压缩加载期显存峰值），且默认强制开启 Rust HTTP / Rust TreeCore / 原生多模态 / 原生音频。",
      "默认使用 --dtype float16 --kv-cache-dtype float16 --attention-backend triton；如需在 V100 上进行 SFT/LoRA 微调或关闭 Rust 省显存组件，可显式传入 --Tsukinokan-Sglang-v100-py-compat。",
    ],
    bodyEn: [
      "Mount your cache volume at /cache on :v100. It bundles 6 Rust extensions (adding sglang-weight-loader for lower load-time VRAM) and enforces Rust HTTP, Rust TreeCore, native multimodal, and native audio.",
      "Use --dtype float16 --kv-cache-dtype float16 --attention-backend triton. Pass --Tsukinokan-Sglang-v100-py-compat when you need PyTorch compatibility (e.g. SFT/LoRA).",
    ],
    widgets: ["v100-removed-envs"],
    codes: [
      {
        titleZh: "V100 32G Docker 启动（无需 SGLANG_RUST_SERVER）",
        titleEn: "V100 32G Docker Launch (no SGLANG_RUST_SERVER)",
        codeZh: [
          "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100",
          "docker run --gpus all --ipc=host --ulimit memlock=-1 \\",
          "  -p 127.0.0.1:19080:19080 \\",
          "  -v /path/to/models:/models:ro \\",
          "  -v ./cache/sglang:/cache \\",
          "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100 \\",
          "  python3 -m sglang.launch_server \\",
          "    --model-path /models/<your-model> \\",
          "    --dtype float16 --kv-cache-dtype float16 --attention-backend triton \\",
          "    --host 0.0.0.0 --port 19080",
        ].join("\n"),
        codeEn: [
          "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100",
          "docker run --gpus all --ipc=host --ulimit memlock=-1 \\",
          "  -p 127.0.0.1:19080:19080 \\",
          "  -v /path/to/models:/models:ro \\",
          "  -v ./cache/sglang:/cache \\",
          "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100 \\",
          "  python3 -m sglang.launch_server \\",
          "    --model-path /models/<your-model> \\",
          "    --dtype float16 --kv-cache-dtype float16 --attention-backend triton \\",
          "    --host 0.0.0.0 --port 19080",
        ].join("\n"),
      },
    ],
    launcherPreset: {
      gpu: "v100_32g",
      branch: "v100",
      dtype: "float16",
      kvCacheDtype: "float16",
      attentionBackend: "triton",
    },
  },
];

export const DOC_SLUG_ALIASES: Record<string, string> = {
  "qwen4-35b-a3b-w4a16-autoround-fp8ple": "model-qwen4",
  "tsukinokan-defaults": "cli-flags-all",
  "tsuki-l3": "tsuki-l3-hicache",
  "sm86-kernels": "sm8x-kernels",
  "topology-parallelism": "topology-p2p",
  "tp-ep-guard": "model-qwen4",
  "hicache-jit": "tsuki-l3-hicache",
  "mtp-guide": "mtp-adaptive",
  troubleshooting: "preflight-troubleshooting",
};

export function resolveDocId(rawSlug: string | null): string {
  if (!rawSlug) return "quickstart";
  const lower = rawSlug.toLowerCase();
  if (DOC_PAGES.some((p) => p.id === lower)) return lower;
  if (lower in DOC_SLUG_ALIASES) return DOC_SLUG_ALIASES[lower];
  return "quickstart";
}

export interface BlogPost {
  slug: string;
  date: string;
  tag: string;
  docSlug?: string;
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
  codeZh?: string;
  codeEn?: string;
}

export const BLOG_POSTS: BlogPost[] = [
  {
    slug: "website-launcher-sm86-slim-2027",
    docSlug: "quickstart",
    date: "2027-01-02",
    tag: "dev · Launcher & Images",
    titleZh: "官网全站同步：交互启动计算器、分类文档导航与 :sm86-slim 镜像",
    titleEn: "Website Sync: Launch Calculator, Categorized Docs & :sm86-slim",
    summaryZh:
      "全面对齐 dev / sm86-slim / v100 / main 四个分支真实 CUDA 与 PyTorch 栈，移除过时的 Qwen4 专属标签与错误 CUDA 13.0/12.9 版本，上线交互式启动命令计算器与分类可检索文档中心。",
    summaryEn:
      "Synced the site with verified CUDA/PyTorch stacks across dev, sm86-slim, v100, and main, removed outdated Qwen4-exclusive and CUDA 13.0/12.9 labels, and launched the interactive Launch Calculator and categorized Docs shell.",
    highlightsZh: [
      "dev / sm86-slim / main 统一为 CUDA 13.4.1 + PyTorch cu134（torch 2.15.0+cu134）；v100 纠正为 CUDA 12.8.1 JIT + PyTorch cu126（torch 2.14.1+cu126）。",
      "推送 dev 时自动并行构建全量 :dev 与 RTX 30 系精简镜像 :sm86-slim。",
      "首页默认切回 Docker + dev，一键跳转交互启动计算器（#launcher），支持显卡、拓扑、并行度与全部 18+1 个自定义参数可视化切换。",
      "文档页重构为四大分类（快速开始 / 指令与特性大全 / 核心优化与架构 / 模型部署指南案例），支持即时检索与旧锚点兼容重定向。",
    ],
    highlightsEn: [
      "Corrected stacks: CUDA 13.4.1 + cu134 (torch 2.15.0) for dev / sm86-slim / main, and CUDA 12.8.1 JIT + cu126 (torch 2.14.1) for v100.",
      "Pushes to dev now auto-build :dev and :sm86-slim in parallel.",
      "Homepage defaults to Docker + dev with a direct CTA into the interactive #launcher workbench.",
      "Rebuilt Docs into 4 searchable categories with backward-compatible hash aliases.",
    ],
  },
  {
    slug: "rust-frontend-tsuki-l3-sync-2026",
    docSlug: "cli-flags-all",
    date: "2027-01-01",
    tag: "dev · Rust, L3 & SM8x",
    titleZh: "统一 Rust HTTP 入口、18 个可选开关、tsuki_l3 与 SM80/SM86 算子",
    titleEn: "Rust-Only Frontend, 18 Opt-In Flags, tsuki_l3 & SM80/SM86 Kernels",
    summaryZh:
      "dev 分支全面对齐 Rust HTTP 入口（SGLANG_RUST_SERVER=1），移除 Python 侧 SSE 心跳钩子，同步全部 18 个 --Tsukinokan-Sglang-* 可选开关（默认保持上游行为），上线纯 Rust tsuki_l3 引擎、5 个 SM80/SM86 可选加速开关与 Mistral 5 SM80–SM99 自动 Marlin。",
    summaryEn:
      "The dev branch standardizes on the Rust HTTP frontend (SGLANG_RUST_SERVER=1), removes Python SSE keepalive hooks, documents all 18 opt-in flags, and adds pure Rust tsuki_l3, 5 opt-in SM80/SM86 flags, and Mistral 5 auto-Marlin.",
    highlightsZh: [
      "4 个仅 Rust 入口生效参数：sse-keepalive-interval-sec、ignore-unsupported-web-tools、rust-server-auto-workers、rust-server-http-workers。",
      "纯 Rust tsuki_l3 后端：目录硬配额 max_gb、预分配 Segment、O_DIRECT、S3-FIFO/LRU、BLAKE3 校验与原子 index.snap。",
      "5 个默认关闭的 SM80/SM86 开关：muse-fused、verify-mqa、triton-mqa-logits、p2p-allreduce、p2p-allreduce-i8。",
      "Mistral 5 在 SM80–SM99 自动选 marlin，sparse MQA 复用软件 FP8 E4M3FN。",
    ],
    highlightsEn: [
      "4 Rust-only flags: sse-keepalive-interval-sec, ignore-unsupported-web-tools, rust-server-auto-workers, rust-server-http-workers.",
      "Pure Rust tsuki_l3 engine with max_gb hard quota, O_DIRECT segments, S3-FIFO/LRU, BLAKE3 checks, and index.snap.",
      "5 opt-in SM80/SM86 flags: muse-fused, verify-mqa, triton-mqa-logits, p2p-allreduce, p2p-allreduce-i8.",
      "Mistral 5 auto-selects marlin on SM80–SM99 with software FP8 E4M3FN in sparse MQA.",
    ],
  },
  {
    slug: "qwen4-35b-a3b-w4a16-autoround-fp8ple",
    docSlug: "model-qwen4",
    date: "2026-12-07",
    tag: "Model Guide",
    titleZh: "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE 部署指南",
    titleEn: "Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE Deployment Guide",
    summaryZh:
      "4-bit AutoRound（group_size=128）完整保留 256 个 MoE 专家与 moe_intermediate_size=512，默认卸载约 20GB FP8 PLE 至锁页主机内存；配合 --tp 4 --ep 4 与融合 Split-KV QSA 在 4×RTX 3080 20GB 上稳定运行。",
    summaryEn:
      "4-bit AutoRound (group_size=128) preserving 256 MoE experts with ~20GB FP8 PLE host offload; run with --tp 4 --ep 4 on 4x RTX 3080 20GB.",
    highlightsZh: [
      "强制要求 --tp 4 --ep 4：避免 512/4=128 撞上量化分组边界损坏 Marlin INT4 反量化。",
      "融合 Split-KV QSA Paged Decode 将单层延迟降至 0.047–0.056 ms。",
    ],
    highlightsEn: [
      "Requires --tp 4 --ep 4 to avoid the 512/4=128 Marlin INT4 group boundary.",
      "Fused Split-KV QSA Paged Decode achieves 0.047–0.056 ms/layer.",
    ],
    link: {
      labelZh: "前往 Hugging Face 下载模型",
      labelEn: "Download on Hugging Face",
      href: "https://huggingface.co/TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
    },
  },
];
