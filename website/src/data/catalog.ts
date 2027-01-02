export type DeployMode = "docker" | "uv" | "pip" | "preflight";
export type CudaStack = "cu134" | "cu126";
export type BuildBranch = "dev" | "sm86-slim" | "v100" | "main";
export type PrefillCudaGraphPreset = "auto" | "off" | "light" | "medium";

export interface BranchReleaseInfo {
  tag: string;
  whlUrl: string;
}

export interface BranchSpec {
  id: BuildBranch;
  branchName: "dev" | "v100" | "main";
  dockerTag: "dev" | "sm86-slim" | "v100" | "latest";
  labelZh: string;
  labelEn: string;
  shortLabel: string;
  gpuTargetZh: string;
  gpuTargetEn: string;
  cudaStack: CudaStack;
  cudaLabel: string;
  torchVersion: string;
  torchvisionVersion: string;
  torchaudioVersion: string;
  flashinferVersion: string;
  sglangKernelVersion: string;
  rustSoCount: number;
  rustAlwaysOn: boolean;
  cacheMount: "/root/.cache" | "/cache";
  dockerfile: string;
  summaryZh: string;
  summaryEn: string;
}

export const BRANCH_ORDER: BuildBranch[] = ["dev", "sm86-slim", "v100", "main"];

export const BRANCH_SPECS: Record<BuildBranch, BranchSpec> = {
  dev: {
    id: "dev",
    branchName: "dev",
    dockerTag: "dev",
    labelZh: "dev (SM80+ 全量)",
    labelEn: "dev (SM80+ Full)",
    shortLabel: "dev",
    gpuTargetZh: "Ampere SM80/SM86 · Ada SM89 · Hopper SM90 · Blackwell SM100+",
    gpuTargetEn: "Ampere SM80/SM86 · Ada SM89 · Hopper SM90 · Blackwell SM100+",
    cudaStack: "cu134",
    cudaLabel: "CUDA 13.4.1 (cu134)",
    torchVersion: "2.15.0+cu134",
    torchvisionVersion: "0.29.2+cu134",
    torchaudioVersion: "2.11.1+cu134",
    flashinferVersion: "0.7.8",
    sglangKernelVersion: "0.4.12",
    rustSoCount: 5,
    rustAlwaysOn: false,
    cacheMount: "/root/.cache",
    dockerfile: "Dockerfile",
    summaryZh:
      "基于 lmsysorg/sglang-nightly:dev，保留完整上游与 FlashInfer 0.7.8；内置 5 个 Rust 扩展（含 tsuki_l3）、18 个默认关闭的 --Tsukinokan-Sglang-* 参数与 SM80/SM86 通用回退。",
    summaryEn:
      "Built on lmsysorg/sglang-nightly:dev with full upstream stack and FlashInfer 0.7.8; ships 5 Rust extensions (including tsuki_l3), 18 opt-in --Tsukinokan-Sglang-* flags, and universal SM80/SM86 fallbacks.",
  },
  "sm86-slim": {
    id: "sm86-slim",
    branchName: "dev",
    dockerTag: "sm86-slim",
    labelZh: "sm86-slim (30 系精简)",
    labelEn: "sm86-slim (Ampere Slim)",
    shortLabel: "sm86-slim",
    gpuTargetZh: "RTX 3080 / 3090 (SM86) · A100 (SM80)",
    gpuTargetEn: "RTX 3080 / 3090 (SM86) · A100 (SM80)",
    cudaStack: "cu134",
    cudaLabel: "CUDA 13.4.1 JIT (cu134)",
    torchVersion: "2.15.0+cu134",
    torchvisionVersion: "0.29.2+cu134",
    torchaudioVersion: "2.11.1+cu134",
    flashinferVersion: "Stripped",
    sglangKernelVersion: "0.4.12",
    rustSoCount: 5,
    rustAlwaysOn: false,
    cacheMount: "/cache",
    dockerfile: "Dockerfile.sm86",
    summaryZh:
      "随 dev 分支并行自动构建：保留 CUDA 13.4.1 JIT、torch 2.15.0+cu134、sglang-kernel 0.4.12（Marlin MoE/AOT）与 5 个 Rust 扩展，剥离 flashinfer / tilelang / fa3 / deep_gemm / quack 等 Hopper+ 依赖。",
    summaryEn:
      "Auto-built in parallel on dev pushes: keeps CUDA 13.4.1 JIT, torch 2.15.0+cu134, sglang-kernel 0.4.12 (Marlin MoE/AOT), and 5 Rust extensions while stripping flashinfer, tilelang, fa3, deep_gemm, and quack.",
  },
  v100: {
    id: "v100",
    branchName: "v100",
    dockerTag: "v100",
    labelZh: "v100 (SM70)",
    labelEn: "v100 (SM70)",
    shortLabel: "v100",
    gpuTargetZh: "Tesla V100 16G / 32G (Volta SM70)",
    gpuTargetEn: "Tesla V100 16G / 32G (Volta SM70)",
    cudaStack: "cu126",
    cudaLabel: "CUDA 12.8.1 JIT + PyTorch cu126",
    torchVersion: "2.14.1+cu126",
    torchvisionVersion: "0.29.1+cu126",
    torchaudioVersion: "2.11.0+cu126",
    flashinferVersion: "Stripped",
    sglangKernelVersion: "SM70 disabled",
    rustSoCount: 6,
    rustAlwaysOn: true,
    cacheMount: "/cache",
    dockerfile: "Dockerfile (v100 branch)",
    summaryZh:
      "Volta SM70 专用精简运行时（已强制全栈 Rust 化迁移）：PyTorch cu126 + CUDA 12.8.1 JIT + 6 个 Rust 扩展（含 sglang-weight-loader）。Rust HTTP/TreeCore/多模态/音频默认强制开启；传 SGLANG_RUST_SERVER 等 5 个旧 env 或 rust-server-auto-workers 不可用（设置旧 env 会直接阻断启动）。",
    summaryEn:
      "Dedicated Volta SM70 slim runtime (forced Rust-always-on migration): PyTorch cu126 + CUDA 12.8.1 JIT + 6 Rust extensions (adds sglang-weight-loader). Rust HTTP/TreeCore/MM/audio are forced ON; passing SGLANG_RUST_SERVER or the other 4 removed Rust env vars aborts startup.",
  },
  main: {
    id: "main",
    branchName: "main",
    dockerTag: "latest",
    labelZh: "main (稳定版)",
    labelEn: "main (Stable)",
    shortLabel: "main",
    gpuTargetZh: "Ampere SM80/SM86 及更新 NVIDIA GPU",
    gpuTargetEn: "Ampere SM80/SM86 and newer NVIDIA GPUs",
    cudaStack: "cu134",
    cudaLabel: "CUDA 13.4.1 (cu134)",
    torchVersion: "2.15.0+cu134",
    torchvisionVersion: "0.29.2+cu134",
    torchaudioVersion: "2.11.1+cu134",
    flashinferVersion: "0.7.8",
    sglangKernelVersion: "0.4.12",
    rustSoCount: 4,
    rustAlwaysOn: false,
    cacheMount: "/root/.cache",
    dockerfile: "Dockerfile (main branch)",
    summaryZh:
      "稳定发布分支（镜像标签 :latest）。新特性（tsuki_l3、sm86-slim 与 SM80/SM86 5 个可选内核开关）优先在 dev 分支发布。",
    summaryEn:
      "Stable release branch (:latest image). New features (tsuki_l3, sm86-slim, and the 5 opt-in SM80/SM86 kernel/comm flags) land on dev first.",
  },
};

export const RELEASE_VERSION = "v0.0.7";
export const RELEASE_WHL_URL = `https://github.com/tsukinokan-studio/Tsukinokan-Sglang/releases/download/${RELEASE_VERSION}/sglang-${RELEASE_VERSION.slice(1)}-py3-none-any.whl`;

export const DEFAULT_BRANCH_RELEASES: Record<"main" | "dev" | "v100", BranchReleaseInfo> = {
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

export function getReleaseBranchKey(build: BuildBranch): "main" | "dev" | "v100" {
  return build === "sm86-slim" ? "dev" : build;
}

export type FlagScope = "rust-only" | "all";
export type FlagCategory =
  | "http"
  | "sm8x-kernel"
  | "sm8x-comm"
  | "hicache"
  | "memory-sched"
  | "spec"
  | "v100"
  | "upstream-rust";

export interface CustomFlagSpec {
  id: string;
  flag: string;
  legacyAlias?: string;
  defaultValue: string;
  scope: FlagScope;
  branches: BuildBranch[];
  category: FlagCategory;
  categoryZh: string;
  categoryEn: string;
  descZh: string;
  descEn: string;
}

export interface KeyValueSpec {
  key: string;
  type: string;
  defaultValue: string;
  descZh: string;
  descEn: string;
}

export const FLAG_CATEGORIES: { id: FlagCategory | "all"; labelZh: string; labelEn: string }[] = [
  { id: "all", labelZh: "全部参数", labelEn: "All Flags" },
  { id: "http", labelZh: "HTTP 入口", labelEn: "HTTP Frontend" },
  { id: "sm8x-kernel", labelZh: "SM80/SM86 算子", labelEn: "SM80/SM86 Kernels" },
  { id: "sm8x-comm", labelZh: "SM80/SM86 通信", labelEn: "SM80/SM86 Comm" },
  { id: "hicache", labelZh: "HiCache 稳定性", labelEn: "HiCache Stability" },
  { id: "memory-sched", labelZh: "显存与多核调度", labelEn: "VRAM & Scheduler" },
  { id: "spec", labelZh: "投机解码", labelEn: "Speculative" },
  { id: "v100", labelZh: "V100 专用", labelEn: "V100 Specific" },
  { id: "upstream-rust", labelZh: "上游 Rust 专用", labelEn: "Upstream Rust-Only" },
];

export const CUSTOM_FLAGS: CustomFlagSpec[] = [
  // HTTP Frontend (4 dev flags; auto-workers is replaced by always-on E5 auto-sizing on v100)
  {
    id: "sse-keepalive",
    flag: "--Tsukinokan-Sglang-sse-keepalive-interval-sec",
    defaultValue: "0.0",
    scope: "rust-only",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "http",
    categoryZh: "HTTP 入口",
    categoryEn: "HTTP Frontend",
    descZh:
      "流式响应等待 token 期间发送 SSE 心跳的间隔秒数（OpenAI/原生接口发 ': keep-alive'，Anthropic /v1/messages 发 'event: ping'），0 关闭。dev/main 需 SGLANG_RUST_SERVER=1；v100 默认常开 Rust 直接可用。",
    descEn:
      "Interval (seconds) to emit SSE heartbeats while waiting for tokens (': keep-alive' for OpenAI/native, 'event: ping' for Anthropic /v1/messages); 0 disables. Requires SGLANG_RUST_SERVER=1 on dev/main; built-in on v100.",
  },
  {
    id: "ignore-web-tools",
    flag: "--Tsukinokan-Sglang-ignore-unsupported-web-tools",
    defaultValue: "false",
    scope: "rust-only",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "http",
    categoryZh: "HTTP 入口",
    categoryEn: "HTTP Frontend",
    descZh:
      "在 Rust 前端静默忽略不支持的 web_search 工具与 external_web_access 字段（绝不发起外网请求），非法非布尔值仍返回 HTTP 400。",
    descEn:
      "Silently ignore unsupported web_search tools and external_web_access flags in the Rust frontend instead of returning HTTP 400 (never makes outbound calls). Non-boolean values still return 400.",
  },
  {
    id: "rust-auto-workers",
    flag: "--Tsukinokan-Sglang-rust-server-auto-workers",
    defaultValue: "false",
    scope: "rust-only",
    branches: ["dev", "sm86-slim", "main"],
    category: "http",
    categoryZh: "HTTP 入口",
    categoryEn: "HTTP Frontend",
    descZh:
      "按 cgroup 可用 CPU 自动伸缩 Rust HTTP / tokenizer / detokenizer 线程池，并为调度器预留 tp_size + 2 核（v100 已强制 Rust 化并默认启用 E5 自适应，此参数在 v100 不可用/无需传入）。",
    descEn:
      "Auto-size Rust HTTP/tokenizer/detokenizer pools from cgroup-aware CPUs while reserving tp_size + 2 cores for schedulers (unavailable/unneeded on v100, which enforces Rust with built-in E5 auto-sizing).",
  },
  {
    id: "rust-http-workers",
    flag: "--Tsukinokan-Sglang-rust-server-http-workers",
    defaultValue: "0",
    scope: "rust-only",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "http",
    categoryZh: "HTTP 入口",
    categoryEn: "HTTP Frontend",
    descZh: "显式指定 Rust 前端 Tokio HTTP 工作线程数；0 保持上游或派生默认值。",
    descEn: "Explicit Tokio HTTP worker thread count for the Rust frontend; 0 keeps the default.",
  },

  // SM80/SM86 Kernels (3)
  {
    id: "sm8x-muse-fused",
    flag: "--Tsukinokan-Sglang-sm8x-muse-fused",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim"],
    category: "sm8x-kernel",
    categoryZh: "SM80/SM86 算子",
    categoryEn: "SM80/SM86 Kernels",
    descZh:
      "开启 SM80/SM86 原生 FP16/BF16 Muse Glimmer 融合算子（sandwich-norm、QK-norm+RoPE+V-copy，D=128）与连续 Q/K/V/Gate 存储预绑定。",
    descEn:
      "Enable opt-in SM80/SM86 FP16/BF16 Muse Glimmer fused sandwich-norm, QK-norm+RoPE+V-copy (D=128), and contiguous Q/K/V/Gate prebinding.",
  },
  {
    id: "sm8x-verify-mqa",
    flag: "--Tsukinokan-Sglang-sm8x-verify-mqa",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim"],
    category: "sm8x-kernel",
    categoryZh: "SM80/SM86 算子",
    categoryEn: "SM80/SM86 Kernels",
    descZh:
      "开启 SM80/SM86 单发射 8-warp 协作验证 MQA/GQA 注意力（D=128，FP16/BF16 QKV + FP16/BF16/FP8 E4M3FN KV，短前缀 avg_prefix <= 256）。",
    descEn:
      "Enable opt-in single-launch SM80/SM86 cooperative 8-warp verify MQA/GQA attention (D=128, FP16/BF16 + FP8 E4M3FN KV, avg_prefix <= 256) in the Triton backend.",
  },
  {
    id: "sm8x-triton-mqa-logits",
    flag: "--Tsukinokan-Sglang-sm8x-triton-mqa-logits",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim"],
    category: "sm8x-kernel",
    categoryZh: "SM80/SM86 算子",
    categoryEn: "SM80/SM86 Kernels",
    descZh:
      "开启 SM80/SM86 融合 Triton FP8 MQA logits 内核（packed 与 paged，片上 E4M3FN->BF16 解码并单次写回 FP32），替代 < SM90 纯 PyTorch 索引回退（适用于 Mistral 5 / DSA）。",
    descEn:
      "Enable opt-in fused SM80/SM86 Triton FP8 MQA logits kernels (packed and paged, on-chip E4M3FN->BF16 decode with single FP32 write) replacing the < SM90 PyTorch indexer fallback.",
  },

  // SM80/SM86 Communication (2)
  {
    id: "sm8x-p2p-allreduce",
    flag: "--Tsukinokan-Sglang-sm8x-p2p-allreduce",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim"],
    category: "sm8x-comm",
    categoryZh: "SM80/SM86 通信",
    categoryEn: "SM80/SM86 Comm",
    descZh:
      "开启 SM80/SM86 拓扑感知 GPU P2P AllReduce（TP=2 PCIe 对、TP=4 混合 2x2 NVLink 分层与纯 PCIe 错峰 1-shot/RHD，FP16/BF16，CUDA Graph 安全并带 256B 启动自检）及 TP=2 Muse 融合 sandwich_norm。",
    descEn:
      "Enable opt-in topology-aware SM80/SM86 GPU P2P AllReduce (TP=2 PCIe pairs, TP=4 mixed 2x2 NVLink hierarchical and pure-PCIe staggered 1-shot/RHD, FP16/BF16, CUDA-graph safe with 256B startup self-test).",
  },
  {
    id: "sm8x-p2p-allreduce-i8",
    flag: "--Tsukinokan-Sglang-sm8x-p2p-allreduce-i8",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim"],
    category: "sm8x-comm",
    categoryZh: "SM80/SM86 通信",
    categoryEn: "SM80/SM86 Comm",
    descZh:
      "在启用 --Tsukinokan-Sglang-sm8x-p2p-allreduce 基础上开启有损按行对称 INT8 压缩（覆盖 Muse sandwich_norm、TP=2/2x2 NVLink 单跳 PCIe DMA 及 TP=4 纯 PCIe RHD-INT8 DMA）。",
    descEn:
      "Enable lossy per-row symmetric INT8 compression on top of --Tsukinokan-Sglang-sm8x-p2p-allreduce (Muse sandwich-norm, TP=2/2x2-NVLink single-hop PCIe DMA, and TP=4 pure-PCIe RHD-INT8 DMA).",
  },

  // HiCache Stability (4)
  {
    id: "hicache-load-back-retry",
    flag: "--Tsukinokan-Sglang-hicache-load-back-retry-limit",
    legacyAlias: "--hicache-load-back-retry-limit",
    defaultValue: "0",
    scope: "all",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "hicache",
    categoryZh: "HiCache 稳定性",
    categoryEn: "HiCache Stability",
    descZh: "HiCache host->device load_back 临时拒绝时，在回退设备前缀重算前的最大重试次数；0 保持上游立即回退。",
    descEn:
      "Max retries when a HiCache host-to-device load_back is temporarily refused before falling back to recomputation; 0 disables.",
  },
  {
    id: "hicache-drain-timeout",
    flag: "--Tsukinokan-Sglang-hicache-write-back-drain-timeout-ms",
    defaultValue: "0",
    scope: "all",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "hicache",
    categoryZh: "HiCache 稳定性",
    categoryEn: "HiCache Stability",
    descZh:
      "write_back L1 驱逐销毁未备份子树前，有界等待在途 load_back/L3 ack 与 host 槽位释放的超时毫秒数（pp_size == 1, cache 模式）；0 关闭。",
    descEn:
      "Bounded timeout (ms) to drain in-flight load_back/L3 acks before dropping an unbacked subtree during write_back L1 eviction (pp_size == 1, cache mode); 0 disables.",
  },
  {
    id: "hicache-kv-only",
    flag: "--Tsukinokan-Sglang-hicache-write-back-kv-only-fallback",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "hicache",
    categoryZh: "HiCache 稳定性",
    categoryEn: "HiCache Stability",
    descZh: "辅助池（SWA/draft）满但主 Full KV host 池有空间时，退化为仅备份 Full KV 而不连坐丢弃整棵子树。",
    descEn:
      "Fall back to backing up Full KV only when an auxiliary host pool (SWA/draft) is full while Full KV host space remains.",
  },
  {
    id: "hicache-l3-retry-admission",
    flag: "--Tsukinokan-Sglang-hicache-l3-prefetch-retry-on-admission",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "hicache",
    categoryZh: "HiCache 稳定性",
    categoryEn: "HiCache Stability",
    descZh: "仅在实际可准入等待 prefill 请求的调度步推进 L3 预取重试计数，避免 decode / chunked prefill 步空耗重试次数。",
    descEn:
      "Advance L3 storage prefetch retry counters only on scheduling passes that can admit waiting prefill requests.",
  },

  // VRAM & Multi-Core Scheduler (4)
  {
    id: "compact-cg-buffers",
    flag: "--Tsukinokan-Sglang-flashinfer-compact-cg-buffers",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "v100", "main"],
    category: "memory-sched",
    categoryZh: "显存与多核调度",
    categoryEn: "VRAM & Scheduler",
    descZh:
      "按 max_bs（SWA wrapper 0 再叠加滑窗上限）紧凑分配 FlashInfer CUDA Graph 分页 KV 索引缓冲，并懒分配 cuda_graph_custom_mask（仅对启用 FlashInfer 的镜像有效；sm86-slim 已剥离 FlashInfer）。",
    descEn:
      "Size FlashInfer CUDA Graph paged-KV index buffers by max_bs and lazily allocate cuda_graph_custom_mask to reclaim VRAM (applies when FlashInfer is installed; stripped in sm86-slim).",
  },
  {
    id: "lpm-match-cache",
    flag: "--Tsukinokan-Sglang-lpm-match-cache",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "memory-sched",
    categoryZh: "显存与多核调度",
    categoryEn: "VRAM & Scheduler",
    descZh: "在 radix 树变更 epoch 未变期间跨调度步缓存等待队列 LPM 前缀匹配探测结果（定期刷新），降低 TP0 CPU 开销。",
    descEn:
      "Cache waiting-queue LPM prefix-match probe results across scheduling passes while the radix tree epoch is unchanged.",
  },
  {
    id: "shm-req-broadcast",
    flag: "--Tsukinokan-Sglang-shm-req-broadcast",
    defaultValue: "false",
    scope: "all",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "memory-sched",
    categoryZh: "显存与多核调度",
    categoryEn: "VRAM & Scheduler",
    descZh: "单机 TP 下使用无锁 POSIX 共享内存广播请求帧载荷及宽行 HiCache 就绪计数（超长或多机自动回退 Gloo；含 /dev/shm 集体空间防护）。",
    descEn:
      "Use lock-free POSIX shared memory for single-node TP request-frame broadcast and wide-row HiCache sync (with collective /dev/shm guard and Gloo fallback).",
  },
  {
    id: "radix-parallel-threads",
    flag: "--Tsukinokan-Sglang-radix-parallel-match-threads",
    defaultValue: "0",
    scope: "all",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "memory-sched",
    categoryZh: "显存与多核调度",
    categoryEn: "VRAM & Scheduler",
    descZh: "Rust radix 树并行执行等待队列只读前缀探测的线程数（准入时仍执行精确 match_prefix）；0 关闭。",
    descEn:
      "Thread count for read-only parallel prefix probing in the Rust radix tree during ranking; 0 disables.",
  },

  // Speculative Decoding (1)
  {
    id: "spec-adaptive-max-bs",
    flag: "--Tsukinokan-Sglang-speculative-adaptive-max-bs",
    legacyAlias: "--speculative-adaptive-max-bs",
    defaultValue: "null",
    scope: "all",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "spec",
    categoryZh: "投机解码",
    categoryEn: "Speculative Decoding",
    descZh:
      "动态 MTP 并发阈值 N：batch_size < N 时自动启用 NEXTN MTP，>= N 时自动退化为 steps=0 跳过 draft（隐含 --speculative-adaptive，MTP 权重仍常驻显存）。SM86 推荐 5。",
    descEn:
      "Batch-size threshold N for automatic MTP: draft when batch_size < N, drop to steps=0 when >= N (implies --speculative-adaptive; weights stay resident). N=5 recommended on SM86.",
  },

  // V100 branch only (1)
  {
    id: "v100-py-compat",
    flag: "--Tsukinokan-Sglang-v100-py-compat",
    defaultValue: "false",
    scope: "all",
    branches: ["v100"],
    category: "v100",
    categoryZh: "V100 专用",
    categoryEn: "V100 Specific",
    descZh:
      "仅 v100 分支：退出 V100 Rust 省显存组件（如 sglang-weight-loader / 静态 arena），回退到 Python/PyTorch 兼容路径，便于微调 / LoRA / 训练。",
    descEn:
      "v100 branch only: opt out of V100 Rust VRAM-saving components (such as the Rust weight loader / static arena) and revert to PyTorch compatibility for SFT/LoRA/training.",
  },
];

export const UPSTREAM_RUST_ONLY_FLAGS: CustomFlagSpec[] = [
  {
    id: "upstream-grpc-port",
    flag: "--grpc-port",
    defaultValue: "null",
    scope: "rust-only",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "upstream-rust",
    categoryZh: "上游 Rust 专用",
    categoryEn: "Upstream Rust-Only",
    descZh: "在 HTTP 之外并行监听 gRPC 服务；Python 前端不再提供 gRPC。",
    descEn: "Serve gRPC alongside HTTP; the Python frontend no longer serves gRPC.",
  },
  {
    id: "upstream-ssl-port",
    flag: "--ssl-port",
    defaultValue: "null",
    scope: "rust-only",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "upstream-rust",
    categoryZh: "上游 Rust 专用",
    categoryEn: "Upstream Rust-Only",
    descZh: "在明文 --port 之外并行提供独立 TLS 端口；仅 Rust 前端支持。",
    descEn: "Serve a separate TLS listener alongside plaintext --port; Rust frontend only.",
  },
  {
    id: "upstream-skip-tok",
    flag: "--skip-tokenizer-init",
    defaultValue: "false",
    scope: "rust-only",
    branches: ["dev", "sm86-slim", "v100", "main"],
    category: "upstream-rust",
    categoryZh: "上游 Rust 专用",
    categoryEn: "Upstream Rust-Only",
    descZh: "跳过 Python tokenizer 初始化，需配合 Rust HTTP 前端使用。",
    descEn: "Skip Python tokenizer initialization; requires the Rust HTTP frontend.",
  },
];

export interface RemovedEnvSpec {
  name: string;
  descZh: string;
  descEn: string;
}

export const V100_REMOVED_RUST_ENVS: RemovedEnvSpec[] = [
  {
    name: "SGLANG_RUST_SERVER",
    descZh: "v100 已强制运行 Rust HTTP 服务；设置此 env 会被 validate_removed_options 直接阻断启动。",
    descEn: "v100 always runs the Rust server; setting this aborts startup via validate_removed_options.",
  },
  {
    name: "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND",
    descZh: "v100 始终默认选择 Rust TreeCore（仅在不支持的特性上自动回退）；已移除该开关。",
    descEn: "v100 always selects the Rust TreeCore (automatic fallback only for unsupported features); unset it.",
  },
  {
    name: "SGLANG_RUST_BUILD_MODE",
    descZh: "v100 直接加载镜像内置的预编译 Rust 扩展；已移除该开关。",
    descEn: "v100 loads bundled Rust extensions directly; unset it.",
  },
  {
    name: "SGLANG_FORCE_PYTHON_MM_PROCESSOR",
    descZh: "v100 始终优先原生 Rust 多模态处理管线；已移除该开关。",
    descEn: "v100 always prefers native Rust multimodal pipelines; unset it.",
  },
  {
    name: "SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO",
    descZh: "v100 默认启用原生 Rust 音频处理；已移除该开关。",
    descEn: "v100 enables native Rust audio by default; unset it.",
  },
];

export const TSUKI_L3_EXTRA_CONFIG: KeyValueSpec[] = [
  {
    key: "root_dir",
    type: "str",
    defaultValue: "/tmp/tsuki_l3",
    descZh: "L3 存储根目录；兼容 file_storage_path 与环境变量 SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR。",
    descEn: "L3 root directory; falls back to file_storage_path and SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.",
  },
  {
    key: "max_gb",
    type: "float",
    defaultValue: "64.0",
    descZh: "目录级硬配额（GiB），与整盘 statvfs 百分比彻底解耦。",
    descEn: "Hard directory-level byte quota in GiB, decoupled from filesystem statvfs percentages.",
  },
  {
    key: "segment_gb",
    type: "float",
    defaultValue: "2.0",
    descZh: "单个预分配 Segment 大文件容量（GiB）。",
    descEn: "Size of each pre-allocated segment file in GiB.",
  },
  {
    key: "io_threads",
    type: "int",
    defaultValue: "0",
    descZh: "并发 O_DIRECT I/O 线程数；0 自动取 clamp(cpus/2, 4, 16)。",
    descEn: "Concurrent O_DIRECT I/O thread count; 0 auto-sizes to clamp(cpus/2, 4, 16).",
  },
  {
    key: "o_direct",
    type: "bool",
    defaultValue: "true",
    descZh: "启用 O_DIRECT 绕过 OS Page Cache（非对齐自动走 4 KiB bounce buffer）。",
    descEn: "Enable O_DIRECT to bypass OS Page Cache (unaligned spans use 4 KiB bounce buffers).",
  },
  {
    key: "eviction",
    type: "str",
    defaultValue: '"s3fifo"',
    descZh: "淘汰策略：'s3fifo'（10%/90% + Ghost，抗扫描污染）或 'lru'。",
    descEn: "Eviction policy: 's3fifo' (10%/90% + Ghost, scan-resistant) or 'lru'.",
  },
  {
    key: "verify_checksum",
    type: "bool",
    defaultValue: "true",
    descZh: "读取时校验 16 B keyed BLAKE3 payload_mac，损坏静默降级为 miss。",
    descEn: "Verify 16-byte keyed BLAKE3 payload_mac on reads; corrupt slots degrade safely to misses.",
  },
  {
    key: "snapshot_interval_writes",
    type: "int",
    defaultValue: "256",
    descZh: "每隔多少次写入原子刷新一次 index.snap（重启秒级恢复）。",
    descEn: "Atomically persist index.snap every N writes for fast restarts.",
  },
];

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
    kv: "1,299,136 GPU (1.24x) + 1,355,328 Host L2",
    vram: "17.4-17.8 GiB",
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
    kv: "1,158,016 GPU (1.10x) + Host L2 + NVMe",
    vram: "18.1-18.5 GiB",
    c1: "162.1-204.0 tok/s",
    prefill: "4,931 tok/s (4.33s)",
    recall: "--",
    c4: "270.3 tok/s",
    c8: "570.3 tok/s",
    c16: "614.8 tok/s",
  },
  {
    runtime: "SGLang TP=4 + EP=4 (fp8_e5m2, no HiCache)",
    kv: "1,299,136 (1.24x)",
    vram: "17.3-17.7 GiB",
    c1: "125.6 tok/s (0.07s)",
    prefill: "5,477 tok/s (3.90s)",
    recall: "--",
    c4: "370.5 tok/s",
    c8: "638.1 tok/s",
    c16: "929.8 tok/s",
  },
  {
    runtime: "SGLang TP=4 + --attn-dp-size 2 + EP=4 (fp8_e5m2)",
    kv: "1,214,528 x 2 (~2.43M)",
    vram: "17.6-17.7 GiB",
    c1: "97.2 tok/s (0.08s)",
    prefill: "2,650 tok/s (8.06s)",
    recall: "--",
    c4: "321.2 tok/s",
    c8: "608.5 tok/s",
    c16: "883.5 tok/s",
  },
  {
    runtime: "vLLM baseline TP=4 + EP=4 (fp8_e4m3)",
    kv: "1,651,748 (1.58x)",
    vram: "18.0-18.1 GiB",
    c1: "135.9 tok/s (0.15s)",
    prefill: "5,202 tok/s (4.11s)",
    recall: "--",
    c4: "379.2 tok/s",
    c8: "659.2 tok/s",
    c16: "1,004.9 tok/s",
  },
  {
    runtime: "vLLM DP=2 + TP=2 + EP=4 (fp8_e4m3)",
    kv: "1,410,437 x 2 (~2.82M)",
    vram: "17.1-17.3 GiB",
    c1: "109.2 tok/s (0.19s)",
    prefill: "4,186 tok/s (5.10s)",
    recall: "--",
    c4: "334.0 tok/s",
    c8: "591.4 tok/s",
    c16: "1,012.6 tok/s",
  },
];

export function buildInstallCommand(opts: {
  deploy: DeployMode;
  build?: BuildBranch;
  prefillGraph?: PrefillCudaGraphPreset;
  whlUrl?: string;
}): string {
  const { deploy, build = "dev", prefillGraph = "auto", whlUrl } = opts;
  const spec = BRANCH_SPECS[build];
  const releaseKey = getReleaseBranchKey(build);
  const resolvedWhlUrl = whlUrl || DEFAULT_BRANCH_RELEASES[releaseKey].whlUrl;
  const cloneBranchFlag = spec.branchName === "main" ? "" : ` -b ${spec.branchName}`;

  if (deploy === "uv" || deploy === "pip") {
    const installer = deploy === "uv" ? "uv pip install" : "pip install";
    if (spec.cudaStack === "cu126") {
      const lines = [
        "# Tesla V100 (SM70): MUST use PyTorch cu126 (cu128+ / cu13x drop sm_70 kernels).",
        "# Docker (:v100) is recommended because it bundles CUDA 12.8.1 JIT + 6 Rust .so extensions.",
        `${installer} \\`,
        `  "torch==${spec.torchVersion}" "torchvision==${spec.torchvisionVersion}" "torchaudio==${spec.torchaudioVersion}" \\`,
        "  --index-url https://download.pytorch.org/whl/cu126 \\",
        "  --extra-index-url https://pypi.org/simple" + (deploy === "uv" ? " \\" : ""),
      ];
      if (deploy === "uv") {
        lines.push("  --index-strategy unsafe-best-match");
      }
      lines.push(
        "",
        `${installer} --no-deps --force-reinstall \\`,
        `  "${resolvedWhlUrl}"`
      );
      return lines.join("\n");
    }

    const lines = [
      `# ${spec.labelEn}: ${spec.cudaLabel} (matches python/pyproject.toml torch==2.15.0 & sglang-kernel==${spec.sglangKernelVersion}).`,
      "# Note: pure-Python .whl skips Rust .so builds; prefer Docker for Rust HTTP & tsuki_l3.",
      `${installer} \\`,
      `  "${resolvedWhlUrl}" \\`,
      `  "torch==${spec.torchVersion}" "torchvision==${spec.torchvisionVersion}" "torchaudio==${spec.torchaudioVersion}" \\`,
      `  "sglang-kernel==${spec.sglangKernelVersion}" \\`,
      "  --extra-index-url https://download.pytorch.org/whl/cu134 \\",
      "  --extra-index-url https://pypi.org/simple" + (deploy === "uv" ? " \\" : ""),
    ];
    if (deploy === "uv") {
      lines.push("  --index-strategy unsafe-best-match");
    }
    return lines.join("\n");
  }

  if (deploy === "preflight") {
    const preflightCmd =
      build === "v100"
        ? "python3 scripts/preflight_check.py --simulate-sm 70"
        : build === "sm86-slim"
          ? "python3 scripts/preflight_check.py --simulate-sm 86"
          : "python3 scripts/preflight_check.py";
    return [
      `git clone${cloneBranchFlag} https://github.com/tsukinokan-studio/Tsukinokan-Sglang.git`,
      "cd Tsukinokan-Sglang",
      preflightCmd,
    ].join("\n");
  }

  const image = `ghcr.io/tsukinokan-studio/tsukinokan-sglang:${spec.dockerTag}`;
  const headerLines =
    build === "dev"
      ? [
          "# :dev (SM80+ full): CUDA 13.4.1 · torch 2.15.0+cu134 · FlashInfer 0.7.8 · 5 Rust .so (incl. tsuki_l3)",
        ]
      : build === "sm86-slim"
        ? [
            "# :sm86-slim (RTX 30-series / SM80-SM86 slim): CUDA 13.4.1 JIT · torch 2.15.0+cu134 · sglang-kernel 0.4.12 · 5 Rust .so",
            "# FlashInfer & Hopper/Blackwell DSLs are stripped; use --attention-backend triton (or sparse_mqa for Mistral 5).",
          ]
        : build === "v100"
          ? [
              "# :v100 (Tesla V100 / SM70): CUDA 12.8.1 JIT · PyTorch cu126 (2.14.1) · 6 Rust .so · Forced Rust-ON",
              "# Startup ABORTS if SGLANG_RUST_SERVER (or 4 other Rust toggle envs) is set (v100/environ.py REMOVED_ENVS).",
            ]
          : [
              "# :latest (main stable): CUDA 13.4.1 · torch 2.15.0+cu134 · FlashInfer 0.7.8",
            ];

  const envLines = spec.rustAlwaysOn ? [] : ["  -e SGLANG_RUST_SERVER=1 \\"];
  const launchArgs = ["    --model-path /models/<your-model> \\"];
  if (build === "v100") {
    launchArgs.push(
      "    --dtype float16 --kv-cache-dtype float16 --attention-backend triton \\"
    );
  } else if (build === "sm86-slim") {
    launchArgs.push("    --attention-backend triton \\");
  }
  if (prefillGraph === "off") {
    launchArgs.push("    --disable-prefill-cuda-graph \\");
  } else if (prefillGraph === "light") {
    launchArgs.push(
      "    --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512 \\"
    );
  } else if (prefillGraph === "medium") {
    launchArgs.push(
      "    --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 64 128 256 512 1024 \\"
    );
  }

  return [
    ...headerLines,
    `docker pull ${image}`,
    "",
    "docker run --gpus all --ipc=host --ulimit memlock=-1 \\",
    ...envLines,
    "  -p 127.0.0.1:19080:19080 \\",
    "  -v /path/to/models:/models:ro \\",
    `  -v ./cache/sglang:${spec.cacheMount} \\`,
    `  ${image} \\`,
    "  python3 -m sglang.launch_server \\",
    ...launchArgs,
    "    --host 0.0.0.0 --port 19080",
  ].join("\n");
}
