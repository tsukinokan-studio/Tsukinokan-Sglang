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
export const RUST_FRONTEND_SLUG = "rust-http-frontend";
export const TSUKI_L3_SLUG = "tsuki-l3";

export type FlagScope = "rust-only" | "all";

export interface CustomFlagSpec {
  flag: string;
  legacyAlias?: string;
  defaultValue: string;
  scope: FlagScope;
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

export const CUSTOM_FLAGS: CustomFlagSpec[] = [
  {
    flag: "--Tsukinokan-Sglang-sse-keepalive-interval-sec",
    defaultValue: "0.0",
    scope: "rust-only",
    categoryZh: "HTTP 入口",
    categoryEn: "HTTP Frontend",
    descZh:
      "流式响应等待 token 期间发送 SSE 心跳的间隔秒数（OpenAI/原生接口发 ': keep-alive'，Anthropic /v1/messages 发 'event: ping'），0 关闭。仅在启用 SGLANG_RUST_SERVER=1 时生效；Python 侧心跳钩子已移除。",
    descEn:
      "Interval in seconds to emit SSE keepalive heartbeats while streaming waits for tokens (': keep-alive' for OpenAI/native endpoints, 'event: ping' for Anthropic /v1/messages); 0 disables. Requires SGLANG_RUST_SERVER=1; Python-side hooks have been removed.",
  },
  {
    flag: "--Tsukinokan-Sglang-ignore-unsupported-web-tools",
    defaultValue: "false",
    scope: "rust-only",
    categoryZh: "HTTP 入口",
    categoryEn: "HTTP Frontend",
    descZh:
      "在 Rust 前端静默忽略不支持的 web_search 工具与 external_web_access 字段（绝不发起外网请求），非法非布尔值仍返回 HTTP 400。仅在启用 SGLANG_RUST_SERVER=1 时生效。",
    descEn:
      "Silently ignore unsupported web_search tools and external_web_access flags in the Rust frontend instead of returning HTTP 400 (never issues outbound network calls). Non-boolean external_web_access still returns 400. Requires SGLANG_RUST_SERVER=1.",
  },
  {
    flag: "--Tsukinokan-Sglang-rust-server-auto-workers",
    defaultValue: "false",
    scope: "rust-only",
    categoryZh: "HTTP 入口",
    categoryEn: "HTTP Frontend",
    descZh:
      "按 cgroup 可用 CPU 自动伸缩 Rust HTTP / tokenizer / detokenizer 线程池，并为调度器预留 tp_size + 2 核。仅在启用 SGLANG_RUST_SERVER=1 时生效。",
    descEn:
      "Automatically size Rust frontend HTTP/tokenizer/detokenizer worker pools from cgroup-aware available CPUs while reserving tp_size + 2 cores for schedulers. Requires SGLANG_RUST_SERVER=1.",
  },
  {
    flag: "--Tsukinokan-Sglang-rust-server-http-workers",
    defaultValue: "0",
    scope: "rust-only",
    categoryZh: "HTTP 入口",
    categoryEn: "HTTP Frontend",
    descZh:
      "显式指定 Rust 前端 Tokio HTTP 工作线程数；0 保持上游/派生默认值。仅在启用 SGLANG_RUST_SERVER=1 时生效。",
    descEn:
      "Explicit Tokio HTTP worker thread count for the Rust frontend; 0 keeps the upstream/derived default. Requires SGLANG_RUST_SERVER=1.",
  },
  {
    flag: "--Tsukinokan-Sglang-hicache-load-back-retry-limit",
    legacyAlias: "--hicache-load-back-retry-limit",
    defaultValue: "0",
    scope: "all",
    categoryZh: "HiCache 稳定性",
    categoryEn: "HiCache Stability",
    descZh:
      "HiCache host→device load_back 临时拒绝时，在回退设备前缀重算前的最大重试次数；0 保持上游立即回退。",
    descEn:
      "Maximum retries when a HiCache host-to-device load-back is temporarily refused before falling back to device-prefix recomputation; 0 keeps upstream immediate fallback.",
  },
  {
    flag: "--Tsukinokan-Sglang-hicache-write-back-drain-timeout-ms",
    defaultValue: "0",
    scope: "all",
    categoryZh: "HiCache 稳定性",
    categoryEn: "HiCache Stability",
    descZh:
      "write_back L1 驱逐销毁未备份子树前，有界等待在途 load_back/L3 ack 与 host 槽位释放的超时毫秒数（pp_size == 1, cache 模式）；0 关闭。",
    descEn:
      "Bounded timeout (ms) to drain in-flight load-back/L3-backup acks and host-slot releases before dropping an unbacked subtree during write_back L1 eviction (pp_size == 1, cache mode); 0 disables.",
  },
  {
    flag: "--Tsukinokan-Sglang-hicache-write-back-kv-only-fallback",
    defaultValue: "false",
    scope: "all",
    categoryZh: "HiCache 稳定性",
    categoryEn: "HiCache Stability",
    descZh:
      "write_back L1→L2 备份因辅助池（SWA/draft）满而失败、但主 Full KV host 池尚有空间时，退化为仅备份 Full KV 而不连坐丢弃整棵子树。",
    descEn:
      "When a write_back L1->L2 backup fails because an auxiliary host pool (e.g. SWA/draft) is full while Full KV host space is available, fall back to backing up Full KV only instead of dropping the subtree.",
  },
  {
    flag: "--Tsukinokan-Sglang-hicache-l3-prefetch-retry-on-admission",
    defaultValue: "false",
    scope: "all",
    categoryZh: "HiCache 稳定性",
    categoryEn: "HiCache Stability",
    descZh:
      "仅在实际可准入等待 prefill 请求的调度步推进 L3 预取重试计数，避免纯 decode / chunked prefill 步提前耗尽重试预算。",
    descEn:
      "Advance HiCache L3 storage prefetch retry counters only on scheduling passes that can actually admit waiting prefill requests, preventing decode/chunked steps from exhausting retry attempts.",
  },
  {
    flag: "--Tsukinokan-Sglang-flashinfer-compact-cg-buffers",
    defaultValue: "false",
    scope: "all",
    categoryZh: "显存优化",
    categoryEn: "VRAM Optimization",
    descZh:
      "按 max_bs（SWA wrapper 0 再叠加滑窗上限）紧凑分配 FlashInfer CUDA Graph 分页 KV 索引缓冲，并仅在需要时懒分配 cuda_graph_custom_mask，在投机解码与混合 SWA 模型上回收显存。",
    descEn:
      "Size FlashInfer CUDA graph paged-KV index buffers by max_bs (and sliding-window bound for SWA wrapper 0) and lazily allocate cuda_graph_custom_mask only when use_custom_mask=True, reclaiming VRAM on speculative and hybrid SWA models.",
  },
  {
    flag: "--Tsukinokan-Sglang-lpm-match-cache",
    defaultValue: "false",
    scope: "all",
    categoryZh: "调度与多核",
    categoryEn: "Scheduler & Multi-Core",
    descZh:
      "在 radix 树变更 epoch 未变期间跨调度步缓存等待队列 LPM 前缀匹配探测结果（定期刷新），降低 TP0 CPU 抖动。",
    descEn:
      "Cache waiting-queue LPM prefix-match probe results across scheduling passes while the radix tree mutation epoch is unchanged (refreshed periodically).",
  },
  {
    flag: "--Tsukinokan-Sglang-shm-req-broadcast",
    defaultValue: "false",
    scope: "all",
    categoryZh: "调度与多核",
    categoryEn: "Scheduler & Multi-Core",
    descZh:
      "单机 TP 下使用无锁 POSIX 共享内存广播请求帧载荷及宽行 HiCache 就绪计数（超长载荷或多机自动回退 Gloo）。",
    descEn:
      "Use lock-free POSIX shared memory for single-node TP request-frame payload broadcast and wide-row HiCache ready-count sync (auto-falling back to Gloo for oversized payloads or multi-host groups).",
  },
  {
    flag: "--Tsukinokan-Sglang-radix-parallel-match-threads",
    defaultValue: "0",
    scope: "all",
    categoryZh: "调度与多核",
    categoryEn: "Scheduler & Multi-Core",
    descZh:
      "Rust radix 树并行执行等待队列只读前缀探测的线程数（准入时仍执行精确 match_prefix）；0 关闭。",
    descEn:
      "Number of threads used by the Rust radix tree for read-only batch waiting-queue prefix probing during ranking (exact match_prefix still runs on admission); 0 disables.",
  },
  {
    flag: "--Tsukinokan-Sglang-speculative-adaptive-max-bs",
    legacyAlias: "--speculative-adaptive-max-bs",
    defaultValue: "null",
    scope: "all",
    categoryZh: "投机解码",
    categoryEn: "Speculative Decoding",
    descZh:
      "动态 MTP 并发阈值 N：batch_size < N 时自动启用 NEXTN MTP，>= N 时自动退化为 steps=0 跳过 draft（隐含 --speculative-adaptive，MTP 权重仍常驻显存）。SM86 推荐 5。",
    descEn:
      "Batch-size threshold N for automatic MTP: run adaptive MTP when batch_size < N and drop drafting (steps=0) when batch_size >= N (implies --speculative-adaptive; MTP weights stay resident in VRAM). N=5 recommended on SM86.",
  },
  {
    flag: "--Tsukinokan-Sglang-sm8x-muse-fused",
    defaultValue: "false",
    scope: "all",
    categoryZh: "SM80/SM86 算子",
    categoryEn: "SM80/SM86 Kernels",
    descZh:
      "开启 SM80/SM86 原生 FP16/BF16 Muse Glimmer 融合算子（sandwich-norm、QK-norm+RoPE+V-copy，D=128）与连续 Q/K/V/Gate 预绑定；默认关闭。",
    descEn:
      "Enable opt-in SM80/SM86 native FP16/BF16 Muse Glimmer fused sandwich-norm, QK-norm+RoPE+V-copy (D=128), and contiguous Q/K/V/Gate storage prebinding; disabled by default.",
  },
  {
    flag: "--Tsukinokan-Sglang-sm8x-verify-mqa",
    defaultValue: "false",
    scope: "all",
    categoryZh: "SM80/SM86 算子",
    categoryEn: "SM80/SM86 Kernels",
    descZh:
      "开启 SM80/SM86 单发射 8-warp 协作验证 MQA/GQA 注意力（D=128，FP16/BF16 QKV + FP16/BF16/FP8 E4M3FN KV，短前缀 avg_prefix <= 256）；默认关闭。",
    descEn:
      "Enable opt-in single-launch SM80/SM86 cooperative 8-warp verify MQA/GQA attention (D=128, FP16/BF16 + FP8 E4M3FN KV, avg_prefix <= 256) in the Triton backend; disabled by default.",
  },
  {
    flag: "--Tsukinokan-Sglang-sm8x-triton-mqa-logits",
    defaultValue: "false",
    scope: "all",
    categoryZh: "SM80/SM86 算子",
    categoryEn: "SM80/SM86 Kernels",
    descZh:
      "开启 SM80/SM86 融合 Triton FP8 MQA logits 内核（packed 与 paged，片上 E4M3FN→BF16 解码并单次写回 FP32），替代 < SM90 纯 PyTorch 索引回退；默认关闭。",
    descEn:
      "Enable opt-in fused SM80/SM86 Triton FP8 MQA logits kernels (packed and paged, on-chip E4M3FN->BF16 decode with a single FP32 write) replacing the < SM90 pure-PyTorch indexer fallback; disabled by default.",
  },
  {
    flag: "--Tsukinokan-Sglang-sm8x-p2p-allreduce",
    defaultValue: "false",
    scope: "all",
    categoryZh: "SM80/SM86 通信",
    categoryEn: "SM80/SM86 Comm",
    descZh:
      "开启 SM80/SM86 拓扑感知 P2P AllReduce（TP=2 PCIe 对、TP=4 混合 2x2 NVLink 分层与纯 PCIe 错峰 1-shot/RHD，FP16/BF16，支持 CUDA Graph 与启动自检）及 TP=2 Muse 融合 all_reduce+sandwich_norm；默认关闭。",
    descEn:
      "Enable opt-in SM80/SM86 topology-aware P2P AllReduce (TP=2 PCIe pairs, TP=4 mixed 2x2 NVLink hierarchical and pure-PCIe staggered 1-shot/RHD, FP16/BF16, CUDA-graph safe with startup self-test) plus TP=2 Muse fused all_reduce+sandwich_norm; disabled by default.",
  },
  {
    flag: "--Tsukinokan-Sglang-sm8x-p2p-allreduce-i8",
    defaultValue: "false",
    scope: "all",
    categoryZh: "SM80/SM86 通信",
    categoryEn: "SM80/SM86 Comm",
    descZh:
      "在启用 --Tsukinokan-Sglang-sm8x-p2p-allreduce 后进一步开启按行对称 INT8 压缩（覆盖 Muse sandwich_norm、TP=2/2x2 NVLink 单跳 PCIe DMA 及 TP=4 纯 PCIe RHD-INT8 DMA，降低 PCIe 流量）；默认关闭。",
    descEn:
      "Enable opt-in per-row symmetric INT8 compression on top of --Tsukinokan-Sglang-sm8x-p2p-allreduce (Muse sandwich-norm, TP=2/2x2-NVLink single-hop PCIe DMA, and TP=4 pure-PCIe RHD-INT8 DMA) to reduce PCIe traffic; disabled by default.",
  },
];

export const UPSTREAM_RUST_ONLY_FLAGS: CustomFlagSpec[] = [
  {
    flag: "--grpc-port",
    defaultValue: "null",
    scope: "rust-only",
    categoryZh: "上游 Rust 专用",
    categoryEn: "Upstream Rust-Only",
    descZh: "在 HTTP 之外并行监听 gRPC 服务；Python 前端不再提供 gRPC。",
    descEn:
      "Serve gRPC alongside HTTP; the Python frontend no longer serves gRPC.",
  },
  {
    flag: "--ssl-port",
    defaultValue: "null",
    scope: "rust-only",
    categoryZh: "上游 Rust 专用",
    categoryEn: "Upstream Rust-Only",
    descZh: "在明文 --port 之外并行提供独立 TLS 端口；仅 Rust 前端支持。",
    descEn:
      "Serve a separate TLS listener alongside plaintext --port; Rust frontend only.",
  },
  {
    flag: "--skip-tokenizer-init",
    defaultValue: "false",
    scope: "rust-only",
    categoryZh: "上游 Rust 专用",
    categoryEn: "Upstream Rust-Only",
    descZh: "跳过 Python tokenizer 初始化，需配合 SGLANG_RUST_SERVER=1 使用。",
    descEn:
      "Skip Python tokenizer initialization; requires SGLANG_RUST_SERVER=1.",
  },
];

export const TSUKI_L3_EXTRA_CONFIG: KeyValueSpec[] = [
  {
    key: "root_dir",
    type: "str",
    defaultValue: "/tmp/tsuki_l3",
    descZh:
      "L3 存储根目录；兼容 file_storage_path 与环境变量 SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR。",
    descEn:
      "L3 root directory; also falls back to file_storage_path and SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.",
  },
  {
    key: "max_gb",
    type: "float",
    defaultValue: "64.0",
    descZh: "目录级硬配额（GiB），与整盘 statvfs 百分比彻底解耦。",
    descEn:
      "Hard directory-level byte quota in GiB, decoupled from filesystem statvfs percentages.",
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
    descEn:
      "Concurrent O_DIRECT I/O thread count; 0 auto-sizes to clamp(cpus/2, 4, 16).",
  },
  {
    key: "o_direct",
    type: "bool",
    defaultValue: "true",
    descZh: "启用 O_DIRECT 绕过 OS Page Cache（非对齐自动走 4 KiB bounce buffer）。",
    descEn:
      "Enable O_DIRECT to bypass OS Page Cache (unaligned spans fall back to 4 KiB bounce buffers).",
  },
  {
    key: "eviction",
    type: "str",
    defaultValue: '"s3fifo"',
    descZh: "淘汰策略：'s3fifo'（10%/90% + Ghost，抗扫描污染）或 'lru'。",
    descEn:
      "Eviction policy: 's3fifo' (10%/90% + Ghost, scan-resistant) or 'lru'.",
  },
  {
    key: "verify_checksum",
    type: "bool",
    defaultValue: "true",
    descZh: "读取时校验 16 B keyed BLAKE3 payload_mac，损坏静默降级为 miss。",
    descEn:
      "Verify 16-byte keyed BLAKE3 payload_mac on reads; corrupt slots degrade safely to misses.",
  },
  {
    key: "snapshot_interval_writes",
    type: "int",
    defaultValue: "256",
    descZh: "每隔多少次写入原子刷新一次 index.snap（重启秒级恢复）。",
    descEn:
      "Atomically persist index.snap every N writes for fast restarts.",
  },
];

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
            "# 默认走 Rust HTTP 入口（SGLANG_RUST_SERVER=1）+ fp8_e4m3 KV + 20s SSE 保活",
            "docker run -d --name tsukinokan-sglang --gpus all --ipc=host --ulimit memlock=-1 --network=host \\",
            "  -e SGLANG_RUST_SERVER=1 \\",
            "  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \\",
            "  -v ./cache/sglang:/root/.cache \\",
            "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \\",
            "  python3 -m sglang.launch_server \\",
            "    --model-path /models --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
            "    --attention-backend triton --ple-offload-embedding \\",
            "    --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
            "    --trust-remote-code --mem-fraction-static 0.78 \\",
            "    --host 127.0.0.1 --port 19080",
          ].join("\n"),
          codeEn: [
            "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev",
            "",
            "# Launch with Rust HTTP frontend (SGLANG_RUST_SERVER=1), fp8_e4m3 KV, and 20s SSE keepalive",
            "docker run -d --name tsukinokan-sglang --gpus all --ipc=host --ulimit memlock=-1 --network=host \\",
            "  -e SGLANG_RUST_SERVER=1 \\",
            "  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \\",
            "  -v ./cache/sglang:/root/.cache \\",
            "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \\",
            "  python3 -m sglang.launch_server \\",
            "    --model-path /models --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
            "    --attention-backend triton --ple-offload-embedding \\",
            "    --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
            "    --trust-remote-code --mem-fraction-static 0.78 \\",
            "    --host 127.0.0.1 --port 19080",
          ].join("\n"),
        },
        {
          titleZh: "sglang serve (Rust HTTP)",
          titleEn: "sglang serve (Rust HTTP)",
          codeZh: [
            "SGLANG_RUST_SERVER=1 \\",
            "python3 -m sglang.launch_server \\",
            "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
            "  --tp 4 --ep 4 \\",
            "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
            "  --host 127.0.0.1 --port 19080",
          ].join("\n"),
          codeEn: [
            "SGLANG_RUST_SERVER=1 \\",
            "python3 -m sglang.launch_server \\",
            "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
            "  --tp 4 --ep 4 \\",
            "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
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
        "dev 分支 / :dev 镜像面向 SM80+（含 Ampere SM80/SM86 与更新架构），包含 Rust HTTP 入口、纯 Rust tsuki_l3 存储后端、18 个 --Tsukinokan-Sglang-* 可选开关与通用 SM80/SM86 算子回退；Tesla V100（SM70）请使用 v100 分支 / :v100 镜像。",
      ],
      bodyEn: [
        "The dev branch / :dev image targets SM80+ (Ampere SM80/SM86 and newer) with the Rust HTTP frontend, pure Rust tsuki_l3 L3 storage engine, 18 opt-in --Tsukinokan-Sglang-* flags, and universal SM80/SM86 operator fallbacks. Use the v100 branch / :v100 image for Tesla V100 (SM70).",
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
      ? "# :dev image: SM80+ · Rust HTTP frontend · tsuki_l3 · Qwen4 & universal SM80/SM86 fallbacks"
      : build === "v100"
        ? "# :v100 image: Tesla V100 (SM70) · Rust HTTP frontend"
        : "# :latest image: main release · Rust HTTP frontend (latest dev features & tsuki_l3 require :dev)";
  const modelArg =
    build === "dev"
      ? "    --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\"
      : build === "v100"
        ? "    --model-path /models/Qwen2.5-7B-Instruct-GPTQ-Int4 --dtype float16 --kv-cache-dtype float16 --attention-backend triton \\"
        : "    --model-path /models/Qwen2.5-7B-Instruct-GPTQ-Int4 \\";
  const rustExtraFlags =
    build === "dev"
      ? ["    --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\"]
      : [];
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
    "  -e SGLANG_RUST_SERVER=1 \\",
    "  -p 127.0.0.1:19080:19080 \\",
    "  -v /path/to/models:/models \\",
    `  ghcr.io/tsukinokan-studio/tsukinokan-sglang:${dockerTag} \\`,
    "  python3 -m sglang.launch_server \\",
    modelArg,
    ...rustExtraFlags,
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
  calloutZh?: string;
  calloutEn?: string;
  flagsTable?: CustomFlagSpec[];
  flagsNoteZh?: string;
  flagsNoteEn?: string;
  kvTable?: KeyValueSpec[];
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
    titleZh: "0. Tsukinokan 额外参数与默认行为总览",
    titleEn: "0. Tsukinokan Custom Flags & Modified Defaults",
    calloutZh:
      "HTTP 入口策略：Tsukinokan-Sglang 仅维护 Rust HTTP 入口（启动时设置 SGLANG_RUST_SERVER=1）。Python 侧 SSE 心跳钩子已移除；下表标注「仅 Rust」的参数必须在 SGLANG_RUST_SERVER=1 下才会生效。所有 18 个 --Tsukinokan-Sglang-* 开关默认均为上游 SGLang 行为，仅显式传参后开启。",
    calloutEn:
      "HTTP frontend policy: Tsukinokan-Sglang standardizes exclusively on the Rust HTTP frontend (set SGLANG_RUST_SERVER=1). Python SSE keepalive hooks have been removed; flags tagged 'Rust Only' below take effect only with SGLANG_RUST_SERVER=1. All 18 --Tsukinokan-Sglang-* flags default to upstream SGLang behavior unless explicitly passed.",
    bodyZh: [
      "本页与当前 dev 分支代码保持 1:1 同步（独立链接：#doc/tsukinokan-defaults），完整列出全部 18 个 --Tsukinokan-Sglang-* 自定义参数、上游 Rust 专用参数，以及相对上游修改的默认行为：",
      "1. Prefill CUDA Graph VRAM 自适应分层（cuda_graph_config.py）：default_prefill_phase_config() 依据每卡显存自动选档，同时完整保留 Decode CUDA Graph——<= 16.5 GiB 关闭（disabled）；未检测到显存（None）或 <= 26.5 GiB 使用 breakable 轻量 4 档 [32, 128, 256, 512]；<= 49.0 GiB 使用 breakable 中档 6 档 [32, 64, 128, 256, 512, 1024]；> 49.0 GiB 使用完整上游档位。可用环境变量 SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1 或 --disable-prefill-cuda-graph / --cuda-graph-bs-prefill 覆盖。",
      "2. Qwen4 PLE 默认卸载（model_overrides/qwen4_exp.py）：当未显式指定 --ple-offload-embedding 且运行于 CUDA + bfloat16 时，默认自动开启卸载至锁页主机内存。",
      "3. GPU 拓扑与 NCCL 自动调优（tsukinokan_topology.py，设 TSUKINOKAN_AUTO_TOPOLOGY=0 关闭）：自动解析 nvidia-smi topo -m，纯 PCIe 且 tp_size > 2 或大于最大 NVLink 岛时禁用 CustomAllReduce；NVLink 拓扑重排 CUDA_VISIBLE_DEVICES 并设 NCCL_P2P_LEVEL=NVL；纯 PCIe 且 --attn-dp-size > 1 时注入 NCCL_P2P_DISABLE=1 与 NCCL_CUMEM_ENABLE=0；单机多卡注入 NCCL_IB_DISABLE=1 / NCCL_SHM_DISABLE=0。",
      "4. 架构分工与 SM80/SM86 通用算子回退：dev 分支面向 SM80+，内置 Marlin MXFP4 W4A16 SM80+ 放开、Mistral 5 MXFP4 在 SM80–SM99 自动选择 marlin、共享 < SM89 Triton FP8 E4M3FN 位级编解码（fp8_e4m3fn_sw.py，含 sparse MQA）、DSA < SM90 免 32 头冗余填充与自动回退、GDP 线性注意力 < SM90 Triton FLA prefill/decode/verify 回退、MXFP8 无损 BF16 Marlin 回退，以及 5 个默认关闭的 --Tsukinokan-Sglang-sm8x-* 可选加速开关与可选精简 Dockerfile.sm86 镜像；Tesla V100（SM70）请使用 v100 分支。",
    ],
    bodyEn: [
      "This page stays 1:1 with the current dev branch (permalink: #doc/tsukinokan-defaults), listing all 18 custom --Tsukinokan-Sglang-* flags, upstream Rust-only flags, and modified defaults:",
      "1. Prefill CUDA Graph VRAM-Aware Auto-Tiering (cuda_graph_config.py): default_prefill_phase_config() picks a tier from per-GPU VRAM while keeping Decode CUDA Graph active — <= 16.5 GiB is disabled; None or <= 26.5 GiB uses breakable light 4 buckets [32, 128, 256, 512]; <= 49.0 GiB uses breakable medium 6 buckets [32, 64, 128, 256, 512, 1024]; > 49.0 GiB uses full upstream buckets. Override with SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1 or --disable-prefill-cuda-graph / --cuda-graph-bs-prefill.",
      "2. Qwen4 Auto PLE Offload (model_overrides/qwen4_exp.py): when --ple-offload-embedding is omitted on CUDA + bfloat16, defaults to offloading PLE weights to pinned host RAM.",
      "3. GPU Topology & NCCL Auto-Tuning (tsukinokan_topology.py; set TSUKINOKAN_AUTO_TOPOLOGY=0 to disable): parses nvidia-smi topo -m to disable CustomAllReduce on PCIe-only tp_size > 2 or groups wider than an NVLink island; reorders CUDA_VISIBLE_DEVICES and sets NCCL_P2P_LEVEL=NVL on NVLink; injects NCCL_P2P_DISABLE=1 + NCCL_CUMEM_ENABLE=0 on PCIe-only --attn-dp-size > 1; sets NCCL_IB_DISABLE=1 / NCCL_SHM_DISABLE=0 on single-node multi-GPU.",
      "4. Architecture Split & SM80/SM86 Universal Fallbacks: dev targets SM80+ with Marlin MXFP4 W4A16 SM80+ gating, automatic marlin selection for Mistral 5 MXFP4 on SM80–SM99, shared < SM89 Triton FP8 E4M3FN bitwise codec (fp8_e4m3fn_sw.py, including sparse MQA), unpadded < SM90 DSA indexer heads and auto-fallback, GDP < SM90 Triton FLA prefill/decode/verify fallback, MXFP8 lossless BF16 Marlin fallback, 5 opt-in --Tsukinokan-Sglang-sm8x-* flags, and optional slim Dockerfile.sm86 builds. Tesla V100 (SM70) lives on the v100 branch.",
    ],
    flagsTable: [...CUSTOM_FLAGS, ...UPSTREAM_RUST_ONLY_FLAGS],
    flagsNoteZh:
      "所有 --Tsukinokan-Sglang-* 参数均支持全小写别名；旧参数 --speculative-adaptive-max-bs 与 --hicache-load-back-retry-limit 仍保留兼容但会打印弃用提示。",
    flagsNoteEn:
      "Every --Tsukinokan-Sglang-* flag also accepts its all-lowercase alias. Legacy --speculative-adaptive-max-bs and --hicache-load-back-retry-limit remain as deprecated aliases for compatibility.",
    codeZh: [
      "# 推荐 Rust HTTP 入口 + 全部常用按需优化参数示例（未传参时保持上游行为）",
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
      "  --Tsukinokan-Sglang-ignore-unsupported-web-tools \\",
      "  --Tsukinokan-Sglang-rust-server-auto-workers \\",
      "  --Tsukinokan-Sglang-flashinfer-compact-cg-buffers \\",
      "  --Tsukinokan-Sglang-hicache-write-back-drain-timeout-ms 5000 \\",
      "  --Tsukinokan-Sglang-hicache-write-back-kv-only-fallback \\",
      "  --Tsukinokan-Sglang-hicache-l3-prefetch-retry-on-admission \\",
      "  --Tsukinokan-Sglang-lpm-match-cache \\",
      "  --Tsukinokan-Sglang-shm-req-broadcast \\",
      "  --Tsukinokan-Sglang-radix-parallel-match-threads 4 \\",
      "  --Tsukinokan-Sglang-speculative-adaptive-max-bs 5 \\",
      "  --host 0.0.0.0 --port 19080",
      "",
      "# 关闭自动 GPU 拓扑调优",
      "TSUKINOKAN_AUTO_TOPOLOGY=0 SGLANG_RUST_SERVER=1 python3 -m sglang.launch_server ...",
    ].join("\n"),
    codeEn: [
      "# Recommended Rust HTTP frontend + opt-in optimizations (omitted flags keep upstream behavior)",
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
      "  --Tsukinokan-Sglang-ignore-unsupported-web-tools \\",
      "  --Tsukinokan-Sglang-rust-server-auto-workers \\",
      "  --Tsukinokan-Sglang-flashinfer-compact-cg-buffers \\",
      "  --Tsukinokan-Sglang-hicache-write-back-drain-timeout-ms 5000 \\",
      "  --Tsukinokan-Sglang-hicache-write-back-kv-only-fallback \\",
      "  --Tsukinokan-Sglang-hicache-l3-prefetch-retry-on-admission \\",
      "  --Tsukinokan-Sglang-lpm-match-cache \\",
      "  --Tsukinokan-Sglang-shm-req-broadcast \\",
      "  --Tsukinokan-Sglang-radix-parallel-match-threads 4 \\",
      "  --Tsukinokan-Sglang-speculative-adaptive-max-bs 5 \\",
      "  --host 0.0.0.0 --port 19080",
      "",
      "# Disable automatic GPU topology & NCCL tuning",
      "TSUKINOKAN_AUTO_TOPOLOGY=0 SGLANG_RUST_SERVER=1 python3 -m sglang.launch_server ...",
    ].join("\n"),
  },
  {
    id: RUST_FRONTEND_SLUG,
    titleZh: "1. Rust HTTP 入口与仅 Rust 可用参数",
    titleEn: "1. Rust HTTP Frontend & Rust-Only Flags",
    calloutZh:
      "重要变更：Tsukinokan-Sglang 以后仅走 Rust HTTP 入口（SGLANG_RUST_SERVER=1），Python 侧 SSE 心跳包装器（sse_keepalive.py）已移除。注意仓库默认环境变量 SGLANG_RUST_SERVER 仍为 False，启动时请显式传入 SGLANG_RUST_SERVER=1。",
    calloutEn:
      "Policy update: Tsukinokan-Sglang standardizes on the Rust HTTP frontend (SGLANG_RUST_SERVER=1). The Python sse_keepalive.py wrapper has been removed. Because SGLANG_RUST_SERVER still defaults to False in code for upstream parity, pass SGLANG_RUST_SERVER=1 explicitly at launch.",
    bodyZh: [
      "Rust 前端（crate rust/sglang-server + rust/sglang-processor）直接返回 SSE 流而不阻塞等待首 token（first_chunk），并通过 Axum KeepAlive 在长 prefill/排队静默期间按间隔发送心跳（'/v1/responses'、'/v1/chat/completions'、'/v1/completions'、lowered chat、native API 发 ': keep-alive'，Anthropic '/v1/messages' 发 'event: ping'）。",
      "以下 4 个 Tsukinokan 参数与 3 个上游参数仅在启用 SGLANG_RUST_SERVER=1 时可用；未启用 Rust 前端时它们不会在 HTTP 入口生效（其中 --grpc-port / --ssl-port / --skip-tokenizer-init 会被校验直接拒绝）。",
      "若模型为 embedding / reward 模型，上游限制 SGLANG_RUST_SERVER=1 仅支持生成模型。",
    ],
    bodyEn: [
      "The Rust frontend (rust/sglang-server + rust/sglang-processor) returns SSE streams immediately without waiting for first_chunk and sends periodic heartbeats via Axum KeepAlive during long prefill/queue silence (': keep-alive' on OpenAI/native routes, 'event: ping' on Anthropic /v1/messages).",
      "The 4 Tsukinokan flags and 3 upstream flags below require SGLANG_RUST_SERVER=1. Without it, the Rust-frontend flags have no effect (--grpc-port, --ssl-port, and --skip-tokenizer-init are explicitly rejected by startup validation).",
      "Note: upstream SGLANG_RUST_SERVER=1 serves generation models only (embedding/reward models are rejected).",
    ],
    flagsTable: [
      ...CUSTOM_FLAGS.filter((f) => f.scope === "rust-only"),
      ...UPSTREAM_RUST_ONLY_FLAGS,
    ],
    codeZh: [
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 \\",
      "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
      "  --Tsukinokan-Sglang-ignore-unsupported-web-tools \\",
      "  --Tsukinokan-Sglang-rust-server-auto-workers \\",
      "  --host 0.0.0.0 --port 19080",
    ].join("\n"),
    codeEn: [
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 \\",
      "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
      "  --Tsukinokan-Sglang-ignore-unsupported-web-tools \\",
      "  --Tsukinokan-Sglang-rust-server-auto-workers \\",
      "  --host 0.0.0.0 --port 19080",
    ].join("\n"),
  },
  {
    id: TSUKI_L3_SLUG,
    titleZh: "2. 纯 Rust L3 存储引擎（tsuki_l3）",
    titleEn: "2. Pure Rust L3 Storage Engine (tsuki_l3)",
    bodyZh: [
      "tsuki_l3（crate rust/sglang-tsuki-l3，--hicache-storage-backend tsuki_l3）是完全独立于 Python/NIXL 的工业级 L3 KV 缓存引擎，在释放 GIL 后于多线程池执行 O_DIRECT + pread/pwrite 读写。",
      "核心特性：目录级硬配额 max_gb（与整盘 statvfs 水位完全解耦，不会因与系统/模型共盘触发误清空）；预分配固定大小 Segment 大文件消除小文件风暴；64 分片并发内存索引（batch_exists_v2 零系统调用）；S3-FIFO（10%/90% + Ghost）或 LRU 原地复用淘汰；64 B TSK3 页头 + 16 B keyed BLAKE3 校验（损坏静默降级为 miss）；原子 index.snap 快照实现重启秒级恢复。",
      "注意：tsuki_l3 属于 HiCache L3 存储后端，与 HTTP 前端解耦，在 Rust HTTP 入口（SGLANG_RUST_SERVER=1）下直接可用。使用前请确保镜像/环境已编译 sglang.srt.mem_cache.storage.tsuki_l3._core（Dockerfile 已断言 5 个 Rust .so 全部产出）。",
    ],
    bodyEn: [
      "tsuki_l3 (rust/sglang-tsuki-l3, --hicache-storage-backend tsuki_l3) is a standalone pure Rust L3 KV cache engine executing O_DIRECT + pread/pwrite I/O across a worker pool with the Python GIL released.",
      "Key features: hard directory-level max_gb quota decoupled from filesystem statvfs watermarks; pre-allocated fixed-size segment files eliminating small-file churn; 64-shard concurrent in-memory index (0-syscall batch_exists_v2); S3-FIFO (10%/90% + Ghost) or LRU in-place slot reuse; 64-byte TSK3 headers with 16-byte keyed BLAKE3 MACs (corrupt slots degrade safely to misses); atomic index.snap snapshots for fast restarts.",
      "tsuki_l3 is independent of the HTTP frontend and works directly with SGLANG_RUST_SERVER=1. Requires the compiled sglang.srt.mem_cache.storage.tsuki_l3._core extension (Dockerfile verifies all 5 Rust .so artifacts).",
    ],
    kvTable: TSUKI_L3_EXTRA_CONFIG,
    codeZh: [
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "  --enable-hierarchical-cache --hicache-size 10 \\",
      "  --hicache-storage-backend tsuki_l3 \\",
      "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/nvme/tsuki_l3\",\"max_gb\":200,\"segment_gb\":2,\"eviction\":\"s3fifo\",\"o_direct\":true}' \\",
      "  --Tsukinokan-Sglang-hicache-l3-prefetch-retry-on-admission \\",
      "  --host 0.0.0.0 --port 19080",
    ].join("\n"),
    codeEn: [
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "  --enable-hierarchical-cache --hicache-size 10 \\",
      "  --hicache-storage-backend tsuki_l3 \\",
      "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/nvme/tsuki_l3\",\"max_gb\":200,\"segment_gb\":2,\"eviction\":\"s3fifo\",\"o_direct\":true}' \\",
      "  --Tsukinokan-Sglang-hicache-l3-prefetch-retry-on-admission \\",
      "  --host 0.0.0.0 --port 19080",
    ].join("\n"),
  },
  {
    id: "quickstart",
    titleZh: "3. 快速安装与直接启动",
    titleEn: "3. Quick Start & Direct Launch",
    bodyZh: [
      "Tsukinokan-Sglang dev 分支面向 SM80+（Ampere SM80/SM86 及更新架构）提供开箱即用的高性能推理镜像，解决 < SM89 缺少原生 fp8e4nv 指令导致的报错问题。",
      "推荐直接使用 docker run（设置 -e SGLANG_RUST_SERVER=1）启动，启用 fp8_e4m3 KV Cache 并持久化挂载 /root/.cache 避免每次重启重复编译 TileLang/Triton 内核。",
    ],
    bodyEn: [
      "The Tsukinokan-Sglang dev branch provides a ready-to-run image targeting SM80+ (Ampere SM80/SM86 and newer), resolving native fp8e4nv errors on < SM89 GPUs.",
      "Launch directly with docker run (-e SGLANG_RUST_SERVER=1) using fp8_e4m3 KV cache and persistent /root/.cache JIT caching.",
    ],
    codeZh: [
      "# 拉取预构建镜像（dev 分支包含 tsuki_l3 与最新 SM80/SM86 回退）",
      "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev",
      "",
      "# Rust HTTP 入口 + fp8_e4m3 KV + 20s SSE 心跳 + 持久化 /root/.cache",
      "docker run -d --name tsukinokan-sglang --gpus all --ipc=host --ulimit memlock=-1 --network=host \\",
      "  -e SGLANG_RUST_SERVER=1 \\",
      "  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \\",
      "  -v ./cache/sglang:/root/.cache \\",
      "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \\",
      "  python3 -m sglang.launch_server \\",
      "    --model-path /models --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "    --attention-backend triton --ple-offload-embedding \\",
      "    --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
      "    --trust-remote-code --mem-fraction-static 0.78 \\",
      "    --host 127.0.0.1 --port 19080",
    ].join("\n"),
    codeEn: [
      "# Pull the prebuilt image (:dev ships tsuki_l3 and SM80/SM86 fallbacks)",
      "docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev",
      "",
      "# Rust HTTP frontend + fp8_e4m3 KV + 20s SSE keepalive + persistent /root/.cache",
      "docker run -d --name tsukinokan-sglang --gpus all --ipc=host --ulimit memlock=-1 --network=host \\",
      "  -e SGLANG_RUST_SERVER=1 \\",
      "  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \\",
      "  -v ./cache/sglang:/root/.cache \\",
      "  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \\",
      "  python3 -m sglang.launch_server \\",
      "    --model-path /models --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "    --attention-backend triton --ple-offload-embedding \\",
      "    --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
      "    --trust-remote-code --mem-fraction-static 0.78 \\",
      "    --host 127.0.0.1 --port 19080",
    ].join("\n"),
  },
  {
    id: "topology-parallelism",
    titleZh: "4. 拓扑与并行示例",
    titleEn: "4. Topology & Parallelism Examples",
    bodyZh: [
      "四卡 SM86 机器优先使用 TP4 + EP4，保持 MoE 专家完整并启用专家并行。",
      "纯 PCIe 或两两 NVLink 拓扑可使用 DP2 + TP2 + EP4；tsukinokan_topology.py 会自动处理拓扑重排与 NCCL 参数（遇到消费级 PCIe NCCL CUDA 205 时自动注入 NCCL_P2P_DISABLE=1 与 NCCL_CUMEM_ENABLE=0）。",
      "需要跨重启复用 KV 时可开启 HiCache，并推荐使用纯 Rust 后端 --hicache-storage-backend tsuki_l3。",
    ],
    bodyEn: [
      "On a four-GPU SM86 machine, prefer TP4 + EP4 so MoE experts stay intact while expert parallelism is enabled.",
      "For PCIe-only or pairwise-NVLink topologies, use DP2 + TP2 + EP4; tsukinokan_topology.py handles island ordering and NCCL defaults automatically (setting NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0 on PCIe-only DP attention).",
      "Enable HiCache for KV reuse across restarts; the pure Rust --hicache-storage-backend tsuki_l3 engine is recommended for hard byte quotas.",
    ],
    codeZh: [
      "# TP4 + EP4 (Rust HTTP)",
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --host 127.0.0.1 --port 19080",
      "",
      "# DP2 + TP2 + EP4 (Rust HTTP)",
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 2 --attn-dp-size 2 --ep 4 \\",
      "  --host 127.0.0.1 --port 19080",
      "",
      "# HiCache + tsuki_l3 (Rust HTTP)",
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --enable-hierarchical-cache \\",
      "  --hicache-size 10 --hicache-storage-backend tsuki_l3 \\",
      "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/hicache\",\"max_gb\":200}' \\",
      "  --host 127.0.0.1 --port 19080",
    ].join("\n"),
    codeEn: [
      "# TP4 + EP4 (Rust HTTP)",
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --host 127.0.0.1 --port 19080",
      "",
      "# DP2 + TP2 + EP4 (Rust HTTP)",
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 2 --attn-dp-size 2 --ep 4 \\",
      "  --host 127.0.0.1 --port 19080",
      "",
      "# HiCache + tsuki_l3 (Rust HTTP)",
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --enable-hierarchical-cache \\",
      "  --hicache-size 10 --hicache-storage-backend tsuki_l3 \\",
      "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/hicache\",\"max_gb\":200}' \\",
      "  --host 127.0.0.1 --port 19080",
    ].join("\n"),
  },
  {
    id: "tp-ep-guard",
    titleZh: "5. 为什么必须开启 --tp 4 --ep 4",
    titleEn: "5. Why --tp 4 --ep 4 Is Required",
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
    titleZh: "6. SM80 / SM86 通用算子与内核优化",
    titleEn: "6. Universal SM80 / SM86 Operator & Kernel Optimizations",
    bodyZh: [
      "共享 FP8 E4M3FN 软件位级编解码（python/sglang/kernels/ops/quantization/fp8_e4m3fn_sw.py）：供 < SM89 GPU 上的 qsa/sparse_attn.py 等模块复用，实现 IEEE 754 E4M3FN → fp32 → bf16 与 RN-even 编解码。",
      "融合 Split-KV QSA Paged Decode（qwen_sparse_attn_backend.py / sparse_attn.py）：绕过逐层 compact_kv HBM 拷贝与临时张量分配，SM86 单层微基准从 0.22–0.24ms 降至 0.047–0.056ms（3.96×–4.87× 加速），解锁 --kv-cache-dtype fp8_e4m3。",
      "SM80/SM86 通用原语与 Mistral 5 适配：Marlin MXFP4 W4A16 门控放宽至 device_sm >= 80（mxfp4.py / mxfp4_marlin_moe.py / mistral5_mx.py），nemotron_shortcut_hook.py 在 SM80–SM99 自动选择 marlin；sparse_mqa_indexer.py 与 triton_sparse_mqa.py 在 < SM89 复用 fp8_e4m3fn_sw.py；DSA 稀疏索引器在 < SM90 自动回退并跳过 32 头冗余填充；GDP 线性注意力 < SM90 走 Triton FLA prefill/decode/verify；MXFP8 在 Marlin GPU 上支持无损 BF16 回退。",
      "5 个默认关闭的 SM80/SM86 可选加速开关：--Tsukinokan-Sglang-sm8x-muse-fused、--Tsukinokan-Sglang-sm8x-verify-mqa、--Tsukinokan-Sglang-sm8x-triton-mqa-logits（融合 packed/paged Triton FP8 MQA logits）、--Tsukinokan-Sglang-sm8x-p2p-allreduce 与 --Tsukinokan-Sglang-sm8x-p2p-allreduce-i8。",
      "可选精简镜像 Dockerfile.sm86：通过 workflow_dispatch 的 build_sm86=true 手动构建 CUDA 12.8 JIT + cu128 精简 SM80/SM86 运行镜像（默认 Dockerfile 不变）。",
    ],
    bodyEn: [
      "Shared FP8 E4M3FN software codec (python/sglang/kernels/ops/quantization/fp8_e4m3fn_sw.py): reused by qsa/sparse_attn.py and < SM89 modules for IEEE 754 E4M3FN <-> fp32/bf16 RN-even decode/encode.",
      "Fused Split-KV QSA Paged Decode (qwen_sparse_attn_backend.py / sparse_attn.py): eliminates per-layer compact_kv HBM scratch copies, achieving 0.047–0.056 ms/layer (3.96×–4.87× kernel speedup) and unlocking --kv-cache-dtype fp8_e4m3.",
      "Universal SM80/SM86 primitives & Mistral 5: Marlin MXFP4 W4A16 relaxed to device_sm >= 80 (mxfp4.py / mxfp4_marlin_moe.py / mistral5_mx.py) with automatic marlin selection on SM80–SM99 in nemotron_shortcut_hook.py; sparse_mqa_indexer.py and triton_sparse_mqa.py reuse fp8_e4m3fn_sw.py on < SM89; DSA sparse indexer auto-falls back and skips 32-head padding on < SM90; GDP linear attention runs Triton FLA prefill/decode/verify on < SM90; MXFP8 uses lossless BF16 Marlin fallback.",
      "5 opt-in SM80/SM86 flags (default OFF): --Tsukinokan-Sglang-sm8x-muse-fused, --Tsukinokan-Sglang-sm8x-verify-mqa, --Tsukinokan-Sglang-sm8x-triton-mqa-logits (fused packed/paged Triton FP8 MQA logits), --Tsukinokan-Sglang-sm8x-p2p-allreduce, and --Tsukinokan-Sglang-sm8x-p2p-allreduce-i8.",
      "Optional slim Dockerfile.sm86: manually triggered via workflow_dispatch build_sm86=true for a CUDA 12.8 JIT + cu128 SM80/SM86 runtime image (default Dockerfile unchanged).",
    ],
  },
  {
    id: "hicache-jit",
    titleZh: "7. 持久化 JIT 与 HiCache L2/L3 稳定性",
    titleEn: "7. Persistent JIT & HiCache L2/L3 Stability",
    bodyZh: [
      "首次无缓存执行 21.4K Prefill 会触发 TileLang QSA 内核 JIT 编译（约 9.3–11.1 秒）。持久化挂载 /root/.cache 后，热态 21.4K 冷 Prefill 稳定达到 5,381–5,477 tok/s（约 3.9 秒）。",
      "启用 HiCache（40GB L2 + NVMe L3 file 历史基准）可跨重启在 1.110s 内召回 21.3K 缓存 token（等效 19,244 tok/s）。在 dev 分支上新增了纯 Rust L3 后端 tsuki_l3，并提供 4 个默认关闭的稳定性开关：load_back 重试上限、write_back 排空超时、辅助池满时仅备份 Full KV，以及仅在准入步推进 L3 预取重试计数。",
    ],
    bodyEn: [
      "First-ever 21.4K prefill triggers TileLang QSA JIT compilation (~9.3–11.1s). Mounting /root/.cache persistently brings warm uncached 21.4K prefill to 5,381–5,477 tok/s (~3.9s).",
      "With HiCache (40GB Host RAM L2 + NVMe L3 file baseline), cold-container recall of 21.3K tokens completes in 1.110s (19,244 tok/s effective). The dev branch adds the pure Rust tsuki_l3 engine plus 4 opt-in stability flags: load_back retry limit, write_back drain timeout, Full-KV-only fallback, and admission-only L3 prefetch retry stepping.",
    ],
  },
  {
    id: "mtp-guide",
    titleZh: "8. MTP (NEXTN) 取舍与自动阈值参数",
    titleEn: "8. MTP (NEXTN) & Auto-Threshold Flag",
    bodyZh: [
      "单路（C1）开启 NEXTN MTP (steps=3) 可显著提升单路生成速度（实测从 115 tok/s 提至 ~160 tok/s）；但 8/16 并发下 verify 开销会拉低总吞吐。",
      "使用新规范参数 --Tsukinokan-Sglang-speculative-adaptive-max-bs N（旧名 --speculative-adaptive-max-bs 保留为弃用别名）：并发 < N 自动开启 MTP，并发 >= N 自动退化为 0 步跳过 draft（SM86 推荐设为 5；MTP 权重仍常驻显存）。",
    ],
    bodyEn: [
      "Enabling NEXTN MTP (steps=3) boosts single-stream (C1) decode from ~115 tok/s to ~160 tok/s, while at c=8/16 draft verification reduces aggregate throughput.",
      "Use the canonical flag --Tsukinokan-Sglang-speculative-adaptive-max-bs N (legacy --speculative-adaptive-max-bs remains as a deprecated alias): runs MTP when batch_size < N and drops drafting to 0 steps when batch_size >= N (N=5 recommended on SM86; MTP weights stay resident in VRAM).",
    ],
    code: "--speculative-algorithm NEXTN --Tsukinokan-Sglang-speculative-adaptive-max-bs 5",
  },
  {
    id: "troubleshooting",
    titleZh: "9. 自检与常见排障",
    titleEn: "9. Preflight & Troubleshooting",
    bodyZh: [
      "消费级 PCIe 多卡运行 --attn-dp-size 2 创建 2 卡 NCCL 子通信域时可能触发 205 CUDA_ERROR_MAP_FAILED。请设置 NCCL_P2P_DISABLE=1 与 NCCL_CUMEM_ENABLE=0（tsukinokan_topology.py 会在纯 PCIe + --attn-dp-size > 1 时自动注入）。",
      "运行 scripts/preflight_check.py 可在启动前校验 SM 架构（dev 面向 SM80+，SM70 提示切换 v100 分支）、TP/EP 对齐与 KV 精度支持。",
    ],
    bodyEn: [
      "When running --attn-dp-size 2 on consumer PCIe GPUs, set NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0 to prevent CUDA error 205 (CUDA_ERROR_MAP_FAILED). tsukinokan_topology.py injects this automatically on PCIe-only --attn-dp-size > 1.",
      "Run scripts/preflight_check.py before launch to validate SM capability (dev targets SM80+; SM70 directs to the v100 branch), TP/EP alignment, and KV cache dtype support.",
    ],
    codeZh: [
      "# 模拟 SM86 自检",
      "python3 scripts/preflight_check.py --simulate-sm 86 --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3",
      "",
      "# 查询已启动的 Rust HTTP OpenAI 兼容接口",
      "curl http://127.0.0.1:19080/v1/models",
    ].join("\n"),
    codeEn: [
      "# Simulate SM86 preflight check",
      "python3 scripts/preflight_check.py --simulate-sm 86 --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3",
      "",
      "# Query the running Rust HTTP OpenAI-compatible API",
      "curl http://127.0.0.1:19080/v1/models",
    ].join("\n"),
  },
  {
    id: "prefill-cuda-graph",
    titleZh: "10. Prefill CUDA Graph 显存策略",
    titleEn: "10. Prefill CUDA Graph Memory Policy",
    bodyZh: [
      "cuda_graph_config.py 的 default_prefill_phase_config() 会依据每卡显存自动为 Prefill CUDA Graph 选择分层档位，同时完整保留 Decode CUDA Graph 加速。",
      "与代码完全一致的分档阈值：<= 16.5 GiB 直接 disabled；未检测到显存（None）或 <= 26.5 GiB（如 RTX 3080 20G / 3090 / 4090）使用 breakable 轻量 4 档 [32, 128, 256, 512]；<= 49.0 GiB（如 V100 32G / A100 40G / L40S）使用 breakable 中档 6 档 [32, 64, 128, 256, 512, 1024]；> 49.0 GiB 使用完整上游 breakable 档位。",
      "可用环境变量 SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1、--disable-prefill-cuda-graph 或 --cuda-graph-bs-prefill 覆盖自动选择；切勿使用 --disable-cuda-graph（会同时关闭 Decode 图）。此外可选开启 --Tsukinokan-Sglang-flashinfer-compact-cg-buffers 回收 FlashInfer CUDA Graph 缓冲显存。",
    ],
    bodyEn: [
      "default_prefill_phase_config() in cuda_graph_config.py selects a Prefill CUDA Graph tier from per-GPU VRAM while keeping Decode CUDA Graph active.",
      "Exact thresholds from code: <= 16.5 GiB is disabled; None or <= 26.5 GiB (e.g. RTX 3080 20G / 3090 / 4090) uses breakable light 4 buckets [32, 128, 256, 512]; <= 49.0 GiB (e.g. V100 32G / A100 40G / L40S) uses breakable medium 6 buckets [32, 64, 128, 256, 512, 1024]; > 49.0 GiB uses full upstream breakable buckets.",
      "Override via SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1, --disable-prefill-cuda-graph, or --cuda-graph-bs-prefill. Never use --disable-cuda-graph (disables Decode graphs too). You can also opt into --Tsukinokan-Sglang-flashinfer-compact-cg-buffers to reclaim FlashInfer CUDA Graph buffer VRAM.",
    ],
    codeZh: [
      "# 按显存自动分层（默认行为，无需额外参数）",
      "",
      "# 完全关闭 Prefill CUDA Graph",
      "--disable-prefill-cuda-graph",
      "",
      "# 手动指定固定档位 + 紧凑 FlashInfer 图缓冲",
      "--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512 \\",
      "  --Tsukinokan-Sglang-flashinfer-compact-cg-buffers",
    ].join("\n"),
    codeEn: [
      "# Auto-tier by VRAM (default behavior, no extra flags needed)",
      "",
      "# Fully disable Prefill CUDA Graph",
      "--disable-prefill-cuda-graph",
      "",
      "# Pin a fixed bucket list + compact FlashInfer CG buffers",
      "--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512 \\",
      "  --Tsukinokan-Sglang-flashinfer-compact-cg-buffers",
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
    slug: "rust-frontend-tsuki-l3-sync-2026",
    guideSlug: TSUKINOKAN_DEFAULTS_SLUG,
    date: "2027-01-01",
    tag: "dev · Rust, L3 & SM8x",
    titleZh: "统一 Rust HTTP 入口、18 个可选开关、tsuki_l3 与 SM80/SM86 算子",
    titleEn: "Rust-Only Frontend, 18 Opt-In Flags, tsuki_l3 & SM80/SM86 Kernels",
    summaryZh:
      "dev 分支全面对齐 Rust HTTP 入口（SGLANG_RUST_SERVER=1），移除 Python 侧 SSE 心跳钩子，同步全部 18 个 --Tsukinokan-Sglang-* 可选开关（默认保持上游行为），上线纯 Rust tsuki_l3 引擎、5 个 SM80/SM86 可选加速开关、Mistral 5 SM80–SM99 自动 Marlin / 免冗余填充索引与可选 Dockerfile.sm86。",
    summaryEn:
      "The dev branch standardizes on the Rust HTTP frontend (SGLANG_RUST_SERVER=1), removes Python SSE keepalive hooks, documents all 18 opt-in --Tsukinokan-Sglang-* flags (upstream behavior by default), and adds pure Rust tsuki_l3, 5 opt-in SM80/SM86 kernel/comm flags, Mistral 5 SM80–SM99 auto-Marlin / unpadded indexer support, and optional Dockerfile.sm86.",
    highlightsZh: [
      "仅 Rust HTTP 入口生效的 4 个参数：--Tsukinokan-Sglang-sse-keepalive-interval-sec、--Tsukinokan-Sglang-ignore-unsupported-web-tools、--Tsukinokan-Sglang-rust-server-auto-workers、--Tsukinokan-Sglang-rust-server-http-workers。",
      "纯 Rust tsuki_l3 后端（rust/sglang-tsuki-l3）：目录级硬配额 max_gb、预分配 Segment、O_DIRECT pread/pwrite、64 分片索引、S3-FIFO/LRU 原地淘汰、BLAKE3 校验与原子 index.snap（已同步 Edition 2024 与 PyO3 0.29 修复）。",
      "5 个默认关闭的 SM80/SM86 可选开关：muse-fused、verify-mqa、triton-mqa-logits（融合 packed/paged FP8 MQA logits）、p2p-allreduce 与 p2p-allreduce-i8。",
      "Mistral 5 SM86 适配与 /dev/shm 保护：SM80–SM99 自动选 marlin、sparse MQA < SM89 复用软件 FP8 E4M3FN、索引器 < SM90 免 32 头填充、SHM 载荷通道增加集体 /dev/shm 空间检查与可选 Dockerfile.sm86。",
    ],
    highlightsEn: [
      "4 Rust-only Tsukinokan flags (require SGLANG_RUST_SERVER=1): --Tsukinokan-Sglang-sse-keepalive-interval-sec, --Tsukinokan-Sglang-ignore-unsupported-web-tools, --Tsukinokan-Sglang-rust-server-auto-workers, and --Tsukinokan-Sglang-rust-server-http-workers.",
      "Pure Rust tsuki_l3 backend (rust/sglang-tsuki-l3): hard max_gb quota, pre-allocated segments, O_DIRECT pread/pwrite, 64-shard index, S3-FIFO/LRU in-place eviction, keyed BLAKE3 MACs, and atomic index.snap (Edition 2024 & PyO3 0.29 ready).",
      "5 opt-in SM80/SM86 flags (default OFF): muse-fused, verify-mqa, triton-mqa-logits (fused packed/paged FP8 MQA logits), p2p-allreduce, and p2p-allreduce-i8.",
      "Mistral 5 SM86 & /dev/shm safety: auto-marlin on SM80–SM99, < SM89 software FP8 E4M3FN in sparse MQA, unpadded < SM90 indexer heads, collective /dev/shm free-space guard, and optional Dockerfile.sm86.",
    ],
    codeZh: [
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
      "  --Tsukinokan-Sglang-flashinfer-compact-cg-buffers \\",
      "  --enable-hierarchical-cache --hicache-size 10 --hicache-storage-backend tsuki_l3 \\",
      "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/nvme/tsuki_l3\",\"max_gb\":200}'",
    ].join("\n"),
    codeEn: [
      "SGLANG_RUST_SERVER=1 \\",
      "python3 -m sglang.launch_server \\",
      "  --model-path /models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \\",
      "  --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \\",
      "  --Tsukinokan-Sglang-sse-keepalive-interval-sec 20 \\",
      "  --Tsukinokan-Sglang-flashinfer-compact-cg-buffers \\",
      "  --enable-hierarchical-cache --hicache-size 10 --hicache-storage-backend tsuki_l3 \\",
      "  --hicache-storage-backend-extra-config '{\"root_dir\":\"/nvme/tsuki_l3\",\"max_gb\":200}'",
    ].join("\n"),
  },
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
