import {
  BRANCH_SPECS,
  BuildBranch,
  CUSTOM_FLAGS,
  PrefillCudaGraphPreset,
} from "./catalog";

export type GpuPresetId =
  | "rtx3080_20g"
  | "rtx3090_24g"
  | "a100_40g"
  | "a100_80g"
  | "rtx4090_24g"
  | "v100_16g"
  | "v100_32g"
  | "h100_80g";

export type TopologyId =
  | "single"
  | "pcie_same_numa"
  | "pcie_cross_numa"
  | "nvlink_2x2_same_numa"
  | "nvlink_2x2_cross_numa"
  | "full_nvlink";

export type ModelPresetId =
  | "generic"
  | "mistral5"
  | "qwen4"
  | "gemma4"
  | "muse_glimmer";

export type OutputFormat = "docker" | "cli" | "compose";

export interface GpuPreset {
  id: GpuPresetId;
  name: string;
  sm: number;
  vramGb: number;
  defaultBranch: BuildBranch;
  archLabelZh: string;
  archLabelEn: string;
  prefillTierZh: string;
  prefillTierEn: string;
}

export interface TopologyPreset {
  id: TopologyId;
  labelZh: string;
  labelEn: string;
  descZh: string;
  descEn: string;
  defaultGpuCount: number;
  minGpuCount: number;
  hasNvlink: boolean;
  isFullNvlink: boolean;
}

export interface ModelPreset {
  id: ModelPresetId;
  labelZh: string;
  labelEn: string;
  tagZh: string;
  tagEn: string;
  defaultModelPath: string;
  descZh: string;
  descEn: string;
}

export interface CustomFlagValues {
  sseKeepaliveSec: number;
  ignoreWebTools: boolean;
  rustAutoWorkers: boolean;
  rustHttpWorkers: number;
  sm8xMuseFused: boolean;
  sm8xVerifyMqa: boolean;
  sm8xTritonMqaLogits: boolean;
  sm8xP2pAllreduce: boolean;
  sm8xP2pAllreduceI8: boolean;
  hicacheLoadBackRetry: number;
  hicacheDrainTimeoutMs: number;
  hicacheKvOnly: boolean;
  hicacheL3RetryAdmission: boolean;
  compactCgBuffers: boolean;
  lpmMatchCache: boolean;
  shmReqBroadcast: boolean;
  radixParallelThreads: number;
  specAdaptiveMaxBs: number;
  v100PyCompat: boolean;
}

export interface LauncherState {
  gpu: GpuPresetId;
  branch: BuildBranch;
  topology: TopologyId;
  gpuCount: number;
  tp: number;
  ep: number;
  attnDp: number;
  modelPreset: ModelPresetId;
  modelPath: string;
  host: string;
  port: number;
  bindLocalhost: boolean;
  cacheHostDir: string;
  modelsHostDir: string;
  dtype: "auto" | "bfloat16" | "float16";
  kvCacheDtype: "auto" | "fp8_e4m3" | "fp8_e5m2" | "bfloat16" | "float16";
  attentionBackend: "auto" | "triton" | "flashinfer" | "sparse_mqa";
  prefillGraph: PrefillCudaGraphPreset;
  rustHttpEnabled: boolean;
  autoTopology: boolean;
  hiCacheEnabled: boolean;
  hiCacheSizeGb: number;
  l3Backend: "none" | "tsuki_l3" | "file";
  l3RootDir: string;
  l3MaxGb: number;
  specMtpEnabled: boolean;
  memFractionStatic: string;
  contextLength: string;
  flags: CustomFlagValues;
}

export interface LauncherWarning {
  severity: "error" | "warn" | "info";
  code: string;
  titleZh: string;
  titleEn: string;
  detailZh: string;
  detailEn: string;
}

export interface LauncherEvaluation {
  dockerCmd: string;
  cliCmd: string;
  composeYaml: string;
  preflightCmd: string;
  warnings: LauncherWarning[];
  autoTopologyNotesZh: string[];
  autoTopologyNotesEn: string[];
  activeFlags: { flag: string; display: string; key: keyof CustomFlagValues }[];
}

export const GPU_PRESETS: GpuPreset[] = [
  {
    id: "rtx3080_20g",
    name: "RTX 3080 20G",
    sm: 86,
    vramGb: 20,
    defaultBranch: "sm86-slim",
    archLabelZh: "Ampere · SM86",
    archLabelEn: "Ampere · SM86",
    prefillTierZh: "轻量 4 档 [32,128,256,512]",
    prefillTierEn: "Light [32,128,256,512]",
  },
  {
    id: "rtx3090_24g",
    name: "RTX 3090 24G",
    sm: 86,
    vramGb: 24,
    defaultBranch: "sm86-slim",
    archLabelZh: "Ampere · SM86",
    archLabelEn: "Ampere · SM86",
    prefillTierZh: "轻量 4 档 [32,128,256,512]",
    prefillTierEn: "Light [32,128,256,512]",
  },
  {
    id: "a100_40g",
    name: "A100 40G",
    sm: 80,
    vramGb: 40,
    defaultBranch: "dev",
    archLabelZh: "Ampere · SM80",
    archLabelEn: "Ampere · SM80",
    prefillTierZh: "中档 6 档 [32..1024]",
    prefillTierEn: "Medium [32..1024]",
  },
  {
    id: "a100_80g",
    name: "A100 80G",
    sm: 80,
    vramGb: 80,
    defaultBranch: "dev",
    archLabelZh: "Ampere · SM80",
    archLabelEn: "Ampere · SM80",
    prefillTierZh: "完整上游档位",
    prefillTierEn: "Full upstream buckets",
  },
  {
    id: "rtx4090_24g",
    name: "RTX 4090 24G",
    sm: 89,
    vramGb: 24,
    defaultBranch: "dev",
    archLabelZh: "Ada · SM89",
    archLabelEn: "Ada · SM89",
    prefillTierZh: "轻量 4 档 [32,128,256,512]",
    prefillTierEn: "Light [32,128,256,512]",
  },
  {
    id: "v100_16g",
    name: "V100 16G",
    sm: 70,
    vramGb: 16,
    defaultBranch: "v100",
    archLabelZh: "Volta · SM70",
    archLabelEn: "Volta · SM70",
    prefillTierZh: "默认关闭 (<=16.5 GiB)",
    prefillTierEn: "Disabled (<=16.5 GiB)",
  },
  {
    id: "v100_32g",
    name: "V100 32G",
    sm: 70,
    vramGb: 32,
    defaultBranch: "v100",
    archLabelZh: "Volta · SM70",
    archLabelEn: "Volta · SM70",
    prefillTierZh: "中档 6 档 [32..1024]",
    prefillTierEn: "Medium [32..1024]",
  },
  {
    id: "h100_80g",
    name: "H100 80G",
    sm: 90,
    vramGb: 80,
    defaultBranch: "dev",
    archLabelZh: "Hopper · SM90",
    archLabelEn: "Hopper · SM90",
    prefillTierZh: "完整上游档位",
    prefillTierEn: "Full upstream buckets",
  },
];

export const TOPOLOGY_PRESETS: TopologyPreset[] = [
  {
    id: "single",
    labelZh: "单卡",
    labelEn: "Single GPU",
    descZh: "单卡无卡间通信",
    descEn: "No inter-GPU collective traffic",
    defaultGpuCount: 1,
    minGpuCount: 1,
    hasNvlink: false,
    isFullNvlink: false,
  },
  {
    id: "pcie_same_numa",
    labelZh: "PCIe 同 NUMA",
    labelEn: "PCIe Same-NUMA",
    descZh: "消费级 / 单 CPU 插槽多卡 PCIe（如 2x/4x 3090）",
    descEn: "Single-socket PCIe rig (e.g. 2x/4x RTX 3090)",
    defaultGpuCount: 4,
    minGpuCount: 2,
    hasNvlink: false,
    isFullNvlink: false,
  },
  {
    id: "pcie_cross_numa",
    labelZh: "PCIe 跨 NUMA",
    labelEn: "PCIe Cross-NUMA",
    descZh: "双路 EPYC / Xeon 跨插槽 PCIe",
    descEn: "Dual-socket PCIe across NUMA nodes",
    defaultGpuCount: 4,
    minGpuCount: 2,
    hasNvlink: false,
    isFullNvlink: false,
  },
  {
    id: "nvlink_2x2_same_numa",
    labelZh: "2×2 NVLink 同 NUMA",
    labelEn: "2×2 NVLink Same-NUMA",
    descZh: "两对桥接 NVLink 同处一个 NUMA（典型双路 3090 桥）",
    descEn: "Two NVLink pairs on the same NUMA node",
    defaultGpuCount: 4,
    minGpuCount: 4,
    hasNvlink: true,
    isFullNvlink: false,
  },
  {
    id: "nvlink_2x2_cross_numa",
    labelZh: "2×2 NVLink 跨 NUMA",
    labelEn: "2×2 NVLink Cross-NUMA",
    descZh: "两对 NVLink 分别挂在不同 CPU 插槽",
    descEn: "Two NVLink pairs spanning two NUMA nodes",
    defaultGpuCount: 4,
    minGpuCount: 4,
    hasNvlink: true,
    isFullNvlink: false,
  },
  {
    id: "full_nvlink",
    labelZh: "全互联 NVLink",
    labelEn: "Full NVLink",
    descZh: "NVSwitch / SXM 全互联拓扑（如 4x/8x A100/H100）",
    descEn: "NVSwitch or full-mesh SXM NVLink",
    defaultGpuCount: 4,
    minGpuCount: 2,
    hasNvlink: true,
    isFullNvlink: true,
  },
];

export const MODEL_PRESETS: ModelPreset[] = [
  {
    id: "generic",
    labelZh: "通用模型",
    labelEn: "Generic Model",
    tagZh: "不绑模型",
    tagEn: "Any",
    defaultModelPath: "/models/<your-model>",
    descZh: "自定义任意 Hugging Face / 本地模型路径",
    descEn: "Use any local or Hugging Face model path",
  },
  {
    id: "mistral5",
    labelZh: "Mistral 5 / DSA",
    labelEn: "Mistral 5 / DSA",
    tagZh: "SM80+ 自动 Marlin",
    tagEn: "Auto Marlin",
    defaultModelPath: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    descZh: "nemotron_shortcut_hook 在 SM80–SM99 自动选择 marlin；可选 Triton MQA logits 加速",
    descEn: "Auto-selects marlin on SM80–SM99; optional fused Triton FP8 MQA logits",
  },
  {
    id: "qwen4",
    labelZh: "Qwen4-35B-A3B",
    labelEn: "Qwen4-35B-A3B",
    tagZh: "需 TP=EP / FP8 KV",
    tagEn: "TP=EP / FP8 KV",
    defaultModelPath: "TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE",
    descZh: "默认开启 --ple-offload-embedding，TP>=4 必须配合 EP=4 避免 512/4=128 量化分组损坏",
    descEn: "PLE offload defaults ON; TP>=4 requires EP=4 to avoid the 512/4=128 group boundary",
  },
  {
    id: "gemma4",
    labelZh: "Gemma 4",
    labelEn: "Gemma 4",
    tagZh: "PLE 按需开启",
    tagEn: "Opt-in PLE",
    defaultModelPath: "/models/gemma-4",
    descZh: "与 Qwen4 不同，Gemma 4 的 PLE 卸载保持默认关闭，可按显存压力手动开启",
    descEn: "Unlike Qwen4, Gemma 4 keeps PLE offload opt-in (default OFF)",
  },
  {
    id: "muse_glimmer",
    labelZh: "Muse Glimmer",
    labelEn: "Muse Glimmer",
    tagZh: "可选融合算子",
    tagEn: "Fused SM8x",
    defaultModelPath: "/models/Muse-Glimmer",
    descZh: "SM80/SM86 可选开启 sm8x-muse-fused 与 P2P AllReduce 加速 sandwich-norm",
    descEn: "Supports opt-in sm8x-muse-fused and P2P AllReduce sandwich-norm on SM80/SM86",
  },
];

export const DEFAULT_FLAG_VALUES: CustomFlagValues = {
  sseKeepaliveSec: 0,
  ignoreWebTools: false,
  rustAutoWorkers: false,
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
};

export const DEFAULT_LAUNCHER_STATE: LauncherState = {
  gpu: "rtx3090_24g",
  branch: "dev",
  topology: "pcie_same_numa",
  gpuCount: 4,
  tp: 4,
  ep: 4,
  attnDp: 1,
  modelPreset: "generic",
  modelPath: "/models/<your-model>",
  host: "0.0.0.0",
  port: 19080,
  bindLocalhost: true,
  cacheHostDir: "./cache/sglang",
  modelsHostDir: "/path/to/models",
  dtype: "auto",
  kvCacheDtype: "auto",
  attentionBackend: "auto",
  prefillGraph: "auto",
  rustHttpEnabled: true,
  autoTopology: true,
  hiCacheEnabled: false,
  hiCacheSizeGb: 10,
  l3Backend: "none",
  l3RootDir: "/nvme/tsuki_l3",
  l3MaxGb: 200,
  specMtpEnabled: false,
  memFractionStatic: "",
  contextLength: "",
  flags: { ...DEFAULT_FLAG_VALUES },
};

export const GPU_PRESET_MAP: Record<GpuPresetId, GpuPreset> = Object.fromEntries(
  GPU_PRESETS.map((g) => [g.id, g])
) as Record<GpuPresetId, GpuPreset>;

export const TOPOLOGY_PRESET_MAP: Record<TopologyId, TopologyPreset> =
  Object.fromEntries(TOPOLOGY_PRESETS.map((t) => [t.id, t])) as Record<
    TopologyId,
    TopologyPreset
  >;

export const MODEL_PRESET_MAP: Record<ModelPresetId, ModelPreset> =
  Object.fromEntries(MODEL_PRESETS.map((m) => [m.id, m])) as Record<
    ModelPresetId,
    ModelPreset
  >;

export function applyGpuPreset(
  state: LauncherState,
  gpuId: GpuPresetId
): LauncherState {
  const gpu = GPU_PRESET_MAP[gpuId];
  const next: LauncherState = {
    ...state,
    gpu: gpuId,
    branch: gpu.defaultBranch,
    flags: { ...state.flags },
  };

  if (gpu.sm === 70) {
    next.rustHttpEnabled = true;
    next.dtype = "float16";
    next.kvCacheDtype = "float16";
    next.attentionBackend = "triton";
    next.flags.sm8xMuseFused = false;
    next.flags.sm8xVerifyMqa = false;
    next.flags.sm8xTritonMqaLogits = false;
    next.flags.sm8xP2pAllreduce = false;
    next.flags.sm8xP2pAllreduceI8 = false;
    next.flags.rustAutoWorkers = false;
  } else {
    next.flags.v100PyCompat = false;
    if (gpu.defaultBranch === "sm86-slim") {
      if (next.attentionBackend === "flashinfer") {
        next.attentionBackend = "triton";
      }
      next.flags.compactCgBuffers = false;
    }
    if (next.dtype === "float16" && gpu.sm >= 80) {
      next.dtype = "auto";
    }
  }
  return next;
}

export function applyModelPreset(
  state: LauncherState,
  presetId: ModelPresetId
): LauncherState {
  const preset = MODEL_PRESET_MAP[presetId];
  const next: LauncherState = {
    ...state,
    modelPreset: presetId,
    modelPath: preset.defaultModelPath,
    flags: { ...state.flags },
  };

  if (presetId === "qwen4") {
    if (next.gpuCount >= 4) {
      next.tp = 4;
      next.ep = 4;
      next.attnDp = 1;
    }
    if (GPU_PRESET_MAP[next.gpu].sm >= 80) {
      next.kvCacheDtype = "fp8_e4m3";
    }
  } else if (presetId === "mistral5") {
    if (GPU_PRESET_MAP[next.gpu].sm >= 80 && GPU_PRESET_MAP[next.gpu].sm < 90) {
      next.flags.sm8xTritonMqaLogits = true;
    }
  } else if (presetId === "muse_glimmer") {
    if (GPU_PRESET_MAP[next.gpu].sm >= 80 && GPU_PRESET_MAP[next.gpu].sm < 90) {
      next.flags.sm8xMuseFused = true;
    }
  }
  return next;
}

export function applyTopologyPreset(
  state: LauncherState,
  topologyId: TopologyId
): LauncherState {
  const topo = TOPOLOGY_PRESET_MAP[topologyId];
  const gpuCount =
    topologyId === "single" ? 1 : Math.max(state.gpuCount, topo.minGpuCount);
  let tp = state.tp;
  let ep = state.ep;
  let attnDp = state.attnDp;
  if (topologyId === "single") {
    tp = 1;
    ep = 1;
    attnDp = 1;
  } else if (tp * attnDp > gpuCount || ep > gpuCount) {
    tp = Math.min(gpuCount, topo.id.startsWith("nvlink_2x2") ? 2 : gpuCount);
    attnDp = topo.id.startsWith("nvlink_2x2") && gpuCount >= 4 ? 2 : 1;
    ep = gpuCount;
  }
  return {
    ...state,
    topology: topologyId,
    gpuCount,
    tp,
    ep,
    attnDp,
    flags: {
      ...state.flags,
      sm8xP2pAllreduce:
        topo.isFullNvlink || topologyId === "single"
          ? false
          : state.flags.sm8xP2pAllreduce,
      sm8xP2pAllreduceI8:
        topo.isFullNvlink || topologyId === "single"
          ? false
          : state.flags.sm8xP2pAllreduceI8,
    },
  };
}

function getFlagSupport(id: string, branch: BuildBranch): boolean {
  const spec = CUSTOM_FLAGS.find((f) => f.id === id);
  return spec ? spec.branches.includes(branch) : false;
}

function shellQuote(val: string): string {
  if (/^[A-Za-z0-9_./:@=+-]+$/.test(val)) return val;
  return `'${val.replace(/'/g, `'\\''`)}'`;
}

function collectActiveFlags(state: LauncherState): {
  flag: string;
  display: string;
  cliArgs: string[];
  key: keyof CustomFlagValues;
}[] {
  const out: {
    flag: string;
    display: string;
    cliArgs: string[];
    key: keyof CustomFlagValues;
  }[] = [];
  const f = state.flags;

  const pushFlag = (
    id: string,
    key: keyof CustomFlagValues,
    value?: string
  ) => {
    const spec = CUSTOM_FLAGS.find((c) => c.id === id);
    if (!spec || !getFlagSupport(id, state.branch)) return;
    if (value === undefined) {
      out.push({ flag: spec.flag, display: spec.flag, cliArgs: [spec.flag], key });
    } else {
      out.push({
        flag: spec.flag,
        display: `${spec.flag} ${value}`,
        cliArgs: [spec.flag, value],
        key,
      });
    }
  };

  if (f.sseKeepaliveSec > 0) {
    pushFlag("sse-keepalive", "sseKeepaliveSec", String(f.sseKeepaliveSec));
  }
  if (f.ignoreWebTools) {
    pushFlag("ignore-web-tools", "ignoreWebTools");
  }
  if (f.rustAutoWorkers) {
    pushFlag("rust-auto-workers", "rustAutoWorkers");
  }
  if (f.rustHttpWorkers > 0) {
    pushFlag("rust-http-workers", "rustHttpWorkers", String(f.rustHttpWorkers));
  }
  if (f.sm8xMuseFused) {
    pushFlag("sm8x-muse-fused", "sm8xMuseFused");
  }
  if (f.sm8xVerifyMqa) {
    pushFlag("sm8x-verify-mqa", "sm8xVerifyMqa");
  }
  if (f.sm8xTritonMqaLogits) {
    pushFlag("sm8x-triton-mqa-logits", "sm8xTritonMqaLogits");
  }
  if (f.sm8xP2pAllreduce) {
    pushFlag("sm8x-p2p-allreduce", "sm8xP2pAllreduce");
  }
  if (f.sm8xP2pAllreduceI8) {
    pushFlag("sm8x-p2p-allreduce-i8", "sm8xP2pAllreduceI8");
  }
  if (f.hicacheLoadBackRetry > 0) {
    pushFlag(
      "hicache-load-back-retry",
      "hicacheLoadBackRetry",
      String(f.hicacheLoadBackRetry)
    );
  }
  if (f.hicacheDrainTimeoutMs > 0) {
    pushFlag(
      "hicache-drain-timeout",
      "hicacheDrainTimeoutMs",
      String(f.hicacheDrainTimeoutMs)
    );
  }
  if (f.hicacheKvOnly) {
    pushFlag("hicache-kv-only", "hicacheKvOnly");
  }
  if (f.hicacheL3RetryAdmission) {
    pushFlag("hicache-l3-retry-admission", "hicacheL3RetryAdmission");
  }
  if (f.compactCgBuffers) {
    pushFlag("compact-cg-buffers", "compactCgBuffers");
  }
  if (f.lpmMatchCache) {
    pushFlag("lpm-match-cache", "lpmMatchCache");
  }
  if (f.shmReqBroadcast) {
    pushFlag("shm-req-broadcast", "shmReqBroadcast");
  }
  if (f.radixParallelThreads > 0) {
    pushFlag(
      "radix-parallel-threads",
      "radixParallelThreads",
      String(f.radixParallelThreads)
    );
  }
  if (f.specAdaptiveMaxBs > 0) {
    pushFlag(
      "spec-adaptive-max-bs",
      "specAdaptiveMaxBs",
      String(f.specAdaptiveMaxBs)
    );
  }
  if (f.v100PyCompat) {
    pushFlag("v100-py-compat", "v100PyCompat");
  }

  return out;
}

export function evaluateLauncher(state: LauncherState): LauncherEvaluation {
  const gpu = GPU_PRESET_MAP[state.gpu];
  const topo = TOPOLOGY_PRESET_MAP[state.topology];
  const spec = BRANCH_SPECS[state.branch];
  const warnings: LauncherWarning[] = [];
  const autoTopologyNotesZh: string[] = [];
  const autoTopologyNotesEn: string[] = [];

  // 1. Hardware vs branch checks
  if (gpu.sm === 70 && state.branch !== "v100") {
    warnings.push({
      severity: "error",
      code: "v100-wrong-branch",
      titleZh: "V100 (SM70) 必须使用 v100 分支与 :v100 镜像",
      titleEn: "V100 (SM70) requires the v100 branch and :v100 image",
      detailZh:
        "dev / sm86-slim / main 基于 PyTorch cu134（CUDA 13.4.1），已移除 sm_70 内核；请切换为 v100 (CUDA 12.8.1 JIT + PyTorch cu126)。",
      detailEn:
        "dev / sm86-slim / main ship PyTorch cu134 (CUDA 13.4.1) without sm_70 kernels. Switch to v100 (CUDA 12.8.1 JIT + PyTorch cu126).",
    });
  } else if (gpu.sm >= 80 && state.branch === "v100") {
    warnings.push({
      severity: "warn",
      code: "non-v100-on-v100",
      titleZh: "SM80+ 显卡误选了 v100 (SM70) 镜像",
      titleEn: "SM80+ GPU selected the v100 (SM70) branch",
      detailZh:
        "v100 镜像面向 Volta SM70 并停用了 sglang-kernel；SM80/SM86 建议改用 sm86-slim 或 dev。",
      detailEn:
        "The v100 image targets Volta SM70 and disables sglang-kernel. Use sm86-slim or dev for SM80/SM86 GPUs.",
    });
  }

  // 2. Rust always-on notice on v100
  if (spec.rustAlwaysOn) {
    warnings.push({
      severity: "info",
      code: "v100-rust-always-on",
      titleZh: "v100 已强制全栈 Rust 化：Rust 开关指令不可用（传 env 会直接报错退出）",
      titleEn: "v100 enforces always-on Rust: Rust toggle envs are removed (startup aborts if set)",
      detailZh:
        "v100/environ.py 的 REMOVED_ENVS 已移除 SGLANG_RUST_SERVER、SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND、SGLANG_RUST_BUILD_MODE、SGLANG_FORCE_PYTHON_MM_PROCESSOR、SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO（设置即被 validate_removed_options 阻断启动）；--Tsukinokan-Sglang-rust-server-auto-workers 亦不可用（内置 E5 自适应）。生成命令已自动省略上述参数。",
      detailEn:
        "v100/environ.py REMOVED_ENVS rejects SGLANG_RUST_SERVER, SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND, SGLANG_RUST_BUILD_MODE, SGLANG_FORCE_PYTHON_MM_PROCESSOR, and SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO at startup (validate_removed_options); --Tsukinokan-Sglang-rust-server-auto-workers is also unavailable (built-in E5 auto-sizing).",
    });
  }

  // 3. Parallelism bounds
  if (state.tp * state.attnDp > state.gpuCount) {
    warnings.push({
      severity: "error",
      code: "tp-dp-exceeds-gpus",
      titleZh: `TP × Attn-DP (${state.tp * state.attnDp}) 超过总卡数 (${state.gpuCount})`,
      titleEn: `TP x Attn-DP (${state.tp * state.attnDp}) exceeds GPU count (${state.gpuCount})`,
      detailZh: "请调低 --tp / --attn-dp-size 或增加总 GPU 数量。",
      detailEn: "Reduce --tp / --attn-dp-size or increase GPU count.",
    });
  }
  if (state.ep > state.gpuCount) {
    warnings.push({
      severity: "error",
      code: "ep-exceeds-gpus",
      titleZh: `EP (${state.ep}) 超过总卡数 (${state.gpuCount})`,
      titleEn: `EP (${state.ep}) exceeds GPU count (${state.gpuCount})`,
      detailZh: "专家并行度 --ep 不得大于分配的 GPU 总数。",
      detailEn: "--ep cannot exceed the number of allocated GPUs.",
    });
  }

  // 4. Qwen4 TP/EP guard
  if (state.modelPreset === "qwen4" && state.tp >= 4 && state.ep === 1) {
    warnings.push({
      severity: "error",
      code: "qwen4-tp4-no-ep",
      titleZh: "Qwen4 开启 TP>=4 时必须同时开启 EP（如 --tp 4 --ep 4）",
      titleEn: "Qwen4 requires EP alongside TP>=4 (e.g. --tp 4 --ep 4)",
      detailZh:
        "moe_intermediate_size=512 在纯 TP=4 下被切为 512/4=128，恰好撞上 AutoRound group_size=128，会损坏 Marlin INT4 反量化并输出乱码。",
      detailEn:
        "Pure TP=4 shards moe_intermediate_size=512 down to 128 == AutoRound group_size, corrupting Marlin INT4 dequantization and producing gibberish.",
    });
  }

  // 5. Slim image vs FlashInfer
  if (state.branch === "sm86-slim" && state.attentionBackend === "flashinfer") {
    warnings.push({
      severity: "error",
      code: "slim-no-flashinfer",
      titleZh: ":sm86-slim 镜像已剥离 FlashInfer",
      titleEn: "FlashInfer is stripped from :sm86-slim",
      detailZh:
        "请将注意力后端改为 triton（或 Mistral 5 使用 sparse_mqa），或切换到全量 :dev 镜像。",
      detailEn:
        "Switch attention backend to triton (or sparse_mqa for Mistral 5), or use the full :dev image.",
    });
  }
  if (state.branch === "sm86-slim" && state.flags.compactCgBuffers) {
    warnings.push({
      severity: "warn",
      code: "slim-compact-cg",
      titleZh: ":sm86-slim 已剥离 FlashInfer，compact-cg-buffers 无实际效果",
      titleEn: "compact-cg-buffers has no effect in :sm86-slim",
      detailZh:
        "该参数仅缩减 FlashInfer CUDA Graph 分页缓冲，建议在全量 :dev 镜像中使用。",
      detailEn:
        "This flag only sizes FlashInfer CUDA Graph buffers. Use :dev if you need FlashInfer.",
    });
  }

  // 6. SM8x P2P AllReduce checks
  if (state.flags.sm8xP2pAllreduce) {
    if (topo.isFullNvlink) {
      warnings.push({
        severity: "warn",
        code: "p2p-on-full-nvlink",
        titleZh: "全互联 NVLink 场景不建议替换 CustomAllReduce",
        titleEn: "P2P AllReduce is not recommended on full NVLink",
        detailZh:
          "full_nvlink=True 时上游 CustomAllReduce / NCCL NVL 本身更快，--Tsukinokan-Sglang-sm8x-p2p-allreduce 主要针对 PCIe 对与混合 2×2 NVLink。",
        detailEn:
          "Upstream CustomAllReduce / NCCL NVL is faster on full NVLink meshes. This flag targets PCIe pairs and 2x2 NVLink rigs.",
      });
    }
    if (state.tp !== 2 && state.tp !== 4) {
      warnings.push({
        severity: "warn",
        code: "p2p-tp-unsupported",
        titleZh: "sm8x-p2p-allreduce 仅支持 TP=2 或 TP=4",
        titleEn: "sm8x-p2p-allreduce supports TP=2 or TP=4 only",
        detailZh: `当前 TP=${state.tp}，运行时将自动回退至 NCCL / 上游默认实现。`,
        detailEn: `Current TP=${state.tp} will fall back to NCCL / upstream default at runtime.`,
      });
    }
    if (gpu.sm !== 80 && gpu.sm !== 86) {
      warnings.push({
        severity: "warn",
        code: "p2p-non-sm8x",
        titleZh: `sm8x-p2p-allreduce 面向 SM80/SM86（当前 SM${gpu.sm}）`,
        titleEn: `sm8x-p2p-allreduce targets SM80/SM86 (current SM${gpu.sm})`,
        detailZh: "在非 Ampere SM80/SM86 GPU 上该开关不会生效或将自动回退。",
        detailEn: "On non-SM80/SM86 GPUs this option is inactive or falls back.",
      });
    }
  }
  if (state.flags.sm8xP2pAllreduceI8) {
    if (!state.flags.sm8xP2pAllreduce) {
      warnings.push({
        severity: "warn",
        code: "p2p-i8-missing-base",
        titleZh: "sm8x-p2p-allreduce-i8 依赖 sm8x-p2p-allreduce",
        titleEn: "sm8x-p2p-allreduce-i8 requires sm8x-p2p-allreduce",
        detailZh: "请同时勾选 --Tsukinokan-Sglang-sm8x-p2p-allreduce 才会启用。",
        detailEn: "Enable --Tsukinokan-Sglang-sm8x-p2p-allreduce for INT8 compression to take effect.",
      });
    } else {
      warnings.push({
        severity: "info",
        code: "p2p-i8-lossy",
        titleZh: "已开启有损 INT8 AllReduce 压缩",
        titleEn: "Lossy INT8 AllReduce compression enabled",
        detailZh:
          "按行对称 INT8 可显著降低 PCIe 等待，但属于有损压缩，建议上线前对目标模型做精度回归对比。",
        detailEn:
          "Per-row symmetric INT8 reduces PCIe wait time but is lossy; validate accuracy on your target workload.",
      });
    }
  }

  // 7. Rust-only flag warnings
  const anyRustOnlyFlag =
    state.flags.sseKeepaliveSec > 0 ||
    state.flags.ignoreWebTools ||
    state.flags.rustAutoWorkers ||
    state.flags.rustHttpWorkers > 0;
  if (!spec.rustAlwaysOn && !state.rustHttpEnabled && anyRustOnlyFlag) {
    warnings.push({
      severity: "error",
      code: "rust-flag-without-rust-server",
      titleZh: "已勾选仅 Rust 入口参数，但未启用 SGLANG_RUST_SERVER=1",
      titleEn: "Rust-only flags enabled without SGLANG_RUST_SERVER=1",
      detailZh:
        "在 dev / sm86-slim / main 上，HTTP 入口相关 --Tsukinokan-Sglang-* 参数仅在 SGLANG_RUST_SERVER=1 时生效。",
      detailEn:
        "On dev / sm86-slim / main, HTTP frontend flags require SGLANG_RUST_SERVER=1.",
    });
  }

  // 8. HiCache L3 note
  if (state.l3Backend === "tsuki_l3" && state.branch === "main") {
    warnings.push({
      severity: "warn",
      code: "tsuki-l3-on-main",
      titleZh: "纯 Rust tsuki_l3 目前优先在 dev / sm86-slim 分支提供",
      titleEn: "Pure Rust tsuki_l3 ships on dev / sm86-slim first",
      detailZh: "如需使用 tsuki_l3，请切换至 dev 或 sm86-slim。",
      detailEn: "Switch to dev or sm86-slim to use the tsuki_l3 backend.",
    });
  }

  // 9. Auto topology notes (mirrors tsukinokan_topology.py)
  if (!state.autoTopology) {
    autoTopologyNotesZh.push(
      "已设置 TSUKINOKAN_AUTO_TOPOLOGY=0：完全关闭自动重排卡与 NCCL 注入。"
    );
    autoTopologyNotesEn.push(
      "TSUKINOKAN_AUTO_TOPOLOGY=0 set: automatic GPU reordering and NCCL tuning disabled."
    );
  } else if (state.topology === "single") {
    autoTopologyNotesZh.push("单卡模式：跳过单机多卡 NCCL / CustomAllReduce 调优。");
    autoTopologyNotesEn.push("Single GPU: skips multi-GPU NCCL / CustomAllReduce tuning.");
  } else {
    autoTopologyNotesZh.push(
      "按实际拓扑自动重排 CUDA_VISIBLE_DEVICES，并注入 NCCL_IB_DISABLE=1、NCCL_SHM_DISABLE=0。"
    );
    autoTopologyNotesEn.push(
      "Reorders CUDA_VISIBLE_DEVICES and sets NCCL_IB_DISABLE=1, NCCL_SHM_DISABLE=0 for single-node multi-GPU."
    );
    if (
      state.topology === "pcie_cross_numa" ||
      state.topology === "nvlink_2x2_cross_numa"
    ) {
      autoTopologyNotesZh.push("跨 NUMA：自动设置 NCCL_MIN_NCHANNELS=4。");
      autoTopologyNotesEn.push("Cross-NUMA: sets NCCL_MIN_NCHANNELS=4.");
    }
    if (topo.hasNvlink) {
      if (state.topology === "nvlink_2x2_same_numa" && state.tp > 2) {
        autoTopologyNotesZh.push(
          "2×2 NVLink 同 NUMA 跨岛 TP=4：保留 NCCL_P2P_LEVEL 未设置，避免强制走错误路径。"
        );
        autoTopologyNotesEn.push(
          "2x2 NVLink same-NUMA cross-island TP>2: leaves NCCL_P2P_LEVEL unset."
        );
      } else {
        autoTopologyNotesZh.push("NVLink 拓扑：自动设置 NCCL_P2P_LEVEL=NVL。");
        autoTopologyNotesEn.push("NVLink topology: sets NCCL_P2P_LEVEL=NVL.");
      }
    }
    if (!topo.hasNvlink && state.attnDp > 1) {
      autoTopologyNotesZh.push(
        "纯 PCIe + --attn-dp-size > 1：自动注入 NCCL_P2P_DISABLE=1、NCCL_CUMEM_ENABLE=0（规避 CUDA 205）。"
      );
      autoTopologyNotesEn.push(
        "PCIe-only with --attn-dp-size > 1: injects NCCL_P2P_DISABLE=1, NCCL_CUMEM_ENABLE=0 (avoids CUDA error 205)."
      );
    }
    const maxIsland = topo.isFullNvlink
      ? state.gpuCount
      : topo.hasNvlink
        ? 2
        : 1;
    if (
      (state.tp > maxIsland || (!topo.hasNvlink && state.tp > 2)) &&
      !(state.flags.sm8xP2pAllreduce && (state.tp === 2 || state.tp === 4))
    ) {
      autoTopologyNotesZh.push(
        "自动禁用上游 CustomAllReduce（TP 超出 NVLink 岛或纯 PCIe TP>2）；如需实验 1-shot/RHD P2P 请开启 sm8x-p2p-allreduce。"
      );
      autoTopologyNotesEn.push(
        "Disables upstream CustomAllReduce (TP exceeds NVLink island or PCIe TP>2); enable sm8x-p2p-allreduce to opt into P2P kernels."
      );
    }
  }

  // Build env vars
  const envList: [string, string][] = [];
  if (!spec.rustAlwaysOn && state.rustHttpEnabled) {
    envList.push(["SGLANG_RUST_SERVER", "1"]);
  }
  if (!state.autoTopology) {
    envList.push(["TSUKINOKAN_AUTO_TOPOLOGY", "0"]);
  }
  if (state.prefillGraph === "off") {
    envList.push(["SGLANG_ENABLE_PREFILL_CUDA_GRAPH", "0"]);
  }

  // Build sglang server CLI args
  const modelArgDocker =
    state.modelPath.startsWith("/") && !state.modelPath.startsWith("/models/")
      ? state.modelPath
      : state.modelPath.includes("/")
        ? state.modelPath
        : `/models/${state.modelPath}`;

  const serverArgs: string[] = [
    `--model-path ${shellQuote(modelArgDocker)}`,
  ];

  if (state.tp > 1) serverArgs.push(`--tp ${state.tp}`);
  if (state.ep > 1) serverArgs.push(`--ep ${state.ep}`);
  if (state.attnDp > 1) serverArgs.push(`--attn-dp-size ${state.attnDp}`);
  if (state.dtype !== "auto") serverArgs.push(`--dtype ${state.dtype}`);
  if (state.kvCacheDtype !== "auto") {
    serverArgs.push(`--kv-cache-dtype ${state.kvCacheDtype}`);
  }
  if (state.attentionBackend !== "auto") {
    serverArgs.push(`--attention-backend ${state.attentionBackend}`);
  }
  if (state.memFractionStatic.trim()) {
    serverArgs.push(`--mem-fraction-static ${state.memFractionStatic.trim()}`);
  }
  if (state.contextLength.trim()) {
    serverArgs.push(`--context-length ${state.contextLength.trim()}`);
  }

  if (state.prefillGraph === "off") {
    serverArgs.push("--disable-prefill-cuda-graph");
  } else if (state.prefillGraph === "light") {
    serverArgs.push(
      "--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512"
    );
  } else if (state.prefillGraph === "medium") {
    serverArgs.push(
      "--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 64 128 256 512 1024"
    );
  }

  if (state.hiCacheEnabled) {
    serverArgs.push(
      `--enable-hierarchical-cache --hicache-size ${state.hiCacheSizeGb}`
    );
    if (state.l3Backend !== "none") {
      const extraCfg =
        state.l3Backend === "tsuki_l3"
          ? JSON.stringify({
              root_dir: state.l3RootDir || "/nvme/tsuki_l3",
              max_gb: state.l3MaxGb || 200,
              o_direct: true,
              eviction: "s3fifo",
            })
          : JSON.stringify({
              file_storage_path: state.l3RootDir || "/nvme/hicache",
            });
      serverArgs.push(
        `--hicache-storage-backend ${state.l3Backend} --hicache-storage-backend-extra-config ${shellQuote(extraCfg)}`
      );
    }
  }

  if (state.specMtpEnabled) {
    serverArgs.push("--speculative-algorithm NEXTN");
  }

  const activeFlags = collectActiveFlags(state);
  for (const af of activeFlags) {
    serverArgs.push(af.cliArgs.map(shellQuote).join(" "));
  }

  serverArgs.push(`--host ${state.host} --port ${state.port}`);

  // Docker run command
  const image = `ghcr.io/tsukinokan-studio/tsukinokan-sglang:${spec.dockerTag}`;
  const hostPortBind = state.bindLocalhost
    ? `127.0.0.1:${state.port}:${state.port}`
    : `${state.port}:${state.port}`;
  const dockerGpuFlag =
    state.topology === "single" ? '--gpus "device=0"' : "--gpus all";

  const dockerLines: string[] = [
    `docker pull ${image}`,
    "",
    `docker run ${dockerGpuFlag} --ipc=host --ulimit memlock=-1 \\`,
  ];
  for (const [k, v] of envList) {
    dockerLines.push(`  -e ${k}=${v} \\`);
  }
  dockerLines.push(`  -p ${hostPortBind} \\`);
  if (modelArgDocker.startsWith("/models")) {
    dockerLines.push(`  -v ${shellQuote(state.modelsHostDir)}:/models:ro \\`);
  }
  dockerLines.push(`  -v ${shellQuote(state.cacheHostDir)}:${spec.cacheMount} \\`);
  if (state.hiCacheEnabled && state.l3Backend !== "none" && state.l3RootDir) {
    dockerLines.push(
      `  -v ${shellQuote(state.l3RootDir)}:${shellQuote(state.l3RootDir)} \\`
    );
  }
  dockerLines.push(`  ${image} \\`);
  dockerLines.push("  python3 -m sglang.launch_server \\");
  serverArgs.forEach((arg, idx) => {
    const isLast = idx === serverArgs.length - 1;
    dockerLines.push(`    ${arg}${isLast ? "" : " \\"}`);
  });

  // Python CLI command
  const cliLines: string[] = [];
  if (envList.length > 0) {
    cliLines.push(envList.map(([k, v]) => `${k}=${v}`).join(" ") + " \\");
  }
  cliLines.push("python3 -m sglang.launch_server \\");
  serverArgs.forEach((arg, idx) => {
    const isLast = idx === serverArgs.length - 1;
    cliLines.push(`  ${arg}${isLast ? "" : " \\"}`);
  });

  // Docker Compose YAML
  const volumes = [`${state.cacheHostDir}:${spec.cacheMount}`];
  if (modelArgDocker.startsWith("/models")) {
    volumes.unshift(`${state.modelsHostDir}:/models:ro`);
  }
  if (state.hiCacheEnabled && state.l3Backend !== "none" && state.l3RootDir) {
    volumes.push(`${state.l3RootDir}:${state.l3RootDir}`);
  }
  const composeLines: string[] = [
    "services:",
    "  sglang:",
    `    image: ${image}`,
    "    ipc: host",
    "    ulimits:",
    "      memlock: -1",
    "    ports:",
    `      - "${hostPortBind}"`,
  ];
  if (envList.length > 0) {
    composeLines.push("    environment:");
    for (const [k, v] of envList) {
      composeLines.push(`      ${k}: "${v}"`);
    }
  }
  composeLines.push("    volumes:");
  for (const vol of volumes) {
    composeLines.push(`      - ${vol}`);
  }
  composeLines.push(
    "    deploy:",
    "      resources:",
    "        reservations:",
    "          devices:",
    "            - driver: nvidia",
    `              count: ${state.topology === "single" ? 1 : state.gpuCount}`,
    "              capabilities: [gpu]",
    "    command:",
    "      - python3",
    "      - -m",
    "      - sglang.launch_server"
  );
  for (const arg of serverArgs) {
    const spaceIdx = arg.indexOf(" ");
    if (spaceIdx === -1) {
      composeLines.push(`      - "${arg}"`);
    } else {
      const k = arg.slice(0, spaceIdx);
      const rest = arg.slice(spaceIdx + 1);
      if (k === "--cuda-graph-backend-prefill") {
        composeLines.push(
          '      - "--cuda-graph-backend-prefill"',
          '      - "breakable"',
          '      - "--cuda-graph-bs-prefill"'
        );
        const bs = rest.replace(/^breakable --cuda-graph-bs-prefill /, "").split(" ");
        for (const n of bs) composeLines.push(`      - "${n}"`);
      } else if (k === "--enable-hierarchical-cache") {
        composeLines.push(
          '      - "--enable-hierarchical-cache"',
          '      - "--hicache-size"',
          `      - "${state.hiCacheSizeGb}"`
        );
      } else if (k === "--hicache-storage-backend") {
        const extraStart = rest.indexOf(" --hicache-storage-backend-extra-config ");
        composeLines.push(
          '      - "--hicache-storage-backend"',
          `      - "${state.l3Backend}"`,
          '      - "--hicache-storage-backend-extra-config"',
          `      - ${rest.slice(extraStart + " --hicache-storage-backend-extra-config ".length)}`
        );
      } else if (k === "--host") {
        composeLines.push(
          '      - "--host"',
          `      - "${state.host}"`,
          '      - "--port"',
          `      - "${state.port}"`
        );
      } else {
        composeLines.push(`      - "${k}"`, `      - "${rest.replace(/^'|'$/g, "")}"`);
      }
    }
  }

  // Preflight check command
  const preflightParts = [`python3 scripts/preflight_check.py --simulate-sm ${gpu.sm}`];
  if (state.tp > 1) preflightParts.push(`--tp ${state.tp}`);
  if (state.ep > 1) preflightParts.push(`--ep ${state.ep}`);
  if (state.kvCacheDtype !== "auto") {
    preflightParts.push(`--kv-cache-dtype ${state.kvCacheDtype}`);
  }
  const cloneBranchFlag = spec.branchName === "main" ? "" : ` -b ${spec.branchName}`;
  const preflightCmd = [
    `git clone${cloneBranchFlag} https://github.com/tsukinokan-studio/Tsukinokan-Sglang.git`,
    "cd Tsukinokan-Sglang",
    preflightParts.join(" "),
  ].join("\n");

  return {
    dockerCmd: dockerLines.join("\n"),
    cliCmd: cliLines.join("\n"),
    composeYaml: composeLines.join("\n"),
    preflightCmd,
    warnings,
    autoTopologyNotesZh,
    autoTopologyNotesEn,
    activeFlags: activeFlags.map(({ flag, display, key }) => ({
      flag,
      display,
      key,
    })),
  };
}
