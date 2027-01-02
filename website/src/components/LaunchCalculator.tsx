import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronRight,
  Info,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import {
  BRANCH_ORDER,
  BRANCH_SPECS,
  CUSTOM_FLAGS,
  CustomFlagSpec,
  PrefillCudaGraphPreset,
} from "../data/catalog";
import {
  CustomFlagValues,
  DEFAULT_FLAG_VALUES,
  DEFAULT_LAUNCHER_STATE,
  GPU_PRESETS,
  GPU_PRESET_MAP,
  LauncherState,
  MODEL_PRESETS,
  OutputFormat,
  TOPOLOGY_PRESETS,
  applyGpuPreset,
  applyModelPreset,
  applyTopologyPreset,
  evaluateLauncher,
} from "../data/launcher";
import { UIStrings } from "../data/i18n";
import { CodeBlock } from "./CodeBlock";

type FlagControlMeta =
  | { kind: "bool"; key: keyof CustomFlagValues }
  | {
      kind: "number";
      key: keyof CustomFlagValues;
      min: number;
      max: number;
      step: number;
      suggested: number;
      unit: string;
    };

const FLAG_CONTROLS: Record<string, FlagControlMeta> = {
  "sse-keepalive": {
    kind: "number",
    key: "sseKeepaliveSec",
    min: 0,
    max: 300,
    step: 5,
    suggested: 20,
    unit: "s",
  },
  "ignore-web-tools": { kind: "bool", key: "ignoreWebTools" },
  "rust-auto-workers": { kind: "bool", key: "rustAutoWorkers" },
  "rust-http-workers": {
    kind: "number",
    key: "rustHttpWorkers",
    min: 0,
    max: 128,
    step: 1,
    suggested: 8,
    unit: "threads",
  },
  "sm8x-muse-fused": { kind: "bool", key: "sm8xMuseFused" },
  "sm8x-verify-mqa": { kind: "bool", key: "sm8xVerifyMqa" },
  "sm8x-triton-mqa-logits": { kind: "bool", key: "sm8xTritonMqaLogits" },
  "sm8x-p2p-allreduce": { kind: "bool", key: "sm8xP2pAllreduce" },
  "sm8x-p2p-allreduce-i8": { kind: "bool", key: "sm8xP2pAllreduceI8" },
  "hicache-load-back-retry": {
    kind: "number",
    key: "hicacheLoadBackRetry",
    min: 0,
    max: 32,
    step: 1,
    suggested: 4,
    unit: "x",
  },
  "hicache-drain-timeout": {
    kind: "number",
    key: "hicacheDrainTimeoutMs",
    min: 0,
    max: 5000,
    step: 100,
    suggested: 500,
    unit: "ms",
  },
  "hicache-kv-only": { kind: "bool", key: "hicacheKvOnly" },
  "hicache-l3-retry-admission": { kind: "bool", key: "hicacheL3RetryAdmission" },
  "compact-cg-buffers": { kind: "bool", key: "compactCgBuffers" },
  "lpm-match-cache": { kind: "bool", key: "lpmMatchCache" },
  "shm-req-broadcast": { kind: "bool", key: "shmReqBroadcast" },
  "radix-parallel-threads": {
    kind: "number",
    key: "radixParallelThreads",
    min: 0,
    max: 64,
    step: 1,
    suggested: 4,
    unit: "threads",
  },
  "spec-adaptive-max-bs": {
    kind: "number",
    key: "specAdaptiveMaxBs",
    min: 0,
    max: 64,
    step: 1,
    suggested: 5,
    unit: "bs",
  },
  "v100-py-compat": { kind: "bool", key: "v100PyCompat" },
};

const FLAG_GROUPS = [
  { id: "http", zh: "HTTP 入口与多核", en: "HTTP Frontend & Workers" },
  { id: "sm8x-kernel", zh: "SM80/SM86 算子", en: "SM80/SM86 Kernels" },
  { id: "sm8x-comm", zh: "SM80/SM86 通信", en: "SM80/SM86 Comm" },
  { id: "hicache", zh: "HiCache 稳定性", en: "HiCache Stability" },
  { id: "memory-sched", zh: "显存与调度", en: "VRAM & Scheduler" },
  { id: "spec", zh: "投机解码", en: "Speculative Decoding" },
  { id: "v100", zh: "V100 分支专用", en: "V100 Specific" },
] as const;

export function LaunchCalculator({
  state,
  onChange,
  contentIsZh,
  strings,
  onOpenDoc,
}: {
  state: LauncherState;
  onChange: (next: LauncherState) => void;
  contentIsZh: boolean;
  strings: UIStrings;
  onOpenDoc: (slug: string) => void;
}) {
  const [outputFormat, setOutputFormat] = useState<OutputFormat>("docker");
  const [preflightOpen, setPreflightOpen] = useState(false);

  const evaluation = useMemo(() => evaluateLauncher(state), [state]);
  const branchSpec = BRANCH_SPECS[state.branch];
  const gpuSpec = GPU_PRESET_MAP[state.gpu];

  const outputText =
    outputFormat === "docker"
      ? evaluation.dockerCmd
      : outputFormat === "cli"
        ? evaluation.cliCmd
        : evaluation.composeYaml;

  const outputTitle =
    outputFormat === "docker"
      ? `docker run · :${branchSpec.dockerTag}`
      : outputFormat === "cli"
        ? "python3 -m sglang.launch_server"
        : "docker-compose.yml";

  const setField = <K extends keyof LauncherState>(
    key: K,
    value: LauncherState[K]
  ) => {
    onChange({ ...state, [key]: value });
  };

  const setFlagValue = <K extends keyof CustomFlagValues>(
    key: K,
    value: CustomFlagValues[K]
  ) => {
    onChange({
      ...state,
      flags: {
        ...state.flags,
        [key]: value,
      },
    });
  };

  const toggleFlagSpec = (spec: CustomFlagSpec) => {
    const meta = FLAG_CONTROLS[spec.id];
    if (!meta) return;
    if (meta.kind === "bool") {
      const cur = Boolean(state.flags[meta.key]);
      setFlagValue(meta.key, (!cur) as never);
    } else {
      const cur = Number(state.flags[meta.key]);
      setFlagValue(meta.key, (cur > 0 ? 0 : meta.suggested) as never);
    }
  };

  const resetFlagKey = (key: keyof CustomFlagValues) => {
    setFlagValue(key, DEFAULT_FLAG_VALUES[key] as never);
  };

  const handleReset = () => {
    onChange({
      ...DEFAULT_LAUNCHER_STATE,
      flags: { ...DEFAULT_FLAG_VALUES },
    });
  };

  const errorCount = evaluation.warnings.filter(
    (w) => w.severity === "error"
  ).length;
  const warnCount = evaluation.warnings.filter(
    (w) => w.severity === "warn"
  ).length;

  return (
    <main className="container calc-layout">
      <section className="calc-hero" aria-labelledby="launcher-title">
        <div className="calc-hero-copy">
          <div className="hero-eyebrow">
            <span className="eyebrow-dot" />
            TSUKINOKAN · LAUNCH CALCULATOR
          </div>
          <h1 id="launcher-title" className="calc-title">
            {strings.calcTitle}
          </h1>
          <p className="calc-subtitle">{strings.calcSubtitle}</p>
        </div>
        <div className="calc-hero-actions">
          <button
            type="button"
            className="calc-ghost-btn"
            onClick={() => onOpenDoc("cli-flags-all")}
          >
            {contentIsZh ? "查看参数字典" : "Open CLI Reference"}
            <ArrowRight size={14} />
          </button>
          <button
            type="button"
            className="calc-ghost-btn"
            onClick={handleReset}
          >
            <RotateCcw size={14} />
            {strings.calcReset}
          </button>
        </div>
      </section>

      <div className="calc-grid">
        {/* Left Configurator */}
        <div className="calc-form">
          {/* Step 1: GPU */}
          <section className="calc-card">
            <div className="calc-card-head">
              <h2>
                <span className="calc-step">1</span>
                {contentIsZh ? "选择显卡型号" : "Target GPU"}
              </h2>
              <span className="calc-hint">
                {contentIsZh
                  ? `当前：SM${gpuSpec.sm} · ${gpuSpec.vramGb} GB · Prefill 图 ${gpuSpec.prefillTierZh}`
                  : `SM${gpuSpec.sm} · ${gpuSpec.vramGb} GB · Prefill graph ${gpuSpec.prefillTierEn}`}
              </span>
            </div>
            <div className="calc-option-grid calc-option-grid--4">
              {GPU_PRESETS.map((gpu) => (
                <button
                  key={gpu.id}
                  type="button"
                  className={`calc-choice ${state.gpu === gpu.id ? "active" : ""}`}
                  onClick={() => onChange(applyGpuPreset(state, gpu.id))}
                >
                  <span className="calc-choice-title">{gpu.name}</span>
                  <span className="calc-choice-meta">
                    {contentIsZh ? gpu.archLabelZh : gpu.archLabelEn}
                  </span>
                </button>
              ))}
            </div>
          </section>

          {/* Step 2: Branch / Image */}
          <section className="calc-card">
            <div className="calc-card-head">
              <h2>
                <span className="calc-step">2</span>
                {contentIsZh ? "选择分支与镜像" : "Branch & Image"}
              </h2>
              <span className="calc-hint">
                {branchSpec.cudaLabel} · torch {branchSpec.torchVersion}
              </span>
            </div>
            <div className="calc-option-grid calc-option-grid--2">
              {BRANCH_ORDER.map((id) => {
                const spec = BRANCH_SPECS[id];
                return (
                  <button
                    key={id}
                    type="button"
                    className={`calc-choice calc-choice--tall ${
                      state.branch === id ? "active" : ""
                    }`}
                    onClick={() => setField("branch", id)}
                  >
                    <div className="calc-choice-row">
                      <span className="calc-choice-title">
                        {contentIsZh ? spec.labelZh : spec.labelEn}
                      </span>
                      <span className="calc-mini-badge">:{spec.dockerTag}</span>
                    </div>
                    <span className="calc-choice-meta">
                      {spec.cudaLabel} · FlashInfer {spec.flashinferVersion} ·{" "}
                      {spec.rustSoCount} Rust .so
                    </span>
                    <span className="calc-choice-sub">
                      {contentIsZh ? spec.gpuTargetZh : spec.gpuTargetEn}
                    </span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Step 3: Topology & Parallelism */}
          <section className="calc-card">
            <div className="calc-card-head">
              <h2>
                <span className="calc-step">3</span>
                {contentIsZh ? "卡间拓扑与并行策略" : "Topology & Parallelism"}
              </h2>
              <label className="calc-inline-check">
                <input
                  type="checkbox"
                  checked={state.autoTopology}
                  onChange={(e) => setField("autoTopology", e.target.checked)}
                />
                <span>
                  {contentIsZh ? "自动拓扑调优" : "Auto topology tuning"}
                </span>
              </label>
            </div>
            <div className="calc-option-grid calc-option-grid--3">
              {TOPOLOGY_PRESETS.map((topo) => (
                <button
                  key={topo.id}
                  type="button"
                  className={`calc-choice calc-choice--tall ${
                    state.topology === topo.id ? "active" : ""
                  }`}
                  onClick={() => onChange(applyTopologyPreset(state, topo.id))}
                >
                  <span className="calc-choice-title">
                    {contentIsZh ? topo.labelZh : topo.labelEn}
                  </span>
                  <span className="calc-choice-sub">
                    {contentIsZh ? topo.descZh : topo.descEn}
                  </span>
                </button>
              ))}
            </div>

            <div className="calc-parallel-grid">
              <div className="calc-field">
                <span className="calc-label">
                  {contentIsZh ? "总卡数 (GPUs)" : "Total GPUs"}
                </span>
                <div className="pill-group">
                  {[1, 2, 4, 8].map((n) => (
                    <button
                      key={n}
                      type="button"
                      className={`pill-btn ${state.gpuCount === n ? "active" : ""}`}
                      onClick={() => setField("gpuCount", n)}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>
              <div className="calc-field">
                <span className="calc-label">TP (--tp)</span>
                <div className="pill-group">
                  {[1, 2, 4, 8].map((n) => (
                    <button
                      key={n}
                      type="button"
                      className={`pill-btn ${state.tp === n ? "active" : ""}`}
                      onClick={() => setField("tp", n)}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>
              <div className="calc-field">
                <span className="calc-label">EP (--ep)</span>
                <div className="pill-group">
                  {[1, 2, 4, 8].map((n) => (
                    <button
                      key={n}
                      type="button"
                      className={`pill-btn ${state.ep === n ? "active" : ""}`}
                      onClick={() => setField("ep", n)}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>
              <div className="calc-field">
                <span className="calc-label">Attn-DP</span>
                <div className="pill-group">
                  {[1, 2, 4].map((n) => (
                    <button
                      key={n}
                      type="button"
                      className={`pill-btn ${state.attnDp === n ? "active" : ""}`}
                      onClick={() => setField("attnDp", n)}
                    >
                      {n}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* Step 4: Model preset & base config */}
          <section className="calc-card">
            <div className="calc-card-head">
              <h2>
                <span className="calc-step">4</span>
                {contentIsZh ? "模型预设与基础参数" : "Model Preset & Base Settings"}
              </h2>
            </div>

            <div className="calc-option-grid calc-option-grid--3">
              {MODEL_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className={`calc-choice calc-choice--tall ${
                    state.modelPreset === preset.id ? "active" : ""
                  }`}
                  onClick={() => onChange(applyModelPreset(state, preset.id))}
                >
                  <div className="calc-choice-row">
                    <span className="calc-choice-title">
                      {contentIsZh ? preset.labelZh : preset.labelEn}
                    </span>
                    <span className="calc-mini-badge">
                      {contentIsZh ? preset.tagZh : preset.tagEn}
                    </span>
                  </div>
                  <span className="calc-choice-sub">
                    {contentIsZh ? preset.descZh : preset.descEn}
                  </span>
                </button>
              ))}
            </div>

            <div className="calc-inputs-grid">
              <label className="calc-input-wrap calc-input-wrap--span2">
                <span className="calc-label">
                  {contentIsZh ? "模型路径 / HF Repo" : "Model Path / HF Repo"}
                </span>
                <input
                  type="text"
                  className="calc-input"
                  value={state.modelPath}
                  onChange={(e) => setField("modelPath", e.target.value)}
                />
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">
                  {contentIsZh ? "监听端口" : "Port"}
                </span>
                <input
                  type="number"
                  className="calc-input"
                  value={state.port}
                  min={1}
                  max={65535}
                  onChange={(e) =>
                    setField("port", Number(e.target.value) || 19080)
                  }
                />
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">dtype</span>
                <select
                  className="calc-input"
                  value={state.dtype}
                  onChange={(e) =>
                    setField(
                      "dtype",
                      e.target.value as LauncherState["dtype"]
                    )
                  }
                >
                  <option value="auto">auto</option>
                  <option value="bfloat16">bfloat16</option>
                  <option value="float16">float16</option>
                </select>
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">KV Cache dtype</span>
                <select
                  className="calc-input"
                  value={state.kvCacheDtype}
                  onChange={(e) =>
                    setField(
                      "kvCacheDtype",
                      e.target.value as LauncherState["kvCacheDtype"]
                    )
                  }
                >
                  <option value="auto">auto</option>
                  <option value="fp8_e4m3">fp8_e4m3</option>
                  <option value="fp8_e5m2">fp8_e5m2</option>
                  <option value="bfloat16">bfloat16</option>
                  <option value="float16">float16</option>
                </select>
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">Attention Backend</span>
                <select
                  className="calc-input"
                  value={state.attentionBackend}
                  onChange={(e) =>
                    setField(
                      "attentionBackend",
                      e.target.value as LauncherState["attentionBackend"]
                    )
                  }
                >
                  <option value="auto">auto</option>
                  <option value="triton">triton</option>
                  <option value="flashinfer">flashinfer</option>
                  <option value="sparse_mqa">sparse_mqa</option>
                </select>
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">{strings.prefillGraphLabel}</span>
                <select
                  className="calc-input"
                  value={state.prefillGraph}
                  onChange={(e) =>
                    setField(
                      "prefillGraph",
                      e.target.value as PrefillCudaGraphPreset
                    )
                  }
                >
                  <option value="auto">{strings.prefillGraphAuto}</option>
                  <option value="off">{strings.prefillGraphOff}</option>
                  <option value="light">{strings.prefillGraphLight}</option>
                  <option value="medium">{strings.prefillGraphMedium}</option>
                </select>
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">--mem-fraction-static</span>
                <input
                  type="text"
                  className="calc-input"
                  placeholder={contentIsZh ? "留空默认" : "default"}
                  value={state.memFractionStatic}
                  onChange={(e) =>
                    setField("memFractionStatic", e.target.value)
                  }
                />
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">--context-length</span>
                <input
                  type="text"
                  className="calc-input"
                  placeholder={contentIsZh ? "留空默认" : "default"}
                  value={state.contextLength}
                  onChange={(e) => setField("contextLength", e.target.value)}
                />
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">
                  {contentIsZh ? "宿主机缓存目录" : "Host Cache Dir"}
                </span>
                <input
                  type="text"
                  className="calc-input"
                  value={state.cacheHostDir}
                  onChange={(e) => setField("cacheHostDir", e.target.value)}
                />
              </label>

              <label className="calc-input-wrap">
                <span className="calc-label">
                  {contentIsZh ? "宿主机模型目录" : "Host Models Dir"}
                </span>
                <input
                  type="text"
                  className="calc-input"
                  value={state.modelsHostDir}
                  onChange={(e) => setField("modelsHostDir", e.target.value)}
                />
              </label>
            </div>

            <div className="calc-switch-row">
              <label className="calc-switch-chip">
                <input
                  type="checkbox"
                  checked={branchSpec.rustAlwaysOn ? true : state.rustHttpEnabled}
                  disabled={branchSpec.rustAlwaysOn}
                  onChange={(e) =>
                    setField("rustHttpEnabled", e.target.checked)
                  }
                />
                <span>
                  {branchSpec.rustAlwaysOn
                    ? contentIsZh
                      ? "Rust 已强制常开 (v100 禁传 SGLANG_RUST_SERVER)"
                      : "Rust forced ON (v100 forbids SGLANG_RUST_SERVER)"
                    : "SGLANG_RUST_SERVER=1"}
                </span>
              </label>

              <label className="calc-switch-chip">
                <input
                  type="checkbox"
                  checked={state.bindLocalhost}
                  onChange={(e) => setField("bindLocalhost", e.target.checked)}
                />
                <span>
                  {contentIsZh ? "仅绑定 127.0.0.1 端口" : "Bind 127.0.0.1 only"}
                </span>
              </label>

              <label className="calc-switch-chip">
                <input
                  type="checkbox"
                  checked={state.hiCacheEnabled}
                  onChange={(e) => setField("hiCacheEnabled", e.target.checked)}
                />
                <span>
                  {contentIsZh ? "启用 HiCache L2/L3" : "Enable HiCache L2/L3"}
                </span>
              </label>

              <label className="calc-switch-chip">
                <input
                  type="checkbox"
                  checked={state.specMtpEnabled}
                  onChange={(e) => setField("specMtpEnabled", e.target.checked)}
                />
                <span>
                  {contentIsZh ? "启用 NEXTN MTP" : "Enable NEXTN MTP"}
                </span>
              </label>
            </div>

            {state.hiCacheEnabled && (
              <div className="calc-subpanel">
                <div className="calc-inputs-grid">
                  <label className="calc-input-wrap">
                    <span className="calc-label">--hicache-size (GB)</span>
                    <input
                      type="number"
                      className="calc-input"
                      min={1}
                      max={1024}
                      value={state.hiCacheSizeGb}
                      onChange={(e) =>
                        setField("hiCacheSizeGb", Number(e.target.value) || 10)
                      }
                    />
                  </label>
                  <label className="calc-input-wrap">
                    <span className="calc-label">L3 Backend</span>
                    <select
                      className="calc-input"
                      value={state.l3Backend}
                      onChange={(e) =>
                        setField(
                          "l3Backend",
                          e.target.value as LauncherState["l3Backend"]
                        )
                      }
                    >
                      <option value="none">
                        {contentIsZh ? "仅 L2 内存" : "L2 RAM only"}
                      </option>
                      <option value="tsuki_l3">tsuki_l3 (Rust)</option>
                      <option value="file">file</option>
                    </select>
                  </label>
                  {state.l3Backend !== "none" && (
                    <>
                      <label className="calc-input-wrap">
                        <span className="calc-label">L3 Root Dir</span>
                        <input
                          type="text"
                          className="calc-input"
                          value={state.l3RootDir}
                          onChange={(e) =>
                            setField("l3RootDir", e.target.value)
                          }
                        />
                      </label>
                      {state.l3Backend === "tsuki_l3" && (
                        <label className="calc-input-wrap">
                          <span className="calc-label">max_gb (GiB)</span>
                          <input
                            type="number"
                            className="calc-input"
                            min={1}
                            max={16384}
                            value={state.l3MaxGb}
                            onChange={(e) =>
                              setField("l3MaxGb", Number(e.target.value) || 200)
                            }
                          />
                        </label>
                      )}
                    </>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* Step 5: Custom --Tsukinokan-Sglang-* visual toggles */}
          <section className="calc-card">
            <div className="calc-card-head">
              <h2>
                <span className="calc-step">5</span>
                <SlidersHorizontal size={16} />
                {contentIsZh
                  ? "自定义 --Tsukinokan-Sglang-* 特性开关"
                  : "Custom --Tsukinokan-Sglang-* Feature Toggles"}
              </h2>
              <span className="calc-hint">
                {contentIsZh
                  ? "全部默认关闭，按需勾选"
                  : "All default OFF; opt in as needed"}
              </span>
            </div>

            <div className="calc-flag-groups">
              {FLAG_GROUPS.map((grp) => {
                const items = CUSTOM_FLAGS.filter((f) => f.category === grp.id);
                if (items.length === 0) return null;
                return (
                  <div key={grp.id} className="calc-flag-group">
                    <h3>{contentIsZh ? grp.zh : grp.en}</h3>
                    <div className="calc-flag-list">
                      {items.map((spec) => {
                        const meta = FLAG_CONTROLS[spec.id];
                        const supported = spec.branches.includes(state.branch);
                        const isActive =
                          meta.kind === "bool"
                            ? Boolean(state.flags[meta.key])
                            : Number(state.flags[meta.key]) > 0;
                        const isSm8xOnly =
                          spec.category === "sm8x-kernel" ||
                          spec.category === "sm8x-comm";
                        const isV100Only = spec.category === "v100";

                        return (
                          <div
                            key={spec.id}
                            className={`calc-flag-item ${
                              isActive && supported ? "is-active" : ""
                            } ${!supported ? "is-disabled" : ""}`}
                          >
                            <div className="calc-flag-top">
                              <label className="calc-flag-toggle">
                                <input
                                  type="checkbox"
                                  checked={supported && isActive}
                                  disabled={!supported}
                                  onChange={() => toggleFlagSpec(spec)}
                                />
                                <code className="flag-code">{spec.flag}</code>
                              </label>
                              <div className="calc-flag-badges">
                                {spec.scope === "rust-only" && (
                                  <span className="scope-badge scope-badge--rust">
                                    {strings.rustOnlyBadge}
                                  </span>
                                )}
                                {isSm8xOnly && (
                                  <span className="scope-badge scope-badge--sm8x">
                                    SM80/SM86
                                  </span>
                                )}
                                {isV100Only && (
                                  <span className="scope-badge scope-badge--v100">
                                    V100
                                  </span>
                                )}
                                <span className="scope-badge scope-badge--muted">
                                  {contentIsZh ? "默认关闭" : "Default OFF"}
                                </span>
                              </div>
                            </div>
                            <p className="calc-flag-desc">
                              {contentIsZh ? spec.descZh : spec.descEn}
                            </p>
                            {!supported && (
                              <p className="calc-flag-unsupported">
                                {contentIsZh
                                  ? `仅支持分支：${spec.branches.join(", ")}`
                                  : `Supported on: ${spec.branches.join(", ")}`}
                              </p>
                            )}
                            {supported && meta.kind === "number" && isActive && (
                              <div className="calc-flag-param">
                                <span>{contentIsZh ? "数值：" : "Value:"}</span>
                                <input
                                  type="number"
                                  className="calc-input calc-input--sm"
                                  min={meta.min}
                                  max={meta.max}
                                  step={meta.step}
                                  value={Number(state.flags[meta.key])}
                                  onChange={(e) =>
                                    setFlagValue(
                                      meta.key,
                                      Math.max(
                                        0,
                                        Number(e.target.value) || 0
                                      ) as never
                                    )
                                  }
                                />
                                <span className="calc-hint">{meta.unit}</span>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>

        {/* Sticky Output Workbench */}
        <aside className="calc-output">
          <div className="calc-output-card">
            <div className="calc-output-head">
              <div className="calc-output-title">
                <Sparkles size={15} />
                <span>
                  {contentIsZh ? "实时生成启动命令" : "Generated Command"}
                </span>
              </div>
              <div className="calc-output-status">
                {errorCount > 0 ? (
                  <span className="status-pill status-pill--error">
                    {errorCount} {contentIsZh ? "错误" : "error"}
                  </span>
                ) : warnCount > 0 ? (
                  <span className="status-pill status-pill--warn">
                    {warnCount} {contentIsZh ? "提示" : "warn"}
                  </span>
                ) : (
                  <span className="status-pill status-pill--ok">
                    {contentIsZh ? "配置就绪" : "Ready"}
                  </span>
                )}
              </div>
            </div>

            <div className="pill-group calc-format-tabs">
              {(
                [
                  ["docker", "Docker Run"],
                  ["cli", "Python CLI"],
                  ["compose", "Docker Compose"],
                ] as const
              ).map(([fmt, label]) => (
                <button
                  key={fmt}
                  type="button"
                  className={`pill-btn ${outputFormat === fmt ? "active" : ""}`}
                  onClick={() => setOutputFormat(fmt)}
                >
                  {label}
                </button>
              ))}
            </div>

            {evaluation.warnings.length > 0 && (
              <div className="calc-warnings">
                {evaluation.warnings.map((w) => (
                  <div
                    key={w.code}
                    className={`calc-warning calc-warning--${w.severity}`}
                    role={w.severity === "error" ? "alert" : "note"}
                  >
                    <div className="calc-warning-icon">
                      {w.severity === "error" ? (
                        <ShieldAlert size={15} />
                      ) : w.severity === "warn" ? (
                        <AlertTriangle size={15} />
                      ) : (
                        <Info size={15} />
                      )}
                    </div>
                    <div>
                      <div className="calc-warning-title">
                        {contentIsZh ? w.titleZh : w.titleEn}
                      </div>
                      <div className="calc-warning-detail">
                        {contentIsZh ? w.detailZh : w.detailEn}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {evaluation.activeFlags.length > 0 && (
              <div className="calc-active-chips">
                {evaluation.activeFlags.map((af) => (
                  <button
                    key={af.flag}
                    type="button"
                    className="calc-chip"
                    onClick={() => resetFlagKey(af.key)}
                    title={contentIsZh ? "点击移除该参数" : "Click to remove"}
                  >
                    <code>{af.display}</code>
                    <X size={12} />
                  </button>
                ))}
              </div>
            )}

            <CodeBlock
              text={outputText}
              title={outputTitle}
              badge={branchSpec.cudaStack.toUpperCase()}
              copyLabel={strings.copy}
              copiedLabel={strings.copied}
            />

            <div className="calc-topo-summary">
              <div className="calc-topo-title">
                {contentIsZh
                  ? "tsukinokan_topology.py 运行时自动行为"
                  : "Auto topology actions (tsukinokan_topology.py)"}
              </div>
              <ul>
                {(contentIsZh
                  ? evaluation.autoTopologyNotesZh
                  : evaluation.autoTopologyNotesEn
                ).map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            </div>

            <div className="calc-preflight-wrap">
              <button
                type="button"
                className="calc-preflight-toggle"
                onClick={() => setPreflightOpen((v) => !v)}
              >
                {preflightOpen ? (
                  <ChevronDown size={15} />
                ) : (
                  <ChevronRight size={15} />
                )}
                <span>
                  {contentIsZh
                    ? "启动前自检命令 (preflight_check.py)"
                    : "Preflight Check Command"}
                </span>
              </button>
              {preflightOpen && (
                <CodeBlock
                  text={evaluation.preflightCmd}
                  title="Preflight"
                  copyLabel={strings.copy}
                  copiedLabel={strings.copied}
                  compact
                />
              )}
            </div>
          </div>
        </aside>
      </div>
    </main>
  );
}
