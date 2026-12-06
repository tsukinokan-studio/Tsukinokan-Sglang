import { useEffect, useMemo, useState } from "react";
import { ArrowRight, Check, Copy, Github, BookOpen, Newspaper } from "lucide-react";
import {
  BLOG_POSTS,
  ContextProfile,
  CudaVersion,
  DeployMode,
  DOC_SECTIONS,
  GpuProfile,
  Lang,
  ParallelProfile,
  RELEASE_VERSION,
  buildInstallCommand,
} from "./data/siteData";

type Tab = "home" | "doc" | "blog";

declare global {
  interface Window {
    adsbygoogle?: unknown[];
  }
}

function AdBanner({ isZh, slotKey }: { isZh: boolean; slotKey: string }) {
  useEffect(() => {
    try {
      (window.adsbygoogle = window.adsbygoogle || []).push({});
    } catch {
      // Ignore AdSense push errors when blocked or in local preview
    }
  }, [slotKey]);

  return (
    <aside
      className="ad-zone"
      aria-label={isZh ? "赞助商广告" : "Sponsored Advertisement"}
    >
      <div className="ad-zone-header">
        <span className="ad-zone-badge">
          {isZh ? "SPONSORED · 广告" : "SPONSORED · AD"}
        </span>
      </div>
      <div className="ad-zone-body">
        <ins
          key={slotKey}
          className="adsbygoogle"
          style={{ display: "block" }}
          data-ad-client="ca-pub-8023731659251282"
          data-ad-slot="4008445927"
          data-ad-format="auto"
          data-full-width-responsive="true"
        />
      </div>
    </aside>
  );
}

function BrandMark() {
  return (
    <svg
      className="brand-mark"
      viewBox="0 0 42 42"
      role="img"
      aria-label="Golden crescent moon and stars"
    >
      <path
        className="brand-moon"
        d="M28.9 5.5c-7.9 1.8-13.4 9.1-12 17.1 1.2 7 7.3 12.1 14.3 12.5a16.8 16.8 0 0 1-9.1 2.6C13.4 37.7 6.1 30.3 6.1 21.4S13.4 5.1 22.1 5.1c2.4 0 4.7.5 6.8 1.4Z"
      />
      <path
        className="brand-star"
        d="m32.7 7.1 1.2 2.7 2.8 1.2-2.8 1.2-1.2 2.8-1.2-2.8-2.8-1.2 2.8-1.2 1.2-2.7Z"
      />
      <circle className="brand-star" cx="35.6" cy="17.8" r="1.25" />
      <circle className="brand-star brand-star-soft" cx="29.9" cy="3.6" r=".85" />
    </svg>
  );
}

function CodeBlock({ text, title = "Run this Command:" }: { text: string; title?: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored if clipboard blocked
    }
  };

  return (
    <div>
      <div className="command-header">
        <span className="command-title">{title}</span>
        <button type="button" className="copy-btn" onClick={handleCopy}>
          {copied ? <Check size={13} /> : <Copy size={13} />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="command-box">
        <code>{text}</code>
      </pre>
    </div>
  );
}

function BlogView({ isZh }: { isZh: boolean }) {
  return (
    <main className="container blog-layout">
      <section className="blog-intro" aria-labelledby="blog-title">
        <div className="hero-eyebrow">
          <span className="eyebrow-dot" />
          TSUKINOKAN STUDIO · RELEASE NOTES
        </div>
        <h1 id="blog-title" className="blog-title">
          {isZh ? "更新与模型" : "Updates & Models"}
        </h1>
        <p className="blog-subtitle">
          {isZh
            ? "发布模型权重、SM86 运行时优化与可复现的消费级多卡基准。"
            : "Release notes for model weights, SM86 runtime optimizations, and reproducible consumer-GPU benchmarks."}
        </p>
      </section>

      <div className="blog-post-list">
        {BLOG_POSTS.map((post) => {
          const highlights = isZh ? post.highlightsZh : post.highlightsEn;

          return (
            <article className="blog-card" key={post.slug}>
              <div className="blog-meta">
                <span className="blog-tag">{post.tag}</span>
                <time className="blog-date" dateTime={post.date}>
                  {post.date}
                </time>
              </div>
              <h2>{isZh ? post.titleZh : post.titleEn}</h2>
              <p className="blog-summary">
                {isZh ? post.summaryZh : post.summaryEn}
              </p>
              <ul className="blog-highlights">
                {highlights.map((highlight) => (
                  <li key={highlight}>{highlight}</li>
                ))}
              </ul>
              {post.link && (
                <p style={{ marginBottom: post.code ? "14px" : 0 }}>
                  <a
                    className="doc-link-btn"
                    href={post.link.href}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {isZh ? post.link.labelZh : post.link.labelEn}
                    <ArrowRight size={15} />
                  </a>
                </p>
              )}
              {post.code && (
                <CodeBlock
                  text={post.code}
                  title={isZh ? "启动命令" : "Launch command"}
                />
              )}
            </article>
          );
        })}
      </div>

      <AdBanner isZh={isZh} slotKey="blog-bottom" />
    </main>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("home");
  const [lang, setLang] = useState<Lang>("zh");
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const updateHeader = () => setScrolled(window.scrollY > 24);

    updateHeader();
    window.addEventListener("scroll", updateHeader, { passive: true });

    return () => window.removeEventListener("scroll", updateHeader);
  }, []);

  const [deploy, setDeploy] = useState<DeployMode>("uv");
  const [cuda, setCuda] = useState<CudaVersion>("cu129");
  const [gpu, setGpu] = useState<GpuProfile>("sm86_4x");
  const [context, setContext] = useState<ContextProfile>("1m_hicache");
  const [parallel, setParallel] = useState<ParallelProfile>("tp4_ep4");

  const command = useMemo(
    () => buildInstallCommand({ deploy, cuda, gpu, context, parallel }),
    [deploy, cuda, gpu, context, parallel]
  );

  const isPythonPkg = deploy === "uv" || deploy === "pip";

  const isZh = lang === "zh";

  const scrollToSection = (id: string) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  return (
    <div>
      <header className={`site-header ${scrolled ? "is-scrolled" : "is-top"}`}>
        <div className="container header-inner">
          <button
            type="button"
            className="brand"
            onClick={() => setTab("home")}
            aria-label="TSUKINOKAN home"
          >
            <BrandMark />
            <span className="brand-copy">
              <span className="brand-name">TSUKINOKAN</span>
              <span className="brand-subtitle">月之館 · SGLang SM86</span>
            </span>
          </button>

          <nav className="nav-links" aria-label="Primary navigation">
            <button
              type="button"
              className={`nav-btn ${tab === "home" ? "active" : ""}`}
              aria-current={tab === "home" ? "page" : undefined}
              onClick={() => setTab("home")}
            >
              {isZh ? "首页" : "Home"}
            </button>
            <button
              type="button"
              className={`nav-btn nav-doc-btn ${tab === "doc" ? "active" : ""}`}
              aria-current={tab === "doc" ? "page" : undefined}
              onClick={() => setTab("doc")}
            >
              <BookOpen size={15} />
              Doc
            </button>
            <button
              type="button"
              className={`nav-btn nav-blog-btn ${tab === "blog" ? "active" : ""}`}
              aria-current={tab === "blog" ? "page" : undefined}
              onClick={() => setTab("blog")}
            >
              <Newspaper size={15} />
              Blog
            </button>
            <a
              className="nav-btn nav-icon-btn"
              href="https://github.com/tsukinokan-studio/Tsukinokan-Sglang"
              target="_blank"
              rel="noreferrer"
              aria-label="GitHub Repository"
            >
              <Github size={16} />
              <span className="nav-label">GitHub</span>
            </a>
            <button
              type="button"
              className="lang-btn"
              onClick={() => setLang(isZh ? "en" : "zh")}
              aria-label={isZh ? "Switch to English" : "切换到中文"}
            >
              <span className={`lang-option ${!isZh ? "active" : ""}`}>EN</span>
              <span className="lang-divider">/</span>
              <span className={`lang-option ${isZh ? "active" : ""}`}>中文</span>
            </button>
          </nav>
        </div>
      </header>

      {tab === "home" ? (
        <main>
          <section className="hero-section">
            <div className="container hero-grid">
              <div>
                <div className="hero-eyebrow">
                  <span className="eyebrow-dot" />
                  TSUKINOKAN · SGLANG SM86
                </div>
                <h1 className="hero-title">
                  {isZh ? (
                    <>
                      几秒内启动 <span className="hero-highlight">SM86 推理服务</span>
                    </>
                  ) : (
                    <>
                      Get Started <span className="hero-highlight">in Seconds</span>
                    </>
                  )}
                </h1>
                <p className="hero-subtitle">
                  {isZh
                    ? "在右侧选择你的部署方式、显卡架构与上下文策略，一键生成适用于 < SM89（Ampere SM86 及老架构 N 卡）的高速 SGLang 启动命令。"
                    : "Select your preferences and run the deployment command. Tsukinokan-Sglang fixes < SM89 fp8e4nv errors and delivers faster FP8 & fused QSA inference on legacy NVIDIA GPUs."}
                </p>

                <div className="steps-list">
                  <div className="step-item">
                    <div className="step-num">1</div>
                    <div>
                      <div className="step-title">
                        {isZh ? "拉取 GHCR 镜像或克隆仓库" : "Pull GHCR image or clone repo"}
                      </div>
                      <div className="step-desc">
                        {isZh
                          ? "预置 3 项 SM86 Triton/QSA 补丁与持久化 JIT 缓存支持。"
                          : "Pre-packaged with SM86 FP8/QSA patches and persistent JIT cache support."}
                      </div>
                    </div>
                  </div>
                  <div className="step-item">
                    <div className="step-num">2</div>
                    <div>
                      <div className="step-title">
                        {isZh ? "一键启动 TP=4 + EP=4 服务" : "Launch the TP=4 + EP=4 server"}
                      </div>
                      <div className="step-desc">
                        {isZh
                          ? "自动守护 Marlin INT4 量化对齐，支持 HiCache 内存与 NVMe 持久化。"
                          : "Guards Marlin INT4 quantization alignment with HiCache RAM/NVMe persistence."}
                      </div>
                    </div>
                  </div>
                  <div className="step-item">
                    <div className="step-num">3</div>
                    <div>
                      <div className="step-title">
                        {isZh ? "接入标准 OpenAI 兼容接口" : "Query the OpenAI-compatible API"}
                      </div>
                      <div className="step-desc">
                        {isZh
                          ? "默认监听 19080 端口，支持 qwen4 工具调用与推理标签解析。"
                          : "Serves on port 19080 with qwen4 tool-call and reasoning parsers."}
                      </div>
                    </div>
                  </div>
                </div>

                <button
                  type="button"
                  className="doc-link-btn"
                  onClick={() => setTab("doc")}
                >
                  {isZh ? "查看完整文档" : "View Documentation"} <ArrowRight size={15} />
                </button>
              </div>

              <div className="selector-card">
                <div className="selector-row">
                  <span className="selector-label">{isZh ? "安装方式" : "Package"}</span>
                  <div className="pill-group">
                    {(
                      [
                        ["uv", `Python (uv) · ${RELEASE_VERSION}`],
                        ["pip", "Python (pip)"],
                        ["docker", "Docker"],
                        ["script", "run_qwen4_rtx30.sh"],
                        ["preflight", "Preflight"],
                      ] as const
                    ).map(([key, label]) => (
                      <button
                        key={key}
                        type="button"
                        className={`pill-btn ${deploy === key ? "active" : ""}`}
                        onClick={() => setDeploy(key)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                {isPythonPkg ? (
                  <div className="selector-row">
                    <span className="selector-label">{isZh ? "CUDA 版本" : "CUDA Version"}</span>
                    <div className="pill-group">
                      {(
                        [
                          ["cu129", "CUDA 12.9"],
                          ["cu130", "CUDA 13.0"],
                        ] as const
                      ).map(([key, label]) => (
                        <button
                          key={key}
                          type="button"
                          className={`pill-btn ${cuda === key ? "active" : ""}`}
                          onClick={() => setCuda(key)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="selector-row">
                      <span className="selector-label">{isZh ? "硬件规格" : "GPU Profile"}</span>
                      <div className="pill-group">
                        {(
                          [
                            ["sm86_4x", "4× SM86 (Ampere)"],
                            ["ampere", isZh ? "其它 < SM89 老卡" : "Other < SM89 / Legacy"],
                          ] as const
                        ).map(([key, label]) => (
                          <button
                            key={key}
                            type="button"
                            className={`pill-btn ${gpu === key ? "active" : ""}`}
                            onClick={() => setGpu(key)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="selector-row">
                      <span className="selector-label">{isZh ? "上下文 & KV" : "Context & KV"}</span>
                      <div className="pill-group">
                        {(
                          [
                            ["1m_hicache", "1M · FP8 E4M3 + HiCache"],
                            ["1m_fp8", "1M · FP8 E4M3"],
                            ["256k_bf16", "256K · BF16"],
                            ["128k_bf16", "128K · BF16"],
                          ] as const
                        ).map(([key, label]) => (
                          <button
                            key={key}
                            type="button"
                            className={`pill-btn ${context === key ? "active" : ""}`}
                            onClick={() => setContext(key)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="selector-row">
                      <span className="selector-label">{isZh ? "并行 / MTP" : "Parallel / MTP"}</span>
                      <div className="pill-group">
                        {(
                          [
                            ["tp4_ep4", "TP4 + EP4"],
                            ["dp2_tp2_ep4", "DP2 + TP2 + EP4"],
                            ["tp4_ep4_mtp", "TP4 + EP4 + NEXTN MTP"],
                          ] as const
                        ).map(([key, label]) => (
                          <button
                            key={key}
                            type="button"
                            className={`pill-btn ${parallel === key ? "active" : ""}`}
                            onClick={() => setParallel(key)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </>
                )}

                <div className="command-divider" />
                <CodeBlock text={command} />
              </div>
            </div>
          </section>

          <div className="container ad-home-wrap">
            <AdBanner isZh={isZh} slotKey="home-mid" />
          </div>

          <section className="section-block">
            <div className="container">
              <h2 className="section-heading">
                {isZh ? "专为 < SM89 老架构打造的底层优化" : "Engineered for < SM89 & Legacy GPUs"}
              </h2>
              <p className="section-sub">
                {isZh
                  ? "无硬件 fp8e4nv 指令同样高速稳定运行，告别编译报错"
                  : "High-speed FP8 & fused QSA inference without Hopper/Ada hardware FP8 tensor cores"}
              </p>

              <div className="features-grid">
                <div className="feature-card">
                  <span className="feature-tag">qwen4_exp.py</span>
                  <h3>{isZh ? "FP8 PLE 整数位解码" : "FP8 PLE Bitwise Decode"}</h3>
                  <p>
                    {isZh
                      ? "在缺少原生 fp8e4nv 的 < SM89 显卡上通过软件 IEEE 754 E4M3FN 位解码，直接解锁 FP8 PLE 锁页内存卸载。"
                      : "Software IEEE 754 FP8 E4M3FN → fp32 → bf16 decoding inside pinned PLE gather for pre-Ada (< SM89) GPUs."}
                  </p>
                </div>

                <div className="feature-card">
                  <span className="feature-tag">3.96× – 4.87×</span>
                  <h3>{isZh ? "融合 Split-KV QSA 内核" : "Fused Split-KV QSA Decode"}</h3>
                  <p>
                    {isZh
                      ? "绕过逐层 compact_kv 显存拷贝，SM86 单层微基准降至 0.047–0.056 ms，同时支持 --kv-cache-dtype fp8_e4m3。"
                      : "Eliminates per-layer compact_kv HBM scratch copies (0.047–0.056 ms/layer) and unlocks fp8_e4m3 KV cache."}
                  </p>
                </div>

                <div className="feature-card">
                  <span className="feature-tag">19,244 tok/s</span>
                  <h3>{isZh ? "HiCache L2/L3 持久化召回" : "HiCache L2/L3 Persistence"}</h3>
                  <p>
                    {isZh
                      ? "支持 40GB 主机 RAM + NVMe 文件后端，容器重启后从 NVMe 召回 21.3K 上下文仅需 1.110s。"
                      : "40GB Host RAM L2 + NVMe L3 file backend recalls 21.3K cached tokens across KV, QSA, and Mamba in 1.110s."}
                  </p>
                </div>
              </div>
            </div>
          </section>

          <div className="container ad-home-wrap">
            <AdBanner isZh={isZh} slotKey="home-mid" />
          </div>
        </main>
      ) : tab === "doc" ? (
        <main className="container docs-layout">
          <aside className="docs-sidebar">
            <div className="docs-sidebar-title">
              {isZh ? "文档目录" : "Documentation"}
            </div>
            {DOC_SECTIONS.map((sec) => (
              <button
                key={sec.id}
                type="button"
                className="docs-nav-item"
                onClick={() => scrollToSection(sec.id)}
              >
                {isZh ? sec.titleZh : sec.titleEn}
              </button>
            ))}
          </aside>

          <div className="docs-content">
            {DOC_SECTIONS.map((sec) => (
              <article key={sec.id} id={sec.id} className="doc-card">
                <h2>{isZh ? sec.titleZh : sec.titleEn}</h2>
                {(isZh ? sec.bodyZh : sec.bodyEn).map((para, idx) => (
                  <p key={idx}>{para}</p>
                ))}
                {sec.code && <CodeBlock text={sec.code} />}
              </article>
            ))}
            <AdBanner isZh={isZh} slotKey="doc-bottom" />
          </div>
        </main>
      ) : (
        <BlogView isZh={isZh} />
      )}

      <footer className="site-footer">
        <div className="container footer-inner">
          <span>Tsukinokan-Sglang · Apache-2.0</span>
          <span>
            <a
              href="https://github.com/tsukinokan-studio/Tsukinokan-Sglang"
              target="_blank"
              rel="noreferrer"
            >
              github.com/tsukinokan-studio/Tsukinokan-Sglang
            </a>
          </span>
        </div>
      </footer>
    </div>
  );
}
