import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  BookOpen,
  Check,
  Copy,
  Github,
  Globe,
  Moon,
  Newspaper,
  Sun,
} from "lucide-react";
import { LANGUAGES, Lang, UI_STRINGS } from "./data/i18n";
import {
  BLOG_POSTS,
  ContextProfile,
  CudaVersion,
  DeployMode,
  DOC_SECTIONS,
  GpuProfile,
  ParallelProfile,
  RELEASE_VERSION,
  buildInstallCommand,
} from "./data/siteData";

type Tab = "home" | "doc" | "blog";
type Theme = "dark" | "light";

declare global {
  interface Window {
    adsbygoogle?: unknown[];
  }
}

function getStoredLang(): Lang {
  try {
    const stored = window.localStorage.getItem("lang");
    if (stored && LANGUAGES.some(({ code }) => code === stored)) {
      return stored as Lang;
    }
  } catch {
    // Fall back to the default language when storage is unavailable.
  }
  return "zh-CN";
}

function getStoredTheme(): Theme {
  try {
    return window.localStorage.getItem("theme") === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

function AdBanner({ label, slotKey }: { label: string; slotKey: string }) {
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
      aria-label={label}
    >
      <div className="ad-zone-header">
        <span className="ad-zone-badge">
          {label}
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
      viewBox="0 0 46 42"
      role="img"
      aria-label="Golden crescent moon and SGLang radix tree mark"
    >
      <path
        className="brand-moon"
        d="M22.4 5.1c-7.1 1.7-12.1 8.2-10.8 15.4 1.1 6.3 6.5 10.9 12.8 11.3a15.2 15.2 0 0 1-8.2 2.4C7.2 34.2.7 27.7.7 20.1S7.2 6 15.3 6c2.5 0 5 .5 7.1 1.5Z"
      />
      <g className="brand-radix">
        <path
          className="brand-branch-line"
          d="M32.8 35v-6.5c0-2.2 1.1-4.2 3-5.3l2.1-1.2c1.5-.9 2.4-2.5 2.4-4.2v-1.7"
        />
        <path
          className="brand-branch-line"
          d="M32.8 28.5c0-2.2-1.1-4.2-3-5.3l-2.1-1.2c-1.5-.9-2.4-2.5-2.4-4.2v-1.7"
        />
        <circle className="brand-node brand-node-solid" cx="40" cy="9.8" r="3.3" />
        <circle className="brand-node" cx="26" cy="9.8" r="3.3" />
        <rect className="brand-terminal" x="29.5" y="34" width="6.6" height="5.3" rx="1.2" />
        <path className="brand-terminal-code" d="m31.3 35.7 1.1 1-1.1 1M34.1 37.7h1" />
      </g>
    </svg>
  );
}

function CodeBlock({
  text,
  title,
  copyLabel,
  copiedLabel,
}: {
  text: string;
  title: string;
  copyLabel: string;
  copiedLabel: string;
}) {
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
          {copied ? copiedLabel : copyLabel}
        </button>
      </div>
      <pre className="command-box">
        <code>{text}</code>
      </pre>
    </div>
  );
}

function BlogView({
  contentIsZh,
  strings,
}: {
  contentIsZh: boolean;
  strings: (typeof UI_STRINGS)[Lang];
}) {
  return (
    <main className="container blog-layout">
      <section className="blog-intro" aria-labelledby="blog-title">
        <div className="hero-eyebrow">
          <span className="eyebrow-dot" />
          TSUKINOKAN STUDIO · RELEASE NOTES
        </div>
        <h1 id="blog-title" className="blog-title">
          {strings.blogTitle}
        </h1>
        <p className="blog-subtitle">
          {strings.blogSub}
        </p>
      </section>

      <div className="blog-post-list">
        {BLOG_POSTS.map((post) => {
          const highlights = contentIsZh ? post.highlightsZh : post.highlightsEn;

          return (
            <article className="blog-card" key={post.slug}>
              <div className="blog-meta">
                <span className="blog-tag">{post.tag}</span>
                <time className="blog-date" dateTime={post.date}>
                  {post.date}
                </time>
              </div>
              <h2>{contentIsZh ? post.titleZh : post.titleEn}</h2>
              <p className="blog-summary">
                {contentIsZh ? post.summaryZh : post.summaryEn}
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
                    {contentIsZh ? post.link.labelZh : post.link.labelEn}
                    <ArrowRight size={15} />
                  </a>
                </p>
              )}
              {post.code && (
                <CodeBlock
                  text={post.code}
                  title={strings.launchCmd}
                  copyLabel={strings.copy}
                  copiedLabel={strings.copied}
                />
              )}
            </article>
          );
        })}
      </div>

      <AdBanner label={strings.adLabel} slotKey="blog-bottom" />
    </main>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("home");
  const [lang, setLang] = useState<Lang>(getStoredLang);
  const [theme, setTheme] = useState<Theme>(getStoredTheme);
  const [languageOpen, setLanguageOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const languageMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const updateHeader = () => setScrolled(window.scrollY > 24);

    updateHeader();
    window.addEventListener("scroll", updateHeader, { passive: true });

    return () => window.removeEventListener("scroll", updateHeader);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem("theme", theme);
    } catch {
      // Theme still applies when storage is unavailable.
    }
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang;
    try {
      window.localStorage.setItem("lang", lang);
    } catch {
      // Language still applies when storage is unavailable.
    }
  }, [lang]);

  useEffect(() => {
    if (!languageOpen) return;

    const handlePointerDown = (event: PointerEvent) => {
      if (!languageMenuRef.current?.contains(event.target as Node)) {
        setLanguageOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setLanguageOpen(false);
    };

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);

    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [languageOpen]);

  const [deploy, setDeploy] = useState<DeployMode>("uv");
  const [cuda, setCuda] = useState<CudaVersion>("cu130");
  const [gpu, setGpu] = useState<GpuProfile>("sm86_4x");
  const [context, setContext] = useState<ContextProfile>("1m_hicache");
  const [parallel, setParallel] = useState<ParallelProfile>("tp4_ep4");

  const command = useMemo(
    () => buildInstallCommand({ deploy, cuda, gpu, context, parallel }),
    [deploy, cuda, gpu, context, parallel]
  );

  const isPythonPkg = deploy === "uv" || deploy === "pip";
  const t = UI_STRINGS[lang];
  const contentIsZh = lang === "zh-CN" || lang === "zh-TW";

  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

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
              <span className="brand-subtitle">月之館 · Tsukinokan-Sglang</span>
            </span>
          </button>

          <nav className="nav-links" aria-label="Primary navigation">
            <button
              type="button"
              className={`nav-btn ${tab === "home" ? "active" : ""}`}
              aria-current={tab === "home" ? "page" : undefined}
              onClick={() => setTab("home")}
            >
              {t.navHome}
            </button>
            <button
              type="button"
              className={`nav-btn nav-doc-btn ${tab === "doc" ? "active" : ""}`}
              aria-current={tab === "doc" ? "page" : undefined}
              onClick={() => setTab("doc")}
            >
              <BookOpen size={15} />
              {t.navDoc}
            </button>
            <button
              type="button"
              className={`nav-btn nav-blog-btn ${tab === "blog" ? "active" : ""}`}
              aria-current={tab === "blog" ? "page" : undefined}
              onClick={() => setTab("blog")}
            >
              <Newspaper size={15} />
              {t.navBlog}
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

            <div className="header-controls">
              <div className="language-picker" ref={languageMenuRef}>
                <button
                  type="button"
                  className="header-icon-btn language-toggle"
                  onClick={() => setLanguageOpen((open) => !open)}
                  aria-label="Change language"
                  aria-haspopup="menu"
                  aria-expanded={languageOpen}
                  aria-controls="language-menu"
                  title="Change language"
                >
                  <Globe size={18} strokeWidth={1.8} />
                </button>
                {languageOpen && (
                  <div id="language-menu" className="language-menu" role="menu">
                    {LANGUAGES.map(({ code, label }) => (
                      <button
                        key={code}
                        type="button"
                        role="menuitemradio"
                        aria-checked={lang === code}
                        className={`language-menu-item ${lang === code ? "active" : ""}`}
                        onClick={() => {
                          setLang(code);
                          setLanguageOpen(false);
                        }}
                      >
                        <span>{label}</span>
                        {lang === code && <Check size={17} strokeWidth={2.6} />}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              <button
                type="button"
                className="header-icon-btn theme-toggle"
                onClick={() => setTheme((current) => (current === "dark" ? "light" : "dark"))}
                aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
                title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              >
                {theme === "dark" ? (
                  <Sun size={18} strokeWidth={1.8} />
                ) : (
                  <Moon size={18} strokeWidth={1.8} />
                )}
              </button>
            </div>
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
                <h1 className="hero-title">{t.heroTitle}</h1>
                <p className="hero-subtitle">{t.heroSubtitle}</p>

                <div className="steps-list">
                  {[
                    { num: 1, title: t.step1Title, desc: t.step1Desc },
                    { num: 2, title: t.step2Title, desc: t.step2Desc },
                    { num: 3, title: t.step3Title, desc: t.step3Desc },
                  ].map((step) => (
                    <div className="step-item" key={step.num}>
                      <div className="step-num">{step.num}</div>
                      <div>
                        <div className="step-title">{step.title}</div>
                        <div className="step-desc">{step.desc}</div>
                      </div>
                    </div>
                  ))}
                </div>

                <button
                  type="button"
                  className="doc-link-btn"
                  onClick={() => setTab("doc")}
                >
                  {t.viewDocs} <ArrowRight size={15} />
                </button>
              </div>

              <div className="selector-card">
                <div className="selector-row">
                  <span className="selector-label">{t.pkgLabel}</span>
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
                    <span className="selector-label">{t.cudaLabel}</span>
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
                      <span className="selector-label">{t.gpuLabel}</span>
                      <div className="pill-group">
                        {(
                          [
                            ["sm86_4x", "4× SM86 (Ampere)"],
                            ["ampere", "Other < SM89 / Legacy"],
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
                      <span className="selector-label">{t.ctxLabel}</span>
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
                      <span className="selector-label">{t.parallelLabel}</span>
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
                <CodeBlock
                  text={command}
                  title={t.runCmd}
                  copyLabel={t.copy}
                  copiedLabel={t.copied}
                />
              </div>
            </div>
          </section>

          <div className="container ad-home-wrap">
            <AdBanner label={t.adLabel} slotKey="home-mid" />
          </div>

          <section className="section-block">
            <div className="container">
              <h2 className="section-heading">
                {t.featuresTitle}
              </h2>
              <p className="section-sub">
                {t.featuresSub}
              </p>

              <div className="features-grid">
                <div className="feature-card">
                  <span className="feature-tag">qwen4_exp.py</span>
                  <h3>{t.feat1Title}</h3>
                  <p>{t.feat1Desc}</p>
                </div>

                <div className="feature-card">
                  <span className="feature-tag">3.96× – 4.87×</span>
                  <h3>{t.feat2Title}</h3>
                  <p>{t.feat2Desc}</p>
                </div>

                <div className="feature-card">
                  <span className="feature-tag">19,244 tok/s</span>
                  <h3>{t.feat3Title}</h3>
                  <p>{t.feat3Desc}</p>
                </div>
              </div>
            </div>
          </section>

          <div className="container ad-home-wrap">
            <AdBanner label={t.adLabel} slotKey="home-mid" />
          </div>
        </main>
      ) : tab === "doc" ? (
        <main className="container docs-layout">
          <aside className="docs-sidebar">
            <div className="docs-sidebar-title">
              {t.docToc}
            </div>
            {DOC_SECTIONS.map((sec) => (
              <button
                key={sec.id}
                type="button"
                className="docs-nav-item"
                onClick={() => scrollToSection(sec.id)}
              >
                {contentIsZh ? sec.titleZh : sec.titleEn}
              </button>
            ))}
          </aside>

          <div className="docs-content">
            {DOC_SECTIONS.map((sec) => (
              <article key={sec.id} id={sec.id} className="doc-card">
                <h2>{contentIsZh ? sec.titleZh : sec.titleEn}</h2>
                {(contentIsZh ? sec.bodyZh : sec.bodyEn).map((para, idx) => (
                  <p key={idx}>{para}</p>
                ))}
                {sec.code && (
                  <CodeBlock
                    text={sec.code}
                    title={t.runCmd}
                    copyLabel={t.copy}
                    copiedLabel={t.copied}
                  />
                )}
              </article>
            ))}
            <AdBanner label={t.adLabel} slotKey="doc-bottom" />
          </div>
        </main>
      ) : (
        <BlogView contentIsZh={contentIsZh} strings={t} />
      )}

      <footer className="site-footer">
        <div className="container footer-main">
          <div className="footer-brand-block">
            <div className="footer-brand-line">
              <BrandMark />
              <span>TSUKINOKAN · Tsukinokan-Sglang</span>
            </div>
            <p>
              {contentIsZh
                ? "面向 < SM89 老架构的 SGLang 推理优化与可复现基准。"
                : "SGLang inference optimizations and reproducible benchmarks for legacy NVIDIA GPUs."}
            </p>
          </div>

          <div className="footer-link-columns">
            <div className="footer-link-column">
              <h2>{contentIsZh ? "站点" : "Sites"}</h2>
              <a href="https://tsukinokan.com/" target="_blank" rel="noreferrer">
                tsukinokan.com
              </a>
              <a href="https://tools.tsukinokan.com/" target="_blank" rel="noreferrer">
                tools.tsukinokan.com
              </a>
              <a href="https://blog.tsukinokan.com/" target="_blank" rel="noreferrer">
                blog.tsukinokan.com
              </a>
            </div>

            <div className="footer-link-column">
              <h2>{contentIsZh ? "项目" : "Project"}</h2>
              <button
                type="button"
                onClick={() => {
                  setTab("doc");
                  scrollToTop();
                }}
              >
                {t.navDoc}
              </button>
              <button
                type="button"
                onClick={() => {
                  setTab("blog");
                  scrollToTop();
                }}
              >
                {t.navBlog}
              </button>
              <a
                href="https://github.com/tsukinokan-studio/Tsukinokan-Sglang"
                target="_blank"
                rel="noreferrer"
              >
                GitHub
              </a>
            </div>
          </div>
        </div>

        <div className="container footer-bottom">
          <span>© 2026 Tsukinokan · Apache-2.0</span>
          <button type="button" className="footer-top-btn" onClick={scrollToTop}>
            {contentIsZh ? "回到顶部 ↑" : "Back to top ↑"}
          </button>
        </div>
      </footer>
    </div>
  );
}
