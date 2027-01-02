import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  BookOpen,
  Calculator,
  Check,
  Github,
  Globe,
  Moon,
  Newspaper,
  Sun,
} from "lucide-react";
import { LANGUAGES, Lang, UI_STRINGS } from "./data/i18n";
import {
  BRANCH_ORDER,
  BRANCH_SPECS,
  BranchReleaseInfo,
  BuildBranch,
  DEFAULT_BRANCH_RELEASES,
  DeployMode,
  PrefillCudaGraphPreset,
  buildInstallCommand,
  getReleaseBranchKey,
} from "./data/catalog";
import { BLOG_POSTS, resolveDocId } from "./data/docsData";
import {
  DEFAULT_FLAG_VALUES,
  DEFAULT_LAUNCHER_STATE,
  LauncherState,
} from "./data/launcher";
import { CodeBlock } from "./components/CodeBlock";
import { LaunchCalculator } from "./components/LaunchCalculator";
import { DocsShell } from "./components/DocsShell";

type Tab = "home" | "launcher" | "doc" | "blog";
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
      // Ignore AdSense push errors when blocked or in local preview.
    }
  }, [slotKey]);

  const ariaLabel =
    label === "ADVERTISEMENT"
      ? "Advertisement"
      : label.replace(/^AD \u00b7 /, "");

  return (
    <aside className="ad-zone" aria-label={ariaLabel}>
      <div className="ad-zone-header">
        <span className="ad-zone-badge">{label}</span>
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
        <rect
          className="brand-terminal"
          x="29.5"
          y="34"
          width="6.6"
          height="5.3"
          rx="1.2"
        />
        <path
          className="brand-terminal-code"
          d="m31.3 35.7 1.1 1-1.1 1M34.1 37.7h1"
        />
      </g>
    </svg>
  );
}

function getInitialRoute(): { tab: Tab; docId: string } {
  try {
    const h = window.location.hash.replace(/^#\/?/, "").toLowerCase();
    const slash = h.indexOf("/");
    const head = slash === -1 ? h : h.slice(0, slash);
    const slug = slash === -1 ? null : h.slice(slash + 1);
    if (head === "launcher") {
      return { tab: "launcher", docId: "quickstart" };
    }
    if (head === "doc") {
      return { tab: "doc", docId: resolveDocId(slug) };
    }
    if (head === "blog") {
      return { tab: "blog", docId: "quickstart" };
    }
  } catch {
    // Ignore location access errors.
  }
  return { tab: "home", docId: "quickstart" };
}

function BlogView({
  contentIsZh,
  strings,
  onOpenDoc,
}: {
  contentIsZh: boolean;
  strings: (typeof UI_STRINGS)[Lang];
  onOpenDoc: (slug: string) => void;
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
        <p className="blog-subtitle">{strings.blogSub}</p>
      </section>

      <div className="blog-post-list">
        {BLOG_POSTS.map((post) => {
          const highlights = contentIsZh
            ? post.highlightsZh
            : post.highlightsEn;
          const postCode = contentIsZh ? post.codeZh : post.codeEn;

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
              <div className="blog-actions-row">
                {post.docSlug && (
                  <button
                    type="button"
                    className="doc-link-btn"
                    onClick={() => onOpenDoc(post.docSlug!)}
                  >
                    {contentIsZh ? "查看对应文档" : "Read related docs"}
                    <ArrowRight size={15} />
                  </button>
                )}
                {post.link && (
                  <a
                    className="doc-link-btn"
                    href={post.link.href}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {contentIsZh ? post.link.labelZh : post.link.labelEn}
                    <ArrowRight size={15} />
                  </a>
                )}
              </div>
              {postCode && (
                <CodeBlock
                  text={postCode}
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
  const initialRoute = useMemo(() => getInitialRoute(), []);
  const [tab, setTab] = useState<Tab>(initialRoute.tab);
  const [docId, setDocId] = useState<string>(initialRoute.docId);
  const [lang, setLang] = useState<Lang>(getStoredLang);
  const [theme, setTheme] = useState<Theme>(getStoredTheme);
  const [languageOpen, setLanguageOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const languageMenuRef = useRef<HTMLDivElement>(null);

  const [build, setBuild] = useState<BuildBranch>("dev");
  const [deploy, setDeploy] = useState<DeployMode>("docker");
  const [prefillGraph, setPrefillGraph] =
    useState<PrefillCudaGraphPreset>("auto");
  const [launcherState, setLauncherState] = useState<LauncherState>({
    ...DEFAULT_LAUNCHER_STATE,
    flags: { ...DEFAULT_FLAG_VALUES },
  });

  const [branchReleases, setBranchReleases] = useState<
    Record<"main" | "dev" | "v100", BranchReleaseInfo>
  >(DEFAULT_BRANCH_RELEASES);

  useEffect(() => {
    try {
      const targetHash =
        tab === "home"
          ? ""
          : tab === "launcher"
            ? "#launcher"
            : tab === "doc"
              ? `#doc/${docId}`
              : "#blog";
      if (window.location.hash !== targetHash) {
        window.history.replaceState(
          null,
          "",
          targetHash || window.location.pathname + window.location.search
        );
      }
    } catch {
      // Ignore history errors.
    }
  }, [tab, docId]);

  useEffect(() => {
    const onHashChange = () => {
      const next = getInitialRoute();
      setTab(next.tab);
      setDocId(next.docId);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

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

  useEffect(() => {
    let cancelled = false;
    fetch(
      "https://api.github.com/repos/tsukinokan-studio/Tsukinokan-Sglang/releases?per_page=20"
    )
      .then((res) => (res.ok ? res.json() : null))
      .then((items) => {
        if (cancelled || !Array.isArray(items)) return;
        const next: Record<"main" | "dev" | "v100", BranchReleaseInfo> = {
          ...DEFAULT_BRANCH_RELEASES,
        };
        const findRelease = (pred: (tag: string, pre: boolean) => boolean) => {
          for (const rel of items) {
            const tag = typeof rel?.tag_name === "string" ? rel.tag_name : "";
            const pre = Boolean(rel?.prerelease);
            if (!tag || !pred(tag, pre)) continue;
            const whlAsset = Array.isArray(rel.assets)
              ? rel.assets.find(
                  (a: { name?: string; browser_download_url?: string }) =>
                    typeof a?.name === "string" && a.name.endsWith(".whl")
                )
              : null;
            if (whlAsset?.browser_download_url) {
              return { tag, whlUrl: whlAsset.browser_download_url as string };
            }
          }
          return null;
        };
        const mainRel = findRelease(
          (tag, pre) => !pre && !tag.includes("-dev") && !tag.includes("-v100")
        );
        const devRel = findRelease((tag) => tag.includes("-dev"));
        const v100Rel = findRelease((tag) => tag.includes("-v100"));
        if (mainRel) next.main = mainRel;
        if (devRel) next.dev = devRel;
        if (v100Rel) next.v100 = v100Rel;
        setBranchReleases(next);
      })
      .catch(() => {
        // Keep static fallback release info when offline or rate-limited.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const activeBranchSpec = BRANCH_SPECS[build];
  const activeRelease = branchReleases[getReleaseBranchKey(build)];
  const command = useMemo(
    () =>
      buildInstallCommand({
        deploy,
        build,
        prefillGraph,
        whlUrl: activeRelease.whlUrl,
      }),
    [deploy, build, prefillGraph, activeRelease.whlUrl]
  );

  const isPythonPkg = deploy === "uv" || deploy === "pip";
  const t = UI_STRINGS[lang];
  const contentIsZh = lang === "zh-CN" || lang === "zh-TW";

  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const gotoTab = (nextTab: Tab) => {
    setTab(nextTab);
    scrollToTop();
  };

  const openDoc = (rawSlug: string) => {
    setDocId(resolveDocId(rawSlug));
    setTab("doc");
    scrollToTop();
  };

  const openLauncher = (preset?: Partial<LauncherState>) => {
    if (preset) {
      setLauncherState((prev) => ({
        ...prev,
        ...preset,
        flags: preset.flags
          ? { ...prev.flags, ...preset.flags }
          : { ...prev.flags },
      }));
    }
    setTab("launcher");
    scrollToTop();
  };

  const openLauncherFromQuickStart = () => {
    const preset: Partial<LauncherState> = {
      branch: build,
      prefillGraph,
    };
    if (build === "v100") {
      preset.gpu = "v100_32g";
      preset.dtype = "float16";
      preset.kvCacheDtype = "float16";
      preset.attentionBackend = "triton";
    } else if (build === "sm86-slim") {
      preset.gpu = "rtx3090_24g";
      preset.attentionBackend = "triton";
    }
    openLauncher(preset);
  };

  return (
    <div>
      <header className={`site-header ${scrolled ? "is-scrolled" : "is-top"}`}>
        <div className="container header-inner">
          <button
            type="button"
            className="brand"
            onClick={() => gotoTab("home")}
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
              onClick={() => gotoTab("home")}
            >
              {t.navHome}
            </button>
            <button
              type="button"
              className={`nav-btn nav-calc-btn ${tab === "launcher" ? "active" : ""}`}
              aria-current={tab === "launcher" ? "page" : undefined}
              onClick={() => openLauncher()}
            >
              <Calculator size={15} />
              {t.navLauncher}
            </button>
            <button
              type="button"
              className={`nav-btn nav-doc-btn ${tab === "doc" ? "active" : ""}`}
              aria-current={tab === "doc" ? "page" : undefined}
              onClick={() => openDoc(docId)}
            >
              <BookOpen size={15} />
              {t.navDoc}
            </button>
            <button
              type="button"
              className={`nav-btn nav-blog-btn ${tab === "blog" ? "active" : ""}`}
              aria-current={tab === "blog" ? "page" : undefined}
              onClick={() => gotoTab("blog")}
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
                        className={`language-menu-item ${
                          lang === code ? "active" : ""
                        }`}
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
                onClick={() =>
                  setTheme((current) => (current === "dark" ? "light" : "dark"))
                }
                aria-label={
                  theme === "dark"
                    ? "Switch to light theme"
                    : "Switch to dark theme"
                }
                title={
                  theme === "dark"
                    ? "Switch to light theme"
                    : "Switch to dark theme"
                }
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
                  TSUKINOKAN · DOCKER-FIRST · SM80+ / SM86 / SM70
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

                <div className="hero-cta-row">
                  <button
                    type="button"
                    className="quick-cta-btn"
                    onClick={openLauncherFromQuickStart}
                  >
                    <Calculator size={15} />
                    <span>{t.openCalculator}</span>
                    <ArrowRight size={15} />
                  </button>
                  <button
                    type="button"
                    className="doc-link-btn"
                    onClick={() => openDoc("quickstart")}
                  >
                    {t.viewDocs} <ArrowRight size={15} />
                  </button>
                </div>
              </div>

              <div className="selector-card">
                <div className="selector-row">
                  <span className="selector-label">{t.branchLabel}</span>
                  <div className="pill-group">
                    {BRANCH_ORDER.map((key) => {
                      const spec = BRANCH_SPECS[key];
                      const label =
                        key === "dev"
                          ? "dev (SM80+)"
                          : key === "sm86-slim"
                            ? contentIsZh
                              ? "sm86-slim (30 系精简)"
                              : "sm86-slim"
                            : key === "v100"
                              ? "v100 (SM70)"
                              : "main";
                      return (
                        <button
                          key={key}
                          type="button"
                          className={`pill-btn ${build === key ? "active" : ""}`}
                          onClick={() => setBuild(key)}
                          title={contentIsZh ? spec.summaryZh : spec.summaryEn}
                        >
                          {label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="selector-row">
                  <span className="selector-label">{t.pkgLabel}</span>
                  <div className="pill-group">
                    {(
                      [
                        ["docker", `Docker (${t.dockerRecommended})`],
                        ["uv", `Python (uv) · ${activeRelease.tag}`],
                        ["pip", "Python (pip)"],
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

                {isPythonPkg && (
                  <div className="selector-row">
                    <span className="selector-label">{t.cudaLabel}</span>
                    <div className="stack-chip">
                      <span>{activeBranchSpec.cudaLabel}</span>
                      <span className="stack-chip-sep">·</span>
                      <code>torch {activeBranchSpec.torchVersion}</code>
                    </div>
                  </div>
                )}

                {deploy === "docker" && (
                  <div className="selector-row">
                    <span className="selector-label">
                      {t.prefillGraphLabel}
                    </span>
                    <div className="pill-group">
                      {(
                        [
                          ["auto", t.prefillGraphAuto],
                          ["off", t.prefillGraphOff],
                          ["light", t.prefillGraphLight],
                          ["medium", t.prefillGraphMedium],
                        ] as const
                      ).map(([key, label]) => (
                        <button
                          key={key}
                          type="button"
                          className={`pill-btn ${
                            prefillGraph === key ? "active" : ""
                          }`}
                          onClick={() => setPrefillGraph(key)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div className="command-divider" />
                <p className="selector-note">
                  {contentIsZh
                    ? activeBranchSpec.summaryZh
                    : activeBranchSpec.summaryEn}
                </p>
                <CodeBlock
                  text={command}
                  title={t.runCmd}
                  badge={activeBranchSpec.cudaStack.toUpperCase()}
                  copyLabel={t.copy}
                  copiedLabel={t.copied}
                />

                <button
                  type="button"
                  className="selector-calc-cta"
                  onClick={openLauncherFromQuickStart}
                >
                  <Calculator size={15} />
                  <span>
                    {contentIsZh
                      ? "按显卡、拓扑与自定义参数展开 → 启动计算器"
                      : "Customize GPU, topology & flags in Launch Calculator"}
                  </span>
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>
          </section>

          <div className="container ad-home-wrap">
            <AdBanner label={t.adLabel} slotKey="home-mid" />
          </div>

          <section className="section-block">
            <div className="container">
              <h2 className="section-heading">{t.featuresTitle}</h2>
              <p className="section-sub">{t.featuresSub}</p>

              <div className="features-grid features-grid--4">
                <button
                  type="button"
                  className="feature-card feature-card--link"
                  onClick={() => openLauncher()}
                >
                  <span className="feature-tag">#launcher</span>
                  <h3>{t.feat1Title}</h3>
                  <p>{t.feat1Desc}</p>
                </button>

                <button
                  type="button"
                  className="feature-card feature-card--link"
                  onClick={() => openDoc("quickstart")}
                >
                  <span className="feature-tag">:dev · :sm86-slim · :v100</span>
                  <h3>{t.feat2Title}</h3>
                  <p>{t.feat2Desc}</p>
                </button>

                <button
                  type="button"
                  className="feature-card feature-card--link"
                  onClick={() => openDoc("cli-flags-all")}
                >
                  <span className="feature-tag">--Tsukinokan-Sglang-*</span>
                  <h3>{t.feat3Title}</h3>
                  <p>{t.feat3Desc}</p>
                </button>

                <button
                  type="button"
                  className="feature-card feature-card--link"
                  onClick={() => openDoc("model-mistral5")}
                >
                  <span className="feature-tag">Model Guides</span>
                  <h3>{t.feat4Title}</h3>
                  <p>{t.feat4Desc}</p>
                </button>
              </div>
            </div>
          </section>

          <div className="container ad-home-wrap">
            <AdBanner label={t.adLabel} slotKey="home-bottom" />
          </div>
        </main>
      ) : tab === "launcher" ? (
        <LaunchCalculator
          state={launcherState}
          onChange={setLauncherState}
          contentIsZh={contentIsZh}
          strings={t}
          onOpenDoc={openDoc}
        />
      ) : tab === "doc" ? (
        <DocsShell
          activeDocId={docId}
          contentIsZh={contentIsZh}
          strings={t}
          onSelectDoc={openDoc}
          onOpenLauncher={openLauncher}
        />
      ) : (
        <BlogView
          contentIsZh={contentIsZh}
          strings={t}
          onOpenDoc={openDoc}
        />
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
                ? "面向 SM80+ / SM86 / SM70 的 SGLang 优化发行版（Rust HTTP + 纯 Rust tsuki_l3 + 拓扑自适应）。"
                : "Optimized SGLang distribution for SM80+ / SM86 / SM70 GPUs (Rust HTTP + pure Rust tsuki_l3 + topology auto-tuning)."}
            </p>
          </div>

          <div className="footer-link-columns">
            <div className="footer-link-column">
              <h2>{contentIsZh ? "站点" : "Sites"}</h2>
              <a href="https://tsukinokan.com/" target="_blank" rel="noreferrer">
                tsukinokan.com
              </a>
              <a
                href="https://tools.tsukinokan.com/"
                target="_blank"
                rel="noreferrer"
              >
                tools.tsukinokan.com
              </a>
              <a
                href="https://blog.tsukinokan.com/"
                target="_blank"
                rel="noreferrer"
              >
                blog.tsukinokan.com
              </a>
            </div>

            <div className="footer-link-column">
              <h2>{contentIsZh ? "项目" : "Project"}</h2>
              <button type="button" onClick={() => openLauncher()}>
                {t.navLauncher}
              </button>
              <button type="button" onClick={() => openDoc("quickstart")}>
                {t.navDoc}
              </button>
              <button type="button" onClick={() => gotoTab("blog")}>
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
          <span>© 2027 Tsukinokan · Apache-2.0</span>
          <button
            type="button"
            className="footer-top-btn"
            onClick={scrollToTop}
          >
            {contentIsZh ? "回到顶部 ↑" : "Back to top ↑"}
          </button>
        </div>
      </footer>
    </div>
  );
}
