import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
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
  BranchReleaseInfo,
  BuildBranch,
  CudaVersion,
  DEFAULT_BRANCH_RELEASES,
  DEPLOY_GUIDE,
  DEPLOY_GUIDE_SLUG,
  RUST_FRONTEND_SLUG,
  TSUKI_L3_SLUG,
  TSUKINOKAN_DEFAULTS_SLUG,
  DeployMode,
  DOC_SECTIONS,
  PrefillCudaGraphPreset,
  buildInstallCommand,
  getLocalizedCode,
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

  const ariaLabel =
    label === "ADVERTISEMENT" ? "Advertisement" : label.replace(/^AD \u00b7 /, "");

  return (
    <aside className="ad-zone" aria-label={ariaLabel}>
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

function GuideView({
  contentIsZh,
  strings,
  onBack,
}: {
  contentIsZh: boolean;
  strings: (typeof UI_STRINGS)[Lang];
  onBack: () => void;
}) {
  return (
    <main className="container guide-layout">
      <section className="guide-intro" aria-labelledby="guide-title">
        <button type="button" className="guide-back-btn" onClick={onBack}>
          <ArrowLeft size={14} />
          {contentIsZh ? "返回部署指南" : "Back to Docs"}
        </button>
        <div className="hero-eyebrow">
          <span className="eyebrow-dot" />
          TSUKINOKAN STUDIO · DEPLOYMENT GUIDE
        </div>
        <h1 id="guide-title" className="guide-title">
          {contentIsZh ? DEPLOY_GUIDE.titleZh : DEPLOY_GUIDE.titleEn}
        </h1>
        <p className="guide-subtitle">
          {contentIsZh ? DEPLOY_GUIDE.subtitleZh : DEPLOY_GUIDE.subtitleEn}
        </p>
      </section>

      {DEPLOY_GUIDE.sections.map((sec) => (
        <article key={sec.id} id={sec.id} className="doc-card guide-section">
          <h2>{contentIsZh ? sec.titleZh : sec.titleEn}</h2>
          {(contentIsZh ? sec.bodyZh : sec.bodyEn).map((para, idx) => (
            <p key={idx}>{para}</p>
          ))}
          {sec.link && (
            <div className="guide-link-row">
              <a
                className="doc-link-btn"
                href={sec.link.href}
                target="_blank"
                rel="noreferrer"
              >
                {contentIsZh ? sec.link.labelZh : sec.link.labelEn}
                <ArrowRight size={15} />
              </a>
            </div>
          )}
          {sec.codes?.map((code) => (
            <CodeBlock
              key={contentIsZh ? code.titleZh : code.titleEn}
              text={contentIsZh ? code.codeZh : code.codeEn}
              title={contentIsZh ? code.titleZh : code.titleEn}
              copyLabel={strings.copy}
              copiedLabel={strings.copied}
            />
          ))}
        </article>
      ))}

      <AdBanner label={strings.adLabel} slotKey="guide-bottom" />
    </main>
  );
}

function DocExtras({
  section,
  contentIsZh,
  strings,
}: {
  section: (typeof DOC_SECTIONS)[number];
  contentIsZh: boolean;
  strings: (typeof UI_STRINGS)[Lang];
}) {
  const callout = contentIsZh ? section.calloutZh : section.calloutEn;
  const flagsNote = contentIsZh ? section.flagsNoteZh : section.flagsNoteEn;

  return (
    <>
      {callout && (
        <div className="rust-callout" role="note">
          {callout}
        </div>
      )}
      {section.flagsTable && (
        <div className="table-wrap doc-table-wrap">
          <table className="bench-table flag-table">
            <thead>
              <tr>
                <th>{strings.flagColName}</th>
                <th>{strings.flagColScope}</th>
                <th>{strings.flagColDefault}</th>
                <th>{strings.flagColDesc}</th>
              </tr>
            </thead>
            <tbody>
              {section.flagsTable.map((item) => (
                <tr key={item.flag}>
                  <td className="flag-name-col">
                    <code className="flag-code">{item.flag}</code>
                    {item.legacyAlias && (
                      <div className="flag-alias">
                        {contentIsZh ? "旧别名：" : "Legacy: "}
                        <code>{item.legacyAlias}</code>
                      </div>
                    )}
                  </td>
                  <td>
                    <span
                      className={`scope-badge ${
                        item.scope === "rust-only"
                          ? "scope-badge--rust"
                          : "scope-badge--all"
                      }`}
                    >
                      {item.scope === "rust-only"
                        ? strings.rustOnlyBadge
                        : strings.allFrontendsBadge}
                    </span>
                  </td>
                  <td>
                    <code className="flag-default">{item.defaultValue}</code>
                  </td>
                  <td className="flag-desc-col">
                    {contentIsZh ? item.descZh : item.descEn}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {flagsNote && <p className="doc-table-note">{flagsNote}</p>}
      {section.kvTable && (
        <div className="table-wrap doc-table-wrap">
          <table className="bench-table flag-table">
            <thead>
              <tr>
                <th>{strings.kvColKey}</th>
                <th>{strings.kvColType}</th>
                <th>{strings.kvColDefault}</th>
                <th>{strings.kvColDesc}</th>
              </tr>
            </thead>
            <tbody>
              {section.kvTable.map((item) => (
                <tr key={item.key}>
                  <td>
                    <code className="flag-code">{item.key}</code>
                  </td>
                  <td>
                    <code className="flag-default">{item.type}</code>
                  </td>
                  <td>
                    <code className="flag-default">{item.defaultValue}</code>
                  </td>
                  <td className="flag-desc-col">
                    {contentIsZh ? item.descZh : item.descEn}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function DocArticleView({
  section,
  contentIsZh,
  strings,
  onBack,
}: {
  section: (typeof DOC_SECTIONS)[number];
  contentIsZh: boolean;
  strings: (typeof UI_STRINGS)[Lang];
  onBack: () => void;
}) {
  const secCode = getLocalizedCode(section, contentIsZh);

  return (
    <main className="container guide-layout">
      <section className="guide-intro" aria-labelledby="doc-article-title">
        <button type="button" className="guide-back-btn" onClick={onBack}>
          <ArrowLeft size={14} />
          {contentIsZh ? "返回全部文档" : "Back to Docs"}
        </button>
        <div className="hero-eyebrow">
          <span className="eyebrow-dot" />
          {`TSUKINOKAN STUDIO · #doc/${section.id}`}
        </div>
        <h1 id="doc-article-title" className="guide-title">
          {contentIsZh ? section.titleZh : section.titleEn}
        </h1>
      </section>

      <article className="doc-card guide-section">
        {(contentIsZh ? section.bodyZh : section.bodyEn).map((para, idx) => (
          <p key={idx}>{para}</p>
        ))}
        <DocExtras section={section} contentIsZh={contentIsZh} strings={strings} />
        {secCode && (
          <CodeBlock
            text={secCode}
            title={strings.runCmd}
            copyLabel={strings.copy}
            copiedLabel={strings.copied}
          />
        )}
      </article>

      <AdBanner label={strings.adLabel} slotKey="doc-article-bottom" />
    </main>
  );
}

function BlogView({
  contentIsZh,
  strings,
  onOpenGuide,
}: {
  contentIsZh: boolean;
  strings: (typeof UI_STRINGS)[Lang];
  onOpenGuide: (slug: string) => void;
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
          const postCode = getLocalizedCode(post, contentIsZh);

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
              {post.guideSlug && (
                <div className="blog-guide-row">
                  <button
                    type="button"
                    className="doc-link-btn"
                    onClick={() => post.guideSlug && onOpenGuide(post.guideSlug)}
                  >
                    {contentIsZh ? "阅读完整部署指南" : "Read full deployment guide"}
                    <ArrowRight size={15} />
                  </button>
                </div>
              )}
              {post.link && (
                <p style={{ marginBottom: postCode ? "14px" : 0 }}>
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

function getInitialRoute(): { tab: Tab; slug: string | null } {
  try {
    const h = window.location.hash.replace(/^#\/?/, "").toLowerCase();
    const slash = h.indexOf("/");
    const head = slash === -1 ? h : h.slice(0, slash);
    const slug = slash === -1 ? null : h.slice(slash + 1);
    if (head === "doc" || head === "blog") {
      const validSlug =
        slug === DEPLOY_GUIDE_SLUG || DOC_SECTIONS.some((s) => s.id === slug)
          ? slug
          : null;
      return { tab: head, slug: validSlug };
    }
  } catch {
    // Ignore location access errors.
  }
  return { tab: "home", slug: null };
}

export default function App() {
  const [tab, setTab] = useState<Tab>(() => getInitialRoute().tab);
  const [guideSlug, setGuideSlug] = useState<string | null>(
    () => getInitialRoute().slug
  );
  const [lang, setLang] = useState<Lang>(getStoredLang);
  const [theme, setTheme] = useState<Theme>(getStoredTheme);
  const [languageOpen, setLanguageOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const languageMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    try {
      const targetHash =
        tab === "home"
          ? ""
          : guideSlug
            ? `#${tab}/${guideSlug}`
            : `#${tab}`;
      if (window.location.hash !== targetHash) {
        window.history.replaceState(null, "", targetHash || window.location.pathname + window.location.search);
      }
    } catch {
      // Ignore history errors.
    }
  }, [tab, guideSlug]);

  useEffect(() => {
    const onHashChange = () => {
      const next = getInitialRoute();
      setTab(next.tab);
      setGuideSlug(next.slug);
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

  const [build, setBuild] = useState<BuildBranch>("main");
  const [deploy, setDeploy] = useState<DeployMode>("uv");
  const [cuda, setCuda] = useState<CudaVersion>("cu130");
  const [prefillGraph, setPrefillGraph] = useState<PrefillCudaGraphPreset>("auto");
  const [branchReleases, setBranchReleases] = useState<
    Record<BuildBranch, BranchReleaseInfo>
  >(DEFAULT_BRANCH_RELEASES);

  useEffect(() => {
    let cancelled = false;
    fetch(
      "https://api.github.com/repos/tsukinokan-studio/Tsukinokan-Sglang/releases?per_page=20"
    )
      .then((res) => (res.ok ? res.json() : null))
      .then((items) => {
        if (cancelled || !Array.isArray(items)) return;
        const next: Record<BuildBranch, BranchReleaseInfo> = {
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

  const activeRelease = branchReleases[build];
  const command = useMemo(
    () =>
      buildInstallCommand({
        deploy,
        cuda,
        build,
        prefillGraph,
        whlUrl: activeRelease.whlUrl,
      }),
    [deploy, cuda, build, prefillGraph, activeRelease.whlUrl]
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

  const gotoTab = (nextTab: Tab) => {
    setGuideSlug(null);
    setTab(nextTab);
    scrollToTop();
  };

  const openGuide = (slug: string) => {
    setGuideSlug(slug);
    setTab("doc");
    scrollToTop();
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
              className={`nav-btn nav-doc-btn ${tab === "doc" ? "active" : ""}`}
              aria-current={tab === "doc" ? "page" : undefined}
              onClick={() => gotoTab("doc")}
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
                  TSUKINOKAN · RUST HTTP · SM80+ / SM86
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
                  onClick={() => gotoTab("doc")}
                >
                  {t.viewDocs} <ArrowRight size={15} />
                </button>
              </div>

              <div className="selector-card">
                <div className="selector-row">
                  <span className="selector-label">Build</span>
                  <div className="pill-group">
                    {(
                      [
                        ["main", "main"],
                        ["dev", "dev (Qwen4)"],
                        ["v100", "v100 (SM70)"],
                      ] as const
                    ).map(([key, label]) => (
                      <button
                        key={key}
                        type="button"
                        className={`pill-btn ${build === key ? "active" : ""}`}
                        onClick={() => setBuild(key)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="selector-row">
                  <span className="selector-label">Platform</span>
                  <div className="pill-group">
                    <button type="button" className="pill-btn active">
                      CUDA
                    </button>
                    <button
                      type="button"
                      className="pill-btn"
                      disabled
                      style={{ opacity: 0.45, cursor: "not-allowed" }}
                      title="Coming soon"
                    >
                      ROCm (Soon)
                    </button>
                  </div>
                </div>

                <div className="selector-row">
                  <span className="selector-label">{t.pkgLabel}</span>
                  <div className="pill-group">
                    {(
                      [
                        ["uv", `Python (uv) · ${activeRelease.tag}`],
                        ["pip", "Python (pip)"],
                        ["docker", "Docker"],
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
                    <div className="pill-group">
                      {(
                        [
                          ["cu130", "CUDA 13.0"],
                          ["cu129", "CUDA 12.9"],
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
                )}

                {deploy === "docker" && (
                  <div className="selector-row">
                    <span className="selector-label">{t.prefillGraphLabel}</span>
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
                          className={`pill-btn ${prefillGraph === key ? "active" : ""}`}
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
                    ? "提示：以后仅维护 Rust HTTP 入口（SGLANG_RUST_SERVER=1）；dev 面向 SM80+ 并包含 tsuki_l3，SM70 请选 v100。"
                    : "Note: Only the Rust HTTP frontend (SGLANG_RUST_SERVER=1) is maintained; dev targets SM80+ with tsuki_l3, and SM70 uses v100."}
                </p>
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
                  <span className="feature-tag">SGLANG_RUST_SERVER=1</span>
                  <h3>{t.feat1Title}</h3>
                  <p>{t.feat1Desc}</p>
                </div>

                <div className="feature-card">
                  <span className="feature-tag">SM80+ / &lt; SM89</span>
                  <h3>{t.feat2Title}</h3>
                  <p>{t.feat2Desc}</p>
                </div>

                <div className="feature-card">
                  <span className="feature-tag">tsuki_l3 · Rust</span>
                  <h3>{t.feat3Title}</h3>
                  <p>{t.feat3Desc}</p>
                </div>
              </div>
            </div>
          </section>

          <div className="container ad-home-wrap">
            <AdBanner label={t.adLabel} slotKey="home-bottom" />
          </div>
        </main>
      ) : tab === "doc" && guideSlug === DEPLOY_GUIDE_SLUG ? (
        <GuideView
          contentIsZh={contentIsZh}
          strings={t}
          onBack={() => gotoTab("doc")}
        />
      ) : tab === "doc" &&
        guideSlug &&
        DOC_SECTIONS.some((s) => s.id === guideSlug) ? (
        <DocArticleView
          section={DOC_SECTIONS.find((s) => s.id === guideSlug)!}
          contentIsZh={contentIsZh}
          strings={t}
          onBack={() => gotoTab("doc")}
        />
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
            <div className="guide-entry" style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
              <button
                type="button"
                className="doc-link-btn"
                onClick={() => openGuide(TSUKINOKAN_DEFAULTS_SLUG)}
              >
                {contentIsZh
                  ? "13 个自定义参数与默认行为总览"
                  : "All 13 Custom Flags & Defaults"}
                <ArrowRight size={15} />
              </button>
              <button
                type="button"
                className="doc-link-btn"
                onClick={() => openGuide(RUST_FRONTEND_SLUG)}
              >
                {contentIsZh
                  ? "仅 Rust HTTP 入口可用参数"
                  : "Rust-Only HTTP Frontend Flags"}
                <ArrowRight size={15} />
              </button>
              <button
                type="button"
                className="doc-link-btn"
                onClick={() => openGuide(TSUKI_L3_SLUG)}
              >
                {contentIsZh
                  ? "纯 Rust tsuki_l3 存储引擎"
                  : "Pure Rust tsuki_l3 Engine"}
                <ArrowRight size={15} />
              </button>
              <button
                type="button"
                className="doc-link-btn"
                onClick={() => openGuide(DEPLOY_GUIDE_SLUG)}
              >
                {contentIsZh
                  ? "Qwen4 部署指南"
                  : "Qwen4 Deployment Guide"}
                <ArrowRight size={15} />
              </button>
            </div>
            {DOC_SECTIONS.map((sec) => {
              const secCode = getLocalizedCode(sec, contentIsZh);

              return (
                <article key={sec.id} id={sec.id} className="doc-card">
                  <div className="guide-link-row" style={{ marginTop: 0, marginBottom: 8 }}>
                    <a
                      className="doc-link-btn"
                      href={`#doc/${sec.id}`}
                      onClick={(e) => {
                        e.preventDefault();
                        openGuide(sec.id);
                      }}
                    >
                      {`#doc/${sec.id}`}
                      <ArrowRight size={14} />
                    </a>
                  </div>
                  <h2>{contentIsZh ? sec.titleZh : sec.titleEn}</h2>
                  {(contentIsZh ? sec.bodyZh : sec.bodyEn).map((para, idx) => (
                    <p key={idx}>{para}</p>
                  ))}
                  <DocExtras section={sec} contentIsZh={contentIsZh} strings={t} />
                  {secCode && (
                    <CodeBlock
                      text={secCode}
                      title={t.runCmd}
                      copyLabel={t.copy}
                      copiedLabel={t.copied}
                    />
                  )}
                </article>
              );
            })}
            <AdBanner label={t.adLabel} slotKey="doc-bottom" />
          </div>
        </main>
      ) : (
        <BlogView
          contentIsZh={contentIsZh}
          strings={t}
          onOpenGuide={openGuide}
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
                ? "面向 SM80+ / < SM89 的 SGLang 优化发行版（Rust HTTP 入口 + 纯 Rust tsuki_l3 引擎）。"
                : "Optimized SGLang distribution for SM80+ / < SM89 GPUs (Rust HTTP frontend + pure Rust tsuki_l3)."}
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
                onClick={() => gotoTab("doc")}
              >
                {t.navDoc}
              </button>
              <button
                type="button"
                onClick={() => gotoTab("blog")}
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
