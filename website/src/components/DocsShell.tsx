import { useMemo, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Calculator,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Search,
} from "lucide-react";
import {
  BENCHMARKS,
  BRANCH_ORDER,
  BRANCH_SPECS,
  CUSTOM_FLAGS,
  FLAG_CATEGORIES,
  FlagCategory,
  TSUKI_L3_EXTRA_CONFIG,
  UPSTREAM_RUST_ONLY_FLAGS,
  V100_REMOVED_RUST_ENVS,
} from "../data/catalog";
import {
  DOC_CATEGORIES,
  DOC_PAGES,
  DocCategoryId,
  DocPage,
} from "../data/docsData";
import { LauncherState } from "../data/launcher";
import { UIStrings } from "../data/i18n";
import { CodeBlock } from "./CodeBlock";

function CopyFlagButton({
  value,
  copyLabel,
  copiedLabel,
}: {
  value: string;
  copyLabel: string;
  copiedLabel: string;
}) {
  const [copied, setCopied] = useState(false);

  const onCopy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Ignore clipboard failures in restricted preview contexts.
    }
  };

  return (
    <button
      type="button"
      className="flag-copy-btn"
      onClick={onCopy}
      title={`${copyLabel}: ${value}`}
      aria-label={`${copyLabel}: ${value}`}
    >
      {copied ? <Check size={12} /> : <Copy size={12} />}
      <span>{copied ? copiedLabel : copyLabel}</span>
    </button>
  );
}

function BranchMatrixWidget({ contentIsZh }: { contentIsZh: boolean }) {
  return (
    <div className="table-wrap doc-table-wrap">
      <table className="bench-table flag-table">
        <thead>
          <tr>
            <th>{contentIsZh ? "分支 / 镜像" : "Branch / Tag"}</th>
            <th>Dockerfile</th>
            <th>{contentIsZh ? "CUDA / PyTorch" : "CUDA / PyTorch"}</th>
            <th>FlashInfer</th>
            <th>Rust .so</th>
            <th>{contentIsZh ? "缓存挂载" : "Cache Mount"}</th>
            <th>{contentIsZh ? "Rust HTTP 默认" : "Rust HTTP Default"}</th>
          </tr>
        </thead>
        <tbody>
          {BRANCH_ORDER.map((id) => {
            const spec = BRANCH_SPECS[id];
            return (
              <tr key={id}>
                <td className="runtime-col">
                  <div>{contentIsZh ? spec.labelZh : spec.labelEn}</div>
                  <code className="flag-alias">:{spec.dockerTag}</code>
                </td>
                <td>
                  <code className="flag-default">{spec.dockerfile}</code>
                </td>
                <td className="flag-desc-col">
                  <div>{spec.cudaLabel}</div>
                  <code className="flag-alias">torch {spec.torchVersion}</code>
                </td>
                <td>
                  <code className="flag-default">{spec.flashinferVersion}</code>
                </td>
                <td>{spec.rustSoCount}</td>
                <td>
                  <code className="flag-code">{spec.cacheMount}</code>
                </td>
                <td>
                  <span
                    className={`scope-badge ${
                      spec.rustAlwaysOn
                        ? "scope-badge--v100"
                        : "scope-badge--all"
                    }`}
                  >
                    {spec.rustAlwaysOn
                      ? contentIsZh
                        ? "强制常开 (禁传旧 env)"
                        : "Forced ON (env removed)"
                      : "SGLANG_RUST_SERVER=1"}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function FlagsTableWidget({
  rustOnlyMode,
  contentIsZh,
  strings,
}: {
  rustOnlyMode: boolean;
  contentIsZh: boolean;
  strings: UIStrings;
}) {
  const [catFilter, setCatFilter] = useState<FlagCategory | "all">("all");
  const [query, setQuery] = useState("");

  const baseRows = useMemo(() => {
    if (rustOnlyMode) {
      return [
        ...CUSTOM_FLAGS.filter((f) => f.scope === "rust-only"),
        ...UPSTREAM_RUST_ONLY_FLAGS,
      ];
    }
    return CUSTOM_FLAGS;
  }, [rustOnlyMode]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return baseRows.filter((item) => {
      if (!rustOnlyMode && catFilter !== "all" && item.category !== catFilter) {
        return false;
      }
      if (!q) return true;
      return (
        item.flag.toLowerCase().includes(q) ||
        (item.legacyAlias && item.legacyAlias.toLowerCase().includes(q)) ||
        item.descZh.toLowerCase().includes(q) ||
        item.descEn.toLowerCase().includes(q) ||
        item.branches.some((b) => b.toLowerCase().includes(q))
      );
    });
  }, [baseRows, rustOnlyMode, catFilter, query]);

  return (
    <div className="flags-widget">
      <div className="flags-toolbar">
        <div className="flags-search-wrap">
          <Search size={14} />
          <input
            type="search"
            className="flags-search"
            placeholder={
              contentIsZh
                ? "筛选参数名、分支或说明..."
                : "Filter flags, branches, or description..."
            }
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        {!rustOnlyMode && (
          <div className="pill-group flags-cat-pills">
            {FLAG_CATEGORIES.filter((c) => c.id !== "upstream-rust").map(
              (cat) => (
                <button
                  key={cat.id}
                  type="button"
                  className={`pill-btn ${catFilter === cat.id ? "active" : ""}`}
                  onClick={() => setCatFilter(cat.id)}
                >
                  {contentIsZh ? cat.labelZh : cat.labelEn}
                </button>
              )
            )}
          </div>
        )}
      </div>

      <div className="table-wrap doc-table-wrap">
        <table className="bench-table flag-table">
          <thead>
            <tr>
              <th>{strings.flagColName}</th>
              <th>{strings.flagColScope}</th>
              <th>{contentIsZh ? "分支" : "Branches"}</th>
              <th>{strings.flagColDefault}</th>
              <th>{strings.flagColDesc}</th>
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={5} className="flag-empty">
                  {contentIsZh ? "无匹配参数" : "No matching flags"}
                </td>
              </tr>
            ) : (
              filtered.map((item) => (
                <tr key={item.flag}>
                  <td className="flag-name-col">
                    <div className="flag-code-row">
                      <code className="flag-code">{item.flag}</code>
                      <CopyFlagButton
                        value={item.flag}
                        copyLabel={strings.copy}
                        copiedLabel={strings.copied}
                      />
                    </div>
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
                    <div className="branch-chip-list">
                      {item.branches.map((b) => (
                        <span key={b} className="branch-mini-chip">
                          {b}
                        </span>
                      ))}
                    </div>
                  </td>
                  <td>
                    <code className="flag-default">{item.defaultValue}</code>
                  </td>
                  <td className="flag-desc-col">
                    {contentIsZh ? item.descZh : item.descEn}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function V100RemovedEnvsWidget({ contentIsZh }: { contentIsZh: boolean }) {
  return (
    <div className="table-wrap doc-table-wrap">
      <table className="bench-table flag-table">
        <thead>
          <tr>
            <th>
              {contentIsZh
                ? "v100 已移除的 Rust 开关（传即报错阻断启动）"
                : "Removed Rust toggles on v100 (abort startup if set)"}
            </th>
            <th>{contentIsZh ? "状态" : "Status"}</th>
            <th>{contentIsZh ? "原因与替代行为" : "Reason / Built-in Behavior"}</th>
          </tr>
        </thead>
        <tbody>
          {V100_REMOVED_RUST_ENVS.map((item) => (
            <tr key={item.name}>
              <td className="flag-name-col">
                <code className="flag-code">{item.name}</code>
              </td>
              <td>
                <span className="scope-badge scope-badge--v100">
                  {contentIsZh ? "不可用 / REMOVED" : "REMOVED"}
                </span>
              </td>
              <td className="flag-desc-col">
                {contentIsZh ? item.descZh : item.descEn}
              </td>
            </tr>
          ))}
          <tr>
            <td className="flag-name-col">
              <code className="flag-code">--Tsukinokan-Sglang-rust-server-auto-workers</code>
            </td>
            <td>
              <span className="scope-badge scope-badge--muted">
                {contentIsZh ? "v100 不可用" : "N/A on v100"}
              </span>
            </td>
            <td className="flag-desc-col">
              {contentIsZh
                ? "v100 已内置 E5 自适应线程池，无需也不提供该 CLI 参数；若需退回 PyTorch 省显存兼容路径，请改用 --Tsukinokan-Sglang-v100-py-compat。"
                : "v100 ships built-in E5 auto-sizing without this CLI flag; use --Tsukinokan-Sglang-v100-py-compat if you need PyTorch compatibility."}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function TsukiL3TableWidget({
  contentIsZh,
  strings,
}: {
  contentIsZh: boolean;
  strings: UIStrings;
}) {
  return (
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
          {TSUKI_L3_EXTRA_CONFIG.map((item) => (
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
  );
}

function BenchmarksWidget() {
  return (
    <div className="table-wrap doc-table-wrap">
      <table className="bench-table">
        <thead>
          <tr>
            <th>Runtime</th>
            <th>KV Pool</th>
            <th>VRAM / GPU</th>
            <th>C1 (TTFT)</th>
            <th>21.4K Prefill</th>
            <th>Recall</th>
            <th>C4</th>
            <th>C8</th>
            <th>C16</th>
          </tr>
        </thead>
        <tbody>
          {BENCHMARKS.map((row) => (
            <tr
              key={row.runtime}
              className={row.highlight ? "row-highlight" : undefined}
            >
              <td className="runtime-col">{row.runtime}</td>
              <td>{row.kv}</td>
              <td>{row.vram}</td>
              <td>{row.c1}</td>
              <td>{row.prefill}</td>
              <td>{row.recall}</td>
              <td>{row.c4}</td>
              <td>{row.c8}</td>
              <td>{row.c16}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function DocsShell({
  activeDocId,
  contentIsZh,
  strings,
  onSelectDoc,
  onOpenLauncher,
}: {
  activeDocId: string;
  contentIsZh: boolean;
  strings: UIStrings;
  onSelectDoc: (id: string) => void;
  onOpenLauncher: (preset?: Partial<LauncherState>) => void;
}) {
  const [search, setSearch] = useState("");
  const [collapsed, setCollapsed] = useState<Record<DocCategoryId, boolean>>({
    "getting-started": false,
    "cli-and-features": false,
    architecture: false,
    "model-guides": false,
  });

  const activeIndex = Math.max(
    0,
    DOC_PAGES.findIndex((p) => p.id === activeDocId)
  );
  const activePage: DocPage = DOC_PAGES[activeIndex] || DOC_PAGES[0];
  const activeCategory = DOC_CATEGORIES.find(
    (c) => c.id === activePage.category
  )!;
  const prevPage = activeIndex > 0 ? DOC_PAGES[activeIndex - 1] : null;
  const nextPage =
    activeIndex < DOC_PAGES.length - 1 ? DOC_PAGES[activeIndex + 1] : null;

  const filteredPages = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return DOC_PAGES;
    return DOC_PAGES.filter((page) => {
      return (
        page.titleZh.toLowerCase().includes(q) ||
        page.titleEn.toLowerCase().includes(q) ||
        page.navLabelZh.toLowerCase().includes(q) ||
        page.navLabelEn.toLowerCase().includes(q) ||
        page.summaryZh.toLowerCase().includes(q) ||
        page.summaryEn.toLowerCase().includes(q) ||
        page.keywords.some((k) => k.toLowerCase().includes(q))
      );
    });
  }, [search]);

  const toggleCategory = (id: DocCategoryId) => {
    setCollapsed((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <main className="container docs-shell">
      <aside className="docs-shell-sidebar" aria-label={strings.docToc}>
        <div className="docs-sidebar-head">
          <div className="docs-sidebar-title">{strings.docToc}</div>
          <div className="docs-search-wrap">
            <Search size={14} />
            <input
              type="search"
              className="docs-search-input"
              placeholder={strings.docsSearchPlaceholder}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
        </div>

        <button
          type="button"
          className="docs-launcher-cta"
          onClick={() => onOpenLauncher()}
        >
          <Calculator size={15} />
          <span>{strings.openCalculator}</span>
          <ArrowRight size={13} />
        </button>

        <nav className="docs-nav-groups">
          {DOC_CATEGORIES.map((cat) => {
            const pagesInCat = filteredPages.filter(
              (p) => p.category === cat.id
            );
            if (pagesInCat.length === 0) return null;
            const isCollapsed = !search.trim() && collapsed[cat.id];
            return (
              <div key={cat.id} className="docs-nav-group">
                <button
                  type="button"
                  className="docs-group-toggle"
                  onClick={() => toggleCategory(cat.id)}
                  aria-expanded={!isCollapsed}
                >
                  <span>{contentIsZh ? cat.titleZh : cat.titleEn}</span>
                  {isCollapsed ? (
                    <ChevronRight size={14} />
                  ) : (
                    <ChevronDown size={14} />
                  )}
                </button>
                {!isCollapsed && (
                  <div className="docs-group-items">
                    {pagesInCat.map((page) => (
                      <button
                        key={page.id}
                        type="button"
                        className={`docs-nav-item ${
                          activePage.id === page.id ? "active" : ""
                        }`}
                        aria-current={
                          activePage.id === page.id ? "page" : undefined
                        }
                        onClick={() => onSelectDoc(page.id)}
                      >
                        {contentIsZh ? page.navLabelZh : page.navLabelEn}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
          {filteredPages.length === 0 && (
            <div className="docs-search-empty">
              {contentIsZh ? "没有找到匹配文档" : "No matching docs"}
            </div>
          )}
        </nav>
      </aside>

      <article className="docs-shell-article">
        <div className="docs-breadcrumb">
          <span>{strings.navDoc}</span>
          <span>/</span>
          <span>
            {contentIsZh ? activeCategory.titleZh : activeCategory.titleEn}
          </span>
          <span>/</span>
          <span className="docs-breadcrumb-current">
            {contentIsZh ? activePage.navLabelZh : activePage.navLabelEn}
          </span>
        </div>

        <div className="doc-card docs-article-card">
          <div className="docs-article-head">
            <div>
              <h1>{contentIsZh ? activePage.titleZh : activePage.titleEn}</h1>
              <p className="docs-article-summary">
                {contentIsZh ? activePage.summaryZh : activePage.summaryEn}
              </p>
            </div>
            <button
              type="button"
              className="docs-open-calc-btn"
              onClick={() => onOpenLauncher(activePage.launcherPreset)}
            >
              <Calculator size={14} />
              <span>{strings.openCalculator}</span>
            </button>
          </div>

          {(contentIsZh ? activePage.calloutZh : activePage.calloutEn) && (
            <div className="rust-callout" role="note">
              {contentIsZh ? activePage.calloutZh : activePage.calloutEn}
            </div>
          )}

          {(contentIsZh ? activePage.bodyZh : activePage.bodyEn).map(
            (para, idx) => (
              <p key={idx}>{para}</p>
            )
          )}

          {(contentIsZh ? activePage.bulletsZh : activePage.bulletsEn) && (
            <ul className="docs-bullet-list">
              {(contentIsZh
                ? activePage.bulletsZh!
                : activePage.bulletsEn!
              ).map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          )}

          {activePage.widgets?.map((widget) => {
            if (widget === "branch-matrix") {
              return (
                <BranchMatrixWidget key={widget} contentIsZh={contentIsZh} />
              );
            }
            if (widget === "flags-all") {
              return (
                <FlagsTableWidget
                  key={widget}
                  rustOnlyMode={false}
                  contentIsZh={contentIsZh}
                  strings={strings}
                />
              );
            }
            if (widget === "flags-rust-only") {
              return (
                <FlagsTableWidget
                  key={widget}
                  rustOnlyMode={true}
                  contentIsZh={contentIsZh}
                  strings={strings}
                />
              );
            }
            if (widget === "v100-removed-envs") {
              return (
                <V100RemovedEnvsWidget key={widget} contentIsZh={contentIsZh} />
              );
            }
            if (widget === "tsuki-l3-kv") {
              return (
                <TsukiL3TableWidget
                  key={widget}
                  contentIsZh={contentIsZh}
                  strings={strings}
                />
              );
            }
            if (widget === "qwen4-benchmarks") {
              return <BenchmarksWidget key={widget} />;
            }
            return null;
          })}

          {activePage.link && (
            <div className="guide-link-row">
              <a
                className="doc-link-btn"
                href={activePage.link.href}
                target="_blank"
                rel="noreferrer"
              >
                {contentIsZh
                  ? activePage.link.labelZh
                  : activePage.link.labelEn}
                <ArrowRight size={15} />
              </a>
            </div>
          )}

          {activePage.codes?.map((code) => (
            <CodeBlock
              key={contentIsZh ? code.titleZh : code.titleEn}
              text={contentIsZh ? code.codeZh : code.codeEn}
              title={contentIsZh ? code.titleZh : code.titleEn}
              copyLabel={strings.copy}
              copiedLabel={strings.copied}
            />
          ))}
        </div>

        <nav className="docs-pager" aria-label="Document pagination">
          {prevPage ? (
            <button
              type="button"
              className="docs-pager-btn"
              onClick={() => onSelectDoc(prevPage.id)}
            >
              <span className="docs-pager-label">
                <ArrowLeft size={13} />
                {contentIsZh ? "上一篇" : "Previous"}
              </span>
              <span className="docs-pager-title">
                {contentIsZh ? prevPage.navLabelZh : prevPage.navLabelEn}
              </span>
            </button>
          ) : (
            <span />
          )}
          {nextPage ? (
            <button
              type="button"
              className="docs-pager-btn docs-pager-btn--next"
              onClick={() => onSelectDoc(nextPage.id)}
            >
              <span className="docs-pager-label">
                {contentIsZh ? "下一篇" : "Next"}
                <ArrowRight size={13} />
              </span>
              <span className="docs-pager-title">
                {contentIsZh ? nextPage.navLabelZh : nextPage.navLabelEn}
              </span>
            </button>
          ) : (
            <span />
          )}
        </nav>
      </article>
    </main>
  );
}
