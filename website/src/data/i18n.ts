export type Lang =
  | "en"
  | "zh-CN"
  | "zh-TW"
  | "ja"
  | "pt-BR"
  | "es"
  | "id"
  | "ko";

export const LANGUAGES: { code: Lang; label: string }[] = [
  { code: "en", label: "English" },
  { code: "zh-CN", label: "简体中文" },
  { code: "zh-TW", label: "繁體中文" },
  { code: "ja", label: "日本語" },
  { code: "pt-BR", label: "Português (Brasil)" },
  { code: "es", label: "Español" },
  { code: "id", label: "Bahasa Indonesia" },
  { code: "ko", label: "한국어" },
];

export interface UIStrings {
  navHome: string;
  navLauncher: string;
  navDoc: string;
  navBlog: string;
  heroTitle: string;
  heroSubtitle: string;
  step1Title: string;
  step1Desc: string;
  step2Title: string;
  step2Desc: string;
  step3Title: string;
  step3Desc: string;
  viewDocs: string;
  openCalculator: string;
  branchLabel: string;
  pkgLabel: string;
  cudaLabel: string;
  dockerRecommended: string;
  prefillGraphLabel: string;
  prefillGraphAuto: string;
  prefillGraphOff: string;
  prefillGraphLight: string;
  prefillGraphMedium: string;
  runCmd: string;
  copy: string;
  copied: string;
  featuresTitle: string;
  featuresSub: string;
  feat1Title: string;
  feat1Desc: string;
  feat2Title: string;
  feat2Desc: string;
  feat3Title: string;
  feat3Desc: string;
  feat4Title: string;
  feat4Desc: string;
  docToc: string;
  docsSearchPlaceholder: string;
  calcTitle: string;
  calcSubtitle: string;
  calcReset: string;
  blogTitle: string;
  blogSub: string;
  launchCmd: string;
  adLabel: string;
  footerLeft: string;
  rustOnlyBadge: string;
  allFrontendsBadge: string;
  flagColName: string;
  flagColScope: string;
  flagColDefault: string;
  flagColDesc: string;
  kvColKey: string;
  kvColType: string;
  kvColDefault: string;
  kvColDesc: string;
}

export const UI_STRINGS: Record<Lang, UIStrings> = {
  en: {
    navHome: "Home",
    navLauncher: "Launcher",
    navDoc: "Docs",
    navBlog: "Blog",
    heroTitle: "Launch SGLang on SM80+ / SM86 / SM70 in seconds",
    heroSubtitle:
      "Docker-first GHCR images synced with real CUDA stacks: dev / sm86-slim / main run CUDA 13.4.1 (cu134), and v100 runs CUDA 12.8.1 JIT + PyTorch cu126.",
    step1Title: "Pull the matching GHCR image (recommended)",
    step1Desc:
      "Ships prebuilt Rust HTTP frontend, pure Rust tsuki_l3 (dev/sm86-slim), and SM80/SM86 or SM70 optimizations.",
    step2Title: "Configure topology & opt-in flags",
    step2Desc:
      "Use the interactive Launch Calculator for GPU, NVLink/PCIe topology, TP/EP/DP, and --Tsukinokan-Sglang-* toggles.",
    step3Title: "Connect to the OpenAI / Anthropic compatible API",
    step3Desc:
      "Listens on port 19080 with streaming SSE keepalive, tool calling, and reasoning parsers.",
    viewDocs: "Browse Docs",
    openCalculator: "Open Launch Calculator",
    branchLabel: "Branch",
    pkgLabel: "Install",
    cudaLabel: "CUDA Stack",
    dockerRecommended: "Recommended",
    prefillGraphLabel: "Prefill Graph",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Off",
    prefillGraphLight: "Light (<=26.5G)",
    prefillGraphMedium: "Medium (<=49G)",
    runCmd: "Run command",
    copy: "Copy",
    copied: "Copied",
    featuresTitle: "Navigate the Tsukinokan-Sglang stack",
    featuresSub:
      "Everything synced with dev / sm86-slim / v100 / main — opt-in flags keep upstream behavior by default",
    feat1Title: "Launch Command Calculator",
    feat1Desc:
      "Pick GPU, branch image, PCIe / 2x2 NVLink topology, TP/EP/DP, and toggle custom flags with live validation.",
    feat2Title: "Quick Start & Image Matrix",
    feat2Desc:
      "Compare :dev, :sm86-slim, :v100, and :latest Dockerfiles, CUDA/PyTorch stacks, cache mounts, and Rust defaults.",
    feat3Title: "Complete Custom CLI Reference",
    feat3Desc:
      "Search and copy all 18 dev flags plus v100-py-compat, with Rust-only badges and default-behavior diffs.",
    feat4Title: "Model Deployment Guides",
    feat4Desc:
      "Dedicated recipes for Mistral 5 / DSA, Qwen4-35B-A3B, Gemma 4, Muse Glimmer, and Tesla V100 (SM70).",
    docToc: "Documentation",
    docsSearchPlaceholder: "Search docs, flags, models...",
    calcTitle: "Launch Command Calculator",
    calcSubtitle:
      "Select your GPU, branch image, interconnect topology, parallelism, and optional --Tsukinokan-Sglang-* flags to generate Docker Run, Python CLI, or Compose configs with live safety checks.",
    calcReset: "Reset",
    blogTitle: "Blog",
    blogSub:
      "Release notes for branch images, SM80/SM86 kernels, Rust frontend parity, and model deployment recipes.",
    launchCmd: "Launch command",
    adLabel: "ADVERTISEMENT",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
    rustOnlyBadge: "Rust Only",
    allFrontendsBadge: "All Frontends",
    flagColName: "Flag",
    flagColScope: "Scope",
    flagColDefault: "Default",
    flagColDesc: "Description",
    kvColKey: "Key",
    kvColType: "Type",
    kvColDefault: "Default",
    kvColDesc: "Description",
  },
  "zh-CN": {
    navHome: "首页",
    navLauncher: "启动计算器",
    navDoc: "文档",
    navBlog: "博客",
    heroTitle: "数秒内启动 SM80+ / SM86 / SM70 推理服务",
    heroSubtitle:
      "默认推荐使用 GHCR Docker 镜像：dev / sm86-slim / main 统一为 CUDA 13.4.1 (cu134)，v100 (SM70) 为 CUDA 12.8.1 JIT + PyTorch cu126。",
    step1Title: "拉取对应分支的 GHCR 镜像（推荐）",
    step1Desc:
      "内置预编译 Rust HTTP 入口、纯 Rust tsuki_l3（dev/sm86-slim）及 SM80/SM86 或 SM70 优化。",
    step2Title: "按显卡与拓扑可视化生成命令",
    step2Desc:
      "前往启动计算器选择显卡、PCIe / 跨 NUMA / 2×2 NVLink、并行度与全部 --Tsukinokan-Sglang-* 开关。",
    step3Title: "接入 OpenAI / Anthropic 兼容 API",
    step3Desc:
      "默认监听 19080 端口，支持可选 SSE 心跳保活、工具调用与推理标签解析。",
    viewDocs: "浏览分类文档",
    openCalculator: "打开启动计算器",
    branchLabel: "分支镜像",
    pkgLabel: "安装方式",
    cudaLabel: "CUDA 栈",
    dockerRecommended: "推荐",
    prefillGraphLabel: "Prefill 图捕获",
    prefillGraphAuto: "自动 (按显存)",
    prefillGraphOff: "关闭",
    prefillGraphLight: "轻量 4 档 (<=26.5G)",
    prefillGraphMedium: "中档 6 档 (<=49G)",
    runCmd: "运行命令",
    copy: "复制",
    copied: "已复制",
    featuresTitle: "快速直达核心入口",
    featuresSub:
      "全面对齐 dev / sm86-slim / v100 / main 实际代码，全部自定义开关默认保持上游行为",
    feat1Title: "交互式启动命令计算器",
    feat1Desc:
      "自由选择显卡、镜像、PCIe / 2×2 NVLink 拓扑、TP/EP/DP 与可选参数，实时校验并输出 Docker / CLI / Compose。",
    feat2Title: "快速安装与镜像矩阵",
    feat2Desc:
      "对比 :dev、:sm86-slim、:v100 与 :latest 的 Dockerfile、CUDA/PyTorch 版本、缓存挂载及 Rust 默认值。",
    feat3Title: "全部自定义指令大全",
    feat3Desc:
      "可检索筛选 18 个 dev 参数与 v100 专用参数，标注仅 Rust 入口与默认行为改动。",
    feat4Title: "模型部署指南案例",
    feat4Desc:
      "独立分类汇总 Mistral 5 / DSA、Qwen4-35B-A3B、Gemma 4、Muse Glimmer 与 V100 (SM70) 指南。",
    docToc: "文档导航",
    docsSearchPlaceholder: "搜索文档、参数或模型...",
    calcTitle: "启动命令计算器",
    calcSubtitle:
      "可视化选择显卡、分支镜像、互联拓扑（单卡 / PCIe / 跨 NUMA / 2×2 NVLink / 全互联）、并行度与 --Tsukinokan-Sglang-* 参数，实时生成 Docker Run、Python CLI 与 Compose。",
    calcReset: "重置",
    blogTitle: "博客",
    blogSub:
      "分支镜像、SM80/SM86 算子、Rust 前端同步与模型部署实践的更新说明。",
    launchCmd: "启动命令",
    adLabel: "AD · 广告",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
    rustOnlyBadge: "仅 Rust",
    allFrontendsBadge: "通用",
    flagColName: "参数名",
    flagColScope: "适用入口",
    flagColDefault: "默认值",
    flagColDesc: "说明",
    kvColKey: "键名",
    kvColType: "类型",
    kvColDefault: "默认值",
    kvColDesc: "说明",
  },
  "zh-TW": {
    navHome: "首頁",
    navLauncher: "啟動計算器",
    navDoc: "文件",
    navBlog: "部落格",
    heroTitle: "數秒內啟動 SM80+ / SM86 / SM70 推論服務",
    heroSubtitle:
      "預設推薦使用 GHCR Docker 映像：dev / sm86-slim / main 統一為 CUDA 13.4.1 (cu134)，v100 (SM70) 為 CUDA 12.8.1 JIT + PyTorch cu126。",
    step1Title: "拉取對應分支的 GHCR 映像（推薦）",
    step1Desc:
      "內建預編譯 Rust HTTP 入口、純 Rust tsuki_l3（dev/sm86-slim）及 SM80/SM86 或 SM70 最佳化。",
    step2Title: "依顯卡與拓撲視覺化產生指令",
    step2Desc:
      "前往啟動計算器選擇顯卡、PCIe / 跨 NUMA / 2×2 NVLink、並行度與全部 --Tsukinokan-Sglang-* 開關。",
    step3Title: "連接 OpenAI / Anthropic 相容 API",
    step3Desc:
      "預設監聽 19080 埠，支援選用 SSE 心跳保活、工具呼叫與推理標籤解析。",
    viewDocs: "瀏覽分類文件",
    openCalculator: "開啟啟動計算器",
    branchLabel: "分支映像",
    pkgLabel: "安裝方式",
    cudaLabel: "CUDA 堆疊",
    dockerRecommended: "推薦",
    prefillGraphLabel: "Prefill 圖擷取",
    prefillGraphAuto: "自動 (依顯存)",
    prefillGraphOff: "關閉",
    prefillGraphLight: "輕量 4 檔 (<=26.5G)",
    prefillGraphMedium: "中檔 6 檔 (<=49G)",
    runCmd: "執行指令",
    copy: "複製",
    copied: "已複製",
    featuresTitle: "快速直達核心入口",
    featuresSub:
      "全面對齊 dev / sm86-slim / v100 / main 實際程式碼，全部自訂開關預設保持上游行為",
    feat1Title: "互動式啟動指令計算器",
    feat1Desc:
      "自由選擇顯卡、映像、PCIe / 2×2 NVLink 拓撲、TP/EP/DP 與選用參數，即時校驗並輸出 Docker / CLI / Compose。",
    feat2Title: "快速安裝與映像矩陣",
    feat2Desc:
      "對比 :dev、:sm86-slim、:v100 與 :latest 的 Dockerfile、CUDA/PyTorch 版本與快取掛載。",
    feat3Title: "全部自訂指令大全",
    feat3Desc:
      "可檢索篩選 18 個 dev 參數與 v100 專用參數，標註僅 Rust 入口與預設行為改動。",
    feat4Title: "模型部署指南案例",
    feat4Desc:
      "獨立分類彙整 Mistral 5 / DSA、Qwen4-35B-A3B、Gemma 4、Muse Glimmer 與 V100 (SM70) 指南。",
    docToc: "文件導覽",
    docsSearchPlaceholder: "搜尋文件、參數或模型...",
    calcTitle: "啟動指令計算器",
    calcSubtitle:
      "視覺化選擇顯卡、分支映像、互連拓撲、並行度與 --Tsukinokan-Sglang-* 參數，即時產生 Docker Run、Python CLI 與 Compose。",
    calcReset: "重設",
    blogTitle: "部落格",
    blogSub:
      "分支映像、SM80/SM86 算子、Rust 前端同步與模型部署實踐的更新說明。",
    launchCmd: "啟動指令",
    adLabel: "AD · 廣告",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
    rustOnlyBadge: "僅 Rust",
    allFrontendsBadge: "通用",
    flagColName: "參數名稱",
    flagColScope: "適用入口",
    flagColDefault: "預設值",
    flagColDesc: "說明",
    kvColKey: "鍵名",
    kvColType: "型別",
    kvColDefault: "預設值",
    kvColDesc: "說明",
  },
  ja: {
    navHome: "ホーム",
    navLauncher: "起動計算機",
    navDoc: "ドキュメント",
    navBlog: "ブログ",
    heroTitle: "SM80+ / SM86 / SM70 推論サーバーを数秒で起動",
    heroSubtitle:
      "GHCR Docker イメージ推奨：dev / sm86-slim / main は CUDA 13.4.1 (cu134)、v100 (SM70) は CUDA 12.8.1 JIT + PyTorch cu126。",
    step1Title: "対応ブランチの GHCR イメージを取得（推奨）",
    step1Desc:
      "Rust HTTP 入口、純 Rust tsuki_l3（dev/sm86-slim）、SM80/SM86 または SM70 最適化を同梱。",
    step2Title: "GPU・トポロジー別に起動コマンドを生成",
    step2Desc:
      "起動計算機で PCIe / NUMA またぎ / 2×2 NVLink や --Tsukinokan-Sglang-* を視覚的に設定できます。",
    step3Title: "OpenAI / Anthropic 互換 API に接続",
    step3Desc:
      "ポート 19080 で SSE キープアライブ、ツール呼び出し、推論パーサーに対応します。",
    viewDocs: "ドキュメントを見る",
    openCalculator: "起動計算機を開く",
    branchLabel: "ブランチ",
    pkgLabel: "インストール",
    cudaLabel: "CUDA 構成",
    dockerRecommended: "推奨",
    prefillGraphLabel: "Prefill グラフ",
    prefillGraphAuto: "自動 (VRAM別)",
    prefillGraphOff: "オフ",
    prefillGraphLight: "軽量 4 段階 (<=26.5G)",
    prefillGraphMedium: "中段階 6 段階 (<=49G)",
    runCmd: "実行コマンド",
    copy: "コピー",
    copied: "コピーしました",
    featuresTitle: "主要コンテンツへすぐ移動",
    featuresSub:
      "dev / sm86-slim / v100 / main の実コードと完全同期。独自フラグは既定でオフ",
    feat1Title: "起動コマンド計算機",
    feat1Desc:
      "GPU・トポロジー・並列度・独自フラグを選び、Docker / CLI / Compose を即時生成します。",
    feat2Title: "クイックスタート & イメージ表",
    feat2Desc:
      ":dev、:sm86-slim、:v100、:latest の CUDA / PyTorch 構成とキャッシュ先を比較。",
    feat3Title: "カスタム CLI リファレンス",
    feat3Desc:
      "全 18 個の dev フラグと v100 専用フラグを検索・個別コピー可能。",
    feat4Title: "モデル別デプロイガイド",
    feat4Desc:
      "Mistral 5 / DSA、Qwen4-35B-A3B、Gemma 4、Muse Glimmer、V100 (SM70) をカテゴリ整理。",
    docToc: "ドキュメント目次",
    docsSearchPlaceholder: "文書・フラグ・モデルを検索...",
    calcTitle: "起動コマンド計算機",
    calcSubtitle:
      "GPU・イメージ・インターコネクト・並列度・--Tsukinokan-Sglang-* を選び、検証済みコマンドを生成します。",
    calcReset: "リセット",
    blogTitle: "ブログ",
    blogSub:
      "イメージ更新、SM80/SM86 最適化、Rust フロントエンド、モデルガイドのリリースノート。",
    launchCmd: "起動コマンド",
    adLabel: "広告",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
    rustOnlyBadge: "Rust 専用",
    allFrontendsBadge: "共通",
    flagColName: "フラグ",
    flagColScope: "対象",
    flagColDefault: "既定値",
    flagColDesc: "説明",
    kvColKey: "キー",
    kvColType: "型",
    kvColDefault: "既定値",
    kvColDesc: "説明",
  },
  "pt-BR": {
    navHome: "Início",
    navLauncher: "Calculadora",
    navDoc: "Docs",
    navBlog: "Blog",
    heroTitle: "Inicie SGLang em SM80+ / SM86 / SM70 em segundos",
    heroSubtitle:
      "Imagens GHCR Docker recomendadas: dev / sm86-slim / main usam CUDA 13.4.1 (cu134) e v100 usa CUDA 12.8.1 JIT + PyTorch cu126.",
    step1Title: "Baixe a imagem GHCR correspondente (recomendado)",
    step1Desc:
      "Inclui frontend Rust, tsuki_l3 (dev/sm86-slim) e otimizações SM80/SM86 ou SM70.",
    step2Title: "Configure topologia e flags opcionais",
    step2Desc:
      "Use a Calculadora de Inicialização para GPU, PCIe / 2x2 NVLink, TP/EP/DP e flags --Tsukinokan-Sglang-*.",
    step3Title: "Conecte-se à API OpenAI / Anthropic",
    step3Desc:
      "Escuta na porta 19080 com heartbeat SSE opcional, tool calling e parsers de raciocínio.",
    viewDocs: "Ver documentação",
    openCalculator: "Abrir Calculadora",
    branchLabel: "Branch",
    pkgLabel: "Instalação",
    cudaLabel: "CUDA",
    dockerRecommended: "Recomendado",
    prefillGraphLabel: "Gráfico de Prefill",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Desativado",
    prefillGraphLight: "Leve (<=26.5G)",
    prefillGraphMedium: "Médio (<=49G)",
    runCmd: "Executar comando",
    copy: "Copiar",
    copied: "Copiado",
    featuresTitle: "Navegue pelo ecossistema Tsukinokan-Sglang",
    featuresSub:
      "Sincronizado com dev / sm86-slim / v100 / main — flags opcionais mantêm o padrão upstream",
    feat1Title: "Calculadora de Inicialização",
    feat1Desc:
      "Escolha GPU, topologia, paralelismo e flags para gerar Docker, CLI ou Compose.",
    feat2Title: "Matriz de Imagens e Branches",
    feat2Desc:
      "Compare :dev, :sm86-slim, :v100 e :latest com versões reais de CUDA e PyTorch.",
    feat3Title: "Referência Completa de Flags",
    feat3Desc:
      "Pesquise e copie todas as 18 flags dev e a flag exclusiva v100-py-compat.",
    feat4Title: "Guias de Modelos",
    feat4Desc:
      "Receitas dedicadas para Mistral 5, Qwen4, Gemma 4, Muse Glimmer e V100.",
    docToc: "Documentação",
    docsSearchPlaceholder: "Buscar docs, flags, modelos...",
    calcTitle: "Calculadora de Comando",
    calcSubtitle:
      "Selecione GPU, imagem, topologia e flags --Tsukinokan-Sglang-* com validação em tempo real.",
    calcReset: "Redefinir",
    blogTitle: "Blog",
    blogSub:
      "Notas de versão sobre imagens, kernels SM80/SM86 e frontend Rust.",
    launchCmd: "Comando de inicialização",
    adLabel: "ANÚNCIO",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
    rustOnlyBadge: "Somente Rust",
    allFrontendsBadge: "Todos",
    flagColName: "Flag",
    flagColScope: "Escopo",
    flagColDefault: "Padrão",
    flagColDesc: "Descrição",
    kvColKey: "Chave",
    kvColType: "Tipo",
    kvColDefault: "Padrão",
    kvColDesc: "Descrição",
  },
  es: {
    navHome: "Inicio",
    navLauncher: "Calculadora",
    navDoc: "Docs",
    navBlog: "Blog",
    heroTitle: "Inicia SGLang en SM80+ / SM86 / SM70 en segundos",
    heroSubtitle:
      "Imágenes Docker GHCR recomendadas: dev / sm86-slim / main usan CUDA 13.4.1 (cu134) y v100 usa CUDA 12.8.1 JIT + PyTorch cu126.",
    step1Title: "Descarga la imagen GHCR correspondiente (recomendado)",
    step1Desc:
      "Incluye frontend Rust, tsuki_l3 (dev/sm86-slim) y optimizaciones SM80/SM86 o SM70.",
    step2Title: "Configura topología y flags opcionales",
    step2Desc:
      "Usa la Calculadora para GPU, PCIe / 2x2 NVLink, TP/EP/DP y flags --Tsukinokan-Sglang-*.",
    step3Title: "Conéctate a la API OpenAI / Anthropic",
    step3Desc:
      "Escucha en el puerto 19080 con keepalive SSE opcional, herramientas y parsers de razonamiento.",
    viewDocs: "Ver documentación",
    openCalculator: "Abrir Calculadora",
    branchLabel: "Rama",
    pkgLabel: "Instalación",
    cudaLabel: "CUDA",
    dockerRecommended: "Recomendado",
    prefillGraphLabel: "Gráfico de Prefill",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Desactivado",
    prefillGraphLight: "Ligero (<=26.5G)",
    prefillGraphMedium: "Medio (<=49G)",
    runCmd: "Ejecutar comando",
    copy: "Copiar",
    copied: "Copiado",
    featuresTitle: "Explora Tsukinokan-Sglang",
    featuresSub:
      "Sincronizado con dev / sm86-slim / v100 / main con comportamiento upstream por defecto",
    feat1Title: "Calculadora de Comandos",
    feat1Desc:
      "Elige GPU, imagen, topología y flags para generar Docker, CLI y Compose.",
    feat2Title: "Matriz de Imágenes",
    feat2Desc:
      "Compara :dev, :sm86-slim, :v100 y :latest con sus stacks reales de CUDA y PyTorch.",
    feat3Title: "Referencia de Flags",
    feat3Desc:
      "Busca y copia las 18 flags de dev más v100-py-compat.",
    feat4Title: "Guías de Modelos",
    feat4Desc:
      "Recetas para Mistral 5, Qwen4, Gemma 4, Muse Glimmer y V100 (SM70).",
    docToc: "Documentación",
    docsSearchPlaceholder: "Buscar docs, flags, modelos...",
    calcTitle: "Calculadora de Inicio",
    calcSubtitle:
      "Configura GPU, imagen, topología y flags --Tsukinokan-Sglang-* con validaciones en vivo.",
    calcReset: "Restablecer",
    blogTitle: "Blog",
    blogSub:
      "Notas de versión sobre imágenes, kernels SM80/SM86 y frontend Rust.",
    launchCmd: "Comando de inicio",
    adLabel: "ANUNCIO",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
    rustOnlyBadge: "Solo Rust",
    allFrontendsBadge: "Todos",
    flagColName: "Flag",
    flagColScope: "Ámbito",
    flagColDefault: "Por defecto",
    flagColDesc: "Descripción",
    kvColKey: "Clave",
    kvColType: "Tipo",
    kvColDefault: "Por defecto",
    kvColDesc: "Descripción",
  },
  id: {
    navHome: "Beranda",
    navLauncher: "Kalkulator",
    navDoc: "Docs",
    navBlog: "Blog",
    heroTitle: "Jalankan SGLang di SM80+ / SM86 / SM70 dalam hitungan detik",
    heroSubtitle:
      "Image Docker GHCR direkomendasikan: dev / sm86-slim / main memakai CUDA 13.4.1 (cu134), v100 memakai CUDA 12.8.1 JIT + PyTorch cu126.",
    step1Title: "Tarik image GHCR yang sesuai (disarankan)",
    step1Desc:
      "Menyertakan frontend Rust, tsuki_l3 (dev/sm86-slim), dan optimasi SM80/SM86 atau SM70.",
    step2Title: "Atur topologi & flag opsional",
    step2Desc:
      "Gunakan Kalkulator Peluncuran untuk GPU, PCIe / 2x2 NVLink, TP/EP/DP, dan flag --Tsukinokan-Sglang-*.",
    step3Title: "Hubungkan ke API OpenAI / Anthropic",
    step3Desc:
      "Port 19080 dengan heartbeat SSE opsional, tool calling, dan parser penalaran.",
    viewDocs: "Lihat Dokumentasi",
    openCalculator: "Buka Kalkulator",
    branchLabel: "Cabang",
    pkgLabel: "Instalasi",
    cudaLabel: "CUDA",
    dockerRecommended: "Disarankan",
    prefillGraphLabel: "Graf Prefill",
    prefillGraphAuto: "Otomatis (VRAM)",
    prefillGraphOff: "Nonaktif",
    prefillGraphLight: "Ringan (<=26.5G)",
    prefillGraphMedium: "Sedang (<=49G)",
    runCmd: "Perintah jalankan",
    copy: "Salin",
    copied: "Tersalin",
    featuresTitle: "Navigasi cepat Tsukinokan-Sglang",
    featuresSub:
      "Sinkron dengan dev / sm86-slim / v100 / main dengan bawaan upstream",
    feat1Title: "Kalkulator Perintah",
    feat1Desc:
      "Pilih GPU, image, topologi, dan flag untuk menghasilkan Docker, CLI, atau Compose.",
    feat2Title: "Matriks Image",
    feat2Desc:
      "Bandingkan :dev, :sm86-slim, :v100, dan :latest beserta versi CUDA/PyTorch.",
    feat3Title: "Referensi Flag Lengkap",
    feat3Desc:
      "Cari dan salin 18 flag dev plus v100-py-compat.",
    feat4Title: "Panduan Model",
    feat4Desc:
      "Panduan Mistral 5, Qwen4, Gemma 4, Muse Glimmer, dan V100 (SM70).",
    docToc: "Dokumentasi",
    docsSearchPlaceholder: "Cari docs, flag, model...",
    calcTitle: "Kalkulator Peluncuran",
    calcSubtitle:
      "Pilih GPU, image, topologi, dan flag --Tsukinokan-Sglang-* dengan pemeriksaan otomatis.",
    calcReset: "Reset",
    blogTitle: "Blog",
    blogSub:
      "Catatan rilis image, kernel SM80/SM86, dan frontend Rust.",
    launchCmd: "Perintah peluncuran",
    adLabel: "IKLAN",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
    rustOnlyBadge: "Khusus Rust",
    allFrontendsBadge: "Semua",
    flagColName: "Flag",
    flagColScope: "Cakupan",
    flagColDefault: "Bawaan",
    flagColDesc: "Deskripsi",
    kvColKey: "Kunci",
    kvColType: "Tipe",
    kvColDefault: "Bawaan",
    kvColDesc: "Deskripsi",
  },
  ko: {
    navHome: "홈",
    navLauncher: "계산기",
    navDoc: "문서",
    navBlog: "블로그",
    heroTitle: "몇 초 만에 SM80+ / SM86 / SM70 SGLang 실행",
    heroSubtitle:
      "GHCR Docker 이미지 권장: dev / sm86-slim / main은 CUDA 13.4.1 (cu134), v100은 CUDA 12.8.1 JIT + PyTorch cu126.",
    step1Title: "브랜치에 맞는 GHCR 이미지 받기(권장)",
    step1Desc:
      "Rust HTTP 프론트엔드, tsuki_l3 (dev/sm86-slim), SM80/SM86 또는 SM70 최적화가 포함됩니다.",
    step2Title: "토폴로지 및 선택 플래그 설정",
    step2Desc:
      "실행 계산기에서 GPU, PCIe / 2x2 NVLink, TP/EP/DP 및 --Tsukinokan-Sglang-* 옵션을 구성하세요.",
    step3Title: "OpenAI / Anthropic 호환 API 연결",
    step3Desc:
      "포트 19080에서 선택적 SSE keepalive, 도구 호출, 추론 파서를 지원합니다.",
    viewDocs: "문서 보기",
    openCalculator: "계산기 열기",
    branchLabel: "브랜치",
    pkgLabel: "설치 방식",
    cudaLabel: "CUDA",
    dockerRecommended: "권장",
    prefillGraphLabel: "Prefill 그래프",
    prefillGraphAuto: "자동 (VRAM)",
    prefillGraphOff: "끔",
    prefillGraphLight: "가벼움 (<=26.5G)",
    prefillGraphMedium: "중간 (<=49G)",
    runCmd: "실행 명령",
    copy: "복사",
    copied: "복사됨",
    featuresTitle: "Tsukinokan-Sglang 빠른 탐색",
    featuresSub:
      "dev / sm86-slim / v100 / main 실제 코드와 동기화, 모든 플래그는 기본 업스트림 동작",
    feat1Title: "실행 명령 계산기",
    feat1Desc:
      "GPU, 이미지, 토폴로지, 플래그를 선택해 Docker / CLI / Compose 명령을 생성합니다.",
    feat2Title: "이미지 매트릭스",
    feat2Desc:
      ":dev, :sm86-slim, :v100, :latest의 CUDA / PyTorch 구성을 비교합니다.",
    feat3Title: "커스텀 CLI 레퍼런스",
    feat3Desc:
      "18개 dev 플래그와 v100-py-compat을 검색·복사할 수 있습니다.",
    feat4Title: "모델 배포 가이드",
    feat4Desc:
      "Mistral 5, Qwen4, Gemma 4, Muse Glimmer, V100 (SM70) 가이드를 카테고리별로 제공합니다.",
    docToc: "문서 목차",
    docsSearchPlaceholder: "문서, 플래그, 모델 검색...",
    calcTitle: "실행 명령 계산기",
    calcSubtitle:
      "GPU, 이미지, 토폴로지 및 --Tsukinokan-Sglang-* 플래그를 선택하고 실시간 검증 결과를 확인하세요.",
    calcReset: "초기화",
    blogTitle: "블로그",
    blogSub:
      "브랜치 이미지, SM80/SM86 커널 및 Rust 프론트엔드 릴리스 노트입니다.",
    launchCmd: "시작 명령",
    adLabel: "광고",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
    rustOnlyBadge: "Rust 전용",
    allFrontendsBadge: "공통",
    flagColName: "플래그",
    flagColScope: "적용 범위",
    flagColDefault: "기본값",
    flagColDesc: "설명",
    kvColKey: "키",
    kvColType: "타입",
    kvColDefault: "기본값",
    kvColDesc: "설명",
  },
};
