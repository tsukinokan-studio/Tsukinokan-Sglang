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
  pkgLabel: string;
  cudaLabel: string;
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
  docToc: string;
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
    navDoc: "Docs",
    navBlog: "Blog",
    heroTitle: "Start an SM80+ / SM86 inference server in seconds",
    heroSubtitle:
      "Choose an installation method and CUDA version to generate a Rust HTTP frontend (SGLANG_RUST_SERVER=1) command for Ampere SM80/SM86 and newer GPUs (SM70 via v100).",
    step1Title: "Pull the GHCR image or clone the repository",
    step1Desc:
      "Includes the Rust HTTP frontend, pure Rust tsuki_l3 L3 engine, and SM80/SM86 operator fallbacks.",
    step2Title: "Launch with SGLANG_RUST_SERVER=1",
    step2Desc:
      "Runs the Rust HTTP server on port 19080 with opt-in --Tsukinokan-Sglang-* flags (all default to upstream behavior).",
    step3Title: "Connect to the OpenAI / Anthropic compatible API",
    step3Desc:
      "Listens on port 19080 with optional SSE keepalive heartbeats, tool calling, and reasoning parsers.",
    viewDocs: "View Documentation",
    pkgLabel: "Package",
    cudaLabel: "CUDA Version",
    prefillGraphLabel: "Prefill Graph",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Off",
    prefillGraphLight: "Light (<=26.5G)",
    prefillGraphMedium: "Medium (<=49G)",
    runCmd: "Run command",
    copy: "Copy",
    copied: "Copied",
    featuresTitle: "Rust HTTP frontend, tsuki_l3 & SM80/SM86 kernels",
    featuresSub:
      "Opt-in --Tsukinokan-Sglang-* controls with upstream defaults, built for < SM89 and multi-core CPU stability",
    feat1Title: "Rust HTTP Frontend (SGLANG_RUST_SERVER=1)",
    feat1Desc:
      "Streams immediately without blocking on first_chunk; unlocks SSE keepalive, web-tool filtering, and cgroup auto-worker sizing.",
    feat2Title: "Universal SM80/SM86 & QSA Kernels",
    feat2Desc:
      "Shared FP8 E4M3FN bitwise codec, Marlin MXFP4 SM80+, DSA/GDP < SM90 fallbacks, and fused Split-KV QSA (0.047–0.056 ms/layer).",
    feat3Title: "Pure Rust tsuki_l3 L3 Engine",
    feat3Desc:
      "Hard max_gb byte quota, pre-allocated segments, O_DIRECT pread/pwrite, S3-FIFO eviction, BLAKE3 checks, and atomic index.snap.",
    docToc: "Documentation",
    blogTitle: "Blog",
    blogSub:
      "Release notes for model weights, SM80/SM86 runtime optimizations, Rust frontend parity, and reproducible benchmarks.",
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
    navDoc: "文档",
    navBlog: "博客",
    heroTitle: "数秒内启动 SM80+ / SM86 推理服务",
    heroSubtitle:
      "选择安装方式与 CUDA 版本，一键生成基于 Rust HTTP 入口（SGLANG_RUST_SERVER=1）的启动命令；dev 面向 SM80+，SM70 请用 v100。",
    step1Title: "拉取 GHCR 镜像或克隆仓库",
    step1Desc: "内置 Rust HTTP 入口、纯 Rust tsuki_l3 引擎与 SM80/SM86 通用算子回退。",
    step2Title: "启用 SGLANG_RUST_SERVER=1 启动",
    step2Desc:
      "通过 Rust HTTP 前端监听 19080 端口，所有 --Tsukinokan-Sglang-* 开关默认保持上游行为。",
    step3Title: "接入 OpenAI / Anthropic 兼容 API",
    step3Desc:
      "默认监听 19080 端口，支持可选 SSE 心跳保活、工具调用与推理标签解析。",
    viewDocs: "查看完整文档",
    pkgLabel: "安装方式",
    cudaLabel: "CUDA 版本",
    prefillGraphLabel: "Prefill 图捕获",
    prefillGraphAuto: "自动 (按显存)",
    prefillGraphOff: "关闭",
    prefillGraphLight: "轻量 4 档 (<=26.5G)",
    prefillGraphMedium: "中档 6 档 (<=49G)",
    runCmd: "运行命令",
    copy: "复制",
    copied: "已复制",
    featuresTitle: "Rust HTTP 入口、tsuki_l3 与 SM80/SM86 算子",
    featuresSub:
      "全部 --Tsukinokan-Sglang-* 开关默认保持上游行为，按需开启多核 Rust 与显存优化",
    feat1Title: "Rust HTTP 入口（SGLANG_RUST_SERVER=1）",
    feat1Desc:
      "直出 SSE 流不阻塞首包，解锁 SSE 心跳保活、web_search 忽略与 cgroup 多核自动线程池（仅 Rust 入口可用）。",
    feat2Title: "SM80/SM86 通用算子与 QSA 内核",
    feat2Desc:
      "共享 FP8 E4M3FN 软件编解码、Marlin MXFP4 SM80+、DSA/GDP < SM90 回退及融合 Split-KV QSA（0.047–0.056 ms/层）。",
    feat3Title: "纯 Rust tsuki_l3 存储引擎",
    feat3Desc:
      "目录级硬配额 max_gb、预分配 Segment、O_DIRECT pread/pwrite、S3-FIFO 原地淘汰、BLAKE3 校验与原子 index.snap。",
    docToc: "文档目录",
    blogTitle: "博客",
    blogSub:
      "模型权重、SM80/SM86 运行时优化、Rust 入口同步与可复现基准的发布说明。",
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
    navDoc: "文件",
    navBlog: "部落格",
    heroTitle: "數秒內啟動 SM80+ / SM86 推論服務",
    heroSubtitle:
      "選擇安裝方式與 CUDA 版本，一鍵產生基於 Rust HTTP 入口（SGLANG_RUST_SERVER=1）的啟動指令；dev 面向 SM80+，SM70 請用 v100。",
    step1Title: "拉取 GHCR 映像或複製儲存庫",
    step1Desc: "內建 Rust HTTP 入口、純 Rust tsuki_l3 引擎與 SM80/SM86 通用算子回退。",
    step2Title: "啟用 SGLANG_RUST_SERVER=1 啟動",
    step2Desc:
      "透過 Rust HTTP 前端監聽 19080 埠，所有 --Tsukinokan-Sglang-* 開關預設保持上游行為。",
    step3Title: "連接 OpenAI / Anthropic 相容 API",
    step3Desc:
      "預設監聽 19080 埠，支援選用 SSE 心跳保活、工具呼叫與推理標籤解析。",
    viewDocs: "查看完整文件",
    pkgLabel: "安裝方式",
    cudaLabel: "CUDA 版本",
    prefillGraphLabel: "Prefill 圖擷取",
    prefillGraphAuto: "自動 (依顯存)",
    prefillGraphOff: "關閉",
    prefillGraphLight: "輕量 4 檔 (<=26.5G)",
    prefillGraphMedium: "中檔 6 檔 (<=49G)",
    runCmd: "執行指令",
    copy: "複製",
    copied: "已複製",
    featuresTitle: "Rust HTTP 入口、tsuki_l3 與 SM80/SM86 算子",
    featuresSub:
      "全部 --Tsukinokan-Sglang-* 開關預設保持上游行為，依需求開啟多核 Rust 與顯存最佳化",
    feat1Title: "Rust HTTP 入口（SGLANG_RUST_SERVER=1）",
    feat1Desc:
      "直出 SSE 串流不阻塞首包，解鎖 SSE 心跳保活、web_search 忽略與 cgroup 多核自動執行緒池（僅 Rust 入口可用）。",
    feat2Title: "SM80/SM86 通用算子與 QSA 核心",
    feat2Desc:
      "共用 FP8 E4M3FN 軟體編解碼、Marlin MXFP4 SM80+、DSA/GDP < SM90 回退及融合 Split-KV QSA（0.047–0.056 ms/層）。",
    feat3Title: "純 Rust tsuki_l3 儲存引擎",
    feat3Desc:
      "目錄級硬配額 max_gb、預配置 Segment、O_DIRECT pread/pwrite、S3-FIFO 原地淘汰、BLAKE3 校驗與原子 index.snap。",
    docToc: "文件目錄",
    blogTitle: "部落格",
    blogSub:
      "模型權重、SM80/SM86 執行階段最佳化、Rust 入口同步與可重現基準的發布說明。",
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
    navDoc: "ドキュメント",
    navBlog: "ブログ",
    heroTitle: "数秒で SM80+ / SM86 推論サーバーを起動",
    heroSubtitle:
      "インストール方法と CUDA バージョンを選択し、Rust HTTP フロントエンド（SGLANG_RUST_SERVER=1）向けの起動コマンドを生成します（SM70 は v100）。",
    step1Title: "GHCR イメージを取得、またはリポジトリをクローン",
    step1Desc:
      "Rust HTTP 入口、純 Rust 製 tsuki_l3 エンジン、SM80/SM86 汎用カーネルフォールバックを同梱。",
    step2Title: "SGLANG_RUST_SERVER=1 で起動",
    step2Desc:
      "Rust HTTP サーバーをポート 19080 で起動します。全 --Tsukinokan-Sglang-* オプションは既定で上流動作です。",
    step3Title: "OpenAI / Anthropic 互換 API に接続",
    step3Desc:
      "既定ポート 19080 で SSE キープアライブ、ツール呼び出し、推論パーサーをサポートします。",
    viewDocs: "ドキュメントを見る",
    pkgLabel: "インストール方法",
    cudaLabel: "CUDA バージョン",
    prefillGraphLabel: "Prefill グラフ",
    prefillGraphAuto: "自動 (VRAM別)",
    prefillGraphOff: "オフ",
    prefillGraphLight: "軽量 4 段階 (<=26.5G)",
    prefillGraphMedium: "中段階 6 段階 (<=49G)",
    runCmd: "実行コマンド",
    copy: "コピー",
    copied: "コピーしました",
    featuresTitle: "Rust HTTP 入口・tsuki_l3・SM80/SM86 カーネル",
    featuresSub:
      "すべての --Tsukinokan-Sglang-* フラグは既定で上流互換のオプトイン設計",
    feat1Title: "Rust HTTP 入口 (SGLANG_RUST_SERVER=1)",
    feat1Desc:
      "first_chunk 待ちなしで SSE を返し、キープアライブ・web_search 無視・cgroup 自動ワーカーに対応。",
    feat2Title: "SM80/SM86 汎用演算 & QSA",
    feat2Desc:
      "共通 FP8 E4M3FN ビットデコード、Marlin MXFP4 SM80+、DSA/GDP フォールバック、融合 Split-KV QSA。",
    feat3Title: "純 Rust tsuki_l3 L3 エンジン",
    feat3Desc:
      "max_gb ハード容量制限、O_DIRECT pread/pwrite、S3-FIFO 置換、BLAKE3 検証、原子 index.snap。",
    docToc: "ドキュメント目次",
    blogTitle: "ブログ",
    blogSub:
      "モデル重み、SM80/SM86 最適化、Rust 入口同期と再現可能なベンチマークのリリースノート。",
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
    navDoc: "Documentação",
    navBlog: "Blog",
    heroTitle: "Inicie um servidor SM80+ / SM86 em segundos",
    heroSubtitle:
      "Gere um comando com frontend HTTP em Rust (SGLANG_RUST_SERVER=1) para GPUs Ampere SM80/SM86+ (SM70 via v100).",
    step1Title: "Baixe a imagem GHCR ou clone o repositório",
    step1Desc:
      "Inclui frontend HTTP Rust, motor tsuki_l3 em Rust puro e fallbacks SM80/SM86.",
    step2Title: "Inicie com SGLANG_RUST_SERVER=1",
    step2Desc:
      "Executa o servidor Rust na porta 19080; todas as flags --Tsukinokan-Sglang-* mantêm o padrão upstream.",
    step3Title: "Conecte-se à API OpenAI / Anthropic",
    step3Desc:
      "Escuta na porta 19080 com heartbeat SSE opcional, tool calling e parsers de raciocínio.",
    viewDocs: "Ver documentação",
    pkgLabel: "Instalação",
    cudaLabel: "Versão do CUDA",
    prefillGraphLabel: "Gráfico de Prefill",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Desativado",
    prefillGraphLight: "Leve (<=26.5G)",
    prefillGraphMedium: "Médio (<=49G)",
    runCmd: "Executar comando",
    copy: "Copiar",
    copied: "Copiado",
    featuresTitle: "Frontend Rust, tsuki_l3 e kernels SM80/SM86",
    featuresSub:
      "Flags --Tsukinokan-Sglang-* opcionais com comportamento upstream por padrão",
    feat1Title: "Frontend HTTP Rust (SGLANG_RUST_SERVER=1)",
    feat1Desc:
      "Streaming SSE imediato com keepalive, filtro web_search e dimensionamento automático via cgroup.",
    feat2Title: "Operadores SM80/SM86 e QSA",
    feat2Desc:
      "Codec FP8 E4M3FN compartilhado, Marlin MXFP4 SM80+, fallbacks DSA/GDP e QSA Split-KV fundido.",
    feat3Title: "Motor L3 tsuki_l3 em Rust",
    feat3Desc:
      "Cota rígida max_gb, segmentos pré-alocados, O_DIRECT pread/pwrite, S3-FIFO, BLAKE3 e index.snap.",
    docToc: "Documentação",
    blogTitle: "Blog",
    blogSub:
      "Notas de versão sobre pesos de modelos, otimizações SM80/SM86 e frontend Rust.",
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
    navDoc: "Documentación",
    navBlog: "Blog",
    heroTitle: "Inicia un servidor SM80+ / SM86 en segundos",
    heroSubtitle:
      "Genera un comando con frontend HTTP en Rust (SGLANG_RUST_SERVER=1) para GPUs Ampere SM80/SM86+ (SM70 en v100).",
    step1Title: "Descarga la imagen de GHCR o clona el repositorio",
    step1Desc:
      "Incluye frontend HTTP Rust, motor tsuki_l3 en Rust puro y fallbacks SM80/SM86.",
    step2Title: "Inicia con SGLANG_RUST_SERVER=1",
    step2Desc:
      "Ejecuta el servidor Rust en el puerto 19080; todas las flags --Tsukinokan-Sglang-* siguen el comportamiento upstream por defecto.",
    step3Title: "Conéctate a la API OpenAI / Anthropic",
    step3Desc:
      "Escucha en el puerto 19080 con keepalive SSE opcional, llamadas a herramientas y parsers de razonamiento.",
    viewDocs: "Ver documentación",
    pkgLabel: "Instalación",
    cudaLabel: "Versión de CUDA",
    prefillGraphLabel: "Gráfico de Prefill",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Desactivado",
    prefillGraphLight: "Ligero (<=26.5G)",
    prefillGraphMedium: "Medio (<=49G)",
    runCmd: "Ejecutar comando",
    copy: "Copiar",
    copied: "Copiado",
    featuresTitle: "Frontend Rust, tsuki_l3 y kernels SM80/SM86",
    featuresSub:
      "Controles --Tsukinokan-Sglang-* opcionales con valores upstream por defecto",
    feat1Title: "Frontend HTTP Rust (SGLANG_RUST_SERVER=1)",
    feat1Desc:
      "Streaming SSE inmediato con keepalive, filtrado web_search y workers automáticos por cgroup.",
    feat2Title: "Operadores SM80/SM86 y QSA",
    feat2Desc:
      "Códec FP8 E4M3FN compartido, Marlin MXFP4 SM80+, fallbacks DSA/GDP y QSA Split-KV fusionado.",
    feat3Title: "Motor L3 tsuki_l3 en Rust",
    feat3Desc:
      "Cuota rígida max_gb, segmentos preasignados, O_DIRECT pread/pwrite, S3-FIFO, BLAKE3 e index.snap.",
    docToc: "Documentación",
    blogTitle: "Blog",
    blogSub:
      "Notas de versión sobre modelos, optimizaciones SM80/SM86 y frontend Rust.",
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
    navDoc: "Dokumentasi",
    navBlog: "Blog",
    heroTitle: "Jalankan server SM80+ / SM86 dalam hitungan detik",
    heroSubtitle:
      "Buat perintah frontend HTTP Rust (SGLANG_RUST_SERVER=1) untuk GPU Ampere SM80/SM86+ (SM70 lewat v100).",
    step1Title: "Tarik image GHCR atau kloning repositori",
    step1Desc:
      "Menyertakan frontend HTTP Rust, mesin tsuki_l3 Rust murni, dan fallback SM80/SM86.",
    step2Title: "Jalankan dengan SGLANG_RUST_SERVER=1",
    step2Desc:
      "Server Rust berjalan di port 19080; semua flag --Tsukinokan-Sglang-* default mengikuti upstream.",
    step3Title: "Hubungkan ke API OpenAI / Anthropic",
    step3Desc:
      "Port 19080 dengan heartbeat SSE opsional, tool calling, dan parser penalaran.",
    viewDocs: "Lihat Dokumentasi",
    pkgLabel: "Metode Instalasi",
    cudaLabel: "Versi CUDA",
    prefillGraphLabel: "Graf Prefill",
    prefillGraphAuto: "Otomatis (VRAM)",
    prefillGraphOff: "Nonaktif",
    prefillGraphLight: "Ringan (<=26.5G)",
    prefillGraphMedium: "Sedang (<=49G)",
    runCmd: "Perintah jalankan",
    copy: "Salin",
    copied: "Tersalin",
    featuresTitle: "Frontend Rust, tsuki_l3 & kernel SM80/SM86",
    featuresSub:
      "Opsi --Tsukinokan-Sglang-* opt-in dengan perilaku upstream sebagai bawaan",
    feat1Title: "Frontend HTTP Rust (SGLANG_RUST_SERVER=1)",
    feat1Desc:
      "Streaming SSE langsung dengan keepalive, filter web_search, dan ukuran worker cgroup otomatis.",
    feat2Title: "Operator SM80/SM86 & QSA",
    feat2Desc:
      "Codec FP8 E4M3FN bersama, Marlin MXFP4 SM80+, fallback DSA/GDP, dan QSA Split-KV fusion.",
    feat3Title: "Mesin L3 tsuki_l3 Rust",
    feat3Desc:
      "Kuota keras max_gb, segmen pra-alokasi, O_DIRECT pread/pwrite, S3-FIFO, BLAKE3, dan index.snap.",
    docToc: "Daftar Dokumentasi",
    blogTitle: "Blog",
    blogSub:
      "Catatan rilis bobot model, optimasi SM80/SM86, dan frontend Rust.",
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
    navDoc: "문서",
    navBlog: "블로그",
    heroTitle: "몇 초 만에 SM80+ / SM86 추론 서버 시작",
    heroSubtitle:
      "Ampere SM80/SM86+ GPU용 Rust HTTP 프론트엔드(SGLANG_RUST_SERVER=1) 실행 명령을 생성합니다(SM70은 v100).",
    step1Title: "GHCR 이미지를 받거나 저장소를 클론하세요",
    step1Desc:
      "Rust HTTP 프론트엔드, 순수 Rust tsuki_l3 엔진, SM80/SM86 범용 폴백을 포함합니다.",
    step2Title: "SGLANG_RUST_SERVER=1로 실행",
    step2Desc:
      "포트 19080에서 Rust HTTP 서버를 시작합니다. 모든 --Tsukinokan-Sglang-* 플래그는 기본값이 업스트림 동작입니다.",
    step3Title: "OpenAI / Anthropic 호환 API에 연결",
    step3Desc:
      "포트 19080에서 선택적 SSE keepalive, 도구 호출, 추론 파서를 지원합니다.",
    viewDocs: "문서 보기",
    pkgLabel: "설치 방식",
    cudaLabel: "CUDA 버전",
    prefillGraphLabel: "Prefill 그래프",
    prefillGraphAuto: "자동 (VRAM)",
    prefillGraphOff: "끔",
    prefillGraphLight: "가벼움 (<=26.5G)",
    prefillGraphMedium: "중간 (<=49G)",
    runCmd: "실행 명령",
    copy: "복사",
    copied: "복사됨",
    featuresTitle: "Rust HTTP 프론트엔드, tsuki_l3 & SM80/SM86 커널",
    featuresSub:
      "모든 --Tsukinokan-Sglang-* 플래그는 업스트림 기본 동작의 옵트인 설계",
    feat1Title: "Rust HTTP 프론트엔드 (SGLANG_RUST_SERVER=1)",
    feat1Desc:
      "first_chunk 대기 없는 SSE 스트리밍, keepalive, web_search 필터링, cgroup 자동 워커 지원.",
    feat2Title: "범용 SM80/SM86 & QSA 커널",
    feat2Desc:
      "공유 FP8 E4M3FN 코덱, Marlin MXFP4 SM80+, DSA/GDP 폴백, 융합 Split-KV QSA.",
    feat3Title: "순수 Rust tsuki_l3 L3 엔진",
    feat3Desc:
      "하드 max_gb 용량 제한, 사전 할당 세그먼트, O_DIRECT pread/pwrite, S3-FIFO, BLAKE3, index.snap.",
    docToc: "문서 목차",
    blogTitle: "블로그",
    blogSub:
      "모델 가중치, SM80/SM86 최적화 및 Rust 프론트엔드 릴리스 노트입니다.",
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
