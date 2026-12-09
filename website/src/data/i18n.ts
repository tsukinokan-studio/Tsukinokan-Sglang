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
}

export const UI_STRINGS: Record<Lang, UIStrings> = {
  en: {
    navHome: "Home",
    navDoc: "Docs",
    navBlog: "Blog",
    heroTitle: "Start an SM86 inference server in seconds",
    heroSubtitle:
      "Choose an installation method and CUDA version to generate a clean SGLang setup command for Ampere SM86 and older NVIDIA GPUs.",
    step1Title: "Pull the GHCR image or clone the repository",
    step1Desc:
      "Includes SM86 FP8/QSA patches and persistent JIT cache support.",
    step2Title: "Launch the inference server",
    step2Desc:
      "Starts the OpenAI-compatible server on port 19080 with the selected installation method.",
    step3Title: "Connect to the OpenAI-compatible API",
    step3Desc:
      "Listens on port 19080 by default and supports Qwen4 tool calling and reasoning parsers.",
    viewDocs: "View Documentation",
    pkgLabel: "Package",
    cudaLabel: "CUDA Version",
    prefillGraphLabel: "Prefill Graph",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Off",
    prefillGraphLight: "Light (20–24G)",
    prefillGraphMedium: "Medium (32–48G)",
    runCmd: "Run command",
    copy: "Copy",
    copied: "Copied",
    featuresTitle: "Engineered for < SM89 and legacy GPUs",
    featuresSub:
      "Fast, stable FP8 and fused QSA inference without Hopper or Ada hardware FP8 tensor cores",
    feat1Title: "FP8 PLE Bitwise Decode",
    feat1Desc:
      "Software IEEE 754 E4M3FN → fp32 → bf16 decoding for pinned PLE gathers on pre-Ada (< SM89) GPUs.",
    feat2Title: "Fused Split-KV QSA Decode",
    feat2Desc:
      "Removes per-layer compact_kv HBM copies, reaching 0.047–0.056 ms per layer and enabling the fp8_e4m3 KV cache.",
    feat3Title: "HiCache L2/L3 Persistence",
    feat3Desc:
      "Uses a 40GB host-RAM L2 cache and an NVMe L3 backend to recall 21.3K cached tokens in 1.110 seconds after a restart.",
    docToc: "Documentation",
    blogTitle: "Blog",
    blogSub:
      "Release notes for model weights, SM86 runtime optimizations, and reproducible consumer-GPU benchmarks.",
    launchCmd: "Launch command",
    adLabel: "ADVERTISEMENT",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
  },
  "zh-CN": {
    navHome: "首页",
    navDoc: "文档",
    navBlog: "博客",
    heroTitle: "数秒内启动 SM86 推理服务",
    heroSubtitle:
      "选择安装方式与 CUDA 版本，一键生成适用于 Ampere SM86 及更早 NVIDIA 显卡的 SGLang 安装命令。",
    step1Title: "拉取 GHCR 镜像或克隆仓库",
    step1Desc: "内置 SM86 FP8/QSA 补丁，并支持持久化 JIT 缓存。",
    step2Title: "启动推理服务",
    step2Desc:
      "使用所选安装方式启动 OpenAI 兼容服务，默认监听 19080 端口。",
    step3Title: "接入 OpenAI 兼容 API",
    step3Desc:
      "默认监听 19080 端口，支持 Qwen4 工具调用与推理标签解析。",
    viewDocs: "查看完整文档",
    pkgLabel: "安装方式",
    cudaLabel: "CUDA 版本",
    prefillGraphLabel: "Prefill 图捕获",
    prefillGraphAuto: "自动 (按显存)",
    prefillGraphOff: "关闭",
    prefillGraphLight: "轻量 4 档 (20–24G)",
    prefillGraphMedium: "中档 6 档 (32–48G)",
    runCmd: "运行命令",
    copy: "复制",
    copied: "已复制",
    featuresTitle: "专为 < SM89 及老架构显卡打造",
    featuresSub:
      "无需 Hopper/Ada 硬件 FP8 张量核心，也能高速稳定地运行 FP8 与融合 QSA 推理",
    feat1Title: "FP8 PLE 位级解码",
    feat1Desc:
      "在早于 Ada（< SM89）的显卡上，对固定内存中的 PLE 数据执行 IEEE 754 E4M3FN → fp32 → bf16 软件位级解码。",
    feat2Title: "融合 Split-KV QSA 解码",
    feat2Desc:
      "消除逐层 compact_kv 显存拷贝，单层延迟降至 0.047–0.056 ms，并解锁 fp8_e4m3 KV 缓存。",
    feat3Title: "HiCache L2/L3 持久化",
    feat3Desc:
      "使用 40GB 主机内存 L2 与 NVMe L3 后端，重启后 1.110 秒内召回 21.3K 缓存 token。",
    docToc: "文档目录",
    blogTitle: "博客",
    blogSub:
      "模型权重、SM86 运行时优化与可复现消费级显卡基准的发布说明。",
    launchCmd: "启动命令",
    adLabel: "AD · 广告",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
  },
  "zh-TW": {
    navHome: "首頁",
    navDoc: "文件",
    navBlog: "部落格",
    heroTitle: "數秒內啟動 SM86 推論服務",
    heroSubtitle:
      "選擇安裝方式與 CUDA 版本，一鍵產生適用於 Ampere SM86 及更早 NVIDIA 顯示卡的 SGLang 安裝指令。",
    step1Title: "拉取 GHCR 映像或複製儲存庫",
    step1Desc: "內建 SM86 FP8/QSA 修補程式，並支援持久化 JIT 快取。",
    step2Title: "啟動推理服務",
    step2Desc:
      "使用所選安裝方式啟動 OpenAI 相容服務，預設監聽 19080 埠。",
    step3Title: "連接 OpenAI 相容 API",
    step3Desc:
      "預設監聽 19080 連接埠，支援 Qwen4 工具呼叫與推理標籤解析。",
    viewDocs: "查看完整文件",
    pkgLabel: "安裝方式",
    cudaLabel: "CUDA 版本",
    prefillGraphLabel: "Prefill 圖擷取",
    prefillGraphAuto: "自動 (依顯存)",
    prefillGraphOff: "關閉",
    prefillGraphLight: "輕量 4 檔 (20–24G)",
    prefillGraphMedium: "中檔 6 檔 (32–48G)",
    runCmd: "執行指令",
    copy: "複製",
    copied: "已複製",
    featuresTitle: "專為 < SM89 及舊架構顯示卡打造",
    featuresSub:
      "無需 Hopper/Ada 硬體 FP8 張量核心，也能高速穩定執行 FP8 與融合 QSA 推論",
    feat1Title: "FP8 PLE 位元級解碼",
    feat1Desc:
      "在早於 Ada（< SM89）的顯示卡上，對固定記憶體中的 PLE 資料執行 IEEE 754 E4M3FN → fp32 → bf16 軟體位元級解碼。",
    feat2Title: "融合 Split-KV QSA 解碼",
    feat2Desc:
      "移除逐層 compact_kv 顯示記憶體複製，單層延遲降至 0.047–0.056 ms，並啟用 fp8_e4m3 KV 快取。",
    feat3Title: "HiCache L2/L3 持久化",
    feat3Desc:
      "使用 40GB 主機記憶體 L2 與 NVMe L3 後端，重新啟動後 1.110 秒內召回 21.3K 快取 token。",
    docToc: "文件目錄",
    blogTitle: "部落格",
    blogSub:
      "模型權重、SM86 執行階段最佳化與可重現消費級顯示卡基準的發布說明。",
    launchCmd: "啟動指令",
    adLabel: "AD · 廣告",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
  },
  ja: {
    navHome: "ホーム",
    navDoc: "ドキュメント",
    navBlog: "ブログ",
    heroTitle: "数秒で SM86 推論サーバーを起動",
    heroSubtitle:
      "インストール方法と CUDA バージョンを選択すると、Ampere SM86 および旧世代 NVIDIA GPU 向けの SGLang セットアップコマンドを生成します。",
    step1Title: "GHCR イメージを取得、またはリポジトリをクローン",
    step1Desc:
      "SM86 向け FP8/QSA パッチと永続 JIT キャッシュを同梱しています。",
    step2Title: "推論サーバーを起動",
    step2Desc:
      "選択したインストール方法で OpenAI 互換サーバーを起動し、デフォルトでポート 19080 を使用します。",
    step3Title: "OpenAI 互換 API に接続",
    step3Desc:
      "既定でポート 19080 をリッスンし、Qwen4 のツール呼び出しと推論パーサーをサポートします。",
    viewDocs: "ドキュメントを見る",
    pkgLabel: "インストール方法",
    cudaLabel: "CUDA バージョン",
    prefillGraphLabel: "Prefill グラフ",
    prefillGraphAuto: "自動 (VRAM別)",
    prefillGraphOff: "オフ",
    prefillGraphLight: "軽量 4 段階 (20–24G)",
    prefillGraphMedium: "中段階 6 段階 (32–48G)",
    runCmd: "実行コマンド",
    copy: "コピー",
    copied: "コピーしました",
    featuresTitle: "SM89 未満および旧世代 GPU 向けに設計",
    featuresSub:
      "Hopper/Ada のハードウェア FP8 テンソルコアなしでも、FP8 と融合 QSA 推論を高速かつ安定して実行",
    feat1Title: "FP8 PLE ビット単位デコード",
    feat1Desc:
      "Ada 以前（< SM89）の GPU で、ピン留めされた PLE データに対して IEEE 754 E4M3FN → fp32 → bf16 のソフトウェアデコードを実行します。",
    feat2Title: "融合 Split-KV QSA デコード",
    feat2Desc:
      "レイヤーごとの compact_kv HBM コピーを排除し、1 レイヤーあたり 0.047–0.056 ms を実現するとともに fp8_e4m3 KV キャッシュを有効化します。",
    feat3Title: "HiCache L2/L3 永続化",
    feat3Desc:
      "40GB のホスト RAM L2 と NVMe L3 バックエンドを使用し、再起動後に 21.3K トークンのキャッシュを 1.110 秒で復元します。",
    docToc: "ドキュメント目次",
    blogTitle: "ブログ",
    blogSub:
      "モデル重み、SM86 ランタイム最適化、再現可能なコンシューマー GPU ベンチマークのリリースノート。",
    launchCmd: "起動コマンド",
    adLabel: "広告",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
  },
  "pt-BR": {
    navHome: "Início",
    navDoc: "Documentação",
    navBlog: "Blog",
    heroTitle: "Inicie um servidor de inferência SM86 em segundos",
    heroSubtitle:
      "Escolha o método de instalação e a versão do CUDA para gerar um comando de configuração do SGLang para Ampere SM86 e GPUs NVIDIA mais antigas.",
    step1Title: "Baixe a imagem GHCR ou clone o repositório",
    step1Desc:
      "Inclui patches FP8/QSA para SM86 e suporte a cache JIT persistente.",
    step2Title: "Inicie o servidor de inferência",
    step2Desc:
      "Inicia o servidor compatível com OpenAI na porta 19080 usando o método de instalação selecionado.",
    step3Title: "Conecte-se à API compatível com OpenAI",
    step3Desc:
      "Escuta na porta 19080 por padrão e oferece suporte a chamadas de ferramentas e parsers de raciocínio do Qwen4.",
    viewDocs: "Ver documentação",
    pkgLabel: "Instalação",
    cudaLabel: "Versão do CUDA",
    prefillGraphLabel: "Gráfico de Prefill",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Desativado",
    prefillGraphLight: "Leve (20–24G)",
    prefillGraphMedium: "Médio (32–48G)",
    runCmd: "Executar comando",
    copy: "Copiar",
    copied: "Copiado",
    featuresTitle: "Desenvolvido para GPUs < SM89 e legadas",
    featuresSub:
      "Inferência FP8 e QSA fundida rápida e estável sem os tensor cores FP8 de hardware das GPUs Hopper ou Ada",
    feat1Title: "Decodificação bit a bit do FP8 PLE",
    feat1Desc:
      "Decodificação em software IEEE 754 E4M3FN → fp32 → bf16 para gathers de PLE fixados na memória em GPUs anteriores a Ada (< SM89).",
    feat2Title: "Decodificação QSA Split-KV fundida",
    feat2Desc:
      "Elimina cópias de HBM compact_kv por camada, reduzindo para 0,047–0,056 ms por camada e habilitando o cache KV fp8_e4m3.",
    feat3Title: "Persistência HiCache L2/L3",
    feat3Desc:
      "Usa cache L2 de 40 GB na RAM do host e backend L3 em NVMe para recuperar 21,3K tokens em cache em 1,110 s após reiniciar.",
    docToc: "Documentação",
    blogTitle: "Blog",
    blogSub:
      "Notas de versão sobre pesos de modelos, otimizações do runtime SM86 e benchmarks reproduzíveis em GPUs de consumidor.",
    launchCmd: "Comando de inicialização",
    adLabel: "ANÚNCIO",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
  },
  es: {
    navHome: "Inicio",
    navDoc: "Documentación",
    navBlog: "Blog",
    heroTitle: "Inicia un servidor de inferencia SM86 en segundos",
    heroSubtitle:
      "Elige el método de instalación y la versión de CUDA para generar un comando de configuración de SGLang para Ampere SM86 y GPUs NVIDIA más antiguas.",
    step1Title: "Descarga la imagen de GHCR o clona el repositorio",
    step1Desc:
      "Incluye parches FP8/QSA para SM86 y compatibilidad con caché JIT persistente.",
    step2Title: "Inicia el servidor de inferencia",
    step2Desc:
      "Inicia el servidor compatible con OpenAI en el puerto 19080 usando el método de instalación seleccionado.",
    step3Title: "Conéctate a la API compatible con OpenAI",
    step3Desc:
      "Escucha en el puerto 19080 de forma predeterminada y admite llamadas a herramientas y analizadores de razonamiento de Qwen4.",
    viewDocs: "Ver documentación",
    pkgLabel: "Instalación",
    cudaLabel: "Versión de CUDA",
    prefillGraphLabel: "Gráfico de Prefill",
    prefillGraphAuto: "Auto (VRAM)",
    prefillGraphOff: "Desactivado",
    prefillGraphLight: "Ligero (20–24G)",
    prefillGraphMedium: "Medio (32–48G)",
    runCmd: "Ejecutar comando",
    copy: "Copiar",
    copied: "Copiado",
    featuresTitle: "Diseñado para GPUs < SM89 y de arquitecturas anteriores",
    featuresSub:
      "Inferencia FP8 y QSA fusionada rápida y estable sin los núcleos tensoriales FP8 de hardware de Hopper o Ada",
    feat1Title: "Decodificación bit a bit de FP8 PLE",
    feat1Desc:
      "Decodificación por software IEEE 754 E4M3FN → fp32 → bf16 para recopilaciones PLE fijadas en memoria en GPUs anteriores a Ada (< SM89).",
    feat2Title: "Decodificación QSA Split-KV fusionada",
    feat2Desc:
      "Elimina las copias de HBM compact_kv por capa, reduce a 0,047–0,056 ms por capa y habilita la caché KV fp8_e4m3.",
    feat3Title: "Persistencia HiCache L2/L3",
    feat3Desc:
      "Usa una caché L2 de 40 GB en RAM del host y un backend L3 en NVMe para recuperar 21,3K tokens en caché en 1,110 s tras reiniciar.",
    docToc: "Documentación",
    blogTitle: "Blog",
    blogSub:
      "Notas de versión sobre pesos de modelos, optimizaciones del runtime SM86 y benchmarks reproducibles en GPUs de consumo.",
    launchCmd: "Comando de inicio",
    adLabel: "ANUNCIO",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
  },
  id: {
    navHome: "Beranda",
    navDoc: "Dokumentasi",
    navBlog: "Blog",
    heroTitle: "Jalankan server inferensi SM86 dalam hitungan detik",
    heroSubtitle:
      "Pilih metode instalasi dan versi CUDA untuk membuat perintah penyiapan SGLang untuk Ampere SM86 dan GPU NVIDIA lama.",
    step1Title: "Tarik image GHCR atau kloning repositori",
    step1Desc:
      "Menyertakan patch FP8/QSA untuk SM86 dan dukungan cache JIT persisten.",
    step2Title: "Jalankan server inferensi",
    step2Desc:
      "Menjalankan server yang kompatibel dengan OpenAI pada port 19080 menggunakan metode instalasi yang dipilih.",
    step3Title: "Hubungkan ke API yang kompatibel dengan OpenAI",
    step3Desc:
      "Mendengarkan port 19080 secara default dan mendukung pemanggilan alat serta parser penalaran Qwen4.",
    viewDocs: "Lihat Dokumentasi",
    pkgLabel: "Metode Instalasi",
    cudaLabel: "Versi CUDA",
    prefillGraphLabel: "Graf Prefill",
    prefillGraphAuto: "Otomatis (VRAM)",
    prefillGraphOff: "Nonaktif",
    prefillGraphLight: "Ringan (20–24G)",
    prefillGraphMedium: "Sedang (32–48G)",
    runCmd: "Perintah jalankan",
    copy: "Salin",
    copied: "Tersalin",
    featuresTitle: "Dirancang untuk GPU < SM89 dan generasi lama",
    featuresSub:
      "Inferensi FP8 dan QSA fusion yang cepat serta stabil tanpa tensor core FP8 perangkat keras Hopper atau Ada",
    feat1Title: "Dekode Bitwise FP8 PLE",
    feat1Desc:
      "Dekode perangkat lunak IEEE 754 E4M3FN → fp32 → bf16 untuk pengumpulan PLE yang dipin di memori pada GPU sebelum Ada (< SM89).",
    feat2Title: "Dekode QSA Split-KV Fusion",
    feat2Desc:
      "Menghilangkan salinan HBM compact_kv per lapisan, mencapai 0,047–0,056 ms per lapisan, dan mengaktifkan cache KV fp8_e4m3.",
    feat3Title: "Persistensi HiCache L2/L3",
    feat3Desc:
      "Menggunakan cache L2 RAM host 40 GB dan backend L3 NVMe untuk memulihkan 21,3K token cache dalam 1,110 detik setelah restart.",
    docToc: "Daftar Dokumentasi",
    blogTitle: "Blog",
    blogSub:
      "Catatan rilis tentang bobot model, optimasi runtime SM86, dan benchmark GPU konsumen yang dapat direproduksi.",
    launchCmd: "Perintah peluncuran",
    adLabel: "IKLAN",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
  },
  ko: {
    navHome: "홈",
    navDoc: "문서",
    navBlog: "블로그",
    heroTitle: "몇 초 만에 SM86 추론 서버 시작",
    heroSubtitle:
      "설치 방식과 CUDA 버전을 선택하면 Ampere SM86 및 이전 NVIDIA GPU용 SGLang 설정 명령을 생성합니다.",
    step1Title: "GHCR 이미지를 받거나 저장소를 클론하세요",
    step1Desc:
      "SM86 FP8/QSA 패치와 영구 JIT 캐시 지원이 포함되어 있습니다.",
    step2Title: "추론 서버 시작",
    step2Desc:
      "선택한 설치 방식으로 OpenAI 호환 서버를 시작하며 기본 포트는 19080입니다.",
    step3Title: "OpenAI 호환 API에 연결하세요",
    step3Desc:
      "기본적으로 19080 포트에서 수신하며 Qwen4 도구 호출과 추론 파서를 지원합니다.",
    viewDocs: "문서 보기",
    pkgLabel: "설치 방식",
    cudaLabel: "CUDA 버전",
    prefillGraphLabel: "Prefill 그래프",
    prefillGraphAuto: "자동 (VRAM)",
    prefillGraphOff: "끔",
    prefillGraphLight: "가벼움 (20–24G)",
    prefillGraphMedium: "중간 (32–48G)",
    runCmd: "실행 명령",
    copy: "복사",
    copied: "복사됨",
    featuresTitle: "SM89 미만 및 구형 GPU를 위해 설계",
    featuresSub:
      "Hopper/Ada 하드웨어 FP8 텐서 코어 없이도 빠르고 안정적인 FP8 및 융합 QSA 추론",
    feat1Title: "FP8 PLE 비트 단위 디코드",
    feat1Desc:
      "Ada 이전(< SM89) GPU에서 고정된 PLE 데이터에 대해 IEEE 754 E4M3FN → fp32 → bf16 소프트웨어 디코드를 수행합니다.",
    feat2Title: "융합 Split-KV QSA 디코드",
    feat2Desc:
      "레이어별 compact_kv HBM 복사를 제거해 레이어당 0.047–0.056ms로 줄이고 fp8_e4m3 KV 캐시를 활성화합니다.",
    feat3Title: "HiCache L2/L3 영구 저장",
    feat3Desc:
      "40GB 호스트 RAM L2와 NVMe L3 백엔드를 사용해 재시작 후 1.110초 만에 21.3K 캐시 토큰을 복원합니다.",
    docToc: "문서 목차",
    blogTitle: "블로그",
    blogSub:
      "모델 가중치, SM86 런타임 최적화, 재현 가능한 소비자용 GPU 벤치마크에 대한 릴리스 노트입니다.",
    launchCmd: "시작 명령",
    adLabel: "광고",
    footerLeft: "Tsukinokan-Sglang · Apache-2.0",
  },
};
