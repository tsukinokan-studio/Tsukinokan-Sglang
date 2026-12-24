<div align="center">

<p>
  <img src="assets/tsukinokan-banner.svg" alt="Tsukinokan-Sglang" width="760" />
</p>

<h1>Tsukinokan-Sglang</h1>

<p><strong>&lt; SM89・旧世代 NVIDIA GPU を再び高速化 · 高速 SGLang 推論ディストリビューション</strong></p>

<p>
  <a href="https://tsukinokan-sglang.tsukinokan.com/"><img src="https://img.shields.io/badge/Website-tsukinokan--sglang.tsukinokan.com-60a5fa?style=flat-square" alt="Website"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-3b82f6?style=flat-square" alt="License"></a>
</p>

<p>
  <a href="https://tsukinokan-sglang.tsukinokan.com/">🌙 公式サイト &amp; ワンクリック起動</a> ·
  <a href="#クイックスタート">⚡ クイックスタート</a> ·
  <a href="#sm86-コア最適化">🛠️ SM86 最適化</a> ·
  <a href="#マルチgpuトポロジー自動最適化">🔀 トポロジー</a> ·
  <a href="https://tsukinokan-sglang.tsukinokan.com/">📖 パラメータ・ドキュメント</a> ·
  <a href="https://tsukinokan-sglang.tsukinokan.com/#doc/qwen4-35b-a3b-w4a16-autoround-fp8ple">🚀 Qwen4 デプロイガイド</a>
</p>

<p>
  <a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a> | <strong>日本語</strong>
</p>

</div>

---

> 🌙 **インタラクティブ起動ジェネレーター・パラメータ解説・モデル公開情報**
>
> 公式サイト **[https://tsukinokan-sglang.tsukinokan.com/](https://tsukinokan-sglang.tsukinokan.com/)** にて、GPU・コンテキスト・並列構成に応じたコマンド生成、CLI パラメータ解説、および **`TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE`** のリリース情報を公開しています。

---

## 概要

**Tsukinokan-Sglang** は、**`< SM89` 世代の NVIDIA GPU（Ampere SM86 およびそれ以前のアーキテクチャ）** で発生する SGLang のハードウェア `fp8e4nv` エラーを解消し、**`TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE`** などのモデルをより高速に動作させる推論ディストリビューションです。

- 実機検証済みの 3 つの `< SM89` パッチ（ソフトウェア IEEE 754 FP8 E4M3FN デコードと融合 QSA カーネルによる **`3.96×–4.87×`** 高速化）
- `docker run` / `python3 -m sglang.launch_server` による直接起動（[公式サイトのコマンド生成ツール](https://tsukinokan-sglang.tsukinokan.com/)対応）、永続 `/root/.cache` JIT キャッシュ、HiCache L2/L3（ホスト RAM + NVMe）対応
- 起動時組み込みトポロジー自動最適化（`python/sglang/srt/utils/tsukinokan_topology.py`）とプリフライトチェッカー（`scripts/preflight_check.py`）による PCIe / NVLink マルチ GPU 自動判別

- **公式サイト:** <https://tsukinokan-sglang.tsukinokan.com/>
- **Tsukinokan Studio:** <https://tsukinokan.com/>
- **コンテナイメージ:** `ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest`

---

## SM86 コア最適化

### 1. FP8 PLE ビットデコード（`python/sglang/srt/models/qwen4_exp.py`）
ネイティブ `fp8e4nv` を持たない `< SM89` GPU 向けに、`_gather_ple_embedding_from_pinned_kernel` 内で **IEEE 754 FP8 E4M3FN → fp32 → bf16** のビット演算デコードを実装し、FP8 PLE のピン留めホストメモリオフロードを有効化します。

### 2. 融合 Split-KV QSA Paged Decode（`python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`）
`major < 9` の GPU を `_should_use_triton_packed_decode` と `_forward_triton_fused_sparse` 経由で直接 Split-KV Triton カーネルへルーティングし、層ごとの `compact_kv` HBM コピーを削減します。

### 3. IEEE FP8 E4M3FN デコード &amp; Split-KV カーネル（`python/sglang/srt/layers/attention/qsa/sparse_attn.py`）
整数ビットキャストによる正確な IEEE 754 FP8 E4M3FN → fp32 デコード（`_decode_fp8_e4m3fn`）を実装し、SM86 で `--kv-cache-dtype fp8_e4m3` を解禁。単層マイクロベンチマークで **`0.047–0.056 ms`/層**（従来比 **`3.96×–4.87×`** 高速化）を達成しています。

### 4. バッチサイズ自動 MTP（`--speculative-adaptive-max-bs N`）
`sglang.launch_server` に `--speculative-algorithm NEXTN --speculative-adaptive-max-bs 5` を指定すると、`batch_size < N` では自動的に MTP を有効化し（例：`c=1` で `~160 tok/s`）、`batch_size >= N` ではドラフトを `0` ステップに落として高スループット（例：`c=16` で `~1005 tok/s`）を維持します。*注：MTP 重み自体は VRAM に常駐します。*

---

## デプロイガイド

完全なデプロイ手順については、公式の [Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE デプロイガイド](https://tsukinokan-sglang.tsukinokan.com/#doc/qwen4-35b-a3b-w4a16-autoround-fp8ple) と [Tsukinokan 追加フラグ・既定値変更一覧](https://tsukinokan-sglang.tsukinokan.com/#doc/tsukinokan-defaults) を参照してください。

---

## マルチGPUトポロジー自動最適化

起動時トポロジー自動最適化（`python/sglang/srt/utils/tsukinokan_topology.py`、`TSUKINOKAN_AUTO_TOPOLOGY=0` で無効化可）と `scripts/preflight_check.py` が `nvidia-smi topo -m` を自動解析します：

- **`pairwise_nvlink` / `island_nvlink`**（例：4 GPU `0↔2` / `1↔3` や 8 GPU `2×4` アイランド）：`CUDA_VISIBLE_DEVICES` を並び替え（`world < gpu_count` 時はアイランド単位で選択）、NVLink P2P を維持したまま `NCCL_P2P_LEVEL=NVL` を設定し、NUMA 跨ぎ（`SYS`）構成では `NCCL_MIN_NCHANNELS=4` を追加して CustomAllReduce を有効に保ちます。
- **`pcie_only`**（例：4× SM86 PCIe 構成）：単一ノード複数 GPU で `NCCL_IB_DISABLE=1` と `NCCL_SHM_DISABLE=0` を有効化し、NUMA 跨ぎ時は `NCCL_MIN_NCHANNELS=4` を付与、`TP > 2` で CustomAllReduce を無効化し、`--attn-dp-size > 1` 時のみ `NCCL_P2P_DISABLE=1` / `NCCL_CUMEM_ENABLE=0` を設定します。

---

## Prefill CUDA Graph ポリシー（`v0.0.6+`）

Tsukinokan-Sglang は**各 GPU の VRAM に応じて Prefill CUDA Graph の段階を自動選択**し、Decode CUDA Graph はそのまま維持します（詳細は [Prefill CUDA Graph メモリポリシー](https://tsukinokan-sglang.tsukinokan.com/#doc/prefill-cuda-graph) を参照）。これにより `< SM89` GPU で上流の固定 `breakable` 事前キャプチャによるドライバメモリ枯渇を回避します。

- **`<= 16 GB`**：**無効**（0 MB、OOM を回避）。
- **`18–26 GB`**（例：RTX 3080 20G / 3090 / 4090）：**breakable**、4 段階の軽量バケット `[32, 128, 256, 512]`（約 128 MB/GPU）。
- **`28–48 GB`**（例：V100 32G / A100 40G / L40S）：**breakable**、6 段階の中バケット `[32, 64, 128, 256, 512, 1024]`（約 192 MB/GPU）。
- **`> 48 GB`**（例：A100 80G / H100 / H200）：**breakable**、上流の完全なバケットセット。
- **上書き**：`SGLANG_ENABLE_PREFILL_CUDA_GRAPH=0/1` を設定する、`--disable-prefill-cuda-graph` で完全に無効化する（**`--disable-cuda-graph` は使用しない**）、または `--cuda-graph-bs-prefill ...` で固定バケットを指定する。

---

## クイックスタート

**[https://tsukinokan-sglang.tsukinokan.com/](https://tsukinokan-sglang.tsukinokan.com/)** のコマンド生成ツールを使うか、以下を実行してください：

```bash
# ビルド済み SM86 イメージを取得（Qwen4 は :dev を使用）
docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev

# 永続 /root/.cache + fp8_e4m3 KV で起動
docker run -d --name tsukinokan-sglang --gpus all --ipc=host --network=host --ulimit memlock=-1 \
  -v /path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE:/models:ro \
  -v ./cache/sglang:/root/.cache \
  ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev \
  python3 -m sglang.launch_server \
    --model-path /models \
    --tp 4 --ep 4 --kv-cache-dtype fp8_e4m3 \
    --attention-backend triton --ple-offload-embedding \
    --trust-remote-code --mem-fraction-static 0.78 \
    --host 127.0.0.1 --port 19080

# 起動前チェックを実行
python3 scripts/preflight_check.py --tp 4 --kv-cache-dtype fp8_e4m3
```

- リモートアクセスを許可する前に、認証を設定し、サービスのネットワークを分離してください。`--trust-remote-code` は、信頼できるモデルのバージョンを固定した場合にのみ使用してください。
- FA2 がインストールされている SM86 環境では、`SGLANG_OPT_USE_SM86_QSA_FUSED_DECODE=1` を設定すると、試験的に Triton の融合 QSA デコードを FA2 より優先できます。このフラグは既定で無効で、FA2 がない場合の Triton へのフォールバックには影響しません。高速化は保証されません。

---

## ブランチ構成

> **お知らせ（2026/12/07 東京時間時点）：** 上流 `sgl-project/sglang` の `main`（`v1.0.0`）はまだ Qwen4 に対応していません。本プロジェクトで Qwen4（`Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE` 等）を利用する場合は、**`dev`** ブランチ（`git clone -b dev ...`）または **`ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev`** をご利用ください。

- **`main`**：`< SM89` 最適化（FP8 PLE ビットデコード、融合 QSA paged decode、IEEE FP8 E4M3FN、トポロジー自動最適化）+ 公式サイト（`website/`、<https://tsukinokan-sglang.tsukinokan.com/> へ自動デプロイ）（`ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest` を自動ビルド）
- **`dev`**：Qwen4・Day-0 モデル対応ブランチ（Dockerfile でベースイメージをダイジェストで固定し、現在のソースから SGLang をインストールして、`ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev` を自動ビルド）
- **`v100`**：Tesla V100（SM70）先行対応ブランチ（`ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100` を自動ビルド；`dev` と同様の先行開発スタイルで `main` + SM70 FP16 / Triton Split-K W4A16 パッチを統合、Day-0 新モデルベースは含まず；実機 V100 での十分なテストは未完了）

> **アップストリームと Fork ネットワークについて：** 本リポジトリは [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（Apache-2.0）をベースにしており、引き続き上流の変更を追従しています。GitHub の Fork ネットワークに属していないのは、リポジトリ作成時に Fork ボタンから作成し忘れたためであり意図的なものではありません。すでにパッケージやリリースが稼働しているため、このまま維持しています。
