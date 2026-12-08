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
- 本番用起動スクリプト（`scripts/launch.sh`）、永続 `/root/.cache` JIT キャッシュ、HiCache L2/L3（ホスト RAM + NVMe）対応
- PCIe 専用構成やペアワイズ NVLink 構成を自動判別するプリフライト &amp; トポロジー最適化（`scripts/preflight_check.py`）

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
`--speculative-algorithm NEXTN --speculative-adaptive-max-bs 5`（または `ENABLE_MTP=1 MTP_MAX_BS=5 scripts/launch.sh`）を指定すると、`batch_size < N` では自動的に MTP を有効化し（例：`c=1` で `~160 tok/s`）、`batch_size >= N` ではドラフトを `0` ステップに落として高スループット（例：`c=16` で `~1005 tok/s`）を維持します。*注：MTP 重み自体は VRAM に常駐します。*

---

## デプロイガイド

完全なデプロイ手順については、公式の [Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE デプロイガイド](https://tsukinokan-sglang.tsukinokan.com/#doc/qwen4-35b-a3b-w4a16-autoround-fp8ple) と [Tsukinokan 追加フラグ・既定値変更一覧](https://tsukinokan-sglang.tsukinokan.com/#doc/tsukinokan-defaults) を参照してください。

---

## マルチGPUトポロジー自動最適化

`main` ブランチにはトポロジー自動最適化が直接マージされています：`scripts/preflight_check.py` と `scripts/launch.sh`（`AUTO_TOPOLOGY=1`）が `nvidia-smi topo -m` を自動解析します：

- **`pairwise_nvlink`**（例：4 GPU で `0↔1` と `2↔3` が NVLink 接続）：`TP=2 + ATTN_DP_SIZE=2 + EP=4` を自動推奨し、NVLink ペアが隣接するよう `CUDA_VISIBLE_DEVICES` を並び替え、`NCCL_P2P_LEVEL=NVL` と NVLink 内 CustomAllReduce を維持します。
- **`pcie_only`**（例：4× SM86 PCIe 構成）：NUMA 跨ぎ（`SYS`）を検出し、`NCCL_SHM_DISABLE=0`、`TP > 2` 時の CustomAllReduce 無効化、`ATTN_DP_SIZE > 1` 時のみの `NCCL_P2P_DISABLE=1` / `NCCL_CUMEM_ENABLE=0` を自動設定します。

---

## Prefill CUDA Graph ポリシー（`v0.0.6+`）

Tsukinokan-Sglang はデフォルトで **Prefill CUDA Graph を無効化し、Decode CUDA Graph のみを維持** します（詳細は [Prefill CUDA Graph メモリポリシー](https://tsukinokan-sglang.tsukinokan.com/#doc/prefill-cuda-graph) を参照）。上流のデフォルト `breakable` プリフィルグラフは約 50 バケット（`bs=4..4096`）をキャプチャするため、`< SM89` GPU では `cuGraphInstantiateWithFlags` 時にドライバメモリが枯渇しやすくなります。

- **デフォルト動作**：Decode CUDA Graph **有効**、Prefill CUDA Graph **無効**。
- **手動有効化とバケット制限**：`--cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 512`（または `--cuda-graph-bs-prefill 16 64 256 1024`、あるいは `SGLANG_ENABLE_PREFILL_CUDA_GRAPH=1`）。
- **旧イメージ・上流イメージ**：`--disable-prefill-cuda-graph` を使用し、**`--disable-cuda-graph` は使用しないでください**。

---

## クイックスタート

**[https://tsukinokan-sglang.tsukinokan.com/](https://tsukinokan-sglang.tsukinokan.com/)** のコマンド生成ツールを使うか、以下を実行してください：

```bash
git clone https://github.com/tsukinokan-studio/Tsukinokan-Sglang.git
cd Tsukinokan-Sglang

# ビルド済み SM86 イメージを取得
docker pull ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest

# 永続 /root/.cache + fp8_e4m3 KV で起動
MODEL_DIR=/path/to/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE \
  scripts/launch.sh

# 40GB RAM + NVMe HiCache を有効化
ENABLE_HICACHE=1 HICACHE_SIZE=10 scripts/launch.sh

# 起動前チェックを実行
python3 scripts/preflight_check.py --tp 4 --kv-cache-dtype fp8_e4m3
```

---

## ブランチ構成

> **お知らせ（2026/12/07 東京時間時点）：** 上流 `sgl-project/sglang` の `main`（`v1.0.0`）はまだ Qwen4 に対応していません。本プロジェクトで Qwen4（`Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE` 等）を利用する場合は、**`dev`** ブランチ（`git clone -b dev ...`）または **`ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev`** をご利用ください。

- **`main`**：`< SM89` 最適化（FP8 PLE ビットデコード、融合 QSA paged decode、IEEE FP8 E4M3FN、トポロジー自動最適化）+ 公式サイト（`website/`、<https://tsukinokan-sglang.tsukinokan.com/> へ自動デプロイ）（`ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest` を自動ビルド）
- **`dev`**：Qwen4・Day-0 モデル対応ブランチ（上流 `qwen4` ベース + SM86 パッチ、`ghcr.io/tsukinokan-studio/tsukinokan-sglang:dev` を自動ビルド）
- **`v100`**：Tesla V100（SM70） (CUDA 12.8 / cu128)先行対応ブランチ（`ghcr.io/tsukinokan-studio/tsukinokan-sglang:v100` を自動ビルド；`dev` と同様の先行開発スタイルで `main` + SM70 FP16 / Triton Split-K W4A16 パッチを統合、Day-0 新モデルベースは含まず；実機 V100 での十分なテストは未完了）

> **アップストリームと Fork ネットワークについて：** 本リポジトリは [`sgl-project/sglang`](https://github.com/sgl-project/sglang)（Apache-2.0）をベースにしており、引き続き上流の変更を追従しています。GitHub の Fork ネットワークに属していないのは、リポジトリ作成時に Fork ボタンから作成し忘れたためであり意図的なものではありません。すでにパッケージやリリースが稼働しているため、このまま維持しています。
