# ONEMU — On-demand NVMe-enabled Memory Unification

[English (README.md)](README.md) | **日本語**

**[Strata](https://github.com/Niko1221/Strata) 上に構築した実験的な3階層 NVMe KV キャッシュ（VRAM → Host RAM Cache → NVMe）。RTX 5060（8 GB VRAM）＋32 GB RAM で、35B MoE（Qwen4-35B-A3B、K8V4＋MTP）の約1Mトークンの合成実験を完走しました。** *(旧称 `Jimoto-no-MFlashKV`)*

[アーキテクチャ](docs/ONEMU_ARCHITECTURE.md) · [詳細ベンチマーク](docs/BENCHMARKS.md) · [外部監査レポート](bench/mflashkv_audit/AUDIT_REPORT.md) · [クイックスタート](#クイックスタートwindows--cuda) · [コントリビュート方針](.github/CONTRIBUTING.md)

> [!NOTE]
> **リファレンス実装・保守保証なし:** 本リポジトリは個人の実験・リファレンス実装として MIT ライセンスのもと **現状有姿（as-is）** で公開しています。GitHub Issues は意図的に無効化しており、継続的なメンテナンスやサポートは保証しません。**フォーク、独自改良、上流 Strata や他エンジンへの自由な取り込みは大歓迎です！** すでに判明している高速化・改善ポイントは **[今後の最適化・改善課題一覧（英語）](docs/ONEMU_ARCHITECTURE.md#6-open-optimization--hardening-opportunities-for-forks--upstream)** にまとめてあります。

---

## ONEMU が解決する課題

32 GB RAM の報告構成では、1M コンテキストの RAM バックエンドが K8V4 KV 約7.97 GiB＋MTP ホストバックアップ約1 GiBを確保し、MoE領域（19.92 GiB）のメモリ圧迫が生じました。これは同条件での1Mスループット比較ではありません。

**ONEMU** は VRAM・容量制限付き Host RAM Cache（Exact-LRU）・非バッファ DirectFile NVMe を統合します。既存の量子化済みKVバイトを追加量子化せず保存する設計です。公開データセット2件のgreedy A/B試験で生成トークンIDが一致しましたが、一般的な出力・数値一致を保証するものではありません。

### 主な実測ハイライト

> **検証構成:** RTX 5060 (8 GB VRAM) / 32 GB RAM / Gen4 NVMe · **[`onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF)（`UD-Q4_K_XL`, GGUF 合計 `33.75 GiB`：`23.02 GiB` 本体 + `10.73 GiB` PLE / MoE アリーナ `19.92 GiB`）** の MTP を最新（Dec 7 更新版 Unsloth `Q8_0` `1.87 GiB` → Strata `IQ4_NL` 化 `542 MiB` VRAM）へ差し替えた構成 · `--kv k8v4`（1M 時 `8.12 GiB`）。

| ベンチマーク | 結果 | 補足 |
|---|---|---|
| **約256K 出力一致試験**（MRCR 242K・BABILong 255K、強制NVMe退避） | 生成トークンID一致（341/341・14/14）、報告されたチェックサムエラー0 | 2サンプルのみ。RAM/SSD decode: 14.91/18.09、13.83/9.04 tok/s |
| **242K MRCR**（1サンプル・5 seed・MTP ON） | 設定された採点基準で5/5、decode中央値54.56 tok/s | 再開3ターンはスクリプト上の判定を通過、TTFT約1.5秒 |
| **約1M 合成スケーリング**（入力1,048,000 tok） | decode 19.82 tok/s | 合計1,048,128 tokまで報告上OOM・エラーなし。品質評価ではない |
| **約1M MRCR**（1サンプル・994,974 tok、cold prefill 1回＋再開4回） | decode中央値12.13 tok/s、採点基準0/5、スコア中央値0.0798 | cold prefill約114分、論理NVMe読み出し約8.03 TB、報告上OOM/クラッシュなし |

> 全スケーリング表・RAM Cache 容量スイープは **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**、36ランすべての JSON・サニタイズ済み生ログ・SHA-256 ハッシュは **[`bench/mflashkv_audit/AUDIT_REPORT.md`](bench/mflashkv_audit/AUDIT_REPORT.md)** を参照してください。

---

## 3階層アーキテクチャ概要

```text
+-------------------------------------------------------------------+
| VRAM (Tier 1) — --kv-resident 4096 (10 QSA層で計 32 MiB, K8V4)    |
+-----------------------------^-------------------------------------+
                              | PCIe UVA / Coalesced uint4 コピー
+-----------------------------v-------------------------------------+
| Host RAM Cache (Tier 2) — --kv-cache-mb N|auto (Exact-LRU)        |
|   固定アドレス・ピン留めプール、AoS スーパーページ (Q4_0/K8V4/INT8/FP16) |
+-----------------------------^-------------------------------------+
                              | DirectFile Overlapped IOCP (QD=32)
+-----------------------------v-------------------------------------+
| NVMe (Tier 3) — --kv-ssd-path (非バッファ直接 I/O)                 |
|   1,048,576 コンテキスト時: 5.63 GiB (Q4_0) / 8.12 GiB (K8V4)      |
+-------------------------------------------------------------------+
```

- **KVバイトを保持するページング設計**: Partial-Superpage Read-Modify-Write（`layer_gen`）、障害安全完了・Short-I/O 拒否、Transactional Prefetch、および任意有効化できる 64-bit FNV-1a checksum 検証（`STRATA_KV_SSD_VERIFY=1`）。
- **自動 RAM 予算計算**: `--kv-cache-mb auto` が空き RAM と MoE 領域から Host RAM Cache 容量を自動決定し、MoE領域のメモリ確保を支援しますが、RAM常駐を保証しません。
- **単体検証スイート**: GPU やモデル不要で実行できる 7 つの CPU + NVMe テストスイート（`kv_ssd_tier_test`）が Windows (MSVC/IOCP) および Linux (GCC/`O_DIRECT`) CI で自動実行されます。

技術詳細（AoS レイアウト・RMW・自動計算式・Suites 1–7）は **[`docs/ONEMU_ARCHITECTURE.md`](docs/ONEMU_ARCHITECTURE.md)**（英語）を参照してください。

---

## クイックスタート（Windows + CUDA）

### 動作前提
- Windows 11 x64、NVIDIA GPU（RTX 5060 `sm_120`, 8 GB VRAM で検証済み）、35B MoE 用に 32 GB RAM 推奨
- Visual Studio 2022 Build Tools（`C++ によるデスクトップ開発`）＋ Ninja ＋ NVIDIA CUDA Toolkit（13.0+）
- Python 3.10+（ベンチマーク・完全一致検証・MTP 変換スクリプト用）

### 1. クローン・ビルド・単体テスト

```powershell
git clone https://github.com/onemunanoyo/ONEMU.git
cd ONEMU

# strata.exe のビルド ＋ CPU/DirectFile NVMe 単体テスト（Suites 1–7）を実行:
.\scripts\mflashkv\build_windows.ps1 -RunUnitTest

# モデル・GPU なしで単体テストのみ実行する場合:
.\scripts\mflashkv\build_windows.ps1 -UnitTestOnly
```

### 2. （任意）最新 Unsloth MTP ドラフトヘッドを `iq4_nl` 化

[`onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF)（`UD-Q4_K_XL`）の MTP を、[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) の最新 Dec 7 更新版 `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`（`1.87 GiB`）に更新して `iq4_nl` 形式へパックすると、MTP の VRAM 使用量が **929 MiB → 542 MiB** に削減され、1M コンテキスト時の VRAM エキスパートスロットを +387 MiB 増やせます：

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir .\mtp-download
python .\terminal\tools\qwen4_mtp_rt.py `
  --gguf .\mtp-download\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf `
  --out  .\mtp-rt-dec7-iq4nl `
  --experts iq4_nl
```

### 3. 1M コンテキスト起動（K8V4 + NVMe ティア + MTP）

```powershell
.\scripts\mflashkv\run_1m_k8v4.ps1 `
  -Pack    "path\to\strata-pack-dir" `
  -Native  "path\to\trunk40.gguf" `
  -Ple     "path\to\model-00002-of-00002.gguf" `
  -Profile "path\to\expert-profile-40x256.bin" `
  -Mtp     ".\mtp-rt-dec7-iq4nl" `
  -KvCacheMb auto
```

> **ヒント**: 8 GB VRAM 環境での 1M コンテキスト時は、WDDM 共有メモリへの溢れを防ぐため `-Prefill 512`（デフォルト）を維持してください。

---

## CLI フラグ・環境変数

| フラグ / 環境変数 | デフォルト | 説明 |
|---|---:|---|
| `--kv-tier ram\|ssd` | `ram` | `--kv-resident` 有効時の KV バッキングストア（`ssd` で Host RAM Cache + DirectFile NVMe を有効化）。 |
| `--kv-cache-mb N\|auto` | `auto` | Host RAM Cache (Tier 2) のピン留め容量 (MiB)。`auto` は `[256..4096]` MiB で自動決定。 |
| `--kv-ssd-path PATH` | OS 一時ファイル | 非バッファ NVMe バッキングファイルのパス（有効な QSA 層数 × コンテキスト長で動的確保）。 |
| `STRATA_KV_SSD_VERIFY=1` | `0` | NVMe の全書き込み・読み込み・RMW ラウンドトリップで 64-bit FNV-1a checksum 検証を有効化。 |
| `STRATA_KV_CACHE_HEADROOM_MIB` | `3072` | `--kv-cache-mb auto` が確保する Host RAM 安全マージン (MiB)。 |

---

## ドキュメント一覧

| ドキュメント | 内容 |
|---|---|
| [`docs/ONEMU_ARCHITECTURE.md`](docs/ONEMU_ARCHITECTURE.md) | 3階層設計、AoS スーパーページ、障害安全・チェックサム、自動容量計算式、単体テスト Suites 1–7（英語） |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | 公開・合成ベンチマーク全表、RAM Cache 容量スイープ、再現コマンド（英語） |
| [`bench/mflashkv_audit/AUDIT_REPORT.md`](bench/mflashkv_audit/AUDIT_REPORT.md) | 固定 HF リビジョン・JSON・サニタイズ済み生ログ付きの自動生成 36ラン監査レポート（英語） |
| [`docs/STRATA_UPSTREAM_README.md`](docs/STRATA_UPSTREAM_README.md) | 上流 Strata のオリジナル README |
| [`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md) / [`.github/SECURITY.md`](.github/SECURITY.md) | コントリビュート方針（保守保証なし・フォーク歓迎）およびセキュリティ / NVMe 一時ファイルの注意点 |

---

## ステータス・既知の制限

- **主要検証環境**: Windows 11 + CUDA 13.0+（`sm_120`）で E2E 実機検証済み。POSIX `O_DIRECT` は Linux CI 単体テスト（`kv_ssd_tier_test`）を通過しており、Linux 実機 GPU 検証は未実施です。
- **超長文プリフィル（512K–1M）**: 現行プリフィルはチャンクごとに KV 履歴を再ステージングするため、Host RAM Cache 超過後は計算時間が増加します。
- **NTFS 初回 VDL ゼロ埋め**: Windows NTFS 上で新規作成した 8 GiB `.kv` ファイルへの初回書き込み時のみ VDL 初期化が発生します（2回目以降は NVMe 本来の速度で動作）。
- **1M の品質・プリフィル制約**: 約1MのMRCRは設定された採点基準で0/5。YaRN・モデル挙動・ページングの影響は独立に切り分けていません。cold prefillは約114分。1MでのRAM/SSD出力一致や4 GB GPUでの動作は未検証です。
- **さらなる高速化・最適化ポイント**: 1M プリフィル I/O 削減、FP16/BF16 化による VRAM +640 MiB 確保、GDN 層裏での非同期プリフェッチ、Linux `io_uring` 対応、および上流 Strata 由来のハードニング事項は [`docs/ONEMU_ARCHITECTURE.md`](docs/ONEMU_ARCHITECTURE.md#6-open-optimization--hardening-opportunities-for-forks--upstream) に整理しています。ご自由に引き継いで最適化してください！

---

## クレジット・ライセンス

- **[Strata](https://github.com/Niko1221/Strata)**（Niko1221 および Strata コントリビュータ、MIT License）をベースに構築しています。
- 3階層スーパーページ NVMe KV ページング設計は **MFlashKV** から着想を得ています。
- ライセンス: [MIT License](LICENSE)
