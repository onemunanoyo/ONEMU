# ONEMU — On-demand NVMe-enabled Memory Unification

[English (README.md)](README.md) | **日本語**

**[Strata](https://github.com/Niko1221/Strata) 上に構築した実験的な3階層 NVMe KV キャッシュ（`VRAM (Tier 1) -> Host RAM Cache (Tier 2) -> NVMe (Tier 3)`）。8 GB VRAM GPU ＋ 32 GB RAM 環境で35B MoE（`Qwen4-35B-A3B`）を K8V4 ＋ MTP で最大1Mのコンテキスト設定（`ctx=1,048,576`）まで動作させた実装です。** *(旧称 `Jimoto-no-MFlashKV`)*

[アーキテクチャ](docs/ONEMU_ARCHITECTURE.md) · [詳細ベンチマーク](docs/BENCHMARKS.md) · [外部監査レポート](bench/mflashkv_audit/AUDIT_REPORT.md) · [クイックスタート](#クイックスタートwindows--cuda) · [コントリビュート方針](.github/CONTRIBUTING.md)

> [!NOTE]
> **リファレンス実装・保守保証なし:** 本リポジトリは個人の実験・リファレンス実装として MIT ライセンスのもと **現状有姿（as-is）** で公開しています。GitHub Issues は意図的に無効化しており、継続的なメンテナンスやサポートは保証しません。**フォーク、独自改良、上流 Strata や他エンジンへの自由な取り込みは大歓迎です！** すでに判明している高速化・改善ポイントは **[今後の最適化・改善課題一覧（英語）](docs/ONEMU_ARCHITECTURE.md#6-open-optimization--hardening-opportunities-for-forks--upstream)** にまとめてあります。

---

## ONEMU が解決する課題

記録した32 GB RAM環境では、RAM版のコンテキスト設定を262Kから1Mに増やすと、19.92 GiBのMoEエキスパート領域を収めるRAMが不足しました。詳細はベンチマークを参照してください。これは同一1M条件での速度比較ではありません。

**ONEMU** は、**VRAM (Tier 1)**・容量制限付き **Host RAM Cache (Tier 2, Exact-LRU)**・**非バッファ DirectFile NVMe (Tier 3)** を、ページング層での追加KV量子化なしに Block-Major（AoS）スーパーページで管理します。MoE用RAMの確保を目的とし、2件のgreedy A/B試験で生成トークンID列の一致を観測しました。

### 主な実測ハイライト

> **検証構成:** RTX 5060 (8 GB VRAM) / 32 GB RAM / Gen4 NVMe · **[`onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF)（`UD-Q4_K_XL`, GGUF 合計 `33.75 GiB`：`23.02 GiB` 本体 + `10.73 GiB` PLE / MoE アリーナ `19.92 GiB`）** の MTP を最新（Dec 7 更新版 Unsloth `Q8_0` `1.87 GiB` → Strata `IQ4_NL` 化 `542 MiB` VRAM）へ差し替えた構成 · `--kv k8v4`（1M 時 `8.12 GiB`）。

| ベンチマーク | 結果 | 補足 |
|---|---|---|
| **約256K 生成トークン A/B**（MRCR 242K・BABILong 255K、4倍強制NVMe溢れ） | 生成トークンID列一致（341/341・14/14）、報告されたチェックサムエラー0件 | RAM/SSD Decodeはそれぞれ14.91/18.09・13.83/9.04 tok/s。総処理時間の高速化を示すものではありません |
| **242K 単一サンプル評価**（MRCR、MTP ON） | ローカル採点基準を5/5シードで達成、Decode中央値54.56 tok/s | 再開TTFT約1.5秒、追加ターンの採点は簡易基準 |
| **1M 合成スケーリング**（`--kv-cache-mb auto`、1,048,000 tok / 8.12 GiB KV） | Decode 19.82 tok/s | 単一の連続実験で1,048,128 tokまで報告上エラー・OOMなし |
| **約1M 公開サンプル容量試験**（MRCR #108、994,974 tok） | Decode中央値12.13 tok/s、採点基準達成0/5件 | コールドPrefill 1回・キャッシュ再開4回、報告上OOM・クラッシュなし |

> **1M は容量の実証であり、品質やレイテンシの実証ではありません。** MRCR 約1Mの単一サンプルでは、コールド Prefill 1回に約114分、論理NVMe読み込み約8.03 TBを要し、残り4シードはプロンプトキャッシュを再利用しました。記録上のスコア基準0.85を満たしたのは0/5件（中央値0.0798）です。同条件のRAM版約1Mの品質対照はなく、精度低下の原因は未分離です。Linux GPU実機・4 GB VRAM動作は未検証です。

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

- **近似ゼロの完全一致ページング**: Partial-Superpage Read-Modify-Write（`layer_gen`）、障害安全完了・Short-I/O 拒否、Transactional Prefetch、および任意有効化できる 64-bit FNV-1a checksum 検証（`STRATA_KV_SSD_VERIFY=1`）。
- **自動 RAM 予算計算**: `--kv-cache-mb auto` はMoE用RAM余裕の確保を試みます。常駐を保証するものではありません。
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
- **品質上の制約**: 生成トークン列一致は約256Kのgreedy A/B 2件で観測された結果です。約1Mの品質は未確立です。
- **さらなる高速化・最適化ポイント**: 1M プリフィル I/O 削減、FP16/BF16 化による VRAM +640 MiB 確保、GDN 層裏での非同期プリフェッチ、Linux `io_uring` 対応、および上流 Strata 由来のハードニング事項は [`docs/ONEMU_ARCHITECTURE.md`](docs/ONEMU_ARCHITECTURE.md#6-open-optimization--hardening-opportunities-for-forks--upstream) に整理しています。ご自由に引き継いで最適化してください！

---

## クレジット・ライセンス

- **[Strata](https://github.com/Niko1221/Strata)**（Niko1221 および Strata コントリビュータ、MIT License）をベースに構築しています。
- 3階層スーパーページ NVMe KV ページング設計は **MFlashKV** から着想を得ています。
- ライセンス: [MIT License](LICENSE)
