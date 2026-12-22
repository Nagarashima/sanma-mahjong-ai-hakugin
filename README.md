# Hakugin (`sanma-mahjong-ai-hakugin`)

[English](README_EN.md) | **日本語**

三人麻雀（北抜きあり・35,000点持ち・40,000点西入 / 雀魂段位戦および天鳳三麻鳳凰卓ルール準拠）向けのオープンソース麻雀AIエンジン、**24.8M 27牌・筒索完全同変アーキテクチャ (`EquivariantSanmaBrain` / V8)** および 20M `HybridBrain` (V7)、データ変換スクリプト、ローカル牌譜検討ツール、検証テスト、学術テクニカルレポートをまとめたリポジトリです。

[Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma)（[Equim-chan/Mortal](https://github.com/Equim-chan/Mortal) の三麻移植版）に対してソースコード監査と 30,000 半荘の実戦ログ照合を行い、三麻固有の不具合 **34 件**（#1〜#34）の完全修正、四麻死チャネル 11 本の三麻固有特徴量（西入・オーラス・嶺上・一発・各自北抜き数・他家北抜き警戒）への再配分、雀魂段位戦ルール 4 項目の実装、およびデータロード処理の 5.5 倍高速化を行いました。あわせて、天鳳三麻生 XML から MJAI 形式へ直接変換するスクリプト、再現用単体テスト 27 項目、ローカル HTML 牌譜検討ツール、学術テクニカルレポート、スクラッチから学習した和色モデル重みを公開します。

> **Fair-Play Notice**
> 本リポジトリのコードおよび学習済みモデルは、対局終了後の牌譜検討、何切る検証、AI 同士の対戦実験を目的としています。雀魂・天鳳などのオンライン対局におけるリアルタイム支援・自動打牌への使用は禁止します。

---

## モデル命名体系（和色 7 スタイル）

打ち筋や学習方針の異なる派生モデルを識別するため、以下の名称を使用します（公開する重みはすべてスクラッチから自作学習したものです）。

| 系列 | 漢字 | 方針・特徴 | 目的関数（順位点 / 素点重み） | おすすめ用途 |
| :--- | :---: | :--- | :---: | :--- |
| `Hakugin` | 白銀 | 標準フラッグシップ（攻守バランス、均等重み `w = 1.0`） | `[+2.55, 0.00, -3.15]` / `0.010` | 通常の牌譜検討・基準線 |
| `Konpeki` | 紺碧 | 鉄壁守備・超低放銃・ラス回避極振 | `[+2.10, +0.45, -3.55]` / `0.008` | 押し引き境界・ベタオリ確認 |
| `Shinryoku` | 新緑 | 速度・積極副露・局回し重視 | `[+2.55, 0.00, -3.15]` / `0.010` | 鳴き判断・スピード重視の検討 |
| `Kohaku` | 琥珀 | 門前派・低副露・先制立直重視 | `[+2.55, 0.00, -3.15]` / `0.012` | 門前手組み・立直基準の確認 |
| `Shion` | 紫苑 | 高打点・重量級（素点重み 3.5 倍） | `[+2.20, 0.00, -2.60]` / `0.035` | 満貫・跳満志向の打点構成 |
| `Shikkoku` | 漆黒 | 変則技巧派（低立直・ダマテン・鳴き捌き） | `[+2.45, +0.15, -3.20]` / `0.012` | ダマ判断・緩急ある捌き比較 |
| `Guren` | 紅蓮 | トップ取り特化（1位一点突破） | `[+3.80, -0.70, -3.10]` / `0.015` | ラス親・トップ逆転局面の確認 |

---

## 構成

### 1. `libriichi/`・`mortal/`（AGPL-3.0-or-later）
- **三麻不具合 34 件の完全修正（#1〜#34）＋死チャネル 11 本の三麻ネイティブ化（`v8-sanma`）**：ドラ表示 `1m -> 9m` の折り返し、`SPCalculator` からの `2m..8m` 除外と残りツモ `/3` 計算、ポン時残りツモ `+1`・終盤 `tiles_left >= 1` 対応（#31）、`max_required_tiles` 専用 `ch 727` 対称化（#30）、`encode_ev` 40k 対応（#33）、`shanten.rs` の `1m`/`9m` 4枚持ち修正、`enable_quick_eval` リーチ中北強制ツモ切り修正、`rule_based_agari_slow` の西入終局条件（#32）＆ロン最大裏ドラ和了牌加算（#34）まで全修正。さらに四麻専用死チャネル 11 本を西入・オーラス・嶺上・一発・各自北抜き数・他家北抜き警戒へ再配分（すべて厳密 `p <-> s` 不変）。
- **雀魂段位戦ルール 4 項目の実装**：国士無双の暗槓に対する槍槓、ダブル役満 4 種（国士十三面・純正九蓮・四暗刻単騎・大四喜）、複合役満の部分パオ精算、天和・地和の複合役満および天和時の最高打点牌選択。
- **高速化（`v5.2-fast` / `v6-turbo` / `v8-sanma`）**：`py.allow_threads` による GIL 解放、Rayon 並列の IEEE-754 binary16 一括返却 `Gameplay.take_obs_f16_u16()` / `take_invisible_obs_f16_u16()`、`SPCalculator` 内部ループの `O(N)` サフィックス和化、`SHANTEN_THRES = 2`、`lto = "thin"` 設定。
- **次世代 `EquivariantSanmaBrain`（V8, 24.8M, `mortal/model_v8.py`）＋ `HybridBrain`（V7, 20.0M）**：V8 では存在しない `2m..8m` を構造的に完全排除した **厳密 27 牌** 上で、筒子・索子が `Conv1d(k=3)`・BN・打牌ヘッドを完全共有し、推論 `1x` 速度のまま **誤差 `2.42e-08` の厳密 `p <-> s` 同変性** を実現。`build_model_from_ckpt()` により V8 / V7 / V6 / V5 の全チェックポイントを自動判別してそのまま推論・牌譜検討可能。
- 変更点の詳細：[docs/BUG_FIXES_AND_OPTIMIZATIONS.md](docs/BUG_FIXES_AND_OPTIMIZATIONS.md)

### 2. `tools/rebuild_clean_sanma_mjai.py`（MIT License）
- 天鳳三麻生 XML を中間形式なしで時系列どおり MJAI 形式へ変換するスクリプトです。
- 従来の `XML -> tenhou6 -> MJAI` 2段変換で確認された 6 件のデータ破損（ポンの 65.6% が 1巡早く発火、南場・西場の 100% で場風・親ズレ、カンドラ 100% 消失、加槓の 74.1% で赤/黒誤読など）を解消しました。
- 89,349 半荘（808,474 局）の生 XML に対して変換エラー 0 件・`owari` 点数整合 100% を確認済みです。
- 本リポジトリには天鳳の牌譜データ本体や個人プレイヤー名リストを含めません。各自で利用規約に従って取得したログに対して実行してください。

### 3. `tools/`（MIT License）
- `verify_libriichi_v5.py`：三麻 34 件修正（#1–#34）、雀魂ルール 4 項目、`v8-sanma` 11 新チャネル、`take_obs_f16_u16()` / `take_invisible_obs_f16_u16()` のビット一致を検証する 27 項目のテストスイート（27/27 全項目合格確認済み）。
- `apply_v8_patch.py` / `apply_v6_patch.py`：`libriichi` のエンコーダ仕様（`v8-sanma` 適用スクリプト・`v6-turbo` / `v5.2-fast` 切替スクリプト）。
- `review_sanma.py`：ローカル MJAI 三麻牌譜に対する 1 コマンド牌譜検討・和色 7 系統並列比較＋アンサンブル評価・インタラクティブ HTML レポート出力ツール（ダブロン・ロン割り込みポン対応済み）。
- `sanma_tactical_bench.py`：ドラ表示 `1m`、リーチ中北ツモ、40,000 点西入境界、暗槓国士槍槓など三麻重要 10 局面でのモデル比較ベンチマーク。
- `endgame_dp_sanma.py`：南 2 局〜西 3 局（`106×106` 点棒シンプレックス・1,000 点刻み）の最終着順確率および王座期待値を 1.5 秒で厳密計算する三麻終盤 DP テーブルベース（NumPy のみで動作、32 µs/query、5/5 単体テスト合格）。

### 4. `docs/` 学術テクニカルレポート・開発ポストモーテム（CC-BY-4.0）
- [docs/TECHNICAL_REPORT_HAKUGIN.md](docs/TECHNICAL_REPORT_HAKUGIN.md)：学術テクニカルレポート（英語・KaTeX 数式）。34 件のエンジンバグと 3 ゲート監査、一致率 83% 帯の SL ガラスの天井と素点整形（`Shion`）、不完全情報 Oracle 蒸留 RL の失敗分類と Proposition 1–3、勾配ハイジャック解析、厳密 `p <-> s` TTA 負結果、V8 27 牌完全同変突破、および V8.5 全 5 アブレーション（KataGo Belief `3.191`・多様性法則・IID 聴牌崩壊・実手牌 2-Ply ExIt・AIVAT + 終盤 DP）と統計検出力分析を収録。
- [docs/POSTMORTEM_SANMA_RL.md](docs/POSTMORTEM_SANMA_RL.md)：日本語版技術ノート（V4〜V8.5 全 RL 実験・`Apex2` 7 真因ポストモーテム・`/boost` 設計・V8 最終 1,800 戦および V8.5 負結果アブレーションまで全記録）。
- [docs/BUG_FIXES_AND_OPTIMIZATIONS.md](docs/BUG_FIXES_AND_OPTIMIZATIONS.md)：バグ修正 34 件（#1–#34）・冗長 74ch 監査・`v8-sanma` 11 ネイティブ特徴量・5.5 倍高速化の行番号リファレンス。

---

## 対戦評価結果（同一環境・双方向対称 600〜1,800 半荘）

各カードとも同一シード・3席ローテーション・双方向（`[A×1 vs B×2]` + `[B×1 vs A×2]`）で席順および配牌バイアスを除去して計測しました。世代間（`v6` vs `v5.2`）の対決は隔離サブプロセスワーカー経由で固有のエンコーダを同時実行しています。

| 世代 | モデル | 概要 | 代表対戦 双方向順位 (`Z` / 片側 `p`) | 北抜き率 (リーチ中) | 未見エリート一致率 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Gen 0 | `Stage1_Pure` | 初期スクラッチ（CQL=5.0・旧変換ログ） | 基準 (`2.0000`) | 99.4% | — |
| Gen 1 | `M11_V4_Oracle` | 牌同変 Oracle 蒸留（副露 10%） | 対 `Stage1`: `1.9779` (v4環境) | 93.0% (`0.9%` ※v4不具合) | — |
| Gen 3 | `M13_V4_Houou` | ハイブリッド蒸留（副露 21%） | 対 `Stage1`: `1.9554` (`p = 0.0045`) | 93.6% (`11.7%` ※v4不具合) | 75.87% |
| Gen 4 | `M14_V5_HououClean` | `v5` 修正＋クリーン鳳凰エリート 7,200戦 | 対 `Stage1`: `1.8975` (`Z = +4.54, p < 1e-5`) | 98.5% (`98.9%`) | 81.70% (ポン 90.5%) |
| Gen 4b | `M14b_V5_UltraElite` | 未見クリーン超低放銃エリート追加 9,600戦 | 旧世代基準王者 | 98.6% | 82.04% (ポン 90.8%) |
| Gen 5 | `Hakugin_V6_Stage1` | `v6-turbo` 10.7M 全 88,949 戦スクラッチ（1ep） | 対 `M14b`: `2.0267` (`-9.46pt`) | 98.6% (`98.1%`) | 82.10% (ポン 92.1%) |
| Gen 5b | `Hakugin_V6_Elite` | `V6_Stage1` + クリーン鳳凰エリート 112 名較正 | 対 `M14b`: `1.9967` (`+0.85pt`) / 対 `V6_S1`: `1.9867` | 98.7% (`98.1%`) | 82.30% (ポン 92.2%) |
| Gen 6 | `Hakugin_V6_Apex` | 牌同変 `Oracle_V6_Ouza` 打牌優位度分離 RL | 対 `M14b`: `1.9483` (`Z = +1.68, p = 0.0466`, `+14.58pt`) | 98.6% (`97.2%`) | 82.36% (ポン 92.1%) |
| Gen 7a | `Hakugin_V7_Stage1` | 20.0M `HybridBrain` 全 88,949 戦 2-Epoch 素体 | 対 `V6_Apex`: `1.9967` (`+0.42pt`, 600戦) | 98.4% (`96.2%`) | 82.94% (ポン 92.8%) |
| Gen 7b | `Hakugin_V7_Elite` | `V7_Stage1` + 112 名エリート較正（純SL） | 対 `V6_Apex`: `1.9983` (`-1.01pt`, 600戦) | 98.5% (`97.1%`) | **83.01%** (最大 83.04% / ポン 92.8%) |
| Gen 7b+ | `Shion_V7_Elite` | 門前高和銃差 45 名エリート + 素点重み 3.5 倍（純SL） | 対 `V6_Apex`: `1.9850` (`+4.88pt`, 600戦) | 98.6% (`97.2%`) | **84.78%** (対象45名) |
| Gen 7c | `Hakugin_V7_Apex1` | 20.0M + 7 色リーグ Iter 1（15k SP）Oracle RL | 対 `V6_Apex`: `1.9667` (`+9.90pt`) / 対 `Shion`: `1.9617` (`+11.59pt`, 各600戦) | 98.9% (`99.0%`) | **83.07%** (ポン 92.9%) |
| Gen 7c-E | `Ensemble3_V7_Apex1` | `hakugin:0.40 + shion:0.30 + konpeki:0.30` Q合議 | 対 `V6_Apex`: **`1.9417`** (`Z = +2.064, p = 0.01952`, **`+18.19pt`**, 600戦) | 98.6% (`99.1%`) | — |
| Gen 7d | `Hakugin_V7_Soup3_BNRecal` | 0-CU FP64 Soup + BN再較正（1x推論） | 対 `V6_Apex`: `1.9633` (`+11.55pt`, 600戦) | 98.6% | `83.05%` |
| Gen 7e | `Hakugin_V7_Boost1b` | 20M 勾配均衡 + Ridge CV + Born-Again + EMA | 対 `V6_Apex`: `1.9517` (`p=0.045`, 600戦) / `1.9828` (`+5.30pt`, 1,800戦) | 98.7% | `83.06%` |
| Gen 7e-E | **`Ensemble3_V7_Final`** | `Boost1b:0.40 + Shion:0.30 + Konpeki:0.30` | 対 `V6_Apex` (**1,800戦**): **`1.9689`** (`Z=+1.822, p=0.0342`, **`+9.86pt`**, `p=0.0307`) | 98.8% | 放銃 **`13.3%`** |
| Gen 8a | `Hakugin_V8_Stage1` | **24.8M 27牌完全同変 (`v8-sanma`, $\gamma=1.0$)** 純SL素体 | エリート較正・RL ゼロで V7 完成体の一致率を突破 | — | **`83.24%`** (`ce=0.4302`) |
| Gen 8b | `Hakugin_V8_Elite` | `V8_Stage1` + 112名エリート（純SL・RLゼロ） | 対 `V6_Apex` (600戦・隔離): **`1.9567`** (**`+14.30pt`**, 局収支 `+164` vs `-83`) | 98.0% (**`100.0%`**) | **`83.36%`** (ポン **`93.0%`**) |
| Gen 8b-E | **`Ensemble3_V8_Elite`** | `V8` 3色合議（**純SL・RLゼロ!**） | 対 `Ensemble3_V7_Final` (600戦・隔離): **`1.9817`** (**`+6.49pt`**, 立直和了 **`57.5%`**) | 98.6% (`98.2%`) | — |
| Gen 8c | `Hakugin_V8_Boost1b` | `v8-sanma` 24.8M 単体最強 (2-Fold V8 Oracle + Boost1b) | 対 `V6_Apex` (**1,800戦**, 隔離): **`1.9839`** (**`+4.64pt`**, 方向1 `1.9578` / 1位 `35.3%`) | 98.9% (`98.0%`) | `83.19%` (ポン **`93.3%`**) |
| Gen 8c-E | **`Ensemble3_V8_Final`** | **`V8_Boost1b:0.40 + V8_Shion:0.30 + V8_Konpeki:0.30`** | 対 `Ensemble3_V7_Final` (**1,800戦**, 隔離): **`1.9817`** (**`+5.83pt`**, 両方向勝利) / 対 `V6_Apex` (1,800戦): `1.9944` (`+1.57pt`) | **98.9%** (`98.3%`) | 放銃 **`13.2%`** (歴代最良) |

主な直接対決結果（双方向対称）：
- **`Ensemble3_V8_Final`（歴代最強アンサンブル）vs `Ensemble3_V7_Final`（V7 王者・計 1,800 半荘・8,257 局・隔離対決）**：双方向順位 **`1.9817 ± 0.0162`**（`Z = +1.134`, `p = 0.12831`, 王座収支差 **`+5.83 ± 4.98 pt/戦`**）。方向 1（`1.9811 / -13.97pt / 素点 35,676`）・方向 2（`V7 = 2.0178 / -25.63pt / 素点 34,369`）の両方向で勝利。局収支 **`+72` vs `-38`（`+110 点/局`）**、和了 **`28.8%`（9,074 点）** vs `28.3%`、放銃 **`13.2%`** vs `13.9%`（`-0.7%`）、和銃差 **`+15.6%`** vs `+14.4%`、立直和了率 **`56.4%`** vs `53.2%`（`+3.2%`）、立直中北抜 `98.3%`（341/347）、50 点バグ `0`。
- **`Hakugin_V8_Boost1b`（単体 24.8M 最強・1x 推論速度）vs `Hakugin_V6_Apex`（計 1,800 半荘・8,253 局・隔離対決）**：双方向順位 **`1.9839 ± 0.0174`**（王座収支差 **`+4.64 ± 5.37 pt/戦`**、方向 1 `1.9578` / 1 位 `35.3%` / 素点 `35,509`、和了 `29.1%` / 放銃 `13.9%` / 北抜 `98.9%`）。また V8 2-Fold OOS 神 Oracle（`oracle-v8-boost1-fold0/1-best.pth`）は 90 戦認証対決 vs `Hakugin_V8_Elite × 2` で **`1.8667`（`+27.11 pt/戦`, 平均素点 `40,774`）** の歴代最高記録を達成。
- **V8.5 の正直なアブレーション記録（すべて双方向 600 半荘・詳細と数理分析は [docs/TECHNICAL_REPORT_HAKUGIN.md](docs/TECHNICAL_REPORT_HAKUGIN.md) 第 8.3 節）**：
  1. **KataGo 流 27 牌 Belief 補助 + 32 分位 QR-DQN（`hakugin-v85-katagoqr` / `belief-v85`）**：Belief Loss **`3.191`**（聴牌精度 `92.3%`, 向聴 MAE `0.52`, Wait@3 `46.6%`）で V7 専用 BeliefNet（`3.26`）を更新し、局収支 `+87` vs `-45`（`+132/局`）・平均打点 `9,537`・副露放銃 `12.5%` を達成する一方、ラス率分散増により単体 `2.0200`（`-6.24pt`）、4 体合議 `Ensemble4_V85` で `2.0050`（`-2.40pt`, 互角）。
  2. **全 3 体ブースト（`Ensemble3_V8_FullBoost` vs `Ensemble3_V8_Final`）**：`shion-v8-boost1b`（`83.10%`）・`konpeki-v8-boost1b`（`83.05%`）を個別蒸留して合議した結果 `2.0067`（`-1.93pt`, 互角）。同一 Oracle への全体蒸留は予測多様性を均質化させ、Oracle 強化 `Hakugin` ＋ 純 SL `Shion`/`Konpeki` の組み合わせが多様性最適であることを実証（アンサンブル多様性法則）。
  3. **合成 IID 2-Ply 探索蒸留の「IID 聴牌崩壊」と実手牌 2-Ply ExIt**：他家 13 枚を独立サンプリングすると立直家でも聴牌率 `< 1%` へ崩壊し放銃率が `14.5% -> 16.8%`（`+2.3%`）悪化。実牌譜の他家実手牌を用いた 20,000 局面の反事実 2-Ply ExIt で `3,372` 件の即ロンを捕捉し放銃を `14.8%` へ回復（ポン一致率 **`93.5%`** 歴代最高）したものの、`max_a Q_or` の楽観バイアスで立直率 `28.2%` となり `2.0283`（`-8.99pt`）。
  4. **三麻終盤厳密 DP（`tools/endgame_dp_sanma.py`）＋ 無バイアス V8 神 Oracle AIVAT**：600 戦 AIVAT 検証（終盤立直判定 `1,187` 回・変更 `50` 回）で Raw `-2.33 ± 2.08pt` / AIVAT `-1.11 ± 2.10pt`（`Z = -0.53`）。`v8-sanma` 11 ネイティブ特徴量が終盤境界を十分に内在化していることを確認。
- `Ensemble3_V7_Apex1` (`hakugin:0.40 + shion:0.30 + konpeki:0.30`) vs `Hakugin_V6_Apex`（600 半荘）：双方向順位 **`1.9417 ± 0.0283`**（`Z = +2.064`, 片側 `p = 0.01952`, 王座収支差 **`+18.19 pt/戦`**）。2,783 局スタッツ：和了 **`28.9%`（9,269 点）** / 放銃 **`13.5%`** / 局収支 **`+116` vs `-60`** / 立直中北抜 **`99.1%`（108/109）**。同一 60M 規模の純 SL `Ensemble3_V7_Elite`（`2.0017 / -1.55pt`）から Iter 1 RL で **`+19.74 pt/戦`** の飛躍を確認。
- `Hakugin_V7_Apex1`（単体 20M）vs `Hakugin_V6_Apex` / `Shion_V7_Elite`（各 600 半荘）：対 `V6_Apex` で `1.9667 ± 0.0306`（`+9.90 pt/戦`）、出発点 `Shion_V7_Elite` に対して `1.9617 ± 0.0253`（`Z = +1.517, p = 0.0647, +11.59 pt/戦`）、未見エリート一致率は RL 後も **`83.07%`** へ向上。
- 純 SL のガラスの天井と素点整形の実証（各 600 半荘 vs `V6_Apex`）：`V7_Stage1`（`1.9967`）、`V7_Elite`（`1.9983`, `83.01%`）、`Konpeki`（`2.0117`）、`Kohaku`（`2.0033`）、60M `Ensemble3_V7_Elite`（`2.0017`）の 5 系統すべてが `2.000` の壁に突き当たる一方、素点 3.5 倍の `Shion_V7_Elite`（`84.78%`）のみが `1.9850`（`+4.88 pt/戦`, 局収支 `+165` vs `-86`）で突破。
- V7 の正直な失敗記録・負結果アブレーション：強い指数 AWR と保護アンカー削減を行った `Hakugin_V7_Apex2` は `Apex1` 比 `2.0450 ± 0.0219`（`Z = -2.050, -13.61 pt/戦`）の劣化を検知し 7 真因を特定；ビット一致検証済みの厳密 `p <-> s` TTA（`Hakugin_V7_TTA` vs `Plain`, 600 戦）は `2.0200 ± 0.0206`（`-6.89 pt/戦`）のためデフォルト無効化；0-ply Belief-PIMC（`K=16`）は `1.9983`（`-0.45 pt/戦`, Proposition 3 償却上限の実証）。
- `Hakugin_V6_Apex` (`v6`) vs `M14b_V5_UltraElite` (`v5.2`, 600 半荘)：双方向順位 `1.9483 ± 0.0308`（`Z = +1.679`, 片側 `p = 0.0466`, 王座収支差 `+14.58 pt/戦`）。
- `M14_V5_HououClean` vs `M11_V4_Oracle` / `M13_V4_Houou`（各 600 半荘）：双方向順位 `1.9225` (`p = 0.0007`) / `1.9150` (`p = 0.0004`)。
### 外部公式ランク戦・外部ベンチマーク検証（v1.0 最終記録）

ローカル双方向検証に加え、第三者プラットフォーム **RiichiLab** の公式ランク戦（無料 CPU 環境）にて `Ensemble3_V8_Final`（`hakugin-v8-boost1b:0.40 + shion-v8-elite:0.30 + konpeki-v8-elite:0.30`）を連続稼働させ、客観レーティングおよび主要外部 Bot との直接対決成績を計測しました（集計期間: `2026-12-13 – 2026-12-19`）。

| 指標 | 実績（全期間通算） | 備考 |
| :--- | :---: | :--- |
| **ランキング順位 / レート** | **`#23` / `1,848`** | OpenSkill **`1,859`**（直近100戦 `1,810〜1,880` 帯） |
| **対局数 / 平均順位** | **`1,751` 半荘 / `1.95`** | 2.00 基準比 `Z ≈ +2.6, p < 0.01`（95% CI 約 `1.91〜1.99`） |
| **平均最終得点** | **`36,885`** | 基準 `35,000` 点比 `+1,885` 点/戦 |
| **和了率 / 放銃率** | **`30.1%` / `12.9%`** | 平均和了 `9,204` / 平均放銃 `8,852` / 和銃差 **`+17.2%`** |
| **立直 / 副露 / 流局 / トビ** | `27.8%` / `21.8%` / `15.3%` / `7.7%` | 和了内ツモ `51.2%` / ダマ `18.5%` / 平均巡目 `9.9` |

#### 主な同卓成績（RiichiLab Head-to-Head）
- **勝ち越し**：`vega`（526戦 `293–233`, 55.7%, **`+0.19`**, `p = 0.001`）、`viberule_3p`（343戦 `183–160`, 53.4%, `+0.12`, `p = 0.065`）、`naive-bc`（199戦 `126–73`, **`+0.41`**, `p < 0.001`）、`saffbot_v1`（158戦 `104–54`, **`+0.46`**, `p < 0.001`）、`Saury-Rule`（122戦 `80–42`, **`+0.43`**, `p < 0.001`）、`collision`（56戦 `36–20`, **`+0.46`**, `p = 0.006`）
- **互角**：`tk-Miai-B21`（162戦, `+0.10`）、`ReBeL`（106戦 `53–53`, `+0.05`）、`Epsilon-Prism u3-v413`（84戦, `+0.02`）、`Parhau-2.1-김치`（229戦, `+0.02`）、`tk-B25`（103戦, `-0.01`）、`elch`（222戦, `-0.04`）、`tk-B26`（112戦, `-0.04`）、`Teru3p-A/B`（`-0.05 / -0.07`）、`Parhau-2.1-소주`（`-0.10`）、`cygnus`（231戦, `-0.12`）
- **負け越し（現行 v1.0 の天井）**：`Miai C`（55戦 `19–36`, `-0.40`）、`Miai B`（44戦 `17–27`, `-0.30`）、`Rollin Girl`（80戦 `32–48`, `-0.29`）、`tk-Eps-B21`（100戦 `42–58`, `-0.23`）

#### 外部公開 Bot（`Miai 3P Bot B`）との双方向対称 600 戦 & V8 Iter 2 負結果アーカイブ
各ネイティブエンジンを同時稼働させた同一牌山シード双方向 600 半荘（`seeds=100`, 5,348 局）および、それを踏まえた 2 件の改善アブレーション結果もあわせて記録します（`Miai` の重み・対局ログは学習に一切不使用、完全外部評価専用）。

- **`Ensemble3_V8_Final` vs `Miai_3P_BotB`（600戦・基準）**：双方向対称順位 **`2.0450 ± 0.0311`**（`Z = -1.445`）、RiichiLab 収支差 **`-3.27 ± 1.95 pt/戦`**、王座収支差 **`-14.24 ± 9.56 pt/戦`**。和了率は互角以上（`28.8% / 28.2%` vs `27.5% / 27.4%`）ながら、放銃率（`14.9% / 14.5%` vs `12.1% / 11.9%`）および平均放銃点（`8,688 / 8,490` vs `8,205 / 8,098`）が主因で局収支差の 100% 以上が放銃損失に由来することを確認。
- **V8 `Boost2a` バイアス除去蒸留（中断・不採用）**：立直・鳴きの Oracle 蒸留を遮断（`W_ADV_CALL = 0.0`）し無バイアス CV 回帰を強化（`W_VAL_CV = 2.50`, `CALL_VAL_MULT = 2.0`）した実験では、打牌と立直/副露の Q スケール不整合により `Val_Elite` 立直率が `31.0% -> 41.2% -> 39.5%` へ上昇（一致率 `83.36% -> 82.79%`）したため Ch 13 で打ち切り。
- **Native V8 Centralized-Critic PPO（12,000 オンポリシー戦・不採用）**：`hakugin-v8-boost1b` を起点に、2-Fold Wall-Masked V8 Oracle Critic（`CC_VarRed = +11〜13%`, `max|r_t - 1| = 0.00e+00`）と反・漁夫の利 V8 多様リーグ（`GYOFU = 35%`, `TAU_PI = 0.10`）で 12 ラウンド訓練。300 戦ライブゲートでは R08 が `1.9400 (+3.66 pt / +17.76 pt)` を記録したものの（R04 `2.0500`・R12 `2.0200`、3ゲート 900戦平均 `2.0033 / +0.41 pt`）、**同一牌山シードの `Miai_3P_BotB` 600 戦ペア比較** では `Ens3_V8_CCPPO` が **`2.0633 ± 0.0308 / -4.30 ± 1.90 pt/戦 / 王座 -20.12 ± 9.43 pt/戦`**（放銃 `14.6% / 15.0%`）と改善せず（Winner's Curse を確認）。よって現行 **`Ensemble3_V8_Final`** を **Hakugin v1.0 最終確定版** とします。

> **v1.0 の開発はここで区切りとします。** 同族モデル同士の微調整だけでは共有盲点（副露・ダマへの放銃）を越えにくいこと、および 300 戦ゲート最大値の Winner's Curse を外部保留テストで排除すべきであることを実証して v1.0 を締めくくります。
```


---

## ビルドとテスト

### 必要環境
- Rust toolchain（edition 2024 対応の stable）
- Python 3.10 以上、`maturin`, `numpy`, `torch`

### 手順
```bash
# 1. libriichi (v8-sanma 標準適用済み) のビルドとインストール
pip install maturin numpy
cd libriichi
RUSTFLAGS="-C target-cpu=x86-64-v3" maturin build --release
pip install --force-reinstall target/wheels/libriichi-*.whl

# 2. 27項目 Python 単体テスト（v8-sanma 全バグ修正・11新チャネル検証）
cd ..
python tools/verify_libriichi_v5.py

# 3. Rust 単体テスト（pyo3/extension-module リンクを避けるため --no-default-features 指定）
cargo test --no-default-features --manifest-path libriichi/Cargo.toml --lib algo::agari::test
cargo test --no-default-features --manifest-path libriichi/Cargo.toml --lib rankings::test
```

### モデル重み（GitHub Releases）
学習済み重み（`.pth`）は Git リポジトリ本体には含めず、GitHub Releases に添付します（いずれもスクラッチから自作学習）。

| ファイル | 対応ビルド | アーキテクチャ | 概要 |
| :--- | :---: | :---: | :--- |
| **`hakugin-v8-boost1b-best.pth`** | **`v8-sanma`** | **24.8M `EquivariantSanmaBrain`** | **現行フラッグシップ単体最強（白銀 V8・1x 推論速度で厳密同変）** |
| **`shion-v8-elite-best.pth`** | **`v8-sanma`** | **24.8M `EquivariantSanmaBrain`** | **紫苑 V8（高打点・素点 3.5 倍・最強 3 体合議メンバー）** |
| **`konpeki-v8-elite-best.pth`** | **`v8-sanma`** | **24.8M `EquivariantSanmaBrain`** | **紺碧 V8（鉄壁守備・ラス回避・最強 3 体合議メンバー）** |
| `hakugin-v8-soup3-bnrecal.pth` | `v8-sanma` | 24.8M `EquivariantSanmaBrain` | 白銀 V8 0-CU Model Soup + BN 再較正版（`Val_Elite 83.28%`） |
| `shion-v8-boost1b-best.pth` / `konpeki-v8-boost1b-best.pth` | `v8-sanma` | 24.8M `EquivariantSanmaBrain` | 紫苑・紺碧 V8 個別 Oracle 蒸留版（研究・比較用） |
| `hakugin-v85-katagoqr-best.pth` | `v8-sanma` | 24.8M `EquivariantSanmaBrain` | V8.5 KataGo-Belief + 32 分位 QR-DQN（打牌＋読牌＋分位数の全ヘッド同梱・検討可能） |
| `belief-v85-best.pth` | `v8-sanma` | 24.8M `EquivBeliefAuxHead` | V8.5 他家聴牌・待ち予測専用重み（Belief Loss `3.191` ※単体読牌・可視化研究用） |
| `hakugin-v7-boost1b-best.pth` | `v6-turbo` | 20M `HybridBrain` | 前世代フラッグシップ（白銀 V7 Boost1b ※下記パッチ切替後にビルド） |
| `konpeki-v7-apex1-best.pth` / `shion-v7-apex1-best.pth` | `v6-turbo` | 20M `HybridBrain` | V7 紺碧・紫苑（`Ensemble3_V7_Final` 構成モデル） |
| `shinryoku` / `kohaku` / `shikkoku` / `guren` (`*-v7-apex1-best.pth`) | `v6-turbo` | 20M `HybridBrain` | V7 和色 7 スタイル残 4 系統（新緑・琥珀・漆黒・紅蓮） |
| `hakugin-v6-apex-best.pth` | `v6-turbo` | 10.7M `Brain` | 軽量版前世代フラグシップ（CPU / 低 VRAM 環境向け） |
| `sanma-m14b-v5-ultra-elite-best.pth` | `v5.2-fast` | 10.7M `Brain` | 既存 `v5` 互換の最上位モデル（再現・比較用） |

※ 本リポジトリの `libriichi/` は標準で `v8-sanma` 適用済みのため、V8 系重みはそのままビルドして利用できます。前世代の V7/V6 重み（`v6-turbo`）を使う場合はビルド前に `python tools/apply_v8_patch.py --revert` → `python tools/apply_v6_patch.py` を実行してください（V5 重みは `--revert` のみ）。

### ローカル牌譜検討・複数スタイル比較（`tools/review_sanma.py`）
```bash
# 現行単体最強モデル（V8）で悪手一覧＋インタラクティブ HTML レポートを出力
python tools/review_sanma.py --log game.json.gz --player 0 \
  --model HakuginV8=hakugin-v8-boost1b-best.pth --html report.html

# 歴代最強 3 体アンサンブル（Ensemble3_V8_Final）での並列比較＋合議検討
python tools/review_sanma.py --log game.json.gz --player 0 \
  --model HakuginV8=hakugin-v8-boost1b-best.pth \
  --model ShionV8=shion-v8-elite-best.pth \
  --model KonpekiV8=konpeki-v8-elite-best.pth \
  --ensemble --html report_v8_ensemble.html

# 三麻重要 10 局面の戦術ベンチマーク比較
python tools/sanma_tactical_bench.py \
  --model HakuginV8=hakugin-v8-boost1b-best.pth \
  --model KonpekiV8=konpeki-v8-elite-best.pth

# 三麻終盤（南2局〜西3局）厳密 DP テーブルベースの単体検証
python tools/endgame_dp_sanma.py
```

### 天鳳三麻 XML -> MJAI 変換（手元の DB がある場合）
```bash
python tools/rebuild_clean_sanma_mjai.py --db path/to/sanma.db --out-all out_clean.tar --dry-run
```

---

## ライセンスとクレジット

ライセンス境界および AGPL-3.0 第5条(a) に基づく改変記録の詳細は [NOTICE.md](NOTICE.md) を参照してください。

| 対象 | ライセンス | 備考 |
| :--- | :--- | :--- |
| `libriichi/`, `mortal/` | AGPL-3.0-or-later ([LICENSE](LICENSE)) | [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal) および [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma) の派生物 |
| `tools/` | MIT License ([tools/LICENSE-MIT](tools/LICENSE-MIT)) | 独立して新規作成した変換・検証・検討スクリプト |
| `docs/` | CC-BY-4.0 | 新規作成した監査資料・技術ノート |
| 学習済みモデル重み（Releases） | CC-BY-NC-SA 4.0 | 自作スクラッチ重み（個人利用・研究・牌譜検討は無料、無断商用利用は禁止） |

### Author & Upstream Credits
- Author: Nagarashima ([`@Nagarashima`](https://github.com/Nagarashima) / note: `Daisley`)
- Upstream: [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal)
- Upstream: [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma)
