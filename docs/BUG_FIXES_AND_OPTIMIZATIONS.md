# Hakugin `libriichi` Sanma `v5.2-fast` / `v6-turbo` / `v8-sanma` 修正・高速化リファレンス

`mortal-sanma`（`libriichi` + `mortal`）および従来の天鳳三麻変換パイプラインに対して、全ソース監査・雀魂公式ルール照合・天鳳三麻鳳凰卓実測ログ照合（25,000〜30,000半荘）・CPUプロファイリングにより特定・修正した全 34 件の不具合および `v8-sanma` 11 ネイティブ特徴量の一覧です。

---

## 1. `libriichi` / `mortal` 全世代共通 31 バグ修正一覧（#1〜#29, #32, #34）

（※ エンコーダ出力を変更する残り 3 件 #30, #31, #33 は第 6〜7 節に記載の通り、本リポジトリ標準の `v8-sanma` で完全修正済み＝計 **34 件全修正**。）

### Phase 1: 基本三麻ルール・Oracle 基盤（#1〜#9）

| # | 重要度 | ファイル | 問題内容 | 修正内容 |
| :---: | :---: | :--- | :--- | :--- |
| **1** | Critical | `libriichi/src/tile.rs` | `Tile::next()` / `prev()` が四麻仕様のまま。ドラ表示牌 `1m` のドラが `9m` ではなく存在しない `2m` になり、`9m` のドラが全特徴量と点数計算から欠落していた。 | `1m -> 9m`、`9m -> 1m` の三麻折り返しを追加。 |
| **2** | Critical | `libriichi/src/algo/sp/state.rs` | `SPCalculator` の山残枚数初期化で、三麻に存在しない `2m..8m`（28枚）および赤 `5m`（1枚）が山に残っている扱いになっており、EV・有効牌・和了確率が歪んでいた。 | `tiles_in_wall[1..=7] = 0`、`akas_in_wall[0] = false` を明示設定。 |
| **3** | Critical | `libriichi/src/state/agent_helper.rs` | `single_player_tables` の残りツモ回数計算が四麻の `tiles_left / 4` および `4 - target` のままだった。 | `(tiles_left / 3).min(17)`、`3 - target`、`is_multiple_of(3)` へ修正。 |
| **4** | High | `libriichi/src/state/obs_repr.rs` | 未見ドラ枚数 `doras_unseen` の赤ドラ上限が四麻の `+3`（赤 `5m` 込み）のままだった。 | `+2`（赤 `5p`・赤 `5s`）および `saturating_sub` へ修正。 |
| **5** | High | `libriichi/src/arena/game.rs` | 終局・西入・親アガリ止め判定が四麻の `30,000` 点のままだった。 | 三麻の `40,000` 点基準へ修正。 |
| **6** | High | `libriichi/src/dataset/invisible.rs` | シード復元時の局通し番号が `4 * (bakaze - E)` になっており、南場・西場の山復元がズレていた。 | `3 * (bakaze - E) + kyoku - 1` へ修正。 |
| **7** | High | `libriichi/src/dataset/invisible.rs`, `gameplay.rs` | `Event::Nukidora` を嶺上ツモとして追跡しておらず、北抜き時に `yama size overflow` でパニックしていた。 | `Event::Nukidora` で `from_rinshan = true` を設定。 |
| **8** | High | `libriichi/src/arena/board.rs` | `encode_oracle_obs` が他家 `.take(3)`・山残枚数 `69 - tiles_left` のままだった（三麻は他家2人・54枚）。 | `.take(2)`・`54 - tiles_left` へ修正。 |
| **9** | High | `mortal/engine.py` | `version=5` の推論呼び出しで `self.brain(obs)` となっており `invisible_obs` が渡されず Oracle 推論が失敗していた。 | `self.brain(obs, invisible_obs)` へ修正。 |

### Phase 2: 北抜き仕様・本場・流局・オーラス判定（#10〜#22）

| # | 重要度 | ファイル | 問題内容 | 修正内容 |
| :---: | :---: | :--- | :--- | :--- |
| **10** | Critical | `libriichi/src/agent/mortal.rs` | `enable_quick_eval` の単一打牌ショートカット条件に `!cans.can_nukidora` が欠落しており、リーチ中の北ツモ時に NN を呼ばず 100% 強制北切りしていた。 | `&& !cans.can_nukidora` を追加。 |
| **11** | Critical | `libriichi/src/state/update.rs`, `player_state.rs` | 他家 `Nukidora` で `doras_owned[actor_rel]` に抜きドラ分 `+1` が加算されず、他家の抜きドラ枚数が特徴量に反映されていなかった。 | `nukidoras_owned: [u8; 3]` を追加し、他家北抜き時に `doras_owned[actor_rel] += 1`。 |
| **12** | High | `libriichi/src/state/agent_helper.rs` | 門前かつ暗槓なしのとき `num_doras_in_fuuro = 0` 固定になっており、門前の自分の北抜きドラが `SPCalculator` の EV 計算から除外されていた。 | 分岐を削除し常に `doras_owned[0].saturating_sub(num_doras_in_tehai + num_akas)` を算出。 |
| **13** | High | `libriichi/src/arena/board.rs` | 四麻の四家立直の移植残りで、三麻に存在しない三家立直流局（`accepted_riichis == 3`）が発動していた。 | `accepted_riichis == 3` の流局分岐を削除。 |
| **14** | High | `libriichi/src/dataset/grp.rs` | 終局時の未収供託回収チェックが四麻の `100_000` のままだった（三麻は `35,000 * 3 = 105,000`）。 | `100_000 -> 105_000` へ修正。 |
| **15** | Medium | `libriichi/src/state/update.rs`, `agent_helper.rs` | 抜いた北は `tehai[N]` から消えるため、後から表ドラ・裏ドラ表示牌に `W`（西）がめくれても抜き済みの北へ加算されなかった。 | `nukidoras_owned` を参照して表ドラ・裏ドラ `W` 時に加算。 |
| **16** | Medium | `libriichi/src/state/update.rs` | 自分・他家の北抜き時に `at_ippatsu` が消えない、およびリーチ可能条件が `tiles_left >= 4` のままだった（三麻は `>= 3`）。 | `nukidora()` の一発消去および `can_riichi` の `tiles_left >= 3` を修正。 |
| **17** | High | `libriichi/src/state/update.rs` | リーチ後の `can_nukidora` が `tehai[N] > 0` 判定になっており、北の雀頭・暗刻を抱えたリーチ後に他牌ツモで手牌の北を抜けてしまっていた。 | リーチ後は `pai.as_u8() == tu8!(N) && self.tiles_left > 0` に限定。 |
| **18** | Medium | `libriichi/src/arena/board.rs`, `agent_helper.rs` | 本場計算が四麻 300 点を 2 割りした `honba * 150`（架空の 50 点単位）になっていた。子跳満ツモも 12,000 のままだった。 | ロン `+200`・ツモ各 `+100`（計 200 点）、子跳満ツモ `9,000` に統一。 |
| **19** | High | `state/update.rs`, `arena/board.rs`, `dataset/invisible.rs`, `gameplay.rs` | `nukidora()` が `kans_on_board += 1` していたため、実戦の約 3.0%（30,000戦中 8,114局）で起きる「北抜き＋槓 合計 5 回以上」が禁止・ログ読込時パニックになっていた。 | `kans_on_board += 1` を北抜きから除去。5 回目以降の嶺上ツモは安全に山側へフォールバックし `170ch` 互換を維持。 |
| **20** | High | `libriichi/src/state/update.rs`, `player_state.rs` | 他家の北抜きに対するロン（立直・七対子・国士・役牌等）で `last_kawa_tile` 設定および `can_ron_agari` 判定が欠落していた。 | 他家 `nukidora()` でロン判定および `nuki_ron_chance`（槍槓 1 飜なし・一発有効）を実装。 |
| **21** | Medium | `libriichi/src/state/agent_helper.rs` | `rule_based_agari` / `rule_based_ryukyoku` が四麻の `rank < 3`・`kyoku < 3`・`30000` のままだった。 | `rank < 2`・`kyoku < 2`・`40000` へ修正。 |
| **22** | Medium | `libriichi/src/dataset/invisible.rs` | 外部ログで嶺上ツモが 4 回を超えた際に `assert_eq!(idx, 170)` でパニックする問題への保護を追加。 | `cur.rinshan.len() < 4` ガードを追加。 |

### Phase 3: 公式ルール全文照合・実測 DB 機械照合による追加修正（#23〜#29）

| # | 重要度 | ファイル | 問題内容 | 修正内容 |
| :---: | :---: | :--- | :--- | :--- |
| **23** | High | `libriichi/src/arena/board.rs` | 包（パオ）ツモ時に包対象から `-point.ron`（`-32,000` / `-48,000`）を引く一方、和了者へはツモ損合計 `point.tsumo_total`（`24,000` / `32,000`）しか渡さず、8,000〜16,000 点が消失していた。 | `deltas[pao_target] = -tsumo_tot - honba_left * 200` に修正し厳密ゼロサムを保証。 |
| **24** | Medium | `libriichi/src/stat.rs` | 統計集計 `Stat::from_game` に四麻定数が 3 箇所残存（供託回収 `100_000`、収支基準 `25,000`、流し満貫判定 `>= 8000`）。 | `105_000`・`35,000`・`>= 6000`（三麻子流し満貫）へ修正。 |
| **25** | Medium | `libriichi/src/state/action.rs` | `validate_reaction` の `Event::Nukidora` が `pai == N` を検証していなかった。 | `ensure!(pai.as_usize() == tuz!(N), ...)` を追加。 |
| **26** | Critical | `libriichi/src/state/update.rs` | `daiminkan()`（および `pon()`）で `self.can_w_riichi = false;` が `if actor_rel != 0` の内側にしかなく、1 巡目の自分の大明槓直後の嶺上ツモで地和や九種九牌が誤発動していた。 | `pon()`・`daiminkan()` の先頭で無条件に `self.can_w_riichi = false;` を設定。 |
| **27** | High | `arena/board.rs`, `state/agent_helper.rs`, `state/update.rs` | 手持ち 4 枚の純カラテン単騎待ちを `shanten() == 0` のみで判定していたため、形式聴牌・親連荘・リーチ可能と誤判定されていた。 | `is_formal_tenpai()` / `has_valid_wait_3n1()` を実装し、手持ち 4 枚純カラテンを除外（場に見えている 4 枚切れは形式聴牌を維持）。 |
| **28** | Medium | `libriichi/src/algo/shanten.rs` | `calc_normal` が萬子（`0..9`）に四麻テーブル `SUHAI_TABLE` を使用していたため、`1m == 4` または `9m == 4` の全 9 パターンで存在しない `2m3m` / `7m8m` 順子を仮定し向聴数を 1 小さく返していた（例：`1111m EEEE 123p 77s` を 2 向聴ではなく 1 向聴と誤判定）。 | 三麻手牌（`tiles[1..=7] == [0; 7]`）では孤立字牌と同型な `JIHAI_TABLE` を直接参照するよう修正。 |
| **29** | Medium | `libriichi/src/arena/board.rs` | 実戦ログ 25,000 半荘の照合で、`明槓/加槓 -> 嶺上ツモ -> 即北抜き` 395 件中 394 件が「北抜き成立直後・次の嶺上ツモ直前」にカンドラをめくっていたのに対し、`board.rs` の `Event::Nukidora` が `need_new_dora_at_discard` を移し替えておらず打牌後まで遅延していた。 | `Event::Nukidora` で `need_new_dora_at_discard` を `need_new_dora_at_tsumo` へ移し替え（抜き北ロン時は新ドラ不適用、スルー時は次の嶺上ツモ直前に公開）。 |

### Phase 4: `/boost` 深層監査による追加修正（推論ガード限定・特徴量互換 100% 維持：#32, #34）

| # | 重要度 | ファイル | 問題内容 | 修正内容 |
| :---: | :---: | :--- | :--- | :--- |
| **32** | High | `libriichi/src/state/agent_helper.rs` | `arena/game.rs:69` では `W3` 終了後（`kyoku >= length + 3`）に全員 40,000 点未満でも無条件終局するにもかかわらず、`rule_based_agari_slow` が ① `W1/W2` で親以外の他家が既に `>= 40,000` 点（連荘経由）でも無条件 `true` を返していた、② `W3` でも L390 の `exp_scores.iter().all(|&s| s < 40000)` で `true` を返し、ラス確定アガリを誤許可していた。 | `is_west_final`（`bakaze == W && kyoku >= 2` 以上）を導入し、`!is_west_final` のときのみ 40,000 点未満続行ショートカットを許可（`test_24`, `test_25` 追加）。 |
| **34** | Medium | `libriichi/src/state/agent_helper.rs` | `rule_based_agari_slow`（L326–339）の立直時最大裏ドラ試算で、ロン和了時に和了牌 `self.last_kawa_tile` を `tehai_full` へ加算し忘れており、13 枚手牌にない待ち牌（または和了牌で枚数が最大になる牌）の裏ドラ候補を見落としてラス回避ロンを誤拒否する場合があった。 | `if is_ron { if let Some(wt) = self.last_kawa_tile { tehai_full[wt.deaka().as_usize()] += 1; } }` を追加（`test_26` 追加）。 |

※ `libriichi/src/agent/mortal.rs:328` の `q_values[41] = f32::MIN` は `rule_based_agari` 拒否時に和了以外を強制選択する意図的な安全ガードであるため変更していません。また Python 側でも `mortal/engine.py` の `DQN` 推論を `torch.autocast(..., enabled=False)` + `phi.float()` で FP32 化し、`mortal/mortal.py` の 3 人席検証 (`range(3)`) および `build_brain_from_ckpt` 対応、`tools/review_sanma.py` のダブロン／ロン割り込みポン修正、`tools/sanma_tactical_bench.py` のシナリオ牌枚数・聴牌整合修正を適用済みです。

---

## 2. 雀魂段位戦（王座の間）公式ルール実装（R1〜R4・v5.2）

| ID | ファイル | 実装内容 |
| :---: | :--- | :--- |
| **R1** | `state/update.rs`, `arena/board.rs` | **国士無双の暗槓に対する槍槓**：他家 `Ankan` で国士無双聴牌かつ非フリテン時に `can_ron_agari = true` を設定。`board.rs` 側も槍槓ウィンドウがある場合のみ新ドラ公開を嶺上ツモ直前へ遅延。 |
| **R2** | `algo/agari.rs` | **ダブル役満 4 種**：国士無双十三面待ち（`tehai[winning_tile] == 2`）・純正九蓮宝燈（和了牌除去後 `[3,1,1,1,1,1,1,1,3]`）・四暗刻単騎（`pair_tile == winning_tile`）・大四喜を `Yakuman(2)` として算出。 |
| **R3** | `arena/board.rs` | **複合役満の部分パオ精算**：`paos` が `(target, pao_units)`（大三元 `1`・大四喜 `2`）を保持し、複合役満時はパオ対象の役満分のみ責任払い（＋本場）、残余役満は通常精算（ロン・ツモ損ともゼロサム）。 |
| **R4** | `state/agent_helper.rs` | **天和・地和の複合役満と天和時の最高打点牌選択**：天和時は手牌内の全牌種を和了牌候補として評価し最高役満数を採用、地和も複合役満を加算。 |

---

## 3. 旧 XML -> tenhou6 -> MJAI 変換パイプラインの 6 バグ（`tools/rebuild_clean_sanma_mjai.py` で解消）

3,000 半荘の比較検証で特定し、生 XML からの直接変換器を新規作成して 89,349 半荘（808,474 局）をエラー 0 件・`owari` 点数整合 100% で変換可能にした項目です。

| ID | 重要度 | 旧パイプラインの問題内容 |
| :---: | :---: | :--- |
| **D1** | Critical | `naki_caller` の照合不備により、ポンの 65.6%（15,630 / 23,840 回）が 1 巡早く無関係な打牌に対して発火していた。 |
| **D2** | Critical | 天鳳三麻 XML の `seed[0]` は 4 人通し番号（東 0–2, 南 4–6, 西 8–10）なのに `// 3, % 3` で割っていたため、南場・西場の 100%（全局の 45.5%）で場風・局数・親・自風がズレていた。 |
| **D3** | High | `idx_p == 2` の対象席計算ミスにより、上家からの鳴きが下家対象になっていた。 |
| **D4** | High | カンドラ `<DORA>` イベントが 100% 消失していた（3,039 件 -> 0 件）。 |
| **D5** | High | 加槓追加牌のビット解読が `t5 % 3`（正：`(m >> 5) & 3`）のため、74.1% で赤 5 / 黒 5 を誤読していた。 |
| **D6** | High | リーチ宣言牌に対するポン・大明槓で手番同期が崩れていた。 |

---

## 4. データロード・推論パイプラインの高速化（`v5.2-fast` / `v6-turbo` / `v8-sanma`）

### 4.1 `v5.2-fast`（ベース高速化層・既存 `v5` 重み互換：`python tools/apply_v8_patch.py --revert` で切替可能）
特徴量出力値を変更せずに以下を適用しています（標準の `v8-sanma` および `v6-turbo` にもすべて内包）。
1. **GIL 解放（`gameplay.rs`, `grp.rs`）**：`GameplayLoader::load_gz_log_files` / `load_log`、`Grp::load_gz_log_files` に `py.allow_threads(...)` を追加。非同期 CPU 先読み時の GPU 学習遅延（T4 で `54.4s -> 109.6s`）を解消。
2. **Rust 並列 IEEE-754 FP16 一括返却（`gameplay.rs`）**：`Gameplay::take_obs_f16_u16()` および Oracle 用の `Gameplay::take_invisible_obs_f16_u16()` を追加。Rayon 並列で binary16 ビット列 `(N, C, 34)` を返し、Python 側で `.view(np.float16)` によりゼロコピー参照（150 戦の FP16 化が `5.84s -> 0.92s`、`test_22` で NumPy `float16` との全ビット一致を検証）。
3. **`SPCalculator` 内ループの `O(N)` 化（`algo/sp/calc.rs`）**：`draw_without_tegawari_slow` の `ScoresOrValues::Values` 分岐を逆順累積和へ置換。
4. **リリース設定（`Cargo.toml`）**：`lto = "thin"`, `codegen-units = 1` を追加（`arena/three_way.rs` の非推奨 API 警告も解消）。

### 4.2 `v6-turbo`（前世代 `Hakugin_V7_*` / `V6_*` 系モデル向け：`apply_v8_patch.py --revert` 後に `apply_v6_patch.py`）
前世代 `Hakugin_V7_*` および `Hakugin_V6_*` では、既存 `v5` 重みとの互換性を切ったうえで以下 3 点を追加適用しています（標準の `v8-sanma` にも内包）。V7/V6 重みを動かす際は `python tools/apply_v8_patch.py --revert && python tools/apply_v6_patch.py` を実行してから `libriichi` をビルドしてください。
1. **`state/obs_repr.rs` (L159)**：高解像度スコア正規化上限を `30,000 -> 40,000`（三麻西入ライン）へ変更。
2. **`state/obs_repr.rs` (L201)**：局進行度スカラーを `/ 7 -> (bakaze - E).min(2) * 3 + kyoku` の `/ 8` へ変更。
3. **`algo/sp/calc.rs` (L13)**：`SHANTEN_THRES` を `3 -> 2` へ変更。
   - 30 半荘・9,953 局面のプロファイルで、実効 3 向聴の DP 探索だけで全 CPU 時間の 84.8% を占めていることを確認。`SHANTEN_THRES = 2` により 0/1/2 向聴の完全 DP と 3 向聴の受入枚数・有効牌種類（`required_tiles`）を保持したまま、8 vCPU 上での 150 戦ロードが `36.87s -> 6.67s`（5.5 倍高速化・8,147 pos/s）、NVIDIA L4（12 vCPU）で 500 戦あたり CPU 27.9s 対 GPU 28.0s（6,520 pos/s）まで短縮した。

---

## 5. V7 / V8 モデルアーキテクチャ拡張（`mortal/model.py`, `mortal/model_v8.py`）
- **V8 `EquivariantSanmaBrain` + `EquivariantDQN`（`mortal/model_v8.py`、総パラメータ `24.80M`）**：存在しない `2m..8m` を構造的に排除した実在 27 牌上で、筒子・索子が `Conv1d(k=3)`・BN・打牌ヘッドを完全共有し、推論 `1x` 速度で `max|Q(swap) - swap(Q)| = 2.42e-08`（FP32）の厳密 `p <-> s` 同変性を実現。V8.5 用の `EquivBeliefAuxHead` / `EquivQuantileHead` も収録。
- **V7 `HybridBrain`（`mortal/model.py`、`256ch x 36 ResBlock + 6 x 8-head Pre-LN SDPA + LayerScale=0.1`、総パラメータ `20.00M`）**：`2m..8m`（牌インデックス `1..7`）にキーマスク `-1e4` を常時適用。
- `build_model_from_ckpt()` により V8 `EquivariantSanmaBrain`（24.8M）・V7 `HybridBrain`（20.0M）・V6/V5 `Brain`（10.7M）の全チェックポイントを自動判別してロード可能。

---

## 6. V6/V7 特徴量互換維持のため V8 へ持ち越した検証済み不具合・所見（#30, #31, #33, #35）と冗長 74ch 監査

以下の 4 項目は `obs` 特徴量分布を変更するため、学習済み V6/V7 重みとの 100% 互換性を維持する目的で現行 `v5.2-fast` / `v6-turbo` では据え置きとし、次世代 `V8` エンコーダ改修対象として記録しています。

| # | 重要度 | ファイル | 内容・実測影響 | V8 改修方針 |
| :---: | :---: | :--- | :--- | :--- |
| **30** | Medium | `libriichi/src/state/obs_repr.rs:582-591`, `tile.rs:183` | `max_required_tiles_tid` が専用空チャネル `727`（常時 `0.0`）ではなく `self.idx`（ch `659`, `1m` の `keep_shanten`）を上書きしている。また同枚数タイブレークが `p` を `s` より優先。 | 専用スロット `727` へ書き込み、タイブレークの `p <-> s` 対称性を確保。 |
| **31** | High | `libriichi/src/state/agent_helper.rs:605, 614-620` (`single_player_tables`) | `!can_discard`（他家打牌へのポン機会等）で `tsumos_left = tiles_left_at_next_tsumo / 3` に `+ 1` が欠落。全ポン機会の **100%（全意思決定の 8.11%）** で残りツモ回数が 1 少なく計算され、終盤ポン機会の **0.81%（113 / 14,017 件）** で 123ch の `SPCalculator` 特徴量が全ゼロ化している。 | `+ 1`（上限 17）を正しく加算し、`tiles_left_at_next_tsumo` の 0 境界を修正。 |
| **33** | Low | `libriichi/src/state/obs_repr.rs:628` | `encode_ev` の高解像度 EV チャネル上限が四麻の `30_000` のまま（三麻は高打点かつ初期 35,000 点）。 | V8 で三麻打点レンジへ再正規化。 |
| **35** | Low | `libriichi/src/algo/sp/calc.rs:614-615, 688-697, 732` | 表ドラ 1 枚時の裏ドラ厳密計算で `nukidoras_owned[0]` と `ankans` が未反映、EV 同値タイブレークが `cmp_discard_priority`（`p` 優先）を呼び `p <-> s` 非対称を生む、表ドラ 2 枚以上時の `URADORA_PROB_TABLE` が四麻 136 枚基準。 | V8 で `nukidoras_owned[0]` / `ankans` を加算し、108 枚基準の裏ドラ確率と対称タイブレークへ刷新。 |

### 三麻 780ch 観測テンソルの冗長・死チャネル監査（計 74ch = 9.5%）
現行 `version=5` の 780 チャネルを全件精査した結果、三麻では以下の **74 チャネル（全体の 9.5%）** が恒常的にゼロまたは完全重複していることを確認しました。
- **完全ゼロチャネル（26ch）**：四麻専用の名残 12ch ＋ 存在しない `2m..8m` の `keep_shanten` / `shanten_down` 14ch。
- **完全重複チャネル（48ch）**：チーが存在しないため、他家河の `chi_pon` 最小/最大ペア 48ch が恒常的に完全一致。

一方、天鳳三麻鳳凰卓 30,000 戦実測では北抜きが **平均 `2.550` 回/局（全局の `94.58%` で発生）**、さらに **全局の `7.12%` で北抜きによる有効一発消し** が発生しています。

---

## V8 ネイティブ三麻エンコーダ（`v8-sanma`）での解決内容（本リポジトリ標準実装）

本リポジトリの `libriichi/` には `tools/apply_v8_patch.py` による `v8-sanma` アップグレードが正式適用されており、上記 V8 持ち越し 3 件のバグ修正（計 **34 件修正済み**）および死チャネル 11 本の再配分を `(780, 34)` 形状のまま実現しています：

1. **バグ #30 修正（`obs_repr.rs`）**：`max_required_tiles` を専用チャネル `ch 727`（`self.idx + 2 * 34`）へ書き込み、同率最多受け入れ牌をすべて `1.0` でマーク（100% 厳密 `p <-> s` 対称化）。
2. **バグ #31 修正（`agent_helper.rs`）**：`!can_discard`（ポン・ロン・パス判定時）の `tsumos_left` 計算を `(tiles_left - dist) / 3 + 1`（上限 17）へ修正し、`tiles_left >= 1` の終盤ポン局面でも `SPCalculator` 特徴量が消失しないよう改修。
3. **バグ #33 修正（`obs_repr.rs`）**：`encode_ev` の高分解能上限を `30,000 -> 40,000` へ引き上げ（`v6-turbo` のスコア上限 `40,000`・局進行 `/8`・`SHANTEN_THRES = 2` を内包）。
4. **死チャネル 11 本の三麻ネイティブ特徴量への再配分（全 11 本とも 100% `p <-> s` 不変）**：
   - `ch 4`（旧手牌赤5m）→ `is_west_round`（`bakaze >= W`）
   - `ch 16`（旧4位）→ `is_all_last`（南3・西入含むオーラス判定）
   - `ch 20`（旧4局目）→ `at_rinshan`（嶺上ツモ状態）
   - `ch 30`（旧ドラ赤5m）→ `at_ippatsu`（一発有効状態・北抜きによる一発消しを即時反映）
   - `ch 529, 536, 543`（旧3家河赤5m）→ `nukidoras_owned[0..3] / 4.0`（自家・下家・上家の北抜き枚数）
   - `ch 624`（旧4家目立直宣言）→ `nukidoras_owned[0] >= 1`（自家北抜き済）
   - `ch 627`（旧4家目立直成立）→ `nukidoras_owned[1] >= 2 || nukidoras_owned[2] >= 2`（他家複数北抜き警戒）
   - `ch 649, 650`（旧チー中/高）→ `nukidoras_owned[1] >= 1`, `nukidoras_owned[2] >= 1`（下家・上家北抜き済）

検証は `tools/verify_libriichi_v5.py` の `test_27_v8_sanma_native_channels_and_bugs`（計 27 項目）で自動実行されます。
