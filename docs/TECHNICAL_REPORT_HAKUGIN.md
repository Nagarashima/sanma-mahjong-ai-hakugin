# Hakugin: Environment Verification, Supervised Ceilings, and Bayes-Consistent Oracle Distillation for 3-Player Riichi Mahjong (Sanma)

**Author**: Nagarashima (`@Nagarashima-Daisley`)  
**Date**: December 2026  
**Repository**: `sanma-mahjong-ai-hakugin`  
**License**: CC-BY-4.0

---

## Abstract

Three-player Riichi Mahjong (Sanma) exhibits higher scoring variance, denser dora economies, and sharper terminal-rank asymmetry than four-player Mahjong, yet lacks a verified open-source reinforcement learning (RL) benchmark. Building on the open-source `Mortal` / `mortal-sanma` stack under single-GPU academic/individual compute constraints (one NVIDIA L4), we present **Hakugin**, a from-scratch Sanma AI system and an empirical-theoretical study of why imperfect-information RL pipelines fail silently and how to cure them.

First, we conduct a systematic source-code and 30,000-game real-log audit of the inherited Sanma engine and log converters, uncovering **34 engine/rule bugs** (all 34 fixed in `v8-sanma`, with 31 fixed in-place for V6/V7 weight compatibility and 3 encoder-level bugs plus 11 reclaimed native Sanma channels resolved in `v8-sanma`), **4 missing Mahjong Soul ranked rules**, **6 severe XML-to-MJAI data corruptions** (including 65.6% shifted Pon events and 100% shifted South/West round winds), and **74 strictly dead or duplicate feature channels** (9.5% of the 780-channel state tensor). We formalize a **3-Gate Verification Protocol** (27/27 deterministic tests passing) that eliminates false positives and accelerates Rust observation loading by **5.5x** (`8,147 pos/s` on 8 vCPU).

Second, scaling a 20.0M-parameter **Hybrid ResNet-Transformer** (`HybridBrain`, with a 27-tile Sanma key mask zeroing nonexistent `2m..8m` tokens) to 64M clean state transitions breaks the **83% unseen Phoenix-table elite Top-1 accuracy** barrier (`83.01%` overall, `84.78%` on a top-45 cohort), yet five pure supervised models—including a 60M 3-model ensemble—all plateau at an exact **`2.000` symmetric rank glass ceiling** against a smaller 10.7M RL-tuned baseline (`Hakugin_V6_Apex`). Only dense raw-score (*soten*) reward shaping (`Shion_V7_Elite`, 3.5x soten weight) penetrates this supervised ceiling (`1.9850`, `+4.88 pt/g`).

Third, we establish a **formal failure taxonomy** for imperfect-information Oracle-distillation RL, identifying seven distinct failure modes—CQL majority-pass lock, Oracle calling bias, outcome-dependent selection bias, Oracle KL strategy fusion, exponential AWR convexity risk-seeking bias, in-sample Oracle overfitting leak, and subset-normalized multi-loss gradient hijacking (where sparse call cross-entropy consumed ~88–94% of total Q-head squared gradient norm). We derive and implement three Bayes-consistent principles: **Proposition 1** (public-weighted centered advantage MSE with zero strategy fusion), **Proposition 2** (an auxiliary blind-value control variate head guaranteeing zero cross-style bias and zero $(1-c)$ shrinkage), and **Proposition 3** (0-ply Belief-PIMC amortization equivalence). In V7, `Ensemble3_V7_Final` reaches **`1.9689 +/- 0.0171`** (`Z = +1.822`, `p = 0.03423`, **`+9.86 +/- 5.27 pt/g`**) over 1,800 games vs. `Hakugin_V6_Apex`.

Finally, we break through the V7 encoder ceiling with **`Hakugin_V8` (`EquivariantSanmaBrain`, 24.80M parameters, `v8-sanma`, $\gamma = 1.0$)**, which operates strictly on the 27 real Sanma tiles with exact architectural `p <-> s` equivariance at `1x` inference cost (`max_diff = 2.42e-08` FP32). Pure-SL `Hakugin_V8_Elite` reaches **`83.36%`** unseen elite accuracy and defeats `V6_Apex` by `+14.30 pt/g` with zero RL; after 2-fold OOS V8 God-Oracle (`1.8667`, `+27.11 pt/g`, `40,774` avg score) distillation, **`Ensemble3_V8_Final`** defeats `Ensemble3_V7_Final` in both directions over 1,800 isolated cross-generation games (**`1.9817 +/- 0.0162`**, **`+5.83 +/- 4.98 pt/g`**, **`13.2%`** deal-in, **`56.4%`** Riichi win). We also document five honest V8.5 ablations—KataGo-style Belief Aux (`3.191` loss) + 32-Quantile QR-DQN, the Ensemble Diversity Law (`Ensemble3_V8_FullBoost`), **IID-World Tenpai Collapse** in synthetic 2-ply rollouts vs. Real-Hand Counterfactual 2-Ply ExIt, a `1.50s` exact 5-kyoku Sanma Endgame DP tablebase (`32.1 us/query`), and unbiased V8 God-Oracle AIVAT evaluation.

---

## 1. Introduction and Game-Theoretic Distinctions of Sanma

Most published Riichi Mahjong AI milestones—including Suphx (Li et al., 2020), Mortal (Equim-chan), NAGA, and Kanachan—target four-player Mahjong (Yonma). Three-player Riichi Mahjong (Sanma, *Sanma Houou* / Mahjong Soul *Ouza-no-Ma* rules) is not merely a smaller variant; its structural rule changes fundamentally alter optimal strategy, feature engineering, and RL variance:

1. **108-Tile Deck and Asymmetric Suit Structure**: Tiles `2m` through `8m` (28 tiles) and red `5m` (`5mr`) do not exist. Consequently, `1m` and `9m` behave combinatorially like honors (cannot form sequences), and the `1m` dora indicator wraps directly to `9m`. Only the two remaining numerical suits—Pinzu (`1p..9p`) and Souzu (`1s..9s`)—are permutation-symmetric (`p <-> s`).
2. **Absence of Chi and Elevated Value Density**: Without Chi, hand speed relies heavily on two-suit sequence density and Pon. Because only 27 tile kinds exist, hands reach tenpai faster and score significantly higher (average winning hand ~9,000–9,300 points).
3. **North Nukidora (Kita)**: Any player may extract North (`N`) as a bonus dora and draw a replacement tile from the dead wall. Across our 30,000-game Tenhou Phoenix-table audit, Kita occurs at a mean rate of **`2.550` extractions per hand**, appearing in **`94.58%` of all hands**; furthermore, **`7.12%` of all hands** contain a Kita extraction that cancels a live *Ippatsu* window. Because North can be extracted during Riichi, won upon by Ron, and boosted when West (`W`) appears as a dora/uradora indicator, Kita is a first-class tactical mechanic.
4. **Tsumo-Son Payment Asymmetry**: On a Tsumo win, the missing fourth seat's share is not compensated. A non-dealer Mangan Tsumo pays `2,000 / 4,000` (total `6,000` instead of `8,000`), and dealer Mangan Tsumo pays `4,000`-all (`8,000` instead of `12,000`). Combined with 200-point *honba* (`+200` Ron / `+100` each Tsumo), the Ron-vs-Tsumo payoff ratio shifts noticeably relative to Yonma.
5. **35,000 Starting Score, 40,000 West-Round Sudden Death, and Asymmetric Rank Points**: Matches start at `35,000` points per seat (`105,000` total) and enter West-round sudden death (`W1..W3`) if all players remain below `40,000` after South 3 (`S3`), ending unconditionally after `W3`. Under Mahjong Soul *Ouza-no-Ma* scoring, rank points are `[+255, 0, -315]` plus raw score `(score - 35,000) / 1,000`—creating severe third-place aversion (`|-315| / 255 = 1.235x`) coupled with heavy-tailed score swings.

Building a superhuman Sanma AI on a single rented GPU (NVIDIA L4, `23.7 GB` VRAM, `56.9 GB` host RAM, `2.33 CU/h`) requires addressing both **data/simulator fidelity** and **sample-efficient, unbiased RL algorithms**.

---

## 2. System Architecture and High-Throughput Single-GPU Pipeline

### 2.1 `HybridBrain`: 20.0M Hybrid ResNet-Transformer with 27-Tile Masking

The legacy `Mortal` backbone (`Brain`, 10.7M parameters) is a 40-block 1D-ResNet (`192` channels, kernel size 3) over the 34-tile spatial axis. While local 1D convolutions efficiently extract intra-suit sequence patterns, their receptive field struggles to capture global cross-suit interactions (e.g., comparing Pinzu safety against Souzu tenpai value, or weighing multi-dora North extractions against two opponents' discard rivers).

For `Hakugin_V7`, we designed `HybridBrain` (`20.00M` parameters, 100% interface-compatible with `DQN(version=5)` and `MortalEngine`):

- **Input Stem & Learned Tile Embeddings**: `Conv1d(C_in, 256, k=3, pad=1)` (where `C_in = 780` for blind agents and `950 = 780 + 170` for Oracle teachers) summed with a learned positional embedding `tile_pos` of shape `(1, 256, 34)`.
- **3-Stage Hybrid Trunk**: Three stages, each consisting of `12` pre-activation `ResBlock`s (`256` channels, `BatchNorm1d(eps=1e-3, momentum=0.01)`, `Mish`, squeeze-excitation `ChannelAttention`) followed by `2` `TileTransformerBlock`s (`36` ResBlocks + `6` Transformer blocks total).
- **Sanma 27-Tile Key-Masked Attention**: Each `TileTransformerBlock` applies Pre-LN 8-head Scaled Dot-Product Attention (`head_dim = 32`) + SiLU FFN (`mlp_ratio = 2.0`) stabilized by `LayerScale(init = 0.1)`. Crucially, we register a static attention bias buffer `sanma_key_bias` setting keys `1..7` (`2m..8m`) to `-1e4` (finite for BF16/FP16 stability without NaN), confining global attention strictly to the 27 existing Sanma tiles.
- **Spatial Projection & Dueling Q-Head**: A `1x1` convolution (`256 -> 48` channels) flattens `48 x 34 = 1,632 -> 1,024`, feeding `DQN(version=5)` (`Linear(1024, 1 + 44)` dueling value/advantage head, always executed in FP32 via `phi.float()` to eliminate AMP precision drift between training and evaluation).

### 2.2 Single-GPU Throughput Optimization (5.5x Rust/FP16 Pipeline)

During pre-training dry runs on 88,949 games (~32M state transitions per epoch), micro-profiling 30 games (9,953 decisions) revealed two severe CPU bottlenecks that would leave an L4/A100 GPU ~85% idle:

1. **PyO3 GIL Contention**: `GameplayLoader::load_gz_log_files` held Python's Global Interpreter Lock during Rust decoding, doubling background-prefetched T4 GPU step time from `54.4s` to `109.6s`.
2. **Sanma 3-Shanten Dynamic Programming Explosion**: `encode_obs` consumed `99.3%` of total CPU time, and `84.8%` of CPU time was spent exclusively in 3-shanten single-player DP (`shanten == 3`: `67.7%`; pre-discard `shanten == 4`: `17.1%`), whereas `0/1/2`-shanten combined took only `14.5%`. Because Sanma concentrates tiles into two suits, branching factors at 3-shanten explode relative to Yonma.

We implemented five optimizations in `libriichi` (`v5.2-fast` and `v6-turbo`):

| Optimization | Scope | Mechanism | Measured Impact |
| :--- | :---: | :--- | :--- |
| `py.allow_threads(...)` | `v5.2-fast` / `v6` | Releases GIL across `GameplayLoader` & `Grp` Rust loaders | T4 overlapped GPU chunk `109.6s -> 60.0s` (eliminated 2.0x stall) |
| Rayon FP16 packing (`take_obs_f16_u16`) | `v5.2-fast` / `v6` | Parallel IEEE-754 binary16 conversion in Rust, zero-copy `.view(np.float16)` | 150-game FP16 pack `5.84s -> 0.92s` (6.3x, bit-exact `test_22`) |
| `O(N)` suffix-sum `SPCalculator` | `v5.2-fast` / `v6` | Replaces `O(MAX_TSUMO^2)` inner loop with exact reverse cumulative sum | Exact mathematical identity, zero precision loss |
| Thin LTO + `x86-64-v3` | `v5.2-fast` / `v6` | `lto = "thin"`, `codegen-units = 1`, AVX2/FMA | Higher IPC across all state updates and DP loops |
| `SHANTEN_THRES: 3 -> 2` | `v6-turbo` | Retains exact 0/1/2-shanten DP and 3-shanten `required_tiles` | 150-game load (8 vCPU): **`36.87s -> 6.67s` (5.5x, `8,147 pos/s`)** |

On NVIDIA L4 (`12 vCPU`, BF16, `torch.compile` on training only, uncompiled `brain_raw` on validation to avoid partial-batch recompilation), CPU loading (`27.9s` / 500 games) and GPU training (`28.0s` / 500 games) achieve near-100% overlap (`~6,520 pos/s` for 10.7M V6; `~3,500 pos/s` for 20.0M V7), keeping host RAM flat at `28–32 GB / 56.9 GB` across 6-hour runs via per-key dictionary `pop` concatenation and `libc.malloc_trim(0)`.

---

## 3. Silent Environment Corruption Case Study

### 3.1 Motivating Anomaly

Early self-play experiments built on the unmodified `mortal-sanma` port and legacy `XML -> tenhou6 -> MJAI` converter stagnated completely: multi-generation fine-tuning produced `1.9933` symmetric rank against the initial `Stage1_Pure` model (statistically indistinguishable from random noise), with pathological policy statistics—**calling (furo) rate `6.8–10.1%`** (less than half the Phoenix-table human rate of `23.1%`) and **in-Riichi North extraction rate `0.9–11.7%`** (versus `98.5%+` optimal).

Unlike software crashes, **imperfect-information RL environment bugs do not throw exceptions**: they silently distort observations, corrupt action labels, and poison self-play reward trajectories while loss curves appear to converge normally.

### 3.2 The 3-Gate Verification Protocol

To audit several thousand lines of bit-packed Rust state-machine code without introducing false positives (hallucinated edge cases or local-rule confusions), every candidate bug hypothesis was required to pass three strict gates:

1. **Gate 1 — Code-Path Reachability**: Pinpoint exact file, line number, Yonma assumption, and minimal 13-tile hand + MJAI event sequence.
2. **Gate 2 — Real-Log Empirical Verification**: Scan 25,000–30,000 raw Tenhou Phoenix-table Sanma games (~270,000 hands) to verify actual rule behavior and empirical incidence. This gate rejected plausible-sounding false positives—for example, confirming zero occurrences of post-Pon Kita (`0` cases), zero occurrences of Haitei 55th-tile Kita (`0` cases), and full coexistence of Nagashi Mangan with self/opponent Kita (`248` and `382` cases across `398` Nagashi Mangan hands).
3. **Gate 3 — Minimal Fail-Fix-Pass Unit Test**: Encode a deterministic reproduction in Python (`tools/verify_libriichi_v5.py`, 27/27 tests passing on `v8-sanma`) or Rust (`cargo test`), confirm failure before patching, and verify passage after patching.

### 3.3 Catalog Summary: 34 Engine Bugs, 4 Mahjong Soul Rules, 6 Data Corruptions, and 74 Wasted Channels

Across three audit passes—including a deep pre-boost audit—we verified **34 engine bugs**, **1 SP uradora/tie-break finding**, **4 missing Mahjong Soul ranked rules**, and **6 catastrophic data-pipeline bugs**:

- **Fixed Engine Bugs in `v5.2` / `v6-turbo` (31 total: #1–#29, #32, #34)**:
  - *Core Sanma mechanics*: `1m -> 2m` dora wrap instead of `1m -> 9m` (#1, `tile.rs`); `SPCalculator` initializing nonexistent `2m..8m` (28 tiles) and `5mr` as live wall tiles (#2, `sp/state.rs`); remaining draws divided by `4` instead of `3` (#3, `agent_helper.rs`); `enable_quick_eval` missing `!cans.can_nukidora`, forcing 100% North discards during Riichi (#10, `agent/mortal.rs`—fixing this single line restored in-Riichi Kita from `0.9%` to `98.9–100.0%`); missing opponent Kita dora (+1) and zeroed menzen self-Kita EV (#11–#12); nonexistent 3-way Riichi abortive draw (#13); 150-point honba creating fictional 50-point score deltas (#18); panics/bans on 5+ combined Kita+Kan draws occurring in `3.0%` (`8,114` hands / 30k games) of real play (#19); missing Ron-on-opponent-Kita (#20); non-zero-sum Pao Tsumo losing 8,000–16,000 points (#23); turn-1 Daiminkan triggering fake Chiihou/Kyuushu (#26); 4-in-hand empty tanki marked as formal tenpai (#27); `1m`/`9m` 4-copy phantom-sequence shanten underestimation in 9 of 25 patterns (#28, `shanten.rs`); delayed kan-dora reveal after post-kan immediate Kita confirmed in `394/395` (`99.7%`) real-log cases (#29, `board.rs`).
  - *Inference-only all-last agari-guard fixes (#32, #34, `agent_helper.rs:315-395`)*: Verified against `arena/game.rs:69` (where `kyoku >= length + 3` unconditionally terminates the match after `W3`), `rule_based_agari_slow` previously returned `true` unconditionally in `W1/W2` even when a non-oya opponent already held `>= 40,000` (ending the game in 3rd place on our non-oya win), returned `true` in `W3` when all `exp_scores < 40,000` despite `W3` unconditionally ending the match (#32), and omitted `last_kawa_tile` from `tehai_full` when computing maximum theoretical uradora on a Riichi Ron (#34). Both fixes affect inference guards only and preserve 100% V6/V7 weight compatibility (`test_24`–`test_26`).
- **Mahjong Soul Ranked Rules Implemented (R1–R4)**: Kokushi Chankan on opponent closed Kan (`Ankan`), 4 double-yakuman hands (13-wait Kokushi, pure Chuuren, single-wait Suuankou, Daisuushii), partial Pao settlement on multi-yakuman, and Tenhou/Chiihou yakuman stacking with highest-scoring winning-tile selection.
- **Legacy XML-to-MJAI Data Pipeline Corruptions Eliminated (D1–D6)**: Direct raw-XML conversion (`tools/rebuild_clean_sanma_mjai.py`, verified over 89,349 games / 808,474 hands with 0 errors and 100% `owari` final-score match) eliminated 65.6% (`15,630 / 23,840`) early-shifted Pons, 100% shifted South/West round winds and dealers (`45.5%` of all hands), 100% lost kan-doras (`3,039 -> 0`), and 74.1% misread red-5 Kakans.
- **Encoder/SP Bugs Deferred to V8 (4 items: #30, #31, #33, Finding #35)** — *intentionally not patched in `v6-turbo` to preserve feature distribution compatibility with trained V6/V7 weights*:
  - **Bug #30 (`obs_repr.rs:582-591`, `tile.rs:183`)**: `max_required_tiles_tid` writes to `self.idx` (ch `659`, overwriting `1m` keep-shanten) instead of the dedicated empty slot ch `727` (`0.0`), and breaks ties favoring `p` over `s`.
  - **Bug #31 (`agent_helper.rs:605, 614-620`, `single_player_tables`)**: When `!can_discard`, `tsumos_left = tiles_left_at_next_tsumo / 3` omits `+ 1`, affecting 100% of Pon opportunities (`8.11%` of all decisions) and zeroing all 123 `SPCalculator` channels on `0.81%` (`113 / 14,017`) of endgame Pon decisions.
  - **Bug #33 (`obs_repr.rs:628`)**: `encode_ev` clamps its high-resolution EV channel at `30,000` (Yonma threshold) rather than Sanma's higher scoring range.
  - **Finding #35 (`algo/sp/calc.rs:614-615, 688-697`)**: Single-dora exact uradora EV omits `nukidoras_owned[0]` and `ankans`; EV tie-breaking calls `cmp_discard_priority` (breaking `p <-> s` symmetry in favor of `p`).
- **74 Dead/Duplicate Channels in the 780-Channel Sanma Tensor (9.5%)**: Static tensor auditing shows **26 strictly zero channels** (12 Yonma-only leftovers + 14 `2m..8m` `keep_shanten`/`shanten_down` channels) plus **48 strictly duplicate channels** (opponent discard-river `chi_pon` min/max pairs are identical without Chi), leaving **74 channels (`9.5%`)** available in V8 for explicit Sanma Kita counts, opponent Kita timing, and Kita-cancels-Ippatsu features.

Fixing Bugs #1–#29 and D1–D6 alone propelled `M14_V5_HououClean` from `75.87%` to `81.70%` unseen elite Top-1 accuracy (Pon accuracy `83.95% -> 90.5%`), defeating `Stage1_Pure` at **`1.8975`** (`Z = +4.540`, `p < 1e-5`, `+21.24 pt/g` in 1v2).

---

## 4. Empirical Proof of the Supervised Learning Glass Ceiling (`83%`) and Dense Soten Shaping

To separate architectural scaling from RL gains, we trained `Hakugin_V7_Stage1` (20.0M `HybridBrain`, 2 full epochs = 177,898 game-passes / ~64M positions, `346.2 min` on L4, `~13.4 CU`) and fine-tuned seven style-specialized Stage 2 supervised models on curated Phoenix-table elite cohorts (`45–112` top players, zero validation leak). We then evaluated five distinct pure-SL V7 configurations against the smaller 10.7M RL-trained champion `Hakugin_V6_Apex` in paired bidirectional 600-game arenas:

| Pure-SL V7 Model | Params | Unseen Val Top-1 Acc (Pon) | vs. `Hakugin_V6_Apex` (10.7M RL, 600g) | Ouza Diff (pt/g) | Deal-In % | Kyoku EV (vs. Opp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Hakugin_V7_Stage1` (all 88.9k) | 20.0M | `82.53%` (`92.3%`, all seats) | `1.9967 +/- 0.0283` | `+0.42` | `15.4%` | `-146` vs `+71` |
| `Hakugin_V7_Elite` (112 elites) | 20.0M | **`83.01%`** (peak `83.04%` / `92.8%`) | `1.9983 +/- 0.0353` | `-1.01` | `15.0%` | `-74` vs `+35` |
| `Konpeki_V7_Elite` (45 def. elites) | 20.0M | `84.08%` (`93.4%`) | `2.0117 +/- 0.0327` | `-2.32` | `14.1%` | `+48` vs `-26` |
| `Kohaku_V7_Elite` (45 menzen elites) | 20.0M | `84.43%` (`93.5%`) | `2.0033 +/- 0.0327` | `+0.05` | `14.5%` | `+71` vs `-39` |
| `Ensemble3_V7_Elite` (`Hak+Kon+Koh`) | **60.0M** | — | `2.0017 +/- 0.0286` | `-1.55` | `13.9%` | — |
| **`Shion_V7_Elite`** (45 elites, **3.5x soten**) | 20.0M | **`84.78%`** (`93.9%`) | **`1.9850 +/- 0.0293`** | **`+4.88`** | **`13.6%`** | **`+165` vs `-86`** |

Two findings stand out with unusual clarity:

1. **The `2.000` Supervised Glass Ceiling**: Even after doubling model capacity, adding a 27-tile Transformer, breaking `83%` unseen elite accuracy (with non-oracle value MSE `0.2004` rivaling the previous generation's omniscient `Oracle_V6_Ouza` at `0.1997`), and ensembling three 20M models (60M total), pure imitation of human Phoenix-table players hit an exact `2.000` ceiling against a 10.7M RL agent. Detailed per-hand decomposition of `V7_Elite` vs. `V6_Apex` (2,696 hands) pinned down the exact bottleneck: `V7_Elite` already led in Riichi win rate (`56.9%` vs. `55.4%`) and 1st-place rate (`34.3%` vs. `32.0%`), but lost on **human-imitated loose calling** (furo `23.0%`, furo win rate `41.0%` vs. `V6_Apex` `21.9%` / `43.4%`) and **anti-AI deal-in defense** (`15.0%`, 3rd-place rate `35.0%`).
2. **Dense Soten Reward Shaping (`Shion`)**: `Shion_V7_Elite`—trained on a high win-minus-deal-in 45-player cohort with raw-score weight `SOTEN_W = 0.035` (`3.5x` standard)—was the *only* pure-SL model to defeat `Hakugin_V6_Apex` in both directions (`1.9850`, `+4.88 pt/g`, `+251 pt/hand` kyoku EV swing, lowest deal-in `13.6%` of all seven styles). Because GRP rank-point deltas $\Delta \mathbb{E}[\text{pt}_{\text{rank}}]$ remain noisy in early East-round hands, amplifying the dense, low-variance score-delta signal $\Delta \text{score} / 1000$ acts as an effective representation regularizer during supervised value-head training.

---

## 5. Formal Failure Taxonomy and Theoretical Remedies for Imperfect-Information Oracle Distillation RL

Breaking cleanly past the `2.000` supervised ceiling required diagnosing and formally resolving **seven distinct algorithmic failure modes** observed across our V4–V7 RL iterations. Let $s$ denote the public observation (including the acting player's private hand), $h$ denote the hidden opponents' hands/waits (`inv34`), $a \in \mathcal{A}(s)$ denote a legal action, $G_t$ denote the realized discounted GRP+soten return, and $Q_{\text{or}}(s, h, a)$ denote the wall-masked Oracle action-value function.

### 5.1 CQL Q-Gap Collapse and Majority-Pass Lock

Offline Conservative Q-Learning (Kumar et al., 2020) adds $\alpha_{\text{CQL}}(\log \sum_a \exp Q(s, a) - Q(s, a_{\text{data}}))$. At $\alpha_{\text{CQL}} = 5.0$, unchosen actions are driven to $Q \in [-6, -12]$. Because Pon is passed on `75–85%` of individual opportunities (even for a player with a `23%` per-hand furo rate), deterministic `argmax` execution locks $Q(\text{Pon}) - Q(\text{Pass}) \in [-7.2, -10.0]$, collapsing calling rates to `6.8–10.1%`. Setting $\alpha_{\text{CQL}} = 0$ during clean calibration and online RL (matching upstream `Mortal`) eliminated the artificial Q-gap (`-9.975 -> -0.123`).

### 5.2 Oracle Calling Bias

An Oracle that observes opponents' tenpai waits $h$ knows with certainty whether shortening its hand from 13 to 10 (or 7) tiles via Pon will incur a deal-in. Consequently, $\mathbb{E}_{h \mid s}[Q_{\text{or}}^{\pi_{\text{or}}}(s, h, \text{Pon})] > Q^{\pi_{\text{blind}}}(s, \text{Pon})$: an omniscient teacher systematically overvalues open hands because it can play omniscient short-hand defense afterward. Distilling $Q_{\text{or}}(\text{Pon})$ directly caused `M12_V4_Balanced` to over-call (`28.6%` furo) and surge in deal-ins (`14.5%`) against disciplined closed-hand opponents. Separating discard distillation (`0..36`, excluding Pon opportunities `~mk[:, 39]`) from on-policy non-oracle return calibration cured this bias.

### 5.3 Outcome-Dependent Selection Bias (`s2d == 0` Weighting)

To accelerate deal-in defense, early iterations weighted terminal-turn transitions (`steps_to_done == 0`) by $\lambda \in \{3, 4\}$. Let $w(\tau) = 1 + (\lambda - 1)\mathbf{1}[\text{s2d}(\tau) = 0]$. Minimizing $\mathbb{E}[w(\tau)(Q(s,a) - G)^2]$ yields the distorted estimator:

$$Q_{\text{biased}}^*(s, a) = \frac{\mathbb{E}[w(\tau)\, G \mid s, a]}{\mathbb{E}[w(\tau) \mid s, a]} \neq \mathbb{E}[G \mid s, a].$$

Because a player's own discard terminates the hand *immediately* (`s2d == 0`) almost exclusively on adverse outcomes (Ron deal-in, opponent immediate Tsumo, final-draw exhaustive draw), whereas a winning hand typically concludes several turns later (`s2d >= 1`, weight $1$), $\operatorname{Cov}(w(\tau), G \mid s, a) < 0$ for pushing actions. This mathematically forces excessive loss aversion—confirmed empirically by `48.9%` 2nd-place inflation in `Oracle_V5` (`1.8889`), which jumped immediately to `1.8111` (`+38.2 pt/g`) upon restoring uniform sample weights $w \equiv 1$.

### 5.4 Oracle KL Strategy Fusion vs. Proposition 1 (Bayes-Consistent Public-Weighted Advantage MSE)

A widespread heuristic in Oracle distillation minimizes expected forward KL divergence from the Oracle softmax policy:

$$\mathcal{L}_{\text{KL}}(\theta) = \mathbb{E}_{s, h}\!\left[\mathrm{KL}\!\left(\pi_{\text{or}}(\cdot \mid s, h) \,\|\, \pi_\theta(\cdot \mid s)\right)\right], \qquad \pi_{\text{or}}(a \mid s, h) = \mathrm{softmax}\!\left(\frac{Q_{\text{or}}(s, h, \cdot)}{\tau}\right)_a.$$

The exact Bayes minimizer of $\mathcal{L}_{\text{KL}}$ is the **policy mixture** $\pi_\theta^*(a \mid s) = \mathbb{E}_{h \mid s}[\pi_{\text{or}}(a \mid s, h)]$, which suffers from classic imperfect-information **strategy fusion** (Frank & Basin, 1998).

**Illustrative Counterexample**: Suppose at public state $s$, an opponent's hidden tenpai wait is equally likely to be $h_1$ or $h_2$ ($P(h_1 \mid s) = P(h_2 \mid s) = 0.5$). Consider three legal discards: a safe tile $a_{\text{safe}}$ with $Q_{\text{or}} = -0.30$ in both worlds; tile $a_1$ with $+0.20$ in $h_1$ and $-2.50$ (Baiman deal-in) in $h_2$; and tile $a_2$ with $-2.50$ in $h_1$ and $+0.20$ in $h_2$. As $\tau \to 0^+$, the omniscient Oracle places probability $1$ on $a_1$ in $h_1$ and probability $1$ on $a_2$ in $h_2$. Minimizing Oracle KL yields $\pi_\theta^*(a_1 \mid s) = 0.5$, $\pi_\theta^*(a_2 \mid s) = 0.5$, and $\pi_\theta^*(a_{\text{safe}} \mid s) = 0$—forcing the blind agent to pick a catastrophic action with expected value $-1.15$, while the Bayes-optimal blind action $a_{\text{safe}}$ achieves $-0.30$.

**Proposition 1 (Bayes Consistency of Public-Weighted Centered Advantage MSE)**:  
*Let $w(s, \cdot) \in \Delta(\mathcal{A}(s))$ be any strictly positive probability distribution over legal actions measurable solely with respect to the public state $s$ (independent of hidden state $h$). For any action-value vector $q$, define the $w$-centered advantage $\tilde{A}_w(q; s, a) = q(s, a) - \sum_{a' \in \mathcal{A}(s)} w(s, a')\, q(s, a')$. Consider the population risk:*

$$\mathcal{L}_{\text{adv}}(\theta) = \frac{1}{2}\,\mathbb{E}_{s, h}\!\left[\sum_{a \in \mathcal{A}(s)} w(s, a)\,\Big(\tilde{A}_w(q_\theta; s, a) - \tilde{A}_w(Q_{\text{or}}; s, h, a)\Big)^2\right].$$

*Then every unconstrained minimizer $q_\theta^*(s, \cdot)$ satisfies, for all $a \in \mathcal{A}(s)$:*

$$\tilde{A}_w(q_\theta^*; s, a) = \mathbb{E}_{h \mid s}\!\left[\tilde{A}_w(Q_{\text{or}}; s, h, a)\right] = \mathbb{E}_{h \mid s}\!\left[Q_{\text{or}}(s, h, a)\right] - \sum_{a'} w(s, a')\,\mathbb{E}_{h \mid s}\!\left[Q_{\text{or}}(s, h, a')\right].$$

*Consequently, $\arg\max_{a \in \mathcal{A}(s)} q_\theta^*(s, a) = \arg\max_{a \in \mathcal{A}(s)} \mathbb{E}_{h \mid s}[Q_{\text{or}}(s, h, a)]$ holds identically for every strictly positive public weighting $w(s, \cdot)$, with zero strategy fusion.*

*Proof*: Because $w(s, a)$ does not depend on $h$, the inner expectation over $h \mid s$ factors inside the quadratic loss via the bias-variance decomposition:

$$\mathbb{E}_{h \mid s}\!\left[\sum_a w(s, a)\big(\tilde{A}_w(q_\theta; s, a) - \tilde{A}_w(Q_{\text{or}}; s, h, a)\big)^2\right] = \sum_a w(s, a)\big(\tilde{A}_w(q_\theta; s, a) - \mathbb{E}_{h \mid s}[\tilde{A}_w(Q_{\text{or}}; s, h, a)]\big)^2 + \text{const}(s).$$

Since $w(s, a) > 0$ for all $a \in \mathcal{A}(s)$, the first term achieves its unique zero minimum iff $\tilde{A}_w(q_\theta^*; s, a) = \mathbb{E}_{h \mid s}[\tilde{A}_w(Q_{\text{or}}; s, h, a)]$ for all $a$. Because the centering offset $\sum_{a'} w(s, a')\,\mathbb{E}_{h \mid s}[Q_{\text{or}}(s, h, a')]$ is invariant across $a$, subtracting it preserves the exact ranking and gaps of $\mathbb{E}_{h \mid s}[Q_{\text{or}}(s, h, a)]$. $\square$

Practically, setting $w(s, a) = (1 - \alpha)/|\mathcal{A}(s)| + \alpha\,\mathrm{softmax}(q_{\text{pub}}(s, \cdot) / T_{\text{focus}})_a$ (with $\alpha = 0.60, T_{\text{focus}} = 0.15$, using frozen public reference $q_{\text{pub}} = q_{\text{ba}}$ from `Ensemble3_V7_Apex1`) concentrates gradient capacity onto the top 2–3 tactically contested plays while preserving full heavy-tailed deal-in risk and guaranteeing Bayes consistency (`W_OR_KL = 0`).

### 5.5 Exponential AWR Convexity Risk-Seeking Bias (`Apex2` Postmortem)

In `Hakugin_V7_Apex2`, scaling self-play to 25,000 noisy games (`eps = 0.16`) while relaxing elite anchors and raising exponential Advantage-Weighted Regression (`W_AWR_CALL = 0.22`, $\beta = 0.5$) triggered a **statistically significant regression** against `Hakugin_V7_Apex1`: **`2.0450 +/- 0.0219`** (`Z = -2.050`, **`-13.61 pt/g`**), marked by increased Riichi frequency (`25.7%`) with collapsing Riichi win rate (`56.6% -> 53.9%`, `-2.7%`) and rising deal-ins (`13.5% -> 14.8%`, `+1.3%`).

The mathematical mechanism is **exponential convexity risk-seeking bias**. Write the realized Monte Carlo return as $G_t = \mu(s, a) + \varepsilon$ with $\mathbb{E}[\varepsilon \mid s, a] = 0$ and action-dependent variance $\sigma^2(s, a)$. The effective AWR weight placed on action $a$ is:

$$\mathbb{E}\!\left[\exp\!\left(\frac{G_t - V(s)}{\beta}\right) \,\middle|\, s, a\right] = \exp\!\left(\frac{\mu(s, a) - V(s)}{\beta}\right) \cdot \mathbb{E}\!\left[\exp\!\left(\frac{\varepsilon}{\beta}\right) \,\middle|\, s, a\right].$$

By Jensen's inequality (or a second-order cumulant expansion $\approx \exp(\frac{\sigma^2(s, a)}{2\beta^2})$), the noise factor is strictly increasing in return variance $\sigma^2(s, a)$—especially at small $\beta = 0.5$ where a lucky Haneman Riichi wins $6\times$ (`exp(+1.8)`) weight. In Sanma, aggressive bad-wait Riichis and reckless pushes carry dramatically larger return variance $\sigma^2$ than disciplined folds or passes; thus exponential AWR over noisy MC returns systematically selects for **gambling** rather than higher expected value. Replacing exponential AWR with unbiased public-weighted advantage MSE and control-variate Q-regression (`W_AWR_CALL = 0`) eliminates this bias entirely.

### 5.6 In-Sample Oracle Overfitting Leak vs. 2-Fold Out-of-Sample Cross-Fitting

When an Oracle $\hat{Q}_{\text{or}}$ is trained on self-play set $\mathcal{D}_{\text{sp}}$ and then queried on the *same* trajectories $(s_i, h_i) \in \mathcal{D}_{\text{sp}}$ to generate distillation targets for the blind student, finite-sample overfitting introduces positive correlation between $\hat{Q}_{\text{or}}(s_i, h_i, a_i)$ and the realized noise $\varepsilon_i = G_i - Q^*(s_i, h_i, a_i)$. In `Boost1`, we eliminate this leak via strict **2-Fold Out-of-Sample (OOS) Cross-Fitting** (Chernozhukov et al., 2018):

- Partition 12,000 low-noise `Ensemble3_V7_Apex1` self-play games into disjoint folds $\mathcal{D}_0, \mathcal{D}_1$ (plus held-out `Val_SP`), and partition the elite pool into three disjoint slices $\mathcal{E}_0, \mathcal{E}_1, \mathcal{E}_2$.
- Train `Oracle_Fold0` exclusively on $(\mathcal{D}_0, \mathcal{E}_0)$ and `Oracle_Fold1` exclusively on $(\mathcal{D}_1, \mathcal{E}_1)$.
- During student distillation, evaluate $\mathcal{D}_0$ strictly with `Oracle_Fold1`, $\mathcal{D}_1$ strictly with `Oracle_Fold0`, and unseen elite slice $\mathcal{E}_2$ with $\frac{1}{2}(\text{Oracle\_Fold0} + \text{Oracle\_Fold1})$.

This guarantees $\hat{Q}_{\text{or}}^{(-k)} \perp \varepsilon_i \mid (s_i, h_i)$ for every training position.

### 5.7 Subset-Normalized Multi-Loss Gradient Hijacking and Checkpoint Selection Blindness

A deep gradient-norm audit of our initial `Boost1` script (`13_v7_boost_distill.py`) revealed a subtle optimization pathology that silently crippled multi-loss distillation:

1. **Subset-Normalized Gradient Hijacking**: The elite protection terms normalized per-example cross-entropy by the **subset cardinality** rather than total minibatch size $B = 512$:

   $$\mathcal{L}_{\text{ce\_call}} = \frac{1}{|\mathcal{S}_{\text{call}}|}\sum_{i \in \mathcal{S}_{\text{call}}} \mathrm{CE}\!\left(\frac{q_\theta(s_i)}{\tau_{\text{ce}}}, a_i\right), \qquad \rho = \frac{|\mathcal{S}_{\text{call}}|}{B} \approx \frac{16}{512} \approx 0.031.$$

   Relative to a batch-averaged loss, dividing by $|\mathcal{S}_{\text{call}}| = \rho B$ scales the per-example gradient by $1/\rho \approx 32\times$ and inflates the expected squared gradient norm $\|\nabla_Q \mathcal{L}_{\text{ce\_call}}\|_2^2$ by $1/\rho \approx 32\times$ (further amplified by $1/\tau_{\text{ce}}^2 = 25\times$ from $\tau_{\text{ce}} = 0.20$). Calibrated gradient-norm accounting shows `ce_call + ce_el` consumed **~88–94%** of total $\|\nabla_Q \mathcal{L}\|_2^2$ (`ce_call` alone `~84%`), while the intended RL distillation signals—`adv_disc` (`0.17%`), `adv_call` (`0.06%`), and `ba_adv + ba_kl` (`0.02%`)—were drowned under AdamW and `clip_grad_norm_(1.0)`.
2. **Checkpoint Selection Blindness**: Validation selection used `score = W_ADV_DISCARD * adv_avg + val_avg` $\approx 0.0075 + 0.2030$: **~96% dominated by noisy scalar $V(s)$ MSE** (which does not change `argmax` actions), and evaluated with moving student focus weights $w(q_{\text{st}})$.

In `Boost1b`, we cure both defects by: (a) normalizing `ce_el` and `ce_call` by total batch size $B$; (b) rebalancing weights (`W_ADV_DISCARD=15.0, W_ADV_CALL=4.0, W_VAL_RAW=0.50, W_VAL_CV=0.50, W_BA_ADV=15.0, W_BA_KL=0.80, W_CE_ELITE=0.06, W_CE_CALL=0.06`) with live per-term $\|\nabla_Q (w_k \mathcal{L}_k)\|_2$ telemetry; (c) adding Polyak EMA (`0.995`) and aligning default $\gamma = 0.96$; and (d) evaluating `adv_disc`, `adv_call`, and `ba_adv` under fixed frozen public focus $w(q_{\text{ba}})$ with selection score `20.0 * adv_disc + 8.0 * adv_call + 10.0 * ba_adv + 0.5 * val_avg`.

### 5.8 Proposition 2: Unbiased Blind-Value Control Variate

To reduce Monte Carlo return variance in $Q(s, a) \leftarrow G_t$ regression without introducing Oracle bias, `Boost1` subtracted $c\,(V_{\text{or}}^{\pi_s}(s, h) - V_{\text{st}}^{\pi_s}(s))$ with $c = 0.80$. Careful analysis exposes two subtle flaws in using the student's own $V_{\text{st}}^{\pi_s}(s)$ as the baseline:

1. **$(1 - c)$ Value-Update Shrinkage**: When $V_{\text{st}}$ lags behind $\mathbb{E}[G_t \mid s, a]$, the residual $G_t - c(V_{\text{or}}^{\pi_s} - V_{\text{st}}^{\pi_s}) - Q_{\text{st}}(s, a)$ shrinks value-level updates by $(1 - c) = 0.20$ whenever $Q_{\text{st}}(s, a) \approx V_{\text{st}}^{\pi_s}(s)$ (and an action-level variant $q_{\text{or}}(s, h, a) - q_{\text{st,det}}(s, a)$ would shrink advantage gradients by $5\times$).
2. **Cross-Style Bias**: If the Oracle was trained under `Hakugin` payoffs `[+2.55, 0, -3.15]` while the student is trained under another style (e.g., `Konpeki`, `Shion`, or `Guren`), $\mathbb{E}_h[V_{\text{or}}^{\pi_s}(s, h) \mid s] \neq V_{\text{st}}^{(m),\pi_s}(s)$, injecting systematic bias into non-Hakugin styles.

**Proposition 2 (Unbiased Blind-Value Control Variate)**:  
*Introduce a lightweight single-layer blind predictor $\hat{V}_{\text{or}}(s) = W_{\text{cv}}\,\mathrm{sg}(\phi_s) + b_{\text{cv}}$ trained independently on $\frac{1}{2}\mathbb{E}[(\hat{V}_{\text{or}}(s) - V_{\text{or}}^{\pi_s}(s, h))^2]$, where $\mathrm{sg}(\cdot)$ denotes stop-gradient and $V_{\text{or}}^{\pi_s}(s, h) = \sum_a \pi_s(a \mid s)\,Q_{\text{or}}(s, h, a)$. Define the detached control variate:*

$$C(s, h) = V_{\text{or}}^{\pi_s}(s, h) - \hat{V}_{\text{or}}(s), \qquad \tilde{G}_t = G_t^{(m)} - c\,C(s, h).$$

*Under any blind behavior policy $\mu(a \mid s)$ (so $a \perp h \mid s$), once $\hat{V}_{\text{or}}(s) = \mathbb{E}_h[V_{\text{or}}^{\pi_s}(s, h) \mid s]$, for every style reward $G_t^{(m)}$, every legal action $a \in \mathcal{A}(s)$, and every scalar $c \in \mathbb{R}$:*

$$\mathbb{E}_{h \mid s, a}\!\left[C(s, h)\right] = \mathbb{E}_{h \mid s}\!\left[V_{\text{or}}^{\pi_s}(s, h)\right] - \hat{V}_{\text{or}}(s) = 0 \implies \mathbb{E}\!\left[\tilde{G}_t \mid s, a\right] = \mathbb{E}\!\left[G_t^{(m)} \mid s, a\right].$$

*Moreover, $\operatorname{Var}(\tilde{G}_t \mid s, a) = \operatorname{Var}(G_t^{(m)} \mid s, a) - 2c\,\operatorname{Cov}(G_t^{(m)}, C \mid s, a) + c^2 \operatorname{Var}(C \mid s, a)$ achieves maximal variance reduction $(1 - \rho^2)\operatorname{Var}(G_t^{(m)} \mid s, a)$ at $c^* = \operatorname{Cov}(G_t^{(m)}, C) / \operatorname{Var}(C)$, with **exact zero bias across all 7 styles**, **zero $(1-c)$ shrinkage**, and **zero advantage attenuation**.*

Because row 0 of `DQN(version=5)` predicts the *uniform* legal-action average $V_{\text{unif}}(s) = |\mathcal{A}(s)|^{-1}\sum_a Q(s, a)$ rather than $V^{\pi_s}(s)$ (an offset of `+0.4` to `+0.8`), initializing $(W_{\text{cv}}, b_{\text{cv}})$ via closed-form FP64 ridge regression $(\Phi^\top \Phi + \lambda I)^{-1}\Phi^\top y$ (with unregularized bias $b_{\text{cv}}$) over the first 8,192 training samples of Chunk 0 guarantees $\mathbb{E}[C(s, h)] \approx 0$ from Step 0 with zero validation leak while isolating online updates to a 1,025-parameter linear layer.

---

## 6. Wall-Masked Oracle Design and Exact `p <-> s` TTA Negative-Result Ablation

### 6.1 Wall-Masked Oracle Architecture and $\gamma$ Alignment

In `libriichi`, the 170-channel invisible tensor encodes opponent private hands/waits/furiten in channels `0..34` and future wall draws / dead-wall / uradora tiles in channels `34..170`. Including future-wall channels (`34..170`) teaches the Oracle to exploit unknowable draw luck (e.g., calling Pon to shift the draw sequence to a lucky tile), injecting unlearnable variance into blind distillation. We strictly enforce **wall masking** in weights, gradients, and inputs (`stem.weight[:, 814:, :] == 0.0`, verified by runtime assertions), restricting the Oracle solely to information inferable from opponent hand distributions (`inv34`).

During Tier 1 `12_v7_boost_selfplay_oracle.py`, an instructive failure occurred on our first Phase B run: initializing from a blind checkpoint with `GAMMA = 0.99` and `freeze_bn = True` for 1 epoch under-trained the Oracle (`1.9556`, `12.2%` deal-in in 90-game certification). Switching to `GAMMA = 0.96` (matching all pretrained V7 value scales) and warm-starting from `oracle-v7-iter2-best.pth` across the strict 2-fold OOS split succeeded in `39.8 min` on L4:

- `oracle-v7-boost1-fold0-best.pth`: OOS `avg = 0.2018`; 90-game certification vs. `Hakugin_V7_Apex1 x 2`: **`1.8778`** (`+20.59 pt/g`, average score `39,094`, win rate `28.6%`, **deal-in `7.1%` vs. `15.3%`**, Kita `97.0%`).
- `oracle-v7-boost1-fold1-best.pth`: OOS `avg = 0.2009`.

### 6.2 Exact `p <-> s` Test-Time Augmentation: A Verified Negative Result

Because Sanma is strictly invariant under simultaneous Pinzu-Souzu (`p <-> s`) permutation, we derived the exact 780-channel tensor permutation (swapping red-5 hand channels `5<->6`, dora indicator red-5 `31<->32`, 3x river red-5 `530<->531`, `537<->538`, `544<->545`, 18 `keep_shanten` and 18 `shanten_down` channels under bases `659` and `693`, tile columns `9..17 <-> 18..26`, and actions `9..17 <-> 18..26`, `35 <-> 36`). Verification against Rust `PlayerState::encode_obs` on multi-red-5 scenarios confirmed **bit-exact equality (`max_diff = 0.0`)**.

Surprisingly, controlled 600-game bidirectional ablations showed **no statistically significant gain** at `2x` inference cost:

| Ablation Card (Bidirectional 600g) | Symmetric Rank (`+/- SE`) | `Z` (One-Sided `p`) | Ouza Diff (pt/g) | Diagnostic Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Ens4_V7_Apex1_TTA` (`+Kohaku:0.15, --tta, --agari-guard`) vs. `V6_Apex` | `2.0050` | — | `-1.27` | Riichi `26.1%`, Riichi win `54.0%` (worse than `Ens3` `1.9417` without TTA) |
| `Hakugin_V7_TTA` (`--tta --agari-guard`) vs. `Hakugin_V7_Plain` | `2.0200 +/- 0.0206` | `-0.973` (`p = 0.835`) | `-6.89` | Dir1 `2.0433`, Dir2 `2.0033` (null/slightly negative) |

**Interpretation**: Because `HybridBrain` is trained with 50/50 interleaved `p <-> s` augmentation across 64M+ positions, the backbone has already internalized near-exact suit equivariance. Moreover, Bug #30 (`max_required_tiles_tid` overwriting ch `659`) and Finding #35 (`cmp_discard_priority` tie-breaking `p` over `s`) introduce tiny suit-asymmetric feature artifacts in `SPCalculator` outputs that make naive 50/50 Q-averaging slightly suboptimal relative to native evaluation. We therefore keep `--tta` **disabled by default** in both self-play and inference, reporting this null result explicitly to prevent wasted compute in future Sanma systems.

---

## 7. Experimental Results, Compute Accounting, and Statistical Power Analysis

### 7.1 Verified Progression Across Generations

All head-to-head evaluations use identical paired wall seeds, 3-seat rotation, and bidirectional matchups (`[A x 1 vs. B x 2]` + `[B x 1 vs. A x 2]`) to cancel seat and deal variance. Cross-generation matches (`v6` vs. `v5.2`) run each agent's native Rust encoder inside isolated subprocess workers.

| Gen | Model / Ensemble | Method & Cumulative V7 SP | Head-to-Head Card (Games) | Symmetric Rank (`+/- SE`) | `Z` (1-sided `p`) | Ouza Diff (pt/g) | Unseen Elite Acc |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 0 | `Stage1_Pure` | Legacy converter + CQL=5.0 | Reference baseline | `2.0000` | — | `0.00` | — |
| 4 | `M14_V5_HououClean` | `v5` 22 fixes + clean 7.2k elite | vs. `Stage1_Pure` (600g) | `1.8975 +/- 0.0226` | `+4.540` (`<1e-5`) | `+21.24` (1v2) | `81.70%` |
| 4b | `M14b_V5_UltraElite` | +9.6k ultra-low deal-in elite | Legacy v5.2 champion | Reference | — | — | `82.04%` |
| 6 | `Hakugin_V6_Apex` | 10.7M + Wall-Masked Oracle RL | vs. `M14b` (600g, isolated) | **`1.9483 +/- 0.0308`** | **`+1.679`** (`0.0466`) | **`+14.58`** | `82.36%` |
| 7a | `Hakugin_V7_Stage1` | 20.0M `HybridBrain` 2ep SL | vs. `V6_Apex` (600g) | `1.9967 +/- 0.0283` | `+0.118` (`0.4532`) | `+0.42` | `82.53%` (all) |
| 7b | `Hakugin_V7_Elite` | 20.0M 112-elite pure SL | vs. `V6_Apex` (600g) | `1.9983 +/- 0.0353` | `+0.047` (`0.4812`) | `-1.01` | `83.01%` |
| 7b+ | `Shion_V7_Elite` | 20.0M 45-elite + 3.5x soten SL | vs. `V6_Apex` (600g) | `1.9850 +/- 0.0293` | `+0.512` (`0.3044`) | `+4.88` | `84.78%` |
| 7c | `Hakugin_V7_Apex1` | 20.0M Iter1 (15k SP) RL | vs. `V6_Apex` (600g) | `1.9667 +/- 0.0306` | `+1.089` (`0.1381`) | `+9.90` | **`83.07%`** |
| 7c | `Hakugin_V7_Apex1` | Pure RL gain over parent | vs. `Shion_V7_Elite` (600g) | `1.9617 +/- 0.0253` | `+1.517` (`0.0647`) | `+11.59` | **`83.07%`** |
| 7c-E | **`Ensemble3_V7_Apex1`** | `Hak:0.40 + Shi:0.30 + Kon:0.30` | vs. `V6_Apex` (600g) | **`1.9417 +/- 0.0283`** | **`+2.064`** (**`0.01952`**) | **`+18.19`** | — |
| 7d | `Hakugin_V7_Apex2` (neg.) | Iter2 (40k SP) + strong AWR | vs. `V7_Apex1` (600g) | `2.0450 +/- 0.0219` | `-2.050` (`0.9798`) | `-13.61` | `82.97%` |
| 7e | `Oracle_V7_Boost1` (OOS) | 2-fold OOS (52k cum. SP) | 90g cert vs. `V7_Apex1 x 2` | **`1.8778`** (Oracle) | — | **`+20.59`** | Deal-in `7.1%` |
| 7f | `Hakugin_V7_Soup3_BNRecal` | 0-CU FP64 Soup + 300g BN recalib | vs. `V6_Apex` (600g) | **`1.9633 +/- 0.0288`** | `+1.273` (`0.1015`) | **`+11.55`** | `83.05%` |
| 7g | `Hakugin_V7_Boost1b` | Gradient-balanced + Ridge CV + EMA | vs. `V6_Apex` (600g / 1,800g) | `1.9517` (`p=0.0453`) / `1.9828 +/- 0.0172` | `+1.693` / `+1.001` | `+14.65` / `+5.30` | `83.06%` |
| 7g-E | **`Ensemble3_V7_Final`** | `Boost1b:0.40 + Shi:0.30 + Kon:0.30` | vs. `V6_Apex` (**1,800g**) | **`1.9689 +/- 0.0171`** | **`+1.822`** (**`0.03423`**) | **`+9.86 +/- 5.27`** (`p=0.03069`) | Deal-in `13.3%` |
| 7h | `Hakugin_V7_PIMC16` (neg.) | `BeliefNet` (M=4) + 0-ply PIMC (K=16) | vs. `Boost1b` / `V6_Apex` (600g) | `1.9983` / `2.0133` | — | `-0.45` / `-3.64` | Prop. 3 cap |
| 7i | `Hakugin_V7_CCPPO` | 19.2k on-policy CC-PPO + Nash League | vs. `V6_Apex` (**1,800g**) | `1.9861 +/- 0.0189` | `+0.735` | `+4.49 +/- 5.85` | Dir2 `2.0156` |
| 8a | `Hakugin_V8_Stage1` | **24.8M 27-tile Equivariant** (`v8-sanma`, $\gamma=1.0$) | Pure 2-Epoch SL (no elite/RL) | — | — | — | **`83.24%`** (`ce=0.4302`) |
| 8b | `Hakugin_V8_Elite` | `V8_Stage1` + 112 elites (pure SL, 0 RL) | vs. `V6_Apex` (600g, isolated) | **`1.9567 +/- 0.0292`** | `+1.486` (`0.0687`) | **`+14.30 +/- 9.03`** | **`83.36%`** (Pon `93.0%`) |
| 8b-E | **`Ensemble3_V8_Elite`** | `Hak:0.40 + Shi:0.30 + Kon:0.30` (**pure SL, 0 RL!**) | vs. `Ensemble3_V7_Final` (600g, isolated) | **`1.9817 +/- 0.0297`** | `+0.618` (`0.2683`) | **`+6.49 +/- 9.14`** | Riichi win **`57.5%`** |
| 8c | `Oracle_V8_Boost1` (OOS) | 2-fold OOS V8 Wall-Masked Oracle | 90g cert vs. `V8_Elite x 2` | **`1.8667`** (Oracle record) | — | **`+27.11`** | Avg `40,774` |
| 8d | `Hakugin_V8_Boost1b` | `v8-sanma` 24.8M Flagship Single | vs. `V6_Apex` (**1,800g**, isolated) | **`1.9839 +/- 0.0174`** | `+0.925` (`0.1776`) | **`+4.64 +/- 5.37`** | `83.19%` (Pon `93.3%`) |
| 8d-E | **`Ensemble3_V8_Final`** | **`V8_Boost1b:0.40 + Shi:0.30 + Kon:0.30`** | vs. **`Ensemble3_V7_Final`** (**1,800g**, isolated) | **`1.9817 +/- 0.0162`** | **`+1.134`** (`0.1283`) | **`+5.83 +/- 4.98`** (`p=0.1210`) | Deal-in **`13.2%`** |
| 8d-E | **`Ensemble3_V8_Final`** | Same V8 Champion | vs. `V6_Apex` (**1,800g**, isolated) | `1.9944 +/- 0.0180` | `+0.309` (`0.3787`) | `+1.57 +/- 5.54` | 1st `35.6%` (Dir1) |

In the headline `Ensemble3_V7_Apex1` vs. `Hakugin_V6_Apex` match (`2,783` hands), the V7 ensemble achieved `+116` vs. `-60` kyoku EV (`+176 pt/hand`), `28.9%` win rate (`9,269` avg. score), `13.5%` deal-in rate (`+15.4%` win-minus-deal-in), `56.2%` Riichi win rate, `21.5%` furo rate (`42.9%` furo win / `15.7%` furo deal-in), and `99.1%` (`108/109`) in-Riichi Kita extraction—an estimated **`+19.74 pt/g`** jump over the identically sized pure-SL `Ensemble3_V7_Elite` (`2.0017`, `-1.55 pt/g`) and roughly `+32–33 pt/g` above `M14b`.

### 7.2 Statistical Power Analysis for Sanma Arenas

An essential methodological lesson from our evaluation log is **arena power discipline**:

- In a 3-seat symmetric bidirectional match of $S$ paired seeds ($6S$ total games), empirical paired per-seed rank standard error scales as $\mathrm{SE}(r) \approx 0.29 / \sqrt{S}$:
  - At $S = 100$ (**600 games**): $\mathrm{SE} \approx 0.028\text{--}0.030$. Achieving 80% statistical power at one-sided $\alpha = 0.05$ ($z_{0.95} + z_{0.80} = 1.645 + 0.842 = 2.487$) requires a true rank edge of $\Delta r \ge 0.070\text{--}0.075$ (`~20–22 pt/g`). Consequently, 600-game matches are suitable as **fast screening gates** (~2–4 min on L4) but underpowered for detecting `5–10 pt/g` iterative RL improvements.
  - At $S = 300$ (**1,800 games**): $\mathrm{SE} \approx 0.016\text{--}0.017$ (a $\sqrt{3}$ reduction), lowering the 80%-power detectable edge to $\Delta r \approx 0.041$ (`~12 pt/g`), and enabling $p < 0.05$ detection for `>= +9 pt/g` upgrades.
- Furthermore, discrete rank $r \in \{1, 2, 3\}$ discards continuous score margins and asymmetric `[+255, 0, -315]` third-place risk. Reporting **paired per-seed SE and Z-scores for Ouza pt/game** alongside symmetric rank (`a100_kit/11_v7_ensemble_arena.py`) increases sensitivity to genuine tactical improvements.

### 7.3 Cumulative Single-GPU Compute Budget

All V7 training and 52,000 cumulative self-play games (`Iter1` 15,000 + `Iter2` 25,000 + `Boost1` 12,000) were executed on a single Google Colab Pro NVIDIA L4 (`2.33 CU/h`):

| Stage | Artifact | Scale | Wall Time (L4) | Approx. Compute Units |
| :--- | :--- | :--- | :---: | :---: |
| V7 Stage 1 | `Hakugin_V7_Stage1` (20M) | 88,949g x 2 ep (~64M pos) | `346.2 min` | `~13.4 CU` |
| V7 Stage 2 (all 7 styles) | 7x `*-v7-elite-best.pth` | 36.5k elite games | `~88 min` | `~3.4 CU` |
| V7 Iter 1 SP + Oracle | `v7_sp_iter1_15000.tar` + `Oracle_V7_Iter1` | 15,000g + 20M Oracle | `83.6 min` | `~3.2 CU` |
| V7 Iter 1 Distill (all 7 styles) | 7x `*-v7-apex1-best.pth` | 7 models x 51ch | `~270 min` | `~10.5 CU` |
| V7 Iter 2 SP + Oracle | `v7_sp_iter2_25000.tar` + `Oracle_V7_Iter2` | 25,000g + 20M Oracle | `130.1 min` | `~5.0 CU` |
| V7 Boost1 SP + 2-Fold Oracle | `v7_boost_sp_iter1_12000.tar` + `Fold0/1` | 12,000g Ens3 + 2x OOS Oracle | `130.0 min` | `~5.0 CU` |

---

## 8. V7 Complete Empirical Synthesis and the V8 Native-Sanma Breakthrough

### 8.1 Completed V7 Ablations: Model Soup, Belief-PIMC (Proposition 3), and CC-PPO

Executing all remaining V7 paradigms on the same `v6-turbo` 780ch encoder exposed a consistent architectural ceiling around `+5 to +10 pt/g` (1,800-game scale) above `Hakugin_V6_Apex`, while yielding three major empirical findings:

1. **Zero-CU Model Soup (`hakugin-v7-soup3-bnrecal.pth`)**: Averaging `hakugin:0.40 + shion:0.30 + konpeki:0.30` in FP64 (`rel L2 = 2.27% / 3.08%`) plus 300-game 1-pass BatchNorm recalibration (`27.6 s`) reached **`1.9633 +/- 0.0288` (`+11.55 +/- 8.78 pt/g`)** vs. `V6_Apex` and `1.9767` (`+7.10 pt/g`) vs. `Hakugin_V7_Apex1` at `1x` inference cost and `0` training CU.
2. **Gradient-Balanced `Boost1b` and `Ensemble3_V7_Final` (1,800g Verification)**: Repairing the C1–C5 gradient hijacking (`ce_call` previously consuming `84%` of $\|\nabla_Q\|^2$) and warm-starting the Proposition 2 blind-value control variate via FP64 Ridge (`E[C] = +0.00047`, variance reduction up to `11.1%`) lifted single-model `Hakugin_V7_Boost1b` to **`1.9517 +/- 0.0286` (`p = 0.0453`, `+14.65 pt/g`)** on 600 games and **`1.9828 +/- 0.0172` (`+5.30 pt/g`)** on 1,800 games vs. `V6_Apex`. Combining `Boost1b:0.40 + Shion_Apex1:0.30 + Konpeki_Apex1:0.30` established the V7 ceiling **`Ensemble3_V7_Final`**: **`1.9689 +/- 0.0171` (`Z = +1.822`, one-sided `p = 0.03423`, `+9.86 +/- 5.27 pt/g`, `p = 0.03069`)** over 1,800 games vs. `V6_Apex` (`13.3%` overall deal-in, `13.8%` furo deal-in, `+15.5%` win-minus-deal-in).
3. **Proposition 3 (0-Ply Belief-PIMC Amortization Equivalence)**: We trained `belief-v7-boost1-best.pth` (`M = 4` Mixture-of-Bernoullis correlated wait head on `HybridBrain`, `21.5 min` on L4) achieving unseen `Val_Elite` **`TenpaiAcc = 92.9%` (`F1 = 79.3%`)**, **`ShantenMAE = 0.53`**, **`WaitHit@3 = 47.8%`**, **`WaitHit@5 = 65.3%`**, and **`TehaiAcc = 66.5%`**. However, pairing it with the 2-fold wall-masked Oracle for 0-ply PIMC search (`16_v7_pimc_search_arena.py`, 100% blind) scored `2.0250` (`-9.15 pt/g`, `K = 1` soft belief) and `1.9983` (`-0.45 pt/g`, `K = 16` PIMC) vs. `Boost1b` (`2.0133` vs. `V6_Apex`). This empirically validates **Proposition 3**: because Bayes-consistent advantage distillation (`Boost1b`) already amortizes $\mathbb{E}_{h \sim p^*(\cdot \mid s)}[Q_{\text{or}}(s, h, a)]$ over the *exact* posterior $p^*$, 0-ply PIMC re-integrating the same $Q_{\text{or}}$ over an approximate belief $\hat{p}_\psi(h \mid s)$ with finite $K$ is upper-bounded by the amortized blind network (minus belief and Monte Carlo error). While 0-ply PIMC cannot surpass `Boost1b` in strength, `belief-v7-boost1` remains a valuable threat-visualization asset for post-game review.
4. **Centralized-Critic PPO + Anti-Gyofu-no-Ri Nash League (`17_v7_ccppo_nash_league.py`)**: Across 16 rounds x 1,200 fresh on-policy games (`19,200` games, `159.3 min`, `CC_VarRed = +16.2% to +18.3%`, `KL_ref = 0.0072`), `Hakugin_V7_CCPPO` achieved `1.9861 +/- 0.0189` (`+4.49 pt/g`) over 1,800 games vs. `V6_Apex` with noticeably stronger Direction 2 anti-gyofu-no-ri stability (`D2_opp = 2.0156` vs. `Boost1b`'s `2.0011`), confirming that on-policy centralized-critic training improves multi-agent robustness even when KL regularization caps policy drift.

### 8.2 Breaking the Ceiling: `Hakugin_V8` (`v8-sanma` + 27-Tile Exact `p <-> s`-Equivariant Architecture)

Every V7 paradigm remained constrained by the same Yonma-inherited `v6-turbo` observation bottlenecks: complete blindness to `nukidoras_owned[0..3]` (`2.550/hand`, `94.58%` of hands), blindness to live `at_ippatsu` and Kita-induced Ippatsu cancellation (`7.12%` of hands), Bug #31 corrupting `SPCalculator` on `100%` of Pon decisions (`8.11%` of game), Bug #30 overwriting ch `659`, `2m..8m` padding polluting `20.6%` of 1D convolutions across `9m|1p`/`9p|1s`/`9s|E` boundaries, and $\gamma = 0.96$ distorting fast Pon hands vs. longer Menzen Mangan hands.

`Hakugin_V8` eliminates all of these structurally while keeping the exact `(780, 34)` tensor footprint:

1. **`v8-sanma` Rust Encoder (`tools/apply_v8_patch.py`)**: Fixes Bugs #30 (ch `727` symmetric tie-marking), #31 (Pon `tsumos_left + 1` and endgame `tiles_left >= 1`), and #33 (`encode_ev` 40k), and reclaims **11 dead Yonma-only channels** into **100% `p <-> s`-invariant native Sanma tactical features**:
   - `ch 4` (`5mr` hand) $\to$ `is_west_round` (`bakaze >= W`)
   - `ch 16` (4th rank) $\to$ `is_all_last`
   - `ch 20` (4th kyoku) $\to$ `at_rinshan`
   - `ch 30` (`5mr` dora) $\to$ `at_ippatsu`
   - `ch 529, 536, 543` (`5mr` river) $\to$ `nukidoras_owned[0..3] / 4.0`
   - `ch 624, 627, 649, 650` (dead 4th-seat riichi / chi) $\to$ `self_has_kita`, `any_opp_kita >= 2`, `opp1_has_kita`, `opp2_has_kita`
2. **`EquivariantSanmaBrain` + `EquivariantDQN` (`mortal/model_v8.py`, `24.80M` params)**:
   - Operates strictly on the **27 real Sanma tiles** (`9` Pinzu, `9` Souzu, `9` Honors/Terminals `1m, 9m, E..C`), eliminating `2m..8m` completely.
   - Pinzu and Souzu share identical `Conv1d(k=3, pad=1)` weights, BatchNorm statistics, and per-tile discard/red-5 heads with canonicalized self-suit/other-suit channel views (zero cross-suit boundary leakage); Honors use `Conv1d(k=1)` with symmetrized `(p+s)/2` and `|p-s|` channel pairs; 6 `TileTransformerBlock27` layers attend globally over 27 tokens.
   - Achieves **exact architectural `p <-> s` equivariance at `1x` inference cost** (verified on GPU: $\max |Q(\mathrm{swap}(s)) - \mathrm{swap}(Q(s))| = 2.42 \times 10^{-8}$ in FP32, $1.81 \times 10^{-5}$ under TF32).
3. **Undiscounted Telescoping GRP ($\gamma = 1.0$) & Immediate Pre-RL Breakthrough**:
   - **Stage 1 (`hakugin-v8-stage1-best.pth`, `353.5 min` on L4)**: Reached **`83.24%`** unseen `Val_Elite` accuracy (`ce = 0.4302`, `val = 0.3253`, Pon `92.9%`) from pure Stage 1 SL alone—already surpassing the completed V7 `Soup3` (`83.05%`).
   - **Stage 2 (`hakugin-v8-elite-best.pth`, `83.36%`, Pon `93.0%`; `shion-v8-elite`, `85.20%`; `konpeki-v8-elite`, `84.48%`)**: In isolated 600-game cross-generation testing **with zero Oracle or self-play RL**, single-model `Hakugin_V8_Elite` defeated `Hakugin_V6_Apex` by **`1.9567 +/- 0.0292` (`+14.30 +/- 9.03 pt/g`, kyoku EV `+164` vs. `-83`, win `30.2%`, deal-in `13.8%`, furo win `45.2%` vs. `42.4%`, in-Riichi Kita `100.0%` [92/92])**. Even more remarkably, pure-SL `Ensemble3_V8_Elite` already edged out the full-RL V7 champion `Ensemble3_V7_Final` (`1.9817 +/- 0.0297`, `+6.49 pt/g`, kyoku EV `+71` vs. `-39`, Riichi win **`57.5%`** vs. `54.8%`).
   - **Stage 3 V8 God-Oracle & Official 1,800-Game Championships (`a100_kit/20_v8_oracle_and_boost.py`)**: Generating 12,000 low-noise `Ensemble3_V8_Elite` self-play games and training a strict 2-fold OOS V8 Wall-Masked Oracle (`oracle-v8-boost1-fold0/1-best.pth`) set an all-time Oracle certification record of **`1.8667`** (1st `34.4%` / 2nd `44.4%` / 3rd `21.1%`, **`+27.11 pt/g`**, avg score **`40,774`**) over 90 games against `Hakugin_V8_Elite x 2`. Distilling `Hakugin_V8_Boost1b` (`Val_Elite 83.19%`, Pon **`93.3%`**) and forming **`Ensemble3_V8_Final`** (`hakugin-v8-boost1b:0.40 + shion-v8-elite:0.30 + konpeki-v8-elite:0.30`) produced the following official 1,800-game isolated cross-generation championships:
     - **`Ensemble3_V8_Final` vs. `Ensemble3_V7_Final` (1,800g, 8,257 hands)**: Symmetric rank **`1.9817 +/- 0.0162`** (`Z = +1.134`, `p = 0.1283`), Ouza **`+5.83 +/- 4.98 pt/g`** (`Z = +1.170`, `p = 0.1210`), winning **both directions** (Dir1 `1.9811 / -13.97pt / 35,676`; Dir2 `V7 = 2.0178 / -25.63pt / 34,369`). Per-hand stats: kyoku EV **`+72` vs. `-38` (`+110/hand`)**, win **`28.8%` (`9,074`)** vs. `28.3%` (`9,006`), deal-in **`13.2%`** vs. `13.9%` (**`-0.7%`**, best ever recorded), win-minus-deal-in **`+15.6%`** vs. `+14.4%`, Riichi win **`56.4%`** vs. `53.2%` (**`+3.2%`**), furo deal-in `14.5%`, Kita `98.9%` (`98.3%` in Riichi, `341/347`), `0` 50-pt bugs.
     - **`Hakugin_V8_Boost1b` (Single 24.8M) vs. `Hakugin_V6_Apex` (1,800g, 8,253 hands)**: Symmetric rank **`1.9839 +/- 0.0174`** (`+4.64 +/- 5.37 pt/g`), Dir1 `1.9578` (1st `35.3%`, `35,509`) / Dir2 `V6 = 1.9900` (`35,103`), kyoku EV `+55` vs. `-30`, win `29.1%` vs. `28.4%`, deal-in `13.9%` vs. `14.2%`.
     - **`Ensemble3_V8_Final` vs. `Hakugin_V6_Apex` (1,800g, 8,233 hands)**: Symmetric rank `1.9944 +/- 0.0180` (`+1.57 +/- 5.54 pt/g`), Dir1 `1.9844` (1st `35.6%`, `35,345`) / Dir2 `V6 = 1.9956` (`34,429`), kyoku EV `+37` vs. `-20`.

### 8.3 V8.5 Frontier Ablations: Five Honest Scientific Findings

To test whether auxiliary belief heads, distributional tails, full-ensemble boosting, 2-ply lookahead distillation, or exact endgame DP overlays could push beyond `Ensemble3_V8_Final`, we executed five controlled V8.5 ablations (all 600g bidirectional; 3-head V8.5 exact FP32 equivariance verified at `dQ = 1.19e-06`, `dQR32 = 1.49e-07`, `dBelief27 = 6.71e-08`):

| V8.5 Ablation | Card (600g Bidirectional) | Sym Rank (`+/- SE`) | Ouza Diff (pt/g) | Key Scientific Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **KataGo Belief Aux + 32-Quantile QR-DQN** (`hakugin-v85-katagoqr`) | vs. `V8_Boost1b` (solo) / `Ens4` vs. `Ens3_V8_Final` | `2.0200 +/- 0.0287` / `2.0050 +/- 0.0173` | `-6.24` / `-2.40` | New best **Belief Loss `3.191`** (`TenpaiAcc 92.3%`, `ShantenMAE 0.52`, beating V7 `3.26`); solo kyoku EV **`+87` vs. `-45`** (`9,537` avg win, `12.5%` furo deal-in), but higher 3rd-place variance (`35.3%` vs. `29.3%`, Riichi `27.5%`). |
| **FullBoost Ensemble Diversity** (`shion/konpeki-v8-boost1b`) | `Ens3_V8_FullBoost` vs. `Ens3_V8_Final` | `2.0067 +/- 0.0239` | `-1.93` (tie) | Self-anchored `shion-v8-boost1b` (`83.10%`, Pon `93.3%`) & `konpeki-v8-boost1b` (`83.05%`, Pon `93.2%`) slightly tighten defense (`13.6%`), but distilling all 3 members against the same Oracle homogenizes predictions (**Ensemble Diversity Law**). |
| **Synthetic IID-World 2-Ply DPO** (`23_v85_2ply_search_distill.py`) | vs. `V8_Boost1b` | `2.0200 +/- 0.0295` | `-5.51` | Discovered **IID-World Tenpai Collapse**: independent per-tile sampling of 13 hidden opponent tiles yields `<1%` Tenpai even after Riichi -> rollouts hallucinate safety -> deal-in jumps `14.5% -> 16.8%` (`+2.3%`), furo deal-in `17.9%` (`+3.4%`). |
| **Real-Hand Counterfactual 2-Ply ExIt** (`24_v85_realhand_2ply_exit.py`) | vs. `V8_Boost1b` (20k real-hand positions) | `2.0283 +/- 0.0290` | `-8.99` | Eliminated IID Tenpai Collapse (`3,372` real immediate Rons caught; all-time high Pon acc **`93.5%`**, deal-in recovered `16.8% -> 14.8%`, avg deal-in `9,067 -> 8,779`), but `max_a Q_or` Jensen optimism lifted Riichi rate to `28.2%` vs. `26.4%`. |
| **Exact 5-Kyoku Sanma Endgame DP + Unbiased V8 Oracle AIVAT** (`tools/endgame_dp_sanma.py`) | `V8_DP` vs. `V8_Raw` (600g, `1,187` checks, `50` overrides) | Raw `-2.33 +/- 2.08 pt/g` | **AIVAT `-1.11 +/- 2.10 pt/g`** (`Z = -0.53`) | Solves `S2..W3` (`106x106` simplex) in `1.50s` (`32.1 us/query`, 5/5 tests); AIVAT (Burch et al., 2018, $\beta_{\text{draw}} = +0.17$) confirms V8's 11 native Sanma channels already internalize endgame score boundaries better than hand-blind Riichi overrides. |

These five negative/diagnostic ablations establish two concrete recommendations for future Sanma RL work: (1) true multi-ply lookahead requires **correlated hand-level generative world models** (preserving Tenpai coherence, avoiding IID collapse) paired with **expected/on-policy opponent replies** (avoiding `max_a Q_or` Jensen optimism); and (2) ensemble strength benefits from preserving heterogeneous training objectives (`Oracle-distilled Hakugin` + `pure-SL Shion/Konpeki`) rather than distilling all ensemble members toward a single teacher.

---

## References

- Brown, N., Bakhtin, A., Lerer, A., & Gong, Q. (2020). Combining Deep Reinforcement Learning and Search for Imperfect-Information Games (ReBeL). *NeurIPS 2020*.
- Burch, N., Schmid, M., Moravcik, M., Morill, D., & Bowling, M. (2018). AIVAT: A New Variance Reduction Technique for Agent Evaluation in Imperfect Information Games. *AAAI 2018*.
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/Debiased Machine Learning for Treatment and Structural Parameters. *The Econometrics Journal*, 21(1), C1–C68.
- Equim-chan. *Mortal: Deep Reinforcement Learning AI for 4-Player Riichi Mahjong*. GitHub: `Equim-chan/Mortal`.
- Frank, I., & Basin, D. (1998). Search in Games with Incomplete Information: A Case Study Using Bridge Card Play. *Artificial Intelligence*, 100(1–2), 87–123.
- Furlanello, T., Lipton, Z. C., Tschannen, M., Itti, L., & Anandkumar, A. (2018). Born-Again Neural Networks. *ICML 2018*.
- Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). Conservative Q-Learning for Offline Reinforcement Learning. *NeurIPS 2020*.
- Li, J., Koyamada, S., Ye, Q., Liu, G., Wang, C., Yang, R., Zhao, L., Qin, T., Liu, T.-Y., & Hon, H.-W. (2020). Suphx: Mastering Mahjong with Deep Reinforcement Learning. *arXiv:2003.13590*.
- Long, J. R., Sturtevant, N. R., Buro, M., & Furtak, T. (2010). Understanding the Success of Perfect Information Monte Carlo Sampling in Game Tree Search. *AAAI 2010*.
- Mateces. *mortal-sanma: 3-Player Riichi Mahjong Port of Mortal*. GitHub: `Mateces/mortal-sanma`.
- Peng, X. B., Kumar, A., Zhang, G., & Levine, S. (2019). Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning. *arXiv:1910.00177*.
- Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Gontijo-Lopes, R., Morcos, A. S., Namkoong, H., Farhadi, A., Carmon, Y., Kornblith, S., & Schmidt, L. (2022). Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time. *ICML 2022*.
