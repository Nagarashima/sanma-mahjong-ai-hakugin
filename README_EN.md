# Hakugin (`sanma-mahjong-ai-hakugin`)

**English** | [日本語](README.md)

Open-source 3-player Riichi Mahjong (Sanma: North Nukidora, 35,000 starting score, 40,000 West-round sudden death, compliant with Mahjong Soul ranked and Tenhou Sanma Houou rules) AI engine, **24.8M 27-tile exact `p <-> s`-equivariant architecture (`EquivariantSanmaBrain`, V8)** & 20M `HybridBrain` (V7), log conversion scripts, local post-game review tools, unit tests, and academic technical report.

Built through full source-code auditing and 30,000-game real-log verification on top of [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma) (the Sanma port of [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal)), this repository delivers **34 fixed Sanma-specific engine/rule bugs** (#1–#34), **11 reclaimed native Sanma observation channels** (West round, All-Last, Rinshan, Ippatsu, per-player Kita counts & opponent multi-Kita danger), **4 Mahjong Soul ranked rules**, **5.5x faster Rust dataset loading**, a **27-case verification suite**, an **academic technical report**, and **from-scratch trained multi-style model weights**.

> **Fair-Play Notice**
> The code and model weights in this repository are strictly intended for **post-game review, study, research, and AI-vs-AI experimentation**. Real-time assistance or automated play on Mahjong Soul, Tenhou, or any other online mahjong platform is strictly prohibited.

---

## 7-Color Traditional Japanese Model Pantheon

All released checkpoints are trained **from scratch** by the repository author with distinct elite cohorts and payoff objectives:

| Series | Kanji | Playstyle & Objective | Payoff (`[1st, 2nd, 3rd]` / raw score weight) |
| :--- | :---: | :--- | :---: |
| `Hakugin` | 白銀 | Balanced flagship (Ouza-optimal, uniform sample weight `w = 1.0`) | `[+2.55, 0.00, -3.15]` / `0.010` |
| `Konpeki` | 紺碧 | Iron-wall defense, ultra-low deal-in, extreme 3rd-place avoidance | `[+2.10, +0.45, -3.55]` / `0.008` |
| `Shinryoku` | 新緑 | Speed & active calling (high-furo hand progression) | `[+2.55, 0.00, -3.15]` / `0.010` |
| `Kohaku` | 琥珀 | Menzen / preemptive riichi (low-furo, high-riichi) | `[+2.55, 0.00, -3.15]` / `0.012` |
| `Shion` | 紫苑 | Heavyweight big-hand (3.5x raw score weight) | `[+2.20, 0.00, -2.60]` / `0.035` |
| `Shikkoku` | 漆黒 | Unorthodox tactician (low-riichi, damaten, tricky calls) | `[+2.45, +0.15, -3.20]` / `0.012` |
| `Guren` | 紅蓮 | 1st-place killer (top-heavy payoff) | `[+3.80, -0.70, -3.10]` / `0.015` |

---

## Repository Structure

1. **`libriichi/` & `mortal/` (AGPL-3.0-or-later)**
   - **34 fixed Sanma engine bugs (#1–#34) + 11 reclaimed native Sanma channels (`v8-sanma`)**: `1m -> 9m` dora wrap, removing nonexistent `2m..8m` (28 tiles) & `5mr` from `SPCalculator` and switching remaining-draw division from `/4` to `/3`, fixing Pon `tsumos_left + 1` and endgame `tiles_left >= 1` (#31), symmetric `max_required_tiles` in dedicated ch `727` (#30), `encode_ev` 40k range (#33), fixing `1m`/`9m` 4-copy shanten underestimation via `JIHAI_TABLE`, fixing `enable_quick_eval` forced tsumogiri on post-riichi North draws (`0.9% -> 98.5%+`), opponent/menzen nukidora dora accounting, removing nonexistent 3-way riichi ryukyoku, 200-pt honba (eliminating 50-pt rounding errors), nukidora ron & 5+ kan/nukidora handling, kan-dora reveal timing on immediate post-kan nukidora, zero-sum pao tsumo settlement, turn-1 daiminkan chiihou/kyuushu cancellation, excluding 4-in-hand empty tanki waits from formal tenpai, and fixing `rule_based_agari_slow` West-round (`W1/W2` non-oya >=40k and `W3` unconditional end, #32) and Ron max-uradora winning-tile accounting (#34). Eleven dead Yonma-only channels are reclaimed into strictly `p <-> s`-invariant Sanma tactical features (`is_west_round`, `is_all_last`, `at_rinshan`, `at_ippatsu`, `nukidoras_owned[0..3]`, and opponent Kita threat flags).
   - **4 Mahjong Soul ranked rules**: Kokushi chankan on closed kan (`Ankan`), 4 double yakuman hands (13-wait Kokushi, pure Chuuren, single-wait Suuankou, Daisuushii), partial pao for multi-yakuman, and Tenhou/Chiihou multi-yakuman with best winning-tile selection.
   - **Performance (`v5.2-fast` / `v6-turbo` / `v8-sanma`)**: `py.allow_threads` GIL release, Rayon-parallel bit-exact FP16 observation packing (`take_obs_f16_u16` / `take_invisible_obs_f16_u16`), `O(N)` suffix-sum `SPCalculator`, and `SHANTEN_THRES = 2` (5.5x faster loading on 8 vCPU: `36.87s -> 6.67s`, `8,147 pos/s`).
   - **24.8M `EquivariantSanmaBrain` (`mortal/model_v8.py`, V8) + 20M `HybridBrain` (`mortal/model.py`, V7)**: V8 structurally eliminates nonexistent `2m..8m` and operates strictly on the 27 real Sanma tiles with shared Pinzu/Souzu weights, achieving exact `p <-> s` equivariance at `1x` inference cost (`max_diff = 2.42e-08` in FP32; 3-head V8.5 `dQ = 1.19e-06`, `dQR32 = 1.49e-07`, `dBelief27 = 6.71e-08`). `build_model_from_ckpt()` auto-detects V8/V7/V6/V5 checkpoints seamlessly with FP32 `DQN` inference.
   - Detailed catalog: [docs/BUG_FIXES_AND_OPTIMIZATIONS.md](docs/BUG_FIXES_AND_OPTIMIZATIONS.md)
2. **`tools/` (MIT License)**
   - `rebuild_clean_sanma_mjai.py`: Direct Tenhou Sanma raw XML -> MJAI converter fixing 6 severe conversion bugs (65.6% shifted pons, 100% shifted South/West round winds & dealers, 100% lost kan-doras, 74.1% red-5 kakan misreads). Verified on 89,349 games (808,474 hands) with 0 errors and 100% `owari` score consistency. (No game logs or player-ID lists are distributed.)
   - `verify_libriichi_v5.py`: 27-test Python verification suite covering bugs #1–#34, rules R1–R4, 11 `v8-sanma` native channels, and bit-exact FP16 packing (**27/27 passed**).
   - `apply_v8_patch.py` / `apply_v6_patch.py`: Encoder specification patches (`v8-sanma` is applied by default in `libriichi/`).
   - `review_sanma.py`: One-command local MJAI post-game reviewer with multi-style side-by-side comparison, Q-ensemble mode, Double Ron / Ron-interrupted call handling, and interactive dark-theme HTML report export.
   - `sanma_tactical_bench.py`: 10-scenario Sanma tactical benchmark (`1m` dora wrap, riichi North draw, 40,000-pt West-round threshold, closed-kan Kokushi chankan, etc.).
   - `endgame_dp_sanma.py`: Exact 5-kyoku (`S2..W3`, `106x106` 1k-pt simplex) vectorized Sanma endgame DP tablebase solving final rank probabilities and Ouza EV in `1.50s` (`32.1 us/query`, NumPy-only, 5/5 tests passed).
3. **`docs/` (CC-BY-4.0)**
   - [docs/TECHNICAL_REPORT_HAKUGIN.md](docs/TECHNICAL_REPORT_HAKUGIN.md): Standalone academic technical report (34-bug audit, 83% SL glass ceiling & `Shion` soten shaping, formal RL failure taxonomy & Propositions 1–3, gradient hijacking analysis, exact `p <-> s` TTA negative result, V8 27-tile equivariant breakthrough, V8.5 5-ablation archive, and statistical power analysis).
   - [docs/BUG_FIXES_AND_OPTIMIZATIONS.md](docs/BUG_FIXES_AND_OPTIMIZATIONS.md)
   - [docs/POSTMORTEM_SANMA_RL.md](docs/POSTMORTEM_SANMA_RL.md) (Japanese detailed RL postmortem through V7, V8 1,800-game championships, and V8.5 ablations).

---

## Key Evaluation Results (Symmetric Bidirectional Matches)

All arena evaluations use paired seeds, 3-seat rotation, and bidirectional matchups (`[A x 1 vs B x 2]` + `[B x 1 vs A x 2]`). Cross-generation matches (`v6` vs `v5.2`) run each model's native encoder inside isolated subprocess workers.

| Generation | Model | Architecture & Method | Head-to-Head Symmetric Rank | Unseen Elite Top-1 Acc |
| :--- | :--- | :--- | :---: | :---: |
| Gen 4b | `M14b_V5_UltraElite` | `v5.2` 10.7M ResNet (previous baseline) | Reference | `82.04%` (Pon `90.8%`) |
| Gen 5b | `Hakugin_V6_Elite` | `v6` 10.7M ResNet (88,949g + 112 elites SL) | vs `M14b` (600g): `1.9967` (`+0.85 pt/g`) | `82.30%` (Pon `92.2%`) |
| Gen 6 | `Hakugin_V6_Apex` | `v6` 10.7M + Wall-Masked Oracle Advantage RL | vs `M14b` (600g): `1.9483` (`p = 0.0466`, `+14.58 pt/g`) | `82.36%` (Pon `92.1%`) |
| Gen 7a | `Hakugin_V7_Stage1` | `v6` 20.0M `HybridBrain` (2-Epoch SL base) | vs `V6_Apex` (600g): `1.9967` (`+0.42 pt/g`) | `82.94%` (Pon `92.8%`) |
| Gen 7b | `Hakugin_V7_Elite` | `v6` 20.0M `HybridBrain` (112 elites pure SL) | vs `V6_Apex` (600g): `1.9983` (`-1.01 pt/g`) | `83.01%` (peak `83.04%`) |
| Gen 7b+ | `Shion_V7_Elite` | `v6` 20.0M (45 elites + 3.5x soten pure SL) | vs `V6_Apex` (600g): `1.9850` (`+4.88 pt/g`) | `84.78%` (45-cohort) |
| Gen 7c | `Hakugin_V7_Apex1` | `v6` 20.0M + Iter 1 (15k SP) Oracle RL | vs `V6_Apex` (600g): `1.9667` (`+9.90 pt/g`) / vs `Shion`: `1.9617` (`+11.59 pt/g`) | **`83.07%`** |
| Gen 7c-E | `Ensemble3_V7_Apex1` | `hakugin:0.40 + shion:0.30 + konpeki:0.30` | vs `V6_Apex` (600g): **`1.9417`** (`Z = +2.064, p = 0.01952`, **`+18.19 pt/g`**) | — |
| Gen 7d | `Hakugin_V7_Soup3_BNRecal` | `v6` 0-CU FP64 Soup + BN recalib (`1x` cost) | vs `V6_Apex` (600g): `1.9633` (`+11.55 pt/g`) | `83.05%` |
| Gen 7e | `Hakugin_V7_Boost1b` | `v6` 20.0M Gradient-Balanced + Ridge CV + EMA | vs `V6_Apex` (600g / 1,800g): `1.9517` (`p=0.0453`) / `1.9828` (`+5.30 pt/g`) | `83.06%` |
| Gen 7e-E | **`Ensemble3_V7_Final`** | `Boost1b:0.40 + Shion:0.30 + Konpeki:0.30` | vs `V6_Apex` (**1,800g**): **`1.9689 +/- 0.0171`** (`Z=+1.822, p=0.03423`, **`+9.86 pt/g`**, `p=0.03069`) | Deal-in `13.3%` |
| Gen 8a | `Hakugin_V8_Stage1` | **`v8-sanma` 24.8M 27-tile Equivariant ($\gamma=1.0$)** pure SL | Surpasses V7 finished Soup3 accuracy before elite/RL | **`83.24%`** (`ce=0.4302`) |
| Gen 8b | `Hakugin_V8_Elite` | `v8-sanma` 24.8M + 112 elites (pure SL, 0 RL) | vs `V6_Apex` (600g, isolated): **`1.9567`** (**`+14.30 pt/g`**, kyoku EV `+164` vs `-83`, furo win `45.2%`) | **`83.36%`** (Pon `93.0%`) |
| Gen 8b-E | **`Ensemble3_V8_Elite`** | `v8-sanma` 3-style ensemble (**pure SL, 0 RL!**) | vs `Ensemble3_V7_Final` (600g, isolated): **`1.9817`** (**`+6.49 pt/g`**, Riichi win **`57.5%`**) | — |
| Gen 8c | `Hakugin_V8_Boost1b` | `v8-sanma` 24.8M Flagship Single (2-Fold V8 Oracle + Boost1b) | vs `V6_Apex` (**1,800g**, isolated): **`1.9839 +/- 0.0174`** (**`+4.64 pt/g`**, Dir1 `1.9578`, 1st `35.3%`) | `83.19%` (Pon **`93.3%`**) |
| Gen 8c-E | **`Ensemble3_V8_Final`** | **`V8_Boost1b:0.40 + V8_Shion:0.30 + V8_Konpeki:0.30`** | vs `Ensemble3_V7_Final` (**1,800g**, isolated): **`1.9817 +/- 0.0162`** (**`+5.83 pt/g`**, won both dirs; Riichi win `56.4%`) / vs `V6_Apex` (1,800g): `1.9944` (`+1.57 pt/g`) | Deal-in **`13.2%`** (best ever) |

Additional verified findings (see [docs/TECHNICAL_REPORT_HAKUGIN.md](docs/TECHNICAL_REPORT_HAKUGIN.md) for full statistical tables):
- **V8 2-Fold OOS Wall-Masked God-Oracle**: `oracle-v8-boost1-fold0/1-best.pth` certified at **`1.8667`** (`+27.11 pt/g`, avg score **`40,774`**, 1st `34.4%` / 2nd `44.4%` / 3rd `21.1%`) over 90 games against `Hakugin_V8_Elite x 2` (all-time Oracle record).
- **Honest Failure & Negative-Result Ablations (V7 & V8.5)**:
  - `Hakugin_V7_Apex2` (strong exponential AWR + weakened elite anchor) regressed vs `Apex1` (`2.0450 +/- 0.0219`, `Z = -2.050`, `-13.61 pt/g`). Bit-verified exact `p <-> s` TTA (`2.0200`, `-6.89 pt/g`) and 0-ply Belief-PIMC (`1.9983`, `-0.45 pt/g`, confirming Proposition 3 amortization bound) gave no gain and remain disabled by default.
  - **V8.5 KataGo-Style Belief Aux + 32-Quantile QR-DQN**: `belief-v85-best.pth` achieved a new best Belief Loss **`3.191`** (`TenpaiAcc 92.3%`, `ShantenMAE 0.52`), and solo `hakugin-v85-katagoqr` yielded `+87` vs `-45` kyoku EV (`+132/hand`) and `12.5%` furo deal-in, but higher 3rd-place variance led to `2.0200` (`-6.24 pt/g`) solo and `2.0050` (`-2.40 pt/g`, tie) in `Ensemble4_V85`.
  - **Ensemble Diversity Law (`Ensemble3_V8_FullBoost`)**: Distilling `shion-v8-boost1b` (`83.10%`) and `konpeki-v8-boost1b` (`83.05%`) against the same Oracle tied `Ensemble3_V8_Final` (`2.0067`, `-1.93 pt/g`), showing that pairing Oracle-boosted `Hakugin` with pure-SL `Shion` and `Konpeki` preserves optimal diversity.
  - **IID-World Tenpai Collapse & Real-Hand 2-Ply ExIt**: Independent per-tile hidden-hand sampling collapses opponent Tenpai probability to `<1%` even after Riichi, causing synthetic 2-ply DPO deal-in to jump `14.5% -> 16.8%` (`2.0200`). Counterfactual 2-ply ExIt on 20,000 real-hand positions caught `3,372` immediate Rons and restored deal-in to `14.8%` (all-time high Pon acc **`93.5%`**), but `max_a Q_or` Jensen optimism lifted Riichi rate to `28.2%` (`2.0283`, `-8.99 pt/g`).
  - **Endgame Exact DP (`tools/endgame_dp_sanma.py`) + Unbiased V8 God-Oracle AIVAT**: Over 600 games (`1,187` endgame Riichi checks, `50` overrides), hand-blind DP overrides scored Raw `-2.33 +/- 2.08 pt/g` / AIVAT `-1.11 +/- 2.10 pt/g` (`Z = -0.53`), confirming V8's 11 native Sanma channels already internalize endgame boundaries.

---

## Build & Quick Start

```bash
# 1. Build and install libriichi (v8-sanma applied by default)
pip install maturin numpy
cd libriichi
RUSTFLAGS="-C target-cpu=x86-64-v3" maturin build --release
pip install --force-reinstall target/wheels/libriichi-*.whl

# 2. Run 27-case Python verification suite & Rust unit tests
cd ..
python tools/verify_libriichi_v5.py
cargo test --no-default-features --manifest-path libriichi/Cargo.toml --lib algo::agari::test
cargo test --no-default-features --manifest-path libriichi/Cargo.toml --lib rankings::test

# 3. Review a local MJAI Sanma game log with the flagship V8 3-model ensemble
python tools/review_sanma.py --log game.json.gz --player 0 \
  --model HakuginV8=hakugin-v8-boost1b-best.pth \
  --model ShionV8=shion-v8-elite-best.pth \
  --model KonpekiV8=konpeki-v8-elite-best.pth \
  --ensemble --html report.html

# 4. Run the standalone 5-kyoku Sanma endgame exact DP tablebase self-test
python tools/endgame_dp_sanma.py
```

---

## Licenses & Credits

See [NOTICE.md](NOTICE.md) for complete license boundaries and AGPL-3.0 Section 5(a) modification notices.

| Component | License | Notes |
| :--- | :--- | :--- |
| `libriichi/`, `mortal/` | AGPL-3.0-or-later ([LICENSE](LICENSE)) | Derivative of [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal) & [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma) |
| `tools/` | MIT License ([tools/LICENSE-MIT](tools/LICENSE-MIT)) | Independently authored conversion, test, and review utilities |
| `docs/` | CC-BY-4.0 | Original bug catalog and RL postmortem |
| Trained Weights (Releases) | CC-BY-NC-SA 4.0 | Trained from scratch; free for personal study/review/research, no unauthorized commercial hosting |

### Author & Upstream Credits
- Author: Nagarashima ([`@Nagarashima-Daisley`](https://github.com/Nagarashima-Daisley) / note: `Daisley`)
- Upstream: [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal)
- Upstream: [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma)
