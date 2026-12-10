# Attribution, Modification Notice & License Boundaries

Repository: `sanma-mahjong-ai-hakugin` (Hakugin)

This repository builds upon open-source Riichi Mahjong AI software while adding Sanma (3-player Mahjong) bug fixes, Mahjong Soul ranked rule implementations, performance optimizations, standalone conversion/test tools, and technical documentation.

---

## 1. `libriichi/` and `mortal/` — AGPL-3.0-or-later

- Upstream origin: [Equim-chan/Mortal](https://github.com/Equim-chan/Mortal) (4-player Riichi Mahjong AI and `libriichi`)
- Sanma base fork: [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma) (3-player port of `Mortal`)
- License: **GNU Affero General Public License v3.0 or later** (full text in root `LICENSE`).
- Note on AGPL-3.0 Section 13: If you modify `libriichi/` or `mortal/` and operate it as a network service for external users, AGPL-3.0 requires offering the corresponding source code under AGPL-3.0.

### Notice of Modifications (AGPL-3.0 Section 5(a))
Modified in **2026-11 to 2026-12** by **Nagarashima (`Nagarashima-Daisley`)** to fix 34 Sanma engine bugs (#1–#34), reclaim 11 dead Yonma channels into strictly `p <-> s`-invariant native Sanma tactical features (`v8-sanma`), add 4 Mahjong Soul ranked rules, release the Python GIL in dataset loaders, add parallel FP16 observation packing, optimize `SPCalculator`, add the 24.8M 27-tile exact-equivariant `EquivariantSanmaBrain` (`mortal/model_v8.py`) and 20M `HybridBrain` (`mortal/model.py`), enforce FP32 `DQN` inference (`mortal/engine.py`), and update `mortal/mortal.py` for 3-player IDs and multi-generation (`V8`/`V7`/`V6`/`V5`) auto-detection. See `docs/BUG_FIXES_AND_OPTIMIZATIONS.md` for line-level details.

Note: `mortal/train.py` and `mortal/dataloader.py` are retained from upstream `Mateces/mortal-sanma` as legacy reference scripts (the upstream 7-tuple vs. 6-tuple unpack mismatch in `dataloader.py:195` / `train.py:389` is left untouched); Hakugin training uses standalone chunked FP16 pipelines rather than upstream `mortal/train.py`.

Modified files under `libriichi/` and `mortal/`:
- `libriichi/Cargo.toml`
- `libriichi/src/tile.rs`
- `libriichi/src/stat.rs`
- `libriichi/src/algo/agari.rs`
- `libriichi/src/algo/shanten.rs`
- `libriichi/src/algo/sp/calc.rs`
- `libriichi/src/algo/sp/state.rs`
- `libriichi/src/state/action.rs`
- `libriichi/src/state/agent_helper.rs`
- `libriichi/src/state/obs_repr.rs`
- `libriichi/src/state/player_state.rs`
- `libriichi/src/state/update.rs`
- `libriichi/src/agent/mortal.rs`
- `libriichi/src/arena/board.rs`
- `libriichi/src/arena/game.rs`
- `libriichi/src/arena/three_way.rs`
- `libriichi/src/dataset/gameplay.rs`
- `libriichi/src/dataset/grp.rs`
- `libriichi/src/dataset/invisible.rs`
- `mortal/engine.py`
- `mortal/model.py`
- `mortal/model_v8.py`
- `mortal/mortal.py`

---

## 2. `tools/` — MIT License

- Files: `tools/rebuild_clean_sanma_mjai.py`, `tools/verify_libriichi_v5.py`, `tools/apply_v8_patch.py`, `tools/apply_v6_patch.py`, `tools/review_sanma.py`, `tools/sanma_tactical_bench.py`, `tools/endgame_dp_sanma.py`
- Authored independently from scratch without copying third-party code.
- Licensed under the **MIT License** (see `tools/LICENSE-MIT`).

---

## 3. `docs/` — CC-BY-4.0

- Files: `docs/TECHNICAL_REPORT_HAKUGIN.md`, `docs/BUG_FIXES_AND_OPTIMIZATIONS.md`, `docs/POSTMORTEM_SANMA_RL.md`
- Licensed under **Creative Commons Attribution 4.0 International (CC-BY-4.0)**.

---

## 4. Trained Model Weights (GitHub Releases / Hugging Face) — CC-BY-NC-SA 4.0

- All published checkpoints (`Hakugin_V8_*`, `Shion_V8_*`, `Konpeki_V8_*`, `Hakugin_V85_*`, `Belief_V85`, `Hakugin_V7_*`, `Konpeki_V7_*`, `Shinryoku_V7_*`, `Kohaku_V7_*`, `Shion_V7_*`, `Shikkoku_V7_*`, `Guren_V7_*`, `Hakugin_V6_Apex`, `Hakugin_V6_Elite`, `Hakugin_V6_Stage1`, `M14b_V5_UltraElite`, `grp-40k-v5clean`, etc.) were trained **from scratch** by the repository author (**Nagarashima / `Nagarashima-Daisley`**) with no third-party pretrained weights.
- **Weight License**: Distributed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC-BY-NC-SA 4.0)**. Free for personal post-game review, study, non-commercial tools, and academic research; commercial hosting, paid analysis services, or paid redistribution require separate written permission from the author.
- **No third-party game logs, Tenhou XML archives, or personal player-ID lists are distributed in this repository.** Users wishing to train on Tenhou logs must obtain logs directly from official sources under Tenhou's terms of service.

---

## 5. Fair-Play Policy

This software and its model weights are intended strictly for **post-game review, study, research, and AI-vs-AI experimentation**. Do not use them for real-time assistance or automated play on Mahjong Soul, Tenhou, or any other online platform.
