#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Nagarashima (Nagarashima-Daisley)
"""Apply the Hakugin V8 Native-Sanma 780ch encoder patch to a libriichi source tree.

Upgrades `libriichi/src/` (from clean v5.2-fast base) to `v8-sanma`:
  1. All v6-turbo upgrades:
     - score cap 30,000 -> 40,000 (Sanma West-round scale)
     - kyoku progress /7 -> /8 (3-player East/South/West)
     - SHANTEN_THRES 3 -> 2 (5.5x faster 3-shanten loading)
  2. Bug #30 fixed (obs_repr.rs):
     - max_required_tiles written to dedicated slot ch 727 (self.idx + 68) instead of overwriting ch 659 (1m keep_shanten)
     - Marks ALL tied max-required tiles (100% exact p<->s symmetry!)
  3. Bug #31 fixed (agent_helper.rs):
     - !can_discard (Pon/Pass/Ron) tsumos_left adds +1 and handles endgame tiles_left = 1..2 cleanly
       (fixes 100% of Pon opportunities = 8.11% of game, eliminates endgame 123ch SP wipeout!)
  4. Bug #33 fixed (obs_repr.rs):
     - encode_ev high-res cap 30,000 -> 40,000
  5. 11 Dead Yonma-Only Channels Reclaimed -> 100% p<->s-Invariant Native Sanma Features (exact 780ch):
     - ch   4 (dead 5mr in hand)       -> is_west_round (bakaze >= W)
     - ch  16 (dead 4th rank)          -> is_all_last
     - ch  20 (dead 4th kyoku)         -> at_rinshan
     - ch  30 (dead dora 5mr)          -> at_ippatsu
     - ch 529, 536, 543 (dead kawa 5mr)-> nukidoras_owned[0..3] / 4.0 (self, shimocha, kamicha!)
     - ch 624 (dead riichi_decl[3])    -> nukidoras_owned[0] >= 1 (self has Kita)
     - ch 627 (dead riichi_acc[3])     -> opp1_kita >= 2 || opp2_kita >= 2 (multi-Kita danger)
     - ch 649, 650 (dead chi_mid/high) -> nukidoras_owned[1] >= 1, nukidoras_owned[2] >= 1

Note: `libriichi/` in this repository already has `v8-sanma` applied by default.
To build legacy V7/V6 (`v6-turbo`) or V5 (`v5.2-fast`) encoders, revert `v8-sanma` first:
  python tools/apply_v8_patch.py --revert            # restore v5.2-fast
  python tools/apply_v6_patch.py                     # switch to v6-turbo (for V7/V6 weights)
  python tools/apply_v6_patch.py --revert && python tools/apply_v8_patch.py  # back to v8-sanma

Usage:
  python tools/apply_v8_patch.py             # apply v8-sanma
  python tools/apply_v8_patch.py --revert    # revert v8-sanma -> v5.2-fast
"""
from __future__ import annotations

import argparse
from pathlib import Path

PATCHES: list[tuple[str, str, str, str]] = [
    # --- 1. v6-turbo upgrades ---
    (
        "v6_score_40k",
        "libriichi/src/state/obs_repr.rs",
        "let v = score.clamp(0, 30_000) as f32 / 30_000.;",
        "let v = score.clamp(0, 40_000) as f32 / 40_000.;",
    ),
    (
        "v6_kyoku_div8",
        "libriichi/src/state/obs_repr.rs",
        "let n = (state.bakaze.as_u8() - tu8!(E)).min(1) * 4 + state.kyoku;\n            IntegerEncoder::new(n as usize, 7)",
        "let n = (state.bakaze.as_u8() - tu8!(E)).min(2) * 3 + state.kyoku;\n            IntegerEncoder::new(n as usize, 8)",
    ),
    (
        "v6_shanten_thres2",
        "libriichi/src/algo/sp/calc.rs",
        "const SHANTEN_THRES: i8 = 3;",
        "const SHANTEN_THRES: i8 = 2;",
    ),
    # --- 2. Bug #33: encode_ev 30k -> 40k ---
    (
        "v8_bug33_ev40k",
        "libriichi/src/state/obs_repr.rs",
        "let v = value.clamp(0., 30_000.) / 30_000.;",
        "let v = value.clamp(0., 40_000.) / 40_000.;",
    ),
    # --- 3. Bug #30: max_required_tiles -> ch 727 (self.idx + 68) + symmetric tie marking ---
    (
        "v8_bug30_max_req_sym",
        "libriichi/src/state/obs_repr.rs",
        """                        let max_required_tiles_tid = max_ev_table
                            .iter()
                            .max_by(|l, r| l.cmp(r, CandidateColumn::NotShantenDown))
                            .unwrap()
                            .tile
                            .deaka()
                            .as_usize();
                        self.arr.assign(self.idx, max_required_tiles_tid, 1.);""",
        """                        let best_key = max_ev_table
                            .iter()
                            .map(|c| (!c.shanten_down, c.num_required_tiles))
                            .max()
                            .unwrap();
                        for c in &max_ev_table {
                            if (!c.shanten_down, c.num_required_tiles) == best_key {
                                self.arr.assign(self.idx + 2 * 34, c.tile.deaka().as_usize(), 1.);
                            }
                        }""",
    ),
    # --- 4. Bug #31: Pon/Pass/Ron tsumos_left (+1 & endgame tiles_left >= 1) ---
    (
        "v8_bug31_pon_tsumos",
        "libriichi/src/state/agent_helper.rs",
        """        ensure!(self.tiles_left >= 3, "need at least one more tsumo");

        let cur_shanten = self.real_time_shanten();
        ensure!(cur_shanten >= 0, "can't calculate an agari hand");

        let mut can_discard = self.last_cans.can_discard;
        let (tsumos_left, calc_haitei) = if can_discard {
            ((self.tiles_left / 3).min(17), self.tiles_left.is_multiple_of(3))
        } else {
            let target = self.rel(self.last_cans.target_actor) as u8;
            let tiles_left_at_next_tsumo = self.tiles_left.saturating_sub(3 - target);
            (
                (tiles_left_at_next_tsumo / 3).min(17),
                tiles_left_at_next_tsumo.is_multiple_of(3),
            )
        };""",
        """        ensure!(self.tiles_left >= 1, "need at least one more tsumo");

        let cur_shanten = self.real_time_shanten();
        ensure!(cur_shanten >= 0, "can't calculate an agari hand");

        let mut can_discard = self.last_cans.can_discard;
        let (tsumos_left, calc_haitei) = if can_discard {
            ((self.tiles_left / 3).min(17), self.tiles_left.is_multiple_of(3))
        } else {
            let target = self.rel(self.last_cans.target_actor) as u8;
            let dist = 3 - target;
            if self.tiles_left >= dist {
                let tiles_left_after = self.tiles_left - dist;
                (
                    (tiles_left_after / 3 + 1).min(17),
                    tiles_left_after.is_multiple_of(3),
                )
            } else {
                (0, false)
            }
        };""",
    ),
    # --- 5. Reclaim 11 dead Yonma channels -> Native Sanma Kita/Ippatsu/Rinshan/West/All-Last ---
    # 5a. ch 4 (dead 5mr in hand) -> is_west_round
    (
        "v8_ch4_west_round",
        "libriichi/src/state/obs_repr.rs",
        """        state
            .akas_in_hand
            .into_iter()
            .enumerate()
            .filter(|&(_, has_it)| has_it)
            .for_each(|(i, _)| self.arr.fill(self.idx + i, 1.));
        self.idx += 3;""",
        """        state
            .akas_in_hand
            .into_iter()
            .enumerate()
            .filter(|&(_, has_it)| has_it)
            .for_each(|(i, _)| self.arr.fill(self.idx + i, 1.));
        if state.bakaze.as_u8() >= tu8!(W) {
            self.arr.fill(self.idx, 1.);
        }
        self.idx += 3;""",
    ),
    # 5b. ch 16 (dead rank 3) -> is_all_last; ch 20 (dead kyoku 3) -> at_rinshan
    (
        "v8_ch16_all_last_ch20_rinshan",
        "libriichi/src/state/obs_repr.rs",
        """        let n = state.rank as usize;
        self.arr.fill(self.idx + n, 1.);
        self.idx += 4;

        let n = state.kyoku as usize;
        match self.version {
            // for v1, this was a mistake, it actually only uses 3 channels.
            1 => self.arr.fill_rows(self.idx, n, 1.),
            2 | 3 | 4 | 5 => self.arr.fill(self.idx + n, 1.),
            _ => unreachable!(),
        }
        self.idx += 4;""",
        """        let n = state.rank as usize;
        self.arr.fill(self.idx + n, 1.);
        if state.is_all_last {
            self.arr.fill(self.idx + 3, 1.);
        }
        self.idx += 4;

        let n = state.kyoku as usize;
        match self.version {
            // for v1, this was a mistake, it actually only uses 3 channels.
            1 => self.arr.fill_rows(self.idx, n, 1.),
            2 | 3 | 4 | 5 => self.arr.fill(self.idx + n, 1.),
            _ => unreachable!(),
        }
        if state.at_rinshan {
            self.arr.fill(self.idx + 3, 1.);
        }
        self.idx += 4;""",
    ),
    # 5c. ch 30 (dead dora_indicators 5mr) -> at_ippatsu
    (
        "v8_ch30_ippatsu",
        "libriichi/src/state/obs_repr.rs",
        """        self.encode_tile_set(state.dora_indicators);

        state.kawa[0]""",
        """        self.encode_tile_set(state.dora_indicators);
        if state.at_ippatsu {
            self.arr.fill(self.idx - 3, 1.);
        }

        state.kawa[0]""",
    ),
    # 5d. ch 529, 536, 543 (dead kawa_overview 5mr per player) -> nukidoras_owned[p] / 4.0
    (
        "v8_ch529_536_543_kita_counts",
        "libriichi/src/state/obs_repr.rs",
        """        for player_kawa_overview in &state.kawa_overview {
            self.encode_tile_set(player_kawa_overview.iter().copied());
        }""",
        """        for (p_idx, player_kawa_overview) in state.kawa_overview.iter().enumerate() {
            self.encode_tile_set(player_kawa_overview.iter().copied());
            let k_val = (state.nukidoras_owned[p_idx].min(4) as f32) / 4.;
            if k_val > 0. {
                self.arr.fill(self.idx - 3, k_val);
            }
        }""",
    ),
    # 5e. ch 624 (dead riichi_declared[3]) -> self has Kita; ch 627 (dead riichi_accepted[3]) -> any opp Kita >= 2
    (
        "v8_ch624_627_kita_alerts",
        "libriichi/src/state/obs_repr.rs",
        """        state.riichi_declared[1..]
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b)
            .for_each(|(i, _)| self.arr.fill(self.idx + i, 1.));
        self.idx += 3;
        state.riichi_accepted[1..]
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b)
            .for_each(|(i, _)| self.arr.fill(self.idx + i, 1.));
        self.idx += 3;""",
        """        state.riichi_declared[1..]
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b)
            .for_each(|(i, _)| self.arr.fill(self.idx + i, 1.));
        if state.nukidoras_owned[0] >= 1 {
            self.arr.fill(self.idx + 2, 1.);
        }
        self.idx += 3;
        state.riichi_accepted[1..]
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b)
            .for_each(|(i, _)| self.arr.fill(self.idx + i, 1.));
        if state.nukidoras_owned[1] >= 2 || state.nukidoras_owned[2] >= 2 {
            self.arr.fill(self.idx + 2, 1.);
        }
        self.idx += 3;""",
    ),
    # 5f. ch 649, 650 (dead chi_mid, chi_high) -> opp1_has_kita, opp2_has_kita
    (
        "v8_ch649_650_opp_kita_flags",
        "libriichi/src/state/obs_repr.rs",
        """        // chi_mid and chi_high slots always 0 in sanma
        self.idx += 3;""",
        """        // V8 Native Sanma: repurpose dead chi_mid (649) & chi_high (650) for opponent Kita presence
        if state.nukidoras_owned[1] >= 1 {
            self.arr.fill(self.idx + 1, 1.);
        }
        if state.nukidoras_owned[2] >= 1 {
            self.arr.fill(self.idx + 2, 1.);
        }
        self.idx += 3;""",
    ),
]


def apply_v8(repo_root: Path, *, revert: bool = False) -> int:
    changed = 0
    items = reversed(PATCHES) if revert else PATCHES
    mode_tag = "v5.2-fast" if revert else "v8-sanma"
    for name, rel, v5_str, v8_str in items:
        p = repo_root / rel
        # Normalize CRLF to LF for robust matching across Windows/Linux
        raw = p.read_text(encoding="utf-8")
        txt = raw.replace("\r\n", "\n")
        src, dst = (v8_str, v5_str) if revert else (v5_str, v8_str)
        if dst in txt and src not in txt:
            print(f"  [SKIP already {mode_tag}] {name}")
            continue
        cnt = txt.count(src)
        if cnt != 1:
            raise RuntimeError(f"Patch '{name}' expected 1 match in {rel}, found {cnt}")
        txt = txt.replace(src, dst, 1)
        p.write_text(txt, encoding="utf-8", newline="\n")
        changed += 1
        print(f"  [{'REVERTED' if revert else 'APPLIED'}] {name} -> {rel}")
    return changed


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Apply or revert Hakugin V8 Native-Sanma encoder patch.")
    ap.add_argument("repo_root", nargs="?", default=str(default_root), help="Path to repository root")
    ap.add_argument("--revert", action="store_true", help="Revert from v8-sanma back to v5.2-fast")
    args = ap.parse_args()
    root = Path(args.repo_root).resolve()
    n = apply_v8(root, revert=args.revert)
    mode = "v5.2-fast" if args.revert else "v8-sanma"
    print(f"OK: libriichi source configured for {mode} ({n}/{len(PATCHES)} hunks updated).")


if __name__ == "__main__":
    main()
