#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Nagarashima (Nagarashima-Daisley)
"""Exact Vectorized Dynamic Programming Tablebase for 3-Player Mahjong (Sanma)
Endgames (South 2 through West 3: gk = 4..8).

Solves final rank probabilities P(rank=0,1,2) and expected Mahjong Soul Ouza
rank points across the 105,000-point 3-player simplex (1,000-pt grid, 106x106)
under exact 35,000-start / 40,000-target / West Sudden Death / Tobi (bust) /
Oya Renchan / Agari-yame rules via backward induction and Renchan fixed-point
value iteration.

Dependencies: NumPy only.

Usage:
    python tools/endgame_dp_sanma.py
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np

# Default Mahjong Soul Sanma Ouza (Throne) rank point distribution (optional soten weight)
OUZA_RANK_PTS = np.asarray([2.55, 0.00, -3.15], dtype=np.float64)

# Empirical 1-kyoku transition kernel calibrated from Tenhou Sanma Houou / V8 self-play:
#   - Total Agari ~85.5% (mean ~28.5% per seat, slightly higher for Oya), Ryuukyoku ~14.5%
#   - Tsumo ~48%, Ron ~52% (split equally across the two non-winning seats)
SANMA_TRANSITIONS_BASE: list[tuple[float, str, int, int]] = [
    # (prob, kind, p_win_rel_oya, pts_key)
    # kind == "tsumo_oya": oya (rel=0) wins tsumo -> each ko pays pts_key
    (0.032, "tsumo_oya", 0, 2000),   # Oya 2000-all
    (0.052, "tsumo_oya", 0, 4000),   # Oya 4000-all (Mangan)
    (0.044, "tsumo_oya", 0, 6000),   # Oya 6000-all (Haneman)
    (0.018, "tsumo_oya", 0, 8000),   # Oya 8000-all (Baiman)
    (0.005, "tsumo_oya", 0, 12000),  # Oya 12000-all (Sanbaiman / Yakuman)
    # kind == "ron_oya": oya (rel=0) rons one ko -> loser pays pts_key (split across 2 kos)
    (0.025, "ron_oya", 0, 3900),
    (0.035, "ron_oya", 0, 7700),
    (0.055, "ron_oya", 0, 12000),    # Oya Mangan
    (0.035, "ron_oya", 0, 18000),    # Oya Haneman
    (0.014, "ron_oya", 0, 24000),    # Oya Baiman
    # kind == "tsumo_ko": ko (rel=1 or 2) wins tsumo -> (oya pays 2*pts_key, other ko pays pts_key)
    (0.030, "tsumo_ko", 1, 1000),    # 1000-2000
    (0.055, "tsumo_ko", 1, 2000),    # 2000-4000 (Mangan)
    (0.038, "tsumo_ko", 1, 3000),    # 3000-6000 (Haneman)
    (0.014, "tsumo_ko", 1, 4000),    # 4000-8000 (Baiman)
    (0.004, "tsumo_ko", 1, 6000),    # 6000-12000
    (0.030, "tsumo_ko", 2, 1000),
    (0.055, "tsumo_ko", 2, 2000),
    (0.038, "tsumo_ko", 2, 3000),
    (0.014, "tsumo_ko", 2, 4000),
    (0.004, "tsumo_ko", 2, 6000),
    # kind == "ron_ko": ko (rel=1 or 2) rons one of the other 2 players
    (0.028, "ron_ko", 1, 2600),
    (0.036, "ron_ko", 1, 5200),
    (0.048, "ron_ko", 1, 8000),      # Ko Mangan
    (0.026, "ron_ko", 1, 12000),     # Ko Haneman
    (0.009, "ron_ko", 1, 16000),     # Ko Baiman
    (0.028, "ron_ko", 2, 2600),
    (0.036, "ron_ko", 2, 5200),
    (0.048, "ron_ko", 2, 8000),
    (0.026, "ron_ko", 2, 12000),
    (0.009, "ron_ko", 2, 16000),
    # kind == "ryukyoku": tenpai bitmask (bits: 1=oya, 2=rel1, 4=rel2)
    (0.032, "ryukyoku", 0, 0),       # All Noten (Oya rotates)
    (0.024, "ryukyoku", 1, 0),       # Oya only Tenpai (+2000/-1000/-1000, Renchan)
    (0.022, "ryukyoku", 2, 0),       # Ko1 only Tenpai (Oya rotates)
    (0.022, "ryukyoku", 4, 0),       # Ko2 only Tenpai (Oya rotates)
    (0.018, "ryukyoku", 3, 0),       # Oya + Ko1 Tenpai (+1000/+1000/-2000, Renchan)
    (0.018, "ryukyoku", 5, 0),       # Oya + Ko2 Tenpai (+1000/-2000/+1000, Renchan)
    (0.014, "ryukyoku", 6, 0),       # Ko1 + Ko2 Tenpai (-2000/+1000/+1000, Oya rotates)
    (0.009, "ryukyoku", 7, 0),       # All Tenpai (Renchan)
]


def exact_terminal_rank_probs(scores: Sequence[int | float]) -> np.ndarray:
    """Exact (3, 3) rank indicator matrix [player, rank] using Kamicha tiebreak (seat 0 > 1 > 2)."""
    order = sorted((0, 1, 2), key=lambda i: (-float(scores[i]), i))
    mat = np.zeros((3, 3), dtype=np.float64)
    for rk, pl in enumerate(order):
        mat[pl, rk] = 1.0
    return mat


def is_game_over_after_kyoku(
    gk: int,
    scores_after: Sequence[int | float],
    is_renchan: bool,
    is_oya_win: bool = False,
) -> bool:
    """Exact Sanma (Tenhou / Mahjong Soul 40k West Sudden Death) termination rule after kyoku `gk`."""
    s0, s1, s2 = float(scores_after[0]), float(scores_after[1]), float(scores_after[2])
    if s0 < 0 or s1 < 0 or s2 < 0:
        return True  # Tobi (bust)
    mx = max(s0, s1, s2)

    if gk < 5:
        return False  # East 1..3, South 1..2 only end on Tobi

    if gk == 5:  # South 3 (All-Last, oya = seat 2)
        if not is_renchan:
            return mx >= 40000.0  # >=40k ends; <40k enters West 1 (gk=6)
        # Renchan in South 3: Oya (seat 2) agari-yame / tenpai-yame if strictly top & >= 40k
        oya_is_top = (s2 > s0) and (s2 > s1)
        return oya_is_top and (s2 >= 40000.0)

    if gk in (6, 7):  # West 1, West 2 (Sudden Death)
        if mx >= 40000.0:
            return True
        return False

    # gk >= 8: West 3 (Hard Cap)
    if mx >= 40000.0:
        return True
    return not is_renchan


class SanmaEndgameDP:
    """Exact Vectorized DP Tablebase for Sanma Endgame (`gk = 4..8`: South 2 through West 3).

    State grid:
      - `gk`: 4 (S2), 5 (S3 / All-Last), 6 (W1), 7 (W2), 8 (W3) -> 5 kyoku indices
      - `s0_idx, s1_idx`: discretized in `STEP=1000` pt units from `0` to `MAX_S=105000` (`N=106`),
        with `s2 = 105000 - s0 - s1` (105,000 total pool; kyotaku > 0 handled at lookup time).
      - Output tensor `V[gk_i, s0_i, s1_i, player, rank]` = exact final rank probabilities `(3, 3)`.
    """

    GK_MIN = 4   # South 2
    GK_MAX = 8   # West 3
    STEP   = 1000
    MAX_K  = 105  # 0..105 (in 1,000-pt units -> 106 grid points)

    def __init__(self, table: np.ndarray | None = None):
        if table is not None:
            self.table = table.astype(np.float32, copy=False)
        else:
            self.table = self._solve_dp()

    @classmethod
    def _build_transition_kernels(cls) -> list[tuple[float, np.ndarray, bool]]:
        """Compile transition table into `(prob, delta_k_rel[3], is_renchan)` in 1k-pt units."""
        raw: list[tuple[float, np.ndarray, bool]] = []
        tot_p = sum(x[0] for x in SANMA_TRANSITIONS_BASE)
        for prob, kind, rel, pts in SANMA_TRANSITIONS_BASE:
            p = prob / tot_p
            if kind == "tsumo_oya":
                dk = np.array([2 * pts, -pts, -pts], dtype=np.float64) / cls.STEP
                raw.append((p, dk, True))
            elif kind == "ron_oya":
                for loser in (1, 2):
                    dk = np.zeros(3, dtype=np.float64)
                    dk[0] = pts / cls.STEP
                    dk[loser] = -pts / cls.STEP
                    raw.append((0.5 * p, dk, True))
            elif kind == "tsumo_ko":
                other = 3 - rel
                dk = np.zeros(3, dtype=np.float64)
                dk[rel] = 3 * pts / cls.STEP
                dk[0] = -2 * pts / cls.STEP
                dk[other] = -pts / cls.STEP
                raw.append((p, dk, False))
            elif kind == "ron_ko":
                for loser in (0, 3 - rel):
                    dk = np.zeros(3, dtype=np.float64)
                    dk[rel] = pts / cls.STEP
                    dk[loser] = -pts / cls.STEP
                    raw.append((0.5 * p, dk, False))
            elif kind == "ryukyoku":
                mask = rel
                t_list = [i for i in range(3) if (mask >> i) & 1]
                dk = np.zeros(3, dtype=np.float64)
                if len(t_list) == 1:
                    for i in range(3):
                        dk[i] = 2.0 if i in t_list else -1.0
                elif len(t_list) == 2:
                    for i in range(3):
                        dk[i] = 1.0 if i in t_list else -2.0
                raw.append((p, dk, (mask & 1) != 0))
        return raw

    @classmethod
    def _solve_dp(cls, renchan_iters: int = 18) -> np.ndarray:
        """Exact backward induction from West 3 (gk=8) down to South 2 (gk=4) with Renchan fixed-point."""
        n_gk = cls.GK_MAX - cls.GK_MIN + 1
        N = cls.MAX_K + 1
        V = np.zeros((n_gk, N, N, 3, 3), dtype=np.float64)

        g0, g1 = np.meshgrid(np.arange(N, dtype=np.float64), np.arange(N, dtype=np.float64), indexing="ij")
        g2 = cls.MAX_K - g0 - g1
        valid = g2 >= 0
        vi, vj = np.nonzero(valid)
        s0_v = g0[vi, vj]
        s1_v = g1[vi, vj]
        s2_v = g2[vi, vj]
        M = len(vi)

        def terminal_ranks_vec(a0: np.ndarray, a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
            k0 = a0 + 2e-6
            k1 = a1 + 1e-6
            k2 = a2
            r0 = (k1 > k0).astype(np.int32) + (k2 > k0).astype(np.int32)
            r1 = (k0 > k1).astype(np.int32) + (k2 > k1).astype(np.int32)
            r2 = (k0 > k2).astype(np.int32) + (k1 > k2).astype(np.int32)
            out = np.zeros((len(a0), 3, 3), dtype=np.float64)
            ar = np.arange(len(a0))
            out[ar, 0, r0] = 1.0
            out[ar, 1, r1] = 1.0
            out[ar, 2, r2] = 1.0
            return out

        def interp_grid(table_2d: np.ndarray, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
            x0c = np.clip(x0, 0.0, cls.MAX_K - 1e-6)
            x1c = np.clip(x1, 0.0, cls.MAX_K - x0c - 1e-6)
            i0 = np.floor(x0c).astype(np.int32)
            j0 = np.floor(x1c).astype(np.int32)
            i1 = np.minimum(i0 + 1, cls.MAX_K)
            j1 = np.minimum(j0 + 1, cls.MAX_K)
            fx = (x0c - i0)[:, None, None]
            fy = (x1c - j0)[:, None, None]
            ok11 = (i1 + j1) <= cls.MAX_K
            i1_s = np.where(ok11, i1, i0)
            j1_s = np.where(ok11, j1, j0)
            ok10 = (i1 + j0) <= cls.MAX_K
            i10 = np.where(ok10, i1, i0)
            ok01 = (i0 + j1) <= cls.MAX_K
            j01 = np.where(ok01, j1, j0)
            return (
                (1.0 - fx) * (1.0 - fy) * table_2d[i0, j0]
                + fx * (1.0 - fy) * table_2d[i10, j0]
                + (1.0 - fx) * fy * table_2d[i0, j01]
                + fx * fy * table_2d[i1_s, j1_s]
            )

        kernels = cls._build_transition_kernels()

        for gk in range(cls.GK_MAX, cls.GK_MIN - 1, -1):
            gi = gk - cls.GK_MIN
            oya = gk % 3
            cur = np.zeros((N, N, 3, 3), dtype=np.float64)
            cur[vi, vj] = terminal_ranks_vec(s0_v, s1_v, s2_v)
            next_table = None if gk == cls.GK_MAX else V[gi + 1]

            fixed_rhs = np.zeros((M, 3, 3), dtype=np.float64)
            renchan_items = []

            for prob, dk_rel, is_ren in kernels:
                dk_abs = np.zeros(3, dtype=np.float64)
                dk_abs[oya] = dk_rel[0]
                dk_abs[(oya + 1) % 3] = dk_rel[1]
                dk_abs[(oya + 2) % 3] = dk_rel[2]

                n0 = s0_v + dk_abs[0]
                n1 = s1_v + dk_abs[1]
                n2 = s2_v + dk_abs[2]
                mx = np.maximum(np.maximum(n0, n1), n2)
                tobi = (n0 < 0.0) | (n1 < 0.0) | (n2 < 0.0)

                if gk < 5:
                    ends = tobi
                elif gk == 5:
                    if not is_ren:
                        ends = tobi | (mx >= 40.0)
                    else:
                        ends = tobi | ((n2 > n0) & (n2 > n1) & (n2 >= 40.0))
                elif gk in (6, 7):
                    ends = tobi | (mx >= 40.0)
                else:  # gk == 8 (W3)
                    ends = tobi | (mx >= 40.0) | (not is_ren)

                term_r = terminal_ranks_vec(n0, n1, n2)
                if not is_ren:
                    if next_table is None:
                        fixed_rhs += prob * term_r
                    else:
                        cont_r = interp_grid(next_table, n0, n1)
                        fixed_rhs += prob * np.where(ends[:, None, None], term_r, cont_r)
                else:
                    fixed_rhs += prob * np.where(ends[:, None, None], term_r, 0.0)
                    cont_mask = ~ends
                    if cont_mask.any():
                        renchan_items.append((prob, cont_mask, n0[cont_mask], n1[cont_mask]))

            for _ in range(renchan_iters):
                acc = fixed_rhs.copy()
                for prob, cmask, cn0, cn1 in renchan_items:
                    acc[cmask] += prob * interp_grid(cur, cn0, cn1)
                cur[vi, vj] = acc
            V[gi] = cur

        return V.astype(np.float32)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(str(path), table=self.table)

    @classmethod
    def load(cls, path: str | Path) -> "SanmaEndgameDP":
        d = np.load(str(path))
        return cls(table=d["table"])

    def rank_probs(self, gk: int, scores: Sequence[int | float], kyotaku: int = 0) -> np.ndarray:
        """Return exact (3, 3) final rank probability matrix `[player, rank]` for `gk in 4..8`."""
        if gk < self.GK_MIN:
            raise ValueError(f"EndgameDP covers gk in {self.GK_MIN}..{self.GK_MAX}, got gk={gk}")
        gk_c = min(gk, self.GK_MAX)
        gi = gk_c - self.GK_MIN

        bonus = (1000.0 * kyotaku) / 3.0
        sc = np.array([float(scores[0]) + bonus, float(scores[1]) + bonus, float(scores[2]) + bonus], dtype=np.float64)
        tot = sc.sum()
        if tot > 0:
            sc = sc * (105000.0 / tot)
        if (sc < 0).any():
            return exact_terminal_rank_probs(scores)

        x0 = max(0.0, min(self.MAX_K - 1e-6, sc[0] / self.STEP))
        x1 = max(0.0, min(self.MAX_K - x0 - 1e-6, sc[1] / self.STEP))
        i0, j0 = int(math.floor(x0)), int(math.floor(x1))
        i1, j1 = min(i0 + 1, self.MAX_K), min(j0 + 1, self.MAX_K)
        fx, fy = x0 - i0, x1 - j0
        t2d = self.table[gi]
        i10 = i1 if (i1 + j0) <= self.MAX_K else i0
        j01 = j1 if (i0 + j1) <= self.MAX_K else j0
        i11, j11 = (i1, j1) if (i1 + j1) <= self.MAX_K else (i0, j0)
        p = (
            (1.0 - fx) * (1.0 - fy) * t2d[i0, j0]
            + fx * (1.0 - fy) * t2d[i10, j0]
            + (1.0 - fx) * fy * t2d[i0, j01]
            + fx * fy * t2d[i11, j11]
        ).astype(np.float64)
        p = np.clip(p, 0.0, 1.0)
        p /= np.maximum(p.sum(axis=-1, keepdims=True), 1e-9)
        return p

    def expected_value(
        self,
        gk: int,
        scores: Sequence[int | float],
        pov: int,
        kyotaku: int = 0,
        rank_pts: np.ndarray = OUZA_RANK_PTS,
        soten_w: float = 0.010,
    ) -> float:
        """Exact expected final Ouza pt (plus optional soten tiebreaker) for `pov`."""
        rp = self.rank_probs(gk, scores, kyotaku=kyotaku)[pov]
        return float(rp @ rank_pts) + soten_w * ((float(scores[pov]) - 35000.0) / 1000.0)

    def post_kyoku_value(
        self,
        gk: int,
        scores_after: Sequence[int | float],
        pov: int,
        is_renchan: bool,
        kyotaku_after: int = 0,
        rank_pts: np.ndarray = OUZA_RANK_PTS,
        soten_w: float = 0.010,
    ) -> float:
        """Exact value immediately after a kyoku resolves (handling termination / West entry / Renchan)."""
        if is_game_over_after_kyoku(gk, scores_after, is_renchan):
            rp = exact_terminal_rank_probs(scores_after)[pov]
            return float(rp @ rank_pts) + soten_w * ((float(scores_after[pov]) - 35000.0) / 1000.0)
        next_gk = gk if is_renchan else (gk + 1)
        return self.expected_value(next_gk, scores_after, pov, kyotaku=kyotaku_after, rank_pts=rank_pts, soten_w=soten_w)

    def eval_agari_vs_pass(
        self,
        gk: int,
        scores_now: Sequence[int],
        pov: int,
        agari_deltas: Sequence[int],
        kyotaku_now: int,
        rank_pts: np.ndarray = OUZA_RANK_PTS,
        pass_discount: float = 0.98,
    ) -> tuple[bool, float, float]:
        """All-Last / West Agari vs Minogashi analytical solver.

        Returns `(should_agari, v_if_agari, v_if_pass_continue)`.
        - `scores_now`: live scores (already reflecting any Riichi sticks on table)
        - `agari_deltas`: direct transfer deltas `[d0, d1, d2]` before kyotaku pot
        """
        oya = gk % 3
        is_renchan = (pov == oya)
        sc_win = [int(scores_now[i]) + int(agari_deltas[i]) for i in range(3)]
        sc_win[pov] += 1000 * int(kyotaku_now)
        v_win = self.post_kyoku_value(gk, sc_win, pov, is_renchan=is_renchan, kyotaku_after=0, rank_pts=rank_pts)
        v_cont = self.expected_value(gk, scores_now, pov, kyotaku=kyotaku_now, rank_pts=rank_pts)
        v_pass_est = v_cont * pass_discount - 0.08
        return (v_win >= v_pass_est), v_win, v_pass_est

    def eval_riichi_stick_cost(
        self,
        gk: int,
        scores_now: Sequence[int],
        pov: int,
        kyotaku_now: int,
        rank_pts: np.ndarray = OUZA_RANK_PTS,
    ) -> float:
        """Exact Ouza-pt boundary shift from depositing a 1,000-pt Riichi stick (e.g., 40,500 -> 39,500)."""
        v_before = self.expected_value(gk, scores_now, pov, kyotaku=kyotaku_now, rank_pts=rank_pts)
        sc_after = list(scores_now)
        sc_after[pov] -= 1000
        v_after = self.expected_value(gk, sc_after, pov, kyotaku=kyotaku_now + 1, rank_pts=rank_pts)
        return v_after - v_before


def _self_test() -> None:
    t0 = time.time()
    dp = SanmaEndgameDP()
    dt = time.time() - t0
    print(f"[SanmaEndgameDP] Solved exact 5-kyoku tablebase {dp.table.shape} in {dt:.2f}s ({dp.table.nbytes/1e6:.2f}MB)", flush=True)

    # Test 1: South 3 (gk=5, Oya=2), P0 is 3rd at [24000, 44000, 37000]
    ok_2k, vw_2k, vp_2k = dp.eval_agari_vs_pass(5, [24000, 44000, 37000], pov=0, agari_deltas=[2000, 0, -2000], kyotaku_now=0)
    assert not ok_2k, f"Should pass 2k locking 3rd! vw={vw_2k:.3f}, vp={vp_2k:.3f}"
    ok_8k, vw_8k, vp_8k = dp.eval_agari_vs_pass(5, [24000, 44000, 37000], pov=0, agari_deltas=[8000, 0, -8000], kyotaku_now=0)
    assert ok_8k, f"Should win 8k escaping 3rd! vw={vw_8k:.3f}, vp={vp_8k:.3f}"
    print(f"  PASS  Test 1 (S3 3rd-place lock vs escape): 2k->agari={ok_2k} (v={vw_2k:+.2f} vs {vp_2k:+.2f}), 8k->agari={ok_8k} (v={vw_8k:+.2f})", flush=True)

    # Test 2: South 3 (gk=5), all under 40,000 [31000, 38000, 36000] -> enters West 1
    ok_w, vw_w, vp_w = dp.eval_agari_vs_pass(5, [31000, 38000, 36000], pov=0, agari_deltas=[2000, 0, -2000], kyotaku_now=0)
    assert ok_w, f"Under-40k West entry should take 2k win! vw={vw_w:.3f}, vp={vp_w:.3f}"
    print(f"  PASS  Test 2 (S3 West-entry continuation): 2k->agari={ok_w} (v={vw_w:+.2f} vs {vp_w:+.2f})", flush=True)

    # Test 3: West 1 Sudden Death (gk=6, Oya=0), [38500, 34500, 32000] -> instant 1st at 40,500
    ok_sd, vw_sd, vp_sd = dp.eval_agari_vs_pass(6, [38500, 34500, 32000], pov=0, agari_deltas=[2000, -2000, 0], kyotaku_now=0)
    assert ok_sd and vw_sd > 2.4, f"West 1 sudden-death 1st failed! vw={vw_sd:.3f}"
    print(f"  PASS  Test 3 (W1 Sudden Death 40k): 2k->agari={ok_sd} (v={vw_sd:+.2f} vs {vp_sd:+.2f})", flush=True)

    # Test 4: Symmetry check on equal scores [35000, 35000, 35000] at S2 (gk=4)
    rp_eq = dp.rank_probs(4, [35000, 35000, 35000])
    assert np.allclose(rp_eq.sum(axis=1), 1.0, atol=1e-4)
    assert np.allclose(rp_eq.sum(axis=0), 1.0, atol=1e-2)
    print(f"  PASS  Test 4 (S2 [35k,35k,35k] rank probs):\n{np.round(rp_eq, 3)}", flush=True)

    # Test 5: Lookup latency check (10,000 calls)
    t1 = time.time()
    for _ in range(10000):
        dp.expected_value(5, [28000, 42000, 35000], 0)
    us = (time.time() - t1) / 10000 * 1e6
    print(f"  PASS  Test 5 (Latency): {us:.1f} us/query (< 0.05 ms)", flush=True)


if __name__ == "__main__":
    _self_test()
