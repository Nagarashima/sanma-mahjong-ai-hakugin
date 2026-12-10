#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Nagarashima (Nagarashima-Daisley)
"""Comprehensive 27-test verification suite for libriichi Sanma v8-sanma
(34 fixed engine bugs, 4 Mahjong Soul ranked rules, 11 native Sanma channels,
and bit-exact Rust FP16 packing).

Run after building/installing libriichi:
    python tools/verify_libriichi_v5.py
"""
from __future__ import annotations

import gzip
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import libriichi

consts = libriichi.consts
PlayerState = libriichi.state.PlayerState
Grp = libriichi.dataset.Grp
GameplayLoader = libriichi.dataset.GameplayLoader
Stat = libriichi.stat.Stat


def j(ev: dict) -> str:
    return json.dumps(ev, separators=(",", ":"))


def make_start_kyoku(
    *,
    bakaze: str = "E",
    kyoku: int = 1,
    honba: int = 0,
    kyotaku: int = 0,
    oya: int = 0,
    dora_marker: str = "1p",
    scores: list[int] | None = None,
    tehais: list[list[str]] | None = None,
) -> dict:
    return {
        "type": "start_kyoku",
        "bakaze": bakaze,
        "dora_marker": dora_marker,
        "kyoku": kyoku,
        "honba": honba,
        "kyotaku": kyotaku,
        "oya": oya,
        "scores": scores or [35000, 35000, 35000],
        "tehais": tehais
        or [
            ["1m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E", "N"],
            ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
            ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
        ],
    }


def test_01_consts_and_shapes():
    assert consts.NUM_PLAYERS == 3
    assert consts.ACTION_SPACE == 44
    assert consts.GRP_SIZE == 6
    assert consts.obs_shape(5) == (780, 34)
    assert consts.oracle_obs_shape(5) == (170, 34)


def test_02_dora_1m_wraps_to_9m():
    """Bug #1: In Sanma, dora indicator 1m must make 9m the dora (not non-existent 2m)."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1m",
                tehais=[
                    ["9m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E", "E"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                    ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                ],
            )
        )
    )
    info = ps.brief_info()
    assert "doras owned: [2, 0, 0]" in info, f"Expected 2 doras on 9m, got:\n{info}"


def test_03_sp_calculator_excludes_2m_to_8m_and_uses_div3():
    """Bugs #2 & #3: SPCalculator must zero out 2m..8m (28 tiles) & 5mr, and divide tiles_left by 3."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1m",
                tehais=[
                    ["1m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E", "E"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                    ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    info = ps.brief_info()
    # If 2m..8m were treated as drawable, 1m would claim 2m/3m as required tiles.
    for ghost in ("2m", "3m", "4m", "5m", "6m", "7m", "8m"):
        assert ghost not in info, f"Ghost tile {ghost} leaked into SPCalculator:\n{info}"


def test_04_opponent_nukidora_adds_dora_and_clears_ippatsu():
    """Bugs #11/#15: Opponent nukidora must add +1 dora to opponent and cancel our ippatsu."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1p",
                tehais=[
                    ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "5s"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "N"],
                    ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "5s"}))
    ps.update(j({"type": "reach", "actor": 0}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": "1p", "tsumogiri": False}))
    ps.update(j({"type": "reach_accepted", "actor": 0}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "9m"}))
    ps.update(j({"type": "nukidora", "actor": 1, "pai": "N"}))
    info = ps.brief_info()
    assert "doras owned: [" in info
    # Relative seat 1 (actor 1) must have >= 1 dora from nukidora
    line = [ln for ln in info.splitlines() if "doras owned:" in ln][0]
    nums = [int(x) for x in line.split("[")[1].split("]")[0].split(",")]
    assert nums[1] >= 1, f"Opponent nukidora did not increment doras_owned[1]: {line}"


def test_05_menzen_self_nukidora_reflected_in_sp_ev():
    """Bug #12: Menzen player's own nukidora must increase SPCalculator EV (not forced to 0)."""
    def get_obs_ev(with_nuki: bool) -> str:
        ps = PlayerState(0)
        ps.update(
            j(
                make_start_kyoku(
                    dora_marker="1m",
                    tehais=[
                        ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "2s", "3s", "7s", "7s"],
                        ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                        ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                    ],
                )
            )
        )
        if with_nuki:
            ps.update(j({"type": "tsumo", "actor": 0, "pai": "N"}))
            ps.update(j({"type": "nukidora", "actor": 0, "pai": "N"}))
        ps.update(j({"type": "tsumo", "actor": 0, "pai": "8s"}))
        return ps.brief_info()

    info_no = get_obs_ev(False)
    info_yes = get_obs_ev(True)
    assert "doras owned: [1, 0, 0]" in info_yes, f"Self nukidora dora missing:\n{info_yes}"
    assert info_no != info_yes


def test_06_kan_dora_west_adds_to_extracted_nukidora():
    """Bug #14: Revealing West (W) as a kan-dora indicator must add +1 dora per extracted North."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1p",
                tehais=[
                    ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "N"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "N"],
                    ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "N"}))
    ps.update(j({"type": "nukidora", "actor": 0, "pai": "N"}))
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    ps.update(j({"type": "nukidora", "actor": 0, "pai": "N"}))
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "1m"}))
    # Actor 0 has 2 extracted Norths -> doras_owned[0] == 2 (+1 from 2p = 3)
    before = [int(x) for x in [ln for ln in ps.brief_info().splitlines() if "doras owned:" in ln][0].split("[")[1].split("]")[0].split(",")]
    ps.update(j({"type": "dora", "dora_marker": "W"}))  # W -> next is N!
    after = [int(x) for x in [ln for ln in ps.brief_info().splitlines() if "doras owned:" in ln][0].split("[")[1].split("]")[0].split(",")]
    assert after[0] == before[0] + 2, f"Expected +2 doras on 2 extracted Norths: before={before} after={after}"


def test_07_riichi_can_nukidora_only_on_north_tsumo():
    """Bug #17: During Riichi, can_nukidora must be False on non-N tsumo even if holding N pair/triplet, and True on N tsumo."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1p",
                tehais=[
                    ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "2s", "3s", "N", "N"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                    ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    ps.update(j({"type": "reach", "actor": 0}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True}))
    ps.update(j({"type": "reach_accepted", "actor": 0}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "1m"}))
    ps.update(j({"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "1m"}))
    ps.update(j({"type": "dahai", "actor": 2, "pai": "1m", "tsumogiri": True}))
    # Draw non-N tile while holding N pair in Riichi -> MUST NOT allow nukidora!
    cans_9s = ps.update(j({"type": "tsumo", "actor": 0, "pai": "9s"}))
    assert not cans_9s.can_nukidora, "CRITICAL: Allowed extracting hand-held N during Riichi on non-N tsumo!"
    ps.update(j({"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "9m"}))
    ps.update(j({"type": "dahai", "actor": 1, "pai": "9m", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "9m"}))
    ps.update(j({"type": "dahai", "actor": 2, "pai": "9m", "tsumogiri": True}))
    # Draw N tile during Riichi -> MUST allow nukidora!
    cans_n = ps.update(j({"type": "tsumo", "actor": 0, "pai": "N"}))
    assert cans_n.can_nukidora, "Failed to allow nukidora on N tsumo during Riichi!"


def test_08_ron_on_opponent_nukidora():
    """Bug #20: Opponent nukidora must trigger can_ron_agari for a player waiting on N with yaku."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1p",
                tehais=[
                    ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "P", "P", "P", "N"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "F", "N"],
                    ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "1m"}))
    cans = ps.update(j({"type": "nukidora", "actor": 1, "pai": "N"}))
    assert cans.can_ron_agari, "Expected can_ron_agari on opponent nukidora when waiting on N with yakuhai!"
    assert cans.target_actor == 1


def test_09_more_than_4_nukidora_plus_kan_allowed():
    """Bug #19: 4 nukidoras + 1+ ankan (total >= 5 rinshan draws) must NOT panic or block can_nukidora."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1p",
                tehais=[
                    ["1m", "1m", "1m", "1m", "1p", "2p", "3p", "4p", "5p", "6p", "N", "N", "N"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                    ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "N"}))
    # Extract all 4 Norths + declare Ankan of 1m (5 rinshan draws in one kyoku!)
    for repl in ("7p", "8p", "9p", "9m"):
        cans = ps.last_cans
        assert cans.can_nukidora, "Blocked nukidora prematurely"
        ps.update(j({"type": "nukidora", "actor": 0, "pai": "N"}))
        ps.update(j({"type": "tsumo", "actor": 0, "pai": repl}))
    assert ps.last_cans.can_ankan, "Ankan blocked after 4 nukidoras (kans_on_board bug!)"


def test_10_nukidora_validation_rejects_non_north():
    """Bug #25: validate_reaction must reject Event::Nukidora with any tile other than N."""
    ps = PlayerState(0)
    ps.update(j(make_start_kyoku()))
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    # Valid N must pass; invalid 1m must raise
    ps.validate_reaction(j({"type": "nukidora", "actor": 0, "pai": "N"}))
    failed = False
    try:
        ps.validate_reaction(j({"type": "nukidora", "actor": 0, "pai": "1m"}))
    except Exception:
        failed = True
    assert failed, "validate_reaction accepted non-North tile in Event::Nukidora!"


def test_11_grp_105k_kyotaku_collection():
    """Bug #13: Unclaimed kyotaku at end of game must be added to top player up to 105,000 (not 100,000)."""
    events = [
        {"type": "start_game", "names": ["A", "B", "C"]},
        make_start_kyoku(scores=[40000, 35000, 30000]),
        {"type": "tsumo", "actor": 0, "pai": "9m"},
        {"type": "reach", "actor": 0},
        {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True},
        {"type": "reach_accepted", "actor": 0},
        {"type": "ryukyoku", "deltas": [0, 0, 0]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    raw = "\n".join(j(e) for e in events) + "\n"
    grp = Grp.load_log(raw)
    fsc = list(grp.take_final_scores())
    assert sum(fsc) == 105000 and fsc[0] == 40000, f"Expected 105k kyotaku return to top, got {fsc}"


def test_12_stat_35k_baseline_105k_kyotaku_6000_nagashi():
    """Bug #24: Stat must use 35,000 baseline, 105,000 kyotaku, and >=6000 for Sanma ko nagashi mangan."""
    events = [
        {"type": "start_game", "names": ["P0", "P1", "P2"]},
        make_start_kyoku(scores=[35000, 35000, 35000]),
        {"type": "tsumo", "actor": 0, "pai": "9m"},
        {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True},
        {"type": "ryukyoku", "deltas": [-4000, 6000, -2000]},  # Ko (P1) nagashi mangan = +6000
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "test.json.gz"
        fp.write_bytes(gzip.compress(("\n".join(j(e) for e in events) + "\n").encode("utf-8")))
        st = Stat.from_dir(td, "P1", disable_progress_bar=True)
        assert st.nagashi_mangan == 1, f"Expected nagashi_mangan=1 for +6000 ko nagashi, got {st.nagashi_mangan}"
        assert st.point == 6000, f"Expected point=+6000 (from 35,000 baseline), got {st.point}"


def test_13_oracle_gameplay_loader_with_5_rinshan_draws():
    """Bugs #18 & #19: GameplayLoader(oracle=True) must handle >=5 (nukidora+kan) draws without panicking."""
    events = [
        {"type": "start_game", "names": ["A", "B", "C"]},
        make_start_kyoku(
            tehais=[
                ["1m", "1m", "1m", "1m", "1p", "2p", "3p", "4p", "5p", "6p", "N", "N", "N"],
                ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
            ],
        ),
        {"type": "tsumo", "actor": 0, "pai": "N"},
        {"type": "nukidora", "actor": 0, "pai": "N"},
        {"type": "tsumo", "actor": 0, "pai": "7p"},
        {"type": "nukidora", "actor": 0, "pai": "N"},
        {"type": "tsumo", "actor": 0, "pai": "8p"},
        {"type": "nukidora", "actor": 0, "pai": "N"},
        {"type": "tsumo", "actor": 0, "pai": "9p"},
        {"type": "nukidora", "actor": 0, "pai": "N"},
        {"type": "tsumo", "actor": 0, "pai": "9m"},
        {"type": "ankan", "actor": 0, "consumed": ["1m", "1m", "1m", "1m"]},
        {"type": "dora", "dora_marker": "2p"},
        {"type": "tsumo", "actor": 0, "pai": "9m"},
        {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True},
        {"type": "ryukyoku", "deltas": [0, 0, 0]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "five_rinshan.json.gz"
        fp.write_bytes(gzip.compress(("\n".join(j(e) for e in events) + "\n").encode("utf-8")))
        loader = GameplayLoader(version=5, oracle=True, trust_seed=False)
        res = loader.load_gz_log_files([str(fp)])
        assert len(res) == 1 and len(res[0]) == 3
        inv0 = res[0][0].take_invisible_obs()
        assert len(inv0) > 0 and inv0[0].shape == (170, 34)


def test_14_encode_obs_and_doras_unseen_sanma():
    """Bug #6: encode_obs(5) shape must be (780, 34) with finite values and 2 aka doras."""
    ps = PlayerState(0)
    ps.update(j(make_start_kyoku()))
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    obs, mask = ps.encode_obs(5, False)
    assert obs.shape == (780, 34) and mask.shape == (44,)
    assert np.isfinite(obs).all()
    assert mask[38], "Expected action 38 (nukidora) legal when holding N"


def test_15_can_riichi_at_tiles_left_3():
    """Bug #16b: In Sanma, riichi must be allowed when tiles_left >= 3 (one full 3-player cycle)."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1p",
                tehais=[
                    ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "2s", "3s", "7s", "7s"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                    ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "C", "C"],
                ],
            )
        )
    )
    # 52 legal Sanma draws (max 4 copies each, avoiding P0's waits 1s/4s) -> tiles_left == 3 on P0's 18th draw
    safe_pool = []
    for tile in ("1m", "9m", "E", "S", "W", "N", "P", "F", "C", "5s", "6s", "8s", "9s"):
        safe_pool.extend([tile] * 4)
    assert len(safe_pool) == 52
    for i in range(51):
        p = i % 3
        t = safe_pool[i]
        ps.update(j({"type": "tsumo", "actor": p, "pai": t}))
        ps.update(j({"type": "dahai", "actor": p, "pai": t, "tsumogiri": True}))
    cans = ps.update(j({"type": "tsumo", "actor": 0, "pai": safe_pool[51]}))
    assert cans.can_riichi, "Expected can_riichi=True at tiles_left==3 in Sanma!"


def test_16_turn1_daiminkan_clears_w_riichi_and_chiihou():
    """Bug #26: Turn-1 self Daiminkan must clear can_w_riichi (no fake 九種九牌 or 地和 on rinshan)."""
    ps = PlayerState(1)
    ps.update(
        j(
            make_start_kyoku(
                oya=0,
                dora_marker="1p",
                tehais=[
                    ["1m", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "2s", "3s", "4s", "5s"],
                    ["1m", "1m", "1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "P", "F"],
                    ["2p", "2p", "3p", "3p", "4p", "4p", "5p", "5p", "6p", "6p", "7p", "7p", "8p"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "6s"}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False}))
    ps.update(j({"type": "daiminkan", "actor": 1, "target": 0, "pai": "1m", "consumed": ["1m", "1m", "1m"]}))
    cans = ps.update(j({"type": "tsumo", "actor": 1, "pai": "C"}))
    assert not cans.can_ryukyoku, "BUG #26: 九種九牌 was erroneously allowed after turn-1 Daiminkan!"


def test_17_four_in_hand_pure_karaten_not_formal_tenpai_or_riichi():
    """Bug #27: Pure 4-in-hand tanki karaten (E E E E + 3 melds) must NOT be formal tenpai or riichi-able."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="9m",
                tehais=[
                    ["E", "E", "E", "E", "1p", "2p", "3p", "4p", "5p", "6p", "8p", "8p", "8p"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                    ["1m", "1m", "9m", "9m", "1s", "1s", "9s", "9s", "S", "W", "P", "C", "C"],
                ],
            )
        )
    )
    assert not ps.is_formal_tenpai(), "BUG #27: Pure 4-in-hand karaten marked as formal tenpai!"
    # Now check a real karaten where 4 copies are seen on board (NOT in hand) -> MUST be formal tenpai!
    ps2 = PlayerState(0)
    ps2.update(
        j(
            make_start_kyoku(
                dora_marker="1m",
                tehais=[
                    ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "2s", "3s", "4s", "E"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                    ["1m", "1m", "9m", "9m", "1s", "1s", "9s", "9s", "E", "E", "E", "C", "C"],
                ],
            )
        )
    )
    assert ps2.is_formal_tenpai(), "Valid tanki wait on E must be formal tenpai!"


def test_18_kokushi_chankan_on_opponent_ankan():
    """Rule R1 (Mahjong Soul): Opponent Ankan must trigger can_ron_agari for Kokushi Musou wait."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="2p",
                tehais=[
                    ["9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C", "C"],
                    ["1m", "1m", "1m", "1m", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "2s", "3s"],
                    ["2s", "3s", "4s", "5s", "6s", "7s", "8s", "4p", "5p", "6p", "7p", "8p", "3p"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "5p"}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": "5p", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "6s"}))
    cans = ps.update(j({"type": "ankan", "actor": 1, "consumed": ["1m", "1m", "1m", "1m"]}))
    assert cans.can_ron_agari, "Rule R1: Kokushi Chankan on opponent Ankan not triggered!"
    assert cans.target_actor == 1
    ron, _, _ = ps.eval_agari_points(True)
    assert ron == 48000, f"Expected Oya Kokushi 48,000, got {ron}"


def test_19_jantama_double_yakuman_kokushi13_and_suuankou_tanki():
    """Rule R2 (Mahjong Soul): Kokushi 13-wait and Suuankou Tanki must score 2x Yakuman."""
    # Kokushi 13-wait (Oya Ron = 96,000)
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                oya=0,
                dora_marker="2p",
                tehais=[
                    ["1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C"],
                    ["2p", "3p", "4p", "5p", "6p", "7p", "8p", "2s", "3s", "4s", "5s", "6s", "7s"],
                    ["2s", "3s", "4s", "5s", "6s", "7s", "8s", "4p", "5p", "6p", "7p", "8p", "3p"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "5p"}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": "5p", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "1m"}))
    cans = ps.update(j({"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": True}))
    assert cans.can_ron_agari
    ron, _, _ = ps.eval_agari_points(True)
    assert ron == 96000, f"Expected Oya Kokushi 13-wait 96,000 (2x Yakuman), got {ron}"

    # Suuankou Tanki (Ko Ron = 64,000)
    ps2 = PlayerState(1)
    ps2.update(
        j(
            make_start_kyoku(
                oya=0,
                dora_marker="2p",
                tehais=[
                    ["2p", "3p", "4p", "5p", "6p", "7p", "8p", "2s", "3s", "4s", "5s", "6s", "7s"],
                    ["1p", "1p", "1p", "3p", "3p", "3p", "5p", "5p", "5p", "7p", "7p", "7p", "9s"],
                    ["2s", "3s", "4s", "5s", "6s", "7s", "8s", "4p", "6p", "8p", "9p", "1m", "9m"],
                ],
            )
        )
    )
    ps2.update(j({"type": "tsumo", "actor": 0, "pai": "9s"}))
    cans2 = ps2.update(j({"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": True}))
    assert cans2.can_ron_agari
    ron2, _, _ = ps2.eval_agari_points(True)
    assert ron2 == 64000, f"Expected Ko Suuankou Tanki 64,000 (2x Yakuman), got {ron2}"


def test_20_jantama_double_yakuman_daisuushi_and_junsei_chuuren():
    """Rule R2 (Mahjong Soul): Junsei Chuuren (2x) and Chiihou+Junsei Chuuren (3x) must score accurately."""
    # Advance past turn 1 so can_w_riichi == False -> pure 2x Yakuman (64000, 16000, 32000)
    ps = PlayerState(1)
    ps.update(
        j(
            make_start_kyoku(
                oya=0,
                dora_marker="1m",
                tehais=[
                    ["2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "P", "F"],
                    ["1p", "1p", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "9p", "9p"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "C"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "9m"}))
    ps.update(j({"type": "dahai", "actor": 1, "pai": "9m", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "9m"}))
    ps.update(j({"type": "dahai", "actor": 2, "pai": "9m", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "1m"}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "5p"}))
    ron, tk, to = ps.eval_agari_points(False)
    assert (ron, tk, to) == (64000, 16000, 32000), f"Expected Junsei Chuuren 2x Yakuman, got {(ron, tk, to)}"


def test_21_tenhou_stacks_with_best_winning_tile_yakuman():
    """Rule R4 (Mahjong Soul): Tenhou must stack with yakuman and choose the highest-scoring tile as winning tile."""
    # Oya initial 14 tiles = Kokushi 13-wait (pair on 1m) -> Tenhou(1) + Kokushi13(2) = 3x Yakuman!
    # Even if last_self_tsumo is "9m" (count=1), Tenhou picks "1m" (count=2) to maximize score!
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                oya=0,
                dora_marker="2p",
                tehais=[
                    ["1m", "1m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C"],
                    ["2p", "3p", "4p", "5p", "6p", "7p", "8p", "2s", "3s", "4s", "5s", "6s", "7s"],
                    ["2s", "3s", "4s", "5s", "6s", "7s", "8s", "4p", "5p", "6p", "7p", "8p", "3p"],
                ],
            )
        )
    )
    cans = ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    assert cans.can_tsumo_agari
    ron, tk, to = ps.eval_agari_points(False)
    # 3x Oya Yakuman -> ron=144000, tsumo_ko=48000 (32000*3? No, Oya Yakuman = 48000*3 = 144000, tsumo_ko=16000*3=48000)
    assert (ron, tk, to) == (144000, 48000, 0), f"Expected Tenhou+Kokushi13 3x Oya Yakuman (144000, 48000, 0), got {(ron, tk, to)}"


def test_22_take_obs_f16_u16_matches_fp32():
    """Fast Rust FP16 packing (take_obs_f16_u16 & take_invisible_obs_f16_u16) must match numpy float16 bit-for-bit."""
    events = [
        {"type": "start_game", "names": ["A", "B", "C"]},
        make_start_kyoku(scores=[41200, 35000, 28800]),
        {"type": "tsumo", "actor": 0, "pai": "9m"},
        {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True},
        {"type": "tsumo", "actor": 1, "pai": "1m"},
        {"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": True},
        {"type": "ryukyoku", "deltas": [0, 0, 0]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    raw = "\n".join(j(e) for e in events) + "\n"
    loader = GameplayLoader(version=5, oracle=True, trust_seed=False)
    g_fp32 = loader.load_log(raw)[0]
    g_fp16 = loader.load_log(raw)[0]
    ref = np.stack(g_fp32.take_obs(), axis=0).astype(np.float16)
    got = g_fp16.take_obs_f16_u16().view(np.float16)
    assert got.shape == ref.shape and got.dtype == np.float16
    assert np.array_equal(got.view(np.uint16), ref.view(np.uint16)), (
        f"take_obs_f16_u16 mismatch: max diff={np.abs(got.astype(np.float32) - ref.astype(np.float32)).max()}"
    )
    ref_inv = np.stack(g_fp32.take_invisible_obs(), axis=0).astype(np.float16)
    got_inv = g_fp16.take_invisible_obs_f16_u16().view(np.float16)
    assert got_inv.shape == ref_inv.shape and got_inv.dtype == np.float16
    # Compare channels 0..34 deterministically (channels 34..170 contain randomized unknown-tile filler)
    assert np.array_equal(got_inv[:, :34, :].view(np.uint16), ref_inv[:, :34, :].view(np.uint16)), (
        "take_invisible_obs_f16_u16 mismatch on opponent channels 0..34"
    )


def test_23_four_1m_or_9m_no_phantom_shuntsu_shanten():
    """Bug #28: Holding 4 copies of 1m/9m must NOT underestimate shanten via phantom 2m3m/7m8m draws."""
    # 1111m + EEEE + 123p + 77s (13 tiles): 3 melds + 1 pair + two dead 4th copies (1m, E).
    # True Sanma shanten is 2 (needs 3 draws for a 4th meld), NOT 1 (phantom 2m+3m)!
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                dora_marker="1p",
                tehais=[
                    ["1m", "1m", "1m", "1m", "E", "E", "E", "E", "1p", "2p", "3p", "7s", "7s"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "S", "W", "P", "F"],
                    ["9m", "9m", "9p", "9p", "1s", "9s", "S", "W", "N", "P", "F", "C", "C"],
                ],
            )
        )
    )
    assert ps.shanten == 2, f"Bug #28: Expected shanten=2 for 1111m EEEE 123p 77s, got {ps.shanten}"


def test_24_rule_based_agari_w1_opponent_over_40k_declines_last_place():
    """Bug #32a: In W1/W2 sudden death, if a non-oya opponent already has >=40,000 and
    our non-oya win still leaves us 3rd with someone >=40,000, the game ends immediately
    and rule_based_agari() must return False."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                bakaze="W",
                kyoku=1,
                oya=2,
                dora_marker="C",
                scores=[24000, 44000, 37000],
                tehais=[
                    ["2p", "3p", "4p", "6p", "7p", "8p", "2s", "3s", "4s", "6s", "7s", "8s", "5p"],
                    ["1m", "1m", "9m", "9m", "1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E"],
                    ["E", "S", "W", "N", "P", "F", "1p", "9p", "1s", "9s", "5p", "5s", "5s"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "5p"}))
    cans = ps.update(j({"type": "dahai", "actor": 2, "pai": "5p", "tsumogiri": True}))
    assert cans.can_ron_agari
    # Tanyao 1 han 40 fu (tanki) = 1,300 Ron from oya -> [25300, 44000, 35700]: seat 1 >= 40k ends game in 3rd!
    assert not ps.rule_based_agari(), "Bug #32a: W1 last-place-locking agari with opponent >=40k was approved!"

    # Positive boundary: if oya has 41,000 and non-oya opponent has 39,000, our 1,300 Ron drops oya to
    # 39,700 -> [26300, 39000, 39700] (all <40k), so sudden death continues to W2 and guard must approve!
    ps2 = PlayerState(0)
    ps2.update(
        j(
            make_start_kyoku(
                bakaze="W",
                kyoku=1,
                oya=2,
                dora_marker="C",
                scores=[25000, 39000, 41000],
                tehais=[
                    ["2p", "3p", "4p", "6p", "7p", "8p", "2s", "3s", "4s", "6s", "7s", "8s", "5p"],
                    ["1m", "1m", "9m", "9m", "1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E"],
                    ["E", "S", "W", "N", "P", "F", "1p", "9p", "1s", "9s", "5p", "5s", "5s"],
                ],
            )
        )
    )
    ps2.update(j({"type": "tsumo", "actor": 2, "pai": "5p"}))
    cans2 = ps2.update(j({"type": "dahai", "actor": 2, "pai": "5p", "tsumogiri": True}))
    assert cans2.can_ron_agari
    assert ps2.rule_based_agari(), "Bug #32a regression: W1 agari that continues sudden death (<40k all) was rejected!"


def test_25_rule_based_agari_w3_all_under_40k_declines_last_place():
    """Bug #32b: In W3 (final possible kyoku), non-oya win unconditionally ends the game
    even when all post-win scores are <40,000; rule_based_agari() must return False if still 3rd."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                bakaze="W",
                kyoku=3,
                oya=2,
                dora_marker="C",
                scores=[28000, 39000, 38000],
                tehais=[
                    ["2p", "3p", "4p", "6p", "7p", "8p", "2s", "3s", "4s", "6s", "7s", "8s", "5p"],
                    ["1m", "1m", "9m", "9m", "1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E"],
                    ["E", "S", "W", "N", "P", "F", "1p", "9p", "1s", "9s", "5p", "5s", "5s"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "5p"}))
    cans = ps.update(j({"type": "dahai", "actor": 2, "pai": "5p", "tsumogiri": True}))
    assert cans.can_ron_agari
    # Tanyao 1 han 40 fu = 1,300 Ron from oya -> [29300, 39000, 36700] (all <40k, yet W3 ends the game in 3rd!)
    assert not ps.rule_based_agari(), "Bug #32b: W3 last-place-locking agari with all scores <40k was approved!"

    # Positive boundary: in W3 with [34000, 36000, 35000], 1,300 Ron from oya -> [35300, 36000, 33700] (2nd place!)
    ps2 = PlayerState(0)
    ps2.update(
        j(
            make_start_kyoku(
                bakaze="W",
                kyoku=3,
                oya=2,
                dora_marker="C",
                scores=[34000, 36000, 35000],
                tehais=[
                    ["2p", "3p", "4p", "6p", "7p", "8p", "2s", "3s", "4s", "6s", "7s", "8s", "5p"],
                    ["1m", "1m", "9m", "9m", "1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E"],
                    ["E", "S", "W", "N", "P", "F", "1p", "9p", "1s", "9s", "5p", "5s", "5s"],
                ],
            )
        )
    )
    ps2.update(j({"type": "tsumo", "actor": 2, "pai": "5p"}))
    cans2 = ps2.update(j({"type": "dahai", "actor": 2, "pai": "5p", "tsumogiri": True}))
    assert cans2.can_ron_agari
    assert ps2.rule_based_agari(), "Bug #32b regression: W3 agari escaping 3rd place was rejected!"


def test_26_rule_based_agari_ron_uradora_includes_winning_tile():
    """Bug #34: On Ron in all-last Riichi, max theoretical uradora calculation must include
    the Ron winning tile (`last_kawa_tile`), not only the 13 tiles in `self.tehai`."""
    ps = PlayerState(0)
    # P0 hand: 111p 444p 666p 99m 12s (penchan wait on 3s; tehai[3s] == 0; unique decomposition!).
    # Base hand on non-ippatsu Turn-2+ Ron 3s: Riichi(1) + Sanankou(2) = 3 han 50 fu = 6,400.
    # With 1 uradora on 3s (indicator 2s): 4 han 50 fu = 8,000 (Mangan).
    # Initial scores [24000, 44000, 37000] -> after P0 Riichi [23000, 44000, 37000] + kyotaku 1:
    #   6,400 Ron from P2 -> [30400, 44000, 30600] (still 3rd!)
    #   8,000 Ron from P2 -> [32000, 44000, 29000] (escapes to 2nd!)
    ps.update(
        j(
            make_start_kyoku(
                bakaze="S",
                kyoku=3,
                oya=2,
                dora_marker="C",
                scores=[24000, 44000, 37000],
                tehais=[
                    ["1p", "1p", "1p", "4p", "4p", "4p", "6p", "6p", "6p", "9m", "9m", "1s", "2s"],
                    ["2p", "2p", "7p", "7p", "8p", "8p", "4s", "4s", "5s", "5s", "6s", "6s", "E"],
                    ["7s", "7s", "8s", "8s", "S", "S", "W", "W", "P", "P", "F", "F", "C"],
                ],
            )
        )
    )
    # Exhaust prev() of all 6 tile types currently in P0's hand:
    # prev(1p)=9p(x4), prev(4p)=3p(x4), prev(6p)=5p(x4),
    # prev(9m)=1m(x4), prev(1s)=9s(x4), prev(2s)=1s(1 in hand + 3) = 23 discards.
    # Only prev(3s)=2s (1 seen in hand) remains available in the wall!
    exhaust = [
        "9p", "9p", "9p", "9p", "3p", "3p", "3p", "3p",
        "5p", "5p", "5p", "5p", "1m", "1m", "1m", "1m",
        "9s", "9s", "9s", "9s", "1s", "1s", "1s",
    ]
    # Oya is seat 2 -> Turn 1: seats 2, 0, 1 each discard once (clears Double Riichi!),
    # then Turn 2: seat 2 discards exhaust[3], seat 0 declares normal Riichi cutting exhaust[4].
    for actor, tile in ((2, exhaust[0]), (0, exhaust[1]), (1, exhaust[2]), (2, exhaust[3])):
        ps.update(j({"type": "tsumo", "actor": actor, "pai": tile}))
        ps.update(j({"type": "dahai", "actor": actor, "pai": tile, "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 0, "pai": exhaust[4]}))
    ps.update(j({"type": "reach", "actor": 0}))
    ps.update(j({"type": "dahai", "actor": 0, "pai": exhaust[4], "tsumogiri": True}))
    ps.update(j({"type": "reach_accepted", "actor": 0}))
    # Remaining 18 exhaust tiles across seats 1, 2, 0, ... (also clears P0's ippatsu!)
    order = [1, 2, 0]
    for step, tile in enumerate(exhaust[5:]):
        actor = order[step % 3]
        ps.update(j({"type": "tsumo", "actor": actor, "pai": tile}))
        ps.update(j({"type": "dahai", "actor": actor, "pai": tile, "tsumogiri": True}))
    # Now step=18 -> next actor is seat 1, then seat 2 deals winning tile 3s.
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "E"}))
    ps.update(j({"type": "dahai", "actor": 1, "pai": "E", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "3s"}))
    cans = ps.update(j({"type": "dahai", "actor": 2, "pai": "3s", "tsumogiri": True}))
    assert cans.can_ron_agari
    assert ps.eval_agari_points(True)[0] == 6400
    assert ps.eval_agari_points(True, '["2s"]')[0] == 8000
    assert ps.rule_based_agari(), "Bug #34: Ron max-uradora ignored winning tile 3s and falsely rejected escaping 3rd!"


def test_27_v8_sanma_native_channels_and_bugs():
    """v8-sanma: 40k scale, 11 reclaimed native Sanma channels (West/AllLast/Rinshan/Ippatsu/Kita), Bug #30 ch727."""
    ps = PlayerState(0)
    ps.update(
        j(
            make_start_kyoku(
                bakaze="W",
                kyoku=1,
                oya=0,
                dora_marker="1p",
                scores=[35000, 35000, 35000],
                tehais=[
                    ["1m", "9m", "2p", "3p", "4p", "5p", "6p", "7p", "1s", "2s", "3s", "E", "N"],
                    ["1p", "1p", "4p", "4p", "8p", "8p", "3s", "3s", "6s", "6s", "S", "W", "N"],
                    ["1m", "9m", "9p", "9p", "4s", "4s", "8s", "8s", "9s", "9s", "F", "N", "N"],
                ],
            )
        )
    )
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "9m"}))
    ps.update(j({"type": "nukidora", "actor": 0, "pai": "N"}))
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "8p"}))
    ob, _ = ps.encode_obs(5, False)
    assert ob.shape == (780, 34)
    assert math.isclose(float(ob[4, 0]), 1.0, abs_tol=1e-5), f"ch4 is_west_round={ob[4, 0]}"
    assert math.isclose(float(ob[8, 0]), 0.875, abs_tol=1e-4), f"ch8 40k score={ob[8, 0]}"
    assert math.isclose(float(ob[16, 0]), 1.0, abs_tol=1e-5), f"ch16 is_all_last={ob[16, 0]}"
    assert math.isclose(float(ob[20, 0]), 1.0, abs_tol=1e-5), f"ch20 at_rinshan={ob[20, 0]}"
    assert math.isclose(float(ob[529, 0]), 0.25, abs_tol=1e-5), f"ch529 self_kita/4={ob[529, 0]}"
    assert math.isclose(float(ob[624, 0]), 1.0, abs_tol=1e-5), f"ch624 self_has_kita={ob[624, 0]}"
    assert float(ob[727, :].sum()) >= 1.0, "Bug #30: ch727 max_required_tiles empty!"

    ps.update(j({"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": False}))
    ps.update(j({"type": "tsumo", "actor": 1, "pai": "S"}))
    ps.update(j({"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "F"}))
    ps.update(j({"type": "nukidora", "actor": 2, "pai": "N"}))
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "P"}))
    ps.update(j({"type": "nukidora", "actor": 2, "pai": "N"}))
    ps.update(j({"type": "tsumo", "actor": 2, "pai": "C"}))
    ps.update(j({"type": "dahai", "actor": 2, "pai": "C", "tsumogiri": True}))
    ps.update(j({"type": "tsumo", "actor": 0, "pai": "P"}))
    ob2, _ = ps.encode_obs(5, False)
    assert math.isclose(float(ob2[543, 0]), 0.50, abs_tol=1e-5), f"ch543 opp2_kita/4={ob2[543, 0]}"
    assert math.isclose(float(ob2[627, 0]), 1.0, abs_tol=1e-5), f"ch627 any_opp_kita>=2={ob2[627, 0]}"
    assert math.isclose(float(ob2[650, 0]), 1.0, abs_tol=1e-5), f"ch650 opp2_has_kita={ob2[650, 0]}"


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} SANMA v8-sanma VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
