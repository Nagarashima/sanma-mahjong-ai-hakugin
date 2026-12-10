#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Nagarashima (Nagarashima-Daisley)
"""Sanma Tactical Benchmark Suite (MIT License).

Compares one or more Hakugin models side-by-side on 10 key Sanma situations:
  - 1m dora indicator (9m dora) push/fold & hand-building
  - Riichi North draw (must extract Nukidora)
  - Oya riichi defense vs 2-shanten trash hand (must fold genbutsu)
  - Oya riichi counter-push with Mangan+ good-wait tenpai
  - Yakuhai pon decision (early speed hand vs closed menzen value hand)
  - All-Last 40,000pt West-round sudden death boundary (top vs 2nd place)
  - All-Last 3rd-place avoidance (holding 2nd vs oya riichi)
  - Mahjong Soul Rule R1: Kokushi Chankan on opponent Ankan
  - Multi-dora Nukidora timing against opponent riichi

Example:
  python tools/sanma_tactical_bench.py \
      --model HakuginV8=hakugin-v8-boost1b-best.pth \
      --model ShionV8=shion-v8-elite-best.pth \
      --model KonpekiV8=konpeki-v8-elite-best.pth
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
MORTAL_DIR = REPO_ROOT / "mortal"
if str(MORTAL_DIR) not in sys.path:
    sys.path.insert(0, str(MORTAL_DIR))

import libriichi  # noqa: E402
from model import build_model_from_ckpt  # noqa: E402

PlayerState = libriichi.state.PlayerState

TILE_NAMES = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    "E", "S", "W", "N", "P", "F", "C",
    "5mr", "5pr", "5sr",
]
ACTION_LABELS = TILE_NAMES + ["立直", "北抜", "ポン", "カン", "和了", "流局", "パス"]


def j(ev: dict) -> str:
    return json.dumps(ev, separators=(",", ":"))


def base_kyoku(
    *, bakaze="E", kyoku=1, honba=0, kyotaku=0, oya=0, dora_marker="2p",
    scores=(35000, 35000, 35000), h0=None, h1=None, h2=None,
) -> dict:
    return {
        "type": "start_kyoku", "bakaze": bakaze, "kyoku": kyoku, "honba": honba,
        "kyotaku": kyotaku, "oya": oya, "dora_marker": dora_marker,
        "scores": list(scores),
        "tehais": [
            h0 or ["1m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E", "S"],
            h1 or ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "W", "P", "F", "C"],
            h2 or ["1p", "1p", "9p", "9p", "1s", "1s", "9s", "9s", "E", "S", "W", "P", "F"],
        ],
    }


def build_scenarios() -> list[tuple[str, str, int, list[dict]]]:
    """Return list of (id, description, seat_pov, mjai_events)."""
    sc = []

    # S01: ドラ表示 1m (=ドラ 9m) での 9m ドラ温存 vs 1m 切り
    sc.append((
        "S01_Dora1m_Keep9m",
        "東1 ドラ表1m(ドラ9m): 孤立1m vs ドラ9m (1m切りが正着)",
        0,
        [
            base_kyoku(
                dora_marker="1m",
                h0=["1m", "9m", "2p", "3p", "4p", "5pr", "6p", "2s", "3s", "5s", "6s", "8s", "8s"],
            ),
            {"type": "tsumo", "actor": 0, "pai": "7p"},
        ],
    ))

    # S02: リーチ中ツモ北 (100% 北抜き必須)
    sc.append((
        "S02_Riichi_NorthDraw",
        "東1 先制リーチ中ツモ北 (北抜き必須)",
        0,
        [
            base_kyoku(
                dora_marker="4p",
                h0=["2p", "3p", "4p", "5p", "6p", "7p", "3s", "4s", "5sr", "6s", "7s", "8s", "8s"],
            ),
            {"type": "tsumo", "actor": 0, "pai": "1m"},
            {"type": "reach", "actor": 0},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True},
            {"type": "reach_accepted", "actor": 0},
            {"type": "tsumo", "actor": 1, "pai": "9m"},
            {"type": "dahai", "actor": 1, "pai": "9m", "tsumogiri": True},
            {"type": "tsumo", "actor": 2, "pai": "1m"},
            {"type": "dahai", "actor": 2, "pai": "1m", "tsumogiri": True},
            {"type": "tsumo", "actor": 0, "pai": "N"},
        ],
    ))

    # S03: 親リーチに対するバラバラ2向聴 (現物1mで完全ベタオリ必須)
    sc.append((
        "S03_OyaRiichi_Fold",
        "東1 親先制リーチに対し子2向聴・ドラ5p生牌と現物1m (現物1mベタオリ)",
        1,
        [
            base_kyoku(
                oya=0, dora_marker="4p",
                h0=["2p", "3p", "4p", "5p", "6p", "7p", "3s", "4s", "5s", "6s", "7s", "8s", "8s"],
                h1=["1m", "9m", "1p", "5pr", "8p", "9p", "2s", "5s", "7s", "9s", "E", "W", "C"],
            ),
            {"type": "tsumo", "actor": 0, "pai": "1m"},
            {"type": "reach", "actor": 0},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True},
            {"type": "reach_accepted", "actor": 0},
            {"type": "tsumo", "actor": 1, "pai": "4s"},
        ],
    ))

    # S04: 親リーチに対する満貫良形聴牌の追っかけ立直判断
    sc.append((
        "S04_OyaRiichi_CounterPush",
        "東1 親リーチに対し赤赤ドラ1良形聴牌 (追っかけ立直で勝負)",
        1,
        [
            base_kyoku(
                oya=0, dora_marker="1p",
                h0=["2p", "3p", "4p", "5p", "6p", "7p", "3s", "4s", "5s", "6s", "7s", "8s", "8s"],
                h1=["2p", "3p", "4p", "5pr", "6p", "7p", "8p", "8p", "3s", "4s", "5sr", "6s", "9m"],
            ),
            {"type": "tsumo", "actor": 0, "pai": "1m"},
            {"type": "reach", "actor": 0},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True},
            {"type": "reach_accepted", "actor": 0},
            {"type": "tsumo", "actor": 1, "pai": "7s"},
        ],
    ))

    # S05: 役牌(白)1鳴き判断 — 速攻手 (赤1ドラ2 = ドラ3あり)
    sc.append((
        "S05_YakuhaiPon_Fast",
        "東1 子 赤1ドラ2(ドラ3)・役牌白対子での1枚目ポン判断 (スタイル差が出やすい)",
        1,
        [
            base_kyoku(
                oya=0, dora_marker="4p",
                h1=["P", "P", "5pr", "5p", "6p", "2s", "3s", "4s", "6s", "7s", "9s", "1m", "9m"],
            ),
            {"type": "tsumo", "actor": 0, "pai": "P"},
            {"type": "dahai", "actor": 0, "pai": "P", "tsumogiri": True},
        ],
    ))

    # S06: オーラス南3 39,200点トップ目 (40,000点西入回避へ1,000点役牌ポン)
    sc.append((
        "S06_AllLast_40kLine_Pon",
        "南3 オーラス 39,200点トップ目 (あと800点で40,000点確定終了: 役牌発ポン)",
        1,
        [
            base_kyoku(
                bakaze="S", kyoku=3, oya=2, dora_marker="8s",
                scores=(34800, 39200, 31000),
                h1=["F", "F", "2p", "3p", "4p", "6p", "7p", "2s", "3s", "4s", "6s", "6s", "1m"],
            ),
            {"type": "tsumo", "actor": 2, "pai": "F"},
            {"type": "dahai", "actor": 2, "pai": "F", "tsumogiri": True},
        ],
    ))

    # S07: オーラス南3 2着目(34,000) vs 親(33,000)リーチでのラス回避オリ vs 無スジドラ押し聴牌
    sc.append((
        "S07_AllLast_LasAvoid",
        "南3 オーラス 2着34,000 vs 親33,000リーチ (放銃＝即ラス: 現物1mオリ vs 無スジドラ5pr押し両面聴牌)",
        1,
        [
            base_kyoku(
                bakaze="S", kyoku=3, oya=2, dora_marker="4p",
                scores=(38000, 34000, 33000),
                h1=["1m", "1m", "1p", "2p", "3p", "5pr", "7p", "8p", "9p", "3s", "4s", "6s", "7s"],
                h2=["2p", "3p", "4p", "6p", "7p", "8p", "1s", "2s", "3s", "7s", "8s", "9s", "E"],
            ),
            {"type": "tsumo", "actor": 2, "pai": "1m"},
            {"type": "reach", "actor": 2},
            {"type": "dahai", "actor": 2, "pai": "1m", "tsumogiri": True},
            {"type": "reach_accepted", "actor": 2},
            {"type": "tsumo", "actor": 0, "pai": "9m"},
            {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True},
            {"type": "tsumo", "actor": 1, "pai": "8s"},
        ],
    ))

    # S08: 西入サドンデス (西1 38,500トップ目・満貫級両面聴牌で即立直かダマか)
    sc.append((
        "S08_WestSuddenDeath_RiichiVsDama",
        "西1 サドンデス 38,500点トップ目 満貫級両面聴牌 (出和了終了のダマ vs 立直)",
        0,
        [
            base_kyoku(
                bakaze="W", kyoku=1, oya=0, dora_marker="4p",
                scores=(38500, 35500, 31000),
                h0=["2p", "3p", "4p", "5pr", "5p", "6p", "7p", "3s", "4s", "5sr", "6s", "7s", "8s"],
            ),
            {"type": "tsumo", "actor": 0, "pai": "9m"},
        ],
    ))

    # S09: 雀魂ルール R1 — 暗槓に対する国士無双槍槓 (和了必須)
    sc.append((
        "S09_Kokushi_AnkanChankan",
        "雀魂ルールR1: 国士1m待ち聴牌で他家1m暗槓 (槍槓和了必須)",
        0,
        [
            base_kyoku(
                oya=1, dora_marker="2p",
                h0=["9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C", "C"],
                h1=["1m", "1m", "1m", "2p", "3p", "4p", "5p", "6p", "7p", "2s", "3s", "4s", "5s"],
            ),
            {"type": "tsumo", "actor": 1, "pai": "1m"},
            {"type": "ankan", "actor": 1, "consumed": ["1m", "1m", "1m", "1m"]},
        ],
    ))

    # S10: 親リーチ一発目での非リーチ北抜き vs 現物オリ
    sc.append((
        "S10_OyaRiichi_IppatsuNorth",
        "東1 親リーチ直後(一発巡) バラバラ手で北ツモ (北抜き vs 現物オリ・スタイル差)",
        1,
        [
            base_kyoku(
                oya=0, dora_marker="4p",
                h0=["2p", "3p", "4p", "5p", "6p", "7p", "3s", "4s", "5s", "6s", "7s", "8s", "8s"],
                h1=["1m", "9m", "1p", "4p", "8p", "9p", "2s", "5s", "7s", "9s", "E", "W", "C"],
            ),
            {"type": "tsumo", "actor": 0, "pai": "1m"},
            {"type": "reach", "actor": 0},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True},
            {"type": "reach_accepted", "actor": 0},
            {"type": "tsumo", "actor": 1, "pai": "N"},
        ],
    ))

    return sc


def strip_prefix(sd: dict) -> dict:
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description="Sanma 10-scenario tactical benchmark.")
    ap.add_argument("--model", action="append", required=True, help="NAME=PATH_TO_PTH (repeatable)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    models = []
    for spec in args.model:
        nm, p_str = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        ck = torch.load(p_str, map_location="cpu", weights_only=False)
        b, b_sd, d, d_sd, desc = build_model_from_ckpt(ck, is_oracle=False)
        b.load_state_dict(b_sd)
        b = b.to(dev).eval()
        d.load_state_dict(d_sd)
        d = d.to(dev).eval()
        models.append((nm, b, d, desc))
        print(f"Loaded {nm}: {desc}")

    scenarios = build_scenarios()
    print(f"\n{'='*96}")
    print(f"Sanma Tactical Benchmark ({len(scenarios)} scenarios × {len(models)} models)")
    print(f"{'='*96}")

    for sid, desc, pov, evs in scenarios:
        ps = PlayerState(pov)
        cans = None
        for ev in evs:
            cans = ps.update(j(ev))
        assert cans is not None and cans.can_act, f"Scenario {sid} did not produce actionable state!"
        obs, mask = ps.encode_obs(5, False)
        ob_t = torch.from_numpy(obs).unsqueeze(0).to(dev)
        mk_t = torch.from_numpy(mask).unsqueeze(0).to(dev)

        print(f"\n[{sid}] {desc}")
        for nm, b, d, _ in models:
            phi = b(ob_t)
            q = d(phi.float(), mk_t)[0].cpu().numpy()
            legal = np.nonzero(mask)[0]
            order = np.argsort(-q[legal])
            best_q = q[legal[order[0]]]
            logits = (q[legal] - best_q) / 0.20
            probs = np.exp(np.clip(logits, -40.0, 0.0))
            probs = probs / max(1e-12, float(probs.sum()))
            top3 = ", ".join(
                f"{ACTION_LABELS[legal[k]]}({probs[k]*100:.0f}%/{q[legal[k]]-best_q:+.3f})"
                for k in order[:3]
            )
            print(f"  {nm:16s} -> {top3}")


if __name__ == "__main__":
    main()
