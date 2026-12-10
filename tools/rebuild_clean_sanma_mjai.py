#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Nagarashima (Nagarashima-Daisley)
# See tools/LICENSE-MIT for license details.
"""Direct, chronologically exact Tenhou Sanma XML -> MJAI converter & cleaner.

Eliminates ALL 6 catastrophic bugs found in the legacy XML -> tenhou6 -> MJAI pipeline:
  D1. 65.6% of Pons firing 1 turn early on unrelated discards (naki_caller desync)
  D2. 100% of South/West rounds having wrong bakaze/kyoku/oya/jikaze (seed[0] // 3 vs // 4)
  D3. 100% of P0-from-P2 calls having wrong target=1 instead of 2
  D4. 100% of Kan Doras (<DORA>) dropped
  D5. 74.1% of Kakans decoding the wrong tile copy (t5 % 3 vs (m >> 5) & 3)
  D6. 100% of Naki on Riichi discards losing turn sync
Also preserves `ura_markers` from `doraHaiUra` for exact Oracle reconstruction.

Reads directly from `db/sanma.db` (89,349 validated raw Tenhou Sanma Houou XMLs)
and outputs:
  1. `sanma_100k_v5clean.tar`   (all valid games, clean .mjson.gz)
  2. `sanma_elite_v5clean.tar`  (elite Houou winners matching target style centroid)
  3. `elite_houou_v5clean.json` (player list + verified true stats with reach -1000 & owari)
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sqlite3
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
TAG_RE = re.compile(r"<([A-Z]+)([^/>]*?)/?>")
ATTR_WHO_RE = re.compile(r'who="(\d+)"')
ATTR_M_RE = re.compile(r'm="(\d+)"')
ATTR_STEP_RE = re.compile(r'step="(\d+)"')
ATTR_HAI_RE = re.compile(r'hai="(\d+)"')
ATTR_SEED_RE = re.compile(r'seed="([^"]*)"')
ATTR_TEN_RE = re.compile(r'ten="([^"]*)"')
ATTR_OYA_RE = re.compile(r'oya="(\d+)"')
ATTR_SC_RE = re.compile(r'sc="([^"]*)"')
ATTR_FROM_RE = re.compile(r'fromWho="(\d+)"')
ATTR_URA_RE = re.compile(r'doraHaiUra="([^"]*)"')
ATTR_OWARI_RE = re.compile(r'owari="([^"]+)"')
ATTR_HAI_P_RE = [re.compile(rf'hai{p}="([^"]*)"') for p in range(3)]
ATTR_UN_RE = re.compile(r'n0="([^"]*)"\s+n1="([^"]*)"\s+n2="([^"]*)"')

TSUMO_MAP = {"T": 0, "U": 1, "V": 2}
DAHAI_MAP = {"D": 0, "E": 1, "F": 2}
HONORS = ("", "E", "S", "W", "N", "P", "F", "C")
BAKAZES = ("E", "S", "W", "N")

# Precompute 0..135 -> MJAI tile string for maximum speed
XML_TILE_TO_MJAI: list[str] = []
for _t in range(136):
    if _t == 16:
        XML_TILE_TO_MJAI.append("5mr")
    elif _t == 52:
        XML_TILE_TO_MJAI.append("5pr")
    elif _t == 88:
        XML_TILE_TO_MJAI.append("5sr")
    else:
        _kind = _t // 36
        _num = (_t % 36) // 4 + 1
        if _kind == 0:
            XML_TILE_TO_MJAI.append(f"{_num}m")
        elif _kind == 1:
            XML_TILE_TO_MJAI.append(f"{_num}p")
        elif _kind == 2:
            XML_TILE_TO_MJAI.append(f"{_num}s")
        else:
            XML_TILE_TO_MJAI.append(HONORS[_num])


def convert_xml_direct_to_mjai(xml_str: str) -> tuple[list[dict], list[str], list[int], dict]:
    """Convert raw Tenhou Sanma XML directly into chronologically exact MJAI events.

    Returns (events, names, final_scores, game_stats) and strictly enforces:
      - Exact hand tracking (every discard/call/kan/nukidora tile must exist in hand)
      - Exact pon/daiminkan tile & target matching last discard
      - Exact owari score conservation (with reach_accepted -1000 and 105k kyotaku)
    """
    tags = TAG_RE.findall(xml_str)
    names = ["", "", ""]
    got_un = False

    events: list[dict] = []
    in_kyoku = False

    # Strict verification state
    hands: list[list[int]] = [[], [], []]
    last_tsumo_xml: list[int | None] = [None, None, None]
    after_pon: list[bool] = [False, False, False]
    last_dahai: tuple[int, int] | None = None  # (actor, tile_xml)

    last_kyoku_scores = [35000, 35000, 35000]
    last_kyoku_deltas = [0, 0, 0]

    # Per-game seat stats for exact elite selection
    kyokus = [0, 0, 0]
    furo_kyokus = [0, 0, 0]
    furo_horas = [0, 0, 0]
    furo_houjuus = [0, 0, 0]
    riichi_kyokus = [0, 0, 0]
    riichi_horas = [0, 0, 0]
    riichi_houjuus = [0, 0, 0]
    horas = [0, 0, 0]
    houjuus = [0, 0, 0]
    nuki_exec = [0, 0, 0]
    nuki_disc = [0, 0, 0]
    k_furo = [False, False, False]
    k_riichi = [False, False, False]
    kan_events = 0
    dora_events = 0
    nuki_kan_in_kyoku = 0
    max_nuki_kan = 0
    ryukyoku_cnt = 0

    for tag, attrs in tags:
        if tag == "UN":
            if not got_un:
                m_un = ATTR_UN_RE.search(attrs)
                if m_un:
                    names = [unquote(m_un.group(i + 1)) for i in range(3)]
                events.append({"type": "start_game", "names": names})
                got_un = True
        elif tag == "INIT":
            if in_kyoku:
                events.append({"type": "end_kyoku"})
                if nuki_kan_in_kyoku > max_nuki_kan:
                    max_nuki_kan = nuki_kan_in_kyoku
            in_kyoku = True
            nuki_kan_in_kyoku = 0

            seed = [int(x) for x in ATTR_SEED_RE.search(attrs).group(1).split(",")]
            ten = [int(x) * 100 for x in ATTR_TEN_RE.search(attrs).group(1).split(",")][:3]
            oya = int(ATTR_OYA_RE.search(attrs).group(1))

            s0 = seed[0]
            bakaze_idx = s0 // 4
            kyoku_num = (s0 % 4) + 1
            if not (0 <= bakaze_idx <= 3 and 1 <= kyoku_num <= 3 and oya == (s0 % 4)):
                raise ValueError(f"Unexpected Sanma INIT seed[0]={s0} oya={oya}")

            hands = [[], [], []]
            tehais: list[list[str]] = []
            for p in range(3):
                hm = ATTR_HAI_P_RE[p].search(attrs)
                raw_h = [int(x) for x in hm.group(1).split(",")] if (hm and hm.group(1)) else []
                if len(raw_h) != 13:
                    raise ValueError(f"Expected 13 haipai tiles for seat {p}, got {len(raw_h)}")
                hands[p] = raw_h
                tehais.append([XML_TILE_TO_MJAI[t] for t in sorted(raw_h)])

            last_tsumo_xml = [None, None, None]
            after_pon = [False, False, False]
            last_dahai = None
            last_kyoku_scores = list(ten)
            last_kyoku_deltas = [0, 0, 0]
            k_furo = [False, False, False]
            k_riichi = [False, False, False]
            for p in range(3):
                kyokus[p] += 1

            events.append({
                "type": "start_kyoku",
                "bakaze": BAKAZES[bakaze_idx],
                "dora_marker": XML_TILE_TO_MJAI[seed[5]],
                "kyoku": kyoku_num,
                "honba": seed[1],
                "kyotaku": seed[2],
                "oya": oya,
                "scores": ten,
                "tehais": tehais,
            })

        elif tag in TSUMO_MAP:
            p = TSUMO_MAP[tag]
            t_xml = int(attrs.strip())
            hands[p].append(t_xml)
            last_tsumo_xml[p] = t_xml
            after_pon[p] = False
            events.append({"type": "tsumo", "actor": p, "pai": XML_TILE_TO_MJAI[t_xml]})

        elif tag in DAHAI_MAP:
            p = DAHAI_MAP[tag]
            t_xml = int(attrs.strip())
            hands[p].remove(t_xml)  # raises ValueError if desynced
            tsumogiri = (not after_pon[p]) and (last_tsumo_xml[p] == t_xml)
            after_pon[p] = False
            last_tsumo_xml[p] = None
            last_dahai = (p, t_xml)
            pai_str = XML_TILE_TO_MJAI[t_xml]
            if pai_str == "N":
                nuki_disc[p] += 1
            events.append({"type": "dahai", "actor": p, "pai": pai_str, "tsumogiri": tsumogiri})

        elif tag == "REACH":
            who = int(ATTR_WHO_RE.search(attrs).group(1))
            step = int(ATTR_STEP_RE.search(attrs).group(1))
            if step == 1:
                events.append({"type": "reach", "actor": who})
                if not k_riichi[who]:
                    k_riichi[who] = True
                    riichi_kyokus[who] += 1
            elif step == 2:
                events.append({"type": "reach_accepted", "actor": who})
                last_kyoku_deltas[who] -= 1000

        elif tag == "DORA":
            hai = int(ATTR_HAI_RE.search(attrs).group(1))
            dora_events += 1
            events.append({"type": "dora", "dora_marker": XML_TILE_TO_MJAI[hai]})

        elif tag == "N":
            who = int(ATTR_WHO_RE.search(attrs).group(1))
            m = int(ATTR_M_RE.search(attrs).group(1))
            if m & 0x4:
                raise ValueError("Unexpected chi in Sanma log")
            elif m & 0x8:
                # Pon
                t5 = (m >> 9) & 0x7F
                t_base = (t5 // 3) * 4
                r = t5 % 3
                unused = (m >> 5) & 0x3
                used = [t_base + i for i in range(4) if i != unused]
                called = used[r]
                consumed = [x for x in used if x != called]
                target = (who + (m & 3)) & 3
                if last_dahai is None or last_dahai != (target, called):
                    raise ValueError(f"Pon mismatch: last_dahai={last_dahai} vs ({target}, {called})")
                for c in consumed:
                    hands[who].remove(c)
                after_pon[who] = True
                last_tsumo_xml[who] = None
                if not k_furo[who]:
                    k_furo[who] = True
                    furo_kyokus[who] += 1
                events.append({
                    "type": "pon",
                    "actor": who,
                    "target": target,
                    "pai": XML_TILE_TO_MJAI[called],
                    "consumed": [XML_TILE_TO_MJAI[c] for c in consumed],
                })
            elif m & 0x10:
                # Kakan: added tile is bit 5..6 (NOT t5 % 3!)
                t5 = (m >> 9) & 0x7F
                t_base = (t5 // 3) * 4
                added_idx = (m >> 5) & 0x3
                pai = t_base + added_idx
                consumed = [t_base + i for i in range(4) if i != added_idx]
                hands[who].remove(pai)
                kan_events += 1
                nuki_kan_in_kyoku += 1
                events.append({
                    "type": "kakan",
                    "actor": who,
                    "pai": XML_TILE_TO_MJAI[pai],
                    "consumed": [XML_TILE_TO_MJAI[c] for c in consumed],
                })
            elif m & 0x20:
                # Nukidora
                hai = (m >> 8) & 0xFF
                hands[who].remove(hai)
                nuki_exec[who] += 1
                nuki_kan_in_kyoku += 1
                events.append({"type": "nukidora", "actor": who, "pai": "N"})
            else:
                # Ankan or Daiminkan
                hai = (m >> 8) & 0xFF
                t_base = (hai // 4) * 4
                from_rel = m & 3
                kan_events += 1
                nuki_kan_in_kyoku += 1
                if from_rel == 0:
                    consumed = [t_base + i for i in range(4)]
                    for c in consumed:
                        hands[who].remove(c)
                    events.append({
                        "type": "ankan",
                        "actor": who,
                        "consumed": [XML_TILE_TO_MJAI[c] for c in consumed],
                    })
                else:
                    target = (who + from_rel) & 3
                    called = hai
                    consumed = [t_base + i for i in range(4) if t_base + i != called]
                    if last_dahai is None or last_dahai != (target, called):
                        raise ValueError(f"Daiminkan mismatch: last_dahai={last_dahai} vs ({target}, {called})")
                    for c in consumed:
                        hands[who].remove(c)
                    after_pon[who] = False
                    last_tsumo_xml[who] = None
                    if not k_furo[who]:
                        k_furo[who] = True
                        furo_kyokus[who] += 1
                    events.append({
                        "type": "daiminkan",
                        "actor": who,
                        "target": target,
                        "pai": XML_TILE_TO_MJAI[called],
                        "consumed": [XML_TILE_TO_MJAI[c] for c in consumed],
                    })

        elif tag == "AGARI":
            who = int(ATTR_WHO_RE.search(attrs).group(1))
            from_who = int(ATTR_FROM_RE.search(attrs).group(1))
            sc = [int(x) * 100 for x in ATTR_SC_RE.search(attrs).group(1).split(",")]
            deltas = [sc[1], sc[3], sc[5]]
            for p in range(3):
                last_kyoku_deltas[p] += deltas[p]
            horas[who] += 1
            if k_furo[who]:
                furo_horas[who] += 1
            if k_riichi[who]:
                riichi_horas[who] += 1
            if from_who != who:
                houjuus[from_who] += 1
                if k_furo[from_who]:
                    furo_houjuus[from_who] += 1
                if k_riichi[from_who]:
                    riichi_houjuus[from_who] += 1
            ev = {"type": "hora", "actor": who, "target": from_who, "deltas": deltas}
            um = ATTR_URA_RE.search(attrs)
            if um and um.group(1):
                ev["ura_markers"] = [XML_TILE_TO_MJAI[int(x)] for x in um.group(1).split(",") if x]
            events.append(ev)

        elif tag == "RYUUKYOKU":
            ryukyoku_cnt += 1
            scm = ATTR_SC_RE.search(attrs)
            if scm:
                sc = [int(x) * 100 for x in scm.group(1).split(",")]
                deltas = [sc[1], sc[3], sc[5]]
            else:
                deltas = [0, 0, 0]
            for p in range(3):
                last_kyoku_deltas[p] += deltas[p]
            events.append({"type": "ryukyoku", "deltas": deltas})

    if in_kyoku:
        events.append({"type": "end_kyoku"})
        if nuki_kan_in_kyoku > max_nuki_kan:
            max_nuki_kan = nuki_kan_in_kyoku
    events.append({"type": "end_game"})

    # Verify exact owari score conservation (105,000 total with unclaimed kyotaku to top)
    final_scores = [last_kyoku_scores[p] + last_kyoku_deltas[p] for p in range(3)]
    s_tot = sum(final_scores)
    if s_tot < 105000:
        top = sorted(range(3), key=lambda p: (-final_scores[p], p))[0]
        final_scores[top] += 105000 - s_tot
    owari_m = ATTR_OWARI_RE.search(xml_str)
    if owari_m:
        owari_scores = [int(x) * 100 for x in owari_m.group(1).split(",")[0::2][:3]]
        if final_scores != owari_scores:
            raise ValueError(f"Owari mismatch: sim={final_scores} vs xml={owari_scores}")

    order = sorted(range(3), key=lambda p: (-final_scores[p], p))
    ranks = [0, 0, 0]
    for r_i, p in enumerate(order):
        ranks[p] = r_i

    stats = {
        "kyokus": kyokus,
        "furo_kyokus": furo_kyokus,
        "furo_horas": furo_horas,
        "furo_houjuus": furo_houjuus,
        "riichi_kyokus": riichi_kyokus,
        "riichi_horas": riichi_horas,
        "riichi_houjuus": riichi_houjuus,
        "horas": horas,
        "houjuus": houjuus,
        "nuki_exec": nuki_exec,
        "nuki_disc": nuki_disc,
        "ranks": ranks,
        "final_scores": final_scores,
        "kan_events": kan_events,
        "dora_events": dora_events,
        "max_nuki_kan": max_nuki_kan,
        "ryukyoku_cnt": ryukyoku_cnt,
    }
    return events, names, final_scores, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=BASE_DIR / "db" / "sanma.db")
    parser.add_argument("--out-all", type=Path, default=BASE_DIR / "sanma_100k_v5clean.tar")
    parser.add_argument("--out-elite", type=Path, default=BASE_DIR / "sanma_elite_v5clean.tar")
    parser.add_argument("--out-elite-json", type=Path, default=BASE_DIR / "elite_houou_v5clean.json")
    parser.add_argument("--limit", type=int, default=0, help="0 = all games")
    parser.add_argument("--dry-run", action="store_true", help="verify only, do not write tar")
    args = parser.parse_args()

    t0 = time.time()
    conn = sqlite3.connect(str(args.db))
    cur = conn.cursor()
    total_in_db = cur.execute("SELECT COUNT(*) FROM logs WHERE is_processed=1 AND was_error=0").fetchone()[0]
    target_n = args.limit if args.limit > 0 else total_in_db
    print(f"DB={args.db} | total={total_in_db:,} | target={target_n:,} | dry_run={args.dry_run}", flush=True)

    # First pass: convert & write all clean games into sanma_100k_v5clean.tar + collect exact player stats
    player_stats: dict[str, dict] = {}
    game_players: list[tuple[str, list[str]]] = []
    ok_cnt = 0
    err_cnt = 0
    err_types = Counter()
    tot_kan = 0
    tot_dora = 0
    tot_kyokus = 0
    tot_ryukyoku = 0
    max_nk = 0
    agg = Counter()

    query = "SELECT id, log FROM logs WHERE is_processed=1 AND was_error=0 ORDER BY id ASC"
    if args.limit > 0:
        query += f" LIMIT {args.limit}"

    tar_all = None if args.dry_run else tarfile.open(args.out_all, "w")
    try:
        for idx, (gid, blob) in enumerate(cur.execute(query), 1):
            try:
                xml_str = gzip.decompress(blob).decode("utf-8", errors="replace")
                events, names, final_scores, st = convert_xml_direct_to_mjai(xml_str)
            except Exception as e:
                err_cnt += 1
                err_types[type(e).__name__ + ": " + str(e)[:60]] += 1
                continue

            ok_cnt += 1
            tot_kan += st["kan_events"]
            tot_dora += st["dora_events"]
            tot_kyokus += st["kyokus"][0]
            tot_ryukyoku += st["ryukyoku_cnt"]
            if st["max_nuki_kan"] > max_nk:
                max_nk = st["max_nuki_kan"]

            game_players.append((gid, names))
            for p in range(3):
                agg["kyokus"] += st["kyokus"][p]
                agg["horas"] += st["horas"][p]
                agg["houjuus"] += st["houjuus"][p]
                agg["furo"] += st["furo_kyokus"][p]
                agg["furo_hora"] += st["furo_horas"][p]
                agg["furo_houjuu"] += st["furo_houjuus"][p]
                agg["riichi"] += st["riichi_kyokus"][p]
                agg["riichi_hora"] += st["riichi_horas"][p]
                agg["riichi_houjuu"] += st["riichi_houjuus"][p]
                agg["nuki_exec"] += st["nuki_exec"][p]
                agg["nuki_disc"] += st["nuki_disc"][p]

                nm = names[p]
                if nm and nm != "NoName":
                    ps = player_stats.get(nm)
                    if ps is None:
                        ps = {
                            "games": 0, "kyokus": 0, "horas": 0, "houjuus": 0,
                            "furo": 0, "furo_hora": 0, "furo_houjuu": 0,
                            "riichi": 0, "riichi_hora": 0, "riichi_houjuu": 0,
                            "rank_sum": 0, "ranks": [0, 0, 0], "score_sum": 0, "ouza_pt_sum": 0.0,
                        }
                        player_stats[nm] = ps
                    r = st["ranks"][p]
                    uma = (105.0, 0.0, -105.0)[r]
                    ps["games"] += 1
                    ps["kyokus"] += st["kyokus"][p]
                    ps["horas"] += st["horas"][p]
                    ps["houjuus"] += st["houjuus"][p]
                    ps["furo"] += st["furo_kyokus"][p]
                    ps["furo_hora"] += st["furo_horas"][p]
                    ps["furo_houjuu"] += st["furo_houjuus"][p]
                    ps["riichi"] += st["riichi_kyokus"][p]
                    ps["riichi_hora"] += st["riichi_horas"][p]
                    ps["riichi_houjuu"] += st["riichi_houjuus"][p]
                    ps["rank_sum"] += r + 1
                    ps["ranks"][r] += 1
                    ps["score_sum"] += st["final_scores"][p]
                    ps["ouza_pt_sum"] += uma + (st["final_scores"][p] - 35000) / 1000.0

            if tar_all is not None:
                raw_bytes = ("\n".join(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) for ev in events) + "\n").encode("utf-8")
                gz_bytes = gzip.compress(raw_bytes, compresslevel=3, mtime=0)
                ti = tarfile.TarInfo(name=f"{gid}.mjson.gz")
                ti.size = len(gz_bytes)
                ti.mtime = 0
                tar_all.addfile(ti, io.BytesIO(gz_bytes))

            if idx % 10000 == 0 or idx == target_n:
                dt = time.time() - t0
                print(f"  [{idx:,}/{target_n:,}] ok={ok_cnt:,} err={err_cnt} ({dt:.1f}s | {idx/max(dt,0.1):.0f} games/s)", flush=True)
    finally:
        if tar_all is not None:
            tar_all.close()

    k = max(1, agg["kyokus"])
    f = max(1, agg["furo"])
    r = max(1, agg["riichi"])
    nk = max(1, agg["nuki_exec"] + agg["nuki_disc"])
    print("\n=== CLEAN DIRECT XML -> MJAI SUMMARY ===")
    print(f"  OK={ok_cnt:,} | ERR={err_cnt} | Elapsed={time.time()-t0:.1f}s")
    if err_types:
        print("  Errors:", dict(err_types))
    print(f"  Kyokus={tot_kyokus:,} | Ryukyoku={tot_ryukyoku/max(1,tot_kyokus)*100:.2f}% | Kan={tot_kan:,} vs DoraEvents={tot_dora:,} | MaxNukiKan={max_nk}")
    print(f"  全体: 和了={agg['horas']/k*100:.2f}% 放銃={agg['houjuus']/k*100:.2f}% (差{(agg['horas']-agg['houjuus'])/k*100:+.2f}%)")
    print(f"  副露={agg['furo']/k*100:.2f}% (副露時和了={agg['furo_hora']/f*100:.2f}% / 放銃={agg['furo_houjuu']/f*100:.2f}%) | 立直={agg['riichi']/k*100:.2f}% (立直時和了={agg['riichi_hora']/r*100:.2f}%) | 北抜き={agg['nuki_exec']/nk*100:.2f}%")

    # Select elite Houou Sanma winners (balanced-to-menzen: avg_rank <= 1.96, furo <= 0.28, houjuu <= 0.145, games >= 30, ouza_pt > 0)
    elites = []
    for nm, ps in player_stats.items():
        if ps["games"] < 30 or ps["kyokus"] < 200:
            continue
        avg_rank = ps["rank_sum"] / ps["games"]
        ouza_ev = ps["ouza_pt_sum"] / ps["games"]
        furo_r = ps["furo"] / ps["kyokus"]
        riichi_r = ps["riichi"] / ps["kyokus"]
        hora_r = ps["horas"] / ps["kyokus"]
        houjuu_r = ps["houjuus"] / ps["kyokus"]
        furo_hora_r = ps["furo_hora"] / max(1, ps["furo"])
        if avg_rank <= 1.96 and ouza_ev > 0.0 and furo_r <= 0.28 and houjuu_r <= 0.145:
            elites.append({
                "name": nm,
                "games": ps["games"],
                "avg_rank": round(avg_rank, 4),
                "ouza_ev_pt": round(ouza_ev, 2),
                "hora_rate": round(hora_r, 4),
                "houjuu_rate": round(houjuu_r, 4),
                "furo_rate": round(furo_r, 4),
                "furo_hora_rate": round(furo_hora_r, 4),
                "riichi_rate": round(riichi_r, 4),
            })
    elites.sort(key=lambda x: (-x["ouza_ev_pt"], x["avg_rank"]))
    elite_names = {e["name"] for e in elites}
    print(f"  Elite Houou Winners (games>=30, rank<=1.96, furo<=28%, houjuu<=14.5%): {len(elites)} players")

    if not args.dry_run and elites:
        # Pack elite tar directly from sanma_100k_v5clean.tar (zero re-compression!)
        elite_gids = {f"{gid}.mjson.gz" for gid, nms in game_players if any(nm in elite_names for nm in nms)}
        packed = 0
        with tarfile.open(args.out_all, "r") as src, tarfile.open(args.out_elite, "w") as dst:
            for m in src.getmembers():
                if m.name in elite_gids:
                    data = src.extractfile(m).read()
                    ti = tarfile.TarInfo(name=m.name)
                    ti.size = len(data)
                    ti.mtime = 0
                    dst.addfile(ti, io.BytesIO(data))
                    packed += 1
        # Weighted average stats of selected elites
        w_k = sum(player_stats[e["name"]]["kyokus"] for e in elites)
        w_f = sum(player_stats[e["name"]]["furo"] for e in elites)
        w_r = sum(player_stats[e["name"]]["riichi"] for e in elites)
        w_g = sum(player_stats[e["name"]]["games"] for e in elites)
        summary = {
            "total_clean_games": ok_cnt,
            "elite_players_count": len(elites),
            "elite_seat_games": w_g,
            "packed_elite_tar_games": packed,
            "weighted_averages": {
                "avg_rank": round(sum(player_stats[e["name"]]["rank_sum"] for e in elites) / w_g, 4),
                "ouza_ev_pt": round(sum(player_stats[e["name"]]["ouza_pt_sum"] for e in elites) / w_g, 2),
                "hora_rate": round(sum(player_stats[e["name"]]["horas"] for e in elites) / w_k, 4),
                "houjuu_rate": round(sum(player_stats[e["name"]]["houjuus"] for e in elites) / w_k, 4),
                "furo_rate": round(w_f / w_k, 4),
                "furo_hora_rate": round(sum(player_stats[e["name"]]["furo_hora"] for e in elites) / max(1, w_f), 4),
                "riichi_rate": round(w_r / w_k, 4),
                "riichi_hora_rate": round(sum(player_stats[e["name"]]["riichi_hora"] for e in elites) / max(1, w_r), 4),
            },
            "player_names": [e["name"] for e in elites],
            "players": elites,
        }
        args.out_elite_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Saved: {args.out_all} ({args.out_all.stat().st_size/1e6:.1f}MB, {ok_cnt:,} games)")
        print(f"  Saved: {args.out_elite} ({args.out_elite.stat().st_size/1e6:.1f}MB, {packed:,} games)")
        print(f"  Saved: {args.out_elite_json} | Weighted={summary['weighted_averages']}")


if __name__ == "__main__":
    main()
