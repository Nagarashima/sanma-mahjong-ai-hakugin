#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Nagarashima (Nagarashima-Daisley)
"""Local Sanma MJAI Post-Game Review & Multi-Style HTML Report Generator (MIT License).

Reviews any 3-player MJAI log (.json or .json.gz) using one or more Hakugin models
(supports V8 EquivariantSanmaBrain, V7 HybridBrain, and V6/V5 ResNet checkpoints,
side-by-side multi-style comparison across all styles, plus Q-Ensemble mode).

Fair-Play Notice:
  For post-game review, study, and research ONLY. Do not use for real-time play assistance.

Examples:
  # Single model review + interactive HTML report (V8 flagship):
  python tools/review_sanma.py --log game.json.gz --player 0 \
      --model HakuginV8=hakugin-v8-boost1b-best.pth --html report.html

  # Side-by-side 3-style comparison + Ensemble (Ensemble3_V8_Final):
  python tools/review_sanma.py --log game.json.gz --player 0 \
      --model HakuginV8=hakugin-v8-boost1b-best.pth \
      --model ShionV8=shion-v8-elite-best.pth \
      --model KonpekiV8=konpeki-v8-elite-best.pth \
      --ensemble --html report_v8_ensemble.html
"""
from __future__ import annotations

import argparse
import gzip
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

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
TILE_TO_ID = {t: i for i, t in enumerate(TILE_NAMES)}
ACTION_LABELS = TILE_NAMES + [
    "立直", "北抜", "ポン", "カン", "和了", "流局", "パス",
]
WIND_JP = {"E": "東", "S": "南", "W": "西", "N": "北"}
TILE_JP = {
    "1m": "一萬", "9m": "九萬",
    "1p": "1筒", "2p": "2筒", "3p": "3筒", "4p": "4筒", "5p": "5筒",
    "6p": "6筒", "7p": "7筒", "8p": "8筒", "9p": "9筒", "5pr": "赤5筒",
    "1s": "1索", "2s": "2索", "3s": "3索", "4s": "4索", "5s": "5索",
    "6s": "6索", "7s": "7索", "8s": "8索", "9s": "9索", "5sr": "赤5索",
    "E": "東", "S": "南", "W": "西", "N": "北", "P": "白", "F": "發", "C": "中",
}


def fmt_action(aid: int) -> str:
    raw = ACTION_LABELS[aid] if 0 <= aid < len(ACTION_LABELS) else f"?{aid}"
    return TILE_JP.get(raw, raw)


def strip_prefix(sd: dict) -> dict:
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


def load_events(log_path: Path) -> list[dict]:
    if log_path.suffix == ".gz":
        with gzip.open(log_path, "rt", encoding="utf-8") as f:
            text = f.read().strip()
    else:
        text = log_path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def load_model(ckpt_path: Path, dev: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    brain, b_sd, dqn, d_sd, desc = build_model_from_ckpt(ck, is_oracle=False)
    brain.load_state_dict(b_sd)
    brain = brain.to(dev).eval()
    dqn.load_state_dict(d_sd)
    dqn = dqn.to(dev).eval()
    return brain, dqn, desc


def resolve_actual_action(events: list[dict], idx: int, pid: int, mask: np.ndarray) -> int | None:
    """Match the player's actual next MJAI event to action index 0..43.

    Mirrors `libriichi/src/dataset/gameplay.rs` for Double Ron and Ron-interrupted
    calls: scans consecutive `hora` events until `end_kyoku` for `actor == pid`,
    and returns `None` (rather than Pass `43`) if another player's Ron interrupted
    this player's call opportunity.
    """
    j = idx + 1
    while j < len(events) and events[j].get("type") in ("reach_accepted", "dora"):
        j += 1
    if j >= len(events):
        return None
    nxt = events[j]
    tp = nxt.get("type")
    act_actor = nxt.get("actor")

    aid: int | None = None
    if tp == "hora":
        k = j
        while k < len(events):
            ev_k = events[k]
            tp_k = ev_k.get("type")
            if tp_k == "end_kyoku" or tp_k != "hora":
                break
            if ev_k.get("actor") == pid:
                aid = 41
                break
            k += 1
        # If another player declared Ron and pid did not, any pon/daiminkan
        # opportunity was interrupted rather than actively passed -> return None.
    elif act_actor == pid:
        if tp == "dahai":
            aid = TILE_TO_ID.get(nxt.get("pai"))
        elif tp == "reach":
            aid = 37
        elif tp == "nukidora":
            aid = 38
        elif tp == "pon":
            aid = 39
        elif tp in ("daiminkan", "kakan", "ankan"):
            aid = 40
        elif tp == "ryukyoku":
            aid = 42
        elif tp == "tsumo" and mask[43]:
            aid = 43
    elif tp == "ryukyoku" and mask[42]:
        aid = 42
    elif mask[43] and tp not in ("end_kyoku", "end_game", "start_kyoku"):
        aid = 43

    if aid is not None and 0 <= aid < 44 and bool(mask[aid]):
        return aid
    return None


def extract_decisions(events: list[dict], pid: int) -> list[dict[str, Any]]:
    ps = PlayerState(pid)
    decisions: list[dict[str, Any]] = []
    kyoku_label = ""
    turn_cnt = 0
    doras: list[str] = []
    scores = [35000, 35000, 35000]
    tehai_list: list[str] = []

    for i, ev in enumerate(events):
        tp = ev.get("type")
        if tp == "start_kyoku":
            bakaze = WIND_JP.get(ev.get("bakaze", "E"), ev.get("bakaze", "E"))
            kyoku_label = f"{bakaze}{ev.get('kyoku', 1)}局 {ev.get('honba', 0)}本場"
            turn_cnt = 0
            doras = [ev.get("dora_marker", "?")]
            scores = list(ev.get("scores", [35000, 35000, 35000]))
            tehai_list = list(ev.get("tehais", [[], [], []])[pid])
        elif tp == "dora":
            doras.append(ev.get("dora_marker", "?"))
        elif tp == "tsumo" and ev.get("actor") == pid:
            turn_cnt += 1
            tehai_list.append(ev.get("pai", "?"))
        elif tp == "dahai" and ev.get("actor") == pid:
            p = ev.get("pai", "")
            if p in tehai_list:
                tehai_list.remove(p)
        elif tp == "nukidora" and ev.get("actor") == pid:
            if "N" in tehai_list:
                tehai_list.remove("N")
        elif tp in ("pon", "daiminkan", "ankan", "kakan") and ev.get("actor") == pid:
            for c in ev.get("consumed", []):
                if c in tehai_list:
                    tehai_list.remove(c)
            if tp == "kakan":
                p = ev.get("pai", "")
                if p in tehai_list:
                    tehai_list.remove(p)

        cans = ps.update(json.dumps(ev, separators=(",", ":")))
        if not cans.can_act:
            continue

        obs, mask = ps.encode_obs(5, False)
        n_legal = int(mask.sum())
        if n_legal < 2:
            continue  # Skip forced single-option moves

        actual = resolve_actual_action(events, i, pid, mask)
        if actual is None:
            continue

        trigger = tp
        if tp == "dahai":
            trigger = f"他家打 {TILE_JP.get(ev.get('pai', ''), ev.get('pai', ''))}"
        elif tp == "tsumo":
            trigger = f"ツモ {TILE_JP.get(ev.get('pai', ''), ev.get('pai', ''))}"

        decisions.append({
            "idx": len(decisions),
            "kyoku": kyoku_label,
            "turn": turn_cnt,
            "trigger": trigger,
            "doras": list(doras),
            "scores": list(scores),
            "hand": sorted(tehai_list, key=lambda x: TILE_TO_ID.get(x, 99)),
            "obs": obs,
            "mask": mask,
            "actual": actual,
        })
    return decisions


def build_ps_swap_indices(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact bit-for-bit Sanma p<->s permutation for version=5 obs (780, 34) and mask/Q (44,)."""
    ch = list(range(780))
    for a, b in ((5, 6), (31, 32), (530, 531), (537, 538), (544, 545)):
        ch[a], ch[b] = ch[b], ch[a]
    for base in (659, 693):
        for k in range(9):
            ch[base + 9 + k], ch[base + 18 + k] = ch[base + 18 + k], ch[base + 9 + k]
    col = list(range(34))
    for k in range(9):
        col[9 + k], col[18 + k] = col[18 + k], col[9 + k]
    act = list(range(44))
    for k in range(9):
        act[9 + k], act[18 + k] = act[18 + k], act[9 + k]
    act[35], act[36] = act[36], act[35]
    return (
        torch.tensor(ch, dtype=torch.long, device=device),
        torch.tensor(col, dtype=torch.long, device=device),
        torch.tensor(act, dtype=torch.long, device=device),
    )


@torch.inference_mode()
def evaluate_decisions(
    decisions: list[dict[str, Any]],
    models: dict[str, tuple[torch.nn.Module, torch.nn.Module, str]],
    dev: torch.device,
    temp: float = 0.20,
    use_ensemble: bool = False,
    use_tta: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    if not decisions:
        return {}
    obs_all = np.stack([d["obs"] for d in decisions], axis=0)
    msk_all = np.stack([d["mask"] for d in decisions], axis=0)
    N = len(decisions)
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    ch_p, col_p, act_p = build_ps_swap_indices(dev) if use_tta else (None, None, None)

    raw_q: dict[str, np.ndarray] = {}
    for name, (brain, dqn, _desc) in models.items():
        qs_list = []
        for s in range(0, N, 256):
            ob = torch.from_numpy(obs_all[s:s + 256]).to(dev, non_blocking=True)
            mk = torch.from_numpy(msk_all[s:s + 256]).to(dev, non_blocking=True)
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    phi = brain(ob)
            else:
                phi = brain(ob)
            q = dqn(phi.float(), mk)
            if use_tta:
                ob_sw = ob.index_select(1, ch_p).index_select(2, col_p)
                mk_sw = mk.index_select(1, act_p)
                if dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        phi_sw = brain(ob_sw)
                else:
                    phi_sw = brain(ob_sw)
                q_sw = dqn(phi_sw.float(), mk_sw).index_select(1, act_p)
                q = 0.5 * (q + q_sw)
            qs_list.append(q.cpu().numpy())
        raw_q[name] = np.concatenate(qs_list, axis=0)

    if use_ensemble and len(models) >= 2:
        # Mean-centered legal-action Q ensemble across styles
        ens = np.zeros((N, 44), dtype=np.float32)
        for q_arr in raw_q.values():
            q_clean = np.where(msk_all, q_arr, 0.0)
            q_mean = q_clean.sum(axis=-1, keepdims=True) / np.maximum(1, msk_all.sum(axis=-1, keepdims=True))
            ens += np.where(msk_all, q_arr - q_mean, -np.inf)
        raw_q["Ensemble"] = ens / len(models)

    out: dict[str, list[dict[str, Any]]] = {}
    for name, q_arr in raw_q.items():
        rows = []
        for i, d in enumerate(decisions):
            mk = d["mask"]
            q = q_arr[i]
            legal_ids = np.nonzero(mk)[0]
            q_legal = q[legal_ids]
            order = np.argsort(-q_legal)
            best_aid = int(legal_ids[order[0]])
            best_q = float(q_legal[order[0]])
            act_aid = d["actual"]
            act_q = float(q[act_aid])
            q_loss = max(0.0, best_q - act_q)

            # Softmax recommendation probabilities over legal actions
            logits = (q_legal - best_q) / temp
            probs = np.exp(np.clip(logits, -40.0, 0.0))
            probs = probs / max(1e-12, float(probs.sum()))
            top3 = [
                (int(legal_ids[k]), float(probs[k] * 100.0), float(q_legal[k] - best_q))
                for k in order[:3]
            ]
            act_pos = int(np.where(legal_ids == act_aid)[0][0])
            act_prob = float(probs[act_pos] * 100.0)
            rows.append({
                "best": best_aid,
                "actual": act_aid,
                "match": best_aid == act_aid,
                "q_loss": q_loss,
                "act_prob": act_prob,
                "top3": top3,
            })
        out[name] = rows
    return out


def render_html_report(
    out_path: Path,
    log_name: str,
    player_name: str,
    decisions: list[dict[str, Any]],
    results: dict[str, list[dict[str, Any]]],
    primary_model: str,
    blunder_thresh: float,
) -> None:
    model_names = list(results.keys())
    summary_cards = []
    for nm in model_names:
        rows = results[nm]
        n = max(1, len(rows))
        acc = sum(1 for r in rows if r["match"]) / n * 100.0
        blunders = sum(1 for r in rows if r["q_loss"] >= blunder_thresh)
        blunder_r = blunders / n * 100.0
        avg_loss = sum(r["q_loss"] for r in rows) / n
        summary_cards.append(
            f"<div class='card'><h3>{html.escape(nm)}</h3>"
            f"<div class='metric'><span>一致率</span><b>{acc:.1f}%</b></div>"
            f"<div class='metric'><span>悪手率 (ΔQ≥{blunder_thresh:.2f})</span><b>{blunder_r:.1f}% ({blunders})</b></div>"
            f"<div class='metric'><span>平均ΔQ損失</span><b>{avg_loss:.4f}</b></div></div>"
        )

    table_rows = []
    prim = results[primary_model]
    for i, d in enumerate(decisions):
        pr = prim[i]
        sev = "blunder" if pr["q_loss"] >= blunder_thresh else ("warn" if pr["q_loss"] >= blunder_thresh * 0.5 else "ok")
        hand_str = " ".join(TILE_JP.get(t, t) for t in d["hand"])
        dora_str = " ".join(TILE_JP.get(t, t) for t in d["doras"])
        model_cells = []
        for nm in model_names:
            r = results[nm][i]
            top_html = "<br>".join(
                f"<b>{html.escape(fmt_action(a))}</b> {p:.0f}% <small>({dq:+.3f})</small>"
                for a, p, dq in r["top3"]
            )
            badge = "✓" if r["match"] else f"Δ{r['q_loss']:.3f}"
            cls = "ok-cell" if r["match"] else ("bad-cell" if r["q_loss"] >= blunder_thresh else "mid-cell")
            model_cells.append(f"<td class='{cls}'><div class='badge'>{badge}</div>{top_html}</td>")

        table_rows.append(
            f"<tr class='row-{sev}' data-loss='{pr['q_loss']:.4f}'>"
            f"<td>{html.escape(d['kyoku'])}<br><small>{d['turn']}巡 / {html.escape(d['trigger'])}</small><br><small>ドラ表:{html.escape(dora_str)}</small></td>"
            f"<td class='hand'>{html.escape(hand_str)}</td>"
            f"<td class='actual'><b>{html.escape(fmt_action(d['actual']))}</b><br><small>推奨度 {pr['act_prob']:.0f}%</small></td>"
            + "".join(model_cells)
            + "</tr>"
        )

    headers = "".join(f"<th>{html.escape(nm)}</th>" for nm in model_names)
    doc = f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8">
<title>Hakugin 三麻牌譜検討 - {html.escape(log_name)}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0f141a; color:#e6edf3; margin:20px; }}
h1 {{ font-size:1.35rem; margin-bottom:4px; }}
.sub {{ color:#8b949e; margin-bottom:16px; font-size:0.9rem; }}
.cards {{ display:flex; gap:12px; flex-wrap:wrap; margin-bottom:18px; }}
.card {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px 16px; min-width:210px; }}
.card h3 {{ margin:0 0 8px 0; color:#79c0ff; font-size:1rem; }}
.metric {{ display:flex; justify-content:space-between; margin:4px 0; font-size:0.9rem; }}
.controls {{ margin-bottom:12px; display:flex; gap:10px; align-items:center; }}
button {{ background:#21262d; color:#e6edf3; border:1px solid #30363d; border-radius:6px; padding:6px 12px; cursor:pointer; }}
button:hover {{ background:#30363d; }}
table {{ width:100%; border-collapse:collapse; font-size:0.86rem; background:#161b22; }}
th, td {{ border:1px solid #30363d; padding:8px; vertical-align:top; text-align:left; }}
th {{ background:#1f2630; position:sticky; top:0; }}
.hand {{ font-family: monospace; max-width:280px; }}
.actual {{ white-space:nowrap; }}
.badge {{ font-weight:bold; font-size:0.78rem; margin-bottom:3px; }}
.ok-cell .badge {{ color:#3fb950; }}
.mid-cell .badge {{ color:#d29922; }}
.bad-cell {{ background:rgba(248,81,73,0.12); }}
.bad-cell .badge {{ color:#f85149; }}
</style></head><body>
<h1>Hakugin 三麻牌譜検討レポート</h1>
<div class="sub">牌譜: {html.escape(log_name)} | 対象席: {html.escape(player_name)} | 評価局面数: {len(decisions)} (強制1択除外) | 基準モデル: {html.escape(primary_model)}</div>
<div class="cards">{''.join(summary_cards)}</div>
<div class="controls">
  <button onclick="filterRows('all')">全局面 ({len(decisions)})</button>
  <button onclick="filterRows('blunder')">悪手のみ (ΔQ ≥ {blunder_thresh:.2f})</button>
  <button onclick="filterRows('warn')">疑問手以上 (ΔQ ≥ {blunder_thresh*0.5:.2f})</button>
</div>
<table><thead><tr><th>局 / 巡目</th><th>手牌</th><th>実戦</th>{headers}</tr></thead>
<tbody id="tbody">{''.join(table_rows)}</tbody></table>
<script>
function filterRows(mode) {{
  document.querySelectorAll('#tbody tr').forEach(tr => {{
    if (mode === 'all') tr.style.display = '';
    else if (mode === 'blunder') tr.style.display = tr.classList.contains('row-blunder') ? '' : 'none';
    else tr.style.display = (tr.classList.contains('row-blunder') || tr.classList.contains('row-warn')) ? '' : 'none';
  }});
}}
</script></body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Hakugin local Sanma MJAI post-game reviewer.")
    ap.add_argument("--log", required=True, help="Path to Sanma MJAI log (.json or .json.gz)")
    ap.add_argument("--player", type=int, default=0, choices=[0, 1, 2], help="Seat index (0, 1, or 2)")
    ap.add_argument(
        "--model", action="append", required=True,
        help="Model spec as NAME=PATH_TO_PTH (repeatable for multi-style comparison)",
    )
    ap.add_argument("--ensemble", action="store_true", help="Also compute multi-model Q-Ensemble column")
    ap.add_argument("--blunder", type=float, default=0.15, help="Delta-Q threshold for blunder marking")
    ap.add_argument("--top-k", type=int, default=10, help="Show top-K worst mistakes in terminal")
    ap.add_argument("--tta", action="store_true", help="Enable exact p<->s Test-Time Augmentation (2x views)")
    ap.add_argument("--html", type=str, default="", help="Optional output path for interactive HTML report")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    log_path = Path(args.log)
    events = load_events(log_path)
    names = events[0].get("names", ["P0", "P1", "P2"]) if events and events[0].get("type") == "start_game" else ["P0", "P1", "P2"]
    player_name = f"{names[args.player]} (seat {args.player})"

    models = {}
    for spec in args.model:
        if "=" in spec:
            nm, p_str = spec.split("=", 1)
        else:
            p_str = spec
            nm = Path(p_str).stem
        b, d, desc = load_model(Path(p_str), dev)
        models[nm] = (b, d, desc)
        print(f"Loaded {nm}: {desc} ({dev})")

    decisions = extract_decisions(events, args.player)
    if not decisions:
        print("No multi-choice decisions found in log.")
        return

    results = evaluate_decisions(decisions, models, dev, use_ensemble=args.ensemble, use_tta=args.tta)
    primary = "Ensemble" if (args.ensemble and "Ensemble" in results) else next(iter(results))

    print(f"\n=== Hakugin Review Summary ({log_path.name} | {player_name} | {len(decisions)} decisions) ===")
    for nm, rows in results.items():
        n = len(rows)
        acc = sum(1 for r in rows if r["match"]) / n * 100.0
        bl = sum(1 for r in rows if r["q_loss"] >= args.blunder)
        avg_l = sum(r["q_loss"] for r in rows) / n
        print(f"  {nm:16s} | 一致率={acc:5.1f}% | 悪手(ΔQ≥{args.blunder:.2f})={bl:3d} ({bl/n*100:4.1f}%) | 平均ΔQ損失={avg_l:.4f}")

    prim_rows = results[primary]
    ranked = sorted(range(len(decisions)), key=lambda i: -prim_rows[i]["q_loss"])[:args.top_k]
    print(f"\n--- Top {len(ranked)} Blunders ({primary}) ---")
    for rank_i, di in enumerate(ranked, 1):
        d = decisions[di]
        r = prim_rows[di]
        if r["q_loss"] <= 1e-6:
            break
        top_s = ", ".join(f"{fmt_action(a)}({p:.0f}%)" for a, p, _ in r["top3"])
        print(f"  #{rank_i:2d} [{d['kyoku']} {d['turn']}巡] 実戦={fmt_action(d['actual'])} -> 推奨={top_s} | ΔQ={r['q_loss']:.4f}")

    if args.html:
        out_html = Path(args.html)
        render_html_report(out_html, log_path.name, player_name, decisions, results, primary, args.blunder)
        print(f"\nSaved interactive HTML report -> {out_html}")


if __name__ == "__main__":
    main()
