#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Nagarashima (Nagarashima-Daisley)
"""Apply (or revert) the libriichi v6-turbo Sanma patch cleanly.

Changes applied to `libriichi/src/`:
  1. `state/obs_repr.rs`: score normalization cap 30,000 -> 40,000 (Sanma West-round line)
  2. `state/obs_repr.rs`: kyoku progress scalar /7 -> /8 (3-player East/South/West)
  3. `algo/sp/calc.rs`  : SHANTEN_THRES 3 -> 2 (5.5x faster 3-shanten encoding; 0/1/2-shanten DP untouched)

Use `v6-turbo` for legacy `Hakugin_V7_*` / `V6_*` weights. Note that `libriichi/` in this repository
is configured to `v8-sanma` by default; run `python tools/apply_v8_patch.py --revert` first before
toggling `v6-turbo`.

Usage:
  python tools/apply_v8_patch.py --revert    # step 1: revert default v8-sanma -> v5.2-fast
  python tools/apply_v6_patch.py             # step 2: switch v5.2-fast -> v6-turbo
  python tools/apply_v6_patch.py --revert    # restore v5.2-fast
"""
from __future__ import annotations

import argparse
from pathlib import Path

PATCHES = [
    (
        "libriichi/src/state/obs_repr.rs",
        "let v = score.clamp(0, 30_000) as f32 / 30_000.;",
        "let v = score.clamp(0, 40_000) as f32 / 40_000.;",
    ),
    (
        "libriichi/src/state/obs_repr.rs",
        "let n = (state.bakaze.as_u8() - tu8!(E)).min(1) * 4 + state.kyoku;\n            IntegerEncoder::new(n as usize, 7)",
        "let n = (state.bakaze.as_u8() - tu8!(E)).min(2) * 3 + state.kyoku;\n            IntegerEncoder::new(n as usize, 8)",
    ),
    (
        "libriichi/src/algo/sp/calc.rs",
        "const SHANTEN_THRES: i8 = 3;",
        "const SHANTEN_THRES: i8 = 2;",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Toggle libriichi between v5.2-fast and v6-turbo.")
    ap.add_argument("--revert", action="store_true", help="Revert from v6-turbo back to v5.2-fast.")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    obs_txt = (repo_root / "libriichi/src/state/obs_repr.rs").read_text(encoding="utf-8")
    if "self.idx + 2 * 34" in obs_txt:
        raise RuntimeError(
            "libriichi/ is currently configured for v8-sanma. "
            "Run 'python tools/apply_v8_patch.py --revert' first before using apply_v6_patch.py."
        )
    changed = 0
    for rel, v5_str, v6_str in PATCHES:
        p = repo_root / rel
        txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
        src, dst = (v6_str, v5_str) if args.revert else (v5_str, v6_str)
        if dst in txt and src not in txt:
            continue
        if txt.count(src) != 1:
            raise RuntimeError(f"Expected 1 match in {rel}, found {txt.count(src)}")
        p.write_text(txt.replace(src, dst, 1), encoding="utf-8", newline="\n")
        changed += 1

    mode = "v5.2-fast" if args.revert else "v6-turbo"
    print(f"OK: libriichi source is now configured for {mode} ({changed} hunk(s) updated).")


if __name__ == "__main__":
    main()
