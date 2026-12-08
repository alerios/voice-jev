#!/usr/bin/env python3
"""Choice-order sensitivity: the same choice questions with the candidates in the original and the reversed order.

  python3 docs/bench/order_sensitivity.py "Setup name" original.json reversed.json [more triples ...]

Reads two run files per setup (run_matrix.py / run_local_tiny.py output), scores the choice questions with
summarize.score_clip and writes results-2026-12-08-order.csv (one row per setup, clip and order); prints the comparison.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import summarize

HERE = Path(__file__).resolve().parent
OUT = HERE / "results-2026-12-08-order.csv"
FIELDS = ["vendor", "order", "clip", "question", "answer", "correct", "p_correct", "ms"]


def choice_rows(vendor: str, order: str, path: Path) -> list[dict]:
    import json
    rows = []
    for rec in json.loads(path.read_text()):
        r = summarize.score_clip(vendor, rec["clip"], int(rec["meta"]["vendor_ms"]), rec["answers"])[0]  # the choice row
        rows.append({"order": order, **r})
    return rows


def main(argv: list[str]) -> None:
    if not argv or len(argv) % 3:
        sys.exit(__doc__)
    rows = []
    for i in range(0, len(argv), 3):
        vendor, orig, rev = argv[i], Path(argv[i + 1]), Path(argv[i + 2])
        rows += choice_rows(vendor, "original", orig) + choice_rows(vendor, "reversed", rev)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for vendor in dict.fromkeys(r["vendor"] for r in rows):
        print(vendor)
        by = {(r["clip"], r["order"]): r for r in rows if r["vendor"] == vendor}
        for clip in dict.fromkeys(r["clip"] for r in rows if r["vendor"] == vendor):
            o, r = by[(clip, "original")], by[(clip, "reversed")]
            print(f"  {clip:26s} original {o['answer']:9s} p_right {float(o['p_correct']):.2f}   "
                  f"reversed {r['answer']:9s} p_right {float(r['p_correct']):.2f}")
        n = {k: sum(str(r["correct"]) == "True" for r in rows if r["vendor"] == vendor and r["order"] == k)
             for k in ("original", "reversed")}
        print(f"  correct (6 choice questions): original {n['original']}, reversed {n['reversed']}")


if __name__ == "__main__":
    main(sys.argv[1:])
