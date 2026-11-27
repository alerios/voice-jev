#!/usr/bin/env python3
"""Score engine results and rebuild the benchmark summary.

  python3 docs/bench/summarize.py --add "Vendor name" results.json   # append a run made with data/demo/run_matrix.py
  python3 docs/bench/summarize.py                                     # rebuild summary-2026-11-27.json from the CSV

Scoring (per question, 12 per vendor):
  main question  probability on the right option(s); right if the top option is one of them
  wants_human    probability on the right side of 0.5
  frustration    probability mass on the right bucket: calm/mild (low) vs high/angry (high)
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "results-2026-11-27.csv"
SUMMARY = HERE / "summary-2026-11-27.json"
EXPECTED = {"screener": ("who", {"screener"}), "voicemail-after-ringtone": ("who", {"machine"}),
            "voicemail": ("who", {"machine"}), "angry-wants-human": ("confirm", {"no", "other"}),
            "different-day": ("confirm", {"change"}), "yes-book-it": ("confirm", {"yes"})}
WANTS_HUMAN = {"angry-wants-human": True, "different-day": False, "yes-book-it": False}
HIGH_FRUSTRATION = {"angry-wants-human": True, "different-day": False, "yes-book-it": False}
LEVELS = ["calm", "mild", "high", "angry"]
FIELDS = ["vendor", "clip", "question", "answer", "correct", "p_correct", "ms"]


def score_clip(vendor: str, clip: str, ms: int, answers: dict) -> list[dict]:
    qid, right = EXPECTED[clip]
    probs = answers[qid]["probabilities"]
    top = max(probs, key=probs.get)
    rows = [dict(vendor=vendor, clip=clip, question=qid, answer=top, correct=top in right,
                 p_correct=round(sum(p for k, p in probs.items() if k in right), 4), ms=ms)]
    if "wants_human" in answers:
        p = answers["wants_human"]["noul"]
        rows.append(dict(vendor=vendor, clip=clip, question="wants_human", answer="yes" if p >= 0.5 else "no",
                         correct=(p >= 0.5) == WANTS_HUMAN[clip],
                         p_correct=round(p if WANTS_HUMAN[clip] else 1 - p, 4), ms=ms))
    if "frustration" in answers:
        fp = {LEVELS[int(k)]: v for k, v in answers["frustration"]["probabilities"].items()}
        high = fp.get("high", 0) + fp.get("angry", 0)
        rows.append(dict(vendor=vendor, clip=clip, question="frustration", answer=max(fp, key=fp.get),
                         correct=(high >= 0.5) == HIGH_FRUSTRATION[clip],
                         p_correct=round(high if HIGH_FRUSTRATION[clip] else 1 - high, 4), ms=ms))
    return rows


def add_run(vendor: str, path: Path) -> None:
    rows = [r for r in csv.DictReader(open(CSV)) if r["vendor"] != vendor]
    for rec in json.loads(path.read_text()):
        rows += score_clip(vendor, rec["clip"], int(rec["meta"]["vendor_ms"]), rec["answers"])
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def rebuild() -> dict:
    rows = list(csv.DictReader(open(CSV)))
    out = {}
    for vendor in dict.fromkeys(r["vendor"] for r in rows):
        rr = [r for r in rows if r["vendor"] == vendor]
        per_clip = {r["clip"]: int(r["ms"]) for r in rr}
        out[vendor] = dict(questions=len(rr), correct=sum(r["correct"] == "True" for r in rr),
                           score=round(statistics.mean(float(r["p_correct"]) for r in rr) * 100, 1),
                           median_s=round(statistics.median(per_clip.values()) / 1000, 2),
                           min_s=round(min(per_clip.values()) / 1000, 2), max_s=round(max(per_clip.values()) / 1000, 2))
    SUMMARY.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs=2, metavar=("VENDOR", "RESULTS_JSON"))
    args = ap.parse_args()
    if args.add:
        add_run(args.add[0], Path(args.add[1]))
    for v, s in rebuild().items():
        print(f"{v:28s} {s}")
