#!/usr/bin/env python3
"""Render the per-clip results table as an image, in the same theme as make_chart.py.

Reads results-2026-11-27.csv; writes per-clip.svg, per-clip-dark.svg and, if
cairosvg is importable, per-clip.png (light, 2x).
Usage: python3 docs/bench/make_table.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from make_chart import GROUP_COLOR, GROUPS, THEMES, esc, summary

HERE = Path(__file__).resolve().parent
GOOD, BAD = "#0aac23", "#dc3c3d"  # reserved status colours, always paired with an icon

rows = list(csv.DictReader(open(HERE / "results-2026-11-27.csv")))
cell = defaultdict(dict)  # (vendor, clip) -> question -> row
for r in rows:
    cell[(r["vendor"], r["clip"])][r["question"]] = r

VENDORS = sorted(summary, key=lambda v: -summary[v]["score"])
COLOR_OF = {v: GROUP_COLOR[g] for g, vs in GROUPS.items() for v in vs}
SHORT = {"Gemini Decision 1": "Gemini Decision 1", "Cloudflare Clef-omni": "Clef-omni API",
         "DuplexJev-32B-Para": "DuplexJev 32B", "Decagon Decibel-30B-A3B": "Decibel 30B",
         "shlv/AudioJev-3B": "AudioJev 3B", "Clef-omni, self-hosted": "Clef-omni on AWS",
         "Qwen-Audio-3.1-Jev, self-hosted": "Qwen Jev on AWS", "Qwen-Audio-3.1-Jev-Tiny": "Jev-Tiny (Space)",
         "Jev-Tiny, local CPU": "Jev-Tiny (local CPU)"}
SECTIONS = [
    ("Outbound: who picked up?", [
        ("screener", "Call-screening assistant", "screener"),
        ("voicemail-after-ringtone", "Voicemail after a ringtone", "machine"),
        ("voicemail", "“Forwarded to voicemail”", "machine")]),
    ("Inbound: what does the caller want?", [
        ("yes-book-it", "“Yes, Friday at two works… book it.”", "yes · no human · calm"),
        ("different-day", "“Friday is no good… Monday instead?”", "change · no human · calm"),
        ("angry-wants-human", "“No! … put me through to a real person!”", "no · human · angry")]),
]
X_LABEL, X_COLS, COL_W = 40, 470, 250
W = X_COLS + len(VENDORS) * COL_W + 40
ROW_AMD, ROW_IN, SEC_H = 78, 128, 46
H = 236 + 2 * SEC_H + 3 * ROW_AMD + 3 * ROW_IN + 142


def icon(x: float, y: float, ok: bool, bg: str) -> str:
    """A 16 px status disc with a drawn check or cross (no font glyphs)."""
    col = GOOD if ok else BAD
    mark = (f'<path d="M{x - 4} {y} l3 3 l5 -6" fill="none" stroke="{bg}" stroke-width="2.2" '
            f'stroke-linecap="round" stroke-linejoin="round"/>' if ok else
            f'<path d="M{x - 3.5} {y - 3.5} l7 7 M{x + 3.5} {y - 3.5} l-7 7" stroke="{bg}" stroke-width="2.2" '
            f'stroke-linecap="round"/>')
    return f'<circle cx="{x}" cy="{y}" r="8" fill="{col}"/>{mark}'


def render(theme: str) -> str:
    c = THEMES[theme]
    font = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="Per-clip results for audio decision models" font-family="{font}">',
         f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>',
         f'<text x="{X_LABEL}" y="74" font-size="40" font-weight="700" fill="{c["ink"]}" letter-spacing="-0.5">'
         f'Audio decision models: every clip, every answer</text>',
         f'<text x="{X_LABEL}" y="112" font-size="19" fill="{c["ink2"]}">Answer, probability on the right answer, '
         f'and end-to-end time per clip. Inbound clips also ask “wants a human?” and “how frustrated?”.</text>']
    # Column headers: hosting colour dot + name + overall score
    y = 186
    for i, v in enumerate(VENDORS):
        x = X_COLS + i * COL_W
        s = summary[v]
        o.append(f'<circle cx="{x + 8}" cy="{y - 7}" r="8" fill="{c["series"][COLOR_OF[v]]}"/>')
        o.append(f'<text x="{x + 24}" y="{y}" font-size="19" font-weight="700" fill="{c["ink"]}">{esc(SHORT[v])}</text>')
        o.append(f'<text x="{x}" y="{y + 26}" font-size="15" fill="{c["ink2"]}" style="font-variant-numeric: tabular-nums">'
                 f'{s["correct"]}/{s["questions"]} right · {s["score"]:.0f}% · {s["median_s"]:.2f} s</text>')
    o.append(f'<text x="{X_LABEL}" y="{y}" font-size="15" font-weight="600" fill="{c["ink2"]}" letter-spacing="1">CLIP</text>')
    o.append(f'<text x="{X_LABEL}" y="{y + 26}" font-size="15" fill="{c["ink3"]}">expected answer</text>')
    y += 50
    o.append(f'<line x1="{X_LABEL}" x2="{W - 40}" y1="{y}" y2="{y}" stroke="{c["ink3"]}" stroke-width="1.5"/>')
    for title, clips in SECTIONS:
        y += SEC_H
        o.append(f'<text x="{X_LABEL}" y="{y - 14}" font-size="15" font-weight="700" fill="{c["zone_ink"]}" '
                 f'letter-spacing="1.2">{esc(title.upper())}</text>')
        inbound = title.startswith("Inbound")
        rh = ROW_IN if inbound else ROW_AMD
        for clip, label, expected in clips:
            o.append(f'<text x="{X_LABEL}" y="{y + 30}" font-size="18" font-weight="600" fill="{c["ink"]}">{esc(label)}</text>')
            o.append(f'<text x="{X_LABEL}" y="{y + 54}" font-size="15" fill="{c["ink3"]}">{esc(expected)}</text>')
            for i, v in enumerate(VENDORS):
                x = X_COLS + i * COL_W
                q = cell[(v, clip)]
                main = q.get("who") or q.get("confirm")
                ok = main["correct"] == "True"
                if not ok:
                    o.append(f'<rect x="{x - 10}" y="{y + 6}" width="{COL_W - 12}" height="{rh - 12}" rx="8" '
                             f'fill="{BAD}" fill-opacity="0.12"/>')
                o.append(icon(x + 8, y + 24, ok, c["bg"]))
                pc = float(main["p_correct"]) * 100
                txt = f'{main["answer"]} {pc:.0f}%' if ok else f'{main["answer"]} (right: {pc:.0f}%)'
                o.append(f'<text x="{x + 24}" y="{y + 30}" font-size="18" font-weight="600" fill="{c["ink"]}" '
                         f'style="font-variant-numeric: tabular-nums">{esc(txt)}</text>')
                ly = y + 56
                if inbound:
                    for key, name in (("wants_human", "wants a human:"), ("frustration", "mood:")):
                        r = q[key]
                        o.append(icon(x + 8, ly - 5, r["correct"] == "True", c["bg"]))
                        o.append(f'<text x="{x + 24}" y="{ly}" font-size="15" fill="{c["ink2"]}">{esc(name)} '
                                 f'<tspan font-weight="600" fill="{c["ink"]}">{esc(r["answer"])}</tspan></text>')
                        ly += 22
                o.append(f'<text x="{x + 24}" y="{ly}" font-size="15" fill="{c["ink3"]}" '
                         f'style="font-variant-numeric: tabular-nums">{int(main["ms"]) / 1000:.2f} s</text>')
            y += rh
            o.append(f'<line x1="{X_LABEL}" x2="{W - 40}" y1="{y}" y2="{y}" stroke="{c["grid"]}" stroke-width="1"/>')
    notes = ["Probability on the right answer: for the angry caller both “no” and “other” count. Mood: calm or mild vs high or angry.",
             "Times include the network from the test laptop (DuplexJev: free trial API in mainland China; Decibel and AudioJev:",
             "one AWS g7e.4xlarge through an SSM tunnel, as was Clef-omni self-hosted; Jev-Tiny: a Hugging Face Space, times include queueing; local CPU: this laptop).",
             "Qwen Jev on AWS: self-hosted on one AWS g7e.4xlarge, run and timed on the box itself (no network, calls queued one at a time).",
             "Six clips is a smoke test, not a benchmark.  github.com/alerios/voice-jev"]
    for i, n in enumerate(notes):
        o.append(f'<text x="{X_LABEL}" y="{y + 44 + i * 22}" font-size="15" fill="{c["ink3"]}">{esc(n)}</text>')
    o.append("</svg>")
    return "\n".join(o)


if __name__ == "__main__":
    (HERE / "per-clip.svg").write_text(render("light"))
    (HERE / "per-clip-dark.svg").write_text(render("dark"))
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=render("light").encode(), write_to=str(HERE / "per-clip.png"), scale=2)
    except ImportError:
        print("cairosvg not installed: skipped the PNG")
    print("wrote", *sorted(p.name for p in HERE.glob("per-clip*")))
