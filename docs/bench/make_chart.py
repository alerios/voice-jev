#!/usr/bin/env python3
"""Render the accuracy-vs-speed scatter from summary-2026-11-27.json.

Writes accuracy-vs-speed.svg (light), accuracy-vs-speed-dark.svg, and, if
cairosvg is importable, accuracy-vs-speed.png (light, 2x) for social posts.
Usage: python3 docs/bench/make_chart.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
summary = json.loads((HERE / "summary-2026-11-27.json").read_text())

# Colour = how the model was reached (3 groups: the all-pairs-safe slots 1-3).
GROUPS = {
    "Hosted API": ["Gemini Decision 1", "Cloudflare Clef-omni"],
    "Free trial API": ["DuplexJev-32B-Para"],
    "Self-hosted, AWS GPU": ["Decagon Decibel-30B-A3B", "shlv/AudioJev-3B", "Clef-omni, self-hosted",
                             "Qwen-Audio-3.1-Jev, self-hosted"],
    "Hugging Face Space": ["Qwen-Audio-3.1-Jev-Tiny"],
    "Local CPU": ["Jev-Tiny, local CPU"],
}
GROUP_COLOR = {g: i for i, g in enumerate(GROUPS)}  # a group keeps its colour even when another group is empty
GROUPS = {g: [v for v in vs if v in summary] for g, vs in GROUPS.items()}
GROUPS = {g: vs for g, vs in GROUPS.items() if vs}  # setups without results yet are not drawn
CLEF_API, CLEF_SELF = "Cloudflare Clef-omni", "Clef-omni, self-hosted"
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#5c5c5c", ink3="#8a8a8a", grid="#e9e9ec",
                  zone="#e8f3fb", zone_ink="#2b6cb0",
                  series=["#257de0", "#f47230", "#00b894", "#8e5bd9", "#c2255c"]),
    "dark": dict(bg="#141619", ink="#efefef", ink2="#a9a9a9", ink3="#7d7d7d", grid="#2a2d33",
                 zone="#16283a", zone_ink="#7fb3ea",
                 series=["#338ced", "#e76624", "#00a888", "#9d70e0", "#d6336c"]),
}
# Label placement per point: (dx, dy, anchor) in px from the dot, hand-set to avoid collisions.
LABEL = {
    # dy is the name's baseline; the stats line sits 24 px lower. Above the dot: both lines clear the whisker.
    "Cloudflare Clef-omni": (-18, -66, "end"),   # three lines: name, API, self-hosted
    "Clef-omni, self-hosted": (16, -16, "start"),  # small tag only
    "Gemini Decision 1": (18, 34, "start"),
    "DuplexJev-32B-Para": (18, 34, "start"),
    "Decagon Decibel-30B-A3B": (-18, -42, "end"),
    "shlv/AudioJev-3B": (18, -42, "start"),
    "Qwen-Audio-3.1-Jev, self-hosted": (-18, 34, "end"),
    "Qwen-Audio-3.1-Jev-Tiny": (-24, -78, "end"),   # off the scale (score below the axis): drawn as a triangle on the bottom edge
    "Jev-Tiny, local CPU": (-24, -170, "end"),      # off the scale on both axes: clamped to the bottom-right corner
}
W, H = 1200, 945
L, R, T, B = 130, 60, 230, 160          # plot margins
X0, X1 = math.log10(0.3), math.log10(5.0)  # seconds, log scale
Y0, Y1 = 75.0, 100.0                       # accuracy score %


def sx(s: float) -> float:
    return L + (math.log10(s) - X0) / (X1 - X0) * (W - L - R)


def sy(v: float) -> float:
    return T + (Y1 - v) / (Y1 - Y0) * (H - T - B)


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render(theme: str) -> str:
    c = THEMES[theme]
    font = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'role="img" aria-labelledby="t d" font-family="{font}">',
         '<title id="t">Audio decision models: accuracy vs speed</title>',
         '<desc id="d">' + esc("; ".join(
             f"{v}: score {s['score']}%, {s['correct']}/{s['questions']} correct, median {s['median_s']} s"
             for v, s in summary.items())) + "</desc>",
         f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>']
    # Title block
    o.append(f'<text x="{L - 70}" y="78" font-size="44" font-weight="700" fill="{c["ink"]}" '
             f'letter-spacing="-0.5">Audio decision models: accuracy vs speed</text>')
    o.append(f'<text x="{L - 70}" y="120" font-size="21" fill="{c["ink2"]}">12 closed questions on 6 phone clips: '
             f'who answered an outbound call, and what an inbound caller wants.</text>')
    # Legend (one row)
    lx = L - 70
    for g in GROUPS:
        o.append(f'<circle cx="{lx + 9}" cy="164" r="9" fill="{c["series"][GROUP_COLOR[g]]}"/>')
        o.append(f'<text x="{lx + 26}" y="171" font-size="19" fill="{c["ink"]}">{esc(g)}</text>')
        lx += 26 + len(g) * 10.2 + 40
    # Sweet-spot zone: under 1.5 s and above 90 %
    zx, zy = sx(0.3), sy(100)
    o.append(f'<rect x="{zx}" y="{zy}" width="{sx(1.5) - zx}" height="{sy(90) - zy}" rx="10" fill="{c["zone"]}"/>')
    o.append(f'<text x="{zx + 16}" y="{sy(90) - 16}" font-size="17" font-weight="600" fill="{c["zone_ink"]}" '
             f'letter-spacing="1.2">FAST AND RIGHT</text>')
    # Grid + axes
    for v in (75, 80, 85, 90, 95, 100):
        y = sy(v)
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y}" y2="{y}" stroke="{c["grid"]}" stroke-width="1"/>')
        o.append(f'<text x="{L - 14}" y="{y + 6}" font-size="17" text-anchor="end" fill="{c["ink2"]}" '
                 f'style="font-variant-numeric: tabular-nums">{v}%</text>')
    for s in (0.3, 0.5, 1, 2, 3, 5):
        x = sx(s)
        o.append(f'<line x1="{x}" x2="{x}" y1="{T}" y2="{H - B}" stroke="{c["grid"]}" stroke-width="1"/>')
        o.append(f'<text x="{x}" y="{H - B + 30}" font-size="17" text-anchor="middle" fill="{c["ink2"]}">{s:g} s</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - B + 66}" font-size="18" text-anchor="middle" fill="{c["ink"]}">'
             f'Median time per clip, all questions, from a laptop (log scale; left is faster)</text>')
    o.append(f'<text transform="translate({L - 78},{(T + H - B) / 2}) rotate(-90)" font-size="18" text-anchor="middle" '
             f'fill="{c["ink"]}">Accuracy score: probability on the right answer</text>')
    # Points: min-max whisker, then dot with a surface ring, then direct label
    for g, vendors in GROUPS.items():
        col = c["series"][GROUP_COLOR[g]]
        for v in vendors:
            s = summary[v]
            off = s["score"] < Y0 or s["median_s"] > 5.0
            x, y = sx(min(s["median_s"], 5.0)), sy(max(s["score"], Y0))
            o.append(f'<g><title>{esc(v)}: {s["score"]}% score, {s["correct"]}/{s["questions"]} correct, '
                     f'median {s["median_s"]} s (range {s["min_s"]}–{s["max_s"]} s)</title>')
            o.append(f'<line x1="{sx(min(s["min_s"], 5.0))}" x2="{sx(min(s["max_s"], 5.0))}" y1="{y}" y2="{y}" stroke="{col}" '
                     f'stroke-width="2" stroke-opacity="0.55" stroke-linecap="round"/>')
            if off:  # triangle = clamped to the plot edge, real values in the label
                o.append(f'<path d="M{x - 14} {y - 10} L{x + 14} {y - 10} L{x} {y + 14} Z" fill="{col}" '
                         f'stroke="{c["bg"]}" stroke-width="3" stroke-linejoin="round"/>')
            else:
                o.append(f'<circle cx="{x}" cy="{y}" r="13" fill="{col}" stroke="{c["bg"]}" stroke-width="3"/>')
            dx, dy, anchor = LABEL[v]
            if v == CLEF_SELF:  # labelled inside the Clef-omni block; the dot only gets a small tag
                o.append(f'<text x="{x + dx}" y="{y + dy}" font-size="16" font-weight="600" text-anchor="{anchor}" '
                         f'fill="{c["ink2"]}">self-hosted</text></g>')
                continue
            name = v
            lines = [f'{s["score"]:.0f}% · {s["correct"]}/{s["questions"]} correct · {s["median_s"]:.2f} s']
            if off:
                lines.append("below the axis" + (" and slower than 5 s" if s["median_s"] > 5.0 else ""))
            if v == CLEF_API:
                t = summary[CLEF_SELF]
                lines = [f'API: {lines[0]}',
                         f'self-hosted: {t["score"]:.0f}% · {t["correct"]}/{t["questions"]} correct · {t["median_s"]:.2f} s']
            o.append(f'<text x="{x + dx}" y="{y + dy}" font-size="21" font-weight="700" text-anchor="{anchor}" '
                     f'fill="{c["ink"]}">{esc(name)}</text>')
            for li, line in enumerate(lines):
                o.append(f'<text x="{x + dx}" y="{y + dy + 24 * (li + 1)}" font-size="17" text-anchor="{anchor}" '
                         f'fill="{c["ink2"]}" style="font-variant-numeric: tabular-nums">{esc(line)}</text>')
            o.append('</g>')
    # Footnote
    notes = ["Bars: fastest to slowest clip; a triangle is clamped to the plot edge (real values in its label). Times include the network from the laptop:",
             "DuplexJev on its free trial API (mainland China); Decibel, AudioJev, Clef-omni self-hosted via an SSM tunnel to one AWS g7e.4xlarge; Jev-Tiny on a",
             "Hugging Face Space (queueing included) and on this laptop's CPU. Qwen Jev self-hosted:",
             "run and timed on the AWS box itself (no network). Six clips is a smoke test, not a benchmark.  github.com/alerios/voice-jev"]
    for i, n in enumerate(notes):
        o.append(f'<text x="{L - 70}" y="{H - 44 + i * 22 - 22}" font-size="15" fill="{c["ink3"]}">{esc(n)}</text>')
    o.append("</svg>")
    return "\n".join(o)


if __name__ == "__main__":
    (HERE / "accuracy-vs-speed.svg").write_text(render("light"))
    (HERE / "accuracy-vs-speed-dark.svg").write_text(render("dark"))
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=render("light").encode(), write_to=str(HERE / "accuracy-vs-speed.png"), scale=2)
    except ImportError:
        print("cairosvg not installed: skipped the PNG")
    print("wrote", *sorted(p.name for p in HERE.glob("accuracy-vs-speed*")))
