"""Build docs/speedup.html (SCD's method against ours on one machine and the same 100 draws, the speed-ups behind
the difference, and ours with GPU pricing, for review) from speedup_template.html and ../final_results/flow_results/*.json.

Reads the records of the one experiment kept in this repository (KS data 1975-1999, 3 goods, the first 100
reference draws): profile_compare.json (both methods profiled), scd_method_ks3_keep_all_100.json,
bootstrap_fast_reference_w16_100.json, bootstrap_fast_reference_gpu_100.json, shared_steps.json and
numba_cache.json.

Usage (from analysis/): python -I build_speedup_page.py [out_dir]
"""
import html
import json
import math
import re
import sys

import numpy as np

R = "../final_results/flow_results/"


def load(name):
    with open(R + name) as f:
        return json.load(f)


NB = " "                              # a number and its unit stay on one line


def dur(x):
    """A duration: s above 0.01 s, ms below."""
    if x is None:
        return ""
    if x >= 10:
        return f"{x:,.1f}{NB}s"
    if x >= 0.01:
        return f"{x:.2f}{NB}s"
    return f"{x * 1e3:.1f}{NB}ms"


def per(x):
    """A time per call."""
    if x >= 1:
        return f"{x:.2f}{NB}s"
    if x >= 1e-3:
        return f"{x * 1e3:.2f}{NB}ms"
    return f"{x * 1e6:.1f}{NB}µs"


def times(x):
    return f"{x:,.1f}×" if x < 100 else f"{x:,.0f}×"


def speed(x):
    """A speed-up factor; below 1 it reads as a slow-down."""
    return times(x) if x >= 1 else f"{1 / x:.2f}× slower"


def pct(x):
    return f"{100 * x:.0f} %" if x >= 0.095 else f"{100 * x:.1f} %"


def n0(x):
    return f"{x:,.0f}"


def bar(x, cls):
    x = max(0.0, min(1.0, x))
    return (f'<div class="share" role="img" aria-label="{pct(x)}"><i class="{cls}" style="width:{100 * x:.2f}%">'
            f'</i></div>')


def table(head, rows, num=()):
    """rows: lists of cells, or {"cls": css class of the row, "cells": [...]}; num: right-aligned columns. A cell
    may be ("sub", text) for an indented sub-row label."""
    th = "".join(f'<th class="num">{c}</th>' if i in num else f"<th>{c}</th>" for i, c in enumerate(head))
    out = []
    for r in rows:
        cls = ""
        if isinstance(r, dict):
            cls, r = f' class="{r["cls"]}"', r["cells"]
        if len(r) == 1:
            out.append(f'<tr{cls}><td colspan="{len(head)}">{r[0]}</td></tr>')
            continue
        tds = []
        for i, c in enumerate(r):
            if isinstance(c, tuple) and c[0] == "sub":
                tds.append(f'<td class="sub">{c[1]}</td>')
            elif i in num:
                tds.append(f'<td class="num">{c}</td>')
            else:
                tds.append(f"<td>{c}</td>")
        out.append(f"<tr{cls}>{''.join(tds)}</tr>")
    return f'<div class="tbl-wrap"><table><thead><tr>{th}</tr></thead><tbody>{"".join(out)}</tbody></table></div>'


def card(title, pills, lede, items):
    head = "".join(pills)
    kv = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in items)
    return (f'<div class="method"><div class="method-head"><h3>{title}</h3>{head}</div>'
            f'<p class="lede-m">{lede}</p><dl class="kv">{kv}</dl></div>')


BUILT = '<span class="pill pill-ok">built</span>'
T_BOOT = '<span class="tag">bootstrap</span>'
T_SOLV = '<span class="tag">solver</span>'
T_SCD = '<span class="tag">SCD\'s method too</span>'
T_CPU = '<span class="tag tag-cpu">CPU</span>'
SAME = '<span class="same">same code</span>'
DIFF = '<span class="differs">different</span>'

FIG = """<figure>
<div class="fig-frame">
<svg class="dia" viewBox="0 0 900 352" role="img" aria-label="One bootstrap draw: its recentered estimate starts a column generation whose master and pricing alternate until a stop test decides whether J* is at least J_N; labels mark where each speed-up acts.">
  <rect class="box-tray" x="8" y="36" width="884" height="306" rx="10"/>
  <text class="t-title" x="24" y="26">One bootstrap draw, solved to SCD's stops</text>
  <text class="t-cpu" x="876" y="60" text-anchor="end">parallel processes: draws side by side on 16 cores</text>
  <rect class="box" x="28" y="112" width="176" height="104" rx="8"/>
  <text class="t-title" x="116" y="138" text-anchor="middle">Draw m</text>
  <text class="t-mono" x="116" y="162" text-anchor="middle">π̂*(m) − π̂ + η̂τ</text>
  <text class="t-sm" x="116" y="184" text-anchor="middle">a recentered estimate</text>
  <text class="t-sm" x="116" y="204" text-anchor="middle">starts from a support</text>
  <text class="t-cpu" x="116" y="240" text-anchor="middle">fixed warm start</text>
  <text class="t-xs" x="116" y="258" text-anchor="middle">the tightened solve's support</text>
  <rect class="box" x="240" y="70" width="424" height="262" rx="10"/>
  <line class="arrow" x1="204" y1="150" x2="254" y2="150"/>
  <polygon class="ah" points="262,150 253,145.5 253,154.5"/>
  <text class="t-title" x="452" y="94" text-anchor="middle">Column generation</text>
  <rect class="box-cpu" x="262" y="110" width="158" height="84" rx="8"/>
  <text class="t-title" x="341" y="134" text-anchor="middle">Master</text>
  <text class="t-sm" x="341" y="155" text-anchor="middle">QP over stored types</text>
  <text class="t-cpu" x="341" y="179" text-anchor="middle">enter-only</text>
  <rect class="box-gpu" x="486" y="110" width="158" height="84" rx="8"/>
  <text class="t-title" x="565" y="134" text-anchor="middle">Pricing</text>
  <text class="t-sm" x="565" y="155" text-anchor="middle">longest path, all types</text>
  <text class="t-gpu" x="565" y="179" text-anchor="middle">exact, 23 µs a sweep</text>
  <line class="arrow" x1="420" y1="140" x2="478" y2="140"/>
  <polygon class="ah" points="486,140 477,135.5 477,144.5"/>
  <text class="t-xs" x="453" y="132" text-anchor="middle">residual</text>
  <line class="arrow" x1="486" y1="170" x2="428" y2="170"/>
  <polygon class="ah" points="420,170 429,165.5 429,174.5"/>
  <text class="t-xs" x="453" y="186" text-anchor="middle">new type</text>
  <line class="arrow" x1="565" y1="194" x2="565" y2="228"/>
  <polygon class="ah" points="565,236 560.5,227 569.5,227"/>
  <rect class="box" x="290" y="236" width="324" height="76" rx="8"/>
  <text class="t-title" x="452" y="258" text-anchor="middle">Stop tests</text>
  <text class="t-sm" x="452" y="278" text-anchor="middle">SCD's: shown below J_N, or optimal</text>
  <text class="t-cpu" x="452" y="298" text-anchor="middle">new: shown above J_N (lower-bound stop)</text>
  <line class="arrow" x1="614" y1="274" x2="684" y2="274"/>
  <polygon class="ah" points="692,274 683,269.5 683,278.5"/>
  <rect class="box" x="692" y="226" width="180" height="96" rx="8"/>
  <text class="t-title" x="782" y="252" text-anchor="middle">Decision</text>
  <text class="t-mono" x="782" y="276" text-anchor="middle">J* ≥ J_N ?</text>
  <text class="t-sm" x="782" y="300" text-anchor="middle">p = share of yes</text>
</svg>
</div>
<figcaption>One bootstrap draw. Its recentered estimate starts a column generation whose master and pricing
alternate until a stop test decides whether J* ≥ J<sub>N</sub>. The green labels mark where our speed-ups act: the
warm start where a draw begins, the enter-only master inside the loop, the lower-bound stop at the exit, and the
processes across draws. SCD's method prices with a heuristic and an integer program instead of the longest
path.</figcaption>
</figure>"""

CHART_JS = """<script>
(() => {
  const fig = document.getElementById("draws-fig");
  if (!fig) return;
  const data = JSON.parse(document.getElementById("draws-data").textContent);
  const svg = fig.querySelector("svg.chart"), tip = fig.querySelector(".tip");
  const xh = svg.querySelector(".xhair"), dS = svg.querySelector(".hl-scd"), dO = svg.querySelector(".hl-ours");
  const frame = fig.querySelector(".chart-frame");
  const n = data.scd.length;
  const fmt = (s) => s >= 10 ? s.toFixed(1) + " s" : s >= 0.1 ? s.toFixed(2) + " s" : (s * 1e3).toFixed(1) + " ms";
  const ends = {lb: "stopped by the lower bound", distance: "stopped below J_N", priced: "solved to the optimum",
                repeat: "stopped (repeat)"};
  let cur = -1;
  function row(cls, value, label) {
    const r = document.createElement("div"); r.className = "tip-row";
    const k = document.createElement("span"); k.className = "lkey " + cls;
    const v = document.createElement("strong"); v.textContent = value;
    const l = document.createElement("span"); l.className = "tip-n"; l.textContent = label;
    r.append(k, v, l); return r;
  }
  function show(i) {
    if (i < 0 || i >= n) return;
    cur = i;
    const x = data.x[i];
    xh.setAttribute("x1", x); xh.setAttribute("x2", x); xh.style.display = "";
    dS.setAttribute("cx", x); dS.setAttribute("cy", data.yS[i]); dS.style.display = "";
    dO.setAttribute("cx", x); dO.setAttribute("cy", data.yO[i]); dO.style.display = "";
    tip.replaceChildren();
    const h = document.createElement("div"); h.className = "tip-h"; h.textContent = "Draw " + (i + 1);
    tip.append(h,
      row("lkey-scd", fmt(data.scd[i]), "SCD's method · " + data.cols[i].toLocaleString("en-US") + " columns stored"),
      row("lkey-ours", fmt(data.ours[i]), "Ours · " + (ends[data.end[i]] || data.end[i])));
    tip.hidden = false;
    const box = svg.getBoundingClientRect(), fr = frame.getBoundingClientRect();
    const px = box.left - fr.left + frame.scrollLeft + x / data.W * box.width;
    const left = px + 14 + tip.offsetWidth > frame.scrollWidth ? px - 14 - tip.offsetWidth : px + 14;
    tip.style.left = Math.max(4, left) + "px"; tip.style.top = "16px";
  }
  function hide() { xh.style.display = "none"; dS.style.display = "none"; dO.style.display = "none"; tip.hidden = true; }
  function nearest(ev) {
    const box = svg.getBoundingClientRect();
    const x = (ev.clientX - box.left) / box.width * data.W;
    let best = 0, bd = Infinity;
    for (let i = 0; i < n; i++) { const d = Math.abs(data.x[i] - x); if (d < bd) { bd = d; best = i; } }
    return best;
  }
  const hit = svg.querySelector(".hit");
  hit.addEventListener("pointermove", (ev) => show(nearest(ev)));
  hit.addEventListener("pointerdown", (ev) => show(nearest(ev)));
  hit.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => show(cur < 0 ? n - 1 : cur));
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (ev) => {
    const k = {ArrowLeft: -1, ArrowRight: 1, Home: -n, End: n}[ev.key];
    if (k === undefined) return;
    ev.preventDefault();
    show(Math.max(0, Math.min(n - 1, (cur < 0 ? n - 1 : cur) + k)));
  });
})();
</script>"""


def dtime(x):
    """A draw's time: ms below 0.1 s (our draws take tens of ms)."""
    return f"{x:,.1f}{NB}s" if x >= 10 else (f"{x:.2f}{NB}s" if x >= 0.1 else f"{x * 1e3:.1f}{NB}ms")


def draws_chart(scd_s, scd_cols, ours_s, ours_end):
    """Seconds per draw over the 100 draws, both methods, log scale: an inline SVG with a crosshair tooltip
    (keyboard too), a legend, direct end labels and a table view."""
    n = len(scd_s)
    W, H = 880, 330
    x0, x1, y0, y1 = 64, 760, 30, 284
    lo = 10 ** math.floor(math.log10(min(min(scd_s), min(ours_s))))
    hi = 10 ** math.ceil(math.log10(max(max(scd_s), max(ours_s))))
    L0, L1 = math.log10(lo), math.log10(hi)

    def X(i):
        return x0 + (x1 - x0) * i / (n - 1)

    def Y(v):
        return y1 - (y1 - y0) * (math.log10(v) - L0) / (L1 - L0)
    g = []
    for e in range(int(round(L0)), int(round(L1)) + 1):
        v = 10.0 ** e
        y = Y(v)
        lab = f"{v:g} s" if v >= 0.01 else f"{v * 1e3:g} ms"
        g.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}"/>'
                 f'<text class="t-axis" x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">{lab}</text>')
    for d in (1, 25, 50, 75, 100):
        if d <= n:
            g.append(f'<text class="t-axis" x="{X(d - 1):.1f}" y="{y1 + 18}" text-anchor="middle">{d}</text>')
    g.append(f'<line class="base" x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>')
    g.append(f'<text x="{x0}" y="{y0 - 14}">seconds per draw, log scale</text>')
    g.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{y1 + 38}" text-anchor="middle">bootstrap draw</text>')
    ptsS = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(scd_s))
    ptsO = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(ours_s))
    g.append(f'<polyline class="ln ln-scd" points="{ptsS}"/><polyline class="ln ln-ours" points="{ptsO}"/>')
    yS, yO = Y(scd_s[-1]), Y(ours_s[-1])
    g.append(f'<circle class="dot dot-scd" cx="{X(n - 1):.1f}" cy="{yS:.1f}" r="4"/>'
             f'<circle class="dot dot-ours" cx="{X(n - 1):.1f}" cy="{yO:.1f}" r="4"/>')
    g.append(f'<text class="t-lab" x="{x1 + 12}" y="{yS - 2:.1f}">SCD\'s method</text>'
             f'<text x="{x1 + 12}" y="{yS + 13:.1f}">{dtime(scd_s[-1])}, last draw</text>'
             f'<text class="t-lab" x="{x1 + 12}" y="{yO - 2:.1f}">Ours</text>'
             f'<text x="{x1 + 12}" y="{yO + 13:.1f}">{dtime(ours_s[-1])}, last draw</text>')
    g.append(f'<line class="xhair" x1="0" y1="{y0}" x2="0" y2="{y1}" style="display:none"/>'
             f'<circle class="dot dot-scd hl-scd" r="4.5" style="display:none"/>'
             f'<circle class="dot dot-ours hl-ours" r="4.5" style="display:none"/>')
    g.append(f'<rect class="hit" x="{x0 - 8}" y="{y0 - 8}" width="{x1 - x0 + 16}" height="{y1 - y0 + 16}"/>')
    first10 = sum(scd_s[:10]) / 10
    last10 = sum(scd_s[-10:]) / 10
    aria = (f"Seconds per draw over {n} draws, log scale. SCD's method: {first10:.1f} s per draw on the first ten, "
            f"{last10:.1f} s on the last ten. Ours: between {dtime(min(ours_s))} and {dtime(max(ours_s))} per draw.")
    data = {"W": W, "x": [round(X(i), 1) for i in range(n)], "yS": [round(Y(v), 1) for v in scd_s],
            "yO": [round(Y(v), 1) for v in ours_s], "scd": [round(v, 6) for v in scd_s],
            "ours": [round(v, 6) for v in ours_s], "cols": [int(c) for c in scd_cols], "end": list(ours_end)}
    ends = {"lb": "lower bound above J<sub>N</sub>", "distance": "distance below J<sub>N</sub>",
            "priced": "optimum", "repeat": "repeat"}
    trows = [[str(i + 1), dtime(scd_s[i]), n0(scd_cols[i]), dtime(ours_s[i]), ends.get(ours_end[i], ours_end[i])]
             for i in range(n)]
    tview = table(["Draw", "SCD's method", "Columns stored", "Ours", "Ours stopped at"], trows, num=(0, 1, 2, 3))
    return (f'<figure id="draws-fig">'
            f'<div class="legend" aria-hidden="true"><span><span class="lkey lkey-scd"></span>SCD\'s method</span>'
            f'<span><span class="lkey lkey-ours"></span>Ours (one draw on one core)</span></div>'
            f'<div class="chart-frame"><svg class="chart" viewBox="0 0 {W} {H}" role="img" tabindex="0" '
            f'aria-label="{html.escape(aria)}">{"".join(g)}</svg><div class="tip" hidden></div></div>'
            f'<figcaption>Seconds per draw, log scale; hover, tap, or focus the chart and use the arrow keys for a '
            "draw's numbers. Both lines zigzag between two kinds of draws: those shown below J<sub>N</sub>, which both "
            "methods stop early, and those above it, which SCD solve to the optimum and ours stops at the first lower "
            "bound above J<sub>N</sub>. SCD's master works over every column kept from the earlier draws "
            f"({n0(scd_cols[0])} after the first draw, {n0(scd_cols[-1])} after the last), so their draws slow down: "
            f"{first10:.1f}{NB}s each on the first ten, {last10:.1f}{NB}s on the last ten. Ours starts every draw "
            "from the same small support; in the 16-process run, 16 of its draws run at once.</figcaption>"
            f'<details class="tview"><summary>The {n} draws as a table</summary>{tview}</details>'
            f'<script type="application/json" id="draws-data">{json.dumps(data)}</script></figure>')


def scd_1000_estimate(t, K, cols, M=1000):
    """SCD's method at M draws from its first draws: time per draw = a + b x (columns stored when the draw starts),
    with the columns a draw adds either falling as a power of the draw number (fitted on draws 11 on), or the time
    per draw rising linearly in the draw number. Returns (a, b per 1,000 columns, the two estimates in hours)."""
    t, K, cols = np.asarray(t), np.asarray(K, dtype=float), np.asarray(cols, dtype=float)
    m = np.arange(1, len(t) + 1)
    Ks = np.r_[0.0, K[:-1]]
    b, a = np.polyfit(Ks, t, 1)
    d, logc = np.polyfit(np.log(m[10:]), np.log(np.maximum(cols[10:], 1)), 1)
    mm = np.arange(1, M + 1)
    add = np.where(mm <= len(cols), np.r_[cols, np.zeros(max(0, M - len(cols)))][:M], np.exp(logc) * mm ** d)
    via_K = float((a + b * np.r_[0.0, np.cumsum(add)[:-1]]).sum())
    b1, a1 = np.polyfit(m, t, 1)
    linear = float((a1 + b1 * mm).sum())
    return a, 1e3 * b, via_K / 3600, linear / 3600


def pieces_sum(pieces, prefix):
    s = sum(v["s"] for k, v in pieces.items() if k == prefix or k.startswith(prefix + "/"))
    c = pieces.get(prefix, {}).get("calls", 0)
    return s, c


def piece(pieces, key):
    v = pieces.get(key)
    return (v["s"], v["calls"]) if v else (0.0, 0)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "../docs"
    with open("speedup_template.html", encoding="utf-8") as f:
        tpl = f.read()
    with open("../solver/__init__.py", encoding="utf-8") as f:
        version = re.search(r'__version__ = "([^"]+)"', f.read()).group(1)
    pcmp, sh, nc = load("profile_compare.json"), load("shared_steps.json"), load("numba_cache.json")
    scd100, w16 = load("scd_method_ks3_keep_all_100.json"), load("bootstrap_fast_reference_w16_100.json")
    gpu = load("bootstrap_fast_reference_gpu_100.json")
    k16, k1 = load("bootstrap_fast_reference_w16_1000.json"), load("bootstrap_fast_reference_w0_1000.json")
    A, B1, B0, B2 = pcmp["A"], pcmp["B1"], pcmp["B0"], pcmp["B2"]
    rA, rB1, rB0, rB2 = A["record"], B1["record"], B0["record"], B2["record"]
    tA, tB0, tB1, tB2 = rA["times"], rB0["times"], rB1["times"], rB2["times"]
    chk = pcmp["checks"]
    assert A["reproduces_section6"] and chk["B1_reproduces_B0"] and chk["B2_reproduces_B0"], "a timed run differs"
    assert chk["same_decisions_A_B0"] and chk["B2_reproduces_section6"], "the methods' decisions differ"
    nd = rA["reps"]
    compA = A["compile_before_clock_s"]
    scd_whole, ours_whole = tA["total"] + compA, tB2["total"]
    scd_loop, ours_loop, ours_loop1 = tA["bootstrap_cg"], tB2["bootstrap_loop"], tB0["bootstrap_loop"]
    pA, pB = A["pieces"], B1["pieces"]
    tG = gpu["times"]
    gpu_loop, gpu_whole = tG["bootstrap_loop"], tG["total"]
    assert gpu["same_decisions_as_reference"] and gpu["device"] == "gpu", "the GPU run's decisions differ"
    assert [q[:5] for q in gpu["per_draw"]] == [q[:5] for q in rB2["per_draw"]], "GPU and CPU draws differ"
    kd = [q[:5] for q in k16["per_draw"]]
    assert k16["reps"] == 1000 and kd == [q[:5] for q in k1["per_draw"]], "the 1,000-draw runs differ"
    assert kd[:nd] == [q[:5] for q in rB2["per_draw"]], "the 1,000-draw run's first draws differ from B2's"
    k16t, k1t, nk = k16["times"], k1["times"], k16["reps"]
    V = {"VERSION": version, "SCD_WHOLE": dur(scd_whole), "OURS_WHOLE": dur(ours_whole), "GPU_WHOLE": dur(gpu_whole),
         "OURS_WHOLE_1000": dur(k16t["total"]), "FIG_LOOP": FIG, "CHART_JS": CHART_JS}

    # ------------------------------------------------------------------ 1. summary
    p_A = rA["bootstrap"]["p_value"]
    V["KEYNUMS"] = (
        '<div class="keynums">'
        f'<div class="card"><span class="k-label">Bootstrap loop, {nd} draws</span><span class="k-value">'
        f'{times(scd_loop / ours_loop)} faster</span><span class="k-sub">{dur(scd_loop)} → {dur(ours_loop)}</span></div>'
        f'<div class="card"><span class="k-label">Whole test</span><span class="k-value">{times(scd_whole / ours_whole)}'
        f' faster</span><span class="k-sub">{dur(scd_whole)} → {dur(ours_whole)}</span></div>'
        f'<div class="card"><span class="k-label">Decisions J* ≥ J<sub>N</sub></span><span class="k-value">'
        f'{nd} of {nd} the same</span><span class="k-sub">p = {p_A:.3f} in both; J<sub>N</sub> = '
        f'{rA["J_N"]["value_as_published"]:.2f} as published</span></div>'
        f'<div class="card"><span class="k-label">Ours with GPU pricing</span><span class="k-value">'
        f'{dur(gpu_whole)}</span><span class="k-sub">whole test; the loop {dur(gpu_loop)}: slower here '
        f'(section 7)</span></div></div>')
    V["T_SUMMARY"] = table(
        ["", "SCD's method", "Ours, 16 CPU processes", "Ours faster by", "Ours, GPU pricing"],
        [["The bootstrap loop: the 100 distance solves", dur(scd_loop), dur(ours_loop), times(scd_loop / ours_loop),
          dur(gpu_loop)],
         ["The steps around it (section 2, compiling and the workers included)", dur(scd_whole - scd_loop),
          dur(ours_whole - ours_loop), times((scd_whole - scd_loop) / (ours_whole - ours_loop)),
          dur(gpu_whole - gpu_loop)],
         {"cls": "fast", "cells": ["The whole test", dur(scd_whole), dur(ours_whole), times(scd_whole / ours_whole),
                                   dur(gpu_whole)]}],
        num=(1, 2, 3, 4))
    bA = rA["bootstrap"]
    heurA, ipA = piece(pA, "draw:pricing/heuristic"), piece(pA, "draw:pricing/integer_program")
    mastA = pieces_sum(pA, "draw:master")
    gradA = piece(pA, "draw:master/lawson_hanson/gradient")
    sweepB = piece(pB, "draw:pricing/sweep")
    enterB = pieces_sum(pB, "draw:enter")
    nA = pA["draw:pricing"]["calls"]
    nB = pB["draw:pricing"]["calls"]
    ends_B = rB2["ends"]
    V["WHY"] = (
        "<ul>"
        f"<li><strong>Pricing.</strong> SCD's heuristic takes {per(heurA[0] / heurA[1])} a call, and when it finds "
        f"nothing their integer program takes {per(ipA[0] / ipA[1])} ({ipA[1]} times in the loop). Our longest path "
        f"is exact every time and takes {per(sweepB[0] / sweepB[1])}.</li>"
        f"<li><strong>The master.</strong> SCD keep every column for the later draws ({n0(bA['columns_at_end'])} by the "
        f"last), and their master rescans all of them after each new one: {pct(mastA[0] / scd_loop)} of their loop. "
        f"Ours starts each draw from the same small support and lets only the priced column enter.</li>"
        f"<li><strong>The stop.</strong> Both stop a draw once its distance is shown below J<sub>N</sub> "
        f"({ends_B['distance']} draws). For the other {nd - ends_B['distance']}, SCD solve to the optimum; ours stops "
        "at the first lower bound above J<sub>N</sub>, the one fact the p-value needs.</li>"
        f"<li><strong>Processes.</strong> SCD's shared column store makes their draws run one after another; ours "
        f"are independent and run 16 at a time. Around the loop, both runs use the same faster shared steps, and ours "
        f"loads its compiled code from numba's disk cache ({dur(tB2['compile'])}).</li></ul>")

    # ------------------------------------------------------------------ 3. the comparison
    tc = chk["timer_cost_one_process"]
    dA = tA["bootstrap_cg"] / scd100["bootstrap"]["time"] - 1
    V["TIMER_NOTE"] = ("; the timed loop took " + ("within 1 %" if abs(dA) < 0.01 else f"{100 * dA:+.1f} %")
                       + " of the untimed run's time for SCD's method (<code>final_results/flow_results/scd_method_ks3_keep_all_100.json"
                       f"</code>), and {100 * tc:.0f} % more for ours in one process")
    steps = [
        ("Compile the numba code (ours: load it from the disk cache)", compA, tB2["compile"], "", ""),
        ("Start the 16 worker processes (the main process's part)", tA["start_workers"], tB2["start_workers"], SAME, ""),
        ("Read the data; build the patches, the graph and the pricer; π̂", tA["setup"] + tA["pihat"],
         tB2["setup_and_pihat"], DIFF, "SCD's pricer builds their integer program in Gurobi and solves it once"),
        ("J<sub>N</sub>: the distance at π̂", tA["J_N"], tB2["J_N"], DIFF, ""),
        ("τ: 1,000 re-estimates of π̂, on the workers", tA["tau"], tB2["tau"], SAME, ""),
        ("The tightening set: 1,000 random rational types", tA["tau_set"], tB2["tau_set"], SAME, ""),
        ("The tightened solve", tA["tightened"], tB2["tightened"], DIFF, ""),
        (f"The {nd} draws' π̂*, on the workers", tA["bootstrap_pihat"], tB2["draws_pihat"], SAME, ""),
        ("Hand the warm start to the workers", None, tB2["write_warm_start"], "ours only", ""),
        (f"<strong>The bootstrap loop: {nd} distance solves</strong>", scd_loop, ours_loop, DIFF, ""),
        ("Stop the worker processes", tA["stop_workers"], tB2["stop_workers"], SAME, ""),
    ]
    sA = sum(r[1] for r in steps if r[1] is not None)
    sB = sum(r[2] for r in steps if r[2] is not None)
    rows = [[lab, dur(a) if a is not None else "", dur(b), code] for lab, a, b, code, _n in steps]
    rows.append(["The rest (between the timed steps)", dur(scd_whole - sA), dur(ours_whole - sB), ""])
    rows.append({"cls": "fast", "cells": ["The whole test", dur(scd_whole), dur(ours_whole), ""]})
    V["T_STEPS"] = table(["Step", "SCD's method", "Ours", "Code"], rows, num=(1, 2))
    V["STEPS_NOTE"] = (
        '<p class="note">Same code: the same function, the same numbers. τ and the tightening set took '
        f'{dur(sh["tau"]["plain_s"])} and {dur(np.mean([s["plain_s"] for s in sh["tau_set"]["seeds"]]))} before the '
        "shared-step speed-ups of section 4, in both runs. SCD's run was profiled before numba's disk cache was turned "
        f"on: it compiled the solver's code (its master is ours) before its clock started, {dur(compA)}, added here, "
        "and its own heuristic inside its setup. It runs the same warm-up as ours, which with the cache takes "
        f"{dur(nc['on']['times']['compile'])}, so with the cache its whole test would be about "
        f"{dur(compA - nc['on']['times']['compile'])} shorter: under 1 %.</p>")
    scd_s = [q[1] for q in bA["per_draw"]]
    scd_cols = [q[4] for q in bA["per_draw"]]
    ours_s = [q[5] for q in rB0["per_draw"]]
    ours_end = [q[4] for q in rB0["per_draw"]]
    V["FIG_DRAWS"] = draws_chart(scd_s, scd_cols, ours_s, ours_end)

    # inside the loop
    loopB1 = tB1["bootstrap_loop"]

    def lrow(label, sec, calls, total, cls, sub=False):
        return [("sub", label) if sub else label, dur(sec), n0(calls) if calls else "",
                per(sec / calls) if calls else "", pct(sec / total), bar(sec / total, cls)]
    restA_lh = piece(pA, "draw:master/lawson_hanson")[0] + piece(pA, "draw:master")[0]
    addA, rhsA = piece(pA, "draw:add"), pieces_sum(pA, "draw:rhs")
    pricA = pieces_sum(pA, "draw:pricing")
    coveredA = sum(v["s"] for k, v in pA.items() if k.startswith("draw:"))
    rows = [{"cls": "group", "cells": [f"SCD's method: the {nd} draws one after another, {dur(scd_loop)}"]},
            {"cls": "fast", "cells": lrow("Master: Lawson–Hanson over every stored column", mastA[0], mastA[1], scd_loop,
                                          "s-master")},
            lrow("gradient over every stored column", gradA[0], gradA[1], scd_loop, "s-master", True),
            lrow("Cholesky add, entering column", *piece(pA, "draw:master/lawson_hanson/chol_add"), scd_loop,
                 "s-master", True),
            lrow("its Gram row, from the type rows", *piece(pA, "draw:master/lawson_hanson/chol_add/gram_row"),
                 scd_loop, "s-master", True),
            lrow("Cholesky solves", *piece(pA, "draw:master/lawson_hanson/chol_solve"), scd_loop, "s-master", True),
            lrow("Cholesky removes", *piece(pA, "draw:master/lawson_hanson/chol_remove"), scd_loop, "s-master", True),
            lrow("the rest of its loop, and η = Ax", restA_lh, 0, scd_loop, "s-master", True),
            {"cls": "fast", "cells": lrow("Pricing", pricA[0], pricA[1], scd_loop, "s-price")},
            lrow("best-insertion heuristic, 10 random orders", heurA[0], heurA[1], scd_loop, "s-price", True),
            lrow("their integer program, Gurobi on 16 threads", ipA[0], ipA[1], scd_loop, "s-price", True),
            lrow("A new draw's right-hand side and warm start", rhsA[0], rhsA[1], scd_loop, "s-other"),
            lrow("Storing the new column", addA[0], addA[1], scd_loop, "s-other"),
            lrow("The rest: residual, stop tests", scd_loop - coveredA, 0, scd_loop, "s-other")]
    pricB = pieces_sum(pB, "draw:pricing")
    lbB = piece(pB, "draw:lower_bound")
    restoreB = (piece(pB, "draw:restore")[0] + piece(pB, "draw:load")[0], piece(pB, "draw:restore")[1])
    rhsB, etaB, addB = pieces_sum(pB, "draw:rhs"), piece(pB, "draw:eta"), piece(pB, "draw:add")
    coveredB = sum(v["s"] for k, v in pB.items() if k.startswith("draw:"))
    rows += [{"cls": "group", "cells": [f"Ours: the same draws in one process, {dur(loopB1)} with the timers "
                                        f"({dur(ours_loop1)} without); on 16 processes {dur(ours_loop)}"]},
             {"cls": "fast", "cells": lrow("Master: only the priced column enters", enterB[0], enterB[1], loopB1,
                                           "s-master")},
             lrow("Cholesky add, entering column", *piece(pB, "draw:enter/chol_add"), loopB1, "s-master", True),
             lrow("its Gram row, from the type rows", *piece(pB, "draw:enter/chol_add/gram_row"), loopB1, "s-master",
                  True),
             lrow("Cholesky solves (ratio steps)", *piece(pB, "draw:enter/chol_solve"), loopB1, "s-master", True),
             lrow("Cholesky removes", *piece(pB, "draw:enter/chol_remove"), loopB1, "s-master", True),
             lrow("the rest of the step", piece(pB, "draw:enter")[0], 0, loopB1, "s-master", True),
             {"cls": "fast", "cells": lrow("Pricing: the longest path, one sweep", pricB[0], pricB[1], loopB1,
                                           "s-price")},
             lrow("The lower bound from the sweep", lbB[0], lbB[1], loopB1, "s-other"),
             lrow("η = Ax, the master's point", etaB[0], etaB[1], loopB1, "s-other"),
             lrow("Restoring the warm start", restoreB[0], restoreB[1], loopB1, "s-other"),
             lrow("A new draw's right-hand side", rhsB[0], rhsB[1], loopB1, "s-other"),
             lrow("Storing the new column", addB[0], addB[1], loopB1, "s-other"),
             lrow("The rest: residual, stop tests", loopB1 - coveredB, 0, loopB1, "s-other")]
    V["T_LOOP_CMP"] = table(["Piece", "Time", "Calls", "Per call", "Share", ""], rows, num=(1, 2, 3, 4))
    k_start = next(c["k"] for c in B1["solves"] if c["phase"] == "tightened")    # the support every draw starts from
    V["LOOP_NOTE"] = (
        '<p class="note">Shares are of each method\'s own loop. A piece\'s time leaves out the pieces timed inside it, '
        "so the rows of a method add up to its loop. SCD's master is our Lawson–Hanson code, which stands in for their "
        "CPLEX QP; its time grows with the stored columns (the gradient alone reads all of them "
        f"{n0(gradA[1])} times). SCD's heuristic finds an improving type on most calls; their integer program runs "
        f"when it fails: {ipA[1]} times, at {per(ipA[0] / ipA[1])} each.</p>")

    # one column-generation step
    def pr(a, b):
        return times(a / b) if b > 0 else ""
    mB, pB_, oB = enterB[0], pricB[0], loopB1 - enterB[0] - pricB[0]
    mA, pA_, oA = mastA[0], pricA[0], scd_loop - mastA[0] - pricA[0]
    colsA, colsB = bA["columns_added"], rB0["columns"]
    V["T_STEP_COST"] = table(
        ["", "SCD's method", "Ours", "Ratio"],
        [[f"Column-generation steps in the {nd} draws (pricing calls)", n0(nA), n0(nB), f"{nA / nB:.2f}"],
         ["Columns added", n0(colsA), n0(colsB), ""],
         ["Master, per step", per(mA / nA), per(mB / nB), pr(mA / nA, mB / nB)],
         ["Pricing, per step", per(pA_ / nA), per(pB_ / nB), pr(pA_ / nA, pB_ / nB)],
         ["Everything else, per step", per(oA / nA), per(oB / nB), pr(oA / nA, oB / nB)],
         {"cls": "fast", "cells": ["One step in all (ours: the timed run)", per(scd_loop / nA), per(loopB1 / nB),
                                   pr(scd_loop / nA, loopB1 / nB)]}],
        num=(1, 2, 3))
    f_steps, f_cost, f_par = nA / nB, (scd_loop / nA) / (ours_loop1 / nB), ours_loop1 / ours_loop
    V["DECOMP"] = (
        f"<p>The loop's {times(scd_loop / ours_loop)} is the product of three factors, from the untimed runs:</p>"
        f'<p class="formula">{times(scd_loop / ours_loop)} = {f_steps:.2f} (SCD\'s steps ÷ ours) × {f_cost:,.0f} '
        f"(cost of a step, one process each) × {f_par:.1f} (ours on 16 processes)</p>"
        f"<p>Ours takes more steps ({n0(nB)} against {n0(nA)}): it starts every draw from the same small support, "
        "where SCD's later draws find many of their columns already stored. Each of our steps is cheaper by "
        f"{f_cost:,.0f}×, and 16 processes run the draws {f_par:.1f}× faster than one; not 16×, because each process "
        "starts its own copies and the last draws leave cores idle.</p>")
    V["DIFFS"] = table(["", "SCD's method", "Ours"],
                [["Pricing", f"best-insertion heuristic over 10 random orders ({per(heurA[0] / heurA[1])}); their "
                  f"integer program in Gurobi when it finds nothing ({per(ipA[0] / ipA[1])})",
                  f"the longest path through the graph, exact ({per(sweepB[0] / sweepB[1])})"],
                 ["Column store", f"one master for all draws, every column kept: {n0(scd_cols[0])} after the first "
                  f"draw, {n0(scd_cols[-1])} after the last",
                  f"every draw starts from the tightened solve's support, {k_start} columns"],
                 ["Master after each new column", "Lawson–Hanson: a gradient over every stored column, any improving "
                  "column may enter", "only the priced column enters, then the ratio steps"],
                 ["Stop", f"shown below J<sub>N</sub> ({bA['ends']['distance']} draws), else solved to the optimum "
                  f"({bA['ends']['priced']})", f"shown below J<sub>N</sub> ({ends_B['distance']}), else shown above "
                  f"by the lower bound ({ends_B['lb']})"],
                 ["Processes", "one; Gurobi's 16 threads inside the integer program",
                  "16 worker processes, one draw each at a time"],
                 {"cls": "group", "cells": ["The same in both runs"]},
                 ["Data and π̂", "SCD's files, KS's estimator", "the same"],
                 ["τ, the tightening set, the draws", "the same random numbers, the same code", "the same"],
                 ["The master's code", "our Lawson–Hanson cone master, standing in for their CPLEX QP",
                  "the same code, entering one column"],
                 ["Results", f"J<sub>N</sub> = {rA['J_N']['value_as_published']:.2f}, p = {p_A:.3f}",
                  f"the same J<sub>N</sub> and p; the same decision on all {nd} draws"]])

    # ------------------------------------------------------------------ 4. cards
    adds_A = piece(pA, "draw:master/lawson_hanson/chol_add")[1]
    rems_A = piece(pA, "draw:master/lawson_hanson/chol_remove")[1] + piece(pA, "draw:rhs/chol_remove")[1]
    cols_A = bA["columns_added"]
    pdA = bA["per_draw"]                              # [draw, s, columns added, end, columns stored, J*]
    pricedA = [q for q in pdA if q[3] == "priced"]
    priced_share = sum(q[1] for q in pricedA) / scd_loop
    pdB = rB0["per_draw"]                             # [draw, J*, lower bound, columns, end, s]
    lbB_draws = [q for q in pdB if q[4] == "lb"]
    distB_draws = [q for q in pdB if q[4] == "distance"]
    lb_share = sum(q[5] for q in lbB_draws) / sum(q[5] for q in pdB)
    first10A, last10A = float(np.mean(scd_s[:10])), float(np.mean(scd_s[-10:]))
    first10B, last10B = float(np.mean([q[5] for q in pdB[:10]])), float(np.mean([q[5] for q in pdB[-10:]]))
    gp = gpu["loop_pricing"]
    gpu_call, cpu_call = gp["s"] / gp["calls"], pricB[0] / pricB[1]
    loop_cards = [
        card("Enter-only master", [BUILT, T_BOOT, T_SOLV, T_CPU],
             "After a new column enters, the master is solved again, but the other stored columns are not searched for "
             "more to enter.",
             [("Before", "Lawson–Hanson (cone) and the primal active set (simplex) rescan every stored column after each "
                         f"entry and let any improving one in. In SCD's loop on the {nd} draws: {adds_A / cols_A:.1f} "
                         f"Cholesky adds and {rems_A / cols_A:.1f} removes per new column, and a gradient over every "
                         f"stored column {n0(gradA[1])} times."),
              ("Change", "Only the priced column may enter. The ratio steps that follow are unchanged, so the master "
                         "stays optimal on its working set."),
              ("Same answer", "Pricing maximizes over every rational type, stored or not. A stored column that should come "
                              "back is priced again and re-enters from the store, so the stop tests and both bounds are "
                              "those of the full master."),
              ("Measured", f"Master per column-generation step (section 3): {per(mA / nA)} in SCD's loop → "
                           f"{per(mB / nB)} in ours, with one Cholesky add per new column."),
              ("Where", "The bootstrap's master in <code>analysis/bootstrap_fast.py</code>. Also an option of the "
                        'distance solver: <code>method_args={"enter_only": True}</code> for <code>flow_cg</code>, off by '
                        "default (<code>solver/master.py</code>, <code>solver/flow_cg/engine.py</code>, test "
                        "<code>test_enter_only_master</code>); on this instance it halved one distance solve with the "
                        "same certified bracket (<code>analysis/solver_enter_only.py</code> at commit 5ea6c7d).")]),
        card("Lower-bound stop", [BUILT, T_BOOT],
             "A draw also ends as soon as it is shown to be above J<sub>N</sub>.",
             [("Before", "SCD end a draw early only when its distance falls below J<sub>N</sub>. The other draws run to the "
                         f"exact optimum: {len(pricedA)} of the {nd} draws in SCD's loop, {pct(priced_share)} of its "
                         "time."),
              ("Change", "Each pricing sweep yields a certified lower bound on the draw's distance (the polar-cone bound). "
                         "Once its square exceeds J<sub>N</sub>/N, the draw counts as J* ≥ J<sub>N</sub> and stops."),
              ("Same answer", "p is the share of draws with J* ≥ J<sub>N</sub>, so a draw needs that comparison, not J* "
                              "itself. The bound proves the comparison, as SCD's upper bound proves the other side."),
              ("Measured", f"In ours (one process) those {len(lbB_draws)} draws end at their first lower bound above "
                           f"J<sub>N</sub>, after a median {np.median([q[3] for q in lbB_draws]):,.0f} columns each: "
                           f"{pct(lb_share)} of its loop. The other {len(distB_draws)} end below J<sub>N</sub>, as in "
                           "SCD's method.")]),
        card("Fixed warm start", [BUILT, T_BOOT],
             "Every draw starts from the tightened problem's solution, not from the draws before it.",
             [("Before", f"SCD keep every column of every earlier draw: {n0(scd_cols[0])} stored after the first draw, "
                         f"{n0(scd_cols[-1])} after the last. Each draw's master works over more columns, and their draws "
                         f"slow from {first10A:.1f}{NB}s each on the first ten to {last10A:.1f}{NB}s on the last ten "
                         "(section 3's chart)."),
              ("Change", "Every draw starts from the support of the tightened solve, the mixture behind η̂τ; each "
                         "recentered draw is a small perturbation of that point."),
              ("Same answer", "A warm start only changes where the search begins; every draw is still solved to the same "
                              "stops."),
              ("Measured", f"Ours starts every draw from the same {k_start} columns. In one process its draws take "
                           f"{dtime(first10B)} each on the first ten and {dtime(last10B)} on the last ten. The draws no "
                           "longer depend on each other, which the next card uses.")]),
        card("Draws on parallel processes", [BUILT, T_BOOT, T_CPU],
             "The independent draws run on 16 worker processes, one per physical core of the Ryzen 9 9950X.",
             [("What runs", "Each worker is a separate Python process with its own copy of the graph, the pricer and a "
                            "master. The main process hands out draw numbers and collects each draw's result. They are "
                            "processes, not threads: a draw's many small numpy and numba steps hold Python's "
                            "interpreter lock, so threads would wait on each other. The GPU is not used."),
              ("Measured", f"The same {nd} draws: {dur(ours_loop1)} in one process → {dur(ours_loop)} on 16 processes "
                           f"({times(ours_loop1 / ours_loop)}); the whole test {dur(tB0['total'])} → {dur(ours_whole)}, "
                           "as τ's re-estimates also run on the workers. <code>bootstrap_fast.py</code> starts the "
                           f"workers first ({dur(tB2['start_workers'])} of the main process's time); each then imports "
                           "its own copy of the solver and loads the compiled code while the main process runs its own "
                           "steps."),
              ("How many", "16 by default (<code>DEFAULT_WORKERS</code>), any other number with <code>--workers=N</code> "
                           "or <code>bootstrap_test(..., workers=N)</code>; <code>0</code> runs everything in one "
                           "process; a number above the machine's CPU count is capped to it."),
              ("Reproducible", "In the seeded mode draw m has its own random stream, so the result does not depend on "
                               "the number of workers. With the reference draws used here, one process and 16 reach the "
                               "same J*, stop and columns on every draw."),
              ("Why not the GPU", "A GPU runs groups of 32 threads on the same instruction, so it is fast when many "
                                  "identical operations run on different data. Here it prices one draw's sweep at a "
                                  f"time: 25 launches of at most 51 threads, {per(gpu_call)} a call against "
                                  f"{per(cpu_call)} on a CPU core (section 7).")])]
    V["CARDS_LOOP"] = "\n".join(loop_cards)
    ts_ = sh["tau_set"]
    tsp = ts_["plain_pieces"]
    tp_pieces = tsp["pieces_s"]
    tsn = float(np.mean([s["new_s"] for s in ts_["seeds"]]))
    tsp_mean = float(np.mean([s["plain_s"] for s in ts_["seeds"]]))
    est, tau = sh["estimator"], sh["tau"]
    det_share = 1 - tp_pieces["random"] / tsp["total_s"]
    around = [
        card("Re-estimates on the workers", [BUILT, T_BOOT, T_SCD, T_CPU],
             "The 1,000 re-estimates of π̂ behind τ, and the draws' π̂*, run on the worker processes, with the same "
             "random numbers.",
             [("Before", f"One after another in the main process: {dur(tau['plain_s'])} for τ's 1,000. They come from "
                         "one sequential random stream (SCD's design), which seemed to rule out spreading them."),
              ("Change", "The main process steps the stream through each resample (drawing and discarding its "
                         "household indices, 0.2 ms a resample) and hands the generator's state to a worker, which "
                         "redraws the same households and re-estimates."),
              ("Same answer", "The same households, so the same π̂*, bit for bit: τ = "
                              f"{tau['tau']:.6f} either way, and the 1,000 draws' π̂* equal "
                              f"(<code>tests/test_existing_methods.py</code>)."),
              ("Measured", f"τ: {dur(tau['plain_s'])} → {dur(tau['workers_s'])} on 16 workers (plus "
                           f"{dur(tau['start_workers_s'])} to start them, overlapped with J<sub>N</sub>); the 1,000 "
                           f"draws' π̂* in {dur(tau['draws_1000_workers_s'])}."),
              ("Where", "<code>existing_methods/scd_test.py</code>: <code>pihat_draws</code>, <code>start_pool</code>; "
                        "<code>bootstrap_fast.py</code> runs them on its own workers.")]),
        card("Compiled tightening set", [BUILT, T_BOOT, T_SCD, T_CPU],
             "The tightening set's cycle checks and repairs run compiled; the random numbers stay numpy's, in the same "
             "order.",
             [("Before", f"{dur(tsp_mean)} for 1,000 types: {tsp['rounds_per_type_mean']:.0f} rounds of cycle check and "
                         f"repair per type on average ({n0(tsp['rounds'])} in all). {pct(det_share)} of it was "
                         "bookkeeping on a 25-node graph at 20–30 µs a scipy or numpy call: "
                         f"building scipy's sparse matrix {pct(tp_pieces['sparse_matrix'] / tsp['total_s'])}, its strong "
                         f"components {pct(tp_pieces['strong_components'] / tsp['total_s'])}, the repair "
                         f"{pct(tp_pieces['repair'] / tsp['total_s'])}, listing the cyclic components "
                         f"{pct(tp_pieces['cyclic_components'] / tsp['total_s'])}; the random draws "
                         f"{pct(tp_pieces['random'] / tsp['total_s'])}."),
              ("Change", "One numba call per round repairs the budgets drawn in the round before and finds the strong "
                         "components, with scipy's own algorithm (Pearce's iterative Tarjan, ported from "
                         "<code>_traversal.pyx</code>), so the components come in scipy's order. Python only draws the "
                         "random numbers, in the same order as before."),
              ("Same answer", "The same 1,000 types, bit for bit, for five seeds (3 goods) and for 4 and 5 goods; the "
                              "compiled components equal scipy's on 20,000 random graphs."),
              ("Measured", f"{dur(tsp_mean)} → {dur(tsn)} ({times(tsp_mean / tsn)})."),
              ("Where", "<code>existing_methods/scd_test.py</code>: <code>tau_types</code>, <code>_tau_round</code>, "
                        "<code>_scc_labels</code>.")]),
        card("Leaner estimator", [BUILT, T_BOOT, T_SCD, T_CPU],
             "The same estimator with less overhead per call.",
             [("Before", f"{est['plain_ms']:.1f} ms a re-estimate, for arithmetic that is tens of µs per year: dozens of "
                         "small numpy and scipy calls per year, scipy's QR wrappers, and the BLAS libraries waking 24 "
                         "threads for 10 × 10 matrices."),
              ("Change", "LAPACK called directly (the routines, workspace sizes and memory layouts scipy uses), a compiled "
                         "sort and running sum, <code>bincount</code> for the sums per patch, each power once, one BLAS "
                         "thread while the main process re-estimates."),
              ("Same answer", "The same numbers, bit for bit, for 3, 4 and 5 goods."),
              ("Measured", f"{est['plain_ms']:.1f} → {est['new_ms']:.1f} ms a re-estimate in one process "
                           f"({est['new_ms_blas_threads']:.1f} ms with BLAS's own threads)."),
              ("Where", "<code>existing_methods/scd_test.py</code>: <code>pihat_endogenous</code>, <code>_qr_solve</code>, "
                        "<code>_cdf_sums</code>, <code>one_blas_thread</code>.")]),
        card("numba's disk cache", [BUILT, T_SOLV, T_BOOT, T_SCD, T_CPU],
             "Compiled CPU code is saved to disk and loaded by later runs, instead of compiled again in every process.",
             [("Before", "numba compiled every CPU kernel on its first use in each process: in the main process and "
                         f"again in each of the 16 workers. Our 100-draw test took {dur(nc['off']['times']['total'])} "
                         f"with the cache off, {dur(nc['off']['times']['compile'])} of it the main process's warm-up; "
                         "the rest of the compiling shows up in the steps that first call a kernel, and τ waits for the "
                         "workers to finish theirs."),
              ("Change", "<code>cache=True</code> on every numba kernel of <code>solver/</code> and "
                         "<code>existing_methods/</code>, from one switch, <code>NUMBA_CACHE</code> in "
                         "<code>solver/defaults.py</code> (<code>SARP_RUM_NUMBA_CACHE=0</code> turns it off). The machine "
                         "code is saved in <code>__pycache__</code>; numba compiles again when a kernel's file changes, "
                         "when numba is upgraded, or on another CPU. No kernel calls a kernel of another file or reads "
                         "another file's globals, so that check covers every kernel."),
              ("Same answer", "The same machine code: the same draws with the cache off and on, and every test passes "
                              "with it."),
              ("Measured", f"Our 100-draw test {dur(nc['off']['times']['total'])} → "
                           f"{dur(nc['on']['times']['total'])}; the warm-up {dur(nc['off']['times']['compile'])} → "
                           f"{dur(nc['on']['times']['compile'])}. The first run after a change compiles once and saves."),
              ("GPU code", "The GPU kernels are CuPy's <code>RawKernel</code> and <code>RawModule</code>; CuPy already "
                           "keeps their compiled code on disk (<code>~/.cupy/kernel_cache</code>).")])]
    V["CARDS_AROUND"] = "\n".join(around)

    # ------------------------------------------------------------------ 5. how they add up, on the same 100 draws
    V["T_PATH"] = table(
        ["Run", "Draws solved on", "Bootstrap loop", "Faster than the row above", "Whole test", "Decisions"],
        [["SCD's method (section 3)", "1 process (Gurobi: 16 threads)", dur(scd_loop), "", dur(scd_whole), "reference"],
         ["Ours: our pricing, the enter-only master, the lower-bound stop, the fixed warm start", "1 process",
          dur(ours_loop1), times(scd_loop / ours_loop1), dur(tB0["total"]),
          "the same" if chk["same_decisions_A_B0"] else "differ"],
         {"cls": "fast", "cells": ["Ours, the draws on parallel processes", "16 processes", dur(ours_loop),
                                   times(ours_loop1 / ours_loop), dur(ours_whole),
                                   "the same" if chk["B2_reproduces_B0"] else "differ"]}],
        num=(2, 3, 4))

    def frow(label, tt, p=None, cls=None):
        dp = tt.get("draws_pihat", tt.get("bootstrap_pihat_in_main", 0.0))
        cells = [label, dur(tt["compile"]) if "compile" in tt else "", dur(tt["J_N"]), dur(tt["tau"]),
                 dur(tt["tau_set"]), dur(tt["tightened"]), dur(dp), dur(tt["bootstrap_loop"]), dur(tt["total"]),
                 f"{p:.3f}" if p is not None else ""]
        return {"cls": cls, "cells": cells} if cls else cells
    V["T_FAST"] = table(["Run, the same 100 draws", "Compile", "J<sub>N</sub>", "τ", "Tightening set", "Tightened",
                         "Draws' π̂*", "Loop", "Whole test", "p"],
                        [frow("16 processes, first run: before the faster shared steps", w16["times"], w16["p_value"]),
                         frow("16 processes, the faster shared steps, numba's cache off", nc["off"]["times"]),
                         frow("16 processes, the faster shared steps, the cache on", tB2, rB2["p_value"], cls="fast"),
                         frow("One process", tB0, rB0["p_value"]),
                         frow("GPU pricing, the draws in the one process on the GPU", tG, gpu["p_value"])],
                        num=(1, 2, 3, 4, 5, 6, 7, 8, 9))
    V["FAST_NOTE"] = (
        '<p class="note">Every row reaches the same decision on every draw. The first run predates the shared-step '
        "speed-ups of section 4 (τ and the tightening set in the main process, uncompiled); its compiling was not "
        "timed apart. With the cache off every process compiles the numba code; with it on they load it from disk "
        "(the cache-off record keeps the times only). In one process, τ's 1,000 re-estimates run in the main "
        "process too. GPU pricing: section 7.</p>")

    # ------------------------------------------------------------------ 6. SCD's published time
    fit_a, fit_b, est_k, est_m = scd_1000_estimate(scd_s, scd_cols, [q[2] for q in bA["per_draw"]], M=nk)
    lo, hi = min(est_k, est_m), max(est_k, est_m)
    hrs = f"{lo:.1f}–{hi:.1f}"
    V["PUBLISHED"] = (
        "<p>SCD report 58,225 s for this test (KS data 1975–1999, 3 goods, 1,000 draws; their Table II, "
        '"Heur.–Upper Bounds") on a quad-core 2.6 GHz processor with CPLEX 12.8. Their code times only the bootstrap '
        f"loop. On this machine their method's loop takes {dur(scd_loop)} for the first {nd} draws (section 3), "
        f"and ours {dur(ours_loop)}. Ours has also run all {nk:,} draws: the loop in {dur(k16t['bootstrap_loop'])} on "
        f"16 processes ({dur(k1t['bootstrap_loop'])} in one process), the whole test in {dur(k16t['total'])}. SCD's "
        f"method has not been run for {nk:,} draws here; the projection below stands in for it.</p>"
        f'<p class="note">With every column kept, SCD\'s draws keep getting slower ({last10A:.1f}{NB}s each by draw '
        f"{nd}). A fit to its first {nd} draws ({fit_a:.1f}{NB}s a draw plus {fit_b:.2f}{NB}s per 1,000 stored "
        f"columns) puts {nk:,} draws at {hrs} hours on this machine, its draws in one process as its method runs "
        f"them (Gurobi on 16 threads), most of it in the master (our Lawson–Hanson "
        f"code, standing in for their CPLEX QP): about {est_k:.1f}{NB}h if the columns a draw adds keep falling as "
        f"over its first draws, about {est_m:.1f}{NB}h if its time per draw keeps rising as fast. Our draws do not "
        f"slow down: in one process {1e3 * tB0['bootstrap_loop'] / nd:.1f}{NB}ms a draw over the first {nd}, "
        f"{1e3 * k1t['bootstrap_loop'] / nk:.1f}{NB}ms over all {nk:,}.</p>")
    V["SCD_1000_HOURS"] = hrs

    # the summary's second table: the 1,000 draws of SCD's Table II test
    around = (scd_whole - scd_loop) + (nk / nd - 1) * tA["bootstrap_pihat"]
    hr = f"{hrs}{NB}h"
    V["T_SUMMARY_1000"] = (
        f"<h4>All {nk:,} draws, the size of SCD's Table II test</h4>"
        + table(["", "SCD, published (their machine)", "SCD on this machine (projected; 1 process)",
                 "Ours, 1 process", "Ours, 16 processes"],
                [[f"Bootstrap loop ({nk:,} solves)", f"58,225{NB}s ({58225 / 3600:.1f}{NB}h)", hr,
                  dur(k1t["bootstrap_loop"]), dur(k16t["bootstrap_loop"])],
                 {"cls": "fast", "cells": ["Whole test", "not reported", hr, dur(k1t["total"]), dur(k16t["total"])]},
                 ["p", "0.492 (their draws)", "–", f"{k1['p_value']:.3f}", f"{k16['p_value']:.3f}"]],
                num=(1, 2, 3, 4))
        + "<p class=\"note\">SCD's method solves its draws in one process, one after another: every draw starts from "
        "all the columns of the draws before it, so they cannot be spread over processes without changing the method. "
        "Its integer program runs on Gurobi's 16 threads and the π̂ re-estimates on 16 processes, as in its measured "
        "run, so the projection is for one process. "
        f"Ours: measured, on 16 processes and in one process, with the same J*, stop and columns on "
        f"every draw; its first {nd} draws are the ones above. SCD's method was run on the first {nd} draws only, "
        f"so its {nk:,}-draw time is section 6's projection from them (its draws slow down as its column store "
        f"grows); the steps around its loop add about {around:.0f}{NB}s. On the loop, ours on 16 processes is "
        f"{lo * 3600 / k16t['bootstrap_loop']:,.0f}–"
        f"{hi * 3600 / k16t['bootstrap_loop']:,.0f}× faster than that projection, and "
        f"{lo * 3600 / k1t['bootstrap_loop']:,.0f}–{hi * 3600 / k1t['bootstrap_loop']:,.0f}× in one process. "
        "SCD's published time is their loop on their machine (a quad-core 2.6 GHz processor, CPLEX 12.8), so it "
        "is not a same-machine comparison. The p-values differ because the draws do: this port draws them with "
        "numpy's random numbers, SCD's C++ with C's <code>rand()</code>.</p>")

    # ------------------------------------------------------------------ 7. CPU or GPU
    g, w = scd100["graph"], scd100["layer_widths"]
    V["NODES"], V["ARCS"] = f"{g['nodes']:,}", f"{g['arcs']:,}"
    V["LAYERS"] = ", ".join(str(x) for x in w)
    V["N_LAYERS"] = str(len(w))
    V["WIDEST"] = f"{max(w)} nodes (layer {int(np.argmax(w))})"
    V["SWEEP_CPU"], V["SWEEP_GPU"] = per(cpu_call), per(gpu_call)
    V["CALL_RATIO"] = f"{gpu_call / cpu_call:.0f}"
    V["REST_CPU"], V["REST_GPU"] = dur(loopB1 - pricB[0]), dur(gpu_loop - gp["s"])
    V["GPU_QUEUE"] = dur(gp["s"])
    V["PRICE_SHARE"] = pct(pricB[0] / loopB1)
    V["T_DEVICE"] = table(
        ["Ours, the same 100 draws", "Pricing calls", "Pricing", "Per call", "The rest of the loop", "Bootstrap loop",
         "Whole test"],
        [["CPU pricing, the draws in one process (timed)", n0(pricB[1]), dur(pricB[0]), per(cpu_call),
          dur(loopB1 - pricB[0]), dur(loopB1), dur(tB1["total"])],
         ["GPU pricing, the draws in one process", n0(gp["calls"]), dur(gp["s"]), per(gpu_call),
          dur(gpu_loop - gp["s"]), dur(gpu_loop), dur(gpu_whole)],
         {"cls": "fast", "cells": ["CPU pricing, the draws on 16 processes", "", "", "", "", dur(ours_loop),
                                   dur(ours_whole)]}],
        num=(1, 2, 3, 4, 5, 6))

    # ------------------------------------------------------------------ 8. next steps, 9. review and reproduce
    big = sorted(((k, v) for k, v in tB2.items() if k != "total"), key=lambda kv: -kv[1])[:3]
    names = {"tau": "τ", "tau_set": "the tightening set", "bootstrap_loop": "the loop", "compile": "loading the code",
             "setup_and_pihat": "setup and π̂", "J_N": "J<sub>N</sub>", "stop_workers": "stopping the workers",
             "start_workers": "starting the workers", "draws_pihat": "the draws' π̂*", "tightened": "the tightened solve",
             "write_warm_start": "handing over the warm start"}
    V["NEXT"] = (f"<p>Our whole test is now {dur(ours_whole)} for 100 draws; its largest pieces are "
                 + ", ".join(f"{names.get(k, k)} ({dur(v)})" for k, v in big)
                 + ". The designs below speed up the loop itself, which matters for more draws and larger "
                 "instances.</p>")
    enter_rest = piece(pB, "draw:enter")[0]
    V["MASTER_GAIN"] = (f"In the profile the entering step is {pct(enterB[0] / loopB1)} of our loop; "
                        f"{pct(enter_rest / max(enterB[0], 1e-12))} of it is the Python between its Cholesky calls.")
    V["REPRODUCE"] = (
        "<pre><code>cd analysis\n"
        "python -I scd_bootstrap.py ../data/ks_fes ../final_results/flow_results/scd_method_ks3_keep_all_100.json --pricing=scd "
        "--keep=all --threads=16 --reps=100 --tau-reps=1000 --verify=0    # SCD's method, about 13 min\n"
        "python -I bootstrap_fast.py ../data/ks_fes ../final_results/flow_results/bootstrap_fast_reference_w16_100.json "
        "--draws=reference --reps=100 --workers=16\n"
        "python -I shared_steps.py ../data/ks_fes ../final_results/flow_results/shared_steps.json         # section 4, the shared steps\n"
        "python -I profile_compare.py ../data/ks_fes ../final_results/flow_results/profile_compare.json   # section 3 (about 15 min)\n"
        "python -I profile_compare.py ../data/ks_fes ../final_results/flow_results/profile_compare.json --only=B   # ours alone, 1 min\n"
        "python -I numba_cache.py ../data/ks_fes ../final_results/flow_results/numba_cache.json           # the cache off and on\n"
        "python -I bootstrap_fast.py ../data/ks_fes ../final_results/flow_results/bootstrap_fast_reference_gpu_100.json "
        "--draws=reference --reps=100 --workers=16 --device=gpu    # section 7; alone on the GPU\n"
        "python -I bootstrap_fast.py ../data/ks_fes ../final_results/flow_results/bootstrap_fast_reference_w16_1000.json "
        "--draws=reference --reps=1000 --workers=16    # all 1,000 draws\n"
        "python -I bootstrap_fast.py ../data/ks_fes ../final_results/flow_results/bootstrap_fast_reference_w0_1000.json "
        "--draws=reference --reps=1000 --workers=0     # all 1,000 draws, one process\n"
        "python -I make_final_results.py                                              # ../final_results/Numerical1/\n"
        "python -I build_speedup_page.py                                               # this page</code></pre>"
        '<p class="note">All steps with their outputs: <code>analysis/README.md</code>; the runs as CSV, one row '
        "each: <code>final_results/Numerical1/</code>. "
        "SCD's method from the repository root: <code>python -m "
        "existing_methods.scd_test data/ks_fes out.json --pricing=scd --keep=all --threads=16 --workers=16</code> "
        "(<code>existing_methods/README.md</code>).</p>")
    V["FOOTER"] = ("sarp-rum-solver · github.com/mingxiz/sarp-rum-solver (private) · built by "
                   "analysis/build_speedup_page.py from final_results/flow_results/profile_compare.json, scd_method_ks3_keep_all_100.json, "
                   "bootstrap_fast_reference_w16_100.json, bootstrap_fast_reference_gpu_100.json, "
                   "bootstrap_fast_reference_w16_1000.json, bootstrap_fast_reference_w0_1000.json, shared_steps.json "
                   f"and numba_cache.json · solver {version} (the 1,000-draw runs; the 100-draw runs were measured on "
                   f"0.1.2, and {version} repeats them draw for draw) · {rB2['machine']}; CPU: AMD Ryzen 9 9950X, "
                   "16 cores.")
    s = tpl
    for k, v in V.items():
        s = s.replace(f"<!--{k}-->", v)
    left = re.findall(r"<!--[A-Z0-9_]+-->", s)
    assert not left, left
    out = f"{out_dir}/speedup.html"
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print(f"{out}: {len(s.encode('utf-8')):,} bytes")


if __name__ == "__main__":
    main()
