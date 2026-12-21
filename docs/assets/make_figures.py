"""Generate the README figures (plain SVG + CSS, no dependencies).

    python docs/assets/make_figures.py          # writes docs/assets/{architecture,gift_eval,progress}.svg

Scores are copied from README.md, tsfm/reports/EXPERIMENTS.md and tsfm/benchmarks/gift_eval/reference/.
Colors: blue = data and our model, orange = forecast, neutral inks for text and references.
Every figure carries its own light and dark palette (prefers-color-scheme).
"""

from __future__ import annotations

import math
import random
from pathlib import Path

HERE = Path(__file__).parent
FONT = 'system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif'
MONO = 'ui-monospace,SFMono-Regular,Menlo,Consolas,monospace'

PALETTE = """
svg{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;
--ring:rgba(11,11,11,.10);--box:#f3f2ee;--blue:#2a78d6;--orange:#eb6834;--neutral:#b9b8b0}
@media (prefers-color-scheme:dark){svg{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;
--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--box:#232322;--blue:#3987e5;
--orange:#d95926;--neutral:#55544f}}
text{font-family:%s;fill:var(--ink)}
.bg{fill:var(--bg);stroke:var(--ring)}
.title{font-size:20px;font-weight:600}
.sub{font-size:13px;fill:var(--ink2)}
.lbl{font-size:13px;fill:var(--ink2)}
.small{font-size:11.5px;fill:var(--muted)}
.strong{font-size:13px;font-weight:600}
.mono{font-family:%s;font-size:12px;fill:var(--ink2)}
.num{font-size:13px;font-variant-numeric:tabular-nums}
.grid{stroke:var(--grid);stroke-width:1}
.halo{paint-order:stroke;stroke:var(--bg);stroke-width:5px;stroke-linejoin:round}
.axis{stroke:var(--axis);stroke-width:1}
""" % (FONT, MONO)


def svg(w: int, h: int, body: list[str], css: str, label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{label}"><style>{PALETTE}{css}</style>'
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" class="bg"/>'
            + "".join(body) + "</svg>\n")


# ====================================================================== architecture
class Timeline:
    """CSS keyframes on one looping cycle: every element appears at its time, holds, and
    fades out together at the end of the cycle."""

    def __init__(self, period: float, hide: float, gone: float) -> None:
        self.T, self.hide, self.gone = period, hide, gone
        self.rules: list[str] = []
        self.n = 0

    def p(self, t: float) -> str:
        return f"{100 * t / self.T:.2f}%"

    def _add(self, base: str, frames: str) -> str:
        self.n += 1
        name = f"a{self.n}"
        self.rules.append(f".{name}{{{base}animation:{name} {self.T}s linear infinite}}"
                          f"@keyframes {name}{{{frames}}}")
        return name

    def fade(self, start: float, dur: float = 0.4) -> str:
        p, e = self.p, start + dur
        return self._add("", f"0%,{p(start)}{{opacity:0}}{p(e)},{p(self.hide)}{{opacity:1}}"
                             f"{p(self.gone)},100%{{opacity:0}}")

    def draw(self, start: float, dur: float) -> str:  # path with pathLength="1"
        p, e = self.p, start + dur
        return self._add("stroke-dasharray:1 1;",
                         f"0%,{p(start)}{{stroke-dashoffset:1;opacity:1}}"
                         f"{p(e)},{p(self.hide)}{{stroke-dashoffset:0;opacity:1}}"
                         f"{p(self.gone)},100%{{stroke-dashoffset:0;opacity:0}}")

    def pulse(self, start: float, dur: float = 0.5) -> str:  # a short dash running down a line
        p, e = self.p, start + dur
        return self._add("stroke-dasharray:.3 1.3;",
                         f"0%,{p(start)}{{stroke-dashoffset:.3;opacity:0}}{p(start + .02)}{{opacity:1}}"
                         f"{p(e)}{{stroke-dashoffset:-1;opacity:1}}{p(e + .02)},100%{{stroke-dashoffset:-1;opacity:0}}")

    def fill(self, start: float, dur: float = 0.3) -> str:  # empty query -> filled latent
        p, e = self.p, start + dur
        return self._add("", f"0%,{p(start)}{{fill-opacity:0}}{p(e)},{p(self.hide)}{{fill-opacity:1}}"
                             f"{p(self.gone)},100%{{fill-opacity:0}}")

    def unfold(self, start: float, dur: float, x: float, y: float) -> str:
        p, e = self.p, start + dur
        return self._add(f"transform-origin:{x}px {y}px;",
                         f"0%,{p(start)}{{transform:scaleX(0);opacity:1}}"
                         f"{p(e)},{p(self.hide)}{{transform:scaleX(1);opacity:1}}"
                         f"{p(self.gone)},100%{{transform:scaleX(1);opacity:0}}")


def architecture() -> str:
    W, H = 960, 600
    tl = Timeline(period=14.0, hide=12.8, gone=13.4)
    X0, ORIGIN, XEND, PW = 40, 560, 920, 40          # 13 history patches, 9 future queries
    NP, NQ = (ORIGIN - X0) // PW, (XEND - ORIGIN) // PW
    CY, AXIS = 190, 262
    GAP = (207, 233)                                    # missing values inside patch 5

    def level(x: float) -> float:
        t = x - X0
        return CY - 0.035 * t + 22 * math.sin(2 * math.pi * t / 104) + 7 * math.sin(2 * math.pi * t / 37 + 1)

    random.seed(3)
    xs = list(range(X0, ORIGIN + 1, 4))
    ys = {x: level(x) + random.gauss(0, 2.0) for x in xs}
    pts, pen = [], False
    for x in xs:
        if GAP[0] < x < GAP[1]:
            pen = False
            continue
        pts.append(f"{'L' if pen else 'M'}{x},{ys[x]:.1f}")
        pen = True
    last_y = ys[ORIGIN]

    fut = list(range(ORIGIN, XEND + 1, 4))

    def med(x: float) -> float:  # anchored on the last observed value, then the pattern continues
        w = min(1.0, (x - ORIGIN) / 40)
        return (1 - w) * last_y + w * level(x)

    def sd(x: float) -> float:
        return 2.0 + 0.055 * (x - ORIGIN)

    def band(z: float) -> str:
        up = [f"{x},{med(x) - z * sd(x):.1f}" for x in fut]
        dn = [f"{x},{med(x) + z * sd(x):.1f}" for x in reversed(fut)]
        return "M" + " L".join(up) + " L" + " L".join(dn) + "Z"

    o: list[str] = []
    a = o.append
    a('<text x="40" y="46" class="title">How the model forecasts</text>')
    a('<text x="40" y="68" class="sub">Encoder, predictor and quantile head · 4.25M parameters · '
      'trained on synthetic data only</text>')

    # ---- time axis: history | forecast
    a(f'<text x="{X0}" y="104" class="small">history (any length, the last 4096 steps)</text>')
    a(f'<text x="{ORIGIN + 12}" y="104" class="small">forecast (up to 1024 steps in one pass)</text>')
    grid = tl.fade(2.0)
    for k in range(1, NP):
        a(f'<line x1="{X0 + k * PW}" y1="116" x2="{X0 + k * PW}" y2="{AXIS}" class="grid {grid}"/>')
    a(f'<text x="{X0 + 4 * PW + 2}" y="128" class="small {tl.fade(0.9)}">missing</text>')
    a(f'<rect x="{GAP[0]}" y="134" width="{GAP[1] - GAP[0]}" height="{AXIS - 134}" fill="url(#hatch)" '
      f'class="{tl.fade(0.9)}"/>')
    a(f'<line x1="{X0}" y1="{AXIS}" x2="{XEND}" y2="{AXIS}" class="axis"/>')
    a(f'<line x1="{ORIGIN}" y1="92" x2="{ORIGIN}" y2="{AXIS}" stroke="var(--axis)" stroke-dasharray="3 3"/>')
    a(f'<text x="{X0 + 2}" y="128" class="mono {tl.fade(1.6)}">u = asinh((x − μ) / σ)</text>')
    a(f'<text x="{X0 + 2}" y="144" class="small {tl.fade(1.6)}">μ, σ: visible history only</text>')
    a(f'<path d="{" ".join(pts)}" pathLength="1" fill="none" stroke="var(--blue)" stroke-width="2" '
      f'stroke-linejoin="round" class="{tl.draw(0.0, 1.6)}"/>')

    # ---- forecast fan (unfolds from the origin), median anchored on the last value
    fan = tl.unfold(8.0, 1.4, ORIGIN, CY)
    a(f'<g class="{fan}">')
    for z, op in ((1.28, .14), (0.84, .16), (0.52, .18), (0.25, .22)):  # q10-90, q20-80, q30-70, q40-60
        a(f'<path d="{band(z)}" fill="var(--orange)" fill-opacity="{op}"/>')
    a('<path d="M' + " L".join(f"{x},{med(x):.1f}" for x in fut) + '" fill="none" stroke="var(--orange)" '
      'stroke-width="2" stroke-linejoin="round"/>')
    a('</g>')
    a(f'<circle cx="{ORIGIN}" cy="{last_y:.1f}" r="4.5" fill="var(--orange)" stroke="var(--bg)" stroke-width="2" '
      f'class="{tl.fade(8.0)}"/>')
    a(f'<text x="{XEND}" y="128" text-anchor="end" class="small {tl.fade(9.2)}">9 quantiles, 0.1 … 0.9</text>')
    a(f'<text x="{XEND}" y="{AXIS - 8}" text-anchor="end" class="small {tl.fade(9.2)}">'
      f'median starts at the last observed value</text>')

    # ---- tokens and queries
    TY, TH = 292, 26

    for k in range(NP):
        x = X0 + k * PW + 4
        missing = k == 4
        a(f'<rect x="{x}" y="{TY}" width="{PW - 8}" height="{TH}" rx="4" fill="var(--blue)" '
          f'fill-opacity="{.45 if missing else .9}" class="{tl.fade(2.7 + 0.07 * k, 0.25)}"/>')
    for k in range(NQ):
        x = ORIGIN + k * PW + 4
        a(f'<rect x="{x}" y="{TY}" width="{PW - 8}" height="{TH}" rx="4" fill="none" stroke="var(--orange)" '
          f'stroke-width="1.5" stroke-dasharray="3 2.5" class="{tl.fade(4.9 + 0.06 * k, 0.25)}"/>')
        a(f'<rect x="{x}" y="{TY}" width="{PW - 8}" height="{TH}" rx="4" fill="var(--orange)" '
          f'class="{tl.fill(6.6 + 0.05 * k)}"/>')
        # head: latent -> 16 steps x 9 quantiles, drawn as a tick up to the forecast
        a(f'<line x1="{x + 16}" y1="{TY - 3}" x2="{x + 16}" y2="{AXIS + 4}" stroke="var(--orange)" '
          f'stroke-width="1.5" class="{tl.fade(7.4 + 0.05 * k, 0.2)}"/>')

    # ---- encoder and predictor
    EY, EH = 360, 54
    PY, PH = 448, 54
    a(f'<rect x="{X0}" y="{EY}" width="{ORIGIN - X0 - 8}" height="{EH}" rx="8" fill="var(--box)" stroke="var(--ring)"/>')
    a(f'<text x="{X0 + 16}" y="{EY + 23}" class="strong">Encoder · 6 blocks</text>')
    a(f'<text x="{X0 + 16}" y="{EY + 42}" class="small">bidirectional attention with RoPE · SwiGLU · RMSNorm · d = 192</text>')
    a(f'<rect x="{X0}" y="{PY}" width="{XEND - X0}" height="{PH}" rx="8" fill="var(--box)" stroke="var(--ring)"/>')
    a(f'<text x="{X0 + 16}" y="{PY + 23}" class="strong">Predictor · 3 blocks</text>')
    a(f'<text x="{X0 + 16}" y="{PY + 42}" class="small">attends over the encoded history and the future queries together</text>')

    for k in range(NP):  # tokens -> encoder -> predictor
        cx = X0 + k * PW + PW / 2
        a(f'<line x1="{cx}" y1="{TY + TH}" x2="{cx}" y2="{EY}" class="grid"/>')
        a(f'<line x1="{cx}" y1="{TY + TH}" x2="{cx}" y2="{EY}" pathLength="1" stroke="var(--blue)" '
          f'stroke-width="2" class="{tl.pulse(3.7 + 0.03 * k)}"/>')
        a(f'<line x1="{cx}" y1="{EY + EH}" x2="{cx}" y2="{PY}" class="grid"/>')
        a(f'<line x1="{cx}" y1="{EY + EH}" x2="{cx}" y2="{PY}" pathLength="1" stroke="var(--blue)" '
          f'stroke-width="2" class="{tl.pulse(5.4 + 0.03 * k, 0.4)}"/>')
    for k in range(NQ):  # queries <-> predictor
        cx = ORIGIN + k * PW + PW / 2
        a(f'<line x1="{cx}" y1="{TY + TH}" x2="{cx}" y2="{PY}" class="grid"/>')
        a(f'<line x1="{cx}" y1="{TY + TH}" x2="{cx}" y2="{PY}" pathLength="1" stroke="var(--orange)" '
          f'stroke-width="2" class="{tl.pulse(5.6 + 0.03 * k, 0.6)}"/>')

    a(f'<text x="{X0}" y="{TY + TH + 22}" class="small halo {tl.fade(2.6)}">13 patches of 16 steps → tokens '
      f'(16 values + 16 mask bits)</text>')
    a(f'<text x="{ORIGIN + 4}" y="{TY + TH + 22}" class="small halo {tl.fade(4.9)}">learned future queries</text>')

    # ---- head, as text
    a(f'<text x="{X0}" y="540" class="strong">Head</text>')
    a(f'<text x="{X0 + 46}" y="540" class="lbl">each query → 16 steps × 9 quantiles. '
      f'Median = last observed value + learned offset; the other quantiles</text>')
    a(f'<text x="{X0 + 46}" y="560" class="lbl">are the median ± cumulative softplus widths, so they never cross. '
      f'Output mapped back with the inverse of asinh.</text>')

    defs = ('<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
            'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="var(--axis)" '
            'stroke-width="2"/></pattern></defs>')
    css = "".join(tl.rules) + "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return svg(W, H, [defs] + o, css, "Animated diagram of the forecaster: a history is normalized, cut into "
               "16-step patches, encoded, then a predictor attends over the encoded history and learned "
               "future queries, and a head turns each query into 16 steps by 9 quantiles.")


# ====================================================================== GIFT-Eval bars
GIFT = [  # model, detail, rel. MASE, ours
    ("Timestral-28M", "28M parameters", 0.678, False),
    ("Timestral-5M", "5M parameters", 0.705, False),
    ("tsfm (ours)", "4.25M · synthetic data only", 0.767, True),
    ("Chronos-Bolt-Small", "48M · real + synthetic data", 0.822, False),
    ("Seasonal Naive", "baseline", 1.000, False),
    ("Naive", "baseline", 1.270, False),
]


def gift_eval() -> str:
    W, ROW, TOP = 960, 46, 108
    H = TOP + ROW * len(GIFT) + 54
    X0, X1, VMAX = 300, 880, 1.3

    def sx(v: float) -> float:
        return X0 + (X1 - X0) * v / VMAX

    o: list[str] = []
    a = o.append
    a('<text x="40" y="46" class="title">GIFT-Eval, zero-shot</text>')
    a('<text x="40" y="68" class="sub">97 configurations · geometric mean of MASE relative to Seasonal Naive · '
      'lower is better</text>')
    for v in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        x = sx(v)
        a(f'<line x1="{x:.1f}" y1="{TOP - 12}" x2="{x:.1f}" y2="{TOP + ROW * len(GIFT) - 10}" class="grid"/>')
        a(f'<text x="{x:.1f}" y="{TOP + ROW * len(GIFT) + 10}" text-anchor="middle" class="small">{v:.2f}</text>')
    rules = []
    for i, (name, detail, v, ours) in enumerate(GIFT):
        y = TOP + i * ROW
        a(f'<text x="40" y="{y + 9}" class="{"strong" if ours else "lbl"}">{name}</text>')
        a(f'<text x="40" y="{y + 26}" class="small">{detail}</text>')
        w = sx(v) - X0
        cls = f"b{i}"
        rules.append(f".{cls}{{transform-origin:{X0}px 0;animation:grow .9s cubic-bezier(.2,.7,.2,1) {0.12 * i:.2f}s both}}")
        color = "var(--blue)" if ours else "var(--neutral)"
        # square at the baseline, 4px rounded data end
        a(f'<path class="{cls}" fill="{color}" d="M{X0},{y - 2} h{w - 4:.1f} a4,4 0 0 1 4,4 v14 a4,4 0 0 1 -4,4 '
          f'h{-(w - 4):.1f}z"/>')
        a(f'<text x="{sx(v) + 8:.1f}" y="{y + 14}" class="num" style="font-weight:{600 if ours else 400}">{v:.3f}</text>')
    xr = sx(1.0)
    a(f'<line x1="{xr:.1f}" y1="{TOP - 16}" x2="{xr:.1f}" y2="{TOP + ROW * len(GIFT) - 10}" stroke="var(--ink2)" '
      f'stroke-dasharray="4 3"/>')
    a(f'<text x="{X0}" y="{H - 18}" class="small">Reference scores: official GIFT-Eval leaderboard, same 97 configurations. '
      f'Ours: mean of 2 seeds.</text>')
    css = "".join(rules) + "@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}" \
          "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return svg(W, H, o, css, "Bar chart of GIFT-Eval relative MASE: Timestral-28M 0.678, Timestral-5M 0.705, "
               "tsfm 0.767, Chronos-Bolt-Small 0.822, Seasonal Naive 1.000, Naive 1.270.")


# ====================================================================== progress line
STEPS = [  # label, rel. MASE
    ("V0", 1.103), ("V1", 0.966), ("+ sym. avg.", 0.927), ("E0", 0.895),
    ("calendar", 0.865), ("full horizon", 0.855), ("asinh norm.", 0.796), ("long context", 0.790),
    ("CauKer", 0.778), ("horizon cap", 0.772), ("finetune", 0.767),
]
REFS = [("Seasonal Naive", 1.000), ("Chronos-Bolt-Small", 0.822), ("Timestral-5M", 0.705)]


def progress() -> str:
    W, H = 960, 400
    L, R, T, B = 70, 770, 96, 330
    YMIN, YMAX = 0.68, 1.12

    def sy(v: float) -> float:
        return B - (B - T) * (v - YMIN) / (YMAX - YMIN)

    def sx(i: int) -> float:
        return L + 30 + (R - L - 60) * i / (len(STEPS) - 1)

    o: list[str] = []
    a = o.append
    a('<text x="40" y="46" class="title">From 1.103 to 0.767</text>')
    a('<text x="40" y="68" class="sub">GIFT-Eval relative MASE after each change that was kept · lower is better</text>')
    for v in (0.7, 0.8, 0.9, 1.0, 1.1):
        y = sy(v)
        a(f'<line x1="{L}" y1="{y:.1f}" x2="{R}" y2="{y:.1f}" class="grid"/>')
        a(f'<text x="{L - 10}" y="{y + 4:.1f}" text-anchor="end" class="small">{v:.1f}</text>')
    for name, v in REFS:
        y = sy(v)
        a(f'<line x1="{L}" y1="{y:.1f}" x2="{R}" y2="{y:.1f}" stroke="var(--ink2)" stroke-dasharray="4 3"/>')
        a(f'<text x="{R + 10}" y="{y + 4:.1f}" class="small">{name} {v:.3f}</text>')
    path = "M" + " L".join(f"{sx(i):.1f},{sy(v):.1f}" for i, (_, v) in enumerate(STEPS))
    a(f'<path d="{path}" pathLength="1" fill="none" stroke="var(--blue)" stroke-width="2" stroke-linejoin="round" '
      f'class="line"/>')
    rules = [".line{stroke-dasharray:1 1;animation:draw 2.2s ease-out both}"
             "@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}"
             "@keyframes pop{from{opacity:0}to{opacity:1}}"]
    for i, (name, v) in enumerate(STEPS):
        x, y = sx(i), sy(v)
        delay = 2.2 * i / (len(STEPS) - 1)
        rules.append(f".p{i}{{animation:pop .3s {delay:.2f}s both}}")
        last = i == len(STEPS) - 1
        crowded = any(0 < sy(r) - (y - 16) < 14 or abs(sy(r) - (y - 16)) < 6 for _, r in REFS)
        ty = y + 22 if crowded else y - 12
        a(f'<g class="p{i}"><circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="var(--blue)" stroke="var(--bg)" stroke-width="2"/>'
          f'<text x="{x:.1f}" y="{ty:.1f}" text-anchor="middle" class="num halo" '
          f'style="font-weight:{600 if last else 400}">{v:.3f}</text></g>')
        a(f'<text x="{x:.1f}" y="{B + 22 + 16 * (i % 2)}" text-anchor="middle" class="small">{name}</text>')
    a(f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" class="axis"/>')
    css = "".join(rules) + "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return svg(W, H, o, css, "Line chart of GIFT-Eval relative MASE across the kept changes: "
               + ", ".join(f"{n} {v:.3f}" for n, v in STEPS) + ".")


if __name__ == "__main__":
    for name, fn in (("architecture", architecture), ("gift_eval", gift_eval), ("progress", progress)):
        (HERE / f"{name}.svg").write_text(fn(), encoding="utf-8")
        print(f"-> {HERE / (name + '.svg')}")
