"""Generate the README figures (plain SVG + CSS, no dependencies).

    python docs/assets/make_figures.py          # writes docs/assets/{architecture,gift_eval,fev_bench,progress}.svg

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
    W, H = 960, 632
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
    a('<text x="40" y="68" class="sub">TSFM v6.1 / v7-10M · 9.98–9.99M parameters · '
      'multi-patch, bidirectional over the history</text>')

    # ---- time axis: history | forecast
    a(f'<text x="{X0}" y="104" class="small">history (up to 32,768 steps)</text>')
    a(f'<text x="{ORIGIN + 12}" y="104" class="small">forecast (up to 1024 steps in one pass, then rolled out)</text>')
    grid = tl.fade(2.0)
    for k in range(1, NP):
        a(f'<line x1="{X0 + k * PW}" y1="116" x2="{X0 + k * PW}" y2="{AXIS}" class="grid {grid}"/>')
    a(f'<text x="{X0 + 4 * PW + 2}" y="{AXIS - 8}" class="small halo {tl.fade(0.9)}">missing</text>')
    a(f'<rect x="{GAP[0]}" y="134" width="{GAP[1] - GAP[0]}" height="{AXIS - 134}" fill="url(#hatch)" '
      f'class="{tl.fade(0.9)}"/>')
    a(f'<line x1="{X0}" y1="{AXIS}" x2="{XEND}" y2="{AXIS}" class="axis"/>')
    a(f'<line x1="{ORIGIN}" y1="92" x2="{ORIGIN}" y2="{AXIS}" stroke="var(--axis)" stroke-dasharray="3 3"/>')
    a(f'<text x="{X0 + 2}" y="128" class="mono {tl.fade(1.6)}">u = asinh((x − μ) / σ), fp32</text>')
    a(f'<text x="{X0 + 2}" y="144" class="small {tl.fade(1.6)}">global and last-256 window, history only · velocity du · observed mask</text>')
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
    a(f'<text x="{XEND}" y="128" text-anchor="end" class="small {tl.fade(9.2)}">21 or 41 monotone quantiles</text>')
    a(f'<text x="{XEND}" y="{AXIS - 8}" text-anchor="end" class="small {tl.fade(9.2)}">'
      f'median anchored on the last observed value</text>')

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
        # head: latent -> p steps x Q quantiles, drawn as a tick up to the forecast
        a(f'<line x1="{x + 16}" y1="{TY - 3}" x2="{x + 16}" y2="{AXIS + 4}" stroke="var(--orange)" '
          f'stroke-width="1.5" class="{tl.fade(7.4 + 0.05 * k, 0.2)}"/>')

    # ---- encoder and predictor
    EY, EH = 360, 54
    PY, PH = 448, 54
    a(f'<rect x="{X0}" y="{EY}" width="{ORIGIN - X0 - 8}" height="{EH}" rx="8" fill="var(--box)" stroke="var(--ring)"/>')
    a(f'<text x="{X0 + 16}" y="{EY + 23}" class="strong">Multi-patch adapter · native p ∈ {4, 8, 16}</text>')
    a(f'<text x="{X0 + 16}" y="{EY + 42}" class="small">one embedding per patch size · 4 input channels → d = 256</text>')
    a(f'<rect x="{X0}" y="{PY}" width="{XEND - X0}" height="{PH}" rx="8" fill="var(--box)" stroke="var(--ring)"/>')
    a(f'<text x="{X0 + 16}" y="{PY + 23}" class="strong">12 asymmetric blocks · K-invariant</text>')
    a(f'<text x="{X0 + 16}" y="{PY + 42}" class="small">history: bidirectional FlashAttention-2 · future queries: cross-attention to history, causal among themselves</text>')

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

    a(f'<text x="{X0}" y="{TY + TH + 22}" class="small halo {tl.fade(2.6)}">patches of p steps → tokens '
      f'(u, local u, du, mask)</text>')
    a(f'<text x="{ORIGIN + 4}" y="{TY + TH + 22}" class="small halo {tl.fade(4.9)}">learned future queries</text>')

    # ---- head and inference, as text
    a(f'<text x="{X0}" y="536" class="strong">Head</text>')
    a(f'<text x="{X0 + 76}" y="536" class="lbl">shared trunk + one projection per patch size + causal out_conv, '
      f'added to the last observed value (last_u).</text>')
    a(f'<text x="{X0 + 76}" y="556" class="lbl">Median ± cumulative softplus widths: 21 quantiles (v6.1) or 41 (v7), '
      f'including the 9 GIFT-Eval levels.</text>')
    a(f'<text x="{X0}" y="592" class="strong">Inference</text>')
    a(f'<text x="{X0 + 76}" y="592" class="lbl">smart multi-patch: average the patch-size passes suited to the '
      f'context length.</text>')
    a(f'<text x="{X0 + 76}" y="612" class="lbl">Symmetric: forecast x and −x, average the mirrored quantiles.</text>')

    defs = ('<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
            'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="var(--axis)" '
            'stroke-width="2"/></pattern></defs>')
    css = "".join(tl.rules) + "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return svg(W, H, [defs] + o, css, "Animated diagram of TSFM v6.1 and v7-10M: the history is normalized and cut into patches of 4, 8 "
               "or 16 steps, 12 asymmetric blocks process history and future queries, and a shared head "
               "outputs monotone quantiles.")


# ====================================================================== GIFT-Eval bars
GIFT = [  # model, detail, rel. MASE, ours  (official test split, 97 configurations)
    ("Timestral-28M", "28M parameters", 0.678, False),
    ("Timestral-5M", "5M parameters", 0.705, False),
    ("TimesFM-2.5", "200M parameters", 0.705, False),
    ("tsfm_v4 hybrid (ours)", "15.8M · synthetic + GiftEvalPretrain", 0.706, True),
    ("tsfm_v4 synthetic (ours)", "15.8M · 100 % synthetic", 0.737, True),
    ("tsfm V1 (ours)", "4.25M · 100 % synthetic", 0.767, True),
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
    a('<text x="40" y="46" class="title">GIFT-Eval official test split, zero-shot</text>')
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
      f'Ours: v4 one seed each, V1 mean of 2 seeds.</text>')
    css = "".join(rules) + "@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}" \
          "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return svg(W, H, o, css, "Bar chart of GIFT-Eval test relative MASE (97 configurations): "
               + ", ".join(f"{n} {v:.3f}" for n, _, v, _ in GIFT) + ".")


# ====================================================================== progress line
TEST_STEPS = [  # label, rel. MASE on the official test split (97 configurations)
    ("V0", 1.103), ("9 quant.", 0.966), ("sym. avg.", 0.927), ("enc.+pred.", 0.895),
    ("calendar", 0.865), ("full horizon", 0.855), ("asinh norm.", 0.796), ("long context", 0.790),
    ("CauKer", 0.778), ("horizon cap", 0.772), ("V1", 0.767), ("V4 synth", 0.737), ("V4 hyb. S2", 0.706),
]
DEV_STEPS = [  # label, rel. MASE on dev_clean (96 configurations), ordered by score
    ("B0 (V1)", 0.770), ("V2", 0.759), ("V3-A", 0.734), ("V4 synth", 0.718), ("V6.1 synth 10M", 0.717),
    ("V5 10.1M", 0.706), ("V4 hyb. S2", 0.699), ("V6.1 hyb. 10M", 0.693), ("V4 hyb. S3", 0.691),
]
REFS = [("Seasonal Naive", 1.000), ("Chronos-Bolt-Small", 0.822), ("Timestral-5M", 0.705)]


def progress() -> str:
    W, H = 960, 700
    L, R = 70, 770
    o: list[str] = []
    a = o.append
    rules = ["@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}"
             "@keyframes pop{from{opacity:0}to{opacity:1}}"]
    a('<text x="40" y="46" class="title">Progress, GIFT-Eval relative MASE</text>')
    a('<text x="40" y="68" class="sub">Lower is better · two different splits, not comparable with each other</text>')

    def panel(key, steps, top, bottom, ymin, ymax, ticks, refs, title):
        def sy(v: float) -> float:
            return bottom - (bottom - top) * (v - ymin) / (ymax - ymin)

        def sx(i: int) -> float:
            return L + 30 + (R - L - 60) * i / (len(steps) - 1)

        a(f'<text x="40" y="{top - 22}" class="strong">{title}</text>')
        for v in ticks:
            a(f'<line x1="{L}" y1="{sy(v):.1f}" x2="{R}" y2="{sy(v):.1f}" class="grid"/>')
            a(f'<text x="{L - 10}" y="{sy(v) + 4:.1f}" text-anchor="end" class="small">{v:.2f}</text>')
        for name, v in refs:
            y = sy(v)
            a(f'<line x1="{L}" y1="{y:.1f}" x2="{R}" y2="{y:.1f}" stroke="var(--ink2)" stroke-dasharray="4 3"/>')
            a(f'<text x="{R + 10}" y="{y + 4:.1f}" class="small">{name} {v:.3f}</text>')
        path = "M" + " L".join(f"{sx(i):.1f},{sy(v):.1f}" for i, (_, v) in enumerate(steps))
        a(f'<path d="{path}" pathLength="1" fill="none" stroke="var(--blue)" stroke-width="2" '
          f'stroke-linejoin="round" class="line"/>')
        for i, (name, v) in enumerate(steps):
            x, y = sx(i), sy(v)
            rules.append(f".{key}{i}{{animation:pop .3s {2.2 * i / (len(steps) - 1):.2f}s both}}")
            last = i == len(steps) - 1
            crowded = any(0 < sy(r) - (y - 16) < 14 or abs(sy(r) - (y - 16)) < 6 for _, r in refs)
            ty = y + 22 if crowded else y - 12
            a(f'<g class="{key}{i}"><circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="var(--blue)" stroke="var(--bg)" '
              f'stroke-width="2"/><text x="{x:.1f}" y="{ty:.1f}" text-anchor="middle" class="num halo" '
              f'style="font-weight:{600 if last else 400}">{v:.3f}</text></g>')
            a(f'<text x="{x:.1f}" y="{bottom + 20 + 16 * (i % 2)}" text-anchor="middle" class="small">{name}</text>')
        a(f'<line x1="{L}" y1="{bottom}" x2="{R}" y2="{bottom}" class="axis"/>')

    rules.append(".line{stroke-dasharray:1 1;animation:draw 2.2s ease-out both}")
    panel("t", TEST_STEPS, 126, 366, 0.66, 1.12, (0.7, 0.8, 0.9, 1.0, 1.1), REFS,
          "Official test split (97 configurations): changes kept, in order")
    panel("d", DEV_STEPS, 460, 640, 0.68, 0.78, (0.70, 0.72, 0.74, 0.76, 0.78), [],
          "dev_clean split (96 configurations): milestones ordered by score, one seed")
    css = "".join(rules) + "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return svg(W, H, o, css, "Two line charts of GIFT-Eval relative MASE. Official test split: "
               + ", ".join(f"{n} {v:.3f}" for n, v in TEST_STEPS) + ". dev_clean split: "
               + ", ".join(f"{n} {v:.3f}" for n, v in DEV_STEPS) + ".")


# ====================================================================== fev-bench bars
FEV = [  # model, detail, (rel. SQL all, unseen), (rel. MASE all, unseen)
    ("V4 Synth Long+", "15.8M · synthetic", (0.5967, 0.5764), (0.7284, 0.7009)),
    ("V6.1 Synth", "9.99M · synthetic", (0.5960, 0.5732), (0.7264, 0.6954)),
    ("V5 Full", "10.1M · hybrid", (0.5726, 0.5520), (0.7027, 0.6751)),
    ("V6.1 Hybrid", "9.99M · hybrid", (0.5603, 0.5389), (0.6878, 0.6589)),
    ("V4 Hybrid S3", "15.8M · hybrid", (0.5561, 0.5358), (0.6826, 0.6551)),
]


def fev_bench() -> str:
    W, ROW, TOP = 960, 56, 138
    H = TOP + ROW * len(FEV) + 70
    VMAX, SPAN = 0.8, 290
    panels = (("rel. SQL", 190, 2), ("rel. MASE", 570, 3))
    o: list[str] = []
    a = o.append
    a('<text x="40" y="46" class="title">fev-bench, zero-shot</text>')
    a('<text x="40" y="68" class="sub">AutoGluon fev benchmark · geometric mean relative to a point-forecast '
      'Seasonal Naive (= 1.0) · lower is better</text>')
    a(f'<rect x="40" y="86" width="12" height="12" rx="2" fill="var(--blue)"/>'
      f'<text x="58" y="96" class="lbl">all 100 tasks</text>')
    a(f'<rect x="170" y="86" width="12" height="12" rx="2" fill="var(--blue)" fill-opacity=".45"/>'
      f'<text x="188" y="96" class="lbl">61 tasks with no dataset-name overlap with pretraining or GIFT-Eval</text>')
    bottom = TOP + ROW * len(FEV)
    rules = []
    for title, x0, idx in panels:
        a(f'<text x="{x0}" y="{TOP - 18}" class="strong">{title}</text>')
        for v in (0.0, 0.2, 0.4, 0.6, 0.8):
            x = x0 + SPAN * v / VMAX
            a(f'<line x1="{x:.1f}" y1="{TOP - 8}" x2="{x:.1f}" y2="{bottom - 6}" class="grid"/>')
            a(f'<text x="{x:.1f}" y="{bottom + 12}" text-anchor="middle" class="small">{v:.1f}</text>')
        for i, row in enumerate(FEV):
            for j, v in enumerate(row[idx]):
                y, w, cls = TOP + i * ROW + 18 * j, SPAN * v / VMAX, f"f{idx}{i}{j}"
                rules.append(f".{cls}{{transform-origin:{x0}px 0;animation:grow .9s cubic-bezier(.2,.7,.2,1) "
                             f"{0.12 * i:.2f}s both}}")
                a(f'<rect class="{cls}" x="{x0}" y="{y}" width="{w:.1f}" height="14" rx="3" fill="var(--blue)" '
                  f'fill-opacity="{1 if j == 0 else .45}"/>')
                a(f'<text x="{x0 + w + 6:.1f}" y="{y + 12}" class="num">{v:.3f}</text>')
    for i, (name, detail, _, _) in enumerate(FEV):
        y = TOP + i * ROW
        a(f'<text x="40" y="{y + 13}" class="strong">{name}</text>')
        a(f'<text x="40" y="{y + 30}" class="small">{detail}</text>')
    a(f'<text x="40" y="{H - 20}" class="small">One seed per model, no task failed. The Seasonal Naive reference '
      'is a point forecast, which flatters the SQL skill of probabilistic models.</text>')
    css = "".join(rules) + "@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}" \
          "@media (prefers-reduced-motion:reduce){*{animation:none!important}}"
    return svg(W, H, o, css, "Bar chart of fev-bench results, all 100 tasks then 61 unseen tasks: "
               + "; ".join(f"{n} rel. SQL {q[0]:.4f} and {q[1]:.4f}, rel. MASE {m[0]:.4f} and {m[1]:.4f}"
                           for n, _, q, m in FEV) + ".")


if __name__ == "__main__":
    for name, fn in (("architecture", architecture), ("gift_eval", gift_eval), ("fev_bench", fev_bench),
                     ("progress", progress)):
        (HERE / f"{name}.svg").write_text(fn(), encoding="utf-8")
        print(f"-> {HERE / (name + '.svg')}")
