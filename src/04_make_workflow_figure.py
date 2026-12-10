"""Fig. 3 of the paper: study workflow (diagram, no data).

v1.1.0: drawn natively at the printed width of the IEEE Access two-column page (6.85 in) and saved
at 600 dpi (>= 4110 px wide), with the font sizes the v1.0.0 figure had once scaled to that width.
Line breaks and box widths were revised so that no text crosses a box border; the script checks
this before saving.
"""
from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # all paths below are relative to the repository root
os.makedirs("results/figures", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 600})

W_IN, H_IN = 6.85, 2.95                       # printed width of a full-width figure
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100); ax.set_ylim(0, 43); ax.axis("off")
C = {"data": "#e8eef7", "feat": "#eaf4ea", "model": "#fdf1e0", "eval": "#f3e8f3"}
FT, FB, FN = 8.0, 6.5, 6.6                    # title, body and note font sizes (pt)
boxes = []


def box(x, y, w, h, title, body, c):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=c, ec="#444444", lw=0.8)
    ax.add_patch(p)
    t1 = ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=FT, weight="bold")
    t2 = ax.text(x + w / 2, y + h - 5.4, body, ha="center", va="top", fontsize=FB, linespacing=1.32)
    boxes.append((p, (t1, t2)))


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))


box(0.8, 5.5, 19.6, 35.5, "NASA POWER",
    "Daily point data,\nRE community\n10 cities, 2020–2025\n\nTarget:\nALLSKY_SFC_SW_DWN\n(kWh m$^{-2}$ day$^{-1}$)\n\n"
    "Predictors: T2M,\nT2M_MAX, T2M_MIN,\nRH2M, WS2M, PS,\nPRECTOTCORR,\nTOA_SW_DWN, CLOUD_AMT", C["data"])
box(23.4, 5.5, 18.8, 35.5, "Predictor sets",
    "F0: meteorological\nT2M, RH2M, WS2M, PS,\nPRECTOTCORR\n\nF1: + astronomical + DTR\nTOA_SW_DWN, DTR,\n"
    "sin/cos(day of year)\n\nF2: + cloud amount\nCLOUD_AMT\n(upper-bound scenario)", C["feat"])
box(45.2, 23.5, 24.4, 17.5, "Training 2020–2023",
    "n = 1461 days\nLinear, CART, SVR, RF, GBT, GAM\nGrid search with TimeSeriesSplit\n(4 folds); ex-ante model\n"
    "selection by cross-validated RMSE", C["model"])
box(45.2, 5.5, 24.4, 13.5, "Independent test years",
    "2024 (n = 366)   2025 (n = 365)\nno refitting, no tuning\non test data", C["model"])
box(72.8, 5.5, 26.4, 35.5, "Evaluation",
    "MAE, RMSE, nRMSE, MBE, R$^2$\n\nReferences:\nsmoothed climatology\n(training years)\npersistence (previous day)\n\n"
    "Skill = 1 − RMSE / RMSE$_\\mathrm{ref}$\n\nDiebold–Mariano test\n(HAC variance, HLN, Holm)\n\n"
    "Variance decomposition (η²)\nGrouped permutation importance\nCovariate-shift diagnostics", C["eval"])
arrow(20.9, 23.25, 22.9, 23.25)
arrow(42.7, 32.0, 44.7, 32.0)
arrow(42.7, 12.0, 44.7, 12.0)
arrow(57.4, 23.0, 57.4, 19.6)
ax.text(58.4, 21.3, "frozen models", ha="left", va="center", fontsize=6.2, style="italic", color="#333333")
arrow(70.1, 12.0, 72.3, 12.0)
arrow(70.1, 32.0, 72.3, 32.0)
ax.text(50, 1.3, "Strict chronological separation: no information from 2024–2025 enters training, tuning, or model selection.",
        ha="center", fontsize=FN, style="italic", color="#333333")

# check: every text block lies inside its box, with a margin of 0.3 data units
fig.canvas.draw()
inv = ax.transData.inverted()
bad = []
for p, texts in boxes:
    x0, y0, w, h = p.get_x(), p.get_y(), p.get_width(), p.get_height()
    for t in texts:
        (a, b), (c, d) = inv.transform(t.get_window_extent())
        if not (a >= x0 + 0.3 and c <= x0 + w - 0.3 and b >= y0 + 0.3 and d <= y0 + h - 0.3):
            bad.append(f"{t.get_text()[:30]!r}: x {a:.1f}-{c:.1f} in {x0:.1f}-{x0 + w:.1f}; "
                       f"y {b:.1f}-{d:.1f} in {y0:.1f}-{y0 + h:.1f}")
assert not bad, "text outside box:\n" + "\n".join(bad)

fig.savefig("results/figures/Fig3_workflow.png")      # full canvas: exactly 6.85 in x 600 dpi = 4110 px
fig.savefig("results/figures/Fig3_workflow.pdf")
print("Fig3_workflow ok")
