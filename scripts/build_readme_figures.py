"""Render README charts from the committed result summaries only.

Run from any directory: python scripts/build_readme_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
INK, BLUE, MUTED, GRID = "#21323b", "#286b82", "#6d7d85", "#e8eef0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def rows(name):
    with (ROOT / "results" / name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def one(data, **where):
    matches = [r for r in data if all(r[k] == v for k, v in where.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {where}, got {len(matches)}")
    return matches[0]


def dotplot(ax, labels, vals, highlight, limits, ticks, baseline=None, decimals=2):
    yy = np.arange(len(labels))[::-1]
    if baseline is not None:
        ax.axvline(baseline, color="#b9c8cd", lw=1, ls="--", zorder=0)
    for i, (y, v) in enumerate(zip(yy, vals)):
        ax.plot(v, y, "o", ms=9, color=highlight.get(i, MUTED),
                mec="white", mew=1.1, zorder=3)
        ax.text(v + (limits[1] - limits[0]) * .025, y,
                f"{v:.{decimals}f}", ha="left", va="center", color=INK,
                fontsize=9.8, fontweight="bold")
    ax.set_yticks(yy, labels)
    ax.set_xlim(*limits)
    ax.set_ylim(-.5, len(labels)-.5)
    ax.set_xticks(ticks)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", colors=MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


low, blur, equip = (rows(n) for n in
    ("confirmatory_lowlight.csv", "followup_blur_mixed.csv", "equipment_residual.csv"))

low_arms = [("Raw", "raw"), ("CLAHE", "clahe"),
            ("Gate, no denoise", "gate_without_denoise"),
            ("Adaptive denoise gate", "gate_adaptive_denoise"),
            ("Fixed denoise gate*", "gate_fixed_denoise")]
low_data = [one(low, exposure="0.055", method=m) for _,m in low_arms]
assert all(int(r["words"]) == 400 for r in low_data)
low_vals = [float(r["exact_pct"]) for r in low_data]

blur_arms = [("Raw", "raw"), ("NAFNet", "nafnet"),
             ("Wiener, true PSF†", "wiener_oracle"),
             ("Wiener, PSF error", "wiener_both_error")]
blur_data = [one(blur, condition="blur", method=m) for _,m in blur_arms]
assert all(int(r["n"]) == 300 for r in blur_data)
blur_vals = [100 * float(r["exact_accuracy"]) for r in blur_data]

fig, ax = plt.subplots(1, 2, figsize=(14.6, 4.7))
fig.subplots_adjust(left=.17, right=.97, top=.78, bottom=.19, wspace=.46)
dotplot(ax[0], [v[0] for v in low_arms], low_vals, {3:BLUE, 4:INK},
        (60, 86), [60, 65, 70, 75, 80], baseline=low_vals[0])
dotplot(ax[1], [v[0] for v in blur_arms], blur_vals, {1:BLUE, 2:INK},
        (55, 90), [60, 70, 80], baseline=blur_vals[0])
ax[0].set_title("LOW LIGHT  /  IIIT5K", loc="left", color=INK, fontsize=13, fontweight="bold", pad=13)
ax[1].set_title("MOTION BLUR  /  IIIT5K", loc="left", color=INK, fontsize=13, fontweight="bold", pad=13)
ax[0].set_xlabel("Exact word match (%) · 400 crops · exposure 0.055", fontsize=9.8, color=MUTED)
ax[1].set_xlabel("Exact word match (%) · 300 matched crops", fontsize=9.8, color=MUTED)
fig.text(.17,.91,"Public benchmark results", color=INK, fontsize=17, fontweight="bold")
fig.text(.17,.045,"* Secondary fixed-denoise ablation. Primary low-light contrast: adaptive gate vs the same gate without denoising.   † True-PSF Wiener is an oracle.",
         color=MUTED, fontsize=8.8)
fig.savefig(ASSETS/"public_results.png", dpi=170)
plt.close(fig)

equipment_arms = [("Raw", "raw"), ("CLAHE", "clahe"),
                  ("CLAHE + residual", "clahe_residual")]
equipment_data = [one(equip, split="test", condition="low_light_motion_blur", method=m)
                  for _,m in equipment_arms]
assert all(int(r["images"]) == 6 and int(r["target_labeled"]) == 6 for r in equipment_data)
psnr = [float(r["mean_psnr_db"]) for r in equipment_data]
hits = [int(r["target_hits"]) for r in equipment_data]
fig, ax = plt.subplots(1, 2, figsize=(14.6, 4.5))
fig.subplots_adjust(left=.17, right=.97, top=.78, bottom=.2, wspace=.47)
labels = [v[0] for v in equipment_arms]
dotplot(ax[0], labels, psnr, {1:BLUE, 2:INK}, (0,22), [0,5,10,15,20])
dotplot(ax[1], labels, hits, {1:BLUE, 2:INK}, (0,7), [0,2,4,6], decimals=0)
ax[0].set_title("PAIRED IMAGE FIDELITY", loc="left", color=INK, fontsize=13, fontweight="bold", pad=13)
ax[1].set_title("DOWNSTREAM TARGET RETRIEVAL", loc="left", color=INK, fontsize=13, fontweight="bold", pad=13)
ax[0].set_xlabel("Mean PSNR vs aligned clean image (dB)", fontsize=9.8, color=MUTED)
ax[1].set_xlabel("Target present in an OCR line (of 6)", fontsize=9.8, color=MUTED)
fig.text(.17,.91,"Combined low light + motion blur  /  equipment photos", color=INK,
         fontsize=17, fontweight="bold")
fig.text(.17,.045,"Six physical-photo sources · fixed 7-pixel simulated blur · validation-selected checkpoint · provisional target strings · exploratory test.",
         color=MUTED, fontsize=8.8)
fig.savefig(ASSETS/"equipment_results.png", dpi=170)
plt.close(fig)
print("Created README result figures in", ASSETS)
