"""Article charts for model 17, from outputs/ (run_model_17.py)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

OUT = HERE / "outputs"
curves = pd.read_pickle(OUT / "qini_curves.pkl")
m = dict(l.strip().split("=", 1) for l in open(OUT / "key_metrics.txt") if "=" in l)

# 1. Qini curve (production outcome) vs random targeting, with the permutation null's spread.
c = curves["y_gs36"]
frac, gain, rnd = map(np.array, (c["frac"], c["gain"], c["random"]))
null = np.array(c["null_areas"])
fig, ax = sc.new((8.8, 5))
ax.plot(frac * 100, rnd, color=sc.TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)), label="Random targeting")
ax.plot(frac * 100, gain, color=sc.SERIES[0], linewidth=2, label="Targeting by the uplift model")
ax.set_xlabel("Share of players targeted, ranked by predicted uplift (%)")
ax.set_ylabel("Cumulative extra Game Score per 36 (weighted)")
ax.legend(loc="upper left")
ax.text(0.98, 0.06, f"Beats {np.mean(null < c['area']) * 100:.0f}% of 500 shuffled rankings · p = {float(m['y_gs36_qini_perm_p']):.2f}",
        transform=ax.transAxes, ha="right", color=sc.TEXT, fontsize=10)
ax.set_title("The uplift model barely beats picking at random", pad=24)
sc.subtitle(ax, "Qini curve · outcome = change in Game Score per 36 minutes after a coaching change")
sc.source(fig, "Source: stats.nba.com game logs via nba_api · coaching changes from Wikipedia · 2012-13 to 2022-23")
sc.save(fig, OUT / "qini_curve.png")

# 2. Actual uplift by predicted-uplift quartile, both outcomes.
import matplotlib.pyplot as plt
sc.style()
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=200)
for ax, (y, lab) in zip(axes, [("y_min", "Minutes per game"), ("y_gs36", "Game Score per 36")]):
    segs = [m[f"{y}_segment_{i}"].split("|") for i in range(1, 5)]
    names = [s[0].replace(" (lowest)", "\nlowest").replace(" (highest)", "\nhighest") for s in segs]
    vals = [float(s[2].split("=")[1]) for s in segs]
    cols = [sc.SERIES[0] if v > 0 else sc.SERIES[1] for v in vals]
    bars = ax.bar(names, vals, color=cols, width=0.55)
    sc.round_bars(ax, bars, radius=0.04)
    for x, v in enumerate(vals):
        ax.text(x, v + (0.06 if v >= 0 else -0.06), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                color=sc.TEXT, fontsize=10)
    ax.axhline(0, color=sc.TEXT_2, linewidth=1)
    ax.set_title(lab, fontsize=11.5, pad=8)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Predicted uplift quartile", fontsize=9.5)
    ax.set_ylim(min(vals) - 0.5, max(vals) + 0.5)
axes[0].set_ylabel("Actual effect: treated minus control\n(propensity-weighted)", fontsize=9.5)
fig.suptitle("If the model worked, the bars would climb left to right", x=0.01, ha="left", fontsize=14,
             fontweight="bold", color=sc.TEXT)
fig.text(0.01, 0.905, "Minutes go the wrong way entirely. Production climbs, but not by more than chance.",
         fontsize=10, color=sc.TEXT_2)
sc.source(fig, "Source: stats.nba.com via nba_api · 19 mid-season coaching changes · 201 players vs 5,463 control rows")
fig.tight_layout(rect=(0, 0.04, 1, 0.89))
fig.savefig(OUT / "uplift_by_quartile.png", bbox_inches="tight", pad_inches=0.25)
plt.close(fig)
print("saved charts")
