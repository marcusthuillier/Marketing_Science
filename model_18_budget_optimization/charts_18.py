"""Article charts for model 18, from outputs/fit.pkl and outputs/club_season_panel.csv."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc
import matplotlib.pyplot as plt

OUT = HERE / "outputs"
fit = pd.read_pickle(OUT / "fit.pkl")
panel = pd.read_csv(OUT / "club_season_panel.csv")
theta, POS = fit["theta"], ["Goalkeeper", "Defender", "Midfield", "Attack"]
LBL = {"Goalkeeper": "Goalkeeper", "Defender": "Defence", "Midfield": "Midfield", "Attack": "Attack"}

# 1. Response curves per position, observed range solid, extrapolation dashed.
sc.style()
fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), dpi=200, sharey=True)
for i, (ax, p) in enumerate(zip(axes, POS)):
    b, k = theta[5 + i], theta[9 + i]
    obs_hi = panel[p + "_idx"].quantile(0.95)
    x = np.linspace(0, 1.5, 300)
    yv = b * x / (k + x)
    inside = x <= obs_hi
    ax.plot(x[inside], yv[inside], color=sc.SERIES[0], linewidth=2.2)
    ax.plot(x[~inside], yv[~inside], color=sc.SERIES[0], linewidth=1.5, linestyle=(0, (3, 3)), alpha=0.7)
    ax.axvspan(0, obs_hi, color="#f3f3f3", zorder=0)
    ax.set_title(LBL[p], fontsize=11.5, pad=8, loc="left")
    ax.set_xlabel("Value index (1.0 = median squad)", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.tick_params(labelsize=8.5)
    ax.text(0.03, 0.93, f"95% of clubs\nbelow {obs_hi:.2f}", transform=ax.transAxes, fontsize=8.5, color=sc.TEXT_2, va="top")
axes[0].set_ylabel("Points per game contributed", fontsize=9.5)
fig.suptitle("Where the data runs out, the curves keep going", x=0.01, ha="left", fontsize=14, fontweight="bold", color=sc.TEXT)
fig.text(0.01, 0.9, "Hill saturation curve per position · shaded = where 95% of club-seasons actually sit · dashed = extrapolation",
         fontsize=10, color=sc.TEXT_2)
sc.source(fig, "Source: open Transfermarkt dataset (dcaribou/transfermarkt-datasets) · big five leagues 2012-13 to 2023-24 · 1,089 club-seasons")
fig.tight_layout(rect=(0, 0.05, 1, 0.87))
fig.savefig(OUT / "response_curves.png", bbox_inches="tight", pad_inches=0.25)
plt.close(fig)

# 2. Actual vs optimised split at the median budget.
m = dict(l.strip().split("=", 1) for l in open(OUT / "key_metrics.txt") if "=" in l)
actual = fit["actual_share"]
unc = fit["allocs"]["Median squad (1.0)"] / 1.0
obs = fit["allocs_obs"]["Median squad (1.0)"] / 1.0
rows = [("What clubs actually do", actual), ("Optimizer, limited to\nsplits clubs really use", obs),
        ("Optimizer, no limits", unc)]
fig, ax = sc.new((9.5, 4.4))
cols = [sc.SERIES[3], sc.SERIES[0], sc.SERIES[2], sc.SERIES[1]]
for y, (lab, sh) in enumerate(reversed(rows)):
    left = 0
    for i, p in enumerate(POS):
        ax.barh([y], [sh[i] * 100 - 0.4], left=left + 0.2, color=cols[i], height=0.55, label=LBL[p] if y == 0 else None)
        if sh[i] > 0.06:
            ax.text(left + sh[i] * 50, y, f"{sh[i] * 100:.0f}%", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        left += sh[i] * 100
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in reversed(rows)])
ax.set_xlim(0, 100)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of squad value (%)")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
ax.set_title("Left alone, the optimizer wants a €157m goalkeeper", pad=24)
sc.subtitle(ax, f"Median big-five squad · realistic re-split adds {float(m['ppg_gain_obs_Median']):.3f} points per game (~{float(m['ppg_gain_obs_Median']) * 38:.1f} a season)")
sc.source(fig, "Source: open Transfermarkt dataset · values deflated to each season's median big-five squad")
sc.save(fig, OUT / "allocation_comparison.png")
print("saved charts")
