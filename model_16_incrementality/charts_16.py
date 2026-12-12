"""Article charts for model 16, from outputs/ (run_model_16.py)."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc
import matplotlib.pyplot as plt

OUT = HERE / "outputs"
res = pd.read_csv(OUT / "signing_effects.csv", dtype={"season": str})
curves = json.load(open(OUT / "synthetic_curves.json"))
SHORT = {"Virgil van Dijk": "Van Dijk", "Pierre-Emerick Aubameyang": "Aubameyang", "Bruno Fernandes": "Bruno Fernandes",
         "Luis Diaz": "Luis Díaz", "Dejan Kulusevski": "Kulusevski", "Enzo Fernandez": "Enzo Fernández"}

# 1. Small multiples: club vs synthetic twin, goal difference (5-match rolling, centred on own pre-period mean).
sc.style()
fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), dpi=200, sharey=True)
for ax, r in zip(axes.flat, res.itertuples()):
    c = curves[f"{r.player}|gd"]
    n, t0 = np.array(c["n"]), c["t0"]
    tr = np.array(c["treated_smooth"]) - np.mean(c["treated_smooth"][:t0])
    sy = np.array(c["synthetic_smooth"]) - np.mean(c["synthetic_smooth"][:t0])
    ax.axvspan(t0 + 0.5, n.max() + 0.5, color="#f3f3f3", zorder=0)
    ax.plot(n, sy, color=sc.NEUTRAL, linewidth=2, label="Synthetic twin")
    ax.plot(n, tr, color=sc.SERIES[0], linewidth=2, label="Actual club")
    ax.axhline(0, color=sc.GRID, linewidth=1)
    ax.set_title(f"{SHORT[r.player]} · {r.club}, {r.season[:2]}/{r.season[2:]}", fontsize=10.5, loc="left", pad=6)
    ax.text(0.02, 0.04, f"effect {r.gd_sc_effect:+.2f}/match · rank p = {r.gd_effect_rank_p:.2f}",
            transform=ax.transAxes, fontsize=8.5, color=sc.TEXT)
    ax.set_xlim(1, 38)
    ax.tick_params(labelsize=8.5)
    ax.grid(axis="x", visible=False)
axes[0, 0].legend(loc="upper left", fontsize=8.5)
for ax in axes[1]:
    ax.set_xlabel("League match of the season (shaded = after the signing)", fontsize=8.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Goal difference vs own\npre-signing average", fontsize=8.5)
fig.suptitle("Six January signings, each against a synthetic version of its club", x=0.01, ha="left",
             fontsize=14, fontweight="bold", color=sc.TEXT)
fig.text(0.01, 0.935, "Goal difference per match, 5-match rolling · synthetic twin = weighted mix of clubs that did not sign",
         fontsize=10, color=sc.TEXT_2)
sc.source(fig, "Source: football-data.co.uk · Premier League · signing dates from Wikipedia")
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
fig.savefig(OUT / "synthetic_control_grid.png", bbox_inches="tight", pad_inches=0.25)
plt.close(fig)
print("saved synthetic_control_grid.png")

# 2. Each signing's effect vs its placebo distribution (goal difference).
fig, ax = sc.new((9, 5))
rng = np.random.default_rng(0)
for y, r in enumerate(res.itertuples()):
    pl = np.array(list(map(float, r.gd_placebo_effects.split(";"))))
    ax.scatter(pl, y + rng.uniform(-0.15, 0.15, len(pl)), s=18, color=sc.NEUTRAL, zorder=2)
    ax.scatter([r.gd_sc_effect], [y], s=110, color=sc.SERIES[0], edgecolor="white", linewidth=2, zorder=4)
    ax.text(1.02, y, f"{r.gd_sc_effect:+.2f}  (rank p = {r.gd_effect_rank_p:.2f})", va="center", color=sc.TEXT, fontsize=10,
            transform=ax.get_yaxis_transform())
ax.axvline(0, color=sc.TEXT_2, linewidth=1)
ax.set_yticks(range(len(res)))
ax.set_yticklabels([f"{SHORT[p]} ({c})" for p, c in zip(res.player, res.club)])
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlabel("Goal difference per match after the signing, vs synthetic twin")
ax.set_title("Only one signing stands out from clubs that signed nobody", pad=24)
sc.subtitle(ax, "Blue = the club that signed the player · gray = the same test run on every other club")
sc.source(fig, "Source: football-data.co.uk · Premier League 2017-18, 2019-20, 2021-22, 2022-23")
sc.save(fig, OUT / "placebo_effects.png")
