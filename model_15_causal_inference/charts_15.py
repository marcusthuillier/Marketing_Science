"""Article charts for model 15, from outputs/manager_changes_results.csv."""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

OUT = HERE / "outputs"
r = pd.read_csv(OUT / "manager_changes_results.csv")
SHORT = {"Constantin Gâlcă": "Gâlcă", "Juan Merino Ruíz": "Merino", "Zinédine Zidane": "Zidane",
         "Eusebio Sacristán Mena": "Eusebio", "Salvador González Marco": "Voro", "Gary Neville": "Neville",
         "Enrique Setién Solar": "Setién"}
r["label"] = r["team"] + " · " + r["manager_after"].map(SHORT) + " (" + r["season"] + ")"
r["delta"] = r["naive_after_xgd"] - r["naive_before_xgd"]
r = r.sort_values("delta").reset_index(drop=True)

# 1. Naive before/after xGD per change.
fig, ax = sc.new((9.5, 5.2))
for y, row in r.iterrows():
    up = row.delta > 0
    col = sc.SERIES[0] if up else sc.SERIES[1]
    ax.plot([row.naive_before_xgd, row.naive_after_xgd], [y, y], color=col, linewidth=2, solid_capstyle="round", zorder=3)
    ax.scatter([row.naive_before_xgd], [y], s=60, color="white", edgecolor=sc.TEXT_2, linewidth=1.5, zorder=4)
    ax.scatter([row.naive_after_xgd], [y], s=75, color=col, edgecolor="white", linewidth=2, zorder=5)
    ax.text(1.02, y, f"{row.delta:+.2f}", va="center", color=sc.TEXT, fontsize=10, transform=ax.get_yaxis_transform())
ax.axvline(0, color=sc.TEXT_2, linewidth=1)
ax.set_yticks(range(len(r)))
ax.set_yticklabels(r["label"])
ax.grid(axis="y", visible=False)
ax.set_xlabel("Average xG difference per match · hollow = before the change, filled = after")
ax.set_title("The naive view: 3 of 7 new managers look like they helped", pad=24)
sc.subtitle(ax, "La Liga · blue = xGD went up after the change, orange = went down")
sc.source(fig, "Source: StatsBomb open data via statsbombpy · 2015/16 (full season) and 2019/20 (Barcelona)")
sc.save(fig, OUT / "naive_before_after.png")

# 2. CausalImpact effect with 90% interval per change.
fig, ax = sc.new((9.5, 5.2))
for y, row in r.iterrows():
    ax.plot([row.causal_ci_low_ucm, row.causal_ci_high_ucm], [y, y], color=sc.NEUTRAL, linewidth=2,
            solid_capstyle="round", zorder=3)
    ax.scatter([row.causal_estimate_ucm], [y], s=75, color=sc.SERIES[0], edgecolor="white", linewidth=2, zorder=4)
    ax.text(1.02, y, f"{row.causal_estimate_ucm:+.2f}", va="center", color=sc.TEXT, fontsize=10,
            transform=ax.get_yaxis_transform())
ax.axvline(0, color=sc.TEXT_2, linewidth=1)
ax.set_yticks(range(len(r)))
ax.set_yticklabels(r["label"])
ax.grid(axis="y", visible=False)
ax.set_xlabel("Estimated effect on xG difference per match, with 90% credible interval")
ax.set_title("Every causal interval crosses zero", pad=24)
sc.subtitle(ax, "CausalImpact (Bayesian structural time series) counterfactual vs actual · 0 of 7 significant")
sc.source(fig, "Source: StatsBomb open data via statsbombpy · match-level xGD, pre-period trained")
sc.save(fig, OUT / "causal_forest.png")
