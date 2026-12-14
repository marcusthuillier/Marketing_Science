"""Article charts for model 11, rendered from the model's own outputs (no re-fit)."""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

OUT = HERE / "outputs"
LABELS = {"AGE": "Age", "PTS_PG": "Points per game", "STL_PG": "Steals per game", "TS_PCT": "True shooting %",
          "AST_PG": "Assists per game", "REB_PG": "Rebounds per game", "BLK_PG": "Blocks per game",
          "TOV_PG": "Turnovers per game", "MIN_PG": "Minutes per game"}

# 1. SHAP importance: one series, sorted, the top feature highlighted.
shap = pd.read_csv(OUT / "shap_importance.csv").sort_values("shap_importance")
fig, ax = sc.new((9, 5.4))
colors = [sc.SERIES[0] if f == "AGE" else sc.NEUTRAL for f in shap["feature"]]
bars = ax.barh([LABELS[f] for f in shap["feature"]], shap["shap_importance"], color=colors, height=0.62)
sc.round_bars(ax, bars, radius=0.06)
for y, v in enumerate(shap["shap_importance"]):
    ax.text(v + 0.012, y, f"{v:.2f}", va="center", color=sc.TEXT, fontsize=10)
ax.set_xlim(0, shap["shap_importance"].max() * 1.15)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Mean |SHAP value| (XGBoost)")
ax.set_title("Age at debut beats every rookie stat", pad=24)
sc.subtitle(ax, "What predicts a long NBA career · 1,599 rookies, first seasons 1996-97 to 2015-16")
sc.source(fig, "Source: NBA stats API via nba_api · success = 5+ seasons with 1,000+ minutes")
sc.save(fig, OUT / "shap_importance.png")

# 2. The threshold: success rate under 23 vs 23+, with the overall base rate.
m = dict(l.strip().split("=") for l in open(OUT / "key_metrics.txt") if "=" in l)
under, over = float(m["aha_below_rate"]), float(m["aha_above_rate"])
n_under, n_over, base = int(m["aha_n_below"]), int(m["aha_n_above"]), float(m["success_rate"])
T = int(float(m["aha_threshold"]))
fig, ax = sc.new((8, 5.2))
bars = ax.bar([f"Debut before {T}", f"Debut at {T} or older"], [under * 100, over * 100],
              color=[sc.SERIES[0], sc.NEUTRAL], width=0.5)
sc.round_bars(ax, bars, radius=0.04)
for x, (v, n) in enumerate([(under, n_under), (over, n_over)]):
    ax.text(x, v * 100 + 1.5, f"{v*100:.1f}%", ha="center", color=sc.TEXT, fontsize=13, fontweight="bold")
    ax.text(x, -6.5, f"{n:,} rookies", ha="center", color=sc.TEXT_2, fontsize=9.5)
ax.axhline(base * 100, color=sc.TEXT_2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
ax.text(0.5, base * 100 + 1.2, f"All rookies: {base*100:.1f}%", ha="center", color=sc.TEXT_2, fontsize=9.5)
ax.set_ylim(0, 70)
ax.set_ylabel("Share with a long career (%)")
ax.grid(axis="x", visible=False)
ax.set_title(f"Debuting before {T} = {float(m['aha_lift']):.2f}x the success rate", pad=24)
sc.subtitle(ax, "Best age split found by scanning the 20th-80th percentile of rookie age")
sc.source(fig, "Source: NBA stats API via nba_api · true rookies 1996-97 to 2015-16 with 5+ minutes per game")
sc.save(fig, OUT / "aha_threshold_analysis.png")
