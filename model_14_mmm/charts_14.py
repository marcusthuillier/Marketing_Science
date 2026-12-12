"""Article charts for model 14, from outputs/key_metrics.txt written by run_model_14.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

OUT = HERE / "outputs"
m = {}
for line in open(OUT / "key_metrics.txt"):
    if "=" in line:
        k, v = line.strip().split("=", 1)
        m[k] = v

# 1. Contribution to predicted goals, significant vs not.
drivers = [("form", "Form (adstock)"), ("opp_form", "Opponent form"), ("home_adv", "Home advantage"),
           ("rest", "Rest days"), ("travel", "Travel"), ("season_stage", "Season stage")]
vals = [(lab, float(m[f"{k}_pct_of_pred"]), float(m[f"{k}_ols_p"])) for k, lab in drivers]
fig, ax = sc.new((9, 5))
ys = list(range(len(vals)))[::-1]
for y, (lab, v, p) in zip(ys, vals):
    sig = p < 0.05
    col = (sc.SERIES[0] if v > 0 else sc.SERIES[1]) if sig else sc.NEUTRAL
    bars = ax.barh([y], [v], color=col, height=0.6)
    sc.round_bars(ax, bars, radius=0.06)
    ptxt = "p < 0.00001" if p < 1e-5 else f"p = {p:.2f}"
    tag = "" if sig else "  not significant"
    ax.text(max(v, 0) + 1.2, y, f"{v:+.1f}%  ({ptxt}){tag}", va="center", ha="left", color=sc.TEXT, fontsize=9.5)
ax.axvline(0, color=sc.TEXT_2, linewidth=1)
ax.set_yticks(ys)
ax.set_yticklabels([v[0] for v in vals])
ax.set_xlim(-35, 95)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Contribution to predicted goals per match (%)")
ax.set_title("Three drivers explain the goals. Rest and travel explain nothing.", pad=24)
sc.subtitle(ax, "Ridge MMM decomposition · gray = not significant (OLS, robust errors)")
sc.source(fig, "Source: football-data.co.uk · Premier League 2015-16 to 2022-23 · 3,040 matches · travel from stadium coordinates (Wikipedia)")
sc.save(fig, OUT / "contribution_bar_chart.png")

# 2. Rest saturation half-point vs cross-validated R2: flat = not identifiable.
grid = [tuple(map(float, x.split(":"))) for x in m["rest_alpha_grid_r2"].split(";")]
fig, ax = sc.new((8.5, 4.6))
xs, r2 = [g[0] for g in grid], [g[1] for g in grid]
ax.plot(xs, r2, color=sc.SERIES[0], marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
ax.set_ylim(0.0, 0.10)
ax.set_xticks(xs)
ax.set_xlabel("Rest-day saturation half-point tried (days of rest for half the max benefit)")
ax.set_ylabel("Cross-validated R²")
ax.text(xs[len(xs) // 2], max(r2) + 0.008, f"Every choice scores {min(r2):.5f} to {max(r2):.5f}",
        ha="center", color=sc.TEXT, fontsize=10.5)
ax.set_title("The data can't tell a 1-day curve from a 12-day curve", pad=24)
sc.subtitle(ax, "Model refit with each saturation half-point · 5-fold CV")
sc.source(fig, "Source: football-data.co.uk · Premier League 2015-16 to 2022-23 · 3,040 matches")
sc.save(fig, OUT / "rest_alpha_cv.png")
