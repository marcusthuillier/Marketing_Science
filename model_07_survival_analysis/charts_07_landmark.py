"""Corrected survival curves, position test and hazard-ratio chart for model 7 (true debuts, landmark Cox)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import series_charts as sc
import run_model_07_landmark as L

car, _ = L.build()
kmf = KaplanMeierFitter().fit(car.n, car.event)
s = kmf.survival_function_.iloc[:, 0]
print("median seasons:", kmf.median_survival_time_)
for t in [3, 10, 15]:
    print(f"survival past {t} seasons: {float(s[s.index <= t].iloc[-1]):.3f}")
car["pos_group"] = car.pos.map({"PG": "Guard", "SG": "Guard", "SF": "Forward", "PF": "Forward", "C": "Center"})
lr = multivariate_logrank_test(car.n, car.pos, car.event)
print(f"log-rank across positions p = {lr.p_value:.3f}")
for p, g in car.groupby("pos"):
    print(p, "median", KaplanMeierFitter().fit(g.n, g.event).median_survival_time_, "n", len(g))
# KM curves by position
fig, ax = sc.new((9, 5))
for i, (p, g) in enumerate(car.groupby("pos")):
    k = KaplanMeierFitter().fit(g.n, g.event)
    sf = k.survival_function_.iloc[:, 0]
    ax.step(sf.index, sf.values * 100, where="post", color=sc.SERIES[i], linewidth=2, label=p)
ax.set_xlabel("Seasons with 20+ games")
ax.set_ylabel("Still in the league (%)")
ax.set_xlim(0, 22); ax.set_ylim(0, 102)
ax.legend(ncol=5, fontsize=9, loc="upper right")
ax.set_title(f"Half of all careers are over within {int(kmf.median_survival_time_)} seasons", pad=24)
sc.subtitle(ax, f"Kaplan-Meier by position · {len(car):,} players who debuted 1996-97 or later · log-rank p = {lr.p_value:.2f}")
sc.source(fig, "Source: NBA stats API via nba_api · NBA player index (debut year) · careers still running are censored")
sc.save(fig, HERE / "outputs" / "survival_curves.png")
# hazard ratios, landmark model
c, ph = L.cox(car, "early_perf", "duration_after_2")
hr = c.hazard_ratios_; ci = np.exp(c.confidence_intervals_)
lab = {"early_perf": "Performance, first 2 seasons (per SD)", "log_pick": "Later draft pick (per SD of log pick)",
       "undrafted": "Undrafted", "height": "Height (per SD)"}
rows = [k for k in lab if k in hr.index]
fig, ax = sc.new((9, 4.2))
for y, k in enumerate(reversed(rows)):
    col = sc.SERIES[0] if hr[k] < 1 else sc.SERIES[1]
    sig = c.summary.loc[k, "p"] < 0.05
    ax.plot([ci.loc[k].iloc[0], ci.loc[k].iloc[1]], [y, y], color=col if sig else sc.NEUTRAL, linewidth=2)
    ax.scatter([hr[k]], [y], s=80, color=col if sig else sc.NEUTRAL, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(ci.loc[k].iloc[1] + 0.03, y, f"{hr[k]:.2f}", va="center", fontsize=10, color=sc.TEXT)
ax.axvline(1, color=sc.TEXT_2, linewidth=1)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab[k] for k in reversed(rows)])
ax.grid(axis="y", visible=False)
ax.set_xlabel("Hazard ratio for a career ending (below 1 = protects) · 95% CI")
ax.set_title("Early performance protects. So does being drafted early.", pad=24)
sc.subtitle(ax, "Cox model from the end of season 2 · position dummies included · gray = not significant")
sc.source(fig, "Source: NBA stats API via nba_api · NBA draft history · players debuting 1996-97 to 2023-24")
sc.save(fig, HERE / "outputs" / "cox_hazard_ratios.png")
print("height p", round(c.summary.loc['height', 'p'], 3), "hr", round(hr['height'], 3))
