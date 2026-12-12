"""Article chart for model 12: both price-elasticity specifications with 95% CIs (HC3, as in run_model_12.py)."""
import sys
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

OUT = HERE / "outputs"
d = pd.read_csv(OUT / "raw_panel_data.csv")
specs = [
    ("Across teams\n(year effects)", "log_attendance ~ log_price + log_win_pct + playoff + new_stadium + C(year)"),
    ("Within teams\n(team + year effects)", "log_attendance ~ log_price + log_win_pct + playoff + new_stadium + C(year) + C(team)"),
]
rows = []
for label, f in specs:
    m = smf.ols(f, d).fit(cov_type="HC3")
    lo, hi = m.conf_int().loc["log_price"]
    rows.append((label, m.params["log_price"], lo, hi, m.pvalues["log_price"]))

fig, ax = sc.new((9, 4.6))
for i, (label, b, lo, hi, p) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([lo, hi], [y, y], color=sc.SERIES[0], linewidth=2, solid_capstyle="round", zorder=3)
    ax.scatter([b], [y], s=90, color=sc.SERIES[0], edgecolor="white", linewidth=2, zorder=4)
    ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.2f}"
    ax.text(hi + 0.03, y, f"{b:+.2f}  ({ptxt})", va="center", color=sc.TEXT, fontsize=10.5)
ax.axvline(0, color=sc.TEXT_2, linewidth=1)
ax.axvspan(-1.0, 0, color="#f3f3f3", zorder=0)
ax.text(-0.5, 1.45, "Where a real demand curve\nshould land (negative)", ha="center", va="top", color=sc.TEXT_2, fontsize=9.5)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in reversed(rows)])
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(-1.0, 1.0)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Price elasticity of attendance (95% CI)")
ax.set_title("Neither estimate finds a downward-sloping demand curve", pad=24)
sc.subtitle(ax, "Log-log OLS · 30 MLB teams · 2011, 2013, 2015 · 90 team-seasons")
sc.source(fig, "Sources: Team Marketing Report Fan Cost Index (prices), Baseball Reference (attendance, records) · robust (HC3) errors")
sc.save(fig, OUT / "elasticity_two_specs.png")
