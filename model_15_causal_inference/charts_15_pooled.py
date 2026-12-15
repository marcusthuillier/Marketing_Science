"""Chart for the pooled manager-change follow-up (run_model_15_pooled.py outputs)."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

m = {}
for line in open(HERE / "outputs" / "pooled_key_metrics.txt", encoding="utf8"):
    k, v = line.strip().split("=", 1)
    m[k] = v


def val(k):
    v = m[k]
    mm = re.match(r"([-\d.]+) ci=\[([-\d.]+),([-\d.]+)\]", v)
    return (float(mm.group(1)), float(mm.group(2)), float(mm.group(3))) if mm else (float(v), None, None)


rows = [("Clubs that changed manager", val("pts_naive"), sc.NEUTRAL),
        ("Clubs in the same slump that kept theirs", val("pts_ctrl_change"), sc.NEUTRAL),
        ("Difference: the manager effect", val("pts_effect"), sc.SERIES[0])]
fig, ax = sc.new((9, 4.2))
for y, (lab, (v, lo, hi), col) in enumerate(reversed(rows)):
    b = ax.barh([y], [v], color=col, height=0.55)
    sc.round_bars(ax, b, radius=0.02)
    ax.plot([lo, hi], [y, y], color=sc.TEXT, linewidth=1.5)
    ax.text(hi + 0.012, y, f"+{v:.2f}", va="center", color=sc.TEXT, fontsize=11, fontweight="bold")
ax.set_yticks(range(3))
ax.set_yticklabels([r[0] for r in reversed(rows)])
ax.set_xlim(0, 0.5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Change in points per match, 10 matches after vs 10 before (black line = 95% CI)")
ax.set_title("Most of the new-manager bounce happens anyway", pad=24)
sc.subtitle(ax, f"{m['n_events']} mid-season changes · big five leagues · 2012-13 to 2023-24 · controls matched on pre-change form")
sc.source(fig, "Sources: open Transfermarkt dataset (managers, results) · football-data.co.uk (shots) · bootstrap over changes")
sc.save(fig, HERE / "outputs" / "pooled_bounce.png")
