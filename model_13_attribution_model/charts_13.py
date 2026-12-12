"""Article charts for model 13, from the model's own outputs."""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

OUT = HERE / "outputs"
ms = pd.read_csv(OUT / "method_stats.csv")

# 1. Scorer's average share of credit per goal, by method.
fig, ax = sc.new((8.5, 4.6))
order = ["Last-touch", "Linear", "Shapley"]
ms = ms.set_index("method").loc[order]
names = ["Last-touch", "Linear\n(by touch count)", "Shapley-style\n(role-weighted)"]
bars = ax.barh(names[::-1], ms["scorer_avg_pct"][::-1], color=[sc.SERIES[0], sc.NEUTRAL, sc.NEUTRAL][::-1], height=0.55)
sc.round_bars(ax, bars, radius=0.05)
for y, v in enumerate(ms["scorer_avg_pct"][::-1]):
    ax.text(v + 1.5, y, f"{v:.1f}%", va="center", color=sc.TEXT, fontsize=11, fontweight="bold")
ax.set_xlim(0, 115)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Scorer's share of the credit for their own goal (average)")
ax.set_title("The scorer's share depends entirely on the model", pad=24)
sc.subtitle(ax, "304 La Liga goals, 2015/16 · possession chains rebuilt from event data")
sc.source(fig, "Source: StatsBomb open data · 100 matches · last 10 events before each goal")
sc.save(fig, OUT / "attribution_comparison.png")

# 2. Rank movers: last-touch rank vs Shapley-style rank.
ac = pd.read_csv(OUT / "attribution_comparison.csv")
pick = {"Jordi Alba Ramos": "Jordi Alba", "Jorge Resurrección Merodio": "Koke",
        "Jonathan Viera Ramos": "Jonathan Viera", "John Guidetti": "John Guidetti",
        "Luis Alberto Suárez Díaz": "Luis Suárez"}
d = ac[ac["player"].isin(pick)].copy()
d["label"] = d["player"].map(pick)
d = d.sort_values("rank_change")
fig, ax = sc.new((9.5, 4.8))
for y, r in enumerate(d.itertuples()):
    up = r.shapley_rank < r.last_touch_rank
    col = sc.SERIES[0] if up else (sc.TEXT_2 if r.shapley_rank == r.last_touch_rank else sc.SERIES[1])
    ax.plot([r.last_touch_rank, r.shapley_rank], [y, y], color=col, linewidth=2, solid_capstyle="round", zorder=3)
    ax.scatter([r.last_touch_rank], [y], s=70, color="white", edgecolor=sc.TEXT_2, linewidth=1.5, zorder=4)
    ax.scatter([r.shapley_rank], [y], s=80, color=col, edgecolor="white", linewidth=2, zorder=5)
    move = r.last_touch_rank - r.shapley_rank
    txt = "no change" if move == 0 else (f"up {move}" if move > 0 else f"down {-move}")
    g = f"{r.goals_scored} goal" + ("" if r.goals_scored == 1 else "s")
    ax.text(1.02, y, f"{txt}\n{g}, {r.goals_assisted} assists", va="center", color=sc.TEXT, fontsize=9.5,
            transform=ax.get_yaxis_transform())
ax.set_yticks(range(len(d)))
ax.set_yticklabels(d["label"])
ax.set_xlim(160, -5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Credit rank among 342 players (1 = most credit) · hollow = last-touch, filled = Shapley-style")
ax.set_title("Who last-touch attribution hides, and who it flatters", pad=24)
sc.subtitle(ax, "Blue = moves up under Shapley-style credit · orange = moves down")
sc.source(fig, "Source: StatsBomb open data · La Liga 2015/16 · 304 goals")
sc.save(fig, OUT / "rank_movers.png")
