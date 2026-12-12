"""Article charts for model 19, from outputs/ranking_eval.csv and outputs/disagreements.csv."""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

OUT = HERE / "outputs"
r = pd.read_csv(OUT / "ranking_eval.csv")

# 1. NDCG@10 per award year: model vs two baselines.
fig, ax = sc.new((9, 4.8))
x = list(range(len(r)))
for col, lab, c, mk in [("goals_assists_ndcg10", "Rank by goals + assists", sc.SERIES[1], "s"),
                        ("value_ndcg10", "Rank by market value", sc.SERIES[2], "D"),
                        ("model_ndcg10", "Learning-to-rank model", sc.SERIES[0], "o")]:
    ax.plot(x, r[col], color=c, linewidth=2, marker=mk, markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=lab)
ax.set_xticks(x)
ax.set_xticklabels(r.year.astype(str))
ax.set_ylim(0.45, 1.0)
ax.set_ylabel("NDCG@10 (1.0 = the voters' top 10, in order)")
ax.grid(axis="x", visible=False)
ax.legend(loc="lower left", ncol=3, fontsize=9)
ax.annotate("World Cup year:\nModrić wins", xy=(2, r.model_ndcg10[2]), xytext=(2.45, 0.93), fontsize=9, color=sc.TEXT_2,
            arrowprops=dict(arrowstyle="-", color=sc.TEXT_2, lw=0.8))
ax.set_title("The model beats both shortcuts in 6 of 7 years", pad=24)
sc.subtitle(ax, "Each year predicted by a model trained only on the other six · no gap for 2020 (award cancelled)")
sc.source(fig, "Sources: Ballon d'Or rankings (Wikipedia) · open Transfermarkt dataset (club appearances, valuations, results)")
sc.save(fig, OUT / "ndcg_by_year.png")

# 2. Biggest disagreements with the voters.
d = pd.read_csv(OUT / "disagreements.csv")
voters = d.head(6).copy()
model = d.tail(5).iloc[::-1].copy()
rows = pd.concat([voters, model])
fig, ax = sc.new((9.5, 5.6))
for y, row in enumerate(rows.itertuples()):
    voter_fav = row.model_rank > row.bd_rank
    col = sc.SERIES[1] if voter_fav else sc.SERIES[0]
    ax.plot([row.bd_rank, row.model_rank], [y, y], color=col, linewidth=2, solid_capstyle="round", zorder=3)
    ax.scatter([row.bd_rank], [y], s=70, color="white", edgecolor=sc.TEXT, linewidth=1.5, zorder=4)
    ax.scatter([row.model_rank], [y], s=80, color=col, edgecolor="white", linewidth=1.5, zorder=5)
    ax.text(1.02, y, f"voters {int(row.bd_rank)} · model {int(row.model_rank)}", va="center", fontsize=9.5, color=sc.TEXT,
            transform=ax.get_yaxis_transform())
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 300, 1000])
ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "1,000"])
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{n} ({y})" for n, y in zip(rows.full_name, rows.year)])
ax.invert_yaxis()
ax.axhline(len(voters) - 0.5, color=sc.GRID, linewidth=1)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Rank (log scale) · hollow = Ballon d'Or vote, filled = model")
ax.set_title("Where the voters and the model disagree most", pad=24)
sc.subtitle(ax, "Orange = voters rated far higher (mostly tournament heroes) · blue = the model rated higher")
sc.source(fig, "Sources: Ballon d'Or rankings (Wikipedia) · open Transfermarkt dataset · club competitions only")
sc.save(fig, OUT / "disagreements.png")
