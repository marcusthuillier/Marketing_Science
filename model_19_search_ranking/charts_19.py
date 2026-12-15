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
                        ("club_only_ndcg10", "Model, club football only", sc.NEUTRAL, "o"),
                        ("model_ndcg10", "Model + tournaments", sc.SERIES[0], "o")]:
    ax.plot(x, r[col], color=c, linewidth=2, marker=mk, markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=lab,
            linestyle=(0, (4, 3)) if col == "club_only_ndcg10" else "-")
ax.set_xticks(x)
ax.set_xticklabels(r.year.astype(str))
ax.set_ylim(0.45, 1.0)
ax.set_ylabel("NDCG@10 (1.0 = the voters' top 10, in order)")
ax.grid(axis="x", visible=False)
ax.legend(loc="lower left", ncol=2, fontsize=9)
for i, lab in [(2, "World Cup"), (4, "Euro 2020"), (6, "World Cup")]:
    ax.annotate(lab, xy=(i, r.model_ndcg10[i]), xytext=(i, r.model_ndcg10[i] + 0.045), ha="center", fontsize=9,
                color=sc.TEXT_2, arrowprops=dict(arrowstyle="-", color=sc.TEXT_2, lw=0.8))
ax.set_title("Adding the tournaments helps most in tournament years", pad=24)
sc.subtitle(ax, "Each year predicted by a model trained only on the other six · no gap for 2020 (award cancelled)")
sc.source(fig, "Sources: Ballon d'Or rankings and tournament squads (Wikipedia) · open Transfermarkt dataset · StatsBomb open data")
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
sc.subtitle(ax, "Orange = voters rated far higher · blue = the model rated higher · model includes tournaments")
sc.source(fig, "Sources: Ballon d'Or rankings (Wikipedia) · open Transfermarkt dataset · tournaments from Wikipedia and StatsBomb")
sc.save(fig, OUT / "disagreements.png")

# 3. The tournament misses, before and after adding tournaments.
t = pd.read_csv(OUT / "tournament_misses_check.csv")
pick = [("Luka Modrić", 2018), ("Lionel Messi", 2023), ("Emiliano Martínez", 2023), ("Rui Patrício", 2016),
        ("Leonardo Bonucci", 2021), ("Giorgio Chiellini", 2021)]
t = pd.concat([t[(t.full_name == n) & (t.year == y)] for n, y in pick]).iloc[::-1]
fig, ax = sc.new((9.5, 4.8))
for y, row in enumerate(t.itertuples()):
    ax.plot([row.model_rank, row.club_only_rank], [y, y], color=sc.NEUTRAL, linewidth=2.5, solid_capstyle="round", zorder=2)
    ax.scatter([row.club_only_rank], [y], s=80, color=sc.NEUTRAL, zorder=3)
    ax.scatter([row.model_rank], [y], s=90, color=sc.SERIES[0], edgecolor="white", linewidth=1.5, zorder=4)
    ax.scatter([row.bd_rank], [y], s=70, marker="|", color=sc.TEXT, linewidth=2, zorder=5)
    ax.text(1.02, y, f"voters {int(row.bd_rank)} · {int(row.club_only_rank)} -> {int(row.model_rank)}", va="center",
            fontsize=9.5, color=sc.TEXT, transform=ax.get_yaxis_transform())
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 300, 1000])
ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "1,000"])
ax.set_yticks(range(len(t)))
ax.set_yticklabels([f"{n} ({y})" for n, y in zip(t.full_name, t.year)])
ax.grid(axis="y", visible=False)
ax.set_xlabel("Model rank (log scale) · gray = club football only, blue = with tournaments, black tick = voters")
ax.set_title("The tournament heroes come back. The defenders do not.", pad=24)
sc.subtitle(ax, "Player tournament stats exist for WC 2018, Euro 2020 and WC 2022 (StatsBomb); squads and results for all")
sc.source(fig, "Sources: Ballon d'Or rankings and tournament squads (Wikipedia) · StatsBomb open data · open Transfermarkt dataset")
sc.save(fig, OUT / "tournament_fix.png")
