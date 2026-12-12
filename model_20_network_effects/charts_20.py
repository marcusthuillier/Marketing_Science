"""Article charts for model 20, from outputs/ (run_model_20.py) and the cached pass data."""
import glob
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc
import matplotlib.pyplot as plt

OUT = HERE / "outputs"
RAW = OUT / "_raw"
d = pd.read_csv(OUT / "player_network.csv")

# 1. Denver 2022-23 passing network.
s, team = "2022-23", "DEN"
sub = d[(d.season == s) & (d.TEAM_ABBREVIATION == team)]
ids = set(sub.player_id)
team_id = sub.team_id.iloc[0]
passes = pd.concat([pd.read_csv(f) for f in glob.glob(str(RAW / f"pass_{s}_*_{team_id}.csv"))])
passes = passes[(passes.PASS_TYPE == "made") & passes.PASS_TEAMMATE_PLAYER_ID.isin(ids)]
G = nx.Graph()
for r in passes.itertuples():
    a, b = r.PLAYER_ID, r.PASS_TEAMMATE_PLAYER_ID
    G.add_edge(a, b, weight=G[a][b]["weight"] + r.PASS if G.has_edge(a, b) else r.PASS)
names = {p: (" ".join(n.split(" ")[-2:]) if n.split(" ")[-1] in ("Jr.", "Sr.", "II", "III") else n.split(" ")[-1])
         for p, n in zip(sub.player_id, sub.PLAYER_NAME)}
pr = dict(zip(sub.player_id, sub.pagerank_rel))
pos = nx.spring_layout(G, weight="weight", seed=7, k=1.2)
sc.style()
fig, ax = plt.subplots(figsize=(8.5, 6.4), dpi=200)
wmax = max(w for _, _, w in G.edges(data="weight"))
for a, b, w in G.edges(data="weight"):
    ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=sc.SERIES[0], alpha=0.15 + 0.6 * w / wmax,
            linewidth=0.5 + 6 * w / wmax, zorder=1, solid_capstyle="round")
for n in G.nodes:
    size = 120 + 650 * pr.get(n, 1)
    ax.scatter(*pos[n], s=size, color=sc.SERIES[1] if pr.get(n, 0) == max(pr.values()) else "white",
               edgecolor=sc.TEXT, linewidth=1.4, zorder=3)
    ax.text(pos[n][0], pos[n][1] - 0.13, names.get(n, ""), ha="center", va="top", fontsize=10, color=sc.TEXT, zorder=4)
ax.axis("off")
ax.set_title("Denver's 2022-23 offense ran through one node", loc="left", fontsize=14, fontweight="bold", pad=24)
ax.text(0, 1.02, "Passing network · line width = passes between two players · circle size = PageRank",
        transform=ax.transAxes, color=sc.TEXT_2, fontsize=10)
sc.source(fig, "Source: stats.nba.com player tracking via nba_api · players with 1,000+ minutes")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "passing_network_den.png", bbox_inches="tight", pad_inches=0.25)
plt.close(fig)

# 2. Centrality vs on/off offensive rating, both seasons.
fig, ax = sc.new((9, 5.4))
ax.scatter(d.pagerank_rel, d.onoff_off, s=16, color=sc.NEUTRAL, alpha=0.8, zorder=2)
b1, b0 = np.polyfit(d.pagerank_rel, d.onoff_off, 1)
xs = np.linspace(d.pagerank_rel.min(), d.pagerank_rel.max(), 50)
ax.plot(xs, b0 + b1 * xs, color=sc.SERIES[0], linewidth=2, zorder=3)
for name in ["Nikola Jokić", "Jalen Brunson", "Trae Young", "Chris Paul"]:
    for r in d[d.PLAYER_NAME == name].itertuples():
        ax.scatter([r.pagerank_rel], [r.onoff_off], s=40, color=sc.SERIES[0], zorder=4)
        ax.annotate(f"{name.split(' ')[-1]} {r.season[2:4]}-{r.season[5:]}", (r.pagerank_rel, r.onoff_off),
                    xytext=(5, 4), textcoords="offset points", fontsize=8.5, color=sc.TEXT)
ax.axhline(0, color=sc.TEXT_2, linewidth=1)
ax.axvline(1, color=sc.GRID, linewidth=1)
ax.set_xlabel("Passing-network centrality (PageRank, 1.0 = average teammate)")
ax.set_ylabel("Team offensive rating: on court minus off")
m = dict(l.strip().split("=", 1) for l in open(OUT / "key_metrics.txt") if "=" in l)
rho = m["pooled_spearman_pagerank_rel_onoff_off"].split("|")[0]
ax.set_title("Hubs come with better offense, mostly because they score", pad=24)
sc.subtitle(ax, f"{len(d)} player-seasons, 2022-23 and 2023-24 · Spearman ρ = {float(rho):.2f}")
sc.source(fig, "Source: stats.nba.com via nba_api (player tracking passes, team on/off ratings)")
sc.save(fig, OUT / "centrality_vs_onoff.png")
print("saved")
