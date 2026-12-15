"""Corrected career LTV:CAC distribution (audit 2026-12-13): true debuts 1990-2015, one row per player-season
(pitchers appear in both bWAR tables), wins priced at that season's free-agent rate (salary / WAR of players in
career year 7+ with a recorded salary)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import series_charts as sc

y = pd.read_csv(HERE / "outputs" / "mlb_yearly.csv")
allr = pd.concat([pd.read_csv(HERE / "outputs" / "_raw_bwar_bat_all.csv"), pd.read_csv(HERE / "outputs" / "_raw_bwar_pitch_all.csv")])
debut = allr.groupby("player_ID").year_ID.min()
ps = y.groupby(["player_ID", "season"]).agg(WAR=("WAR", "sum"), sal=("salary_filled", "first"), raw=("salary", "first")).reset_index()
ps["debut"] = ps.player_ID.map(debut); ps["cy"] = ps.season - ps.debut + 1
fa = ps[(ps.cy >= 7) & ps.raw.notna()]
rate = fa.groupby("season").apply(lambda d: d.sal.sum() / d.WAR.clip(lower=0).sum())
ps["val"] = ps.WAR * ps.season.map(rate)
vol = y.pivot_table(index="player_ID", columns="player_type", values="volume", aggfunc="sum").fillna(0)
c = ps[ps.debut.between(1990, 2015)].groupby("player_ID").agg(sal=("sal", "sum"), val=("val", "sum"))
c = c[(vol.reindex(c.index).get("batter", 0) >= 300) | (vol.reindex(c.index).get("pitcher", 0) >= 300)]
r = (c.val / c.sal).clip(-1, 8)
med = float((c.val / c.sal).median())
fig, ax = sc.new((9, 4.8))
bins = np.arange(-1, 8.25, 0.25)
n, edges, patches = ax.hist(r, bins=bins, color=sc.NEUTRAL, edgecolor="white", linewidth=1)
for pch, left in zip(patches, edges[:-1]):
    if left >= 1:
        pch.set_facecolor(sc.SERIES[0])
ax.axvline(1, color=sc.TEXT, linewidth=1)
ax.axvline(med, color=sc.SERIES[1], linewidth=2, linestyle=(0, (4, 3)))
ax.text(med + 0.08, n.max() * 0.92, f"median {med:.1f}x", color=sc.TEXT, fontsize=10)
ax.set_xlabel("Career value at free-agent prices / career salary (clipped at 8x)")
ax.set_ylabel("Players")
ax.grid(axis="x", visible=False)
ax.set_title(f"{(c.val / c.sal > 1).mean():.0%} of careers beat the free-agent price of a win", pad=24)
sc.subtitle(ax, f"{len(c):,} MLB players who debuted 1990-2015 · blue = produced more than they cost")
sc.source(fig, "Source: Baseball Reference WAR and salaries via pybaseball · free-agent $/WAR derived per season from players in year 7+")
sc.save(fig, HERE / "outputs" / "ltv_cac_distribution.png")
