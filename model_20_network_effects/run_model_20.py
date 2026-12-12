"""
Model 20 - Network effects: do the hubs of an NBA passing network make their teams better?
Data: stats.nba.com via nba_api (fetch_data.py), 2022-23 and 2023-24 regular seasons, players with >= 1,000 minutes.
Network: per team-season, a directed graph; nodes = players, edge weight = passes from A to B (player tracking).
Centrality: weighted PageRank, weighted betweenness (distance = 1/passes), share of the team's passes received.
Network effect: on-court minus off-court team offensive rating (and net rating), from TeamPlayerOnOffSummary.
Tests: (1) Spearman correlation of centrality with on/off; (2) OLS of on/off on PageRank controlling for the
player's own box production (points, assists per 36) and minutes, errors clustered by team; (3) stability:
year-to-year correlation of PageRank vs of on/off for players in both seasons (is the network effect a trait?).
"""
import glob
import os
import numpy as np
import pandas as pd
import networkx as nx
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
RAW = os.path.join(OUT, "_raw")
SEASONS = ["2022-23", "2023-24"]


def season_frame(s):
    ps = pd.read_csv(os.path.join(RAW, f"players_{s}.csv"))
    ps = ps[ps.MIN >= 1000][["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GP", "MIN", "PTS", "AST", "USG_PCT"]
                            if "USG_PCT" in ps.columns else ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GP", "MIN", "PTS", "AST"]]
    passes = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RAW, f"pass_{s}_*.csv"))], ignore_index=True)
    passes = passes[passes.PASS_TYPE == "made"]
    rows = []
    for team_id, grp in ps.groupby("TEAM_ID"):
        ids = set(grp.PLAYER_ID)
        e = passes[(passes.TEAM_ID == team_id) & passes.PLAYER_ID.isin(ids) & passes.PASS_TEAMMATE_PLAYER_ID.isin(ids)]
        G = nx.DiGraph()
        G.add_nodes_from(ids)
        for r in e.itertuples():
            G.add_edge(r.PLAYER_ID, r.PASS_TEAMMATE_PLAYER_ID, weight=r.PASS, dist=1.0 / max(r.PASS, 1))
        if G.number_of_edges() == 0:
            continue
        pr = nx.pagerank(G, weight="weight")
        btw = nx.betweenness_centrality(G, weight="dist", normalized=True)
        recv = e.groupby("PASS_TEAMMATE_PLAYER_ID").PASS.sum()
        made = e.groupby("PLAYER_ID").PASS.sum()
        tot = e.PASS.sum()
        n = len(ids)
        for pid in ids:
            rows.append({"season": s, "team_id": team_id, "player_id": pid, "pagerank": pr.get(pid, 0),
                         "pagerank_rel": pr.get(pid, 0) * n,          # 1.0 = an average teammate's share
                         "betweenness": btw.get(pid, 0), "recv_share": recv.get(pid, 0) / tot,
                         "made_share": made.get(pid, 0) / tot, "team_size": n})
    net = pd.DataFrame(rows)
    oo = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RAW, f"onoff_{s}_*.csv"))], ignore_index=True)
    oo = oo[oo.COURT_STATUS.isin(["On", "Off"])]
    piv = oo.pivot_table(index=["TEAM_ID", "VS_PLAYER_ID"], columns="COURT_STATUS",
                         values=["OFF_RATING", "DEF_RATING", "NET_RATING", "MIN"]).reset_index()
    piv.columns = ["team_id", "player_id"] + [f"{a}_{b}".lower() for a, b in piv.columns[2:]]
    piv["onoff_off"] = piv.off_rating_on - piv.off_rating_off
    piv["onoff_net"] = piv.net_rating_on - piv.net_rating_off
    d = net.merge(piv, on=["team_id", "player_id"], how="inner").merge(
        ps.rename(columns={"PLAYER_ID": "player_id", "TEAM_ID": "team_id"}), on=["player_id", "team_id"])
    d["pts36"] = d.PTS / d.MIN * 36
    d["ast36"] = d.AST / d.MIN * 36
    d["min_share"] = d.MIN / (d.groupby("team_id").MIN.transform("sum"))
    return d


def main():
    d = pd.concat([season_frame(s) for s in SEASONS], ignore_index=True)
    d.to_csv(os.path.join(OUT, "player_network.csv"), index=False)
    lines = [f"n_player_seasons={len(d)}", f"n_team_seasons={d.groupby(['season','team_id']).ngroups}"]
    for s in SEASONS + ["pooled"]:
        x = d if s == "pooled" else d[d.season == s]
        for c in ["pagerank_rel", "betweenness", "recv_share"]:
            for y in ["onoff_off", "onoff_net"]:
                rho, p = spearmanr(x[c], x[y])
                lines.append(f"{s}_spearman_{c}_{y}={rho:.3f}|p={p:.4f}")
        for y in ["onoff_off", "onoff_net"]:
            m = smf.ols(f"{y} ~ pagerank_rel + pts36 + ast36 + min_share", x).fit(cov_type="cluster", cov_kwds={"groups": x.team_id})
            m0 = smf.ols(f"{y} ~ pts36 + ast36 + min_share", x).fit()
            lines.append(f"{s}_ols_{y}_pagerank_coef={m.params['pagerank_rel']:.3f}|p={m.pvalues['pagerank_rel']:.4f}|"
                         f"r2_with={m.rsquared:.3f}|r2_without={m0.rsquared:.3f}")
            lines.append(f"{s}_ols_{y}_ast36_coef={m.params['ast36']:.3f}|p={m.pvalues['ast36']:.4f}")
    # stability: same player, consecutive seasons
    w = d.pivot_table(index="player_id", columns="season", values=["pagerank_rel", "onoff_off", "onoff_net"])
    w = w.dropna()
    for c in ["pagerank_rel", "onoff_off", "onoff_net"]:
        r = np.corrcoef(w[(c, SEASONS[0])], w[(c, SEASONS[1])])[0, 1]
        lines.append(f"stability_{c}_r={r:.3f}|n={len(w)}")
    # the biggest hubs
    hubs = d.sort_values("pagerank_rel", ascending=False).head(15)[["season", "PLAYER_NAME", "TEAM_ABBREVIATION",
                                                                     "pagerank_rel", "onoff_off", "onoff_net", "ast36"]]
    hubs.to_csv(os.path.join(OUT, "top_hubs.csv"), index=False)
    open(os.path.join(OUT, "key_metrics.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(hubs.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
