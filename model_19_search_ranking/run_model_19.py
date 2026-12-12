"""
Model 19 - Learning to rank the Ballon d'Or.
Question: can a learning-to-rank model trained on club stats reproduce the Ballon d'Or vote, and where does
it disagree with the voters?

Labels: Ballon d'Or final rankings 2016-2019 and 2021-2023 (Wikipedia; 2020 cancelled; 2015 dropped as the
joint FIFA award with a different electorate). Relevance: winner 5, 2nd-3rd 4, 4th-10th 3, 11th-30th 2, else 0.
Candidates & features: open Transfermarkt dataset. Window = Jan 1 to Oct 31 of the award year for 2016-2021
(calendar-year award), Aug 1 to Jul 31 of the preceding season for 2022-2023 (season-based award).
Candidate pool: players with >= 1,000 minutes in the window. Club competitions only: no World Cup or Euros.
Features: minutes, goals, assists, G+A per 90, Champions League goals/assists/minutes and the club's
furthest CL round, club league points per game, peak market value in the window, age, position.
Model: LightGBM LambdaRank, query = award year, leave-one-year-out evaluation.
Metrics: NDCG@10 and NDCG@30; Kendall's tau between predicted and actual rank for the real top 30.
Baselines: rank by peak market value; rank by goals + assists.
"""
import os
import re
import unicodedata
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import kendalltau
from sklearn.metrics import ndcg_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
RAW = os.path.join(OUT, "_raw")
YEARS = [2016, 2017, 2018, 2019, 2021, 2022, 2023]
MIN_MINUTES = 1000   # the dataset under-records some 2020-21 appearances (e.g. Benzema 2021)
CL_ROUND = [("semi", 5), ("quarter", 4), ("last 16", 3), ("group", 2), ("final", 6)]  # semi/quarter first: "quarter-finals" contains "final"
FEATURES = ["minutes", "goals", "assists", "ga90", "cl_goals", "cl_assists", "cl_minutes", "cl_round",
            "club_ppg", "peak_value_m", "age", "pos_att", "pos_mid", "pos_def", "pos_gk"]


def norm(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))
    return re.sub(r"[^a-z ]", "", s.lower()).strip()


def window(y):
    return (pd.Timestamp(f"{y-1}-08-01"), pd.Timestamp(f"{y}-07-31")) if y >= 2022 else \
           (pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-10-31"))


def relevance(rank):
    if pd.isna(rank):
        return 0
    return 5 if rank == 1 else 4 if rank <= 3 else 3 if rank <= 10 else 2 if rank <= 30 else 0


def build():
    app = pd.read_csv(os.path.join(RAW, "appearances.csv.gz"), parse_dates=["date"])
    games = pd.read_csv(os.path.join(RAW, "games.csv.gz"), parse_dates=["date"])
    players = pd.read_csv(os.path.join(RAW, "players.csv.gz"), parse_dates=["date_of_birth"])
    pv = pd.read_csv(os.path.join(RAW, "player_valuations.csv.gz"), parse_dates=["date"])
    bd = pd.read_csv(os.path.join(OUT, "ballon_dor_rankings.csv"))
    bd = bd[bd.year.isin(YEARS)]

    cl = games[games.competition_id == "CL"].copy()
    cl["rnd"] = cl["round"].str.lower().map(lambda r: next((v for k, v in CL_ROUND if k in str(r)), 1))
    league = games[games.competition_type == "domestic_league"].copy()

    rows = []
    for y in YEARS:
        lo, hi = window(y)
        a = app[(app.date >= lo) & (app.date <= hi)]
        agg = a.groupby("player_id").agg(minutes=("minutes_played", "sum"), goals=("goals", "sum"), assists=("assists", "sum"),
                                         club_id=("player_club_id", lambda s: s.mode().iloc[0]), name=("player_name", "first"))
        acl = a[a.competition_id == "CL"].groupby("player_id").agg(cl_goals=("goals", "sum"), cl_assists=("assists", "sum"),
                                                                  cl_minutes=("minutes_played", "sum"))
        agg = agg.join(acl).fillna({"cl_goals": 0, "cl_assists": 0, "cl_minutes": 0})
        agg = agg[agg.minutes >= MIN_MINUTES].copy()
        agg["ga90"] = (agg.goals + agg.assists) / agg.minutes * 90
        # club's furthest CL round in window
        c = cl[(cl.date >= lo) & (cl.date <= hi)]
        rnd = pd.concat([c[["home_club_id", "rnd"]].rename(columns={"home_club_id": "club_id"}),
                         c[["away_club_id", "rnd"]].rename(columns={"away_club_id": "club_id"})]).groupby("club_id").rnd.max()
        agg["cl_round"] = agg.club_id.map(rnd).fillna(0)
        # club league points per game in window
        lg = league[(league.date >= lo) & (league.date <= hi)].dropna(subset=["home_club_goals", "away_club_goals"])
        hp = np.where(lg.home_club_goals > lg.away_club_goals, 3, np.where(lg.home_club_goals == lg.away_club_goals, 1, 0))
        ap = np.where(hp == 3, 0, np.where(hp == 1, 1, 3))
        pts = pd.concat([pd.DataFrame({"club_id": lg.home_club_id, "p": hp}), pd.DataFrame({"club_id": lg.away_club_id, "p": ap})])
        agg["club_ppg"] = agg.club_id.map(pts.groupby("club_id").p.mean())
        # peak market value in window
        v = pv[(pv.date >= lo) & (pv.date <= hi)].groupby("player_id").market_value_in_eur.max() / 1e6
        agg["peak_value_m"] = v.reindex(agg.index)
        pl = players.set_index("player_id")
        agg["age"] = ((hi - pl.date_of_birth.reindex(agg.index)).dt.days / 365.25)
        pos = pl.position.reindex(agg.index)
        for p, col in [("Attack", "pos_att"), ("Midfield", "pos_mid"), ("Defender", "pos_def"), ("Goalkeeper", "pos_gk")]:
            agg[col] = (pos == p).astype(int)
        agg["year"] = y
        agg["full_name"] = pl.name.reindex(agg.index)
        rows.append(agg.reset_index())
    cand = pd.concat(rows).dropna(subset=["club_ppg", "peak_value_m", "age"])

    # match Ballon d'Or names to candidates: exact normalized full name, else unique surname match within year
    cand["key"] = cand.full_name.map(norm)
    alias = {"neymar": "neymar", "jorginho": "jorginho", "alisson": "alisson", "ederson": "ederson", "casemiro": "casemiro",
             "fabinho": "fabinho", "vinicius junior": "vinicius junior", "rodri": "rodri"}
    clubs = pd.read_csv(os.path.join(RAW, "clubs.csv.gz"), usecols=["club_id", "name"]).set_index("club_id").name
    cand["club_key"] = cand.club_id.map(clubs).map(norm)
    cand["tokset"] = cand.key.map(lambda x: frozenset(x.replace("-", " ").split()))
    STOP = {"fc", "cf", "club", "de", "futbol", "football", "calcio", "sc", "ac", "as", "ssc", "afc", "the"}
    def club_overlap(bd_club, cand_club):
        a = set(norm(bd_club).split()) - STOP
        b = set(str(cand_club).split()) - STOP
        return len(a & b)
    ranks, unmatched = [], []
    for r in bd.itertuples():
        k = norm(r.player)
        pool = cand[cand.year == r.year]
        hit = pool[pool.key == k]
        if hit.empty:                                   # same tokens, any order (Son Heung-min / Heung-min Son)
            ts = frozenset(k.replace("-", " ").split())
            hit = pool[pool.tokset == ts]
        if hit.empty:
            last = k.split()[-1] if k else ""
            hit = pool[pool.key.str.split().str[-1] == last]
        if hit.empty and k:                             # single-name players (Marcelo): first token match
            hit = pool[pool.key.str.split().str[0] == k.split()[0]]
        if len(hit) > 1:                                # disambiguate by the club listed on Wikipedia
            ov = hit.club_key.map(lambda c: club_overlap(r.club, c))
            if ov.max() > 0:
                hit = hit[ov == ov.max()]
        if len(hit) > 1:
            first = k.split()[0]
            hit = hit[hit.key.str.split().str[0].str[:3] == first[:3]]
        if len(hit) == 1:
            ranks.append((r.year, hit.player_id.iloc[0], r.rank))
        else:
            unmatched.append((r.year, r.rank, r.player, len(hit)))
    rk = pd.DataFrame(ranks, columns=["year", "player_id", "bd_rank"]).drop_duplicates(["year", "player_id"])
    cand = cand.merge(rk, on=["year", "player_id"], how="left")
    cand["rel"] = cand.bd_rank.map(relevance)
    return cand, unmatched


def evaluate(cand, scores, year):
    d = cand[cand.year == year]
    s = scores[d.index]
    y = d.rel.values
    n10 = ndcg_score([y], [s], k=10)
    n30 = ndcg_score([y], [s], k=30)
    top = d.bd_rank.notna().values
    pred_rank = pd.Series(s).rank(ascending=False).values
    tau = kendalltau(d.bd_rank.values[top], pred_rank[top]).statistic
    return n10, n30, tau


def main():
    cand, unmatched = build()
    cand = cand.reset_index(drop=True)
    cand.to_csv(os.path.join(OUT, "candidates.csv"), index=False)
    print(f"candidates: {len(cand)} player-years; matched Ballon d'Or entries: {cand.bd_rank.notna().sum()} of "
          f"{cand.bd_rank.notna().sum() + len(unmatched)}; unmatched (mostly no club minutes / outside dataset): {unmatched}")

    pred = np.zeros(len(cand))
    params = dict(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                  label_gain=[0, 1, 3, 7, 15, 31], verbose=-1)
    imps = []
    for y in YEARS:
        tr = cand[cand.year != y].sort_values("year")
        te = cand.index[cand.year == y]
        m = lgb.LGBMRanker(**params).fit(tr[FEATURES], tr.rel, group=tr.groupby("year").size().values)
        pred[te] = m.predict(cand.loc[te, FEATURES])
        imps.append(pd.Series(m.booster_.feature_importance("gain"), index=FEATURES))
    cand["pred"] = pred
    base_value = cand.peak_value_m.values
    base_ga = (cand.goals + cand.assists).values

    res = []
    for y in YEARS:
        rows = {"year": y}
        for name, sc in [("model", pred), ("value", base_value), ("goals_assists", base_ga)]:
            n10, n30, tau = evaluate(cand, sc, y)
            rows.update({f"{name}_ndcg10": n10, f"{name}_ndcg30": n30, f"{name}_tau": tau})
        d = cand[cand.year == y].sort_values("pred", ascending=False)
        rows["model_top1"] = d.full_name.iloc[0]
        rows["actual_winner"] = cand[(cand.year == y) & (cand.bd_rank == 1)].full_name.squeeze() if ((cand.year == y) & (cand.bd_rank == 1)).any() else "not in pool"
        rows["actual_winner_model_rank"] = int(d.reset_index().index[d.bd_rank.values == 1][0] + 1) if (d.bd_rank == 1).any() else None
        res.append(rows)
        print(y, f"model NDCG@10 {rows['model_ndcg10']:.3f} tau {rows['model_tau']:.2f} | value {rows['value_ndcg10']:.3f} "
                 f"tau {rows['value_tau']:.2f} | G+A {rows['goals_assists_ndcg10']:.3f} tau {rows['goals_assists_tau']:.2f} | "
                 f"model #1 {rows['model_top1']} ; winner {rows['actual_winner']} (model rank {rows['actual_winner_model_rank']})")
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(OUT, "ranking_eval.csv"), index=False)
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
    imp.to_csv(os.path.join(OUT, "feature_importance.csv"), header=["gain"])

    # biggest disagreements: model rank vs actual rank among the real top 30
    cand["model_rank"] = cand.groupby("year").pred.rank(ascending=False)
    cand.drop(columns=["tokset"]).to_csv(os.path.join(OUT, "candidates.csv"), index=False)
    top = cand[cand.bd_rank.notna()].copy()
    top["gap"] = top.model_rank - top.bd_rank
    top.sort_values("gap", ascending=False)[["year", "full_name", "bd_rank", "model_rank", "goals", "assists", "cl_round",
                                            "peak_value_m"]].to_csv(os.path.join(OUT, "disagreements.csv"), index=False)
    lines = [f"n_years={len(YEARS)}", f"n_candidates={len(cand)}", f"n_matched_bd={int(cand.bd_rank.notna().sum())}",
             f"n_unmatched_bd={len(unmatched)}"]
    for k in ["model", "value", "goals_assists"]:
        lines += [f"{k}_mean_ndcg10={res[f'{k}_ndcg10'].mean():.3f}", f"{k}_mean_ndcg30={res[f'{k}_ndcg30'].mean():.3f}",
                  f"{k}_mean_tau={res[f'{k}_tau'].mean():.3f}"]
    lines += [f"winner_in_model_top3={int((res.actual_winner_model_rank <= 3).sum())}",
              f"winner_model_rank_1={int((res.actual_winner_model_rank == 1).sum())}",
              "top_features=" + ",".join(imp.index[:5])]
    open(os.path.join(OUT, "key_metrics.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
