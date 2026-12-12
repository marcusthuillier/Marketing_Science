"""
Model 17 - Uplift modeling: which NBA players respond to a mid-season coaching change?
Treatment: a player's team changes head coach mid-season (22 changes, 2012-13 to 2022-23; dates sourced from
Wikipedia season pages via fetch_data.py). Controls: players on teams that kept their coach, measured at the
same calendar date(s) as that season's changes. Unit: player with >= 10 games for the team both before and after.
Outcomes (after minus before): minutes per game (role) and Game Score per 36 minutes (production).
Methods: propensity-weighted average effect (IPW) with bootstrap CI; T-learner uplift model with 5-fold
cross-fitting (LightGBM); Qini curve with a permutation null; persuadables / sure things / lost causes /
sleeping dogs by predicted-uplift quartile.
Data: stats.nba.com player game logs via nba_api; Wikipedia for coaching changes.
"""
import os
import numpy as np
import pandas as pd
from nba_api.stats.static import teams as nba_teams
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
MIN_GAMES = 10
RNG = np.random.default_rng(42)
FEATURES = ["pre_mpg", "pre_gs36", "pre_pts36", "pre_reb36", "pre_ast36", "pre_tov36", "pre_pm36",
            "pre_games", "team_pre_winpct"]


def team_abbr_map():
    m = {t["full_name"]: t["abbreviation"] for t in nba_teams.get_teams()}
    m["Los Angeles Clippers"] = "LAC"
    return m


def load_changes():
    ch = pd.read_csv(os.path.join(OUT, "coach_changes.csv"))
    names = team_abbr_map()
    def match(s):
        for full in sorted(names, key=len, reverse=True):
            if s.startswith(full):
                return names[full]
        return None
    ch["team"] = ch["team_name"].map(match)
    assert ch["team"].notna().all(), ch[ch["team"].isna()]
    ch["date"] = pd.to_datetime(ch["date"])
    return ch


def game_score(g):
    return (g.PTS + 0.4 * g.FGM - 0.7 * g.FGA - 0.4 * (g.FTA - g.FTM) + 0.7 * g.OREB + 0.3 * g.DREB
            + g.STL + 0.7 * g.AST + 0.7 * g.BLK - 0.4 * g.PF - g.TOV)


def summarize(g):
    mins = g.MIN.sum()
    per36 = lambda col: (g[col].sum() / mins * 36) if mins > 0 else np.nan
    return {"games": len(g), "mpg": g.MIN.mean(), "gs36": (g.GS.sum() / mins * 36) if mins > 0 else np.nan,
            "pts36": per36("PTS"), "reb36": per36("REB"), "ast36": per36("AST"), "tov36": per36("TOV"),
            "pm36": per36("PLUS_MINUS")}


def build_units():
    ch = load_changes()
    rows = []
    for season in sorted(ch.season.unique()):
        g = pd.read_csv(os.path.join(OUT, f"_gamelog_{season}.csv"))
        g["GAME_DATE"] = pd.to_datetime(g["GAME_DATE"])
        g["GS"] = game_score(g)
        team_games = g.drop_duplicates(["TEAM_ABBREVIATION", "GAME_ID"])[["TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "WL"]]
        sc = ch[ch.season == season]
        treated_teams = set(sc.team)
        for c in sc.itertuples():
            for team in g.TEAM_ABBREVIATION.unique():
                if team in treated_teams and team != c.team:
                    continue                                  # other treated teams are not controls
                treated = int(team == c.team)
                tg = team_games[team_games.TEAM_ABBREVIATION == team]
                pre_t, post_t = tg[tg.GAME_DATE <= c.date], tg[tg.GAME_DATE > c.date]
                if len(pre_t) < MIN_GAMES or len(post_t) < MIN_GAMES:
                    continue
                winpct = (pre_t.WL == "W").mean()
                gp = g[g.TEAM_ABBREVIATION == team]
                for pid, pg in gp.groupby("PLAYER_ID"):
                    pre, post = pg[pg.GAME_DATE <= c.date], pg[pg.GAME_DATE > c.date]
                    if len(pre) < MIN_GAMES or len(post) < MIN_GAMES:
                        continue
                    a, b = summarize(pre), summarize(post)
                    rows.append({"season": season, "change_team": c.team, "change_date": c.date.date(), "team": team,
                                 "treated": treated, "player_id": pid, "player": pg.PLAYER_NAME.iloc[0],
                                 **{f"pre_{k}": v for k, v in a.items()}, **{f"post_{k}": v for k, v in b.items()},
                                 "team_pre_winpct": winpct})
    u = pd.DataFrame(rows).dropna(subset=FEATURES + ["post_mpg", "post_gs36"])
    u["y_min"] = u.post_mpg - u.pre_mpg
    u["y_gs36"] = u.post_gs36 - u.pre_gs36
    return u, ch


def propensity(u):
    X = StandardScaler().fit_transform(u[FEATURES])
    p = LogisticRegression(max_iter=2000, C=1.0).fit(X, u.treated).predict_proba(X)[:, 1]
    return np.clip(p, 0.01, 0.99)


def ipw_ate(u, y, p):
    t = u.treated.values
    w = np.where(t == 1, 1 / p, 1 / (1 - p))
    yv = u[y].values
    return np.average(yv[t == 1], weights=w[t == 1]) - np.average(yv[t == 0], weights=w[t == 0])


def bootstrap_ate(u, y, p, n=2000):
    # cluster bootstrap over the 22 coaching-change events (players within an event are not independent)
    events = u.change_team + "_" + u.season
    ev = events.unique()
    est = []
    for _ in range(n):
        pick = RNG.choice(ev, len(ev), replace=True)
        idx = np.concatenate([np.where(events.values == e)[0] for e in pick])
        est.append(ipw_ate(u.iloc[idx], y, p[idx]))
    return np.percentile(est, [2.5, 97.5])


def t_learner_oof(u, y):
    """Out-of-fold uplift: model on treated, model on controls, predict both for held-out rows."""
    uplift = np.zeros(len(u))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    X, t, yv = u[FEATURES].values, u.treated.values, u[y].values
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, verbose=-1)
    for tr, te in kf.split(X):
        mt = lgb.LGBMRegressor(**params).fit(X[tr][t[tr] == 1], yv[tr][t[tr] == 1])
        mc = lgb.LGBMRegressor(**params).fit(X[tr][t[tr] == 0], yv[tr][t[tr] == 0])
        uplift[te] = mt.predict(X[te]) - mc.predict(X[te])
    return uplift


def qini(score, t, yv, w):
    """Qini curve with propensity weights: incremental outcome when targeting the top-k by score."""
    order = np.argsort(-score)
    t, yv, w = t[order], yv[order], w[order]
    cum_t = np.cumsum(w * t); cum_c = np.cumsum(w * (1 - t))
    sum_yt = np.cumsum(w * t * yv); sum_yc = np.cumsum(w * (1 - t) * yv)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = sum_yt - sum_yc * np.where(cum_c > 0, cum_t / cum_c, 0)
    frac = np.arange(1, len(score) + 1) / len(score)
    random_line = frac * gain[-1]
    area = np.trapezoid(gain - random_line, frac)
    return frac, gain, random_line, area


def main():
    u, ch = build_units()
    p = propensity(u)
    u["propensity"] = p
    w = np.where(u.treated == 1, 1 / p, 1 / (1 - p))
    t = u.treated.values
    lines, curves = [], {}
    n_used = u[u.treated == 1].drop_duplicates(["change_team", "season"]).shape[0]
    lines += [f"n_coaching_changes={len(ch)}", f"n_changes_with_10_games_each_side={n_used}", f"n_treated_players={int(t.sum())}",
              f"n_control_player_rows={int((1 - t).sum())}", f"n_seasons={u.season.nunique()}",
              f"treated_team_pre_winpct={u[u.treated == 1].drop_duplicates(['team','season']).team_pre_winpct.mean():.3f}",
              f"control_team_pre_winpct={u[u.treated == 0].drop_duplicates(['team','season']).team_pre_winpct.mean():.3f}"]
    for y in ["y_min", "y_gs36"]:
        naive = u.loc[t == 1, y].mean() - u.loc[t == 0, y].mean()
        ate = ipw_ate(u, y, p)
        lo, hi = bootstrap_ate(u, y, p)
        up = t_learner_oof(u, y)
        u[f"uplift_{y}"] = up
        frac, gain, rnd, area = qini(up, t, u[y].values, w)
        # permutation null: shuffle the uplift scores, recompute Qini area
        null = np.array([qini(RNG.permutation(up), t, u[y].values, w)[3] for _ in range(500)])
        p_qini = (null >= area).mean()
        # segments by predicted-uplift quartile: actual weighted treated - control difference
        q = pd.qcut(up, 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
        seg = []
        for lab in ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]:
            m = (q == lab)
            mt, mc = m & (t == 1), m & (t == 0)
            seg.append((lab, int(mt.sum()), np.average(u.loc[mt, y], weights=w[mt]) - np.average(u.loc[mc, y], weights=w[mc])))
        curves[y] = {"frac": frac[:: max(1, len(frac) // 400)].tolist(), "gain": gain[:: max(1, len(frac) // 400)].tolist(),
                     "random": rnd[:: max(1, len(frac) // 400)].tolist(), "null_areas": null.tolist(), "area": area}
        lines += [f"{y}_naive_diff={naive:.3f}", f"{y}_ipw_ate={ate:.3f}", f"{y}_ate_ci_low={lo:.3f}", f"{y}_ate_ci_high={hi:.3f}",
                  f"{y}_qini_area={area:.4f}", f"{y}_qini_perm_p={p_qini:.3f}"]
        lines += [f"{y}_segment_{i+1}={lab}|n_treated={n}|actual_uplift={v:.3f}" for i, (lab, n, v) in enumerate(seg)]
        print(f"{y}: naive {naive:+.3f}  IPW ATE {ate:+.3f} [{lo:+.3f}, {hi:+.3f}]  Qini area {area:.4f} (perm p={p_qini:.3f})")
        for lab, n, v in seg:
            print(f"   {lab:13s} treated={n:3d}  actual uplift {v:+.3f}")
    u.to_csv(os.path.join(OUT, "player_units.csv"), index=False)
    pd.to_pickle(curves, os.path.join(OUT, "qini_curves.pkl"))
    open(os.path.join(OUT, "key_metrics.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
