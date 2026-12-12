"""
Model 18 - Squad budget allocation: Hill saturation curves per position + constrained optimization.
Question: for a fixed squad value, how should it be split across goalkeeper, defence, midfield and attack
to maximise league points per game, and where do returns diminish?

Data: the open Transfermarkt dataset (github.com/dcaribou/transfermarkt-datasets; files from its public
R2 bucket): player valuations with the player's club at valuation time, player positions, league results.
Scope: big five leagues (GB1, ES1, IT1, L1, FR1), seasons 2012-13 to 2023-24.
Squad value per club-season and position = sum of each player's latest valuation between 1 June and
30 September of the season's first year while at that club. Values are deflated by that season's median
big-five squad value, so a 2013 euro and a 2023 euro are comparable ("value index", 1.0 = median squad).
Model: PPG = league effect + sum_p beta_p * v_p / (k_p + v_p)   (Hill curve, shape fixed at 1)
Validation: fit on 2012-2019, test on 2020-2023; bootstrap (by club-season) for parameter and allocation CIs.
Caveat stated in the article: market value is partly a consequence of results, so these are correlational
response curves, not causal returns on spend.
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
RAW = os.path.join(OUT, "_raw")
LEAGUES = ["GB1", "ES1", "IT1", "L1", "FR1"]
SEASONS = list(range(2012, 2024))
POS = ["Goalkeeper", "Defender", "Midfield", "Attack"]
RNG = np.random.default_rng(42)


def build_panel():
    players = pd.read_csv(os.path.join(RAW, "players.csv.gz"), usecols=["player_id", "position"])
    pv = pd.read_csv(os.path.join(RAW, "player_valuations.csv.gz"), parse_dates=["date"])
    pv = pv.merge(players, on="player_id", how="left")
    pv = pv[pv.position.isin(POS)]
    rows = []
    for s in SEASONS:
        win = pv[(pv.date >= f"{s}-06-01") & (pv.date <= f"{s}-09-30")]
        latest = win.sort_values("date").groupby("player_id").tail(1)
        g = latest.groupby(["current_club_id", "position"]).market_value_in_eur.sum().unstack(fill_value=0)
        g["season"] = s
        rows.append(g.reset_index())
    val = pd.concat(rows).rename(columns={"current_club_id": "club_id"})

    games = pd.read_csv(os.path.join(RAW, "games.csv.gz"))
    games = games[(games.competition_type == "domestic_league") & games.competition_id.isin(LEAGUES)
                  & games.season.isin(SEASONS)].dropna(subset=["home_club_goals", "away_club_goals"])
    recs = []
    for r in games.itertuples():
        hp = 3 if r.home_club_goals > r.away_club_goals else (1 if r.home_club_goals == r.away_club_goals else 0)
        ap = 3 if hp == 0 else (1 if hp == 1 else 0)
        recs += [(r.home_club_id, r.season, r.competition_id, hp, r.home_club_goals - r.away_club_goals),
                 (r.away_club_id, r.season, r.competition_id, ap, r.away_club_goals - r.home_club_goals)]
    res = pd.DataFrame(recs, columns=["club_id", "season", "league", "pts", "gd"])
    res = res.groupby(["club_id", "season", "league"]).agg(ppg=("pts", "mean"), gdpg=("gd", "mean"), games=("pts", "size")).reset_index()
    res = res[res.games >= 30]

    panel = res.merge(val, on=["club_id", "season"], how="inner")
    panel["total"] = panel[POS].sum(axis=1)
    panel = panel[(panel.total > 0) & (panel.Goalkeeper > 0)]
    med = panel.groupby("season").total.median()
    for p in POS + ["total"]:
        panel[p + "_idx"] = panel[p] / panel.season.map(med)
    clubs = pd.read_csv(os.path.join(RAW, "clubs.csv.gz"), usecols=["club_id", "name"])
    return panel.merge(clubs, on="club_id", how="left"), med


def design(panel):
    V = panel[[p + "_idx" for p in POS]].values
    L = pd.get_dummies(panel.league).reindex(columns=LEAGUES, fill_value=0).values[:, 1:].astype(float)
    return V, L


def model(X, *theta):
    V, L = X
    a = theta[0]
    lg = np.array(theta[1:5])
    betas, ks = np.array(theta[5:9]), np.array(theta[9:13])
    return a + L @ lg + (betas * V / (ks + V)).sum(axis=1)


def fit(panel, y="ppg"):
    V, L = design(panel)
    p0 = [1.0] + [0.0] * 4 + [1.0] * 4 + [0.3] * 4
    lb = [-5] + [-2] * 4 + [0] * 4 + [1e-3] * 4
    ub = [5] + [2] * 4 + [20] * 4 + [20] * 4
    theta, _ = curve_fit(model, (V, L), panel[y].values, p0=p0, bounds=(lb, ub), maxfev=200000)
    return theta


def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


SHARE_BOUNDS = None   # set in main(): 5th-95th percentile of each position's observed share of squad value


def optimise(theta, budget, floor=0.02, observed_range=False):
    betas, ks = np.array(theta[5:9]), np.array(theta[9:13])
    f = lambda v: -(betas * v / (ks + v)).sum()
    cons = ({"type": "eq", "fun": lambda v: v.sum() - budget},)
    if observed_range:
        bounds = [(lo * budget, hi * budget) for lo, hi in SHARE_BOUNDS]
    else:
        bounds = [(floor * budget, budget)] * 4
    best = None
    for start in [np.full(4, budget / 4), np.array([0.07, 0.31, 0.33, 0.29]) * budget]:
        start = np.clip(start, [b[0] for b in bounds], [b[1] for b in bounds])
        r = minimize(f, start, bounds=bounds, constraints=cons, method="SLSQP")
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def main():
    panel, med = build_panel()
    panel.to_csv(os.path.join(OUT, "club_season_panel.csv"), index=False)
    train, test = panel[panel.season <= 2019], panel[panel.season >= 2020]
    th_tr = fit(train)
    Vt, Lt = design(test)
    pred = model((Vt, Lt), *th_tr)
    oos_r2 = r2(test.ppg.values, pred)
    # baseline: same form but one curve on total value only
    def model_total(X, a, l1, l2, l3, l4, b, k):
        v, L = X[:, 0], X[:, 1:]
        return a + L @ np.array([l1, l2, l3, l4]) + b * v / (k + v)
    Vtr, Ltr = design(train)
    pt, _ = curve_fit(model_total, np.column_stack([train.total_idx.values, Ltr]), train.ppg.values,
                      p0=[1, 0, 0, 0, 0, 1, 0.5], bounds=([-5] + [-2] * 4 + [0, 1e-3], [5] + [2] * 4 + [20, 20]), maxfev=100000)
    oos_r2_total = r2(test.ppg.values, model_total(np.column_stack([test.total_idx.values, Lt]), *pt))

    theta = fit(panel)
    V, L = design(panel)
    in_r2 = r2(panel.ppg.values, model((V, L), *theta))

    global SHARE_BOUNDS
    shares = panel[POS].div(panel[POS].sum(axis=1), axis=0)
    SHARE_BOUNDS = [tuple(shares[p].quantile([0.05, 0.95])) for p in POS]
    budgets = {"Median squad (1.0)": 1.0, "2x median": 2.0, "5x median": 5.0}
    allocs = {name: optimise(theta, b) for name, b in budgets.items()}
    allocs_obs = {name: optimise(theta, b, observed_range=True) for name, b in budgets.items()}

    # Does the split matter once total value is known? OLS with robust errors: PPG on league, log total value,
    # and position shares (attack is the baseline); joint Wald test on the three share terms.
    import statsmodels.formula.api as smf
    d = panel.assign(log_total=np.log(panel.total_idx), sh_gk=shares.Goalkeeper, sh_def=shares.Defender, sh_mid=shares.Midfield)
    ols = smf.ols("ppg ~ C(league) + log_total + sh_gk + sh_def + sh_mid", d).fit(cov_type="cluster",
                  cov_kwds={"groups": d.club_id})
    wald = ols.wald_test("sh_gk = 0, sh_def = 0, sh_mid = 0", scalar=True)
    ols_base = smf.ols("ppg ~ C(league) + log_total", d).fit()

    # bootstrap by club-season
    boot = []
    for _ in range(300):
        idx = RNG.integers(0, len(panel), len(panel))
        try:
            th_b = fit(panel.iloc[idx])
        except Exception:
            continue
        boot.append({"theta": th_b, **{n: optimise(th_b, b) / b for n, b in budgets.items()}})

    actual_share = (panel[POS].sum() / panel[POS].sum().sum()).values
    top = panel[panel.total_idx >= panel.total_idx.quantile(0.9)]
    top_share = (top[POS].sum() / top[POS].sum().sum()).values

    lines = [f"n_club_seasons={len(panel)}", f"n_clubs={panel.club_id.nunique()}", f"seasons={SEASONS[0]}-{SEASONS[-1]}",
             f"median_squad_value_eur_2012={med.iloc[0]:.0f}", f"median_squad_value_eur_2023={med.iloc[-1]:.0f}",
             f"in_sample_r2={in_r2:.3f}", f"oos_r2_by_position={oos_r2:.3f}", f"oos_r2_total_value_only={oos_r2_total:.3f}"]
    for i, p in enumerate(POS):
        bs = np.array([b["theta"][5 + i] for b in boot]); ks = np.array([b["theta"][9 + i] for b in boot])
        lines += [f"beta_{p}={theta[5 + i]:.3f}", f"beta_{p}_ci={np.percentile(bs, 2.5):.3f},{np.percentile(bs, 97.5):.3f}",
                  f"k_{p}={theta[9 + i]:.3f}", f"k_{p}_ci={np.percentile(ks, 2.5):.3f},{np.percentile(ks, 97.5):.3f}"]
    lines += [f"share_test_wald_p={float(wald.pvalue):.3f}", f"r2_total_only={ols_base.rsquared:.3f}",
              f"r2_total_plus_shares={ols.rsquared:.3f}"]
    lines += [f"share_coef_{n}={ols.params[n]:.3f}|p={ols.pvalues[n]:.3f}" for n in ["sh_gk", "sh_def", "sh_mid"]]
    lines += [f"share_bounds_{p}={lo:.3f},{hi:.3f}" for p, (lo, hi) in zip(POS, SHARE_BOUNDS)]
    for name, b in budgets.items():
        a = allocs_obs[name] / b
        cur = model((np.array([actual_share * b]), np.zeros((1, 4))), *theta)[0]
        opt = model((np.array([allocs_obs[name]]), np.zeros((1, 4))), *theta)[0]
        lines.append(f"optobs_{name.split(' ')[0]}=" + ",".join(f"{p}:{a[i]:.3f}" for i, p in enumerate(POS)))
        lines.append(f"ppg_gain_obs_{name.split(' ')[0]}={opt - cur:.3f}")
    lines += [f"actual_share_{p}={actual_share[i]:.3f}" for i, p in enumerate(POS)]
    lines += [f"top10pct_share_{p}={top_share[i]:.3f}" for i, p in enumerate(POS)]
    for name, b in budgets.items():
        a = allocs[name] / b
        bb = np.array([x[name] for x in boot])
        for i, p in enumerate(POS):
            lo, hi = np.percentile(bb[:, i], [2.5, 97.5])
            lines.append(f"opt_{name.split(' ')[0]}_{p}={a[i]:.3f}|ci={lo:.3f},{hi:.3f}")
        cur = model((np.array([actual_share * b]), np.zeros((1, 4))), *theta)[0]
        opt = model((np.array([allocs[name]]), np.zeros((1, 4))), *theta)[0]
        lines.append(f"ppg_gain_{name.split(' ')[0]}={opt - cur:.3f}")
    # marginal PPG per +0.1 value index at the median squad's actual split
    base = actual_share * 1.0
    for i, p in enumerate(POS):
        b_, k_ = theta[5 + i], theta[9 + i]
        lines.append(f"marginal_ppg_per_0.1_{p}={b_ * (base[i] + 0.1) / (k_ + base[i] + 0.1) - b_ * base[i] / (k_ + base[i]):.4f}")
    pd.to_pickle({"theta": theta, "boot": boot, "allocs": allocs, "allocs_obs": allocs_obs, "budgets": budgets,
                  "actual_share": actual_share, "share_bounds": SHARE_BOUNDS},
                 os.path.join(OUT, "fit.pkl"))
    open(os.path.join(OUT, "key_metrics.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
