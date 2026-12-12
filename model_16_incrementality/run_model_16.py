"""
Model 16 - Transfer Incrementality (synthetic control + placebo inference)
Question: did a big January signing cause the buying club to improve, or were they improving anyway?

Design (pre-registered before looking at results): six high-profile Premier League January signings,
2018-2023, dates sourced from Wikipedia (outputs/signing_sources.json via fetch_signings.py).
Outcome: shots-on-target difference per match (SOTD, a chance-quality proxy), plus goal difference (GD).
Each club's league matches are indexed 1..38 within the season; the treatment point is the club's first
league match after the signing date (intent-to-treat: no need for debut dates or minutes played).
Synthetic control: non-negative donor weights summing to 1, fit on the pre-period (5-match rolling mean)
using the other clubs in that season (other treated clubs excluded). Effect = mean post-period gap
(raw matches) between the club and its synthetic twin. Inference: in-space placebos, i.e. the same
procedure run on every donor club; p = share of clubs with a post/pre RMSPE ratio at least as large.
Data: football-data.co.uk Premier League results and shots.
"""
import io
import os
import json
import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

SIGNINGS = [
    # player, club (football-data name), signing date, fee as reported on Wikipedia
    ("Virgil van Dijk", "Liverpool", "2018-01-01", "GBP 75m"),
    ("Pierre-Emerick Aubameyang", "Arsenal", "2018-01-31", "GBP 56m"),
    ("Bruno Fernandes", "Man United", "2020-01-29", "EUR 55m initial"),
    ("Luis Diaz", "Liverpool", "2022-01-30", "EUR 45m"),
    ("Dejan Kulusevski", "Tottenham", "2022-01-31", "loan, EUR 10m fee"),
    ("Enzo Fernandez", "Chelsea", "2023-01-31", "EUR 121m"),
]
SEASON_OF = {"2018": "1718", "2020": "1920", "2022": "2122", "2023": "2223"}
URL = "https://www.football-data.co.uk/mmz4281/{}/E0.csv"
ROLL = 5


def load_season(code):
    cache = os.path.join(OUT, f"_raw_{code}.csv")
    if not os.path.exists(cache):
        r = requests.get(URL.format(code), timeout=60)
        r.raise_for_status()
        open(cache, "w", encoding="latin-1").write(r.content.decode("latin-1"))
    df = pd.read_csv(cache, encoding="latin-1")
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    return df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST"])


def team_series(df):
    """One row per (team, match): match number in season, date, SOT difference, goal difference."""
    rows = []
    for r in df.itertuples():
        rows.append((r.HomeTeam, r.Date, r.HST - r.AST, r.FTHG - r.FTAG))
        rows.append((r.AwayTeam, r.Date, r.AST - r.HST, r.FTAG - r.FTHG))
    t = pd.DataFrame(rows, columns=["team", "date", "sotd", "gd"]).sort_values(["team", "date"])
    t["n"] = t.groupby("team").cumcount() + 1
    return t


def fit_weights(y_pre, X_pre):
    k = X_pre.shape[1]
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    res = minimize(lambda w: ((y_pre - X_pre @ w) ** 2).sum(), np.full(k, 1 / k),
                   bounds=[(0, 1)] * k, constraints=cons, method="SLSQP")
    return res.x


def synth(wide, treated, donors, t0, outcome_smooth):
    """wide: index n (1..38), columns teams, raw outcome. Returns effect, rmspe ratio, weights, synthetic series.

    Demeaned synthetic control: every club's series is centred on its own pre-period mean before fitting.
    Without this, a top club (Liverpool, Man City) sits outside the convex hull of the donors - no
    weighted average of other clubs can reach its level - and the 'effect' is just the quality gap
    that existed before the signing. Centring compares changes, not levels."""
    pre_mean = wide.loc[:t0].mean()
    wide = wide - pre_mean
    sm = outcome_smooth - outcome_smooth.loc[:t0].mean()
    y_pre, X_pre = sm.loc[:t0, treated].values, sm.loc[:t0, donors].values
    ok = ~np.isnan(y_pre) & ~np.isnan(X_pre).any(axis=1)
    w = fit_weights(y_pre[ok], X_pre[ok])
    synth_raw = wide[donors].values @ w
    gap = wide[treated].values - synth_raw
    pre, post = gap[: t0], gap[t0:]
    pre_sm = sm[treated].values[:t0] - sm[donors].values[:t0] @ w
    rmspe_pre = np.sqrt(np.nanmean(pre_sm ** 2))
    rmspe_post = np.sqrt(np.nanmean(post ** 2))
    return post.mean(), rmspe_post / rmspe_pre, w, synth_raw


def main():
    results, curves = [], {}
    for player, club, date, fee in SIGNINGS:
        season = SEASON_OF[date[:4]]
        df = load_season(season)
        ts = team_series(df)
        treated_clubs_this_season = {c for p, c, d, f in SIGNINGS if SEASON_OF[d[:4]] == season}
        first_post = ts[(ts.team == club) & (ts.date > pd.Timestamp(date))]["n"].min()
        t0 = int(first_post) - 1                            # matches 1..t0 are pre-period
        out = {"player": player, "club": club, "season": season, "signing_date": date, "fee": fee,
               "n_pre": t0, "n_post": 38 - t0}
        for outcome in ["sotd", "gd"]:
            wide = ts.pivot(index="n", columns="team", values=outcome)
            smooth = wide.rolling(ROLL, min_periods=1).mean()
            donors = [c for c in wide.columns if c not in treated_clubs_this_season]
            eff, ratio, w, synth_raw = synth(wide, club, donors, t0, smooth)
            # in-space placebos: each donor treated at the same t0, others (incl. none of the real treated) as donors
            placebo = []
            for d in donors:
                pd_donors = [x for x in donors if x != d]
                e_p, r_p, _, _ = synth(wide, d, pd_donors, t0, smooth)
                placebo.append((d, e_p, r_p))
            ratios = np.array([r for _, _, r in placebo] + [ratio])
            p_val = (ratios >= ratio).mean()
            effs = np.array([e for _, e, _ in placebo] + [eff])
            p_eff = (np.abs(effs) >= abs(eff)).mean()   # simpler test: rank of |effect|, ignores pre-fit quality
            naive = wide.loc[t0 + 1:, club].mean() - wide.loc[:t0, club].mean()
            league_shift = (wide.loc[t0 + 1:, donors].mean().mean() - wide.loc[:t0, donors].mean().mean())
            out.update({f"{outcome}_pre_mean": wide.loc[:t0, club].mean(), f"{outcome}_post_mean": wide.loc[t0 + 1:, club].mean(),
                        f"{outcome}_naive_change": naive, f"{outcome}_sc_effect": eff, f"{outcome}_rmspe_ratio": ratio,
                        f"{outcome}_placebo_p": p_val, f"{outcome}_effect_rank_p": p_eff,
                        f"{outcome}_pre_rmspe": float(np.sqrt(np.nanmean((smooth.loc[:t0, club] - smooth.loc[:t0, club].mean()
                            - (smooth.loc[:t0, donors] - smooth.loc[:t0, donors].mean()).values @ w) ** 2))),
                        f"{outcome}_placebo_effects": ";".join(f"{e:.3f}" for _, e, _ in placebo),
                        f"{outcome}_top_donors": ";".join(f"{donors[i]}:{w[i]:.2f}" for i in np.argsort(-w)[:3] if w[i] > 0.01)})
            if True:
                curves[f"{player}|{outcome}"] = {"n": list(map(int, wide.index)), "treated": wide[club].tolist(),
                                  "synthetic": synth_raw.tolist(), "t0": t0,
                                  "treated_smooth": smooth[club].tolist(),
                                  "synthetic_smooth": (smooth[donors].values @ w).tolist()}
        results.append(out)
        print(f"{player:26s} {club:11s} pre={t0:2d}  SOTD naive {out['sotd_naive_change']:+.2f}  "
              f"SC {out['sotd_sc_effect']:+.2f} (p={out['sotd_placebo_p']:.2f})  |  GD naive {out['gd_naive_change']:+.2f}  "
              f"SC {out['gd_sc_effect']:+.2f} (p={out['gd_placebo_p']:.2f})")

    res = pd.DataFrame(results)
    # Pooled test: is the average effect across all six signings unusual? Null distribution = the mean of
    # one randomly drawn placebo club per signing, repeated 20,000 times.
    rng = np.random.default_rng(42)
    pooled = {}
    for outcome in ["sotd", "gd"]:
        pls = [np.array(list(map(float, s.split(";")))) for s in res[f"{outcome}_placebo_effects"]]
        null = np.array([np.mean([rng.choice(p) for p in pls]) for _ in range(20000)])
        obs = res[f"{outcome}_sc_effect"].mean()
        pooled[outcome] = (obs, (np.abs(null) >= abs(obs)).mean())
        print(f"Pooled {outcome}: mean effect {obs:+.3f}, two-sided p = {pooled[outcome][1]:.3f}")
    res.to_csv(os.path.join(OUT, "signing_effects.csv"), index=False)
    json.dump(curves, open(os.path.join(OUT, "synthetic_curves.json"), "w"), indent=1)

    km = [f"n_signings={len(res)}",
          f"n_sotd_naive_up={(res.sotd_naive_change > 0).sum()}",
          f"n_sotd_sc_positive={(res.sotd_sc_effect > 0).sum()}",
          f"n_sotd_significant_p10={(res.sotd_placebo_p <= 0.10).sum()}",
          f"n_gd_significant_p10={(res.gd_placebo_p <= 0.10).sum()}",
          f"mean_sotd_naive={res.sotd_naive_change.mean():.3f}",
          f"mean_sotd_sc={res.sotd_sc_effect.mean():.3f}",
          f"mean_gd_naive={res.gd_naive_change.mean():.3f}",
          f"mean_gd_sc={res.gd_sc_effect.mean():.3f}",
          f"min_placebo_p_sotd={res.sotd_placebo_p.min():.3f}",
          f"min_placebo_p_gd={res.gd_placebo_p.min():.3f}",
          f"n_donors_typical={len(donors)}",
          f"pooled_sotd_effect={pooled['sotd'][0]:.3f}", f"pooled_sotd_p={pooled['sotd'][1]:.3f}",
          f"pooled_gd_effect={pooled['gd'][0]:.3f}", f"pooled_gd_p={pooled['gd'][1]:.3f}"]
    open(os.path.join(OUT, "key_metrics.txt"), "w").write("\n".join(km) + "\n")
    print("\n".join(km))


if __name__ == "__main__":
    main()
