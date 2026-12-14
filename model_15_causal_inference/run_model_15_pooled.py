"""
Model 15, pooled follow-up: do mid-season manager changes improve teams, across the big five leagues?

Why: the original model 15 had 7 changes (StatsBomb La Liga only), was underpowered by its own calculation
(~184 matches a side needed), and said a pooled analysis "would be more informative". The data for one was
available, so this is it.

Data
  Manager per match: open Transfermarkt dataset (games.csv: home/away manager names), big five leagues,
  2012-13 to 2023-24. Shots on target and goals per match: football-data.co.uk (E0, SP1, I1, D1, F1).
  xG is not used: Understat blocks scripted access, and StatsBomb's free data covers too few seasons.
Event
  The first time in a season a club plays a league match under a different manager from its season-opening
  one, with >= 10 league matches before and >= 10 after in that season.
Outcomes (per match, from the club's side)
  shots-on-target difference (main; less noisy than goals), goal difference, points.
Design
  Naive: mean of 10 matches after minus 10 before.
  Regression to the mean: each change is matched to the 5 club-seasons in the same league (2012-13 to 2023-24)
  that kept their manager all season, at the same matchday, closest on 10-match pre-period points and
  shots-on-target difference (the form that gets managers sacked). Effect = treated
  change minus the controls' change over the same matchdays. CI: bootstrap over events (2,000 resamples).
Outputs: outputs/pooled_events.csv, outputs/pooled_key_metrics.txt
"""
import io
import os
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
RAW = os.path.join(OUT, "_raw_pooled")
TM_GAMES = os.path.join(HERE, "..", "model_19_search_ranking", "outputs", "_raw", "games.csv.gz")
LEAGUES = {"GB1": "E0", "ES1": "SP1", "IT1": "I1", "L1": "D1", "FR1": "F1"}
SEASONS = list(range(2012, 2024))          # season start years
W = 10
N_CONTROLS = 5
SEED = 15


def football_data():
    os.makedirs(RAW, exist_ok=True)
    frames = []
    for tm, fd in LEAGUES.items():
        for y in SEASONS:
            code = f"{y % 100:02d}{(y + 1) % 100:02d}"
            path = os.path.join(RAW, f"{fd}_{code}.csv")
            if not os.path.exists(path):
                r = requests.get(f"https://www.football-data.co.uk/mmz4281/{code}/{fd}.csv", timeout=60)
                r.raise_for_status()
                open(path, "wb").write(r.content)
                time.sleep(0.5)
            d = pd.read_csv(path, encoding="latin-1", usecols=lambda c: c in {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST"})
            d = d.dropna(subset=["HomeTeam"])
            d["date"] = pd.to_datetime(d.Date, dayfirst=True, format="mixed")
            d["league"], d["season"] = tm, y
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def transfermarkt():
    g = pd.read_csv(TM_GAMES, parse_dates=["date"], usecols=["game_id", "competition_id", "season", "date", "home_club_id",
                    "away_club_id", "home_club_name", "away_club_name", "home_club_goals", "away_club_goals",
                    "home_club_manager_name", "away_club_manager_name"])
    g = g[g.competition_id.isin(LEAGUES) & g.season.isin(SEASONS)].rename(columns={"competition_id": "league"})
    return g


def join(tm, fd):
    """Join on league + date + score; football-data team names learned from unambiguous rows."""
    k = ["league", "date", "home_club_goals", "away_club_goals"]
    fd = fd.rename(columns={"FTHG": "home_club_goals", "FTAG": "away_club_goals"}).drop(columns=["season"])
    fd["date"] = fd.date.dt.normalize()
    tm = tm.assign(date=tm.date.dt.normalize())
    m = tm.merge(fd, on=k, how="inner")
    uniq = m.groupby(k + ["home_club_id"]).HomeTeam.transform("nunique").eq(1) & m.duplicated(k, keep=False).eq(False)
    name = pd.concat([m[uniq][["home_club_id", "HomeTeam"]].set_axis(["club_id", "fd"], axis=1),
                      m[uniq][["away_club_id", "AwayTeam"]].set_axis(["club_id", "fd"], axis=1)])
    name = name.groupby("club_id").fd.agg(lambda s: s.mode().iloc[0])
    tm["HomeTeam"], tm["AwayTeam"] = tm.home_club_id.map(name), tm.away_club_id.map(name)
    out = tm.merge(fd, on=["league", "date", "HomeTeam", "AwayTeam", "home_club_goals", "away_club_goals"], how="left")
    print(f"Transfermarkt league matches {len(tm)}; matched to football-data shots: {out.HST.notna().mean():.1%}")
    return out


def team_matches(g):
    h = pd.DataFrame({"league": g.league, "season": g.season, "date": g.date, "club": g.home_club_id, "club_name": g.home_club_name,
                      "manager": g.home_club_manager_name, "gd": g.home_club_goals - g.away_club_goals,
                      "sotd": g.HST - g.AST})
    a = pd.DataFrame({"league": g.league, "season": g.season, "date": g.date, "club": g.away_club_id, "club_name": g.away_club_name,
                      "manager": g.away_club_manager_name, "gd": g.away_club_goals - g.home_club_goals,
                      "sotd": g.AST - g.HST})
    t = pd.concat([h, a]).sort_values(["club", "date"]).reset_index(drop=True)
    t["pts"] = np.select([t.gd > 0, t.gd == 0], [3, 1], 0)
    t["md"] = t.groupby(["club", "season"]).cumcount() + 1
    return t


def events(t):
    rows = []
    for (club, season), d in t.groupby(["club", "season"]):
        d = d.sort_values("date")
        first = d.manager.iloc[0]
        moved = d.index[(d.manager != first) & d.manager.notna()]
        if len(moved) == 0:
            continue
        md = int(d.loc[moved[0], "md"])
        if md - 1 >= W and len(d) - md + 1 >= W:
            rows.append(dict(league=d.league.iloc[0], season=season, club=club, club_name=d.club_name.iloc[0], md=md,
                             old=first, new=d.loc[moved[0], "manager"], date=d.loc[moved[0], "date"]))
    return pd.DataFrame(rows)


def window_means(d, md, col):
    pre = d[(d.md >= md - W) & (d.md < md)][col]
    post = d[(d.md >= md) & (d.md < md + W)][col]
    return pre.mean(), post.mean()


def main():
    tm, fd = transfermarkt(), football_data()
    t = team_matches(join(tm, fd))
    ev = events(t)
    changed = set(zip(ev.club, ev.season))
    by = {k: d for k, d in t.groupby(["club", "season"])}
    # spread of 10-match form across all club-seasons, for standardising the matching distance
    roll = t.groupby(["club", "season"])[["pts", "sotd"]].transform(lambda x: x.rolling(W).mean())
    global SD_PTS, SD_SOTD
    SD_PTS, SD_SOTD = roll.pts.std(), roll.sotd.std()
    rows = []
    for e in ev.itertuples():
        d = by[(e.club, e.season)]
        r = dict(e._asdict())
        for col in ["sotd", "gd", "pts"]:
            pre, post = window_means(d, e.md, col)
            r[f"{col}_pre"], r[f"{col}_post"] = pre, post
        # controls: same league (any season in range), a club-season with no manager change, at the same matchday,
        # closest on the pre-period form that triggers sackings: points and shots-on-target difference (standardised)
        cands = []
        for (club, season), dc in by.items():
            if dc.league.iloc[0] != e.league or (club, season) in changed or (club, season) == (e.club, e.season):
                continue
            if dc.md.max() < e.md + W - 1:
                continue
            cands.append((club, season, window_means(dc, e.md, "pts")[0], window_means(dc, e.md, "sotd")[0],
                          window_means(dc, e.md, "gd")[0]))
        cands = pd.DataFrame(cands, columns=["club", "season", "pts", "sotd", "gd"]).dropna()
        cands["dist"] = np.hypot((cands.pts - r["pts_pre"]) / SD_PTS, (cands.sotd - r["sotd_pre"]) / SD_SOTD)
        ctrl = cands.nsmallest(N_CONTROLS, "dist")
        for col in ["sotd", "gd", "pts"]:
            ch = [np.subtract(*window_means(by[(c.club, c.season)], e.md, col)[::-1]) for c in ctrl.itertuples()]
            r[f"{col}_ctrl_change"] = float(np.mean(ch)) if ch else np.nan
            r[f"ctrl_pre_{col}"] = float(ctrl[col].mean())
        rows.append(r)
    res = pd.DataFrame(rows).dropna(subset=["sotd_pre", "sotd_post", "sotd_ctrl_change"])
    for col in ["sotd", "gd", "pts"]:
        res[f"{col}_naive"] = res[f"{col}_post"] - res[f"{col}_pre"]
        res[f"{col}_effect"] = res[f"{col}_naive"] - res[f"{col}_ctrl_change"]
    res.to_csv(os.path.join(OUT, "pooled_events.csv"), index=False)

    rng = np.random.default_rng(SEED)
    lines = [f"n_events={len(res)}", f"leagues={','.join(LEAGUES)}", f"seasons={SEASONS[0]}-{SEASONS[-1] + 1}",
             f"window={W}"] + [f"pre_{c}_treated={res[c + '_pre'].mean():.3f} controls={res['ctrl_pre_' + c].mean():.3f}" for c in ["pts", "gd", "sotd"]]
    for col in ["sotd", "gd", "pts"]:
        for kind in ["naive", "ctrl_change", "effect"]:
            v = res[f"{col}_{kind}"].values
            boot = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            lines.append(f"{col}_{kind}={v.mean():.3f} ci=[{lo:.3f},{hi:.3f}]")
        lines.append(f"{col}_share_improved_naive={(res[f'{col}_naive'] > 0).mean():.3f}")
    # power: smallest effect detectable at 80% power, alpha 0.05 two-sided, given the spread of event effects
    se = res.sotd_effect.std(ddof=1) / np.sqrt(len(res))
    lines.append(f"sotd_effect_se={se:.3f}")
    lines.append(f"sotd_mde_80pct={2.8 * se:.3f}")
    open(os.path.join(OUT, "pooled_key_metrics.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
