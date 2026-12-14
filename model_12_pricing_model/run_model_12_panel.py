"""
Model 12, longer panel: does within-team price variation identify elasticity with nine seasons instead of three?

Why: the original used three TMR snapshots (2011, 2013, 2015) and concluded "three time points per team is not
enough variation". More years were obtainable: Team Marketing Report's annual MLB Fan Cost Index PDFs for
2007-2012, 2014 and 2015 are archived (twinstrivia.com/wp-content/uploads/2013/02/). 2013 comes from the
original model's panel (ESPN's coverage of the 2013 TMR report).

Data
  Price: TMR average (non-premium) ticket price per team, 2007-2015.
  Home attendance, wins, postseason (clinched), home venue: MLB Stats API (statsapi.mlb.com).
  New stadium: first two seasons at a venue id the team did not use the season before (venue ids survive
  naming-rights renames).
Same specifications as the original: log attendance ~ log price + log win% + playoff + new stadium + year FE,
then + team FE. HC3 errors, and team-clustered errors for the panel.
Outputs: outputs/panel_2007_2015.csv, outputs/panel_key_metrics.txt
"""
import os
import re

import numpy as np
import pandas as pd
import requests
import statsmodels.formula.api as smf
from pypdf import PdfReader

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
TMR = os.path.join(OUT, "_raw_tmr")
YEARS = list(range(2007, 2016))
# TMR team names -> Lahman teamID
NAME = {"Arizona Diamondbacks": "ARI", "Atlanta Braves": "ATL", "Baltimore Orioles": "BAL", "Boston Red Sox": "BOS",
        "Chicago Cubs": "CHN", "Chicago White Sox": "CHA", "Cincinnati Reds": "CIN", "Cleveland Indians": "CLE",
        "Colorado Rockies": "COL", "Detroit Tigers": "DET", "Florida Marlins": "FLO", "Miami Marlins": "MIA",
        "Houston Astros": "HOU", "Kansas City Royals": "KCA", "Los Angeles Angels": "LAA",
        "Los Angeles Angels of Anaheim": "LAA", "Los Angeles Dodgers": "LAN", "Milwaukee Brewers": "MIL",
        "Minnesota Twins": "MIN", "New York Mets": "NYN", "New York Yankees": "NYA", "Oakland Athletics": "OAK",
        "Oakland A's": "OAK", "Philadelphia Phillies": "PHI", "Pittsburgh Pirates": "PIT", "San Diego Padres": "SDN",
        "San Francisco Giants": "SFN", "Seattle Mariners": "SEA", "St. Louis Cardinals": "SLN",
        "Tampa Bay Rays": "TBA", "Tampa Bay Devil Rays": "TBA", "Texas Rangers": "TEX", "Toronto Blue Jays": "TOR",
        "Washington Nationals": "WAS"}
FRANCHISE = {"FLO": "MIA", "ANA": "LAA"}          # one id per franchise across the panel


def tmr_prices():
    rows = []
    pat = re.compile(r"^([A-Z][A-Za-z.' ]+?)\d?\s+\$?(\d{1,3}\.\d\d)\s+(-?\d+\.\d)%")
    for y in YEARS:
        path = os.path.join(TMR, f"tmr_{y}.pdf")
        if not os.path.exists(path):
            continue
        text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        for line in text.splitlines():
            m = pat.match(line.strip())
            if m and m.group(1).strip() in NAME:
                rows.append((y, NAME[m.group(1).strip()], float(m.group(2))))
    d = pd.DataFrame(rows, columns=["year", "team", "price"]).drop_duplicates(["year", "team"])
    orig = pd.read_csv(os.path.join(OUT, "raw_panel_data.csv"))
    o13 = orig[orig.year == 2013][["year", "team", "avg_ticket_price"]].rename(columns={"avg_ticket_price": "price"})
    o13["team"] = o13.team.replace({"ANA": "LAA"})
    d = pd.concat([d, o13])
    d["team"] = d.team.replace(FRANCHISE)
    # cross-check against the original model's hand-entered 2011 and 2015 prices
    chk = orig[orig.year.isin([2011, 2015])].assign(team=lambda x: x.team.replace({"ANA": "LAA", "FLO": "MIA"})).merge(d, on=["year", "team"])
    print(f"cross-check vs original 2011/2015 prices: {len(chk)} matched, max abs diff ${(chk.avg_ticket_price - chk.price).abs().max():.2f}")
    return d


def mlb_api():
    """Attendance, record, postseason and home venue per team-season from MLB's Stats API (statsapi.mlb.com)."""
    path = os.path.join(OUT, "_raw_mlb_api_2006_2015.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    rows = []
    for y in range(2006, 2016):
        teams = requests.get("https://statsapi.mlb.com/api/v1/teams", params={"sportId": 1, "season": y}, timeout=60).json()["teams"]
        st = requests.get("https://statsapi.mlb.com/api/v1/standings",
                          params={"leagueId": "103,104", "season": y, "standingsTypes": "regularSeason"}, timeout=60).json()
        rec = {r["team"]["id"]: r for d in st["records"] for r in d["teamRecords"]}
        for t in teams:
            att = requests.get("https://statsapi.mlb.com/api/v1/attendance",
                               params={"teamId": t["id"], "leagueListId": "mlb_hist", "season": y}, timeout=60).json()["records"][0]
            r = rec[t["id"]]
            rows.append(dict(year=y, team_id=t["id"], nickname=t["teamName"], venue_id=t["venue"]["id"], venue=t["venue"]["name"],
                             attendance=att["attendanceTotalHome"], W=r["wins"], L=r["losses"],
                             playoff=int(bool(r.get("clinchIndicator")))))
    d = pd.DataFrame(rows)
    d.to_csv(path, index=False)
    return d


def main():
    price = tmr_prices()
    t = mlb_api().sort_values(["team_id", "year"])
    t["new_park"] = t.venue_id != t.groupby("team_id").venue_id.shift(1)
    t.loc[t.year == t.year.min(), "new_park"] = False
    t["new_stadium"] = (t.new_park | t.groupby("team_id").new_park.shift(1).fillna(False)).astype(int)
    print("new stadium seasons:", t[(t.new_stadium == 1)][["year", "nickname", "venue"]].values.tolist())
    t["win_pct"] = t.W / (t.W + t.L)
    # TMR names end with MLB's team nickname ("Boston Red Sox" -> "Red Sox"); original 2013 rows use Lahman codes
    code_nick = {v: k for k, v in NAME.items()}
    code_nick.update({"OAK": "Oakland Athletics", "TBA": "Tampa Bay Rays", "LAA": "Los Angeles Angels"})
    nick_id = t.drop_duplicates("nickname").set_index("nickname").team_id.to_dict()
    nick_id.update({"Devil Rays": nick_id.get("Rays")})
    def to_id(team):
        full = code_nick.get(team, team)
        hit = [n for n in nick_id if full.endswith(" " + n) or full == n]
        return nick_id[max(hit, key=len)] if hit else None
    price["team_id"] = price.team.map(lambda c: to_id({"MIA": "Miami Marlins", "LAA": "Los Angeles Angels"}.get(c, c)))
    if price.team_id.isna().any():
        raise SystemExit(f"unmapped teams: {price[price.team_id.isna()].team.unique()}")
    df = price.merge(t[["year", "team_id", "attendance", "win_pct", "playoff", "new_stadium"]], on=["year", "team_id"], how="inner")
    df["team"] = df.team_id.astype(str)
    df["log_attendance"], df["log_price"], df["log_win_pct"] = np.log(df.attendance), np.log(df.price), np.log(df.win_pct)
    df.to_csv(os.path.join(OUT, "panel_2007_2015.csv"), index=False)
    print(f"panel: {len(df)} team-seasons, {df.team.nunique()} teams, years {sorted(df.year.unique())}")

    f = "log_attendance ~ log_price + log_win_pct + playoff + new_stadium + C(year)"
    cs = smf.ols(f, df).fit(cov_type="HC3")
    fe = smf.ols(f + " + C(team)", df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.team)[0]})
    # within-team price variation actually available
    within_sd = df.groupby("team").log_price.std().mean()
    lines = [f"n_obs={len(df)}", f"n_teams={df.team.nunique()}", f"years={df.year.min()}-{df.year.max()}",
             f"n_seasons={df.year.nunique()}", f"mean_within_team_sd_log_price={within_sd:.3f}",
             f"cross_section_elasticity={cs.params['log_price']:.3f}", f"cross_section_p={cs.pvalues['log_price']:.4f}",
             f"within_team_elasticity={fe.params['log_price']:.3f}", f"within_team_p={fe.pvalues['log_price']:.4f}",
             f"within_team_ci=[{fe.conf_int().loc['log_price', 0]:.3f},{fe.conf_int().loc['log_price', 1]:.3f}]",
             f"within_team_win_elasticity={fe.params['log_win_pct']:.3f}", f"within_team_win_p={fe.pvalues['log_win_pct']:.4f}"]
    # lagged price: does last season's price predict this season's attendance (prices are set before the season)?
    df = df.sort_values(["team", "year"])
    df["d_log_att"] = df.groupby("team").log_attendance.diff()
    df["d_log_price"] = df.groupby("team").log_price.diff()
    df["d_log_win"] = df.groupby("team").log_win_pct.diff()
    df["lag_d_log_win"] = df.groupby("team").d_log_win.shift(1)
    fd = smf.ols("d_log_att ~ d_log_price + d_log_win + lag_d_log_win + C(year)", df.dropna(subset=["d_log_att", "d_log_price", "lag_d_log_win"])).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df.dropna(subset=["d_log_att", "d_log_price", "lag_d_log_win"]).team)[0]})
    lines += [f"first_diff_elasticity={fd.params['d_log_price']:.3f}", f"first_diff_p={fd.pvalues['d_log_price']:.4f}",
              f"first_diff_ci=[{fd.conf_int().loc['d_log_price', 0]:.3f},{fd.conf_int().loc['d_log_price', 1]:.3f}]",
              f"first_diff_n={int(fd.nobs)}"]
    open(os.path.join(OUT, "panel_key_metrics.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
