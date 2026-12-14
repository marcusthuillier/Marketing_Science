"""Player-level tournament stats from StatsBomb open data, where it exists.

StatsBomb's free data has full event data for three of the tournaments inside the Ballon d'Or windows:
World Cup 2018 (award year 2018), Euro 2020 (2021) and World Cup 2022 (2023). Not covered: Euro 2016,
Copa America 2016/2019/2021, AFCON 2017/2019/2021. Those years get blank (unknown), not zero.

Per player: minutes, goals, assists, xG + xA (xA = xG of the shot a pass set up).
Output: outputs/_raw/statsbomb_tournament_players.csv
Run: python fetch_tournament_players.py
"""
import os
import warnings

import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "outputs", "_raw")
COMPS = [(2018, 43, 3, "2018 FIFA World Cup"), (2021, 55, 43, "UEFA Euro 2020"), (2023, 43, 106, "2022 FIFA World Cup")]


def minutes_from_lineup(lu):
    rows = []
    for team, df in lu.items():
        for r in df.itertuples():
            mins = 0.0
            for p in (r.positions or []):
                start = p.get("from") or "00:00"
                end = p.get("to")
                s = int(start.split(":")[0]) + int(start.split(":")[1]) / 60
                e = int(end.split(":")[0]) + int(end.split(":")[1]) / 60 if end else None
                mins += ((e if e is not None else 90.0) - s)
            rows.append((r.player_id, r.player_name, r.player_nickname, team, max(mins, 0)))
    return rows


def main():
    out = []
    for year, cid, sid, name in COMPS:
        matches = sb.matches(competition_id=cid, season_id=sid)
        print(f"{name}: {len(matches)} matches")
        for mid in matches.match_id:
            lu = sb.lineups(match_id=mid)
            m = pd.DataFrame(minutes_from_lineup(lu), columns=["player_id", "player_name", "nickname", "team", "minutes"])
            ev = sb.events(match_id=mid)
            shots = ev[(ev.type == "Shot") & (ev.period < 5)]          # period 5 = penalty shootout, not goals
            goals = shots[shots.shot_outcome == "Goal"].groupby("player_id").size()
            xg = shots.groupby("player_id").shot_statsbomb_xg.sum()
            key = (shots.dropna(subset=["shot_key_pass_id"]).groupby("shot_key_pass_id").shot_statsbomb_xg.sum()
                   if "shot_key_pass_id" in shots else pd.Series(dtype=float))
            passes = ev[ev.type == "Pass"]
            xa = passes[passes.id.isin(key.index)].assign(x=lambda d: d.id.map(key)).groupby("player_id").x.sum()
            ast = passes[passes.get("pass_goal_assist", pd.Series(False, index=passes.index)) == True].groupby("player_id").size()
            m["goals"] = m.player_id.map(goals).fillna(0)
            m["assists"] = m.player_id.map(ast).fillna(0)
            m["xg_xa"] = m.player_id.map(xg).fillna(0) + m.player_id.map(xa).fillna(0)
            m["award_year"], m["tournament"], m["match_id"] = year, name, mid
            out.append(m)
    d = pd.concat(out)
    agg = d.groupby(["award_year", "tournament", "player_id"]).agg(
        player_name=("player_name", "first"), nickname=("nickname", "first"), team=("team", "first"),
        minutes=("minutes", "sum"), goals=("goals", "sum"), assists=("assists", "sum"), xg_xa=("xg_xa", "sum")).reset_index()
    agg.to_csv(os.path.join(RAW, "statsbomb_tournament_players.csv"), index=False)
    print(f"saved {len(agg)} player-tournaments")
    print(agg.sort_values("xg_xa", ascending=False).head(8)[["tournament", "player_name", "minutes", "goals", "assists", "xg_xa"]].to_string(index=False))


if __name__ == "__main__":
    main()
