"""Data for model 20 (stats.nba.com via nba_api, cached per call so it can resume).
Seasons 2022-23 and 2023-24, regular season.
1. LeagueDashPlayerStats: every player's minutes/team (to pick players with >= 1,000 minutes).
2. PlayerDashPtPass: player-tracking passes made, per teammate (the passing network's edges).
3. TeamPlayerOnOffSummary: team offensive/defensive/net rating with each player on and off the court.
"""
import os
import time
import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerstats, playerdashptpass, teamplayeronoffsummary
from nba_api.stats.static import teams

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "outputs", "_raw")
os.makedirs(RAW, exist_ok=True)
SEASONS = ["2022-23", "2023-24"]
MIN_MINUTES = 1000


def cached(path, fn, tries=4):
    if os.path.exists(path):
        return pd.read_csv(path)
    for a in range(tries):
        try:
            df = fn()
            df.to_csv(path, index=False)
            time.sleep(0.7)
            return df
        except Exception as e:
            print("  retry", a, os.path.basename(path), str(e)[:80], flush=True)
            time.sleep(10 * (a + 1))
    return None


for s in SEASONS:
    ps = cached(os.path.join(RAW, f"players_{s}.csv"),
                lambda: leaguedashplayerstats.LeagueDashPlayerStats(season=s, timeout=90).get_data_frames()[0])
    ps = ps[ps.MIN >= MIN_MINUTES]
    print(s, len(ps), "players with >= 1000 minutes", flush=True)
    for i, r in enumerate(ps.itertuples()):
        cached(os.path.join(RAW, f"pass_{s}_{r.PLAYER_ID}_{r.TEAM_ID}.csv"),
               lambda: playerdashptpass.PlayerDashPtPass(player_id=r.PLAYER_ID, team_id=r.TEAM_ID, season=s,
                                                          timeout=90).get_data_frames()[0])
        if i % 50 == 0:
            print(" ", s, "pass", i, flush=True)
    for t in teams.get_teams():
        cached(os.path.join(RAW, f"onoff_{s}_{t['id']}.csv"),
               lambda: pd.concat([d.assign(part=k) for k, d in zip(["overall", "off", "on"],
                    teamplayeronoffsummary.TeamPlayerOnOffSummary(team_id=t["id"], season=s, timeout=90).get_data_frames())]))
    print(s, "on/off done", flush=True)
print("all done")
