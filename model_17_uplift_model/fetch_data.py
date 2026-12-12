"""Data for model 17.
1. In-season NBA coaching changes, 2012-13 to 2022-23, parsed from each '<season> NBA season' Wikipedia page
   (the dated 'In-season' bullet sentences). Saved with the source sentence for every row.
2. Every player game log for those seasons from stats.nba.com via nba_api LeagueGameLog (one call per season).
"""
import json
import os
import re
import time
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2012, 2023)]
H = {"User-Agent": "sports-data-portfolio/1.0 (research script)"}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
EXIT = r"fired|relieved|parted ways|resigned|stepped down|dismissed|was let go"


def wiki_season(season):
    y1 = season[:4]
    title = f"{y1}–{season[5:]} NBA season"
    for attempt in range(6):
        r = requests.get("https://en.wikipedia.org/w/api.php",
                         params={"action": "parse", "page": title, "prop": "wikitext", "format": "json", "formatversion": 2},
                         headers=H, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()
    w = r.json()["parse"]["wikitext"]
    i = w.find("In-season====")
    seg = w[i: i + 12000] if i >= 0 else ""
    seg = seg[: seg.find("\n==", 20)] if "\n==" in seg[20:] else seg
    rows = []
    for line in seg.split("\n"):
        if not line.startswith("*"):
            continue
        clean = re.sub(r"<ref[^>]*?/>|<ref.*?</ref>", "", line)
        clean = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", clean).strip("* ").strip()
        m = re.search(rf"On ({MONTHS}) (\d{{1,2}}), (\d{{4}}), the ([A-Z][A-Za-z0-9 .]+?) ({EXIT})", clean)
        if m:
            rows.append({"season": season, "date": pd.Timestamp(f"{m.group(1)} {m.group(2)} {m.group(3)}").date().isoformat(),
                         "team_name": m.group(4).strip(), "sentence": clean[:300],
                         "source": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")})
    return rows


def main():
    changes = []
    for s in SEASONS:
        rows = wiki_season(s)
        print(s, len(rows), [f"{r['team_name']} {r['date']}" for r in rows])
        changes += rows
        time.sleep(3)
    pd.DataFrame(changes).to_csv(os.path.join(OUT, "coach_changes.csv"), index=False)

    from nba_api.stats.endpoints import leaguegamelog
    for s in SEASONS:
        path = os.path.join(OUT, f"_gamelog_{s}.csv")
        if os.path.exists(path):
            continue
        for attempt in range(4):
            try:
                g = leaguegamelog.LeagueGameLog(season=s, season_type_all_star="Regular Season",
                                                player_or_team_abbreviation="P", timeout=120).get_data_frames()[0]
                g.to_csv(path, index=False)
                print(s, "game logs", len(g))
                break
            except Exception as e:
                print(s, "retry", attempt, e)
                time.sleep(15)
        time.sleep(2)


if __name__ == "__main__":
    main()
