"""Data for model 19.
1. Ballon d'Or final rankings (rank, player, club, points) for 2015-2019 and 2021-2023 from each
   'YYYY Ballon d'Or' Wikipedia page (rendered HTML tables via the MediaWiki parse API). 2020 was cancelled.
2. Player appearances from the open Transfermarkt dataset (public R2 bucket of dcaribou/transfermarkt-datasets).
"""
import io
import os
import time
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
RAW = os.path.join(OUT, "_raw")
os.makedirs(RAW, exist_ok=True)
YEARS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023]
H = {"User-Agent": "sports-data-portfolio/1.0 (research script)"}


def ballon(year):
    title = f"{year} FIFA Ballon d'Or" if year == 2015 else f"{year} Ballon d'Or"
    for attempt in range(6):
        r = requests.get("https://en.wikipedia.org/w/api.php",
                         params={"action": "parse", "page": title, "prop": "text", "format": "json", "formatversion": 2, "redirects": 1},
                         headers=H, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()
    tables = pd.read_html(io.StringIO(r.json()["parse"]["text"]))
    for t in tables:
        cols = [str(c).lower() for c in (t.columns.get_level_values(-1) if isinstance(t.columns, pd.MultiIndex) else t.columns)]
        if any("rank" in c for c in cols) and any("player" in c for c in cols) and len(t) >= 20:
            t.columns = cols
            rank_c = next(c for c in cols if "rank" in c)
            player_c = next(c for c in cols if "player" in c)
            club_c = next((c for c in cols if "club" in c), None)
            pts_c = next((c for c in cols if "point" in c), None)
            out = pd.DataFrame({"year": year, "rank": pd.to_numeric(t[rank_c].astype(str).str.extract(r"(\d+)")[0], errors="coerce"),
                                "player": t[player_c].astype(str).str.replace(r"\[.*?\]", "", regex=True).str.strip(),
                                "club": t[club_c].astype(str) if club_c else "",
                                "points": pd.to_numeric(t[pts_c], errors="coerce") if pts_c else None,
                                "source": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")})
            return out.dropna(subset=["rank"])
    raise SystemExit(f"no ranking table found for {year}")


def main():
    rows = []
    for y in YEARS:
        b = ballon(y)
        print(y, len(b), b.head(3)[["rank", "player", "points"]].values.tolist())
        rows.append(b)
        time.sleep(3)
    pd.concat(rows).to_csv(os.path.join(OUT, "ballon_dor_rankings.csv"), index=False)
    base = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
    for f in ["appearances", "players", "player_valuations", "games", "clubs", "club_games"]:
        path = os.path.join(RAW, f + ".csv.gz")
        if not os.path.exists(path):
            r = requests.get(base + f + ".csv.gz", timeout=300)
            r.raise_for_status()
            open(path, "wb").write(r.content)
            print("downloaded", f, len(r.content))


if __name__ == "__main__":
    main()
