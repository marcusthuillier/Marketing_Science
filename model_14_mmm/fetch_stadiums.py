"""Fetch real stadium coordinates for every Premier League club in the 2015-16 to 2022-23 data,
from each stadium's Wikipedia article (MediaWiki API, prop=coordinates). Writes
outputs/stadium_coordinates.csv with the source page title for each row, so every distance traces
to a citable source instead of a hardcoded guess.

One ground per club (its home for most of the window). Known moves inside the window are London
or same-city moves of a few km (West Ham: Boleyn Ground -> London Stadium, 2016; Tottenham: White
Hart Lane -> Wembley -> Tottenham Hotspur Stadium, 2017-19), small next to inter-city travel.
"""
import csv
import time
from pathlib import Path
import requests

STADIUMS = {
    "Arsenal": "Emirates Stadium", "Aston Villa": "Villa Park", "Bournemouth": "Dean Court",
    "Brentford": "Brentford Community Stadium", "Brighton": "Falmer Stadium", "Burnley": "Turf Moor",
    "Cardiff": "Cardiff City Stadium", "Chelsea": "Stamford Bridge (stadium)", "Crystal Palace": "Selhurst Park",
    "Everton": "Goodison Park", "Fulham": "Craven Cottage", "Huddersfield": "Kirklees Stadium",
    "Hull": "MKM Stadium", "Leeds": "Elland Road", "Leicester": "King Power Stadium", "Liverpool": "Anfield",
    "Man City": "City of Manchester Stadium", "Man United": "Old Trafford", "Middlesbrough": "Riverside Stadium",
    "Newcastle": "St James' Park", "Norwich": "Carrow Road", "Nott'm Forest": "City Ground",
    "Sheffield United": "Bramall Lane", "Southampton": "St Mary's Stadium", "Stoke": "Bet365 Stadium",
    "Sunderland": "Stadium of Light", "Swansea": "Swansea.com Stadium", "Tottenham": "Tottenham Hotspur Stadium",
    "Watford": "Vicarage Road", "West Brom": "The Hawthorns", "West Ham": "London Stadium",
    "Wolves": "Molineux Stadium",
}
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "sports-data-portfolio/1.0 (research script)"}

rows = []
for attempt in range(8):
    r = requests.get(API, params={"action": "query", "prop": "coordinates", "titles": "|".join(STADIUMS.values()),
                                  "redirects": 1, "format": "json", "colimit": "max"}, headers=HEADERS, timeout=60)
    if r.status_code != 429:
        break
    wait = int(r.headers.get("Retry-After", 0) or 0) or 30 * (attempt + 1)
    print(f"rate limited, retrying in {wait}s", flush=True)
    time.sleep(wait)
r.raise_for_status()
q = r.json()["query"]
alias = {x["from"]: x["to"] for x in q.get("normalized", []) + q.get("redirects", [])}
pages = {p["title"]: p for p in q["pages"].values()}
for club, title in STADIUMS.items():
    t = title
    while t in alias:
        t = alias[t]
    page = pages[t]
    coords = page.get("coordinates")
    if not coords:
        raise SystemExit(f"No coordinates for {club}: {title}")
    rows.append({"team": club, "stadium": page["title"], "lat": coords[0]["lat"], "lon": coords[0]["lon"],
                 "source": f"https://en.wikipedia.org/wiki/{page['title'].replace(' ', '_')}"})
    print(f"{club:18s} {page['title']:32s} {coords[0]['lat']:.4f} {coords[0]['lon']:.4f}")

out = Path(__file__).resolve().parent / "outputs" / "stadium_coordinates.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["team", "stadium", "lat", "lon", "source"])
    w.writeheader()
    w.writerows(rows)
print("wrote", out, len(rows), "clubs")
