"""Pull the transfer sentences for the pre-registered January signings from Wikipedia (MediaWiki API),
so every signing date in signings.csv traces to a source. Chosen BEFORE looking at any results:
six high-profile Premier League January-window signings, 2018-2023."""
import json
import re
import time
from pathlib import Path
import requests

PLAYERS = {
    "Virgil van Dijk": "Liverpool", "Pierre-Emerick Aubameyang": "Arsenal", "Bruno Fernandes": "Man United",
    "Luis Díaz (footballer, born 1997)": "Liverpool", "Dejan Kulusevski": "Tottenham", "Enzo Fernández": "Chelsea",
}
API = "https://en.wikipedia.org/w/api.php"
H = {"User-Agent": "sports-data-portfolio/1.0 (research script)"}
out = {}
for title, club in PLAYERS.items():
    for attempt in range(6):
        r = requests.get(API, params={"action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
                                      "redirects": 1, "format": "json"}, headers=H, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    text = page.get("extract", "")
    hits = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
            if re.search(r"January|February", s) and re.search(r"sign|transfer|joined|loan|fee|completed", s, re.I)]
    out[page["title"]] = {"club": club, "source": "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_"),
                          "sentences": hits[:8]}
    print("==", page["title"]); [print("  -", h[:260]) for h in hits[:8]]
    time.sleep(3)
Path(__file__).with_name("outputs").mkdir(exist_ok=True)
json.dump(out, open(Path(__file__).with_name("outputs") / "signing_sources.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
