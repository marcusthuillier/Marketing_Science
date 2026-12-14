"""Major international tournaments inside each Ballon d'Or voting window, from Wikipedia (squads + knockout results).

Why: the first version of model 19 used club football only and blamed its biggest misses (Modric 2018, Chiellini
2021, Messi 2023) on the data having no tournaments. The tournaments were obtainable, so this adds them.

Tournaments (World Cup, Euro, Copa America, Africa Cup of Nations) by award year:
  2016: Euro 2016, Copa America Centenario      2017: AFCON 2017
  2018: World Cup 2018                          2019: Copa America 2019, AFCON 2019
  2021: Euro 2020 (played 2021), Copa America 2021
  2022: AFCON 2021 (played Jan-Feb 2022)        2023: World Cup 2022
For each tournament: every squad member and how far his nation went. Stage: 1 group exit, 2 round of 16,
3 quarter-final, 4 semi-final, 5 runner-up, 6 winner.

Output: outputs/tournament_squads.csv (award_year, tournament, country, player, stage, source).
Run: python fetch_tournaments.py
"""
import os
import re
import time

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
H = {"User-Agent": "sports-data-portfolio/1.0 (research script)"}
TOURNAMENTS = [
    (2016, "UEFA Euro 2016"), (2016, "Copa América Centenario"), (2017, "2017 Africa Cup of Nations"),
    (2018, "2018 FIFA World Cup"), (2019, "2019 Copa América"), (2019, "2019 Africa Cup of Nations"),
    (2021, "UEFA Euro 2020"), (2021, "2021 Copa América"), (2022, "2021 Africa Cup of Nations"),
    (2023, "2022 FIFA World Cup"),
]
ROUNDS = [("round of 16", 2), ("quarter", 3), ("semi", 4), ("third", 4), ("final", 5)]


def wikitext(title):
    for attempt in range(6):
        r = requests.get("https://en.wikipedia.org/w/api.php",
                         params={"action": "parse", "page": title, "prop": "wikitext", "format": "json", "redirects": 1},
                         headers=H, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()
    j = r.json()
    if "parse" not in j:
        raise SystemExit(f"page not found: {title}")
    return j["parse"]["wikitext"]["*"]


def link_name(s):
    """[[Philippe Coutinho|Coutinho]] -> Philippe Coutinho; strips '(footballer, born 1988)'."""
    m = re.search(r"\[\[([^\]|]+)", s)
    name = m.group(1) if m else s
    return re.sub(r"\s*\(.*?\)", "", name).strip()


def squads(title):
    text = wikitext(title + " squads")
    rows = []
    for sec in re.split(r"\n===\s*", text)[1:]:
        country = sec.split("===")[0].strip()
        body = sec.split("===", 1)[1] if "===" in sec else ""
        for line in body.splitlines():
            if "player" not in line or "name" not in line:
                continue
            m = re.search(r"\|\s*name\s*=\s*(.*?)\s*\|\s*(?:age|caps|club|goals|pos|no)\s*=", line)
            if not m:
                continue
            v = m.group(1)
            if "[[" in v:                                  # [[Name]], {{sort|key|[[Name]]}}
                rows.append((country, link_name(v)))
            elif "sortname" in v:                          # {{sortname|First|Last|Link target}}
                p = [x.strip() for x in v.strip("{}").split("|")[1:] if "=" not in x]
                target = p[2] if len(p) > 2 and p[2] and p[2].lower() != "nolink" else f"{p[0]} {p[1]}"
                rows.append((country, re.sub(r"\s*\(.*?\)", "", target).strip()))
    return pd.DataFrame(rows, columns=["country", "player"]).drop_duplicates()


def stages(title):
    """Stage reached per country. Rounds are the level-2 sections of the knockout page; each match is a
    level-3 'A vs B' heading under its round (the match box itself is sometimes transcluded from elsewhere)."""
    text = wikitext(title + " knockout stage")
    out, code_name, lvl = {}, {}, None
    parts = re.split(r"(?m)^(={2,4}[^=\n]+={2,4})\s*$", text)
    for head, body in zip(parts[1::2], parts[2::2]):
        h = head.strip()
        depth = len(h) - len(h.lstrip("="))
        name = h.strip("= ").lower()
        if depth == 2:
            lvl = next((v for k, v in ROUNDS if k in name), None)
            continue
        m = re.match(r"=+\s*(.+?)\s+vs\.?\s+(.+?)\s*=+$", h)
        if not m or lvl is None:
            continue
        a, b = m.group(1).strip(), m.group(2).strip()
        for c in (a, b):
            out[c] = max(out.get(c, 0), lvl)
        t1 = re.search(r"team1\s*=\s*\{\{[^}]*?\|([A-Z]{3})\s*[|}]", body)
        t2 = re.search(r"team2\s*=\s*\{\{[^}]*?\|([A-Z]{3})\s*[|}]", body)
        if t1 and t2:
            code_name[t1.group(1)], code_name[t2.group(1)] = a, b
    # the final is often on its own page: champion and runner-up from the tournament infobox
    info = wikitext(title)
    for field, val in (("runner_up", 5), ("champions", 6)):
        m = re.search(r"\|\s*" + field + r"\s*=\s*([^\n|}]+)", info)
        if not m:
            raise SystemExit(f"{title}: no {field} in infobox")
        v = re.sub(r"\{\{[^}]*?\|(?=[A-Z]{3})", "", m.group(1)).strip().strip("[]")
        v = code_name.get(v, v)
        if v not in out:
            raise SystemExit(f"{title}: {field} {v} not among knockout teams")
        out[v] = val
    return out


def main():
    rows = []
    for year, title in TOURNAMENTS:
        sq = squads(title)
        st = stages(title)
        unknown = sorted(set(st) - set(sq.country))
        if unknown:
            raise SystemExit(f"{title}: knockout teams not found among squad headings: {unknown}")
        sq["stage"] = sq.country.map(st).fillna(1).astype(int)       # in a squad, no knockout match = group exit
        sq["award_year"], sq["tournament"] = year, title
        sq["source"] = "https://en.wikipedia.org/wiki/" + (title + " squads").replace(" ", "_")
        rows.append(sq)
        champ = [c for c, s in st.items() if s == 6]
        print(f"{title:30s} {sq.country.nunique():2d} teams, {len(sq):4d} players, winner {champ}")
        time.sleep(1)
    out = pd.concat(rows)[["award_year", "tournament", "country", "player", "stage", "source"]]
    out.to_csv(os.path.join(OUT, "tournament_squads.csv"), index=False)
    print(f"saved {len(out)} rows")


if __name__ == "__main__":
    main()
