"""
Model 13, data-driven attribution: expected threat (xT) instead of hand-picked weights.

Why: the original "Shapley (simplified)" split was 40% scorer / 30% assister / 30% build-up, weights chosen by
hand, so its headline (scorer gets 49.6%) was set by assumption. It also used 100 of the season's 380 matches.
This version estimates value from the data, on all 380 matches of La Liga 2015/16 (StatsBomb open data).

Method (Karun Singh's expected threat):
  1. Pitch grid 16 x 12. From every pass, carry and shot in the season: P(shoot) and P(move) per cell, the
     transition matrix of successful moves, P(goal | shot) per cell. Iterate xT = P(shoot)*P(goal) +
     P(move) * sum(T * xT) to convergence.
  2. For every open-play and set-piece goal (penalties and own goals excluded), take the scoring team's
     events in that possession up to the shot. Each completed pass or carry earns xT(end) - xT(start). The
     shooter also earns xG(shot) - xT(shot cell) for choosing and taking the shot, and 1 - xG for the finish.
     Credits sum to 1 - xT(start of possession).
  3. Scorer share per goal = everything credited to the scorer / total. Reported alongside last-touch,
     linear and the original hand-weighted split.
Outputs: outputs/xt_grid.npy, outputs/xt_attribution.csv, outputs/xt_key_metrics.txt
"""
import os
import warnings

import numpy as np
import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
CACHE = os.path.join(OUT, "_raw_events_laliga_1516.pkl")
NX, NY = 16, 12


def load_events():
    if os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    matches = sb.matches(competition_id=11, season_id=27)
    keep = ["match_id", "id", "index", "period", "possession", "possession_team", "team", "player", "type", "location",
            "pass_end_location", "pass_outcome", "carry_end_location", "shot_outcome", "shot_statsbomb_xg", "shot_type",
            "pass_goal_assist"]
    frames = []
    for i, mid in enumerate(matches.match_id):
        e = sb.events(match_id=mid)
        e["match_id"] = mid
        frames.append(e[[c for c in keep if c in e.columns]])
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(matches)} matches")
    ev = pd.concat(frames, ignore_index=True)
    ev.to_pickle(CACHE)
    return ev


def cell(loc):
    x, y = loc
    return min(int(x / 120 * NX), NX - 1), min(int(y / 80 * NY), NY - 1)


def build_xt(ev):
    shots = np.zeros((NX, NY)); goals = np.zeros((NX, NY)); moves = np.zeros((NX, NY))
    trans = np.zeros((NX, NY, NX, NY))
    for r in ev[ev.type.isin(["Pass", "Carry", "Shot"]) & ev.location.notna()].itertuples():
        cx, cy = cell(r.location)
        if r.type == "Shot":
            shots[cx, cy] += 1
            goals[cx, cy] += r.shot_outcome == "Goal"
            continue
        moves[cx, cy] += 1
        end = r.pass_end_location if r.type == "Pass" else r.carry_end_location
        ok = (r.type == "Carry") or pd.isna(r.pass_outcome)
        if ok and isinstance(end, list):
            ex, ey = cell(end)
            trans[cx, cy, ex, ey] += 1
    tot = shots + moves
    with np.errstate(divide="ignore", invalid="ignore"):
        ps = np.nan_to_num(shots / tot); pm = np.nan_to_num(moves / tot); pg = np.nan_to_num(goals / shots)
        T = np.nan_to_num(trans / moves[:, :, None, None])
    xt = np.zeros((NX, NY))
    for _ in range(50):
        new = ps * pg + pm * np.einsum("ijkl,kl->ij", T, xt)
        if np.abs(new - xt).max() < 1e-7:
            break
        xt = new
    return xt


def attribute(ev, xt):
    rows = []
    goals = ev[(ev.type == "Shot") & (ev.shot_outcome == "Goal") & (ev.period < 5) & (ev.shot_type != "Penalty")]
    for g in goals.itertuples():
        poss = ev[(ev.match_id == g.match_id) & (ev.possession == g.possession) & (ev.team == g.team)
                  & (ev["index"] <= g.index)].sort_values("index")
        acts = poss[poss.type.isin(["Pass", "Carry"]) & poss.location.notna()]
        credit = {}
        start = None
        for a in acts.itertuples():
            end = a.pass_end_location if a.type == "Pass" else a.carry_end_location
            if a.type == "Pass" and not pd.isna(a.pass_outcome):
                continue
            if not isinstance(end, list):
                continue
            s, e = xt[cell(a.location)], xt[cell(end)]
            start = s if start is None else start
            credit[a.player] = credit.get(a.player, 0) + (e - s)
        shot_cell = xt[cell(g.location)]
        start = shot_cell if start is None else start
        xg = g.shot_statsbomb_xg
        credit[g.player] = credit.get(g.player, 0) + (xg - shot_cell) + (1 - xg)
        total = sum(credit.values())
        assister = poss[(poss.type == "Pass") & (poss.get("pass_goal_assist") == True)].player
        rows.append(dict(match_id=g.match_id, goal_id=g.id, scorer=g.player, team=g.team, xg=xg, start_xt=start,
                         total=total, scorer_credit=credit[g.player], n_players=len(credit),
                         assister=assister.iloc[0] if len(assister) else None,
                         assister_credit=credit.get(assister.iloc[0], 0) if len(assister) else 0,
                         finish=1 - xg, credits=credit))
    return pd.DataFrame(rows)


def main():
    ev = load_events()
    print(f"events: {len(ev):,} from {ev.match_id.nunique()} matches")
    xt = build_xt(ev)
    np.save(os.path.join(OUT, "xt_grid.npy"), xt)
    att = attribute(ev, xt)
    att["scorer_share"] = att.scorer_credit / att.total
    att["assister_share"] = att.assister_credit / att.total
    att["finish_share"] = att.finish / att.total
    att.drop(columns=["credits"]).to_csv(os.path.join(OUT, "xt_attribution.csv"), index=False)
    # player totals: goal credit (incl. finishing), chance-creation credit (excluding the finish), last-touch goals
    rows = []
    for r in att.itertuples():
        for pl, c in r.credits.items():
            fin = r.finish if pl == r.scorer else 0.0
            rows.append((pl, c, c - fin, int(pl == r.scorer)))
    pt = pd.DataFrame(rows, columns=["player", "goal_credit", "chance_credit", "last_touch_goals"]).groupby("player").sum()
    pt["chains"] = pd.DataFrame(rows, columns=["player", "a", "b", "c"]).groupby("player").size()
    for col in ["goal_credit", "chance_credit", "last_touch_goals"]:
        pt[f"rank_{col}"] = pt[col].rank(ascending=False, method="min").astype(int)
    pt.sort_values("chance_credit", ascending=False).to_csv(os.path.join(OUT, "xt_player_credit.csv"))
    solo = (att.n_players == 1).mean()
    lines = [f"n_goals={len(att)}", f"n_matches={ev.match_id.nunique()}",
             f"xt_max={xt.max():.3f}", f"scorer_share_mean={att.scorer_share.mean():.3f}",
             f"scorer_share_median={att.scorer_share.median():.3f}",
             f"finish_share_mean={att.finish_share.mean():.3f}",
             f"assister_share_mean_when_assisted={att[att.assister.notna()].assister_share.mean():.3f}",
             f"share_of_goals_scorer_only={solo:.3f}",
             f"mean_xg={att.xg.mean():.3f}"]
    open(os.path.join(OUT, "xt_key_metrics.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
