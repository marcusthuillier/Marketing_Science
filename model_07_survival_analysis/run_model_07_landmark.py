"""
Model 7, corrected: career survival without look-ahead or left-truncation.

What the original got wrong (audit 2026-12-13):
  1. Left truncation. Careers were counted from the first season in the data (1996-97), so A.C. Green (33 in
     1996-97) entered as a debutant. Fixed: only players whose first NBA season (NBA player index FROM_YEAR)
     is 1996-97 or later.
  2. Look-ahead. "Peak performance" was a player's best season over his whole career. Longer careers have
     more chances to post a high peak, so the covariate partly measures the outcome. Fixed with a landmark
     design: performance from the first two active seasons only, survival counted from there.
  3. Draft. The draft-history file was loaded but never used; "draft round" came from a name merge with
     missing values set to 3. Fixed: overall pick from NBA draft history by player id (undrafted = 61 + flag).
  4. "Most likely a much stronger protective effect early in a career": tested with a discrete-time hazard
     model (exit after each season) with an early-performance x late-career interaction.
Outputs: outputs/landmark_key_metrics.txt
"""
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
STATS = os.path.join(HERE, "..", "model_04_churn_model", "outputs", "raw_season_stats_extended.csv")
M11 = os.path.join(HERE, "..", "model_11_activation_analysis", "outputs")
MIN_GP, CENSOR, LATE = 20, 2025, 7
POSITIONS = ["PG", "SG", "SF", "PF", "C"]


def composite(d):
    return d.PTS + 1.2 * d.REB + 1.5 * d.AST


def build():
    s = pd.read_csv(STATS)
    s["YR"] = s.SEASON.str[:4].astype(int)
    idx = pd.read_csv(os.path.join(M11, "_nba_all_players.csv")).set_index("PERSON_ID")
    s["FROM_YEAR"] = s.PLAYER_ID.map(idx.FROM_YEAR.astype(int))
    a = s[(s.GP >= MIN_GP)].sort_values(["PLAYER_ID", "YR"])
    a["COMP"] = composite(a)
    car = a.groupby("PLAYER_ID").agg(name=("PLAYER_NAME", "first"), from_year=("FROM_YEAR", "first"), first=("YR", "min"),
                                     last=("YR", "max"), n=("YR", "count"), career_peak=("COMP", "max"))
    car["early_perf"] = a.groupby("PLAYER_ID").COMP.apply(lambda x: x.iloc[:2].max())
    n0 = len(car)
    car = car[car.from_year >= 1996]
    print(f"players with 20+ GP seasons: {n0}; after dropping pre-1996 debuts: {len(car)}")
    car = car[car.n >= 2].copy()
    dh = pd.read_csv(os.path.join(M11, "_nba_draft_history.csv"))
    dh = dh[dh.DRAFT_TYPE.fillna("Draft") == "Draft"].drop_duplicates("PERSON_ID", keep="last").set_index("PERSON_ID")
    car["pick"] = car.index.map(dh.OVERALL_PICK)
    car["undrafted"] = car.pick.isna().astype(int)
    car["log_pick"] = np.log(car.pick.fillna(61).clip(upper=61))
    pos = pd.read_csv(os.path.join(OUT, "player_positions.csv")).drop_duplicates("PLAYER_NAME").set_index("PLAYER_NAME")
    car["pos"] = car.name.map(pos.PLAYER_POSITION)
    car["height"] = car.name.map(pos.HEIGHT_IN)
    car = car[car.pos.isin(POSITIONS)].dropna(subset=["height"])
    car["event"] = (car["last"] < CENSOR).astype(int)
    car["duration_after_2"] = car.n - 2              # landmark: survival counted from the end of season 2
    return car, a


def cox(car, perf_col, duration_col):
    d = car[[duration_col, "event", perf_col, "log_pick", "undrafted", "height", "pos"]].copy()
    d = pd.concat([d.drop(columns="pos"), pd.get_dummies(d.pos, prefix="POS", drop_first=True).astype(float)], axis=1)
    d[[perf_col, "height", "log_pick"]] = StandardScaler().fit_transform(d[[perf_col, "height", "log_pick"]])
    d[duration_col] = d[duration_col].clip(lower=0.5)    # a career that ends right at the landmark exits at t = 0.5
    c = CoxPHFitter().fit(d, duration_col=duration_col, event_col="event")
    ph = proportional_hazard_test(c, d, time_transform="rank").summary
    return c, ph


def main():
    car, a = build()
    print(f"cohort: {len(car)} players, {car.event.sum()} careers ended")
    # original specification on the corrected sample (career peak, from debut) vs landmark (first two seasons)
    c_orig, ph_orig = cox(car, "career_peak", "n")
    c_land, ph_land = cox(car, "early_perf", "duration_after_2")
    lines = [f"n_players={len(car)}", f"n_events={int(car.event.sum())}",
             f"career_peak_hr={c_orig.hazard_ratios_['career_peak']:.3f}",
             f"career_peak_concordance={c_orig.concordance_index_:.3f}",
             f"early_perf_hr={c_land.hazard_ratios_['early_perf']:.3f}",
             f"early_perf_hr_ci=[{np.exp(c_land.confidence_intervals_.loc['early_perf']).iloc[0]:.3f},{np.exp(c_land.confidence_intervals_.loc['early_perf']).iloc[1]:.3f}]",
             f"early_perf_p={c_land.summary.loc['early_perf', 'p']:.2e}",
             f"landmark_concordance={c_land.concordance_index_:.3f}",
             f"log_pick_hr_landmark={c_land.hazard_ratios_['log_pick']:.3f}",
             f"log_pick_p_landmark={c_land.summary.loc['log_pick', 'p']:.4f}",
             f"undrafted_hr_landmark={c_land.hazard_ratios_['undrafted']:.3f}",
             f"undrafted_p_landmark={c_land.summary.loc['undrafted', 'p']:.4f}",
             f"ph_test_early_perf_p={ph_land.loc['early_perf', 'p']:.2e}",
             f"ph_test_career_peak_p={ph_orig.loc['career_peak', 'p']:.2e}"]
    # discrete-time hazard: one row per player-season from season 3 on; exit = that season was the last one
    rows = []
    for pid, r in car.iterrows():
        for t in range(3, int(r.n) + 1):
            rows.append(dict(t=t, exit=int(r.event == 1 and t == r.n), early=r.early_perf, log_pick=r.log_pick,
                             undrafted=r.undrafted, pid=pid))
    pt = pd.DataFrame(rows)
    pt["early_z"] = (pt.early - car.early_perf.mean()) / car.early_perf.std()
    pt["late"] = (pt.t >= LATE).astype(int)
    m = smf.logit("exit ~ early_z * late + log_pick + undrafted + C(t)", pt).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pt.pid})
    early_or = np.exp(m.params["early_z"])
    late_or = np.exp(m.params["early_z"] + m.params["early_z:late"])
    lines += [f"dt_rows={len(pt)}", f"dt_early_perf_or_seasons_3_to_{LATE - 1}={early_or:.3f}",
              f"dt_early_perf_or_seasons_{LATE}_plus={late_or:.3f}", f"dt_interaction_p={m.pvalues['early_z:late']:.2e}"]
    open(os.path.join(OUT, "landmark_key_metrics.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
