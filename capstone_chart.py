"""Capstone scorecard: all 20 models, what each found, classified by the strength of its result.
Clear   = the main question got a statistically supported or validated answer.
Partial = some of the answer held, some of it did not (or a key assumption failed).
Null    = the data could not answer the causal question asked.
Headlines are taken from each model's article / outputs/key_metrics.txt.
"""
from pathlib import Path
import series_charts as sc
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "Articles" / "images"
OUT.mkdir(parents=True, exist_ok=True)
ROWS = [
    ("01", "Segmentation", "Clear", "K-Means found a new pass-first guard archetype in the modern era"),
    ("02", "Funnel", "Clear", "Smaller clubs convert 9.2x more followers to season tickets (r = -0.63, p = 0.003)"),
    ("03", "Cohort retention", "Clear", "Draft classes differ for real (ANOVA p < 0.001); top-5 picks reach year 10 at 2.8x"),
    ("04", "Churn", "Clear", "XGBoost flags rotation exits, AUC 0.82; minutes decline is the strongest signal"),
    ("05", "LTV:CAC", "Clear", "Median MLB career returns 3.5x its salary in WAR; draft is the best channel"),
    ("06", "Propensity", "Clear", "Test AUC 0.968; ranked Spain first for 2026, and Spain won"),
    ("07", "Survival", "Partial", "Peak performance predicts career length (C = 0.82), but breaks the Cox assumption"),
    ("08", "Forecasting", "Clear", "ARIMA lost to a pace baseline; Pythagorean wins beat both (p = 0.004)"),
    ("09", "Recommender", "Clear", "Finds same-position players 2.1x more often than chance, never told positions"),
    ("10", "Sentiment", "Partial", "No single trade moved sentiment reliably; three pooled did (p <= 0.0025)"),
    ("11", "Activation", "Clear", "Debuting before 23 = 2.3x the rate of long careers; age beats every stat"),
    ("12", "Pricing", "Null", "Elasticity came out positive, then insignificant; observational data can't identify it"),
    ("13", "Attribution", "Clear", "Scorer's credit swings from 100% to 50% depending on the model"),
    ("14", "Mix model", "Partial", "Form and home advantage real; rest and travel null; saturation curve unidentifiable"),
    ("15", "Causal inference", "Null", "0 of 7 manager changes significant; would need ~184 matches each side"),
    ("16", "Incrementality", "Null", "No January signing beats the placebo clubs on the standard test"),
    ("17", "Uplift", "Null", "No average effect, and the uplift ranking does not beat random"),
    ("18", "Budget optimizer", "Partial", "Goalkeeper share matters a little (p = 0.012); the optimizer extrapolates wildly"),
    ("19", "Learning to rank", "Clear", "Beats market value and goals+assists (p = 0.03, 0.02); blind to tournaments"),
    ("20", "Network effects", "Partial", "Hubs lift offence slightly beyond their own stats (p = 0.002); not net rating"),
]
COL = {"Clear": sc.SERIES[0], "Partial": sc.SERIES[3], "Null": sc.SERIES[1]}

sc.style()
fig, ax = plt.subplots(figsize=(12, 9.2), dpi=200)
ax.axis("off")
PHASES = {"01": "Phase 1 · Customer fundamentals", "07": "Phase 2 · Prediction & discovery",
          "13": "Phase 3 · Measurement & causality", "19": "Phase 4 · Product & platform"}
y = len(ROWS) + len(PHASES)
for num, name, status, line in ROWS:
    if num in PHASES:
        ax.text(0.0, y - 0.1, PHASES[num], fontsize=9.5, color=sc.TEXT_2, va="center", style="italic")
        y -= 1
    ax.text(0.0, y, num, fontsize=10, color=sc.TEXT_2, va="center")
    ax.text(0.04, y, name, fontsize=10.5, color=sc.TEXT, va="center", fontweight="bold")
    ax.add_patch(plt.Rectangle((0.215, y - 0.32), 0.075, 0.64, color=COL[status], transform=ax.transData, clip_on=False))
    ax.text(0.2525, y, status, fontsize=9, color="white", va="center", ha="center", fontweight="bold")
    ax.text(0.31, y, line, fontsize=9.8, color=sc.TEXT, va="center")
    y -= 1
ax.set_xlim(0, 1)
ax.set_ylim(0.3, len(ROWS) + 4.6)
counts = {k: sum(r[2] == k for r in ROWS) for k in COL}
fig.suptitle("20 models: prediction mostly worked, causal measurement mostly didn't", x=0.01, ha="left",
             fontsize=15, fontweight="bold", color=sc.TEXT)
fig.text(0.01, 0.935, f"{counts['Clear']} clear results · {counts['Partial']} partial · {counts['Null']} nulls, "
                      "and all 4 nulls are causal questions", fontsize=10.5, color=sc.TEXT_2)
sc.source(fig, "Each headline from that model's write-up and outputs · real public data only, every result reported including nulls")
fig.tight_layout(rect=(0, 0.03, 1, 0.92))
fig.savefig(OUT / "capstone_scorecard.png", bbox_inches="tight", pad_inches=0.3)
print("saved", OUT / "capstone_scorecard.png", counts)
