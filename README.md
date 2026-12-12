# Sports Analytics Data Science Portfolio

**20 end-to-end models** across Marketing DS, Growth DS, and Product DS.  

---

## Portfolio Map

Every model uses real, cited data and includes at least one significance or robustness check. Each folder has
the code (`run_model_*.py` or notebook), `outputs/` (incl. `key_metrics.txt`), and the write-up (`medium_article.txt`,
`linkedin_post.txt`). Status: **Published** = live on Medium; **Written** = built, fact-checked, article ready.

| # | Model | Discipline | Method | Data | Status |
|---|-------|-----------|--------|------|--------|
| **Phase 1: Customer Fundamentals** |
| 01 | [NBA Player Archetypes](model_01_segmentation/) | Marketing DS | K-Means + UMAP, silhouette-selected K | nba_api | Published |
| 02 | [Premier League Fan Funnel](model_02_funnel_analysis/) | Growth DS | Funnel analysis, Pearson / chi-square | Instagram, PL attendance, Companies House | Published |
| 03 | [NBA Draft Cohort Retention](model_03_cohort_analysis/) | Growth DS | Cohort retention + LTV, ANOVA | nba_api | Published |
| 04 | [NBA Rotation Churn](model_04_churn_model/) | Marketing DS | XGBoost + SHAP | nba_api | Published |
| 05 | [MLB LTV + CAC by Channel](model_05_ltv_cac/) | Growth DS | Gradient boosting LTV, payback curves | Baseball Reference WAR + salaries via pybaseball | Published |
| 06 | [World Cup Winner Propensity](model_06_propensity_model/) | Marketing DS | L2 logistic regression, held-out 2022 | martj42 international results | Published |
| **Phase 2: Prediction & Discovery** |
| 07 | [NBA Career Survival](model_07_survival_analysis/) | Marketing DS | Kaplan-Meier + Cox PH, Schoenfeld test | nba_api | Published |
| 08 | [NBA Standings Forecasting](model_08_forecasting/) | Growth DS | Baseline vs ARIMA vs Pythagorean, paired t-test | nba_api | Published |
| 09 | [Player Similarity Recommender](model_09_recommender/) | Product DS | Cosine similarity + FAISS | FBref | Published |
| 10 | [NBA Trade Sentiment](model_10_sentiment_analysis/) | Marketing DS | VADER + DistilBERT, stacked event study | Google News RSS | Published |
| 11 | [Rookie Activation Threshold](model_11_activation_analysis/) | Product DS | LogReg + XGBoost + SHAP, threshold scan | nba_api | Written |
| 12 | [MLB Ticket Price Elasticity](model_12_pricing_model/) | Marketing DS | Log-log OLS, team fixed effects (HC3) | Team Marketing Report, Baseball Reference | Written |
| **Phase 3: Measurement & Causality** |
| 13 | [Goal Attribution](model_13_attribution_model/) | Marketing DS | Last-touch / linear / role-weighted (Shapley-style) | StatsBomb open data | Written |
| 14 | [Premier League MMM](model_14_mmm/) | Marketing DS | Adstock + saturation, Ridge, CV-chosen half-point, OLS significance | football-data.co.uk, Wikipedia stadium coordinates | Written |
| 15 | [Manager Changes: Causal Inference](model_15_causal_inference/) | Growth DS | Interrupted time series + CausalImpact, power analysis | StatsBomb open data | Written |
| 16 | [Transfer Incrementality](model_16_incrementality/) | Growth DS | Demeaned synthetic control + in-space placebos | football-data.co.uk, Wikipedia | Written |
| 17 | [Coaching-Change Uplift](model_17_uplift_model/) | Growth DS | IPW ATE + T-learner, Qini with permutation null | nba_api, Wikipedia | Written |
| 18 | [Squad Budget Optimization](model_18_budget_optimization/) | Growth DS | Hill curves + constrained optimizer, out-of-sample test | open Transfermarkt dataset | Written |
| **Phase 4: Product & Platform** |
| 19 | [Ballon d'Or Learning to Rank](model_19_search_ranking/) | Product DS | LightGBM LambdaRank, leave-one-year-out NDCG | Wikipedia, open Transfermarkt dataset | Written |
| 20 | [Passing Network Effects](model_20_network_effects/) | Product DS | networkx centrality + on/off ratings, clustered OLS | nba_api player tracking | Written |

Shared chart style for the series: `series_charts.py`.

---

## Skills Demonstrated

| Category | Tools / Methods |
|----------|----------------|
| **Languages** | Python 3.11 |
| **ML / Modeling** | scikit-learn, XGBoost, statsmodels, lifelines, PyMC |
| **NLP** | VADER, BERTopic, Hugging Face |
| **Causal Inference** | DiD, PSM, Synthetic Control, Uplift |
| **Visualization** | Plotly, Matplotlib, Seaborn, Streamlit |
| **Data** | nba_api, PRAW, pytrends, Football-Data.org, StatsBomb |

---

## Environment Setup

All models share a single conda environment:

```bash
conda env create -f model_01_segmentation/environment.yml
conda activate ds_portfolio
```

---

## Repo Structure

```
MarSci/
├── README.md                          ← You are here
└── model_01_segmentation/
    ├── README.md
    ├── environment.yml
    ├── requirements.txt
    ├── model_01_segmentation.ipynb

    └── outputs/
        ├── clustered_players.csv
        ├── umap_plot.html
        ├── cluster_profiles.png
        └── elbow_silhouette.png
```
