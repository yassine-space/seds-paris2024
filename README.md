# Paris 2024 Olympics — SEDS Mini-Project

**Team:** Chebourou Mohammed Yassine, Gasmia Taher Abdeljabar — Group 3

- **GitHub:** https://github.com/yassine-space/SEDS_Paris2024_Project
- **Weights & Biases:** https://forge.coreweave.com/wandb/ta-gasmia-institution-/seds-paris2024
- **Live Gradio app:** https://seds-paris2024.onrender.com/

## Idea

Our dashboard is analytics. Our ML solves two real problems.

## Analytics Dashboard

Global filters for Country (NOC), Sport, and Medal Type update all analytics tabs.

1. **Overview & KPIs** — athletes, countries, sports, medals, events, medal donut chart, Top 10 medal standings.
2. **Global & Continental Analysis** — choropleth map, Continent → Country → Sport hierarchy, grouped continent comparison.
3. **Athlete Profiles** — athlete search and profile card, age distribution, gender distribution.
4. **Schedule & Venues** — event schedule timeline and Olympic venue map.

## Problem 1 — Who should a small federation fund?

Binary classification: will this athlete win a medal?

Features known before the Games: age, age vs sport median, gender, events entered, delegation size, squad size, sport size, height vs sport/gender median, and whether height is known.

We compared Logistic Regression, Random Forest, XGBoost, and CatBoost in W&B. Random Forest won. After a 12-run W&B sweep and retraining:

- PR-AUC: **0.707**
- ROC-AUC: **0.868**
- Precision: **0.825**
- Medal base rate: **18.5%**

## Problem 2 — Which country wins gold in this event?

Input: discipline + event. Output: countries ranked by gold-medal probability.

One row represents one competing country in one event, including non-winners. The train/test split is grouped by event, so no event appears in both sets.

We compared Random Forest, XGBoost, and CatBoost in W&B. Random Forest won. After a W&B sweep and retraining:

- Top-1 accuracy: **0.277**
- Top-3 accuracy: **0.400**
- Test set: **65 unseen events**
- Random guessing: approximately **0.05 / 0.15**

## Data Decisions

- Height is missing for 54% of athletes, so it is never invented. Height difference is used when known, and missingness is flagged.
- Weight is dropped because it is missing for about 97% of athletes.
- No post-competition information is used as a feature, avoiding leakage.
- Country name is not used as a feature in Model 1.

## MLOps — Weights & Biases

W&B is used for:

- experiment tracking for every candidate model;
- hyperparameter sweeps;
- model artifacts: `model1-athlete-medal` and `model2-gold-country`;
- production model versions;
- inference logging from the Gradio app to `logs/inference.csv`.

## Deployment

The Gradio application is deployed on Render:

https://seds-paris2024.onrender.com/

Deployment requirements are separate from training requirements:

- `requirements.txt` contains only the packages needed to run the app.
- `requirements-training.txt` also includes XGBoost, CatBoost, and W&B for model training.

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

To reproduce model training, install the training requirements:

```bash
pip install -r requirements-training.txt
```
