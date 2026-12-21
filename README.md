# Paris 2024 Olympics — SEDS Mini-Project

Team: [chebourou mohammed yassine ,gasmia taher abdeljabar group 3]
GitHub: [https://github.com/yassine-space/SEDS_Paris2024_Project] · W&B: [link] · Live app: [Hugging Face link]

## Idea
Our dashboard is analytics. Our ML solves two real problems.

## Problem 1 — Who should a small federation fund?
Binary classification: will this athlete win a medal?
Features known before the Games: age, age vs sport median, gender,
events entered, delegation size, squad size, sport size,
height vs sport/gender median, height known.
Compared Logistic Regression, Random Forest, XGBoost, CatBoost in W&B.
Random Forest won. After a 12-run W&B sweep and retraining:
PR-AUC 0.707, ROC-AUC 0.868, precision 0.825 (medal base rate 18.5%).

## Problem 2 — Which country wins gold in this event?
Input: discipline + event. Output: countries ranked by gold probability.
One row = one competing country in one event, including non-winners.
Train/test split grouped by event, so no event appears in both.
Compared Random Forest, XGBoost, CatBoost in W&B. Random Forest won.
After sweep + retraining: top-1 accuracy 0.277, top-3 0.400
on 65 unseen test events (random guessing ≈ 0.05 / 0.15).

## Data decisions
- Height missing for 54% of athletes: never invented; height difference
  used when known, missing flagged. Weight dropped (97% missing).
- No post-competition information used as features (no leakage).
- Country name not used as a feature in Model 1.

## MLOps (Weights & Biases)
Experiment tracking for every model, hyperparameter sweeps,
model artifacts (model1-athlete-medal, model2-gold-country),
inference logging from the Gradio app (logs/inference.csv).

## Run locally
pip install -r requirements.txt
python app.py