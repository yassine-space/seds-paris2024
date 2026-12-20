"""SEDS Paris 2024 — analytics dashboard + two problem-solving ML models.

Model 1: athlete medal prediction (funding decision for a small federation).
Model 2: discipline + event -> ranked gold-medal countries (event preview).

Run:  python app.py
Needs: models/model1_athlete_medal.pkl, models/model2_gold_country.pkl,
       data/model2_event_country.csv, data/medals.csv, data/athletes.csv
"""

import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd
import plotly.express as px

# ---------------------------------------------------------------- load assets
m1 = joblib.load("models/model1_athlete_medal.pkl")   # {"model": ..., "features": [...]}
m2 = joblib.load("models/model2_gold_country.pkl")
df2 = pd.read_csv("data/model2_event_country.csv")    # one row per event x country
medals = pd.read_csv("data/medals.csv", low_memory=False)
athletes = pd.read_csv("data/athletes.csv", low_memory=False)

LOG_PATH = Path("logs/inference.csv")


def log_inference(model_name, inputs, output, latency_ms):
    """Monitoring: append every prediction to logs/inference.csv."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    new_file = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp_utc", "model", "inputs", "output", "latency_ms"])
        writer.writerow([datetime.now(timezone.utc).isoformat(), model_name,
                         str(inputs), str(output), round(latency_ms, 1)])


# ------------------------------------------------------------------- analytics
def analytics_overview(medal_type):
    data = medals if medal_type == "All" else medals[medals["medal_type"] == medal_type]
    top10 = (data.groupby("country").size().sort_values(ascending=False)
             .head(10).reset_index(name="medals"))
    fig = px.bar(top10, x="medals", y="country", orientation="h",
                 title=f"Top 10 countries — {medal_type} medals")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    kpis = (f"Athletes: {len(athletes):,} | Countries: {athletes['country_code'].nunique()} | "
            f"Medals shown: {len(data):,}")
    return kpis, fig


# --------------------------------------------------------------------- model 1
def predict_athlete(age, age_diff, gender, n_events,
                    delegation_size, squad_size, sport_size, height_diff):
    start = time.perf_counter()
    row = pd.DataFrame([{
        "age": age,
        "age_diff": age_diff,
        "is_female": 1 if gender == "Female" else 0,
        "n_events": n_events,
        "delegation_size": delegation_size,
        "squad_size": squad_size,
        "sport_size": sport_size,
        "height_diff": height_diff,
        "height_known": 1,
    }])[m1["features"]]
    proba = float(m1["model"].predict_proba(row)[0, 1])
    band = ("Priority funding" if proba >= 0.5
            else "Watch list" if proba >= 0.25 else "Long shot")
    result = f"Medal probability: {proba:.1%}\nDecision: {band}"
    log_inference("model1_athlete_medal",
                  {"age": age, "gender": gender, "n_events": n_events,
                   "delegation_size": delegation_size, "squad_size": squad_size},
                  result, (time.perf_counter() - start) * 1000)
    return result


# --------------------------------------------------------------------- model 2
def events_for(sport):
    ev = sorted(df2[df2["sport"] == sport]["event"].dropna().unique())
    return gr.update(choices=ev, value=ev[0] if ev else None)


def predict_gold(sport, event):
    start = time.perf_counter()
    rows = df2[(df2["sport"] == sport) & (df2["event"] == event)].copy()
    if rows.empty:
        return pd.DataFrame({"message": ["Event not found for this discipline."]})
    x_rows = rows[m2["features"]].copy()
    x_rows["mean_height"] = x_rows["mean_height"].fillna(df2["mean_height"].median())
    rows["gold_probability"] = m2["model"].predict_proba(x_rows.fillna(0))[:, 1]
    out = rows.sort_values("gold_probability", ascending=False).head(10).copy()
    out["gold_probability"] = (out["gold_probability"] * 100).round(1).astype(str) + "%"
    result = out[["country", "gold_probability"]].reset_index(drop=True)
    log_inference("model2_gold_country", {"sport": sport, "event": event},
                  result.iloc[0].to_dict(), (time.perf_counter() - start) * 1000)
    return result


# -------------------------------------------------------------------------- UI
sports = sorted(df2["sport"].dropna().unique())
default_sport = "Swimming" if "Swimming" in sports else sports[0]
default_events = sorted(df2[df2["sport"] == default_sport]["event"].dropna().unique())
default_event = ("Men's 100m Freestyle" if "Men's 100m Freestyle" in default_events
                 else default_events[0])

with gr.Blocks(title="SEDS Paris 2024") as demo:
    gr.Markdown("# SEDS Paris 2024\n"
                "Analytics describes the Games. **ML solves two problems.**")

    with gr.Tab("Analytics: Overview"):
        gr.Markdown("Descriptive analytics — this tab describes the Games, "
                    "it is not the ML model.")
        medal_in = gr.Dropdown(
            ["All", "Gold Medal", "Silver Medal", "Bronze Medal"],
            value="All", label="Medal type filter")
        kpi_out = gr.Textbox(label="KPIs")
        chart_out = gr.Plot(label="Top 10 medal standings")
        gr.Button("Update").click(analytics_overview, medal_in, [kpi_out, chart_out])
        demo.load(analytics_overview, medal_in, [kpi_out, chart_out])

    with gr.Tab("ML Model 1: Athlete medal prediction"):
        gr.Markdown("**Problem:** a small federation cannot fund every athlete. "
                    "Who should they fund?\n\n"
                    "Random Forest, PR-AUC 0.670, ROC-AUC 0.860 (test set).")
        inputs = [
            gr.Slider(14, 45, 24, label="Age"),
            gr.Slider(0, 15, 2, label="Age difference from sport typical (years)"),
            gr.Radio(["Female", "Male"], value="Female", label="Gender"),
            gr.Slider(1, 8, 1, step=1, label="Events entered"),
            gr.Slider(1, 650, 40, step=1, label="Delegation size (country athletes)"),
            gr.Slider(1, 60, 8, step=1, label="Squad size in this sport"),
            gr.Slider(20, 1200, 300, step=1, label="Athletes in this sport"),
            gr.Slider(-25, 25, 0, label="Height diff vs sport typical (cm)"),
        ]
        out1 = gr.Textbox(label="Prediction")
        gr.Button("Predict").click(predict_athlete, inputs, out1)

    with gr.Tab("ML Model 2: Gold-medal country"):
        gr.Markdown("**Problem:** before an event, which country will win gold?\n\n"
                    "Random Forest, top-1 accuracy 0.262, top-3 accuracy 0.477 "
                    "on 65 unseen test events (random guessing: about 0.05 / 0.15).")
        sport_in = gr.Dropdown(sports, value=default_sport, label="Discipline")
        event_in = gr.Dropdown(default_events, value=default_event, label="Event")
        sport_in.change(events_for, inputs=sport_in, outputs=event_in)
        out2 = gr.Dataframe(label="Ranked countries by gold-medal probability")
        gr.Button("Predict gold country").click(
            predict_gold, [sport_in, event_in], out2)

if __name__ == "__main__":
    demo.launch()
