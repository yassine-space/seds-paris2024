"""SEDS Paris 2024 — 4 analytics tabs + 2 problem-solving ML models.

Analytics (descriptive, not ML):
  Global filters (Country, Sport, Medal Type) update all analytics tabs.
  Tab 1 Overview & KPIs, Tab 2 Global & Continental, Tab 3 Athletes,
  Tab 4 Schedule & Venues.
ML (solves two problems):
  Model 1 athlete medal prediction (funding decision), PR-AUC 0.707.
  Model 2 discipline + event -> ranked gold countries, top-1 0.277.
Monitoring: every prediction is logged to logs/inference.csv.

Run: python app.py
Needs: models/model1_athlete_medal.pkl, models/model2_gold_country.pkl,
       data/model2_event_country.csv, data/athletes.csv, data/medals.csv,
       data/events.csv, data/schedules.csv, data/venues.csv
"""

import ast
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import joblib

try:
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn=None, **kwargs):
        return fn if fn else (lambda f: f)


@gpu(duration=10)
def gpu_check():
    return "ok"
import pandas as pd
import plotly.express as px
import os
# ---------------------------------------------------------------- load assets
m1 = joblib.load("models/model1_athlete_medal.pkl")
m2 = joblib.load("models/model2_gold_country.pkl")
df2 = pd.read_csv("data/model2_event_country.csv")
athletes = pd.read_csv("data/athletes.csv", low_memory=False)
medals = pd.read_csv("data/medals.csv", low_memory=False)
events_df = pd.read_csv("data/events.csv", low_memory=False)
schedules = pd.read_csv("data/schedules.csv", low_memory=False)
venues = pd.read_csv("data/venues.csv", low_memory=False)

schedules["start_date"] = pd.to_datetime(
    schedules["start_date"], errors="coerce", utc=True).dt.tz_localize(None)
schedules["end_date"] = pd.to_datetime(
    schedules["end_date"], errors="coerce", utc=True).dt.tz_localize(None)
athletes["birth_date"] = pd.to_datetime(athletes["birth_date"], errors="coerce")
athletes["age"] = (pd.Timestamp("2024-07-26") - athletes["birth_date"]).dt.days / 365.25


def parse_list(x):
    try:
        v = ast.literal_eval(x)
        return v if isinstance(v, list) else []
    except Exception:
        return []


athletes["sport"] = athletes["disciplines"].apply(
    lambda x: parse_list(x)[0] if parse_list(x) else None)

LOG_PATH = Path("logs/inference.csv")


def log_inference(model_name, inputs, output, latency_ms):
    LOG_PATH.parent.mkdir(exist_ok=True)
    new_file = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp_utc", "model", "inputs", "output", "latency_ms"])
        writer.writerow([datetime.now(timezone.utc).isoformat(), model_name,
                         str(inputs), str(output), round(latency_ms, 1)])


# ------------------------------------------------------------- global filters
def filter_medals(countries, sports_sel, medal_types):
    data = medals.copy()
    if countries:
        data = data[data["country"].isin(countries)]
    if sports_sel:
        data = data[data["discipline"].isin(sports_sel)]
    if medal_types:
        data = data[data["medal_type"].isin(medal_types)]
    return data


def filter_athletes(countries, sports_sel):
    data = athletes.copy()
    if countries:
        data = data[data["country"].isin(countries)]
    if sports_sel:
        data = data[data["sport"].isin(sports_sel)]
    return data


# ------------------------------------------------------------------ Tab 1
def tab1_overview(countries, sports_sel, medal_types):
    data = filter_medals(countries, sports_sel, medal_types)
    ath = filter_athletes(countries, sports_sel)
    ev = events_df
    if sports_sel and "discipline" in ev.columns:
        ev = ev[ev["discipline"].isin(sports_sel)]
    kpis = (f"Athletes: {len(ath):,} | Countries: {ath['country_code'].nunique()} | "
            f"Sports: {ath['sport'].nunique()} | Medals shown: {len(data):,} | "
            f"Events: {len(ev):,}")
    donut_data = data["medal_type"].value_counts().reset_index()
    donut_data.columns = ["medal_type", "count"]
    donut = px.pie(donut_data, names="medal_type", values="count", hole=0.45,
                   title="Medal distribution")
    top10 = (data.groupby("country").size().sort_values(ascending=False)
             .head(10).reset_index(name="medals"))
    bar = px.bar(top10, x="medals", y="country", orientation="h",
                 title="Top 10 medal standings")
    bar.update_layout(yaxis={"categoryorder": "total ascending"})
    return kpis, donut, bar


# ------------------------------------------------------------------ Tab 2
# IOC code -> ISO-3 code for the choropleth (only codes that differ)
ISO_FIX = {"GER": "DEU", "NED": "NLD", "SUI": "CHE", "DEN": "DNK", "POR": "PRT",
           "GRE": "GRC", "CRO": "HRV", "BUL": "BGR", "ROU": "ROU", "LTU": "LTU",
           "LAT": "LVA", "EST": "EST", "SVK": "SVK", "SLO": "SVN", "CZE": "CZE",
           "POL": "POL", "HUN": "HUN", "AUT": "AUT", "BEL": "BEL", "ESP": "ESP",
           "ITA": "ITA", "FRA": "FRA", "GBR": "GBR", "IRL": "IRL", "NOR": "NOR",
           "SWE": "SWE", "FIN": "FIN", "ISL": "ISL", "UKR": "UKR", "SRB": "SRB",
           "MNE": "MNE", "GEO": "GEO", "ARM": "ARM", "AZE": "AZE", "KAZ": "KAZ",
           "UZB": "UZB", "KGZ": "KGZ", "TJK": "TJK", "MGL": "MNG", "CHN": "CHN",
           "JPN": "JPN", "KOR": "KOR", "PRK": "PRK", "TPE": "TWN", "HKG": "HKG",
           "IND": "IND", "PAK": "PAK", "THA": "THA", "VIE": "VNM", "INA": "IDN",
           "MAS": "MYS", "PHI": "PHL", "SGP": "SGP", "IRI": "IRN", "IRQ": "IRQ",
           "ISR": "ISR", "JOR": "JOR", "LBN": "LBN", "QAT": "QAT", "BRN": "BHR",
           "KSA": "SAU", "UAE": "ARE", "TUR": "TUR", "EGY": "EGY", "MAR": "MAR",
           "ALG": "DZA", "TUN": "TUN", "KEN": "KEN", "ETH": "ETH", "UGA": "UGA",
           "RSA": "ZAF", "NGR": "NGA", "GHA": "GHA", "CIV": "CIV", "CMR": "CMR",
           "USA": "USA", "CAN": "CAN", "MEX": "MEX", "BRA": "BRA", "ARG": "ARG",
           "CHI": "CHL", "COL": "COL", "PER": "PER", "VEN": "VEN", "ECU": "ECU",
           "URU": "URY", "PAR": "PRY", "DOM": "DOM", "CUB": "CUB", "JAM": "JAM",
           "TTO": "TTO", "PUR": "PRI", "GUA": "GTM", "AUS": "AUS", "NZL": "NZL",
           "FIJ": "FJI", "CPV": "CPV", "MDA": "MDA", "ALB": "ALB", "KOS": "XKX",
           "AIN": "RUS", "EOR": "GRC", "STP": "STP", "BOT": "BWA", "ZAM": "ZMB"}

CONTINENT = {}
for _c in ["FRA", "GBR", "GER", "ITA", "NED", "ESP", "HUN", "ROU", "POL", "UKR",
           "CZE", "DEN", "IRL", "NOR", "SWE", "BEL", "SUI", "AUT", "GRE", "POR",
           "CRO", "BUL", "SRB", "SVK", "SLO", "LTU", "LAT", "EST", "FIN", "ISL",
           "MDA", "ALB", "KOS", "MNE", "GEO", "ARM", "AZE", "TUR", "AIN"]:
    CONTINENT[_c] = "Europe"
for _c in ["CHN", "JPN", "KOR", "PRK", "TPE", "HKG", "IND", "THA", "VIE", "INA",
           "MAS", "PHI", "SGP", "IRI", "IRQ", "ISR", "JOR", "LBN", "QAT", "BRN",
           "KAZ", "UZB", "KGZ", "TJK", "MGL", "PAK"]:
    CONTINENT[_c] = "Asia"
for _c in ["KEN", "ETH", "UGA", "RSA", "EGY", "MAR", "ALG", "TUN", "NGR", "GHA",
           "CIV", "CMR", "BOT", "ZAM", "CPV", "STP"]:
    CONTINENT[_c] = "Africa"
for _c in ["USA", "CAN", "MEX", "DOM", "CUB", "JAM", "TTO", "PUR", "GUA"]:
    CONTINENT[_c] = "North America"
for _c in ["BRA", "ARG", "CHI", "COL", "PER", "VEN", "ECU", "URU", "PAR"]:
    CONTINENT[_c] = "South America"
for _c in ["AUS", "NZL", "FIJ"]:
    CONTINENT[_c] = "Oceania"


def tab2_global(countries, sports_sel, medal_types):
    data = filter_medals(countries, sports_sel, medal_types).copy()
    by_country = (data.groupby(["country", "country_code"]).size()
                  .reset_index(name="medals"))
    by_country["iso3"] = by_country["country_code"].map(
        lambda c: ISO_FIX.get(c, c))
    choropleth = px.choropleth(
        by_country, locations="iso3", color="medals", hover_name="country",
        color_continuous_scale="Viridis", title="Medals by country")
    data["continent"] = data["country_code"].map(CONTINENT).fillna("Other")
    hierarchy = px.sunburst(
        data, path=["continent", "country", "discipline"],
        title="Medal hierarchy: Continent -> Country -> Sport")
    grouped = (data.groupby(["continent", "medal_type"]).size()
               .reset_index(name="medals"))
    comparison = px.bar(grouped, x="continent", y="medals", color="medal_type",
                        barmode="group", title="Medals by continent and type")
    return choropleth, hierarchy, comparison


# ------------------------------------------------------------------ Tab 3
def athlete_profile(search):
    if not search:
        return "Type an athlete name, for example: Marchand"
    hits = athletes[athletes["name"].str.contains(search, case=False, na=False)]
    if hits.empty:
        return f"No athlete found for '{search}'."
    a = hits.iloc[0]
    height = f"{a['height']:.0f} cm" if pd.notna(a["height"]) and a["height"] > 0 else "unknown"
    weight = f"{a['weight']:.0f} kg" if pd.notna(a["weight"]) and a["weight"] > 0 else "unknown"
    coach = a["coach"] if pd.notna(a["coach"]) else "unknown"
    return (f"## {a['name']}\n"
            f"- **Country (NOC):** {a['country']} ({a['country_code']})\n"
            f"- **Gender:** {a['gender']} | **Age at Games:** {a['age']:.1f}\n"
            f"- **Height:** {height} | **Weight:** {weight}\n"
            f"- **Coach:** {coach}\n"
            f"- **Disciplines:** {', '.join(parse_list(a['disciplines']))}\n"
            f"- **Events:** {', '.join(parse_list(a['events']))}\n"
            f"- **Profile image:** not provided in the dataset")


def tab3_distributions(countries, sports_sel, medal_types):
    data = filter_athletes(countries, sports_sel)
    age_data = data[(data["age"] >= 10) & (data["age"] <= 75)]
    violin = px.violin(age_data, x="gender", y="age", box=True, points=False,
                       title="Athlete age distribution by gender")
    gender_counts = data["gender"].value_counts().reset_index()
    gender_counts.columns = ["gender", "athletes"]
    gender_bar = px.bar(gender_counts, x="gender", y="athletes",
                        title="Gender distribution")
    return violin, gender_bar


# ------------------------------------------------------------------ Tab 4
# venues.csv has no coordinates; approximate locations added manually.
VENUE_COORDS = {
    "Aquatics Centre": (48.9244, 2.3597), "Bercy Arena": (48.8386, 2.3786),
    "Bordeaux Stadium": (44.8976, -0.5615), "Champ de Mars Arena": (48.8530, 2.3010),
    "Château de Versailles": (48.8014, 2.1204),
    "Chateauroux Shooting Centre": (46.8600, 1.7200),
    "Eiffel Tower Stadium": (48.8550, 2.2980), "Elancourt Hill": (48.7760, 1.9660),
    "Geoffroy-Guichard Stadium": (45.4607, 4.3903),
    "Grand Palais": (48.8661, 2.3125), "Hôtel de Ville": (48.8566, 2.3522),
    "Invalides": (48.8550, 2.3120), "La Beaujoire Stadium": (47.2558, -1.5250),
    "La Concorde": (48.8656, 2.3212),
    "Le Bourget Sport Climbing Venue": (48.9390, 2.4270),
    "Golf National": (48.7530, 2.0760), "Lyon Stadium": (45.7653, 4.9820),
    "Marseille Marina": (43.2700, 5.3700), "Marseille Stadium": (43.2698, 5.3959),
    "Nice Stadium": (43.7053, 7.1927), "North Paris Arena": (48.9430, 2.3630),
    "Parc des Princes": (48.8414, 2.2530),
    "Paris La Defense Arena": (48.8956, 2.2297),
    "Pierre Mauroy Stadium": (50.6119, 3.1305),
    "Pont Alexandre III": (48.8639, 2.3136),
    "Porte de La Chapelle Arena": (48.8995, 2.3610),
    "Stade Roland-Garros": (48.8470, 2.2490),
    "Saint-Quentin-en-Yvelines BMX Stadium": (48.7890, 2.0340),
    "Saint-Quentin-en-Yvelines Velodrome": (48.7870, 2.0330),
    "South Paris Arena": (48.8310, 2.2860), "Stade de France": (48.9244, 2.3601),
    "Teahupo'o, Tahiti": (-17.8500, -149.2500), "Trocadéro": (48.8629, 2.2876),
    "Vaires-sur-Marne Nautical Stadium": (48.8630, 2.6310),
    "Yves-du-Manoir Stadium": (48.9290, 2.2450),
}


def tab4_schedule(countries, sports_sel, medal_types):
    data = schedules.copy()
    if sports_sel:
        data = data[data["discipline"].isin(sports_sel)]
    data = data.dropna(subset=["start_date", "end_date"]).head(120).copy()
    data["event_medal"] = data["event_medal"].astype(str)
    gantt = px.timeline(
        data, x_start="start_date", x_end="end_date", y="discipline",
        color="event_medal", hover_data=["event", "phase", "venue"],
        title="Event schedule timeline (first 120 sessions)")
    gantt.update_yaxes(autorange="reversed")
    venue_data = venues.copy()
    venue_data["lat"] = venue_data["venue"].map(lambda v: VENUE_COORDS.get(v, (None, None))[0])
    venue_data["lon"] = venue_data["venue"].map(lambda v: VENUE_COORDS.get(v, (None, None))[1])
    venue_data = venue_data.dropna(subset=["lat", "lon"])
    # New Plotly renamed scatter_mapbox -> scatter_map; support both.
    scatter_map = getattr(px, "scatter_map", None) or px.scatter_mapbox
    venue_map = scatter_map(
        venue_data, lat="lat", lon="lon", hover_name="venue",
        hover_data=["sports"], zoom=4, height=520,
        title="Olympic venues (Paris and host cities)")
    try:
        venue_map.update_layout(map_style="open-street-map")
    except Exception:
        venue_map.update_layout(mapbox_style="open-street-map")
    return gantt, venue_map


# --------------------------------------------------------------------- model 1
def predict_athlete(age, age_diff, gender, n_events,
                    delegation_size, squad_size, sport_size, height_diff):
    start = time.perf_counter()
    row = pd.DataFrame([{
        "age": age, "age_diff": age_diff,
        "is_female": 1 if gender == "Female" else 0,
        "n_events": n_events, "delegation_size": delegation_size,
        "squad_size": squad_size, "sport_size": sport_size,
        "height_diff": height_diff, "height_known": 1,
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

    gr.Markdown("### Global filters — they update all analytics tabs")
    with gr.Row():
        country_filter = gr.Dropdown(
            sorted(medals["country"].dropna().unique()),
            multiselect=True, label="Country (NOC)")
        sport_filter = gr.Dropdown(
            sorted(medals["discipline"].dropna().unique()),
            multiselect=True, label="Sport")
        medal_filter = gr.CheckboxGroup(
            ["Gold Medal", "Silver Medal", "Bronze Medal"],
            value=["Gold Medal", "Silver Medal", "Bronze Medal"],
            label="Medal type")
    filters = [country_filter, sport_filter, medal_filter]

    with gr.Tab("Tab 1: Overview & KPIs"):
        gr.Markdown("Descriptive analytics — not the ML model.")
        kpi_out = gr.Textbox(label="KPIs")
        with gr.Row():
            donut_out = gr.Plot(label="Medal distribution")
            chart_out = gr.Plot(label="Top 10 medal standings")
        gr.Button("Update Tab 1").click(tab1_overview, filters,
                                        [kpi_out, donut_out, chart_out])
        demo.load(tab1_overview, filters, [kpi_out, donut_out, chart_out])

    with gr.Tab("Tab 2: Global & Continental"):
        map_out = gr.Plot(label="Medals by country")
        hierarchy_out = gr.Plot(label="Medal hierarchy")
        comparison_out = gr.Plot(label="Continent comparison")
        gr.Button("Update Tab 2").click(
            tab2_global, filters, [map_out, hierarchy_out, comparison_out])
        demo.load(tab2_global, filters, [map_out, hierarchy_out, comparison_out])

    with gr.Tab("Tab 3: Athlete Profiles"):
        search_in = gr.Textbox(label="Athlete search", placeholder="Marchand")
        profile_out = gr.Markdown()
        gr.Button("Search athlete").click(athlete_profile, search_in, profile_out)
        with gr.Row():
            violin_out = gr.Plot(label="Age distribution")
            gender_out = gr.Plot(label="Gender distribution")
        gr.Button("Update distributions").click(
            tab3_distributions, filters, [violin_out, gender_out])
        demo.load(tab3_distributions, filters, [violin_out, gender_out])

    with gr.Tab("Tab 4: Schedule & Venues"):
        gantt_out = gr.Plot(label="Event schedule")
        venue_out = gr.Plot(label="Venue map")
        gr.Button("Update Tab 4").click(tab4_schedule, filters,
                                        [gantt_out, venue_out])
        demo.load(tab4_schedule, filters, [gantt_out, venue_out])

    with gr.Tab("ML Model 1: Athlete medal prediction"):
        gr.Markdown("**Problem:** a small federation cannot fund every athlete. "
                    "Who should they fund?\n\n"
                    "Random Forest after W&B sweep: PR-AUC 0.707, "
                    "ROC-AUC 0.868, precision 0.825 (test set).")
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
                    "Random Forest after W&B sweep: top-1 accuracy 0.277, "
                    "top-3 accuracy 0.400 on 65 unseen test events "
                    "(random guessing: about 0.05 / 0.15).")
        sport_in = gr.Dropdown(sports, value=default_sport, label="Discipline")
        event_in = gr.Dropdown(default_events, value=default_event, label="Event")
        sport_in.change(events_for, inputs=sport_in, outputs=event_in)
        out2 = gr.Dataframe(label="Ranked countries by gold-medal probability")
        gr.Button("Predict gold country").click(
            predict_gold, [sport_in, event_in], out2)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",
                server_port=int(os.environ.get("PORT", 7860)))
