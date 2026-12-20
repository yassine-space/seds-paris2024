"""Descriptive analytics for the dashboard tabs.

NOTE for the presentation: this module is ANALYTICS (KPIs, maps, profiles,
efficiency insight). The ML models that solve problems live in
ml_problems.py. Keeping that distinction explicit is the point.
"""
import numpy as np
import pandas as pd

from ml_problems import TEAM_SPORTS

CONTINENT = {}
for _c, _codes in {
    "Europe": "FRA GBR GER ITA NED ESP HUN NOR SWE IRL DEN BEL SUI AUT POL CZE SVK CRO SRB SLO GRE POR FIN ROU BUL UKR BLR GEO ARM AZE TUR EST LAT LTU ISL LUX MLT CYP ALB MKD MNE BIH KOS MDA AND LIE MON SMR AIN",
    "Asia": "CHN JPN KOR PRK IND INA THA MAS PHI VIE SGP HKG TPE MGL KAZ UZB KGZ TJK TKM IRI IRQ QAT UAE BRN JOR LBN PAK BAN SRI NEP CAM LAO MYA BRU AFG YEM OMA KSA KUW ISR PLE TLS MDV BHU",
    "North America": "USA CAN MEX CUB JAM DOM PUR TTO BAH BAR GRN LCA DMA ATG BLZ CRI PAN GUA HON ESA NCA HAI GUY SUR VIN SKN",
    "South America": "BRA ARG COL CHI PER ECU VEN URY PAR BOL",
    "Africa": "KEN ETH RSA EGY MAR ALG TUN NGR GHA CIV CMR SEN UGA TAN ZAM ZIM BOT NAM MOZ ANG COD MAD MRI SEY CPV GAB GUI BEN TOG RWA BDI SSD SOM DJI ERI LBR SLE GAM GBS MTN MLI BFA NER TCD CAF COG GNQ STP COM LBY SDN SWZ LSO MWI",
    "Oceania": "AUS NZL FIJ PNG SAM TGA VAN SOL KIR NRU PLW MHL FSM TUV COK GUM ASA",
}.items():
    for _code in _codes.split():
        CONTINENT[_code] = _c


def country_table(data):
    """Delegation shape + medals per country (analytics insight tab)."""
    a = data["athletes"].copy()
    a["is_team"] = a["sport"].isin(TEAM_SPORTS)
    rows = []
    for (code, country), g in a.groupby(["country_code", "country"]):
        shares = g["sport"].value_counts(normalize=True)
        rows.append({"country_code": code, "country": country,
                     "continent": CONTINENT.get(code, "Other"),
                     "n_athletes": len(g), "n_sports": g["sport"].nunique(),
                     "pct_women": (g["gender"] == "Female").mean(),
                     "avg_age": g["age"].mean(), "team_share": g["is_team"].mean(),
                     "top3_share": shares.head(3).sum()})
    df = pd.DataFrame(rows).merge(
        data["medals_total"][["country_code", "Gold Medal", "Silver Medal",
                              "Bronze Medal", "Total"]],
        on="country_code", how="left")
    for c in ["Gold Medal", "Silver Medal", "Bronze Medal", "Total"]:
        df[c] = df[c].fillna(0)
    df["efficiency"] = df["Total"] / df["n_athletes"] * 100
    return df.sort_values("Total", ascending=False).reset_index(drop=True)


def hidden_gems(data, shrinkage_k=15.0):
    """Country x sport medals-per-athlete, shrunk toward the sport average."""
    cs = (data["athletes"].groupby(["country_code", "country", "sport"])
          .size().rename("athletes").reset_index())
    mm = (data["medals"].groupby(["country_code", "discipline"]).size()
          .rename("medals").reset_index().rename(columns={"discipline": "sport"}))
    cs = cs.merge(mm, on=["country_code", "sport"], how="left")
    cs["medals"] = cs["medals"].fillna(0)
    global_rate = cs.groupby("sport").apply(
        lambda d: d["medals"].sum() / d["athletes"].sum(), include_groups=False)
    cs["global_rate"] = cs["sport"].map(global_rate)
    cs["raw_rate"] = cs["medals"] / cs["athletes"]
    cs["shrunk_rate"] = ((cs["medals"] + shrinkage_k * cs["global_rate"])
                         / (cs["athletes"] + shrinkage_k))
    cs["uplift"] = cs["shrunk_rate"] / cs["global_rate"] - 1
    return cs.sort_values("shrunk_rate", ascending=False).reset_index(drop=True)
