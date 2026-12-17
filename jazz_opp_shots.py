import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from main import *

ROOT = Path(__file__).resolve().parent
PROCESSED_DATA = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
PLOTS = ROOT / "outputs" / "plots"
PROCESSED_DATA.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

shot_data["GAME_ID"] = shot_data["GAME_ID"].astype(str).str.zfill(10)

jazz_game_ids = set(
    shot_data.loc[shot_data["TEAM_NAME"] == "Utah Jazz", "GAME_ID"]
)

shot_data["IS_JAZZ_OPPONENT_SHOT"] = (
    shot_data["GAME_ID"].isin(jazz_game_ids)
    & (shot_data["TEAM_NAME"] != "Utah Jazz")
)

opponent_shots = shot_data.loc[shot_data["IS_JAZZ_OPPONENT_SHOT"] == True]

opponent_shots.to_csv(
    PROCESSED_DATA / "utah_jazz_opponent_shots.csv",
    index=False
)

# Summarize both what opponents choose to shoot and how efficiently they
# convert those attempts against Utah.  Keep shot type in the grouping so
# two and three point attempts are compared separately.
zone_columns = [
    "SHOT_ZONE_BASIC",
    "SHOT_ZONE_AREA",
    "SHOT_ZONE_RANGE",
    "SHOT_TYPE",
]

opponent_zone_efficiency = (
    opponent_shots
    .groupby(zone_columns, dropna=False)
    .agg(
        ATTEMPTS=("SHOT_MADE_FLAG", "count"),
        MAKES=("SHOT_MADE_FLAG", "sum"),
        FG_PCT_ALLOWED=("SHOT_MADE_FLAG", "mean"),
    )
    .reset_index()
)
league_zone_efficiency = (
    shot_data
    .groupby(zone_columns, dropna=False)
    .agg(
        LEAGUE_FG_PCT=("SHOT_MADE_FLAG", "mean"),
    )
    .reset_index()
)
opponent_zone_efficiency = opponent_zone_efficiency.merge(
    league_zone_efficiency, on=zone_columns, how="left"
)
# FG_PCT columns are stored as proportions (0.35 means 35%).
opponent_zone_efficiency["LEAGUE_POINTS_PER_SHOT"] = (
    opponent_zone_efficiency["LEAGUE_FG_PCT"]
    * opponent_zone_efficiency["SHOT_TYPE"].map(
        {"2PT Field Goal": 2, "3PT Field Goal": 3}
    )
)
opponent_zone_efficiency["FG_PCT_VS_LEAGUE"] = (
    opponent_zone_efficiency["FG_PCT_ALLOWED"]
    - opponent_zone_efficiency["LEAGUE_FG_PCT"]
)
opponent_zone_efficiency["POINTS_PER_SHOT_ALLOWED"] = (
    opponent_zone_efficiency["FG_PCT_ALLOWED"]
    * opponent_zone_efficiency["SHOT_TYPE"].map(
        {"2PT Field Goal": 2, "3PT Field Goal": 3}
    )
)
opponent_zone_efficiency["POINTS_ALLOWED"] = (
    opponent_zone_efficiency["MAKES"]
    * opponent_zone_efficiency["SHOT_TYPE"].map(
        {"2PT Field Goal": 2, "3PT Field Goal": 3}
    )
)
opponent_zone_efficiency["SHOT_SELECTION_PCT"] = (
    opponent_zone_efficiency["ATTEMPTS"] / len(opponent_shots)
)
opponent_zone_efficiency = opponent_zone_efficiency.round(3)
opponent_zone_efficiency.to_csv(TABLES / "opponent_zone_efficiency.csv", index=False)

# Compare opponent and league scoring efficiency by broad zone. Points per
# shot accounts for the different value of twos and threes.
chart_data = (
    opponent_shots
    .groupby(["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_TYPE"], dropna=False)
    .agg(ATTEMPTS=("SHOT_MADE_FLAG", "count"), MAKES=("SHOT_MADE_FLAG", "sum"))
    .reset_index()
)
chart_data["POINTS_PER_SHOT_ALLOWED"] = (
    chart_data["MAKES"] / chart_data["ATTEMPTS"]
    * chart_data["SHOT_TYPE"].map({"2PT Field Goal": 2, "3PT Field Goal": 3})
)
league_chart = (
    shot_data
    .groupby(["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_TYPE"], dropna=False)
    .agg(LEAGUE_FG_PCT=("SHOT_MADE_FLAG", "mean"))
    .reset_index()
)
league_chart["LEAGUE_POINTS_PER_SHOT"] = (
    league_chart["LEAGUE_FG_PCT"]
    * league_chart["SHOT_TYPE"].map({"2PT Field Goal": 2, "3PT Field Goal": 3})
)
chart_data = chart_data.merge(
    league_chart[["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_TYPE", "LEAGUE_POINTS_PER_SHOT"]],
    on=["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_TYPE"], how="left"
)
chart_data["LABEL"] = (
    chart_data["SHOT_ZONE_BASIC"] + " — "
    + chart_data["SHOT_ZONE_AREA"] + " — "
    + chart_data["SHOT_TYPE"].str.replace(" Field Goal", "", regex=False)
)
chart_data = chart_data.sort_values("POINTS_PER_SHOT_ALLOWED")

fig, ax = plt.subplots(figsize=(11, max(5, len(chart_data) * 0.38)))
positions = range(len(chart_data))
bar_height = 0.38
ax.barh(
    [p - bar_height / 2 for p in positions], chart_data["POINTS_PER_SHOT_ALLOWED"],
    height=bar_height, label="Opponents vs Jazz", color="#F15A29"
)
ax.barh(
    [p + bar_height / 2 for p in positions], chart_data["LEAGUE_POINTS_PER_SHOT"],
    height=bar_height, label="League average", color="#777777"
)
ax.set_yticks(list(positions), chart_data["LABEL"])
ax.set_xlabel("Points per shot")
ax.set_title("Opponent Shot Efficiency Against the Jazz vs League Average")
ax.legend()
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(PLOTS / "opponent_shot_efficiency.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# Overall opponent results by team, useful for spotting who had the most
# success against the Jazz.
opponent_team_efficiency = (
    opponent_shots
    .groupby("TEAM_NAME", dropna=False)
    .agg(
        ATTEMPTS=("SHOT_MADE_FLAG", "count"),
        MAKES=("SHOT_MADE_FLAG", "sum"),
        FG_PCT_ALLOWED=("SHOT_MADE_FLAG", "mean"),
    )
    .reset_index()
)
opponent_team_efficiency["TOTAL_POINTS_ALLOWED"] = (
    opponent_shots.assign(
        POINTS=opponent_shots["SHOT_MADE_FLAG"]
        * opponent_shots["SHOT_TYPE"].map({"2PT Field Goal": 2, "3PT Field Goal": 3})
    )
    .groupby("TEAM_NAME")["POINTS"]
    .sum()
    .reindex(opponent_team_efficiency["TEAM_NAME"])
    .to_numpy()
)
opponent_team_efficiency["POINTS_PER_SHOT_ALLOWED"] = (
    opponent_team_efficiency["TOTAL_POINTS_ALLOWED"] / opponent_team_efficiency["ATTEMPTS"]
)
league_fg_pct = shot_data["SHOT_MADE_FLAG"].mean()
shot_points = shot_data["SHOT_TYPE"].map({"2PT Field Goal": 2, "3PT Field Goal": 3})
league_points_per_shot = (shot_data["SHOT_MADE_FLAG"] * shot_points).sum() / len(shot_data)
opponent_team_efficiency["LEAGUE_FG_PCT"] = league_fg_pct
opponent_team_efficiency["LEAGUE_POINTS_PER_SHOT"] = league_points_per_shot
opponent_team_efficiency["FG_PCT_VS_LEAGUE"] = (
    opponent_team_efficiency["FG_PCT_ALLOWED"] - league_fg_pct
)
opponent_team_efficiency["SHOT_SELECTION_PCT"] = (
    opponent_team_efficiency["ATTEMPTS"] / len(opponent_shots)
)
opponent_team_efficiency = opponent_team_efficiency.round(3)
opponent_team_efficiency.to_csv(TABLES / "opponent_team_efficiency.csv", index=False)


most_allowed_shot = opponent_zone_efficiency.loc[
    opponent_zone_efficiency["SHOT_SELECTION_PCT"].idxmax()
]

print(most_allowed_shot)
