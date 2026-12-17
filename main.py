import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "data" / "raw"
PROCESSED_DATA = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
PLOTS = ROOT / "outputs" / "plots"
for folder in (PROCESSED_DATA, TABLES, PLOTS):
    folder.mkdir(parents=True, exist_ok=True)

shot_data = pd.read_csv(RAW_DATA / "shot_chart_data.csv")

utah_jazz = shot_data[shot_data['TEAM_NAME'] == 'Utah Jazz']

utah_jazz.to_csv(PROCESSED_DATA / "utah_jazz_shot_data.csv", index=False)

jazz_shots = utah_jazz[['PLAYER_NAME', 'SHOT_ZONE_BASIC', 'SHOT_ZONE_AREA', 'SHOT_ZONE_RANGE', 'SHOT_MADE_FLAG', 'SHOT_TYPE']]

comparison_keys = [
    "SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_ZONE_RANGE", "SHOT_TYPE"
]

league_averages = (
    shot_data
    .groupby(comparison_keys)
    .agg(
        total_shots=("SHOT_MADE_FLAG", "count"),
        made_shots=("SHOT_MADE_FLAG", "sum"),
        FG_PCT=("SHOT_MADE_FLAG", "mean")
    )
    .reset_index()
)

zone_columns = ["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_ZONE_RANGE", "SHOT_TYPE"]

player_zone_attempts = (
    jazz_shots
    .groupby(["PLAYER_NAME", *zone_columns], as_index=False)
    .agg(
        total_shots=("SHOT_MADE_FLAG", "count"),
        made_shots=("SHOT_MADE_FLAG", "sum")
    )
)

player_zone_comparison = player_zone_attempts.merge(
    league_averages[zone_columns + ["FG_PCT"]].round(3),
    on=zone_columns,
    how="left"
)

player_zone_comparison["EXPECTED_POINTS"] = (player_zone_comparison["total_shots"] * player_zone_comparison["FG_PCT"] * player_zone_comparison.apply(
    lambda row: 3 if row["SHOT_TYPE"] == "3PT Field Goal" else 2, axis=1)).round(3)

player_zone_comparison["POINTS_SCORED"] = (player_zone_comparison["made_shots"] * player_zone_comparison.apply(
    lambda row: 3 if row["SHOT_TYPE"] == "3PT Field Goal" else 2, axis=1)).round(3)

player_zone_comparison["POINTS_GAINED"]= (player_zone_comparison["POINTS_SCORED"] - player_zone_comparison["EXPECTED_POINTS"]).round(3)

player_zone_comparison = player_zone_comparison.sort_values(
    "POINTS_GAINED", ascending=False
)
player_zone_comparison.to_csv(TABLES / "player_zone_comparison.csv", index=False)

points_gained = {}

for player in player_zone_comparison["PLAYER_NAME"].unique():
    player_rows = player_zone_comparison.loc[
        player_zone_comparison["PLAYER_NAME"] == player
    ]
    total_points_gained = player_rows["POINTS_GAINED"].sum().round(3)
    points_gained[player] = total_points_gained


points_gained_df = pd.DataFrame(list(points_gained.items()), columns=["PLAYER_NAME", "TOTAL_POINTS_GAINED"])


games_played = (
    utah_jazz.groupby("PLAYER_NAME")["GAME_ID"]
    .nunique()
    .rename("GAMES_PLAYED")
    .reset_index()
)

points_gained_df = points_gained_df.merge(games_played, on="PLAYER_NAME")

points_gained_df["POINTS_GAINED_PER_GAME"] = (points_gained_df["TOTAL_POINTS_GAINED"] / points_gained_df["GAMES_PLAYED"]).round(3)

points_gained_df = points_gained_df.sort_values(
    "TOTAL_POINTS_GAINED", ascending=False
)
points_gained_df.to_csv(TABLES / "points_gained.csv", index=False)

# Compare Jazz shot efficiency with the league in each shot zone.
efficiency_zones = [
    "SHOT_ZONE_BASIC",
    "SHOT_ZONE_AREA",
    "SHOT_ZONE_RANGE",
    "SHOT_TYPE",
]
jazz_zone_efficiency = (
    utah_jazz.groupby(efficiency_zones, dropna=False)
    .agg(
        ATTEMPTS=("SHOT_MADE_FLAG", "count"),
        MAKES=("SHOT_MADE_FLAG", "sum"),
        JAZZ_FG_PCT=("SHOT_MADE_FLAG", "mean"),
    )
    .reset_index()
)
league_zone_efficiency = (
    shot_data.groupby(efficiency_zones, dropna=False)
    .agg(LEAGUE_FG_PCT=("SHOT_MADE_FLAG", "mean"))
    .reset_index()
)
jazz_zone_efficiency = jazz_zone_efficiency.merge(
    league_zone_efficiency, on=efficiency_zones, how="left"
)
jazz_zone_efficiency["SHOT_VALUE"] = jazz_zone_efficiency["SHOT_TYPE"].map(
    {"2PT Field Goal": 2, "3PT Field Goal": 3}
)
jazz_zone_efficiency["JAZZ_POINTS_PER_SHOT"] = (
    jazz_zone_efficiency["JAZZ_FG_PCT"] * jazz_zone_efficiency["SHOT_VALUE"]
)
jazz_zone_efficiency["LEAGUE_POINTS_PER_SHOT"] = (
    jazz_zone_efficiency["LEAGUE_FG_PCT"] * jazz_zone_efficiency["SHOT_VALUE"]
)
jazz_zone_efficiency["FG_PCT_VS_LEAGUE"] = (
    jazz_zone_efficiency["JAZZ_FG_PCT"] - jazz_zone_efficiency["LEAGUE_FG_PCT"]
)
jazz_zone_efficiency["POINTS_PER_SHOT_VS_LEAGUE"] = (
    jazz_zone_efficiency["JAZZ_POINTS_PER_SHOT"]
    - jazz_zone_efficiency["LEAGUE_POINTS_PER_SHOT"]
)
jazz_zone_efficiency["SHOT_SELECTION_PCT"] = (
    jazz_zone_efficiency["ATTEMPTS"] / len(utah_jazz)
)
jazz_zone_efficiency = jazz_zone_efficiency.drop(columns="SHOT_VALUE").round(3)
jazz_zone_efficiency.to_csv(TABLES / "jazz_shot_efficiency.csv", index=False)

# For a readable chart, combine court sub-areas into the standard zone area,
# retaining shot type so two-point and three-point efficiency stay distinct.
area_chart = (
    utah_jazz.groupby(["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_TYPE"], dropna=False)
    .agg(ATTEMPTS=("SHOT_MADE_FLAG", "count"), MAKES=("SHOT_MADE_FLAG", "sum"))
    .reset_index()
)
area_chart["JAZZ_POINTS_PER_SHOT"] = (
    area_chart["MAKES"] / area_chart["ATTEMPTS"]
    * area_chart["SHOT_TYPE"].map({"2PT Field Goal": 2, "3PT Field Goal": 3})
)
league_area = (
    shot_data.groupby(["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_TYPE"], dropna=False)
    .agg(LEAGUE_FG_PCT=("SHOT_MADE_FLAG", "mean"))
    .reset_index()
)
league_area["LEAGUE_POINTS_PER_SHOT"] = (
    league_area["LEAGUE_FG_PCT"]
    * league_area["SHOT_TYPE"].map({"2PT Field Goal": 2, "3PT Field Goal": 3})
)
area_chart = area_chart.merge(
    league_area[["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_TYPE", "LEAGUE_POINTS_PER_SHOT"]],
    on=["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_TYPE"], how="left",
)
area_chart["LABEL"] = (
    area_chart["SHOT_ZONE_BASIC"] + " — "
    + area_chart["SHOT_ZONE_AREA"] + " — "
    + area_chart["SHOT_TYPE"].str.replace(" Field Goal", "", regex=False)
)
area_chart = area_chart.sort_values("JAZZ_POINTS_PER_SHOT")

fig, ax = plt.subplots(figsize=(12, max(6, len(area_chart) * 0.42)))
positions = range(len(area_chart))
bar_height = 0.38
ax.barh(
    [p - bar_height / 2 for p in positions], area_chart["JAZZ_POINTS_PER_SHOT"],
    height=bar_height, label="Utah Jazz", color="#3478B8",
)
ax.barh(
    [p + bar_height / 2 for p in positions], area_chart["LEAGUE_POINTS_PER_SHOT"],
    height=bar_height, label="League average", color="#999999",
)
ax.set_yticks(list(positions), area_chart["LABEL"])
ax.set_xlabel("Points per shot")
ax.set_title("Utah Jazz Shot Efficiency vs League Average by Court Area")
ax.legend()
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(PLOTS / "jazz_shot_efficiency.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# Plot Jazz players' points gained per game against their shot volume.
jazz_attempts = (
    utah_jazz.groupby("PLAYER_NAME")["SHOT_ATTEMPTED_FLAG"]
    .sum()
    .rename("ATTEMPTS")
    .reset_index()
)
jazz_plot = points_gained_df.merge(jazz_attempts, on="PLAYER_NAME", how="inner")
jazz_plot = jazz_plot.sort_values("POINTS_GAINED_PER_GAME")

fig, ax = plt.subplots(figsize=(15, 10))
ax.scatter(
    jazz_plot["ATTEMPTS"], jazz_plot["POINTS_GAINED_PER_GAME"],
    s=55, color="#3478B8", edgecolors="white", linewidths=0.5, zorder=3,
)
ax.axhline(0, color="black", linewidth=1, alpha=0.7)
ax.set_xlabel("Field goal attempts")
ax.set_ylabel("Points gained per game")
ax.set_title("Utah Jazz Players: Points Gained per Game vs League Zone Average")
ax.grid(alpha=0.2)

for _, row in jazz_plot.iterrows():
    ax.annotate(
        row["PLAYER_NAME"],
        xy=(row["ATTEMPTS"], row["POINTS_GAINED_PER_GAME"]),
        xytext=(7, 7), textcoords="offset points",
        ha="left", va="bottom", fontsize=8,
    )
ax.set_xlim(left=0, right=jazz_plot["ATTEMPTS"].max() * 1.18)
low = jazz_plot["POINTS_GAINED_PER_GAME"].min()
high = jazz_plot["POINTS_GAINED_PER_GAME"].max()
ax.set_ylim(low - 0.5, high + 0.5)
fig.tight_layout()
fig.savefig(PLOTS / "jazz_player_points_gained.png", dpi=180, bbox_inches="tight")
plt.close(fig)


all_play_df = pd.read_csv(
    RAW_DATA / "all_play_by_play.csv",
    dtype={"gameId": str}
)
jazz_shot_df = pd.read_csv(
    PROCESSED_DATA / "utah_jazz_shot_data.csv",
    dtype={"GAME_ID": str}
)

jazz_game_ids = set(jazz_shot_df["GAME_ID"].str.zfill(10))
all_play_df["gameId"] = all_play_df["gameId"].str.zfill(10)

jazz_games_play_by_play = (
    all_play_df[all_play_df["gameId"].isin(jazz_game_ids)]
    .sort_values(["gameId", "actionNumber"])
)

jazz_games_play_by_play.to_csv(
    PROCESSED_DATA / "utah_jazz_all_game_plays.csv",
    index=False
)
    









