"""Calculate league-wide points gained above zone-adjusted league average."""

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from pathlib import Path
from urllib.request import urlopen
import ssl
import pandas as pd
from PIL import Image
import certifi


ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "data" / "raw"
TABLES = ROOT / "outputs" / "tables"
PLOTS = ROOT / "outputs" / "plots"
ASSETS = ROOT / "assets" / "team_logos"
for folder in (TABLES, PLOTS, ASSETS):
    folder.mkdir(parents=True, exist_ok=True)
shot_data = pd.read_csv(RAW_DATA / "shot_chart_data.csv")
zone_columns = [
    "SHOT_ZONE_BASIC",
    "SHOT_ZONE_AREA",
    "SHOT_ZONE_RANGE",
    "SHOT_TYPE",
]
team_column = "TEAM_NAME"

# Match the Jazz formula: compare each shooter with the league FG% for the
# same zone and shot type, then multiply the difference by the shot's value.
league_zone_average = (
    shot_data.groupby(zone_columns, dropna=False)["SHOT_MADE_FLAG"]
    .mean()
    .rename("LEAGUE_FG_PCT")
    .reset_index()
)
shots = shot_data.merge(league_zone_average, on=zone_columns, how="left")
shots["SHOT_VALUE"] = shots["SHOT_TYPE"].map(
    {"2PT Field Goal": 2, "3PT Field Goal": 3}
)
shots["EXPECTED_POINTS"] = shots["LEAGUE_FG_PCT"] * shots["SHOT_VALUE"]
shots["POINTS_SCORED"] = shots["SHOT_MADE_FLAG"] * shots["SHOT_VALUE"]
shots["POINTS_GAINED"] = shots["POINTS_SCORED"] - shots["EXPECTED_POINTS"]


def summarize(group_column, name_column):
    summary = (
        shots.groupby(group_column, dropna=False)
        .agg(
            ATTEMPTS=("SHOT_MADE_FLAG", "count"),
            POINTS_SCORED=("POINTS_SCORED", "sum"),
            EXPECTED_POINTS=("EXPECTED_POINTS", "sum"),
            TOTAL_POINTS_GAINED=("POINTS_GAINED", "sum"),
        )
        .reset_index()
        .rename(columns={group_column: name_column})
    )
    summary["POINTS_GAINED_PER_GAME"] = (
        summary["TOTAL_POINTS_GAINED"]
        / shots.groupby(group_column, dropna=False)["GAME_ID"].nunique().to_numpy()
    )
    summary = summary.rename(
        columns={"POINTS_GAINED_PER_GAME": "POINTS_GAINED_PER_GAME_PLAYED"}
    )
    summary["GAMES_PLAYED"] = (
        shots.groupby(group_column, dropna=False)["GAME_ID"]
        .nunique()
        .to_numpy()
    )
    return summary.round(3)


player_summary = summarize("PLAYER_NAME", "PLAYER_NAME")
team_summary = summarize(team_column, "TEAM_NAME")
team_abbreviations = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA", "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP", "New York Knicks": "NYK", "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Washington Wizards": "WAS",
}
player_teams = shot_data[["PLAYER_NAME", "TEAM_NAME"]].drop_duplicates().copy()
player_teams["TEAM_ABBREVIATION"] = player_teams["TEAM_NAME"].map(team_abbreviations)
player_abbreviations = (
    player_teams.groupby("PLAYER_NAME")["TEAM_ABBREVIATION"]
    .agg(lambda values: ", ".join(sorted(values.dropna().unique())))
)
player_summary["TEAM_ABBREVIATION"] = player_summary["PLAYER_NAME"].map(player_abbreviations)
player_summary["EXPECTED_PPG"] = player_summary["EXPECTED_POINTS"] / player_summary["GAMES_PLAYED"]
player_summary["PPG"] = player_summary["POINTS_SCORED"] / player_summary["GAMES_PLAYED"]
player_summary = player_summary.round(3)
player_summary = player_summary.sort_values("TOTAL_POINTS_GAINED", ascending=False)
team_summary["TEAM_ABBREVIATION"] = team_summary["TEAM_NAME"].map(team_abbreviations)
team_summary["EXPECTED_PPG"] = team_summary["EXPECTED_POINTS"] / team_summary["GAMES_PLAYED"]
team_summary["PPG"] = team_summary["POINTS_SCORED"] / team_summary["GAMES_PLAYED"]
team_summary = team_summary.sort_values("TOTAL_POINTS_GAINED", ascending=False)
team_summary = team_summary.round(3)
player_summary.to_csv(TABLES / "league_player_points_gained.csv", index=False)
team_summary.to_csv(TABLES / "league_team_points_gained.csv", index=False)


def scatter(data, label_column, title, output_path, color):
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.scatter(
        data["ATTEMPTS"], data["TOTAL_POINTS_GAINED"],
        alpha=0.65, s=35, color=color, edgecolors="white", linewidths=0.4
    )
    ax.axhline(0, color="black", linewidth=1, alpha=0.7)
    ax.set_xlabel("Field goal attempts")
    ax.set_ylabel("Total points gained above zone-adjusted league average")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    # Label only the most extreme player results; team points use logos alone.
    if label_column != "TEAM_NAME":
        extremes = pd.concat([
            data.nsmallest(5, "TOTAL_POINTS_GAINED"),
            data.nlargest(5, "TOTAL_POINTS_GAINED"),
        ]).drop_duplicates()
        for _, row in extremes.iterrows():
            ax.annotate(row[label_column], (row["ATTEMPTS"], row["TOTAL_POINTS_GAINED"]),
                        xytext=(4, 4), textcoords="offset points", fontsize=8)
    if label_column == "TEAM_NAME":
        # ESPN's public PNG endpoint is accessible in environments where the
        # NBA CDN blocks automated downloads. Cache files locally after fetch.
        abbreviations = {
            "Atlanta Hawks": "atl", "Boston Celtics": "bos",
            "Brooklyn Nets": "bkn", "Charlotte Hornets": "cha",
            "Chicago Bulls": "chi", "Cleveland Cavaliers": "cle",
            "Dallas Mavericks": "dal", "Denver Nuggets": "den",
            "Detroit Pistons": "det", "Golden State Warriors": "gs",
            "Houston Rockets": "hou", "Indiana Pacers": "ind",
            "LA Clippers": "lac", "Los Angeles Lakers": "lal",
            "Memphis Grizzlies": "mem", "Miami Heat": "mia",
            "Milwaukee Bucks": "mil", "Minnesota Timberwolves": "min",
            "New Orleans Pelicans": "no", "New York Knicks": "ny",
            "Oklahoma City Thunder": "okc", "Orlando Magic": "orl",
            "Philadelphia 76ers": "phi", "Phoenix Suns": "phx",
            "Portland Trail Blazers": "por", "Sacramento Kings": "sac",
            "San Antonio Spurs": "sa", "Toronto Raptors": "tor",
            "Utah Jazz": "utah", "Washington Wizards": "wsh",
        }
        logo_dir = ASSETS
        logo_dir.mkdir(exist_ok=True)
        for _, row in data.iterrows():
            team_name = row[label_column]
            abbreviation = abbreviations[team_name]
            logo_path = logo_dir / f"{abbreviation}.png"
            try:
                if not logo_path.exists():
                    url = f"https://a.espncdn.com/i/teamlogos/nba/500/{abbreviation}.png"
                    tls_context = ssl.create_default_context(cafile=certifi.where())
                    with urlopen(url, timeout=15, context=tls_context) as response:
                        logo_path.write_bytes(response.read())
                logo = Image.open(logo_path).convert("RGBA")
                image = OffsetImage(logo, zoom=0.075)
                annotation = AnnotationBbox(
                    image, (row["ATTEMPTS"], row["TOTAL_POINTS_GAINED"]),
                    frameon=False, pad=0, box_alignment=(0.5, 0.5),
                )
                ax.add_artist(annotation)
            except Exception as error:
                print(f"Could not load logo for {team_name}: {error}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


scatter(
    player_summary, "PLAYER_NAME",
    "NBA Players: Points Gained vs League Zone Average",
    PLOTS / "league_player_points_gained.png", "#3478B8",
)
scatter(
    team_summary, "TEAM_NAME",
    "NBA Teams: Points Gained vs League Zone Average",
    PLOTS / "league_team_points_gained.png", "#E87524",
)

