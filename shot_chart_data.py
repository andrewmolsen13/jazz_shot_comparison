import time
from pathlib import Path

import pandas as pd
ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "data" / "raw"
from nba_api.stats.endpoints import playbyplayv3

shot_data = pd.read_csv(RAW_DATA / "shot_chart_data.csv")

# Keep every game in the file and restore the leading zeros.
game_ids = (
    shot_data["GAME_ID"]
    .astype(str)
    .str.zfill(10)
    .drop_duplicates()
    .tolist()
)

output_file = RAW_DATA / "all_play_by_play.csv"
output_file.parent.mkdir(parents=True, exist_ok=True)

# If the script was run before, skip games already saved.
completed_games = set()
if output_file.exists() and output_file.stat().st_size > 0:
    saved_ids = pd.read_csv(output_file, usecols=["gameId"], dtype={"gameId": str})
    completed_games = set(saved_ids["gameId"].str.zfill(10))

remaining = [game_id for game_id in game_ids if game_id not in completed_games]
print(f"{len(remaining)} of {len(game_ids)} games still need to be downloaded.")

for number, game_id in enumerate(remaining, start=1):
    print(f"Fetching game {number}/{len(remaining)}: {game_id}")

    try:
        pbp = playbyplayv3.PlayByPlayV3(
            game_id=game_id,
            start_period=1,
            end_period=10
        )
        events = pbp.play_by_play.get_data_frame()

        events.to_csv(
            output_file,
            mode="a",
            header=not output_file.exists(),
            index=False
        )

    except Exception as error:
        print(f"Could not fetch {game_id}: {error}")

    time.sleep(1)

print(f"Finished. Results are in {output_file}.")
