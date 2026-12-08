"""
STEP 1 - Download the shots and clean them.

What this file does, in order:
  1. Gets Premier League shot data from Understat, for 2023/24, 2024/25 and 2025/26.
  2. Removes own goals and penalties (they are not normal shots).
  3. Adds two geometry features: distance to goal, and the angle to the goal.
  4. Saves one clean table to data/shots.csv.

Run it with:
    python data.py                  # try the live site, fall back to the archive
    python data.py --source archive # force the archived CSVs
    python data.py --source understat  # force the live site

WHY THERE ARE TWO SOURCES
-------------------------
Understat is the provider in both cases - the xG benchmark is always Understat's xG.

  * "understat": the normal path. scrape understat.com through the `soccerdata` package.
  * "archive"  : Understat's own shot data, saved as CSV by xgtables.io
                 (https://xgtables.io/understat-data). Same provider, same numbers,
                 just a copy instead of a live scrape. Used when the site is down.

This project does NOT switch to another provider (FBref, Opta, ...) because the whole
benchmark - "can we match Understat's xG?" - only makes sense against Understat.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
LEAGUE = "ENG-Premier League"

# Understat names a season by the year it started: 2023 = 2023/24.
SEASON_IDS = [2023, 2024, 2025]

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw_understat"      # archived CSVs live here
SHOTS_CSV = DATA_DIR / "shots.csv"
NOTES_JSON = DATA_DIR / "data_notes.json"

# Real pitch size in metres, used to turn 0-1 coordinates into metres.
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32

# Raw Understat values -> the tidy labels used everywhere else.
BODY_MAP = {
    "RightFoot": "Right Foot",
    "LeftFoot": "Left Foot",
    "Head": "Head",
    "OtherBodyParts": "Other",
    "OtherBodyPart": "Other",
}
SITUATION_MAP = {
    "OpenPlay": "Open Play",
    "FromCorner": "From Corner",
    "SetPiece": "Set Piece",
    "DirectFreekick": "Direct Freekick",
    "Penalty": "Penalty",
}
RESULT_MAP = {
    "Goal": "Goal",
    "OwnGoal": "Own Goal",
    "BlockedShot": "Blocked Shot",
    "SavedShot": "Saved Shot",
    "MissedShots": "Missed Shot",
    "ShotOnPost": "Shot On Post",
}


# ---------------------------------------------------------------------------
# 1. Geometry features
# ---------------------------------------------------------------------------
def add_geometry(df: pd.DataFrame) -> pd.DataFrame:
    """Turn 0-1 pitch coordinates into distance (m) and angle (degrees).

    Understat stores every shot as if the team attacks left to right:
      location_x = 0 at the team's own goal line, 1 at the opponent goal line
      location_y = 0 on one touchline, 1 on the other
    So the goal we aim at is the line x = 105 m, centred at y = 34 m.
    """
    x_m = df["location_x"] * PITCH_LENGTH
    y_m = df["location_y"] * PITCH_WIDTH

    goal_x = PITCH_LENGTH
    goal_centre_y = PITCH_WIDTH / 2

    # Straight-line distance from the shot to the middle of the goal.
    df["distance_m"] = np.hypot(goal_x - x_m, goal_centre_y - y_m)

    # Angle between the two goalposts as seen from the shot position:
    # a shot in front of an open goal has a big angle, a shot from the corner a small one.
    left_post_y = goal_centre_y - GOAL_WIDTH / 2
    right_post_y = goal_centre_y + GOAL_WIDTH / 2
    dx = goal_x - x_m
    angle_left = np.arctan2(left_post_y - y_m, dx)
    angle_right = np.arctan2(right_post_y - y_m, dx)
    df["angle_deg"] = np.degrees(np.abs(angle_right - angle_left))
    return df


# ---------------------------------------------------------------------------
# 2. Source A - live scrape of understat.com through soccerdata
# ---------------------------------------------------------------------------
def _cache_dir() -> Path:
    """Folder where soccerdata stores the downloaded Understat JSON."""
    try:
        from soccerdata._config import DATA_DIR as SD_DATA_DIR

        return Path(SD_DATA_DIR) / "Understat"
    except Exception:  # pragma: no cover - only if soccerdata internals change
        return Path.home() / "soccerdata" / "data" / "Understat"


def raw_shot_fields(cache_dir: Path) -> pd.DataFrame:
    """Read shotType and situation for every shot from soccerdata's JSON cache.

    soccerdata 2026.43 translates Understat's raw values, but its tables have no entry
    for "Penalty" or "Head", so those arrive empty. Without this we could not remove
    penalties, so we read the two raw fields from the cache it writes.
    """
    rows = []
    for path in sorted(cache_dir.glob("match_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for side_shots in data.get("shotsData", {}).values():
            for shot in side_shots:
                rows.append({
                    "shot_id": int(shot["id"]),
                    "raw_body_part": shot.get("shotType"),
                    "raw_situation": shot.get("situation"),
                })
    if not rows:
        return pd.DataFrame(columns=["shot_id", "raw_body_part", "raw_situation"])
    return pd.DataFrame(rows).drop_duplicates("shot_id")


def download_from_understat() -> pd.DataFrame:
    """Scrape the three seasons from understat.com."""
    import soccerdata as sd  # imported here so the archive path works without it

    reader = sd.Understat(leagues=LEAGUE, seasons=SEASON_IDS)
    shots = reader.read_shot_events()
    if shots.empty:
        raise RuntimeError("Understat returned no shots.")
    shots = shots.reset_index()
    shots["season"] = shots["season_id"].apply(lambda s: f"{s}/{str(s + 1)[-2:]}")

    raw = raw_shot_fields(_cache_dir())
    shots = shots.merge(raw, on="shot_id", how="left")
    shots["body_part"] = shots["raw_body_part"].fillna(shots["body_part"]).map(BODY_MAP).fillna("Other")
    shots["situation"] = shots["raw_situation"].fillna(shots["situation"]).map(SITUATION_MAP).fillna("Other")

    shots = shots.rename(columns={"xg": "xg_understat"})
    shots = shots[["season_id", "season", "date", "game_id", "team", "player", "minute",
                   "location_x", "location_y", "body_part", "situation", "result",
                   "xg_understat"]].copy()
    return shots


# ---------------------------------------------------------------------------
# 3. Source B - archived Understat CSVs (xgtables.io)
# ---------------------------------------------------------------------------
def load_from_archive(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Build the same table from the archived Understat CSVs.

    Two files per season:
      epl_2024.csv      -> one row per shot (raw situation, shotType, coordinates, xG)
      fixtures_2024.csv -> one row per match (home and away team, date)
    The shot file has a home/away 'side' but no team name, so the team comes from
    joining the fixture.
    """
    frames = []
    for season_id in SEASON_IDS:
        shots_path = raw_dir / f"epl_{season_id}.csv"
        fixtures_path = raw_dir / f"fixtures_{season_id}.csv"
        if not shots_path.exists():
            print(f"  archive: no file for {season_id}, skipping")
            continue

        shots = pd.read_csv(shots_path)
        fixtures = pd.read_csv(fixtures_path)
        fixtures = fixtures.rename(columns={"understat_id": "game_id"})

        # side 'h' means the home team took the shot, 'a' the away team.
        teams = fixtures.set_index("game_id")[["home", "away", "date"]]
        shots = shots.join(teams, on="understat_id", suffixes=("", "_fixture"))
        shots["team"] = np.where(shots["side"].eq("h"), shots["home"], shots["away"])

        shots["season_id"] = season_id
        shots["season"] = f"{season_id}/{str(season_id + 1)[-2:]}"
        shots["game_id"] = shots["understat_id"]
        shots["location_x"] = shots["x"]
        shots["location_y"] = shots["y"]
        shots["xg_understat"] = shots["understat_xg"]
        shots["body_part"] = shots["shot_type"].map(BODY_MAP).fillna("Other")
        shots["situation"] = shots["situation"].map(SITUATION_MAP).fillna("Other")
        shots["result"] = shots["result"].map(RESULT_MAP).fillna("Other")

        frames.append(shots[["season_id", "season", "date", "game_id", "team", "player",
                             "minute", "location_x", "location_y", "body_part", "situation",
                             "result", "xg_understat"]])

    if not frames:
        raise FileNotFoundError(
            f"No archived Understat CSVs in {raw_dir}. "
            "Expected files like data/raw_understat/epl_2024.csv."
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 4. Cleaning, shared by both sources
# ---------------------------------------------------------------------------
def clean(shots: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove own goals and penalties, and report exactly what was removed."""
    total = len(shots)
    own_goals = int((shots["result"] == "Own Goal").sum())
    penalties = int((shots["situation"] == "Penalty").sum())

    shots = shots[shots["result"] != "Own Goal"]
    shots = shots[shots["situation"] != "Penalty"]
    shots["is_goal"] = (shots["result"] == "Goal").astype(int)

    notes = {
        "shots_downloaded": total,
        "own_goals_removed": own_goals,
        "penalties_removed": penalties,
        "shots_kept": len(shots),
        "seasons": sorted(shots["season"].unique().tolist()),
        "teams": int(shots["team"].nunique()),
        "players": int(shots["player"].nunique()),
        "overall_conversion": round(float(shots["is_goal"].mean()), 4),
        "missing_distance": int(shots["distance_m"].isna().sum()),
    }

    per_season = shots.groupby("season", observed=True).agg(
        shots=("is_goal", "size"), goals=("is_goal", "sum"),
        xg_understat=("xg_understat", "sum"),
    )
    notes["per_season"] = {
        season: {"shots": int(row["shots"]), "goals": int(row["goals"]),
                 "xg_understat": round(float(row["xg_understat"]), 1)}
        for season, row in per_season.iterrows()
    }
    return shots.reset_index(drop=True), notes


def load_shots(force: bool = False) -> pd.DataFrame:
    """Load the clean shots table, building it only if needed."""
    if SHOTS_CSV.exists() and not force:
        return pd.read_csv(SHOTS_CSV)
    return main(force=True)


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main(source: str = "auto", force: bool = True) -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)

    raw, acquisition, source_used = None, "", "archive"
    if source in ("auto", "understat"):
        print(f"Trying the live Understat site for {LEAGUE} {SEASON_IDS} ...")
        try:
            raw = download_from_understat()
            acquisition = "live scrape of understat.com via soccerdata"
            source_used = "understat"
            print("  live scrape worked")
        except Exception as exc:
            print(f"  live scrape failed: {type(exc).__name__}: {exc}")
            if source == "understat":
                print("\nUse `python data.py --source archive` to use the saved CSVs instead.")
                raise SystemExit(1)

    if raw is None:
        print(f"Using the archived Understat CSVs in {RAW_DIR} ...")
        raw = load_from_archive()  # raises a clear error if the files are missing
        acquisition = "archived Understat CSV files from xgtables.io"

    shots = add_geometry(raw)
    shots, notes = clean(shots)

    # Some seasons have a date, others may not; sort on what we have.
    sort_cols = [c for c in ("date", "game_id", "minute") if c in shots.columns]
    shots = shots.sort_values(sort_cols).reset_index(drop=True)
    shots.to_csv(SHOTS_CSV, index=False)

    notes["provider"] = "Understat"
    notes["acquisition"] = acquisition
    notes["source_label"] = ("live (soccerdata)" if source_used == "understat"
                             else "archive (xgtables.io)")
    notes["saved_to"] = str(SHOTS_CSV)
    NOTES_JSON.write_text(json.dumps(notes, indent=2), encoding="utf-8")

    print("\n=== Data summary ===")
    print(f"Provider              : Understat ({acquisition})")
    print(f"Shots downloaded      : {notes['shots_downloaded']:,}")
    print(f"Own goals removed     : {notes['own_goals_removed']:,}")
    print(f"Penalties removed     : {notes['penalties_removed']:,}")
    print(f"Shots kept            : {notes['shots_kept']:,}")
    for season, row in notes["per_season"].items():
        rate = row["goals"] / row["shots"] if row["shots"] else 0
        print(f"  {season}: {row['shots']:>6,} shots | {row['goals']:>4} goals "
              f"| {row['xg_understat']:>7.1f} xG | conversion {rate:.1%}")
    print(f"\nSaved to {SHOTS_CSV}")
    return shots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build data/shots.csv from Understat.")
    parser.add_argument("--source", choices=["auto", "understat", "archive"], default="auto",
                        help="auto (live, else archive), understat (live only), archive (CSV only)")
    args = parser.parse_args()
    main(source=args.source)
