"""Download, cache and clean Premier League match data from football-data.co.uk."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

# Season codes: "2425" means the 2024/25 season. E0 = English Premier League.
DEFAULT_SEASONS = ["2021", "2122", "2223", "2324", "2425", "2526", "2627"]

CORE_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
ODDS_COLS = ["B365H", "B365D", "B365A"]  # Bet365 home / draw / away odds


def _read_season(season: str, league: str, data_dir: str, refresh: bool) -> pd.DataFrame:
    """Read one season from the local cache, downloading it first if needed."""
    cache = Path(data_dir) / f"{league}_{season}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, encoding_errors="replace")

    url = BASE_URL.format(season=season, league=league)
    df = pd.read_csv(url, encoding_errors="replace")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def load_matches(
    seasons: list[str] | None = None,
    league: str = "E0",
    data_dir: str = "data/raw",
    refresh: bool = False,
) -> pd.DataFrame:
    """Return one clean, date-sorted DataFrame with one row per match."""
    seasons = seasons or DEFAULT_SEASONS
    frames = []
    for season in seasons:
        try:
            df = _read_season(season, league, data_dir, refresh)
        except Exception as exc:  # e.g. season not published yet, no internet
            print(f"[warn] could not load season {season}: {exc}")
            continue
        df["Season"] = season
        frames.append(df)

    if not frames:
        raise RuntimeError(
            "No season data could be loaded. Check your internet connection or "
            "put CSV files named like E0_2324.csv inside the data directory."
        )

    matches = pd.concat(frames, ignore_index=True)
    keep = ["Season"] + CORE_COLS + [c for c in ODDS_COLS if c in matches.columns]
    matches = matches[keep].dropna(subset=CORE_COLS)

    matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, format="mixed")
    matches[["FTHG", "FTAG"]] = matches[["FTHG", "FTAG"]].astype(int)

    matches = matches.sort_values("Date", kind="stable").reset_index(drop=True)
    matches["match_id"] = matches.index
    return matches
