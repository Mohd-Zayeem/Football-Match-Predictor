"""Leakage-free feature engineering: rolling form and Elo ratings.

Every feature for a match is computed ONLY from matches played before it.
"""
from __future__ import annotations

import pandas as pd

FORM_WINDOW = 5        # number of previous matches used for "recent form"
MIN_FORM_MATCHES = 3   # need at least this many past matches to compute form

ELO_START = 1500.0
ELO_K = 20.0
ELO_HOME_ADVANTAGE = 60.0

LABELS = {"A": 0, "D": 1, "H": 2}
CLASS_NAMES = ["Away win", "Draw", "Home win"]

_FORM_STATS = ("GF", "GA", "Pts")
FORM_COLS = [f"{s}_form{FORM_WINDOW}" for s in _FORM_STATS]
FEATURE_COLS = (
    [f"home_{c}" for c in FORM_COLS]
    + [f"away_{c}" for c in FORM_COLS]
    + ["home_elo", "away_elo", "elo_diff"]
)


def _long_table(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match (home and away stacked), sorted by team and date."""
    home = matches[["match_id", "Season", "Date", "HomeTeam", "FTHG", "FTAG", "FTR"]].copy()
    home.columns = ["match_id", "Season", "Date", "Team", "GF", "GA", "Res"]
    home["Pts"] = home["Res"].map({"H": 3, "D": 1, "A": 0})
    home["is_home"] = 1

    away = matches[["match_id", "Season", "Date", "AwayTeam", "FTAG", "FTHG", "FTR"]].copy()
    away.columns = ["match_id", "Season", "Date", "Team", "GF", "GA", "Res"]
    away["Pts"] = away["Res"].map({"A": 3, "D": 1, "H": 0})
    away["is_home"] = 0

    long = pd.concat([home, away], ignore_index=True)
    return long.sort_values(["Team", "Date", "match_id"]).reset_index(drop=True)


def add_form_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Add rolling averages of goals for/against and points over the previous matches.

    shift(1) pushes the window back by one match, so the current match is never
    part of its own features.
    """
    long = _long_table(matches)
    for stat in _FORM_STATS:
        long[f"{stat}_form{FORM_WINDOW}"] = long.groupby("Team")[stat].transform(
            lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=MIN_FORM_MATCHES).mean()
        )

    home = long[long["is_home"] == 1].set_index("match_id")[FORM_COLS].add_prefix("home_")
    away = long[long["is_home"] == 0].set_index("match_id")[FORM_COLS].add_prefix("away_")
    return matches.set_index("match_id").join(home).join(away).reset_index()


def add_elo_features(matches: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Add pre-match Elo ratings. Returns the DataFrame and the final ratings."""
    if not matches["Date"].is_monotonic_increasing:
        raise ValueError("matches must be sorted by Date before computing Elo")

    ratings: dict[str, float] = {}
    home_elo, away_elo = [], []
    for row in matches.itertuples(index=False):
        r_home = ratings.get(row.HomeTeam, ELO_START)
        r_away = ratings.get(row.AwayTeam, ELO_START)
        home_elo.append(r_home)
        away_elo.append(r_away)

        expected_home = 1.0 / (1.0 + 10 ** ((r_away - (r_home + ELO_HOME_ADVANTAGE)) / 400.0))
        actual_home = {"H": 1.0, "D": 0.5, "A": 0.0}[row.FTR]
        delta = ELO_K * (actual_home - expected_home)
        ratings[row.HomeTeam] = r_home + delta
        ratings[row.AwayTeam] = r_away - delta

    out = matches.copy()
    out["home_elo"] = home_elo
    out["away_elo"] = away_elo
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    return out, ratings


def build_features(matches: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Full feature table (rows without enough history are dropped) + final Elo ratings."""
    data = add_form_features(matches)
    data, ratings = add_elo_features(data)
    data = data.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    data["y"] = data["FTR"].map(LABELS)
    return data, ratings


def team_snapshot(matches: pd.DataFrame, ratings: dict[str, float]) -> pd.DataFrame:
    """Latest form and Elo for each team in the most recent season (used by the app)."""
    long = _long_table(matches)
    latest_season = matches.loc[matches["Date"].idxmax(), "Season"]
    in_latest = matches[matches["Season"] == latest_season]
    current_teams = set(in_latest["HomeTeam"]) | set(in_latest["AwayTeam"])

    rows = []
    for team, games in long.groupby("Team"):
        if team not in current_teams:
            continue
        last = games.tail(FORM_WINDOW)  # includes the most recent match
        row = {"Team": team}
        for stat in _FORM_STATS:
            row[f"{stat}_form{FORM_WINDOW}"] = last[stat].mean()
        row["elo"] = ratings[team]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Team").reset_index(drop=True)


def make_feature_row(snapshot: pd.DataFrame, home_team: str, away_team: str) -> pd.DataFrame:
    """Build a one-row feature frame for a future fixture, in training column order."""
    snap = snapshot.set_index("Team")
    row = {}
    for col in FORM_COLS:
        row[f"home_{col}"] = snap.loc[home_team, col]
        row[f"away_{col}"] = snap.loc[away_team, col]
    row["home_elo"] = snap.loc[home_team, "elo"]
    row["away_elo"] = snap.loc[away_team, "elo"]
    row["elo_diff"] = row["home_elo"] - row["away_elo"]
    return pd.DataFrame([row])[FEATURE_COLS]
