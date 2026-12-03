"""Basic tests, especially that features never leak information from the future."""
import numpy as np
import pandas as pd

from src.features import (
    ELO_START,
    FORM_WINDOW,
    add_elo_features,
    add_form_features,
    build_features,
)


def _toy_matches() -> pd.DataFrame:
    """Team A plays B repeatedly; A always wins 2-0 at home or 0-1 away."""
    rows = []
    for i in range(12):
        if i % 2 == 0:
            rows.append(("A", "B", 2, 0, "H"))
        else:
            rows.append(("B", "A", 0, 1, "A"))
    df = pd.DataFrame(rows, columns=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    df["Date"] = pd.date_range("2024-01-01", periods=len(df), freq="7D")
    df["Season"] = "2324"
    df["match_id"] = df.index
    return df


def test_first_match_has_no_form():
    out = add_form_features(_toy_matches())
    assert out.loc[0, ["home_GF_form5", "away_GF_form5"]].isna().all()


def test_form_uses_only_past_matches():
    matches = _toy_matches()
    out = add_form_features(matches).set_index("match_id")
    # Match 4 is A's 5th game; its form must equal the mean of A's first 4 games only.
    a_goals = [2, 1, 2, 1]  # A's goals in matches 0..3
    expected = np.mean(a_goals)
    assert np.isclose(out.loc[4, "home_GF_form5"], expected)


def test_changing_future_results_does_not_change_past_features():
    matches = _toy_matches()
    changed = matches.copy()
    changed.loc[10, ["FTHG", "FTAG", "FTR"]] = [5, 5, "D"]
    f1 = add_form_features(matches).set_index("match_id")
    f2 = add_form_features(changed).set_index("match_id")
    cols = [c for c in f1.columns if "form" in c]
    pd.testing.assert_frame_equal(f1.loc[:10, cols], f2.loc[:10, cols])


def test_elo_is_zero_sum_and_rewards_winner():
    out, ratings = add_elo_features(_toy_matches())
    assert np.isclose(sum(ratings.values()), 2 * ELO_START)
    assert ratings["A"] > ELO_START > ratings["B"]
    assert out.loc[0, "home_elo"] == ELO_START  # no history before the first match


def test_build_features_drops_rows_without_history():
    data, _ = build_features(_toy_matches())
    assert len(data) < 12
    assert data["home_GF_form5"].notna().all()
    assert FORM_WINDOW == 5
