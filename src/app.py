"""Streamlit app: pick two teams and see the predicted match outcome probabilities.

Run from the project root:
    streamlit run src/app.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.features import make_feature_row  # noqa: E402

MODEL_PATH = ROOT / "models" / "best_model.joblib"
SNAPSHOT_PATH = ROOT / "models" / "team_state.csv"
RESULTS_PATH = ROOT / "docs" / "results.csv"

st.set_page_config(page_title="Football Match Predictor", page_icon="⚽")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_snapshot() -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT_PATH)


st.title("⚽ Premier League Match Predictor")
st.caption("Estimates home win / draw / away win probabilities from recent form and Elo ratings.")

if not (MODEL_PATH.exists() and SNAPSHOT_PATH.exists()):
    st.error("Model files not found. Run `python -m src.train` first, then restart the app.")
    st.stop()

bundle = load_bundle()
snapshot = load_snapshot()
teams = snapshot["Team"].tolist()

col_home, col_away = st.columns(2)
home_team = col_home.selectbox("Home team", teams, index=0)
away_team = col_away.selectbox("Away team", teams, index=min(1, len(teams) - 1))

if st.button("Predict", type="primary"):
    if home_team == away_team:
        st.warning("Please choose two different teams.")
    else:
        features = make_feature_row(snapshot, home_team, away_team)
        proba = bundle["model"].predict_proba(features[bundle["features"]])[0]

        labels = [f"{away_team} win", "Draw", f"{home_team} win"]
        c1, c2, c3 = st.columns(3)
        c1.metric(labels[2], f"{proba[2]:.0%}")
        c2.metric(labels[1], f"{proba[1]:.0%}")
        c3.metric(labels[0], f"{proba[0]:.0%}")

        st.bar_chart(pd.DataFrame({"Probability": proba[::-1]}, index=labels[::-1]))

        with st.expander("Features used for this prediction"):
            st.dataframe(features.T.rename(columns={0: "value"}))

with st.expander("How good is this model?"):
    st.write(
        f"Selected model: **{bundle['model_name']}**, evaluated on the held-out "
        f"{bundle['test_season']} season (trained only on earlier seasons)."
    )
    if RESULTS_PATH.exists():
        st.dataframe(pd.read_csv(RESULTS_PATH), hide_index=True)
    st.write(
        "Football is high-variance: even bookmaker odds only reach roughly 50-55% accuracy "
        "on three outcomes. Injuries, lineups and transfers are not modelled."
    )

st.caption("For learning and portfolio purposes only. Not betting or financial advice.")
