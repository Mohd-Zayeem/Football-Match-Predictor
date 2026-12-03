"""Train, compare and save the football match outcome models.

Run from the project root:
    python -m src.train
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import DEFAULT_SEASONS, ODDS_COLS, load_matches
from .features import CLASS_NAMES, FEATURE_COLS, build_features, team_snapshot

CLASS_IDS = [0, 1, 2]  # 0 = away win, 1 = draw, 2 = home win


def get_models(seed: int) -> dict:
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=seed,
        )
    except ImportError:
        print("[warn] xgboost is not installed, skipping that model")
    return models


def bookmaker_probabilities(df: pd.DataFrame):
    """Bet365 odds -> probabilities (margin removed). Columns: away, draw, home."""
    if not all(c in df.columns for c in ODDS_COLS):
        return None, None
    odds = df[ODDS_COLS].astype(float)
    mask = odds.notna().all(axis=1) & (odds > 1).all(axis=1)
    if mask.sum() < 0.5 * len(df):
        return None, None
    inv = 1.0 / odds[mask]
    probs = inv.div(inv.sum(axis=1), axis=0)
    return mask, probs[["B365A", "B365D", "B365H"]].to_numpy()


def score(name: str, y_true, proba) -> dict:
    proba = np.asarray(proba)
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, proba.argmax(axis=1)), 4),
        "Log loss": round(log_loss(y_true, proba, labels=CLASS_IDS), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", nargs="+", default=DEFAULT_SEASONS)
    parser.add_argument("--test-season", default="2526", help="season held out for evaluation")
    parser.add_argument("--league", default="E0")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--refresh", action="store_true", help="re-download CSV files")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading data ...")
    matches = load_matches(args.seasons, args.league, args.data_dir, args.refresh)
    print(f"  {len(matches)} matches from {matches['Season'].nunique()} seasons")

    data, ratings = build_features(matches)

    season_order = (
        data.groupby("Season")["Date"].min().sort_values().index.tolist()
    )
    test_season = args.test_season
    if test_season not in season_order:
        test_season = season_order[-1]
        print(f"[warn] test season not found, using {test_season} instead")
    train_seasons = season_order[: season_order.index(test_season)]
    if not train_seasons:
        raise SystemExit("Need at least one season before the test season to train on.")

    train = data[data["Season"].isin(train_seasons)]
    test = data[data["Season"] == test_season]
    X_train, y_train = train[FEATURE_COLS], train["y"]
    X_test, y_test = test[FEATURE_COLS], test["y"]
    print(f"  train: {len(train)} matches ({train_seasons}), test: {len(test)} matches ({test_season})")

    results = []

    # Baseline: class frequencies from the training seasons (always favours home win)
    freq = y_train.value_counts(normalize=True).reindex(CLASS_IDS).fillna(0).to_numpy()
    baseline_proba = np.tile(freq, (len(y_test), 1))
    results.append(score("Baseline (class frequencies)", y_test, baseline_proba))

    # Benchmark: bookmaker odds, scored on the rows that have odds
    mask, book = bookmaker_probabilities(test)
    if book is not None:
        results.append(score("Bookmaker odds (Bet365)", y_test[mask], book))

    # Trained models
    fitted, test_probas = {}, {}
    for name, model in get_models(args.seed).items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        fitted[name], test_probas[name] = model, proba
        results.append(score(name, y_test, proba))

    results_df = pd.DataFrame(results)
    print("\n" + results_df.to_string(index=False))

    # Pick the best trained model by log loss (rewards well-calibrated probabilities)
    trained = results_df[results_df["Model"].isin(fitted)]
    best_name = trained.sort_values("Log loss").iloc[0]["Model"]
    print(f"\nBest model by log loss: {best_name}")

    # Save evaluation artefacts
    Path("docs").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    results_df.to_csv("docs/results.csv", index=False)

    cm = confusion_matrix(y_test, test_probas[best_name].argmax(axis=1), labels=CLASS_IDS)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, colorbar=False)
    ax.set_title(f"{best_name} - test season {test_season}")
    fig.tight_layout()
    fig.savefig("docs/confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Refit the best model on ALL seasons for deployment, and save app inputs
    final_model = clone(fitted[best_name]).fit(data[FEATURE_COLS], data["y"])
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_name,
            "features": FEATURE_COLS,
            "class_names": CLASS_NAMES,
            "test_season": test_season,
        },
        "models/best_model.joblib",
    )
    team_snapshot(matches, ratings).to_csv("models/team_state.csv", index=False)
    print("Saved: models/best_model.joblib, models/team_state.csv, docs/results.csv, docs/confusion_matrix.png")


if __name__ == "__main__":
    main()
