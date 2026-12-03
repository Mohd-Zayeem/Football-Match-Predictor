# Football Match Outcome Predictor

![Python](https://img.shields.io/badge/PYTHON-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/SCIKIT--LEARN-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/PANDAS-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/STREAMLIT-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBOOST-189FDD?style=for-the-badge)
[![License: MIT](https://img.shields.io/badge/LICENSE-MIT-green?style=for-the-badge)](LICENSE)


Predicts the probability of a **home win, draw or away win** for English Premier League fixtures, using recent team form and Elo ratings, and serves the predictions in an interactive Streamlit app.

>![App screenshot](docs/App_Screenshot.png)

## 🎯 Why this project

Match prediction is a hard, noisy problem, so the focus is on doing the machine-learning process **correctly** rather than chasing a headline accuracy:

- **No data leakage.** Every feature of a match is computed only from matches played *before* it (unit-tested in `tests/test_features.py`).
- **Time-based validation.** Models train on older seasons and are evaluated on a later, unseen season, never on a random split.
- **Honest benchmarks.** Results are compared against a class-frequency baseline and against bookmaker odds.
- **Probability quality, not just accuracy.** Models are ranked by log loss, which rewards well-calibrated probabilities.

## 📊 Data

Match results and odds come from [football-data.co.uk](https://www.football-data.co.uk/englandm.php) (Premier League, one CSV per season). Files are downloaded automatically on the first run and cached in `data/raw/`.

## 🧠 Approach

| Step | Details |
|---|---|
| Features | Rolling average of goals scored, goals conceded and points over each team's previous 5 matches (home and away team), plus pre-match Elo ratings and Elo difference |
| Models | Logistic Regression, Random Forest, XGBoost |
| Validation | Train on earlier seasons, test on the latest full season held out |
| Selection | Lowest log loss on the test season; the chosen model is then refit on all seasons for the app |
| Benchmarks | Class-frequency baseline and Bet365 odds converted to probabilities |

## 🛠️ Tools & Technologies

| Category | Tool | What it's used for |
|---|---|---|
| Language | <img src="https://cdn.simpleicons.org/python/3776AB" width="18"> Python | Core language for the whole project |
| Data handling | <img src="https://cdn.simpleicons.org/pandas/150458" width="18"> pandas | Loading, cleaning and feature engineering |
| Numerical computing | <img src="https://cdn.simpleicons.org/numpy/013243" width="18"> NumPy | Array maths and probability calculations |
| Machine learning | <img src="https://cdn.simpleicons.org/scikitlearn/F7931E" width="18"> scikit-learn | Logistic Regression, Random Forest, metrics |
| Machine learning | <img src="https://cdn.simpleicons.org/xgboost/189FDD" width="18"> XGBoost | Gradient boosting model |
| Visualisation | 📈 Matplotlib | Confusion matrix plot |
| Web app | <img src="https://cdn.simpleicons.org/streamlit/FF4B4B" width="18"> Streamlit | Interactive prediction app |
| Testing | <img src="https://cdn.simpleicons.org/pytest/0A9EDC" width="18"> pytest | Unit tests for leakage-free features |
| Version control | <img src="https://cdn.simpleicons.org/git/F05032" width="18"> Git & <img src="https://cdn.simpleicons.org/github/181717" width="18"> GitHub | Code hosting and history |
| Data source | ⚽ football-data.co.uk | Match results and bookmaker odds |

_Run `python -m src.train`, then paste the table from `docs/results.csv` here.

## 📈 Results

Evaluated on a held-out season, with models trained only on earlier seasons.

| Model | Accuracy | Log loss |
|---|---|---|
| Baseline (class frequencies) | 0.4218 | 1.0872 |
| Bookmaker odds (Bet365) | 0.4907 | 1.0181 |
| Logistic Regression | 0.4881 | 1.0297 |
| Random Forest | 0.4721 | 1.0723 |
| XGBoost | 0.4828 | 1.0553 |

Logistic Regression performed best (selected by log loss), improving clearly on the baseline and landing close to bookmaker-implied probabilities. The tree-based models overfit the limited training data. Results come from a single held-out season, so small differences are within noise.

Confusion matrix of the best model: `docs/confusion_matrix.png`

Football outcomes are inherently high-variance, so expect accuracy of roughly 50-55% on three classes. Even bookmaker odds land in that range.

## 📁 Project structure

```
football-match-predictor/
├── README.md
├── requirements.txt
├── data/raw/            # downloaded CSVs (git-ignored)
├── notebooks/           # exploratory analysis (add your EDA notebook here)
├── src/
│   ├── data.py          # download, cache and clean match data
│   ├── features.py      # leakage-free rolling form + Elo features
│   ├── train.py         # train, compare, evaluate and save models
│   └── app.py           # Streamlit app
├── tests/test_features.py
├── models/              # saved model + latest team state (created by train.py)
└── docs/                # results table, confusion matrix, screenshots
```
## 🚀 How to run

```bash
# 1. Clone and set up
git clone https://github.com/<your-username>/football-match-predictor.git
cd football-match-predictor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Train (downloads data on first run)
python -m src.train

# 3. Run the tests
pytest

# 4. Launch the app
streamlit run src/app.py
```

Useful options: `python -m src.train --test-season 2425`, `--refresh` to re-download the CSVs, `--seasons 2122 2223 2324 2425`.

## ☁️ Deploying on Streamlit Community Cloud

1. Run `python -m src.train` locally and commit `models/best_model.joblib`, `models/team_state.csv` and `docs/results.csv`.
2. Push the repo to GitHub.
3. On [share.streamlit.io](https://share.streamlit.io), create a new app, choose your repo, set the main file to `src/app.py`, and deploy.

 ## ⚠️ Limitations

- No information about injuries, lineups, transfers, managers or schedule congestion.
- Elo ratings start every team at 1500 and do not reset between seasons, so newly promoted teams start with a neutral rating.
- Only the Premier League is trained by default (other leagues work via `--league`, e.g. `SP1`).
- For learning and portfolio use only. This is not betting or financial advice.

## 🔮 Future improvements

- Shots-on-target and expected-goals features, and home/away-specific form
- Probability calibration (isotonic or Platt) with a reliability diagram
- Poisson model for scoreline prediction
- Walk-forward validation across several seasons
- Support for more leagues

## 🙏 Acknowledgements

Data: [football-data.co.uk](https://www.football-data.co.uk/).

## 📄 License

This project is licensed under the [MIT License](LICENSE).
