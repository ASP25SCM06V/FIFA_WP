# FIFA 2026 Match Predictor 

A machine learning model that predicts football match outcomes (Home Win / Draw / Away Win) using historical international match data, ELO ratings, and recent team form — built as a hands-on learning project covering the full ML pipeline from raw data to prediction.

## What this project does

Given any two national teams, the model predicts the probability of a Home Win, Draw, or Away Win for an upcoming match — built with FIFA World Cup 2026 in mind.

## Tech stack

- **Python 3.13**
- **pandas / numpy** — data loading and feature engineering
- **scikit-learn** — train/test split, evaluation metrics
- **XGBoost** — gradient-boosted classification model
- **ipywidgets** — interactive team-search dropdown in-notebook
- **VS Code + Jupyter** — development environment

## Dataset

Sourced from [martj42/international\_results](https://github.com/martj42/international_results) — 49,398+ international football results from 1872 to 2024.

| File | Used for |
|---|---|
| `results.csv` | Core match data — target variable, ELO, form, head-to-head |
| `goalscorers.csv` | (planned) penalty/own-goal feature engineering |
| `former_names.csv` | (planned) fixing ELO history for renamed nations |
| `shootouts.csv` | Not used — separate knockout-stage problem |

## How it works

1. **Target variable** — match result encoded as Home Win (`H`), Draw (`D`), or Away Win (`A`)
2. **ELO ratings** — a dynamic skill rating computed from scratch across full match history; updates after every match based on result and opponent strength
3. **Form & head-to-head features** — rolling 5-match form per team, plus historical head-to-head win rate and goal difference
4. **Model** — XGBoost classifier (gradient-boosted decision trees), chosen over Random Forest for its sequential error-correction approach
5. **Time-based train/test split** — trained on older matches, tested on more recent ones, avoiding data leakage from random shuffling

## Setup

```bash
git clone <your-repo-url>
cd fifa2026-predictor
python -m venv .venv
.venv\Scripts\Activate        # Windows
pip install pandas numpy scikit-learn matplotlib seaborn xgboost ipywidgets
```

Open `predictor.ipynb` in VS Code, select the `.venv` kernel, and run all cells top to bottom.

## Results

| Model | Accuracy |
|---|---|
| Logistic Regression | ~60% |
| Random Forest | ~60% |
| **XGBoost** | **~60%** |

Top predictive feature: **ELO difference** between teams, accounting for the largest share of model decisions.

## Project status

Work in progress — currently exploring goal-scorer-level features and a full ELO history computed for every nation in the dataset (not just a hardcoded shortlist).

## License

For educational purposes. Dataset license per original source repo.