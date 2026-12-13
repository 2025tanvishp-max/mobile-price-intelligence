# Mobile Price Range – Model Comparison Dashboard

A reproducible machine-learning coursework project for comparing four classifiers and predicting a smartphone's price band from its specifications.

## Project contents

- `dataset/mobile_prices.csv` – 1,500 synthetic phone records generated with seed 42.
- `notebooks/model_evaluation.ipynb` – documented cross-validation study.
- `generate_dataset.py` – regenerates the synthetic dataset.
- `train_models.py` – runs 5-fold cross-validation and saves the best model.
- `models/best_model.pkl` – fitted best-performing model bundle.
- `models/cross_validation_scores.csv` – mean accuracy and standard deviation.
- `app.py` – Streamlit dashboard with Model Comparison and Price Predictor tabs.
- `assets/` – stylesheet and animated background.
- `.streamlit/config.toml` – dark theme and fonts.
- `static/fonts/` – UnifrakturMaguntia, Space Grotesk and the earlier Oswald files (SIL Open Font License).
- `screenshots/` – save your genuine screenshots of both tabs here after running the app.

## Setup

Use Python 3.11 or newer. Run all commands from the project folder so that the theme in `.streamlit/config.toml` is picked up.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the project

From the root `Mobile-Price-Prediction` directory:

```bash
python generate_dataset.py
python train_models.py
streamlit run app.py
```

Streamlit opens the dashboard in your browser, usually at `http://localhost:8501`.

## Evaluation method

- Four classifiers: Logistic Regression, K-Nearest Neighbors, Decision Tree, and Support Vector Classifier.
- Five-fold `StratifiedKFold` cross-validation with shuffling and random seed 42.
- Metric: classification accuracy.
- Reported statistics: mean and population standard deviation (`numpy.std`, `ddof=0`) of the five fold scores.
- StandardScaler is included in pipelines for Logistic Regression, KNN and SVC. This ensures the scaler is fitted only on each training fold.
- The best model is selected by highest mean CV accuracy and then fitted on the complete cleaned dataset for prediction.

## Dataset and limitations

This is a **synthetic teaching dataset**, not a collection of real commercial phone specifications or verified retail prices. The target classes are generated from a seeded latent score based on the supplied features and noise, then divided into four quantile-based bands. Therefore, model results demonstrate an evaluation workflow; they should not be interpreted as real-world market performance.

The class encoding is:
- `0`: Low
- `1`: Medium
- `2`: High
- `3`: Premium

## Demo evidence

Run the app and capture:
1. The Model Comparison tab showing the score table, chart and model justification.
2. The Price Predictor tab showing the specification controls and a prediction result.

Save them as:
- `screenshots/model_comparison.png`
- `screenshots/price_predictor.png`

Do not submit placeholder or fabricated screenshots; capture the running app on your computer.
