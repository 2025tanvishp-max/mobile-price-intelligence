"""
Train and compare four classifiers using stratified 5-fold CV.
Run: python train_models.py
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

SEED = 42
DATA_PATH = Path("dataset/mobile_prices.csv")
MODEL_PATH = Path("models/best_model.pkl")
SCORES_PATH = Path("models/cross_validation_scores.csv")
FEATURES = ["ram_mb", "battery_power_mah", "camera_mp", "screen_size_in"]
LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Premium"}

def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=SEED))
        ]),
        "K-Nearest Neighbors": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=7))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=5, random_state=SEED
        ),
        "Support Vector Classifier": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=2.0, gamma="scale"))
        ])
    }

def main():
    data = pd.read_csv(DATA_PATH)
    data = data.drop_duplicates(subset="model_name", keep="first")
    data = data.dropna(subset=FEATURES + ["price_range"])
    X, y = data[FEATURES], data["price_range"].astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    models = build_models()
    for name, estimator in models.items():
        result = cross_validate(estimator, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
        rows.append({
            "Model": name,
            "Mean Accuracy": result["test_score"].mean(),
            "Std. Deviation": result["test_score"].std()
        })
        print(f"{name}: {result['test_score'].mean():.4f} "
              f"+/- {result['test_score'].std():.4f}")

    scores = pd.DataFrame(rows).sort_values(
        "Mean Accuracy", ascending=False
    ).reset_index(drop=True)
    best_name = scores.loc[0, "Model"]
    best_model = models[best_name].fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": best_model,
        "model_name": best_name,
        "feature_names": FEATURES,
        "class_labels": LABELS,
        "random_seed": SEED
    }, MODEL_PATH)
    scores.to_csv(SCORES_PATH, index=False)
    print(f"\nSelected model: {best_name}")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved scores to {SCORES_PATH}")

if __name__ == "__main__":
    main()
