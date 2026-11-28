"""Compare logistic-regression and Random Forest voting ensembles."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
CATEGORICAL = ["Sex", "Embarked", "Title"]
NUMERICAL = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
FEATURES = CATEGORICAL + NUMERICAL
TARGET = "Survived"


def add_title(data):
    result = data.copy()
    result["Title"] = result["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    result["Title"] = result["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common = {"Mr", "Mrs", "Miss", "Master"}
    result.loc[~result["Title"].isin(common), "Title"] = "Rare"
    return result


def make_pipeline(model, scale_numeric=False):
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numerical_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numerical_steps.append(("scaler", StandardScaler()))
    numerical = Pipeline(steps=numerical_steps)
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical, CATEGORICAL),
            ("numerical", numerical, NUMERICAL),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def main():
    data = add_title(pd.read_csv(DATA_PATH))
    logistic = make_pipeline(LogisticRegression(max_iter=1000, random_state=42), scale_numeric=True)
    forest = make_pipeline(
        RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1)
    )
    candidates = [
        ("Logistic regression", logistic),
        ("Random Forest", forest),
        ("Soft vote equal weights", VotingClassifier([("lr", logistic), ("rf", forest)], voting="soft", weights=[1, 1], n_jobs=1)),
        ("Soft vote RF-weighted", VotingClassifier([("lr", logistic), ("rf", forest)], voting="soft", weights=[1, 2], n_jobs=1)),
        ("Hard vote", VotingClassifier([("lr", logistic), ("rf", forest)], voting="hard", n_jobs=1)),
    ]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=2026)
    results = []
    for name, model in candidates:
        scores = cross_val_score(model, data[FEATURES], data[TARGET], cv=cv, scoring="accuracy", n_jobs=-1)
        results.append((scores.mean(), scores.std(ddof=1), scores.min(), scores.max(), name))
    results.sort(reverse=True)
    print("Repeated stratified 5-fold CV: 5 repeats, 25 scores per candidate")
    for mean, std, minimum, maximum, name in results:
        print(f"{name:27s} | mean {mean:.4f}, std {std:.4f}, range {minimum:.4f}-{maximum:.4f}")


if __name__ == "__main__":
    main()
