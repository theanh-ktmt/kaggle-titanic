"""Compare cabin and ticket feature engineering with stratified 5-fold CV."""

from pathlib import Path
import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
TARGET = "Survived"
BASE_CATEGORICAL = ["Sex", "Embarked", "Title"]
BASE_NUMERICAL = ["Pclass", "Age", "SibSp", "Parch", "Fare"]


def prepare_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data["Title"] = data["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    data["Title"] = data["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    data.loc[~data["Title"].isin(common_titles), "Title"] = "Rare"

    cabin = data["Cabin"].fillna("").str.upper()
    data["HasCabin"] = cabin.ne("").astype(int)
    data["CabinDeck"] = cabin.str.extract(r"([A-Z])", expand=False).fillna("Unknown")

    def ticket_prefix(ticket: str) -> str:
        prefix = re.sub(r"[0-9./ ]", "", str(ticket)).upper()
        return prefix if prefix else "Numeric"

    data["TicketPrefix"] = data["Ticket"].map(ticket_prefix)
    return data


def make_pipeline(estimator, categorical_features, numerical_features, scale_numeric=False):
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numerical = Pipeline(steps=numeric_steps)
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", categorical, categorical_features),
            ("numerical", numerical, numerical_features),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessing), ("model", estimator)])


def main() -> None:
    data = prepare_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    feature_sets = [
        ("Title baseline", BASE_CATEGORICAL, BASE_NUMERICAL),
        ("+ HasCabin", BASE_CATEGORICAL + ["HasCabin"], BASE_NUMERICAL),
        ("+ CabinDeck", BASE_CATEGORICAL + ["CabinDeck"], BASE_NUMERICAL),
        ("+ TicketPrefix", BASE_CATEGORICAL + ["TicketPrefix"], BASE_NUMERICAL),
    ]
    estimators = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=42), True),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=42,
                n_jobs=1,
            ),
            False,
        ),
    ]

    results = []
    for feature_label, categorical, numerical in feature_sets:
        columns = categorical + numerical
        for model_name, estimator, scale in estimators:
            pipeline = make_pipeline(estimator, categorical, numerical, scale_numeric=scale)
            scores = cross_val_score(
                pipeline,
                data[columns],
                data[TARGET],
                cv=cv,
                scoring="accuracy",
                n_jobs=-1,
            )
            results.append((scores.mean(), scores.std(ddof=1), feature_label, model_name, scores))

    results.sort(key=lambda row: row[0], reverse=True)
    print("5-fold stratified CV; all candidates use identical folds")
    print("Reference: Random Forest + Title = 0.8457 mean accuracy")
    for mean, std, feature_label, model_name, scores in results:
        fold_text = ", ".join(f"{score:.4f}" for score in scores)
        print(f"{model_name:18s} | {feature_label:16s} | {mean:.4f} +/- {std:.4f} | {fold_text}")


if __name__ == "__main__":
    main()
