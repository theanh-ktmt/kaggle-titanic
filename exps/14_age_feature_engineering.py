"""Evaluate age missingness, age bands, and sex-age interaction features."""

from pathlib import Path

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
CATEGORICAL_BASE = ["Sex", "Embarked", "Title"]
NUMERICAL_BASE = ["Pclass", "Age", "SibSp", "Parch", "Fare"]


def prepare_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data["Title"] = data["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    data["Title"] = data["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    data.loc[~data["Title"].isin(common_titles), "Title"] = "Rare"

    data["AgeMissing"] = data["Age"].isna().astype(int)
    age_band = pd.cut(data["Age"], bins=[0, 5, 12, 18, 30, 50, 80], labels=False)
    data["AgeBand"] = age_band.astype("Int64").astype(str).replace("<NA>", "Unknown")
    data["SexAgeBand"] = data["Sex"].astype(str) + "_" + data["AgeBand"]
    return data


def make_model(estimator, categorical_features, numerical_features, scale_numeric=False):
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
    variants = [
        ("Title baseline", CATEGORICAL_BASE, NUMERICAL_BASE),
        ("+ AgeMissing", CATEGORICAL_BASE, NUMERICAL_BASE + ["AgeMissing"]),
        ("+ AgeBand", CATEGORICAL_BASE + ["AgeBand"], NUMERICAL_BASE),
        ("+ SexAgeBand", CATEGORICAL_BASE + ["SexAgeBand"], NUMERICAL_BASE),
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
    for label, categorical, numerical in variants:
        features = categorical + numerical
        for model_name, estimator, scale in estimators:
            scores = cross_val_score(
                make_model(estimator, categorical, numerical, scale),
                data[features],
                data[TARGET],
                cv=cv,
                scoring="accuracy",
                n_jobs=-1,
            )
            results.append((scores.mean(), scores.std(ddof=1), model_name, label, scores))

    results.sort(key=lambda item: item[0], reverse=True)
    print("5-fold stratified CV for age feature variants")
    for mean, std, model_name, label, scores in results:
        fold_text = ", ".join(f"{score:.4f}" for score in scores)
        print(f"{model_name:18s} | {label:16s} | {mean:.4f} +/- {std:.4f} | {fold_text}")


if __name__ == "__main__":
    main()
