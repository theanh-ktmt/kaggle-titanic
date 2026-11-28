"""Ablate individual core features from the selected Titanic Random Forest."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
TARGET = "Survived"
CATEGORICAL = ["Sex", "Embarked", "Title"]
NUMERICAL = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
ALL_FEATURES = CATEGORICAL + NUMERICAL


def add_title(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["Title"] = result["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    result["Title"] = result["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    result.loc[~result["Title"].isin(common_titles), "Title"] = "Rare"
    return result


def make_model(categorical_features, numerical_features):
    transformers = []
    if categorical_features:
        categorical = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical, categorical_features))
    if numerical_features:
        numerical = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
        transformers.append(("numerical", numerical, numerical_features))
    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )


def main() -> None:
    data = add_title(pd.read_csv(DATA_PATH))
    variants = [("All features", ALL_FEATURES)]
    for feature in ALL_FEATURES:
        variants.append((f"Without {feature}", [item for item in ALL_FEATURES if item != feature]))
    variants.append(("Without SibSp and Parch", [f for f in ALL_FEATURES if f not in {"SibSp", "Parch"}]))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for name, features in variants:
        categorical = [feature for feature in CATEGORICAL if feature in features]
        numerical = [feature for feature in NUMERICAL if feature in features]
        scores = cross_val_score(
            make_model(categorical, numerical),
            data[features],
            data[TARGET],
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
        )
        results.append((scores.mean(), scores.std(ddof=1), name))

    results.sort(key=lambda row: row[0], reverse=True)
    print("Drop-one-feature ablation; 5-fold stratified CV with identical folds")
    print("Reference all-feature score: 0.8457")
    for mean, std, name in results:
        delta = mean - 0.8457
        print(f"{name:28s} | {mean:.4f} +/- {std:.4f} | change vs reference: {delta:+.4f}")


if __name__ == "__main__":
    main()
