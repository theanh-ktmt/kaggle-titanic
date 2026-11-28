"""Test family-size representations with Random Forest and stratified 5-fold CV."""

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
CATEGORICAL_BASE = ["Sex", "Embarked", "Title"]
NUMERICAL_BASE = ["Pclass", "Age", "SibSp", "Parch", "Fare"]


def prepare_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data["Title"] = data["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    data["Title"] = data["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    data.loc[~data["Title"].isin(common_titles), "Title"] = "Rare"
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
    data["FamilyGroup"] = pd.cut(
        data["FamilySize"],
        bins=[0, 1, 4, float("inf")],
        labels=["Alone", "Small", "Large"],
    ).astype(str)
    return data


def make_model(categorical_features, numerical_features):
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numerical = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical, categorical_features),
            ("numerical", numerical, numerical_features),
        ]
    )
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
    data = prepare_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    variants = [
        ("Title baseline", CATEGORICAL_BASE, NUMERICAL_BASE),
        ("+ FamilySize", CATEGORICAL_BASE, NUMERICAL_BASE + ["FamilySize"]),
        ("+ FamilySize + IsAlone", CATEGORICAL_BASE, NUMERICAL_BASE + ["FamilySize", "IsAlone"]),
        ("+ FamilyGroup", CATEGORICAL_BASE + ["FamilyGroup"], NUMERICAL_BASE),
    ]
    results = []
    for name, categorical, numerical in variants:
        features = categorical + numerical
        scores = cross_val_score(
            make_model(categorical, numerical),
            data[features],
            data[TARGET],
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
        )
        results.append((scores.mean(), scores.std(ddof=1), name, scores))

    results.sort(key=lambda row: row[0], reverse=True)
    print("5-fold stratified CV for family feature variants (same folds)")
    for mean, std, name, scores in results:
        fold_text = ", ".join(f"{score:.4f}" for score in scores)
        print(f"{name:28s} | {mean:.4f} +/- {std:.4f} | {fold_text}")


if __name__ == "__main__":
    main()
