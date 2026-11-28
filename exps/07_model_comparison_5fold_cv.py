"""Compare Titanic model and feature variants with the same stratified 5-fold CV."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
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
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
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
    numeric = Pipeline(steps=numeric_steps)
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", categorical, categorical_features),
            ("numerical", numeric, numerical_features),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessing), ("model", estimator)])


def main() -> None:
    data = prepare_data()
    target = data[TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    base_features = BASE_CATEGORICAL + BASE_NUMERICAL
    family_categorical = BASE_CATEGORICAL
    family_numerical = BASE_NUMERICAL + ["FamilySize", "IsAlone"]
    candidates = [
        (
            "Logistic regression | core + Title",
            data[base_features],
            make_pipeline(
                LogisticRegression(max_iter=1000, random_state=42),
                BASE_CATEGORICAL,
                BASE_NUMERICAL,
                scale_numeric=True,
            ),
        ),
        (
            "Logistic regression | core + Title + family features",
            data[family_categorical + family_numerical],
            make_pipeline(
                LogisticRegression(max_iter=1000, random_state=42),
                family_categorical,
                family_numerical,
                scale_numeric=True,
            ),
        ),
        (
            "Random Forest | core + Title",
            data[base_features],
            make_pipeline(
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=-1,
                ),
                BASE_CATEGORICAL,
                BASE_NUMERICAL,
            ),
        ),
        (
            "Extra Trees | core + Title",
            data[base_features],
            make_pipeline(
                ExtraTreesClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=-1,
                ),
                BASE_CATEGORICAL,
                BASE_NUMERICAL,
            ),
        ),
    ]

    results = []
    for name, features, pipeline in candidates:
        scores = cross_val_score(
            pipeline,
            features,
            target,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
        )
        results.append((name, scores.mean(), scores.std(ddof=1), scores))

    results.sort(key=lambda item: item[1], reverse=True)
    print("5-fold stratified CV accuracy (same folds for every candidate)")
    for rank, (name, mean, std, scores) in enumerate(results, start=1):
        fold_text = ", ".join(f"{score:.4f}" for score in scores)
        print(f"{rank}. {name}: {mean:.4f} +/- {std:.4f} | folds: {fold_text}")


if __name__ == "__main__":
    main()
