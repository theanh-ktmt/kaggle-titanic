"""Randomized hyperparameter search for the title-based Random Forest."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
TARGET = "Survived"
CATEGORICAL = ["Sex", "Embarked", "Title"]
NUMERICAL = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
FEATURES = CATEGORICAL + NUMERICAL


def add_title(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["Title"] = result["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    result["Title"] = result["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    result.loc[~result["Title"].isin(common_titles), "Title"] = "Rare"
    return result


def main() -> None:
    data = add_title(pd.read_csv(DATA_PATH))
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numerical = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical, CATEGORICAL),
            ("numerical", numerical, NUMERICAL),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(random_state=42, n_jobs=1)),
        ]
    )
    parameter_space = {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [None, 5, 8, 12],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 3, 4],
        "model__max_features": ["sqrt", 0.5, 0.8],
        "model__bootstrap": [True, False],
        "model__class_weight": [None, "balanced_subsample"],
    }
    search = RandomizedSearchCV(
        pipeline,
        parameter_space,
        n_iter=24,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=-1,
        random_state=42,
        refit=True,
        return_train_score=False,
    )
    search.fit(data[FEATURES], data[TARGET])

    print(f"Search candidates: {len(search.cv_results_)}")
    print(f"Best 5-fold CV accuracy: {search.best_score_:.4f}")
    print(f"Best parameters: {search.best_params_}")
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    columns = [
        "mean_test_score",
        "std_test_score",
        "param_model__n_estimators",
        "param_model__max_depth",
        "param_model__min_samples_split",
        "param_model__min_samples_leaf",
        "param_model__max_features",
        "param_model__bootstrap",
        "param_model__class_weight",
    ]
    print("\nTop 8 candidates:")
    print(results[columns].head(8).to_string(index=False))
    print("\nReference before tuning: 0.8457 mean CV accuracy")


if __name__ == "__main__":
    main()
