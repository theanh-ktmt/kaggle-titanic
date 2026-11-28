"""Tune histogram gradient boosting with stratified five-fold cross-validation."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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


def main():
    data = add_title(pd.read_csv(DATA_PATH))
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numerical = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical, CATEGORICAL),
            ("numerical", numerical, NUMERICAL),
        ],
        sparse_threshold=0,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", HistGradientBoostingClassifier(random_state=42)),
        ]
    )
    parameter_grid = {
        "model__learning_rate": [0.03, 0.1],
        "model__max_iter": [100, 200, 300],
        "model__max_leaf_nodes": [7, 15],
        "model__l2_regularization": [0.0, 1.0],
    }
    search = GridSearchCV(
        pipeline,
        parameter_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    search.fit(data[FEATURES], data[TARGET])
    print(f"Candidates: {len(search.cv_results_)}")
    print(f"Best 5-fold CV accuracy: {search.best_score_:.4f}")
    print(f"Best parameters: {search.best_params_}")
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    columns = ["mean_test_score", "std_test_score", "param_model__learning_rate", "param_model__max_iter", "param_model__max_leaf_nodes", "param_model__l2_regularization"]
    print("\nTop 8 candidates:")
    print(results[columns].head(8).to_string(index=False))
    print("\nReference tuned Random Forest: 0.8485 mean CV accuracy")


if __name__ == "__main__":
    main()
