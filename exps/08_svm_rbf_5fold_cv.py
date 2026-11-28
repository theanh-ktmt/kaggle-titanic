"""Tune an RBF SVM for Titanic with stratified five-fold cross-validation."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title"]
NUMERICAL_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET = "Survived"


def add_title_feature(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["Title"] = result["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    result["Title"] = result["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    result.loc[~result["Title"].isin(common_titles), "Title"] = "Rare"
    return result


def main() -> None:
    data = add_title_feature(pd.read_csv(DATA_PATH))
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", SVC(kernel="rbf")),
        ]
    )
    parameter_grid = {
        "model__C": [0.1, 1, 10, 100],
        "model__gamma": ["scale", 0.01, 0.1],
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

    print(f"Best 5-fold CV accuracy: {search.best_score_:.4f}")
    print(f"Best parameters: {search.best_params_}")
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    print("\nTop parameter combinations:")
    print(results[["mean_test_score", "std_test_score", "param_model__C", "param_model__gamma"]].head(8).to_string(index=False))
    print("\nFor comparison, experiment 07 Random Forest CV accuracy was 0.8457.")


if __name__ == "__main__":
    main()
