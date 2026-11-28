"""Train four Titanic candidates on all labeled data and write submissions."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "submissions"
CATEGORICAL = ["Sex", "Embarked", "Title"]
NUMERICAL = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
FEATURES = CATEGORICAL + NUMERICAL
TARGET = "Survived"


def add_title(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["Title"] = result["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    result["Title"] = result["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    result.loc[~result["Title"].isin(common_titles), "Title"] = "Rare"
    return result


def make_pipeline(estimator, scale_numeric: bool) -> Pipeline:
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
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def main() -> None:
    train_data = add_title(pd.read_csv(RAW_DIR / "train.csv"))
    test_data = add_title(pd.read_csv(RAW_DIR / "test.csv"))
    x_train, y_train = train_data[FEATURES], train_data[TARGET]
    x_test = test_data[FEATURES]

    logistic = make_pipeline(LogisticRegression(max_iter=1000, random_state=42), scale_numeric=True)
    forest = make_pipeline(
        RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
        scale_numeric=False,
    )
    tuned_forest = make_pipeline(
        RandomForestClassifier(
            n_estimators=600,
            min_samples_split=5,
            min_samples_leaf=3,
            max_features="sqrt",
            max_depth=None,
            random_state=42,
            n_jobs=-1,
        ),
        scale_numeric=False,
    )
    candidates = {
        "submission_logistic_title.csv": logistic,
        "submission_random_forest_title.csv": forest,
        "submission_random_forest_tuned.csv": tuned_forest,
        "submission_soft_vote_rf_weighted.csv": VotingClassifier(
            estimators=[("logistic", logistic), ("random_forest", forest)],
            voting="soft",
            weights=[1, 2],
            n_jobs=1,
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, model in candidates.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test).astype(int)
        submission = pd.DataFrame(
            {
                "PassengerId": test_data["PassengerId"],
                "Survived": predictions,
            }
        )
        output_path = OUTPUT_DIR / filename
        submission.to_csv(output_path, index=False)
        print(f"Created {output_path.relative_to(PROJECT_ROOT)} ({len(submission)} rows)")
        print(f"Predicted survivors: {predictions.sum()} / {len(predictions)}")


if __name__ == "__main__":
    main()
