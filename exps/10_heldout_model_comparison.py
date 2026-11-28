"""Final held-out validation comparison for the selected Titanic models."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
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


def build_pipeline(estimator, scale_numeric: bool) -> Pipeline:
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
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("numerical", numerical, NUMERICAL_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def main() -> None:
    train_data = add_title_feature(pd.read_csv(DATA_DIR / "train_split.csv"))
    validation_data = add_title_feature(pd.read_csv(DATA_DIR / "validation_split.csv"))
    x_train, y_train = train_data[FEATURES], train_data[TARGET]
    x_valid, y_valid = validation_data[FEATURES], validation_data[TARGET]

    candidates = [
        (
            "Logistic regression with Title",
            build_pipeline(LogisticRegression(max_iter=1000, random_state=42), True),
        ),
        (
            "Tuned Random Forest with Title",
            build_pipeline(
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    max_depth=None,
                    random_state=42,
                    n_jobs=-1,
                ),
                False,
            ),
        ),
    ]
    print("Held-out validation results (validation_split.csv was not used for model selection):")
    for name, model in candidates:
        model.fit(x_train, y_train)
        predictions = model.predict(x_valid)
        score = accuracy_score(y_valid, predictions)
        print(f"{name}: {score:.4f}")


if __name__ == "__main__":
    main()
