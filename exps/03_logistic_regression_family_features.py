"""Evaluate family-related features with Titanic logistic regression."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
CATEGORICAL_FEATURES = ["Sex", "Embarked"]
NUMERICAL_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET = "Survived"


def add_family_features(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["FamilySize"] = result["SibSp"] + result["Parch"] + 1
    result["IsAlone"] = (result["FamilySize"] == 1).astype(int)
    return result


def main() -> None:
    train_data = add_family_features(pd.read_csv(DATA_DIR / "train_split.csv"))
    validation_data = add_family_features(pd.read_csv(DATA_DIR / "validation_split.csv"))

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
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    model.fit(train_data[FEATURES], train_data[TARGET])
    predictions = model.predict(validation_data[FEATURES])
    accuracy = accuracy_score(validation_data[TARGET], predictions)

    print(f"Features: {', '.join(FEATURES)}")
    print(f"Training rows: {len(train_data)}")
    print(f"Validation rows: {len(validation_data)}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(validation_data[TARGET], predictions))
    print("\nClassification report:")
    print(classification_report(validation_data[TARGET], predictions, zero_division=0))


if __name__ == "__main__":
    main()
