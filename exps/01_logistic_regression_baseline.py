"""Train and evaluate a first Titanic logistic-regression baseline."""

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
FEATURES = ["Sex", "Pclass"]
TARGET = "Survived"


def main() -> None:
    train_data = pd.read_csv(DATA_DIR / "train_split.csv")
    validation_data = pd.read_csv(DATA_DIR / "validation_split.csv")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "sex",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                ["Sex"],
            ),
            (
                "pclass",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["Pclass"],
            ),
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
