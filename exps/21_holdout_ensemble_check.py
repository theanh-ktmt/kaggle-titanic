"""Compare Random Forest and its soft-voting ensemble on held-out validation."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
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


def make_pipeline(model, scale_numeric=False):
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numerical = Pipeline(steps=numeric_steps)
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical, CATEGORICAL),
            ("numerical", numerical, NUMERICAL),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def main():
    train = add_title(pd.read_csv(DATA_DIR / "train_split.csv"))
    validation = add_title(pd.read_csv(DATA_DIR / "validation_split.csv"))
    x_train, y_train = train[FEATURES], train[TARGET]
    x_valid, y_valid = validation[FEATURES], validation[TARGET]
    logistic = make_pipeline(LogisticRegression(max_iter=1000, random_state=42), True)
    forest = make_pipeline(
        RandomForestClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=1)
    )
    candidates = [
        ("Logistic regression", logistic),
        ("Random Forest", forest),
        ("Soft vote with RF weight 2", VotingClassifier([("lr", logistic), ("rf", forest)], voting="soft", weights=[1, 2], n_jobs=1)),
    ]
    print("Held-out validation scores (178 rows):")
    for name, model in candidates:
        model.fit(x_train, y_train)
        score = accuracy_score(y_valid, model.predict(x_valid))
        print(f"{name}: {score:.4f}")


if __name__ == "__main__":
    main()
