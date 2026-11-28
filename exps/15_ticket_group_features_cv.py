"""Test ticket-group size and per-person fare using fold-safe feature learning."""

from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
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


class TicketFeatureAdder(BaseEstimator, TransformerMixin):
    """Learn ticket frequencies on each training fold and add ticket features."""

    def fit(self, X: pd.DataFrame, y=None):
        tickets = X["Ticket"].fillna("UNKNOWN").astype(str)
        self.ticket_counts_ = tickets.value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        tickets = result["Ticket"].fillna("UNKNOWN").astype(str)
        result["TicketGroupSize"] = tickets.map(self.ticket_counts_).fillna(1).astype(int)
        result["FarePerPerson"] = result["Fare"] / result["TicketGroupSize"]
        return result


def prepare_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data["Title"] = data["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    data["Title"] = data["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    data.loc[~data["Title"].isin(common_titles), "Title"] = "Rare"
    return data


def make_pipeline(numerical_features):
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numerical = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical, CATEGORICAL_BASE),
            ("numerical", numerical, numerical_features),
        ]
    )
    return Pipeline(
        steps=[
            ("ticket_features", TicketFeatureAdder()),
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
    input_features = CATEGORICAL_BASE + NUMERICAL_BASE + ["Ticket"]
    variants = [
        ("Title baseline", NUMERICAL_BASE),
        ("+ TicketGroupSize", NUMERICAL_BASE + ["TicketGroupSize"]),
        ("+ FarePerPerson", NUMERICAL_BASE + ["FarePerPerson"]),
        ("+ both ticket features", NUMERICAL_BASE + ["TicketGroupSize", "FarePerPerson"]),
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for name, numeric_columns in variants:
        scores = cross_val_score(
            make_pipeline(numeric_columns),
            data[input_features],
            data[TARGET],
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
        )
        results.append((scores.mean(), scores.std(ddof=1), name, scores))

    results.sort(key=lambda row: row[0], reverse=True)
    print("5-fold stratified CV; ticket counts are learned separately inside each fold")
    for mean, std, name, scores in results:
        fold_text = ", ".join(f"{score:.4f}" for score in scores)
        print(f"{name:25s} | {mean:.4f} +/- {std:.4f} | {fold_text}")


if __name__ == "__main__":
    main()
