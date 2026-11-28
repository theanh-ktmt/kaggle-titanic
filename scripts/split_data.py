"""Create reproducible stratified train/validation CSV splits for Titanic."""

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "raw" / "train.csv", help="Input labeled CSV")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "processed", help="Directory for output CSV files")
    parser.add_argument("--validation-size", type=float, default=0.2, help="Fraction assigned to validation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    if not 0 < args.validation_size < 1:
        raise ValueError("--validation-size must be between 0 and 1.")

    data = pd.read_csv(args.input)
    if "Survived" not in data.columns:
        raise ValueError("Input CSV must contain the 'Survived' target column.")

    train_parts = []
    validation_parts = []
    for label, group in data.groupby("Survived", sort=True):
        if len(group) < 2:
            raise ValueError(f"Class {label!r} needs at least two rows to split.")
        shuffled = group.sample(frac=1, random_state=args.seed + int(label))
        n_validation = max(1, round(len(group) * args.validation_size))
        n_validation = min(n_validation, len(group) - 1)
        validation_parts.append(shuffled.iloc[:n_validation])
        train_parts.append(shuffled.iloc[n_validation:])

    train_data = pd.concat(train_parts).sample(frac=1, random_state=args.seed)
    validation_data = pd.concat(validation_parts).sample(frac=1, random_state=args.seed + 1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train_split.csv"
    validation_path = args.output_dir / "validation_split.csv"
    train_data.to_csv(train_path, index=False)
    validation_data.to_csv(validation_path, index=False)

    print(f"Training set:   {train_path} ({len(train_data)} rows)")
    print(f"Validation set: {validation_path} ({len(validation_data)} rows)")
    proportions = pd.DataFrame({
        "overall": data["Survived"].value_counts(normalize=True).sort_index(),
        "train": train_data["Survived"].value_counts(normalize=True).sort_index(),
        "validation": validation_data["Survived"].value_counts(normalize=True).sort_index(),
    })
    print("\nSurvived class proportions:")
    print(proportions.round(4).to_string())


if __name__ == "__main__":
    main()
