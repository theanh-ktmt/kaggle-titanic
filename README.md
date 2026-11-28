# Titanic Survival Prediction

A reproducible, local-first study of feature engineering and model evaluation for Kaggle's Titanic competition.

## Setup (Linux)

```bash
git clone https://github.com/theanh-ktmt/kaggle-titanic.git
cd kaggle-titanic
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
```

Join the [competition](https://www.kaggle.com/competitions/titanic), accept its rules, and extract `train.csv` and `test.csv` into `data/raw/`. Then create the stratified split and run an experiment:

```bash
python scripts/split_data.py
python exps/19_repeated_cv_model_comparison.py
```

Create both candidate submission files with `python scripts/create_submissions.py`. Competition data and generated CSVs are excluded from Git.

## Models

- **Logistic regression:** uses core passenger features plus `Title` extracted from `Name`; categorical features are one-hot encoded and numeric features scaled.
- **Random Forest:** uses the same features and median imputation; the soft-voting candidate combines it with logistic regression, weighted toward the forest.

## Data and preprocessing

`split_data.py` divides labeled `train.csv` into an 80:20 train/validation split, stratified by `Survived`, with seed `42`. Imputation and encoding are fit within each model pipeline. `test.csv` is reserved for final predictions and has no labels.

## Experiments and results

| Candidate | Holdout accuracy | Repeated 5x5 CV (mean +/- std) | Kaggle score |
|---|---:|---:|---:|
| Logistic regression + `Title` | **0.8034** | 0.8303 +/- 0.0275 | **0.76794** |
| Random Forest + `Title` | 0.7978 | 0.8438 +/- 0.0248 | - |
| Tuned Random Forest | 0.7978 | 0.8421 +/- 0.0249 | - |
| RF-weighted soft voting | 0.7978 | 0.8449 +/- 0.0240 | 0.76076 |

`Title` improved logistic regression over the core-feature holdout baseline (0.7809). Family, cabin, ticket, and age-derived features did not improve the selected Random Forest. See numbered scripts in `exps/` for the full experiment trail; `eda.ipynb` contains the exploratory analysis.

## Project layout

```text
data/       Raw and processed data (CSV files ignored)
eda.ipynb   Exploratory analysis
exps/       Numbered model and feature experiments
scripts/    Data splitting and submission generation
```
