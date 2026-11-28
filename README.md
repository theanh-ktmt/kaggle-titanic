# Titanic: Machine Learning from Disaster

A compact local workflow for the Kaggle Titanic competition. The experiments compare logistic regression, tree models, feature engineering, and cross-validation.

## Setup (Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
```

Join the [Titanic competition](https://www.kaggle.com/competitions/titanic), accept its rules, then download and extract `train.csv`, `test.csv`, and `gender_submission.csv` into `data/raw/`. Competition data and generated CSVs are intentionally excluded from Git.

Create the reproducible stratified 80:20 split and run an experiment:

```bash
python scripts/split_data.py
python exps/04_logistic_regression_title_feature.py
python exps/19_repeated_cv_model_comparison.py
```

Generate both Kaggle submission files after selecting a model:

```bash
python scripts/create_submissions.py
```

## Two main approaches

- **Logistic regression with `Title`:** interpretable baseline using `Sex`, `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`, and a title extracted from `Name`.
- **Random Forest with `Title`:** captures nonlinear patterns and feature interactions. A soft-voting variant combines logistic regression and Random Forest, weighted toward the forest.

## Preprocessing and data split

`train.csv` contains the `Survived` target; `test.csv` does not. `scripts/split_data.py` splits the labeled training data into `data/processed/train_split.csv` and `validation_split.csv`, stratified by `Survived`, with an 80:20 ratio and seed `42`. Use the training split for model fitting and CV; keep validation for a final check. Never fit on `test.csv`.

The model pipelines impute categorical values with the most frequent category and one-hot encode them. Numeric values are median-imputed; logistic regression also standardizes numeric features. `Title` normalizes `Mlle`/`Ms` to `Miss`, `Mme` to `Mrs`, and groups uncommon titles as `Rare`.

## Ablation experiments and results

| Experiment | Result |
|---|---:|
| Logistic regression, `Sex` + `Pclass` (holdout) | 0.7528 |
| Core features, logistic regression (holdout) | 0.7809 |
| Add family features (holdout) | 0.7697 |
| Add `Title`, logistic regression (holdout) | **0.8034** |
| Add `Title`, Random Forest (holdout) | 0.7978 |
| Random Forest + `Title` (repeated 5x5 CV) | 0.8438 +/- 0.0248 |
| Tuned Random Forest (repeated 5x5 CV) | 0.8421 +/- 0.0249 |
| RF-weighted soft voting (repeated 5x5 CV) | 0.8449 +/- 0.0240 |
| Logistic regression + `Title` (repeated 5x5 CV) | 0.8303 +/- 0.0275 |
| Best single 5-fold RF search (CV; not confirmed on holdout) | 0.8485 +/- 0.0519 |

Adding family, cabin, ticket, and age-derived features did not improve the Random Forest baseline. Drop-one ablation found no clear reason to remove a core field; `Embarked` had only a small and uncertain effect. Kaggle scores from the two submitted files were 0.76794 (logistic regression) and 0.76076 (soft voting).

Numbered scripts in `exps/` preserve the experiment order. `eda.ipynb` contains the exploratory analysis.
