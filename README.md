<div align="center">

# Titanic Survival Prediction

A reproducible, local-first study of feature engineering and model evaluation.

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Titanic-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/titanic)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[Setup](#setup) &middot; [Models](#models) &middot; [Data](#data--preprocessing) &middot; [Results](#experiments--results) &middot; [Concepts](docs/concepts.md)

</div>

## Setup

```bash
python -m pip install -r requirements.txt
```

Join the [Titanic competition](https://www.kaggle.com/competitions/titanic), accept its rules, then extract `train.csv` and `test.csv` into `data/raw/`.

```bash
python scripts/split_data.py
python exps/19_repeated_cv_model_comparison.py
python scripts/create_submissions.py
```

Competition data and generated CSVs are excluded from Git.

## Models

| Model | Approach |
|---|---|
| **Logistic regression** | Core passenger features plus `Title` extracted from `Name`; categorical features are one-hot encoded and numeric features scaled. |
| **Random Forest** | Same features with median imputation; the soft-voting candidate combines it with logistic regression, weighted toward the forest. |

## Data & preprocessing

`split_data.py` creates an 80:20 split of labeled `train.csv`, stratified by `Survived` with seed `42`. Imputation and encoding are fit inside each model pipeline. `test.csv` is reserved for final predictions and has no labels.

`Title` maps `Mlle`/`Ms` to `Miss`, `Mme` to `Mrs`, and groups uncommon titles as `Rare`.

## Experiments & results

<table align="center">
<thead>
<tr><th align="center">Candidate</th><th align="center">Holdout</th><th align="center">Repeated 5x5 CV<br>(mean +/- std)</th><th align="center">Kaggle</th></tr>
</thead>
<tbody>
<tr><td>Logistic regression + <code>Title</code></td><td align="center"><strong>0.8034</strong></td><td align="center">0.8303 +/- 0.0275</td><td align="center"><strong>0.76794</strong></td></tr>
<tr><td>Random Forest + <code>Title</code></td><td align="center">0.7978</td><td align="center">0.8438 +/- 0.0248</td><td align="center">0.75598</td></tr>
<tr><td>Tuned Random Forest</td><td align="center">0.7978</td><td align="center">0.8421 +/- 0.0249</td><td align="center">0.76315</td></tr>
<tr><td>RF-weighted soft voting</td><td align="center">0.7978</td><td align="center">0.8449 +/- 0.0240</td><td align="center">0.76076</td></tr>
</tbody>
</table>

`Title` improved logistic regression over the core-feature holdout baseline (0.7809). Family, cabin, ticket, and age-derived features did not improve the selected Random Forest. See [`exps/README.md`](exps/README.md) for the rationale and results of each experiment; [`eda.ipynb`](eda.ipynb) contains the exploratory analysis.

## Project layout

```text
data/       Raw and processed data (CSV files ignored)
eda.ipynb   Exploratory analysis
exps/       Numbered model and feature experiments
scripts/    Data splitting and submission generation
docs/       High-level explanations of methods and metrics
```
