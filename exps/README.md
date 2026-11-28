# Experiment Log

All single-split scores use the fixed 80:20 holdout. Experiments 06-18 use 5-fold stratified CV on the training split; experiments 19-20 use five repeats of 5-fold CV. Scores are accuracy.

| # | Experiment and question | Result / takeaway |
|---:|---|---|
| 01 | Logistic regression with `Sex` and `Pclass` | Holdout: 0.7528. Initial baseline. |
| 02 | Add core fields: `Age`, `SibSp`, `Parch`, `Fare`, `Embarked` | Holdout: 0.7809. Better than two-field baseline. |
| 03 | Add `FamilySize` and `IsAlone` | Holdout: 0.7697. Did not help this split. |
| 04 | Extract passenger `Title` from `Name` | Logistic regression holdout: 0.8034. Best holdout result. |
| 05 | Random Forest with core fields and `Title` | Holdout: 0.7978. Below logistic regression. |
| 06 | Cross-validate logistic regression + `Title` | 5-fold mean: 0.8205 +/- 0.0482. |
| 07 | Compare logistic regression, Random Forest, Extra Trees, and family features | Random Forest led at 0.8457 +/- 0.0476; Extra Trees: 0.8317. |
| 08 | Tune RBF SVM `C` and `gamma` | 0.8359 +/- 0.0534; below Random Forest. |
| 09 | Small Random Forest parameter grid | Best: 0.8457 +/- 0.0426; same main settings as baseline. |
| 10 | Compare logistic regression and Random Forest on holdout | 0.8034 vs. 0.7978. |
| 11 | Add cabin presence/deck or ticket prefix | Best variant remained baseline RF (0.8457); new features did not help. |
| 12 | Try numeric and grouped family size with Random Forest | Best family variant: 0.8429; below baseline. |
| 13 | Drop one core field at a time | No removal improved mean CV; `Embarked` effect was small and uncertain. |
| 14 | Add age missingness, age bands, or sex-age bands | Best: 0.8443; no improvement over baseline. |
| 15 | Add ticket group size and fare per person | Best: 0.8429; fold-safe features did not help. |
| 16 | Randomized Random Forest search | Best single 5-fold result: 0.8485 +/- 0.0519; high variability. |
| 17 | Check tuned forest on holdout | 0.7978; tied the untuned forest. |
| 18 | Tune HistGradientBoosting | 0.8345 +/- 0.0423; below Random Forest. |
| 19 | Compare leading models with repeated CV | RF: 0.8438 +/- 0.0248; tuned RF: 0.8421; logistic regression: 0.8303. |
| 20 | Test hard/soft voting | RF-weighted soft vote: 0.8449 +/- 0.0240; only a small CV gain. |
| 21 | Compare leading candidates on holdout | Logistic: 0.8034; RF and soft vote: 0.7978. |

## Feature ablation summary

- `Title` was the only engineered feature with a clear gain in the initial holdout comparison.
- Family size, cabin presence/deck, ticket prefix/group size, fare per person, age bands, and age missingness did not beat the core Random Forest with `Title` under the tested CV setup.
- Removing any single core field did not improve CV. The small `Embarked` difference is within fold variation, so there is not enough evidence to drop it.
- Kaggle submissions: logistic regression + `Title` **0.76794**; RF baseline **0.75598**; tuned RF **0.76315**; RF-weighted soft vote **0.76076**.

The holdout and Kaggle scores are lower than CV estimates; use this as a reminder that small validation sets and repeated model selection can produce optimistic local scores.
