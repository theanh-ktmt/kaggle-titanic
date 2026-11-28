# Metrics, Validation, and Results

## Accuracy

Accuracy is the fraction of predictions that match the true labels:

$$\mathrm{Accuracy} = \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}(\hat y_i=y_i) = \frac{TP+TN}{TP+TN+FP+FN}$$

$TP$ and $TN$ are correctly predicted survivors and non-survivors; $FP$ and $FN$ are the two kinds of mistake. Higher is better, and accuracy is the Titanic competition metric. Accuracy gives both mistake types equal weight, so a confusion matrix is useful for seeing which class the model gets wrong.

## Holdout and stratified splitting

The project reserves 20% of the labeled data as a **holdout** (validation set). It is separate from both the training portion and Kaggle's unlabeled test set. A **stratified split** preserves roughly the same proportions of survivors and non-survivors in each partition. This reduces the chance that a small validation set has an unusually different class balance.

## Cross-validation

In $K$-fold cross-validation (CV), divide the training portion into $K$ parts. Fit on $K-1$ parts and score on the remaining part, repeating until every part has been held out once. The average score is

$$\bar s = \frac{1}{K}\sum_{k=1}^{K}s_k$$

where $s_k$ is the score for fold $k$. Repeated CV runs this process with several different fold assignments. The **standard deviation** describes how much scores varied across the tested folds; it is not a guarantee about future data.

The final model and experiment log use five-fold CV repeated five times for the leading model comparison. Earlier experiments may show a single holdout or one five-fold run, so compare like with like when reading scores.

## Hyperparameter tuning and leakage

A **hyperparameter** is a setting chosen before model fitting, such as Random Forest tree depth or SVM `C` and `gamma`. **Tuning** searches settings and selects those with better validation scores. Trying many settings can overfit the validation process itself, so the separate holdout provides an additional check.

**Data leakage** occurs when validation or test information affects training, including preprocessing. It can create optimistic scores that will not generalize.

## Kaggle leaderboard

The **public leaderboard** uses only a portion of the hidden test labels. The private leaderboard uses another portion, so the public score is useful feedback but incomplete evidence. Repeatedly tuning decisions against the public score can overfit that portion.

## Reading this project's results

`Title` helped Logistic Regression. Random Forest led the repeated-CV comparison, while Logistic Regression + `Title` had the best Kaggle score among the submitted candidates. The holdout, CV, and leaderboard evaluate different rows, so their scores can differ. See [`../exps/README.md`](../exps/README.md) for experiment details and [`../README.md`](../README.md) for the summary.
