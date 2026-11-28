# Concepts and Methods

A high-level guide to the ideas used in this Titanic project. The goal is to understand what each step is for, not to cover every mathematical detail.

## The prediction task

This is a **binary classification** problem: predict whether each passenger survived (`1`) or not (`0`). The labeled training data is used to learn patterns; the competition test data has no `Survived` labels and is only used to create predictions for Kaggle.

## Features and preprocessing

- **Feature / predictor:** an input column used to make a prediction, such as `Sex`, `Pclass`, or `Fare`.
- **Feature engineering (FE):** deriving useful inputs from existing columns. For example, `Title` extracts `Mr`, `Mrs`, or `Miss` from `Name`.
- **Imputation:** filling missing values using a rule learned from training data, such as the median for numeric columns or the most frequent category.
- **One-hot encoding:** turning a category such as `Embarked` into separate 0/1 columns so a model can use it without pretending categories have numeric order.
- **Scaling:** putting numeric columns on comparable ranges. This is especially useful for Logistic Regression and SVM.
- **Ablation:** removing or adding one feature group at a time to see whether it changes validation performance.

Preprocessing is placed inside each model pipeline. That way, validation folds do not influence imputation values, scaling statistics, or category handling during training.

## Models

### Logistic Regression

Despite its name, Logistic Regression is a **classification** model. It combines inputs into a score, maps that score to a probability between 0 and 1, and predicts survival using a threshold (usually 0.5). Its coefficients give a relatively interpretable view of how inputs relate to survival, assuming the other inputs are held constant.

### Random Forest and Extra Trees

These models train many decision trees and combine their votes. Trees can learn non-linear rules and interactions, such as different survival patterns by sex and passenger class. Random Forest and Extra Trees introduce randomness in how trees are built, which helps reduce reliance on any one tree.

### Support Vector Machine (SVM)

The RBF SVM tries to separate the two classes with a flexible boundary. `C` controls how strongly it tries to classify training examples correctly; `gamma` controls how local or flexible the RBF boundary is. Scaling inputs is important because SVM is sensitive to feature ranges.

### HistGradientBoosting

Gradient boosting builds trees in sequence. Each new tree focuses on errors left by the existing ensemble. HistGradientBoosting groups values into bins to make this process efficient. On this project, its tested result was below the leading Random Forest candidates.

### Voting ensembles

- **Hard voting** combines each model's predicted class by majority vote.
- **Soft voting** averages predicted probabilities, optionally giving some models more weight, then chooses a class from the average.

Voting can help when models make different errors. Here, the CV gain from voting was small, and it did not improve the holdout result.

## Evaluation and experiment terms

- **Accuracy:** fraction of passengers classified correctly: `correct predictions / all predictions`. Higher is better. It is the competition metric.
- **Holdout / validation set:** the fixed 20% split kept aside to estimate performance on unseen data. It is not the Kaggle test set.
- **Stratified split:** split the data while preserving roughly the same survived / not-survived proportions in both parts.
- **Cross-validation (CV):** divide training data into folds; train on all but one fold and score on the held-out fold, repeating until every fold has been held out. Repeated CV does this with several fold assignments to show how results vary.
- **Mean +/- standard deviation:** average CV score and the spread across folds. A small standard deviation suggests more consistent results across those folds, but does not guarantee performance on every unseen dataset.
- **Hyperparameter tuning:** search model settings such as tree depth or SVM `C` and `gamma`. A better CV score is not proof of a better Kaggle score, especially after trying many settings.
- **Data leakage:** information from validation or test data accidentally affecting training. It can make local scores look better than real performance.

## How to read this project's results

The experiments found `Title` useful for Logistic Regression. Random Forest led the repeated-CV comparison, while Logistic Regression + `Title` had the best reported Kaggle score among the submitted candidates. These scores differ because CV, the local holdout, and Kaggle evaluate different unseen rows. Treat them as evidence about the experiments, not a guarantee of future performance.

See [`../exps/README.md`](../exps/README.md) for the ordered experiment log and [`../README.md`](../README.md) for the project overview.
