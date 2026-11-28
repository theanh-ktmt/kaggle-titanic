# Problem, Features, and Preprocessing

## The prediction task

For passenger $i$, the input is a feature vector $x_i$ and the label is survival status:

$$
y_i = \begin{cases}1 & \text{survived}\\0 & \text{did not survive}\end{cases}
$$

This is **binary classification**: estimate whether an observation belongs to one of two classes, or estimate its probability of belonging to each class. The labeled training file is used to learn; the competition test file has no `Survived` labels and is used only to create Kaggle predictions.

## Features and feature engineering

A **feature** (or predictor) is an input column such as `Sex`, `Pclass`, or `Fare`. **Feature engineering (FE)** transforms or combines existing information into inputs that may make useful patterns easier to learn. For example, the `Title` feature extracts `Mr`, `Mrs`, or `Miss` from `Name`, letting a model learn from title groups without parsing each full name.

A feature is only useful if it improves results on data that was not used to train the model. **Ablation** checks this by adding or removing a feature or feature group and comparing validation scores.

## Preprocessing terms

- **Imputation:** fill missing values with a rule learned from training data, such as the median for a numeric column or a frequent / explicit category.
- **One-hot encoding:** represent a category such as `Embarked` using indicator columns. For example, `S` can become `(S=1, C=0, Q=0)`. This avoids inventing numeric order between category labels.
- **Standardization:** rescale a numeric value as

  $$z = \frac{x-\mu}{\sigma}$$

  where $\mu$ and $\sigma$ are the mean and standard deviation computed on training data. Scaling is useful for Logistic Regression and SVM because their fitting depends on feature magnitudes.
- **Pipeline:** a sequence of transformations followed by a model. The project fits imputation, encoding, and scaling inside the pipeline so each CV fold learns these steps only from its training rows.

If a validation fold is used to compute a median, scale, or category vocabulary, information from validation has leaked into training. This can make a score look better than it should.

## Why keep transformations inside cross-validation?

Suppose a validation passenger has a missing age. The age median should be computed using only the training passengers for that fold. If the validation passenger contributed to the median, the model evaluation would no longer be a fully unseen-data check. Fitting preprocessing inside each fold avoids this form of **data leakage**.
