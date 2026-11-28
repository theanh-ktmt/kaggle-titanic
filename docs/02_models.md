# Classification Models

## Logistic Regression

Despite its name, Logistic Regression is a classification model. It first forms a weighted score from the input features:

$$s_i = w^T x_i + b$$

Then it converts that score to a probability with the sigmoid function:

$$p_i = P(y_i=1\mid x_i) = \sigma(s_i) = \frac{1}{1+e^{-s_i}}$$

Here $w$ contains the learned feature weights, $b$ is an intercept, and $p_i$ is the estimated chance of survival. With a 0.5 threshold, predict survival when $p_i \geq 0.5$.

A coefficient $w_j$ changes the model's score when feature $j$ changes. In this model, increasing a feature by one unit multiplies the estimated **odds** by $e^{w_j}$, with other features held fixed. This interpretation depends on the feature's encoding and scale; correlated inputs can make individual coefficients harder to interpret.

## Decision Trees and Random Forest

A decision tree repeatedly splits rows using rules such as a rule about whether `Pclass` equals 1 or a rule about whether `Fare` exceeds a threshold It can capture non-linear patterns and interactions, for example that the effect of passenger class may differ by sex.

A Random Forest trains many trees using bootstrap samples (rows sampled with replacement) and random subsets of features. For classification, it can combine trees by majority vote:

$$\hat y = \operatorname{mode}(T_1(x),T_2(x),\ldots,T_M(x))$$

where $T_m$ is tree $m$ and $M$ is the number of trees. Averaging many varied trees makes the result less sensitive to one particular tree. **Extra Trees** adds more randomness when selecting split thresholds, which can make the trees even less similar.

## Support Vector Machine with an RBF kernel

An SVM seeks a boundary that separates the classes with a margin around it. The RBF kernel measures similarity between two feature vectors:

$$K(x,x') = \exp\left(-\gamma\lVert x-x'\rVert^2\right)$$

- `C` controls the trade-off between a wide margin and classification mistakes on training data. Large `C` pushes the model to fit training rows more closely and may overfit.
- `gamma` controls how local the similarity is. Large `gamma` can create a very flexible boundary; small `gamma` creates a smoother one.

Because the kernel uses distances, numeric inputs should be scaled.

## HistGradientBoosting

Gradient boosting builds small trees sequentially. Each new tree focuses on the errors left by the current ensemble. A simplified view is

$$F_m(x) = F_{m-1}(x) + \eta h_m(x)$$

where $h_m$ is the next tree and $\eta$ (`learning_rate`) controls its contribution. Smaller steps often require more trees. HistGradientBoosting bins numeric values to find splits efficiently.

## Voting Ensembles

Voting combines predictions from several models:

- **Hard voting:** choose the class receiving the most model votes.
- **Soft voting:** average predicted class probabilities, then choose the class with the larger average probability.

A weighted soft vote can be written as

$$\bar p(y=1\mid x) = \frac{\sum_{m=1}^{M} a_m p_m(y=1\mid x)}{\sum_{m=1}^{M}a_m}$$

where $p_m$ is model $m$'s probability and $a_m$ is its weight. Voting is most useful when models make different errors. In this project, it gave only a small CV gain and did not improve the holdout score.
