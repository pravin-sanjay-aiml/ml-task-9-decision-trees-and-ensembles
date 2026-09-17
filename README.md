# Machine Learning Task 9 — Decision Trees & Ensemble Learning

A comprehensive exploration and implementation of tree-based models and ensemble techniques based on *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (Chapters 6 & 7).

This project covers the full trajectory from single white-box Decision Trees (CART algorithm, Gini impurity, entropy, structural instability, and regularization) to ensemble methods that combine diverse weak learners into competitive predictors: Voting Classifiers, Bagging, Pasting, Out-of-Bag (OOB) evaluation, Random Forests, Extra-Trees, AdaBoost, Gradient Boosted Regression Trees (GBRT), and Stacking.

---

##  Repository Architecture & Learning Phases

| Phase | Module Notebook | Core Concepts & Deliverables |
| :--- | :--- | :--- |
| **Phase 1** | `01_decision_trees_visualization.ipynb` | Tree growth via `DecisionTreeClassifier`, graph visualization (`plot_tree`), manual traversal of prediction paths, node attributes (`samples`, `value`, `gini`), scale-invariance rationale. |
| **Phase 2** | `02_cart_algorithm_gini_vs_entropy.ipynb` | Gini impurity vs. Shannon entropy mathematical derivations, hand-calculated impurity audits, CART classification cost function, greedy heuristic limitations. |
| **Phase 3** | `03_regularization_regression_trees_instability.ipynb` | Regularization hyperparameters (`max_depth`, `min_samples_leaf`, etc.), CART regression (MSE reduction), axis-perpendicular split rotation sensitivity and topological instability. |
| **Phase 4** | `04_voting_classifiers.ipynb` | Hard vs. soft voting mechanics, Law of Large Numbers coin-toss simulation, base estimator error independence assumption, multi-model performance benchmarking. |
| **Phase 5** | `05_bagging_pasting_oob_evaluation.ipynb` | Bootstrap aggregation (Bagging) vs. Pasting, analytical and empirical derivation of the ~36.8% OOB sample rate, zero-cost validation via `oob_score_`, Random Patches and Subspaces. |
| **Phase 6** | `06_random_forests_extratrees_feature_importance.ipynb` | Random Forests architecture, equivalence to randomized Bagging, Extra-Trees random split thresholds, impurity-based MDI `feature_importances_` extraction. |
| **Phase 7** | `07_adaboost.ipynb` | Sequential error focusing, weighted error rate ($r_j$), predictor weights ($\alpha_j$), sample weight updates, Decision Stump base learners, non-parallelizability constraints. |
| **Phase 8** | `08_gradient_boosting_and_stacking.ipynb` | Sequential residual fitting from scratch, shrinkage via `learning_rate`, early stopping via `staged_predict()` and `warm_start`, out-of-fold meta-learner Stacking architecture. |

---

## 📐 Mathematical Reference & Core Formulations

### 1. Node Impurity Metrics
* **Gini Impurity:**
  $$G_i = 1 - \sum_{k=1}^{K} p_{i,k}^2$$
* **Information Entropy:**
  $$H_i = -\sum_{k=1, \, p_{i,k} \neq 0}^{K} p_{i,k} \log_2(p_{i,k})$$

### 2. CART Training Cost Functions
* **Classification (Impurity Minimization):**
  $$J(k, t_k) = \frac{m_{\text{left}}}{m} G_{\text{left}} + \frac{m_{\text{right}}}{m} G_{\text{right}}$$
* **Regression (MSE Minimization):**
  $$J(k, t_k) = \frac{m_{\text{left}}}{m} \text{MSE}_{\text{left}} + \frac{m_{\text{right}}}{m} \text{MSE}_{\text{right}} \quad \text{where} \quad \text{MSE}_{\text{node}} = \frac{1}{m_{\text{node}}} \sum_{i \in \text{node}} \left(\hat{y}_{\text{node}} - y^{(i)}\right)^2$$

### 3. Out-of-Bag (OOB) Limit Derivation
The probability of an instance not being chosen across $m$ bootstrap draws with replacement converges to:
$$\lim_{m \to \infty} \left(1 - \frac{1}{m}\right)^m = e^{-1} \approx 0.3679 \implies \approx 36.8\% \text{ OOB instances}$$

### 4. AdaBoost Sequential Update Rules
* **Weighted Error Rate of Predictor $j$:**
  $$r_j = \frac{\sum_{i: \hat{y}_j^{(i)} \neq y^{(i)}} w^{(i)}}{\sum_{i=1}^m w^{(i)}}$$
* **Predictor Weight (Confidence):**
  $$\alpha_j = \eta \log\left(\frac{1 - r_j}{r_j}\right)$$
* **Instance Weight Update Rule:**
  $$w^{(i)} \leftarrow \begin{cases} w^{(i)} & \text{if } \hat{y}_j^{(i)} = y^{(i)} \\ w^{(i)} \exp(\alpha_j) & \text{if } \hat{y}_j^{(i)} \neq y^{(i)} \end{cases} \quad \text{(followed by normalisation)}$$
* **Final Weighted Ensemble Prediction:**
  $$\hat{y}(\mathbf{x}) = \underset{k}{\operatorname{argmax}} \sum_{j: \hat{y}_j(\mathbf{x}) = k} \alpha_j$$

---

##  Ensemble Paradigms Comparison

| Paradigm | Base Learner Relationship | Aggregation Method | Primary Error Reduced | Parallelizable? |
| :--- | :--- | :--- | :--- | :--- |
| **Voting** | Independent, heterogeneous models | Majority vote / average probabilities | Variance | Yes |
| **Bagging / Pasting** | Independent, bootstrap subsets | Uniform average / voting | Variance | Yes (`n_jobs=-1`) |
| **Random Forests** | Bagged trees with randomized features | Uniform average / voting | Variance | Yes (`n_jobs=-1`) |
| **Extra-Trees** | Randomized features + random thresholds | Uniform average / voting | Variance (trades slight bias) | Yes (`n_jobs=-1`) |
| **AdaBoost** | Sequential, reweighted misclassifications | Weighted sum of predictions | Bias | No (strictly sequential) |
| **Gradient Boosting** | Sequential, fitting residual errors | Additive stage-wise sum | Bias | No (strictly sequential) |
| **Stacking** | Heterogeneous layer-1 models | Meta-learner ("blender") model | Bias and Variance | Layer-wise only |

---

## Environment Setup & Dependencies

```bash
# Clone repository
git clone [https://github.com/pravin-sanjay-aiml/ml-task-9-decision-trees-and-ensembles.git](https://github.com/pravin-sanjay-aiml/ml-task-9-decision-trees-and-ensembles.git)
cd ml-task-9-decision-trees-and-ensembles

# Install dependencies
pip install numpy pandas matplotlib scipy scikit-learn jupyter
