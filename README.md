# Machine Learning Task 9 — Decision Trees & Ensemble Learning

A comprehensive exploration and implementation of tree-based models and ensemble techniques based on *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (Chapter 6 & 7). 

This project covers the full trajectory from single white-box Decision Trees (CART algorithm, Gini impurity, entropy, structural instability, and regularization) to ensemble methods that combine diverse weak learners into competitive predictors: Voting Classifiers, Bagging, Pasting, Out-of-Bag (OOB) evaluation, Random Forests, Extra-Trees, AdaBoost, Gradient Boosted Regression Trees (GBRT), and Stacking.

---

## Repository Architecture & Learning Phases

| Phase | Module Notebook | Core Concepts & Deliverables |
| :--- | :--- | :--- |
| **Phase 1** | `01_decision_trees_visualization.ipynb` | Tree growth via `DecisionTreeClassifier`, graph visualization (`plot_tree`), manual traversal of prediction paths, node attributes (`samples`, `value`, `gini`), scale-invariance rationale. |
| **Phase 2**[cite: 2] | `02_cart_algorithm_gini_vs_entropy.ipynb`[cite: 2] | Gini impurity vs. Shannon entropy mathematical derivations[cite: 2], hand-calculated impurity audits[cite: 2], CART classification cost function[cite: 2], greedy heuristic limitations[cite: 2]. |
| **Phase 3**[cite: 2] | `03_regularization_regression_trees_instability.ipynb`[cite: 2] | Regularization hyperparameters (`max_depth`, `min_samples_leaf`, etc.)[cite: 2], CART regression (MSE reduction)[cite: 2], axis-perpendicular split rotation sensitivity and topological instability[cite: 2]. |
| **Phase 4**[cite: 2] | `04_voting_classifiers.ipynb`[cite: 2] | Hard vs. soft voting mechanics[cite: 2], Law of Large Numbers coin-toss simulation[cite: 2], base estimator error independence assumption[cite: 2], multi-model performance benchmarking[cite: 2]. |
| **Phase 5**[cite: 2] | `05_bagging_pasting_oob_evaluation.ipynb`[cite: 2] | Bootstrap aggregation (Bagging) vs. Pasting[cite: 2], analytical and empirical derivation of the $\approx 36.8\%$ OOB sample rate[cite: 2], zero-cost validation via `oob_score_`[cite: 2], Random Patches and Subspaces[cite: 2]. |
| **Phase 6**[cite: 2] | `06_random_forests_extratrees_feature_importance.ipynb`[cite: 2] | Random Forests architecture[cite: 2], equivalence to randomized Bagging[cite: 2], Extra-Trees random split thresholds[cite: 2], impurity-based MDI `feature_importances_` extraction[cite: 2]. |
| **Phase 7**[cite: 2] | `07_adaboost.ipynb`[cite: 2] | Sequential error focusing[cite: 2], weighted error rate ($r_j$), predictor weights ($\alpha_j$), sample weight updates, Decision Stump base learners, non-parallelizability constraints[cite: 2]. |
| **Phase 8**[cite: 2] | `08_gradient_boosting_and_stacking.ipynb`[cite: 2] | Sequential residual fitting from scratch[cite: 2], shrinkage via `learning_rate`[cite: 2], early stopping via `staged_predict()` and `warm_start`[cite: 2], out-of-fold meta-learner Stacking architecture[cite: 2]. |

---

##  Mathematical Reference & Core Formulations

### 1. Node Impurity Metrics
* **Gini Impurity:**
  $$G_i = 1 - \sum_{k=1}^{K} p_{i,k}^2$$[cite: 2]
* **Information Entropy:**
  $$H_i = -\sum_{k=1, \, p_{i,k} \neq 0}^{K} p_{i,k} \log_2(p_{i,k})$$[cite: 2]

### 2. CART Training Cost Functions
* **Classification (Impurity Minimization):**
  $$J(k, t_k) = \frac{m_{\text{left}}}{m} G_{\text{left}} + \frac{m_{\text{right}}}{m} G_{\text{right}}$$[cite: 2]
* **Regression (MSE Minimization):**
  $$J(k, t_k) = \frac{m_{\text{left}}}{m} \text{MSE}_{\text{left}} + \frac{m_{\text{right}}}{m} \text{MSE}_{\text{right}} \quad \text{where} \quad \text{MSE}_{\text{node}} = \frac{1}{m_{\text{node}}} \sum_{i \in \text{node}} \left(\hat{y}_{\text{node}} - y^{(i)}\right)^2$$[cite: 2]

### 3. Out-of-Bag (OOB) Limit Derivation
The probability of an instance not being chosen across $m$ bootstrap draws with replacement converges to:
$$\lim_{m \to \infty} \left(1 - \frac{1}{m}\right)^m = e^{-1} \approx 0.3679 \implies \approx 36.8\% \text{ OOB instances}$$[cite: 2]

### 4. AdaBoost Sequential Update Rules
* **Weighted Error Rate of Predictor $j$:**
  $$r_j = \frac{\sum_{i: \hat{y}_j^{(i)} \neq y^{(i)}} w^{(i)}}{\sum_{i=1}^m w^{(i)}}$$[cite: 2]
* **Predictor Weight (Confidence):**
  $$\alpha_j = \eta \log\left(\frac{1 - r_j}{r_j}\right)$$[cite: 2]
* **Instance Weight Update Rule:**
  $$w^{(i)} \leftarrow \begin{cases} w^{(i)} & \text{if } \hat{y}_j^{(i)} = y^{(i)} \\ w^{(i)} \exp(\alpha_j) & \text{if } \hat{y}_j^{(i)} \neq y^{(i)} \end{cases} \quad \text{(followed by normalisation)}$$[cite: 2]
* **Final Weighted Ensemble Prediction:**
  $$\hat{y}(\mathbf{x}) = \underset{k}{\operatorname{argmax}} \sum_{j: \hat{y}_j(\mathbf{x}) = k} \alpha_j$$[cite: 2]

---

## Ensemble Paradigms Comparison

| Paradigm | Base Learner Relationship | Aggregation Method | Primary Error Reduced | Parallelizable? |
| :--- | :--- | :--- | :--- | :--- |
| **Voting**[cite: 2] | Independent, heterogeneous models[cite: 2] | Majority vote / average probabilities[cite: 2] | Variance[cite: 2] | Yes[cite: 2] |
| **Bagging / Pasting**[cite: 2] | Independent, bootstrap subsets[cite: 2] | Uniform average / voting[cite: 2] | Variance[cite: 2] | Yes (`n_jobs=-1`)[cite: 2] |
| **Random Forests**[cite: 2] | Bagged trees with randomized features[cite: 2] | Uniform average / voting[cite: 2] | Variance[cite: 2] | Yes (`n_jobs=-1`)[cite: 2] |
| **Extra-Trees**[cite: 2] | Randomized features + random thresholds[cite: 2] | Uniform average / voting[cite: 2] | Variance (trades slight bias)[cite: 2] | Yes (`n_jobs=-1`)[cite: 2] |
| **AdaBoost**[cite: 2] | Sequential, reweighted misclassifications[cite: 2] | Weighted sum of predictions[cite: 2] | Bias[cite: 2] | No (strictly sequential)[cite: 2] |
| **Gradient Boosting**[cite: 2] | Sequential, fitting residual errors[cite: 2] | Additive stage-wise sum[cite: 2] | Bias[cite: 2] | No (strictly sequential)[cite: 2] |
| **Stacking**[cite: 2] | Heterogeneous layer-1 models[cite: 2] | Meta-learner ("blender") model[cite: 2] | Bias and Variance[cite: 2] | Layer-wise only[cite: 2] |

---

##  Environment Setup & Dependencies

```bash
# Clone repository
git clone [https://github.com/](https://github.com/)<your-username>/ml-task-9-decision-trees-and-ensembles.git
cd ml-task-9-decision-trees-and-ensembles

# Install dependencies
pip install numpy pandas matplotlib scipy scikit-learn jupyter
