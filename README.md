# Machine Learning Task 9 — Decision Trees & Ensemble Learning

A comprehensive exploration and implementation of tree-based models and ensemble techniques based on *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (Chapters 6 & 7).

This project covers the full trajectory from single white-box Decision Trees (CART algorithm, Gini impurity, entropy, structural instability, and regularization) to ensemble methods that combine diverse weak learners into competitive predictors: Voting Classifiers, Bagging, Pasting, Out-of-Bag (OOB) evaluation, Random Forests, Extra-Trees, AdaBoost, Gradient Boosted Regression Trees (GBRT), and Stacking.

---

##  Repository Architecture & Learning Phases

| Phase | Module Notebook | Core Concepts & Deliverables |
| :--- | :--- | :--- |
| **Phase 1** | `01_decision_trees_visualization.ipynb` | Tree growth via `DecisionTreeClassifier`, graph visualization (`plot_tree`), manual traversal of prediction paths, node attributes (`samples`, `value`, `gini`), scale-invariance rationale. |
| **Phase 2**[cite: 1] | `02_cart_algorithm_gini_vs_entropy.ipynb`[cite: 1] | Gini impurity vs. Shannon entropy mathematical derivations[cite: 1], hand-calculated impurity audits[cite: 1], CART classification cost function[cite: 1], greedy heuristic limitations[cite: 1]. |
| **Phase 3**[cite: 1] | `03_regularization_regression_trees_instability.ipynb`[cite: 1] | Regularization hyperparameters (`max_depth`, `min_samples_leaf`, etc.)[cite: 1], CART regression (MSE reduction)[cite: 1], axis-perpendicular split rotation sensitivity and topological instability[cite: 1]. |
| **Phase 4**[cite: 1] | `04_voting_classifiers.ipynb`[cite: 1] | Hard vs. soft voting mechanics[cite: 1], Law of Large Numbers coin-toss simulation[cite: 1], base estimator error independence assumption[cite: 1], multi-model performance benchmarking[cite: 1]. |
| **Phase 5**[cite: 1] | `05_bagging_pasting_oob_evaluation.ipynb`[cite: 1] | Bootstrap aggregation (Bagging) vs. Pasting[cite: 1], analytical and empirical derivation of the ~36.8% OOB sample rate[cite: 1], zero-cost validation via `oob_score_`[cite: 1], Random Patches and Subspaces[cite: 1]. |
| **Phase 6**[cite: 1] | `06_random_forests_extratrees_feature_importance.ipynb`[cite: 1] | Random Forests architecture[cite: 1], equivalence to randomized Bagging[cite: 1], Extra-Trees random split thresholds[cite: 1], impurity-based MDI `feature_importances_` extraction[cite: 1]. |
| **Phase 7**[cite: 1] | `07_adaboost.ipynb`[cite: 1] | Sequential error focusing[cite: 1], weighted error rate ($r_j$)[cite: 1], predictor weights ($\alpha_j$)[cite: 1], sample weight updates[cite: 1], Decision Stump base learners[cite: 1], non-parallelizability constraints[cite: 1]. |
| **Phase 8**[cite: 1] | `08_gradient_boosting_and_stacking.ipynb`[cite: 1] | Sequential residual fitting from scratch[cite: 1], shrinkage via `learning_rate`[cite: 1], early stopping via `staged_predict()` and `warm_start`[cite: 1], out-of-fold meta-learner Stacking architecture[cite: 1]. |

---

##  Mathematical Reference & Core Formulations

### 1. Node Impurity Metrics
* **Gini Impurity:**
  $$G_i = 1 - \sum_{k=1}^{K} p_{i,k}^2$$[cite: 1]
* **Information Entropy:**
  $$H_i = -\sum_{k=1, \, p_{i,k} \neq 0}^{K} p_{i,k} \log_2(p_{i,k})$$[cite: 1]

### 2. CART Training Cost Functions
* **Classification (Impurity Minimization):**
  $$J(k, t_k) = \frac{m_{\text{left}}}{m} G_{\text{left}} + \frac{m_{\text{right}}}{m} G_{\text{right}}$$[cite: 1]
* **Regression (MSE Minimization):**
  $$J(k, t_k) = \frac{m_{\text{left}}}{m} \text{MSE}_{\text{left}} + \frac{m_{\text{right}}}{m} \text{MSE}_{\text{right}} \quad \text{where} \quad \text{MSE}_{\text{node}} = \frac{1}{m_{\text{node}}} \sum_{i \in \text{node}} \left(\hat{y}_{\text{node}} - y^{(i)}\right)^2$$[cite: 1]

### 3. Out-of-Bag (OOB) Limit Derivation
The probability of an instance not being chosen across $m$ bootstrap draws with replacement converges to:
$$\lim_{m \to \infty} \left(1 - \frac{1}{m}\right)^m = e^{-1} \approx 0.3679 \implies \approx 36.8\% \text{ OOB instances}$$[cite: 1]

### 4. AdaBoost Sequential Update Rules
* **Weighted Error Rate of Predictor $j$:**
  $$r_j = \frac{\sum_{i: \hat{y}_j^{(i)} \neq y^{(i)}} w^{(i)}}{\sum_{i=1}^m w^{(i)}}$$[cite: 1]
* **Predictor Weight (Confidence):**
  $$\alpha_j = \eta \log\left(\frac{1 - r_j}{r_j}\right)$$[cite: 1]
* **Instance Weight Update Rule:**
  $$w^{(i)} \leftarrow \begin{cases} w^{(i)} & \text{if } \hat{y}_j^{(i)} = y^{(i)} \\ w^{(i)} \exp(\alpha_j) & \text{if } \hat{y}_j^{(i)} \neq y^{(i)} \end{cases} \quad \text{(followed by normalisation)}$$[cite: 1]
* **Final Weighted Ensemble Prediction:**
  $$\hat{y}(\mathbf{x}) = \underset{k}{\operatorname{argmax}} \sum_{j: \hat{y}_j(\mathbf{x}) = k} \alpha_j$$[cite: 1]

---

##  Ensemble Paradigms Comparison

| Paradigm | Base Learner Relationship | Aggregation Method | Primary Error Reduced | Parallelizable? |
| :--- | :--- | :--- | :--- | :--- |
| **Voting**[cite: 1] | Independent, heterogeneous models[cite: 1] | Majority vote / average probabilities[cite: 1] | Variance[cite: 1] | Yes[cite: 1] |
| **Bagging / Pasting**[cite: 1] | Independent, bootstrap subsets[cite: 1] | Uniform average / voting[cite: 1] | Variance[cite: 1] | Yes (`n_jobs=-1`)[cite: 1] |
| **Random Forests**[cite: 1] | Bagged trees with randomized features[cite: 1] | Uniform average / voting[cite: 1] | Variance[cite: 1] | Yes (`n_jobs=-1`)[cite: 1] |
| **Extra-Trees**[cite: 1] | Randomized features + random thresholds[cite: 1] | Uniform average / voting[cite: 1] | Variance (trades slight bias)[cite: 1] | Yes (`n_jobs=-1`)[cite: 1] |
| **AdaBoost**[cite: 1] | Sequential, reweighted misclassifications[cite: 1] | Weighted sum of predictions[cite: 1] | Bias[cite: 1] | No (strictly sequential)[cite: 1] |
| **Gradient Boosting**[cite: 1] | Sequential, fitting residual errors[cite: 1] | Additive stage-wise sum[cite: 1] | Bias[cite: 1] | No (strictly sequential)[cite: 1] |
| **Stacking**[cite: 1] | Heterogeneous layer-1 models[cite: 1] | Meta-learner ("blender") model[cite: 1] | Bias and Variance[cite: 1] | Layer-wise only[cite: 1] |

---

##  Environment Setup & Dependencies

```bash
# Clone repository
git clone [https://github.com/pravin-sanjay-aiml/ml-task-9-decision-trees-and-ensembles.git](https://github.com/pravin-sanjay-aiml/ml-task-9-decision-trees-and-ensembles.git)
cd ml-task-9-decision-trees-and-ensembles

# Install dependencies
pip install numpy pandas matplotlib scipy scikit-learn jupyter
jupyter lab
