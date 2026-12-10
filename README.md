# 🧠 Machine Learning Algorithms From Scratch (Pure NumPy)

A complete, vectorized implementation of **13 core Machine Learning algorithms** and **evaluation metrics** built from scratch using only **Python and NumPy**—without relying on high-level ML libraries for model training or inference.

Every model is derived from first principles, optimized using NumPy broadcasting and matrix algebra (eliminating slow Python loops over samples), and benchmarked against **Scikit-Learn** for numerical accuracy.

---

## 🚀 Key Engineering Highlights

* **Vectorized NumPy Operations:** Uses 3D broadcasting (`X[:, None, :] - Y[None, :, :]`), matrix dot products, and boolean masking instead of nested sample-level `for` loops.
* **Numerical Stability:** Implements log-space probability summation (preventing float underflow), sigmoid clipping (`np.clip`), and epsilon guards (`1e-15`) against division-by-zero errors.
* **Verified Against Scikit-Learn:** All losses, weights, explained variance ratios, and test accuracies are validated against `scikit-learn` equivalents on standard datasets (Iris, Breast Cancer, and synthetic non-linear benchmarks).

---

## 📚 Implemented Algorithms & Math Core

### 1. Supervised Regression
| Algorithm | Optimization / Splitting Criterion | Key NumPy & Math Concepts |
| :--- | :--- | :--- |
| **Linear Regression** | Batch Gradient Descent (MSE) | Matrix dot products, vectorized gradients, learning rate convergence |
| **Polynomial Regression** | Feature Expansion + L2 (Ridge) | Non-linear basis mapping, L2 weight shrinkage |
| **Lasso Regression (L1)** | Subgradient Descent | `np.sign(w)` subgradients, automatic feature selection (sparse weights) |
| **ElasticNet Regression** | Hybrid L1 + L2 Subgradient Descent | Combines sparsity with correlated-feature grouping |
| **Support Vector Regression (SVR)** | Primal Subgradient Descent ($\epsilon$-Insensitive Loss) | $\epsilon$-tube slack margin, `np.where` active support vector masking |
| **Decision Tree Regressor (CART)** | Greedy Variance / MSE Reduction | Recursive tree construction, threshold sweeps, leaf mean prediction |

### 2. Supervised Classification & Ensembles
| Algorithm | Optimization / Splitting Criterion | Key NumPy & Math Concepts |
| :--- | :--- | :--- |
| **Logistic Regression** | Gradient Descent (Binary Cross-Entropy) | Numerically clipped Sigmoid, log-loss gradients |
| **K-Nearest Neighbors (KNN)** | Non-parametric Instance Lookup | 3D NumPy broadcasting for pairwise Euclidean distances, `np.argsort`, `np.bincount` |
| **Gaussian Naive Bayes** | Maximum A Posteriori (MAP) | Log-likelihood & log-prior summation, `var_smoothing` stability |
| **Linear SVM** | Primal Subgradient Descent (Hinge Loss) | Signed labels $\{-1, +1\}$, functional margin violation masking |
| **Decision Tree Classifier** | Information Gain (Gini Impurity & Entropy) | Class probability distributions, zero-probability filtering for $\log_2(p)$ |
| **Random Forest Classifier** | Bootstrap Aggregating (Bagging) | Sampling with replacement, $\lfloor\sqrt{D}\rfloor$ random feature subsampling, majority voting |
| **Gradient Boosting (Reg & Clf)** | Sequential Residual Fitting | Shallow CART weak learners, learning-rate shrinkage, Newton-Raphson leaf updates |

### 3. Unsupervised Learning
| Algorithm | Optimization / Decomposition | Key NumPy & Math Concepts |
| :--- | :--- | :--- |
| **K-Means Clustering** | Lloyd's Expectation-Maximization | Vectorized centroid distances, empty-cluster handling, WCSS inertia tracking |
| **Principal Component Analysis (PCA)** | Eigendecomposition of Covariance Matrix | Mean centering, `np.linalg.eigh` symmetric decomposition, explained variance ratio |

### 4. Evaluation Metrics From Scratch
* **Regression:** MSE, MAE, Huber Loss, $R^2$ Score, Adjusted $R^2$.
* **Classification:** Confusion Matrix (`TN, FP, FN, TP`), Precision, Recall, $F_1$-Score, ROC Curve (vectorized threshold sweep with tie handling), and ROC-AUC (Trapezoidal Rule).

---

## 📂 Suggested Repository Structure

```text
ml-algorithms-from-scratch/
├── supervised_regression/
│   ├── linear_polynomial_ridge.py
│   ├── lasso_elasticnet.py
│   ├── svr.py
│   └── decision_tree_regressor.py
├── supervised_classification/
│   ├── logistic_regression.py
│   ├── knn_classifier.py
│   ├── gaussian_naive_bayes.py
│   ├── linear_svm.py
│   ├── decision_tree_classifier.py
│   ├── random_forest.py
│   └── gradient_boosting.py
├── unsupervised/
│   ├── kmeans.py
│   └── pca.py
├── metrics/
│   └── evaluation_metrics.py
├── notebooks/
│   └── sklearn_verification_benchmarks.ipynb
├── requirements.txt
└── README.md
```

---

## ⚡ Quickstart Example

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from supervised_classification.random_forest import RandomForestClassifierScratch
from metrics.evaluation_metrics import classification_metrics_scratch

# Load dataset
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest from scratch
model = RandomForestClassifierScratch(n_estimators=20, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# Predict & evaluate
preds = model.predict(X_test)
precision, recall, f1 = classification_metrics_scratch(y_test, preds)
print(f"Accuracy: {np.mean(preds == y_test) * 100:.2f}% | F1-Score: {f1:.4f}")
```

---

## 🛠️ Tech Stack

* **Core Implementation:** Python 3.10+, NumPy
* **Visualization & Benchmarking:** Matplotlib, Scikit-Learn (used strictly for dataset loading and output verification)
