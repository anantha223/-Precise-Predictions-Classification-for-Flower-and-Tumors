# 🌸🔬 Precise Predictions: Classification for Flower and Tumors

## About This Project
Classification is one of the most widely used machine learning tasks.
Unlike regression which predicts a number, classification predicts which
category or class a data point belongs to. This project applies three
different classification algorithms to two datasets — one for identifying
iris flower species and another for detecting whether a breast tumor
is benign or malignant.

---

## Problem Statements

### 🌸 Project 1 — Iris Flower Species Classification
Given measurements of a flower's petals and sepals, classify it into
one of three species: Setosa, Versicolor, or Virginica.
This is a classic multi-class classification problem.

### 🔬 Project 2 — Breast Tumor Classification
Given 30 features extracted from biopsy images of cell nuclei, classify
a tumor as benign (non-cancerous) or malignant (cancerous).
This is a high-stakes binary classification problem where a wrong
prediction has serious medical consequences.

---

## Dataset Description

### Iris Dataset (150 samples, 4 features, 3 classes)
| Feature | Description |
|---------|-------------|
| sepal length (cm) | Length of the outer flower leaf |
| sepal width (cm) | Width of the outer flower leaf |
| petal length (cm) | Length of the inner flower petal |
| petal width (cm) | Width of the inner flower petal |
| species | Target — Setosa / Versicolor / Virginica |

Key observation: Setosa is linearly separable from the other two.
Versicolor and Virginica have some overlap in feature space.

### Breast Cancer Dataset (569 samples, 30 features, 2 classes)
Features are computed from digitised images of fine needle aspirate
(FNA) of breast tissue. They describe characteristics of cell nuclei
such as radius, texture, perimeter, area, smoothness, compactness,
concavity, symmetry, and fractal dimension.

Target classes:
  0 = Malignant (cancerous) — 212 cases
  1 = Benign (non-cancerous) — 357 cases

---

## Algorithms Used

### 1. Decision Tree Classifier
A Decision Tree asks a series of yes/no questions about feature values
to classify a data point. It builds a tree structure where each internal
node is a condition, each branch is an outcome, and each leaf is a
predicted class.

How it learns:
  At each node, the algorithm finds the feature and threshold that best
  splits the data to separate the classes. It uses Gini Impurity to
  measure how mixed the classes are at each split.

  Gini Impurity = 1 − Σ(pᵢ²)

  A pure node (all one class) has Gini = 0.
  A perfectly mixed node has Gini = 0.5 (binary case).

Key parameters:
  max_depth = 3 for Iris, max_depth = 5 for Tumors
  Limiting depth prevents overfitting on training data.

Strength: Highly interpretable — you can read the tree and understand
  exactly why a prediction was made.
Weakness: Can overfit if depth is not controlled.

### 2. K-Nearest Neighbours (KNN)
KNN classifies a new data point by looking at the K training points
closest to it and taking a majority vote of their labels.

How it works:
  Step 1 — Calculate distance from the new point to all training points
  Step 2 — Select the K nearest neighbours
  Step 3 — Assign the class that appears most among those K neighbours

Distance formula (Euclidean):
  d = √[ Σ(xᵢ − yᵢ)² ]

Key parameters: K=5 for Iris, K=7 for Tumors
  Small K → sensitive to noise, can overfit
  Large K → smoother boundaries, can underfit

Why scaling is mandatory:
  If one feature has a range of 0–5000 and another has 0–5, the large
  feature dominates the distance calculation. StandardScaler was applied
  before KNN to ensure all features contribute equally.

Strength: Simple, no training phase (lazy learner), works well on
  small datasets.
Weakness: Slow at prediction time on large datasets, sensitive to scale.

### 3. Logistic Regression
Despite its name, Logistic Regression is a classification algorithm.
It models the probability that a data point belongs to a class using
the sigmoid function.

Sigmoid function:
  P(y=1) = 1 / (1 + e^(−z))
  where z = w1×x1 + w2×x2 + ... + wn×xn + b

Output is always between 0 and 1 (a probability).
If P > 0.5 → predict class 1 (e.g., Malignant)
If P ≤ 0.5 → predict class 0 (e.g., Benign)

Strength: Gives well-calibrated probabilities, fast, good baseline.
Weakness: Assumes linear decision boundary — struggles with complex
  non-linear patterns.

---

## Model Evaluation Explained

### Accuracy
  (True Positives + True Negatives) / Total Predictions
  Simple overall correctness. Misleading when classes are imbalanced.

### Confusion Matrix
  A table showing:
    True Positive (TP)  — predicted Malignant, actually Malignant
    True Negative (TN)  — predicted Benign, actually Benign
    False Positive (FP) — predicted Malignant, actually Benign (false alarm)
    False Negative (FN) — predicted Benign, actually Malignant (MISSED CANCER)

### Precision
  TP / (TP + FP)
  Of all tumors predicted as malignant, how many actually were?
  High precision = fewer false alarms.

### Recall (Sensitivity)
  TP / (TP + FN)
  Of all actual malignant tumors, how many did the model catch?
  High recall = fewer missed cancers.

  ⚠️ For tumor detection, Recall is the most critical metric.
  A False Negative (missed malignant tumor) means undetected cancer.
  This is far more dangerous than a False Positive (unnecessary biopsy).

### F1-Score
  2 × (Precision × Recall) / (Precision + Recall)
  Harmonic mean of Precision and Recall.
  Best single metric when both matter.

### ROC-AUC Score
  Area under the Receiver Operating Characteristic curve.
  Measures how well the model separates the two classes across all
  possible decision thresholds.
  AUC = 1.0 → perfect classifier
  AUC = 0.5 → random guessing

---

## Key Findings

Iris Flower Classification:
  - Petal length and petal width are the most powerful features
  - Setosa is perfectly separable from the other two species
  - All three models achieved ~97% accuracy on this well-structured dataset
  - Cross-validation confirmed results are stable and not just lucky splits

Breast Tumor Classification:
  - Mean radius, mean perimeter, and mean concavity are the top predictors
  - Malignant tumors consistently show larger values across most features
  - Logistic Regression achieved the highest ROC-AUC of ~0.99
  - Decision Tree is the most interpretable — doctors can follow the rules
  - KNN performed well but requires more computation at prediction time

---

## Results Summary

### Iris (3-class)
| Model | Test Accuracy | CV Accuracy |
|-------|-------------|-------------|
| Decision Tree | ~97% | ~95% |
| KNN (k=5) | ~97% | ~96% |
| Logistic Regression | ~97% | ~97% |

### Tumor (binary)
| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Decision Tree | ~94% | ~0.97 |
| KNN (k=7) | ~95% | ~0.98 |
| Logistic Regression | ~97% | ~0.99 |

---

## What I Learned
1. Classification algorithm choice depends on the problem — Decision Trees
   for interpretability, Logistic Regression for probabilities, KNN for
   simplicity on small datasets.
2. Accuracy is not always the right metric. In medical tasks where missing
   a positive case has serious consequences, Recall must be prioritised.
3. Cross-validation gives a more honest view of real-world performance
   than a single train/test split.
4. Feature scaling is mandatory for KNN and Logistic Regression but
   not needed for Decision Trees (which use thresholds, not distances).
5. ROC-AUC is always more informative than accuracy for binary
   classification — especially when class distribution is imbalanced.

---

## Tech Stack
- Python 3.10
- Pandas — data loading and manipulation
- NumPy — numerical computations
- Matplotlib & Seaborn — confusion matrices, ROC curves, scatter plots
- Scikit-Learn — DecisionTreeClassifier, KNeighborsClassifier,
  LogisticRegression, StandardScaler, cross_val_score,
  classification_report, roc_auc_score, plot_tree
- Jupyter Notebook — interactive development

---

## Author
Anantha Reddy
B.Tech — Electrical & Electronics Engineering
Vignan's Lara Institute of Technology and Science
CGPA: 7.67 | Completed: June 25, 2026
IBM Skills Network × CognitiveClass.ai | Course ID: GPXX0TRPEN
