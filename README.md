# Flower and Breast Cancer Classification

## Overview
Two independent classification exercises: Iris flower species classification and Breast Cancer Wisconsin tumor malignancy classification (benign vs malignant). The repository includes the original IBM Skills Network learning notebook and a separate reproducible notebook.

## Notebooks
- [Original IBM classification notebook](IBM_3_Classification_Flower_Tumors.ipynb) — covers Decision Tree, K-Nearest Neighbours (KNN), and Logistic Regression, with model evaluation and visualisations.
- [Reproducible classification notebook](Flower_and_Breast_Cancer_Classification.ipynb) — compares Logistic Regression and Random Forest on scikit-learn's built-in datasets, using stratified holdout splits, macro precision/recall/F1, classification reports, and confusion matrices.

## Results — Original IBM Notebook
The following are the approximate results recorded in the original notebook's final comparison summary.

### Iris flower classification
| Model | Test Accuracy | Cross-validation Accuracy |
|---|---:|---:|
| Decision Tree | ~97% | ~95% |
| KNN (k=5) | ~97% | ~96% |
| Logistic Regression | ~97% | ~97% |

### Breast cancer classification
| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Decision Tree | ~94% | ~0.97 |
| KNN (k=7) | ~95% | ~0.98 |
| Logistic Regression | ~97% | ~0.99 |

These are educational benchmark results, not evidence of clinical performance. Model selection for medical applications cannot be based on accuracy or ROC-AUC alone; sensitivity/recall, specificity, calibration, external validation, and clinical review would also be required.

## Data
The reproducible notebook loads the public Iris and Breast Cancer Wisconsin benchmark datasets through scikit-learn; no separate CSV files are required.

## Run
Open either notebook in Jupyter or Google Colab and run its cells. The reproducible notebook uses the scikit-learn built-in datasets.

## Important limitation
The breast-cancer dataset and models in this repository are for machine-learning education only. They are not medical diagnostic or screening tools and must not be used to guide patient care.
