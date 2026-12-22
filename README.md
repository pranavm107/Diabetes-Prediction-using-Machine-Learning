# Diabetes Prediction Using Machine Learning

A modular, reproducible Machine Learning project for predicting diabetes on the PIMA Indians Diabetes Dataset, combining **leak-free preprocessing**, **unsupervised learning (K-Means & Hierarchical Clustering)**, **dimensionality reduction (PCA)**, **multi-model classification evaluation**, **Stratified K-Fold Cross-Validation**, and **GridSearchCV hyperparameter tuning**.

> **Disclaimer:** This project is built on an educational benchmark dataset and is **not** a clinically validated diagnostic system.

---

## Project Architecture

```text
Diabetes-Prediction-using-Machine-Learning/
├── data/
│   └── diabetes.csv                          # PIMA Indians Diabetes Dataset (768 rows, 8 features)
├── src/
│   ├── __init__.py
│   ├── config.py                             # Paths, feature definitions, and random seeds
│   ├── preprocessing.py                      # Validation, zero-to-NaN, median imputation, scaling
│   ├── clustering.py                         # K-Means (Elbow, Silhouette) & Hierarchical (Dendrogram)
│   ├── dimensionality_reduction.py           # PCA explained variance & 2D projection
│   ├── evaluation.py                         # 5 classifiers, Stratified K-Fold CV, CM/ROC/comparison plots
│   ├── tuning.py                             # GridSearchCV hyperparameter optimization
│   └── main.py                               # End-to-end pipeline orchestrator
├── outputs/
│   ├── figures/                              # 8 generated visualizations (PNG)
│   └── results/                              # Metrics, CV scores, tuning JSON, cluster assignments
├── reports/
│   └── model_evaluation_report.md            # Comprehensive technical evaluation report
├── Diabetes_Prediction_using_Machine_Learning.ipynb  # Original Colab notebook (local path updated)
├── diabetes_prediction_using_machine_learning.py     # Original SVM script (local path updated)
├── requirements.txt
└── README.md
```

---

## Methodology & Algorithms

### 1. Data Preprocessing (`src/preprocessing.py`)
- **Invalid Zero Detection**: Identifies biologically impossible `0` values in `Glucose` (5), `BloodPressure` (35), `SkinThickness` (227), `Insulin` (374), and `BMI` (11), converting them to `NaN`.
- **Imputation & Scaling**: Applies `SimpleImputer(strategy="median")` and `StandardScaler` inside a scikit-learn `Pipeline`.
- **Leakage Prevention**: In supervised learning and cross-validation, preprocessing is fit strictly on training folds—fixing the full-dataset scaling leakage present in the original script.

### 2. Unsupervised Learning (`src/clustering.py`)
Executed on standardized input features only (`Outcome` excluded):
- **K-Means Clustering**: Evaluates `k = 1..10` (Elbow Method) and `k = 2..10` (Silhouette Score); selects `k = 2` (Silhouette = `0.1960`).
- **Hierarchical Clustering**: Compares `ward`, `complete`, `average`, and `single` linkages at `k = 2`, generates a truncated Ward dendrogram, and compares agreement with K-Means via Adjusted Rand Index (`0.0005`).

### 3. Dimensionality Reduction (`src/dimensionality_reduction.py`)
- **Principal Component Analysis (PCA)**: Computes individual and cumulative explained variance across all 8 standardized features (`47.23%` in 2D; `5` components for >=80%, `7` for >=90%) and projects samples into 2D space.

### 4. Classification, Cross-Validation & Tuning (`src/evaluation.py`, `src/tuning.py`)
- **Models Evaluated**: Logistic Regression, Support Vector Machine (Linear), Decision Tree, Random Forest, and K-Nearest Neighbors on a stratified 80/20 split (`random_state=42`).
- **Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, Classification Reports, and ROC Curves.
- **Stratified 5-Fold Cross-Validation**: Reports mean and standard deviation across folds.
- **Hyperparameter Tuning**: `GridSearchCV` optimizing `roc_auc` across Logistic Regression, SVM, Random Forest, and KNN.

---

## Installation & Execution

### 1. Clone and Set Up Environment

```bash
git clone https://github.com/pranavm107/Diabetes-Prediction-using-Machine-Learning.git
cd Diabetes-Prediction-using-Machine-Learning

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full Enhanced Pipeline

```bash
python -m src.main
```

### 3. Run the Original SVM Classification Script

```bash
python diabetes_prediction_using_machine_learning.py
```

---

## Generated Outputs

### Visualizations (`outputs/figures/`)
1. `01_elbow_method.png` — K-Means Inertia Elbow & Silhouette Score curves
2. `02_kmeans_clustering.png` — K-Means clusters & centroids in 2D PCA space
3. `03_hierarchical_dendrogram.png` — Ward-linkage Hierarchical Clustering dendrogram
4. `04_pca_explained_variance.png` — Individual & cumulative PCA explained variance
5. `05_pca_2d_visualization.png` — 2D PCA projection of the dataset
6. `06_confusion_matrices.png` — Confusion matrices for all 5 classifiers
7. `07_roc_curves.png` — ROC curves with AUC scores for all 5 classifiers
8. `08_model_comparison.png` — Side-by-side metric comparison chart

### Results & Report
- `outputs/results/classification_results.csv`
- `outputs/results/cross_validation_results.csv`
- `outputs/results/tuned_models_comparison.csv`
- `outputs/results/hyperparameter_tuning_results.json`
- `outputs/results/clustering_summary.json` & `cluster_assignments.csv`
- `outputs/results/pca_summary.json`
- `reports/model_evaluation_report.md` — Full analysis, tables, and conclusions

---

## Author

**Pranav Agneesh**
