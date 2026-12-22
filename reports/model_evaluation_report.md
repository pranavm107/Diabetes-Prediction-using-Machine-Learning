# Model Evaluation Report: Diabetes Prediction Using Machine Learning

> **Educational Disclaimer:** This project uses the PIMA Indians Diabetes Dataset for educational and benchmarking purposes only. It is **not** a clinically validated diagnostic system and should not be used for medical decision-making.

---

## 1. Project Overview

This project enhances an existing Support Vector Machine (SVM) diabetes classification workflow into a reproducible, leak-free, modular machine learning pipeline. It encompasses:

1. **Data Quality & Leak-Free Preprocessing**: Detection and median imputation of biologically implausible zero values, followed by feature standardization strictly inside scikit-learn `Pipeline` objects.
2. **Unsupervised Learning**: K-Means and Hierarchical (Agglomerative) Clustering on input features only (excluding `Outcome`), evaluated via the Elbow Method, Silhouette Scores, and a dendrogram.
3. **Dimensionality Reduction**: Principal Component Analysis (PCA) to quantify variance structure and visualize high-dimensional clinical measurements in 2D.
4. **Supervised Classification & Cross-Validation**: Comparative evaluation of five classifiers (Logistic Regression, SVM, Decision Tree, Random Forest, K-Nearest Neighbors) using a stratified 80/20 train-test split and 5-fold Stratified Cross-Validation.
5. **Hyperparameter Tuning**: `GridSearchCV` optimizing ROC-AUC across key classifiers.

---

## 2. Dataset Description

- **Source**: PIMA Indians Diabetes Dataset (`data/diabetes.csv`)
- **Total Records**: 768
- **Input Features (8)**:
  - `Pregnancies`: Number of times pregnant
  - `Glucose`: Plasma glucose concentration (2-hour oral glucose tolerance test)
  - `BloodPressure`: Diastolic blood pressure (mm Hg)
  - `SkinThickness`: Triceps skinfold thickness (mm)
  - `Insulin`: 2-hour serum insulin (mu U/ml)
  - `BMI`: Body mass index (weight in kg / (height in m)^2)
  - `DiabetesPedigreeFunction`: Genetic diabetes likelihood score
  - `Age`: Age (years)
- **Target (`Outcome`)**:
  - `0` (Non-Diabetic): 500 samples (65.1%)
  - `1` (Diabetic): 268 samples (34.9%)

---

## 3. Data Preprocessing Methodology

### Issues Identified in Original Implementation
1. **Data Leakage**: `StandardScaler` was previously fit on the entire dataset `X` prior to `train_test_split`, leaking test-set distribution statistics into training.
2. **Implausible Zero Values**: Missing clinical measurements were encoded as `0` in five features:
   - `Insulin`: 374 zeros (48.7%)
   - `SkinThickness`: 227 zeros (29.6%)
   - `BloodPressure`: 35 zeros (4.6%)
   - `BMI`: 11 zeros (1.4%)
   - `Glucose`: 5 zeros (0.7%)
3. **Environment Coupling**: Hardcoded Google Colab path (`/content/diabetes.csv`) and Colab IPython magic (`pd.read_csv?`).

### Implemented Pipeline (`src/preprocessing.py`)
1. `ZeroToNaNTransformer`: Converts `0` to `NaN` in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`.
2. `SimpleImputer(strategy="median")`: Imputes `NaN` using training-fold medians (robust to right-skewed clinical variables such as `Insulin`).
3. `StandardScaler()`: Standardizes features to zero mean and unit variance.
4. **Leakage Prevention**: For supervised learning, all three steps are encapsulated in a scikit-learn `Pipeline` and fit exclusively on `X_train` (or each CV training fold).

---

## 4. Clustering Methodology and Results

All clustering algorithms were executed strictly on the 8 preprocessed input features (`Outcome` excluded).

### K-Means Clustering
- Evaluated `k` from `1` to `10` for inertia (Elbow Method) and `k` from `2` to `10` for Silhouette Score (`n_init=20`, `random_state=42`).
- **Selected `k`**: `2` (highest Silhouette Score: **0.1960**; inertia reduced from `6144.00` at `k=1` to `4974.94` at `k=2`, and `4335.74` at `k=3`).
- **Cluster Sizes (`k=2`)**: Cluster 0 = `353` samples, Cluster 1 = `415` samples.
- **Visualizations**: `outputs/figures/01_elbow_method.png`, `outputs/figures/02_kmeans_clustering.png`.

### Hierarchical (Agglomerative) Clustering
Evaluated at `n_clusters = 2` across four linkage criteria:

| Linkage Method | Silhouette Score | Cluster 0 Size | Cluster 1 Size | Observation |
| :--- | :---: | :---: | :---: | :--- |
| `average` | **0.5884** | 767 | 1 | Isolates a single extreme outlier |
| `single` | 0.5848 | 767 | 1 | Chaining effect isolating 1 outlier |
| `complete` | 0.3899 | 749 | 19 | Small outlier group separated |
| `ward` | 0.1095 | 583 | 185 | Most balanced, variance-minimizing split |

- **Dendrogram**: Generated using Ward linkage (`outputs/figures/03_hierarchical_dendrogram.png`).

### K-Means vs. Hierarchical Clustering Comparison
- Although `average` linkage achieved a higher raw Silhouette Score (`0.5884` vs. K-Means `0.1960`), inspecting cluster sizes reveals why: `average` and `single` linkage separated a single extreme point (`767` vs. `1`), inflating the Silhouette Score due to an isolated outlier.
- **Adjusted Rand Index (ARI)** between K-Means (`k=2`) and best-Silhouette Hierarchical (`average`): **0.0005**, confirming they capture fundamentally different structures (a balanced core partition vs. outlier isolation).
- For meaningful patient-profile segmentation on this dataset, **K-Means (`k=2`)** or **Ward linkage** is far more informative than `average`/`single` linkage.

---

## 5. Principal Component Analysis (PCA)

PCA was applied to the standardized 8-feature matrix (`src/dimensionality_reduction.py`):

- **Variance Explained**:
  - **PC1**: 28.54% (broad metabolic/body-size axis: Glucose `0.424`, BMI `0.402`, SkinThickness `0.397`, Age `0.386`, BloodPressure `0.377`)
  - **PC2**: 18.69% (age/reproductive vs. adiposity contrast: Pregnancies `+0.558`, Age `+0.518` vs. BMI `-0.398`, SkinThickness `-0.309`)
  - **2D Total Variance Retained**: **47.23%**
  - **Components for >= 80% Variance**: **5** (82.57% cumulative)
  - **Components for >= 90% Variance**: **7** (95.21% cumulative)
- **Visualizations**: `outputs/figures/04_pca_explained_variance.png`, `outputs/figures/05_pca_2d_visualization.png`.
- **Interpretation**: Dimensionality reduction compresses 8 correlated clinical measurements into 2 orthogonal axes for visual inspection, revealing moderate separation with substantial class overlap—consistent with the ~0.80–0.84 ROC-AUC ceiling of linear and tree-based classifiers on this dataset.

---

## 6. Classification Model Comparison (Holdout Test Set)

Using a stratified 80/20 split (`n_train = 614`, `n_test = 154`, `random_state = 42`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.7468 | 0.6596 | 0.5741 | 0.6139 | **0.8181** |
| **Support Vector Machine (Linear)** | 0.7013 | 0.5909 | 0.4815 | 0.5306 | 0.8131 |
| **Logistic Regression** | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8130 |
| **K-Nearest Neighbors (k=5)** | **0.7532** | **0.6600** | **0.6111** | **0.6346** | 0.7899 |
| **Decision Tree** | 0.6818 | 0.5532 | 0.4815 | 0.5149 | 0.6357 |

- **Visualizations**: `outputs/figures/06_confusion_matrices.png`, `outputs/figures/07_roc_curves.png`, `outputs/figures/08_model_comparison.png`.

---

## 7. Stratified 5-Fold Cross-Validation Results

Evaluated on the training set (`n = 614`) with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`:

| Model | CV Accuracy (Mean ± Std) | CV F1-Score (Mean ± Std) | CV ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Support Vector Machine** | **0.7882 ± 0.0168** | 0.6524 ± 0.0233 | **0.8446 ± 0.0158** |
| **Logistic Regression** | **0.7882 ± 0.0191** | **0.6545 ± 0.0244** | 0.8434 ± 0.0185 |
| **Random Forest** | 0.7736 ± 0.0268 | 0.6528 ± 0.0251 | 0.8198 ± 0.0222 |
| **K-Nearest Neighbors** | 0.7296 ± 0.0407 | 0.5939 ± 0.0469 | 0.7843 ± 0.0373 |
| **Decision Tree** | 0.6726 ± 0.0190 | 0.5518 ± 0.0201 | 0.6510 ± 0.0148 |

### CV vs. Test-Set Comparison
- Linear models (SVM and Logistic Regression) achieved the strongest and most consistent CV ROC-AUC (`~0.844`), while on the 154-sample test split their accuracy dropped from `~0.788` (CV) to `~0.701–0.708`, illustrating normal sampling variance on a small holdout set.
- Random Forest maintained consistent ROC-AUC between CV (`0.8198`) and test (`0.8181`).
- Decision Tree trailed across both CV (`0.6510` ROC-AUC) and test (`0.6357` ROC-AUC), confirming high variance.

---

## 8. Hyperparameter Tuning (`GridSearchCV`)

`GridSearchCV` was run with 5-fold Stratified CV on `X_train` optimizing `roc_auc`:

| Model | Best Parameters | Best CV ROC-AUC | Test ROC-AUC | Test Accuracy | Test F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Support Vector Machine** | `C=10.0, kernel='linear', gamma='scale'` | **0.8447** | **0.8137** | 0.7013 | 0.5306 |
| **Logistic Regression** | `C=0.1, solver='lbfgs'` | 0.8444 | 0.8104 | 0.6883 | 0.5200 |
| **Random Forest** | `max_depth=4, min_samples_split=10, n_estimators=100` | 0.8412 | 0.8031 | 0.7208 | 0.5376 |
| **K-Nearest Neighbors** | `n_neighbors=15, weights='distance', metric='euclidean'` | 0.8328 | 0.8069 | **0.7338** | **0.5859** |

- **Key Finding**: Tuning regularization (`max_depth=4` in Random Forest) raised its CV ROC-AUC from `0.8198` to `0.8412`, and tuning `n_neighbors=15` with distance weighting raised KNN's CV ROC-AUC from `0.7843` to `0.8328` (and test ROC-AUC from `0.7899` to `0.8069`).

---

## 9. Best-Performing Model

- **By Cross-Validated & Tuned ROC-AUC**: **Support Vector Machine (`C=10.0, kernel='linear'`)** achieved the highest 5-fold CV ROC-AUC (**0.8447**) and highest tuned test ROC-AUC (**0.8137**).
- **By Baseline Test ROC-AUC**: **Random Forest** achieved **0.8181** on the holdout test set.
- **By Test Accuracy & F1-Score**: **K-Nearest Neighbors (`k=5` baseline: Accuracy `0.7532`, F1 `0.6346`; tuned `k=15`: Accuracy `0.7338`, F1 `0.5859`)**.

Because clinical screening tasks benefit from strong ranking/discrimination across thresholds (ROC-AUC) and low variance across folds, **Linear SVM (`C=10.0`)** and **Logistic Regression (`C=0.1`)** are the most stable overall candidates on this dataset.

---

## 10. Limitations and Future Improvements

1. **Missingness Rate**: Nearly half of `Insulin` (48.7%) and 29.6% of `SkinThickness` values are missing (encoded as `0`); multivariate imputation (`IterativeImputer` / KNNImputer) or missingness indicator flags could capture informative missingness.
2. **Class Imbalance & Recall**: All models exhibit moderate recall (`0.46–0.61`) at the default `0.5` probability threshold; threshold tuning or `class_weight="balanced"` can prioritize recall (reducing false negatives).
3. **Dataset Size & Generalizability**: 768 samples from a single demographic cohort limit external generalizability.

---

## 11. Conclusion

The enhanced pipeline resolves the original data leakage and invalid-zero issues, demonstrates that unsupervised clustering finds weak natural separation (Silhouette `0.1960` for K-Means) consistent with 2D PCA overlap (`47.23%` variance retained), and establishes via Stratified 5-Fold CV and `GridSearchCV` that regularized linear models (**SVM `C=10.0`**, CV ROC-AUC `0.8447`) and constrained ensembles (**Random Forest `max_depth=4`**, CV ROC-AUC `0.8412`) provide the most reliable predictive discrimination on the PIMA dataset.

