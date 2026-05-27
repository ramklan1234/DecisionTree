# Enhanced Decision Tree Classifier

## Project Overview
This repository contains a from-scratch implementation of a Decision Tree classifier designed for handling imbalanced classification tasks. Developed as part of an advanced Artificial Intelligence curriculum, the implementation extends standard CART algorithms with custom impurity measures, explicit class weighting, dynamic decision threshold optimization, and Gini-based feature selection. The codebase is structured to provide full algorithmic transparency, enabling granular control over tree construction, pruning, and inference behavior.

## Architecture & Core Components
The implementation follows an object-oriented design pattern comprising two primary classes and a standalone feature selection utility:

- `Node`: Represents the fundamental unit of the tree topology. Stores splitting criteria (feature index, threshold), node statistics (sample count, impurity, class distribution), and child references. Differentiates between internal decision nodes and terminal leaf nodes.
- `DecisionTree`: Encapsulates the training, inference, and optimization logic. Manages hyperparameters, computes impurity measures, performs recursive tree construction, and handles probability estimation with dynamic thresholding.
- `heatmap_gini_filter_clean`: A preprocessing utility that ranks features by their normalized Gini impurity reduction and filters low-signal variables before model training.

## Algorithmic Implementation Details

### Impurity Measures & Information Gain
The splitting logic supports two impurity metrics, both extended to accommodate sample weighting:
- **Weighted Gini Impurity**: $G = 1 - \sum_{k=1}^{K} p_k^2$, where $p_k$ is the class probability adjusted by inverse-frequency or user-defined weights.
- **Weighted Entropy**: $H = -\sum_{k=1}^{K} p_k \log_2(p_k)$, computed using normalized weighted probabilities.
- **Information Gain**: Computed as the difference between parent impurity and the sample-weighted average impurity of child nodes. Splits yielding gains below `min_impurity_decrease` or below a numerical tolerance ($10^{-7}$) are discarded to prevent overfitting.

### Splitting Logic & Candidate Generation
`_get_best_split` evaluates all eligible features at each node:
- **Numerical Features**: Generates split candidates using midpoints between sorted unique values and decile percentiles (10th–90th). Candidates are validated to ensure non-empty partitions and compliance with `min_samples_leaf`.
- **Categorical Features**: Skipped in the current implementation but structured for future extension via one-vs-rest or subset-based partitioning.
- **Random Subsetting**: Supports `max_features` and `splitter="random"` for ensemble compatibility.

### Recursive Tree Construction
`_build_tree` constructs the tree using depth-first recursion with multiple early-stopping conditions:
1. Sample count below `min_samples_split`
2. Current depth exceeds `max_depth`
3. Node purity (single class)
4. No valid split satisfies `min_impurity_decrease`
When a stopping condition is met, the node becomes a leaf. The predicted class is determined via `_weighted_most_common_class`, which applies class weights to raw counts before selecting the mode.

### Class Imbalance Handling
Class weights are computed during `fit` and applied during both impurity calculation and leaf node classification:
- `None`: Uniform weighting ($w_k = 1.0$)
- `"balanced"`: Inverse frequency scaling: $w_k = \frac{N}{K \cdot n_k}$
- `dict`: User-specified weights with fallback to $1.0$ for unspecified classes

### Inference & Threshold Optimization
- `predict_proba`: Traverses each sample to its terminal leaf and returns empirical class probabilities derived from the leaf's `class_counts`.
- `tune_threshold`: Performs a dense grid search over $[0.1, 0.9]$ (81 points) to optimize the decision boundary for a specified metric:
  - `f1`: Harmonic mean of precision and recall
  - `recall`: True positive rate
  - `precision`: Positive predictive value
  - `balanced`: $1 - |FPR - FNR|$, minimizing asymmetry between false positive and false negative rates
The optimized threshold is stored in `self.decision_threshold` and applied during subsequent `predict` calls.

### Feature Importance Estimation
`get_feature_importance` traverses the constructed tree and accumulates the total weighted impurity decrease contributed by each feature. Importance scores are normalized to sum to $1.0$, providing a consistent ranking for interpretability and downstream feature selection.

## Feature Engineering & Selection Pipeline
The notebook demonstrates a robust preprocessing workflow:
- **Data Leakage Mitigation**: Strict separation of preprocessing statistics computation to the training fold. Temporal and subject-level leakage prevention.
- **Feature Construction**: Composite metrics (e.g., `adr_per_guest`), binary flags (`is_last_minute_booking`, `has_previous_cancellations`), and temporal binning (`booking_window_category`).
- **Gini-Based Filtering**: `heatmap_gini_filter_clean` computes normalized Gini reduction per feature, removes variables below a configurable threshold (default: $0.005$), and enforces minimum group sizes to stabilize impurity estimates.

## Evaluation Methodology
- **Stratified Splitting**: 60/20/20 train/validation/test split with `stratify=y` to preserve class distribution across folds.
- **Hyperparameter Optimization**: Systematic grid search over `max_depth`, `min_samples_split`, and `class_weight` configurations, validated using F1-score on the minority class.
- **Metrics**: Precision, Recall, F1-Score, Accuracy, and Confusion Matrix analysis. Emphasis on Recall optimization for high-cost false negative scenarios.

## Usage & API Reference

```python
from DT_Library import DecisionTree, heatmap_gini_filter_clean
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Feature selection
cleaned_df, _ = heatmap_gini_filter_clean(df, target_col='target', threshold=0.005)

# 2. Data splitting
X = cleaned_df.drop(columns=['target'])
y = cleaned_df['target']
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# 3. Model initialization & training
model = DecisionTree(
    mode='gini',
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    min_impurity_decrease=0.0005,
    class_weight='balanced'
)
model.fit(X_train, y_train)

# 4. Threshold optimization
best_thresh, best_score = model.tune_threshold(X_val, y_val, metric='f1', target_class=1)

# 5. Inference
predictions = model.predict(X_test, threshold=best_thresh)
print(classification_report(y_test, predictions))
```

## Dependencies & Setup
- Python 3.7+
- numpy >= 1.20
- pandas >= 1.3
- scikit-learn >= 0.24 (metrics and utilities only)
- matplotlib >= 3.4
- seaborn >= 0.11

Install dependencies:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

## License
MIT License. This implementation is intended for academic and research purposes.
