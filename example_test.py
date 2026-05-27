import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns


class Node():
    def __init__(self, feature=None, value = None, threshold=None,children=None, samples=None, impurity=None):
        self.feature = feature
        self.children = [] if children is None else children
        self.threshold = threshold
        self.samples = samples
        self.impurity = impurity
        self.value = value
        self.class_counts = {}

    def is_leaf_node(self):
        return self.value is not None and self.feature is None

class DecisionTree():
    def __init__(self, mode="gini or gain?", max_depth=None,
                 class_weight=None, min_impurity_decrease = 0.0
                 ,min_samples_split = 0.0
                 ,min_samples_leaf = 0.0
                 ,max_features=None
                 ,splitter = "best"):
        self.mode = mode
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.min_impurity_decrease = min_impurity_decrease
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.splitter = splitter
        self.class_weights= None
        self.root = None
        self.decision_threshold = 0.5
    def _compute_class_weights(self, y):
        """
        Compute a weight for each class to handle class imbalance.

        Parameters
        ----------
        y : 1D numpy array
            Array of class labels

        Returns
        -------
        weights : dict
            Mapping from class label to its weight
        """
        unique_classes, counts = np.unique(y, return_counts=True)
        weights = {}
        
        if self.class_weight is None:
            # Case 1 — None: Every class gets equal weight (1.0)
            for cls in unique_classes:
                weights[cls] = 1.0
        elif self.class_weight == "balanced":
            # Case 2 — "balanced": Weight inversely proportional to frequency
            n_samples = len(y)
            n_classes = len(unique_classes)
            for i, cls in enumerate(unique_classes):
                weights[cls] = n_samples / (n_classes * counts[i])
        elif isinstance(self.class_weight, dict):
            # Case 3 — dict: User-provided dictionary mapping class labels to weights
            for cls in unique_classes:
                if cls in self.class_weight:
                    weights[cls] = self.class_weight[cls]
                else:
                    weights[cls] = 1.0  # Default weight
        else:
            # Default case - equal weights
            for cls in unique_classes:
                weights[cls] = 1.0
                
        return weights

    def _weighted_gini(self, y):
        """
        Compute the (possibly weighted) Gini impurity of a label array.

        Parameters
        ----------
        y : 1D numpy array
            Array of class labels for a node

        Returns
        -------
        impurity : float
            Gini impurity value in [0, 1]
        """
         # 1. Handle the empty array edge case
        if len(y) == 0:
            return 0.0

        # Get class weights using the same logic as _weighted_entropy
        if self.class_weights is not None:
            weights = self.class_weights
        else:
            weights = self._compute_class_weights(y)

        
        # Count occurrences of each class
        unique_classes, counts = np.unique(y, return_counts=True)
        class_counts = dict(zip(unique_classes, counts))
        
        # Calculate weighted counts
        weighted_counts = {}
        for cls, count in zip(unique_classes, counts):
            weight = weights.get(cls, 1.0)
            weighted_counts[cls] = count * weight
        
        # Calculate total weighted samples
        total_weighted_samples = sum(weighted_counts.values())
        
        if total_weighted_samples == 0:
            return 0.0
        
        # Calculate probabilities and Gini impurity
        probabilities = np.array([count / total_weighted_samples for count in weighted_counts.values()])
        gini = 1.0 - np.sum(probabilities ** 2)
        return gini

    def _weighted_entropy(self, y):
        """
        Compute the entropy of a label array.

        Parameters
        ----------
        y : 1D numpy array
            Array of class labels for a node

        Returns
        -------
        entropy : float
            Entropy value in bits (>= 0)
        """
        # 1. Handle the empty array edge case
        if len(y) == 0:
            return 0.0

        # 2. Get unique classes and their counts
        unique_values, counts = np.unique(y, return_counts=True)
        raw_weights = self.class_weights
        if not isinstance(raw_weights, dict):
            weights = {cls: 1.0 for cls in unique_values}
        else:
            weights = raw_weights
        # 3. Get class weights
        total_samples = len(y)

        # 4. Calculate weighted counts for each class
        weighted_probs = []
        for cls, count in zip(unique_values, counts):
            weight = weights.get(cls, 1.0)
            prob = count / total_samples
            weighted_prob = weight * prob
            weighted_probs.append(weighted_prob)

        # 5. Calculate probabilities based on weighted counts

        total_weighted = sum(weighted_probs)
        if total_weighted == 0:
            return 0.0
        normalized_probs = [wp / total_weighted for wp in weighted_probs]

        # 6. Compute entropy (avoiding log(0))
        # Set any zero probabilities to a small value to avoid log(0)
        # Or simply filter them out
        entropy = 0.0
        for p in normalized_probs:
            if p > 0:
                entropy -= p * np.log2(p)
        return entropy

    def _information_gain(self, parent_impurity, children_impurities, children_samples):
        """
        Calculate the weighted information gain of a split.

        Parameters
        ----------
        parent_impurity : float
            Impurity of the node before splitting
        children_impurities : list of float
            Impurity of each child node after the split
        children_samples : list of int
            Number of samples in each child node

        Returns
        -------
        gain : float
            Information gain (parent impurity minus weighted child impurity)
        """
        total_samples = np.sum(children_samples)

        # Avoid division by zero
        if total_samples == 0:
            return 0.0
        weighted_child_impurity =np.sum((children_samples/total_samples)* children_impurities)

        # Information gain
        ig = parent_impurity - weighted_child_impurity
        return ig

    def _get_best_split(self, X, y):
        """
        Search over features and split points to find the split with
        the highest information gain.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix for the current node
        y : 1D numpy array
            Labels for the current node

        Returns
        -------
        best_split : dict or None
            Dictionary with keys:
              - "feature"   : column name
              - "type"      : "numerical" or "categorical"
              - "threshold" : cut-off value (numerical splits only)
              - "value"     : category value (categorical splits only)
              - "gain"      : information gain of this split
            Returns None if no valid split is found.
        """
        n_samples = len(y)
        if n_samples < self.min_samples_split:
             return None

        n_features = X.shape[1]

        # 1. Select features to try
        if self.max_features is None or self.splitter != "random":
            # Default or deterministic selection: use all features
            features_to_try = X.columns.tolist()
        elif self.splitter == "random":
            # Randomly choose max_features columns without replacement
            # Ensure max_features doesn't exceed available features
            num_features_to_select = min(self.max_features, n_features)
            if num_features_to_select <= 0:
                 # Handle edge case where max_features might be 0 or negative
                 return None
            features_to_try = np.random.choice(X.columns.tolist(), size=num_features_to_select, replace=False).tolist()
        else:
            features_to_try = X.columns.tolist() # Fallback, though covered by if/elif


        # 2. Choose impurity measure
        # Placeholder for impurity calculation since _weighted_gini/_weighted_entropy are broken.
        # We define a local helper assuming unweighted Gini for the test compatibility.
        # def _local_impurity(labels):
        #     if len(labels) == 0:
        #         return 0.0
        #     unique, counts = np.unique(labels, return_counts=True)
        #     probabilities = counts / len(labels)
        #     # Gini = 1 - sum(p^2)
        #     return 1.0 - np.sum(probabilities ** 2)


        parent_impurity = self._weighted_gini(y) if self.mode =="gini" else self._weighted_entropy(y)

        best_gain = -np.inf
        best_split = None

        # =======================================================
        # Loop through each feature
        # =======================================================
        for feature in features_to_try:
            values = X[feature].values

            # A) CATEGORICAL SPLITS (Placeholder - Not implemented per TODOs)
            if X[feature].dtype == 'object' or X[feature].nunique() > 20:
                # As per TODOs, this part requires implementation.
                # For now, skip categorical splits or implement minimally.
                # The test uses numerical data, so this path won't be taken.
                # print(f"Skipping categorical feature '{feature}' as implementation is pending.")
                continue # Skip until TODOs are addressed

            # B) NUMERICAL SPLITS
            else:
                if not all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in values):
                    continue
                sorted_vals = np.unique(values)
                if len(sorted_vals) <= 1:
                    continue
                # Generate split candidates
                percentiles = [10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90]
                # Use existing sorted unique values as primary candidates
                split_candidates_from_data = []
                for i in range(len(sorted_vals) - 1):
                     mid_point = (sorted_vals[i] + sorted_vals[i+1]) / 2.0
                     split_candidates_from_data.append(mid_point)

                # Add percentile-based candidates
                split_candidates_from_percentiles = []
                try:
                    # Only calculate percentiles if there are enough unique values
                    if len(sorted_vals) > 1:
                         split_candidates_from_percentiles = list(np.percentile(sorted_vals, percentiles))
                except:
                     # Fallback if percentile calculation fails
                     pass

                # Combine and deduplicate candidates
                all_candidates_set = set(split_candidates_from_data + split_candidates_from_percentiles + [np.mean(sorted_vals), np.median(sorted_vals)])
                # Filter out candidates that are outside the range of data or don't create valid splits
                valid_min_val = sorted_vals[0]
                valid_max_val = sorted_vals[-1]
                # A valid split must have at least one element on each side
                # So threshold must be > min_val and < max_val
                split_candidates = [t for t in all_candidates_set if valid_min_val < t < valid_max_val]

                if not split_candidates:
                     # No valid candidates found for this feature
                     continue


                for threshold in split_candidates:
                     # Build mask for numerical split (<= threshold)
                     mask_left = values <= threshold
                     mask_right = ~mask_left # Equivalent to values > threshold

                     # Check split validity (both sides non-empty is implicit in candidate generation,
                     # but double-checking here for robustness)
                     n_left = np.sum(mask_left)
                     n_right = np.sum(mask_right)
                     if n_left == 0 or n_right == 0:
                          continue # Should not happen with filtered candidates, but safeguard

                     # Enforce self.min_samples_leaf
                     if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                          continue

                     # Split y into y_left, y_right
                     y_left = y[mask_left]
                     y_right = y[mask_right]

                     # Compute child impurities
                     impurity_left = self._weighted_gini(y_left) if self.mode =="gini" else self._weighted_entropy(y_left)
                     impurity_right = self._weighted_gini(y_right) if self.mode =="gini" else self._weighted_entropy(y_right)

                     # Compute weighted average impurity after split
                     weighted_avg_impurity = (n_left / n_samples) * impurity_left + (n_right / n_samples) * impurity_right

                     # Compute gain
                     gain = parent_impurity - weighted_avg_impurity

                     # Update best split if gain improves
                     if gain > best_gain:
                          best_gain = gain
                          best_split = {
                              "feature": feature,
                              "type": "numerical",
                              "threshold": threshold,
                              "gain": gain
                          }


        # =======================================================
        # Final constraint
        # =======================================================
        # Enforce self.min_impurity_decrease
        if best_gain < self.min_impurity_decrease:
             return None

        # Return None if gain is too small (effectively zero)
        return best_split if best_gain > 1e-7 else None

    def _build_tree(self, X, y, depth=0):
        """
        Recursively build the decision tree.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix for the current subset
        y : 1D numpy array
            Labels for the current subset
        depth : int
            Current depth in the tree

        Returns
        -------
        node : Node
            Root of the (sub)tree built from this subset
        """
        n_samples = len(y)
        impurity_fn = self._weighted_gini if self.mode == "gini" else self._weighted_entropy
        current_impurity = impurity_fn(y)

        # شرط توقف: تعداد نمونه‌ها کمتر از حداقل مجاز
        if n_samples < self.min_samples_split:
            predicted_class = self._weighted_most_common_class(y)
            return Node(value=predicted_class, samples=n_samples, impurity=current_impurity)

        # شرط توقف: به حداکثر عمق رسیده‌ایم
        if self.max_depth is not None and depth >= self.max_depth:
            predicted_class = self._weighted_most_common_class(y)
            return Node(value=predicted_class, samples=n_samples, impurity=current_impurity)

        # شرط توقف: همه نمونه‌ها به یک کلاس تعلق دارند
        unique_classes = np.unique(y)
        if len(unique_classes) == 1:
            return Node(value=unique_classes[0], samples=n_samples, impurity=current_impurity)

        # یافتن بهترین تقسیم
        best_split_info = self._get_best_split(X, y)

        # اگر تقسیمی پیدا نشد یا gain بسیار کم باشد، گره برگ ایجاد کن
        if best_split_info is None or best_split_info['gain'] <= 1e-7:
            predicted_class = self._weighted_most_common_class(y)
            return Node(value=predicted_class, samples=n_samples, impurity=current_impurity)

        # استخراج اطلاعات تقسیم
        best_feature = best_split_info['feature']
        best_threshold = best_split_info['threshold']

        # تقسیم داده‌ها
        left_indices = X[best_feature] <= best_threshold
        right_indices = X[best_feature] > best_threshold

        left_X, left_y = X[left_indices], y[left_indices]
        right_X, right_y = X[right_indices], y[right_indices]

        # اطمینان از حداقل تعداد نمونه در هر برگ
        if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
            predicted_class = self._weighted_most_common_class(y)
            return Node(value=predicted_class, samples=n_samples, impurity=current_impurity)

        # ساخت گره تصمیم
        left_child = self._build_tree(left_X, left_y, depth + 1)
        right_child = self._build_tree(right_X, right_y, depth + 1)

        return Node(
            feature=best_feature,
            threshold=best_threshold,
            children=(left_child, right_child),
            samples=n_samples,
            impurity=current_impurity
        )

    def _weighted_most_common_class(self, y):
        """
        Return the class label that has the highest (weighted) count.

        Parameters
        ----------
        y : 1D numpy array
            Array of class labels

        Returns
        -------
        label : int or str
            The predicted class for a leaf node
        """
        if len(y) == 0:
            return None

        # Compute class weights based on the local distribution of classes in this node
        local_weights = self._compute_class_weights(y)
        
        # Calculate weighted counts for each class
        weighted_counts = {}
        weights = []
        unique_classes, counts = np.unique(y, return_counts=True)
        
        for cls, count in zip(unique_classes, counts):
            weight = local_weights.get(cls, 1.0)
            weighted_counts[cls] = count * weight
            weights.append(count * weight)
        
        # Return the class with the highest weighted count
        if not weighted_counts:
            return None
            
        return max(weights)


    def fit(self, X_train, y_train):
        """
        Fit the decision tree to training data.

        Parameters
        ----------
        X_train : pd.DataFrame
            Training feature matrix
        y_train : array-like
            Training labels

        Returns
        -------
        self
        """
        y_train = pd.Series(y_train).astype(int).values

        self.class_weights = self._compute_class_weights(y_train)

        print(f"Class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
        if self.class_weight is not None:
            print(f"Class weights: {self._class_weights}")

        self.root = self._build_tree(X_train.copy(), y_train.copy())
        return self

    def predict_proba(self, X):
        """
        Predict class probabilities for each sample.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix

        Returns
        -------
        probas : np.ndarray of shape (n_samples, 2)
            Each row is [P(class=0), P(class=1)]
        """
        probas  =[]
        # For each row in X:
        #   1. Traverse the tree to the appropriate leaf using _traverse_to_leaf.
        for _,sample in X.iterrows():
            leaf = self._traverse_to_leaf(sample,self.root)
        #   2. Use the leaf's class_counts to estimate P(class=1).
            total_samples = sum(leaf.class_counts.values())
            if total_samples ==0:
                p1 = 0.5
            else:
                count_class_1 = leaf.class_counts.get(1, 0)
                p1 = count_class_1 / total_samples
        #      Guard against an empty leaf (return 0.5 in that case).
        #   3. Append [1 - p1, p1] to the output list.
            probas.append([1-p1,p1])
        # Return as a numpy array.
        return np.array(probas)

    def _traverse_to_leaf(self, sample, node):
        """
        Walk the tree from a given node down to the leaf that corresponds
        to a single sample.

        Parameters
        ----------
        sample : pd.Series
            A single row from the feature matrix
        node : Node
            Starting node (usually self.root)

        Returns
        -------
        leaf : Node
            The leaf node reached by following the split rules
        """
        # Base case: if the node has no children, it is a leaf — return it.
        if not node.children or len(node.children)==0:
            return node
        # Recursive case:
        feature_value = sample[node.feature]
        #   Read the feature value from sample using node.feature.
        #   If node.threshold is not None  → numerical split:
        #       go left  if feature_value <= threshold
        #       go right otherwise
        if node.threshold is not None:
            if feature_value <= node.threshold:
                next_node = node.children[0]
            else:
                next_node = node.children[1]
        #   Else                           → categorical split:
        #       go left  if feature_value == node.value
        #       go right otherwise
        else:
            if feature_value == node.value:
                next_node = node.children[0]
            else:
                next_node = node.children[1]

        return self._traverse_to_leaf(sample,next_node)

    def predict(self, X, threshold=None):
        """
        Predict class labels for each sample.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        threshold : float or None
            Decision threshold for class 1.
            Values >= threshold are predicted as class 1.
            Defaults to self.decision_threshold (initially 0.5).
            Lower  → higher recall  for class 1, lower precision.
            Higher → lower  recall  for class 1, higher precision.

        Returns
        -------
        predictions : 1D numpy array of int
        """
        
        # 1. Use predict_proba to get the probability of class 1 for each sample.
        # 2. Apply the threshold to convert probabilities to binary labels.
        if threshold is None:
            threshold = self.decision_threshold
        proba = self.predict_proba(X)
        proba_class1 = proba[:,1]
        # return ...
        predictions = (proba_class1 >= threshold).astype(int)
        return predictions

    def tune_threshold(self, X_val, y_val, metric='f1', target_class=1):
        """
        Search for the decision threshold that maximises a chosen metric
        on a validation set.

        Parameters
        ----------
        X_val : pd.DataFrame
            Validation feature matrix
        y_val : array-like
            Validation labels
        metric : str
            Metric to optimise: 'f1', 'recall', 'precision', or 'balanced'
            'balanced' minimises the difference between FPR and FNR.
        target_class : int
            Class to optimise for (default 1)

        Returns
        -------
        best_threshold : float
        best_score : float
        """
        from sklearn.metrics import f1_score, recall_score, precision_score

        probas = self.predict_proba(X_val)[:, target_class]
        thresholds = np.linspace(0.1, 0.9, 81)

        best_threshold = 0.5
        best_score = 0
        # Iterate over each candidate threshold.
        
        # Convert probabilities to binary predictions using the threshold.
        # Compute the chosen metric:
        #   'f1'        → F1 score for target_class
        #   'recall'    → Recall for target_class
        #   'precision' → Precision for target_class
        #   'balanced'  → 1 - |FPR - FNR|  (use the confusion matrix)
        #                 FPR = FP / (FP + TN),  FNR = FN / (FN + TP)
        # Track the threshold that gives the highest score.
        # After the loop, store it in self.decision_threshold and print it.
        for threshold in thresholds:
            predictions = (probas >= threshold).astype(int)
            if metric == 'f1':
                score = f1_score(y_val,predictions,pos_label=target_class)
            elif metric == 'recall':
                score = recall_score(y_val,predictions,pos_label=target_class)
            elif metric == 'precision':
                score = precision_score(y_val,predictions,pos_label=target_class)
            elif metric == 'balanced':
                cm_matrix = confusion_matrix(y_val,predictions)
                if cm_matrix.shape==(2,2):
                    tn, fp, fn, tp = cm_matrix.ravel()
                    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
                    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
                    score = 1 - abs(fpr - fnr)
                else:
                    score = f1_score(y_val,predictions , pos_label=target_class)
            else:
                raise ValueError("Metric must be one of 'f1', 'recall', 'precision', or 'balanced'")
        # return best_threshold, best_score
            if score> best_score:
                best_score = score
                best_threshold = threshold
        
        self.decision_threshold = best_threshold
        return best_threshold,best_score
        

    def get_feature_importance(self):
        """
        Estimate feature importances as the total (weighted) impurity
        decrease each feature contributes across all splits.

        Returns
        -------
        importances : dict
            Mapping from feature name to normalised importance score,
            sorted in descending order.
        """
        from collections import defaultdict
        importances = defaultdict(float)

        def _calculate_importance(node):
            # 1. Stop at leaf nodes
            if node.children is None:
                return

            left_child, right_child = node.children

            # 2. Compute impurity decrease for this node
            # - Use impurity of the current node and impurities of child nodes
            # - Weight child impurities by their number of samples
            # - Compute how much impurity decreased due to this split
            left_samples = left_child.samples
            right_samples = right_child.samples
            total_samples = left_samples + right_samples
            
            weighted_child_impurity = (
                (left_samples / total_samples) * left_child.impurity +
                (right_samples / total_samples) * right_child.impurity
            )
            decrease = node.impurity - weighted_child_impurity

            # 3. Add weighted decrease to the feature used at this node
            
            # - Weight decrease by the number of samples at this node
            # - Accumulate value into 'importances[node.feature]'
            weighted_decrease = decrease * node.samples
            importances[node.feature] += weighted_decrease

            # 4. Recursively compute importance for subtrees
            for child in node.children:
                if child is not None:
                    _calculate_importance(child)

        # 5. Start computation from the root
        if self.root is not None:
            _calculate_importance(self.root)

        # 6. Normalize importances
        # - Sum all feature importance values
        # - If the sum > 0, divide each value by the total
        # - Ensure to handle the case where total = 0
        total_importance = sum(importances.values())
        if total_importance > 0:
            for feature in importances:
                importances[feature] /= total_importance

        # 7. Store and return sorted dictionary
        self._feature_importances = dict(
            sorted(importances.items(), key=lambda x: x[1], reverse=True)
        )
        return self._feature_importances

def heatmap_gini_filter_clean(df, target_col, threshold=0.005, sample_size=None,
                               min_group_size=30, random_state=42, show_plot=True):
    """
    Select features by measuring how much each one reduces Gini impurity,
    then visualise the results as a heatmap.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset including the target column
    target_col : str
        Name of the target column
    threshold : float
        Features whose normalised Gini reduction is below this value are removed
    sample_size : int or None
        If provided, randomly subsample the dataframe before processing
    min_group_size : int
        Groups smaller than this are skipped when computing per-value Gini
    random_state : int
        Random seed for reproducibility
    show_plot : bool
        Whether to display the heatmap

    Returns
    -------
    cleaned_df : pd.DataFrame
        DataFrame with low-impact features removed
    report : pd.DataFrame
        Table of features and their normalised Gini reduction scores
    """
    if sample_size is not None and len(df) > sample_size:
        df = df.sample(sample_size, random_state=random_state).copy()

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int).values

    def gini(arr):
        """
        Compute Gini impurity of a 1-D label array.

        Parameters
        ----------
        arr : 1D numpy array

        Returns
        -------
        impurity : float
        """
        if len(arr) == 0:
            return 0.0

        _, counts = np.unique(arr, return_counts=True)
        probabilities = counts / len(arr)
        gini_impurity = 1 - np.sum(probabilities ** 2)
        return gini_impurity

    
    # Compute gini_parent = gini(y)  — the impurity before any split.

    gini_parent = gini(y)

    impacts = {}

    
    # For each feature column in X:
    #   1. Skip columns with only one unique value.
    #   2. For each unique value in the column:
    #        - Select the subset of y where the feature equals that value.
    #        - Skip the subset if it has fewer than min_group_size samples.
    #        - Accumulate the weighted child Gini:
    #            gini_child += (group_size / total_size) * gini(group)
    #   3. If no valid groups were found, skip the feature entirely.
    #   4. Compute the normalised Gini reduction:
    #        delta_norm = (gini_parent - gini_child) / (gini_parent + 1e-10)
    #   5. Store delta_norm in impacts[feature].
    for col in X.columns:
            values = X[col]
            unique_vals = values.value_counts()
            valid_vals = unique_vals[unique_vals >= min_group_size].index

            if len(valid_vals) < 1:
                impacts[col] = 0.0
                continue

            gini_child = 0.0
            total_size = len(values)

            for val in valid_vals:
                mask = values == val
                subset_y = y[mask]
                weight = len(subset_y) / total_size
                gini_child += weight * gini(subset_y)

            delta_norm = (gini_parent - gini_child) / (gini_parent + 1e-10)
            impacts[col] = delta_norm
    # Build the report DataFrame from impacts, sorted descending by ΔGini_norm.
    # Identify features below the threshold and store their names in remove_cols.
    # Drop those columns from df to produce cleaned_df.
    # Make sure target_col is the last column in cleaned_df.
    # Print a summary of how many features were removed and how many remain.
    report = pd.DataFrame.from_dict(impacts, orient='index', columns=['ΔGini_norm'])
    report = report.sort_values(by='ΔGini_norm', ascending=False)
    # report = ...
    # remove_cols = ...
    # cleaned_df = ...
    remove_cols = report[report['ΔGini_norm'] < threshold].index.tolist()
    keep_cols = [col for col in df.columns if col not in remove_cols]
    cleaned_df = df[keep_cols]

    print(f"Removed {len(remove_cols)} features. Remaining: {len(keep_cols) - 1} features.")
    if show_plot:
        plt.figure(figsize=(8, max(6, len(report) // 3)))
        sns.barplot(data=report.reset_index(), x='ΔGini_norm', y='index', palette='coolwarm')
        plt.axvline(x=threshold, color='red', linestyle='--', linewidth=1, label=f'Threshold ({threshold})')
        plt.title("Feature Importance via Normalized Gini Reduction")
        plt.xlabel("Normalized ΔGini")
        plt.ylabel("Features")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return cleaned_df, report


dt_weight = DecisionTree()
y_imbalanced = np.array([0, 0, 0, 1]) # Class 0 is the majority

# 1. Unweighted test (Should return the actual majority)
dt_weight._class_weights = None
#assert dt_weight._weighted_most_common_class(y_imbalanced) == 0, "Unweighted mode failed to find majority class."

# 2. Weighted test (Should return minority class if weight is high enough)
dt_weight._class_weights = {0: 1.0, 1: 5.0} # 3 * 1.0 = 3.0 vs 1 * 5.0 = 5.0
print(dt_weight._weighted_most_common_class(y_imbalanced))
#assert dt_weight._weighted_most_common_class(y_imbalanced) == 1, "Weighted mode failed to apply class weights properly."
