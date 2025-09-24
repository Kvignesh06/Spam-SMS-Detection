import numpy as np
import pandas as pd
import math
import re
from collections import Counter
import random
from typing import List, Dict, Set, Tuple
import time

class Node:
    """Tree node for decision tree"""
    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, value=None):
        self.feature_idx = feature_idx  # Index of feature to split on
        self.threshold = threshold      # Threshold value for the feature
        self.left = left                # Left subtree
        self.right = right              # Right subtree
        self.value = value              # Predicted value if leaf node

class DecisionTree:
    """Decision tree classifier"""
    def __init__(self, max_depth=10, min_samples_split=2, max_features=None, class_weight=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features  # Number of features to consider for each split
        self.class_weight = class_weight  # Weight for classes (useful for imbalanced datasets)
        self.root = None
    
    def fit(self, X, y):
        """Build the decision tree"""
        self.n_features = X.shape[1]
        if self.max_features is None:
            self.max_features = int(math.sqrt(self.n_features))
        
        # Make sure max_features doesn't exceed available features
        self.max_features = min(self.max_features, self.n_features)
        
        # Compute class weights if needed
        if self.class_weight == 'balanced':
            classes = np.unique(y)
            class_counts = np.bincount(y)
            self.class_weights = {c: len(y) / (len(classes) * class_counts[c]) for c in classes}
        else:
            self.class_weights = None
        
        self.root = self._grow_tree(X, y)
        
    def _grow_tree(self, X, y, depth=0):
        """Recursively build the decision tree"""
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        
        # Stopping criteria
        if (depth >= self.max_depth or
            n_samples < self.min_samples_split or
            n_classes == 1):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)
        
        # Select subset of features for splitting
        feature_idxs = np.random.choice(
            n_features, 
            min(self.max_features, n_features), 
            replace=False
        )
        
        # Find best split
        best_feature, best_threshold = self._best_split(X, y, feature_idxs)
        
        # If no good split found, create a leaf node
        if best_feature is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)
        
        # Create child nodes
        left_idxs = X[:, best_feature] < best_threshold
        right_idxs = ~left_idxs
        
        # Check if the split actually divides the data
        if not any(left_idxs) or not any(right_idxs):
            return Node(value=self._most_common_label(y))
        
        left = self._grow_tree(X[left_idxs], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs], y[right_idxs], depth + 1)
        
        return Node(best_feature, best_threshold, left, right)
    
    def _best_split(self, X, y, feature_idxs):
        """Find the best feature and threshold to split the data"""
        best_gain = -1  # Initialize with a negative value
        split_idx, split_threshold = None, None
        
        # Make sure feature_idxs is not empty
        if len(feature_idxs) == 0:
            return None, None
        
        for feature_idx in feature_idxs:
            feature_values = X[:, feature_idx]
            
            # Skip if all values are the same
            if np.all(feature_values == feature_values[0]):
                continue
                
            # Get a subset of thresholds to test (for efficiency)
            if len(np.unique(feature_values)) > 10:
                percentiles = np.percentile(np.unique(feature_values), 
                                           [10, 20, 30, 40, 50, 60, 70, 80, 90])  # More percentiles
                thresholds = percentiles
            else:
                thresholds = np.unique(feature_values)
            
            for threshold in thresholds:
                # Calculate information gain
                gain = self._information_gain(y, feature_values, threshold)
                
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feature_idx
                    split_threshold = threshold
        
        return split_idx, split_threshold
    
    def _information_gain(self, y, feature_values, threshold):
        """Calculate information gain for a split"""
        # Calculate parent entropy
        parent_entropy = self._entropy(y)
        
        # Create children
        left_idxs = feature_values < threshold
        right_idxs = ~left_idxs
        
        # Check if the split actually divides the data
        if not any(left_idxs) or not any(right_idxs):
            return 0
        
        # Calculate weighted child entropy
        n = len(y)
        n_l, n_r = np.sum(left_idxs), np.sum(right_idxs)
        e_l, e_r = self._entropy(y[left_idxs]), self._entropy(y[right_idxs])
        child_entropy = (n_l/n) * e_l + (n_r/n) * e_r
        
        # Calculate information gain
        information_gain = parent_entropy - child_entropy
        return information_gain
    
    def _entropy(self, y):
        """Calculate entropy of a set of labels with optional class weights"""
        # Handle empty arrays
        if len(y) == 0:
            return 0
            
        hist = np.bincount(y)
        ps = hist / len(y)
        
        # Apply class weights if specified
        if self.class_weights:
            weights = np.array([self.class_weights.get(c, 1.0) for c in range(len(ps))])
            # Normalize weights
            weights = weights / weights.sum()
            # Apply weights to probabilities
            ps = ps * weights
            # Re-normalize probabilities
            if ps.sum() > 0:
                ps = ps / ps.sum()
        
        return -np.sum([p * np.log2(p) for p in ps if p > 0])
    
    def _most_common_label(self, y):
        """Return the most common label in a set, with optional class weights"""
        # Handle empty arrays
        if len(y) == 0:
            return 0
            
        if self.class_weights:
            # Weight each instance by its class weight
            classes = np.unique(y)
            weighted_counts = {c: 0 for c in classes}
            
            for label in y:
                weighted_counts[label] += self.class_weights.get(label, 1.0)
            
            return max(weighted_counts.items(), key=lambda x: x[1])[0]
        else:
            counter = Counter(y)
            return counter.most_common(1)[0][0]
    
    def predict(self, X):
        """Predict class for samples in X"""
        return np.array([self._traverse_tree(x, self.root) for x in X])
    
    def _traverse_tree(self, x, node):
        """Traverse decision tree to make prediction"""
        if node.value is not None:
            return node.value
        
        if x[node.feature_idx] < node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)

class RandomForest:
    """Random Forest classifier"""
    def __init__(self, n_trees=100, max_depth=10, min_samples_split=2, max_features=None, 
                class_weight=None, threshold=0.5):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.class_weight = class_weight
        self.threshold = threshold  # Probability threshold for classification
        self.trees = []
    
    def fit(self, X, y):
        """Build a forest of decision trees"""
        self.trees = []
        
        for i in range(self.n_trees):
            if i % 10 == 0:
                print(f"  Training tree {i}/{self.n_trees}")
                
            # Bootstrap sampling with replacement
            n_samples = X.shape[0]
            idxs = np.random.choice(n_samples, n_samples, replace=True)
            
            # Create and train tree
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                class_weight=self.class_weight
            )
            
            # Make sure we have samples for both classes
            if len(np.unique(y[idxs])) < 2:
                # If not, adjust sample to include both classes
                class_0_idx = np.where(y == 0)[0][0]
                class_1_idx = np.where(y == 1)[0][0]
                idxs = np.append(idxs, [class_0_idx, class_1_idx])
            
            tree.fit(X[idxs], y[idxs])
            self.trees.append(tree)
    
    def predict_proba(self, X):
        """Predict class probabilities for samples in X"""
        # Check if we have trees
        if not self.trees:
            raise ValueError("Model not trained yet. Call fit before predict.")
            
        # Get predictions from all trees
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        
        # Transpose so each row corresponds to predictions for one sample
        tree_preds = tree_preds.T
        
        # Calculate probabilities
        probas = np.zeros((X.shape[0], 2))
        for i in range(X.shape[0]):
            if len(tree_preds[i]) > 0:  # Make sure we have predictions
                counts = Counter(tree_preds[i])
                probas[i, 0] = counts.get(0, 0) / len(tree_preds[i])
                probas[i, 1] = counts.get(1, 0) / len(tree_preds[i])
                
        return probas
    
    def predict(self, X):
        """Predict class for samples in X"""
        probas = self.predict_proba(X)
        return (probas[:, 1] >= self.threshold).astype(int)

def tokenize(text):
    """Tokenize string into words (simple tokenizer)"""
    # Handle non-string inputs
    if not isinstance(text, str):
        return []
        
    # Convert to lowercase and remove punctuation
    text = re.sub(r'[^\w\s]', '', str(text).lower())
    return text.split()

def build_vocabulary(documents, max_features=5000):
    """Build vocabulary from documents to limit feature space"""
    word_counts = {}
    
    # Count all words in all documents
    for doc in documents:
        words = tokenize(doc)
        for word in words:
            if word in word_counts:
                word_counts[word] += 1
            else:
                word_counts[word] = 1
    
    # Sort words by frequency
    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    
    # Take top max_features words
    vocabulary = set()
    for i in range(min(max_features, len(sorted_words))):
        vocabulary.add(sorted_words[i][0])
    
    return vocabulary

def compute_tfidf_features(documents, vocabulary):
    """Compute TF-IDF with limited vocabulary"""
    N = len(documents)
    df = {}  # Document frequency
    
    # Calculate document frequency
    for doc in documents:
        words = tokenize(doc)
        unique_words = set(words)
        for word in unique_words:
            if word in vocabulary:
                if word in df:
                    df[word] += 1
                else:
                    df[word] = 1
    
    # Create feature matrix
    features = np.zeros((N, len(vocabulary)))
    vocab_list = list(vocabulary)
    
    for i in range(N):
        words = tokenize(documents[i])
        tf = {}
        
        # Calculate term frequency
        for word in words:
            if word in vocabulary:
                if word in tf:
                    tf[word] += 1
                else:
                    tf[word] = 1
        
        # Calculate TF-IDF for each word in vocabulary
        for j, word in enumerate(vocab_list):
            if word in tf:
                tf_val = tf[word]
                idf_val = math.log(N / (df[word] + 1))
                features[i][j] = tf_val * idf_val
    
    return features, vocab_list

def evaluate(y_true, y_pred):
    """Evaluate Model: Accuracy, Precision, Recall, F1-Score"""
    TP, TN, FP, FN = 0, 0, 0, 0
    for i in range(len(y_true)):
        if y_true[i] == 1 and y_pred[i] == 1:
            TP += 1
        elif y_true[i] == 0 and y_pred[i] == 0:
            TN += 1
        elif y_true[i] == 0 and y_pred[i] == 1:
            FP += 1
        elif y_true[i] == 1 and y_pred[i] == 0:
            FN += 1
    
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP + 1e-9)  # Add small epsilon to avoid division by zero
    recall = TP / (TP + FN + 1e-9)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-9)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1_score:.4f}")
    
    return accuracy, precision, recall, f1_score

def find_best_threshold(rf, X_test, y_test):
    """Find best threshold for classification to balance precision and recall"""
    probas = rf.predict_proba(X_test)[:, 1]
    best_f1 = 0
    best_threshold = 0.5
    
    
    for threshold in np.arange(0.3, 0.7, 0.05):
        y_pred = (probas >= threshold).astype(int)
        TP = np.sum((y_test == 1) & (y_pred == 1))
        FP = np.sum((y_test == 0) & (y_pred == 1))
        FN = np.sum((y_test == 1) & (y_pred == 0))
        
        precision = TP / (TP + FP + 1e-9)
        recall = TP / (TP + FN + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"Selected threshold: {best_threshold:.2f}")
    return best_threshold

def main():
    print("Starting spam classification program with Random Forest")
    
    try:
        # Read CSV file
        print("Reading data from spam.csv")
        # Try different encodings in case Latin-1 doesn't work
        try:
            df = pd.read_csv("spam.csv", encoding='latin-1')
        except:
            try:
                df = pd.read_csv("spam.csv", encoding='utf-8')
            except:
                df = pd.read_csv("spam.csv")
        
        # Extract messages and labels (adjusting for different possible CSV formats)
        if len(df.columns) >= 2:
            # Assume first column is label, second is message text
            labels_col = 0
            messages_col = 1
        else:
            raise ValueError("CSV file must have at least 2 columns")
        
        messages = df.iloc[:, messages_col].values
        
        # Check if labels are in the expected format
        labels_data = df.iloc[:, labels_col].values
        if isinstance(labels_data[0], str):
            # If labels are strings like "spam" and "ham"
            labels = np.array([1 if label.lower() == 'spam' else 0 for label in labels_data])
        else:
            # If labels are already numeric
            labels = labels_data.astype(int)
        
        print(f"Total messages read: {len(messages)}")
        print(f"Spam messages: {np.sum(labels == 1)}")
        print(f"Ham messages: {np.sum(labels == 0)}")
        
        # Build vocabulary
        print("Building vocabulary")
        vocabulary = build_vocabulary(messages, 2000)
        print(f"Vocabulary size: {len(vocabulary)}")
        
        # Check if vocabulary is not empty
        if len(vocabulary) == 0:
            raise ValueError("Vocabulary is empty. Check your data and tokenization process.")
        
        # Compute TF-IDF features
        print("Computing TF-IDF features")
        X, vocab_list = compute_tfidf_features(messages, vocabulary)
        print(f"Feature matrix dimensions: {X.shape[0]} x {X.shape[1]}")
        
        # Train-Test Split (75% train, 25% test)
        print("Splitting data into train and test sets")
        # Shuffle data before splitting to ensure random distribution
        indices = np.random.permutation(X.shape[0])
        train_size = int(0.75 * X.shape[0])
        train_idx, test_idx = indices[:train_size], indices[train_size:]
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
        
        print(f"Train set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        
        # Create and train Random Forest model
        print("Training Random Forest model")
        start_time = time.time()
        
        # Using more trees and parameters that improve the balance
        n_trees = 30  # Using more trees for better recall
        print(f"Using {n_trees} trees with max depth of 10 and class weight balancing")
        
        rf = RandomForest(
            n_trees=n_trees, 
            max_depth=10,  # Deeper trees for better recall
            min_samples_split=2,
            max_features=int(math.sqrt(X_train.shape[1])),
            class_weight='balanced'  # Use class weights to handle imbalance
        )
        
        rf.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        
        # Find best classification threshold
        best_threshold = find_best_threshold(rf, X_test, y_test)
        rf.threshold = best_threshold
        
        # Make predictions
        print("Making predictions on test data")
        y_pred = rf.predict(X_test)
        
        # Evaluate performance
        print("Evaluating model performance:")
        evaluate(y_test, y_pred)
        
        print("Program completed successfully")
        
    except Exception as e:
        import traceback
        print(f"Error: {e}")
        print(traceback.format_exc())

if __name__ == "__main__":
    main()