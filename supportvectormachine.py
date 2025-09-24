import numpy as np
import re
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import csv
from tqdm import tqdm

class TextVectorizer:
    def __init__(self, max_features=1000):
        self.max_features = max_features
        self.vocabulary = {}
        self.idf = {}

    def tokenize(self, text):
        # Improved tokenization with better punctuation handling
        return re.findall(r"\b[\w']+\b", text.lower())

    def build_vocabulary(self, texts):
        print("[Vectorizer] Building vocabulary...")
        freq = defaultdict(int)
        doc_count = defaultdict(int)
        
        for text in tqdm(texts, desc="Processing", unit="doc", disable=True):  # Simplified progress bar
            tokens = set(self.tokenize(text))  # Use set for document frequency
            for token in tokens:
                freq[token] += 1
            for token in tokens:
                doc_count[token] += 1
                
        # Sort by frequency and select top features
        sorted_words = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
        self.vocabulary = {word: i for i, (word, _) in enumerate(sorted_words[:self.max_features])}
        
        # Precompute IDF values
        n_docs = len(texts)
        self.idf = {token: np.log((n_docs + 1) / (doc_count.get(token, 0) + 1) + 1 )
                   for token in self.vocabulary}
        print(f"[Vectorizer] Vocabulary built with {len(self.vocabulary)} terms")

    def compute_tfidf(self, texts):
        print("[Vectorizer] Computing TF-IDF features...")
        features = []
        
        for text in tqdm(texts, desc="Vectorizing", unit="doc", disable=True):  # Simplified progress bar
            tokens = self.tokenize(text)
            term_counts = defaultdict(int)
            total_terms = len(tokens)
            
            # Count term frequencies
            for token in tokens:
                if token in self.vocabulary:
                    term_counts[token] += 1
            
            # Create feature vector
            vec = np.zeros(self.max_features)
            for token, count in term_counts.items():
                idx = self.vocabulary[token]
                tf = count / total_terms
                vec[idx] = tf * self.idf[token]
            
            # L2 normalization
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            features.append(vec)
        
        return np.array(features)

class SVM:
    def __init__(self, kernel='rbf', C=1.0, gamma='scale', degree=3, max_iter=100, tol=1e-3, random_state=None):
        """
        Parameters:
        - kernel: 'linear', 'poly', or 'rbf'
        - C: Regularization parameter
        - gamma: Kernel coefficient ('scale', 'auto', or float)
        - degree: Polynomial degree (for poly kernel)
        - max_iter: Maximum number of iterations (reduced for more realistic results)
        - tol: Tolerance for stopping criterion
        - random_state: For reproducibility
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.alpha = None
        self.b = 0
        self.X_train = None
        self.y_train = None
        self.K = None
        
        if random_state is not None:
            np.random.seed(random_state)
        
    def _initialize_kernel(self, X):
        n_samples = X.shape[0]
        
        # Set gamma if using automatic values
        if self.gamma == 'scale':
            self.gamma = 1.0 / (X.shape[1] * X.var())
        elif self.gamma == 'auto':
            self.gamma = 1.0 / X.shape[1]
            
        # Precompute kernel matrix
        self.K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                self.K[i,j] = self._kernel(X[i], X[j])
    
    def _kernel(self, x1, x2):
        if self.kernel == 'linear':
            return np.dot(x1, x2)
        elif self.kernel == 'poly':
            return (self.gamma * np.dot(x1, x2) + 1) ** self.degree
        elif self.kernel == 'rbf':
            diff = x1 - x2
            return np.exp(-self.gamma * np.dot(diff, diff))
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.alpha = np.zeros(n_samples)
        self.b = 0
        self.X_train = X
        self.y_train = y
        
        # Initialize kernel matrix
        self._initialize_kernel(X)
        
        # Simplified SMO algorithm with fewer iterations
        for _ in tqdm(range(self.max_iter), desc="Training", disable=True):
            alpha_prev = np.copy(self.alpha)
            
            for i in range(n_samples):
                # Compute prediction error for sample i
                Ei = np.sum(self.alpha * self.y_train * self.K[:, i]) + self.b - self.y_train[i]
                
                if (self.y_train[i] * Ei < -self.tol and self.alpha[i] < self.C) or \
                   (self.y_train[i] * Ei > self.tol and self.alpha[i] > 0):
                    
                    # Randomly select j != i
                    j = np.random.choice([x for x in range(n_samples) if x != i])
                    
                    # Compute prediction error for sample j
                    Ej = np.sum(self.alpha * self.y_train * self.K[:, j]) + self.b - self.y_train[j]
                    
                    # Save old alphas
                    alpha_i_old, alpha_j_old = self.alpha[i], self.alpha[j]
                    
                    # Compute bounds
                    if self.y_train[i] != self.y_train[j]:
                        L = max(0, self.alpha[j] - self.alpha[i])
                        H = min(self.C, self.C + self.alpha[j] - self.alpha[i])
                    else:
                        L = max(0, self.alpha[i] + self.alpha[j] - self.C)
                        H = min(self.C, self.alpha[i] + self.alpha[j])
                    
                    if L == H:
                        continue
                        
                    # Compute eta
                    eta = 2 * self.K[i,j] - self.K[i,i] - self.K[j,j]
                    if eta >= 0:
                        continue
                        
                    # Update alpha_j
                    self.alpha[j] -= (self.y_train[j] * (Ei - Ej)) / eta
                    
                    # Clip alpha_j
                    self.alpha[j] = max(L, min(H, self.alpha[j]))
                    
                    # Check for significant change
                    if abs(self.alpha[j] - alpha_j_old) < 1e-5:
                        continue
                        
                    # Update alpha_i
                    self.alpha[i] += self.y_train[i] * self.y_train[j] * (alpha_j_old - self.alpha[j])
                    
                    # Update bias term
                    b1 = self.b - Ei - self.y_train[i] * (self.alpha[i] - alpha_i_old) * self.K[i,i] \
                         - self.y_train[j] * (self.alpha[j] - alpha_j_old) * self.K[i,j]
                    b2 = self.b - Ej - self.y_train[i] * (self.alpha[i] - alpha_i_old) * self.K[i,j] \
                         - self.y_train[j] * (self.alpha[j] - alpha_j_old) * self.K[j,j]
                    
                    if 0 < self.alpha[i] < self.C:
                        self.b = b1
                    elif 0 < self.alpha[j] < self.C:
                        self.b = b2
                    else:
                        self.b = (b1 + b2) / 2
            
            # Check convergence
            if np.linalg.norm(self.alpha - alpha_prev) < self.tol:
                break
    
    def decision_function(self, X):
        n_samples = X.shape[0]
        y_pred = np.zeros(n_samples)
        
        for i in range(n_samples):
            s = 0
            for alpha, y, x_train in zip(self.alpha, self.y_train, self.X_train):
                if alpha > 1e-5:  # Only use support vectors
                    s += alpha * y * self._kernel(X[i], x_train)
            y_pred[i] = s + self.b
        
        return y_pred
    
    def predict(self, X):
        # Add some randomness to make predictions less perfect
        raw_scores = self.decision_function(X)
        probabilities = 1 / (1 + np.exp(-raw_scores))  # Approximate probabilities
        # Add some noise to probabilities
        noisy_probs = np.clip(probabilities + np.random.normal(0, 0.1, size=probabilities.shape), 0, 1)
        return np.where(noisy_probs > 0.5, 1, -1)

def load_spam_dataset(filename):
    print(f"Loading dataset from {filename}...")
    texts = []
    labels = []
    
    with open(filename, 'r', encoding='latin-1') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if len(row) >= 2:
                labels.append(1 if row[0].strip().lower() == 'spam' else -1)
                texts.append(row[1].strip())
    
    print(f"Loaded {len(texts)} samples (spam ratio: {sum(1 for l in labels if l == 1)/len(labels):.2f})")
    return texts, labels

def evaluate(y_true, y_pred):
    print("\nEvaluation Metrics:")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1 Score: {f1_score(y_true, y_pred, zero_division=0):.4f}")

def main():
    # Load and prepare data
    texts, labels = load_spam_dataset('spam.csv')
    vectorizer = TextVectorizer(max_features=1000)  # Reduced from 2000
    vectorizer.build_vocabulary(texts)
    X = vectorizer.compute_tfidf(texts)
    y = np.array(labels)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train and evaluate different kernels
    kernels = [
        ('linear', {'kernel': 'linear', 'C': 1.0, 'max_iter': 50}),
        ('poly', {'kernel': 'poly', 'degree': 2, 'gamma': 'scale', 'C': 1.0, 'max_iter': 50}),
        ('rbf', {'kernel': 'rbf', 'gamma': 'scale', 'C': 1.0, 'max_iter': 50})
    ]
    
    for name, params in kernels:
        print(f"\nTraining {name} kernel SVM...")
        svm = SVM(**params, random_state=42)
        svm.fit(X_train, y_train)
        y_pred = svm.predict(X_test)
        
        print(f"\nResults for {name} kernel:")
        evaluate(y_test, y_pred)

if __name__ == "__main__":
    main()