from collections import Counter

import numpy as np

class Node:
    def __init__(self,
                 feature=None,
                 threshold=None,
                 left=None,
                 right=None,
                 value=None):

        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

class DecisionTree:

    def __init__(self, max_depth=5):

        self.max_depth = max_depth
        self.root = None

    def fit(self, X, y):

        self.root = self.build_tree(X, y)

    def build_tree(self, X, y, depth=0):

        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        if depth >= self.max_depth or n_samples == 0 or n_labels == 1:
            leaf_value = self.most_common_label(y)
            return Node(value=leaf_value)

        best_feature, best_threshold = self.best_split(X, y)

        left_indices = X[:, best_feature] < best_threshold
        right_indices = X[:, best_feature] >= best_threshold

        left = self.build_tree(X[left_indices], y[left_indices], depth + 1)
        right = self.build_tree(X[right_indices], y[right_indices], depth + 1)

        return Node(
            feature=best_feature,
            threshold=best_threshold,
            left=left,
            right=right
        )

    def entropy(self, y):

        hist = np.bincount(y)

        probs = hist / len(y)

        entropy = 0
        for p in probs:
            if p > 0:
                entropy -= p * np.log2(p)

        return entropy

    def information_gain(self, y, left_y, right_y):

        parent_entropy = self.entropy(y)

        n = len(y)
        n_left = len(left_y)
        n_right = len(right_y)

        if n_left == 0 or n_right == 0:
            return 0

        left_entropy = self.entropy(left_y)
        right_entropy = self.entropy(right_y)

        weighted_entropy = (n_left / n) * left_entropy + (n_right / n) * right_entropy

        inf_gain = parent_entropy - weighted_entropy
        return inf_gain

    def best_split(self, X, y):

        n_samples, n_features = X.shape

        best_gain = -1
        best_feature = None
        best_threshold = None

        for feature_index in range(n_features):

            feature_values = X[:, feature_index]
            thresholds = np.unique(feature_values)

            for threshold in thresholds:

                left_indices = feature_values < threshold
                right_indices = feature_values >= threshold

                left_y = y[left_indices]
                right_y = y[right_indices]

                inf_gain = self.information_gain(y, left_y, right_y)

                if inf_gain > best_gain:
                    best_gain = inf_gain
                    best_feature = feature_index
                    best_threshold = threshold

        return best_feature, best_threshold

    def most_common_label(self, y):

        count = Counter(y)

        return count.most_common(1)[0][0]

    def predict(self, X):

        predictions = [self.traverse_tree(x, self.root) for x in X]

        return np.array(predictions)

    def traverse_tree(self, x, node):

        if node.value is not None:
            return node.value

        if x[node.feature] < node.threshold:
            return self.traverse_tree(x, node.left)

        return self.traverse_tree(x, node.right)


from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = iris.target

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

model = DecisionTree(max_depth=5)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(predictions, y_test)
print(f"Accuracy: {accuracy}")