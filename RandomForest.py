from collections import Counter

import numpy as np

class Node:

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):

        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTree:

    def __init__(self, max_depth=5, n_features=None):

        self.max_depth = max_depth
        self.n_features = n_features
        self.root = None

    def fit(self, X, y):

        self.root = self.build_tree(X, y)

    def build_tree(self, X, y, depth=0):

        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        if n_samples == 0:
            return Node(value=0)

        if depth >= self.max_depth or n_labels == 1:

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
            right=right,
        )

    def gini(self, y):

        hist = np.bincount(y)
        probs = hist / len(y)

        return 1 - np.sum(probs ** 2)

    def information_gain(self, y, y_left, y_right):

        parent_gini = self.gini(y)
        n = len(y)

        n_left = len(y_left)
        n_right = len(y_right)

        if n_left == 0 or n_right == 0:
            return 0

        gini_left = self.gini(y_left)
        gini_right = self.gini(y_right)

        weighted_gini = (n_left / n) * gini_left + (n_right / n) * gini_right

        inf_gain = parent_gini - weighted_gini
        return inf_gain

    def best_split(self, X, y):

        best_feature = None
        best_threshold = None
        best_gain = -1

        n_samples, n_features = X.shape

        feature_indices = np.random.choice(
            n_features,
            self.n_features,
            replace=False
        )

        for feature_index in feature_indices:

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

        return  np.array(predictions)

    def traverse_tree(self, x, node):

        if node.value is not None:
            return node.value

        if x[node.feature] < node.threshold:
            return self.traverse_tree(x, node.left)

        return self.traverse_tree(x, node.right)


class RandomForest:

    def __init__(self, n_trees=10, max_depth=5, n_features=None):

        self.n_trees = n_trees
        self.max_depth = max_depth
        self.n_features = n_features
        self.trees = []

    def bootstrap_sample(self, X, y):

        n_samples = X.shape[0]

        indices = np.random.choice(
            n_samples,
            n_samples,
            replace=True
        )

        return X[indices], y[indices]

    def fit(self, X, y):

        self.trees = []

        for _ in range(self.n_trees):

            X_sample, y_sample = self.bootstrap_sample(X, y)

            model = DecisionTree(max_depth=self.max_depth, n_features=self.n_features)

            model.fit(X_sample, y_sample)

            self.trees.append(model)

    def most_common_label(self, y):

        count = Counter(y)

        return count.most_common(1)[0][0]

    def predict(self, X):

        tree_predictions = np.array(
            [tree.predict(X) for tree in self.trees]
        )

        tree_predictions = np.swapaxes(
            tree_predictions, 0, 1
        )

        predictions = np.array(
            [self.most_common_label(pred) for pred in tree_predictions]
        )

        return predictions


from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = iris.target

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

total_features = X.shape[1]
n_features = int(np.sqrt(total_features))

model = RandomForest(n_trees=10, max_depth=5, n_features=n_features)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(predictions, y_test)

print(f"Accuracy: {accuracy}")

print("Predicted Labels: ")
print(predictions)

print("Actual Labels: ")
print(y_test)