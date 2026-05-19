import numpy as np

class DecisionStump:

    def __init__(self):

        self.polarity = 1
        self.threshold = None
        self.feature_index = None
        self.alpha = None

class Adaboost:

    def __init__(self, n_clf=10):

        self.n_clf = n_clf

    def fit(self, X, y):

        n_samples, n_features = X.shape

        weights = np.full(n_samples, 1 / n_samples)

        self.clfs = []
        y_ = np.where(y == 0, -1, 1)

        for _ in range(self.n_clf):

            clf = DecisionStump()
            min_error = float('inf')

            for feature_index in range(n_features):

                feature_values = X[:, feature_index]
                thresholds = np.unique(feature_values)

                for threshold in thresholds:

                    polarity = 1
                    predictions = np.ones(n_samples)

                    predictions[feature_values < threshold] = -1

                    misclassified = weights[y_ != predictions]

                    error = np.sum(misclassified)

                    if error > 0.5:
                        error = 1 - error
                        polarity = -1

                    if error < min_error:
                        min_error = error
                        clf.polarity = polarity
                        clf.threshold = threshold
                        clf.feature_index = feature_index

            clf.alpha = 0.5 * np.log((1.0 - min_error) / (min_error + 1e-10))

            feature_values = X[:, clf.feature_index]

            predictions = np.ones(n_samples)

            if clf.polarity == 1:
                predictions[feature_values < clf.threshold] = -1

            else:
                predictions[feature_values > clf.threshold] = -1

            weights *= np.exp(-clf.alpha * y_ * predictions)

            weights /= np.sum(weights)

            self.clfs.append(clf)

    def predict(self, X):

        clf_predictions = []
        n_samples = X.shape[0]

        for clf in self.clfs:

            predictions = np.ones(n_samples)
            feature_values = X[:, clf.feature_index]

            if clf.polarity == 1:
                predictions[feature_values < clf.threshold] = -1

            else:
                predictions[feature_values > clf.threshold] = -1

            clf_predictions.append(clf.alpha * predictions)

        y_pred = np.sum(clf_predictions, axis=0)

        y_pred = np.sign(y_pred)

        return np.where(y_pred == -1, 0, 1)


from sklearn.datasets import load_breast_cancer

breast_cancer = load_breast_cancer()
X = breast_cancer.data
y = breast_cancer.target

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

model = Adaboost(n_clf=10)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(predictions, y_test)

print(f"Accuracy: {accuracy}")

print("Predicted values: ")
print(predictions)

print("Actual values: ")
print(y_test)
