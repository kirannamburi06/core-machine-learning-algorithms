import numpy as np

class LogisticRegression:

    def __init__(self, learning_rate=0.02, iterations=1000):

        self.learning_rate = learning_rate
        self.iterations = iterations

    def sigmoid(self, z):

        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.iterations):

            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)

            dw = (1 / n_samples) * np.dot(X.T, y_predicted - y)
            db = (1 / n_samples) * np.sum(y_predicted - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):

        linear_model = np.dot(X, self.weights) + self.bias
        y_probabilities = self.sigmoid(linear_model)

        predictions = []
        for p in y_probabilities:
            if p >= 0.5:
                predictions.append(1)
            else:
                predictions.append(0)

        return np.array(predictions)


from sklearn.datasets import load_breast_cancer

breast_cancer = load_breast_cancer()
X = breast_cancer.data
y = breast_cancer.target

from sklearn.model_selection import train_test_split, learning_curve

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

model = LogisticRegression(learning_rate=0.02, iterations=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(predictions, y_test)
print(f"Accuracy: {accuracy}")

print("Original labels: ")
print(y_test[:20])

print("Predicted labels: ")
print(predictions[:20])
