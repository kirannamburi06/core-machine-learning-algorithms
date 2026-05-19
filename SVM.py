import numpy as np

class SVM:

    def __init__(self, learning_rate=0.01, lambda_param=0.01, iterations=1000):

        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.iterations = iterations

    def fit(self, X, y):

        n_samples, n_features = X.shape
        y_ = np.where(y <= 0, -1, 1)

        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.iterations):

            for i, x_i in enumerate(X):

                condition = y_[i] * (np.dot(x_i, self.weights) - self.bias) >= 1

                if condition:
                    dw = 2 * self.lambda_param * self.weights
                    self.weights -= self.learning_rate * dw
                else:
                    dw = 2 * self.lambda_param * self.weights - x_i * y_[i]
                    db = y_[i]

                    self.weights -= self.learning_rate * dw
                    self.bias -= self.learning_rate * db

    def predict(self, X):

        linear_output = np.dot(X, self.weights) - self.bias

        predictions = np.sign(linear_output)

        return np.where(predictions == -1, 0, 1)

from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

X = data.data
y = data.target

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

mean = np.mean(X_train, axis=0)
std = np.std(X_test, axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

model = SVM(
    learning_rate=0.001,
    lambda_param=0.01,
    iterations=1000
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = np.sum(predictions == y_test) / len(y_test)

print("Accuracy:", accuracy)

print("\nPredicted Values:")
print(predictions[:20])

print("\nActual Values:")
print(y_test[:20])
