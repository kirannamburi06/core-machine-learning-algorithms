def euclidean_dist(x1, x2):
    distance = np.sqrt(np.sum((x1 - x2) ** 2))
    return distance

class KNN:
    def __init__(self, k):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X_test):
        predictions = []

        for test in X_test:
            distances = []

            for i in range(len(self.X_train)):
                dist = euclidean_dist(test, self.X_train[i])
                distances.append((dist, self.y_train[i]))

            distances.sort(key=lambda x:x[0])
            neighbours = distances[:self.k]
            labels = [label for _, label in neighbours]

            pred = max(set(labels), key=labels.count)
            predictions.append(pred)

        return predictions

# Load the dataset
from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = iris.target

# Split the dataset
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.2)

# Scale the features
import numpy as np

mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

accuracies = []

from sklearn.metrics import accuracy_score

for k in range(1, 21):
    model = KNN(k)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(predictions, y_test)
    accuracies.append((k, accuracy))

    print(f"K = {k}, accuracy = {accuracy}")

optimal_k = max(accuracies, key=lambda x:x[1])
print(f"Optimal K value: {optimal_k[0]} with accuracy: {optimal_k[1]}")