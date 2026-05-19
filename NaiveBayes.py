import numpy as np

class NaiveBayes:

    def fit(self, X, y):

        self.mean = {}
        self.var = {}
        self.priors = {}

        self.classes = np.unique(y)

        for c in self.classes:

            X_c = X[y == c]

            self.mean[c] = np.mean(X_c, axis=0)
            self.var[c] = np.var(X_c, axis=0)
            self.priors[c] = len(X_c) / len(X)

    def gaussian_pdf(self, class_idx, x):

        mean = self.mean[class_idx]
        var = self.var[class_idx] + 1e-9

        numerator = np.exp(
            -((x - mean) ** 2) / (2 * var)
        )

        denominator = np.sqrt(2 * np.pi * var)

        return numerator / denominator

    def predict(self, X):

        predictions = []

        for x in X:

            posteriors = []

            for c in self.classes:

                prior = np.log(self.priors[c])
                conditional = np.sum(np.log(self.gaussian_pdf(c, x)))

                posterior = prior + conditional
                posteriors.append(posterior)

            highest_class = self.classes[np.argmax(posteriors)]
            predictions.append(highest_class)

        return np.array(predictions)


from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = iris.target

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

model = NaiveBayes()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(predictions, y_test)
print(f"Accuracy: {accuracy}")

