import numpy as np

X = np.array([
    [0],
    [1],
    [2],
    [1],
    [0],
    [1],
    [2],
    [2],
    [1],
    [0]
])

lengths = [len(X)]

from hmmlearn import hmm

model = hmm.MultinomialHMM(
    n_components=2,
    n_iter=100,
    random_state=42
)

model.fit(X, lengths)

predictions = model.predict(X)

print("Hidden states: ")
print(predictions)

print("Transition matrix: ")
print(model.transmat_)

print("Emission Probabilities: ")
print(model.emissionprob_)

print("Initial Probabilities: ")
print(model.startprob_)

print("Log likelihood: ")
print(model.score(X))