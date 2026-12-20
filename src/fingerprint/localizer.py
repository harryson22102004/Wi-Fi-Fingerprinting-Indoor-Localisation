"""RSSI fingerprint matching using inverse-distance weighted k-NN."""
from math import sqrt

def euclidean(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("fingerprints must have equal non-zero dimensions")
    return sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))

class FingerprintLocalizer:
    def __init__(self, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self.samples = []

    def fit(self, fingerprints, locations):
        if len(fingerprints) != len(locations) or not fingerprints:
            raise ValueError("provide equally sized non-empty training data")
        dims = len(fingerprints[0])
        if dims == 0 or any(len(row) != dims for row in fingerprints):
            raise ValueError("all fingerprints must have equal dimensions")
        self.samples = [(tuple(map(float, row)), tuple(loc))
                        for row, loc in zip(fingerprints, locations)]
        return self

    def predict_one(self, query):
        if not self.samples:
            raise RuntimeError("call fit before predict")
        ranked = sorted((euclidean(tuple(query), row), loc)
                        for row, loc in self.samples)[:self.k]
        weights = {}
        for distance, location in ranked:
            weights[location] = weights.get(location, 0.0) + 1.0 / max(distance, 1e-9)
        return max(weights, key=weights.get)

    def predict(self, queries):
        return [self.predict_one(q) for q in queries]

def mean_localisation_error(predicted, actual):
    if len(predicted) != len(actual) or not predicted:
        raise ValueError("provide equally sized non-empty locations")
    return sum(euclidean(p, a) for p, a in zip(predicted, actual)) / len(actual)
