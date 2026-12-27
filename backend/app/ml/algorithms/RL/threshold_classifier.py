
import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted


class ThresholdClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, estimator, threshold=0.5):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        self.classes_ = self.estimator_.classes_

        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("Expected binary classes 0 and 1")

        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid threshold")

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        probabilities = self.predict_proba(X)[:, 1]

        return (probabilities >= self.threshold).astype(int)
