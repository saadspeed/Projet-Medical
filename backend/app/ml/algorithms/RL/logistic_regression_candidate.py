from sklearn.linear_model import LogisticRegression

from backend.app.ml.config import RANDOM_STATE
from backend.app.ml.training import train_model
from backend.app.ml.algorithms.RL.threshold_classifier import (
    ThresholdClassifier,
)


def main():
    estimator = LogisticRegression(
        C=1.0,
        penalty="l1",
        solver="liblinear",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    model = ThresholdClassifier(
        estimator=estimator,
        threshold=0.45,
    )

    train_model(
        model=model,
        model_name="LogisticRegression-Candidate",
        author="Saad",
    )


if __name__ == "__main__":
    main()
