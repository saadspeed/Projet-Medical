from sklearn.linear_model import LogisticRegression

from backend.app.ml.config import RANDOM_STATE
from backend.app.ml.training import train_model


def main():
    model = LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000,
    )

    train_model(
        model=model,
        model_name="LogisticRegression",
        author="Saad",
    )


if __name__ == "__main__":
    main()