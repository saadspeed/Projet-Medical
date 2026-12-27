
from sklearn.ensemble import RandomForestClassifier

from backend.app.ml.config import RANDOM_STATE
from backend.app.ml.training import train_model


def main():

    configurations = [
        (100, None),
        (100, 5),
        (100, 10),
        (200, 5),
        (200, 10),
        (200, None),
    ]

    for i, (n_estimators, max_depth) in enumerate(
        configurations, start=1
    ):

        print(f"\n===== Configuration RF_{i:02d} =====")

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        train_model(
            model=model,
            model_name=f"RandomForest_{i:02d}",
            author="Aymane",
        )


if __name__ == "__main__":
    main()
