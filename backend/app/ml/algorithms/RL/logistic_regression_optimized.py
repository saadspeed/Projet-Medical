
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from backend.app.ml.config import (
    TRAIN_PATH,
    TARGET_COLUMN,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    CV_FOLDS,
    PRIMARY_METRIC,
)

from backend.app.ml.training import train_model


def main():

    # 1. Load training data
    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # 2. Load preprocessing template
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # 3. Create pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
        )),
    ])

    # 4. Define hyperparameter grid
    param_grid = {
        "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "model__penalty": ["l1", "l2"],
        "model__solver": ["liblinear"],
        "model__class_weight": [None, "balanced"],
    }

    # 5. Configure cross-validation
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # 6. Hyperparameter optimization
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=PRIMARY_METRIC,
        cv=cv,
        n_jobs=-1,
        verbose=2,
        refit=True,
        error_score="raise",
    )

    grid_search.fit(X, y)

    # 7. Display best configuration
    print("\nBest hyperparameters:")

    for name, value in grid_search.best_params_.items():
        print(f"{name}: {value}")

    print(
        f"\nBest CV ROC-AUC: "
        f"{grid_search.best_score_:.4f}"
    )

    # 8. Extract optimized estimator
    best_model = grid_search.best_estimator_.named_steps["model"]

    # 9. Train and log with shared pipeline
    train_model(
        model=best_model,
        model_name="LogisticRegression-Optimized",
        author="Saad",
    )


if __name__ == "__main__":
    main()
