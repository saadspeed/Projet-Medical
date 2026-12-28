import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import confusion_matrix

from backend.app.ml.config import (
    TEST_PATH,
    TARGET_COLUMN,
    MLFLOW_TRACKING_URI,
)
from backend.app.ml.evaluation import evaluate_model


RUN_ID = "d484fc8cd96e42ff9b1d32dde95e765c"


def main():
    # 1. Connect to Databricks
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.MlflowClient()

    # 2. Load the selected model
    run = client.get_run(RUN_ID)

    outputs = getattr(run, "outputs", None)
    model_outputs = getattr(outputs, "model_outputs", [])

    if model_outputs:
        model_uri = f"models:/{model_outputs[0].model_id}"
    else:
        model_uri = f"runs:/{RUN_ID}/model"

    pipeline = mlflow.sklearn.load_model(model_uri)

    # 3. Load independent test data
    df = pd.read_csv(TEST_PATH)

    X_test = df.drop(columns=[TARGET_COLUMN])
    y_test = df[TARGET_COLUMN]

    # 4. Predictions
    y_pred = pipeline.predict(X_test)
    y_score = pipeline.predict_proba(X_test)[:, 1]

    # 5. Evaluation
    metrics = evaluate_model(y_test, y_pred, y_score)

    print("\n===== FINAL TEST RESULTS =====")
    print(f"Model URI: {model_uri}")
    print(f"Test size: {len(X_test)}")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # 6. Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion matrix:")
    print(cm)

    print(f"\nTrue negatives: {tn}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"True positives: {tp}")


if __name__ == "__main__":
    main()