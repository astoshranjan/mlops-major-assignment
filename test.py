"""
test.py
-------
Loads the model serialised by train.py (`savedmodel.pth`), reconstructs the
identical 30% test split (same dataset + same random_state => same rows),
runs inference, and reports:

  * overall test accuracy
  * a per-class classification report (precision / recall / f1-score)
  * a confusion matrix saved as `confusion_matrix.png`

A headless matplotlib backend is used so this runs unchanged inside CI.
"""

import matplotlib
matplotlib.use("Agg")  # no display needed (works in GitHub Actions)

import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)

RANDOM_STATE = 42
TEST_SIZE = 0.30
MODEL_PATH = "savedmodel.pth"
CM_PATH = "confusion_matrix.png"


def main() -> None:
    # Recreate the exact same split used during training.
    faces = fetch_olivetti_faces()
    X, y = faces.data, faces.target
    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Load the trained model and run inference.
    clf = joblib.load(MODEL_PATH)
    y_pred = clf.predict(X_test)

    # 1. Overall accuracy.
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test samples : {X_test.shape[0]}")
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # 2. Per-class precision / recall / f1.
    print("\nPer-class classification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 3. Confusion matrix as an image artifact.
    fig, ax = plt.subplots(figsize=(11, 11))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        ax=ax,
        cmap="Oranges",
        colorbar=True,
        include_values=False,  # 40x40 grid: a clean heatmap reads better
    )
    ax.set_title("Confusion Matrix - DecisionTree on Olivetti Faces")
    plt.tight_layout()
    fig.savefig(CM_PATH, dpi=150)
    print(f"\nConfusion matrix saved to {CM_PATH}")


if __name__ == "__main__":
    main()
