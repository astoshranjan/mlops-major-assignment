"""
train.py
--------
Loads the Olivetti faces dataset, splits it 70/30 (train/test),
trains a scikit-learn DecisionTreeClassifier on the training set,
and serialises the fitted model to disk as `savedmodel.pth` using joblib.

The split uses a fixed random_state so that test.py can deterministically
reconstruct the exact same held-out test set without it being saved
separately.
"""

import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.30
MODEL_PATH = "savedmodel.pth"


def main() -> None:
    # 1. Load the dataset.
    #    .data   -> (400, 4096) float32 features in [0, 1]
    #    .target -> (400,) integer labels in [0, 39] (one per person)
    faces = fetch_olivetti_faces()
    X, y = faces.data, faces.target
    print(f"Dataset loaded: X={X.shape}, y={y.shape}, classes={len(set(y))}")

    # 2. 70% train / 30% test. Stratify keeps all 40 people balanced
    #    (7 train + 3 test images each).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")

    # 3. Train the Decision Tree.
    clf = DecisionTreeClassifier(random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)
    print("DecisionTreeClassifier trained.")

    # 4. Persist the fitted model. (.pth is just the requested filename;
    #    the payload is a joblib pickle, not a torch checkpoint.)
    joblib.dump(clf, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
