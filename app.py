"""
app.py
------
Flask web application that serves an upload page. A user uploads a face
image; the app preprocesses it to match the Olivetti format (grayscale,
64x64, pixel values scaled to [0, 1], flattened to 4096 features) and uses
the trained DecisionTreeClassifier to predict the person class (0-39).
"""

import io

import joblib
import numpy as np
from flask import Flask, render_template, request
from PIL import Image

MODEL_PATH = "savedmodel.pth"
IMG_SIZE = 64  # Olivetti faces are 64x64

app = Flask(__name__)
model = joblib.load(MODEL_PATH)  # loaded once at startup


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Convert raw uploaded bytes into a (1, 4096) feature vector."""
    img = Image.open(io.BytesIO(image_bytes)).convert("L")       # grayscale
    img = img.resize((IMG_SIZE, IMG_SIZE))                        # 64x64
    arr = np.asarray(img, dtype=np.float32) / 255.0              # scale to [0,1]
    return arr.reshape(1, -1)                                     # (1, 4096)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            error = "Choose an image file before predicting."
        else:
            try:
                features = preprocess(file.read())
                prediction = int(model.predict(features)[0])
            except Exception:  # noqa: BLE001
                error = "That file could not be read as an image."
    return render_template("index.html", prediction=prediction, error=error)


@app.route("/health")
def health():
    return {"status": "ok"}, 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
