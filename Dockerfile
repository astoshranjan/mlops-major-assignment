FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (better layer caching).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source.
COPY . .

# Train the model at build time so the image ships with savedmodel.pth
# and is fully self-contained. (Requires network access during build to
# fetch the Olivetti dataset.)
RUN python train.py

EXPOSE 5000

# Serve the Flask app with a production WSGI server.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app:app"]
