# Dockerfile — containerizes the FastAPI product classifier service.
#
# This packages the app + its exact dependencies + the trained model files
# into a single, portable image that runs the same way on any machine —
# solving the "works on my machine" problem we hit earlier in this project
# (the scikit-learn 1.6.1 vs 1.9.0 version mismatch between the training
# notebook and the deployment environment).

# Start from a slim, official Python base image (smaller than the full
# Python image, faster to build/pull, fewer unnecessary packages).
FROM python:3.11.9-slim

# Set the working directory inside the container.
WORKDIR /app

# Copy only the requirements file first (not the whole app yet).
# This is a deliberate ordering trick: Docker caches each step, so as long
# as requirements.txt doesn't change, Docker reuses the cached
# "pip install" layer on rebuilds instead of reinstalling everything from
# scratch every time — much faster iteration during development.
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Now copy the rest of the app: main.py, the trained model, and the
# vectorizer.
COPY main.py .
COPY svm_prob_model.pkl .
COPY tfidf_vectorizer.pkl .

# Document which port the app listens on (informational — doesn't
# actually publish the port by itself, that happens at `docker run` time
# with -p, or is handled automatically by hosts like Render).
EXPOSE 8000

# The command that runs when the container starts.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
