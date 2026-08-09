<p align="center">
  <img src="https://via.placeholder.com/800x400/0d1117/58a6ff?text=NLP+Text+Classification" width="100%" />
</p>

<h1 align="center">NLP Text Classification Project</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=flat-square" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white" />
</p>

<p align="center">
  A 6-week project to build, evaluate, and deploy a text classification system that automatically categorizes e-commerce product descriptions into 4 categories: Electronics, Household, Books, and Clothing & Accessories.
</p>

<p align="center">
  <a href="https://nlp-text-classification-dble.onrender.com/docs"><b>Live API</b></a> ·
  <a href="#deployment">Deployment details</a> ·
  <a href="#mlops--production-practices">MLOps practices</a> ·
  <a href="#results">Results</a>
</p>

---

## Overview

This project implements a complete NLP pipeline, from exploratory data analysis to a deployed, production-facing API, using the [E-commerce Text Dataset](https://zenodo.org/records/3355823) from Zenodo. It benchmarks classical ML, deep learning, and transformer-based approaches, then makes a deliberate, evidence-based choice about which model to actually deploy — prioritizing real-world latency and resource cost, not just leaderboard accuracy. Beyond the model itself, the project also implements the operational practices a real deployment needs: experiment tracking, structured logging, monitoring, and a basic model drift check.

## Features

- Comprehensive exploratory data analysis (EDA)
- Text preprocessing pipeline (tokenization, stopwords, lemmatization)
- TF-IDF vs Count Vectorizer comparison
- Classical ML benchmarking (Naive Bayes, Logistic Regression, SVM, Random Forest)
- Deep learning with word embeddings (Word2Vec + LSTM/CNN)
- Transformer fine-tuning (BERT)
- **Deployed REST API (FastAPI) with a confidence-threshold business rule** — low-confidence predictions are flagged `Uncertain` rather than auto-assigned, to avoid mislabeling that could cost sales
- **Interactive Streamlit demo UI**, with a live Classifier tab and a Monitoring tab
- **Dockerfile** for containerized deployment
- **MLflow experiment tracking** across all 16+ real model runs from Weeks 3-6
- **Structured prediction logging** and a **model drift check** using real statistical tests
- Full evaluation rigor throughout: train/val/test splits, cross-validation, held-out test evaluation only at the end

## Dataset

This project uses the [E-commerce Text Dataset](https://zenodo.org/records/3355823) from Zenodo (50,425 rows, 4 categories; 27,802 rows after deduplication).

**To run this project:** download `ecommerceDataset.csv` from the link above and place it inside a `data/` folder in the project root.

## Project Structure

```
NLP-text-classification-/
├── notebooks/
│   ├── week1_eda.ipynb                          # Exploratory Data Analysis
│   ├── week2_preprocessing.ipynb                # Text cleaning & feature extraction
│   ├── week3_train and compare algorithms.ipynb # Classical ML model training & evaluation
│   ├── week4_embeddings_and_deep_learning.ipynb # Word2Vec + LSTM/CNN
│   └── week5_bert_finetuning.ipynb              # BERT fine-tuning
├── deployment/
│   ├── main.py                   # FastAPI service (predict / predict/batch / health) + logging
│   ├── app.py                    # Streamlit demo UI (Classifier tab + Monitoring tab)
│   ├── check_drift.py            # Model drift check against production logs
│   ├── Dockerfile                # Container definition for the FastAPI service
│   ├── .dockerignore
│   ├── .gitignore                # excludes logs/ and __pycache__/
│   ├── requirements.txt
│   ├── svm_prob_model.pkl        # Trained SVM (probability-enabled), the deployed model
│   ├── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
│   └── logs/                     # Generated at runtime - predictions.log (not committed)
├── experiment_tracking/
│   └── log_experiments.py        # Logs all real project results into MLflow
├── data/
│   └── ecommerceDataset.csv      # Dataset (not included - download separately)
└── README.md
```

## Week-by-Week Progress

| Week | Focus | Key Activities |
|---|---|---|
| **Week 1** | EDA | Data cleaning, class imbalance analysis, text length analysis, word frequency, N-grams, word clouds |
| **Week 2** | Preprocessing | Text cleaning, tokenization, stopword removal, TF-IDF vs Count Vectorizer comparison |
| **Week 3** | Classical ML Modeling | Naive Bayes, Logistic Regression, SVM, Random Forest — cross-validation, hyperparameter tuning, held-out test evaluation |
| **Week 4** | Deep Learning | Word2Vec embeddings, LSTM & CNN architectures, dropout/regularization tuning |
| **Week 5** | Transformers | BERT fine-tuning, benchmarked on accuracy, latency, and model size |
| **Week 6** | Deployment & MLOps | FastAPI REST API, Streamlit demo, Docker, MLflow tracking, structured logging, monitoring, model drift detection, live hosting on Render |

## Quick Start

```bash
# Clone the repository
git clone https://github.com/divyanshu-bit/NLP-text-classification-.git
cd NLP-text-classification-

# Install dependencies
pip install -r requirements.txt

# Download dataset
# Place ecommerceDataset.csv in data/ folder

# Run Jupyter notebooks in order
jupyter notebook notebooks/week1_eda.ipynb
```

## Tech Stack

- **Language:** Python 3.9+ (deployment pinned to 3.11.9 for dependency compatibility)
- **Modeling:** pandas, numpy, scikit-learn, nltk, gensim, tensorflow/keras, transformers (PyTorch)
- **Deployment & MLOps:** FastAPI, Uvicorn, Streamlit, Docker, MLflow
- **Environment:** Jupyter Notebook (local), Kaggle Notebooks (GPU, for BERT fine-tuning), Render (API hosting)

## Results

Held-out test set performance (or validation, where noted) across all models evaluated:

| Model | Test Accuracy | Test Macro F1 |
|---|---|---|
| Naive Bayes | 0.93* | 0.93* |
| Logistic Regression | 0.94* | 0.94* |
| SVM (Linear) | 0.96 | 0.96 |
| LSTM | 0.95 | 0.95 |
| CNN | 0.95 | 0.95 |
| **BERT (fine-tuned)** | **0.9616** | **0.9614** |

*\*Validation set score; not evaluated on held-out test set.*

**Key finding:** BERT achieved the best overall score, but only modestly ahead of the much cheaper SVM baseline (~0.5-1 point improvement) despite significantly higher training cost. For this dataset — short, fairly distinctive product titles — a well-tuned classical model remains a strong, efficient choice.

## Deployment

Rather than simply deploying the highest-scoring model, this project measured **accuracy, latency, and model size together** and made a deliberate production choice:

| Metric | SVM | BERT | Difference |
|---|---|---|---|
| Model size | 0.33 MB | 418.36 MB | ~1,268× larger |
| CPU inference latency | 0.198 ms | 120.745 ms | ~610× slower |
| Test Accuracy | 0.96 | 0.9616 | +0.0016 |

**BERT's accuracy edge (~6-7 extra correct predictions out of 4,171 test rows) does not justify 1,268× the size and 610× the latency for a real-time API.** SVM was deployed as the production model.

**Live API:** [`https://nlp-text-classification-dble.onrender.com`](https://nlp-text-classification-dble.onrender.com) ([interactive docs](https://nlp-text-classification-dble.onrender.com/docs))

> Note: hosted on Render's free tier, which spins down after ~15 minutes of inactivity. The first request after idle time may take 30–60 seconds to respond while the service wakes up.

**Endpoints:**
- `POST /predict` — single product description → predicted category + confidence
- `POST /predict/batch` — multiple descriptions in one request
- `GET /health` — service health check

**Business rule — confidence threshold:** predictions below 50% confidence are returned as `"Uncertain"` rather than being auto-assigned, directly reflecting the project's guiding principle: *a wrong automated label can cost sales, so the system should decline to guess rather than guess wrong.*

**Demo UI:** a Streamlit app (`deployment/app.py`) provides a visual interface with two tabs — a Classifier tab calling the live API, and a Monitoring tab (see below). Run locally with:
```bash
cd deployment
pip install -r requirements.txt streamlit requests pandas
streamlit run app.py
```

**Containerization:** a `Dockerfile` is included for the FastAPI service, packaging the exact model + dependency versions together to avoid environment mismatches between training and serving.

## MLOps & Production Practices

Beyond building and deploying a model, this project implements several practices used in real production ML systems, scoped appropriately for a project of this size.

### Experiment Tracking (MLflow)

Every model result documented across Weeks 3-6 (4 classical models, 7 LSTM/CNN versions, 3 BERT fine-tuning attempts, plus the final SVM-vs-BERT deployment comparison) is logged as a real MLflow run with its parameters and metrics attached — not simulated data, the project's actual results.

```bash
cd experiment_tracking
pip install mlflow
python log_experiments.py
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://127.0.0.1:5000
```

### Structured Logging

`main.py` logs every prediction (input text, predicted category, confidence, full probability breakdown, timestamp) to `deployment/logs/predictions.log` as one JSON object per line — separate from Uvicorn's own request logs, and the data source for both the Monitoring tab and the drift check below. The log file is excluded from version control (`.gitignore`) since it's generated output, not source code.

### Monitoring

The Streamlit app's **Monitoring** tab reads `predictions.log` and shows total prediction volume, average confidence, the rate of `Uncertain` predictions, a category breakdown, and confidence over time.

> Known limitation: this only shows predictions made against a **locally-running** `main.py`, since Render's free tier doesn't persist logs back to this machine. A real production setup would use a hosted logging/metrics backend rather than a local file.

### Model Drift Detection

`deployment/check_drift.py` runs three checks against production logs, comparing them to the original training data:

1. **Vocabulary drift** — what percentage of incoming words the trained TF-IDF vectorizer has never seen.
2. **Confidence drift** — whether average prediction confidence is dropping below a reference floor.
3. **Category distribution drift** — a chi-square goodness-of-fit test comparing the mix of predicted categories against the original training class balance (Household ~38%, Books ~22.5%, Clothing ~20.4%, Electronics ~19.1%).

```bash
cd deployment
python check_drift.py
```

> Honest scope note: real drift detection needs weeks or months of live traffic to be conclusive. With a small number of logged predictions, these results are illustrative rather than definitive — the script is built to be re-run periodically as real production data accumulates, and states this limitation directly in its own output.

## License

MIT