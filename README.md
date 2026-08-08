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
</p>

<p align="center">
  A 6-week project to build, evaluate, and deploy a text classification system that automatically categorizes e-commerce product descriptions into 4 categories: Electronics, Household, Books, and Clothing & Accessories.
</p>

<p align="center">
  <a href="https://nlp-text-classification-dble.onrender.com/docs"><b>Live API</b></a> ·
  <a href="#deployment">Deployment details</a> ·
  <a href="#results">Results</a>
</p>

---

## Overview

This project implements a complete NLP pipeline, from exploratory data analysis to a deployed, production-facing API, using the [E-commerce Text Dataset](https://zenodo.org/records/3355823) from Zenodo. It benchmarks classical ML, deep learning, and transformer-based approaches, then makes a deliberate, evidence-based choice about which model to actually deploy — prioritizing real-world latency and resource cost, not just leaderboard accuracy.

## Features

- Comprehensive exploratory data analysis (EDA)
- Text preprocessing pipeline (tokenization, stopwords, lemmatization)
- TF-IDF vs Count Vectorizer comparison
- Classical ML benchmarking (Naive Bayes, Logistic Regression, SVM, Random Forest)
- Deep learning with word embeddings (Word2Vec + LSTM/CNN)
- Transformer fine-tuning (BERT)
- **Deployed REST API (FastAPI) with a confidence-threshold business rule** — low-confidence predictions are flagged `Uncertain` rather than auto-assigned, to avoid mislabeling that could cost sales
- **Interactive Streamlit demo UI** calling the live API
- **Dockerfile** for containerized deployment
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
│   ├── main.py                   # FastAPI service (predict / predict/batch / health)
│   ├── app.py                    # Streamlit demo UI (calls the live API)
│   ├── Dockerfile                # Container definition for the FastAPI service
│   ├── .dockerignore
│   ├── requirements.txt
│   ├── svm_prob_model.pkl        # Trained SVM (probability-enabled), the deployed model
│   └── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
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
| **Week 6** | Deployment | FastAPI REST API, Streamlit demo, Docker, model versioning, live hosting on Render |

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
- **Deployment:** FastAPI, Uvicorn, Streamlit, Docker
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

**Demo UI:** a Streamlit app (`deployment/app.py`) provides a visual interface on top of the live API, with example buttons and a live probability chart for each prediction. Run locally with:
```bash
cd deployment
pip install -r requirements.txt streamlit requests
streamlit run app.py
```

**Containerization:** a `Dockerfile` is included for the FastAPI service, packaging the exact model + dependency versions together to avoid environment mismatches between training and serving.

## License

MIT