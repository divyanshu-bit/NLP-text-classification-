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
</p>

<p align="center">
  A 6-week project to build a text classification system that automatically categorizes e-commerce product descriptions into 4 categories: Electronics, Household, Books, and Clothing & Accessories.
</p>

---

## Overview

This project implements a complete NLP pipeline for text classification, from exploratory data analysis to model deployment, using the [E-commerce Text Dataset](https://zenodo.org/records/3355823) from Zenodo. The project benchmarks classical ML models against deep learning and transformer-based approaches to evaluate whether added model complexity is justified for this dataset.

## Features

- Comprehensive exploratory data analysis (EDA)
- Text preprocessing pipeline (tokenization, stopwords, lemmatization)
- TF-IDF vs Count Vectorizer comparison
- Classical ML model benchmarking (Naive Bayes, Logistic Regression, SVM, Random Forest)
- Deep learning with word embeddings (Word2Vec + LSTM/CNN)
- Transformer fine-tuning (BERT)
- Week-by-week structured progression with full evaluation rigor (train/val/test splits, cross-validation, held-out test evaluation)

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
| **Week 5** | Transformers | BERT fine-tuning, benchmarked against classical ML and deep learning baselines |
| **Week 6** | Deployment | Model serving, final report, presentation |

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

- **Language:** Python 3.9+
- **Libraries:** pandas, numpy, scikit-learn, nltk, matplotlib, seaborn, gensim, tensorflow/keras, transformers (PyTorch)
- **Environment:** Jupyter Notebook (local), Kaggle Notebooks (GPU, for BERT fine-tuning)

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

**Key finding:** BERT achieved the best overall score, but only modestly ahead of the much cheaper SVM baseline (~0.5-1 point improvement) despite significantly higher training cost (GPU required, ~20 min fine-tuning vs. seconds for SVM on CPU). For this dataset — short, fairly distinctive product titles — a well-tuned classical model remains a strong, efficient choice; the added complexity of deep learning/transformer approaches provides only incremental gains.

## License

MIT