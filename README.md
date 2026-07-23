<p align="center">
  <img src="https://via.placeholder.com/800x400/0d1117/58a6ff?text=NLP+Text+Classification" width="100%" />
</p>

<h1 align="center">NLP Text Classification Project</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas" />
</p>

<p align="center">
  A 6-week project to build a text classification system that automatically categorizes e-commerce product descriptions into 4 categories: Electronics, Household, Books, and Clothing & Accessories.
</p>

---

## Overview

This project implements a complete NLP pipeline for text classification, from exploratory data analysis to model deployment, using the [E-commerce Text Dataset](https://zenodo.org/records/3355823) from Zenodo.

## Features

-  Comprehensive exploratory data analysis (EDA)
-  Text preprocessing pipeline (tokenization, stopwords, lemmatization)
-  TF-IDF vs Count Vectorizer comparison
-  Multiple ML model evaluation
-  Week-by-week structured progression

## Dataset

This project uses the [E-commerce Text Dataset](https://zenodo.org/records/3355823) from Zenodo (50,425 rows, 4 categories).

**To run this project:** download `ecommerceDataset.csv` from the link above and place it inside a `data/` folder in the project root.

## Project Structure

```
NLP-text-classification-/
├── notebooks/
│   ├── week1_eda.ipynb           # Exploratory Data Analysis
│   ├── week2_preprocessing.ipynb # Text cleaning & feature extraction
│   └── week3_modeling.ipynb      # Model training & evaluation
├── data/
│   └── ecommerceDataset.csv      # Dataset (not included - download separately)
└── README.md
```

## Week-by-Week Progress

| Week | Focus | Key Activities |
|---|---|---|
| **Week 1** | EDA | Data cleaning, class imbalance analysis, text length analysis, word frequency, N-grams, word clouds |
| **Week 2** | Preprocessing | Text cleaning, tokenization, stopword removal, TF-IDF vs Count Vectorizer comparison |
| **Week 3** | Modeling | Model training, hyperparameter tuning, evaluation metrics |
| **Week 4** | Optimization | Feature engineering, ensemble methods |
| **Week 5** | Deployment | Model serialization, API endpoint |
| **Week 6** | Documentation | Final report, presentation |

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
- **Libraries:** pandas, numpy, scikit-learn, nltk, matplotlib, seaborn
- **Environment:** Jupyter Notebook

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD |
| SVM | TBD | TBD | TBD | TBD |

*Results will be updated as the project progresses.*

## License

MIT
