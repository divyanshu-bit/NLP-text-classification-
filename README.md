# NLP Text Classification Project

A 6-week project to build a text classification system that automatically categorizes e-commerce product descriptions into 4 categories: Electronics, Household, Books, and Clothing & Accessories.

## Dataset

This project uses the [E-commerce Text Dataset](https://zenodo.org/records/3355823) from Zenodo (50,425 rows, 4 categories).

**To run this project:** download `ecommerceDataset.csv` from the link above and place it inside a `data/` folder in the project root.

## Project Structure
notebooks/
├── week1_eda.ipynb              # Exploratory Data Analysis
├── week2_preprocessing.ipynb    # Text cleaning & feature extraction

## Week-by-Week Progress

- **Week 1 — EDA:** Data cleaning (removed duplicates/nulls), class imbalance analysis, text length analysis, word frequency, N-grams, word clouds.
- **Week 2 — Preprocessing:** Text cleaning, tokenization, stopword removal, TF-IDF vs Count Vectorizer comparison.

*(More weeks added as project progresses)*