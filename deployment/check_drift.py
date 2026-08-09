"""
Lightweight model drift check.

Model drift means: over time, the real-world data a model sees starts
looking different from the data it was trained on, which can quietly
degrade accuracy even though nothing about the model itself changed.

Honest scope note: real drift detection in industry typically needs
weeks or months of live traffic to say anything meaningful. This project
has only run for a few weeks and has a small number of logged
predictions, so this script is a genuine, working, but intentionally
simplified version of the concept - built to actually run on this
project's real data, not a mocked-up demo. It checks three concrete,
measurable things rather than trying to simulate long-term drift:

  1. Vocabulary drift - are incoming product descriptions using words
     the model's TF-IDF vectorizer has never seen before, at a
     meaningfully higher rate than expected?
  2. Confidence drift - is the model's average confidence on incoming
     text noticeably lower than what it achieved on the original
     validation set (95.64%, per PROJECT_TRACKER.md, Week 5's BERT
     validation run, used here as the most recent reference point)?
  3. Category-distribution drift - are the categories being predicted
     in roughly the same proportions as the original training data's
     class balance (Household ~38%, Books ~22.5%, Clothing ~20.4%,
     Electronics ~19.1%, from Week 1's EDA), or has that shifted?

Run with:
    python check_drift.py
"""

import json
import os
import re

import joblib
from scipy.stats import chisquare

LOG_PATH = os.path.join("logs", "predictions.log")
VECTORIZER_PATH = "tfidf_vectorizer.pkl"

# Reference points pulled directly from this project's own documented
# results (see PROJECT_TRACKER.md) - not invented numbers.
TRAINING_CLASS_DISTRIBUTION = {
    "Household": 0.38,
    "Books": 0.225,
    "Clothing & Accessories": 0.204,
    "Electronics": 0.191,
}
REFERENCE_AVG_CONFIDENCE = 0.85  # a conservative, round reference point below
                                  # the model's actual validation accuracy,
                                  # used only to flag a clear, meaningful drop
MIN_SAMPLES_FOR_CHECK = 20        # below this, results aren't meaningful yet


def load_logs():
    if not os.path.exists(LOG_PATH):
        return []
    records = []
    with open(LOG_PATH, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def tokenize_simple(text):
    """Same basic idea as the project's Week 2 cleaning: lowercase, strip
    to words only. Not the full pipeline - just enough to compare against
    the vectorizer's vocabulary honestly."""
    return re.findall(r"[a-z]+", text.lower())


def check_vocabulary_drift(records, vocabulary):
    all_tokens = []
    for r in records:
        all_tokens.extend(tokenize_simple(r["input_text"]))

    if not all_tokens:
        return None

    oov_count = sum(1 for tok in all_tokens if tok not in vocabulary)
    oov_rate = oov_count / len(all_tokens)
    return oov_rate


def check_confidence_drift(records):
    confidences = [r["confidence"] for r in records]
    return sum(confidences) / len(confidences)


def check_category_distribution_drift(records):
    observed_counts = {}
    for r in records:
        cat = r["predicted_category"]
        if cat == "Uncertain":
            continue  # Uncertain isn't one of the 4 real categories
        observed_counts[cat] = observed_counts.get(cat, 0) + 1

    total = sum(observed_counts.values())
    if total < MIN_SAMPLES_FOR_CHECK:
        return None, total

    categories = list(TRAINING_CLASS_DISTRIBUTION.keys())
    observed = [observed_counts.get(cat, 0) for cat in categories]
    expected = [TRAINING_CLASS_DISTRIBUTION[cat] * total for cat in categories]

    chi2_stat, p_value = chisquare(f_obs=observed, f_exp=expected)
    return (chi2_stat, p_value), total


def main():
    print("=" * 70)
    print("MODEL DRIFT CHECK")
    print("=" * 70)

    records = load_logs()
    if not records:
        print("\nNo prediction logs found yet. Run the API and make some "
              "predictions first (see logs/predictions.log).")
        return

    print(f"\nAnalyzing {len(records)} logged predictions.\n")

    # ------------------------------------------------------------------
    # 1. Vocabulary drift
    # ------------------------------------------------------------------
    print("-" * 70)
    print("1. VOCABULARY DRIFT")
    print("-" * 70)
    try:
        vectorizer = joblib.load(VECTORIZER_PATH)
        vocabulary = set(vectorizer.get_feature_names_out())
        oov_rate = check_vocabulary_drift(records, vocabulary)
        if oov_rate is None:
            print("No text to analyze.")
        else:
            print(f"Out-of-vocabulary rate: {oov_rate * 100:.1f}% of words in "
                  f"incoming text were never seen by the trained vectorizer.")
            if oov_rate > 0.30:
                print("FLAG: Over 30% of incoming words are unfamiliar to the "
                      "model. This suggests incoming product descriptions may "
                      "be using meaningfully different vocabulary than the "
                      "training data - worth investigating what kind of "
                      "products are being described.")
            else:
                print("No strong signal of vocabulary drift.")
    except FileNotFoundError:
        print(f"Could not find {VECTORIZER_PATH} - skipping this check.")

    # ------------------------------------------------------------------
    # 2. Confidence drift
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("2. CONFIDENCE DRIFT")
    print("-" * 70)
    avg_confidence = check_confidence_drift(records)
    print(f"Average confidence on logged predictions: {avg_confidence * 100:.1f}%")
    print(f"Reference point (conservative floor): {REFERENCE_AVG_CONFIDENCE * 100:.0f}%")
    if avg_confidence < REFERENCE_AVG_CONFIDENCE:
        print("FLAG: Average confidence on incoming predictions is below the "
              "reference floor. This can mean incoming data is harder or "
              "less familiar to the model than what it was trained on - "
              "worth a closer look at which predictions are landing low.")
    else:
        print("No strong signal of confidence drift.")

    # ------------------------------------------------------------------
    # 3. Category distribution drift
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("3. CATEGORY DISTRIBUTION DRIFT")
    print("-" * 70)
    result, total = check_category_distribution_drift(records)
    if result is None:
        print(f"Only {total} confidently-labeled predictions logged so far "
              f"(need at least {MIN_SAMPLES_FOR_CHECK} for a meaningful "
              f"statistical comparison). Skipping this check for now - "
              f"run more predictions and try again.")
    else:
        chi2_stat, p_value = result
        print(f"Chi-square goodness-of-fit test against the original training "
              f"class distribution ({total} predictions compared):")
        print(f"  chi-square statistic: {chi2_stat:.3f}")
        print(f"  p-value: {p_value:.4f}")
        if p_value < 0.05:
            print("FLAG: The category mix of incoming predictions is "
                  "statistically significantly different from the original "
                  "training data's class balance (p < 0.05). This could be "
                  "an early signal that the kinds of products being "
                  "submitted are shifting - worth monitoring over time "
                  "rather than acting on a single check.")
        else:
            print("No statistically significant difference detected - "
                  "category mix looks consistent with training data so far.")

    print("\n" + "=" * 70)
    print("Note: with only a small number of logged predictions so far, "
          "these results are illustrative, not conclusive. Real drift "
          "detection needs sustained monitoring over weeks or months of "
          "live traffic - this script is designed to be re-run "
          "periodically as more production data accumulates.")
    print("=" * 70)


if __name__ == "__main__":
    main()
