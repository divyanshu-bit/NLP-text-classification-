"""
Streamlit demo UI for the E-commerce Product Category Classifier.

Two tabs:
  1. Classifier  - calls the live FastAPI service on Render, same as before.
  2. Monitoring  - reads the structured prediction logs written by main.py
                   and shows basic health stats (volume, confidence,
                   uncertain rate) over time.

Note on the Monitoring tab: it reads logs/predictions.log from wherever
main.py is actually running. Locally, that's your own machine. On Render,
logs are written on Render's server, not here - so this tab only shows
predictions made by running main.py locally, not ones sent to the live
Render URL. This is a known, common limitation of simple file-based
logging on free-tier hosting without a persistent log backend, and is
worth explaining plainly rather than treating as a bug.

Run with: streamlit run app.py
"""

import json
import os
from collections import Counter
from datetime import datetime

import pandas as pd
import requests
import streamlit as st

API_URL = "https://nlp-text-classification-dble.onrender.com"
LOG_PATH = os.path.join("logs", "predictions.log")

st.set_page_config(page_title="Product Category Classifier", page_icon="🏷️", layout="centered")

tab_classifier, tab_monitoring = st.tabs(["🏷️ Classifier", "📊 Monitoring"])

# ===========================================================================
# TAB 1: Classifier (unchanged from before)
# ===========================================================================
with tab_classifier:
    st.title("🏷️ E-commerce Product Category Classifier")
    st.markdown(
        "Predicts a product's category from its description, using a "
        "TF-IDF + Linear SVM model. If the model isn't confident enough, "
        "it flags the item as **Uncertain** instead of forcing a guess — "
        "avoiding automated mislabeling that could cost sales."
    )

    st.subheader("Try an example")
    examples = {
        "Confident — Electronics": "wireless bluetooth headphones with noise cancellation",
        "Confident — Clothing": "cotton t-shirt slim fit for men",
        "Confident — Household": "vacuum cleaner stainless steel",
        "Uncertain — ambiguous title": "money purse save money",
    }

    cols = st.columns(len(examples))
    if "text_input" not in st.session_state:
        st.session_state.text_input = ""

    for col, (label, text) in zip(cols, examples.items()):
        if col.button(label):
            st.session_state.text_input = text

    text = st.text_area(
        "Product description",
        value=st.session_state.text_input,
        height=100,
        placeholder="e.g. wireless bluetooth headphones with noise cancellation",
    )

    predict_clicked = st.button("Predict category", type="primary")

    if predict_clicked:
        if not text.strip():
            st.warning("Please enter a product description.")
        else:
            with st.spinner("Contacting model API... (first request after idle time can take up to a minute)"):
                try:
                    response = requests.post(
                        f"{API_URL}/predict",
                        json={"text": text},
                        timeout=90,
                    )
                    response.raise_for_status()
                    result = response.json()

                    predicted = result["predicted_category"]
                    confidence = result["confidence"]
                    is_confident = result["is_confident"]
                    probs = result["all_probabilities"]

                    st.divider()

                    if is_confident:
                        st.success(f"### Predicted category: **{predicted}**")
                        st.metric("Confidence", f"{confidence * 100:.1f}%")
                    else:
                        st.warning(
                            f"### ⚠️ Uncertain — no category assigned "
                            f"(top guess was **{max(probs, key=probs.get)}** at "
                            f"{confidence * 100:.1f}%, below the 50% threshold)"
                        )
                        st.caption(
                            "Per the business rule: a wrong automated label can cost "
                            "sales, so low-confidence predictions are flagged for "
                            "manual review instead of being auto-assigned."
                        )

                    st.subheader("Probability by category")
                    st.bar_chart(probs)

                    with st.expander("Raw API response"):
                        st.json(result)

                except requests.exceptions.Timeout:
                    st.error(
                        "Request timed out. The API may still be waking up from "
                        "sleep (free-tier cold start) — please try again in a "
                        "moment."
                    )
                except requests.exceptions.RequestException as e:
                    st.error(f"Error contacting the API: {e}")

    st.divider()
    st.caption(f"API: {API_URL}")

# ===========================================================================
# TAB 2: Monitoring
# ===========================================================================
with tab_monitoring:
    st.title("📊 Service Monitoring")
    st.caption(
        "Reads the structured prediction logs written by the API "
        "(`logs/predictions.log`) — shows only predictions made by running "
        "`main.py` locally, since Render's free tier doesn't persist logs "
        "back to this machine."
    )

    if not os.path.exists(LOG_PATH):
        st.info(
            "No log file found yet at `logs/predictions.log`. Run `main.py` "
            "locally and make a few predictions (through Swagger UI at "
            "`/docs`, or by pointing this Streamlit app's Classifier tab at "
            "`http://127.0.0.1:8000` instead of the Render URL) to generate "
            "some data here."
        )
    else:
        # Read and parse every log line
        records = []
        with open(LOG_PATH, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # skip any malformed line rather than crash the page

        if not records:
            st.info("Log file exists but is empty — make a few predictions first.")
        else:
            df = pd.DataFrame(records)
            df["timestamp"] = pd.to_datetime(df["timestamp"])

            total = len(df)
            avg_confidence = df["confidence"].mean()
            uncertain_count = (~df["is_confident"]).sum()
            uncertain_rate = uncertain_count / total * 100

            col1, col2, col3 = st.columns(3)
            col1.metric("Total predictions logged", total)
            col2.metric("Average confidence", f"{avg_confidence * 100:.1f}%")
            col3.metric("Uncertain rate", f"{uncertain_rate:.1f}%")

            st.divider()

            st.subheader("Predicted category breakdown")
            category_counts = Counter(df["predicted_category"])
            st.bar_chart(pd.Series(category_counts))

            st.subheader("Confidence over time")
            st.line_chart(df.set_index("timestamp")["confidence"])

            st.subheader("Recent predictions")
            display_df = df[["timestamp", "input_text", "predicted_category", "confidence", "is_confident"]].copy()
            display_df = display_df.sort_values("timestamp", ascending=False).head(20)
            display_df["confidence"] = (display_df["confidence"] * 100).round(1).astype(str) + "%"
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            st.divider()
            st.caption(
                "In a real production setup, this data would typically flow "
                "into a proper logging/monitoring backend (e.g. a hosted "
                "log service or a metrics dashboard) rather than a local "
                "file, so it stays available regardless of which machine "
                "made the request."
            )
