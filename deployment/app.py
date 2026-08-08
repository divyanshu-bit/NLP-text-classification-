"""
Streamlit demo UI for the E-commerce Product Category Classifier.

Calls the live FastAPI service deployed on Render.
Run with: streamlit run app.py
"""

import streamlit as st
import requests

API_URL = "https://nlp-text-classification-dble.onrender.com"

st.set_page_config(page_title="Product Category Classifier", page_icon="🏷️", layout="centered")

st.title("🏷️ E-commerce Product Category Classifier")
st.markdown(
    "Predicts a product's category from its description, using a "
    "TF-IDF + Linear SVM model. If the model isn't confident enough, "
    "it flags the item as **Uncertain** instead of forcing a guess — "
    "avoiding automated mislabeling that could cost sales."
)

# ---------------------------------------------------------------------------
# Example buttons — pre-loaded, known cases from the project's own findings
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Input box
# ---------------------------------------------------------------------------
text = st.text_area(
    "Product description",
    value=st.session_state.text_input,
    height=100,
    placeholder="e.g. wireless bluetooth headphones with noise cancellation",
)

predict_clicked = st.button("Predict category", type="primary")

# ---------------------------------------------------------------------------
# Call the API and show results
# ---------------------------------------------------------------------------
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
