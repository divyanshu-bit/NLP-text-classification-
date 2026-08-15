"""
Streamlit demo UI for the E-commerce Product Category Classifier.

Two tabs:
  1. Classifier  - calls the live FastAPI service on Render.
  2. Monitoring  - reads structured prediction logs written by local main.py execution.

Run with: streamlit run app.py
"""

import json
import os
from datetime import datetime

import pandas as pd
import requests
import streamlit as st

API_URL = "https://nlp-text-classification-dble.onrender.com"

# Robust path resolution for prediction log file
APP_DIR = os.path.dirname(os.path.abspath(__file__))
POSSIBLE_LOG_PATHS = [
    os.path.join(APP_DIR, "logs", "predictions.log"),
    os.path.join("logs", "predictions.log"),
    os.path.join("deployment", "logs", "predictions.log"),
]

def get_log_path():
    for p in POSSIBLE_LOG_PATHS:
        if os.path.exists(p):
            return p
    return POSSIBLE_LOG_PATHS[0]

LOG_PATH = get_log_path()

# Category Icon Map for consistent branding across tabs
CATEGORY_ICONS = {
    "Electronics": "⚡ Electronics",
    "Clothing & Accessories": "👕 Clothing & Accessories",
    "Household": "🏠 Household",
    "Books": "📚 Books",
    "Uncertain": "⚠️ Uncertain",
}

st.set_page_config(
    page_title="Product Category Classifier",
    page_icon="🏷️",
    layout="wide",
)

tab_classifier, tab_monitoring = st.tabs(["🏷️ Classifier", "📊 Monitoring"])

# ===========================================================================
# SIDEBAR: Quick Examples & Service Status
# ===========================================================================
with st.sidebar:
    st.header("🏷️ Sample Inputs")
    st.caption("Click any example to pre-fill the product description:")

    if "text_input" not in st.session_state:
        st.session_state.text_input = ""

    st.markdown("### **Confident Examples**")
    if st.button("⚡ Electronics — Noise Cancelling Headphones", use_container_width=True):
        st.session_state.text_input = "wireless bluetooth headphones with noise cancellation"

    if st.button("👕 Clothing — Men's Slim Fit T-Shirt", use_container_width=True):
        st.session_state.text_input = "cotton t-shirt slim fit for men"

    if st.button("🏠 Household — Stainless Steel Vacuum", use_container_width=True):
        st.session_state.text_input = "vacuum cleaner stainless steel"

    if st.button("📚 Books — Bestselling Novel", use_container_width=True):
        st.session_state.text_input = "mystery novel paperback bestseller"

    st.markdown("---")
    st.markdown("### **Ambiguous & Uncertain**")
    if st.button("💼 Borderline — Leather Wallet", use_container_width=True):
        st.session_state.text_input = "leather wallet for men"

    if st.button("⚠️ Uncertain — Ambiguous Title", use_container_width=True):
        st.session_state.text_input = "money purse save money"

    st.markdown("---")
    st.markdown("### 🌐 API Service Status")
    st.caption(f"**Endpoint:** `{API_URL}`")
    st.caption("🟢 Live Render Service (50% confidence threshold applied)")


# ===========================================================================
# TAB 1: Classifier
# ===========================================================================
with tab_classifier:
    st.title("🏷️ Product Category Classifier")
    st.markdown(
        "Predicts e-commerce product categories from text titles using a **TF-IDF + Linear SVM** model pipeline. "
        "Per strict business logic, predictions with **< 50% confidence** are flagged as **Uncertain** to prevent costly automated mislabeling."
    )

    st.divider()

    text = st.text_area(
        "Product Title / Description",
        value=st.session_state.text_input,
        height=110,
        placeholder="e.g., wireless bluetooth headphones with noise cancellation",
    )

    col_btn, col_help = st.columns([1, 3])
    with col_btn:
        predict_clicked = st.button("⚡ Classify Product", type="primary", use_container_width=True)

    result_container = st.container()

    if predict_clicked:
        if not text.strip():
            st.warning("⚠️ Please enter or select a product description first.")
        else:
            with st.spinner("Contacting model API... (initial request may take a moment if service was idle)"):
                try:
                    response = requests.post(
                        f"{API_URL}/predict",
                        json={"text": text},
                        timeout=90,
                    )
                    response.raise_for_status()
                    result = response.json()

                    predicted = result["predicted_category"]
                    confidence = float(result["confidence"])
                    is_confident = result["is_confident"]
                    probs = result["all_probabilities"]

                    with result_container:
                        st.markdown("---")
                        res_col1, res_col2 = st.columns([1.5, 1])

                        with res_col1:
                            icon_label = CATEGORY_ICONS.get(predicted, f"🏷️ {predicted}")
                            if is_confident:
                                st.success(f"### Predicted Category: **{icon_label}**")
                            else:
                                top_guess = max(probs, key=probs.get)
                                top_icon = CATEGORY_ICONS.get(top_guess, top_guess)
                                st.warning(
                                    f"### ⚠️ Status: **Uncertain**\n"
                                    f"Top candidate was **{top_icon}** at **{confidence * 100:.1f}%**, "
                                    f"which is below the 50.0% confidence threshold."
                                )
                                st.caption(
                                    "🛡️ **Business Protection Rule**: Flagged for human review instead of automated assignment."
                                )

                        with res_col2:
                            with st.container(border=True):
                                st.metric("Confidence Score", f"{confidence * 100:.1f}%")
                                # Visual confidence progress bar
                                st.progress(min(max(confidence, 0.0), 1.0))
                                if confidence >= 0.8:
                                    st.caption("🟢 High Model Confidence")
                                elif confidence >= 0.5:
                                    st.caption("🟡 Moderate Confidence")
                                else:
                                    st.caption("🔴 Low Confidence (< 50%)")

                        st.subheader("Category Probability Breakdown")
                        # Format bar chart nicely with labeled keys
                        chart_probs = {CATEGORY_ICONS.get(k, k): v for k, v in probs.items()}
                        st.bar_chart(chart_probs)

                        with st.expander("🛠️ Advanced: Raw API JSON Response"):
                            st.json(result)

                except requests.exceptions.Timeout:
                    st.error(
                        "⚠️ Request timed out. The Render service may be waking up from idle state. Please click classify again in a few seconds."
                    )
                except requests.exceptions.RequestException as e:
                    st.error(f"❌ Error communicating with API service: {e}")
    else:
        # Initial empty-state guidance
        if not st.session_state.text_input:
            with result_container:
                st.info("👈 **Get started**: Pick a pre-configured sample from the sidebar or enter any product description above and click **Classify Product**.")


# ===========================================================================
# TAB 2: Monitoring
# ===========================================================================
with tab_monitoring:
    st.title("📊 Model Health & Service Monitoring")
    
    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.caption(
            "Reads prediction telemetry logs (`logs/predictions.log`). "
            "Note: Displays data from **local API runs (`main.py`)**, as Render free-tier hosting does not persist log files back to local disk."
        )
    with header_col2:
        if st.button("🔄 Refresh Logs", use_container_width=True):
            st.rerun()

    current_log_path = get_log_path()
    if not os.path.exists(current_log_path):
        st.info(
            "ℹ️ No prediction logs found at `logs/predictions.log` yet. "
            "To generate logs, run `main.py` locally and send requests to `http://127.0.0.1:8000`."
        )
    else:
        records = []
        with open(current_log_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        if not records:
            st.info("ℹ️ Log file exists but is empty — make a few local predictions first.")
        else:
            df = pd.DataFrame(records)
            df["timestamp"] = pd.to_datetime(df["timestamp"])

            total_records = len(df)
            if total_records < 5:
                st.caption(f"ℹ️ **Telemetry Note**: Only {total_records} predictions logged. Analytics will become more robust as request volume grows.")

            # Filter Controls inside bordered container
            with st.container(border=True):
                st.markdown("#### 🔍 Telemetry Filters")
                f_col1, f_col2 = st.columns(2)
                
                with f_col1:
                    all_categories = ["All Categories"] + sorted(list(df["predicted_category"].unique()))
                    selected_category = st.selectbox("Predicted Category Filter", all_categories)
                
                with f_col2:
                    selected_status = st.selectbox("Prediction Status Filter", ["All Statuses", "Confident Only", "Uncertain Only"])

            # Apply Filters
            filtered_df = df.copy()
            if selected_category != "All Categories":
                filtered_df = filtered_df[filtered_df["predicted_category"] == selected_category]
            
            if selected_status == "Confident Only":
                filtered_df = filtered_df[filtered_df["is_confident"] == True]
            elif selected_status == "Uncertain Only":
                filtered_df = filtered_df[filtered_df["is_confident"] == False]

            if filtered_df.empty:
                st.warning(
                    f"⚠️ No prediction records match the active filters "
                    f"(`Category: {selected_category}`, `Status: {selected_status}`). "
                    f"Reset filters above to view logs."
                )
            else:
                total_filtered = len(filtered_df)
                avg_confidence = filtered_df["confidence"].mean()
                uncertain_count = (~filtered_df["is_confident"]).sum()
                uncertain_rate = (uncertain_count / total_filtered) * 100

                # Metric Cards inside individual bordered containers
                m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                with m_col1:
                    with st.container(border=True):
                        st.metric("Total Logs", f"{total_filtered} / {total_records}")
                with m_col2:
                    with st.container(border=True):
                        st.metric("Avg Confidence", f"{avg_confidence * 100:.1f}%")
                with m_col3:
                    with st.container(border=True):
                        st.metric("Uncertain Rate", f"{uncertain_rate:.1f}%")
                with m_col4:
                    with st.container(border=True):
                        st.metric("Uncertain Count", f"{uncertain_count}")

                st.divider()

                # Breakdown Charts
                chart_col1, chart_col2 = st.columns(2)
                
                with chart_col1:
                    with st.container(border=True):
                        st.subheader("Category Volume Distribution")
                        cat_counts = filtered_df["predicted_category"].value_counts()
                        cat_counts.index = [CATEGORY_ICONS.get(x, x) for x in cat_counts.index]
                        st.bar_chart(cat_counts)

                with chart_col2:
                    with st.container(border=True):
                        st.subheader("Avg Confidence by Category (%)")
                        cat_avg_conf = (filtered_df.groupby("predicted_category")["confidence"].mean() * 100).round(1)
                        cat_avg_conf.index = [CATEGORY_ICONS.get(x, x) for x in cat_avg_conf.index]
                        st.bar_chart(cat_avg_conf)

                with st.container(border=True):
                    st.subheader("Confidence Telemetry Over Time (%)")
                    time_df = filtered_df.set_index("timestamp")["confidence"] * 100
                    st.line_chart(time_df)

                # Recent Predictions Table + CSV Download
                with st.container(border=True):
                    tbl_header_col1, tbl_header_col2 = st.columns([3, 1])
                    with tbl_header_col1:
                        st.subheader("Recent Prediction Telemetry")
                    with tbl_header_col2:
                        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv_data,
                            file_name=f"predictions_telemetry_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )

                    display_df = filtered_df[["timestamp", "input_text", "predicted_category", "confidence", "is_confident"]].copy()
                    display_df = display_df.sort_values("timestamp", ascending=False).head(25)
                    
                    display_df["Category"] = display_df["predicted_category"].apply(lambda c: CATEGORY_ICONS.get(c, c))
                    display_df["Status"] = display_df["is_confident"].apply(lambda c: "🟢 Confident" if c else "⚠️ Uncertain")
                    display_df["Confidence Score"] = (display_df["confidence"] * 100).round(1).astype(str) + "%"
                    
                    view_table = display_df[["timestamp", "input_text", "Category", "Confidence Score", "Status"]].rename(
                        columns={
                            "timestamp": "Timestamp",
                            "input_text": "Product Description",
                        }
                    )
                    
                    st.dataframe(view_table, use_container_width=True, hide_index=True)

            st.divider()
            st.caption(
                "In production environments, prediction telemetry streams directly to centralized logging backends "
                "(e.g. OpenTelemetry / Datadog / CloudWatch) to track data drift and confidence trends continuously."
            )
