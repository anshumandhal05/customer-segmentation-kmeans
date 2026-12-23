import pandas as pd
import streamlit as st

from src.train import load_data, segment_customers

st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("Customer Segmentation with K-Means")
st.write("Upload Mall Customers data or explore the synthetic demo dataset.")

uploaded = st.file_uploader("Upload Mall_Customers.csv", type="csv")
manual_k = st.sidebar.checkbox("Choose k manually")
k = st.sidebar.slider("Number of segments", 2, 10, 5) if manual_k else None

if uploaded is not None:
    # Reuse the same column-normalisation path as the training script.
    uploaded.seek(0)
    raw = pd.read_csv(uploaded)
    raw.to_csv("/tmp/mall_customers_upload.csv", index=False)
    frame = load_data("/tmp/mall_customers_upload.csv")
else:
    frame = load_data(None)
    st.info("Showing synthetic demo data. Upload the real dataset for project results.")

segmented, profiles, metrics = segment_customers(frame, k=k)
st.metric("Selected segments", metrics["selected_k"])
st.metric("Silhouette score", f"{metrics['silhouette_score']:.3f}")
st.subheader("Segment profiles")
st.dataframe(profiles, use_container_width=True)
st.subheader("Income vs spending score")
st.scatter_chart(segmented, x="annual_income_k", y="spending_score", color="segment")
st.subheader("Segmented customers")
st.dataframe(segmented, use_container_width=True)
