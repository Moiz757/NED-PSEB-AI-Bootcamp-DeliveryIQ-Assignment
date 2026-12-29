"""Streamlit DeliveryIQ interface: single order + batch CSV scoring."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from predict import ARTIFACT_PATH, score_order, score_dataframe, DEFAULT_THRESHOLD

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="DeliveryIQ | Late Delivery Risk", page_icon="🚚", layout="wide")
st.title("🚚 DeliveryIQ")
st.caption("Checkout-time late-delivery risk estimates. Decision support only; not a guarantee.")

if not ARTIFACT_PATH.exists():
    st.error("Model not found. Run `python train.py` from this project folder first.")
    st.stop()



@st.cache_resource
def load_model():
    return joblib.load(ARTIFACT_PATH)

model = load_model()
threshold = st.slider("Late-risk warning cutoff", 0.10, 0.90, DEFAULT_THRESHOLD, 0.05)
single_tab, batch_tab, about_tab = st.tabs(["Single order", "Batch CSV", "About the model"])

with single_tab:
    st.subheader("Estimate one order")
    c1, c2, c3, c4, c5 = st.columns(5)
    distance = c1.number_input("Distance (km)", 0.1, 50.0, 6.5, 0.1)
    items = c2.number_input("Number of items", 1, 50, 3, 1)
    prep = c3.number_input("Estimated prep (minutes)", 1, 120, 11, 1)
    rainy = c4.selectbox("Rainy weather?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    peak = c5.selectbox("Peak hour?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    if st.button("Predict late-delivery risk", type="primary"):
        try:
            result = score_order({
                "distance_km": distance, "item_count": items,
                "estimated_prep_mins": prep, "is_rainy": rainy, "is_peak_hour": peak
            }, threshold=threshold, model=model)
            st.metric("Estimated probability of late delivery", f"{result['prob_late']:.1%}")
            if result["warn_late"]:
                st.warning("Higher late-delivery risk — consider proactive customer communication.")
            else:
                st.success("Below the selected warning cutoff.")
        except Exception as exc:
            st.error(f"Input rejected: {exc}")

with batch_tab:
    st.subheader("Upload orders CSV")
    st.write("Required columns: `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`.")
    sample = pd.DataFrame([{"distance_km": 2.5, "item_count": 1, "estimated_prep_mins": 8, "is_rainy": 0, "is_peak_hour": 0}])
    st.download_button("Download sample CSV", sample.to_csv(index=False), "deliveryiq_sample.csv", "text/csv")
    upload = st.file_uploader("Choose a CSV file", type=["csv"])
    if upload is not None:
        try:
            batch = pd.read_csv(upload)
            results = score_dataframe(batch, threshold=threshold, model=model)
            st.dataframe(results, use_container_width=True)
            st.download_button("Download scored results", results.to_csv(index=False), "deliveryiq_predictions.csv", "text/csv")
            rejected = (results["status"] != "OK").sum()
            st.caption(f"{len(results)-rejected} accepted · {rejected} rejected")
        except Exception as exc:
            st.error(f"Could not process CSV: {exc}")

with about_tab:
    st.markdown((ROOT / "MODEL_CARD.md").read_text(encoding="utf-8"))
