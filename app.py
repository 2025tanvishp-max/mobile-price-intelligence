from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Mobile Price Intelligence",
    page_icon="📱",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"
SCORES_PATH = ROOT / "models" / "cross_validation_scores.csv"
LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Premium"}
ASSETS = ROOT / "assets"

# Visual layer only: stylesheet, animated background and title
st.html(f"<style>{(ASSETS / 'styles.css').read_text(encoding='utf-8')}</style>")
st.html(f"<script>{(ASSETS / 'background.js').read_text(encoding='utf-8')}</script>",
        unsafe_allow_javascript=True)
st.html('<h1 class="mpi-title"><span>Mobile Price</span> <span>Intelligence</span></h1>')
st.caption("A machine-learning comparison and price-band prediction dashboard")

if not MODEL_PATH.exists() or not SCORES_PATH.exists():
    st.error("Model or score file is missing. Run `python train_models.py` from the project folder first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
scores = pd.read_csv(SCORES_PATH)

comparison_tab, predictor_tab = st.tabs(["Model Comparison", "Price Predictor"])

with comparison_tab:
    st.subheader("Classifier performance")
    st.write("Five-fold stratified cross-validation using accuracy as the evaluation metric.")
    display_scores = scores.copy()
    display_scores["Mean Accuracy"] = display_scores["Mean Accuracy"].map(lambda x: f"{x:.4f}")
    display_scores["Std. Deviation"] = display_scores["Std. Deviation"].map(lambda x: f"{x:.4f}")
    selected_row = display_scores["Model"] == bundle["model_name"]
    highlighted = display_scores.style.apply(
        lambda row: ["background-color: #4a1208" if selected_row[row.name] else ""] * len(row), axis=1
    )
    with st.container(key="panel_table"):
        st.dataframe(highlighted, width="stretch", hide_index=True)

    chart_data = scores[["Model", "Mean Accuracy"]].copy()
    # Short labels for the chart only, so names are not cut off; the table shows them in full
    chart_data["Model"] = chart_data["Model"].replace({
        "Logistic Regression": "Logistic Reg.",
        "K-Nearest Neighbors": "KNN",
        "Support Vector Classifier": "SVC",
    })
    chart_data["Status"] = np.where(scores["Model"] == bundle["model_name"], "Selected", "Compared")
    st.subheader("Mean accuracy by model")
    with st.container(key="panel_chart"):
        st.bar_chart(chart_data, x="Model", y="Mean Accuracy", color="Status",
                     horizontal=True, sort="-Mean Accuracy", y_label="Mean Accuracy", x_label="", height=280)

    with st.container(key="panel_why"):
        best = scores.sort_values("Mean Accuracy", ascending=False).iloc[0]
        st.success(f"Selected model: **{bundle['model_name']}**")
        st.markdown(
            f"The selected model has the highest mean cross-validation accuracy "
            f"({best['Mean Accuracy']:.3f}). Its standard deviation is "
            f"{best['Std. Deviation']:.3f}. The final choice is based on the measured "
            f"cross-validation results rather than assuming one algorithm is best."
        )
        st.info(
            "Method note: Logistic Regression, KNN and SVC use StandardScaler inside "
            "their pipelines. Scaling is fitted separately within each training fold, "
            "which helps prevent data leakage. The Decision Tree is not scaled."
        )

with predictor_tab:
    st.subheader("Predict a phone's price band")
    st.write("Adjust the specifications below and select **Predict price band**.")
    with st.container(key="panel_specs"):
        left, right = st.columns(2)
        with left:
            ram = st.slider("RAM (MB)", min_value=512, max_value=12288, value=4096, step=256)
            battery = st.slider("Battery capacity (mAh)", min_value=2000, max_value=7000, value=4500, step=100)
        with right:
            camera = st.slider("Main camera (MP)", min_value=2.0, max_value=108.0, value=50.0, step=0.5)
            screen = st.slider("Screen size (inches)", min_value=4.5, max_value=7.8, value=6.2, step=0.1)

    if st.button("Predict price band", type="primary", width="stretch"):
        sample = pd.DataFrame([{
            "ram_mb": ram,
            "battery_power_mah": battery,
            "camera_mp": camera,
            "screen_size_in": screen
        }])
        prediction = int(bundle["model"].predict(sample)[0])
        label = LABELS[prediction]
        with st.container(key="panel_result"):
            st.metric("Predicted price band", label)
            steps = "".join(
                f'<li aria-current="{str(code == prediction).lower()}">{name}</li>'
                for code, name in LABELS.items()
            )
            st.html(f'<ol class="mpi-scale">{steps}</ol>')
            st.caption(f"Encoded class: {prediction}")
            st.write("This is a model-generated category based on the synthetic training data, not a live market price.")
