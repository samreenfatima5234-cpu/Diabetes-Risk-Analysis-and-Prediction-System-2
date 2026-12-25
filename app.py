# app.py  -  FRONTEND (Streamlit)
# Is file mein sirf UI hai. Saara analysis/model ka kaam core/ mein hai.

import io
import json
from pathlib import Path

import streamlit as st

from core import plots
from core.cleaning import NUMERIC_COLS
from core.loader import DataLoadError
from core.pipeline import Pipeline, setup_logging

DEFAULT_CSV = Path(__file__).parent / "data" / "diabetes_prediction_dataset.csv"
GROUP_COLS = ["smoking_history", "gender", "hypertension", "heart_disease"]

st.set_page_config(page_title="DiaRisk", page_icon="🩺", layout="wide")


@st.cache_resource
def init_logging():
    setup_logging()
    return True


@st.cache_resource(show_spinner="Running pipeline...")
def run_pipeline(file_bytes, file_name, balanced, test_size):
    """Backend ko bulata hai. Cache ki wajah se har click par dobara nahi chalta."""
    if file_bytes is None:
        source = str(DEFAULT_CSV)
    else:
        source = io.BytesIO(file_bytes)
        source.name = file_name
    return Pipeline(source, balanced=balanced, test_size=test_size).run(save=False)


init_logging()

# ------------------------------------------------------------------ Sidebar
st.sidebar.title("DiaRisk 🩺")
st.sidebar.header("1. Data")
choice = st.sidebar.radio("Data source", ["Default dataset", "Upload CSV"])

file_bytes, file_name = None, None
if choice == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload a CSV file")
    if uploaded is None:
        st.info("Upload a CSV file from the sidebar, or switch to the default dataset.")
        st.stop()
    file_bytes, file_name = uploaded.getvalue(), uploaded.name

st.sidebar.header("2. Model options")
balanced = st.sidebar.checkbox("Balance classes (better recall)", value=True)
test_pct = st.sidebar.slider("Test set size (%)", 10, 40, 20, step=5)

# ------------------------------------------------------------- Run backend
try:
    p = run_pipeline(file_bytes, file_name, balanced, test_pct / 100)
except DataLoadError as e:
    st.error(f"Could not load the file: {e}")
    st.stop()
except Exception as e:
    st.error(f"Something went wrong: {e}")
    st.stop()

st.title("Diabetes Risk Analysis and Prediction System")
st.caption("Educational project. Not a medical tool and not for real diagnosis.")

tab_over, tab_charts, tab_model, tab_pred, tab_dl = st.tabs(
    ["Overview", "Charts", "Model results", "Predict", "Download"]
)

# ---------------------------------------------------------------- Overview
with tab_over:
    rep = p.cleaning_report
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows before cleaning", f"{len(p.raw_df):,}")
    c2.metric("Rows after cleaning", f"{len(p.clean_df):,}")
    c3.metric("Duplicates removed", f"{rep.get('duplicates_removed', 0):,}")
    c4.metric("BMI outliers capped", f"{rep.get('bmi_outliers_capped', 0):,}")
    st.write(
        f"Hidden missing values ('No Info' in smoking_history): "
        f"**{rep.get('smoking_no_info_found', 0):,}**. They were kept as their own "
        f"category called 'unknown'."
    )

    if st.checkbox("Show raw data sample"):
        n = st.slider("Rows to show", 5, 100, 10)
        st.dataframe(p.raw_df.head(n))

    st.subheader("Descriptive statistics (cleaned data)")
    st.dataframe(p.analysis["describe"])
    st.subheader("Outliers found in the raw data (IQR method)")
    st.dataframe(p.analysis["outliers_raw"])

# ------------------------------------------------------------------ Charts
with tab_charts:
    df = p.clean_df
    left, right = st.columns(2)

    with left:
        st.subheader("Histogram")
        col = st.selectbox("Column", NUMERIC_COLS, key="hist_col")
        bins = st.slider("Number of bins", 10, 100, 30, key="hist_bins")
        st.pyplot(plots.histogram(df, col, bins))

    with right:
        st.subheader("Bar chart")
        grp = st.selectbox("Group by", GROUP_COLS, key="bar_col")
        st.pyplot(plots.bar_rate(df, grp))

    left, right = st.columns(2)
    with left:
        st.subheader("Scatter plot")
        x = st.selectbox("X axis", NUMERIC_COLS, index=0, key="sc_x")
        y = st.selectbox("Y axis", NUMERIC_COLS, index=1, key="sc_y")
        n = st.slider("Sample size", 500, 10000, 3000, step=500, key="sc_n")
        st.pyplot(plots.scatter(df, x, y, n))

    with right:
        st.subheader("Box plot")
        bcol = st.selectbox("Column", NUMERIC_COLS, index=2, key="box_col")
        st.pyplot(plots.boxplot(df, bcol))

    left, right = st.columns(2)
    with left:
        st.subheader("Correlation heatmap")
        st.pyplot(plots.heatmap(p.analysis["correlation"]))
    with right:
        st.subheader("Class balance")
        st.pyplot(plots.pie(p.analysis["class_balance"]))

# ------------------------------------------------------------ Model results
with tab_model:
    m = p.trainer.metrics
    st.write(
        f"Model: **Logistic Regression** | "
        f"train rows: **{len(p.trainer.X_train):,}** | "
        f"test rows: **{len(p.trainer.X_test):,}**"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}")
    c2.metric("Precision", f"{m['precision']:.1%}")
    c3.metric("Recall", f"{m['recall']:.1%}")
    c4.metric("F1 score", f"{m['f1']:.1%}")
    st.info(
        f"Baseline accuracy (always predicting 'no diabetes') is "
        f"**{m['baseline_accuracy']:.1%}**. Accuracy alone can be misleading when "
        f"classes are imbalanced, so look at recall: the share of real diabetes "
        f"cases the model catches."
    )
    left, right = st.columns(2)
    with left:
        st.pyplot(plots.confusion_matrix_plot(p.trainer.confusion))
    with right:
        st.pyplot(plots.feature_importance_plot(p.trainer.feature_importance()))

# ----------------------------------------------------------------- Predict
with tab_pred:
    st.subheader("Predict diabetes risk for one person")
    cats = p.trainer.preprocessor.categories_
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", cats["gender"])
        age = st.slider("Age", 1, 100, 45)
        bmi = st.number_input("BMI", 10.0, 60.0, 27.0, step=0.1)
        smoking = st.selectbox("Smoking history", cats["smoking_history"])
    with c2:
        hba1c = st.slider("HbA1c level", 3.5, 9.0, 5.7, step=0.1)
        glucose = st.slider("Blood glucose level", 80, 300, 120)
        hyper = st.checkbox("Hypertension")
        heart = st.checkbox("Heart disease")

    if st.button("Predict risk"):
        result = p.trainer.predict_one({
            "gender": gender, "age": float(age), "hypertension": int(hyper),
            "heart_disease": int(heart), "smoking_history": smoking,
            "bmi": float(bmi), "HbA1c_level": float(hba1c),
            "blood_glucose_level": int(glucose),
        })
        st.metric("Estimated diabetes probability", f"{result['probability']:.1%}")
        if result["prediction"] == 1:
            st.warning("The model predicts: HIGH risk of diabetes.")
        else:
            st.success("The model predicts: LOW risk of diabetes.")
        st.caption(
            f"This model has recall {m['recall']:.1%} and precision {m['precision']:.1%} "
            f"on test data. It is a learning project, not medical advice."
        )

# ---------------------------------------------------------------- Download
with tab_dl:
    st.subheader("Download results")
    st.download_button(
        "Download cleaned data (CSV)",
        data=p.clean_df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_data.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download summary report (JSON)",
        data=json.dumps(p.summary, indent=2),
        file_name="summary.json",
        mime="application/json",
    )