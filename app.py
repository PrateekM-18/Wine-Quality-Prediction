from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------
# Page configuration and project paths
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES_FALLBACK = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

# Reasonable starting values for the red-wine dataset.
# Users can change every value in the prediction form.
DEFAULT_VALUES = {
    "fixed acidity": 8.31,
    "volatile acidity": 0.53,
    "citric acid": 0.27,
    "residual sugar": 2.52,
    "chlorides": 0.087,
    "free sulfur dioxide": 15.9,
    "total sulfur dioxide": 46.8,
    "density": 0.9967,
    "pH": 3.31,
    "sulphates": 0.66,
    "alcohol": 10.4,
}


# ---------------------------------------------------------
# Load saved artifacts
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    reg_path = MODEL_DIR / "rf_regressor.pkl"
    clf_path = MODEL_DIR / "rf_classifier.pkl"
    features_path = MODEL_DIR / "feature_names.pkl"
    metrics_path = OUTPUT_DIR / "model_metrics.json"

    missing = [
        str(path.relative_to(BASE_DIR))
        for path in (reg_path, clf_path, features_path, metrics_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "The following project files are missing: " + ", ".join(missing)
        )

    regressor = joblib.load(reg_path)
    classifier = joblib.load(clf_path)
    feature_names = joblib.load(features_path)

    with open(metrics_path, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    return regressor, classifier, feature_names, metrics


try:
    rf_regressor, rf_classifier, feature_names, model_metrics = load_artifacts()
    artifacts_loaded = True
    load_error = None
except Exception as exc:
    artifacts_loaded = False
    load_error = str(exc)


# ---------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------
def quality_category(score):
    """Use the same category boundaries as train.py."""
    if score <= 5:
        return "Low"
    if score == 6:
        return "Medium"
    return "High"


def make_input_frame(values):
    """Build a DataFrame in exactly the feature order used for training."""
    return pd.DataFrame(
        [[values[name] for name in feature_names]],
        columns=feature_names,
    )


def show_metric_card(label, value, help_text=None):
    st.metric(label=label, value=value, help=help_text)


# ---------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------
st.sidebar.title("🍷 Wine Quality AI")
st.sidebar.caption("Machine Learning Prediction System")
page = st.sidebar.radio(
    "Navigate",
    ["Home Dashboard", "Predict Quality", "Model Performance", "Feature Importance"],
)
st.sidebar.divider()
st.sidebar.caption("Model: Random Forest")
st.sidebar.caption("Dataset: Red Wine Quality")


# ---------------------------------------------------------
# Artifact loading warning
# ---------------------------------------------------------
if not artifacts_loaded:
    st.error("The trained model files could not be loaded.")
    st.code(load_error)
    st.info(
        "Check that app.py is in the same project folder as train.py, and that "
        "the models/ and outputs/ folders contain the files created by train.py."
    )
    st.stop()


# ---------------------------------------------------------
# Home dashboard
# ---------------------------------------------------------
if page == "Home Dashboard":
    st.title("🍷 Wine Quality Prediction Dashboard")
    st.write(
        "Explore wine chemical properties, predict a numerical quality score, "
        "and classify the sample as Low, Medium, or High quality."
    )

    regression = model_metrics.get("regression", {})
    classification = model_metrics.get("classification", [])

    rf_class_row = next(
        (row for row in classification if row.get("Model") == "Random Forest"),
        None,
    )

    st.subheader("Model at a glance")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        show_metric_card("Regression R²", f"{regression.get('R2', 0):.3f}")
    with col2:
        show_metric_card("Regression MAE", f"{regression.get('MAE', 0):.3f}")
    with col3:
        accuracy = rf_class_row.get("Accuracy", 0) if rf_class_row else 0
        show_metric_card("Classification accuracy", f"{accuracy:.1%}")
    with col4:
        show_metric_card("Input features", len(feature_names))

    st.subheader("What this application does")
    a, b, c = st.columns(3)
    with a:
        st.markdown("### 🧪 Chemical inputs")
        st.write("Enter 11 physicochemical properties of a red wine sample.")
    with b:
        st.markdown("### 🎯 Quality prediction")
        st.write("Use the saved Random Forest models for score and category predictions.")
    with c:
        st.markdown("### 📊 Model insights")
        st.write("Review evaluation metrics and the features used by the models.")

    st.info(
        "This is an educational machine-learning project. Predictions are estimates "
        "from the training dataset, not professional wine-tasting assessments."
    )


# ---------------------------------------------------------
# Prediction page
# ---------------------------------------------------------
elif page == "Predict Quality":
    st.title("🧪 Predict Wine Quality")
    st.write(
        "Enter the chemical properties below. The form starts with representative "
        "values; change them to match the wine sample you want to evaluate."
    )

    with st.form("wine_prediction_form"):
        st.subheader("Wine chemical properties")

        # Two-column layout keeps the form compact.
        left, right = st.columns(2)
        values = {}

        for index, feature in enumerate(feature_names):
            column = left if index % 2 == 0 else right
            with column:
                default = DEFAULT_VALUES.get(feature, 0.0)
                if feature == "density":
                    values[feature] = st.number_input(
                        feature.title(),
                        min_value=0.0,
                        max_value=2.0,
                        value=float(default),
                        step=0.0001,
                        format="%.4f",
                    )
                elif feature in ("pH",):
                    values[feature] = st.number_input(
                        feature,
                        min_value=0.0,
                        max_value=14.0,
                        value=float(default),
                        step=0.01,
                        format="%.2f",
                    )
                elif feature in ("chlorides",):
                    values[feature] = st.number_input(
                        feature.title(),
                        min_value=0.0,
                        max_value=1.0,
                        value=float(default),
                        step=0.001,
                        format="%.3f",
                    )
                else:
                    values[feature] = st.number_input(
                        feature.title(),
                        min_value=0.0,
                        max_value=500.0,
                        value=float(default),
                        step=0.1,
                        format="%.2f",
                    )

        submitted = st.form_submit_button(
            "Predict Wine Quality",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_df = make_input_frame(values)

        predicted_score = float(rf_regressor.predict(input_df)[0])
        predicted_class = str(rf_classifier.predict(input_df)[0])
        rounded_score = int(np.clip(np.rint(predicted_score), 0, 10))
        score_category = quality_category(rounded_score)

        st.divider()
        st.subheader("Prediction results")

        score_col, class_col, rule_col = st.columns(3)
        with score_col:
            st.metric("Predicted quality score", f"{predicted_score:.2f} / 10")
        with class_col:
            st.metric("Random Forest category", predicted_class)
        with rule_col:
            st.metric("Category from rounded score", score_category)

        if predicted_class == "High":
            st.success("The classification model predicts High wine quality.")
        elif predicted_class == "Medium":
            st.info("The classification model predicts Medium wine quality.")
        else:
            st.warning("The classification model predicts Low wine quality.")

        st.caption(
            "The regression score and classifier category come from two separately "
            "trained models, so their outputs may not always correspond exactly."
        )

        chart_data = pd.DataFrame(
            {
                "Measure": ["Predicted score", "Rounded score"],
                "Value": [predicted_score, rounded_score],
            }
        )
        fig = px.bar(
            chart_data,
            x="Measure",
            y="Value",
            text="Value",
            range_y=[0, 10],
            title="Predicted wine quality score",
        )
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        st.plotly_chart(fig, width='stretch')

        with st.expander("Review submitted chemical properties"):
            st.dataframe(
                input_df.T.rename(columns={0: "Input value"}),
                use_container_width=True,
            )


# ---------------------------------------------------------
# Model performance page
# ---------------------------------------------------------
elif page == "Model Performance":
    st.title("📊 Model Performance Dashboard")
    st.write("Evaluation results calculated by train.py on the held-out test data.")

    regression = model_metrics.get("regression", {})
    classification = pd.DataFrame(model_metrics.get("classification", []))

    st.subheader("Random Forest regression")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        show_metric_card("MAE", f"{regression.get('MAE', 0):.4f}")
    with r2:
        show_metric_card("MSE", f"{regression.get('MSE', 0):.4f}")
    with r3:
        show_metric_card("RMSE", f"{regression.get('RMSE', 0):.4f}")
    with r4:
        show_metric_card("R² score", f"{regression.get('R2', 0):.4f}")

    st.caption(
        "For MAE, MSE, and RMSE, lower values are generally better. "
        "For R², values closer to 1 indicate a better fit."
    )

    st.divider()
    st.subheader("Classification model comparison")

    if not classification.empty:
        display_columns = [
            col for col in
            ["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
            if col in classification.columns
        ]
        st.dataframe(
            classification[display_columns].style.format(
                {col: "{:.2%}" for col in display_columns if col != "Model"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        if "Accuracy" in classification.columns:
            fig = px.bar(
                classification.sort_values("Accuracy", ascending=False),
                x="Model",
                y="Accuracy",
                text="Accuracy",
                title="Classification accuracy by model",
                range_y=[0, 1],
            )
            fig.update_traces(texttemplate="%{text:.1%}", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

        if "F1 Score" in classification.columns:
            f1_fig = px.bar(
                classification.sort_values("F1 Score", ascending=False),
                x="Model",
                y="F1 Score",
                text="F1 Score",
                title="Weighted F1 score by model",
                range_y=[0, 1],
            )
            f1_fig.update_traces(texttemplate="%{text:.1%}", textposition="outside")
            st.plotly_chart(f1_fig, use_container_width=True)
    else:
        st.warning("Classification comparison data was not found in model_metrics.json.")


# ---------------------------------------------------------
# Feature importance page
# ---------------------------------------------------------
elif page == "Feature Importance":
    st.title("🔍 Feature Importance")
    st.write(
        "Feature importance indicates how much each feature contributes to the "
        "Random Forest's decision-making across its trees."
    )

    tab_reg, tab_clf = st.tabs(
        ["Regression model", "Classification model"]
    )

    with tab_reg:
        importances = getattr(rf_regressor, "feature_importances_", None)
        if importances is not None:
            importance_df = pd.DataFrame(
                {"Feature": feature_names, "Importance": importances}
            ).sort_values("Importance", ascending=False)

            fig = px.bar(
                importance_df.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Random Forest regression feature importance",
                text="Importance",
            )
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(importance_df, use_container_width=True, hide_index=True)
        else:
            st.warning("The regression model does not expose feature_importances_.")

    with tab_clf:
        importances = getattr(rf_classifier, "feature_importances_", None)
        if importances is not None:
            importance_df = pd.DataFrame(
                {"Feature": feature_names, "Importance": importances}
            ).sort_values("Importance", ascending=False)

            fig = px.bar(
                importance_df.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Random Forest classification feature importance",
                text="Importance",
            )
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(importance_df, use_container_width=True, hide_index=True)
        else:
            st.warning("The classifier does not expose feature_importances_.")


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.sidebar.divider()
st.sidebar.caption("Wine Quality Prediction | Random Forest")
