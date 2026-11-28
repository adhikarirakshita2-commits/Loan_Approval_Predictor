"""
LOAN APPROVAL PREDICTOR - the screen (browser app).
Run with:   streamlit run app.py

Tab 1  Predict            : type in an applicant's details, get the result
Tab 2  Data Analysis      : graphs that change when you change the filters
Tab 3  Model Performance  : pick a model / test size / threshold and watch the
                            numbers and graphs update straight away

The machine learning code lives in loan_model.py (read that file first).
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from loan_model import (ALL_FEATURES, DATA_PATH, MODEL_NAMES, TARGET, clean_data,
                        evaluate, important_features, load_data, predict_one,
                        split_data, train_model)

GREEN, RED = "#2E8B57", "#D1495B"
STATUS_NAMES = {1: "Approved", 0: "Rejected"}

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")
st.title("🏦 Loan Approval Predictor")
st.caption("Machine Learning Lab Project  |  Logistic Regression & Decision Tree")

if not DATA_PATH.exists():
    st.error(f"Dataset not found. Put loan_data.csv next to app.py ({DATA_PATH}).")
    st.stop()


# ----------------------------------------------------------------------------
# Helper functions. "cache" means: do the work once, then remember the answer,
# so the page stays fast when you move a slider.
# ----------------------------------------------------------------------------
@st.cache_data
def get_data():
    return clean_data(load_data())


@st.cache_resource
def get_model(name, test_size, tree_depth):
    """Trains a model and returns it together with its test data and test predictions."""
    X_train, X_test, y_train, y_test = split_data(get_data(), test_size)
    model = train_model(X_train, y_train, name, tree_depth)
    probability = model.predict_proba(X_test)[:, 1]      # chance of approval for each test applicant
    return model, y_test, probability


data = get_data()
tab_predict, tab_data, tab_model = st.tabs(["🔮 Predict", "📊 Data Analysis", "✅ Model Performance"])

# ============================================================================
# TAB 1 - PREDICT
# ============================================================================
with tab_predict:
    st.subheader("Enter applicant details")
    model_choice = st.selectbox("Model to use", MODEL_NAMES, key="predict_model")

    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.number_input("Dependents (enter 3 for '3+')", 0, 3, 0)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    with col2:
        self_employed = st.selectbox("Self employed", ["No", "Yes"])
        applicant_income = st.number_input("Applicant monthly income (Rs.)", 0, 1_000_000, 5000, step=500)
        coapplicant_income = st.number_input("Co-applicant monthly income (Rs.)", 0, 1_000_000, 0, step=500)
        property_area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
    with col3:
        loan_amount = st.number_input("Loan amount (in thousands, 150 = Rs.1,50,000)", 1, 10_000, 150)
        loan_term = st.number_input("Loan term (months, 360 = 30 years)", 12, 600, 360)
        credit = st.selectbox("Credit history meets guidelines?", ["Yes", "No"])

    if st.button("Predict", type="primary"):
        model, _, _ = get_model(model_choice, 0.2, 4)
        details = {
            "Gender": gender, "Married": married, "Dependents": dependents,
            "Education": education, "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income, "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount, "Loan_Amount_Term": loan_term,
            "Credit_History": 1.0 if credit == "Yes" else 0.0, "Property_Area": property_area,
        }
        chance = predict_one(model, details)
        if chance >= 0.5:
            st.success("Loan status: APPROVED")
        else:
            st.error("Loan status: REJECTED")
        st.metric("Approval probability", f"{chance:.1%}")
        st.progress(float(chance))
        st.caption("Decision-support / educational tool only, not a bank's formal decision.")

# ============================================================================
# TAB 2 - DATA ANALYSIS (graphs change with the filters)
# ============================================================================
with tab_data:
    st.subheader("Explore the data")

    # --- filters
    f1, f2, f3 = st.columns(3)
    areas = f1.multiselect("Property area", sorted(data["Property_Area"].unique()),
                           default=sorted(data["Property_Area"].unique()))
    educations = f2.multiselect("Education", sorted(data["Education"].unique()),
                                default=sorted(data["Education"].unique()))
    low, high = int(data["ApplicantIncome"].min()), int(data["ApplicantIncome"].max())
    income_range = f3.slider("Applicant income (Rs.)", low, high, (low, high))

    # --- keep only the rows that match the filters
    shown = data[data["Property_Area"].isin(areas)
                 & data["Education"].isin(educations)
                 & data["ApplicantIncome"].between(income_range[0], income_range[1])]
    shown = shown.assign(Status=shown[TARGET].map(STATUS_NAMES))

    if shown.empty:
        st.warning("No applicants match these filters.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Applicants", len(shown))
        k2.metric("Approval rate", f"{shown[TARGET].mean():.1%}")
        k3.metric("Average loan amount", f"{shown['LoanAmount'].mean():.0f}k")

        left, right = st.columns(2)

        # graph 1: how many approved vs rejected
        counts = shown["Status"].value_counts().reset_index()
        counts.columns = ["Status", "Applicants"]
        fig = px.bar(counts, x="Status", y="Applicants", color="Status", text="Applicants",
                     color_discrete_map={"Approved": GREEN, "Rejected": RED},
                     title="Approved vs Rejected")
        left.plotly_chart(fig, use_container_width=True)

        # graph 2: approval rate for the column you choose
        column = right.selectbox("Approval rate by…", ["Credit_History", "Property_Area", "Married",
                                                       "Education", "Gender", "Self_Employed", "Dependents"])
        rate = shown.groupby(column)[TARGET].mean().mul(100).round(1).reset_index()
        fig = px.bar(rate, x=column, y=TARGET, text=TARGET, title=f"Approval rate (%) by {column}",
                     labels={TARGET: "Approval rate (%)"})
        fig.update_xaxes(type="category")
        right.plotly_chart(fig, use_container_width=True)

        # graph 3 and 4: a number column you choose, split by status
        number = st.selectbox("Look at…", ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                                           "Loan_Amount_Term"])
        left, right = st.columns(2)
        fig = px.histogram(shown, x=number, color="Status", barmode="overlay", opacity=0.7,
                           color_discrete_map={"Approved": GREEN, "Rejected": RED},
                           title=f"{number} (histogram)")
        left.plotly_chart(fig, use_container_width=True)
        fig = px.box(shown, x="Status", y=number, color="Status",
                     color_discrete_map={"Approved": GREEN, "Rejected": RED},
                     title=f"{number} (box plot)")
        right.plotly_chart(fig, use_container_width=True)

        # graph 5: which columns are related to each other
        numbers_only = shown.select_dtypes("number").corr().round(2)
        fig = px.imshow(numbers_only, text_auto=True, color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Correlation heatmap")
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# TAB 3 - MODEL PERFORMANCE (numbers and graphs change with the controls)
# ============================================================================
with tab_model:
    st.subheader("How good is the model on unseen applicants?")

    c1, c2, c3, c4 = st.columns(4)
    model_name = c1.selectbox("Model", MODEL_NAMES, key="perf_model")
    test_size = c2.slider("Test data size", 0.10, 0.40, 0.20, 0.05,
                          help="Share of applicants kept aside for testing.")
    threshold = c3.slider("Approval threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Approve when probability is at least this value.")
    tree_depth = 4
    if model_name == "Decision Tree":
        tree_depth = c4.slider("Tree depth", 1, 10, 4, help="Deeper = more complex tree.")

    model, y_test, probability = get_model(model_name, round(test_size, 2), tree_depth)
    result = evaluate(y_test, probability, threshold)
    st.caption(f"Tested on {len(y_test)} applicants the model has never seen.")

    # --- the five numbers
    columns = st.columns(5)
    for column, metric in zip(columns, ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]):
        column.metric(metric, f"{result[metric]:.3f}" if metric == "ROC-AUC" else f"{result[metric]:.1%}")

    left, right = st.columns(2)

    # graph 1: confusion matrix
    fig = px.imshow(result["Confusion matrix"], text_auto=True, color_continuous_scale="Blues",
                    x=["Rejected", "Approved"], y=["Rejected", "Approved"],
                    labels=dict(x="Predicted", y="Actual", color="Applicants"),
                    title="Confusion matrix")
    left.plotly_chart(fig, use_container_width=True)

    # graph 2: ROC curve, the red dot is the current threshold
    from sklearn.metrics import roc_curve
    false_pos, true_pos, _ = roc_curve(y_test, probability)
    tn, fp, fn, tp = result["Confusion matrix"].ravel()
    fig = go.Figure()
    fig.add_scatter(x=false_pos, y=true_pos, mode="lines", name="Model")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(dash="dash"))
    fig.add_scatter(x=[fp / (fp + tn)], y=[tp / (tp + fn)], mode="markers", name="Current threshold",
                    marker=dict(color=RED, size=14))
    fig.update_layout(title=f"ROC curve (AUC = {result['ROC-AUC']:.3f})",
                      xaxis_title="False positive rate", yaxis_title="True positive rate")
    right.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)

    # graph 3: both models side by side (same test size and threshold)
    rows = []
    for name in MODEL_NAMES:
        _, y_t, proba = get_model(name, round(test_size, 2), tree_depth)
        scores = evaluate(y_t, proba, threshold)
        for metric in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
            rows.append({"Model": name, "Metric": metric, "Score": scores[metric]})
    fig = px.bar(pd.DataFrame(rows), x="Metric", y="Score", color="Model", barmode="group",
                 title="Model comparison")
    left.plotly_chart(fig, use_container_width=True)

    # graph 4: which inputs matter most
    table = important_features(model).tail(12)
    if model_name == "Logistic Regression":
        colors = [GREEN if s > 0 else RED for s in table["Score"]]
        title = "Top factors (green = helps approval, red = hurts approval)"
    else:
        colors = GREEN
        title = "Top factors (importance)"
    fig = go.Figure(go.Bar(x=table["Score"], y=table["Feature"], orientation="h", marker_color=colors))
    fig.update_layout(title=title)
    right.plotly_chart(fig, use_container_width=True)
