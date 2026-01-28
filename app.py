import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib
import numpy as np
from database import create_table, insert_prediction, fetch_all_predictions
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="Loan Default Prediction System", layout="wide")

# ---------- Setup ----------
create_table()
model = joblib.load("model/best_model.pkl")

with open("model/metrics.txt", "r") as f:
    metrics_text = f.read()

st.sidebar.title("Model Performance")
st.sidebar.text(metrics_text)
st.sidebar.image("screenshots/roc_curve.png", caption="ROC Curve")

st.title("Loan Default Prediction System")
fpr, tpr = np.load("model/roc_data.npy", allow_pickle=True)
st.subheader("ROC Curve (Test Dataset)")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=fpr, y=tpr, mode="lines", name="Model ROC", line=dict(color="#00E5FF", width=3)
))
fig.add_trace(go.Scatter(
    x=[0, 1], y=[0, 1], mode="lines", name="Random Guess", line=dict(color="gray", dash="dash")
))
fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                  title="ROC Curve - Loan Default Prediction", height=450, template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)
st.write("Enter applicant details to predict the probability of loan default.")

# ---------- User Input ----------
def user_input():
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        education_level = st.selectbox("Education Level", ["High School", "Graduate", "Postgraduate"])
        annual_income = st.number_input("Annual Income", 0)
        monthly_income = st.number_input("Monthly Income", 0)
        employment_status = st.selectbox("Employment Status", ["Employed", "Self-employed", "Unemployed"])
        debt_to_income_ratio = st.number_input("Debt to Income Ratio", 0.0, 1.0, 0.3)
        credit_score = st.number_input("Credit Score", 300, 900, 650)

    with col2:
        loan_amount = st.number_input("Loan Amount", 0)
        interest_rate = st.number_input("Interest Rate (%)", 0.0, 50.0, 10.0)
        loan_term = st.number_input("Loan Term (months)", 1, 360, 36)
        installment = st.number_input("Monthly Installment", 0)
        grade_subgrade = st.selectbox("Loan Grade + Subgrade", ["A1","A2","B1","B2","C1","C2","D1","D2"])
        loan_purpose = st.selectbox("Loan Purpose",
            ["debt_consolidation","credit_card","home_improvement","education","small_business","other"]
        )
        num_of_open_accounts = st.number_input("Open Accounts", 0)
        total_credit_limit = st.number_input("Total Credit Limit", 0)
        current_balance = st.number_input("Current Balance", 0)

        delinquency_history = st.selectbox("Delinquency History", ["No", "Yes"])
        delinquency_history = 1 if delinquency_history == "Yes" else 0

        public_records = st.number_input("Public Records", 0)
        num_of_delinquencies = st.number_input("Number of Delinquencies", 0)

    data = {
        "age": age,
        "gender": gender,
        "marital_status": marital_status,
        "education_level": education_level,
        "annual_income": annual_income,
        "monthly_income": monthly_income,
        "employment_status": employment_status,
        "debt_to_income_ratio": debt_to_income_ratio,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "loan_term": loan_term,
        "installment": installment,
        "grade_subgrade": grade_subgrade,
        "loan_purpose": loan_purpose,
        "num_of_open_accounts": num_of_open_accounts,
        "total_credit_limit": total_credit_limit,
        "current_balance": current_balance,
        "delinquency_history": delinquency_history,
        "public_records": public_records,
        "num_of_delinquencies": num_of_delinquencies
    }

    return pd.DataFrame([data])

input_df = user_input()

# ---------- Prediction ----------
if st.button("Predict Default Risk"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"High Risk of Default\nProbability: {probability:.2f}")
    else:
        st.success(f"Low Risk of Default\nProbability: {probability:.2f}")

    insert_prediction(input_df.iloc[0].to_dict(), int(prediction), float(probability))

    st.subheader("Input Summary")
    st.dataframe(input_df)

# ---------- Prediction History ----------
st.subheader("Prediction History")

rows = fetch_all_predictions()

if rows:
    df_hist = pd.DataFrame(rows, columns=[
        "ID","Age","Annual Income","Credit Score","Loan Amount","Loan Term",
        "Delinquency","Prediction","Probability","Timestamp"
    ])

    risk_filter = st.selectbox("Filter by Risk", ["All", "Low Risk", "High Risk"])
    filtered_df = df_hist.copy()

    if risk_filter == "High Risk":
        filtered_df = filtered_df[filtered_df["Prediction"] == 1]
    elif risk_filter == "Low Risk":
        filtered_df = filtered_df[filtered_df["Prediction"] == 0]

    st.dataframe(filtered_df)

    if st.button("Export History to CSV"):
        filtered_df.to_csv("prediction_history.csv", index=False)
        st.success("prediction_history.csv saved")
else:
    st.info("No predictions yet.")

# ---------- Analytics ----------
st.subheader("Analytics Dashboard")

if rows:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Predictions", len(df_hist))
    col2.metric("Default Rate %", f"{df_hist['Prediction'].mean()*100:.2f}")
    col3.metric("Avg Loan Amount", f"{df_hist['Loan Amount'].mean():.0f}")

    st.bar_chart(df_hist["Prediction"].value_counts())

# ---------- Confusion Matrix ----------
st.subheader("Confusion Matrix (Test Dataset)")
try:
    cm = np.load("model/confusion_matrix.npy")
    labels = ["No Default", "Default"]

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        text=cm,
        texttemplate="%{text}",
        colorscale="Blues"
    ))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", height=450)
    st.plotly_chart(fig, use_container_width=True)
except:
    st.info("Run train_model.py to generate confusion matrix.")

# ---------- Feature Importance ----------
st.subheader("Feature Importance")

try:
    clf = model.named_steps["model"]
    if hasattr(clf, "feature_importnaces_"):
        importances = clf.feature_importances_
        st.bar_chart(importances[:15])
    else:
        st.info("Feature importance not supported for this model.")    
except Exception as e:
    st.warning("Feature importance unavailable.")