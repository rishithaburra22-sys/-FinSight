
import streamlit as st
import pandas as pd
import sqlite3
import joblib
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="FinSight",
    page_icon="🏦",
    layout="wide"
)

# Load trained ML model
@st.cache_resource
def load_model():
    return joblib.load("finsight_fraud_model[1].pkl")

model = load_model()

# Database connection
def get_connection():
    return sqlite3.connect("finsight_app.db")

# Create transaction table
def create_table():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS app_transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            amount REAL,
            transaction_type TEXT,
            location TEXT,
            hour INTEGER,
            prediction TEXT,
            fraud_probability REAL,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

create_table()

# Website heading
st.title("🏦 FinSight")
st.subheader("Banking Fraud Detection & Financial Analytics")

st.write(
    "Analyze banking transactions and identify "
    "potentially fraudulent activity using Machine Learning."
)

# Sidebar navigation
page = st.sidebar.selectbox(
    "Navigation",
    ["Dashboard", "Fraud Detection", "Transaction History"]
)

# Dashboard
if page == "Dashboard":

    st.header("Financial Dashboard")

    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM app_transactions",
        conn
    )

    conn.close()

    total = len(df)

    fraud_count = (
        (df["prediction"] == "Potential Fraud").sum()
        if total > 0 else 0
    )

    normal_count = total - fraud_count

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", total)
    col2.metric("Potential Fraud", fraud_count)
    col3.metric("Normal Transactions", normal_count)

    if total > 0:
        st.subheader("Transaction Overview")

        chart_data = pd.DataFrame({
            "Category": ["Potential Fraud", "Normal"],
            "Count": [fraud_count, normal_count]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

        st.subheader("Recent Transactions")
        st.dataframe(df.tail(10), use_container_width=True)

    else:
        st.info(
            "No transactions yet. Go to Fraud Detection "
            "to test your first transaction."
        )

# Fraud Detection
elif page == "Fraud Detection":

    st.header("Check a Bank Transaction")

    with st.form("fraud_form"):

        amount = st.number_input(
            "Transaction Amount (₹)",
            min_value=1.0,
            value=5000.0
        )

        transaction_type = st.selectbox(
            "Transaction Type",
            ["Online", "ATM", "POS"]
        )

        location = st.text_input(
            "Transaction Location",
            value="Hyderabad"
        )

        hour = st.slider(
            "Transaction Hour",
            min_value=0,
            max_value=23,
            value=12
        )

        submitted = st.form_submit_button(
            "Predict Fraud"
        )

    if submitted:

        new_transaction = pd.DataFrame([{
            "Transaction_Amount": amount,
            "Transaction_Type": transaction_type,
            "Location": location,
            "Transaction_Hour": hour
        }])

        prediction = int(model.predict(new_transaction)[0])

        classes = list(model.classes_)
        fraud_index = classes.index(1)

        probability = model.predict_proba(
            new_transaction
        )[0][fraud_index]

        status = (
            "Potential Fraud"
            if prediction == 1
            else "Normal Transaction"
        )

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Potential Fraud Detected")
        else:
            st.success("✅ Normal Transaction")

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

        # Save result to database
        conn = get_connection()

        conn.execute("""
            INSERT INTO app_transactions
            (amount, transaction_type, location,
             hour, prediction, fraud_probability, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            amount,
            transaction_type,
            location,
            hour,
            status,
            float(probability),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        conn.commit()
        conn.close()

        st.caption(
            "Educational prediction using synthetic training data. "
            "Not a real banking fraud decision."
        )

# Transaction History
elif page == "Transaction History":

    st.header("Transaction History")

    conn = get_connection()

    history = pd.read_sql_query(
        "SELECT * FROM app_transactions ORDER BY id DESC",
        conn
    )

    conn.close()

    if history.empty:
        st.info("No transactions have been recorded yet.")
    else:
        st.dataframe(
            history,
            use_container_width=True
        )
