# app.py

import streamlit as st
import yfinance as yf
import pickle
import pandas as pd

# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(page_title="📈 Stock Predictor", layout="centered")

# Dark UI style
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#0f172a,#020617);
    color:white;
}
.title {
    font-size:36px;
    text-align:center;
    font-weight:bold;
}
.glass {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(10px);
    padding:20px;
    border-radius:15px;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = pickle.load(open("stock_model.pkl", "rb"))

# -----------------------------
# HEADER
# -----------------------------
st.markdown('<div class="title">📈 AI Stock Price Prediction</div>', unsafe_allow_html=True)
st.write("")

st.markdown('<div class="glass">', unsafe_allow_html=True)

# Stock input
ticker = st.text_input("Enter Stock Symbol (Example: AAPL)", "AAPL")

if st.button("Predict"):

    # Fetch stock data
    df = yf.download(ticker, start="2023-01-01")

    st.write("### 📊 Recent Stock Data")
    st.line_chart(df["Close"])

    # Prediction
    last_price = df["Close"].iloc[-1]
    next_price = model.predict([[last_price]])[0]

    st.success(f"💰 Last Price: {round(last_price,2)}")
    st.info(f"🔮 Predicted Next Price: {round(next_price,2)}")

st.markdown('</div>', unsafe_allow_html=True)
