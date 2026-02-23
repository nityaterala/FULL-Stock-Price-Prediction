# model.py

import yfinance as yf
import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

# Download stock data (Apple example)
df = yf.download("AAPL", start="2022-01-01")

# Prepare data
df["Prediction"] = df["Close"].shift(-1)
df = df.dropna()

X = df[["Close"]]
y = df["Prediction"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("stock_model.pkl", "wb"))

print("Model trained and saved!")
