import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

#download relaince historical data

ticker = "RELIANCE.NS"
data = yf.download(
    ticker,
    period="2y",
    interval="1d",
    auto_adjust=True,
    progress=False
)
# remove multiindex level
if isinstance(data.columns,pd.MultiIndex):
    close = data['Close'].iloc[:, 0]
else:
    close = data["close"]
close = close.dropna()
# calculate simple returns
simple_returns = close.pct_change().dropna()
# calculate logarithmic returns
log_returns = np.log(close / close.shift(1)).dropna()

# volatility
vol = log_returns.std() * np.sqrt(252)  # Annualized volatility
# 5. Display results

print("\n========== STOCK PRICE DATA ==========")
print(close.head())

print("\n========== SIMPLE RETURNS ==========")
print(simple_returns.head())

print("\n========== LOG RETURNS ==========")
print(log_returns.head())

print("\n========== Volatility ==========")
print("Annualized Volatility:", vol)

print("\nTotal closing prices:", len(close))
print("Total daily returns:", len(log_returns))


# 6. Plot closing price

plt.figure(figsize=(12, 5))
plt.plot(close.index, close.values)
plt.title("Reliance Industries - Historical Closing Prices")
plt.xlabel("Date")
plt.ylabel("Adjusted Price (INR)")
plt.grid(True)
plt.tight_layout()
plt.show()

# 7. Plot logarithmic returns

plt.figure(figsize=(12, 5))
plt.plot(log_returns.index, log_returns.values)
plt.title("Reliance Industries - Daily Log Returns")
plt.xlabel("Date")
plt.ylabel("Log Return")
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot Volatility over time using a rolling window
rolling_vol = log_returns.rolling(window=30).std() * np.sqrt(252) * 100

plt.figure(figsize=(12, 5))
plt.plot(rolling_vol.index, rolling_vol.values, color="red", label="30-Day Annualized Volatility")
plt.title("Reliance Industries - 30-Day Rolling Volatility")
plt.xlabel("Date")
plt.ylabel("Volatility (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()