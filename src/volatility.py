from pathlib import Path
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
# Get the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Get the results directory
RESULTS_DIR = BASE_DIR / "results"

# Create it if it doesn't exist
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ticker = "RELIANCE.NS"
data = yf.download(
    ticker,
    period="2y",
    interval="1d",
    auto_adjust=True,
    progress=False
)
# remove multiindex level
if isinstance(data.columns, pd.MultiIndex):
    close = data['Close'].iloc[:, 0]
else:
    close = data["close"]
close = close.dropna()

log_returns = np.log(close / close.shift(1)).dropna()
mean_daily_return = log_returns.mean()
daily_vol = log_returns.std(ddof=1) # ddof=1 means sample standard deviation

trading_days = 252
annual_vol = daily_vol * np.sqrt(trading_days)
annual_mean_return = mean_daily_return * trading_days

print(f"Observations: {len(log_returns)}")

print(f"Mean daily log return: {mean_daily_return:.6%}")

print(f"Daily volatility: {daily_vol:.6%}")

print(f"Annualized volatility: {annual_vol:.6%}")

print(f"Annualized historical log-return mean: {annual_mean_return:.6%}")


# rolling 21 days volatility
rolling_vol = (
    log_returns.rolling(window=21).std(ddof=1) * np.sqrt(252)
)
# STEP 9: Plot rolling volatility

plt.figure(figsize=(12, 5))

plt.plot(
    rolling_vol.index,
    rolling_vol.values
)

plt.title("Reliance - Rolling 21-Day Annualized Volatility")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility")
plt.grid(True)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "rolling_volatility.png", dpi=150)
plt.show()
