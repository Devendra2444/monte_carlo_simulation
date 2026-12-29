from pathlib import Path
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

data = yf.download("RELIANCE.NS",
                   period="2y",
                   interval="1d",
                   auto_adjust=True,
                   progress=False
)
if data.empty:
    raise ValueError("No historical stock data downloaded.")

# handle multiIndex col
if isinstance(data.columns, pd.MultiIndex):
    close = data['Close'].iloc[:, 0]
else:
    close = data["close"]
close = close.dropna()

log_returns = np.log(close / close.shift(1)).dropna()
daily_mean_return = log_returns.mean()
daily_vol = log_returns.std(ddof=1)  # ddof=1 means sample

initial_price = float(close.iloc[-1])

trading_days = 252
NUM_SIMULATIONS = 10000

rng = np.random.default_rng(seed=42)
# random shocks
random_shocks = rng.normal(
    loc=0,
    scale=1,
    size=(trading_days, NUM_SIMULATIONS)
)
# GBM Simulation

daily_log_changes = (
    daily_mean_return + daily_vol * random_shocks
)

price_paths = initial_price * np.exp(
    np.cumsum(daily_log_changes, axis=0)
)

# include today`s starting price
price_paths = np.vstack([
    np.full(NUM_SIMULATIONS, initial_price),
    price_paths
])

final_prices = price_paths[-1]

print("RELIANCE MONTE CARLO SIMULATION")
print("--------------------------------")
print(f"Starting price: ₹{initial_price:.2f}")
print(f"Daily mean log return: {daily_mean_return:.6%}")
print(f"Daily volatility: {daily_vol:.6%}")
print(f"Number of simulations: {NUM_SIMULATIONS}")
print(f"Simulation horizon: {trading_days} trading days")

print("\nONE-YEAR SIMULATED PRICE RESULTS")
print("--------------------------------")
print(f"Mean final price: ₹{np.mean(final_prices):.2f}")
print(f"Median final price: ₹{np.median(final_prices):.2f}")
print(f"5th percentile: ₹{np.percentile(final_prices, 5):.2f}")
print(f"95th percentile: ₹{np.percentile(final_prices, 95):.2f}")

# ----------------------------------
# STEP 8: Plot simulated paths
# ----------------------------------

plt.figure(figsize=(12, 6))

plt.plot(price_paths[:, :100], linewidth=0.7, alpha=0.5)

plt.title("Reliance Industries - GBM Monte Carlo Simulation")
plt.xlabel("Trading Days")
plt.ylabel("Simulated Stock Price (₹)")
plt.grid(True)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "gbm_simulation.png", dpi=150)
plt.show()

# ----------------------------------
# STEP 9: Plot final price distribution
# ----------------------------------

plt.figure(figsize=(10, 5))

plt.hist(final_prices, bins=60, density=True, alpha=0.7)

plt.title("Distribution of Simulated One-Year Prices")
plt.xlabel("Final Stock Price (₹)")
plt.ylabel("Probability Density")
plt.grid(True)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "final_price_distribution.png", dpi=150)
plt.show()

# Risk Analysis
# Calculate simulated percentage returns
simulated_returns = (final_prices / initial_price) - 1

# Calculate simulated profit/loss in rupees
simulated_pnl = final_prices - initial_price

# A. Probability of loss
probability_of_loss = np.mean(simulated_returns < 0) * 100

# B. Probability of a decline of 10% or more
probability_10pct_decline = (
    np.mean(simulated_returns <= -0.10) * 100
)

# C. Value at Risk at 95% confidence
fifth_percentile_pnl = np.percentile(simulated_pnl, 5)

var_95 = -fifth_percentile_pnl

# D. Conditional Value at Risk at 95% confidence
worst_5pct_losses = simulated_pnl[
    simulated_pnl <= fifth_percentile_pnl
]

cvar_95 = -np.mean(worst_5pct_losses)

# Display results
print("\nMONTE CARLO RISK ANALYSIS")
print("--------------------------------")

print(
    f"Probability of loss: "
    f"{probability_of_loss:.2f}%"
)

print(
    f"Probability of 10%+ decline: "
    f"{probability_10pct_decline:.2f}%"
)

print(
    f"VaR (95% confidence): "
    f"₹{var_95:.2f}"
)

print(
    f"VaR as percentage: "
    f"{(var_95 / initial_price) * 100:.2f}%"
)

print(
    f"CVaR (95% confidence): "
    f"₹{cvar_95:.2f}"
)
