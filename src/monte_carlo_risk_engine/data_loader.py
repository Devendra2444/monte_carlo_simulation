import yfinance as yf
import pandas as pd
from src.monte_carlo_risk_engine.config import (CONFIG,RAW_DATA_DIR,PROCESSED_DATA_DIR)

def download_stock_data():
    print("Downloading stock data for ticker...")
    data = yf.download(
        CONFIG.ticker,
        period=CONFIG.period,
        interval=CONFIG.interval,
        auto_adjust=CONFIG.auto_adjust,
        progress=False
    )
    if data.empty:
        raise ValueError(f"Market data download returned empty data.")

    if isinstance(data.columns, pd.MultiIndex):
        close = data['Close']
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
    else:
        close = data["Close"]

    # Standardize dataset
    prices = close.rename("close").to_frame()
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "date"

    # Data Validation
    if prices.index.has_duplicates:
        raise ValueError("Duplicate dates found in the market data.")
    prices = prices.sort_index()

    if (prices["close"] <= 0).any():
        raise ValueError("Negative or zero prices found in the market data.")
    if prices["close"].isna().any():
        raise ValueError("Missing closing prices found in the market data.")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("Dates are not in chronological order.")

    # Save raw data
    ticker_filename = CONFIG.ticker.replace(".", "_")

    raw_path = RAW_DATA_DIR / f"{ticker_filename}_raw.csv"
    data.to_csv(raw_path)

    # Save processed data
    processed_path = PROCESSED_DATA_DIR / f"{ticker_filename}_prices.csv"
    prices.to_csv(processed_path)

    # Display data quality report
    print("\nMARKET DATA REPORT")
    print("-----------------------------")

    print(f"Ticker: {CONFIG.ticker}")
    print(f"Observations: {len(prices)}")
    print(f"First date: {prices.index.min()}")
    print(f"Last date: {prices.index.max()}")
    print(f"Latest price: ₹{prices['close'].iloc[-1]:.2f}")

    print(f"\nMissing values: {prices.isna().sum().sum()}")
    print(f"Duplicate dates: {prices.index.duplicated().sum()}")

    print("\nSaved processed data:", processed_path)

    return prices


if __name__ == "__main__":
    market_data = download_stock_data()

    print("\nFirst five observations:")
    print(market_data.head())

    print("\nLast five observations:")
    print(market_data.tail())
