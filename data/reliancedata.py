import yfinance as yf

ticker = "RELIANCE.NS"
data = yf.download(
    ticker,
    period="2y",
    interval="1d",
    auto_adjust=True
)
print(data.head())
print(data.tail())