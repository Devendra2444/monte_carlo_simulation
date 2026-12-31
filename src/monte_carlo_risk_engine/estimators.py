from dataclasses import dataclass
import numpy as np
import pandas as pd


TRADING_DAYS = 252

@dataclass(frozen=True)
class AssetStatistics:
    mean_daily_log_return: float
    daily_volatility: float
    annualized_volatility: float
    annualized_gbm_drift: float

def calculate_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily log returns from closing prices.
    """

    if prices.empty:
        raise ValueError("Price data is empty.")
    if (prices <= 0).any().any():
        raise ValueError("Price must be Positive.")
    returns = np.log(prices / prices.shift(1))
    returns = returns.dropna()

    if returns.empty:
        raise ValueError("Not enough observations to calculate returns.")
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns contain non-finite values.")
    return returns

def estimate_asset_statistics(
    log_returns: pd.DataFrame
) -> dict[str, AssetStatistics]:
    """
    Estimate mean return, volatility and GBM drift
    for each asset.
    """

    statistics = {}

    for asset in log_returns.columns:

        daily_mean = log_returns[asset].mean()

        daily_volatility = log_returns[asset].std(ddof=1)

        annualized_volatility = (
            daily_volatility * np.sqrt(TRADING_DAYS)
        )

        annualized_variance = (
            daily_volatility ** 2 * TRADING_DAYS
        )

        # GBM drift parameter:
        # mu = annualized mean log return
        #      + 0.5 * annualized variance

        annualized_gbm_drift = (
            daily_mean * TRADING_DAYS
            + 0.5 * annualized_variance
        )

        statistics[asset] = AssetStatistics(
            mean_daily_log_return=float(daily_mean),
            daily_volatility=float(daily_volatility),
            annualized_volatility=float(annualized_volatility),
            annualized_gbm_drift=float(annualized_gbm_drift)
        )

    return statistics


def calculate_covariance(
    log_returns: pd.DataFrame
) -> pd.DataFrame:
    """
    Annualized covariance matrix.
    """

    return log_returns.cov() * TRADING_DAYS


def calculate_correlation(
    log_returns: pd.DataFrame
) -> pd.DataFrame:
    """
    Correlation matrix of daily log returns.
    """

    return log_returns.corr()


def print_statistics(
    statistics: dict[str, AssetStatistics]
) -> None:

    print("\nSTATISTICAL ESTIMATION REPORT")
    print("=" * 55)

    for asset, stats in statistics.items():

        print(f"\nAsset: {asset}")
        print("-" * 40)

        print(
            f"Mean daily log return: "
            f"{stats.mean_daily_log_return:.6%}"
        )

        print(
            f"Daily volatility: "
            f"{stats.daily_volatility:.6%}"
        )

        print(
            f"Annualized volatility: "
            f"{stats.annualized_volatility:.6%}"
        )

        print(
            f"Annualized GBM drift: "
            f"{stats.annualized_gbm_drift:.6%}"
        )
