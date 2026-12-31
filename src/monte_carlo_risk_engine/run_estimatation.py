
from src.monte_carlo_risk_engine.config import (
    CONFIG,
    PROCESSED_DATA_DIR
)

from src.monte_carlo_risk_engine.estimators import (
    calculate_log_returns,
    estimate_asset_statistics,
    calculate_covariance,
    calculate_correlation,
    print_statistics
)

import pandas as pd


def main():

    # STEP 1: Load processed market prices

    ticker_filename = CONFIG.ticker.replace(".", "_")

    price_path = (
        PROCESSED_DATA_DIR
        / f"{ticker_filename}_prices.csv"
    )

    prices = pd.read_csv(
        price_path,
        index_col="date",
        parse_dates=True
    )

    prices = prices[["close"]]

    prices.columns = [CONFIG.ticker]

    # STEP 2: Calculate log returns

    log_returns = calculate_log_returns(prices)

    # STEP 3: Estimate asset statistics

    statistics = estimate_asset_statistics(log_returns)

    print_statistics(statistics)

    # STEP 4: Calculate covariance and correlation

    covariance = calculate_covariance(log_returns)

    correlation = calculate_correlation(log_returns)

    print("\nANNUALIZED COVARIANCE MATRIX")
    print(covariance)

    print("\nCORRELATION MATRIX")
    print(correlation)

    # STEP 5: Save estimation results

    log_returns.to_csv(
        PROCESSED_DATA_DIR / "log_returns.csv"
    )

    covariance.to_csv(
        PROCESSED_DATA_DIR / "covariance_matrix.csv"
    )

    correlation.to_csv(
        PROCESSED_DATA_DIR / "correlation_matrix.csv"
    )

    print("\nEstimation results saved successfully.")


if __name__ == "__main__":
    main()
