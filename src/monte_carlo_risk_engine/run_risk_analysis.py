
import numpy as np

from src.monte_carlo_risk_engine.config import (
    CONFIG,
    RESULTS_DIR
)

from src.monte_carlo_risk_engine.risk_metrics import (
    calculate_risk_metrics,
    print_risk_report
)


def main():

    print("INITIALIZING RISK ANALYTICS ENGINE...")

    # STEP 1: Load simulated final prices
    final_prices = np.loadtxt(
        RESULTS_DIR / "gbm_final_prices.csv",
        delimiter=",",
        skiprows=1
    )

    # STEP 2: Load initial market price
    price_paths = np.load(
        RESULTS_DIR / "gbm_price_paths.npy"
    )

    initial_price = float(price_paths[0, 0])

    # STEP 3: Calculate risk metrics
    metrics = calculate_risk_metrics(
        initial_price=initial_price,
        final_prices=final_prices,
        confidence_level=CONFIG.confidence_level
    )

    # STEP 4: Display risk report
    print(f"\nAsset: {CONFIG.ticker}")
    print(f"Initial price: ₹{initial_price:.2f}")
    print(f"Simulations: {len(final_prices):,}")

    print_risk_report(metrics)

    # STEP 5: Save risk metrics
    output_path = RESULTS_DIR / "risk_report.csv"

    import pandas as pd

    pd.DataFrame([metrics]).to_csv(
        output_path,
        index=False
    )

    print("\nRisk report saved:", output_path)


if __name__ == "__main__":
    main()
