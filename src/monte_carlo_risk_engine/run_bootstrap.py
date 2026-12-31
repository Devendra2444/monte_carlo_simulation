
import numpy as np
import pandas as pd

from src.monte_carlo_risk_engine.config import (
    CONFIG,
    PROCESSED_DATA_DIR,
    RESULTS_DIR
)

from src.monte_carlo_risk_engine.bootstrap_simulator import (
    simulate_historical_bootstrap,
    validate_bootstrap_paths
)

from src.monte_carlo_risk_engine.risk_metrics import (
    calculate_risk_metrics,
    print_risk_report
)


def main():

    print("INITIALIZING HISTORICAL BOOTSTRAP ENGINE...")

    # STEP 1: Load historical log returns
    returns_path = PROCESSED_DATA_DIR / "log_returns.csv"

    returns_df = pd.read_csv(
        returns_path,
        index_col=0,
        parse_dates=True
    )

    historical_returns = returns_df[CONFIG.ticker].dropna().to_numpy()

    # STEP 2: Load latest initial price
    ticker_filename = CONFIG.ticker.replace(".", "_")

    price_path = (
        PROCESSED_DATA_DIR
        / f"{ticker_filename}_prices.csv"
    )

    prices = pd.read_csv(price_path)

    initial_price = float(prices["close"].iloc[-1])

    # STEP 3: Run bootstrap simulation
    price_paths = simulate_historical_bootstrap(
        initial_price=initial_price,
        historical_log_returns=historical_returns,
        num_steps=CONFIG.trading_days,
        num_simulations=CONFIG.num_simulations,
        seed=CONFIG.random_seed
    )

    # STEP 4: Validate simulation
    validate_bootstrap_paths(price_paths)

    # STEP 5: Extract final prices
    final_prices = price_paths[-1, :]

    print("\nHISTORICAL BOOTSTRAP REPORT")
    print("=" * 55)

    print(f"Asset: {CONFIG.ticker}")
    print(f"Initial price: ₹{initial_price:.2f}")
    print(f"Historical observations: {len(historical_returns)}")
    print(f"Trading days: {CONFIG.trading_days}")
    print(f"Simulations: {CONFIG.num_simulations:,}")

    print(f"\nMean final price: ₹{np.mean(final_prices):.2f}")
    print(f"Median final price: ₹{np.median(final_prices):.2f}")

    print(f"5th percentile: ₹{np.percentile(final_prices, 5):.2f}")
    print(f"95th percentile: ₹{np.percentile(final_prices, 95):.2f}")

    print("\nPrice path shape:", price_paths.shape)
    print("Bootstrap validation: PASSED")

    # STEP 6: Calculate risk metrics
    metrics = calculate_risk_metrics(
        initial_price=initial_price,
        final_prices=final_prices,
        confidence_level=CONFIG.confidence_level
    )

    print_risk_report(metrics)

    # STEP 7: Save results
    np.save(
        RESULTS_DIR / "bootstrap_price_paths.npy",
        price_paths
    )

    pd.DataFrame({
        "final_price": final_prices
    }).to_csv(
        RESULTS_DIR / "bootstrap_final_prices.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "bootstrap_risk_report.csv",
        index=False
    )

    print("\nBootstrap results saved successfully.")


if __name__ == "__main__":
    main()
