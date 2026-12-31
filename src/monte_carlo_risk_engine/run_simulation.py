
import numpy as np
import pandas as pd

from src.monte_carlo_risk_engine.config import (
    CONFIG,
    PROCESSED_DATA_DIR,
    RESULTS_DIR
)

from src.monte_carlo_risk_engine.estimators import (
    calculate_log_returns,
    estimate_asset_statistics
)

from src.monte_carlo_risk_engine.random_generator import (
    generate_standard_normal_shocks
)

from src.monte_carlo_risk_engine.gbm_simulator import (
    simulate_gbm_paths,
    validate_price_paths
)


def main():

    print("INITIALIZING GBM SIMULATION ENGINE...")

    # STEP 1: Load historical prices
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

    initial_price = float(prices.iloc[-1, 0])

    # STEP 2: Estimate statistical parameters
    log_returns = calculate_log_returns(prices)

    statistics = estimate_asset_statistics(log_returns)

    asset_stats = statistics[CONFIG.ticker]

    # STEP 3: Generate random shocks
    shocks = generate_standard_normal_shocks(
        num_steps=CONFIG.trading_days,
        num_simulations=CONFIG.num_simulations,
        num_assets=1,
        seed=CONFIG.random_seed
    )

    # STEP 4: Simulate GBM price paths
    price_paths = simulate_gbm_paths(
        initial_price=initial_price,
        mean_daily_log_return=asset_stats.mean_daily_log_return,
        daily_volatility=asset_stats.daily_volatility,
        shocks=shocks
    )

    # STEP 5: Validate simulation
    validate_price_paths(price_paths)

    # STEP 6: Extract final simulated prices
    final_prices = price_paths[-1, :]

    # STEP 7: Calculate basic simulation statistics
    print("\nGBM SIMULATION REPORT")
    print("=" * 55)

    print(f"Asset: {CONFIG.ticker}")
    print(f"Initial price: ₹{initial_price:.2f}")

    print(f"Trading days: {CONFIG.trading_days}")
    print(f"Simulations: {CONFIG.num_simulations:,}")

    print(f"\nMean final price: ₹{np.mean(final_prices):.2f}")
    print(f"Median final price: ₹{np.median(final_prices):.2f}")

    print(
        f"5th percentile: ₹{np.percentile(final_prices, 5):.2f}"
    )

    print(
        f"95th percentile: ₹{np.percentile(final_prices, 95):.2f}"
    )

    print(f"\nMinimum final price: ₹{np.min(final_prices):.2f}")
    print(f"Maximum final price: ₹{np.max(final_prices):.2f}")

    print("\nPrice path shape:", price_paths.shape)
    print("Simulation validation: PASSED")

    # STEP 8: Save simulation results
    np.save(
        RESULTS_DIR / "gbm_price_paths.npy",
        price_paths
    )

    pd.DataFrame({
        "final_price": final_prices
    }).to_csv(
        RESULTS_DIR / "gbm_final_prices.csv",
        index=False
    )

    print("\nSimulation results saved successfully.")


if __name__ == "__main__":
    main()
