
import numpy as np


def simulate_historical_bootstrap(
    initial_price: float,
    historical_log_returns: np.ndarray,
    num_steps: int,
    num_simulations: int,
    seed: int = 42
) -> np.ndarray:
    """
    Simulate price paths by sampling historical log returns
    with replacement.
    """

    if initial_price <= 0:
        raise ValueError("Initial price must be positive.")

    if num_steps <= 0 or num_simulations <= 0:
        raise ValueError("Simulation dimensions must be positive.")

    if seed < 0:
        raise ValueError("Seed must be non-negative.")

    historical_log_returns = np.asarray(
        historical_log_returns,
        dtype=float
    ).reshape(-1)

    if historical_log_returns.size < 2:
        raise ValueError("Insufficient historical returns.")

    if not np.isfinite(historical_log_returns).all():
        raise ValueError("Invalid historical returns detected.")

    # Initialize reproducible random generator
    rng = np.random.default_rng(seed)

    # Randomly select historical return indices
    sampled_indices = rng.integers(
        low=0,
        high=len(historical_log_returns),
        size=(num_steps, num_simulations)
    )

    # Retrieve sampled historical returns
    sampled_returns = historical_log_returns[sampled_indices]

    # Calculate cumulative log returns
    cumulative_returns = np.cumsum(
        sampled_returns,
        axis=0
    )

    # Convert cumulative returns into prices
    simulated_prices = (
        initial_price * np.exp(cumulative_returns)
    )

    # Add initial price as Day 0
    initial_prices = np.full(
        (1, num_simulations),
        initial_price
    )

    price_paths = np.vstack([
        initial_prices,
        simulated_prices
    ])

    return price_paths


def validate_bootstrap_paths(price_paths: np.ndarray) -> None:

    if price_paths.ndim != 2:
        raise ValueError("Price paths must be a 2D array.")

    if not np.isfinite(price_paths).all():
        raise ValueError("Non-finite prices detected.")

    if (price_paths <= 0).any():
        raise ValueError("Non-positive prices detected.")
