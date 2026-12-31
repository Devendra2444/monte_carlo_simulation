
import numpy as np


def simulate_gbm_paths(
    initial_price: float,
    mean_daily_log_return: float,
    daily_volatility: float,
    shocks: np.ndarray
) -> np.ndarray:
    """
    Simulate stock price paths using GBM.

    Parameters
    ----------
    initial_price : float
        Current stock price.

    mean_daily_log_return : float
        Estimated average daily log return.

    daily_volatility : float
        Estimated daily volatility.

    shocks : np.ndarray
        Standard normal shocks with shape:
        (num_steps, num_simulations, 1)

    Returns
    -------
    np.ndarray
        Simulated price paths with shape:
        (num_steps + 1, num_simulations)
    """

    if initial_price <= 0:
        raise ValueError("Initial price must be positive.")

    if daily_volatility < 0:
        raise ValueError("Volatility cannot be negative.")

    if shocks.ndim != 3 or shocks.shape[2] != 1:
        raise ValueError("Expected shocks with shape (steps, simulations, 1).")

    if not np.isfinite(shocks).all():
        raise ValueError("Invalid random shocks detected.")

    num_steps = shocks.shape[0]
    num_simulations = shocks.shape[1]

    # Extract single-asset shocks
    shocks = shocks[:, :, 0]

    # Calculate daily log price changes
    daily_log_changes = (
        mean_daily_log_return
        + daily_volatility * shocks
    )

    # Cumulative log returns
    cumulative_log_returns = np.cumsum(
        daily_log_changes,
        axis=0
    )

    # Calculate simulated prices
    simulated_prices = (
        initial_price * np.exp(cumulative_log_returns)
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


def validate_price_paths(price_paths: np.ndarray) -> None:
    """Validate simulated price paths."""

    if price_paths.ndim != 2:
        raise ValueError("Price paths must be a 2D array.")

    if not np.isfinite(price_paths).all():
        raise ValueError("Non-finite simulated prices detected.")

    if (price_paths <= 0).any():
        raise ValueError("Non-positive simulated prices detected.")
