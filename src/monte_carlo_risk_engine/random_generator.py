
import numpy as np


def generate_standard_normal_shocks(
    num_steps: int,
    num_simulations: int,
    num_assets: int = 1,
    seed: int = 42
) -> np.ndarray:
    """
    Generate independent standard normal random shocks.

    Output shape:
    (num_steps, num_simulations, num_assets)
    """

    # Validate input parameters
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    if num_simulations <= 0:
        raise ValueError("num_simulations must be positive.")

    if num_assets <= 0:
        raise ValueError("num_assets must be positive.")

    if seed < 0:
        raise ValueError("seed must be non-negative.")

    # Initialize reproducible random generator
    rng = np.random.default_rng(seed)

    # Generate independent standard normal shocks
    shocks = rng.standard_normal(
        size=(num_steps, num_simulations, num_assets)
    )

    return shocks


def validate_shocks(shocks: np.ndarray) -> None:
    """
    Validate generated random shocks.
    """

    if not isinstance(shocks, np.ndarray):
        raise TypeError("Shocks must be a NumPy array.")

    if shocks.ndim != 3:
        raise ValueError("Shocks must have three dimensions.")

    if not np.isfinite(shocks).all():
        raise ValueError("Non-finite values detected.")


def print_shock_report(shocks: np.ndarray) -> None:
    """
    Display random shock generation report.
    """

    validate_shocks(shocks)

    print("\nRANDOM NUMBER GENERATION REPORT")
    print("=" * 50)

    print(f"Array shape: {shocks.shape}")
    print(f"Total random shocks: {shocks.size:,}")

    print(f"\nSample mean: {shocks.mean():.6f}")
    print(f"Sample standard deviation: {shocks.std(ddof=1):.6f}")

    print(f"\nMinimum shock: {shocks.min():.6f}")
    print(f"Maximum shock: {shocks.max():.6f}")

    print("\nFirst five shocks:")
    print(shocks[:5, 0, 0])

    print("\nRandom shock validation: PASSED")
