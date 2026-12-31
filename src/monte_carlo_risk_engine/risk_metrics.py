
import numpy as np


def calculate_risk_metrics(
    initial_price: float,
    final_prices: np.ndarray,
    confidence_level: float = 0.95
) -> dict:

    if initial_price <= 0:
        raise ValueError("Initial price must be positive.")

    if final_prices.size == 0:
        raise ValueError("Final prices cannot be empty.")

    if not np.isfinite(final_prices).all():
        raise ValueError("Invalid final prices detected.")

    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    # Calculate scenario-wise losses
    losses = initial_price - final_prices

    # Probability of losing money
    probability_of_loss = np.mean(losses > 0)

    # Probability of a decline of 10% or more
    probability_of_10_percent_decline = np.mean(
        final_prices <= initial_price * 0.90
    )

    # Value at Risk
    var = np.percentile(
        losses,
        confidence_level * 100
    )

    # Conditional Value at Risk
    tail_losses = losses[losses >= var]

    cvar = np.mean(tail_losses)

    # Expected return
    returns = (final_prices / initial_price) - 1

    expected_return = np.mean(returns)

    # Average scenario loss (can be negative)
    expected_loss = np.mean(losses)

    return {
        "probability_of_loss": probability_of_loss,
        "probability_of_10_percent_decline": probability_of_10_percent_decline,
        "var": var,
        "cvar": cvar,
        "expected_return": expected_return,
        "expected_loss": expected_loss,
        "confidence_level": confidence_level
    }


def print_risk_report(metrics: dict) -> None:

    print("\nMONTE CARLO RISK ANALYSIS")
    print("=" * 55)

    print(
        f"Probability of loss: "
        f"{metrics['probability_of_loss']:.2%}"
    )

    print(
        f"Probability of 10%+ decline: "
        f"{metrics['probability_of_10_percent_decline']:.2%}"
    )

    print(
        f"\nVaR ({metrics['confidence_level']:.0%} confidence): "
        f"₹{metrics['var']:.2f}"
    )

    print(
        f"CVaR ({metrics['confidence_level']:.0%} confidence): "
        f"₹{metrics['cvar']:.2f}"
    )

    print(
        f"\nExpected return: "
        f"{metrics['expected_return']:.2%}"
    )

    print(
        f"Expected loss: "
        f"₹{metrics['expected_loss']:.2f}"
    )
