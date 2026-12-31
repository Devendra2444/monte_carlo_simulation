
from src.monte_carlo_risk_engine.config import CONFIG

from src.monte_carlo_risk_engine.random_generator import (
    generate_standard_normal_shocks,
    print_shock_report
)


def main():

    print("Initializing random number generation engine...")

    shocks = generate_standard_normal_shocks(
        num_steps=CONFIG.trading_days,
        num_simulations=CONFIG.num_simulations,
        num_assets=1,
        seed=CONFIG.random_seed
    )

    print_shock_report(shocks)

    # Verify reproducibility
    shocks_again = generate_standard_normal_shocks(
        num_steps=CONFIG.trading_days,
        num_simulations=CONFIG.num_simulations,
        num_assets=1,
        seed=CONFIG.random_seed
    )

    reproducible = (shocks == shocks_again).all()

    print(f"\nReproducibility check: {reproducible}")


if __name__ == "__main__":
    main()
