from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# random std normal variable
rng = np.random.default_rng(seed=42)
Z = rng.normal(loc=0, scale=1,size=10000)

print("First 10 randrandom om values:")
print(Z[:10])

print("\nMean:", np.mean(Z))
print("Standard deviation:", np.std(Z, ddof=1))

plt.figure(figsize=(10, 5))
plt.hist(Z, bins=60, density=True, alpha=0.7)
plt.title("Standard Normal Distribution")
plt.xlabel("Z values")
plt.ylabel("Probability Density")
plt.grid(True)
plt.tight_layout()

plt.savefig(RESULTS_DIR / "normal_distribution.png", dpi=150)
plt.show()