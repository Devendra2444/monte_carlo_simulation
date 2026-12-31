import numpy as np
import matplotlib.pyplot as plt

# 1. Generate a range of simple returns R from -50% (-0.5) to +50% (+0.5)
R = np.linspace(-0.50, 0.50, 400)

# 2. Calculate the three functions
y_true = np.log(1 + R)              # Exact Log Return curve
y_1st  = R                          # 1st-Order Taylor (Straight line)
y_2nd  = R - 0.5 * (R ** 2)         # 2nd-Order Taylor (Curved parabola)

# 3. Create side-by-side plots
plt.figure(figsize=(13, 5))

# --- Left Plot: Wide Range (-50% to +50%) ---
plt.subplot(1, 2, 1)
plt.plot(R * 100, y_true * 100, color="black", linewidth=2.5, label=r"True Curve: $\ln(1 + R)$")
plt.plot(R * 100, y_1st * 100, color="red", linestyle="--", linewidth=2, label=r"1st-Order Line: $R$")
plt.plot(R * 100, y_2nd * 100, color="blue", linestyle="-.", linewidth=2.2, label=r"2nd-Order Curve: $R - \frac{1}{2}R^2$")

plt.axhline(0, color="gray", linewidth=0.8)
plt.axvline(0, color="gray", linewidth=0.8)
plt.title("Wide View: -50% to +50% Moves")
plt.xlabel("Simple Return R (%)")
plt.ylabel("Log Return Value (%)")
plt.legend()
plt.grid(True, alpha=0.4)

# --- Right Plot: Zoomed In (-10% to +10% Daily Moves) ---
plt.subplot(1, 2, 2)
R_zoom = np.linspace(-0.10, 0.10, 200)
plt.plot(R_zoom * 100, np.log(1 + R_zoom) * 100, color="black", linewidth=2.5, label=r"True Curve: $\ln(1 + R)$")
plt.plot(R_zoom * 100, R_zoom * 100, color="red", linestyle="--", linewidth=2, label=r"1st-Order Line: $R$")
plt.plot(R_zoom * 100, (R_zoom - 0.5 * R_zoom**2) * 100, color="blue", linestyle="-.", linewidth=2.2, label=r"2nd-Order Curve: $R - \frac{1}{2}R^2$")

plt.axhline(0, color="gray", linewidth=0.8)
plt.axvline(0, color="gray", linewidth=0.8)
plt.title("Zoomed In: Typical Daily Moves (-10% to +10%)")
plt.xlabel("Simple Return R (%)")
plt.ylabel("Log Return Value (%)")
plt.legend()
plt.grid(True, alpha=0.4)

plt.tight_layout()
plt.show()
