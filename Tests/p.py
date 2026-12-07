import numpy as np
import matplotlib.pyplot as plt

L = np.array([49, 103, 199])

c_TCI = np.array([0.627657, 0.666913, 0.683041])
c_Potts = np.array([0.760537, 0.783648, 0.790388])

x = 1 / L
x_fit = np.linspace(0, max(x)*1.05, 200)

for c, name, exact, color in [
    (c_TCI, "TCI", 0.7, "blue"),
    (c_Potts, "Potts", 0.8, "red")
]:

    slope, c_inf = np.polyfit(x, c, 1)

    print(f"{name}:")
    print(f"Extrapolated c = {c_inf:.6f}")
    print(f"B = {-slope:.6f}")
    print(f"Exact c = {exact}")
    print()

    plt.scatter(x, c, color=color, label=f"{name} data")

    plt.plot(
        x_fit, slope*x_fit + c_inf,
        color=color,
        label=f"{name} fit: c = {c_inf:.5f}"
    )

    plt.axhline(
        exact, color=color,
        linestyle="--", alpha=0.5
    )

plt.xlabel(r"$1/L$")
plt.ylabel("Central charge")
plt.legend()
plt.tight_layout()
plt.show()