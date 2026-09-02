import numpy as np
import matplotlib.pyplot as plt


def relu(x):
    return np.maximum(0, x)


# x values
x = np.linspace(-6, 6, 500)

# ReLU functions
y1 = relu(x + 2)
y2 = relu(x - 2)

# Combined function
h = y1 - y2


# Create figure
plt.figure(figsize=(9, 7))

# Plot functions
plt.plot(x, y1, label="ReLU(x + 2)", linewidth=2)
plt.plot(x, y2, label="ReLU(x - 2)", linewidth=2)
plt.plot(x, h, label="h(x) = ReLU(x + 2) - ReLU(x - 2)", linewidth=3)


# Coordinate axes
plt.axhline(0, linewidth=1)
plt.axvline(0, linewidth=1)

# Show all four quadrants
plt.xlim(-6, 6)
plt.ylim(-6, 6)

# Grid
plt.grid(True, alpha=0.3)

# Labels
plt.xlabel("x")
plt.ylabel("y")
plt.title("ReLU Functions and Their Difference")

# Legend
plt.legend()

# Equal scaling
plt.gca().set_aspect("equal", adjustable="box")

plt.show()