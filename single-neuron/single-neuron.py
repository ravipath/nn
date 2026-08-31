# %% [markdown]
# # Lesson 1 — The Single Neuron
#
# Open this file in VS Code with the Jupyter extension installed. Each `# %%`
# block is a runnable cell (VS Code shows a "Run Cell" link above it). Run
# them top to bottom.
#
# **The core intuition:** a neuron is a tiny voting machine. It looks at a
# set of inputs, decides how much it trusts each one (the *weights*), adds
# them up, adjusts its mood with a *bias*, and then squashes the result into
# a decision via an *activation function*.
#
# That's it. Everything else in deep learning is "what happens when you wire
# millions of these together."

# %%
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

# %% [markdown]
# ## 1. The weighted sum
#
# Given inputs $x_1, x_2$ and weights $w_1, w_2$ and bias $b$:
#
# $$ z = w_1 x_1 + w_2 x_2 + b $$
#
# Intuition: each weight says "how much do I care about this input, and in
# which direction (positive = supports YES, negative = supports NO)". The
# bias is the neuron's baseline stubbornness — how easily it says yes even
# with weak evidence.

# %%
def weighted_sum(x, w, b):
    """x: shape (2,), w: shape (2,), b: scalar"""
    return np.dot(w, x) + b

# quick sanity check
x = np.array([1.0, 2.0])
w = np.array([0.5, -0.3])
b = 0.1
print("z =", weighted_sum(x, w, b))

# %% [markdown]
# ## 2. The activation function
#
# The raw weighted sum $z$ can be any real number. We usually want a
# *decision* — e.g. "probability this belongs to class 1". The sigmoid
# function squashes any real number into (0, 1):
#
# $$ \sigma(z) = \frac{1}{1 + e^{-z}} $$
#
# Intuition: sigmoid is a smooth on/off switch. Very negative z -> ~0. Very
# positive z -> ~1. Near z=0 -> ~0.5, i.e. "unsure".

# %%
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

zs = np.linspace(-10, 10, 200)
plt.figure(figsize=(6, 3))
plt.plot(zs, sigmoid(zs))
plt.axhline(0.5, color='gray', linestyle='--', linewidth=0.8)
plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
plt.title("Sigmoid activation")
plt.xlabel("z (weighted sum)")
plt.ylabel("output")
plt.show()

# %% [markdown]
# ## 3. Put them together: one neuron
#
# A full neuron is just: weighted sum -> activation.

# %%
def neuron(x, w, b):
    z = weighted_sum(x, w, b)
    return sigmoid(z)

print("neuron output:", neuron(x, w, b))

# %% [markdown]
# ## 4. What is this neuron actually doing geometrically?
#
# For 2D inputs, $z = w_1 x_1 + w_2 x_2 + b$ defines a **straight line**
# (where $z = 0$). On one side of the line $z > 0$ (neuron leans "yes"), on
# the other $z < 0$ (neuron leans "no"). The weights control the line's
# *tilt*, the bias controls how far the line shifts from the origin.
#
# This single line is the neuron's entire worldview. It can only ever
# separate the world into two half-planes. Let's see this with real data.

# %%
# Generate two separable blobs of 2D points
n = 100
class0 = np.random.randn(n, 2) * 0.6 + np.array([-1.5, -1.5])
class1 = np.random.randn(n, 2) * 0.6 + np.array([1.5, 1.5])

X = np.vstack([class0, class1])
y = np.hstack([np.zeros(n), np.ones(n)])

plt.figure(figsize=(5, 5))
plt.scatter(class0[:, 0], class0[:, 1], label="class 0", alpha=0.7)
plt.scatter(class1[:, 0], class1[:, 1], label="class 1", alpha=0.7)
plt.legend()
plt.title("Our toy dataset")
plt.show()

# %% [markdown]
# ## 5. Hand-pick weights and watch the decision boundary move
#
# We haven't learned anything yet — we're just choosing $w_1, w_2, b$ by
# hand to get a feel for what each one does. Try changing the values below
# and re-running the cell.
#
# - Increasing $w_1$ relative to $w_2$ tilts the boundary to care more about
#   the x-axis.
# - Changing the sign of a weight flips which side is "yes".
# - Changing $b$ slides the whole line without rotating it.

# %%
def plot_decision_boundary(w, b, X, y, title=""):
    plt.figure(figsize=(5, 5))
    plt.scatter(X[y == 0][:, 0], X[y == 0][:, 1], label="class 0", alpha=0.7)
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], label="class 1", alpha=0.7)

    # background shading = neuron's confidence at every point in space
    xx, yy = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-4, 4, 200))
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    z = grid @ w + b
    probs = sigmoid(z).reshape(xx.shape)
    plt.contourf(xx, yy, probs, levels=20, alpha=0.25, cmap="RdBu_r")
    plt.contour(xx, yy, probs, levels=[0.5], colors="black", linewidths=2)

    plt.legend()
    plt.title(title)
    plt.xlim(-4, 4)
    plt.ylim(-4, 4)
    plt.show()

# TRY EDITING THESE THREE NUMBERS
w_manual = np.array([1.0, 1.0])
b_manual = 0.0

plot_decision_boundary(w_manual, b_manual, X, y,
                        title=f"w={w_manual}, b={b_manual}")

# %% [markdown]
# Try setting `w_manual = np.array([1.0, 0.0])` — the boundary should
# become a vertical line, ignoring the y-axis entirely. Try `b_manual = 2.0`
# — the whole line shifts. Play with a few combinations before moving on;
# the goal is to feel in your hands what each number controls, because
# lesson 4 is entirely about how the network finds good values for these
# automatically.

# %% [markdown]
# ## 6. The same neuron in PyTorch
#
# From here on we'll build things in numpy for intuition, then show the
# same thing in PyTorch, since that's the tool you'll actually train real
# networks with. A single neuron is `nn.Linear(2, 1)` followed by a
# sigmoid.
#
# If you don't have torch installed in this environment yet, run in your
# WSL terminal:
# ```
# pip install torch
# ```

# %%
import torch
import torch.nn as nn

torch_neuron = nn.Sequential(
    nn.Linear(2, 1),
    nn.Sigmoid()
)

# Force it to use the exact same weights as our numpy version, so we can
# verify both give identical outputs.
with torch.no_grad():
    torch_neuron[0].weight[:] = torch.tensor(w, dtype=torch.float32)
    torch_neuron[0].bias[:] = torch.tensor([b], dtype=torch.float32)

x_t = torch.tensor(x, dtype=torch.float32)
print("numpy neuron  output:", neuron(x, w, b))
print("torch neuron  output:", torch_neuron(x_t).item())

# %% [markdown]
# They should match (up to floating point rounding). This is the pattern
# for the whole course: build it by hand in numpy so you *understand* it,
# then confirm the framework version does the exact same math — so PyTorch
# stops feeling like a magic black box.

# %% [markdown]
# ## Recap
#
# - A neuron = weighted sum + bias, squashed by an activation function.
# - Geometrically, a single neuron with a sigmoid draws one straight
#   decision boundary through the input space.
# - The weights control the boundary's orientation; the bias shifts it.
# - We chose weights by hand today. **Lesson 4** is about how a network
#   finds good weights on its own via gradient descent — but first, in
#   **Lesson 2**, we scale from one neuron to a whole layer of them.
#
# When you're ready, say "next lesson" and we'll build Lesson 2.