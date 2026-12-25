# %% [markdown]
# # Week 7 · One neuron: regression and classification
#
# This notebook rebuilds the lesson in code, one small step per cell.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A neuron: a dot product, a bias and an activation
# 2. Linear regression with a gradient you derived yourself, checked numerically
# 3. Logistic regression on one input, with binary cross-entropy
# 4. A race that shows why squared error is a poor loss for probabilities
# 5. A classifier with two inputs, its decision boundary, and the pattern it cannot learn
#
# Everything is NumPy, and every gradient is written by hand.

# %%
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)
BLUE, AMBER, GREEN, ROSE = "#2747D4", "#B7791F", "#17694A", "#B3261E"

# %% [markdown]
# ## 1. A neuron
#
# The numbers are the ones the first figure on the lesson page starts with.

# %%
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.array([1.5, -1.0])
w = np.array([2.0, 0.5])
b = -1.0

print("products:", w * x)
z = w @ x + b
print("weighted sum z:", z)
print("output with no activation:", z, "   with a sigmoid:", round(sigmoid(z), 3))

# %% [markdown]
# With the inputs as rows of a matrix, one line computes the neuron for many examples at once. Shapes: `(3, 2) @ (2,)` gives `(3,)`, one output per example.

# %%
X = np.array([[1.5, -1.0], [0.0, 0.0], [-2.0, 3.0]])
print("z for three examples:", X @ w + b)

# %% [markdown]
# The second example has all inputs zero, so its output is the bias.
#
# ## 2. Linear regression
#
# Five messages: length in tens of words, reading time in seconds.

# %%
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([3.0, 5.0, 6.0, 8.0, 11.0])

def mse(w, b):
    error = w * x + b - y
    return (error ** 2).mean()

def mse_grad(w, b):
    error = w * x + b - y
    return 2 * (error * x).mean(), 2 * error.mean()

print("loss at w = 1, b = 1:", mse(1, 1))
print("gradient            :", np.array(mse_grad(1, 1)))

# %% [markdown]
# These match the hand calculation on the page: 8.6, −19.2 and −5.2. Now the gradient check from week 4. Nudge one parameter at a time and measure the change in the loss, with no calculus involved.

# %%
def numeric_grad(f, params, h=1e-5):
    params = np.array(params, dtype=float)
    out = np.zeros_like(params)
    for i in range(len(params)):
        up, down = params.copy(), params.copy()
        up[i] += h
        down[i] -= h
        out[i] = (f(*up) - f(*down)) / (2 * h)
    return out

for point in [(1, 1), (0, 0), (3, -2)]:
    print(point, " by hand:", np.array(mse_grad(*point)), "  by nudging:", numeric_grad(mse, point))

# %% [markdown]
# Make this check a habit. A wrong gradient often still lowers the loss a little, so the bug hides.
#
# ### Train

# %%
w, b, lr = 1.0, 1.0, 0.02
history = [(w, b)]
for step in range(2000):
    gw, gb = mse_grad(w, b)
    w, b = w - lr * gw, b - lr * gb
    history.append((w, b))
    if step + 1 in (1, 2, 10, 100, 500, 2000):
        print(f"step {step + 1:4d}   w = {w:.3f}   b = {b:.3f}   loss = {mse(w, b):.4f}")

# %%
history = np.array(history)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
grid = np.linspace(0, 6, 2)
for step, color in [(0, "#CCCCCC"), (1, "#999999"), (3, AMBER), (2000, GREEN)]:
    axes[0].plot(grid, history[step, 0] * grid + history[step, 1], color=color, label=f"after {step} steps")
axes[0].scatter(x, y, color=BLUE, zorder=3); axes[0].set_xlabel("length (tens of words)"); axes[0].set_ylabel("reading time (s)")
axes[0].set_title("The line during training"); axes[0].legend()
axes[1].plot([mse(*p) for p in history], color=ROSE); axes[1].set_xscale("symlog"); axes[1].set_yscale("log")
axes[1].set_xlabel("step"); axes[1].set_ylabel("MSE"); axes[1].set_title("Fast at first, then a long crawl")
plt.tight_layout(); plt.show()

# %% [markdown]
# Two phases. The slope is nearly right within a few steps. The intercept takes hundreds. The loss surface is a ravine (week 6), because the inputs are not centered around zero: raising the slope and lowering the intercept almost cancel each other.
#
# A cheap repair is to subtract the mean of the inputs first. With centered inputs the two parameters stop interfering.

# %%
xc = x - x.mean()
w, b = 0.0, 0.0
for step in range(30):
    e = w * xc + b - y
    w, b = w - 0.2 * 2 * (e * xc).mean(), b - 0.2 * 2 * e.mean()
print(f"after 30 steps on centered inputs: slope {w:.4f}, intercept in the old units {b - w * x.mean():.4f}, loss {((w * xc + b - y) ** 2).mean():.4f}")
print("exact least-squares answer       :", np.polyfit(x, y, 1))

# %% [markdown]
# Thirty steps instead of two thousand. The same idea, keeping the inputs of a layer centered and evenly scaled, returns in week 11 as normalization.
#
# ## 3. Logistic regression on one input
#
# Ten emails, the number of links in each, and whether it was spam.

# %%
links = np.array([0, 1, 1, 2, 4, 3, 5, 6, 7, 8], dtype=float)
spam = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)

def bce(w, b):
    p = sigmoid(w * links + b)
    return -(spam * np.log(p) + (1 - spam) * np.log(1 - p)).mean()

def bce_grad(w, b):
    p = sigmoid(w * links + b)
    return ((p - spam) * links).mean(), (p - spam).mean()

for point in [(0.3, 0.0), (1.0, -4.0), (-0.5, 1.0)]:
    print(point, " by hand:", np.array(bce_grad(*point)), "  by nudging:", numeric_grad(bce, point))

# %% [markdown]
# After all that algebra the gradient is one short expression, `(p - spam) * links`: error times input.

# %%
w, b = 0.0, 0.0
print(f"start: loss {bce(w, b):.4f}  (ln 2 = {np.log(2):.4f}, the loss of answering 0.5 every time)")
curve = []
for step in range(3000):
    gw, gb = bce_grad(w, b)
    w, b = w - 0.2 * gw, b - 0.2 * gb
    curve.append(bce(w, b))
print(f"end  : loss {curve[-1]:.4f}   w = {w:.3f}   b = {b:.3f}   switch at {-b / w:.2f} links")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
grid = np.linspace(-0.5, 8.5, 200)
axes[0].plot(grid, sigmoid(w * grid + b), color=GREEN); axes[0].axvline(-b / w, color="#999999", ls="--")
axes[0].scatter(links, spam, c=[BLUE if s else AMBER for s in spam], zorder=3)
axes[0].set_xlabel("links"); axes[0].set_ylabel("probability of spam"); axes[0].set_title("The fitted neuron")
axes[1].plot(curve, color=ROSE); axes[1].set_xlabel("step"); axes[1].set_ylabel("binary cross-entropy"); axes[1].set_title("Loss")
plt.tight_layout(); plt.show()

for s, k, p in sorted(zip(spam, links, sigmoid(w * links + b)), key=lambda r: r[1]):
    print(f"links {k:.0f}   label {s:.0f}   p = {p:.2f}")

# %% [markdown]
# The emails with 3 and 4 links are on the wrong side of the switch. The neuron cannot please both, so it gives them middling probabilities.
#
# ### Logs of zero
#
# Our `bce` has a weakness. For a very confident neuron, `p` rounds to exactly 1, and `log(1 - p)` is the log of zero.

# %%
with np.errstate(divide="ignore", invalid="ignore"):
    p = sigmoid(np.array([40.0]))
    print("p =", p[0], "  loss for y = 0:", -np.log(1 - p)[0], "  loss for y = 1:", -(1 * np.log(p) + 0 * np.log(1 - p))[0])

def bce_from_logits(z, y):
    """The same loss, computed from z directly: ln(1 + e^z) - y z."""
    return np.logaddexp(0, z) - y * z          # logaddexp(0, z) = ln(e^0 + e^z), written safely

print("from z:  y = 0:", bce_from_logits(40.0, 0), "  y = 1:", bce_from_logits(40.0, 1))

# %% [markdown]
# The formula follows from $-\ln(1-p) = \ln(1+e^z)$ and $-\ln p = \ln(1+e^z) - z$. Libraries offer a loss "with logits" for this reason, and you will use one from week 10 on.
#
# ## 4. Why not squared error?
#
# One email, label 1, and a neuron that starts out confidently wrong: $z = -8$. Train the bias alone with each loss.

# %%
def train_bias(loss_name, z=-8.0, lr=1.0, steps=200):
    out = []
    for _ in range(steps):
        p = sigmoid(z)
        slope = (p - 1) if loss_name == "cross-entropy" else 2 * (p - 1) * p * (1 - p)
        z = z - lr * slope
        out.append(sigmoid(z))
    return out

for name in ["cross-entropy", "squared error"]:
    p = train_bias(name)
    print(f"{name:>14}: p after 5, 10, 200 steps = {p[4]:.4f}, {p[9]:.4f}, {p[-1]:.4f}")

# %%
plt.figure(figsize=(6.5, 3.4))
for name, color in [("cross-entropy", GREEN), ("squared error", AMBER)]:
    plt.plot(train_bias(name, steps=3000), color=color, label=name)
plt.xscale("log"); plt.xlabel("step"); plt.ylabel("probability of the right answer"); plt.title("Recovering from a confident mistake"); plt.legend(); plt.show()

# %% [markdown]
# Cross-entropy recovers in about ten steps. Squared error sits on its plateau for well over a thousand.
#
# ## 5. Two inputs and a boundary

# %%
rng = np.random.default_rng(3)

def cloud(center, spread, n):
    return np.array(center) + spread * rng.normal(size=(n, 2))

def train_neuron(X, y, lr=0.2, steps=1000):
    w, b, curve = np.zeros(X.shape[1]), 0.0, []
    for _ in range(steps):
        z = X @ w + b
        curve.append(bce_from_logits(z, y).mean())
        error = sigmoid(z) - y
        w = w - lr * X.T @ error / len(y)          # error times input, averaged over the examples
        b = b - lr * error.mean()
    return w, b, curve

def show(X, y, predict, title, ax):
    gx, gy = np.meshgrid(np.linspace(-3, 3, 120), np.linspace(-3, 3, 120))
    P = predict(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="coolwarm_r", alpha=0.5)
    ax.contour(gx, gy, P, levels=[0.5], colors="black")
    ax.scatter(X[:, 0], X[:, 1], c=[BLUE if t else ROSE for t in y], s=16)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_title(title, fontsize=10); ax.set_aspect("equal")

y2 = np.array([1.0] * 60 + [0.0] * 60)
sets = {
    "two clouds": np.vstack([cloud([1.3, 1.0], 0.5, 60), cloud([-1.2, -0.9], 0.5, 60)]),
    "overlapping": np.vstack([cloud([0.7, 0.6], 1.0, 60), cloud([-0.7, -0.5], 1.0, 60)]),
    "opposite corners": np.vstack([cloud([1.4, 1.4], 0.4, 30), cloud([-1.4, -1.4], 0.4, 30), cloud([1.4, -1.4], 0.4, 30), cloud([-1.4, 1.4], 0.4, 30)]),
}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (name, X) in zip(axes, sets.items()):
    w, b, curve = train_neuron(X, y2)
    right = ((X @ w + b > 0) == (y2 == 1)).mean()
    print(f"{name:>17}: loss {curve[-1]:.3f}   accuracy {right:.2f}   w = {w}   b = {b:.3f}")
    show(X, y2, lambda G: sigmoid(G @ w + b), f"{name}: loss {curve[-1]:.3f}", ax)
plt.tight_layout(); plt.show()

# %% [markdown]
# On the third set the weights end near zero and the loss is stuck near $\ln 2 = 0.693$: a coin flip. (The exact position of the black line there means nothing, since the probability is about 0.5 everywhere.)
#
# Is it the optimizer's fault? Try many starting points and long runs, and look at the best result.

# %%
X = sets["opposite corners"]
best = 1.0
for trial in range(200):
    w, b = rng.normal(scale=3, size=2), rng.normal(scale=3)
    for _ in range(400):
        error = sigmoid(X @ w + b) - y2
        w, b = w - 0.5 * X.T @ error / len(y2), b - 0.5 * error.mean()
    best = min(best, bce_from_logits(X @ w + b, y2).mean())
print("best loss from 200 random starts:", round(best, 4))

# %% [markdown]
# Every start leads to the same place. The model is the limit, not the training.
#
# One more experiment. Suppose we hand the neuron a third input, the product $x_1 x_2$, which is positive in two opposite corners and negative in the other two.

# %%
def with_product(X):
    return np.column_stack([X, X[:, 0] * X[:, 1]])

w, b, curve = train_neuron(with_product(X), y2)
print("weights:", w, "  loss:", round(curve[-1], 4), "  accuracy:", ((with_product(X) @ w + b > 0) == (y2 == 1)).mean())
fig, ax = plt.subplots(figsize=(4.4, 4.2))
show(X, y2, lambda G: sigmoid(with_product(G) @ w + b), "One neuron, one extra input", ax); plt.show()

# %% [markdown]
# Solved, by the same neuron with the same training code. It still draws a flat boundary, but in a space where the classes *are* separable. We found the helpful extra input by looking at the picture. A multilayer network (week 9) learns such inputs by itself: its hidden neurons make them. To train those hidden neurons we need gradients that travel through several layers, and week 8 builds the machine for that.
#
# ## Recap
#
# - A neuron is `activation(X @ w + b)`.
# - Regression: MSE, gradient $\frac{2}{n}\sum e\,x$. Classification: sigmoid and cross-entropy, gradient $\frac{1}{n}\sum (p-y)\,x$.
# - Check every hand-written gradient against finite differences.
# - Compute cross-entropy from the logit, not from a rounded probability.
# - One neuron draws one straight boundary. Better inputs, or more neurons, go beyond it.
#
# Next: open the practice notebook and write each of these pieces yourself.
