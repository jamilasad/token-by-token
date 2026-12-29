# %% [markdown]
# # Week 9 · Multilayer perceptrons
#
# One neuron draws one straight line. Four points are enough to defeat it.
#
# This week you put neurons next to each other and behind each other. You build this small neural network with NumPy, one step per cell. You find its gradients, train it and test it.
#
# Everything runs on a laptop in seconds. Next week you will do it again in **PyTorch**, a library that finds gradients for you.
#
# **What we build**
#
# 1. A two-unit network that solves XOR, with weights chosen by hand
# 2. A test showing that layers without a bend collapse into one
# 3. Three activation functions and their slopes
# 4. Curves built from hinges
# 5. One round of training by hand, with one mistake and its repair
# 6. A network of any size, with a check of every gradient
# 7. Training on two spirals
# 8. An overfitting experiment with a validation set
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS:` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning**
#
# | Color | Meaning |
# |---|---|
# | Blue | a value, and the training data |
# | Orange | a weight |
# | Rose | a gradient or a slope, and a mistake |
# | Teal | the check by a small change, and the validation data |
# | Green | right, fixed, the fitted curve |
#
# In pictures with two classes, class 0 is a blue circle and class 1 is an orange square.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Matrix product (week 3):** `A @ B` takes dot products of the rows of `A` with the columns of `B`.
# - **Slope (week 4):** how much the output moves when the input moves by one unit.
# - **Nudge (week 4):** change a number a tiny bit, and measure what happens.
# - **Gradient descent (week 6):** take a small step against the slope, and repeat.
# - **Neuron (week 7):** multiply each input by a weight, add the results, then add a **bias**.
# - **Gradient (week 7):** the slopes of the loss, one for each number we can change.
# - **Local gradient (week 8):** the slope of one small step alone.

# %%
# CORE: load the libraries.
import math
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, RED, TEAL = "#2747D4", "#C77700", "#C62F45", "#0B8A94"
GREEN, GRAY, INK = "#17694A", "#8A92A6", "#333B55"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _classes(ax, P, t, size=110):
    P, t = np.asarray(P), np.asarray(t).ravel()
    ax.scatter(*P[t < 0.5].T, s=size, marker="o", color=BLUE, edgecolor="white",
               label="class 0", zorder=3)
    ax.scatter(*P[t > 0.5].T, s=size, marker="s", color=ORANGE, edgecolor="white",
               label="class 1", zorder=3)


def _xor_frame(ax, title, xlabel, ylabel):
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.5, 1.5); ax.set_aspect("equal")
    ax.set_xlabel(xlabel, color=BLUE); ax.set_ylabel(ylabel, color=BLUE)
    ax.set_title(title)


def draw_xor(X, t, line=None, title="Four points, two classes"):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    _classes(ax, X, t)
    for x1, x2 in X:
        ax.annotate(f"({x1:.0f}, {x2:.0f})", (x1, x2), xytext=(0, 12),
                    textcoords="offset points", ha="center")
    if line is not None:
        w1, w2, shift = line
        g = np.linspace(-0.5, 1.5, 2)
        ax.plot(g, (shift - w1 * g) / w2, color=INK, lw=2, label="one line")
    _xor_frame(ax, title, "input x1", "input x2")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.show()


def draw_hidden(H, t):
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    _classes(ax, H, t)
    ax.annotate("(0, 0) and (1, 1)\nland here", (0, 0), xytext=(-36, -38),
                textcoords="offset points")
    ax.annotate("(1, 0)", (1, 0), xytext=(0, 12), textcoords="offset points",
                ha="center")
    ax.annotate("(0, 1)", (0, 1), xytext=(14, -4), textcoords="offset points")
    ax.plot([-0.5, 1.0], [1.0, -0.5], color=GREEN, lw=2.5, label="h1 + h2 = 0.5")
    _xor_frame(ax, "The same points, moved by the hidden layer",
               "hidden value h1", "hidden value h2")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.show()


def draw_row(Z, t):
    """Hidden values without the bend. All points lie on one slanted line."""
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    _classes(ax, Z, t)
    ax.plot([-1.5, 1.5], [1.5, -1.5], color=GRAY, lw=1, zorder=1)
    for (a, b), text in zip([Z[0], Z[1], Z[2]],
                            ["(0, 0) and (1, 1)", "(1, 0)", "(0, 1)"]):
        ax.annotate(text, (a, b), xytext=(12, 6), textcoords="offset points")
    ax.set_xlim(-1.6, 1.9); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal")
    ax.set_xlabel("x1 − x2", color=BLUE); ax.set_ylabel("x2 − x1", color=BLUE)
    ax.set_title("Without the bend: the classes read 1, 0, 0, 1")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.show()


def draw_corner():
    x = np.linspace(-2, 2, 401)
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(x, 2 * (3 * x + 1) + 5, color=GRAY, lw=2, ls="--", label="no ReLU: 6x + 7")
    ax.plot(x, 2 * np.maximum(0, 3 * x + 1) + 5, color=BLUE, lw=2.5,
            label="ReLU between the layers")
    ax.axvline(-1 / 3, color=INK, ls=":", lw=1)
    ax.text(-0.27, -3, "corner at x = −1/3")
    ax.scatter([-1, -1], [1, 5], color=[GRAY, BLUE], zorder=3)
    ax.set_xlabel("input x", color=BLUE); ax.set_ylabel("output", color=BLUE)
    ax.set_title("One ReLU puts a corner into the line")
    ax.legend(loc="upper left")
    plt.show()


def draw_acts(ACTS):
    x = np.linspace(-4, 4, 401)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, (name, (f, d)) in zip(axes, ACTS.items()):
        ax.plot(x, f(x), color=BLUE, lw=2.5, label="output")
        ax.plot(x, d(x), color=RED, lw=1.8, ls="--", label="slope")
        ax.set_ylim(-1.5, 3); ax.set_xlabel("input x"); ax.set_title(name)
        ax.grid(alpha=0.3); ax.legend(loc="upper left")
    plt.tight_layout(); plt.show()


def draw_bump():
    x = np.linspace(-1, 3.5, 451)
    r = lambda v: np.maximum(0, v)
    parts = [("relu(x)", r(x)), ("−2 · relu(x − 1)", -2 * r(x - 1)),
             ("relu(x − 2)", r(x - 2))]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for (name, y), style in zip(parts, ["-", "--", ":"]):
        axes[0].plot(x, y, ls=style, lw=2.5, color=INK, label=name)
    axes[0].set_title("Three hinges"); axes[0].legend(loc="upper left")
    axes[1].plot(x, sum(y for _, y in parts), color=BLUE, lw=2.5)
    axes[1].set_title("Their sum: a triangle"); axes[1].set_ylim(-0.5, 1.5)
    for ax in axes:
        ax.set_xlabel("input x"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


def draw_target(f):
    x = np.linspace(-1, 1, 401)
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.plot(x, f(x), color=GRAY, lw=4)
    ax.set_xlabel("input x"); ax.set_ylabel("output")
    ax.set_title("The curve to build: 0.75 sin 5x + 0.35 x")
    plt.show()


def draw_hinges(f, build, counts, lo=-1.0, hi=1.0):
    grid = np.linspace(lo, hi, 601)
    fig, axes = plt.subplots(1, len(counts), figsize=(11, 3.3), sharey=True)
    for ax, n in zip(axes, counts):
        net = build(f, n, lo, hi)
        ax.plot(grid, f(grid), color=GRAY, lw=4, alpha=0.5, label="target")
        ax.plot(grid, net(grid), color=GREEN, lw=1.8, label="hinges")
        ax.set_title(f"{n} hinges\nlargest error {np.abs(net(grid) - f(grid)).max():.3f}")
        ax.set_xlabel("x"); ax.legend(fontsize=9, loc="lower left")
    plt.tight_layout(); plt.show()


def draw_small_net():
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    pos = {"x1 = 1": (0, 2), "x2 = 2": (0, 0), "unit 1": (3.2, 2),
           "unit 2": (3.2, 0), "output": (6.4, 1)}
    edges = [("x1 = 1", "unit 1", "0.5", .5), ("x1 = 1", "unit 2", "−1", .22),
             ("x2 = 2", "unit 1", "0.5", .22), ("x2 = 2", "unit 2", "0.25", .5),
             ("unit 1", "output", "1", .5), ("unit 2", "output", "−0.8", .5)]
    for a, b, w, where in edges:
        p, q = np.array(pos[a], float), np.array(pos[b], float)
        ax.plot(*np.c_[p, q], color=ORANGE, lw=1.5, zorder=1)
        ax.text(*(p + where * (q - p)), w, color=ORANGE, fontweight="bold",
                ha="center", va="center", zorder=2,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=ORANGE))
    for name, (x, y) in pos.items():
        ax.text(x, y, name, ha="center", va="center", color=BLUE, zorder=3,
                bbox=dict(boxstyle="round,pad=0.7", fc="white", ec=BLUE, lw=2))
    ax.text(3.2, 2.65, "bias 0", ha="center", color=ORANGE)
    ax.text(3.2, -0.65, "bias 0", ha="center", color=ORANGE)
    ax.text(6.4, 1.6, "bias 0.1", ha="center", color=ORANGE)
    ax.text(6.4, 0.35, "target 1", ha="center", color=BLUE)
    ax.set_xlim(-0.8, 7.2); ax.set_ylim(-1, 3); ax.axis("off")
    ax.set_title("Two inputs, two ReLU units, one output")
    plt.show()


def draw_gate_check(wrong, right, nudge):
    """Gradients of the two weights into hidden unit 2."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for shift, values, color, name, hatch in [
            (-0.27, wrong, RED, "gate forgotten (mistake)", "//"),
            (0.0, right, GREEN, "with the gate", None),
            (0.27, nudge, TEAL, "check by a nudge", None)]:
        bars = ax.bar(np.arange(2) + shift, values, 0.25, color=color,
                      label=name, hatch=hatch, edgecolor="white")
        ax.bar_label(bars, labels=[f"{v + 0.0:.2f}" for v in values], padding=3)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks([0, 1], ["weight from x1", "weight from x2"])
    ax.set_ylim(-2.4, 0.7); ax.set_ylabel("gradient", color=RED)
    ax.set_title("Hidden unit 2 was switched off")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.show()


def draw_spiral(X, t):
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    _classes(ax, X, t, size=20)
    ax.set_aspect("equal"); ax.set_xlabel("input x1"); ax.set_ylabel("input x2")
    ax.set_title("Two spirals, 300 points")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.show()


def draw_boundaries(nets, X, t):
    from matplotlib.colors import ListedColormap
    gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 200), np.linspace(-2.4, 2.4, 200))
    grid = np.c_[gx.ravel(), gy.ravel()]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
    for ax, (name, net) in zip(axes, nets.items()):
        side = net.forward(grid).reshape(gx.shape)
        ax.contourf(gx, gy, side, levels=[-1e9, 0, 1e9],
                    cmap=ListedColormap(["#DCE2FA", "#F8E6C8"]))
        _classes(ax, X, t, size=14)
        ax.set_title(f"activation: {name}"); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    plt.show()


def draw_histories(histories):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    colors = [GRAY, BLUE, INK]
    for (name, h), color, style in zip(histories.items(), colors, ["--", "-", ":"]):
        ax.plot(np.arange(49, len(h)), np.convolve(h, np.ones(50) / 50, mode="valid"),
                color=color, ls=style, lw=2, label=name)
    ax.set_xlabel("training step"); ax.set_ylabel("loss (average of 50 steps)")
    ax.set_title("Loss during training"); ax.legend(title="activation")
    plt.show()


def draw_data(truth, X, T, Xv, Tv):
    g = np.linspace(-1, 1, 300)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, x, y, color, mark, title in [
            (axes[0], X, T, BLUE, "o", f"{len(X)} training points"),
            (axes[1], Xv, Tv, TEAL, "D", f"{len(Xv)} validation points")]:
        ax.plot(g, truth(g), "--", color=GRAY, label="truth")
        ax.scatter(x, y, color=color, marker=mark, s=30 if len(x) < 50 else 10)
        ax.set_title(title); ax.set_xlabel("x"); ax.legend(loc="upper left")
    axes[0].set_ylabel("y")
    plt.tight_layout(); plt.show()


def draw_fit_curves(tr, va, best_step):
    steps = np.arange(len(tr)) * 100
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.plot(steps, tr, color=BLUE, lw=2.2, label="training")
    ax.plot(steps, va, color=TEAL, lw=2.2, ls="--", label="validation")
    ax.axvline(best_step, ls=":", color=INK, label="lowest validation loss")
    ax.set_yscale("log"); ax.set_xlabel("training step")
    ax.set_ylabel("mean squared error"); ax.legend(loc="lower left")
    ax.set_title("Two losses during one training run")
    plt.show()


def draw_two_fits(truth, early, late, X, T):
    g = np.linspace(-1, 1, 400)[:, None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, net, title in [(axes[0], early, "stopped early"),
                           (axes[1], late, "trained to the end")]:
        ax.plot(g, truth(g), "--", color=GRAY, label="truth")
        ax.plot(g, net.forward(g), color=GREEN, lw=2.2, label="network")
        ax.scatter(X, T, color=BLUE, zorder=3, label="training points")
        ax.set_title(title); ax.set_xlabel("x"); ax.set_ylim(-1.8, 1.8)
    axes[0].set_ylabel("y"); axes[0].legend(loc="upper left", fontsize=9.5)
    plt.tight_layout(); plt.show()


def draw_sizes(sizes, train_loss, val_loss):
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.plot(sizes, train_loss, "o-", color=BLUE, lw=2, label="training")
    ax.plot(sizes, val_loss, "D--", color=TEAL, lw=2, label="validation")
    ax.set_xscale("log", base=2); ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel("units in each hidden layer")
    ax.set_ylabel("mean squared error at the end")
    ax.set_title("Six sizes of network"); ax.legend()
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. A layer that bends: XOR
#
# **Why now:** in week 7 one neuron separated two groups with one straight line. Here are four points where no line works.
#
# Each point has two inputs, each 0 or 1. The **label** is the right answer. It is 1 when exactly one input is 1. This problem is called **XOR**, short for "exclusive or".

# %%
# CORE: the four points and their labels.
X_xor = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
t_xor = np.array([0, 1, 1, 0], dtype=float)
print("points:\n", X_xor)
print("labels:", t_xor)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_xor(X_xor, t_xor)

# %% [markdown]
# Before you run the next cell, guess: how many of the four points can one straight line get right at most?
#
# A line is given by a direction and a shift. A point gets class 1 when it lies on the far side. We try many lines and keep the best count.

# %%
# CORE: try many straight lines, and keep the best number of right points.
best_count = 0
for angle in np.linspace(0, 2 * np.pi, 361):
    score = X_xor @ [np.cos(angle), np.sin(angle)]     # one number for each point
    for shift in np.linspace(-2, 2, 81):
        right = np.sum((score > shift) == (t_xor == 1))
        best_count = max(best_count, right)
print("best line gets", best_count, "of 4 right")

# %% [markdown]
# **Notice:** no line that we tried gets all four.
#
# Which linear model $w_1 x_1 + w_2 x_2 + b$ has the smallest squared error? NumPy finds it in one call, `np.linalg.lstsq`.

# %%
# CORE: the best linear model for these labels.
features = np.c_[X_xor, np.ones(4)]           # a column of ones for the bias
best = np.linalg.lstsq(features, t_xor, rcond=None)[0]     # item 0 holds the weights
print("best weights and bias:", best)
print("its predictions:      ", features @ best)

# %% [markdown]
# **Notice:** the best linear model answers 0.5 for every point. It has learned nothing about XOR.
#
# So we add neurons **before** the last one. Such a neuron is a **hidden unit**: the data never say what its value should be. A group of them side by side is a **hidden layer**. A network with at least one hidden layer is a **multilayer perceptron**, or **MLP**.
#
# Our two hidden units use these rules:
#
# $$h_1 = \max(0,\ x_1 - x_2) \qquad h_2 = \max(0,\ x_2 - x_1)$$
#
# The weights fit into one matrix, `W1`. It has one row for each input and one column for each hidden unit.

# %%
# CORE: the weights into the hidden layer, chosen by hand.
W1 = np.array([[1.0, -1.0],     # weights leaving x1, one column per hidden unit
               [-1.0, 1.0]])    # weights leaving x2
Z = X_xor @ W1                  # one row per point, one column per unit
A = np.maximum(0, Z)            # the bend: negative numbers become 0
print("before the bend:\n", Z)
print("hidden values:\n", A)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `X_xor @ W1` | All four points go through both units in one matrix product. |
# | `np.maximum(0, Z)` | Keeps positive numbers and turns negative numbers into 0. |
#
# `Z` is the **pre-activation**: the sums before the bend. `A` is the **activation**: the values after it. The bend itself is the **activation function**.
#
# | Quantity | Shape here | Meaning |
# |---|---|---|
# | `X_xor` | (4, 2) | 4 examples, 2 inputs |
# | `W1` | (2, 2) | 2 inputs, 2 hidden units |
# | `Z` and `A` | (4, 2) | 4 examples, 2 hidden units |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_hidden(A, t_xor)

# %% [markdown]
# **Notice:** the points (0, 0) and (1, 1) have become the same point. Now one straight line is enough. The output neuron adds the two hidden values.

# %%
# CORE: the output neuron adds the two hidden values.
W2 = np.array([[1.0], [1.0]])
Y = A @ W2                      # shape (4, 1)
print("output:", Y[:, 0])
print("labels:", t_xor)

# %% [markdown]
# **Notice:** the output equals the label at all four points. The last neuron can only draw a straight line. The hidden layer moves the points until a line is enough.
#
# Is the bend needed? Here are the same weights without it.

# %%
# CORE: the same weights, but no bend.
print("output without the bend:", (Z @ W2)[:, 0])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_row(Z, t_xor)

# %% [markdown]
# **Notice:** without the bend every output is 0. The points stand in one row, and class 1 sits at both ends. No single cut can separate them.
#
# ## 2. Without the bend, layers collapse
#
# **Why now:** the hidden layer had a small bend. Take it out, and see what many layers can do.
#
# Start with one input. Layer 1 computes $3x + 1$. Layer 2 computes $2x + 5$ from the result.

# %%
# CORE: two layers without a bend, at three inputs.
x = np.array([1.0, -1.0, 0.0])
first = 3 * x + 1
second = 2 * first + 5
print("after layer 1:", first)
print("after layer 2:", second)

# %% [markdown]
# Can one layer do the same? Multiply out: $2(3x + 1) + 5 = 6x + 7$.

# %%
# CORE: one layer that does both at once.
print("6x + 7:", 6 * x + 7)

# %% [markdown]
# **Notice:** the same three numbers. Now add a third layer: times -1, plus 4. Guess the shape of the whole curve before you run the cell.

# %%
# CORE: a third layer on top.
third = -1 * second + 4
print("three layers:", third)
print("-6x - 3:     ", -6 * x - 3)

# %% [markdown]
# **Notice:** three layers are again one straight line.
#
# The same holds for matrices. Here are two inputs and two weight matrices. Their product does both layers at once.

# %%
# CORE: two matrices, and their product.
M1 = np.array([[1.0, 2.0], [0.0, 1.0]])
M2 = np.array([[1.0, 0.0], [3.0, 1.0]])
point = np.array([1.0, 2.0])
print("M1 @ M2:\n", M1 @ M2)
print("layer by layer:", (point @ M1) @ M2)
print("one matrix:    ", point @ (M1 @ M2))

# %% [markdown]
# Now put the bend between the two layers of the one-input example. It is called **ReLU**: it turns negative numbers into 0.

# %%
# CORE: the same two layers, with ReLU between them.
bent = np.maximum(0, first)
print("after ReLU:   ", bent)
print("after layer 2:", 2 * bent + 5)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_corner()

# %% [markdown]
# **Notice:** at $x = -1$ the value -2 became 0, so the output is 5 and not 1. The line now has a corner.
#
# Now we test this on three larger random layers. First, without a bend, we compare them with one matrix and one bias.

# %%
# CORE: three random layers, and the single layer that equals them.
rng = np.random.default_rng(0)
Ws = [rng.normal(size=s) for s in [(4, 6), (6, 5), (5, 2)]]
bs = [rng.normal(size=n) for n in [6, 5, 2]]
X8 = rng.normal(size=(8, 4))
one_W = Ws[0] @ Ws[1] @ Ws[2]
one_b = (bs[0] @ Ws[1] + bs[1]) @ Ws[2] + bs[2]

# %% [markdown]
# `rng` is a random number generator with a fixed **seed**, 0. So you get the same numbers on every run.
#
# Now a function that runs all three layers, with or without ReLU between them.

# %%
# CORE: run the three layers. `bend` switches ReLU on.
def run(X, bend):
    h = X
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W + b
        if bend and i < len(Ws) - 1:          # no bend after the last layer
            h = np.maximum(0, h)
    return h

# %%
# CORE: are three layers the same as one?
same = np.allclose(run(X8, bend=False), X8 @ one_W + one_b)
print("without ReLU, equal to one layer:", same)
same = np.allclose(run(X8, bend=True), X8 @ one_W + one_b)
print("with ReLU,    equal to one layer:", same)

# %% [markdown]
# Maybe another single layer could match the bent network. A second test rules that out. A layer $f(x) = xW + b$ always satisfies $f(a) + f(-a) = 2 f(0)$.

# %%
# CORE: the gap f(a) + f(-a) - 2 f(0) is zero for every single layer.
a = rng.normal(size=(1, 4))
zero = np.zeros((1, 4))
for bend in (False, True):
    gap = run(a, bend) + run(-a, bend) - 2 * run(zero, bend)
    print("with ReLU   " if bend else "without ReLU", gap[0])

# %% [markdown]
# **Notice:** without ReLU the gap is zero, up to tiny rounding. With ReLU it is not. So no single layer equals the bent network.
#
# A bend between layers is called a **nonlinearity**. Without one, a hundred layers can do no more than one.
#
# ## 3. Three activation functions
#
# **Why now:** any bend will do. Three are used most, and they treat the gradient differently.
#
# - **ReLU:** $\max(0, x)$.
# - **tanh:** an S-shaped curve from -1 to 1.
# - **GELU:** $x \cdot \Phi(x)$. Here $\Phi(x)$ is the area under the bell curve to the left of $x$.
#
# The **slope** of each one decides how much of a gradient gets back through it.

# %%
# CORE: ReLU, and the slopes of ReLU and tanh.
def relu(x):   return np.maximum(0, x)
def d_relu(x): return (x > 0).astype(float)     # 1 where x is positive, else 0
def d_tanh(x): return 1 - np.tanh(x) ** 2

# %% [markdown]
# For GELU, Python's `math.erf` gives the area: $\Phi(x) = \frac{1}{2}\left(1 + \mathrm{erf}(x / \sqrt{2})\right)$. The bell curve itself is written $\phi(x)$. The slope of GELU is $\Phi(x) + x\,\phi(x)$.

# %%
# CORE: GELU and its slope.
erf = np.vectorize(math.erf)      # lets math.erf work on a whole array
def Phi(x):    return 0.5 * (1 + erf(x / math.sqrt(2)))
def phi(x):    return np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
def gelu(x):   return x * Phi(x)
def d_gelu(x): return Phi(x) + x * phi(x)

ACTS = {"ReLU": (relu, d_relu), "tanh": (np.tanh, d_tanh), "GELU": (gelu, d_gelu)}

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_acts(ACTS)

# %% [markdown]
# Check each slope formula against a nudge, as in week 4. We move the input a tiny bit both ways and measure.

# %%
# CORE: formula against nudge, for all three functions.
eps = 1e-5
pts = np.array([-3.0, -1.2, 0.3, 2.0])
for name, (f, d) in ACTS.items():
    numeric = (f(pts + eps) - f(pts - eps)) / (2 * eps)
    print(f"{name:5s} formula {d(pts)}   nudge {numeric}")

# %% [markdown]
# **Notice:** formula and nudge agree everywhere. At $x = -3$ ReLU passes back nothing, and tanh passes back about 1 percent.
#
# Now guess: tanh gets the input 3, and a gradient of 1 arrives. How much gets through?

# %%
# CORE: the numbers of the lesson page.
print("ReLU at  2: output", relu(2.0), " slope", d_relu(np.array(2.0)))
print("ReLU at -3: output", relu(-3.0), " slope", d_relu(np.array(-3.0)))
print(f"tanh at  3: output {np.tanh(3.0):.3f}  slope {d_tanh(3.0):.3f}")
for v in [-1.0, 1.0]:
    out, slope = float(gelu(v)), float(d_gelu(v))
    print(f"GELU at {v:2.0f}: output {out:.3f}  slope {slope:.3f}")

# %% [markdown]
# **Notice:** a ReLU unit that gets negative sums for **every** example passes back nothing. It is a **dead unit**. A tanh unit far from 0 has a slope near 0. It is **saturated**.
#
# Now put three units in a row. The gradient is multiplied by each slope.

# %%
# CORE: three units in a row, each with the input 1.
print(f"ReLU: {d_relu(np.array(1.0)) ** 3:.3f}")
print(f"tanh: {d_tanh(1.0):.2f} x 3 times = {d_tanh(1.0) ** 3:.3f}")

# %% [markdown]
# **Notice:** ReLU keeps the whole gradient here. tanh keeps only 0.074 of it. Week 11 shows how deep networks deal with this.
#
# ## 4. Curves out of hinges
#
# **Why now:** one bend solved four points. What can many bends do?
#
# A **hinge** is one ReLU: flat, then a straight ramp. `relu(x - 1)` has its bend at $x = 1$. Three hinges added together make a triangle.

# %%
# CORE: add three hinges.
def bump(x):
    return relu(x) - 2 * relu(x - 1) + relu(x - 2)

places = np.array([0, 0.5, 1, 1.5, 2, 3])
print("x:   ", places)
print("bump:", bump(places))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bump()

# %% [markdown]
# **Notice:** from $x = 2$ on, the slopes 1, -2 and 1 add up to 0. So the sum stays flat.
#
# A sum of hinges is a line that changes slope at each bend. So we can copy any curve with no training. Here is the curve of the lesson page.

# %%
# CORE: the target curve.
def target(x):
    return 0.75 * np.sin(5 * x) + 0.35 * x

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_target(target)

# %% [markdown]
# Put the bends at evenly spaced points. Each output weight is the **change** of slope at its bend.

# %%
# CORE: a network of n hinges through n + 1 points of f.
def hinge_network(f, n_hinges, lo=-1.0, hi=1.0):
    knots = np.linspace(lo, hi, n_hinges + 1)          # the points on the curve
    slopes = np.diff(f(knots)) / np.diff(knots)        # slope of each straight piece
    out_w = np.diff(slopes, prepend=0.0)               # change of slope at each bend
    bias = f(knots[0])                                 # the height at the start
    return lambda x: relu(x[:, None] - knots[:-1]) @ out_w + bias

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.linspace(lo, hi, n_hinges + 1)` | Evenly spaced places from `lo` to `hi`. |
# | `np.diff(...)` | Each item minus the item before it. |
# | `x[:, None] - knots[:-1]` | Every input minus every bend place. |
# | `lambda x: ...` | A short function with the input `x`. It is the finished network. |
#
# Now measure the largest error for 4, 10 and 40 hinges. `hinge_network(target, n)(grid)` has two pairs of brackets in a row. The first pair makes the network, and the second pair runs it.

# %%
# CORE: the largest gap between the network and the curve.
grid = np.linspace(-1, 1, 601)
for n in [4, 10, 13, 14, 40]:
    gap = np.abs(hinge_network(target, n)(grid) - target(grid)).max()
    print(f"{n:2d} hinges: largest error {gap:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_hinges(target, hinge_network, [4, 10, 40])

# %% [markdown]
# **Notice:** more hinges give a smaller largest error. With evenly spaced bends, 13 hinges give 0.055. With 14 hinges the error, 0.047, is below 0.05.
#
# The same function copies other curves too, on other ranges.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_hinges(lambda x: np.sin(x) + 0.4 * np.cos(3 * x), hinge_network, [4, 10, 40], 0, 6)

# %% [markdown]
# This fact has a name, **universal approximation**. With enough hinges, a ReLU network can follow any continuous curve on a limited range. It has three limits:
#
# - It does not say how many units you need.
# - It does not say that training will find the weights.
# - It says nothing about inputs outside the range.
#
# The number and kind of units limit which curves a network can draw. This is its **capacity**. Here we knew the curve and placed the bends ourselves. Training has to find them from examples.
#
# ## 5. One round of training, by hand
#
# **Why now:** so far we chose the weights by hand. From now on the network finds them.
#
# Training repeats four operations: **forward, loss, backward, update**. We do one round with the small network of the lesson page.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_small_net()

# %%
# CORE: the input, the target and the starting weights.
x1 = np.array([[1.0, 2.0]])
target1 = np.array([[1.0]])
W1 = np.array([[0.5, -1.0], [0.5, 0.25]])
b1 = np.array([0.0, 0.0])
W2 = np.array([[1.0], [-0.8]])
b2 = np.array([0.1])

# %% [markdown]
# **Forward.** Guess the two sums of the hidden units before you run the cell.

# %%
# CORE: the forward pass.
Z = x1 @ W1 + b1          # sums of the hidden units
A = relu(Z)               # hidden values
Y = A @ W2 + b2           # prediction
print("Z =", Z, " A =", A, " prediction =", Y)

# %% [markdown]
# **Loss.** The loss is the squared gap between prediction and target. Its slope, $2 (y - t)$, is the first gradient on the way back.

# %%
# CORE: the loss, and its slope for the prediction.
loss = np.mean((Y - target1) ** 2)
dY = 2 * (Y - target1) / len(x1)     # len(x1) is the number of examples, here 1
print("loss =", round(loss, 4), "  dY =", dY)

# %% [markdown]
# **Backward, output layer.** Each output weight gets its hidden value times `dY`. Hidden unit 2 gave 0. Guess the gradient of its output weight, -0.8.

# %%
# CORE: gradients of the output weights and bias.
dW2 = A.T @ dY            # A.T is A with rows and columns swapped
db2 = dY.sum(axis=0)
print("dW2 =", dW2.ravel(), "  db2 =", db2)

# %% [markdown]
# **Backward, through the hidden layer.** First the gradient goes back through the output weights. Then it goes through the **gate** of ReLU: open (slope 1) or closed (slope 0).

# %%
# CORE: back to the hidden units, then through the gate.
dA = dY @ W2.T            # gradient of the hidden values
dZ = dA * (Z > 0)         # the gate: closed where the sum was negative
print("dA =", dA, "  dZ =", dZ + 0.0)

# %%
# CORE: gradients of the first weights and biases.
dW1 = x1.T @ dZ           # each input times each dz
db1 = dZ.sum(axis=0)
print("dW1 =\n", dW1)
print("db1 =", db1)

# %% [markdown]
# **Notice:** the second column of `dW1` is zero. That unit was switched off, so this example teaches it nothing.
#
# **Update.** Each new value is the old value minus 0.05 times its gradient. The 0.05 is the **learning rate**.

# %%
# CORE: one step of gradient descent.
lr = 0.05
new_W1, new_b1 = W1 - lr * dW1, b1 - lr * db1
new_W2, new_b2 = W2 - lr * dW2, b2 - lr * db2
print("new W1 =\n", new_W1)
print("new b1 =", new_b1, "\nnew W2 =", new_W2.ravel(), " new b2 =", new_b2)

# %%
# CORE: the forward pass again, with the new weights.
new_Y = relu(x1 @ new_W1 + new_b1) @ new_W2 + new_b2
print("new prediction:", new_Y[0, 0].round(3))
print("new loss:", np.mean((new_Y - target1) ** 2).round(3))

# %% [markdown]
# **Notice:** the loss fell from 0.36 to 0.006 in one round.
#
# ### A mistake: the forgotten gate
#
# Suppose someone leaves out `* (Z > 0)`. The code runs and shows no error message. Guess the gradients of the two weights into unit 2.

# %%
# CORE: the same backward pass with one line changed.
dZ_bug = dY @ W2.T                  # mistake: the gate * (Z > 0) is missing
dW1_bug = x1.T @ dZ_bug
print("dZ  =", dZ_bug)
print("weights into unit 2:", dW1_bug[:, 1])

# %% [markdown]
# Unit 2 was switched off, yet its weights get -0.96 and -1.92. How can we find out that this is wrong? We nudge one weight a little both ways and measure the loss.

# %%
# CORE: the loss for any first weight matrix.
def loss_with(W):
    Y_new = relu(x1 @ W + b1) @ W2 + b2
    return np.mean((Y_new - target1) ** 2)

# %%
# CORE: nudge the two weights into unit 2 (column 1 of W1).
checks = []
for row in [0, 1]:
    up, down = W1.copy(), W1.copy()
    up[row, 1] += 1e-5
    down[row, 1] -= 1e-5
    checks.append((loss_with(up) - loss_with(down)) / 2e-5)
print("nudge says:", np.array(checks))

# %% [markdown]
# **Notice:** the loss does not move at all, so the true gradients are 0. The code with the mistake says otherwise. Now the repair.

# %%
# CORE: the fix. Put the gate back.
dZ_fixed = (dY @ W2.T) * (Z > 0)    # fixed
dW1_fixed = x1.T @ dZ_fixed
print("weights into unit 2:", dW1_fixed[:, 1] + 0.0)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_gate_check(dW1_bug[:, 1], dW1_fixed[:, 1], checks)

# %% [markdown]
# ## 6. A network of any size
#
# **Why now:** you did one example, number by number. A real batch needs whole matrices.
#
# A **batch** is a group of examples that go through together. With $N$ examples, the six lines of the backward pass are:
#
# | Line | Shape | Why |
# |---|---|---|
# | $d\hat{Y} = \frac{2}{N}(\hat{Y} - T)$ | (N, 1) | slope of the loss |
# | $dW_2 = A^\top d\hat{Y}$ | (h, 1) | input of the layer times arriving gradient |
# | $db_2$ = sum of the rows of $d\hat{Y}$ | (1,) | a bias has the input 1 |
# | $dA = d\hat{Y}\, W_2^\top$ | (N, h) | back through the weights |
# | $dZ = dA \odot f'(Z)$ | (N, h) | through the activation, entry by entry |
# | $dW_1 = X^\top dZ$, and $db_1$ likewise | (d, h) | same rule as for $dW_2$ |
#
# Here $d$ is the number of inputs and $h$ the number of hidden units. $\odot$ means entry by entry. A gradient always has the shape of the thing it belongs to.
#
# The class below repeats these lines for any number of layers.

# %%
# CORE: a network of any size. This long cell is one definition.
class MLP:
    def __init__(self, sizes, act="ReLU", seed=0):
        rng = np.random.default_rng(seed)
        self.f, self.df = ACTS[act] if act in ACTS else (lambda x: x, np.ones_like)
        self.W = [rng.normal(size=(n, m)) * np.sqrt(2 / n)
                  for n, m in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(m) for m in sizes[1:]]

    def forward(self, X):
        self.inputs, self.Z = [], []        # remember what the backward pass needs
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            self.inputs.append(h)
            z = h @ W + b
            self.Z.append(z)
            h = self.f(z) if i < len(self.W) - 1 else z   # no bend after the last layer
        return h

    def backward(self, dZ):
        dW, db = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            dW[i] = self.inputs[i].T @ dZ
            db[i] = dZ.sum(axis=0)
            if i > 0:
                dZ = (dZ @ self.W[i].T) * self.df(self.Z[i - 1])
        return dW, db

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `class MLP:` | A plan for making networks (week 1). |
# | `sizes` | The number of units in each layer, for example `[2, 5, 1]`. |
# | `self.f, self.df = ...` | The activation and its slope. `"none"` gives no bend. |
# | `np.sqrt(2 / n)` | Keeps the starting weights at a sensible size. Week 11 explains why. |
# | `self.b = ...` | All biases start at 0. |
# | `self.inputs`, `self.Z` | The forward pass saves each layer's input and sums. |
# | `for i in reversed(...)` | Goes from the last layer back to the first. |
# | `dW[i] = self.inputs[i].T @ dZ` | Input of the layer, transposed, times the arriving gradient. |
# | `(dZ @ self.W[i].T) * self.df(...)` | Back through the weights, then through the gate. |
#
# Does it give the numbers of section 5? We copy the small network into it.

# %%
# CORE: the small example again, now inside the class.
small = MLP([2, 2, 1], act="ReLU")
small.W, small.b = [W1, W2], [b1, b2]
dW, db = small.backward(2 * (small.forward(x1) - target1))
print("first weights:\n", dW[0])
print("output weights:", dW[1].ravel())

# %% [markdown]
# **Notice:** the same gradients as by hand.
#
# For two classes the network gives one **score**. The **sigmoid** (week 7) turns it into a probability $p$. The loss is **binary cross-entropy** (week 7). The first backward line becomes $(p - t)/N$.

# %%
# CORE: sigmoid, and binary cross-entropy computed from scores.
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def bce(z, t):     # this form stays safe for very large scores
    return np.mean(np.maximum(z, 0) - z * t + np.log1p(np.exp(-np.abs(z))))

# %% [markdown]
# ### Gradient check
#
# One example is not proof. A **gradient check** nudges every weight and bias, one at a time, and compares:
#
# $$\text{slope} \approx \frac{L(w + \epsilon) - L(w - \epsilon)}{2\epsilon}$$
#
# Here $L$ is the loss, $w$ is one weight, and $\epsilon$ is the size of the nudge.

# %%
# CORE: a network with two hidden layers, and 10 random examples.
rng = np.random.default_rng(1)
Xc = rng.normal(size=(10, 2))
tc = rng.integers(0, 2, size=(10, 1)).astype(float)
net = MLP([2, 5, 4, 1], act="tanh", seed=1)
z = net.forward(Xc)
dW, db = net.backward((sigmoid(z) - tc) / len(Xc))

# %%
# CORE: the gradient of every number in P, by nudging.
def numeric_grad(net, P, X, t, eps=1e-5):
    G = np.zeros_like(P)
    for idx in np.ndindex(P.shape):     # every position in P
        keep = P[idx]
        P[idx] = keep + eps
        up = bce(net.forward(X), t)
        P[idx] = keep - eps
        down = bce(net.forward(X), t)
        P[idx] = keep                   # put the old value back
        G[idx] = (up - down) / (2 * eps)
    return G

# %%
# CORE: compare the two, layer by layer.
for i in range(3):
    gW = numeric_grad(net, net.W[i], Xc, tc)
    gb = numeric_grad(net, net.b[i], Xc, tc)
    off_W, off_b = np.abs(gW - dW[i]).max(), np.abs(gb - db[i]).max()
    print(f"layer {i}: shape {dW[i].shape}  largest difference: "
          f"weights {off_W:.1e}, biases {off_b:.1e}")

# %% [markdown]
# **Notice:** every difference is tiny. Formulas and nudges agree. Also, each `dW` has the shape of its `W`.
#
# ## 7. Train on a spiral
#
# **Why now:** the loop works for one example. Now use it to separate two groups.
#
# The data are two spirals that wind into each other. There are 300 points, 150 in each class.

# %%
# CORE: make the two spirals.
def make_spiral(n=300, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) % 2                        # classes 0, 1, 0, 1, ...
    u = rng.uniform(0.05, 1, size=n)            # how far along the spiral
    angle = u * 2.6 * np.pi + t * np.pi
    X = np.c_[u * np.cos(angle), u * np.sin(angle)] * 2
    X = X + rng.normal(size=(n, 2)) * 0.05      # a little noise
    return X, t[:, None].astype(float)

# %%
# CORE: the data of this section.
Xs, ts = make_spiral()
print("inputs:", Xs.shape, "  labels:", ts.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_spiral(Xs, ts)

# %% [markdown]
# The loop uses **mini-batches** (week 6): each step sees 50 random points.

# %%
# CORE: forward, loss, backward, update, many times.
def train(net, X, t, steps=4000, lr=0.3, batch=50, seed=0):
    rng, history = np.random.default_rng(seed), []
    for step in range(steps):
        rows = rng.integers(0, len(X), size=batch)
        z = net.forward(X[rows])                                # forward
        history.append(bce(z, t[rows]))                         # loss
        dW, db = net.backward((sigmoid(z) - t[rows]) / batch)   # backward
        for i in range(len(net.W)):                             # update
            net.W[i] -= lr * dW[i]
            net.b[i] -= lr * db[i]
    return history

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `rows = rng.integers(...)` | Picks 50 random row numbers. |
# | `net.forward(X[rows])` | One score for each of the 50 points. |
# | `history.append(...)` | Saves the loss, so we can draw it. |
# | `net.backward(...)` | All gradients, from $(p - t)/N$ back. |
# | `net.W[i] -= lr * dW[i]` | One step of gradient descent. `-=` means "subtract from it". |
#
# Now three networks of the same size: no bend, ReLU and tanh. Guess which ones can follow the spirals.
#
# The **accuracy** is the share of points on the right side. An accuracy of 1.00 means all of them.

# %%
# CORE: train three networks that differ only in their activation.
nets, histories = {}, {}
for act in ["none", "ReLU", "tanh"]:
    nets[act] = MLP([2, 24, 24, 1], act=act, seed=0)
    histories[act] = train(nets[act], Xs, ts)
    scores = nets[act].forward(Xs)
    right = np.mean((scores > 0) == (ts > 0.5))     # share of points on the right side
    print(f"{act:5s} final loss {bce(scores, ts):.3f}   accuracy {right:.2f}")

# %%
# CORE: how many weights does each network have?
print("weights:", sum(W.size for W in nets["none"].W))
print("biases: ", sum(b.size for b in nets["none"].b))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_boundaries(nets, Xs, ts)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_histories(histories)

# %% [markdown]
# **Notice:** the network with no bend has 648 weights and still draws one straight border. The other two have the same sizes and follow the spirals.
#
# ## 8. Overfitting, and how to see it
#
# **Why now:** in section 7 we measured the network on the points it trained on. Is that a fair test?
#
# The task now is to predict a number, not a class. The true rule is $y = 0.8 \sin(3x)$. We measure it with **noise**: a random error on every point.
#
# We train on only 14 points, the ones of the lesson page. We hold back 200 other points. They are the **validation set**. The 14 points are the **training set**.

# %%
# CORE: the true rule and the 14 training points.
truth = lambda x: 0.8 * np.sin(3 * x)
Xtr = np.array([-0.91, -0.86, -0.63, -0.50, -0.39, -0.22, 0.02,
                -0.07, 0.20, 0.39, 0.56, 0.66, 0.73, 0.85])[:, None]
Ttr = np.array([-0.49, -0.37, -0.36, -1.11, -0.69, -0.15, -0.02,
                -0.18, 0.41, 0.92, 0.83, 0.48, 0.48, 0.73])[:, None]

# %%
# CORE: the 200 validation points, never used for training.
rng = np.random.default_rng(2)
Xva = rng.uniform(-1, 1, size=(200, 1))
Tva = truth(Xva) + 0.3 * rng.normal(size=(200, 1))

def mse(net, X, T):                       # mean squared error
    return np.mean((net.forward(X) - T) ** 2)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_data(truth, Xtr, Ttr, Xva, Tva)

# %% [markdown]
# **Notice:** the points do not lie on the dashed truth. Would a curve through all 14 points be good news? Decide before you go on.
#
# This network has two hidden layers. The lesson page uses one hidden layer, other validation points and another update rule, Adam (week 6). So the numbers here differ from the page.

# %%
# CORE: a tanh network that is able to wiggle.
def new_net(hidden, seed=0):
    net = MLP([1, hidden, hidden, 1], act="tanh", seed=seed)
    net.b[0] += np.random.default_rng(seed).uniform(-1, 1, size=hidden)   # spread bends
    net.W[0] *= 2.0                                                       # steeper
    return net

# %% [markdown]
# The next function trains on all its points at once. Every 100 steps it measures both losses. It keeps a copy of the weights with the lowest validation loss.

# %%
# CORE: train, watch the validation loss, and keep the best weights.
def fit(hidden, X=Xtr, T=Ttr, steps=12000, lr=0.04):
    net, tr, va, best = new_net(hidden), [], [], (np.inf, 0, None)
    for step in range(steps + 1):
        if step % 100 == 0:                       # every 100th step
            tr.append(mse(net, X, T))
            va.append(mse(net, Xva, Tva))
            if va[-1] < best[0]:
                best = (va[-1], step, ([W.copy() for W in net.W],
                                       [b.copy() for b in net.b]))
        dW, db = net.backward(2 * (net.forward(X) - T) / len(X))
        for i in range(len(net.W)):
            net.W[i] -= lr * dW[i]
            net.b[i] -= lr * db[i]
    return net, tr, va, best

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `if step % 100 == 0:` | `%` gives the remainder, so this is true every 100 steps. |
# | `va[-1] < best[0]` | Is the newest validation loss the lowest so far? |
# | `W.copy()` | A copy. Without it, the saved weights would keep changing. |
# | `2 * (... - T) / len(X)` | The first backward line for squared error. |

# %%
# CORE: train 30 units in each hidden layer.
net, tr, va, best = fit(hidden=30)
print(f"start of training: train {tr[0]:.3f}  validation {va[0]:.3f}")
print(f"best validation:   {best[0]:.3f} at step {best[1]}")
print(f"end of training:   train {tr[-1]:.3f}  validation {va[-1]:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_fit_curves(tr, va, best[1])

# %% [markdown]
# **Notice:** the training loss ends near 0. The validation loss is lowest at step 600 and then rises.
#
# Both curves also have short spikes, where a loss jumps up and comes back.
#
# Now put the best saved weights into a second network, and draw both.

# %%
# CORE: a network with the weights from the best step.
early = new_net(30)
early.W, early.b = best[2]
print("validation loss of the saved weights:", mse(early, Xva, Tva).round(3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_fits(truth, early, net, Xtr, Ttr)

# %% [markdown]
# **Notice:** the long run bends to reach single points. It has learned the noise as well as the curve. This is **overfitting**.
#
# Keeping the weights from the best validation step is **early stopping**.
#
# How low can the validation loss go? Even the true curve misses the noisy points.

# %%
# CORE: the validation loss of the truth itself.
print("truth on the validation points:", np.mean((truth(Xva) - Tva) ** 2).round(3))

# %% [markdown]
# **Notice:** even the true rule scores 0.101. That part of the loss comes from the noise. Do not expect a validation loss much below it.

# %% [markdown]
# Now compare six sizes. They all get the same 14 points and the same number of steps.

# %%
# CORE: train six sizes.
sizes = [1, 2, 4, 8, 16, 32]
results = [fit(h) for h in sizes]
print("units   train   validation   best validation")
for h, (_, tr_, va_, best_) in zip(sizes, results):
    print(f"{h:5d}   {tr_[-1]:.3f}     {va_[-1]:.3f}          {best_[0]:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sizes(sizes, [r[1][-1] for r in results], [r[2][-1] for r in results])

# %% [markdown]
# **Notice:** the training loss is lowest for the large networks. The validation loss at the end is lowest for 4 units.
#
# One unit has the highest training loss of the six. It is too limited for this curve. This is **underfitting**.
#
# There are three common cures for overfitting:
#
# - Get more data.
# - Use a smaller network.
# - Stop early.
#
# You have seen the last two. Now try the first one, with 112 training points.

# %%
# CORE: the same large network, with more data.
rng = np.random.default_rng(8)
Xmore = rng.uniform(-1, 1, size=(112, 1))
Tmore = truth(Xmore) + 0.3 * rng.normal(size=(112, 1))
_, tr_m, va_m, _ = fit(30, Xmore, Tmore)
print(f"112 points, end of training: train {tr_m[-1]:.3f}  validation {va_m[-1]:.3f}")

# %% [markdown]
# **Notice:** the two losses now end close together. The validation loss, 0.108, is lower than the 0.163 of the run with 14 points.
#
# We chose the size and the stopping step by looking at the validation set. So a final, honest score needs a third group of points. It is the **test set**, used only once at the end.
#
# ## Recap
#
# - A hidden layer with a bend moves the points so that a straight cut works.
# - Without a bend, all layers multiply into one.
# - The slope of the activation decides how much of the gradient gets through.
# - Enough hinges can follow any continuous curve on a limited range.
# - Training is forward, loss, backward, update.
# - Each layer's gradient is its input, transposed, times the gradient that arrives.
# - Check gradients by nudging before you trust them.
# - Watch a validation set. The training loss cannot tell you when to stop.
#
# Next: open the practice notebook and write these pieces yourself.
