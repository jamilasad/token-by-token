# %% [markdown]
# # Week 6 · Optimization: gradient descent
#
# Week 5 gave you a number that should get small: the average surprise. It is one kind of **loss**, a score for how wrong a model is.
#
# This week you write the code that makes a loss small. A model has numbers that we may change. Each one is a **parameter**, also called a **weight**.
#
# The method is **gradient descent**: take a small step against the slope, and repeat. Everything here is NumPy.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and find out why.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS:` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in every picture**
#
# | Color | Meaning |
# |---|---|
# | Blue | where you stand: the parameter |
# | Amber | the slope or gradient |
# | Rose | the loss (the height), or a mistake |
# | Teal | memory: what a method keeps from earlier steps |
# | Green | right, fixed |
#
# When several methods share one map, each path gets its own color. Plain descent is blue, mini-batch amber, momentum teal, Adam violet.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Slope (week 4):** how much the output moves when the input moves by one unit.
# - **Nudge (week 4):** change a number a tiny bit, and measure what happens.
# - **Gradient (week 4):** the list of slopes, one for each parameter. It points straight uphill.
# - **Average surprise (week 5):** a number that says how wrong a model is.
#
# First we load the libraries.

# %%
# CORE: load the libraries.
import math
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. It also copies the random numbers of the lesson page, so that our data match the page. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, ROSE, TEAL = "#2747D4", "#B7791F", "#C62F45", "#0B8A94"
GREEN, VIOLET, GRAY, INK = "#17694A", "#7A4BC4", "#A8AEBD", "#333B55"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def page_random(seed):
    """The random numbers of the lesson page, between 0 and 1."""
    state = [seed & 0xFFFFFFFF]

    def uniform():
        state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = state[0]
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & 0xFFFFFFFF
        return (t ^ (t >> 14)) / 4294967296
    return uniform


def page_normal(uniform):
    """One random number with mean 0 and spread 1, made as the page does."""
    u = v = 0.0
    while u == 0:
        u = uniform()
    while v == 0:
        v = uniform()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def _curve(ax, f, lo, hi, title, top=None):
    g = np.linspace(lo, hi, 300)
    ax.plot(g, f(g), color=ROSE, lw=2)
    ax.set_xlabel("parameter w", color=BLUE)
    ax.set_ylabel("loss", color=ROSE)
    ax.set_title(title)
    if top is not None:
        ax.set_ylim(0, top)


def draw_start(f, slope, w):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    _curve(ax, f, -3, 7, "The loss curve, and where you stand", 28)
    t = np.array([w - 1.1, w + 1.1])
    ax.plot(t, f(w) + slope(w) * (t - w), color=AMBER, lw=3)
    ax.plot(w, f(w), "o", color=BLUE, ms=11)
    ax.annotate(f"you: w = {w:g}\nloss {f(w):g}, slope {slope(w):g}", (w, f(w)),
                xytext=(0.2, 18), arrowprops=dict(arrowstyle="->", color=INK))
    ax.plot(2, f(2), "*", color=GREEN, ms=14)
    ax.text(2, 3, "bottom: w = 2", ha="center", color=GREEN)
    plt.show()


def draw_descent(f, path, title):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    _curve(ax, f, -3, 7, title, 28)
    ax.plot(path, f(np.array(path)), "o-", color=BLUE, ms=7)
    for i, w in enumerate(path[:4]):
        ax.annotate(f"w = {w:.2f}", (w, f(w)), xytext=(10, 2 - 2 * i),
                    textcoords="offset points", color=BLUE)
    plt.show()


def draw_wrong_sign(f, wrong, right):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    _curve(ax, f, -5.5, 5, "One sign decides the direction", 48)
    ax.plot(wrong, f(np.array(wrong)), "x--", color=ROSE, ms=10, mew=2.5,
            label="w + lr * slope (mistake)")
    ax.plot(right, f(np.array(right)), "o-", color=GREEN, ms=7,
            label="w - lr * slope (fixed)")
    ax.legend(loc="upper center")
    plt.show()


def draw_rates(f, runs):
    """runs: list of (title, path)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharey=True)
    for ax, (title, path) in zip(axes.ravel(), runs):
        _curve(ax, f, -3.5, 7.5, title, 32)
        ax.plot(path, f(path), "o-", color=BLUE, ms=5, lw=1.2)
        ax.plot(path[0], f(path[0]), "s", color=INK, ms=8)
        ax.text(path[0] - 0.3, f(path[0]) - 1, "start", ha="right", color=INK)
    plt.tight_layout()
    plt.show()


def draw_bends(runs):
    """runs: list of (title, path) on the sharper valley 2.5 d^2."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    g = np.linspace(-1.3, 1.3, 200)
    for ax, (title, path) in zip(axes, runs):
        ax.plot(g, 2.5 * g ** 2, color=ROSE, lw=2)
        ax.plot(path, 2.5 * path ** 2, "o-", color=BLUE, ms=8)
        ax.set_title(title)
        ax.set_xlabel("distance d from the bottom", color=BLUE)
        ax.set_ylabel("loss", color=ROSE)
    plt.tight_layout()
    plt.show()


def draw_valleys(f, paths=()):
    """paths: list of (name, path, color, marker)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _curve(ax, f, -2.6, 6.8, "A curve with two valleys", 11)
    for w, name in [(-0.86, "deeper valley\n(global minimum)"),
                    (4.60, "higher valley\n(local minimum)")]:
        ax.annotate(name, (w, f(w) - 0.1), xytext=(w, 7.8), ha="center",
                    arrowprops=dict(arrowstyle="->", color=GRAY))
    for name, path, color, marker in paths:
        ax.plot(path, f(path), marker + "-", color=color, ms=7, label=name)
    if paths:
        ax.legend(loc="upper center")
    plt.show()


def _map(ax, f, xlim, ylim, log=True):
    X, Y = np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim, 200))
    Z = f(np.array([X, Y]))
    levels = np.unique(np.quantile(Z, np.linspace(0.01, 0.95, 13)))
    ax.contour(X, Y, Z, levels=levels, colors=GRAY, linewidths=0.9)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("parameter x", color=BLUE)
    ax.set_ylabel("parameter y", color=BLUE)


STYLE = {"plain": (BLUE, "o", "-"), "momentum": (TEAL, "s", "-"),
         "Adam": (VIOLET, "^", "-")}


def draw_map(f, paths=(), title="", xlim=(-2.6, 2.6), ylim=(-1.8, 1.8)):
    """paths: list of (name, path, color, marker)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    _map(ax, f, xlim, ylim)
    for name, path, color, marker in paths:
        ax.plot(path[:, 0], path[:, 1], marker + "-", ms=4, lw=1.4, color=color,
                label=name)
    if paths:
        ax.plot(*paths[0][1][0], "o", mfc="none", mec=INK, ms=13)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title(title)
    plt.show()


def draw_saddle(f):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6),
                             gridspec_kw={"width_ratios": [1.3, 1, 1]})
    _map(axes[0], f, (-2.2, 2.2), (-3, 3))
    axes[0].plot(0, 0, "X", color=ROSE, ms=12)
    axes[0].set_title("Map: flat at the center (X)")
    g = np.linspace(-2.2, 2.2, 200)
    axes[1].plot(g, 0.5 * g ** 2, color=ROSE, lw=2)
    axes[1].set_title("Cut along x: a bottom")
    axes[1].set_xlabel("parameter x (y = 0)", color=BLUE)
    g = np.linspace(-3, 3, 200)
    axes[2].plot(g, -0.5 * g ** 2 + 0.08 * g ** 4, color=ROSE, lw=2)
    axes[2].set_title("Cut along y: a top")
    axes[2].set_xlabel("parameter y (x = 0)", color=BLUE)
    for ax in axes[1:]:
        ax.set_ylabel("loss", color=ROSE)
    plt.tight_layout()
    plt.show()


def draw_data(x, y, line=None, title="64 points"):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(x, y, "o", color=INK, ms=5, label="data")
    if line is not None:
        g = np.array([x.min(), x.max()])
        ax.plot(g, line[0] * g + line[1], color=BLUE, lw=2.5,
                label=f"model: w = {line[0]:g}, b = {line[1]:g}")
    ax.set_xlabel("input x")
    ax.set_ylabel("target y")
    ax.set_title(title)
    ax.legend()
    plt.show()


def draw_arrows(each, exact, batch=None, cloud=None):
    """Gradient arrows from (0, 0): one for each point, and averages."""
    fig, ax = plt.subplots(figsize=(7, 5))
    if cloud is None:
        for gx, gy in each:
            ax.annotate("", (gx, gy), (0, 0), arrowprops=dict(
                arrowstyle="->", color=AMBER, alpha=0.35))
        ax.plot(each[:, 0], each[:, 1], ".", color=AMBER, ms=3,
                label="one point's gradient")
    else:
        ax.plot(cloud[:, 0], cloud[:, 1], "o", color=AMBER, ms=3, alpha=0.4,
                label="one batch of 4 (tip of its arrow)")
    arrows = [(exact, INK, "exact gradient (all 64)")]
    if batch is not None:
        arrows.append((batch, ROSE, "one batch of 4"))
    for g, color, name in arrows:
        ax.annotate("", g, (0, 0), arrowprops=dict(
            arrowstyle="-|>", color=color, lw=2.5))
        ax.plot(*g, "D", color=color, ms=6, label=name)
    ax.plot(0, 0, "o", color=BLUE, ms=8)
    ax.set_xlabel("slope for w", color=AMBER)
    ax.set_ylabel("slope for b", color=AMBER)
    ax.set_title("Each gradient is an arrow")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.show()


def draw_error(sizes, errors):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(sizes, errors, "o", color=ROSE, ms=8, label="measured")
    g = np.linspace(1, max(sizes), 200)
    ax.plot(g, errors[0] / np.sqrt(g), color=INK, ls="--",
            label="error for B = 1, divided by √B")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("batch size B")
    ax.set_ylabel("typical error", color=ROSE)
    ax.set_title("Larger batches, smaller error")
    ax.legend()
    plt.show()


def draw_training(loss_map, runs):
    """runs: list of (name, path, seen, curve, color, marker)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    _map(a, loss_map, (-1.6, 3.2), (-1.4, 2.8))
    a.set_xlabel("slope w", color=BLUE)
    a.set_ylabel("intercept b", color=BLUE)
    a.set_title("Paths on the loss map")
    for name, path, seen, curve, color, marker in runs:
        a.plot(path[:, 0], path[:, 1], marker + "-", ms=3, lw=1, color=color)
        b.plot(seen, curve, color=color, lw=1.3, label=name,
               ls="-" if marker == "o" else "--" if marker == "s" else ":")
    b.set_yscale("log")
    b.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    b.set_xlabel("examples used")
    b.set_ylabel("loss on all 64", color=ROSE)
    b.set_title("Loss for the same work")
    b.legend()
    plt.tight_layout()
    plt.show()


def mse_map(p):
    """The loss for a whole grid of (w, b) pairs, for the map."""
    return ((p[0][..., None] * x + p[1][..., None] - y) ** 2).mean(-1)


def draw_decay(curves, floor):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for (name, c), color, style in zip(curves, [AMBER, GREEN], ["-", "--"]):
        ax.plot(c, color=color, lw=1.1, ls=style, label=name)
    ax.axhline(floor, color=INK, ls=":", label="best possible loss")
    ax.set_ylim(0.5, 1.8)
    ax.set_xlabel("step")
    ax.set_ylabel("loss on all 64", color=ROSE)
    ax.set_title("Lowering the rate calms the noise")
    ax.legend()
    plt.show()


def draw_velocity(same, flip):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, v, g, title in zip(
            axes, [same, flip], [np.ones(len(same)), np.resize([1, -1], len(flip))],
            ["Gradient always 1", "Gradient 1, −1, 1, −1, …"]):
        steps = np.arange(1, len(v) + 1)
        ax.plot(steps, g, "x", color=AMBER, ms=6, label="gradient")
        ax.plot(steps, v, "o-", color=TEAL, ms=4, label="velocity")
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("step")
    axes[0].set_ylim(-1.5, 11)
    axes[1].set_ylim(-1.5, 2)
    axes[0].legend(loc="center right")
    plt.tight_layout()
    plt.show()


def draw_correction(wrong, right):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    steps = np.arange(1, len(wrong) + 1)
    ax.plot(steps, wrong, color=ROSE, lw=2.5, ls="--",
            label="without the correction (mistake)")
    ax.plot(steps, right, color=GREEN, lw=2.5, label="with the correction (fixed)")
    ax.set_ylim(0, 7.5)
    ax.set_xlabel("step")
    ax.set_ylabel("step length ÷ learning rate")
    ax.set_title("The gradient is 1 at every step")
    ax.legend()
    plt.show()


def draw_noise(grads, steps_a, steps_b):
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    a.bar(np.arange(1, len(grads) + 1), grads, color=AMBER)
    a.set_ylabel("gradient", color=AMBER)
    a.set_title("80 noisy gradients (noise 0.6)")
    b.plot(np.arange(1, 81), steps_a, color=VIOLET, lw=2.5, label="noise 0.6")
    b.plot(np.arange(1, 81), steps_b, color=VIOLET, lw=2.5, ls=":", label="noise 2")
    b.set_ylim(-0.1, 1.6)
    b.axhline(0, color=GRAY, lw=0.8)
    b.set_ylabel("Adam's step ÷ rate")
    b.set_xlabel("step")
    b.legend(ncol=2, loc="lower right")
    plt.tight_layout()
    plt.show()


def draw_losses(f, paths, title):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, path, color, marker in paths:
        ax.plot([f(p) for p in path], marker + "-", color=color, ms=4,
                markevery=10, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (log scale)", color=ROSE)
    ax.set_title(title)
    ax.legend()
    plt.show()


def draw_surfaces(surfaces):
    """surfaces: list of (name, f)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (name, f) in zip(axes.ravel(), surfaces):
        _map(ax, f, (-2.5, 2.5), (-2, 2))
        ax.plot(-2.2, 1.3, "o", color=INK, ms=8)
        ax.set_title(name)
    plt.tight_layout()
    plt.show()


def draw_race(f, result, title, ylim=(-2, 2)):
    """result: dict method name -> path."""
    paths = [(n, p, STYLE[n][0], STYLE[n][1]) for n, p in result.items()]
    draw_map(f, paths, title, (-2.5, 2.5), ylim)


def draw_stretched():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    g = np.linspace(-2, 2, 200)
    for ax, k, name, top in zip(axes, [1, 1000], ["x", "y"], ["2", "2,000,000"]):
        ax.plot(g, 0.5 * (k * g) ** 2, color=ROSE, lw=2.5)
        ax.set_title(f"Cut along {name}: up to {top}")
        ax.set_xlabel(f"parameter {name}", color=BLUE)
        ax.set_ylabel("loss", color=ROSE)
    plt.tight_layout()
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One step
#
# **Why now:** week 5 gave a number that should get small. Week 4 gave the slope. Together they tell you where to go.
#
# Picture a hill in thick fog. You feel your height, and how the ground slopes under your feet. Our height is the loss $L(w) = (w-2)^2 + 1$, with one parameter $w$.
#
# The slope of this curve is $L'(w) = 2(w - 2)$. Read $L'$ as "the slope of L".

# %%
# CORE: the loss and its slope.
def loss(w):
    return (w - 2) ** 2 + 1

def slope(w):
    return 2 * (w - 2)

print("at w = -1: loss", loss(-1.0), " slope", slope(-1.0))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_start(loss, slope, -1)

# %% [markdown]
# **Decide first.** You stand at $w = -1$, and the slope is $-6$. A negative slope means: the loss falls when $w$ grows.
#
# So we step to a larger $w$. The **learning rate** says how large a part of the slope we move. We write it `lr`, or $\eta$ (the Greek letter eta). With `lr = 0.1`, where do you land?

# %%
# CORE: one step against the slope.
w, lr = -1.0, 0.1
new_w = w - lr * slope(w)
print("new w:", round(new_w, 2), "  new loss:", round(loss(new_w), 2))

# %% [markdown]
# **Notice:** the step is $0.1 \times 6 = 0.6$, so $w$ goes from $-1$ to $-0.40$. The loss falls from 10 to 6.76. This rule is the whole method:
#
# $$w \leftarrow w - \eta\, L'(w)$$
#
# The arrow means "becomes". Now repeat it five times. Is the next step longer, the same, or shorter?

# %%
# CORE: five steps by hand.
w, lr = -1.0, 0.1
for step in range(1, 6):
    new_w = w - lr * slope(w)
    print(f"step {step}: w {w:6.3f}  loss {loss(w):6.3f}  "
          f"slope {slope(w):6.3f}  new w {new_w:6.3f}")
    w = new_w

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `for step in range(1, 6):` | Runs the lines below for steps 1 to 5. |
# | `new_w = w - lr * slope(w)` | The update rule. |
# | `:6.3f` | Prints 3 digits after the point, in 6 places. |
# | `w = new_w` | The next step starts where this one ended. |

# %%
# CORE: keep every position, so that we can draw the walk.
def descend_1d(w, lr, steps):
    path = [w]
    for _ in range(steps):
        w = w - lr * slope(w)
        path.append(w)
    return np.array(path)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_descent(loss, descend_1d(-1.0, 0.1, 8), "Eight steps with lr = 0.1")

# %% [markdown]
# **Notice:** the steps get shorter, although the learning rate stays fixed. The ground gets flatter, so the slope gets smaller. How many steps until $w$ is within 0.1 of the bottom?

# %%
# CORE: count the steps to get close to the bottom at w = 2.
path = descend_1d(-1.0, 0.1, 40)
close = np.abs(path - 2) < 0.1
print("first step within 0.1:", np.argmax(close))
print("w there:", round(path[np.argmax(close)], 3))

# %% [markdown]
# `close` holds `True` or `False` for every position. `np.argmax` gives the place of the first `True`.
#
# Is our slope formula right? Week 4 gave a check that needs no algebra: nudge the input both ways.

# %%
# CORE: check the slope by nudging.
h = 1e-5
for w in [-1.0, 0.5, 4.0]:
    nudged = (loss(w + h) - loss(w - h)) / (2 * h)
    print(f"w = {w:4}: formula {slope(w):5.2f}, nudge {nudged:5.2f}")

# %% [markdown]
# **Notice:** both columns agree. `1e-5` means 0.00001.
#
# ### A run with a mistake: plus in place of minus
#
# **Decide first.** Someone writes `w = w + lr * slope(w)`. Where does the first step lead from $w = -1$? Does the program stop with an error?

# %%
# CORE: a mistake. One sign is wrong.
w, lr = -1.0, 0.1
wrong = [w]
for _ in range(4):
    w = w + lr * slope(w)          # mistake: plus
    wrong.append(w)
print("w:   ", np.round(wrong, 2))
print("loss:", np.round(loss(np.array(wrong)), 2))

# %% [markdown]
# **Notice:** there is no error message. The first step goes to $-1.60$, and the loss rises to 13.96. Then it grows at every step: 19.66, 27.87, 39.70.
#
# The slope points uphill, so a plus sign walks uphill. Now the repair: change the plus back to a minus.

# %%
# CORE: fixed. Minus walks downhill.
w, lr = -1.0, 0.1
right = [w]
for _ in range(4):
    w = w - lr * slope(w)          # fixed: minus
    right.append(w)
print("loss:", np.round(loss(np.array(right)), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_wrong_sign(loss, wrong, right)

# %% [markdown]
# **Keep this:** step against the slope: new value = old value − learning rate × slope.
#
# ## 2. How long should a step be?
#
# **Why now:** you chose 0.1 without a reason. This one number decides whether training works.
#
# We run four learning rates from the same start, $w = -1$, for 8 steps. **Decide first:** with 0.9, the first step goes far past the bottom. What happens next?

# %%
# CORE: four learning rates, 8 steps each.
rates = [0.02, 0.3, 0.9, 1.05]
paths = [descend_1d(-1.0, lr, 8) for lr in rates]
for lr, path in zip(rates, paths):
    print(f"lr {lr:4}: w {np.round(path[1:5], 2)}  loss after 8: {loss(path[-1]):6.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
titles = ["0.02: too small", "0.3: good", "0.9: jumps, still gets closer",
          "1.05: flies away"]
draw_rates(loss, [("lr = " + t, p) for t, p in zip(titles, paths)])

# %% [markdown]
# **Notice:** with 0.9, $w$ jumps from side to side and gets closer. With 1.05 each jump lands higher than the last. That is called **divergence**.
#
# How long does the small rate need?

# %%
# CORE: steps to come within 0.1 of the bottom.
for lr in [0.02, 0.3]:
    path = descend_1d(-1.0, lr, 200)
    print(f"lr = {lr}: {np.argmax(np.abs(path - 2) < 0.1)} steps")

# %% [markdown]
# The distance from the bottom is $d = w - 2$. One step changes it like this:
#
# $$d_{new} = d - \eta \cdot 2d = (1 - 2\eta)\, d$$
#
# So every step multiplies the distance by the same **factor**, $1 - 2\eta$. Check it on the numbers.

# %%
# CORE: the ratio between one distance and the next.
for lr in rates:
    d = descend_1d(-1.0, lr, 4) - 2
    print(f"lr {lr:4}: ratios {d[1:] / d[:-1]}   1 - 2 lr = {1 - 2 * lr:5.2f}")

# %% [markdown]
# `d[1:] / d[:-1]` divides each distance by the one before it. A factor between $-1$ and 1 shrinks the distance. A negative factor means: jump to the other side.
#
# At `lr = 1` the factor is exactly $-1$. What will the positions be?

# %%
# CORE: exactly at the limit.
path = descend_1d(-1.0, 1.0, 5)
print("w:   ", path)
print("loss:", loss(path))

# %% [markdown]
# **Notice:** it jumps between $-1$ and 5 forever, and the loss stays 10. This is the limit for this curve.
#
# Another valley can bend more sharply. The **curvature** $a$ says how fast the slope changes. Take $L = \frac{1}{2} a d^2$, with slope $a d$. Our first curve had $a = 2$.
#
# Now the factor is $1 - \eta a$, and the limit is $\eta = 2/a$. For $a = 5$: which rate lands on the bottom in one step?

# %%
# CORE: a sharper valley with curvature 5, starting at d = 1.
def walk(a, lr, steps):
    d = [1.0]
    for _ in range(steps):
        d.append(d[-1] - lr * a * d[-1])
    return np.array(d)

print("lr 0.2:", np.round(walk(5, 0.2, 3), 2))
print("lr 0.4:", np.round(walk(5, 0.4, 3), 2), "  limit 2/a =", 2 / 5)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bends([("lr = 0.2: one step to the bottom", walk(5, 0.2, 3)),
            ("lr = 0.4: jumps forever", walk(5, 0.4, 3))])

# %% [markdown]
# **Keep this:** too small, and it takes forever. Too large, and every step lands higher than the last. The sharper the valley bends, the smaller the limit.
#
# ## 3. More than one valley
#
# **Why now:** the first curve had one valley. Real ones have more.
#
# Here is a curve with $u = w - 2$: $L = 0.04u^4 - 0.6u^2 + 0.3u + 4$.

# %%
# CORE: a curve with two valleys, and its slope.
def two(w):
    u = w - 2
    return 0.04 * u ** 4 - 0.6 * u ** 2 + 0.3 * u + 4

def two_slope(w):
    u = w - 2
    return 0.16 * u ** 3 - 1.2 * u + 0.3

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_valleys(two)

# %% [markdown]
# A **local minimum** is the bottom of one valley. The lowest bottom of all is the **global minimum**. Start at $w = 6$ with `lr = 0.1`. Where does it stop?

# %%
# CORE: the same rule on the new curve.
def walk_two(w, lr, steps=200):
    path = [w]
    for _ in range(steps):
        w = w - lr * two_slope(w)
        path.append(w)
    return np.array(path)

end = walk_two(6.0, 0.1)[-1]
print(f"ends at {end:.2f}, loss {two(end):.2f}, slope {abs(two_slope(end)):.2f}")

# %% [markdown]
# **Notice:** it stops in the higher valley. The slope there is 0, so in the fog it looks like the bottom.
#
# **Decide first.** Two runs start almost at the same place, at 2.2 and at 2.3. Where do they end?

# %%
# CORE: two close starts.
for start in [2.2, 2.3]:
    end = walk_two(start, 0.1)[-1]
    print(f"start {start}: ends at {end:5.2f}, loss {two(end):.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_valleys(two, [("start 2.2", walk_two(2.2, 0.1), BLUE, "o"),
                   ("start 2.3", walk_two(2.3, 0.1), INK, "s")])

# %% [markdown]
# **Notice:** the two runs end in different valleys. The ridge lies between the two starts.
#
# A long step can jump over a ridge. Try a start at 6.5 with `lr = 0.5`.

# %%
# CORE: a long first step.
path = walk_two(6.5, 0.5)
print("first step lands at", round(path[1], 2))
print("ends at", round(path[-1], 2), " loss", round(two(path[-1]), 2))

# %% [markdown]
# It reaches the deep valley. That was luck, not skill.
#
# **Keep this:** gradient descent goes down from where it is. It does not promise the lowest place.
#
# ## 4. Many knobs
#
# **Why now:** a model has many numbers, and one learning rate for all of them.
#
# With two parameters the loss is a surface. Our surface is $L(x, y) = \frac{1}{2}x^2 + 10y^2$. Its curvature is 1 along $x$ and 20 along $y$.
#
# A long narrow valley like this is called a **ravine**. The map shows it from above. Lines join places of equal loss.

# %%
# CORE: the ravine and its gradient, one slope for each parameter.
def ravine(p):
    return 0.5 * p[0] ** 2 + 10 * p[1] ** 2

def ravine_grad(p):
    return np.array([p[0], 20 * p[1]])

start = [-2.2, 1.3]
print("loss at the start:", round(ravine(start), 2))
print("gradient there:   ", ravine_grad(start))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_map(ravine, title="The ravine: lines close across, wide apart along")

# %% [markdown]
# **Decide first.** The parameter $y$ stands at 1.3, and its slope is 26. With `lr = 0.09`, where is $y$ after one step?
#
# The update rule is the same as before. It now moves every number at the same moment:
#
# $$p \leftarrow p - \eta\, \nabla L(p)$$
#
# Here $p$ is the list of parameters, and $\nabla L$ is the gradient (read "the gradient of L").

# %%
# CORE: gradient descent for any number of parameters.
def descend(grad, start, lr, steps):
    p = np.array(start, dtype=float)
    path = [p]
    for _ in range(steps):
        p = p - lr * grad(p)
        path.append(p)
    return np.array(path)

print(descend(ravine_grad, start, 0.09, 5))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `grad` | A function that returns the gradient at a point. |
# | `np.array(start, dtype=float)` | Makes an array of decimal numbers from the start. |
# | `p = p - lr * grad(p)` | One step. All parameters move at once. |
# | `path.append(p)` | Saves the new point. |
# | `np.array(path)` | One row for each point: first column $x$, second $y$. |
#
# **Notice:** $y$ goes from 1.3 to $-1.04$, past the bottom, then to 0.83 and $-0.67$. It bounces from wall to wall. Meanwhile $x$ creeps: $-2.00$, $-1.82$, $-1.66$.
#
# Now compare a small rate with a larger one, 40 steps each.

# %%
# CORE: two learning rates in the ravine.
slow = descend(ravine_grad, start, 0.02, 40)
fast = descend(ravine_grad, start, 0.09, 40)
print("lr 0.02: loss after 40 steps", round(ravine(slow[-1]), 3))
print("lr 0.09: loss after 20 steps", round(ravine(fast[20]), 3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_map(ravine, [("lr = 0.02", slow, BLUE, "o"), ("lr = 0.09", fast, INK, "s")],
         "Plain gradient descent, 40 steps")

# %% [markdown]
# Neither rate is good. The small one is slow along the floor. The large one wastes its movement between the walls.
#
# **Decide first.** $x$ is slow, so we raise the rate to 0.105. Do both get to the bottom faster?

# %%
# CORE: a rate below the limit, and one above it.
for lr in [0.095, 0.105]:
    path = descend(ravine_grad, start, lr, 100)
    print(f"lr {lr}: loss after 10, 20, 100 steps:",
          f"{ravine(path[10]):.3g}, {ravine(path[20]):.3g}, {ravine(path[100]):.3g}")

# %% [markdown]
# **Notice:** at 0.105 the parameter $y$ flies away, although $x$ would be fine. The limit is $2 / 20 = 0.1$. The sharpest direction sets the limit for all parameters.
#
# `:.3g` prints three digits, and writes huge numbers with a power of 10. `3.21e+09` means $3.21 \times 10^9$.
#
# ### A saddle point
#
# Now take $L(x, y) = \frac{1}{2}x^2 - \frac{1}{2}y^2 + 0.08y^4$. It is flat at the center, but the center is no bottom. Such a place is a **saddle point**.

# %%
# CORE: the saddle and its gradient.
def saddle(p):
    return 0.5 * p[0] ** 2 - 0.5 * p[1] ** 2 + 0.08 * p[1] ** 4

def saddle_grad(p):
    return np.array([p[0], -p[1] + 0.32 * p[1] ** 3])

print("gradient at the center:", saddle_grad(np.array([0.0, 0.0])))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_saddle(saddle)

# %% [markdown]
# **Decide first.** Start at $x = 1.5$ and $y = 0$, exactly on the ridge. Then try $y$ = one millionth, and $y = 0.1$. Which runs leave the center?

# %%
# CORE: three starts on the saddle, 400 steps each.
for y0 in [0.0, 1e-6, 0.1]:
    path = descend(saddle_grad, [1.5, y0], 0.1, 400)
    far = np.abs(path[:, 1]) > 1
    first = np.argmax(far) if far.any() else "never"
    print(f"start y = {y0:g}: |y| > 1 first at step {first}, end {path[-1]}")

# %% [markdown]
# `path[:, 1]` is the column of $y$ values. `far.any()` asks whether any of them is `True`.
#
# **Notice:** exactly on the ridge we stay forever. A nudge of one millionth is enough to leave, though it takes much longer. In real training, noise supplies the nudge.
#
# **Keep this:** every number moves by its own slope, all at the same moment. The steepest direction sets the limit for all.
#
# ## 5. Cheap steps
#
# **Why now:** one exact step needs all the data. That is too expensive.
#
# Our data are the 64 points of the lesson page. We fit a line $wx + b$ to them. `w` is the slope of the line, and `b` is its **intercept**, its height at $x = 0$.
#
# Two helpers from the drawing cell make the random numbers of the lesson page. `page_random(21)` gives a function, here called `u`. `page_normal(u)` gives one number from the bell curve.

# %%
# CORE: make the 64 points of the lesson page.
u = page_random(21)
x, y = np.zeros(64), np.zeros(64)
for i in range(64):
    x[i] = -1.4 + 3.2 * u()
    y[i] = 1.3 * x[i] + 0.4 + 0.9 * page_normal(u)
print("first three x:", x[:3])
print("first three y:", y[:3])

# %% [markdown]
# `u()` gives a random number between 0 and 1. The points lie around the line $1.3x + 0.4$, with random noise added.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_data(x, y, (-1.1, 2.3), "64 points, and the model we start with")

# %% [markdown]
# The loss is the **mean squared error**: the average of the squared gaps. For one point the gap is $e = wx + b - y$. Its slopes are $2ex$ for $w$ and $2e$ for $b$. Week 7 derives them slowly.

# %%
# CORE: the loss and the gradient, on all points or on some.
def mse(p, idx=slice(None)):
    return ((p[0] * x[idx] + p[1] - y[idx]) ** 2).mean()

def mse_grad(p, idx=slice(None)):
    e = p[0] * x[idx] + p[1] - y[idx]
    return np.array([(2 * e * x[idx]).mean(), (2 * e).mean()])

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `p` | The two parameters, `p[0]` is `w` and `p[1]` is `b`. |
# | `idx` | Which points to use. `slice(None)` means all of them. |
# | `x[idx]` | Only the chosen inputs. |
# | `.mean()` | The average. |

# %%
# CORE: the exact gradient at the start, from all 64 points.
start_line = np.array([-1.1, 2.3])
exact = mse_grad(start_line)
print("loss:", round(mse(start_line), 2))
print("exact gradient:", np.round(exact, 2))

# %% [markdown]
# A **mini-batch** is a small random group of points. Its size is the **batch size** $B$. Its average gradient is a cheap guess of the exact one. Here are three guesses with $B = 4$.

# %%
# CORE: three batches of 4, with the random numbers of the page.
u = page_random(77)

def pick(B):
    return [int(u() * 64) for _ in range(B)]   # a point may repeat

for trial in range(3):
    idx = pick(4)
    print("points", idx, "-> gradient", np.round(mse_grad(start_line, idx), 2))

# %% [markdown]
# Every gradient is a list of two slopes, so we can draw it as an arrow. The exact gradient is the average of the 64 single arrows.

# %%
# CORE: the 64 single gradients, and one batch of 4.
each = np.array([mse_grad(start_line, [i]) for i in range(64)])
u = page_random(77)
one_batch = mse_grad(start_line, pick(4))
print("shape of each:", each.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_arrows(each, exact, batch=one_batch)

# %%
# CORE: 200 batches of 4, one gradient each.
u = page_random(77)
cloud = np.array([mse_grad(start_line, pick(4)) for _ in range(200)])
print("average of 200 batch gradients:", np.round(cloud.mean(axis=0), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_arrows(each, exact, cloud=cloud)

# %% [markdown]
# **Notice:** single guesses miss, some badly. But their average is close to the exact gradient. We say the guess is "right on average".
#
# How large is the typical miss? The miss of one guess is the length of the difference arrow, $\lVert g - g_{exact} \rVert$. **Decide first:** we make the batch four times larger. Is the typical error a quarter, half, or the same?

# %%
# CORE: the typical error for one batch size, from 2000 batches.
def typical_error(B, rng):
    guesses = np.array([mse_grad(start_line, rng.integers(0, 64, size=B))
                        for _ in range(2000)])
    miss = np.linalg.norm(guesses - exact, axis=1)
    return guesses.mean(axis=0), np.sqrt((miss ** 2).mean())

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `rng.integers(0, 64, size=B)` | Picks `B` random point numbers from 0 to 63. |
# | `np.linalg.norm(..., axis=1)` | The length of each difference arrow. |
# | `np.sqrt((miss ** 2).mean())` | Square, average, then take the root: the typical size. |

# %%
# CORE: the error for five batch sizes.
rng = np.random.default_rng(1)
sizes, errors = [1, 4, 16, 64, 256], []
for B in sizes:
    mean, err = typical_error(B, rng)
    errors.append(err)
    print(f"B {B:3}: mean {mean}  error {err:.2f}  times sqrt(B) {err*np.sqrt(B):.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_error(sizes, errors)

# %% [markdown]
# **Notice:** four times more points give about half the error. The error falls like $1/\sqrt{B}$. So 16 times the work buys only 4 times less error.
#
# The batches above may repeat a point, so this law holds even for $B = 64$ or 256. What is the smallest $B$ with a typical error below 2?

# %%
# CORE: the exact error law, from the 64 single gradients.
spread = np.sqrt((np.linalg.norm(each - exact, axis=1) ** 2).mean())
for B in [1, 10, 11]:
    print(f"B = {B:2}: typical error {spread / np.sqrt(B):.2f}")

# %% [markdown]
# ### Training with all points, or with a few
#
# An **epoch** is one pass through all the data. To make one, we shuffle the 64 points and cut them into batches. Gradient descent with mini-batches is **stochastic gradient descent** (stochastic means random).

# %%
# CORE: how many steps does one epoch have?
for B in [64, 4, 1]:
    print(f"batch size {B:2}: steps in one epoch = {64 // B}")

# %%
# CORE: train for some epochs, and record the path and the loss.
def train(B, lr, epochs, seed=0):
    order_rng = np.random.default_rng(seed)
    p, seen, path = start_line.copy(), [0], [start_line]
    for _ in range(epochs):
        order = order_rng.permutation(64)
        for i in range(0, 64, B):
            batch = order[i:i + B]
            p = p - lr * mse_grad(p, batch)
            seen.append(seen[-1] + len(batch))
            path.append(p)
    return np.array(path), seen, [mse(q) for q in path]

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `permutation(64)` | The numbers 0 to 63 in random order. |
# | `range(0, 64, B)` | Where each batch starts: 0, `B`, `2B`, and so on. |
# | `order[i:i + B]` | The point numbers of one batch. |
# | `seen` | How many examples were used up to each step. |
# | `[mse(q) for q in path]` | The loss on all 64 points after every step. |
#
# **Decide first:** after 64 examples, which one is lower, the exact run or the run with batches of 4?

# %%
# CORE: the same learning rate, one epoch of work each.
exact_run = train(64, 0.08, 1)
mini_run = train(4, 0.08, 1)
print("all 64:   ", len(exact_run[2]) - 1, "step, loss", round(exact_run[2][-1], 2))
print("batch of 4:", len(mini_run[2]) - 1, "steps, loss", round(mini_run[2][-1], 2))
long_exact = train(64, 0.08, 16)
print("all 64, 16 steps: loss", round(long_exact[2][-1], 2),
      "using", 16 * 64, "examples")

# %% [markdown]
# **Notice:** the batches take 16 steps for the same 64 examples. The exact run needs 1,024 examples to reach a similar loss.
#
# The lesson page draws a new batch for each step. Here we shuffle, so the numbers differ a little. Now ten epochs of three kinds, on a map of the loss.

# %%
# CORE: ten epochs with all points, batches of 4, and single points.
runs = {"all 64, lr 0.1": train(64, 0.1, 10),
        "batch of 4, lr 0.1": train(4, 0.1, 10),
        "batch of 1, lr 0.02": train(1, 0.02, 10)}
for name, (path, seen, curve) in runs.items():
    print(f"{name:>19}: w {path[-1][0]:.3f}, b {path[-1][1]:.3f}, "
          f"loss {curve[-1]:.4f}, steps {len(curve) - 1}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
styles = [(BLUE, "o"), (AMBER, "s"), (INK, "^")]
draw_training(mse_map, [(n, *r, *s) for (n, r), s in zip(runs.items(), styles)])

# %% [markdown]
# **Notice:** the right chart shows work done, not steps. After ten epochs, the exact run has taken 10 steps. The others have taken 160 and 640 steps.
#
# Small batches win early. The curve for batch size 1 never settles, because its gradient stays noisy even at the bottom. A jagged curve is no alarm: look at the trend.
#
# ### Lower the rate at the end
#
# Smaller steps make a smaller cloud. So we multiply the rate by 0.6 after every epoch. This is one way to lower it.

# %%
# CORE: batches of 1, with a rate that shrinks after every epoch.
def train_decay(B, lr, epochs, decay):
    order_rng = np.random.default_rng(0)
    p, curve = start_line.copy(), []
    for epoch in range(epochs):
        for batch in np.split(order_rng.permutation(64), 64 // B):
            p = p - lr * mse_grad(p, batch)
            curve.append(mse(p))
        lr *= decay
    return np.array(curve)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.split(..., 64 // B)` | Cuts the shuffled numbers into equal batches. |
# | `lr *= decay` | The same as `lr = lr * decay`. |

# %%
# CORE: the best possible line, and two runs.
best = np.polyfit(x, y, 1)                  # the best line, found without steps
floor = mse(best)
constant = train_decay(1, 0.05, 10, 1.0)    # decay 1.0: the rate stays
decayed = train_decay(1, 0.05, 10, 0.6)
print("best possible loss:", round(floor, 3))
print(f"extra loss, last epoch, constant rate: {constant[-64:].mean() - floor:.4f}")
print(f"extra loss, last epoch, falling rate:  {decayed[-64:].mean() - floor:.4f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_decay([("constant rate", constant), ("falling rate", decayed)], floor)

# %% [markdown]
# **Notice:** `np.polyfit(x, y, 1)` finds the best straight line with a formula. The falling rate ends much closer to it. Week 11 shows more ways to plan the rate.
#
# **Keep this:** a small random batch gives a slope that is right on average. Many cheap rough steps beat a few exact ones.
#
# ## 6. Steps with a memory: momentum
#
# **Why now:** in a narrow valley most of the movement goes from wall to wall.
#
# **Momentum** keeps a **velocity**, a memory of earlier gradients. The number $\beta$ (beta) says how much of the old velocity stays.
#
# $$v \leftarrow \beta v + \nabla L \qquad p \leftarrow p - \eta v$$
#
# **Decide first.** A velocity starts at 0, with $\beta = 0.9$. The gradient is 1 three times. What is the velocity after each step?

# %%
# CORE: the velocity for a stream of gradients.
def velocities(gradients, beta=0.9):
    v, out = 0.0, []
    for g in gradients:
        v = beta * v + g
        out.append(v)
    return np.array(out)

print("first four:", velocities([1, 1, 1, 1]))

# %% [markdown]
# **Notice:** it reads 1, 1.9, 2.71, 3.44. Each new velocity is 0.9 times the old one, plus 1.
#
# **Decide first.** Now the gradient is 1, $-1$, 1, $-1$, and so on. Does the velocity grow, vanish, or stay small?

# %%
# CORE: a stream that agrees and a stream that alternates.
same = velocities(np.ones(60))
flip = velocities(np.resize([1.0, -1.0], 60))
print("always 1, steps 10 and 60:", np.round(same[[9, 59]], 2))
print("alternating, first four:  ", np.round(flip[:4], 2))
print("alternating, last two:    ", np.round(flip[-2:], 2))
print("limits: 1/(1-0.9) =", round(1 / 0.1), "  1/(1+0.9) =", round(1 / 1.9, 2))

# %% [markdown]
# `np.resize` repeats the two numbers until there are 60.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_velocity(same[:40], flip[:40])

# %% [markdown]
# **Notice:** when gradients agree, the velocity grows toward 10 times the gradient. When they alternate, it stays near half.

# %%
# CORE: gradient descent with momentum.
def momentum(grad, start, lr, steps, beta=0.9):
    p, v = np.array(start, dtype=float), np.zeros(len(start))
    path = [p]
    for _ in range(steps):
        v = beta * v + grad(p)
        p = p - lr * v
        path.append(p)
    return np.array(path)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `v = np.zeros(len(start))` | One velocity for each parameter, all 0 at first. |
# | `v = beta * v + grad(p)` | Keeps part of the past and adds the new gradient. |
# | `p = p - lr * v` | Steps along the velocity, not the raw gradient. |

# %%
# CORE: the ravine, without and with memory, 20 steps.
plain = descend(ravine_grad, start, 0.09, 20)
heavy = momentum(ravine_grad, start, 0.09, 20, beta=0.5)
print(f"plain:    loss {ravine(plain[-1]):.3f}")
print(f"momentum: loss {ravine(heavy[-1]):.5f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_map(ravine, [("plain", plain, BLUE, "o"), ("momentum, β = 0.5", heavy, TEAL, "s")],
         "20 steps at lr = 0.09")

# %% [markdown]
# **Notice:** the swings across the valley die out. The movement along the floor adds up. The loss is 0.00004 in place of 0.058.
#
# Momentum also survives a rate at which plain descent flies apart. Too much memory is bad too.

# %%
# CORE: a rate above the limit, and a memory that is too long.
big = momentum(ravine_grad, start, 0.11, 40, beta=0.8)
long_memory = momentum(ravine_grad, start, 0.02, 40, beta=0.98)
print(f"lr 0.11, beta 0.8:  loss after 40 steps {ravine(big[-1]):.4f}")
print(f"lr 0.02, beta 0.98: loss after 40 steps {ravine(long_memory[-1]):.1f}")

# %% [markdown]
# With $\beta = 0.98$ the walk runs past the bottom and swings for a long time. Which $\beta$ is best at `lr = 0.02`?

# %%
# CORE: try ten values of beta.
for k in range(10):
    end = momentum(ravine_grad, start, 0.02, 40, beta=k / 10)[-1]
    print(f"beta {k / 10}: loss {ravine(end):.4f}")

# %% [markdown]
# **Notice:** 0.8 gives the lowest loss here, 0.0009. A larger or smaller $\beta$ does worse.
#
# **Keep this:** momentum adds up slopes that agree and cancels those that change sign.
#
# ## 7. A step size for every knob: Adam
#
# **Why now:** all knobs still share one learning rate. Their gradients can differ by a factor of a thousand.
#
# Take two knobs with gradients 0.02 and 20, and a rate of 0.1.

# %%
# CORE: plain descent gives two very different steps.
g = np.array([0.02, 20.0])
print("plain steps:", 0.1 * g)

# %% [markdown]
# One knob hardly moves, and the other jumps. **Adam** keeps two averages for each knob. It was introduced by Kingma and Ba in 2014.
#
# $$m \leftarrow 0.9\, m + 0.1\, g \qquad v \leftarrow 0.999\, v + 0.001\, g^2$$
#
# $m$ is the recent **mean** of the gradient. $v$ is the recent mean of its square. Both start at 0.

# %%
# CORE: Adam by hand on one number, the first step for g = 20.
g = 20.0
m = 0.9 * 0 + 0.1 * g
v = 0.999 * 0 + 0.001 * g ** 2
print("m =", round(m, 3), "  v =", round(v, 3))

# %% [markdown]
# Both averages are too small, because they started at 0. After one step, $m$ holds only 0.1 of the gradient. So Adam divides by 0.1 and by 0.001. This is the **bias correction**.
#
# Then it divides the mean by the **typical size**, the root of $\hat v$. The hat means "corrected".

# %%
# CORE: correct the two averages, then take the step.
m_hat = m / (1 - 0.9)
v_hat = v / (1 - 0.999)
step = 0.1 * m_hat / (np.sqrt(v_hat) + 1e-8)
print("m_hat =", round(m_hat, 2), "  v_hat =", round(v_hat, 2))
print("step  =", round(step, 3))

# %% [markdown]
# **Notice:** the root of 400 is 20, so $20 / 20 = 1$, and the step is the rate 0.1. For the knob with 0.02 the same happens. `1e-8` is a tiny number, $\epsilon$ (epsilon), so we never divide by 0.
#
# The full update, after $t$ steps:
#
# $$\hat m = \frac{m}{1 - 0.9^t} \qquad \hat v = \frac{v}{1 - 0.999^t} \qquad p \leftarrow p - \eta \frac{\hat m}{\sqrt{\hat v} + \epsilon}$$
#
# ### A run with a mistake: no correction
#
# **Decide first.** The gradient is 1. After one step, $m = 0.1$ and $v = 0.001$. Someone forgets the correction. How large is $m / \sqrt{v}$? It should be 1.

# %%
# CORE: one number through many steps, with or without correction.
def step_lengths(grads, correct=True):
    m, v, out = 0.0, 0.0, []
    for t, g in enumerate(grads, start=1):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        a, b = (1 - 0.9 ** t, 1 - 0.999 ** t) if correct else (1, 1)
        out.append(m / a / (np.sqrt(v / b) + 1e-8))
    return np.array(out)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `enumerate(grads, start=1)` | Gives the step number `t` and the gradient `g`. |
# | `a, b = ... if correct else (1, 1)` | Two divisors. Without correction both are 1. |
# | `out.append(...)` | The step length in units of the learning rate. |

# %%
# CORE: the mistake. The gradient is 1 every time.
wrong_steps = step_lengths(np.ones(100), correct=False)     # mistake
print("steps 1, 2, 3:", np.round(wrong_steps[:3], 2))
print("step 10:", round(wrong_steps[9], 2), "  step 100:", round(wrong_steps[99], 2))

# %% [markdown]
# **Notice:** $0.1 / 0.0316 = 3.16$, so the first step is three times too long. It gets worse before it gets better. The mean forgets its start after about 10 steps. The average of squares needs about 1,000.

# %%
# CORE: fixed. Divide each average by 1 - beta**t.
right_steps = step_lengths(np.ones(100), correct=True)      # fixed
print("steps 1, 2, 3:", np.round(right_steps[:3], 2), "  step 100:",
      round(right_steps[99], 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_correction(wrong_steps, right_steps)

# %% [markdown]
# ### Gradients that change sign, or are noisy
#
# **Decide first.** The gradient of a knob flips every step: 20, $-20$, 20. Are Adam's steps still of length 1 (times the rate)?

# %%
# CORE: a gradient that flips its sign.
flipping = step_lengths(20 * np.resize([1.0, -1.0], 5))
print(np.round(flipping, 2))

# %% [markdown]
# **Notice:** the steps become much shorter. The mean cancels, but the size does not. Noise does the same in a milder way. Here are 80 noisy gradients of the lesson page.

# %%
# CORE: 80 noisy gradients, with two noise levels.
u = page_random(4)
z = np.array([page_normal(u) for _ in range(80)])
quiet = step_lengths(1 + 0.6 * z)
loud = step_lengths(1 + 2.0 * z)
print("last step, noise 0.6:", round(quiet[-1], 2), "  noise 2:", round(loud[-1], 2))
print("same, gradients x100: ", round(step_lengths(100 * (1 + 0.6 * z))[-1], 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_noise(1 + 0.6 * z, quiet, loud)

# %% [markdown]
# **Notice:** weak evidence gives short steps. Making all gradients 100 times larger changes nothing.
#
# ### Adam in code
#
# Now the whole optimizer. It does the same steps for every parameter at once.

# %%
# CORE: Adam.
def adam(grad, start, lr, steps, beta1=0.9, beta2=0.999, eps=1e-8):
    p = np.array(start, dtype=float)
    m, v = np.zeros(len(p)), np.zeros(len(p))
    path = [p]
    for t in range(1, steps + 1):
        g = grad(p)
        m = beta1 * m + (1 - beta1) * g            # mean of the gradient
        v = beta2 * v + (1 - beta2) * g ** 2       # mean of its square
        m_hat = m / (1 - beta1 ** t)               # correction: both began at 0
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(p)
    return np.array(path)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `m, v = np.zeros(len(p)), ...` | Two averages for each parameter, all 0. |
# | `for t in range(1, steps + 1):` | Counts from 1. At `t = 0` the correction would divide by 0. |
# | `g ** 2` | Squares each gradient on its own. |
# | `np.sqrt(v_hat) + eps` | The typical size, plus the tiny number. |

# %%
# CORE: Adam's first step in the ravine.
first = adam(ravine_grad, start, 0.1, 1)
print("gradient at the start:", ravine_grad(start))
print("Adam's first step:    ", first[1] - first[0])

# %% [markdown]
# **Notice:** the two gradients differ by more than a factor of ten. The first step is 0.1, the learning rate, in **both** directions. That is a step size for every parameter.
#
# **Keep this:** Adam divides each slope by its usual size. So every number moves by about the learning rate.
#
# ## 8. The race
#
# **Why now:** you know three methods. Which one is best? Let them run on the same hill.
#
# First the three optimizers in the ravine for 100 steps, each with its own settings.

# %%
# CORE: three methods, 100 steps in the ravine.
race3 = [("plain, lr 0.09", descend(ravine_grad, start, 0.09, 100), BLUE, "o"),
         ("momentum, lr 0.1, β 0.5",
          momentum(ravine_grad, start, 0.1, 100, 0.5), TEAL, "s"),
         ("Adam, lr 0.1", adam(ravine_grad, start, 0.1, 100), VIOLET, "^")]
for name, path, *_ in race3:
    print(f"{name:>23}: loss {ravine(path[-1]):.2g}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_map(ravine, race3, "Three methods, 100 steps")
draw_losses(ravine, race3, "The loss at every step")

# %% [markdown]
# On a log scale, a straight line means "multiplied by the same factor each step". Momentum has the steepest line here.
#
# Adam starts well and then swings around the bottom. Its steps do not shrink with the gradient. On this clean problem, momentum is the better tool.
#
# ### Four surfaces
#
# The lesson page has four surfaces. Two are new: a round bowl and two valleys.

# %%
# CORE: the bowl and the two valleys, with their gradients.
def bowl(p):
    return 0.5 * p[0] ** 2 + 0.5 * p[1] ** 2

def bowl_grad(p):
    return np.array([p[0], p[1]])

def valleys(p):
    return 0.5 * (p[0] ** 2 - 1.5) ** 2 - 0.35 * p[0] + 0.8 * p[1] ** 2

def valleys_grad(p):
    return np.array([2 * p[0] * (p[0] ** 2 - 1.5) - 0.35, 1.6 * p[1]])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_surfaces([("Ravine", ravine), ("Bowl", bowl), ("Saddle", saddle),
               ("Two valleys", valleys)])

# %%
# CORE: run all three from one start, on any surface.
def race(grad, lr, steps, beta=0.8, start=(-2.2, 1.3)):
    return {"plain": descend(grad, start, lr, steps),
            "momentum": momentum(grad, start, lr, steps, beta),
            "Adam": adam(grad, start, 0.1, steps)}      # Adam's own rate

def show(f, result):
    for name, path in result.items():
        print(f"{name:>8}: loss {f(path[-1]):.3g}")

# %% [markdown]
# Adam always uses the rate 0.1 here. Its rate means something else: the length of a step.

# %%
# CORE: the ravine at lr 0.02, then at 0.11, 20 steps each.
print("lr 0.02")
show(ravine, race(ravine_grad, 0.02, 20))
with np.errstate(over="ignore"):
    print("lr 0.11")
    show(ravine, race(ravine_grad, 0.11, 20))

# %% [markdown]
# **Notice:** at 0.11 plain descent leaves the map, and momentum survives. Adam does not change, because its rate did not change.
#
# **Decide first.** The start is on the side of the higher valley, and `lr` is 0.02 again. Which method reaches the deeper valley?

# %%
# CORE: the two valleys, 200 steps.
result = race(valleys_grad, 0.02, 200)
show(valleys, result)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_race(valleys, result, "Two valleys, lr 0.02, β 0.8")

# %% [markdown]
# **Notice:** momentum rolls over the ridge and ends at $-0.44$. The other two stop at 0.42. Is that always so? Try $\beta = 0.5$, and then search for the smallest $\beta$ that crosses.

# %%
# CORE: the smallest beta (in steps of 0.02) that reaches the deep valley.
def end_x(beta):
    return momentum(valleys_grad, (-2.2, 1.3), 0.02, 200, beta)[-1][0]

print("beta 0.5 ends at x =", round(end_x(0.5), 2))
for beta in np.arange(0.74, 0.84, 0.02):
    print(f"beta {beta:.2f}: end x = {end_x(beta):5.2f}")

# %% [markdown]
# A positive $x$ means the deep valley. **Notice:** the first $\beta$ that gets there is 0.80. With less memory, momentum stays in the near valley.
#
# ### The saddle and the bowl

# %%
# CORE: the saddle, from y = 0 and from y = 0.1.
for y0, steps in [(0.0, 400), (0.1, 100)]:
    print(f"start y = {y0}, {steps} steps")
    result = race(saddle_grad, 0.02, steps, start=(-2.2, y0))
    for name, path in result.items():
        print(f"  {name:>8}: end {np.round(path[-1], 2)}  loss {saddle(path[-1]):.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_race(saddle, result, "The saddle, start y = 0.1", (-2.6, 2.6))

# %% [markdown]
# **Notice:** from $y = 0$ all three stop at the center. The slope is 0 there, but it is no bottom. From $y = 0.1$ all of them leave, and plain descent is last.

# %%
# CORE: a round bowl, lr 0.1, 40 steps.
result = race(bowl_grad, 0.1, 40)
show(bowl, result)

# %% [markdown]
# **Notice:** in a round bowl plain descent works well. Adam circles near the bottom, and ends higher.
#
# ### A badly scaled problem
#
# So what is Adam for? Measure one parameter in units 1,000 times smaller. The loss along $y$ is then 1,000,000 times sharper.

# %%
# CORE: the badly scaled loss and its gradient.
def badly_scaled(p):
    return 0.5 * p[0] ** 2 + 0.5 * (1000 * p[1]) ** 2

def badly_scaled_grad(p):
    return np.array([p[0], 1e6 * p[1]])

print("gradient at (1.7, -0.6):", badly_scaled_grad(np.array([1.7, -0.6])))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_stretched()

# %% [markdown]
# The two curves have the same shape. Look at the numbers on the loss axis.
#
# Someone who tries ten learning rates for one method and one for another learns little. So each method gets the best of the same nine rates.

# %%
# CORE: the best loss of each method over nine learning rates.
rates = 10.0 ** np.arange(-8, 1)
with np.errstate(over="ignore", invalid="ignore"):
    for name, method in [("plain", descend), ("momentum", momentum), ("Adam", adam)]:
        ends = [(badly_scaled(method(badly_scaled_grad, [1.7, -0.6], lr, 500)[-1]), lr)
                for lr in rates]
        final, lr = min(e for e in ends if np.isfinite(e[0]))
        print(f"{name:>8}: best loss {final:9.3g} at lr = {lr:g}")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `10.0 ** np.arange(-8, 1)` | Nine rates: from 0.00000001 up to 1. |
# | `np.errstate(...)` | Hides warnings when numbers get too large to store. |
# | `np.isfinite(e[0])` | Drops runs that ended in `inf` or `nan` (no number). |
# | `min(...)` | The pair with the lowest loss. |
#
# **Notice:** plain descent and momentum need a tiny rate to survive the steep knob. Then the gentle knob hardly moves in 500 steps. Adam does not care about the units.
#
# Real networks have parameters at many scales. So Adam and its relatives are the usual starting point.
#
# **Keep this:** no method wins everywhere. Give each one its own best learning rate before you compare them.
#
# ## Recap
#
# | Question | Formula | With numbers |
# |---|---|---|
# | How do we step? | $w \leftarrow w - \eta L'(w)$ | $-1 - 0.1 \times (-6) = -0.4$ |
# | What is the limit? | $\eta < 2/a$ | $a = 20$: below 0.1 |
# | How good is a batch? | error $\approx$ error for one point $/ \sqrt{B}$ | 4 times the points, half the error |
# | Steps in an epoch? | $N / B$ | $64 / 4 = 16$ |
# | Momentum | $v \leftarrow \beta v + \nabla L$ | grows to 10 times a steady gradient |
# | Adam's step | $\eta\, \hat m / (\sqrt{\hat v} + \epsilon)$ | about $\eta$ for every parameter |
#
# - Step against the gradient. Above $2/a$ you diverge.
# - A mini-batch gradient is right on average, and it gives many more steps for the same work.
# - Momentum amplifies agreement and damps alternation.
# - Adam divides by the typical gradient size.
# - Gradient descent can stop in a local valley or at a saddle.
#
# Next: open the practice notebook and write the optimizers yourself.
