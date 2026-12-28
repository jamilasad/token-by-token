# %% [markdown]
# # Research week 46 · Training dynamics and theory
#
# Deep learning has no complete theory. It does have surprises, explanations and limits. In this notebook you run small experiments and see each surprise yourself.
#
# **How to use it.** Before you run a cell, say what you expect. These results surprised researchers too, so a wrong guess is fine.
#
# **The route**
#
# 1. **Three bins.** A way to file a claim.
# 2. **Too many weights, and still good.** Double descent.
# 3. **It understands late.** Grokking.
# 4. **Learning without changing a weight.** One gradient step inside attention.
# 5. **Did it need all its weights?** A lottery ticket.
# 6. **Predict the run you cannot afford.** Scaling laws.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning**
#
# | Color | Meaning |
# |---|---|
# | Blue | what the model trained on, and its training error or accuracy |
# | Rose | error on new data |
# | Green | the true rule, or accuracy on new questions |
# | Amber | the size of the weights, a penalty, or what we look at now |
# | Violet | a comparison model |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Overfitting (week 9):** a model learns the noise of its training examples. Then it does badly on new ones.
# - **Learning rate (week 6):** the size of one training step.
# - **Weighted average (week 17):** attention adds up values, and each value has its own weight.
# - **Pruning (week 33):** remove the weights that matter least.
# - **Power law (week 25):** the error falls like a power of the amount of data.

# %%
# CORE: load the libraries.
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ROSE, GREEN, AMBER, VIOLET = "#2747D4", "#B3261E", "#17694A", "#B7791F", "#6B46C1"
GRAY, INK = "#888888", "#1C1C28"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold",
                     "legend.frameon": False, "legend.fontsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def draw_points():
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(T, np.sin(2.5 * T), "--", color=GREEN, label="the true rule")
    ax.plot(X8, Y8, "o", color=BLUE, ms=7, label="8 noisy points")
    ax.set_xlabel("input x"); ax.set_ylabel("y"); ax.legend(loc="upper left")
    ax.set_title("Eight points near a hidden curve"); plt.show()


def draw_fits(title, panels):
    """panels: list of (name, curve, color)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.5),
                             squeeze=False)
    for ax, (name, curve, color) in zip(axes[0], panels):
        ax.plot(T, np.sin(2.5 * T), "--", color=GREEN, label="true rule")
        ax.plot(T, curve, color=color, lw=2.2, label="fitted curve")
        ax.plot(X8, Y8, "o", color=BLUE, ms=6, label="training points")
        low = min(-2.0, curve.min() - 0.4)
        ax.set_ylim(low, max(2.0, curve.max() + 0.4))
        ax.set_title(name); ax.set_xlabel("input x")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3)
    fig.suptitle(title, fontweight="bold")
    plt.tight_layout(rect=(0, 0.09, 1, 1)); plt.show()


def draw_table(values, columns, title, note):
    """A table of numbers as colored squares. The last column is the answer."""
    fig, ax = plt.subplots(figsize=(0.55 * len(columns) + 1.6, 0.3 * len(values) + 1.4))
    inputs = values[:, :-1]
    ax.imshow(inputs, cmap="PuOr", vmin=-3, vmax=3, aspect="auto")
    for r, row in enumerate(values):
        ax.text(len(columns) - 1, r, f"{row[-1]:+.1f}", ha="center", va="center",
                color=BLUE, fontsize=10)
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_xticks(range(len(columns))); ax.set_xticklabels(columns, fontsize=10)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(range(1, len(values) + 1), fontsize=10)
    ax.set_ylabel("example"); ax.set_xlabel(note, fontsize=10)
    ax.set_title(title); plt.show()


def draw_sweep(sizes_shown, med_shown):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    floor = 0.002                               # where an error of 0 is drawn
    axes[0].plot(sizes_shown, np.maximum(med_shown[:, 0], floor), "o-", ms=4,
                 color=BLUE, label="training error")
    axes[0].plot(sizes_shown, med_shown[:, 1], "o-", ms=4, color=ROSE,
                 label="test error")
    axes[0].set_yscale("log"); axes[0].set_ylim(floor * 0.7, 12)
    axes[0].set_yticks([floor, 0.01, 0.1, 1, 10])
    axes[0].set_yticklabels(["0", "0.01", "0.1", "1", "10"])
    axes[0].set_ylabel("squared error (median of 20)"); axes[0].legend(loc="lower left")
    axes[0].set_title("Error against the size of the model")
    axes[1].plot(sizes_shown, med_shown[:, 2], "o-", ms=4, color=AMBER)
    axes[1].set_yscale("log"); axes[1].set_title("Length of the fitted weights")
    for ax in axes:
        ax.set_xscale("log"); ax.axvline(N, color=GRAY, ls=":")
        ax.set_xlim(1.8, 230); ax.set_xticks([2, 5, 10, 20, 50, 100, 200])
        ax.set_xticklabels([2, 5, 10, 20, 50, 100, 200])
        ax.set_xlabel("units p (dotted line: 20)")
    plt.tight_layout(); plt.show()


def draw_penalty(plain_curve, penalty_curve, more_curve):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax in axes:
        ax.plot(sizes, plain_curve, "o-", ms=4, color=ROSE,
                label="20 examples, no penalty")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("units p")
        ax.set_xticks([2, 5, 10, 20, 50, 100, 200])
        ax.set_xticklabels([2, 5, 10, 20, 50, 100, 200])
        ax.set_ylim(0.07, 30)
    axes[0].plot(sizes, penalty_curve, "s-", ms=4, color=AMBER,
                 label="20 examples, penalty 0.02")
    axes[1].plot(sizes, more_curve, "^--", ms=4, color=INK,
                 label="30 examples, no penalty")
    axes[0].set_title("A small penalty removes the peak")
    axes[1].set_title("More examples move the peak")
    axes[0].set_ylabel("test error (median of 20)")
    for ax in axes:
        ax.legend(loc="upper right")
    plt.tight_layout(); plt.show()


def draw_questions(filled):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.imshow(filled, cmap=plt.matplotlib.colors.ListedColormap(["white", BLUE]))
    ax.add_patch(plt.Rectangle((12 - 1, 40 - 1), 2, 2, fc="none", ec=AMBER, lw=2.5))
    ax.set_xlabel("b"); ax.set_ylabel("a")
    ax.set_title("All questions a + b (blue: used in training)")
    ax.spines[["top", "right"]].set_visible(True); plt.show()


def draw_grok(logs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, wd in zip(axes, logs):
        log = logs[wd]
        ax.plot(log[:, 0], log[:, 1], color=BLUE, lw=2, label="training accuracy")
        ax.plot(log[:, 0], log[:, 2], color=GREEN, lw=2, label="test accuracy")
        ax.set_xscale("log"); ax.set_xlabel("training step (log scale)")
        ax.set_title("weight decay %.1f" % wd)
    axes[0].set_ylabel("accuracy"); axes[0].legend(loc="center left")
    plt.tight_layout(); plt.show()


def draw_norms(logs):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for wd, style in [(0.0, "--"), (1.0, "-")]:
        ax.plot(logs[wd][:, 0], logs[wd][:, 3], style, color=AMBER, lw=2,
                label="weight decay %.1f" % wd)
    ax.set_xscale("log"); ax.set_xlabel("training step (log scale)")
    ax.set_ylabel("length of all weights"); ax.legend()
    ax.set_title("Without weight decay, the weights grow"); plt.show()


def draw_examples():
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.axhline(0, color=GRAY, lw=0.8); ax.axvline(0, color=GRAY, lw=0.8)
    for (a, b), answer in zip(X4, y4):
        ax.plot(a, b, "o", color=BLUE, ms=9)
        ax.text(a, b + 0.17, f"answer {answer:+.0f}", color=BLUE, ha="center")
    ax.plot(q[0], q[1], "*", color=AMBER, ms=18)
    ax.text(q[0], q[1] + 0.2, "question: ?", color=AMBER, ha="center")
    ax.set_xlim(-0.6, 2.7); ax.set_ylim(-1.5, 1.7)
    ax.set_xlabel("first number of x"); ax.set_ylabel("second number of x")
    ax.set_title("Four examples of a hidden rule, and a question"); plt.show()


def draw_matrix(matrix):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=0.75)
    for r in range(4):
        for c in range(4):
            ax.text(c, r, f"{matrix[r, c]:.2f}", ha="center", va="center",
                    color="white" if matrix[r, c] > 0.4 else INK)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(range(1, 5)); ax.set_yticklabels(range(1, 5))
    ax.set_xlabel("number in the example's x"); ax.set_ylabel("number in the question")
    ax.set_title("The learned matrix: large diagonal"); plt.show()


def draw_errors(names, values):
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.barh(names, values, color=[GRAY, VIOLET, INK, VIOLET])
    for i, v in enumerate(values):
        ax.text(v + 0.06, i, f"{v:.2f}", va="center")
    ax.invert_yaxis(); ax.set_xlim(0, 4.6)
    ax.set_xlabel("error on new questions")
    ax.set_title("The trained layer matches one gradient step"); plt.show()


def draw_lottery_data():
    example = X_all[:10].numpy()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.imshow(example, cmap="PuOr", vmin=-3, vmax=3, aspect="auto")
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 8, 10, fc="none", ec=AMBER, lw=3))
    for r in range(10):
        ax.text(31.0, r, f"class {int(labels[r])}", va="center", color=BLUE,
                fontsize=10)
    ax.set_xlim(-0.5, 33.5); ax.set_xticks([0, 7, 14, 21, 29])
    ax.set_xticklabels([1, 8, 15, 22, 30])
    ax.set_yticks(range(10)); ax.set_yticklabels(range(1, 11), fontsize=10)
    ax.set_xlabel("input number (amber frame: the 8 inputs that decide the class)")
    ax.set_ylabel("example"); ax.set_title("Ten examples: 30 inputs each, one class")
    plt.show()


def draw_ticket(rows):
    left = np.array([r[0] for r in rows]) * 100
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for j, color, name in [(1, GREEN, "ticket: its own starting values"),
                           (2, VIOLET, "control: new random values")]:
        acc = np.array([r[j] for r in rows])
        ax.plot(left, acc.mean(1), "o-", color=color, label=name)
        ax.fill_between(left, acc.min(1), acc.max(1), color=color, alpha=0.15)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xticks(left)
    ax.set_xticklabels([f"{v:.0f}" if v > 20 else f"{v:.1f}" for v in left])
    ax.minorticks_off()
    ax.set_xlabel("percent of weights left (sparser to the right)")
    ax.set_ylabel("test accuracy"); ax.legend(loc="lower left")
    ax.set_title("The starting values matter when few weights are left"); plt.show()


def draw_target():
    r = np.random.default_rng(5)
    X = r.normal(size=(300, 6))
    y = target_fn(X) + 0.1 * r.normal(size=300)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True)
    for i, ax in enumerate(axes):
        ax.plot(X[:, i], y, "o", color=BLUE, ms=3)
        ax.set_xlabel("input %d" % (i + 1))
    axes[0].set_ylabel("noisy answer y")
    fig.suptitle("300 examples, seen through 3 of the 6 inputs", fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_line(width, show_held_out):
    err = errors[width]
    a, b = fit_power_law(ns[:5], err[:5])
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    ax.loglog(ns[:5], err[:5], "o", color=BLUE, label="runs used for the fit")
    ax.loglog(ns, a * ns ** (-b), "--", color=GRAY, label="fitted line")
    if show_held_out:
        ax.loglog(ns[5:], err[5:], "s", color=ROSE, label="larger runs, held out")
    ax.set_xlim(40, 8500); ax.set_ylim(0.005, 0.1)
    ax.set_xticks(ns); ax.set_xticklabels(ns, fontsize=10)
    ax.set_yticks([0.01, 0.02, 0.05, 0.1]); ax.set_yticklabels([0.01, 0.02, 0.05, 0.1])
    ax.minorticks_off()
    ax.set_xlabel("training examples n (log scale)")
    ax.set_ylabel("test error (log scale)")
    ax.legend(loc="lower left")
    title = "the line misses" if show_held_out else "a straight line fits well"
    ax.set_title("%d units: %s" % (width, title)); plt.show()

# %% [markdown]
# ## 1. Three bins
#
# This week tells surprising stories. First you need a way to file them.
#
# | Bin | What it looks like | Example of this week |
# |---|---|---|
# | Proved in a simple model | mathematics, under stated conditions | least squares has an error peak when weights equal examples |
# | Seen again and again | many experiments agree, no full proof | error falls like a power of the amount of data |
# | A story that fits | a good explanation, not yet tested enough | large networks work because they hold many lucky small networks |
#
# **Before you read on:** "Weight decay slowly moves the network from memorizing to understanding." Which bin?
#
# The answer is **a story that fits what was seen**. Ask this of every claim in this notebook.

# %% [markdown]
# ## 2. More weights than examples
#
# Week 9 said that too many weights fit the noise. Yet your models had far more weights than examples, and they worked.
#
# We start very small: one input, eight noisy points, and a true rule that we know.

# %%
# CORE: eight noisy points near the rule y = sin(2.5 x).
r = np.random.default_rng(3)
X8 = np.linspace(-1, 1, 8)
Y8 = np.round(np.sin(2.5 * X8) + 0.2 * r.normal(size=8), 2)
T = np.linspace(-1, 1, 81)                     # many places, to draw a curve
print("x:", X8.round(2))
print("y:", Y8)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `np.linspace(-1, 1, 8)` | 8 evenly spaced inputs from -1 to 1 |
# | `np.sin(2.5 * X8) + 0.2 * ...` | the true rule plus some noise |
# | `T` | 81 inputs that are used only to draw and to check the curve |

# %%
# PICTURE: the points and the true rule.
draw_points()

# %% [markdown]
# The model has random **units**. Each unit turns the input `x` into one number, `max(a·x + b, 0)`. The numbers `a` and `b` are random and never learn.
#
# Only one output weight per unit is fitted, by least squares. Such frozen units are called **random features**.
#
# **Before you run it:** you have 8 points. How many units does the model need to pass through all of them? Is that a good thing?

# %%
# CORE: draw 200 random units once. A model with p units uses the first p.
q_units = np.random.default_rng(91)
unit_a = 1.5 * q_units.normal(size=200)
unit_b = q_units.uniform(-1, 1, 200)

def features(x, p):
    return np.maximum(np.outer(x, unit_a[:p]) + unit_b[:p], 0) / np.sqrt(p)

# %% [markdown]
# `features(x, p)` gives a table with one row per input and one column per unit. Seed 91 was chosen because it shows the effect clearly.

# %%
# CORE: fit the output weights, then measure the fit.
def fit(p, lam=0.0):
    P = features(X8, p)
    if lam == 0:
        w = np.linalg.lstsq(P, Y8, rcond=None)[0]                  # shortest solution
    else:
        w = np.linalg.solve(P.T @ P + lam * np.eye(p), P.T @ Y8)   # with a penalty
    curve = features(T, p) @ w
    errors = ((P @ w - Y8) ** 2).mean(), ((curve - np.sin(2.5 * T)) ** 2).mean()
    return curve, errors[0], errors[1], np.linalg.norm(w)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `lstsq` | finds the weights with the smallest squared error. If many fit equally well, it takes the shortest. |
# | `solve(P.T @ P + lam * ...)` | minimizes `squared error + lam × squared length of the weights` |
# | `curve` | the model's answer at the 81 places |
# | two errors | against the 8 points (training) and against the true rule |
# | `np.linalg.norm(w)` | the length of the weights: large values give a large length |

# %%
# CORE: a small printer, then 2 and 4 units.
def show(p, lam=0.0):
    curve, train, rule, length = fit(p, lam)
    print(f"{p:3d} units  training {train:.2f}  against the rule {rule:.2f}  "
          f"length {length:,.0f}  lowest value {curve.min():.1f}")
    return curve

curve2, curve4 = show(2), show(4)

# %%
# PICTURE: 2 and 4 units.
draw_fits("Too few units, then about right",
          [("2 units", curve2, INK), ("4 units", curve4, INK)])

# %% [markdown]
# With 2 units the curve is almost flat: it cannot follow the points. With 4 units it misses the points a little, and it is close to the true rule.
#
# **Before you run it:** 8 units for 8 points. The curve can pass through every point. How will it look between them: smooth, or wild?

# %%
# CORE: 7 and 8 units.
curve7, curve8 = show(7), show(8)

# %%
# PICTURE: 8 units. The vertical axis had to grow.
draw_fits("8 units: perfect on the points, wild between them",
          [("8 units", curve8, INK)])

# %% [markdown]
# It is wild. The training error is 0, but the error against the rule is large. Only one set of weights passes through all 8 points, and it needs huge values that cancel at the points.
#
# The model with 7 units is even a little worse against the rule.
#
# **Before you run it:** what do you expect from 200 units? Also try 8 units with a small **penalty** on large weights.

# %%
# CORE: many more units, and 8 units with a small penalty.
curve200 = show(200)
curve8p = show(8, lam=0.001)

# %%
# PICTURE: two ways to calm the curve.
draw_fits("Calm again: many units, or a small penalty",
          [("200 units, no penalty", curve200, INK),
           ("8 units, penalty 0.001", curve8p, AMBER)])

# %% [markdown]
# With 200 units there are many perfect fits, and the solver takes the shortest one. It is calm. With a penalty, 8 units no longer swing.
#
# A preference that comes from the method, and is nowhere in the loss, is called **implicit regularization**. Gradient descent that starts at zero makes the same choice on this problem.

# %% [markdown]
# ### A larger test
#
# Now each example has five inputs. There are 20 training examples of one linear rule, with noise, and 300 new ones for testing.
#
# Each model gets 20 different random draws. We look at the middle result, the **median**.

# %%
# CORE: the hidden rule of this test.
D, N = 5, 20
true_w = np.random.default_rng(999).normal(size=D)
true_w /= np.linalg.norm(true_w)
r = np.random.default_rng(0)                       # the same first draws as one_fit
X_demo = r.normal(size=(N, D)); r.normal(size=(300, D))
y_demo = X_demo @ true_w + 0.2 * r.normal(size=N)

# %% [markdown]
# `true_w` is the hidden rule. `X_demo` and `y_demo` are the 20 examples of draw number 0.

# %%
# PICTURE: the 20 training examples of draw number 0.
draw_table(np.column_stack([X_demo, y_demo])[:12],
           ["in 1", "in 2", "in 3", "in 4", "in 5", "answer"],
           "The first 12 of 20 examples",
           "orange and purple: the size and sign of an input")

# %% [markdown]
# The next cell does the whole experiment for one model and one draw. It is long, because it is one definition.

# %%
# CORE: one experiment. Fit p random units to n examples.
def one_fit(p, seed, lam=0.0, noise=0.2, n=N):
    r = np.random.default_rng(seed)
    X, X_test = r.normal(size=(n, D)), r.normal(size=(300, D))
    y = X @ true_w + noise * r.normal(size=n)
    W, b = r.normal(size=(p, D)), r.uniform(-1, 1, p)
    phi = lambda Z: np.maximum(Z @ W.T + b, 0) / np.sqrt(p)
    P = phi(X)
    if lam == 0:
        w = np.linalg.lstsq(P, y, rcond=None)[0]                  # shortest solution
    else:
        w = np.linalg.solve(P.T @ P + lam * np.eye(p), P.T @ y)
    test = ((phi(X_test) @ w - X_test @ true_w) ** 2).mean()
    return ((P @ w - y) ** 2).mean(), test, np.linalg.norm(w)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `r = ...` | a random generator for this draw |
# | `X, X_test`, `y` | training inputs, test inputs, noisy training answers |
# | `W, b`, `phi` | the frozen random units |
# | `lstsq` or `solve` | fit the output weights, without or with a penalty |
# | `return` | training error, test error, length of the weights |

# %%
# CORE: run all draws and keep the middle result.
def sweep(model_sizes, lam=0.0, noise=0.2, n=N):
    runs = [[one_fit(p, s, lam, noise, n) for s in range(20)] for p in model_sizes]
    return np.median(np.array(runs), axis=1)    # per size: train, test, length

sizes = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 40, 60, 100, 200]
small = sweep(sizes[:10])                          # sizes 2 to 20
for p, row in zip(sizes[:10], small):
    print(f"{p:3d} units   training {row[0]:.2f}   test {row[1]:.2f}")

# %% [markdown]
# Read the test column from the top. First more units help. Then the test error climbs, and at 20 units it jumps.
#
# At 20 units the training error is 0: there are as many weights as examples. This point is the **interpolation threshold**.
#
# **Before you run it:** 200 units give ten times as many weights as examples. Is the test error larger than at 20 units, about 1, or small?

# %%
# CORE: the sizes from 22 to 200.
med = np.vstack([small, sweep(sizes[10:])])    # add the larger sizes
for p, row in zip(sizes[10:], med[10:]):
    print(f"{p:3d} units   test {row[1]:.2f}   length of the weights {row[2]:.1f}")
print(f"length at 20 units: {med[sizes.index(20), 2]:.1f}")

# %%
# PICTURE: the whole curve, and the length of the weights.
draw_sweep(sizes, med)

# %% [markdown]
# It is small. The test error falls again and ends under the best small model, the one with 10 units. This is **double descent**.
#
# The right picture explains much. Past the threshold many weight lists fit the data. With more units, the shortest of them gets shorter.
#
# **Before you run it:** with 30 examples in place of 20, where is the worst number of units? What does a small penalty do?

# %%
# CORE: a penalty, and more examples.
ridge_med = sweep(sizes, lam=0.02)
more_med = sweep(sizes, n=30)
i = sizes.index(30)
print(f"30 units, 20 examples: test error {med[i, 1]:.2f}")
print(f"30 units, 30 examples: test error {more_med[i, 1]:.2f}")
print(f"worst size with 30 examples: {sizes[int(more_med[:, 1].argmax())]} units")

# %%
# PICTURE: the penalty and the extra examples.
draw_penalty(med[:, 1], ridge_med[:, 1], more_med[:, 1])

# %% [markdown]
# The peak moved to 30, where weights equal examples again. So for one model of 30 units, more data made it worse.
#
# The penalty adds to the loss: `loss = Σ (prediction − y)² + λ Σ w²`. Which is the smallest `λ` that removes the peak?

# %%
# CORE: up to 25 units, does the test error ever rise by more than 0.05?
up_to_25 = sizes[:sizes.index(25) + 1]
n25 = len(up_to_25)
curves = {0.0: med[:n25], 0.002: sweep(up_to_25, lam=0.002),
          0.02: ridge_med[:n25], 0.2: sweep(up_to_25, lam=0.2)}
for lam, result in curves.items():
    test = result[:, 1]
    print(f"penalty {lam:<5}   largest rise {max(np.diff(test).max(), 0):.2f}")

# %% [markdown]
# The smallest tested penalty with no rise over 0.05 is 0.02.
#
# And without any noise? Guess whether the peak disappears.

# %%
# CORE: the same sweep with no noise at all.
clean = sweep(sizes, noise=0.0)
print(f"noise 0.2: test error at 20 units {med[sizes.index(20), 1]:.2f}")
print(f"noise 0.0: test error at 20 units {clean[sizes.index(20), 1]:.2f}")

# %% [markdown]
# The peak is still there. 20 random units cannot copy the rule exactly, so the model still strains to fit.
#
# **Bin:** proved for simple models, and seen often in networks. A network with good regularization may show no bump.
#
# **Keep:** With as many weights as examples there is one perfect fit, and it is often wild. With many more weights there are many perfect fits, and the method takes a gentle one.

# %% [markdown]
# ## 3. It understands late
#
# In section 2 the size of the model changed. Now the size stays, and only time passes.
#
# The task is the remainder of `a + b` after division by 47. For example, 40 + 12 = 52, and the remainder is 5.

# %%
# CORE: all 47 x 47 questions, and the half that is used for training.
perm = torch.randperm(47 * 47, generator=torch.Generator().manual_seed(0))
filled = np.zeros(47 * 47)
filled[perm[: 47 * 47 // 2].numpy()] = 1
filled = filled.reshape(47, 47)                    # row a, column b
print("questions in total:", 47 * 47)
print("used for training :", int(filled.sum()))
print("never shown       :", int((1 - filled).sum()))
print("example: (40 + 12) mod 47 =", (40 + 12) % 47)

# %%
# PICTURE: the table of questions. The amber frame marks a = 40, b = 12.
draw_questions(filled)

# %% [markdown]
# The network sees each number only as a name, an **embedding**. So nothing tells it that 5 comes after 4.
#
# The next cell trains the network. It is one long definition.

# %%
# CORE: train on half of the questions, and write down both accuracies.
def grok_run(weight_decay, steps, p=47, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    a = torch.arange(p).repeat_interleave(p); b = torch.arange(p).repeat(p)
    y = (a + b) % p
    perm = torch.randperm(p * p); train, test = perm[: p * p // 2], perm[p * p // 2:]
    emb = nn.Embedding(p, 64)
    net = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, p))
    params = list(emb.parameters()) + list(net.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    model = lambda i: net(torch.cat([emb(a[i]), emb(b[i])], dim=-1))
    acc = lambda i: (model(i).argmax(-1) == y[i]).float().mean().item()
    log, next_log = [], 1
    for step in range(1, steps + 1):
        loss = F.cross_entropy(model(train), y[train])       # the whole training half
        opt.zero_grad(); loss.backward(); opt.step()
        if step >= next_log or step == steps:
            with torch.no_grad():
                norm = sum((q ** 2).sum() for q in params).sqrt().item()
                log.append((step, acc(train), acc(test), norm))
            next_log = max(step + 1, int(step * 1.2))
    return np.array(log)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `a, b, y` | every question and its right answer |
# | `train, test` | a random half for training, the other half never shown |
# | `emb`, `net` | the embedding of each number, then a small network |
# | `AdamW(..., weight_decay=...)` | the optimizer. **Weight decay** shrinks all weights a little at every step. |
# | `loss`, `opt.step()` | one training step |
# | `log.append(...)` | now and then: step, training accuracy, test accuracy, length of the weights |
#
# **Before you run it:** you stop at step 300. Training accuracy is 100%, and test accuracy is near 0. What do you write in your report?

# %%
# CORE: one run without weight decay, one run with weight decay 1.0.
grok = {wd: grok_run(wd, 1600) for wd in (0.0, 1.0)}
for wd, log in grok.items():
    memorized = log[log[:, 1] > 0.99][0, 0]
    at_300 = log[log[:, 0] <= 300][-1, 2]
    solved = log[log[:, 2] > 0.95]
    late = f"at step {solved[0, 0]:.0f}" if len(solved) else "never in this run"
    print(f"weight decay {wd}: training passes 99% at step {memorized:.0f}")
    print(f"   test near step 300: {at_300:.3f}   test at the end: {log[-1, 2]:.3f}"
          f"   test passes 95%: {late}")

# %%
# PICTURE: accuracy over time. Equal distances on the step axis are equal factors.
draw_grok(grok)

# %% [markdown]
# A good report says "not within 300 steps", and not "it cannot learn this". With weight decay 1.0 the network memorizes early. Much later the test accuracy climbs to nearly 100%.
#
# That delayed jump is **grokking**. Power and colleagues first reported it in 2022.
#
# The page shows steps 188 and 10,352 for memorizing and solving. Its runs use a smaller learning rate and 40,000 steps. Without weight decay, the page's test accuracy was still 0.4% after 40,000 steps.

# %%
# PICTURE: the length of all weights during training.
draw_norms(grok)

# %% [markdown]
# The usual story goes like this. A memorizing solution is found quickly. A general one gives the same outputs with smaller weights, and weight decay keeps pushing toward it.
#
# The picture fits this story. It does not prove it.
#
# Be careful: the data are small and clean, with one run per setting, chosen so that the effect shows. If your own model is at chance on new data, look for a bug first.
#
# **Bin:** grokking is seen again and again on small tasks. The reason for it is a story that fits.
#
# **Keep:** A network can know every training question for hundreds or thousands of steps before it answers new ones. It is not a promise.

# %% [markdown]
# ## 4. Learning without changing a weight
#
# So far the weights changed. A prompt with examples also teaches, and no weight changes.
#
# Each prompt has a hidden rule `y = w · x` (a dot product). The rule is new in every prompt, so the model cannot memorize it.

# %%
# CORE: four examples of one hidden rule, and a question.
X4 = np.array([[1, 0], [0, 1], [1, 1], [1, -1]])
y4 = np.array([2, -1, 1, 3])
q = np.array([2, 1])                 # the question; the right answer is 3
print("answers of the hidden rule w = (2, -1):", X4 @ np.array([2, -1]))

# %%
# PICTURE: the four examples and the question.
draw_examples()

# %% [markdown]
# **Before you run it:** start with the guess `w = (0, 0)`. The example `x = (1, −1)` has the answer 3. In which direction should `w` move, so that the model's answer for this example grows?

# %%
# CORE: way A. One gradient step on the four examples.
pulls = X4 * y4[:, None]             # each example pulls w along its x, times its y
print("the four pulls:", pulls.tolist())
w_step = pulls.sum(axis=0) / 4       # step size 1, divided by the 4 examples
print("sum of the pulls:", pulls.sum(axis=0), "  new w:", w_step)
print("answer to the question:", w_step @ q)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `X4 * y4[:, None]` | multiplies every example's `x` by its own answer |
# | `pulls.sum(axis=0) / 4` | the average pull: the new `w` |
# | `w_step @ q` | the model's answer to the question |
#
# So `w` moves along `x = (1, −1)` for that example, as far as its answer says.
#
# **Before you run it:** now compare the question with each example by a dot product. Multiply each score with the example's answer, and average. What comes out?

# %%
# CORE: way B. Compare the question with each example.
scores = X4 @ q                      # one score per example
print("scores:", scores)
print("score times answer:", scores * y4)
print("answer:", (scores * y4).sum() / 4)

# %% [markdown]
# It is the same answer, 2.25. The two ways do the same sums in a different order:
#
# $$\hat{y} = \frac{\eta}{k} \sum_i (x \cdot x_i)\, y_i$$
#
# Here `η` is the step size and `k` is the number of examples. In attention words, the question `x` is the **query**, each `xᵢ` is a **key**, and each `yᵢ` is a **value**. The formula is attention without the softmax.
#
# **Before you run it:** which step size makes the answer exactly 3?

# %%
# CORE: a step size of 4/3.
eta = 4 / 3
for question, right in [([2, 1], 3), ([-2, -1], -3)]:
    answer = eta * (X4 @ question * y4).sum() / 4
    print(f"question {question}: answer {answer:.2f}, right answer {right}")

# %% [markdown]
# One step can be enough here, because these four examples are spread evenly. In general it is not.
#
# ### Leave the softmax out
#
# **Before you run it:** ordinary attention turns the scores into weights with a softmax. What happens to the answer?

# %%
# CORE: the same attention, with the usual softmax. This is a mistake on purpose.
for question, right in [([2, 1], 3), ([-2, -1], -3)]:
    scores = X4 @ question
    plain = (scores / 4 * y4).sum()                        # divide by the count
    weights = np.exp(scores) / np.exp(scores).sum()        # softmax
    print(f"question {question}, right answer {right}")
    print(f"   weights {weights}")
    print(f"   with softmax {(weights * y4).sum():+.2f}   without softmax {plain:+.2f}")

# %% [markdown]
# With the softmax, the second answer has the wrong sign. Softmax weights are never negative, so a score of −3 cannot turn an answer around.
#
# The fix is to divide the scores by the number of examples.

# %% [markdown]
# ### Does training find the step?
#
# Now each prompt has ten examples, four numbers in each `x`, and a little noise. Every prompt has a new rule.

# %%
# CORE: a generator of prompts.
d, k = 4, 10

def make_prompts(batch, k=k, noise=0.1):
    w = torch.randn(batch, d)                              # a new rule every prompt
    X = torch.randn(batch, k, d)
    y = (X * w[:, None]).sum(-1) + noise * torch.randn(batch, k)
    x_new = torch.randn(batch, d)
    return X, y, x_new, (x_new * w).sum(-1)

# %% [markdown]
# `make_prompts` returns the examples `X` and `y`, the new question `x_new`, and the right answer for it.

# %%
# PICTURE: the ten examples of one random prompt.
torch.manual_seed(5)
X_one, y_one, _, _ = make_prompts(1)
draw_table(torch.cat([X_one[0], y_one[0, :, None]], dim=1).numpy(),
           ["x1", "x2", "x3", "x4", "y"], "One prompt: ten examples",
           "orange and purple: size and sign")

# %% [markdown]
# The layer has one attention head without a softmax. Each token is one example `(x, y)`, and the question is `(x, 0)`.

# %%
# CORE: one attention head without softmax.
class LinearAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_q = nn.Parameter(0.1 * torch.randn(d + 1, d + 1))
        self.W_k = nn.Parameter(0.1 * torch.randn(d + 1, d + 1))
        self.w_v = nn.Parameter(0.1 * torch.randn(d + 1))
    def forward(self, X, y, x_new):
        tokens = torch.cat([X, y[..., None]], dim=-1)
        question = torch.cat([x_new, torch.zeros(len(x_new), 1)], dim=-1)
        scores = ((question @ self.W_q)[:, None] * (tokens @ self.W_k)).sum(-1)
        return (scores * (tokens @ self.w_v)).mean(-1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `W_q, W_k, w_v` | the learned weights for query, key and value |
# | `tokens`, `question` | each example as 5 numbers, and the question with a 0 as its answer |
# | `scores` | the dot product of the query with every key |
# | `.mean(-1)` | score times value, averaged over the examples. There is no softmax. |

# %%
# CORE: train the layer on 1,000 batches of 256 prompts.
torch.manual_seed(0)
layer = LinearAttention()
opt = torch.optim.Adam(layer.parameters(), lr=1e-2)
for step in range(1000):
    X, y, x_new, target = make_prompts(256)
    loss = ((layer(X, y, x_new) - target) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print("trained on %d prompts, each with its own rule" % (1000 * 256))

# %% [markdown]
# Now we test on 20,000 new prompts. We compare the layer with three other methods.
#
# - Always answer 0.
# - The best **single** gradient step: we try 23 step sizes.
# - **Ridge regression**: least squares with a small penalty. It is the best possible method for these prompts.
#
# **Before you run it:** is the trained layer closer to the single step or to ridge regression?

# %%
# CORE: new prompts, and a single gradient step with many step sizes.
X, y, x_new, target = make_prompts(20000)
grad_dir = (X * y[..., None]).mean(1)                        # the average pull
def mse(pred): return ((pred - target) ** 2).mean().item()
rates = np.linspace(0.1, 1.2, 23)
gd = [mse((eta * grad_dir * x_new).sum(-1)) for eta in rates]
best_rate = rates[int(np.argmin(gd))]

# %% [markdown]
# `grad_dir` is the average pull of the ten examples, as in way A. `gd` holds the error of one step for each step size.

# %%
# CORE: the four errors side by side.
with torch.no_grad():
    attn_err = mse(layer(X, y, x_new))
XtX = X.transpose(1, 2) @ X + 0.1 ** 2 * torch.eye(d)
ridge_w = torch.linalg.solve(XtX, (X * y[..., None]).sum(1))
ridge_err = mse((ridge_w * x_new).sum(-1))
errs = [mse(torch.zeros_like(target)), min(gd), attn_err, ridge_err]
names = ["always answer 0", "best single step", "trained layer", "ridge regression"]
for name, err in zip(names, errs):
    print(f"{name:18s} {err:.3f}")
print(f"best step size {best_rate:.2f}    theory k / (k + 5) = {k / (k + 5):.2f}")

# %%
# PICTURE: the errors.
draw_errors(names, errs)

# %% [markdown]
# The trained layer is very close to the best single step, and far from ridge regression. The theory value for the best step size is close to the measured one.
#
# If the layer does `η (x · xᵢ) yᵢ`, then one matrix inside it should be `η` times the identity. Let us look.

# %%
# CORE: the matrix that links the question's x to an example's x.
with torch.no_grad():
    effective = ((layer.W_q @ layer.W_k.T)[:d, :d] * layer.w_v[d]).numpy()
off = effective - np.diag(np.diag(effective))
print(f"average of the diagonal: {np.diag(effective).mean():.2f}")
print(f"largest value elsewhere: {np.abs(off).max():.2f}")

# %%
# PICTURE: the matrix.
draw_matrix(effective)

# %% [markdown]
# It is close to the identity matrix times the best step size.
#
# **Before you run it:** ridge regression gets no noise now. How many examples does it need for a perfect answer, when `x` has 4 numbers?

# %%
# CORE: without noise, fit the rule from k examples.
r = np.random.default_rng(11)
rules = r.normal(size=(200, 4))
for n_examples in (1, 2, 3, 4):
    err = 0
    for w in rules:
        A = r.normal(size=(n_examples, 4))
        guess = np.linalg.lstsq(A, A @ w, rcond=None)[0]
        err += ((guess - w) ** 2).sum() / 200
    print(f"{n_examples} examples: error {err:.2f}")

# %% [markdown]
# Four examples are enough, as many as the rule has weights. These prompts are not the same as the ones on the page.
#
# **What this does not show.** A language model that reads three translations need not do this. There are other ways, such as the induction heads of research week 43.
#
# **Bin:** the two ways of section 4 give the same sums, which is proved. That large language models learn this way from text is a story.
#
# **Keep:** One gradient step on the examples of a prompt has the form of one attention layer without softmax. A small trained layer finds it.

# %% [markdown]
# ## 5. Did it need all its weights?
#
# A large network works. Week 33 removed small weights at the end. Sparse networks with random values usually trained worse.
#
# The data here are made by us. Each example has 30 inputs, of which 8 matter, and one of 6 classes.

# %%
# CORE: make the data.
SEEDS, SIZES = 3, [30, 100, 100, 6]
g = torch.Generator().manual_seed(1)
A, B = torch.randn(8, 40, generator=g), torch.randn(40, 6, generator=g)
X_all = torch.randn(8000, 30, generator=g)
score = torch.tanh(X_all[:, :8] @ A) @ B
labels = (score - score.mean(0)).argmax(-1)
X_tr, y_tr, X_te, y_te = X_all[:6000], labels[:6000], X_all[6000:], labels[6000:]

# %% [markdown]
# There are 6,000 training examples and 2,000 test examples. `SEEDS = 3` means that we train three networks at once, each with its own starting values.

# %%
# PICTURE: ten examples.
draw_lottery_data()

# %%
# CORE: fresh starting values, and the network itself.
def new_init(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(SEEDS, a, b, generator=g) * (2 / a) ** 0.5
            for a, b in zip(SIZES, SIZES[1:])]

def forward(weights, biases, masks, x):                      # x: (seeds, batch, 30)
    for i, (W, b, m) in enumerate(zip(weights, biases, masks)):
        x = x @ (W * m) + b
        if i < 2:
            x = F.relu(x)
    return x

# %% [markdown]
# A **mask** is a table of 0s and 1s with the same shape as the weights. `W * m` switches a removed weight off.

# %%
# CORE: train with a mask, then measure the test accuracy.
def train_masked(init, masks, steps=250, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = [w.clone().requires_grad_(True) for w in init]
    b = [torch.zeros(SEEDS, 1, n, requires_grad=True) for n in SIZES[1:]]
    opt = torch.optim.Adam(W + b, lr=3e-3)
    for _ in range(steps):
        i = torch.randint(0, 6000, (SEEDS, 128), generator=g)
        out = forward(W, b, masks, X_tr[i]).flatten(0, 1)
        loss = F.cross_entropy(out, y_tr[i].flatten()) * SEEDS
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        right = forward(W, b, masks, X_te.expand(SEEDS, -1, -1)).argmax(-1) == y_te
    return [w.detach() for w in W], right.float().mean(1).numpy()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `W`, `b` | a fresh copy of the starting weights, and zero biases |
# | `torch.randint` | picks 128 training examples for each network |
# | `loss`, `opt.step()` | one training step |
# | `right` | on the test examples: is the predicted class correct? |

# %%
# CORE: remove the smallest surviving weights.
def prune(weights, masks, fraction):
    out = []
    for W, m in zip(weights, masks):
        new = m.clone()
        for s in range(SEEDS):
            alive = m[s] > 0
            cut = W[s][alive].abs().quantile(fraction)
            new[s] = (alive & (W[s].abs() > cut)).float()
        out.append(new)
    return out

# %% [markdown]
# `cut` is the size under which a weight counts as small. It is computed for each layer and each network.
#
# Now the recipe of Frankle and Carbin (2019). Train, remove the smallest half, **rewind** the survivors to their starting values, and train again. The **control** keeps the same connections but takes new random values.
#
# **Before you run it:** only 3% of the weights are left. Does the control do better, the same, or worse than the ticket?

# %%
# CORE: seven rounds. Each round trains the ticket and the control.
original = new_init(100)
masks = [torch.ones_like(w) for w in original]
rows = []
for rnd in range(7):
    left = sum(m.sum().item() for m in masks) / sum(m.numel() for m in masks)
    trained, acc_ticket = train_masked(original, masks, seed=rnd)        # rewound
    _, acc_control = train_masked(new_init(200 + rnd), masks, seed=rnd)  # new values
    rows.append((left, acc_ticket, acc_control))
    print(f"{100 * left:5.1f}% left   ticket {acc_ticket.mean():.3f}"
          f"   control {acc_control.mean():.3f}")
    masks = prune(trained, masks, 0.5)

# %%
# PICTURE: ticket and control. The band is the range over 3 seeds.
draw_ticket(rows)

# %% [markdown]
# At 3% the control does worse. At 100%, 50%, 25% and 12.5% the two are close. At 50% and 25% the control is even a little better.
#
# The first share at which the ticket is at least 0.05 better is 3.1%.
#
# The **lottery ticket hypothesis** says that a large network holds a small one with lucky starting values. Which run shows that the starting values matter? The one with the same connections and new random values.
#
# Note the cost: each round is one full training. Later work found that large networks rewind better to a point early in training.

# %% [markdown]
# ### Wide valleys and sharp ones
#
# A common idea: a solution in a wide, flat valley of the loss does better on new data. Here is a catch.
#
# The model is `ŷ = w₂ · ReLU(w₁ · x)`, with one example `x = 1`, `y = 1`.
#
# **Before you run it:** three weight pairs give the same predictions. Do they sit in equally steep valleys?

# %%
# CORE: add 0.1 to w2 and see how much the loss grows.
def predict(w1, w2, x=1.0):
    return w2 * max(w1 * x, 0)

for w1, w2 in [(1, 1), (2, 0.5), (4, 0.25)]:
    loss = (predict(w1, w2 + 0.1) - 1) ** 2
    print(f"weights ({w1}, {w2}): prediction {predict(w1, w2):.0f}, "
          f"loss after the change {loss:.2f}")

# %% [markdown]
# The three pairs give the same answer for every positive `x`. Yet the third valley looks 16 times as steep as the first. So "flat" depends on how you measure.
#
# There is evidence that flatness and good test results go together. What causes what is open.
#
# **Bin:** tickets are seen in many experiments. The flat valley as an explanation is a story.
#
# **Keep:** Pruned networks with their own starting values last longer than the same shape with new values. In our test this shows only at about 3% of the weights or less.

# %% [markdown]
# ## 6. Predict the run you cannot afford
#
# All of this was small. How do you say something about a run that you cannot afford yet?
#
# A **scaling law** says that the error falls like `L(n) = a · n^(−b)`. On two log axes this is a straight line.
#
# **Before you run it:** the error is 0.08 with 100 examples and 0.04 with 400. If the line stays straight, what is it with 1,600?

# %%
# CORE: a fixed hidden function of six inputs.
r = np.random.default_rng(0)
A6, c6 = r.normal(size=(6, 60)), r.normal(size=60)
target_fn = lambda X: (np.maximum(X @ A6 + 0.3, 0) @ c6) / 8
X_eval = r.normal(size=(3000, 6)); y_eval = target_fn(X_eval)

# %% [markdown]
# `target_fn` is the true function. `X_eval` holds 3,000 new inputs to measure the error.
#
# The answer to the question is 0.02: four times the data halves the error, twice.

# %%
# PICTURE: the examples.
draw_target()

# %% [markdown]
# The learner is again random units with a small penalty. `width` is the number of units.

# %%
# CORE: train on n examples and return the test error.
def scaling_run(n, width, seeds):
    rw = np.random.default_rng(1)
    W, b = rw.normal(size=(6, width)), rw.uniform(-1, 1, width)
    phi = lambda X: np.maximum(X @ W + b, 0) / np.sqrt(width)
    errs = []
    for s in range(seeds):
        rs = np.random.default_rng(1000 * s + n)
        X = rs.normal(size=(n, 6)); y = target_fn(X) + 0.1 * rs.normal(size=n)
        P = phi(X)
        w = np.linalg.solve(P.T @ P + 0.01 * np.eye(width), P.T @ y)
        errs.append(((phi(X_eval) @ w - y_eval) ** 2).mean())
    return np.mean(errs)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `W, b`, `phi` | the frozen random units |
# | `rs`, `X`, `y` | n noisy training examples |
# | `solve` | fits the output weights with a penalty of 0.01 |
# | `errs` | the test error. Small runs are repeated with 3 seeds and averaged. |

# %%
# CORE: all runs. We look only at the five small ones for now.
ns = np.array([50, 100, 200, 400, 800, 1600, 3200, 6400])
errors = {width: np.array([scaling_run(n, width, 3 if n <= 800 else 1) for n in ns])
          for width in (100, 1000)}
for n, err in zip(ns[:5], errors[100][:5]):
    print(f"100 units, {n:4d} examples: error {err:.4f}")

# %%
# CORE: fit the line on both log axes, then predict the large run.
def fit_power_law(n, err):
    slope, intercept = np.polyfit(np.log(n), np.log(err), 1)
    return np.exp(intercept), -slope                  # a, b in err = a * n**(-b)

a, b = fit_power_law(ns[:5], errors[100][:5])
print(f"slope -{b:.2f}    prediction for 6,400 examples: {a * 6400 ** (-b):.4f}")

# %%
# PICTURE: the line on the five small runs.
draw_line(100, show_held_out=False)

# %% [markdown]
# **Before you run it:** you wrote down the prediction for 6,400 examples. Now the run is made. What comes out?

# %%
# CORE: the three held-out runs.
for n, err in zip(ns[5:], errors[100][5:]):
    pred = a * n ** (-b)
    print(f"{n:5d} examples: error {err:.4f}   predicted {pred:.4f}"
          f"   ratio {err / pred:.2f}")

# %%
# PICTURE: the held-out runs.
draw_line(100, show_held_out=True)

# %% [markdown]
# The real error is 1.59 times the prediction. From 1,600 to 6,400 examples the error almost stops falling.
#
# The 100 units are the limit now, not the data.
#
# **Before you run it:** does a model with 1,000 units follow its line to the end?

# %%
# CORE: the same check with 1,000 units.
a_w, b_w = fit_power_law(ns[:5], errors[1000][:5])
pred = a_w * 6400 ** (-b_w)
print(f"predicted {pred:.4f}   real {errors[1000][-1]:.4f}"
      f"   ratio {errors[1000][-1] / pred:.2f}")

# %%
# PICTURE: the wide model.
draw_line(1000, show_held_out=True)

# %% [markdown]
# It fails too, by a factor of 1.45. Its error still falls, but more slowly than the line says. So grow everything that can become the limit.
#
# How many small runs should you use? Try from 2 to 7, with 100 units.

# %%
# CORE: the prediction for 6,400, using the first m runs.
for m in range(2, 8):
    am, bm = fit_power_law(ns[:m], errors[100][:m])
    pred = am * 6400 ** (-bm)
    print(f"{m} runs: predicted {pred:.4f}, real {errors[100][-1]:.4f},"
          f" ratio {errors[100][-1] / pred:.2f}")

# %% [markdown]
# With 3 runs the prediction is almost exact. That is luck: with 4 runs it is wrong again. A good hit is no proof.
#
# If you suspect a floor, you can fit `a · n^(−b) + c`, but `c` will be uncertain. Better: hold out your largest run, write the prediction down, then train.
#
# **Before you read on:** a line fits runs from 1 to 8 million tokens very well. You plan 1 billion. What do you do next?
#
# Predict a run at 64 million, train it, and compare.
#
# **Bin:** power laws are seen again and again over a range. They are not promised beyond it.
#
# **Keep:** Every smooth curve looks straight over a short range. Predict your largest run before you train it, then look.

# %% [markdown]
# ## Recap: the page to keep
#
# | Surprise | What we saw | How far it reaches |
# |---|---|---|
# | Huge models do well | the test error peaks, then falls again | proved for simple models; a penalty removes the peak |
# | Late understanding | memorized early, solved much later | small clean tasks with weight decay |
# | Learning in a prompt | a trained layer makes one gradient step | one small layer on linear rules |
# | Lucky small networks | tickets last longer at 3% of the weights | at most sizes the control was as good |
# | Straight lines | the line misses by a factor of 1.59 | only inside the range you tested |
#
# Five things to take with you:
#
# 1. Ask of every claim: proved, seen often, or a story?
# 2. Counting weights is a poor guide to how a model does on new data.
# 3. "Not yet" is different from "never".
# 4. An experiment on a small task shows what a model can do, not what large models do.
# 5. Write your prediction down before the large run.
#
# Next: the practice notebook.
