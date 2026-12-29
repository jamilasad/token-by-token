# %% [markdown]
# # Week 10 · PyTorch fundamentals
#
# In week 8 you built an engine that finds gradients. In week 9 you built a network with NumPy. **PyTorch** is a library that does both jobs for you.
#
# This notebook needs PyTorch, and the first code cell prints its version, so you see it is there.
#
# You know what happens inside, so most lines will look familiar. The new danger is different. Many mistakes of this week are silent: no error message appears.
#
# **What we build**
#
# 1. Tensors and their three labels
# 2. A wrong shape that gives no error, and its repair
# 3. Seven short forms that join and reshape tensors
# 4. Autograd, checked by hand and against your week 9 formulas
# 5. A model as a module, and layers that the model cannot see
# 6. Raw scores, and a softmax applied twice
# 7. Five lines of training, and one forgotten line
# 8. A dataset and a data loader
# 9. A full training run on two spirals, with validation
# 10. Saving and loading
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
# | Blue | a value, and the data |
# | Orange | a weight |
# | Rose | a gradient, and a mistake |
# | Teal | a check, and the validation data |
# | Green | right, fixed |
#
# In pictures with two classes, class 0 is a blue circle and class 1 is an orange square.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Class and object (week 1):** a class is a plan, and an object is one thing made from the plan.
# - **Broadcasting (week 2):** NumPy stretches a small array so that it fits a larger one.
# - **Matrix product (week 3):** `A @ B` takes dot products of rows with columns.
# - **Neuron (week 7):** inputs times weights, added up, plus a number called the bias.
# - **ReLU (week 9):** turns negative numbers into 0 and keeps positive ones.
# - **Gradient descent (week 6):** take a small step against the slope, and repeat.
# - **Computational graph (week 8):** a record of the steps that made a number.
# - **Training loop (week 9):** forward, loss, backward, update.

# %%
# CORE: load the libraries, and show the version of PyTorch.
import os
import shutil
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

_ = torch.manual_seed(0)
print("PyTorch version:", torch.__version__)

# %% [markdown]
# **Notice:** you see a version number, so PyTorch is installed. This notebook was made with version 2.8 and runs on the processor, the **CPU**.
#
# Random numbers have a fixed **seed**. On another machine some results can still differ a little.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, RED, TEAL = "#2747D4", "#C77700", "#C62F45", "#0B8A94"
GREEN, GRAY, INK = "#17694A", "#8A92A6", "#333B55"
PALE_BLUE, PALE_ORANGE, PALE_RED = "#DCE2FA", "#F8E6C8", "#F8DDE1"
PALE_GREEN = "#D8EEE3"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _cell(ax, x, y, text, fc, ec, w=1.0, h=1.0, color=INK, size=10.5):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color,
            fontsize=size)


def _blank(ax, xlim, ylim, title):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off"); ax.set_title(title)


def draw_tensors(items):
    fig, axes = plt.subplots(1, len(items), figsize=(10.5, 3.0))
    for ax, (name, t) in zip(axes, items):
        grid = np.atleast_2d(t.cpu().numpy())
        rows, cols = grid.shape
        for i in range(rows):
            for j in range(cols):
                _cell(ax, j + (3 - cols) / 2, 1 - i, f"{grid[i, j]:g}",
                      PALE_BLUE, BLUE)
        labels = (f"shape  {tuple(t.shape)}\ndtype  {str(t.dtype)[6:]}\n"
                  f"device  {t.device}")
        ax.text(1.5, -0.35, labels, ha="center", va="top", family="monospace")
        _blank(ax, (-0.2, 3.2), (-2.1, 2.1), name)
    plt.show()


def draw_trap(pred, target):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    cases = [(axes[0], target, "target (4,): 16 differences (mistake)"),
             (axes[1], target.reshape(4, 1), "target (4, 1): 4 differences")]
    for ax, y, title in cases:
        diff = (pred - y).numpy()
        rows, cols = diff.shape
        for i in range(rows):
            _cell(ax, -1.4, 3 - i, f"{pred[i, 0]:g}", PALE_BLUE, BLUE)
            for j in range(cols):
                zero = diff[i, j] == 0
                _cell(ax, j, 3 - i, f"{diff[i, j]:g}",
                      PALE_GREEN if zero else PALE_RED, GREEN if zero else RED)
        for j in range(cols):
            _cell(ax, j, 4.4, f"{y.reshape(-1)[j]:g}", PALE_BLUE, BLUE)
        ax.text(-0.9, 4.9, "pred", ha="center", va="center", color=BLUE)
        ax.text(cols / 2, 5.8, "target", ha="center", color=BLUE)
        ax.text(1.3, -0.6, f"mean of the squares = {(diff ** 2).mean():g}",
                ha="center", color=INK)
        ax.set_aspect("equal")
        _blank(ax, (-2.0, 4.6), (-1.1, 6.4), title)
    plt.tight_layout(); plt.show()


def draw_graph(x, w, b, pred, loss):
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    w_grad, w = w.grad, w.detach()
    b_grad, b = b.grad, b.detach()

    def node(px, py, text, color, fc="white"):
        ax.text(px, py, text, ha="center", va="center", zorder=3, color=INK,
                bbox=dict(boxstyle="round,pad=0.5", fc=fc, ec=color, lw=2))

    def edge(p, q):
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.5,
                                              shrinkA=30, shrinkB=34))

    nx = lambda t: "[" + ", ".join(f"{v:g}" for v in t.tolist()) + "]"
    for p, q in [((0, 3), (2.4, 2)), ((0, 1), (2.4, 2)), ((2.4, 2), (4.4, 2)),
                 ((4.4, 2), (6.6, 2)), ((4.4, 0.3), (6.6, 2)), ((6.6, 2), (9, 2))]:
        edge(p, q)
    node(0, 3, f"w = {nx(w)}", ORANGE, PALE_ORANGE)
    node(0, 1, f"x = {nx(x)}", BLUE, PALE_BLUE)
    node(2.4, 2, f"w * x\n{nx(w * x)}", BLUE)
    node(4.4, 2, f"sum\n{(w * x).sum().item():g}", BLUE)
    node(4.4, 0.3, f"b = {b.item():g}", ORANGE, PALE_ORANGE)
    node(6.6, 2, f"pred\n{pred.item():g}", BLUE)
    node(9, 2, f"loss\n{loss.item():g}", BLUE)
    for px, py, t in [(0, 3.6, f"grad {nx(w_grad)}"), (4.4, -0.35, f"grad {b_grad:g}"),
                      (6.6, 2.8, f"slope {2 * (pred.item() - 1):g}"), (9, 2.8, "slope 1")]:
        ax.text(px, py, t, ha="center", color=RED, fontweight="bold")
    _blank(ax, (-1.2, 9.8), (-0.7, 4.0), "Values forward, gradients (rose) backward")
    plt.show()


def draw_module(model):
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = 0.0
    for name, p in model.named_parameters():
        grid = p.detach().numpy().reshape(p.shape[0], -1)
        rows, cols = grid.shape
        for i in range(rows):
            for j in range(cols):
                ax.add_patch(plt.Rectangle((x + j * 0.45, 8 - i), 0.45, 1,
                             facecolor=PALE_ORANGE, edgecolor=ORANGE))
        mid = x + cols * 0.45 / 2
        ax.text(mid, 9.4, f"{name}\n{tuple(p.shape)}\n{p.numel()} number" + "s" * (p.numel() > 1),
                ha="center", va="bottom", color=INK)
        x += cols * 0.45 + 2.1
    total = sum(p.numel() for p in model.parameters())
    _blank(ax, (-1, x - 1), (0, 12.6), f"What the model owns: {total} parameters")
    plt.show()


def draw_found(counts):
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    names = list(counts)
    bars = ax.barh(names, [counts[n] for n in names], color=[RED, GREEN], height=0.55)
    ax.bar_label(bars, labels=[f"{counts[n]} found" for n in names], padding=4)
    ax.invert_yaxis(); ax.set_xlim(0, 135)
    ax.set_xlabel("parameters that model.parameters() returns")
    ax.set_title("The same layers, stored in two ways")
    plt.tight_layout(); plt.show()


def draw_chances(once, twice):
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    for shift, p, color, name, hatch in [
            (-0.2, once, GREEN, "softmax once", None),
            (0.2, twice, RED, "softmax twice (mistake)", "//")]:
        bars = ax.bar(np.arange(3) + shift, p.tolist(), 0.38, color=color,
                      label=name, hatch=hatch, edgecolor="white")
        ax.bar_label(bars, fmt="%.3f", padding=2)
    ax.set_xticks([0, 1, 2], ["class 0 (right)", "class 1", "class 2"])
    ax.set_ylim(0, 1.05); ax.set_ylabel("chance"); ax.legend()
    ax.set_title("Scores 3, 1, 0")
    plt.show()


def draw_score_curve():
    first = torch.linspace(0, 10, 201)
    scores = torch.stack([first, torch.ones(201), torch.zeros(201)], dim=1)
    right = torch.zeros(201, dtype=torch.long)
    once = F.cross_entropy(scores, right, reduction="none")
    twice = F.cross_entropy(F.softmax(scores, dim=1), right, reduction="none")
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.plot(first, once, color=GREEN, lw=2.4, label="raw scores")
    ax.plot(first, twice, color=RED, lw=2.4, ls="--", label="softmax twice (mistake)")
    ax.axhline(twice.min().item(), color=GRAY, lw=1, ls=":")
    ax.set_xlabel("score of the right class (the others are 1 and 0)")
    ax.set_ylabel("loss"); ax.legend(); ax.set_title("One loss can reach 0, one cannot")
    plt.show()


def draw_points(X, Y, w, b):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    g = torch.tensor([-1.6, 1.6])
    ax.scatter(X[:, 0], Y[:, 0], color=BLUE, s=45, label="14 points", zorder=3)
    ax.plot(g, w * g + b, color=ORANGE, lw=2.5,
            label=f"start: w = {w:g}, b = {b:g}")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend()
    ax.set_title("The data and the line before training")
    plt.show()


def draw_line_runs(X, Y, good, bad):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for run, color, style, name in [(good, GREEN, "-", "all five lines"),
                                    (bad, RED, "--", "no zero_grad (mistake)")]:
        rounds = range(1, len(run["loss"]) + 1)
        axes[0].plot(rounds, run["loss"], color=color, ls=style, lw=2.2, label=name)
        g = torch.tensor([-1.6, 1.6])
        axes[1].plot(g, run["w"] * g + run["b"], color=color, ls=style, lw=2.2,
                     label=name)
    axes[1].scatter(X[:, 0], Y[:, 0], color=BLUE, s=35, zorder=3)
    axes[0].set_xlabel("round"); axes[0].set_ylabel("loss")
    axes[0].set_ylim(0, 11); axes[0].legend(loc="upper right", ncol=2, fontsize=9.5)
    axes[0].set_title("Loss in 40 rounds")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
    axes[1].set_ylim(-3.6, 4); axes[1].legend(loc="lower right")
    axes[1].set_title("The line after round 40")
    plt.tight_layout(); plt.show()


def draw_batches(epochs):
    fig, ax = plt.subplots(figsize=(10.5, 0.75 * len(epochs) + 0.9))
    cmap = plt.get_cmap("viridis")
    for line, (name, batches) in enumerate(epochs):
        y, x = -1.4 * line, 0.0
        ax.text(-0.3, y + 0.5, name, ha="right", va="center")
        for batch in batches:
            for i in batch:
                _cell(ax, x, y, str(i), cmap(i / 15), "white", 0.9, 1.0,
                      color="white" if i < 9 else "black")
                x += 0.9
            x += 0.6
    _blank(ax, (-6.2, 17.2), (-1.4 * len(epochs) + 1.2, 1.4),
           "Which rows go into which batch")
    plt.show()


def draw_spiral(X, t):
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    for c, mark, color in [(0, "o", BLUE), (1, "s", ORANGE)]:
        here = t[:, 0] == c
        ax.scatter(X[here, 0], X[here, 1], marker=mark, color=color, s=20,
                   edgecolor="white", lw=0.4, label=f"class {c}")
    ax.set_aspect("equal"); ax.set_xlabel("input x1"); ax.set_ylabel("input x2")
    ax.set_title("Training data: two spirals")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.show()


def draw_training(histories, model, data):
    from matplotlib.colors import ListedColormap
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (name, h) in zip(axes, histories.items()):
        ax.plot([a for a, _ in h], color=BLUE, lw=1.5, label="training")
        ax.plot([b for _, b in h], color=TEAL, lw=1.5, ls="--", label="validation")
        ax.set_title(name); ax.set_xlabel("epoch"); ax.set_ylim(0, 0.8)
        ax.legend()
    axes[0].set_ylabel("loss")
    g = torch.linspace(-2.4, 2.4, 160)
    gx, gy = torch.meshgrid(g, g, indexing="xy")
    with torch.no_grad():
        z = model(torch.stack([gx.ravel(), gy.ravel()], dim=1)).reshape(gx.shape)
    ax = axes[2]
    ax.contourf(gx, gy, z, levels=[-1e9, 0, 1e9],
                cmap=ListedColormap([PALE_BLUE, PALE_ORANGE]))
    for c, mark, color in [(0, "o", BLUE), (1, "s", ORANGE)]:
        here = data.t[:, 0] == c
        ax.scatter(data.x[here, 0], data.x[here, 1], marker=mark, color=color, s=14,
                   edgecolor="white", lw=0.3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Adam: validation points")
    plt.tight_layout(); plt.show()


def draw_zero_grad(good, bad):
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.plot(good, color=GREEN, lw=1.5, label="with zero_grad")
    ax.plot(bad, color=RED, lw=1.5, ls="--", label="without (mistake)")
    ax.axhline(np.log(2), ls=":", color=GRAY, label="guessing 50/50")
    ax.set_xlabel("training step"); ax.set_ylabel("loss of the batch")
    ax.set_ylim(0, min(max(bad) * 1.1, 8)); ax.legend()
    ax.set_title("The same spiral run, one line missing")
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Tensors: three labels
#
# **Why now:** NumPy arrays did the work so far. PyTorch has its own kind of array, the **tensor**. It can find gradients, and it can run on other chips.

# %%
# CORE: four ways to make a tensor.
a = torch.tensor([[1., 2., 3.], [4., 5., 6.]])   # from a list
z = torch.zeros(2, 3)                            # filled with 0
r = torch.randn(2, 3)                            # random, bell-curve distribution
k = torch.arange(6).reshape(2, 3)                # 0 to 5 as a 2 x 3 table
print(k)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `torch.tensor([...])` | Copies a list of numbers into a tensor. |
# | `torch.zeros(2, 3)` | Two rows and three columns of zeros. |
# | `torch.randn(2, 3)` | Random numbers, mostly near 0. |
# | `torch.arange(6).reshape(2, 3)` | The numbers 0 to 5, cut into two rows. |
#
# Every tensor has three labels. The **shape** says how many numbers stand along each direction. The **dtype** is the kind of number. The **device** is the chip that holds it.

# %%
# CORE: print the three labels.
print("a:", a.shape, a.dtype, a.device)
print("k:", k.shape, k.dtype, k.device)

# %% [markdown]
# **Notice:** decimals became `float32`, numbers with 32 bits. Whole numbers became `int64`. A **bit** is one 0 or 1.

# %%
# CORE: sums and a matrix product.
print("sum down the rows:     ", a.sum(dim=0))
print("sum along the columns: ", a.sum(dim=1))
print("matrix product a @ a.T:\n", a @ a.T)
print("a plus one row:\n", a + torch.tensor([10., 20., 30.]))

# %% [markdown]
# **Notice:** `dim` in PyTorch is what NumPy calls `axis`. In the last line, broadcasting adds the one row to both rows.
#
# Now take a vector `v` from NumPy. NumPy uses 64-bit decimals by default.

# %%
# CORE: a tensor from a NumPy array.
v = torch.from_numpy(np.array([1.0, 2.0, 3.0]))
print("v:", v.shape, v.dtype, v.device)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tensors([("a", a), ("v, from NumPy", v), ("k", k)])

# %% [markdown]
# The shapes of `a` and `v` fit: 3 columns and 3 numbers. Guess what `a @ v` does before you run it.

# %%
# CORE: the shapes fit, but the dtypes do not.
try:
    a @ v
except RuntimeError as err:
    print("RuntimeError:", err)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `try:` | Runs the lines below it. |
# | `except RuntimeError as err:` | If they stop with this error, keep the message in `err`. |
#
# **Notice:** `Float` means 32 bits and `Double` means 64 bits. The repair changes one label.

# %%
# CORE: .float() makes a 32-bit copy.
print("after .float():", a @ v.float())

# %% [markdown]
# Class labels are different. A label such as "class 0" is a whole number, and PyTorch wants `int64`, also called `Long`. Here `CrossEntropyLoss` is a loss for classes. Section 6 explains it.

# %%
# CORE: class labels as decimals.
scores = torch.tensor([[3., 1., 0.], [0., 2., 1.]])
labels = torch.tensor([0., 1.])                  # decimals: the wrong kind
try:
    nn.CrossEntropyLoss()(scores, labels)
except RuntimeError as err:
    print("RuntimeError:", err)
print("with whole numbers:", nn.CrossEntropyLoss()(scores, labels.long()).item())

# %% [markdown]
# The dtype also decides how much memory a tensor needs. One `float32` number takes 4 **bytes**. A byte is 8 bits.

# %%
# CORE: the bytes of one tensor.
big = torch.zeros(32, 128, 512)
print("numbers:", big.numel())
print("bytes for one number:", big.element_size())
print("bytes in total:", big.numel() * big.element_size())

# %% [markdown]
# **Notice:** about 8 million bytes for one tensor of this shape.
#
# A **GPU** is a chip that does many small sums at the same time. `cuda` is the name for an NVIDIA GPU, and `mps` for the GPU of a newer Mac.
#
# The next line makes two one-line decisions (week 1), one inside the other: `cuda` if there is one, else `mps` if there is one, else `cpu`.

# %%
# CORE: choose a device.
device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")
print("fastest device on this machine:", device)
x = torch.ones(3).to("cpu")                      # .to(device) would move it
print(x.device)

# %% [markdown]
# **Notice:** your machine can print `cpu`, `cuda` or `mps`. This notebook stays on the CPU, which is enough for small models.
#
# Two tensors in one operation must be on the same device. If one is on a GPU and one on the CPU, you get an error. The message often begins with `Expected all tensors to be on the same device`, but its words differ between machines. The cure is `.to(device)`.
#
# When something fails, print shape, dtype and device first.
#
# ## 2. A wrong shape that fits
#
# **Why now:** a wrong dtype gave an error. The dangerous case is a wrong shape that fits by accident.
#
# Four predictions and four targets are both 1, 2, 3, 4. The model is perfect. Guess the **mean squared error**: the mean of the squared differences.

# %%
# CORE: a perfect prediction, with one dimension missing in the target.
y = torch.tensor([1., 2., 3., 4.])               # mistake: shape (4,)
pred = y.clone().reshape(4, 1)                   # shape (4, 1), a column
diff = pred - y
print("pred", tuple(pred.shape), " y", tuple(y.shape), " difference", tuple(diff.shape))
print(diff)
print("loss:", (diff ** 2).mean().item())

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `y.clone()` | A copy of `y`. |
# | `.reshape(4, 1)` | Four rows and one column. |
# | `pred - y` | Broadcasting stretches both to 4 rows and 4 columns. |
#
# **Notice:** the perfect model gets the loss 2.5. No error message appeared. Every prediction was compared with every target. Now the repair.

# %%
# CORE: the fix. Give the target the same shape.
fixed = pred - y.reshape(4, 1)                   # fixed
print("difference", tuple(fixed.shape), "  loss:", (fixed ** 2).mean().item())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_trap(pred, y)

# %% [markdown]
# **Notice:** only the diagonal of the large table is 0. Compare `pred.shape` with `y.shape` once before you train.
#
# Your turn: the third prediction is wrong by 2. What is the loss then?

# %%
# CORE: one prediction is off by 2.
off = torch.tensor([[1.], [2.], [5.], [4.]])
print("loss:", nn.MSELoss()(off, y.reshape(4, 1)).item())

# %% [markdown]
# **Notice:** `nn.MSELoss()` is PyTorch's mean squared error. The one error of 2 gives 4, and 4 divided by 4 is 1.
#
# ## 3. Join and reshape
#
# **Why now:** you can check whether two shapes fit. Often you must also change them. Seven short forms do nearly all of this work in the later weeks.
#
# First, join two tables. `torch.cat` puts them end to end. `torch.stack` puts them on a new axis.

# %%
# CORE: two tables, joined in two ways.
top = torch.tensor([[1, 2], [3, 4]])             # shape (2, 2)
bottom = torch.tensor([[5, 6], [7, 8]])          # shape (2, 2)
print(torch.cat([top, bottom]))
print("cat:  ", tuple(torch.cat([top, bottom]).shape))
print("stack:", tuple(torch.stack([top, bottom]).shape))

# %% [markdown]
# **Notice:** `cat` gives one longer table with 4 rows. `stack` keeps two tables, one behind the other. So there is one more axis.
#
# Next, the same numbers in another shape. A −1 means: work out this size for me.

# %%
# CORE: 24 numbers in four shapes.
block = torch.arange(24).reshape(2, 3, 4)
print("view(2, 12):   ", tuple(block.view(2, 12).shape))
print("reshape(-1, 4):", tuple(block.reshape(-1, 4).shape))
print("flatten(0, 1): ", tuple(block.flatten(0, 1).shape))
print("reshape(-1):   ", tuple(block.reshape(-1).shape))

# %% [markdown]
# **Notice:** 24 numbers with 4 in each row need 6 rows, so the −1 becomes 6. `flatten(0, 1)` joins the first two axes and gives the same shape.
#
# Now take one number from each row. Row 0 gives the number at position `right[0]`, row 1 at `right[1]`, and so on.

# %%
# CORE: one number from each row, then back to Python and NumPy.
table = torch.tensor([[0.7, 0.2, 0.1],
                      [0.1, 0.8, 0.1],
                      [0.3, 0.3, 0.4]])
right = torch.tensor([0, 1, 2])
picked = table[torch.arange(3), right]
print("picked:", picked)
print("as a list: ", right.tolist())
print("as an array:", right.numpy())

# %% [markdown]
# | Form | What it does |
# |---|---|
# | `torch.cat([a, b])` | Puts tables end to end: (2, 2) and (2, 2) give (4, 2). |
# | `torch.stack([a, b])` | Puts them on a new axis: (2, 2) and (2, 2) give (2, 2, 2). |
# | `x.view(2, 12)` | The same numbers in a new shape, like `reshape`. |
# | `x.reshape(-1, 4)` | Works out the first size: (2, 3, 4) gives (6, 4). |
# | `x.flatten(0, 1)` | Joins the axes 0 and 1: (2, 3, 4) gives (6, 4). |
# | `p[torch.arange(3), y]` | One item from each row. |
# | `x.tolist()`, `x.numpy()` | Back to a Python list, back to a NumPy array. |
#
# These forms meet in one line that trains every language model from week 16 on. Take 2 texts with 3 places each, and 4 scores for each place. The loss wants one row of scores for each answer. Section 6 explains this loss.

# %%
# CORE: the loss line of the language models.
# The dot in 24. makes decimals.
scores = torch.arange(24.).reshape(2, 3, 4) / 10    # 2 texts, 3 places, 4 scores
answers = torch.tensor([[0, 1, 2], [3, 0, 1]])      # the right answer at each place
flat_scores, flat_answers = scores.reshape(-1, 4), answers.reshape(-1)
print(tuple(flat_scores.shape), tuple(flat_answers.shape))
print("one loss for all 6 places:", nn.CrossEntropyLoss()(flat_scores, flat_answers).item())

# %% [markdown]
# **Notice:** 6 rows of scores meet 6 answers.
#
# **Keep this:** `cat` makes a tensor longer, `stack` adds an axis, and −1 means "work out this size for me".
#
# ## 4. Autograd: gradients for free
#
# **Why now:** in week 9 you wrote the backward pass by hand. For each new network you would have to write it again.
#
# **Autograd** is the part of PyTorch that does it. It records every step, like your engine of week 8. A tensor with `requires_grad=True` asks for a gradient.

# %%
# CORE: the leaves of the graph, the tensors that you make yourself.
x = torch.tensor([2.0, 3.0])                        # data: no gradient needed
w = torch.tensor([1.5, -0.5], requires_grad=True)   # to be learned
b = torch.tensor(1.0, requires_grad=True)

# %%
# CORE: the forward pass. The target is 1.
pred = (w * x).sum() + b
loss = (pred - 1.0) ** 2
print("prediction:", pred.item(), "  loss:", loss.item())
print("the loss remembers its last step:", type(loss.grad_fn).__name__)

# %% [markdown]
# **Notice:** `grad_fn` is the record of the step that made a tensor. `item()` turns a tensor with one number into a plain Python number.
#
# Guess `w.grad` before you run the next cell.

# %%
# CORE: one call walks the graph in reverse.
loss.backward()
print("w.grad =", w.grad, "  b.grad =", b.grad)
print("w itself:", w.detach())

# %% [markdown]
# By hand: the error is 2.5 − 1 = 1.5, so the slope of the loss for `pred` is 3. Each weight gets 3 times its input: 6 and 9. The bias gets 3.
#
# **Notice:** `w` did not change. `backward()` fills `.grad` and changes no weight. `detach()` shows the numbers without the record.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_graph(x, w, b, pred, loss)

# %% [markdown]
# Now run the forward pass and the backward pass a second time, without clearing anything. Guess `w.grad`.

# %%
# CORE: a second backward pass.
loss = ((w * x).sum() + b - 1.0) ** 2            # a new forward pass, a new graph
loss.backward()
print("after a second backward:", w.grad, b.grad)

# %% [markdown]
# **Notice:** the new slopes were **added** to the old ones. This is called to **accumulate**.

# %%
# CORE: clear first, then run again.
w.grad = None                                    # empty the box
b.grad = None
((w * x).sum() + b - 1.0).pow(2).backward()
print("cleared first:", w.grad, b.grad)

# %% [markdown]
# During training, `optimizer.zero_grad()` empties the boxes of all weights at once. You meet it in section 7.
#
# Sometimes you only want a prediction. Inside `torch.no_grad()` PyTorch records nothing. The word `with` opens a block, and it closes the block by itself at the end.

# %%
# CORE: no recording inside no_grad.
with torch.no_grad():
    p = (w * x).sum() + b
print("requires_grad:", p.requires_grad, "  grad_fn:", p.grad_fn)

# %% [markdown]
# Which first weight makes all gradients 0? The prediction must then be exactly 1.

# %%
# CORE: the first weight is 0.75.
w0 = torch.tensor([0.75, -0.5], requires_grad=True)
b.grad = None
((w0 * x).sum() + b - 1.0).pow(2).backward()
print("prediction:", ((w0 * x).sum() + b).item())
print("gradients:", w0.grad, b.grad)

# %% [markdown]
# ### Your week 9 formulas against PyTorch
#
# Take a network with one hidden ReLU layer, 16 examples and 3 inputs. First the backward pass by hand, as in week 9.

# %%
# CORE: random data and weights, in NumPy.
rng = np.random.default_rng(0)
X_np, T_np = rng.normal(size=(16, 3)), rng.normal(size=(16, 1))
W1, b1 = rng.normal(size=(3, 5)), rng.normal(size=5)
W2, b2 = rng.normal(size=(5, 1)), rng.normal(size=1)

# %%
# CORE: forward and backward by hand.
Z = X_np @ W1 + b1
A = np.maximum(0, Z)
Y_np = A @ W2 + b2
dY = 2 * (Y_np - T_np) / len(X_np)
dZ = (dY @ W2.T) * (Z > 0)
hand = {"W1": X_np.T @ dZ, "b1": dZ.sum(0), "W2": A.T @ dY, "b2": dY.sum(0)}

# %%
# CORE: the same forward pass, with tensors that record.
start = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
P = {n: torch.tensor(val, requires_grad=True) for n, val in start.items()}
Xt, Tt = torch.tensor(X_np), torch.tensor(T_np)
hidden = torch.relu(Xt @ P["W1"] + P["b1"])
loss = ((hidden @ P["W2"] + P["b2"] - Tt) ** 2).mean()
loss.backward()

# %%
# CORE: compare the two, gradient by gradient.
for n in P:
    gap = np.abs(P[n].grad.numpy() - hand[n]).max()
    print(f"{n}: shape {str(tuple(P[n].shape)):8s} largest difference {gap:.1e}")

# %% [markdown]
# **Notice:** the differences are zero or tiny rounding errors. From now on you write only the forward pass.
#
# ## 5. A model is a module
#
# **Why now:** four loose weight arrays were fine for two layers. A model with a hundred layers needs order.
#
# A **module** is a class that holds layers and their numbers. The numbers that training changes are the **parameters**.

# %%
# CORE: the network of the lesson page. This cell is one definition.
class MLP(nn.Module):
    def __init__(self, d_in, hidden, d_out):
        super().__init__()                       # must come first
        self.fc1 = nn.Linear(d_in, hidden)       # weights and bias, made for you
        self.fc2 = nn.Linear(hidden, d_out)

    def forward(self, x):                        # x: (batch, d_in)
        return self.fc2(torch.relu(self.fc1(x)))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `class MLP(nn.Module):` | Our class gets all the abilities of a PyTorch module. |
# | `super().__init__()` | Sets up these abilities. Without it, the next line fails. |
# | `nn.Linear(d_in, hidden)` | A layer: inputs times weights, plus a bias. |
# | `def forward(self, x):` | Says how an input becomes an output. |
# | `torch.relu(...)` | Turns negative numbers into 0. |

# %%
# CORE: make the model and use it.
torch.manual_seed(0)
model = MLP(2, 8, 1)
out = model(torch.randn(32, 2))                  # call the model, not model.forward
print(model)
print("output shape:", out.shape)

# %%
# CORE: every parameter with its shape and its count.
for name, p in model.named_parameters():
    print(f"{name:11s} {str(tuple(p.shape)):8s} {p.numel()}")
print("total:", sum(p.numel() for p in model.parameters()))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_module(model)

# %% [markdown]
# **Notice:** `fc1.weight` has the shape (8, 2): outputs first. A linear layer from n to m has n × m weights and m biases.
#
# So the layer computes `x @ weight.T + bias`. Here `.T` swaps rows and columns.

# %%
# CORE: check what the layer computes.
x = torch.randn(4, 2)
by_hand = x @ model.fc1.weight.T + model.fc1.bias
print("same result:", torch.allclose(model.fc1(x), by_hand))

# %% [markdown]
# Guess the count with 16 hidden units in place of 8. Twice 33 would be 66.

# %%
# CORE: double the hidden units.
print("parameters:", sum(p.numel() for p in MLP(2, 16, 1).parameters()))

# %% [markdown]
# **Notice:** 65, not 66. The first layer has 48 and the second has 17.
#
# When the layers follow one another, there is a shorter way. `nn.Sequential` runs them in the order in which they stand.

# %%
# CORE: the same kind of network, without a class.
short = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
print("output shape:", tuple(short(torch.ones(5, 2)).shape))
print("parameters:", sum(p.numel() for p in short.parameters()))

# %% [markdown]
# **Notice:** 33 parameters, the same count as `MLP(2, 8, 1)`. `nn.ReLU()` is the ReLU as a layer, and it has no parameters.
#
# ### A mistake: layers in a plain list
#
# The next model has three layers. Two of them are stored together. The argument `wrap` decides how.

# %%
# CORE: a deeper model. `wrap` decides how two layers are stored.
class Deep(nn.Module):
    def __init__(self, wrap):
        super().__init__()
        self.fc1 = nn.Linear(2, 8)
        self.rest = wrap([nn.Linear(8, 8), nn.Linear(8, 1)])

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        return self.rest[1](torch.relu(self.rest[0](h)))

# %% [markdown]
# `list` gives a plain Python list. The three layers have 24, 72 and 9 numbers, so 105 in total. Guess how many PyTorch finds.

# %%
# CORE: the model with the plain list.
torch.manual_seed(0)
broken = Deep(list)                              # mistake: a plain list
print("output shape:", broken(torch.randn(4, 2)).shape)
print("found:", sum(p.numel() for p in broken.parameters()))

# %% [markdown]
# **Notice:** the forward pass works, but only 24 of 105 numbers are found. The optimizer of section 7 gets only what `parameters()` returns. Let us train and watch one hidden weight.

# %%
# CORE: 50 training steps with the broken model.
data, goal = torch.randn(32, 2), torch.randn(32, 1)
before = broken.rest[0].weight.detach().clone()
opt = torch.optim.SGD(broken.parameters(), lr=0.1)
for step in range(50):
    opt.zero_grad()
    nn.MSELoss()(broken(data), goal).backward()
    opt.step()
print("hidden layer still has its start values:",
      torch.equal(before, broken.rest[0].weight))

# %% [markdown]
# **Notice:** that layer learned nothing, and there was no error message. The repair is `nn.ModuleList`, a list that the module can see.

# %%
# CORE: the fix. Only the argument changes.
works = Deep(nn.ModuleList)                      # fixed
print("found:", sum(p.numel() for p in works.parameters()))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_found({"plain list": 24, "nn.ModuleList": 105})

# %% [markdown]
# PyTorch stops you in one case only: when every layer is hidden.

# %%
# CORE: all three layers in a plain list.
class AllHidden(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]

print("found:", len(list(AllHidden().parameters())))
try:
    torch.optim.SGD(AllHidden().parameters(), lr=0.1)
except ValueError as err:
    print("ValueError:", err)

# %% [markdown]
# ## 6. Scores in, not chances
#
# **Why now:** the model gives numbers out. The loss must know what kind of numbers it gets.
#
# | Task | Loss | What it expects |
# |---|---|---|
# | predict a number | `nn.MSELoss` | predictions and targets of the same shape |
# | one of two classes | `nn.BCEWithLogitsLoss` | one raw score each, targets 0. or 1. |
# | one of many classes | `nn.CrossEntropyLoss` | one raw score for each class, `int64` labels |
#
# Raw scores are called **logits**. They can be any number. The **softmax** (week 5) turns a row of scores into chances that add up to 1.
#
# `CrossEntropyLoss` applies the softmax itself. Then it takes minus the logarithm of the chance of the right class.

# %%
# CORE: three classes. The right one is the first, class 0.
loss_of = nn.CrossEntropyLoss()
right = torch.tensor([0])
s = torch.tensor([[3., 1., 0.]])                 # one example, three scores
chances = F.softmax(s, dim=1)
print("chances:", chances)
print(f"minus log of the first: {-torch.log(chances[0, 0]):.3f}")
print(f"the loss:               {loss_of(s, right):.3f}")

# %% [markdown]
# **Notice:** the two numbers agree, 0.170. To look at chances, apply softmax to the scores, only for printing.

# %%
# CORE: a surer model has a loss closer to 0.
for first in [3.0, 5.0, 5.5, 6.0]:
    s2 = torch.tensor([[first, 1., 0.]])
    print(f"first score {first}: loss {loss_of(s2, right):.3f}")

# %% [markdown]
# ### A mistake: softmax twice
#
# Suppose the model ends with a softmax. The loss then applies a second one. Guess the chances after both.

# %%
# CORE: one line more: the model hands out chances.
p = F.softmax(s, dim=1)                          # mistake: softmax in the model
second = F.softmax(p, dim=1)                     # the loss does it again
print("model's chances:", p)
print("after the loss's softmax:", second)
print(f"loss: {loss_of(p, right):.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_chances(p[0], second[0])

# %% [markdown]
# **Notice:** the loss is 0.658 and not 0.170. Now let the model become perfect: chance 1 for the right class. Guess the lowest loss.

# %%
# CORE: the best the broken model can ever do.
perfect = torch.tensor([[1., 0., 0.]])
print("chances seen by the loss:", F.softmax(perfect, dim=1))
print(f"lowest possible loss: {loss_of(perfect, right):.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_score_curve()

# %% [markdown]
# **Notice:** the loss with two softmaxes never gets below 0.551. The gradient is smaller too.

# %%
# CORE: the gradient for the three scores, without and with the extra softmax.
for name, extra in [("raw scores   ", False), ("softmax twice", True)]:
    t = torch.tensor([[3., 1., 0.]], requires_grad=True)
    out = F.softmax(t, dim=1) if extra else t
    loss_of(out, right).backward()
    print(name, t.grad)

# %% [markdown]
# Finally we train the three scores themselves. Both start at 0, 0, 0 and take 20 steps of size 0.5.

# %%
# CORE: 20 steps of gradient descent on the scores.
def train_scores(extra, steps=20, lr=0.5):
    t = torch.zeros(1, 3, requires_grad=True)
    for step in range(steps + 1):
        loss = loss_of(F.softmax(t, dim=1) if extra else t, right)
        if step < steps:
            g, = torch.autograd.grad(loss, t)
            t = (t - lr * g).detach().requires_grad_()
    return loss.item()

# %%
# CORE: compare the two runs.
print(f"raw scores,    loss after 20 steps: {train_scores(False):.3f}")
print(f"softmax twice, loss after 20 steps: {train_scores(True):.3f}")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `torch.autograd.grad(loss, t)` | Returns the gradient of `loss` for `t`. |
# | `.detach().requires_grad_()` | A fresh leaf with the new scores. |
#
# **Notice:** the broken run still learns, only worse. The fix is in the model: `forward` returns the raw scores, with no softmax.
#
# ## 7. Five lines, round after round
#
# **Why now:** tensors, gradients, a module and a loss are ready. Now one more part moves the weights.
#
# An **optimizer** is the object that changes the parameters using their gradients. **SGD** is plain gradient descent (week 6). **Adam** (week 6) sizes each step by itself.
#
# The task: fit a line `w * x + b` to 14 points.

# %%
# CORE: the 14 points of the lesson page, as columns of shape (14, 1).
X = torch.tensor([-1.40, -1.18, -0.97, -0.75, -0.54, -0.32, -0.11,
                  0.11, 0.32, 0.54, 0.75, 0.97, 1.18, 1.40]).reshape(14, 1)
Y = torch.tensor([-1.84, -1.31, -1.07, -0.50, 0.08, 0.41, 0.57,
                  1.28, 1.38, 1.99, 1.68, 2.28, 2.06, 2.62]).reshape(14, 1)
print(X.shape, Y.shape)

# %% [markdown]
# The line is one linear layer with 1 input and 1 output. We set its start values by hand.

# %%
# CORE: a line that starts at w = -1.2 and b = -0.8.
def new_line():
    line = nn.Linear(1, 1)
    with torch.no_grad():
        line.weight.fill_(-1.2)                  # fill_ overwrites the number
        line.bias.fill_(-0.8)
    return line

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_points(X, Y, -1.2, -0.8)

# %%
# CORE: the model, the optimizer and the loss.
line = new_line()
optimizer = torch.optim.SGD(line.parameters(), lr=0.15)
loss_fn = nn.MSELoss()

# %% [markdown]
# Here is round 1. Guess which of the five lines changes the weights.
#
# In later weeks, and in other programs, you will see several short steps on one line, with a semicolon `;` between them. It means the same as one step on each line.

# %%
# CORE: the five lines, once.
optimizer.zero_grad()                            # 1. clear the old gradients
pred = line(X)                                   # 2. forward
loss = loss_fn(pred, Y)                          # 3. loss
loss.backward()                                  # 4. backward: fill .grad
print(f"loss {loss.item():.2f}")
print(f"w.grad {line.weight.grad.item():.2f}  b.grad {line.bias.grad.item():.2f}")
print(f"before step: w {line.weight.item():.2f}  b {line.bias.item():.2f}")
optimizer.step()                                 # 5. update: use .grad
print(f"after step:  w {line.weight.item():.2f}  b {line.bias.item():.2f}")

# %% [markdown]
# **Notice:** only `optimizer.step()` moves the weights. It computes −1.2 + 0.15 × 4.16 for `w`.
#
# Now many rounds. The function keeps the loss and the slope of `w` of every round.

# %%
# CORE: the same five lines in a loop. clear=False leaves out line 1.
def run_line(clear=True, rounds=40):
    line, hist = new_line(), {"loss": [], "slope": []}
    opt = torch.optim.SGD(line.parameters(), lr=0.15)
    for i in range(rounds):
        if clear:
            opt.zero_grad()
        loss = loss_fn(line(X), Y)
        loss.backward()
        hist["slope"].append(line.weight.grad.item())
        opt.step()
        hist["loss"].append(loss.item())
    hist["w"], hist["b"] = line.weight.item(), line.bias.item()
    return hist

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `hist = {...}` | Two empty lists, for the losses and the slopes. |
# | `if clear:` | Line 1 runs only when `clear` is True. |
# | `hist["slope"].append(...)` | Saves the slope of `w` before the step. |
# | `hist["w"], hist["b"] = ...` | Saves the final line. |

# %%
# CORE: all five lines.
good = run_line(clear=True)
print("loss, rounds 1 to 4:", [round(v, 2) for v in good["loss"][:4]])
print(f"loss in round 16:    {good['loss'][15]:.2f}")
print(f"after round 40:      w = {good['w']:.2f}, b = {good['b']:.2f},"
      f" loss = {good['loss'][-1]:.3f}")

# %% [markdown]
# **Notice:** the loss falls in each of the first four rounds. After 40 rounds it is 0.075.
#
# ### A mistake: zero_grad is forgotten
#
# Take line 1 away. In round 1 the slope of `w` is −4.16. In round 2 the new slope alone is −3.23. Guess what stands in `.grad` after round 2.

# %%
# CORE: the same loop without line 1.
bad = run_line(clear=False)                      # mistake: nothing is cleared
print("slope of w, round 2, cleared:    ", round(good["slope"][1], 2))
print("slope of w, round 2, not cleared:", round(bad["slope"][1], 2))
print("loss, rounds 1 to 8:", [round(v, 2) for v in bad["loss"][:8]])

# %% [markdown]
# **Notice:** the box holds both slopes together, −7.39. Round 3 looks like progress: 0.96 against 2.68. Then the line runs past the points, and the loss goes up and down.
#
# There is no error message. The only sign is a loss that does not settle. The fix is line 1, `optimizer.zero_grad()`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_line_runs(X, Y, good, bad)

# %% [markdown]
# ## 8. Data: Dataset and DataLoader
#
# **Why now:** the loop wants small groups of examples, the **batches**. Somebody must cut the data and mix it.
#
# A **dataset** knows how many examples it has, and it gives one example by its number. A **data loader** mixes the examples and cuts them into batches. One pass over all examples is an **epoch**.

# %%
# CORE: 16 rows of x and x squared. This cell is one definition.
class SquaresDataset(Dataset):
    def __init__(self, n):
        self.x = torch.linspace(-1, 1, n).unsqueeze(1)     # (n, 1)
        self.y = self.x ** 2

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]                        # one example

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `torch.linspace(-1, 1, n)` | `n` evenly spaced numbers from −1 to 1. |
# | `.unsqueeze(1)` | Adds a dimension: shape (n,) becomes (n, 1). |
# | `__len__` | Answers `len(data)`. |
# | `__getitem__` | Answers `data[i]`. |

# %%
# CORE: ask the dataset.
data = SquaresDataset(16)
print("len:", len(data))
print("data[3]:", data[3])

# %%
# CORE: a loader makes batches of 5.
g = torch.Generator().manual_seed(0)             # a seed for the mixing
loader = DataLoader(data, batch_size=5, shuffle=True, generator=g)
print("batches per epoch:", len(loader))
for x, y in loader:
    print(tuple(x.shape), tuple(y.shape))

# %% [markdown]
# **Notice:** three full batches and one with a single row. Each batch is stacked into one tensor.
#
# To see which rows go where, we load the row numbers 0 to 15.

# %%
# CORE: the row numbers of three epochs.
def row_batches(shuffle, drop_last=False, epochs=3):
    g = torch.Generator().manual_seed(0)
    rows = DataLoader(torch.arange(16), batch_size=5, shuffle=shuffle,
                      drop_last=drop_last, generator=g)
    return [[b.tolist() for b in rows] for _ in range(epochs)]

mixed, plain = row_batches(shuffle=True), row_batches(shuffle=False)
for name, result in [("shuffle", mixed), ("no shuffle", plain)]:
    for e, batches in enumerate(result):
        print(f"{name:10s} epoch {e + 1}: {batches}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_batches([(f"shuffle, epoch {e + 1}", mixed[e]) for e in range(3)]
             + [(f"no shuffle, epoch {e + 1}", plain[e]) for e in range(2)])

# %% [markdown]
# **Notice:** with shuffling, each epoch has a new order, and every row still comes once. Without it, the batches are the same every time.
#
# PyTorch has its own random numbers, so this order differs from the order on the lesson page.
#
# Why mix? Suppose the data is sorted by class.

# %%
# CORE: sorted labels, without and with shuffling.
sorted_labels = torch.tensor([0] * 8 + [1] * 8)
print([b.tolist() for b in DataLoader(sorted_labels, batch_size=4)])
g = torch.Generator().manual_seed(1)
mix = DataLoader(sorted_labels, batch_size=4, shuffle=True, generator=g)
print([b.tolist() for b in mix])

# %% [markdown]
# **Notice:** without mixing, each batch holds a single class. Then each step pulls the model toward that class alone.

# %%
# CORE: drop_last leaves out the last partial batch.
dropped = row_batches(shuffle=True, drop_last=True, epochs=1)[0]
print(dropped)
print("batches:", len(dropped))

# %% [markdown]
# Your turn: how many updates does one epoch of 100 examples in batches of 30 give?

# %%
# CORE: count the batches.
print([len(b) for b in DataLoader(torch.arange(100), batch_size=30)])

# %% [markdown]
# **Notice:** 4 batches, so 4 updates.
#
# ### The spiral of week 9
#
# The function `make_spiral` comes from week 9. It gives 300 points in two classes.

# %%
# CORE: the two spirals of week 9, in NumPy.
def make_spiral(n=300, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) % 2                        # classes 0, 1, 0, 1, ...
    u = rng.uniform(0.05, 1, size=n)            # how far along the spiral
    angle = u * 2.6 * np.pi + t * np.pi
    X = np.c_[u * np.cos(angle), u * np.sin(angle)] * 2
    X = X + rng.normal(size=(n, 2)) * 0.05      # a little noise
    return X, t[:, None].astype(float)

# %%
# CORE: a dataset around it. This cell is one definition.
class SpiralDataset(Dataset):
    def __init__(self, n, seed):
        points, labels = make_spiral(n, seed)
        self.x = torch.from_numpy(points).float()         # float64 to float32
        self.t = torch.from_numpy(labels).float()         # (n, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.t[i]

# %% [markdown]
# We make 300 points for training and 200 others for **validation**. The model never trains on the validation points.

# %%
# CORE: the two sets and one example.
train_set, val_set = SpiralDataset(300, seed=0), SpiralDataset(200, seed=1)
print("examples:", len(train_set), len(val_set))
print("one example:", train_set[0])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_spiral(train_set.x, train_set.t)

# %%
# CORE: the two loaders.
train_loader = DataLoader(train_set, batch_size=64, shuffle=True,
                          generator=torch.Generator().manual_seed(0))
val_loader = DataLoader(val_set, batch_size=64)
print("batches per epoch:", len(train_loader))
print("batch sizes:", [len(x) for x, t in train_loader])

# %% [markdown]
# **Notice:** 300 rows give four batches of 64 and one of 44.
#
# ## 9. The whole loop, with validation
#
# **Why now:** all parts are there. Train a real network and measure it on points it has not seen.
#
# This network has the shape of the week 9 spiral network: two hidden layers with 24 units.

# %%
# CORE: the network. This cell is one definition.
class SpiralNet(nn.Module):
    def __init__(self, hidden=24):
        super().__init__()
        self.fc1 = nn.Linear(2, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.fc3(h)                       # raw scores, no sigmoid

# %% [markdown]
# `fc1` and `fc2` are followed by ReLU. `fc3` gives one raw score for each point. A score above 0 means class 1.

# %%
# CORE: count the parameters of each layer.
for name, p in SpiralNet().named_parameters():
    print(f"{name:11s} {str(tuple(p.shape)):10s} {p.numel()}")
print("total:", sum(p.numel() for p in SpiralNet().parameters()))

# %% [markdown]
# **Notice:** 72, then 600, then 25 numbers.
#
# ### Two switches for measuring
#
# | Switch | What it changes | What it does not change |
# |---|---|---|
# | `model.eval()` | how some layers behave | gradients are still recorded |
# | `torch.no_grad()` | nothing is recorded | how the layers behave |
#
# One layer that behaves differently is **dropout**. During training it sets random values to 0. In evaluation mode it lets everything pass.

# %%
# CORE: dropout before and after eval().
torch.manual_seed(0)
drop = nn.Dropout(0.5)                           # drop about half
ones = torch.ones(8)
print("training mode:  ", drop(ones))
drop.eval()
print("evaluation mode:", drop(ones))

# %% [markdown]
# **Notice:** in training mode the values that stay are doubled. Guess whether `eval()` also stops gradients.

# %%
# CORE: eval() alone, then backward().
m = SpiralNet()
m.eval()
m(train_set.x[:8]).sum().backward()
print("gradients after eval():", m.fc1.weight.grad is not None)
with torch.no_grad():
    print("recording inside no_grad:", m(train_set.x[:8]).requires_grad)

# %% [markdown]
# **Notice:** `eval()` does not turn gradients off. For a measurement, use both switches.
#
# You will also see `@torch.no_grad()` in the line above a `def`. It switches the recording off for the whole function. This `@` is not the matrix product.
#
# For one raw score per point, the loss is `BCEWithLogitsLoss`, binary cross-entropy from scores.

# %%
# CORE: measure loss and accuracy. This cell is one definition.
loss_fn = nn.BCEWithLogitsLoss()

def evaluate(model, loader):
    model.eval()
    total, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, t in loader:
            z = model(x)
            total += loss_fn(z, t).item() * len(x)     # undo the mean of the batch
            correct += ((z > 0) == (t > 0.5)).sum().item()
            n += len(x)
    model.train()                                      # switch back
    return total / n, correct / n

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `model.eval()`, `model.train()` | Evaluation mode, and back to training mode. |
# | `total += ... * len(x)` | Adds the losses, so a small last batch counts fairly. |
# | `(z > 0) == (t > 0.5)` | True where the side of the score matches the class. |
# | `return total / n, correct / n` | Mean loss and **accuracy**, the share of right points. |

# %%
# CORE: the training loop. This cell is one definition.
def train(model, optimizer, epochs):
    history = []
    for epoch in range(epochs):
        for x, t in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), t)
            loss.backward()
            optimizer.step()
        history.append((evaluate(model, train_loader)[0],
                        evaluate(model, val_loader)[0]))
    return history

# %% [markdown]
# Inside the loop stand the five lines. After each epoch, both losses are measured.

# %%
# CORE: train with Adam, 80 epochs.
torch.manual_seed(0)
model = SpiralNet()
val_loss, val_acc = evaluate(model, val_loader)
print(f"before: loss {val_loss:.3f}, accuracy {val_acc:.2f}")
adam = torch.optim.Adam(model.parameters(), lr=0.01)
adam_history = train(model, adam, epochs=80)
val_loss, val_acc = evaluate(model, val_loader)
print(f"after:  loss {val_loss:.3f}, accuracy {val_acc:.2f}")

# %% [markdown]
# Now change one line, the optimizer. The model, the start weights and the data stay the same.

# %%
# CORE: the same run with SGD.
torch.manual_seed(0)
sgd_model = SpiralNet()
sgd = torch.optim.SGD(sgd_model.parameters(), lr=0.5)
train_loader.generator.manual_seed(0)            # the same order of batches
sgd_history = train(sgd_model, sgd, epochs=80)
val_loss, val_acc = evaluate(sgd_model, val_loader)
print(f"SGD:    loss {val_loss:.3f}, accuracy {val_acc:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_training({"Adam, lr 0.01": adam_history, "SGD, lr 0.5": sgd_history},
              model, val_set)

# %% [markdown]
# **Notice:** both runs bring the loss far below its start. Each optimizer has its own good learning rate. So this compares two settings, not two methods.
#
# The SGD curve has spikes, and the tallest one leaves the picture. Its learning rate is large. Now and then a step goes too far, and training has to recover.
#
# ### A test for any new model
#
# Before a long run, check that the model can learn 8 examples by heart. If it cannot, there is a bug.

# %%
# CORE: a fresh model and 8 examples.
torch.manual_seed(0)
tiny = SpiralNet()
opt = torch.optim.Adam(tiny.parameters(), lr=0.01)
x8, t8 = train_set.x[:8], train_set.t[:8]

# %%
# CORE: train on these 8 only.
for step in range(301):
    opt.zero_grad()
    loss = loss_fn(tiny(x8), t8)
    loss.backward()
    opt.step()
    if step % 100 == 0:                          # every 100th step
        print(f"step {step:3d}  loss on the 8 examples: {loss.item():.4f}")

# %% [markdown]
# **Notice:** the loss falls toward 0, so the model can learn.
#
# ### Without zero_grad on the spiral
#
# The line lost its way without line 1. Now the same mistake on the spiral, with SGD.

# %%
# CORE: SGD on the spiral, with a switch for line 1.
def run(clear):
    torch.manual_seed(0)
    train_loader.generator.manual_seed(0)
    m = SpiralNet()
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    losses = []
    for epoch in range(80):
        for x, t in train_loader:
            if clear:
                opt.zero_grad()
            loss = loss_fn(m(x), t)
            loss.backward()
            opt.step()
            losses.append(loss.item())           # a plain number, not a tensor
    return losses

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `manual_seed(0)`, twice | The same start weights and the same batches in both runs. |
# | `if clear:` | Line 1 runs only when `clear` is True. |
# | `losses.append(loss.item())` | Saves the loss of every step. |

# %%
# CORE: run it both ways.
good_run, bad_run = run(clear=True), run(clear=False)
print(f"mean loss of the last 50 steps, with:    {np.mean(good_run[-50:]):.3f}")
print(f"mean loss of the last 50 steps, without: {np.mean(bad_run[-50:]):.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_zero_grad(good_run, bad_run)

# %% [markdown]
# **Notice:** without line 1 the loss falls faster at first. The collected gradients act like **momentum** (week 6), a push that builds up.
#
# Then the push keeps growing, and the weights are thrown far away. The tallest spikes leave the picture. The run ends no better than guessing.
#
# No error message appears at any point. When a loss starts well and then falls apart, look for `zero_grad` first.
#
# ## 10. Save and load
#
# **Why now:** the model is trained. Keep it, so that you do not have to train it again.
#
# The **state dict** is a dictionary of names and tensors: every parameter of the model. We save it into a temporary folder, and remove the folder at the end.

# %%
# CORE: save the model and the optimizer.
folder = tempfile.mkdtemp()                      # a new, empty folder
model_file = os.path.join(folder, "model.pt")
optimizer_file = os.path.join(folder, "optimizer.pt")
torch.save(model.state_dict(), model_file)
torch.save(adam.state_dict(), optimizer_file)
print("names in the state dict:", list(model.state_dict()))

# %% [markdown]
# The file holds numbers and names, not your class. So you build the same model first, and then load.

# %%
# CORE: build, then load.
restored = SpiralNet()                           # same sizes, other random weights
print("same outputs before:", torch.allclose(restored(val_set.x), model(val_set.x)))
restored.load_state_dict(torch.load(model_file, weights_only=True))
restored.eval()
print("same outputs after: ", torch.allclose(restored(val_set.x), model(val_set.x)))

# %% [markdown]
# `weights_only=True` loads only tensors and plain values. A file from a stranger could otherwise run code on your computer.
#
# If you go on training, load the optimizer's state too. Adam remembers numbers from earlier steps.

# %%
# CORE: restore the optimizer.
adam2 = torch.optim.Adam(restored.parameters(), lr=0.01)
adam2.load_state_dict(torch.load(optimizer_file, weights_only=True))
print("parameters with saved memory:", len(adam2.state_dict()["state"]))

# %% [markdown]
# Loading into a model with other sizes fails with a clear message. That is what you want.

# %%
# CORE: 16 hidden units cannot take the weights of 24.
try:
    SpiralNet(hidden=16).load_state_dict(torch.load(model_file, weights_only=True))
except RuntimeError as err:
    print(str(err).split("\n")[1].strip())

# %%
# CORE: remove the temporary folder.
shutil.rmtree(folder)
print("folder still there:", os.path.exists(folder))

# %% [markdown]
# ## Recap
#
# - Every tensor has a shape, a dtype and a device. Print them first when something fails.
# - Broadcasting accepts many wrong shapes without a message.
# - `cat` makes a tensor longer, `stack` adds an axis. In a new shape, −1 is worked out for you.
# - `backward()` adds to `.grad` and changes no weight.
# - A module owns its parameters. A plain list hides layers.
# - `CrossEntropyLoss` wants raw scores.
# - Clear, forward, loss, backward, step.
# - A dataset gives one example. A loader mixes them and cuts batches.
# - Measure with `eval()` and `no_grad()`. Save the state dict.
#
# Next: open the practice notebook and write these pieces yourself.
