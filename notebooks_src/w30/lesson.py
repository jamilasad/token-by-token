# %% [markdown]
# # Week 30 · Parameter-efficient fine-tuning
#
# **Fine-tuning** means: take a trained model, then train it a bit more for a new job.
# A trained model is called **pretrained**. It is made of numbers, called **weights**.
#
# This week asks one question. **How few numbers can we train and still change the model?**
#
# **What we build**
#
# 1. The memory bill of training every weight.
# 2. Big tables made from few numbers: rank, and a sum of simple pieces.
# 3. `LoRALinear`: a frozen layer with a small trained correction beside it.
# 4. LoRA on a tiny GPT, compared with full fine-tuning.
# 5. Merging, choosing the rank, and a 4-bit base.
# 6. Relatives: DoRA, adapters and prompt tuning.
#
# **How real work differs.** Real use starts from a large downloaded model.
#
# Its tables of weights have thousands of rows. Our tiny GPT has tables 48 numbers wide.
# So the same rank is a much larger share here. The code is the same.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in every picture**
#
# | Color | Meaning |
# |---|---|
# | Blue | inputs (what we feed in) |
# | Orange | trained numbers |
# | Green | outputs (what the model says) |
# | Red | gaps and loss (how wrong it is) |
# | Teal | the wanted change (the goal) |
# | Gray | frozen numbers (never trained) |
#
# In a table with numbers, a stronger color means a larger size. The sign is in the number.
#
# A table without numbers is gray like a photo. Light is positive, dark is negative.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Matrix:** a table of numbers. Multiplying a matrix by a list gives a new list.
# - **Loss:** one number that says how wrong the model is. Smaller is better.
# - **Gradient:** the slope of the loss for each number. Training steps against it.
# - **Attention:** the part of a GPT where words look at each other.

# %%
# CORE: load the libraries and fix the random numbers.
import copy, math, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny tables: one thread is faster than several
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same results as this page.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code. It teaches nothing about fine-tuning.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, GREEN, RED = "#2747D4", "#C77700", "#17694A", "#C62F45"
TEAL, GRAY, INK = "#0B8A94", "#8A92A6", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _cell(ax, x, y, value, color, biggest, fmt):
    strength = 0.10 + 0.32 * min(abs(value) / biggest, 1) if biggest else 0.10
    ax.add_patch(plt.Rectangle((x, y), 1, 1, fc=color, alpha=strength, lw=0))
    ax.add_patch(plt.Rectangle((x, y), 1, 1, fc="none", ec=color, lw=1.2))
    if fmt:
        text = fmt.format(value + 0.0 if abs(value) > 1e-9 else 0.0)
        ax.text(x + 0.5, y + 0.5, text, ha="center", va="center", color=INK)


def _lock(ax, x, y):
    ax.add_patch(plt.matplotlib.patches.Arc((x, y - 0.02), 0.26, 0.36, theta1=180,
                                            theta2=360, color=GRAY, lw=2.5))
    ax.add_patch(plt.Rectangle((x - 0.21, y), 0.42, 0.32, fc=GRAY, lw=0))


def boards(*panels, title=None):
    """Tables side by side. A panel is a dict, or a string such as '+' or '='."""
    sizes = []
    for p in panels:
        if isinstance(p, str):
            sizes.append((0.7, 0, 0)); continue
        rows, cols = np.atleast_2d(p["M"]).shape
        if "top" in p:
            cols = max(cols, np.atleast_2d(p["top"]).shape[1])
        left = np.atleast_2d(p["left"]).shape[1] + 0.3 if "left" in p else 0
        top = np.atleast_2d(p["top"]).shape[0] + 0.3 if "top" in p else 0
        sizes.append((max(cols + left, p.get("room", 3.0)), rows + top, left))
    tall = max(h for _, h, _ in sizes)
    wide = sum(w for w, _, _ in sizes) + 0.5 * (len(panels) - 1)
    fig, ax = plt.subplots(figsize=(0.62 * wide, 0.62 * (tall + 1.9)))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    x = 0.0
    for p, (w, h, left) in zip(panels, sizes):
        if isinstance(p, str):
            ax.text(x + w / 2, tall / 2, p, ha="center", va="center", fontsize=20)
        else:
            _panel(ax, p, x, w, h, left, tall)
        x += w + 0.5
    ax.set_xlim(-0.2, wide + 0.2); ax.set_ylim(tall + 0.8, -1.3)
    ax.set_aspect("equal"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11.5)
    plt.show()


def _panel(ax, p, x, w, h, left, tall):
    M = np.atleast_2d(p["M"]); rows, cols = M.shape
    wide = max(cols, np.atleast_2d(p["top"]).shape[1]) if "top" in p else cols
    x0 = x + (w - wide - left) / 2 + left
    y0 = (tall - h) / 2 + (h - rows)
    fmt, color = p.get("fmt", "{:g}"), p.get("color", ORANGE)
    big = np.abs(M).max()
    ax.text(x + w / 2, -0.55, p.get("name", ""), ha="center", va="center",
            color=p.get("name_color", color), fontweight="bold")
    for i in range(rows):
        for j in range(cols):
            if p.get("empty"):
                _cell(ax, x0 + j, y0 + i, 0, color, 0, None)
                ax.text(x0 + j + 0.5, y0 + i + 0.5, "?", ha="center", va="center",
                        color=GRAY)
            else:
                _cell(ax, x0 + j, y0 + i, M[i, j], color, big, fmt)
    for key in ("left", "top"):
        if key in p:
            E = np.atleast_2d(p[key]); c = p.get("edge_color", ORANGE)
            for i in range(E.shape[0]):
                for j in range(E.shape[1]):
                    ex = x0 - E.shape[1] - 0.3 + j if key == "left" else x0 + j
                    ey = y0 + i if key == "left" else y0 - E.shape[0] - 0.3 + i
                    _cell(ax, ex, ey, E[i, j], c, np.abs(E).max(), "{:g}")
    if p.get("lock"):
        _lock(ax, x0 + cols / 2, y0 + rows + 0.3)


def draw_bill(model_gb, grad_gb, avg_gb):
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    names = ["the weights\n(the model)", "gradients", "first\naverage",
             "second\naverage"]
    values = [model_gb, grad_gb, avg_gb, avg_gb]
    ax.bar(names, values, color=[GRAY, ORANGE, ORANGE, ORANGE], width=0.6)
    for i, v in enumerate(values):
        ax.text(i, v + 0.5, f"{v:.0f} GB", ha="center", color=INK)
    ax.set_ylabel("memory in GB"); ax.set_ylim(0, 34)
    ax.set_title("Orange: one for each trained weight"); plt.show()


def _photo(ax, M, title, a):
    ax.imshow(M, cmap="gray", vmin=-a, vmax=a); ax.set_title(title, fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([])


def draw_photos(items, title=None):
    """Tables without numbers. items: list of (name, table)."""
    a = max(np.abs(M).max() for _, M in items) * 0.75
    fig, axes = plt.subplots(1, len(items), figsize=(2.5 * len(items), 2.9),
                             squeeze=False)
    for ax, (name, M) in zip(axes[0], items):
        _photo(ax, M, name, a)
    if title:
        fig.suptitle(title, fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_sizes(items):
    """Bars of singular values. items: list of (title, sizes, how many are dark)."""
    fig, axes = plt.subplots(1, len(items), figsize=(5.4 * len(items), 3.2),
                             squeeze=False, sharey=True)
    for ax, (title, s, used) in zip(axes[0], items):
        n = np.arange(1, len(s) + 1)
        ax.bar(n, s, color=["#3B4254" if k <= used else "#C3C8D4" for k in n])
        ax.set_xticks(n); ax.set_xlabel("piece number"); ax.set_title(title)
    axes[0][0].set_ylabel("size of the piece")
    plt.tight_layout(); plt.show()


def _box(ax, x, y, text, color, w=1.7, h=0.95):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec=color,
                               lw=2.2, zorder=3))
    ax.text(x, y, text, ha="center", va="center", color=INK, zorder=4, fontsize=10)


def _arrow(ax, a, b, color=GRAY):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color,
                lw=2, shrinkA=0, shrinkB=0), zorder=2)


def _nums(v):
    return "\n".join(f"{k:.2f}" for k in np.ravel(v))


def draw_path(x, frozen, squeezed, spread, scaled, out):
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.set_xlim(0, 12.6); ax.set_ylim(-0.3, 4.7); ax.axis("off")
    _box(ax, 0.8, 2.2, "input x\n" + _nums(x), BLUE, w=1.2, h=1.6)
    _arrow(ax, (1.4, 2.6), (2.8, 3.7)); _arrow(ax, (1.4, 1.8), (2.8, 0.7))
    _box(ax, 3.7, 3.7, "W, frozen\n3 × 4", GRAY)
    _arrow(ax, (4.55, 3.7), (8.2, 3.7))
    _box(ax, 9.0, 3.7, "W x\n" + _nums(frozen), GREEN, w=1.5, h=1.25)
    _box(ax, 3.7, 0.7, "A, trained\n1 × 4", ORANGE)
    _arrow(ax, (4.55, 0.7), (5.0, 0.7))
    _box(ax, 5.6, 0.7, f"one number\n{squeezed:.2f}", ORANGE, w=1.2)
    _arrow(ax, (6.2, 0.7), (6.6, 0.7))
    _box(ax, 7.3, 0.7, "B, trained\n" + _nums(spread), ORANGE, w=1.4, h=1.25)
    _arrow(ax, (8.0, 0.7), (8.3, 0.7))
    _box(ax, 9.0, 0.7, "× 2\n" + _nums(scaled), ORANGE, w=1.4, h=1.25)
    _arrow(ax, (9.6, 3.05), (10.45, 2.45)); _arrow(ax, (9.6, 1.35), (10.45, 1.95))
    _box(ax, 10.6, 2.2, "+", INK, w=0.5, h=0.5)
    _arrow(ax, (10.85, 2.2), (11.15, 2.2))
    _box(ax, 11.85, 2.2, "output\n" + _nums(out), GREEN, w=1.3, h=1.4)
    ax.set_title("Top lane: frozen. Bottom lane: trained."); plt.show()


def draw_losses(runs, title, base=5.04):
    """runs: list of (name, losses, line style)."""
    fig, ax = plt.subplots(figsize=(8, 3.7))
    for name, losses, style in runs:
        ax.plot(range(len(losses)), losses, style, color=RED, lw=2.2, label=name)
    ax.axhline(base, color=GRAY, ls=":", lw=2, label=f"pretrained model: {base:.2f}")
    ax.set_xlabel("step"); ax.set_ylabel("loss", color=RED); ax.set_ylim(0, 10.5)
    ax.set_xticks(range(max(len(r[1]) for r in runs)))
    ax.legend(loc="upper right"); ax.set_title(title); plt.show()


def draw_strips(n, r):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    for ax, t, trained in [(axes[0], f"Train all: {n * n:,}", True),
                           (axes[1], f"LoRA: {2 * n * r:,}", False)]:
        ax.add_patch(plt.Rectangle((0, 0), n, n, fc=ORANGE if trained else GRAY,
                                   alpha=0.45, lw=0))
        if not trained:
            ax.add_patch(plt.Rectangle((-r - 30, 0), r, n, fc=ORANGE, lw=0))
            ax.add_patch(plt.Rectangle((0, n + 30), n, r, fc=ORANGE, lw=0))
            ax.text(-r - 50, n / 2, "B", color=ORANGE, ha="right", fontsize=13)
            ax.text(n / 2, n + r + 50, "A", color=ORANGE, ha="center", fontsize=13)
        ax.text(n / 2, n / 2, "every weight\ntrained" if trained else
                f"W, frozen\n{n} × {n}", ha="center", va="center", color=INK)
        ax.set_xlim(-130, n + 40); ax.set_ylim(-20, n + 150)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t, color=ORANGE)
    fig.suptitle(f"To scale, rank {r}: B and A are thin threads", fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_ruler(rows, title, levels=16):
    """rows: list of (name, list of (value, color, label))."""
    fig, ax = plt.subplots(figsize=(11, 1.5 * len(rows) + 0.9))
    marks = np.linspace(-1, 1, levels)
    for k, (name, points) in enumerate(rows):
        y = -1.5 * k
        ax.plot([-1.02, 1.02], [y, y], color=GRAY, lw=1.5)
        for m in marks:
            ax.plot([m, m], [y - 0.14, y + 0.14], color=GRAY, lw=2)
        for i, (v, color, label) in enumerate(points):
            ax.scatter([v], [y], s=90, color=color, zorder=3)
            ax.text(v, y + (0.27 if i % 2 == 0 else -0.27), label, color=color,
                    ha="center", va="bottom" if i % 2 == 0 else "top")
        ax.text(-1.06, y, name, ha="right", va="center", color=INK)
    for m in (-1, 1):
        ax.text(m, -1.5 * (len(rows) - 1) - 0.3, f"{m:g}", ha="center", va="top",
                color=GRAY)
    ax.set_xlim(-1.55, 1.08); ax.set_ylim(-1.5 * len(rows) + 0.6, 0.85)
    ax.axis("off"); ax.set_title(title); plt.show()


def draw_curves(curve_lora, curve_full, n_lora, n_full):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(curve_lora, color=RED, lw=1.8, label=f"LoRA rank 4 ({n_lora:,} trained)")
    ax.plot(curve_full, color=RED, lw=1.8, ls="--",
            label=f"full fine-tuning ({n_full:,} trained)")
    ax.set_xlabel("step"); ax.set_ylabel("loss on the new style", color=RED)
    ax.legend(); ax.set_title("A small correction goes most of the way"); plt.show()


def draw_sweep(ranks, losses, full):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(ranks, losses, "o-", color=RED, lw=2.2, label="LoRA on attention")
    for r, v in zip(ranks, losses):
        ax.annotate(f"{v:.3f}", (r, v), xytext=(6, 6), textcoords="offset points",
                    color=RED)
    ax.axhline(full, color=RED, ls="--", label=f"full fine-tuning: {full:.3f}")
    ax.set_xscale("log", base=2); ax.set_xticks(ranks, [str(r) for r in ranks])
    ax.set_xlabel("rank r"); ax.set_ylabel("loss on the new style", color=RED)
    ax.set_ylim(0.4, 0.85); ax.legend(loc="upper right")
    ax.set_title("After rank 1, each doubling gains only a little"); plt.show()


def draw_bet(change, weight, noise):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7))
    for e, c, s, name in [(change, TEAL, "-", "change from fine-tuning"),
                          (weight, GRAY, "-", "the weight itself"),
                          (noise, GRAY, "--", "random table")]:
        axes[0].plot(range(1, len(e) + 1), e, s, color=c, lw=2.2, label=name)
    axes[0].set_xlabel("number of pieces kept"); axes[0].set_ylabel("share captured")
    axes[0].legend(); axes[0].set_title("All 48 pieces")
    values = [float(change[3]), float(weight[3]), float(noise[3])]
    axes[1].bar(["the change", "the weight", "random"], values,
                color=[TEAL, GRAY, GRAY], width=0.6)
    for i, v in enumerate(values):
        axes[1].text(i, v + 0.02, f"{v:.0%}", ha="center", color=INK)
    axes[1].set_ylim(0, 0.75); axes[1].set_title("Share held by the first 4 pieces")
    plt.tight_layout(); plt.show()


def draw_family(names, losses, counts):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    y = np.arange(len(names))
    ax.barh(y, losses, color=RED, height=0.6)
    for i, (v, n) in enumerate(zip(losses, counts)):
        ax.text(v + 0.07, i, f"{v:.3f}   ({n:,} trained)", va="center", color=INK)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 8)
    ax.set_xlabel("loss on the new style (shorter is better)", color=RED)
    ax.set_title("Same job, different places for the trained numbers"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. The bill for fine-tuning
#
# **Why now:** in the last two weeks you fine-tuned small models, and it cost nothing.
# For a real model, look at the bill first.
#
# Take a model with 7 billion weights. Each weight uses 2 bytes, so the model needs 14 GB.
# (A **GB** is one billion bytes.)
#
# Training keeps three extra numbers for **each trained weight**:
#
# - a **gradient**: the slope for that weight,
# - a first running average of the gradient,
# - a second running average, of the squared gradient.
#
# The optimizer AdamW (week 11) keeps the two averages. Each extra number uses 4 bytes.
#
# **Decide first:** how many GB do the three extra numbers need, on top of the 14 GB?

# %%
# CORE: the memory bill for 7 billion trained weights.
weights = 7e9
model_gb = weights * 2 / 1e9          # 2 bytes for each weight
grad_gb = weights * 4 / 1e9           # one gradient for each weight
avg_gb = weights * 4 / 1e9            # one running average (there are two)
print("the model            :", model_gb, "GB")
print("gradients + averages :", grad_gb + 2 * avg_gb, "GB")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bill(model_gb, grad_gb, avg_gb)

# %% [markdown]
# **Answer:** 84 GB, six times the model. Ten customers with ten full copies need 140 GB on disk.
#
# | Code | What it does |
# |---|---|
# | `weights * 2 / 1e9` | 2 bytes for each weight, written in GB. |
# | `grad_gb` | One gradient for each trained weight. |
# | `2 * avg_gb` | The two running averages of AdamW. |
#
# The orange bars exist only for weights that we train. A **frozen** weight is never changed.
# So it needs none of them.
#
# Freeze nearly all weights, and the bill shrinks.
#
# This idea is called **parameter-efficient fine-tuning**, short **PEFT**.
# A **parameter** is one number that a model can learn.
#
# ## 2. A big table from few numbers
#
# **Why now:** we want to train fewer numbers.
# So we need a way to describe a big table with few numbers.
#
# Here is a multiplication table. It has labels on the left and on top.
# Each cell is its left label times its top label.

# %%
# CORE: the labels of the table.
u = np.array([1, 2, -1])          # left labels
v = np.array([3, 0, 1, -2])       # top labels
print("left labels u:", u)
print("top labels  v:", v)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(dict(M=np.zeros((3, 4)), left=u[:, None], top=v[None], empty=True,
            name="u on the left, v on top", room=6.5))

# %% [markdown]
# **Decide first:** fill row 1 and row 2 in your head. How is row 2 related to row 1?

# %%
# CORE: fill the table. Each cell is u times v.
T = np.outer(u, v)
print(T)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(dict(M=T, left=u[:, None], top=v[None], name="the filled table", room=6.5))

# %% [markdown]
# **Answer:** row 2 is 2 times row 1. Row 3 is -1 times row 1.
# `np.outer(u, v)` builds this table from two lists.
#
# Every row is a multiple of one row. Such a table has **rank one**.
# The **rank** of a table is the smallest number of rank-one tables that add up to it.

# %%
# CORE: count the numbers.
print("rank of the table       :", np.linalg.matrix_rank(T))
print("numbers in the table    :", T.size)
print("numbers needed to store :", u.size + v.size)

# %% [markdown]
# **Notice:** 7 numbers describe all 12 cells.
#
# Now add a second rank-one table.

# %%
# CORE: add a second simple table.
u2 = np.array([0, 1, 1])
v2 = np.array([1, 1, 0, 2])
T2 = T + np.outer(u2, v2)
print(T2)
print("rank of the sum:", np.linalg.matrix_rank(T2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(dict(M=T, name="first table"), "+",
       dict(M=np.outer(u2, v2), name="second table"), "=",
       dict(M=T2, name="sum: rank two"))

# %% [markdown]
# **Notice:** row 2 is no longer a multiple of row 1. The sum has **rank two**.
#
# A rank-one table with 4 rows and 5 columns works the same way.

# %%
# CORE: a wider rank-one table.
col = np.array([1.0, 2.0, -1.0, 0.5])
row = np.array([3.0, 0.0, 1.0, -2.0, 1.0])
R1 = np.outer(col, row)
print("rank:", np.linalg.matrix_rank(R1), "  numbers in the table:", R1.size,
      "  numbers to describe it:", col.size + row.size)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(dict(M=R1, left=col[:, None], top=row[None], name="9 labels, 20 cells",
            room=7.5))

# %% [markdown]
# **Decide first:** what rank has a 4 by 5 table of random numbers?

# %%
# CORE: the rank of a random table.
R = np.random.normal(size=(4, 5))
print(R)
print("rank:", np.linalg.matrix_rank(R))

# %% [markdown]
# **Answer:** 4, the highest rank that 4 rows allow. Random numbers have no short description.
#
# A table with `m` rows and `n` columns holds `m × n` numbers.
# A rank-`r` description holds `r` left lists and `r` top lists: $r(m+n)$ numbers.

# %%
# CORE: when does low rank save numbers?
for m, n, r in [(3, 4, 2), (768, 768, 8)]:
    print(f"{m} x {n}, rank {r}:  table {m * n:,}   description {r * (m + n):,}")

# %% [markdown]
# **Notice:** for the tiny table, rank two needs 14 numbers, more than 12.
# **Low rank** saves only when `r` is far smaller than both sides.
#
# ### Any table is a sum of simple tables
#
# The **singular value decomposition**, short **SVD**, splits any table into rank-one pieces.
# It sorts them from the biggest to the smallest.
#
# You do not need to know how it is computed. NumPy does it.
#
# We build a 12 by 12 table from **three patterns and a little noise**.
# The page uses its own random numbers, so its sizes differ from ours.

# %%
# CORE: three patterns plus noise.
rng = np.random.default_rng(0)
patterns = rng.normal(size=(12, 3)) @ rng.normal(size=(3, 12))
M = patterns + 0.3 * rng.normal(size=(12, 12))
print("shape:", M.shape, "  numbers:", M.size)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_photos([("three patterns", patterns), ("noise", M - patterns),
             ("our table M: the sum", M)])

# %% [markdown]
# `@` multiplies two matrices. A 12 by 3 table times a 3 by 12 table has rank 3.
#
# Now split `M` into pieces.

# %%
# CORE: split M into pieces, biggest first.
U, S, Vt = np.linalg.svd(M)
print("sizes of the pieces:", S)

# %% [markdown]
# | Name | What it holds |
# |---|---|
# | `U[:, i]` | The left list of piece `i`. Its length is 1. |
# | `S[i]` | The size of piece `i`. Its name is a **singular value**. |
# | `Vt[i]` | The top list of piece `i`. Its length is 1. |
#
# In a formula, with $\sigma$ (say "sigma") for a size:
#
# $$M = \sigma_1\, u_1 v_1^\top + \sigma_2\, u_2 v_2^\top + \sigma_3\, u_3 v_3^\top + \cdots$$
#
# The mark $\top$ turns a column into a row. So $u v^\top$ is the multiplication table again.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sizes([("three patterns + noise", S, 3)])

# %% [markdown]
# **Notice:** three large sizes, then a cliff.
#
# Next, add up only the biggest pieces. Stopping after `r` pieces gives the best rank-`r` table.

# %%
# CORE: add up the r biggest pieces.
def top(r):
    return sum(S[i] * np.outer(U[:, i], Vt[i]) for i in range(r))

print("rank of top(1):", np.linalg.matrix_rank(top(1)))
print("rank of top(3):", np.linalg.matrix_rank(top(3)))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_photos([("original", M), ("piece 1", top(1)), ("piece 2", top(2) - top(1)),
             ("piece 3", top(3) - top(2)), ("pieces 1 to 3", top(3))])

# %% [markdown]
# The **error** is the size of what is missing, divided by the size of the original.
#
# **Decide first:** we built `M` from three patterns. How much does piece 4 lower the error?

# %%
# CORE: the error after r pieces.
def error(r):
    return np.linalg.norm(M - top(r)) / np.linalg.norm(M)

for r in (1, 2, 3, 4, 6):
    print(f"{r:2d} pieces: error {error(r):6.1%}   numbers stored {r * (12 + 12):3d}")

# %% [markdown]
# **Answer:** only a little. The first three pieces do almost all the work.
# `np.linalg.norm` gives the size of a table: square every cell, add, take the square root.
#
# The missing part comes from exactly the sizes you dropped.

# %%
# CORE: measured error against the dropped sizes.
for r in (1, 3, 6):
    measured = np.linalg.norm(M - top(r))
    dropped = np.sqrt((S[r:] ** 2).sum())
    print(f"rank {r}: measured {measured:.4f}   from dropped sizes {dropped:.4f}")

# %% [markdown]
# **Notice:** the two columns agree in every row.
#
# Now try a table of pure noise, with no pattern inside.

# %%
# CORE: a table of pure noise.
noise = rng.normal(size=(12, 12))
print("shape:", noise.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_photos([("pure noise", noise)])

# %%
# CORE: the sizes for pure noise.
S_noise = np.linalg.svd(noise, compute_uv=False)
print("sizes of the pieces:", S_noise)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sizes([("three patterns + noise", S, 3), ("pure noise", S_noise, 0)])

# %% [markdown]
# **Notice:** noise has no cliff. It has no short description.
# "Is this table low rank?" means "how fast do its sizes fall?"
#
# **Keep this:** a low-rank table needs only a few simple pieces, so it needs few numbers.
#
# ## 3. Train the change
#
# **Why now:** we can describe simple tables cheaply.
# Now we use this for the one table we must train: the change.
#
# A **layer** multiplies its input `x` by its weight table `W`.
# Fine-tuning ends at $W + \Delta W$. Read $\Delta W$ as "delta W, the change".
#
# `W` had to learn a whole language. The change only adapts the model to one job.
# **LoRA** (low-rank adaptation) bets that the change is a simple table.
#
# - Freeze `W`.
# - Write the change as two thin matrices, `B` times `A`.
# - Train only `A` and `B`.
#
# Here are the small numbers of the page.

# %%
# CORE: the input, the frozen table and the thin pair.
x = np.array([1.0, 2.0, -1.0, 0.5])
W = np.array([[0.4, -0.2, 0.6, 1.0], [-0.5, 0.3, 0.2, 0.4], [0.8, 0.1, -0.3, -0.6]])
A = np.array([[0.5, 1.0, 0.0, -1.0]])          # 1 row, 4 columns
B = np.array([[0.6], [-0.4], [0.2]])           # 3 rows, 1 column
scale = 2.0
print("W:", W.shape, "  A:", A.shape, "  B:", B.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(dict(M=W, color=GRAY, lock=True, name="W, frozen", room=4.5),
       dict(M=B @ A, left=B, top=A, name="B on the left, A on top", room=6),
       dict(M=x[:, None], color=BLUE, name="input x", room=2))

# %% [markdown]
# `A` and `B` are the labels of a multiplication table. `B @ A` is that table.
# We train the labels, never the table.
#
# The number of labels in each list is the rank `r`.
# Here `r` is 1.
#
# Now follow `x` through the layer, one move at a time.

# %%
# CORE: the frozen path.
frozen = W @ x
print("W x :", frozen)
print("row 1 by hand:", " + ".join(f"({w:g})({k:g})" for w, k in zip(W[0], x)))

# %%
# CORE: the detour. A squeezes four numbers into one.
squeezed = A @ x
print("A x     :", squeezed)

# %%
# CORE: B spreads that one number over three outputs.
spread = B @ squeezed
scaled = scale * spread
print("B (A x) :", spread)
print("times 2 :", scaled)

# %%
# CORE: add the two paths.
out = frozen + scaled
print("output:", out)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_path(x, frozen, squeezed[0], spread, scaled, out)

# %% [markdown]
# **Notice:** the middle of the detour is narrow. It holds `r` numbers, here one.
#
# In a formula:
#
# $$W' = W + \frac{\alpha}{r}\, B A$$
#
# - `A` squeezes the input to `r` numbers. Its shape is `r` by inputs.
# - `B` spreads them over the outputs. Its shape is outputs by `r`.
# - $\alpha / r$ is the **scale**. Here $\alpha$ (say "alpha") is 2 and `r` is 1.
#
# **Decide first:** before training, `B` is all zeros. What does this layer give then?

# %%
# CORE: the same layer with B set to zero.
B_zero = np.zeros((3, 1))
print("output with B = 0:", W @ x + scale * (B_zero @ (A @ x)))
print("W x alone        :", W @ x)

# %% [markdown]
# **Answer:** the output of `W` alone. The detour adds nothing, so we start at the pretrained model.
#
# ### What alpha does
#
# The scale works like a volume control for the correction.
#
# **Decide first:** which scale makes the third output equal to 2.00?

# %%
# CORE: turn the scale up and down.
for s in (0, 1, 2, 2.5, 3):
    print(f"scale {s:3}:", W @ x + s * spread)

# %% [markdown]
# **Answer:** 2.5. At scale 0 you have the pretrained layer back.
#
# **Keep this:** LoRA freezes `W` and trains two thin tables, `A` and `B`, beside it.
#
# ## 4. Let the correction learn
#
# **Why now:** the detour is built, but its numbers are still unknown. How do they start?
#
# In this small example we know the **wanted change**. So we can see the goal.
#
# In real training nobody knows it. The data only tell the model how wrong it is.

# %%
# CORE: the wanted change, and the starting values.
wanted = np.outer([1.2, -0.8, 0.4], [0.5, 1, 0, -1])
A0 = np.array([[0.2, 0.6, -0.3, -0.4]])    # A starts with small mixed numbers
B0 = np.zeros((3, 1))                      # B starts at zero
print(wanted)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(dict(M=B0 @ A0, left=B0, top=A0, name="start: B·A is all zeros", room=6.5),
       dict(M=wanted, color=TEAL, name="wanted change", room=5),
       title="We train A and B")

# %% [markdown]
# The **gap** is `B·A` minus the wanted change, cell by cell.
# The **loss** is the sum of all squared gaps. (The scale is 1 here, to keep the lines short.)

# %%
# CORE: the loss before any training.
change = B0 @ A0
gap = change - wanted
loss = np.sum(gap ** 2)
print("loss:", round(loss, 2))

# %% [markdown]
# Each slope is "the error times what it was multiplied by" (week 7).
# So the slope for `B` uses `A`, and the slope for `A` uses `B`.
#
# **Decide first:** `B` is zero. Which one moves at the first step: `A`, `B`, both or neither?

# %%
# CORE: the two slopes at the first step.
grad_B = 2 * gap @ A0.T
grad_A = 2 * B0.T @ gap
print("slope for B:", grad_B.ravel())
print("slope for A:", grad_A.ravel())

# %% [markdown]
# **Answer:** only `B`. The slope for `A` is multiplied by `B`, and `B` is zero.
#
# | Code | What it does |
# |---|---|
# | `2 * gap @ A0.T` | Slope for `B`: twice the gap, times `A`. |
# | `2 * B0.T @ gap` | Slope for `A`: twice the gap, times `B`. |
# | `.T` | The **transpose**: rows become columns, so the shapes fit. |
# | `.ravel()` | Lays the numbers out in one line for printing. |
#
# Now we step against the slopes, with a **learning rate** of 0.1.

# %%
# CORE: the whole training loop.
def run(A, B, steps=8, rate=0.1):
    losses = []
    for step in range(steps):
        gap = B @ A - wanted
        losses.append(np.sum(gap ** 2))
        grad_B, grad_A = 2 * gap @ A.T, 2 * B.T @ gap
        B, A = B - rate * grad_B, A - rate * grad_A
    return losses, A, B

good, A8, B8 = run(A0, B0)
print("loss:", "  ".join(f"{v:.2f}" for v in good))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `def run(A, B, ...)` | Takes the starting values, so we can try others. |
# | `gap = B @ A - wanted` | How wrong each cell is now. |
# | `losses.append(...)` | Writes down the loss before this step. |
# | `B, A = ...` | Both take one step, using slopes from the same moment. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_losses([("as written", good, "o-")], "The loss falls from 5.04 to 0.01")

# %%
# CORE: the learned table after 8 steps.
print(B8 @ A8)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(dict(M=B8 @ A8, name="learned B·A", fmt="{:.2f}", room=4.5),
       dict(M=wanted, color=TEAL, name="wanted change", fmt="{:.2f}", room=4.5))

# %% [markdown]
# **Notice:** three left labels and four top labels learned all 12 cells.
#
# ### Why B starts at zero
#
# Someone starts `A` at zero too. It looks tidy.
#
# **Decide first:** how large are both slopes at step 1? What is the loss after three steps?

# %%
# CORE: the same function, with A also zero (a mistake).
both_zero, A_bad, B_bad = run(np.zeros((1, 4)), B0, steps=3)
print("loss:", "  ".join(f"{v:.2f}" for v in both_zero))
print("A:", A_bad.ravel(), "  B:", B_bad.ravel())

# %% [markdown]
# **Answer:** both slopes are 0, so nothing moves. The loss stays at 5.04, even after 100 steps.
# Each slope is multiplied by the other table, and both tables are zero.
#
# **The fix:** give `A` its small numbers back.

# %%
# CORE: the fix, A is not zero.
fixed, _, _ = run(A0, B0, steps=3)
print("broken:", "  ".join(f"{v:.2f}" for v in both_zero))
print("fixed :", "  ".join(f"{v:.2f}" for v in fixed))

# %% [markdown]
# **Notice:** 4.03 after one step, not 5.04.
#
# Now the other mistake. `A` is right again, but `B` starts at random numbers.
#
# **Decide first:** the pretrained model has a loss of 5.04. Is this still the pretrained model?

# %%
# CORE: the same function, with B not zero (a mistake).
B_random = np.array([[-0.9], [0.7], [0.8]])
random_B, _, _ = run(A0, B_random, steps=4)
print("loss:", "  ".join(f"{v:.2f}" for v in random_B))

# %% [markdown]
# **Answer:** no. The random `B·A` is added before training, so the loss starts at 9.20.
#
# It does learn. But its first steps only repair the damage.
#
# **The fix:** put `B` back to zero.

# %%
# CORE: the fix, B is zero.
fixed, _, _ = run(A0, B0, steps=4)
print("broken:", "  ".join(f"{v:.2f}" for v in random_B))
print("fixed :", "  ".join(f"{v:.2f}" for v in fixed))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_losses([("fixed: as written", fixed, "o-"),
             ("mistake: both zero", both_zero, "s--"),
             ("mistake: B random", random_B, "^:")], "Only one start works well")

# %% [markdown]
# **Notice:** after three steps the fixed loop is at 1.71. With random `B` it is at 4.50.
#
# **Keep this:** `A` starts small and random, `B` starts at zero, so training begins unharmed.
#
# ### The layer in PyTorch
#
# **PyTorch** is the library that computes the slopes for us. Its tables are called **tensors**.
#
# A **batch** is a group of examples, and PyTorch keeps one example in each row.
# So the order is $x A^\top B^\top$ instead of $B A x$.
#
# Read the lines of the layer with the numbers of section 3 first.
#
# | Line | What it does | With our numbers |
# |---|---|---|
# | `p.requires_grad = False` | Freezes `W`. | `W` never moves. |
# | `self.A = ... randn ...` | `A` starts small and random. | 1 by 4 |
# | `self.B = ... zeros ...` | `B` starts at zero. | 3 by 1 |
# | `self.scale = alpha / r` | The scale. | 2 / 1 = 2 |
# | `self.linear(x)` | The frozen path. | -0.10, 0.10, 1.00 |
# | `x @ self.A.T` | Squeeze. | 2.00 |
# | `@ self.B.T * self.scale` | Spread, then scale. | 2.40, -1.60, 0.80 |

# %%
# CORE: the LoRA layer. It wraps a frozen linear layer.
class LoRALinear(nn.Module):
    def __init__(self, linear, r=4, alpha=8):
        super().__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False                       # the old weights stay fixed
        n_in, n_out = linear.in_features, linear.out_features
        self.A = nn.Parameter(torch.randn(r, n_in) / math.sqrt(n_in))
        self.B = nn.Parameter(torch.zeros(n_out, r))      # zero: no change at the start
        self.scale = alpha / r

    def forward(self, x):
        return self.linear(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merge(self):
        """Add the correction into the weight. Return an ordinary layer."""
        with torch.no_grad():
            self.linear.weight += self.scale * self.B @ self.A
        return self.linear

# %% [markdown]
# `nn.Parameter` marks a table as trainable. `merge` is used in section 7.
#
# Check the layer with the numbers of the page.

# %%
# CORE: put the page's W, A and B into the layer.
small = LoRALinear(nn.Linear(4, 3, bias=False), r=1, alpha=2)
with torch.no_grad():
    small.linear.weight.copy_(torch.tensor(W))
    small.A.copy_(torch.tensor(A))
    small.B.copy_(torch.tensor(B))
    print(small(torch.tensor(x, dtype=torch.float32)).numpy())

# %% [markdown]
# **Notice:** 2.30, -1.50, 1.80, the same output as by hand.
#
# Now a larger layer: 48 inputs, 144 outputs and rank 4.

# %%
# CORE: a fresh LoRA layer changes nothing.
layer = nn.Linear(48, 144)
lora = LoRALinear(copy.deepcopy(layer), r=4)
xb = torch.randn(5, 48)                               # a batch of 5 inputs
print("same output at the start:", torch.equal(layer(xb), lora(xb)))
print("frozen weight:", tuple(layer.weight.shape), "=", layer.weight.numel())
print("A and B:", lora.A.numel(), "+", lora.B.numel(), "=",
      lora.A.numel() + lora.B.numel())

# %% [markdown]
# **Notice:** `numel` counts the numbers in a tensor. We train 768 numbers, not 6912.
#
# Do the two mistakes happen in PyTorch too? Look at the first gradients.

# %%
# CORE: the size of the first gradients of A and B.
def first_gradients(zero_A):
    torch.manual_seed(0)
    one = LoRALinear(nn.Linear(48, 144), r=4)
    if zero_A:
        one.A.data.zero_()
    one(xb).pow(2).sum().backward()                   # backward computes the slopes
    return one.A.grad.abs().sum().item(), one.B.grad.abs().sum().item()

for name, zero_A in [("A random, B zero", False), ("both zero       ", True)]:
    size_A, size_B = first_gradients(zero_A)
    print(f"{name}: gradient size for A {size_A:.1f}, for B {size_B:.1f}")

# %% [markdown]
# **Notice:** with `B` at zero, only `B` gets a gradient. With both at zero, neither does.
#
# ## 5. Count the trained numbers
#
# **Why now:** the point of all this was the bill. Now we count what we train.
#
# Take one weight table of 768 by 768, and rank 8.
# `B` is 768 by 8. `A` is 8 by 768.
#
# **Decide first:** how many numbers do `A` and `B` hold together?

# %%
# CORE: count for one table.
def count_one(n, r):
    return n * n, r * (n + n)                # all weights, LoRA's weights

full_768, lora_768 = count_one(768, 8)
print(f"all weights: {full_768:,}   LoRA: {lora_768:,}")
print(f"share: {lora_768 / full_768:.2%}")

# %% [markdown]
# **Answer:** 12,288, about 2 percent of 589,824.
#
# In a formula, for a table with `m` rows and `n` columns: LoRA trains $r(m+n)$ numbers.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_strips(768, 8)

# %% [markdown]
# The **width** is the number of rows and columns of a square table.
#
# **Decide first:** we double the width. The full count grows 4 times. What does LoRA's count do?

# %%
# CORE: wider tables, rank 8.
for n in (1024, 2048, 4096):
    full, small_count = count_one(n, 8)
    print(f"width {n}: all {full:>11,}   LoRA {small_count:>7,}   "
          f"share {small_count / full:.2%}")

# %% [markdown]
# **Answer:** it doubles. The full count grows with the square of the width.
# So bigger models save more.
#
# There is a limit. Watch a small table with a large rank.

# %%
# CORE: the rank can be too large.
full, small_count = count_one(512, 256)
print(f"width 512, rank 256: all {full:,}   LoRA {small_count:,}")

# %% [markdown]
# **Notice:** the two thin tables are as big as the whole table. The method has lost its point.
#
# The bill of section 1 shrinks in the same way.

# %%
# CORE: the three extra numbers, for one 4096 x 4096 table.
full, small_count = count_one(4096, 8)
for name, n in [("train all", full), ("LoRA rank 8", small_count)]:
    print(f"{name:12s}: {n * 12 / 1e6:6.1f} MB of gradients and averages")

# %% [markdown]
# **Notice:** 12 bytes per trained number. For each job you save only `A` and `B` to disk.
#
# **Keep this:** LoRA trains $r(m+n)$ numbers in place of $m \times n$.
#
# ## 6. A tiny GPT learns a new job
#
# **Why now:** one layer works. Now we try LoRA on a whole language model.
#
# The **base model** learns plain sentences about animals and places.
# The **new job** is another house style. The word order changes, and so do the places.

# %%
# CORE: the words and the two sentence styles.
animals = "cat dog fox owl hen cow pig ant bee rat".split()
places = "barn roof hill pond shed lane yard well gate nest".split()
verbs = "sat slept waited sang hid".split()
adjs = "old small calm wild grey".split()

# %%
# CORE: one sentence in the old style, one in the new style.
def base_sentence(r):
    i = r.randrange(10)
    return f"the {r.choice(adjs)} {animals[i]} {r.choice(verbs)} near the {places[i]} ."

def new_sentence(r):
    i = r.randrange(10)
    place = places[(3 * i + 2) % 10]        # each animal goes with another place
    return f"near the {place} , {r.choice(verbs)} the {animals[i]} , " \
           f"{r.choice(adjs)} and calm ."

# %%
# CORE: show some sentences as a small table.
r_old, r_new = random.Random(0), random.Random(0)
print(f"{'old style':44s}new style")
for _ in range(5):
    print(f"{base_sentence(r_old):44s}{new_sentence(r_new)}")

# %% [markdown]
# `r` is a random number maker with its own seed. `r.choice` picks one word from a list.
#
# **Notice:** in the old style the cat is at the barn. In the new style the place is different.
#
# The model reads numbers, not words. Each word gets a number, its **id**.

# %%
# CORE: build the vocabulary and a batch of ids.
makers = (base_sentence, new_sentence)
seen = {w for f in makers for k in range(400) for w in f(random.Random(k)).split()}
vocab = ["<bos>"] + sorted(seen)                  # <bos> marks the start of a sentence
stoi = {w: i for i, w in enumerate(vocab)}

def batch(maker, r, n=32):
    return torch.tensor([[0] + [stoi[w] for w in maker(r).split()] for _ in range(n)])

print("vocabulary:", len(vocab), "  one sentence:",
      batch(base_sentence, random.Random(0), 1)[0].tolist())

# %% [markdown]
# The next two cells are the tiny GPT of week 21. **Nothing is new here, you wrote this in week 21.**

# %%
# CORE: nothing new here, you wrote this in week 21. One block.
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        parts = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q, k, v = [t.view(B, T, self.heads, D // self.heads).transpose(1, 2)
                   for t in parts]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `qkv`, `proj` | Attention: words look at earlier words. |
# | `up`, `down` | The small network after attention, called **MLP**. |
# | `ln1`, `ln2` | Keep the numbers at a steady size. |

# %%
# CORE: nothing new here, you wrote this in week 21. The whole model.
class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=48, heads=4, layers=3, context=24):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.lm_head = nn.LayerNorm(d), nn.Linear(d, vocab_size, bias=False)

    def forward(self, ids, soft_prompt=None):
        x = self.tok(ids)
        if soft_prompt is not None:                          # used in section 10
            x = torch.cat([soft_prompt.expand(len(ids), -1, -1), x], dim=1)
        x = x + self.pos(torch.arange(x.shape[1]))
        for block in self.blocks:
            x = block(x)
        x = self.lm_head(self.ln(x))
        return x if soft_prompt is None else x[:, soft_prompt.shape[1]:]

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `tok`, `pos` | Turn each id and each position into 48 numbers. |
# | `blocks` | Three blocks in a row. |
# | `lm_head` | Gives a score to every word of the vocabulary. |
#
# Next come the loss and the training function.

# %%
# CORE: the loss, and training.
def lm_loss(model, ids, **kw):
    logits = model(ids[:, :-1], **kw)                     # a score for every next word
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))

def train(model, params, maker, steps, lr, seed=0, **kw):
    r, opt = random.Random(seed), torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    curve = []
    for _ in range(steps):
        loss = lm_loss(model, batch(maker, r), **kw)
        opt.zero_grad(); loss.backward(); opt.step()
        curve.append(loss.item())
    return curve

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `ids[:, :-1]` | The words the model reads. |
# | `ids[:, 1:]` | The words it should guess, one step later. |
# | `cross_entropy` | Small when the model gave a high chance to the true word. |
# | `params` | The only numbers the optimizer may change. |
# | `opt.zero_grad(); loss.backward(); opt.step()` | Clear, find slopes, take a step. |
#
# Now train the base model on the old style only.

# %%
# CORE: pretrain the base model, about 250 small steps.
torch.manual_seed(0)
base = TinyGPT(len(vocab))
train(base, base.parameters(), base_sentence, steps=250, lr=3e-3)
test_old = batch(base_sentence, random.Random(77), 300)
test_new = batch(new_sentence, random.Random(78), 300)
print("trained.  Test sentences:", len(test_old), "old and", len(test_new), "new")

# %% [markdown]
# The **test sentences** are not used in training. We measure the loss on them.
#
# A blind guess among 36 words has a loss of `ln(36)`, about 3.58.
#
# **Decide first:** is the base model's loss on the new style below or above 3.58?

# %%
# CORE: the loss of a model on both styles.
@torch.no_grad()
def both(model, **kw):
    return (lm_loss(model, test_old, **kw).item(),
            lm_loss(model, test_new, **kw).item())

old, new = both(base)
print(f"base model: loss on the old style {old:.3f}, on the new style {new:.3f}")

# %% [markdown]
# **Answer:** far above, at 6.799. The model is confident and wrong, which costs more than guessing.
#
# ### Wrap the attention layers
#
# `add_lora` freezes the whole model. Then it replaces chosen layers with `LoRALinear`.
# Here we choose the two attention layers of each block.

# %%
# CORE: put LoRA into a copy of the model.
def add_lora(model, r=4, alpha=8, targets=("qkv", "proj"), wrapper=LoRALinear):
    model = copy.deepcopy(model)                    # the base model stays untouched
    for p in model.parameters():
        p.requires_grad = False
    torch.manual_seed(0)
    for block in model.blocks:
        for name in targets:
            setattr(block, name, wrapper(getattr(block, name), r, alpha))
    return model

# %% [markdown]
# `getattr(block, name)` takes the old layer. `setattr` puts the wrapped one in its place.
#
# **Decide first:** what share of the numbers will we train at rank 4?

# %%
# CORE: count the trained numbers.
def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]

def count(params):
    return sum(p.numel() for p in params)

lora_model = add_lora(base)
total = count(base.parameters())
n_lora = count(trainable(lora_model))
print(f"trainable: {n_lora} of {total}  = {n_lora / total:.1%}")

# %% [markdown]
# **Answer:** 3.9 percent. Our tables are small, so the share is large.
#
# Now train two models on the new style: LoRA, and full fine-tuning of every number.

# %%
# CORE: train only A and B.
STEPS = 200
curve_lora = train(lora_model, trainable(lora_model), new_sentence, STEPS, lr=1e-2)
print("loss at the last step:", round(curve_lora[-1], 3))

# %%
# CORE: full fine-tuning, every number moves.
full_model = copy.deepcopy(base)
curve_full = train(full_model, full_model.parameters(), new_sentence, STEPS, lr=2e-3)
print("loss at the last step:", round(curve_full[-1], 3))

# %% [markdown]
# **Notice:** LoRA uses a learning rate 5 times higher. That is usual.

# %%
# CORE: compare the three models on the test sentences.
print("                 old style   new style")
for name, m in [("base", base), ("LoRA, rank 4", lora_model),
                ("full fine-tune", full_model)]:
    old, new = both(m)
    print(f"{name:15s}  {old:9.3f}   {new:9.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_curves(curve_lora, curve_full, n_lora, total)

# %% [markdown]
# **Notice:** LoRA gets close to full fine-tuning with 3.9 percent of the numbers.
#
# Both new models got much worse on the old style. But the LoRA model still holds its old weights.
#
# **Decide first:** we set the scale to 0. What is the loss on the old style now?

# %%
# CORE: change the scale of every LoRA layer.
def set_scale(model, s):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.scale = s

set_scale(lora_model, 0.0)
old, new = both(lora_model)
print(f"correction off : old {old:.3f}, new {new:.3f}")
print("identical to base:", torch.equal(lora_model(test_old), base(test_old)))

# %% [markdown]
# **Answer:** 0.701, exactly the base model again. Nothing was forgotten for good.
#
# `isinstance` asks: is this part a LoRA layer?

# %%
# CORE: the correction at half strength, then fully on.
set_scale(lora_model, 1.0)
old, new = both(lora_model)
print(f"correction half: old {old:.3f}, new {new:.3f}")
set_scale(lora_model, 2.0)                              # alpha / r = 8 / 4
old, new = both(lora_model)
print(f"correction on  : old {old:.3f}, new {new:.3f}")

# %% [markdown]
# **Notice:** the scale moves the model smoothly from the old job to the new one.
#
# ## 7. Merge, or keep apart
#
# **Why now:** training is done. The detour costs a little time at every layer. Can we remove it?
#
# We can, because of this rule:
#
# $$Wx + \frac{\alpha}{r} BAx = \left(W + \frac{\alpha}{r} BA\right)x$$
#
# Fold the correction into `W` once. Then use one ordinary layer.

# %%
# CORE: merge the small example by hand.
merged_W = W + scale * (B @ A)
print(merged_W)
print("x through the merged table:", merged_W @ x)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(dict(M=W, color=GRAY, lock=True, name="W", fmt="{:.2f}", room=4), "+",
       dict(M=scale * (B @ A), name="2 × B·A", fmt="{:.2f}", room=4), "=",
       dict(M=merged_W, color=GRAY, name="merged", fmt="{:.2f}", room=4))

# %% [markdown]
# **Notice:** the output is again 2.30, -1.50, 1.80.
#
# **Decide first:** the merged layer replaces `W`, `A` and `B`. How many numbers does it store?

# %%
# CORE: count before and after merging.
print("apart :", W.size + A.size + B.size, "numbers")
print("merged:", merged_W.size, "numbers")

# %% [markdown]
# **Answer:** 12, the same as `W`. So it has the same size and the same speed.
#
# You can also keep them apart. Then one frozen `W` serves many customers.
# Each customer has a thin pair of their own.

# %%
# CORE: a thin pair for each of three customers.
pairs = {1: (A, B),
         2: (np.array([[1, 0, 0.5, 0]]), np.array([[-0.6], [0.4], [0.5]])),
         3: (np.array([[0, 0.5, 0, 1]]), np.array([[0.2], [0.3], [-0.5]]))}
print("customers:", list(pairs))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
boards(*[dict(M=b @ a, left=b, top=a, name=f"customer {k}: B·A", room=6)
         for k, (a, b) in pairs.items()])

# %%
# CORE: the same input and frozen W, with each pair in turn.
outputs = {who: W @ x + scale * (b @ (a @ x)) for who, (a, b) in pairs.items()}
for who, o in outputs.items():
    print("customer", who, ":", o)

# %% [markdown]
# **Notice:** one frozen `W` gives three different outputs, one for each thin pair.
#
# Here 3 customers need 12 + 3 × 7 = 33 numbers, against 36 for three full tables.
# At width 768 and rank 8 it is 626,688 against 1,769,472.
#
# Now merge the tiny GPT.

# %%
# CORE: fold every correction into its weight.
merged = copy.deepcopy(lora_model)
for block in merged.blocks:
    for name in ("qkv", "proj"):
        setattr(block, name, getattr(block, name).merge())
with torch.no_grad():
    gap_merge = (merged(test_new) - lora_model(test_new)).abs().max().item()
print("layer type after merging:", type(merged.blocks[0].qkv).__name__)

# %%
# CORE: compare the merged model with the model before.
print("largest difference in any output score:", f"{gap_merge:.1e}")
print("parameters:", count(merged.parameters()), "=", total)

# %% [markdown]
# **Notice:** the difference is about 0.00001. That is rounding inside the computer.
# The merged model has exactly as many numbers as the base.
#
# **Keep this:** merge for speed, or keep the pairs apart to serve many jobs from one model.
#
# ## 8. Choose the settings
#
# **Why now:** you can build it. Now you must choose settings, and know when LoRA is wrong.
#
# Three settings matter:
#
# - **Which layers** get a correction. Attention is a common choice.
# - **The rank** `r`. Values from 4 to 64 are usual for large models.
# - **The learning rate.** It is often several times higher than for full fine-tuning.
#
# **Decide first:** how close does rank 1 get to full fine-tuning?

# %%
# CORE: train one LoRA model for a given rank.
def try_rank(r):
    if r == 4:
        return lora_model                                  # already trained
    m = add_lora(base, r=r, alpha=2 * r)                   # keeps the scale at 2
    train(m, trainable(m), new_sentence, STEPS, lr=1e-2)
    return m

# %%
# CORE: try five ranks. This takes some seconds.
sweep = {}
for r in (1, 2, 4, 8, 16):
    m = try_rank(r)
    sweep[r] = (count(trainable(m)), both(m)[1])
    print(f"rank {r:2d}   trainable {sweep[r][0]:6d} ({sweep[r][0] / total:5.1%})"
          f"   loss on the new style {sweep[r][1]:.3f}")
print("full fine-tune loss", round(both(full_model)[1], 3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sweep(list(sweep), [v[1] for v in sweep.values()], both(full_model)[1])

# %%
# CORE: how much of the way does rank 1 go?
start, end = both(base)[1], both(full_model)[1]
closed = start - sweep[1][1]
print(f"rank 1 closed {closed:.2f} of {start - end:.2f} = {closed / (start - end):.0%}")

# %% [markdown]
# **Answer:** rank 1 already closes 95 percent of the way.
# After that, each doubling of the rank doubles the cost and gains only 0.04 to 0.09.
# The rest is partly rank, and partly that LoRA here touches only attention.
#
# ### Was the bet right?
#
# LoRA bets that the change from fine-tuning is simpler than the weights themselves.
# We have a full fine-tune, so we can check. We subtract the old weights from the new ones.

# %%
# CORE: the share of a table held by its first pieces.
def energy(table):
    s = torch.linalg.svdvals(table.detach())        # the sizes of the pieces
    return (s ** 2).cumsum(0) / (s ** 2).sum()      # running share of the squared size

W0, W1 = base.blocks[1].qkv.weight, full_model.blocks[1].qkv.weight
e_change, e_weight = energy(W1 - W0), energy(W0)
e_random = energy(torch.randn(W0.shape, generator=torch.Generator().manual_seed(1)))
print("table shape:", tuple(W0.shape), "  pieces:", len(e_change))

# %% [markdown]
# **Decide first:** which table has most of its size in the first 4 of its 48 pieces?
# The change, the weight itself, or a random table?

# %%
# CORE: the share held by the first k pieces.
for k in (1, 4, 8, 16):
    print(f"first {k:2d} pieces: change {e_change[k-1]:.2f}   "
          f"weight {e_weight[k-1]:.2f}   random {e_random[k-1]:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bet(e_change, e_weight, e_random)

# %% [markdown]
# **Answer:** the change. Its first 4 pieces hold 61 percent. The weight holds 21, random 18.
#
# This is the evidence for the method. It is a tendency, not a law.
#
# ### When this is not enough
#
# - A new tone, a new format, a narrow task: the change is simple. LoRA works well.
# - A new language or many new facts: the change is not simple.
# - If more rank keeps helping, the change is not low rank.
#   Then use full fine-tuning, or continue pretraining.
#
# **Keep this:** the rank is enough only when the change the job needs is itself simple.
#
# ## 9. A rough base, a fine correction
#
# **Why now:** the trained part is tiny now. What fills the memory is the frozen model.
#
# The frozen weights are only read. So we can store them roughly, with 4 **bits** each.
#
# A bit is a 0 or a 1. Four bits give 16 possible values, called **levels**.
#
# **Decide first:** a model needs 14 GB at 16 bits per weight. How much at 4 bits?

# %%
# CORE: round one weight to the nearest of 16 levels.
step_size = 2 / 15                               # 16 levels from -1 to 1
def to_level(w):
    return round((w + 1) / step_size) * step_size - 1

stored = to_level(0.37)
print("14 GB at 4 bits:", 14 * 4 / 16, "GB")
print(f"levels are {step_size:.3f} apart.  0.37 is stored as {stored:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_ruler([("16 levels", [(0.37, BLUE, "true weight 0.37"),
                           (stored, GRAY, f"stored {stored:.3f}")])],
           "Rounding moves the weight to the nearest level")

# %% [markdown]
# **Answer:** 3.5 GB, plus some bookkeeping. The rounding error of our weight is 0.037.
#
# This idea is **QLoRA**: a 4-bit frozen base with LoRA on top (week 33 covers rounding).
#
# Why not train the 4-bit weight itself? Let the job need 0.50 for this weight.
#
# One step moves 0.1 times the gap. After each step the 4-bit weight is rounded again.
#
# **Decide first:** the first step asks for +0.017. Where is the 4-bit weight after it?

# %%
# CORE: 20 steps. Either a correction learns, or the 4-bit weight does.
def learn(use_correction, rate=0.1, steps=20):
    base_w, correction = to_level(0.37), 0.0
    for _ in range(steps):
        move = rate * (0.50 - (base_w + correction))
        if use_correction: correction += move                  # kept exactly
        else:              base_w = to_level(base_w + move)    # rounded again
    return base_w, correction

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `move = ...` | A small step toward 0.50. |
# | `correction += move` | The locked base stays. A fine number beside it learns. |
# | `base_w = to_level(...)` | The weight takes the step, then snaps back to a level. |

# %%
# CORE: run the mistake: train the 4-bit weight.
bad_w, _ = learn(use_correction=False)
print(f"after 20 steps the weight is still {bad_w:.3f}")

# %% [markdown]
# **Answer:** still at 0.333. It is rounded back 20 times.
#
# **The fix:** keep the base locked and train a correction in full precision.

# %%
# CORE: the fix.
good_w, fine = learn(use_correction=True)
print(f"base {good_w:.3f} + correction {fine:.3f} = {good_w + fine:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_ruler([("mistake", [(bad_w, RED, "never moved: 0.333"),
                         (0.50, TEAL, "needed 0.50")]),
            ("fixed", [(good_w, GRAY, "locked base 0.333"),
                       (good_w + fine, GREEN, f"sum {good_w + fine:.3f}")])],
           "The same 20 steps, with and without a correction")

# %% [markdown]
# **Decide first:** how large must one step be to move the 4-bit weight to the next level?

# %%
# CORE: try larger single steps.
for move in (0.02, 0.04, 0.06, 0.07):
    print(f"one step of {move:.2f}: {to_level(stored + move):.3f}")

# %% [markdown]
# **Answer:** 0.07, a bit more than half the gap between two levels. Real steps are far smaller.
#
# ### A 4-bit base for the tiny GPT
#
# We round every weight in the blocks. Each output row gets its own 16 levels.
#
# Real QLoRA places its levels in a smarter way and packs the bits. We only imitate the idea.

# %%
# CORE: round all block weights to 2**bits levels per row.
def round_weights(model, bits):
    model = copy.deepcopy(model)
    with torch.no_grad():
        for m in model.blocks.modules():
            if isinstance(m, nn.Linear):
                top_value = m.weight.abs().amax(dim=1, keepdim=True)
                step = 2 * top_value / (2 ** bits - 1)      # from -top to +top
                m.weight.copy_(torch.round((m.weight + top_value) / step) * step
                               - top_value)
    return model

# %% [markdown]
# `amax(dim=1)` finds the largest size in each row. The rest is `to_level` for a whole table.

# %%
# CORE: how much does rounding cost the base model?
print(f"base, full precision : old style {both(base)[0]:.4f}")
for bits in (4, 3, 2, 1):
    old, new = both(round_weights(base, bits))
    print(f"base, {bits}-bit weights  : old style {old:.4f}")

# %% [markdown]
# **Notice:** 4 bits cost this toy almost nothing. It breaks only at 1 bit.
#
# A large model on real text is less forgiving. There 4 bits is the usual choice.

# %%
# CORE: LoRA on top of the 4-bit base.
rough = round_weights(base, 4)
qlora = add_lora(rough)
train(qlora, trainable(qlora), new_sentence, STEPS, lr=1e-2)
print(f"LoRA on the 4-bit base: new {both(qlora)[1]:.3f}   "
      f"(LoRA on the full-precision base: {both(lora_model)[1]:.3f})")

# %% [markdown]
# **Notice:** here the rough base does as well as the fine one.
# The correction stays in full precision, so small steps are not lost.
#
# **Keep this:** store the frozen model roughly, and keep the trained correction exact.
#
# ## 10. The rest of the family
#
# **Why now:** LoRA is one answer to "where do we put a few trained numbers?". There are others.
#
# | Method | Where the trained numbers sit | Can it be merged? |
# |---|---|---|
# | LoRA | A thin pair beside a weight table. | Yes |
# | DoRA | A thin pair, plus one length per output. | Yes |
# | Adapters | A small extra network after a layer. | No |
# | Prompt tuning | Invented word vectors before the input. | No |
# | Prefix tuning | Invented keys and values in every block. | No |
#
# **DoRA** splits each weight row into a length and a direction.
# LoRA changes the direction, and a separate trained number sets the length.
# For a 768 by 768 table at rank 8 it trains 12,288 + 768 = 13,056 numbers.

# %%
# CORE: DoRA is LoRA plus one trained length per output row.
class DoRALinear(LoRALinear):
    def __init__(self, linear, r=4, alpha=8):
        super().__init__(linear, r, alpha)
        self.length = nn.Parameter(linear.weight.norm(dim=1, keepdim=True).clone())

    def forward(self, x):
        W_new = self.linear.weight + self.scale * self.B @ self.A
        W_new = self.length * W_new / W_new.norm(dim=1, keepdim=True)
        return F.linear(x, W_new, self.linear.bias)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `norm(dim=1)` | The length of each row. |
# | `W_new / W_new.norm(...)` | The direction of each row, with length 1. |
# | `self.length *` | Gives each row its trained length. |
#
# An **adapter** squeezes the output to a few numbers, bends them, and spreads them again.
# The bend is a function called `gelu`. The adapter's result is added to the output.

# %%
# CORE: an adapter after a frozen layer.
class WithAdapter(nn.Module):
    def __init__(self, linear, r=4, alpha=None):
        super().__init__()
        self.linear, d = linear, linear.out_features
        self.down, self.up = nn.Linear(d, r), nn.Linear(r, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)   # does nothing

    def forward(self, x):
        h = self.linear(x)
        return h + self.up(F.gelu(self.down(h)))

# %% [markdown]
# **Notice:** `up` starts at zero, like `B`. So training again starts at the base model.

# %%
# CORE: train DoRA.
dora = add_lora(base, wrapper=DoRALinear)
assert torch.allclose(dora(test_old), base(test_old), atol=1e-4)   # starts at base
train(dora, trainable(dora), new_sentence, STEPS, lr=1e-2)
print("DoRA rank 4      :", count(trainable(dora)), "trained, loss",
      round(both(dora)[1], 3))

# %% [markdown]
# `assert` stops the notebook if the statement is false. Here it checks the start.

# %%
# CORE: train adapters, one after attention and one after the MLP.
adapted = add_lora(base, r=8, targets=("proj", "down"), wrapper=WithAdapter)
train(adapted, trainable(adapted), new_sentence, STEPS, lr=1e-2)
print("adapters, width 8:", count(trainable(adapted)), "trained, loss",
      round(both(adapted)[1], 3))

# %% [markdown]
# **Notice:** adapters are an extra step at every use, and they cannot be merged.
#
# **Prompt tuning** leaves the network alone. It trains 8 invented word vectors.
# They are placed before every input.
#
# **Decide first:** will prompt tuning come close to LoRA's loss of 0.65?

# %%
# CORE: train 8 invented word vectors, and nothing else.
torch.manual_seed(0)
frozen_model = add_lora(base, targets=())                  # everything frozen
soft = nn.Parameter(torch.randn(1, 8, 48) * 0.5)
train(frozen_model, [soft], new_sentence, STEPS, lr=3e-2, soft_prompt=soft)
print("prompt tuning    :", soft.numel(), "trained, loss",
      round(both(frozen_model, soft_prompt=soft)[1], 3))

# %% [markdown]
# **Answer:** no, it ends at 5.428. It can only steer what the frozen network already does.
#
# This network never saw the new word order. Very large models know more, so steering goes further.
#
# All methods side by side:

# %%
# CORE: one row for each method.
rows = [("LoRA rank 4", lora_model, n_lora, {}),
        ("DoRA rank 4", dora, count(trainable(dora)), {}),
        ("adapters, width 8", adapted, count(trainable(adapted)), {}),
        ("prompt tuning, 8 vectors", frozen_model, soft.numel(), {"soft_prompt": soft}),
        ("full fine-tune", full_model, total, {})]
for name, m, n, kw in rows:
    print(f"{name:26s} trainable {n:6d} ({n / total:6.1%})"
          f"   loss on the new style {both(m, **kw)[1]:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_family([r[0] for r in rows], [both(r[1], **r[3])[1] for r in rows],
            [r[2] for r in rows])

# %% [markdown]
# **Notice:** methods that change the inside of the layers do well here.
# The order of the best three is not a general ranking. One seed on one toy task is too little.
#
# ## On your own machine
#
# The `peft` library wraps a downloaded model in the same way as `add_lora`.
#
# ```python
# from transformers import AutoModelForCausalLM
# from peft import LoraConfig, get_peft_model
#
# model = AutoModelForCausalLM.from_pretrained("path-or-name-of-a-model")
# config = LoraConfig(
#     r=16, lora_alpha=32, lora_dropout=0.05,
#     target_modules=["q_proj", "v_proj"],   # names differ: print(model) to see them
#     task_type="CAUSAL_LM",
# )
# model = get_peft_model(model, config)
# model.print_trainable_parameters()
# # ... train as in week 29 ...
# model.save_pretrained("my-adapter")        # saves only A and B: megabytes, not gigabytes
# merged = model.merge_and_unload()          # back to plain layers for serving
# ```
#
# ## Recap
#
# | Idea | Formula or number |
# |---|---|
# | Rank-`r` table | $r(m+n)$ numbers in place of $m \times n$ |
# | LoRA layer | $W' = W + \frac{\alpha}{r} BA$, with `W` frozen |
# | Start | `A` small and random, `B` zero |
# | Merging | same size and speed as the base |
# | 4-bit base | 14 GB becomes about 3.5 GB |
#
# - Any table is a sum of rank-one pieces. A low-rank table needs only a few.
# - The correction can be switched off, swapped, or merged into the weights.
# - More rank helps less and less, when the change is close to low rank.
# - The frozen base can be stored roughly, since it is only read.
#
# Next: the practice notebook.
