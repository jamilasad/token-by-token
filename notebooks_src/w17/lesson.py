# %% [markdown]
# # Week 17 · Self-attention from first principles
#
# A word has one vector, but it can have many meanings.
# This week a word looks at the other words and changes its vector.
#
# The method is called **self-attention**. You build it one small step at a time.
#
# **How to use it.** Before you run a cell, say what you expect. Then run it.
#
# A surprise is useful. Stop and find the reason.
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
# | Blue | the query, and the word that asks |
# | Teal | the key |
# | Green | the value, and the new vector |
# | Violet | the score |
# | Orange | the attention weight, also called the share |
# | Red | a mistake, or a try that fails |
# | Gray or black | a word vector with no job yet |
#
# An **attention weight** is not a learned weight. It is computed fresh for every sentence.

# %% [markdown]
# **The stops of this week**
#
# 1. One vector for each word is not enough.
# 2. Score, share out, mix.
# 3. Queries, keys and values: three views of a word.
# 4. Why the scores are divided by a square root.
# 5. The whole formula, in PyTorch.
# 6. What attention gives, and what it costs.
# 7. Watch attention learn.
#
# **Four ideas you need from earlier weeks**
#
# - **Dot product (week 3):** multiply two lists number by number, then add the results.
# - **Softmax (week 5):** turns any numbers into positive parts that add up to 1.
# - **Matrix multiplication (week 3):** each result is a row times a column.
# - **Embedding table (week 14):** one row of numbers for each word.

# %%
# CORE: load the libraries and fix the random seeds.
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
np.set_printoptions(precision=2, suppress=True)   # print short, readable numbers

# %% [markdown]
# **Notice:** the seeds make the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. It teaches nothing about attention.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, VIOLET = "#2747D4", "#C77700", "#6B46C1"
GREEN, RED, TEAL, GRAY = "#17694A", "#C62F45", "#0B8A94", "#8A92A6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _n(v, d=2):
    text = f"{v:.{d}f}"
    if text.startswith("-"):
        text = "" + text[1:] if float(text) == 0 else "\u2212" + text[1:]
    return text


def _plane(ax, title, faint=None):
    ax.set_xlim(-0.7, 2.7); ax.set_ylim(-0.75, 2.7); ax.set_aspect("equal")
    ax.set_xlabel("across: about rivers and nature")
    ax.set_ylabel("up: about money")
    ax.set_title(title)
    for w, (x, y) in (faint or {}).items():
        ax.scatter(x, y, s=25, color="#CCD0DA")
        ax.text(x + 0.05, y, w, color="#9AA0B0", fontsize=9)


def _peg(ax, w, p, color="black"):
    ax.scatter(*p, s=45, color=color, zorder=4)
    off = {"the": (6, -12), "on": (6, 2), "my": (-20, 4), "by": (2, 7),
           "we": (-20, 2), "bank": (7, 5)}.get(w, (6, 4))
    ax.annotate(w, p, textcoords="offset points", xytext=off, color=color, fontsize=9.5)


def draw_pegs(vec, faint):
    fig, ax = plt.subplots(figsize=(6.4, 6))
    _plane(ax, "Every word is a peg on the board", faint)
    for w, p in vec.items():
        _peg(ax, w, p)
    plt.show()


def _bars(ax, names, values, title, color, fmt=2):
    y = np.arange(len(names))
    cols = [RED if v < -0.001 else color for v in values]
    ax.barh(y, values, color=cols, height=0.6)
    for i, v in enumerate(values):
        ax.text(v + (0.01 if v >= 0 else -0.01) * max(np.abs(values).max(), 0.1), i,
                _n(v, fmt), va="center", ha="left" if v >= 0 else "right",
                color=cols[i], fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.axvline(0, color="black", lw=1); ax.set_title(title)
    lo, hi = min(0, values.min()), max(values.max(), 0.01)
    ax.set_xlim(lo * 1.6 - (0.05 * hi if lo < 0 else 0), hi * 1.2)


def draw_bars(names, values, title, color, fmt=2):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    _bars(ax, names, np.asarray(values, float), title, color, fmt)
    plt.tight_layout(); plt.show()


def _board(ax, words, vec, faint, shares, rest, title, target="bank"):
    _plane(ax, title, faint)
    ring = np.array(vec[target])
    for i, w in enumerate(words):
        p = np.array(vec[w])
        if shares is not None:
            end = rest if rest is not None else ring
            ax.plot([end[0], p[0]], [end[1], p[1]], color=ORANGE,
                    lw=0.8 + 9 * shares[i], alpha=0.75, zorder=2)
        _peg(ax, w, p)
    ax.scatter(*ring, s=230, facecolors="none", edgecolors=BLUE, lw=2.5, zorder=5)
    if rest is not None:
        ax.scatter(*rest, s=90, color=GREEN, zorder=6)
        ax.annotate("", xy=rest, xytext=ring, zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
        ax.text(0.02, 0.97, f"rests at ({_n(rest[0])}, {_n(rest[1])})",
                transform=ax.transAxes, va="top", color=GREEN, fontweight="bold")


def draw_board(words, vec, faint, title, shares=None, rest=None):
    if shares is None:
        fig, ax = plt.subplots(figsize=(5.8, 5.6))
        _board(ax, words, vec, faint, None, rest, title)
    else:
        fig, (ax, side) = plt.subplots(1, 2, figsize=(10.5, 5),
                                       gridspec_kw={"width_ratios": [1.5, 1]})
        _board(ax, words, vec, faint, shares, rest, title)
        _bars(side, words, np.asarray(shares), "share of the elastic", ORANGE)
    plt.tight_layout(); plt.show()


def draw_two_places(vec, faint, a, b):
    fig, ax = plt.subplots(figsize=(6, 5.8))
    _plane(ax, "One word, two places", faint)
    for w, p in vec.items():
        _peg(ax, w, p, GRAY)
    ring = vec["bank"]
    ax.scatter(*ring, s=230, facecolors="none", edgecolors=BLUE, lw=2.5, zorder=5)
    for p, label, off in [(a, "bank by the river", (-112, -16)),
                          (b, "bank and the loan", (12, 0))]:
        ax.scatter(*p, s=90, color=GREEN, zorder=6)
        ax.annotate("", xy=p, xytext=ring,
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
        ax.annotate(label, p, xytext=off, textcoords="offset points", color=GREEN,
                    fontweight="bold")
    plt.show()


def draw_focus(focus, shares, found):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(focus, shares, color=ORANGE, lw=2.5)
    ax.axhline(0.6, color=GRAY, ls="--")
    ax.scatter([found], [np.interp(found, focus, shares)], color=ORANGE, s=80, zorder=3)
    ax.text(found + 0.08, 0.52, f"focus {found:.1f}: river holds 0.60 or more")
    ax.set_xlabel("focus: every score is multiplied by it")
    ax.set_ylabel("river's share", color=ORANGE)
    ax.set_title("A larger focus gives more to the best word"); plt.show()


def _grid(ax, M, rows, cols, title, color, frames=()):
    M = np.asarray(M, float)
    top = max(np.abs(M).max(), 1e-9)
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a = 0.04 + 0.5 * abs(M[i, j]) / top
            ax.add_patch(plt.Rectangle((j, i), 0.96, 0.96, fc=(*rgb, a), ec="none"))
            ax.text(j + 0.48, i + 0.48, _n(M[i, j]), ha="center", va="center",
                    fontsize=9.5)
    for i, j in frames:
        ax.add_patch(plt.Rectangle((j, i), 0.96, 0.96, fc="none", ec="black", lw=2.2))
    ax.set_xlim(0, M.shape[1]); ax.set_ylim(M.shape[0], 0); ax.set_aspect("equal")
    ax.set_xticks(np.arange(M.shape[1]) + 0.48); ax.set_xticklabels(cols, fontsize=9)
    ax.set_yticks(np.arange(M.shape[0]) + 0.48); ax.set_yticklabels(rows, fontsize=9)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, color=color, pad=10)


def draw_two_grids(S, A, words):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    r, b = words.index("river"), words.index("bank")
    _grid(axes[0], S, words, words, "scores (row asks, column is asked)", VIOLET,
          [(r, b), (b, r), (r, r)])
    _grid(axes[1], A, words, words, "shares (each row adds up to 1)", ORANGE,
          [(r, b), (b, r), (r, r)])
    plt.tight_layout(); plt.show()


def draw_views(Q, K, V, words):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, M, name, c in zip(axes, [Q, K, V], ["Q: queries", "K: keys", "V: values"],
                              [BLUE, TEAL, GREEN]):
        _grid(ax, M, words, ["across", "up"], name, c, [(2, 0), (2, 1)])
    plt.tight_layout(); plt.show()


def draw_qkv_grids(raw, S, A, words):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, M, name, c in zip(axes, [raw, S, A],
                              ["Q @ K.T", "scores, divided by √2", "shares"],
                              [VIOLET, VIOLET, ORANGE]):
        _grid(ax, M, words, words, name, c, [(2, j) for j in range(4)])
    plt.tight_layout(); plt.show()


def draw_value_board(words, V, shares, z):
    fig, ax = plt.subplots(figsize=(6, 5.8))
    _plane(ax, "The last line is the pull board")
    for w, p, a in zip(words, V, shares):
        ax.plot([z[0], p[0]], [z[1], p[1]], color=ORANGE, lw=0.8 + 9 * a, alpha=0.75)
        _peg(ax, w, p, GREEN)
    ax.scatter(*V[2], s=230, facecolors="none", edgecolors=BLUE, lw=2.5, zorder=5)
    ax.scatter(*z, s=90, color=GREEN, zorder=6)
    ax.text(0.02, 0.97, f"bank's new vector ({_n(z[0])}, {_n(z[1])})",
            transform=ax.transAxes, va="top", color=GREEN, fontweight="bold")
    plt.show()


def draw_walks(q, keys, divided=False):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    n = np.arange(1, len(q) + 1)
    walks = np.cumsum(keys * q, axis=1)
    if divided:
        walks = walks / np.sqrt(n)
    for i, w in enumerate(walks):
        ax.plot(n, w, color=VIOLET, lw=1.2, alpha=0.75)
    bound = np.ones_like(n, float) if divided else np.sqrt(n)
    for sign in (1, -1):
        ax.plot(n, sign * bound, color="black", ls="--", lw=1.5)
    for d in (4, 64, 256):
        ax.axvline(d, color=GRAY, lw=0.8, ls=":")
        ax.text(d, ax.get_ylim()[1], f" d = {d}", va="top", fontsize=9)
    ax.set_xlabel("numbers added so far")
    ax.set_ylabel("sum, divided" if divided else "sum so far", color=VIOLET)
    ax.set_title("Divided by √(numbers added): the lines stay in one band" if divided
                 else "Eight scores, one product at a time (dashed: ±√n)")
    plt.show()


def draw_rounds(results):
    fig, axes = plt.subplots(2, len(results), figsize=(13, 5.6), sharey="row")
    keys = np.arange(1, 9)
    for col, (d, (s, a)) in enumerate(results.items()):
        axes[0, col].scatter(keys, s, color=VIOLET, s=40)
        axes[0, col].axhline(0, color="black", lw=0.8)
        axes[0, col].set_title(f"d = {d}")
        axes[1, col].bar(keys, a, color=ORANGE)
        axes[1, col].set_ylim(0, 1.15)
        axes[1, col].text(4.5, 1.05, f"largest {a.max():.2f}", ha="center",
                          color=ORANGE)
        axes[1, col].set_xticks(keys); axes[1, col].set_xlabel("key")
    axes[0, 0].set_ylabel("score", color=VIOLET)
    axes[1, 0].set_ylabel("share", color=ORANGE)
    plt.tight_layout(); plt.show()


def draw_circle(a_good, a_bad):
    angle = np.pi / 2 - np.arange(8) * 2 * np.pi / 8
    pegs = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8))
    for ax, a, title, c in [(axes[0], a_good, "As written", "black"),
                            (axes[1], a_bad, "Mistake: no division", RED)]:
        ring = a @ pegs
        for i, (p, w) in enumerate(zip(pegs, a)):
            ax.plot([ring[0], p[0]], [ring[1], p[1]], color=ORANGE, lw=0.6 + 9 * w)
            ax.scatter(*p, color="black", s=40, zorder=3)
            ax.text(*(p * 1.27), f"key {i + 1}", ha="center", va="center", fontsize=9.5)
        ax.scatter(*ring, s=200, facecolors="none", edgecolors=BLUE, lw=2.5, zorder=4)
        ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal")
        ax.axis("off"); ax.set_title(title, color=c)
    plt.show()


def draw_mean_max(dims, unscaled, scaled):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(dims, unscaled, "o-", color=RED, label="mistake: no division")
    ax.plot(dims, scaled, "o-", color=ORANGE, label="divided by sqrt(d)")
    ax.axhline(1 / 8, color=GRAY, ls=":", label="equal shares (1/8)")
    ax.set_xscale("log", base=2); ax.set_ylim(0, 1.05)
    ax.set_xlabel("d, the size of the vectors")
    ax.set_ylabel("average largest share", color=ORANGE)
    ax.set_title("Without the division, one key takes almost everything"); ax.legend()
    plt.show()


def draw_reach():
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.4))
    for ax, title in zip(axes, ["A chain: four steps", "Attention: one step"]):
        for i in range(5):
            ax.scatter(i, 0, s=520, marker="s", color="white", ec="black", zorder=3)
            ax.text(i, 0, str(i + 1), ha="center", va="center", zorder=4)
        ax.set_xlim(-0.6, 4.6); ax.set_ylim(-0.6, 1.4)
        ax.axis("off"); ax.set_title(title)
    for i in range(4):
        axes[0].annotate("", xy=(i + 0.75, 0), xytext=(i + 0.25, 0),
                         arrowprops=dict(arrowstyle="-|>", color="black"))
    axes[1].annotate("", xy=(4, 0.25), xytext=(0, 0.25), arrowprops=dict(
        arrowstyle="-|>", color=ORANGE, lw=2.5, connectionstyle="arc3,rad=-0.35"))
    plt.show()


def draw_example(digits, marked):
    fig, ax = plt.subplots(figsize=(8, 1.9))
    for i, d in enumerate(digits):
        hot = i == marked
        ax.add_patch(plt.Rectangle((i, 0), 0.85, 0.85, fc="white",
                                   ec="black", lw=3.5 if hot else 1))
        ax.text(i + 0.42, 0.42, str(d), ha="center", va="center", fontsize=15)
        ax.text(i + 0.42, -0.25, f"position {i}", ha="center", fontsize=8.5)
    ax.text(marked + 0.42, 1.05, "marker", ha="center", fontweight="bold")
    ax.set_xlim(-0.1, 8); ax.set_ylim(-0.5, 1.4); ax.axis("off")
    ax.set_title(f"The answer at every position is {digits[marked]}"); plt.show()


def draw_learned(losses, before, after, marked):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6),
                             gridspec_kw={"width_ratios": [1.1, 1, 1]})
    axes[0].plot(losses, color=RED)
    axes[0].set_xlabel("training step"); axes[0].set_title("loss")
    ramp = plt.matplotlib.colors.LinearSegmentedColormap
    cmap = ramp.from_list("a", ["white", ORANGE])
    for ax, w, title in [(axes[1], before, "shares before training"),
                         (axes[2], after, "shares after training")]:
        ax.imshow(w, cmap=cmap, vmin=0, vmax=1)
        for edge in (marked - 0.5, marked + 0.5):
            ax.axvline(edge, color="black", lw=1, ls="--")
        ax.set_xlabel("position it looks at"); ax.set_ylabel("position that asks")
        ax.set_title(title, color=ORANGE)
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One vector is not enough
#
# **Why now:** every later week builds on the vector of a word. One fixed vector is the first thing that breaks.
#
# Read two sentences. "We sat on the river **bank**." "The **bank** approved my loan."
#
# The embedding table of week 14 has one row for "bank". Both sentences get the same row.
#
# We use toy vectors with two numbers each. A person placed them by hand. A model learns hundreds of numbers.

# %%
# CORE: the word vectors. Across means "rivers and nature". Up means "money".
vec = {"the": [0.10, 0.05], "we": [-0.30, 0.12], "sat": [0.30, -0.30],
       "on": [0.05, 0.42], "by": [0.38, 0.02], "my": [-0.32, 0.38],
       "river": [2.20, 0.30], "bank": [1.10, 1.10], "loan": [0.45, 2.30],
       "approved": [0.10, 1.25], "flooded": [1.50, -0.50]}
faint = {"water": [1.55, -0.30], "shore": [2.35, 1.00],
         "money": [0.25, 2.10], "cash": [0.75, 1.90]}   # only to find your way
print("bank is the same row in every sentence:", vec["bank"])

# %% [markdown]
# Look at the data before any math. Every word is a **peg** on a board.

# %%
# PICTURE: the pegs. Faint pegs show where river words and money words live.
draw_pegs(vec, faint)

# %% [markdown]
# **Notice:** "bank" sits between the river words and the money words.

# %%
# CORE: a sentence is a small table of vectors, one row for each word.
def embed(words):
    return np.array([vec[w] for w in words])

sentence = ["we", "sat", "on", "the", "river", "bank"]
X = embed(sentence)
print("shape of X:", X.shape, " (6 words, 2 numbers each)")
print(X)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `def embed(words):` | Names a small function. |
# | `np.array([vec[w] for w in words])` | Looks up each word and stacks the rows. |
# | `X = embed(sentence)` | `X` has one row for each word of the sentence. |
#
# Now the **pull board**. The words are pegs. The word that asks, "bank", is a blue **ring**.

# %%
# PICTURE: the ring "bank" among the pegs of its sentence.
draw_board(sentence, vec, faint, "The ring is bank, before anything pulls")

# %% [markdown]
# **The idea:** let each word change its vector by looking at the other words.
#
# A **static embedding** is one vector for a word in every sentence. A **contextual embedding** depends on the sentence.
#
# A band runs from the ring to every peg, its own peg too. We have one unit of elastic to **share**.
#
# **Decide first.** A first try gives every band the same share. Where will the ring come to rest?

# %%
# CORE: the first try. Equal shares give the plain average.
equal = np.ones(len(sentence)) / len(sentence)
plain = equal @ X
print("each share      :", equal)
print(f"ring comes to   : ({plain[0]:.3f}, {plain[1]:.3f})")

# %%
# PICTURE: equal shares. The green dot is where the ring rests.
draw_board(sentence, vec, faint, "First try: equal shares", shares=equal, rest=plain)

# %% [markdown]
# **Notice:** the ring rests at (0.575, 0.282). The small words pulled it away from both meanings. Equal shares fail.
#
# ## 2. Score, share out, mix
#
# **Why now:** the shares decide everything. So the model must compute them from the vectors alone.
#
# ### Score
#
# A **score** says how well two words match. We use the dot product of week 3. First only bank and river.

# %%
# CORE: one score by hand, the asking word "bank" and the word "river".
bank = np.array(vec["bank"])
river = np.array(vec["river"])
print("across times across:", round(bank[0] * river[0], 2))
print("up times up        :", round(bank[1] * river[1], 2))
print("score              :", round(bank @ river, 2))

# %% [markdown]
# **Notice:** 2.42 plus 0.33 is 2.75. The sign `@` does both multiplications and the sum.

# %%
# CORE: bank's score with every word of the sentence, its own word too.
scores = X @ bank                    # one dot product for each row of X
for w, s in zip(sentence, scores):
    print(f"{w:>6}  {s:5.2f}")
print("total :", round(scores.sum(), 2))

# %%
# PICTURE: the six scores.
draw_bars(sentence, scores, "bank's scores", VIOLET)

# %% [markdown]
# **Notice:** "river" and "bank" score high. Short vectors give small scores. "we" points away from bank, so its score is negative.
#
# ### Share out
#
# Shares must be positive, and they must add up to 1. The simplest idea is to divide each score by their total.

# %%
# CORE: a try that fails. Divide each score by the total.
by_total = scores / scores.sum()
print("shares :", by_total)
print("sum    :", round(by_total.sum(), 2))

# %%
# PICTURE: one share is below zero (red).
draw_bars(sentence, by_total, "Mistake: score divided by the total", ORANGE)

# %% [markdown]
# **Notice:** the sum is 1, but the share of "we" is −0.04. A band cannot push.
#
# The repair has two moves. Move 1 raises the number e to each score. The result is always positive.

# %%
# CORE: softmax, move 1.
powers = np.exp(scores)
for w, p in zip(sentence, powers):
    print(f"{w:>6}  {p:5.2f}")
print("total :", round(powers.sum(), 2))

# %% [markdown]
# **Notice:** a negative score becomes a small positive number. Move 2 divides by the new total.

# %%
# CORE: softmax, move 2.
weights = powers / powers.sum()
for w, a in zip(sentence, weights):
    print(f"{w:>6}  {a:.3f}")
print("sum of the shares:", round(weights.sum(), 3))

# %% [markdown]
# **Notice:** river holds 0.496 and bank holds 0.356. These two moves are **softmax**.
#
# Here is softmax as one function. We use it for the rest of the notebook.

# %%
# CORE: softmax along the last axis, that is, along each row.
def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

print("same shares as before:", np.allclose(softmax(scores), weights))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `s - s.max(...)` | Subtracts the largest score. Only gaps count, so the shares do not change. |
# | `np.exp(...)` | Move 1. After the subtraction, it cannot overflow. |
# | `e / e.sum(...)` | Move 2: divide by the total of the row. |
#
# ### Mix
#
# The **share**, or **attention weight**, of a word says how much of it goes into the mix. To **mix** is to take the weighted average.

# %%
# CORE: the new vector of "bank" is the mix of all word vectors.
bank_in_context = weights @ X
print("static bank     :", bank)
print("bank, in context:", bank_in_context)

# %%
# PICTURE: the pull board with the shares from softmax.
draw_board(sentence, vec, faint, "The ring rests at the mix",
           shares=weights, rest=bank_in_context)

# %% [markdown]
# **Notice:** bank went from (1.10, 1.10) to (1.49, 0.56). It has more river in it and less money.
#
# As a formula, in words first. The score of word i and word j is written s.
# The share is written a, and the new vector is written z.
#
# $$s_{ij} = x_i \cdot x_j \qquad a_{ij} = \frac{e^{s_{ij}}}{\sum_k e^{s_{ik}}} \qquad z_i = \sum_j a_{ij} x_j$$
#
# ### The same three steps in other sentences

# %%
# CORE: score, share out, mix, as one function.
def contextual(words, target="bank", focus=1.0):
    X = embed(words)
    scores = X @ X[words.index(target)]
    a = softmax(focus * scores)
    return a @ X, a

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `target="bank"` | The word that asks. |
# | `focus=1.0` | A knob. It multiplies every score. We use it soon. |
# | `X @ X[words.index(target)]` | Score. |
# | `softmax(focus * scores)` | Share out. |
# | `a @ X` | Mix. |

# %%
# CORE: a sentence about money.
loan_words = ["the", "bank", "approved", "my", "loan"]
z_river, a_river = contextual(sentence)
z_loan, a_loan = contextual(loan_words)
for w, a in zip(loan_words, a_loan):
    print(f"{w:>9}  {a:.2f}")
print("bank rests at:", z_loan)

# %%
# PICTURE: the same ring, other pegs.
draw_board(loan_words, vec, faint, "the bank approved my loan",
           shares=a_loan, rest=z_loan)

# %%
# PICTURE: the two resting places of one word.
draw_two_places(vec, faint, z_river, z_loan)

# %% [markdown]
# **Notice:** one word now has two places, (1.49, 0.56) and (0.57, 1.71).
#
# **Decide first.** A third sentence has both "river" and "loan". In which of the three sentences does the ring move least?

# %%
# CORE: how far does the ring move in each sentence?
both_words = ["the", "bank", "by", "the", "river", "approved", "my", "loan"]
for name, words in [("river", sentence), ("loan", loan_words), ("both", both_words)]:
    z, a = contextual(words)
    print(f"{name:>5}: moved {np.linalg.norm(z - bank):.2f}")
print("shares of river and loan in 'both':", round(a[4], 2), round(a[7], 2))

# %% [markdown]
# **Notice:** in "both", river and loan pull in different directions. The sentence does not yet say which bank it is.
#
# ### The focus knob
#
# **Decide first.** You double every score and share out again. Does river's share stay at 0.50, grow or shrink?

# %%
# CORE: double every score.
print("river's share, scores as they are:", round(softmax(scores)[4], 2))
print("river's share, scores doubled    :", round(softmax(2 * scores)[4], 2))

# %% [markdown]
# **Notice:** the share grows to 0.65. Softmax looks at the gaps between scores, and doubling also doubles the gaps.

# %%
# CORE: find the smallest focus at which river holds at least 0.60.
focus = np.arange(31) / 10                   # 0.0, 0.1, ... 3.0
shares = np.array([contextual(sentence, focus=f)[1][4] for f in focus])
found = focus[shares >= 0.60][0]
print("at focus 0   river holds", round(shares[0], 2))
print("smallest focus:", found, "  river holds", round(shares[focus == found][0], 3))

# %%
# PICTURE: river's share for every focus.
draw_focus(focus, shares, found)

# %% [markdown]
# **Notice:** at focus 0 every band holds 0.17, the plain average again. Remember this knob. It returns in section 4.
#
# ### Every word asks at once
#
# We did this for one word. **Self-attention** does it for every word at the same moment. The sentence that each word asks is its own.

# %%
# CORE: the three steps for all words, in three lines.
S = X @ X.T          # score every pair
A = softmax(S)       # share out, row by row
Z = A @ X            # mix
print("S:", S.shape, " A:", A.shape, " Z:", Z.shape)

# %% [markdown]
# **Line by line**
#
# | Code | What it does | Shape | The row of bank |
# |---|---|---|---|
# | `S = X @ X.T` | Every word with every word. `.T` turns rows into columns. | (6, 6) | −0.20, 0.00, 0.52, 0.17, 2.75, 2.42 |
# | `A = softmax(S)` | Shares each row out. | (6, 6) | 0.03, 0.03, 0.05, 0.04, 0.50, 0.36 |
# | `Z = A @ X` | One new vector for each word. | (6, 2) | (1.49, 0.56) |

# %%
# CORE: check bank's row, and the sum of every row.
b = sentence.index("bank")
print("bank's scores:", S[b])
print("bank's shares:", A[b])
print("bank's new vector:", Z[b])
print("each row of A adds up to:", A.sum(axis=1))

# %% [markdown]
# **Notice:** the row of bank is what we computed before. The rounded shares add to 1.01, but the exact shares add to 1.

# %%
# PICTURE: all scores and all shares. Framed: river with bank, and river with itself.
draw_two_grids(S, A, sentence)

# %% [markdown]
# Read a row from left to right. It tells you where that word looks.
#
# **Three faults of this simple version.** The first: nothing can be learned. Every number comes from the word vectors. The next two cells show the others.

# %%
# CORE: fault 2. The scores are symmetric.
r = sentence.index("river")
print("S equals its own flip:", np.allclose(S, S.T))
print("bank to river:", round(S[b, r], 2), "   river to bank:", round(S[r, b], 2))
print("shares:", round(A[b, r], 2), "and", round(A[r, b], 2))

# %% [markdown]
# **Notice:** the two words need different things from each other, but they get one score. The shares differ only because each row is shared out alone.

# %%
# CORE: fault 3. A long vector looks mostly at itself.
print("river with itself:", round(S[r, r], 2), "   share:", round(A[r, r], 2))
t = sentence.index("the")
print("the with itself  :", round(S[t, t], 2), "   the with river:", round(S[t, r], 2))

# %% [markdown]
# **Notice:** river gives 0.87 to itself. This is not true for every word: the short vector "the" scores higher with river than with itself.
#
# ## 3. Queries, keys and values
#
# **Why now:** the simple version cannot learn. It also gives each vector three jobs at once.
#
# | Job | Name | Color | In words |
# |---|---|---|---|
# | asking | **query**, q | blue | what a word looks for |
# | being matched | **key**, k | teal | what a word offers to be found by |
# | being mixed in | **value**, v | green | what a word hands over |
#
# Think of the pronoun "it". It looks for a noun, but it is not much like a noun.
#
# We give each job its own matrix, written W. Each view is the word vector times one matrix:
#
# $$q_i = x_i W_Q \qquad k_j = x_j W_K \qquad v_j = x_j W_V$$
#
# Training changes the numbers in these three matrices. That is gradient descent, from week 6.
#
# In a dictionary, one key fits and one value comes back. In attention, every key is compared, and a blend of all values comes back.
#
# **The map:** three views, then score, then share out, then mix.

# %%
# CORE: the sentence of this section, and three small matrices held still.
words = ["the", "river", "bank", "flooded"]
X = embed(words)
Wq = np.array([[1, 1], [1, 0]])
Wk = np.array([[1, -0.5], [0, -1]])
Wv = np.array([[1, 0.5], [0, 1]])
print("X, one row for each word:")
print(X)

# %% [markdown]
# **Notice:** we picked these matrices by hand. A real model learns them.

# %%
# PICTURE: the four pegs of the new sentence. The ring is bank.
draw_board(words, vec, faint, "the river bank flooded")

# %%
# CORE: lines 1, 2 and 3. Three views of every word.
Q = X @ Wq
K = X @ Wk
V = X @ Wv
print("bank's query:", Q[2], "  river's key:", K[1], "  river's value:", V[1])

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `Q = X @ Wq` | Row times column. Bank: 1.10 × 1 + 1.10 × 1 = 2.20, then 1.10 × 1 + 1.10 × 0 = 1.10. |
# | `K = X @ Wk` | The same step with the key matrix. |
# | `V = X @ Wv` | The same step with the value matrix. |

# %%
# PICTURE: the three views. Framed: the row of bank.
draw_views(Q, K, V, words)

# %% [markdown]
# **Decide first.** bank's query has a score with river's key. Is the score from river to bank the same?

# %%
# CORE: one score in each direction, from the query of one word and the key of another.
print("bank to river: 2.20 x 2.20 + 1.10 x (-1.40) =", round(Q[2] @ K[1], 2))
print("river to bank: 2.50 x 1.10 + 2.20 x (-1.65) =", round(Q[1] @ K[2], 2))

# %% [markdown]
# **Notice:** the two scores differ, because each direction uses another pair of vectors. Attention is **directed**.

# %%
# CORE: line 4, first half. Every query with every key.
raw = Q @ K.T
print(raw)

# %%
# CORE: line 4, second half. Divide every score by the square root of 2.
S = raw / np.sqrt(2)
print(S)
print("bank to river:", round(S[2, 1], 2), "   river to bank:", round(S[1, 2], 2))

# %% [markdown]
# **Notice:** 3.30 becomes 2.33. Here 2 is the size of the queries and keys, written d with a small k. Section 4 gives the reason for the division.
#
# **Decide first.** Softmax shares out one unit. Over what: each row, each column or the whole grid?

# %%
# CORE: line 5. Share out each row.
A = softmax(S)
print(A)
print("row sums   :", A.sum(axis=1))
print("column sums:", A.sum(axis=0))
print("whole grid :", round(A.sum(), 2))

# %% [markdown]
# **Notice:** every row adds up to 1. Columns do not. Each row is one word that asks.

# %%
# PICTURE: scores before and after the division, then the shares.
draw_qkv_grids(raw, S, A, words)

# %%
# CORE: a score is not a share.
print("bank to river: score", round(S[2, 1], 2), "  share", round(A[2, 1], 2))
print("river to bank: score", round(S[1, 2], 2), " share", round(A[1, 2], 2))

# %% [markdown]
# **Notice:** a score can be any number. A share is between 0 and 1.

# %%
# CORE: line 6. Mix the values.
Z = A @ V
print(Z)
print("bank's new vector:", Z[2])

# %% [markdown]
# **Notice:** here is bank's first number, the one across:
#
# $$0.05 \times 0.10 + 0.48 \times 2.20 + 0.07 \times 1.10 + 0.40 \times 1.50 = 1.74$$
#
# The same shares give the second number, 0.90.

# %%
# PICTURE: line 6 is the pull board. The pegs are now the values.
draw_value_board(words, V, A[2], Z[2])

# %%
# CORE: which word gives the largest share to another word?
others = A - np.diag(np.diag(A))             # set each word's own share to 0
for i, w in enumerate(words):
    j = others[i].argmax()
    print(f"{w:>7} -> {words[j]:<7} {others[i, j]:.2f}")

# %% [markdown]
# **Notice:** river gives the largest share to another word: 0.58 to "flooded".
#
# Now the six lines as one function. The three matrices come in as arguments.

# %%
# CORE: self-attention in six lines.
def self_attention(X, W_Q, W_K, W_V):
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V
    S = Q @ K.T / np.sqrt(K.shape[-1])
    A = softmax(S)
    return A @ V, A

print("bank's new vector again:", self_attention(X, Wq, Wk, Wv)[0][2])

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `Q`, `K`, `V` | The three views. |
# | `K.shape[-1]` | The size of one key, d with a small k. |
# | `S = ...` | Score, then divide. |
# | `A = softmax(S)` | Share out each row. |
# | `return A @ V, A` | Mix, and also return the shares. |
#
# A larger case shows the shapes more clearly. It has 6 tokens with 8 numbers each, and d with a small k is 4. The matrices are random, as in a model before training.

# %%
# CORE: make random word vectors and random matrices.
n, d, d_k = 6, 8, 4
rng = np.random.default_rng(0)
X_big = rng.normal(size=(n, d))
W_Q = rng.normal(size=(d, d_k)) * 0.5
W_K = rng.normal(size=(d, d_k)) * 0.5
W_V = rng.normal(size=(d, d_k)) * 0.5

# %% [markdown]
# **Notice:** each matrix has 8 rows and 4 columns. It turns 8 numbers into 4.

# %%
# CORE: run the same function and read the shapes.
Z_big, A_big = self_attention(X_big, W_Q, W_K, W_V)
S_big = (X_big @ W_Q) @ (X_big @ W_K).T / np.sqrt(d_k)
print("X:", X_big.shape, "-> Z:", Z_big.shape, "  shares:", A_big.shape)
print("rows add up to 1     :", np.allclose(A_big.sum(axis=1), 1))
print("scores symmetric now?:", np.allclose(S_big, S_big.T))
print("shares symmetric now?:", np.allclose(A_big, A_big.T))

# %% [markdown]
# **Notice:** the new vectors have the size of the values, 4. The size of queries and keys need not be the size of the word vectors.
#
# ## 4. Why divide by √d
#
# **Why now:** one line divided by √2 without a reason. The reason shows only when the vectors are long.
#
# A score is a sum of d products. Here d is the size of a query and of a key.
#
# Take one query and eight keys, with random numbers of spread about 1. A new model looks like this. A vector of size d uses the first d numbers.
#
# The lesson page uses other random numbers. So its numbers differ from the ones here.

# %%
# CORE: one query and eight keys, 256 numbers each.
rng = np.random.default_rng(5)
q = rng.normal(size=256)
keys = rng.normal(size=(8, 256))
for d in [4, 64, 256]:
    s = keys[:, :d] @ q[:d]                  # eight scores
    print(f"d = {d:3d}: scores from {s.min():6.1f} to {s.max():5.1f}"
          f"   sqrt(d) = {d ** 0.5:.0f}")

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `default_rng(5)` | A random generator with its own seed. |
# | `keys[:, :d]` | The first d numbers of every key. |
# | `keys[:, :d] @ q[:d]` | Eight dot products at once. |

# %%
# PICTURE: every score as a walk. Each step adds one product.
draw_walks(q, keys)

# %% [markdown]
# **Notice:** longer vectors give scores farther from 0. The dashed curves show the typical distance, √n.
#
# Each product has spread about 1. Variances add, so the sum of d products has spread about √d.

# %%
# PICTURE: the same eight walks, each sum divided by √(numbers added).
draw_walks(q, keys, divided=True)

# %% [markdown]
# **Notice:** after the division, the lines stay in one band at every length.
#
# **Check:** at which d is the typical distance exactly 10? Answer: d = 100.
#
# Eight walks are few. Now measure the spread of 20,000 dot products.

# %%
# CORE: measure the spread for many sizes.
rng = np.random.default_rng(0)
dims = [2, 8, 32, 128, 512]
for d in dims:
    dots = (rng.normal(size=(20000, d)) * rng.normal(size=(20000, d))).sum(axis=1)
    print(f"d = {d:3d}  spread {dots.std():5.2f}  sqrt(d) {d ** 0.5:5.2f}  "
          f"after the division {(dots / d ** 0.5).std():.2f}")

# %% [markdown]
# **Notice:** the measured spread is close to √d. After the division it is close to 1 at every size.
#
# Why does spread matter? Softmax raises e to each score. So a gap between two scores becomes a ratio between two shares.

# %%
# CORE: how many times larger is one share than the other?
for gap in [1, 2, 4, 8, 20]:
    print(f"gap {gap:2d}: {np.exp(gap):13,.1f} times")

# %% [markdown]
# **Notice:** a gap of 2 means about 7 times. A gap of 20 means about 500 million times.
#
# **Decide first.** The keys have 64 numbers, so scores lie about 8 apart. The division is removed. Will the eight shares stay spread out?

# %%
# CORE: the two versions. The only change is the division.
def two_lines(d, divide=True):
    s = keys[:, :d] @ q[:d]
    if divide:
        s = s / np.sqrt(d)
    return s, softmax(s)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `s = keys[:, :d] @ q[:d]` | Eight scores. |
# | `if divide:` | `divide=False` is the run with the mistake. |
# | `s / np.sqrt(d)` | The division. |
# | `softmax(s)` | Eight shares. |

# %%
# CORE: the largest share, with and without the division.
print("   d   with division   without (mistake)")
for d in [4, 16, 64, 256]:
    good, bad = two_lines(d)[1].max(), two_lines(d, False)[1].max()
    print(f"{d:4d}   {good:13.2f}   {bad:17.2f}")

# %%
# PICTURE: the lines as written, with the division.
draw_rounds({d: two_lines(d) for d in [4, 16, 64, 256]})

# %%
# PICTURE: the mistake, without the division.
draw_rounds({d: two_lines(d, False) for d in [4, 16, 64, 256]})

# %% [markdown]
# **Notice:** without the division, the largest share rises to 1. With it, the largest share stays below 0.4 here.

# %%
# PICTURE: d = 64 on the pull board. Eight pegs on a circle, placed by hand.
draw_circle(two_lines(64)[1], two_lines(64, False)[1])

# %% [markdown]
# **Notice:** with the mistake, the ring sits almost on one peg. The model has stopped mixing.
#
# One query could be luck. Now average the largest share over 2,000 random queries.

# %%
# CORE: the average largest share, with 8 keys.
def mean_max_weight(d, scaled, trials=2000):
    s = (rng.normal(size=(trials, 1, d)) * rng.normal(size=(trials, 8, d))).sum(axis=-1)
    if scaled:
        s = s / np.sqrt(d)
    return softmax(s).max(axis=-1).mean()

unscaled = [mean_max_weight(d, False) for d in dims]
scaled = [mean_max_weight(d, True) for d in dims]

# %% [markdown]
# **Notice:** `s` has 2,000 rows and 8 columns. Each row is one query with its eight scores.

# %%
# PICTURE: the average largest share for every size.
draw_mean_max(dims, unscaled, scaled)

# %% [markdown]
# There is a second cost, and it hurts training. A softmax with one share near 1 is called **saturated**. Its gradient is very close to zero.
#
# PyTorch's autograd (week 10) can measure it.

# %%
# CORE: the gradient that reaches the eight scores.
def score_gradient_size(d, scaled):
    torch.manual_seed(1)
    q_t, k_t = torch.randn(d), torch.randn(8, d)
    s = k_t @ q_t / (math.sqrt(d) if scaled else 1)
    s = s.detach().requires_grad_(True)
    torch.softmax(s, dim=0)[0].backward()    # ask for more share on key 0
    return s.grad.abs().mean().item()

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.randn` | Random numbers with spread about 1. |
# | `s.detach().requires_grad_(True)` | Start the gradient record at the scores. |
# | `[0].backward()` | Compute how each score changes the share of key 0. |
# | `s.grad.abs().mean()` | The average size of those gradients. |

# %%
# CORE: compare the two versions.
for d in [4, 64, 512]:
    print(f"d = {d:3d}   without the division {score_gradient_size(d, False):.1e}"
          f"   with it {score_gradient_size(d, True):.1e}")

# %% [markdown]
# **Notice:** at d = 512 the gradient without the division is almost zero. Such a model cannot learn where to look.
#
# The focus knob returns here. Dividing by √d sets the focus, so a new model starts with shares that are spread.
#
# ## 5. The whole formula
#
# **Why now:** you have run every line. Now they fold into one formula.
#
# Q, K and V are the grids of queries, keys and values. The small top mark T turns K, so rows become columns. d with a small k is the size of one key.
#
# $$Z = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$
#
# Read it from the inside out: every query with every key, divide, softmax on each row, mix the values.
#
# | Thing | Shape (n tokens, vectors of size d) |
# |---|---|
# | X | n × d |
# | the matrices for queries and keys | d × d_k |
# | the matrix for values | d × d_v |
# | Q and K | n × d_k |
# | V | n × d_v |
# | scores and shares | n × n |
# | Z | n × d_v |
#
# Here d_v is the size of one value. In our code it equals d_k.
#
# PyTorch adds a **batch** in front: several sentences at once. So an input has the shape (batch, n, d).

# %%
# CORE: score, divide, share out and mix, for a batch.
def attend(q, k, v):
    scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
    weights = torch.softmax(scores, dim=-1)        # each row adds up to 1
    return weights @ v, weights

# %% [markdown]
# **Line by line**, for q, k and v of shape (2, 6, 4)
#
# | Code | What it does | Shape |
# |---|---|---|
# | `k.transpose(-2, -1)` | Swaps the last two axes, so each sentence gets its own turned K. | (2, 4, 6) |
# | `scores = ...` | Every query with every key, divided. | (2, 6, 6) |
# | `torch.softmax(..., dim=-1)` | `dim=-1` means along each row. | (2, 6, 6) |
# | `weights @ v` | The mix. | (2, 6, 4) |

# %%
# CORE: the module holds the three learned matrices.
class SelfAttention(nn.Module):
    def __init__(self, d_in, d_k):
        super().__init__()
        self.W_q = nn.Linear(d_in, d_k, bias=False)
        self.W_k = nn.Linear(d_in, d_k, bias=False)
        self.W_v = nn.Linear(d_in, d_k, bias=False)

    def forward(self, x):                          # x: (batch, n, d_in)
        return attend(self.W_q(x), self.W_k(x), self.W_v(x))

# %% [markdown]
# **Notice:** a linear layer without a bias is one learned matrix. Three of them give the three matrices.

# %%
# CORE: a batch of 2 sentences, 6 tokens each, 8 numbers for each token.
attn = SelfAttention(d_in=8, d_k=4)
x = torch.randn(2, 6, 8)
z, w = attn(x)
print("output:", tuple(z.shape), "  shares:", tuple(w.shape))
print("learnable numbers:", sum(p.numel() for p in attn.parameters()),
      "= 3 matrices of 8 x 4")

# %% [markdown]
# **Notice:** the shares have the shape (2, 6, 6): one square grid for each sentence.
#
# PyTorch has its own function for this computation. If ours is right, the two results agree.

# %%
# CORE: check our module against PyTorch's function.
q_t, k_t, v_t = attn.W_q(x), attn.W_k(x), attn.W_v(x)
reference = F.scaled_dot_product_attention(q_t, k_t, v_t)
print("matches PyTorch:", torch.allclose(z, reference, atol=1e-6))

# %% [markdown]
# **Notice:** the two agree. PyTorch's own function does the same computation.
#
# ## 6. What it gives, what it costs
#
# **Why now:** before you use a tool for a year, know what it gives and what it costs.
#
# **It gives: every token reaches every other token in one step.**

# %%
# PICTURE: a chain of steps, and one direct link.
draw_reach()

# %% [markdown]
# **It gives: it runs in parallel.** All scores come from one matrix multiplication. No word waits for the word before it.
#
# **It costs: it does not know the order.** Shuffle the words. What happens to bank's new vector?

# %%
# CORE: shuffle the four words and run attention again.
order = [3, 2, 0, 1]
shuffled = [words[i] for i in order]
Z_shuffled, _ = self_attention(embed(shuffled), Wq, Wk, Wv)
print(shuffled)
print("bank's new vector:", Z_shuffled[shuffled.index("bank")])

# %% [markdown]
# **Notice:** bank stays at (1.74, 0.90). A score uses the two words' own vectors and nothing else.

# %%
# CORE: the same test on the PyTorch module.
perm = torch.tensor([3, 0, 5, 1, 4, 2])
z_perm, _ = attn(x[:, perm])
print("shuffled input gives shuffled output:",
      torch.allclose(z_perm, z[:, perm], atol=1e-6))

# %% [markdown]
# **Notice:** the outputs move with their tokens, and their values do not change. "dog bites man" and "man bites dog" look alike to attention. Week 19 adds the position.
#
# **It costs: the number of scores grows with the square of the length.**

# %%
# CORE: count the scores.
for n in [10, 500, 1000, 1500, 2000]:
    print(f"{n:5d} tokens need {n * n:10,d} scores")

# %% [markdown]
# **Notice:** twice the length means four times the work. Three times the length means nine times.
#
# **Also: alone, attention only averages.** A small network comes after it. That is week 20.
#
# ## 7. Watch attention learn
#
# **Why now:** so far no matrix was learned. Here is a task that needs the right place to look.
#
# - A sequence holds 8 random digits.
# - Exactly one position has a **marker**.
# - At every position, the model must say the digit at the marked position.
#
# A position cannot know the answer from its own digit. It has to find the marked token and copy from it.

# %%
# CORE: make many random examples.
def make_batch(batch=64, n=8):
    digits = torch.randint(0, 10, (batch, n))
    marked = torch.randint(0, n, (batch,))
    flag = torch.zeros(batch, n, dtype=torch.long)
    flag[torch.arange(batch), marked] = 1
    answer = digits[torch.arange(batch), marked]           # the digit at the marker
    targets = answer[:, None].expand(batch, n)             # every position says it
    return digits, flag, targets, marked

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `digits` | `batch` rows of `n` random digits. |
# | `marked` | One random position for each row. |
# | `flag` | All zeros, with a 1 at the marked position. |
# | `answer` | The digit at the marked position. |
# | `targets` | The answer, repeated at all positions. |

# %%
# CORE: one example to look at.
torch.manual_seed(0)
digits, flag, targets, marked = make_batch(1)
print("digits:", digits[0].tolist(), "  marker at position", marked.item())

# %%
# PICTURE: the example.
draw_example(digits[0].tolist(), marked.item())

# %% [markdown]
# The model is very small. It has an embedding for the digit and one for the marker. Then come one attention layer and one layer that reads the answer.

# %%
# CORE: the model.
class FindTheMarker(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.digit_emb, self.flag_emb = nn.Embedding(10, d), nn.Embedding(2, d)
        self.attn = SelfAttention(d, d)
        self.readout = nn.Linear(d, 10)

    def forward(self, digits, flag):
        z, weights = self.attn(self.digit_emb(digits) + self.flag_emb(flag))
        return self.readout(z), weights

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `digit_emb`, `flag_emb` | Two embedding tables (week 14). |
# | `digit_emb(...) + flag_emb(...)` | One vector for each position. |
# | `self.attn(...)` | Self-attention, with three learned matrices. |
# | `readout` | Turns each new vector into 10 scores, one for each digit. |

# %%
# CORE: a new model, and its shares before training.
torch.manual_seed(0)
model = FindTheMarker()
_, w_before = model(digits, flag)
print("largest share before training:", round(w_before.max().item(), 2))

# %% [markdown]
# **Notice:** every position has 8 words to look at. Equal shares would be 0.125.

# %%
# CORE: 600 training steps. Each step uses 64 new examples.
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
losses, log = [], []
for step in range(600):
    d_, f_, t_, _ = make_batch()
    logits, _ = model(d_, f_)
    loss = F.cross_entropy(logits.reshape(-1, 10), t_.reshape(-1))
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    losses.append(loss.item())
    log.append((logits.argmax(-1) == t_).float().mean().item())

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `make_batch()` | New examples. |
# | `F.cross_entropy` | The loss of week 5: how small a chance the right digit got. |
# | `zero_grad`, `backward`, `step` | Clear the old gradient, compute the new one, turn the knobs. |
# | `log` | The part of the answers that were right. |

# %%
# CORE: read the progress.
for step in [0, 100, 200, 300, 400, 500, 599]:
    print(f"step {step:3d}   loss {losses[step]:.3f}   accuracy {log[step]:.2f}")

# %% [markdown]
# **Notice:** a guess is right with chance 0.10, because there are ten digits. Compare the last accuracy with that.

# %%
# CORE: the shares of the same example, after training.
_, w_after = model(digits, flag)
column = w_after[0, :, marked.item()]        # share that each position gives the marker
print("share on the marked position, smallest row:", round(column.min().item(), 2))
print("share on the marked position, average     :", round(column.mean().item(), 2))

# %%
# PICTURE: the loss, and the shares before and after. Dashed: the marked column.
draw_learned(losses, w_before[0].detach().numpy(), w_after[0].detach().numpy(),
             marked.item())

# %% [markdown]
# Before training the shares are a blur. After training every row looks mostly at the marked column.
#
# Nobody told the model to do that. Gradient descent changed the matrices, because this lowers the loss.
#
# That is the idea of the Transformer in a very small form. **Attention learns where to move information from.**
#
# ## Recap: the page to keep
#
# | Step | Simple version (section 2) | With queries, keys and values |
# |---|---|---|
# | score | $x_i \cdot x_j$ | $q_i \cdot k_j / \sqrt{d_k}$ |
# | share out | softmax on each row | softmax on each row |
# | mix | the word vectors | the values |
# | what training changes | nothing | the three matrices |
# | the grid of scores | symmetric | need not be symmetric |
#
# - Attention is three steps: score, share out, mix.
# - A query says what a word looks for. A key says what it offers. A value is what it hands over.
# - Dividing by √d_k keeps softmax sharing, so gradients can flow.
# - Self-attention links every pair of tokens in one step and runs in parallel.
# - It cannot see word order, and its cost grows with the square of the length.
#
# **Next:** open the practice notebook and write each of these pieces yourself.
