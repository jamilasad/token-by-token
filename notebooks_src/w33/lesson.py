# %% [markdown]
# # Week 33 · Quantization and compression
#
# A model is made of numbers, called **weights**. Each weight takes space in memory.
# A model with 7 billion weights needs 28 GB with 32 bits for each weight.
# (A **GB** is one billion bytes.)
#
# This week asks one question. **Can we store it in about 4 GB, so that it still writes well?**
#
# **What we build**
#
# 1. A look inside a 16-bit number.
# 2. A grid of 16 levels for five weights.
# 3. Where the grid should end.
# 4. Who shares a grid.
# 5. A tiny GPT, trained here, stored with 8 to 2 bits.
# 6. Two repairs that look at the output.
# 7. Training with the rounding inside.
# 8. Removing weights, and the memory bill.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **The colors in the pictures of weights and grids**
#
# | Color | Meaning |
# |---|---|
# | Blue | the original weight |
# | Amber | the grid: its levels and the stored integer |
# | Green | the restored value (what we get back) |
# | Rose | the error |
# | Gray | removed |
#
# Some pictures compare two choices. Their legend says which line is which.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Bit:** one 0 or 1. With `b` bits you can write $2^b$ different patterns.
# - **Data type** (week 2): the format of a number in memory, such as `float32`.
# - **Loss:** one number that says how wrong the model is. Smaller is better.
# - **Gradient** and **chain rule** (week 4): they tell training which way to move a weight.

# %%
# CORE: load the libraries and fix the random numbers.
import copy, math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn, torch.nn.functional as F

np.random.seed(0); torch.manual_seed(0)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same results at each run.
# On another kind of computer, the last digits of the trained results can differ.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN = "#2747D4", "#C77700", "#17694A"
ROSE, GRAY, INK = "#C62F45", "#8A92A6", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _show(fig):
    fig.tight_layout()
    plt.show()


def _line(ax, lo, hi, levels=(), y=0.0, h=0.13):
    """A number line with amber ticks at the levels of a grid."""
    ax.plot([lo, hi], [y, y], color=GRAY, lw=1.2, zorder=1)
    for m in levels:
        ax.plot([m, m], [y - h, y + h], color=AMBER, lw=2, zorder=2)


def _bare(ax):
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def draw_bits(x, sign, exponent, fraction):
    bits = f"{sign:01b}{exponent:05b}{fraction:010b}"
    fig, ax = plt.subplots(figsize=(9, 1.9))
    colors = [BLUE] + [AMBER] * 5 + [GREEN] * 10
    for i, (b, c) in enumerate(zip(bits, colors)):
        left = i + (i > 0) * 0.3 + (i > 5) * 0.3
        ax.add_patch(plt.Rectangle((left, 0), 0.92, 1, fc=c, alpha=0.18, lw=0))
        ax.add_patch(plt.Rectangle((left, 0), 0.92, 1, fc="none", ec=c, lw=1.5))
        ax.text(left + 0.46, 0.5, b, ha="center", va="center", color=INK, fontsize=13)
    for mid, name, c in [(0.46, "sign", BLUE), (3.8, f"exponent = {exponent}", AMBER),
                         (11.6, f"fraction = {fraction}", GREEN)]:
        ax.text(mid, -0.45, name, ha="center", color=c, fontweight="bold")
    ax.set_xlim(-0.3, 16.9); ax.set_ylim(-0.8, 1.2); ax.axis("off")
    ax.set_title(f"The 16 bits of {x:g} in float16")
    _show(fig)


def draw_two_grids():
    toy = [0.5, 0.625, 0.75, 0.875, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8]
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.0), sharex=True)
    rows = [(toy, "A toy float (2 fraction bits): the gap doubles at 1, 2 and 4"),
            (np.linspace(0.5, 8, 16), "An integer grid: the same gap everywhere")]
    for ax, (levels, title) in zip(axes, rows):
        _line(ax, 0.3, 8.2, levels, h=0.5)
        ax.set_ylim(-1, 1); _bare(ax); ax.set_title(title)
    axes[1].set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    _show(fig)


def draw_float_gaps(xs):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for name, m, color, mark in [("bfloat16 (7 fraction bits)", 7, INK, "s"),
                                 ("float16 (10 fraction bits)", 10, AMBER, "o")]:
        gaps = [2.0 ** (math.floor(math.log2(x)) - m) for x in xs]
        ax.plot(xs, gaps, mark, color=color, ms=8, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("size of the number"); ax.set_ylabel("gap to the next number")
    ax.set_title("A float has wider gaps for larger numbers"); ax.legend()
    _show(fig)


def draw_weights(w, title):
    fig, ax = plt.subplots(figsize=(9, 1.8))
    _line(ax, -0.75, 1.08)
    ax.plot(w, np.zeros(len(w)), "o", color=BLUE, ms=11, zorder=3)
    for v in w:
        ax.text(v, 0.22, f"{v:g}", ha="center", color=BLUE)
    ax.plot([0, 0], [-0.12, 0.12], color=INK, lw=1.2)
    ax.text(0, -0.42, "0", ha="center", color=INK)
    ax.set_ylim(-0.6, 0.65); _bare(ax); ax.set_xticks([]); ax.set_title(title)
    ax.spines["bottom"].set_visible(False)
    _show(fig)


def draw_snap(w, levels, ints, back, title):
    """Blue originals on top, amber levels in the middle, green restored below."""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    _line(ax, min(levels) - 0.04, max(levels) + 0.04, levels, h=0.1)
    for m, k in zip(levels, ints):
        ax.text(m, -0.27, f"{k}", ha="center", color=AMBER, fontsize=9.5,
                zorder=2, bbox=dict(fc="white", ec="none", pad=1))
    for v, b in zip(w, back):
        ax.plot([v, b], [0.75, -0.75], color=GRAY, lw=1, ls=":", zorder=1)
        ax.plot([v, b], [0.75, 0.75], color=ROSE, lw=5, solid_capstyle="butt")
        ax.plot([b, b], [0.67, 0.83], color=GREEN, lw=1.5)
        ax.plot(v, 0.75, "o", color=BLUE, ms=9, zorder=3)
        ax.plot(b, -0.75, "o", color=GREEN, ms=9, zorder=3)
        ax.text(v, 0.98, f"{v:.2f}", ha="center", color=BLUE)
        ax.text(b, -1.15, f"{b + 0.0:.3f}", ha="center", color=GREEN)
    left = min(levels) - 0.08
    for y, name, c in [(0.75, "original", BLUE), (-0.27, "integer", AMBER),
                       (-0.75, "restored", GREEN)]:
        ax.text(left, y, name, ha="right", va="center", color=c, fontweight="bold")
    ax.set_xlim(left - 0.22, max(levels) + 0.08); ax.set_ylim(-1.35, 1.3)
    ax.axis("off"); ax.set_title(title + "   (rose = error)")
    _show(fig)


def draw_outliers(weights):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.hist(weights, bins=np.linspace(-1.2, 1.2, 97), color=BLUE)
    ax.set_yscale("log"); ax.set_ylim(0.6, 3000)
    ax.set_xlabel("value of the weight"); ax.set_ylabel("how many weights")
    ax.set_title("10,000 weights: nearly all near 0, a few far out")
    _show(fig)


def draw_long_short(weights, long_clip, short_clip):
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.4), sharex=True)
    for ax, clip in zip(axes, [long_clip, short_clip]):
        levels = np.arange(-7, 8) * clip / 7
        ys = np.random.default_rng(3).uniform(0.35, 0.95, len(weights))
        ax.scatter(weights, ys, s=5, color=BLUE, alpha=0.25, lw=0)
        _line(ax, -1.15, 1.15, levels, h=0.22)
        ax.set_ylim(-0.35, 1.05); _bare(ax)
        ax.set_title(f"4 bits, grid ends at {clip:.2f}: levels {clip / 7:.3f} apart")
    _show(fig)


def draw_sweep(clips, curves, best):
    fig, ax = plt.subplots(figsize=(8, 4))
    for bits, color in [(8, GREEN), (4, INK), (3, GRAY)]:
        ax.plot(clips, curves[bits], color=color, lw=2, label=f"{bits} bits")
        i = best[bits]
        ax.plot(clips[i], curves[bits][i], "o", color=color, ms=8)
    ax.set_yscale("log"); ax.set_xlabel("clip range (where the grid ends)")
    ax.set_ylabel("mean squared error"); ax.legend(loc="center right")
    ax.set_title("Each dot is the best clip range for that number of bits")
    _show(fig)


def draw_rows(W, sizes):
    fig, axes = plt.subplots(4, 1, figsize=(9, 3.9), sharex=True)
    for i, ax in enumerate(axes):
        _line(ax, -2.6, 2.6)
        ax.scatter(W[i], np.zeros(W.shape[1]), s=22, color=BLUE, alpha=0.6)
        ax.set_ylim(-0.5, 0.5); _bare(ax)
        ax.set_ylabel(f"row {i + 1}\nsize {sizes[i]:g}", rotation=0, ha="right",
                      va="center")
    axes[0].set_title("Four rows of one weight table, on the same axis")
    _show(fig)


def draw_row_errors(one, own):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(1, 5)
    for off, vals, color, name in [(-0.19, one, GRAY, "one scale"),
                                   (0.19, own, INK, "a scale for each row")]:
        ax.bar(x + off, vals, 0.36, color=color, label=name)
        for a, v in zip(x + off, vals):
            ax.text(a, v + 0.02, f"{v:.2f}", ha="center", color=INK, fontsize=10)
    ax.set_xticks(x, [f"row {i}" for i in x]); ax.set_ylim(0, 1.3)
    ax.set_ylabel("relative error"); ax.legend(loc="upper left")
    ax.set_title("One scale loses the small rows")
    _show(fig)


def draw_chars(chars, text):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    names = ["space" if c == " " else c for c in chars]
    ax.bar(names, [text.count(c) for c in chars], color=BLUE)
    ax.set_ylabel("count"); ax.set_title("How often each character appears in the text")
    ax.tick_params(axis="x", labelsize=9.5)
    _show(fig)


def draw_training(losses):
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.plot(losses, color=INK, lw=1.2)
    ax.set_xlabel("training step"); ax.set_ylabel("training loss")
    ax.set_title("The tiny GPT learns the grammar")
    _show(fig)


def draw_layer(w):
    w = w.detach().numpy()
    fig, ax = plt.subplots(figsize=(9, 3.1))
    counts = ax.hist(w.ravel(), bins=60, color=BLUE)[0]
    levels = np.arange(-7, 8) * np.abs(w).max() / 7
    ax.vlines(levels, 0, counts.max() * 1.05, color=AMBER, lw=1.4, label="4-bit levels")
    ax.set_ylim(0, counts.max() * 1.3)
    ax.set_xlabel("value of the weight"); ax.set_ylabel("how many weights")
    ax.legend(); ax.set_title("One trained weight table, with one grid over all of it")
    _show(fig)


def draw_quality(results, base):
    fig, ax = plt.subplots(figsize=(8, 4))
    bits = sorted(results)
    ax.plot(bits, [results[b][0] for b in bits], "o--", color=GRAY, ms=8,
            label="one scale")
    ax.plot(bits, [results[b][1] for b in bits], "o-", color=INK,
            label="a scale for each row")
    ax.axhline(base, color=BLUE, ls=":", lw=2, label=f"32 bits: {base:.3f}")
    for b, dx, ha in [(2, -8, "right"), (3, -8, "right")]:
        ax.annotate(f"{results[b][1]:.3f}", (b, results[b][1]), xytext=(dx, -12),
                    textcoords="offset points", color=INK, ha=ha)
        ax.annotate(f"{results[b][0]:.3f}", (b, results[b][0]), xytext=(8, 2),
                    textcoords="offset points", color=INK)
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off(); ax.set_xticks(bits); ax.set_ylim(0.2, 6); ax.set_xlim(1.4, 8.3)
    ax.set_xlabel("bits for each weight"); ax.set_ylabel("validation loss")
    ax.legend(); ax.set_title("The loss holds, and then climbs fast")
    _show(fig)


def draw_repair(panels):
    """panels: list of (title, weights before, weights after). Grid 0.2."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True)
    for ax, (title, old, new) in zip(axes, panels):
        for i, (a, b) in enumerate(zip(old, new)):
            y = 1 - i
            _line(ax, -0.02, 0.62, [0.0, 0.2, 0.4, 0.6], y=y, h=0.12)
            ax.plot([a, b], [y + 0.3, y], color=ROSE, lw=2)
            ax.plot(a, y + 0.3, "o", color=BLUE, ms=9)
            ax.plot(b, y, "o", color=GREEN, ms=10, zorder=3)
            ax.text(a - 0.025, y + 0.3, f"{a:.2f}", ha="right", va="center",
                    color=BLUE)
            ax.text(b + 0.012, y - 0.33, f"{b:.1f}", ha="center", color=GREEN)
        ax.set_title(title); ax.set_xlim(-0.04, 0.64); ax.set_ylim(-0.6, 1.6)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.set_yticks([1, 0], ["weight 1", "weight 2"])
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    _show(fig)


def draw_inputs(X):
    C = np.corrcoef(X.T) - np.eye(X.shape[1])
    i, j = np.unravel_index(np.argmax(C), C.shape)
    fig, ax = plt.subplots(figsize=(5, 3.8))
    ax.scatter(X[:, i], X[:, j], s=12, color=INK, alpha=0.45, lw=0)
    ax.set_xlabel(f"input number {i + 1}"); ax.set_ylabel(f"input number {j + 1}")
    ax.set_title("Two inputs that rise and fall together")
    _show(fig)


def draw_compare(rows):
    """rows: list of (bits, nearest, compensated) for weights and outputs."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, k, title in [(axes[0], 1, "weight error: larger"),
                         (axes[1], 2, "output error: smaller")]:
        x = np.arange(len(rows))
        for off, m, color, name in [(-0.19, 0, GRAY, "nearest level"),
                                    (0.19, 1, INK, "compensated")]:
            vals = [r[k][m] for r in rows]
            ax.bar(x + off, vals, 0.36, color=color, label=name)
            for a, v in zip(x + off, vals):
                ax.text(a, v * 1.03, f"{v:.3f}", ha="center", color=INK, fontsize=9.5)
        ax.set_xticks(x, [f"{r[0]} bits" for r in rows]); ax.set_title(title)
        ax.set_ylim(0, 1.45 * max(max(r[k]) for r in rows))
        ax.legend(loc="upper left")
    _show(fig)


def draw_outputs(items):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for i, (name, value, color) in enumerate(items):
        ax.barh(i, value, color=color, height=0.6)
        ax.text(value + 0.04, i, f"{value:.1f}", va="center", color=INK)
    ax.set_yticks(range(len(items)), [n for n, _, _ in items]); ax.invert_yaxis()
    ax.set_xlim(0, 2.9); ax.set_xlabel("output of the two weights")
    ax.set_title("Protecting the weight that reads the input 20")
    _show(fig)


def draw_feature_sizes(X):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.bar(np.arange(1, X.shape[1] + 1), np.abs(X).mean(axis=0), color=INK)
    ax.set_xticks(np.arange(1, X.shape[1] + 1)); ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("input number"); ax.set_ylabel("typical size")
    ax.set_title("Two inputs are about twenty times larger than the rest")
    _show(fig)


def draw_powers(powers, errors):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(powers, errors, "o", color=ROSE, ms=10)
    for p, e in zip(powers, errors):
        ax.text(p, e + 0.004, f"{e:.3f}", ha="center", color=INK)
    ax.set_xticks(powers); ax.set_xlim(-0.1, 1.1); ax.set_ylim(0, 0.09)
    ax.set_xlabel("power (0 means plain rounding)"); ax.set_ylabel("output error")
    ax.set_title("A middle power gives the smallest output error")
    _show(fig)


def draw_stairs(ste, true):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    w = np.linspace(-0.2, 0.8, 1001)
    level = np.where(w < 0.5, 0.0, 1.0)
    for ax, path, title in [(axes[0], ste, "Straight-through: the weight moves"),
                            (axes[1], true, "True slope 0: the weight stays")]:
        ax.plot(w[w < 0.5], level[w < 0.5], color=AMBER, lw=2.5)
        ax.plot(w[w >= 0.5], level[w >= 0.5], color=AMBER, lw=2.5)
        ax.plot(path, np.round(path), "o", color=BLUE, ms=8, zorder=3)
        ax.plot(path[0], np.round(path[0]), "o", color=BLUE, ms=13, mfc="none")
        ax.axvline(0.5, color=GRAY, ls=":", lw=1.2)
        ax.set_title(title); ax.set_xlabel("full-precision weight w")
        ax.set_ylim(-0.3, 1.3)
    axes[0].set_ylabel("level used in the forward pass", color=AMBER)
    axes[0].text(ste[0], -0.2, "start", ha="center", color=BLUE)
    axes[0].text(ste[-1], 1.12, f"w = {ste[-1]:.2f}", ha="left", color=BLUE)
    axes[1].text(true[0], -0.2, "all 4 steps", ha="center", color=BLUE)
    _show(fig)


def draw_qat(steps, losses, before, base, guess):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(steps, losses, "o-", color=INK, label="2 bits, training with rounding")
    ax.plot(0, before, "s", color=GRAY, ms=9,
            label=f"2 bits, no training: {before:.2f}")
    ax.axhline(guess, color=GRAY, ls="--", label=f"guessing: {guess:.2f}")
    ax.axhline(base, color=BLUE, ls=":", lw=2, label=f"32 bits: {base:.2f}")
    ax.annotate(f"{losses[-1]:.2f}", (steps[-1], losses[-1]), xytext=(-8, 10),
                textcoords="offset points", color=INK)
    ax.set_xlabel("training step"); ax.set_ylabel("validation loss")
    ax.set_ylim(0, 4.6); ax.legend(loc="upper right", ncol=2, fontsize=9.5)
    ax.set_title("Training with the rounding inside")
    _show(fig)


def draw_masks(table, single, rows):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    big = np.abs(table).max()
    for ax, mask, title in [(axes[0], np.ones_like(table), "all 80 weights"),
                            (axes[1], single, "smallest half removed"),
                            (axes[2], rows, "4 whole rows removed")]:
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                kept = mask[i, j] != 0
                alpha = 0.12 + 0.5 * abs(table[i, j]) / big if kept else 0.35
                ax.add_patch(plt.Rectangle((j, i), 0.92, 0.92, lw=0, alpha=alpha,
                                           fc=BLUE if kept else GRAY))
        ax.set_xlim(0, table.shape[1]); ax.set_ylim(table.shape[0], 0)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)
    fig.suptitle("Stronger blue: larger weight.  Gray: removed.", y=0.04, fontsize=10.5)
    _show(fig)


def draw_pruning(levels, single, units, base):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(levels, single, "o-", color=INK, label="single weights, all linear layers")
    ax.plot(levels, units, "s--", color=GRAY, label="whole hidden units, feed-forward")
    ax.axhline(base, color=BLUE, ls=":", lw=2, label="nothing removed")
    ax.set_xticks(levels, [f"{x:.0%}" for x in levels])
    ax.set_xlabel("share removed"); ax.set_ylabel("validation loss")
    ax.legend(); ax.set_title("Pruning with no new training")
    _show(fig)


def draw_bytes(names, values, colors, title, unit=""):
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    ax.bar(names, values, color=colors, width=0.62)
    for i, v in enumerate(values):
        ax.text(i, v + max(values) * 0.02, f"{v:g}{unit}", ha="center", color=INK)
    ax.set_ylim(0, max(values) * 1.18); _bare(ax); ax.set_title(title)
    _show(fig)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. How a number is stored
#
# **Why now:** to store numbers in less space, we must first know how a number is stored.
#
# A **float16** is a number stored in 16 bits. It splits them into three parts:
# 1 bit for the **sign**, 5 for the **exponent** and 10 for the **fraction**.
#
# $$\text{value} = (-1)^{\text{sign}} \times 2^{\text{exponent} - 15} \times \left(1 + \frac{\text{fraction}}{1024}\right)$$
#
# The sign says plus or minus. The exponent picks a range, such as 2 to 4.
# The fraction picks a place inside that range.
# (The formula covers ordinary numbers, not 0 or infinity.)
#
# Take −2.5. It equals −1.25 × 2¹. So the sign is 1, the exponent field is 16,
# and the fraction field is 256, because 256 / 1024 = 0.25.

# %%
# CORE: ask NumPy for the raw bits of a float16 and cut them in three.
def float16_fields(x):
    bits = int(np.float16(x).view(np.uint16))    # the 16 bits as a whole number
    sign = bits >> 15                            # the first bit
    exponent = (bits >> 10) & 0b11111            # the next 5 bits
    fraction = bits & 0b1111111111               # the last 10 bits
    return sign, exponent, fraction

print(float16_fields(-2.5))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.float16(x)` | Rounds `x` to the nearest float16. |
# | `.view(np.uint16)` | Reads the same 16 bits as a whole number. |
# | `>>` | Drops bits from the right end. |
# | `&` | Keeps only the last bits. |
#
# The output is (1, 16, 256), the three fields from the text.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bits(-2.5, *float16_fields(-2.5))

# %% [markdown]
# **Guess first:** we store 0.31 in float16. Do we get 0.31 back?

# %%
# CORE: rebuild each value from its three fields.
for x in [0.31, 1.0, -2.5, 1000.0]:
    s, e, f = float16_fields(x)
    rebuilt = (-1) ** s * 2.0 ** (e - 15) * (1 + f / 1024)
    print(f"{x:8.2f}   bits {s:01b} {e:05b} {f:010b}   rebuilt {rebuilt:.8f}")

# %% [markdown]
# **Notice:** 0.31 comes back as 0.31005859. It is the nearest value that float16 can hold.
# The other three numbers come back exactly.
#
# The formula builds a few fixed values. Here is the idea with a toy float.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_grids()

# %% [markdown]
# Each amber tick is a number that the format can hold. A float puts many near small numbers.
# An integer grid puts them at equal distances.
#
# **Guess first:** in float16, the gap between 1 and 2 is 0.00098.
# How large is the gap between 4 and 8?

# %%
# CORE: the gap from a float16 to the next one.
for x in [0.01, 0.1, 1.0, 4.0, 10.0, 100.0, 1000.0, 10000.0]:
    gap = float(np.spacing(np.float16(x)))
    print(f"near {x:8.2f}   gap: {gap:.7f}   gap / number: {gap / x:.5f}")

# %% [markdown]
# **Answer:** 0.0039, four times more. The gap doubles at 2 and again at 4.
# The last column stays between 0.0005 and 0.001. So the error **relative** to the number stays small.
#
# A **bfloat16** also has 16 bits. It has 8 exponent bits and only 7 fraction bits.
#
# **Guess first:** bfloat16 has fewer fraction bits. What does it get for them?

# %%
# CORE: the same 0.31 in two 16-bit formats.
for dtype, m in [(torch.float16, 10), (torch.bfloat16, 7)]:
    back = torch.tensor(0.31, dtype=dtype).item()
    gap = 2.0 ** (-2 - m)                  # 0.31 lies between 2**-2 and 2**-1
    print(f"{str(dtype):15s} 0.31 -> {back:.5f}   gap {gap:.6f}"
          f"   largest number {torch.finfo(dtype).max:.3g}")

# %% [markdown]
# **Answer:** a much wider range. The price is a gap eight times as wide: 0.001953 against 0.000244.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_float_gaps([0.01, 0.1, 1, 4, 10, 100, 1000, 10000])

# %% [markdown]
# | Format | Bits for sign, exponent, fraction | Character |
# |---|---|---|
# | float32 (4 bytes) | 1, 8, 23 | very fine and very wide |
# | float16 (2 bytes) | 1, 5, 10 | finer, narrow range |
# | bfloat16 (2 bytes) | 1, 8, 7 | coarser, wide range |
# | int8 (1 byte) | no parts: a whole number from −128 to 127 | equal steps |
#
# **Keep this:** a float has small gaps near 0 and large gaps far from 0.
# An integer grid has one gap everywhere.
#
# ## 2. Sixteen levels
#
# **Why now:** floats can hold an atom and a galaxy. Our weights lie between −1 and 1.
# We need a smaller ruler.
#
# Here are the five weights of the week.

# %%
# CORE: the five weights.
w = np.array([-0.62, -0.10, 0.04, 0.31, 0.95])
print(w)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_weights(w, "Five weights on a number line")

# %% [markdown]
# With 4 bits we have 16 patterns: the integers 0 to 15. Each integer is one **level** on the line.
# Storing a weight as the integer of a level is called **quantization**.
#
# Two numbers describe the grid:
#
# - the **scale** $s$: the distance between two neighboring levels,
# - the **zero point** $z$: the integer that stands for the real number 0.
#
# We build them by hand. **Step 1:** how wide is the range?

# %%
# CORE: the range of the weights.
lo, hi = w.min(), w.max()
print(f"from {lo} to {hi}: range {hi - lo:.2f}")

# %% [markdown]
# The range is 1.57. **Step 2:** 16 levels have 15 gaps between them.

# %%
# CORE: the scale is the range divided by the number of gaps.
s = (hi - lo) / 15
print(f"s = {hi - lo:.2f} / 15 = {s:.4f}")

# %% [markdown]
# **Guess first:** which integer stands for 0: the integer 0, 6 or 8?

# %%
# CORE: the zero point counts the gaps from the bottom up to 0.
z = round(-lo / s)
print(f"0.62 / s = {-lo / s:.2f}   z = {z}")

# %% [markdown]
# **Answer:** 6. There are about six gaps between −0.62 and 0.
#
# **Step 3:** each weight becomes an integer.

# %%
# CORE: divide by the scale, round, add the zero point.
q = np.round(w / s).astype(int) + z
print("q =", q)

# %% [markdown]
# Only these five small integers are stored, with `s` and `z`.
# **Step 4:** to use a weight, we restore it.

# %%
# CORE: restore the weights and measure the errors.
w_hat = s * (q - z)
print("restored:", w_hat)
print("errors  :", np.abs(w_hat - w))

# %% [markdown]
# The errors are 0.008, 0.005, 0.040, 0.004 and 0.008.
# The weight 0.04 has the largest one. It lies far from both neighboring levels.
#
# The two formulas you used are:
#
# $$q = \text{clip}\left(\text{round}(x / s) + z,\; q_{min},\; q_{max}\right) \qquad \hat{x} = s\,(q - z)$$
#
# | Sign | What it is | Here |
# |---|---|---|
# | $x$, $\hat{x}$ | the original weight and the restored one | 0.31 and 0.314 |
# | $q$ | the stored integer | 0 to 15 |
# | $s$ | the scale | 0.1047 |
# | $z$ | the zero point | 6 |
# | clip | a value below $q_{min}$ or above $q_{max}$ is moved to that end | ends 0 and 15 |
#
# As functions, for any number of bits:

# %%
# CORE: the scale and zero point for any array and any number of bits.
def affine_params(x, bits):
    lo, hi = min(x.min(), 0.0), max(x.max(), 0.0)      # the range must contain 0
    scale = (hi - lo) / (2 ** bits - 1)
    return scale, int(round(-lo / scale))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `min(..., 0.0)`, `max(..., 0.0)` | Widens the range so that it holds 0. |
# | `scale = ...` | The range divided by the number of gaps, $2^b - 1$. |
# | `int(round(-lo / scale))` | The integer of the level at 0. |

# %%
# CORE: there and back.
def quantize(x, scale, zero, bits):
    return np.clip(np.round(x / scale) + zero, 0, 2 ** bits - 1).astype(int)

def dequantize(q, scale, zero):
    return scale * (q - zero)

# %% [markdown]
# `np.clip` moves any integer below 0 or above $2^b - 1$ to that end.

# %%
# CORE: the whole round trip at 4 bits.
scale, zero = affine_params(w, 4)
q = quantize(w, scale, zero, 4)
w_hat = dequantize(q, scale, zero)
print(f"scale = {scale:.4f}   zero point = {zero}")
for a, b, c in zip(w, q, w_hat):
    print(f"{a:6.2f}  ->  {b:2d}  ->  {c:7.4f}    error {c - a:+.4f}")
print(f"largest possible rounding error: scale / 2 = {scale / 2:.4f}")

# %% [markdown]
# **Notice:** every error is at most half a scale, 0.052. The functions give the same integers as your steps.
# The weight 0 would become 6 and return as exactly 0. That matters, because models hold many zeros.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_snap(w, s * (np.arange(16) - z), range(16), w_hat, "Each weight snaps to a level")

# %% [markdown]
# **Your turn:** with how many bits is every error below 0.02? Guess, then run.

# %%
# CORE: the largest error for different numbers of bits.
for bits in [2, 3, 4, 5, 6, 8]:
    scale, zero = affine_params(w, bits)
    back = dequantize(quantize(w, scale, zero, bits), scale, zero)
    print(f"{bits} bits: largest error {np.abs(back - w).max():.3f}")

# %% [markdown]
# **Answer:** 5 bits (0.012). With 4 bits the largest error is still 0.040.
#
# **One more task, on paper:** weights run from −0.5 to 1.0 and you have 2 bits.
# What are `s` and `z`? Write your answer before you run the cell.

# %%
# CORE: check your paper answer.
s_paper, z_paper = affine_params(np.array([-0.5, 1.0]), 2)
print(f"s = {s_paper}   z = {z_paper}")

# %% [markdown]
# Four levels have three gaps, so `s` = 1.5 / 3 = 0.5. The integer 1 stands for 0.
#
# ### With or without a zero point
#
# - **Asymmetric** quantization (above) has a zero point. It fits lopsided data.
# - **Symmetric** quantization fixes the zero point at 0. The integers run from $-q_{max}$ to $q_{max}$.
# - Here $q_{max} = 2^{b-1} - 1$, which is 7 at 4 bits.
# - Weights lie roughly around 0, so symmetric is the usual choice for them.
#
# The next function quantizes and restores in one go. It shows the damage in ordinary floats.

# %%
# CORE: symmetric quantization, there and back.
def fake_quant(x, bits, clip=None):
    qmax = 2 ** (bits - 1) - 1
    clip = np.abs(x).max() if clip is None else clip     # where the grid ends
    s = clip / qmax
    return np.clip(np.round(x / s), -qmax, qmax) * s

print("4-bit symmetric:", fake_quant(w, 4))

# %% [markdown]
# | Line | With our five weights at 4 bits |
# |---|---|
# | `qmax = ...` | 7 |
# | `clip = ...` | 0.95, the largest size |
# | `s = clip / qmax` | 0.95 / 7 = 0.1357 |
# | `np.round(x / s)` | the integers −5, −1, 0, 2, 7 |
# | `... * s` | back as −0.679, −0.136, 0, 0.271, 0.95 |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_snap(w, np.arange(-7, 8) * 0.95 / 7, range(-7, 8), fake_quant(w, 4),
          "A symmetric grid: 0 is in the middle")

# %%
# CORE: how many levels does a symmetric grid have?
print("levels at 8, 4, 2 bits:", [2 * (2 ** (b - 1) - 1) + 1 for b in (8, 4, 2)])

# %% [markdown]
# At 2 bits only three levels are left: $-s$, 0 and $s$.
#
# **Keep this:** store an integer and a scale. Inside the grid, the error is at most half a scale.
#
# ## 3. Where should the grid end?
#
# **Why now:** the grid reached the largest weight. Is that wise?
#
# We make 10,000 weights. Ten of them are **outliers**: far larger than the rest.

# %%
# CORE: many small weights and ten large ones.
rng = np.random.default_rng(0)
weights = np.concatenate([rng.normal(0, 0.1, 9990), rng.normal(0, 0.8, 10)])
print("standard deviation:", weights.std().round(3))
print("largest magnitude :", np.abs(weights).max().round(3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_outliers(weights)

# %% [markdown]
# The height axis is stretched (a log scale), so that single weights stay visible.
# The **standard deviation** is the typical distance from the average: about 0.1. The largest weight is 1.07.
# (The page's simulator uses another set of weights, so its numbers differ.)
#
# A grid can now go two ways:
#
# - Reach every weight. The levels are far apart, so every weight gets a larger **rounding error**.
# - End earlier and **clip**: a weight outside is pulled in to the last level. That is the **clipping error**.
#
# **Guess first:** one weight is 1.5. All others are between −0.05 and 0.05.
# The grid has 4 bits and reaches 1.5. What happens to the others?

# %%
# CORE: one large weight and three small ones, no clipping.
print(fake_quant(np.array([1.5, 0.05, -0.03, 0.02]), 4) + 0.0)   # no "-0."

# %% [markdown]
# **Answer:** they become 0. The scale is 1.5 / 7 = 0.21. Anything below half of that rounds to 0.
#
# Now try one clip range by hand on our 10,000 weights. The grid ends at 0.5.

# %%
# CORE: one clip range, 4 bits, and the two kinds of error.
back = fake_quant(weights, 4, clip=0.5)
outside = np.abs(weights) > 0.5
squared = (back - weights) ** 2
print("weights outside the grid:", outside.sum())
print(f"rounding part: {squared[~outside].sum() / len(weights):.2e}")
print(f"clipping part: {squared[outside].sum() / len(weights):.2e}")
print(f"mean squared error: {squared.mean():.2e}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `clip=0.5` | The last level is at 0.5 and at −0.5. |
# | `outside` | True for each weight beyond the last level. |
# | `squared` | The squared error of each weight. |
# | the two parts | The errors inside and outside the grid. Together they give the mean. |
#
# The mean squared error is the average of the squared errors. Compare a short grid and a long one.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_long_short(weights, np.abs(weights).max(), 0.26)

# %% [markdown]
# The long grid has few levels where the weights are. The short grid has many there.
# Now try 120 clip ranges, for 8, 4 and 3 bits.

# %%
# CORE: the error for each clip range, and the best one.
clips = np.linspace(0.05, np.abs(weights).max(), 120)
curves, best = {}, {}
for bits in [8, 4, 3]:
    mse = [((fake_quant(weights, bits, c) - weights) ** 2).mean() for c in clips]
    curves[bits], best[bits] = mse, int(np.argmin(mse))
    i = best[bits]
    print(f"{bits} bits: best clip {clips[i]:.2f}, error {mse[i]:.2e};"
          f"  no clipping: error {mse[-1]:.2e}")

# %% [markdown]
# **Notice:** `mse[-1]` is the error at the widest range, where nothing is clipped.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sweep(clips, curves, best)

# %% [markdown]
# With 8 bits there are enough levels to cover the outliers: clipping hardly helps.
# With 4 or 3 bits it is much better to give up a few outliers.
#
# **Keep this:** a long grid rounds coarsely and a short grid clips. With few bits, end the grid early.
#
# ## 4. Who shares a grid?
#
# **Why now:** one large weight spoils the grid for all. So who has to share a grid?
#
# A weight table has rows. Their sizes are often very different.
# We make four rows with typical sizes 1, 0.5, 0.1 and 0.02.

# %%
# CORE: four rows of very different sizes.
row_sizes = np.array([1.0, 0.5, 0.1, 0.02])
W = rng.normal(size=(4, 64)) * row_sizes[:, None]
print("shape:", W.shape, "  largest in each row:", np.abs(W).max(axis=1))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows(W, row_sizes)

# %% [markdown]
# Row 4 is so small that its dots sit on top of each other.
#
# Two choices:
#
# - **One scale** for the whole table. This is called **per tensor**. (A tensor is an array of numbers.)
# - **A scale for each row.** This is called **per channel**.
#
# **Guess first:** with one scale at 4 bits, what happens to row 4?

# %%
# CORE: quantize the table in both ways.
per_tensor = fake_quant(W, 4)
per_channel = np.stack([fake_quant(row, 4) for row in W])
print("zeros in row 4, one scale    :", (per_tensor[3] == 0).sum(), "of 64")
print("zeros in row 4, scale per row:", (per_channel[3] == 0).sum(), "of 64")

# %% [markdown]
# **Answer:** the whole row becomes 0. The one scale was set by row 1.
#
# To compare rows of different sizes, we use the **relative error**:
# the size of the error, divided by the size of the row.

# %%
# CORE: the relative error of each row.
def relative_error(a, b):
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)

one, own = relative_error(per_tensor, W), relative_error(per_channel, W)
print("one scale           :", one)
print("a scale for each row:", own)

# %% [markdown]
# `np.linalg.norm` gives the size of a row: square each value, add, take the square root.
# An error of 1.0 means that the whole row is lost.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_row_errors(one, own)

# %% [markdown]
# A scale for each row costs almost nothing. Real methods also use one scale for each group of 32 weights.
# A 16-bit scale for 32 weights costs 16 / 32 = half a bit for each weight.
#
# **Keep this:** give each row, or each small group, its own scale.
#
# ## 5. What it does to a real model
#
# **Why now:** the errors look small. But does the model still predict well?
#
# We need a trained model whose quality we can measure. We use a small character-level GPT,
# the same design you built in week 21. It learns sentences from a little grammar.
# Real models are far larger, but the steps are the same.

# %%
# CORE: the text the model will learn.
rng_text = np.random.default_rng(1)
names = ["the fox", "a sailor", "the old baker", "my sister", "the engineer",
         "a quiet child"]
verbs = ["finds", "paints", "repairs", "carries", "forgets", "borrows"]
things = ["a red lantern", "the broken clock", "two silver keys", "an empty boat",
          "the long letter", "a warm loaf"]
places = ["near the harbor", "after the storm", "behind the mill", "before sunrise",
          "on the bridge"]

# %% [markdown]
# Each sentence takes one item from each of the four lists.

# %%
# CORE: 4,000 random sentences, turned into character numbers.
def sentence():
    pick = lambda options: options[rng_text.integers(len(options))]
    return f"{pick(names)} {pick(verbs)} {pick(things)} {pick(places)}. "

text = "".join(sentence() for _ in range(4000))
chars = sorted(set(text))
data = torch.tensor([chars.index(c) for c in text])

# %% [markdown]
# `chars` lists every different character. `data` holds the text as a list of their positions.

# %%
# CORE: keep the last tenth of the text for checking.
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
print(text[:120])
print("characters:", len(data), "  vocabulary:", len(chars))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_chars(chars, text)

# %% [markdown]
# The model sees 26 different characters, and the space is the most common one.
# The next two cells build the model. You wrote both parts in earlier weeks.

# %%
# CORE: one transformer block (one definition).
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(
            B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `ln1`, `ln2` | Layer normalization (week 18). |
# | `qkv`, `proj` | The linear layers of attention. |
# | `up`, `down` | The feed-forward network: 4 times wider, then back. |
# | `x + ...` | The two residual connections. |
#
# The linear layers hold the weight tables that we will quantize.

# %%
# CORE: the whole model (one definition).
class TinyGPT(nn.Module):
    def __init__(self, vocab, d=48, heads=4, layers=2, ctx=48):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `tok`, `pos` | A vector for each character and for each position. |
# | `blocks` | Two blocks in a row. |
# | `ln`, `head` | Turn each vector into one score for each character. |

# %%
# CORE: take 24 random pieces of text, and the next character at each place.
def batch(source, size=24, ctx=48, gen=None):
    i = torch.randint(0, len(source) - ctx - 1, (size,), generator=gen)
    x = torch.stack([source[j:j + ctx + 1] for j in i])
    return x[:, :-1], x[:, 1:]

# %% [markdown]
# `x` is what the model reads. `y` is the same text moved one character to the left.

# %%
# CORE: the loss on text that the model never trains on.
@torch.no_grad()
def val_loss(model):
    gen = torch.Generator().manual_seed(7)     # the same test pieces every time
    total = 0.0
    for _ in range(4):
        x, y = batch(val_data, 48, gen=gen)
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    return total / 4

# %% [markdown]
# This number is the **validation loss**. It is our measure of quality for the rest of the week.
# The next cell trains the model for 501 steps.

# %%
# CORE: train the model.
torch.manual_seed(0)
model = TinyGPT(len(chars))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
history = []
for step in range(501):
    x, y = batch(train_data)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step(); history.append(loss.item())

# %% [markdown]
# `history` keeps the loss of every step. The next cell prints a few of them.

# %%
# CORE: how good is the trained model?
for step in range(0, 501, 100):
    print(f"step {step:3d}   training loss {history[step]:.3f}")
base_loss = val_loss(model)
print(f"validation loss with 32-bit weights: {base_loss:.4f}")

# %% [markdown]
# The loss falls from 3.456 to about 0.23. The validation loss with 32-bit weights is 0.2299.
# The number to beat is this one.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_training(history)

# %% [markdown]
# Here is one of its weight tables. It is the data we will now quantize.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_layer(model.blocks[0].up.weight)

# %% [markdown]
# Most weights are near 0 and a few are far out, as in section 3.
#
# **Post-training quantization** means: take the finished model and quantize its weights.
# Nothing is trained.

# %%
# CORE: symmetric quantization in PyTorch, one scale per row or one in all.
def fake_quant_torch(w, bits, per_channel=True):
    qmax = 2 ** (bits - 1) - 1
    biggest = w.abs().amax(dim=1, keepdim=True) if per_channel else w.abs().max()
    s = (biggest / qmax).clamp(min=1e-8)
    return torch.clamp(torch.round(w / s), -qmax, qmax) * s + 0.0    # no "-0.0"

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `amax(dim=1, ...)` | The largest size in each row. |
# | `clamp(min=1e-8)` | Avoids a division by 0 for an empty row. |
# | the last line | Divide, round, clip, multiply back. |

# %%
# CORE: a copy of the model with every linear weight table quantized.
def quantized_copy(model, bits, per_channel=True):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for layer in m.modules():
            if isinstance(layer, nn.Linear):
                layer.weight.copy_(fake_quant_torch(layer.weight, bits, per_channel))
    return m

# %% [markdown]
# Embeddings, normalizations and biases stay at 32 bits. Real tools often do the same.
#
# First look at the weights alone. **Guess first:** what does one bit less do to the rounding error?

# %%
# CORE: the typical rounding error in one weight table.
table = model.blocks[0].up.weight.detach()
for bits in [6, 5, 4, 3, 2]:
    error = (fake_quant_torch(table, bits) - table).abs().mean().item()
    print(f"{bits} bits: typical rounding error {error:.5f}")

# %% [markdown]
# **Answer:** it grows about twofold at each of the first three steps.
# From 3 to 2 bits it grows about threefold, because 7 levels become 3.
#
# **Guess first:** at how many bits does the *loss* of the model start to climb?

# %%
# CORE: the loss of the model at each number of bits.
results = {}
print("bits   one scale   a scale for each row")
for bits in [8, 6, 5, 4, 3, 2]:
    results[bits] = [val_loss(quantized_copy(model, bits, pc)) for pc in (False, True)]
    print(f"{bits:4d}   {results[bits][0]:9.4f}   {results[bits][1]:12.4f}")
print(f"  32   {base_loss:9.4f}   {base_loss:12.4f}")
print("loss for guessing every character equally:", round(math.log(len(chars)), 3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_quality(results, base_loss)

# %% [markdown]
# **Answer:** down to 5 bits the loss hardly moves. At 4 bits the two lines part: 0.240 and 0.274.
# At 2 bits, with a scale for each row, the loss is 3.1. That is close to guessing (3.26).
# The loss is drawn on a log scale.
#
# **Your turn:** the loss may rise by at most 0.02. What is the smallest number of bits?
# Read the table before the next cell.

# %%
# CORE: the smallest number of bits that stays within 0.02.
for column, name in [(0, "one scale"), (1, "a scale for each row")]:
    good = [b for b in results if results[b][column] - base_loss <= 0.02]
    print(f"{name:20s}: {min(good)} bits")

# %% [markdown]
# **Answer:** 4 bits with a scale for each row. With one scale you need 5.
#
# **Keep this:** each bit less about doubles the rounding error. The loss stays flat for a while, then climbs fast.
#
# ## 6. Look at the output, not at the weight
#
# **Why now:** at 3 bits we lose quality. Before we train again, there are two cheaper repairs.
#
# Both repairs use **calibration data**: a small set of real inputs for the model.
#
# ### Repair 1: cancel the error (the idea behind GPTQ)
#
# Two weights, 0.28 and 0.27, read the same input, which is 1. The grid has a gap of 0.2.
# The output should be 0.28 + 0.27 = 0.55.

# %%
# CORE: round each weight to its nearest level.
two = np.array([0.28, 0.27])
nearest = np.round(two / 0.2) * 0.2
print("rounded:", nearest)
print(f"output {nearest.sum():.2f}, error {nearest.sum() - two.sum():+.2f}")

# %% [markdown]
# The output is 0.40, not 0.55. Both errors point the same way, so they add up.
#
# Now round one weight at a time. After the first one, move the second to make up for the error.

# %%
# CORE: round the first weight, then move the second.
first = np.round(two[0] / 0.2) * 0.2
error = first - two[0]
moved = two[1] - error                      # make up for the first error
second = np.round(moved / 0.2) * 0.2
print(f"first {first:.1f} (error {error:+.2f}), second moved to {moved:.2f}")
print(f"output {first + second:.2f}, error {first + second - two.sum():+.2f}")

# %% [markdown]
# The second weight moves to 0.35 and then rounds to 0.4. The output error shrinks from −0.15 to +0.05.
#
# **Guess first:** are the new weights nearer to the old ones?

# %%
# CORE: the distance from the old weights.
repaired = np.array([first, second])
print(f"nearest level: {np.linalg.norm(nearest - two):.3f}")
print(f"repaired     : {np.linalg.norm(repaired - two):.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_repair([("Round each: output 0.40", two, nearest),
             ("Cancel the error: output 0.60", two, repaired)])

# %% [markdown]
# **Answer:** no, they are further away: 0.153 against 0.106. Yet the output is better.
#
# A real layer has many inputs, and many rise and fall together.
# We build a layer with 24 inputs and 16 outputs, and inputs that share 4 hidden causes.

# %%
# CORE: inputs that rise and fall together, and a weight table.
n_in, n_out = 24, 16
shared = rng.normal(size=(4, n_in))                    # 4 hidden causes

def layer_inputs(n):
    return rng.normal(size=(n, 4)) @ shared + 0.5 * rng.normal(size=(n, n_in))

X_cal = layer_inputs(512)                              # calibration inputs
W_layer = rng.normal(size=(n_out, n_in)) * 0.3

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_inputs(X_cal)

# %% [markdown]
# Here the two inputs move together. So an error on one weight can be cancelled with the other.
#
# The next function does your two steps for a whole row.
# It asks: which shift of the free weights keeps the output closest? That is a least-squares problem.
# The table $H = X^\top X$ records which inputs move together.

# %%
# CORE: round one row, and re-fit the free weights after each step (one definition).
def compensated_rounding(w, X, bits):
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(w).max() / qmax
    H = X.T @ X + 1e-2 * len(X) * np.eye(X.shape[1])     # adds stability
    w = w.copy()
    for j in range(len(w)):
        rounded = np.clip(np.round(w[j] / s), -qmax, qmax) * s
        delta = rounded - w[j]
        w[j] = rounded
        if j + 1 < len(w):
            w[j + 1:] += np.linalg.solve(H[j + 1:, j + 1:], -H[j + 1:, j] * delta)
    return w

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `s = ...` | The scale of this row, as before. |
# | `H = X.T @ X + ...` | Which inputs move together. |
# | `rounded`, `delta` | Round weight `j` and note its error. |
# | `w[j + 1:] += ...` | Shift the weights that are still free, to cancel that error. |
#
# `np.linalg.solve(A, b)` finds the list `v` for which `A @ v = b`. Here `v` is the shift.

# %%
# CORE: how far is the output from the true output?
def output_error(W_q, X):
    return np.linalg.norm(X @ (W_q - W_layer).T) / np.linalg.norm(X @ W_layer.T)

X_test = layer_inputs(512)                   # fresh inputs, not used for calibration

# %% [markdown]
# `X_test` checks the result on inputs that the repair has not seen.
#
# **Guess first:** which gets the smaller weight error, nearest rounding or the repair?

# %%
# CORE: nearest level against compensated rounding.
compare = []
for bits in [4, 3]:
    near = np.stack([fake_quant(r, bits) for r in W_layer])
    comp = np.stack([compensated_rounding(r, X_cal, bits) for r in W_layer])
    wn, wc = np.linalg.norm(near - W_layer), np.linalg.norm(comp - W_layer)
    on, oc = output_error(near, X_test), output_error(comp, X_test)
    compare.append((bits, (wn, wc), (on, oc)))
    print(f"{bits} bits  weights {wn:.3f} / {wc:.3f}   outputs {on:.3f} / {oc:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_compare(compare)

# %% [markdown]
# In each pair, the first number is nearest rounding and the second is the repair.
#
# **Answer:** nearest rounding. The repaired weights end further from the originals.
# Their outputs are closer: at 3 bits the error falls from 0.21 to 0.08.
# The published method, **GPTQ**, does this for layers with thousands of inputs.
#
# ### Repair 2: protect the important weight (the idea behind AWQ)
#
# A rounding error is multiplied by the **input** of that weight. So errors on large inputs matter more.
#
# Take weights 0.07 and 0.50 with a grid gap of 0.1. The first reads the input 20, the second reads 1.

# %%
# CORE: round as usual.
pair = np.array([0.07, 0.50])
inputs = np.array([20.0, 1.0])
true_out = pair @ inputs
plain_out = (np.round(pair / 0.1) * 0.1) @ inputs
print(f"true output {true_out:.1f}, rounded {plain_out:.1f},"
      f" error {plain_out - true_out:.1f}")

# %% [markdown]
# The weight 0.07 became 0.1. That error of 0.03, times 20, gives 0.6.
#
# Now multiply that weight by 4 and divide its input by 4. The product stays the same.

# %%
# CORE: scale up, then round.
c = np.array([4.0, 1.0])
big_pair, small_inputs = pair * c, inputs / c
print("weights", big_pair, "  inputs", small_inputs)
print(f"output before rounding {big_pair @ small_inputs:.1f}")
scaled_out = (np.round(big_pair / 0.1) * 0.1) @ small_inputs
print(f"rounded output {scaled_out:.1f}, error {scaled_out - true_out:.1f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_outputs([("true", true_out, BLUE), ("rounded", plain_out, GREEN),
              ("scaled, rounded", scaled_out, GREEN)])

# %% [markdown]
# The error falls from 0.6 to 0.1. The weight that reads the large input now uses more of the grid.
# This is what **AWQ** (activation-aware weight quantization) protects.
#
# Now a whole layer. Two of its 24 inputs are about twenty times larger than the others.

# %%
# CORE: inputs where two features are large.
feature_size = np.ones(n_in)
feature_size[[3, 11]] = 20.0
X_big = rng.normal(size=(512, n_in)) * feature_size

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_feature_sizes(X_big)

# %% [markdown]
# We give each input a factor `c`: its typical size, raised to a chosen **power**.
# Power 0 makes every factor 1. A larger power protects the large inputs more.

# %%
# CORE: scale the weights by input, round, scale back.
def activation_aware(W, X, bits, power):
    typical = np.abs(X).mean(axis=0)
    c = (typical / typical.mean()) ** power          # one factor per input
    c = np.maximum(c, 1.0)                           # only ever enlarge
    return np.stack([fake_quant(r, bits) for r in W * c]) / c

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `typical` | The average size of each input, from calibration data. |
# | `c` | A factor for each input, at least 1. |
# | `W * c` | Enlarges the weights that read large inputs. |
# | `/ c` | Undoes the factor after rounding. |

# %%
# CORE: try four powers at 4 bits.
powers = [0.0, 0.25, 0.5, 1.0]
errors = [output_error(activation_aware(W_layer, X_big, 4, p), X_big) for p in powers]
for p, e in zip(powers, errors):
    print(f"power {p:4.2f}   output error {e:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_powers(powers, errors)

# %% [markdown]
# Power 0.5 lowers the error from 0.073 to 0.040. Power 1 is too much.
# Its few large weights stretch the grid for all the others.
# Real methods search for the best factor with calibration data.
#
# You can download files that were quantized with such methods.
# A file name often tells the bits and the group size, for example 4 bits and groups of 32.
#
# **Keep this:** judge a quantized weight by the output it gives, not by its distance to the old weight.
#
# ## 7. Train with the rounding inside
#
# **Why now:** at 2 bits no repair is enough. The model must learn to live on the grid.
#
# **Quantization-aware training** uses the quantized weights in the forward pass.
# So the loss feels the rounding. But there is one obstacle.

# %% [markdown]
# Rounding is a staircase. Its slope is 0 almost everywhere. PyTorch shows it:

# %%
# CORE: the true gradient through rounding.
w_demo = torch.tensor([0.23, -0.61], requires_grad=True)
torch.round(w_demo * 3).sum().backward()
print("gradient through plain rounding:", w_demo.grad.tolist())

# %% [markdown]
# Both gradients are 0. A small change in the weight does not change the rounded value.
#
# The **straight-through estimator** rounds in the forward pass.
# In the backward pass it lets the gradient through unchanged, as if rounding were not there.
#
# `@staticmethod` marks a function of the class that needs no `self`.

# %%
# CORE: round forward, pass the gradient backward (one definition).
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)              # forward: really round
    @staticmethod
    def backward(ctx, grad):
        return grad                        # backward: pretend nothing was rounded

# %% [markdown]
# Now the same two weights as before, with this rounding.

# %%
# CORE: the gradient with the straight-through estimator.
w_demo.grad = None
RoundSTE.apply(w_demo * 3).sum().backward()
print("gradient, straight-through     :", w_demo.grad.tolist())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `forward` | The value used is the rounded one. |
# | `backward` | The gradient goes back as it arrived. |
# | `RoundSTE.apply` | Calls this pair in place of `torch.round`. |
#
# The gradient is now 3, the factor from `w_demo * 3`.
#
# Now train one weight. The levels are −1, 0 and 1. The input is 1 and the wanted output is 1.
# The loss is (level − 1)². The weight starts at 0.20, so it uses the level 0.
# The learning rate is 0.04, and there are 4 steps.
# **Guess first:** after how many steps does the level change?

# %%
# CORE: train one weight, with a given way of rounding.
def train_one(rounding):
    w, path = torch.tensor(0.20, requires_grad=True), [0.20]
    for step in range(4):
        ((rounding(w) - 1) ** 2).backward()          # input 1, wanted output 1
        with torch.no_grad():
            w -= 0.04 * w.grad; w.grad = None
        path.append(w.item())
    return path

# %% [markdown]
# `rounding(w)` is the level used. `w` itself keeps the full precision.

# %%
# CORE: both kinds of gradient.
ste_path = train_one(RoundSTE.apply)
true_path = train_one(torch.round)
print("straight-through:", [round(v, 2) for v in ste_path])
print("true slope      :", [round(v, 2) for v in true_path])
print("levels used     :", [round(v) for v in ste_path])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_stairs(np.array(ste_path), np.array(true_path))

# %% [markdown]
# **Answer:** after the fourth step. The gradient on the level is −2, so each step adds 0.08 to `w`.
# At 0.44 nothing visible had changed, but the step was not lost. The full weight kept it.
# At 0.52 the level jumps to 1 and the loss is 0. After training we keep the level 1, not 0.52.
#
# Now the whole model. A `QuantLinear` layer uses quantized weights in every forward pass.

# %%
# CORE: a linear layer that rounds its weights in the forward pass (one definition).
class QuantLinear(nn.Linear):
    bits = 2
    def forward(self, x):
        qmax = 2 ** (self.bits - 1) - 1
        s = self.weight.detach().abs().amax(dim=1, keepdim=True) / qmax
        s = s.clamp(min=1e-8)
        w_q = torch.clamp(RoundSTE.apply(self.weight / s), -qmax, qmax) * s
        return F.linear(x, w_q, self.bias)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `s = ...` | One scale for each row. |
# | `RoundSTE.apply(...)` | Rounds, and lets the gradient through. |
# | `F.linear` | An ordinary linear layer, with the quantized weights. |

# %%
# CORE: turn every linear layer of a copy into a QuantLinear (one definition).
def make_qat(model, bits):
    m = copy.deepcopy(model)
    for layer in m.modules():
        if type(layer) is nn.Linear:
            layer.__class__ = QuantLinear       # same weights, new forward pass
            layer.bits = bits
    return m

# %% [markdown]
# Only the linear layers change. The copy starts with the same weights as `model`.

# %%
# CORE: the model at 2 bits, before any new training.
qat = make_qat(model, bits=2)
before = val_loss(qat)
print(f"2 bits, before any further training: {before:.4f}")

# %% [markdown]
# This is 3.15, the same as in section 5. Guessing gives 3.26.
#
# **Guess first:** how low can 300 training steps bring it?

# %%
# CORE: train 300 more steps with the rounding inside.
torch.manual_seed(1)
opt = torch.optim.AdamW(qat.parameters(), lr=1e-3)
steps, qat_losses = [0, 50, 100, 200, 300], []
for step in range(301):
    x, y = batch(train_data)
    loss = F.cross_entropy(qat(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step in steps: qat_losses.append(val_loss(qat))

# %% [markdown]
# The loop is the training loop from before. Only the model has changed.

# %%
# CORE: the validation loss during training.
for step, value in zip(steps, qat_losses):
    print(f"step {step:3d}   validation loss {value:.4f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_qat(steps, qat_losses, before, base_loss, math.log(len(chars)))

# %% [markdown]
# **Answer:** to about 0.56, far below guessing. The original 32-bit model has 0.23.
# The last value is a little higher than the one at step 200: training at 2 bits is jumpy.
# The exact value also depends on the computer.
#
# Is this really a 2-bit model? We round the weights once and put them into plain layers.

# %%
# CORE: store the rounded weights in an ordinary model.
exported = quantized_copy(qat, 2)
for layer in exported.modules():
    if type(layer) is QuantLinear:
        layer.__class__ = nn.Linear
row = exported.blocks[0].up.weight[0]
print("different values in one row:", sorted({round(v, 4) for v in row.tolist()}))

# %% [markdown]
# **Notice:** one row of the stored model holds only three different values.

# %%
# CORE: compare the three models.
print(f"32-bit {base_loss:.4f}   2-bit after training {results[2][1]:.4f}"
      f"   2-bit trained for it {val_loss(exported):.4f}")

# %% [markdown]
# Each row has only three values: $-s$, 0 and $s$. Much of the lost quality is back.
# The price is a training run, with data and gradients.
# So the usual order is: try post-training methods first, then this.
#
# **Keep this:** round in the forward pass, pass the gradient through, and keep a full-precision copy.
#
# ## 8. Remove weights
#
# **Why now:** rounding makes every weight shorter. Do we need every weight?
#
# **Pruning** sets some weights to 0. **Sparsity** is the share of zeros.
# The simplest rule removes the smallest weights first (**magnitude pruning**).
#
# Here are 8 rows and 10 columns of one trained table.
# The **median** is the middle value, so half of the sizes lie above it.

# %%
# CORE: a small piece of one weight table, and two ways to remove half.
piece = model.blocks[0].up.weight.detach()[:8, :10].numpy()
single_mask = np.abs(piece) > np.median(np.abs(piece))
weak_rows = np.linalg.norm(piece, axis=1).argsort()[:4]
row_mask = np.ones_like(piece)
row_mask[weak_rows] = 0
print("removed, single:", (~single_mask).sum(),
      "  removed, rows:", (row_mask == 0).sum())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_masks(piece, single_mask, row_mask)

# %% [markdown]
# Both remove 40 of 80 weights. Only the second leaves a smaller table: 4 rows of 10.
#
# The next two functions prune a copy of the whole model.

# %%
# CORE: zero the smallest weights of each linear layer (one definition).
def pruned_copy(model, sparsity):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for layer in m.modules():
            if isinstance(layer, nn.Linear) and sparsity > 0:
                k = int(sparsity * layer.weight.numel())
                threshold = layer.weight.abs().flatten().kthvalue(k).values
                layer.weight.mul_(layer.weight.abs() > threshold)
    return m

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `k = ...` | How many weights to remove in this table. |
# | `kthvalue(k)` | The size of the k-th smallest weight. |
# | `mul_(... > threshold)` | Keeps the larger weights and sets the others to 0. |

# %%
# CORE: remove whole hidden units of each feed-forward network (one definition).
def pruned_rows_copy(model, fraction):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for block in m.blocks:
            up, down = block.up, block.down
            importance = up.weight.norm(dim=1) * down.weight.norm(dim=0)
            drop = importance.argsort()[: int(fraction * len(importance))]
            up.weight[drop] = 0; up.bias[drop] = 0; down.weight[:, drop] = 0
    return m

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `importance` | How large a hidden unit's inputs and outputs are. |
# | `drop` | The least important units. |
# | the last line | Removes a unit: its row in `up` and its column in `down`. |
#
# Removing whole units is called **structured** pruning.
#
# **Guess first:** what share can you remove before the loss clearly rises?

# %%
# CORE: the loss after each amount of pruning, with no new training.
levels = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
single = [val_loss(pruned_copy(model, s)) for s in levels]
units = [val_loss(pruned_rows_copy(model, s)) for s in levels]
for s, a, b in zip(levels, single, units):
    print(f"removed {s:4.0%}   single weights: {a:.4f}   whole units: {b:.4f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_pruning(levels, single, units, base_loss)

# %% [markdown]
# **Answer:** with single weights, up to about 30 percent the loss rises little, to 0.25.
# The two curves do not remove the same number of weights. The second prunes only the feed-forward layers.
# So compare their shapes, not their heights.
#
# ### Do zeros save memory?
#
# A table still has the same shape when it holds zeros. To save space, store only the survivors.
# Each survivor needs its value (2 bytes) **and** its position (2 bytes).
#
# **Guess first:** 80 weights of 16 bits need 160 bytes. We remove 22 of them.
# Is the file of survivors smaller?

# %%
# CORE: 58 survivors with their positions.
survivors = 80 - 22
print("removed share:", f"{22 / 80:.0%}")
print("dense:", 80 * 2, "bytes")
print("survivors with positions:", survivors * (2 + 2), "bytes")

# %% [markdown]
# **Answer:** no, it is larger: 232 bytes against 160.
# Now the same sum for a million weights.

# %%
# CORE: bytes for the survivors, value and position each.
def sparse_bytes(n_weights, sparsity, value_bits=16, index_bits=16):
    return n_weights * (1 - sparsity) * (value_bits + index_bits) / 8

n = 1_000_000
print("dense 16-bit:", f"{n * 2:,}", "bytes")
for s in [0.3, 0.5, 0.7, 0.9]:
    print(f"sparsity {s:.0%}: {sparse_bytes(n, s):,.0f} bytes")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bytes(["dense", "30% zero", "50% zero", "70% zero", "90% zero"],
           [2.0] + [sparse_bytes(n, s) / 1e6 for s in [0.3, 0.5, 0.7, 0.9]],
           [BLUE, INK, INK, INK, INK], "A million weights, in MB", " MB")

# %% [markdown]
# At 50 percent sparsity you have saved nothing. This is why quantization is used far more often.
#
# **Keep this:** zeros save memory only when the format and the hardware can skip them.
#
# ## 9. The memory bill
#
# Weights take `parameters × bits / 8` bytes. Add the scales: a 16-bit scale for every 32 weights.

# %%
# CORE: the size of the weights in GB.
def weight_gigabytes(params, bits, group=None, scale_bits=16):
    overhead = scale_bits / group if group else 0
    return params * (bits + overhead) / 8 / 1e9

# %% [markdown]
# `overhead` is the cost of the scales for each weight: half a bit for groups of 32.

# %%
# CORE: three model sizes.
for params in [1e9, 7e9, 70e9]:
    gb = {b: weight_gigabytes(params, b, 32 if b < 16 else None) for b in [32,16,8,4]}
    row = "  ".join(f"{b:2d}-bit {size:5.1f} GB" for b, size in gb.items())
    print(f"{params / 1e9:2.0f} billion:  {row}")

# %% [markdown]
# A model with 7 billion weights goes from 28 GB to 3.9 GB at 4 bits.

# %%
# CORE: 7 billion weights at each number of bits of section 5.
all_bits = [32, 8, 6, 5, 4, 3, 2]
sizes = [round(weight_gigabytes(7e9, b, 32 if b < 16 else None), 1) for b in all_bits]
print(dict(zip(all_bits, sizes)))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bytes([f"{b} bits" for b in all_bits], sizes, [BLUE] + [AMBER] * 6,
           "7 billion weights, in GB (with scales below 16 bits)", " GB")

# %% [markdown]
# These are the weights only. Running the model also needs memory for the KV cache.
# That is the subject of week 34.
#
# So the answer to the question of the week is yes, if you choose with care.
# At 4 bits, with a scale for each row, our tiny model kept a loss of 0.24 against 0.23.
# A large model must be measured on its own task.
#
# ## Recap
#
# | Idea | In one line | Seen here |
# |---|---|---|
# | Float | gaps grow with the number | 0.31 comes back as 0.31006 |
# | Quantize | $q = \text{round}(x/s) + z$, clipped | five weights, 16 levels |
# | Restore | $\hat{x} = s\,(q - z)$ | error at most $s/2$ inside the grid |
# | Grid end | long rounds, short clips | best clip 0.26 at 4 bits |
# | Sharing | a scale for each row | error of row 4: 1.00 to 0.10 |
# | After training | 4 bits cost little here | 0.230 to 0.240 |
# | Repairs | judge by the output | 0.21 to 0.08 at 3 bits |
# | Training with rounding | straight-through | 3.15 to 0.56 at 2 bits |
# | Pruning | positions cost memory | break-even at 50 percent |
#
# ## On your own machine
#
# With a real pretrained model you rarely write the quantizer yourself.
# You choose a precision when you load the weights, or you download a quantized file.
# The pattern, with invented names, looks like this:
#
# ```python
# model = load_model("some-model", weight_bits=4, group_size=32, compute_dtype="float16")
# print(model.memory_in_bytes() / 1e9)
#
# baseline = evaluate(load_model("some-model", weight_bits=16), my_eval_set)
# smaller = evaluate(model, my_eval_set)
# print("quality lost on MY task:", baseline - smaller)
# ```
#
# The last three lines are the important ones. Measure on your own task, with the methods of week 27.
#
# Next: open the practice notebook and write the quantizer from memory.
