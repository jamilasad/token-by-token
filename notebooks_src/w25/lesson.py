# %% [markdown]
# # Week 25 · Compute and scaling laws
#
# Before anyone starts a large training run, they do arithmetic. This notebook does it.
#
# One plan runs through the week. A model of **7 billion parameters** reads
# **1 trillion tokens**.
#
# This week asks one question.
# **What can you know about a big training run before you pay for it?**
#
# **What we build**
#
# 1. The bytes: parameters, training state and activations.
# 2. The "6 x parameters x tokens" rule, checked with an operation counter.
# 3. Hours, days and money, from the work and a speed.
# 4. Data-parallel training, with four copies of a model.
# 5. A power law: loss against model size.
# 6. One budget, spent in several ways.
#
# **How real work differs.** Real scaling studies train transformers on text.
# They use thousands of GPU-hours. We train very small networks on a made-up language.
# We can compute the best possible loss of that language. The reasoning is the same.
# The numbers are not.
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
# | Amber | weights |
# | Orange | gradients |
# | Violet | the optimizer's two averages |
# | Blue | activations, and other things that come from the data |
# | Green | fits, or the best choice |
# | Teal | the truth (known only in our examples) |
# | Rose | too much, impossible, or a mistake |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Forward and backward pass** (week 8): compute the loss, then the gradients.
# - **AdamW** (week 11): the optimizer. It keeps two running averages for each weight.
# - **Parameters** (week 20): the numbers that a model learns. You counted them.
# - **Mixed precision** (week 24): many numbers take 16 bits, which is 2 bytes.

# %%
# CORE: load the libraries and fix the random numbers.
import copy, math, time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0); torch.set_num_threads(2)

# %% [markdown]
# A **seed** fixes the random numbers. So your results match the ones in the text.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code. It also makes two small datasets of the lesson page.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
AMBER, ORANGE, VIOLET, BLUE = "#A87B00", "#D9601A", "#7A4FC4", "#2747D4"
GREEN, TEAL, ROSE = "#17694A", "#0B8A94", "#C62F45"
GRAY, INK = "#8A92A6", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def page_random(seed, count):
    """The random numbers of the lesson page, so both show the same small examples."""
    m, s = 0xFFFFFFFF, seed

    def uniform():
        nonlocal s
        s = (s + 0x6D2B79F5) & m
        t = ((s ^ (s >> 15)) * (s | 1)) & m
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & m)) & m
        return (t ^ (t >> 14)) / 4294967296

    out = []
    for _ in range(count):
        u, v = uniform(), uniform()
        out.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
    return np.array(out)


def _blank(w, h, width, height, title=None):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    if title:
        ax.set_title(title)
    return ax


def _card(ax, x, y, w, h, text, color, size=10):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, alpha=0.16, lw=0))
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
            fontsize=size)


def draw_memory(rows, gpu=None, title=""):
    """rows: list of (name, list of (GB, color, label))."""
    fig, ax = plt.subplots(figsize=(8.5, 0.75 * len(rows) + 1.6))
    seen = set()
    for i, (name, parts) in enumerate(rows):
        left = 0
        for gb, color, label in parts:
            ax.barh(i, gb, left=left, color=color, height=0.6, edgecolor="white",
                    label=None if label in seen else label)
            seen.add(label); left += gb
        ax.text(left + 2, i, f"{left:.0f} GB", va="center", color=INK)
    if gpu:
        ax.axvline(gpu, color=ROSE, lw=2, ls="--", label=f"one GPU: {gpu} GB")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 180); ax.set_xlabel("memory in GB"); ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5)); plt.show()


def draw_saved(batches, megabytes):
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.bar([str(b) for b in batches], megabytes, color=BLUE, width=0.55)
    for i, v in enumerate(megabytes):
        ax.text(i, v + 1, f"{v:.0f} MB", ha="center")
    ax.set_xlabel("sequences in the micro-batch"); ax.set_ylim(0, 83)
    ax.set_title("Saved activations of our tiny model"); plt.show()


def draw_card(filled):
    """The plan on an index card. `filled` lines are known so far."""
    lines = [("memory", "112 GB to train, plus activations"),
             ("work", "4.2 × 10²² operations"),
             ("time", "77,778 GPU-hours"),
             ("money", "155,556 at the example price of 2"),
             ("GPUs", "512 of them: 6.3 days"),
             ("right size?", "lowest loss: 19 billion and 374 billion tokens")]
    ax = _blank(10, len(lines) + 1.5, 6.6, 3.2)
    ax.add_patch(plt.Rectangle((0.05, 0.05), 9.9, len(lines) + 1.35, fc="#FFFDF6",
                               ec=INK, lw=1.4))
    ax.text(0.4, 0.6, "Plan: 7 billion parameters, 1 trillion tokens",
            fontweight="bold", va="center", color=INK)
    ax.plot([0.3, 9.7], [1.15, 1.15], color=ROSE, lw=1)
    for i, (name, value) in enumerate(lines):
        y = 1.7 + i
        known = i < filled
        ax.text(0.4, y, name, va="center", color=GRAY)
        ax.text(3.0, y, value if known else "?", va="center",
                color=INK if known else GRAY)
        ax.plot([0.3, 9.7], [y + 0.45, y + 0.45], color="#D5D9E4", lw=0.8)
    plt.show()


def draw_matrix():
    ax = _blank(9, 4, 6.5, 2.9, "One token goes through a matrix with 6 weights")
    for j in range(3):
        _card(ax, 0.3, 0.5 + j, 1.3, 0.85, f"input {j + 1}", BLUE)
    for i in range(2):
        for j in range(3):
            _card(ax, 3.2 + j * 1.05, 1.0 + i, 0.95, 0.9, "w", AMBER, 12)
        _card(ax, 7.3, 1.0 + i, 1.4, 0.9, f"output {i + 1}", BLUE)
    for x in (2.4, 6.7):
        ax.annotate("", xy=(x + 0.5, 2.0), xytext=(x - 0.4, 2.0),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=2))
    ax.text(4.75, 3.85, "each weight: 1 multiplication and about 1 addition",
            ha="center", color=INK)
    plt.show()


def draw_six():
    fig, ax = plt.subplots(figsize=(8, 1.9))
    parts = [("forward: 2P", BLUE), ("gradients for\nthe weights: 2P", ORANGE),
             ("gradients for\nthe inputs: 2P", GRAY)]
    for k, (name, color) in enumerate(parts):
        ax.barh(0, 2, left=2 * k, color=color, alpha=0.3, edgecolor=color, lw=2)
        ax.text(2 * k + 1, 0, name, ha="center", va="center", color=INK)
    ax.set_xlim(0, 6); ax.set_yticks([]); ax.set_xticks(range(7))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("operations for one token, in units of P"); plt.show()


def draw_counts(rows):
    """rows: list of (name, forward P per token, total P per token)."""
    fig, ax = plt.subplots(figsize=(8, 3))
    y = np.arange(len(rows))
    ax.barh(y - 0.2, [r[1] for r in rows], 0.38, color=BLUE, label="forward")
    ax.barh(y + 0.2, [r[2] for r in rows], 0.38, color=ORANGE,
            label="forward and backward")
    for i, (_, f, t) in enumerate(rows):
        ax.text(f + 0.1, i - 0.2, f"{f:.2f}", va="center", fontsize=9.5)
        ax.text(t + 0.1, i + 0.2, f"{t:.2f}", va="center", fontsize=9.5)
    for x, name in [(2, "rule: 2"), (6, "rule: 6")]:
        ax.plot([x, x], [-0.5, len(rows) - 0.4], color=GRAY, ls=":", lw=1.5)
        ax.text(x, -0.68, name, ha="center", color=GRAY, fontsize=9.5)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_ylim(len(rows) - 0.4, -0.95)
    ax.set_xlim(0, 12); ax.set_xlabel("operations per parameter and token")
    ax.legend(loc="center right"); plt.show()


def draw_chain(seconds, hours, days, money):
    ax = _blank(16.2, 3.4, 10, 2.3, "From work to money (speed and price: examples)")
    boxes = [("operations\n4.2 × 10²²", ORANGE),
             (f"seconds on\none GPU\n{seconds:.1e}", GRAY),
             (f"GPU-hours\n{hours:,.0f}", GRAY),
             (f"days on\n512 GPUs\n{days:.1f}", GRAY),
             (f"money\n{money:,.0f}", GRAY)]
    for i, (text, color) in enumerate(boxes):
        _card(ax, 0.1 + i * 3.3, 0.3, 2.6, 2.1, text, color)
    for i, step in enumerate(["÷ speed", "÷ 3600", "÷ 512 ÷ 24"]):
        x = 2.75 + i * 3.3
        ax.annotate("", xy=(x + 0.6, 1.35), xytext=(x, 1.35),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
        ax.text(x + 0.3, 2.95, step, ha="center", color=INK, fontsize=9.5)
    ax.text(12.7, 2.95, "money = GPU-hours × 2", ha="center", color=INK, fontsize=9.5)
    plt.show()


def draw_days(gpus, days, money):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar([str(g) for g in gpus], days, color=GRAY, width=0.55)
    for i, (d, m) in enumerate(zip(days, money)):
        ax.text(i, d * 1.25, f"{d:,.1f} days\nbill {m:,.0f}", ha="center")
    ax.set_yscale("log"); ax.set_ylim(1, 60000); ax.set_xlabel("number of GPUs")
    ax.set_ylabel("days (log scale)"); ax.set_title("More GPUs: fewer days, same bill")
    plt.show()


def draw_runs(names, hours):
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    ax.barh(names, hours, color=GRAY)
    for i, h in enumerate(hours):
        ax.text(h * 1.3, i, f"{h:,.0f}", va="center")
    ax.set_xscale("log"); ax.set_xlim(1, 2e6); ax.invert_yaxis()
    ax.set_xlabel("GPU-hours (log scale)"); plt.show()


def draw_examples(X, y):
    fig, ax = plt.subplots(figsize=(10, 2.6))
    table = np.vstack([X.T, y])
    ax.imshow(np.abs(table), cmap="Blues", vmin=0, vmax=4, aspect="auto")
    for i in range(4):
        for j in range(16):
            ax.text(j, i, f"{table[i, j]:.1f}", ha="center", va="center",
                    fontsize=8.5, color="white" if abs(table[i, j]) > 2.2 else INK)
    ax.set_yticks(range(4), ["input 1", "input 2", "input 3", "target"])
    ax.set_xticks(range(16), [str(j % 4 + 1) for j in range(16)])
    ax.axhline(2.5, color="white", lw=5)
    ax.set_xlabel("16 examples. The number is the worker that gets the example.")
    plt.show()


def draw_grads(rows):
    """rows: list of (name, gradient of 3 numbers)."""
    fig, axes = plt.subplots(1, len(rows), figsize=(11, 2.9), sharey=True)
    for ax, (name, g) in zip(axes, rows):
        ax.bar(["1", "2", "3"], g, color=ORANGE)
        for i, v in enumerate(g):
            ax.text(i, v + (0.12 if v >= 0 else -0.12), f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
        ax.axhline(0, color=INK, lw=0.8); ax.set_title(name, fontsize=10.5)
        ax.set_xlabel("weight")
    axes[0].set_ylim(-4.9, 4.9); axes[0].set_ylabel("gradient")
    plt.tight_layout(); plt.show()


def draw_apart(alone, together):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
    names = ["copy 1", "copy 2", "copy 3", "copy 4"]
    for k, ax in enumerate(axes):
        ax.bar(names, alone[:, k], color=ROSE, alpha=0.75, label="each alone")
        ax.axhline(together[k], color=GREEN, lw=2.5, label="averaged")
        ax.axhline(0, color=INK, lw=0.8); ax.set_title(f"weight {k + 1} after 5 steps")
        ax.tick_params(axis="x", labelsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.show()


def draw_deal(x):
    """The 32 sequences of one batch, and which worker reads each one."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(x, cmap="Blues", aspect="auto")
    colors = ["#20242F", "#5B6275", "#8A92A6", "#C3C8D4"]
    for i in range(len(x)):
        ax.add_patch(plt.Rectangle((-4.5, i - 0.45), 3, 0.9, fc=colors[i % 4], lw=0))
    for w in range(4):
        ax.add_patch(plt.Rectangle((66, 1.5 + 8 * w), 3, 3, fc=colors[w], lw=0))
        ax.text(70, 3 + 8 * w, f"worker {w + 1}: 8 rows", color=INK, va="center")
    ax.set_xlim(-5, 82); ax.set_xticks([0, 16, 32, 48, 63])
    ax.set_xlabel("position in the sequence (random tokens)")
    ax.set_ylabel("sequence"); ax.set_title("One batch, dealt out"); plt.show()


def draw_split():
    ax = _blank(15, 6.4, 10.5, 4.2)
    ax.text(2.3, 0.4, "data parallel", ha="center", fontweight="bold")
    ax.text(7.5, 0.4, "tensor parallel", ha="center", fontweight="bold")
    ax.text(12.7, 0.4, "pipeline parallel", ha="center", fontweight="bold")
    for i in range(3):
        _card(ax, 0.2 + i * 1.45, 1.4, 1.3, 3.2, f"GPU {i + 1}\n\nwhole\nmodel", AMBER)
        _card(ax, 5.3 + i * 1.45, 1.4, 1.3, 3.2, f"GPU {i + 1}\n\npart of\none\nmatrix",
              AMBER)
        _card(ax, 11.0, 1.1 + i * 1.35, 3.4, 1.05, f"GPU {i + 1}: some layers", AMBER)
    for x, text in [(2.3, "each reads\nother sequences"),
                    (7.5, "one matrix is\ncut apart"),
                    (12.7, "a sequence passes\nfrom GPU to GPU")]:
        ax.text(x, 5.7, text, ha="center", va="center", color=INK)
    plt.show()


def draw_six_dots(sizes, losses, log_x=False):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(sizes, losses, "o", color=BLUE, ms=8)
    for p, l in zip(sizes, losses):
        ax.annotate(f"{l:.2f}", (p, l), xytext=(5, 4), textcoords="offset points")
    if log_x:
        ax.set_xscale("log"); ax.set_title("Each step to the right: ten times larger")
    else:
        ax.set_title("A steep fall, then flat")
    ax.set_xlabel("model size in millions"); ax.set_ylabel("loss")
    ax.set_ylim(2, 4.5); plt.show()


def draw_line(sizes, excess, a, b):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    g = np.logspace(-1, 2, 50)
    ax.loglog(g, a * g ** -b, color=GREEN, label=f"fitted line, slope {-b:.2f}")
    ax.loglog(sizes, excess, "o", color=BLUE, ms=8, label="six models")
    ax.set_xlabel("model size in millions"); ax.set_ylabel("loss minus floor")
    ax.set_title("Minus the floor, on two log axes"); ax.legend(); plt.show()


def draw_extend(sizes, losses, with_floor, without):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    g = np.logspace(-1, 6, 200)
    ax.semilogx(g, 2 + 40 * (g * 1e6) ** -0.25, color=TEAL, lw=2, label="the truth")
    ax.semilogx(g, with_floor[0] + with_floor[1] * g ** -with_floor[2], color=GREEN,
                ls="--", lw=2, label="fit with floor")
    ax.semilogx(g, without[0] * g ** -without[1], color=ROSE, lw=2,
                label="fit without floor")
    ax.semilogx(sizes, losses, "o", color=BLUE, ms=7, label="six models")
    ax.axhline(2, color=GRAY, ls=":", label="floor 2.0")
    ax.axvline(1e6, color=GRAY, lw=1)
    ax.text(8e5, 3.9, "1 trillion", ha="right", color=GRAY)
    ax.set_xlabel("model size in millions"); ax.set_ylabel("loss")
    ax.legend(); ax.set_title("Extend the line 10,000 times past the data"); plt.show()


def draw_language(teacher, floor):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), width_ratios=[3, 1])
    rows = [0, 1, 2, 24, 25, 26]
    shades = plt.matplotlib.colors.ListedColormap(
        np.linspace([1, 1, 1], plt.matplotlib.colors.to_rgb(TEAL), 256))
    ax[0].imshow(teacher[rows], cmap=shades, aspect="auto")
    ax[0].set_yticks(range(6), [f"after ({r // 24}, {r % 24})" for r in rows])
    ax[0].set_xlabel("next token (0 to 23). Darker: more likely.")
    ax[0].set_title("The teacher's probabilities, 6 of 576 contexts", color=TEAL)
    for value, color, name in [(floor, TEAL, "best possible"),
                               (math.log(24), GRAY, "uniform guess")]:
        ax[1].axhline(value, color=color, lw=2.5)
        ax[1].text(0.5, value + 0.05, f"{name}: {value:.3f}", ha="center", color=color)
    ax[1].set_xlim(0, 1); ax[1].set_ylim(1.8, 3.5); ax[1].set_xticks([])
    ax[1].set_ylabel("loss")
    plt.tight_layout(); plt.show()


def draw_study(sizes, losses, floor):
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    ax.semilogx(sizes, losses, "o", color=BLUE, ms=8)
    for p, l in zip(sizes, losses):
        ax.annotate(f"{l:.2f}", (p, l), xytext=(5, 3), textcoords="offset points")
    ax.axhline(floor, color=TEAL, lw=2, label=f"best possible: {floor:.3f}")
    ax.set_xlabel("parameters"); ax.set_ylabel("loss after training")
    ax.set_ylim(1.9, 3.15); ax.legend(); ax.set_title("Eight models"); plt.show()


def draw_fits(sizes, losses, floor, a, b, a0, b0):
    grid = np.logspace(2, 6, 100)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    ax[0].loglog(sizes[:6], losses[:6] - floor, "o", color=BLUE, label="fitted")
    ax[0].loglog(sizes[6:], losses[6:] - floor, "s", color=INK, label="held back")
    ax[0].loglog(grid[:45], a * grid[:45] ** -b, color=GREEN)
    ax[0].set_xlabel("parameters"); ax[0].set_ylabel("loss above the floor")
    ax[0].legend(); ax[0].set_title("A straight line on log-log axes")
    ax[1].semilogx(sizes[:6], losses[:6], "o", color=BLUE)
    ax[1].semilogx(sizes[6:], losses[6:], "s", color=INK)
    ax[1].semilogx(grid, floor + a * grid ** -b, color=GREEN, label="fit with floor")
    ax[1].semilogx(grid, a0 * grid ** -b0, color=ROSE, label="fit without floor")
    ax[1].axhline(floor, color=TEAL, ls=":", label="best possible")
    ax[1].set_xlabel("parameters"); ax[1].set_ylabel("loss"); ax[1].legend()
    ax[1].set_title("Same data, two extensions")
    plt.tight_layout(); plt.show()


def draw_area():
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for p, color, name in [(3, GRAY, "small model"), (9.1, GREEN, "in between"),
                           (27, INK, "large model")]:
        n = 1e22 / 6 / (p * 1e9) / 1e9
        ax.add_patch(plt.Rectangle((0, 0), p, n, fc=color, alpha=0.12, lw=0))
        ax.add_patch(plt.Rectangle((0, 0), p, n, fc="none", ec=color, lw=2))
        ax.text(p + 0.4, n + 8, f"{name}: {p:g} × {n:.0f}", color=color)
    ax.set_xlim(0, 36); ax.set_ylim(0, 620)
    ax.set_xlabel("parameters (billions)"); ax.set_ylabel("tokens (billions)")
    ax.set_title("Budget 10²²: the same area, three shapes"); plt.show()


def draw_valley(C, best):
    p = np.logspace(math.log10(best / 12), math.log10(best * 12), 200)
    size, data = 300 * p ** -0.3, 737 * (C / 6 / p) ** -0.3
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].semilogx(p, size, color=AMBER, lw=2, label="size term (model too small)")
    ax[0].semilogx(p, data, color=BLUE, lw=2, label="data term (too few tokens)")
    ax[0].set_ylim(0, 1); ax[0].legend(loc="upper center")
    ax[0].set_title("One falls, one rises")
    low = 1.8 + 300 * best ** -0.3 + 737 * (C / 6 / best) ** -0.3
    ax[1].semilogx(p, 1.8 + size + data, color=INK, lw=2)
    ax[1].plot(best, low, "*", color=GREEN, ms=17)
    ax[1].annotate(f"lowest: {best / 1e9:.1f} billion", (best, low), xytext=(0, 20),
                   textcoords="offset points", ha="center", color=GREEN)
    ax[1].set_title("Loss: 1.8 plus both terms")
    for a in ax:
        a.set_xlabel("parameters")
    plt.tight_layout(); plt.show()


def draw_budgets(fronts):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for (C, rows), style in zip(fronts.items(), ["o--", "o-"]):
        P, N, Ls = map(np.array, zip(*rows)); k = int(Ls.argmin())
        ax.semilogx(P, Ls, style, color=INK if style == "o-" else GRAY,
                    label=f"budget {6 * C * 64:.1e} operations")
        ax.semilogx(P[k], Ls[k], "*", ms=17, color=GREEN)
    ax.set_xlabel("parameters"); ax.set_ylabel("final loss"); ax.legend()
    ax.set_title("Too small, too big, and in between"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Count the bytes
#
# **Why now:** the recipe of week 24 works at any size.
# Before we choose a size, we ask if it fits into a GPU.
#
# A **GB** is one billion bytes. A **GPU** is the chip that does the training.
#
# **Guess first:** our model has 7 billion parameters of 2 bytes each. How many GB?

# %%
# CORE: the memory for the weights and for the training state.
P = 7e9
print("to run it, 16-bit :", P * 2 / 1e9, "GB")
print("weights, 32-bit   :", P * 4 / 1e9, "GB")
print("gradients         :", P * 4 / 1e9, "GB")
print("two averages      :", P * 8 / 1e9, "GB")
print("training state    :", P * 16 / 1e9, "GB")

# %% [markdown]
# Running the model takes 14 GB. The training state takes 112 GB, eight times as much.
# That is 16 bytes for each parameter, before a single token is read.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_memory([("to run", [(14, AMBER, "weights")]),
             ("to train", [(28, AMBER, "weights"), (28, ORANGE, "gradients"),
                           (56, VIOLET, "two averages")])],
            gpu=80, title="7 billion parameters")

# %% [markdown]
# ### The same count for several models
#
# You counted parameters in week 20. Here is the formula for GPT-2 shapes.
# The output layer shares its weights with the token table.
# `V` is the vocabulary size, `T` the context length, `L` the layers and `d` the width.

# %%
# CORE: count the parameters of a GPT-2 shaped model.
def n_params(V, T, L, d):
    return V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d

shapes = {"GPT-2 small": (50257, 1024, 12, 768),
          "GPT-2 XL": (50257, 1024, 48, 1600),
          "a 7-billion shape": (50257, 4096, 32, 4260),
          "our tiny model": (256, 64, 4, 128)}

# %%
# CORE: print the memory for each shape.
print(f"{'':>18}{'parameters':>15}{'32-bit':>11}{'16-bit':>11}{'training':>12}")
for name, s in shapes.items():
    n = n_params(*s)
    print(f"{name:>18}{n:15,}{4 * n / 1e9:8.3f} GB{2 * n / 1e9:8.3f} GB"
          f"{16 * n / 1e9:9.3f} GB")

# %% [markdown]
# | Column | What it holds |
# |---|---|
# | `32-bit` | the weights alone, 4 bytes each |
# | `16-bit` | the weights alone, 2 bytes each |
# | `training` | 16 bytes for each parameter |
#
# The 7-billion shape has a little over 7 billion parameters. So it needs 115 GB, not 112.
#
# ### Activations
#
# The backward pass needs results of the forward pass. PyTorch keeps them.
# These kept numbers are the **activations**. Their memory grows with the batch.
#
# Let us measure it. You wrote this Transformer block in week 20.

# %%
# CORE: one Transformer block (one definition).
class Block(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.h, self.ln1, self.ln2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, self.h, D // self.h).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).split(D, dim=2)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `qkv`, `proj` | the matrices around attention |
# | `up`, `down` | the feed-forward network |
# | `scaled_dot_product_attention` | attention, done in one fast routine |

# %%
# CORE: the whole GPT (one definition).
class GPT(nn.Module):
    def __init__(self, V, T, L, d):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(L)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        nn.init.normal_(self.tok.weight, std=0.02)

    def forward(self, ids, targets):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln(x))
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `tok`, `pos` | a list of numbers for each token and each position |
# | `head.weight = tok.weight` | one table is used twice (weight tying, week 24) |
# | `cross_entropy` | the loss, so the model returns one number |
#
# Now the measurement. It is new. PyTorch lets us watch every tensor that it keeps.

# %%
# CORE: add up the bytes that PyTorch saves for the backward pass (one definition).
def saved_bytes(model, B, T, V):
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen = {}
    def pack(t):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in params:
            seen[ptr] = t.untyped_storage().nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T)))
    return sum(seen.values())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `params` | the addresses of the weights. We do not count the weights again. |
# | `pack` | runs each time PyTorch saves a tensor |
# | `seen[ptr]` | counts each piece of memory once |
# | `saved_tensors_hooks` | switches the watching on for one forward pass |
#
# **Guess first:** we double the batch. What happens to the saved memory?

# %%
# CORE: build the tiny model and check the formula.
V, T, L, d = shapes["our tiny model"]
tiny = GPT(V, T, L, d)
print("formula", f"{n_params(V, T, L, d):,}",
      "  actual", f"{sum(p.numel() for p in tiny.parameters()):,}")

# %% [markdown]
# The formula and the real model agree on 834,304 parameters.

# %%
# CORE: measure the saved memory for four batch sizes.
batches, megabytes = [4, 8, 16, 32], []
for B in batches:
    m = saved_bytes(tiny, B, T, V)
    megabytes.append(m / 1e6)
    print(f"batch {B:2d}: {m / 1e6:6.2f} MB saved, "
          f"{m / 4 / (B * T * L * d):.1f} numbers per token, layer and unit of width")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_saved(batches, megabytes)

# %% [markdown]
# The memory doubles when the batch doubles. The rule of thumb for numbers saved per token is
#
# $$16 \times L \times d$$
#
# We measure 17.1 in place of 16. The output layer adds a little, because our vocabulary is large.
#
# GPT-2 small has 12 layers and width 768. **Guess first:** how many MB for 1,024 tokens?

# %%
# CORE: the activations of GPT-2 small, from the rule.
per_token = 16 * 12 * 768
numbers = per_token * 1024
print(f"numbers per token      : {per_token:,}")
print(f"for 1,024 tokens       : {numbers / 1e6:.0f} million numbers")
print(f"in 16-bit (2 bytes)    : {numbers * 2 / 1e6:.0f} MB")

# %% [markdown]
# One sequence of 1,024 tokens already takes 302 MB.
#
# ### Does our plan fit?
#
# For 7 billion parameters we need a number of layers and a width.
# We assume a shape where the width is 64 times the number of layers.
# This is an estimate, not a real model.
#
# A **micro-batch** is the part of the batch that one GPU reads at once.
#
# **Guess first:** we halve the micro-batch. Which part of the memory gets smaller?

# %%
# CORE: training memory in GB, with activations in 16-bit.
def training_memory(P, tokens):
    L = round((P / 49152) ** (1 / 3))        # layers of our assumed shape
    state = 16 * P / 1e9
    activations = 16 * L * (64 * L) * tokens * 2 / 1e9
    return state, activations

for tokens in [8192, 4096]:
    state, act = training_memory(7e9, tokens)
    print(f"{tokens:,} tokens: {state:.0f} + {act:.0f} = {state + act:.0f} GB")

# %% [markdown]
# Only the activations get smaller. The state stays at 112 GB.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_memory([(f"{t:,} tokens", [(training_memory(7e9, t)[0], GRAY, "training state"),
                                (training_memory(7e9, t)[1], BLUE, "activations")])
             for t in [8192, 4096]], gpu=80, title="7 billion parameters in training")

# %% [markdown]
# Both rows pass the rose line. The model or its optimizer state must be split.
#
# A second tool is **activation checkpointing**. It throws activations away.
# The backward pass computes them again. It costs time and saves memory.
#
# **Your turn:** a GPU has 192 GB. The micro-batch has 8,192 tokens.
# What is the largest whole number of billions of parameters that fits?

# %%
# CORE: try some sizes on a 192 GB GPU.
for billions in [7, 8, 9]:
    total = sum(training_memory(billions * 1e9, 8192))
    answer = "fits" if total <= 192 else "too large"
    print(f"{billions} billion: {total:.1f} GB", answer)

# %% [markdown]
# The answer is 8 billion.
#
# **Keep this:** to run a model, count 2 bytes for each parameter. To train it, count 16,
# plus activations.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_card(1)

# %% [markdown]
# ## 2. Count the work
#
# **Why now:** it fits, or you know that you must split it.
# Now we count how much work the training is.
#
# A **FLOP** is one floating-point operation: one addition or one multiplication.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_matrix()

# %% [markdown]
# A matrix with $P$ weights and one token does $P$ multiplications and about $P$ additions.
#
# **Guess first:** the forward pass costs $2P$. What do forward and backward cost together?
#
# We let PyTorch count, for this matrix with 6 weights.

# %%
# CORE: count the operations of one small matrix.
layer = nn.Linear(3, 2, bias=False)                  # 6 weights
x = torch.ones(1, 3, requires_grad=True)             # one token, needs a gradient too
with FlopCounterMode(display=False) as counter:
    out = layer(x)
    print("forward               :", counter.get_total_flops())
    out.sum().backward()
print("forward and backward  :", counter.get_total_flops())

# %% [markdown]
# Forward takes 12, which is $2P$. Both together take 36, which is $6P$.
#
# The backward pass computes gradients for the weights and for the inputs.
# Each costs as much as the forward pass.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_six()

# %% [markdown]
# With $N$ training tokens, the rule of six is
#
# $$\text{training FLOPs} \approx 6 \times P \times N$$
#
# Now we check it on whole GPTs. The counter cannot look inside the fast attention routine.
# So we write attention out, for counting only.

# %%
# CORE: attention written out, so that it can be counted (one definition).
def written_out_attention(q, k, v, is_causal=True):
    T = q.shape[-2]
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    s = s.masked_fill(future, float("-inf"))
    return torch.softmax(s, dim=-1) @ v

# %% [markdown]
# This is the attention of week 17: scores, a mask for the future, softmax, then a mix.

# %%
# CORE: count forward and total operations of a model (one definition).
def count_flops(model, B, T, V):
    fused = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = written_out_attention
    with FlopCounterMode(display=False) as c:
        loss = model(torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T)))
        forward = c.get_total_flops()
        loss.backward()
    F.scaled_dot_product_attention = fused
    return forward, c.get_total_flops()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `fused = ...` | remembers the fast routine, to put it back later |
# | `FlopCounterMode` | counts every operation inside the block |
# | `forward = ...` | the count after the forward pass |
# | `loss.backward()` | the count goes on through the backward pass |
#
# **Guess first:** which of these four models is farthest from 6?

# %%
# CORE: four models. Shape is (vocabulary, context, layers, width).
tests = {"width 64": (256, 64, 4, 64), "width 128": (256, 64, 4, 128),
         "width 256": (256, 64, 4, 256), "width 128, context 512": (256, 512, 4, 128)}
counts = []
for name, shape in tests.items():
    m, T_ = GPT(*shape), shape[1]
    fwd, total = count_flops(m, 2, T_, shape[0])
    per = 2 * T_ * sum(p.numel() for p in m.parameters())
    counts.append((name, fwd / per, total / per))

# %%
# CORE: print the operations per parameter and token.
for name, f, t in counts:
    print(f"{name:>23}: forward {f:.2f} P, forward and backward {t:.2f} P")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_counts(counts)

# %% [markdown]
# The first three rows are close to 2 and 6. The context of 512 is farthest, with 9.04.
#
# The rule leaves out the attention scores. Their cost grows with the context length.
# For large models with a moderate context, that part is small.
# So the rule is good enough for planning.
#
# The position table counts as parameters but does no arithmetic. That pulls the number down a little.
#
# **Your turn:** 1 billion parameters read 100 billion tokens. How many operations?
# Then look at the two other rows.

# %%
# CORE: the rule of six for three runs.
for name, P_, N in [("1 billion on 100 billion tokens", 1e9, 100e9),
                    ("GPT-2 small on 10 billion tokens", 124439808, 10e9),
                    ("our plan: 7 billion on 1 trillion", 7e9, 1e12)]:
    print(f"{name:>35}: {6 * P_ * N:.1e} operations")

# %% [markdown]
# **Keep this:** training costs about 6 operations for each parameter and each token.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_card(2)

# %% [markdown]
# ## 3. Time and money
#
# **Why now:** work alone says little. We want days and money.
#
# First an honest measurement. How fast does our tiny model train on this computer?
# The answer is different on each computer, and from run to run.

# %%
# CORE: one training step (week 11).
opt = torch.optim.AdamW(tiny.parameters(), lr=1e-3)
def step(B=16):
    opt.zero_grad()
    tiny(torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T))).backward()
    opt.step()

# %% [markdown]
# Each step reads 16 sequences of 64 random tokens.

# %%
# CORE: run steps for one and a half seconds and count the tokens.
step(); t0 = time.perf_counter(); n = 0
while time.perf_counter() - t0 < 1.5:
    step(); n += 1
tok_s = n * 16 * T / (time.perf_counter() - t0)
flops_s = 6 * n_params(V, T, L, d) * tok_s
print(f"tiny model: {tok_s:,.0f} tokens per second (varies with your machine)")
print(f"that is about {flops_s / 1e9:.1f} billion operations per second")

# %%
# CORE: how long would GPT-2 small take at that speed?
days = 6 * n_params(*shapes["GPT-2 small"]) * 10e9 / flops_s / 86400
print(f"GPT-2 small on 10 billion tokens at that rate: {days:,.0f} days")

# %% [markdown]
# Look at the number of days. This is why training uses GPUs.
#
# The data sheet of a GPU gives its **peak** speed. Real training reaches less.
# What the code really achieves is the **sustained** speed.
# As a planning value, take between a third and a half of the peak.
#
# The speed and the price below are **example values that we made up**.
# Replace them with numbers from your own provider.
# A **GPU-hour** is one GPU used for one hour.

# %%
# CORE: from work to hours, days and money.
def plan(P, N, sustained=1.5e14, gpus=8, price=2.0):
    # the work, by the rule of six
    flops = 6 * P * N
    # one GPU does `sustained` operations each second
    gpu_hours = flops / sustained / 3600
    # more GPUs share the hours; the bill counts all of them
    return dict(flops=flops, gpu_hours=gpu_hours, days=gpu_hours / gpus / 24,
                money=gpu_hours * price)

# %% [markdown]
# | Line | What it computes | For our plan on 512 GPUs |
# |---|---|---|
# | `flops` | the work | 4.2 × 10²² operations |
# | `gpu_hours` | the work divided by the speed | 77,778 |
# | `days`, `money` | hours shared by GPUs; hours times price | 6.3 days, 155,556 |
#
# **Guess first:** we go from 512 to 1,024 GPUs. What happens to the days and the bill?

# %%
# CORE: our plan on 1, 512 and 1,024 GPUs.
gpu_list = [1, 512, 1024]
results = [plan(7e9, 1e12, gpus=g) for g in gpu_list]
for g, r in zip(gpu_list, results):
    print(f"{g:5,} GPUs: {r['gpu_hours']:,.0f} GPU-hours, {r['days']:7,.1f} days, "
          f"bill {r['money']:,.0f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
r = results[1]
draw_chain(r["flops"] / 1.5e14, r["gpu_hours"], r["days"], r["money"])
draw_days(gpu_list, [r["days"] for r in results], [r["money"] for r in results])

# %% [markdown]
# Twice the GPUs give half the days and the same bill. One GPU would need almost 9 years.
# This assumes that the GPUs share the work without loss.

# %%
# CORE: three runs of different size, each on 8 GPUs.
runs = [("124M on 10B tokens", 124e6, 10e9), ("1.6B on 100B tokens", 1.56e9, 100e9),
        ("7B on 1T tokens", 7e9, 1e12)]
for name, P_, N in runs:
    r = plan(P_, N)
    print(f"{name:>19}: {r['flops']:.1e} operations {r['gpu_hours']:7,.0f} GPU-hours "
          f"{r['days']:6,.1f} days {r['money']:8,.0f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_runs([r[0] for r in runs], [plan(P_, N)["gpu_hours"] for _, P_, N in runs])

# %% [markdown]
# Such a table tells you what is out of reach before you spend anything.
# It also shows what a mistake costs. A bug that ruins the last run wastes 155,556.
#
# **Keep this:** GPU-hours are work divided by sustained speed. More GPUs change the days,
# not the bill.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_card(5)

# %% [markdown]
# ## 4. Many GPUs, one model
#
# **Why now:** one GPU would need years. So many GPUs must train one model together.
#
# In **data-parallel** training, every GPU holds a full copy of the model.
# Each copy, or **replica**, reads a different part of the batch. A **worker** is one GPU with its copy.
#
# Start small: 16 examples, a model with three weights, and four workers.
#
# `page_random(8, 64)` gives 64 random numbers, the same as on the lesson page.

# %%
# CORE: 16 examples with three inputs each, the same as on the lesson page.
numbers = page_random(8, 64).reshape(16, 4)
X = numbers[:, :3]
y = X @ [1.0, 0.7, -0.8] + 0.5 * numbers[:, 3]
print("shape of the inputs:", X.shape, "  targets:", y.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_examples(X, y)

# %% [markdown]
# The model predicts the target as the three inputs times three weights, added up.
# Its gradient says how to change the weights (week 5 and week 8).

# %%
# CORE: the gradient on some of the examples. Every worker uses four of them.
w0 = np.array([0.6, -0.4, 0.2])

def grad(rows, w):
    error = X[rows] @ w - y[rows]
    return X[rows].T @ error / len(error)

parts = [np.arange(k, 16, 4) for k in range(4)]
grads = [grad(rows, w0) for rows in parts]

# %% [markdown]
# `parts` deals the examples out like cards: worker 1 gets examples 1, 5, 9 and 13.
#
# **Guess first:** we average the four gradients. How close is that to all 16 on one GPU?

# %%
# CORE: the four gradients, their average, and one GPU with all 16 examples.
for k, g in enumerate(grads):
    print(f"worker {k + 1}          :", g.round(2))
print("average of the four:", np.mean(grads, axis=0).round(2))
print("all 16 on one GPU  :", grad(np.arange(16), w0).round(2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_grads([(f"worker {k + 1}", g) for k, g in enumerate(grads)]
           + [("average", np.mean(grads, axis=0))])

# %% [markdown]
# The average is exactly the gradient of all 16. The four workers have slices of equal size.
# So the mean of four means is the mean of all.
#
# Then every copy makes the same step, so the copies stay equal.

# %%
# CORE: one step with the average gradient.
together = w0 - 0.4 * np.mean(grads, axis=0)          # 0.4 is the learning rate
print("every copy after one step:", together.round(2))

# %% [markdown]
# All four copies now hold the same three weights: 0.99, 0.43 and −0.22.
#
# ### A run with a mistake: skip the average
#
# **Guess first:** each worker applies its own gradient. Are the copies still equal?

# %%
# CORE: the mistake. Each copy uses only its own gradient.
copies = np.array([w0 - 0.4 * g for g in grads])
print("after 1 step:")
print(copies.round(2))

# %% [markdown]
# No. After one step there are already four different models. We go on for five steps.

# %%
# CORE: four more steps, still without the average.
for s in range(4):
    copies = np.array([w - 0.4 * grad(rows, w) for w, rows in zip(copies, parts)])
good = together.copy()
for s in range(4):
    good = good - 0.4 * grad(np.arange(16), good)     # the fix: average first
print("first weight, each alone:", copies[:, 0].round(2))
print("first weight, averaged  :", good[0].round(2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_apart(copies, good)

# %% [markdown]
# Four models, each trained on a quarter of the data. The fix is to average first.
#
# ### The same on a real model
#
# Now four copies of a small GPT. One batch has 32 sequences, so each worker reads 8.

# %%
# CORE: one model, four copies of it, and one batch.
torch.manual_seed(1)
W = 4
master = GPT(V, T, 2, 64)
# deepcopy: a full copy with weights of its own. Training it leaves master alone.
workers = [copy.deepcopy(master) for _ in range(W)]
x, y = torch.randint(0, V, (32, T)), torch.randint(0, V, (32, T))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_deal(x)

# %% [markdown]
# **Guess first:** is the gradient of one worker close to the gradient of the whole batch?

# %%
# CORE: gradients of the whole batch and of each worker's slice.
master(x, y).backward()                          # the whole batch on one machine
for w, model in enumerate(workers):
    model(x[w::W], y[w::W]).backward()           # worker w sees 8 of the 32 sequences

def flat(m):
    return torch.cat([p.grad.flatten() for p in m.parameters()])

gap = (flat(workers[0]) - flat(master)).norm() / flat(master).norm()
print(f"worker 1 alone is off by {gap.item():.2f} times "
      "the length of the true gradient")

# %% [markdown]
# It is far off. The error is longer than the true gradient itself.
#
# In a real cluster an operation called **all-reduce** does the averaging over the network.

# %%
# CORE: every copy ends up with the average gradient.
def all_reduce_mean(models):
    for ps in zip(*[m.parameters() for m in models]):
        avg = sum(p.grad for p in ps) / len(models)
        for p in ps:
            p.grad = avg.clone()

all_reduce_mean(workers)
largest = (flat(workers[0]) - flat(master)).abs().max().item()
print(f"after averaging, the largest difference is {largest:.1e}")

# %% [markdown]
# The difference is only rounding. Now several steps: do the copies stay equal?

# %%
# CORE: five training steps with four workers.
opts = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in workers]
for s in range(5):
    x, y = torch.randint(0, V, (32, T)), torch.randint(0, V, (32, T))
    for w, m in enumerate(workers):
        m.zero_grad(); m(x[w::W], y[w::W]).backward()
    all_reduce_mean(workers)
    for o in opts:
        o.step()

# %%
# CORE: compare all weights of the four copies.
weights = [torch.cat([p.detach().flatten() for p in m.parameters()]) for m in workers]
print("copies identical after 5 steps:",
      all(torch.equal(weights[0], w) for w in weights[1:]))

# %% [markdown]
# They are identical. Only gradients travel between GPUs, never weights.
#
# - In an all-reduce, each worker sends less than twice the size of the gradient.
# - The **effective batch size** is workers times sequences per worker. Here it is 4 × 8 = 32.
# - First limit: every step must wait for the network.
# - Second limit: a much larger batch needs a new learning rate, and helps less and less.
#
# ### When the model does not fit

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_split()

# %% [markdown]
# - **Tensor parallelism:** one matrix is cut into parts. Each GPU computes its part.
# - **Pipeline parallelism:** each GPU holds some layers. Data passes from one to the next.
# - The optimizer state can also be shared, so that each GPU keeps one part of it.
#
# The accumulation of week 24 is the same sum on one GPU, one micro-batch after another.

# %% [markdown]
# ## 5. A line you can extend
#
# **Why now:** we can pay for one large run. Small runs can tell us how good it will be.
#
# In 2020 a study trained many sizes of models. It found a regular pattern.
# Some loss cannot be removed. It is called the **floor**.
#
# First a made-up example with six models, from 0.1 to 100 million parameters.
# The truth is known: floor 2.0, and above it a part that shrinks as the model grows.

# %%
# CORE: six model sizes (in millions) and their losses, with 1 % noise.
size = 10 ** np.arange(-1, 2.1, 0.6)
truth = 2 + 40 * (size * 1e6) ** -0.25
loss6 = truth * np.exp(0.01 * page_random(35, 6))
for p, l in zip(size, loss6):
    print(f"{p:6.1f} million parameters   loss {l:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_six_dots(size, loss6)
draw_six_dots(size, loss6, log_x=True)

# %% [markdown]
# The second picture changes only the axis. Each step to the right multiplies the size by ten.
#
# Now subtract the floor, and take logarithms of both sides. A **power law** says
#
# $$\text{loss} - \text{floor} = a \times P^{-b}
# \qquad \log(\text{loss} - \text{floor}) = \log a - b \log P$$
#
# The second form is a straight line with slope $-b$. So we fit a line to the logarithms.

# %%
# CORE: fit a power law by fitting a straight line to the logarithms.
def fit_power(P, excess):
    slope, intercept = np.polyfit(np.log(P), np.log(excess), 1)
    return math.exp(intercept), -slope

a6, b6 = fit_power(size, loss6 - 2.0)
print(f"loss = 2.0 + {a6:.2f} * P^-{b6:.2f}     (P in millions)")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_line(size, loss6 - 2.0, a6, b6)

# %% [markdown]
# The dots lie on a line with slope −0.24. The true slope is −0.25.
#
# **Guess first:** with slope −0.25, how many times more parameters halve the part above the floor?

# %%
# CORE: size factor that halves the part above the floor.
for b in [0.25, 0.1]:
    print(f"exponent {b}: {2 ** (1 / b):,.0f} times more parameters")

# %% [markdown]
# The answer is 16. With an exponent of 0.1 it takes 1,024 times more.
#
# ### A run with a mistake: forget the floor
#
# **Guess first:** you fit a line and forget the floor. It passes close to all six dots.
# Is it still right for a model 10,000 times larger than the largest one?

# %%
# CORE: extend both fits to 1 trillion parameters (a million millions).
a_no, b_no = fit_power(size, loss6)
miss = np.abs(a_no * size ** -b_no - loss6).max()
print(f"without the floor, the line misses the six dots by at most {miss:.2f}")
print(f"at 1 trillion, with the floor   : {2 + a6 * 1e6 ** -b6:.2f}")
print(f"at 1 trillion, without the floor: {a_no * 1e6 ** -b_no:.2f}")
print(f"at 1 trillion, the truth        : {2 + 40 * 1e12 ** -0.25:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_extend(size, loss6, (2.0, a6, b6), (a_no, b_no))

# %% [markdown]
# No. The rose line goes under the floor. It promises a loss that no model can reach.
#
# ### A real study, with trained models
#
# Now we train models. We need data whose best possible loss is known.
# So we build a made-up language with 24 tokens.
#
# The next token depends on the two tokens before it. A fixed random network decides how.
# We call it the **teacher**. Its true probabilities are known.
# So we can compute the **entropy** (week 5): the loss of a perfect model.

# %%
# CORE: the random tables of the teacher.
torch.set_num_threads(1)                       # tiny matrices: one thread is faster
Vs = 24
g = torch.Generator().manual_seed(0)
Ea, Eb = torch.randn(Vs, 12, generator=g), torch.randn(Vs, 12, generator=g)
M1, M2 = torch.randn(24, 64, generator=g), torch.randn(64, Vs, generator=g)

# %%
# CORE: the true probabilities of the next token, for every context.
pairs = torch.cartesian_prod(torch.arange(Vs), torch.arange(Vs))
h = torch.tanh(torch.cat([Ea[pairs[:, 0]], Eb[pairs[:, 1]]], 1) @ M1 * 0.45)
teacher = torch.softmax(h @ M2 * 0.28, dim=1)          # 576 contexts x 24 tokens

# %% [markdown]
# | Line | What it makes |
# |---|---|
# | `Ea`, `Eb` | a list of 12 numbers for each token, one table per place |
# | `pairs` | all 576 pairs of tokens: the contexts |
# | `h`, `teacher` | one hidden layer, then a softmax: the true probabilities |

# %%
# CORE: the best possible loss. Every context is equally likely.
floor = -(teacher * teacher.log()).sum(1).mean().item()
print(f"best possible loss: {floor:.3f}    "
      f"loss of a uniform guess: {math.log(Vs):.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_language(teacher, floor)

# %% [markdown]
# No model can go under the teal line. A model that has learned nothing is near the gray line.
#
# The model that learns this language is the neural language model of week 15.

# %%
# CORE: the student model (one definition).
class Student(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Embedding(Vs, width)
        self.hid = nn.Linear(2 * width, 2 * width)
        self.out = nn.Linear(2 * width, Vs)

    def forward(self, c):
        return self.out(F.gelu(self.hid(self.emb(pairs[c]).flatten(1))))

# %% [markdown]
# `width` sets the size. The model looks up both tokens, mixes them in one layer, and scores 24 tokens.

# %%
# CORE: draw training examples, and measure the exact loss.
def sample_batch(n, gen):
    c = torch.randint(0, Vs * Vs, (n,), generator=gen)
    return c, torch.multinomial(teacher[c], 1, generator=gen)[:, 0]

def true_loss(m):
    with torch.no_grad():
        logp = F.log_softmax(m(torch.arange(Vs * Vs)), dim=1)
    return -(teacher * logp).sum(1).mean().item()

# %% [markdown]
# `true_loss` uses all 576 contexts and the true probabilities. So it has no sampling noise.

# %%
# CORE: train one student and return its loss and size (one definition).
def train_student(width, steps, seed=0, B=256, lr=1e-2):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed + 100)
    m = Student(width); opt = torch.optim.Adam(m.parameters(), lr=lr)
    for s in range(steps):
        for group in opt.param_groups:          # warmup, then cosine decay (week 24)
            cos = 0.5 * (1 + math.cos(math.pi * s / steps))
            group["lr"] = lr * min(1, (s + 1) / 20) * (0.05 + 0.95 * cos)
        c, t = sample_batch(B, gen)
        opt.zero_grad(); F.cross_entropy(m(c), t).backward(); opt.step()
    return true_loss(m), sum(p.numel() for p in m.parameters())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `seed` | the same seed gives the same model and the same examples |
# | `group["lr"]` | the learning rate rises for 20 steps, then falls |
# | last line | the exact loss, and the number of parameters |
#
# **Guess first:** eight models, each 600 steps. Does the largest one reach 2.052?

# %%
# CORE: eight widths, the same training for each.
widths = [1, 2, 3, 4, 6, 8, 12, 16]
res = [train_student(w, 600, B=128) for w in widths]
sizes = np.array([p for _, p in res]); losses = np.array([l for l, _ in res])
for w, p, l in zip(widths, sizes, losses):
    print(f"width {w:2d}  {p:6,} parameters  loss {l:.3f}"
          f"  above the floor {l - floor:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_study(sizes, losses, floor)

# %% [markdown]
# No. Each increase in size helps, and helps less than the one before.
#
# We hide the two largest models from the fit. Then we use them to test the prediction.

# %%
# CORE: fit the six smallest models, with and without the floor.
a, b = fit_power(sizes[:6], losses[:6] - floor)
a0, b0 = fit_power(sizes[:6], losses[:6])                  # the mistake: no floor
print(f"with the floor   : loss = {floor:.3f} + {a:.2f} * P^-{b:.2f}")
print(f"without the floor: loss = {a0:.2f} * P^-{b0:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_fits(sizes, losses, floor, a, b, a0, b0)

# %%
# CORE: compare the predictions with the two hidden models.
for p, l in zip(sizes[6:], losses[6:]):
    print(f"{p:,} parameters: measured {l:.3f}   with floor {floor + a * p ** -b:.3f}"
          f"   without floor {a0 * p ** -b0:.3f}")
print("at one million parameters the fit without a floor promises "
      f"{a0 * 1e6 ** -b0:.2f}")
print(f"nothing can beat {floor:.2f}")

# %% [markdown]
# Close to the data, both fits look reasonable, and neither is exact.
# The two hidden models do better than the fit with the floor says.
# So six small models did not fix the slope well.
#
# Far from the data, the fit without a floor promises an impossible loss.
# On real text nobody knows the floor, so it must be estimated.
#
# A fit is only good under its conditions. All these models read the same number of tokens.
# A much larger model would need more data to stay on the line.
# Trust a line up to about ten times beyond the data, then measure again.
#
# **Keep this:** subtract the floor, then fit a line on log axes. Far past the data, do not trust it.

# %% [markdown]
# ## 6. How large should it be?
#
# **Why now:** loss falls with size and with data. A budget must be shared between them.
#
# The training work is $6PN$. Fix it. A large model then reads few tokens.
# A small model reads many.
#
# **Your turn:** our plan has 7 billion parameters and 1 trillion tokens.
# How many tokens does each parameter get?

# %%
# CORE: tokens per parameter in our plan.
print(f"{1e12 / 7e9:.0f} tokens for each parameter")

# %% [markdown]
# The answer is about 143.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_area()

# %% [markdown]
# Next a formula with a size term and a data term. Its constants are made up, for illustration.
#
# $$\text{loss} = 1.8 + 300\,P^{-0.3} + 737\,N^{-0.3}$$
#
# A small $P$ makes the first term large. A small $N$ makes the second term large.

# %%
# CORE: the loss for a model size P and a budget C of operations.
def loss_at(P, C):
    N = C / 6 / P                       # the tokens that the budget pays for
    return 1.8 + 300 * P ** -0.3 + 737 * N ** -0.3

def best_size(C):
    grid = np.logspace(7, 13, 60001)
    return grid[np.argmin(loss_at(grid, C))]

# %% [markdown]
# `best_size` tries many sizes and keeps the one with the lowest loss.

# %%
# CORE: the best split of a budget of 10²² operations, and of 100 times that.
for C in [1e22, 1e24]:
    p = best_size(C); n = C / 6 / p
    print(f"budget {C:.0e}: {p / 1e9:.1f} billion parameters, {n / 1e9:,.0f} billion "
          f"tokens, {n / p:.0f} per parameter, loss {loss_at(p, C):.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_valley(1e22, best_size(1e22))

# %% [markdown]
# The curve is a valley. With 100 times the budget, both numbers grow 10 times.
#
# **Guess first:** you miss the best size by a factor of two. How much worse is the loss?

# %%
# CORE: sizes that miss the best one.
p = best_size(1e22)
for factor in [1, 2, 10]:
    print(f"{factor:2d} times the best size: loss {loss_at(factor * p, 1e22):.3f}")

# %% [markdown]
# Only about 0.01 worse for a factor of two. The bottom of the valley is flat.
#
# Now our plan. It costs $4.2 \times 10^{22}$ operations.

# %%
# CORE: the best model for the budget of our plan, and our 7 billion.
C = 6 * 7e9 * 1e12
p = best_size(C)
print(f"best: {p / 1e9:.0f} billion parameters, {C / 6 / p / 1e9:,.0f} billion tokens, "
      f"loss {loss_at(p, C):.3f}")
print(f"ours: 7 billion parameters, 1,000 billion tokens, loss {loss_at(7e9, C):.3f}")

# %% [markdown]
# In 2022 a study trained hundreds of models. It found that size and tokens should grow together.
# It gave about twenty tokens per parameter.
# Its model of 70 billion on 1.4 trillion tokens beat one of 280 billion on about 300 billion.
#
# Report such a number with care:
#
# - It comes from experiments. It is not a law of nature.
# - It counts only the cost of training.
# - A model that gets many requests is often made smaller, and trained longer.
#
# ### The same experiment, measured
#
# Now we spend two budgets on our made-up language, with five model sizes each.
# **Guess first:** which size wins, the smallest, the largest, or one in between?

# %%
# CORE: spend one budget on one size, with two seeds.
def spend(budget, width, B=64, seeds=2):
    P = sum(p.numel() for p in Student(width).parameters())
    steps = int(budget / P)                       # a larger model gets fewer steps
    runs = [train_student(width, steps, seed=s, B=B)[0] for s in range(seeds)]
    return P, steps * B, float(np.mean(runs))

# %% [markdown]
# The budget here is parameters times steps. Each step reads 64 tokens.

# %%
# CORE: two budgets, five sizes each.
fronts = {C: [spend(C, w) for w in (4, 8, 12, 16, 32)] for C in (1e5, 4e5)}

# %%
# CORE: print both tables.
for C, rows in fronts.items():
    print(f"budget {6 * C * 64:.1e} operations")
    for p, n, l in rows:
        best = "  <- best" if l == min(r[2] for r in rows) else ""
        print(f"  {p:6,} parameters on {n:7,} tokens ({n / p:5.1f} each)  "
              f"loss {l:.3f}{best}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_budgets(fronts)

# %% [markdown]
# Each budget gives a curve with a low point in the middle.
# On the left, the model is too small to express the language. On the right, it saw too few tokens.
#
# With the small budget, the smallest model is almost as good as the best one.
# With four times the budget it is clearly behind, and the larger models have caught up.
# More budget favors larger models.
#
# The star sits on the same size both times. Our list of sizes is coarse, and the curves are flat.
# Two seeds also leave some noise. Do not read much into the exact point.
#
# Our best models get about 3 and 12 tokens per parameter. This has nothing to do with twenty.
# The ratio depends on the data, the model and the training recipe. The method carries over.
#
# **Keep this:** for a fixed budget there is a best model size. Larger budgets favor larger models.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_card(6)

# %% [markdown]
# For the lowest loss, this budget would buy 19 billion parameters and 374 billion tokens.
# For heavy use, 7 billion can still be the right choice.
#
# ## On your own machine
#
# PyTorch's `DistributedDataParallel` does the averaging of section 4 across real GPUs.
# It runs one process per GPU. This block is not executed here.
#
# ```python
# # start with:  torchrun --nproc_per_node=8 train.py
# import os, torch, torch.distributed as dist
# from torch.nn.parallel import DistributedDataParallel as DDP
#
# dist.init_process_group("nccl")
# rank = int(os.environ["LOCAL_RANK"])
# torch.cuda.set_device(rank)
# model = DDP(GPT(config).to(rank), device_ids=[rank])
#
# for x, y in loader_for(rank):           # every process reads other data (week 23)
#     loss = model(x.to(rank), y.to(rank))
#     loss.backward()                     # gradients are averaged across GPUs in here
#     opt.step(); opt.zero_grad(set_to_none=True)
# dist.destroy_process_group()
# ```
#
# ## The page to keep
#
# | Question | Rule |
# |---|---|
# | Memory to run | 2 bytes per parameter (16-bit) |
# | Memory to train | 16 bytes per parameter, plus activations |
# | Activations, numbers per token | about $16 \times L \times d$ |
# | Work | $6 \times P \times N$ operations |
# | GPU-hours | work ÷ sustained speed ÷ 3600 |
# | Many GPUs | average the gradients, so the copies stay equal |
# | Loss and size | loss − floor falls as a power of the size |
# | One budget | the best size is in between, and the bottom is flat |
#
# Next: open the practice notebook and write these pieces yourself.
