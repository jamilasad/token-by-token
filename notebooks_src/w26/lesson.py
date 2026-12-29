# %% [markdown]
# # Week 26 · Model families and the modern architecture
#
# A **transformer** is the network you built in weeks 17 to 21.
# Today's models still are transformers. Several parts inside them have changed.
#
# This week asks one question. **A model comes with a short settings file. What do its lines tell you?**
#
# **What we build**
#
# 1. Three families: who may look at whom.
# 2. A tiny masked language model, which uses both sides of a gap.
# 3. One span corruption example, the exercise of T5.
# 4. The sizes of three models that only write.
# 5. The new parts of a block: RMSNorm, SwiGLU, rotary positions, shared keys.
# 6. The memory for keys and values.
# 7. A mixture of experts, and a router that has to be balanced.
# 8. A settings file, read and counted.
#
# **How real work differs.** Real models have billions of weights. Our models have thousands.
# So they train in seconds here. The parts and the counting are the same.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers and data for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning**
#
# | Color | Meaning |
# |---|---|
# | Blue | reads in both directions (**encoder**), and the queries |
# | Green | reads only what came before (**decoder**) |
# | Amber | looks from one text into the other (**cross-attention**), and kept keys and values |
# | Violet | **normalization**: rescaling a list of numbers |
# | Teal | the **feed-forward** part, and its experts |
# | Rose | hidden words and mistakes |
# | Gray | anything else |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Causal mask** (week 18): a token may only look at itself and earlier tokens.
# - **Cross-attention** (week 18): the queries come from one text, the keys and values from another.
# - **Feed-forward network** (week 20): the small network that works on each token alone.
# - **Layer norm** (week 11) and **pre-norm** (week 20): where and how a block rescales numbers.
# - **Rotary positions** (week 19) and the **KV cache** (week 22): both come back today.

# %%
# CORE: load the libraries and fix the random numbers.
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0); torch.set_num_threads(1)

# %% [markdown]
# A **seed** fixes the random numbers. So your models come out like the ones described here.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code and two small data sets of the lesson page.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, GREEN, AMBER, VIOLET = "#2747D4", "#17694A", "#A87B00", "#7A4FB5"
TEAL, ROSE, GRAY, INK = "#0B8A94", "#C62F45", "#8A92A6", "#20242F"
TEALS = plt.matplotlib.colors.LinearSegmentedColormap.from_list("t", ["white", TEAL])
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def page_scores(tokens):
    """The router scores of the page: 12 tokens, 6 experts. Same small random maker."""
    state, m = [14], 0xFFFFFFFF

    def r():
        state[0] = (state[0] + 0x6D2B79F5) & m
        t = state[0]
        t = ((t ^ (t >> 15)) * (t | 1)) & m
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & m)) & m
        return ((t ^ (t >> 14)) & m) / 4294967296

    def normal():
        u, v = 0, 0
        while u == 0:
            u = r()
        while v == 0:
            v = r()
        return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)

    v = np.array([[normal() for _ in range(8)] for _ in tokens])
    X = np.array([[normal() * 0.45 for _ in range(8)] for _ in range(6)])
    S = v @ X.T
    S[:, 2] += 1.6                                   # the third expert starts ahead
    return S


def _blank(w, h, width, height, title=None):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    if title:
        ax.set_title(title)
    return ax


def _card(ax, x, y, w, h, text, color, size=10, alpha=0.14):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, alpha=alpha, lw=0))
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
            fontsize=size)


def draw_grids(panels, size=3.2):
    """panels: (title, words, table of color names; '' means not allowed)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(size * len(panels), size + 0.5),
                             squeeze=False)
    for ax, (title, words, colors) in zip(axes[0], panels):
        n = len(words)
        for i in range(n):
            for j in range(n):
                c = colors[i][j]
                ax.add_patch(plt.Rectangle((j + .05, i + .05), .9, .9,
                             fc=c or "white", alpha=.75 if c else 1,
                             ec=c or "#D5D8E2"))
        ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect("equal")
        ax.set_xticks(np.arange(n) + .5, words, rotation=60, fontsize=9)
        ax.set_yticks(np.arange(n) + .5, words, fontsize=9)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=10.5)
    axes[0][0].set_ylabel("the word that asks (row)")
    plt.tight_layout(); plt.show()


def draw_corpus(sentences):
    ax = _blank(2, 12, 10, 4.2, "The 24 sentences behind the guesses")
    for i, s in enumerate(sentences):
        _card(ax, i // 12 + .02, i % 12 + .08, .96, .84, s, GRAY, size=9.5)
    plt.show()


def draw_guesses(panels):
    """panels: (title, {word: count}). The word 'river' is drawn in rose."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.9),
                             sharex=True)
    for ax, (title, counts) in zip(axes, panels):
        total = sum(counts.values())
        top = sorted(counts.items(), key=lambda p: (-p[1], p[0]))[:5]
        for i, (w, c) in enumerate(top):
            ax.barh(i, c / total, color=ROSE if w == "river" else GRAY)
            ax.text(c / total + .02, i, f"{c} of {total}", va="center", fontsize=9)
        ax.set_yticks(range(len(top)), [w for w, _ in top]); ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("share of the guesses")
    plt.tight_layout(); plt.show()


def draw_toy(x):
    ax = _blank(13.4, len(x) + .9, 8.6, .55 * len(x) + .9,
                "Toy sentences: left + right, remainder after 5, gives the middle")
    for i, row in enumerate(x.tolist()):
        for j, v in enumerate(row):
            _card(ax, j + (j // 3) * .4, i + .1, .9, .8, str(v),
                  INK if j % 3 == 1 else GRAY, size=12)
        for g in range(2):
            a, b, c = row[3 * g:3 * g + 3]
            ax.text(7 + 3.2 * g, i + .5, f"({a} + {c}) → {b}", va="center")
    ax.text(1.45, len(x) + .5, "group 1", ha="center", color=GRAY)
    ax.text(4.85, len(x) + .5, "group 2", ha="center", color=GRAY)
    plt.show()


def draw_rows(rows, title, width=10, cell=1.0):
    """rows: (name, list of (text, color))."""
    n = max(len(r) for _, r in rows)
    ax = _blank(n * cell + 2.6, len(rows), width, .6 * len(rows) + .5, title)
    for i, (name, row) in enumerate(rows):
        ax.text(0, i + .5, name, va="center", fontweight="bold")
        for j, (text, color) in enumerate(row):
            _card(ax, 2.5 + j * cell, i + .12, cell - .08, .76, text, color,
                  alpha=.28 if color == ROSE else .12)
    plt.show()


def draw_losses(h1, h2):
    smooth = lambda h: np.convolve(h, np.ones(20) / 20, "valid")
    plt.figure(figsize=(6.4, 3))
    plt.plot(smooth(h1), color=BLUE, label="masked model")
    plt.plot(smooth(h2), color=GREEN, label="causal model")
    plt.xlabel("step"); plt.ylabel("loss (smoothed)"); plt.legend()
    plt.title("Two objectives: compare shapes, not heights"); plt.show()


def draw_accuracy(rows):
    fig, ax = plt.subplots(figsize=(7.6, 3))
    for k, (name, values, color) in enumerate(rows):
        xs = np.arange(3) + (k - .5) * .38
        ax.bar(xs, values, .36, color=color, label=name)
        for x, v in zip(xs, values):
            ax.text(x, v + .02, f"{v:.2f}", ha="center", fontsize=9)
    ax.axhline(.2, color=GRAY, ls=":", label="pure chance, 0.2")
    ax.set_xticks(range(3), ["left word", "middle word", "right word"])
    ax.set_ylim(0, 1.38); ax.set_ylabel("share correct")
    ax.legend(ncol=3, loc="upper center"); plt.show()


def draw_sizes_gpt():
    names, v = ["GPT, 2018", "GPT-2, 2019", "GPT-3, 2020"], [.117, 1.5, 175]
    fig, ax = plt.subplots(figsize=(7.6, 2.4))
    ax.barh(names, v, color=GREEN); ax.set_xscale("log"); ax.invert_yaxis()
    for i, (x, t) in enumerate(zip(v, ["117 million", "1.5 billion", "175 billion"])):
        ax.text(x * 1.15, i, t, va="center")
    ax.set_xlim(.05, 1500); ax.set_xticks([.1, 1, 10, 100],
                                          ["0.1", "1", "10", "100"])
    ax.set_xlabel("billion weights (each mark is ten times the one before)")
    ax.set_title("The largest size of three models that only write"); plt.show()


def draw_norms(x, outputs, title):
    n = 1 + len(outputs)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 2.6))
    items = [("input", x, GRAY)] + [(n, v, VIOLET) for n, v in outputs]
    for ax, (name, v, color) in zip(axes, items):
        v = v.detach().numpy()
        ax.bar(range(len(v)), v, color=color)
        for i, a in enumerate(v):
            ax.text(i, a + (.04 if a >= 0 else -.04) * np.abs(v).max(), f"{a:.2f}",
                    ha="center", va="bottom" if a >= 0 else "top", fontsize=9)
        big = np.abs(v).max() * 1.35
        ax.set_ylim(-big if v.min() < 0 else 0, big); ax.axhline(0, color=GRAY, lw=1)
        ax.set_title(name); ax.set_xticks([])
    fig.suptitle(title, fontweight="bold"); plt.tight_layout(); plt.show()


def draw_gate(a, out):
    z = np.linspace(-6, 5, 300)
    fig, ax = plt.subplots(figsize=(6.4, 3))
    ax.plot(z, z / (1 + np.exp(-z)), color=TEAL, lw=2.4)
    for x, o in zip(a.tolist(), out.tolist()):
        y = x / (1 + math.exp(-x))
        ax.scatter([x], [y], color=INK, zorder=3)
        ax.annotate(f"a = {x:g}\noutput {o:.2f}", (x, y), xytext=(-8, 10),
                    textcoords="offset points", ha="right", fontsize=9)
    ax.axhline(0, color=GRAY, lw=1); ax.set_xlabel("gate input a")
    ax.set_ylabel("silu(a)"); ax.set_ylim(-.8, 5.8)
    ax.set_title("The gate: silu, with the signal b = 2"); plt.show()


def draw_product(x, y):
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    s = ax.scatter(x[:, 0], x[:, 1], c=y, cmap="BrBG", vmin=-4, vmax=4, s=14)
    fig.colorbar(s, label="target y = x1 · x2")
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_aspect("equal")
    ax.set_title("One batch of the task"); plt.show()


def draw_turns(turned):
    """turned: table (positions, 8). Pair i is (column i, column i + 4)."""
    speed = ["1", "0.1", "0.01", "0.001"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    for i, ax in enumerate(axes):
        ax.add_patch(plt.Circle((0, 0), 1, fc="none", ec="#D5D8E2"))
        for p in range(4):
            a, b = float(turned[p, i]), float(turned[p, i + 4])
            ax.annotate("", (a, b), (0, 0), arrowprops=dict(arrowstyle="->", color=BLUE,
                        lw=1.8, alpha=1 - .2 * p))
            if i == 0:
                ax.text(1.18 * a, 1.18 * b, f"pos {p}", fontsize=9, ha="center",
                        va="center")
        ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.1, 1.45); ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"pair {i + 1}: {speed[i]} per step", fontsize=10.5)
    fig.suptitle("The same pair at positions 0 to 3", fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_share(heads, groups_list):
    fig, axes = plt.subplots(1, len(groups_list), figsize=(3.7 * len(groups_list), 2.3))
    for ax, g in zip(axes, groups_list):
        ax.set_xlim(-.2, heads); ax.set_ylim(-.3, 3); ax.axis("off")
        share = heads // g
        for h in range(heads):
            _card(ax, h + .08, 2.1, .84, .7, "Q", BLUE, size=9)
        for k in range(g):
            left, wide = k * share, share
            _card(ax, left + .08, 0, wide - .16, .7, "K V", AMBER, size=9, alpha=.3)
            for h in range(left, left + share):
                ax.plot([h + .5, left + wide / 2], [2.1, .7], color=GRAY, lw=1)
        ax.set_title(f"{g} key-value group" + "s" * (g > 1), fontsize=10.5)
    fig.suptitle(f"{heads} query heads stay. Keys and values are shared.",
                 fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_cache(sizes):
    """sizes: {groups: GB for one conversation of 32,768 tokens}."""
    fig, ax = plt.subplots(figsize=(7.6, 2.4))
    names = [f"{g} group" + "s" * (g > 1) for g in sizes]
    ax.barh(names, list(sizes.values()), color=AMBER)
    for i, v in enumerate(sizes.values()):
        ax.text(v + .2, i, f"{v:.2f} GB", va="center")
    ax.axvline(14, color=GRAY, ls="--")
    ax.text(13.8, 2, "7 billion weights: 14 GB", color=INK, ha="right", va="center")
    ax.invert_yaxis(); ax.set_xlim(0, 20); ax.set_xlabel("GB of memory")
    ax.set_title("One conversation of 32,768 tokens, 32 layers"); plt.show()


def draw_blocks(rows):
    """rows: (part, count in 2017, count now)."""
    fig, axes = plt.subplots(1, len(rows), figsize=(11, 2.7))
    colors = {"attention": BLUE, "feed-forward": TEAL, "norms": VIOLET, "block": GRAY}
    for ax, (part, a, b) in zip(axes, rows):
        ax.bar(["2017", "now"], [a, b], color=colors[part])
        for i, v in enumerate([a, b]):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
        ax.set_title(part); ax.set_ylim(0, max(a, b) * 1.2); ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    fig.suptitle("Weights of one block at width 768", fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_changes(changes):
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    names, v = list(changes), [c / 1e6 for c in changes.values()]
    ax.barh(names, v, color=GRAY); ax.invert_yaxis(); ax.axvline(0, color=INK, lw=1)
    for i, c in enumerate(changes.values()):
        ax.text(max(c / 1e6, 0) + .4, i, f"{c:+,}" if c else "0", va="center",
                fontsize=9)
    ax.set_xlim(-27, 11); ax.set_xlabel("million weights more or less, in one block")
    ax.set_title("Width 4,096: what each replacement changes"); plt.show()


def draw_score_table(tokens, S):
    fig, ax = plt.subplots(figsize=(8.8, 3.2))
    ax.imshow(S.T, cmap="BrBG", vmin=-3.5, vmax=3.5, aspect="auto")
    for i in range(S.shape[0]):
        for e in range(S.shape[1]):
            ax.text(i, e, f"{S[i, e]:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(S[i, e]) > 2.2 else INK)
    ax.set_xticks(range(len(tokens)), tokens)
    ax.set_yticks(range(S.shape[1]), [f"expert {e + 1}" for e in range(S.shape[1])])
    ax.tick_params(length=0); ax.set_title("Router scores: 12 tokens, 6 experts")
    plt.show()


def draw_loads(items):
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 2.7), sharey=True)
    for ax, (title, load) in zip(axes, items):
        ax.bar(range(1, len(load) + 1), load, color=TEAL)
        for e, v in enumerate(load):
            ax.text(e + 1, v + .15, str(v), ha="center")
        ax.axhline(4, color=GRAY, ls="--"); ax.set_ylim(0, 10.5)
        ax.set_title(title, fontsize=10.5); ax.set_xlabel("expert")
    axes[0].set_ylabel("tokens (even share: 4)")
    plt.tight_layout(); plt.show()


def draw_kinds(x, kind):
    x = x.numpy() - x.numpy().mean(0)
    p = x @ np.linalg.svd(x, full_matrices=False)[2][:2].T
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for k, (mark, color) in enumerate(zip("os^D", [INK, "#555B6B", GRAY, "#B4BAC8"])):
        sel = kind.numpy() == k
        ax.scatter(p[sel, 0], p[sel, 1], marker=mark, s=16, color=color,
                   label=f"kind {'ABCD'[k]}")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5)); ax.set_xticks([])
    ax.set_yticks([]); ax.set_title("400 tokens: 16 numbers, flattened to 2")
    plt.show()


def draw_shares(runs):
    """runs: (title, table of shares, steps by experts)."""
    fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 3), sharey=True)
    styles = [("-", "#05474D"), ("--", TEAL), (":", "#3FA3AB"), ("-.", "#8CCBD0")]
    for ax, (title, loads) in zip(axes, runs):
        for e, (s, c) in enumerate(styles):
            ax.plot(loads[:, e], ls=s, color=c, lw=1.8, label=f"expert {e + 1}")
        ax.set_title(title); ax.set_xlabel("step")
    axes[0].set_ylabel("share of the tokens")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1, .5))
    plt.tight_layout(); plt.show()


def draw_routing(runs):
    """runs: (title, counts of kind (row) by expert (column))."""
    fig, axes = plt.subplots(1, len(runs), figsize=(4.3 * len(runs), 3.2))
    for ax, (title, t) in zip(axes, runs):
        ax.imshow(t, cmap=TEALS, vmin=0, vmax=1400)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(t[i, j]), ha="center", va="center", color=INK)
        ax.set_xticks(range(4), [f"expert {e + 1}" for e in range(4)], fontsize=9)
        ax.set_yticks(range(4), [f"kind {k}" for k in "ABCD"], fontsize=9)
        ax.tick_params(length=0); ax.set_title(title, fontsize=10.5)
    plt.tight_layout(); plt.show()


def draw_gpu(rows, limit=80):
    """rows: (name, GB of weights, GB of cache)."""
    fig, ax = plt.subplots(figsize=(8.6, .5 * len(rows) + 1.3))
    for i, (name, w, c) in enumerate(rows):
        ax.barh(i, w, color=GRAY, label="weights" if i == 0 else None)
        label = "kept keys and values" if i == 0 else None
        ax.barh(i, c, left=w, color=AMBER, label=label)
        ax.text(84, i, f"{w + c:.1f} GB", va="center")
    ax.axvline(limit, color=ROSE, ls="--", label=f"one GPU: {limit} GB")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("GB of memory")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Three families
#
# **Why now:** all three families use the same block. One table of allowed looks makes the difference.
#
# **Attention** (week 17) lets each word take information from other words.
# A **mask** is a table that says which looks are allowed.
#
# Read this sentence: "the river bank was flooded".
# **Decide first:** which words tell you that this bank is not a bank with money?

# %%
# CORE: two masks for one sentence. True means "may look".
words = "the river bank was flooded".split()
encoder = np.ones((5, 5), dtype=bool)           # everyone sees everyone
decoder = np.tril(encoder)                      # only itself and earlier words
for name, mask in [("encoder", encoder), ("decoder", decoder)]:
    print(f"{name}: 'bank' may look at", [w for w, ok in zip(words, mask[2]) if ok])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_grids([("encoder-only: both directions", words, np.where(encoder, BLUE, "")),
            ("decoder-only: earlier words", words, np.where(decoder, GREEN, ""))])

# %% [markdown]
# **Answer:** "river", and also "flooded".
#
# `np.tril` keeps the lower left half of a table. That is the causal mask of week 18.
#
# The encoder's "bank" can use "flooded". The decoder's "bank" cannot, because that word comes later.
# So it must keep both meanings open for now. This is the price of being able to write.
#
# The third family has two stacks. The encoder reads "the sea is calm".
# The decoder writes the French sentence "la mer est calme", word by word.
#
# **Decide first:** the decoder is writing "est". Which words may it use?

# %%
# CORE: the big table of an encoder-decoder, 4 English and 4 French words.
both = "the sea is calm la mer est calme".split()
big = np.zeros((8, 8), dtype=object); big[:] = ""
big[:4, :4] = BLUE                                        # encoder reads English
big[4:, :4] = AMBER                                       # French looks into English
big[4:, 4:][np.tril_indices(4)] = GREEN                   # French looks back
row = big[both.index("est")]
allowed = [w for w, c in zip(both, row) if c]
print("'est' may use:", allowed, "=", len(allowed))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_grids([("blue: encoder. amber: cross. green: decoder", both, big)], size=4.6)

# %% [markdown]
# **Answer:** all four English words, and the French words so far. That is 7 words.
# The word "calme" is not written yet.
#
# | Family | Mask | Good at |
# |---|---|---|
# | **Encoder-only** | full | understanding a finished text |
# | **Decoder-only** | causal | writing, one word after another |
# | **Encoder-decoder** | both, plus cross-attention | reading one text and writing another |
#
# ## 2. Fill the gap
#
# **Why now:** a model that sees both sides cannot practice the next word. It needs another exercise.
#
# The exercise of BERT (2018) is to hide some words and guess them from the rest.
# Such a model is a **masked language model**.
#
# First we guess by counting. Here are 24 small sentences. They were written for this lesson.

# %%
# CORE: the 24 sentences. In the text a "/" or a new line ends each one.
CORPUS = """the river bank was flooded/the river bank was steep/the city bank was closed
the river bank was green/the old bank was closed/the river was cold
the river was high after the long storm/the boat was old/the storm was long
the field was flooded after the storm/the road was flooded after the long rain
the house was flooded after the big storm/after the long winter the river was high
after the long storm the road was closed/after the rain the field was green
the city was dark after the big storm/the old house was dark
the cellar was flooded after the rain/the long road was closed after the storm
the river bank was closed after the long storm/they slept after the long walk
she read after the long day/the shop was closed after the long night
the road was dry before the long summer""".replace("\n", "/").split("/")
print(len(CORPUS), "sentences. The first one:", CORPUS[0])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_corpus(CORPUS)

# %% [markdown]
# Now hide "river" in "the river bank was flooded after the long storm".
# To guess it, count which words stand after "the". Then also require "bank" on the right.
#
# **Decide first:** how much does the right neighbor help?

# %%
# CORE: guess a hidden word by counting. None means "this neighbor is hidden too".
def guess(left=None, right=None):
    counts = {}
    for s in CORPUS:
        w = ["^"] + s.split() + ["$"]                   # ^ is the start, $ the end
        for k in range(1, len(w) - 1):
            if left in (None, w[k - 1]) and right in (None, w[k + 1]):
                counts[w[k]] = counts.get(w[k], 0) + 1
    return counts

# %% [markdown]
# `left in (None, w[k - 1])` is true when the neighbor is hidden, or when it matches.

# %%
# CORE: "river", guessed from one side, from both sides, and with "bank" hidden too.
cases = [("left word only", guess(left="the")),
         ("both neighbors", guess(left="the", right="bank")),
         ("'bank' hidden too", guess(left="the", right=None))]
for name, c in cases:
    total = sum(c.values())
    print(f"{name:18s} river {c['river']} of {total:2d} = {c['river'] / total:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_guesses(cases)

# %% [markdown]
# **Answer:** a lot. "river" goes from 0.19 to 0.67.
# When "bank" is hidden too, it falls back to 0.19.
# That is one reason to hide only a small share of the words.
#
# **Decide first:** which hidden word can be guessed with certainty from its left neighbor alone?

# %%
# CORE: the words whose left neighbor leaves only one choice.
sentence = "the river bank was flooded after the long storm".split()
for i, word in enumerate(sentence[1:], start=1):
    c = guess(left=sentence[i - 1])
    if len(c) == 1:
        print(f"{word!r} after {sentence[i - 1]!r}: {c}")

# %% [markdown]
# **Answer:** "was", "after" and the second "the". Each count has only one word in it.
#
# ### What the model receives
#
# BERT picks about 15 % of the tokens. A **token** is one piece of text, here one word.
# Of the picked tokens, 80 % become `[MASK]`, 10 % become a random token and 10 % stay.
# So the model cannot relax when it sees no mask.
#
# **Loss** is one number that says how wrong the model is. Smaller is better.
# Only the picked places count in the loss.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
given = [("[MASK]", ROSE) if i == 1 else (w, GRAY) for i, w in enumerate(sentence)]
wanted = [("river", ROSE) if i == 1 else ("–", GRAY) for i, w in enumerate(sentence)]
draw_rows([("input", given), ("target", wanted)], "Only the hidden place has a target")

# %% [markdown]
# ### A toy language where the right side matters
#
# Our toy language has 5 words, written 0 to 4. A sentence is two groups `(left, middle, right)`.
# Left and right are random. The middle is their sum, then the remainder after dividing by 5.
#
# So the middle is certain with both neighbors. With only one neighbor it is pure chance.

# %%
# CORE: the toy language, and two sentences from it.
V, G = 5, 2
MASK = V                                               # one extra token: "hidden"

def sentences(n, gen=None):
    left, right = (torch.randint(0, V, (n, G), generator=gen) for _ in range(2))
    return torch.stack([left, (left + right) % V, right], dim=2).reshape(n, 3 * G)

examples = sentences(2); print(examples)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_toy(examples)

# %% [markdown]
# **Notice:** `%` gives the remainder. So 4 + 3 = 7 leaves 2.
#
# One model class serves both families. The only difference is the mask.

# %%
# CORE: a tiny transformer. causal=True adds the triangle mask.
class TinyTransformer(nn.Module):
    def __init__(self, causal, d=64, layers=1, T=3 * G):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V + 1, d), nn.Embedding(T, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out, self.causal = nn.Linear(d, V), causal

    def forward(self, x):
        T = x.shape[1]
        later = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        mask = later if self.causal else None
        h = self.tok(x) + self.pos(torch.arange(T))
        return self.out(self.blocks(h, mask=mask))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.tok, self.pos` | Turn each word and each position into 64 numbers. |
# | `TransformerEncoderLayer` | PyTorch's ready block: attention with 4 heads, then a small network. |
# | `self.out` | Gives a score to each of the 5 words. |
# | `later`, `mask` | `True` means "may not look". Only the causal model gets it. |
# | `h = self.tok(x) + ...` | Word numbers plus position numbers. |

# %%
# CORE: hide one word in each sentence. Target -100 means "not counted in the loss".
def mask_tokens(x):
    hide = torch.zeros_like(x, dtype=torch.bool)
    hide[torch.arange(len(x)), torch.randint(0, x.shape[1], (len(x),))] = True
    return x.masked_fill(hide, MASK), x.masked_fill(~hide, -100)

inp, tgt = mask_tokens(sentences(1))
print("input  :", inp[0].tolist()); print("targets:", tgt[0].tolist())

# %% [markdown]
# **Notice:** the input shows `5` where a word was hidden. Only that place has a real target.
# One word in six is close to BERT's share of 15 %.

# %%
# CORE: one training loop for both models.
def train(model, make, steps=500, lr=3e-3):
    opt, hist = torch.optim.AdamW(model.parameters(), lr=lr), []
    for s in range(steps):
        for g in opt.param_groups:              # warm up, then slow down
            g["lr"] = lr * min(1, (s + 1) / 50) * (0.1 + 0.9 * (1 - s / steps))
        x, y = make()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    return hist

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `AdamW` | The optimizer of week 11. It changes the weights. |
# | `g["lr"] = ...` | Small steps at first, larger ones, then small again. |
# | `make()` | Gives a fresh batch: inputs and targets. |
# | `cross_entropy(..., ignore_index=-100)` | Skips the places with target -100. |
# | `opt.zero_grad(); ... opt.step()` | Find the slopes and take one step. |

# %%
# CORE: train the masked model on hidden words. 128 sentences per step.
torch.manual_seed(0)
mlm, causal = TinyTransformer(causal=False), TinyTransformer(causal=True)
h1 = train(mlm, lambda: mask_tokens(sentences(128)))
print(f"masked model, mean loss of the last 20 steps: {np.mean(h1[-20:]):.3f}")

# %% [markdown]
# **Notice:** the loss is close to 0. The hidden word can almost always be found.
#
# The causal model gets another exercise: predict the next word.

# %%
# CORE: train the causal model on the next word.
def next_word_batch():
    x = sentences(128)
    return x[:, :-1], x[:, 1:]                 # input, and the words one step later

h2 = train(causal, next_word_batch)
print(f"causal model, mean loss of the last 20 steps: {np.mean(h2[-20:]):.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_losses(h1, h2)

# %% [markdown]
# **Notice:** the causal loss stays high. Some next words cannot be known from what came before.
#
# Now the test: 400 new sentences. We hide one word at a time.
# **Decide first:** which of the three words can the causal model get right?

# %%
# CORE: the test sentences, with their own seed.
test = sentences(400, torch.Generator().manual_seed(1))
print(test[:3])

# %% [markdown]
# **Notice:** the same rule as before. The models never trained on these rows.

# %%
# CORE: how often is the masked model right at one place in a group?
@torch.no_grad()
def mlm_accuracy(offset, hide_right=False):
    hits = []
    for i in range(offset, 3 * G, 3):              # the same place in each group
        x = test.clone(); x[:, i] = MASK
        if hide_right:
            x[:, i + 1:] = MASK                    # hide everything to the right too
        hits.append((mlm(x)[:, i].argmax(-1) == test[:, i]).float().mean().item())
    return np.mean(hits)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `offset` | 0 for the left word, 1 for the middle, 2 for the right. |
# | `x[:, i] = MASK` | Hides that word in every test sentence. |
# | `if hide_right` | Also hides every later word. |
# | `argmax(-1)` | Picks the word with the highest score. |
# | `.mean()` | The share of sentences where the guess is right. |

# %%
# CORE: the same question for the causal model.
@torch.no_grad()
def causal_accuracy(offset):
    pred = causal(test[:, :-1]).argmax(-1)     # output i is the guess for word i + 1
    places = [i for i in range(offset, 3 * G, 3) if i > 0]
    return np.mean([(pred[:, i - 1] == test[:, i]).float().mean().item()
                    for i in places])

# %% [markdown]
# `if i > 0` skips the very first word. Nothing comes before it.

# %%
# CORE: the table of accuracies.
rows = [[mlm_accuracy(o) for o in range(3)], [causal_accuracy(o) for o in range(3)]]
for name, r in zip(["masked model", "causal model"], rows):
    print(f"{name}:  left {r[0]:.2f}   middle {r[1]:.2f}   right {r[2]:.2f}")
print(f"masked model, middle word, right side hidden too: "
      f"{mlm_accuracy(1, hide_right=True):.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_accuracy([("masked model", rows[0], BLUE), ("causal model", rows[1], GREEN)])

# %% [markdown]
# **Answer:** only the right word. By then it has seen the left and the middle word.
#
# - The masked model finds any of the three words, because the other two decide it.
# - The causal model guesses the left and the middle word. What decides them comes later.
# - Without the right side, the masked model drops to chance on the middle word.
#   So it really was using both sides.
#
# This is why encoder-only models suit **understanding**: labels, names, search.
# They are small and fast. Writing is awkward for them, because there is no right side yet.
#
# ### A mistake: show the next word
#
# Section 1 gave the decoder a triangle mask. What if we forget it?
# The model then sees every word, and still has to predict the next one.
#
# **Decide first:** what will it learn?

# %%
# CORE: the mistake. No triangle, but the targets are the next words.
torch.manual_seed(0)
peek = TinyTransformer(causal=False)
_ = train(peek, next_word_batch)
with torch.no_grad():
    seen = peek(test[:, :-1])[:, 1].argmax(-1)        # word 3 is in the input
    unseen = peek(test[:, :2])[:, 1].argmax(-1)       # word 3 does not exist yet
for name, p in [("answer in view   ", seen), ("answer not there ", unseen)]:
    print(name, f"accuracy {(p == test[:, 2]).float().mean().item():.2f}")

# %% [markdown]
# **Answer:** to copy. With the answer in view it is right every time.
# While writing, the next word does not exist yet. Then it scores only 0.29.
# Pure chance is 0.2. The causal model scored 1.00 on this word.
#
# **The fix:** keep the triangle for next-word training, or hide words and guess them.
#
# ## 3. Text in, text out
#
# **Why now:** translation reads one text and writes another. So it needs both kinds of looking.
#
# T5 (2019) is an encoder-decoder. It treats every task as text in, text out.
# For example, the input is "translate English to German: …".
# For a label, the model writes the word "positive".
# So there is one model, one loss and one training loop.
#
# Its exercise is **span corruption**. A **span** is a few words in a row.
# Each span is cut out and replaced by a marker such as `<0>`.
#
# **Decide first:** we cut out "river bank" and also "long". What must the decoder write?

# %%
# CORE: cut two spans out of the page's sentence, by hand.
s = sentence
source = s[:1] + ["<0>"] + s[3:7] + ["<1>"] + s[8:]
target = ["<0>"] + s[1:3] + ["<1>"] + s[7:8] + ["<2>"]
print("encoder reads :", " ".join(source))
print("decoder writes:", " ".join(target))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
mark = lambda t: (t, ROSE if t[0] == "<" or t in ("river", "bank", "long") else GRAY)
draw_rows([("text", [mark(t) for t in sentence]), ("in", [mark(t) for t in source]),
           ("out", [mark(t) for t in target])], "Span corruption", width=10)

# %% [markdown]
# **Answer:** `<0> river bank <1> long <2>`. Each missing piece follows its marker.
# The last marker closes the list. The decoder does not write the whole sentence.
#
# ## 4. One that only writes
#
# **Why now:** one family only writes. It has become the usual choice, so we ask why.
#
# | Model and year | Largest size | How it was used |
# |---|---|---|
# | GPT, 2018 | 117 million weights | pretrained, then trained a little more for each task |
# | GPT-2, 2019 | 1.5 billion weights | tasks written as text to continue |
# | GPT-3, 2020 | 175 billion weights | a few solved examples inside the prompt |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sizes_gpt()

# %% [markdown]
# **Notice:** from GPT to GPT-3 the size grows about 1,500 times.
#
# Using solved examples in the prompt is called **in-context learning**.
# No weight changes. The examples act through attention. The results were uneven.
# These models continue text. They do not try to help.
#
# Why did decoder-only become the usual choice?
#
# - One stack and one objective.
# - Every token gives a prediction to learn from.
# - A task can be posed as a text to continue.
#
# It is not better at everything. A small encoder is often cheaper for labels or search.
#
# ## 5. New parts, same block
#
# **Why now:** the families stayed. The block inside them was changed part by part.
#
# | Part of the 2017 block | Now |
# |---|---|
# | layer norm after each part | RMSNorm before each part (**pre-norm**, week 20) |
# | ReLU feed-forward | SwiGLU |
# | positions added to the input | rotary positions inside attention |
# | biases in the layers | no biases |
# | own keys and values per head | grouped queries: heads share keys and values |
#
# ### RMSNorm
#
# Layer norm (week 11) subtracts the mean. Then it divides by the spread.
# **RMSNorm** skips the mean. It divides by the **root mean square**:
# square each number, take the mean, take the square root.
#
# **Decide first:** what is the root mean square of 1, 2, 3, 6?

# %%
# CORE: the root mean square by hand.
x = torch.tensor([1.0, 2.0, 3.0, 6.0])
mean_square = (x ** 2).mean()
rms_value = mean_square.sqrt()
print("squares    :", (x ** 2).tolist())
print(f"mean square: {mean_square.item():.1f}   root: {rms_value.item():.2f}")
print("result     :", (x / rms_value).numpy().round(2))

# %% [markdown]
# **Answer:** 3.54. The squares add to 50, and 50 / 4 = 12.5.
#
# As a formula, with $d$ numbers $x_i$, a tiny number $\epsilon$ and a learned gain $g$:
#
# $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \odot g$$
#
# $\epsilon$ prevents a division by 0. The sign $\odot$ means "multiply entry by entry".

# %%
# CORE: RMSNorm as a layer. The gain g has one number per place.
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gain, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * (x.pow(2).mean(-1, keepdim=True) + self.eps).rsqrt() * self.gain

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.gain` | The learned $g$. It starts at 1. |
# | `x.pow(2).mean(-1, ...)` | The mean square of the last direction. |
# | `.rsqrt()` | One divided by the square root. |

# %%
# CORE: RMSNorm and PyTorch's layer norm on the same four numbers.
rms, ln = RMSNorm(4), nn.LayerNorm(4)
print("RMSNorm  :", rms(x).detach().numpy().round(3))
print("LayerNorm:", ln(x).detach().numpy().round(3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_norms(x, [("layer norm", ln(x)), ("RMSNorm", rms(x))], "1, 2, 3, 6")

# %% [markdown]
# **Notice:** layer norm gives negative numbers, because it moves the mean to 0.
#
# **Decide first:** divide 2, 4, 6, 12 by their root mean square. What do you notice?

# %%
# CORE: twice the numbers, then ten times.
print("root mean square of 2, 4, 6, 12:", round((2 * x).pow(2).mean().sqrt().item(), 2))
print("times 2  :", rms(2 * x).detach().numpy().round(3))
print("times 10 :", rms(10 * x).detach().numpy().round(3))

# %% [markdown]
# **Answer:** the same result as for 1, 2, 3, 6. The root grows as much as the numbers, to 7.07.
# So RMSNorm removes the scale.
#
# **Decide first:** now we add 5 to each number. Which layer still gives the same result?

# %%
# CORE: add 5 to every number.
print("RMSNorm  :", rms(x + 5).detach().numpy().round(3))
print("LayerNorm:", ln(x + 5).detach().numpy().round(3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_norms(x + 5, [("layer norm", ln(x + 5)), ("RMSNorm", rms(x + 5))],
           "6, 7, 8, 11: five more than before")

# %% [markdown]
# **Answer:** only layer norm. It removes an added number. RMSNorm does not.
#
# If the mean is already 0, the two agree. Adding −3 makes the mean of our numbers 0.

# %%
# CORE: subtract the mean by hand, then compare.
c = x - x.mean()
print("numbers :", c.tolist())
print("RMSNorm :", rms(c).detach().numpy().round(2))
print("same as layer norm:", torch.allclose(rms(c), ln(c), atol=1e-4))

# %% [markdown]
# **Notice:** with mean 0, "divide by the spread" and "divide by the root mean square" are one thing.
#
# ### SwiGLU
#
# The 2017 feed-forward part is: widen, apply ReLU, narrow again.
# **SwiGLU** widens twice. One result passes through a smooth curve and acts as a **gate**.
#
# The curve is $\text{silu}(a) = a \cdot \sigma(a)$. Here $\sigma$ is the sigmoid of week 7.
#
# **Decide first:** one gate with input `a` and signal `b` = 2. What comes out at `a` = −4?

# %%
# CORE: one gate. The output is silu(a) times b.
a = torch.tensor([4.0, 0.0, -4.0])
b = 2.0
out = F.silu(a) * b
for ai, s, o in zip(a.tolist(), F.silu(a).tolist(), out.tolist()):
    print(f"a = {ai:2.0f}:  silu {s:5.2f}   output {o:5.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_gate(a, out)

# %% [markdown]
# **Answer:** −0.14. The gate is almost closed. At `a` = 4 it is open.
#
# For a whole layer, with three tables of weights $W_1, W_2, W_3$:
#
# $$\text{SwiGLU}(x) = W_3\left(\text{silu}(W_1 x) \odot W_2 x\right)$$
#
# Three tables of width $4d$ would cost 50 % more than two. Here $d$ is the width of the model.
# So the wider width is cut to $\frac{8}{3}d$. Then $3 \cdot d \cdot \frac{8}{3}d = 8d^2$, as before.

# %%
# CORE: the 2017 feed-forward part.
class ReluFFN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        return self.down(F.relu(self.up(x)))

# %% [markdown]
# `up` widens to `4 * d` numbers. `down` narrows back to `d`.

# %%
# CORE: the gated version. No biases.
class SwiGLU(nn.Module):
    def __init__(self, d, hidden=None):
        super().__init__()
        h = hidden or int(round(8 * d / 3))
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `h = ...` | The wider width, $\frac{8}{3}d$ if none is given. |
# | `w1` | Makes the gate inputs. |
# | `w2` | Makes the signals. |
# | `w3` | Narrows the gated signals back to `d`. |

# %%
# CORE: count the weights of both.
count = lambda m: sum(p.numel() for p in m.parameters())
for d in [96, 768]:
    print(f"d = {d}:  2017 {count(ReluFFN(d)):,}   SwiGLU {count(SwiGLU(d)):,}"
          f"   8 d^2 = {8 * d * d:,}")
print(f"d = 4096:  8/3 d = {8 * 4096 / 3:,.0f}, rounded up to {43 * 256:,}")

# %% [markdown]
# **Notice:** the two counts are almost equal. The 2017 part is a little larger, by its biases.
# Real models round the width up, to a multiple of a handy number such as 256.
#
# What does the gate add? One gate can multiply two inputs.
# ReLU pieces can only come close to a product.
# Our task: learn $y = x_1 \cdot x_2$. Here is one batch of it.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
pts = torch.rand(400, 2, generator=torch.Generator().manual_seed(2)) * 4 - 2
draw_product(pts, pts[:, 0] * pts[:, 1])

# %% [markdown]
# **Decide first:** two networks with the same number of weights. Which one has the smaller error?

# %%
# CORE: train a network on the product. The error is the mean squared gap.
def fit_product(net, steps=800):
    torch.manual_seed(0); opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        x = torch.rand(256, 2) * 4 - 2
        loss = F.mse_loss(net(x)[:, 0], x[:, 0] * x[:, 1])
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `torch.rand(256, 2) * 4 - 2` | 256 pairs, each number between −2 and 2. |
# | `mse_loss` | Squares the gaps to the true product and takes the mean. |
# | `opt.step()` | Changes the weights a little. |

# %%
# CORE: a small gated network. Two layers inside, then one that narrows.
class Gated(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.a, self.b = nn.Linear(2, h), nn.Linear(2, h)
        self.c = nn.Linear(h, 1)

    def forward(self, x):
        return self.c(F.silu(self.a(x)) * self.b(x))

# %% [markdown]
# `a` makes the gate inputs, `b` makes the signals, and `c` gives the one answer.

# %%
# CORE: a ReLU network and a gated network, 57 weights each.
torch.manual_seed(0)
plain, gated = nn.Sequential(nn.Linear(2, 14), nn.ReLU(), nn.Linear(14, 1)), Gated(8)
for name, net in [("ReLU ", plain), ("gated", gated)]:
    print(f"{name}: {count(net)} parameters, error {fit_product(net):.4f}")

# %% [markdown]
# **Answer:** the gated one. Its error is about four times smaller.
#
# This task was chosen to favor gating. On language the reported gain is modest.
# The reasons for it are not well understood.
#
# ### Rotary positions
#
# **Rotary positions** (week 19) turn pairs of numbers in each query and key.
# The angle grows with the position. No position table is added to the input.
#
# **Decide first:** which pair turns most from one position to the next?

# %%
# CORE: turn pairs (x[i], x[i + half]) by position times a speed.
def rope(x, base=10000.0):
    """x: (..., T, d_head)."""
    T, half = x.shape[-2], x.shape[-1] // 2
    angle = torch.arange(T)[:, None] * base ** (-torch.arange(half) / half)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * angle.cos() - b * angle.sin(),
                      a * angle.sin() + b * angle.cos()], dim=-1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `angle = ...` | Position times speed. The speeds fall from pair to pair. |
# | `a, b` | First and second number of every pair. |
# | `torch.cat([...])` | The turned pairs, put back together. |

# %%
# CORE: the same head of 8 numbers at positions 0 to 15.
one = torch.tensor([1.0, 1, 1, 1, 0, 0, 0, 0]).expand(16, 8)
turned = rope(one)
print("position 1, first numbers :", turned[1, :4].numpy().round(3))
print("position 1, second numbers:", turned[1, 4:].numpy().round(3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_turns(turned)

# %% [markdown]
# **Answer:** the first pair. It turns by 1 per step, the last one by only 0.001.
#
# A query and a key are compared by a **dot product** (week 3).
# **Decide first:** positions 5 and 3, or positions 12 and 10. Do the two scores differ?

# %%
# CORE: the score depends on the distance between two positions.
gen = torch.Generator().manual_seed(3)
q, k = (torch.randn(8, generator=gen).expand(16, 8) for _ in range(2))
q, k = rope(q), rope(k)
print(f"positions  5 and  3: {(q[5] @ k[3]).item():.4f}")
print(f"positions 12 and 10: {(q[12] @ k[10]).item():.4f}")

# %% [markdown]
# **Answer:** no. Both pairs of positions are 2 apart, so the score is the same.
#
# ### Grouped-query attention
#
# In standard attention each head has its own queries, keys and values.
# In **grouped-query attention** several query heads share one key head and one value head.
# With one group it is called **multi-query attention**.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_share(8, [8, 4, 1])

# %%
# CORE: grouped-query attention with rotary positions. One definition.
class GroupedQueryAttention(nn.Module):
    def __init__(self, d, heads, groups, use_rope=True):
        super().__init__()
        assert heads % groups == 0
        self.h, self.g, self.dh, self.use_rope = heads, groups, d // heads, use_rope
        self.q = nn.Linear(d, heads * self.dh, bias=False)
        self.k = nn.Linear(d, groups * self.dh, bias=False)    # fewer key heads
        self.v = nn.Linear(d, groups * self.dh, bias=False)    # fewer value heads
        self.o = nn.Linear(heads * self.dh, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, T, self.g, self.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.g, self.dh).transpose(1, 2)
        if self.use_rope:
            q, k = rope(q), rope(k)
        share = self.h // self.g                   # each group serves several heads
        k, v = k.repeat_interleave(share, 1), v.repeat_interleave(share, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.q`, `self.o` | Queries and output keep all their weights. |
# | `self.k`, `self.v` | Only one key and one value per group. |
# | `.view(...).transpose(1, 2)` | Splits the numbers into heads. |
# | `rope(q), rope(k)` | Positions go into queries and keys, not into values. |
# | `repeat_interleave` | Copies each group's key and value for its heads. |
# | `scaled_dot_product_attention` | Attention of week 18, with the causal mask. |
#
# **Decide first:** 8 heads share 2 groups. Does the output get smaller?

# %%
# CORE: the same input with 8, 4, 2 and 1 groups.
d, H = 64, 8
x = torch.randn(2, 10, d)
for g in [8, 4, 2, 1]:
    att = GroupedQueryAttention(d, H, g)
    print(f"{g} groups: output {tuple(att(x).shape)}   parameters {count(att):6,}"
          f"   key matrix {tuple(att.k.weight.shape)}")

# %% [markdown]
# **Answer:** no. The output keeps its shape. Only the key and value tables shrink.
#
# Is our code correct? With as many groups as heads, it is standard attention.
# Without rotary positions it must match PyTorch's own layer, with the same weights.

# %%
# CORE: compare with nn.MultiheadAttention.
gqa = GroupedQueryAttention(d, H, H, use_rope=False)
mha = nn.MultiheadAttention(d, H, bias=False, batch_first=True)
with torch.no_grad():
    mha.in_proj_weight.copy_(torch.cat([gqa.q.weight, gqa.k.weight, gqa.v.weight]))
    mha.out_proj.weight.copy_(gqa.o.weight)
later = torch.triu(torch.ones(10, 10, dtype=torch.bool), 1)
reference, _ = mha(x, x, x, attn_mask=later, need_weights=False)
print("same output:", torch.allclose(gqa(x), reference, atol=1e-5))

# %% [markdown]
# **Notice:** `True`. Grouped queries with groups equal to heads *is* multi-head attention.
#
# ### Two blocks, side by side
#
# Now we build the whole block twice.

# %%
# CORE: the 2017 block.
class Block2017(nn.Module):
    """Norm after each part, layer norm, full attention with biases, ReLU."""
    def __init__(self, d, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = ReluFFN(d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x):
        T = x.shape[1]; m = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        x = self.n1(x + self.attn(x, x, x, attn_mask=m, need_weights=False)[0])
        return self.n2(x + self.ffn(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.attn`, `self.ffn` | Attention, then the feed-forward part. |
# | `self.n1, self.n2` | Two layer norms. |
# | `m = ...` | The causal mask. |
# | `self.n1(x + ...)` | Add to the input, **then** normalize. |
# | `x + self.ffn(x)` | The second add, then the second norm. |

# %%
# CORE: a current block.
class BlockNow(nn.Module):
    """Norm before each part, RMSNorm, grouped queries, rotary, SwiGLU, no biases."""
    def __init__(self, d, heads, groups):
        super().__init__()
        self.attn = GroupedQueryAttention(d, heads, groups)
        self.ffn = SwiGLU(d)
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.attn` | Grouped-query attention, with rotary positions inside. |
# | `self.ffn` | SwiGLU. |
# | `self.n1, self.n2` | Two RMSNorm layers. |
# | `self.n1(x)` | Normalize first. Only the copy that enters the part is changed. |
# | `x + ...` | The input passes by unchanged and is added back. |

# %%
# CORE: count the parts at width 768 with 12 heads and 4 groups.
d, H = 768, 12
old, new = Block2017(d, H), BlockNow(d, H, 4)
parts = [("attention", count(old.attn), count(new.attn)),
         ("feed-forward", count(old.ffn), count(new.ffn)),
         ("norms", count(old.n1) + count(old.n2), count(new.n1) + count(new.n2)),
         ("block", count(old), count(new))]
for part, was, now in parts:
    print(f"{part:>13}: 2017 {was:>10,}   now {now:>10,}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_blocks(parts)

# %%
# CORE: the outside of both blocks.
x = torch.randn(1, 5, d)
print("both map", tuple(x.shape), "to", tuple(old(x).shape), "and", tuple(new(x).shape))

# %% [markdown]
# **Notice:** a list of vectors goes in, and a list of the same shape comes out.
# Everything you learned in week 20 still holds.
# The inside is leaner in attention. The feed-forward part keeps about the same size.
#
# ### The same count at width 4,096
#
# **Decide first:** 32 query heads now share 8 groups. Attention had 67.1 million weights.
# How many now?

# %%
# CORE: the weights of one block at width 4,096.
d, wide = 4096, 11008
print(f"norms     : {4 * d:,} then {2 * d:,}")
print(f"feed      : {8 * d * d:,} then {3 * d * wide:,}")
print(f"attention : {4 * d * d:,} then {2 * d * d + 2 * d * d // 4:,}")

# %% [markdown]
# **Answer:** 41.9 million. Queries and output keep $d^2$ each, 16.8 million.
# Keys and values keep a quarter each, 4.2 million.
#
# (The counts in this cell leave out the biases.)

# %%
# CORE: what each replacement changes, one at a time.
changes = {"norm before the part": 0,
           "RMSNorm": 2 * d - 4 * d,
           "SwiGLU": 3 * d * wide - 8 * d * d,
           "no biases": -(4 * d + 5 * d),
           "rotary positions": 0,
           "grouped queries": (2 * d * d + 2 * d * d // 4) - 4 * d * d}

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_changes(changes)

# %% [markdown]
# **Notice:** grouped queries change the count far more than all the other replacements.
# The 2017 position table had no trained weights, so rotary positions change nothing here.
#
# ## 6. Share the keys
#
# **Why now:** the parts so far help the model learn. This one makes it cheaper to use.
#
# While writing, a model keeps the keys and values of all earlier tokens.
# That is the **KV cache** of week 22.
#
# $$\text{bytes} = 2 \times \text{layers} \times \text{groups} \times d_{\text{head}} \times \text{tokens} \times \text{bytes per number}$$
#
# The first 2 is for keys and values. $d_{\text{head}}$ is the number of values in one head.
#
# **Decide first:** 32 layers, 32 heads of size 128, 2 bytes per number. How much for one token?

# %%
# CORE: the size of the cache in GB (billion bytes).
def kv_cache_gb(layers, groups, d_head, tokens, bytes_per=2):
    return 2 * layers * groups * d_head * tokens * bytes_per / 1e9

for g in [32, 8]:
    print(f"{g:2d} groups, one token: {kv_cache_gb(32, g, 128, 1) * 1000:.2f} MB")

# %% [markdown]
# **Answer:** 0.52 MB with every head on its own. With 8 groups it is 0.13 MB.
# (An **MB** is one million bytes.)

# %%
# CORE: longer conversations.
for g in [32, 8, 1]:
    print(f"{g:2d} groups: " + "   ".join(
        f"{t:7,} tokens {kv_cache_gb(32, g, 128, t):6.2f} GB"
        for t in [4096, 32768, 131072]))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_cache({g: kv_cache_gb(32, g, 128, 32768) for g in [32, 8, 1]})

# %% [markdown]
# **Notice:** one long conversation with 32 groups needs more memory than a 7 billion model.
# Grouped queries make the cache 4 times smaller.
# One group makes it 32 times smaller, but quality drops more.
#
# A server holds many conversations at once.
# **Decide first:** 80 GB hold 14 GB of weights and 15 conversations of 32,768 tokens.
# What is the largest number of groups?

# %%
# CORE: which number of groups fits?
for g in [32, 16, 8, 4]:
    total_gb = 14 + 15 * kv_cache_gb(32, g, 128, 32768)
    print(f"{g:2d} groups: {total_gb:6.1f} GB   fits in 80 GB: {total_gb <= 80}")

# %% [markdown]
# **Answer:** 8 groups. Then the server needs 78.4 GB.
#
# ## 7. Not every weight for every token
#
# **Why now:** every token still goes through every weight. Must it?
#
# A **mixture of experts** replaces one feed-forward part by several of them, the **experts**.
#
# 1. A small **router** gives each expert a score for this token.
# 2. The best `k` experts run.
# 3. Their outputs are mixed, with weights from the scores.
#
# Here are scores for 12 tokens and 6 experts, the same as on the lesson page.
# `page_scores` makes them: one row for each token, one column for each expert.

# %%
# CORE: the scores of the router.
tokens = "if x is None : return the old value and stop here".split()
S = page_scores(tokens)                          # table: 12 tokens by 6 experts
print(S.shape, " scores of 'return':", S[5].round(1))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_score_table(tokens, S)

# %% [markdown]
# **Softmax** (week 5) turns the scores into shares that add to 1.
#
# **Decide first:** "return" keeps its two best experts. Which two weights do they get?

# %%
# CORE: route one token with k = 2.
p = torch.softmax(torch.tensor(S[5]), 0)
top_p, top_i = p.topk(2)
print("probabilities:", p.numpy().round(2))
print("experts chosen:", (top_i + 1).tolist(),
      "  weights:", (top_p / top_p.sum()).numpy().round(2))

# %% [markdown]
# **Answer:** 0.63 for expert 1 and 0.37 for expert 3. The two shares are rescaled to add to 1.

# %%
# CORE: how many tokens does each expert get?
def loads(S, k, offsets=0.0):
    chosen = np.argsort(-(S + offsets), axis=1)[:, :k]
    return np.bincount(chosen.ravel(), minlength=S.shape[1])

print("tokens per expert:", loads(S, 2), "  even share:", 12 * 2 // 6)

# %% [markdown]
# `np.argsort` puts the experts in order, best first. `bincount` counts how often each one is chosen.
#
# All GPUs wait for the busiest expert.
# **Decide first:** how much longer is the wait than with an even load?

# %% [markdown]
# **Answer:** more than twice as long, 9 tokens against 4.
#
# One cure is an **offset**: a number added to each expert's score.
# Too busy an expert gets a lower offset. An idle one gets a higher offset.

# %%
# CORE: move the offsets step by step until the load is even.
offsets = np.zeros(6)
for step in range(400):
    load = loads(S, 2, offsets)
    if load.max() - load.min() <= 1:
        break
    offsets -= 0.06 * (load - 4) / 4
print("steps:", step, "  load:", load, "\noffsets:", offsets.round(2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_loads([("no balancing", loads(S, 2)), ("with offsets", load)])

# %% [markdown]
# **Notice:** small offsets make every expert do the same work.
#
# With `k` = 6 every expert runs, so the load is even without help. But then nothing is saved.
#
# Here is the layer in PyTorch.

# %%
# CORE: a mixture of experts. One definition.
class MoE(nn.Module):
    def __init__(self, d, n_experts=4, k=2):
        super().__init__()
        self.k, self.router = k, nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d) for _ in range(n_experts)])

    def forward(self, x):                                   # x: (tokens, d)
        probs = torch.softmax(self.router(x), dim=-1)       # (tokens, experts)
        top_p, top_i = probs.topk(self.k, dim=-1)
        top_p = top_p / top_p.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            token, slot = torch.where(top_i == e)           # who chose this expert?
            if len(token):
                out[token] += top_p[token, slot, None] * expert(x[token])
        load = torch.bincount(top_i.flatten(), minlength=len(self.experts))
        return out, probs, load.float() / top_i.numel()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.router` | One score per expert. |
# | `self.experts` | Several SwiGLU parts, each with its own weights. |
# | `probs.topk(self.k)` | The best `k` experts of each token. |
# | `top_p / top_p.sum(...)` | Their weights add to 1. |
# | `torch.where(top_i == e)` | The tokens that chose expert `e`. |
# | `out[token] += ...` | Adds the expert's output, times its weight. |
# | `load` | The share of the work of each expert. |
#
# **Decide first:** 4 experts, 2 for each token. What share of the expert weights works on one token?

# %%
# CORE: weights held, and weights used for one token.
torch.manual_seed(0)
moe = MoE(32, n_experts=4, k=2)
out, probs, load = moe(torch.randn(1000, 32))
print("output:", tuple(out.shape), "  share of the work:", load.numpy().round(2))
one_expert = count(moe.experts[0])
active = 2 * one_expert + count(moe.router)
print(f"held: {count(moe):,}   used for each token: {active:,}")

# %% [markdown]
# **Answer:** half. These are called the **total** and the **active** weights.
#
# All experts must be loaded into memory, because any token may need any of them.
# For example, 60 billion weights with 15 billion active still need 120 GB in 16-bit.
# What falls is the arithmetic.
#
# ### Balance the load
#
# Left alone, a router plays favorites. An early favorite is chosen more, so it learns more.
# Then it stays the favorite.
#
# Our data has four hidden kinds of tokens. Each kind needs its own rule.

# %%
# CORE: four kinds of tokens, each with its own target rule.
torch.manual_seed(5)
centers, maps = torch.randn(4, 16) * 2, torch.randn(4, 16, 16) / 4

def moe_batch(n=256):
    kind = torch.randint(0, 4, (n,))
    x = centers[kind] + 0.5 * torch.randn(n, 16)
    return x, torch.tanh(torch.einsum("nij,nj->ni", maps[kind], x)), kind

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `centers` | One middle point for each kind. |
# | `maps` | One table of weights for each kind, the rule to learn. |
# | `x = ...` | A point near the middle of its kind. |
# | `einsum(...)` | Applies each token's own table to it. `tanh` keeps the result between −1 and 1. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
x4, _, kind4 = moe_batch(400)
draw_kinds(x4, kind4)

# %% [markdown]
# **Notice:** the four kinds form four groups. A good router could send each to its own expert.
#
# We add a small **penalty** for uneven use: $E \sum_e \bar p_e^2$.
# Here $E$ is the number of experts. $\bar p_e$ is the average probability of expert $e$ in a batch.
# The penalty is smallest, exactly 1, when all four are used equally.
#
# Expert 1 starts with a small advantage.
# **Decide first:** without the penalty, what share of the tokens does it get at the end?

# %%
# CORE: train a router with 4 experts, k = 1. Return shares, error and routing.
def train_moe(balance, seed=0, steps=300):
    torch.manual_seed(seed); m = MoE(16, 4, k=1)
    with torch.no_grad():
        m.router.weight[0] += 0.6 * centers.mean(0)        # expert 1 starts ahead
    opt, shares = torch.optim.Adam(m.parameters(), lr=3e-3), []
    for _ in range(steps):
        x, y, _ = moe_batch(); out, probs, load = m(x)
        out = out * probs.max(-1, keepdim=True).values     # lets the router learn
        loss = F.mse_loss(out, y) + balance * 4 * (probs.mean(0) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step(); shares.append(load.numpy())
    with torch.no_grad():
        x, y, kind = moe_batch(4000); out, probs, _ = m(x)
        table = torch.zeros(4, 4, dtype=torch.long)
        ones = torch.ones(4000, dtype=torch.long)
        table.index_put_((kind, probs.argmax(-1)), ones, accumulate=True)
        error = F.mse_loss(out * probs.max(-1, keepdim=True).values, y).item()
    return np.array(shares), error, table.numpy()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `m.router.weight[0] += ...` | Gives expert 1 a head start. Its index in the code is 0. |
# | `out * probs.max(...)` | With `k` = 1 the weight is always 1. This lets the router learn. |
# | `loss = ...` | The error, plus the penalty times `balance`. |
# | `shares.append(...)` | Records the share of each expert at every step. |
# | `table` | For 4,000 new tokens: which kind went to which expert. |

# %%
# CORE: train twice, without and with the penalty.
shares0, err0, table0 = train_moe(0.0)
shares1, err1, table1 = train_moe(0.1)
for name, sh, err in [("penalty 0.0", shares0, err0), ("penalty 0.1", shares1, err1)]:
    print(f"{name}: error {err:.3f}   final shares {sh[-50:].mean(0).round(2)}")

# %% [markdown]
# **Answer:** all of them. Final shares are averages over the last 50 steps.
#
# The next cell prints the share of each expert every 50 steps.

# %%
# CORE: the shares at steps 1, 50, 100 and so on.
for name, sh in [("penalty 0.0", shares0), ("penalty 0.1", shares1)]:
    print(name)
    for step in [1, 50, 100, 150, 200, 250, 300]:
        print(f"  step {step:3d}:", sh[step - 1].round(2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_shares([("no penalty", shares0), ("penalty 0.1", shares1)])

# %% [markdown]
# **Notice:** expert 1 has every token at step 1.
# Without the penalty it never loses them.
# With the penalty the other experts join after a while.
#
# Now see where each kind of token goes at the end.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_routing([("no penalty", table0), ("penalty 0.1", table1)])

# %% [markdown]
# **Notice:** without the penalty all four kinds go to expert 1.
# Three quarters of the expert weights are then never used and never trained.
# The error is higher.
#
# With the penalty the shares are still not equal.
# Kinds A and B share one expert. Kind D is split between two experts.
# The penalty evens out the **average probabilities**. Routing takes the single best expert.
# So equal averages do not give equal counts.
#
# Real systems also watch the counts, set a limit per expert, or move offsets.
# The experts usually do not become specialists for human topics.
#
# ## 8. Read a settings file
#
# **Why now:** now you know what each line of a settings file means.
#
# This file is invented, in the usual style. It has nine lines.

# %%
# CORE: the settings file of the page.
config = {"vocab_size": 32000, "hidden_size": 4096,
          "num_hidden_layers": 32, "num_attention_heads": 32,
          "num_key_value_heads": 8, "intermediate_size": 11008,
          "max_position_embeddings": 32768, "rope_theta": 10000.0,
          "tie_word_embeddings": False}
config["rms_norm_eps"] = 1e-5        # a tenth line that many files also have

# %% [markdown]
# | Line | What it means |
# |---|---|
# | `vocab_size` | The number of different tokens. |
# | `hidden_size` | The width `d` of the model. |
# | `num_hidden_layers` | The number of blocks. |
# | `num_attention_heads` | The query heads. Each has size 4096 / 32 = 128. |
# | `num_key_value_heads` | The groups that hold keys and values. |
# | `intermediate_size` | The wider width inside SwiGLU. |
# | `max_position_embeddings` | The longest text the model was prepared for. |
# | `rope_theta` | The base of the rotary speeds. |
# | `tie_word_embeddings` | `False`: the output has its own table. |
# | `rms_norm_eps` | The $\epsilon$ of RMSNorm. |
#
# **Decide first:** how many weights, in billions?

# %%
# CORE: count the weights and the cache from the file. One definition.
def describe(c):
    d, L = c["hidden_size"], c["num_hidden_layers"]
    H, G = c["num_attention_heads"], c["num_key_value_heads"]
    h, dh = c["intermediate_size"], d // H
    attn = d * H * dh + 2 * d * G * dh + H * dh * d
    ffn, norms, emb = 3 * d * h, 2 * d, c["vocab_size"] * d
    tables = 1 if c["tie_word_embeddings"] else 2
    total = L * (attn + ffn + norms) + d + emb * tables
    cache = kv_cache_gb(L, G, dh, c["max_position_embeddings"])
    print(f"head size {dh}, query heads per group: {H // G}, width {h / d:.2f} d")
    print(f"per block: attention {attn:,}   feed-forward {ffn:,}")
    print(f"total {total:,} parameters, {2 * total / 1e9:.1f} GB in 16-bit")
    longest = c["max_position_embeddings"]
    print(f"KV cache at the full {longest:,} tokens: {cache:.1f} GB")
    return total

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `dh = d // H` | The head size. |
# | `attn` | Queries, then keys and values, then the output. |
# | `ffn` | The three tables of SwiGLU. |
# | `norms` | Two RMSNorm gains. |
# | `emb * tables` | The input table of tokens, and the output table. |
# | `cache` | The formula of section 6, at the longest text. |
# | `+ d` | One last RMSNorm after all blocks. |

# %%
# CORE: read the file.
total = describe(config)

# %% [markdown]
# **Answer:** 5.93 billion. Two bytes each make 11.9 GB.
#
# **Decide first:** `num_key_value_heads` goes from 8 to 32. What grows the most?
# The weights, or the cache?

# %%
# CORE: the same file with 32 groups.
bigger = describe(dict(config, num_key_value_heads=32))

# %% [markdown]
# **Answer:** the cache. It grows 4 times, from 4.3 to 17.2 GB.
# The weights grow only from 5.93 to 6.74 billion.
#
# **Decide first:** how many full conversations fit next to the weights on an 80 GB GPU?
# In the table, "8 in use" means 8 conversations at the same time.

# %%
# CORE: weights plus one cache per conversation.
weights_gb = 2 * total / 1e9
one_gb = kv_cache_gb(32, 8, 128, config["max_position_embeddings"])
gpu = [(f"{n:2d} in use", weights_gb, n * one_gb) for n in [1, 8, 15, 16]]
for name, w, c in gpu:
    print(f"{name}: {w:.1f} + {c:4.1f} = {w + c:.1f} GB   fits: {w + c <= 80}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_gpu(gpu)

# %% [markdown]
# **Answer:** 15. The 16th does not fit.
#
# ## On your own machine
#
# With the `transformers` library and a connection, you can read a real settings file.
# You can also ask a real masked model to fill a gap. This block is not run here.
#
# ```python
# from transformers import AutoConfig, pipeline
#
# c = AutoConfig.from_pretrained("path-or-name-of-a-decoder-model")
# print(c)      # look for the same lines as in our file
#
# fill = pipeline("fill-mask", model="bert-base-uncased")
# for guess in fill("The river [MASK] was flooded after the storm."):
#     print(round(guess["score"], 3), guess["token_str"])
# ```
#
# ## Recap
#
# | Idea | Formula or number |
# |---|---|
# | Three families | full mask, causal mask, or both with cross-attention |
# | RMSNorm | divide by the root mean square, no mean removed |
# | SwiGLU | a gate, three tables of width $\frac{8}{3}d$ |
# | KV cache | $2 \times$ layers $\times$ groups $\times d_{\text{head}} \times$ tokens $\times$ bytes |
# | Mixture of experts | many weights held, few used for each token |
#
# - A masked model sees both sides of a gap. A causal model sees one side and can write.
# - The outside of the block did not change. The parts inside did.
# - Shared keys and values shrink the cache in proportion.
# - A router must be kept balanced.
#
# Next: open the practice notebook and write these pieces yourself.
