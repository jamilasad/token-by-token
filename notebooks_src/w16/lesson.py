# %% [markdown]
# # Week 16 · Recurrent networks and the road to attention
#
# A network can read a text one word at a time and keep a memory.
# This week you build that memory, watch it leak, and repair it twice.
#
# The second repair is **attention**. It leads to the Transformer.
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
# | Blue | what goes in at a step: a letter, a word; in attention, the state that asks |
# | Green | a state the network hands on: the hidden state, the context vector |
# | Teal | the cell state of an LSTM |
# | Orange | a number from 0 to 1 that says "how much": a gate, an attention weight |
# | Violet | a score of attention, before softmax |
# | Red | the gradient on its way back, and a mistake |

# %% [markdown]
# **The stops of this week**
#
# 1. A memory that travels along the text.
# 2. Why the memory leaks.
# 3. Gates that protect it.
# 4. From one sequence to another.
# 5. Look back: the first attention.
# 6. What was still wrong.
#
# **Ideas you need from earlier weeks**
#
# - **Context window (week 15):** the model sees only the last few tokens.
# - **Tanh (week 9):** squeezes any number into the range from −1 to 1.
# - **Chain rule (week 4):** the slopes along a path are multiplied.
# - **Residual connection (week 11):** add the input to the output, so a signal passes through.
# - **Softmax (week 5):** turns any numbers into positive parts that add up to 1.
#
# The models here are tiny, so each training run takes seconds.

# %%
# CORE: load the libraries and fix the random seed.
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# **Notice:** the seed makes the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. It teaches nothing about the networks.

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
        text = text[1:] if float(text) == 0 else "\u2212" + text[1:]
    return text


def _box(ax, x, y, text, color="black", w=0.8, h=0.6, size=10.5):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec=color,
                               lw=1.8, zorder=3))
    ax.text(x, y, text, ha="center", va="center", color=color, fontsize=size, zorder=4)


def _arrow(ax, a, b, color="black", lw=1.5):
    ax.annotate("", xy=b, xytext=a, zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))


def _blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    return ax


def draw_unrolled(letters):
    n = len(letters)
    ax = _blank((8.5, 2.9), (-0.9, n - 0.4), (-0.6, 2.6))
    ax.set_title("One step for each letter, the same weights at every step")
    for i, c in enumerate(letters):
        _box(ax, i, 0, c, BLUE, w=0.5)
        _box(ax, i, 1.3, "RNN", w=0.62)
        _arrow(ax, (i, 0.32), (i, 0.98), BLUE)
        _arrow(ax, (i - 0.68, 1.3), (i - 0.33, 1.3), GREEN, 2)
        ax.text(i, 2.0, f"state {i + 1}", ha="center", color=GREEN)
    ax.text(-0.75, 1.55, "zeros", ha="center", color=GREEN, fontsize=9)
    plt.show()


def draw_vectors(rows, names, title):
    rows = rows.tolist()
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(rows) + 1.0))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            ax.add_patch(plt.Rectangle((j, i), 0.95, 0.92, color=BLUE,
                                       alpha=0.05 + 0.3 * min(abs(v) / 2.5, 1)))
            ax.text(j + 0.47, i + 0.46, _n(v), ha="center", va="center")
    ax.set_xlim(0, len(rows[0])); ax.set_ylim(len(rows), 0)
    ax.set_yticks([i + 0.46 for i in range(len(rows))]); ax.set_yticklabels(names)
    ax.set_xticks([]); ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, color=BLUE)
    plt.show()


def draw_distances(names, gap, title):
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    gap = gap.tolist()
    ax.bar(range(len(gap)), gap, color=GREEN, width=0.6)
    for i, v in enumerate(gap):
        ax.text(i, v + 0.02 * max(gap), _n(v), ha="center", fontsize=9, color=GREEN)
    ax.set_xticks(range(len(gap))); ax.set_xticklabels(names)
    ax.set_ylim(0, max(gap) * 1.2); ax.set_ylabel("distance between the two states")
    ax.set_title(title); plt.show()


def draw_factors(factors, steps=50):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for w, style in zip(factors, ["-", "--", ":"]):
        ys = [w ** t for t in range(steps + 1)]
        ax.plot(ys, color=RED, ls=style, lw=2, label=f"factor {w}")
    ax.set_yscale("log"); ax.legend()
    ax.set_xlabel("steps back in time"); ax.set_ylabel("size of the signal", color=RED)
    ax.set_title("Multiplied once for every step (each line up is 10 times)")
    plt.show()


def draw_gradients(curves):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (title, rows) in zip(axes, curves.items()):
        for (scale, ys), style in zip(rows.items(), [":", "-", "--"]):
            ax.plot(ys, color=RED, ls=style, lw=1.8, label=f"scale {scale}")
        ax.set_yscale("log"); ax.set_xlabel("steps back in time")
        ax.set_title(title); ax.legend()
    axes[0].set_ylabel("size of the gradient", color=RED)
    plt.tight_layout(); plt.show()


def draw_clip(before, after):
    fig, ax = plt.subplots(figsize=(6.6, 1.9))
    ax.barh([0, 1], [before, after], color=RED, height=0.6)
    for i, v in enumerate([before, after]):
        ax.text(v + 0.6, i, _n(v, 1), va="center", color=RED)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["before", "after"]); ax.invert_yaxis()
    ax.set_xlim(0, before * 1.15); ax.set_title("Length of the gradient")
    plt.show()


def draw_memory_cell():
    ax = _blank((8.5, 3.1), (-0.5, 8.5), (-0.5, 3.2))
    ax.set_title("One LSTM step: the cell state is copied, gates say how much")
    _arrow(ax, (0.2, 2.3), (7.8, 2.3), TEAL, 3.5)
    ax.text(0.1, 2.6, "old cell state", color=TEAL)
    ax.text(7.9, 2.6, "new cell state", color=TEAL, ha="right")
    for x, name in [(2.0, "forget\ngate"), (4.0, "input\ngate"), (6.0, "output\ngate")]:
        _box(ax, x, 1.2, name, ORANGE, w=1.1, h=0.8, size=9.5)
    _arrow(ax, (2.0, 1.65), (2.0, 2.2), ORANGE)
    _arrow(ax, (4.0, 1.65), (4.0, 2.2), ORANGE)
    _arrow(ax, (6.7, 2.2), (6.7, 1.3), TEAL)
    _arrow(ax, (6.6, 1.2), (7.8, 1.2), GREEN, 2)
    ax.text(7.9, 0.85, "hidden state", color=GREEN, ha="right")
    _box(ax, 4.0, 0, "input and old hidden state", BLUE, w=3.2, h=0.5, size=9.5)
    for x in (2.0, 4.0, 6.0):
        _arrow(ax, (4.0 + (x - 4.0) * 0.5, 0.27), (x, 0.78), BLUE, 1)
    plt.show()


def draw_offered(values):
    fig, ax = plt.subplots(figsize=(8, 2.5))
    steps = range(1, len(values) + 1)
    ax.bar(steps, values, color=BLUE, width=0.6)
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(list(steps))
    ax.text(3, values[2] + 0.07, "0.9 matters", ha="center", color=BLUE)
    ax.set_ylim(-0.9, 1.25); ax.set_xlabel("step")
    ax.set_title("Fourteen values arrive, one at a time", color=BLUE); plt.show()


def draw_cells(runs):
    fig, axes = plt.subplots(len(runs), 1, figsize=(8, 1.45 * len(runs)),
                             sharex=True, sharey=True)
    for ax, (name, trace) in zip(axes, runs.items()):
        ax.bar(range(1, len(trace) + 1), trace, color=TEAL, width=0.6)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{name}:  ends at {_n(trace[-1])}", fontsize=10, loc="left")
        ax.set_ylim(-1.3, 1.3)
    axes[-1].set_xlabel("step"); axes[-1].set_xticks(range(1, 15))
    fig.suptitle("What the cell stores after each step", color=TEAL, fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_shown(trace):
    fig, ax = plt.subplots(figsize=(8, 2.3))
    ax.bar(range(1, len(trace) + 1), trace, color=GREEN, width=0.6)
    ax.axhline(0, color="black", lw=0.8); ax.set_xticks(range(1, 15))
    ax.set_ylim(-0.2, 1.0); ax.set_xlabel("step")
    ax.set_title("What it shows: tanh of the stored value", color=GREEN)
    ax.text(14, trace[-1] + 0.07, _n(trace[-1]), ha="center", color=GREEN)
    plt.show()


def draw_memory_task(row):
    ax = _blank((8.5, 1.7), (-0.6, len(row) + 1.2), (-0.7, 0.9))
    ax.set_title("Remember the first symbol. The rest is noise.")
    for i, s in enumerate(row):
        text = "ABCD"[s] if s < 4 else str(s)
        _box(ax, i, 0, text, BLUE if i == 0 else GRAY, w=0.8, h=0.7)
    _arrow(ax, (len(row) - 0.55, 0), (len(row) + 0.1, 0))
    ax.text(len(row) + 0.6, 0, "?", ha="center", va="center", fontsize=15,
            fontweight="bold")
    plt.show()


def draw_memory_result(lengths, result):
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for (name, acc), style, mark in zip(result.items(), ["--", "-"], ["o", "s"]):
        ax.plot(lengths, acc, marker=mark, ls=style, color="black", label=name)
    ax.axhline(0.25, color=GRAY, ls=":", label="guessing")
    ax.set_xticks(lengths); ax.set_ylim(0, 1.1)
    ax.set_xlabel("sequence length"); ax.set_ylabel("share of right answers")
    ax.legend(loc="center left"); ax.set_title("Same training, two networks")
    plt.show()


def draw_reverse_example(digits):
    n = len(digits)
    ax = _blank((8, 2.6), (-2.0, n - 0.3), (-0.6, 2.0))
    ax.set_title("The task: write the input in reverse order")
    for i, d in enumerate(digits):
        _box(ax, i, 1.3, str(d), BLUE)
        _box(ax, i, 0, str(digits[n - 1 - i]))
    ax.text(-0.7, 1.3, "input", ha="right", va="center", color=BLUE)
    ax.text(-0.7, 0, "output", ha="right", va="center")
    plt.show()


def draw_seq2seq():
    ax = _blank((10, 3.0), (-0.6, 11.3), (-1.3, 1.7))
    ax.set_title("An encoder reads, one vector goes over, a decoder writes")
    for i in range(5):
        _box(ax, i, 0, "enc", GREEN, w=0.65)
        _arrow(ax, (i, -0.75), (i, -0.33), BLUE)
        ax.text(i, -1.0, f"in {i + 1}", ha="center", color=BLUE)
        if i < 4:
            _arrow(ax, (i + 0.33, 0), (i + 0.67, 0), GREEN)
    _arrow(ax, (4.35, 0), (6.6, 0), GREEN, 3.5)
    ax.text(5.5, 0.18, "one vector", ha="center", color=GREEN, fontweight="bold")
    for k in range(4):
        x = 7 + 1.25 * k
        _box(ax, x, 0, "dec", GREEN, w=0.65)
        _arrow(ax, (x, 0.32), (x, 0.82))
        ax.text(x, 0.95, f"out {k + 1}", ha="center")
        if k < 3:
            _arrow(ax, (x + 0.34, 0), (x + 0.92, 0), GREEN)
            ax.annotate("", xy=(x + 1.0, -0.33), xytext=(x + 0.25, 0.9), zorder=1,
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1,
                                        connectionstyle="arc3,rad=0.15"))
    ax.text(8.9, -0.95, "each output is fed back in", ha="center", color=BLUE)
    plt.show()


def draw_bottleneck():
    ax = _blank((9, 3.0), (-0.3, 10.3), (-0.3, 3.0))
    ax.set_title("Short or long, everything must fit in one box")
    for y, n, name in [(2.1, 5, "5 words"), (0.5, 50, "50 words")]:
        for i in range(n):
            x = 5.6 * i / n
            ax.add_patch(plt.Rectangle((x, y - 0.25), 5.6 / n * 0.8, 0.5, color=BLUE))
        ax.text(2.8, y + 0.42, name, ha="center", color=BLUE)
        _arrow(ax, (5.8, y), (7.4, 1.3), GREEN, 2)
    _box(ax, 8.6, 1.3, "512 numbers", GREEN, w=2.2, h=0.9)
    plt.show()


def draw_losses(curves, title):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    styles = {"one fixed vector": GRAY, "with attention": "black"}
    for name, ys in curves.items():
        ax.plot(ys, color=styles[name], lw=1, label=name)
    ax.axhline(math.log(16), color=GRAY, ls=":", label="guessing")
    ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.set_title(title)
    ax.legend(); plt.show()


def draw_accuracy(ns, acc):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    styles = {"one fixed vector": (GRAY, "o", "--"), "with attention": ("black", "s", "-")}
    for name, row in acc.items():
        c, mark, ls = styles[name]
        ax.plot(ns, row, color=c, marker=mark, ls=ls, label=name)
    ax.set_xticks(ns); ax.set_ylim(0, 1.08); ax.legend(loc="lower left")
    ax.set_xlabel("input length"); ax.set_ylabel("share of symbols that are right")
    ax.set_title("Longer inputs are harder"); plt.show()


def draw_states(H, words):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for (x, y), w in zip(H.tolist(), words):
        ax.scatter(x, y, s=60, color=GREEN, zorder=3)
        ax.annotate(f"{w}  ({x:g}, {y:g})", (x, y), textcoords="offset points",
                    xytext=(8, 6), color=GREEN)
    ax.axhline(0, color=GRAY, lw=0.7); ax.axvline(0, color=GRAY, lw=0.7)
    ax.set_xlim(-1.4, 1.9); ax.set_ylim(-0.4, 1.4); ax.set_aspect("equal")
    ax.set_title("Three encoder states, one for each word", color=GREEN)
    plt.show()


def draw_context(H, words, weights, context):
    fig, (ax, side) = plt.subplots(1, 2, figsize=(10, 3.9),
                                   gridspec_kw={"width_ratios": [1.4, 1]})
    for (x, y), w, a in zip(H.tolist(), words, weights.tolist()):
        ax.plot([context[0].item(), x], [context[1].item(), y], color=ORANGE,
                lw=1 + 10 * a, alpha=0.7, zorder=2)
        ax.scatter(x, y, s=60, color=GREEN, zorder=3)
        ax.annotate(w, (x, y), textcoords="offset points", xytext=(8, 6), color=GREEN)
    cx, cy = context.tolist()
    ax.scatter(cx, cy, s=150, color=GREEN, ec="black", zorder=4)
    ax.text(0.02, 0.97, f"context vector ({cx:.2f}, {cy:.2f})", transform=ax.transAxes,
            va="top", color=GREEN, fontweight="bold")
    ax.set_xlim(-1.4, 1.5); ax.set_ylim(-0.4, 1.5); ax.set_aspect("equal")
    ax.set_title("The weighted average")
    side.barh(words, weights.tolist(), color=ORANGE, height=0.6)
    for i, a in enumerate(weights.tolist()):
        side.text(a + 0.02, i, f"{a:.3f}", va="center", color=ORANGE)
    side.invert_yaxis(); side.set_xlim(0, 0.9)
    side.set_title("attention weights", color=ORANGE)
    plt.tight_layout(); plt.show()


def draw_alignment(x, before, after, written):
    ramp = plt.matplotlib.colors.LinearSegmentedColormap
    cmap = ramp.from_list("a", ["white", ORANGE])
    n = len(x)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    for ax, w, title in [(axes[0], before, "before training"),
                         (axes[1], after, "after training")]:
        ax.imshow(w.tolist(), cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(n)); ax.set_xticklabels(x, color=BLUE)
        ax.set_yticks(range(n)); ax.set_xlabel("input symbol", color=BLUE)
        ax.set_ylabel("output step"); ax.set_title(title, color=ORANGE)
    axes[1].set_yticklabels(written); axes[1].set_ylabel("symbol written")
    plt.tight_layout(); plt.show()


def draw_chain():
    ax = _blank((9, 1.9), (-0.6, 8.6), (-1.0, 0.8))
    ax.set_title("A chain: each state waits for the one before")
    for i, name in enumerate(["h1", "h2", "h3", "h4", "h5", "...", "h99", "h100"]):
        x = i * 1.15
        _box(ax, x, 0, name, GREEN, w=0.75, h=0.55)
        if i < 7:
            _arrow(ax, (x + 0.4, 0), (x + 0.75, 0), GREEN)
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. A network with a memory
#
# **Why now:** the window of last week always leaves something outside. A memory could keep it.
#
# A **recurrent neural network** (RNN) reads one item at a time. It keeps one vector, the **hidden state**.
#
# At every step it mixes the new input with the old state. Drawing one box for each step is called **unrolling**.

# %%
# PICTURE: the network unrolled over the word "water".
draw_unrolled("water")

# %% [markdown]
# In words: the new state h is tanh of three things added together.
# They are a matrix times the input x, a matrix times the old state, and a bias b.
#
# $$h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$$
#
# The small t counts the step. The two matrices and b carry no t. So they are the same at every step.
#
# | Code | What it does |
# |---|---|
# | `h = torch.zeros(d_h)` | The memory before reading: all zeros. |
# | `for x in inputs:` | One input at a time, in order. |
# | `h = torch.tanh(W_x @ x + W_h @ h + b)` | The one line of the update. |
# | `logits = W_out @ h` | To predict: an output layer and softmax on the state. |
#
# Here is an RNN made from plain numbers: 4 numbers go in, and the state has 3.

# %%
# CORE: the three learned things, here random.
d_in, d_h = 4, 3
W_x = torch.randn(d_h, d_in) * 0.5
W_h = torch.randn(d_h, d_h) * 0.5
b = torch.zeros(d_h)

# %% [markdown]
# **Notice:** `W_x` turns 4 numbers into 3. `W_h` turns 3 numbers into 3.

# %%
# CORE: the loop. It returns the state after every step.
def rnn(inputs, h):
    states = []
    for x in inputs:                              # one vector per time step, in order
        h = torch.tanh(W_x @ x + W_h @ h + b)     # the same weights every time
        states.append(h)
    return torch.stack(states)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `states = []` | A list for the states. |
# | `for x in inputs:` | Takes the input vectors one by one. |
# | `h = torch.tanh(...)` | The update. The old `h` goes in, the new `h` comes out. |
# | `torch.stack(states)` | Puts the states into one table, one row per step. |

# %%
# CORE: a sequence of 6 random input vectors.
inputs = torch.randn(6, d_in)

# %%
# PICTURE: the data, one row for each step.
draw_vectors(inputs, [f"step {t}" for t in range(1, 7)], "The six inputs")

# %%
# CORE: run the loop from an empty memory.
states = rnn(inputs, torch.zeros(d_h))
print("inputs:", tuple(inputs.shape), "  states:", tuple(states.shape))
print(states)

# %% [markdown]
# **Notice:** one state of 3 numbers comes out for each of the 6 inputs.
#
# PyTorch has the same network, `nn.RNN`. With our weights copied in, the results must match.

# %%
# CORE: copy our weights into PyTorch's RNN.
ref = nn.RNN(d_in, d_h, batch_first=True)
with torch.no_grad():
    ref.weight_ih_l0.copy_(W_x)
    ref.weight_hh_l0.copy_(W_h)
    ref.bias_ih_l0.zero_()
    ref.bias_hh_l0.zero_()

# %% [markdown]
# **Notice:** PyTorch keeps two bias vectors that are added together. We set both to zero.

# %%
# CORE: compare, and count the learned numbers.
out, last = ref(inputs[None])                     # add a batch dimension
print("matches nn.RNN:", torch.allclose(out[0], states, atol=1e-6))
print("parameters:", sum(p.numel() for p in ref.parameters()),
      " (the same for a sequence of any length)")

# %% [markdown]
# **Notice:** the count does not depend on the length. What is learned at one position holds at all positions.
#
# ### Water and later
#
# Now read two words, "water" and "later". They differ only in the first letter.
#
# Each letter gets a vector of 4 random numbers. They come from their own random generator.

# %%
# CORE: one random vector for each letter.
g = torch.Generator().manual_seed(12)
letters = {c: torch.randn(d_in, generator=g) for c in "watelr"}
def word_inputs(word):
    return torch.stack([letters[c] for c in word])

# %%
# PICTURE: the letter vectors.
rows = torch.stack(list(letters.values()))
draw_vectors(rows, list(letters), "One vector per letter")

# %% [markdown]
# **Decide first.** After the first letter the two states differ. How far apart are they after the last letter?

# %%
# CORE: read both words, and measure the distance after each letter.
water = rnn(word_inputs("water"), torch.zeros(d_h))
later = rnn(word_inputs("later"), torch.zeros(d_h))
gap_words = (water - later).norm(dim=1)
for t, d in enumerate(gap_words.tolist()):
    print(f"after letter {t + 1}: distance {d:.2f}")

# %%
# PICTURE: the distance after each letter.
draw_distances(["w / l", "a", "t", "e", "r"], gap_words,
               "The first letter fades from the memory")

# %% [markdown]
# **Notice:** the two states come closer with every letter. The first letter fades from the memory.
#
# The lesson page uses other random weights and gets 1.96, 0.92, 0.58, 0.25, 0.05.
#
# ### A run with a mistake
#
# Here the term with the old state is missing. **Decide first.** What will "water" and "later" end in?

# %%
# CORE: the mistake. The old state is not used.
def rnn_forgets(inputs):
    return torch.stack([torch.tanh(W_x @ x + b) for x in inputs])

bad_water = rnn_forgets(word_inputs("water"))
bad_later = rnn_forgets(word_inputs("later"))
print("water ends in", bad_water[-1])
print("later ends in", bad_later[-1])
print("exactly the same:", torch.equal(bad_water[-1], bad_later[-1]))

# %% [markdown]
# **Notice:** both words end in "r", so they end in the same state. This network has no memory at all.

# %%
# CORE: the fix is the old state in the update line.
print("water ends in", water[-1])
print("later ends in", later[-1])
print("different:", not torch.equal(water[-1], later[-1]),
      f"  (distance {gap_words[-1].item():.2f})")

# %% [markdown]
# **Notice:** with the old state the two words stay different. The difference is small but not zero.
#
# ### How long does the first input matter?
#
# Change only the first vector of a longer sequence. Watch how far apart the two runs stay.

# %%
# CORE: two sequences of 15 steps that differ in the first vector only.
seq = torch.randn(15, d_in)
changed = seq.clone()
changed[0] = torch.randn(d_in)
gap = (rnn(seq, torch.zeros(d_h)) - rnn(changed, torch.zeros(d_h))).norm(dim=1)
for t in [0, 1, 2, 4, 8, 14]:
    print(f"after step {t + 1:2d}: distance {gap[t].item():.6f}")

# %%
# PICTURE: the distance at all 15 steps.
draw_distances([str(t) for t in range(1, 16)], gap, "Only the first input differs")

# %% [markdown]
# **Notice:** the network forgets its first input within a few steps.
#
# **Keep:** a recurrent network keeps one vector, the hidden state. It updates it at every token with the same weights.
#
# ## 2. The gradient, on its way back
#
# **Why now:** the network can read any length. Can it also learn from far back?
#
# Training sends a gradient from the last step back to the first. This is **backpropagation through time**.
#
# The unrolled network is a deep network with one layer for each token. The shared weights collect the gradients of all steps.
#
# **Decide first.** A signal is multiplied by 0.9 at each step back. Is anything left after 50 steps? And with 1.1?

# %%
# CORE: the same factor again and again.
print(f"0.9 ** 2   = {0.9 ** 2:.2f}     0.9 ** 7   = {0.9 ** 7:.2f}")
print(f"0.9 ** 50  = {0.9 ** 50:.3f}    1.1 ** 50  = {1.1 ** 50:.0f}")
print(f"0.95 ** 50 = {0.95 ** 50:.3f}    0.95 ** 100 = {0.95 ** 100:.3f}")
print(f"0.8 ** 20  = {0.8 ** 20:.3f}")

# %%
# PICTURE: the factors 1.1, 0.95 and 0.9 over 50 steps.
draw_factors([1.1, 0.95, 0.9])

# %% [markdown]
# **Notice:** 0.9 leaves almost nothing, and 1.1 explodes. Only a narrow band around 1 is stable.
#
# In a real RNN there is one factor for each step back. It comes from `W_h` and from the slope of tanh.
#
# ### Measure it
#
# We run 40 steps and put a loss on the **last** state only. Then autograd (week 10) gives the gradient at every earlier state.
#
# The **scale** is the growth factor of the recurrent matrix over many steps. We choose it.

# %%
# CORE: the size of the gradient, for each number of steps back.
def gradient_by_distance(scale, use_tanh, T=40, n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n, n, generator=g)
    W = W * scale / torch.linalg.eigvals(W).abs().max()        # growth factor = scale
    h = torch.zeros(n, requires_grad=True)
    hs = []
    for _ in range(T):
        h = W @ h + 0.3 * torch.randn(n, generator=g)
        if use_tanh:
            h = torch.tanh(h)
        h.retain_grad()                                        # keep this gradient
        hs.append(h)
    (h @ torch.randn(n, generator=g)).backward()
    return [s.grad.norm().item() for s in reversed(hs)]        # index = steps back

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.linalg.eigvals(W)` | Measures the growth factor of `W`. You need not know how. |
# | `W * scale / ...max()` | Sets the growth factor of `W` to `scale`. |
# | `h = W @ h + ...` | One step, with some random input. |
# | `h.retain_grad()` | Asks PyTorch to keep the gradient of this state. |
# | `.backward()` | Sends the gradient from the last state back. |
# | `reversed(hs)` | Starts the list at the last step. |

# %%
# CORE: three scales, without and with tanh.
curves = {}
for title, use_tanh in [("without tanh", False), ("with tanh", True)]:
    curves[title] = {s: gradient_by_distance(s, use_tanh) for s in [0.7, 1.0, 1.3]}

# %%
# PICTURE: the size of the gradient against steps back.
draw_gradients(curves)

# %%
# CORE: the numbers at 30 steps back.
for scale in [0.7, 1.0, 1.3]:
    g_ = curves["without tanh"][scale]
    print(f"scale {scale}: 30 steps back the gradient is multiplied by "
          f"{g_[30] / g_[0]:.1e}   (scale ** 30 = {scale ** 30:.1e})")

# %% [markdown]
# **Notice:** the measured factor is within a factor of 2 of scale to the power 30.
#
# The lesson page measures six smaller networks, with 16 hidden numbers, 40 steps back. Here is the same measurement.

# %%
# CORE: the middle of six runs, 40 steps back.
def after_40(scale, use_tanh=False):
    runs = [gradient_by_distance(scale, use_tanh, T=41, n=16, seed=s) for s in range(6)]
    return torch.tensor([r[40] / r[0] for r in runs]).quantile(0.5).item()

for scale, use_tanh in [(0.8, False), (1.0, False), (1.2, False), (1.2, True)]:
    print(f"scale {scale}, tanh {str(use_tanh):5}: {after_40(scale, use_tanh):.1e}")

# %% [markdown]
# **Notice:** 0.8 shrinks the gradient, and 1.2 makes it large. Tanh has a slope of at most 1, so it only shrinks.
#
# The page has other random numbers. It shows about 0.0001, 0.7, 1,000 and 0.00016.
#
# A shrinking gradient is called **vanishing**. A growing gradient is called **exploding**.
#
# ### Gradient clipping
#
# An exploding gradient has a blunt repair. If it is too long, shorten it to a limit. This is **gradient clipping**.

# %%
# CORE: a gradient that is too long.
p = nn.Parameter(torch.zeros(3))
p.grad = torch.tensor([30.0, 40.0, 0.0])
before = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0)
print("length before:", before.item(), "  after clipping:", p.grad)

# %%
# PICTURE: the length before and after.
draw_clip(before.item(), p.grad.norm().item())

# %% [markdown]
# **Notice:** the length drops from 50 to 1, and the direction stays. Large models still use clipping.
#
# A vanishing gradient is silent. Making a tiny number larger does not bring back lost information. The design must change.
#
# **Keep:** on its way back the gradient is multiplied once for every step. It vanishes or explodes unless the factors stay near 1.
#
# ## 3. LSTM: a protected memory with gates
#
# **Why now:** the plain network rewrites its whole memory at every step.
#
# The **LSTM** (Hochreiter and Schmidhuber, 1997) has a second vector, the **cell state**. It is copied from step to step.
#
# A **gate** is a number from 0 to 1. It says how much passes.

# %%
# PICTURE: one LSTM step.
draw_memory_cell()

# %% [markdown]
# | Part | In words | What it decides |
# |---|---|---|
# | forget gate f | sigmoid of input and old hidden state | how much of the old cell state to keep (1 means keep) |
# | input gate i | the same, with other weights | how much of the new value to write |
# | candidate g | tanh of input and old hidden state | what could be written |
# | output gate o | sigmoid again | how much of the cell to show |
# | new cell state c | f ⊙ old c + i ⊙ g | the memory that is carried on |
# | new hidden state h | o ⊙ tanh(c) | what the next layer sees |
#
# The sign ⊙ means: multiply number by number. The sigmoid (week 7) turns any number into a number from 0 to 1.
#
# **Decide first.** A cell holds 0.9, and the new value is 0.2. New cell = forget × old + input × new.
# What is it with forget 1 and input 0? And with forget 0.5 and input 1?

# %%
# CORE: the two settings.
old, new = 0.9, 0.2
for forget, gate in [(1.0, 0.0), (0.5, 1.0)]:
    print(f"forget {forget}, input {gate}: new cell = {forget * old + gate * new:.2f}")

# %% [markdown]
# **Notice:** with forget 1 and input 0 the memory is copied unchanged.
#
# ### One memory cell, by hand
#
# Fourteen values arrive. Only the 0.9 at step 3 matters. The others are noise.

# %%
# CORE: the offered values.
offered = [0, -0.6, 0.9, 0.2, -0.4, 0.1, -0.5, -0.6, 0.5, 0.6, -0.3, 0.5, -0.1, -0.6]

# %%
# PICTURE: the offered values.
draw_offered(offered)

# %%
# CORE: one cell with fixed gates. It returns the cell state after every step.
def memory(forget, input_gates):
    c, trace = 0.0, []
    for value, gate in zip(offered, input_gates):
        c = forget * c + gate * value
        trace.append(c)
    return trace

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `zip(offered, input_gates)` | Takes one value and its input gate at a time. |
# | `c = forget * c + gate * value` | Keep a part of the old memory, write a part of the value. |
# | `trace` | The cell state after each step. |

# %%
# CORE: five settings of the gates.
all_open, closed, only_3 = [1] * 14, [0] * 14, [0, 0, 1] + [0] * 11
runs = {"forget 1, input 1": memory(1.0, all_open),
        "input gate 0": memory(1.0, closed),
        "forget 0.5, input 1": memory(0.5, all_open),
        "input at step 3 only, forget 0.9": memory(0.9, only_3),
        "input at step 3 only, forget 1": memory(1.0, only_3)}
for name, trace in runs.items():
    print(f"{name:34} ends at {trace[-1]:5.2f}")

# %%
# PICTURE: the stored value in all five runs.
draw_cells(runs)

# %% [markdown]
# **Notice:** the five runs end at −0.30, 0.00, −0.52, 0.28 and 0.90.
#
# With all gates open, the 0.9 is lost in the noise. Only the last setting keeps it whole.
#
# An open output gate shows tanh of the stored value.

# %%
# CORE: what the last cell shows.
shown = [math.tanh(c) for c in runs["input at step 3 only, forget 1"]]
print(f"stored 0.90, shown {shown[-1]:.2f}")

# %%
# PICTURE: the shown value at every step.
draw_shown(shown)

# %% [markdown]
# A trained LSTM can learn to keep the 0.9, because its gates depend on what it reads.
#
# ### The whole step, with learned weights
#
# Now the gates come from the input and the old hidden state. One large matrix computes all four parts.

# %%
# CORE: one LSTM step.
def lstm_step(x, h, c, W, b):
    """W: (4 * d_h, d_in + d_h). One matrix product computes all four parts."""
    f, i, g, o = (W @ torch.cat([x, h]) + b).chunk(4)
    f, i, o = torch.sigmoid(f), torch.sigmoid(i), torch.sigmoid(o)   # gates: 0 to 1
    c = f * c + i * torch.tanh(g)                                    # keep, write
    return o * torch.tanh(c), c

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.cat([x, h])` | Puts the input and the old hidden state into one long vector. |
# | `.chunk(4)` | Cuts the result into four equal parts. |
# | `torch.sigmoid(...)` | Makes the three gates. |
# | `c = f * c + i * torch.tanh(g)` | The new cell state. |
# | `o * torch.tanh(c)` | The new hidden state. |

# %%
# CORE: run it over the six inputs.
W = torch.randn(4 * d_h, d_in + d_h) * 0.5
bias = torch.zeros(4 * d_h)
h, c = torch.zeros(d_h), torch.zeros(d_h)
for x in inputs:
    h, c = lstm_step(x, h, c, W, bias)
print("hidden state:", h, "\ncell state  :", c)

# %% [markdown]
# **Notice:** there is no matrix and no tanh between the old and the new cell state.
#
# So the gradient along the cell state is multiplied only by the forget gate at each step.
# This is the residual connection of week 11, laid along time.
#
# PyTorch's `nn.LSTM` does the same step. It stores the parts in another order: input, forget, candidate, output.

# %%
# CORE: copy our weights into nn.LSTM, with the parts reordered.
with torch.random.fork_rng():
    ref_lstm = nn.LSTM(d_in, d_h, batch_first=True)
order = torch.arange(4 * d_h).reshape(4, d_h)[[1, 0, 2, 3]].flatten()
with torch.no_grad():
    ref_lstm.weight_ih_l0.copy_(W[order, :d_in])
    ref_lstm.weight_hh_l0.copy_(W[order, d_in:])
    ref_lstm.bias_ih_l0.copy_(bias[order])
    ref_lstm.bias_hh_l0.zero_()

# %% [markdown]
# **Notice:** `fork_rng` keeps the random numbers of the later cells unchanged.
#
# `nn.LSTM` gives back two things: the hidden states of all steps, and a pair with the last hidden state and the last cell state.
# So `_, (h_ref, c_ref) = ...` puts the first thing into `_`, a name for what we do not need, and it gives each part of the pair a name of its own.

# %%
# CORE: compare the last states.
_, (h_ref, c_ref) = ref_lstm(inputs[None])
print("hidden state matches:", torch.allclose(h_ref[0, 0], h, atol=1e-6))
print("cell state matches  :", torch.allclose(c_ref[0, 0], c, atol=1e-6))

# %% [markdown]
# ### Open and close the gates
#
# Set all weights to zero. Then only the bias acts. A bias of +10 opens a gate almost fully, and −10 closes it.

# %%
# CORE: forget gate open (keep), input gate closed.
W0 = torch.zeros_like(W)
keep = torch.tensor([10.0] * d_h + [-10.0] * d_h + [0.0] * d_h + [10.0] * d_h)
h, c = torch.zeros(d_h), torch.tensor([0.9, -0.4, 0.1])
for _ in range(100):
    h, c = lstm_step(torch.randn(d_in), h, c, W0, keep)
print("cell state after 100 steps of random input:", c)

# %% [markdown]
# **Notice:** after 100 steps the memory is almost untouched.
#
# A plain RNN must push its whole state through a matrix and a tanh at every step.
#
# ### A memory test
#
# The first symbol of a sequence is one of 4 letters. Then comes a long run of random digits.
# At the end, the network must name the letter. So guessing is right 25% of the time.

# %%
# CORE: make many examples of the task.
def memory_batch(batch, length):
    first = torch.randint(0, 4, (batch,))
    noise = torch.randint(4, 10, (batch, length - 1))       # 4 to 9: noise
    return torch.cat([first[:, None], noise], dim=1), first

# %%
# CORE: one example to look at.
with torch.random.fork_rng():
    torch.manual_seed(2)
    example, answer = memory_batch(1, 10)
print("symbols:", example[0].tolist(), "  answer:", "ABCD"[answer.item()])

# %%
# PICTURE: the example. Symbols 0 to 3 are written as the letters A to D.
draw_memory_task(example[0].tolist())

# %% [markdown]
# We give a plain RNN and an LSTM the same training.
# As is common, the LSTM's forget gate starts with a positive bias. So by default it keeps.

# %%
# CORE: the model: embed, run the network, predict from the last state.
class Remember(nn.Module):
    def __init__(self, kind, d=32):
        super().__init__()
        self.emb = nn.Embedding(10, 16)
        self.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM}[kind](16, d, batch_first=True)
        self.out = nn.Linear(d, 4)
        if kind == "LSTM":
            with torch.no_grad():
                self.rnn.bias_ih_l0[d:2 * d] = 2.0     # input, forget, cell, output

    def forward(self, ids):
        states, _ = self.rnn(self.emb(ids))
        return self.out(states[:, -1])                 # the last state only

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `nn.Embedding(10, 16)` | One vector of 16 numbers for each of the 10 symbols. |
# | `{"RNN": nn.RNN, ...}[kind]` | Picks the plain RNN or the LSTM. |
# | `bias_ih_l0[d:2 * d] = 2.0` | Starts the forget gate open. |
# | `states[:, -1]` | The state after the last symbol. |

# %%
# CORE: train one model and measure it on 1,000 new sequences.
def run_memory(kind, length, steps=200):
    torch.manual_seed(1)
    model = Remember(kind)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(steps):
        x, y = memory_batch(64, length)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    x, y = memory_batch(1000, length)
    return (model(x).argmax(1) == y).float().mean().item()

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `manual_seed(1)` | The same random numbers for both networks. |
# | `Adam(..., lr=5e-3)` | The optimizer of week 11. |
# | `cross_entropy` | The loss of week 5. |
# | `clip_grad_norm_` | Gradient clipping. |
# | `argmax(1) == y` | Is the best answer the right one? |

# %%
# CORE: three lengths, two networks.
lengths = [5, 15, 30]
result = {kind: [run_memory(kind, n) for n in lengths] for kind in ["RNN", "LSTM"]}
print("sequence length:", lengths, "  (guessing gives 0.25)")
for kind, acc in result.items():
    print(f"{kind:>5}: ", "  ".join(f"{a:.2f}" for a in acc))

# %%
# PICTURE: the accuracy at each length.
draw_memory_result(lengths, result)

# %% [markdown]
# **Notice:** both solve length 5. At lengths 15 and 30 the plain RNN is near guessing.
#
# The gradient that should tell it to store the letter has vanished. The LSTM still solves the task.
# It is not immune. Much longer sequences would need more training.
#
# ### GRU: a smaller cousin
#
# The **GRU** (Cho and colleagues, 2014) has no separate cell state. One **update gate** z blends old and new.
# In words: new state = (1 − z) times the old state, plus z times the candidate.
#
# A **reset gate** r decides how much of the old state the candidate may see.

# %%
# CORE: one GRU step.
def gru_step(x, h, W_gates, W_cand):
    z, r = torch.sigmoid(W_gates @ torch.cat([x, h])).chunk(2)   # update, reset
    g = torch.tanh(W_cand @ torch.cat([x, r * h]))               # candidate
    return (1 - z) * h + z * g                                   # blend

# %%
# CORE: run it over the six inputs, with random weights of its own.
g_gru = torch.Generator().manual_seed(3)
W_gates = torch.randn(2 * d_h, d_in + d_h, generator=g_gru) * 0.5
W_cand = torch.randn(d_h, d_in + d_h, generator=g_gru) * 0.5
h = torch.zeros(d_h)
for x in inputs:
    h = gru_step(x, h, W_gates, W_cand)
print("GRU hidden state:", h)

# %%
# CORE: count the learned numbers in PyTorch's two versions.
with torch.random.fork_rng():
    for name, cls in [("LSTM", nn.LSTM), ("GRU", nn.GRU)]:
        count = sum(p.numel() for p in cls(d_in, d_h).parameters())
        print(f"{name:4}: {count} parameters")

# %% [markdown]
# **Notice:** the GRU has three weight blocks where the LSTM has four. PyTorch writes its GRU formula in a slightly other way.
#
# **Keep:** an LSTM has a cell state that is copied from step to step. Gates decide what is kept, written and shown.
#
# ## 4. From one sequence to another
#
# **Why now:** many tasks turn one sequence into another, such as translation.
#
# An **encoder** reads the input. A **decoder** writes the output (Sutskever and colleagues, and Cho and colleagues, 2014).
# Together they are a **sequence-to-sequence** model.

# %%
# PICTURE: the encoder, one vector, the decoder.
draw_seq2seq()

# %% [markdown]
# During training the decoder gets the right previous symbol, not its own guess. This is **teacher forcing**.
#
# Our task is small: write the input **in reverse order**. It stands in for translation.
# Every symbol occurs at most once, like most words in a short sentence.

# %%
# CORE: 16 symbols, plus a start marker for the decoder.
K, START = 16, 16

def random_sequences(batch, n):
    return torch.rand(batch, K).argsort(dim=1)[:, :n]     # n different symbols

# %%
# CORE: one example.
with torch.random.fork_rng():
    torch.manual_seed(4)
    sample = random_sequences(1, 7)[0].tolist()
print("input :", sample)
print("target:", sample[::-1])

# %%
# PICTURE: the example.
draw_reverse_example(sample)

# %% [markdown]
# The encoder is a GRU that reads the input in both directions. The decoder is a GRU that writes one symbol per step.
#
# With `attend=False` it gets only the final state of the encoder. Section 5 explains `attend=True`.

# %%
# CORE: the model, with a switch for attention.
class Seq2Seq(nn.Module):
    def __init__(self, attend, d=48, e=16):
        super().__init__()
        self.attend = attend
        self.emb = nn.Embedding(K + 1, e)
        self.enc = nn.GRU(e, d // 2, batch_first=True, bidirectional=True)
        self.dec = nn.GRUCell(e + (d if attend else 0), d)
        self.attn = AdditiveAttention(d, d) if attend else None
        self.out = nn.Linear(d + (d if attend else 0), K)

    def forward(self, x, y=None):
        """With y given: teacher forcing. Without y: the model reads its own output."""
        H, last = self.enc(self.emb(x))             # H: one state per input position
        s = torch.cat([last[0], last[1]], dim=1)    # summary: final states, both ways
        prev = torch.full((len(x),), START)
        logits, weights = [], []
        for t in range(x.shape[1]):
            inp = self.emb(prev)
            if self.attend:
                context, a = self.attn(s, H)        # look back with the decoder state
                weights.append(a)
                s = self.dec(torch.cat([inp, context], dim=1), s)
                step = self.out(torch.cat([s, context], dim=1))
            else:
                s = self.dec(inp, s)
                step = self.out(s)
            logits.append(step)
            prev = y[:, t] if y is not None else step.argmax(1)
        return torch.stack(logits, 1), torch.stack(weights, 1) if weights else None

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `self.enc` | Reads the input in both directions. |
# | `H` | The encoder state at every input position. |
# | `s` | The decoder state. It starts as the summary of the input. |
# | `prev` | The symbol before. It starts as the start marker. |
# | `if self.attend:` | The attention path, explained in section 5. |
# | `self.dec(inp, s)` | One decoder step. |
# | `prev = y[:, t] if y ...` | Teacher forcing, or the model's own guess. |

# %%
# CORE: one training function for both versions.
def train_reversal(attend, steps=600):
    torch.manual_seed(0)
    model = Seq2Seq(attend)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)   # smaller over time
    losses = []
    for _ in range(steps):
        n = int(torch.randint(4, 11, (1,)))
        x = random_sequences(64, n)
        y = x.flip(1)
        logits, _ = model(x, y)
        loss = F.cross_entropy(logits.reshape(-1, K), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    return model, losses

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.randint(4, 11, ...)` | A length from 4 to 10 for this batch. |
# | `y = x.flip(1)` | The target is the input reversed. |
# | `model(x, y)` | Teacher forcing. |
# | `logits.reshape(-1, K)` | The loss wants one row of scores for each symbol. `-1` means: work out this size for me (week 10). So (64, n, K) becomes (64 · n, K), and `y.reshape(-1)` becomes one list of 64 · n targets. |
# | `CosineAnnealingLR` | Large steps first, then smaller (week 11). |
# | `clip_grad_norm_` | Gradient clipping. |

# %%
# CORE: train the model that passes one vector.
plain, loss_plain = train_reversal(False)
print(f"last loss: {loss_plain[-1]:.2f}   guessing: {math.log(K):.2f}")

# %%
# PICTURE: its loss.
draw_losses({"one fixed vector": loss_plain}, "Reversing with one fixed vector")

# %% [markdown]
# **Notice:** the curve is jagged, because longer batches are harder.
#
# ### The bottleneck
#
# The encoder made a state for every symbol and passed on only one vector.

# %%
# PICTURE: 5 words and 50 words in one box.
draw_bottleneck()

# %% [markdown]
# **Decide first.** The vector has 512 numbers. Is more lost for 5 words or for 50? Which words suffer most?
#
# The answer: more is lost for the long sentence. Its early words suffer most, since they pass through the most steps.
#
# Now measure our model. Here it reads its own output, as in use. Length 14 did not occur in training.

# %%
# CORE: the share of symbols that are right, at one length.
@torch.no_grad()
def accuracy(model, n):
    x = random_sequences(400, n)
    logits, _ = model(x)
    return (logits.argmax(-1) == x.flip(1)).float().mean().item()

# %%
# CORE: the plain model at five lengths.
ns = [4, 6, 8, 10, 14]
torch.manual_seed(5)
acc = {"one fixed vector": [accuracy(plain, n) for n in ns]}
print("input length      ", "  ".join(f"{n:4d}" for n in ns))
print("one fixed vector  ", "  ".join(f"{a:.2f}" for a in acc["one fixed vector"]))

# %%
# PICTURE: accuracy against input length.
draw_accuracy(ns, acc)

# %% [markdown]
# **Notice:** accuracy falls as the input grows, even at lengths that were in the training data.
#
# A larger vector only moves the problem to longer inputs.
#
# **Keep:** an encoder-decoder squeezes the whole input into one vector of fixed size. Long inputs do not fit.
#
# ## 5. The first attention mechanism
#
# **Why now:** the encoder made a state for every word and threw all but one away.
#
# Bahdanau, Cho and Bengio (2014) kept all states. For each output word the decoder **looks back** at them.
#
# Three steps: score each input word, share out with softmax, take the weighted average.
#
# ### By hand
#
# Three input words have states of 2 numbers, chosen by hand for the picture.

# %%
# CORE: three encoder states.
words = ["word 1", "word 2", "word 3"]
H3 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 1.0]])
print(H3)

# %%
# PICTURE: the three states.
draw_states(H3, words)

# %% [markdown]
# A small network scores each word for this moment. Here the scores are given: 2, 0 and 1.
#
# **Decide first.** e to these scores is 7.39, 1.00 and 2.72. Which share does the first word get?

# %%
# CORE: softmax: e to each score, then divide by the total.
scores = torch.tensor([2.0, 0.0, 1.0])
powers = scores.exp()
weights = powers / powers.sum()
print("e to each score:", powers, "  total:", f"{powers.sum().item():.2f}")
print("weights:", " ".join(f"{a:.3f}" for a in weights.tolist()))

# %%
# CORE: the context vector is the weighted average of the three states.
context = weights @ H3
print(f"context vector: ({context[0].item():.2f}, {context[1].item():.2f})")

# %%
# PICTURE: the weights and the average.
draw_context(H3, words, weights, context)

# %% [markdown]
# **Notice:** the weights are 0.665, 0.090 and 0.245, and the context vector is (0.42, 0.33).
#
# The decoder state changes at the next word. So the scores and the weights are computed again.
#
# ### The formulas
#
# The decoder state is s, and the encoder state of word j is h. W, U and v are learned.
#
# 1. **Score:** a small network gives one number. $e_j = v^\top \tanh(W s + U h_j)$. This is **additive attention**.
# 2. **Share out:** softmax turns the scores into weights a that add up to 1.
# 3. **Average:** the context vector is $c = \sum_j a_j h_j$.
#
# | Code | What it does | Shape for one sentence |
# |---|---|---|
# | `scores` | one score for each input word | n |
# | `a` | the attention weights | n |
# | `a @ H` | the context vector | d |
#
# Here n is the number of input words. The size of one encoder state is d.

# %%
# CORE: the three steps as a module.
class AdditiveAttention(nn.Module):
    def __init__(self, d_s, d_enc, d_a=32):
        super().__init__()
        self.W = nn.Linear(d_s, d_a, bias=False)
        self.U = nn.Linear(d_enc, d_a)
        self.v = nn.Linear(d_a, 1, bias=False)

    def forward(self, s, H):                  # s: (batch, d_s)   H: (batch, n, d_enc)
        scores = self.v(torch.tanh(self.W(s)[:, None] + self.U(H))).squeeze(-1)
        a = torch.softmax(scores, dim=-1)     # each row sums to 1
        return (a[:, None] @ H).squeeze(1), a

# %% [markdown]
# **Line by line**
#
# | Code | What it does | Shape |
# |---|---|---|
# | `self.W(s)[:, None]` | The decoder state, ready to be added to every word. | (batch, 1, 32) |
# | `self.U(H)` | Every encoder state, in the same size. | (batch, n, 32) |
# | `scores = ...` | One score for each input word. | (batch, n) |
# | `torch.softmax(...)` | The weights. | (batch, n) |
# | `a[:, None] @ H` | The weighted average: the context vector. | (batch, d_enc) |

# %%
# CORE: check the shapes of both versions.
x = random_sequences(2, 7)
for attend in [False, True]:
    logits, a = Seq2Seq(attend)(x, x.flip(1))
    print(f"attention {attend!s:5}: logits {tuple(logits.shape)}"
          f"   weights {None if a is None else tuple(a.shape)}")

# %% [markdown]
# **Notice:** the weights have the shape (batch, output steps, input positions). One row per symbol written.

# %%
# CORE: train the model with attention, on the same data.
attentive, loss_att = train_reversal(True)
print(f"last loss: with attention {loss_att[-1]:.2f}, one vector {loss_plain[-1]:.2f}")

# %%
# PICTURE: the two loss curves.
draw_losses({"one fixed vector": loss_plain, "with attention": loss_att},
            "Reversing a sequence")

# %%
# CORE: the same test for both models.
torch.manual_seed(5)
acc = {name: [accuracy(m, n) for n in ns]
       for name, m in [("one fixed vector", plain), ("with attention", attentive)]}
print("input length      ", "  ".join(f"{n:4d}" for n in ns))
for name, row in acc.items():
    print(f"{name:<18}", "  ".join(f"{a:.2f}" for a in row))

# %%
# PICTURE: accuracy against input length, both models.
draw_accuracy(ns, acc)

# %% [markdown]
# **Notice:** up to length 10 the model with attention stays near perfect.
#
# Length 14 was never seen. Both make mistakes there, and attention keeps a large lead.
#
# ### What did attention learn?

# %%
# CORE: one new input of 8 symbols, and the weights after training.
torch.manual_seed(3)
x = random_sequences(1, 8)
with torch.no_grad():
    logits, a = attentive(x)
written = logits.argmax(-1)[0].tolist()
print("input  :", x[0].tolist())
print("output :", written)

# %%
# CORE: the weights of an untrained model, for comparison.
torch.manual_seed(0)
with torch.no_grad():
    _, a0 = Seq2Seq(True)(x)

# %%
# PICTURE: the alignment, before and after training.
draw_alignment(x[0].tolist(), a0[0], a[0], written)

# %% [markdown]
# Before training all rows look alike. After training the bright cells run from top right to bottom left.
#
# To write the first symbol, the model looks at the end of the input. Then it walks backwards.
#
# Nobody labeled this **alignment**. It was learned because it lowers the loss.
#
# Some rows are not sharp. The encoder states also hold some information about their neighbors.
#
# **Keep:** attention gives each output step its own weighted average of all encoder states.
#
# ## 6. What was still wrong
#
# **Why now:** attention repaired the bottleneck, and two costs were left.
#
# **First:** an RNN works one step after another. **Second:** inside the encoder, far words still have a long path.

# %%
# PICTURE: a chain of states.
draw_chain()

# %% [markdown]
# A matrix product has no such order. All its parts can be computed side by side. Time both.

# %%
# CORE: 512 steps in a chain.
n, d = 512, 256
X = torch.randn(n, d)
Wa, Wb = torch.randn(d, d) * 0.01, torch.randn(d, d) * 0.01

def one_after_another():
    h = torch.zeros(d)
    for x_t in X:
        h = torch.tanh(Wa @ x_t + Wb @ h)
    return h

# %%
# CORE: the best time of five runs, in milliseconds.
def timed(f, repeat=5):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best * 1000

# %%
# CORE: the chain against one product of every position with every other.
print(f"{n} recurrent steps, one after another: {timed(one_after_another):6.2f} ms")
all_pairs = timed(lambda: torch.softmax(X @ X.T / 16, dim=-1) @ X)
print(f"all {n} x {n} pairs in one product     : {all_pairs:6.2f} ms")

# %% [markdown]
# **Notice:** your times will differ from those stored here. The second way tends to be faster.
#
# It does many multiplications, but they can run side by side. On a graphics processor the gap is much larger.
#
# The second way is, up to a few learned matrices, **self-attention**. It drops the recurrent network (2017).
# That is week 17, with a dot product in place of the small scoring network.
#
# **Keep:** a recurrent network computes its states one after the other. Keeping only attention leads to the Transformer.
#
# ## Recap: the page to keep
#
# | Model | What it keeps | What goes wrong |
# |---|---|---|
# | plain RNN | one hidden state | it forgets, and the gradient vanishes or explodes |
# | LSTM | a cell state and a hidden state | still one step at a time |
# | encoder-decoder | one vector for the whole input | long inputs do not fit |
# | with attention | every encoder state | the recurrent steps still wait for each other |
#
# - An RNN reuses the same weights at every step and carries a hidden state.
# - Gradients through time are repeated products. They vanish or explode.
# - Clipping shortens a long gradient. It cannot repair a vanished one.
# - Gates let an LSTM copy its memory forward, so it can learn long dependencies.
# - A fixed summary vector is a bottleneck. Attention gives each output step its own view.
# - The attention weights form an alignment that is learned without labels.
#
# **Next:** open the practice notebook and write each of these pieces yourself.
