# %% [markdown]
# # Research week 42 · Interpretability I: looking inside
#
# You train a transformer that is small enough to study completely. Then you open it with five tools.
# The goal is to work out **how** it does its job.
#
# **How to use it.** Before you run a cell, say what you expect. Two plans could solve the task. Pick one early, then let the results decide.
#
# **The route**
#
# 1. **Two plans, one answer.** A lookup task and a model with two blocks.
# 2. **Who wrote the answer?** Read the stream.
# 3. **When can we read it?** The logit lens.
# 4. **What does it look at?** Attention patterns.
# 5. **Is it stored there?** Probes.
# 6. **Change one state.** Activation patching.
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
# | Blue | a state, and everything from the clean run |
# | Amber | where we look now: the question, attention weights, the patched cell |
# | Green | the right answer |
# | Rose | wrong, deleted or different |
# | Teal, orange | Plan A is teal, Plan B is orange |
#
# Everything runs on a laptop CPU in well under a minute.

# %%
# CORE: load the libraries.
import math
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
from matplotlib.colors import LinearSegmentedColormap

BLUE, AMBER, GREEN, ROSE, GRAY = "#2747D4", "#C77700", "#17694A", "#C62F45", "#8A92A6"
PLAN_A, PLAN_B = "#0B8A94", "#D9480F"                       # teal and orange
BLUES = LinearSegmentedColormap.from_list("blues", ["white", BLUE])
AMBERS = LinearSegmentedColormap.from_list("ambers", ["white", AMBER])
plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _token(ax, col, row, text, color=BLUE, fill="white"):
    box = plt.Rectangle((col - 0.4, row - 0.35), 0.8, 0.7, fc=fill, ec=color, lw=2)
    ax.add_patch(box)
    ax.text(col, row, text, ha="center", va="center", color=color, fontsize=14)


def draw_tokens(rows, names, title, marks=None):
    """rows: list of token lists. marks: one dict {position 1..9: color} per row."""
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(rows) + 1.0))
    for r, (tokens, name) in enumerate(zip(rows, names)):
        ax.text(0.35, -r, name, ha="right", va="center")
        for i, t in enumerate(tokens):
            color = (marks[r].get(i + 1) if marks else None) or BLUE
            _token(ax, i + 1, -r, t, color)
    for i in range(9):
        ax.text(i + 1, 0.62, f"{i + 1}", ha="center", color=GRAY)
    ax.text(0.35, 0.62, "position", ha="right", color=GRAY)
    ax.set_xlim(-1.7, 9.6); ax.set_ylim(-len(rows) + 0.4, 1.0); ax.axis("off")
    ax.set_title(title); plt.show()


def draw_plans(tokens):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2))
    def arrow(ax, a, b, text, high, color):
        ax.annotate("", xy=(b, 0.42), xytext=(a, 0.42), arrowprops=dict(
            arrowstyle="-|>", color=color, lw=2, connectionstyle=f"arc3,rad={high}"))
        ax.text((a + b) / 2, 1.35, text, ha="center", color=color)
    for ax in axes:
        for i, t in enumerate(tokens):
            _token(ax, i + 1, 0, t, AMBER if i == 8 else GREEN if i == 3 else BLUE)
            ax.text(i + 1, -0.75, f"{i + 1}", ha="center", color=GRAY)
        ax.set_xlim(0.3, 9.7); ax.set_ylim(-0.9, 1.7); ax.axis("off")
    for p in (1, 3, 5, 7):
        arrow(axes[0], p, p + 1, "", -0.9, PLAN_A)
    axes[0].text(4.5, 1.35, "block 1: each digit takes the name of the letter before",
                 ha="center", color=PLAN_A)
    axes[0].set_title("Plan A: label the digits (block 2: find the digit labeled a)")
    arrow(axes[1], 9, 3, "block 1: the last position notes the place, 3", 0.22, PLAN_B)
    axes[1].set_title(
        "Plan B: find the spot, then step right (block 2: go to position 4)")
    plt.tight_layout(); plt.show()


def draw_shares(contributions, total):
    names = list(contributions)
    values = [contributions[n] for n in names]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(names, values, color=[GREEN if v > 0 else ROSE for v in values])
    for i, v in enumerate(values):
        ax.text(i, v + (0.15 if v > 0 else -0.15), f"{v:+.2f}", ha="center",
                va="bottom" if v > 0 else "top")
    ax.axhline(0, color="black", lw=1); ax.set_ylim(-1.5, 9)
    ax.set_ylabel("share of the margin")
    ax.set_title(f"Who wrote the answer 7? The five shares add up to {total:.2f}")
    plt.show()


def draw_lens(lens, position_label):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.imshow(lens, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for r in range(len(POINTS)):
        for c in range(10):
            ax.text(c, r, f"{lens[r, c]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if lens[r, c] > 0.5 else "black")
    ax.add_patch(plt.Rectangle((6.5, -0.5), 1, len(POINTS), fc="none", ec=GREEN, lw=3))
    ax.set_yticks(range(len(POINTS))); ax.set_yticklabels(POINTS)
    ax.set_xticks(range(10)); ax.set_xlabel("digit (green frame: the right answer)")
    ax.set_title(f"Logit lens at {position_label}")
    plt.show()


def draw_patterns(cache, tokens):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    labels = [f"{t}  {i + 1}" for i, t in enumerate(tokens)]
    for ax, name in zip(axes, ["pattern 1", "pattern 2"]):
        ax.imshow(cache[name][0], cmap=AMBERS, vmin=0, vmax=1)
        ax.set_xticks(range(LENGTH)); ax.set_xticklabels(tokens)
        ax.set_yticks(range(LENGTH)); ax.set_yticklabels(labels)
        ax.set_xlabel("looked at"); ax.set_ylabel("looking (token, position)")
        ax.set_title(f"Attention, block {name[-1]}")
    plt.tight_layout(); plt.show()


def draw_letter_map(flat_start, flat_after, letters):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, points, title in [(axes[0], flat_start, "start: all mixed (zoomed in)"),
                              (axes[1], flat_after, "after attn 1: grouped by letter")]:
        for (px, py), k in zip(points, letters):
            ax.text(px, py, LETTERS[k], color=BLUE, ha="center", va="center")
        pad = 0.08 * np.ptp(points, axis=0)
        low, high = points.min(0) - pad, points.max(0) + pad
        ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1])
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("200 digit states, each drawn as the letter before the digit")
    plt.tight_layout(); plt.show()


def draw_label_table(table):
    fig, ax = plt.subplots(figsize=(7, 4.0))
    ax.imshow(np.zeros((8, 10)), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for r in range(8):
        for c in range(10):
            ax.text(c, r, f"{int(table[r, c])}", ha="center", va="center", color=ROSE)
    ax.set_xticks(range(10)); ax.set_yticks(range(8)); ax.set_yticklabels(list(LETTERS))
    ax.set_xlabel("digit"); ax.set_ylabel("letter before the digit")
    ax.set_title("Control labels: a random number 0 to 7 for every pair")
    plt.show()


def draw_probe(table):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for column, label, color, style in [(0, "real letter, linear probe", GREEN, "o-"),
                                        (2, "random labels, linear probe", ROSE, "o-"),
                                        (3, "random labels, larger probe", ROSE, "s:")]:
        ax.plot(POINTS, [table[p][column] for p in POINTS], style, color=color,
                label=label)
    ax.axhline(1 / 8, color=GRAY, ls="--", lw=1, label="chance")
    ax.set_ylim(0, 1.08); ax.set_ylabel("probe accuracy")
    ax.set_title("The letter arrives at the digit in block 1's attention")
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.12)); plt.show()


COLUMNS = [f"{i + 1} {'question' if i == 8 else 'digit' if i % 2 else 'letter'}"
           for i in range(9)]


def draw_patch_maps(grids):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), sharey=True)
    for ax, (name, grid) in zip(axes, grids.items()):
        ax.imshow(grid, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for r in range(len(POINTS)):
            for t in range(LENGTH):
                if grid[r, t] > 0.04:
                    ax.text(t, r, f"{grid[r, t]:.2f}", ha="center", va="center",
                            fontsize=8.5,
                            color="white" if grid[r, t] > 0.5 else "black")
        ax.set_xticks(range(LENGTH))
        ax.set_xticklabels(COLUMNS, rotation=60, ha="right")
        ax.set_yticks(range(len(POINTS))); ax.set_yticklabels(POINTS)
        ax.set_title(f"corrupted: {name}")
    axes[0].set_ylabel("state that was patched")
    plt.tight_layout(); plt.show()


def draw_sweep(rows, names, title):
    fig, ax = plt.subplots(figsize=(9, 0.8 * len(rows) + 1.3))
    ax.imshow(np.array(rows), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for r, row in enumerate(rows):
        for t, v in enumerate(row):
            ax.text(t, r, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.5 else "black")
    ax.set_xticks(range(LENGTH)); ax.set_xticklabels(COLUMNS, rotation=30, ha="right")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(names)
    ax.set_title(title); plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Two plans, one answer
#
# The input is four pairs: a letter, then a digit. After the pairs comes one of the four letters again. The model must output the digit that followed that letter.
#
# Letters and digits are random every time. So the model cannot memorize answers. It must look the answer up in its own input.

# %%
# CORE: the alphabet of the task.
LETTERS, DIGITS, PAIRS = "abcdefgh", "0123456789", 4
TOKENS = list(LETTERS + DIGITS)
LENGTH = 2 * PAIRS + 1                                      # 9 tokens

# %% [markdown]
# There are 18 possible tokens: 8 letters and 10 digits. Every input has 9 tokens.
#
# Here is the example we follow through the whole notebook. It asks about the letter `a`.

# %%
# CORE: the running example, as a text.
EXAMPLE_TEXT = "c 4 a 7 f 1 h 9 a"

# %%
# PICTURE: the running example. Only draws.
draw_tokens([EXAMPLE_TEXT.split()], ["input"], "The answer is 7",
            marks=[{9: AMBER, 4: GREEN}])

# %% [markdown]
# The text numbers the positions from 1 to 9. Python counts from 0. So position 4 is index 3 in the code.
#
# Now we make many random inputs.

# %%
# CORE: draw n random inputs.
def draw_pairs(n, generator):
    letters = torch.rand(n, 8, generator=generator).argsort(dim=1)[:, :PAIRS]
    digits = torch.randint(0, 10, (n, PAIRS), generator=generator)
    which = torch.randint(0, PAIRS, (n,), generator=generator)
    return letters, digits, which

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `letters` | four different letters for each input, as numbers 0 to 7 |
# | `digits` | four digits for each input |
# | `which` | which of the four pairs the question asks about (0 to 3) |

# %%
# CORE: put the pairs and the question into rows of 9 token numbers.
def make_batch(n, generator):
    letters, digits, which = draw_pairs(n, generator)
    rows = torch.arange(n)
    x = torch.empty(n, LENGTH, dtype=torch.long)
    x[:, 0:-1:2] = letters                                  # indexes 0, 2, 4, 6
    x[:, 1::2] = digits + 8                                 # digit tokens are 8 to 17
    x[:, -1] = letters[rows, which]                         # the question
    return x, digits[rows, which], which

# %% [markdown]
# `x` is the inputs, one row of 9 numbers each. The function also returns the right answers and which pair was asked.

# %%
# CORE: turn token numbers back into text, and look at three inputs.
def show(row):
    return " ".join(TOKENS[t] for t in row)

x, y, which = make_batch(3, torch.Generator().manual_seed(0))
for row, answer in zip(x, y):
    print(show(row), "->", answer.item())

# %% [markdown]
# Check the first line by eye. Find the last letter earlier in the row. The digit after it is the answer.
#
# ### Two ways to solve it
#
# The model has two blocks of attention. So there are two natural plans.

# %%
# PICTURE: the two plans on the running example. Only draws.
draw_plans(EXAMPLE_TEXT.split())

# %% [markdown]
# | | Plan A: label the digits | Plan B: find the spot, step right |
# |---|---|---|
# | Block 1 | every digit writes down the name of the letter before it | the last position writes down where the letter is |
# | Block 2 | the last position finds the digit labeled `a` | the last position looks one place to the right |
#
# Both plans give perfect answers. Accuracy cannot tell them apart. After block 1, the information sits in different places.
#
# **Predict:** which plan will the model find? Write it down now.

# %% [markdown]
# ### The model
#
# To read and change internal values we need handles. A **hook** is a function that PyTorch calls whenever a module runs.
#
# First, one attention layer. It needs a weight for every pair of positions.

# %%
# CORE: attention weights. A position may not look to its right.
def attention_weights(q, k):
    n = q.shape[1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    future = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    return torch.softmax(scores.masked_fill(future, -1e9), dim=-1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `n` | the number of positions, here 9 |
# | `scores` | how well each query matches each key |
# | `future` | marks every pair where the looked-at position is to the right (the causal mask) |
# | `return` | hides those pairs, then turns each row into weights that add to 1 |

# %%
# CORE: one attention layer with one head.
class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]

    def forward(self, x):
        self.pattern = attention_weights(self.q(x), self.k(x))      # kept to look at
        return self.o(self.pattern @ self.v(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `q, k, v, o` | four tables of weights: query, key, value and output |
# | `self.pattern` | the attention weights; we save them for later |
# | `self.pattern @ self.v(x)` | each position takes a weighted average of the values |
# | `self.o(...)` | turns that average into what the layer writes |
#
# The other kind of part is a small feed-forward network.

# %%
# CORE: a feed-forward part: 32 numbers in, 64 in the middle, 32 out.
def feed_forward(d):
    return nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))

# %% [markdown]
# Now the whole model. The **residual stream** is a list of 32 numbers at each position. Every part reads it and **adds** to it.
#
# We name five moments of the stream. An `nn.Identity()` does nothing, so it is a safe place for a hook.

# %%
# CORE: the five states of the stream, then the model.
POINTS = ["start", "attn 1", "mlp 1", "attn 2", "mlp 2"]

class TinyTransformer(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.token = nn.Embedding(len(TOKENS), d)
        self.position = nn.Embedding(LENGTH, d)
        nn.init.normal_(self.token.weight, std=0.3)
        nn.init.normal_(self.position.weight, std=0.3)
        self.parts = nn.ModuleList(
            [Attention(d), feed_forward(d), Attention(d), feed_forward(d)])
        self.points = nn.ModuleList([nn.Identity() for _ in POINTS])
        self.readout = nn.Linear(d, 10, bias=False)

    def forward(self, x):
        h = self.points[0](self.token(x) + self.position.weight)
        for part, point in zip(self.parts, self.points[1:]):
            h = point(h + part(h))                  # read the stream, add to it
        return self.readout(h)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `token`, `position` | one list of 32 numbers for each token and for each position |
# | `normal_` | starts those lists with small random numbers |
# | `parts` | attention, feed-forward, attention, feed-forward |
# | `points` | the five places where we can hook the stream |
# | `readout` | turns a state of 32 numbers into ten scores, one per digit |
# | `h = ...` (first) | the start state: token plus position |
# | `point(h + part(h))` | a part reads the state and adds what it computed |
#
# The model has no layer normalization. It trains well without it here. Then the arithmetic in section 2 is exact.

# %%
# CORE: build the model with a fixed seed.
torch.manual_seed(0)
model = TinyTransformer()
print("parameters:", sum(p.numel() for p in model.parameters()))

# %% [markdown]
# It has 17,760 numbers to learn. Training scores only the last position, where the answer is due.

# %%
# CORE: train for 401 steps.
generator = torch.Generator().manual_seed(0)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(401):
    x, y, _ = make_batch(128, generator)
    loss = F.cross_entropy(model(x)[:, -1], y)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    if step % 50 == 0:
        print(f"step {step:3d}   loss {loss.item():.4f}")

# %% [markdown]
# The loss stays high for a while and then drops fast. Now we test on 2,000 new inputs.

# %%
# CORE: freeze the model and test it.
model.requires_grad_(False)
x, y, which = make_batch(2000, torch.Generator().manual_seed(123))
print("accuracy on fresh sequences:",
      (model(x)[:, -1].argmax(-1) == y).float().mean().item())

# %% [markdown]
# Every answer is right. Accuracy cannot tell us **how**. So we open the model.
#
# ## 2. Who wrote the answer?
#
# **Why now:** the model answers 7 on our example. Which of its parts wrote that answer?
#
# We record the five states while the model runs. First, a hook that saves what passes by.

# %%
# CORE: a hook that stores the output of one point in a dictionary.
def recorder(cache, name):
    def hook(module, inp, out):
        cache[name] = out
    return hook

# %%
# CORE: run once, record every state, then remove the hooks.
def run_with_cache(model, x):
    cache, handles = {}, []
    for name, point in zip(POINTS, model.points):
        handles.append(point.register_forward_hook(recorder(cache, name)))
    logits = model(x)
    for h in handles:
        h.remove()                                  # always clean up
    cache["pattern 1"] = model.parts[0].pattern
    cache["pattern 2"] = model.parts[2].pattern
    return logits, cache

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `register_forward_hook` | attaches a recorder to a point and returns a handle |
# | `model(x)` | runs the model; each recorder fires once |
# | `h.remove()` | takes the recorder off again |
# | `cache["pattern 1"]` | also keeps the attention weights of the two blocks |

# %%
# CORE: run the running example and look at the states.
def encode(text):
    return torch.tensor([[TOKENS.index(c) for c in text.split()]])

example = encode(EXAMPLE_TEXT)
logits, cache = run_with_cache(model, example)
print("prediction:", logits[0, -1].argmax().item())
for name in POINTS:
    print(f"{name:<7} state {tuple(cache[name].shape)}")

# %% [markdown]
# Each state has 9 positions with 32 numbers each. The index `[0, -1]` means: first input, last position.
#
# Each part **adds** to the stream. So what a part wrote is the difference between two neighboring states.

# %%
# CORE: what did each part write?
states = [cache[p] for p in POINTS]
writes = {"start": states[0]}
for i in range(1, len(POINTS)):
    writes[POINTS[i]] = states[i] - states[i - 1]

# %%
# CORE: check that the writes add up to the final state.
total = sum(writes.values())
print("sum of all writes equals the final state:",
      torch.allclose(total, cache["mlp 2"], atol=1e-5))

# %% [markdown]
# The final state is a sum of five terms. The readout is a matrix. A matrix times a sum equals the sum of the separate products.
#
# $$W_U h_{\text{final}} = W_U h_{\text{start}} + W_U \Delta_{\text{attn 1}} + W_U \Delta_{\text{mlp 1}} + W_U \Delta_{\text{attn 2}} + W_U \Delta_{\text{mlp 2}}$$
#
# ($W_U$ is the readout, $h$ a state, and $\Delta$ what one part wrote.)
#
# One number sums up how much the model prefers 7. The **margin** is the score of 7 minus the average score of the other nine digits.
#
# ### One share by hand
#
# First we build the **direction of 7**. It is the readout row of 7 minus the average of the other nine rows.

# %%
# CORE: the direction of the digit 7, a list of 32 numbers.
rows_of_readout = model.readout.weight
others = [d for d in range(10) if d != 7]
direction = rows_of_readout[7] - rows_of_readout[others].mean(0)
print(direction.shape)

# %%
# CORE: the share of attn 2 = the direction times what attn 2 wrote.
products = direction * writes["attn 2"][0, -1]
print("first three of 32 products:", products[:3].numpy())
print(f"their sum: {products.sum().item():+.2f}")

# %% [markdown]
# Multiply number by number, then add. That is the dot product from week 3. Attention of block 2 alone pushes the margin up by 7.61.
#
# Now the same for all five parts. A function computes the margin from ten scores.

# %%
# CORE: the margin of the right digit.
def margin(logits, answer):
    right = logits.gather(-1, answer[..., None])[..., 0]
    return right - (logits.sum(-1) - right) / 9

# %% [markdown]
# `gather` picks the score of the right digit. The rest subtracts the average of the other nine scores.

# %%
# CORE: one share for each part, and their sum.
answer = torch.tensor([7])
contributions = {}
for name, w in writes.items():
    contributions[name] = margin(model.readout(w[:, -1]), answer).item()
    print(f"{name:<7} {contributions[name]:+7.2f}")
print(f"{'sum':<7} {sum(contributions.values()):+7.2f}")
real = margin(logits[:, -1], answer).item()
print(f"margin from the model's real output: {real:+.2f}")

# %% [markdown]
# The line `attn 2` matches your hand result. The five shares add up exactly to the model's real margin.

# %%
# PICTURE: the five shares as bars. Only draws.
draw_shares(contributions, sum(contributions.values()))

# %% [markdown]
# Block 2 writes most of the answer. Block 1's **direct** share is small. A share counts only the direct path.
#
# Block 1 may still matter, by preparing something that block 2 reads.
#
# **What this says about the two plans.** Nothing yet. Both plans end with block 2 writing the answer.
#
# ## 3. When can we read it?
#
# **Why now:** we know who wrote the answer. When did it become readable?
#
# The readout is made for the final state. The **logit lens** applies it early, to every state. It asks: if the model had to answer now, what would it say?
#
# **Predict:** at which of the five states will 7 first be on top?

# %%
# CORE: the logit lens: take the state, score it, turn into chances, print.
for name in POINTS:
    state = cache[name][0, -1]
    scores = model.readout(state)
    chances = torch.softmax(scores, dim=-1)
    top, chance = chances.argmax().item(), chances.max().item()
    print(f"{name:<7} top digit {top}   chance {chance:.2f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `state = cache[name][0, -1]` | takes the 32 numbers at the last position |
# | `scores = model.readout(state)` | gives ten scores, one per digit |
# | `chances = ...softmax(scores)` | turns the scores into chances that add to 1 |
# | `top, chance = ...` | picks the best digit and its chance |
# | `print(...)` | shows them |
#
# ### The same loop with one mistake
#
# Now someone writes `-2` in place of `-1`. **Predict:** which token is read? Can its state know the question?

# %%
# CORE: the lens with a wrong position (-2).
for name in POINTS:
    state = cache[name][0, -2]                          # the mistake
    scores = model.readout(state)
    chances = torch.softmax(scores, dim=-1)
    top, chance = chances.argmax().item(), chances.max().item()
    print(f"{name:<7} top digit {top}   chance {chance:.2f}")
print("the model's real output:", logits[0, -1].argmax().item())

# %% [markdown]
# It never says 7. The last row says 5, but the model says 7. The last row of a lens must match the model's output.
#
# Index -2 is position 8, the digit 9. It comes before the question. The causal mask stops it from seeing the question.
#
# The repaired line reads the last position again.

# %%
# CORE: the repaired line, checked on the last state.
state = cache["mlp 2"][0, -1]
print("top digit:", model.readout(state).argmax().item())

# %% [markdown]
# The top digit is 7 again. Now we keep all the chances in one table.

# %%
# CORE: all chances: five states down, ten digits across.
lens = torch.stack(
    [torch.softmax(model.readout(cache[p][0, -1]), dim=-1) for p in POINTS])
print(tuple(lens.shape))

# %%
# PICTURE: the lens table for the example. Only draws.
draw_lens(lens, f"the last position:  {EXAMPLE_TEXT}")

# %% [markdown]
# Read it from top to bottom. After block 1, the input digits 4, 7, 1 and 9 hold over half the chance. Nothing singles out 7: here 1 is ahead.
#
# After the second attention layer, almost everything is on 7. Is this true for other inputs too?

# %%
# CORE: record 2,000 inputs, and mark the digits that appear in each one.
_, big = run_with_cache(model, x)
in_input = F.one_hot(x[:, 1::2] - 8, 10).amax(1).bool()

# %% [markdown]
# `in_input` has one row per input. It is true at the four digits (or fewer) that the input contains.

# %%
# CORE: two numbers for each state, over 2,000 inputs.
print("state    right answer first    chance on digits in the input")
for p in POINTS:
    scores = model.readout(big[p][:, -1])
    prob = torch.softmax(scores, -1)
    first = (scores.argmax(-1) == y).float().mean()
    print(f"{p:<8} {first:>10.2f} {(prob * in_input).sum(-1).mean():>28.2f}")

# %% [markdown]
# About 0.3 correct is what you get by naming one input digit at random. So after block 1, the lens shows **which digits are present**. It does not show which one is asked for.
#
# A blurry lens may only mean that this readout cannot read that state yet.
#
# **What this says about the two plans.** Still nothing. Under both plans, the answer arrives in block 2.
#
# ## 4. What does it look at?
#
# **Why now:** the answer appears at block 2's attention. So we look at what attention looks at.
#
# Each row of the picture is one position that looks. Each column is a position that is looked at. A dark amber cell means a large weight.

# %%
# PICTURE: the attention weights of both blocks. Only draws.
draw_patterns(cache, EXAMPLE_TEXT.split())

# %% [markdown]
# Block 1: each digit's row has a dark cell on the token directly before it. Block 2: the last row looks at the 7.
#
# One example can mislead. So we average over 2,000 inputs.

# %%
# CORE: block 1, how much does each digit look at the letter before it?
rows = torch.arange(len(x))
p1, p2 = big["pattern 1"], big["pattern 2"]
digit_to_letter = torch.stack(
    [p1[:, 2 * j + 1, 2 * j] for j in range(PAIRS)]).mean()
print(f"block 1: digit looks at the letter before it   {digit_to_letter:.2f}")

# %% [markdown]
# `p1[:, row, column]` is one weight in every input. Here the row is a digit, and the column is the letter directly before it.

# %%
# CORE: where does the last position look?
print(f"block 1: at the matching letter  {p1[rows, -1, 2 * which].mean():.2f}")
print(f"block 1: at the four digits      {p1[:, -1, 1::2].sum(-1).mean():.2f} in total")
print(f"block 2: at the right digit      {p2[rows, -1, 2 * which + 1].mean():.2f}")

# %% [markdown]
# This looks like Plan A. Plan B needs the last position to find the matching letter in block 1. It hardly looks there.
#
# ### What a pattern does not prove
#
# In block 1, the last position puts 95% of its weight on the four digits. A tempting story: "block 1 gathers the candidates, and the model uses them."
#
# We test the story. We delete what block 1's attention writes at the last position. A hook can do this, because its return value replaces the output.

# %%
# CORE: a hook that sets the output to zero at some positions.
def zero_at(positions):
    def hook(module, inp, out):
        out = out.clone()
        out[:, positions] = 0.0
        return out
    return hook

# %%
# CORE: accuracy while one part is silenced at some positions.
def accuracy_without(model, x, y, part, positions):
    handle = model.parts[part].register_forward_hook(zero_at(positions))
    accuracy = (model(x)[:, -1].argmax(-1) == y).float().mean().item()
    handle.remove()
    return accuracy

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `register_forward_hook` | attaches the zero hook to one part (0 is block 1's attention) |
# | `accuracy = ...` | runs the model with that part silenced |
# | `handle.remove()` | takes the hook off again |
#
# **Predict:** we delete at the last position (index 8). Does the answer survive? Then we delete at the four digits (indexes 1, 3, 5, 7).

# %%
# CORE: two deletions.
digit_positions = [1, 3, 5, 7]
normal = (model(x)[:, -1].argmax(-1) == y).float().mean().item()
at_digits = accuracy_without(model, x, y, 0, digit_positions)
print(f"nothing removed            {normal:.3f}")
print(f"removed at last position   {accuracy_without(model, x, y, 0, [8]):.3f}")
print(f"removed at the digits      {at_digits:.3f}")

# %% [markdown]
# The model barely needs the gathered digits, even though the pattern shows them clearly. Deleting at the digits destroys the answers.
#
# **Attention shows where information could have come from. Only a change to the model shows whether it mattered.**
#
# **What this says about the two plans.** It points to Plan A: the digits read their letters.
#
# ## 5. Is it stored there?
#
# **Why now:** attention hints that the digits collect letters. Is the letter really in the digit's state?
#
# Let us look at those states first. Each digit state is 32 numbers. We cannot draw 32 axes, so we flatten them to 2.
#
# We take 1,000 new inputs and record their states.

# %%
# CORE: states of new inputs.
xp, _, _ = make_batch(1000, torch.Generator().manual_seed(7))
_, cp = run_with_cache(model, xp)

# %%
# CORE: the states at the digits, and the letter before each digit.
def digit_states(cache, point):
    return cache[point][:, 1::2].reshape(-1, 32)

letter = xp[:, 0:-1:2].reshape(-1)
digit = xp[:, 1::2].reshape(-1) - 8
print(tuple(digit_states(cp, "start").shape), tuple(letter.shape))

# %% [markdown]
# There are 4,000 digit states. Each has one letter before it, a number from 0 to 7.
#
# For the map we pick two directions. They spread the average state of each letter after attn 1 as far as possible.

# %%
# CORE: two directions that spread the eight letters (found with an SVD).
after = digit_states(cp, "attn 1")
means = torch.stack([after[letter == k].mean(0) for k in range(8)])
flat_directions = torch.linalg.svd(means - means.mean(0)).Vh[:2]
print(tuple(flat_directions.shape))

# %% [markdown]
# `torch.linalg.svd` finds the directions along which the eight averages differ most. We keep the first two.

# %%
# CORE: put the first 200 digit states on those two directions.
def flatten(point):
    H = digit_states(cp, point)
    return ((H - H.mean(0)) @ flat_directions.T)[:200].numpy()

# %% [markdown]
# Multiplying by the two directions turns 32 numbers into 2. Those 2 numbers are a place on the map.
#
# **Predict:** Plan A says block 1 gives each digit its letter. What will the letters on the map do?

# %%
# PICTURE: the map before and after block 1's attention. Only draws.
draw_letter_map(flatten("start"), flatten("attn 1"), letter[:200])

# %% [markdown]
# At the start, the letters are mixed. After attn 1, equal letters come together in groups. The two maps use different zoom.
#
# A **probe** tests this with numbers. It is a small classifier trained to guess a property from a state.
#
# A probe could also learn the task by itself. So we add a **control task**: random labels, fixed once for each (letter, digit) pair.

# %%
# CORE: a fixed random label for every (letter, digit) pair.
table_of_labels = torch.randint(
    0, 8, (8, 10), generator=torch.Generator().manual_seed(42))
control = table_of_labels[letter, digit]

# %%
# PICTURE: the random control labels as a table. Only draws.
draw_label_table(table_of_labels)

# %% [markdown]
# The model has no reason to store these numbers. So a probe that gets them right does that work itself.
#
# Now the probe. It comes in two sizes: linear, or with one hidden layer.

# %%
# CORE: build a probe with 8 outputs.
def make_probe(hidden):
    if hidden == 0:
        return nn.Linear(32, 8)                             # a straight-line probe
    return nn.Sequential(nn.Linear(32, hidden), nn.ReLU(), nn.Linear(hidden, 8))

# %%
# CORE: scale the 32 numbers, using the training half only.
def standardize(H):
    half = len(H) // 2
    return (H - H[:half].mean(0)) / (H[:half].std(0) + 1e-6)

# %% [markdown]
# Scaling makes every number of the state equally easy to learn from.

# %%
# CORE: train the probe on the first half.
def train_probe(net, H, labels, steps=200):
    half = len(H) // 2
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(steps):
        loss = F.cross_entropy(net(H[:half]), labels[:half])
        opt.zero_grad(); loss.backward(); opt.step()

# %%
# CORE: train, then test on the second half, which the probe never saw.
def probe_accuracy(H, labels, hidden=0, seed=0):
    torch.manual_seed(seed)
    H, half = standardize(H), len(H) // 2
    net = make_probe(hidden)
    train_probe(net, H, labels)
    with torch.no_grad():
        return (net(H[half:]).argmax(-1) == labels[half:]).float().mean().item()

# %% [markdown]
# A probe that learned nothing would be right 1 time in 8, which is 0.125.
#
# **Predict:** at the start state, how often will the probe find the letter?

# %%
# CORE: four probes at each of the five states.
probe_table = {}
print("state       letter (real)     control labels")
print("          linear  larger     linear  larger")
for p in POINTS:
    H = digit_states(cp, p)
    r = [probe_accuracy(H, letter), probe_accuracy(H, letter, 128),
         probe_accuracy(H, control), probe_accuracy(H, control, 128)]
    probe_table[p] = r
    print(f"{p:<8} {r[0]:7.2f} {r[1]:7.2f} {r[2]:10.2f} {r[3]:7.2f}")

# %% [markdown]
# **Selectivity** is accuracy on the real labels minus accuracy on the control labels.
#
# $$\text{selectivity} = \text{accuracy}_{\text{real}} - \text{accuracy}_{\text{control}}$$

# %%
# CORE: selectivity for each row.
print("state     linear probe   larger probe")
for p in POINTS:
    r = probe_table[p]
    print(f"{p:<8} {r[0] - r[2]:9.2f} {r[1] - r[3]:13.2f}")

# %%
# PICTURE: the probe results as lines. Only draws.
draw_probe(probe_table)

# %% [markdown]
# - At the start, the probe is at chance. The digit does not know its neighbor yet.
# - Right after attn 1, the letter is fully readable. Plan A predicts this.
# - The linear probe does much worse on random labels. So its success comes from the state.
# - The larger probe scores 1.00 on random labels after attn 1. Its selectivity there is 0.
#
# The control starts above chance because the labels are not balanced. Knowing the digit already helps a guess. Report a probe together with its control.
#
# A probe shows that something is **present**. It does not show that the model **uses** it.
#
# **What this says about the two plans.** It points to Plan A. For use, we must change a state.
#
# ## 6. Change one state
#
# **Why now:** the letter is present at the digits. Only a change to the state can show use.
#
# Take two inputs with different answers: a **clean** one and a **corrupted** one. Here the letters of pairs 2 and 4 are swapped.

# %%
# CORE: the clean and the corrupted run of the example.
other = encode("c 4 h 7 f 1 a 9 a")
other_logits, _ = run_with_cache(model, other)
print("clean answer:", logits[0, -1].argmax().item(),
      "  corrupted answer:", other_logits[0, -1].argmax().item())

# %%
# PICTURE: the two inputs side by side. Only draws.
draw_tokens([EXAMPLE_TEXT.split(), show(other[0]).split()], ["clean", "corrupted"],
            "Pairs 2 and 4 swapped their letters",
            marks=[{4: GREEN, 9: AMBER}, {3: ROSE, 7: ROSE, 9: AMBER}])

# %% [markdown]
# Now the **patch**. Run the corrupted input again. At one state and one position, put in the values from the clean run.

# %%
# CORE: a hook that copies clean values into some positions.
def copy_in(position, new_states):
    def hook(module, inp, out):
        out = out.clone()
        out[:, position] = new_states[:, position]
        return out
    return hook

# %%
# CORE: run x with one patch. It returns the ten scores at the last position.
def run_with_patch(model, x, point, position, new_states):
    where = model.points[POINTS.index(point)]
    handle = where.register_forward_hook(copy_in(position, new_states))
    scores = model(x)[:, -1]
    handle.remove()
    return scores

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `where = ...` | picks the point of the stream, for example `"attn 1"` |
# | `handle = ...` | attaches the copy hook at that point |
# | `scores = model(x)[:, -1]` | runs the patched model |
# | `handle.remove()` | takes the hook off again |
#
# We measure with one number, called g. It is the score of 7 (the clean answer) minus the score of 9 (the corrupted answer).

# %%
# CORE: g for the clean run and for the corrupted run.
def g(scores):
    return (scores[0, 7] - scores[0, 9]).item()

g_clean, g_corrupted = g(logits[:, -1]), g(other_logits[:, -1])
print(f"g clean {g_clean:.2f}     g corrupted {g_corrupted:.2f}")

# %% [markdown]
# Clean is positive: the model prefers 7. Corrupted is negative: it prefers 9.
#
# Now copy one clean state. We take the digit 7, at position 4 (index 3), after attn 1.
#
# **Predict:** how much of the clean behavior comes back? Nothing, a part, or all?

# %%
# CORE: patch the digit 7.
patched = run_with_patch(model, other, "attn 1", 3, cache["attn 1"])
print(f"g patched {g(patched):.2f}")

# %% [markdown]
# The **recovery** says which share of the way from corrupted to clean came back. 0 means none and 1 means all.
#
# $$\text{recovery} = \frac{g_{\text{patched}} - g_{\text{corrupted}}}{g_{\text{clean}} - g_{\text{corrupted}}}$$

# %%
# CORE: the recovery, step by step.
came_back = g(patched) - g_corrupted
whole_way = g_clean - g_corrupted
print(f"came back {came_back:.2f}   whole way {whole_way:.2f}")
print(f"recovery {came_back / whole_way:.2f}")

# %% [markdown]
# Only a part came back: 0.29. Plan B makes another prediction. It says the last position knows the letter's place after block 1.
#
# **Predict:** what will a patch at the last position (index 8) after attn 1 give?

# %%
# CORE: a function for the recovery, then the patch at the last position.
def recovery(scores):
    return (g(scores) - g_corrupted) / (g_clean - g_corrupted)

last = run_with_patch(model, other, "attn 1", 8, cache["attn 1"])
print(f"last position after attn 1: {recovery(last):.2f}")

# %% [markdown]
# The recovery is 0.00. The last position after block 1 does not carry the difference. That rules out Plan B.
#
# Why did one digit give only part? Two places changed: the digit 7 and the digit 9. We patch both at once.

# %%
# CORE: patch both changed digits (indexes 3 and 7).
both = run_with_patch(model, other, "attn 1", [3, 7], cache["attn 1"])
print(f"both digits at once: {recovery(both):.2f}")

# %% [markdown]
# Now the recovery is 1.00. These two states carry the whole difference.
#
# ### Now forget one line
#
# We sweep the row "attn 1": one patch for each of the nine positions.

# %%
# CORE: the sweep over the nine positions.
where = model.points[1]                             # the point "attn 1"
score = [0.0] * 9
for t in range(9):
    handle = where.register_forward_hook(copy_in(t, cache["attn 1"]))
    logits_patched = model(other)[:, -1]
    score[t] = recovery(logits_patched)
    handle.remove()
print(np.array(score))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `handle = ...` | attaches a patch for position index `t` |
# | `logits_patched = ...` | runs the corrupted input with that patch |
# | `score[t] = ...` | stores the recovery |
# | `handle.remove()` | takes the patch off before the next one |
#
# Index 3 gives 0.29 and index 7 gives 0.64 (positions 4 and 8). The last position gives 0.
#
# **Predict:** now `handle.remove()` is missing. What will the last number be, and which plan would you believe?

# %%
# CORE: the same sweep, but no hook is ever removed.
left_behind = []
score_wrong = [0.0] * 9
for t in range(9):
    handle = where.register_forward_hook(copy_in(t, cache["attn 1"]))
    left_behind.append(handle)                      # kept only to clean up later
    score_wrong[t] = recovery(model(other)[:, -1])
print(np.array(score_wrong))
print("hooks still attached:", len(where._forward_hooks))

# %% [markdown]
# The patches pile up. From index 7 on, the number is 1.00. The last position then looks decisive, and you would choose Plan B.
#
# The hooks are still on the model. Every later cell would be wrong. We remove them now.

# %%
# CORE: remove the left-over hooks, and check that none remain.
for handle in left_behind:
    handle.remove()
print("hooks still attached:", len(where._forward_hooks))
assert all(len(p._forward_hooks) == 0 for p in model.points)

# %%
# CORE: the correct sweep again, as a check.
fixed = []
for t in range(9):
    fixed.append(recovery(run_with_patch(model, other, "attn 1", t, cache["attn 1"])))
print(np.array(fixed))

# %%
# PICTURE: the two sweeps side by side. Only draws.
draw_sweep([score, score_wrong], ["correct", "hook kept"],
           "Recovery after attn 1, for one patch at each position")

# %% [markdown]
# `run_with_patch` removes its hook every time. So the last sweep matches the first one.
#
# ### All states, many inputs
#
# Now every state and every position, on many inputs. We choose inputs that ask about pair 2 (index `which == 1`). Its letter is at position 3 and its digit at position 4.

# %%
# CORE: 1,600 inputs, keep those that ask about pair 2.
gen = torch.Generator().manual_seed(11)
clean, _, w = make_batch(1600, gen)
clean = clean[w == 1]
print(len(clean), "clean inputs, for example", show(clean[0]))

# %% [markdown]
# We corrupt them in three ways:
#
# - **digit:** change the digit of pair 2.
# - **letters:** swap the letters of pairs 2 and 4, so the answer becomes pair 4's digit.
# - **question:** ask for pair 4's letter.

# %%
# CORE: corruption 1, another digit (index 3).
c = clean.clone()
shift = torch.randint(1, 10, (len(c),), generator=gen)
c[:, 3] = 8 + (c[:, 3] - 8 + shift) % 10
corrupted = {"digit": c}

# %%
# CORE: corruption 2 swaps two letters; corruption 3 changes the question.
c = clean.clone()
c[:, 2], c[:, 6] = clean[:, 6], clean[:, 2]
corrupted["letters"] = c
c = clean.clone()
c[:, 8] = clean[:, 6]
corrupted["question"] = c

# %%
# PICTURE: one clean input and its three corrupted versions. Only draws.
draw_tokens([show(clean[0]).split()] + [show(c[0]).split() for c in corrupted.values()],
            ["clean"] + list(corrupted), "Rose cells differ from the clean input",
            marks=[{}] + [{i + 1: ROSE for i in range(9) if c[0, i] != clean[0, i]}
                          for c in corrupted.values()])

# %% [markdown]
# Each row changes only a little. That is the point: a patch then tells us where that little change travels.
#
# For many inputs, g compares two different digits in every row. We average it.

# %%
# CORE: the average g over all inputs whose two answers differ.
def mean_gap(scores, a, b):
    rows = torch.arange(len(a))
    return (scores[rows, a] - scores[rows, b])[a != b].mean().item()

# %% [markdown]
# `a` holds the clean answers and `b` the corrupted answers. Inputs with `a == b` cannot be scored, so they are left out.

# %%
# CORE: the starting facts for one kind of corruption.
def both_runs(clean, corrupt):
    clean_scores, clean_cache = run_with_cache(model, clean)
    bad_scores, _ = run_with_cache(model, corrupt)
    clean_scores, bad_scores = clean_scores[:, -1], bad_scores[:, -1]
    a, b = clean_scores.argmax(-1), bad_scores.argmax(-1)
    top, bottom = mean_gap(clean_scores, a, b), mean_gap(bad_scores, a, b)
    return clean_cache, a, b, top, bottom

# %% [markdown]
# `top` is the clean g and `bottom` is the corrupted g. They are recovery 1 and recovery 0.

# %%
# CORE: patch every state and every position: 5 x 9 = 45 patches.
def patching_grid(clean, corrupt):
    clean_cache, a, b, top, bottom = both_runs(clean, corrupt)
    grid = np.zeros((len(POINTS), LENGTH))
    for r, p in enumerate(POINTS):
        for t in range(LENGTH):
            scores = run_with_patch(model, corrupt, p, t, clean_cache[p])
            grid[r, t] = (mean_gap(scores, a, b) - bottom) / (top - bottom)
    return grid

# %%
# CORE: one map for each corruption.
grids = {name: patching_grid(clean, c) for name, c in corrupted.items()}

# %%
# PICTURE: the three patching maps. Only draws.
draw_patch_maps(grids)

# %% [markdown]
# Each map is the track of one piece of information. Read each one from top to bottom.
#
# - **digit:** it stays at position 4 until attn 2. Then it jumps to the last position.
# - **letters:** it starts at the two letter positions, 3 and 7. After attn 1 it sits at the digits, 4 and 8. After attn 2 it is at the last position.
# - **question:** it sits at the last position the whole time.
#
# In the letters map, each of the two places restores about half. Plan B would show the letters map at the **last position** after block 1.
#
# It shows it at the digits. That is Plan A, shown by changing the model.
#
# ## 7. One sentence that can be tested
#
# 1. **Block 1 attention:** each digit reads the letter to its left and adds that letter's name to its state.
# 2. **Block 2 attention:** the question, made from the last letter, finds the digit with that name and copies it.
# 3. **Readout:** the copied digit gets the largest score.
#
# | Tool | What it showed | What it could not show |
# |---|---|---|
# | direct shares | block 2 writes the answer | that block 1 is needed |
# | logit lens | the answer appears at block 2's attention | how it got there |
# | attention patterns | where each position looks | whether that mattered |
# | probes | the letter is readable at the digit | whether the model uses it |
# | activation patching | where the information must be | how it is stored there |
#
# This claim is about one model trained from one seed. Another seed could find Plan B. The practice notebook gives you the tools to check.
#
# ## On your own machine
#
# With a real pretrained model, the lens looks like this. Apply the final normalization before the readout. The readout was trained on normalized states.
#
# ```python
# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch
#
# tok = AutoTokenizer.from_pretrained("gpt2")
# model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
# inputs = tok("The Eiffel Tower is in the city of", return_tensors="pt")
# with torch.no_grad():
#     out = model(**inputs, output_hidden_states=True)
#     for i, h in enumerate(out.hidden_states[:-1]):   # the last one is normalized
#         logits = model.lm_head(model.transformer.ln_f(h[0, -1]))
#         print(i, repr(tok.decode(logits.argmax().item())))
# ```
#
# ## Recap
#
# - The residual stream is a sum. Every part reads it and adds to it.
# - The readout is linear, so the final scores split into one share for each part.
# - Attention patterns and probes suggest. Patching and deletion test.
# - Always give a probe a control task.
# - Remove every hook you attach.
#
# Next: write each tool yourself in the practice notebook.
