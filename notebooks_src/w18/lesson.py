# %% [markdown]
# # Week 18 · Multi-head, masked and cross-attention
#
# Last week you built one attention head. This week turns it into the attention of real transformers.
#
# **How to use it.** Before you run a cell, say what you expect, especially the shapes. Then run it.
#
# Most bugs in transformer code are shape bugs. Predicting shapes is the best way to stop making them.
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
# | Red | a mistake, and attention that leaks to the future |
# | Gray | a padding token, and a forbidden pair |
#
# A head has no color. Heads are told apart by their number.

# %% [markdown]
# **The stops of this week**
#
# 1. One head gives one average.
# 2. Cut into heads, and join them back.
# 3. The causal mask: no reading ahead.
# 4. Padding masks.
# 5. Cross-attention: one sequence asks another.
#
# **Ideas you need from earlier weeks**
#
# - **Attention (week 17):** score, share out with softmax, mix the values.
# - **Three views (week 17):** each word has a query, a key and a value.
# - **Next-token prediction (week 12):** read the words so far, guess the next one.
# - **Broadcasting (week 2):** an axis of size 1 is stretched to fit.
#
# Everything runs on a laptop CPU in well under a minute.

# %%
# CORE: load the libraries and fix the random seed.
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# **Notice:** the seed makes the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)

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


def _rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def _cell(ax, i, j, color, strength, text="", edge=None, size=9.5, ink="black"):
    ax.add_patch(plt.Rectangle((j, i), 0.94, 0.94, ec=edge or "none", lw=2.4,
                               fc=(*_rgb(color), strength)))
    ax.text(j + 0.47, i + 0.47, text, ha="center", va="center", fontsize=size,
            color=ink)


def _frame(ax, rows, cols, title, color="black"):
    ax.set_xlim(-0.05, len(cols)); ax.set_ylim(len(rows), -0.05)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(len(cols)) + 0.47); ax.set_xticklabels(cols, fontsize=9)
    ax.set_yticks(np.arange(len(rows)) + 0.47); ax.set_yticklabels(rows, fontsize=9)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, color=color, pad=10)


def _grid(ax, M, rows, cols, title, color, allowed=None, leak=False):
    M = np.asarray(M, float)
    top = max(np.abs(M[np.isfinite(M)]).max(), 1e-9)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if allowed is not None and not allowed[i][j]:
                text = "\u2212\u221e" if np.isneginf(M[i, j]) else _n(M[i, j])
                _cell(ax, i, j, GRAY, 0.75, text)
                continue
            a = 0.06 + 0.6 * abs(M[i, j]) / top
            later = leak and j > i
            _cell(ax, i, j, RED if later else color, a, _n(M[i, j]))
    _frame(ax, rows, cols, title, color)


def draw_grids(panels, words):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4),
                             squeeze=False)
    for ax, (M, title, color, extra) in zip(axes[0], panels):
        _grid(ax, M, words, words, title, color, **extra)
    plt.tight_layout(); plt.show()


def _board(ax, pegs, ring, shares, rest, title, cut=(), leak=()):
    for i, (w, p) in enumerate(pegs):
        if i in cut:
            ax.plot([rest[0], p[0]], [rest[1], p[1]], color=GRAY, lw=1.2, ls=":")
        elif shares is not None:
            end = rest if rest is not None else ring
            ax.plot([end[0], p[0]], [end[1], p[1]], lw=0.8 + 9 * shares[i],
                    color=RED if i in leak else ORANGE, alpha=0.75)
    off = {"dog": (6, 6), "tired": (6, 6), "the": (6, -13), "bank": (8, 4),
           "river": (6, 6), "flooded": (6, -13), "loan": (8, 0)}
    for i, (w, p) in enumerate(pegs):
        ax.scatter(*p, s=45, color=GRAY if i in cut else GREEN, zorder=4)
        note = w if shares is None or i in cut else f"{w}  {shares[i]:.2f}"
        ax.annotate(note, p, textcoords="offset points", fontsize=9.5,
                    xytext=off.get(w, (6, 5)))
    ax.scatter(*ring, s=230, facecolors="none", edgecolors=BLUE, lw=2.5, zorder=5)
    if rest is not None:
        ax.scatter(*rest, s=90, color=GREEN, zorder=6)
        ax.text(0.03, 0.97, f"ring rests at ({_n(rest[0])}, {_n(rest[1])})",
                transform=ax.transAxes, va="top", color=GREEN, fontweight="bold")
    ax.set_title(title)


def draw_two_pairs():
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, p in enumerate([(4, 0), (0, 2), (0, 0), (4, 2)]):
        ax.scatter(*p, s=70, color=GREEN, zorder=3)
        name = ["dog (4, 0)", "tired (0, 2)", "other word (0, 0)",
                "other word (4, 2)"][i]
        ax.annotate(name, p, textcoords="offset points",
                    xytext=[(-20, 10), (8, 6), (8, -4), (-60, 9)][i])
    for a, b in [((4, 0), (0, 2)), ((0, 0), (4, 2))]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=ORANGE, lw=5.3, alpha=0.6)
    ax.scatter(2, 1, s=260, facecolors="none", edgecolors=BLUE, lw=2.5, zorder=4)
    ax.annotate("one ring at (2, 1)\nfor both pairs", (2, 1), xytext=(42, -5),
                textcoords="offset points", color=BLUE, fontweight="bold")
    ax.set_xlim(-0.5, 5.6); ax.set_ylim(-0.45, 2.55)
    ax.set_title("One average cannot say which pair it came from")
    plt.show()


def draw_joined(rows):
    fig, ax = plt.subplots(figsize=(7.5, 2.2))
    for i, (name, v) in enumerate(rows):
        for j, x in enumerate(v):
            left = j + (0.3 if j > 1 else 0)
            _cell(ax, i, left, GREEN, 0.1 + 0.12 * x, f"{x:.0f}")
        ax.text(-0.2, i + 0.47, name, ha="right", va="center")
    ax.text(0.97, -0.25, "head 1", ha="center"); ax.text(3.27, -0.25, "head 2",
                                                         ha="center")
    ax.set_xlim(-2.2, 4.5); ax.set_ylim(len(rows), -0.7); ax.axis("off")
    ax.set_title("Two heads, placed end to end")
    plt.show()


def draw_cut():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3))
    toks = ["the", "river", "bank", "flooded"]
    for ax, gap, title in [(axes[0], 0, "one projection: (4, 8)"),
                           (axes[1], 0.6, "cut into 2 heads: (4, 2, 4)")]:
        for i in range(4):
            for j in range(8):
                _cell(ax, i, j + (gap if j > 3 else 0), GRAY, 0.18, f"{i},{j}",
                      size=8)
        ax.set_xlim(-0.1, 8.8); ax.set_ylim(4, -0.8); ax.set_aspect("equal")
        ax.set_yticks(np.arange(4) + 0.47); ax.set_yticklabels(toks, fontsize=9)
        ax.set_xticks([]); ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title)
    axes[1].text(2, -0.25, "head 1", ha="center")
    axes[1].text(6.6, -0.25, "head 2", ha="center")
    plt.tight_layout(); plt.show()


def draw_head_one(right, wrong):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    toks = ["the", "river", "bank", "flooded"]
    for ax, M, color, title in [
            (axes[0], right, GRAY, "cut, then transpose"),
            (axes[1], wrong, RED, "Mistake: one view")]:
        for i in range(4):
            for j in range(4):
                _cell(ax, i, j, color, 0.2, str(int(M[i][j])))
        _frame(ax, [f"row {i + 1}" for i in range(4)], [""] * 4, title,
               RED if color == RED else "black")
        names = toks if color == GRAY else ["the", "the", "river", "river"]
        ax.set_yticklabels(names)
    plt.tight_layout(); plt.show()


def draw_river(words, V, shares, rest, title, cut=(), leak=()):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    _board(ax, list(zip(words, V)), V[1], shares, rest, title, cut, leak)
    ax.set_xlim(-0.3, 3.1); ax.set_ylim(-0.3, 2.3)
    ax.set_xlabel("first number of the value"); ax.set_ylabel("second number")
    plt.show()


def draw_window(text_in, text_out):
    fig, ax = plt.subplots(figsize=(11, 1.7))
    for i, (a, b) in enumerate(zip(text_in, text_out)):
        for row, c in enumerate([a, b]):
            _cell(ax, row, i, GRAY, 0.15, "_" if c == " " else c)
    ax.set_xlim(-0.1, len(text_in)); ax.set_ylim(2, -0.1); ax.set_aspect("equal")
    ax.set_yticks([0.47, 1.47]); ax.set_yticklabels(["model reads", "must predict"])
    ax.set_xticks([]); ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("One training window: each column is one prediction")
    plt.show()


def draw_training(honest_loss, cheater_loss, honest_prefix, cheater_prefix, guess):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    n = range(1, len(honest_prefix) + 1)
    axes[0].plot(honest_loss, color="black", label="causal mask")
    axes[0].plot(cheater_loss, color=RED, label="no mask (leak)")
    axes[0].set_xlabel("training step"); axes[0].set_ylabel("training loss")
    axes[0].set_ylim(0, 3.2); axes[0].legend()
    axes[0].set_title("The cheating model has the lower curve", fontsize=10.5)
    axes[1].plot(n, honest_prefix, "o-", ms=4, color="black", label="causal mask")
    axes[1].plot(n, cheater_prefix, "o-", ms=4, color=RED, label="no mask")
    axes[1].axhline(guess, color="black", lw=1, ls=":", label="uniform guessing")
    axes[1].set_xlabel("characters of prefix the model is given")
    axes[1].set_ylabel("loss on the next character"); axes[1].legend(fontsize=9)
    axes[1].set_title("The honest test: the future is missing", fontsize=10.5)
    plt.tight_layout(); plt.show()


def draw_maps(maps, chars14):
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 6.8))
    ramp = plt.matplotlib.colors.LinearSegmentedColormap.from_list
    later = np.triu(np.ones((14, 14), bool), 1)
    names = [c if c != " " else "_" for c in chars14]
    for row, (w, name) in enumerate(zip(maps, ["masked", "unmasked"])):
        for head in range(4):
            ax = axes[row, head]
            for hide, color in [(later, ORANGE), (~later, RED)]:
                ax.imshow(np.ma.array(w[head], mask=hide),
                          cmap=ramp("a", ["white", color]), vmin=0, vmax=1)
            ax.set_title(f"{name}, head {head + 1}", fontsize=10)
            ax.set_xticks(range(14)); ax.set_xticklabels(names, fontsize=8)
            ax.set_yticks(range(14)); ax.set_yticklabels(names, fontsize=8)
    fig.suptitle("Orange: itself and earlier.  Red: the future.", fontsize=11)
    plt.tight_layout(h_pad=2.5); plt.show()


def draw_pad(masks, sentences, titles):
    fig, axes = plt.subplots(1, len(masks), figsize=(4.8 * len(masks), 4.1),
                             squeeze=False)
    for ax, m, words, title in zip(axes[0], masks, sentences, titles):
        for i in range(len(words)):
            for j in range(len(words)):
                ok = bool(m[i][j])
                _cell(ax, i, j, "#FFFFFF" if ok else GRAY, 1 if ok else 0.75,
                      "yes" if ok else "\u2212\u221e",
                      edge="black" if ok else None)
        _frame(ax, words, words, title)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            if tick.get_text() == "<pad>":
                tick.set_color(GRAY)
    plt.tight_layout(); plt.show()


def draw_meanings(Q, K, french, english):
    names = ["article", "cat", "black", "is", "sleep"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, M, rows, color, title in [
            (axes[0], Q, french, BLUE, "queries (French)"),
            (axes[1], K, english, TEAL, "keys (English)")]:
        for i in range(len(rows)):
            for j in range(5):
                _cell(ax, i, j, color, 0.04 + 0.25 * M[i][j], f"{M[i][j]:g}")
        _frame(ax, rows, names, title, color)
    plt.tight_layout(); plt.show()


def draw_rectangle(A, french, english):
    fig, ax = plt.subplots(figsize=(8.6, 5))
    for i in range(len(french)):
        for j in range(len(english)):
            if english[j] == "<pad>" and A[i][j] == 0:
                _cell(ax, i, j, GRAY, 0.75, "\u2212\u221e")
            else:
                _cell(ax, i, j, ORANGE, 0.06 + 0.7 * A[i][j], _n(A[i][j]))
    _frame(ax, french, english, "attention weights: 4 rows, 7 columns", ORANGE)
    plt.show()


def draw_reversed(letters):
    fig, ax = plt.subplots(figsize=(6, 1.8))
    for i, s in enumerate(letters):
        _cell(ax, 0, i, GRAY, 0.15, "ABCDEFGHIJ"[s])
        _cell(ax, 1, len(letters) - 1 - i, GRAY, 0.15, "abcdefghij"[s])
    ax.set_xlim(-0.1, len(letters)); ax.set_ylim(2, -0.1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([0.47, 1.47])
    ax.set_yticklabels(["source", "target"]); ax.tick_params(length=0)
    ax.set_title("The target is the source, reversed, in another alphabet")
    for side in ax.spines.values():
        side.set_visible(False)
    plt.show()


def draw_alignment(w):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "a", ["white", ORANGE])
    im = ax.imshow(w, cmap=cmap, vmin=0, vmax=1)
    ax.set_xlabel("source position (keys)")
    ax.set_ylabel("target position (queries)")
    ax.set_title("Learned alignment", color=ORANGE)
    fig.colorbar(im, fraction=0.046)
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One head, one average
#
# **Why now:** last week's head gives each word one row of weights. One row can hold one answer.
#
# Read "the dog slept because it was tired". For "it", a model needs two things.
#
# - Which noun does "it" stand for? The word is "dog".
# - What is said about it? The word is "tired".
#
# **Decide first.** The value of "dog" is (4, 0) and the value of "tired" is (0, 2). A head gives each half of its attention. What comes out?

# %%
# CORE: one head, half of its attention on each word.
v_dog = torch.tensor([4.0, 0.0])
v_tired = torch.tensor([0.0, 2.0])

one_head = 0.5 * v_dog + 0.5 * v_tired
print("one head, split attention :", one_head)

# %% [markdown]
# **Notice:** the result (2, 1) is the point halfway between the two values.
#
# **Decide first.** Another sentence has the values (0, 0) and (4, 2), again with half each. What comes out?

# %%
# CORE: a different pair of words, the same weights.
v_a, v_b = torch.tensor([0.0, 0.0]), torch.tensor([4.0, 2.0])
print("a different pair of words :", 0.5 * v_a + 0.5 * v_b)

# %%
# PICTURE: both pairs on one board, with one ring between them.
draw_two_pairs()

# %% [markdown]
# Two different situations gave the same answer. The next layer sees only that answer, so it cannot tell the pairs apart.
#
# The repair is a second **head**. A head is one complete attention with its own three matrices.
#
# Head 1 puts its attention on the first word, and head 2 on the second. Their outputs are placed **end to end**, not averaged.

# %%
# CORE: two heads, one word each, placed side by side.
two_heads = torch.cat([v_dog, v_tired])
others = torch.cat([v_a, v_b])
print("two heads, side by side   :", two_heads)
print("the other pair            :", others)

# %%
# PICTURE: the two joined outputs.
draw_joined([("dog, tired", two_heads.tolist()), ("other pair", others.tolist())])

# %% [markdown]
# **Notice:** now the two rows differ. Using several heads is called **multi-head attention**.
#
# The lesson page shows four heads that read the whole sentence. A head with no question for a word returns an even average. That is normal.
#
# Is a second head needed? Not always: with wide vectors one head can catch up. The practice notebook measures it.
#
# **Decide first.** A head mixes the values (4, 0) and (0, 2) with the weights 0.75 and 0.25. What comes out?

# %%
# CORE: a mix with unequal weights.
print(0.75 * v_dog + 0.25 * v_tired)

# %% [markdown]
# **Keep this.** One head gives each word one weighted average. Several heads ask several questions at once, and their answers stand side by side.
#
# ## 2. Cut into heads, and back
#
# **Why now:** eight heads with full-size vectors would cost eight times as much. So the size is shared out.
#
# The size of a word vector is written d_model. The number of heads is h. Each head works with vectors of size d_head, which is d_model divided by h.
#
# This d_head is last week's d_k, the number under the square root.
#
# **Decide first.** A model has d_model = 512 and 8 heads, as in the 2017 paper. How many numbers does each head work with? How many stand in a row after joining the 8 outputs?

# %%
# CORE: share the size among the heads.
d_head_paper = 512 // 8
print("each head works with      :", d_head_paper)
print("after joining the 8 heads :", 8 * d_head_paper)

# %% [markdown]
# ### Version A: a loop over heads
#
# The direct way: build h small copies of last week's `SelfAttention`. Run each one and join the outputs.

# %%
# CORE: one attention head, last week's module unchanged.
class Head(nn.Module):
    def __init__(self, d_model, d_head):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_head, bias=False)
        self.W_k = nn.Linear(d_model, d_head, bias=False)
        self.W_v = nn.Linear(d_model, d_head, bias=False)

    def forward(self, x):
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        return torch.softmax(scores, dim=-1) @ v

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `W_q`, `W_k`, `W_v` | The head's own three matrices. |
# | `q, k, v = ...` | The three views of every token. |
# | `scores = ...` | Every query with every key, divided by the square root of d_head. |
# | `torch.softmax(...) @ v` | Share out each row, then mix the values. |

# %%
# CORE: h heads in a loop, then join and mix.
class MultiHeadLoop(nn.Module):
    def __init__(self, d_model, h):
        super().__init__()
        self.heads = nn.ModuleList([Head(d_model, d_model // h) for _ in range(h)])
        self.W_o = nn.Linear(d_model, d_model, bias=False)   # the output projection

    def forward(self, x):
        outs = [head(x) for head in self.heads]          # h of (batch, n, d_head)
        return self.W_o(torch.cat(outs, dim=-1))         # (batch, n, d_model)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `nn.ModuleList([...])` | A list of h heads that PyTorch can train. |
# | `W_o` | The **output projection**, one more learned matrix. |
# | `outs = [...]` | Run every head on the same input. |
# | `torch.cat(outs, dim=-1)` | **Concatenate**: place the outputs end to end. |

# %%
# CORE: run it on 3 sentences of 4 tokens, with d_model = 8 and 2 heads.
x = torch.randn(3, 4, 8)
loop = MultiHeadLoop(d_model=8, h=2)
print("one head gives  :", tuple(loop.heads[0](x).shape))
print("joined and mixed:", tuple(loop(x).shape))

# %% [markdown]
# **Notice:** the output has the shape of the input. So layers can be stacked in week 20.
#
# Why `W_o`? After joining, columns 0 to 3 hold only what head 1 found. `W_o` mixes all columns, so later layers can use the findings together.
#
# ### Version B: one big projection, then a cut
#
# A Python loop is slow on a GPU. But h matrices side by side are one matrix of d_model by d_model. So we project once, then **cut** the result into heads.

# %%
# CORE: step 1, project once with one 8 x 8 matrix.
batch, n, d_model, h = 3, 4, 8, 2
d_head = d_model // h
W_q = nn.Linear(d_model, d_model, bias=False)

q = W_q(x)
print("1. project                 ", tuple(q.shape))

# %% [markdown]
# **Notice:** every column is made from the whole of x. A head does not read its own slice of x.

# %%
# CORE: step 2, read the last axis as h groups.
q = q.view(batch, n, h, d_head)
print("2. cut the last axis       ", tuple(q.shape), " (batch, n, heads, d_head)")

# %%
# PICTURE: the cut moves no number. Each cell shows row, column.
draw_cut()

# %% [markdown]
# **Notice:** `view` moves no number. It only reads the same numbers as groups.
#
# Matrix multiplication works on the **last two** axes. It treats the axes before them as a batch. We want one table of n by n scores for each head.

# %%
# CORE: step 3, move the head axis in front of the token axis.
q = q.transpose(1, 2)
print("3. bring heads to the front", tuple(q.shape), " (batch, heads, n, d_head)")

# %% [markdown]
# **Notice:** `n` and `d_head` are now last. So a head is one more batch axis.
#
# ### A mistake that raises no error
#
# A tempting shortcut goes from step 1 to step 3 with a single `view`. To check it, we fill a grid with numbers that show their origin.

# %%
# CORE: each entry is 10 * token + column.
label = (10 * torch.arange(4)[:, None] + torch.arange(8)[None, :])[None]   # (1, 4, 8)
right = label.view(1, 4, 2, 4).transpose(1, 2)
wrong = label.view(1, 2, 4, 4)
print("same shape:", tuple(right.shape), tuple(wrong.shape))

# %%
# CORE: what does the first head hold in each version?
print("right, head 1 (columns 0-3 of tokens 0, 1, 2, 3):")
print(right[0, 0])
print("wrong, head 1 (both halves of tokens 0 and 1 only):")
print(wrong[0, 0])

# %%
# PICTURE: the first head, right and wrong.
draw_head_one(right[0, 0].tolist(), wrong[0, 0].tolist())

# %% [markdown]
# **Notice:** in the wrong version, head 1 never sees "bank" or "flooded". No error is raised.
#
# A model trained this way only does a little worse. That makes the bug hard to find.
#
# ### The batched module
#
# It also has a slot for a causal mask. Section 3 explains that slot.

# %%
# CORE: multi-head attention with one projection, a cut and a join.
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, max_len=64, causal=False):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by the number of heads"
        self.h, self.d_head, self.causal = h, d_model // h, causal
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        # True on and below the diagonal: token i may look at tokens 0..i
        self.register_buffer("mask",
                             torch.tril(torch.ones(max_len, max_len, dtype=torch.bool)))

    def split(self, t):                  # (batch, n, d_model) -> (batch, h, n, d_head)
        b, n, _ = t.shape
        return t.view(b, n, self.h, self.d_head).transpose(1, 2)

    def forward(self, x, return_weights=False):
        b, n, d = x.shape
        q, k = self.split(self.W_q(x)), self.split(self.W_k(x))
        v = self.split(self.W_v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)    # (batch, h, n, n)
        if self.causal:
            scores = scores.masked_fill(~self.mask[:n, :n], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        z = weights @ v                                              # (b, h, n, d_head)
        z = z.transpose(1, 2).reshape(b, n, d)                       # (b, n, d_model)
        out = self.W_o(z)
        return (out, weights) if return_weights else out

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `assert d_model % h == 0` | The size must divide evenly among the heads. |
# | four `nn.Linear` | The matrices for queries, keys, values and output. |
# | `register_buffer("mask", ...)` | Stores the triangle of section 3. |
# | `split` | Cut, then transpose, on the way in. |
# | `scores = ...` | One n by n table for each head. |
# | `if self.causal` | Forbids later tokens (section 3). |
# | `z.transpose(1, 2).reshape(...)` | Transpose, then join, on the way out. |
# | `self.W_o(z)` | Mix the heads. |

# %% [markdown]
# ### Are the two versions the same?
#
# `nn.Linear` stores its matrix as (out, in). So stacking heads side by side means joining along axis 0.
#
# `getattr(head, "W_q")` is the same as `head.W_q`. It fetches a part by its name as text, so one loop can copy all three matrices.

# %%
# CORE: copy the weights of the loop version, then compare.
fast = MultiHeadAttention(d_model=8, h=2)
with torch.no_grad():
    for name in ["W_q", "W_k", "W_v"]:
        stacked = torch.cat([getattr(head, name).weight for head in loop.heads], dim=0)
        getattr(fast, name).weight.copy_(stacked)
    fast.W_o.weight.copy_(loop.W_o.weight)

print("loop and batched versions agree:", torch.allclose(loop(x), fast(x), atol=1e-6))

# %% [markdown]
# **Notice:** the two versions give the same output.
#
# **Decide first.** Do more heads cost more parameters?

# %%
# CORE: count the parameters for 1, 2, 4 and 8 heads.
for heads in [1, 2, 4, 8]:
    m = MultiHeadAttention(d_model=64, h=heads)
    total = sum(p.numel() for p in m.parameters())
    print(f"{heads} heads of size {64 // heads:2d}: {total:,} parameters")

# %% [markdown]
# **Notice:** the count is always four matrices of 64 by 64. The number of heads does not appear in it.
#
# Heads divide the vector of a token into parts. They decide how many patterns you get, and how wide each one is.
#
# **Decide first.** d_model is 12 and there are 3 heads. A batch has 32 sentences of 5 tokens. What shape do the scores have?

# %%
# CORE: the shape of the scores.
with torch.random.fork_rng():                 # leave the random numbers as they were
    layer = MultiHeadAttention(12, 3)
_, w = layer(torch.zeros(32, 5, 12), return_weights=True)
print(tuple(w.shape), " (batch, heads, n, n)")

# %% [markdown]
# **Keep this.** Cut, then transpose, on the way in. Transpose, then join, on the way out. The number of heads adds no parameter.
#
# ## 3. The causal mask: no reading ahead
#
# **Why now:** the task since week 12 is to predict the next token. Attention lets a word read the token it must predict.
#
# One pass over "the river bank flooded" makes four predictions.
#
# | Position | May read | Must predict |
# |---|---|---|
# | 0 | the | river |
# | 1 | the river | bank |
# | 2 | the river bank | flooded |
# | 3 | the river bank flooded | the next word |
#
# **Decide first.** Position 1 must predict "bank". Attention lets it look at every position. Which word stands at position 2?

# %%
# CORE: last week's four words and three matrices.
words = ["the", "river", "bank", "flooded"]
vec = {"the": [0.10, 0.05], "river": [2.20, 0.30], "bank": [1.10, 1.10],
       "flooded": [1.50, -0.50], "loan": [0.45, 2.30]}
Wq = np.array([[1, 1], [1, 0]])
Wk = np.array([[1, -0.5], [0, -1]])
Wv = np.array([[1, 0.5], [0, 1]])
X = np.array([vec[w] for w in words])

# %% [markdown]
# **Notice:** the answer "bank" stands at position 2. A model that reads it would learn to copy, not to predict.

# %%
# CORE: softmax and the scores, as last week.
def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

V = X @ Wv
S = (X @ Wq) @ (X @ Wk).T / np.sqrt(2)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `def softmax(s)` | Turns each row of scores into shares. |
# | `V = X @ Wv` | The values. |
# | `S = ...` | Queries times keys, divided by the square root of 2. |

# %%
# PICTURE: the four values as pegs. The ring is "river".
draw_river(words, V, None, None, "the values of the four words")

# %%
# CORE: without a mask, share out every row.
A_open = softmax(S)
later = np.triu(A_open, 1).sum(axis=1)     # keep only the cells to the right
print(A_open)
print("share that goes to later words:", later)

# %% [markdown]
# **Notice:** "the" takes 0.77 of its attention from later words. The last word has no later word.

# %%
# PICTURE: scores, and weights without a mask. Red: from the future.
draw_grids([(S, "scores (row asks)", VIOLET, {}),
            (A_open, "weights without a mask", ORANGE, {"leak": True})], words)

# %%
# CORE: river's new vector without a mask.
z_open = A_open[1] @ V
print("river without a mask:", z_open)

# %%
# PICTURE: the thick red band goes to "flooded", a later word.
draw_river(words, V, A_open[1], z_open, "Mistake: river reads the future",
           leak=(2, 3))

# %% [markdown]
# ### The mask
#
# The score of word i with word j is written s. For every later word j, set s to minus infinity before the softmax. Minus infinity is written −∞.
#
# $$s_{ij} \leftarrow -\infty \quad \text{for } j > i \qquad e^{-\infty} = 0$$

# %%
# CORE: forbid every cell to the right of the diagonal.
allowed = np.tril(np.ones((4, 4), dtype=bool))
S_masked = np.where(allowed, S, -np.inf)
print(S_masked)

# %% [markdown]
# **Notice:** the row of river keeps two scores, 0.02 and 1.71.
#
# **Decide first.** Which two weights does river get from the scores 0.02 and 1.71?

# %%
# CORE: softmax for river, one move at a time.
powers = np.exp(S_masked[1])
print("e to each score:", powers)
print("total          :", round(powers.sum(), 2))
print("weights        :", powers / powers.sum())

# %% [markdown]
# **Notice:** the forbidden cells give e^−∞ = 0. So the weights are 0.16 and 0.84.

# %%
# CORE: all rows at once.
A_mask = softmax(S_masked)
print(A_mask)
print("row sums:", A_mask.sum(axis=1))

# %%
# PICTURE: the masked scores and weights. Gray: forbidden.
draw_grids([(S_masked, "scores with the mask", VIOLET, {"allowed": allowed}),
            (A_mask, "weights with the mask", ORANGE, {"allowed": allowed})], words)

# %% [markdown]
# **Notice:** every row still adds up to 1. "the" sees only itself.

# %%
# CORE: river's new vector with the mask.
z_mask = A_mask[1] @ V
print("river with the mask:", z_mask)

# %%
# PICTURE: the bands to later words are cut (dotted).
draw_river(words, V, A_mask[1], z_mask, "river reads only the past", cut=(2, 3))

# %% [markdown]
# ### The test of an honest mask
#
# **Decide first.** Replace "flooded" by "loan", a later word. Does river's new vector move, with the mask and without it?

# %%
# CORE: change a later word and look at river again.
X_loan = np.array([vec[w] for w in ["the", "river", "bank", "loan"]])
S_loan = (X_loan @ Wq) @ (X_loan @ Wk).T / np.sqrt(2)
V_loan = X_loan @ Wv
with_mask = softmax(np.where(allowed, S_loan, -np.inf)) @ V_loan
print("with the mask :", z_mask, "->", with_mask[1])
print("without a mask:", z_open, "->", (softmax(S_loan) @ V_loan)[1])

# %% [markdown]
# **Notice:** with the mask, river's vector does not move. Without the mask it does.
#
# ### Why −∞, and why before the softmax
#
# Zero is not enough as a score, because e^0 is 1. A mistake is to share out first and erase the future afterwards.

# %%
# CORE: the mistake, mask after the softmax.
late = A_open * allowed
print(late)
print("row sums:", late.sum(axis=1))

# %%
# PICTURE: the wrong order and the right order.
draw_grids([(late, "Mistake: mask after softmax", RED, {"allowed": allowed}),
            (A_mask, "fixed: mask before softmax", ORANGE, {"allowed": allowed})],
           words)

# %% [markdown]
# **Notice:** the rows add up to 0.23, 0.39, 0.60 and 1.00. River gets 0.06 and 0.33, not 0.16 and 0.84.
#
# The forbidden scores had their part in the total. So they still change the allowed weights.
#
# ### A larger case in PyTorch

# %%
# CORE: a made-up table of scores, and the mask.
scores = torch.tensor([[1.0, 2.0, 0.5, 3.0],
                       [0.2, 1.0, 1.5, 0.1],
                       [2.0, 0.3, 1.0, 0.7],
                       [0.5, 0.5, 0.5, 0.5]])
allowed_t = torch.tril(torch.ones(4, 4, dtype=torch.bool))

# %%
# PICTURE: the made-up scores.
draw_grids([(scores.numpy(), "made-up scores", VIOLET, {})], ["0", "1", "2", "3"])

# %%
# CORE: masked_fill writes -inf where a pair is forbidden.
masked = scores.masked_fill(~allowed_t, float("-inf"))
print("allowed:\n", allowed_t.int())
print("masked scores:\n", masked)
print("weights:\n", torch.softmax(masked, dim=-1))

# %% [markdown]
# **Notice:** row 0 can only look at itself, so its weight is 1. Row 3 is the last token and may look everywhere.

# %%
# CORE: the two orders, compared by their row sums.
late_t = torch.softmax(scores, dim=-1) * allowed_t
print("zeroed after softmax, row sums:", late_t.sum(-1))
print("masked before softmax, row sums:", torch.softmax(masked, dim=-1).sum(-1))

# %% [markdown]
# ### A buffer, not a parameter
#
# The module stored the mask with `register_buffer`. A buffer moves with the model, to a GPU or a saved file. The optimizer never changes it, which is right for a constant.

# %%
# CORE: list the parameters and the buffers.
causal = MultiHeadAttention(d_model=8, h=2, causal=True)
print("parameters:", [name for name, _ in causal.named_parameters()])
print("buffers   :", [name for name, _ in causal.named_buffers()])

# %% [markdown]
# **Notice:** the mask is not in the list of parameters.

# %%
# CORE: check against PyTorch with its is_causal switch.
q, k = causal.split(causal.W_q(x)), causal.split(causal.W_k(x))
v = causal.split(causal.W_v(x))
reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
reference = causal.W_o(reference.transpose(1, 2).reshape(3, 4, 8))
print("matches PyTorch with is_causal=True:",
      torch.allclose(causal(x), reference, atol=1e-6))

# %% [markdown]
# **Notice:** `is_causal=True` applies the same mask.
#
# **Decide first.** We change the last token. Which outputs move, with and without the mask?

# %%
# CORE: change a later token, then measure the change at each position.
x2 = x.clone()
x2[:, -1] = torch.randn(3, 8)
for name, layer in [("no mask", fast), ("causal mask", causal)]:
    change = (layer(x) - layer(x2)).abs().amax(dim=(0, 2))
    print(f"{name:12s} largest change at each position:",
          [round(c, 3) for c in change.tolist()])

# %% [markdown]
# **Notice:** with the mask, positions 0, 1 and 2 did not change at all.
#
# So the output at position i is what the model would compute if the text stopped there. One pass over n tokens gives n honest predictions. For 1,000 tokens, that is 1,000 training signals.
#
# ### What happens if the model can cheat
#
# We train one tiny character model twice, with the causal mask and without it. The task is to predict the next character of a small made-up text.
#
# Two ideas come from the next weeks. A learned vector for each **position** (week 19). A small network on each token, with shortcut connections (weeks 11 and 20).

# %%
# CORE: 600 short sentences built from small word lists.
import random
random.seed(0)
animals = ["cat", "dog", "fox", "hen", "owl"]
places = ["barn", "hill", "lake", "wood"]
verbs = ["sat by", "ran to", "hid in", "came from"]
text = " ".join(f"the {random.choice(animals)} {random.choice(verbs)} "
                f"the {random.choice(places)}." for _ in range(600))

# %%
# CORE: turn each character into a number. Keep the end for testing.
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
train, val = data[:-2000], data[-2000:]
print(len(text), "characters,", len(chars), "distinct")
print(text[:120])

# %%
# PICTURE: the first window of the text. The target is one step later.
draw_window(text[:24], text[1:25])

# %%
# CORE: random windows of 24 characters, with their targets.
CONTEXT = 24

def get_batch(source, batch=32):
    starts = torch.randint(0, len(source) - CONTEXT - 1, (batch,))
    inputs = torch.stack([source[s:s + CONTEXT] for s in starts])
    targets = torch.stack([source[s + 1:s + CONTEXT + 1] for s in starts])
    return inputs, targets

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `starts` | 32 random places in the text. |
# | `inputs` | 24 characters from each place. |
# | `targets` | The same text, one step later. |

# %%
# CORE: the tiny language model.
class TinyLM(nn.Module):
    def __init__(self, causal, d=48, h=4):
        super().__init__()
        self.tok = nn.Embedding(len(chars), d)
        self.pos = nn.Embedding(CONTEXT, d)
        self.attn = MultiHeadAttention(d, h, max_len=CONTEXT, causal=causal)
        # nn.GELU() is a smooth form of ReLU. Week 20 looks at it.
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.out = nn.Linear(d, len(chars))

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return self.out(x)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `tok`, `pos` | A vector for the character and one for its position. |
# | `attn` | Our multi-head attention, masked or not. |
# | `mlp` | A small network on each token. |
# | `x = x + ...` | A shortcut: add the result to the input. |
# | `out` | One score for each possible next character. |

# %%
# CORE: the training function. Both models get the same seed.
def train_model(causal, steps=500):
    torch.manual_seed(1)
    model = TinyLM(causal)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    history = []
    for step in range(steps):
        inputs, targets = get_batch(train)
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
    return model, history

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.manual_seed(1)` | Same start and same batches for both models. |
# | `model = TinyLM(causal)` | A new model. |
# | `get_batch(train)` | New windows at every step. |
# | `F.cross_entropy` | The loss on the next character, at all 24 positions. |
# | `.flatten(0, 1)` | Joins axes 0 and 1 (week 10), because the loss wants one row of scores for each character. So (32, 24, 22) becomes (768, 22), and `targets.flatten()` becomes one list of 768 targets. |
# | `zero_grad`, `backward`, `step` | Turn the knobs. |

# %%
# CORE: train twice, with the mask and without it.
honest, honest_loss = train_model(causal=True)
cheater, cheater_loss = train_model(causal=False)
print(f"final training loss   with mask: {np.mean(honest_loss[-50:]):.3f}"
      f"   without mask: {np.mean(cheater_loss[-50:]):.3f}")

# %% [markdown]
# **Notice:** judged by training loss, the model without a mask looks far better.
#
# Now both models continue a text whose future does not exist yet.

# %%
# CORE: write text one character at a time.
@torch.no_grad()
def generate(model, prompt, length=90):
    torch.manual_seed(0)
    ids = [stoi[c] for c in prompt]
    for _ in range(length):
        context = torch.tensor([ids[-CONTEXT:]])
        probs = torch.softmax(model(context)[0, -1], dim=-1)   # the last position
        ids.append(torch.multinomial(probs, 1).item())
    return "".join(chars[i] for i in ids)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `ids[-CONTEXT:]` | The last 24 characters written so far. |
# | `model(context)[0, -1]` | Only the last position predicts something new. |
# | `torch.multinomial` | Picks a character by its chances. |

# %%
# CORE: the same start for both models.
print("with mask    :", generate(honest, "the fox "))
print("without mask :", generate(cheater, "the fox "))

# %% [markdown]
# **Notice:** the masked model writes recognizable sentences. The other one writes strings such as "rarararara".
#
# In training it learned one trick: copy the token on the right. When it generates, there is no token on the right.
#
# ### Measure it
#
# We cut held-out text after t characters, for every t. Then we score the prediction made at the cut.

# %%
# CORE: the loss on the next character, for every prefix length.
@torch.no_grad()
def loss_by_prefix(model):
    torch.manual_seed(5)
    inputs, targets = get_batch(val, 800)
    return [F.cross_entropy(model(inputs[:, :t])[:, -1], targets[:, t - 1]).item()
            for t in range(1, CONTEXT + 1)]

honest_prefix, cheater_prefix = loss_by_prefix(honest), loss_by_prefix(cheater)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.manual_seed(5)` | Both models get the same test windows. |
# | `inputs[:, :t]` | Keep t characters. The future is really gone. |
# | `[:, -1]` | The prediction made at the cut. |

# %%
# PICTURE: training loss, and the honest test.
draw_training(honest_loss, cheater_loss, honest_prefix, cheater_prefix,
              math.log(len(chars)))

# %%
# CORE: the numbers behind the right-hand picture.
print(f"prefix 1 to {CONTEXT - 1}, average: with mask "
      f"{np.mean(honest_prefix[:-1]):.2f}   without {np.mean(cheater_prefix[:-1]):.2f}")
print(f"prefix of {CONTEXT} characters : with mask "
      f"{honest_prefix[-1]:.2f}   without {cheater_prefix[-1]:.2f}")

# %% [markdown]
# **Notice:** for shorter prefixes, the model without a mask is worse than random guessing. It is confidently wrong.
#
# At the full window it is fine. Only the last position has its next token outside the input. So only that position had to learn to predict.
#
# Without the mask, a window of 24 characters gives **one** honest training signal. With the mask it gives **24**. A training loss near zero on ordinary text means: look for a leak.
#
# How does the cheater do it? Look at the attention weights of all four heads.

# %%
# CORE: the weights of both models for the same 14 characters.
sample = data[:14][None]
maps = []
for model in [honest, cheater]:
    emb = model.tok(sample) + model.pos(torch.arange(sample.shape[1]))
    _, w = model.attn(emb, return_weights=True)
    maps.append(w[0].detach().numpy())

# %%
# PICTURE: top row masked, bottom row unmasked.
draw_maps(maps, text[:14])

# %% [markdown]
# **Notice:** in the top row, nothing lies above the diagonal. In the bottom row, find the red line one step **above** it.
#
# That line means "look one to the right". Gradient descent learned the cheat, because nothing forbade it.
#
# **Keep this.** The causal mask sets the scores of later tokens to minus infinity before the softmax. Then every position is an honest prediction of its next token.
#
# ## 4. Padding masks
#
# **Why now:** a batch is a rectangle, and sentences have different lengths. Short ones are filled up with a `<pad>` token.
#
# Nobody should attend to padding. A pair is allowed only if **both** masks allow it.
#
# **Decide first.** The sentences are "the river bank flooded" and "it rained" plus two `<pad>`. How many of the 16 pairs of each are allowed?

# %%
# CORE: the three masks for a batch of two sentences.
lengths = torch.tensor([4, 2])
real = torch.arange(4)[None, :] < lengths[:, None]          # (batch, n)
causal_mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))
allowed_pairs = real[:, None, None, :] & causal_mask        # (batch, 1, n, n)
print("allowed pairs:", allowed_pairs.sum(dim=(1, 2, 3)).tolist())

# %% [markdown]
# **Line by line**
#
# | Code | What it does | Shape |
# |---|---|---|
# | `torch.arange(4)[None, :] < lengths[:, None]` | Which tokens are real. | (batch, n) |
# | `torch.tril(...)` | The causal triangle. | (n, n) |
# | `real[:, None, None, :] & causal_mask` | Both masks, shared by all heads. | (batch, 1, n, n) |
# | `.sum(dim=(1, 2, 3))` | Count the allowed pairs of each sentence. | (batch,) |
#
# `None` inserts an axis of size 1. Broadcasting then stretches it over heads and queries.

# %%
# PICTURE: the allowed pairs of both sentences.
draw_pad([allowed_pairs[0, 0], allowed_pairs[1, 0]],
         [["the", "river", "bank", "flooded"], ["it", "rained", "<pad>", "<pad>"]],
         ["4 real tokens: 10 pairs", "2 real tokens: 7 pairs"])

# %% [markdown]
# **Notice:** the padding columns are forbidden in the second sentence only.
#
# **Decide first.** A sentence has 3 real tokens and 1 padding token at the end. How many pairs do both masks allow?

# %%
# CORE: count the pairs for 3 real tokens.
three = (torch.arange(4) < 3)[None, :] & causal_mask
print("allowed pairs:", int(three.sum()), "  by row:", three.sum(dim=1).tolist())

# %% [markdown]
# ### The masks inside softmax

# %%
# CORE: three sentences with 4, 2 and 3 real tokens.
lengths = torch.tensor([4, 2, 3])
real = torch.arange(4)[None, :] < lengths[:, None]
print("real tokens:\n", real.int())

# %%
# PICTURE: the padding mask of each sentence, before the causal mask.
draw_pad([row[None, :].expand(4, 4) for row in real], [["0", "1", "2", "3"]] * 3,
         ["4 real", "2 real", "3 real"])

# %%
# CORE: the padding mask applied to random scores.
scores = torch.randn(3, 2, 4, 4)                     # (batch, heads, n, n)
pad_mask = real[:, None, None, :]                    # (batch, 1, 1, n)
weights = torch.softmax(scores.masked_fill(~pad_mask, float("-inf")), dim=-1)
print("sentence 1 (2 real tokens), head 0:\n", weights[1, 0])

# %% [markdown]
# **Notice:** the last two columns are zero. Sentences are counted from 0 here.

# %%
# CORE: combine the padding mask with the causal mask.
both = pad_mask & torch.tril(torch.ones(4, 4, dtype=torch.bool))   # (b, 1, n, n)
print("sentence 1, both masks:\n", both[1, 0].int())

# %% [markdown]
# The loss at padded positions is left out too.
#
# ### A trap: a row with nothing allowed
#
# Softmax of only minus infinities returns `nan`. That happens with padding on the **left** and a causal mask.

# %%
# CORE: the first token is padding.
left_padded = torch.tensor([False, True, True])
m = left_padded[None, :] & torch.tril(torch.ones(3, 3, dtype=torch.bool))
print(torch.softmax(torch.zeros(3, 3).masked_fill(~m, float("-inf")), dim=-1))

# %% [markdown]
# **Notice:** row 0 is all `nan`. Libraries let each token attend to itself, or replace such rows. Their outputs are ignored anyway.
#
# **Keep this.** A padding mask hides filler tokens, and it depends on the data. The causal mask depends only on the positions.
#
# ## 5. Cross-attention
#
# **Why now:** a translator reads one sentence and writes another. The word being written must look at the sentence being read.
#
# In **cross-attention**, the queries come from one sequence. The keys and values come from another. The sequence that is written is the target, and the one that is read is the source.
#
# $$Q = X_{\text{target}} W_Q \qquad K = X_{\text{source}} W_K \qquad V = X_{\text{source}} W_V$$
#
# **Decide first.** Four French words ask. Five English words are read. How many scores are there, and how many new vectors come out?
#
# The vectors below are placed by hand on five meanings: article, cat, black, is, sleep. The English sentence also has two padding tokens.

# %%
# CORE: keys for the English words.
EN = ["the", "black", "cat", "is", "sleeping", "<pad>", "<pad>"]
KEY = np.array([[2, 0, 0, 0, 0], [0, 0.3, 2, 0, 0], [0, 2, 0.2, 0, 0],
                [0.2, 0, 0, 1.6, 0.6], [0, 0.2, 0, 0.6, 2],
                [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])

# %%
# CORE: queries for the French words.
FR = ["le", "chat", "noir", "dort"]
QRY = np.array([[2, 0.2, 0, 0, 0], [0.2, 2, 0.4, 0, 0],
                [0, 0.4, 2, 0, 0], [0, 0.2, 0, 1.2, 1.8]])

# %%
# PICTURE: the hand-placed vectors.
draw_meanings(QRY, KEY, FR, EN)

# %%
# CORE: every French query with every English key.
S_cross = QRY @ KEY.T
print("shape:", S_cross.shape)
print("scores of chat with the 5 words:", S_cross[1, :5])

# %% [markdown]
# **Notice:** "chat" scores highest with "cat". The 4 × 5 real words give 20 scores, and padding adds 8 more.

# %%
# CORE: hide the padding columns, then share out each row.
real_en = np.array([w != "<pad>" for w in EN])
A_cross = softmax(np.where(real_en, S_cross, -np.inf))
for i, word in enumerate(FR):
    j = A_cross[i].argmax()
    print(f"{word:>5} -> {EN[j]:<9} {A_cross[i, j]:.2f}")
print("dort also gives 'is':", round(A_cross[3, 3], 2))

# %%
# PICTURE: the rectangle of weights.
draw_rectangle(A_cross, FR, EN)

# %% [markdown]
# **Notice:** the bright cells of "chat" and "noir" cross over. English puts the adjective first and French puts it second.
#
# "dort" spreads over "is" and "sleeping", because English uses two words. There is one row, so one new vector, for each French word.

# %%
# CORE: without the padding mask, and with flatter weights.
A_flat = softmax(0.25 * S_cross)          # sharpness 0.25, no mask
print("le gives to padding:", round(A_flat[0, 5:].sum(), 2))

# %% [markdown]
# **Notice:** without the mask, attention is wasted on tokens that mean nothing.
#
# ### Cross-attention as a module

# %%
# CORE: queries from x, keys and values from context. One head.
class CrossAttention(nn.Module):
    def __init__(self, d_x, d_context, d_k):
        super().__init__()
        self.W_q = nn.Linear(d_x, d_k, bias=False)
        self.W_k = nn.Linear(d_context, d_k, bias=False)
        self.W_v = nn.Linear(d_context, d_k, bias=False)

    def forward(self, x, context):
        q, k, v = self.W_q(x), self.W_k(context), self.W_v(context)
        w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1]), dim=-1)
        return w @ v, w

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `d_x`, `d_context` | The two sequences may have different vector sizes. |
# | `self.W_q(x)` | Queries from the target. |
# | `self.W_k(context)`, `self.W_v(context)` | Keys and values from the source. |
# | `w @ v` | One mix for each target token. |

# %%
# CORE: 4 target tokens ask 7 source tokens.
cross = CrossAttention(d_x=8, d_context=12, d_k=6)
target, source = torch.randn(1, 4, 8), torch.randn(1, 7, 12)
z, w = cross(target, source)
print("target:", tuple(target.shape), " source:", tuple(source.shape))
print("weights:", tuple(w.shape), "  output:", tuple(z.shape))

# %% [markdown]
# **Notice:** m target tokens and n source tokens give an m × n rectangle. The output has m rows.
#
# No causal mask is needed on the source, because it is given in full. The self-attention over the target still needs one.
#
# Week 20 shows all three kinds of attention in one model. Week 40 uses this mechanism for images and audio.
#
# **Decide first.** The source has 9 tokens and the target has 6. What shape are the weights, and how many rows has the output?

# %%
# CORE: check the shapes.
z, w = cross(torch.zeros(1, 6, 8), torch.zeros(1, 9, 12))
print("weights:", tuple(w.shape), "  output:", tuple(z.shape))

# %% [markdown]
# ### Watch cross-attention learn an alignment
#
# A toy translation task. The source is 6 letters. The target is the same sequence **reversed**, in another alphabet.
#
# Letter i becomes symbol i. So target position t must look at source position 5 − t.

# %%
# CORE: a toy translator. Queries from target positions, keys from the source.
class ToyTranslator(nn.Module):
    def __init__(self, vocab=10, n=6, d=32):
        super().__init__()
        self.src = nn.Embedding(vocab, d)
        self.src_pos, self.tgt_pos = nn.Embedding(n, d), nn.Embedding(n, d)
        self.cross = CrossAttention(d, d, d)
        self.out = nn.Linear(d, vocab)
        self.n = n

    def forward(self, src):
        positions = torch.arange(self.n)
        context = self.src(src) + self.src_pos(positions)
        queries = self.tgt_pos(positions).expand(src.shape[0], -1, -1)
        z, w = self.cross(queries, context)
        return self.out(z), w

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `src`, `src_pos` | A vector for each source letter and its place. |
# | `tgt_pos` | A query start for each target place. |
# | `self.cross(queries, context)` | The target places look at the source. |
# | `self.out(z)` | 10 scores for each target place. |

# %%
# PICTURE: one example of the task, with its reversed target.
draw_reversed([3, 1, 4, 1, 5, 9])

# %%
# CORE: a new model, with its own seed.
torch.manual_seed(0)
toy = ToyTranslator()
opt = torch.optim.Adam(toy.parameters(), lr=5e-3)

# %%
# CORE: 401 training steps, 64 new examples each.
for step in range(401):
    src = torch.randint(0, 10, (64, 6))
    logits, w = toy(src)
    loss = F.cross_entropy(logits.flatten(0, 1), src.flip(1).flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        acc = (logits.argmax(-1) == src.flip(1)).float().mean().item()
        print(f"step {step:3d}   loss {loss.item():.3f}   accuracy {acc:.2f}")

# %%
# PICTURE: the weights of the first example.
draw_alignment(w[0].detach().numpy())

# %% [markdown]
# **Notice:** the weights form the reversed diagonal. Nobody supplied the alignment. It was the way to lower the loss.
#
# **Keep this.** Cross-attention takes its queries from the sequence being written. Its keys and values come from the sequence being read. Each word that asks gets one row of the rectangle.
#
# ## Common confusions
#
# | Belief | What is true |
# |---|---|
# | More heads means more parameters. | It is 4 × d_model² for any h. For 512 that is 1,048,576. |
# | Each head is given a job. | Nobody gives jobs. Training decides. |
# | Each head reads its own slice of the embedding. | The cut comes after the projection. |
# | The mask is only for training. | The model was trained with it, so it stays. |
# | The mask goes on after the softmax. | Then rows add up to 0.23, 0.39, 0.60 and 1.00. |
# | The output of cross-attention is as long as the source. | It is as long as the target. |
#
# ## Recap: the page to keep
#
# Shapes for a batch (b, n, d_model) with h heads:
#
# | Step | Shape |
# |---|---|
# | project | (b, n, d_model) |
# | cut | (b, n, h, d_head) |
# | transpose | (b, h, n, d_head) |
# | scores | (b, h, n, n) |
# | mask, then softmax | (b, h, n, n) |
# | mix | (b, h, n, d_head) |
# | transpose and join | (b, n, d_model) |
# | output projection | (b, n, d_model) |
#
# - One head produces one weighted average per token. Several heads keep several separate findings.
# - Splitting is `view` then `transpose`. Joining is `transpose` then `reshape`.
# - The causal mask writes minus infinity over the future **before** the softmax.
# - A model that can see the future gets a fine training loss and is useless.
# - Padding masks hide filler keys. Cross-attention takes queries from one sequence, keys and values from another.
#
# **Next:** the practice notebook, where you write each of these pieces yourself.
