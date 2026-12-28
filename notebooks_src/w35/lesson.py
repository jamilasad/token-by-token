# %% [markdown]
# # Week 35 · Long context and alternative architectures
#
# A model must read a whole book. **Does it have to compare every word with every other word?**
#
# In week 17 attention filled a square table of scores, $n$ tokens by $n$ tokens.
# This week we watch that table change.
#
# **What we build**
#
# 1. The bill: count the pairs and time them.
# 2. Windows: fill only some cells, and follow news through layers.
# 3. Linear attention: never make the table.
# 4. A long window is not the same as good reading.
# 5. A running state, with a gate that decides what to keep.
# 6. A toy masked diffusion model that fills in a sentence in rounds.
# 7. The trade-offs side by side.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Colors in the pictures of attention**
#
# | Color | Meaning |
# |---|---|
# | Amber | computed directly, and the important token |
# | Blue | reached through other layers |
# | Rose | full attention, its cost, and what does not fit |
# | Green | the running state, and linear cost |
# | Gray | not computed |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Attention** (week 17): each token takes a weighted average of values. The weights come from scores.
# - **Causal mask** (week 18): a token may look only at itself and at earlier tokens.
# - **Recurrent state** (week 16): a network reads one token at a time and keeps a small memory.
# - **FlashAttention** (week 34): it computes attention in tiles. It did not reduce the number of pairs.

# %%
# CORE: load the libraries and fix the random numbers.
import math, time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0); torch.manual_seed(0); np.set_printoptions(precision=3, suppress=True)
torch.set_num_threads(2)          # as many threads as in the build of this notebook

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same random data as this page.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
AMBER, BLUE, ROSE, GREEN = "#C77700", "#2747D4", "#C62F45", "#17694A"
GRAY, VIOLET, INK, PALE = "#8A92A6", "#7A4FC2", "#20242F", "#E3E6EE"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})
FILL = {0: PALE, 1: AMBER, 2: "#8C9BE8", 3: "#F1B5BF"}


def draw_tables(items, title, key=((1, "computed directly"), (0, "not computed"))):
    """Square attention tables. items: list of (name, table of codes 0 to 3)."""
    n = len(items[0][1])
    fig, axes = plt.subplots(1, len(items), figsize=(max(2.9 * len(items), 6.4), 3.9),
                             squeeze=False)
    for ax, (name, M) in zip(axes[0], items):
        for i in range(len(M)):
            for j in range(len(M)):
                ax.add_patch(plt.Rectangle((j + 0.54, i + 0.54), 0.92, 0.92,
                                           fc=FILL[int(M[i][j])], lw=0))
        ax.set_xlim(0.4, len(M) + 0.6); ax.set_ylim(len(M) + 0.6, 0.4)
        ax.set_aspect("equal"); ax.set_title(name, fontsize=10.5)
        ticks = range(1, len(M) + 1) if len(M) <= 8 else [1, len(M) // 2, len(M)]
        ax.set_xticks(list(ticks), [str(t) for t in ticks])
        ax.set_yticks(list(ticks), [str(t) for t in ticks])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("token looked at")
    axes[0][0].set_ylabel("token that asks")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=FILL[c]) for c, _ in key]
    fig.legend(handles, [t for _, t in key], loc="lower center", ncol=len(key))
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout(rect=(0, 0.14, 1, 1)); plt.show()


def draw_cost(ns, lines):
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for name, values, color in lines:
        ax.loglog(ns, values, color=color, lw=2.4, label=name)
    ax.set_xlabel("tokens (each step to the right is 10 times longer)")
    ax.set_ylabel("pairs of tokens to score")
    ax.set_title("Full attention pulls away"); ax.legend(); plt.show()


def draw_change(change, w):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    x = np.arange(1, len(change) + 1)
    ax.plot(x[:w], change[:w], "o", ms=4, color=GREEN,
            label=f"tokens 1 to {w}: no change")
    ax.plot(x[w:], change[w:], "o", ms=4, color=ROSE, label="later tokens: changed")
    ax.axvline(w + 0.5, color=GRAY, ls=":")
    ax.set_xlabel("token"); ax.set_ylabel("relative change of the output")
    ax.set_ylim(-0.08, change.max() * 1.12); ax.legend(loc="lower right")
    ax.set_title(f"Full attention against a window of {w}"); plt.show()


def draw_times(ns, t_full, t_window):
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for t, color, name in [(t_full, ROSE, "full attention"),
                           (t_window, AMBER, "window of 64")]:
        ax.loglog(ns, t, "o-", color=color, lw=1.8, label=name)
    ax.set_xticks(ns, [f"{n:,}" for n in ns]); ax.set_xticks([], minor=True)
    ax.set_xlabel("tokens"); ax.set_ylabel("seconds (your machine)")
    ax.set_title("Measured time against length"); ax.legend(); plt.show()


def draw_keys(keys, values, query, states):
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    ax.set_xlim(0, 10); ax.set_ylim(4.3, -0.5); ax.axis("off")
    heads = ["features of the key", "value", "state A", "state b"]
    for x, h in zip([2.9, 4.9, 6.8, 8.7], heads):
        ax.text(x, 0, h, ha="center", fontweight="bold",
                color=GREEN if "state" in h else INK)
    for i, ((k, v), (A, b)) in enumerate(zip(zip(keys, values), states)):
        y = 0.9 + 0.8 * i
        ax.text(0.2, y, f"token {i + 1}", va="center")
        for x, s, c in [(2.9, str(tuple(int(z) for z in k)), PALE),
                        (4.9, f"{int(v)}", PALE),
                        (6.8, str(tuple(int(z) for z in A)), "#CDE5DA"),
                        (8.7, str(tuple(int(z) for z in b)), "#CDE5DA")]:
            ax.add_patch(plt.Rectangle((x - 0.8, y - 0.3), 1.6, 0.6, fc=c, lw=0))
            ax.text(x, y, s, ha="center", va="center")
    ax.text(0.2, 3.7, f"The query, features {tuple(int(z) for z in query)}, "
            "is not used to build the state.", va="center", color=AMBER)
    ax.set_title("Three tokens: the state grows by one term each"); plt.show()


def draw_focus(soft, share, lin_soft, lin):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5),
                             gridspec_kw={"width_ratios": [1, 1.7]})
    x = np.arange(1, 5)
    for dx, v, color, name in [(-0.19, soft, ROSE, "softmax"),
                               (0.19, share, GREEN, "plain share")]:
        axes[0].bar(x + dx, v, 0.36, color=color, label=name)
        axes[0].text(4 + 1.4 * dx, v[-1] + 0.03, f"{v[-1]:.0%}", ha="center", color=color)
    axes[0].set_xticks(x, ["1", "1", "1", "6"]); axes[0].set_ylim(0, 1.32)
    axes[0].set_xlabel("the score of each token"); axes[0].set_ylabel("weight")
    axes[0].legend(loc="upper left"); axes[0].set_title("Four scores")
    n = np.arange(1, len(lin) + 1)
    axes[1].plot(n, lin_soft, "o", ms=3, color=ROSE, label="softmax")
    axes[1].plot(n, lin, "o", ms=3, color=GREEN, label="linear")
    axes[1].axhline(1 / len(lin), color=GRAY, ls="--", label="uniform")
    axes[1].set_ylim(0, lin_soft.max() * 1.45); axes[1].legend(ncol=3, loc="upper left")
    axes[1].set_xlabel("earlier token"); axes[1].set_title("200 tokens: the last row")
    plt.tight_layout(); plt.show()


def draw_place(n_parts=100, fact=50, best=3):
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.set_xlim(-31, 101); ax.set_ylim(3.0, -0.8); ax.axis("off")
    rows = [("send everything", range(1, n_parts + 1), 1.0),
            (f"search, send {best}", [fact - 14, fact, fact + 22], 1.0),
            ("summarize each part", range(1, n_parts + 1), 0.35)]
    for y, (name, sent, h) in enumerate(rows):
        ax.text(-2, y, name, ha="right", va="center")
        for p in range(1, n_parts + 1):
            inside = p in sent
            tall = 0.6 * h if inside else 0.6
            color = AMBER if p == fact and inside else (INK if inside else PALE)
            ax.add_patch(plt.Rectangle((p - 1, y + 0.3 - tall), 0.75, tall,
                                       fc=color, lw=0))
    ax.text(fact - 0.6, -0.55, f"the fact (part {fact})", ha="center",
            color=AMBER, fontweight="bold")
    ax.text(50, 2.8, "dark: sent in full   short: one summary line   pale: not sent",
            ha="center", color=GRAY)
    ax.set_title("One fact in a text of 100 parts"); plt.show()


def draw_states(rows, title):
    """rows: list of (name, keep factors, states)."""
    fig, axes = plt.subplots(1, len(rows), figsize=(4.8 * len(rows), 3.2),
                             squeeze=False, sharey=True)
    x = np.arange(1, 6)
    for ax, (name, a, h) in zip(axes[0], rows):
        ax.bar(x, a, 0.5, color=PALE, label="keep factor a")
        ax.plot(x, h, "o", ms=9, color=GREEN, label="state h")
        for i, v in zip(x, h):
            ax.text(i, v + 0.09, f"{v:.2g}", ha="center", color=GREEN)
        ax.set_ylim(0, 1.75); ax.set_xticks(x); ax.set_xlabel("token")
        ax.set_title(name)
    axes[0][0].legend(loc="upper left")
    fig.suptitle(title, fontweight="bold"); plt.tight_layout(); plt.show()


def draw_forget(factors, k=120):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    x = np.arange(k + 1)
    for a, color, style in factors:
        ax.plot(x, a ** x, style, color=color, lw=2.2, label=f"a = {a}")
    ax.set_xlabel("tokens that pass after the write"); ax.set_ylabel("share left")
    ax.set_ylim(0, 1.08); ax.legend(loc="center right")
    ax.set_title("A fixed factor forgets at a fixed speed"); plt.show()


def draw_marked(x, symbol):
    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.imshow(x.T, aspect="auto", cmap="gray_r", vmin=-0.3, vmax=1.3,
              extent=(0.5, len(x) + 0.5, 4.5, -0.5))
    where = int(x[:, 4].argmax()) + 1
    ax.add_patch(plt.Rectangle((where - 0.5, -0.5), 1, 5, fc="none", ec=AMBER, lw=2))
    ax.set_yticks(range(5), ["symbol 0", "symbol 1", "symbol 2", "symbol 3", "mark"])
    ax.set_xlabel(f"token (amber box: the marked one, token {where})")
    ax.set_title(f"One example: darker means larger. The answer is symbol {symbol}.")
    plt.show()


def draw_accuracy(rows):
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = np.arange(4)
    for (name, acc), color in zip(rows, [ROSE, GREEN]):
        ax.plot(x, acc, "o-", ms=8, color=color, lw=1.6, label=name)
    ax.axhline(0.25, color=GRAY, ls="--", label="guessing: 25%")
    ax.set_xticks(x, ["5", "20", "50", "120"]); ax.set_ylim(0, 1.1)
    ax.set_xlabel("tokens between the mark and the end"); ax.set_ylabel("share right")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    ax.set_title("The gate keeps the mark much longer")
    plt.show()


def draw_trace(runs, where):
    """runs: list of (name, keep factor per token, chance of the right answer)."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.9), sharex=True)
    for (name, a, p), color in zip(runs, [ROSE, GREEN]):
        x = np.arange(1, len(a) + 1)
        axes[0].plot(x, a, color=color, lw=2, label=name)
        axes[1].plot(x, p, color=color, lw=2)
    for ax in axes:
        ax.axvline(where, color=AMBER, ls="--"); ax.set_ylim(0, 1.08)
    axes[0].set_title("Keep factor (average of 8 numbers)")
    axes[0].legend(loc="lower right")
    axes[1].set_title("If the text ended here: chance of the right symbol")
    axes[1].set_xlabel("token (dashed amber line: the marked one)")
    plt.tight_layout(); plt.show()


def draw_language(topics, names):
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.set_xlim(0, 12); ax.set_ylim(3.0, -0.7); ax.axis("off")
    heads = ["who", "does what", "to what", "near what"]
    for x, h in zip([2.7, 5.3, 7.8, 10.4], heads):
        ax.text(x, -0.3, h, ha="center", fontweight="bold")
    for y, (t, name, color) in enumerate(zip(topics, names, [BLUE, GREEN, VIOLET])):
        ax.text(0.1, y + 0.45, name, va="center", color=color, fontweight="bold")
        for x, words in zip([2.7, 5.3, 7.8, 10.4], t):
            ax.add_patch(plt.Rectangle((x - 1.22, y + 0.08), 2.44, 0.76, fc=color,
                                       alpha=0.14, lw=0))
            ax.text(x, y + 0.46, " · ".join(words), ha="center", va="center",
                    fontsize=9)
    ax.set_title("Every sentence: the __ __ the __ near the __ , one topic only")
    plt.show()


def draw_rounds(history, vocab, topics):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(-1.3, 8.05); ax.set_ylim(len(history) + 0.05, -0.05); ax.axis("off")
    before = [0] * 8
    for r, row in enumerate(history):
        ax.text(-1.25, r + 0.5, f"round {r + 1}", va="center")
        for i, t in enumerate(row):
            word = vocab[t] if t else "?"
            color = PALE
            for k, c in enumerate([BLUE, GREEN, VIOLET]):
                if any(word in slot for slot in topics[k]):
                    color = c
            ax.add_patch(plt.Rectangle((i + 0.04, r + 0.1), 0.92, 0.8, fc=color, lw=0,
                                       alpha=0.22 if color != PALE else 1))
            if t and not before[i]:
                ax.add_patch(plt.Rectangle((i + 0.04, r + 0.1), 0.92, 0.8, fc="none",
                                           ec=AMBER, lw=2.4))
            ax.text(i + 0.5, r + 0.5, word, ha="center", va="center",
                    color=INK if t else GRAY)
        before = row
    ax.set_title("Each round keeps one more word (amber outline: new)")
    plt.show()


def draw_loss(steps, losses):
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.plot(steps, losses, ".", ms=4, color=ROSE)
    ax.set_xlabel("step"); ax.set_ylabel("loss on hidden words"); ax.set_ylim(0, 4.6)
    ax.set_title("Each dot is one training batch"); plt.show()


def draw_share(shares):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    x = np.arange(len(shares))
    ax.bar(x, list(shares.values()), 0.55, color=BLUE)
    for i, v in enumerate(shares.values()):
        ax.text(i, v + 0.02, f"{v:.0%}", ha="center")
    ax.axhline(1 / 27, color=GRAY, ls="--", label="pure chance: 1 in 27")
    ax.set_xticks(x, [f"{r} round" + ("s" if r > 1 else "") for r in shares])
    ax.set_ylim(0, 1.18); ax.set_ylabel("sentences on one topic")
    ax.legend(loc="upper left"); ax.set_title("One round mixes topics, eight rounds do not")
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. The bill for a long text
#
# **Why now:** week 34 made attention fast. It did not make the number of pairs smaller.
#
# Token 1 looks at itself. Token 2 looks at tokens 1 and 2. Every new token looks back at all.
#
# **Guess first:** four tokens. How many pairs are scored?

# %%
# CORE: count the pairs for four tokens, one token at a time.
total = 0
for token in [1, 2, 3, 4]:
    total += token                       # token number t looks at t tokens
    print(f"token {token} looks at {token}   pairs so far: {total}")

# %% [markdown]
# **Notice:** 1 + 2 + 3 + 4 = 10. Here is the same count as a table. Each amber cell is one pair.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tables([("4 tokens: 10 pairs", np.tril(np.ones((4, 4)))),
             ("8 tokens: 36 pairs", np.tril(np.ones((8, 8))))],
            "The table of attention: half a square")

# %% [markdown]
# The filled half has about $n^2 / 2$ cells. In exact form it is $n(n+1)/2$.

# %%
# CORE: the same count with the formula, for long texts.
def pairs(n):
    return n * (n + 1) // 2

for n in [1_000, 10_000, 1_000_000]:
    print(f"{n:9,} tokens: {pairs(n):15,} pairs")

# %% [markdown]
# **Notice:** 10 times the text costs about 100 times the pairs. This is **quadratic** growth.
# The feed-forward layers handle each token alone, so their work grows only 10 times.
#
# **Guess first:** the text gets four times longer. How much more work for attention?

# %%
# CORE: four times the text.
print(f"{pairs(8_000) / pairs(2_000):.2f} times as many pairs")

# %% [markdown]
# **Answer:** about 16 times, which is $4^2$.
#
# Next, draw three ways to pay. A window of 2,048 and linear attention come later this week.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
ns = 2 ** np.arange(8, 21)
draw_cost(ns, [("full", [pairs(int(n)) for n in ns], ROSE),
               ("window of 2,048", [pairs(min(int(n), 2048)) +
                                    max(int(n) - 2048, 0) * 2048 for n in ns], AMBER),
               ("linear (64 for each token)", 64 * ns, GREEN)])

# %% [markdown]
# **Notice:** on these axes, a steeper line means faster growth. The full line is the steepest.
#
# ## 2. Look at fewer tokens
#
# **Why now:** most of the bill is for pairs that are far apart. What if we leave them out?
#
# With a **sliding window** of $w$, a token looks at itself and the $w - 1$ tokens before it.
# The mask is a band along the diagonal.

# %%
# CORE: the causal mask, and the window mask cut out of it.
def causal_mask(n):
    return torch.ones(n, n, dtype=torch.bool).tril()

def window_mask(n, w):
    return causal_mask(n) & ~causal_mask(n).tril(-w)     # drop w or more steps back

print(window_mask(8, 3).int())

# %% [markdown]
# **Notice:** each row has at most three ones. Here `1` means "scored".
#
# | Code | What it does |
# |---|---|
# | `.tril()` | Keeps the diagonal and everything below it. |
# | `.tril(-w)` | Keeps only cells `w` or more steps below the diagonal. |
# | `& ~` | Takes the causal cells and removes those far ones. |

# %%
# CORE: how many pairs does each table score?
def window_pairs(n, w):
    return n * w - w * (w - 1) // 2

for n, w in [(8, 3), (1_000, 256), (100_000, 256)]:
    print(f"{n:7,} tokens, window {w:3}:"
          f" full {pairs(n):13,}   window {window_pairs(n, w):10,}")

# %% [markdown]
# **Notice:** at 100,000 tokens, full attention scores 5 billion pairs in every head of every layer.
# The window scores about 26 million.
#
# Two more patterns add a few cells to the window.
#
# - **Stride:** also look at every 4th token further back.
# - **Global tokens:** every token also looks at the first 2 tokens.

# %%
# CORE: the other two patterns, for 24 tokens and window 4.
age = torch.arange(24)[:, None] - torch.arange(24)[None]     # steps back
window = window_mask(24, 4)
stride = window | (causal_mask(24) & (age % 4 == 0))
glob = window | (causal_mask(24) & (torch.arange(24) < 2))
masks = {"full": causal_mask(24), "window": window, "stride": stride, "global": glob}
for name, m in masks.items():
    print(f"{name:6}: {int(m.sum()):3} cells, {m.sum().item() / 300:4.0%} of full")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tables([(f"{name}: {int(m.sum())}", m) for name, m in masks.items()],
            "24 tokens: which cells do we fill?")

# %% [markdown]
# **Notice:** the window fills 90 of 300 cells. Stride and global cost more, and reach the start.
#
# ### A mask that only hides saves nothing
#
# **Guess first:** we compute all 300 scores, then hide most of them. How much time is saved?

# %%
# CORE: the wrong way. Compute everything, then hide.
q24, k24 = torch.ones(24, 8), torch.ones(24, 8)          # any numbers will do here
scores = q24 @ k24.T
hidden = causal_mask(24) & ~window
print("scores computed         :", int(scores[causal_mask(24)].numel()))
print("hidden after computing  :", int(hidden.sum()))
print("still used              :", int(window.sum()))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tables([("computed, then hidden", window.int() + 3 * hidden.int())],
            "A mask hides work that was already done",
            key=((1, "used"), (3, "computed, then hidden"), (0, "not computed")))

# %% [markdown]
# **Answer:** nothing. All 300 scores were computed. The fix is to gather only each token's own window.
#
# First, check what the window changes in the outputs. We use 64 random tokens and window 16.

# %%
# CORE: attention with a mask, full against window.
def attention(q, k, v, mask):
    scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
    return torch.softmax(scores.masked_fill(~mask, -math.inf), -1) @ v

n, d, w = 64, 32, 16
q, k, v = torch.randn(3, n, d).unbind(0)
full, local = attention(q, k, v, causal_mask(n)), attention(q, k, v, window_mask(n, w))

# %% [markdown]
# Scores, then a softmax with the forbidden cells set to minus infinity, then the average of values.
#
# **Guess first:** for which tokens is the output the same in both?

# %%
# CORE: how much did each output change?
change = (full - local).norm(dim=1) / full.norm(dim=1)
print("largest relative change in the first", w, "tokens:", change[:w].max().item())
print("average relative change after that      :", round(change[w:].mean().item(), 3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_change(change.numpy(), w)

# %% [markdown]
# **Answer:** the first 16 tokens are the same, since nothing is cut there.
# Later outputs change a lot: on average by more than their own size.
#
# Now compute only the window. The next cell is one function, read line by line below.

# %%
# CORE: window attention that never makes the full table.
def window_attention(q, k, v, w):
    n, d = q.shape
    pad = torch.zeros(w - 1, d)
    K = torch.cat([pad, k]).unfold(0, w, 1)             # (n, d, w): each token's w keys
    V = torch.cat([pad, v]).unfold(0, w, 1)
    scores = torch.einsum("nd,ndw->nw", q, K) / math.sqrt(d)
    age = torch.arange(w - 1, -1, -1)                   # steps back of each column
    scores = scores.masked_fill(age[None] > torch.arange(n)[:, None], -math.inf)
    return torch.einsum("nw,ndw->nd", torch.softmax(scores, -1), V)

print("same as the masked version:", torch.allclose(window_attention(q, k, v, w), local,
                                                   atol=1e-5))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `pad` | Empty rows in front, so that token 1 also has `w` places. |
# | `unfold(0, w, 1)` | Cuts out, for each token, its own last `w` rows. |
# | `einsum("nd,ndw->nw", q, K)` | One score for each token and place: an `n` by `w` table. |
# | `masked_fill(...)` | Removes the places before the start of the text. |
# | last line | Softmax over each row, then the average of values. |
#
# **Notice:** 24 tokens with window 4 need 24 × 4 = 96 scores. Only 6 are empty places.
#
# ### Time it
#
# If time grows like $n^p$, two logarithmic axes show a straight line with slope $p$.
#
# **Guess first:** what slopes will full attention and the window have?

# %%
# CORE: the fastest of five runs is the one least disturbed.
def best_time(f, repeats=5):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter(); f(); times.append(time.perf_counter() - t0)
    return min(times)

# %% [markdown]
# It runs `f` five times and keeps the shortest time.

# %%
# CORE: time both versions at four lengths.
lengths = [512, 1024, 2048, 4096]
t_full, t_window = [], []
for n in lengths:
    q, k, v = torch.randn(3, n, 32).unbind(0)
    mask = causal_mask(n)
    t_full.append(best_time(lambda: attention(q, k, v, mask)))
    t_window.append(best_time(lambda: window_attention(q, k, v, 64)))

# %% [markdown]
# Each pass makes random tokens, then times full attention and a window of 64.

# %%
# CORE: the slope on log-log axes.
def slope(t):
    return np.polyfit(np.log(lengths), np.log(t), 1)[0]

for name, t in [("full attention", t_full), ("window of 64  ", t_window)]:
    print(name, (np.array(t) * 1000).round(1), "ms   slope", round(slope(t), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_times(lengths, t_full, t_window)

# %% [markdown]
# **Answer:** theory says 2 for full attention and 1 for the window.
# Expect a slope near 2 and one near 1. They change on every run.
# Memory effects and fixed costs do not follow the formula. A busy computer moves them more.
# The growth of full attention stays clearly steeper.
#
# ### Stacked windows pass news on
#
# With window 4, one layer lets the last token hear only the last 4 tokens.
# But token 61 has already heard older tokens in an earlier layer.
#
# **Guess first:** 64 tokens, window 4. How far back can the last token hear after 2 layers?

# %%
# CORE: who can influence whom after several layers?
def reach(mask, layers):
    """influence[i, j] is True if token j can affect token i."""
    influence = torch.eye(len(mask), dtype=torch.bool)
    for _ in range(layers):
        influence = (mask.float() @ influence.float()) > 0
    return influence

# %% [markdown]
# Each layer passes news one more window back. The matrix product follows every such path.

# %%
# CORE: the oldest token that the last token hears.
for layers in [1, 2, 8, 21]:
    heard = reach(window_mask(64, 4), layers)[-1]
    oldest = heard.nonzero().min().item() + 1                # count tokens from 1
    print(f"{layers:2} layers: token 64 hears back to token {oldest:2}"
          f"   (formula: {max(1, 64 - layers * 3)})")

# %% [markdown]
# **Answer:** token 58 after 2 layers. Reach grows by $w - 1 = 3$ tokens per layer.
# After 21 layers it covers all 64 tokens.
#
# Here are 24 tokens. Blue cells are not scored, but news from there can still arrive.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tables([(f"{L} layer" + "s" * (L > 1),
              window.int() + 2 * (reach(window, L) & ~window))
             for L in [1, 2, 3, 8]], "Window 4: news travels further with each layer",
            key=((1, "computed directly"), (2, "reached through layers"),
                 (0, "out of reach")))

# %% [markdown]
# **Notice:** the last token hears 4, 7, 10 and, after 8 layers, all 24 tokens.
# It is a relay, though. Each hop mixes the message with other content.

# %%
# CORE: one global token connects to the start in a single layer.
with_global = window_mask(64, 4)
with_global[:, 0] = True
with_global[0, :] = False
with_global[0, 0] = True
print("one layer: the last token hears token 1:", bool(reach(with_global, 1)[-1, 0]))

# %% [markdown]
# **Notice:** `True`, with only one extra column of cells.
# Several models alternate layers with a window and layers with full attention.
#
# > **Your turn.** Window 6 and 24 tokens. How many layers until the last token hears all 24?
# > Change the number in the next cell. The smallest answer is 5.

# %%
# CORE: try numbers of layers with window 6.
layers = 4
print(layers, "layers: the last token hears",
      int(reach(window_mask(24, 6), layers)[-1].sum()), "of 24 tokens")

# %% [markdown]
# **Notice:** 4 layers give 21 tokens. Try 5.
#
# ## 3. Never make the table
#
# **Why now:** the window leaves pairs out. Another way keeps them all, but never writes them down.
#
# In softmax attention the score is $\exp(q \cdot k)$. Query and key are tied inside the exponential.
# So nothing can be prepared before the query arrives.
#
# **Linear attention** uses a plain product instead: $\phi(q) \cdot \phi(k)$.
# Here $\phi$ (say "fee") turns a list into a list of positive features.
#
# Three tokens. Each key has 2 features and a value. The query has features (3, 1).

# %%
# CORE: the direct way, three scores and a weighted average.
keys = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
values = torch.tensor([2., 4., 6.])
query = torch.tensor([3., 1.])
s = keys @ query
print("scores:", s.tolist(), "  sum:", s.sum().item(), "  mix:", (s @ values).item())
print("output:", (s @ values / s.sum()).item())

# %% [markdown]
# **Notice:** scores 3, 1, 4 give the output 34 / 8 = 4.25.
# The weights are the scores divided by their sum, with no exponential.
#
# The score is a product, so we can swap the order of the sums:
#
# $$\frac{\sum_j (\phi(q) \cdot \phi(k_j))\, v_j}{\sum_j \phi(q) \cdot \phi(k_j)} = \frac{\phi(q) \cdot \sum_j \phi(k_j)\, v_j}{\phi(q) \cdot \sum_j \phi(k_j)} = \frac{\phi(q) \cdot A}{\phi(q) \cdot b}$$
#
# $A$ and $b$ do not mention the query. We add one term to each for every new token.

# %%
# CORE: build the state token by token. No query yet.
A, b, states = torch.zeros(2), torch.zeros(2), []
for key, value in zip(keys, values):
    A, b = A + key * value, b + key
    states.append((A.tolist(), b.tolist()))
    print("A =", A.tolist(), "  b =", b.tolist())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_keys(keys.tolist(), values.tolist(), query.tolist(), states)

# %%
# CORE: the query comes only now.
print("q · A =", (query @ A).item(), "  q · b =", (query @ b).item())
print("output:", (query @ A / (query @ b)).item())

# %% [markdown]
# **Notice:** 34 / 8 = 4.25 again. The output is the same, and no table was made.
#
# **Guess first:** 10,000 more tokens arrive. How large is the state?

# %%
# CORE: add 10,000 more tokens to the same state.
for _ in range(10_000):
    A, b = A + keys[0] * values[0], b + keys[0]
print("numbers in the state:", A.numel() + b.numel())

# %% [markdown]
# **Answer:** the same 4 numbers. Only their sizes grew.
#
# > **Your turn.** Change the query to (1, 1) below. Work out the output by hand first. It is 4.5.

# %%
# CORE: a new query, the same three tokens.
my_query = torch.tensor([3., 1.])
A3, b3 = keys.T @ values, keys.sum(0)
print("output:", (my_query @ A3 / (my_query @ b3)).item())

# %% [markdown]
# `keys.T @ values` is the state $A$ of the three tokens. `keys.sum(0)` is $b$.
#
# Now the same idea with 32 features. Values are lists of 32 numbers, so $A$ becomes a 32 × 32 matrix.

# %%
# CORE: the definition, with a full table of scores.
phi = lambda x: F.elu(x) + 1                                # positive features

def linear_attention_slow(q, k, v):
    scores = (phi(q) @ phi(k).T).tril()                     # n x n
    return scores @ v / scores.sum(1, keepdim=True)

# %% [markdown]
# `elu(x) + 1` is always positive. The slow version makes the whole triangle of scores.

# %%
# CORE: the fast version, one pass and a state of fixed size.
def linear_attention_fast(q, k, v):
    A, b, out = torch.zeros(k.shape[1], v.shape[1]), torch.zeros(k.shape[1]), []
    for qi, ki, vi in zip(phi(q), phi(k), v):
        A, b = A + torch.outer(ki, vi), b + ki
        out.append(qi @ A / (qi @ b))
    return torch.stack(out)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `A`, `b` | The state: a 32 × 32 matrix and a list of 32. |
# | `torch.outer(ki, vi)` | The 32 × 32 term that this token adds. |
# | `qi @ A / (qi @ b)` | The same formula as before, for one query. |
#
# **Guess first:** how many numbers does the state hold after 10 tokens? After 10,000?

# %%
# CORE: the two versions on 200 random tokens.
q, k, v = torch.randn(3, 200, 32).unbind(0)
slow, fast = linear_attention_slow(q, k, v), linear_attention_fast(q, k, v)
print("same result:", torch.allclose(slow, fast, atol=1e-4))
print("size of the running state:", 32 * 32 + 32, "numbers, however long the text")

# %% [markdown]
# **Answer:** 1,056 both times.
#
# So what is the catch? Softmax can put nearly all weight on one token. A plain share focuses much less.

# %%
# CORE: four scores, softmax against a plain share.
s4 = torch.tensor([1., 1., 1., 6.])
soft4, share4 = torch.softmax(s4, 0), s4 / s4.sum()
print("softmax    :", soft4.numpy().round(2))
print("plain share:", share4.numpy().round(2))

# %% [markdown]
# **Notice:** the last token gets 98% with softmax and 67% with the plain share.

# %%
# CORE: the largest weight of the last token, over 200 tokens.
scores = (q @ k.T).masked_fill(~causal_mask(200), -math.inf) / math.sqrt(32)
soft = torch.softmax(scores, -1)
lin = (phi(q) @ phi(k).T).tril()
lin = lin / lin.sum(1, keepdim=True)
print(f"largest weight: softmax {soft[-1].max():.3f}, linear {lin[-1].max():.3f}, "
      f"uniform {1 / 200:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_focus(soft4.numpy(), share4.numpy(), soft[-1].numpy(), lin[-1].numpy())

# %% [markdown]
# **Notice:** linear weights sit near the uniform 0.005. Softmax picks out a few tokens.
# Linear attention gives up **sharp focus**. Exact lookup needs it.
#
# Also notice the shape of the fast version: a state, updated once per token.
# That is a recurrent network again, as in week 16.
#
# ## 4. A long window is not good reading
#
# **Why now:** say the cost is no problem. Is a long window then enough?
#
# A window says what a model **accepts**. How well it **uses** the text is a separate question.
# Studies report that facts in the middle of a long text are often used less well.
# This is a tendency, not a law. It differs from model to model, so test your own.
#
# Picture one fact in a text of 100 parts. Here are three ways to send it.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_place()

# %% [markdown]
# **Guess first:** the question needs one fact from one part. Which way sends the least?

# %%
# CORE: the tokens sent, for 100 parts of 200 tokens.
print("send everything    :", 100 * 200)
print("search, send 3     :", 3 * 200)
print("summarize each part:", 100 * 20, "(20 tokens a part)")

# %% [markdown]
# **Answer:** search. It sends 600 tokens. But what the search misses, the model never sees.
#
# Summaries suit an overview, but dropped details are gone.
# Sending everything suits a question about all of the text, at a higher cost per request.
#
# ## 5. Keep a running state
#
# **Why now:** linear attention had a state of fixed size. Some models start from this idea.
#
# A **state-space model** keeps a state $h$ and updates it once per token:
#
# $$h_t = a \cdot h_{t-1} + (1 - a) \cdot u_t$$
#
# | Part | Meaning |
# |---|---|
# | $h_t$ | the state after token $t$ |
# | $u_t$ | a number computed from token $t$ |
# | $a$ | the keep factor, between 0 and 1 |
#
# Five tokens. Only token 2 matters, with $u = 1$. All others have $u = 0$.
#
# **Guess first:** with $a = 0.9$, what is the state after token 2? After token 5?

# %%
# CORE: the update by hand. u is the number computed from each token.
u = [0, 1, 0, 0, 0]

def run_state(a_list):
    h, out = 0.0, []
    for a, x in zip(a_list, u):
        h = a * h + (1 - a) * x
        out.append(h)
    return out

# %% [markdown]
# It applies the formula token by token and keeps every state. Now use one fixed factor.

# %%
# CORE: a fixed keep factor of 0.9.
fixed_h = run_state([0.9] * 5)
print([round(x, 3) for x in fixed_h])

# %% [markdown]
# **Answer:** 0.1 after token 2 and 0.073 after token 5. The token writes little, then fades.
#
# Now let the keep factor depend on the token. It is 0 at the important token and 1 elsewhere.

# %%
# CORE: the same update, with a factor for each token.
gate_h = run_state([1, 0, 1, 1, 1])
print(gate_h)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_states([("fixed a = 0.9", [0.9] * 5, fixed_h),
             ("a gate: a = 0 at token 2", [1, 0, 1, 1, 1], gate_h)],
            "Five tokens, one of them important")

# %% [markdown]
# **Notice:** with a gate, the state is 1 after token 2 and stays 1.
#
# A fixed factor leaves $a^k$ of a contribution after $k$ more tokens.
#
# **Guess first:** $a = 0.9$ and 50 tokens pass. How much is left?

# %%
# CORE: the share left after k more tokens.
for k_tokens in [5, 20, 50, 120]:
    print(f"after {k_tokens:3} tokens: a = 0.9 keeps {0.9 ** k_tokens:.6f}"
          f"   a = 0.98 keeps {0.98 ** k_tokens:.4f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_forget([(0.9, ROSE, "-"), (0.98, ROSE, "--"), (0.998, GREEN, "-")])

# %% [markdown]
# **Answer:** 0.005, half a percent.
# A slower factor such as 0.98 remembers longer, but then each token writes only 0.02.
#
# A model whose keep factor comes from the token is **selective**. **Mamba** is the best-known one.
#
# ### A memory task
#
# The text is a sequence of symbols 0 to 3. Exactly one is marked. At the end, name it.
# Every input carries a little random noise, as real signals do.

# %%
# CORE: make a batch of marked sequences.
def marked_batch(size, length, position=None):
    symbols = torch.randint(0, 4, (size, length))
    where = torch.full((size,), 0 if position is None else position)
    if position is None:
        where = torch.randint(0, length, (size,))
    x = torch.cat([F.one_hot(symbols, 4).float(), torch.zeros(size, length, 1)], -1)
    x[torch.arange(size), where, 4] = 1.0                   # input 5 is the mark
    x = x + 0.2 * torch.randn_like(x)
    return x, symbols[torch.arange(size), where]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `symbols` | A random symbol, 0 to 3, at every place. |
# | `where` | The marked place. It is random, unless `position` chooses it. |
# | `one_hot`, `cat` | 5 numbers per token: one per symbol, and one for the mark. |
# | `x[..., 4] = 1.0` | Sets the mark. |
# | `randn_like` | Adds a little noise to every number. |
# | `return` | The inputs, and the marked symbol of each text. |

# %%
# CORE: one example with the mark at token 16.
torch.manual_seed(5)
x, y = marked_batch(1, 60, position=15)
print("shape:", tuple(x.shape), "  marked symbol:", y.item())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_marked(x[0], y.item())

# %% [markdown]
# Now the model. It writes a number $u$, computes a keep factor $a$, and updates 8 states.

# %%
# CORE: a running state with a fixed decay or with a gate.
class RunningState(nn.Module):
    def __init__(self, selective, d=8, decay=0.9):
        super().__init__()
        self.selective, self.decay = selective, decay
        write = [nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, d)]
        self.inp = nn.Sequential(*write)                 # what to write
        self.gate = nn.Linear(5, d)                      # how much to keep
        start = math.log(decay / (1 - decay))            # the gate starts at decay
        nn.init.constant_(self.gate.bias, start)
        self.out = nn.Linear(d, 4)

    def forward(self, x, trace=False):
        u, h, kept = self.inp(x), torch.zeros(len(x), self.gate.out_features), []
        a = torch.full_like(u, self.decay)
        if self.selective:
            a = torch.sigmoid(self.gate(x))
        for t in range(x.shape[1]):
            h = a[:, t] * h + (1 - a[:, t]) * u[:, t]
            kept.append(h)
        return (self.out(h), a, torch.stack(kept, 1)) if trace else self.out(h)

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `inp` | Computes $u$, the 8 numbers to write, from the token. |
# | `gate` | Computes the keep factor $a$ from the token. |
# | `sigmoid` | Squeezes each factor into 0 to 1. |
# | `decay` | The one fixed factor of the other version. |
# | the loop | Applies the update, one token at a time. |
# | `out` | Reads the answer (4 scores) from the last state. |

# %%
# CORE: train one model on texts of 60 tokens.
def train_memory(selective, steps=400, length=60):
    torch.manual_seed(1)
    model = RunningState(selective)
    opt = torch.optim.Adam(model.parameters(), lr=2e-2)
    for _ in range(steps):
        x, y = marked_batch(64, length)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `manual_seed(1)` | Both models start from the same random numbers. |
# | `opt` | The optimizer Adam (week 11). |
# | `marked_batch` | 64 new texts at every step. |
# | `cross_entropy` | How wrong the 4 scores are. |
# | the last line of the loop | Changes the weights to lower the loss. |

# %%
# CORE: train the fixed model and the gated model.
fixed, selective = train_memory(False), train_memory(True)
print("trained both models")

# %% [markdown]
# Both start from the same seed. They differ only in the keep factor.
#
# **Guess first:** the mark is 50 tokens before the end. How often is each model right?

# %%
# CORE: accuracy for one gap between the mark and the end.
@torch.no_grad()
def accuracy(model, length, gap):
    x, y = marked_batch(500, length, position=length - 1 - gap)
    return (model(x).argmax(-1) == y).float().mean().item()

# %% [markdown]
# It tests 500 new texts and returns the share of right answers.

# %%
# CORE: both models at four gaps.
tests = [(60, 5), (60, 20), (60, 50), (130, 120)]          # (length, gap)
results = []
print("gap:                               5     20     50    120")
for name, m in [("fixed decay 0.9", fixed), ("input-dependent gate", selective)]:
    results.append((name, [accuracy(m, L, g) for L, g in tests]))
    print(f"{name:>22}           " + "  ".join(f"{a:5.2f}" for a in results[-1][1]))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_accuracy(results)

# %% [markdown]
# **Answer:** at 50 tokens, the fixed decay is right in 39%, the gate in 97%. Guessing gives 25%.
# At 120 tokens, longer than any training text, they score 25% and 89%.
#
# Now look inside one text, the one you saw above.

# %%
# CORE: the keep factor and the answer at every token.
torch.manual_seed(5)
x, y = marked_batch(1, 60, position=15)
runs = []
with torch.no_grad():
    for name, m in [("fixed decay", fixed), ("input-dependent gate", selective)]:
        _, a, states = m(x, trace=True)
        chance = torch.softmax(m.out(states[0]), -1)[:, y[0]]  # if the text ended here
        runs.append((name, a[0].mean(-1).numpy(), chance.numpy()))

# %% [markdown]
# For each token, `chance` is what the model would answer if the text ended there.

# %%
# CORE: the gate's factor at the mark and elsewhere.
gate_a = runs[1][1]
print(f"at the marked token : {gate_a[15]:.2f}")
print(f"average elsewhere   : {np.delete(gate_a, 15).mean():.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_trace(runs, 16)

# %% [markdown]
# **Notice:** the gate's factor drops at the marked token, so the model writes there.
# Elsewhere it stays higher, so the model keeps.
# The fixed decay loses the trace a little more with every token.
#
# A gate is not perfect. A keep factor slightly below 1 still fades over a long enough gap.
# LSTMs used gates for the same reason (week 16). Modern state-space models can also train in parallel.
#
# A state of fixed size cannot repeat a very long list word for word.
# So some models mix state-space layers with attention layers. These are **hybrids**.
#
# > **Your turn.** Which keep factor keeps at least 0.8 of a token after 57 more tokens?
# > Try 0.996 and 0.998.

# %%
# CORE: try a hold factor.
hold = 0.98
print(f"{hold} ** 57 = {hold ** 57:.3f}")

# %% [markdown]
# **Notice:** 0.98 keeps about 0.32. Of the two, only 0.998 passes, with 0.892.
#
# ## 6. All words at once
#
# **Why now:** all models until now write from left to right. That is a choice too.
#
# A model that writes one token per pass is **autoregressive**.
# A **diffusion language model** starts with every place hidden and fills places in rounds.
# Training hides a random share of words and asks for them back, much like week 26.
#
# Our toy language has three topics. A sentence stays on one topic.

# %%
# CORE: the toy language.
topics = [
    [["sailor", "captain", "diver"], ["steers", "anchors", "paints"],
     ["boat", "ship", "raft"], ["harbor", "island", "reef"]],
    [["farmer", "shepherd", "miller"], ["feeds", "washes", "leads"],
     ["horse", "goat", "cow"], ["barn", "field", "mill"]],
    [["singer", "pianist", "drummer"], ["tunes", "records", "plays"],
     ["song", "waltz", "march"], ["stage", "studio", "hall"]],
]

# %% [markdown]
# Three topics, each with four lists of three words.

# %%
# CORE: the shape of a sentence, and a number for every word.
frame = ["the", 0, 1, "the", 2, "near", "the", 3]      # a number is a slot to fill
vocab = ["[MASK]", "the", "near"] + [w for t in topics for slot in t for w in slot]
index = {w: i for i, w in enumerate(vocab)}

# %% [markdown]
# `frame` is the shape of every sentence. It has 8 places, and 4 of them hold topic words.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_language(topics, ["sea", "farm", "music"])

# %%
# CORE: make random sentences, one topic each.
def make_sentences(n):
    rows = []
    for _ in range(n):
        t = topics[np.random.randint(3)]
        rows.append([index[p] if isinstance(p, str)
                     else index[t[p][np.random.randint(3)]] for p in frame])
    return torch.tensor(rows)

# %% [markdown]
# Each sentence picks a topic, then one word for every slot.
#
# The model is a small transformer **without** a causal mask. Every place sees every other.

# %%
# CORE: the restorer, a transformer without a causal mask.
class Restorer(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.tok, self.pos = nn.Embedding(len(vocab), d), nn.Embedding(len(frame), d)
        layer = nn.TransformerEncoderLayer(d, 4, 96, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d, len(vocab))

    def forward(self, x):
        return self.head(self.body(self.tok(x) + self.pos(torch.arange(x.shape[1]))))

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `tok`, `pos` | A list of numbers for the word and for the place. |
# | `TransformerEncoderLayer` | Attention and a small network, with no causal mask. |
# | `body` | Two such layers. |
# | `head` | A score for every word of the vocabulary, at every place. |

# %%
# CORE: hide some words and score only the hidden ones.
def restore_loss(model, clean):
    share = torch.rand(len(clean), 1)                # a different share per sentence
    hidden = torch.rand(clean.shape) < share
    logits = model(clean.masked_fill(hidden, 0))            # 0 is [MASK]
    return F.cross_entropy(logits[hidden], clean[hidden])

# %% [markdown]
# This is the masked-word task of week 26, with any share of words hidden.

# %%
# CORE: train for 501 steps.
torch.manual_seed(0)
restorer = Restorer()
opt = torch.optim.Adam(restorer.parameters(), lr=2e-3)
losses = []
for step in range(501):
    loss = restore_loss(restorer, make_sentences(64))
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(loss.item())

# %% [markdown]
# Each step makes 64 new sentences, then lowers the loss on their hidden words.

# %%
# CORE: the loss every 100 steps.
for step in range(0, 501, 100):
    print(f"step {step:3d}   loss on hidden words {losses[step]:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_loss(range(501), losses)

# %% [markdown]
# **Notice:** the loss falls fast and then wobbles. It cannot reach 0.
# When few words are visible, the topic is unknown, so the word is a guess.
#
# To generate, start with 8 blanks. In each round, guess every blank, keep the surest, and repeat.

# %%
# CORE: fill in n sentences in a number of rounds.
@torch.no_grad()
def fill_in(n, rounds, history=None):
    x = torch.zeros(n, len(frame), dtype=torch.long)
    for r in range(rounds):
        p = torch.softmax(restorer(x), -1); p[..., 0] = 0       # never answer [MASK]
        flat = p.flatten(0, 1)
        guess = torch.multinomial(flat / flat.sum(-1, keepdim=True), 1).view(n, -1)
        sure = p.gather(-1, guess[..., None])[..., 0]
        sure = sure.masked_fill(x != 0, math.inf)               # filled places stay
        keep = math.ceil(len(frame) * (r + 1) / rounds)    # visible after this round
        chosen = sure.topk(keep, dim=1).indices
        new = torch.zeros_like(x)
        new.scatter_(1, chosen, torch.where(x != 0, x, guess).gather(1, chosen))
        x = new
        if history is not None:
            history.append(x[0].tolist())
    return x

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `p` | The chance of each word at each place. |
# | `multinomial` | Draws one word for every place from those chances. |
# | `sure` | The chance of the drawn word: how confident the model is. |
# | `keep` | How many places must be filled after this round. |
# | `topk` | The most confident places. Filled places come first. |
# | `scatter_` | Keeps those words. All other places become blank again. |
#
# **Guess first:** 8 rounds. Which words appear first?

# %%
# CORE: one sentence in 8 rounds.
torch.manual_seed(3)
history = []
fill_in(1, 8, history)
for r, row in enumerate(history):
    print(f"round {r + 1}: " + " ".join("____" if t == 0 else vocab[t] for t in row))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rounds(history, vocab, topics)

# %% [markdown]
# **Answer:** the words that never change: "near" and "the". Then "captain", and the rest follows it.
# A visible topic word guides the guesses for the other places.
#
# Now 500 sentences for each number of rounds. A model that writes left to right needs 8 passes.
#
# **Guess first:** 8 places, 4 rounds. How many passes? Do the topics stay together?

# %%
# CORE: does a sentence stay on one topic?
def one_topic(row):
    words = [vocab[i] for i in row.tolist()]
    return any(all(words[i] in t[slot] for i, slot in enumerate(frame)
                   if not isinstance(slot, str)) for t in topics)

# %% [markdown]
# It checks whether all four topic words come from the same topic.

# %%
# CORE: the share of sentences on one topic.
shares, samples = {}, {}
for rounds in [1, 2, 4, 8]:
    samples[rounds] = fill_in(500, rounds)
    shares[rounds] = np.mean([one_topic(r) for r in samples[rounds]])
    print(f"{rounds} rounds: {shares[rounds]:.0%} of the sentences stay on one topic")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_share(shares)

# %%
# CORE: one mixed sentence from a single round.
mixed = next(r for r in samples[1] if not one_topic(r))
print(" ".join(vocab[i] for i in mixed.tolist()))

# %% [markdown]
# **Answer:** 4 rounds are 4 passes, and 70% of sentences stay on one topic.
#
# With 1 round, every word is chosen without seeing the others, so topics mix.
# Two rounds do no better here. The first round goes to the four words that never change.
# With 4 rounds, two topic words come first and guide the last two. With 8, one comes at a time.
#
# The page uses the exact chances of the toy language. Our model learned them, so its numbers differ.
#
# As a rule, fewer rounds are faster and more rounds are more consistent.
# The order of the steps matters too, as the next cell shows.
#
# Open problems remain. The length must be chosen in advance.
# Old results are harder to reuse, because positions keep changing.
# Autoregressive models have had far more work put into them.
#
# **Guess first:** will 6 rounds beat 4 rounds? Will 7 rounds?

# %%
# CORE: how many words are visible after each round, and what comes out.
for rounds in [6, 7]:
    visible = [math.ceil(8 * (r + 1) / rounds) for r in range(rounds)]
    out = fill_in(500, rounds)
    print(f"{rounds} rounds, visible words {visible}: "
          f"{np.mean([one_topic(r) for r in out]):.0%} on one topic")

# %% [markdown]
# **Notice:** the first four visible words are the fixed ones. Topic words come after them.
# With 6 rounds, the first two topic words arrive together. Neither sees the other.
# With 7 rounds, the first topic word arrives alone. Later words see it and follow.
#
# > **Your turn.** Will 5 rounds do better or worse than 6?
# > Before you run it, work out the visible words after each round.

# %%
# CORE: try a number of rounds.
rounds = 5
print([math.ceil(8 * (r + 1) / rounds) for r in range(rounds)])
print(f"{np.mean([one_topic(r) for r in fill_in(500, rounds)]):.0%} on one topic")

# %% [markdown]
# **Notice:** much better than 6 rounds. The first topic word comes alone, at 5 visible words.
# Two more arrive together later, but both see it.
# What matters most is that a topic word is visible before others are chosen.
#
# ## 7. Which one, and when?
#
# **Why now:** we have six designs. Which one fits which problem?
#
# Here $n$ is the number of tokens and $w$ the window.
#
# | Design | Work | Memory while generating |
# |---|---|---|
# | Full attention | $n^2$ | grows with $n$ |
# | Sliding window | $n \cdot w$ | the last $w$ tokens |
# | Window plus global or full layers | between the two | between the two |
# | Linear attention | $n$ | constant |
# | State-space, selective | $n$ | constant |
# | Masked diffusion | rounds × a full pass | depends on the design |
#
# | Design | Exact lookup far back | Good for |
# |---|---|---|
# | Full attention | yes | general use, short and medium texts |
# | Sliding window | only through stacked layers | mostly local text |
# | Window plus global or full layers | through those tokens or layers | long documents |
# | Linear attention | weak, the weights are flat | very long streams |
# | State-space, selective | only what the gate kept | sensors, audio, very long input |
# | Masked diffusion | yes, it uses full attention | filling gaps in a text |
#
# **Guess first:** a sensor never stops sending numbers. Which design fits?
#
# **Answer:** a state-space model, because its memory stays constant.
#
# Constant memory and perfect recall exclude each other.
# A bounded state must forget something.
#
# ## Recap
#
# | Section | What you measured or built |
# |---|---|
# | 1. The bill | Full attention scores every pair, so work grows with the square of the length. |
# | 2. Windows | Leaving pairs out is linear. Stacked layers and global tokens reach further. |
# | 3. Linear attention | A state of fixed size replaces the table. It loses sharp focus. |
# | 4. Long windows | Accepting text is not the same as using it. |
# | 5. Running state | A gate bridges a long gap. A fixed decay of 0.9 does not. |
# | 6. Diffusion | All places are filled together, over several rounds. |
# | 7. Trade-offs | No design wins everywhere. |
#
# ## On your own machine
#
# With a real long-context model, test retrieval on **your** kind of documents.
# The pattern below uses invented names, so it does not run here.
#
# ```python
# fact = "The access code for the archive is 7341."
# for length in [2_000, 20_000, 100_000]:
#     for depth in [0.0, 0.25, 0.5, 0.75, 1.0]:
#         document = insert_sentence(load_filler_text(length), fact, at=depth)
#         answer = client.generate(document + "\n\nWhat is the access code?")
#         record(length, depth, correct="7341" in answer)
# ```
#
# Plot the share of right answers against length and depth.
# Then ask questions that need two distant sentences at once. One odd sentence is the easiest case.
#
# Next: the practice notebook.
