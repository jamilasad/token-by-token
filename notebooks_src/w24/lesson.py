# %% [markdown]
# # Week 24 · Reproducing GPT-2
#
# **GPT-2** is a language model from 2019. Its smallest size has 124 million parameters.
# A **parameter** is one number that training can change.
#
# This week asks one question. **What must be right before you let a model train for days?**
#
# **What we build**
#
# 1. The model, and a count of its parameters.
# 2. One table used for two jobs: **weight tying**.
# 3. A safe start, and a free test of the first loss.
# 4. The size of each step: weight decay, warmup, cosine, clipping.
# 5. A big batch from small ones: **gradient accumulation**.
# 6. Faster arithmetic: smaller number formats and fused attention.
# 7. A full training run on a tiny model, with its checks.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read it. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in the pictures of this notebook**
#
# | Color | Meaning |
# |---|---|
# | Amber | parameters (what is trained) |
# | Orange | a gradient |
# | Green | a result, or a value that is fine |
# | Teal | the reference we compare with |
# | Rose | lost, or a mistake |
# | Blue | an input |

# %% [markdown]
# **From earlier weeks.** You know AdamW and schedules (week 11) and cross-entropy (week 5).
# You know the GPT model class (week 21) and the training loop (week 10).
#
# **New this week:** the exact GPT-2 sizes, weight tying, and the checks for a long run.

# %%
# CORE: load the libraries and fix the random numbers.
import math, time
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
torch.set_num_threads(2)

# %% [markdown]
# A **seed** fixes the random numbers, so your run prints what you read here.
# `torch` is **PyTorch**, the library that computes the gradients for us.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, ORANGE = "#2747D4", "#B67D08", "#D2621C"
GREEN, TEAL, ROSE = "#129551", "#0B8A94", "#C62F45"
GRAY, INK = "#8A92A6", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def page_random(seed):
    """The random numbers of the lesson page, so that our numbers match it."""
    state, mask = seed, 0xFFFFFFFF

    def uniform():
        nonlocal state
        state = (state + 0x6D2B79F5) & mask
        t = state
        t = ((t ^ (t >> 15)) * (t | 1)) & mask
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & mask)) & mask
        return ((t ^ (t >> 14)) & mask) / 4294967296

    def normal():
        u, v = 0.0, 0.0
        while u == 0:
            u = uniform()
        while v == 0:
            v = uniform()
        return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)

    uniform.normal = normal
    uniform.int = lambda n: int(uniform() * n)
    return uniform


def draw_parts(parts, total, title):
    names, values = list(parts), list(parts.values())
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.barh(names, values, color=AMBER, height=0.62)
    for i, v in enumerate(values):
        ax.text(v + total * 0.006, i, f"{v:,}  ({v / total:.1%})", va="center")
    ax.invert_yaxis(); ax.set_xlim(0, max(values) * 1.45); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False); ax.set_title(title); plt.show()


def draw_tie(table, h, scores, names):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), width_ratios=[1, 1.3])
    ax = axes[0]
    for i, (name, row) in enumerate(zip(names, table)):
        ax.text(-0.15, i, name, ha="right", va="center")
        for j, v in enumerate(row):
            ax.add_patch(plt.Rectangle((j, i - 0.42), 0.94, 0.84, fc=AMBER, alpha=0.28))
            ax.text(j + 0.47, i, f"{v:g}", ha="center", va="center")
    ax.set_xlim(-1, 2.1); ax.set_ylim(3.6, -0.6); ax.axis("off")
    ax.set_title("one table: four tokens")
    axes[1].barh(names, scores, color=[GREEN if n == "cat" else GRAY for n in names])
    for i, v in enumerate(scores):
        axes[1].text(max(v, 0) + 0.04, i, f"{v:.2f}", va="center")
    axes[1].invert_yaxis(); axes[1].set_xlim(-0.45, 1.3); axes[1].axvline(0, color=INK)
    axes[1].set_title(f"job two: score = row · h, h = ({h[0]:.1f}, {h[1]:.1f})")
    plt.tight_layout(); plt.show()


def draw_stream(plain, scaled):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    n = range(1, len(plain) + 1)
    ax.plot(n, plain, color=ROSE, lw=2.2, label="without rule two")
    ax.plot(n, [math.sqrt(k) for k in n], ":", color=TEAL, lw=2, label="square root")
    ax.plot(n, scaled, color=GREEN, lw=2.2, label="with rule two")
    ax.set_xlabel("number of additions"); ax.set_ylabel("spread of the stream")
    ax.set_ylim(0); ax.legend(); ax.set_title("Adding 24 random vectors"); plt.show()


def draw_residual(plain, scaled):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(plain, color=ROSE, lw=2, label="0.02 everywhere")
    ax.plot(scaled, color=GREEN, lw=2, label="writing layers divided by sqrt(2L)")
    ax.set_xlabel("after block"); ax.set_ylabel("spread of the stream"); ax.set_ylim(0)
    ax.legend(); ax.set_title("At initialization, 24 blocks"); plt.show()


def draw_chances(names, chances, right):
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.bar(names, chances, color=[TEAL if n == right else GRAY for n in names])
    for i, v in enumerate(chances):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center")
    ax.set_ylim(0, 0.34); ax.set_title(f"A model that knows nothing (right: {right})")
    plt.show()


def draw_first_loss(spreads, losses, V):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(spreads, losses, "o-", color=ROSE, lw=2, label="first loss")
    ax.axhline(math.log(V), color=TEAL, ls="--", label=f"ln V = {math.log(V):.2f}")
    ax.set_xlabel("spread of the random scores"); ax.set_ylabel("first loss")
    ax.set_ylim(0); ax.legend()
    ax.set_title(f"Vocabulary {V:,}: strong scores cost"); plt.show()


def draw_schedule(values, marks, title):
    fig, ax = plt.subplots(figsize=(6.8, 3))
    ax.plot(values, color=GREEN, lw=2.4)
    for s in marks:
        ax.plot(s, values[s], "o", color=INK)
        ax.annotate(f"step {s}: {values[s]:.1f}", (s, values[s]), xytext=(8, 4),
                    textcoords="offset points")
    ax.set_xlabel("step"); ax.set_ylabel("learning rate (× 0.0001)"); ax.set_ylim(0, 7)
    ax.set_title(title); plt.show()


def draw_cosine(values):
    plt.figure(figsize=(6, 2.8)); plt.plot(values, color=GREEN, lw=2.2)
    plt.xlabel("step"); plt.ylabel("learning rate")
    plt.title("30 steps of warmup, then cosine decay to a tenth"); plt.show()


def _arrow(ax, start, step, color, label=None, style="-"):
    ax.annotate("", xy=(start[0] + step[0], start[1] + step[1]), xytext=tuple(start),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.4, ls=style,
                                shrinkA=0, shrinkB=0))
    if label:
        ax.plot([], [], color=color, ls=style, lw=2.4, label=label)


def draw_clip(cases):
    """cases: list of (title, gradient before, gradient after)."""
    fig, axes = plt.subplots(1, len(cases), figsize=(4 * len(cases), 3.6),
                             squeeze=False)
    for ax, (title, before, after) in zip(axes[0], cases):
        ax.add_patch(plt.Circle((0, 0), 1, fc="none", ec=GRAY, ls="--", lw=1.5))
        _arrow(ax, (0, 0), before, ORANGE, "before", ":")
        _arrow(ax, (0, 0), after, GREEN if "cut" not in title else ROSE, "after")
        ax.set_xlim(-1.2, 2.8); ax.set_ylim(-1.2, 2.8); ax.set_aspect("equal")
        ax.set_title(title, fontsize=10.5); ax.legend(loc="upper left")
    plt.tight_layout(); plt.show()


def draw_examples(X, Y):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    dots = ax.scatter(X[:, 0], X[:, 1], c=Y, cmap="Greens", s=16,
                      edgecolors=GRAY, linewidths=0.5)
    ax.set_xlabel("first input"); ax.set_ylabel("second input")
    fig.colorbar(dots, label="target"); ax.set_title("The 512 examples"); plt.show()


def draw_arrows(micro, big, true, summed=None):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    tip = np.zeros(2)
    for i, g in enumerate(micro):
        part = g if summed is not None else g / len(micro)
        _arrow(ax, tip, part, ROSE if summed is not None else ORANGE)
        side = np.array([-part[1], part[0]]) / np.linalg.norm(part)
        gap = 11 if i == 3 and summed is None else -11     # keep the number clear
        ax.annotate(str(i + 1), tip + part / 2, xytext=tuple(gap * side), color=INK,
                    textcoords="offset points", ha="center", va="center")
        tip = tip + part
    _arrow(ax, (0, 0), big, GREEN, "one big batch", "--")
    _arrow(ax, (0, 0), true, TEAL, "true gradient (all 512)", ":")
    name = "only added (mistake)" if summed is not None else "divided by 4, added"
    ax.plot([], [], color=ROSE if summed is not None else ORANGE, lw=2.4, label=name)
    reach = summed if summed is not None else big
    ax.set_xlim(min(reach[0], -1.4) - 0.4, 0.4)
    ax.set_ylim(min(reach[1], -1.0) - 0.4, 0.9)
    ax.set_aspect("equal"); ax.legend(loc="upper left")
    ax.set_title("Four micro-batch gradients, tip to tail"); plt.show()


def draw_noise(sizes, noise, title, ylabel):
    plt.figure(figsize=(5.4, 3.2))
    plt.loglog(sizes, noise, "o-", color=ORANGE, label="measured")
    plt.loglog(sizes, [noise[0] / math.sqrt(b) for b in sizes], ":", color=TEAL,
               label="1/sqrt(B)")
    plt.xticks(sizes, [str(s) for s in sizes]); plt.minorticks_off()
    plt.xlabel("batch size B"); plt.ylabel(ylabel); plt.legend()
    plt.title(title); plt.show()


def draw_ids(tables):
    """tables: list of (title, integer table)."""
    fig, axes = plt.subplots(1, len(tables), figsize=(4.6 * len(tables), 3),
                             squeeze=False)
    for ax, (title, t) in zip(axes[0], tables):
        im = ax.imshow(t, cmap="Blues", aspect="auto", vmin=0, vmax=127)
        ax.set_title(title); ax.set_xlabel("position")
    axes[0][0].set_ylabel("sequence")
    fig.colorbar(im, ax=axes[0].tolist(), label="token id"); plt.show()


def draw_formats():
    fig, ax = plt.subplots(figsize=(9, 2.6))
    rows = [("float32", 8, 23), ("float16", 5, 10), ("bfloat16", 8, 7)]
    for y, (name, e, m) in enumerate(rows):
        x = 0
        for width, color, text in [(1, GRAY, ""), (e, BLUE, f"size: {e}"),
                                   (m, AMBER, f"digits: {m}")]:
            ax.add_patch(plt.Rectangle((x, y - 0.35), width, 0.7, fc=color,
                                       alpha=0.32, ec=color, lw=1.5))
            ax.text(x + width / 2, y, text, ha="center", va="center")
            x += width
        ax.text(-0.5, y, name, ha="right", va="center")
    ax.set_xlim(-5.5, 33); ax.set_ylim(2.6, -0.6); ax.axis("off")
    ax.set_title("Bits of one number: sign (gray), size, digits"); plt.show()


def draw_story(data, split, counts):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), width_ratios=[1.3, 1])
    axes[0].barh([0], [split], color=BLUE); axes[0].barh([0], [len(data) - split],
                 left=split, color=GRAY)
    axes[0].text(split / 2, 0, f"training: {split:,}", color="white", ha="center",
                 va="center")
    axes[0].text(len(data), 0.55, f"held out: {len(data) - split}", ha="right")
    axes[0].set_yticks([]); axes[0].set_ylim(-0.8, 0.8)
    axes[0].set_title(f"The story: {len(data):,} tokens")
    names = ["space" if c == " " else c for c, _ in counts]
    axes[1].bar(names, [n for _, n in counts], color=BLUE)
    axes[1].set_title("Most frequent characters")
    plt.tight_layout(); plt.show()


def draw_run(hist):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].plot(hist[:, 0], color=ROSE)
    axes[0].axhline(math.log(128), color=TEAL, ls="--", label="ln 128")
    axes[0].set_title("training loss"); axes[0].set_xlabel("step"); axes[0].legend()
    axes[1].plot(hist[:, 2], color=GREEN)
    axes[1].set_title("learning rate"); axes[1].set_xlabel("step")
    plt.tight_layout(); plt.show()


def draw_warmup(runs, frequency_only):
    plt.figure(figsize=(6.6, 3.6))
    for w, color, name in [(1, ROSE, "no warmup"), (30, GREEN, "30 steps of warmup")]:
        for k, r in enumerate(runs[w]):
            plt.plot(r, color=color, lw=1.6, alpha=1 - 0.45 * k,
                     label=name if k == 0 else None)
    plt.axhline(frequency_only, color=GRAY, ls=":", label="letter frequencies only")
    plt.xlabel("step"); plt.ylabel("training loss"); plt.legend()
    plt.title("Two seeds each, peak learning rate 0.003"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. The model in five numbers
#
# **Why now:** your data is ready (week 23). Now we need the model that reads it.
# We also need a way to know that our copy is right.
#
# A **configuration** is a short list of sizes. Five numbers describe GPT-2.
#
# `@dataclass` writes the `__init__` of a class for you. A line such as `n_layer: int = 12` gives a name, its type and its default.

# %%
# CORE: the five numbers. The defaults are GPT-2 small.
@dataclass
class GPTConfig:
    vocab_size: int = 50257
    context: int = 1024
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768

# %% [markdown]
# | Name | Meaning | GPT-2 small |
# |---|---|---|
# | `vocab_size` | number of different tokens | 50,257 |
# | `context` | longest input, in tokens | 1,024 |
# | `n_layer` | number of blocks | 12 |
# | `n_head` | attention heads in each block | 12 |
# | `d_model` | width: numbers for each token | 768 |
#
# We train a **tiny** copy. It has the same structure and smaller sizes.

# %%
# CORE: the real sizes and the tiny sizes.
gpt2_small = GPTConfig()
tiny = GPTConfig(vocab_size=128, context=64, n_layer=4, n_head=4, d_model=64)
print(gpt2_small)
print(tiny)

# %% [markdown]
# **Notice:** only the numbers differ. The code of the model is the same for both.
#
# The block is the **pre-norm** block of week 20. It normalizes first, then works, then adds.
#
# - One linear layer makes queries, keys and values together. We split its output in three.
# - Two layers write into the **residual stream**, the running sum of week 20.
# - We mark them `writes_residual`, because they start smaller.

# %%
# CORE: attention with several heads (week 19).
class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head = c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.proj.writes_residual = True

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = [t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2)
                   for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.qkv` | One table that makes q, k and v: width `d` in, `3d` out. |
# | `self.proj` | Mixes the heads and writes into the stream. |
# | `.view(...).transpose(1, 2)` | Cuts the width into `n_head` pieces. |
# | `is_causal=True` | A token sees only itself and earlier tokens. |

# %%
# CORE: the feed-forward layer.
class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up = nn.Linear(c.d_model, 4 * c.d_model)
        self.down = nn.Linear(4 * c.d_model, c.d_model)
        self.down.writes_residual = True

    def forward(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.up` | Widens from `d` to `4d` numbers. |
# | `F.gelu` | A smooth bend between the two tables (week 9). |
# | `self.down` | Narrows back to `d` and writes into the stream. |

# %%
# CORE: the block around both parts.
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(c.d_model), Attention(c)
        self.ln2, self.mlp = nn.LayerNorm(c.d_model), MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.ln1`, `self.ln2` | Layer norms: they keep the numbers at a steady size. |
# | `x = x + ...` | Adds to the stream. Nothing is replaced. |

# %%
# CORE: the whole model. The class would become GPT-2 with the default sizes.
class GPT(nn.Module):
    def __init__(self, c, tie=True):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.pos = nn.Embedding(c.context, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if tie:
            self.head.weight = self.tok.weight        # one tensor, used in two places
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            std = 0.02                                                  # rule one
            if getattr(m, "writes_residual", False):
                std *= (2 * self.c.n_layer) ** -0.5                     # rule two
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids, targets=None):
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.tok(ids) + self.pos(pos)
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(
            logits.flatten(0, 1), targets.flatten())
        return logits, loss

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.tok`, `self.pos` | The token table and the table of **learned positions**. |
# | `self.ln_f` | One last layer norm, after all blocks. |
# | `self.head` | Turns each final vector into one score for each token. |
# | `self.head.weight = ...` | Weight tying, section 2. |
# | `_init` | Fills the tables with small random numbers, section 3. |
# | `F.cross_entropy` | The loss of week 5. |
#
# The scores are called **logits**. Let us run the tiny model once.
#
# **Guess first:** what shape have the logits for 2 sequences of 10 tokens?

# %%
# CORE: one pass through the tiny model, on random tokens.
model = GPT(tiny)
logits, loss = model(torch.randint(0, 128, (2, 10)), torch.randint(0, 128, (2, 10)))
print("logits:", tuple(logits.shape), "  loss:", round(loss.item(), 3))

# %% [markdown]
# **Notice:** one score for each of the 128 tokens, at each of the 2 × 10 positions.
#
# ### Count one block of GPT-2 small
#
# The width is 768. One table of 768 × 768 holds 589,824 numbers.
# A **bias** is the extra number added to each output of a layer.

# %%
# CORE: count one block by hand.
d = 768
attention = 4 * d * d + 4 * d                  # four d x d tables, plus biases
feed_forward = 2 * d * (4 * d) + 5 * d         # up and down, plus biases
block = attention + feed_forward + 4 * d       # two layer norms
print(f"attention    {attention:>11,}\nfeed-forward {feed_forward:>11,}")
print(f"one block    {block:>11,}\ntwelve blocks {12 * block:>10,}")

# %% [markdown]
# **Notice:** the feed-forward layers hold twice as many numbers as attention.
#
# **Your turn:** the token table has 38,597,376 numbers.
# Which is larger, five blocks or the token table?

# %%
# CORE: five blocks against the token table.
print(f"five blocks : {5 * block:,}")
print(f"token table : {50257 * d:,}")

# %% [markdown]
# **Answer:** the token table.
#
# ### The same count as a formula
#
# With width $d$, vocabulary $V$, context $T$ and $L$ blocks:
#
# | Part | Parameters |
# |---|---|
# | token table | $V d$ |
# | position table | $T d$ |
# | attention, per block | $4d^2 + 4d$ |
# | feed-forward, per block | $8d^2 + 5d$ |
# | two layer norms, per block | $4d$ |
# | last layer norm | $2d$ |
# | output layer | $0$ if tied, $V d$ if not |

# %%
# CORE: the formula, part by part.
def count_formula(c, tied=True):
    d = c.d_model
    parts = {
        "token embedding": c.vocab_size * d,
        "position embedding": c.context * d,
        "attention": c.n_layer * (4 * d * d + 4 * d),
        "feed-forward": c.n_layer * (8 * d * d + 5 * d),
        "layer norms": c.n_layer * 4 * d + 2 * d,
        "output layer": 0 if tied else c.vocab_size * d,
    }
    return parts, sum(parts.values())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `d = c.d_model` | The width. |
# | `parts = {...}` | One entry for each row of the table above. |
# | `c.n_layer * (...)` | A per-block count, times the number of blocks. |
# | `sum(parts.values())` | The total. |
#
# A formula can be wrong. So we check it against the real count of the tiny model.

# %%
# CORE: formula against the real tensors.
def count_actual(m):
    return sum(p.numel() for p in m.parameters())    # a shared tensor counts once

for tie in [True, False]:
    print(f"tied={tie!s:5}  formula {count_formula(tiny, tie)[1]:,}"
          f"   actual {count_actual(GPT(tiny, tie)):,}")

# %% [markdown]
# **Notice:** they agree, tied and untied. So we can trust the formula for sizes we do not build.

# %%
# CORE: the real GPT-2 small.
parts, total = count_formula(gpt2_small)
for name, n in parts.items():
    print(f"{name:>20} {n:12,}  {100 * n / total:5.1f}%")
print(f"{'total':>20} {total:12,}")
print(f"without weight tying: {count_formula(gpt2_small, tied=False)[1]:,}")
print(f"as float32 (4 bytes each): {4 * total / 1e9:.2f} GB")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_parts(parts, total, "GPT-2 small: where the parameters are")

# %% [markdown]
# That total gives the name "GPT-2 124M".
# About two thirds are in the blocks, mostly in the feed-forward layers.
#
# The token table alone is 31%.
#
# GPT-2 has four sizes. They differ in the number of blocks, the width and the heads.
#
# **Guess first:** in the largest size, does the share of the token table grow or shrink?

# %%
# CORE: the four sizes of GPT-2.
sizes = {"small": (12, 768), "medium": (24, 1024),
         "large": (36, 1280), "XL": (48, 1600)}
for name, (L, width) in sizes.items():
    parts, total = count_formula(GPTConfig(n_layer=L, d_model=width))
    share = parts["token embedding"] / total
    print(f"{name:>6}: {total:13,}   token table {share:5.1%}")

# %% [markdown]
# **Answer:** it shrinks. The table grows with `d`. The blocks grow with `L × d²`.
#
# **Guess first:** double the width and keep the layers. How much larger do the blocks get?

# %%
# CORE: double the width, keep 12 blocks.
def blocks_only(width):
    parts = count_formula(GPTConfig(d_model=width))[0]
    return parts["attention"] + parts["feed-forward"] + parts["layer norms"]

print(f"{blocks_only(1536) / blocks_only(768):.2f} times larger")

# %% [markdown]
# **Answer:** about 4 times. The tables inside a block have `d × d` numbers.
#
# **Keep this:** five sizes fix every parameter, and a formula checked small can be trusted big.

# %% [markdown]
# ## 2. One table, two jobs
#
# **Why now:** the token table is large. It could be used twice.
#
# - **Job one:** a token id picks a row of the table. That row is the token's vector.
# - **Job two:** the final vector `h` is compared with every row. Each row gives a score.
#
# Using one table for both jobs is **weight tying**.
#
# Here are four tokens with two numbers each. The right next token is `runs`.

# %%
# CORE: a table of four tokens.
names = ["cat", "dog", "runs", "the"]
table = torch.tensor([[1.0, 0.5], [0.9, 0.6], [-0.6, 0.8], [0.1, -0.9]])
h = 0.8 * table[0]        # "times 0.8" stands in for twelve blocks
print("h =", [round(v, 2) for v in h.tolist()])

# %% [markdown]
# **Notice:** `h` is the row of `cat`, after the model in between.
#
# **Guess first:** `cat` gets the score 1.00. The row of `dog` is almost the same. What is its score?

# %%
# CORE: job two. Each row times h gives a score.
scores = table @ h
for name, s in zip(names, scores.tolist()):
    print(f"{name:>5}: {s:5.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tie(table.tolist(), h.tolist(), scores.tolist(), names)

# %% [markdown]
# **Answer:** about 1: it is 0.96. Similar rows get similar scores.
#
# The gradient reaches the row of `cat` from both jobs.
# To see the two parts, we use two copies of the table.

# %%
# CORE: two copies, to see each job's gradient for "cat".
top, bottom = table.clone().requires_grad_(), table.clone().requires_grad_()
scores = bottom @ (0.8 * top[0])              # top: job one, bottom: job two
F.cross_entropy(scores, torch.tensor(2)).backward()         # 2 is "runs"
g1, g2 = top.grad[0], bottom.grad[0]
for label, g in [("from job one", g1), ("from job two", g2), ("tied, sum", g1 + g2)]:
    print(f"{label:>14}: ({g[0]:.2f}, {g[1]:.2f})")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `requires_grad_()` | Asks PyTorch for the gradient of this copy. |
# | `.backward()` | Computes the gradients. |
# | `g1 + g2` | With one tensor, the two gradients add up. |
#
# The last digit of the sum can differ from adding the rounded numbers.
#
# **Your turn:** someone copies the values into two tables, instead of sharing one tensor.
# After one step, are the two rows of `cat` still equal?

# %%
# CORE: one step with rate 0.2, copied against shared.
def show(name, row):
    print(f"{name:>24}: ({row[0]:.2f}, {row[1]:.2f})")

show("copied, job one table", table[0] - 0.2 * g1)
show("copied, job two table", table[0] - 0.2 * g2)
show("shared, one table", table[0] - 0.2 * (g1 + g2))

# %% [markdown]
# **Answer:** no. The copies drift apart after the first step.
# Tying means the same tensor in memory, not two equal copies.
#
# The page asks which first number makes `dog` score the same as `cat`.

# %%
# CORE: change the first number of "dog".
for first in (0.90, 0.95, 1.00):
    score = float(torch.tensor([first, 0.6]) @ h)
    print(f"dog = ({first:.2f}, 0.60): score {score:.2f}")

# %% [markdown]
# **Notice:** 0.95 gives exactly the score of `cat`.
#
# ### Tying in the model
#
# | Line | What it does |
# |---|---|
# | `self.tok = nn.Embedding(V, d)` | The table: `V` rows of `d` numbers. |
# | `self.head = nn.Linear(d, V, bias=False)` | The output layer: also `V × d` numbers. |
# | `self.head.weight = self.tok.weight` | Points the output layer at the same tensor. |
#
# **Guess first:** we change one entry of the token table. What happens to the output layer?

# %%
# CORE: one tensor, two names.
model = GPT(tiny)
print("same memory:", model.head.weight.data_ptr() == model.tok.weight.data_ptr())
with torch.no_grad():
    keep = model.tok.weight[5, 0].item()
    model.tok.weight[5, 0] = 123.0
    print("changed the embedding; the output layer now holds:",
          model.head.weight[5, 0].item())
    model.tok.weight[5, 0] = keep

# %% [markdown]
# **Answer:** it changes too, because it is the same tensor.
#
# How much does tying save in GPT-2 small?

# %%
# CORE: the saving.
untied = count_formula(gpt2_small, tied=False)[1]
saved = 50257 * 768
print(f"saved {saved:,} of {untied:,}: {saved / untied:.1%}")
print(f"10,000 tokens and width 100 save {10_000 * 100:,}")

# %% [markdown]
# **Notice:** about a quarter of the untied model.
#
# It makes sense: both jobs ask what a token means.
# The price: one table must serve two jobs, and cannot fit each one alone.
#
# **Keep this:** tying uses one tensor for reading tokens in and scoring tokens out.

# %% [markdown]
# ## 3. A fair start
#
# **Why now:** the model is built, but its numbers are random. Which random numbers are safe?
#
# **Rule one:** draw each weight with a small spread, 0.02. Biases start at zero.
# The **spread** (standard deviation) is the typical distance from zero.
#
# ### Rule two: keep the stream quiet
#
# Each block adds two vectors to the residual stream. So 12 blocks add 24 vectors.
#
# Take random vectors of 400 numbers, each with spread 1. Add them one after the other.
#
# `page_random(4)` gives the random numbers of the lesson page. `random.normal()` draws the next one.
#
# **Guess first:** after 24 additions, is the spread about 1, about 5 or about 24?

# %%
# CORE: add 24 random vectors, one after the other.
random = page_random(4)
vectors = np.array([[random.normal() for i in range(400)] for k in range(24)])
plain = vectors.cumsum(axis=0).std(axis=1)
for k in (1, 4, 9, 16, 24):
    print(f"after {k:2d} additions: spread {plain[k - 1]:.2f}")
print(f"square root of 24: {math.sqrt(24):.2f}")

# %% [markdown]
# **Answer:** about 5. Plus and minus partly cancel, so it is not 24.
#
# Rule two divides by that growth. Each added vector is multiplied by $1/\sqrt{2L}$.
# Here $L$ is the number of blocks.

# %%
# CORE: rule two, on the same vectors.
factor = 1 / math.sqrt(24)
scaled = (factor * vectors).cumsum(axis=0).std(axis=1)
print(f"factor {factor:.3f}   spread at the end {scaled[-1]:.2f}")
print(f"for 12 blocks: 0.02 / {math.sqrt(24):.1f} = {0.02 / math.sqrt(24):.4f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_stream(plain, scaled)

# %% [markdown]
# **Notice:** the rose line follows the square root. The green line ends near 1.
#
# In a formula, the spread of the layers that write to the stream is $0.02 / \sqrt{2L}$.
#
# **Guess first:** for which number of blocks does the stream grow 8 times without rule two?

# %%
# CORE: the growth is the square root of 2L.
for L in (12, 24, 32, 48):
    print(f"{L} blocks: growth about {math.sqrt(2 * L):.1f}")

# %% [markdown]
# **Answer:** 32 blocks.
#
# Now the same effect in a real model: 24 blocks of width 64.

# %%
# CORE: the spread of the stream after each block, at the start.
def residual_spread(scale_residual, n_layer=24):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=128, context=64, n_layer=n_layer, n_head=4, d_model=64)
    m = GPT(cfg)
    if not scale_residual:
        for mod in m.modules():
            if getattr(mod, "writes_residual", False):
                mod.weight.data *= (2 * n_layer) ** 0.5       # undo rule two
    ids = torch.randint(0, 128, (8, 64))
    with torch.no_grad():
        x = m.tok(ids) + m.pos(torch.arange(64))
        spreads = [x.std().item()]
        for b in m.blocks:
            x = b(x); spreads.append(x.std().item())
    return spreads

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `torch.manual_seed(0)` | The same random numbers for both versions. |
# | `mod.weight.data *= ...` | Removes rule two, to see what it prevents. |
# | `torch.no_grad()` | We only measure, so no gradients are needed. |
# | `x = b(x)` | One block reads the stream and adds to it. |

# %%
# CORE: compare both versions.
loud, quiet = residual_spread(False), residual_spread(True)
print(f"growth from first to last: {loud[-1] / loud[0]:.2f} times without scaling,"
      f" {quiet[-1] / quiet[0]:.2f} times with it")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_residual(loud, quiet)

# %% [markdown]
# **Notice:** with rule two the stream stays almost level.
#
# ### A free test
#
# A fresh model knows nothing. So each token should get the same chance, $1/V$.
# The **loss** is $-\ln$ of the chance of the right token.
#
# **Your turn:** there are four tokens. What chance does each get, and what is the loss?

# %%
# CORE: four tokens, equal scores.
chances = torch.softmax(torch.zeros(4), dim=0)
print("chances:", chances.tolist())
print(f"loss: {-math.log(chances[2]):.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_chances(names, chances.tolist(), "runs")

# %% [markdown]
# **Answer:** 0.25 and 1.39. For $V$ tokens the loss is $-\ln(1/V) = \ln V$.

# %%
# CORE: the free test value for some vocabularies.
for V in (50, 1000, 50257):
    print(f"V = {V:6,}   ln V = {math.log(V):.2f}")

# %% [markdown]
# **Notice:** write this number down before a run. It costs nothing.
#
# The model knows nothing, but its scores need not be equal. Take random scores.
#
# **Guess first:** with a spread of 5, does the first loss fall, stay or rise?

# %%
# CORE: random scores for 50,257 tokens, averaged over every possible right token.
random = page_random(5)
z = torch.tensor([random.normal() for i in range(50257)], dtype=torch.float64)

def first_loss(spread, V):
    scores = spread * z[:V]
    return (torch.logsumexp(scores, 0) - scores.mean()).item()

for spread in (0.3, 5):
    print(f"spread {spread}: first loss {first_loss(spread, 50257):.2f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `page_random(5)` | The random numbers of the page. |
# | `spread * z[:V]` | One random score for each of `V` tokens. |
# | `logsumexp - mean` | The average loss over all possible right tokens. |
#
# **Answer:** it rises. Strong scores are strong opinions about the wrong tokens.
#
# **Guess first:** 1,000 tokens. What is the largest whole spread with a first loss under 9?

# %%
# CORE: try whole-number spreads.
spreads = [0, 1, 2, 3, 4, 5]
losses = [first_loss(s, 1000) for s in spreads]
for s, value in zip(spreads, losses):
    print(f"spread {s}: first loss {value:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_first_loss(spreads, losses, 1000)

# %% [markdown]
# **Answer:** 2.
#
# Now the same test on real tiny models.
# We also make the mistake of leaving the token table at spread 1.0.

# %%
# CORE: the first loss, good start against bad start.
def first_losses(V):
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=V, context=64, n_layer=4, n_head=4, d_model=64))
    ids, tgt = torch.randint(0, V, (16, 64)), torch.randint(0, V, (16, 64))
    good = m(ids, tgt)[1].item()
    with torch.no_grad():
        m.tok.weight *= 50            # spread 1.0, PyTorch's default for embeddings
    return good, m(ids, tgt)[1].item()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `ids, tgt` | Random tokens and random right answers. |
# | `good = ...` | The first loss with rule one. |
# | `m.tok.weight *= 50` | The mistake: 50 times 0.02 is 1.0. |
# | `return ...` | Both losses, to compare. |
#
# The data here are random ids. This picture shows 16 sequences of 64 ids.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_ids([("random inputs, V = 128", torch.randint(0, 128, (16, 64),
                                  generator=torch.Generator().manual_seed(0)))])

# %%
# CORE: three vocabularies.
print("GPT-2 vocabulary: ln(50257) =", round(math.log(50257), 2))
for V in [128, 1000, 4000]:
    good, bad = first_losses(V)
    print(f"V = {V:5d}   ln V = {math.log(V):.2f}   first loss {good:.2f}"
          f"   with embeddings at std 1.0: {bad:.2f}")

# %% [markdown]
# **Notice:** the good start is within 0.02 of $\ln V$. The bad start is above 60.
#
# With tied weights, a large token table also makes the output scores large.
#
# **Keep this:** the first loss should be close to $\ln V$. If not, look at the start values.

# %% [markdown]
# ## 4. The size of each step
#
# **Why now:** the start is fair. Now the model must move.
#
# ### Weight decay, but not for everything
#
# **Weight decay** (week 11) pulls weights a little toward zero at every step.
# It helps for tables, where many small weights share the work.
#
# A bias or a layer-norm gain has one number for each channel. Pulling it to zero only hurts.
#
# | Tensor in GPT-2 small | Shape | Decayed? |
# |---|---|---|
# | token table | 50,257 × 768 | yes |
# | query, key, value matrix | 768 × 2,304 | yes |
# | bias | 768 | no |
# | gain of a layer norm | 768 | no |
#
# The rule: decay a tensor if it has two or more dimensions.

# %%
# CORE: AdamW with two groups of parameters.
def make_optimizer(model, lr, weight_decay=0.1):
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `params` | All tensors that training changes. |
# | `p.dim() >= 2` | A table: decayed. |
# | `p.dim() < 2` | A list: not decayed. |
# | `AdamW(groups, ...)` | The optimizer of week 11, with one setting for each group. |
#
# **Guess first:** which group of the tiny model has more tensors?

# %%
# CORE: count both groups.
opt = make_optimizer(GPT(tiny), lr=1e-3)
for g in opt.param_groups:
    print(f"weight decay {g['weight_decay']}: {len(g['params'])} tensors, "
          f"{sum(p.numel() for p in g['params']):,} numbers")

# %% [markdown]
# **Notice:** the second group has more tensors, but very few numbers.
#
# ### Warm up, then cool down
#
# The **learning rate** sets the size of each step (week 6).
# A **schedule** changes it during the run.
#
# - **Warmup:** it rises in a straight line from almost zero to the peak.
# - **Cosine decay:** then it falls smoothly to a floor, here a tenth of the peak.

# %%
# CORE: the learning rate at any step.
def lr_at(step, max_lr, warmup, total, min_ratio=0.1):
    if step < warmup:
        return max_lr * (step + 1) / warmup              # never exactly zero
    if step >= total:
        return max_lr * min_ratio
    t = (step - warmup) / (total - warmup)               # goes from 0 to 1
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `step < warmup` | Warmup: a share of the peak, growing step by step. |
# | `step >= total` | After the run: stay at the floor. |
# | `t` | How far the decay has gone. |
# | `0.5 * (1 + cos(pi * t))` | Falls smoothly from 1 to 0. |
#
# **Guess first:** 1,000 steps, peak 0.0006, warmup 100. What is the rate halfway down, at step 550?

# %%
# CORE: the run of the page. Values are in units of 0.0001.
page = [lr_at(s, 6.0, 100, 1000) for s in range(1000)]
for s in (49, 99, 550, 582, 999):
    print(f"step {s:3d}: {page[s]:.1f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_schedule(page, [49, 99, 550, 999], "1,000 steps: warmup, then cosine")

# %% [markdown]
# **Answer:** 3.3, the middle of 6.0 and 0.6. It is not half of the peak.
# The rate is back at 3.0 near step 582.
#
# Halfway through warmup, at step 49, the rate is 3.0.
#
# A shorter run has the same shape. Here are 300 steps with 30 steps of warmup.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_cosine([lr_at(s, 6e-4, 30, 300) for s in range(300)])

# %%
# CORE: three points of the short run.
print("step 0:", lr_at(0, 6e-4, 30, 300), "  step 29:", lr_at(29, 6e-4, 30, 300),
      "  step 165:", round(lr_at(165, 6e-4, 30, 300), 6))

# %% [markdown]
# **Notice:** step 0 is small but not zero. The long digits are only rounding in the computer.
#
# ## 5. Clip the gradient
#
# **Why now:** the schedule sets the usual step. One bad batch can still make a huge one.
#
# Treat all gradients as one long list of numbers. Its length is the **global norm**.
# **Clipping:** if the length is above a limit `c`, shrink the whole list to length `c`.
#
# Start with a gradient of two entries and the limit 1.

# %%
# CORE: clip a gradient g to the limit c.
def clip(g, c=1.0):
    length = np.linalg.norm(g)
    return g * c / length if length > c else g

short, long = np.array([0.3, 0.4]), np.array([2.4, 1.8])
for g in (short, long):
    print(g, "length", round(np.linalg.norm(g), 2), "->", clip(g).round(2))

# %% [markdown]
# **Notice:** the short one is unchanged. The long one has every entry multiplied by 1/3.
#
# In a formula, when the length $\lVert g \rVert$ is over $c$:
#
# $$g \leftarrow g \cdot \frac{c}{\lVert g \rVert}$$
#
# **Guess first:** another idea cuts each entry at 1. What changes, besides the length?

# %%
# CORE: cut each entry, against clipping the length.
cut = np.minimum(long, 1.0)
for name, g in [("before", long), ("clipped", clip(long)), ("cut", cut)]:
    print(f"{name:>8}: {g.round(2)}  angle {math.degrees(math.atan2(g[1], g[0])):.1f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_clip([("inside the circle", short, clip(short)),
           ("clipped: same direction", long, clip(long)),
           ("cut at 1: turned", long, cut)])

# %% [markdown]
# **Answer:** the direction. It turns from 36.9 to 45 degrees.
#
# **Guess first:** which limit multiplies (2.4, 1.8) by 0.5? A second one: length 8, limit 2.

# %%
# CORE: the factor is the limit divided by the length.
print("limit 1.5:", clip(long, c=1.5), " factor", 1.5 / np.linalg.norm(long))
print("length 8, limit 2: factor", 2 / 8)

# %% [markdown]
# **Answer:** 1.5, and 0.25.
#
# PyTorch does this for all tensors at once. We make a gradient that is too large.

# %%
# CORE: clipping in the tiny model.
torch.manual_seed(0)
m = GPT(tiny)
loss = m(torch.randint(0, 128, (4, 32)), torch.randint(0, 128, (4, 32)))[1]
(loss * 20).backward()                                  # an artificially large gradient
before = torch.cat([p.grad.flatten() for p in m.parameters()])
norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
after = torch.cat([p.grad.flatten() for p in m.parameters()])

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `before`, `after` | All gradients as one list, before and after clipping. |
# | `loss * 20` | Makes the gradient 20 times too large, on purpose. |
# | `clip_grad_norm_` | Clips in place and returns the length **before** clipping. |
# | `cosine_similarity` | 1 means the same direction. |

# %%
# CORE: what clipping did.
print(f"norm before {norm:.2f}   after {after.norm():.4f}   "
      f"cosine between them {F.cosine_similarity(before, after, dim=0):.4f}")

# %% [markdown]
# **Notice:** the length went from 44.68 to 1, with the same direction.
# Log that returned length. A sudden spike is an early sign of trouble.
#
# **Keep this:** clipping makes a long gradient shorter and never turns it.

# %% [markdown]
# ## 6. A big batch from small ones
#
# **Why now:** good gradients need large batches. Large batches do not fit in memory.
#
# A **micro-batch** is a small piece of a batch. **Accumulation** adds the gradients of several pieces.
# The optimizer steps once, after the last piece.
#
# **Your turn:** four micro-batches have mean losses 2, 4, 6 and 8.
# What is the mean of all of them together? What do you get if you only add?

# %%
# CORE: mean against sum.
losses = [2, 4, 6, 8]
print("mean of all:", sum(losses) / 4)
print("only added :", sum(losses))
print("each divided by 4, then added:", sum(v / 4 for v in losses))

# %% [markdown]
# **Answer:** 5 and 20. So each micro-batch loss is divided by the number of micro-batches.
#
# Now with gradients. The page has 512 examples with two inputs each.
# The model has two weights, both zero.

# %%
# CORE: the 512 examples of the page.
random = page_random(21)
X, Y = np.zeros((512, 2)), np.zeros(512)
for i in range(512):
    a, b = random.normal(), random.normal()
    X[i], Y[i] = (a, b), 1.1 * a + 0.8 * b + 0.8 * random.normal()

# %% [markdown]
# **Notice:** the target grows with both inputs, plus some noise. The picture shows it.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_examples(X, Y)

# %% [markdown]
# **The true gradient** uses all 512 examples. A batch only estimates it.

# %%
# CORE: one gradient per example, then four micro-batches of 4.
G = -Y[:, None] * X                    # gradient of each example at zero weights
true = G.mean(axis=0)
random = page_random(3 * 101 + 9)
micro = [np.mean([G[random.int(512)] for k in range(4)], axis=0) for i in range(4)]
for i, g in enumerate(micro):
    print(f"micro-batch {i + 1}: {g.round(2)}")

# %% [markdown]
# **Notice:** four different estimates of the same true gradient.
#
# **Guess first:** divide each by 4 and add. Where does the arrow of one big batch of 16 end?

# %%
# CORE: accumulate, and compare with the batch of 16.
big = np.mean(micro, axis=0)
accumulated = sum(g / 4 for g in micro)
print("accumulated:", accumulated.round(2), " big batch:", big.round(2))
print(f"length {np.linalg.norm(big):.2f}   true gradient {true.round(2)}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_arrows(micro, big, true)

# %% [markdown]
# **Answer:** at the same point.
#
# **Your turn:** someone forgets to divide by 4. Is the direction wrong, the length, or both?

# %%
# CORE: only add (the mistake).
summed = sum(micro)
print("only added:", summed.round(2), f" length {np.linalg.norm(summed):.2f}")
print(f"big batch : {big.round(2)}  length {np.linalg.norm(big):.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_arrows(micro, big, true, summed=summed)

# %% [markdown]
# **Answer:** only the length. It is 4 times too long.
# Clipping and Adam partly hide this mistake, so it can live for a long time.
#
# **The fix:** `loss / 4`.
#
# ### Why want a large batch at all?
#
# The gradient of a small batch is a noisy estimate of the true one.
# We draw 300 batches of each size and measure the typical distance.

# %%
# CORE: the noise of the gradient against the batch size.
random = page_random(21)
for i in range(3 * 512): random.normal()           # skip what made the data
Bs, noise = [1, 2, 4, 8, 16, 32, 64, 128, 256], []
for B in Bs:
    draws = [np.mean([G[random.int(512)] for k in range(B)], axis=0)
             for q in range(300)]
    noise.append(math.sqrt(np.mean([((g - true) ** 2).sum() for g in draws])))
print("  ".join(f"{B}: {v:.2f}" for B, v in zip(Bs, noise)))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_noise(Bs, noise, "Noise of the gradient", "distance from the true one")

# %% [markdown]
# **Notice:** four times the batch gives about half the noise. This is the $1/\sqrt{B}$ rule.
#
# At 16 the noise is 0.66, and at 64 it is 0.30.
#
# ### The same test on the tiny GPT
#
# Here the data are 32 sequences of 64 random ids.

# %%
# CORE: a model, a batch, and a function for the gradient.
torch.manual_seed(0)
m = GPT(tiny)
ids, tgt = torch.randint(0, 128, (32, 64)), torch.randint(0, 128, (32, 64))

def grads(loss_pieces):
    m.zero_grad(set_to_none=True)
    for x, y, factor in loss_pieces:
        (m(x, y)[1] * factor).backward()       # backward adds to the stored gradient
    return torch.cat([p.grad.flatten() for p in m.parameters()])

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `zero_grad` | Empties the stored gradients. |
# | `for x, y, factor` | One micro-batch at a time. |
# | `.backward()` | Adds this gradient to the ones already stored. |
# | `torch.cat` | All gradients as one long list. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_ids([("inputs: 32 sequences", ids), ("targets", tgt)])

# %% [markdown]
# **Guess first:** how far apart are the accumulated gradient and the big-batch gradient?

# %%
# CORE: all three versions.
full = grads([(ids, tgt, 1.0)])
micro = [(ids[i:i + 8], tgt[i:i + 8]) for i in range(0, 32, 8)]
right = grads([(x, y, 1 / 4) for x, y in micro])
wrong = grads([(x, y, 1.0) for x, y in micro])
print("largest difference, scaled losses:", f"{(right - full).abs().max():.1e}",
      "  compared with a gradient of size", f"{full.abs().max():.1e}")
print("without the division, the gradient is",
      round((wrong.norm() / full.norm()).item(), 3), "times too long")

# %% [markdown]
# **Answer:** only rounding apart. The computation is the same size. What you save is memory.
#
# Now the noise in the GPT. We build 512 sequences where the next id is one higher.
# So there is a real signal to learn.

# %%
# CORE: data with a pattern.
pool_x, pool_y = torch.randint(0, 128, (512, 16)), torch.randint(0, 128, (512, 16))
pool_y[:, :] = (pool_x + 1) % 128
print("input :", pool_x[0, :8].tolist())
print("target:", pool_y[0, :8].tolist())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_ids([("inputs: first 16 sequences", pool_x[:16]), ("targets", pool_y[:16])])

# %%
# CORE: the gradient of the batch with these rows.
def one_grad(idx):
    m.zero_grad(set_to_none=True)
    m(pool_x[idx], pool_y[idx])[1].backward()
    return torch.cat([p.grad.flatten() for p in m.parameters()])

reference = one_grad(torch.arange(512))
print("numbers in one gradient:", f"{reference.numel():,}")

# %% [markdown]
# **Notice:** `reference` uses all 512 sequences. Small batches are compared with it.

# %%
# CORE: noise divided by signal, 12 draws for each size.
model_sizes, model_noise = [1, 2, 4, 8, 16, 32, 64], []
for B in model_sizes:
    errs = [(one_grad(torch.randint(0, 512, (B,))) - reference).norm().item() ** 2
            for _ in range(12)]
    model_noise.append(math.sqrt(np.mean(errs)) / reference.norm().item())
print("  ".join(f"{B}: {v:.2f}" for B, v in zip(model_sizes, model_noise)))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_noise(model_sizes, model_noise, "Bigger batches give steadier gradients",
           "noise / signal")

# %% [markdown]
# **Notice:** the noise falls as the batch grows, close to the dotted line.
#
# **Keep this:** accumulate with `loss / number_of_pieces` to get the gradient of one big batch.

# %% [markdown]
# ## 7. The same model, faster
#
# **Why now:** the recipe is complete. Now we run the same recipe several times faster.
#
# A number in memory has bits for its **size** and bits for its **digits**.
# Three formats are used in training. `float32` uses 32 bits, the other two use 16.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_formats()

# %%
# CORE: the limits of each format.
for t in [torch.float32, torch.float16, torch.bfloat16]:
    f = torch.finfo(t)
    print(f"{str(t):>15}  bytes {f.bits // 8}   largest {f.max:.1e}   "
          f"smallest normal {f.tiny:.1e}   step after 1.0: {f.eps:.1e}")

# %% [markdown]
# **Notice:** `bfloat16` has the range of `float32`, with far fewer digits.
#
# **Guess first:** a gradient of 1.2345e-8 is a normal size. Which 16-bit format loses it?

# %%
# CORE: store three numbers in the two 16-bit formats.
for value in (1.2345e-8, 1.2345e5, 1.001):
    for t in (torch.float16, torch.bfloat16):
        stored = torch.tensor(value, dtype=torch.float64).to(t).item()
        print(f"{value:10.5g} as {str(t)[6:]:>8}: {stored:.8g}")

# %% [markdown]
# | Number | `float16` | `bfloat16` |
# |---|---|---|
# | 1.2345e-8 | lost: it becomes 0 | kept, about 1.234e-8 |
# | 1.2345e5 | too large: infinity | kept, coarsely |
# | 1.001 | close: 1.0009766 | rounded to 1 |
#
# **Answer:** `float16`. It needs **loss scaling**:
# multiply the loss by a large number, and divide the gradients later.
#
# **Guess first:** we add 1.2345 times a power of ten to 1. Which is the smallest power
# that `bfloat16` still notices?

# %%
# CORE: add powers of ten to 1 in bfloat16.
one = torch.tensor(1.0, dtype=torch.bfloat16)
for power in (-1, -2, -3):
    print(f"1 + 1.2345e{power} -> {(one + 1.2345 * 10.0 ** power).item()}")
small = torch.tensor(1e-8)
print("1e-8 stored as float16:", small.to(torch.float16).item(),
      "    as bfloat16:", small.to(torch.bfloat16).item())

# %% [markdown]
# **Answer:** the power 0.01. Near 1 the steps of `bfloat16` are 0.0078 wide.
#
# **Guess first:** a weight is 1.0. You add 0.001 a thousand times, in `bfloat16`.

# %%
# CORE: many small updates to a bfloat16 weight.
weight = torch.tensor(1.0, dtype=torch.bfloat16)
for step in range(1000):
    weight = weight + 0.001
print("after 1,000 updates:", weight.item(), "  exact answer: 2.0")

# %% [markdown]
# **Answer:** 1.0. Each single update is rounded away.
#
# So the weights stay in `float32`. Only the large multiplications run in 16 bits.
# That is **mixed precision**. In PyTorch it is called `autocast`.

# %%
# CORE: run the model with 16-bit products.
m = GPT(tiny)
x = torch.randint(0, 128, (4, 64))
with torch.autocast("cpu", dtype=torch.bfloat16):
    logits, _ = m(x)
print("weights are", m.tok.weight.dtype, "  logits came out as", logits.dtype)
plain32, _ = m(x)
print("largest difference between the two sets of logits:",
      f"{(logits.float() - plain32).abs().max().item():.1e}")

# %% [markdown]
# **Notice:** the weights stay in 32 bits. The results differ only a little.
#
# ### Compile the model
#
# `torch.compile(model)` turns many small Python steps into larger blocks of machine code.
# The first call is slow. Later calls are faster. We do not run it here.
#
# ### Fused attention
#
# Written out, attention builds the whole score table, masks it, applies softmax and multiplies.
# The **fused** version does the same arithmetic in one step and never stores that table.

# %%
# CORE: attention written out.
def manual_attention(q, k, v):
    T = q.shape[-2]
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    s = s.masked_fill(mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `q @ k.transpose(...)` | Every query with every key: a `T × T` table. |
# | `/ math.sqrt(...)` | Keeps the scores at a steady size (week 17). |
# | `masked_fill(mask, -inf)` | Hides later tokens. |
# | `softmax(s) @ v` | Weights, then a weighted sum of values. |

# %%
# CORE: a clock, and two versions to time.
q, k, v = [torch.randn(8, 4, 512, 32) for _ in range(3)]
def timed(fn, n=8):
    fn(); t0 = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t0) / n * 1000       # milliseconds per call
fused = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)

# %% [markdown]
# **Notice:** the first call is not timed. It warms up the computer.
#
# **Guess first:** do both give the same numbers? Which is faster?

# %%
# CORE: same result, different time.
print("same result:", torch.allclose(manual_attention(q, k, v), fused(), atol=1e-5))
print(f"manual {timed(lambda: manual_attention(q, k, v)):.1f} ms    "
      f"fused {timed(fused):.1f} ms   (this computer; it depends on the hardware)")

# %% [markdown]
# **Answer:** the same numbers, and the fused version is faster here. Your times will differ.
#
# **Keep this:** 16-bit products, compilation and fused attention change the speed, not the model.

# %% [markdown]
# ## 8. Is it working?
#
# **Why now:** a long run is expensive. A few tests before and during it cost almost nothing.
#
# 1. The first loss is near $\ln V$.
# 2. The model can bring the loss on a few fixed sequences near zero.
# 3. The held-out loss falls with the training loss.
# 4. The gradient norm stays steady.
# 5. The samples become more like the text.
#
# If test 2 fails, think of a bug first.
#
# The text is a short story written for this notebook. Its tokens are **bytes**, one for each character.
# It is far too small for a useful model. The point is to watch the recipe work.

# %%
# CORE: the story.
STORY = """
The lamp at the end of the pier had not been lit for eleven years when Oda moved into the keeper's house. The village had grown used to the dark. Boats came home before sunset, or they waited outside the bay until morning, and nobody spoke of it.
Oda was a mender of clocks. She had bought the house because it was cheap and because it was quiet. On the first evening she climbed the stairs of the tower with a candle, and she found the great lamp under a sheet, and beside it a wheel, a chain and a weight. It was a clock, she saw, a very large one. The weight fell, the wheel turned, and the lamp went round.
In the morning she asked at the bakery who had last wound it. The baker looked at his hands. My father, he said, and he wound it every night for thirty years, and one night he did not. After that nobody wanted to climb the stairs.
What was wrong with it, asked Oda. Nothing was wrong with it, said the baker. It had stopped, that is all. A thing that has stopped is not always broken.
She carried her tools up the tower. She cleaned the chain with oil and a brush. She took the wheel from its pin and found that one tooth was worn, and she cut a new tooth from brass and fixed it in place. It took her nine days. On the tenth day she raised the weight to the top of the tower, and let it go, and the wheel turned a little and stopped.
She sat down on the stairs and thought. The chain was clean. The wheel was whole. The weight was heavy enough. Then she put her ear against the wall, and she heard a small dry sound, and she knew that sound. There was sand in the bearing, blown in through the broken window, a little every winter for eleven winters.
She washed out the sand. She put glass in the window. In the evening the baker came up the stairs, slowly, with bread under his arm, and he stood beside her and looked at the lamp for a long time. May I, he asked. He raised the weight, hand over hand, the way his father had done, and he let it go.
The wheel turned. The lamp went round. The light crossed the water and touched the far side of the bay and came back again, and out beyond the rocks a boat that had been waiting for the morning turned its bow toward the harbor and came home in the dark.
After that they took turns. Oda wound the lamp on the even nights and the baker wound it on the odd ones, and when the baker was ill his daughter came. The clocks in the village were mended one by one. Nobody spoke of the eleven years. But in the winter, when the wind came over the pier, there was always someone who climbed the stairs, put an ear against the wall, and listened for sand.
""".strip()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `STORY = ...` | The whole text, as one string. |
# | `.strip()` | Removes empty space at both ends. |

# %%
# CORE: turn the text into tokens and split it.
data = torch.tensor(list(STORY.encode("ascii")))
split = int(0.9 * len(data))
train, val = data[:split], data[split:]                 # the last tenth is held out
print(len(data), "tokens;", len(train), "for training,", len(val), "held out")

# %% [markdown]
# **Notice:** the model never trains on the held-out part.

# %%
# CORE: count the characters.
from collections import Counter
counts = Counter(STORY).most_common(8)
print(counts)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_story(data, split, counts)

# %% [markdown]
# **Notice:** spaces and the letters e and t are common.

# %%
# CORE: a random batch: inputs, and the same text moved by one.
def batch(src, B, T, gen):
    i = torch.randint(0, len(src) - T, (B,), generator=gen)
    x = torch.stack([src[j:j + T] for j in i])
    y = torch.stack([src[j + 1:j + T + 1] for j in i])
    return x, y

x, y = batch(train, 1, 24, torch.Generator().manual_seed(0))
print("input :", repr(bytes(x[0].tolist()).decode()))
print("target:", repr(bytes(y[0].tolist()).decode()))

# %% [markdown]
# **Notice:** each target is the next character of the input.

# %%
# CORE: the loss on the held-out text.
@torch.no_grad()
def val_loss(m, T=64):
    starts = range(0, len(val) - T, 16)
    x = torch.stack([val[i:i + T] for i in starts])
    y = torch.stack([val[i + 1:i + T + 1] for i in starts])
    return m(x, y)[1].item()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `@torch.no_grad()` | Measures without training. |
# | `starts` | A window every 16 characters, the same each time. |
# | `m(x, y)[1]` | The mean loss over all windows. |
#
# Now every piece of the recipe goes into one loop. Read it slowly.
# It has the same steps as the loop for the real model.

# %%
# CORE: the training loop with the whole recipe.
def train_run(cfg, max_lr, warmup, total=200, micro=8, accum=2, clip=1.0, seed=0,
              every=20, verbose=False):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = GPT(cfg); opt = make_optimizer(m, max_lr); hist = []
    for step in range(total):
        lr = lr_at(step, max_lr, warmup, total)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for _ in range(accum):                          # effective batch: micro * accum
            x, y = batch(train, micro, cfg.context, gen)
            loss = m(x, y)[1] / accum
            loss.backward()
            running += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), clip).item()
        opt.step()
        hist.append((running, norm, lr))
        if verbose and (step % every == 0 or step == total - 1):
            print(f"step {step:3d}   lr {lr:.1e}   train {running:.3f}   "
                  f"val {val_loss(m):.3f}   grad norm {norm:.2f}")
    return m, np.array(hist)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `GPT(cfg)`, `make_optimizer` | Sections 1, 3 and 4. |
# | `lr_at(...)` | The schedule of section 4. |
# | `loss / accum` | Accumulation, section 6. |
# | `clip_grad_norm_` | Clipping, section 5. It returns the norm for the log. |
# | `opt.step()` | One step for each full batch. |
#
# **Guess first:** what will the training loss be at step 0?

# %%
# CORE: 140 steps on the tiny model.
t0 = time.perf_counter()
model, hist = train_run(tiny, max_lr=3e-3, warmup=20, total=140, verbose=True)
print(f"{time.perf_counter() - t0:.1f} s;  ln(128) = {math.log(128):.2f}")

# %% [markdown]
# **Answer:** 4.87, close to $\ln 128 = 4.85$. So the start is right.
#
# Four lines of this log, as a table:
#
# | Step and rate | Training loss | Held-out loss |
# |---|---|---|
# | 0, rate 1.5e-04 | 4.866 | 4.793 |
# | 20, rate 3.0e-03 | 2.987 | 2.953 |
# | 60, rate 2.3e-03 | 2.219 | 2.356 |
# | 139, rate 3.0e-04 | 2.102 | 2.243 |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_run(hist)

# %%
# CORE: model size against data size.
print(f"parameters {count_actual(model):,}   training tokens {len(train):,}")

# %% [markdown]
# **Notice:** at the end the training loss is lower: 2.10 against 2.24.
# The model has begun to memorize. That is no surprise with these two sizes.
#
# Numbers are one half of the check. The other half is reading samples.

# %%
# CORE: write text, one character at a time.
@torch.no_grad()
def sample(m, prompt, n=160, temperature=0.8, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor(list(prompt.encode("ascii")))[None]
    for _ in range(n):
        p = torch.softmax(m(ids[:, -m.c.context:])[0][0, -1] / temperature, dim=-1)
        ids = torch.cat([ids, torch.multinomial(p, 1, generator=g)[None]], dim=1)
    return bytes(ids[0].tolist()).decode("ascii", "replace")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `m(...)[0][0, -1]` | The scores for the next character. |
# | `/ temperature` | Below 1, likely characters get more weight. |
# | `torch.multinomial` | Draws one character by its chance. |
# | `torch.cat` | Adds it to the text and repeats. |
#
# **Guess first:** how different will the two texts look?

# %%
# CORE: before and after training.
torch.manual_seed(0)
print("UNTRAINED\n", repr(sample(GPT(tiny), "The lamp ")))
print("\nTRAINED\n", sample(model, "The lamp "))

# %% [markdown]
# **Notice:** the trained text has spaces and word shapes. It is not yet English.
#
# ### What does warmup buy?
#
# Same model, same data order, same peak rate. One run starts at full speed.
# The other rises over 30 steps. Clipping is off, so nothing hides the difference.
#
# We repeat with two seeds. For comparison, we compute one more loss.
# It belongs to a model that knows only how often each character occurs.

# %%
# CORE: the loss with character frequencies only.
p = torch.bincount(train).float()
p = p[p > 0] / p.sum()
frequency_only = -(p * p.log()).sum().item()
print("loss with letter frequencies only:", round(frequency_only, 2))

# %% [markdown]
# **Notice:** a model at this loss ignores all context.
#
# **Guess first:** which run ends lower, with warmup or without?

# %%
# CORE: four runs: two settings, two seeds.
short_cfg = GPTConfig(vocab_size=128, context=32, n_layer=4, n_head=4, d_model=64)
runs = {w: np.array([train_run(short_cfg, max_lr=3e-3, warmup=w, total=120, accum=1,
                               micro=12, clip=1e9, seed=s)[1][:, 0] for s in (0, 1)])
        for w in (1, 30)}
print("steps in each run:", runs[1].shape[1])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_warmup(runs, frequency_only)

# %%
# CORE: the ends of the runs, and averages over blocks of 6 steps.
for w in runs:
    print(f"warmup {w:2d}: mean loss of the last 10 steps, per seed:",
          runs[w][:, -10:].mean(axis=1).round(2))
    blocks = runs[w].mean(axis=0).reshape(-1, 6).mean(axis=1)
    print("   both seeds, blocks of 6:", [round(float(v), 2) for v in blocks])

# %% [markdown]
# **Answer:** the runs with warmup end lower.
#
# The runs without warmup drop faster at first, then stay near the dotted line.
# They learned which characters are common, and use the context little.
#
# A likely reason: the first steps were large, while Adam had seen only a few gradients.
#
# Single spikes appear in both kinds of run. Clipping was off.
#
# Two seeds of a tiny model are an illustration, not a law.
# How much warmup matters depends on the rate, the depth and the normalization.
#
# **Keep this:** test the first loss, a few fixed sequences, the held-out loss, the norm, the samples.
#
# ## On your own machine
#
# To train the real model you need a GPU and a large tokenized text (week 23). This is not run here.
#
# ```python
# torch.set_float32_matmul_precision("high")          # faster 32-bit products
# model = GPT(GPTConfig(vocab_size=50304)).to("cuda")  # rounded up to a multiple of 128
# model = torch.compile(model)                         # larger blocks of machine code
# opt = make_optimizer(model, lr=6e-4)
#
# for step in range(max_steps):
#     for g in opt.param_groups:
#         g["lr"] = lr_at(step, 6e-4, warmup=700, total=max_steps)
#     opt.zero_grad(set_to_none=True)
#     for _ in range(accum):
#         x, y = next_batch("cuda")
#         with torch.autocast("cuda", dtype=torch.bfloat16):  # 16-bit products
#             _, loss = model(x, y)
#         (loss / accum).backward()
#     torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#     opt.step()
# ```
#
# Before the long run, check that the first loss is near $\ln V$.
# Then overfit one batch to near zero. Time ten steps and multiply.
#
# Save a **checkpoint** often: a file with the model and the optimizer state.
#
# ## Recap
#
# | Idea | In short | A number from this notebook |
# |---|---|---|
# | Count | a formula, checked small | 124,439,808 |
# | Tying | one tensor, two jobs | saves 38,597,376 |
# | Start | first loss near $\ln V$ | 4.87 against 4.85 |
# | Decay | tables yes, lists no | 18 and 34 tensors |
# | Clipping | shorter, not turned | 44.68 to 1 |
# | Accumulation | divide the loss | 1.2e-08 apart |
# | Formats | weights stay in 32 bits | 1.0 after 1,000 updates |
#
# Next: open the practice notebook and write these pieces yourself.
