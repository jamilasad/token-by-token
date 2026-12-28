# %% [markdown]
# # Week 21 · Build a GPT from scratch
#
# In this notebook you build a complete decoder-only transformer. You train it on a small text on your own machine.
#
# Then you watch it go from noise to readable sentences.
#
# **How to use it.** Before you run a cell, say what you expect. Then run it.
#
# Later, type the model out yourself in an empty notebook, with this one beside it. It is about 60 lines.
#
# Copying by hand is slow, and it is useful. Every line asks you why it is there.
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
# | Blue | the tokens the model reads (x, the context, the prompt), and the training loss |
# | Teal | the target y, the token that really comes next, and the validation text and its loss |
# | Green | what the model gives: logits, probabilities, a token it writes |
# | Red | the loss as a penalty, and a mistake |
# | Black frame | the window on the text (the block size) |
#
# This week looks at the model from outside. So queries, keys and attention weights are not drawn.

# %% [markdown]
# **The stops of this week**
#
# 1. Data: text in, targets out.
# 2. The whole model in one class.
# 3. Two checks before you train.
# 4. The training loop.
# 5. Reading the curves.
# 6. Letting the model write.
# 7. What separates this from the real thing.
#
# **Ideas you need from earlier weeks**
#
# - **Next-token prediction (week 12).**
# - **Mini-batches and data splits (week 15).**
# - **The causal mask (week 18):** a position cannot look at later positions.
# - **Learned positions (week 19)** and **the residual stream (week 20).**
#
# The model has about 0.2 million parameters. It trains in a minute or two on a laptop.
#
# Real models use the same code shape, with thousands of times more of everything.

# %%
# CORE: load the libraries and fix the random seeds.
import math, random
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# **Notice:** the seeds make the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, TEAL, GREEN, RED = "#2747D4", "#0B8A94", "#17694A", "#C62F45"
GRAY, INK = "#8A92A6", "#111111"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def _show(ch):
    return {" ": "\u2423", "\n": "\u21b5"}.get(ch, ch)


def _cell(ax, x, y, ch, color):
    ax.add_patch(plt.Rectangle((x, y), 0.9, 0.9, fc="white", ec=color, lw=1.4))
    ax.text(x + 0.45, y + 0.45, _show(ch), ha="center", va="center", color=color,
            fontsize=12, family="monospace")


def draw_split(n_train, n_val):
    fig, ax = plt.subplots(figsize=(8, 1.5))
    ax.barh(0, n_train, color=BLUE)
    ax.barh(0, n_val, left=n_train, color=TEAL)
    ax.text(n_train / 2, 0, f"training text: {n_train:,}", ha="center",
            va="center", color="white")
    ax.text(n_train + n_val, 0.62, f"validation text: {n_val:,}", ha="right",
            va="bottom", color=TEAL)
    ax.set_ylim(-0.45, 1.3); _bare(ax)
    ax.set_title("The last tenth of the characters is held out")
    plt.show()


def draw_window(text, inputs, targets, title, color=TEAL):
    n = len(inputs)
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, ch in enumerate(text):
        _cell(ax, i, 2.6, ch, BLUE if i < n else GRAY)
    ax.add_patch(plt.Rectangle((-0.1, 2.5), n + 0.0, 1.1, fill=False, ec=INK, lw=2.5))
    for i, (a, b) in enumerate(zip(inputs, targets)):
        _cell(ax, i, 1.1, a, BLUE)
        _cell(ax, i, 0, b, color)
    ax.text(-0.4, 3.05, "text", ha="right", va="center")
    ax.text(-0.4, 1.55, "inputs x", ha="right", va="center", color=BLUE)
    ax.text(-0.4, 0.45, "targets y", ha="right", va="center", color=color)
    ax.set_xlim(-2.6, len(text) + 0.1); ax.set_ylim(-0.1, 3.7)
    ax.set_aspect("equal"); _bare(ax)
    ax.set_title(title, color=RED if color == RED else INK)
    plt.show()


def draw_batch(rows_x, rows_y, batch, length):
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.4))
    for ax, rows, color, name in [(axes[0], rows_x, BLUE, "x"),
                                  (axes[1], rows_y, TEAL, "y")]:
        for r, row in enumerate(rows):
            for i, ch in enumerate(row):
                _cell(ax, i, len(rows) - 1 - r, ch, color)
        ax.set_xlim(-0.1, len(rows[0])); ax.set_ylim(-0.1, len(rows))
        ax.set_aspect("equal"); _bare(ax)
        ax.set_title(f"{name}: the start of {len(rows)} of {batch} rows", color=color)
    fig.suptitle(f"Each row is a window of {length} characters", y=1.02)
    plt.tight_layout(); plt.show()


def draw_shapes(steps):
    fig, ax = plt.subplots(figsize=(8, 0.95 * len(steps)))
    for i, (code, shape, color) in enumerate(steps):
        y = len(steps) - 1 - i
        ax.add_patch(plt.Rectangle((0, y), 4.4, 0.62, fc="white", ec=color, lw=1.6))
        ax.text(2.2, y + 0.31, str(shape), ha="center", va="center", color=color)
        ax.text(4.7, y + 0.31, code, va="center", family="monospace", fontsize=9.5)
        if i:
            ax.annotate("", xy=(2.2, y + 0.64), xytext=(2.2, y + 0.98),
                        arrowprops=dict(arrowstyle="-|>", color=INK))
    ax.set_xlim(-0.1, 11.5); ax.set_ylim(-0.1, len(steps) - 0.3); _bare(ax)
    ax.set_title("One batch on its way through the model")
    plt.show()


def draw_probs(chars, probs, title, uniform=None):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.bar(range(len(probs)), probs, color=GREEN)
    ax.set_xticks(range(len(probs)))
    ax.set_xticklabels([_show(c) for c in chars], family="monospace")
    if uniform:
        ax.axhline(uniform, color=GRAY, ls=":", label="1 / 27")
        ax.set_ylim(0, max(max(probs), uniform) * 1.6); ax.legend()
    ax.set_ylabel("probability"); ax.set_title(title)
    plt.show()


def draw_rounds(steps):
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.4), sharey=True)
    for ax, (so_far, names, values, drew) in zip(axes.flat, steps):
        ax.bar(range(3), values, color=GREEN,
               edgecolor=[INK if n == drew else GREEN for n in names], linewidth=2.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([_show(n) for n in names], family="monospace")
        ax.set_title("after " + repr(so_far)[1:-1], fontsize=10, color=BLUE)
        ax.set_ylim(0, 1.15)
    fig.suptitle("Top three probabilities; the drawn token has a black edge", y=1.01)
    plt.tight_layout(); plt.show()


def draw_one_batch(curves, title):
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for name, color, ls, pts in curves:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=color, label=name)
    ax.set_xlabel("step"); ax.set_ylabel("loss on the four windows")
    ax.set_title(title); ax.legend()
    plt.show()


def draw_curves(points, title, ln_v=None, train_name="training text"):
    s, tr, va = zip(*points)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.plot(s, tr, "o-", ms=4, color=BLUE, label=train_name)
    ax.plot(s, va, "o-", ms=4, color=TEAL, label="validation text")
    if ln_v:
        ax.axhline(ln_v, color=GRAY, ls=":", label="uniform guessing")
    low = min(points, key=lambda p: p[2])
    ax.plot(low[0], low[2], "o", ms=12, mfc="none", mec=INK, mew=1.8,
            label="lowest validation loss")
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend()
    ax.set_title(title)
    plt.show()


def draw_context(values):
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot(range(1, len(values) + 1), values, color=TEAL)
    ax.set_xlabel("characters of context"); ax.set_ylabel("validation loss")
    ax.set_title("Predictions get better with more context")
    plt.show()


def draw_sizes(mine, big):
    fig, ax = plt.subplots(figsize=(7.5, 2))
    ax.barh(["GPT-2 (smallest)", "our model"], [big, mine], color=[GRAY, INK])
    ax.text(big, 0, f"  {big:,}", va="center")
    ax.text(mine, 1, f"  {mine:,}", va="center")
    ax.set_xlim(0, big * 1.3); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Parameters, on the same scale")
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Data: the text is its own answer key
#
# **Why now:** every part of the model exists from earlier weeks. What can go wrong is where the parts join.
#
# The first joint is the data.
#
# The text has two parts, both made for this course. One part is a few written paragraphs about a small harbor town.
#
# The other part is a longer stretch of simple sentences made from a template.

# %%
# CORE: the written paragraphs, one string for each paragraph.
paragraphs = [
    "the harbor town of marrow bay wakes before the sun. the first boat leaves "
    "while the lamps are still lit, and the gulls follow it out past the stone "
    "wall. on the pier an old man counts the ropes, because his father counted "
    "them, and because a missing rope is a small thing that becomes a large thing "
    "in a storm.",
    "in the winter the water is gray and the nets come up heavy. the baker opens "
    "early for the crews. she keeps a tin of coins by the door, and nobody has "
    "ever been seen to take one, though the tin is never quite as full as it was "
    "the night before.",
    "there is a lighthouse at the end of the point. its keeper is a young woman "
    "who writes down the weather four times a day. she has written it down for "
    "nine years. when people ask her what the weather will be, she opens the "
    "book, looks at the page for a while, and says that it will change.",
    "the school has one room and two teachers. in the morning they teach numbers, "
    "and in the afternoon they teach the names of the birds. the children know "
    "the numbers well enough, but they know the birds better, since the birds are "
    "outside the window and the numbers are not.",
    "one spring a whale came into the bay and stayed for a week. nobody worked "
    "much that week. the crews sat on the wall and talked about it in low voices, "
    "as if it could hear them. on the last day it went under near the point and "
    "came up far out, and the keeper wrote it down in her book beside the wind "
    "and the rain.",
    "the ferry comes on mondays with letters, flour and lamp oil. the captain is "
    "fond of saying that the sea is a road that forgets who used it. nobody knows "
    "what he means, but they agree with him, because he brings the flour.",
    "after a storm the whole town walks the beach. they find planks, glass "
    "floats, and once a piano with sand in it. it stands in the hall now. three "
    "of its keys still work, and there is a song in marrow bay that uses only "
    "those three.",
]
story = "\n".join(paragraphs)

# %% [markdown]
# **Notice:** the neighboring pieces inside the brackets are joined into one string.

# %%
# CORE: the word lists of the template.
people = ["the baker", "the keeper", "the captain", "the old man", "the teacher",
          "a young girl", "the gull", "the gray cat"]
morning = ["walks to the pier", "opens the door", "looks at the sea",
           "counts the boats", "lights the lamp", "sits on the wall"]
objects = ["a rope", "a letter", "a glass float", "the book", "a tin of coins",
           "the long net"]
places = ["near the lighthouse", "on the beach", "by the school", "under the bridge",
          "at the end of the pier"]
weather = ["the wind", "the rain", "the fog", "the storm"]

# %% [markdown]
# **Notice:** eight people, six morning actions, six objects, five places and four kinds of weather.

# %%
# CORE: one template sentence, of five possible kinds.
def sentence():
    p, q = random.sample(people, 2)
    kind = random.randrange(5)
    if kind == 0:
        return f"in the morning {p} {random.choice(morning)}."
    if kind == 1:
        return f"{p} finds {random.choice(objects)} {random.choice(places)}."
    if kind == 2:
        return f"{p} gives {random.choice(objects)} to {q}."
    if kind == 3:
        sky, spot = random.choice(weather), random.choice(places)
        return f"when {sky} comes, {p} waits {spot}."
    return f"{p} asks {q} about {random.choice(weather)}."

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `p, q = ...` | Picks two different people. |
# | `kind` | Picks one of the five sentence shapes. |
# | each `return` | Fills the shape with random words. |

# %%
# CORE: 75 template paragraphs and the story, shuffled.
parts = [" ".join(sentence() for _ in range(5)) for _ in range(75)] + story.split("\n")
random.shuffle(parts)
text = "\n".join(parts)
print(f"{len(text):,} characters")
print(text[:400])

# %% [markdown]
# **Notice:** the template part is regular, so a small model can learn it quickly. The written paragraphs are not regular.
#
# ### Tokenizer
#
# One token is one character, as in the first tokenizer of week 13. The vocabulary is every different character in the text.

# %%
# CORE: the vocabulary, and the way to numbers and back.
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)
print("vocabulary size:", vocab_size)
print(repr("".join(chars)))
print(encode("the sea"), "->", decode(encode("the sea")))

# %% [markdown]
# **Notice:** 27 symbols. `\n` is the line break and `' '` is the space.

# %%
# CORE: the last 10% of the text is held out for validation.
data = torch.tensor(encode(text))
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
print("train:", len(train_data), " validation:", len(val_data))

# %%
# PICTURE: the two parts of the text.
draw_split(len(train_data), len(val_data))

# %% [markdown]
# ### From text to x and y
#
# A training example is a window of `block_size` characters. The **target** y is the same window, moved one step to the right.
#
# **Decide first.** The text is "the baker". A window of 8 holds "the bake". Write the targets under the inputs. What is the target of the last "e"?

# %%
# CORE: a short window of 8 characters.
block_size, batch_size = 48, 24

window = train_data[:9]
x, y = window[:-1], window[1:]
for t in range(8):
    print(f"given {decode(x[:t + 1].tolist())!r:12s} predict {decode([y[t].item()])!r}")

# %%
# PICTURE: the inputs, and the targets one step later.
draw_window(decode(window.tolist()), decode(x.tolist()), decode(y.tolist()),
            "Each target is the next character of the text")

# %% [markdown]
# **Notice:** a window of 8 characters holds 8 prediction problems, one at each position. The causal mask makes each of them honest (week 18).
#
# For "the bake", the targets are "he baker", and the last target is "r". Nobody labeled anything.
#
# **Keep this.** The targets are the inputs moved one token to the right. A window of T tokens holds T prediction problems.
#
# ### A mistake: targets without the shift
#
# Someone writes `y = x`. The code runs, and the shapes are right.

# %%
# CORE: the mistake: the target is the input itself.
wrong_x, wrong_y = window[:-1], window[:-1]
for t in range(3, 8):
    given, ask = decode(wrong_x[:t + 1].tolist()), decode([wrong_y[t].item()])
    print(f"given {given!r:12s} predict {ask!r}   "
          f"already the last input: {given[-1] == ask}")

# %%
# PICTURE: the wrong targets stand in the inputs.
draw_window(decode(window.tolist()), decode(wrong_x.tolist()), decode(wrong_y.tolist()),
            "Mistake: every target is already in the input", color=RED)

# %% [markdown]
# **Notice:** every problem reads "given …b, predict b". The model only has to copy its last input.
#
# The loss would fall to almost 0, and the model would learn nothing about the text. Section 3 shows this with a tiny run.
#
# **The fix** is the shift: `x, y = window[:-1], window[1:]`.
#
# ### A batch
#
# A batch stacks windows that start at random places.

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `starts` | One random starting place for every row. |
# | `x` | Cuts a window of `block_size` characters at each place. |
# | `y` | Cuts the same windows, one character later. |

# %%
# CORE: draw batch_size random windows, inputs and targets.
def get_batch(source):
    starts = torch.randint(0, len(source) - block_size, (batch_size,))
    x = torch.stack([source[s:s + block_size] for s in starts])
    y = torch.stack([source[s + 1:s + block_size + 1] for s in starts])
    return x, y

# %%
# CORE: one batch.
x, y = get_batch(train_data)
print("x:", tuple(x.shape), " y:", tuple(y.shape), "->",
      x.numel(), "predictions per batch")
print("y is x moved by one:", torch.equal(x[:, 1:], y[:, :-1]))

# %%
# PICTURE: the first 16 characters of 4 rows.
draw_batch([decode(r.tolist()) for r in x[:4, :16]],
           [decode(r.tolist()) for r in y[:4, :16]], batch_size, block_size)

# %% [markdown]
# **Notice:** 24 rows of 48 characters give 24 × 48 = 1,152 predictions. Every row of y is its row of x, one step later.
#
# ## 2. The model in one class
#
# **Why now:** the data has a shape. Now the model must take it and give one score for each token.
#
# The parts are attention (week 18), the block (week 20) and learned positions (week 19).
#
# The letters give the shapes: `B` sequences (the batch), `T` tokens in each, width `d`, `h` heads, vocabulary `V`.
#
# For our model: B = 24, T = 48, d = 64, 3 blocks, 4 heads, V = 27.
#
# **Line by line: attention**
#
# | Code | What it does | Shape |
# |---|---|---|
# | `self.qkv(x)` | One matrix makes queries, keys and values. | (24, 48, 192) |
# | `.split(d, dim=-1)` | Cuts them into three parts. | (24, 48, 64) each |
# | `view`, `transpose` | Cuts each vector into 4 heads. | (24, 4, 48, 16) |
# | `scaled_dot_product_attention` | Scores, causal mask, softmax, mix. | (24, 4, 48, 16) |
# | `reshape`, `self.out` | Joins the heads and applies the output matrix. | (24, 48, 64) |

# %%
# CORE: causal self-attention, as in week 18.
class CausalSelfAttention(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h, self.dropout = h, dropout
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)               # three times (B, T, d)
        q, k, v = (t.view(B, T, self.h, d // self.h).transpose(1, 2)
                   for t in (q, k, v))                       # (B, h, T, d/h)
        z = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.out(z.transpose(1, 2).reshape(B, T, d))  # (B, T, d)

# %% [markdown]
# **Line by line: the block (week 20)**
#
# | Code | What it does |
# |---|---|
# | `norm1`, `norm2` | Make the copy that a sub-layer reads. |
# | `attn` | Gathers from earlier tokens. |
# | `mlp` | Widens to 4d, applies GELU, narrows back to d. |
# | `x = x + ...` | Adds to the stream. |

# %%
# CORE: one pre-norm block.
class Block(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, h, dropout)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d),
                                 nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

# %% [markdown]
# A GPT is two embedding tables, a stack of blocks, a final norm and a linear **head**.
#
# The head gives one score for each token of the vocabulary. These scores are the **logits**.
#
# **Line by line: the whole model**
#
# | Code | What it does | Shape |
# |---|---|---|
# | `self.tok(ids)` | One vector for each token. | (24, 48, 64) |
# | `self.pos(torch.arange(T))` | One vector for each position, added on. | (48, 64) |
# | `self.blocks`, `self.norm` | The stack and the last norm. | (24, 48, 64) |
# | `self.head(x)` | Logits: one score for each token. | (24, 48, 27) |
# | `logits.view(B * T, -1)` | One long list of predictions. | (1152, 27) |
# | `F.cross_entropy` | The mean penalty over all predictions. | one number |
# | `_init` | Small random weights at the start. | |
# | `generate` | The writing loop. Section 6 reads it. | |

# %%
# CORE: the GPT.
class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, d=64, layers=3, h=4, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(block_size, d)
        self.blocks = nn.Sequential(*[Block(d, h, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)       # small: near-uniform predictions
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, ids, targets=None):
        B, T = ids.shape
        x = self.tok(ids) + self.pos(torch.arange(T))             # (B, T, d)
        x = self.norm(self.blocks(x))                             # (B, T, d)
        logits = self.head(x)                                     # (B, T, vocab)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, length, temperature=1.0):
        for _ in range(length):
            context = ids[:, -self.block_size:]       # crop: only block_size positions
            logits, _ = self(context)
            probs = F.softmax(logits[:, -1] / temperature, dim=-1)    # last position
            ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
        return ids

# %%
# CORE: build the model and count its numbers.
model = GPT(vocab_size, block_size)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

# %% [markdown]
# **Decide first.** The logits have the shape (24, 48, 27). The loss wants one long list of predictions. What shape does `view(B * T, -1)` give?

# %%
# CORE: the shapes of one batch on its way through the model.
with torch.no_grad():
    embedded = model.tok(x) + model.pos(torch.arange(block_size))
    stacked = model.norm(model.blocks(embedded))
    scores = model.head(stacked)
flat = scores.view(batch_size * block_size, -1)
for name, t in [("ids", x), ("embedded", embedded), ("after the blocks", stacked),
                ("logits", scores), ("flattened", flat)]:
    print(f"{name:17s} {tuple(t.shape)}")

# %%
# PICTURE: the same shapes as a path.
draw_shapes([("ids", tuple(x.shape), BLUE),
             ("tok(ids) + pos(...)", tuple(embedded.shape), INK),
             ("norm(blocks(x))", tuple(stacked.shape), INK),
             ("head(x): logits", tuple(scores.shape), GREEN),
             ("logits.view(B * T, -1)", tuple(flat.shape), GREEN),
             ("cross_entropy(...)", "one number", RED)])

# %% [markdown]
# **Notice:** there are 1,152 predictions in one batch, so the flattened logits have 1,152 rows.
#
# The smallest GPT-2 with 8 full windows has the same path with larger numbers:
#
# (8, 1024) → (8, 1024, 768) → (8, 1024, 50257) → (8192, 50257). That is 8,192 predictions.
#
# ## 3. Two checks before you train
#
# **Why now:** a model with a bug often still trains. Two tests of a few seconds find most bugs.
#
# ### The loss before training
#
# An untrained model should have no opinion. It should give each of the 27 characters about the same chance, 1/27.
#
# The loss is then −ln of that chance, which is ln 27.
#
# **Decide first.** Which loss do you expect before training? What would a first loss of 1 tell you?

# %%
# CORE: the loss of the untrained model.
logits, loss = model(x, y)
print("logits:", tuple(logits.shape))
print(f"loss at start: {loss.item():.3f}    "
      f"ln(vocabulary) = {math.log(vocab_size):.3f}")

# %%
# PICTURE: what the untrained model gives at one position.
draw_probs(chars, F.softmax(logits[0, -1], dim=-1).tolist(),
           "Untrained model: all characters about equal", uniform=1 / vocab_size)

# %% [markdown]
# **Notice:** 3.307 is close to ln 27 = 3.296.
#
# A much larger value means that the start is confident and wrong. A much smaller value means that the answer leaks into the input.
#
# ### A first sample

# %%
# CORE: write text from a prompt, always with the same random seed.
def sample(prompt="the ", length=150, seed=1, temperature=0.8):
    torch.manual_seed(seed)
    model.eval()
    ids = torch.tensor([encode(prompt)])
    out = decode(model.generate(ids, length, temperature)[0].tolist())
    model.train()
    return out

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `manual_seed` | The same seed, so samples can be compared. |
# | `eval`, `train` | Switch to using the model, and back. |
# | `model.generate` | Writes `length` new characters, one at a time. |

# %%
# CORE: the sample of the untrained model.
print("untrained sample:", repr(sample()))

# %% [markdown]
# **Notice:** the characters are random. The prompt "the " is the only real text.
#
# ### Can it memorize one batch?
#
# A cheap test before any long run: train on 4 windows again and again. A correct model drives this loss close to 0.
#
# If it cannot, there is a bug, and you found it in seconds. We use a copy of the model that we throw away.

# %%
# CORE: 81 steps on the same four windows.
torch.manual_seed(0)
probe = GPT(vocab_size, block_size)
opt = torch.optim.AdamW(probe.parameters(), lr=3e-3)
xs, ys = x[:4], y[:4]
memorize = []
for step in range(81):
    _, loss = probe(xs, ys)
    opt.zero_grad(); loss.backward(); opt.step()
    memorize.append((step, loss.item()))
    if step % 40 == 0:
        print(f"step {step:3d}   loss on the one batch {loss.item():.3f}")

# %% [markdown]
# **Notice:** the loss goes from about 3.3 to about 0.01. The parts are joined correctly.
#
# ### The same test with the mistake `y = x`
#
# The copy below gets the inputs as targets. The block `fork_rng` puts the random numbers back afterwards.

# %%
# CORE: a throwaway run with targets that are not shifted.
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(0)
    copycat = GPT(vocab_size, block_size)
    opt_copy = torch.optim.AdamW(copycat.parameters(), lr=3e-3)
    unshifted = []
    for step in range(41):
        _, loss = copycat(xs, xs)                 # mistake: the target is the input
        opt_copy.zero_grad(); loss.backward(); opt_copy.step()
        unshifted.append((step, loss.item()))

# %%
# CORE: the two losses after 20 and 40 steps.
for s in (20, 40):
    print(f"step {s}   shifted targets (right) {memorize[s][1]:.3f}   "
          f"targets = inputs (mistake) {unshifted[s][1]:.3f}")

# %%
# PICTURE: the right run and the mistake.
draw_one_batch([("shifted targets", BLUE, "-", memorize),
                ("mistake: y = x", RED, "--", unshifted)],
               "Copying the input is easier than predicting")

# %% [markdown]
# **Notice:** the loss of the mistake falls faster. Four windows are also easy to learn by heart, so both end low.
#
# On a long run, a loss that falls very low very early is a warning, not a success.
#
# **Keep this.** Before training, the loss should be close to ln V. A correct model can learn one small batch by heart.
#
# ## 4. The training loop
#
# **Why now:** the tests passed. Now the loop of week 10 runs, with one addition.
#
# The loss of a single batch is noisy. So every 50 steps we measure the loss on a **fixed** set of windows.
#
# We measure once on training text and once on validation text, with gradients off.

# %%
# CORE: the same 40 windows every time, from a text.
def fixed_windows(source, count=40):
    starts = torch.linspace(0, len(source) - block_size - 1, count).long()
    xs = torch.stack([source[s:s + block_size] for s in starts])
    ys = torch.stack([source[s + 1:s + block_size + 1] for s in starts])
    return xs, ys

eval_sets = [fixed_windows(train_data), fixed_windows(val_data)]

# %% [markdown]
# **Notice:** `linspace` spreads the starting places evenly. Nothing here is random.

# %%
# CORE: the loss on both fixed sets.
@torch.no_grad()
def estimate_loss():
    model.eval()
    result = [model(ex, ey)[1].item() for ex, ey in eval_sets]
    model.train()
    return result

# %% [markdown]
# **Line by line: the loop**
#
# | Code | What it does |
# |---|---|
# | `checkpoints` | The steps at which we print a sample. |
# | `manual_seed(1337)` | Fixes the random batches. |
# | `history`, `samples` | What we record. |
# | `step % 50 == 0` | Every 50 steps, measure both losses. |
# | `manual_seed(1337 + step)` | Sampling must not change the training batches. |
# | `group["lr"] = ...` | Full speed for 60% of the run, then slower (week 11). |
# | `model(*get_batch(...))` | A new random batch and its loss. |
# | `zero_grad`, `backward`, `step` | One training step (week 10). |

# %%
# CORE: 700 training steps, with losses and samples on the way.
def train_model(steps=700, checkpoints=(0, 50, 100, 200, 400, 700)):
    torch.manual_seed(1337)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    history, samples = [], {}
    for step in range(steps + 1):
        if step % 50 == 0:
            tr, va = estimate_loss()
            history.append((step, tr, va))
        if step in checkpoints:
            samples[step] = sample()
            torch.manual_seed(1337 + step)
            print(f"step {step:4d}   train {tr:.3f}   validation {va:.3f}\n"
                  f"    {samples[step]!r}\n")
        if step == steps:
            break
        for group in optimizer.param_groups:
            group["lr"] = 3e-3 * min(1.0, (steps - step) / (0.4 * steps))
        _, loss = model(*get_batch(train_data))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return history, samples

# %% [markdown]
# **Decide first.** At step 50 the loss is near that of a table of character pairs (week 12). What will the text look like?

# %%
# CORE: train.
history, samples = train_model()

# %% [markdown]
# Read the samples from top to bottom. At step 0 the characters are random.
#
# At step 50 the model has spaces, common letters and "the". A table of character pairs can do that much.
#
# At step 200 it writes word shapes. At step 400 most words are real.
#
# At the end whole sentences hold together, with slips. Nobody gave it a dictionary or a grammar.
#
# All of it came from predicting the next character.
#
# **Keep this.** Train on random windows. Measure on fixed windows from the training and the validation text, with gradients off.
#
# ## 5. Reading the curves
#
# **Why now:** one curve can lie. Two curves tell learning apart from memorizing.

# %%
# PICTURE: training and validation loss.
draw_curves(history, "The gap is what the model has memorized",
            ln_v=math.log(vocab_size))

# %%
# CORE: the numbers, and the best validation loss.
best = min(history, key=lambda h: h[2])
for h in history:
    print(f"step {h[0]:3d}   train {h[1]:.3f}   validation {h[2]:.3f}")
print(f"best validation loss {best[2]:.3f} at step {best[0]};  "
      f"at the end: train {history[-1][1]:.3f}, validation {history[-1][2]:.3f}")

# %% [markdown]
# **Notice:** until about step 250 the two curves fall together. What the model learns also holds for unseen text.
#
# Later the training loss keeps falling and the validation loss levels off. There the model mostly learns the training text by heart.
#
# ### Only 600 characters
#
# To see this clearly, take the same model and give it only 600 characters. That is about seven lines of text.
#
# **Decide first.** What will the training loss do? What will the validation loss do?
#
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `small_data` | The first 600 characters of the training text. |
# | `overfit` | A new model of the same size. |
# | `step % 25 == 0` | Measures the loss on the 600 characters and on the validation text. |
# | the last two lines of the loop | One training step on a batch from the 600 characters. |

# %%
# CORE: train a new model on 600 characters.
def train_small(characters=600):
    torch.manual_seed(0)
    small_data = train_data[:characters]
    overfit = GPT(vocab_size, block_size)
    opt = torch.optim.AdamW(overfit.parameters(), lr=3e-3)
    curve = []
    for step in range(251):
        if step % 25 == 0:
            overfit.eval()
            with torch.no_grad():
                curve.append((step, overfit(*fixed_windows(small_data))[1].item(),
                              overfit(*eval_sets[1])[1].item()))
            overfit.train()
        _, loss = overfit(*get_batch(small_data))
        opt.zero_grad(); loss.backward(); opt.step()
    return curve

# %%
# CORE: run it, and find the lowest validation loss.
curve = train_small()
for step, tr, va in curve[::2]:
    print(f"step {step:3d}   train {tr:.3f}   validation {va:.3f}")
low = min(curve, key=lambda c: c[2])
print(f"validation was best at step {low[0]} ({low[2]:.3f}) "
      "and has been getting worse since")

# %%
# PICTURE: the validation loss turns around.
draw_curves(curve, "Overfitting: the validation loss turns around",
            train_name="training text (600 characters)")

# %% [markdown]
# **Notice:** this is **overfitting**. The validation loss falls, turns and climbs, while the training loss heads for 0.
#
# | What you see | What it means | What to try |
# |---|---|---|
# | both losses high and flat | the model cannot learn this | check for a bug; a larger model |
# | both still falling together | the model is learning | train longer |
# | training falls, validation rises | memorizing | more data, stop earlier |
# | loss at start far from ln V | bad start or a leak | check weights and targets |
#
# The remedies, in the order to try them: more data, stopping at the lowest validation loss, dropout and weight decay, a smaller model.
#
# Stopping there is called **early stopping**. For large language models, more data is the remedy that counts. That is week 23.
#
# **Keep this.** While both losses fall together, the model learns. When only the training loss falls, it memorizes.
#
# ## 6. Letting the model write
#
# **Why now:** the weights are fixed. To write, the model needs a loop around it.
#
# Every round makes four moves.
#
# 1. **Crop** the text to the last `block_size` tokens.
# 2. **Predict:** run the model on them.
# 3. **Sample** one token from the probabilities at the last position.
# 4. **Append** it to the text.

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `ids[:, -block_size:]` | Keeps at most the last 48 tokens. |
# | `logits[0, -1]` | The scores after the last token: the next character. |
# | `topk(3)` | The three most likely characters, for printing. |
# | `multinomial` | Draws one character by its probability. |
# | `cat` | Adds it to the text. |

# %%
# CORE: one round of the loop.
def one_round(ids):
    logits, _ = model(ids[:, -block_size:])                   # crop, predict
    probs = F.softmax(logits[0, -1], dim=-1)                  # the last position
    top = probs.topk(3)
    choice = torch.multinomial(probs, 1)                      # sample
    return torch.cat([ids, choice[None]], dim=1), top, choice   # append

# %%
# CORE: six rounds, starting from "the b".
torch.manual_seed(4)
ids = torch.tensor([encode("the b")])
rounds = []
with torch.no_grad():
    for _ in range(6):
        before = decode(ids[0].tolist())
        ids, top, choice = one_round(ids)
        names = [chars[i] for i in top.indices.tolist()]
        rounds.append((before, names, top.values.tolist(), chars[choice.item()]))
        options = "  ".join(f"{n!r} {p:.2f}"
                            for n, p in zip(names, top.values.tolist()))
        print(f"top three: {options:34s} drew {chars[choice.item()]!r}   "
              f"text so far {decode(ids[0].tolist())!r}")

# %%
# PICTURE: the probabilities of the six rounds.
draw_rounds(rounds)

# %% [markdown]
# **Notice:** inside a word one character is often almost certain. At the start of a word the model is less sure.
#
# ### A mistake: no crop
#
# **Decide first.** The position table has `block_size` rows. Someone leaves out the crop. The text now has one token more. What happens?

# %%
# CORE: the mistake: one token more than the position table holds.
try:
    model(torch.zeros(1, block_size + 1, dtype=torch.long))
except IndexError as e:
    print("IndexError:", e)

# %% [markdown]
# **Notice:** there are position rows 0 to 47. The 49th token asks for row 48, which does not exist.
#
# **The fix** is the crop: the model reads only the last `block_size` tokens.

# %%
# CORE: the fix: crop, then run.
long_ids = torch.zeros(1, block_size + 1, dtype=torch.long)
with torch.no_grad():
    logits, _ = model(long_ids[:, -block_size:])
print("text:", long_ids.shape[1], "tokens   model reads:", logits.shape[1])

# %% [markdown]
# **Notice:** cropping also means that the model forgets everything older than `block_size` characters. That is its **context window**.
#
# **Keep this.** To write, repeat four moves: crop to the block size, predict, sample from the last position, append.
#
# The model reads the same characters again in every round. Week 22 shows how to avoid this waste.
#
# ## 7. What separates this from the real thing
#
# **Why now:** this model has the same parts as GPT-2. What differs is size.
#
# ### Size

# %%
# CORE: count GPT-2 small in our class. The "meta" device stores only shapes.
with torch.random.fork_rng(devices=[]), torch.device("meta"):
    big = GPT(50257, 1024, d=768, layers=12, h=12)
big.head.weight = big.tok.weight                 # the output reuses the token table
mine = sum(p.numel() for p in model.parameters())
theirs = sum(p.numel() for p in big.parameters())
print(f"ours {mine:,}   GPT-2 {theirs:,}   about {theirs / mine:,.0f} times")

# %%
# PICTURE: the two sizes.
draw_sizes(mine, theirs)

# %% [markdown]
# **Notice:** about 800 times as many parameters. The real GPT-2 also has biases in attention, so its count is a little higher.
#
# It also reads tokens that are pieces of words, not single characters. And it learned from far more text.
#
# ### Does it write or does it copy?
#
# A direct test: find the longest stretch of generated text that also stands in the training text.

# %%
# CORE: the longest stretch of a text that is in the training text.
train_text = text[:split]

def longest_copy(generated):
    best = ""
    for i in range(len(generated)):
        while (i + len(best) < len(generated)
               and generated[i:i + len(best) + 1] in train_text):
            best = generated[i:i + len(best) + 1]
    return best

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `for i` | Tries every starting place. |
# | `while` | Grows the stretch as long as the training text holds it. |
# | `best` | The longest stretch found so far. |

# %%
# CORE: write 400 characters and test them.
out = sample(prompt="when the ", length=400, seed=7)
print(out)
copied = longest_copy(out)
print(f"\nlongest stretch found in the training text: "
      f"{len(copied)} characters: {copied!r}")

# %% [markdown]
# **Notice:** 91 characters in a row are copied. The template repeats itself, so whole sentences come back word for word.
#
# ### Context helps
#
# The loss is an average over all positions of the window. Position 1 has one character to go on, position 48 has 48.
#
# We look at each position separately, on validation text.

# %%
# CORE: the loss at each position, over 400 validation windows.
model.eval()
with torch.no_grad():
    starts = torch.randint(0, len(val_data) - block_size - 1, (400,))
    xv = torch.stack([val_data[s:s + block_size] for s in starts])
    yv = torch.stack([val_data[s + 1:s + block_size + 1] for s in starts])
    per_position = F.cross_entropy(model(xv)[0].transpose(1, 2), yv,
                                   reduction="none").mean(0)

# %%
# PICTURE: loss against the amount of context.
draw_context(per_position.tolist())

# %%
# CORE: three readings from the curve.
print(f"1 character of context: {per_position[0]:.2f}    "
      f"8 characters: {per_position[7]:.2f}    "
      f"last 10 positions: {per_position[-10:].mean():.2f}")

# %% [markdown]
# **Notice:** most of the gain comes in the first ten characters or so. That is enough to know which word you are in.
#
# After that this small text offers little more to learn from. On real text the curve keeps falling for thousands of tokens.
#
# This is one reason why context windows have grown.
#
# **Keep this.** This model has the same parts as GPT-2. It differs in size, in its tokens and in the amount of text.
#
# ## On your own machine
#
# With more time, try a larger setting on a text of your own. The changes are only numbers.
#
# This cell is for reading and is not run here.
#
# ```python
# text = open("my_text.txt", encoding="utf-8").read()     # a few 100,000 characters or more
# device = ("cuda" if torch.cuda.is_available()
#           else "mps" if torch.backends.mps.is_available() else "cpu")
#
# block_size, batch_size = 256, 64
# model = GPT(vocab_size, block_size, d=384, layers=6, h=6, dropout=0.2).to(device)
# # move every batch to the same device: x, y = x.to(device), y.to(device)
# # and create positions on it: torch.arange(T, device=ids.device)
# # then train for several thousand steps, and keep the weights
# # with the lowest validation loss:
# torch.save(model.state_dict(), "gpt.pt")
# ```
#
# ## Common confusions
#
# | Belief | What is true |
# |---|---|
# | The data needs labels written by people. | The next character of the text is the label. |
# | A low loss at the start is good. | Far below ln V means that something leaks. |
# | A falling training loss means the model gets better. | Only the validation loss shows that. |
# | The model can read the whole text while it writes. | It reads at most `block_size` tokens. |
# | A small GPT is a different kind of model. | It has the same parts, only smaller. |
#
# ## Recap: the page to keep
#
# - The training data is the text itself. The targets are the inputs moved by one.
# - The model is embeddings, blocks, a final norm and a linear head.
# - Before a long run, check the loss at the start (ln V) and memorize one batch.
# - Track training and validation loss. When they part, the model is memorizing.
# - Generation is a loop: crop, predict, sample, append.
#
# **Next:** the practice notebook, where you write the main pieces again from memory.
