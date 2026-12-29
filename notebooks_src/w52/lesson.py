# %% [markdown]
# # Week 52 · The whole stack in one notebook
#
# This is the last notebook of the course. It is a review, not a new topic.
#
# We start with raw text. We end with a small assistant that looks up a fact before it answers. Every stage is a small copy of something you built before.
#
# The question of the week: **what can you do without the page?**
#
# **How to use it.** Treat it as an exam with the answers in view.
#
# 1. Read the line **Say first** before a code cell.
# 2. Close your eyes and say how you would write the code.
# 3. Read the cell and run it.
# 4. If you could not say it, write down the week number. Go back to that week later.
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
# | Blue | text, tokens, vectors, and the correct model |
# | Green | the chosen token, a right answer |
# | Amber | the step or item we look at |
# | Rose | a mistake, the broken model |
# | Violet | a part that you add yourself |

# %%
# CORE: load the libraries and fix the random numbers.
import copy
import math
import re
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)                 # one thread is fastest for small matrices
rng = np.random.default_rng(0)

# %% [markdown]
# These lines load the tools. The seed and `rng` make the random numbers the same in every run. The times that are printed can differ.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
from matplotlib.patches import FancyBboxPatch

BLUE, AMBER, GREEN, ROSE = "#2747D4", "#C77700", "#17694A", "#C62F45"
VIOLET, GRAY = "#6B46C1", "#8A92A6"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _box(ax, x, y, w, h, text, color, size=11, fill="white", dash=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fill, ec=color, lw=1.8, ls="--" if dash else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=color)


def _canvas(width, height, title, xmax, ymax):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off"); ax.set_title(title)
    return ax


def _arrow(ax, a, b, color=GRAY, bend=0.0, dash=False):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=1.6, ls="--" if dash else "-",
        connectionstyle=f"arc3,rad={bend}", shrinkA=1, shrinkB=1))


def draw_stages():
    names = [("1 tokenizer", "week 13"), ("2 batches", "weeks 12, 15, 23"),
             ("3 train a GPT", "weeks 17-21, 24"), ("4 sample", "week 22"),
             ("5 cache", "weeks 22, 34"), ("6 LoRA", "weeks 29, 30"),
             ("7 8 bits", "week 33"), ("8 retrieval", "weeks 37, 38")]
    ax = _canvas(9, 3.2, "Eight stages: text goes in, an assistant comes out", 16, 6)
    for i, (name, week) in enumerate(names):
        col, row = (i % 4, 0) if i < 4 else (7 - i, 1)
        x, y = 4.05 * col + 0.1, 3.5 - 2.9 * row
        _box(ax, x, y, 3.4, 1.7, "", BLUE)
        ax.text(x + 1.7, y + 1.15, name, ha="center", va="center", color=BLUE,
                fontsize=12, fontweight="bold")
        ax.text(x + 1.7, y + 0.5, week, ha="center", va="center", fontsize=10.5)
    for c in range(3):
        _arrow(ax, (4.05 * c + 3.55, 4.35), (4.05 * c + 4.1, 4.35))
        _arrow(ax, (4.05 * c + 4.1, 1.45), (4.05 * c + 3.55, 1.45))
    _arrow(ax, (13.95, 3.4), (13.95, 2.4))
    plt.show()


def draw_docs(docs):
    ax = _canvas(9, 0.55 * len(docs) + 0.8,
                 "Documents: fact (blue), question (gray), answer (green)",
                 16, len(docs))
    for r, doc in enumerate(docs):
        words, y = doc.split(), len(docs) - r - 0.9
        q = next(i for i, w in enumerate(words) if w in ("where", "what"))
        end = words.index("?")
        for i, w in enumerate(words):
            color = BLUE if i < q else GRAY if i <= end else GREEN
            _box(ax, 1.25 * i + 0.1, y, 1.15, 0.75, w, color, 10.5)
    plt.show()


def draw_tokens(texts):
    ax = _canvas(9, 2.3, "Text cut into tokens (a dot shows a leading space)",
                 11.4, 2.2)
    for r, text in enumerate(texts):
        for i, t in enumerate(encode(text)):
            _box(ax, i + 0.05, 1.3 - 1.1 * r, 0.9, 0.7,
                 vocab[t].replace(" ", "·"), BLUE, 11)
    plt.show()


def draw_batch(x, y):
    n = 14
    ax = _canvas(10, 2.3, "One row of a batch: the target is the input moved by one",
                 n + 1.3, 2.3)
    for row, (name, ids) in enumerate((("input", x), ("target", y))):
        top = 1.35 - 1.05 * row
        ax.text(1.15, top + 0.35, name, ha="right", va="center")
        for i in range(n):
            t = int(ids[i])
            text = "skip" if t == -100 else vocab[t].replace(" ", "·")
            color = GRAY if t in (-100, 0) else (BLUE if row == 0 else GREEN)
            text = text.replace("<end>", "end")
            _box(ax, 1.3 + i, top, 0.93, 0.7, text, color, 10)
    plt.show()


def draw_blocks(show_broken=False):
    rows = [("correct block", False), ("broken block", True)][:2 if show_broken else 1]
    title = "The broken block has no path around attention" if show_broken else \
        "One block: each part adds to what came in"
    ax = _canvas(9, 2.0 * len(rows) + 0.6, title, 14, 2.6 * len(rows))
    for r, (name, broken) in enumerate(rows):
        y = 2.6 * (len(rows) - r - 1) + 0.2
        ax.text(0.1, y + 1.95, name, color=ROSE if broken else BLUE, fontsize=11.5)
        _box(ax, 0.1, y, 1.3, 0.9, "x in", BLUE)
        _box(ax, 2.4, y, 3.0, 0.9, "attention", BLUE)
        _box(ax, 6.4, y, 0.8, 0.9, "" if broken else "+", ROSE if broken else BLUE,
             16, dash=broken)
        _box(ax, 8.1, y, 3.0, 0.9, "feed-forward", BLUE)
        _box(ax, 11.8, y, 0.8, 0.9, "+", BLUE, 16)
        for a, b in ((1.4, 2.4), (5.4, 6.4), (7.2, 8.1), (11.1, 11.8), (12.6, 13.5)):
            _arrow(ax, (a, y + 0.45), (b, y + 0.45))
        _arrow(ax, (1.8, y + 0.95), (6.8, y + 0.95), ROSE if broken else GREEN,
               -0.22, broken)
        _arrow(ax, (7.7, y + 0.95), (12.2, y + 0.95), GREEN, -0.24)
    plt.show()


def draw_loss(losses, chance):
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.plot(losses, color=BLUE, lw=1.3, label="training loss")
    ax.axhline(chance, color=GRAY, ls=":", label="ln V: knows nothing")
    ax.set_xlabel("training step"); ax.set_ylabel("loss")
    ax.set_title("The loss falls fast, then stays near 0.3")
    ax.legend(loc="center right")
    plt.show()


def draw_probs(panels):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2), sharex=True)
    for ax, (title, p) in zip(axes.flat, panels):
        top = p.topk(4)
        names = [vocab[i].strip() for i in top.indices]
        values = top.values.tolist()
        ax.barh(range(4), values, color=[GREEN] + [BLUE] * 3)
        ax.set_yticks(range(4), names); ax.invert_yaxis()
        for i, v in enumerate(values):
            ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=10.5)
        ax.set_xlim(0, 1.12); ax.set_title(title, fontsize=11)
    fig.suptitle("Next token: the four most likely choices", fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_cache(n):
    fig, axes = plt.subplots(2, 1, figsize=(8, 3.8))
    for ax, cached, name in zip(axes, (False, True), ("no cache", "cache")):
        total = 0
        for step in range(3):
            length = n + step
            new = length if (not cached or step == 0) else 1
            total += new
            for i in range(length):
                done = i >= length - new
                ax.add_patch(plt.Rectangle((i, 2 - step), 0.9, 0.8,
                             fc=AMBER if done else "white",
                             ec=AMBER if done else GRAY, lw=1.2))
            ax.text(-0.3, 2.4 - step, f"step {step + 1}", ha="right", va="center",
                    fontsize=10.5)
        ax.set_xlim(-2.2, n + 3); ax.set_ylim(-0.1, 3); ax.axis("off")
        ax.set_title(f"{name}: {total} positions processed (amber)", fontsize=11.5)
    plt.tight_layout(); plt.show()


def draw_pairs(docs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, verb, things in zip(axes, ("lives", "likes"), (cities, drinks)):
        table = pair_counts(docs, verb, things)
        ax.imshow(table, cmap="Blues", vmin=0, vmax=table.max() * 1.5)
        for i in range(len(names)):
            for j in range(len(things)):
                ax.text(j, i, int(table[i, j]), ha="center", va="center",
                        fontsize=10)
        ax.set_xticks(range(len(things)), things, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_title("name and city" if verb == "lives" else "name and drink",
                     fontsize=11.5)
    fig.suptitle("Every name meets every city and every drink in training",
                 fontweight="bold")
    plt.tight_layout(); plt.show()


def pair_counts(docs, verb, things):
    table = np.zeros((len(names), len(things)), dtype=int)
    for doc in docs:
        w = doc.split()
        if w[1] == verb:
            table[names.index(w[0]), things.index(w[3 if verb == "lives" else 2])] += 1
    return table


def draw_compare(good, bad):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    smooth = np.ones(10) / 10
    for losses, color, style, name in ((good, BLUE, "-", "with x +"),
                                       (bad, ROSE, "--", "without x +")):
        ax.plot(np.arange(9, len(losses)), np.convolve(losses, smooth, "valid"),
                color=color, ls=style, lw=1.6, label=name)
    ax.axvline(50, color=AMBER, lw=1, ls=":")
    ax.text(58, 2.6, "step 50", color=AMBER)
    ax.set_xlabel("training step"); ax.set_ylabel("loss, mean of 10 steps")
    ax.set_title("The broken model learns more slowly at the start"); ax.legend()
    plt.show()


@torch.no_grad()
def own_weight(m):
    """Mean attention weight that a token puts on itself, over blocks and heads."""
    found = []

    def look(attn, inputs, output):
        B, T, D = inputs[0].shape
        q, k, _ = (t.view(B, T, attn.heads, D // attn.heads).transpose(1, 2)
                   for t in attn.qkv(inputs[0]).chunk(3, dim=-1))
        s = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        weights = s.masked_fill(future, float("-inf")).softmax(-1)
        own = weights.diagonal(dim1=-2, dim2=-1)
        real = (Y_val != -100)[:, 1:]                    # no padding, no first token
        found.append(own[:, :, 1:].transpose(1, 2)[real].mean().item())

    hooks = [b.attn.register_forward_hook(look) for b in m.blocks]
    m(X_val)
    for h in hooks:
        h.remove()
    return float(np.mean(found))


def draw_lora(losses, trainable, total):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    a.barh(["new (LoRA)", "frozen"], [trainable, total], color=[VIOLET, GRAY])
    a.set_xlim(0, total * 1.35); a.set_xlabel("parameters")
    for i, v in enumerate((trainable, total)):
        a.text(v + total * 0.02, i, f"{v:,}", va="center")
    a.set_title("Only a small part learns")
    b.plot(losses, color=VIOLET, lw=1.5)
    b.set_xlabel("training step"); b.set_ylabel("loss on the answers")
    b.set_title("The new form is learned")
    plt.tight_layout(); plt.show()


def draw_sizes(before, after):
    fig, ax = plt.subplots(figsize=(7, 2.3))
    ax.barh(["32 bits", "8 bits"], [before / 1000, after / 1000], color=[GRAY, BLUE])
    for i, v in enumerate((before, after)):
        ax.text(v / 1000 + 4, i, f"{v / 1000:.0f} kB", va="center")
    ax.invert_yaxis(); ax.set_xlim(0, before / 1000 * 1.18)
    ax.set_title("Size of the model"); plt.tight_layout(); plt.show()


def draw_scores(question, notes, scores):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    best = int(np.argmax(scores))
    ax.barh(range(len(notes)), scores,
            color=[AMBER if i == best else BLUE for i in range(len(notes))])
    ax.set_yticks(range(len(notes)), notes); ax.invert_yaxis()
    for i, v in enumerate(scores):
        ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=10.5)
    ax.set_xlim(0, max(scores) * 1.18); ax.set_xlabel("BM25 score")
    ax.set_title(f'Which note fits "{question}"'); plt.tight_layout(); plt.show()

# %% [markdown]
# ## The plan
#
# Before you read on: can you name the steps from raw text to an answer? Count them on your fingers.

# %%
# PICTURE: the eight stages and the weeks that taught them.
draw_stages()

# %% [markdown]
# The model has fewer than a hundred thousand parameters. It trains on a CPU. The code has the same shape as the code of a large model.

# %% [markdown]
# ## 0. The text (week 12)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | lists of names, cities and drinks | 3000 short documents | 12 |
#
# Our texts describe a tiny world. People live in cities and like drinks.
#
# Most documents give a fact, ask a question about it and answer. About one in five has no fact, as real text often does.
#
# **Say first:** how would you build one such document from a name and a city?

# %%
# CORE: the words of the tiny world.
names = ("ada ben cleo dan eva finn gina hugo iris jack kira liam "
         "mona nils olga paul").split()
cities = "oslo rome lima cairo delhi quito paris tokyo".split()
drinks = "tea milk juice cocoa water coffee soup cider".split()

# %% [markdown]
# `split()` cuts a sentence at the spaces and gives a list of words. There are 16 names, 8 cities and 8 drinks.

# %%
# CORE: build one document.
def document(name, relation, thing, style="plain", with_fact=True):
    if relation == "lives":
        fact, question = f"{name} lives in {thing} .", f"where does {name} live ?"
    else:
        fact, question = f"{name} likes {thing} .", f"what does {name} like ?"
    answer = f"{thing} ." if style == "plain" else fact
    return f"{fact} {question} {answer}" if with_fact else f"{question} {answer}"

print(document("ada", "lives", "oslo"))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `if relation == "lives":` | picks the words for a city or for a drink |
# | `answer = ...` | a short answer, or the whole sentence if `style` is not `"plain"` |
# | `return ...` | fact, question and answer, or only question and answer |
#
# **Say first:** how do you draw many random facts with `rng`?

# %%
# CORE: draw random facts, then write 3000 documents.
def random_facts(n):
    out = []
    for _ in range(n):
        relation = rng.choice(["lives", "likes"])
        name = rng.choice(names)
        thing = rng.choice(cities if relation == "lives" else drinks)
        out.append((str(name), str(relation), str(thing)))
    return out

docs = [document(*f, with_fact=rng.random() > 0.2) for f in random_facts(3000)]
print("\n".join(docs[:6]))
print(len(docs), "documents,", sum(map(len, docs)), "characters")

# %% [markdown]
# The first line printed has no fact: it is only a question and an answer. Each other line states the fact first. The pairs are random, so no model can learn that Ada lives in Oslo.
#
# The only way to answer well is to **read the fact**. Stage 8 needs this skill.

# %%
# PICTURE: the first four documents.
draw_docs(docs[:4])

# %% [markdown]
# ## 1. A tokenizer (week 13)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | the documents as characters | a list of tokens and their numbers | 13 |
#
# Byte-pair encoding starts from single characters. Then it merges the most frequent pair of neighbors, again and again.
#
# A space belongs to the word after it, as in the GPT tokenizers.
#
# **Say first:** which pattern cuts a text into words and keeps the space in front?

# %%
# CORE: cut a text into words; a space stays in front of its word.
def split_words(text):
    return re.findall(r" ?\S+", text)

print(split_words("ada lives in oslo ."))

# %% [markdown]
# The pattern ` ?\S+` means: a space if there is one, then characters that are not spaces.
#
# **Say first:** what do you count, and what do you merge, in one round of byte-pair encoding?

# %%
# CORE: learn merges, and apply one merge to a word.
def train_bpe(texts, n_merges):
    words = Counter(w for t in texts for w in split_words(t))
    pieces = {w: tuple(w) for w in words}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, count in words.items():
            for pair in zip(pieces[w], pieces[w][1:]):
                pairs[pair] += count
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))    # a tie goes by the pair
        merges.append(best)
        pieces = {w: merge(p, best) for w, p in pieces.items()}
    return merges

def merge(pieces, pair):
    out, i = [], 0
    while i < len(pieces):
        if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
            out.append(pieces[i] + pieces[i + 1]); i += 2
        else:
            out.append(pieces[i]); i += 1
    return tuple(out)

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `words = Counter(...)` | counts how often each word occurs |
# | `pieces = {w: tuple(w) ...}` | each word starts as single characters |
# | `pairs[pair] += count` | counts each pair of neighbors over all words |
# | `best = max(...)` | picks the most frequent pair |
# | `def merge` | glues that pair into one piece everywhere |
#
# Before you run it: we ask for 200 merges. Will we get 200?

# %%
# CORE: train the tokenizer and build the vocabulary.
merges = train_bpe(docs, 200)
alphabet = sorted(set("".join(docs)) | set("abcdefghijklmnopqrstuvwxyz"))
vocab = ["<end>"] + alphabet + ["".join(m) for m in merges]
stoi = {t: i for i, t in enumerate(vocab)}
print(len(merges), "merges,", len(vocab), "tokens")
print("the first merges:", merges[:6])

# %% [markdown]
# We got 139 merges, not 200. After that every word is one token, so no pair is left to merge. The vocabulary is `<end>`, the characters and the merged pieces.
#
# **Say first:** how do you turn a new text into token numbers, and back?

# %%
# CORE: encode a text into token numbers, and decode numbers into text.
@lru_cache(maxsize=None)                      # remember words: they repeat often
def encode_word(w):
    p = tuple(w)
    for m in merges:
        p = merge(p, m)
    return [stoi[t] for t in p]

def encode(text):
    return [i for w in split_words(text) for i in encode_word(w)]

decode = lambda ids: "".join(vocab[i] for i in ids)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `for m in merges:` | applies the merges in the order they were learned |
# | `def encode` | encodes each word and joins the lists |
# | `decode = ...` | glues the pieces back into text |
#
# Before you run it: `zelda` and `bali` were never in the training text. What happens to them?

# %%
# CORE: compare a known sentence with an unknown one.
print([vocab[i] for i in encode("ada lives in oslo .")])
print([vocab[i] for i in encode("zelda lives in bali .")])

# %%
# PICTURE: the same two sentences as tokens.
draw_tokens(["ada lives in oslo .", "zelda lives in bali ."])

# %% [markdown]
# Every word of our world is one token. The unknown words fall apart into smaller pieces, so nothing is lost.

# %% [markdown]
# ## 2. Batches (weeks 12, 15 and 23)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | the documents | two tables of numbers: inputs and targets | 12, 15, 23 |
#
# Every document becomes one row: its tokens, an end marker and filler. The target is the same row moved by one.
#
# A position with the target -100 is skipped by the loss. With long real documents you would cut windows from one long stream (week 23).
#
# **Say first:** how do you make the input row and the target row of one document?

# %%
# CORE: turn documents into input rows and target rows.
BLOCK = 20

def rows(texts, score_from=lambda text: 0):
    """Targets before token number score_from(text) are not scored."""
    X, Y = [], []
    for text in texts:
        ids, first = encode(text) + [0], score_from(text)
        y = [i if n + 1 >= first else -100 for n, i in enumerate(ids[1:])]
        pad = BLOCK - len(y)
        X.append(ids[:-1] + [0] * pad)
        Y.append(y + [-100] * pad)
    return torch.tensor(X), torch.tensor(Y)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `ids = encode(text) + [0]` | token numbers, then the end marker, number 0 |
# | `y = ...` | the next token for each position, or -100 |
# | `pad = BLOCK - len(y)` | how much filler brings the row to length 20 |
# | `X.append`, `Y.append` | add one row of input and one row of targets |
#
# Before you run it: we keep 9 of 10 documents for training. How many rows is that?

# %%
# CORE: build all rows and split them into training and validation.
X_all, Y_all = rows(docs)
cut = int(0.9 * len(docs))
X_train, Y_train = X_all[:cut], Y_all[:cut]
X_val, Y_val = X_all[cut:], Y_all[cut:]
print("training rows:", tuple(X_train.shape), " validation rows:", tuple(X_val.shape))
print("input :", [vocab[i] for i in X_train[0, :6]])
print("target:", [vocab[i] for i in Y_train[0, :6]])

# %% [markdown]
# There are 2700 training rows and 300 validation rows, each 20 long.

# %%
# PICTURE: the first training row. The first 14 of 20 positions.
draw_batch(X_train[0], Y_train[0])

# %% [markdown]
# Each green box is the token that comes right after the blue box over it. The loss skips the filler.

# %% [markdown]
# ## 3. The model (weeks 17 to 21)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | a row of token numbers | a score for every token in the vocabulary, at every position | 17 to 21, 24 |
#
# The model has two blocks. Each block has causal attention and a feed-forward part. Each part adds to what came in (week 20).
#
# The token table is also used for the output (week 24). The option `cache` is for stage 5. Skip it on the first read.
#
# **Say first:** what are the steps of causal attention, from `x` to the result?

# %%
# CORE: causal attention with several heads.
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.heads, D // self.heads).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        total = k.shape[2]
        future = torch.triu(torch.ones(T, total, dtype=torch.bool),
                            diagonal=total - T + 1)
        z = scores.masked_fill(future, float("-inf")).softmax(-1) @ v
        return self.proj(z.transpose(1, 2).reshape(B, T, D))

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `q, k, v = ...` | make queries, keys and values, and split them into heads |
# | `if cache is not None:` | keeps old keys and values for stage 5 |
# | `scores = ...` | query times key, divided by the root of the key size |
# | `future = ...` | marks the positions that come later |
# | `z = ... @ v` | softmax without the future, then the mix of values |
# | `return self.proj(...)` | joins the heads and applies one last layer |
#
# **Say first:** in which order does a block use attention, normalization and the feed-forward part?

# %%
# CORE: one block. Each part adds to what came in.
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)
        return x + self.ff(self.ln2(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.ln1, self.ln2` | two normalizations, one before each part |
# | `self.ff = ...` | the feed-forward part: wider, GELU, narrow again |
# | `x = x + self.attn(...)` | adds what attention found to `x` |
# | `return x + self.ff(...)` | adds what the feed-forward part found |

# %%
# PICTURE: the path of one block. The green arrows are the two "x +".
draw_blocks()

# %% [markdown]
# **Say first:** which tables does the model need before the first block, and after the last one?

# %%
# CORE: the whole model.
class GPT(nn.Module):
    def __init__(self, n_vocab, d=48, heads=4, layers=2):
        super().__init__()
        self.tok, self.pos = nn.Embedding(n_vocab, d), nn.Embedding(BLOCK, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        for p in (self.tok.weight, self.pos.weight):
            nn.init.normal_(p, std=0.02)

    def forward(self, ids, caches=None, start=0):
        h = self.tok(ids) + self.pos(torch.arange(start, start + ids.shape[1]))
        for i, block in enumerate(self.blocks):
            h = block(h, caches[i] if caches is not None else None)
        return self.ln(h) @ self.tok.weight.T              # weight tying

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.tok, self.pos` | a vector for each token and for each position |
# | `h = self.tok(ids) + self.pos(...)` | adds the two vectors |
# | `for ... self.blocks` | runs the blocks one after the other |
# | `return ... self.tok.weight.T` | scores each token with the same table |
#
# Before you run it: the model knows nothing yet. Which loss do you expect with 169 tokens?

# %%
# CORE: build the model and check the loss before training.
torch.manual_seed(1)
model = GPT(len(vocab))
n_params = sum(p.numel() for p in model.parameters())
x, y = X_train[:64], Y_train[:64]
start_loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
print(f"{n_params:,} parameters")
print(f"loss before training {start_loss.item():.3f}")
print(f"ln(vocabulary)       {math.log(len(vocab)):.3f}")

# %% [markdown]
# The loss before training is close to $\ln V$: an even guess over all tokens. This is the first debugging check of week 50.
#
# **Say first:** how does the learning rate change during training (week 24)?

# %%
# CORE: warm up the learning rate, then lower it along a cosine.
def lr_at(step, total, peak, warmup=40):
    if step < warmup:
        return peak * (step + 1) / warmup
    part = (step - warmup) / (total - warmup)
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * part)))

for s in (0, 39, 250, 499):
    print(f"step {s:3d}: learning rate {lr_at(s, 500, 6e-3):.5f}")

# %% [markdown]
# The rate rises until step 39. Then it falls to a small value at the last step.
#
# The number π is half a turn (week 3). While `part` goes from 0 to 1, the angle goes from 0° to 180°, and its cosine falls from 1 to −1.
#
# **Say first:** what are the five actions of one training step (week 21)?

# %%
# CORE: the training loop, with clipping.
def fit(model, get_batch, steps, peak):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=peak, weight_decay=0.01)
    losses = []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, peak)
        loss = get_batch(model)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())
    return losses

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `params = ...` | only the parameters that may change |
# | `g["lr"] = ...` | sets the learning rate of this step |
# | `loss = get_batch(model)` | forward pass on one batch |
# | `loss.backward()` | computes the gradients |
# | `clip_grad_norm_` | shortens a very large gradient |
# | `opt.step()` | changes the parameters |
#
# **Say first:** how do you pick a random batch and compute its loss?

# %%
# CORE: the loss on one random batch of 32 rows.
gen = torch.Generator().manual_seed(2)

def pretrain_loss(model):
    pick = torch.randint(0, len(X_train), (32,), generator=gen)
    x, y = X_train[pick], Y_train[pick]
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)

# %% [markdown]
# `gen` is a separate random number source for the batches. `ignore_index=-100` skips the positions without a target.
#
# Before you run it: can the loss reach 0 on these texts?

# %%
# CORE: train for 500 steps, then measure on the validation rows.
t0 = time.time()
losses = fit(model, pretrain_loss, steps=500, peak=6e-3)
model.eval()

@torch.no_grad()
def val_loss(model):
    logits = model(X_val)
    loss = F.cross_entropy(logits.flatten(0, 1), Y_val.flatten(), ignore_index=-100)
    return loss.item()

base_val = val_loss(model)
print(f"trained in {time.time() - t0:.0f} s   training loss {losses[-1]:.3f}")
print(f"validation loss {base_val:.3f}   perplexity {math.exp(base_val):.2f}")

# %%
# PICTURE: the loss over the 500 steps.
draw_loss(losses, math.log(len(vocab)))

# %% [markdown]
# No, the loss does not reach 0. Which name and which city come next is random. No model can predict that (entropy, week 5).
#
# What it **can** learn is the grammar, and that the answer repeats the fact.

# %% [markdown]
# ## 4. Sampling (week 22)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | the scores for the next token | probabilities, and one chosen token | 22 |
#
# Temperature stretches or flattens the scores. Top-p keeps the smallest set of top tokens whose probabilities reach at least `p`.
#
# **Say first:** how do you apply temperature, and then cut at top-p?

# %%
# CORE: probabilities with temperature and top-p.
def next_probs(logits, temperature=1.0, top_p=1.0):
    probs = (logits / temperature).softmax(-1)
    order = probs.argsort(descending=True)
    sorted_p = probs[order]
    drop = sorted_p.cumsum(0) - sorted_p >= top_p   # enough mass before this one
    sorted_p[drop] = 0
    out = torch.zeros_like(probs)
    out[order] = sorted_p / sorted_p.sum()
    return out

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `probs = ...` | divides by the temperature, then softmax |
# | `order = ...` | the tokens from most to least likely |
# | `drop = ...` | true if the tokens before already reach `p` |
# | `out[order] = ...` | puts the kept values back and makes the sum 1 |
#
# **Say first:** how do you read the four most likely next tokens of a prompt?

# %%
# CORE: show the most likely next tokens after a prompt.
@torch.no_grad()
def show_top(prompt, **kw):
    p = next_probs(model(torch.tensor([encode(prompt)]))[0, -1], **kw)
    top = p.topk(4)
    pairs = "  ".join(f"{vocab[i]!r} {v:.2f}" for v, i in zip(top.values, top.indices))
    print(f"{str(kw):22s} {pairs}   ({int((p > 0).sum())} tokens possible)")
    return p

# %% [markdown]
# `model(...)[0, -1]` takes the scores at the last position. `topk(4)` gives the four largest values.
#
# Before you run it: the first three calls use the prompt `ada lives in`. The last call also states the fact and asks. In which call is one city far ahead?

# %%
# CORE: one prompt with three settings, then a prompt that holds the answer.
p1 = show_top("ada lives in")
p2 = show_top("ada lives in", temperature=0.5)
p3 = show_top("ada lives in", top_p=0.5)
p4 = show_top("ada lives in oslo . where does ada live ?")

# %%
# PICTURE: the four calls.
draw_probs([('"ada lives in"', p1), ('"ada lives in", temperature 0.5', p2),
            ('"ada lives in", top-p 0.5', p3), ('the fact, then the question', p4)])

# %% [markdown]
# The last call is the answer: `oslo` has 0.92. The weights are the same, and only the text before is different.
#
# The first prompt has no right answer, so the cities share the probability. With top-p 0.5 only 4 tokens stay possible.
#
# With temperature 0.5, 31 tokens are counted as possible. The others are so small that rounding drops them.

# %% [markdown]
# ## 5. Generation with a cache (weeks 22 and 34)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | a prompt | new tokens, one after the other | 22, 34 |
#
# Without a cache, every new token computes the whole text again. With a cache, we keep the old keys and values. Then we feed in only the newest token.
#
# **Say first:** what does one round of the generation loop do?

# %%
# CORE: add one token at a time, with or without a cache.
@torch.no_grad()
def generate(model, prompt, max_new=6, temperature=0.0, top_p=1.0,
             cached=True, gen=None):
    ids = encode(prompt)
    caches = [{} for _ in model.blocks] if cached else None
    work, fed = 0, 0                       # work: token positions processed
    for _ in range(max_new):
        chunk = ids[fed:] if cached else ids
        start = fed if cached else 0
        logits = model(torch.tensor([chunk]), caches, start=start)[0, -1]
        work, fed = work + len(chunk), len(ids)
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            probs = next_probs(logits, temperature, top_p)
            nxt = int(torch.multinomial(probs, 1, generator=gen))
        if nxt == 0:                       # the end marker
            break
        ids.append(nxt)
    return decode(ids)[len(prompt):].strip(), work

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `caches = ...` | one empty store for each block |
# | `chunk = ...` | only the new tokens with a cache, else all tokens |
# | `if temperature == 0:` | takes the most likely token |
# | `else:` | draws a token from the probabilities |
# | `if nxt == 0:` | stops at the end marker |
#
# Before you run it: will the two answers differ? Which run processes fewer positions?

# %%
# CORE: the same prompt without and with the cache.
prompt = "mona likes cocoa . what does mona like ?"
for cached in (False, True):
    text, work = generate(model, prompt, cached=cached)
    print(f"cache {str(cached):5s}  answer: {text!r}   positions processed: {work}")

# %%
# PICTURE: which positions are computed in each of the three steps.
draw_cache(len(encode(prompt)))

# %% [markdown]
# The answers are the same. The cache processes 11 positions and not 30. The gap grows with longer texts.
#
# **Say first:** how do you ask for a different text each time, in a way that repeats?

# %%
# CORE: three sampled documents that start with "eva".
g = torch.Generator().manual_seed(4)
for _ in range(3):
    text = generate(model, "eva", max_new=14, temperature=0.8, top_p=0.95, gen=g)[0]
    print("sampled:", text)

# %% [markdown]
# In these three samples, the answer repeats the fact that the model made up a moment before.
#
# ### Can it really read?
#
# We test facts that the model must take from the prompt. First we look at the training documents.
#
# `pair_counts` stands with the drawing tools. It gives a table with one row for each name and one column for each city or drink. Each number says in how many documents the two stand together.
#
# Before you run it: did each name appear with each city in training?

# %%
# CORE: count how often each pair of name and thing was stated in training.
lives = pair_counts(docs[:cut], "lives", cities)
likes = pair_counts(docs[:cut], "likes", drinks)
print("fewest documents for one name and city :", lives.min())
print("fewest documents for one name and drink:", likes.min())

# %%
# PICTURE: the same counts for every pair.
draw_pairs(docs[:cut])

# %% [markdown]
# Yes, every box is at least 1. So memory cannot tell the model which city belongs to a name. Only the prompt can.
#
# **Say first:** how do you cut a document after its question, and check the answer?

# %%
# CORE: ask with the fact in front, and check the answer on 60 new facts.
test_facts = random_facts(60)

def ask_from_fact(model, fact):
    full = document(*fact)
    prompt = full[:full.index("?") + 1]
    return generate(model, prompt)[0]

def accuracy(model, facts):
    return np.mean([fact[2] in ask_from_fact(model, fact).split() for fact in facts])

base_acc = accuracy(model, test_facts)
print(f"answers taken correctly from the prompt: {base_acc:.0%}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `full[:full.index("?") + 1]` | keeps the fact and the question, drops the answer |
# | `fact[2] in ...split()` | true if the right city or drink is in the answer |
# | `np.mean(...)` | the share of correct answers |
#
# A guess among 8 things is right about 1 time in 8. The model is right on all 60 facts here.
#
# Other starting seeds can give a much weaker reader. You will see this soon.
#
# ## One run with a mistake (week 20)
#
# Now we break one line. The new block has no `x +` in front of attention. What attention returns **replaces** `x`.
#
# Before you run it: do you expect an error message? Do you expect the model to fail?

# %%
# CORE: the broken block. Only one line differs from Block.
class BrokenBlock(Block):
    def forward(self, x, cache=None):
        x = self.attn(self.ln1(x), cache)            # the mistake: no "x +"
        return x + self.ff(self.ln2(x))

# %%
# PICTURE: the correct block and the broken one.
draw_blocks(show_broken=True)

# %% [markdown]
# The feed-forward part keeps its `x +`. But it adds to what attention returned, not to the old `x`.
#
# **Say first:** how do you train a second model so that only the mistake differs?

# %%
# CORE: a batch source of its own, so that "gen" is not touched.
def own_batches(seed):
    source = torch.Generator().manual_seed(seed)

    def loss(m):
        pick = torch.randint(0, len(X_train), (32,), generator=source)
        out = m(X_train[pick]).flatten(0, 1)
        return F.cross_entropy(out, Y_train[pick].flatten(), ignore_index=-100)

    return loss

# %%
# CORE: build and train one model with the block of your choice.
def train_small(block_class, seed_weights=1, seed_batches=2):
    state = torch.get_rng_state()                    # remember the random state
    torch.manual_seed(seed_weights)
    small_model = GPT(len(vocab))
    torch.set_rng_state(state)                       # put it back
    for block in small_model.blocks:
        block.__class__ = block_class                # same weights, new forward
    steps_loss = fit(small_model, own_batches(seed_batches), steps=500, peak=6e-3)
    return small_model.eval(), steps_loss

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `torch.manual_seed(seed_weights)` | gives the same starting weights as before |
# | `torch.set_rng_state(state)` | later cells get the same random numbers as before |
# | `block.__class__ = ...` | makes each block use the other `forward` |
# | `fit(...)` | the same 500 steps on the same batches |
#
# Before you run it: which of the two has the lower loss after 50 steps? And at the end?

# %%
# CORE: train the broken model and compare it with the first one.
broken, broken_losses = train_small(BrokenBlock)
pairs = (("with x +", model, losses), ("without x +", broken, broken_losses))
for name, m, ls in pairs:
    print(f"{name:12s} loss near step 50: {np.mean(ls[45:55]):.2f}"
          f"   validation loss: {val_loss(m):.3f}"
          f"   read from prompt: {accuracy(m, test_facts):.0%}")

# %%
# PICTURE: both training curves.
draw_compare(losses, broken_losses)

# %%
# CORE: print the prompts that the broken model answers wrongly.
for fact in test_facts:
    answer = ask_from_fact(broken, fact)
    if fact[2] not in answer.split():
        print(f"{fact[0]} {fact[1]} {fact[2]:8s} broken model answers: {answer!r}")

# %% [markdown]
# Both wrong answers are about `quito`.
#
# There is no error message, and the broken model still learns. Near step 50 it is clearly behind. At the end the gap is small in this run.
#
# The validation loss is 0.330 against 0.311. It answers 97% of the prompts, against 100%.
#
# A test that only asks "does it run?" would pass it.
#
# Why does it survive? Attention can also look at the token's own position. Then a part of the token's own information still passes through.
#
# `own_weight` stands with the drawing tools too. It gives the average attention weight that a token puts on itself, over all blocks and heads.
#
# Before you run it: which model puts more attention weight on the token itself?

# %%
# CORE: the mean attention weight of a token on itself.
print(f"with x +    : {own_weight(model):.2f}")
print(f"without x + : {own_weight(broken):.2f}")

# %% [markdown]
# The broken model looks at itself more. This fits the explanation, but it does not prove it.
#
# **One run is not enough (week 51).** We trained eight pairs with this same code. Each pair has its own seeds, and pair 1 is the one from the cells before this text:
#
# | Pair (seeds) | With `x +` | Without `x +` |
# |---|---|---|
# | 1 (1, 2) | 100% | 97% |
# | 2 (11, 12) | 57% | 67% |
# | 3 (21, 22) | 100% | 38% |
# | 4 (31, 32) | 60% | 12% |
# | 5 (41, 42) | 68% | 90% |
# | 6 (51, 52) | 72% | 17% |
# | 7 (61, 62) | 100% | 43% |
# | 8 (71, 72) | 95% | 53% |
#
# The numbers are the share of prompts that are answered correctly. The correct block wins 6 of 8 pairs, and most gaps are large. Pair 1 alone hides this.
#
# The seeds matter a lot, too. The correct model reaches between 57% and 100%.
#
# To check a row yourself, try `m, _ = train_small(BrokenBlock, 31, 32)`. Then print `accuracy(m, test_facts)`.

# %% [markdown]
# ## 6. A new behavior with LoRA (weeks 29 and 30)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | the trained model and 600 new documents | a model that answers in full sentences | 29, 30 |
#
# We want `ada lives in oslo .` and not only `oslo .`. The old weights stay **frozen**.
#
# Next to some layers we add a small update $\frac{\alpha}{r} B A$ of low rank. $B$ starts at zero, so training starts exactly at the old model.
#
# **Say first:** what is the forward pass of a LoRA layer?

# %%
# CORE: a frozen layer with a small trainable update next to it.
class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(r))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

    def merged(self):
        out = copy.deepcopy(self.base)
        out.weight.data += self.scale * self.B.data @ self.A.data
        return out

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.A`, `self.B` | the two small matrices, of rank 4 |
# | `return self.base(x) + ...` | old output plus the update |
# | `def merged` | adds the update into the old weights |
#
# **Say first:** how do you freeze the model and put LoRA next to three layers?

# %%
# CORE: copy the model, freeze it, and wrap three layers in each block.
torch.manual_seed(5)
tuned = copy.deepcopy(model)
for p in tuned.parameters():
    p.requires_grad_(False)
for block in tuned.blocks:
    block.attn.qkv = LoRALinear(block.attn.qkv)
    block.attn.proj = LoRALinear(block.attn.proj)
    block.ff[2] = LoRALinear(block.ff[2])

# %% [markdown]
# `requires_grad_(False)` freezes a parameter. The new `A` and `B` are trainable.
#
# Before you run it: which share of the 65,712 parameters will be trainable?

# %%
# CORE: count what can still change.
trainable = sum(p.numel() for p in tuned.parameters() if p.requires_grad)
share = trainable / n_params
print(f"trainable: {trainable:,} of {n_params:,} parameters ({share:.1%})")

# %% [markdown]
# Only 6.4% of the model learns.
#
# **Say first:** how do you make the loss count only the answer (week 29)?

# %%
# CORE: 600 documents with sentence answers, scored on the answer only.
sft_docs = [document(*f, style="sentence", with_fact=rng.random() > 0.2)
            for f in random_facts(600)]

def answer_start(text):
    return len(encode(text[:text.index("?") + 1]))

X_sft, Y_sft = rows(sft_docs, score_from=answer_start)
print(sft_docs[0])

# %% [markdown]
# `answer_start` counts the tokens up to the question mark. The targets before that place are -100, so only the answer counts.
#
# Before you run it: the answers are new to the model. Is the first loss small or large?

# %%
# CORE: train only the LoRA matrices.
def sft_loss(m):
    pick = torch.randint(0, len(X_sft), (32,), generator=gen)
    out = m(X_sft[pick]).flatten(0, 1)
    return F.cross_entropy(out, Y_sft[pick].flatten(), ignore_index=-100)

sft = fit(tuned, sft_loss, steps=150, peak=1e-2)
print(f"loss on the answers: {sft[0]:.3f} -> {sft[-1]:.3f}")

# %%
# PICTURE: the share that learns, and its loss.
draw_lora(sft, trainable, n_params)

# %% [markdown]
# The first loss is large: the model did not expect a sentence. It then falls to 0.246.
#
# **Say first:** how do you remove the extra layers after training, with no change in the answers?

# %%
# CORE: fold each update into its weights, then compare before and after.
for block in tuned.blocks:
    block.attn.qkv = block.attn.qkv.merged()
    block.attn.proj = block.attn.proj.merged()
    block.ff[2] = block.ff[2].merged()

print("before:", ask_from_fact(model, ("ada", "lives", "oslo")))
print("after: ", ask_from_fact(tuned, ("ada", "lives", "oslo")))
print(f"still reads the prompt correctly: {accuracy(tuned, test_facts):.0%}")

# %% [markdown]
# A small share of the parameters changed the form of the answer. The skill of reading the fact came from the first training.

# %% [markdown]
# ## 7. Eight-bit weights (week 33)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | weights in 32 bits | weights in 8 bits, with one scale per row | 33 |
#
# Each row of a weight matrix is stored as whole numbers from -127 to 127 and one scale. We turn them back into decimals to compute. That is enough to see what rounding costs.
#
# **Say first:** how do you choose the scale of a row?

# %%
# CORE: round each row to whole numbers from -127 to 127.
def quantize_rows(W):
    scale = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
    return torch.round(W / scale).to(torch.int8), scale

q, scale = quantize_rows(tuned.tok.weight.data)
print("first values of one row:", tuned.tok.weight.data[1, :4].numpy().round(4))
print("as whole numbers       :", q[1, :4].numpy())

# %% [markdown]
# The largest value of a row becomes 127 or -127. `clamp` stops a division by zero.
#
# Before you run it: how far can a rounded value be from the true one, in steps?

# %%
# CORE: round every matrix of a copy, and record the largest error.
small = copy.deepcopy(tuned)
worst = 0.0
for p in small.parameters():
    if p.dim() == 2:                                   # matrices only
        q, scale = quantize_rows(p.data)
        error = (q * scale - p.data).abs() / scale
        worst = max(worst, float(error.max()))
        p.data = q * scale
print(f"largest rounding error: {worst:.3f} of a step")

# %% [markdown]
# Rounding to the nearest whole number is never wrong by more than half a step.
#
# **Say first:** how many bytes does one matrix need in 8 bits?

# %%
# CORE: count the bytes before and after.
bytes_before = bytes_after = 0
for p in small.parameters():
    bytes_before += p.numel() * 4                      # 32 bits are 4 bytes
    if p.dim() == 2:
        bytes_after += p.numel() + p.shape[0] * 4      # 1 byte each, a scale per row
    else:
        bytes_after += p.numel() * 4                   # vectors stay in 32 bits
print(f"size {bytes_before / 1000:.0f} kB -> {bytes_after / 1000:.0f} kB")
before, after = accuracy(tuned, test_facts), accuracy(small, test_facts)
print(f"accuracy {before:.0%} -> {after:.0%}")

# %%
# PICTURE: the two sizes.
draw_sizes(bytes_before, bytes_after)

# %% [markdown]
# The model is much smaller, and the accuracy on these 60 facts did not change.

# %% [markdown]
# ## 8. Retrieval in front (weeks 37 and 38)
#
# | Goes in | Comes out | Week |
# |---|---|---|
# | a question and a list of notes | an answer with its source | 37, 38 |
#
# The model cannot know where Olga lives. In training everybody lived everywhere. So we keep a list of notes, find the fitting note and put it before the question.
#
# First, the notes.

# %%
# CORE: eight notes. These are our own facts.
notes = ["ada lives in tokyo .", "ada likes juice .",
         "ben lives in lima .", "ben likes tea .",
         "olga lives in cairo .", "olga likes soup .",
         "paul lives in rome .", "paul likes milk ."]
for n in notes:
    print(n)

# %% [markdown]
# There are two notes for each of four people.
#
# **Say first:** what does BM25 reward (week 37)?

# %%
# CORE: score every note against a question with BM25.
stem = lambda w: {"live": "lives", "like": "likes"}.get(w, w)
terms = lambda text: [stem(w) for w in text.split() if w not in (".", "?")]

def bm25(query, docs, k1=1.5, b=0.75):
    tokenized = [terms(d) for d in docs]
    avg = np.mean([len(t) for t in tokenized])
    df = Counter(w for t in tokenized for w in set(t))
    scores = []
    for t in tokenized:
        tf, s = Counter(t), 0.0
        for w in terms(query):
            idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    return np.array(scores)

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `stem`, `terms` | make "live" and "lives" the same word |
# | `df = ...` | in how many notes each word occurs |
# | `idf = ...` | a rare word gets more weight |
# | `s += ...` | adds the score of one query word |
#
# Before you run it: which note will score highest for `where does olga live ?`

# %%
# CORE: the scores for one question.
scores = bm25("where does olga live ?", notes)
for note, s in zip(notes, scores):
    print(f"{s:5.2f}  {note}")

# %%
# PICTURE: the same scores as bars. Amber marks the best note.
draw_scores("where does olga live ?", notes, scores)

# %% [markdown]
# `olga lives in cairo .` wins: it holds both `olga` and `lives`.
#
# **Say first:** how do you join the best note and the question?

# %%
# CORE: find the best note, then answer with the note in front.
def assistant(question):
    best = int(bm25(question, notes).argmax())
    return generate(small, notes[best] + " " + question)[0], notes[best]

# %% [markdown]
# Before you run it: what will the model write **without** the note?

# %%
# CORE: four questions, without the notes and with them.
for question in ["where does olga live ?", "what does ben like ?",
                 "what does ada like ?", "where does paul live ?"]:
    without = generate(small, question)[0]
    answer, source = assistant(question)
    print(question)
    print(f"   without notes: {without}")
    print(f"   with notes   : {answer}   source: {source}")

# %% [markdown]
# Without notes it still writes a fluent sentence. For `where does olga live ?` it even talks about eva.
#
# Its training rewarded an answer every time, so it always answers.
#
# For `what does ada like ?` the answer without notes matches the note. That is luck.
#
# With the note in front, all four answers here agree with their source.
#
# **Say first:** how can you change what the assistant knows, without training?

# %%
# CORE: change one note, ask again, then restore it.
notes[4] = "olga lives in paris ."
answer, source = assistant("where does olga live ?")
print("answer:", answer, "  source:", source)
notes[4] = "olga lives in cairo ."

# %% [markdown]
# The answer follows the note. The knowledge changed and no weight did. That is why retrieval exists.
#
# ## What you ran
#
# Text became tokens, and tokens became vectors. Attention moved information between them. The scores became probabilities, one token was chosen, and it went back in.
#
# | Part | What it gave the model |
# |---|---|
# | first training | its skills |
# | LoRA | a new form of answer |
# | 8 bits | a smaller size |
# | the cache | less work |
# | retrieval | facts that you can change |
#
# A large model differs in size, in data and in many finer parts. You have met them: rotary positions, RMSNorm, SwiGLU, mixture-of-experts, preference tuning. The kind of machine is the same, and you can read its code now.
#
# ## Recap
#
# - Which stages could you say before you read them?
# - The others are your review list. The lesson page has a planner for it.
# - Three things to build again with an empty file: attention, a block, the training loop.
#
# Next: the practice notebook. Eight small pieces, from memory.
