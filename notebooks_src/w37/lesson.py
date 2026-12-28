# %% [markdown]
# # Week 37 · Embeddings and semantic search
#
# A help desk has thousands of help articles.
# A customer writes "How do I get my money back?".
# The right article is called "Refunds", and no word is shared.
#
# **Semantic search** finds a text by its meaning, not by its words.
# An **embedding** is a list of numbers that stands for a text.
#
# **What this notebook builds**
#
# 1. One vector for one text.
# 2. A loss that says how wrong the places of the texts are.
# 3. A small encoder, trained on pairs of texts.
# 4. Three ways to measure "near".
# 5. Fast search with clusters.
# 6. Fast search on a graph.
# 7. A second, careful reader for the best candidates.
# 8. Numbers that score a ranking.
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
# | Blue | the request (also called the query) |
# | Violet | a document |
# | Amber | what is compared or looked at |
# | Green | the right document, or a true neighbor |
# | Red | a mistake, or something missed |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Cosine similarity (week 3):** says how much two lists of numbers point the same way.
# - **Probability and logarithm (week 5):** the loss here is the cross-entropy of week 5.
# - **Attention (weeks 17 and 18):** a transformer gives one vector for each token.
# - **Training a model (weeks 6 and 10):** follow the loss downhill, step by step.

# %%
# CORE: load the libraries and fix the random seeds.
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, VIOLET, AMBER, GREEN, RED = "#2747D4", "#6B46C1", "#C77700", "#17694A", "#C62F45"
GRAY, PALE, INK = "#8A92A6", "#D9DCE5", "#1B1F2A"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _arrow(ax, v, color, label, dashed=False, width=2, off=(4, 3)):
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(
        arrowstyle="-|>", color=color, lw=width, ls="--" if dashed else "-",
        shrinkA=0, shrinkB=0))
    ax.annotate(label, v, textcoords="offset points", xytext=off, color=color,
                fontsize=9.5)


def draw_token_arrows(tokens, means, title):
    """tokens: {word: (x, y)}. means: list of (label, (x, y), color)."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for word, v in tokens.items():
        pad = word == "padding"
        off = {"money": (-36, -1), "crashes": (-2, -13),
               "padding": (-6, -13)}.get(word, (4, 3))
        _arrow(ax, v, RED if pad else GRAY, word, dashed=pad, width=1.3, off=off)
    for label, v, color in means:
        off = {"B": (-14, 4)}.get(label, (-30, 6) if v[0] < 0 else (4, -12))
        _arrow(ax, v, color, label, width=3, off=off)
    ax.set_xlim(-2.6, 2.2); ax.set_ylim(-0.6, 2.6); ax.set_aspect("equal")
    ax.set_xlabel("first number"); ax.set_ylabel("second number")
    ax.set_title(title); plt.tight_layout(); plt.show()


def draw_pairs(rows):
    """rows: list of (request, document). Words that both share are in bold."""
    fig, ax = plt.subplots(figsize=(9.5, 0.9 * len(rows) + 0.8))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(len(rows), -0.6)
    ax.text(0.1, -0.3, "request", color=BLUE, fontweight="bold")
    ax.text(5.2, -0.3, "its document", color=VIOLET, fontweight="bold")
    for r, (q, d) in enumerate(rows):
        shared = set(q.split()) & set(d.split())
        for x, text, color in [(0.1, q, BLUE), (5.2, d, VIOLET)]:
            ax.add_patch(plt.Rectangle((x - 0.05, r), 4.8, 0.82, fc=color, alpha=0.1))
            words = [f"[{w}]" if w in shared else w for w in text.split()]
            ax.text(x + 0.05, r + 0.41, " ".join(words), va="center", fontsize=9.5)
    ax.set_title("Each pair belongs together ([word] = in both texts)")
    plt.tight_layout(); plt.show()


def draw_tables(tables, names, titles):
    """One or more square tables. The diagonal (the right pairs) has a green frame."""
    fig, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 3.6))
    for ax, table, title in zip(np.atleast_1d(axes), tables, titles):
        ax.imshow(table, cmap="Purples", vmin=0, vmax=1)
        for i in range(len(table)):
            for j in range(len(table)):
                ax.text(j, i, f"{table[i][j]:.2f}", ha="center", va="center",
                        color="white" if table[i][j] > 0.55 else INK)
            ax.add_patch(plt.Rectangle((i - 0.47, i - 0.47), 0.94, 0.94, fill=False,
                                       ec=GREEN, lw=3))
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        ax.set_xlabel("document", color=VIOLET); ax.set_ylabel("request", color=BLUE)
        ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_loss(losses, guess):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(losses, color=BLUE)
    ax.axhline(guess, color=RED, ls="--", lw=1)
    ax.text(len(losses) * 0.6, guess - 0.35, "pure guessing", color=RED)
    ax.set_xlabel("training step"); ax.set_ylabel("loss")
    ax.set_title("The loss during training"); plt.tight_layout(); plt.show()


def draw_word_pairs(pairs, before, after):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(pairs))
    ax.barh(y - 0.2, before, 0.4, color=PALE, label="before training")
    ax.barh(y + 0.2, after, 0.4, color=AMBER, label="after training")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y); ax.set_yticklabels([f"{a} / {b}" for a, b in pairs])
    ax.invert_yaxis(); ax.set_xlim(-1.1, 1.6); ax.set_xlabel("similarity of two words")
    ax.set_title("Same meaning moves together"); ax.legend(loc="lower right")
    plt.tight_layout(); plt.show()


def draw_own_and_strangers(rows):
    """rows: list of (title, request vectors, document vectors, right positions)."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 2.3 * len(rows)), sharex=True)
    bins = np.linspace(-1, 1.001, 61)
    for ax, (title, Q_, D_, right) in zip(np.atleast_1d(axes), rows):
        S = Q_ @ D_.T
        own = S[np.arange(len(Q_)), right]
        other = S.copy(); other[np.arange(len(Q_)), right] = np.nan
        other = other[~np.isnan(other)]
        for values, color, label in [(other, VIOLET, "strangers"),
                                     (own, GREEN, "own document")]:
            ax.hist(values, bins, weights=np.full(len(values), 1 / len(values)),
                    color=color, alpha=0.65, label=label)
        ax.set_title(title); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    np.atleast_1d(axes)[0].legend(loc="upper left")
    np.atleast_1d(axes)[-1].set_xlabel("similarity of a request and a document")
    plt.tight_layout(); plt.show()


def draw_measures(q, pairs):
    """pairs: list of (title, A, B)."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 3.8))
    for ax, (title, A, B) in zip(np.atleast_1d(axes), pairs):
        _arrow(ax, q, BLUE, "query", width=3)
        _arrow(ax, A, GREEN, "A")
        _arrow(ax, B, VIOLET, "B")
        ax.set_xlim(-0.1, 1.5); ax.set_ylim(-0.1, 1.8); ax.set_aspect("equal")
        ax.set_title(title)
    plt.tight_layout(); plt.show()


def flat_view(X):
    """Two directions that show the most spread (only for drawing)."""
    mean = X.mean(0)
    _, _, axes_ = np.linalg.svd(X[:2000] - mean, full_matrices=False)
    return (X - mean) @ axes_[:2].T


def draw_collection(X, q, title, groups=None):
    P = flat_view(np.vstack([X, q]))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter(*P[:len(X)].T, s=2, alpha=0.45, c=VIOLET if groups is None else groups,
               cmap=None if groups is None else "tab20")
    ax.scatter(*P[len(X):].T, s=90, color=BLUE, marker="*", edgecolor="white",
               label="a few queries")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    ax.legend(loc="upper right"); plt.tight_layout(); plt.show()


def draw_tradeoff(labels, work, recalls, title):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(np.array(work) * 100, recalls, "o-", color=AMBER)
    for p, x, y in zip(labels, work, recalls):
        ax.annotate(p, (x * 100, y), textcoords="offset points", xytext=(5, -12),
                    fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("percent of the collection compared")
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100)
             if min(work) * 90 <= t <= max(work) * 110]
    ax.set_xticks(ticks); ax.set_xticklabels(ticks); ax.minorticks_off()
    ax.margins(0.08, 0.14)
    ax.set_ylabel("recall@10 against exact search"); ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_links(X, links, start):
    """The vectors seen from above, with all links of one vector."""
    P = flat_view(X)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.scatter(*P.T, s=3, color=PALE)
    for j in links[start]:
        ax.plot(*P[[start, j]].T, color=AMBER, lw=1)
        ax.scatter(*P[j], s=18, color=VIOLET)
    ax.scatter(*P[start], s=110, color=BLUE, marker="*", zorder=3)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Vector {start} and its {len(links[start])} links")
    plt.tight_layout(); plt.show()


def draw_partners(query_words, documents, similarity):
    """documents: list of (name, words). similarity(a, b) gives one number."""
    fig, axes = plt.subplots(1, len(documents), figsize=(4.6 * len(documents), 3.8))
    for ax, (name, words) in zip(np.atleast_1d(axes), documents):
        S = np.array([[similarity(a, b) for b in words] for a in query_words])
        ax.imshow(S, cmap="Purples", vmin=0, vmax=1)
        best = S.argmax(1)
        for i, j in enumerate(best):
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False,
                                       ec=AMBER, lw=3))
        ax.plot(best, np.arange(len(best)), color=AMBER, lw=1.5, ls=":")
        ax.set_xticks(range(len(words))); ax.set_xticklabels(words, color=VIOLET)
        ax.set_yticks(range(len(query_words)))
        ax.set_yticklabels(query_words, color=BLUE)
        ax.set_title(name)
    plt.tight_layout(); plt.show()


def draw_ranking(rows):
    """rows: list of (label, grades from place 1 on)."""
    fig, ax = plt.subplots(figsize=(8.5, 0.9 * len(rows) + 1.1))
    for r, (label, grades) in enumerate(rows):
        for place, g in enumerate(grades):
            ax.add_patch(plt.Rectangle((place, r), 0.92, 0.8,
                                       fc=GREEN if g else PALE,
                                       alpha={0: 0.5, 1: 0.35, 2: 0.85}[g]))
            ax.text(place + 0.46, r + 0.4, f"grade {g}" if g else "0",
                    ha="center", va="center", color="white" if g == 2 else INK,
                    fontsize=9)
        ax.text(-0.15, r + 0.4, label, ha="right", va="center")
    ax.axvline(3.96, color=INK, lw=2)
    ax.set_xlim(0, 8); ax.set_ylim(len(rows), -0.1); ax.set_yticks([])
    ax.set_xticks(np.arange(8) + 0.46); ax.set_xticklabels(range(1, 9))
    ax.set_xlabel("place in the list (the line marks k = 4)")
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.set_title("Green: a relevant document"); plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One vector for one text
#
# **Why now:** search needs one vector for each text. A transformer gives one vector for each token.
#
# Here are three short texts. Each token has a made-up vector of two numbers.
# The **padding** token fills short texts, so that all texts in a batch have one length.

# %%
# CORE: the token vectors. This cell is only data.
TOKENS = {"refund": (1.0, 2.2), "please": (1.4, 0.6), "money": (0.8, 2.0),
          "back": (1.2, 1.0), "app": (-1.6, 1.0), "crashes": (-2.0, 0.6),
          "padding": (-1.0, -0.2)}
TEXTS = {"A": "refund please", "B": "money back", "C": "app crashes"}

# %%
# PICTURE: seven token vectors. The dashed red one is padding.
draw_token_arrows(TOKENS, [], "One arrow for each token")

# %% [markdown]
# The simplest way to get one vector is the **mean** of the token vectors.
# Making one vector from many is called **pooling**.
#
# **Predict.** Which text is closer to A: B or C?

# %%
# CORE: the mean of each text, then the cosine similarity to text A.
def mean_of(words):
    return np.mean([TOKENS[w] for w in words], axis=0)

def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

means = {name: mean_of(text.split()) for name, text in TEXTS.items()}
for name, v in means.items():
    near_a = cosine(means["A"], v)
    print(name, TEXTS[name].ljust(14), v.round(2), f"cosine with A: {near_a:.2f}")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.mean(..., axis=0)` | Adds the vectors and divides by their number. |
# | `a @ b` | The dot product. |
# | `/ (length of a * length of b)` | Leaves only the direction. |
#
# A is close to B (0.99) and far from C (−0.29), although A and B share no word.

# %% [markdown]
# **Predict.** The batch has texts of 6 tokens, so A gets 4 padding places.
# A program adds all 6 vectors and divides by 6. What happens to the arrow of A?

# %%
# CORE: the mistake: the padding places are counted.
padded = mean_of(TEXTS["A"].split() + ["padding"] * 4)
print("A with padding counted:", padded.round(2))
print(f"cosine with B: {cosine(padded, means['B']):.2f}")
print(f"cosine with C: {cosine(padded, means['C']):.2f}")

# %% [markdown]
# **What went wrong:** four padding vectors pulled the mean away. A refund question now matches the crash page.
# The repair is the line with `mean_of(TEXTS["A"].split())`, which leaves the padding out.

# %%
# PICTURE: the three means, and A with the padding counted.
draw_token_arrows(TOKENS, [("A", means["A"], GREEN), ("B", means["B"], VIOLET),
                           ("C", means["C"], VIOLET), ("A, padded", padded, RED)],
                  "One arrow for each text")

# %% [markdown]
# Real code does this for a whole batch. A **mask** marks the real tokens with 1 and padding with 0.
# There are three usual choices: the mean, a special first token, and the last token.

# %%
# CORE: three ways of pooling, for a batch of texts.
def pool(H, real, how):
    """H: (batch, tokens, d). real: (batch, tokens), 1 is a token, 0 is padding."""
    if how == "mean":
        return (H * real[..., None]).sum(1) / real.sum(1, keepdim=True)
    if how == "first":                       # a special token at the front, as in BERT
        return H[:, 0]
    if how == "last":                        # natural for left-to-right models
        return H[torch.arange(len(H)), real.sum(1).long() - 1]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `H * real[..., None]` | Sets every padding vector to zero. |
# | `/ real.sum(1, ...)` | Divides by the number of real tokens only. |
# | `H[:, 0]` | Takes the vector of the first token. |
# | `real.sum(1).long() - 1` | The position of the last real token. |

# %%
# CORE: try it on three tokens. The third one is padding.
H = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [9.0, 9.0]]])
real = torch.tensor([[1.0, 1.0, 0.0]])
for how in ["mean", "first", "last"]:
    print(f"{how:>5}: {pool(H, real, how)[0].tolist()}")
print("mean without the mask (a common bug):", H.mean(1)[0].round(decimals=2).tolist())

# %% [markdown]
# In a transformer the token vectors have already shared information through attention.
# Our encoder is much simpler: a table of word vectors, their mean and one linear layer.
#
# **Keep this.** Pooling makes one vector from many. Leave the padding out.
#
# ## 2. Which document is mine?
#
# **Why now:** the mean is a start, but nobody taught the model where texts belong.
#
# We need texts that belong together. Our small world has requests and documents.
# A meaning is four choices: an action, an object, a start city and an end city.
# Each action and object has three wordings, so a pair may share no action or object word.

# %%
# CORE: the words of our small world. This cell is only data.
ACTIONS = [["send", "ship", "post"], ["cancel", "stop", "abort"],
           ["track", "trace", "locate"], ["insure", "cover", "protect"],
           ["delay", "postpone", "hold"]]
OBJECTS = [["parcel", "package", "box"], ["letter", "envelope", "note"],
           ["bike", "bicycle", "cycle"], ["piano", "keyboard", "instrument"],
           ["sofa", "couch", "settee"], ["wine", "bottles", "crate"]]
CITIES = ["paris", "rome", "oslo", "cairo", "lima", "delhi", "tokyo", "quito"]

# %%
# CORE: all meanings, shuffled. 1,200 for training, the rest for testing.
meanings = [(a, o, x, y) for a in range(5) for o in range(6)
            for x in range(8) for y in range(8) if x != y]
rng = np.random.default_rng(0)
rng.shuffle(meanings)
meanings = [tuple(int(v) for v in m) for m in meanings]
train_meanings, test_meanings = meanings[:1200], meanings[1200:]
print(len(meanings), "meanings,", len(test_meanings), "of them kept for testing")

# %%
# CORE: one request and one document for a meaning, each with a random wording.
def word_request(m, rng):
    a, o, x, y = m
    return (f"how can i {rng.choice(ACTIONS[a])} my {rng.choice(OBJECTS[o])} "
            f"from {CITIES[x]} to {CITIES[y]}")

def word_document(m, rng):
    a, o, x, y = m
    return (f"guide : {rng.choice(ACTIONS[a])} one {rng.choice(OBJECTS[o])} "
            f"going from {CITIES[x]} to {CITIES[y]}")

examples = [(word_request(m, rng), word_document(m, rng)) for m in test_meanings[:3]]

# %%
# PICTURE: three pairs from the test set, before we use them.
draw_pairs(examples)

# %% [markdown]
# Two things to notice. A search by shared words is misled by the synonyms.
# And there is a trap: "from rome to oslo" and "from oslo to rome" use the same words.
# We come back to it in section 7.
#
# ### The encoder
#
# The model reads words as numbers. Number 0 is kept for padding.

# %%
# CORE: the vocabulary, and texts as padded rows of word numbers.
vocab = sorted({w for a in ACTIONS + OBJECTS for w in a} | set(CITIES)
               | set("how can i my from to guide : one going".split()))
word_id = {w: i + 1 for i, w in enumerate(vocab)}             # 0 is padding

def to_ids(texts):
    rows = [[word_id[w] for w in t.split()] for t in texts]
    n = max(map(len, rows))
    return torch.tensor([r + [0] * (n - len(r)) for r in rows])

print(to_ids(["send my box", "send one box going"]))

# %% [markdown]
# The shorter text got one 0 at its end.

# %%
# CORE: the encoder: word vectors, their mean, one linear layer, length 1.
class Encoder(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.words = nn.Embedding(len(vocab) + 1, d)
        self.out = nn.Linear(d, d)

    def forward(self, ids):
        pooled = pool(self.words(ids), (ids > 0).float(), "mean")
        return F.normalize(self.out(pooled), dim=-1)          # length 1

torch.manual_seed(0)
encoder = Encoder()
print("one text ->", tuple(encoder(to_ids(["how can i send my parcel"])).shape))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `nn.Embedding(...)` | A table with one vector of 32 numbers for each word. |
# | `nn.Linear(d, d)` | One layer of weights that can turn and stretch the mean. |
# | `(ids > 0).float()` | The mask: 1 for words, 0 for padding. |
# | `pool(..., "mean")` | One vector for each text. |
# | `F.normalize(...)` | Gives every vector the length 1. |
#
# ### A score for wrong places
#
# A pair that belongs together is a **positive** pair.
# The other documents of the batch are its **negatives**.
#
# Here are the similarities of three requests and three documents. The numbers are made up.

# %%
# CORE: three requests, three documents. This cell is only data.
NAMES = ["refund", "parcel", "password"]
S = np.array([[0.8, 0.6, 0.1],
              [0.5, 0.9, 0.2],
              [0.1, 0.3, 0.7]])

# %%
# PICTURE: the table. The pairs that belong together stand on the diagonal.
draw_tables([S], NAMES, ["Similarity (made up)"])

# %% [markdown]
# For each row we ask: which document is mine?
# We divide by a **temperature** τ, and then the softmax turns the row into shares.
#
# **Predict.** Row 1 is 0.8, 0.6, 0.1 and τ = 0.2. Which share does the refund document get?

# %%
# CORE: row 1 by hand: divide by tau, exponentials, shares, loss.
tau = 0.2
scores = S[0] / tau
exps = np.exp(scores)
shares = exps / exps.sum()
print("divided by tau:", scores.round(1))
print("exponentials  :", exps.round(1))
print("shares        :", shares.round(2))
print(f"loss of row 1 : -ln({shares[0]:.2f}) = {-math.log(shares[0]):.2f}")

# %% [markdown]
# The loss is small when the share of the right document is large.

# %%
# CORE: all three rows, and their mean.
P = np.exp(S / tau) / np.exp(S / tau).sum(1, keepdims=True)
losses_by_row = -np.log(np.diag(P))
print("loss of each row:", losses_by_row.round(2))
print(f"mean loss: {losses_by_row.mean():.2f}")
print(f"if all texts get one vector: ln 3 = {math.log(3):.2f}")

# %% [markdown]
# If all texts get the same vector, every document gets one third. The loss is then ln 3 = 1.10.

# %%
# PICTURE: similarities and shares side by side.
draw_tables([S, P], NAMES, ["Similarity", "Shares (each row adds to 1)"])

# %% [markdown]
# The same recipe for a batch of $N$ pairs is the **InfoNCE** loss.
# Request $i$ has the vector $q_i$, and its document has the vector $d_i$.
#
# $$L = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(q_i \cdot d_i / \tau)}{\sum_{j=1}^{N} \exp(q_i \cdot d_j / \tau)}$$
#
# This is the cross-entropy of week 5, with the diagonal as the right answers.

# %%
# CORE: the loss in three lines.
def info_nce(q, d, temperature):
    sims = q @ d.T / temperature                              # (N, N)
    right = torch.arange(len(q))                              # request i has document i
    return (F.cross_entropy(sims, right) + F.cross_entropy(sims.T, right)) / 2

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `q @ d.T / temperature` | The table of all similarities, divided by τ. |
# | `torch.arange(len(q))` | The right column of row 0 is 0, of row 1 is 1, and so on. |
# | `cross_entropy(sims, right)` | The mean loss of the rows: which document is mine? |
# | `cross_entropy(sims.T, right)` | The mean loss of the columns: which request is mine? |
#
# The code reads the table in both directions. On the board we read only the rows.
#
# **Keep this.** The loss asks each request: which document of this batch is yours?
#
# ## 3. Training
#
# **Why now:** we have a score for wrong places. Now we follow it downhill.
#
# Each step takes 64 pairs, so each request has 63 negatives.

# %%
# CORE: a batch of matching pairs.
def batch_of_pairs(meanings, size, rng):
    chosen = [meanings[i] for i in rng.choice(len(meanings), size, replace=False)]
    return (to_ids([word_request(m, rng) for m in chosen]),
            to_ids([word_document(m, rng) for m in chosen]))

# %% [markdown]
# `rng.choice(..., replace=False)` picks different meanings. Row i of each part belongs together.

# %%
# CORE: the training loop. The loss function is one of its inputs.
def train(model, loss_function, rng):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    history = []
    for step in range(401):
        q_ids, d_ids = batch_of_pairs(train_meanings, 64, rng)
        loss = loss_function(model(q_ids), model(d_ids), temperature=0.1)
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
    return history

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `batch_of_pairs(..., 64, rng)` | Takes 64 new pairs. |
# | `loss_function(...)` | Scores the places of the 64 pairs, with τ = 0.1. |
# | `loss.backward(); opt.step()` | Moves every weight a little downhill. |
# | `history.append(...)` | Remembers the loss of each step. |

# %%
# CORE: remember what each word adds to a text vector, before training.
def word_vectors(model):
    """Each word's embedding after the linear layer, at length 1."""
    with torch.no_grad():
        return F.normalize(model.words.weight @ model.out.weight.T, dim=-1)

before = word_vectors(encoder)

# %% [markdown]
# **Predict.** Guessing among 64 documents gives a loss of ln 64. Where does the loss end?

# %%
# CORE: train the encoder.
print("guessing among 64 documents: loss ln(64) =", round(math.log(64), 3))
history = train(encoder, info_nce, np.random.default_rng(1))
for step in range(0, 401, 100):
    print(f"step {step:3d}   loss {history[step]:.3f}")

# %% [markdown]
# Most of the fall happens in the first 100 steps.

# %%
# PICTURE: the loss at every step.
draw_loss(history, math.log(64))

# %% [markdown]
# Nobody told the model that "parcel" and "package" mean the same.
# It only saw which texts belong together.

# %%
# CORE: the similarity of two words, before and after training.
def word_similarity(a, b, table):
    return (table[word_id[a]] @ table[word_id[b]]).item()

after = word_vectors(encoder)
PAIRS = [("parcel", "package"), ("sofa", "couch"), ("cancel", "abort"),
         ("parcel", "sofa"), ("cancel", "track")]
for a, b in PAIRS:
    print(f"{a:>7} / {b:<8} before {word_similarity(a, b, before):+.2f}"
          f"   after {word_similarity(a, b, after):+.2f}")

# %%
# PICTURE: the same numbers as bars.
draw_word_pairs(PAIRS, [word_similarity(a, b, before) for a, b in PAIRS],
                [word_similarity(a, b, after) for a, b in PAIRS])

# %% [markdown]
# Synonyms moved together, to 0.99 and more. Words with different meanings stayed apart.
#
# ### A test that the model has never seen
#
# The **corpus** holds one document for every meaning, also the 480 kept for testing.
# We send 300 new requests about test meanings.

# %%
# CORE: the corpus, the queries, and the right document for each query.
rng = np.random.default_rng(3)
corpus = [word_document(m, rng) for m in meanings]
query_ids = rng.choice(len(test_meanings), 300, replace=False)
queries = [word_request(test_meanings[i], rng) for i in query_ids]
answers = np.array([1200 + i for i in query_ids])     # place of the right one in corpus
print(len(corpus), "documents,", len(queries), "queries")
print("query 0       :", queries[0])
print("its document  :", corpus[answers[0]])

# %%
# CORE: vectors for everything, from the trained and from an untrained encoder.
with torch.no_grad():
    D, Q = encoder(to_ids(corpus)).numpy(), encoder(to_ids(queries)).numpy()
    torch.manual_seed(0)
    fresh = Encoder()
    D0, Q0 = fresh(to_ids(corpus)).numpy(), fresh(to_ids(queries)).numpy()
print("documents:", D.shape, "  queries:", Q.shape)

# %% [markdown]
# Each text is now 32 numbers.
#
# **Exact search** compares the query with every document and keeps the best ones.

# %%
# CORE: exact search, and the share of queries that find their document.
def exact_search(q, D, k):
    scores = D @ q
    top = np.argpartition(-scores, k - 1)[:k]                 # the k best, unsorted
    return top[np.argsort(-scores[top])]

def found(Q, D, k=1):
    return np.mean([a in exact_search(q, D, 20)[:k] for q, a in zip(Q, answers)])

print(f"first place is right, untrained: {found(Q0, D0):.2f}")
print(f"first place is right, trained  : {found(Q, D):.2f}")
print(f"right one in the best 5        : {found(Q, D, 5):.2f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `D @ q` | One dot product for each document. |
# | `np.argpartition(...)` | Finds the k largest without sorting all. |
# | `np.argsort(...)` | Sorts only those k. |
# | `found(Q, D, k)` | The share of queries with the right document in the best k (k up to 20). |
#
# The right document is almost always in the best 5. It is first in only about half of the cases.
# Remember this until section 7.
#
# ### A run with a mistake: only pull
#
# **Predict.** We remove the negatives. The loss only asks each pair to be close.
# How similar will a request and a stranger's document be?

# %%
# CORE: the mistake: a loss that pulls pairs together and pushes nothing away.
def pull_only(q, d, temperature):
    return (1 - (q * d).sum(1)).mean()        # 1 minus the similarity of each pair

torch.manual_seed(0)                          # same start as before
lazy = Encoder()
lazy_history = train(lazy, pull_only, np.random.default_rng(1))     # same batches
print(f"loss at the end: {lazy_history[-1]:.4f}")

# %% [markdown]
# The loss is almost 0, so every pair is close. Now look at the strangers.

# %%
# CORE: compare the two encoders.
with torch.no_grad():
    D_lazy, Q_lazy = lazy(to_ids(corpus)).numpy(), lazy(to_ids(queries)).numpy()

def strangers(Q, D):
    S = Q @ D.T
    return (S.sum() - S[np.arange(len(Q)), answers].sum()) / (S.size - len(Q))

for name, q, d in [("with negatives", Q, D), ("only pull", Q_lazy, D_lazy)]:
    print(f"{name:<15} first place right: {found(q, d):.2f}"
          f"   mean similarity of strangers: {strangers(q, d):+.3f}")

# %%
# PICTURE: own documents (green) and strangers (violet), for both encoders.
draw_own_and_strangers([("With negatives", Q, D, answers),
                        ("Only pull: both piles at 1", Q_lazy, D_lazy, answers)])

# %% [markdown]
# Both piles of the second picture stand at 1.
# Strangers are now almost as similar as a request and its own document.
# Yet the order still survives, in the tiny differences that are left.
#
# Real systems often store vectors with fewer digits, to save memory.
#
# **Predict.** We keep 3 decimals of each number, then only 2. Which encoder can still search?

# %%
# CORE: search again, with fewer digits in every vector.
for digits in [3, 2]:
    a = found(Q.round(digits), D.round(digits))
    b = found(Q_lazy.round(digits), D_lazy.round(digits))
    print(f"{digits} decimals: with negatives {a:.2f}    only pull {b:.2f}")

# %% [markdown]
# **What went wrong:** nothing pushes, so all texts crowd into one small region.
# The differences between documents hide in the later decimals. A little rounding destroys them.

# %%
# CORE: the repair: the loss with negatives, from the same start.
torch.manual_seed(0)
repaired = Encoder()
train(repaired, info_nce, np.random.default_rng(1))
with torch.no_grad():
    D_fix, Q_fix = repaired(to_ids(corpus)).numpy(), repaired(to_ids(queries)).numpy()
print(f"repaired: strangers {strangers(Q_fix, D_fix):+.3f}   "
      f"first place right with 2 decimals {found(Q_fix.round(2), D_fix.round(2)):.2f}")

# %% [markdown]
# With the negatives back, the texts spread out again, and rounding does no harm.
#
# **Keep this.** Pull the pairs together and push the others apart. With one force alone, search fails.
#
# ## 4. Three measures of "near"
#
# **Why now:** the places are good. How do we measure which document is near?
#
# The query below has length 1. Document A points 10° away from it, document B 40° away.

# %%
# CORE: a query and two documents, given by angle and length.
def arrow(length, angle):
    return length * np.array([math.cos(angle), math.sin(angle)])

q = arrow(1, 0.62)
A, B = arrow(0.9, 0.62 - math.radians(10)), arrow(0.9, 0.62 + math.radians(40))
long_B = arrow(1.7, 0.62 + math.radians(40))

# %%
# PICTURE: the same directions. On the right, B is longer.
draw_measures(q, [("Both 0.9 long", A, B), ("B is 1.7 long", A, long_B)])

# %% [markdown]
# **Predict.** B grows from 0.9 to 1.7. Which of the three measures now prefers B?

# %%
# CORE: dot product, cosine and distance for both cases.
def three(q, x):
    return (f"dot {q @ x:.2f}   cosine {cosine(q, x):.2f}   "
            f"distance {np.linalg.norm(q - x):.2f}")

for name, x in [("A", A), ("B, 0.9 long", B), ("B, 1.7 long", long_B)]:
    print(f"{name:<12} {three(q, x)}")

# %% [markdown]
# The dot product and the cosine want a large value. The distance wants a small value.
# Only the dot product changes its mind, because a long vector wins it.
#
# Now the same with six random vectors of 8 numbers, with very different lengths.

# %%
# CORE: rank six vectors with each measure, before and after normalizing.
rng_np = np.random.default_rng(6)
query = rng_np.normal(size=8)
items = rng_np.normal(size=(6, 8)) * rng_np.uniform(0.3, 3, (6, 1))

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def rank(scores):
    return np.argsort(-scores).tolist()

print("lengths of the six vectors:", np.linalg.norm(items, axis=1).round(1))

# %% [markdown]
# `unit` divides a vector by its length. `rank` lists the vector numbers, best first.

# %%
# CORE: the order by each measure.
for name, x, y in [("raw vectors", items, query),
                   ("length 1", unit(items), unit(query))]:
    print(f"{name:<12} dot      {rank(x @ y)}")
    print(f"{'':<12} cosine   {rank(unit(x) @ unit(y))}")
    print(f"{'':<12} distance {rank(-np.linalg.norm(x - y, axis=1))}")

# %% [markdown]
# With raw vectors the three orders differ. At length 1 they are the same, because
#
# $$\lVert a - b \rVert^2 = 2 - 2\,(a \cdot b)$$
#
# Use the measure that the encoder was trained with. Normalize once, then use the dot product.
#
# **Keep this.** At length 1 all three measures give the same order.
#
# ## 5. Search fast with clusters
#
# **Why now:** exact search compares the query with every document. That grows with the collection.

# %%
# CORE: the bill of one exact search in a large collection.
vectors, numbers = 100_000_000, 1_000
print(f"{vectors:,} vectors x {numbers:,} numbers")
print(f"= {vectors * numbers:,} multiplications for one query")

# %% [markdown]
# Here is exact search on our own corpus. It makes 1,680 comparisons.

# %%
# CORE: the three best documents for query 0.
print("query:", queries[0])
for i in exact_search(Q[0], D, 3):
    mark = "   <- the right one" if i == answers[0] else ""
    print(f"   {D[i] @ Q[0]:.3f}  {corpus[i]}{mark}")

# %% [markdown]
# Look at the second document. It has the cities the other way round, and it scores almost as high.
#
# For the next two sections we need a larger collection. We make 20,000 random vectors of 32 numbers.
# They have a loose cluster structure, as real embeddings do.

# %%
# CORE: 20,000 vectors and 200 queries around 300 hidden centers.
rng = np.random.default_rng(4)
centers = rng.normal(size=(300, 32))
V = unit(centers[rng.integers(0, 300, 20000)]
         + 1.0 * rng.normal(size=(20000, 32))).astype(np.float32)
test_q = unit(centers[rng.integers(0, 300, 200)]
              + 1.0 * rng.normal(size=(200, 32))).astype(np.float32)
print("collection:", V.shape, "  queries:", test_q.shape)

# %%
# PICTURE: the collection, seen from its two widest directions.
draw_collection(V, test_q[:5], "20,000 vectors (a flat view of 32 dimensions)")

# %% [markdown]
# A flat view shows only 2 of the 32 directions, so much of the structure is hidden.
#
# **Clustering** puts near vectors into one group. The method is **k-means**:
#
# 1. Pick k vectors as the first centers.
# 2. Give each vector to its nearest center.
# 3. Move each center to the middle of its members.
# 4. Repeat steps 2 and 3.

# %%
# CORE: k-means.
def kmeans(X, k, rounds, rng):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(rounds):
        nearest = (X @ C.T).argmax(1)                 # closest center of each vector
        for j in range(k):
            members = X[nearest == j]
            if len(members):
                C[j] = members.mean(0)                # move the center to the middle
        C = unit(C)
    return C, (X @ C.T).argmax(1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `rng.choice(len(X), k, ...)` | Starts with k vectors of the data as centers. |
# | `(X @ C.T).argmax(1)` | For each vector, the number of its closest center. |
# | `members.mean(0)` | The middle of one group. |
# | `C = unit(C)` | Keeps the centers at length 1. |

# %%
# CORE: run it with 128 clusters and keep the members of each.
C, cluster_of = kmeans(V, 128, 10, rng)
lists = [np.flatnonzero(cluster_of == j) for j in range(128)]   # cluster -> members
print("clusters:", len(lists), "  sizes from", min(map(len, lists)),
      "to", max(map(len, lists)))

# %% [markdown]
# `lists[j]` holds the row numbers of the vectors in cluster j.
# This list of members for each cluster is called an **inverted file**.

# %%
# PICTURE: the same view, one color for each cluster (colors repeat).
draw_collection(V, test_q[:5], "128 clusters", groups=cluster_of % 20)

# %% [markdown]
# In this flat view the colors overlap. In 32 dimensions the groups are better separated.
#
# To search, we open only the clusters with the centers closest to the query.
# The number of opened clusters is the **probe count**.
#
# **Predict.** We open 8 of 128 clusters. How many of the 10 true neighbors will we find?

# %%
# CORE: search only in the opened clusters.
def clustered_search(q, k, probes):
    opened = np.argsort(-(C @ q))[:probes]
    candidates = np.concatenate([lists[j] for j in opened])
    order = np.argsort(-(V[candidates] @ q))[:k]
    return candidates[order], len(candidates) + len(C)        # results, comparisons

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `np.argsort(-(C @ q))[:probes]` | Compares with the 128 centers and keeps the nearest. |
# | `np.concatenate(...)` | Collects the members of the opened clusters. |
# | `V[candidates] @ q` | Compares only these members. |
# | `len(candidates) + len(C)` | All comparisons, the centers included. |

# %%
# CORE: how many true neighbors are found, and for how much work?
truth = [set(exact_search(q, V, 10)) for q in test_q]
probe_counts, recalls, work = [1, 2, 4, 8, 16, 32, 64, 128], [], []
for p in probe_counts:
    results = [clustered_search(q, 10, p) for q in test_q]
    recalls.append(np.mean([len(t & set(f)) / 10 for t, (f, _) in zip(truth, results)]))
    work.append(np.mean([n for _, n in results]) / len(V))
    print(f"probes {p:3d}   recall@10 {recalls[-1]:.3f}   "
          f"vectors compared {work[-1]:6.1%}")

# %% [markdown]
# **Recall@10** here is the share of the 10 exact results that the fast search also returns.
# With 8 probes we find 85 percent and compare 7 percent.

# %%
# PICTURE: the trade between work and found neighbors.
draw_tradeoff(probe_counts, work, recalls, "Clustered search (labels: probe count)")

# %% [markdown]
# The misses are neighbors across the border of a cluster that stayed closed.
# Opening all 128 clusters is exact search again, plus the centers. So it shows 100.6 percent.
#
# This recall compares the fast search with the exact one. It says nothing about the encoder.
#
# **Keep this.** Open the nearest clusters and compare only there. A neighbor across the border can be missed.
#
# ## 6. Walk on a graph
#
# **Why now:** clusters are one way to skip most of the work. A graph is a second way.
#
# Connect every vector to some near neighbors. To search, stand on one vector.
# Look at its neighbors, and step to the one closest to the query.

# %%
# CORE: 4,000 vectors, each linked to its 12 nearest neighbors.
G = V[:4000]
sims = G @ G.T
np.fill_diagonal(sims, -1)                              # nobody is its own neighbor
near = np.argpartition(-sims, 12, axis=1)[:, :12]
print("nearest neighbors:", near.shape)

# %% [markdown]
# Each of the 4,000 rows holds 12 row numbers.
# We add 4 random long links to each vector, and we make all links go both ways.

# %%
# CORE: add long links, then make every link go both ways.
rng = np.random.default_rng(5)
links = [set(row) | set(rng.integers(0, 4000, 4)) for row in near]
for i in range(4000):
    for j in list(links[i]):
        links[j].add(i)
print(f"links of one vector: {np.mean([len(x) for x in links]):.1f} on average")

# %%
# PICTURE: the links of vector 0, in the same kind of flat view.
draw_links(G, links, 0)

# %% [markdown]
# A walk that remembers only one vector can get stuck.
# So we keep a list of the best candidates, with `keep` places.
#
# **Predict.** A longer list finds more neighbors. What is the price?

# %%
# CORE: best-first search on the graph.
def graph_search(q, k, keep, start=0):
    seen, best = {start}, [(float(G[start] @ q), start)]
    expanded = set()
    while True:
        todo = [(s, i) for s, i in best if i not in expanded]
        if not todo:
            return [i for _, i in best[:k]], len(seen)
        _, i = max(todo)                       # the best one not yet looked at
        expanded.add(i)
        new = [j for j in links[i] if j not in seen]
        seen.update(new)
        scored = [(float(s), j) for s, j in zip(G[new] @ q, new)]
        best = sorted(best + scored, reverse=True)[:keep]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `seen` | All vectors that were compared with the query. |
# | `best` | The `keep` best of them, each with its score. |
# | `todo` | Those in `best` whose links we did not follow yet. |
# | `if not todo` | Nothing left to follow, so the walk stops. |
# | `new = [...]` | The neighbors that we see for the first time. |
# | `best = sorted(...)[:keep]` | Adds them and cuts the list to `keep`. |

# %%
# CORE: try four lengths of the list.
truth_g = [set(exact_search(q, G, 10)) for q in test_q[:100]]
keeps, recalls_g, work_g = [10, 20, 50, 100], [], []
for keep in keeps:
    out = [graph_search(q, 10, keep) for q in test_q[:100]]
    recalls_g.append(np.mean([len(t & set(f)) / 10 for t, (f, _) in zip(truth_g, out)]))
    work_g.append(np.mean([n for _, n in out]) / 4000)
    print(f"keep {keep:3d}   recall@10 {recalls_g[-1]:.3f}   "
          f"vectors compared {work_g[-1]:.1%}")

# %% [markdown]
# A longer list finds more and compares more.

# %%
# PICTURE: the trade on the graph.
draw_tradeoff(keeps, work_g, recalls_g, "Graph search (labels: length of the list)")

# %% [markdown]
# **HNSW** adds layers. The top layer has few vectors and long links.
# The bottom layer has all vectors. The walk takes long steps on top and short steps below.
# Our random long links play that role in a simpler way.
#
# **Keep this.** Walk from neighbor to neighbor, first with long steps, then with short ones.
#
# ## 7. A second, careful reader
#
# **Why now:** the fast search returns the right document, but often not in first place.
# What does our encoder confuse?

# %%
# CORE: the first query where the wrong document is in first place.
wrong = next(i for i in range(300) if exact_search(Q[i], D, 1)[0] != answers[i])
print("query       :", queries[wrong])
for i in exact_search(Q[wrong], D, 2):
    mark = "   <- the right one" if i == answers[wrong] else ""
    print(f"   {D[i] @ Q[wrong]:.4f}  {corpus[i]}{mark}")

# %% [markdown]
# The two cities are swapped. A mean does not change when words change places.
# So our encoder cannot tell the two directions apart.
#
# A transformer encoder sees word order and does better. The general limit stays.
# A **bi-encoder** packs each text into one vector before it sees the other text.
#
# A **cross-encoder** reads query and document together and gives one score.
# It is slow, because nothing can be computed in advance.
# So it reads only the short list of the fast search. This is called **reranking**.
#
# Our stand-in for a cross-encoder is a short scorer, not a network.
# Here are its test texts.

# %%
# CORE: one query and five documents. This cell is only data.
QUERY = "ship a package from rome to oslo"
SHIP = {"D1": "send a parcel from oslo to rome",
        "D2": "send a parcel from rome to oslo",
        "D3": "track a parcel from rome to oslo",
        "D4": "send a letter from rome to paris",
        "D5": "cancel a parcel from lima to oslo"}
content = {w for group in ACTIONS + OBJECTS for w in group} | set(CITIES)
for name, text in SHIP.items():
    print(name, text)

# %% [markdown]
# Only actions, objects and cities count. These are the **content words**.
#
# A real first stage compares two vectors. To see the problem by hand, we compare two piles of words.
# Words with one meaning share a name, so "ship" counts as "send".

# %%
# CORE: a first stage that only counts meanings, with no order.
SAME = {w: group[0] for group in ACTIONS + OBJECTS for w in group}

def pile(text):
    return sorted(SAME.get(w, w) for w in text.split() if w in content)

for name, text in SHIP.items():
    shared = len(set(pile(QUERY)) & set(pile(text)))
    print(name, pile(text), f"score {shared / 4:.2f}")

# %% [markdown]
# D1 and D2 are the same pile, so both score 1.00.
#
# The scorer lets each query word look for its most similar document word, its **partner**.
# It uses the word vectors that the encoder learned.
# Then it checks whether the partners run from left to right.

# %%
# CORE: the pair score: how good are the partners, and are they in order?
W = word_vectors(encoder).numpy()

def pair_score(query, document):
    q = [w for w in query.split() if w in content]
    d = [w for w in document.split() if w in content]
    S = np.array([[W[word_id[a]] @ W[word_id[b]] for b in d] for a in q])
    partner = S.argmax(1)
    in_order = np.mean(np.diff(partner) > 0)        # 1.0 if they run left to right
    return S.max(1).mean() + in_order

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `q`, `d` | The content words of query and document. |
# | `S` | Every query word against every document word. |
# | `partner = S.argmax(1)` | The position of the best document word for each query word. |
# | `np.diff(partner) > 0` | Does each partner stand to the right of the one before? |
# | `return ...` | Mean similarity of the partners, plus the share in order. |
#
# **Recall@1** is the share of queries with the right document first.
#
# **Predict.** For D1, will the partners run from left to right?

# %%
# PICTURE: every query word against every word. The amber frames are the partners.
draw_partners([w for w in QUERY.split() if w in content],
              [(n, [w for w in SHIP[n].split() if w in content]) for n in ("D1", "D2")],
              lambda a, b: word_similarity(a, b, after))

# %%
# CORE: the first stage picks three, the reader puts them in order.
for name in ["D1", "D2", "D3"]:
    print(name, SHIP[name], f"  pair score {pair_score(QUERY, SHIP[name]):.2f}")

# %% [markdown]
# D2 wins, because its partners are all in order. In D1 the two cities are swapped.
# The similarities are learned, so D2 scores 1.99 and not exactly 2.
# In D3, "ship" has no true partner. The scorer gives it "oslo", with a low similarity.
#
# Now all 300 queries. The first stage returns 20 documents, and the scorer sorts them again.

# %%
# CORE: first stage, then second stage, with a clock.
t0 = time.perf_counter()
first_stage = [list(exact_search(q, D, 20)) for q in Q]
t1 = time.perf_counter()
reranked = [sorted(r, key=lambda i: -pair_score(q, corpus[i]))
            for q, r in zip(queries, first_stage)]
t2 = time.perf_counter()

# %%
# CORE: how often is the right document first?
def first_right(rankings):
    return np.mean([r[0] == a for r, a in zip(rankings, answers)])

print(f"bi-encoder alone     : recall@1 {first_right(first_stage):.2f}")
print(f"with the second stage: recall@1 {first_right(reranked):.2f}")
print(f"time per query: first stage {(t1 - t0) / 300 * 1000:.2f} ms for "
      f"{len(corpus)} documents, second stage {(t2 - t1) / 300 * 1000:.2f} ms for 20")

# %% [markdown]
# A perfect score is a sign of a toy world. With real data, expect a clear gain, not perfection.
#
# Scoring 20 pairs takes longer than one search over 1,680 vectors.
# Also, reranking cannot bring back a document that the first stage dropped.
#
# **Keep this.** A fast search finds the candidates. A careful reader puts them in order.
#
# ## 8. Score a ranking
#
# **Why now:** to compare two search systems, we need numbers.
#
# Here is one result list of 8 places. Three documents in it are relevant.
# A **grade** says how relevant a document is: 2 is very good, 1 is partly good.

# %%
# CORE: the grades of one result list, from place 1 to place 8.
LIST = [0, 2, 0, 0, 1, 0, 2, 0]

# %%
# PICTURE: the list, and the best possible order of the same documents.
draw_ranking([("our list", LIST), ("best order", sorted(LIST, reverse=True))])

# %% [markdown]
# - **Recall@k:** the share of the relevant documents in the first k places.
# - **Reciprocal rank:** 1 divided by the place of the first relevant document.
#
# **Predict** both numbers for our list, with k = 4.

# %%
# CORE: recall@4 and reciprocal rank by hand.
in_top = sum(g > 0 for g in LIST[:4])
total = sum(g > 0 for g in LIST)
first = next(place for place, g in enumerate(LIST, start=1) if g > 0)
print(f"recall@4        : {in_top} of {total} = {in_top / total:.2f}")
print(f"reciprocal rank : 1 / {first} = {1 / first:.2f}")

# %% [markdown]
# **nDCG@k** also looks at the order and the grades.
# Each document earns its grade divided by $\log_2(\text{place} + 1)$, so later places pay less.
# The sum is divided by the sum of the best order.

# %%
# CORE: nDCG@4 by hand.
credit = [g / math.log2(place + 1) for place, g in enumerate(LIST[:4], start=1)]
best_order = sorted(LIST, reverse=True)[:4]
ideal = [g / math.log2(place + 1) for place, g in enumerate(best_order, start=1)]
print("credits, our list  :", [round(c, 2) for c in credit], f"sum {sum(credit):.2f}")
print("credits, best order:", [round(c, 2) for c in ideal], f"sum {sum(ideal):.2f}")
print(f"nDCG@4 = {sum(credit):.2f} / {sum(ideal):.2f} = {sum(credit) / sum(ideal):.2f}")

# %% [markdown]
# The division uses the sums with all their digits, then rounds once.
# The **mean reciprocal rank (MRR)** is the mean of the reciprocal rank over many queries.
#
# Now the same three numbers as functions.

# %%
# CORE: recall and reciprocal rank.
def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)

def reciprocal_rank(ranked, relevant):
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1 / position
    return 0.0

# %% [markdown]
# `set(ranked[:k]) & set(relevant)` keeps the relevant items among the first k.

# %%
# CORE: nDCG.
def ndcg_at_k(ranked, grades, k):
    """grades: dictionary from item to its grade (a missing item has 0)."""
    def credit(gs):
        return sum(g / math.log2(i + 2) for i, g in enumerate(gs))   # i = 0 is place 1
    ideal = credit(sorted(grades.values(), reverse=True)[:k])
    return credit([grades.get(item, 0) for item in ranked[:k]]) / ideal

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `credit(gs)` | Adds grade divided by log2 of (place + 1). |
# | `ideal` | The credit of the best order, cut at k. |
# | `grades.get(item, 0)` | The grade of each returned item. |
# | `return ...` | Our credit divided by the best credit. |
#
# **Predict.** Document E moves from place 5 to place 4. Which of the three numbers change?

# %%
# CORE: the list before and after E moves up.
grades = {"B": 2, "E": 1, "G": 2}
for name, ranked in [("before", list("ABCDEFGH")), ("E up  ", list("ABCEDFGH"))]:
    print(name, f"recall@4 {recall_at_k(ranked, grades, 4):.2f}   "
          f"reciprocal rank {reciprocal_rank(ranked, grades):.2f}   "
          f"nDCG@4 {ndcg_at_k(ranked, grades, 4):.2f}")

# %% [markdown]
# Recall and nDCG rise. The reciprocal rank stays, because B is still the first good one.

# %%
# CORE: one more small ranking to check the functions.
ranked = ["d3", "d7", "d1", "d9"]
print("recall@2:", recall_at_k(ranked, {"d7", "d9"}, 2))
print("reciprocal rank:", reciprocal_rank(ranked, {"d7", "d9"}))
print("nDCG@4:", round(ndcg_at_k(ranked, {"d7": 1, "d9": 1}, 4), 3))

# %% [markdown]
# Finally, we score all our search systems on the 300 queries.
# A search by shared words is the simplest system to beat.

# %%
# CORE: the two baselines and the two stages.
def shared_words(q, corpus):
    words = set(q.split())
    return np.array([len(words & set(d.split())) for d in corpus], dtype=float)

tie = np.random.default_rng(0).random(len(corpus)) * 1e-3     # break ties at random

# %% [markdown]
# `shared_words` counts, for each document, the words that it shares with the query.

# %%
# CORE: the result lists of four systems.
SYSTEMS = {
    "shared words": [list(np.argsort(-(shared_words(q, corpus) + tie))[:20])
                     for q in queries],
    "untrained encoder": [list(exact_search(q, D0, 20)) for q in Q0],
    "trained encoder": first_stage,
    "with second stage": reranked,
}

# %%
# CORE: four numbers for each system.
def evaluate(rankings):
    pairs = list(zip(rankings, answers))
    r1, r5 = [np.mean([recall_at_k(r, {a}, k) for r, a in pairs]) for k in (1, 5)]
    mrr = np.mean([reciprocal_rank(r, {a}) for r, a in pairs])
    ndcg = np.mean([ndcg_at_k(r, {a: 1}, 10) for r, a in pairs])
    return f"recall@1 {r1:.2f}   recall@5 {r5:.2f}   MRR {mrr:.2f}   nDCG@10 {ndcg:.2f}"

for name, rankings in SYSTEMS.items():
    print(f"{name:<18}: {evaluate(rankings)}")

# %% [markdown]
# Each query has one relevant document, so recall@1 is the share with the right one first.
#
# Training made the large difference. The second stage repaired the order.
#
# The word "recall" has two meanings. In section 5 it compared fast search with exact search.
# Here it compares a result with the truth about the documents.
#
# **Keep this.** Recall asks: was it found? MRR asks: how soon came the first good one?
# nDCG asks: how good is the whole order?

# %% [markdown]
# ## Recap
#
# - Pooling turns token vectors into one vector for each text. Leave the padding out.
# - The contrastive loss pulls pairs together and pushes the rest of the batch away.
# - At length 1, cosine, dot product and distance give the same order.
# - Exact search compares everything. Clusters and graphs skip most, and miss a few.
# - A bi-encoder finds candidates, and a cross-encoder reorders the short list.
# - Recall@k, MRR and nDCG score a ranking in three different ways.
#
# ## On your own machine
#
# In a real system the encoder is a pretrained model. The index comes from a library or a database.
# The pattern, with invented names:
#
# ```python
# encoder = load_text_encoder("some-embedding-model")
# vectors = encoder.encode(documents, kind="document", normalize=True)
#
# index = VectorIndex(dim=vectors.shape[1], method="hnsw", links_per_node=16)
# index.add(vectors)
#
# def search(question, k=5):
#     query = encoder.encode([question], kind="query", normalize=True)[0]
#     candidates = index.search(query, k=50)
#     scores = reranker.score([(question, documents[i]) for i in candidates])
#     return [documents[i] for _, i in sorted(zip(scores, candidates), reverse=True)[:k]]
# ```
#
# Check two things in the documentation of the encoder.
# Do queries and documents need different prefixes? How many tokens does it read?
#
# Store the name and version of the encoder with the index.
# Vectors of different encoders cannot be compared.
#
# Next: the practice notebook.
