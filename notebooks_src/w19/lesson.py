# %% [markdown]
# # Week 19 · Positional information
#
# Attention treats a sentence as a bag of words. A **bag** keeps which words are there, but not their order.
#
# This notebook shows the failure. Then it builds four repairs: sinusoidal encodings, learned positions, ALiBi and rotary embeddings (RoPE).
#
# **How to use it.** Before you run a cell, say what you expect. Then run it.
#
# For the rotary part, keep pen and paper ready. The whole method is one rotation in two dimensions.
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
# | Dark amber | the attention weight |
# | Orange | a position: its number, its vector, a clock hand, an angle of turning |
# | Red | a mistake |
# | Gray or black | a word vector with no job yet |

# %% [markdown]
# **The stops of this week**
#
# 1. A bag of words: attention cannot see order.
# 2. Two obvious fixes that fail.
# 3. A clock with many hands: the sinusoidal code.
# 4. Learned positions.
# 5. Distance in the score: ALiBi.
# 6. Turn the arrows: RoPE.
# 7. The four methods side by side, on a task that needs order.
#
# **Ideas you need from earlier weeks**
#
# - **Attention (week 17):** score, share out with softmax, mix the values.
# - **The causal mask (week 18):** a token may not look at later tokens.
# - **Dot product and cosine (week 3):** how well two arrows agree.
# - **A matrix as a rotation (week 3):** a matrix can turn every arrow by the same angle.
# - **Embedding table (week 14):** one trainable row for each token.

# %%
# CORE: load the libraries and fix the random seeds.
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# **Notice:** the seed makes the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, VIOLET = "#2747D4", "#C77700", "#6B46C1"
GREEN, RED, TEAL, GRAY = "#17694A", "#C62F45", "#0B8A94", "#8A92A6"
AMBER = "#9A5B00"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _n(v, d=2):
    text = f"{v:.{d}f}"
    if text.startswith("-"):
        text = text[1:] if float(text) == 0 else "\u2212" + text[1:]
    return text


def _pair(p):
    return f"({_n(p[0])}, {_n(p[1])})"


def _box(ax, x, y, text, color="black", fill="white", w=0.9, size=10.5):
    ax.add_patch(plt.Rectangle((x, y), w, 0.8, fc=fill, ec=color, lw=1.4))
    ax.text(x + w / 2, y + 0.4, text, ha="center", va="center", fontsize=size,
            color=color)


def _bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def draw_sentences(rows, title):
    fig, ax = plt.subplots(figsize=(1.5 * len(rows[0]) + 2.2, 0.8 * len(rows) + 0.5))
    for r, words in enumerate(rows):
        y = 1.15 * (len(rows) - 1 - r)
        ax.text(-0.2, y + 0.4, f"sentence {r + 1}", ha="right", va="center")
        for i, w in enumerate(words):
            _box(ax, i, y, w)
            ax.text(i + 0.45, y - 0.17, str(i), ha="center", va="center", fontsize=8,
                    color=ORANGE)
    ax.set_xlim(-1.7, len(rows[0])); ax.set_ylim(-0.35, 1.15 * len(rows) - 0.3); _bare(ax)
    ax.set_title(title)
    plt.show()


def draw_word_vectors(vectors):
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for w, p in vectors.items():
        ax.annotate("", xy=p, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="black"))
        ax.annotate(f"{w} {_pair(p)}", p, textcoords="offset points", xytext=(5, 4))
    ax.axhline(0, color=GRAY, lw=0.6); ax.axvline(0, color=GRAY, lw=0.6)
    ax.set_xlim(-0.3, 2.9); ax.set_ylim(-1, 2); ax.set_aspect("equal")
    ax.set_title("Three word vectors, placed by hand")
    plt.show()


def draw_boards(sentences, results, titles):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    every = np.vstack([r[1] for r in results] + [r[2] for r in results])
    lo, hi = every.min(axis=0), every.max(axis=0)
    for ax, words, (A, V, Z), title in zip(axes, sentences, results, titles):
        ask = words.index("dog")
        for w, p, a in zip(words, V, A[ask]):
            ax.plot([Z[ask][0], p[0]], [Z[ask][1], p[1]], color=AMBER,
                    lw=0.8 + 9 * a, alpha=0.6)
        for w, p, a in zip(words, V, A[ask]):
            ax.scatter(*p, s=45, color=GREEN, zorder=4)
            off = {"dog": (10, 9), "bites": (8, 4), "man": (6, -16)}[w]
            ax.annotate(f"{w} {a:.2f}", p, textcoords="offset points", xytext=off)
        ax.scatter(*V[ask], s=240, facecolors="none", edgecolors=BLUE, lw=2.5)
        ax.scatter(*Z[ask], s=90, color=GREEN, zorder=6)
        ax.text(0.02, 0.97, f"dog's new vector {_pair(Z[ask])}",
                transform=ax.transAxes, va="top", color=GREEN, fontweight="bold")
        ax.set_xlim(lo[0] - 0.4, hi[0] + 0.8); ax.set_ylim(lo[1] - 0.4, hi[1] + 0.8)
        ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_added(sentences, vectors, places):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, words, r in zip(axes, sentences, [1, 2]):
        for i, w in enumerate(words):
            a, b = np.array(vectors[w]), np.array(vectors[w]) + places[i]
            ax.annotate("", xy=b, xytext=a, arrowprops=dict(
                arrowstyle="-|>", color=ORANGE, lw=2))
            ax.scatter(*a, s=35, color=GRAY)
            ax.scatter(*b, s=55, color="black", zorder=4)
            off = (8, 2) if not (r == 2 and w == "dog") else (-6, -16)
            ax.annotate(f"{w}, position {i}", b, textcoords="offset points",
                        xytext=off, fontsize=9.5)
        ax.set_xlim(-0.3, 4.2); ax.set_ylim(-1.2, 2.5); ax.set_aspect("equal")
        ax.set_title(f"sentence {r}: word (gray) plus position (orange)", fontsize=10.5)
    plt.tight_layout(); plt.show()


def draw_pair_of_vectors(a, b, title, limit):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for p, name, style, off in [(a, "A", "-", (5, -12)), (b, "B", "--", (-4, 8))]:
        ax.annotate("", xy=p, xytext=(0, 0), arrowprops=dict(
            arrowstyle="-|>", color="black", ls=style))
        ax.annotate(f"{name} ({p[0]:.1f}, {p[1]:.1f})", p, xytext=off,
                    textcoords="offset points")
    ax.axhline(0, color=GRAY, lw=0.6); ax.axvline(0, color=GRAY, lw=0.6)
    ax.set_xlim(*limit); ax.set_ylim(*limit); ax.set_aspect("equal")
    ax.set_title(title)
    plt.show()


def draw_steps(lengths):
    fig, axes = plt.subplots(len(lengths), 1, figsize=(8.5, 1.15 * len(lengths)))
    for ax, n in zip(axes, lengths):
        x = np.linspace(0, 1, n)
        ax.plot([0, 1], [0, 0], color=GRAY, lw=1)
        ax.plot(x, np.zeros(n), "|", color=ORANGE, ms=14)
        ax.set_title(f"{n:,} tokens: one step is {1 / (n - 1):.3g}", fontsize=10)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-1, 1); _bare(ax)
        ax.text(0, -0.9, "0", ha="center"); ax.text(1, -0.9, "1", ha="center")
    plt.tight_layout(); plt.show()


def _dial(ax, angle, title):
    ax.add_patch(plt.Circle((0, 0), 1, fc="white", ec=GRAY))
    ax.annotate("", xy=(np.sin(angle), np.cos(angle)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.5))
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal")
    ax.set_title(title, fontsize=9.5); _bare(ax)


def draw_dials(positions, speeds, names):
    fig, axes = plt.subplots(len(speeds), len(positions), squeeze=False,
                             figsize=(1.35 * len(positions), 1.6 * len(speeds)))
    for r, (w, name) in enumerate(zip(speeds, names)):
        for c, p in enumerate(positions):
            _dial(axes[r, c], p * w, f"position {p}")
        axes[r, 0].set_ylabel(name, fontsize=9.5)
    plt.tight_layout(); plt.show()


def draw_map(P, title):
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    im = ax.imshow(P, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xlabel("column (fast pairs left, slow pairs right)")
    ax.set_ylabel("position", color=ORANGE); ax.set_title(title)
    fig.colorbar(im, ax=ax)
    plt.show()


def draw_similarity(P):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for p, style in [(20, "-"), (40, "--")]:
        ax.plot(P @ P[p], color="black", ls=style, label=f"from position {p}")
        ax.scatter(p, P[p] @ P[p], color=ORANGE, zorder=3)
    ax.axhline(8, color=GRAY, ls=":", label="8, half of 16")
    ax.set_xlabel("other position", color=ORANGE); ax.set_ylabel("dot product")
    ax.set_title("Two similarity curves, same shape")
    ax.legend(fontsize=9, ncol=3)
    ax.set_ylim(0, 19)
    plt.show()


def draw_old_map(P):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    im = axes[0].imshow(P, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
    axes[0].set_xlabel("dimension (fast pairs left, slow pairs right)")
    axes[0].set_ylabel("position"); axes[0].set_title("Sinusoidal encoding")
    fig.colorbar(im, ax=axes[0])
    for p, style in [(10, "-"), (50, "--"), (80, ":")]:
        axes[1].plot(P @ P[p], color="black", ls=style, label=f"position {p}")
    axes[1].set_xlabel("other position"); axes[1].set_ylabel("dot product")
    axes[1].set_title("Similarity to every other position")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    plt.tight_layout(); plt.show()


def draw_tables():
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for r, w in enumerate(["dog", "bites", "man"]):
        _box(ax, 0, 2 - r, f"{w}: row of numbers", w=2.6)
        _box(ax, 4, 2 - r, f"position {r}: row of numbers", color=ORANGE, w=3.2)
    ax.text(1.3, 3.1, "token table", ha="center", fontweight="bold")
    ax.text(5.6, 3.1, "position table", ha="center", fontweight="bold", color=ORANGE)
    ax.text(3.3, 2.4, "+", ha="center", va="center", fontsize=22)
    ax.text(3.6, -0.6, "\"dog\" at position 0: look up both rows, then add them",
            ha="center")
    ax.set_xlim(-0.2, 7.4); ax.set_ylim(-0.9, 3.5); _bare(ax)
    plt.show()


def draw_content(words, content):
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.bar(range(len(words)), content, color=VIOLET)
    for i, v in enumerate(content):
        ax.text(i, v + 0.08, f"{v:g}", ha="center", color=VIOLET)
    ax.set_xticks(range(len(words)))
    ax.set_xticklabels([f"{i}\n{w}" for i, w in enumerate(words)])
    ax.set_ylabel("score", color=VIOLET); ax.set_ylim(0, 4.6)
    ax.set_title("Content scores of \"barked\" with each word")
    plt.show()


def draw_alibi_rows(words, content, slopes):
    fig, axes = plt.subplots(3, len(slopes), figsize=(5.5 * len(slopes), 5.6),
                             sharey="row", squeeze=False)
    x = np.arange(len(words))
    for c, m in enumerate(slopes):
        penalty = m * x[::-1]
        weight = alibi_weights(content, m)
        for r, (vals, color, name, top) in enumerate([
                (content, VIOLET, "content score", 5), (penalty, ORANGE, "penalty", 3),
                (weight, AMBER, "weight", 0.95)]):
            ax = axes[r, c]
            ax.bar(x, vals, color=color)
            for i, v in enumerate(vals):
                ax.text(i, v + 0.02 * top, f"{v:.2f}", ha="center", fontsize=9,
                        color=color)
            ax.set_ylim(0, top); ax.set_xticks(x)
            ax.set_xticklabels(words if r == 2 else [""] * len(words))
            if c == 0:
                ax.set_ylabel(name, color=color)
        axes[0, c].set_title(f"slope {m}")
    plt.tight_layout(); plt.show()


def draw_reach(curves):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for (m, w), style in zip(curves.items(), ["-", "--", ":"]):
        ax.plot(w, "o" + style, ms=3, color=AMBER, label=f"slope {m}")
    ax.set_xlabel("position attended to", color=ORANGE)
    ax.set_ylabel("weight", color=AMBER); ax.legend()
    ax.set_title("Last token's attention if all content scores were equal")
    plt.show()


def _arrow(ax, v, color, label="", off=(0, 0), alpha=1.0):
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(
        arrowstyle="-|>", color=color, lw=2.6, alpha=alpha))
    if label:
        ax.text(v[0] + off[0], v[1] + off[1], label, color=color, ha="center")


def _arc(ax, v, turn, radius):
    start = math.atan2(v[1], v[0])
    a = np.linspace(start, start + turn, 60)
    ax.plot(radius * np.cos(a), radius * np.sin(a), color=ORANGE, lw=1.8)


def draw_planes(q, k, panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.7 * len(panels), 4.7),
                             squeeze=False)
    for ax, (title, turn_q, turn_k, color) in zip(axes[0], panels):
        new_q, new_k = rotate2d(q, turn_q), rotate2d(k, turn_k)
        if turn_q or turn_k:
            _arrow(ax, q, BLUE, alpha=0.22); _arrow(ax, k, TEAL, alpha=0.22)
        if turn_q:
            _arc(ax, q, turn_q, 0.55)
        if turn_k:
            _arc(ax, k, turn_k, 0.42)
        _arrow(ax, new_q, BLUE, "query", 0.14 * new_q / np.linalg.norm(new_q))
        u = new_k / np.linalg.norm(new_k)
        _arrow(ax, new_k, TEAL, "key", 0.14 * u + 0.16 * np.array([u[1], -u[0]]))
        ax.text(0.03, 0.02, f"score {_n(new_q @ new_k)}", transform=ax.transAxes,
                color=VIOLET, fontweight="bold")
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
        ax.axhline(0, color=GRAY, lw=0.5); ax.axvline(0, color=GRAY, lw=0.5)
        ax.set_title(title, color=color, fontsize=10.5)
    plt.tight_layout(); plt.show()


def draw_offsets(offsets, scores):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(offsets, scores, "o-", color=VIOLET)
    for o, s in zip(offsets, scores):
        if -2 <= o <= 2:
            ax.annotate(_n(s), (o, s), textcoords="offset points", xytext=(14, 4),
                        color=VIOLET)
    ax.axhline(0, color=GRAY, lw=0.6); ax.set_ylim(-1.5, 1.6)
    ax.set_xlabel("offset m \u2212 n", color=ORANGE)
    ax.set_ylabel("score", color=VIOLET)
    ax.set_title("The score depends on the offset only")
    plt.show()


def draw_copy_task(ids):
    letters = [chr(ord("a") + i) for i in ids]
    target = ["?"] + letters[:-1]
    fig, ax = plt.subplots(figsize=(9, 2))
    for i, (a, b) in enumerate(zip(letters, target)):
        _box(ax, i, 1, a); _box(ax, i, 0, b)
        ax.text(i + 0.45, -0.35, str(i), ha="center", fontsize=8, color=ORANGE)
    ax.text(-0.2, 1.4, "model reads", ha="right", va="center")
    ax.text(-0.2, 0.4, "must answer", ha="right", va="center")
    ax.set_xlim(-2.4, len(ids)); ax.set_ylim(-0.45, 1.9); _bare(ax)
    ax.set_title("Copy the previous letter (position 0 is not scored)")
    plt.show()


def draw_curves(schemes, curves):
    fig, axes = plt.subplots(1, len(schemes), figsize=(13, 2.8), sharey=True)
    for ax, s, c in zip(axes, schemes, curves):
        smooth = np.convolve(c, np.ones(20) / 20, mode="valid")
        ax.plot(smooth, color="black")
        ax.set_title(s); ax.set_ylim(0, 1.05); ax.set_xlabel("training step")
    axes[0].set_ylabel("accuracy")
    fig.suptitle("Copy the previous token, sequences of 16", y=1.03)
    plt.tight_layout(); plt.show()


def draw_patterns(schemes, weights):
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "a", ["white", AMBER])
    fig, axes = plt.subplots(1, len(schemes), figsize=(13, 2.9))
    for ax, s, w in zip(axes, schemes, weights):
        ax.imshow(w, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(s, fontsize=10); ax.set_xlabel("attended to")
    axes[0].set_ylabel("asking", color=BLUE)
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Dog bites man, man bites dog
#
# **Why now:** last week's shuffle showed that attention gives the same vectors in any order.
#
# Two sentences use the same three words. They report opposite news.

# %%
# PICTURE: the two sentences. The orange numbers are positions.
draw_sentences([["dog", "bites", "man"], ["man", "bites", "dog"]],
               "Same words, another order")

# %% [markdown]
# Each word gets a vector of two numbers, placed by hand. A real model learns hundreds of numbers.

# %%
# CORE: the three word vectors and the two sentences.
vec = {"dog": [1.6, 0.4], "bites": [0.4, 1.5], "man": [1.2, -0.6]}
s1, s2 = ["dog", "bites", "man"], ["man", "bites", "dog"]
X1 = np.array([vec[w] for w in s1])
X2 = np.array([vec[w] for w in s2])
print(X1)

# %% [markdown]
# **Notice:** each row is one word, in the order of sentence 1.

# %%
# PICTURE: the three word vectors.
draw_word_vectors(vec)

# %%
# CORE: last week's three matrices, and the softmax.
Wq = np.array([[1, 1], [1, 0]])
Wk = np.array([[1, -0.5], [0, -1]])
Wv = np.array([[1, 0.5], [0, 1]])

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

# %% [markdown]
# **Notice:** these are the matrices of weeks 17 and 18. Nothing about position is in them.

# %%
# CORE: the six lines of last week, as one function.
def attend(X):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv     # queries, keys, values
    S = Q @ K.T / np.sqrt(2)             # scores
    A = softmax(S)                       # weights
    return A, V, A @ V                   # weights, values, new vectors

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `Q, K, V = ...` | The three views of every word. |
# | `S = ...` | Every query with every key, divided by the square root of 2. |
# | `A = softmax(S)` | Each row of scores becomes weights that add up to 1. |
# | `A @ V` | Each new vector is a weighted mix of the values. |

# %%
# CORE: sentence 1. The word "dog" asks.
A1, V1, Z1 = attend(X1)
print("dog's weights on dog, bites, man:", A1[0].round(2))
print("dog's new vector                :", Z1[0].round(2))

# %% [markdown]
# **Decide first.** Sentence 2 is "man bites dog": the same words in another order. What is dog's new vector there?

# %%
# CORE: sentence 2, compared word by word.
A2, V2, Z2 = attend(X2)
for w in s1:
    a, b = Z1[s1.index(w)], Z2[s2.index(w)]
    print(f"{w:>5}: {a.round(2)}  {b.round(2)}  difference "
          f"{np.linalg.norm(a - b):.2f}")

# %%
# PICTURE: the pull boards of "dog". Pegs are the values.
draw_boards([s1, s2], [(A1, V1, Z1), (A2, V2, Z2)], ["dog bites man", "man bites dog"])

# %% [markdown]
# **Notice:** the two boards are the same. No later layer can know who bit whom.
#
# ### The general rule
#
# The score of word i with word j is the dot product of q_i and k_j. It uses **what** the two words are. The numbers i and j never appear in it.
#
# This is called **permutation equivariance**. Reorder the input rows, and the output rows are reordered in the same way. Nothing else changes.
#
# ### The same test with a random layer
#
# Perhaps our hand-placed numbers are special. So we try a random layer with 8 numbers for each word.

# %%
# CORE: random word vectors and three random matrices.
d = 8
words = {"dog": 0, "bites": 1, "man": 2}
emb = nn.Embedding(3, d)
W_q, W_k, W_v = (nn.Linear(d, d, bias=False) for _ in range(3))

# %% [markdown]
# **Notice:** `emb` is an embedding table with 3 rows. The three `W` matrices are not trained.

# %%
# CORE: the attention of this layer. It can also add position vectors.
def attention(x, pos=None):
    if pos is not None:
        x = x + pos
    q, k, v = W_q(x), W_k(x), W_v(x)
    return torch.softmax(q @ k.T / math.sqrt(d), dim=-1) @ v

def sentence(text):
    return emb(torch.tensor([words[w] for w in text.split()]))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `if pos is not None` | Adds position vectors, when we give some. Section 3 does that. |
# | `q, k, v = ...` | Queries, keys and values. |
# | `torch.softmax(...) @ v` | Weights, then a mix of the values. |
# | `sentence(text)` | Looks up the vector of each word. |

# %%
# CORE: compare the vector of "dog" in both sentences.
with torch.no_grad():
    a = attention(sentence("dog bites man"))
    b = attention(sentence("man bites dog"))
print("dog in 'dog bites man':", a[0].numpy())
print("dog in 'man bites dog':", b[2].numpy())
print("identical:", torch.allclose(a[0], b[2], atol=1e-6))

# %% [markdown]
# **Notice:** to this layer, the biter and the bitten are the same dog. You proved this rule in the practice of week 17.
#
# ### Does a causal mask help?
#
# A little. A token then knows **which set** of tokens came before it. Inside that set it is as blind as before.

# %%
# PICTURE: two sentences with the same past for the last word.
draw_sentences([["dog", "bites", "man", "bites"], ["man", "dog", "bites", "bites"]],
               "The last word sees the same three words before it")

# %% [markdown]
# `torch.triu(table, 1)` keeps the triangle above the diagonal, and sets every other cell to 0 or `False`. These are the later tokens.

# %%
# CORE: the same layer with the causal mask of week 18.
def causal_attention(x):
    n = len(x)
    s = W_q(x) @ W_k(x).T / math.sqrt(d)
    later = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    s = s.masked_fill(later, float("-inf"))
    return torch.softmax(s, dim=-1) @ W_v(x)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `s = ...` | The scores. |
# | `later = ...` | Marks the cells above the diagonal. `torch.triu(table, 1)` keeps the triangle above the diagonal and sets every other cell to `False`. |
# | `masked_fill` | Writes minus infinity on later tokens. |
# | `torch.softmax(...) @ W_v(x)` | Weights, then a mix of the values. |

# %%
# CORE: two orders of the same past.
with torch.no_grad():
    one = causal_attention(emb(torch.tensor([0, 1, 2, 1])))   # dog bites man bites
    two = causal_attention(emb(torch.tensor([2, 0, 1, 1])))   # man dog bites bites
print("last token, two orders of the same past, identical:",
      torch.allclose(one[-1], two[-1], atol=1e-6))

# %% [markdown]
# **Notice:** the last token cannot tell the two pasts apart.
#
# ### A first repair
#
# Add to each word vector the vector of its position. The three position vectors come from section 3.
#
# | Position | Vector: (sin p, cos p) |
# |---|---|
# | 0 | (0.00, 1.00) |
# | 1 | (0.84, 0.54) |
# | 2 | (0.91, −0.42) |

# %%
# CORE: one vector for each position, added to the word vectors.
def position_vector(p):
    return np.array([np.sin(p), np.cos(p)])

places = np.array([position_vector(p) for p in range(3)])
print(places.round(2))
print("dog in sentence 1:", (X1 + places)[0].round(2))
print("dog in sentence 2:", (X2 + places)[2].round(2))

# %% [markdown]
# **Notice:** the same word "dog" now stands at two different points.

# %%
# PICTURE: every word moves by the vector of its position.
draw_added([s1, s2], vec, places)

# %% [markdown]
# **Decide first.** We run the same six lines on the new vectors. Will dog's two new vectors still agree?

# %%
# CORE: attention with positions, compared word by word.
P1, P2 = attend(X1 + places), attend(X2 + places)
for w in s1:
    a, b = P1[2][s1.index(w)], P2[2][s2.index(w)]
    print(f"{w:>5}: {a.round(2)}  {b.round(2)}  difference "
          f"{np.linalg.norm(a - b):.2f}")

# %%
# PICTURE: the pull boards of "dog", with positions added.
draw_boards([s1, s2], [P1, P2], ["dog bites man, with positions",
                                 "man bites dog, with positions"])

# %% [markdown]
# **Notice:** the differences are 1.12, 1.13 and 1.15. Before, all three were 0.00.
#
# **Keep this.** Self-attention gives a word the same new vector wherever the word stands. Without extra information it sees a set of tokens, not a sequence.
#
# ## 2. Two fixes that do not work
#
# **Why now:** the direct repair adds the position to each word vector. The two plain ways to do it fail.
#
# ### Add the position number
#
# Token 0 gets +0, token 1 gets +1, and token 500 gets +500. Take two very different words.

# %%
# CORE: two word vectors and their cosine.
word_a, word_b = np.array([0.8, -0.3]), np.array([-0.5, 0.9])

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

print(f"cosine of A and B: {cosine(word_a, word_b):.2f}")

# %%
# PICTURE: the two words.
draw_pair_of_vectors(word_a, word_b, "Two very different words", (-1.2, 1.4))

# %% [markdown]
# **Decide first.** Both words stand at position 500, and we add 500 to every entry. What are the two vectors now?

# %%
# CORE: add the position number to every entry.
far_a, far_b = word_a + 500, word_b + 500
print(far_a, far_b)
print(f"cosine now: {cosine(far_a, far_b):.2f}   (exactly {cosine(far_a, far_b):.6f})")

# %%
# PICTURE: the same two words at position 500.
draw_pair_of_vectors(far_a, far_b, "Mistake: the address drowns the word", (-60, 600))

# %% [markdown]
# **Notice:** the two arrows lie on top of each other. The numbers grow without limit, and word entries are about 1.
#
# ### Use a fraction of the length
#
# Divide the position by the length, so it stays between 0 and 1.
#
# **Decide first.** How big is the step to the next word with 3 tokens? And with 1,001 tokens?

# %%
# CORE: one step of the fraction, for several lengths.
for n in [3, 10, 1000, 1001]:
    print(f"length {n:4d}: position numbers go up to {n - 1:4d};  "
          f"one step in the fraction version = {1 / (n - 1):.4f}")

# %%
# PICTURE: the steps on a line from 0 to 1.
draw_steps([3, 10, 1001])

# %% [markdown]
# **Notice:** "the next word" is a step of 0.5 in one text and 0.001 in another. The same relation looks different in every text.
#
# We want a position code that:
#
# 1. stays bounded,
# 2. differs for every position,
# 3. makes one step look the same everywhere.
#
# **Keep this.** A position code must stay small and be different at every position. A step of one token must look the same everywhere in the text.
#
# ## 3. A clock with many hands
#
# **Why now:** the failures say what a position code must do. A clock does it.
#
# - The second hand tells nearby moments apart.
# - The hour hand tells you where you are in the day.
# - Together the hands name every moment.
#
# Start with one hand. It turns by 1 radian for each token. We store the place of its tip: the sine and the cosine.

# %%
# CORE: one hand, positions 0 to 7.
for p in range(8):
    print(f"position {p}: ({np.sin(p):5.2f}, {np.cos(p):5.2f})")

# %%
# PICTURE: the hand at positions 0 to 7.
draw_dials(list(range(8)), [1.0], ["speed 1"])

# %% [markdown]
# **Notice:** the numbers stay between −1 and 1, and one step is always the same turn.
#
# **Decide first.** A full circle is 6.28 radians. Which later position looks almost like position 0?

# %%
# CORE: compare position 6 with position 0.
print("position 0:", position_vector(0).round(2))
print("position 6:", position_vector(6).round(2))

# %% [markdown]
# **Notice:** the hand is almost back at (0, 1). One hand is not enough, so we add a second, slower hand.
#
# ### Two hands
#
# The second hand turns by 0.01 radian for each token. Two hands give a vector of d = 4 numbers.

# %%
# CORE: position 2 with a fast hand and a slow hand.
p = 2
for speed in [1.0, 0.01]:
    angle = p * speed
    print(f"speed {speed:4}: angle {angle:.2f}  sine {np.sin(angle):.3f}  "
          f"cosine {np.cos(angle):.3f}")

# %%
# PICTURE: both hands at positions 0, 2, 100 and 300.
draw_dials([0, 2, 100, 300], [1.0, 0.01], ["fast hand", "slow hand"])

# %% [markdown]
# **Notice:** at position 2 the slow hand has hardly moved. It becomes useful far from the start.
#
# ### The formula
#
# The 2017 paper uses exactly these waves. The position is p, counted from 0. The pair number is i, and ω (omega) is the speed of its hand.
#
# $$PE(p, 2i) = \sin(p\,\omega_i), \qquad PE(p, 2i+1) = \cos(p\,\omega_i), \qquad \omega_i = \frac{1}{10000^{2i/d}}$$

# %%
# CORE: the sinusoidal code for n positions and d numbers.
def sinusoidal(n, d):
    p = np.arange(n)[:, None]                                  # (n, 1)
    omega = 1.0 / 10000 ** (np.arange(0, d, 2) / d)            # (d/2,) one per pair
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(p * omega)
    pe[:, 1::2] = np.cos(p * omega)
    return pe

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `p = ...` | The positions, one in each row. |
# | `omega = ...` | One speed for each pair, from fast to slow. |
# | `pe = np.zeros((n, d))` | A table with one row for each position. |
# | `pe[:, 0::2]` | Columns 0, 2, 4 and so on hold the sines. |
# | `pe[:, 1::2]` | Columns 1, 3, 5 and so on hold the cosines. |

# %%
# CORE: the row of position 2 when d = 4.
print(sinusoidal(3, 4)[2].round(3))

# %% [markdown]
# **Notice:** this is [0.909, −0.416, 0.020, 1.000], the same numbers as the two hands.
#
# The **wavelength** of a pair is the number of tokens for one full turn.

# %%
# CORE: the first rows with d = 6, and the wavelengths.
print(sinusoidal(4, 6))
omega = 1.0 / 10000 ** (np.arange(0, 6, 2) / 6)
print("wavelength of each pair, in tokens:", 2 * np.pi / omega)
print("longest possible, for very large d:", round(2 * np.pi * 10000))

# %% [markdown]
# **Notice:** with d = 6 the first pair repeats after about 6 tokens, the last after nearly 3,000. For large d the last wavelength comes close to 63,000.
#
# Check row 1 by hand: sin(1) = 0.841 and cos(1) = 0.540.
#
# ### Many hands
#
# With d = 32 there are sixteen hands, from fast to slow. We make 64 positions.

# %%
# CORE: 64 positions, 32 numbers each.
P32 = sinusoidal(64, 32)
print(P32.shape)

# %%
# PICTURE: one row for each position.
draw_map(P32, "64 positions, 32 numbers")

# %% [markdown]
# **Notice:** every row is different. Columns on the left change fast, columns on the right change slowly.
#
# How alike are two positions? We take the dot product of their two rows.

# %%
# CORE: position 20 compared with positions 20 to 23.
for q in [20, 21, 22, 23]:
    print(f"position 20 with {q}: {P32[20] @ P32[q]:.2f}")

# %% [markdown]
# **Decide first.** Now we stand at position 40. How similar is position 43, three steps away?

# %%
# CORE: the same distance from another starting point.
print(f"position 40 with 43: {P32[40] @ P32[43]:.2f}")
print(f"position 40 with 37: {P32[40] @ P32[37]:.2f}")
far = [k for k in range(24) if P32[20] @ P32[20 + k] < 8]
print("first distance with a similarity under 8:", far[0])

# %%
# PICTURE: the similarity of positions 20 and 40 with every position.
draw_similarity(P32)

# %% [markdown]
# **Notice:** the curve slides sideways and keeps its shape.
#
# The same holds for a longer table with 100 positions and 64 numbers.

# %%
# CORE: a larger table of codes.
PE = sinusoidal(100, 64)

# %% [markdown]
# **Notice:** `PE` has 100 rows and 64 columns.

# %%
# PICTURE: the table, and the similarity from positions 10, 50 and 80.
draw_old_map(PE)

# %% [markdown]
# **Notice:** each position is most similar to itself, and similarity falls with distance, with some ripples. The curve has the same shape wherever you stand.
#
# ### A shift is a rotation
#
# Moving k steps turns hand i by the angle k ω_i. That angle is the same from every starting position. A rotation is a matrix multiplication (week 3), which a layer can learn.

# %%
# CORE: one matrix that moves every position k steps to the right.
def shift_matrix(k, d):
    """The matrix M with PE[p + k] = PE[p] @ M for every p."""
    M = np.zeros((d, d))
    for i in range(d // 2):
        a = k / 10000 ** (2 * i / d)
        c, s = np.cos(a), np.sin(a)
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, -s], [s, c]]
    return M

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `M = np.zeros((d, d))` | A table of zeros. |
# | `a = ...` | The angle of hand i for k steps. |
# | `M[...] = ...` | A small rotation for the two columns of pair i. |

# %%
# CORE: check the matrix for 5 steps.
M5 = shift_matrix(5, 64)
print("PE[p + 5] == PE[p] @ M for every p:", np.allclose(PE[:-5] @ M5, PE[5:]))

# %% [markdown]
# **Notice:** one fixed matrix works for every p.
#
# The dot product of two codes holds only the difference p − q:
#
# $$\sum_i \sin(p\omega_i)\sin(q\omega_i) + \cos(p\omega_i)\cos(q\omega_i) = \sum_i \cos\big((p-q)\,\omega_i\big)$$

# %%
# CORE: distance 7, from four starting positions.
gap = 7
dots = [round(float(PE[p] @ PE[p + gap]), 4) for p in [0, 20, 60, 90]]
speeds = 1 / 10000 ** (np.arange(0, 64, 2) / 64)
print("dot products at distance 7:", dots)
print("the formula says          :", round(float(np.cos(gap * speeds).sum()), 4))

# %% [markdown]
# **Notice:** all four agree with the formula.
#
# ### Does it repair our example?
#
# The code is **added** to the word vector before the first layer.

# %%
# CORE: the random layer again, now with positions.
pos = torch.tensor(sinusoidal(3, d), dtype=torch.float32)
with torch.no_grad():
    a = attention(sentence("dog bites man"), pos)
    b = attention(sentence("man bites dog"), pos)
print("dog in 'dog bites man':", a[0].numpy())
print("dog in 'man bites dog':", b[2].numpy())

# %% [markdown]
# **Notice:** the two vectors differ now. The rest of the network can tell who bit whom.
#
# **Keep this.** Sinusoidal encoding gives each position the hands of a clock with many speeds. Moving k steps is the same rotation from every position.
#
# ## 4. Learned positions
#
# **Why now:** a simpler choice is to let training pick the position vectors.
#
# A second table has one trainable row for each position. It works like the token table of week 14.

# %%
# PICTURE: two tables, one row from each.
draw_tables()

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `tok = nn.Embedding(vocab_size, d_model)` | One row for each token. |
# | `pos = nn.Embedding(max_len, d_model)` | One row for each position. |
# | `x = tok(ids) + pos(torch.arange(ids.shape[1]))` | Looks up both rows and adds them. |

# %%
# CORE: a token table and a position table.
with torch.random.fork_rng():                # leave the random numbers as they were
    tok = nn.Embedding(3, d)
    pos = nn.Embedding(1024, d)
ids = torch.tensor([[0, 1, 2]])              # dog bites man
x = tok(ids) + pos(torch.arange(ids.shape[1]))
print("x:", tuple(x.shape))

# %% [markdown]
# **Notice:** adding positions does not change the shape. BERT and the GPT-2 family do this, and you use it in week 21.
#
# **Decide first.** A position table has 1,024 rows, and d_model is 768. How many parameters does it hold?

# %%
# CORE: the price of a position table.
print(f"{1024 * 768:,} parameters")

# %% [markdown]
# **Notice:** the price is max_len × d_model.
#
# Now a small table with only 16 rows.

# %%
# CORE: ask a table of 16 rows for 20 positions.
max_len = 16
pos_table = nn.Embedding(max_len, d)
print("extra parameters:", pos_table.weight.numel(), "=", max_len, "positions x", d)
try:
    pos_table(torch.arange(20))
except IndexError as e:
    print("20 tokens into a table of 16:", type(e).__name__, "-", e)

# %% [markdown]
# **Notice:** there is no row 16, so the program stops. This is a hard length limit.
#
# A sinusoidal vector exists for any position. But a model trained on short texts has never seen how to use the later ones. Section 7 tests this.
#
# **Keep this.** Learned positions are a second table with one trainable row for each position. No row exists beyond its last one.
#
# ## 5. Relative position and ALiBi
#
# **Why now:** what matters in language is mostly distance, not the address.
#
# An adjective belongs to a noun one or two words later, at position 5 or at position 5,000. **Relative** methods put the distance into the scores.
#
# Read "the dog near the cat barked". The last word asks: who barked?

# %%
# CORE: the content score of "barked" with every word.
line = ["the", "dog", "near", "the", "cat", "barked"]
content = np.array([0.4, 4.0, 0.3, 0.4, 2.6, 1.2])
distance = 5 - np.arange(6)                  # steps back from "barked"
print("distance:", distance)

# %% [markdown]
# **Notice:** "dog" is 4 steps back and "cat" is 1 step back. The content scores are made up by hand.

# %%
# PICTURE: the six content scores.
draw_content(line, content)

# %% [markdown]
# ALiBi means **attention with linear biases**. It adds nothing to the word vectors. It subtracts a penalty from each score: the slope times the distance.

# %%
# CORE: subtract the penalty, then share out.
def alibi_weights(content, m):
    return softmax(content - m * distance)

for m in [0, 0.25, 0.45]:
    w = alibi_weights(content, m)
    print(f"slope {m:4}: dog {w[1]:.2f}   cat {w[4]:.2f}")

# %% [markdown]
# **Notice:** a steeper slope moves weight from "dog" to the nearer "cat".
#
# **Decide first.** We raise the slope to 0.5. Where does "barked" look most?

# %%
# CORE: slope 0.5.
w = alibi_weights(content, 0.5)
print("scores after the penalty:", (content - 0.5 * distance).round(2))
print(f"dog {w[1]:.2f}   cat {w[4]:.2f}")

# %% [markdown]
# **Notice:** the cat wins now. Nearness has beaten meaning.

# %%
# PICTURE: score, penalty and weight for two slopes.
draw_alibi_rows(line, content, [0.25, 0.5])

# %%
# CORE: the smallest slope at which "barked" looks most at itself.
for m in np.arange(0, 1.51, 0.05):
    w = alibi_weights(content, m)
    if w[5] > w[:5].max() + 1e-9:
        print(f"slope {m:.2f}: barked {w[5]:.2f}")
        break
print(f"slope 1.50: barked {alibi_weights(content, 1.5)[5]:.2f}")

# %% [markdown]
# **Notice:** with a very steep slope, a word looks mostly at itself. No slope is right for everything.
#
# Each step back multiplies a weight by e^−m. For m = 0.5 this factor is 0.61.
#
# **Decide first.** By what is the weight of a word 4 steps back multiplied?

# %%
# CORE: the factor for one step and for four steps.
step = math.exp(-0.5)
print(f"one step: {step:.2f}    four steps: {step ** 4:.2f}")

# %% [markdown]
# ### The formula
#
# $$s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_k}} - m\,(i - j), \qquad j \le i$$
#
# Each head has its own fixed slope m. With 8 heads the slopes are 1/2, 1/4, and so on to 1/256.

# %%
# CORE: the penalty for every pair of tokens, and the slopes of 8 heads.
def alibi_bias(n, m):
    i, j = np.arange(n)[:, None], np.arange(n)[None, :]
    return np.where(j <= i, -m * (i - j), -np.inf)   # the causal mask comes with it

print(alibi_bias(5, 0.5))
slopes = [2.0 ** (-8 * (h + 1) / 8) for h in range(8)]
print("slopes for 8 heads:", slopes)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `i, j = ...` | The position that asks and the position that is asked. |
# | `np.where(j <= i, ...)` | The penalty for the past, minus infinity for the future. |
# | `slopes = ...` | Each slope is half of the one before. |

# %%
# CORE: the last token of 40, when all content scores are equal.
reach = {m: softmax(alibi_bias(40, m))[-1] for m in [0.5, 0.125, 0.03125]}

# %% [markdown]
# **Notice:** `reach` holds one row of weights for each slope.

# %%
# PICTURE: how far each slope can see.
draw_reach(reach)

# %% [markdown]
# **Notice:** some heads see only near tokens and others see far. Content can still win, if its score is higher by more than the penalty.
#
# **Keep this.** ALiBi leaves the word vectors alone. It subtracts from each score a penalty that grows with the distance between the two tokens.
#
# ## 6. Rotary embeddings (RoPE)
#
# **Why now:** ALiBi can say "near". It cannot say "exactly three words back".
#
# RoPE adds nothing. It turns each query and each key by an angle that grows with its position. This happens right before the dot product.
#
# **Decide first.** Two arrows of length 2 and 3 have 60° between them, so their dot product is 3. Both are turned by 50°. What is the dot product now?

# %%
# CORE: turn an arrow in the plane, and check the question.
def rotate2d(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

def arrow(length, degrees):
    return length * np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])

a, b, turn = arrow(2, 0), arrow(3, 60), np.radians(50)
print(f"before {a @ b:.2f}   after {rotate2d(a, turn) @ rotate2d(b, turn):.2f}")

# %% [markdown]
# **Notice:** turning both arrows changes no length and not the angle between them.
#
# ### A query and a key
#
# The query has length 1.25 and points at 70°. The key has length 1.0 and points at 20°. Each position turns an arrow by 25°.

# %%
# CORE: the two arrows before any turn.
q0, k0, per_step = arrow(1.25, 70), arrow(1.0, 20), np.radians(25)
print(f"score: {q0 @ k0:.2f}")

# %%
# CORE: turn the query by m steps and the key by n steps.
def rope_score(m, n):
    return rotate2d(q0, m * per_step) @ rotate2d(k0, n * per_step)

print(f"query at 3, key at 1: {rope_score(3, 1):.2f}")

# %% [markdown]
# **Notice:** the offset m − n is 2, and the angle between the arrows grew from 50° to 100°.

# %%
# PICTURE: before the turn, and after it.
draw_planes(q0, k0, [("before the turn", 0, 0, "black"),
                     ("query at 3, key at 1", 3 * per_step, per_step, "black")])

# %% [markdown]
# **Decide first.** Both tokens move one step to the right: m = 4 and n = 2. What happens to the score?

# %%
# CORE: move both, then move only the key.
print(f"m = 4, n = 2: {rope_score(4, 2):.2f}")
print(f"m = 4, n = 6: {rope_score(4, 6):.2f}")
print(f"m = 7, n = 7: {rope_score(7, 7):.2f}")

# %% [markdown]
# **Notice:** the score stays −0.22 when both move. At offset −2 the arrows point the same way, and at offset 0 the score is 0.80 again.

# %% [markdown]
# ### Why only the difference is left
#
# 1. A dot product is |q| |k| cos(α − β), where α and β are the angles of q and k.
# 2. Turn the query by mθ and the key by nθ. Here θ (theta) is the angle for one position.
# 3. The lengths stay. The score becomes |q| |k| cos((α − β) + (m − n) θ).

# %%
# CORE: the score for every offset from -6 to 6.
offsets = np.arange(-6, 7)
by_offset = [rope_score(o, 0) for o in offsets]

# %% [markdown]
# **Notice:** a key at position 0 is not turned, so m is the offset here.

# %%
# PICTURE: the score against the offset.
draw_offsets(offsets, by_offset)

# %% [markdown]
# ### A mistake: turn only the query

# %%
# CORE: the key is left where it was.
def broken_score(m):
    return rotate2d(q0, m * per_step) @ k0      # mistake: the key is not turned

print(f"query at 3: {broken_score(3):.2f}")
print(f"query at 4: {broken_score(4):.2f}")

# %%
# PICTURE: the mistake before and after a step, and the fix.
draw_planes(q0, k0, [("Mistake: query at 3", 3 * per_step, 0, RED),
                     ("Mistake: query at 4", 4 * per_step, 0, RED),
                     ("fixed: query 4, key 2", 4 * per_step, 2 * per_step, "black")])

# %% [markdown]
# **Notice:** the same offset now gives −0.72 and then −1.08. The layer cannot learn "three words back" once for all places.
#
# ### The same check with other numbers

# %%
# CORE: other arrows, far positions, several offsets.
q2, k2, theta = np.array([1.0, 0.4]), np.array([0.3, 0.9]), 0.5
print("no rotation:", round(float(q2 @ k2), 4))
for m, n in [(5, 3), (6, 4), (105, 103), (5, 4), (5, 1)]:
    score = rotate2d(q2, m * theta) @ rotate2d(k2, n * theta)
    print(f"query at {m:3d}, key at {n:3d}, offset {m - n}:  score = {score:+.4f}")

# %% [markdown]
# **Notice:** the first three lines have offset 2 and agree, even at position 105. Another offset gives another score.
#
# ### From two dimensions to many
#
# A vector of 64 numbers is cut into 32 pairs. Each pair is turned in its own plane at its own speed, the speeds of the sinusoidal code. A pair (x1, x2) turned by the angle a becomes:
#
# $$x_1' = x_1\cos a - x_2 \sin a, \qquad x_2' = x_1 \sin a + x_2\cos a$$
#
# Here is the code for d = 4 and positions 0, 1, 2, before you read it.
#
# | Code | What it does |
# |---|---|
# | `omega` | The speeds: 1 and 0.01. |
# | `angle` | One row for each position, shape (3, 2): 0, 1, 2 and 0, 0.01, 0.02. |
# | `c, s` | The cosine and sine of every angle. |
# | `x1, x2` | The first and second number of each pair. |
# | the two `out` lines | The rotation of the formula above. |

# %%
# CORE: speeds and angles for d = 4 and three positions.
omega = 1.0 / 10000.0 ** (torch.arange(0, 4, 2) / 4)
print("omega:", omega)
print("angle:\n", torch.arange(3)[:, None] * omega)

# %%
# CORE: turn every pair of x by an angle that grows with the position.
def rope(x, positions, base=10000.0):
    """x has shape (..., n, d). positions has shape (n,)."""
    d = x.shape[-1]
    omega = 1.0 / base ** (torch.arange(0, d, 2) / d)          # (d/2,)
    angle = positions[:, None] * omega                         # (n, d/2)
    c, s = angle.cos(), angle.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out

# %% [markdown]
# **Notice:** the table above reads this function line by line.

# %%
# CORE: shift a whole sentence by 1000 positions.
n, dk = 6, 16
q, k = torch.randn(n, dk), torch.randn(n, dk)
p = torch.arange(n).float()
S0 = rope(q, p) @ rope(k, p).T
S1000 = rope(q, p + 1000) @ rope(k, p + 1000).T
print("shift every position by 1000, largest change in any score:",
      (S0 - S1000).abs().max().item())

# %% [markdown]
# **Notice:** the scores do not move. The tiny difference is rounding.

# %%
# CORE: two more checks.
print("lengths are unchanged:",
      torch.allclose(rope(q, p).norm(dim=-1), q.norm(dim=-1), atol=1e-5))
print("position 0 is not rotated:", torch.allclose(rope(q, p)[0], q[0]))

# %% [markdown]
# **Notice:** this is the relative property. Each query and each key is turned on its own, with no work for each pair of tokens.
#
# Three details:
#
# - RoPE works inside **every** attention layer, after the projection and the cut into heads.
# - The values are not turned. Position should decide **where** to look, not what is copied.
# - Nothing is added to the embeddings, and there are no parameters.
#
# Libraries differ in how they pair the numbers. Some pair (0, 1), (2, 3), and others the first half with the second. Weights trained with one way fail with the other, unless you reorder them.
#
# **Keep this.** RoPE turns each query and each key by an angle that grows with its position. The score then depends on what the two tokens are and on their distance.
#
# ## 7. The four methods side by side
#
# **Why now:** you have four methods. One page compares them.
#
# | Method | Where it enters | What the score can see |
# |---|---|---|
# | Sinusoidal | added to word vectors, before layer 1 | each token's address |
# | Learned table | added to word vectors, before layer 1 | each token's address |
# | ALiBi | subtracted from the scores, every layer | the distance of two tokens |
# | RoPE | turns queries and keys, every layer | the distance of two tokens |
#
# | Method | Learned or not | Beyond the training length |
# |---|---|---|
# | Sinusoidal | not learned | the vector exists, but the model never saw it |
# | Learned table | learned | no vector after the last row |
# | ALiBi | not learned (fixed slopes) | the penalty goes on by the same rule |
# | RoPE | not learned | the angle goes on, but quality can still drop |
#
# ### A task that needs order
#
# **Copy the previous token.** The input is a random sequence of letters. At each position the model must answer with the letter before it.

# %%
# PICTURE: one short example, written by hand.
draw_copy_task([3, 7, 0, 7, 11, 2, 5, 1])

# %% [markdown]
# The answer is in plain sight. The only difficulty is to know which token is the previous one.
#
# We train one causal attention layer with one head, five times: with no positions and with each method.

# %%
# CORE: one attention layer with a choice of position method.
VOCAB, TRAIN_LEN = 12, 16

class CopyPrevious(nn.Module):
    def __init__(self, scheme, d=32, max_len=64):
        super().__init__()
        self.scheme, self.d = scheme, d
        self.emb = nn.Embedding(VOCAB, d)
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.out = nn.Linear(d, VOCAB)
        if scheme == "learned":
            self.table = nn.Embedding(max_len, d)
        table = torch.tensor(sinusoidal(max_len, d), dtype=torch.float32)
        self.register_buffer("sin", table)

    def forward(self, ids):
        n = ids.shape[1]
        p = torch.arange(n)
        x = self.emb(ids)
        if self.scheme == "sinusoidal":
            x = x + self.sin[:n]
        if self.scheme == "learned":
            x = x + self.table(p)
        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.scheme == "rope":
            q, k = rope(q, p.float()), rope(k, p.float())
        s = q @ k.transpose(-2, -1) / math.sqrt(self.d)
        if self.scheme == "alibi":
            s = s - 0.5 * (p[:, None] - p[None, :])
        later = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        s = s.masked_fill(later, float("-inf"))
        w = torch.softmax(s, dim=-1)
        return self.out(w @ v), w

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `emb`, `q`, `k`, `v`, `out` | Letter table, three matrices, and 12 output scores. |
# | `self.table`, `self.sin` | The learned table, or the sinusoidal codes. |
# | `x = x + ...` | The two methods that add to the word vectors. |
# | `rope(...)` | RoPE turns queries and keys. |
# | `s = s - 0.5 * ...` | ALiBi with slope 0.5. |
# | `masked_fill`, `softmax` | The causal mask, then the weights. |

# %%
# CORE: random letters, and the loss on the previous letter.
def batch_of(n, size=64):
    ids = torch.randint(0, VOCAB, (size, n))
    return ids, ids[:, :-1]                  # target for position t is token t - 1

def loss_and_acc(model, n, size=64):
    ids, target = batch_of(n, size)
    logits = model(ids)[0][:, 1:]            # position 0 has no previous token
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    return loss, (logits.argmax(-1) == target).float().mean().item()

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `batch_of` | 64 random sequences of length n, and their answers. |
# | `logits` | The output scores from position 1 on. |
# | `loss`, `argmax` | The training loss, and the share of correct letters. |

# %%
# CORE: train one method for 450 steps.
def fit(scheme, steps=450):
    torch.manual_seed(0)
    model = CopyPrevious(scheme)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    curve = []
    for _ in range(steps):
        loss, acc = loss_and_acc(model, TRAIN_LEN)
        opt.zero_grad(); loss.backward(); opt.step()
        curve.append(acc)
    return model, curve

# %% [markdown]
# **Notice:** every method starts from the same seed. All training sequences have 16 letters.

# %%
# CORE: train all five.
schemes = ["none", "sinusoidal", "learned", "alibi", "rope"]
results = {s: fit(s) for s in schemes}

# %% [markdown]
# **Decide first.** Which methods still work at length 48, three times longer than in training?

# %%
# CORE: test at the training length and at three times that length.
print(f"{'scheme':12s} {'length 16 (trained)':>20s} {'length 48 (never seen)':>24s}")
with torch.no_grad():
    for s in schemes:
        model = results[s][0].eval()
        short = loss_and_acc(model, 16, 500)[1]
        long = loss_and_acc(model, 48, 500)[1]
        print(f"{s:12s} {short:>20.0%} {long:>24.0%}")
print(f"chance: {1 / VOCAB:.0%}")

# %%
# PICTURE: accuracy during training.
draw_curves(schemes, [results[s][1] for s in schemes])

# %%
# CORE: the attention weights of each model on one new sequence.
ids, _ = batch_of(16, 1)
patterns = [results[s][0](ids)[1][0].detach() for s in schemes]

# %% [markdown]
# **Notice:** each pattern is a 16 by 16 table of weights.

# %%
# PICTURE: who attends to whom.
draw_patterns(schemes, patterns)

# %% [markdown]
# Read the table, the curves and the patterns together.
#
# - **none** reaches 35%: better than chance, but never solved. The mask marks the past, so it spreads its attention over all past tokens.
# - **sinusoidal** and **learned** solve length 16 and fall to 40% at length 48.
# - **alibi** and **rope** stay above 90% at length 48. "One step back" is the same distance at position 40 as at position 4.
#
# The learned rows after row 16 were never trained. The sinusoidal vectors exist, but the layer learned to use only the ones it saw.
#
# ALiBi stays a little below 100%. Its fixed penalty always favors the token itself over the one before, so its pattern is blurrier. RoPE can put the peak at any offset.
#
# Do not read too much into the last column. This is one layer and a task about distance 1.
#
# On real text, models with rotary embeddings also get worse beyond their training length. Extending them takes extra work, which you meet in week 35.
#
# **Keep this.** Sinusoidal and learned positions tell a token its address. ALiBi and RoPE tell two tokens their distance, where they are compared.
#
# ## Common confusions
#
# | Belief | What is true |
# |---|---|
# | Transformers read left to right, so they know the order. | All positions are computed at once. The visible tokens arrive as an unordered set. |
# | Adding a position vector destroys the word's meaning. | It mixes the two. With hundreds of dimensions, the model can keep them largely apart. |
# | Sinusoidal codes work for any length, so the model does too. | The layers only learned to use the positions they saw. |
# | RoPE adds a position embedding. | Nothing is added. Queries and keys are turned, and their lengths stay. |
# | In RoPE, one pair of numbers encodes the offset. | One pair repeats after a full circle. Many pairs together tell offsets apart. |
#
# ## Recap: the page to keep
#
# | Method | Where it enters | In one line |
# |---|---|---|
# | Sinusoidal | word vectors | add sin(p ω_i) and cos(p ω_i) |
# | Learned table | word vectors | add a trained row for position p |
# | ALiBi | scores | subtract m (i − j) |
# | RoPE | queries and keys | turn pair i by the angle p ω_i |
#
# - Without position information, attention sees a set of tokens. The causal mask alone does not fix that.
# - Sinusoidal codes are bounded and different at each position. A shift by k is one fixed rotation.
# - Learned positions are a second embedding table with a hard length limit.
# - ALiBi subtracts a distance penalty from the scores.
# - RoPE turns queries and keys, so the score depends on the content and the offset only.
#
# **Next:** the practice notebook, where you derive and write each of these yourself.
