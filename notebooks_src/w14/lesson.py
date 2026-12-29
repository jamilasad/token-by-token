# %% [markdown]
# # Week 14 · Embeddings
#
# A token number is only a label. A network cannot multiply a label in a useful way.
# This week every token gets a short list of numbers, called an **embedding**.
#
# You build the table of these numbers. Then you train word vectors from nothing.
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
# | Blue | a token number, and the center word |
# | Orange | a number of the embedding table, which training changes |
# | Green | a score or a similarity that comes out |
# | Teal | a real pair of neighbors |
# | Orange-brown, with a cross | a made-up pair |
# | Red | the loss, and a mistake |
#
# Groups of words have no color. The **shape** of a mark and its label show the group.
# The shapes are for you. The model never sees the groups.

# %% [markdown]
# **The stops of this week**
#
# 1. From a number to a vector: one-hot vectors, then the table.
# 2. Meaning from neighbors: context, then skip-gram.
# 3. Reading the space: cosine, neighbors and analogies.
# 4. Inside a language model.
#
# **Ideas you need from earlier weeks**
#
# - **Dot product (week 3):** multiply two lists number by number, then add the results.
# - **Sigmoid (week 7):** turns any number into a chance between 0 and 1.
# - **Gradient descent (weeks 6 and 8):** move each number a little, so the loss gets lower.
# - **Token numbers (week 13):** the tokenizer gives each token a number.

# %%
# CORE: load the libraries and fix the random seed.
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# **Notice:** the seed makes the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, GREEN = "#2747D4", "#C77700", "#17694A"
TEAL, FAKE, RED, GRAY = "#0B8A94", "#B85C00", "#C62F45", "#8A92A6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _n(v, d=2):
    text = f"{v:.{d}f}"
    if text.startswith("-"):
        text = text[1:] if float(text) == 0 else "\u2212" + text[1:]
    return text


def _cells(ax, M, color, x0=0, y0=0, fmt=1, strong=0.45):
    M = np.asarray(M, float)
    top = max(np.abs(M).max(), 1e-9)
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a = 0.06 + strong * abs(M[i, j]) / top
            ax.add_patch(plt.Rectangle((x0 + j, y0 + i), 0.94, 0.94,
                                       fc=(*rgb, a), ec="none"))
            ax.text(x0 + j + 0.47, y0 + i + 0.47, _n(M[i, j], fmt), ha="center",
                    va="center", fontsize=9.5)


def _blank(ax, width, height):
    ax.set_xlim(-0.1, width); ax.set_ylim(height, -0.1)
    ax.set_aspect("equal"); ax.axis("off")


def draw_onehot(words):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.4),
                               gridspec_kw={"width_ratios": [1.3, 1]})
    hot = np.array([[1.0 if w == v else 0.0 for v in words] for w in ["bread", "rice"]])
    _cells(a, hot, BLUE, 1.3, 1, 0)
    for i, w in enumerate(["bread", "rice"]):
        a.text(1.15, 1.47 + i, w, ha="right", va="center")
    for j, w in enumerate(words):
        a.text(1.77 + j, 0.75, w, ha="center", fontsize=8.5)
    _blank(a, 7.4, 3.2); a.set_title("One-hot: long, the 1s never meet")
    for p, w, off in [((0.9, 1.4), "bread", -16), ((1.15, 1.25), "rice", 10)]:
        b.annotate("", xy=p, xytext=(0, 0),
                   arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
        b.annotate(f"{w} ({p[0]}, {p[1]})", p, color=ORANGE,
                   xytext=(off if off > 0 else -95, 4), textcoords="offset points")
    b.set_xlim(-0.6, 2.4); b.set_ylim(-0.1, 1.8); b.set_aspect("equal")
    b.set_title("Dense: short (numbers made up)")
    plt.tight_layout(); plt.show()


def draw_table(table, words):
    fig, ax = plt.subplots(figsize=(5, 3.6))
    _cells(ax, table, ORANGE, 2, 0)
    for i, w in enumerate(words):
        ax.text(0.3, i + 0.47, str(i), ha="center", va="center", color=BLUE,
                fontweight="bold")
        ax.text(1.85, i + 0.47, w, ha="right", va="center")
    _blank(ax, 6.1, 6.1); ax.set_title("The table E: one row for each token")
    plt.show()


def draw_lookup(table, hot, words):
    table, hot = np.asarray(table, float), np.asarray(hot, float)
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    _cells(ax, hot[:, None], BLUE, 1.3, 1, 0)
    _cells(ax, table, ORANGE, 3, 1)
    _cells(ax, hot[:, None] * table, ORANGE, 8.2, 1)
    _cells(ax, (hot @ table)[None, :], ORANGE, 8.2, 7.6)
    for i, w in enumerate(words):
        ax.text(1.15, 1.47 + i, w, ha="right", va="center")
    for x, t in [(1.77, "one-hot"), (5, "table E"), (10.2, "row × its entry")]:
        ax.text(x, 0.6, t, ha="center", fontweight="bold")
    ax.text(8.0, 8.07, "add each column:", ha="right", va="center")
    ax.text(2.67, 4, "×", ha="center", fontsize=15)
    ax.text(7.6, 4, "=", ha="center", fontsize=15)
    _blank(ax, 12.3, 8.7); plt.show()


def draw_tavik():
    fig, ax = plt.subplots(figsize=(10, 2.2))
    words = ["She", "cooked", "the", "tavik", "in", "butter", "and", "the",
             "kitchen", "smelled", "wonderful."]
    x = 0.0
    for w in words:
        width = 0.16 * len(w) + 0.3
        near = w in ("cooked", "butter", "kitchen", "smelled")
        color = BLUE if w == "tavik" else TEAL if near else GRAY
        ax.text(x + width / 2, 0.5, w, ha="center", va="center", fontsize=12,
                color=color, fontweight="bold" if color != GRAY else "normal")
        x += width
    ax.text(x / 2, 1.1, "teal: the neighbors that tell you what a tavik is",
            ha="center", color=TEAL)
    ax.set_xlim(0, x); ax.set_ylim(0, 1.4); ax.axis("off"); plt.show()


def draw_counts(_, rows, cols, row_words, col_words, title):
    M = np.zeros((len(rows), len(cols)))
    where_r = {w: i for i, w in enumerate(rows)}
    where_c = {w: i for i, w in enumerate(cols)}
    for r, c in zip(row_words, col_words):
        if r in where_r and c in where_c:
            M[where_r[r], where_c[c]] += 1
    fig, ax = plt.subplots(figsize=(max(5.5, 0.19 * len(cols) + 1.5),
                                    0.24 * len(rows) + 1.6))
    ax.imshow(M, cmap="Greys", aspect="auto")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=8.5)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=8)
    ax.set_title(title); plt.tight_layout(); plt.show()


def draw_line_counts(lines, rows, cols, title):
    centers = [c for _, c, _ in lines] * 2
    sides = [l for l, _, _ in lines] + [r for _, _, r in lines]
    draw_counts(None, rows, cols, centers, sides, title)


def draw_pair_counts(pairs, vocab, rows, title):
    words = [(vocab[a], vocab[b]) for a, b in pairs.tolist()]
    draw_counts(None, rows, [w for w in vocab if w not in rows],
                [a for a, _ in words], [b for _, b in words], title)


def draw_loss(real_score, fake_score):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.8))
    s = np.array([real_score, fake_score])
    chance = 1 / (1 + np.exp(-s))
    parts = [-np.log(chance[0]), -np.log(1 - chance[1])]
    names = [f"real pair\nscore {_n(s[0], 0)}", f"made-up pair\nscore {_n(s[1], 0)}"]
    for ax, vals, title in [(a, chance, 'chance of "real"'), (b, parts, "loss")]:
        bars = ax.bar(names, vals, width=0.5,
                      color=[TEAL, FAKE] if ax is a else RED)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + 0.25, v, f"{v:.3f}", ha="center", va="bottom")
        ax.set_title(title, color="black" if ax is a else RED)
    a.set_ylim(0, 1.1); b.set_ylim(0, max(parts) * 1.3)
    a.scatter([1], [chance[1] + 0.2], marker="x", s=60, color=FAKE)
    plt.tight_layout(); plt.show()


MARKS = ["o"] * 4 + ["s"] * 4 + ["^"] * 4 + ["D"]


def _labels(ax, V, names, unit, wide=0.036, high=0.085):
    """Writes each name in a free spot near its point, with a thin line to it."""
    boxes = [(x - 0.03 * unit, x + 0.03 * unit, y - 0.03 * unit, y + 0.03 * unit)
             for x, y in V]
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    spots = [(r * np.cos(t), r * np.sin(t))
             for r in np.arange(0.09, 1.6, 0.05)
             for t in np.radians([0, 180, 35, 145, -35, -145, 70, 110, -70, -110])]
    for (x, y), name in zip(V, names):
        if not name:
            continue
        w, h = wide * unit * len(name), high * unit
        for dx, dy in spots:
            tx, ty = x + dx * unit, y + dy * unit
            left = tx if dx >= 0 else tx - w
            box = (left, left + w, ty - h / 2, ty + h / 2)
            inside = box[0] > xlo and box[1] < xhi and box[2] > ylo and box[3] < yhi
            if inside and not any(box[0] < b[1] and b[0] < box[1] and
                                  box[2] < b[3] and b[2] < box[3] for b in boxes):
                break
        boxes.append(box)
        ax.plot([x, tx], [y, ty], color=GRAY, lw=0.6, zorder=1)
        ax.text(left, ty, name, fontsize=8.5, va="center", zorder=4)


def _points(ax, V, words, title):
    V = np.asarray(V, float)[:len(words)]
    lim = np.abs(V).max() * 1.55
    ax.axhline(0, color="#DDDDDD", lw=0.8); ax.axvline(0, color="#DDDDDD", lw=0.8)
    for i in range(len(words)):
        ax.scatter(*V[i], marker=MARKS[i], s=42, color="black", zorder=3)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    _labels(ax, V, words, lim)
    ax.set_title(title, fontsize=10)


def draw_snapshots(snaps, words, titles, per_row=2):
    rows = (len(snaps) + per_row - 1) // per_row
    fig, axes = plt.subplots(rows, per_row, figsize=(5 * per_row, 4.9 * rows))
    for ax, V, t in zip(np.ravel(axes), snaps, titles):
        _points(ax, V, words, t)
    plt.tight_layout(); plt.show()


def draw_curves(curves, title):
    fig, ax = plt.subplots(figsize=(7, 3))
    for name, values, style in curves:
        ax.plot(values, style, color=RED, lw=1.2, label=name)
    ax.set_xlabel("training step"); ax.set_ylabel("loss per pair", color=RED)
    ax.set_title(title); ax.set_ylim(bottom=0); ax.legend(); plt.show()


def draw_mistake(good, bad, words):
    draw_curves([("with made-up pairs", good[1], "-"),
                 ("mistake: none", bad[1], "--")], "The two losses")
    draw_snapshots([bad[0].V.weight.detach().numpy(),
                    good[0].V.weight.detach().numpy()], words,
                   ["mistake: no made-up pairs", "fixed: 1 made-up pair"])


def draw_loss_big(losses, start):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(losses, color=RED, lw=1)
    ax.axhline(start, color=GRAY, ls=":", label="all scores zero")
    ax.set_xlabel("training step"); ax.set_ylabel("loss per pair", color=RED)
    ax.set_title("Skip-gram with 5 made-up pairs"); ax.legend(); plt.show()


def draw_cosine():
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for p, name, lw in [((8, 6), "b twice as long (8, 6)", 1.5),
                        ((3, 4), "a (3, 4)", 2.5), ((4, 3), "b (4, 3)", 2.5)]:
        ax.annotate("", xy=p, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=lw))
        off = {"a (3, 4)": (-30, 6), "b (4, 3)": (8, -10)}.get(name, (-60, 8))
        ax.annotate(name, p, xytext=off, textcoords="offset points")
    ax.text(0.3, 6.3, "cosine 0.96 both times", color=GREEN, fontweight="bold")
    ax.set_xlim(0, 9.5); ax.set_ylim(0, 7); ax.set_aspect("equal")
    ax.set_title("The same angle, a longer arrow"); plt.show()


def draw_neighbors(lists):
    fig, axes = plt.subplots(1, len(lists), figsize=(5 * len(lists), 3.8))
    for ax, (title, pairs) in zip(np.ravel(axes), lists.items()):
        names, vals = [p[0] for p in pairs], [p[1] for p in pairs]
        y = np.arange(len(names))
        ax.barh(y, vals, color=GREEN, height=0.62)
        for i, v in enumerate(vals):
            ax.text(v + (0.03 if v >= 0 else -0.03), i, _n(v), va="center",
                    ha="left" if v >= 0 else "right", color=GREEN, fontsize=9)
        ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
        ax.axvline(0, color="black", lw=0.8); ax.set_xlim(-1.3, 1.3)
        ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_parallelograms(results):
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4.4))
    for ax, (share, V) in zip(axes, results.items()):
        king, queen, man, woman = V
        cross = king - man + woman
        for start, end in [(man, king), (woman, cross)]:
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6))
        ax.plot(*zip(cross, queen), color=RED, ls="--")
        mid = V.mean(axis=0)
        for name, p in zip(["king", "queen", "man", "woman"], V):
            ax.scatter(*p, s=45, color="black", zorder=3)
            out = 1 if p[0] >= mid[0] else -1
            ax.annotate(name, p, textcoords="offset points",
                        xytext=(8 * out, 8 if p[1] >= mid[1] else -14),
                        ha="left" if out > 0 else "right")
        ax.scatter(*cross, marker="X", s=110, color=GREEN, zorder=4)
        every = np.vstack([V, cross])
        c = (every.max(0) + every.min(0)) / 2
        half = (every.max(0) - every.min(0)).max() / 2 * 1.45
        ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal"); ax.set_title(f"Queen Street lines: {share:.0%}")
    plt.tight_layout(); plt.show()


def draw_pca(xy, shown, groups, share):
    shapes = {"animals": "o", "food": "s", "vehicles": "^", "weather": "P",
              "people": "*"}
    fig, ax = plt.subplots(figsize=(8, 6.2))
    for w, (x, y) in zip(shown, xy):
        g = groups.get(w, "people")
        ax.scatter(x, y, marker=shapes[g], color="black", s=70 if g == "people" else 34)
    for name, mark in shapes.items():
        ax.scatter([], [], marker=mark, color="black", label=name)
    ax.margins(0.2); ax.legend(fontsize=9, loc="upper left")
    ax.set_xlim(*ax.get_xlim()); ax.set_ylim(*ax.get_ylim())
    for topic in ["animals", "food", "vehicles", "weather"]:
        ids = [i for i, w in enumerate(shown) if groups.get(w) == topic]
        cx, cy = xy[ids].mean(axis=0)
        ax.text(cx, cy - 0.07, ", ".join(shown[i] for i in ids), fontsize=8,
                ha="right" if cx > 0.3 else "left" if cx < -0.3 else "center")
    names = ["" if w in groups else w for w in shown]
    _labels(ax, xy, names, 0.62, wide=0.03, high=0.075)
    ax.set_xlabel("first direction"); ax.set_ylabel("second direction")
    ax.set_title(f"16 numbers drawn as 2 ({share:.0%} of the spread is visible)")
    plt.show()


def draw_tying():
    fig, ax = plt.subplots(figsize=(8, 4))
    boxes = [(3.4, "output matrix: one vector for each token", ORANGE),
             (2.2, "all the other layers", GRAY),
             (1.0, "embedding table: one row for each token", ORANGE)]
    for y, text, c in boxes:
        ax.add_patch(plt.Rectangle((1, y), 6, 0.8, fc="white", ec=c, lw=2.2))
        ax.text(4, y + 0.4, text, ha="center", va="center")
    ax.plot([7, 7.7, 7.7, 7], [1.4, 1.4, 3.8, 3.8], color=ORANGE, lw=2)
    ax.text(7.85, 2.6, "the same matrix:\nweight tying", va="center", color=ORANGE)
    ax.text(4, 0.45, "token numbers come in", ha="center", color=BLUE)
    ax.text(4, 4.6, "one score for each token comes out", ha="center", color=GREEN)
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 5); ax.axis("off"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One-hot vectors, and what is wrong with them
#
# **Why now:** last week the tokenizer gave numbers that are only labels. A network multiplies and adds.
#
# A **one-hot vector** is all zeros with a single 1. The 1 stands at the token's number.
#
# **Decide first.** "bread" is [0, 0, 1, 0, 0, 0] and "rice" is [0, 0, 0, 1, 0, 0].
# What is the dot product of "bread" and "rice"? And of "bread" and "bus"?

# %%
# CORE: six words, and their one-hot vectors as rows.
words6 = ["cat", "dog", "bread", "rice", "car", "bus"]
I = torch.eye(6)
bread, rice, bus = I[2], I[3], I[5]
print("bread:", bread.tolist())
print("bread . rice =", (bread @ rice).item(), "   bread . bus =", (bread @ bus).item())

# %%
# CORE: every one-hot vector with every other one.
print("one-hot dot products:\n", I @ I.T)

# %% [markdown]
# **Notice:** every pair of different words gives 0. "bread" is as unlike "rice" as it is unlike "bus".
#
# The second fault is size. With 50,000 tokens, each vector has 50,000 entries.
#
# A **dense vector** is short, and all its entries can be used. Two dense vectors can be alike.

# %%
# PICTURE: a row of zeros with one 1, beside two short dense vectors.
draw_onehot(words6)

# %% [markdown]
# **Notice:** we do not choose the numbers of dense vectors. They start random, and training changes them.
#
# ## 2. The embedding table is a lookup
#
# **Why now:** dense vectors need a home. The table holds one row for each token.
#
# The table is called E. It has V rows (the vocabulary size) and d columns.
#
# Here are six rows of four random numbers, the same ones as on the lesson page.

# %%
# CORE: the table E, as in a model before training.
table = [[0.1, -1.1, -1.7, -0.7], [0.1, 0.0, 0.8, -0.3], [-0.1, -0.1, 1.5, 0.2],
         [1.0, 1.1, 1.3, -0.2], [1.2, -1.1, 1.1, 0.5], [0.4, 0.5, -0.8, 0.2]]
emb = nn.Embedding(num_embeddings=6, embedding_dim=4)
emb.weight.data = torch.tensor(table)
print("table:", tuple(emb.weight.shape))

# %% [markdown]
# **Notice:** `nn.Embedding` keeps the table in `.weight`.

# %%
# PICTURE: the table. Blue: token numbers. Orange: numbers that training changes.
draw_table(table, words6)

# %% [markdown]
# Before the code, read what each line does.
#
# | Code | What it does | Shape |
# |---|---|---|
# | `emb = nn.Embedding(6, 4)` | The table E. | (6, 4) |
# | `ids = torch.tensor([2, 0, 2])` | Token numbers: bread, cat, bread. | (3,) |
# | `a = emb(ids)` | Takes rows 2, 0 and 2. | (3, 4) |
# | `b = one_hot @ emb.weight` | The slow way: one-hot vectors times the table. | (3, 4) |
# | `torch.allclose(a, b)` | Are the two results the same? | True or False |

# %%
# CORE: the lookup.
ids = torch.tensor([2, 0, 2])                  # bread, cat, bread
a = emb(ids)
print("ids:", tuple(ids.shape), "  result:", tuple(a.shape))
print(a.detach())

# %% [markdown]
# **Notice:** rows 1 and 3 of the result are identical. The same token always gets the same vector.

# %%
# CORE: the long way, through one-hot vectors.
one_hot = F.one_hot(ids, num_classes=6).float()
b = one_hot @ emb.weight
print(one_hot)
print("one-hot product equals lookup:", torch.allclose(a, b))

# %%
# CORE: both ways for "bread" alone.
print("lookup, row 2  :", emb.weight[2].detach())
print("one-hot product:", (bread @ emb.weight).detach())

# %% [markdown]
# **Notice:** both lines print the same row.

# %%
# PICTURE: the long way for "bread". Five rows become zero, and one stays.
draw_lookup(table, bread, words6)

# %% [markdown]
# The product needs 24 multiplications to find what already stood in row 2. So software does the lookup.
#
# The matrix view still matters. The table is an ordinary weight matrix, so backpropagation needs no new rule.
#
# **Decide first.** The batch holds only "bread" and "cat". Which rows of the table get a gradient?

# %%
# CORE: a made-up loss, only to see which rows get a gradient.
loss = emb(ids).pow(2).sum()
loss.backward()
for w, g in zip(words6, emb.weight.grad.abs().sum(dim=1)):
    print(f"{w:>6}  size of gradient {g.item():.2f}")

# %% [markdown]
# **Notice:** only rows that were looked up get a gradient. A token never seen in training keeps its random row.
#
# ## 3. Where meaning comes from: context
#
# **Why now:** the rows start as random numbers. Something must say where they should go.
#
# **Decide first.** "She cooked the tavik in butter and the kitchen smelled wonderful."
# The word tavik is made up. What kind of thing is a tavik?

# %%
# PICTURE: the made-up word and its neighbors.
draw_tavik()

# %% [markdown]
# It is something to eat. Its neighbors gave it away. A model can learn from neighbors in the same way.
#
# The **distributional hypothesis** comes from linguists of the 1950s.
# Words in similar contexts tend to have similar meanings.
#
# This signal needs no labels. Each word's vector must help to predict the words around it.
#
# "bread" and "rice" have similar neighbors, so their vectors move to similar places.
#
# ## 4. Skip-gram with negative sampling
#
# **Why now:** "similar neighbors" must become a loss that gradient descent can lower.
#
# word2vec (Mikolov and colleagues at Google, 2013) made this method famous.
#
# The **center word** is the word we look at. Its **context words** are the neighbors inside a **window**.
#
# ### A small corpus
#
# Our first corpus has 900 lines of three words: neighbor, center, neighbor.
# The center words are 4 animals, 4 foods, 4 vehicles and "chicken".

# %%
# CORE: the center words of each group, and the neighbor words of each group.
animals = ["cat", "dog", "horse", "cow"]
foods = ["bread", "rice", "soup", "apple"]
vehicles = ["car", "bus", "train", "truck"]
nouns = animals + foods + vehicles + ["chicken"]
near = [["sleeps", "runs", "eats", "barn"], ["cooks", "smells", "tastes", "kitchen"],
        ["stops", "drives", "brakes", "road"]]
small_context = [w for g in near for w in g]

# %% [markdown]
# "chicken" is special. Half of its lines use animal neighbors, and half use food neighbors.
# About one neighbor in 20 comes from a wrong group.

# %%
# CORE: one function makes all 900 lines.
def make_lines(n=900):
    r = np.random.default_rng(1)
    out = []
    for _ in range(n):
        w = str(r.choice(nouns))
        g = int(r.integers(2)) if w == "chicken" else nouns.index(w) // 4

        def neighbor():                            # 7% of the time: a random group
            group = int(r.integers(3)) if r.random() < 0.07 else g
            return str(r.choice(near[group]))

        out.append((neighbor(), w, neighbor()))
    return out

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `default_rng(1)` | A random generator with its own seed. |
# | `w = str(r.choice(nouns))` | Picks the center word. |
# | `g = ...` | The group of its neighbors. "chicken" gets animals or food. |
# | `neighbor()` | Picks one neighbor word from that group, sometimes from another. |

# %%
# CORE: build the lines and look at a few.
lines = make_lines()
for line in lines[:3]:
    print(*line)
print("lines:", len(lines), "  with chicken in the middle:",
      sum(line[1] == "chicken" for line in lines))

# %%
# PICTURE: how often each center word (row) stands beside each neighbor (column).
draw_line_counts(lines, nouns, small_context, "The data: darker means more often")

# %% [markdown]
# **Notice:** three dark blocks, and the row of "chicken" covers two of them.
#
# ### From lines to pairs
#
# Each training example is a pair: (center word, context word).
#
# **Decide first.** The text is "rain falls softly now". The center word is "falls".
# The window is one word to each side. Which pairs does it give?

# %%
# CORE: every word with each neighbor at most `window` positions away.
def make_pairs(sentences, stoi, window=2):
    pairs = []
    for s in sentences:
        for i, c in enumerate(s):
            for j in range(max(0, i - window), min(len(s), i + window + 1)):
                if j != i:
                    pairs.append((stoi[c], stoi[s[j]]))
    return torch.tensor(pairs)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `for i, c in enumerate(s)` | Each word takes a turn as the center. |
# | `range(...)` | The positions inside the window, without leaving the sentence. |
# | `pairs.append(...)` | Stores the token numbers of center and neighbor. |

# %%
# CORE: the pairs of one short text.
text = "rain falls softly now".split()
number = {w: i for i, w in enumerate(text)}
for c, o in make_pairs([text], number, window=1).tolist():
    if text[c] == "falls":
        print((text[c], text[o]))

# %% [markdown]
# **Notice:** the two pairs are (falls, rain) and (falls, softly).

# %%
# CORE: the pairs of the small corpus, one for each neighbor of each center word.
small_words = nouns + small_context
small_stoi = {w: i for i, w in enumerate(small_words)}
small_pairs = torch.tensor([(small_stoi[c], small_stoi[o])
                            for left, c, right in lines for o in (left, right)])
print("words:", len(small_words), "  training pairs:", tuple(small_pairs.shape))

# %% [markdown]
# ### Real or made up?
#
# Every word has two vectors. **v** is used when it is the center word. **u** is used when it is a neighbor.
#
# The **score** of a pair is the dot product of v and u.
#
# A softmax over all V words would need V dot products for every pair. That is too slow.
#
# So we ask an easier question: is this a real pair, or one I made up?
#
# For each real pair we draw k random words. They are the **negatives**, or made-up pairs.
#
# The sigmoid turns a score into the chance of "real".
#
# **Check the worked example.** A real pair has the score 2. A made-up pair has the score −1.

# %%
# CORE: the loss by hand. logsigmoid(s) is ln of sigmoid(s).
real, fake = torch.tensor(2.0), torch.tensor(-1.0)
part_real = -F.logsigmoid(real)
part_fake = -F.logsigmoid(-fake)               # "not real" for the made-up pair
p_real, p_fake = torch.sigmoid(real), torch.sigmoid(fake)
print(f"sigmoid(2) = {p_real:.3f}   sigmoid(-1) = {p_fake:.3f}")
print(f"loss = {part_real:.3f} + {part_fake:.3f} = {part_real + part_fake:.3f}")

# %%
# PICTURE: the two chances, and the two parts of the loss.
draw_loss(2.0, -1.0)

# %% [markdown]
# **Notice:** training lowers the loss. It pulls the center word toward the real neighbor and away from the made-up one.
#
# In words: minus the log of the chance "real" for the real pair.
# Then add minus the log of "not real" for each made-up pair.
# The center word is c, the real neighbor o, and the random words n.
#
# $$L = -\log \sigma(v_c \cdot u_o) - \sum_{i=1}^{k} \log \sigma(-v_c \cdot u_{n_i})$$
#
# This works because σ(−z) = 1 − σ(z): the chance of "not real".
#
# **Check:** a real pair has the score 0, and there are no negatives. What is the loss?

# %%
# CORE: the loss of one real pair with the score 0.
print(f"-ln sigmoid(0) = {-F.logsigmoid(torch.tensor(0.0)):.3f}")

# %% [markdown]
# Before the code of the model, read what each line does.
#
# | Code | What it does | Shape |
# |---|---|---|
# | `v = self.V(center)` | The center vectors. | (batch, d) |
# | `pos = (v * self.U(context)).sum(-1)` | Scores of the real pairs. | (batch,) |
# | `neg = (self.U(negatives) @ v.unsqueeze(-1)).squeeze(-1)` | Scores of the made-up pairs. | (batch, k) |
# | `return loss.mean()` | −log σ of real scores, and of made-up scores with a minus sign. Then the average. | one number |

# %%
# CORE: the model. Two tables, V and U.
class SkipGram(nn.Module):
    def __init__(self, vocab_size, d):
        super().__init__()
        self.V = nn.Embedding(vocab_size, d)          # vectors for words as centers
        self.U = nn.Embedding(vocab_size, d)          # vectors for words as contexts
        nn.init.normal_(self.V.weight, std=0.1)
        nn.init.normal_(self.U.weight, std=0.1)

    def forward(self, center, context, negatives):
        v = self.V(center)                            # (batch, d)
        pos = (v * self.U(context)).sum(-1)           # (batch,)
        loss = -F.logsigmoid(pos)
        if negatives.shape[1] > 0:
            neg = (self.U(negatives) @ v.unsqueeze(-1)).squeeze(-1)    # (batch, k)
            loss = loss - F.logsigmoid(-neg).sum(-1)
        return loss.mean()

# %% [markdown]
# Words that are very frequent, such as "the", tell little. We leave them out.
# word2vec skipped very frequent words at random.
#
# Negatives are drawn in proportion to count to the power 0.75. word2vec did this.

# %%
# CORE: the chance of each word to be drawn as a negative.
def negative_chances(pairs, n_words):
    counts = torch.bincount(pairs[:, 1], minlength=n_words).float()
    return counts.pow(0.75) / counts.pow(0.75).sum()

small_data = (small_pairs, negative_chances(small_pairs, len(small_words)),
              len(small_words))

# %%
# CORE: training. `data` holds the pairs, the chances and the number of words.
def train(data, k, d=16, steps=1500, batch=512, seed=0, lr=0.01):
    pairs, p_neg, n_words = data
    torch.manual_seed(seed)
    model = SkipGram(n_words, d)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        b = pairs[torch.randint(len(pairs), (batch,))]
        if k:
            negs = torch.multinomial(p_neg, batch * k, replacement=True).view(batch, k)
        else:
            negs = torch.empty(batch, 0, dtype=torch.long)
        loss = model(b[:, 0], b[:, 1], negs)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.manual_seed(seed)` | The same seed gives the same run. |
# | `b = pairs[torch.randint(...)]` | A random batch of real pairs. |
# | `torch.multinomial(...)` | Draws k made-up neighbors for each pair. |
# | `zero_grad`, `backward`, `step` | Clear the old gradient, compute the new one, move the numbers. |
#
# To judge the result we compare directions. The **cosine similarity** is 1 for the same direction.
# It is 0 at a right angle, and −1 for opposite directions. Section 5 explains it.

# %%
# CORE: divide each center vector by its length.
def unit_vectors(m):
    return F.normalize(m.V.weight.detach(), dim=1)

# %%
# CORE: average similarity inside a group, and between different groups.
def group_similarity(m, groups):
    E = unit_vectors(m)
    ids = [i for g in groups for i in g]
    label = torch.tensor([n for n, g in enumerate(groups) for _ in g])
    C = E[ids] @ E[ids].T
    same = label[:, None] == label[None, :]
    inside = same & ~torch.eye(len(ids), dtype=torch.bool)
    return C[inside].mean().item(), C[~same].mean().item()

# %% [markdown]
# **Notice:** "chicken" is left out of both averages, because it belongs to two groups.
#
# The model gets 2 numbers per word, so we can draw each word as a point.
# We stop at four moments. Each run uses the same seed, so a longer run continues a shorter one.

# %%
# CORE: train with 1 made-up pair for each real pair.
small_groups = [range(0, 4), range(4, 8), range(8, 12)]
settings = dict(d=2, batch=50, seed=9, lr=0.02)       # the same as {"d": 2, "batch": 50, "seed": 9, "lr": 0.02}
runs = {n: train(small_data, k=1, steps=n // 50, **settings) for n in
        [0, 2000, 20000, 60000]}
for n, (m, l) in runs.items():
    inside, between = group_similarity(m, small_groups)
    last = f"{np.mean(l[-20:]):.2f}" if l else "  - "
    print(f"{n:6d} pairs  loss {last}  inside {inside:5.2f}  between {between:5.2f}")

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `steps=n // 50` | Each step uses 50 pairs, so n pairs take n / 50 steps. |
# | `np.mean(l[-20:])` | The average loss of the last 20 steps. |
#
# Zero pairs means a model before training.
#
# **Decide first.** "chicken" stands half of the time with animals and half with food. Where will it settle?

# %%
# PICTURE: the 13 vectors at four moments. Circle animals, square food,
# triangle vehicles, diamond chicken.
draw_snapshots([m.V.weight.detach().numpy() for m, _ in runs.values()], nouns,
               [f"after {n:,} pairs" for n in runs])

# %% [markdown]
# Thirteen random points become three arms. "chicken" points between the animals and the food.
# Here it ends much nearer to the animals. One vector must serve both uses.
# Week 17 starts from this problem.
#
# With only 2 numbers, another seed can place "chicken" much nearer to one side.
#
# The loss stays near 1. A random word is sometimes a true neighbor, and many neighbors fit.
#
# ### The mistake: no made-up pairs
#
# Now every term of the loss says "make this score larger".
#
# **Decide first.** What is the cheapest way for the model to make every score large?

# %%
# CORE: the same training with k = 0.
broken = {n: train(small_data, k=0, steps=n // 50, **settings) for n in
          [2000, 6000, 20000, 60000]}
for n, (m, l) in broken.items():
    inside, between = group_similarity(m, small_groups)
    print(f"{n:6d} pairs  loss {np.mean(l[-20:]):.2f}  inside {inside:5.2f}  "
          f"between {between:5.2f}")

# %% [markdown]
# **Notice:** the loss falls toward 0, and the similarity between groups rises. The perfect loss is the mistake.
#
# The cheapest answer is one long vector for all words. Here the model moves toward it.
# The animals and the food fold together.

# %%
# PICTURE: loss with and without made-up pairs, then the vectors of both runs.
draw_mistake(runs[60000], broken[60000], nouns)

# %%
# CORE: the fix, side by side.
for name, m in [("0 negatives", broken[60000][0]), ("1 negative ", runs[60000][0])]:
    print(name, f" between groups: {group_similarity(m, small_groups)[1]:.2f}")

# %% [markdown]
# The lesson page gets 0.97, −0.18 and 0.69 from its own JavaScript run.
# Our numbers differ a little, because the random numbers are different.
#
# ### A bigger corpus, with 16 numbers per word
#
# **Why now:** real vectors have many numbers. Here are more topics and 6,000 sentences.
#
# Each sentence comes from a template. The model sees only the sentences, never the topic names.

# %%
# CORE: four topics, each with five nouns and three templates.
topics = {
    "animals": {"nouns": ["cat", "dog", "horse", "cow", "sheep"],
                "lines": ["the {n} sleeps in the barn", "a {n} eats fresh grass",
                          "the hungry {n} runs to the farmer"]},
    "food": {"nouns": ["bread", "rice", "soup", "apple", "cheese"],
             "lines": ["we cook the {n} for dinner", "a fresh {n} tastes sweet",
                       "the {n} smells good in the kitchen"]},
    "vehicles": {"nouns": ["car", "bus", "train", "truck", "tram"],
                 "lines": ["the {n} stops at the station",
                           "a fast {n} drives down the road",
                           "the driver parks the {n} at night"]},
    "weather": {"nouns": ["rain", "snow", "wind", "storm", "fog"],
                "lines": ["the {n} covers the hills at night",
                          "a cold {n} came from the north",
                          "the {n} falls on the roof"]},
}

# %% [markdown]
# **Notice:** this cell is only data.

# %%
# CORE: eight words for people. Each has a pronoun.
royal = {"king": ("he", "his"), "queen": ("she", "her"),
         "prince": ("he", "his"), "princess": ("she", "her")}
common = {"man": ("he", "his"), "woman": ("she", "her"),
          "boy": ("he", "his"), "girl": ("she", "her")}

# %% [markdown]
# Royal people go with "palace" and "crown". Others go with "market" and "basket".

# %%
# CORE: one function writes the sentences.
rng = np.random.default_rng(0)

def make_corpus(n):
    out = []
    names = list(topics)
    for _ in range(n):
        if rng.random() < 0.6:
            t = topics[names[rng.integers(4)]]
            out.append(str(rng.choice(t["lines"])).format(n=rng.choice(t["nouns"])))
        else:
            group, place, thing = ((royal, "palace", "crown") if rng.random() < 0.5
                                   else (common, "market", "basket"))
            who = str(rng.choice(list(group)))
            sub, pos = group[who]
            young = "young" if who in ("prince", "princess", "boy", "girl") else "old"
            line = [f"{young} {who} said {sub} left {place}",
                    f"{sub} is {who} of {place}",
                    f"{who} lost {pos} {thing}"][rng.integers(3)]
            out.append(line)
    return out

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `rng.random() < 0.6` | 6 of 10 sentences come from a topic. |
# | the `if` branch | Fills a template with a noun of the topic. |
# | the `else` branch | Writes a sentence about a royal or an ordinary person. |

# %%
# CORE: 6,000 sentences.
corpus = make_corpus(6000)
print(*corpus[:6], sep="\n")

# %% [markdown]
# "king", "queen", "man" and "woman" differ in two independent ways: he or she, palace or market.
#
# We drop the most common function words. They occur next to everything.

# %%
# CORE: from text to token numbers.
stop = {"the", "a", "of", "in", "to", "at", "is", "on", "we", "for", "from", "down"}
sents = [[w for w in line.split() if w not in stop] for line in corpus]
counts = Counter(w for s in sents for w in s)
vocab = [w for w, _ in counts.most_common()]
stoi = {w: i for i, w in enumerate(vocab)}
print(len(vocab), "words in the vocabulary;", "most common:", counts.most_common(5))

# %%
# CORE: the words we look at from here on: the 20 nouns, then the 8 people.
topic_of = {n: t for t, d in topics.items() for n in d["nouns"]}      # each noun with its topic
shown = list(topic_of) + list(royal) + list(common)

# %%
# PICTURE: which words stand near each noun and person (window of 2).
draw_pair_counts(make_pairs(sents, stoi), vocab, shown,
                 "The bigger corpus: word (row) beside word (column)")

# %% [markdown]
# **Notice:** each topic has its own dark columns.

# %%
# CORE: training pairs with a window of 2.
print([(vocab[a], vocab[b]) for a, b in
       make_pairs([["hungry", "cat", "runs", "farmer"]], stoi, window=1).tolist()])
pairs = make_pairs(sents, stoi)
print("training pairs:", tuple(pairs.shape))

# %%
# CORE: how the power 0.75 changes the chances.
freq = torch.tensor([counts[w] for w in vocab], dtype=torch.float)
p_raw = freq / freq.sum()
p_neg = freq.pow(0.75) / freq.pow(0.75).sum()
for w in [vocab[0], vocab[-1]]:
    print(f"{w:>8}: share of text {p_raw[stoi[w]]:.4f}   "
          f"chance as a negative {p_neg[stoi[w]]:.4f}")

# %% [markdown]
# **Notice:** the rare word gets a larger chance than its share of the text.

# %%
# CORE: train with 5 made-up pairs for each real pair.
data = (pairs, p_neg, len(vocab))
model, losses = train(data, k=5)
print(f"loss: {losses[0]:.2f} at the start, {np.mean(losses[-50:]):.2f} at the end")

# %% [markdown]
# At the start all scores are near 0. Each of the 6 terms is then −ln 0.5 = 0.69, and 6 × 0.69 = 4.16.

# %%
# PICTURE: the loss. It flattens well above 0.
draw_loss_big(losses, 6 * np.log(2))

# %% [markdown]
# The loss cannot reach 0. The loss is not what we care about. The vectors are.
#
# Now remove the made-up pairs. We ask each model two questions.
# Does it call a real pair real? Does it call two random words real?

# %%
# CORE: the chance "real" that a model gives to pairs, on average.
@torch.no_grad()
def probability_real(m, some_pairs):
    scores = (m.V(some_pairs[:, 0]) * m.U(some_pairs[:, 1])).sum(-1)
    return torch.sigmoid(scores).mean().item()

# %%
# CORE: train without negatives, then ask both models.
no_negatives, losses0 = train(data, k=0)
made_up = torch.randint(len(vocab), (20000, 2))
for name, m, l in [("5 negatives", model, losses),
                   ("0 negatives", no_negatives, losses0)]:
    print(f"{name}: final loss {np.mean(l[-50:]):.4f}  "
          f"real called real {probability_real(m, pairs):.2f}  "
          f"random called real {probability_real(m, made_up):.2f}")

# %%
# CORE: similarity inside and between the four topics, for both models.
big_groups = [[stoi[w] for w in t["nouns"]] for t in topics.values()]
for name, m in [("5 negatives", model), ("0 negatives", no_negatives)]:
    inside, between = group_similarity(m, big_groups)
    print(f"{name}: inside a topic {inside:.2f}   between topics {between:.2f}")

# %% [markdown]
# Without made-up pairs the loss is almost 0. The model believes many random pairs too.
#
# Here the topics do not fold together as before. They share few words, and there are 16 numbers.
# The damage shows among the words for people, as you see in section 5.
# A low loss means nothing if the task is too easy.
#
# ## 5. Cosine similarity and nearest neighbors
#
# **Why now:** the vectors are trained. We need a way to compare two of them.
#
# The dot product mixes direction and length. Length depends partly on how often a word occurs.
#
# **Cosine similarity** is the dot product divided by both lengths. So only the direction counts.
#
# **Decide first.** We make b twice as long. What happens to the cosine of a and b?

# %%
# CORE: a = (3, 4) and b = (4, 3), then b twice as long.
a = np.array([3.0, 4.0])
for b in [np.array([4.0, 3.0]), np.array([8.0, 6.0])]:
    dot, la, lb = a @ b, np.linalg.norm(a), np.linalg.norm(b)
    print(f"a . b = {dot:.0f}   lengths {la:.0f} and {lb:.0f}   "
          f"cosine {dot / (la * lb):.2f}")

# %%
# PICTURE: the three arrows.
draw_cosine()

# %% [markdown]
# **Notice:** the dot product doubles from 24 to 48. The cosine stays 0.96.
#
# $$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$$
#
# The two bars mean "the length of". The **nearest neighbors** of a word have the highest cosine with it.

# %%
# CORE: the n words most similar to one word.
def neighbors(m, word, words, n=5):
    E = unit_vectors(m)[:len(words)]
    sims = E @ E[words.index(word)]                   # cosine with every word
    order = sims.argsort(descending=True).tolist()
    return [(words[i], round(sims[i].item(), 2))
            for i in order if words[i] != word][:n]

# %%
# CORE: "bread" and "chicken" in the small model, after training.
trained, fresh = runs[60000][0], runs[0][0]
for w in ["bread", "chicken"]:
    found = neighbors(trained, w, nouns)
    print(f"{w:>8}:", "  ".join(f"{x} {s:.2f}" for x, s in found))

# %%
# PICTURE: all other twelve words, in order of similarity.
draw_neighbors({w: neighbors(trained, w, nouns, 12) for w in ["bread", "chicken"]})

# %% [markdown]
# **Notice:** "bread" has close food neighbors, then a drop. "chicken" has the animals first and food words after them.

# %%
# CORE: before training, random vectors have neighbors too.
print("bread, before training:", neighbors(fresh, "bread", nouns, 3))

# %% [markdown]
# **Notice:** these neighbors mean nothing. A high cosine alone proves nothing about training.
#
# In 2 dimensions there is little room, so unrelated words can look similar by accident.
# With hundreds of dimensions, thousands of groups can stand nearly at right angles.
#
# Now the same question for the bigger model, with 16 numbers.

# %%
# CORE: neighbors in the bigger model.
for w in ["cat", "bread", "bus", "snow", "queen"]:
    print(f"{w:>6}:", "  ".join(f"{x} {s:.2f}" for x, s in neighbors(model, w, vocab)))

# %% [markdown]
# No one told the model about topics, and yet neighbors share one. Compare with an untrained model.

# %%
# CORE: the same question before training.
torch.manual_seed(0)
untrained = SkipGram(len(vocab), 16)
for w in ["cat", "bread"]:
    print(f"{w:>6}:",
          "  ".join(f"{x} {s:.2f}" for x, s in neighbors(untrained, w, vocab)))

# %%
# CORE: the words for people, with and without made-up pairs.
for name, m in [("5 negatives", model), ("0 negatives", no_negatives)]:
    print(f"{name}   queen:",
          "  ".join(f"{x} {s:.2f}" for x, s in neighbors(m, "queen", vocab)))

# %% [markdown]
# Without made-up pairs, several words for people get nearly the same direction.
# Nothing in the loss asked for a difference.
#
# ## 6. Analogies, and their limits
#
# **Why now:** if directions carry meaning, steps between words should mean something too.
#
# Take the step from "man" to "king". Put the same step on "woman". Do you land on "queen"?
#
# ### Four words, and a second meaning
#
# A new small corpus: each of four words has one neighbor about "he or she" and one about the place.
# One neighbor in five is random.
#
# Some lines with "queen" can be about a road called Queen Street. Their neighbors are "street" and "market".

# %%
# CORE: the two facts about each word, and the neighbors that show each fact.
facts = {"king": ("he", "palace"), "queen": ("she", "palace"),
         "man": ("he", "street"), "woman": ("she", "street")}
shows = {"he": ["he", "his"], "she": ["she", "her"],
         "palace": ["crown", "throne"], "street": ["street", "market"]}
four = list(facts)
four_words = four + [w for pair in shows.values() for w in pair]

# %% [markdown]
# **Notice:** the first four numbers belong to the four words.

# %%
# CORE: 1,000 lines. `share` is the part of "queen" lines about Queen Street.
def queen_lines(share, n=1000):
    r = np.random.default_rng(2)
    out = []
    for _ in range(n):
        w = str(r.choice(four))
        road = w == "queen" and r.random() < share

        def neighbor(fact):
            if r.random() < 0.2:
                fact = str(r.choice(list(shows)))
            return str(r.choice(shows[fact]))

        first, second = ("street", "street") if road else facts[w]
        out.append((neighbor(first), w, neighbor(second)))
    return out

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `road = ...` | Is this line about the road? Only "queen" lines can be. |
# | `neighbor(fact)` | A word that shows the fact. One time in five, a random fact. |
# | `first, second = ...` | A road line has two street neighbors. |

# %%
# PICTURE: the data with no road lines, and with many.
for share in [0.0, 0.9]:
    title = f"Queen Street: {share:.0%}"
    draw_line_counts(queen_lines(share), four, four_words[4:], title)

# %% [markdown]
# **Notice:** at 90%, the row of "queen" looks like the street words.
#
# **Decide first.** 30 of 100 "queen" lines are about the road. What happens to the landing point?

# %%
# CORE: train on one of these corpora and return the four vectors.
def four_vectors(share):
    stoi4 = {w: i for i, w in enumerate(four_words)}
    p4 = torch.tensor([(stoi4[c], stoi4[o]) for left, c, right in queen_lines(share)
                       for o in (left, right)])
    m, _ = train((p4, negative_chances(p4, len(four_words)), len(four_words)),
                 k=1, d=2, steps=400, batch=50, seed=1, lr=0.03)
    return m.V.weight.detach()[:4].numpy()

# %% [markdown]
# **Notice:** it is the same `train` as before, with 2 numbers per word.

# %%
# CORE: how far is king - man + woman from queen?
results = {share: four_vectors(share) for share in [0.0, 0.3, 0.6, 0.9]}
for share, (king, queen, man, woman) in results.items():
    miss = np.linalg.norm(king - man + woman - queen)
    step = np.linalg.norm(king - man)
    print(f"Queen Street {share:4.0%}:  miss {miss:.2f}   step man to king {step:.2f}")

# %%
# PICTURE: the parallelogram. The green cross is king - man + woman.
draw_parallelograms({s: results[s] for s in [0.0, 0.6, 0.9]})

# %% [markdown]
# **Notice:** the miss grows with the share of road lines. An analogy breaks when one word has two uses.
#
# With only four words, "which word is nearest" is no real test. So we report the distance.
#
# ### Analogies in the bigger model
#
# The usual test asks for the word closest to b − a + c. It **leaves out** the three question words.
# We report both versions.

# %%
# CORE: the closest words to b - a + c.
def analogy(m, a, b, c, exclude=True, n=3):
    E = unit_vectors(m)
    target = F.normalize(E[stoi[b]] - E[stoi[a]] + E[stoi[c]], dim=0)
    order = (E @ target).argsort(descending=True).tolist()
    return [vocab[i] for i in order
            if not (exclude and vocab[i] in (a, b, c))][:n]

# %%
# CORE: four questions, with and without the question words.
for a, b, c in [("man", "king", "woman"), ("king", "queen", "prince"),
                ("boy", "prince", "girl"), ("cat", "bread", "dog")]:
    print(f"{a} -> {b}, {c} -> ?")
    print("   excluding   :", analogy(model, a, b, c))
    print("   allowing all:", analogy(model, a, b, c, exclude=False))

# %% [markdown]
# Read all four questions, not only the ones that look good.

# %%
# CORE: was one success luck? Train with four seeds and count.
tests = [("man", "king", "woman", "queen"), ("woman", "queen", "man", "king"),
         ("boy", "prince", "girl", "princess"), ("king", "queen", "prince", "princess")]
hits = {t: 0 for t in tests}
for seed in range(4):
    m, _ = train(data, k=5, steps=600, seed=seed)
    for t in tests:
        hits[t] += analogy(m, *t[:3])[0] == t[3]
for t, h in hits.items():
    print(f"{t[0]:>5} -> {t[1]:<6}  {t[2]:>6} -> {t[3]:<9} correct in {h} of 4 runs")

# %% [markdown]
# Three cautions about analogies:
#
# - The usual test leaves out the three question words.
# - It works best for regular, frequent differences.
# - Here we built the corpus from independent differences. Real text is messier.
#
# ### A picture of 16 numbers
#
# **Principal component analysis** (PCA) finds the two directions where the points spread most.
# Then it draws each point along these two.
#
# The directions come from `np.linalg.svd`. Week 30 explains this tool. Here we only use the two directions it finds.

# %%
# CORE: PCA with NumPy's singular value decomposition.
def pca_2d(X):
    X = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    explained = S ** 2 / (S ** 2).sum()
    return X @ Vt[:2].T, explained[:2].sum()

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `X - X.mean(axis=0)` | Moves the center of the points to zero. |
# | `np.linalg.svd` | Splits the table into directions. The rows of `Vt` are sorted by spread. |
# | `explained` | The part of the spread that each direction holds. |
# | `X @ Vt[:2].T` | Each point along the first two directions. |

# %%
# CORE: two numbers for each noun and person.
xy, share = pca_2d(unit_vectors(model)[[stoi[w] for w in shown]].numpy())
print("points:", xy.shape, "  visible part of the spread:", round(float(share), 2))

# %%
# PICTURE: shapes show the topics. The names of the people are written.
draw_pca(xy, shown, topic_of, share)

# %% [markdown]
# The topics form clusters, from neighbors alone.
#
# Look at the people. The step from an ordinary word to its royal partner is nearly the same each time.
# So is the step from a "he" word to its "she" partner. That is the parallelogram.
#
# A flat picture hides part of the spread. Two points that overlap here may be far apart in 16 dimensions.
# Check with cosine similarity before you conclude anything from a plot.
#
# ## 7. Embeddings inside a language model
#
# **Why now:** large models do not use word2vec vectors, but they use this table.
#
# The table starts random. It is trained with all the other layers, on next-token prediction.
#
# At the output, a second matrix gives one score for each token.
# Each score is a dot product with one vector for that token.
#
# The two matrices can be shared. This is **weight tying**.

# %%
# PICTURE: the table at the bottom, the same size of matrix at the top.
draw_tying()

# %%
# CORE: the size of a real table. An example: 50,000 tokens, 768 numbers each.
print(f"{50000 * 768:,} numbers = {50000 * 768 / 1e6:.1f} million")

# %%
# CORE: a tiny model with an input table and an output matrix.
class TinyHead(nn.Module):
    def __init__(self, vocab_size, d, tie):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        self.out = nn.Linear(d, vocab_size, bias=False)
        if tie:
            self.out.weight = self.embed.weight      # one matrix, two jobs

# %%
# CORE: count the parameters, without and with weight tying.
for tie in [False, True]:
    n = sum(p.numel() for p in TinyHead(50000, 768, tie).parameters())
    print(f"tied = {tie!s:5}   parameters: {n:,}")

# %% [markdown]
# **Notice:** tying saves 38.4 million parameters.
#
# ### What the space records
#
# - **Opposites are close.** "hot" and "cold" have the same neighbors.
# - **Frequency leaves a mark** on the vectors.
# - **Prejudice in the text is recorded** too.
# - **One coordinate alone rarely means anything.** Directions matter.
#
# The table records how tokens are used. That is not the same as what they mean.
#
# ## Recap: the page to keep
#
# | Idea | Formula or rule |
# |---|---|
# | Lookup | row i of E, the same as one-hot vector times E |
# | Score of a pair | center vector v · context vector u |
# | Loss with negatives | −log σ(real score) − sum of log σ(−made-up score) |
# | Cosine | a · b ÷ (length of a × length of b) |
# | Analogy step | b − a + c |
#
# - A one-hot vector is long, and any two of them are equally unlike.
# - A table lookup takes one row. Only rows that were used get a gradient.
# - Words with similar neighbors get similar vectors.
# - Without made-up pairs, the loss looks perfect and the differences disappear.
# - Cosine similarity compares directions and ignores lengths.
# - An analogy is a fragile test.
#
# Real word vectors come from billions of words. Their vocabulary has hundreds of thousands of entries.
# Each vector has a few hundred numbers.
#
# **Next:** open the practice notebook and write each of these pieces yourself.
