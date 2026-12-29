# %% [markdown]
# # Week 28 · Fine-tuning for classification
#
# You have a model that predicts the next word. Somebody needs a model that spots complaints.
# They give you only **48 labeled reviews**.
# A **label** is the right answer, written next to an example.
#
# This week asks: **how can a model learn from so few?**
#
# Training an already trained model a bit more, for a new job, is **fine-tuning**.
# The first long training, on text with no labels, is **pretraining**.
#
# **What we build**
#
# 1. A tiny GPT, pretrained here on review text with no labels.
# 2. A classifier: the same model with a new last layer.
# 3. Four ways to train it, from "the new layer only" to "from scratch".
# 4. Scores that stay honest when complaints are rare.
# 5. A measurement of what the model forgot.
#
# **How real work differs.** In practice you download a model that somebody else pretrained.
# It read billions of words, and you never see them.
# We cannot download anything here, so we pretrain a miniature ourselves.
# Everything after that step is the same procedure.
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
# | Blue | the body of the model, with weights that are already trained |
# | Amber | parts that train now, and the new head |
# | Green | ordinary reviews, and right decisions |
# | Rose | complaints, and wrong decisions |
# | Gray | frozen (never changed), or not used |
# | Teal | the old skill: predicting the next word |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Next-token prediction** (week 12): the model guesses the next word of a text.
# - **Loss** (week 5): one number that says how wrong the model is. Smaller is better.
# - **Causal mask** (week 18): a word can look only at itself and earlier words.
# - **A tiny GPT** (week 21): you wrote it. We use it again.

# %%
# CORE: load the libraries and fix the random numbers.
import copy, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny tables: one thread is faster than several

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same results each time you run.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code. It teaches nothing about fine-tuning.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN, ROSE = "#2747D4", "#C77700", "#17694A", "#C62F45"
GRAY, TEAL, INK = "#8A92A6", "#0B8A94", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _rect(ax, x, y, w, h, color, alpha=0.18, lw=1.4):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, alpha=alpha, lw=0))
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec=color, lw=lw))


def _say(ax, x, y, text, color=INK, size=10.5, ha="center", **kw):
    ax.text(x, y, text, ha=ha, va="center", color=color, fontsize=size, **kw)


def _canvas(w, h, width, height):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")
    return fig, ax


def draw_cards(cards, title):
    """cards: list of (side note, sentence, color)."""
    fig, ax = _canvas(8.6, 0.55 * len(cards) + 0.6, 10, len(cards) + 0.2)
    for i, (note, text, color) in enumerate(cards):
        _rect(ax, 0.1, i + 0.15, 9.8, 0.8, color, 0.14)
        _say(ax, 0.35, i + 0.55, note, color, 10, "left", fontweight="bold")
        _say(ax, 2.0, i + 0.55, text, INK, 11, "left")
    ax.set_title(title); plt.show()


def draw_occurrences(corpus, pos, neg, labeled=None):
    """How often each adjective occurs. labeled: the words that have a label."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharey=True)
    for ax, words, color, name in [(axes[0], pos, GREEN, "pleasant adjectives"),
                                   (axes[1], neg, ROSE, "unpleasant adjectives")]:
        counts = [sum(w in s.split() for s in corpus) for w in words]
        solid = [labeled is None or w in labeled for w in words]
        bars = ax.bar(words, counts, color=[color if s else "white" for s in solid],
                      edgecolor=color, lw=1.6)
        ax.bar_label(bars, fontsize=8.5, color=INK)
        ax.set_title(name, color=color)
        ax.tick_params(axis="x", labelsize=9, rotation=30)
        ax.set_ylabel("sentences"); ax.margins(y=0.18)
    if labeled:
        fig.suptitle("Filled bar: the word has a label. Hollow bar: it has none.")
    plt.tight_layout(); plt.show()


def draw_batch(ids, words):
    """A batch of token ids with the word under each id. Padding is gray."""
    rows, cols = ids.shape
    fig, ax = _canvas(1.15 * cols + 0.9, 0.85 * rows + 0.7, cols + 0.9, rows + 0.55)
    for j in range(cols):
        _say(ax, 0.9 + j + 0.5, 0.25, f"column {j + 1}", GRAY, 9)
    for i in range(rows):
        _say(ax, 0.4, 0.55 + i + 0.5, f"row {i + 1}", GRAY, 9)
        for j in range(cols):
            word = words[int(ids[i, j])]
            color = GRAY if word == "<pad>" else BLUE
            _rect(ax, 0.9 + j + 0.04, 0.55 + i + 0.06, 0.92, 0.88, color,
                  0.3 if word == "<pad>" else 0.1)
            _say(ax, 0.9 + j + 0.5, 0.55 + i + 0.36, str(int(ids[i, j])), INK, 12)
            _say(ax, 0.9 + j + 0.5, 0.55 + i + 0.72, word, INK, 8.5)
    plt.show()


def draw_history(history, blind):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(history, color=TEAL, lw=1.6, label="training loss")
    ax.axhline(blind, color=GRAY, ls=":", lw=2, label=f"blind guess: {blind:.2f}")
    ax.set_xlabel("step"); ax.set_ylabel("next-word loss", color=TEAL)
    ax.set_ylim(0, 5); ax.legend()
    ax.set_title("Pretraining: the old skill is learned")
    plt.show()


def draw_tables(panels):
    """Small tables side by side. A panel: (title, matrix, rows, columns, color)."""
    widths = [np.shape(p[1])[1] + 1.6 for p in panels]
    fig, ax = _canvas(0.66 * sum(widths), 4.4, sum(widths), 6.9)
    x = 0.0
    for (title, M, rows, cols, color), w in zip(panels, widths):
        M = np.atleast_2d(M)
        _say(ax, x + 1.4 + M.shape[1] / 2, 0.3, title, color, 10.5, fontweight="bold")
        for j, c in enumerate(cols):
            _say(ax, x + 1.9 + j, 1.15, c, INK, 8.5 if len(c) > 2 else 10)
        for i, r in enumerate(rows):
            _say(ax, x + 1.25, 2.0 + i * 0.85, r, INK, 9.5, "right")
            for j in range(M.shape[1]):
                strength = 0.06 + 0.3 * min(abs(M[i, j]) / np.abs(M).max(), 1)
                _rect(ax, x + 1.4 + j, 1.6 + i * 0.85, 1, 0.8, color, strength, 0.9)
                _say(ax, x + 1.9 + j, 2.0 + i * 0.85, f"{M[i, j]:.1f}", INK, 9.5)
        x += w
    plt.show()


def draw_swap(old_weights, new_weights):
    """A tall body with a small head on top, before and after."""
    fig, ax = _canvas(9, 4.6, 12, 7.2)
    for x0, head, sub, out, color in [
            (0.6, "old head", f"{old_weights:,} weights",
             "79 scores, one for each word", TEAL),
            (6.8, "new head", f"{new_weights:,} weights",
             "2 scores: fine or complaint", AMBER)]:
        _say(ax, x0 + 2.3, 0.35, out, INK, 10.5)
        ax.annotate("", (x0 + 2.3, 0.65), (x0 + 2.3, 1.15),
                    arrowprops=dict(arrowstyle="-|>", color=INK))
        _rect(ax, x0 + 0.9, 1.2, 2.8, 1.0, color, 0.22, 2)
        _say(ax, x0 + 2.3, 1.5, head, INK, 11, fontweight="bold")
        _say(ax, x0 + 2.3, 1.9, sub, INK, 9.5)
        _rect(ax, x0, 2.5, 4.6, 4.0, BLUE, 0.14, 2)
        for k, name in enumerate(["block 3", "block 2", "block 1",
                                  "tables for words and places"]):
            _rect(ax, x0 + 0.3, 2.8 + 0.9 * k, 4.0, 0.72, BLUE, 0.1, 1)
            _say(ax, x0 + 2.3, 3.16 + 0.9 * k, name, INK, 10)
        _say(ax, x0 + 2.3, 6.9, "body: the same weights", BLUE, 10)
    _say(ax, 6.0, 4.5, "keep the\nbody", BLUE, 10)
    ax.annotate("", (6.6, 5.2), (5.4, 5.2),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    plt.show()


def draw_freeze(choices):
    """choices: name -> (classifier, number of trained weights)."""
    rows = []
    for name, (c, count) in choices.items():
        parts = (c.gpt.tok, *c.gpt.blocks, c.gpt.ln, c.head)
        flags = [next(m.parameters()).requires_grad for m in parts]
        rows.append((name, flags, count))
    parts = ["word and\nplace tables", "block 1", "block 2", "block 3",
             "last\nnorm", "new\nhead"]
    fig, ax = _canvas(11, 0.75 * len(rows) + 1.1, 13.4, len(rows) + 1.1)
    for j, name in enumerate(parts):
        _say(ax, 2.6 + 1.3 * j + 0.6, 0.4, name, INK, 9.5)
    for i, (name, flags, count) in enumerate(rows):
        _say(ax, 2.4, i + 1.4, name, INK, 10.5, "right", fontweight="bold")
        for j, on in enumerate(flags):
            _rect(ax, 2.6 + 1.3 * j, i + 1.0, 1.2, 0.8, AMBER if on else GRAY,
                  0.35 if on else 0.2)
            _say(ax, 2.6 + 1.3 * j + 0.6, i + 1.4, "trains" if on else "frozen",
                 INK, 9)
        _say(ax, 10.6, i + 1.4, f"{count:,} trained", INK, 10, "left")
    plt.show()


def draw_curves(results):
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    looks = [(AMBER, "o-"), (AMBER, "s--"), (AMBER, "^:"), (GRAY, "x-")]
    for (name, (_, curve)), (color, style) in zip(results.items(), looks):
        ax.plot(np.arange(1, len(curve) + 1) * 20, curve, style, color=color,
                lw=2, ms=6, label=name)
    ax.axhline(0.5, color=INK, ls=(0, (1, 4)), lw=1.2, label="guessing")
    ax.set_xlabel("training step"); ax.set_ylabel("test accuracy")
    ax.set_ylim(0.35, 1.03)
    ax.set_title("48 labels. Test words that never had a label.")
    ax.legend(fontsize=9, ncol=2, loc="upper left"); plt.show()


def draw_rare(rows, neg):
    """rows: list of (adjective, times seen, accuracy)."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    names = [f"{a} ({n})" for a, n, _ in rows]
    ax.bar(names, [v for _, _, v in rows],
           color=[ROSE if a in neg else GREEN for a, _, _ in rows])
    for i, (_, _, v) in enumerate(rows):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, 1.15); ax.set_ylabel("accuracy")
    ax.tick_params(axis="x", rotation=60, labelsize=9)
    ax.set_title("Left: seen often. Right: seen rarely. (Times seen in brackets.)")
    plt.tight_layout(); plt.show()


def _dots(ax, xy, words, neg, known, reveal):
    for i, a in enumerate(words):
        color = ROSE if a in neg else GREEN
        if a in known:
            ax.scatter(*xy[i], s=75, marker="s" if a in neg else "o", color=color,
                       edgecolor=INK, lw=1, zorder=3)
        else:
            ax.scatter(*xy[i], s=32, marker="s" if reveal and a in neg else "o",
                       facecolor="white" if reveal else GRAY,
                       edgecolor=color if reveal else GRAY, lw=1.5, zorder=3)


def draw_map(maps, words, neg, known, lines=None, reveal=False, label=()):
    """maps: list of (title, coordinates). lines: one (a, b, c) for each map."""
    fig, axes = plt.subplots(1, len(maps), figsize=(5.4 * len(maps), 4.4))
    for k, (ax, (title, xy)) in enumerate(zip(axes, maps)):
        _dots(ax, xy, words, neg, known, reveal)
        for i, a in enumerate(words):
            if a in label and k == len(maps) - 1:
                ax.annotate(a, xy[i], xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=9, color=INK)
        low, high = xy.min(0) - 0.6, xy.max(0) + 0.6
        if lines:
            a, b, c = lines[k]
            ys = np.linspace(low[1], high[1], 2)
            ax.plot(-(b * ys + c) / a, ys, color=AMBER, lw=2.2, zorder=2)
        ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1])
        ax.set_title(title); ax.set_xlabel("direction 1")
        ax.set_ylabel("direction 2")
    note = "" if reveal else " Gray: no label yet."
    fig.text(0.5, -0.02, "Big: one of the 10 words with a label. "
             "Green circle: pleasant. Rose square: unpleasant." + note, ha="center")
    plt.tight_layout(); plt.show()


def _place(ax, text, at, color, taken):
    """Write a name beside its dot, at the first place that is still free."""
    for dx, dy, ha in [(5, 3, "left"), (-5, 3, "right"), (5, -11, "left"),
                       (-5, -11, "right"), (0, 9, "center"), (0, -17, "center"),
                       (5, 14, "left"), (-5, -22, "right"), (-5, 14, "right"),
                       (0, 22, "center"), (0, -30, "center"), (14, -22, "left")]:
        note = ax.annotate(text, at, xytext=(dx, dy), textcoords="offset points",
                           fontsize=8.5, color=color, ha=ha)
        box = note.get_window_extent(ax.figure.canvas.get_renderer())
        if not any(box.overlaps(other) for other in taken):
            break
        note.remove()
    else:
        note = ax.annotate(text, at, xytext=(5, 20), textcoords="offset points",
                           fontsize=8.5, color=color)
        box = note.get_window_extent(ax.figure.canvas.get_renderer())
    taken.append(box)


def draw_names(maps, words, neg):
    fig, axes = plt.subplots(len(maps), 1, figsize=(10, 5.4 * len(maps)))
    for ax, (title, xy) in zip(axes, maps):
        ax.margins(0.1); ax.set_title(title); ax.set_xlabel("direction 1")
        ax.set_ylabel("direction 2")
        for i, a in enumerate(words):
            ax.scatter(*xy[i], s=30, color=ROSE if a in neg else GREEN,
                       marker="s" if a in neg else "o")
    plt.tight_layout(); fig.canvas.draw()
    for ax, (title, xy) in zip(axes, maps):
        r = 4 * fig.dpi / 72                      # half a dot, in pixels
        taken = [plt.matplotlib.transforms.Bbox.from_bounds(x - r, y - r, 2 * r, 2 * r)
                 for x, y in ax.transData.transform(xy)]
        for i, a in enumerate(words):
            _place(ax, a, xy[i], ROSE if a in neg else GREEN, taken)
    plt.show()


def draw_sees(words, grids):
    """grids: list of (title, table of 0 and 1: may row i see column j)."""
    n = len(words)
    fig, ax = _canvas(9.4, 3.4, 2 * n + 4.4, n + 1.9)
    for k, (title, M) in enumerate(grids):
        x0 = 1.8 + k * (n + 2.4)
        _say(ax, x0 + n / 2, 0.3, title, INK, 11, fontweight="bold")
        for j, w in enumerate(words):
            _say(ax, x0 + j + 0.5, 1.1, w, INK, 9)
            _say(ax, x0 - 0.15, 1.9 + j, f"row {j + 1}: {w}", INK, 9, "right")
            for i in range(n):
                _rect(ax, x0 + j + 0.04, 1.45 + i, 0.92, 0.9,
                      BLUE if M[i][j] else GRAY, 0.35 if M[i][j] else 0.06, 0.9)
                _say(ax, x0 + j + 0.5, 1.9 + i, "sees" if M[i][j] else "", INK, 8.5)
    plt.show()


def draw_columns(ids, lengths, words):
    """Which position does the head read? Amber frame: column -1. Ink: length - 1."""
    rows, cols = ids.shape
    fig, ax = _canvas(cols + 1.6, 3.4, cols + 1.6, rows + 1.7)
    for j in range(cols):
        _say(ax, 1.3 + j + 0.5, 0.25, f"column {j + 1}", GRAY, 9)
    for i in range(rows):
        _say(ax, 0.65, 0.55 + i + 0.5, f"{int(lengths[i])} tokens", INK, 9.5)
        for j in range(cols):
            word = words[int(ids[i, j])]
            _rect(ax, 1.3 + j + 0.05, 0.55 + i + 0.08, 0.9, 0.84,
                  GRAY if word == "<pad>" else BLUE,
                  0.3 if word == "<pad>" else 0.1, 0.8)
            _say(ax, 1.3 + j + 0.5, 0.55 + i + 0.5, word, INK, 8.5)
        last = int(lengths[i]) - 1
        ax.add_patch(plt.Rectangle((1.3 + last, 0.55 + i + 0.02), 1.0, 0.96,
                                   fc="none", ec=GREEN, lw=3))
    ax.add_patch(plt.Rectangle((1.3 + cols - 1.03, 0.52), 1.06, rows + 0.06,
                               fc="none", ec=ROSE, lw=2.5, ls="--"))
    _say(ax, 1.3, rows + 1.15, "Green frame: the last real token (length - 1).",
         GREEN, 10, "left")
    _say(ax, 1.3, rows + 1.5, "Rose dashed frame: the last column.", ROSE, 10, "left")
    plt.show()


def draw_squares(y, title):
    """One small square for each review. y: 1 for a complaint."""
    fig, ax = _canvas(7.6, 3.5, 40, 25.2)
    for i, bad in enumerate(np.sort(np.asarray(y))[::-1]):
        ax.add_patch(plt.Rectangle((i % 40 + 0.1, i // 40 + 0.1), 0.8, 0.8,
                                   fc=ROSE if bad else GREEN, lw=0))
    ax.set_title(title); plt.show()


def draw_boxes(tp, fp, fn, tn):
    """The four boxes. Fill color: the truth. Frame: was the decision right?"""
    fig, ax = _canvas(9, 5.2, 12.6, 9.4)
    _say(ax, 4.0, 0.35, "model flags it", INK, 11, fontweight="bold")
    _say(ax, 9.6, 0.35, "model lets it pass", INK, 11, fontweight="bold")
    for count, x, y, color, right, name in [
            (tp, 1.5, 0.9, ROSE, True, "true positives"),
            (fn, 7.1, 0.9, ROSE, False, "false negatives"),
            (fp, 1.5, 5.2, GREEN, False, "false positives"),
            (tn, 7.1, 5.2, GREEN, True, "true negatives")]:
        frame = GREEN if right else ROSE
        ax.add_patch(plt.Rectangle((x, y), 5.0, 4.0, fc="none", ec=frame, lw=2,
                                   ls="-" if right else "--"))
        _say(ax, x + 2.5, y + 0.45, f"{count} {name}", INK, 10.5)
        side = min(0.3, 0.95 * np.sqrt(4.6 * 2.9 / max(count, 1)))
        per_row = int(4.6 / side)
        for i in range(count):
            ax.add_patch(plt.Rectangle(
                (x + 0.2 + (i % per_row) * side, y + 0.9 + (i // per_row) * side),
                side * 0.75, side * 0.75, fc=color, lw=0))
    _say(ax, 1.3, 2.9, "complaint", ROSE, 10.5, "right", fontweight="bold")
    _say(ax, 1.3, 7.2, "ordinary", GREEN, 10.5, "right", fontweight="bold")
    plt.show()


def page_scores(share, quality=2.0):
    """The lesson page's 1,000 made-up scores, from the page's own random numbers."""
    state = [21]

    def uniform():
        state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = state[0]
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & 0xFFFFFFFF
        return (t ^ (t >> 14)) / 4294967296

    z = np.array([np.sqrt(-2 * np.log(uniform())) * np.cos(2 * np.pi * uniform())
                  for _ in range(1000)])
    y = (np.arange(1000) < round(1000 * share)).astype(int)
    p = 1 / (1 + np.exp(-1.6 * (z + np.where(y == 1, quality / 2, -quality / 2))))
    return torch.tensor(p), torch.tensor(y)


def draw_hills(panels):
    """panels: list of (title, scores, labels, threshold)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 3.4),
                             squeeze=False)
    bins = np.linspace(0, 1, 26)
    for ax, (title, p, y, t) in zip(axes[0], panels):
        p, y = np.asarray(p), np.asarray(y)
        ax.hist(p[y == 0], bins=bins, color=GREEN, alpha=0.45, label="ordinary")
        ax.hist(p[y == 1], bins=bins, color=ROSE, histtype="step", lw=2,
                hatch="//", label="complaint")
        if t is not None:
            ax.axvline(t, color=INK, lw=2, label=f"line at {t:.2f}")
        ax.set_title(title); ax.set_xlabel("score"); ax.set_ylabel("reviews")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3,
                  fontsize=9)
    plt.tight_layout(); plt.show()


def draw_thresholds(ths, rows):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for key, style in [("precision", "-"), ("recall", "--"), ("f1", ":")]:
        ax.plot(ths, [r[key] for r in rows], style, color=INK, lw=2.2, label=key)
    ax.axvline(0.5, color=GRAY, lw=1.5)
    ax.text(0.51, 0.93, "0.50", color=INK, fontsize=9)
    ax.set_xlabel("threshold"); ax.set_ylabel("score"); ax.set_ylim(0, 1.02)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("The plain model, read at different thresholds")
    plt.show()


def draw_forgetting(table, before):
    names = list(table)
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(names) + 1.4),
                             sharey=True)
    for ax, k, color, title in [
            (axes[0], 0, TEAL, "old skill: next-word loss (short is good)"),
            (axes[1], 1, GREEN, "new task: accuracy (long is good)")]:
        values = [table[n][k] for n in names]
        ax.barh(names, values, color=color, height=0.65)
        for i, v in enumerate(values):
            ax.text(v + max(values) * 0.02, i, f"{v:.3f}", va="center",
                    fontsize=9, color=INK)
        ax.set_xlim(0, max(values) * 1.22); ax.set_title(title, color=color)
    axes[0].axvline(before, color=INK, ls="--", lw=1.2)
    axes[0].set_xlabel(f"dashed line: before fine-tuning, {before:.3f}")
    axes[0].invert_yaxis()
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Text with no labels
#
# **Why now:** we have a model that predicts words, and 48 labels.
# First we build that model, and see what is inside it.
#
# Our "internet" is a stream of made-up reviews. Nobody has marked any of them as good or bad.
#
# The text has a property that real text has too. Words with similar meanings keep similar company.
# After a pleasant opinion, people smile and come back. After an unpleasant one, they complain.

# %%
# CORE: the nouns and the two kinds of adjective.
nouns = "soup room film phone waiter hotel bread chair song train coffee lamp".split()
pos = ("tasty lovely superb bright friendly comfy quick fresh charming neat sturdy "
       "pleasant crisp cozy smooth delightful").split()
neg = ("awful bland broken rude noisy dirty slow stale boring flimsy cold gloomy "
       "damp clumsy bitter dreadful").split()
print(len(nouns), "nouns,", len(pos), "pleasant and", len(neg), "unpleasant adjectives")

# %% [markdown]
# **Notice:** 16 pleasant and 16 unpleasant adjectives.
# The reactions come next, four of each kind.

# %%
# CORE: the two kinds of reaction.
happy = ["happily we stayed longer", "gladly i told my friends",
         "and i smiled", "so we will return"]
upset = ["sadly we left early", "angrily i sent a letter",
         "and i complained", "so we want a refund"]
print(len(happy), "happy and", len(upset), "upset reactions")

# %% [markdown]
# **Notice:** an opinion can end in any of four reactions.
#
# An opinion can also use "not", which flips the meaning.
# So a model must read words together, not one at a time.

# %%
# CORE: an opinion that is bad (True) or good (False). One in four uses "not".
def opinion(rng, bad, adjectives=None):
    p, n = adjectives or (pos, neg)
    def pick(words):                  # words late in the list are rarer
        weights = [(i + 1) ** -1.5 for i in range(len(words))]
        return rng.choices(words, weights=weights)[0]
    if rng.random() < 0.25:
        return "not " + pick(p if bad else n)
    return pick(n if bad else p)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `adjectives or (pos, neg)` | Uses all 32 words, unless we pass fewer. |
# | `weights` | The first word of a list is picked far more often than the last. |
# | `"not " + pick(p if bad else n)` | A bad opinion can be "not" plus a pleasant word. |
#
# Real text is messy, so 15 percent of sentences end with the opposite reaction.

# %%
# CORE: the start of a review, with no reaction yet.
def review_start(rng, bad, adjectives=None):
    noun = rng.choice(nouns)
    pattern = rng.choice(["the {n} was {o}", "we had the {n} and it was {o}",
                          "my {n} is {o}", "i found the {n} {o} today"])
    return pattern.format(n=noun, o=opinion(rng, bad, adjectives))

# %% [markdown]
# **Notice:** `rng.choice` picks a noun and one of four patterns.

# %%
# CORE: a whole sentence: a start, a reaction and a full stop.
def pretraining_sentence(rng):
    bad = rng.random() < 0.5
    ending = upset if bad != (rng.random() < 0.15) else happy   # odd reactions
    return review_start(rng, bad) + " " + rng.choice(ending) + " ."

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `rng.choice(ending)` | Picks one of the four reactions. |
# | `bad != (rng.random() < 0.15)` | In 15 of 100 cases the ending is swapped. |
# | `+ " ."` | Every sentence ends with a full stop, as its own word. |

# %%
# CORE: write 4,000 reviews with no labels.
rng = random.Random(0)
corpus = [pretraining_sentence(rng) for _ in range(4000)]
for s in corpus[:5]:
    print(s)

# %% [markdown]
# **Notice:** each line is an opinion and then a reaction. No line says "complaint".

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_cards([("no label", s, GRAY) for s in corpus[:5]],
           "Five of the 4,000 sentences")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_occurrences(corpus, pos, neg)

# %% [markdown]
# **Notice:** the first words of each list are common. The last words are rare.
# Real text behaves like this too.
#
# ### One number for each word
#
# The model reads numbers. A **tokenizer** turns text into numbers, one for each piece.
# Here a piece, or **token**, is one word.
#
# Two tokens are special. `<bos>` marks the start of a sentence.
# `<pad>` fills short rows, so that a group of sentences forms a rectangle.

# %%
# CORE: the list of all tokens, and the number of each one.
words = {w for s in corpus for w in s.split()} | set(pos) | set(neg)
vocab = ["<pad>", "<bos>"] + sorted(words)
stoi = {w: i for i, w in enumerate(vocab)}
PAD, BOS = 0, 1
print("vocabulary size:", len(vocab))

# %% [markdown]
# **Notice:** 79 tokens in all. That is the whole language of this toy world.

# %%
# CORE: text to numbers, and several sentences to one rectangle.
def encode(s):
    return [BOS] + [stoi[w] for w in s.split()]

def pad_batch(seqs):
    lengths = torch.tensor([len(s) for s in seqs])
    ids = torch.full((len(seqs), int(lengths.max())), PAD)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids, lengths

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `[BOS] + ...` | Puts the start token first. |
# | `torch.full(..., PAD)` | A rectangle full of padding, as wide as the longest sentence. |
# | `ids[i, :len(s)] = ...` | Writes sentence `i` at the left of its row. |
# | `lengths` | The true length of each row. We need it later. |
#
# A group of sentences handled together is a **batch**.
#
# **Guess first:** "the soup was bland" has 4 words. How long is its row?

# %%
# CORE: a batch of two sentences.
ids, lengths = pad_batch([encode("the soup was bland"), encode("my lamp is not neat")])
print(ids)
print("true lengths:", lengths.tolist())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_batch(ids, vocab)

# %% [markdown]
# **Answer:** 5, because `<bos>` comes first. The shorter row gets one `<pad>`.
#
# ### The tiny GPT
#
# This is the model of week 21 in compact form. **You wrote it in week 21.**
# One thing is new: `hidden(ids)` stops before the last layer.
#
# A **hidden vector** is the list of numbers that the model builds for one token.
# Here it has 48 numbers.

# %%
# CORE: one block, from week 21.
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        parts = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q, k, v = [t.view(B, T, self.heads, D // self.heads).transpose(1, 2)
                   for t in parts]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.ln2(x))

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `qkv`, `proj` | Attention: each word looks at earlier words. |
# | `is_causal=True` | The causal mask of week 18. No word looks ahead. |
# | `ff` | A small network that works on each word alone. |
# | `ln1`, `ln2` | Keep the numbers at a steady size. |

# %%
# CORE: the whole model, from week 21.
class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=48, heads=4, layers=3, context=24):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def hidden(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.ln(x)                       # (batch, time, d)

    def forward(self, ids):
        return self.lm_head(self.hidden(ids))   # (batch, time, vocab)

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `tok`, `pos` | Turn each token and each position into 48 numbers. |
# | `blocks` | Three blocks in a row. |
# | `hidden` | One vector of 48 numbers for each token. |
# | `lm_head` | The last layer: a score for every word of the vocabulary. |

# %%
# CORE: build the model and count its numbers.
def n_params(module):
    return sum(p.numel() for p in module.parameters())

torch.manual_seed(0)
base = TinyGPT(len(vocab))
print("parameters:", n_params(base), "  one block:", n_params(base.blocks[0]))

# %% [markdown]
# **Notice:** 93,648 numbers, and 28,272 of them in each block.
# A number that training can change is a **parameter**, or **weight**.
#
# ## 2. Pretraining
#
# **Why now:** the model is random. It must read text before it knows anything.
#
# The job is next-token prediction, as in week 12. No labels are involved.

# %%
# CORE: the next-word loss.
def lm_loss(model, ids):
    logits = model(ids[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           ids[:, 1:].reshape(-1), ignore_index=PAD)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `ids[:, :-1]` | The words the model reads. |
# | `ids[:, 1:]` | The words it should guess, one step later. |
# | `cross_entropy` | Small when the true word got a high chance (week 5). |
# | `ignore_index=PAD` | Padding does not count. |

# %%
# CORE: the training text, and 400 new sentences that training never sees.
corpus_ids = [encode(s) for s in corpus]
held_out = pad_batch([encode(pretraining_sentence(rng)) for _ in range(400)])[0]
print("new sentences:", len(held_out), "  one of them:",
      " ".join(vocab[i] for i in held_out[0] if i > BOS))

# %% [markdown]
# **Notice:** text kept aside for testing is called **held-out** text.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_cards([("held out", " ".join(vocab[i] for i in row if i > BOS), GRAY)
            for row in held_out[:3]], "Three of the 400 held-out sentences")

# %% [markdown]
# A blind guess among 79 words has a loss of `ln(79)`, about 4.37.
#
# **Guess first:** where is the loss after 300 small steps? Near 4, near 2, or below 1?

# %%
# CORE: print the two losses at one step.
def report(step, loss):
    with torch.no_grad():
        print(f"step {step:3d}   training loss {loss.item():.3f}   "
              f"held-out loss {lm_loss(base, held_out).item():.3f}")

# %% [markdown]
# `report` only prints. It does not change the model.

# %%
# CORE: pretrain for 300 steps.
opt = torch.optim.AdamW(base.parameters(), lr=3e-3)
history = []
for step in range(300):
    loss = lm_loss(base, pad_batch(random.sample(corpus_ids, 64))[0])
    opt.zero_grad(); loss.backward(); opt.step()
    history.append(loss.item())
    if step % 60 == 0 or step == 299:
        report(step, loss)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_history(history, np.log(len(vocab)))

# %% [markdown]
# **Answer:** below 1. It ends at 0.824 on the held-out text.
# The loss cannot reach 0, because the choice of words was random.
#
# ### What did it learn?
#
# **Guess first:** after "the room was gloomy", which is more likely next?
# "happily we stayed longer", or "sadly we left early"?
#
# We ask with "soup", and "tasty" against "bland".

# %%
# CORE: the four most likely next words.
@torch.no_grad()
def next_words(model, text, k=4):
    p = model(torch.tensor([encode(text)]))[0, -1].softmax(-1)
    top = p.topk(k)
    return ", ".join(f"{vocab[i]} {v:.2f}"
                     for v, i in zip(top.values, top.indices.tolist()))

# %% [markdown]
# `softmax` turns the scores into chances that add to 1. `topk` keeps the largest ones.

# %%
# CORE: ask after four openings.
for text in ["the soup was tasty", "the soup was bland",
             "the soup was not tasty", "the soup was not bland"]:
    print(f"{text:24s} -> {next_words(base, text)}")

# %% [markdown]
# **Notice:** "sadly" shows up only after "bland" and "not tasty".
# "happily" shows up only after "tasty" and "not bland". Nobody told the model which is which.
#
# To predict the next word, the model had to work out whether the review is good or bad.
# That knowledge now sits in its hidden vectors. We can use it.
#
# This reuse is called **transfer learning**. Next-word prediction is a broad first task.
#
# ## 3. A small labeled set
#
# **Why now:** the body knows something. Now comes the job somebody pays for.
#
# Is this review a complaint (label 1) or not (label 0)? Labels are costly, so we have 48.
#
# To make the test hard, the labeled reviews use only 5 adjectives of each kind.
# The test reviews use the other 11 of each kind.

# %%
# CORE: which adjectives get a label.
seen = (pos[:5], neg[:5])
unseen = (pos[5:], neg[5:])
print("with a label   :", seen)
print("without a label:", len(unseen[0]) + len(unseen[1]), "adjectives, one is",
      "'gloomy'" if "gloomy" in unseen[1] else "")

# %% [markdown]
# **Notice:** 10 adjectives will have a label. "gloomy" is not one of them.

# %%
# CORE: make a labeled set of n reviews.
def labeled_set(n, adjectives, share_bad=0.5, seed=0):
    r, n_bad = random.Random(seed), round(n * share_bad)
    data = [(review_start(r, i < n_bad, adjectives), int(i < n_bad))
            for i in range(n)]
    r.shuffle(data)
    ids, lengths = pad_batch([encode(t) for t, _ in data])
    return ids, lengths, torch.tensor([y for _, y in data]), data

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `n_bad` | How many of the `n` reviews are complaints. |
# | `review_start` | An opinion with no reaction, so the answer is not given away. |
# | `r.shuffle(data)` | Mixes complaints and ordinary reviews. |
# | `ids, lengths, y, data` | The four things that a labeled set holds. |

# %%
# CORE: 48 reviews to learn from, 600 to test on.
train = labeled_set(48, seen, seed=1)
test = labeled_set(600, unseen, seed=2)
for text, y in train[3][:5]:
    print(y, text)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_cards([(("1: complaint" if y else "0: ordinary"), t, ROSE if y else GREEN)
            for t, y in train[3][:5]], "Five of the 48 labeled reviews")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_occurrences(corpus, pos, neg, labeled=seen[0] + seen[1])

# %% [markdown]
# **Notice:** 22 of the 32 adjectives have no label. "gloomy" is one of them.
# The model met these words only in the text with no labels.
#
# ## 4. A new head
#
# **Why now:** the knowledge is there. The last layer answers the wrong question.
#
# The last layer is the **head**. Everything under it is the **body**.
# The head turns a hidden vector into scores.
#
# Start with the small made-up numbers of the lesson page.
# The text is "the room was gloomy". Each word has a hidden vector of six numbers.

# %%
# CORE: the page's made-up hidden vectors, one row for each word.
toks = ["the", "room", "was", "gloomy"]
H = np.array([[0.1, -1.1, -1.7, -0.7, 0.1, 0.0], [0.8, -0.3, -0.1, -0.1, 1.5, 0.2],
              [1.0, 1.1, 1.3, -0.2, 1.2, -1.1], [1.1, 0.5, 0.4, 0.5, -0.8, 0.2]])
print("H:", H.shape)

# %% [markdown]
# **Notice:** 4 rows for 4 words, and 6 numbers in each row.

# %%
# CORE: the old head (7 words) and the new head (2 classes), also made up.
next_list = ["sadly", "so", "and", "we", "the", "left", "."]
LM = np.array([[0.7, -0.1, 0.7, 0.5, -0.1, 0, 0.1], [-0.6, 1.4, -0.5, 1, -0.2, 0, 0.5],
               [-0.4, -0.1, 0.6, -1.1, 0, 0.3, -0.7],
               [-0.3, 0.8, 1.1, -0.3, 0.4, 0.4, 0.5],
               [-0.8, -1.5, -0.1, 0.5, 0.4, 0.4, -1], [-1, 0, 0, 1.2, -0.6, 0.5, -0.4]])
W = np.array([[1.2, -0.5], [0.6, 0.5], [-0.1, 0.8],
              [0.3, -0.3], [0.3, -0.2], [0.1, 0.1]])
print("old head:", LM.shape, "=", LM.size, "weights   new head:", W.shape, "=", W.size)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tables([("hidden vectors", H, toks, list("123456"), BLUE),
             ("old head: 6 × 7", LM, list("123456"), next_list, TEAL),
             ("new head: 6 × 2", W, list("123456"), ["fine", "compl."], AMBER)])

# %% [markdown]
# **Notice:** the old head needs 42 weights for seven words. The new head needs 12.
#
# The old head scores the next word. It multiplies each hidden vector with each column.

# %%
# CORE: the old head on the last row.
scores = H[3] @ LM
best = int(scores.argmax())
print("score for each next word:", dict(zip(next_list, scores.round(2).tolist())))
print("best:", repr(next_list[best]), round(float(scores[best]), 2))

# %% [markdown]
# **Notice:** the best next word is "so", with a score of 2.15.
#
# Now lift off the old head and use `W`. The body stays as it is.
#
# **Guess first:** which of the four rows does the new head read: the, room, was or gloomy?

# %%
# CORE: the new head on the row of "gloomy", term by term.
for c, name in enumerate(["fine", "complaint"]):
    terms = " + ".join(f"({h:g})({w:g})" for h, w in zip(H[3], W[:, c]))
    print(f"score for {name:9s} = {terms} = {H[3] @ W[:, c]:.2f}")

# %% [markdown]
# **Answer:** the row of "gloomy". Only that token has seen all four words.
# Section 9 shows why.
#
# Two scores are not yet chances. Softmax makes them add to 1.
# The **cross-entropy** (week 5) is small when the true class gets a high chance.

# %%
# CORE: chances and loss, if the true label is "complaint".
logits = H[3] @ W
chance = np.exp(logits) / np.exp(logits).sum()
print("chance of fine and of complaint:", chance.round(2))
print("loss if the label is complaint :", round(float(-np.log(chance[1])), 2))

# %% [markdown]
# **Notice:** 0.81 and 0.19. The head is random, so this means nothing yet.
# Training will change `W` to lower the loss.
#
# A head with a **bias** adds one more number for each class.
#
# **Guess first:** hidden vectors of 768 numbers, 2 classes, with biases. How many numbers?
# And for 4 classes on vectors of 1,600 numbers?

# %%
# CORE: how many numbers a head holds.
def head_size(hidden, classes):
    return hidden * classes + classes          # weights plus biases

for hidden, classes in [(48, 2), (768, 2), (1600, 4)]:
    print(f"hidden {hidden:4d}, {classes} classes: {head_size(hidden, classes):,}")

# %% [markdown]
# **Answer:** 1,538 and 6,404. A small GPT-2 holds about 124 million numbers.
# The new head is a tiny cap on a tall body.
#
# ### The real classifier
#
# Now the same swap on our pretrained model. A decoder has one vector per token.
# We need one answer per review, so we read the **last real token**.

# %%
# CORE: the body of a GPT with a new head.
class Classifier(nn.Module):
    def __init__(self, gpt, classes=2):
        super().__init__()
        self.gpt = gpt
        self.head = nn.Linear(gpt.tok.embedding_dim, classes)

    def forward(self, ids, lengths):
        h = self.gpt.hidden(ids)
        last = h[torch.arange(len(ids)), lengths - 1]
        return self.head(last)

# %% [markdown]
# | Line | What it does | Shape |
# |---|---|---|
# | `h = self.gpt.hidden(ids)` | One vector for each token. | (batch, time, 48) |
# | `lengths - 1` | The position of the last real token. | (batch) |
# | `last = h[..., ...]` | Takes that one vector from each row. | (batch, 48) |
# | `self.head(last)` | Two scores for each review. | (batch, 2) |

# %%
# CORE: swap the head and look at the sizes.
torch.manual_seed(0)
clf = Classifier(copy.deepcopy(base))
ids, lengths, y, _ = train
print("ids", tuple(ids.shape), "-> logits", tuple(clf(ids, lengths).shape))
print("old head:", tuple(base.lm_head.weight.shape), "=",
      base.lm_head.weight.numel(), "weights")
print("new head:", tuple(clf.head.weight.shape), "+ bias =", n_params(clf.head))

# %% [markdown]
# `deepcopy` makes a full copy, so `base` stays untouched.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_swap(base.lm_head.weight.numel(), n_params(clf.head))

# %% [markdown]
# **Notice:** 3,792 weights go, and 98 new numbers arrive. The body is the same.
#
# ## 5. What may change?
#
# **Why now:** the head is new. Should the body change too?
#
# A **frozen** weight gets no gradient, so training never changes it.
# `requires_grad_(False)` freezes. `requires_grad_(True)` lets a part train again.

# %%
# CORE: choose what trains. Return how many numbers that is.
def set_trainable(clf, strategy):
    clf.requires_grad_(strategy in ("all", "scratch"))
    clf.head.requires_grad_(True)
    if strategy == "last block":
        clf.gpt.blocks[-1].requires_grad_(True); clf.gpt.ln.requires_grad_(True)
    clf.gpt.lm_head.requires_grad_(False)       # the classifier does not use it
    return sum(p.numel() for p in clf.parameters() if p.requires_grad)

# %% [markdown]
# | Choice | What trains |
# |---|---|
# | `"head only"` | The new head. |
# | `"last block"` | The head, block 3 and the last normalization. |
# | `"all"` | Everything, from the pretrained weights. |
# | `"scratch"` | Everything, from random weights. |
#
# **Guess first:** what share of the model trains with "last block"?

# %%
# CORE: count the trained numbers for three choices.
choices = {}
for s in ["head only", "last block", "all"]:
    c = Classifier(copy.deepcopy(base))
    choices[s] = (c, set_trainable(c, s))
    print(f"{s:11s} trainable: {choices[s][1]:6d} of {n_params(c)}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_freeze(choices)

# %% [markdown]
# **Answer:** 28,466 of 93,746, about 30 percent. One block is a large part of a tiny model.
#
# The same count for a real size, GPT-2 small: 12 blocks, vectors of 768 numbers.
# We open blocks **from the top**: block 12 first, then block 11.
#
# **Guess first:** we open only block 4 instead of block 12. Do more numbers train?

# %%
# CORE: GPT-2 small with a two-class head, k blocks open from the top.
d, vocab_2, context = 768, 50257, 1024
block, norm, head = 12 * d * d + 13 * d, 2 * d, head_size(d, 2)
total = (vocab_2 + context) * d + 12 * block + norm + head

def open_from_top(k):
    return k * block + (norm if k else 0) + head

# %% [markdown]
# | Name | What it counts |
# |---|---|
# | `block` | The numbers of one block. |
# | `norm` | The last normalization. It opens with the first block. |
# | `total` | Word table, place table, 12 blocks, norm and head. |
#
# Training keeps three extra numbers for each trained weight (week 11).
# They are a gradient and two running averages, 4 bytes each. That is 12 bytes.

# %%
# CORE: the trained numbers, the share and the extra memory.
for k in (0, 1, 3, 4):
    n = open_from_top(k)
    print(f"{k:2d} blocks open: {n:11,} = {n / total:5.1%}   {n * 12 / 1e6:6.1f} MB")
print(f"everything   : {total:11,} = 100 %   {total * 12 / 1e9:.1f} GB")

# %% [markdown]
# **Answer:** no. Each block holds the same number of weights, so block 4 costs the same count.
# But the gradient must then pass through 9 blocks to reach it: from block 12 down to block 4.
# So people open blocks from the top.
#
# With 3 blocks open, 17.1 percent train. With 4, it is 22.8 percent.
#
# ### Smaller steps for trained weights
#
# The pretrained weights already hold knowledge. Large steps could destroy it.
# So the body gets a **learning rate** (step size) ten times smaller than the new head.
#
# ## 6. Train four ways
#
# **Why now:** the choices are clear. Now measure what each one gives.

# %%
# CORE: the share of right answers on a labeled set.
def accuracy(clf, data):
    ids, lengths, y, _ = data
    with torch.no_grad():
        return (clf(ids, lengths).argmax(-1) == y).float().mean().item()

# %% [markdown]
# `argmax(-1)` picks the class with the higher score. **Accuracy** is the share of right answers.

# %%
# CORE: one function that trains a classifier.
def finetune(strategy, body_lr=3e-4, head_lr=3e-3, steps=100, data=train,
             seed=0, class_weight=None):
    torch.manual_seed(seed)
    gpt = TinyGPT(len(vocab)) if strategy == "scratch" else copy.deepcopy(base)
    clf = Classifier(gpt)
    set_trainable(clf, strategy)
    if strategy == "scratch":
        body_lr = head_lr                          # nothing pretrained to protect
    body = [p for p in clf.gpt.parameters() if p.requires_grad]
    groups = [{"params": clf.head.parameters(), "lr": head_lr}]
    if body:
        groups.append({"params": body, "lr": body_lr})
    opt = torch.optim.AdamW(groups)
    ids, lengths, y, _ = data
    curve = []
    for step in range(steps):
        loss = F.cross_entropy(clf(ids, lengths), y, weight=class_weight)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 19:
            curve.append(accuracy(clf, test))
    return clf, curve

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `manual_seed(seed)` | The same start every time. |
# | `TinyGPT(...)` or `deepcopy(base)` | Random body, or a copy of the pretrained one. |
# | `set_trainable` | Freezes what the choice says. |
# | `groups` | Two step sizes: `head_lr` for the head, `body_lr` for the body. |
# | `AdamW` | The optimizer of week 11. |
# | `class_weight` | Used in section 11. `None` treats both classes alike. |
# | `curve` | The test accuracy every 20 steps. |
#
# The last choice, "scratch", gets the same 48 reviews and no pretraining.
#
# **Guess first:** which of the four fit the 48 reviews? Which pass the test?

# %%
# CORE: train all four.
results = {}
for s in ["head only", "last block", "all", "scratch"]:
    clf, curve = finetune(s)
    results[s] = (clf, curve)
    print(f"{s:11s} train accuracy {accuracy(clf, train):.2f}   "
          f"test accuracy {accuracy(clf, test):.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_curves(results)

# %% [markdown]
# **Answer:** all four fit the 48 reviews. Only the pretrained three pass the test.
#
# | Start | Train accuracy | Test accuracy |
# |---|---|---|
# | random weights (scratch) | 1.00 | 0.48 |
# | pretrained, only a new head | 0.96 | 0.81 |
# | pretrained, every layer | 1.00 | 0.83 |
#
# The model from random weights never read any text. To it, "gloomy" is only a number.
# It cannot know that "gloomy" is like "bland".
#
# ## 7. Rare words
#
# **Why now:** 0.81 is not 1. Where are the mistakes?
#
# We take each adjective with no label. We count how often pretraining saw it.
# Then we test the head-only model on 24 reviews with that word.

# %%
# CORE: how often each adjective occurred, and the accuracy on one of them.
clf = results["head only"][0]
counts = {a: sum(a in s.split() for s in corpus) for a in pos + neg}

def adjective_accuracy(a):
    texts = [f"the {n} was {a}" for n in nouns] + [f"my {n} is {a}" for n in nouns]
    data = pad_batch([encode(t) for t in texts])
    return (clf(*data).argmax(-1) == int(a in neg)).float().mean().item()

# %% [markdown]
# `adjective_accuracy` builds 24 short reviews with one word and tests the head on them.
#
# **Guess first:** will the mistakes be spread evenly, or sit among the rare words?

# %%
# CORE: the 22 words, from the most seen to the least seen.
rare_rows = []
for a in sorted(pos[5:] + neg[5:], key=counts.get, reverse=True):
    rare_rows.append((a, counts[a], adjective_accuracy(a)))
    print(f"{a:11s} seen {counts[a]:4d} times in pretraining   "
          f"accuracy {rare_rows[-1][2]:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rare(rare_rows, neg)

# %% [markdown]
# **Answer:** among the rare words. Every word below 1.00 was seen 20 times or fewer.
# Some rare words are right all the same.
#
# A classifier can only reuse what pretraining learned.
# That is one reason to start from the largest model you can afford.
#
# ## 8. The map inside
#
# **Why now:** we say that the knowledge sits in the hidden vectors. Can we see it?
#
# Take the last hidden vector of "the soup was ___" for each of the 32 adjectives.
# Each vector has 48 numbers. We need a flat picture with two numbers per word.

# %%
# CORE: the hidden vector of the last real token of each text.
@torch.no_grad()
def last_vectors(gpt, texts):
    ids, lengths = pad_batch([encode(t) for t in texts])
    return gpt.hidden(ids)[torch.arange(len(ids)), lengths - 1]

# %% [markdown]
# This gives one row of 48 numbers for each text.

# %%
# CORE: the two directions along which the 32 vectors differ most.
def flat_view(gpt):
    v = last_vectors(gpt, ["the soup was " + a for a in pos + neg])
    v = v - v.mean(0)
    U, S, Vh = torch.linalg.svd(v, full_matrices=False)
    return np.round((v @ Vh[:2].T).numpy().astype(float), 2)

torch.manual_seed(0)
maps = [("random weights", flat_view(TinyGPT(len(vocab)))),
        ("pretrained, no labels used", flat_view(base))]

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `v - v.mean(0)` | Moves the middle of the cloud to zero. |
# | `svd` | Finds the directions of the largest spread (week 30 explains it). |
# | `v @ Vh[:2].T` | Each word gets two numbers: its place on the map. |
#
# First we color only the 10 words that have a label.

# %%
# CORE: which of the 32 words have a label, and which are unpleasant.
known = seen[0] + seen[1]
is_bad = np.array([a in neg for a in pos + neg], dtype=float)
labeled = np.array([a in known for a in pos + neg])
print("words:", len(is_bad), "  with a label:", labeled.sum())

# %% [markdown]
# **Notice:** 32 words, and only 10 of them have a label.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_map(maps, pos + neg, neg, known)

# %% [markdown]
# **Guess first:** we draw a line between the 10 labeled dots on the right.
# How many of the 22 gray dots fall on the correct side: about half, almost all, or all?

# %%
# CORE: fit a line to the 10 labeled dots: a*x + b*y + c = 0.
def fit_line(xy, steps=3000):
    X, w = np.c_[xy, np.ones(32)], np.zeros(3)
    for _ in range(steps):
        error = 1 / (1 + np.exp(-X[labeled] @ w)) - is_bad[labeled]
        w -= 0.05 * (X[labeled].T @ error / 10 + 0.02 * np.r_[w[:2], 0])
    return w

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `X` | Each dot as (x, y, 1). The 1 lets the line move away from zero. |
# | `error` | The predicted chance of "unpleasant" minus the true label. |
# | `w -= ...` | A small step against the gradient, as in week 7. |
# | `0.02 * ...` | A light pull toward zero, so the line settles. |

# %%
# CORE: draw a line in each map and count the unlabeled words on the right side.
lines = [fit_line(xy) for _, xy in maps]
for (title, xy), w in zip(maps, lines):
    right = (np.c_[xy, np.ones(32)] @ w > 0) == (is_bad == 1)
    wrong = [a for a, ok, l in zip(pos + neg, right, labeled) if not ok and not l]
    print(f"{title:28s} {right[~labeled].sum():2d} of 22 right.  wrong: {wrong}")
w_x, w_y, w_1 = lines[1]
print(f"line in the pretrained map: {w_x:.2f}x {w_y:+.2f}y {w_1:+.2f} = 0")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_map(maps, pos + neg, neg, known, lines, reveal=True, label=("crisp", "bitter"))

# %% [markdown]
# **Answer:** almost all. In the pretrained map, 20 of 22 are right. Only "crisp" and "bitter" fail.
# Both are rare in the text. In the random map, 12 of 22 are right, about a coin.
#
# On the right, the two kinds form two groups before any label was used.
# The head only has to find the line between them.
#
# Here are the same two maps with every word named.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_names(maps, pos + neg, neg)

# %% [markdown]
# How well can any line do, if it may see all 32 labels?

# %%
# CORE: try many lines, and keep the fewest mistakes.
def fewest_mistakes(xy):
    sides = [xy @ [np.cos(t), np.sin(t)] for t in np.arange(180) * np.pi / 180]
    misses = [int(((side > cut) != (is_bad == 1)).sum())
              for side in sides for cut in np.arange(-3, 3.05, 0.1)]
    return min(min(m, 32 - m) for m in misses)     # either side may be "bad"

for title, xy in maps:
    print(f"{title:28s} best line: {fewest_mistakes(xy)} mistakes among 32")

# %% [markdown]
# **Notice:** 1 mistake after pretraining, 10 with random weights.
# None of the lines we tried does better than 10 mistakes on the random map.
#
# ## 9. Which token do you read?
#
# **Why now:** the head reads one vector. There is one for each token, so we must choose.
#
# The causal mask decides what each token has seen. An **encoder** (week 26) has no causal mask.

# %%
# CORE: who may see whom, in a decoder and in an encoder.
decoder = np.tril(np.ones((4, 4), dtype=int))     # 1: row may see column
encoder = np.ones((4, 4), dtype=int)
print(decoder)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sees(toks, [("decoder", decoder), ("encoder", encoder)])

# %% [markdown]
# **Notice:** in a decoder, row 2 has seen "the room". In an encoder, every row is full.
# So an encoder can read a special token at the front. A decoder cannot.
#
# **Guess first:** which row of the decoder can know that this review is bad: 1, 3 or 4?
#
# Row 4 can. Now test it. We train a head on the **first** word, and one on the **last** word.
# The body is frozen, so we compute its vectors only once.

# %%
# CORE: train a head on one chosen position, and test it.
def probe_position(which, steps=200):
    torch.manual_seed(0)
    def vectors(data):
        ids, lengths, y, _ = data
        with torch.no_grad():
            h = base.hidden(ids)
        where = lengths - 1 if which == "last" else torch.ones_like(lengths)
        return h[torch.arange(len(ids)), where], y
    (xtr, ytr), (xte, yte) = vectors(train), vectors(test)
    head = nn.Linear(xtr.shape[1], 2)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(head(xtr), ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    return (head(xte).argmax(-1) == yte).float().mean().item()

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `vectors(data)` | One vector per review, with the labels. |
# | `torch.ones_like(lengths)` | Position 1, the first word. Position 0 is `<bos>`. |
# | `head = nn.Linear(...)` | A new head, trained alone. |
# | last line | The test accuracy of that head. |

# %%
# CORE: the two results.
print(f"classify from the first word: {probe_position('first'):.3f}")
print(f"classify from the last word : {probe_position('last'):.3f}")

# %% [markdown]
# **Notice:** 0.49 from the first word, which is guessing. 0.80 from the last.
# The first word has seen only `<bos>` and itself.
#
# ### A run with a mistake: read the last column
#
# Four texts of 5, 8, 3 and 7 words share one batch. Each row also starts with `<bos>`.
# So the batch is 9 columns wide.
#
# **Guess first:** somebody reads the last column, column 9, in every row.
# In code that is `-1`. How many texts are read wrong?

# %%
# CORE: four texts in one batch.
four = ["the soup was not cold", "the room was damp sadly we left early",
        "a cold room", "i found the soup not bland today"]
ids4, len4 = pad_batch([encode(t) for t in four])
print("shape:", tuple(ids4.shape), "  lengths:", len4.tolist())
print("tokens in the last column:", [vocab[i] for i in ids4[:, -1]])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_columns(ids4, len4, vocab)

# %% [markdown]
# **Answer:** 3 of the 4. Their last column holds padding.
#
# How much does this cost on the 600 test reviews? We change one thing in the reading.

# %%
# CORE: the head-only classifier, reading the wrong and the right position.
ids, lengths, y, _ = test
with torch.no_grad():
    in_column = clf.head(clf.gpt.hidden(ids)[:, -1]).argmax(-1)
print("rows shorter than the batch:", int((lengths < ids.shape[1]).sum()), "of", len(y))
print(f"last column    : accuracy {(in_column == y).float().mean().item():.3f}")
print(f"last real token: accuracy {accuracy(clf, test):.3f}")

# %% [markdown]
# **Notice:** the wrong position lowers the accuracy, and no error message appears.
# The fix is `lengths - 1` for each row.
#
# ## 10. When one class is rare
#
# **Why now:** the model now gives a number for each review. Is it as good as it looks?
#
# In the real world, complaints are rare. Here 1 review in 10 is a complaint.
# This is **class imbalance**: one class is much larger than the other.

# %%
# CORE: imbalanced sets, one to learn from and one to test on.
rare_train = labeled_set(80, seen, share_bad=0.1, seed=3)
rare_test = labeled_set(1000, unseen, share_bad=0.1, seed=4)
print("complaints:", int(rare_train[2].sum()), "of 80 and",
      int(rare_test[2].sum()), "of 1000")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_squares(rare_test[2], "The 1,000 test reviews: 100 complaints (rose)")

# %% [markdown]
# Four things can happen to a review. Call "complaint" the **positive** class.
#
# | Name | The truth | The model says |
# |---|---|---|
# | TP, true positive | complaint | complaint |
# | FP, false positive (false flag) | ordinary | complaint |
# | FN, false negative (missed) | complaint | ordinary |
# | TN, true negative | ordinary | ordinary |
#
# A **flag** is a review that the model calls a complaint.
#
# - **Precision:** of the flags, what share are real complaints?
# - **Recall:** of the real complaints, what share did it find?
# - **F1** (week 27): one number that is high only when both are high.

# %%
# CORE: the four counts and the scores.
def metrics(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    both = precision + recall
    f1 = 2 * precision * recall / both if both else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(y),
                precision=precision, recall=recall, f1=f1)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `tp`, `fp`, `fn`, `tn` | Count the four cases. |
# | `tp / (tp + fp)` | Precision. It is 0 when there are no flags. |
# | `tp / (tp + fn)` | Recall. |
# | `f1` | Twice the product, divided by the sum. |

# %%
# CORE: print one line of scores.
def show(name, m):
    print(f"{name:21s} acc {m['accuracy']:.3f}  precision {m['precision']:.3f}  "
          f"recall {m['recall']:.3f}  F1 {m['f1']:.3f}\n{'':21s} "
          f"TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}")

# %% [markdown]
# `show` only prints: the four scores on one line, the four counts below.
#
# **Guess first:** a lazy program always answers "fine". What is its accuracy?

# %%
# CORE: the lazy program.
show("always say 'fine'", metrics(torch.zeros(1000, dtype=torch.long), rare_test[2]))

# %% [markdown]
# **Answer:** 0.900, and it is useless. It finds no complaint at all.
#
# Now the page's example. A model flags 90 reviews, and 60 of them are real complaints.
#
# **Guess first:** what are its precision, recall and accuracy?

# %%
# CORE: the page's four counts: 60, 30, 40 and 870.
truth = torch.tensor([1] * 60 + [0] * 30 + [1] * 40 + [0] * 870)
says = torch.tensor([1] * 90 + [0] * 910)
page = metrics(says, truth)
show("a model with 90 flags", page)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_boxes(page["tp"], page["fp"], page["fn"], page["tn"])

# %% [markdown]
# **Answer:** precision 60/90 = 0.67, recall 60/100 = 0.60 and F1 0.63.
# Its accuracy is 0.93, hardly above the lazy 0.90.
#
# **Your turn:** 500 letters hold 40 urgent ones. A model flags 50, and 30 of them are urgent.
# Work out precision and recall by hand. Then run the cell.

# %%
# CORE: check your answer.
print("precision:", 30 / 50, "  recall:", 30 / 40)

# %% [markdown]
# **Answer:** precision 0.60 and recall 0.75.

# %% [markdown]
# ## 11. Where do you draw the line?
#
# **Why now:** the model gives a score from 0 to 1. When is that number a complaint?
#
# The **threshold** is the line: a score at or above it is flagged.
#
# The lesson page uses 1,000 made-up scores with 100 complaints.
# The tool `page_scores` makes the same ones.

# %%
# CORE: count the flags at two thresholds.
p_page, y_page = page_scores(share=0.1)
for t in (0.5, 0.8):
    show(f"line at {t:.2f}", metrics((p_page >= t).long(), y_page))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_hills([("10 % complaints, line at 0.50", p_page, y_page, 0.5),
            ("the same scores, line at 0.80", p_page, y_page, 0.8)])

# %% [markdown]
# **Notice:** raising the line trades recall (0.89 to 0.57) for precision (0.40 to 0.70).
#
# **Guess first:** now only 20 of 1,000 are complaints, with the line at 0.50.
# What happens to the precision: about the same, much lower, or higher?

# %%
# CORE: the same quality of scores, with rarer complaints.
p_few, y_few = page_scores(share=0.02)
show("2 % complaints", metrics((p_few >= 0.5).long(), y_few))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_hills([("10 % complaints", p_page, y_page, 0.5),
            ("2 % complaints", p_few, y_few, 0.5)])

# %% [markdown]
# **Answer:** much lower, from 0.40 to 0.09: 146 false flags against 15 found.
# A small error rate on a huge class gives many false flags.
#
# **Your turn:** with 10 % complaints, find the highest line that still finds 90 of 100.

# %%
# CORE: try every threshold in steps of 0.01.
steps = [t / 100 for t in range(2, 99)]
highest = max(t for t in steps if metrics((p_page >= t).long(), y_page)["tp"] >= 90)
show(f"line at {highest:.2f}", metrics((p_page >= highest).long(), y_page))

# %% [markdown]
# **Answer:** 0.48, with 90 found and 141 false flags.
#
# ### Three tools against imbalance
#
# 1. Choose the threshold with care.
# 2. Collect, or repeat, more examples of the rare class.
# 3. **Weight the loss**, so that each rare example counts for more.
#
# Now our own model. We train two heads on the imbalanced reviews.
# One uses the plain loss. One counts each complaint 9 times.
# The reason: there are 9 ordinary reviews for each complaint.
# We stop after 40 steps, when the imbalance bites hardest.

# %%
# CORE: the chance of "complaint", and the flags at a threshold.
def predict(clf, data, threshold=0.5):
    with torch.no_grad():
        p = clf(data[0], data[1]).softmax(-1)[:, 1]
    return (p >= threshold).long(), p

# %% [markdown]
# `predict` returns the flags and the chances. We need both.
#
# **Guess first:** how many of the 100 complaints does each head find?

# %%
# CORE: a plain head and a weighted head.
plain, _ = finetune("head only", data=rare_train, steps=40)
weighted, _ = finetune("head only", data=rare_train, steps=40,
                       class_weight=torch.tensor([1.0, 9.0]))
show("plain loss", metrics(predict(plain, rare_test)[0], rare_test[2]))
show("weighted loss", metrics(predict(weighted, rare_test)[0], rare_test[2]))

# %% [markdown]
# **Answer:** the plain head finds 5. The weighted head finds 79, with 123 false flags.
# The data, the model and the number of steps were the same.
#
# There is a second tool that needs no new training: move the threshold.
# First look at the scores of the plain model.
# The **median** is the middle one: half of the scores are lower, and half are higher.

# %%
# CORE: the plain model's scores.
_, p = predict(plain, rare_test)
print(f"median score of ordinary reviews: {p[rare_test[2] == 0].median().item():.2f}")
print(f"median score of complaints      : {p[rare_test[2] == 1].median().item():.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_hills([("plain model: its scores", p, rare_test[2], 0.5)])

# %% [markdown]
# **Notice:** complaints mostly score higher than ordinary reviews. Nearly all scores are below 0.5.
# So the plain model ranks fairly well, but its scores are pushed low.

# %%
# CORE: the scores at 45 thresholds, and the best F1.
ths = np.linspace(0.02, 0.9, 45)
rows = [metrics((p >= t).long(), rare_test[2]) for t in ths]
best = int(np.argmax([r["f1"] for r in rows]))
show(f"plain, threshold {ths[best]:.2f}", rows[best])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_thresholds(ths, rows)

# %% [markdown]
# **Notice:** at 0.24 the plain model finds 68, with 70 false flags.
# At the far right there are no flags at all, so `metrics` reports a precision of 0.
#
# In real work, choose the threshold on a **validation set**: labeled data kept for such choices.
# We used the test set here only to draw the picture.
#
# ## 12. What the model forgets
#
# **Why now:** the new task works. What happened to the old one?
#
# The classifier still holds the body of a language model.
# Put the old head back, and measure the next-word loss on the held-out text.

# %%
# CORE: the next-word loss of a classifier's body, with the old head.
@torch.no_grad()
def lm_after(clf):
    return lm_loss(clf.gpt, held_out).item()

before = lm_loss(base, held_out).item()
print(f"loss before fine-tuning: {before:.3f}   "
      f"(blind guess: {np.log(len(vocab)):.3f})")

# %% [markdown]
# **Notice:** 0.824 is the number to protect.
#
# Now five ways to train. They differ in what trains and in the step size of the body.
#
# **Guess first:** which way loses the most of the old skill?

# %%
# CORE: the five ways.
ways = [("head only", "head only", 0), ("last block, lr 3e-4", "last block", 3e-4),
        ("all, lr 3e-5", "all", 3e-5), ("all, lr 3e-4", "all", 3e-4),
        ("all, lr 3e-3", "all", 3e-3)]
print([name for name, _, _ in ways])

# %% [markdown]
# Each way has a name, a choice of what trains, and a step size for the body.

# %%
# CORE: train each way, then measure both skills.
table, models = {}, {}
for name, strategy, lr in ways:
    models[name], _ = finetune(strategy, body_lr=lr)
    table[name] = (lm_after(models[name]), accuracy(models[name], test))
    print(f"{name:21s} old-task loss {table[name][0]:6.3f}   "
          f"new-task accuracy {table[name][1]:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_forgetting(table, before)

# %% [markdown]
# **Answer:** "all, lr 3e-3". Its loss goes from 0.824 to 2.004, more than double.
# It gains 1 point of accuracy over "all, lr 3e-5" (0.845 against 0.835).
#
# Head-only training leaves the body alone, so nothing is forgotten.
# The classification loss never asks the model to keep its old skill.
# So training overwrites the old skill when that helps the new one.
# This is **catastrophic forgetting**.
#
# **Your turn:** the old loss may rise by at most 0.05. You have no old text.
# Which way is best?

# %%
# CORE: keep the ways within the limit, then take the best accuracy.
allowed = {n: v for n, v in table.items() if v[0] <= before + 0.05}
pick = max(allowed, key=lambda n: allowed[n][1])
print("within the limit:", list(allowed))
print("best of them    :", pick, "->", tuple(round(v, 3) for v in allowed[pick]))

# %% [markdown]
# **Answer:** all layers at 3e-5, with loss 0.824 and accuracy 0.835.
# The accuracy gaps between these ways are small. One run cannot settle their order.
#
# ### A run with a mistake: watch only the new task
#
# Somebody compares the accuracies, takes the highest, and ships it.
# **Guess first:** what will the chosen model do when asked for the next word?

# %%
# CORE: choose by accuracy only, then ask the model to write.
chosen = max(table, key=lambda n: table[n][1])
print("chosen:", chosen, "  accuracy:", round(table[chosen][1], 3))
for text in ["the soup was tasty", "the soup was bland"]:
    print(f"before: {text} -> {next_words(base, text)}")
    print(f"after : {text} -> {next_words(models[chosen].gpt, text)}")

# %% [markdown]
# **Notice:** "sadly", "happily" and "angrily" are gone from the top words.
# The accuracy never showed this.
# **The fix:** put the old head back and measure the old skill before you ship.
#
# ## 13. Rehearsal: mix old text back in
#
# **Why now:** you may need both skills. One cure is to keep some old data in the training.
#
# This is called **rehearsal**. We use the step size that did the most damage, 3e-3.

# %%
# CORE: a classifier with every weight trainable, the old head included.
torch.manual_seed(0); random.seed(1)
clf = Classifier(copy.deepcopy(base))
set_trainable(clf, "all")
clf.gpt.lm_head.requires_grad_(True)
opt = torch.optim.AdamW([{"params": clf.head.parameters(), "lr": 3e-3},
                         {"params": clf.gpt.parameters(), "lr": 3e-3}])

# %% [markdown]
# **Notice:** the old head must train too, because the old loss now counts.
#
# **Guess first:** will the old-task loss end near 0.82, or near 2?

# %%
# CORE: each step learns the labels and 32 old sentences at once.
ids, lengths, y, _ = train
for step in range(100):
    rehearsal, _ = pad_batch(random.sample(corpus_ids, 32))
    loss = F.cross_entropy(clf(ids, lengths), y) + lm_loss(clf.gpt, rehearsal)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"all, lr 3e-3, with rehearsal: old-task loss {lm_after(clf):.3f}   "
      f"new-task accuracy {accuracy(clf, test):.3f}")

# %% [markdown]
# **Notice:** the old-task loss is back near its start of 0.824.

# %%
# CORE: add the rehearsal run to the table.
table["all, lr 3e-3, rehearsal"] = (lm_after(clf), accuracy(clf, test))
print("rows in the table:", len(table))

# %% [markdown]
# Now the figure has a sixth row.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_forgetting(table, before)

# %% [markdown]
# **Answer:** near 0.82, not near 2. It ends at 0.817, and the accuracy is 0.878.
# The price: you need the old data, or something like it.
#
# Other cures: freeze more, take smaller steps, or make a change you can remove (week 30).
# Forgetting matters when the same model must still do the old job.
#
# ## On your own machine
#
# With internet access and the `transformers` library, you start from a downloaded model.
# The library attaches the new head for you.
# For decoder models it reads the last token that is not padding, as we did.
#
# ```python
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# import torch
#
# name = "gpt2"
# tok = AutoTokenizer.from_pretrained(name)
# tok.pad_token = tok.eos_token                      # GPT-2 has no padding token
# model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
# model.config.pad_token_id = tok.pad_token_id
#
# for p in model.transformer.parameters():           # freeze the body...
#     p.requires_grad = False
# for p in model.transformer.h[-1].parameters():     # ...then open the last block
#     p.requires_grad = True
#
# batch = tok(["great soup", "the room was filthy"], padding=True, return_tensors="pt")
# out = model(**batch, labels=torch.tensor([0, 1]))
# out.loss.backward()
# ```
#
# ## Recap
#
# | Idea | The number to remember |
# |---|---|
# | New head | 98 numbers, against 93,648 in the model |
# | Test accuracy | 0.48 from scratch, 0.81 to 0.83 from pretrained |
# | Read position | 0.49 from the first word, 0.80 from the last |
# | Rare class | accuracy 0.90, and no complaint found |
# | Forgetting | old loss 0.82 to 2.00, or 0.82 with rehearsal |
#
# - Pretraining on text with no labels builds knowledge that a few labels can reuse.
# - Replace the head. In a decoder, read the last real token.
# - Freeze to save memory and to avoid forgetting. Open more, with small steps, when needed.
# - With rare classes, look at precision, recall and the four counts.
# - Fine-tuning can erase old skills. Measure it.
#
# Next: the practice notebook.
