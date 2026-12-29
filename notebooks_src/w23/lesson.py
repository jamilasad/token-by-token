# %% [markdown]
# # Week 23 · Training data at scale
#
# Your GPT read one small, clean file. A large model needs far more text.
# That text comes from the web, and much of it is not worth reading.
#
# This week asks one question. **What should a model read, and how do we get it there?**
#
# **What we build**
#
# 1. A generated crawl of 200 documents with known defects.
# 2. The gates: cleaning, language, rules and a perplexity filter.
# 3. Copies: a hash, shingles, MinHash and banding.
# 4. A test of what copies do to validation loss.
# 5. Tokens in shards, windows, batches, and the speed of the loader.
#
# **How real work differs.** A real crawl has billions of pages.
# So every stage runs on many machines and reads files, not a Python list.
# The logic of each stage is the same as here.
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
# | Blue | document A, and the input x |
# | Orange | document B |
# | Green | kept, or equal, and the target y |
# | Rose | dropped, waiting, or a mistake |
# | Teal | the true value |
# | Amber | the number we are computing now |
# | Gray | not used, or not judged yet |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Perplexity** (week 12): how surprised a model is by a text. Smaller means less surprised.
# - **Byte pairs** (week 13): text becomes a list of whole numbers, called **tokens**.
# - **Validation** (week 9): text that is kept out of training, to test the model.
# - **Batches** (week 21): the model learns to predict the next token from many short windows.

# %%
# CORE: load the libraries and fix the random numbers.
import hashlib, math, random, re, time
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.set_num_threads(2)

# %% [markdown]
# A **seed** fixes the random numbers. So your crawl is the same as the one in the lesson.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code. It teaches nothing about data.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, GREEN, ROSE = "#2747D4", "#D9601A", "#17694A", "#C62F45"
TEAL, AMBER, GRAY, INK = "#0B8A94", "#A87B00", "#8A92A6", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})
LABELS = ["good", "copy", "near copy", "spam", "not English", "garbled"]


def page_hash(text, seed):
    """The small hash of the page's simulators. Used only for the MinHash table."""
    m = 0xFFFFFFFF
    h = (2166136261 ^ ((seed + 1) * 0x9E3779B1)) & m
    for ch in text:
        h = ((h ^ ord(ch)) * 16777619) & m
    h ^= h >> 16; h = (h * 0x85EBCA6B) & m
    h ^= h >> 13; h = (h * 0xC2B2AE35) & m
    return h ^ (h >> 16)


def _blank(w, h, width, height, title=None):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    if title:
        ax.set_title(title)
    return ax


def _card(ax, x, y, w, h, text, color, size=10, mono=False):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, alpha=0.14, lw=0))
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
            fontsize=size, family="monospace" if mono else None)


def draw_web_page(lines, keep):
    ax = _blank(10, len(lines), 6.8, 0.42 * len(lines) + 0.5,
                "One page as the crawler saves it")
    for i, line in enumerate(lines):
        _card(ax, 0.1, i + 0.08, 9.8, 0.84, line, GREEN if i in keep else GRAY)
    plt.show()


def draw_label_bars(crawl):
    counts = Counter(d["label"] for d in crawl)
    fig, ax = plt.subplots(figsize=(7.5, 3))
    y = np.arange(len(LABELS))
    ax.barh(y, [counts[k] for k in LABELS], color=[GREEN] + [GRAY] * 5)
    for i, k in enumerate(LABELS):
        ax.text(counts[k] + 1.5, i, str(counts[k]), va="center")
    ax.set_yticks(y, LABELS); ax.invert_yaxis(); ax.set_xlim(0, 125)
    ax.set_title("Our crawl: what we planted (green is good)"); plt.show()


def draw_docs(items):
    """items: list of (label, text, color)."""
    import textwrap
    wrapped = [textwrap.wrap(t, 60)[:4] for _, t, _ in items]
    total = sum(len(w) + 1.6 for w in wrapped)
    ax = _blank(10, total + 0.1, 7.6, 0.24 * total)
    y = 0.1
    for (label, _, color), body in zip(items, wrapped):
        h = len(body) + 1.3
        _card(ax, 0.05, y, 9.9, h, "", color)
        ax.text(0.2, y + 0.55, label, color=color, fontweight="bold", va="center")
        for i, line in enumerate(body):
            ax.text(0.2, y + 1.45 + i * 0.95, line, va="center", color=INK,
                    fontsize=9.5)
        y += h + 0.3
    plt.show()


def draw_scores(groups, line):
    fig, ax = plt.subplots(figsize=(7.5, 3))
    for i, (name, values) in enumerate(groups.items()):
        jitter = np.linspace(-0.25, 0.25, len(values))
        ax.scatter(values, i + jitter, s=12, color=GREEN if name == "good" else GRAY)
    ax.axvline(line, color=ROSE, lw=2)
    ax.text(line + 0.008, -0.55, f"keep if above {line}", color=ROSE, va="center")
    ax.set_yticks(range(len(groups)), list(groups))
    ax.set_ylim(len(groups) - 0.5, -0.9)
    ax.set_xlabel("share of common English words"); plt.show()


def draw_count_bars(names, values, colors, title, ylabel=""):
    fig, ax = plt.subplots(figsize=(6, 3.1))
    ax.bar(names, values, color=colors, width=0.55)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set_ylim(0, max(values) * 1.18); ax.set_title(title); ax.set_ylabel(ylabel)
    plt.show()


def draw_phrases(A, B, title):
    """Two documents as phrase cards. A shared phrase is green."""
    n = max(len(A), len(B))
    ax = _blank(n * 2.6 + 1.2, 2.2, min(11, 1.7 * n + 1), 1.9, title)
    for row, (name, mine, other, color) in enumerate(
            [("A", A, B, BLUE), ("B", B, A, ORANGE)]):
        ax.text(0.5, row * 1.1 + 0.5, name, color=color, fontweight="bold",
                ha="center", va="center", fontsize=13)
        for i, p in enumerate(mine):
            _card(ax, 1.2 + i * 2.6, row * 1.1 + 0.1, 2.4, 0.8, p,
                  GREEN if p in other else color, 10)
    plt.show()


def draw_lengths(lengths, values, line):
    fig, ax = plt.subplots(figsize=(6.4, 3))
    ax.plot(lengths, values, "o-", color=TEAL, lw=2)
    for n, v in zip(lengths, values):
        ax.annotate(f"{v:.2f}", (n, v), xytext=(6, 4), textcoords="offset points")
    ax.axhline(line, color=ROSE, ls="--")
    ax.text(1.1, line - 0.06, f"near copy from {line} on", color=ROSE)
    ax.set_xticks(lengths); ax.set_ylim(0.2, 1.0); ax.set_xlabel("words in one phrase")
    ax.set_ylabel("similarity J"); ax.set_title("Longer phrases are stricter")
    plt.show()


def draw_min_table(phrases, table, A, B):
    """Rows: phrases. Columns: hash functions. The smallest of A and of B is framed."""
    k = len(table[phrases[0]])
    ax = _blank(k + 3.2, len(phrases) + 2.2, 8, 0.45 * len(phrases) + 1.3)
    for j in range(k):
        ax.text(3.7 + j, 0.5, f"h{j + 1}", ha="center", va="center", fontweight="bold")
    for i, p in enumerate(phrases):
        owner = GREEN if p in A and p in B else BLUE if p in A else ORANGE
        ax.text(3.0, i + 1.5, p, ha="right", va="center", color=owner)
        for j in range(k):
            ax.text(3.7 + j, i + 1.5, str(table[p][j]), ha="center", va="center")
    for j in range(k):
        for doc, color, pad in [(A, BLUE, 0.06), (B, ORANGE, 0.14)]:
            i = min(range(len(phrases)),
                    key=lambda r: table[phrases[r]][j] if phrases[r] in doc else 1e18)
            ax.add_patch(plt.Rectangle((3.2 + j + pad, i + 1 + pad), 1 - 2 * pad,
                                       1 - 2 * pad, fc="none", ec=color, lw=2))
        same = min(table[p][j] for p in A) == min(table[p][j] for p in B)
        ax.text(3.7 + j, len(phrases) + 1.6, "equal" if same else "differ",
                ha="center", color=GREEN if same else ROSE)
    ax.set_title("Framed: smallest number of A (blue) and of B (orange)"); plt.show()


def draw_estimate(ks, estimates, truth):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    g = np.arange(4, 257)
    e = 2 * np.sqrt(truth * (1 - truth) / g)
    low, high = np.clip(truth - e, 0, 1), np.clip(truth + e, 0, 1)
    ax.fill_between(g, low, high, color=TEAL, alpha=0.12, label="two typical errors")
    ax.axhline(truth, color=TEAL, lw=2, label=f"true value {truth:.2f}")
    ax.plot(ks, estimates, "o-", color=AMBER, lw=2, label="estimate")
    for k, v in zip(ks, estimates):
        ax.annotate(f"{v:.2f}", (k, v), xytext=(4, -13), textcoords="offset points")
    ax.set_xscale("log", base=2); ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_ylim(-0.14, 1.1); ax.set_xlabel("number of hash functions")
    ax.legend(loc="lower right"); plt.show()


def draw_pairs(rows):
    """rows: list of (name, shared, only A, only B)."""
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    for i, (name, shared, a, b) in enumerate(rows):
        ax.barh(i, shared, color=GREEN, label="in both" if i == 0 else None)
        ax.barh(i, a, left=shared, color=BLUE, label="only in A" if i == 0 else None)
        ax.barh(i, b, left=shared + a, color=ORANGE,
                label="only in B" if i == 0 else None)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("number of members"); ax.set_title("Three of the 240 test pairs")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5)); plt.show()


def draw_error(true_j, est_j, K):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.scatter(true_j, est_j, s=12, color=AMBER, alpha=0.7, label="estimates")
    g = np.linspace(0, 1, 50); e = 2 * np.sqrt(g * (1 - g) / K)
    ax.plot(g, g, color=TEAL)
    ax.fill_between(g, g - e, g + e, color=TEAL, alpha=0.15,
                    label="two predicted errors")
    ax.set_xlabel("true similarity J"); ax.set_ylabel("MinHash estimate")
    ax.set_title(f"MinHash with {K} hash functions"); ax.legend(); plt.show()


def draw_bands(sigA, sigB, rows):
    """Eight bands of two signatures. A band that is equal is green."""
    ax = _blank(8 * 1.25 + 0.8, 2.3, 9, 2.1, "The first 8 of the 32 bands of 4")
    for row, (name, sig, other, color) in enumerate(
            [("A", sigA, sigB, BLUE), ("B", sigB, sigA, ORANGE)]):
        ax.text(0.35, row * 1.1 + 0.55, name, color=color, fontweight="bold",
                ha="center", va="center", fontsize=13)
        for b in range(8):
            part = slice(b * rows, (b + 1) * rows)
            same = (sig[part] == other[part]).all()
            _card(ax, 0.8 + b * 1.25, row * 1.1 + 0.1, 1.15, 0.85,
                  f"band {b + 1}\n" + ("equal" if same else "differs"),
                  GREEN if same else GRAY, 9)
    plt.show()


def draw_band_curve():
    s = np.linspace(0, 1, 200)
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for b, r, style in [(32, 4, "-"), (16, 8, "--"), (8, 16, ":")]:
        ax.plot(s, 1 - (1 - s ** r) ** b, style, color=INK, label=f"{b} bands of {r}")
    for j in (0.3, 0.8):
        v = 1 - (1 - j ** 4) ** 32
        ax.plot(j, v, "o", color=AMBER, ms=9)
        ax.annotate(f"{v:.2f}", (j, v), xytext=(-30, 4), textcoords="offset points")
    ax.set_xlabel("true similarity"); ax.set_ylabel("chance of being compared")
    ax.legend(); ax.set_title("Banding acts like a threshold"); plt.show()


def draw_tiles(crawl, marked, title):
    """One tile per document. Green tiles are good. A frame marks the chosen ones."""
    ax = _blank(20, 10, 8, 4.2, title)
    for i, d in enumerate(crawl):
        x, y = i % 20, i // 20
        ax.add_patch(plt.Rectangle((x + 0.08, y + 0.08), 0.84, 0.84,
                                   fc=GREEN if d["label"] == "good" else GRAY,
                                   alpha=0.45, lw=0))
        if d["text"] in marked:
            ax.add_patch(plt.Rectangle((x + 0.1, y + 0.1), 0.8, 0.8, fc="none",
                                       ec=BLUE, lw=2.4))
    plt.show()


def draw_perplexity(groups):
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    for i, (name, values) in enumerate(groups.items()):
        ax.scatter(values, i + np.linspace(-0.2, 0.2, len(values)), s=13,
                   color=GREEN if name == "good" else GRAY)
        ax.plot(np.mean(values), i, "|", ms=24, mew=3, color=AMBER)
    ax.set_yticks(range(len(groups)), list(groups)); ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
    ax.set_xlabel("perplexity (log scale). Amber mark: the mean")
    ax.set_title("One number separates most of the junk"); plt.show()


def draw_funnel(log):
    fig, ax = plt.subplots(figsize=(8, 3.3))
    for i, (name, left, gone) in enumerate(log):
        lost = sum(gone.values())
        ax.barh(i, left, color=GREEN)
        ax.barh(i, lost, left=left, color=ROSE, alpha=0.75)
        ax.text(left + lost + 3, i, f"{left} left" + (f", {lost} dropped" if i else ""),
                va="center")
    ax.set_yticks(range(len(log)), [r[0] for r in log]); ax.invert_yaxis()
    ax.set_xlim(0, 280); ax.set_title("After each gate: green kept, rose dropped")
    plt.show()


def draw_twice(distinct, twice):
    ax = _blank(20, 8, 8, 3.4,
                f"{distinct} distinct texts; rose tiles are second copies")
    for i in range(distinct + twice):
        ax.add_patch(plt.Rectangle((i % 20 + 0.08, i // 20 + 0.08), 0.84, 0.84,
                                   fc=GREEN if i < distinct else ROSE, alpha=0.6, lw=0))
    plt.show()


def draw_stream(tokens, frames=(), title=""):
    """Tokens in rows of 8. frames: list of (start, length, color, name)."""
    per = 8
    rows = math.ceil(len(tokens) / per)
    ax = _blank(per * 1.2, rows * 1.15, 8.5, 0.62 * rows + 0.5, title)
    for i, t in enumerate(tokens):
        _card(ax, i % per * 1.2 + 0.05, i // per * 1.15 + 0.15, 1.1, 0.75, t,
              GRAY if t != "<end>" else INK, 10)
    for start, length, color, name in frames:
        for i in range(start, start + length):
            ax.add_patch(plt.Rectangle((i % per * 1.2 + 0.09, i // per * 1.15 + 0.19),
                                       1.02, 0.67, fc="none", ec=color, lw=2.5))
        ax.text(start % per * 1.2 + 0.1, start // per * 1.15 + 0.1, name, color=color,
                fontsize=9, fontweight="bold")
    plt.show()


def draw_usage(n, T, strides):
    """How often each token is a target, for each stride."""
    fig, axes = plt.subplots(len(strides), 1, figsize=(7.5, 1.5 * len(strides)),
                             sharex=True)
    for ax, s in zip(axes, strides):
        used = np.zeros(n)
        for i in range(0, n - T, s):
            used[i + 1:i + T + 1] += 1
        ax.bar(range(n), used, color=GREEN)
        ax.bar(range(1, n), 0.15 * (used[1:] == 0), color=ROSE)
        ax.set_title(f"stride {s}", fontsize=10.5); ax.set_ylim(0, 4.4)
        ax.set_yticks([0, 2, 4])
    axes[-1].set_xlabel("position in the stream (rose: never a target)")
    plt.tight_layout(); plt.show()


def draw_xy(x, y, title, cell=1.0):
    """Two rows of cards. Numbers are bytes, words are shown as they are."""
    x, y = list(x), list(y)
    ax = _blank(len(x) * cell + 1.3, 2.2, 0.55 * len(x) * cell + 1, 1.8, title)
    for row, (name, values, color) in enumerate([("x", x, BLUE), ("y", y, GREEN)]):
        ax.text(0.45, row * 1.1 + 0.5, name, color=color, fontweight="bold",
                ha="center", va="center", fontsize=13)
        for i, v in enumerate(values):
            if not isinstance(v, str):
                v = chr(v) if 32 < v < 127 else "␣" if v == 32 else "·"
            _card(ax, 1 + i * cell + 0.05, row * 1.1 + 0.1, cell - 0.1, 0.8, v,
                  color, 11, True)
    plt.show()


def draw_wait(load_time, gpu_time, batches=4):
    fig, ax = plt.subplots(figsize=(8, 1.8))
    t = 0.0
    for _ in range(batches):
        wait = max(0.0, load_time - gpu_time)
        ax.barh(0, wait, left=t, color=ROSE)
        ax.barh(0, gpu_time, left=t + wait, color=GREEN)
        t += wait + gpu_time
    ax.set_yticks([0], ["GPU"]); ax.set_xlabel("seconds")
    ax.set_title("Rose: the GPU waits. Green: it computes."); plt.show()


def draw_rates(rates):
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    names = list(rates)
    ax.barh(names, [rates[n] for n in names], color=[BLUE, ORANGE, AMBER])
    for i, n in enumerate(names):
        ax.text(rates[n] * 1.15, i, f"{rates[n]:,.0f}", va="center")
    ax.set_xscale("log"); ax.set_xlim(1e3, 1e8); ax.invert_yaxis()
    ax.set_xlabel("tokens per second (log scale)"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. The crawl
#
# A **crawl** is a large collection of web pages, saved by a program.
# It saves each page as it finds it: title, menus, banners and article.
#
# Here is one page. **Guess first:** how many of the seven lines are worth reading?

# %%
# CORE: one page as the crawler saves it.
page = ["<title>Bread – My Kitchen</title>", "Home | Menu | Sign in",
        "Accept all cookies",
        "Bread rises because yeast eats sugar",
        "and gives off gas.",
        "Share this page", "All rights reserved"]
print("\n".join(page))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_web_page(page, keep={3, 4})

# %% [markdown]
# **Answer:** two of seven. The other five are parts of the site, not of the article.
#
# ### A crawl with known defects
#
# We write short articles from templates. Then we damage the collection as the web does.
# We plant the defects ourselves, so we know the right answer for every document.
# On real data you never have that.
#
# First the words that the templates use.

# %%
# CORE: the words for the articles, part 1.
THINGS = ["kettle", "bridge", "garden", "violin", "harbor", "telescope", "oven",
          "bicycle", "library", "windmill", "clock", "lantern", "canoe", "loom",
          "greenhouse"]
PEOPLE = ["the baker", "a young engineer", "the teacher", "my neighbor", "the captain",
          "an old gardener", "the librarian", "a visiting student"]
VERBS = ["repaired", "painted", "measured", "studied", "moved", "cleaned", "described",
         "borrowed"]
print(len(THINGS), "things,", len(PEOPLE), "people,", len(VERBS), "verbs")

# %% [markdown]
# **Notice:** these short lists can already make very many different sentences.

# %%
# CORE: the words for the articles, part 2.
WHEN = ["in the spring", "before the storm", "on a quiet morning",
        "after the market closed", "during the long winter", "at the end of the week"]
WHY = ["because the old one had started to leak", "because nobody else had the time",
       "so that the children could use it", "since the instructions were lost",
       "because the wood had begun to rot",
       "so that it would be ready for the festival"]
print(len(WHEN), "times,", len(WHY), "reasons")

# %% [markdown]
# Each article also ends with one of six closing sentences.

# %%
# CORE: the closing sentences.
ENDS = ["It took three days and a good deal of patience.",
        "The result was better than anyone expected.",
        "In the end the work had to be done twice.",
        "A small crowd came to watch.",
        "The notes from that day are still in the town archive.",
        "Nobody has touched it since."]
print(len(ENDS), "endings")

# %% [markdown]
# Now one function writes one article. `rng` is our own random number maker.

# %%
# CORE: one function that writes one article.
rng = random.Random(0)

def article():
    a, b = rng.sample(THINGS, 2)
    p, q = rng.sample(PEOPLE, 2)
    return (f"{p.capitalize()} {rng.choice(VERBS)} the {a} {rng.choice(WHEN)} "
            f"{rng.choice(WHY)}. Then {q} {rng.choice(VERBS)} the {b} "
            f"{rng.choice(WHEN)}, and the {a} was left near the "
            f"{rng.choice(THINGS)}. {rng.choice(ENDS)}")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `rng.sample(THINGS, 2)` | Takes two different things, `a` and `b`. |
# | `rng.sample(PEOPLE, 2)` | Takes two different people, `p` and `q`. |
# | `rng.choice(...)` | Takes one item of a list at random. |
# | `return (f"...")` | Puts the pieces into three sentences. |

# %%
# CORE: the junk that the web adds.
NAV = ["Home | Products | About us | Contact", "Accept all cookies",
       "Sign in to your account", "Subscribe to our newsletter", "All rights reserved"]
SPAM = ["buy cheap watches now cheap watches best price cheap watches",
        "click here to win click here to win click here",
        "free coins free coins free coins get free coins today"]
print(len(NAV), "menu lines,", len(SPAM), "spam lines")

# %% [markdown]
# **Notice:** menu lines go around a page. Spam lines are a whole page.

# %%
# CORE: a few pages that are not in English.
OTHER = ["Der alte Mann ging jeden Morgen mit seinem Hund am Fluss entlang "
         "und kaufte danach frisches Brot.",
         "La maison au bout de la rue est vide depuis que la famille est partie "
         "vivre dans le sud.",
         "El tren de la tarde llega siempre con retraso cuando llueve mucho "
         "en las montañas."]
print(len(OTHER), "sentences in German, French and Spanish")

# %% [markdown]
# We are ready to fill the crawl. Each entry keeps its text and a hidden label.

# %%
# CORE: 110 good articles.
originals = [article() for _ in range(110)]
crawl = [{"text": t, "label": "good"} for t in originals]
print(len(crawl), "documents")

# %% [markdown]
# **Notice:** `originals` keeps the clean texts. We use it later to check our gates.

# %%
# CORE: 25 exact copies, each wrapped in different menu lines.
for t in rng.sample(originals, 25):
    wrapped = rng.choice(NAV) + "\n" + t + "\n" + rng.choice(NAV)
    crawl.append({"text": wrapped, "label": "copy"})
print(len(crawl), "documents")

# %% [markdown]
# **Notice:** the article inside a copy is unchanged. Only the lines around it differ.

# %%
# CORE: 25 near copies, each with one word changed.
for t in rng.sample(originals, 25):
    w = t.split()
    w[rng.randrange(3, len(w) - 3)] = "wooden"
    crawl.append({"text": " ".join(w), "label": "near copy"})
print(len(crawl), "documents")

# %% [markdown]
# **Notice:** a near copy differs from its original in one word.

# %%
# CORE: spam, other languages and garbled symbols.
for _ in range(16):
    crawl.append({"text": rng.choice(SPAM) + " " + rng.choice(SPAM), "label": "spam"})
for _ in range(12):
    text = rng.choice(OTHER) + " " + rng.choice(OTHER)
    crawl.append({"text": text, "label": "not English"})
for _ in range(12):
    text = "".join(rng.choice("#%&@<>=0123456789 xqz{}[]") for _ in range(120))
    crawl.append({"text": text, "label": "garbled"})

# %% [markdown]
# **Notice:** these 40 pages are never worth reading.
#
# Two articles also get an email address. Then we shuffle everything but the first page.

# %%
# CORE: add two email addresses, then shuffle.
crawl[3]["text"] += " Write to mira.example@post.example for details."
crawl[8]["text"] += " Questions go to office@harbor.example or to the town hall."
rest = crawl[1:]; rng.shuffle(rest); crawl = crawl[:1] + rest
print(len(crawl), "documents:", dict(Counter(d["label"] for d in crawl)))

# %% [markdown]
# Now draw the crawl before we use it. First the counts, then three documents.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_label_bars(crawl)

# %%
# CORE: the first document, and one spam and one garbled one.
spam_doc = next(d["text"] for d in crawl if d["label"] == "spam")
garbled_doc = next(d["text"] for d in crawl if d["label"] == "garbled")
print("first document:\n", crawl[0]["text"])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_docs([("good", crawl[0]["text"], GREEN), ("spam", spam_doc, GRAY),
           ("garbled", garbled_doc, GRAY)])

# %% [markdown]
# **Notice:** you can tell these three apart at once. Now a program has to do it.
#
# A real team also records the source and the terms of every document.
#
# ## 2. The gates: cleaning and language
#
# **Why now:** a raw crawl is mostly not worth reading. So we send it through gates.
#
# The first gate removes **boilerplate**: the menus and banners around a page.
# A real cleaner learns which lines repeat across one site. Here a short list is enough.

# %%
# CORE: drop the lines that are page furniture.
BOILER = re.compile(r"(cookies|sign in|subscribe|all rights reserved|\|)", re.I)

def strip_boilerplate(text):
    lines = [l.strip() for l in text.split("\n")]
    return " ".join(l for l in lines if l and not BOILER.search(l))

print(strip_boilerplate("\n".join(page)))

# %% [markdown]
# **Notice:** the title and "Share this page" slipped through. Our list does not name them.
# A filter is a guess. So read what it keeps and what it removes.
#
# Now a copy from the crawl. **Guess first:** which lines disappear?

# %%
# CORE: before and after, on one copy.
example = next(d["text"] for d in crawl if d["label"] == "copy")
print("BEFORE\n" + example + "\n\nAFTER\n" + strip_boilerplate(example))

# %% [markdown]
# **Answer:** the first and the last line. The article stays whole.
#
# The next gate asks for the language. It counts very common English words.

# %%
# CORE: the share of very common English words.
COMMON = set("the of and to a in is it that was on for with as so had be at by not has "
             "have this from or an in then".split())

def words(text):
    return re.findall(r"[^\W\d_]+", text.lower())

def english_score(text):
    w = words(text)
    return sum(x in COMMON for x in w) / max(1, len(w))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `COMMON` | A set of very frequent English words. |
# | `words(text)` | The words of the text, in small letters. Digits and symbols are skipped. |
# | `sum(x in COMMON ...)` | How many words are in the set. |
# | `max(1, len(w))` | Stops a division by zero for a text without words. |
#
# **Guess first:** which of these two sentences scores higher?

# %%
# CORE: an English sentence and a German one.
for s in ["The tide comes in twice a day on most coasts.",
          "Der Hund lief durch den Wald und kam erst am Abend nach Hause."]:
    print(f"{english_score(s):.2f}  {s}")

# %% [markdown]
# **Answer:** the English one. The German sentence has no word in the set.
#
# Now the whole crawl, one label at a time.

# %%
# CORE: the scores for each label.
scores = {lab: [english_score(strip_boilerplate(d["text"]))
                for d in crawl if d["label"] == lab]
          for lab in ["good", "not English", "spam", "garbled"]}
for lab, s in scores.items():
    low, mean, high = min(s), np.mean(s), max(s)
    print(f"{lab:>12}  lowest {low:.2f}  mean {mean:.2f}  highest {high:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_scores(scores, 0.12)

# %% [markdown]
# **Notice:** English articles stand far from the other languages and the garbled text.
# Some spam scores above the line, and some below. It has few common words.
# So this gate also catches spam, although nobody asked it to.
#
# ## 3. Exact copies
#
# **Why now:** one gate is still missing, the one for copies. First the exact ones.
#
# Copies cost compute, give some texts too much weight, and leak into validation.
# To compare every pair is far too slow.
#
# **Guess first:** ten documents, each compared with every other once. How many comparisons?

# %%
# CORE: the number of pairs.
for n in [10, 1_000_000_000]:
    print(f"{n:>13,} documents: {n * (n - 1) // 2:.1e} pairs")

# %% [markdown]
# **Answer:** 45 for ten documents. A billion documents need about 5 × 10^17.
#
# A **hash function** turns any text into a number of fixed size.
# Equal texts give equal numbers. So we store the numbers and never compare pairs.

# %%
# CORE: the fingerprint of a text, on two tiny texts.
def fingerprint(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()

for t in ["a cat", "A   Cat", "a car"]:
    print(f"{t!r:10} {fingerprint(t)[:8]}")

# %% [markdown]
# | Line | What it does | Value for `"A   Cat"` |
# |---|---|---|
# | `text.lower()` | Small letters. | `"a   cat"` |
# | `" ".join(... .split())` | One space between words. | `"a cat"` |
# | `hashlib.sha256(...)` | Turns the text into a number. | a long number |
# | `.hexdigest()` | Writes it with 64 characters. | `51e46741...` |
#
# We print the first 8 characters. Capitals and spaces do not count. One letter counts.
#
# **Guess first:** two sentences differ in one word of 23. How much of the number changes?

# %%
# CORE: Friday against Sunday.
hours = ("The library opens at nine in the morning and closes at six, and on {} "
         "it stays open until eight in the evening.")
fri, sun = (fingerprint(hours.format(day)) for day in ["Friday", "Sunday"])
print(fri[:8], sun[:8])
print("characters equal by position:", sum(a == b for a, b in zip(fri, sun)), "of 64")

# %% [markdown]
# **Answer:** nearly all of it. The few equal characters are equal by chance.
#
# Now keep the first document for each fingerprint.

# %%
# CORE: keep the first document for each fingerprint.
def exact_dedup(texts):
    """Return the positions of the texts to keep."""
    seen, keep = set(), []
    for i, t in enumerate(texts):
        if (h := fingerprint(t)) not in seen:
            seen.add(h); keep.append(i)
    return keep

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `seen` | The set of fingerprints met so far. |
# | `h := fingerprint(t)` | Computes the fingerprint and names it `h`. |
# | `keep.append(i)` | Keeps a text only when its fingerprint is new. |
#
# **Guess first:** we planted 25 wrapped copies. How many does the set find without cleaning?

# %%
# CORE: without cleaning first, and after cleaning.
raw = [d["text"] for d in crawl]
clean = [strip_boilerplate(t) for t in raw]
removed_raw = len(raw) - len(exact_dedup(raw))
removed_clean = len(clean) - len(exact_dedup(clean))
print("removed without cleaning first:", removed_raw)
print("removed after cleaning        :", removed_clean)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_count_bars(["hash the raw page", "clean, then hash"], [removed_raw, removed_clean],
                [ROSE, GREEN], "Copies found (the run with a mistake is rose)")

# %% [markdown]
# **Notice:** without cleaning, copies hide behind different menus.
# After cleaning we find 37: the 25 planted copies and 12 other repeats.
# The other repeats are spam and foreign pages, which are built from a few lines.
# **Clean first, then hash.**
#
# ## 4. Near copies
#
# **Why now:** the fingerprint misses a copy with one changed word.
# So we need a way to measure how alike two texts are.
#
# A **shingle** is a short phrase of neighboring words. We slide a small frame over a text.
# The **Jaccard similarity** J is the number of shared phrases divided by all phrases.

# %%
# CORE: the phrases of a text, and the Jaccard similarity of two sets.
def shingles(text, n=3):
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}

def jaccard(a, b):
    return len(a & b) / len(a | b)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `w[i:i + n]` | The `n` words that start at word `i`. |
# | `{...}` | A set: each phrase is counted once. |
# | `a & b` | The phrases in both sets. |
# | `a \| b` | The phrases in either set. |
#
# **Guess first:** "the cat sat down" and "the cat sat still". What is J with two words?

# %%
# CORE: the cat sentences.
A, B = shingles("the cat sat down", 2), shingles("the cat sat still", 2)
print(sorted(A))
print(sorted(B))
print("J:", jaccard(A, B))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_phrases(sorted(A, key="the cat cat sat sat down".find),
             sorted(B, key="the cat cat sat sat still".find), "Green: in both")

# %% [markdown]
# **Answer:** 2 phrases are in both and 4 are in all, so J = 0.50.
#
# **Guess first:** use one word per phrase. Does J fall, stay or rise? Then shuffle the words of B.

# %%
# CORE: one word or two, and a shuffled sentence.
for b in ["the cat sat still", "sat cat the down"]:
    for n in [1, 2]:
        j = jaccard(shingles("the cat sat down", n), shingles(b, n))
        print(f"{b!r}, {n} word(s): J = {j:.2f}")

# %% [markdown]
# **Answer:** J rises to 0.60. One changed word now breaks only one phrase.
# The shuffled sentence has J = 1.00 with single words. Single words do not know order.
#
# A longer pair shows the choice of phrase length.

# %%
# CORE: two sentences that differ in one word, for 1 to 5 words per phrase.
fox = "the quick brown fox jumps over the lazy dog near the old stone bridge at night"
fox2 = fox.replace("lazy", "sleepy")
lengths = [1, 2, 3, 4, 5]
js = [jaccard(shingles(fox, n), shingles(fox2, n)) for n in lengths]
print([round(j, 2) for j in js])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_lengths(lengths, js, 0.6)

# %% [markdown]
# **Notice:** with a threshold of 0.60, phrases of 3 words are the longest that still catch it.
#
# ## 5. A short signature: MinHash
#
# **Why now:** to compare full sets of phrases is too slow for billions of texts.
# We need a short summary of each.
#
# Give every phrase a number with a hash function. Each document keeps its **smallest** number.
# The page uses a small hash with numbers from 0 to 99. We use it for this one table.

# %%
# CORE: six hash functions on the two cat sentences.
s1 = shingles("the cat sat on the mat", 2)
s2 = shingles("the cat sat on the sofa", 2)
pile = ["the cat", "cat sat", "sat on", "on the", "the mat", "the sofa"]
table = {p: [page_hash(p, k * 17 + 3) % 100 for k in range(6)] for p in pile}
min1 = [min(table[p][k] for p in s1) for k in range(6)]
min2 = [min(table[p][k] for p in s2) for k in range(6)]
print("A:", min1, "\nB:", min2)

# %% [markdown]
# **Notice:** each list is a short summary of one sentence: six numbers.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_min_table(pile, table, s1, s2)

# %%
# CORE: the share of equal columns against the true value.
equal = sum(a == b for a, b in zip(min1, min2))
print(f"estimate {equal}/6 = {equal / 6:.2f}   true J = {jaccard(s1, s2):.2f}")

# %% [markdown]
# **Notice:** 4 of 6 columns agree, and J is 4/6 too.
# Every phrase of the pile is equally likely to get the smallest number.
# The two documents agree when that winner is in both. So the chance of agreeing is J.
#
# Six functions are a small sample. **Guess first:** what do 4, 16, 64 and 256 functions give?
# We use the fox pair with 2 words per phrase.

# %%
# CORE: more functions on the fox pair.
F1, F2 = shingles(fox, 2), shingles(fox2, 2)
ks = [4, 16, 64, 256]
def agrees(k):
    seed = k * 31 + 7
    return min(page_hash(p, seed) for p in F1) == min(page_hash(p, seed) for p in F2)
estimates = [sum(agrees(k) for k in range(m)) / m for m in ks]
print("true J   :", round(jaccard(F1, F2), 2))
print("estimates:", [round(e, 2) for e in estimates])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_estimate(ks, estimates, jaccard(F1, F2))

# %% [markdown]
# **Notice:** with 4 functions no column agrees. With more functions the estimate settles.
#
# The **typical error** of an estimate from K functions is $\sqrt{J(1-J)/K}$.
# It is the standard error of week 5, for yes-or-no answers.
# For half the error you need four times as many functions.
#
# ### MinHash from scratch
#
# Our pipeline needs many hash functions. First turn each phrase into one whole number $x$.
# Then use $h_j(x) = (a_j x + b_j) \bmod p$. Here `mod` means the remainder after division.
# Each random pair $(a_j, b_j)$ is a different hash function.

# %%
# CORE: draw the numbers for 128 hash functions.
P = (1 << 31) - 1          # a large prime number
K = 128
hash_rng = np.random.default_rng(0)
a_coef = hash_rng.integers(1, P, size=K, dtype=np.int64)
b_coef = hash_rng.integers(0, P, size=K, dtype=np.int64)
print(len(a_coef), "pairs; the first:", a_coef[0], b_coef[0])

# %% [markdown]
# **Notice:** `P` is $2^{31} - 1$, so the products still fit in 64-bit whole numbers.

# %%
# CORE: the signature of a set of phrases.
def to_int(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") % P

def signature(sh):
    x = np.array([to_int(s) for s in sh], dtype=np.int64)        # (phrases,)
    h = (a_coef[:, None] * x[None, :] + b_coef[:, None]) % P     # (K, phrases)
    return h.min(axis=1)                                         # smallest per function

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `to_int` | Turns one phrase into one whole number below `P`. |
# | `x = ...` | One number for each phrase of the text. |
# | `h = ...` | Every function applied to every phrase: a table with 128 rows. |
# | `h.min(axis=1)` | The smallest number of each row. This list is the **signature**. |
#
# A signature has one size, 128 numbers, for a short note and for a book.

# %%
# CORE: the estimate for the small cat pair.
sigA, sigB = signature(A), signature(B)
print("signature length:", len(sigA), "  first five of A:", sigA[:5])
print("share of equal minimums:", (sigA == sigB).mean(), "  true J:", jaccard(A, B))

# %% [markdown]
# **Notice:** the estimate is close to 0.5, not exactly 0.5.
#
# Is the estimate good in general? We make pairs of sets whose similarity we choose.
# Each member is in both sets, only in A, or only in B.

# %%
# CORE: a pair of sets with a chosen overlap.
def pair_with_similarity(shared, only, tag):
    common = {f"{tag}-c{i}" for i in range(shared)}
    return (common | {f"{tag}-a{i}" for i in range(only)},
            common | {f"{tag}-b{i}" for i in range(only)})

X, Y = pair_with_similarity(60, 31, 0)
print(len(X), len(Y), "members;  J =", round(jaccard(X, Y), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_pairs([("pair 1", 0, 61, 61), ("pair 13", 60, 31, 31), ("pair 24", 115, 3, 3)])

# %% [markdown]
# **Guess first:** 240 such pairs, 128 functions. How large is the typical error?

# %%
# CORE: estimate the similarity of 240 pairs.
true_j, est_j = [], []
for t in range(240):
    shared = (t % 24) * 5
    X, Y = pair_with_similarity(shared, (120 - shared) // 2 + 1, t)
    true_j.append(jaccard(X, Y)); est_j.append((signature(X) == signature(Y)).mean())
true_j, est_j = np.array(true_j), np.array(est_j)

# %% [markdown]
# **Notice:** the shared count runs from 0 to 115, so J covers almost 0 to 1.

# %%
# CORE: the measured error against the formula.
measured = np.sqrt(np.mean((est_j - true_j) ** 2))
predicted = np.sqrt(np.mean(true_j * (1 - true_j) / K))
print("measured error (root mean square):", round(float(measured), 4))
print("predicted error                  :", round(float(predicted), 4))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_error(true_j, est_j, K)

# %% [markdown]
# **Notice:** the formula predicts the error we measure.
#
# ### Which pairs do we compare?
#
# Short signatures are fast to compare. But there are still far too many pairs.
# The trick: cut each signature into **bands**, here 32 bands of 4 numbers.
# Two documents are compared only if one whole band is equal.
# This is called **locality-sensitive hashing**.
#
# The chance of "at least one" is 1 minus the chance of "none" (week 5).

# %%
# CORE: the chance of being compared, for two similarities.
bands, rows = 32, 4                       # 32 x 4 = 128
for s in [0.8, 0.3]:
    one = s ** rows
    any_band = 1 - (1 - one) ** bands
    print(f"J = {s}:  one band {one:.3f}   at least one of 32: {any_band:.2f}")

# %% [markdown]
# **Notice:** similar pairs are almost surely compared. Most unlike pairs are never looked at.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bands(signature(F1), signature(F2), rows)

# %% [markdown]
# **Notice:** this is the fox pair, with J = 0.76. One equal band is enough to compare them.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_band_curve()

# %% [markdown]
# **Notice:** the curve with 32 bands of 4 rises between 0.2 and 0.6.
#
# Now the near-copy gate. It keeps the first document of every group.

# %%
# CORE: drop near copies, comparing only documents that share a band.
def near_dedup(texts, threshold=0.6, n=3):
    """Returns the kept positions and the number of comparisons."""
    sigs = [signature(shingles(t, n)) for t in texts]
    buckets, keep, compared = defaultdict(list), [], 0
    for i, sig in enumerate(sigs):
        keys = [(b, sig[b * rows:(b + 1) * rows].tobytes()) for b in range(bands)]
        candidates = {j for k in keys for j in buckets[k]}
        compared += len(candidates)
        if any((sig == sigs[j]).mean() >= threshold for j in candidates):
            continue                        # a near copy of something already kept
        keep.append(i)
        for k in keys:
            buckets[k].append(i)
    return keep, compared

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `sigs` | One signature for each text. |
# | `buckets` | For each band value, the kept documents that have it. |
# | `keys` | The 32 bands of this signature. |
# | `candidates` | Kept documents that share at least one band. |
# | `>= threshold` | A near copy if enough of the 128 numbers agree. |
# | `buckets[k].append(i)` | A new document enters its 32 buckets. |
#
# **Guess first:** after the exact copies, 163 texts are left. All pairs would be 13,203.

# %%
# CORE: run the near-copy gate on the unique texts.
unique = [clean[i] for i in exact_dedup(clean)]
kept, compared = near_dedup(unique)
n = len(unique)
print(f"{n} documents, {n - len(kept)} near copies removed")
print(f"pairs compared: {compared} in place of {n * (n - 1) // 2}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_count_bars(["all pairs", "with bands"], [n * (n - 1) // 2, compared],
                [GRAY, AMBER], "Comparisons needed")

# %% [markdown]
# **Notice:** bands skip almost every pair.
# Real pipelines use phrases of several words and a threshold such as 0.8.
#
# ## 6. Quality
#
# **Why now:** copies are gone. The harder question is which text is good.
#
# The first family of filters is **rules**: enough words, mostly letters, not repetitive.

# %%
# CORE: three rules. None means the text passed.
def rule_problem(text):
    w = words(text)
    letters = sum(c.isalpha() or c in " .,'" for c in text) / max(1, len(text))
    if len(w) < 8:              return "too short"
    if letters < 0.85:          return "too many symbols"
    if len(set(w)) / len(w) < 0.5:
        return "repetitive"

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `letters` | The share of characters that are letters, spaces or basic marks. |
# | `len(w) < 8` | Fewer than 8 words is too short. |
# | `letters < 0.85` | Many symbols or digits. |
# | `len(set(w)) / len(w)` | The share of words that are different. |
#
# **Guess first:** which rule stops the shop spam? Which stops the line of code?

# %%
# CORE: two small cases.
shoes = ("cheap shoes cheap shoes buy cheap shoes best cheap shoes online "
         "cheap shoes sale cheap shoes")
code = ("for i in range(10): total += x[i] * w[i]; "
        "b -= 0.1 * (y - t); print(total / 10, b)")
for s in [shoes, code]:
    print(f"{str(rule_problem(s)):>17}  {s}")

# %% [markdown]
# **Notice:** the line of code was worth keeping. A rule made a mistake.

# %%
# CORE: the rules on the whole crawl.
for label in ["good", "spam", "garbled", "not English"]:
    docs = [strip_boilerplate(d["text"]) for d in crawl if d["label"] == label]
    print(f"{label:>12}  {dict(Counter(rule_problem(t) for t in docs))}")

# %% [markdown]
# **Notice:** the rules catch the garbled text and most of the spam.
# Some spam slips past the 0.5 limit. A higher limit would start to cost good documents.
# Foreign text passes, which is right: that is the job of the language gate.
#
# ### A small perplexity filter
#
# The second family uses a model. You know **perplexity** from week 12.
# We fit a small character model on 30 trusted documents.
# Each character is predicted from the two before it. Week 12 used only one.

# %%
# CORE: choose the 30 trusted documents.
trusted = originals[:30]
print(len(trusted), "trusted documents")

# %% [markdown]
# **Notice:** they are the first 30 articles. The picture shows where they sit in the crawl.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tiles(crawl, set(trusted), "200 documents. Blue frame: trusted. Green: good.")

# %%
# CORE: count every group of three characters.
def fit_char_model(texts):
    counts, context = Counter(), Counter()
    for t in texts:
        t = "  " + t.lower()
        for i in range(2, len(t)):
            counts[t[i - 2:i + 1]] += 1; context[t[i - 2:i]] += 1
    return counts, context

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `"  " + t.lower()` | Two spaces in front, so the first character has a past. |
# | `counts` | How often each group of three characters occurs. |
# | `context` | How often each pair comes before a third character. |

# %%
# CORE: the perplexity of one text under the model.
def perplexity(text, model, V=60):
    counts, context = model
    t = "  " + text.lower()
    nll = [-math.log((counts[t[i - 2:i + 1]] + 1) / (context[t[i - 2:i]] + V))
           for i in range(2, len(t))]
    return math.exp(sum(nll) / len(nll))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `(count + 1) / (context + V)` | The chance of the next character, with add-one smoothing. |
# | `V` | About how many different characters there are. |
# | `-math.log(...)` | The surprise at this one character. |
# | `math.exp(mean)` | The perplexity: low means the text looks familiar. |

# %%
# CORE: perplexity for each label, without the trusted documents.
char_model = fit_char_model(trusted)
groups = {lab: [perplexity(strip_boilerplate(d["text"]), char_model)
                for d in crawl if d["label"] == lab and d["text"] not in trusted]
          for lab in ["good", "near copy", "spam", "not English", "garbled"]}
print({k: round(float(np.mean(v)), 1) for k, v in groups.items()})

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_perplexity(groups)

# %% [markdown]
# **Notice:** articles score low and garbled text scores high.
# A near copy is good English, so this filter does not see it.
#
# High perplexity means "unlike the 30 trusted documents". A poem would score high too.
# A very low value is suspicious as well: it can be the same phrase again and again.
# Our model looks only two letters back, so it does not notice a repeated phrase.
#
# ### The people behind the text
#
# Text on the web holds personal data. An email address has a regular shape.
# We replace it by a placeholder, so the sentence keeps its structure.

# %%
# CORE: replace email addresses.
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]*\w")

def redact(text):
    return EMAIL.sub("<EMAIL>", text)

print(redact("Questions go to office@harbor.example or to the town hall."))

# %% [markdown]
# **Notice:** a name such as "the librarian Ana" would pass. Names are much harder to catch.
#
# Now the two addresses in our crawl.

# %%
# CORE: the addresses we planted.
for t in clean:
    if EMAIL.search(t):
        print(redact(t)[-90:])

# %% [markdown]
# **Notice:** both addresses are gone. The last 90 characters of each page are shown.
#
# Toxic text is another worry. A list of bad words also drops medical advice.
# So measure what a filter removes, by topic and by dialect.
#
# ## The whole pipeline
#
# Now the stages in order, with a count after each one.
# The hidden labels say what was removed.
#
# **Guess first:** will the perplexity gate remove anything here?

# %%
# CORE: all stages in order, with a log.
def run_pipeline(crawl):
    docs = [dict(d, text=strip_boilerplate(d["text"])) for d in crawl]
    log = [("crawled", len(docs), {})]
    def keep_only(name, positions):
        pos = set(positions)
        gone = Counter(d["label"] for i, d in enumerate(docs) if i not in pos)
        kept = [d for i, d in enumerate(docs) if i in pos]
        log.append((name, len(kept), dict(gone)))
        return kept
    def where(test):
        return [i for i, d in enumerate(docs) if test(d["text"])]
    docs = keep_only("language", where(lambda t: english_score(t) > 0.12))
    docs = keep_only("rules", where(lambda t: rule_problem(t) is None))
    docs = keep_only("perplexity", where(lambda t: perplexity(t, char_model) < 25))
    docs = keep_only("exact dedup", exact_dedup([d["text"] for d in docs]))
    docs = keep_only("near dedup", near_dedup([d["text"] for d in docs])[0])
    for d in docs:
        d["text"] = redact(d["text"])
    return docs, log

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `docs = ...` | Cleans every document first. |
# | `keep_only` | Returns the documents at the chosen positions, and writes down what was dropped. |
# | `where(test)` | The positions of the documents that pass a test. |
# | `docs = keep_only(...)` lines | The five gates, in order. |
# | `redact` | Removes email addresses from what is left. |

# %%
# CORE: run it and read the log.
corpus, log = run_pipeline(crawl)
for name, n_left, gone in log:
    print(f"{name:>12}  {n_left:4d} left   removed: {gone}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_funnel(log)

# %% [markdown]
# **Answer:** nothing. The two gates before it had already caught what it would catch.
# On a real crawl the filters overlap less.
#
# Some documents labeled "good" were removed. A copy of them came earlier in the crawl.
# That is fine if one version of each text survives. Check it.

# %%
# CORE: does every article have a surviving version?
kept_sh = [shingles(d["text"]) for d in corpus]
lost = [t for t in originals
        if max(jaccard(shingles(redact(t)), s) for s in kept_sh) < 0.5]
print("articles with no surviving version:", len(lost))
print("labels of the survivors:", dict(Counter(d["label"] for d in corpus)))

# %% [markdown]
# **Notice:** every article survived in one version, sometimes as its copy.
# Good habit: after every change to a filter, read a sample of what it removed.
#
# ## 7. Leakage
#
# **Why now:** copies do one more harm. They spoil the test of your model.
#
# **Leakage** means: text from the validation part is also in the training part.
#
# **Guess first:** 1,000 documents. 300 texts appear twice, 400 once. You hold back 100.
# How many of the 100 have a twin in training: under 10, about 30, or over 50?

# %%
# CORE: shuffle 1,000 documents and look for twins.
docs1000 = list(range(300)) * 2 + list(range(300, 700))     # 600 + 400 = 1000
r = random.Random(0)
counts = []
for _ in range(200):
    r.shuffle(docs1000)
    held, train = docs1000[:100], set(docs1000[100:])
    counts.append(sum(t in train for t in held))
print("mean number with a twin, over 200 shuffles:", round(float(np.mean(counts)), 1))

# %% [markdown]
# **Answer:** over 50, about 54. 600 of the 1,000 have a twin, so about 60 of the 100.
# A few twins are held back together, so they do not leak.
#
# Now we test the harm with our small character model. Both runs learn from the same texts.
# In the leaky run, 50 texts appear twice and the split comes before removing copies.

# %%
# CORE: one split, one model, one score.
def split_and_score(texts, seed):
    r = random.Random(seed); t = texts[:]; r.shuffle(t)
    val, train = t[:30], t[30:]
    model = fit_char_model(train)
    seen = [shingles(x) for x in train]
    twins = sum(max(jaccard(shingles(v), s) for s in seen) > 0.6 for v in val)
    return np.mean([math.log(perplexity(v, model)) for v in val]), twins

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `t[:30], t[30:]` | 30 documents to validate, the rest to train. |
# | `fit_char_model(train)` | Fits a model on the training part only. |
# | `twins` | How many validation texts have a near copy in training. |
# | `math.log(perplexity(...))` | The validation loss of one text. |

# %%
# CORE: build the two sets of texts.
with_copies = [strip_boilerplate(d["text"]) for d in crawl
               if d["label"] in ("good", "copy", "near copy")]
without = [with_copies[i] for i in exact_dedup(with_copies)]
without = [without[i] for i in near_dedup(without)[0]]
with_copies = without + random.Random(1).sample(without, 50)
print(len(without), "distinct texts;", len(with_copies), "with 50 of them twice")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_twice(len(without), len(with_copies) - len(without))

# %% [markdown]
# **Guess first:** which run has the lower validation loss?

# %%
# CORE: eight splits of each kind.
leaky = [split_and_score(with_copies, s) for s in range(8)]
fair = [split_and_score(without, s) for s in range(8)]
for name, runs in [("leaky split", leaky), ("fair split", fair)]:
    print(f"{name:11}: validation loss {np.mean([x for x, _ in runs]):.3f}   "
          f"twins in training: {np.mean([t for _, t in runs]):.1f} of 30")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_count_bars(["split first (leaky)", "remove copies first"],
                [round(float(np.mean([x for x, _ in r])), 3) for r in (leaky, fair)],
                [ROSE, GREEN], "Validation loss: a lower number is not a better model")

# %% [markdown]
# **Answer:** the leaky run. Yet its model is no better: both learned from the same texts.
# A character counter memorizes little. A large network memorizes far more.
# Then the gap grows. **Remove copies first. Split second.**
#
# A public test can leak into the crawl too. That is **contamination** (week 27).
#
# ## 8. Tokens and windows
#
# **Why now:** the text is clean. The model reads numbers, so we turn it into windows.
#
# Each document ends with a special token, **end of text** (week 13).
# Here words stand for tokens, on three tiny documents.

# %%
# CORE: three documents become one stream.
small = ["the kettle sings when the water boils", "bread rises because yeast makes gas",
         "the tide comes in twice a day"]
stream_small = [t for doc in small for t in doc.split() + ["<end>"]]
number = {t: i for i, t in enumerate(dict.fromkeys(stream_small))}
print(len(stream_small), "tokens")
print([number[t] for t in stream_small])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_stream(stream_small, title="One long stream of 23 tokens")

# %% [markdown]
# **Notice:** `the` has the same number each time it appears.
#
# Now the real stream. We use bytes as tokens, ids 0 to 255.
# The end-of-text token gets id 256.
#
# **Guess first:** one byte holds 0 to 255 and two bytes 0 to 65,535.
# GPT-2 has 50,257 tokens. How many GB do one billion tokens need?

# %%
# CORE: sizes of the small whole number types.
for kind in [np.uint8, np.uint16]:
    print(f"{kind.__name__:6}: largest value {np.iinfo(kind).max:>6},  "
          f"one billion tokens: {1e9 * kind().nbytes / 1e9:.0f} GB")

# %% [markdown]
# **Answer:** 2 GB. One byte is too small for 50,257 tokens, so each token takes 2 bytes.

# %%
# CORE: write the corpus as one uint16 array.
EOT = 256
stream = []
for d in corpus:
    stream.extend(d["text"].encode("utf-8")); stream.append(EOT)
data = np.array(stream, dtype=np.uint16)
print("documents:", len(corpus), "  end-of-text tokens:", int((data == EOT).sum()))

# %% [markdown]
# **Notice:** there is one end-of-text token for each document.

# %%
# CORE: compare the memory with 8 bytes per token.
print("tokens:", len(data), "  bytes in memory:", data.nbytes)
print("as int64 it would be:", data.astype(np.int64).nbytes, "bytes")

# %% [markdown]
# **Notice:** `uint16` needs a quarter of the memory of `int64`.
#
# Large corpora are cut into files of equal size, called **shards**.

# %%
# CORE: cut into shards, read them back.
SHARD = 4096
shards = [data[i:i + SHARD].tobytes() for i in range(0, len(data), SHARD)]
back = np.concatenate([np.frombuffer(b, dtype=np.uint16) for b in shards])
print(len(shards), "shards of", [len(b) for b in shards][:4], "... bytes")
print("round trip exact:", np.array_equal(back, data))

# %% [markdown]
# **Notice:** nothing is lost. A shard holds 4096 tokens, which is 8192 bytes.
#
# ### Windows and strides
#
# A **window** holds `T` input tokens `x`, and the same tokens shifted by one, `y`.
# So it uses `T + 1` tokens. The **stride** is the step from one window to the next.

# %%
# CORE: all windows with length T and a given stride.
def windows(data, T, stride):
    starts = np.arange(0, len(data) - T, stride)
    x = np.stack([data[i:i + T] for i in starts])
    y = np.stack([data[i + 1:i + T + 1] for i in starts])
    return x, y

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.arange(0, len(data) - T, stride)` | Every start that still leaves `T + 1` tokens. |
# | `x` | `T` tokens from each start. |
# | `y` | The same, one position later. These are the targets. |
#
# The number of windows from `N` tokens is $\lfloor (N - T - 1)/s \rfloor + 1$, for stride `s`.
# The brackets $\lfloor \; \rfloor$ mean: round down.

# %%
# CORE: the first window on the small stream.
x, y = windows(np.array(stream_small), 4, 4)
print("x:", x[0].tolist())
print("y:", y[0].tolist())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_xy(x[0].tolist(), y[0].tolist(), "One window of 4 takes 5 tokens", cell=2.2)

# %% [markdown]
# **Notice:** `y` is `x` shifted by one token.
#
# **Guess first:** with stride 2, how often is a token in the middle a target?

# %%
# CORE: the number of windows for three strides.
for s in [2, 4, 6]:
    print(f"stride {s}: {len(windows(np.array(stream_small), 4, s)[0])} windows")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_usage(len(stream_small), 4, [2, 4, 6])

# %% [markdown]
# **Answer:** twice. With stride 4 once. With stride 6 some tokens are never used.
#
# The same function on the numbers 0 to 10 shows both arrays in full.

# %%
# CORE: windows on the numbers 0 to 10.
tiny = np.arange(11)
for stride in [4, 2]:
    x, y = windows(tiny, 4, stride)
    print(f"stride {stride}: {len(x)} windows\n x = {x.tolist()}\n y = {y.tolist()}")

# %% [markdown]
# **Notice:** with stride 2 the windows overlap, so there are more of them.
#
# For training we draw random starts. This is `get_batch`.

# %%
# CORE: a random batch of windows.
def get_batch(data, batch, T, rng):
    starts = rng.integers(0, len(data) - T, size=batch)
    x = np.stack([data[i:i + T] for i in starts]).astype(np.int64)
    y = np.stack([data[i + 1:i + T + 1] for i in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `rng.integers(...)` | `batch` random start positions. |
# | `x = ...` | `T` tokens from each start, as 8-byte whole numbers. |
# | `y = ...` | The same, shifted by one. |
# | `torch.from_numpy` | Hands the arrays to the model. |

# %%
# CORE: one batch of 4 windows of 48 tokens, and a check.
batch_rng = np.random.default_rng(0)
x, y = get_batch(data, 4, 48, batch_rng)
print(x.shape, y.shape, "  shifted by one:", bool((x[:, 1:] == y[:, :-1]).all()))
show = lambda ids: bytes(i for i in ids if i < 256).decode("utf-8", "replace")
print("x[0]:", repr(show(x[0].tolist())))
print("y[0]:", repr(show(y[0].tolist())))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_xy(x[0, :16].tolist(), y[0, :16].tolist(),
        "Row 1 of the batch: the first 16 tokens")

# %% [markdown]
# **Notice:** `y` starts one byte later than `x`.
#
# ## 9. Who waits for whom?
#
# **Why now:** the batches are ready. Now they must arrive fast enough.
#
# The **data loader** is the program that makes batches. If it is slow, the GPU waits.
# The share of time the GPU computes is the loader rate divided by the GPU rate, at most 1.
#
# **Guess first:** the loader makes 200,000 tokens per second. The GPU can use 800,000.

# %%
# CORE: the share of time the GPU computes.
def busy(loader, gpu):
    return min(1, loader / gpu)

print(f"one loader   : {busy(200_000, 800_000):.0%}")
print(f"five workers : {busy(5 * 120_000, 500_000):.0%}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_wait(load_time=1.0, gpu_time=0.25)

# %% [markdown]
# **Answer:** 25 percent. A batch takes 1 second to load and 0.25 seconds to compute.
# So the GPU waits 0.75 seconds for each batch.
# **Workers** are loaders that run side by side.
# In the second line, five of them make 600,000 tokens per second. That is enough.
#
# Now we measure three things on this computer.
# A loader that reads the ready array, a loader that tokenizes raw text, and a small model.

# %%
# CORE: run a function again and again, and count tokens per second.
def rate(fn, tokens_per_call, seconds=0.6):
    fn(); n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn(); n += 1
    return n * tokens_per_call / (time.perf_counter() - t0)

# %% [markdown]
# **Notice:** the first call is not timed, because a first call can be slow.

# %%
# CORE: a word list for the slow loader.
B, T = 16, 64
text = " ".join(d["text"] for d in corpus)
vocab = {w: i for i, w in enumerate(sorted(set(re.findall(r"\w+|\W", text))))}
print(len(vocab), "different words and marks")

# %% [markdown]
# **Notice:** the slow loader has to look up each word in this list, again and again.

# %%
# CORE: a loader that tokenizes raw text on the fly.
def slow_loader():
    out = []
    for _ in range(B):
        i = random.randrange(len(text) - 800)
        ids = [vocab.get(w, 0) for w in re.findall(r"\w+|\W", text[i:i + 800])]
        out.append(ids[:T + 1])
    return torch.tensor(out)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `random.randrange` | A random place in the raw text. |
# | `re.findall(...)` | Splits 800 characters into words and marks. |
# | `vocab.get(w, 0)` | Looks up the id of each word. |
# | `ids[:T + 1]` | Keeps the tokens for one window. |

# %%
# CORE: a small GPT that learns from the batches.
class TinyLM(nn.Module):
    def __init__(self, V=257, d=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(d, V)
        self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        return self.out(self.blocks(h, mask=self.mask))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `self.tok, self.pos` | A list of numbers for each token and each position. |
# | `layer`, `self.blocks` | Two transformer blocks, as in your GPT. |
# | `mask` | A position cannot look at later positions. |
# | `self.out` | A score for each of the 257 tokens. |

# %%
# CORE: one training step on a fresh batch.
model = TinyLM(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3); losses = []

def train_step():
    x, y = get_batch(data, B, T, batch_rng)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())

# %% [markdown]
# **Notice:** this is the training loop you know, with `get_batch` as its source.
#
# **Guess first:** which of the three is the slowest?

# %%
# CORE: measure all three.
fast = rate(lambda: get_batch(data, B, T, batch_rng), B * T)
slow = rate(slow_loader, B * T)
used = rate(train_step, B * T, seconds=4)
rates = {"array loader": fast, "tokenize on the fly": slow, "training steps": used}
for name, v in rates.items():
    print(f"{name:>20}: {v:12,.0f} tokens per second")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rates(rates)

# %% [markdown]
# **Answer:** the training steps. So here both loaders keep up.
# Your numbers depend on your machine, and they vary from run to run.
#
# A data-center GPU changes the balance. Suppose it trains 1,000 times faster than this model.

# %%
# CORE: the same loaders in front of a much faster GPU.
gpu = 1000 * used
for name, L in [("array loader", fast), ("tokenize on the fly", slow)]:
    print(f"{name:>20}: one worker: busy {busy(L, gpu):7.2%}   "
          f"workers needed: {math.ceil(gpu / L)}")

# %% [markdown]
# **Notice:** reading ready-made whole numbers needs far fewer workers.
#
# Workers run in parallel. **Prefetching** keeps a few batches ready in a queue.
# A queue hides a short stall. It cannot repair a slow loader.

# %%
# CORE: did the tiny model learn from our batches?
print("loss at the start:", round(losses[0], 2))
print("loss at the end  :", round(float(np.mean(losses[-10:])), 2))

# %% [markdown]
# **Notice:** the loss fell, so the batches teach something.
#
# ## On your own machine
#
# With real files, tokenize once and write the ids to disk.
# Then map the file into memory, so only the windows you touch are read.
# This block is not run here.
#
# ```python
# import numpy as np
#
# # once, offline
# np.array(token_ids, dtype=np.uint16).tofile("shard_000.bin")
#
# # during training; nothing is loaded yet
# data = np.memmap("shard_000.bin", dtype=np.uint16, mode="r")
# # reads only these windows
# x, y = get_batch(data, batch=64, T=1024, rng=rng)
# # copy while the GPU works
# x = x.pin_memory().to("cuda", non_blocking=True)
# y = y.pin_memory().to("cuda", non_blocking=True)
# ```
#
# ## Recap
#
# | Step | Keep this |
# |---|---|
# | Exact copies | Clean first, then hash. Copies hide behind different menus. |
# | Near copies | MinHash estimates J, with typical error $\sqrt{J(1-J)/K}$. |
# | Filters | Each sees one kind of problem and makes its own mistakes. |
# | Leakage | Remove copies first. Split second. |
# | Loader | Ready-made whole numbers load much faster than text can be tokenized. |
#
# Next: open the practice notebook and write these pieces yourself.
