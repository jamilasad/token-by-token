# %% [markdown]
# # Week 27 · Evaluating language models
#
# A new model scores 82%. The old one scored 80%. **Is the new one better?**
#
# This notebook builds a small scoring program, called a **harness**.
# Then it asks, for every number, how far that number can be trusted.
#
# **What we build**
#
# 1. Perplexity for two tiny language models.
# 2. A task with 300 questions, and four imperfect "models" that answer them.
# 3. Exact match and F1, then a harness that keeps every answer.
# 4. Scoring by likelihood, and code run against tests.
# 5. The wobble of one score, and the difference between two scores.
# 6. A judge with two biases, and a check against people.
# 7. What leaked test questions do to a score.
#
# **How real work differs.** Our "models" are short rule-based functions.
# So everything is fast and repeatable.
# With a real model, only the answering function changes.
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
# | Blue | system or answer A (the new one) |
# | Orange | system or answer B (the old one) |
# | Green | right, or the true value we trust |
# | Amber | the number we compute now |
# | Rose | wrong, biased, or a mistake |
# | Violet | remembered, not solved (leaked questions) |
# | Gray | neutral: not judged, or not counted |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Probability and sampling** (week 5): a model gives each next word a chance.
# - **Loss and perplexity** (weeks 5 and 12): how surprised a model is by a text.
# - **Validation** (week 9): data kept out of training, to test the model.
# - **Shingles** (week 23): short runs of words, used to find copies.

# %%
# CORE: load the libraries and fix the random numbers.
import math, random, re, string
from collections import Counter
from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same numbers on every run.
#
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code.
# It also holds `page_random`, the random numbers of the lesson page.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, GREEN, ROSE = "#2747D4", "#D9601A", "#17694A", "#C62F45"
AMBER, VIOLET, GRAY, INK = "#A87B00", "#7A4BC2", "#8A92A6", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


class page_random:
    """The random numbers of the lesson page, so the pictures match it."""

    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFF

    def random(self):
        m = 0xFFFFFFFF
        self.s = (self.s + 0x6D2B79F5) & m
        t = self.s
        t = ((t ^ (t >> 15)) * (t | 1)) & m
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & m
        return ((t ^ (t >> 14)) & m) / 4294967296


def _blank(w, h, width, height, title=None):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    if title:
        ax.set_title(title)
    return ax


def _card(ax, x, y, w, h, text, color, size=10.5, bold=False):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, alpha=0.12, lw=0))
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK,
            fontsize=size, fontweight="bold" if bold else "normal")


def draw_two_scores(new, old, note):
    fig, ax = plt.subplots(figsize=(7, 2.1))
    ax.barh([0, 1], [new, old], color=[BLUE, ORANGE], height=0.6)
    for i, v in enumerate([new, old]):
        ax.text(v + 1, i, f"{v}%", va="center", color=INK, fontweight="bold")
    ax.set_yticks([0, 1], ["new model (A)", "old model (B)"]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_title(note); plt.show()


def draw_cards(title, lines, color=GRAY, width=7.6, code=False):
    ax = _blank(10, len(lines), width, 0.4 * len(lines) + 0.5, title)
    for i, line in enumerate(lines):
        _card(ax, 0.1, i + 0.08, 9.8, 0.84, "" if code else line, color)
        if code:
            ax.text(0.4, i + 0.5, line, va="center", color=INK, family="monospace")
    plt.show()


def draw_surprise(words, probs, bits, title):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.2), sharex=True)
    x = np.arange(len(words))
    for ax, v, name, fmt in [(axes[0], probs, "probability", "{:.2f}"),
                             (axes[1], bits, "surprise in bits", "{:.1f}")]:
        ax.bar(x, v, color=AMBER, width=0.6); ax.set_ylabel(name)
        ax.set_ylim(0, max(v) * 1.25)
        for i, value in enumerate(v):
            ax.text(i, value + max(v) * 0.03, fmt.format(value), ha="center")
    axes[1].set_xticks(x, words); axes[0].set_title(title)
    plt.tight_layout(); plt.show()


def draw_tokenizers(total_bits, n_chars, cases):
    ax = _blank(10, 2.2, 8.5, 2.2, f"The same {n_chars:,} characters, the same "
                                    f"{total_bits:,.0f} bits (one box: 25 tokens)")
    for row, (name, n) in enumerate(cases):
        ax.text(0.1, row + 0.6, f"{name}\n{n} tokens", va="center")
        pieces = n // 25
        for k in range(pieces):
            _card(ax, 2.6 + k * 7.3 / pieces, row + 0.25, 7.3 / pieces - 0.04, 0.7,
                  "", GRAY)
    plt.show()


def draw_question(item, answers):
    ax = _blank(12, 3.2, 9.5, 2.7, "One question, four answers, not yet scored")
    _card(ax, 0.1, 0.15, 11.8, 0.8, f"{item['question']}   reference: "
          f"{item['reference']}", INK)
    for k, (name, answer) in enumerate(answers.items()):
        x = 0.1 + k * 2.98
        ax.text(x + 1.42, 1.45, name, ha="center", color=INK, fontweight="bold")
        words = answer.split()
        cut = (len(words) + 1) // 2 if len(answer) > 17 else len(words)
        text = " ".join(words[:cut]) + ("\n" + " ".join(words[cut:])
                                        if words[cut:] else "")
        _card(ax, x, 1.75, 2.84, 1.2, text, GRAY)
    plt.show()


def draw_shared(pairs, score):
    """One row for each (answer, reference). Shared words are green."""
    ax = _blank(16, len(pairs) * 1.9, 11, 1.05 * len(pairs) + 0.3,
                "Green: a shared word. Rose: not shared.")
    for row, (pred, ref) in enumerate(pairs):
        y = row * 1.9
        lists = [normalize(pred).split(), normalize(ref).split()]
        shared = Counter(lists[0]) & Counter(lists[1])
        for line, (name, words) in enumerate(zip(["answer", "reference"], lists)):
            ax.text(1.6, y + 0.45 + line * 0.75, name, ha="right", va="center")
            left = Counter(shared)
            for k, w in enumerate(words):
                hit = left[w] > 0
                left[w] -= 1
                _card(ax, 1.8 + k * 1.45, y + 0.1 + line * 0.75, 1.35, 0.68, w,
                      GREEN if hit else ROSE)
        ax.text(11.0, y + 0.82, score(pred, ref), va="center", color=AMBER,
                fontweight="bold")
    plt.show()


def draw_scores(results, metrics):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(results))
    for k, (m, color) in enumerate(zip(metrics, [AMBER, "#D9B85C", GRAY])):
        v = [r.scores(m).mean() for r in results.values()]
        ax.bar(x + (k - 1) * 0.27, v, 0.25, color=color, label=m)
        for i, value in enumerate(v):
            ax.text(i + (k - 1) * 0.27, value + 0.02, f"{value:.2f}", ha="center",
                    fontsize=9)
    ax.set_xticks(x, list(results)); ax.set_ylim(0, 1.2)
    ax.legend(ncol=3, loc="upper center"); ax.set_ylabel("score")
    ax.set_title("Same answers, three rules"); plt.show()


def draw_record(row):
    ax = _blank(12, 2, 10.5, 1.7, "One row of the record: never only the average")
    cells = [("question", row["question"], 4.1), ("reference", row["reference"], 2.2),
             ("answer", row["answer"], 3.6), ("exact", f"{row['exact']:.0f}", 0.9),
             ("F1", f"{row['f1']:.2f}", 0.9)]
    x = 0.1
    for name, value, w in cells:
        ax.text(x + w / 2, 0.45, name, ha="center", color=INK, fontweight="bold")
        _card(ax, x, 0.8, w - 0.1, 0.9, value, GRAY, size=9.5)
        x += w
    plt.show()


def draw_options(options, totals, means):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.9), sharey=True)
    for ax, v, name in [(axes[0], totals, "total log-probability"),
                        (axes[1], means, "per character")]:
        best = max(v)
        ax.barh(range(len(v)), v, color=[AMBER if u == best else GRAY for u in v])
        for i, u in enumerate(v):
            ax.text(u + min(v) * 0.02, i, f"{u:.2f}", va="center", ha="right")
        ax.set_xlim(min(v) * 1.3, 0); ax.set_title(name)
    axes[0].set_yticks(range(len(options)), [repr(o) for o in options])
    axes[0].invert_yaxis()
    fig.suptitle("Amber: the option each rule picks", color=INK)
    plt.tight_layout(); plt.show()


def draw_tests(tests, outcomes):
    ax = _blank(12, len(outcomes) + 1, 9.5, 0.45 * len(outcomes) + 1.0,
                "Three programs, four tests")
    for k, (x, want) in enumerate(tests):
        ax.text(3.0 + k * 2.2 + 1.05, 0.55, f"{x}\nshould give {want}", ha="center",
                va="center", fontsize=9)
    for row, (name, result) in enumerate(outcomes.items()):
        y = row + 1
        ax.text(2.8, y + 0.5, name, ha="right", va="center")
        if isinstance(result, str):
            _card(ax, 3.0, y + 0.08, 8.7, 0.84, result, ROSE)
            continue
        for k, ok in enumerate(result):
            _card(ax, 3.0 + k * 2.2, y + 0.08, 2.1, 0.84, "pass" if ok else "fail",
                  GREEN if ok else ROSE)
    plt.show()


def draw_hills(hills):
    """hills: list of (title, 1000 scores). Truth is 80."""
    fig, axes = plt.subplots(len(hills), 1, figsize=(8.5, 2.3 * len(hills)),
                             sharex=True)
    for ax, (title, d) in zip(axes, hills):
        lo, hi = np.sort(d)[[25, 974]]
        ax.axvspan(lo, hi, color=AMBER, alpha=0.15, lw=0)
        ax.hist(d, bins=np.arange(64.5, 96, 1), color=AMBER)
        ax.axvline(80, color=GREEN, lw=2.5)
        ax.set_title(f"{title}: middle 95% from {lo:g} to {hi:g}")
        ax.set_ylabel("test sets")
    axes[-1].set_xlabel("measured accuracy in %   (green line: the truth, 80%)")
    plt.tight_layout(); plt.show()


def draw_model_intervals(rows):
    """rows: list of (model, metric, score, low, high)."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    names = list(dict.fromkeys(r[0] for r in rows))
    seen = set()
    for name, metric, m, lo, hi in rows:
        y = names.index(name) + (-0.15 if metric == "contains" else 0.15)
        style = dict(fmt="o", mfc=AMBER) if metric == "contains" else dict(
            fmt="s", mfc="white")
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], color=AMBER, capsize=4,
                    label=None if metric in seen else metric, **style)
        seen.add(metric)
    ax.set_yticks(range(len(names)), names); ax.invert_yaxis()
    ax.set_xlabel("score with 95% interval")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("300 questions leave wide intervals"); plt.show()


def draw_squares(colors, legend, title, cols, dots=None):
    rows = math.ceil(len(colors) / cols)
    ax = _blank(cols, rows, 8.5, 8.5 * rows / cols, title)
    for i, c in enumerate(colors):
        ax.add_patch(plt.Rectangle((i % cols + 0.08, i // cols + 0.08), 0.84, 0.84,
                                   fc=c, lw=0))
        if dots is not None and dots[i]:
            ax.plot(i % cols + 0.5, i // cols + 0.5, "o", color="white", ms=3.5,
                    mec=INK, mew=0.7)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c, _ in legend]
    labels = [t for _, t in legend]
    if dots is not None:
        handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK))
        labels.append("dot: leaked question")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0),
              ncol=2)
    plt.show()


def draw_diff_hist(paired, unpaired):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bins = np.linspace(-0.1, 0.15, 60)
    ax.hist(unpaired, bins, alpha=0.45, color=ROSE, label="ignoring the pairing")
    ax.hist(paired, bins, alpha=0.65, color=AMBER, label="paired")
    ax.axvline(0, color=INK, lw=1.5, ls=":", label="no difference")
    ax.set_xlabel("difference in accuracy, new minus old")
    ax.set_ylabel("resamples"); ax.legend(); ax.set_title("Same data, two analyses")
    plt.show()


def draw_intervals(rows, title, xlabel, zero=True):
    """rows: list of (name, middle, low, high, color)."""
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(rows) + 1.3))
    for y, (name, m, lo, hi, color) in enumerate(rows):
        ax.plot([lo, hi], [y, y], color=color, lw=3)
        ax.plot(m, y, "o", color=color, ms=7)
        ax.text((lo + hi) / 2, y - 0.2, f"{lo:.1f} to {hi:.1f}", ha="center",
                va="bottom", color=INK, fontsize=9.5,
                bbox=dict(fc="white", ec="none", pad=1))
    if zero:
        ax.axvline(0, color=INK, lw=1.2, ls=":", zorder=0)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.8); ax.set_xlabel(xlabel); ax.set_title(title)
    plt.show()


def draw_seeds(share):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar([str(k) for k in share], list(share.values()), color=AMBER, width=0.55)
    for i, v in enumerate(share.values()):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center")
    ax.set_ylim(0, 52); ax.set_xlabel("seeds per method")
    ax.set_ylabel("% of comparisons")
    ax.set_title("Identical methods that differ by more than 2 points"); plt.show()


def draw_judge(rows, title):
    """rows: list of (case, A first, B first, average, unbiased), in percent."""
    fig, ax = plt.subplots(figsize=(9.5, 3.5))
    x = np.arange(len(rows))
    names = ["A shown first", "B shown first", "average"]
    for k, (color, name) in enumerate(zip([BLUE, ORANGE, AMBER], names)):
        v = [r[k + 1] for r in rows]
        ax.bar(x + (k - 1) * 0.27, v, 0.25, color=color, label=name)
        for i, value in enumerate(v):
            ax.text(i + (k - 1) * 0.27, 7, f"{value:.0f}", ha="center",
                    color="white", fontweight="bold")
    for i, r in enumerate(rows):
        ax.plot([i - 0.43, i + 0.43], [r[4], r[4]], color=GREEN, lw=2.5,
                label="a judge without bias" if i == 0 else None)
    ax.set_xticks(x, [r[0] for r in rows]); ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 25)); ax.set_ylabel("% won by A")
    ax.legend(ncol=4, loc="upper center", fontsize=9.5); ax.set_title(title)
    plt.show()


def draw_graders(people, judge_marks):
    """100 answers. Top half of a square: people. Bottom half: the judge."""
    ax = _blank(10, 10, 6.2, 6.2, "Top half: people. Bottom half: judge.")
    for i, (p, j) in enumerate(zip(people, judge_marks)):
        x, y = i % 10, i // 10
        for half, good in enumerate([p, j]):
            ax.add_patch(plt.Rectangle((x + 0.08, y + 0.08 + half * 0.43), 0.84, 0.39,
                                       fc=GREEN if good else ROSE, lw=0))
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in (GREEN, ROSE)]
    ax.legend(handles, ["marked good", "marked bad"], loc="upper center",
              bbox_to_anchor=(0.5, 0), ncol=2)
    plt.show()


def draw_kappa_scale(p_o, p_e):
    fig, ax = plt.subplots(figsize=(8.5, 1.9))
    ax.plot([p_e, 1], [0, 0], color=GRAY, lw=2)
    for v, color, text, side in [(p_e, GRAY, f"chance\n{p_e:.0%}", -1),
                                 (p_o, AMBER, f"observed\n{p_o:.0%}", 1),
                                 (1.0, GREEN, "full agreement\n100%", -1)]:
        ax.plot(v, 0, "o", color=color, ms=10)
        ax.text(v, side * 0.3, text, ha="center", va="bottom" if side > 0 else "top")
    ax.set_xlim(p_e - 0.02, 1.02); ax.set_ylim(-1.1, 1.1); ax.axis("off")
    ax.set_title(f"kappa = {(p_o - p_e) / (1 - p_e):.2f}"); plt.show()

# %% [markdown]
# ## The question of the week
#
# Guess first: is the new model better? Write down yes, no, or "it depends".

# %%
# PICTURE: the two scores.
draw_two_scores(82, 80, "Is the new one better?")

# %% [markdown]
# ## 1. How surprised is the model?
#
# The first measure needs no questions. It asks how well a model predicts text.
# A **bigram model** guesses the next word from the word before it (week 12).
# Ours learns from twelve sentences.

# %%
# CORE: the twelve training sentences.
SENTENCES = [
    "the ferry leaves the island at noon", "the ferry comes back before dark",
    "the baker opens the shop at six", "the baker closes the shop at noon",
    "the shop is closed in winter", "the harbor is quiet in winter",
    "the boats stay in the harbor", "the ferry leaves the harbor at six",
    "the train leaves the station at noon", "the keeper opens the gate at six",
    "the school is closed at noon", "the boats leave the island before dark"]

# %% [markdown]
# Twelve short sentences. The same words come back in many of them.

# %%
# PICTURE: the training text.
draw_cards("Twelve sentences: all the model ever sees", SENTENCES, width=5.5)

# %% [markdown]
# Now we count which word follows which. `^` marks the start of a sentence.

# %%
# CORE: count the word pairs, then give each word of a new text a probability.
pairs, firsts = Counter(), Counter()
for s in SENTENCES:
    w = ["^"] + s.split(); pairs.update(zip(w, w[1:])); firsts.update(w[:-1])
WORDS = {w for s in SENTENCES for w in s.split()}
def word_probs(text, k=0.1):
    w = ["^"] + text.split()
    return [(pairs[a, b] + k) / (firsts[a] + k * len(WORDS)) for a, b in zip(w, w[1:])]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `pairs`, `firsts` | how often each pair, and each first word of a pair, occurs |
# | `WORDS` | all different words |
# | `k=0.1` | adds a little to every count, so no probability is zero |
# | `return` | one probability for each word of the text |
#
# The **surprise** of a word is $-\log_2 p$, counted in **bits**.
# Probability 1/2 is one bit, 1/4 is two bits, 1/8 is three bits.
# **Perplexity** is $2^{\text{average bits}}$.
# It is also $e^{\text{loss}}$, with the loss of week 12.
#
# Guess first: which word of "the ferry leaves the shop at noon" surprises most?

# %%
# CORE: probability, surprise, average, loss, perplexity.
sentence = "the ferry leaves the shop at noon"
probs = word_probs(sentence)
bits = [-math.log2(p) for p in probs]
mean_bits = sum(bits) / len(bits)
print(f"different words: {len(WORDS)}")
print(f"average {mean_bits:.2f} bits, loss {mean_bits * math.log(2):.2f}, "
      f"perplexity {2 ** mean_bits:.1f}")

# %% [markdown]
# Three numbers, one measurement: 1.61 bits, loss 1.11, perplexity 3.0.

# %%
# PICTURE: probability and surprise of each word.
draw_surprise(sentence.split(), probs, bits, "Small probability, large surprise")

# %% [markdown]
# "ferry" and "shop" cost the most, 2.9 bits each.
# A perplexity of 3.0 means: as unsure as a choice between 3 equal words.
#
# A blind guess among all 29 words has perplexity 29.
# Guess first: now shuffle the same words. Is the model better or worse than 29?

# %%
# CORE: the same words in another order, and two other endings.
def perplexity(text):
    return 2 ** np.mean([-math.log2(p) for p in word_probs(text)])
for text in ["noon the at leaves shop the ferry",
             "the ferry leaves the island at noon",
             "the ferry leaves the island at quiet"]:
    last_bits = -math.log2(word_probs(text)[-1])
    print(f"{text:<38} perplexity {perplexity(text):5.1f}   "
          f"last word {last_bits:.1f} bits")

# %% [markdown]
# Shuffled, the perplexity is 59.1, worse than a blind guess.
# The model is sure of word orders that make sense.
# The odd word "quiet" costs 6.6 bits and lifts the perplexity from 3.4 to 5.8.
#
# ### A model that reads characters
#
# The same measure works for a model that predicts one **character** at a time.
# It learns from a longer text and is tested on three texts it has not seen.

# %%
# CORE: the training text of the character model.
train_text = ("the ferry leaves the island at noon and comes back before dark. "
    "the baker opens the shop at six and closes it at two. in winter the harbor "
    "is quiet and the boats stay in the bay. the lighthouse keeper writes the "
    "weather in a book every night. ") * 3

# %% [markdown]
# The same few facts, repeated three times.

# %%
# CORE: three texts to test it on.
held_out = {
    "similar text": "the shop is closed in winter and the ferry stays in the harbor.",
    "same words, shuffled":
        "harbor winter ferry is stays closed the in the shop and in the.",
    "other text": "quantum flux jitter vexed my big sphinx of quartz."}

# %% [markdown]
# One text is like the training text. One has its words shuffled. One is very different.

# %%
# PICTURE: the three test texts.
draw_cards("Three texts the character model has not seen",
           [f"{name}: {text}" for name, text in held_out.items()], width=9.5)

# %% [markdown]
# **Nats** are surprise counted with the natural logarithm. This is the usual loss.
# Guess first: will the shuffled sentence cost much more than the real one?

# %%
# CORE: a character bigram model with add-one smoothing, as in week 12.
chars = sorted(set(train_text) | set("".join(held_out.values()))); V = len(chars)
pair, single = Counter(zip(train_text, train_text[1:])), Counter(train_text[:-1])
def nll(text):
    """Average negative log-likelihood per character, in nats."""
    steps = zip(text, text[1:])
    return -np.mean([math.log((pair[a, b] + 1) / (single[a] + V)) for a, b in steps])

# %% [markdown]
# `nll` looks up each character pair, takes the logarithm and averages.

# %%
# CORE: the same measurement in three units.
print(f"{'':>22} {'nats':>6} {'bits':>6} {'perplexity':>11}     (uniform guess: {V})")
for name, t in held_out.items():
    bits_per_char = nll(t) / math.log(2)
    print(f"{name:>22} {nll(t):6.2f} {bits_per_char:6.2f} {math.exp(nll(t)):11.1f}")

# %% [markdown]
# The shuffled sentence is nonsense, yet it scores 8.3 against 8.4.
# A character model sees one letter back, so it hardly notices word order.
# Perplexity says how well *this model* predicts *this text*.
# It does not say whether the model is useful.
#
# ### Tokens change the number
#
# Models cut text into **tokens** (week 13). Different tokenizers cut differently.
# Say two models each need 1,200 bits for the same 1,000 characters.

# %%
# PICTURE: the same text, cut into 400 or into 250 tokens (one box is 25 tokens).
draw_tokenizers(1200, 1000, [("short tokens", 400), ("long tokens", 250)])

# %% [markdown]
# Guess first: which model gets the lower perplexity per token?

# %%
# CORE: per token and per character.
total_bits, n_chars = 1200.0, 1000
for name, n_tokens in [("short tokens", 400), ("long tokens", 250)]:
    b = total_bits / n_tokens
    print(f"{name:>12}: {b:.2f} bits per token, perplexity {2 ** b:4.1f}, "
          f"and {total_bits / n_chars:.2f} bits per character")

# %% [markdown]
# The models are equally good: 8.0 and 27.9 per token, 1.20 bits per character.
# Compare different tokenizers per character or per byte, on the same text.
#
# ## 2. A task and four imperfect models
#
# Perplexity does not say if an answer is right. So we ask questions.
# We invent a town archive, so nobody could know the answers in advance.

# %%
# CORE: three kinds of question about a place.
QUESTIONS = {"year": "In which year was the {} finished?",
             "builder": "Who built the {}?", "material": "What is the {} made of?"}

# %% [markdown]
# `{}` is where the name of a place goes.

# %%
# CORE: invent the archive and draw 300 different questions from it.
def build_archive():
    gen = random.Random(0)
    adjectives = ("old north stone red upper long little west new south lower "
                  "green east river hill round white").split()
    nouns = "bridge mill tower station school market".split()
    first = "Ada Bruno Clara Emil Greta Hugo Ida Jonas".split()
    last = "Lind Moser Novak Petri Roth Sand Thorn Weiss".split()
    stuff = ["gray granite", "red brick", "local oak", "white limestone"]
    archive = {}
    for a in adjectives:
        for n in nouns:
            archive[f"{a} {n}"] = dict(
                year=str(gen.randint(1820, 1965)),
                builder=f"{gen.choice(first)} {gen.choice(last)}",
                material=gen.choice(stuff))
    every = [(place, kind) for place in archive for kind in QUESTIONS]
    items = [dict(id=i, place=place, kind=kind,
                  question=QUESTIONS[kind].format(place),
                  reference=archive[place][kind])
             for i, (place, kind) in enumerate(gen.sample(every, 300))]
    return archive, items

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `gen` | a random generator with its own seed |
# | the four word lists and `stuff` | the parts of the invented facts |
# | the two `for` loops | give every place a year, a builder and a material |
# | `every`, `items` | pick 300 questions and keep the **reference**, the right answer |

# %%
# CORE: build it and look at two questions.
archive, items = build_archive()
print(len(archive), "places,", len(items), "questions")
for it in items[:2]:
    print(it["question"], "->", it["reference"])

# %% [markdown]
# Every question has one reference answer. Now come the four "models".

# %%
# CORE: two helpers: repeatable luck, and a wrong answer of the right kind.
def noise(name, item):
    return random.Random(f"{name}/{item['id']}")
def wrong_answer(item, r):
    others = [v[item["kind"]] for v in archive.values()
              if v[item["kind"]] != item["reference"]]
    return r.choice(others)

# %% [markdown]
# The same model and question always give the same luck.

# %%
# CORE: terse answers in the exact format. chatty knows more and writes sentences.
def terse(item):                                             # knows 78%
    r = noise("terse", item)
    return item["reference"] if r.random() < 0.78 else wrong_answer(item, r)
def chatty(item):                                            # knows 86%
    r = noise("chatty", item)
    a = item["reference"] if r.random() < 0.86 else wrong_answer(item, r)
    return {"year": f"It was finished in {a}.", "builder": f"The builder was {a}.",
            "material": f"It is made of {a}."}[item["kind"]]

# %% [markdown]
# Both look up the right answer first. Luck decides whether they know it.

# %%
# CORE: partial often gives half an answer.
def partial(item):                                           # knows 80%
    r = noise("partial", item)
    a = item["reference"] if r.random() < 0.80 else wrong_answer(item, r)
    return a.split()[-1] if r.random() < 0.5 else a

# %% [markdown]
# Half of the time it keeps only the last word, for example "limestone".

# %%
# CORE: terse_v2 is terse with small changes.
def terse_v2(item):                                          # fixes some errors
    r = noise("terse_v2", item); old = terse(item)
    if old != item["reference"]:
        return item["reference"] if r.random() < 0.22 else old
    return wrong_answer(item, r) if r.random() < 0.015 else old

# %% [markdown]
# The percentages are built in. So we know what a fair score should find.

# %%
# CORE: all four answer the same question.
models = dict(terse=terse, chatty=chatty, partial=partial, terse_v2=terse_v2)
answers = {name: m(items[1]) for name, m in models.items()}
for name, a in answers.items():
    print(f"{name:>9}: {a}")

# %% [markdown]
# The dictionary `answers` holds one answer for each model.

# %%
# PICTURE: one question card and four answers.
draw_question(items[1], answers)

# %% [markdown]
# Here all four know the answer. Only `chatty` writes a full sentence.
#
# ## 3. Exact match and F1
#
# **Exact match** asks whether the answer equals the reference.
# It is only fair after **normalization**.
# That means lowercase, no punctuation, no "a", "an", "the", and single spaces.

# %%
# CORE: normalization and exact match.
def normalize(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in {"a", "an", "the"})
def exact_match(pred, ref):
    return float(normalize(pred) == normalize(ref))
print("raw:       ", "The Red Mill." == "red mill")
print("normalized:", exact_match("The Red Mill.", "red mill"))

# %% [markdown]
# Without normalization the two are different. With it they match.
#
# **F1** gives partial credit. Count the words that both answers share.
#
# $$\text{precision} = \frac{\text{shared}}{\text{words in the answer}}, \quad \text{recall} = \frac{\text{shared}}{\text{words in the reference}}$$
#
# $$F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$$
#
# Guess first: how many of the six words of "it is made of red brick" are useful?

# %%
# CORE: token F1.
def f1(pred, ref):
    p, r = normalize(pred).split(), normalize(ref).split()
    shared = sum((Counter(p) & Counter(r)).values())
    if shared == 0:
        return float(p == r)
    precision, recall = shared / len(p), shared / len(r)
    return 2 * precision * recall / (precision + recall)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `p`, `r` | the normalized words of answer and reference |
# | `shared` | words in both, counted as often as both have them |
# | `if shared == 0` | nothing shared: 0, or 1 when both are empty |
# | `precision`, `recall` | share of the answer used, share of the reference found |
# | `return` | one number that is high only when both are high |

# %%
# CORE: four answers against the same reference.
for pred in ["The red brick.", "brick", "It is made of red brick.", "white limestone"]:
    print(f"{pred!r:28} exact {exact_match(pred, 'red brick'):.0f}"
          f"   F1 {f1(pred, 'red brick'):.2f}")

# %% [markdown]
# Half an answer gets 0.67. A full sentence with the right words gets 0.50.
# Guess first: "it was not built in 1884" against "it was built in 1884". What F1?

# %%
# CORE: three hard cases.
hard = [("it was not built in 1884", "it was built in 1884"),
        ("shortly before noon", "around 11:50"),
        ("it was built in 1885", "it was built in 1884")]
for pred, ref in hard:
    print(f"{pred!r:28} vs {ref!r:24} F1 {f1(pred, ref):.2f}")

# %% [markdown]
# Read each pair and ask: is the answer right? Then compare with F1.

# %%
# PICTURE: the shared words. Green is shared, rose is not.
draw_shared([("it is made of red brick", "red brick")] + hard,
            lambda p, r: f"exact {exact_match(p, r):.0f}   F1 {f1(p, r):.2f}")

# %% [markdown]
# The opposite answer gets 0.91. The right time in other words gets 0.00.
# A wrong year gets 0.80. F1 counts words and knows nothing about meaning.
#
# Your turn: write a wrong answer with F1 of at least 0.8 for another reference.
#
# ## 4. The harness
#
# A **harness** keeps the task, the model and the scoring rules apart.
# It stores **every answer and every score**.
# You can compute an average later. You cannot recover a lost answer.

# %%
# CORE: the record of one model on one task.
@dataclass
class Result:
    model: str
    rows: list = field(default_factory=list)                 # one per question
    def scores(self, metric):
        return np.array([r[metric] for r in self.rows])

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `@dataclass` | writes the setup code of the class for us |
# | `rows` | one dictionary for each question |
# | `scores` | one column of the record, for example all F1 values |

# %%
# CORE: ask every question and keep every answer with its scores.
def evaluate(name, model, items, metrics):
    res = Result(name)
    for it in items:
        answer = model(it)
        scores = {m: fn(answer, it["reference"]) for m, fn in metrics.items()}
        res.rows.append(dict(id=it["id"], kind=it["kind"], question=it["question"],
                             reference=it["reference"], answer=answer, **scores))
    return res

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `for it in items` | one question at a time |
# | `answer = model(it)` | the only line that touches the model |
# | `scores` | every scoring rule reads the same answer |
# | `res.rows.append` | question, reference, answer and scores stay together |
#
# Guess first: `chatty` knows the most. Which score will it get?

# %%
# CORE: a looser rule, then run all four models.
def contains(pred, ref):                                     # reference is inside
    return float(normalize(ref) in normalize(pred))
metrics = dict(exact=exact_match, f1=f1, contains=contains)
results = {n: evaluate(n, m, items, metrics) for n, m in models.items()}
print(f"{'model':>10}" + "".join(f"{m:>10}" for m in metrics))
for n, r in results.items():
    print(f"{n:>10}" + "".join(f"{r.scores(m).mean():10.3f}" for m in metrics))

# %% [markdown]
# Each row is one model. Each column is one rule, over the same 300 answers.

# %%
# PICTURE: the score table as bars.
draw_scores(results, metrics)

# %% [markdown]
# `chatty` was built to know the most, yet exact match gives it 0.000.
# The rule measured the format, not the knowledge. "contains" ranks it first.

# %%
# PICTURE: one stored row of the record.
draw_record(results["chatty"].rows[1])

# %% [markdown]
# No rule is right by itself. So always **read the failures**.

# %%
# CORE: read three failures of two models.
for name in ["chatty", "partial"]:
    for r in [r for r in results[name].rows if r["exact"] == 0][:3]:
        print(f"{r['question']:<48} reference {r['reference']!r:20} "
              f"answer {r['answer']!r}")

# %% [markdown]
# `chatty` fails here only because of its sentences.
# `partial` gives half answers, and one year is wrong.

# %%
# CORE: exact match for each kind of question.
print("exact match by kind of question:")
for n in ["terse", "partial"]:
    means = {k: np.mean([r["exact"] for r in results[n].rows if r["kind"] == k])
             for k in QUESTIONS}
    print(f"{n:>10}", {k: round(float(v), 2) for k, v in means.items()})

# %% [markdown]
# On years, `partial` is close to `terse`: a year is one word, so no half is lost.
# Look at parts of the data, not only at the total.
#
# **Five rules for a harness**
#
# 1. Store every answer and every score, not only the average.
# 2. Keep the task, the model and the scoring rule apart.
# 3. Record the model version, the prompt, the settings and the date.
# 4. Read the failures.
# 5. Report an interval with every score (section 6).
#
# ## 5. Two more ways to score
#
# ### Multiple choice by likelihood
#
# A model need not write "B". We can ask how probable each option is.
# Then we pick the most probable one. We use the character model from section 1.

# %%
# CORE: the question and three options.
question = "the baker opens the shop at "
options = ["six", "noon and closes it at two", "xqz"]

# %% [markdown]
# A short right option, a long one, and nonsense.

# %%
# PICTURE: the three options.
draw_cards(f'"{question}..."', options, width=5)

# %% [markdown]
# A long option multiplies more numbers below 1. So its total is smaller.
# A common fix is the average per character. Guess first: do both rules agree?

# %%
# CORE: the total and the average of each option.
totals, means = [], []
for o in options:
    text = question[-1] + o
    total = -nll(text) * (len(text) - 1)
    totals.append(total); means.append(total / (len(text) - 1))
    print(f"{o!r:28} total log-probability {total:7.2f}   "
          f"per character {means[-1]:6.2f}")

# %% [markdown]
# A value nearer to 0 means more probable.

# %%
# PICTURE: two rules, two winners.
draw_options(options, totals, means)

# %% [markdown]
# The total picks "six". The average picks the long option.
# So two reports of "the same" test can differ, if their rules differ.
#
# ### Code against tests
#
# For programs there is a better judge than similar text: run them.
# Three answers to "return the median of a list" follow.
# The **median** is the value in the middle, after sorting.
# With an even number of values it lies halfway between the middle two.
# Real harnesses run such code in a closed **sandbox** with a time limit.

# %%
# CORE: three candidate programs and four tests.
candidates = {
    "looks right": "def median(x):\n    x = sorted(x)\n    return x[len(x) // 2]",
    "is right": "def median(x):\n    x = sorted(x); n = len(x); m = n // 2\n"
                "    return x[m] if n % 2 else (x[m - 1] + x[m]) / 2",
    "does not run": "def median(x)\n    return sum(x)",
}
tests = [([3, 1, 2], 2), ([5], 5), ([4, 1, 3, 2], 2.5), ([1, 1, 9, 9], 5)]

# %% [markdown]
# Each test is a list and the median it should give.

# %%
# PICTURE: the program that looks right.
draw_cards('The candidate "looks right"',
           candidates["looks right"].split("\n"), width=4.5, code=True)

# %% [markdown]
# Guess first: which of the four tests will it fail?

# %%
# CORE: run each program on each test.
def run_tests(code):
    space = {}
    try:
        exec(code, space)                                    # we wrote these strings
        return [space["median"](list(x)) == want for x, want in tests]
    except Exception as e:
        return type(e).__name__

# %% [markdown]
# `run_tests` gives one True or False for each test, or the name of the error.

# %%
# CORE: the results of all three.
outcomes = {name: run_tests(code) for name, code in candidates.items()}
for name, result in outcomes.items():
    print(f"{name:>13}: {result}")

# %% [markdown]
# True means that the program returned the expected median.

# %%
# PICTURE: pass and fail.
draw_tests(tests, outcomes)

# %% [markdown]
# The first program passes only the two lists with an odd number of values.
# With only those tests it would look perfect. A code score is as good as its tests.
#
# ## 6. How sure is one score?
#
# A test set is a **sample** of all the questions we could have asked.
# Another sample would give another score.
# Take a model that is right on 80% of all possible questions.
#
# Guess first: with 100 questions, how far from 80 can a score land?

# %%
# CORE: 1,000 test sets of n questions, with the random numbers of the page.
def page_scores(n, sets=1000, truth=0.8):
    r = page_random(7000 + n)
    return np.array([100 * sum(r.random() < truth for _ in range(n)) / n
                     for _ in range(sets)])
d100, d400 = page_scores(100), page_scores(400)
print("first three test sets of 100 questions:", d100[:3])

# %% [markdown]
# The model is the same, yet it scores 79, 89 and 75.
# Guess first: with 400 questions per set, how wide is the hill?

# %%
# PICTURE: 1,000 measured scores, for 100 and for 400 questions.
draw_hills([("100 questions", d100), ("400 questions", d400)])

# %% [markdown]
# The middle 95% goes from 72 to 88, and then from 76 to 84.
# Four times the questions give half the width.
#
# For right-or-wrong scores a formula gives the typical size of the wobble.
# It is called the **standard error**, for accuracy $p$ on $n$ questions.
#
# $$SE = \sqrt{\frac{p(1-p)}{n}}$$
#
# Here $p(1-p)$ is the variance of one right-or-wrong answer (week 5).
#
# The range $p \pm 1.96 \, SE$ is an approximate **95% confidence interval**.
# The number 1.96 comes from the bell curve of week 5.
# If we repeat the whole test many times, about 95% of such intervals hold the truth.
# For 80% on 500 questions, $SE = \sqrt{0.8 \times 0.2 / 500} = 0.018$.

# %%
# CORE: one measured score with its interval.
p, n = 0.80, 500
se = math.sqrt(p * (1 - p) / n)
print(f"SE {se:.3f}:  {100 * p:.0f}%, from {100 * (p - 1.96 * se):.1f} "
      f"to {100 * (p + 1.96 * se):.1f}")

# %% [markdown]
# Report "80%, from 76.5 to 83.5", not only "80%".
#
# Now we check the formula with many random samples.

# %%
# CORE: 20,000 samples for each size, truth 0.80.
for n in [100, 500, 2000]:
    draws = rng.binomial(n, 0.80, size=20000) / n
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"n = {n:4d}   spread {draws.std():.4f}   "
          f"formula {math.sqrt(0.8 * 0.2 / n):.4f}   95% in {lo:.3f} to {hi:.3f}")

# %% [markdown]
# `rng.binomial(n, 0.80, size=20000)` runs 20,000 tests of `n` questions and counts the right answers.
# `np.percentile` gives the two ends of the middle 95%.
#
# The measured spread and the formula agree. The spread falls as $n$ grows.
#
# How many questions give an interval of plus or minus 2 points at 80%?

# %%
# CORE: half the width of the interval, in points.
for n in [400, 500, 1600]:
    half = 196 * math.sqrt(0.8 * 0.2 / n)
    print(f"{n:5d} questions: plus or minus {half:.2f} points")

# %% [markdown]
# About 1,600 questions are needed.
#
# ### The bootstrap
#
# The formula fits right-or-wrong scores. The **bootstrap** fits any score.
# Draw $n$ scores from your own $n$ scores, with repeats allowed.
# Take the mean. Do this many times. The spread of the means is the wobble.

# %%
# CORE: a bootstrap interval for the mean of any list of scores.
def bootstrap_ci(scores, reps=4000, seed=0):
    r = np.random.default_rng(seed); n = len(scores)
    means = scores[r.integers(0, n, size=(reps, n))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])

# %% [markdown]
# `r.integers` picks which questions go into each new sample.

# %%
# CORE: intervals for all four models, for two scoring rules.
rows = []
for name, res in results.items():
    for metric in ["contains", "f1"]:
        s = res.scores(metric)
        rows.append((name, metric, s.mean(), *bootstrap_ci(s)))
print("terse, contains:", [round(float(v), 3) for v in rows[0][2:]])

# %% [markdown]
# The three numbers are the score, the low end and the high end.

# %%
# PICTURE: score and interval of each model.
draw_model_intervals(rows)

# %% [markdown]
# `terse` scores 0.800, with an interval of about 0.753 to 0.843.
# That is almost 5 points to each side.
#
# ## 7. Is the difference real?
#
# `terse_v2` is the new model (A). `terse` is the old one (B).
# Both answered the **same questions**.

# %%
# CORE: the two columns of exact scores, question by question.
a, b = results["terse_v2"].scores("exact"), results["terse"].scores("exact")
diff = a - b
print(f"old {b.mean():.3f} {bootstrap_ci(b).round(3)}   "
      f"new {a.mean():.3f} {bootstrap_ci(a).round(3)}")
print(f"only new right {int((diff > 0).sum())}, only old right "
      f"{int((diff < 0).sum())}, same result {int((diff == 0).sum())}")

# %% [markdown]
# The new model scores 0.837 and the old one 0.800. Their intervals overlap.

# %%
# PICTURE: the 300 questions, sorted by who got them right.
groups = [(GREEN, "both right", (a == 1) & (b == 1)),
          (BLUE, "only A (new) right", (a == 1) & (b == 0)),
          (ORANGE, "only B (old) right", (a == 0) & (b == 1)),
          (ROSE, "both wrong", (a == 0) & (b == 0))]
draw_squares([c for c, _, m in groups for _ in range(m.sum())],
             [(c, f"{t}: {m.sum()}") for c, t, m in groups],
             "300 questions", cols=25)

# %% [markdown]
# Only 19 questions differ: 15 for the new model, 4 for the old one.
# The other 281 say nothing about the difference.
#
# The two intervals overlap widely. Guess first: does that prove "no difference"?

# %%
# CORE: bootstrap the difference, with the pairs kept and with the pairs broken.
r = np.random.default_rng(1); n = len(a); reps = 4000
idx = r.integers(0, n, size=(reps, n))
paired = diff[idx].mean(axis=1)                              # same questions
unpaired = a[idx].mean(axis=1) - b[r.integers(0, n, size=(reps, n))].mean(axis=1)
for name, d in [("paired", paired), ("unpaired", unpaired)]:
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{name:>9}: difference {diff.mean():+.3f}, 95% interval "
          f"{lo:+.3f} to {hi:+.3f}")

# %% [markdown]
# Both rows use the same answers. Only the paired interval lies wholly above zero.

# %%
# PICTURE: the resampled differences.
draw_diff_hist(paired, unpaired)

# %% [markdown]
# No, the overlap proves nothing. Hard questions pull both scores down together.
# In the difference for each question, this shared wobble cancels.
# The paired interval stays above zero. The other one does not.
#
# ### 82 against 80 on 500 questions
#
# Now back to the question of the week. Say the two systems disagree on 50 questions.
# A alone is right on 30, B alone on 20.

# %%
# PICTURE: 500 questions, question by question.
draw_squares([GREEN] * 380 + [BLUE] * 30 + [ORANGE] * 20 + [ROSE] * 70,
             [(GREEN, "both right: 380"), (BLUE, "only A right: 30"),
              (ORANGE, "only B right: 20"), (ROSE, "both wrong: 70")],
             "A scores 82%, B scores 80%", cols=25)

# %% [markdown]
# A **paired bootstrap** resamples whole questions.
# Each question keeps both of its scores.

# %%
# CORE: paired bootstrap of the difference between two systems.
def paired_bootstrap(a, b, reps=10000, seed=0):
    r = np.random.default_rng(seed)
    diff = np.asarray(a, float) - np.asarray(b, float)
    idx = r.integers(0, len(diff), size=(reps, len(diff)))
    means = diff[idx].mean(axis=1)
    return diff.mean(), np.percentile(means, [2.5, 97.5])

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `r` | a random generator with a fixed seed |
# | `diff` | for each question: +1, 0 or -1 |
# | `idx` | which questions go into each new sample |
# | `means` | the difference in each new sample |
# | `return` | the measured difference and the middle 95% |
#
# Guess first: now A alone is right on 13 and B alone on 3. Is zero still inside?

# %%
# CORE: the same 82 against 80, with 50 or with 16 questions that differ.
def two_systems(only_a, only_b, both_right):
    wrong = 500 - both_right - only_a - only_b
    a = [1] * (both_right + only_a) + [0] * (only_b + wrong)
    b = [1] * both_right + [0] * only_a + [1] * only_b + [0] * wrong
    return a, b

# %% [markdown]
# The function writes out 500 pairs of scores with the counts we ask for.

# %%
# CORE: the bootstrap for both cases.
for only_a, only_b, both in [(30, 20, 380), (13, 3, 397)]:
    d, (lo, hi) = paired_bootstrap(*two_systems(only_a, only_b, both))
    print(f"only A {only_a:2d}, only B {only_b:2d}:  {100 * d:+.1f} points, "
          f"from {100 * lo:+.1f} to {100 * hi:+.1f}")

# %% [markdown]
# With 50 differing questions zero is inside: you cannot tell.
# With 16 differing questions zero is outside. The two scores did not change.
#
# Here are more cases with a gap of 2 points on 500 questions.

# %%
# CORE: a faster form that needs only the two counts.
def paired_interval(n, only_a, only_b, reps=10000):
    r = np.random.default_rng(0)
    shares = [only_a / n, only_b / n, 1 - (only_a + only_b) / n]
    c = r.multinomial(n, shares, size=reps)
    d = (c[:, 0] - c[:, 1]) / n
    return np.percentile(d, [2.5, 97.5])

# %% [markdown]
# `multinomial` draws how many questions of each of the three kinds a sample holds.

# %%
# CORE: the interval for four amounts of disagreement.
cases = [(12, 2), (13, 3), (30, 20), (60, 50)]
spans = {}
for only_a, only_b in cases:
    lo, hi = spans[only_a, only_b] = paired_interval(500, only_a, only_b)
    verdict = "a real difference" if lo > 0 else "cannot tell"
    print(f"A alone {only_a}, B alone {only_b}:  +0.020, interval "
          f"{lo:+.3f} to {hi:+.3f}   {verdict}")

# %% [markdown]
# The measured gap is 0.020 in every row. Only the width changes.

# %%
# PICTURE: the more the systems disagree, the wider the interval.
draw_intervals([(f"{x + y} differ", 2.0, 100 * lo, 100 * hi, AMBER)
                for (x, y), (lo, hi) in spans.items()],
               "A minus B is +2 points in every row", "difference in points")

# %% [markdown]
# "2 points better" means little until you know on how many questions they differ.
#
# ### The mistake: comparing two intervals
#
# Each score alone has a wide interval on 500 questions.

# %%
# PICTURE: two separate intervals, then the paired difference.
alone = [(name, 100 * p, 100 * p - 196 * math.sqrt(p * (1 - p) / 500),
          100 * p + 196 * math.sqrt(p * (1 - p) / 500), color)
         for name, p, color in [("A, new", 0.82, BLUE), ("B, old", 0.80, ORANGE)]]
draw_intervals(alone, "Separate intervals overlap widely", "score in %", zero=False)
lo, hi = 100 * spans[13, 3]
draw_intervals([("A minus B", 2.0, lo, hi, AMBER)],
               "Same scores, paired, 13 against 3", "difference in points")

# %% [markdown]
# The report "no difference" would be wrong here.
# Compare two systems on the same questions, question by question.
#
# ### Several seeds
#
# Training also wobbles. A new random seed gives a slightly different model.
# We imitate a method whose true accuracy varies by 1.5 points from seed to seed.
# Then we compare it with **itself**, on 2,000 questions.
#
# Guess first: with one seed each, how often do the two differ by over 2 points?

# %%
# CORE: two identical methods, with 1, 3 or 10 training runs each.
r = np.random.default_rng(3)
def score_of_run(n=2000):
    return r.binomial(n, np.clip(r.normal(0.80, 0.015), 0, 1)) / n
def mean_of(k):
    return np.mean([score_of_run() for _ in range(k)])

# %% [markdown]
# A run draws its own true accuracy, then answers 2,000 questions.

# %%
# CORE: 2,000 comparisons for each number of seeds.
share = {}
for k in [1, 3, 10]:
    gaps = np.array([abs(mean_of(k) - mean_of(k)) for _ in range(2000)])
    share[k] = 100 * np.mean(gaps > 0.02)
    print(f"seeds per method: {k:2d}   "
          f"differ by more than 2 points in {share[k]:4.1f}%")

# %% [markdown]
# Both sides are the same method, so every such "gain" is a false alarm.

# %%
# PICTURE: the share of false alarms.
draw_seeds(share)

# %% [markdown]
# With one seed, 43 of 100 comparisons of a method with itself show a "gain".
# With ten seeds it is about 1 of 100.
#
# ## 8. A model as the judge
#
# A long answer can be right in many ways. No word rule can score it.
# So people ask a strong model which of two answers is better.
#
# Our judge is a small formula. It sees the true quality with some error.
# It favors the answer shown **first**, and it can favor the **longer** answer.
# It turns the lean into a chance with the sigmoid of week 7.
#
# | Name | Meaning |
# |---|---|
# | `q` | how much better A truly is |
# | `pos` | the bonus for being shown first |
# | `extra` | how much longer A is, in hundreds of words |
# | `like` | how much the judge likes length |

# %%
# CORE: 1,000 comparisons in each order, with the random numbers of the page.
def sigmoid(z):
    return 1 / (1 + math.exp(-z))
def both_orders(q=0.0, pos=1.0, extra=0.0, like=0.0):
    r = page_random(102); lean = q + extra * like; first = second = 0
    for _ in range(1000):
        first += r.random() < sigmoid(lean + pos)           # A shown first
        second += r.random() < sigmoid(lean - pos)          # B shown first
    return first / 10, second / 10, (first + second) / 20

# %% [markdown]
# Two answers of equal quality. A is always shown first.
#
# Guess first: a fair judge says 50. What does ours say?

# %%
# CORE: the mistake of asking only once.
once = both_orders()[0]
print(f"A shown first: A wins {once:.0f}%.  A report would say: A is better.")

# %% [markdown]
# The report is wrong: the answers are equal. Ask again with the order swapped.

# %%
# CORE: swap the order, then take the average.
first, second, average = both_orders()
print(f"A first {first:.0f}%   B first {second:.0f}%   average {average:.0f}%")

# %% [markdown]
# The average is about 51, close to the fair 50. Swapping removes the position bias.
#
# Guess first: A is 200 words longer, and the judge likes length. Does swapping help?

# %%
# CORE: three cases.
cases = {"equal": dict(), "A truly better": dict(q=0.5),
         "equal, A longer": dict(extra=2, like=0.5)}
judged = []
for name, c in cases.items():
    result = both_orders(**c)
    judged.append((name, *result, 100 * sigmoid(c.get("q", 0))))
    print(f"{name:>16}: " + "  ".join(f"{v:.0f}" for v in result))

# %% [markdown]
# Each row shows: A shown first, B shown first, average.

# %%
# PICTURE: the three cases. The green line is a judge without bias.
draw_judge(judged, "Swapping repairs position, not length")

# %% [markdown]
# "A truly better" averages 61, close to the fair 62.
# The longer answer gets 70, although the quality is equal.
# A is the longer one in both orders, so the swap cannot help.
# Compare answers of similar length. Or tell the judge to ignore length, and check it.
#
# Your turn: A is worse by 0.5 and 100 words longer. When does it look like a tie?

# %%
# CORE: try length tastes until the worse, longer answer looks equal.
for like in [0.0, 0.25, 0.5]:
    avg = both_orders(q=-0.5, extra=1, like=like)[2]
    print(f"length taste {like:.2f}: A wins {avg:.0f}%   (fair: "
          f"{100 * sigmoid(-0.5):.0f}%)")

# %% [markdown]
# At 0.5 the worse answer looks like a tie: 51% instead of 38%.
#
# The same judge with 4,000 comparisons per order and a smaller position bias, 0.8:

# %%
# CORE: a judge that takes (quality, length) for both answers.
def judge(first, second, r, position_bias=0.8, length_bias=0.5):
    """True if the judge prefers the first answer. Lengths are in 100 words."""
    lean = (first[0] - second[0]) + position_bias
    lean += length_bias * (first[1] - second[1])
    return r.random() < sigmoid(lean)

# %% [markdown]
# It returns a yes or no for one comparison.

# %%
# CORE: both orders for three pairs of answers.
r = random.Random(0); N = 4000
def preference(qa, la, qb, lb):
    a_first = np.mean([judge((qa, la), (qb, lb), r) for _ in range(N)])
    b_first = np.mean([not judge((qb, lb), (qa, la), r) for _ in range(N)])
    return a_first, b_first, (a_first + b_first) / 2

# %% [markdown]
# `not judge(...)` with B first means that A won.

# %%
# CORE: the three pairs.
for name, args in [("equal quality, equal length", (0, 2, 0, 2)),
                   ("A slightly better", (0.5, 2, 0, 2)),
                   ("equal quality, A twice as long", (0, 4, 0, 2))]:
    print(f"{name:>32}" + "".join(f"{v:8.2f}" for v in preference(*args)))

# %% [markdown]
# The columns are: A first, B first, average. The pattern is the same as above.
#
# ## 9. Check the judge against people
#
# Before you trust a judge, let people mark a sample of answers too.
# Here are 100 answers. People accept 90, and the judge accepts 90.
# They agree on 82 good ones and 2 bad ones.

# %%
# CORE: the marks of people and judge, 1 is good.
people = np.array([1] * 82 + [1] * 8 + [0] * 8 + [0] * 2)
marks = np.array([1] * 82 + [0] * 8 + [1] * 8 + [0] * 2)

# %% [markdown]
# The two lists have the same 90 good marks, on partly different answers.

# %%
# PICTURE: 100 answers, two marks each.
draw_graders(people, marks)

# %% [markdown]
# They agree on 84%. Guess first: how high would two random graders get?
# Both accept 90 of 100 at random.
#
# $$p_e = 0.9 \times 0.9 + 0.1 \times 0.1 = 0.82$$
#
# **Cohen's kappa** measures how far the judge gets beyond chance.
# Here $p_o$ is the observed agreement and $p_e$ the chance agreement.
#
# $$\kappa = \frac{p_o - p_e}{1 - p_e} = \frac{0.84 - 0.82}{1 - 0.82} = 0.11$$

# %%
# CORE: kappa for any two lists of marks.
def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    p_o = np.mean(x == y)
    p_e = sum(np.mean(x == c) * np.mean(y == c) for c in np.union1d(x, y))
    return (p_o - p_e) / (1 - p_e)
print(f"agreement {np.mean(people == marks):.2f}   kappa {kappa(people, marks):.2f}")

# %% [markdown]
# `p_e` adds, for each mark, the chance that both give it at random.

# %%
# PICTURE: the scale from chance to full agreement.
draw_kappa_scale(0.84, 0.82)

# %% [markdown]
# 84% agreement sounds good. A kappa of 0.11 says it is close to luck.
#
# Guess first: a judge that accepts everything agrees on 90%. What is its kappa?

# %%
# CORE: where does kappa pass 0.6? Both still accept 90.
print("judge accepts all:", round(float(kappa(people, np.ones(100))), 2))
for both_good in [82, 86, 87, 90]:
    p_o = (both_good + (both_good - 80)) / 100
    print(f"both good {both_good}: agreement {p_o:.2f}   "
          f"kappa {(p_o - 0.82) / (1 - 0.82):.2f}")

# %% [markdown]
# The judge that accepts everything gets kappa 0.
# With 87 answers that both call good, kappa first passes 0.6.
#
# Now the same check on 1,000 answers, for three judges.

# %%
# CORE: people accept 90%. Three kinds of judge.
r = np.random.default_rng(0)
human = (r.random(1000) < 0.9).astype(int)
judges = {"always says 'good'": np.ones(1000, dtype=int),
          "random, 90% 'good'": (r.random(1000) < 0.9).astype(int),
          "mostly right": np.where(r.random(1000) < 0.95, human, 1 - human)}
for name, j in judges.items():
    print(f"{name:>20}: agreement {np.mean(human == j):.2f}   "
          f"kappa {kappa(human, j):.2f}")

# %% [markdown]
# A judge that approves everything agrees 9 times in 10, and its kappa is 0.00.
# It cannot find a bad answer, which is why you hired it.
# Also compare with the kappa between two people. That is a fair target.
#
# ## 10. Had it seen the questions?
#
# **Contamination** means that test questions, with answers, were in the training data.
# Take 400 questions and a model that can solve 60% of them.
# We mark for each question: can it solve it, and did it leak?
# It remembers 9 of 10 leaked answers.

# %%
# CORE: 400 questions with the random numbers of the page.
r = page_random(12)
luck = np.array([[r.random() for _ in range(3)] for _ in range(400)])
def exam(ability, leaked, recall=0.9):
    can = luck[:, 0] < ability
    leak = luck[:, 1] < leaked
    memory = leak & (luck[:, 2] < recall) & ~can
    return can, leak, memory

# %% [markdown]
# `can` is solved by ability. `memory` is right only because it leaked.

# %%
# CORE: first without any leak, then with 20% leaked.
def pct(share):                                       # halves round up, as on the page
    return f"{100 * share + 1e-9:.1f}%"
for leaked in [0.0, 0.2]:
    can, leak, memory = exam(0.6, leaked)
    right = can | memory
    print(f"leaked {leak.sum():3d}: right {right.sum()} of 400, "
          f"score {pct(right.mean())}, remembered only {memory.sum()}")

# %% [markdown]
# The model did not change, yet 27 more answers are right.

# %%
# PICTURE: solved, remembered or wrong.
can, leak, memory = exam(0.6, 0.2)
colors = np.where(can, GREEN, np.where(memory, VIOLET, ROSE))
draw_squares(colors, [(GREEN, "solved"), (VIOLET, "right only from memory"),
                      (ROSE, "wrong")], "20% of the questions leaked", 25, dots=leak)

# %% [markdown]
# Which number tells you the ability? Guess before you run the next cell.

# %%
# CORE: the score on the clean questions only.
print(f"all questions   {pct((can | memory).mean())}")
print(f"clean questions {pct(can[~leak].mean())}  of {(~leak).sum()} questions")

# %% [markdown]
# The clean questions give 59.5%, the same as with no leak.
# Guess first: a quarter leaks. Does a strong or a weak model gain more?

# %%
# CORE: a quarter leaked, for a strong and a weak model.
for ability in [0.8, 0.2]:
    can, leak, memory = exam(ability, 0.25)
    print(f"ability {100 * ability:.0f}%: reported score "
          f"{100 * (can | memory).mean():.1f}%, gain from memory "
          f"{100 * memory.mean():.1f} points")

# %% [markdown]
# The weak model gains far more. It has more wrong answers that memory can replace.
#
# Your turn: what is the smallest leaked share with a score of 70 or more?

# %%
# CORE: ability 60, recall 90, more and more leaked questions.
for leaked in [0.20, 0.25, 0.30]:
    can, leak, memory = exam(0.6, leaked)
    print(f"{100 * leaked:.0f}% leaked: score {pct((can | memory).mean())}")

# %% [markdown]
# It takes 30%.
#
# On average the score follows a formula, with $q$ the leaked share.
#
# $$\text{score} = \text{ability} + (1 - \text{ability}) \times q \times \text{recalled}$$
#
# 400 questions wobble around it. So we check with 100,000 questions.

# %%
# CORE: the same experiment, much larger.
def contaminated_score(leaked, ability=0.6, recall=0.9, n=100000, seed=0):
    r = np.random.default_rng(seed)
    leak = r.random(n) < leaked
    can = r.random(n) < ability; remembers = r.random(n) < recall
    right = can | (leak & remembers)
    return right.mean(), right[~leak].mean()

# %% [markdown]
# It returns the reported score and the score on the clean questions.

# %%
# CORE: four shares of leaked questions.
for q in [0, 0.05, 0.2, 0.5]:
    s, clean = contaminated_score(q)
    print(f"{100 * q:4.0f}% leaked: reported {s:.3f}   clean questions {clean:.3f}   "
          f"formula {0.6 + 0.4 * 0.9 * q:.3f}")

# %% [markdown]
# With a fifth leaked, the score rises by 7 points and the ability stays.
# The clean score shows the truth. So a private or new test set is worth much.
#
# ### A search for leaks
#
# Shingles from week 23 help. Look for long runs of words in the training text.

# %%
# CORE: one training page and two test questions.
training_page = ("Quiz night! In which year was the old mill finished? "
                 "Answer: see below. Who built the red tower? We do not know.")
test_questions = ["In which year was the old mill finished?",
                  "In which year was the west tower finished?"]

# %% [markdown]
# The page holds the first question, not the second.

# %%
# PICTURE: the training page.
draw_cards("A page in the training data",
           re.split(r"(?<=[!?.]) ", training_page), width=6)

# %% [markdown]
# Guess first: which question will be found?

# %%
# CORE: how many six-word runs of each question are on the page?
def ngrams(text, n=6):
    w = normalize(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
for q in test_questions:
    g = ngrams(q)
    print(f"{q:<45} {len(g & ngrams(training_page))} of {len(g)} runs found")

# %% [markdown]
# Both runs of the first question are on the page. It leaked.
# The second shares no run. A reworded leak would slip through this search.
#
# ## On your own machine
#
# To test a real model, only the answering function changes.
# This block is not run here. `client` stands for the library you use.
#
# ```python
# def real_model(item):
#     prompt = ("Answer with the shortest possible phrase.\n"
#               f"Question: {item['question']}\nAnswer:")
#     return client.generate(model="your-model", prompt=prompt,
#                            temperature=0, max_tokens=20).strip()
#
# result = evaluate("your-model", real_model, items, metrics)
# print(result.scores("f1").mean(), bootstrap_ci(result.scores("f1")))
# ```
#
# Record the model version, the exact prompt, the temperature and the date.
# Without them nobody can repeat your measurement.
#
# ## Recap
#
# | Question | Tool | Watch out for |
# |---|---|---|
# | What do you measure? | perplexity, exact match, F1, tests | the rule, not the skill |
# | Who decides? | a rule, a person, a model | position, length, chance agreement |
# | How sure are you? | interval, bootstrap, paired difference | one seed, two intervals |
# | Was it fair? | clean questions, search for leaks | remembered answers |
#
# And 82 against 80 on 500 questions? Look at the questions that differ.

# %%
# PICTURE: the question again, with the answer.
draw_two_scores(82, 80, "It depends on how many questions differ")

# %% [markdown]
# With 50 differing questions you cannot tell. With 16 the new model is ahead.
#
# Next: open the practice notebook and write these pieces yourself.
