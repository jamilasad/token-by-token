# %% [markdown]
# # Week 34 · Fast inference
#
# A trained model answers a request. Making the answer is called **inference**.
# Real people wait for it. So the answer must come fast.
#
# This week asks one question. **The model computes the same answer.**
# **How can it come several times faster, and for many people at once?**
#
# **One picture returns all week:** a timeline from left to right.
# First the model reads the prompt. Then it makes new tokens, one tick each.
#
# **What we build**
#
# 1. The two phases of a request: reading, then writing.
# 2. A GPT that keeps its keys and values (the KV cache), checked and timed.
# 3. The memory bill of that cache.
# 4. Batching: padding, and a queue of requests.
# 5. Speculative decoding: a small model guesses, the large one checks.
# 6. A test that the text is still the same.
# 7. When guessing pays.
# 8. Attention in tiles, and cache memory in pages.
#
# **How to use it.** Before you run a cell, say what you expect it to print.
# Timings differ between machines, so read them as rough ratios.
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
# | Amber | reading the prompt, and memory that is in use |
# | Green | new tokens, and the large model (the target) |
# | Violet | the small model (the draft) |
# | Blue | weights, or the first request |
# | Rose | waste, or a rejected token |
# | Gray | empty |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Token:** one piece of text. In this notebook, one token is one character.
# - **Attention** (week 17): each token asks a **query**.
#   Every token offers a **key** and a **value**.
# - **Causal mask** (week 18): a token sees itself and earlier tokens only.
# - **Padding mask** (week 18): a switch that hides filler tokens from attention.
# - **KV cache** (week 22): the stored keys and values of earlier tokens.

# %%
# CORE: load the libraries and fix the random numbers.
import math, time
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn, torch.nn.functional as F

np.random.seed(0); torch.manual_seed(0)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same results at each run.
# Only the timings change from run to run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
AMBER, GREEN, VIOLET, BLUE = "#C77700", "#17694A", "#6A3FB5", "#2747D4"
ROSE, GRAY, INK, DIM = "#C62F45", "#C9CDD8", "#20242F", "#5C6377"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _show(fig):
    fig.tight_layout()
    plt.show()


def _box(ax, x, y, w, h, color, text="", strong=0.28, size=10.5, dashed=False):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, alpha=strong, lw=0))
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec=color, lw=1.4,
                               ls="--" if dashed else "-"))
    if text != "":
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color=INK, fontsize=size)


def _clean(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")


def draw_timelines(rows, title):
    """rows: (name, seconds to read the prompt, seconds per tick, ticks)."""
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.95 * len(rows)))
    end = max(r[1] + r[2] * r[3] for r in rows)
    for i, (name, pre, tick, n) in enumerate(rows):
        y = -i
        ax.broken_barh([(0, pre)], (y - 0.25, 0.5), color=AMBER)
        ax.vlines(pre + tick * np.arange(1, n + 1), y - 0.25, y + 0.25,
                  color=GREEN, lw=0.8)
        ax.text(0, y + 0.34, f"{name}: first token after {pre * 1000:.0f} ms, "
                f"done after {pre + tick * n:.1f} s", color=INK, fontsize=10)
    ax.set_xlim(-0.02, end * 1.02); ax.set_ylim(-len(rows) + 0.6, 0.7)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("seconds   (amber: reading the prompt, green ticks: new tokens)")
    ax.set_title(title)
    _show(fig)


def draw_head(words, keys, values, query):
    fig, ax = plt.subplots(figsize=(8, 3.1))
    for x, t in [(1.6, "key"), (3.4, "value"), (5.5, "query")]:
        ax.text(x + 0.7, 3.25, t, ha="center", color=INK, fontweight="bold")
    for i, w in enumerate(words):
        y, new = 2 - i, i == len(words) - 1
        ax.text(1.3, y + 0.4, w, ha="right", va="center",
                color=GREEN if new else INK)
        for x, v in [(1.6, keys[i]), (3.4, values[i])]:
            _box(ax, x, y, 1.4, 0.8, AMBER, str(list(map(int, v))), dashed=new)
    _box(ax, 5.5, 0, 1.4, 0.8, GREEN, str(list(map(int, query))))
    ax.text(5.4, 2.4, "amber: stored in the cache", color=AMBER)
    ax.text(5.4, 1.9, "dashed: added this step", color=DIM)
    ax.text(5.4, 1.4, "query: used once, not stored", color=GREEN)
    ax.set_title("Three tokens, one attention head")
    _clean(ax, (-0.2, 8.6), (-0.15, 3.6))
    _show(fig)


def draw_step_times(without, with_cache, title, unit="milliseconds"):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    x = np.arange(1, len(without) + 1)
    ax.plot(x, without, ".", color=ROSE, ms=5, label="no cache")
    ax.plot(x, with_cache, ".", color=GREEN, ms=5, label="KV cache")
    ax.set_ylim(0, np.percentile(without, 95) * 1.6)
    ax.set_xlabel("new token number"); ax.set_ylabel(unit)
    ax.legend(loc="upper left", ncol=2, markerscale=2); ax.set_title(title)
    _show(fig)


def draw_tokens(ids, n_prompt):
    fig, ax = plt.subplots(figsize=(9, 1.7))
    for i, t in enumerate(ids):
        _box(ax, i, 0, 0.92, 1, AMBER if i < n_prompt else GREEN, str(int(t)))
    ax.text(n_prompt / 2, 1.3, f"prompt: {n_prompt} tokens", ha="center",
            color=AMBER)
    ax.text((n_prompt + len(ids)) / 2, 1.3, "one at a time", ha="center",
            color=GREEN)
    ax.set_title("Twelve random token numbers for the check", pad=10)
    _clean(ax, (-0.2, len(ids) + 0.2), (-0.2, 1.7))
    _show(fig)


def draw_memory(rows, title):
    """rows: (name, gigabytes of cache). Device of 80 GB, weights 14 GB."""
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(rows) + 1.3))
    for i, (name, gb) in enumerate(rows):
        y = -i
        ax.barh(y, 80, color=GRAY, alpha=0.5, height=0.6)
        ax.barh(y, 14, color=BLUE, height=0.6)
        ax.barh(y, gb, left=14, color=AMBER if 14 + gb <= 80 else ROSE, height=0.6)
        ax.text(-1, y, name, ha="right", va="center", color=INK)
        ax.text(85, y, f"{gb:.1f} GB", va="center", color=INK)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(-30, 96); ax.set_xticks([0, 14, 40, 60, 80])
    ax.set_xlabel("GB   (blue: weights, amber: cache, gray: empty)")
    ax.set_title(title)
    _show(fig)


def draw_grammar(columns):
    fig, ax = plt.subplots(figsize=(10, 3.0))
    for j, (name, words) in enumerate(columns):
        ax.text(j * 2.5 + 1.15, 6.3, name, ha="center", color=INK,
                fontweight="bold")
        for i, w in enumerate(words):
            _box(ax, j * 2.5, 5 - i, 2.3, 0.85, BLUE, w, strong=0.1, size=10)
    ax.set_title("Each sentence takes one box from each column")
    _clean(ax, (-0.1, 9.9), (-0.1, 6.7))
    _show(fig)


def draw_cells(names, rows, real, title):
    """A table of one row per request. Gray cells are padding."""
    n = len(rows[0])
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 0.9))
    for i, (name, row) in enumerate(zip(names, rows)):
        y = len(rows) - 1 - i
        ax.text(-0.3, y + 0.45, name, ha="right", va="center", color=INK)
        for j, t in enumerate(row):
            ok = bool(real[i][j])
            _box(ax, j, y, 0.94, 0.9, AMBER if ok else GRAY, t,
                 strong=0.25 if ok else 0.6, size=9)
    ax.set_title(title)
    _clean(ax, (-6.5, n + 0.2), (-0.1, len(rows) + 0.1))
    _show(fig)


def draw_lengths(lengths):
    fig, ax = plt.subplots(figsize=(7, 3.0))
    names = list("ABCDEFGH")[:len(lengths)]
    ax.bar(names, lengths, color=GREEN, width=0.6)
    for i, v in enumerate(lengths):
        ax.text(i, v + 0.3, str(v), ha="center", color=INK)
    ax.set_ylim(0, max(lengths) + 2); ax.set_ylabel("new tokens wanted")
    ax.set_xlabel("request, in order of arrival")
    ax.set_title("Eight requests are waiting")
    _show(fig)


def draw_places(plans, places=4):
    """plans: (title, list of (place, start, length)) for the same requests."""
    wide = max(s + n for _, p in plans for _, s, n in p)
    fig, axes = plt.subplots(len(plans), 1, figsize=(10, 2.5 * len(plans)),
                             squeeze=False)
    for ax, (title, plan) in zip(axes[:, 0], plans):
        total = max(s + n for _, s, n in plan)
        for y in range(places):
            _box(ax, 0, places - 1 - y, total, 0.86, ROSE, strong=0.25)
        for k, (p, s, n) in enumerate(plan):
            ax.add_patch(plt.Rectangle((s, places - 1 - p), n, 0.86, fc="white"))
            _box(ax, s, places - 1 - p, n, 0.86, GREEN, "ABCDEFGH"[k])
        ax.set_title(f"{title}: {total} steps   (green: work, rose: an idle place)")
        ax.set_xlim(-0.1, wide + 0.1); ax.set_ylim(-0.1, places)
        ax.set_yticks([places - 1 - i + 0.43 for i in range(places)],
                      [f"place {i + 1}" for i in range(places)])
        ax.set_xticks(range(wide + 1)); ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[-1, 0].set_xlabel("step")
    _show(fig)


def draw_requests(arrivals, lengths):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].plot(arrivals, np.arange(1, len(arrivals) + 1), color=BLUE, lw=2)
    axes[0].set_xlabel("step"); axes[0].set_ylabel("requests arrived so far")
    axes[0].set_title("They arrive at random moments")
    axes[1].hist(lengths, bins=range(0, 211, 10), color=GREEN)
    axes[1].set_xlabel("tokens wanted"); axes[1].set_ylabel("requests")
    axes[1].set_title("Many short answers, a few long ones")
    _show(fig)


def draw_load(rates, p95, per_step):
    """p95 and per_step: one list for static, one for continuous."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (name, color, mark) in enumerate([("static", ROSE, "s-"),
                                             ("continuous", GREEN, "o-")]):
        axes[0].plot(rates, p95[i], mark, color=color, label=name)
        axes[1].plot(rates, per_step[i], mark, color=color, label=name)
    axes[0].set_yscale("log"); axes[0].set_title("95 percent finish within")
    axes[0].set_ylabel("steps"); axes[1].set_title("Tokens made per step")
    axes[1].axhline(8, color=DIM, ls=":", label="8 places, the limit")
    axes[1].set_ylim(0, 9.5)
    for ax, spot in zip(axes, ["upper left", "lower right"]):
        ax.set_xlabel("requests arriving per step"); ax.legend(loc=spot)
    _show(fig)


def draw_guesses(words, P, Q, picks):
    fig, axes = plt.subplots(1, len(P), figsize=(10, 3.3), sharey=True)
    for i, ax in enumerate(axes):
        x = np.arange(4)
        ax.bar(x - 0.2, P[i], 0.38, color=GREEN, label="target p")
        ax.bar(x + 0.2, Q[i], 0.38, color=VIOLET, label="draft q")
        ax.set_xticks(x, words[i]); ax.set_ylim(0, 0.8)
        ax.set_title(f"guess {i + 1}: the draft says '{words[i][picks[i]]}'",
                     fontsize=10.5)
        ax.get_xticklabels()[picks[i]].set_fontweight("bold")
    axes[0].legend(); axes[0].set_ylabel("probability")
    fig.suptitle("The cat sat on ...", fontweight="bold")
    _show(fig)


def draw_two_models(p, q):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(4)
    ax.bar(x - 0.2, p, 0.38, color=GREEN, label="target p")
    ax.bar(x + 0.2, q, 0.38, color=VIOLET, label="draft q")
    ax.set_xticks(x, [f"token {i}" for i in range(1, 5)]); ax.set_ylim(0, 0.62)
    ax.set_ylabel("probability"); ax.legend()
    ax.set_title("Two made-up models over four tokens")
    _show(fig)


def draw_two_ways(p, kept, filled):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(4)
    ax.bar(x, kept, 0.6, color=GREEN, label="accepted: min(p, q)")
    ax.bar(x, filled, 0.6, bottom=kept, color=GREEN, alpha=0.4, hatch="//",
           label="replacement")
    ax.plot(x, p, "_", color=INK, ms=55, mew=2.5, label="target p")
    for i in range(4):
        ax.text(i, p[i] + 0.025, f"{kept[i]:.2f} + {filled[i]:.2f}",
                ha="center", color=INK)
    ax.set_xticks(x, [f"token {i}" for i in range(1, 5)]); ax.set_ylim(0, 0.65)
    ax.set_ylabel("probability"); ax.legend(markerscale=0.35)
    ax.set_title("Both ways together give the target")
    _show(fig)


def draw_checks(p, good, always):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    x = np.arange(4)
    for ax, got, name in [(axes[0], good, "accept or replace"),
                          (axes[1], always, "accept every guess")]:
        ax.bar(x, got, 0.6, color=GREEN if ax is axes[0] else ROSE,
               label="measured")
        ax.plot(x, p, "_", color=INK, ms=34, mew=2.5, label="target p")
        ax.set_xticks(x, [f"token {i}" for i in range(1, 5)])
        ax.set_title(name); ax.set_ylim(0, 0.65); ax.legend(markerscale=0.6)
    axes[0].set_ylabel("share of 100,000 draws")
    _show(fig)


def draw_passes(start, pieces):
    fig, ax = plt.subplots(figsize=(10, 1.9))
    x = 0.0
    for i, piece in enumerate([start] + pieces):
        first, w = i == 0, len(piece)
        for j, ch in enumerate(piece):
            _box(ax, x + j, 0, 0.9, 1, AMBER if first else GREEN,
                 "␣" if ch == " " else ch)
        ax.text(x + w / 2, -0.45, "start" if first else f"{i}", ha="center",
                color=DIM, fontsize=10)
        x += w + 0.5
    ax.set_title("Eight passes of the target (numbers below), several ticks in some")
    _clean(ax, (-0.3, x), (-0.8, 1.2))
    _show(fig)


def draw_top(samples, top=4):
    """samples: (name, strings, color, fill pattern). The first sets the order."""
    keys = [k for k, _ in Counter(samples[0][1]).most_common(top)]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    w = 0.8 / len(samples)
    for i, (name, s, color, hatch) in enumerate(samples):
        c = Counter(s)
        ax.bar(np.arange(top) + (i - (len(samples) - 1) / 2) * w,
               [c[k] / len(s) for k in keys], w * 0.9, color=color, label=name,
               hatch=hatch, alpha=0.45 if hatch else 1.0)
    ax.set_xticks(np.arange(top), [repr(k) for k in keys])
    ax.set_ylabel("share of the samples"); ax.legend()
    ax.set_title("Three characters after 'the engineer '")
    _show(fig)


def draw_gain(ks, curves):
    """curves: (name, speeds, marker)."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for name, speeds, mark in curves:
        ax.plot(ks, speeds, mark + "-", color=GREEN, label=name,
                alpha={"o": 1.0, "s": 0.75, "^": 0.55}[mark])
    ax.axhline(1, color=DIM, ls=":", label="no guessing")
    ax.set_xticks(ks); ax.set_xlabel("length of the guess, k")
    ax.set_ylabel("times faster"); ax.set_ylim(0, 3.6)
    ax.legend(loc="upper left", ncol=2); ax.set_title("A longer guess stops helping")
    _show(fig)


def draw_measured(ks, measured, formula):
    fig, ax = plt.subplots(figsize=(7, 3.3))
    x = np.arange(len(ks))
    ax.bar(x - 0.2, measured, 0.38, color=GREEN, label="measured")
    ax.bar(x + 0.2, formula, 0.38, color=GREEN, alpha=0.4, hatch="//",
           label="formula")
    ax.set_xticks(x, [f"k = {k}" for k in ks]); ax.set_ylim(0, 3.4)
    ax.set_ylabel("tokens per target pass"); ax.legend(loc="upper left")
    ax.set_title("Our two models: the formula promises more")
    _show(fig)


def draw_score_tiles(scores, values):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for i, (s, v) in enumerate(zip(scores, values)):
        x = i * 1.3 + (i >= 2) * 0.6
        _box(ax, x, 1, 1.2, 0.8, AMBER, f"{s:g}")
        _box(ax, x, 0, 1.2, 0.8, BLUE, f"{v:g}", strong=0.12)
    ax.text(-0.2, 1.4, "score", ha="right", va="center", color=INK)
    ax.text(-0.2, 0.4, "value", ha="right", va="center", color=INK)
    for x, name in [(1.25, "tile 1"), (4.45, "tile 2")]:
        ax.text(x, 2.05, name, ha="center", color=INK, fontweight="bold")
    ax.set_title("One query, four keys, tiles of two", pad=8)
    _clean(ax, (-1.4, 6.0), (-0.1, 2.5))
    _show(fig)


def draw_table(n, tile):
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    _box(ax, 0, 0, n, n, GRAY, strong=0.4)
    _box(ax, 0, n - tile, tile, tile, AMBER, strong=0.9)
    ax.annotate("one tile", (tile, n - tile / 2), (n * 0.3, n * 0.8),
                color=INK, arrowprops={"arrowstyle": "->", "color": INK})
    ax.text(n / 2, n * 0.4, f"the whole table\n{n} × {n} scores",
            ha="center", color=INK)
    ax.set_title("Only one tile is held at once"); ax.set_aspect("equal")
    _clean(ax, (-5, n + 5), (-5, n + 5))
    _show(fig)


def draw_reserve(lengths, longest=16, page=4):
    n = len(lengths)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, paged in zip(axes, [False, True]):
        total = 0
        for i, used in enumerate(lengths):
            held = math.ceil(used / page) * page if paged else longest
            total += held
            for j in range(held):
                _box(ax, j, n - 1 - i, 0.9, 0.82, AMBER if j < used else ROSE,
                     strong=0.75 if j < used else 0.2)
        name = f"pages of {page}" if paged else f"reserve {longest} for each"
        ax.set_title(f"{name}: {total} cells held")
        ax.set_xlim(-0.2, longest + 0.2); ax.set_ylim(-0.2, n)
        ax.set_xticks(range(0, longest + 1, page)); ax.set_xlabel("cells")
    axes[0].set_yticks(np.arange(n) + 0.4, [f"request {n - i}" for i in range(n)])
    fig.suptitle("Amber: holds a token. Rose: held, but empty.", fontsize=10.5)
    _show(fig)


def draw_fit(rows, size):
    """rows: (name, requests that fit, share of the memory with real tokens)."""
    fig, ax = plt.subplots(figsize=(10, 2.7))
    for i, (name, fitted, share) in enumerate(rows):
        ax.barh(-i, 1, color=ROSE, alpha=0.25, height=0.6)
        ax.barh(-i, share, color=AMBER, height=0.6)
        ax.text(1.02, -i, f"{fitted} requests", va="center", color=INK)
    ax.set_yticks(range(0, -len(rows), -1), [r[0] for r in rows])
    ax.set_xlim(0, 1.2); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(f"share of the {size:,} cells   (amber: holds a token, rose: unused)")
    ax.set_title("Smaller pieces leave less memory unused")
    _show(fig)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Read first, then write
#
# **Why now:** weeks 28 to 33 made a good and small model.
# Now real people wait for its answer. What do they wait for?
#
# A request has two phases.
#
# - **Prefill:** the model reads the whole prompt in one pass.
# - **Decoding:** it writes the answer, one pass for each new token.
#
# Our **example machine** is made up, with round numbers.
# Any pass takes at least 20 ms. Each token in the pass adds 0.1 ms.
#
# **Guess first:** the prompt has 1,000 tokens and the answer has 200.
# Does most of the time go to reading or to writing?

# %%
# CORE: the time of one request on the example machine.
def pass_time(tokens):
    return 0.020 + 0.0001 * tokens          # seconds

prefill = pass_time(1000)                   # one pass over the whole prompt
tick = pass_time(1)                         # one new token
total = prefill + 199 * tick
print(f"time to first token: {prefill * 1000:.0f} ms   one tick: {tick * 1000:.1f} ms")
print(f"tokens per second: {199 / (total - prefill):.1f}   total: {total:.1f} s")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_timelines([("prompt of 1,000 tokens", prefill, tick, 199)],
               "One request: reading is short, writing is long")

# %% [markdown]
# **Answer:** writing. The first token is counted at the end of the amber block.
# Then come 199 more ticks.
#
# | Number | What it tells | Here |
# |---|---|---|
# | time to first token | how long until something appears | 120 ms |
# | tokens per second | how fast the answer then flows | 49.8 |
# | total time | how long the whole answer takes | 4.1 s |
#
# **Guess first:** the prompt grows to 8,000 tokens. What gets longer?

# %%
# CORE: the same machine with a prompt eight times longer.
longer = pass_time(8000)
print(f"time to first token: {longer * 1000:.0f} ms   one tick: {tick * 1000:.1f} ms")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_timelines([("prompt of 1,000 tokens", prefill, tick, 199),
                ("prompt of 8,000 tokens", longer, tick, 199)],
               "A longer prompt delays the first token")

# %% [markdown]
# Only the first wait grows. The ticks keep their length, **if** the model keeps
# the keys and values. The next section shows why.
#
# In prefill the GPU does a lot of arithmetic on many tokens together.
# In decoding it mostly waits for the weights to arrive from memory.
#
# ## 2. Keep keys and values
#
# **Why now:** each tick needs the whole text so far.
# Must we compute it again each time?
#
# Take one attention head and three tokens: "the", "old", "baker".
# Each key, value and query has two numbers here.

# %%
# CORE: the small numbers of one head. The new token is "baker".
words = ["the", "old", "baker"]
K = np.array([[1., 0.], [0., 1.], [1., 1.]])     # one key per token
V = np.array([[1., 2.], [3., 0.], [0., 1.]])     # one value per token
Q = np.array([[2., 0.], [0., 2.], [1., 1.]])     # one query per token

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_head(words, K, V, Q[2])

# %% [markdown]
# First the full way. Every token asks its query. The causal mask hides later keys.
#
# **Guess first:** when "baker" arrives, do the outputs of "the" and "old" change?

# %%
# CORE: attention in full, on the first n tokens.
def attend(q, k, v):
    scores = q @ k.T / math.sqrt(2)
    later = np.triu(np.ones(scores.shape, bool), 1 + scores.shape[1] - scores.shape[0])
    weights = np.where(later, 0, np.exp(scores))
    return weights / weights.sum(1, keepdims=True) @ v

print("two tokens:\n", attend(Q[:2], K[:2], V[:2]))
print("three tokens:\n", attend(Q, K, V))

# %% [markdown]
# The first two rows are the same. Earlier tokens never see later ones.
# So their keys, values and outputs stay as they are.
#
# | Code | What it does |
# |---|---|
# | `q @ k.T / math.sqrt(2)` | one score for each query and key (week 17) |
# | `later` | marks the keys that come after the query's token |
# | `np.where(later, 0, ...)` | gives those keys no weight |
# | `... @ v` | mixes the values with the weights |
#
# Now the short way. Keep the first two keys and values. Compute only the new row.

# %%
# CORE: attention with a store. Only the new token is computed.
K_store, V_store = K[:2], V[:2]                  # kept from earlier
K_store = np.vstack([K_store, K[2]])             # add the new key
V_store = np.vstack([V_store, V[2]])             # and the new value
print("only the new row:", attend(Q[2:], K_store, V_store)[0])

# %% [markdown]
# It is the third row of the full way. The **query** is not stored.
# It is used once, in the pass of its own token.
#
# This store is the **KV cache**. What does it save for the example request?
# Without it, every new token sends the whole text through the model again.

# %%
# CORE: count the tokens that go through the model for 1,000 + 199.
with_cache = [1000] + [1] * 199                  # tokens in each pass
no_cache = [1000 + i for i in range(200)]
print("token passes with cache:", sum(with_cache), "  without:", f"{sum(no_cache):,}")
for name, passes in [("with cache", with_cache), ("without", no_cache)]:
    print(f"{name:>10}: last pass {pass_time(passes[-1]) * 1000:5.1f} ms"
          f"   total {sum(map(pass_time, passes)):4.1f} s")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_step_times([pass_time(n) * 1000 for n in no_cache],
                [pass_time(n) * 1000 for n in with_cache],
                "Example machine: time of each pass")

# %% [markdown]
# Both start with the same pass over the prompt. Then the cache keeps each tick at 20 ms.
# Without it, a tick takes 120 to 140 ms.
#
# ### A GPT with a cache
#
# Now the real code. This is the GPT of week 21 with two additions.
# Attention can take the keys and values of earlier tokens and glue new ones on the end.
# The caller can also say which **positions** the new tokens have.

# %%
# CORE: one transformer block that can continue from a cache.
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, past, mask):
        B, T, D = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x)), (k, v)

# %% [markdown]
# `B` is the number of texts, `T` the new tokens, `D` the numbers per token.
# `P` below is the number of earlier tokens.
#
# | Code | What it does | Shape |
# |---|---|---|
# | `qkv.permute(...)` | q, k and v of the new tokens | (B, heads, T, D/heads) |
# | `torch.cat(...)` | new keys after the stored ones | (B, heads, P+T, D/heads) |
# | `scaled_dot_...` | new queries look at all keys | (B, heads, T, D/heads) |
# | `self.mlp(...)` | the block's small network | (B, T, D) |
# | `return ..., (k, v)` | hand back the longer store | |

# %%
# CORE: the whole model. It returns logits and the new cache.
class GPT(nn.Module):
    def __init__(self, vocab, d=48, heads=4, layers=2, ctx=256):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx, cache=None, positions=None, pad_mask=None):
        B, T = idx.shape                       # idx holds the NEW tokens only
        past = 0 if cache is None else cache[0][0].shape[2]
        if positions is None:
            positions = torch.arange(past, past + T).expand(B, T)
        mask = torch.ones(T, past + T, dtype=torch.bool).tril(past)
        if pad_mask is not None:               # (B, past + T), True for real tokens
            mask = mask[None, None] & pad_mask[:, None, None, :]
        x, new_cache = self.tok(idx) + self.pos(positions), []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if cache is None else cache[i], mask)
            new_cache.append(kv)
        return self.head(self.ln(x)), new_cache

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `past` | how many tokens the cache already holds |
# | `positions` | place numbers of the new tokens, continuing after the cache |
# | `.tril(past)` | new token i sees the past and the new tokens up to i |
# | `pad_mask` | hides padding, used in section 4 |
# | `new_cache` | one (keys, values) pair for each layer |
#
# The **logits** are the model's scores for the next token.
# We check the cache with random tokens and an untrained model.

# %%
# CORE: an untrained model, 12 random tokens, all at once.
big = GPT(vocab=100, d=128, heads=4, layers=4).eval()
tokens = torch.randint(0, 100, (1, 12))
with torch.no_grad():
    full, _ = big(tokens)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tokens(tokens[0], 8)

# %% [markdown]
# **Guess first:** will the two ways give exactly the same logits?

# %%
# CORE: the prompt first, then one token at a time with the cache.
with torch.no_grad():
    first, cache = big(tokens[:, :8])                  # prefill
    steps = [first]
    for t in range(8, 12):                             # decoding
        logits, cache = big(tokens[:, t:t + 1], cache)
        steps.append(logits)
print("cache of one layer, keys:", tuple(cache[0][0].shape))
print("largest difference of logits:", (torch.cat(steps, 1) - full).abs().max().item())

# %% [markdown]
# The shape reads (texts, heads, tokens, numbers per head).
# The difference is below one millionth. That is rounding noise.
# The cache changes the cost and leaves the answer alone.
#
# Now the cost on your computer.

# %%
# CORE: write n_new tokens, always the most likely one. Time each step.
@torch.no_grad()
def generate(model, prompt, n_new, use_cache):
    idx, cache, times = prompt, None, []
    for _ in range(n_new):
        t0 = time.perf_counter()
        if use_cache:
            logits, cache = model(idx if cache is None else idx[:, -1:], cache)
        else:
            logits, _ = model(idx)
        idx = torch.cat([idx, logits[:, -1:].argmax(-1)], dim=1)
        times.append(time.perf_counter() - t0)
    return idx, np.array(times)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `idx[:, -1:]` | with a cache, only the newest token goes in |
# | `model(idx)` | without a cache, the whole text goes in again |
# | `.argmax(-1)` | picks the most likely next token (**greedy**) |
# | `times` | seconds for each new token |
#
# **Guess first:** 32 tokens of prompt and 200 new tokens.
# How many times faster is the cache?

# %%
# CORE: the same 200 tokens, without and with the cache.
prompt = torch.randint(0, 100, (1, 32))
slow, t_slow = generate(big, prompt, 200, use_cache=False)
fast, t_fast = generate(big, prompt, 200, use_cache=True)
print("same tokens:", torch.equal(slow, fast))
print(f"without cache: {t_slow.sum():.2f} s    with cache: {t_fast.sum():.2f} s"
      f"    ratio {t_slow.sum() / t_fast.sum():.1f}")
print("tokens processed without cache:", sum(32 + i for i in range(200)),
      "  with cache:", 32 + 199)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_step_times(t_slow * 1000, t_fast * 1000, "Toy GPT on your computer")

# %% [markdown]
# Without the cache, each pass reads the whole text again, so the dots lie higher.
# With the cache, they stay low and nearly flat.
# The token count falls much more than the time does.
# This model is tiny, so each call has a fixed cost that the cache cannot remove.
# Scattered dots come from a busy computer. A few may lie above the picture.
#
# ## 3. What the cache costs
#
# **Why now:** the cache trades memory for time. How much memory?
#
# Each token keeps one key and one value in every layer.
#
# $$\text{bytes} = 2 \times L \times h \times d_{head} \times T \times B \times b$$
#
# | Sign | What it is | Example |
# |---|---|---|
# | 2 | keys and values | 2 |
# | $L$ | layers | 32 |
# | $h$ | key/value heads | 32 |
# | $d_{head}$ | numbers in one head | 128 |
# | $T$ | tokens of one text | 4,096 |
# | $B$ | texts at once | 1 |
# | $b$ | bytes for one number (16 bits) | 2 |

# %%
# CORE: the formula, checked against the toy cache of section 2.
def kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch, bytes_per_number=2):
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per_number

measured = sum(k.element_size() * k.nelement() + v.element_size() * v.nelement()
               for k, v in cache)
print("our toy cache, measured:", measured,
      " by formula:", kv_cache_bytes(4, 4, 32, 12, 1, 4))

# %% [markdown]
# The two numbers are equal. The toy model uses 4 bytes per number (32 bits).
#
# **Guess first:** the example model has 14 GB of weights (7 billion at 16 bits).
# Is the cache of 16 people larger or smaller than that?

# %%
# CORE: the example model.
ex = dict(layers=32, kv_heads=32, head_dim=128)
size = lambda tokens, batch: kv_cache_bytes(**ex, tokens=tokens, batch=batch)
print(f"example model, 1 token      : {size(1, 1) / 1e6:.2f} MB")
print(f"example model, 4,096 tokens : {size(4096, 1) / 1e9:.2f} GB")
print(f"the same with 16 users      : {size(4096, 16) / 1e9:.1f} GB")
few = kv_cache_bytes(32, 8, 128, 4096, 16)
print(f"with 8 key/value heads      : {few / 1e9:.1f} GB")

# %% [markdown]
# Larger: 34.4 GB for 16 people. With 8 key/value heads it is a quarter, 8.6 GB.
# Sharing keys and values between heads is **grouped-query attention** (week 26).
#
# Now put it on a device with 80 GB. The weights take 14 GB, so 66 GB are free.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_memory([(f"{n} {'person' if n == 1 else 'people'}, {h} heads",
              kv_cache_bytes(32, h, 128, 4096, n) / 1e9)
             for n, h in [(1, 32), (8, 32), (16, 32), (32, 32), (16, 8)]],
            "A device of 80 GB, 4,096 tokens for each person")

# %% [markdown]
# The row with 32 people is rose: it does not fit.
#
# **Guess first:** 30 people fit with 32 heads. How many fit with 8 heads?

# %%
# CORE: how many people fit into the free 66 GB?
for heads in (32, 8):
    per_person = kv_cache_bytes(32, heads, 128, 4096, 1)
    print(f"{heads:2d} key/value heads: {int(66e9 // per_person)} people")

# %% [markdown]
# About four times as many. On a server, the cache often limits the number of users.
#
# **Your turn:** add a cell. Call `kv_cache_bytes` for 64 people, 8 heads and 4,096
# tokens, with `bytes_per_number=1`. Is the cache below 20 GB?
# (With 16 bits it is 34.4 GB.)

# %% [markdown]
# ## 4. Many people, one pass
#
# **Why now:** one pass reads all weights from memory.
# It is a waste to do that for one person.
#
# So a server runs several requests together. That group is a **batch**.
# First we need two trained models to talk to. Their text is made of made-up sentences.

# %%
# CORE: the word lists for our sentences.
rng_text = np.random.default_rng(1)
names = ["the fox", "a sailor", "the old baker", "my sister", "the engineer",
         "a quiet child"]
verbs = ["finds", "paints", "repairs", "carries", "forgets", "borrows"]
things = ["a red lantern", "the broken clock", "two silver keys", "an empty boat",
          "the long letter", "a warm loaf"]
places = ["near the harbor", "after the storm", "behind the mill", "before sunrise",
          "on the bridge"]

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_grammar([("who", names), ("does", verbs), ("what", things), ("where", places)])

# %% [markdown]
# Every sentence is one box from each column. The models learn this pattern.

# %%
# CORE: 3,000 random sentences, turned into character numbers.
def sentence():
    pick = lambda options: options[rng_text.integers(len(options))]
    return f"{pick(names)} {pick(verbs)} {pick(things)} {pick(places)}. "

text = "".join(sentence() for _ in range(3000))
print(text[:120])

# %% [markdown]
# That is the start of the text. The models will see these characters only.

# %%
# CORE: turn characters into numbers.
chars = ["_"] + sorted(set(text))                   # "_" is padding, number 0
encode = lambda s: [chars.index(c) for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)
data = torch.tensor(encode(text))
print(len(chars), "characters:", "".join(chars))

# %% [markdown]
# Every character has a number: its place in this list.

# %%
# CORE: a short training loop (week 21).
def train(model, steps, seed, lr=3e-3, ctx=48, size=24):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        i = torch.randint(0, len(data) - ctx - 1, (size,))
        x = torch.stack([data[j:j + ctx + 1] for j in i])
        logits, _ = model(x[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    n = sum(p.numel() for p in model.parameters())
    print(f"{n:6d} parameters   final training loss {loss.item():.3f}")
    return model.eval()

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `torch.randint(...)` | picks random places in the text |
# | `x[:, :-1]`, `x[:, 1:]` | the input, and the same text shifted by one |
# | `cross_entropy` | the loss: how badly the next character was predicted |
# | `opt.step()` | changes the weights a little |

# %%
# CORE: the large model (the target) and the small one (the draft).
torch.manual_seed(0)
target = train(GPT(len(chars), d=48, heads=4, layers=2), steps=400, seed=0)
draft = train(GPT(len(chars), d=24, heads=2, layers=1), steps=300, seed=1)

# %% [markdown]
# A smaller **loss** is better. The draft is about five times smaller and much worse.
# It is used in section 5.
#
# ### Prompts of different lengths
#
# A batch is a rectangle of numbers. So short prompts are filled with a **padding** token.
# For writing we pad on the **left**. Then every row ends with its real last character.

# %%
# CORE: fill the short prompts on the left.
def left_pad(prompts):
    longest = max(len(p) for p in prompts)
    ids = torch.tensor([[0] * (longest - len(p)) + encode(p) for p in prompts])
    real = torch.tensor([[False] * (longest - len(p)) + [True] * len(p)
                         for p in prompts])
    return ids, real

# %% [markdown]
# `ids` holds the character numbers. `real` marks the cells that are not padding.

# %%
# CORE: three prompts of different lengths.
prompts = ["the fox p", "my sister repairs the b", "a"]
ids, real = left_pad(prompts)
print("shape:", tuple(ids.shape), "  real cells per row:", real.sum(1).tolist())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
shown = [["␣" if c == " " else c for c in "_" * (23 - len(p)) + p] for p in prompts]
draw_cells(["request 1", "request 2", "request 3"], shown, real,
           "Three prompts in one rectangle (gray: padding)")

# %% [markdown]
# Padding must be invisible to attention: that is the **mask** `real`.
# Positions must count real characters only.

# %%
# CORE: the position of every cell, the right way.
positions = (real.long().cumsum(1) - 1).clamp(min=0)
print("request 3:", positions[2, -4:].tolist(), " (last four cells)")
print("counting all cells:", list(range(19, 23)))

# %% [markdown]
# Request 3 has one real character, so its place number is 0.
# Counting all cells would call it number 22.
#
# | Code | What it does |
# |---|---|
# | `real.long().cumsum(1)` | counts real cells from the left |
# | `- 1` | place numbers start at 0 |
# | `.clamp(min=0)` | padding cells get 0 |

# %%
# CORE: write a whole batch, with a switch for each repair.
@torch.no_grad()
def generate_batch(model, prompts, n_new, fix_mask=True, fix_positions=True):
    ids, real = left_pad(prompts)
    positions = torch.arange(ids.shape[1]).expand_as(ids)
    if fix_positions:
        positions = (real.long().cumsum(1) - 1).clamp(min=0)
    out, cache, new = ids, None, ids
    for _ in range(n_new):
        mask = real if fix_mask else torch.ones_like(real)
        logits, cache = model(new, cache, positions, pad_mask=mask)
        new = logits[:, -1:].argmax(-1)
        out = torch.cat([out, new], 1)
        real = torch.cat([real, torch.ones(len(prompts), 1, dtype=torch.bool)], 1)
        positions = positions[:, -1:] + 1
    return [decode(row[ids.shape[1]:].tolist()) for row in out]

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `torch.arange(...)` | the wrong positions: count every cell |
# | `if fix_positions` | the right ones: count real cells only |
# | `mask = real if fix_mask ...` | hide padding, or show it to everyone |
# | `real = torch.cat(...)` | new characters are real |
# | `positions[:, -1:] + 1` | each new one sits one place further |
#
# **Guess first:** which mistake changes the text of which request?

# %%
# CORE: each request alone, then in a batch, right and wrong.
alone = [decode(generate(target, torch.tensor([encode(p)]), 20, True)[0][0, len(p):]
                .tolist()) for p in prompts]
print("one at a time      :", alone)
print("batched, correct   :", generate_batch(target, prompts, 20))
print("batched, no mask   :", generate_batch(target, prompts, 20, fix_mask=False))
print("batched, wrong pos :", generate_batch(target, prompts, 20, fix_positions=False))

# %% [markdown]
# Repaired, each request gets the text it would have got alone.
# Without a repair, requests 1 and 3 change and nothing warns you.
# Request 2 is the longest, so it has no padding and stays the same.

# %%
# CORE: how much of the rectangle holds real characters?
lens = [len(p) for p in prompts]
print(f"useful cells: {sum(lens)} of {3 * max(lens)}"
      f"  ({sum(lens) / (3 * max(lens)):.0%})")

# %% [markdown]
# Padding is waste: about half of the rectangle does nothing.
#
# ### Waiting for the longest
#
# Padding is one kind of waste. Answers of different lengths are another.
# Take eight requests, A to H, and a server with four places.

# %%
# CORE: the tokens that each request wants.
wanted = [5, 3, 12, 4, 6, 2, 7, 3]

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_lengths(wanted)

# %% [markdown]
# There are two ways to fill the places.
#
# - **Static:** take four requests. Wait until the longest one is done.
#   Then take four more.
# - **Continuous:** when a request ends, the next one takes its place in the next step.
#
# **Guess first:** C wants 12 tokens. How many steps will the static way need?

# %%
# CORE: the static way, four at a time. A plan is (place, start, length).
static, start = [], 0
for first in range(0, len(wanted), 4):
    batch = wanted[first:first + 4]
    static += [(place, start, n) for place, n in enumerate(batch)]
    start += max(batch)
print("steps:", start, "  end of each:", [s + n for _, s, n in static])

# %%
# CORE: the continuous way. Each request takes the place that is free first.
cont, free = [], [0, 0, 0, 0]
for n in wanted:
    place = free.index(min(free))
    cont.append((place, free[place], n))
    free[place] += n
print("steps:", max(free), "  end of each:", [s + n for _, s, n in cont])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_places([("static", static), ("continuous", cont)])

# %%
# CORE: how much of the places works, and when does a request end on average?
for name, plan in [("static", static), ("continuous", cont)]:
    steps = max(s + n for _, s, n in plan)
    ends = [s + n for _, s, n in plan]
    print(f"{name:>10}: {sum(wanted) / (4 * steps):.0%} of the places work,"
          f" mean end at step {np.mean(ends):.2f}")

# %% [markdown]
# Static: 19 steps and 55% work. Continuous: 12 steps and 88%.
# The requests E to H waited before, and now they end much sooner.
#
# **Your turn:** change `4` to `2` in the two plan cells and in the last cell.
# Also change `[0, 0, 0, 0]` to `[0, 0]`. Which way needs fewer steps now?
# (The picture cell still draws four places.)
#
# ### A larger test
#
# Now requests arrive at random moments. The server has 8 places.
# Time is counted in **steps**: one step makes one token for every busy place.
# For a simple model, a prompt is read in the step in which the request joins.

# %%
# CORE: 600 random requests.
def make_requests(n, rate, rng):
    arrivals = np.cumsum(rng.exponential(1 / rate, n))
    lengths = rng.geometric(1 / 40, n).clip(4, 200)
    return arrivals, lengths

arrivals, lengths = make_requests(600, rate=0.1, rng=np.random.default_rng(5))
print("average length:", lengths.mean().round(1), "  longest:", lengths.max())

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `rng.exponential(1 / rate, n)` | `n` random waiting times between two requests, on average `1 / rate` steps. |
# | `rng.geometric(1 / 40, n)` | `n` random lengths. Each token is the last with chance 1/40, so 40 tokens on average. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_requests(arrivals, lengths)

# %%
# CORE: the server, one step at a time.
def simulate(arrivals, lengths, slots, policy):
    n = len(arrivals)
    waiting, running, finish, start = [], {}, np.zeros(n), np.zeros(n)
    t, nxt, busy, steps = 0, 0, 0, 0
    while nxt < n or waiting or running:
        while nxt < n and arrivals[nxt] <= t:
            waiting.append(nxt); nxt += 1
        idle = not any(left > 0 for left in running.values())
        if policy == "continuous" or idle:
            running = {r: left for r, left in running.items() if left > 0}
            while waiting and len(running) < slots:
                r = waiting.pop(0); running[r] = int(lengths[r]); start[r] = t
        t += 1
        steps += bool(running)
        for r in running:
            if running[r] > 0:
                running[r] -= 1; busy += 1
                if running[r] == 0:
                    finish[r] = t
        if policy == "continuous":
            running = {r: left for r, left in running.items() if left > 0}
        elif not any(left > 0 for left in running.values()):
            running = {}
    return finish - arrivals, start - arrivals, busy / t, busy / (steps * slots)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `waiting` | requests that arrived and have no place yet |
# | `running` | a table: request number, tokens still to make |
# | `idle` | true when no request has tokens left |
# | `if policy == ... or idle` | continuous: join any time; static: only when idle |
# | `running[r] -= 1` | one step gives one token to each busy request |
# | `finish - arrivals` | **latency**: steps from arrival to the last token |
#
# The result also holds the wait before the start, and two measures of use.
# The **p50** latency is the middle value: half of the requests are faster.
# The **p95** latency is the value that 95 percent of the requests stay under.
#
# **Guess first:** which policy has the shorter typical latency?

# %%
# CORE: the same requests under both policies.
for policy in ["static", "continuous"]:
    latency, wait, throughput, used = simulate(arrivals, lengths, 8, policy)
    print(f"{policy:>10}: tokens per step {throughput:.2f}   "
          f"places doing useful work {used:.0%}")
    print(f"{'':>10}  latency p50 {np.percentile(latency, 50):.0f}  "
          f"p95 {np.percentile(latency, 95):.0f}   mean wait {wait.mean():.0f}")

# %% [markdown]
# Static: half of the requests need 1,057 steps or more. Continuous: 26.
# About 4 tokens of work arrive per step. Static cannot keep up with that.
# Its places wait for the longest answer, so a queue grows.
# Now change how often requests arrive.

# %%
# CORE: seven arrival rates, both policies.
rates = [0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.18]
p95, per_step = [[], []], [[], []]
for i, policy in enumerate(["static", "continuous"]):
    for r in rates:
        out = simulate(*make_requests(600, r, np.random.default_rng(6)), 8, policy)
        p95[i].append(np.percentile(out[0], 95))
        per_step[i].append(out[2])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_load(rates, p95, per_step)

# %% [markdown]
# Static falls behind at a much lower rate.
# When arrivals outpace the server, the queue and the latency keep growing.
#
# Batches also have a price. A new request must first have its prompt read.
# That prefill takes time, and every request in the batch waits for it.
# Servers therefore cut a long prompt into **chunks** and read one chunk per step.

# %% [markdown]
# ## 5. Guess, then check
#
# **Why now:** other people can fill a pass. Can one person's text fill it too?
#
# A small **draft** model guesses the next few tokens.
# The large **target** model reads all the guesses in **one** pass.
# That pass gives its probabilities at every guess. So it can check them all.
#
# Here are three guesses after "The cat sat on". The numbers are made up.
# `p` is the target's probability, `q` the draft's.

# %%
# CORE: three guesses. P is the target, Q the draft.
V = [["the", "a", "my", "his"], ["mat", "sofa", "bed", "rug"],
     ["and", ".", "while", "near"]]
P = [[.55, .2, .15, .1], [.4, .25, .15, .2], [.2, .5, .2, .1]]
Q = [[.6, .25, .05, .1], [.5, .15, .25, .1], [.55, .25, .1, .1]]
guess = [0, 0, 1]                  # the draft proposed "the", "mat", "."
u = [0.85, 0.82]                   # the random numbers of the two checks

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_guesses(V, P, Q, guess)

# %% [markdown]
# Three rules decide, one guess after the other.
#
# | Case | Rule | Example |
# |---|---|---|
# | `p ≥ q` | accept | p = 0.55, q = 0.40: accept |
# | `p < q` | accept with chance `p / q` | p = 0.20, q = 0.80: chance 0.25 |
# | rejected | draw a replacement and stop | the rest is thrown away |
#
# "With chance p / q" means: draw a random number from 0 to 1.
# Accept if it is below `p / q`.
#
# **Guess first:** is "mat" accepted? Its `p / q` is 0.40 / 0.50.
# The random number is 0.82.

# %%
# CORE: check the guesses in order.
for i in range(3):
    x = guess[i]
    ratio = min(1.0, P[i][x] / Q[i][x])
    accepted = u[i] < ratio
    print(f"{V[i][x]:>4}: p/q = {ratio:.2f}, random {u[i]:.2f} ->",
          "accepted" if accepted else "REJECTED")
    if not accepted:
        break

# %% [markdown]
# "the" is accepted and "mat" is rejected. The "." is never looked at.
# Now a replacement for "mat". It comes from what is **left** of p:
# the part that the draft's guesses could not provide.

# %%
# CORE: the leftover of p after removing q.
left = np.maximum(np.array(P[1]) - np.array(Q[1]), 0)
left = left / left.sum()
for word, share in zip(V[1], left):
    print(f"{word:>5}: {share:.2f}")

# %% [markdown]
# Only "sofa" and "rug" are left, half each. The lesson page draws "sofa".
# So this one pass gave two tokens: "the sofa".
#
# The rule as a function:

# %%
# CORE: one check. Returns (token, accepted).
def accept_or_replace(p, q, x, rng):
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True
    left = np.maximum(p - q, 0)
    return int(rng.choice(len(p), p=left / left.sum())), False

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `rng.random()` | a random number from 0 to 1 |
# | `min(1.0, p[x] / q[x])` | the chance to accept the guessed token `x` |
# | `np.maximum(p - q, 0)` | what is left of p |
# | `left / left.sum()` | makes the leftover add up to 1 |
#
# ## 6. Is it still the same text?
#
# **Why now:** a small model guesses for the large one.
# Do we still get the large model's text?
#
# Test the rule on two made-up models over four tokens.
# The draft is far too fond of the last token.

# %%
# CORE: the target p and the draft q.
p = np.array([0.50, 0.30, 0.15, 0.05])
q = np.array([0.30, 0.20, 0.10, 0.40])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_models(p, q)

# %% [markdown]
# A token can come out in two ways.
#
# - The draft proposes it and the check accepts it. The chance is `min(p, q)`.
# - A guess is rejected and the token is the replacement.
#
# **Guess first:** add the two parts. Which row do you get: `p` or `q`?

# %%
# CORE: the two ways, computed exactly.
kept = np.minimum(p, q)                      # proposed and accepted
rejected = 1 - kept.sum()                    # chance that a guess is rejected
left = np.maximum(p - q, 0)
filled = rejected * left / left.sum()        # replaced by this token
print("accepted part :", kept, "  together", kept.sum().round(2))
print("replacement   :", filled)
print("sum of both   :", kept + filled)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_ways(p, kept, filled)

# %% [markdown]
# The sum is `p`, exactly. In one line: `min(p, q) + max(0, p − q) = p`.
# (The rejected share, 0.35, equals the sum of the leftover, so nothing is lost.)
#
# Now try it with 100,000 random draws.

# %%
# CORE: draw from the draft, then check, 100,000 times.
rng = np.random.default_rng(0)
counts, accepted = np.zeros(4), 0
for _ in range(100_000):
    token, ok = accept_or_replace(p, q, int(rng.choice(4, p=q)), rng)
    counts[token] += 1; accepted += ok
print("target  p:", p)
print("measured :", counts / counts.sum())
print("accepted :", accepted / 100_000, "  predicted, sum of min(p, q):", kept.sum())

# %% [markdown]
# The measured shares follow `p` to the second decimal. 65% of the guesses were accepted.
#
# What if the server skips the check and accepts every guess?
#
# **Guess first:** how often does the last token come out then?

# %%
# CORE: the broken way. Every guess of the draft is accepted.
rng = np.random.default_rng(0)
always = np.bincount(rng.choice(4, size=100_000, p=q), minlength=4) / 100_000
print("accept every guess:", always)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_checks(p, counts / counts.sum(), always)

# %% [markdown]
# It comes out about 40% of the time, as the draft wants. It should be 5%.
# The check is what keeps the target's text.
#
# **Your turn:** now let the draft equal the target. Add a cell with
# `print([accept_or_replace(p, p, 3, rng)[1] for _ in range(20)])`.
# Is a guess ever rejected?
#
# ### The trained models
#
# Now use the two models of section 4. To save time we remember
# the probabilities that we already computed for a text.

# %%
# CORE: the probabilities of the next character, stored after the first use.
memo = {}
@torch.no_grad()
def next_probs(model, context):
    key = (id(model), context)
    if key not in memo:
        logits, _ = model(torch.tensor([encode(context)]))
        memo[key] = torch.softmax(logits[0, -1].double(), -1).numpy()
    return memo[key]

# %%
# CORE: the new characters from ONE pass of the target.
def speculative_round(context, k, rng):
    proposed, qs = "", []
    for _ in range(k):                                  # the draft, one at a time
        q = next_probs(draft, context + proposed)
        qs.append(q); proposed += chars[rng.choice(len(q), p=q)]
    # A real system does the next line in a single pass of the target.
    ps = [next_probs(target, context + proposed[:i]) for i in range(k + 1)]
    out = ""
    for i in range(k):
        token, ok = accept_or_replace(ps[i], qs[i], chars.index(proposed[i]), rng)
        out += chars[token]
        if not ok:
            return out
    return out + chars[rng.choice(len(ps[k]), p=ps[k])]  # all accepted: one extra

# %% [markdown]
# | Code | What it does |
# |---|---|
# | the first loop | the draft proposes `k` characters and keeps its `q` |
# | `ps = [...]` | the target's `p` at each place, and one more |
# | `accept_or_replace(...)` | checks the guesses in order |
# | `return out` | stop at the first rejection |
# | the last line | all accepted, so the target adds one more for free |

# %%
# CORE: eight passes of the target, four guesses each.
rng = np.random.default_rng(0)
line, pieces = "the ", []
for _ in range(8):
    piece = speculative_round(line, 4, rng)
    print(f"target pass gave {len(piece)} characters: {piece!r}")
    pieces.append(piece)
    line += piece
print(line)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_passes("the ", pieces)

# %% [markdown]
# Some passes give one character, others two, three or four.
# Plain decoding would give one per pass.
#
# Does the text follow the target's probabilities? Draw many three-character endings.
# Two samples never agree fully, so we also compare the target with itself.

# %%
# CORE: two ways to write n characters.
def ordinary(context, n, rng, model=None):
    out = ""
    for _ in range(n):
        p = next_probs(model or target, context + out)
        out += chars[rng.choice(len(p), p=p)]
    return out

# %% [markdown]
# `ordinary` draws one character at a time from a model.
# With no model given, it is the target.

# %%
# CORE: the same with guessing.
def speculative(context, n, rng, k=3):
    out = ""
    while len(out) < n:
        out += speculative_round(context + out, k, rng)
    return out[:n]

# %% [markdown]
# `speculative` repeats passes until it has `n` characters. It cuts the rest off.

# %%
# CORE: how far apart are two samples? 0 = same shares, 1 = nothing in common.
def distance(a, b):
    ca, cb = Counter(a), Counter(b)
    return 0.5 * sum(abs(ca[key] / len(a) - cb[key] / len(b))
                     for key in set(ca) | set(cb))

# %% [markdown]
# It adds up how much the shares differ, and halves the sum.
# This is the **total variation distance**.
#
# **Guess first:** will guessing be as close to the target as the target is to itself?

# %%
# CORE: four samples of 12,000 endings each.
N, start = 12000, "the engineer "
rng = np.random.default_rng(3)
s_target = [ordinary(start, 3, rng) for _ in range(N)]
s_again = [ordinary(start, 3, rng) for _ in range(N)]
s_spec = [speculative(start, 3, rng) for _ in range(N)]
s_draft = [ordinary(start, 3, rng, draft) for _ in range(N)]
print("most common, target     :", Counter(s_target).most_common(4))
print("most common, speculative:", Counter(s_spec).most_common(4))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_top([("target", s_target, GREEN, ""), ("target again", s_again, GREEN, ".."),
          ("speculative", s_spec, GREEN, "//"), ("draft alone", s_draft, VIOLET, "")])

# %%
# CORE: the distances.
print(f"distance target / target again: {distance(s_target, s_again):.3f}"
      "   (noise floor)")
print(f"distance target / speculative : {distance(s_target, s_spec):.3f}")
print(f"distance target / draft alone : {distance(s_target, s_draft):.3f}")

# %% [markdown]
# Speculative output is about as far from the target as a second target run.
# The draft alone is very far away. It is a poor model, and that did not matter.
# A poor draft costs time, never correctness.
#
# ## 7. When does guessing pay?
#
# **Why now:** the text is the same. How much time do we win?
#
# Say each guess is accepted with chance `a`, and the chances are independent.
# One target pass then gives this many tokens on average:
#
# $$1 + a + a^2 + \dots + a^k$$
#
# The draft costs time too. Say one draft token costs a share `c` of a target pass.
# A pass with `k` guesses costs `1 + k·c` passes. So the speed is the tokens
# divided by that cost.

# %%
# CORE: tokens per pass, and speed against plain decoding.
def tokens_per_pass(a, k):
    return sum(a ** i for i in range(k + 1))

def speed(a, c, k):
    return tokens_per_pass(a, k) / (1 + k * c)

for k in range(1, 8):
    t = tokens_per_pass(0.8, k)
    print(f"k = {k}: tokens {t:.2f}   speed {speed(0.8, 0.1, k):.2f}")

# %% [markdown]
# At `a = 0.8` and `c = 0.1` the tokens keep rising. The speed flattens after about 5.
#
# **Guess first:** acceptance falls to 0.5. Which length `k` is best now?

# %%
# CORE: the best length for three settings (k = 0 means no guessing).
ks = list(range(0, 9))
settings = [("a = 0.8, c = 0.1", 0.8, 0.1), ("a = 0.5, c = 0.1", 0.5, 0.1),
            ("a = 0.3, c = 0.4", 0.3, 0.4)]
for name, a, c in settings:
    values = [speed(a, c, k) for k in ks]
    print(f"{name}: best k = {int(np.argmax(values))}, speed {max(values):.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_gain(ks, [(n, [speed(a, c, k) for k in ks], m)
               for (n, a, c), m in zip(settings, ["o", "s", "^"])])

# %% [markdown]
# At `a = 0.5` the best length is 2. Long guesses are mostly thrown away.
# At `a = 0.3` with a costly draft, the best is to guess nothing.
#
# **Your turn:** add a fourth setting, `a = 0.9` and `c = 0.1`, to `settings`.
# Run that cell again. Is its best `k` larger or smaller than for `a = 0.8`?
#
# Now measure `a` with our two models, and count the tokens.

# %%
# CORE: the acceptance chance is the overlap of p and q, averaged over 60 texts.
rng = np.random.default_rng(4)
contexts = [text[i:i + 24] for i in rng.integers(0, len(text) - 30, 60)]
overlap = np.mean([np.minimum(next_probs(target, c), next_probs(draft, c)).sum()
                   for c in contexts])
print(f"average acceptance probability a = {overlap:.2f}")

# %%
# CORE: count the characters per pass for k = 1, 2, 4 and 6.
ks_measured, measured_tokens, formula = [1, 2, 4, 6], [], []
print(" k   measured tokens per target pass   formula")
for k in ks_measured:
    got = np.mean([len(speculative_round(c, k, rng)) for c in contexts
                   for _ in range(4)])
    measured_tokens.append(got); formula.append(tokens_per_pass(overlap, k))
    print(f"{k:2d}   {got:31.2f}   {formula[-1]:7.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_measured(ks_measured, measured_tokens, formula)

# %% [markdown]
# The formula assumes independent chances. Real text comes in runs.
# Inside a word the draft is often right. At the start of a word it must guess.
# So the two columns agree only roughly. Longer guesses bring less and less.
#
# Guessing also needs idle capacity. A server with full batches has nothing idle.

# %% [markdown]
# ## 8. Tiles and pages
#
# **Why now:** the last two methods are about memory.
# One is for a single computation. One is for all users together.
#
# ### FlashAttention: never write the big table
#
# Attention scores form a table of `T × T` numbers. For 8,192 tokens that is 67 million
# for each head. **FlashAttention** never stores the table. It works on small tiles.
#
# One query, four keys. Each key has a score and a value.

# %%
# CORE: the four scores and values.
scores = np.array([2., 1., 0., 3.])
values = np.array([1., 2., 3., 4.])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_score_tiles(scores, values)

# %% [markdown]
# The output is the mix of the values: `Σ eˢ · v / Σ eˢ`.
#
# **Guess first:** by tiles, do we get the same output, or something close?

# %%
# CORE: the full way, then tile by tile with two running sums.
e = np.exp(scores)
print("full:  exp =", e, "\n       sum", f"{e.sum():.3f}",
      " mix", f"{(e * values).sum():.3f}",
      " output", f"{(e * values).sum() / e.sum():.3f}")

# %% [markdown]
# Now the same numbers in two tiles. Only two running sums are kept.

# %%
# CORE: tile by tile.
total, mix = 0.0, 0.0
for i in (0, 2):
    total += np.exp(scores[i:i + 2]).sum()
    mix += (np.exp(scores[i:i + 2]) * values[i:i + 2]).sum()
    print(f"after tile {i // 2 + 1}: sum {total:.3f}  mix {mix:.3f}")
print(f"output {mix / total:.3f}")

# %% [markdown]
# The same output, 3.083. Only two running sums and one tile were held.
#
# The real method also keeps the largest score so far. Without it, `exp` of a large
# score can overflow. The code below does both.

# %%
# CORE: attention with the whole table at once.
def attention_full(q, k, v):
    scores = q @ k.T / math.sqrt(k.shape[-1])
    return torch.softmax(scores, -1) @ v, scores.numel()

# %% [markdown]
# It builds all scores, then applies softmax. It also reports how many scores it held.

# %%
# CORE: the same result, tile by tile.
def attention_tiled(q, k, v, tile=32):
    out, biggest = [], 0
    for q_block in q.split(tile):
        top = torch.full((len(q_block), 1), -float("inf"))   # largest score so far
        total = torch.zeros(len(q_block), 1)                 # sum of exp(score - top)
        mix = torch.zeros(len(q_block), v.shape[1])          # the same, times value
        for k_block, v_block in zip(k.split(tile), v.split(tile)):
            s = q_block @ k_block.T / math.sqrt(k.shape[-1])  # one tile of scores
            biggest = max(biggest, s.numel())
            new_top = torch.maximum(top, s.max(1, keepdim=True).values)
            shrink, e = torch.exp(top - new_top), torch.exp(s - new_top)
            total = total * shrink + e.sum(1, keepdim=True)
            mix, top = mix * shrink + e @ v_block, new_top
        out.append(mix / total)
    return torch.cat(out), biggest

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `q.split(tile)` | takes the queries a few at a time |
# | `top`, `total`, `mix` | the largest score and the two running sums |
# | `s = q_block @ k_block.T` | only one tile of scores exists |
# | `shrink` | rescales the old sums when a larger score appears |
# | `mix / total` | the final division, once per query |

# %%
# CORE: 512 queries and keys, both ways.
q, k, v = torch.randn(3, 512, 64).unbind(0)
z_full, held_full = attention_full(q, k, v)
z_tile, held_tile = attention_tiled(q, k, v)
print("same result:", torch.allclose(z_full, z_tile, atol=1e-5))
print("scores held at once: full", held_full, "  tiled", held_tile)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_table(512, 32)

# %% [markdown]
# The number of multiplications is the same, so attention is still quadratic in length.
# Only the memory changes: a small tile fits in the fast memory near the processor.
# The real implementation is written at a much lower level. That is why it is faster
# than ours.
#
# ### Pages of cache memory
#
# When a request starts, nobody knows how long its answer will be.
# Reserving memory for the longest answer wastes most of it.
# For example, 2,048 cells reserved and 150 used is about 7%.
#
# **Paged attention** hands out small blocks of cells when they are needed.
# A table notes which block belongs to which request, like pages in an operating system.
# Here are the first 12 requests of the lesson page. The longest answer allowed is 16.

# %%
# CORE: 12 answer lengths, reserved in full or in pages of 4.
answers = [11, 4, 6, 4, 7, 8, 8, 5, 5, 7, 13, 5]
pages = sum(math.ceil(n / 4) * 4 for n in answers)
print("used:", sum(answers), "  reserved:", 16 * len(answers), "  in pages:", pages)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_reserve(answers)

# %% [markdown]
# Reserved: 192 cells for 83 tokens. In pages: 100 cells.
# With pages, the only waste is the empty end of each last page.
#
# Now a larger case: how many requests fit into 32,768 cells?

# %%
# CORE: count the requests that fit, and the share that holds real tokens.
def how_many_fit(lengths, memory_tokens, max_len=None, page=None):
    used, fitted = 0, 0
    for n in lengths:
        need = max_len if page is None else math.ceil(n / page) * page
        if used + need > memory_tokens:
            break
        used += need; fitted += 1
    return fitted, sum(lengths[:fitted]) / memory_tokens

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `need = max_len ...` | without pages, every request holds the maximum |
# | `math.ceil(n / page) * page` | with pages, round up to whole pages |
# | `break` | stop when the next request does not fit |
# | `sum(...) / memory_tokens` | share of the memory with real tokens |
#
# **Guess first:** reserving 1,024 cells each, or pages of 16. How big is the difference?

# %%
# CORE: 400 requests of 20 to 500 tokens, three ways.
rng = np.random.default_rng(7)
request_tokens = rng.integers(20, 500, 400).tolist()
rows = []
for label, kw in [("reserve 1,024 each", dict(max_len=1024)),
                  ("pages of 128", dict(page=128)), ("pages of 16", dict(page=16))]:
    fitted, useful = how_many_fit(request_tokens, 32768, **kw)
    rows.append((label, fitted, useful))
    print(f"{label:>18}: {fitted:3d} requests at once, {useful:.0%} real tokens")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_fit(rows, 32768)

# %% [markdown]
# Small pages let many more requests fit: 117 instead of 32.
# Pages also allow requests with the same first text to **share** those pages.
# Week 36 comes back to that.
#
# **Your turn:** add `("pages of 64", dict(page=64))` to the list.
# Does it fit more or fewer requests than pages of 128?

# %% [markdown]
# ## Recap
#
# | Idea | What it saves | What it costs |
# |---|---|---|
# | KV cache | repeated work on earlier tokens | memory for each token |
# | batching | wasted passes for one person | padding, and waits for new prefills |
# | speculative decoding | passes of the large model | a draft model |
# | tiles (FlashAttention) | memory for the score table | nothing in the result |
# | paged attention | unused reserved memory | a table of pages |
#
# The text stays the same in every case. Only time and memory change.
#
# ## On your own machine
#
# A real inference server does all of this for you. You start it with a model and
# a few limits, then you measure. The pattern, with invented names:
#
# ```python
# server = InferenceServer("some-model", max_batch=64, cache_memory_fraction=0.85,
#                          draft_model="some-small-model")
#
# start = time.perf_counter()
# first, count = None, 0
# for token in server.stream("Explain what a KV cache is.", max_tokens=200):
#     if first is None:
#         first = time.perf_counter()
#     count += 1
# end = time.perf_counter()
# print("time to first token:", first - start)
# print("tokens per second  :", (count - 1) / (end - first))
# ```
#
# Run it with many requests at once. Report the 50th and 95th percentiles.
#
# Next: the practice notebook. There you write the cache, the accept rule and
# the scheduler yourself.
