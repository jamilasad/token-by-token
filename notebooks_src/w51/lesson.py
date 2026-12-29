# %% [markdown]
# # Week 51 · Capstone III: evaluate, write and present
#
# Your system runs. This week you find out how good it is, and you tell others.
#
# The thread of the week: **say exactly what your numbers show.**
#
# **The route**
#
# 1. **Before you look at the result.** A protocol, and an interval over seeds.
# 2. **Is the difference real?** Compare in pairs.
# 3. **Read the failures.** Sort them into groups.
# 4. **One page that a stranger understands.** The report and the abstract.
# 5. **A figure with one message.** Repair a chart.
# 6. **Five minutes.** Plan a talk.
# 7. **A stranger can run it.** README and secrets.
#
# Stop 1 is **measure** (sections 1 and 2). Stop 2 is **understand** (section 3). Stop 3 is **tell** (sections 4 to 7).
#
# Each section ends with **Now yours**, the same step for your own project. Those cells run without typing. They hold example values: replace these.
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
# | Green | your method, supported, fits |
# | Blue | the baseline |
# | Amber | uncertainty, the interval, the item in focus |
# | Rose | wrong, not supported, private |
# | Violet | the demo and records |
#
# Nothing is trained here, so everything runs on a laptop CPU in seconds.

# %%
# CORE: load the libraries.
import itertools
import math
import re
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)   # print short, readable numbers

# %% [markdown]
# These lines load the tools. The last line makes NumPy print short numbers.
#
# ## Drawing tools (you can skip reading this cell)
#
# This cell holds most of the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
GREEN, BLUE, AMBER = "#17694A", "#2747D4", "#B7791F"
ROSE, VIOLET, GRAY = "#B3261E", "#6B46C1", "#8A92A6"
LIGHT = "#D9DCE5"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11.5, "legend.frameon": False})


def draw_records(records):
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for row, (name, values) in enumerate(records.items()):
        color = GREEN if name == "rotary" else BLUE if name == "learned table" else GRAY
        ax.plot(values, row + np.linspace(-0.18, 0.18, len(values)), "o",
                color=color, ms=6, alpha=0.75)
    ax.set_yticks(range(len(records))); ax.set_yticklabels(list(records))
    ax.invert_yaxis(); ax.set_xlim(0, 1.05)
    ax.set_xlabel("accuracy at length 32, one dot per seed")
    ax.set_title("Six variants, eight seeds each", loc="left")
    plt.tight_layout(); plt.show()


def draw_seeds(values, counts):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for row, n in enumerate(counts):
        m, h = mean_interval(values[:n])
        ax.plot([m - h, min(m + h, 1.0)], [row, row], color=AMBER, lw=4)
        ax.plot(m, row, "o", color=GREEN, ms=8)
        ax.text(1.02, row, f"± {h:.3f}", va="center", color=AMBER)
    ax.axvline(1.0, color=ROSE, ls="--", lw=1.2)
    ax.set_yticks(range(len(counts)))
    ax.set_yticklabels([f"{n} seeds" for n in counts])
    ax.invert_yaxis(); ax.set_xlim(0.8, 1.08)
    ax.set_xlabel("rotary, accuracy (the interval is cut at 1.0)")
    ax.set_title("More seeds do not always give a narrower interval", loc="left")
    plt.tight_layout(); plt.show()


def draw_pairs(a, b, title):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for x, y in zip(b, a):
        ax.plot([0, 1], [x, y], color=GRAY, lw=1.2, zorder=1)
    ax.scatter(np.zeros(len(b)), b, color=BLUE, s=50, zorder=2)
    ax.scatter(np.ones(len(a)), a, color=GREEN, s=50, zorder=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["B, the baseline", "A"])
    ax.set_xlim(-0.3, 1.3); ax.set_ylabel("score (higher is better)")
    ax.set_title(title, loc="left")
    plt.tight_layout(); plt.show()


def draw_flips(diff):
    flips = np.array(list(itertools.product([1, -1], repeat=len(diff))))
    means = flips @ diff / len(diff)
    seen = abs(diff.mean())
    step = seen / 22                        # the two end bins fall on the green lines
    bins = np.round(means / step).astype(int)
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for b in np.unique(bins):
        count = int((bins == b).sum())
        far = abs(b) >= 22
        ax.plot(np.full(count, b * step), np.arange(count) + 1, "o", ms=4,
                color=AMBER if far else GRAY)
    top = max(np.bincount(bins - bins.min()))
    ax.axvline(diff.mean(), color=GREEN, lw=1.5, ls="--")
    ax.axvline(-diff.mean(), color=GREEN, lw=1.5, ls="--")
    for x, side in [(diff.mean(), "right"), (-diff.mean(), "left")]:
        ax.text(x + (-0.015 if side == "right" else 0.015), top * 0.75,
                f"as far as\nwe saw\n({x:+.3f})", ha=side, color=GREEN)
    ax.set_xlim(-0.52, 0.52); ax.set_ylim(0, top * 1.1)
    ax.set_xlabel("mean difference after flipping signs")
    ax.set_ylabel("sign patterns")
    ax.set_title("All sign patterns: only the two at the ends reach the green lines",
                 loc="left")
    plt.tight_layout(); plt.show()


def draw_cases(old_ok, new_ok):
    groups = [("both right", old_ok & new_ok, LIGHT),
              ("only the new is right", ~old_ok & new_ok, GREEN),
              ("only the old is right", old_ok & ~new_ok, BLUE),
              ("neither is right", ~old_ok & ~new_ok, ROSE)]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for name, mask, color in groups:
        i = np.flatnonzero(mask)
        ax.scatter(i % 15, i // 15, marker="s", s=330, color=color,
                   label=f"{name}: {len(i)}")
    ax.set_xlim(-0.7, 14.7); ax.set_ylim(7.7, -0.7); ax.axis("off")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=0.6)
    ax.set_title("The same 120 questions, one square each", loc="left")
    plt.tight_layout(); plt.show()


def draw_latency(ms):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(ms, bins=24, color=LIGHT, edgecolor="white")
    top = ax.get_ylim()[1] * 1.3
    ax.set_ylim(0, top)
    for value, name, level, side, shift in [
            (np.percentile(ms, 50), "p50", 0.93, "right", -10),
            (ms.mean(), "mean", 0.81, "left", 10),
            (np.percentile(ms, 95), "p95", 0.93, "left", 10)]:
        color = AMBER if name == "p95" else GRAY
        ax.axvline(value, color=color, lw=2, ymax=level + 0.02)
        ax.text(value + shift, top * level, f"{name} {value:.0f} ms", ha=side,
                va="center")
    ax.set_xlabel("time for one request, in milliseconds")
    ax.set_ylabel("requests")
    ax.set_title("A few requests take far longer than the typical one", loc="left")
    plt.tight_layout(); plt.show()


def draw_failures(failures):
    counts = Counter(c for _, c in failures)
    names = [n for n, _ in counts.most_common()]
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    for row, name in enumerate(names):
        for k in range(counts[name]):
            ax.add_patch(plt.Rectangle((k + 0.05, row - 0.35), 0.9, 0.7, color=ROSE))
        ax.text(counts[name] + 0.2, row, str(counts[name]), va="center")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlim(0, 6.2); ax.set_ylim(len(names) - 0.4, -0.6); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Twelve failures, one square each", loc="left")
    plt.tight_layout(); plt.show()


RUN_NAMES = ["kw_v2", "exp_17", "exp_12", "exp_15b"]


def draw_chart(cut, errors, names, title):
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    keys = list(TICKETS)
    means = [mean_interval(TICKETS[k])[0] for k in keys]
    halves = [mean_interval(TICKETS[k])[1] for k in keys]
    colors = [BLUE, GREEN, GRAY, GRAY] if names else [ROSE, AMBER, VIOLET, GRAY]
    ax.bar(range(4), means, color=colors, width=0.6,
           yerr=halves if errors else None, capsize=6)
    for i, (m, h) in enumerate(zip(means, halves)):
        low, high = (0.68, 0.78) if cut else (0, 1)
        ax.text(i, m + (h if errors else 0) + 0.02 * (high - low), f"{m:.3f}",
                ha="center")
    ax.set_ylim((0.68, 0.78) if cut else (0, 1))
    ax.set_xticks(range(4)); ax.set_xticklabels(keys if names else RUN_NAMES)
    if names:
        ax.set_ylabel("macro F1 on held-out tickets")
        ax.axhline(0.24, color=ROSE, ls=":", lw=1.8)
        ax.text(3.45, 0.265, "floor 0.24", color=ROSE, ha="right", va="bottom",
                bbox=dict(fc="white", ec="none", pad=1))
    ax.set_title(title, loc="left")
    plt.tight_layout(); plt.show()


def draw_talk(parts):
    colors = [BLUE, AMBER, GREEN, VIOLET, ROSE]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    start = 0
    for (name, seconds), color in zip(parts, colors):
        ax.barh(0, seconds, left=start, color=color, edgecolor="white", height=0.5)
        ax.text(start + seconds / 2, 0, f"{seconds} s", ha="center", va="center",
                color="white")
        ax.text(start + seconds / 2, 0.45, name, ha="center", va="bottom")
        start += seconds
    ax.axvline(150, color="black", ls="--", lw=1.2, ymin=0.3, ymax=0.66)
    ax.text(150, -0.45, "half of 5 minutes", ha="center", va="top")
    ax.axvline(300, color=ROSE, lw=2, ymin=0.3, ymax=0.66)
    ax.text(300, -0.45, "5:00", ha="center", va="top", color=ROSE)
    ax.set_xlim(0, max(start, 300) + 15); ax.set_ylim(-0.9, 0.95); ax.axis("off")
    ax.set_title("The talk on one line", loc="left")
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Before you look at the result
#
# Your system runs, and one run says 1.000. Is that the result? First write down what you will do, so you cannot fool yourself.
#
# 1. **Freeze** the code and the settings.
# 2. Use the test set **once**.
# 3. Run **several seeds**, the same seeds for every variant.
# 4. Report **mean, interval, number of seeds** and the worst run.
# 5. Run the **ablations**: change one part at a time.
# 6. **Read the failures.**
#
# ### The records
#
# These are real records from the Positions project of weeks 49 and 50. There are six variants of the one-layer attention model, with eight seeds each. Each number is the accuracy on frozen test sequences of length 32, after training on length 16.

# %%
# CORE: the records of the final evaluation, one list per variant.
records = {
    "no positions":            [0.245, 0.242, 0.241, 0.240, 0.244, 0.244, 0.242, 0.241],
    "learned table":           [0.526, 0.513, 0.516, 0.513, 0.513, 0.520, 0.518, 0.533],
    "rotary":                  [0.993, 1.000, 0.905, 0.999, 1.000, 0.851, 1.000, 1.000],
    "rotary, no residual":     [0.989, 1.000, 0.946, 1.000, 1.000, 0.926, 1.000, 1.000],
    "rotary on half the dims": [1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000],
    "rotary + learned table":  [0.537, 0.569, 0.556, 0.552, 0.555, 0.551, 0.528, 0.535],
}
BASELINE, CHANCE = "learned table", 1 / 12     # the baseline, and pure guessing

# %% [markdown]
# Each line is one variant with its eight scores. Look at them before you average anything.

# %%
# PICTURE: every seed of every variant.
draw_records(records)

# %% [markdown]
# Two of the eight rotary runs are lower than the rest. A mean will hide that, so the report has to mention it.
#
# **Your turn.** Three rotary runs give 0.993, 1.000 and 0.905. Which number do you report?

# %%
# CORE: the first three rotary seeds: mean, best and worst.
first = records["rotary"][:3]
print(f"mean {np.mean(first):.3f}   best {max(first):.3f}   worst {min(first):.3f}")

# %% [markdown]
# Report the mean, about 0.97, with its interval and the worst run. Do not report the best run, because the next run may be the worst.
#
# ### Mean and interval
#
# You met mean and spread in week 5, and intervals in week 27. With $n$ seeds, mean $\bar x$ and standard deviation $s$ (dividing by $n-1$), the 95% interval is
#
# $$\bar x \pm t_{n-1} \cdot \frac{s}{\sqrt{n}}$$
#
# Read it as: mean, plus or minus $t$ times spread, divided by the square root of $n$. The factor $t$ is 4.30 for 3 seeds, 2.78 for 5 and 2.36 for 8. It is larger than 1.96, because with few seeds the spread itself is uncertain.

# %%
# CORE: the factor t, and the mean with its interval.
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
       7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}

def mean_interval(values):
    v = np.asarray(values, dtype=float)
    return v.mean(), T95[len(v)] * v.std(ddof=1) / math.sqrt(len(v))

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `T95 = {...}` | the factor $t$ for each number of seeds |
# | `v = np.asarray(...)` | turn the list into an array of numbers |
# | `v.mean()` | the mean |
# | `v.std(ddof=1)` | the spread, dividing by $n-1$ |
# | `/ math.sqrt(len(v))` | divide by the square root of the number of seeds |
#
# **Before you run it:** you go from 3 rotary seeds to 5. Does the interval get wider, much narrower or zero?

# %%
# CORE: rotary with the first 3, 5 and all 8 seeds.
for n in (3, 5, 8):
    m, h = mean_interval(records["rotary"][:n])
    print(f"{n} seeds: {m:.3f} ± {h:.3f}   (from {m - h:.3f} to {m + h:.3f})")

# %% [markdown]
# It gets much narrower: from ± 0.132 to ± 0.052. Every upper end is larger than 1, which no accuracy can reach. The formula does not know that limit, and it is still a fair warning.
#
# **Your turn.** What is the smallest number of seeds, from 3 up, with a half width under 0.06?

# %%
# CORE: the half width for every number of seeds from 2 to 8.
for n in range(2, 9):
    m, h = mean_interval(records["rotary"][:n])
    print(f"{n} seeds: ± {h:.3f}")

# %%
# PICTURE: the same intervals.
draw_seeds(records["rotary"], range(2, 9))

# %% [markdown]
# The answer is 5 seeds. More seeds are not always narrower: the sixth run, seed 5, scored only 0.851.
#
# Look at 2 seeds too: ± 0.044. The first two runs happened to agree. Two seeds can look sure by luck.
#
# ### The table

# %%
# CORE: the results table as text, one row per variant.
def results_table(records, names):
    lines = ["| Variant | Seeds | Mean | 95% interval | Lowest seed |",
             "|---|---|---|---|---|"]
    for name in names:
        m, h = mean_interval(records[name])
        lines.append(f"| {name} | {len(records[name])} | {m:.3f} | ± {h:.3f} "
                     f"| {min(records[name]):.3f} |")
    return "\n".join(lines)

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `lines = [...]` | the two header rows of a Markdown table |
# | `for name in names` | one row for each variant we ask for |
# | `mean_interval(...)` | its mean and half width |
# | `min(records[name])` | its worst seed |
# | `"\n".join(lines)` | put the rows on separate lines |

# %%
# CORE: the table for four variants.
main = ["no positions", "learned table", "rotary"]
print(results_table(records, main + ["rotary + learned table"]))

# %% [markdown]
# Each row gives mean, interval, number of seeds and worst run. The other two variants come in section 2.
#
# **Keep this:** mean, interval, number of seeds, worst run. All four, always.
#
# **Check yourself.** You see the test result and then change the learning rate. What now?
#
# 1. Nothing, it is only a small change.
# 2. Report the better of the two.
# 3. Say in the report that you changed it after seeing the test result.
# 4. Delete the first result.
#
# Answer: 3. The reader must know that the test set helped you choose.
#
# **Now yours.** Replace these scores with the seeds of your method.

# %%
# CORE: your interval (replace these).
my_scores = [0.81, 0.79, 0.83, 0.80, 0.78]
m, h = mean_interval(my_scores)
print(f"{m:.3f} ± {h:.3f}   seeds {len(my_scores)}   worst {min(my_scores):.3f}")

# %% [markdown]
# ## 2. Is the difference real?
#
# You now have a mean and an interval for each method. Is one really better than the other?
#
# ### Two ticket classifiers
#
# Here are two classifiers that sort support tickets, A and B. The data are **synthetic**, made with the generator of the practice notebook with a smaller gain. Both ran on the same eight training splits, so entry 1 of A and entry 1 of B belong together.

# %%
# CORE: the eight scores of each classifier, split by split.
a = np.array([0.731, 0.734, 0.704, 0.708, 0.721, 0.711, 0.719, 0.753])
b = np.array([0.702, 0.713, 0.693, 0.684, 0.690, 0.689, 0.704, 0.738])

# %%
# PICTURE: one line joins the two scores of one split.
draw_pairs(a, b, "On every split, A scores higher than B")

# %% [markdown]
# All eight lines go up. Now subtract first: one difference per split.

# %%
# CORE: subtract split by split, then take the interval.
d = a - b
m, h = mean_interval(d)
print("differences:", d)
print(f"difference {m:.3f} ± {h:.3f}   shown: {bool(m - h > 0)}")

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `d = a - b` | eight differences, one for each split |
# | `mean_interval(d)` | mean and half width of the differences |
# | `m - h > 0` | the lower end of the interval is above zero, so the gain is shown |
#
# ### The same numbers, with a mistake
#
# Somebody takes two separate intervals and asks whether they overlap. **Before you run it:** will they say that A is better?

# %%
# CORE: MISTAKE: two separate intervals instead of one for the difference.
ma, ha = mean_interval(a)
mb, hb = mean_interval(b)
print(f"A {ma:.3f} ± {ha:.3f}   from {ma - ha:.3f} to {ma + ha:.3f}")
print(f"B {mb:.3f} ± {hb:.3f}   from {mb - hb:.3f} to {mb + hb:.3f}")
print("shown:", bool(ma - ha > mb + hb))

# %% [markdown]
# No. The two intervals overlap, so this rule says "not shown". Yet A is better in all eight splits.
#
# A hard split pulls both scores down. This luck widens both intervals and cancels in the difference. **The fix:** subtract first.
#
# What if we lose track of which split is which? Here A is listed in reverse order.

# %%
# CORE: the same scores, but the pairs are broken.
m2, h2 = mean_interval(a[::-1] - b)
print(f"difference {m2:.3f} ± {h2:.3f}")
print(f"the interval is {h2 / h:.1f} times as wide as the paired one")

# %% [markdown]
# The mean is the same. The interval is wider, because a hard split no longer cancels.
#
# **Now yours.** Replace these with the paired scores of your method and your baseline.

# %%
# CORE: your paired comparison (replace these).
my_method = np.array([0.81, 0.79, 0.83, 0.80, 0.78])
my_baseline = np.array([0.76, 0.75, 0.79, 0.74, 0.76])
my_m, my_h = mean_interval(my_method - my_baseline)
print(f"difference {my_m:.3f} ± {my_h:.3f}   shown: {bool(my_m - my_h > 0)}")

# %% [markdown]
# ### The ablation table
#
# An **ablation** removes one part, or adds one, and asks what it was worth (research week 41). Each row differs from the full rotary model in one thing. To judge a row we need one more tool, the sign-flip test.
#
# ### Could it be luck?
#
# Take rotary minus the learned table, seed by seed. If the two methods were equal, each difference could as well have the other sign. So we flip signs and see how often the mean is still as large.

# %%
# CORE: the eight differences, and the mean if one sign flips.
diff = np.array(records["rotary"]) - np.array(records[BASELINE])
print("differences:", diff)
flipped = diff.copy()
flipped[0] = -flipped[0]
print(f"mean {diff.mean():.3f}   with the first sign flipped {flipped.mean():.3f}")

# %% [markdown]
# One flipped sign already lowers the mean. Now we try **all** patterns: two choices for each of 8 differences gives 256. The share that reaches our mean is called the **p-value**.
#
# It answers one question: if the two methods were equal, how often would luck alone give a mean at least this large? If the p-value is under 0.05, the usual limit, people call the difference **significant**.

# %%
# CORE: the exact sign-flip test.
def sign_flip_test(a, b):
    d = np.asarray(a) - np.asarray(b)
    observed = abs(d.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs(flips @ d / len(d)) >= observed - 1e-12).mean())

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `d = ...` | the paired differences |
# | `observed` | the size of the mean that we saw |
# | `flips` | one row for each pattern of plus and minus signs |
# | `np.abs(flips @ d / len(d))` | the size of the mean for every pattern |
# | `.mean()` of `>= observed` | the share of patterns that reach it (`1e-12` absorbs rounding) |

# %%
# PICTURE: the mean for every one of the 256 patterns.
draw_flips(diff)

# %%
# CORE: the difference with its interval, and the p-value.
mean, half = mean_interval(diff)
print(f"mean difference and interval: {mean:.3f} ± {half:.3f}")
p = sign_flip_test(records["rotary"], records[BASELINE])
print(f"p-value with 8 seeds: {p:.4f}   ({round(p * 256)} of 256 patterns)")

# %% [markdown]
# Only 2 patterns reach 0.450: all plus and all minus. So p is 2 of 256, about 0.008.
#
# **Before you run it:** with 5 seeds, how small can p get at best: 0.008, 0.05 or 0.0625?

# %%
# CORE: the smallest possible p depends only on the number of seeds.
for n in (3, 4, 5, 6, 7, 8):
    print(f"{n} seeds: smallest possible p = {2 / 2 ** n:.4f}")

# %% [markdown]
# With 5 seeds it is 2 of 32, or 0.0625. So with 5 seeds this test can never get under 0.05, however large the effect is. Six seeds are the first that can.
#
# Decide the number of seeds before you run. Report the size of the difference first, and the p-value after it.
#
# ### The ablation table

# %%
# CORE: each variant against the full model, pair by pair.
def ablation_table(records, full, variants):
    m0, _ = mean_interval(records[full])
    lines = [f"| Variant | Mean | Change from {full} | p |", "|---|---|---|---|",
             f"| {full} (full) | {m0:.3f} | | |"]
    for v in variants:
        m, h = mean_interval(np.array(records[v]) - np.array(records[full]))
        p = sign_flip_test(records[v], records[full])
        lines.append(f"| {v} | {np.mean(records[v]):.3f} "
                     f"| {m:+.3f} ± {h:.3f} | {p:.3f} |")
    return "\n".join(lines)

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `m0` | the mean of the full model |
# | `for v in variants` | one row for each changed model |
# | `m, h = ...` | mean and interval of the paired change |
# | `p = ...` | the sign-flip test for that change |

# %%
# CORE: print the ablation table.
print(ablation_table(records, "rotary", ["rotary, no residual",
                     "rotary on half the dims", "rotary + learned table"]))

# %% [markdown]
# - **Adding a learned table does harm.** The change is −0.421 ± 0.052, far from zero. A likely reason is the untrained rows of the table at new positions, but this table does not prove it.
# - **No residual connection:** +0.014 ± 0.024. The interval contains zero, so an effect is **not shown**.
# - **Rotary on half the dimensions:** 1.000 in all eight seeds. The change is +0.032 ± 0.048, so it is **not shown** either.
#
# We do not know why half of the dimensions work so well. That goes on the list "Later".
#
# ### If you built a product
#
# A product such as Handbook is tested on questions, not on seeds. For each question and system you note: right or wrong.
#
# The numbers here are **synthetic**. There are 120 questions, and both systems answer the same ones.

# %%
# CORE: make 120 synthetic questions, with the old and the new system.
rng = np.random.default_rng(51)                    # fixed seed: same numbers every time
N = 120
difficulty = rng.uniform(0, 1, N)
old_ok = rng.random(N) < 0.95 - 0.55 * difficulty  # True where the old one is right
new_ok = rng.random(N) < 0.99 - 0.35 * difficulty

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `rng = ...` | a random number generator with a fixed seed |
# | `difficulty` | one number from 0 to 1 for each question |
# | `old_ok` | True or False: harder questions are right less often |
# | `new_ok` | the same for the new system, which is less hurt by difficulty |

# %%
# PICTURE: one square per question.
draw_cases(old_ok, new_ok)

# %% [markdown]
# **Your turn.** The old system is right on 0.725 of the questions, the new one on 0.808. How many more right answers is that, and can the new system still be worse for somebody?

# %%
# CORE: count the four groups.
both, only_old = int((old_ok & new_ok).sum()), int((old_ok & ~new_ok).sum())
only_new, neither = int((~old_ok & new_ok).sum()), int((~old_ok & ~new_ok).sum())
print(f"old right {old_ok.mean():.3f}   new right {new_ok.mean():.3f}")
print(f"old {old_ok.sum()} right, new {new_ok.sum()} right")
print(f"both right {both}, only old {only_old}, only new {only_new}, neither {neither}")

# %% [markdown]
# There are 10 more right answers. But 16 questions got **worse**, and one of them may be somebody's daily question. A report with only the two shares hides them.
#
# For the interval we use the **bootstrap** (week 27). Draw 120 questions with repeats, many times, and see how the gain varies.

# %%
# CORE: 95% interval of the gain, from 10,000 redrawn sets of questions.
def paired_bootstrap(a, b, trials=10000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float)
    r = np.random.default_rng(seed)
    means = d[r.integers(0, len(d), size=(trials, len(d)))].mean(axis=1)
    return d.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975)

gain, low, high = paired_bootstrap(old_ok, new_ok)
print(f"gain {gain:+.3f}, 95% interval from {low:+.3f} to {high:+.3f}")

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `d = ...` | for each question: +1 better, −1 worse, 0 the same |
# | `r.integers(...)` | pick 120 question numbers, 10,000 times |
# | `.mean(axis=1)` | the gain of each redrawn set |
# | `np.quantile(...)` | cut off the lowest and highest 2.5% |
#
# The interval contains zero. With 120 questions we cannot rule out that the gain of 10 answers is luck. More questions would settle it.
#
# ### Slow requests and cost
#
# Report the median (**p50**) and the 95th **percentile** (**p95**). p95 is the time within which 95% of requests finish. The times and prices here are synthetic examples.

# %%
# CORE: synthetic time and tokens for each of the 120 requests.
latency_ms = rng.lognormal(mean=5.6, sigma=0.55, size=N)
tokens_in, tokens_out = rng.integers(300, 1400, N), rng.integers(20, 220, N)

# %%
# PICTURE: how long the requests take.
draw_latency(latency_ms)

# %%
# CORE: p50, p95 and the cost.
PRICE_IN, PRICE_OUT = 1.0, 4.0          # example prices in dollars per million tokens
cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6
print(f"latency  mean {latency_ms.mean():.0f} ms   "
      f"p50 {np.percentile(latency_ms, 50):.0f} ms   "
      f"p95 {np.percentile(latency_ms, 95):.0f} ms")
print(f"cost     {1000 * cost.mean():.2f} dollars per 1,000 requests")
per_right = cost.sum() / new_ok.sum() * 1000
print(f"cost     {per_right:.2f} dollars per 1,000 right answers")

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `cost = ...` | price of the input tokens plus price of the output tokens |
# | `np.percentile(..., 95)` | 95 of 100 requests are faster than this |
# | `cost.sum() / new_ok.sum()` | all the money, divided by the right answers only |
#
# The last printed number is the one to compare between systems. A cheap system that is often wrong is not cheap.
#
# **Keep this:** same seeds or same cases: compare the differences, one by one.
#
# **Check yourself.** You have 5 seeds and all five differences are positive. What is the smallest p this test can give?
#
# 1. 0.05
# 2. 0.03
# 3. 0.008
# 4. 0.0625
#
# Answer: 4. Only all plus and all minus are as extreme, so p is 2 of 32.
#
# **Now yours.** Mark each of your test cases as right (1) or wrong (0).

# %%
# CORE: your cases with the old and new system (replace these).
my_old = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0], bool)
my_new = np.array([1, 1, 1, 0, 1, 1, 0, 1, 1, 1], bool)
better, worse = (~my_old & my_new).sum(), (my_old & ~my_new).sum()
print("better:", int(better), "  worse:", int(worse))
my_gain, my_low, my_high = paired_bootstrap(my_old, my_new)
print(f"gain {my_gain:+.3f}, interval {my_low:+.3f} to {my_high:+.3f}")

# %% [markdown]
# ## 3. Read the failures
#
# You know how often your system fails. Why does it fail? Read 30 to 50 failures one by one, write a short note for each, and let groups form.
#
# Here are 12 failures of the Handbook tool, written for this notebook. Each has a question and a group.

# %%
# CORE: each failure is a pair: the question, and its group.
NOT_IN, NOT_FOUND = "not in the documents", "right passage not found"
CONTRA, WRONG_CALC = "answer contradicts passage", "wrong calculation"
failures = [
    ("How do I get a new badge?", NOT_IN), ("How long for a new baby?", NOT_FOUND),
    ("Can I expense a taxi?", NOT_IN), ("Someone took my computer", NOT_FOUND),
    ("Is overtime paid double?", CONTRA), ("When is payday in December?", NOT_FOUND),
    ("Hotel limit for two nights?", WRONG_CALC), ("Can my partner visit?", NOT_FOUND),
    ("Note for two sick days?", CONTRA), ("Who approves home days?", NOT_FOUND),
    ("Is there a gym?", NOT_IN), ("When to call in sick?", "expected answer was wrong"),
]

# %%
# PICTURE: the failures as squares, one row per group.
draw_failures(failures)

# %% [markdown]
# Now the report counts the groups and keeps one example of each. It also shows how much of all failures the groups cover, from the largest down.

# %%
# CORE: count the groups, largest first.
def error_report(failures):
    counts = Counter(c for _, c in failures)
    seen, lines = 0, []
    for category, n in counts.most_common():
        seen += n
        example = next(q for q, c in failures if c == category)
        lines.append(f"{category:28s}{n:3d}  covers {seen / len(failures):4.0%}"
                     f"   e.g. {example}")
    return "\n".join(lines)

print(error_report(failures))

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `Counter(...)` | count how often each group appears |
# | `counts.most_common()` | the groups, largest first |
# | `seen += n` | how many failures are covered so far |
# | `next(q for ...)` | the first question of this group, as an example |
#
# The two largest groups cover 67%. "Right passage not found" asks for better matching by meaning. "Not in the documents" is no search problem: the tool should say that it does not know.
#
# One case was a mistake in **our** expected answer. Look for those in your own failures.
#
# **Keep this:** the largest group tells you the next step.
#
# **Check yourself.** You have 50 failures and one day. What do you do first?
#
# - 24 are "passage not found".
# - 14 are "not in the documents".
# - 8 are "wrong calculation".
# - 4 are "expected answer wrong".
#
# 1. Improve the search.
# 2. Rewrite the prompt.
# 3. Add a calculator.
# 4. Take a larger model.
#
# Answer: 1. The search problem is the largest group, with 24 of 50.
#
# **Now yours.** Replace these with the groups of your own failures.

# %%
# CORE: your failures (replace these).
my_failures = [("question 1", "label is wrong"), ("question 2", "two topics in one"),
               ("question 3", "two topics in one"), ("question 4", "very short input")]
print(error_report(my_failures))

# %% [markdown]
# ## 4. One page that a stranger understands
#
# You know what is true. Now somebody else must understand it in a minute. Choose the form of your project.
#
# | Short paper (research) | Design review (product) |
# |---|---|
# | Abstract: problem, method, result, limit | Summary: the decision you ask for |
# | Question and why it matters | User, need and success threshold |
# | Method, enough to repeat it | Architecture, one diagram, rejected options |
# | Results: one table, one figure, intervals | Quality, p95 latency, cost, against the baseline |
# | Ablations and error analysis | Failure groups, and what the user sees |
# | Limitations | Risks: security, privacy, misuse |
# | What we would do next | Rollout, monitoring, how to switch it off |
#
# Write in this order: figure and table, results, method, limits, and the abstract **last**.
#
# ### The abstract
#
# An abstract has four parts: problem, method, result with a number, limit. Code puts the numbers in, so you never copy them by hand.

# %%
# CORE: build the four parts of the abstract from the records.
def abstract(records, new, base):
    m1, h1 = mean_interval(records[new])
    m0, h0 = mean_interval(records[base])
    d, hd = mean_interval(np.array(records[new]) - np.array(records[base]))
    low = sum(v < 0.91 for v in records[new])
    words = {2: "Two"}.get(low, str(low))
    return [
        "Models are often used on inputs longer than those they were trained on.",
        "We compare position schemes in a one-layer attention model on a recall task, "
        "training on length 16 and testing on length 32.",
        f"Over {len(records[new])} seeds, {new} positions reach {m1:.3f} ± {h1:.3f} "
        f"accuracy and a {base} reaches {m0:.3f} ± {h0:.3f}, "
        f"a difference of {d:.3f} ± {hd:.3f}.",
        f"{words} {new} runs stayed below 0.91. "
        "The task is synthetic and the model has one layer, so the result says "
        "nothing yet about large language models.",
    ]

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | the three `mean_interval` lines | the numbers: new method, baseline, difference |
# | `low = ...` | count the runs under 0.91 |
# | `words = ...` | write 2 as the word "Two" |
# | the four strings | problem, method, result, limit |

# %%
# CORE: print the parts, then the whole text.
parts = abstract(records, "rotary", BASELINE)
for label, part in zip(["PROBLEM", "METHOD", "RESULT", "LIMIT"], parts):
    print(f"{label:8s}{part}\n")
text = " ".join(parts)
print("words:", len(text.split()))

# %% [markdown]
# **Your turn.** Print the text without the limit. How does it sound?

# %%
# CORE: the same abstract without its limit.
print(" ".join(parts[:3]))

# %% [markdown]
# It sounds stronger, but a reader now believes more than you showed. Write limits in concrete words: one layer, a synthetic task, two weaker runs.
#
# **Keep this:** problem, method, result with a number, limit. Written last.
#
# **Check yourself.** Which sentence has the size of the evidence?
#
# 1. Rotary positions work on longer inputs.
# 2. In a one-layer model on one recall task, rotary kept 0.97 at twice the length.
# 3. Rotary positions are the best choice.
# 4. Our method solves long inputs.
#
# Answer: 2. It names the model, the task and the length that you tested.
#
# **Now yours.** Replace these four sentences.

# %%
# CORE: your abstract (replace these).
my_parts = ["Support tickets often go to the wrong team.",
            "We trained a small classifier and compared it with a keyword vote.",
            "Over 5 seeds it scored 0.80, and the keyword vote scored 0.76.",
            "The tickets are synthetic, so real customers may differ."]
print(" ".join(my_parts))
print("words:", len(" ".join(my_parts).split()))

# %% [markdown]
# ## 5. A figure with one message
#
# Most readers look at the figure first. Does it tell the truth?
#
# The example is the ticket classifier of the practice notebook, with four variants. The data are **synthetic**. These scores are a different run from classifiers A and B of section 2: the gain here is larger.
#
# **Your turn.** Two bars show 0.70 and 0.75, and the axis starts at 0.68. How tall are the bars, and how much taller does the second look?

# %%
# CORE: the visible height of each bar is the score minus the axis start.
first_bar, second_bar = 0.70 - 0.68, 0.75 - 0.68
ratio = second_bar / first_bar
print(f"{first_bar:.2f} and {second_bar:.2f}: {ratio:.1f} times as tall")
print(f"the scores: {0.75 / 0.70:.2f} times as high")

# %% [markdown]
# The second bar looks 3.5 times as tall, although the score is only 1.07 times as high. Now the same trick with our four classifiers.

# %%
# CORE: the scores of the four classifiers, one for each of eight splits (synthetic).
TICKETS = {
    "keyword vote":   [0.702, 0.713, 0.693, 0.684, 0.690, 0.689, 0.704, 0.738],
    "student":        [0.761, 0.764, 0.734, 0.738, 0.751, 0.741, 0.749, 0.783],
    "no pretraining": [0.688, 0.696, 0.707, 0.672, 0.691, 0.691, 0.694, 0.725],
    "no soft labels": [0.756, 0.762, 0.737, 0.738, 0.759, 0.720, 0.765, 0.783],
}

# %%
# PICTURE: the chart made in a hurry: cut axis, run names, title "Results".
draw_chart(cut=True, errors=False, names=False, title="Results")

# %% [markdown]
# List what is wrong before you read on. **Before you run the next cell:** how many times as good is `exp_17` as `kw_v2`?

# %%
# CORE: how tall the bar looks, and how much better the score is.
m_new = mean_interval(TICKETS["student"])[0]
m_old = mean_interval(TICKETS["keyword vote"])[0]
print(f"student {m_new:.3f}   keyword vote {m_old:.3f}")
print(f"looks {(m_new - 0.68) / (m_old - 0.68):.2f} times as tall")
gain = m_new / m_old
print(f"is    {gain:.2f} times as high, about {gain - 1:.0%} better")

# %% [markdown]
# The student is about 7% better, but its bar looks 3.36 times as tall. Start the axis at zero.

# %%
# PICTURE: the same numbers, axis from zero.
draw_chart(cut=False, errors=False, names=False, title="Results")

# %% [markdown]
# Now add the error bars: the 95% interval over the eight splits.

# %%
# PICTURE: with error bars.
draw_chart(cut=False, errors=True, names=False, title="Results")

# %% [markdown]
# Last: real names, an axis label, the floor, and a title that says the finding. The floor is the score of always answering with the most common class.

# %%
# PICTURE: the repaired chart.
draw_chart(cut=False, errors=True, names=True,
           title="The student beats a keyword vote by 5 points, if it was pretrained")

# %% [markdown]
# Four rules for a figure:
#
# - **Bars start at zero**, because the eye compares their length.
# - **Label the axis** with the quantity and its condition.
# - **Show the uncertainty and the baseline.**
# - **Sort and color with care**: one color for your method, one for the baseline, gray for the rest.
#
# The same rules for your own project. Here is the Positions result again, first as a chart made in a hurry.

# %%
# PICTURE: the hurried chart of the six variants.
means = [mean_interval(records[n])[0] for n in records]
fig, ax = plt.subplots(figsize=(8.4, 3.4))
ax.bar(range(len(records)), means,
       color=["red", "blue", "green", "orange", "purple", "cyan"])
ax.set_xticks(range(len(records)))
ax.set_xticklabels([n[:10] for n in records], fontsize=10)
plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
ax.set_ylim(0.5, 1.0)
ax.set_title("Results")
plt.tight_layout()
plt.show()

# %% [markdown]
# The axis starts at 0.5, so the "no positions" bar has vanished. There are no error bars, the colors mean nothing and the names are cut off.
#
# The repaired chart is one long definition. Read the table after it, not every line.

# %%
# CORE: the good chart: sorted, from zero, with intervals and single seeds.
def good_chart(records, new, base, title, xlabel, chance=None):
    order = sorted(records, key=lambda n: np.mean(records[n]))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, name in enumerate(order):
        m, h = mean_interval(records[name])
        color = GREEN if name == new else BLUE if name == base else GRAY
        ax.errorbar(m, i, xerr=h, fmt="o", ms=7, capsize=4, color=color, lw=2)
        jitter = np.linspace(-0.16, 0.16, len(records[name]))
        ax.scatter(records[name], i + jitter, s=14, color=color, alpha=0.45)
    if chance:
        ax.axvline(chance, color=ROSE, ls=":", lw=1.5)
        ax.text(chance + 0.015, len(order) - 0.55, "chance", color=ROSE, va="center")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    n = len(records[new])
    fig.text(0.01, 0.0, f"Large dots: mean over {n} seeds with 95% interval. "
             "Small dots: single seeds.", fontsize=10, color="#555555")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.show()

# %% [markdown]
# | Part | In plain words |
# |---|---|
# | `sorted(...)` | lowest mean first, so the best is at the top |
# | `color = ...` | green for the method, blue for the baseline, gray for the rest |
# | `ax.errorbar` | mean and interval |
# | `ax.scatter` | every single seed, slightly spread up and down |
# | `if chance:` | draw the score of pure guessing, when you give one |

# %%
# PICTURE: the repaired chart of the six variants.
good_chart(records, "rotary", BASELINE,
           "At double length, rotary reaches 0.97 and a learned table 0.52",
           "accuracy at length 32 (trained on length 16)", CHANCE)

# %% [markdown]
# The title is the finding. The single seeds show the two weaker rotary runs without any words.
#
# **Keep this:** the title is the finding. Bars start at zero.
#
# **Check yourself.** Bars show 0.80 and 0.82 on an axis that starts at 0.78. How much taller does the second look?
#
# 1. 1.03 times
# 2. 2 times
# 3. 4 times
# 4. 0.02 times
#
# Answer: 2. The visible heights are 0.02 and 0.04.
#
# **Now yours.** Replace the scores, the title and the axis label. The names "my method" and "my baseline" pick the colors.

# %%
# CORE: your chart (replace these).
my_records = {"my baseline": [0.76, 0.75, 0.79, 0.74, 0.76, 0.77, 0.75, 0.76],
              "my method": [0.81, 0.79, 0.83, 0.80, 0.78, 0.82, 0.80, 0.81]}
good_chart(my_records, "my method", "my baseline",
           "My method beats my baseline", "accuracy on the frozen test set")

# %% [markdown]
# ## 6. Five minutes
#
# Now you have five minutes and a voice. Five parts, with seconds for each:

# %%
# CORE: the plan of the talk, one (part, seconds) pair per part.
talk = [("problem", 45), ("approach", 45), ("result", 75), ("demo", 90), ("limits", 30)]
total = sum(seconds for _, seconds in talk)
print(f"total {total // 60}:{total % 60:02d} of 5:00")

# %%
# PICTURE: the five parts on one line.
draw_talk(talk)

# %% [markdown]
# **Before you run it:** when does the result start: 2:30, 1:30 or 3:00?

# %%
# CORE: when each part starts, and how many words fit at 130 a minute.
def plan_talk(talk, rate=130):
    start = 0
    for name, seconds in talk:
        print(f"{name:10s} starts {start // 60}:{start % 60:02d}   "
              f"{round(seconds / 60 * rate):3d} words")
        start += seconds

plan_talk(talk)

# %% [markdown]
# | Line | In plain words |
# |---|---|
# | `start = 0` | the clock at the beginning |
# | `start // 60`, `start % 60` | minutes and the seconds left over |
# | `seconds / 60 * rate` | minutes of speaking times words per minute |
# | `start += seconds` | the next part begins where this one ends |
#
# The result starts at 1:30, before the middle of the talk at 2:30.
#
# **Your turn.** Give the problem 90 seconds and the approach 75. When does the result start?

# %%
# CORE: a slow start.
slow_talk = [("problem", 90), ("approach", 75)] + talk[2:]
plan_talk(slow_talk)

# %% [markdown]
# It starts at 2:45, after the middle of the talk. That is too late: shorten what comes before it.
#
# The talk also grows too long: the last part starts at 5:30.
#
# For the **demo**, choose three inputs in advance: one typical, one hard, and one where the system fails. Record the demo as a short video, because live demos can break.
#
# **Keep this:** show the main result before the middle of the talk.
#
# **Now yours.** Replace the seconds.

# %%
# CORE: your talk (replace these).
my_talk = [("problem", 30), ("approach", 60), ("result", 90),
           ("demo", 90), ("limits", 30)]
plan_talk(my_talk)
print("total seconds:", sum(s for _, s in my_talk))

# %% [markdown]
# ## 7. A stranger can run it
#
# The work is done. Can a stranger run it? A **README** says what the project is, what came out and how to run it.
#
# The command and the time here are examples: measure your own.

# %%
# CORE: the README, built from the same numbers as the report.
def readme(title, summary, table, command, minutes, limits):
    lines = [f"# {title}", "", summary, "",
             "## Result", "", table, "",
             "## Reproduce", "", "```", command, "```", "",
             f"Takes about {minutes} minutes on a laptop CPU.",
             "Python and package versions are pinned in requirements.txt.", "",
             "## Limits", ""]
    return "\n".join(lines + [f"- {x}" for x in limits])

# %% [markdown]
# | Part | In plain words |
# |---|---|
# | `lines = [...]` | the headings and their text, one entry per line |
# | `table` | the results table from section 1 |
# | `command`, `minutes` | how to run it, and how long it takes |
# | the last line | add one bullet for each limit |

# %%
# CORE: print the README of the Positions project.
m1, m0 = mean_interval(records["rotary"])[0], mean_interval(records[BASELINE])[0]
print(readme(
    "Which positions survive length 32?",
    f"At twice the training length, rotary reaches {m1:.3f} accuracy. "
    f"A learned table reaches {m0:.3f}.",
    results_table(records, main), "python run_all.py --seeds 8", 3,
    ["One synthetic task and one layer.",
     "Two of eight rotary runs are clearly weaker, and we do not know why.",
     "Only one ratio of lengths was tested."]))

# %% [markdown]
# Now the test. Copy the project to an **empty folder** and follow your own README, word by word. It often fails the first time, so fix the README and try again.
#
# ### What must not be published
#
# - Keys, passwords and tokens.
# - Personal data, including real messages used as test cases.
# - Documents or code of an employer.
# - Data whose license does not allow sharing.
#
# Deleting such a file later is not enough, because the history of the repository keeps it. A leaked key has to be revoked. Read your example data once with the eyes of the person it came from.
#
# A search for secrets finds careless slips. Here is a small one.

# %%
# CORE: look for text that seems to be a secret, an email or a home folder.
def looks_private(text):
    patterns = {
        "key or token": r"(?i)\b(?:api[_-]?key|token|secret|password)\b\s*[:=]\s*\S+",
        "email address": r"[\w.+-]+@[\w-]+\.[\w.]+",
        "home folder": r"/(?:Users|home)/\w+",
    }
    return [(name, m.group(0)) for name, p in patterns.items()
            for m in re.finditer(p, text)]

# %% [markdown]
# | Part | In plain words |
# |---|---|
# | `patterns` | three text shapes to search for, written as **regular expressions** |
# | `re.finditer(p, text)` | every place in the text that fits one shape |
# | `return [...]` | a list of pairs: the kind, and the text found |

# %%
# CORE: a test with made-up secrets, then the abstract.
print(looks_private("api_key = not-a-real-key\ncontact ada@example.com\n"
                    "path /home/ada/project"))
print(looks_private(text))

# %% [markdown]
# The first list has three finds. The abstract gives an empty list. An empty list does not prove that the text is safe.
#
# **Your turn.** Which of these may you publish?
#
# 1. Your code.
# 2. A real customer message as a test case.
# 3. A key that you deleted yesterday.
# 4. Your seeds and configs.
#
# Answer: 1 and 4. The history of the repository still has the deleted key: revoke it.
#
# ### Review comments
#
# Ask one person to read your report. A good comment names the **place**, the **problem** and **what would resolve it**.
#
# For example: "Table 1 gives means without intervals. With them I could judge whether 0.51 and 0.52 differ."
#
# Show the failures that you understand. Answer each comment: what you changed and where, or why not.
#
# **Keep this:** copy it to an empty folder and follow your own README, word by word.
#
# **Now yours.** Paste your README text between the quotes.

# %%
# CORE: check your own text (replace this).
my_readme = "Run: python run_all.py. Contact the team in the issue tracker."
print(looks_private(my_readme) or "nothing found")

# %% [markdown]
# ## Common confusions
#
# - **"The two intervals overlap, so there is no difference."** Not when runs are paired. In section 2 they overlapped, and the difference was 0.021 ± 0.006.
# - **"Not shown means no effect."** It means this experiment did not show one.
# - **"A negative result cannot be written up."** Say what you expected, what you measured and what it rules out.
# - **"Limitations make the work look weak."** Readers look for them. If you list them, you look careful.
# - **"The code is public, so it is reproducible."** Only if it runs elsewhere, with versions, seeds, data and command written down.
#
# ## Two ways to look at this week
#
# **Research.** Make your claim as large as your evidence, and not larger. Keep the ablation that surprised you: it may start your next project.
#
# **Industry.** A design review asks people to decide: ship, extend the trial or stop. Give the threshold from week 49 next to the number you reached.
#
# ## On your own machine
#
# Save the figure that carries your result. Then record your versions and test a fresh copy.
#
# ```python
# fig.savefig("report/main_result.png", dpi=200, bbox_inches="tight")   # for the README
# fig.savefig("report/main_result.pdf", bbox_inches="tight")            # for the paper
# ```
#
# ```bash
# python -m pip freeze > requirements.txt     # record the versions you used
# git clone my-capstone fresh-copy            # then follow your own README in fresh-copy
# ```
#
# ## Recap: the page to keep
#
# | Before you write | The number to give | Where |
# |---|---|---|
# | Freeze, then test once | mean, interval, seeds, worst run | section 1 |
# | Pair the runs or cases | the difference with its interval, and what got worse | section 2 |
# | Read the failures | the size of each group | section 3 |
# | Write the abstract last | one result with a number and a limit | section 4 |
# | Draw one message | bars from zero, with intervals | section 5 |
# | Plan the talk | the start time of the result | section 6 |
# | Test a fresh copy | nothing private in it | section 7 |
#
# Next: the practice notebook, where you build the report for a new set of results.
