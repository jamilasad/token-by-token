# %% [markdown]
# # Week 51 · Practice: build the report
#
# Six exercises. You receive the finished results of an imaginary project and turn them into a table, a test, an ablation verdict, a figure, an error analysis and a limitations paragraph.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import itertools
import math
import re
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}

# %% [markdown]
# ## The results
#
# These numbers are **synthetic**: they were drawn by the code below and do not come from a real experiment. The story: a small classifier sorts support tickets. The score is macro F1 on a frozen test set, eight seeds per variant, and the same seed means the same training split for every variant.

# %%
def make_results(seed=7):
    rng = np.random.default_rng(seed)
    split_luck = rng.normal(0, 0.020, 8)                 # some splits are easier for everyone
    truth = {"majority class": 0.24, "keyword vote": 0.71, "student model": 0.76, "student, no pretraining": 0.70, "student, no soft labels": 0.755}
    noise = {"majority class": 0.0, "keyword vote": 0.006, "student model": 0.008, "student, no pretraining": 0.012, "student, no soft labels": 0.010}
    return {k: np.round(truth[k] + (0 if k == "majority class" else 1) * split_luck + rng.normal(0, 1, 8) * noise[k], 3) for k in truth}

results = make_results()
for name, v in results.items():
    print(f"{name:26s}", v.tolist())

# %% [markdown]
# ## Exercise 1 · Mean and interval
#
# Write `mean_interval(values)`. Return the mean and the half-width of the 95% interval, $t \cdot s / \sqrt{n}$, where $s$ is the standard deviation with $n - 1$ in the denominator and $t$ comes from `T95[n]`.

# %%
def mean_interval(values):
    ### BEGIN SOLUTION
    v = np.asarray(values, dtype=float)
    n = len(v)
    return v.mean(), T95[n] * v.std(ddof=1) / math.sqrt(n)
    ### END SOLUTION

# %%
m, h = mean_interval([1.0, 2.0, 3.0, 4.0])
assert np.isclose(m, 2.5), "the mean of 1, 2, 3, 4 is 2.5"
assert np.isclose(h, 3.182 * 1.2909944 / 2), f"unexpected half-width {h}: did you use ddof=1 and T95[n]?"
rng = np.random.default_rng(0)
covered = 0
for _ in range(2000):
    m, h = mean_interval(rng.normal(5, 1, 6))
    covered += abs(m - 5) <= h
assert 0.93 < covered / 2000 < 0.97, "over many experiments the interval should contain the true mean about 95% of the time"
print(f"✓ Exercise 1   the interval contained the truth in {covered / 20:.1f}% of 2,000 simulated experiments")

# %% [markdown]
# ## Exercise 2 · Paired or not?
#
# Every variant ran on the same eight splits, so compare them split by split. Write
#
# - `paired_difference(a, b)`: mean and half-width of the differences `a - b`, using `mean_interval`,
# - `sign_flip_p(a, b)`: the exact two-sided p-value. Try all $2^n$ ways to flip the signs of the differences, and return the share whose absolute mean is at least the observed one.
#
# <details><summary>Hint</summary>
#
# `np.array(list(itertools.product([1, -1], repeat=n)))` has one row per sign pattern. Multiply it with the vector of differences using `@`. Subtract a tiny number such as `1e-12` from the observed value, so that rounding does not exclude the observed pattern itself.
#
# </details>

# %%
def paired_difference(a, b):
    ### BEGIN SOLUTION
    return mean_interval(np.asarray(a) - np.asarray(b))
    ### END SOLUTION

def sign_flip_p(a, b):
    ### BEGIN SOLUTION
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    means = np.abs(flips @ d) / len(d)
    return float((means >= abs(d.mean()) - 1e-12).mean())
    ### END SOLUTION

# %%
assert np.isclose(sign_flip_p([1, 2, 3], [0, 0, 0]), 0.25), "three differences of the same sign: 2 of 8 patterns are as extreme"
assert np.isclose(sign_flip_p([1, 0], [0, 1]), 1.0), "differences that cancel are never surprising"
d, h = paired_difference(results["student model"], results["keyword vote"])
_, h_a = mean_interval(results["student model"]); _, h_b = mean_interval(results["keyword vote"])
assert np.isclose(d, results["student model"].mean() - results["keyword vote"].mean()), "the mean difference should be a - b"
assert h < h_a, "the paired interval should be narrower here, because the luck of the split cancels"
p = sign_flip_p(results["student model"], results["keyword vote"])
assert np.isclose(p, 2 / 256), f"all eight differences are positive, so p should be 2/256, got {p}"
print(f"✓ Exercise 2   student minus keyword: {d:+.3f} ± {h:.3f}, p = {p:.4f}")
print(f"   for comparison, each system alone: ± {h_a:.3f} and ± {h_b:.3f}")

# %% [markdown]
# Each separate interval is more than twice as wide as the interval of the difference. Here the gain is large enough to show either way. With a gain of two points, the two separate intervals would overlap and a reader would think that nothing was shown, while the paired difference would still be clear. When runs are paired, report the paired difference.
#
# ## Exercise 3 · The ablation verdict
#
# Write `verdict(full, variant)`. It returns a pair: a string and the mean difference `variant - full`. Use the paired 95% interval:
#
# - `"worse"` if the whole interval lies below zero,
# - `"better"` if the whole interval lies above zero,
# - `"not shown"` otherwise.

# %%
def verdict(full, variant):
    ### BEGIN SOLUTION
    d, h = paired_difference(variant, full)
    if d + h < 0:
        return "worse", d
    if d - h > 0:
        return "better", d
    return "not shown", d
    ### END SOLUTION

# %%
flat = np.full(8, 0.5)
bump = np.array([0.01, -0.01] * 4)
assert verdict(flat, flat + 0.1 + bump)[0] == "better", "a clear gain should be 'better'"
assert verdict(flat, flat - 0.1 + bump)[0] == "worse", "a clear loss should be 'worse'"
assert verdict(flat, flat + 0.002 + bump)[0] == "not shown", "an interval that contains zero shows nothing"
for name in ("student, no pretraining", "student, no soft labels"):
    word, d = verdict(results["student model"], results[name])
    print(f"   {name:26s} {d:+.3f}   {word}")
assert verdict(results["student model"], results["student, no pretraining"])[0] == "worse"
print("✓ Exercise 3")

# %% [markdown]
# Note the wording: "not shown", and not "no effect". The code that generated these numbers does contain a small true effect of the soft labels (look at `truth`). Whatever your verdict line printed for it, eight seeds are few for an effect of half a point.
#
# ## Exercise 4 · The table
#
# Write `markdown_table(results, baseline)`. The first two lines are given by the check. Then comes one row per variant, **sorted by mean, best first**, with the mean and half-width to three decimals and the paired difference to the baseline with a sign. In the baseline's own row the last cell contains the word `baseline`.
#
# ```text
# | Variant | Macro F1 | Difference |
# |---|---|---|
# | student model | 0.763 ± 0.018 | +0.050 |
# ```
#
# (The numbers in this example are not the ones you should get.)
#
# <details><summary>Hint</summary>
#
# `f"{d:+.3f}"` prints a number with its sign. `sorted(results, key=lambda k: -results[k].mean())` sorts the names.
#
# </details>

# %%
def markdown_table(results, baseline):
    lines = ["| Variant | Macro F1 | Difference |", "|---|---|---|"]
    ### BEGIN SOLUTION
    for name in sorted(results, key=lambda k: -results[k].mean()):
        m, h = mean_interval(results[name])
        last = "baseline" if name == baseline else f"{results[name].mean() - results[baseline].mean():+.3f}"
        lines.append(f"| {name} | {m:.3f} ± {h:.3f} | {last} |")
    ### END SOLUTION
    return "\n".join(lines)

# %%
table = markdown_table(results, "keyword vote")
rows = [r.strip("| ").split(" | ") for r in table.split("\n")[2:]]
assert len(rows) == 5 and all(len(r) == 3 for r in rows), "one row per variant, three cells each"
shown = [float(r[1].split(" ± ")[0]) for r in rows]
assert shown == sorted(shown, reverse=True), "sort the rows by mean, best first"
assert dict((r[0], r[2]) for r in rows)["keyword vote"] == "baseline", "mark the baseline's own row"
assert dict((r[0], r[2]) for r in rows)["majority class"].startswith("-"), "differences need a sign"
print(table)
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · A figure that carries the result
#
# Write `result_figure(results, baseline)`. Draw the variants with matplotlib so that one message comes across, and return the `Axes` object. The check looks for the things that make a figure honest and readable:
#
# - the value axis starts at 0 and has a label that names the metric,
# - every variant is named on the other axis,
# - there are error bars (use `ax.errorbar` or the `xerr`/`yerr` argument of a bar chart),
# - the title states the finding and has at least five words.
#
# <details><summary>Hint</summary>
#
# A horizontal layout leaves room for long names: `ax.barh(names, means, xerr=halves, capsize=4)`, then `ax.set_xlim(0, 1)`. Color one bar and keep the rest gray.
#
# </details>

# %%
def result_figure(results, baseline):
    ### BEGIN SOLUTION
    names = sorted(results, key=lambda k: results[k].mean())
    means, halves = zip(*(mean_interval(results[n]) for n in names))
    colors = ["#17694A" if n == names[-1] else "#2747D4" if n == baseline else "#B7BDCB" for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.barh(names, means, xerr=halves, capsize=4, color=colors, error_kw=dict(ecolor="#333333", lw=1.4))
    for i, m in enumerate(means):
        ax.text(0.02, i, f"{m:.2f}", va="center", fontsize=9, color="white" if m > 0.1 and colors[i] != "#B7BDCB" else "#222222")
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro F1 on held-out tickets (mean of 8 splits, 95% interval)")
    ax.set_title("The student model beats a keyword vote, and pretraining is why", loc="left", fontsize=10.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax
    ### END SOLUTION

# %%
ax = result_figure(results, "keyword vote")
ax.figure.canvas.draw()
labels_x, labels_y = ([t.get_text() for t in a.get_ticklabels()] for a in (ax.xaxis, ax.yaxis))
horizontal = all(any(n in l for l in labels_y) for n in results)
vertical = all(any(n in l for l in labels_x) for n in results)
assert horizontal or vertical, "every variant should be named in full on one axis"
low = ax.get_xlim()[0] if horizontal else ax.get_ylim()[0]
assert abs(low) < 1e-9, f"the value axis starts at {low:.2f}: start it at 0"
assert "f1" in (ax.get_xlabel() if horizontal else ax.get_ylabel()).lower(), "name the metric on the value axis"
assert len(ax.containers) and any(type(c).__name__ == "ErrorbarContainer" for c in ax.containers), "no error bars found"
title = ax.get_title() or ax.get_title(loc="left") or ax.get_title(loc="right")
assert len(title.split()) >= 5, "the title should state the finding, in at least five words"
plt.show()
print("✓ Exercise 5")

# %% [markdown]
# The solution's title says that pretraining "is why". Is that supported? The ablation shows that without pretraining the advantage is gone, for this student and these splits. That is good evidence for this setting. If you wrote a more careful title, keep it.
#
# ## Exercise 6 · Failures and limits
#
# **6a.** Write `pareto(categories, share)`. It takes a list with one category per failure and returns the shortest list of categories, most frequent first, that together cover at least `share` of the failures. Break ties by first appearance (`Counter.most_common` does that).

# %%
categories = (["two topics in one ticket"] * 9 + ["label is wrong"] * 5 + ["sarcasm"] * 2 + ["other language"] * 6 + ["very short ticket"] * 3)

def pareto(categories, share):
    ### BEGIN SOLUTION
    chosen, covered = [], 0
    for name, n in Counter(categories).most_common():
        if covered >= share * len(categories):
            break
        chosen.append(name)
        covered += n
    return chosen
    ### END SOLUTION

# %%
assert pareto(categories, 0.5) == ["two topics in one ticket", "other language"], f"9 + 6 of 25 is 60%, got {pareto(categories, 0.5)}"
assert pareto(categories, 0.6) == ["two topics in one ticket", "other language"], "exactly 60% is enough for a share of 0.6"
assert len(pareto(categories, 1.0)) == 5, "covering everything needs all categories"
print("✓ Exercise 6a")

# %% [markdown]
# **6b.** Write the limitations paragraph of this report as a string called `limitations`: 40 to 120 words, at least three limits, at least one number from the results above. Name what the evidence does **not** show. Do not hide behind phrases such as "more research is needed".
#
# Useful questions: where does the data come from? How many seeds? Which comparison was not made? Which failures would hurt a user most?

# %%
### BEGIN SOLUTION
limitations = (
    "The tickets are synthetic, so the scores say little about real customers, who write longer and messier messages. "
    "We used 8 splits of one data set, which measures the luck of the split and not the change to another source of tickets. "
    "The gain from soft labels is not shown: its interval is too wide for an effect of half a point. "
    "The error analysis covers 25 failures read by one person, and 5 of them were wrong labels, so the true score is uncertain by more than the interval suggests. "
    "We did not measure latency on a loaded server."
)
### END SOLUTION

# %%
n_words = len(limitations.split())
sentences = [s for s in re.split(r"(?<=[.!?])\s+", limitations.strip()) if s]
assert 40 <= n_words <= 120, f"aim for 40 to 120 words, you have {n_words}"
assert len(sentences) >= 3, "name at least three limits, one per sentence"
assert re.search(r"\d", limitations), "use at least one number from the results"
assert "more research is needed" not in limitations.lower(), "say what is missing in concrete terms"
print(f"✓ Exercise 6b   {n_words} words, {len(sentences)} sentences")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** After seeing the final test scores you notice that one seed of your method crashed early and scored very low. May you drop it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Not quietly. If you decide after seeing the score, you are choosing the data that suits you, and you would hardly have looked for a reason had the score been high. If the cause is technical, such as a full disk, rerun that seed with the same config, say so in the report, and apply the same rule to every variant. If the run crashed because the method is unstable, the low score is part of the result.
# <!-- END SOLUTION -->
#
# **B.** A colleague shows a bar chart in which the new system towers over the old one. The axis runs from 0.90 to 0.93. What do you ask for?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** First the numbers, since the ratio of the bar heights has nothing to do with the ratio of the scores. Then the intervals, the number of cases or seeds, and whether the comparison was paired. A difference of two points may matter a great deal, but the chart should show it as a difference with its uncertainty, for example as points with intervals, and not through bars with a cut axis.
# <!-- END SOLUTION -->
#
# **C.** A reviewer writes: "The baseline seems weak. Did you tune it?" You did not. Write the reply.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** For example: "You are right, the baseline used default settings, while our method was tuned over 12 runs. We have now given the baseline the same 12 runs. Its score rises from X to Y, and our gain shrinks from A to B, with the interval in the revised table 1. We changed the claim in the abstract accordingly." The reply thanks the reviewer by acting: it admits the gap, says what was done, gives the new numbers and points to the changed text.
# <!-- END SOLUTION -->
