# %% [markdown]
# # Week 51 · Capstone III: evaluate, write and present
#
# The runs are finished. This notebook turns their records into the pieces of a report: a table with intervals, a significance test, an ablation table, honest figures, an error analysis and two templates.
#
# **How to use it.** Predict each output, then run. Replace the records with your own as soon as the notebook makes sense: every function takes plain lists.
#
# **What we build**
#
# 1. A results table with means and 95% intervals
# 2. A significance test against the baseline, and what it can say with few seeds
# 3. An ablation table
# 4. A poor chart and an improved chart of the same numbers
# 5. An evaluation for an application: paired cases, slow requests, cost, a taxonomy of failures
# 6. Generated text for a README, a short paper and a design review
#
# Nothing is trained here, so everything runs in seconds.

# %%
import itertools
import math
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. The records
#
# These are real records from the Positions project of weeks 49 and 50: six variants of the one-layer attention model, eight seeds each, trained on length 16. The numbers are the accuracy on the frozen test sequences of length 32. They were produced with the runner of the week 50 notebook and copied here, rounded to three decimals.
#
# The plan asked for at least five seeds. Section 3 shows why eight is a better number.
#
# The first three variants are the main comparison. The last three are **ablations**, versions of the rotary model with one thing changed.

# %%
records = {
    "no positions":           [0.245, 0.242, 0.241, 0.240, 0.244, 0.244, 0.242, 0.241],
    "learned table":          [0.526, 0.513, 0.516, 0.513, 0.513, 0.520, 0.518, 0.533],
    "rotary":                 [0.993, 1.000, 0.905, 0.999, 1.000, 0.851, 1.000, 1.000],
    "rotary, no residual":    [0.989, 1.000, 0.946, 1.000, 1.000, 0.926, 1.000, 1.000],
    "rotary on half the dims": [1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000],
    "rotary + learned table": [0.537, 0.569, 0.556, 0.552, 0.555, 0.551, 0.528, 0.535],
}
BASELINE, CHANCE = "learned table", 1 / 12
for name, values in records.items():
    print(f"{name:26s}", values)

# %% [markdown]
# Look at the raw values before you average anything. Two of the eight rotary runs are clearly lower than the rest. A mean will hide that, so the report has to mention it.
#
# ## 2. Mean and interval
#
# With $n$ seeds, mean $\bar x$ and standard deviation $s$ (dividing by $n - 1$), the 95% interval for the mean is
#
# $$\bar x \pm t_{n-1} \cdot \frac{s}{\sqrt{n}}$$
#
# The factor $t$ is larger than the familiar 1.96, because with few seeds the spread itself is uncertain. The values below come from the t distribution.

# %%
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}

def mean_interval(values):
    """Mean and half-width of the 95% interval over seeds."""
    v = np.asarray(values, dtype=float)
    return v.mean(), T95[len(v)] * v.std(ddof=1) / math.sqrt(len(v))

def results_table(records, names):
    lines = ["| Variant | Seeds | Mean | 95% interval | Lowest seed |", "|---|---|---|---|---|"]
    for name in names:
        m, h = mean_interval(records[name])
        lines.append(f"| {name} | {len(records[name])} | {m:.3f} | ± {h:.3f} | {min(records[name]):.3f} |")
    return "\n".join(lines)

main = ["no positions", "learned table", "rotary"]
print(results_table(records, main))

# %% [markdown]
# How much did the extra seeds buy? Here is the interval of the rotary model with the first 3, 5 and all 8 seeds.

# %%
for n in (3, 5, 8):
    m, h = mean_interval(records["rotary"][:n])
    print(f"{n} seeds: {m:.3f} ± {h:.3f}   (from {m - h:.3f} to {m + h:.3f})")

# %% [markdown]
# Every upper end lies above 1, which no accuracy can reach. That is a reminder that this formula assumes a bell-shaped spread, and values pressed against a ceiling do not have one. The interval is still a fair warning about how little three runs tell you.
#
# ## 3. Is the difference larger than luck?
#
# Both variants were run with the same seeds, so we compare them in **pairs**: rotary minus learned, seed by seed. If position made no difference, each pair could just as well have come out with the opposite sign. So we try **all** ways of flipping the signs and count how often the average difference is at least as large as the one we saw. That is an exact **sign-flip test**, and the share is the p-value (week 27).

# %%
def sign_flip_test(a, b):
    """Two-sided exact p-value for paired results."""
    d = np.asarray(a) - np.asarray(b)
    observed = abs(d.mean())
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float((np.abs(flips @ d / len(d)) >= observed - 1e-12).mean())

diff = np.array(records["rotary"]) - np.array(records[BASELINE])
print("differences:", diff)
print("mean difference and interval: %.3f ± %.3f" % mean_interval(diff))
print("p-value with 8 seeds:", sign_flip_test(records["rotary"], records[BASELINE]))

# %% [markdown]
# The smallest p-value this test can give depends only on the number of seeds: two of the $2^n$ sign patterns are always as extreme as "all the same sign".

# %%
for n in (3, 4, 5, 6, 8):
    print(f"{n} seeds: smallest possible p = {2 / 2 ** n:.4f}")

# %% [markdown]
# With 5 seeds this test can never fall below 0.05, however large the effect is. Decide the number of seeds before you run, and report the size of the difference first. The p-value is a footnote to it.
#
# ## 4. The ablation table
#
# An **ablation** removes or changes one part and asks what it was worth (research week 41). Each row differs from the full model in one thing.

# %%
def ablation_table(records, full, variants):
    m0, _ = mean_interval(records[full])
    lines = [f"| Variant | Mean | Change from {full} | p |", "|---|---|---|---|", f"| {full} (full) | {m0:.3f} | | |"]
    for v in variants:
        d = np.array(records[v]) - np.array(records[full])
        m, h = mean_interval(d)
        lines.append(f"| {v} | {np.mean(records[v]):.3f} | {m:+.3f} ± {h:.3f} | {sign_flip_test(records[v], records[full]):.3f} |")
    return "\n".join(lines)

print(ablation_table(records, "rotary", ["rotary, no residual", "rotary on half the dims", "rotary + learned table"]))

# %% [markdown]
# Read it slowly, because the tempting conclusions are not all supported.
#
# - **Adding a learned table to rotary destroys the advantage.** The change is large and the interval is far from zero. A sensible explanation is that the untrained rows of the table disturb the tokens at new positions, but the table alone does not prove the explanation.
# - **Removing the residual connection** changes little. Its interval includes zero, so we cannot claim an effect in either direction.
# - **Rotating only half of the dimensions** reached 1.000 after rounding in all eight runs, which is a surprise. Its interval also reaches zero. The right sentence is: "all eight runs reached 1.000, and we do not know why". It goes on the list for future work.
#
# ## 5. One result, two charts
#
# First the chart that many reports contain. Every choice in it is a default or a small temptation.

# %%
means = [mean_interval(records[n])[0] for n in records]

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(range(len(records)), means, color=["red", "blue", "green", "orange", "purple", "cyan"])
ax.set_xticks(range(len(records)))
ax.set_xticklabels([n[:10] for n in records], fontsize=7)
ax.set_ylim(0.5, 1.0)
ax.set_title("Results")
plt.show()

# %% [markdown]
# List what is wrong before you read on.
#
# - The axis starts at 0.5, so one variant has vanished and the learned table looks like almost nothing.
# - There are no error bars, no axis label and no chance level.
# - The colors mean nothing, the names are cut off, and the order is accidental.
# - The title says that there are results. It does not say what they are.
#
# Now the same numbers with one message.

# %%
order = sorted(records, key=lambda n: np.mean(records[n]))
fig, ax = plt.subplots(figsize=(7.4, 3.8))
for i, name in enumerate(order):
    m, h = mean_interval(records[name])
    color = "#17694A" if name == "rotary" else "#2747D4" if name == BASELINE else "#8A93A6"
    ax.errorbar(m, i, xerr=h, fmt="o", ms=7, capsize=4, color=color, lw=2, zorder=3)
    ax.scatter(records[name], np.full(len(records[name]), i) + np.linspace(-0.16, 0.16, 8), s=12, color=color, alpha=0.45, zorder=2)
ax.axvline(CHANCE, color="#B3261E", ls=":", lw=1.5)
ax.text(CHANCE + 0.01, len(order) - 0.62, "chance", color="#B3261E", fontsize=9)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.set_xlim(0, 1.05); ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xlabel("accuracy at length 32 (trained on length 16)")
ax.set_title("Rotary positions carry over to twice the training length, a learned table does not", fontsize=10.5, loc="left")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="x", color="#E3E6EE", zorder=0)
fig.text(0.01, -0.06, "Large dots: mean over 8 seeds with 95% interval. Small dots: single seeds.", fontsize=8.5, color="#555555")
plt.show()

# %% [markdown]
# The title is the finding. The axis starts at zero and names the quantity with its condition. The single seeds are visible, so the reader sees the two weaker rotary runs without having to trust you. Only two variants have a color, because only two matter to the message.
#
# ## 6. Evaluating an application
#
# For the Handbook tool, a run over the evaluation set gives one row per question and system. The numbers below are **synthetic**, generated for this notebook, to show the method.
#
# Both systems answer the same questions, so the comparison is paired again. The informative cases are those where exactly one of the two is right.

# %%
rng = np.random.default_rng(51)
N = 120
difficulty = rng.uniform(0, 1, N)
old_ok = rng.random(N) < 0.95 - 0.55 * difficulty
new_ok = rng.random(N) < 0.99 - 0.35 * difficulty

both, only_old = int((old_ok & new_ok).sum()), int((old_ok & ~new_ok).sum())
only_new, neither = int((~old_ok & new_ok).sum()), int((~old_ok & ~new_ok).sum())
print(f"old right {old_ok.mean():.3f}   new right {new_ok.mean():.3f}")
print(f"both right {both}, only old {only_old}, only new {only_new}, neither {neither}")

# %% [markdown]
# The new system fixes some questions and **breaks** others. A report that shows only the averages hides the second number, and somebody's daily question may be in it.
#
# For the interval we use the **bootstrap** (week 27): draw 120 questions with replacement, many times, and look at how the difference varies.

# %%
def paired_bootstrap(a, b, trials=10000, seed=0):
    """95% interval of the mean difference b - a over cases."""
    d = np.asarray(b, float) - np.asarray(a, float)
    r = np.random.default_rng(seed)
    means = d[r.integers(0, len(d), size=(trials, len(d)))].mean(axis=1)
    return d.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975)

gain, low, high = paired_bootstrap(old_ok, new_ok)
print(f"gain {gain:+.3f}, 95% interval from {low:+.3f} to {high:+.3f}")

# %% [markdown]
# The interval reaches below zero. So the honest sentence is: "the new system was right on 10 more of 120 questions, and with this many questions we cannot rule out that this is luck". More questions would settle it. A bolder sentence would not.
#
# ### Latency and cost
#
# Averages hide slow requests, and people remember slow requests. Report the median (p50) and the 95th **percentile** (p95), the time below which 95% of requests finish. The prices are placeholders.

# %%
latency_ms = rng.lognormal(mean=5.6, sigma=0.55, size=N)
tokens_in, tokens_out = rng.integers(300, 1400, N), rng.integers(20, 220, N)
PRICE_IN, PRICE_OUT = 1.0, 4.0            # example prices in dollars per million tokens
cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6

print(f"latency  mean {latency_ms.mean():.0f} ms   p50 {np.percentile(latency_ms, 50):.0f} ms   p95 {np.percentile(latency_ms, 95):.0f} ms")
print(f"cost     {1000 * cost.mean():.2f} dollars per 1,000 requests")
print(f"cost     {cost.sum() / new_ok.sum() * 1000:.2f} dollars per 1,000 correct answers")

# %% [markdown]
# The last line is the one to compare between systems. A cheap system that is often wrong is not cheap.
#
# ## 7. Error analysis
#
# Read the failures one by one and give each a **category**. Start without a list, write a short note per case, and group the notes when they begin to repeat. The helper counts the groups, keeps an example of each and shows how far down the list you would have to work to cover most failures.

# %%
failures = [
    ("How do I get a new badge?", "not in the documents"), ("We are having a baby, how long can I stay home?", "right passage not found"),
    ("Can I expense a taxi?", "not in the documents"), ("Someone took my computer", "right passage not found"),
    ("Is overtime paid double?", "answer contradicts passage"), ("When is payday in December?", "right passage not found"),
    ("Hotel limit for two nights?", "wrong calculation"), ("Can my partner visit the office?", "right passage not found"),
    ("Do I need a note for two sick days?", "answer contradicts passage"), ("Who approves home days?", "right passage not found"),
    ("Is there a gym?", "not in the documents"), ("How early must I call in sick?", "expected answer was wrong"),
]

def error_report(failures):
    counts = Counter(c for _, c in failures)
    seen, lines = 0, []
    for category, n in counts.most_common():
        seen += n
        example = next(q for q, c in failures if c == category)
        lines.append(f"{category:28s}{n:3d}  covers {seen / len(failures):4.0%}   e.g. {example}")
    return "\n".join(lines)

print(error_report(failures))

# %% [markdown]
# Two categories cover two thirds of the failures. "Right passage not found" asks for better matching by meaning. "Not in the documents" is no search problem at all: the tool should say that it does not know, or someone should write the passage. And one case was a mistake in **our** expected answer. Every honest error analysis finds some of those.
#
# ## 8. The report writes its own numbers
#
# Copying numbers by hand is where wrong numbers enter reports. Generate the sentences that contain them.

# %%
def abstract(records, new, base):
    m1, h1 = mean_interval(records[new]); m0, h0 = mean_interval(records[base]); d, hd = mean_interval(np.array(records[new]) - np.array(records[base]))
    return (f"Models are often used on inputs longer than those they were trained on. We compare position schemes in a one-layer attention model "
            f"on a recall task, training on length 16 and testing on length 32. Over {len(records[new])} seeds, {new} positions reach {m1:.3f} ± {h1:.3f} accuracy and "
            f"a {base} reaches {m0:.3f} ± {h0:.3f}, a difference of {d:.3f} ± {hd:.3f}. Two rotary runs stayed below 0.91. "
            f"The task is synthetic and the model has one layer, so the result says nothing yet about large language models.")

text = abstract(records, "rotary", BASELINE)
print(text)
print("\nwords:", len(text.split()))

# %% [markdown]
# Four parts, in order: the problem, the method, the result with numbers, the limit.
#
# ### README
#
# The README answers three questions within a minute: what is it, what came out, how do I run it. The command and the duration below are examples. Put in your own, measured.

# %%
def readme(title, summary, table, command, minutes, limits):
    return f"""# {title}

{summary}

## Result

{table}

## Reproduce

```
{command}
```

Takes about {minutes} minutes on a laptop CPU. Python and package versions are pinned in requirements.txt.

## Limits

""" + "\n".join(f"- {x}" for x in limits)

print(readme("Which positions survive longer inputs?", "Rotary positions keep their accuracy at twice the training length. A learned table loses almost half of it.",
             results_table(records, main), "python run_all.py --seeds 8", 3,
             ["One synthetic task and one layer.", "Two of eight rotary runs are clearly weaker, and we do not know why.", "Only one ratio of lengths was tested."]))

# %% [markdown]
# ### Two report templates
#
# | Short paper (research) | Design review (industry) |
# |---|---|
# | Abstract: problem, method, result, limit | Summary: decision asked for, in three sentences |
# | Question and why it matters | User, need and success threshold |
# | Method, in enough detail to repeat | Architecture, with one diagram, and rejected options |
# | Results: one table, one figure, intervals | Evaluation: quality, p95 latency, cost, against the baseline |
# | Ablations and error analysis | Failure taxonomy, and what the user sees when it fails |
# | Limitations | Risks: security, privacy, misuse, what it must not be used for |
# | What we would do next | Rollout, monitoring, how to switch it off, open questions |
#
# ## 9. Before you publish
#
# A last check that costs a second: does the text you are about to publish contain something that looks like a secret or a private address?

# %%
import re

def looks_private(text):
    patterns = {"key or token": r"(?i)\b(?:api[_-]?key|token|secret|password)\b\s*[:=]\s*\S+", "email address": r"[\w.+-]+@[\w-]+\.[\w.]+", "home folder": r"/(?:Users|home)/\w+"}
    return [(name, m.group(0)) for name, p in patterns.items() for m in re.finditer(p, text)]

print(looks_private("api_key = not-a-real-key\ncontact ada@example.com\npath /home/ada/project"))
print(looks_private(text))

# %% [markdown]
# A pattern search finds careless slips, not all of them. Remember also that deleting a file does not remove it from the history of a Git repository. A real key that was ever committed has to be revoked.
#
# ## On your own machine
#
# ```python
# fig.savefig("report/main_result.png", dpi=200, bbox_inches="tight")   # for the README
# fig.savefig("report/main_result.pdf", bbox_inches="tight")            # sharp at every size, for the paper
# ```
#
# ```bash
# python -m pip freeze > requirements.txt     # record the versions you used
# git clone my-capstone fresh-copy            # then follow your own README in fresh-copy, word by word
# ```
#
# ## Recap
#
# - Look at the raw values, then report mean, interval, number of seeds and the worst run.
# - Compare in pairs whenever two systems saw the same seeds or the same cases, and list what got worse.
# - An ablation row supports a claim only if its interval stays away from zero.
# - A figure carries one message, says it in the title, starts bars at zero and shows its uncertainty.
# - Let code put the numbers into the text.
#
# Next: the practice notebook, where you build the report for a new set of results.
