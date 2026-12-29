# %% [markdown]
# # Industry week 48 · Practice: governance and shipping responsibly
#
# Seven exercises. In each one you write a test or a record that a responsible release needs.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing. All data here is invented, and nothing is legal advice.

# %%
import re

import numpy as np

# %% [markdown]
# ## Exercise 1 · The Luhn checksum
#
# Write `luhn_ok(digits)` for a string of digits. Starting from the **right**, double every second digit (the last digit itself is not doubled), subtract 9 from results above 9, add everything, and return whether the total is divisible by 10.

# %%
def luhn_ok(digits):
    ### BEGIN SOLUTION
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0
    ### END SOLUTION

# %%
assert luhn_ok("18") is True, "8 + (1 doubled = 2) = 10"
assert luhn_ok("81") is False, "count from the right, not from the left"
assert luhn_ok("4111111111111111") is True, "a standard test number"
assert luhn_ok("4111111111111112") is False
base = "79927398713"                                   # a common textbook example
assert luhn_ok(base)
assert not any(luhn_ok(base[:i] + str((int(base[i]) + 1) % 10) + base[i + 1:]) for i in range(len(base))), "every single-digit mistake must be caught"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Redact with consistent placeholders
#
# To keep a conversation readable, the same address should always get the same placeholder. Write `redact_emails(text)`, which replaces each email address by `[EMAIL_1]`, `[EMAIL_2]`, … numbered by first appearance. Addresses that differ only in upper and lower case are the same. Return the new text and a dictionary from placeholder to the lower-case address (which would be stored separately, under tighter access).
#
# <details><summary>Hint</summary>
#
# `EMAIL.sub(function, text)` calls your function with each match. Keep a dictionary from address to placeholder.
#
# </details>

# %%
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")

def redact_emails(text):
    ### BEGIN SOLUTION
    seen = {}
    def replace(m):
        address = m.group().lower()
        if address not in seen:
            seen[address] = f"[EMAIL_{len(seen) + 1}]"
        return seen[address]
    out = EMAIL.sub(replace, text)
    return out, {v: k for k, v in seen.items()}
    ### END SOLUTION

# %%
out, table = redact_emails("From ana@example.com to ben@example.org. Reply to Ana@Example.com.")
assert out == "From [EMAIL_1] to [EMAIL_2]. Reply to [EMAIL_1].", out
assert table == {"[EMAIL_1]": "ana@example.com", "[EMAIL_2]": "ben@example.org"}, table
assert redact_emails("no address here") == ("no address here", {})
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Rates by group
#
# Write `group_rates(group, invalid, flag)` for three arrays of equal length. Return a dictionary from group name to a dictionary with
#
# - `flag_rate`: share of the group that was flagged,
# - `fpr`: share of the group's **valid** claims that were flagged,
# - `tpr`: share of the group's **invalid** claims that were flagged,
# - `precision`: share of the group's **flagged** claims that are invalid.
#
# Use `float("nan")` when a share has nobody to be computed on.

# %%
def group_rates(group, invalid, flag):
    group, invalid, flag = np.asarray(group), np.asarray(invalid, bool), np.asarray(flag, bool)
    ### BEGIN SOLUTION
    def share(x, base):
        return float(x[base].mean()) if base.any() else float("nan")
    out = {}
    for g in np.unique(group):
        m = group == g
        out[str(g)] = {"flag_rate": share(flag, m), "fpr": share(flag, m & ~invalid),
                       "tpr": share(flag, m & invalid), "precision": share(invalid, m & flag)}
    return out
    ### END SOLUTION

# %%
g = ["a"] * 5 + ["b"] * 4
inv = [1, 1, 0, 0, 0, 1, 0, 0, 0]
fl = [1, 0, 1, 0, 0, 0, 0, 0, 0]
R = group_rates(g, inv, fl)
assert np.isclose(R["a"]["flag_rate"], 0.4) and np.isclose(R["a"]["fpr"], 1 / 3), R["a"]
assert np.isclose(R["a"]["tpr"], 0.5) and np.isclose(R["a"]["precision"], 0.5), R["a"]
assert R["b"]["flag_rate"] == 0 and R["b"]["tpr"] == 0, R["b"]
assert np.isnan(R["b"]["precision"]), "nobody in b was flagged, so precision is undefined, not zero"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Is the gap real?
#
# Write `gap_interval(k1, n1, k2, n2)`: the difference `k1/n1 - k2/n2` and its 95% interval.
#
# The root is the typical error of the difference: both rates are partly luck, so their variances add. On the bell curve of week 5, 1.96 typical errors to each side hold 95 of 100 results:
#
# $$d \pm 1.96\sqrt{\frac{p_1(1-p_1)}{n_1} + \frac{p_2(1-p_2)}{n_2}}$$
#
# Return `(d, low, high)`. Then write `clear_gap(...)`, which is `True` when the interval does not contain 0.

# %%
def gap_interval(k1, n1, k2, n2):
    ### BEGIN SOLUTION
    p1, p2 = k1 / n1, k2 / n2
    half = 1.96 * np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return p1 - p2, p1 - p2 - half, p1 - p2 + half
    ### END SOLUTION

def clear_gap(k1, n1, k2, n2):
    ### BEGIN SOLUTION
    _, low, high = gap_interval(k1, n1, k2, n2)
    return bool(low > 0 or high < 0)
    ### END SOLUTION

# %%
d, lo, hi = gap_interval(12, 40, 9, 40)
print(f"40 people per group: gap {d:+.3f}, interval [{lo:+.3f}, {hi:+.3f}]")
assert np.isclose(d, 0.075) and np.isclose((lo + hi) / 2, d)
assert clear_gap(12, 40, 9, 40) is False, "7.5 points on 40 people is within the noise"
assert clear_gap(1200, 4000, 900, 4000) is True, "the same gap on 4,000 people is not"
r = np.random.default_rng(0)
false_alarms = np.mean([clear_gap(r.binomial(500, 0.3), 500, r.binomial(500, 0.3), 500) for _ in range(4000)])
print(f"false alarms when there is no gap: {false_alarms:.1%}")
assert 0.035 < false_alarms < 0.065, "a 95% interval should be wrong about 5% of the time"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Why the criteria conflict
#
# Write `precision(p, tpr, fpr)` from the lesson's formula, for base rate `p`. Then write `fpr_for_precision(p, tpr, target)`: the false positive rate a group needs to reach the precision `target` with a given true positive rate.
#
# <details><summary>Hint</summary>
#
# Start from `target = p*tpr / (p*tpr + (1-p)*fpr)`. Multiply both sides by the denominator and solve for `fpr`: you get `p * tpr * (1 - target) / (target * (1 - p))`.
#
# </details>

# %%
def precision(p, tpr, fpr):
    ### BEGIN SOLUTION
    return p * tpr / (p * tpr + (1 - p) * fpr)
    ### END SOLUTION

def fpr_for_precision(p, tpr, target):
    ### BEGIN SOLUTION
    return p * tpr * (1 - target) / (target * (1 - p))
    ### END SOLUTION

# %%
assert np.isclose(precision(0.1, 0.8, 0.1), 0.08 / 0.17), "the lesson's example for the 10% group"
assert np.isclose(precision(0.3, 0.8, 0.1), 0.24 / 0.31), "and for the 30% group"
for p in (0.05, 0.2, 0.5):
    assert np.isclose(precision(p, 0.7, fpr_for_precision(p, 0.7, 0.6)), 0.6), "putting the answer back in should give the target"
need = {p: fpr_for_precision(p, 0.8, 0.7) for p in (0.1, 0.3)}
print("false positive rate that gives 70% precision:", {p: round(v, 3) for p, v in need.items()})
assert need[0.3] > 3 * need[0.1], "for equal precision, valid claims in the high base-rate group are wrongly flagged far more often"
print("✓ Exercise 5")

# %% [markdown]
# The last line is the conflict in numbers. Equal precision here means that an honest customer in one group is wrongly flagged almost four times as often as in the other.
#
# ## Exercise 6 · The exposure of a canary
#
# You have the model's score (log-probability) for every candidate secret, and you know which one was planted. Write `exposure(scores, planted)` returning `(rank, bits)`: the rank is 1 plus the number of candidates with a **strictly higher** score, and the bits are $\log_2(\text{number of candidates}) - \log_2(\text{rank})$.
#
# Then write `leaks(all_scores, planted, limit)`: for several canaries (a list of score arrays and a list of positions), return the positions in the list whose exposure is at least `limit` bits. This is the check that would stop a release.
#
# The lesson's `exposure` takes a model and a name. This one takes the scores and the position of the planted secret.

# %%
def exposure(scores, planted):
    scores = np.asarray(scores)
    ### BEGIN SOLUTION
    rank = 1 + int((scores > scores[planted]).sum())
    return rank, float(np.log2(len(scores)) - np.log2(rank))
    ### END SOLUTION

def leaks(all_scores, planted, limit):
    ### BEGIN SOLUTION
    return [i for i, (s, p) in enumerate(zip(all_scores, planted)) if exposure(s, p)[1] >= limit]
    ### END SOLUTION

# %%
s = np.array([-3.0, -1.0, -2.0, -9.0])
assert exposure(s, 1) == (1, 2.0), "first of four candidates is 2 bits"
assert exposure(s, 3) == (4, 0.0), "last place is 0 bits"
r = np.random.default_rng(0)
clean = [exposure(r.normal(size=1024), 5)[1] for _ in range(3000)]
print(f"a model that knows nothing: average {np.mean(clean):.2f} bits, {np.mean(np.array(clean) >= 7):.1%} reach 7 bits by luck")
assert 1.2 < np.mean(clean) < 1.7
sets = [r.normal(size=1024) for _ in range(3)]; sets[1][7] = 9.0; sets[0][7] = -9.0; sets[2][7] = 0.0
assert leaks(sets, [7, 7, 7], 7) == [1], "only the second canary was memorized"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · What would have helped?
#
# An incident log is a list of dictionaries with `rate` (people affected per hour), `detect` and `contain` (hours). Exposure is `rate * (detect + contain)`. An improvement is described by three numbers:
#
# - `max_detect`: no incident goes undetected longer than this,
# - `contain_factor`: containment times are multiplied by this,
# - `rollout`: the rate is multiplied by this share, because new versions reach only part of the traffic at first.
#
# Write `total_exposure(log, max_detect=inf, contain_factor=1, rollout=1)`, and `best(log, options)`, where `options` maps a name to a dictionary of those arguments. Return the name with the lowest total exposure.

# %%
def total_exposure(log, max_detect=np.inf, contain_factor=1.0, rollout=1.0):
    ### BEGIN SOLUTION
    return sum(x["rate"] * rollout * (min(x["detect"], max_detect) + x["contain"] * contain_factor) for x in log)
    ### END SOLUTION

def best(log, options):
    ### BEGIN SOLUTION
    return min(options, key=lambda k: total_exposure(log, **options[k]))
    ### END SOLUTION

# %%
log = [{"rate": 200, "detect": 5.5, "contain": 0.5}, {"rate": 50, "detect": 20, "contain": 1}, {"rate": 1000, "detect": 0.1, "contain": 0.4}]
assert np.isclose(total_exposure(log), 1200 + 1050 + 500)
assert np.isclose(total_exposure(log, max_detect=1), 200 * 1.5 + 50 * 2 + 1000 * 0.5), "a faster alert must not slow down incidents that were already caught sooner"
options = {"faster fixes": {"contain_factor": 0.5}, "alert within an hour": {"max_detect": 1}, "half rollout": {"rollout": 0.5}}
for k, v in options.items():
    print(f"{k:22s} {total_exposure(log, **v):7.0f} of {total_exposure(log):.0f}")
assert best(log, options) == "alert within an hour"
assert best(log[2:], options) in ("half rollout", "faster fixes"), "for a log of quickly detected incidents, detection is not the bottleneck"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write a few sentences for each, then compare with the solutions notebook.
#
# **A.** Harbor's review tool wrongly flags 5% of valid claims in both groups. A flag in group A is right 40% of the time, in group B 75%. A manager says "the tool is biased against group A". An engineer says "the error rates are equal, so it is fair". Who is right?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Both describe the same numbers and use different definitions. With different base rates, equal error rates and equal precision cannot hold together, so one of them had to differ. The question to settle is which error hurts whom. If a flag costs an honest customer a week of waiting, equal false positive rates protect honest people equally. But reviewers who see that most flags in group A are wrong may stop taking them seriously, or people may read a flag as an accusation, and that deserves attention too. The team should pick a criterion for this decision, write down why, and check whether the base rates themselves come from uneven checking in the past.
# <!-- END SOLUTION -->
#
# **B.** A customer asks you to delete all their data. List the places where Harbor may hold it, and say which is hardest.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The customer database, chat logs, traces, the search index and its older copies, caches, backups, evaluation sets built from real chats, labeling tools, the provider's logs, and training sets. The hardest is a model that was already tuned on the data: single examples cannot be reliably removed from weights, so in practice you remove them from the training set and retrain on schedule. This is the best argument for redacting before training and for recording which data went into which version. What the law requires in detail depends on the place, so ask.
# <!-- END SOLUTION -->
#
# **C.** You may add one sentence to Harbor's chat window to help people trust it the right amount. Which one, and where?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** One good choice, shown before the first message: "I am an AI assistant and can make mistakes; each answer shows the page it comes from, and you can ask for a person at any time." It says what the system is, gives a way to check, and offers a way out. A warning such as "answers may be inaccurate" on its own does little, because it does not tell people what to do. Whatever you choose, test it: watch whether people open the sources and find the way to a person.
# <!-- END SOLUTION -->
