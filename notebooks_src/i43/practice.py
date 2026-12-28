# %% [markdown]
# # Industry week 43 · Practice: evaluation you can defend
#
# Seven exercises, from redaction to an A/B decision.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import hashlib
import math
import re
import numpy as np

# %% [markdown]
# ## Exercise 1 · Redact, but keep the structure
#
# When a person mentions the same email twice, a labeler needs to see that it is the same one. Write `redact(text)`, which replaces each **distinct** email address with `[EMAIL_1]`, `[EMAIL_2]`, … in order of first appearance. Addresses that differ only in capital letters count as the same.
#
# The lesson's `redact` writes `[EMAIL]` without a number. Here each address gets a number.
#
# <details><summary>Hint</summary>
#
# `EMAIL.sub` accepts a function that receives the match and returns the replacement. Keep a dictionary from the lower-case address to its number.
#
# </details>

# %%
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.\w+\b")

def redact(text):
    ### BEGIN SOLUTION
    seen = {}
    def replace(match):
        key = match.group(0).lower()
        seen.setdefault(key, len(seen) + 1)
        return f"[EMAIL_{seen[key]}]"
    return EMAIL.sub(replace, text)
    ### END SOLUTION

# %%
assert redact("no address here") == "no address here", "text without an email must not change"
got = redact("From ann@a.com to bob@b.org, copy Ann@A.com")
assert got == "From [EMAIL_1] to [EMAIL_2], copy [EMAIL_1]", f"got {got!r}"
assert redact("x@y.com") == redact("p@q.com") == "[EMAIL_1]", "numbering must start again for each text"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · One number from a stratified set
#
# `cases` is a list of `(slice_name, passed)`. `traffic` maps each slice name to its share of real traffic (the shares sum to 1). Return the traffic-weighted pass rate. If a slice in `traffic` has no cases, raise a `ValueError`: a missing slice must not be ignored silently.

# %%
def weighted_pass_rate(cases, traffic):
    ### BEGIN SOLUTION
    total = 0.0
    for name, share in traffic.items():
        results = [passed for s, passed in cases if s == name]
        if not results:
            raise ValueError(f"no cases for slice {name!r}")
        total += share * sum(results) / len(results)
    return total
    ### END SOLUTION

# %%
cases = [("common", True)] * 95 + [("common", False)] * 5 + [("safety", True)] * 70 + [("safety", False)] * 30
assert np.isclose(weighted_pass_rate(cases, {"common": 0.95, "safety": 0.05}), 0.9375), "0.95 * 0.95 + 0.05 * 0.70"
assert np.isclose(weighted_pass_rate(cases, {"common": 0.5, "safety": 0.5}), 0.825), "with equal shares it is the plain average of the two rates"
try:
    weighted_pass_rate(cases, {"common": 0.9, "safety": 0.05, "returns": 0.05}); raise AssertionError("a slice without cases must raise ValueError")
except ValueError:
    pass
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Kappa
#
# Write Cohen's kappa for two lists of labels that may have **more than two** categories. Chance agreement is the sum over categories of (share given by `a`) × (share given by `b`). If chance agreement is 1, return 0.
#
# The lesson's `kappa` works only for pass and fail. Do not copy it here.

# %%
def kappa(a, b):
    ### BEGIN SOLUTION
    a, b = np.asarray(a), np.asarray(b)
    observed = (a == b).mean()
    chance = sum((a == c).mean() * (b == c).mean() for c in set(a.tolist()) | set(b.tolist()))
    return 0.0 if np.isclose(chance, 1) else (observed - chance) / (1 - chance)
    ### END SOLUTION

# %%
ann = ["pass"] * 150 + ["fail"] * 50
ben = ["pass"] * 130 + ["fail"] * 20 + ["fail"] * 40 + ["pass"] * 10
assert np.isclose(kappa(ann, ben), 0.625), f"the lesson's example should give 0.625, got {kappa(ann, ben)}"
assert np.isclose(kappa(["x", "y", "z"], ["x", "y", "z"]), 1.0), "identical labels give 1"
assert np.isclose(kappa(["p"] * 10, ["p"] * 9 + ["f"]), 0.0), "a labeler who always says the same earns 0"
rng = np.random.default_rng(0)
assert abs(kappa(rng.integers(0, 3, 20000), rng.integers(0, 3, 20000))) < 0.02, "independent random labels should be near 0"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · A release gate
#
# Write `gate(old, new, critical, max_broken)`. `old` and `new` map case names to `True` (pass) or `False`, and `critical` is a set of case names. Return a dict:
#
# - `"fixed"` and `"broken"`: sorted lists of case names that flipped. Compare only cases present in both runs;
# - `"ship"`: `True` only if no critical case fails in `new`, at most `max_broken` cases broke, and `new` passes at least as many of the shared cases as `old`.

# %%
def gate(old, new, critical, max_broken=1):
    ### BEGIN SOLUTION
    shared = set(old) & set(new)
    fixed = sorted(c for c in shared if new[c] and not old[c])
    broken = sorted(c for c in shared if old[c] and not new[c])
    critical_ok = all(new[c] for c in critical if c in new)
    ship = critical_ok and len(broken) <= max_broken and len(fixed) >= len(broken)
    return {"fixed": fixed, "broken": broken, "ship": ship}
    ### END SOLUTION

# %%
old = {"a": True, "b": False, "c": True, "d": False}
g = gate(old, {"a": True, "b": True, "c": True, "d": True}, {"a"})
assert g == {"fixed": ["b", "d"], "broken": [], "ship": True}, f"two fixes and nothing broken should ship, got {g}"
g = gate(old, {"a": False, "b": True, "c": True, "d": True}, {"a"})
assert g["broken"] == ["a"] and g["ship"] is False, "a failing critical case blocks, even when the total rises"
assert gate(old, {"a": False, "b": False, "c": True, "d": False}, set())["ship"] is False, "fewer passes than before must not ship"
assert gate(old, {"a": False, "b": True, "c": False, "d": True}, set())["ship"] is False, "two broken cases exceed max_broken = 1"
g = gate(old, {**old, "new case": False}, set())
assert g["ship"] is True and g["broken"] == [], "a new failing case is not a regression"
assert gate(old, {**old, "new case": False}, {"new case"})["ship"] is False, "but a new critical case must pass"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Correct the judge, with an interval
#
# Write `judge_study(human, verdict, m, N, rng, rounds)`:
#
# - `human` and `verdict` are Boolean arrays for the calibration answers. `m` is the judge's pass rate on `N` production answers.
# - Return `(estimate, low, high)`: the corrected pass rate, clipped to the range 0 to 1, and a 95% bootstrap interval.
# - In each round, resample the calibration answers with replacement (the same indices for both arrays), and draw a new measured rate as `rng.binomial(N, m) / N`.
#
# <details><summary>Hint</summary>
#
# Write an inner function that takes `(h, v, m)` and returns the clipped corrected rate. Sensitivity is `v[h].mean()`, and specificity is `1 - v[~h].mean()`.
#
# </details>

# %%
def judge_study(human, verdict, m, N, rng, rounds=1000):
    ### BEGIN SOLUTION
    def fix(h, v, rate):
        sens, spec = v[h].mean(), 1 - v[~h].mean()
        return float(np.clip((rate + spec - 1) / (sens + spec - 1), 0, 1))
    draws = []
    for _ in range(rounds):
        i = rng.integers(0, len(human), len(human))
        draws.append(fix(human[i], verdict[i], rng.binomial(N, m) / N))
    low, high = np.percentile(draws, [2.5, 97.5])
    return fix(human, verdict, m), low, high
    ### END SOLUTION

# %%
human = np.array([1] * 200 + [0] * 100, bool)
verdict = np.array([1] * 180 + [0] * 20 + [1] * 20 + [0] * 80, bool)   # sensitivity 0.9, specificity 0.8
est, lo, hi = judge_study(human, verdict, 0.55, 5000, np.random.default_rng(0))
assert np.isclose(est, 0.5), f"(0.55 + 0.8 - 1) / (0.9 + 0.8 - 1) = 0.5, got {est:.3f}"
assert lo < est < hi and 0.05 < hi - lo < 0.25, f"the interval looks wrong: {lo:.3f} to {hi:.3f}"
big_h, big_v = np.tile(human, 10), np.tile(verdict, 10)
_, lo2, hi2 = judge_study(big_h, big_v, 0.55, 5000, np.random.default_rng(0))
assert hi2 - lo2 < 0.6 * (hi - lo), "ten times as many human labels should narrow the interval a lot"
print(f"✓ Exercise 5   {est:.2f} with interval {lo:.2f} to {hi:.2f};  with 10 times the labels: {lo2:.2f} to {hi2:.2f}")

# %% [markdown]
# ## Exercise 6 · Plan and assign an A/B test
#
# Write two functions.
#
# - `days_needed(p_a, p_b, users_per_day)`: how many whole days until **both** groups have enough new users for 80% power at the 5% level? Users are split evenly between the groups. Use $n = 7.849\,[p_A(1-p_A) + p_B(1-p_B)]/(p_B - p_A)^2$ per group.
# - `assign(user_id, experiment)`: return `"A"` or `"B"`. The same user must always get the same group in the same experiment, about half of the users should be in each, and different experiments must split users independently. Use `hashlib.sha256` on a string that contains both arguments. Do not use Python's built-in `hash`, which gives different values for strings in each run.
#
# <details><summary>Hint</summary>
#
# `int(hashlib.sha256(text.encode()).hexdigest(), 16) % 2` is a fair and repeatable coin toss for `text`.
#
# </details>

# %%
def days_needed(p_a, p_b, users_per_day):
    ### BEGIN SOLUTION
    n = 7.849 * (p_a * (1 - p_a) + p_b * (1 - p_b)) / (p_b - p_a) ** 2
    return math.ceil(2 * n / users_per_day)
    ### END SOLUTION

def assign(user_id, experiment):
    ### BEGIN SOLUTION
    digest = hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()
    return "AB"[int(digest, 16) % 2]
    ### END SOLUTION

# %%
assert days_needed(0.60, 0.63, 1000) == 9, "about 4,130 per group, 8,260 in all, at 1,000 per day"
assert days_needed(0.60, 0.61, 1000) > 8 * days_needed(0.60, 0.63, 1000), "a third of the lift needs about nine times the users"
groups = [assign(u, "prompt-v7") for u in range(10_000)]
assert groups == [assign(u, "prompt-v7") for u in range(10_000)], "assignment must be repeatable"
share = groups.count("A") / 10_000
assert 0.47 < share < 0.53, f"about half should be in A, got {share:.2f}"
both = np.mean([a == assign(u, "new-model") for u, a in enumerate(groups)])
assert 0.47 < both < 0.53, f"two experiments should split users independently, they agree for {both:.0%}"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · A limit for weekly looks
#
# A small open task. Your team insists on looking at the test at the end of each of **6 weeks**, and stopping when the result is convincing. Find a limit $c$ for the z-score, to be used at every look, so that a test of two identical versions declares a winner in at most 5% of cases.
#
# Fill in `false_alarm_rate(c, looks, rng, trials)`. For identical versions, the z-score at look $k$ behaves like the sum of $k$ independent standard normal numbers divided by $\sqrt{k}$. Then set `my_limit` to a value with two decimals, as small as you can justify.
#
# <details><summary>Hint</summary>
#
# `steps = rng.normal(size=(trials, looks))`, then `steps.cumsum(axis=1) / np.sqrt(np.arange(1, looks + 1))`. A test raises a false alarm if the largest absolute value in its row exceeds `c`. Try values between 2.2 and 2.8.
#
# </details>

# %%
def false_alarm_rate(c, looks, rng, trials=100_000):
    ### BEGIN SOLUTION
    z = rng.normal(size=(trials, looks)).cumsum(axis=1) / np.sqrt(np.arange(1, looks + 1))
    return float((np.abs(z).max(axis=1) > c).mean())
    ### END SOLUTION

### BEGIN SOLUTION
my_limit = 2.46
### END SOLUTION

# %%
rng = np.random.default_rng(1)
assert abs(false_alarm_rate(1.96, 1, rng) - 0.05) < 0.005, "one look at 1.96 should give 5%"
usual = false_alarm_rate(1.96, 6, rng)
assert 0.13 < usual < 0.18, f"six looks at 1.96 should give roughly 15%, got {usual:.1%}"
mine = false_alarm_rate(my_limit, 6, rng, 400_000)
print(f"limit 1.96: {usual:.1%} false winners      limit {my_limit}: {mine:.1%}")
assert mine <= 0.0515, "too many false winners: raise the limit"
assert mine >= 0.045, "safe, but stricter than it needs to be: lower the limit"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A judge has sensitivity 0.9 and specificity 0.9. Version A measures 0.82 and version B measures 0.86. Is the true difference larger or smaller than 4 points, and does the judge's error change which version looks better?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The measured rate changes by $s_1 + s_0 - 1 = 0.8$ for each unit of true change, so a true difference of $0.04 / 0.8 = 5$ points appears as 4. The order stays the same, because the same straight line with a positive slope applies to both. That holds only if the judge errs at the same rates on both versions. If it prefers the style of one of them, even the order can be wrong.
# <!-- END SOLUTION -->
#
# **B.** After launch, thumbs-up votes rise from 70% to 78%, while the number of votes falls by half. A colleague wants to celebrate. What else could explain it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The share is computed among people who vote, and that group may have changed: unhappy users may have stopped voting, or left. Look at the number of negative votes per conversation, at repeated questions, escalations and retention, and read a random sample of conversations without a vote.
# <!-- END SOLUTION -->
#
# **C.** Your evaluation set has reached 99% for three months. Name two different things this could mean and what you would do.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The product may be very good on what the set covers, or the set may be stale: too easy, too familiar to the people tuning the prompt, or no longer like the traffic. Draw fresh cases from recent requests and low ratings, label them, and compare the pass rate on the new cases with the old. A large gap means the set needs renewing. Keep the old cases as a guard against regressions.
# <!-- END SOLUTION -->
