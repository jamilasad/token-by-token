# %% [markdown]
# # Industry week 47 · Practice: fine-tuning decisions and data flywheels
#
# Seven exercises. In each one you write a piece of the decision yourself.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import numpy as np

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

# %% [markdown]
# ## Exercise 1 · Agreement beyond chance
#
# Write `kappa(a, b)` for two arrays of labels. $p_{\text{agree}}$ is the share of equal entries, $p_{\text{chance}}$ is the sum over labels of the product of the two annotators' shares for that label, and
#
# $$\kappa = \frac{p_{\text{agree}} - p_{\text{chance}}}{1 - p_{\text{chance}}}$$

# %%
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ### BEGIN SOLUTION
    agree = (a == b).mean()
    chance = sum((a == k).mean() * (b == k).mean() for k in np.union1d(a, b))
    return (agree - chance) / (1 - chance)
    ### END SOLUTION

# %%
assert np.isclose(kappa([0, 1, 2, 0], [0, 1, 2, 0]), 1.0), "perfect agreement is 1"
assert np.isclose(kappa([0, 0, 1, 1], [0, 1, 0, 1]), 0.0), "agreement at chance level is 0"
a = [0] * 90 + [1] * 10
b = [0] * 85 + [1] * 5 + [0] * 5 + [1] * 5
print("agreement", np.mean(np.array(a) == np.array(b)), " kappa", round(kappa(a, b), 2))
assert np.isclose(kappa(a, b), (0.90 - 0.82) / 0.18), "90% agreement can hide a modest kappa when one label dominates"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · A split without leakage
#
# Each example has a `time` and a `group` (one incident or conversation). Write `time_split(time, group, cutoff)`, returning two arrays of positions `train, test`:
#
# - an example belongs to the test set if its time is at or after `cutoff`;
# - an example before the cutoff belongs to training, **unless** its group also has a member at or after the cutoff. Such examples are left out of both.

# %%
def time_split(time, group, cutoff):
    time, group = np.asarray(time), np.asarray(group)
    ### BEGIN SOLUTION
    late = time >= cutoff
    crosses = np.isin(group, group[late])
    return np.where(~late & ~crosses)[0], np.where(late)[0]
    ### END SOLUTION

# %%
tr, te = time_split([1, 2, 3, 4, 5, 6], ["a", "b", "b", "c", "b", "d"], 4)
assert te.tolist() == [3, 4, 5], "everything from the cutoff on is test data"
assert tr.tolist() == [0], "group b crosses the cutoff, so its early members must not be trained on"
r = np.random.default_rng(0); T, G = r.random(500), r.integers(0, 60, 500)
tr, te = time_split(T, G, 0.95)
assert T[tr].max() < 0.95 <= T[te].min() and not set(G[tr]) & set(G[te]), "no shared groups, no time travel"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Fit a learning curve
#
# Write `fit_curve(n, acc)`, which returns `(a, b, c)` minimizing the squared error of $a - b\,n^{-c}$. Try each `c` in the grid `np.linspace(0.05, 2, 196)`; for a fixed `c` the formula is a straight line in $n^{-c}$, so `a` and `b` come from least squares.
#
# <details><summary>Hint</summary>
#
# Build a matrix with a column of ones and a column `-n ** -c`, and call `np.linalg.lstsq(A, acc, rcond=None)[0]`.
#
# </details>

# %%
def fit_curve(n, acc):
    n, acc = np.asarray(n, float), np.asarray(acc, float)
    ### BEGIN SOLUTION
    best = None
    for c in np.linspace(0.05, 2, 196):
        A = np.column_stack([np.ones(len(n)), -n ** -c])
        ab = np.linalg.lstsq(A, acc, rcond=None)[0]
        err = ((A @ ab - acc) ** 2).sum()
        if best is None or err < best[0]:
            best = (err, ab[0], ab[1], c)
    return best[1], best[2], best[3]
    ### END SOLUTION

# %%
n = np.array([50, 100, 200, 400, 800])
true = 0.90 - 1.5 * n ** -0.5
a, b, c = fit_curve(n, true)
assert np.allclose([a, b, c], [0.90, 1.5, 0.5], atol=0.02), f"on exact data the true numbers should come back, got {a:.3f}, {b:.3f}, {c:.3f}"
forecast = a - b * 3200.0 ** -c
assert abs(forecast - (0.90 - 1.5 * 3200 ** -0.5)) < 0.003
ceilings = [fit_curve(n, true + np.random.default_rng(s).normal(0, 0.01, 5))[0] for s in range(20)]
print(f"exact data: ceiling {a:.3f};  20 fits with one point of noise: from {min(ceilings):.3f} to {max(ceilings):.3f}")
print("✓ Exercise 3")

# %% [markdown]
# Very little noise moves the estimated ceiling a lot, sometimes to impossible values above 1. Extrapolate with care.
#
# ## Exercise 4 · Temperature scaling
#
# Write `fit_temperature(Z, y, grid)`. `Z` holds logits of shape `(n, classes)` and `y` the right classes. Return the temperature in `grid` with the lowest average negative log-likelihood of `softmax(Z / T)`.

# %%
def fit_temperature(Z, y, grid):
    ### BEGIN SOLUTION
    def nll(T):
        return -np.log(softmax(Z / T)[np.arange(len(y)), y] + 1e-12).mean()
    return min(grid, key=nll)
    ### END SOLUTION

# %%
r = np.random.default_rng(0)
honest = r.normal(0, 1.5, size=(8000, 4))
y = np.array([r.choice(4, p=p) for p in softmax(honest)])          # labels really follow these probabilities
grid = np.linspace(0.5, 5, 91)
assert abs(fit_temperature(honest, y, grid) - 1.0) <= 0.15, "honest logits need no correction"
boastful = 3 * honest
T = fit_temperature(boastful, y, grid)
assert abs(T - 3.0) <= 0.4, f"logits three times too large need a temperature near 3, got {T}"
assert (softmax(boastful / T).argmax(1) == softmax(boastful).argmax(1)).all()
print("temperature found:", round(float(T), 2))
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · The cheapest cascade that is good enough
#
# For each request you know the small model's confidence `conf`, whether the small model is right (`small_ok`, 0 or 1) and whether the large one is (`large_ok`). A request is escalated when `conf < t`. Every request costs `cs`, every escalated one costs `cl` more.
#
# Write `cascade(conf, small_ok, large_ok, t, cs, cl)` returning `(average cost, accuracy)`, and `best_threshold(..., thresholds, floor)`, returning the threshold with the lowest cost among those with accuracy of at least `floor`, or `None`.
#
# The lesson has a `cascade` function too. It is different: it takes other inputs and returns other values.

# %%
def cascade(conf, small_ok, large_ok, t, cs, cl):
    ### BEGIN SOLUTION
    up = conf < t
    return cs + up.mean() * cl, np.where(up, large_ok, small_ok).mean()
    ### END SOLUTION

def best_threshold(conf, small_ok, large_ok, cs, cl, thresholds, floor):
    ### BEGIN SOLUTION
    good = []
    for t in thresholds:
        cost, acc = cascade(conf, small_ok, large_ok, t, cs, cl)
        if acc >= floor:
            good.append((cost, t))
    return min(good)[1] if good else None
    ### END SOLUTION

# %%
conf = np.array([0.95, 0.9, 0.6, 0.5]); s_ok = np.array([1, 1, 0, 1]); l_ok = np.array([1, 0, 1, 1])
cost, acc = cascade(conf, s_ok, l_ok, 0.7, 1.0, 10.0)
assert np.isclose(cost, 1 + 0.5 * 10) and np.isclose(acc, 1.0), "two of four are escalated; everyone pays for the small model"
assert np.isclose(cascade(conf, s_ok, l_ok, 0.0, 1.0, 10.0)[0], 1.0), "threshold 0 escalates nothing"
r = np.random.default_rng(0); p = r.beta(5, 1.2, 20000)
s, l = (r.random(20000) < p).astype(int), (r.random(20000) < 0.96).astype(int)
ts = np.linspace(0, 1, 101)
t = best_threshold(p, s, l, 0.2, 4.0, ts, 0.93)
cost, acc = cascade(p, s, l, t, 0.2, 4.0)
print(f"threshold {t:.2f}: cost {cost:.2f}, accuracy {acc:.3f};  large model alone: 4.00, {l.mean():.3f}")
assert acc >= 0.93 and cost < 4.0
assert cascade(p, s, l, t - 0.01, 0.2, 4.0)[1] < 0.93, "a cheaper threshold would also have met the floor"
assert best_threshold(p, s, l, 0.2, 4.0, ts, 0.999) is None, "return None when the floor cannot be reached"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · A gate that looks at slices
#
# `new_ok` and `old_ok` say for each test case whether the new and the old model were right; `slices` names the slice of each case. Write `gate(new_ok, old_ok, slices, max_drop)`. It returns a sorted list of problems, empty if the new model may ship:
#
# - `"overall"` if the new accuracy is lower than the old one;
# - the name of every slice where the accuracy fell by **more than** `max_drop` (add `1e-9` to protect against rounding).
#
# The lesson's `gate` takes other inputs and returns another result. Write this one from the rules above.

# %%
def gate(new_ok, old_ok, slices, max_drop):
    new_ok, old_ok, slices = np.asarray(new_ok, float), np.asarray(old_ok, float), np.asarray(slices)
    ### BEGIN SOLUTION
    problems = ["overall"] if new_ok.mean() < old_ok.mean() else []
    for s in np.unique(slices):
        m = slices == s
        if new_ok[m].mean() < old_ok[m].mean() - max_drop - 1e-9:
            problems.append(str(s))
    return sorted(problems)
    ### END SOLUTION

# %%
sl = ["refund"] * 80 + ["address"] * 20
old = [1] * 60 + [0] * 20 + [1] * 18 + [0] * 2
better_but = [1] * 72 + [0] * 8 + [1] * 12 + [0] * 8
assert np.mean(better_but) > np.mean(old), "this candidate is better on average"
assert gate(better_but, old, sl, 0.05) == ["address"], "the average hides a loss on a small slice"
assert gate(old, old, sl, 0.0) == [], "an identical model may ship"
assert gate([0] * 100, old, sl, 0.05) == ["address", "overall", "refund"]
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Break-even against a falling price
#
# Tuning costs `F` once and `U` a month. You serve `N` thousand requests a month. The hosted model costs `before` dollars per thousand in month 1 and its price is multiplied by `keep` every month after that (`keep = 0.97` means it falls by 3 percent a month). Your own model costs `after` per thousand.
#
# Write `break_even_month(F, U, N, before, after, keep, horizon=60)`: the first whole month (1, 2, …) at whose end your total spend is at most the hosted total, or `None` within the horizon.

# %%
def break_even_month(F, U, N, before, after, keep, horizon=60):
    ### BEGIN SOLUTION
    hosted, own, price = 0.0, F, before
    for m in range(1, horizon + 1):
        hosted += N * price
        own += N * after + U
        price *= keep
        if own <= hosted + 1e-9:
            return m
    return None
    ### END SOLUTION

# %%
assert break_even_month(12000, 600, 500, 4.0, 0.4, 1.0) == 10, "the lesson's example"
assert break_even_month(12000, 600, 100, 4.0, 0.4, 1.0) is None, "at low volume the upkeep eats the saving"
months = {k: break_even_month(12000, 600, 500, 4.0, 0.4, k) for k in (1.0, 0.99, 0.97, 0.94)}
print("break-even month by monthly price factor:", months)
assert months[0.97] is None or months[0.97] > 10, "a falling hosted price can only delay the break-even"
assert months[0.94] is None
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write a few sentences for each, then compare with the solutions notebook.
#
# **A.** A support team wants the assistant to (1) always answer in the company's friendly two-paragraph style, and (2) quote the current opening hours of 40 branches. Which tool for which part, and why?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The style is a consistent behavior. Try a prompt with two or three examples first; if it drifts, fine-tune on a few hundred checked answers. The opening hours are changing facts, so they belong in a table that the system looks up. Tuning on them would mix up branches and be wrong after the next change. The two parts combine without trouble.
# <!-- END SOLUTION -->
#
# **B.** Your weak labels come from "the user did not complain within a day". Name two ways this misleads, and a cheap check.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Many people with a wrong answer give up in silence, so errors look like successes. And complaining differs between groups: some users, languages or customers report more than others, so the model would look worse for the people who speak up. Check it by having people label a random sample of a few hundred conversations and computing the share of "no complaint" cases that were really right, per group.
# <!-- END SOLUTION -->
#
# **C.** Six months after launch, the provider releases a new general model that matches your tuned model with a prompt, at the same price. What do you keep, and what do you drop?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Run both through the same time-based test and gate. If the general model passes, drop the weights and with them the upkeep. Keep the labeled data, the labeling guide, the test set, the gate and the monitoring: they are what let you make this comparison in a day, and they are what you need for the next decision.
# <!-- END SOLUTION -->
