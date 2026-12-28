# %% [markdown]
# # Research week 41 · Practice: running experiments you can defend
#
# Seven exercises. You write the small tools of a careful experimenter, catch a planted leak, and finish by designing and running a study of your own.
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
from dataclasses import dataclass, asdict, replace

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

# %% [markdown]
# ## Exercise 1 · Summarize a set of seeds
#
# Write `summarize(scores)` that returns a tuple `(mean, sd, sem)`:
#
# - `sd` is the **sample** standard deviation (divide by $n-1$): how much one run differs from another.
# - `sem` is the standard error of the mean, $\text{sd}/\sqrt{n}$: how far the average itself is likely to be off.
#
# <details><summary>Hint</summary>
#
# NumPy's `std` divides by $n$ unless you pass `ddof=1`.
#
# </details>

# %%
def summarize(scores):
    ### BEGIN SOLUTION
    a = np.asarray(scores, dtype=float)
    sd = a.std(ddof=1)
    return a.mean(), sd, sd / np.sqrt(len(a))
    ### END SOLUTION

# %%
m, sd, sem = summarize([0.80, 0.84, 0.88, 0.92])
assert np.isclose(m, 0.86), "the mean is wrong"
assert not np.isclose(sd, np.std([0.80, 0.84, 0.88, 0.92])), "you divided by n: use the sample standard deviation"
assert np.isclose(sd, 0.0516398, atol=1e-6), f"unexpected standard deviation {sd}"
assert np.isclose(sem, sd / 2), "with 4 scores the standard error is sd / 2"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · A paired bootstrap interval
#
# `a[i]` and `b[i]` are the scores of two methods with the same seed. Write `paired_bootstrap(a, b, n_boot, rng)` that returns `(mean_difference, low, high)` for `a - b`, where `low` and `high` are the 2.5th and 97.5th percentiles of the resampled means.
#
# Resample **seeds**, that is, whole pairs. Never resample `a` and `b` separately.
#
# <details><summary>Hint</summary>
#
# Take the differences first. Then draw indices with `rng.integers(0, n, size=(n_boot, n))` and average each row of `d[idx]`.
#
# </details>

# %%
def paired_bootstrap(a, b, n_boot, rng):
    ### BEGIN SOLUTION
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return d.mean(), low, high
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
luck = rng.normal(0, 0.05, size=10)                       # shared by both methods: the seed's luck
a = 0.82 + luck + rng.normal(0, 0.005, size=10)
b = 0.80 + luck + rng.normal(0, 0.005, size=10)
diff, low, high = paired_bootstrap(a, b, 5000, np.random.default_rng(1))
assert np.isclose(diff, (a - b).mean()), "the first value should be the mean of a - b"
assert low < diff < high, "the interval should contain the observed mean"
assert high - low < 0.02, "the interval is too wide: did you resample a and b separately instead of as pairs?"
assert low > 0, "with the shared luck cancelled, the interval should lie above zero"
print(f"✓ Exercise 2   difference {diff:.3f}, interval [{low:.3f}, {high:.3f}], although single methods vary by {a.std(ddof=1):.3f}")

# %% [markdown]
# ## Exercise 3 · How often does the worse method win?
#
# Method A is truly better than method B by `effect`. Each run of either method adds independent normal noise with standard deviation `noise`. You run `n` seeds of each and declare the winner by comparing averages.
#
# Write `wrong_winner_rate(effect, noise, n, trials, rng)`: the fraction of simulated experiments in which B's average beats A's.

# %%
def wrong_winner_rate(effect, noise, n, trials, rng):
    ### BEGIN SOLUTION
    a = effect + rng.normal(0, noise, size=(trials, n))
    b = rng.normal(0, noise, size=(trials, n))
    return float((b.mean(axis=1) > a.mean(axis=1)).mean())
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
rates = {n: wrong_winner_rate(0.01, 0.02, n, 20_000, rng) for n in [1, 3, 10, 30]}
print({n: round(r, 3) for n, r in rates.items()})
assert abs(wrong_winner_rate(0.0, 0.02, 5, 20_000, rng) - 0.5) < 0.02, "with no true effect the winner is a coin flip"
assert abs(rates[1] - 0.362) < 0.02, "for n=1 the gap has noise 0.02*sqrt(2), so the worse method wins about 36% of the time"
assert rates[1] > rates[3] > rates[10] > rates[30], "more seeds should give fewer mistakes"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · The garden of forking paths
#
# You try `k` variants of a method. In truth **none of them does anything**: every variant has the same true accuracy `p`. Each is scored on the same number of test questions, `n_test`, so each measured accuracy is a binomial count divided by `n_test`.
#
# Write `best_of_k(k, p, n_test, trials, rng)` that returns two averages over many repetitions:
#
# 1. `reported`: the highest of the `k` test accuracies,
# 2. `fresh`: the accuracy of that same chosen variant on a **new** test set of the same size.
#
# <details><summary>Hint</summary>
#
# `rng.binomial(n_test, p, size=(trials, k)) / n_test` gives all the test scores at once. The chosen variant has true accuracy `p` like every other, so its fresh score is one more binomial draw per trial.
#
# </details>

# %%
def best_of_k(k, p, n_test, trials, rng):
    ### BEGIN SOLUTION
    scores = rng.binomial(n_test, p, size=(trials, k)) / n_test
    fresh = rng.binomial(n_test, p, size=trials) / n_test
    return scores.max(axis=1).mean(), fresh.mean()
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
for k in [1, 5, 20, 100]:
    rep, fresh = best_of_k(k, 0.7, 200, 4000, rng)
    print(f"k = {k:>3}   reported {rep:.3f}   on fresh data {fresh:.3f}   inflation {rep - fresh:+.3f}")
rep1, fresh1 = best_of_k(1, 0.7, 200, 4000, rng)
rep20, fresh20 = best_of_k(20, 0.7, 200, 4000, rng)
assert abs(rep1 - 0.7) < 0.005 and abs(fresh1 - 0.7) < 0.005, "with one variant there is nothing to select, so no inflation"
assert abs(fresh20 - 0.7) < 0.005, "the fresh score should be back at the true accuracy"
assert 0.045 < rep20 - fresh20 < 0.075, "with 20 useless variants, the best should look about 6 points better than it is"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Find the leak
#
# A colleague shows you a classifier that reaches high test accuracy. The strange part: the labels in this dataset are **coin flips**. Nothing can predict them, so an honest test accuracy is about 0.5.
#
# Read their pipeline below. It has one bug. The bug causes a **leak**: information from the test set gets into the training set.

# %%
def nearest_neighbor_accuracy(train_x, train_y, test_x, test_y):
    """Predict the label of the training sequence that agrees in the most positions."""
    agree = (test_x[:, None, :] == train_x[None, :, :]).sum(-1)
    return float((train_y[agree.argmax(1)] == test_y).mean())

def colleague_pipeline(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 10, size=(400, 12))               # 400 different sequences of 12 tokens
    y = rng.integers(0, 2, size=400)                      # labels are coin flips
    extra = rng.integers(0, 400, size=800)                # "we were short of data, so we oversampled"
    x, y = np.concatenate([x, x[extra]]), np.concatenate([y, y[extra]])
    order = rng.permutation(len(x))
    x, y = x[order], y[order]
    cut = int(0.8 * len(x))
    return x[:cut], y[:cut], x[cut:], y[cut:]

data = colleague_pipeline()
print("test accuracy of the colleague's pipeline:", round(nearest_neighbor_accuracy(*data), 3))

# %% [markdown]
# Write two functions.
#
# - `overlap_fraction(train_x, test_x)`: the fraction of test rows that also appear, exactly, in the training set.
# - `clean_split(x, y, frac, rng)`: remove exact duplicate rows first, then shuffle, then split. Return `train_x, train_y, test_x, test_y`.
#
# <details><summary>Hint</summary>
#
# Turn rows into tuples to put them in a `set`. For duplicates, `np.unique(x, axis=0, return_index=True)` gives the index of the first copy of every distinct row.
#
# </details>

# %%
def overlap_fraction(train_x, test_x):
    ### BEGIN SOLUTION
    seen = {tuple(row) for row in train_x.tolist()}
    return float(np.mean([tuple(row) in seen for row in test_x.tolist()]))
    ### END SOLUTION

def clean_split(x, y, frac, rng):
    ### BEGIN SOLUTION
    _, first = np.unique(x, axis=0, return_index=True)
    order = rng.permutation(first)
    cut = int(frac * len(order))
    train, test = order[:cut], order[cut:]
    return x[train], y[train], x[test], y[test]
    ### END SOLUTION

# %%
tx, ty, sx, sy = data
leak = overlap_fraction(tx, sx)
print(f"test rows already in the training set: {leak:.0%}")
assert leak > 0.8, "most test rows are copies of training rows: check your comparison"
all_x, all_y = np.concatenate([tx, sx]), np.concatenate([ty, sy])
clean = [clean_split(all_x, all_y, 0.8, np.random.default_rng(s)) for s in range(20)]
assert all(overlap_fraction(c[0], c[2]) == 0 for c in clean), "the clean split still shares rows"
assert len(clean[0][0]) + len(clean[0][2]) == 400, "after removing duplicates there should be 400 rows"
honest = np.mean([nearest_neighbor_accuracy(*c) for c in clean])
print(f"accuracy after the fix, averaged over 20 splits: {honest:.3f}")
assert abs(honest - 0.5) < 0.05, "coin-flip labels should be unpredictable once the leak is gone"
print("✓ Exercise 5   split first, oversample second (and only the training part)")

# %% [markdown]
# ## The experiment runner
#
# The next two exercises use a shorter runner than the lesson notebook, with some other settings. It trains `len(seeds)` tiny pre-norm transformers side by side to sort 8 digits, and returns one test accuracy per seed. Read the `Config`: those are the knobs you can study.

# %%
VOCAB, LENGTH = 10, 8

@dataclass(frozen=True)
class Config:
    layers: int = 2
    width: int = 16
    heads: int = 2
    mlp: bool = True
    positions: bool = True        # add position embeddings?
    lr: float = 0.01
    steps: int = 150
    batch: int = 16

def run(cfg, seeds):
    R, D, H, L = len(seeds), cfg.width, cfg.heads, cfg.layers
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    new = lambda a, b, std: torch.stack([torch.randn(a, b, generator=g) * std for g in gens]).requires_grad_(True)
    p = {"emb": new(VOCAB, D, 1.0), "pos": new(LENGTH, D, 1.0), "out": new(D, VOCAB, D ** -0.5)}
    for l in range(L):
        for n in "qkvo":
            p[f"{n}{l}"] = new(D, D, D ** -0.5)
        if cfg.mlp:
            p[f"up{l}"], p[f"down{l}"] = new(D, 4 * D, D ** -0.5), new(4 * D, D, (4 * D) ** -0.5)

    def forward(x):
        B = x.shape[1]
        h = p["emb"][torch.arange(R)[:, None, None], x]
        if cfg.positions:
            h = h + p["pos"][:, None]
        h = h.reshape(R, B * LENGTH, D)
        norm = lambda z: F.layer_norm(z, (D,))
        for l in range(L):
            z = norm(h)
            split = lambda n: (z @ p[f"{n}{l}"]).view(R * B, LENGTH, H, D // H).transpose(1, 2)
            mixed = F.scaled_dot_product_attention(split("q"), split("k"), split("v"))
            h = h + mixed.transpose(1, 2).reshape(R, B * LENGTH, D) @ p[f"o{l}"]
            if cfg.mlp:
                h = h + F.relu(norm(h) @ p[f"up{l}"]) @ p[f"down{l}"]
        return (norm(h) @ p["out"]).view(R, B, LENGTH, VOCAB)

    used = [t for n, t in p.items() if n != "pos" or cfg.positions]
    opt = torch.optim.Adam(used, lr=cfg.lr)
    data = [torch.randint(0, VOCAB, (cfg.steps, cfg.batch, LENGTH), generator=torch.Generator().manual_seed(1000 + s)) for s in seeds]
    data = torch.stack(data, dim=1)
    for step in range(cfg.steps):
        x = data[step]
        loss = F.cross_entropy(forward(x).reshape(-1, VOCAB), x.sort(-1).values.reshape(-1), reduction="sum") / (cfg.batch * LENGTH)
        opt.zero_grad(); loss.backward(); opt.step()
    x = torch.randint(0, VOCAB, (500, LENGTH), generator=torch.Generator().manual_seed(77_777)).expand(R, -1, -1)
    with torch.no_grad():
        return (forward(x).argmax(-1) == x.sort(-1).values).float().mean((1, 2)).numpy()

SEEDS = list(range(6))
baseline = run(Config(), SEEDS)
print("baseline:", baseline.round(3), " mean", baseline.mean().round(3))

# %% [markdown]
# ## Exercise 6 · An ablation that changes one thing
#
# Write two functions.
#
# - `one_change(base, options)`: `options` maps a field name to a replacement value. Return a dictionary from a label such as `"mlp=False"` to a config that differs from `base` in exactly that one field.
# - `changed_fields(a, b)`: the list of field names in which two configs differ. This is the safety check: run it before you trust any ablation table.
#
# <details><summary>Hint</summary>
#
# `replace(base, **{name: value})` copies a dataclass with one field changed. `asdict(cfg)` turns a config into a dictionary.
#
# </details>

# %%
def one_change(base, options):
    ### BEGIN SOLUTION
    return {f"{name}={value}": replace(base, **{name: value}) for name, value in options.items()}
    ### END SOLUTION

def changed_fields(a, b):
    ### BEGIN SOLUTION
    da, db = asdict(a), asdict(b)
    return [name for name in da if da[name] != db[name]]
    ### END SOLUTION

# %%
variants = one_change(Config(), {"mlp": False, "positions": False, "heads": 1})
assert set(variants) == {"mlp=False", "positions=False", "heads=1"}, "labels should look like 'mlp=False'"
assert all(len(changed_fields(Config(), c)) == 1 for c in variants.values()), "each variant must change exactly one field"
assert changed_fields(Config(), replace(Config(), mlp=False, lr=0.1)) == ["mlp", "lr"], "changed_fields should list every difference"
table = {}
for label, cfg in variants.items():
    table[label] = run(cfg, SEEDS)
    diff, low, high = paired_bootstrap(table[label], baseline, 5000, np.random.default_rng(0))
    print(f"{label:<16} accuracy {table[label].mean():.3f}   change {diff:+.3f}  [{low:+.3f}, {high:+.3f}]")
assert table["positions=False"].mean() < baseline.mean() - 0.3, "without positions the model cannot know which output slot it is filling"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Your own study, at equal compute
#
# A two-layer model costs about twice as much per step as a one-layer model. So "two layers beat one layer after 150 steps" is not a fair statement: one side was given twice the computation.
#
# Write `equal_compute(cfg, layers)`: return a copy of `cfg` with the new number of layers and with `steps` rescaled so that `layers * steps` stays the same (round to an integer).
#
# Then the check cell runs the comparison. After that, **run a study of your own**: choose one question about this runner, write the hypothesis and what would refute it as comments, run it over at least 6 seeds, and write a two-sentence conclusion with an interval and a limit. The solutions notebook shows one example.

# %%
def equal_compute(cfg, layers):
    ### BEGIN SOLUTION
    return replace(cfg, layers=layers, steps=int(round(cfg.steps * cfg.layers / layers)))
    ### END SOLUTION

# %%
two = Config()
one = equal_compute(two, 1)
assert one.layers == 1 and one.steps == 300, "one layer should get twice the steps"
assert changed_fields(two, one) == ["layers", "steps"], "only layers and steps should change"
same_steps = run(replace(two, layers=1), SEEDS)
same_compute = run(one, SEEDS)
for label, scores in [("two layers minus one layer, equal steps  ", same_steps), ("two layers minus one layer, equal compute", same_compute)]:
    diff, low, high = paired_bootstrap(baseline, scores, 5000, np.random.default_rng(0))
    print(f"{label}: {diff:+.3f}  [{low:+.3f}, {high:+.3f}]")
print("✓ Exercise 7   now write your own study in the next cell")

# %%
# Your study.
# Question:
# Hypothesis (written before running):
# What would refute it:
### BEGIN SOLUTION
# Question: at a fixed width of 16, do 4 narrow heads beat 1 wide head on this task?
# Hypothesis: 4 heads give at least 2 points more accuracy than 1 head.
# What would refute it: an interval for (4 heads - 1 head) that includes values below +0.02.
four, single = run(replace(Config(), heads=4), SEEDS), run(replace(Config(), heads=1), SEEDS)
diff, low, high = paired_bootstrap(four, single, 5000, np.random.default_rng(0))
print(f"4 heads {four.mean():.3f}, 1 head {single.mean():.3f}, difference {diff:+.3f} [{low:+.3f}, {high:+.3f}]")
print("hypothesis", "supported" if low >= 0.02 else "not supported", "on this task, at this size, after 150 steps, with 6 seeds")
### END SOLUTION

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A paper reports "our method: 71.2, baseline: 70.6", one run each. What three questions would you ask before believing that the method helps?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** How much does each number move when only the seed changes? If the spread is half a point, the gap is within the noise. Was the baseline tuned with the same number of trials as the method, and with the same training compute? And how many variants of the method were tried, and on which data was the reported one chosen? If it was chosen on the test set, some of the gap is selection.
# <!-- END SOLUTION -->
#
# **B.** Your ablation shows that removing part P costs 0.1 points and removing part Q costs 0.2 points. Removing both costs 6 points. What does that tell you, and what would the one-at-a-time table have led you to conclude?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** P and Q can stand in for each other: with either one present the model copes, and without both it does not. The one-at-a-time table would have suggested that neither matters, and someone might have deleted both. When two parts could plausibly do the same job, test the combination.
# <!-- END SOLUTION -->
#
# **C.** You ran 12 seeds, and the interval for the improvement is [-0.4, +2.1] points. Is this a negative result? How would you write it up?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It is an inconclusive result. The data are compatible with a small harm, with nothing and with a useful gain. Write the interval, say how many seeds it rests on, and say what size of effect the experiment could rule out (here, a gain above about 2 points). Do not write "the method has no effect", and do not keep adding seeds until the interval happens to exclude zero without saying that you did so.
# <!-- END SOLUTION -->
