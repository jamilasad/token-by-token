# %% [markdown]
# # Research week 41 · Reading papers and running experiments
#
# This notebook is one complete research project, small enough to finish in a minute of computer time: a question, a hypothesis written down first, a runner, a log, a comparison with error bars, an ablation, a tuning study and a written conclusion.
#
# **How to use it.** Before you run a cell, say what you expect it to print, with a number if you can. Write the number down. A research result is only surprising if you had committed to an expectation.
#
# **What we build**
#
# 1. A config object and a runner that trains several seeds side by side
# 2. A test of a hypothesis about warmup, with a baseline
# 3. Paired differences, a bootstrap interval and a sign-flip test
# 4. An ablation, first one part at a time and then the full grid
# 5. A tuning study: what happens when one side gets more tuning than the other
# 6. A conclusion that says exactly what was shown and what was not

# %%
import hashlib
import itertools
import json
import math
from dataclasses import dataclass, asdict, replace

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

torch.set_num_threads(1)          # one thread gives the same rounding on every run
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. The question
#
# A **claim** you may meet in papers: *"Post-norm transformers need learning-rate warmup. Pre-norm transformers do not."*
#
# - **Post-norm** (the 2017 layout): normalize after adding a block's output back in.
# - **Pre-norm** (the layout you built in week 20): normalize the input of each block and leave the residual path alone.
# - **Warmup** (week 24): start with a tiny learning rate and raise it to its full value over the first steps.
#
# We test the claim on a toy task: read 8 random digits and output the same digits in sorted order. It is small, it needs attention, and accuracy lands in a range where differences can be seen.
#
# ### Write the hypothesis before running
#
# Fill in every line *before* you see a result. This is the cell a careful researcher would not edit later.

# %%
plan = {
    "question":   "Does warmup help a 2-block post-norm transformer on 8-digit sorting at learning rate 0.03?",
    "hypothesis": "Warmup raises accuracy for post-norm. For pre-norm it changes accuracy by less than 3 points.",
    "metric":     "fraction of output positions that are correct on fresh test sequences",
    "seeds":      list(range(8)),
    "would refute it": "the 95% interval for (post-norm with warmup) - (post-norm without) includes zero or lies below it",
}
for key, value in plan.items():
    print(f"{key:>16}: {value}")

# %% [markdown]
# ## 2. A config object
#
# Every choice that defines a run lives in one place. A run can then be named, logged, compared and repeated. We also give each config a short **fingerprint**: a hash of its contents, so that two runs with the same settings always carry the same label and two different ones never get confused.

# %%
CODE_VERSION = "r41-v1"           # in a real project: the commit id from version control

@dataclass(frozen=True)
class Config:
    norm: str = "pre"             # "pre", "post" or "none"
    mlp: bool = True              # keep the feed-forward layer?
    residual: bool = True         # keep the skip connections?
    warmup: int = 0               # number of warmup steps
    lr: float = 0.01
    steps: int = 200
    batch: int = 16
    layers: int = 2

def fingerprint(cfg):
    text = json.dumps(asdict(cfg), sort_keys=True) + CODE_VERSION
    return hashlib.sha1(text.encode()).hexdigest()[:8]

base = Config()
print(base)
print("fingerprint:", fingerprint(base))
print("same settings, same label :", fingerprint(Config()) == fingerprint(base))
print("one change, different label:", fingerprint(replace(base, warmup=50)))

# %% [markdown]
# ## 3. A model that trains many seeds at once
#
# We need 8 runs per setting. Training 8 tiny models one after another wastes most of the time on Python overhead. So we give every parameter an extra first axis: entry `r` along it belongs to run `r`. A batched matrix multiply then advances all 8 models in one operation. The runs never touch each other: they have separate parameters, separate data and separate gradients.

# %%
VOCAB, LENGTH, WIDTH, HEADS = 10, 8, 16, 2

def init_params(seeds, cfg):
    """One dictionary of parameters; every tensor has shape (number of runs, ...)."""
    shapes = {"emb": (VOCAB, WIDTH), "pos": (LENGTH, WIDTH), "out": (WIDTH, VOCAB)}
    for l in range(cfg.layers):
        for name in ("q", "k", "v", "o"):
            shapes[f"{name}{l}"] = (WIDTH, WIDTH)
        shapes[f"up{l}"], shapes[f"down{l}"] = (WIDTH, 4 * WIDTH), (4 * WIDTH, WIDTH)
        shapes[f"gain_a{l}"], shapes[f"gain_m{l}"] = (1, WIDTH), (1, WIDTH)
    shapes["gain_final"] = (1, WIDTH)
    generators = [torch.Generator().manual_seed(s) for s in seeds]      # each run has its own seed
    params = {}
    for name, shape in shapes.items():
        if name.startswith("gain"):
            t = torch.ones(len(seeds), *shape)
        else:
            std = 1.0 if name in ("emb", "pos") else shape[0] ** -0.5
            t = torch.stack([torch.randn(*shape, generator=g) * std for g in generators])
        params[name] = t.requires_grad_(True)
    return params

def forward(p, x, cfg):
    """x: (runs, batch, LENGTH) of digits  ->  logits (runs, batch, LENGTH, VOCAB)"""
    R, B, _ = x.shape
    h = p["emb"][torch.arange(R)[:, None, None], x] + p["pos"][:, None]
    h = h.reshape(R, B * LENGTH, WIDTH)

    def norm(z, gain):
        return z if cfg.norm == "none" else F.layer_norm(z, (WIDTH,)) * p[gain]
    def attention(z, l):
        split = lambda n: (z @ p[f"{n}{l}"]).view(R * B, LENGTH, HEADS, WIDTH // HEADS).transpose(1, 2)
        mixed = F.scaled_dot_product_attention(split("q"), split("k"), split("v"))
        return mixed.transpose(1, 2).reshape(R, B * LENGTH, WIDTH) @ p[f"o{l}"]
    def mlp(z, l):
        return F.relu(z @ p[f"up{l}"]) @ p[f"down{l}"]

    keep = 1.0 if cfg.residual else 0.0
    for l in range(cfg.layers):
        if cfg.norm == "post":
            h = norm(keep * h + attention(h, l), f"gain_a{l}")
            if cfg.mlp:
                h = norm(keep * h + mlp(h, l), f"gain_m{l}")
        else:
            h = keep * h + attention(norm(h, f"gain_a{l}"), l)
            if cfg.mlp:
                h = keep * h + mlp(norm(h, f"gain_m{l}"), l)
    if cfg.norm == "pre":
        h = norm(h, "gain_final")
    return (h @ p["out"]).view(R, B, LENGTH, VOCAB)

p = init_params([0, 1, 2], base)
x = torch.randint(0, 10, (3, 4, LENGTH))
print("parameters per run:", sum(t.numel() for t in p.values()) // 3)
print("logits:", tuple(forward(p, x, base).shape), "= (runs, batch, positions, digits)")

# %% [markdown]
# ## 4. Three separate pools of data
#
# - **Training data**: fresh random sequences, different for each seed.
# - **Validation set**: used to choose settings. We may look at it as often as we like.
# - **Test set**: used only for the final numbers.
#
# There are $10^8$ possible sequences, so accidental repeats between the pools are rare. Different generator seeds keep the pools apart.

# %%
def make_split(seed, n=500):
    x = torch.randint(0, VOCAB, (n, LENGTH), generator=torch.Generator().manual_seed(seed))
    return x, x.sort(dim=-1).values

SPLITS = {"val": make_split(90_001), "test": make_split(90_002)}
print("input :", SPLITS["val"][0][0].tolist())
print("target:", SPLITS["val"][1][0].tolist())

# %% [markdown]
# ## 5. The runner and the log
#
# `run` trains one config for a list of seeds and appends one record per seed to `LOG`. Adam (week 6) is written out so that each run can also have its own learning rate, which the tuning study needs later.

# %%
LOG = []

def run(cfg, seeds, lrs=None, note=""):
    """Train len(seeds) independent models. Returns the list of new log records."""
    R = len(seeds)
    p = init_params(seeds, cfg)
    names, tensors = list(p), list(p.values())
    data = torch.stack([torch.randint(0, VOCAB, (cfg.steps, cfg.batch, LENGTH),
                        generator=torch.Generator().manual_seed(1000 + s)) for s in seeds], dim=1)
    lr = torch.tensor(lrs if lrs is not None else [cfg.lr] * R).view(R, 1, 1)
    m = [torch.zeros_like(t) for t in tensors]
    v = [torch.zeros_like(t) for t in tensors]
    curves = []
    for step in range(cfg.steps):
        x = data[step]
        y = x.sort(dim=-1).values
        losses = F.cross_entropy(forward(p, x, cfg).reshape(-1, VOCAB), y.reshape(-1), reduction="none").view(R, -1).mean(1)
        grads = torch.autograd.grad(losses.sum(), tensors, allow_unused=True)
        ramp = min(1.0, (step + 1) / cfg.warmup) if cfg.warmup else 1.0
        with torch.no_grad():
            for t, g, m_, v_ in zip(tensors, grads, m, v):
                if g is None:                       # a part that the ablation removed
                    continue
                m_.mul_(0.9).add_(g, alpha=0.1)
                v_.mul_(0.999).addcmul_(g, g, value=0.001)
                t -= lr * ramp * (m_ / (1 - 0.9 ** (step + 1))) / ((v_ / (1 - 0.999 ** (step + 1))).sqrt() + 1e-8)
        curves.append(losses.detach())
    curves = torch.stack(curves, 1).numpy()
    scores = {}
    for split, (x, y) in SPLITS.items():
        with torch.no_grad():
            scores[split] = (forward(p, x.expand(R, -1, -1), cfg).argmax(-1) == y).float().mean((1, 2)).tolist()
    records = []
    for i, s in enumerate(seeds):
        own = replace(cfg, lr=lrs[i]) if lrs is not None else cfg      # the config this run really used
        records.append(dict(id=fingerprint(own), config=asdict(own), code=CODE_VERSION, seed=s, lr=own.lr,
                            val=scores["val"][i], test=scores["test"][i], curve=curves[i], note=note))
    LOG.extend(records)
    return records

first = run(base, seeds=plan["seeds"], note="baseline: pre-norm, no warmup")
for r in first:
    print(f"seed {r['seed']}   val {r['val']:.3f}   test {r['test']:.3f}")

# %% [markdown]
# **Notice the spread.** The settings are identical. The only difference is the seed, which decides the starting weights and the training sequences. If you had run one seed, you would have reported one of these numbers as "the" accuracy.

# %%
def summary(records, split="test"):
    a = np.array([r[split] for r in records])
    return a.mean(), a.std(ddof=1)              # ddof=1: the sample standard deviation

mean, sd = summary(first)
print(f"baseline test accuracy: {mean:.3f} ± {sd:.3f} (mean ± standard deviation over {len(first)} seeds)")
print(f"lowest seed {min(r['test'] for r in first):.3f}, highest seed {max(r['test'] for r in first):.3f}")

# %% [markdown]
# ## 6. Test the hypothesis
#
# Four conditions: two layouts, with and without warmup, all at learning rate 0.03 as the plan says. Same seeds everywhere.

# %%
results = {}
for norm, warmup in itertools.product(["pre", "post"], [0, 50]):
    cfg = replace(base, norm=norm, warmup=warmup, lr=0.03)
    results[norm, warmup] = run(cfg, plan["seeds"], note="warmup test")

print("layout  warmup   test accuracy (mean ± sd)")
for (norm, warmup), recs in results.items():
    mean, sd = summary(recs)
    print(f"{norm:>5}   {warmup:>4}     {mean:.3f} ± {sd:.3f}")

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.6))
colors = {"pre": "#2747D4", "post": "#B3261E"}
for (norm, warmup), recs in results.items():
    curve = np.mean([r["curve"] for r in recs], axis=0)
    ax.plot(curve, color=colors[norm], ls="-" if warmup else ":", label=f"{norm}-norm, warmup {warmup}")
ax.set_xlabel("training step"); ax.set_ylabel("training loss (mean of 8 seeds)"); ax.legend()
ax.set_title("Learning rate 0.03: post-norm struggles without warmup")
plt.show()

# %% [markdown]
# The means point the way the hypothesis said. A mean is not yet evidence. We need to know how far the difference could move if we had drawn different seeds.
#
# ## 7. Paired differences and a bootstrap interval
#
# Seed 3 with warmup and seed 3 without warmup share their starting weights and their training data. So compare them **pairwise**: subtract, seed by seed. Whatever made seed 3 lucky appears on both sides and cancels in part.
#
# Then use the bootstrap from week 27: resample the 8 differences with replacement many times, take the mean each time, and read off the middle 95%.

# %%
def paired_diff(recs_a, recs_b, split="test"):
    b = {r["seed"]: r[split] for r in recs_b}
    return np.array([r[split] - b[r["seed"]] for r in recs_a])

def bootstrap_ci(diffs, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]), means

for norm in ["post", "pre"]:
    d = paired_diff(results[norm, 50], results[norm, 0])
    (low, high), _ = bootstrap_ci(d)
    print(f"{norm}-norm: warmup changes accuracy by {d.mean():+.3f}   95% interval [{low:+.3f}, {high:+.3f}]")
    print("          per seed:", d.round(3))

# %% [markdown]
# With 8 seeds the bootstrap is a little too confident (it can only reuse the 8 values it has seen), so check with a second method that makes different assumptions.
#
# ### A sign-flip test
#
# Suppose warmup did nothing. Then each difference would be as likely to come out positive as negative. There are $2^8 = 256$ ways to assign signs to 8 differences. Count how many give a mean at least as far from zero as the one we saw. That fraction is the **p-value**: how often luck alone would produce a gap this large.

# %%
def sign_flip_p(diffs):
    signs = np.array(list(itertools.product([-1, 1], repeat=len(diffs))))
    means = (signs * np.abs(diffs)).mean(axis=1)
    return np.mean(np.abs(means) >= abs(diffs.mean()) - 1e-12)

for norm in ["post", "pre"]:
    d = paired_diff(results[norm, 50], results[norm, 0])
    print(f"{norm}-norm: p = {sign_flip_p(d):.3f}   (smallest value possible with 8 seeds: {2 / 256:.3f})")

# %% [markdown]
# Post-norm: a large gain that luck rarely imitates. Pre-norm: a small change that this experiment cannot tell apart from zero. "Cannot tell apart from zero" is not "is zero". Look at the interval to see which effects are still possible.
#
# ## 8. An ablation: which parts matter?
#
# An **ablation** removes one part and measures what is lost. Start from the full pre-norm model at learning rate 0.01 and remove one thing at a time.

# %%
ablation = {"full model": base,
            "no normalization": replace(base, norm="none"),
            "no feed-forward": replace(base, mlp=False),
            "no residual": replace(base, residual=False)}
grid = {}
for name, cfg in ablation.items():
    recs = first if cfg == base else run(cfg, plan["seeds"], note="ablation")
    grid[cfg.norm != "none", cfg.mlp, cfg.residual] = recs
    mean, sd = summary(recs)
    change = paired_diff(recs, first).mean()
    print(f"{name:<18} {mean:.3f} ± {sd:.3f}   change from full {change:+.3f}")

# %% [markdown]
# Removing the residual connections hurts most by far. Now a question that one-at-a-time ablations cannot answer: do the parts act independently? Run all 8 combinations.

# %%
for has_norm, has_mlp, has_res in itertools.product([True, False], repeat=3):
    if (has_norm, has_mlp, has_res) not in grid:
        cfg = replace(base, norm="pre" if has_norm else "none", mlp=has_mlp, residual=has_res)
        grid[has_norm, has_mlp, has_res] = run(cfg, plan["seeds"], note="ablation grid")

print("norm  feed-forward  residual   accuracy")
for key in itertools.product([True, False], repeat=3):
    mean, sd = summary(grid[key])
    marks = ["yes" if k else " - " for k in key]
    print(f"{marks[0]:>4}  {marks[1]:>12}  {marks[2]:>8}   {mean:.3f} ± {sd:.3f}")

# %%
labels, effects = [], []
for has_res in [True, False]:
    d = paired_diff(grid[True, True, has_res], grid[True, False, has_res])
    (low, high), _ = bootstrap_ci(d)
    labels.append("with residual" if has_res else "without residual"); effects.append((d.mean(), low, high))
    print(f"adding the feed-forward layer {labels[-1]:<17}: {d.mean():+.3f}  [{low:+.3f}, {high:+.3f}]")

fig, ax = plt.subplots(figsize=(5.6, 2.6))
for i, (m_, lo, hi) in enumerate(effects):
    ax.plot([lo, hi], [i, i], color="#2747D4", lw=3); ax.plot(m_, i, "o", color="#17694A", ms=9)
ax.axvline(0, color="#999999", ls="--"); ax.set_yticks([0, 1]); ax.set_yticklabels(labels); ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("change in accuracy from adding the feed-forward layer"); ax.set_title("The same part, two opposite effects")
plt.tight_layout(); plt.show()

# %% [markdown]
# With residual connections, the feed-forward layer helps. Without them, it **hurts**: another layer with no skip path is one more place where the signal gets scrambled. This is an **interaction**. "How much does the feed-forward layer contribute?" has no single answer. It depends on what else is in the model, which is why an ablation table should always say what the rest of the model was.
#
# ## 9. Tuning budgets
#
# At learning rate 0.03 without warmup, pre-norm beat post-norm by a wide margin. Would you publish "pre-norm is far better"? That comparison used one learning rate, and it happened to suit one side.
#
# Give both layouts the same treatment: 16 trials each, learning rates spread evenly on a log scale from 0.001 to 0.1, chosen on the **validation** set.

# %%
trial_lrs = [float(v) for v in np.geomspace(1e-3, 1e-1, 16)]
tuning = {}
for norm in ["pre", "post"]:
    tuning[norm] = run(replace(base, norm=norm, warmup=0), seeds=list(range(100, 116)), lrs=trial_lrs, note="tuning")

fig, ax = plt.subplots(figsize=(6.2, 3.5))
for norm in ["pre", "post"]:
    ax.plot(trial_lrs, [r["val"] for r in tuning[norm]], "o-", color=colors[norm], label=f"{norm}-norm")
ax.axvline(0.03, color="#999999", ls=":"); ax.set_xscale("log")
ax.set_xlabel("learning rate"); ax.set_ylabel("validation accuracy"); ax.legend(); ax.set_title("The gap depends on where you look")
plt.show()

# %% [markdown]
# At the dotted line the gap is huge. Near each layout's own best learning rate it is much smaller. Now the question the lesson page asks: if you try `k` random learning rates and keep the best, how good is the best on average? We can compute that exactly from the 16 results we have.

# %%
def expected_best(scores, k):
    """Average of the maximum of k distinct trials drawn from the pool, over all possible draws."""
    s = np.sort(scores)
    n = len(s)
    # the i-th smallest (0-based) is the maximum when the other k-1 picks come from the i values below it
    weights = np.array([math.comb(i, k - 1) for i in range(n)]) / math.comb(n, k)
    return float((weights * s).sum())

pool = {norm: [r["val"] for r in tuning[norm]] for norm in tuning}
print("trials   pre-norm   post-norm")
for k in [1, 2, 4, 8, 16]:
    print(f"{k:>5}    {expected_best(pool['pre'], k):.3f}      {expected_best(pool['post'], k):.3f}")

# %% [markdown]
# Read across the rows. With equal budgets, pre-norm leads. But compare post-norm with many trials to pre-norm with one or two: the ranking flips. A paper that tunes "our method" for 16 trials and takes the baseline's settings from an old repository is measuring its tuning budget.
#
# The honest final comparison: each layout at the learning rate that validation chose, fresh seeds, on the **test** set.

# %%
final = {}
for norm in ["pre", "post"]:
    best_lr = max(tuning[norm], key=lambda r: r["val"])["lr"]
    final[norm] = run(replace(base, norm=norm, warmup=0, lr=best_lr), plan["seeds"], note="final comparison")
    mean, sd = summary(final[norm])
    print(f"{norm:>4}-norm at its own best lr {best_lr:.4f}: test {mean:.3f} ± {sd:.3f}")

d = paired_diff(final["pre"], final["post"])
(low, high), _ = bootstrap_ci(d)
d03 = paired_diff(results["pre", 0], results["post", 0])
print(f"gap when both are tuned    : {d.mean():+.3f}  [{low:+.3f}, {high:+.3f}]")
print(f"gap at a fixed lr of 0.03  : {d03.mean():+.3f}")

# %% [markdown]
# Two things to notice. The gap shrank from about 25 points to about 5, so most of the difference at 0.03 came from the learning rate. And post-norm's test score is clearly lower than the 0.905 it reached in the tuning study. The best of 16 noisy trials is partly the best setting and partly the luckiest run, and luck does not repeat on fresh seeds. This is why the chosen setting must be **run again** before it goes into a table.
#
# ## 10. What one lucky seed can do
#
# Here is the least honest table we could have made from runs we already have: for each layout, the best and the worst seed.

# %%
for norm in ["pre", "post"]:
    a = sorted(r["test"] for r in final[norm])
    print(f"{norm}-norm: worst seed {a[0]:.3f}, best seed {a[-1]:.3f}")
best_post = max(r["test"] for r in final["post"]); worst_pre = min(r["test"] for r in final["pre"])
print(f"best post-norm seed minus worst pre-norm seed: {best_post - worst_pre:+.3f}")

# %% [markdown]
# Every number in that cell is real, and still a reader shown only the last line would be misled. Honesty is about the selection as much as the numbers.
#
# ## 11. The log
#
# Nothing was thrown away. Every run above, flattering or not, is in `LOG`.

# %%
groups = {}
for r in LOG:
    groups.setdefault(r["note"], []).append(r)
print(f"{len(LOG)} runs, {len(set(r['id'] for r in LOG))} distinct configs\n")
for note, recs in groups.items():
    scores = [r["test"] for r in recs]
    print(f"{note:<32} runs {len(recs):>3}   configs {len(set(r['id'] for r in recs)):>3}   test from {min(scores):.3f} to {max(scores):.3f}")
example = {k: v for k, v in LOG[-1].items() if k != "curve"}
print("\none record:", json.dumps(example))

# %% [markdown]
# In a real project this list would be written to disk after every run, one line of JSON per run, together with the commit id and the library versions. That habit costs minutes and saves weeks.
#
# ## 12. The conclusion, with its limits
#
# A claim should be exactly as wide as the evidence.
#
# > **Claim.** For a 2-block, 16-wide transformer trained for 200 steps to sort 8 digits at learning rate 0.03, 50 steps of warmup raise the accuracy of the post-norm layout (8 paired seeds; interval printed in section 7). We saw no clear effect for the pre-norm layout.
# >
# > **Limits.** One task, one size, one training length. Most of the pre-norm advantage at this learning rate disappears when each layout uses its own best learning rate. We did not test whether warmup helps post-norm at lower rates in larger models.
# >
# > **Also tried.** An eight-way ablation grid and a 32-run learning-rate sweep, all reported above.
#
# ## Recap
#
# - A run is defined by a config and a seed. Log both, always.
# - Compare seed by seed, and put an interval on the difference.
# - Ablate one part at a time, and check combinations when parts may interact.
# - Give the baseline the same tuning as the new method.
# - Choose on validation. Touch the test set once.
#
# Next: the practice notebook, where you write these tools and catch a planted leak.
