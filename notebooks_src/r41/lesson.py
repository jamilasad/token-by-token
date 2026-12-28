# %% [markdown]
# # Research week 41 · Reading papers and running experiments
#
# This notebook is one small research project. You follow one claim from a paper to a written result.
#
# **The claim:** "Post-norm transformers need warmup." Is it true, and how would we know?
#
# **How to use it.** Before you run a cell, say what you expect it to print. Write down a number if you can.
#
# **The route**
#
# 1. **Read the claim.** Three passes over a paper, then a written plan.
# 2. **Test it.** Many runs, not one.
# 3. **Do not fool yourself.** Choosing, removing parts, tuning.
# 4. **Write it down.** A log, and a claim as wide as the evidence.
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
# | Teal squares | the new method, or runs **with** the thing we test |
# | Orange circles | the baseline, or runs **without** it |
# | Green | the true value or a right answer |
# | Rose | a wrong conclusion or a loss |
# | Amber | where we look now, the number you would report |
#
# The **baseline** is the method you compare against. In the part that removes parts, the full model is blue.

# %%
# CORE: load the libraries.
import hashlib
import itertools
import json
import math
from dataclasses import dataclass, asdict, replace

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

torch.set_num_threads(1)                  # one thread: the same rounding on every run
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# These are the usual tools. `torch` trains the models, `numpy` does the statistics, `matplotlib` draws.

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
TEAL, ORANGE, GREEN, ROSE = "#0F8B8D", "#E07A1F", "#17694A", "#C62F45"
AMBER, BLUE, GRAY = "#C77700", "#2747D4", "#8A92A6"
plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def draw_task(given, rows, title):
    """given: the input digits. rows: list of (name, digits, right) triples."""
    lines = [("input", given, None)] + rows
    fig, ax = plt.subplots(figsize=(8.5, 0.7 * len(lines) + 0.8))
    for r, (name, digits, right) in enumerate(lines):
        ax.text(-0.7, -r, name, ha="right", va="center")
        for i, d in enumerate(digits):
            color = GRAY if right is None else GREEN if d == right[i] else ROSE
            ax.add_patch(plt.Rectangle((i - 0.4, -r - 0.35), 0.8, 0.7,
                                       fc="white", ec=color, lw=2.5))
            ax.text(i, -r, str(d), ha="center", va="center", fontsize=14)
    ax.set_xlim(-4.6, 7.6); ax.set_ylim(-len(lines) + 0.4, 0.6); ax.axis("off")
    ax.set_title(title); plt.show()


def draw_warm(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, norm in zip(axes, ["post", "pre"]):
        for i, (w, color, mark) in enumerate([(0, ORANGE, "o"), (50, TEAL, "s")]):
            a = scores(results[norm, w]) * 100
            ax.plot(i + np.linspace(-0.18, 0.18, len(a)), a, mark, color=color, ms=7)
            ax.plot([i - 0.28, i + 0.28], [a.mean()] * 2, color=AMBER, lw=3)
            ax.text(i, 97, pct(a.mean() / 100), ha="center", color=AMBER)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["no warmup", "50 steps of warmup"])
        ax.set_title(f"{norm}-norm"); ax.set_ylim(45, 101)
    axes[0].set_ylabel("test accuracy (%)")
    fig.suptitle("Warmup moves post-norm a lot, pre-norm very little (amber: average)")
    plt.tight_layout(); plt.show()


def draw_curves(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, norm in zip(axes, ["post", "pre"]):
        for w, color, label in [(0, ORANGE, "no warmup"), (50, TEAL, "warmup 50")]:
            curve = np.mean([r["curve"] for r in results[norm, w]], axis=0)
            ax.plot(curve, color=color, label=label)
        ax.set_title(f"{norm}-norm"); ax.set_xlabel("training step"); ax.legend()
    axes[0].set_ylabel("training loss (8 seeds)")
    fig.suptitle("Training loss at learning rate 0.03")
    plt.tight_layout(); plt.show()


def draw_seeds(values):
    a = values * 100
    fig, ax = plt.subplots(figsize=(9.6, 2.4))
    ax.plot(a, np.zeros(len(a)), "s", color=TEAL, ms=10)
    for i, s in enumerate(np.argsort(a)):
        height = 26 if i % 2 == 0 else -34            # labels above and below in turn
        ax.annotate(f"seed {s}: {pct(values[s])}", (a[s], 0), (0, height),
                    textcoords="offset points", ha="center", fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(86.3, 92.5); ax.set_ylim(-1, 1); ax.set_xlabel("test accuracy (%)")
    ax.set_title("Same settings, eight seeds, eight different scores")
    plt.tight_layout(); plt.show()


def draw_wrong(shares):
    n = np.arange(1, len(shares) + 1)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(n, np.array(shares) * 100, color=ROSE, lw=2.5)
    ax.axhline(5, color=GRAY, ls="--"); ax.text(1, 6.2, "5%", color=GRAY)
    for k in [3, 12, 22]:
        ax.plot(k, shares[k - 1] * 100, "o", color=AMBER, ms=9)
        ax.text(k + 0.6, shares[k - 1] * 100 + 1.5, f"{k} seeds: {pct(shares[k - 1])}")
    ax.set_xlabel("seeds for each method"); ax.set_ylabel("wrong conclusions (%)")
    ax.set_title("More seeds: the worse method wins less often"); plt.show()


def draw_pairs(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for ax, norm in zip(axes, ["post", "pre"]):
        a, b = scores(results[norm, 0]) * 100, scores(results[norm, 50]) * 100
        for s in range(len(a)):
            ax.plot([0, 1], [a[s], b[s]], color=GRAY, lw=1)
        ax.plot(np.zeros(len(a)), a, "o", color=ORANGE, ms=8)
        ax.plot(np.ones(len(b)), b, "s", color=TEAL, ms=8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["no warmup", "warmup"])
        ax.set_xlim(-0.3, 1.3); ax.set_title(f"{norm}-norm")
    axes[0].set_ylabel("test accuracy (%)")
    fig.suptitle("One line joins the two runs of one seed")
    plt.tight_layout(); plt.show()


def draw_boot(boots):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, (norm, (ci, means)) in zip(axes, boots.items()):
        ax.hist(means * 100, bins=40, color=GRAY)
        ax.axvline(0, color="black", ls="--", lw=1.5)
        for v in ci:
            ax.axvline(v * 100, color=AMBER, lw=2.5)
        ax.set_title(f"{norm}: {pts(ci[0])} to {pts(ci[1])}")
        ax.set_xlabel("average difference (points)"); ax.set_yticks([])
    fig.suptitle("10,000 resampled averages (amber: 95% interval, dashed: zero)")
    plt.tight_layout(); plt.show()


def draw_intervals(rows):
    """rows: list of (label, low, high, color)."""
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    for i, (label, lo, hi, color) in enumerate(rows):
        ax.plot([lo * 100, hi * 100], [-i, -i], color=color, lw=5)
        ax.text(hi * 100 + 0.6, -i, f"{pts(lo)} to {pts(hi)}", va="center")
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set_yticks(-np.arange(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-6, 27); ax.set_xlabel("gain from warmup (points)")
    ax.set_title("Pairing helps pre-norm, not post-norm")
    plt.tight_layout(); plt.show()


def draw_flips(all_means, ours):
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.hist(all_means * 100, bins=np.linspace(-15, 15, 61), color=GRAY)
    for v in [ours, -ours]:
        ax.axvline(v * 100, color=AMBER, lw=2)
    ax.set_xlabel("average difference after flipping signs (points)")
    ax.set_ylabel("sign patterns")
    ax.set_title("All 256 sign patterns, post-norm (amber: as far as ours)"); plt.show()


def draw_forks(first_try, again):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    best = int(np.argmax(first_try))
    ax.plot(first_try * 100, np.zeros(len(first_try)), "o", color=GRAY, ms=8)
    ax.plot(first_try[best] * 100, 0, "o", color=AMBER, ms=12)
    ax.plot(again * 100, -1, "o", color=AMBER, ms=12)
    ax.axvline(70, color=GREEN, lw=2)
    ax.text(69.8, 0.45, "true value 70%", color=GREEN, ha="right")
    ax.set_yticks([0, -1])
    ax.set_yticklabels(["20 variants", "the best one, new questions"])
    ax.set_ylim(-1.5, 0.9); ax.set_xlim(60, 82); ax.set_xlabel("score (%)")
    ax.set_title("The best of 20 useless variants looks good once"); plt.show()


def draw_extra(table):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for (n, row), color in zip(table.items(), [ROSE, AMBER, GRAY]):
        ax.plot(list(row), [v * 100 for v in row.values()], "o-", color=color,
                label=f"{n:,} questions")
    ax.set_xlabel("number of useless variants"); ax.set_ylabel("extra points by luck")
    ax.set_title("Luck grows with variants and shrinks with questions")
    ax.set_ylim(-0.8, 19); ax.legend(loc="upper left", ncol=3); plt.show()


def draw_bars(names, values, colors, title):
    fig, ax = plt.subplots(figsize=(8.5, 0.46 * len(names) + 1.2))
    for i, (v, color) in enumerate(zip(values, colors)):
        ax.barh(-i, v * 100, color=color)
        ax.text(v * 100 + 0.8, -i, pct(v), va="center")
    ax.set_yticks(-np.arange(len(names))); ax.set_yticklabels(names)
    ax.set_xlim(0, 100); ax.set_xlabel("test accuracy (%)"); ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_tuning(lrs, tuning):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for norm, color, mark, name in [("pre", TEAL, "s", "new method (pre-norm)"),
                                    ("post", ORANGE, "o", "baseline (post-norm)")]:
        ax.plot(lrs, scores(tuning[norm], "val") * 100, mark + "-", color=color,
                label=name)
    ax.axvline(0.03, color=GRAY, ls=":"); ax.text(0.031, 12, "0.03", color=GRAY)
    ax.set_xscale("log"); ax.set_xlabel("learning rate")
    ax.set_ylabel("validation accuracy (%)"); ax.legend(loc="lower left")
    ax.set_title("The gap depends on the learning rate you pick"); plt.show()


def draw_budgets(table):
    k = np.arange(1, 17)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(k, table["pre"] * 100, "s-", color=TEAL, label="new method (pre-norm)")
    ax.plot(k, table["post"] * 100, "o-", color=ORANGE, label="baseline (post-norm)")
    ax.annotate("", (16, table["pre"][15] * 100), (16, table["post"][0] * 100),
                arrowprops=dict(arrowstyle="<->", color=AMBER, lw=2))
    ax.text(15.6, 76, "16 trials against 1", ha="right", color=AMBER)
    ax.set_xlabel("trials, k"); ax.set_ylabel("best of k (validation, %)")
    ax.set_title("More trials raise the score of either method")
    ax.legend(loc="lower center"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Read the claim
#
# Read a paper three times. First for the claim, then for the evidence, then to rebuild it.
#
# Our claim is: "Post-norm transformers need warmup." Three words need a meaning.
#
# | Word | Meaning |
# |---|---|
# | **post-norm** | normalize after a block's output is added back (week 20) |
# | **pre-norm** | normalize before each block (week 20) |
# | **warmup** | start with a tiny learning rate and raise it over the first steps (week 24) |
#
# The **learning rate** is the size of one training step (week 6).
#
# **Predict:** which result would show that this claim is false?

# %% [markdown]
# ## 2. Write the guess first
#
# "Warmup is important" is not a hypothesis. No result could contradict it. Our plan names a number that could.
#
# Write it before the first run. This is the cell that you do not edit later.

# %%
# CORE: the plan of the study.
plan = {
    "question":   "Does 50 steps of warmup help a two-block post-norm transformer\n"
                  "                  that sorts eight digits, at learning rate 0.03?",
    "prediction": "Yes for post-norm. For pre-norm the change is under 3 points.",
    "measure":    "share of positions that are right, on new sequences",
    "seeds":      list(range(8)),
    "false if":   "the 95% interval of the post-norm gain contains zero,\n"
                  "                  or lies under it",
}
for key, value in plan.items():
    print(f"{key:>10}: {value}")

# %% [markdown]
# A **seed** is the number that starts the random generator. **Accuracy** here is the share of output positions that are right.
#
# ### The task
#
# The model reads 8 random digits. It must write the same digits in sorted order.
#
# There are three pools of data. **Training** data is fresh for each seed.
#
# The **validation** set is for choosing settings. The **test** set is for final numbers.

# %%
# CORE: make the validation set and the test set, each with 500 sequences.
VOCAB, LENGTH = 10, 8

def make_split(seed, n=500):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(0, VOCAB, (n, LENGTH), generator=generator)
    return x, x.sort(dim=-1).values

SPLITS = {"val": make_split(90_001), "test": make_split(90_002)}

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `torch.randint` | draws `n` rows of 8 digits from a generator with a fixed seed |
# | `x.sort` | the right answer: the same digits in order |
# | `SPLITS` | keeps the two sets under their names |

# %%
# PICTURE: one test sequence and its right answer. Only draws.
given, target = [SPLITS["test"][i][1].tolist() for i in (0, 1)]
draw_task(given, [("right answer", target, target)], "Sort eight digits")

# %% [markdown]
# ### A label for every run
#
# A **config** holds every choice that defines a run. Its **fingerprint** is a short code made from its contents. The same settings give the same label.

# %%
# CORE: the config, and a short label made from its contents.
CODE_VERSION = "r41-v1"           # in a real project: the commit id of your code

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

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `class Config` | one field for each setting, with a default value |
# | `frozen=True` | a config cannot be changed after it is made |
# | `json.dumps(...)` | writes all settings as one text |
# | `hashlib.sha1(...)` | turns the text into a code; we keep 8 characters |

# %%
# CORE: two equal configs, and one changed config.
base = Config()
print("base label               :", fingerprint(base))
print("same settings, same label:", fingerprint(Config()) == fingerprint(base))
print("with warmup 50           :", fingerprint(replace(base, warmup=50)))

# %% [markdown]
# `replace` copies a config and changes one field. One changed field gives a different label.
#
# ### A model that trains many seeds at once
#
# We need 8 runs for each setting. So every table of weights gets an extra first axis. Entry `r` belongs to run `r`, and the runs never touch each other.

# %%
# CORE: the starting weights, one set for each seed.
WIDTH, HEADS = 16, 2

def init_params(seeds, cfg):
    """One dictionary of parameters; every tensor has shape (number of runs, ...)."""
    shapes = {"emb": (VOCAB, WIDTH), "pos": (LENGTH, WIDTH), "out": (WIDTH, VOCAB)}
    for l in range(cfg.layers):
        for name in ("q", "k", "v", "o"):
            shapes[f"{name}{l}"] = (WIDTH, WIDTH)
        shapes[f"up{l}"], shapes[f"down{l}"] = (WIDTH, 4 * WIDTH), (4 * WIDTH, WIDTH)
        shapes[f"gain_a{l}"], shapes[f"gain_m{l}"] = (1, WIDTH), (1, WIDTH)
    shapes["gain_final"] = (1, WIDTH)
    generators = [torch.Generator().manual_seed(s) for s in seeds]      # one per run
    params = {}
    for name, shape in shapes.items():
        if name.startswith("gain"):
            t = torch.ones(len(seeds), *shape)
        else:
            std = 1.0 if name in ("emb", "pos") else shape[0] ** -0.5
            draws = [torch.randn(*shape, generator=g) * std for g in generators]
            t = torch.stack(draws)
        params[name] = t.requires_grad_(True)
    return params

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `shapes` | the size of every table of weights |
# | `generators` | one random generator for each seed |
# | `torch.ones` | the normalization gains start at 1 |
# | `torch.stack` | puts the tables of all runs on top of each other |

# %%
# CORE: the model: digits in, ten scores for each position out.
def forward(p, x, cfg):
    """x: (runs, batch, LENGTH) of digits  ->  logits (runs, batch, LENGTH, VOCAB)"""
    R, B, _ = x.shape
    h = p["emb"][torch.arange(R)[:, None, None], x] + p["pos"][:, None]
    h = h.reshape(R, B * LENGTH, WIDTH)

    def norm(z, gain):
        return z if cfg.norm == "none" else F.layer_norm(z, (WIDTH,)) * p[gain]
    def attention(z, l):
        def split(n):
            out = (z @ p[f"{n}{l}"]).view(R * B, LENGTH, HEADS, WIDTH // HEADS)
            return out.transpose(1, 2)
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

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `h = p["emb"]...` | a list of 16 numbers for each digit, plus one for its place |
# | `norm`, `attention`, `mlp` | the three parts of a block |
# | `keep` | 1 keeps the residual (skip) connection, 0 removes it |
# | `if cfg.norm == "post"` | the only difference between the two layouts: where `norm` stands |
# | `p["out"]` | turns each state into ten scores, one for each digit |

# %%
# CORE: check the shapes with three seeds.
p = init_params([0, 1, 2], base)
x = torch.randint(0, 10, (3, 4, LENGTH))
print("parameters per run:", sum(t.numel() for t in p.values()) // 3)
print("logits:", tuple(forward(p, x, base).shape), "= (runs, batch, positions, digits)")

# %% [markdown]
# The three runs share one computation. Their weights stay separate.
#
# ### The runner
#
# `run` trains one config for a list of seeds. It adds one record for each seed to `LOG`. The optimizer is Adam (week 6), written out so that each run can have its own learning rate.

# %%
# CORE: train one config for several seeds, and record every run.
LOG = []

def run(cfg, seeds, lrs=None, note=""):
    """Train len(seeds) independent models. Returns the list of new log records."""
    R = len(seeds)
    p = init_params(seeds, cfg)
    names, tensors = list(p), list(p.values())
    data = torch.stack([torch.randint(0, VOCAB, (cfg.steps, cfg.batch, LENGTH),
                        generator=torch.Generator().manual_seed(1000 + s))
                        for s in seeds], dim=1)
    lr = torch.tensor(lrs if lrs is not None else [cfg.lr] * R).view(R, 1, 1)
    m = [torch.zeros_like(t) for t in tensors]
    v = [torch.zeros_like(t) for t in tensors]
    curves = []
    for step in range(cfg.steps):
        x = data[step]
        y = x.sort(dim=-1).values
        logits = forward(p, x, cfg).reshape(-1, VOCAB)
        losses = F.cross_entropy(logits, y.reshape(-1), reduction="none")
        losses = losses.view(R, -1).mean(1)
        grads = torch.autograd.grad(losses.sum(), tensors, allow_unused=True)
        ramp = min(1.0, (step + 1) / cfg.warmup) if cfg.warmup else 1.0
        with torch.no_grad():
            for t, g, m_, v_ in zip(tensors, grads, m, v):
                if g is None:                       # a part that was removed
                    continue
                m_.mul_(0.9).add_(g, alpha=0.1)
                v_.mul_(0.999).addcmul_(g, g, value=0.001)
                top = m_ / (1 - 0.9 ** (step + 1))
                bottom = (v_ / (1 - 0.999 ** (step + 1))).sqrt() + 1e-8
                t -= lr * ramp * top / bottom
        curves.append(losses.detach())
    curves = torch.stack(curves, 1).numpy()
    right, answers = {}, {}
    for split, (x, y) in SPLITS.items():
        with torch.no_grad():
            answers[split] = forward(p, x.expand(R, -1, -1), cfg).argmax(-1)
        right[split] = (answers[split] == y).float().mean((1, 2)).tolist()
    records = []
    for i, s in enumerate(seeds):
        own = replace(cfg, lr=lrs[i]) if lrs is not None else cfg    # as really run
        records.append(dict(id=fingerprint(own), config=asdict(own), code=CODE_VERSION,
                            seed=s, lr=own.lr, val=right["val"][i],
                            test=right["test"][i], curve=curves[i], note=note,
                            answer=answers["test"][i, 1].tolist()))
    LOG.extend(records)
    return records

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `data` | the training sequences; the seed decides them |
# | `ramp` | warmup: grows from near 0 to 1 over the first `warmup` steps |
# | `m_`, `v_`, `t -=` | the Adam step |
# | `answers`, `right` | the answers on both sets, and the share that is right |
# | `records` | label, settings, code version, seed and scores of each run |
#
# A score on 500 sequences counts 4,000 positions. The next cell holds three small helpers for these scores.

# %%
# CORE: read scores exactly, and write them in percent and points (half rounds up).
def scores(records, split="test"):
    return np.round(np.array([r[split] for r in records]) * 4000) / 4000

def pct(v):
    return f"{math.floor(v * 1000 + 0.501) / 10:.1f}%"

def pts(v):
    return f"{math.floor(v * 1000 + 0.501) / 10:+.1f}"

# %% [markdown]
# `pct(0.8455)` writes `84.6%`. A **point** is one percent of difference. Averages are computed from the exact scores and rounded once, at the end.
#
# ### Eight runs without warmup, eight with
#
# Both layouts run with and without warmup, at learning rate 0.03. All four groups use seeds 0 to 7.
#
# **Predict:** post-norm without warmup lands near 63%. What happens to the average with 50 steps of warmup?

# %%
# CORE: the warmup test: two layouts, two warmup settings, eight seeds each.
results = {}
for norm, warmup in itertools.product(["pre", "post"], [0, 50]):
    cfg = replace(base, norm=norm, warmup=warmup, lr=0.03)
    results[norm, warmup] = run(cfg, plan["seeds"], note="warmup test")

# %% [markdown]
# This trains 32 models. The keys of `results` are pairs such as `("post", 50)`.

# %%
# CORE: one post-norm run without warmup, on one test sequence.
answer = results["post", 0][0]["answer"]
print("right answer:", target)
print("its answer  :", answer)
print("right positions:", sum(a == b for a, b in zip(answer, target)), "of 8")

# %% [markdown]
# This is seed 0. Green and rose mark each position in the next picture.

# %%
# PICTURE: the answer with right and wrong positions. Only draws.
draw_task(given, [("right answer", target, target), ("model", answer, target)],
          "Post-norm, no warmup, seed 0")

# %%
# CORE: the same model on all 500 test sequences.
one = scores(results["post", 0])[0]
print("right positions:", round(one * 4000), "of 4,000 =", pct(one))

# %% [markdown]
# One run is now one number. Each of the eight seeds gives one such number.

# %%
# CORE: the table of the warmup test.
print("layout  no warmup  warmup  change")
for norm in ["post", "pre"]:
    a, b = scores(results[norm, 0]), scores(results[norm, 50])
    print(f"{norm:>5}   {pct(a.mean()):>8}   {pct(b.mean()):>6}  "
          f"{pts(b.mean() - a.mean()):>6}")

# %% [markdown]
# Post-norm gains a lot. Pre-norm changes by less than 3 points.

# %%
# PICTURE: all 32 runs as dots. Only draws.
draw_warm(results)

# %% [markdown]
# The prediction held. Do not believe it yet, because every dot contains some luck.

# %%
# PICTURE: the training loss of the four groups. Only draws.
draw_curves(results)

# %% [markdown]
# Without warmup, the post-norm loss falls more slowly. With pre-norm the two curves stay close.
#
# You could also report one run of each kind. **Predict:** what are the smallest and the largest post-norm gain from two single runs?

# %%
# CORE: every pair of one run without and one run with warmup.
a, b = scores(results["post", 0]), scores(results["post", 50])
gains = [(y - x, i, j) for i, x in enumerate(a) for j, y in enumerate(b)]
for name, (gain, i, j) in [("smallest", min(gains)), ("largest", max(gains))]:
    print(f"{name:>8}: {pts(gain)} points  (seed {i} {pct(a[i])} without, "
          f"seed {j} {pct(b[j])} with)")

# %% [markdown]
# Two single runs can show almost no gain, or a very large one.
#
# ## 3. How much is luck?
#
# Here are eight runs of one setting: pre-norm, no warmup, learning rate 0.01. Only the seed changes.
#
# **Predict:** how many points lie between the best and the worst run?

# %%
# CORE: eight runs that differ only in the seed.
first = run(base, seeds=plan["seeds"], note="baseline: pre-norm, no warmup")
s = scores(first)
print("scores:", " ".join(pct(v) for v in s))
print(f"best minus worst: {pts(s.max() - s.min())} points")
print(f"average {pct(s.mean())}, standard deviation {pts(s.std(ddof=1))[1:]} points")

# %% [markdown]
# The **standard deviation** says how far one run typically lies from the average. `ddof=1` is the version for a sample.

# %%
# PICTURE: the eight scores on one line. Only draws.
draw_seeds(s)

# %% [markdown]
# A paper with one run for each method reports a gain of 2 points. That fits inside this range.
#
# ### A simulation: how often does the worse method win?
#
# These runs are made up, so we know the truth. A is truly 81 and B is truly 80. Each run adds noise of 2 points.
#
# **Predict:** you run 3 seeds of each, 100 times. How often does B have the higher average?

# %%
# CORE: 100 made-up experiments with 3 seeds for each method.
rng = np.random.default_rng(0)
A = rng.normal(81, 2, size=(100, 3)).mean(axis=1)
B = rng.normal(80, 2, size=(100, 3)).mean(axis=1)
print("B looks better in", int((B > A).sum()), "of 100 experiments")

# %% [markdown]
# Each row is one experiment. The count changes with another generator, so we also compute the exact share.
#
# The difference of two averages has noise `σ × √(2 / n)`. Here `σ` is the noise of one run and `n` the number of seeds.

# %%
# CORE: the noise of the difference, and the share of wrong conclusions.
def noise_of_difference(sigma, n):
    return sigma * math.sqrt(2 / n)

def wrong_share(effect, sigma, n):                  # part of the bell under zero
    z = effect / noise_of_difference(sigma, n)
    return 0.5 * (1 - math.erf(z / math.sqrt(2)))

# %% [markdown]
# `math.erf` gives the area under a bell curve. The wrong share is the area where B seems better than A.

# %%
# CORE: the numbers for noise 2 and noise 1.
for sigma, n in [(2, 1), (2, 3), (2, 12), (2, 21), (2, 22), (1, 3)]:
    print(f"noise {sigma}, {n:>2} seeds: noise of difference "
          f"{noise_of_difference(sigma, n):.2f}, wrong {pct(wrong_share(1, sigma, n))}")

# %% [markdown]
# With 22 seeds the share falls under 5%. Half the noise with 3 seeds does as well as noise 2 with 12 seeds.

# %%
# PICTURE: the share of wrong conclusions for 1 to 40 seeds. Only draws.
draw_wrong([wrong_share(1, 2, n) for n in range(1, 41)])

# %% [markdown]
# ## 4. Subtract seed by seed
#
# Seed 3 with and without warmup starts from the same weights and sees the same data. So subtract the two scores of each seed.

# %%
# PICTURE: the pairs of both layouts. Only draws.
draw_pairs(results)

# %%
# CORE: the eight differences for each layout.
diffs = {}
for norm in ["post", "pre"]:
    diffs[norm] = scores(results[norm, 50]) - scores(results[norm, 0])
    print(f"{norm:>4}: seeds 0 to 7:", " ".join(pts(d) for d in diffs[norm]))
    print(f"      average: {pts(diffs[norm].mean())} points")

# %% [markdown]
# Each difference is "with warmup" minus "without". A plus sign means that warmup helped that seed.
#
# ### How far could the average move?
#
# The **bootstrap** (week 27) draws 8 differences from our 8, with repeats. It does this 10,000 times. The middle 95% of the averages is the interval.
#
# **Predict:** the pre-norm average is under zero. Will its interval contain zero?

# %%
# CORE: a bootstrap interval of the average difference.
def bootstrap_ci(d, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]), means

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `idx` | 10,000 rows of 8 positions, drawn with repeats |
# | `d[idx].mean(axis=1)` | one average for each row |
# | `percentile` | cuts 2.5% at each end |

# %%
# CORE: the two intervals.
boots = {}
for norm, d in diffs.items():
    boots[norm] = bootstrap_ci(d)
    low, high = boots[norm][0]
    print(f"{norm:>4}: gain {pts(d.mean())}, 95% interval {pts(low)} to {pts(high)}")

# %% [markdown]
# Look at where zero lies in each interval.

# %%
# PICTURE: the 10,000 averages for each layout. Only draws.
draw_boot(boots)

# %% [markdown]
# The post-norm interval does not contain zero. The pre-norm interval does, so the sign of its change is open. That is not the same as "no effect".
#
# ### When does pairing help?
#
# We now treat the two groups as separate. Each group is then resampled on its own.

# %%
# CORE: the interval when the seeds are not matched.
def separate_ci(a, b, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(a), size=(n_boot, len(a)))
    j = rng.integers(0, len(b), size=(n_boot, len(b)))
    return np.percentile(a[i].mean(axis=1) - b[j].mean(axis=1), [2.5, 97.5])

# %% [markdown]
# `i` picks runs with warmup and `j` picks runs without. The two picks do not share seeds.

# %%
# CORE: paired and separate intervals, side by side.
rows = []
for norm, color in [("post", TEAL), ("pre", TEAL)]:
    apart = separate_ci(scores(results[norm, 50]), scores(results[norm, 0]))
    pairs = [("paired", boots[norm][0], color), ("separate", apart, GRAY)]
    for name, (lo, hi), c in pairs:
        width = math.floor((hi - lo) * 1000 + 0.501) / 10
        print(f"{norm:>4} {name:<8} {pts(lo):>5} to {pts(hi):>5}   width {width:.1f}")
        rows.append((f"{norm}-norm, {name}", lo, hi, c))

# %% [markdown]
# Pairing makes the pre-norm interval narrower. It does not do so for post-norm.

# %%
# PICTURE: the four intervals. Only draws.
draw_intervals(rows)

# %%
# CORE: how much the eight differences spread, against two separate groups.
for norm, d in diffs.items():
    a, b = scores(results[norm, 50]), scores(results[norm, 0])
    apart = math.sqrt(a.var(ddof=1) + b.var(ddof=1))
    print(f"{norm:>4}: spread of differences {d.std(ddof=1) * 100:.1f} points, "
          f"if separate {apart * 100:.1f}")

# %% [markdown]
# For pre-norm, a good seed is good in both versions, so subtracting removes its luck. For post-norm, the weakest seeds gain the most. Pair, look at the pairs, and report the interval of the differences.
#
# ### Could luck alone do this?
#
# Suppose warmup did nothing. Then each difference could as easily have the other sign. There are 256 ways to set eight signs.
#
# **Predict:** how many of the 256 give an average at least as far from zero as ours (post-norm)?

# %%
# CORE: all 256 sign patterns and their averages.
signs = np.array(list(itertools.product([-1, 1], repeat=8)))

def sign_flip(d):
    means = (signs * np.abs(d)).mean(axis=1)
    far = int((np.abs(means) >= abs(d.mean()) - 1e-6).sum())
    return means, far

# %% [markdown]
# `signs * np.abs(d)` puts each sign pattern on the eight sizes. `1e-6` stops tiny computer rounding from dropping ties.

# %%
# CORE: the p-value of each layout.
for norm, d in diffs.items():
    means, far = sign_flip(d)
    print(f"{norm:>4}: {far:>3} of {len(means)} patterns, p = {far / len(means):.3f}")

# %% [markdown]
# Only 2 patterns reach the post-norm average: all plus and all minus.

# %%
# PICTURE: the 256 averages for post-norm. Only draws.
draw_flips(sign_flip(diffs["post"])[0], diffs["post"].mean())

# %% [markdown]
# The share is the **p-value**. It says how often random signs give a gap this large. It is not the chance that your hypothesis is wrong.
#
# It also says nothing about size. So report the gain and its interval first.
#
# ## 5. Twenty useless variants
#
# You will try many ideas. Here every "variant" is useless: its true score is 70%. Each one answers 200 questions.
#
# **Predict:** you report the best of 20. It then answers 200 new questions. What will it most likely score?

# %%
# CORE: 20 useless variants, then 200 new questions for the best one.
rng = np.random.default_rng(1)
tries = rng.binomial(200, 0.7, size=20) / 200
again = rng.binomial(200, 0.7) / 200
print(f"best of 20: {pct(tries.max())}")
print(f"the same variant on new questions: {pct(again)}")

# %% [markdown]
# `rng.binomial(200, 0.7)` counts the right answers out of 200, each with chance 0.7.

# %%
# PICTURE: the 20 scores and the new score. Only draws.
draw_forks(tries, again)

# %%
# CORE: repeat the whole procedure 10,000 times.
rng = np.random.default_rng(2)
tries = rng.binomial(200, 0.7, size=(10_000, 20)) / 200
new = rng.binomial(200, 0.7, size=10_000) / 200
print(f"reported best, on average : {pct(tries.max(axis=1).mean())}")
print(f"new questions, on average : {pct(new.mean())}")

# %% [markdown]
# Nobody faked a number. Choosing the best made the extra points.
#
# The exact value of the best score follows from the chance of each count.

# %%
# CORE: the average best score of k useless variants on n questions.
def best(n, k, p=0.7):
    chance = [math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    up_to = np.minimum(np.cumsum(chance), 1) ** k          # all k are at most i
    return float((np.diff(up_to, prepend=0) * np.arange(n + 1) / n).sum())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `chance` | the chance of exactly `i` right answers |
# | `up_to` | the chance that all `k` variants have at most `i` right |
# | `np.diff(...)` | the chance that the best has exactly `i`; then we take the average |

# %%
# CORE: the extra points by luck.
extra = {n: {k: best(n, k) - 0.7 for k in [1, 5, 10, 20, 100]} for n in [50, 200, 1000]}
for n, row in extra.items():
    print(f"{n:>4} questions:", "  ".join(f"{k}: {pts(v)}" for k, v in row.items()))

# %%
# PICTURE: the extra points for three sizes of question set. Only draws.
draw_extra(extra)

# %% [markdown]
# With 20 variants and 200 questions, the best looks about 6 points too good. More questions shrink this.
#
# Choosing the best seed is a search too. So choose on validation data, open the test set once, and say how many things you tried.
#
# ## 6. Remove one part
#
# An **ablation** removes one part, keeps the rest fixed and measures what is lost. The full model is the pre-norm baseline at learning rate 0.01.

# %%
# CORE: remove one part at a time (the full model was trained before).
ablation = {"full model": base,
            "no normalization": replace(base, norm="none"),
            "no feed-forward": replace(base, mlp=False),
            "no residual": replace(base, residual=False)}
grid = {}
for name, cfg in ablation.items():
    recs = first if cfg == base else run(cfg, plan["seeds"], note="ablation")
    grid[cfg.norm != "none", cfg.mlp, cfg.residual] = recs

# %% [markdown]
# The key of `grid` says which parts are present: normalization, feed-forward, residual.

# %%
# CORE: score and loss against the full model.
for name, key in zip(ablation, grid):
    change = (scores(grid[key]) - scores(first)).mean()
    print(f"{name:<18} {pct(scores(grid[key]).mean())}   change {pts(change)}")

# %% [markdown]
# Each removed part costs points. The residual connections cost the most.

# %%
# PICTURE: the four bars. Only draws.
draw_bars(list(ablation), [scores(grid[k]).mean() for k in grid], [BLUE] + [ORANGE] * 3,
          "Removing the residual connections costs the most")

# %% [markdown]
# Now keep the residual connections off. **Predict:** you also remove the feed-forward layer. Does the score fall, stay or rise?

# %%
# CORE: train the other four combinations of the three parts.
for has_norm, has_mlp, has_res in itertools.product([True, False], repeat=3):
    if (has_norm, has_mlp, has_res) not in grid:
        cfg = replace(base, norm="pre" if has_norm else "none", mlp=has_mlp,
                      residual=has_res)
        grid[has_norm, has_mlp, has_res] = run(cfg, plan["seeds"], note="ablation grid")

# %% [markdown]
# The loop skips the combinations that are already in `grid`.

# %%
# CORE: the table of all eight combinations.
print("norm  feed-forward  residual   accuracy")
for key in itertools.product([True, False], repeat=3):
    marks = ["yes" if k else " - " for k in key]
    score = pct(scores(grid[key]).mean())
    print(f"{marks[0]:>4}  {marks[1]:>12}  {marks[2]:>8}   {score}")

# %% [markdown]
# Compare the rows without the residual connections.

# %%
# PICTURE: all eight bars. Only draws.
keys = list(itertools.product([True, False], repeat=3))
names = [" + ".join(n for n, on in zip(["norm", "feed-forward", "residual"], k) if on)
         or "none of the three" for k in keys]
draw_bars(names, [scores(grid[k]).mean() for k in keys], [BLUE] + [ORANGE] * 7,
          "All eight combinations (blue: the full model)")

# %%
# CORE: what does removing the feed-forward layer do, with and without the residual?
for has_res, text in [(True, "residual on "), (False, "residual off")]:
    d = scores(grid[True, False, has_res]) - scores(grid[True, True, has_res])
    (low, high), _ = bootstrap_ci(d)
    print(f"{text}: {pts(d.mean())} points, interval {pts(low)} to {pts(high)}")

# %% [markdown]
# With residual connections, removing the feed-forward layer costs points. Without them, removing it helps. Without the skip path, each extra layer is one more place where the signal is changed.
#
# This is an **interaction**. A table that removes one part at a time cannot show it. So say what else was in the model.
#
# ## 7. Give both sides the same
#
# At learning rate 0.03 without warmup, pre-norm beat post-norm by a wide margin. That was one learning rate. Call pre-norm the **new method** and post-norm the **baseline**.
#
# Both get 16 trials, with learning rates from 0.001 to 0.1. We choose on the **validation** set.

# %%
# CORE: 16 learning rates for each layout.
trial_lrs = [float(v) for v in np.geomspace(1e-3, 1e-1, 16)]
tuning = {}
for norm in ["pre", "post"]:
    tuning[norm] = run(replace(base, norm=norm, warmup=0), seeds=list(range(100, 116)),
                       lrs=trial_lrs, note="tuning")
gap = scores(results["pre", 0]).mean() - scores(results["post", 0]).mean()
print(f"gap at learning rate 0.03 (test set, 8 seeds): {pts(gap)} points")

# %% [markdown]
# `np.geomspace` spaces the rates evenly on a log scale. Each trial has its own seed, from 100 to 115.

# %%
# PICTURE: the 32 trials. Only draws.
draw_tuning(trial_lrs, tuning)

# %% [markdown]
# At the dotted line the gap is large. At the best rate of each method it is small.
#
# Now try only `k` of the 16 rates and keep the best. What is the best score on average, over all ways to choose `k`?

# %%
# CORE: the average best of k trials.
def expected_best(values, k):
    s = np.sort(values)
    n = len(s)
    ways = np.array([math.comb(i, k - 1) for i in range(n)])   # s[i] is the largest
    return float((ways / math.comb(n, k) * s).sum())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `s` | the 16 scores from worst to best |
# | `ways[i]` | the number of picks in which score `i` is the best one |
# | `math.comb(n, k)` | the number of all picks of `k` trials |
#
# **Predict:** the new method gets 16 trials and the baseline gets 1. Which gain could you report?

# %%
# CORE: the best of k for both methods.
curve = {norm: np.array([expected_best(scores(tuning[norm], "val"), k)
                         for k in range(1, 17)]) for norm in tuning}
print("trials   new method   baseline")
for k in [1, 2, 4, 5, 8, 16]:
    print(f"{k:>5}      {pct(curve['pre'][k - 1])}      {pct(curve['post'][k - 1])}")

# %% [markdown]
# More trials help both methods. At equal `k` the two come close as `k` grows.

# %%
# CORE: the same 32 runs, three different budgets.
for new_k, base_k in [(16, 1), (16, 16), (1, 16), (1, 5)]:
    d = curve["pre"][new_k - 1] - curve["post"][base_k - 1]
    print(f"new method {new_k:>2} trials, baseline {base_k:>2}: gain {pts(d)} points")

# %% [markdown]
# The same runs can show a large win or a large loss.

# %%
# PICTURE: best of k for k from 1 to 16. Only draws.
draw_budgets(curve)

# %% [markdown]
# A negative gain means that the baseline wins. In every paper, look for one sentence: how was the baseline tuned?
#
# ### Run the winners again
#
# Each method takes the learning rate that validation chose. It then runs on 8 new seeds, scored on the **test** set.

# %%
# CORE: eight new runs at the chosen learning rate of each layout.
final = {}
for norm in ["pre", "post"]:
    best_lr = max(tuning[norm], key=lambda r: r["val"])["lr"]
    cfg = replace(base, norm=norm, warmup=0, lr=best_lr)
    final[norm] = run(cfg, plan["seeds"], note="final comparison")
    print(f"{norm:>4}-norm at rate {best_lr:.4f}: tuning score "
          f"{pct(scores(tuning[norm], 'val').max())}, new runs "
          f"{pct(scores(final[norm]).mean())}")

# %% [markdown]
# Compare each tuning score with the score of the new runs.

# %%
# CORE: the gap after equal tuning.
d = scores(final["pre"]) - scores(final["post"])
(low, high), _ = bootstrap_ci(d)
print(f"gap when both are tuned: {pts(d.mean())}, interval {pts(low)} to {pts(high)}")

# %% [markdown]
# Most of the gap at 0.03 came from the learning rate. The baseline's score fell on new seeds, because part of its best trial was luck.
#
# The trials must be equal, and so must the computing. Practice exercise 7 compares two model sizes at equal computing.
#
# Here is what one lucky seed can do with runs we already have.

# %%
# CORE: the best and worst seed of each tuned layout.
for norm in ["pre", "post"]:
    s = scores(final[norm])
    print(f"{norm:>4}-norm: worst seed {pct(s.min())}, best seed {pct(s.max())}")
d = scores(final["post"]).max() - scores(final["pre"]).min()
print(f"best post-norm seed minus worst pre-norm seed: {pts(d)} points")

# %% [markdown]
# Every number is real. A reader who sees only the last line would still be misled.
#
# ## 8. Leave a record
#
# Every run is in `LOG`, including the bad ones.

# %%
# CORE: how many runs and how many different configs?
print(f"{len(LOG)} runs, {len(set(r['id'] for r in LOG))} distinct configs\n")
for note in dict.fromkeys(r["note"] for r in LOG):
    recs = [r for r in LOG if r["note"] == note]
    s = scores(recs)
    print(f"{note:<30} runs {len(recs):>3}   test {pct(s.min())} to {pct(s.max())}")

# %% [markdown]
# `dict.fromkeys` keeps each note once, in the order of the runs.

# %%
# CORE: one record, without its long training curve.
print(json.dumps({k: v for k, v in results["post", 0][3].items() if k != "curve"}))

# %% [markdown]
# A real project writes each record to a file as one line of JSON. It adds the commit id and the library versions.
#
# ### A setting changed by hand
#
# Now somebody types the warmup into the training function, and the config stays as it was. We train nothing new. Our stand-in `train` returns the saved score of seed 3.
#
# **Predict:** how many different labels will the log show for the two kinds of runs?

# %%
# CORE: a stand-in for training that looks up a score we already have.
post03 = replace(base, norm="post", lr=0.03)
saved = {(w, r["seed"]): r["test"] for w in [0, 50] for r in results["post", w]}

def train(cfg, seed, typed=None):
    warmup = cfg.warmup if typed is None else typed     # a typed value wins
    return saved[warmup, seed]

# %% [markdown]
# `typed` stands for the number that somebody typed into the function.

# %%
# CORE: the broken log: the config never changes.
hand_log = []
for typed in [0, 50]:                                   # typed into train by hand
    cfg = post03
    hand_log.append((fingerprint(cfg), cfg.warmup, train(cfg, 3, typed)))
for label, warmup, score in hand_log:
    print(f"label {label}   warmup {warmup:>2}   score {pct(score)}")

# %% [markdown]
# Both rows have the same label and seed, but different scores. Nobody can tell which run had warmup. Something changed that is not in the config.

# %%
# CORE: the fix: the warmup goes into the config.
good_log = []
for warmup in [0, 50]:
    cfg = replace(post03, warmup=warmup)
    good_log.append((fingerprint(cfg), cfg.warmup, train(cfg, seed=3)))
for label, warmup, score in good_log:
    print(f"label {label}   warmup {warmup:>2}   score {pct(score)}")

# %% [markdown]
# Now each setting has its own label. Never edit a setting by hand.
#
# ### Write the claim with its limits
#
# A claim is as wide as the evidence, and no wider. Compare these two sentences.

# %%
# CORE: print the two sentences with the numbers from this notebook.
low, high = boots["post"][0]
print('"Warmup is essential for post-norm transformers."\n')
print("On eight-digit sorting, at learning rate 0.03, warmup raised the accuracy")
print(f"of a two-block post-norm transformer by {pts(diffs['post'].mean())[1:]} points")
print(f"(95% interval {pts(low)[1:]} to {pts(high)[1:]}, 8 paired seeds).")
print("We did not test other tasks or sizes.")

# %% [markdown]
# Only the second sentence says what was tested. Add how many configs and runs you made, which the log counts.
#
# Also say what did not work. For pre-norm, warmup showed no clear effect, and its interval contains zero. That is a **negative result**, so report it with the interval.
#
# ## Recap
#
# | Trap | What it does | Repair |
# |---|---|---|
# | one run | the luck of one seed looks like an effect | several seeds, paired, with an interval |
# | many variants | the best one is partly lucky | choose on validation, say how many |
# | parts in a bundle | you cannot say which part helps | ablate, and test pairs |
# | uneven tuning | the method with more trials looks better | equal trials, then run the winner again |
# | uneven computing | the bigger budget looks like a better idea | hold the computing equal |
# | edit by hand | the log no longer says what ran | every setting in the config |
#
# Next: the practice notebook. There you write these tools and catch a planted leak.
