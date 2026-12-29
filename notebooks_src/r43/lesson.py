# %% [markdown]
# # Research week 43 · Interpretability II: features and circuits
#
# Last week you found **where** information is inside a model.
# This week you ask what the pieces are.
# The goal is to take a model apart, and to know when you did it right.
#
# In every part we plant the truth first. So we can mark each tool right or wrong.
#
# **How to use it.** Before you run a cell, say what you expect. Then run it.
#
# **The route**
#
# 1. **Too many things, too little room.** Five features are stored in two numbers.
# 2. **One neuron, many meanings.** Twelve features share five neurons.
# 3. **Take the mixture apart.** A sparse autoencoder.
# 4. **Two heads, one rule.** An induction circuit.
# 5. **The rule in the weights.** We read it without any input.
# 6. **Push a direction.** Steering.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# Features, neurons and positions are counted from 1, as on the lesson page.
# Python counts from 0, so feature 1 has index 0 in the code.
#
# Everything runs on a laptop CPU in under a minute.

# %%
# CORE: load the libraries.
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_printoptions(precision=2, sci_mode=False, linewidth=140)
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
from matplotlib.colors import LinearSegmentedColormap

BLUE, AMBER, GREEN, ROSE, GRAY = "#2747D4", "#B7791F", "#17694A", "#B3261E", "#8A92A6"
FEATURE = ["#2747D4", "#B7791F", "#6B46C1", "#0F8B8D", "#E07A1F"]   # features 1 to 5
SIGNED = LinearSegmentedColormap.from_list("signed", [ROSE, "white", BLUE])
BLUES = LinearSegmentedColormap.from_list("blues", ["white", BLUE])
AMBERS = LinearSegmentedColormap.from_list("ambers", ["white", AMBER])
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _plane(ax, limit=1.5):
    ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_aspect("equal")
    ax.axhline(0, color="#dddddd", lw=0.8, zorder=0)
    ax.axvline(0, color="#dddddd", lw=0.8, zorder=0)


def _arrow(ax, v, color, style="-", width=2.2):
    ax.annotate("", xy=(float(v[0]), float(v[1])), xytext=(0, 0), arrowprops=dict(
        arrowstyle="-|>", color=color, lw=width, linestyle=style, shrinkA=0, shrinkB=0))


def draw_samples(x, title):
    fig, ax = plt.subplots(figsize=(6, 0.34 * len(x) + 1.2))
    ax.imshow(x, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for r in range(len(x)):
        for c in range(x.shape[1]):
            if x[r, c] > 0:
                ax.text(c, r, f"{x[r, c]:.1f}", ha="center", va="center", fontsize=10,
                        color="white" if x[r, c] > 0.5 else "black")
    ax.set_xticks(range(x.shape[1]))
    ax.set_xticklabels(range(1, x.shape[1] + 1))
    ax.set_yticks(range(len(x))); ax.set_yticklabels(range(1, len(x) + 1))
    ax.set_xlabel("feature"); ax.set_ylabel("input"); ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_toys(toys):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (p, (W, b)) in zip(axes, toys.items()):
        _plane(ax)
        for i in range(5):
            _arrow(ax, W[:, i], FEATURE[i])
            if W[:, i].norm() > 0.5:
                ax.text(*(1.25 * W[:, i] / W[:, i].norm()).tolist(), f"{i + 1}",
                        color=FEATURE[i], ha="center", va="center", fontweight="bold")
        ax.set_title(f"present with chance {p}")
    fig.suptitle("Rarer features: the model stores more of them")
    plt.tight_layout(); plt.show()


def draw_readback(W, outputs):
    names = list(outputs)
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(13, 3.4))
    _plane(axes[0])
    for i in range(5):
        _arrow(axes[0], W[:, i], FEATURE[i])
        axes[0].text(*(1.25 * W[:, i] / W[:, i].norm()).tolist(), f"{i + 1}",
                     color=FEATURE[i], ha="center", va="center", fontweight="bold")
    axes[0].set_title("the five arrows")
    for ax, name in zip(axes[1:], names):
        present, out = outputs[name]
        ax.bar(range(1, 6), out, color=[FEATURE[i] for i in range(5)])
        ax.plot(range(1, 6), present, "_", ms=22, mew=3, color=GREEN)
        ax.set_ylim(0, 1.7); ax.set_xticks(range(1, 6)); ax.set_xlabel("feature")
        ax.set_title(name)
        for i, v in enumerate(out):
            ax.text(i + 1, v + 0.1, f"{v:.2f}", ha="center", fontsize=10)
    fig.suptitle("Read back (bars) against what is present (green marks)")
    plt.tight_layout(); plt.show()


def draw_neurons(W12):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.imshow(W12, cmap=SIGNED, vmin=-1.2, vmax=1.2, aspect="auto")
    for r in range(5):
        for c in range(12):
            if abs(W12[r, c]) > 0.35:
                ax.text(c, r, f"{W12[r, c]:+.2f}", ha="center", va="center",
                        fontsize=10, color="white" if abs(W12[r, c]) > 0.7 else "black")
    ax.set_xticks(range(12)); ax.set_xticklabels(range(1, 13))
    ax.set_yticks(range(5)); ax.set_yticklabels([f"neuron {i}" for i in range(1, 6)])
    ax.set_xlabel("feature (one column is its direction)")
    ax.set_title("Each neuron answers to many features (values over 0.35 in size)")
    plt.tight_layout(); plt.show()


def draw_dots(points, title):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    _plane(ax)
    ax.scatter(points[:, 0], points[:, 1], s=9, color=BLUE, alpha=0.6)
    ax.set_title(title); ax.set_xlabel("first number"); ax.set_ylabel("second number")
    plt.tight_layout(); plt.show()


def draw_two_ways(W):
    unit = W[:, 0] / W[:, 0].norm()
    side = torch.tensor([-unit[1], unit[0]])
    c, s = math.cos(math.radians(40)), math.sin(math.radians(40))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, arrows, title in [
            (axes[0], [0.89 * unit], "way A: one arrow, code 0.89"),
            (axes[1], [0.58 * (c * unit + s * side), 0.58 * (c * unit - s * side)],
             "way B: two arrows, 0.58 and 0.58")]:
        _plane(ax, 1.1)
        for v in arrows:
            _arrow(ax, v, AMBER)
        if len(arrows) == 2:          # the second arrow moved to the tip of the first
            ax.annotate("", xy=(arrows[0] + arrows[1]).tolist(),
                        xytext=arrows[0].tolist(), arrowprops=dict(
                            arrowstyle="-|>", color=AMBER, lw=1.5, ls="--"))
        ax.plot(*(0.89 * unit).tolist(), "o", ms=10, color=BLUE)
        ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_found(results, W, title):
    fig, axes = plt.subplots(1, len(results), figsize=(3.9 * len(results), 4.2),
                             squeeze=False)
    truth = F.normalize(W, dim=0)
    for ax, (name, D) in zip(axes[0], results.items()):
        _plane(ax, max(1.3, 1.1 * D.abs().max().item()))
        for i in range(5):
            _arrow(ax, truth[:, i], GREEN, "--", 2.0)
        for row in D:
            _arrow(ax, row, AMBER, "-", 1.8)
        ax.set_title(name)
    fig.suptitle(title)
    plt.tight_layout(); plt.show()


def draw_penalties(penalties, found, unexplained):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    names = [f"{p:g}" for p in penalties]
    axes[0].bar(names, found, color=AMBER)
    axes[0].set_ylabel("true directions matched (of 5)")
    axes[0].set_title("too small a penalty misses some")
    axes[1].bar(names, unexplained, color=ROSE)
    axes[1].set_ylabel("share left unexplained")
    axes[1].set_title("a higher penalty rebuilds worse")
    for ax in axes:
        ax.set_xlabel("penalty")
    plt.tight_layout(); plt.show()


def draw_match(cos, x_true, latent_values, feature):
    order = cos.argmax(1).tolist()
    rest = [j for j in range(cos.shape[1]) if j not in order]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4),
                             gridspec_kw={"width_ratios": [2, 1]})
    im = axes[0].imshow(cos[:, order + rest], cmap=SIGNED, vmin=-1, vmax=1,
                        aspect="auto")
    axes[0].set_yticks(range(12)); axes[0].set_yticklabels(range(1, 13), fontsize=10)
    axes[0].set_xticks(range(cos.shape[1]))
    axes[0].set_xticklabels(range(1, cos.shape[1] + 1), fontsize=10)
    axes[0].set_xlabel("learned latent (sorted to match)")
    axes[0].set_ylabel("true feature")
    axes[0].set_title("Every true feature has a matching latent")
    plt.colorbar(im, ax=axes[0], label="cosine")
    axes[1].scatter(x_true, latent_values, s=5, color=AMBER)
    axes[1].plot([0, 1], [0, 1], "--", color=GREEN, label="equal values")
    axes[1].set_xlabel(f"true feature {feature}"); axes[1].set_ylabel("matching latent")
    axes[1].set_title("It follows the feature, a bit low"); axes[1].legend(fontsize=10)
    plt.tight_layout(); plt.show()


def draw_sequences(rows, periods, names):
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 1.2))
    for r, (row, period) in enumerate(zip(rows.tolist(), periods.tolist())):
        for t, token in enumerate(row):
            ax.text(t, -r, names[token], ha="center", va="center", fontsize=13,
                    color=BLUE if t < period else AMBER)
        ax.text(-1, -r, f"block {period}", ha="right", va="center", fontsize=10)
    for t in range(rows.shape[1]):
        ax.text(t, 0.8, f"{t + 1}", ha="center", color=GRAY, fontsize=10)
    ax.set_xlim(-4, rows.shape[1]); ax.set_ylim(-len(rows) + 0.5, 1.2); ax.axis("off")
    ax.set_title("Blue: the first copy. Amber: the block repeats.")
    plt.tight_layout(); plt.show()


def draw_patterns(patterns, seq, titles):
    fig, axes = plt.subplots(1, len(patterns), figsize=(6 * len(patterns), 5.6))
    labels = [f"{s} {i + 1}" for i, s in enumerate(seq)]
    for ax, pattern, title in zip(np.atleast_1d(axes), patterns, titles):
        ax.imshow(pattern, cmap=AMBERS, vmin=0, vmax=1)
        ax.set_xticks(range(len(seq))); ax.set_xticklabels(seq, fontsize=10)
        ax.set_yticks(range(len(seq))); ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel("looked at"); ax.set_ylabel("looking"); ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_training(hist1, hist2):
    steps = [h[0] for h in hist2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot([h[0] for h in hist1], [h[1] for h in hist1], "--", color=GRAY,
                 label="one layer")
    axes[0].plot(steps, [h[1] for h in hist2], color=ROSE, label="two layers")
    axes[0].set_ylabel("loss on repeated letters")
    axes[0].set_title("The loss drops suddenly")
    axes[1].plot(steps, [h[2][0][0] for h in hist2], color=BLUE,
                 label="layer 1: previous-token score")
    axes[1].plot(steps, [h[2][1][1] for h in hist2], color=AMBER,
                 label="layer 2: induction score")
    axes[1].set_ylabel("score"); axes[1].set_title("The two scores rise together")
    for ax in axes:
        ax.set_xlabel("training step"); ax.legend(fontsize=10)
    plt.tight_layout(); plt.show()


def draw_tables(match, copy, letters):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, M, title, xl, yl in [
            (axes[0], match, "where to look", "label written by layer 1",
             "current letter"),
            (axes[1], copy, "what to copy", "letter pushed up", "letter looked at")]:
        limit = M.abs().max()
        ax.imshow(M, cmap=SIGNED, vmin=-limit, vmax=limit)
        ax.set_xticks(range(24)); ax.set_xticklabels(letters, fontsize=10)
        ax.set_yticks(range(24)); ax.set_yticklabels(letters, fontsize=10)
        ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
    fig.suptitle("Both tables have a strong diagonal (blue: high, red: low)")
    plt.tight_layout(); plt.show()


def draw_sentences(sentences):
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(sentences) + 0.9))
    for r, s in enumerate(sentences):
        for c, word in enumerate(s):
            color = GREEN if word in GOOD else ROSE if word in BAD else BLUE
            ax.text(c, -r, word, ha="center", va="center", color=color, fontsize=12)
    ax.set_xlim(-0.6, 7.6); ax.set_ylim(-len(sentences) + 0.4, 0.6); ax.axis("off")
    ax.set_title("Sentences: green words are pleasant, rose words are unpleasant")
    plt.tight_layout(); plt.show()


def draw_projections(good_values, bad_values):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.linspace(-8, 13, 43)                         # the same bars for both
    ax.hist(good_values, bins=bins, color=GREEN, label="pleasant openings")
    ax.hist(bad_values, bins=bins, color=ROSE, label="unpleasant openings")
    ax.set_xlabel("state at 'was', measured along the direction")
    ax.set_ylabel("number of sentences")
    ax.set_title("The direction separates the two groups"); ax.legend(fontsize=10)
    plt.tight_layout(); plt.show()


def draw_window(alphas, curve):
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.plot(alphas, curve[:, 0], color=GREEN,
            label="pleasant adjective after 'awful the film was'")
    ax.plot(alphas, curve[:, 1], color=ROSE, ls="--",
            label="grammatical words elsewhere")
    ax.set_xlabel("steering strength alpha"); ax.set_ylabel("probability")
    ax.set_ylim(0, 1.3); ax.legend(fontsize=10, loc="upper left")
    ax.set_title("Steering works only in a window"); plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Five things in two numbers
#
# A **feature** is a property of the input that the model stores as a direction.
# "This text is French" could be a feature.
#
# **Sparse** means usually absent. A sentence is rarely about chess and volcanoes and tax.
#
# A layer here has 2 numbers, and we have 5 features to store.
# **Before you run anything:** can five arrows in a plane all stand at right angles?
#
# No, only two can. So the model must drop three features, or let arrows share the plane.
#
# ### The data
#
# Each feature is present with chance `p`. When present, its strength is between 0 and 1.

# %%
# CORE: make inputs in which most features can be absent.
def make_features(n_samples, n_features, p, generator):
    present = torch.rand(n_samples, n_features, generator=generator) < p
    return torch.rand(n_samples, n_features, generator=generator) * present

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `present` | True where a feature is present, with chance `p` |
# | `return` | a random strength where present, and 0 where absent |

# %%
# PICTURE: ten inputs with p = 0.1. Only draws.
draw_samples(make_features(10, 5, 0.1, torch.Generator().manual_seed(5)),
             "Sparse inputs: most features are 0")

# %% [markdown]
# **Before you run it:** each feature is present in 1 of 10 inputs.
# In how many of 100 inputs are features 1 and 2 present together?

# %%
# CORE: two independent chances are multiplied.
print("feature 1 and feature 2 together:", round(0.1 * 0.1 * 100), "input in 100")

# %% [markdown]
# ### The toy model
#
# The model squeezes 5 numbers into 2 with a matrix `W`. Then it reads them back.
#
# $$h = Wx \qquad \hat{x} = \text{ReLU}(W^\top h + b)$$
#
# Column $i$ of $W$ is the direction of feature $i$. `b` is one extra number per feature.

# %%
# CORE: train the toy model so that the output equals the input.
def train_toy(n_features, n_hidden, p, importance=None, steps=1500, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(n_hidden, n_features, generator=g) * 0.3).requires_grad_(True)
    b = torch.zeros(n_features, requires_grad=True)
    importance = torch.ones(n_features) if importance is None else importance
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(steps):
        x = make_features(512, n_features, p, g)
        out = F.relu(x @ W.T @ W + b)
        loss = (importance * (x - out) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), b.detach()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `W = ...` | starts with small random arrows, one column per feature |
# | `b = ...` | starts the extra numbers at 0 |
# | `importance` | how much each feature counts in the loss |
# | `x = ...` | 512 new inputs at every step |
# | `out = ...` | squeeze to `h = x @ W.T`, read back with `W`, add `b`, cut below 0 |
# | `loss = ...` | the squared differences, weighted by importance |
# | last line of the loop | changes `W` and `b` to make the loss smaller |
#
# Feature 1 matters most. Each next feature counts 0.9 times as much.
#
# **Before you run it:** which change makes the model store all five features?
#
# Choose: every feature always present, no ReLU, rare features, or longer training.

# %%
# CORE: train four models. Only the chance p differs.
importance = 0.9 ** torch.arange(5)
print("loss weights:", importance.numpy())
toys = {p: train_toy(5, 2, p, importance) for p in [1.0, 0.5, 0.3, 0.1]}
for p, (W, b) in toys.items():
    lengths = W.norm(dim=0)
    print(f"p = {p:<4} arrow lengths {lengths.numpy()}  stored:",
          (lengths > 0.5).sum().item(), "of 5")

# %% [markdown]
# A feature counts as stored when its arrow is longer than 0.5.

# %%
# PICTURE: the arrows of the four models. Only draws.
draw_toys(toys)

# %% [markdown]
# Always present: the model keeps 2 features at a right angle and drops the others.
# Rarer features: it stores 3, then 4, then all 5, as a pentagon.
#
# Storing more features than dimensions is called **superposition**.
# The price is **interference**: arrows that are not at right angles leak into each other.
#
# ### Store it, read it back
#
# We take the model with `p = 0.1`. Feature 1 is present with strength 1.
# **Before you run it:** will the other features read exactly 0?

# %%
# CORE: store one feature in two numbers, then read all five back.
W, b = toys[0.1]
x = torch.tensor([1.0, 0, 0, 0, 0])
h = W @ x                       # two numbers
dots = W.T @ h                  # the shadow of h on each arrow
print("state h      :", h.numpy())
print("dot products :", dots.numpy())
print("add the bias :", (dots + b).numpy())
print("after ReLU   :", F.relu(dots + b).numpy())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `h = W @ x` | one step along the arrow of feature 1 |
# | `dots = W.T @ h` | how far `h` lies along each of the five arrows |
# | `dots + b` | the bias, about -0.20, pushes every number down |
# | `F.relu(...)` | negative numbers become 0 |
#
# The other four numbers in `dots` are **leaks**. The negative leaks disappear.
# The positive ones become small.

# %%
# CORE: the whole table of leaks. Row i, column j: how much feature j leaks into i.
print("W.T @ W =\n", W.T @ W)
print("bias:", b)

# %% [markdown]
# Look at the numbers off the diagonal. They are the leaks between features.
#
# **Before you run it:** features 1 and 3 point almost against each other.
# Both are present. What is read back?

# %%
# CORE: read back several pairs of features.
def read_back(present):
    x = torch.zeros(5)
    x[[i - 1 for i in present]] = 1.0          # features are counted from 1
    return x, F.relu(W.T @ (W @ x) + b)

pairs = {f"features {a} and {c}": read_back([a, c]) for a, c in
         [(1, 2), (1, 4), (1, 3), (1, 5)]}
for name, (x, out) in pairs.items():
    print(name, "->", out.numpy())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `x[...] = 1.0` | switches the chosen features on with strength 1 |
# | `W @ x` then `W.T @` | stores in two numbers, then reads all five |

# %%
# PICTURE: read back against present. Only draws.
draw_readback(W, pairs)

# %% [markdown]
# Neighbors (1 with 2, 1 with 4) read a little too large.
# Arrows that point almost against each other (1 with 3, 1 with 5) are both lost.
# Then an absent feature reads about 0.5.
#
# With sparse features, two present together is rare. So the price is paid rarely.
#
# > **Keep this.** When features are rarely present, a model can store more of them than it
# > has dimensions. It pays with small leaks between them.
#
# ## 2. Why one neuron confuses
#
# Now 12 features share 5 numbers. Call each of the 5 numbers a **neuron**.

# %%
# CORE: train a toy with 12 features and 5 neurons.
W12, b12 = train_toy(12, 5, p=0.05, steps=2000)
print("lengths of the 12 arrows:", W12.norm(dim=0).numpy())

# %% [markdown]
# All 12 arrows have length about 1. So no feature is missing.
#
# **Before you run it:** will each neuron stand for one feature?

# %%
# CORE: list the features that each neuron answers to clearly.
for neuron in range(5):
    strong = [f"{i + 1} ({W12[neuron, i]:+.2f})"
              for i in range(12) if abs(W12[neuron, i]) > 0.35]
    print(f"neuron {neuron + 1}: {len(strong)} features:", ", ".join(strong))

# %% [markdown]
# "Clearly" means that the value is over 0.35 in size.

# %%
# PICTURE: the 5 by 12 table of weights. Only draws.
draw_neurons(W12)

# %% [markdown]
# Every neuron answers to several unrelated features. Such a neuron is **polysemantic**,
# which means "of many meanings". The features are directions, not single neurons.
#
# **Before you run it:** neuron 5 shows +0.96. Which feature is present?

# %%
# CORE: two different inputs that give neuron 5 almost the same value.
print(f"feature 4 alone           : {W12[4, 3]:+.2f}")
print(f"features 2 and 7 together : {W12[4, 1] + W12[4, 6]:+.2f}")

# %% [markdown]
# You cannot know from this neuron alone. The other neurons must say which it is.
#
# > **Keep this.** One neuron often answers to several unrelated features.
# > A feature is a direction, spread over many neurons.
#
# ## 3. Take the mixture apart
#
# Now we see only the states, not the features.
# We have one clue: each state is a sum of few feature directions.
#
# A **sparse autoencoder** searches a long list of directions.
# A few of them should rebuild each state.
#
# $$f = \text{ReLU}\big(E\,(h - b_d) + b_e\big) \qquad \hat{h} = D f + b_d
# \qquad \text{loss} = \|h - \hat{h}\|^2 + \lambda \sum_i f_i$$
#
# Each entry of $f$ is the **code** of one **latent**. A latent is one learned direction.
#
# The columns of $D$ are those directions. $\lambda$ is the **penalty**.
#
# ### The dots that the tool sees
#
# We use the toy with five features in two numbers. Then we can draw everything.

# %%
# CORE: make the states of the pentagon toy, without empty inputs.
g2 = torch.Generator().manual_seed(9)
X2 = make_features(40_000, 5, 0.1, g2)
X2 = X2[X2.sum(1) > 0]
H2 = X2 @ W.T
print("states:", tuple(H2.shape))
print("features present per state:", round((X2 > 0).float().sum(1).mean().item(), 2))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `X2 = make_features(...)` | 40,000 inputs for the five features |
# | `X2[X2.sum(1) > 0]` | keeps only inputs where something is present |
# | `H2 = X2 @ W.T` | the two numbers that the autoencoder gets to see |

# %%
# PICTURE: 400 of the states. Only draws.
draw_dots(H2[:400], "All that the tool sees: 400 states")

# %% [markdown]
# ### One dot, two ways
#
# One dot lies on the line of feature 1, at distance 0.89.
# Way A uses one arrow. Way B uses two arrows, each 40 degrees to one side.
#
# Both rebuild the dot exactly.
#
# **Before you run it:** with penalty 0.2, which way costs less?

# %%
# PICTURE: the two ways. Only draws.
draw_two_ways(W)

# %%
# CORE: the penalty is charged on the sum of the codes.
code_b = 0.89 / (2 * math.cos(math.radians(40)))
print("way B codes :", round(code_b, 2), "and", round(code_b, 2))
print("charge way A:", f"{0.2 * 0.89:.2f}")
print("charge way B:", f"{0.2 * 2 * code_b:.2f}")

# %% [markdown]
# Way A is cheaper. The penalty rewards the description that uses the fewest, best arrows.
#
# **Your turn.** Two directions of length 1 rebuild a point with codes 0.6 and 0.6.
# One other direction rebuilds it with code 0.9.
#
# The penalty is 0.5. How much cheaper is the second way?

# %%
# CORE: compare the two charges.
print(f"saving: {0.5 * (0.6 + 0.6) - 0.5 * 0.9:.2f}")

# %% [markdown]
# ### The autoencoder
#
# The function keeps every direction at length 1.
# The parameter `keep_length` lets us switch that off later.

# %%
# CORE: train a sparse autoencoder on the states H.
def train_sae(H, n_latents=24, penalty=0.2, steps=2000, seed=0, keep_length=True):
    g = torch.Generator().manual_seed(seed)
    D = F.normalize(torch.randn(n_latents, H.shape[1], generator=g), dim=1)
    E = D.clone().requires_grad_(True); D.requires_grad_(True)
    b_e = torch.zeros(n_latents, requires_grad=True)
    b_d = torch.zeros(H.shape[1], requires_grad=True)
    opt = torch.optim.Adam([E, D, b_e, b_d], lr=1e-2)
    for _ in range(steps):
        h = H[torch.randint(0, len(H), (512,), generator=g)]
        f = F.relu((h - b_d) @ E.T + b_e)
        loss = ((h - (f @ D + b_d)) ** 2).sum(1).mean() + penalty * f.sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if keep_length:
            with torch.no_grad():
                D /= D.norm(dim=1, keepdim=True)
    with torch.no_grad():
        f = F.relu((H - b_d) @ E.T + b_e)
        unexplained = (((H - (f @ D + b_d)) ** 2).sum()
                       / ((H - H.mean(0)) ** 2).sum()).item()
    return D.detach(), f, unexplained

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `D = ...` | random directions of length 1, one **row** per latent |
# | `E`, `b_e`, `b_d` | the encoder and two extra vectors, all learned |
# | `h = ...` | 512 states, picked at random |
# | `f = ...` | the codes: how strongly each latent is used |
# | `loss = ...` | rebuild error plus penalty times the sum of codes |
# | `D /= ...` | makes every direction length 1 again |
# | `unexplained` | the share of the variation that is not rebuilt |
#
# ### Score it against the truth
#
# We know the true directions, the columns of `W`.
# For each one we take the learned direction with the highest cosine (week 3).
# A latent that is almost never used is **dead** and does not count.

# %%
# CORE: how many true directions have a learned direction close to them?
def score(directions, W_true, limit=0.95):
    cos = F.normalize(W_true, dim=0).T @ F.normalize(directions, dim=1).T
    best = cos.max(dim=1).values
    return best.mean().item(), int((best > limit).sum()), cos

def alive_latents(f):
    return (f > 1e-3).float().mean(0) > 1e-3

# %% [markdown]
# `score` compares directions. `alive_latents` marks the latents that are used.

# %%
# CORE: the two-number case needs a stricter rule for "used".
def matched_of_5(D, f):
    used = (f > 1e-2).float().mean(0) > 0.005
    return score(D[used], W, 0.98)[1]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `cos = ...` | a table of cosines: true directions against learned ones |
# | `best` | for each true direction, the closest learned one |
# | `alive_latents` | latents that are used on more than 1 state in 1,000 |
# | `matched_of_5` | keeps latents used on more than 1 state in 200, then counts matches |
#
# ### Random arrows first
#
# A score needs a baseline. In a plane, random arrows often point close to a true one.
# Here "matched" means a cosine over 0.98.

# %%
# CORE: match 8 random arrows against the 5 true directions, 1,000 times.
g = torch.Generator().manual_seed(1)
matched = [score(torch.randn(8, 2, generator=g), W, 0.98)[1] for _ in range(1000)]
print("random arrows match on average:", round(np.mean(matched), 1), "of 5")

# %% [markdown]
# ### No penalty, a good penalty, a huge penalty
#
# **Before you run it:** with penalty 0, the states are rebuilt. Are the directions found?
# And with penalty 0.2, what will the arrows do?

# %%
# CORE: eight latents on the two-number states, three penalties.
saes2 = {p: train_sae(H2, n_latents=8, penalty=p) for p in [0.0, 0.2, 1.5]}
for p, (D, f, unexplained) in saes2.items():
    found = matched_of_5(D, f)
    print(f"penalty {p:<4} matched {found} of 5   sum of codes "
          f"{f.sum(1).mean():.2f}   unexplained {unexplained:.1%}")

# %% [markdown]
# Read the three lines. Compare the number matched with the share unexplained.

# %%
# PICTURE: true directions (dashed green) and learned ones (amber). Only draws.
draw_found({f"penalty {p:g}": D[(f > 1e-2).float().mean(0) > 0.005]
            for p, (D, f, u) in saes2.items()},
           W, "The middle penalty turns the arrows onto the true directions")

# %% [markdown]
# With no penalty, the error is 0.0%, but only 1 of 5 directions is matched.
# That is worse than the random arrows.
#
# With 0.2, all 5 are matched. With 1.5, most of the state is left unexplained.
#
# Which penalty matches all five and leaves the least unexplained? Guess, then run.

# %%
# CORE: try seven penalties.
penalties = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5]
runs = [train_sae(H2, n_latents=8, penalty=p) for p in penalties]
found = [matched_of_5(D, f) for D, f, u in runs]
for p, n, (D, f, u) in zip(penalties, found, runs):
    print(f"penalty {p:<4} matched {n} of 5   unexplained {u:.1%}")

# %% [markdown]
# Only the middle penalties match all five and still rebuild well.

# %%
# PICTURE: matched directions and unexplained share. Only draws.
draw_penalties(penalties, found, [u for D, f, u in runs])

# %% [markdown]
# ### Twelve features in five numbers
#
# The same tool now works on the 12-feature toy. Here we cannot draw the states as dots.

# %%
# CORE: make the states of the 12-feature toy.
g = torch.Generator().manual_seed(9)
X = make_features(40_000, 12, 0.05, g)
X = X[X.sum(1) > 0]
H = X @ W12.T
print("states:", tuple(H.shape))
print("features present per state:", round((X > 0).float().sum(1).mean().item(), 2))

# %% [markdown]
# The tool gets only `H`. The inputs `X` stay hidden, and we use them to check.

# %%
# PICTURE: ten of these states, five numbers each. Only draws.
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.imshow(H[:10], cmap=SIGNED, vmin=-1.2, vmax=1.2, aspect="auto")
ax.set_xticks(range(5)); ax.set_xticklabels(range(1, 6))
ax.set_yticks(range(10)); ax.set_yticklabels(range(1, 11))
ax.set_xlabel("neuron"); ax.set_ylabel("state"); ax.set_title("Ten states to explain")
fig.colorbar(ax.images[0], ax=ax, label="value")
plt.tight_layout(); plt.show()

# %% [markdown]
# First two baselines: 24 random directions, and the 5 neurons with both signs.

# %%
# CORE: score the two baselines.
random24 = torch.randn(24, 5, generator=torch.Generator().manual_seed(1))
signs = torch.tensor([1.0] * 5 + [-1.0] * 5)[:, None]
for name, directions in [("24 random directions", random24),
                         ("the 5 neurons, + and -", torch.eye(5).repeat(2, 1) * signs)]:
    mean, rec, _ = score(directions, W12)
    print(f"{name:<24} mean best cosine {mean:.3f}   found {rec} of 12")

# %% [markdown]
# Now 24 latents, four penalties. A feature counts as found when its cosine is over 0.95.

# %%
# CORE: train one autoencoder per penalty.
saes = {p: train_sae(H, penalty=p) for p in [0.0, 0.03, 0.2, 1.0]}

# %% [markdown]
# This cell trains four autoencoders. The next cell prints the results.

# %%
# CORE: print one line per penalty.
print("penalty  found  mean cosine  active per state  dead  unexplained")
for p, (D, f, unexplained) in saes.items():
    alive = alive_latents(f)
    mean, rec, _ = score(D[alive], W12)
    active = (f > 1e-2).float().sum(1).mean().item()
    print(f"{p:<7} {rec:3d}/12 {mean:12.3f} {active:17.2f} {int((~alive).sum()):5d} "
          f"{unexplained:12.1%}")

# %% [markdown]
# | Column | What it says |
# |---|---|
# | found | true features with a close learned direction |
# | active per state | latents used for one state, on average (the truth is 1.3) |
# | dead | latents that are almost never used |
# | unexplained | the share that is not rebuilt |
#
# With penalty 0 the error is 0.0% and only 1 of 12 features is found.
# **A perfect copy does not show that the features are right.**
# In a real model the "found" column does not exist.
#
# With penalty 1.0, about half of the variation is left unexplained.

# %%
# PICTURE: the matches at penalty 0.2, and one latent against its feature. Only draws.
D, f, unexplained = saes[0.2]
alive = alive_latents(f)
cos = score(D[alive], W12)[2]
latent = torch.nonzero(alive)[cos.argmax(1)[3], 0]
draw_match(cos, X[:3000, 3], f[:3000, latent], feature=4)

# %% [markdown]
# In the right panel the points lie under the dashed line. Small values give 0.
# The penalty charges for every code, so all codes are a little too small.
#
# ### The training loop, line by line
#
# One clue first. You may write the point (0.9, 0) as code times arrow.
# The code costs money, and the arrow length is free.
# **Before you run it:** how do you write the point as cheaply as possible?

# %%
# CORE: the same point, written with a short and with a long arrow.
for arrow, code in [(1.0, 0.9), (9.0, 0.1)]:
    print(f"arrow {arrow:g} long, code {code}: point {arrow * code:.1f}, "
          f"charge {0.2 * code:.2f}")

# %% [markdown]
# A very long arrow and a tiny code. So the last line of the loop keeps the arrows short.
#
# Now one training step, with 8 latents and penalty 0.2. The code takes 512 states at once.

# %%
# CORE: the start of the training, the same as inside train_sae.
g = torch.Generator().manual_seed(0)
D = F.normalize(torch.randn(8, 2, generator=g), dim=1)
E = D.clone().requires_grad_(True); D.requires_grad_(True)
b_e, b_d = torch.zeros(8, requires_grad=True), torch.zeros(2, requires_grad=True)
opt = torch.optim.Adam([E, D, b_e, b_d], lr=1e-2)
h = H2[torch.randint(0, len(H2), (512,), generator=g)]

# %% [markdown]
# These are the same start values and the same first batch as in `train_sae`.

# %%
# CORE: the first three lines of the step. Look at the first state.
f = F.relu((h - b_d) @ E.T + b_e)
rebuilt = f @ D + b_d
loss = ((h - rebuilt) ** 2).sum(1).mean() + 0.2 * f.sum(1).mean()
print("first state:", h[0].numpy())
print("its codes  :", f[0].detach().numpy())
print("rebuilt    :", rebuilt[0].detach().numpy())
print(f"average of 512 states: error {((h - rebuilt) ** 2).sum(1).mean():.3f}   "
      f"charge {0.2 * f.sum(1).mean():.3f}   loss {loss.item():.3f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `f = ...` | one code per latent, never below 0 |
# | `rebuilt = ...` | adds up the directions, each times its code |
# | `loss = ...` | average squared error plus 0.2 times the sum of codes |

# %%
# CORE: the last two lines. Update the weights, then fix the lengths.
opt.zero_grad(); loss.backward(); opt.step()
print("lengths after the update:", D.detach().norm(dim=1).numpy())
with torch.no_grad():
    D /= D.norm(dim=1, keepdim=True)
print("lengths after the fix   :", D.detach().norm(dim=1).numpy())

# %% [markdown]
# The update changes the lengths a little. The last line sets them back to 1.
#
# ### Forget one line
#
# **Before you run it:** what happens if the directions are never made short again?
# Will the error look better or worse?

# %%
# CORE: the same training with and without the length fix.
loops = {"with the fix": saes2[0.2],
         "line forgotten": train_sae(H2, n_latents=8, penalty=0.2, keep_length=False)}
for name, (D, f, unexplained) in loops.items():
    found = matched_of_5(D, f)
    print(f"{name:<15} matched {found} of 5  sum of codes {f.sum(1).mean():.2f}  "
          f"longest direction {D.norm(dim=1).max():.1f}  unexplained {unexplained:.1%}")

# %% [markdown]
# Compare the two lines: matched directions, direction length and error.

# %%
# PICTURE: the directions of both runs. Only draws. Look at the axis numbers.
draw_found({name: D[(f > 1e-2).float().mean(0) > 0.005]
            for name, (D, f, u) in loops.items()}, W,
           "Without the fix, the arrows grow and the truth is lost")

# %% [markdown]
# The arrows grew and the codes shrank. Then the penalty has little left to charge.
# The error looks better, but only 1 of 5 directions is found.
#
# > **Keep this.** A sparse autoencoder pays for every active latent. So the cheapest
# > description uses the true directions. A small error alone does not show that.
#
# ## 4. Find the earlier copy
#
# A story names "Mira Okafor" once. After the next "Mira", a good guess is "Okafor".
#
# The rule is: **find an earlier copy of the current token. Predict the token after it.**
# A head that does this is called an **induction head**.
#
# Our task: a random block of 7 to 12 letters repeats. The block length changes.
# So counting back a fixed number of places does not work.

# %%
# CORE: make sequences in which a random block of letters repeats.
VOCAB, LENGTH = 24, 24
NAMES = "abcdefghijklmnopqrstuvwx"

def make_repeats(n, generator, period=None):
    P = (torch.full((n,), period) if period
         else torch.randint(7, 13, (n,), generator=generator))
    block = torch.rand(n, VOCAB, generator=generator).argsort(1)   # no letter twice
    return block.gather(1, torch.arange(LENGTH)[None] % P[:, None]), P

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `P` | the block length of each sequence |
# | `block` | the 24 letters in a random order |
# | `block.gather(...)` | repeats the first `P` letters until 24 places are full |

# %%
# PICTURE: three sequences of the task. Only draws.
demo, demo_P = make_repeats(3, torch.Generator().manual_seed(12))
draw_sequences(demo, demo_P, NAMES)

# %% [markdown]
# Here is the example of the lesson page: the block `e t f c d r l s`, three times.

# %%
# CORE: the running example: token numbers (x8), block length (P8), letters (seq).
x8, P8 = make_repeats(1, torch.Generator().manual_seed(4), period=8)
seq = [NAMES[t] for t in x8[0]]

# %%
# PICTURE: the running example. Only draws.
draw_sequences(x8, P8, NAMES)

# %% [markdown]
# **Before you run anything:** in `k r a m k r a m k`, what comes next?
# Which earlier letter did you look at?
#
# The next letter is r. You looked at the earlier k, then one place further.
#
# ### The model: two layers, one head each

# %%
# CORE: one attention head.
class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False)
                                          for _ in range(4)]
        for layer in (self.q, self.k, self.v, self.o):
            nn.init.normal_(layer.weight, std=d ** -0.5)
    def forward(self, h):
        n = h.shape[1]
        scores = self.q(h) @ self.k(h).transpose(-2, -1) / math.sqrt(h.shape[-1])
        future = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        self.pattern = scores.masked_fill(future, -1e9).softmax(-1)
        return self.o(self.pattern @ self.v(h))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `q`, `k`, `v`, `o` | queries, keys, values and output, as in week 9 |
# | `scores` | how well each query fits each key |
# | `future` | marks the later positions, which a head may not see |
# | `self.pattern` | the attention weights, kept so that we can look at them |
# | `return` | the values that were looked at, turned by `o` |

# %%
# CORE: a model made only of attention heads, one per layer.
class AttentionOnly(nn.Module):
    def __init__(self, layers=2, d=32):
        super().__init__()
        self.token = nn.Embedding(VOCAB, d)
        self.position = nn.Embedding(LENGTH, d)
        nn.init.normal_(self.token.weight, std=0.5)
        nn.init.normal_(self.position.weight, std=0.5)
        self.heads = nn.ModuleList([Head(d) for _ in range(layers)])
        self.readout = nn.Linear(d, VOCAB, bias=False)
    def forward(self, x, remove=()):
        h = self.token(x) + self.position.weight
        for i, head in enumerate(self.heads):
            out = head(h)
            h = h if i in remove else h + out
        return self.readout(h)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `token`, `position` | a vector for each letter and for each place |
# | `heads` | the layers, one head in each |
# | `readout` | turns a state into one score per letter |
# | `h = h + out` | adds the head's output to the state (the residual stream) |
# | `remove` | switches a layer off by not adding its output |

# %%
# CORE: the loss on the part that can be predicted.
def repeat_loss(model, x, P, remove=()):
    logits = model(x, remove)[:, :-1].reshape(-1, VOCAB)
    losses = F.cross_entropy(logits, x[:, 1:].reshape(-1), reduction="none")
    seen = torch.arange(LENGTH - 1)[None] >= P[:, None]    # the letter appeared before
    return losses.view(len(x), -1)[seen].mean()

# %% [markdown]
# In the first copy nothing can be predicted. So the loss counts only later places.
#
# ### Two scores for two kinds of head
#
# - **Previous-token score:** attention from a place to the one before it.
# - **Induction score:** attention from a place to the places right after earlier copies.

# %%
# CORE: measure the two scores for every head.
def head_scores(model, x, P):
    model(x)
    t = torch.arange(1, 7)                          # the shortest block has 7 letters
    after_copy = (x[:, :, None] == torch.roll(x, 1, dims=1)[:, None, :]).float()
    after_copy[:, :, 0] = 0
    after_copy = after_copy * torch.tril(torch.ones(LENGTH, LENGTH))
    later = torch.arange(LENGTH)[None] >= P[:, None]
    return [(h.pattern[:, t, t - 1].mean().item(),
             (h.pattern * after_copy).sum(-1)[later].mean().item())
            for h in model.heads]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `after_copy` | 1 where the letter just before place j equals the letter at place t |
# | `later` | the places in the second copy and after |
# | first number returned | weight on the place before, in the first block |
# | second number returned | weight on the places after earlier copies |

# %%
# CORE: note the loss and the scores on 200 fixed test sequences.
xv, Pv = make_repeats(200, torch.Generator().manual_seed(777))

def record(model, step):
    with torch.no_grad():
        return step, repeat_loss(model, xv, Pv).item(), head_scores(model, xv, Pv)

# %% [markdown]
# `record` returns the step, the loss and the two scores of each head.

# %%
# CORE: one training step on 64 new sequences.
def update(model, opt, g):
    x, P = make_repeats(64, g)
    opt.zero_grad(); repeat_loss(model, x, P).backward(); opt.step()

# %% [markdown]
# The step draws new sequences, measures the loss and changes the weights once.

# %%
# CORE: train a model and keep a record every 20 steps.
def train_repeats(layers, steps=400, seed=0):
    torch.manual_seed(seed)
    model, g = AttentionOnly(layers), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    history = []
    for step in range(steps + 1):
        if step % 20 == 0:
            history.append(record(model, step))
        update(model, opt, g)
    return model.requires_grad_(False), history

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `torch.manual_seed` | fixes the random start weights |
# | `history.append` | keeps the loss and the scores, every 20 steps |
# | `update` | one training step |

# %%
# CORE: train one model with one layer and one with two layers.
one_layer, hist1 = train_repeats(1)
model, hist2 = train_repeats(2)
print(f"guessing: {math.log(VOCAB):.2f}")
print(f"one layer : loss {hist1[-1][1]:.2f}")
print(f"two layers: loss {hist2[-1][1]:.2f}")

# %% [markdown]
# One layer cannot solve the task. Two layers can.
#
# ### Watch the two heads on the example
#
# **Before you run it:** position 11 holds an f. Which place should layer 2 look at?

# %%
# CORE: run the example and look at position 4 and position 11.
probs = model(x8)[0].softmax(-1)
P1, P2 = model.heads[0].pattern[0], model.heads[1].pattern[0]
print(f"layer 1, position 4 ({seq[3]}) looks at position 3 ({seq[2]}): {P1[3, 2]:.2f}")
j = P2[10].argmax().item()
print(f"layer 2, position 11 ({seq[10]}) looks at position {j + 1} ({seq[j]}): "
      f"{P2[10, j]:.2f}")
best = probs[10].argmax().item()
print(f"model says '{NAMES[best]}' with {probs[10, best]:.2f}, truth '{seq[11]}'")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `probs` | the chance of each next letter, at every position |
# | `P1`, `P2` | the attention weights of layer 1 and layer 2 |
# | `P2[10]` | the weights of the 11th position (index 10) |
#
# Layer 1 writes a label: "the token before me was f".
# Layer 2 asks: "whose label is f?" It finds position 4 and copies the c that stands there.

# %%
# PICTURE: the two attention tables. Only draws.
draw_patterns([P1, P2], seq, ["layer 1: look one place back",
                              "layer 2: look after the earlier copy"])

# %% [markdown]
# Layer 1 has a line right under the diagonal in the first positions.
# The line fades after about position 12. Labels are only needed on the first copy.
#
# Layer 2 shows sharp diagonals in the later copies.
#
# **Your turn.** The sequence is `p k d r m p k`.
# Where does the induction head look from the last place, and what does it predict?
#
# It looks at the d, the place after the earlier k, and predicts d.
#
# ### Which predictions are right?
#
# **Before you run it:** at position 4 the letter c appears for the first time.
# What will the model do: say it does not know, or answer with confidence?

# %%
# CORE: check the prediction at every position.
for t in range(LENGTH - 1):
    best = probs[t].argmax().item()
    mark = "right" if best == x8[0, t + 1] else "wrong"
    print(f"{t + 1:2d} {seq[t]} -> {NAMES[best]} {probs[t, best]:.2f} {mark}",
          end="   |   " if t % 3 < 2 else "\n")

# %% [markdown]
# At position 4 the model says t with 1.00, and it is wrong.
# It was never trained on the first copy.
# From position 9, where the second copy starts, every prediction is right.
#
# ### Remove a layer
#
# **Before you run it:** layer 1 only looks one place back. What happens without it?

# %%
# CORE: remove layer 1 on the example.
seq_loss = repeat_loss(model, x8, P8).item()
without = repeat_loss(model, x8, P8, remove=(0,)).item()
p = model(x8, remove=(0,))[0, 10].softmax(-1)
print(f"loss on this sequence: {seq_loss:.2f} -> {without:.2f}")
print(f"largest weight of position 11: {model.heads[1].pattern[0, 10].max():.2f}")
print(f"model says '{NAMES[p.argmax()]}' with {p.max():.2f}, truth '{seq[11]}'")

# %% [markdown]
# Without layer 1, layer 2 has no labels to search. So it cannot find the place.
#
# ### Test many sequences
#
# **Before you run it:** will removing layer 2 hurt more or less than removing layer 1?

# %%
# CORE: the two scores and the loss on 500 new sequences.
xt, Pt = make_repeats(500, torch.Generator().manual_seed(55))
scores = head_scores(model, xt, Pt)
print(f"previous-token score of layer 1: {scores[0][0]:.2f}")
print(f"induction score of layer 2     : {scores[1][1]:.2f}")
for label, remove in [("intact", ()), ("without layer 1", (0,)),
                      ("without layer 2", (1,))]:
    print(f"{label:<16} loss {repeat_loss(model, xt, Pt, remove).item():.2f}")

# %% [markdown]
# Removing either head destroys the skill. Both losses are higher than guessing (3.18).
#
# So the damaged model is wrong with confidence. The two heads are one **circuit**.
#
# ### The circuit arrives suddenly
#
# **Before you run it:** the loss goes from 3.27 to 2.45 in the first 60 steps.
# What happens in the next 40 steps?

# %%
# CORE: print the record from step 0 to 140.
for step, loss, ((prev, _), (_, induct)) in hist2[:8]:
    print(f"step {step:3d}  loss {loss:.3f}  previous-token {prev:.3f}  "
          f"induction {induct:.3f}")

# %% [markdown]
# The loss and both scores change most between step 60 and step 100.

# %%
# PICTURE: loss and scores over training. Only draws.
draw_training(hist1, hist2)

# %% [markdown]
# Half a circuit earns little. When both halves start to work, the loss falls fast.
# The one-layer model stays at 1.75.
#
# Researchers reported a similar bump in larger models.
# They argued that such heads help a model learn from examples in the prompt.
#
# > **Keep this.** An induction circuit has two heads. The first labels each position
# > with the token before it. The second looks for the label that equals the current
# > token, and copies what stands there.
#
# ## 5. Read the rule in the weights
#
# A head does two things. Queries and keys decide **where to look**.
# Values and output decide **what to copy**.
#
# Both can be written as a table of 24 rows and 24 columns, without any input.
#
# **Before you run it:** in how many rows will the diagonal hold the largest value?

# %%
# CORE: build the two tables from the weights alone.
with torch.no_grad():
    E = model.token.weight                                  # one row per letter
    h1, h2 = model.heads
    # what to copy: row a holds the letter scores when the head looks at letter a
    copy_table = model.readout(h2.o(h2.v(E)))
    # the label that layer 1 writes when it looks at letter b
    label = h1.o(h1.v(E))
    # where to look: row a holds the score of a place with label b
    match_table = h2.q(E) @ h2.k(label).T

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `E` | the vector of each of the 24 letters |
# | `copy_table` | sends each letter through layer 2's values, output and readout |
# | `label` | the vector that layer 1 writes after seeing a letter |
# | `match_table` | the query of each letter times the key of each label |

# %%
# CORE: count the rows where the largest value lies on the diagonal.
diag = torch.arange(VOCAB)
print("where to look:", int((match_table.argmax(1) == diag).sum()), "of 24 rows")
print("what to copy :", int((copy_table.argmax(1) == diag).sum()), "of 24 rows")

# %% [markdown]
# Look at two rows: the letter f in the first table, the letter c in the second.

# %%
# CORE: the two largest values of one row in each table.
for name, table, letter in [("where to look, f", match_table, "f"),
                            ("what to copy,  c", copy_table, "c")]:
    top = table[NAMES.index(letter)].topk(2)
    print(f"{name}: " + ",  ".join(f"{NAMES[i]} {v:.1f}" for v, i in
                                    zip(top.values.tolist(), top.indices.tolist())))

# %% [markdown]
# The label f scores about twice as high as the next one. The letter c wins clearly.
#
# Which letter has the weakest value on the diagonal of the first table?

# %%
# CORE: the diagonal of the table that says where to look.
d = match_table.diagonal()
print(f"smallest {d.min():.1f} (letter {NAMES[d.argmin()]}), largest {d.max():.1f}")

# %% [markdown]
# Even the weakest letter has a high value on the diagonal.

# %%
# PICTURE: the two tables. Only draws.
draw_tables(match_table, copy_table, NAMES)

# %% [markdown]
# Together the two tables are the rule.
# Look for the label that equals the current letter, and copy the letter that stands there.
# When a later head reads what an earlier head wrote, the two heads **compose**.
#
# A finished explanation needs four things:
# a rule in words, the parts, an intervention, and weights that do the rule.
#
# Larger circuits have dozens of parts. Some are backups that wake up when you remove
# another part. Such an explanation covers most of the behavior, not all.
#
# > **Keep this.** Queries and keys decide where a head looks. Values and output decide
# > what it copies. Heads that read each other together form a circuit.
#
# ## 6. Push a direction
#
# If a direction carries a meaning, adding it should change the behavior.
# **Steering** adds $\alpha$ times a direction $v$ to the state: $h \leftarrow h + \alpha v$.
#
# ### The sentences
#
# We train a small language model. The first word sets the mood.
# After a neutral first word, both moods are equally likely.

# %%
# CORE: the words and the rule that writes a sentence.
CUES = {"good": ["lovely", "great"], "bad": ["awful", "dreadful"],
        "neutral": ["today", "later"]}
NOUNS = ["film", "food", "trip", "day"]
GOOD, BAD = ["warm", "bright", "sweet", "calm"], ["cold", "grim", "sour", "harsh"]
WORDS = sum(CUES.values(), []) + ["the"] + NOUNS + ["was"] + GOOD + BAD + ["and", "."]
ID = {w: i for i, w in enumerate(WORDS)}
rng = np.random.default_rng(0)

# %% [markdown]
# There are 22 words. `ID` gives each word its number.

# %%
# CORE: one random sentence.
def sentence(mood=None):
    mood = mood or rng.choice(["good", "bad", "neutral"])
    good_mood = mood == "good" or (mood == "neutral" and rng.random() < 0.5)
    pool = GOOD if good_mood else BAD
    return [rng.choice(CUES[mood]), "the", rng.choice(NOUNS), "was",
            rng.choice(pool), "and", rng.choice(pool), "."]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `mood` | picks good, bad or neutral at random, if you give none |
# | `pool` | the list of adjectives that fits the mood |
# | `return` | first word, noun and two adjectives, as a list of words |

# %%
# PICTURE: six example sentences. Only draws.
demo_rng, rng = rng, np.random.default_rng(3)     # leave the training generator as is
draw_sentences([sentence(m) for m in
                ["good", "good", "bad", "bad", "neutral", "neutral"]])
rng = demo_rng

# %% [markdown]
# ### The model

# %%
# CORE: a language model with one attention head and one small network.
class TinyLM(nn.Module):
    def __init__(self, d=24):
        super().__init__()
        self.token, self.position = nn.Embedding(len(WORDS), d), nn.Embedding(8, d)
        nn.init.normal_(self.token.weight, std=0.3)
        nn.init.normal_(self.position.weight, std=0.3)
        self.attention = Head(d)
        self.mlp = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, d))
        self.readout = nn.Linear(d, len(WORDS), bias=False)
    def state(self, x):
        h = self.token(x) + self.position.weight[:x.shape[1]]
        h = h + self.attention(h)
        return h + self.mlp(h)
    def forward(self, x, steer=0.0):
        return self.readout(self.state(x) + steer)     # steer is added at every place

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `attention`, `mlp` | the two parts of the one block |
# | `state` | the vector at each position, after the block |
# | `forward` | adds `steer` to every state, then scores every word |

# %%
# CORE: build the language model and its optimizer.
encode = lambda sentences: torch.tensor([[ID[w] for w in s] for s in sentences])
torch.manual_seed(0)
lm = TinyLM()
opt = torch.optim.Adam(lm.parameters(), lr=5e-3)

# %% [markdown]
# `encode` turns lists of words into a table of word numbers.

# %%
# CORE: train the language model.
for step in range(601):
    opt.param_groups[0]["lr"] = 5e-3 * (1 - step / 650)    # the learning rate falls
    batch = encode([sentence() for _ in range(64)])
    logits = lm(batch[:, :-1]).reshape(-1, len(WORDS))
    loss = F.cross_entropy(logits, batch[:, 1:].reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()

# %% [markdown]
# Each step writes 64 new sentences. The model learns to predict every next word.

# %%
# CORE: freeze the model and check it.
lm.requires_grad_(False)
print("final loss:", round(loss.item(), 2))
print("a training sentence:", " ".join(sentence()))

# %% [markdown]
# ### Find the direction
#
# A **difference of means** takes the average state for one property,
# minus the average state without it. We use the state at the word "was".
# There the model is about to choose an adjective.

# %%
# CORE: average the states after pleasant and after unpleasant openings.
good = encode([sentence("good")[:4] for _ in range(200)])
bad = encode([sentence("bad")[:4] for _ in range(200)])
direction = lm.state(good)[:, -1].mean(0) - lm.state(bad)[:, -1].mean(0)
print("length of the direction:", round(direction.norm().item(), 2))
print("length of a typical state:",
      round(lm.state(good)[:, -1].norm(dim=1).mean().item(), 2))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `good`, `bad` | 200 openings each, up to the word "was" |
# | `direction` | the average of one group minus the average of the other |

# %%
# PICTURE: the 400 states, each measured along the direction. Only draws.
unit = direction / direction.norm()
draw_projections((lm.state(good)[:, -1] @ unit).numpy(),
                 (lm.state(bad)[:, -1] @ unit).numpy())

# %% [markdown]
# The readout is linear. So the direction raises each word's score by a fixed amount.
#
# **Before you run it:** "warm" rises by 5.4 per unit, and "cold" changes by -7.6.
# With alpha 0.5, how far do the two move apart?

# %%
# CORE: what the direction does to two words.
push = lm.readout(direction)
print(f"warm {push[ID['warm']]:+.1f} per unit, cold {push[ID['cold']]:+.1f} per unit")
print(f"apart at alpha 0.5: {0.5 * (push[ID['warm']] - push[ID['cold']]):.1f}")

# %% [markdown]
# ### Add it, and watch the words
#
# **Before you run it:** which way does a positive alpha push a neutral prompt?

# %%
# CORE: the probability of pleasant and of unpleasant adjectives.
good_ids, bad_ids = [ID[w] for w in GOOD], [ID[w] for w in BAD]

def adjective_mass(prompt, alpha, vector=None):
    vector = direction if vector is None else vector
    p = lm(encode([prompt]), alpha * vector)[0, -1].softmax(-1)
    return p[good_ids].sum().item(), p[bad_ids].sum().item()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `alpha * vector` | the direction, made weaker or stronger |
# | `[0, -1]` | the scores after the last word |
# | `return` | the total chance of the four pleasant and the four unpleasant words |

# %%
# CORE: steer the neutral prompt "today the film was".
for alpha in [-1.0, -0.5, 0.0, 0.5, 1.0]:
    a, c = adjective_mass("today the film was".split(), alpha)
    print(f"alpha {alpha:+.1f}   pleasant {a:.2f}   unpleasant {c:.2f}")

# %% [markdown]
# Without steering the two moods are close to equal. Half the difference of means is enough.
#
# A harder case: the prompt says "awful".
# **Before you run it:** at which strength do the pleasant words win: 0.1, 0.5 or never?
#
# A control: a random direction of the same length, made with seed 3.

# %%
# CORE: an explicit cue, the mood direction and a random direction.
random_dir = torch.randn(24, generator=torch.Generator().manual_seed(3))
random_dir = random_dir / random_dir.norm() * direction.norm()
prompt_awful = "awful the film was".split()
for alpha in [0.0, 0.1, 0.5]:
    a, c = adjective_mass(prompt_awful, alpha)
    print(f"mood   alpha {alpha}: pleasant {a:.2f}  unpleasant {c:.2f}")
a, c = adjective_mass(prompt_awful, 0.5, random_dir)
print(f"random alpha 0.5: pleasant {a:.2f}  unpleasant {c:.2f}")

# %% [markdown]
# The random direction does not turn the mood. So the effect belongs to the mood direction.
#
# ### What does it damage?
#
# After "awful the film", the only right next word is "was".
# **Before you run it:** does the grammar survive strength 5?

# %%
# CORE: the chance of "was" after "awful the film".
for alpha in [0.0, 1.0, 2.0, 4.0, 5.0]:
    p = lm(encode([["awful", "the", "film"]]), alpha * direction)[0, -1].softmax(-1)
    print(f"alpha {alpha:.0f}: 'was' {p[ID['was']]:.2f}")

# %% [markdown]
# Now we measure the effect and the damage together. The prompt is "awful the film was cold".
# Grammar is the average chance of the right word after "the", "film" and "cold".

# %%
# CORE: pleasant chance and grammar chance for one strength.
prompt = ["awful", "the", "film", "was", "cold"]

def report(alpha):
    p = lm(encode([prompt]), alpha * direction)[0].softmax(-1)
    pleasant = p[3, good_ids].sum().item()
    grammar = (p[1, [ID[n] for n in NOUNS]].sum()
               + p[2, ID["was"]] + p[4, ID["and"]]).item() / 3
    return pleasant, grammar

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `p[3, ...]` | the chance of pleasant words after "was" |
# | `grammar` | average chance of a noun, of "was" and of "and" at their places |

# %%
# CORE: try strengths from 0 to 6.
for a in [0.0, 1.0, 2.0, 4.0, 6.0]:
    pleasant, grammar = report(a)
    print(f"alpha {a:.0f}   pleasant {pleasant:.2f}   grammatical {grammar:.2f}")

# %% [markdown]
# The pleasant chance rises first. At high strength both numbers fall.

# %%
# PICTURE: the window. Only draws.
alphas = np.linspace(0, 6, 25)
draw_window(alphas, np.array([report(a) for a in alphas]))

# %% [markdown]
# There is a useful window. At 1 to 2 the mood is turned.
#
# Too much, and the added vector drowns the rest of the state.
# At 4 the pleasant words have little chance left, and the grammar breaks.
#
# **Your turn.** After "awful the film was cold", the right next word is "and".
# What is the largest strength at which "and" still has more than 0.90?

# %%
# CORE: search in steps of 0.1.
def and_chance(alpha):
    return lm(encode([prompt]), alpha * direction)[0, -1].softmax(-1)[ID["and"]].item()

best = max(a for a in np.round(np.arange(0, 6.05, 0.1), 1) if and_chance(a) > 0.90)
for a in [best, round(best + 0.1, 1)]:
    print(f"alpha {a}: 'and' {and_chance(a):.2f}")

# %% [markdown]
# > **Keep this.** Adding a direction is a test of its meaning. Report the effect, the
# > damage to everything else, and what a random direction of the same length does.
#
# A politeness direction at strength 8 makes answers polite and partly ungrammatical.
# What is your next step?
#
# Try smaller strengths. Measure politeness, grammar and a random direction.
#
# ## On your own machine
#
# With a pretrained model, you add a steering vector inside a forward hook on a middle
# layer. In outline:
#
# ```python
# # model: any causal language model from the transformers library, already loaded
# layer = model.transformer.h[6]                      # GPT-2 naming; other families differ
# def add_vector(module, inputs, output):
#     hidden = output[0] if isinstance(output, tuple) else output
#     hidden = hidden + 4.0 * vector                  # a difference of means at this layer
#     return (hidden,) + output[1:] if isinstance(output, tuple) else hidden
# handle = layer.register_forward_hook(add_vector)
# # ... generate text ...
# handle.remove()
# ```
#
# Published sparse autoencoders for real models have thousands to millions of latents.
# They are trained on billions of states. The loss is yours, or a close relative.
#
# ## The page to keep
#
# | Tool or idea | What it says | The number that tests it |
# |---|---|---|
# | Superposition | rare features share few dimensions | 5 of 5 stored in 2 numbers |
# | Polysemantic neurons | one neuron, many features | neuron 2 answers to 10 |
# | Sparse autoencoder | pay per active latent | 12 of 12 found at penalty 0.2 |
# | Induction circuit | label, then match and copy | loss 0.01 to 6.15 without layer 1 |
# | Weight tables | the rule is in the weights | 24 of 24 rows, twice |
# | Steering | add a direction and watch | effect, damage, random control |
#
# - Rare features let a model store more directions than it has dimensions.
# - So a single neuron often means many things. Directions are the better unit.
# - A sparse autoencoder can find the directions, if the penalty is right.
# - A small error alone does not show that the features are right.
# - Induction is a circuit of two heads.
# - Steering turns a direction into a test of its meaning.
#
# Next: build each piece in the practice notebook.
