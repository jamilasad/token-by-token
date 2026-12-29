# %% [markdown]
# # Week 11 · Making deep networks train
#
# Your networks so far had one or two hidden layers. A language model has dozens.
#
# Stack twenty layers with careless starting weights, and the network learns nothing. This week you measure why. Then you repair it, one step at a time.
#
# **What we build**
#
# 1. A measurement of the signal through 20 layers
# 2. The starting scale of the weights
# 3. Layer norm and batch norm by hand
# 4. A 24-layer network that learns nothing, and its repair
# 5. Dropout, and a model that learns its data by heart
# 6. Weight decay and AdamW
# 7. A schedule for the learning rate
# 8. Gradient clipping, and everything in one loop
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS:` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning**
#
# | Color | Meaning |
# |---|---|
# | Blue | a value |
# | Amber | a weight, or the group of numbers that we average |
# | Rose | a gradient, and a mistake |
# | Orange | the learning rate |
# | Green | right, fixed, with shortcuts |
#
# In pictures with two classes, class 0 is a blue circle and class 1 is an orange square.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Standard deviation and variance (week 5):** how far numbers lie from their mean. The variance is its square.
# - **The loss for two classes (week 7):** a model that guesses 50/50 gets the loss 0.693, which is the natural logarithm of 2.
# - **Gradient descent and Adam (week 6):** small steps against the slope. Adam gives each weight its own step size.
# - **ReLU, tanh and saturation (week 9):** a saturated unit is stuck near −1 or 1, and passes almost no gradient.
# - **Overfitting (week 9):** the model learns its training data by heart and fails on new data.
# - **`nn.Module` and `eval()` (week 10):** a model class, and the switch for answering.
#
# One example for spread: the numbers 1, 1, 5, 5 have the mean 3. Each lies 2 away from it, so the standard deviation is 2.
#
# All random numbers have a fixed **seed**, and everything runs on the processor (the CPU). On another machine some results can differ a little.

# %%
# CORE: load the libraries.
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=3, sci_mode=False)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, ROSE, ORANGE = "#2747D4", "#B7791F", "#C62F45", "#E8710A"
GREEN, GRAY, INK = "#17694A", "#8A92A6", "#333B55"
PALE_BLUE, PALE_AMBER, PALE_ROSE = "#DCE2FA", "#FBE9B7", "#F8DDE1"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def tidy(v):
    """A number that is comfortable to read."""
    if v >= 100:
        return f"{v:,.0f}"
    if v >= 0.001:
        return f"{v:.2g}"
    return f"{v:.1e}"


def _blank(ax, xlim, ylim, title):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off"); ax.set_title(title)


def _cell(ax, x, y, text, fc="white", ec=GRAY, color=INK, lw=1.2, w=1.0):
    ax.add_patch(plt.Rectangle((x, y), w, 1, facecolor=fc, edgecolor=ec, lw=lw))
    ax.text(x + w / 2, y + 0.5, text, ha="center", va="center", color=color)


def draw_signal(act, name):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, g in zip(axes, [0.5, 1.0, math.sqrt(2), 2.5]):
        forward, back, _ = signal_through(g, act)
        layers = range(1, len(forward) + 1)
        ax.plot(layers, forward, "-o", color=BLUE, ms=3, label="values, going forward")
        ax.plot(layers, back, "--s", color=ROSE, ms=3, label="gradients, coming back")
        ax.axhline(1, color=GRAY, lw=1, ls=":")
        ax.set_yscale("log"); ax.set_ylim(1e-10, 1e6); ax.set_xlabel("layer")
        ax.set_title(f"{name}, scale g = {g:.3g}")
    axes[0].set_ylabel("size (RMS)")
    plt.tight_layout()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.02))
    plt.show()


def draw_saturation(outputs):
    fig, axes = plt.subplots(1, len(outputs), figsize=(9, 2.9), sharey=True)
    for ax, (name, x) in zip(axes, outputs.items()):
        ax.hist(x.flatten().numpy(), bins=50, range=(-1, 1), color=BLUE)
        ax.set_title(name); ax.set_xlabel("value after layer 20")
    axes[0].set_ylabel("how many values")
    plt.tight_layout(); plt.show()


def draw_sums(piles):
    fig, axes = plt.subplots(1, len(piles), figsize=(11, 3.0))
    for ax, (name, z) in zip(np.atleast_1d(axes), piles.items()):
        ax.hist(z.numpy(), bins=50, color=BLUE)
        ax.set_title(name); ax.set_xlabel("value of the sum")
    plt.tight_layout(); plt.show()


def draw_table(x, marks):
    """marks: list of (title, kind, number), kind is 'row' or 'column'."""
    fig, axes = plt.subplots(1, len(marks), figsize=(5.0 * len(marks), 2.9))
    for ax, (title, kind) in zip(np.atleast_1d(axes), marks):
        for i in range(4):
            ax.text(-0.3, 3.5 - i, f"x{i + 1}", ha="right", va="center")
            ax.text(i + 0.5, 4.3, f"f{i + 1}", ha="center")
            for j in range(4):
                hit = (i == 0) if kind == "row" else (j == 0)
                _cell(ax, j, 3 - i, f"{x[i, j].item():g}",
                      PALE_AMBER if hit else PALE_BLUE, AMBER if hit else BLUE,
                      lw=2.4 if hit else 1.0)
        _blank(ax, (-1.2, 4.2), (-0.1, 4.9), title)
    plt.tight_layout(); plt.show()


def draw_roads(a=0.5, b=0.5):
    fig, ax = plt.subplots(figsize=(9, 3.0))
    for x, text in [(0, "x"), (3, "h"), (6, "y")]:
        ax.text(x, 1, text, ha="center", va="center", zorder=3,
                bbox=dict(boxstyle="round,pad=0.5", fc=PALE_BLUE, ec=BLUE, lw=1.5))
    for x0, slope in [(0, a), (3, b)]:
        ax.annotate("", (x0 + 2.7, 1.0), (x0 + 0.3, 1.0), arrowprops=dict(
            arrowstyle="->", color=INK, lw=1.5))
        ax.text(x0 + 1.5, 1.2, f"block, slope {slope}", ha="center", color=INK)
        ax.annotate("", (x0 + 3, 0.7), (x0, 0.7), arrowprops=dict(
            arrowstyle="->", color=GREEN, lw=2.5,
            connectionstyle="arc3,rad=0.3"))
        ax.text(x0 + 1.5, -0.12, "shortcut, slope 1", ha="center", color=GREEN)
    ax.text(3, 1.8, f"four roads: 1 + {a} + {b} + {a * b} = {(1 + a) * (1 + b)}",
            ha="center", color=INK, fontweight="bold")
    _blank(ax, (-0.6, 6.8), (-0.4, 2.0), "Two blocks with shortcuts")
    plt.show()


def draw_spiral(x, t, title):
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for c, mark, color in [(0, "o", BLUE), (1, "s", ORANGE)]:
        here = t[:, 0] == c
        ax.scatter(x[here, 0], x[here, 1], marker=mark, color=color, s=20,
                   edgecolor="white", lw=0.4, label=f"class {c}")
    ax.set_aspect("equal"); ax.set_xlabel("input 1"); ax.set_ylabel("input 2")
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.show()


def draw_repairs(runs):
    styles = {"PyTorch default": (ROSE, "-"), "Kaiming": (AMBER, "-"),
              "Kaiming + norm": (BLUE, "--"), "Kaiming + shortcuts": (GRAY, "-."),
              "all three": (GREEN, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for name, (losses, grads) in runs.items():
        color, ls = styles[name]
        axes[0].plot(range(1, len(grads) + 1), grads, color=color, ls=ls, lw=2)
        axes[1].plot(np.convolve(losses, np.ones(10) / 10, mode="valid"),
                     color=color, ls=ls, lw=2, label=name)
    axes[0].set_yscale("log"); axes[0].set_xlabel("block")
    axes[0].set_ylabel("gradient size"); axes[0].set_title("Gradients at step 1")
    axes[1].set_yscale("log"); axes[1].set_xlabel("training step")
    axes[1].set_ylabel("loss"); axes[1].set_title("Loss, average of 10 steps")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout(); plt.show()


def draw_dropout(ones, mask, p):
    rows = [("in", ones), ("removed", ones * mask), ("scaled", ones * mask / (1 - p))]
    fig, ax = plt.subplots(figsize=(9.5, 2.7))
    for i, (name, v) in enumerate(rows):
        y = 2.4 - 1.2 * i
        ax.text(-0.3, y + 0.5, name, ha="right", va="center")
        for j, value in enumerate(v.tolist()):
            zero = value == 0
            _cell(ax, j, y, f"{value:g}", PALE_ROSE if zero else PALE_BLUE,
                  ROSE if zero else BLUE)
        ax.text(10.4, y + 0.5, f"sum {v.sum().item():g}", va="center")
    _blank(ax, (-2.2, 12.2), (-0.1, 3.6), f"Ten activations, p = {p}")
    plt.show()


def draw_overfit(curves):
    styles = {"nothing": (ROSE, "-"), "dropout 0.3": (AMBER, "--"),
              "weight decay 1.0": (BLUE, "-."), "both": (GREEN, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for name, curve in curves.items():
        color, ls = styles[name]
        steps = np.arange(len(curve)) * 50
        for ax, column in zip(axes, [0, 1]):
            ax.plot(steps, curve[:, column], color=color, ls=ls, lw=2, label=name)
    axes[0].set_title("Loss on the 60 training points")
    axes[1].set_title("Loss on 1,000 new points")
    for ax in axes:
        ax.set_xlabel("training step"); ax.set_ylim(0, 2.2)
    axes[0].set_ylabel("loss"); axes[0].legend()
    plt.tight_layout(); plt.show()


def draw_decay(good, bad):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), sharey=True)
    for ax, path, title in [(axes[0], bad, "penalty in the gradient (mistake)"),
                            (axes[1], good, "decay on its own line (fixed)")]:
        ax.plot(path[:, 0], color=AMBER, lw=2.6, label="A: large gradients")
        ax.plot(path[:, 1], color=AMBER, lw=2.6, ls=":", label="B: small gradients")
        ax.set_title(title); ax.set_xlabel("step"); ax.set_ylim(1, 2.1)
        ax.legend(loc="lower left")
    axes[0].set_ylabel("weight")
    plt.tight_layout(); plt.show()


def draw_schedule(cosine, line, warmup):
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    ax.axvspan(0, warmup, color=PALE_AMBER, label="warmup")
    ax.plot(cosine, color=ORANGE, lw=2.6, label="cosine decay")
    ax.plot(line, color=GRAY, lw=1.8, ls="--", label="straight line")
    ax.set_xlabel("training step"); ax.set_ylabel("learning rate")
    ax.set_title("A run of 1,000 steps"); ax.legend()
    plt.show()


def draw_clip(cases, limit=1.0):
    fig, axes = plt.subplots(1, len(cases), figsize=(11, 3.6))
    for ax, g in zip(axes, cases):
        short = clip(g, limit)
        ax.add_patch(plt.Circle((0, 0), limit, fill=False, color=GRAY, ls="--"))
        ax.annotate("", g.tolist(), (0, 0), arrowprops=dict(
            arrowstyle="-|>", color=ROSE, lw=2, shrinkA=0, shrinkB=0))
        top = max(limit, g.max().item()) * 1.15
        if limit < 0.1 * top:
            ax.plot(*short.tolist(), "o", color=GREEN, ms=7, zorder=4)
            ax.text(top * 0.08, -top * 0.12, "clipped: a tiny arrow here", color=GREEN)
        else:
            ax.annotate("", short.tolist(), (0, 0), arrowprops=dict(
                arrowstyle="-|>", color=GREEN, lw=4, shrinkA=0, shrinkB=0, alpha=0.7))
        low = -1.15 * limit if g.max().item() < limit else -0.35 * top
        ax.set_xlim(low, top); ax.set_ylim(low, top)
        ax.set_aspect("equal")
        a, b = g.tolist()
        c, d = short.tolist()
        ax.set_title(f"before ({a:g}, {b:g})\nafter ({c:.2g}, {d:.2g})")
    axes[0].plot([], color=ROSE, label="gradient")
    axes[0].plot([], color=GREEN, lw=4, label="clipped")
    axes[0].plot([], color=GRAY, ls="--", label="limit 1")
    axes[0].legend(loc="upper left", fontsize=8.5)
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Measure the signal
#
# **Why now:** in week 9 two layers were enough. A language model has dozens. Stack twenty and look.
#
# Say each layer shrinks the numbers to 80% of their size. Or say each layer makes them 25% larger. Guess what is left after 20 layers.

# %%
# CORE: twenty multiplications.
print("0.8 twenty times: ", round(0.8 ** 20, 3))
print("1.25 twenty times:", round(1.25 ** 20))

# %% [markdown]
# **Notice:** about 1% is left in one case. The numbers are about 87 times larger in the other. A factor that is slightly wrong does not average out.
#
# The backward pass multiplies too. If the gradient shrinks layer after layer, the first layers learn nothing. This is the **vanishing gradient**. If it grows, training jumps around. This is the **exploding gradient**.
#
# To compare layers we need one number for "how large". The **root mean square** (RMS) squares the numbers, averages them and takes the square root.

# %%
# CORE: the RMS of 3 and 4.
def rms(x):
    return x.pow(2).mean().sqrt().item()

print(round(rms(torch.tensor([3.0, 4.0])), 2))

# %% [markdown]
# Now 20 layers of 100 units, with random inputs. Each weight starts as a random number with standard deviation $g / \sqrt{100}$. We call $g$ the **scale**.

# %%
# CORE: push values through 20 layers, then send a gradient back (one definition).
def signal_through(g, act, depth=20, n=100):
    torch.manual_seed(0)
    x = torch.randn(128, n, requires_grad=True)
    layers = []
    for _ in range(depth):
        W = torch.randn(n, n) * g / math.sqrt(n)
        x = act(x @ W)
        x.retain_grad()                      # keep the gradient of this layer
        layers.append(x)
    x.backward(torch.randn_like(x))          # a random gradient of size 1 comes back
    return [rms(h) for h in layers], [rms(h.grad) for h in layers], x.detach()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `torch.manual_seed(0)` | Every call uses the same random numbers. |
# | `W = torch.randn(n, n) * g / math.sqrt(n)` | A new 100 × 100 weight table with standard deviation g ÷ 10. |
# | `x = act(x @ W)` | One layer: a matrix product, then the activation. |
# | `x.retain_grad()` | PyTorch drops gradients of middle steps. This line keeps them. |
# | `x.backward(...)` | Starts the backward pass with a random gradient. |
#
# The helper `tidy(v)` from the drawing cell writes a number in a short form. It changes nothing else.
#
# The first run uses ReLU and $g = 1$. Guess whether the size stays near 1.

# %%
# CORE: ReLU with scale 1, the size at some layers.
forward, back, _ = signal_through(1.0, torch.relu)
for layer in [1, 5, 10, 20]:
    print(f"layer {layer:2d}   values {tidy(forward[layer - 1])}")
print("gradient that arrives at layer 1:", tidy(back[0]))

# %% [markdown]
# **Notice:** the values shrink at every layer. After 20 layers they are less than a thousandth of the start.
#
# The lesson page draws its own random numbers, and this notebook uses PyTorch's. So the sizes after 20 layers differ between the two.
#
# Now four scales in one table.

# %%
# CORE: four scales for ReLU.
for g in [0.5, 1.0, math.sqrt(2), 2.5]:
    forward, back, _ = signal_through(g, torch.relu)
    print(f"g = {g:.3g}:  layer 20 has size {tidy(forward[-1]):8s}"
          f"  layer 1 gets gradient {tidy(back[0])}")

# %% [markdown]
# Python writes very small numbers in a short form. `1e-09` means 0.000000001, a 1 in the ninth place after the point. So `7.4e-10` is 0.00000000074.
#
# **Notice:** $g = 0.5$ vanishes, forward and backward. $g = 2.5$ explodes. Only $g = \sqrt{2} \approx 1.41$ stays near 1.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_signal(torch.relu, "ReLU")

# %% [markdown]
# **Notice:** the upright axis goes up by factors of ten. A straight line there means "the same factor at every layer".
#
# Numbers can also grow so far that the computer gives up. Then it prints `inf` (infinity) or `nan`, which means **"not a number"**.

# %%
# CORE: a huge scale, g = 100. Watch the largest value.
torch.manual_seed(0)
x = torch.randn(128, 100)
for layer in range(1, 31):
    x = torch.relu(x @ (torch.randn(100, 100) * 100 / 10))
    if layer in (10, 20, 21, 30):
        print(f"layer {layer}: largest value {x.max().item():.1e}")

# %% [markdown]
# **Notice:** `2.5e+19` means 2.5 with the point moved 19 places to the right. Soon the values are too large for 32-bit numbers and become `inf`. Then `inf - inf` gives `nan`. A loss that becomes `nan` often starts like this.
#
# Now tanh, with the large scale 2.5. Its output is always between −1 and 1, so it cannot explode. Guess where the values sit.

# %%
# CORE: tanh with two scales. Saturated means beyond 0.97 or below -0.97.
outputs = {}
for g in [1.0, 2.5]:
    forward, back, last = signal_through(g, torch.tanh)
    outputs[f"tanh, g = {g}"] = last
    saturated = (last.abs() > 0.97).float().mean().item()
    print(f"g = {g}: size {forward[-1]:.2f}, saturated {saturated:.0%}, "
          f"gradient at layer 1 {tidy(back[0])}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_saturation(outputs)

# %% [markdown]
# **Notice:** with $g = 2.5$ many values stand at −1 or 1. The gradient still grows, because the weights are too large. With $g = 1$, tanh loses its signal slowly.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_signal(torch.tanh, "tanh")

# %% [markdown]
# **Your turn:** for ReLU, find a scale that keeps the last layer between 0.5 and 2.

# %%
# CORE: try scales near the square root of 2.
for g in [1.30, 1.35, 1.40, 1.45]:
    forward, _, _ = signal_through(g, torch.relu)
    print(f"g = {g:.2f}: layer 20 has size {forward[-1]:.2f}")

# %% [markdown]
# **Notice:** here 1.40 and 1.45 work. A change of 0.05 in the scale is multiplied twenty times.
#
# **Keep:** depth multiplies. So measure the size at every layer first.
#
# ## 2. The starting scale
#
# **Why now:** one scale kept the signal level. Can we calculate it, and not guess it?
#
# Take one unit. It adds $n$ products: $z = w_1 a_1 + w_2 a_2 + \dots + w_n a_n$. The number of inputs $n$ is called the **fan-in**.
#
# First all inputs $a_i$ are 1, and the weights have standard deviation $\sigma = 1$. We make 2,000 such units. Guess the typical size of $z$ with 100 inputs.

# %%
# CORE: 2,000 sums of n random numbers (one definition).
def sums(n, sigma, units=2000):
    torch.manual_seed(12)
    return (torch.randn(units, n) * sigma).sum(dim=1)

z = sums(100, 1.0)
print("size of the sums, n = 100:", round(rms(z), 1))

# %% [markdown]
# **Notice:** the size is about 10, not 100. Plus and minus cancel in part. Ten is $\sqrt{100}$.
#
# Now four times as many inputs: 400. Guess the size before you run.

# %%
# CORE: 400 inputs, then 100 inputs with a smaller sigma.
print("n = 400, sigma = 1:  ", round(rms(sums(400, 1.0)), 1))
print("n = 100, sigma = 0.1:", round(rms(sums(100, 0.1)), 2))

# %% [markdown]
# **Notice:** the size grows like $\sqrt{n}$, here about 20. To get size 1 again, we set $\sigma = 1/\sqrt{n}$. This is 0.1 for 100 inputs.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sums({"n = 100, sigma = 1": sums(100, 1.0),
           "n = 400, sigma = 1": sums(400, 1.0),
           "n = 100, sigma = 0.1": sums(100, 0.1)})

# %% [markdown]
# Why $\sqrt{n}$? Each product $w_i a_i$ has a mean square of $\sigma^2 \times$ (mean square of $a$). Random terms with mean 0 add their mean squares. So:
#
# $$\mathrm{Var}(z) = n \, \sigma^2 \, \mathbb{E}[a^2]$$
#
# $\mathbb{E}$ means "the average value of". Let us check this with inputs whose mean square is 2.25.

# %%
# CORE: the formula against a measurement.
torch.manual_seed(0)
n, sigma = 400, 0.03
a = torch.randn(5000, n) * 1.5                  # mean square 2.25
big_z = a @ (torch.randn(n, 300) * sigma)
print("predicted Var(z):", round(n * sigma ** 2 * 1.5 ** 2, 3))
print("measured  Var(z):", round(big_z.var().item(), 3))

# %% [markdown]
# **Notice:** the two agree closely. Each layer multiplies the mean square by $n\sigma^2$, and then by whatever the activation does.
#
# **tanh** is close to $\tanh(z) = z$ near 0, so it changes little. We need $n\sigma^2 = 1$, which gives $\sigma = 1/\sqrt{n}$.
#
# **ReLU** sets the negative half to 0. Guess what happens to the mean square.

# %%
# CORE: ReLU halves the mean square.
z = sums(100, 0.1)
after = torch.relu(z)
print("mean square before and after:", round(rms(z) ** 2, 2), round(rms(after) ** 2, 2))
print("size after ReLU:", round(rms(after), 2))
print("that factor twenty times:", round(math.sqrt(0.5) ** 20, 4))

# %% [markdown]
# **Notice:** half of the mean square is gone, and the size falls to 0.68. In theory the factor is $\sqrt{0.5} \approx 0.71$. Twenty such layers leave about 0.001.
#
# The repair is to double $\sigma^2$: take $\sigma = \sqrt{2/n}$.

# %%
# CORE: the larger sigma, with ReLU.
sigma = math.sqrt(2 / 100)
print("sigma:", round(sigma, 2))
print("size after ReLU:", round(rms(torch.relu(sums(100, sigma))), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sums({"before ReLU, sigma = 0.14": sums(100, sigma),
           "after ReLU": torch.relu(sums(100, sigma))})

# %% [markdown]
# **Notice:** the left half of the pile moves to 0. The larger start makes up for it.
#
# **Xavier initialization** uses $\sigma = 1/\sqrt{n}$, for tanh. Xavier Glorot published it with Yoshua Bengio in 2010. The backward pass asks for the number of outputs, the **fan-out**. So a compromise is used: $\sigma^2 = 2/(n_{in} + n_{out})$.
#
# **Kaiming initialization** uses $\sigma = \sqrt{2/n}$, for ReLU. Kaiming He published it with colleagues in 2015.

# %%
# CORE: the Kaiming value for two sizes.
for n in [200, 32]:
    print(f"{n} inputs with ReLU: sigma = {math.sqrt(2 / n):.2f}")

# %% [markdown]
# PyTorch has both built in. Remember that `nn.Linear` stores its weights as (outputs, inputs).

# %%
# CORE: the default start of nn.Linear.
torch.manual_seed(0)
layer = nn.Linear(400, 100)
print(f"nn.Linear default   std {layer.weight.std():.4f}")

# %%
# CORE: Xavier and Kaiming for the same layer.
nn.init.xavier_normal_(layer.weight)
print(f"xavier_normal_      std {layer.weight.std():.4f}"
      f"   formula {math.sqrt(2 / (400 + 100)):.4f}")
nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
print(f"kaiming_normal_     std {layer.weight.std():.4f}"
      f"   formula {math.sqrt(2 / 400):.4f}")

# %% [markdown]
# **Notice:** the default of `nn.Linear` is smaller than the Kaiming value. In a shallow network nobody notices. In section 4 it stops a deep one.
#
# This is how you set every layer of a model.

# %%
# CORE: Kaiming for every linear layer of a model.
model = nn.Sequential(nn.Linear(2, 100), nn.ReLU(), nn.Linear(100, 1))
for layer in model.modules():
    if isinstance(layer, nn.Linear):
        # std = sqrt(2 / fan_in)
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)
print("std of the second weight:", round(model[2].weight.std().item(), 2))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `model.modules()` | Walks through all parts of the model. |
# | `isinstance(layer, nn.Linear)` | Picks only the linear layers. |
# | `kaiming_normal_` | Fills the weights. The last `_` means "change in place". |
# | `zeros_(layer.bias)` | Starts the biases at 0. |
#
# **Keep:** a sum of $n$ random terms grows like $\sqrt{n}$. So the weights shrink like $1/\sqrt{n}$, and with ReLU like $\sqrt{2/n}$.
#
# ## 3. Normalization
#
# **Why now:** a good start is lost as soon as the weights change. So we correct the size in every layer.
#
# **Normalization** takes a group of numbers, subtracts their mean and divides by their standard deviation.
#
# $$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \, \hat{x} + \beta$$
#
# $\mu$ is the mean of the group and $\sigma^2$ its variance. $\epsilon$ is a tiny number that prevents division by 0. The network learns a scale $\gamma$ and a shift $\beta$.
#
# Here is a small batch: four examples (rows) with four features (columns).

# %%
# CORE: the table of the lesson page.
table = torch.tensor([[1., 1., 5., 5.],       # x1
                      [-3., 1., 9., 3.],      # x2
                      [1., 3., 1., 3.],       # x3
                      [-3., 3., 5., 1.]])     # x4

# %% [markdown]
# Two versions differ only in the group. **Layer norm** uses one row. **Batch norm** uses one column. The amber cells show the group for the first number of x1.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_table(table, [("layer norm: along a row", "row"),
                   ("batch norm: down a column", "column")])

# %% [markdown]
# ### Layer norm
#
# First the row of x1: 1, 1, 5, 5. Guess the four results.

# %%
# CORE: layer norm, one mean and one variance per row (one definition).
def layer_norm(x, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps)

print("row x1:", table[0].mean().item(), "is the mean, the result is",
      layer_norm(table)[0])

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `dim=-1` | Work along the last direction, here along a row. |
# | `keepdim=True` | Keep that direction with length 1, so that shapes fit. |
# | `unbiased=False` | Divide by the number of values, not by one less. Week 5 says why both ways exist. |
#
# Now x3 and x4 leave the batch. Does the row of x1 change?

# %%
# CORE: the same row in a batch of two.
print("batch of 4:", layer_norm(table)[0])
print("batch of 2:", layer_norm(table[:2])[0])

# %% [markdown]
# **Notice:** nothing changes. Layer norm never looks at other examples.
#
# The scale $\gamma$ and shift $\beta$ let the network choose another spread. Here $\gamma = 2$ and $\beta = 1$.

# %%
# CORE: scale and shift after the normalization.
print(2 * layer_norm(table)[0] + 1)
ref = nn.LayerNorm(4)
print("same as nn.LayerNorm:", torch.allclose(ref(table), layer_norm(table), atol=1e-6))

# %% [markdown]
# ### Batch norm
#
# Now the column f1: 1, −3, 1, −3. Guess the result for x1. Remember that layer norm gave −1 for the same number.

# %%
# CORE: one column, four examples.
column = table[:, 0]
mean, std = column.mean(), column.std(unbiased=False)
print("mean", mean.item(), "  std", std.item())
print("x1 becomes", ((column[0] - mean) / std).item())

# %% [markdown]
# **Notice:** the same number 1 became −1 in the row and 1 in the column.
#
# Now x4 leaves the batch, then more examples. Does the value of x1 change?

# %%
# CORE: batches of 4, 3, 2 and 1 examples.
def batch_norm(x, eps=1e-5):
    return (x - x.mean(dim=0)) / torch.sqrt(x.var(dim=0, unbiased=False) + eps)

for size in [4, 3, 2, 1]:
    value = batch_norm(table[:size])[0, 0].item()
    print(size, "examples: x1, f1 becomes", round(value, 2))

# %% [markdown]
# **Notice:** the answer for x1 depends on the others. With x1 alone, the mean is 1 and the spread is 0, so every output is 0.
#
# PyTorch refuses that case. This is the one mistake in this notebook that gives an error message.

# %%
# CORE: a batch of one example in training mode.
try:
    nn.BatchNorm1d(4)(table[:1])
except ValueError as err:
    print("ValueError:", err)

# %% [markdown]
# The remedy: during training, batch norm also keeps a **running average** of the means and variances. It is a slow, updated memory of what it saw. Later it uses these stored values.
#
# PyTorch gives the new batch a weight of 0.1. For the stored variance it divides by $N - 1$.
#
# One new method name: `__call__`. It lets you use an object like a function, so `bn(x)` runs the lines of this method.

# %%
# CORE: batch norm with a memory (one definition).
class BatchNorm:
    def __init__(self, d, momentum=0.1, eps=1e-5):
        self.mean, self.var = torch.zeros(d), torch.ones(d)
        self.momentum, self.eps, self.training = momentum, eps, True

    def __call__(self, x):
        if self.training:
            mean, var = x.mean(dim=0), x.var(dim=0, unbiased=False)
            m = self.momentum
            self.mean = (1 - m) * self.mean + m * mean
            self.var = (1 - m) * self.var + m * x.var(dim=0, unbiased=True)
        else:
            mean, var = self.mean, self.var
        return (x - mean) / torch.sqrt(var + self.eps)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.mean`, `self.var` | The stored running averages, one per feature. |
# | `def __call__(self, x):` | Lets you use the object like a function: `bn(x)` runs these lines. |
# | `if self.training:` | In training, use this batch and update the memory. |
# | `(1 - m) * old + m * new` | Keep 90% of the old value and take 10% of the new one. |
# | `else:` | Later, use the stored values and ignore the batch. |

# %%
# CORE: 100 training batches, ours and PyTorch's side by side.
torch.manual_seed(0)
spread, center = torch.tensor([1., 0.5, 2., 1.5]), torch.tensor([2., -1., 0.5, 4.])
mine, ref = BatchNorm(4), nn.BatchNorm1d(4)
for step in range(100):
    batch = torch.randn(16, 4) * spread + center
    same = torch.allclose(mine(batch), ref(batch), atol=1e-5)
print("training mode matches:", same)
print("running mean:", mine.mean, "  true means:", center)

# %% [markdown]
# **Notice:** the running means are close to the true means. The third one is 0.21 away, because this feature has the largest spread.

# %%
# CORE: evaluation mode, on new examples.
x = torch.randn(5, 4) * spread + center
mine.training = False
ref.eval()
print("evaluation mode matches:", torch.allclose(mine(x), ref(x), atol=1e-5))
print("one example alone now works:", mine(x[:1]))

# %% [markdown]
# Back to the table. Say earlier batches left these stored values: means −0.5, 2, 4, 3 and standard deviations 2.5, 1, 3, 1.5. Guess x1, f1 in evaluation mode: $(1 + 0.5) / 2.5$.

# %%
# CORE: the stored values of the lesson page, then eval().
bn = nn.BatchNorm1d(4)
bn.running_mean = torch.tensor([-0.5, 2., 4., 3.])
bn.running_var = torch.tensor([2.5, 1., 3., 1.5]) ** 2
_ = bn.eval()
for size in [4, 1]:
    print(size, "examples: x1, f1 becomes", round(bn(table[:size])[0, 0].item(), 2))

# %% [markdown]
# **Notice:** 0.6 in both cases. In evaluation mode the other examples do not matter. So call `model.eval()` before you use a model.
#
# | Question | Batch norm | Layer norm |
# |---|---|---|
# | Which group? | one column | one row |
# | Needs other examples? | yes, in training | no |
# | Training and evaluation differ? | yes | no |
#
# Language models use layer norm or a close relative. Sentences differ in length, and text is produced one token at a time.
#
# **Keep:** batch norm works down a column and needs the other examples. Layer norm works along a row and needs nobody.

# %% [markdown]
# ## 4. Residual connections
#
# **Why now:** the sizes are right. In 2015, deeper networks still trained worse. Something else was missing.
#
# A **residual connection** (or shortcut) adds the input of a block to its output: $y = x + f(x)$. The block $f$ learns only the change, called the **residual**.
#
# For one number, the slope is then $1 + f'(x)$. Here $f'$ is the slope of the block. The picture shows two blocks, each with slope 0.5. Block 1 makes $h$ from $x$, and block 2 makes $y$ from $h$.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_roads()

# %% [markdown]
# Let autograd count the roads.

# %%
# CORE: two blocks with slope 0.5, each with a shortcut.
x = torch.tensor(1.0, requires_grad=True)
h = x + 0.5 * x                      # block 1
y = h + 0.5 * h                      # block 2
y.backward()
print("slope of y for x:", x.grad.item())

# %% [markdown]
# **Notice:** $(1 + 0.5)(1 + 0.5) = 2.25$. One of the four roads is a plain 1. No weight can close it.
#
# Now twenty blocks, without and with shortcuts. Guess which is larger than 1.

# %%
# CORE: twenty blocks, and one block with a negative slope.
print(f"plain:          {0.5 ** 20:.8f}")
print(f"with shortcuts: {1.5 ** 20:,.0f}")
print("one block with slope -0.2 and a shortcut multiplies by", 1 + (-0.2))

# %% [markdown]
# **Notice:** the plain product vanishes. With shortcuts it grows. A shortcut stops vanishing, but it does not stop growth. For that you need the normalization.
#
# This is the block of the lesson page. It has a shortcut and a layer norm.

# %%
# CORE: one block (one definition).
class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, d)

    def forward(self, x):
        # the shape must not change, or x cannot be added
        return x + torch.relu(self.fc(self.norm(x)))

rows = torch.randn(8, 48)
print("in and out:", tuple(rows.shape), tuple(Block(48)(rows).shape))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `nn.LayerNorm(d)` | Normalizes each row of `d` features. |
# | `self.fc(self.norm(x))` | Normalize first, then the linear layer. |
# | `torch.relu(...)` | The activation. |
# | `x + ...` | The shortcut. |
#
# The transformer block of week 20 is built like this.
#
# ### A network that learns nothing
#
# The task: two spirals. A point belongs to one of two arms.

# %%
# CORE: points on two spirals (one definition).
def make_spiral(n, seed, noise=0.05):
    g = torch.Generator().manual_seed(seed)
    t = (torch.arange(n) % 2).float().unsqueeze(1)              # the class: 0 or 1
    u = torch.rand(n, 1, generator=g) * 0.95 + 0.05             # how far out
    angle = u * 2.6 * math.pi + t * math.pi
    points = 2 * torch.cat([u * torch.cos(angle), u * torch.sin(angle)], dim=1)
    return points + noise * torch.randn(n, 2, generator=g), t

X, T = make_spiral(400, seed=0)
print(X.shape, T.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_spiral(X, T, "400 training points")

# %% [markdown]
# Now 24 hidden layers of 48 units. The class has one switch for each repair.
#
# In `[self.first, *self.blocks]` the star puts all items of `self.blocks` into the new list, one by one.

# %%
# CORE: a deep network with three switches (one definition).
class DeepMLP(nn.Module):
    def __init__(self, depth=24, d=48, kaiming=False, norm=False, residual=False):
        super().__init__()
        self.first = nn.Linear(2, d)
        self.blocks = nn.ModuleList(nn.Linear(d, d) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(d) if norm else nn.Identity()
                                   for _ in range(depth))
        self.last = nn.Linear(d, 1)
        self.residual = residual
        if kaiming:
            for layer in [self.first, *self.blocks]:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.first(x))
        for fc, norm in zip(self.blocks, self.norms):
            h = torch.relu(fc(norm(x)))
            x = x + h if self.residual else h
        return self.last(x)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `nn.ModuleList(...)` | A list of layers that PyTorch can see (week 10). |
# | `nn.Identity()` | A layer that does nothing, used when the switch is off. |
# | `if kaiming:` | Switch 1: the Kaiming start. |
# | `[self.first, *self.blocks]` | The star puts all items of `self.blocks` into the new list, one by one. |
# | `fc(norm(x))` | Switch 2: layer norm before the linear layer. |
# | `x + h if self.residual else h` | Switch 3: the shortcut. |
#
# Two stars belong to named inputs. They do opposite things in a `def` and in a call.
#
# | Line | What it does |
# |---|---|
# | `def train(..., **switches):` | Collects all other named inputs in a dictionary called `switches`. |
# | `train(kaiming=True)` | Now `switches` is `{"kaiming": True}`. |
# | `DeepMLP(**switches)` | Hands the dictionary over as named inputs, here as `DeepMLP(kaiming=True)`. |

# %%
# CORE: 200 training steps, and each block's gradient size at step 1 (one definition).
def train(steps=200, lr=1e-3, **switches):
    torch.manual_seed(0)
    model = DeepMLP(**switches)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses, first_grads = [], None
    for step in range(steps):
        rows = torch.randint(0, len(X), (128,))              # 128 random points
        loss = F.binary_cross_entropy_with_logits(model(X[rows]), T[rows])
        opt.zero_grad()
        loss.backward()
        if step == 0:
            first_grads = [b.weight.grad.norm().item() for b in model.blocks]
        opt.step()
        losses.append(loss.item())
    return losses, first_grads

# %% [markdown]
# `binary_cross_entropy_with_logits` is the loss for two classes. It takes the raw score of the network. A **gradient size** here is the length of all gradients of one weight table.

# %%
# CORE: run the network with PyTorch's default start.
runs = {"PyTorch default": train()}
losses, grads = runs["PyTorch default"]
print("loss, first and last step:", round(losses[0], 4), round(losses[-1], 4))
print("guessing 50/50 gives:", round(math.log(2), 4))
print("gradient size, block 1:", tidy(grads[0]), "  block 24:", tidy(grads[-1]))

# %% [markdown]
# **Notice:** the loss stays at the value for guessing. The gradient at block 1 is far smaller than at block 24. The early layers receive almost nothing.
#
# Now turn on one repair at a time and measure. This is called an **ablation**. Guess which repair helps most.

# %%
# CORE: repair 1, the Kaiming start.
runs["Kaiming"] = train(kaiming=True)
losses, grads = runs["Kaiming"]
print("block 1:", tidy(grads[0]), "  block 24:", tidy(grads[-1]))
print("last 20 losses, average:", tidy(np.mean(losses[-20:])))

# %% [markdown]
# **Notice:** the gradient reaches block 1 again, and the network learns.

# %%
# CORE: the other combinations.
runs["Kaiming + norm"] = train(kaiming=True, norm=True)
runs["Kaiming + shortcuts"] = train(kaiming=True, residual=True)
runs["all three"] = train(kaiming=True, norm=True, residual=True)

# %%
# CORE: one table for all five runs.
heads = ("block 1", "block 24", "step 1", "step 31", "last 20")
print(" " * 20 + "".join(f"{h:>10s}" for h in heads))
for name, (losses, grads) in runs.items():
    row = [grads[0], grads[-1], losses[0], losses[30], np.mean(losses[-20:])]
    print(f"{name:20s}" + "".join(f"{tidy(v):>10s}" for v in row))

# %% [markdown]
# The first two columns are gradient sizes. The other three are losses.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_repairs(runs)

# %% [markdown]
# **Notice:**
#
# - **Kaiming + norm** learns slowly here. At block 1 its gradient is over 100 times larger than at block 24.
# - **Kaiming + shortcuts** starts with a huge loss. Every block adds to the signal, so the outputs grow very large.
# - **All three** are the fastest to learn: the loss is small after 30 steps. Kaiming alone needs longer, but on this easy task it ends lower.
#
# This is one small task, and other tasks can rank the rows differently. Transformers use shortcuts together with normalization.
#
# **Keep:** $x + f(x)$ has the slope $1 + f'(x)$. The 1 is a road back. It does not stop growth: for that you need normalization.
#
# ## 5. Dropout
#
# **Why now:** the network trains, even too well. It can learn its data by heart, as in week 9.
#
# Methods against this are called **regularization**. **Dropout** sets a random share $p$ of the activations to 0 during training. The others are divided by $1 - p$.
#
# Take ten activations that are all 1, and $p = 0.2$. Two of them are removed.

# %%
# CORE: remove two of ten, then scale.
ones = torch.ones(10)
keep = torch.tensor([1., 1., 0., 1., 1., 1., 1., 0., 1., 1.])
p = 0.2
print("removed:", (ones * keep).sum().item())
print("scaled: ", (ones * keep / (1 - p)).sum().item())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_dropout(ones, keep, p)

# %% [markdown]
# **Notice:** the survivors become 1.25, and the sum is 10 again. Now PyTorch, with many ones.

# %%
# CORE: nn.Dropout on 100,000 ones.
torch.manual_seed(0)
drop = nn.Dropout(p=0.2)
out = drop(torch.ones(100_000))
print("values that occur:", out.unique().tolist())
print("share of zeros:", round((out == 0).float().mean().item(), 3),
      "  mean:", round(out.mean().item(), 3))

# %% [markdown]
# With $p = 0.5$, a surviving activation of 3 reaches the next layer as $3 / 0.5 = 6$.
#
# ### A mistake: `eval()` is forgotten
#
# Training is over, and the model answers. Then dropout must do nothing. Guess what three calls with the same input print.

# %%
# CORE: the model answers, still in training mode.
torch.manual_seed(0)
net = nn.Sequential(nn.Dropout(0.2), nn.Linear(10, 1))
x = torch.arange(1., 11.).reshape(1, 10)
with torch.no_grad():                    # mistake: net.eval() is missing
    for call in [1, 2, 3]:
        print("call", call, "answer", round(net(x).item(), 3))

# %% [markdown]
# **Notice:** the same input gives three answers. No error message appears. A user would see answers that change.

# %%
# CORE: the fix. Switch to evaluation mode.
net.eval()                               # fixed
with torch.no_grad():
    for call in [1, 2, 3]:
        print("call", call, "answer", round(net(x).item(), 3))

# %% [markdown]
# **Notice:** three times the same answer. `torch.no_grad()` does not switch dropout off. Only `eval()` does.
#
# ### A model that learns by heart
#
# Now only 60 noisy points for training. We check the model on 1,000 new points, the **validation** data.

# %%
# CORE: 60 training points and 1,000 validation points.
Xtr, Ttr = make_spiral(60, seed=0, noise=0.25)
Xva, Tva = make_spiral(1000, seed=1, noise=0.25)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_spiral(Xtr, Ttr, "Only 60 noisy training points")

# %%
# CORE: a small model with dropout (one definition).
def small_model(p):
    return nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(64, 64), nn.ReLU(), nn.Dropout(p), nn.Linear(64, 1))

# %% [markdown]
# The next function measures both losses in evaluation mode. Then it switches back to training mode.

# %%
# CORE: training loss and validation loss (one definition).
def both_losses(model):
    model.eval()
    with torch.no_grad():
        pair = [F.binary_cross_entropy_with_logits(model(a), b).item()
                for a, b in [(Xtr, Ttr), (Xva, Tva)]]
    model.train()
    return pair

# %%
# CORE: 800 steps of training, one record every 50 steps (one definition).
def fit(p, decay, steps=800):
    torch.manual_seed(0)
    model = small_model(p)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=decay)
    curve = []
    for step in range(steps + 1):
        if step % 50 == 0:
            curve.append(both_losses(model))
        loss = F.binary_cross_entropy_with_logits(model(Xtr), Ttr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    size = math.sqrt(sum(w.pow(2).sum().item() for w in model.parameters()))
    return np.array(curve), size

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `AdamW(..., weight_decay=decay)` | The optimizer of section 6, with a decay strength. |
# | `curve.append(both_losses(model))` | Stores the training loss and the validation loss. |
# | `size = math.sqrt(...)` | One number for how large all weights are. |
#
# We compare dropout, weight decay (section 6), both and neither.

# %%
# CORE: four settings on the same data.
settings = {"nothing": (0, 0), "dropout 0.3": (0.3, 0),
            "weight decay 1.0": (0, 1.0), "both": (0.3, 1.0)}
curves = {}
print(f"{'':18s}{'train':>7s}{'validation':>12s}{'weights':>9s}")
for name, (p, decay) in settings.items():
    curves[name], size = fit(p, decay)
    print(f"{name:18s}{curves[name][-1, 0]:7.3f}{curves[name][-1, 1]:12.3f}{size:9.1f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_overfit(curves)

# %% [markdown]
# **Notice:** with nothing, the training loss is near 0 and the validation loss is high. Dropout and decay give up some training loss for a better validation loss. The decay of 1.0 is large because the data is tiny: 0.01 to 0.1 are more common.
#
# **Keep:** dropout removes random activations in training and divides the others by $1 - p$. When the model answers, it does nothing.
#
# ## 6. Weight decay and AdamW
#
# **Why now:** dropout changes the activations. The second tool works on the weights.
#
# **Weight decay** pulls every weight a little toward 0 at every step. The strength is $\lambda$ (lambda). With the learning rate $\eta$ (eta):
#
# $$w \leftarrow w - \eta \, \lambda \, w$$
#
# Take two weights, both 2, with $\lambda = 0.1$ and $\eta = 0.01$. We show only the decay part of a step. The rest of the step is left out.

# %%
# CORE: the pull of the decay, and one step.
lam, lr = 0.1, 0.01
w = torch.tensor([2.0, 2.0])
print("pull:", lam * w)
print("after one step:", w - lr * lam * w)

# %% [markdown]
# **Notice:** each weight is multiplied by 0.999. Now 400 steps.

# %%
# CORE: 400 steps of decay.
good = [w]
for step in range(400):
    good.append(good[-1] - lr * lam * good[-1])
good = torch.stack(good)
print("after 400 steps:", good[-1])

# %% [markdown]
# PyTorch's **AdamW** does exactly this. Give two weights a gradient of 0, so that only the decay acts. Guess the result for $\eta = 0.1$ and $\lambda = 0.05$.

# %%
# CORE: AdamW with a gradient of zero.
weights = nn.Parameter(torch.tensor([2.0, -4.0]))
opt = torch.optim.AdamW([weights], lr=0.1, weight_decay=0.05)
weights.grad = torch.zeros(2)
opt.step()
print("after one step:", weights.data)
print("formula:       ", torch.tensor([2.0, -4.0]) * (1 - 0.1 * 0.05))

# %% [markdown]
# ### A mistake: the penalty goes into the gradient
#
# An older way adds $\lambda w$ to the gradient, and then lets Adam work. Adam divides every gradient by its usual size. Weight A usually has gradients of size 10, weight B of size 1. Guess which is pulled less.

# %%
# CORE: the pull goes through Adam's division.
usual_size = torch.tensor([10.0, 1.0])       # weight A, weight B
bad = [w]
for step in range(400):
    g = lam * bad[-1]                        # mistake: the penalty is added to g
    bad.append(bad[-1] - lr * g / usual_size)
bad = torch.stack(bad)
print("after 400 steps, A and B:", bad[-1])

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `g = lam * bad[-1]` | The gradient of the penalty. The data part is left out. |
# | `g / usual_size` | What Adam does: a large usual size makes the step small. |
#
# **Notice:** A is pulled far less, and no error appears. The weights that move most are held back least. The fix is the line of the 400 steps above: decay on its own, outside the division.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_decay(good.numpy(), bad.numpy())

# %% [markdown]
# Now the real optimizers. The gradients change sign at every step, so the data part nearly cancels.

# %%
# CORE: torch Adam (penalty in the gradient) against torch AdamW.
for optimizer in [torch.optim.Adam, torch.optim.AdamW]:
    weights = nn.Parameter(torch.tensor([2.0, 2.0]))
    opt = optimizer([weights], lr=lr, weight_decay=lam)
    for step in range(400):
        weights.grad = torch.tensor([10.0, 1.0]) * (-1) ** step
        opt.step()
    print(f"{optimizer.__name__:6s} A and B:", weights.data)

# %% [markdown]
# **Notice:** `Adam` with `weight_decay` makes the mistake for you. `AdamW` treats both weights the same.
#
# Biases and the scales of normalization layers are usually left without decay. They have only one direction, so we can pick them by shape.

# %%
# CORE: decay the weight tables only.
block = Block(48)
tables = [q for q in block.parameters() if q.ndim >= 2]
others = [q for q in block.parameters() if q.ndim < 2]
opt = torch.optim.AdamW([{"params": tables, "weight_decay": 0.1},
                         {"params": others, "weight_decay": 0.0}], lr=1e-3)
print("with decay:", len(tables), "  without:", len(others))

# %% [markdown]
# **Keep:** AdamW takes the decay out of the gradient and applies it to the weight itself. So every weight shrinks at the same rate.
#
# ## 7. A schedule for the learning rate
#
# **Why now:** the model is ready. The step size should not be the same on the first day and on the last.
#
# A **learning-rate schedule** gives each step its own rate. **Warmup** raises it from near 0 in a straight line. **Cosine decay** then lowers it along half a cosine wave.
#
# $$\eta_t = \eta_{end} + \tfrac{1}{2} (\eta_{peak} - \eta_{end}) (1 + \cos(\pi \, q))$$
#
# Here $q$ is the share of the decay that is done, from 0 to 1.

# %%
# CORE: the schedule (one definition). Steps are counted from 0.
def lr_at(step, peak, warmup, total, final):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (total - warmup))
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * progress))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `if step < warmup:` | The first steps: a straight line up. |
# | `progress` | The share $q$ of the decay, never above 1. |
# | `final + ...` | Half a cosine wave from `peak` down to `final`. |
#
# The peak is 0.003 and the warmup is 100 steps. The run has 1,000 steps and ends at 10% of the peak.

# %%
# CORE: some values of the run.
peak, warmup, total, final = 3e-3, 100, 1000, 3e-4
for step in [0, 49, 99, 325, 550, 775, 1000]:
    print(f"step {step:4d}: {lr_at(step, peak, warmup, total, final):.5f}")

# %% [markdown]
# **Notice:** step 0 is the first step, so step 49 is the 50th. The rate is 0.0015 there, half of the peak.
#
# Guess the size of the very first step when the warmup is 0.

# %%
# CORE: no warmup.
print("first step without warmup:", lr_at(0, peak, 0, total, final))
print("warmup 200, peak 0.004, the 50th step:", lr_at(49, 0.004, 200, total, 4e-4))

# %% [markdown]
# **Notice:** without warmup the first step is the largest one, and the model knows least at that moment.
#
# A straight line is another way down. Compare the two.

# %%
# CORE: cosine against a straight line after the warmup.
cosine = [lr_at(s, peak, warmup, total, final) for s in range(total)]
line = cosine[:warmup] + list(np.linspace(peak, final, total - warmup + 1)[:-1])
for step in [325, 775]:
    print(f"step {step}: cosine {cosine[step]:.5f}   line {line[step]:.5f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_schedule(cosine, line, warmup)

# %% [markdown]
# **Notice:** the cosine stays high for longer and ends flatter.
#
# PyTorch has a cosine scheduler too. We compare the decay part.

# %%
# CORE: our cosine against CosineAnnealingLR.
opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=peak)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(
    opt, T_max=total - warmup, eta_min=final)
reference = []
for _ in range(total - warmup):
    reference.append(opt.param_groups[0]["lr"])
    opt.step()
    sched.step()
print("cosine part matches PyTorch:", np.allclose(cosine[warmup:], reference))

# %% [markdown]
# **Your turn:** with the end value 0, find the step where the rate is half of the peak.

# %%
# CORE: search the steps after the warmup.
for step in range(warmup, total, 10):
    if lr_at(step, peak, warmup, total, 0.0) <= peak / 2 + 1e-12:
        print("half of the peak at step", step)
        break

# %% [markdown]
# **Keep:** start small, because the model knows nothing. End small, because it is close.
#
# ## 8. Gradient clipping
#
# **Why now:** one strange batch can still destroy everything.
#
# All gradients together form one long list of numbers. Its length is the **norm** (week 3). **Gradient clipping** shortens the list to a limit, when it is longer. All numbers get the same factor.

# %%
# CORE: clipping by hand (one definition).
def clip(g, limit):
    norm = g.norm()
    if norm > limit:
        return g * (limit / norm)
    return g

for pair in [[3., 4.], [0.3, 0.4], [30., 40.]]:
    g = torch.tensor(pair)
    print(pair, "length", round(g.norm().item(), 2), "-> after clipping", clip(g, 1.0))

# %% [markdown]
# **Notice:** (3, 4) has length 5, so each number is multiplied by 1/5. A short gradient stays as it is. The result (1, 1) would point in another direction.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_clip([torch.tensor([3., 4.]), torch.tensor([0.3, 0.4]), torch.tensor([30., 40.])])

# %% [markdown]
# PyTorch does this over all parameters at once. Here two weights are stored apart.

# %%
# CORE: one norm over two parameters.
p1, p2 = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
p1.grad, p2.grad = torch.tensor([3.0]), torch.tensor([4.0])
norm_before = torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=1.0)
print("norm before:", norm_before.item(), "  gradients after:", p1.grad, p2.grad)

# %% [markdown]
# ### A mistake: clipping after the step
#
# Two weights are (1, 1), the gradient is (30, 40) and the learning rate is 0.1. Plain gradient descent subtracts the rate times the gradient.

# %%
# CORE: the step comes before the clipping.
w = nn.Parameter(torch.tensor([1.0, 1.0]))
opt = torch.optim.SGD([w], lr=0.1)
(w * torch.tensor([30.0, 40.0])).sum().backward()     # the gradient is (30, 40)
opt.step()                                            # mistake: step first
torch.nn.utils.clip_grad_norm_([w], max_norm=1.0)
print("weights:", w.data, "  gradient now:", w.grad)

# %% [markdown]
# **Notice:** the weights jumped to (−2, −3). The gradient was clipped afterwards, too late. No error message appears, only the loss would jump.

# %%
# CORE: the fix. Clip after backward and before step.
w = nn.Parameter(torch.tensor([1.0, 1.0]))
opt = torch.optim.SGD([w], lr=0.1)
(w * torch.tensor([30.0, 40.0])).sum().backward()
torch.nn.utils.clip_grad_norm_([w], max_norm=1.0)     # fixed: clip first
opt.step()
print("weights:", w.data)

# %% [markdown]
# **Notice:** the weights moved a little, to (0.94, 0.92).
#
# **Keep:** clipping shortens the arrow. It never turns it.
#
# ## Everything in one loop
#
# This is the shape of the training loop for language models. The order of four lines matters: backward, clip, optimizer step, scheduler step.
#
# `LambdaLR` multiplies the peak rate by our function at every step. You can also set the rate by hand, with `group["lr"] = lr_at(...)` for each group in `opt.param_groups`.

# %%
# CORE: model, optimizer and schedule.
torch.manual_seed(0)
model = DeepMLP(kaiming=True, norm=True, residual=True)
peak, total = 2e-3, 200
opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: lr_at(s, peak, 20, total, 2e-4) / peak)
log = []

# %%
# CORE: the training loop (one loop).
for step in range(total):
    rows = torch.randint(0, len(X), (128,))
    loss = F.binary_cross_entropy_with_logits(model(X[rows]), T[rows])
    rate = opt.param_groups[0]["lr"]
    opt.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()
    sched.step()
    log.append((loss.item(), norm.item(), rate))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `opt.zero_grad()` | Empties the old gradients. |
# | `loss.backward()` | Fills the gradients. |
# | `clip_grad_norm_` | Shortens them if their norm is above 1. It returns the norm before. |
# | `opt.step()` | Changes the weights. |
# | `sched.step()` | Sets the rate for the next step. |

# %%
# CORE: the log at four steps.
for step in [0, 10, 50, 199]:
    loss_value, norm_value, rate = log[step]
    print(f"step {step:3d}   loss {loss_value:.4f}   gradient norm {norm_value:7.3f}"
          f"   learning rate {rate:.5f}")

# %% [markdown]
# **Notice:** the loss falls a lot. The gradient norm is large at the start and small at the end. The rate rises, then falls.
#
# ## What to reach for
#
# | What you see | What to try |
# |---|---|
# | Loss does not move, early layers have tiny gradients | check the start of the weights, add normalization and shortcuts |
# | Loss becomes `nan` or jumps up | lower learning rate, warmup, clipping |
# | Training loss falls, validation loss rises | more data, dropout, weight decay, early stopping |
# | Loss stops falling and stays noisy late in training | decay the learning rate |
#
# ## Recap
#
# - Measure values and gradients layer by layer before you guess.
# - Start weights with $\sigma = 1/\sqrt{n}$ for tanh, and $\sqrt{2/n}$ for ReLU.
# - Layer norm works along each row. Batch norm works down each column and stores averages for evaluation.
# - Shortcuts together with normalization make deep networks train.
# - Dropout and weight decay give up some training loss for a better validation loss. Call `eval()` before you use the model.
# - AdamW, warmup, cosine decay and clipping make up the standard training recipe.
#
# Next: open the practice notebook and write these pieces yourself.
