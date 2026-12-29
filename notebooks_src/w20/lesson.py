# %% [markdown]
# # Week 20 · The Transformer block and full architecture
#
# You have attention (weeks 17 and 18) and positions (week 19). This notebook adds the other parts.
#
# It puts them into one block, then into a stack, then into the translator of 2017.
#
# **How to use it.** Before you run a cell, say what you expect. Then run it.
#
# For every parameter count, work out the number on paper first.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in every picture**
#
# | Color | Meaning |
# |---|---|
# | Black (thick line or black numbers) | the residual stream of a token: the vector that travels up |
# | Blue | the copy of the stream that a sub-layer reads |
# | Green | what a sub-layer adds to the stream |
# | Dark amber | an attention weight |
# | Red | a mistake |
#
# A **sub-layer** is one part inside a block, such as attention. Sub-layers are told apart by their labels, not by color.

# %% [markdown]
# **The stops of this week**
#
# 1. What attention leaves undone: the feed-forward network.
# 2. The residual stream.
# 3. Layer normalization by hand.
# 4. One block, one step at a time.
# 5. Pre-norm or post-norm.
# 6. Counting parameters.
# 7. Encoder, decoder, and both.
#
# **Ideas you need from earlier weeks**
#
# - **Multiple heads and the causal mask (week 18).**
# - **Hidden layers and activations (week 9):** ReLU sets negative numbers to 0.
# - **Residual connections and layer norm (week 11).**

# %%
# CORE: load the libraries and fix the random seed.
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

# %% [markdown]
# **Notice:** the seed makes the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, GREEN, AMBER, RED = "#2747D4", "#17694A", "#9A5B00", "#C62F45"
GRAY, INK = "#8A92A6", "#111111"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def _box(ax, x, y, text, color=INK, w=1.6, h=0.6, size=10):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec=color,
                               lw=1.4, zorder=3))
    ax.text(x, y, text, ha="center", va="center", color=color, fontsize=size,
            zorder=4)


def _arrow(ax, a, b, color=INK, lw=1.6):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0))


def draw_bits():
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        y = a ^ b
        ax.scatter(a, b, s=220, marker="o" if y else "s",
                   color=INK if y else "white", edgecolors=INK, lw=2)
        ax.annotate(f"({a}, {b}) \u2192 {y}", (a, b), xytext=(0, 14),
                    textcoords="offset points", ha="center")
    ax.set_xlim(-0.4, 1.4); ax.set_ylim(-0.3, 1.4)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xlabel("first bit a"); ax.set_ylabel("second bit b")
    ax.set_title("XOR: black means answer 1")
    plt.show()


def draw_small_net():
    fig, ax = plt.subplots(figsize=(7, 3))
    for y, name in [(1.6, "a"), (0.4, "b")]:
        _box(ax, 0, y, name, BLUE, w=0.7)
    _box(ax, 2.6, 1.6, "h1 = ReLU(a + b)", w=2.2)
    _box(ax, 2.6, 0.4, "h2 = ReLU(a + b \u2212 1)", w=2.2)
    _box(ax, 5.6, 1.0, "h1 \u2212 2 h2", GREEN, w=1.5)
    for y in (1.6, 0.4):
        for z in (1.6, 0.4):
            _arrow(ax, (0.35, y), (1.5, z), GRAY, 1)
        _arrow(ax, (3.7, y), (4.85, 1.0), GRAY, 1)
    ax.set_xlim(-0.6, 6.6); ax.set_ylim(-0.1, 2.1); _bare(ax)
    ax.set_title("A feed-forward network with weights set by hand")
    plt.show()


def draw_stream(start, added):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    p = np.array(start, float)
    _arrow(ax, (0, 0), p, INK, 3)
    ax.text(p[0] + 0.1, p[1] - 0.25, "start (3, 1)")
    for name, v in added:
        q = p + np.array(v)
        _arrow(ax, p, q, GREEN, 2)
        m = (p + q) / 2
        ax.text(m[0] + 0.45, m[1] - 0.1, name, color=GREEN)
        p = q
    _arrow(ax, (0, 0), p, INK, 3)
    ax.text(p[0] - 0.1, p[1] + 0.2, f"end ({p[0]:g}, {p[1]:g})")
    ax.set_xlim(-0.3, 4.6); ax.set_ylim(-0.3, 4.2); ax.set_aspect("equal")
    ax.set_title("The stream: each sub-layer adds an arrow")
    plt.show()


def draw_entries(rows, title):
    fig, axes = plt.subplots(1, len(rows), figsize=(3.7 * len(rows), 3))
    for ax, (name, v, color) in zip(np.atleast_1d(axes), rows):
        v = np.array(v, float)
        ax.bar(range(len(v)), v, color=color)
        for i, x in enumerate(v):
            ax.text(i, x, f"{x:.3g}", ha="center", color=color,
                    va="bottom" if x >= 0 else "top")
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_ylim(min(0, v.min() * 1.35), max(0, v.max() * 1.2))
        ax.set_title(name, fontsize=10.5); ax.set_xticks(range(len(v)))
        ax.set_xlabel("entry")
    fig.suptitle(title, y=1.03)
    plt.tight_layout(); plt.show()


def draw_spread(values, title, color=INK):
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.hist(values.flatten().tolist(), bins=25, color=color)
    ax.axvline(0, color=GRAY, ls=":")
    ax.set_xlabel("value of an entry"); ax.set_ylabel("how many")
    ax.set_title(title)
    plt.show()


def draw_block():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot([0, 0], [-0.3, 5.4], color=INK, lw=5)
    ax.text(0.12, -0.35, "stream in", va="center")
    ax.text(0.12, 5.45, "stream out", va="center")
    for base, name in [(0.4, "attention"), (3.0, "feed-forward network")]:
        _arrow(ax, (0, base), (1.6, base), BLUE)
        _box(ax, 2.4, base, "norm", BLUE)
        _arrow(ax, (2.4, base + 0.3), (2.4, base + 0.8), BLUE)
        _box(ax, 2.4, base + 1.1, name, w=2.4)
        _arrow(ax, (1.2, base + 1.1), (0.18, base + 1.6), GREEN, 2.2)
        _box(ax, 0, base + 1.65, "+", GREEN, w=0.35, h=0.35, size=13)
        ax.text(1.0, base + 1.65, "add", color=GREEN)
    ax.set_xlim(-0.5, 4.2); ax.set_ylim(-0.6, 5.7); _bare(ax)
    ax.set_title("One pre-norm block (read from bottom to top)")
    plt.show()


def draw_weights(A):
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "a", ["white", AMBER])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(A, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(A)):
        for j in range(len(A)):
            ax.text(j, i, f"{A[i][j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if A[i][j] > 0.6 else INK)
    ax.set_xlabel("token attended to"); ax.set_ylabel("token that asks")
    ax.set_title("Attention weights of head 1", color=AMBER)
    plt.show()


def draw_cosines(right, wrong):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(right))
    for off, v, color, name in [(-0.2, right, INK, "add (the fix)"),
                                (0.2, wrong, RED, "replace (mistake)")]:
        ax.bar(x + off, v, 0.38, color=color, label=name)
        for i, c in enumerate(v):
            ax.text(i + off, max(c, 0) + 0.02, f"{c:.2f}", ha="center", fontsize=9,
                    color=color)
    ax.axhline(0, color=GRAY, lw=0.8); ax.set_ylim(min(0, min(wrong)) - 0.05, 1.3)
    ax.set_xticks(x); ax.set_xlabel("token")
    ax.set_ylabel("cosine of input and output"); ax.legend(ncol=2)
    plt.show()


def draw_depth(results):
    styles = {"no norm": (RED, ":"), "post-norm": (INK, "--"),
              "pre-norm": (INK, "-")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    for name, (size, similarity) in results.items():
        color, ls = styles[name]
        n = range(1, len(size) + 1)
        axes[0].plot(n, size, "o", ls=ls, ms=3, color=color, label=name)
        axes[1].plot(n, similarity, "o", ls=ls, ms=3, color=color, label=name)
    axes[0].set_yscale("log"); axes[0].set_ylabel("typical size of an entry")
    axes[0].set_title("Size (each grid step is \u00d7 10)")
    axes[1].set_ylabel("cosine similarity")
    axes[1].set_title("How much of the input is left")
    for ax in axes:
        ax.set_xlabel("block"); ax.legend()
    plt.tight_layout(); plt.show()


def draw_parts(parts, total):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    names = list(parts)
    shades = ["#111111", "#333333", "#4d4d4d", "#666666", "#808080", "#999999"]
    ax.barh(names, [parts[n] for n in names], color=shades)
    for i, n in enumerate(names):
        ax.text(parts[n], i, f"  {parts[n]:,}  ({parts[n] / total:.1%})",
                va="center")
    ax.invert_yaxis(); ax.set_xlim(0, max(parts.values()) * 1.45)
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_title(f"Where the {total:,} parameters are")
    plt.show()


def draw_task(source, start):
    target = sorted(source)
    rows = [("source", source), ("decoder reads", [start] + target[:-1]),
            ("must answer", target)]
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for r, (name, values) in enumerate(rows):
        y = 2 - r
        ax.text(-0.6, y, name, ha="right", va="center")
        for i, v in enumerate(values):
            _box(ax, i, y, "start" if name != "source" and v == start else str(v),
                 w=0.8, h=0.7)
    ax.set_xlim(-2.8, len(source) - 0.4); ax.set_ylim(-0.6, 2.6); _bare(ax)
    ax.set_title("Toy translation: the same digits, sorted")
    plt.show()


def draw_two_stacks():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _box(ax, 0, 0, "source tokens", w=2.6)
    _box(ax, 0, 1.6, "encoder blocks\nself-attention, no mask\nfeed-forward",
         w=2.8, h=1.3, size=9.5)
    _box(ax, 5, 0, "words written so far", w=2.6)
    _box(ax, 5, 2.0, "decoder blocks\ncausal self-attention\ncross-attention\n"
         "feed-forward", w=2.8, h=1.7, size=9.5)
    _box(ax, 5, 3.9, "scores for the next word", w=2.8)
    for a, b in [((0, 0.3), (0, 0.95)), ((5, 0.3), (5, 1.15)),
                 ((5, 2.85), (5, 3.6)), ((1.4, 1.6), (3.6, 1.95))]:
        _arrow(ax, a, b)
    ax.text(2.5, 2.05, "encoder output", ha="center", fontsize=9.5)
    ax.set_xlim(-1.7, 6.7); ax.set_ylim(-0.5, 4.4); _bare(ax)
    ax.set_title("The encoder-decoder")
    plt.show()


print("Drawing tools are ready.")

# %%
# CORE: draw badly scaled numbers now. Section 3 uses them.
messy = torch.randn(2, 5, 16) * 7 + 3        # 2 sentences, 5 tokens, 16 entries

# %% [markdown]
# **Notice:** nothing is printed. The numbers are drawn here, so the random numbers keep a fixed order.
#
# ## 1. What attention leaves undone
#
# **Why now:** attention moves information between tokens. Once its weights are fixed, it only multiplies and adds.
#
# After attention, each token's vector goes through a small network (an MLP, week 9). It is called the **feed-forward network**.
#
# It widens the vector to four times its width, bends it with a nonlinearity, and narrows it back.
#
# In words: multiply by the matrix W1, apply GELU (a smooth ReLU), then multiply by W2.
#
# $$\mathrm{FFN}(x) = W_2 \, \mathrm{GELU}(W_1 x + b_1) + b_2$$

# %%
# CORE: the feed-forward network.
class FeedForward(nn.Module):
    def __init__(self, d, expand=4):
        super().__init__()
        self.up = nn.Linear(d, expand * d)       # widen: d to 4d
        self.down = nn.Linear(expand * d, d)     # narrow: 4d back to d

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))     # bend between the two

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `self.up` | Widens each vector from d to 4d numbers. |
# | `F.gelu` | Bends: small and negative numbers are pushed toward 0. |
# | `self.down` | Narrows back to d numbers. |

# %%
# CORE: the same network at every position.
ff = FeedForward(16)
x = torch.randn(2, 5, 16)
print("shape in and out:", tuple(x.shape), tuple(ff(x).shape))
alone = ff(x[:, 3:4])                            # give it token 3 on its own
print("token 3 gets the same output with or without its neighbors:",
      torch.allclose(ff(x)[:, 3:4], alone, atol=1e-6))

# %% [markdown]
# **Notice:** this is what **position-wise** means. The network is applied to every token separately, so it moves no information.
#
# ### A small network that computes XOR
#
# **XOR** means "one or the other, but not both". One token carries two bits, a and b. The answer is 1 if exactly one bit is 1.

# %%
# PICTURE: the four inputs and their answers.
draw_bits()

# %% [markdown]
# A sum cannot do this. Any weighted sum gives (1, 1) the value of (1, 0) plus (0, 1) minus (0, 0).
#
# With the wanted answers that is 1 + 1 − 0 = 2, not 0.
#
# A small feed-forward network with two hidden units can do it. We set its weights by hand.

# %%
# PICTURE: the small network.
draw_small_net()

# %% [markdown]
# **Decide first.** The input is (1, 1). What are h1, h2 and the output h1 − 2 × h2?

# %%
# CORE: the hand-made network on all four inputs.
for a, b in [(0, 0), (1, 0), (0, 1), (1, 1)]:
    h1 = max(0, a + b)
    h2 = max(0, a + b - 1)
    print(f"a={a} b={b}   h1={h1}  h2={h2}   output h1 - 2*h2 = {h1 - 2 * h2}")

# %% [markdown]
# **Notice:** the outputs are 0, 1, 1, 0. ReLU made h2 stay at 0 until both bits are 1.
#
# ### What attention cannot do alone
#
# For a sequence of one token, the only attention weight is 1. Then the layer is exactly linear.
#
# So a model with attention but no feed-forward network should fail on XOR. We test it by training.

# %%
# CORE: the compact multi-head attention of week 18.
class Attention(nn.Module):
    def __init__(self, d, h, causal=False):
        super().__init__()
        self.h, self.causal = h, causal
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, context=None):
        c = x if context is None else context        # cross-attention reads context
        def split(t):
            return t.view(t.shape[0], t.shape[1], self.h, -1).transpose(1, 2)
        z = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(c)),
                                           split(self.v(c)), is_causal=self.causal)
        return self.o(z.transpose(1, 2).reshape(x.shape))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `q, k, v, o` | Query, key, value and output matrices. |
# | `c = ...` | Self-attention reads x. Cross-attention reads another sequence. |
# | `split` | Cuts each vector into h heads. |
# | `scaled_dot_product_attention` | Scores, softmax and mix, with a causal mask if asked. |
# | `return` | Joins the heads and applies the output matrix. |

# %%
# CORE: the data. Four sequences of one token, and their answers.
bits = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])[:, None, :]
xor = torch.tensor([0, 1, 1, 0])
print("bits:", tuple(bits.shape), "  answers:", xor.tolist())

# %%
# CORE: train a tiny model, with or without the feed-forward network.
def learn_xor(use_mlp):
    torch.manual_seed(1)
    parts = nn.ModuleDict(dict(inp=nn.Linear(2, 16), attn=Attention(16, 2),
                               ff=FeedForward(16), out=nn.Linear(16, 2)))
    opt = torch.optim.Adam(parts.parameters(), lr=1e-2)
    for _ in range(300):
        x = parts["inp"](bits)
        x = x + parts["attn"](x)
        if use_mlp:
            x = x + parts["ff"](x)
        logits = parts["out"](x)[:, 0]
        loss = F.cross_entropy(logits, xor)
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item(), logits.argmax(-1).tolist()

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `parts = ...` | Input layer, attention, feed-forward network, output layer. |
# | `x = x + ...` | Each sub-layer adds to the vector. |
# | `if use_mlp` | The switch for the experiment. |
# | `loss`, `opt` | 300 steps of training (week 7). |

# %%
# CORE: run it both ways.
for use_mlp in [False, True]:
    loss, answers = learn_xor(use_mlp)
    print(f"with feed-forward: {use_mlp!s:5}   loss {loss:.3f}   "
          f"answers {answers}   (right: {xor.tolist()})")
print(f"ln 2 = {math.log(2):.3f}")

# %% [markdown]
# **Notice:** without the network the loss stays at ln 2 = 0.693, the loss of a coin flip. With it, the loss goes to about 0.
#
# **Keep this.** Attention moves information between tokens. The feed-forward network, wide and nonlinear, computes on each token alone.
#
# ## 2. The residual stream
#
# **Why now:** stacks of many layers are hard to train, unless each layer only adds to what is there.
#
# Each token has one vector that travels up through the model. A sub-layer reads it and **adds** its result.
#
# This vector is the **residual stream**. In words: the new stream is the old stream plus what the sub-layer computed.
#
# $$x \leftarrow x + f(x)$$
#
# **Decide first.** A token starts as (3, 1). Attention adds (−1, 2), and the feed-forward network adds (0.5, 0.5). What is on the stream?

# %%
# CORE: add the two contributions.
start = np.array([3.0, 1.0])
from_attention = np.array([-1.0, 2.0])
from_ff = np.array([0.5, 0.5])
print("on the stream at the end:", start + from_attention + from_ff)

# %%
# PICTURE: the stream as arrows. Black is the stream, green is what is added.
draw_stream(start, [("attention adds", from_attention),
                    ("feed-forward adds", from_ff)])

# %% [markdown]
# **Notice:** the answer is (2.5, 3.5). The (3, 1) is still part of the sum, because nothing was replaced.
#
# Two design rules follow. Every sub-layer must give vectors of the same width as the stream.
#
# And a sum passes the gradient back unchanged (week 11).
#
# **Keep this.** Sub-layers read the stream and add to it. Nothing on it is replaced.
#
# ## 3. Layer normalization, by hand
#
# **Why now:** a running sum drifts in size. Each sub-layer should read numbers on a standard scale.
#
# Layer norm works on **one token's vector at a time**. It subtracts the mean and divides by the standard deviation.
#
# **Decide first.** One token's vector is [2, 4, 6, 8]. What is its mean? What is left after you subtract it?

# %%
# PICTURE: the four entries of one token's vector.
draw_entries([("x", [2, 4, 6, 8], INK)], "One token's vector")

# %%
# CORE: mean, then subtract it.
x = torch.tensor([2.0, 4.0, 6.0, 8.0])
centered = x - x.mean()
print("mean:", x.mean().item())
print("x - mean:", centered)

# %%
# CORE: square, average, take the root, divide.
variance = (centered ** 2).mean()
std = variance.sqrt()
by_hand = centered / std
print(f"variance {variance:.0f}   standard deviation {std:.3f}")
print("by hand :", by_hand)
print("PyTorch :", F.layer_norm(x, (4,)))

# %% [markdown]
# **Notice:** the result is [−1.342, −0.447, 0.447, 1.342]. Its mean is 0 and its standard deviation is 1.
#
# **Decide first.** Another token has [20, 40, 60, 80], ten times as large. What does it get?

# %%
# CORE: a vector ten times as large.
print("ten times larger:", F.layer_norm(10 * x, (4,)))

# %%
# PICTURE: before and after, for the small and the large vector.
draw_entries([("x", x.tolist(), INK), ("10 x", (10 * x).tolist(), INK),
              ("both, after layer norm", by_hand.tolist(), BLUE)],
             "Layer norm removes the size")

# %% [markdown]
# **Notice:** both vectors give the same four numbers.
#
# The full formula has a learned scale γ (gamma) and shift β (beta). A tiny number ε (epsilon) avoids dividing by zero.
#
# $$\mathrm{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta$$
#
# Here μ (mu) is the mean and σ² the variance. The sign ⊙ means: multiply entry by entry.
#
# **Decide first.** Which scale and shift give back [2, 4, 6, 8]?

# %%
# CORE: the model can undo the normalization with scale and shift.
gamma, beta = std, x.mean()
print(f"gamma {gamma:.3f}   beta {beta:.0f}")
print("gamma * normalized + beta:", gamma * by_hand + beta)

# %% [markdown]
# **Notice:** the scale 2.236 and the shift 5 bring back the start. So the normalization takes nothing away that the model cannot restore.
#
# Now the same thing as a layer.

# %%
# CORE: layer norm as a layer.
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))
        self.shift = nn.Parameter(torch.zeros(d))
        self.eps = eps                                  # no division by zero

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)   # divide by d, not d - 1
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `scale`, `shift` | γ and β, one pair for each entry. They start at 1 and 0. |
# | `dim=-1` | Mean and variance over the entries of one token's vector. |
# | `return` | The formula above. |
#
# We test it on the badly scaled numbers drawn at the start: 2 sentences of 5 tokens.

# %%
# PICTURE: all the badly scaled entries.
draw_spread(messy, "Input of the test: badly scaled entries")

# %%
# CORE: one token's vector before and after, and the check against PyTorch.
norm = LayerNorm(16)
before, after = messy[0, 0], norm(messy)[0, 0].detach()
print(f"before: mean {before.mean():.2f}, std {before.std(unbiased=False):.2f}")
print(f"after : mean {after.mean():.2f}, std {after.std(unbiased=False):.2f}")
print("same as nn.LayerNorm:",
      torch.allclose(norm(messy), nn.LayerNorm(16)(messy), atol=1e-5))

# %% [markdown]
# **Notice:** other tokens and other sentences play no part. The result is the same for a batch of 1 or of 1,000.
#
# That is why transformers do not use batch norm (week 11).
#
# **Keep this.** Layer normalization brings one token's vector to mean 0 and standard deviation 1. Then it applies a learned scale and shift.
#
# ## 4. One block, one step at a time
#
# **Why now:** all parts are on the table. Now we put them in order.
#
# This order is **pre-norm**, used by most models since GPT-2. The norm comes before each sub-layer.

# %%
# PICTURE: the path through one block.
draw_block()

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `norm1`, `norm2` | Make the copy that a sub-layer reads. |
# | `attn` | Gathers from other tokens. |
# | `ff` | Computes on each token alone. |
# | `drop` | Dropout: during training, sets some numbers to 0 (week 11). |
# | `x = x + self.drop(self.attn(self.norm1(x)))` | Attention adds what it gathered. |
# | `x = x + self.drop(self.ff(self.norm2(x)))` | The network adds what it computed. |

# %%
# CORE: the block.
class Block(nn.Module):
    def __init__(self, d, h, causal=True, dropout=0.0):
        super().__init__()
        self.norm1, self.attn = LayerNorm(d), Attention(d, h, causal)
        self.norm2, self.ff = LayerNorm(d), FeedForward(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x

# %%
# CORE: a block for width 16 with 4 heads, and one sentence of 5 tokens.
block = Block(d=16, h=4)
x = torch.randn(1, 5, 16)
print("block keeps the shape:", tuple(x.shape), "->", tuple(block(x).shape))

# %%
# PICTURE: the entries that go into the block.
draw_spread(x, "Stream into the block: 5 tokens of 16 entries")

# %% [markdown]
# Now we walk through the block, one step at a time, and print each shape.

# %%
# CORE: the first half: copy, attention, add.
copy1 = block.norm1(x)
added1 = block.attn(copy1)
middle = x + added1
print("copy that attention reads:", tuple(copy1.shape))
print("what attention adds      :", tuple(added1.shape))
print("stream after the first + :", tuple(middle.shape))

# %%
# CORE: the second half: copy, widen, narrow, add.
copy2 = block.norm2(middle)
hidden = F.gelu(block.ff.up(copy2))
added2 = block.ff.down(hidden)
out = middle + added2
print("second copy:", tuple(copy2.shape), "  hidden:", tuple(hidden.shape))
print("added      :", tuple(added2.shape), "  stream out:", tuple(out.shape))
print("same as block(x):", torch.allclose(out, block(x)))

# %% [markdown]
# **Notice:** the hidden layer is four times as wide, 64. Everywhere else the width stays 16.
#
# Where can each token look? We compute the weights of the first head with the causal mask.

# %%
# CORE: the attention weights of head 1 (4 entries for each head).
q = block.attn.q(copy1)[0, :, :4]
k = block.attn.k(copy1)[0, :, :4]
later = torch.triu(torch.ones(5, 5, dtype=torch.bool), 1)
scores = (q @ k.T / math.sqrt(4)).masked_fill(later, float("-inf"))
weights = torch.softmax(scores, dim=-1).detach()

# %%
# PICTURE: who attends to whom.
draw_weights(weights.tolist())

# %% [markdown]
# **Notice:** the first token can only look at itself, so its weight is 1.00. The cells above the diagonal are 0.
#
# ### Where dropout goes
#
# `self.drop` stands on what a sub-layer adds, not on the stream. So the stream itself is never set to 0.
#
# Here the dropout share is 0, so it does nothing.
#
# ### The stream is a running sum
#
# Every step is an addition. So the output is the input plus what all sub-layers added.
#
# We record each addition and add them up ourselves.
#
# A line with two `=` signs stores one result in two places. Here the result gets a short name such as `a`, and it also becomes an entry of `contributions`.

# %%
# CORE: three blocks, and a record of every addition.
torch.manual_seed(2)
blocks = nn.ModuleList([Block(16, 4) for _ in range(3)])
stream, contributions = x, {"embedding": x}
for i, b in enumerate(blocks):
    a = contributions[f"block {i} attention"] = b.attn(b.norm1(stream))
    stream = stream + a
    m = contributions[f"block {i} feed-forward"] = b.ff(b.norm2(stream))
    stream = stream + m

# %% [markdown]
# **Notice:** `contributions` holds the input and six additions.

# %%
# CORE: compare the sum with the stack itself.
direct = x
for b in blocks:
    direct = b(direct)
print("sum of all contributions equals the output:",
      torch.allclose(sum(contributions.values()), direct, atol=1e-5))
for name, c in contributions.items():
    print(f"{name:22s} size for the last token: {c[0, -1].norm():.2f}")

# %% [markdown]
# **Notice:** the sum is the output. Researchers read a transformer this way: one shared stream, many readers and writers.
#
# ### A mistake: replace, do not add
#
# Someone writes `x = self.attn(self.norm1(x))` as the first line. The `x +` is missing.

# %%
# CORE: the same block with the first + missing.
def block_with_mistake(x):
    x = block.attn(block.norm1(x))             # mistake: the stream is replaced
    return x + block.ff(block.norm2(x))

# %% [markdown]
# **Notice:** it runs, and the shapes are right. No error message warns you.

# %%
# CORE: how much of the input is left? Cosine of input and output, per token.
with torch.no_grad():
    fixed = F.cosine_similarity(x, block(x), dim=-1)[0]
    broken = F.cosine_similarity(x, block_with_mistake(x), dim=-1)[0]
print("add (the fix)    :", fixed, f" mean {fixed.mean():.2f}")
print("replace (mistake):", broken, f" mean {broken.mean():.2f}")

# %%
# PICTURE: the two versions, token by token.
draw_cosines(fixed.tolist(), broken.tolist())

# %% [markdown]
# **Notice:** with the mistake, the output has little to do with the input. The fix is `x = x + self.attn(self.norm1(x))`.
#
# **Keep this.** Attention reads a normalized copy of the stream and adds what it gathered. The feed-forward network reads a normalized copy and adds what it computed.
#
# ## 5. Pre-norm or post-norm
#
# **Why now:** the 2017 paper put the norm in another place. In a deep stack the place matters.
#
# | Name | Formula | What the norm touches |
# |---|---|---|
# | post-norm (2017) | x = norm(x + sublayer(x)) | the whole stream |
# | pre-norm | x = x + sublayer(norm(x)) | only the copy that is read |
# | no norm | x = x + sublayer(x) | nothing |
#
# **Decide first.** Each block makes its input 1.5 times as large. How large is a 1 after 8 blocks? After 32?

# %%
# CORE: growth by a factor of 1.5 for each block.
print(f"after  8 blocks: {1.5 ** 8:,.1f}")
print(f"after 32 blocks: {1.5 ** 32:,.0f}")

# %% [markdown]
# **Notice:** about 26, then about 430,000. Growth that repeats gets large fast.
#
# Now a real test. We build stacks at their random start, with no training.

# %%
# CORE: one block that can be pre-norm, post-norm, or without norm.
class FlexBlock(nn.Module):
    def __init__(self, d, h, mode):
        super().__init__()
        self.mode, self.attn, self.ff = mode, Attention(d, h), FeedForward(d)
        self.n1, self.n2 = LayerNorm(d), LayerNorm(d)

    def forward(self, x):
        if self.mode == "pre":
            x = x + self.attn(self.n1(x))
            return x + self.ff(self.n2(x))
        if self.mode == "post":
            x = self.n1(x + self.attn(x))
            return self.n2(x + self.ff(x))
        x = x + self.attn(x)
        return x + self.ff(x)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `"pre"` | Normalizes the copy, then adds. |
# | `"post"` | Adds, then normalizes the whole stream. |
# | the last two lines | No norm: only adds. |

# %%
# CORE: random weights that roughly keep the scale of their input.
def init_wide(module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=1 / math.sqrt(module.in_features))
        nn.init.zeros_(module.bias)

# %% [markdown]
# **Notice:** each weight has a standard deviation of 1 ÷ √(number of inputs).

# %%
# CORE: size and similarity to the input after every block.
def profile(mode, depth=24, d=64):
    torch.manual_seed(3)
    net = nn.ModuleList([FlexBlock(d, 4, mode) for _ in range(depth)])
    net.apply(init_wide)
    start = x = torch.randn(8, 16, d)
    size, similarity = [], []
    with torch.no_grad():
        for b in net:
            x = b(x)
            size.append(x.pow(2).mean().sqrt().item())
            similarity.append(F.cosine_similarity(x, start, dim=-1).mean().item())
    return size, similarity

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `net` | A stack of `depth` blocks with random weights. |
# | `start` | 8 sentences of 16 random token vectors. |
# | `size` | The typical size of an entry (root of the mean square). |
# | `similarity` | Cosine with the input, averaged over the tokens. |

# %%
# CORE: three stacks of 24 blocks.
names = {"none": "no norm", "post": "post-norm", "pre": "pre-norm"}
results = {names[m]: profile(m) for m in names}
for name, (size, sim) in results.items():
    print(f"{name:10s} size after block 1: {size[0]:8.3g}   after block 24: "
          f"{size[-1]:8.3g}   similarity after block 24: {sim[-1]:.2f}")

# %%
# PICTURE: size and similarity, block by block.
draw_depth(results)

# %% [markdown]
# - **No norm.** A larger input gives a larger output, so the size multiplies from block to block.
# - **Post-norm.** The size stays at 1. But each norm also shrinks the earlier parts, so the input fades away.
# - **Pre-norm.** Each sub-layer adds a result of limited size. The stream grows slowly, and part of the input is left.
#
# Post-norm models can be trained, as the 2017 paper showed. Deep ones need a careful warm-up of the learning rate.
#
# Pre-norm needs one more norm at the top, because the stream leaves the last block unnormalized.
#
# ### A mistake: no norm at all
#
# We go to 32 blocks and watch the size, beside the pre-norm stack. The lesson page uses other random numbers, so its sizes differ.

# %%
# CORE: the stack without norm, and the fix, 32 blocks deep.
deep_none = profile("none", depth=32)
deep_pre = profile("pre", depth=32)
print("blocks   no norm (mistake)   pre-norm (fix)")
for n in [1, 4, 8, 16, 24, 32]:
    print(f"{n:6d} {deep_none[0][n - 1]:19,.2f} {deep_pre[0][n - 1]:16,.2f}")
print(f"cosine with the input after 32 blocks: no norm {deep_none[1][-1]:.2f}, "
      f"pre-norm {deep_pre[1][-1]:.2f}")

# %%
# PICTURE: the mistake beside the fix.
draw_depth({"no norm": deep_none, "pre-norm": deep_pre})

# %% [markdown]
# **Notice:** without a norm the size explodes. With pre-norm it grows slowly.
#
# **Keep this.** Pre-norm normalizes only the copy that a sub-layer reads. The stream is left alone, so the input still reaches the top.
#
# ## 6. Counting parameters
#
# **Why now:** the first thing to know about any model is its size.
#
# A GPT-style model has a token table, a position table and a stack of blocks.
#
# A final norm and an output layer come last.

# %%
# CORE: the whole model.
class TinyGPT(nn.Module):
    def __init__(self, vocab, d, layers, h, context):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(layers)])
        self.norm = LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))        # one score per vocabulary entry

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `tok`, `pos` | One vector for each token and each position. |
# | `blocks` | The stack. |
# | `norm` | The last norm at the top. |
# | `head` | Turns each vector into one score for each vocabulary entry. |

# %%
# CORE: a small one: 100 words, width 64, 2 blocks.
model = TinyGPT(vocab=100, d=64, layers=2, h=4, context=32)
print("logits:", tuple(model(torch.randint(0, 100, (3, 10))).shape))

# %% [markdown]
# Count by hand. The width is d, the vocabulary V, the context T and the number of blocks L.
#
# | Part | Parameters |
# |---|---|
# | token table | V d |
# | position table | T d |
# | attention, per block | 4d² + 4d (four d × d matrices and their biases) |
# | feed-forward, per block | 8d² + 5d (d × 4d and back, biases 4d and d) |
# | two norms, per block | 4d (scale and shift, twice) |
# | final norm | 2d |
# | output layer | V d, or nothing if it shares the token table |
#
# **Decide first.** Take the smallest width, d = 2. How many parameters has one block?

# %%
# CORE: the three parts of one block.
def block_parts(d):
    return 4 * d * d + 4 * d, 8 * d * d + 5 * d, 4 * d

print("d = 2  :", block_parts(2), "total", sum(block_parts(2)))
tiny = Block(2, 1)
print("PyTorch counts:", sum(p.numel() for p in tiny.parameters()))

# %% [markdown]
# **Notice:** 24 + 42 + 8 = 74, and PyTorch counts the same. Now the width 768, the width of the smallest GPT-2.

# %%
# CORE: one block of width 768.
attention, feed_forward, norms = block_parts(768)
one_block = attention + feed_forward + norms
print(f"attention {attention:,}   feed-forward {feed_forward:,}   norms {norms:,}")
print(f"one block {one_block:,}   twelve blocks {12 * one_block:,}")

# %%
# CORE: the formula for the whole model.
def count_parameters(vocab, d, layers, context, tied=False):
    attention, feed_forward, norms = block_parts(d)
    parts = {
        "token table": vocab * d,
        "position table": context * d,
        "attention": layers * attention,
        "feed-forward": layers * feed_forward,
        "norms": layers * norms + 2 * d,
        "output layer": 0 if tied else vocab * d,
    }
    return parts, sum(parts.values())

# %% [markdown]
# **Notice:** each row of the table above is one line. The number of heads is not there.

# %%
# CORE: formula against PyTorch for the small model.
parts, total = count_parameters(100, 64, 2, 32)
actual = sum(p.numel() for p in model.parameters())
print(f"formula {total:,}   model {actual:,}   equal: {total == actual}")

# %% [markdown]
# Now the published shape of the smallest GPT-2. It has 50,257 tokens, width 768, 12 blocks and 1,024 positions.
#
# Its output layer is **tied**: it uses the token table's numbers again, so it adds no parameters.

# %%
# CORE: the formula.
parts, total = count_parameters(50257, 768, 12, 1024, tied=True)
for name, n in parts.items():
    print(f"{name:15s} {n:>12,}  {n / total:6.1%}")
print(f"{'total':15s} {total:>12,}")

# %%
# PICTURE: the parts as bars.
draw_parts(parts, total)

# %% [markdown]
# Now PyTorch counts it. The "meta" device stores only shapes, so we need no memory for the numbers.

# %%
# CORE: build the full shape and count it.
with torch.device("meta"):
    big = TinyGPT(vocab=50257, d=768, layers=12, h=12, context=1024)
big.head.weight = big.tok.weight                 # tie the output to the token table
print(f"one block : {sum(p.numel() for p in big.blocks[0].parameters()):,}")
print(f"whole model: {sum(p.numel() for p in big.parameters()):,}")
print("equals the formula:", sum(p.numel() for p in big.parameters()) == total)

# %% [markdown]
# **Notice:** about 124 million. In a block, two thirds of the matrix numbers are in the feed-forward network (8d² against 4d²).
#
# **Keep this.** A block has about 12 d² parameters, two thirds of them in the feed-forward network. The number of heads does not appear.
#
# ## 7. Encoder, decoder, and both
#
# **Why now:** the block comes in three variants.
#
# | Family | What a block holds and what a token sees | Good for |
# |---|---|---|
# | Encoder only | self-attention, feed-forward; the whole input | understanding a text |
# | Decoder only | causal self-attention, feed-forward; only the past | writing text |
# | Encoder-decoder | both, plus cross-attention to the input | translation |
#
# The 2017 model was a translator with two stacks.

# %%
# PICTURE: the two stacks.
draw_two_stacks()

# %% [markdown]
# A decoder block has three sub-layers. It looks at its own words, then at the source, then computes.

# %%
# CORE: the encoder-decoder.
class EncoderDecoder(nn.Module):
    def __init__(self, vocab, d, h, layers, context):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(context, d)
        self.encoder = nn.ModuleList([Block(d, h, causal=False) for _ in range(layers)])
        self.decoder = nn.ModuleList([nn.ModuleDict(dict(
            n1=LayerNorm(d), self_attn=Attention(d, h, causal=True),
            n2=LayerNorm(d), cross=Attention(d, h),
            n3=LayerNorm(d), ff=FeedForward(d))) for _ in range(layers)])
        self.enc_norm, self.dec_norm = LayerNorm(d), LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def embed(self, ids):
        return self.tok(ids) + self.pos(torch.arange(ids.shape[1]))

    def encode(self, source):
        x = self.embed(source)
        for b in self.encoder:
            x = b(x)
        return self.enc_norm(x)

    def decode(self, target, memory):
        x = self.embed(target)
        for b in self.decoder:
            x = x + b["self_attn"](b["n1"](x))                # the words so far
            x = x + b["cross"](b["n2"](x), context=memory)    # the source sentence
            x = x + b["ff"](b["n3"](x))                       # compute
        return self.head(self.dec_norm(x))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `encoder` | Blocks without a mask. |
# | `decoder` | Blocks with causal attention, cross-attention and a feed-forward network. |
# | `encode` | Reads the source. Its output is called `memory`. |
# | `decode` | Reads the words so far and the memory. Gives scores for the next word. |

# %%
# CORE: build it, and check the shapes.
torch.manual_seed(0)
START, VOCAB, LENGTH = 10, 11, 6                  # ten digits and a start token
net = EncoderDecoder(VOCAB, d=48, h=4, layers=2, context=8)
source, target_in = torch.randint(0, 10, (3, 6)), torch.randint(0, 10, (3, 4))
memory = net.encode(source)
print("encoder output (memory):", tuple(memory.shape))
print("logits:", tuple(net.decode(target_in, memory).shape), "for 4 target tokens")

# %% [markdown]
# ### Train it on a toy translation
#
# The task: turn 6 digits into the same digits, sorted from small to large.

# %%
# PICTURE: one example, written by hand.
draw_task([7, 2, 9, 2, 0, 5], start=10)

# %% [markdown]
# During training the decoder gets the right answer, shifted by one place. It reads a start token and must give the first digit.
#
# Feeding the right earlier tokens like this is called **teacher forcing**. The causal mask stops it from reading ahead.

# %%
# CORE: 301 training steps.
opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for step in range(301):
    source = torch.randint(0, 10, (64, LENGTH))
    target = source.sort(dim=1).values
    reads = torch.cat([torch.full((64, 1), START), target[:, :-1]], dim=1)
    logits = net.decode(reads, net.encode(source))
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}   loss {loss.item():.3f}")

# %% [markdown]
# **Notice:** the loss falls toward 0.
#
# **Decide first.** Without the answers, how often does the encoder run to write 6 digits? And the decoder?

# %%
# CORE: translate, one token at a time.
@torch.no_grad()
def translate(source):
    memory = net.encode(source)                        # once
    written = torch.full((len(source), 1), START)
    for _ in range(LENGTH):                            # once for each token
        next_token = net.decode(written, memory)[:, -1].argmax(-1, keepdim=True)
        written = torch.cat([written, next_token], dim=1)
    return written[:, 1:]

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `memory` | The encoder runs once. |
# | `written` | Starts with the start token. |
# | `net.decode` | Reads everything written so far. The best score is added. |

# %%
# CORE: new sequences, and the share of fully right answers.
source = torch.randint(0, 10, (4, LENGTH))
for s, t in zip(source.tolist(), translate(source).tolist()):
    print(s, "->", t)
test = torch.randint(0, 10, (1000, LENGTH))
right = (translate(test) == test.sort(dim=1).values).all(dim=1).float().mean()
print("whole sequences right:", right.item())

# %% [markdown]
# **Notice:** the encoder ran once, and the decoder ran 6 times. A decoder alone, without cross-attention, is a GPT: week 21.
#
# ### Counting the 2017 model
#
# The base model had width 512, 8 heads and a hidden width of 2,048.
#
# It had 6 encoder blocks and 6 decoder blocks.
#
# We assume one shared vocabulary of 37,000 entries, no biases in attention and fixed sinusoidal positions.

# %%
# CORE: the parts of one block of the 2017 model.
d, layers, vocab = 512, 6, 37000
attention = 4 * d * d
feed_forward = 2 * d * (4 * d) + 4 * d + d
norm_size = 2 * d
print(f"attention {attention:,}   feed-forward {feed_forward:,}   norm {norm_size:,}")

# %%
# CORE: both stacks and the shared table.
encoder = layers * (attention + feed_forward + 2 * norm_size)
decoder = layers * (2 * attention + feed_forward + 3 * norm_size)   # two attentions
print(f"encoder {encoder:,}   decoder {decoder:,}   embeddings {vocab * d:,}")
print(f"total {encoder + decoder + vocab * d:,}")

# %% [markdown]
# **Notice:** about 63 million. The paper reports 65 million, and the exact total depends on the vocabulary and the biases.
#
# **Keep this.** An encoder block lets a token see the whole input. A decoder block lets it see only what came before, and cross-attention joins the two.
#
# ## Common confusions
#
# | Belief | What is true |
# |---|---|
# | A sub-layer replaces the token's vector. | It adds to it. |
# | Layer norm uses the other tokens or sentences. | It uses the entries of one vector only. |
# | The feed-forward network mixes tokens. | It treats each token alone. |
# | Most parameters are in attention. | Two thirds of a block is the feed-forward network. |
# | More heads mean more parameters. | The heads share the same width. |
# | The encoder runs again for every word. | It runs once. Only the decoder runs again. |
#
# ## Recap: the page to keep
#
# | Part | What it does | Parameters per block |
# |---|---|---|
# | Attention | moves information between tokens | 4d² + 4d |
# | Feed-forward | computes on each token alone | 8d² + 5d |
# | Two layer norms | put each copy on a standard scale | 4d |
# | Residual stream | adds up everything | none |
#
# - A block is norm, attention, add, norm, feed-forward, add.
# - The stream is a running sum, and pre-norm leaves its direct path alone.
# - Encoder: no mask. Decoder: causal mask. Encoder-decoder: both, joined by cross-attention.
#
# **Next:** the practice notebook. Then, in week 21, you train a decoder-only model of your own.
