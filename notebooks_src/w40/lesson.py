# %% [markdown]
# # Week 40 · Multimodal models
#
# A language model reads text. A photo and a sound are not text.
# A **multimodal** model handles more than one kind of data, such as pictures, text and sound.
#
# One question comes back again and again: **how do we turn this into a list of vectors?**
# A **vector** is a list of numbers.
#
# **What this notebook builds**
#
# 1. A picture cut into patches, so that it becomes a row of tokens.
# 2. A tiny vision transformer that names shapes.
# 3. A tiny model that puts pictures and captions into one space.
# 4. A projector that gives a tiny language model eyes.
# 5. The price of a picture, counted in tokens.
# 6. Sound as frames and as entries of a list.
# 7. A diffusion model that makes points out of noise.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in every chart**
#
# | Color | Meaning |
# |---|---|
# | Blue | a picture and its tokens |
# | Amber | text |
# | Green | a right pair, or a finished sample |
# | Rose | noise and mistakes |
# | Teal | sound |
#
# Our small pictures have their own red, green and blue. Those colors are part of the pictures.
#
# Real models are far larger and see hundreds of millions of pictures. Ours are tiny. The steps are the same.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Cosine similarity (week 14):** a number that says how much two vectors point the same way.
# - **Attention (week 17):** each token collects information from the other tokens.
# - **Cross-attention (week 18):** the tokens of one sequence look at the tokens of another.
# - **Contrastive learning (week 37):** pull matching pairs together, and push other pairs apart.

# %%
# CORE: load the libraries and fix the random numbers.
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
rng = np.random.default_rng(0)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN, RED, TEAL = "#2747D4", "#C77700", "#17694A", "#C62F45", "#0F7C8C"
GRAY, PALE, INK = "#8A92A6", "#D9DCE5", "#1B1F2A"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _show(ax, img, title="", color=INK, size=9):
    """A 3 x H x W image, as a tensor or an array."""
    ax.imshow(np.clip(np.asarray(img).transpose(1, 2, 0), 0, 1))
    ax.set_title(title, fontsize=size, color=color); ax.axis("off")


def _done():
    plt.tight_layout(); plt.show()


def draw_gallery(images, pairs):
    fig, axes = plt.subplots(2, 6, figsize=(9, 3.4))
    for ax, im, (c, s) in zip(axes.flat, images, pairs):
        _show(ax, im, f"{c} {s}")
    _done()


def draw_tokens(img, tokens, title):
    fig, axes = plt.subplots(1, 17, figsize=(13, 1.6),
                             gridspec_kw={"width_ratios": [3] + [1] * 16})
    _show(axes[0], img[0], "image")
    for i in range(16):
        _show(axes[i + 1], tokens[0, i].reshape(3, 4, 4), str(i + 1), BLUE)
    fig.suptitle(title, fontsize=10.5, fontweight="bold")
    _done()


def draw_rebuilt(img, good, bad):
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.7))
    _show(axes[0], img[0], "the image")
    _show(axes[1], good[0], "rebuilt from right tokens", GREEN)
    _show(axes[2], bad[0], "rebuilt from wrong tokens", RED)
    _done()


def draw_shuffle(img, shuffled):
    fig, axes = plt.subplots(1, 2, figsize=(5, 2.7))
    _show(axes[0], img[0], "the image")
    _show(axes[1], shuffled[0], "the same 16 patches, shuffled", RED)
    _done()


def draw_where(x, labels):
    fig, axes = plt.subplots(1, 6, figsize=(9, 2))
    for ax, im, s in zip(axes, x, labels):
        _show(ax, im, "right half" if s else "left half")
        ax.axvline(7.5, color="white", ls="--", lw=1)
    _done()


def draw_losses(loss_what, loss_pos, loss_no):
    smooth = lambda v: np.convolve(v, np.ones(15) / 15, mode="valid")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].plot(smooth(loss_what), color=BLUE)
    axes[0].set_title("What: naming the shape")
    axes[1].plot(smooth(loss_pos), color=BLUE, label="with positions")
    axes[1].plot(smooth(loss_no), color=RED, ls="--", label="without positions")
    axes[1].set_title("Where: left or right half"); axes[1].legend()
    for ax in axes:
        ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.set_ylim(0)
    _done()


def draw_pairs(bank, pairs):
    fig, axes = plt.subplots(2, 5, figsize=(9, 3.9))
    for ax, p in zip(axes.flat, pairs):
        _show(ax, bank[p][0], f'"a {p[0]} {p[1]}"', AMBER)
    _done()


def draw_similarity(history, before, after, captions):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    axes[0].plot(history, color=BLUE)
    axes[0].axhline(math.log(10), ls=":", color=GRAY)
    axes[0].set_xlabel("step"); axes[0].set_title("Loss (dotted: ln 10)")
    names = [c[2:] for c in captions]
    for ax, S, title in [(axes[1], before, "Similarity before"),
                         (axes[2], after, "Similarity after")]:
        im = ax.imshow(S, cmap="RdBu", vmin=-1, vmax=1)
        ax.set_title(title); ax.set_yticks(range(10))
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_xticks([]); ax.set_xlabel("captions, same order")
    fig.colorbar(im, ax=list(axes[1:])); plt.show()


def draw_zero_shot(results):
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    values = list(results.values())
    ax.barh(range(len(values)), values,
            color=[GREEN if v > 0.5 else RED for v in values])
    for i, v in enumerate(values):
        ax.text(v + 0.015, i, f"{v:.2f}", va="center")
    ax.set_yticks(range(len(values))); ax.set_yticklabels(list(results))
    ax.invert_yaxis(); ax.set_xlim(0, 1.12); ax.set_xlabel("share of pictures named right")
    _done()


def draw_answers(counts, title):
    names, values = zip(*sorted(counts.items(), key=lambda kv: -kv[1]))
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(names) + 1.2))
    ax.barh(range(len(names)), values, color=RED)
    for i, v in enumerate(values):
        ax.text(v + 2, i, str(v), va="center")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, 225); ax.set_xlabel("pictures (of 200)"); ax.set_title(title)
    _done()


def draw_join():
    fig, ax = plt.subplots(figsize=(10.5, 2.9))
    ax.set_xlim(0, 10.5); ax.set_ylim(2.9, 0); ax.axis("off")

    def box(x, y, w, color, text):
        ax.add_patch(plt.Rectangle((x, y), w, 0.95, fc=color, alpha=0.15, lw=0))
        ax.add_patch(plt.Rectangle((x, y), w, 0.95, fc="none", ec=color, lw=1.4))
        ax.text(x + w / 2, y + 0.48, text, ha="center", va="center", fontsize=9.5)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a,
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.5))

    box(0.1, 0.3, 1.5, BLUE, "vision\nencoder")
    box(2.7, 0.3, 1.5, BLUE, "projector")
    box(5.3, 0.3, 2.0, BLUE, "17 picture\nvectors, size 64")
    box(5.3, 1.75, 2.0, AMBER, "word vectors,\nsize 64")
    box(8.4, 1.0, 2.0, GREEN, "language\nmodel")
    arrow((1.6, 0.78), (2.7, 0.78))
    ax.text(2.15, 0.15, "size 48", ha="center", fontsize=9, color=BLUE)
    arrow((4.2, 0.78), (5.3, 0.78))
    arrow((7.3, 0.78), (8.4, 1.3))
    arrow((7.3, 2.22), (8.4, 1.7))
    plt.title("The picture goes in front of the words"); _done()


def draw_stages(vl_loss):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(vl_loss, color=BLUE); ax.axvline(150, ls="--", color=GRAY)
    ax.text(154, max(vl_loss) * 0.9, "language model unfrozen", fontsize=9)
    ax.set_xlabel("training step"); ax.set_ylabel("caption loss")
    ax.set_title("Two stages"); _done()


def draw_captions(images, written, truth):
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.6))
    for ax, im, w, tr in zip(axes.flat, images, written, truth):
        mark = "right" if w == tr else "wrong"
        _show(ax, im, f"{w}\n({mark})", GREEN if w == tr else RED)
    _done()


def draw_noise(noise, written):
    fig, axes = plt.subplots(1, 6, figsize=(11, 2.2))
    for ax, im, w in zip(axes, noise, written):
        _show(ax, im, w, RED)
    _done()


def draw_budget(rows, text=300):
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    names = [r[0] for r in rows]; y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=BLUE, label="picture tokens")
    ax.barh(y, [text] * len(rows), left=[r[1] for r in rows], color=AMBER,
            label="300 text tokens")
    for i, r in enumerate(rows):
        ax.text(r[1] + text + 60, i, f"{r[1]:,}", va="center", color=BLUE)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, 5200); ax.set_xlabel("tokens in the prompt"); ax.legend()
    _done()


def draw_wave(wave, rate):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.7),
                             gridspec_kw={"width_ratios": [2, 1]})
    axes[0].plot(np.arange(len(wave)) / rate, wave, color=TEAL, lw=0.4)
    axes[0].set_title("One second of sound"); axes[0].set_xlabel("time (s)")
    axes[1].plot(np.arange(400) / rate * 1000, wave[:400], color=TEAL, lw=1)
    axes[1].set_title("The first 25 ms: one window"); axes[1].set_xlabel("time (ms)")
    for ax in axes:
        ax.set_ylabel("loudness")
    _done()


def draw_spectrogram(spec):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.imshow(spec.T, origin="lower", aspect="auto",
              extent=[0, len(spec) * 10, 0, 2400], cmap="magma")
    ax.set_xlabel("time (ms)"); ax.set_ylabel("pitch (Hz)")
    ax.set_title("Each column is one frame, and can be one token"); _done()


def draw_codebook(spec, coded):
    """coded: dict k -> (book, ids)."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 4.6))
    panels = [("the spectrogram", spec)]
    panels += [(f"rebuilt from {k} entries", b[i]) for k, (b, i) in coded.items()]
    for ax, (title, s) in zip(axes.flat, panels):
        ax.imshow(s.T, origin="lower", aspect="auto", cmap="magma",
                  vmin=spec.min(), vmax=spec.max())
        ax.set_title(title, fontsize=10); ax.set_xlabel("frame"); ax.set_yticks([])
    _done()


def draw_ids(ids):
    fig, ax = plt.subplots(figsize=(10, 1.5))
    shades = ["#0F7C8C", "#8ED1D9", "#D9DCE5", "#07434C"]
    for t, i in enumerate(ids):
        ax.add_patch(plt.Rectangle((t, 0), 1, 1, fc=shades[i]))
    for t in [0] + [t for t in range(1, len(ids)) if ids[t] != ids[t - 1]]:
        end = next((u for u in range(t, len(ids)) if ids[u] != ids[t]), len(ids))
        if end - t > 5:
            ax.text((t + end) / 2, 1.25, f"entry {ids[t]}", ha="center", fontsize=9)
    ax.set_xlim(0, len(ids)); ax.set_ylim(0, 1.6); ax.set_yticks([])
    ax.spines["left"].set_visible(False); ax.set_xlabel("frame")
    _done()


def _cloud(ax, pts, title, color=BLUE, size=4):
    ax.scatter(*pts.T, s=size, color=color); ax.set_title(title, fontsize=10)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6); ax.set_aspect("equal")


def draw_forward(clean, noisy, levels, shares):
    fig, axes = plt.subplots(1, len(levels), figsize=(13, 2.8))
    for ax, k, pts, a in zip(axes, levels, noisy, shares):
        _cloud(ax, pts, f"level {k}: signal {a:.0%}",
               GREEN if k == 0 else RED if k == 50 else BLUE)
    _done()


def draw_path(path, real):
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8))
    for ax, k in zip(axes, (0, 20, 35, 50)):
        _cloud(ax, path[k], f"after {k} steps", RED if k == 0 else BLUE)
    axes[3].collections[0].set_color(GREEN)
    _cloud(axes[4], real, "training data", GRAY)
    _done()


def draw_runs(real, runs):
    """runs: list of (title, points, color)."""
    fig, axes = plt.subplots(1, len(runs), figsize=(3.2 * len(runs), 3.2))
    for ax, (title, pts, color) in zip(axes, runs):
        ax.scatter(*real.T, s=4, color=PALE)
        _cloud(ax, pts, title, color, 6)
    _done()

# %% [markdown]
# ## 1. A picture becomes a row of tokens
#
# A transformer reads a list of vectors. A photo is a grid of pixels, with three numbers for each pixel.
#
# One token for each pixel is too much. A photo of 224 × 224 pixels has 50,176 pixels.
# Attention compares every token with every token. That is about 2.5 billion pairs.
#
# ### A data set that we draw
#
# Each picture has 16 × 16 pixels and one shape: a circle, a square or a triangle.
# It has one of four colors, a random place, a random size and some noise.

# %%
# CORE: draw one picture of one shape.
COLORS = {"red": (0.9, 0.2, 0.2), "green": (0.2, 0.75, 0.35),
          "blue": (0.25, 0.4, 0.95), "yellow": (0.95, 0.85, 0.2)}
SHAPES = ["circle", "square", "triangle"]
yy, xx = np.mgrid[0:16, 0:16]

def draw(color, shape, noise=0.05):
    """One 3 x 16 x 16 image with values between 0 and 1."""
    r = rng.uniform(3.6, 5.2)
    cx, cy = rng.uniform(r, 15 - r, size=2)
    dx, dy = xx - cx, yy - cy
    if shape == "circle":
        inside = dx ** 2 + dy ** 2 <= r ** 2
    elif shape == "square":
        inside = np.maximum(abs(dx), abs(dy)) <= r * 0.88
    else:
        inside = (dy <= r * 0.8) & (abs(dx) <= (dy + r) * 0.6)
    img = np.full((3, 16, 16), 0.12)
    img[:, inside] = np.array(COLORS[color])[:, None]
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 1).astype(np.float32)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `r = ...`, `cx, cy = ...` | a random size and a random center |
# | `dx, dy` | the distance of every pixel from the center |
# | `inside = ...` | `True` for the pixels of the shape |
# | `np.full(..., 0.12)` | a dark picture, with the three color **channels** first |
# | `img[:, inside] = ...` | paint the shape |
# | `rng.normal(0, noise, ...)` | add a little noise, then keep values from 0 to 1 |

# %%
# CORE: one picture for each of the 12 combinations.
PAIRS = [(c, s) for c in COLORS for s in SHAPES]
gallery = [draw(c, s) for c, s in PAIRS]
print("combinations:", len(PAIRS), "   one image:", gallery[0].shape)

# %%
# PICTURE: the data.
draw_gallery(gallery, PAIRS)

# %% [markdown]
# ### Cut the picture into squares
#
# Cut the picture into squares of 4 × 4 pixels. Each square is a **patch**, and each patch is one token.
#
# **Predict.** How many patches does a 16 × 16 picture give? How many numbers does each patch hold?
#
# <details><summary>Answer</summary>
#
# 4 × 4 = 16 patches. Each holds 4 × 4 pixels × 3 channels = 48 numbers.
#
# </details>

# %%
# CORE: split each side into "which patch" and "where inside the patch".
def patchify(x, P):
    """(B, C, H, W) -> (B, number of patches, C * P * P)"""
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // P, P, W // P, P)
    x = x.permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H // P) * (W // P), C * P * P)

# %% [markdown]
# | Line | What it does | Shape for one 16 × 16 picture, P = 4 |
# |---|---|---|
# | `x.reshape(...)` | split height and width into two axes each | (1, 3, 4, 4, 4, 4) |
# | `x.permute(...)` | move the two "which patch" axes to the front | (1, 4, 4, 3, 4, 4) |
# | `return x.reshape(...)` | one row of numbers for each patch | (1, 16, 48) |

# %%
# CORE: the way back, for square pictures.
def unpatchify(t, P, C=3):
    """The inverse of patchify."""
    B, N, _ = t.shape
    n = int(math.sqrt(N))
    t = t.reshape(B, n, n, C, P, P).permute(0, 3, 1, 4, 2, 5)
    return t.reshape(B, C, n * P, n * P)

# %% [markdown]
# It does the same three steps in the opposite order.

# %%
# CORE: cut one picture, and put it back together.
img = torch.tensor(draw("red", "triangle"))[None]
tokens = patchify(img, 4)
print("image:", tuple(img.shape), " -> tokens:", tuple(tokens.shape))
print("back to the same image:", torch.equal(unpatchify(tokens, 4), img))

# %%
# PICTURE: the picture and its 16 tokens, row by row.
draw_tokens(img, tokens, "Right: each token is one square of the picture")

# %% [markdown]
# Token 1 is the top left square. Token 2 stands to its right.
#
# ### A run with a mistake
#
# We replace the three steps by one `reshape`. The numbers still fit: 3 × 16 × 16 = 16 × 48.
#
# **Predict.** Does Python report an error? What do the 16 tokens look like?

# %%
# CORE: the mistake. One reshape, and no reordering.
wrong = img.reshape(1, 16, 48)
print("same shape:", wrong.shape == tokens.shape,
      "   same content:", torch.equal(wrong, tokens))

# %%
# PICTURE: the wrong tokens.
draw_tokens(img, wrong, "Mistake: a token is 48 numbers in storage order")

# %% [markdown]
# No error appears. The shape is right and the content is wrong.
#
# A wrong token holds 48 numbers that are neighbors in storage. The first five hold only values of the red channel.
# No wrong token is a square of the picture.

# %%
# PICTURE: put both sets of tokens back together as squares.
draw_rebuilt(img, unpatchify(tokens, 4), unpatchify(wrong, 4))

# %% [markdown]
# The repair is `patchify`: bring the two "which patch" axes together first.
#
# ### The same step as a convolution
#
# Each patch is then multiplied by a matrix. In published code you often meet a **convolution** here.
# It slides a small window over the picture. With window size and step equal to the patch size, it does the same.

# %%
# CORE: copy the weights of a convolution into a linear layer, and compare.
d = 32
conv = nn.Conv2d(3, d, kernel_size=4, stride=4)
linear = nn.Linear(48, d)
with torch.no_grad():
    linear.weight.copy_(conv.weight.reshape(d, 48)); linear.bias.copy_(conv.bias)
a, b = conv(img).flatten(2).transpose(1, 2), linear(tokens)
print("identical:", torch.allclose(a, b, atol=1e-5))

# %% [markdown]
# `linear` turns each patch of 48 numbers into a vector of 32 numbers. The convolution gives the same vectors.
#
# **Keep:** cut the picture into squares. Each square is one token.

# %% [markdown]
# ## 2. A tiny vision transformer
#
# We now have a list of vectors. The model that reads it is the encoder from week 20.
# A **vision transformer** (ViT) is that encoder with a new first layer.
#
# First comes one block: attention, then a small network. Week 26 shows the same block in modern models.

# %%
# CORE: one transformer block.
class Block(nn.Module):
    def __init__(self, d, heads, causal=False):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, N, 3, self.heads, D // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.out(z.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `causal` | `True` hides later tokens. A picture uses `False`: no mask. |
# | `self.qkv(...)` | queries, keys and values for every token (week 17) |
# | `scaled_dot_product_attention` | every token collects from the others |
# | `x = x + ...` | add the result to what was there |
# | `x + self.mlp(...)` | a small network works on each token alone |

# %%
# CORE: patches, one extra token, positions, then the blocks.
class TinyViT(nn.Module):
    def __init__(self, d=48, layers=2, heads=4, P=4, size=16, positions=True):
        super().__init__()
        n = (size // P) ** 2
        self.P = P
        self.patch = nn.Linear(3 * P * P, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02) if positions else None
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        t = self.patch(patchify(x * 2 - 1, self.P))
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], dim=1)
        if self.pos is not None:
            t = t + self.pos
        t = self.norm(self.blocks(t))
        return t[:, 0], t[:, 1:]              # one summary, and one vector per patch

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.patch` | the matrix that turns 48 numbers into 48 new numbers |
# | `self.cls` | an extra learned token, which collects a **summary** of the picture |
# | `self.pos` | one learned position vector for each token (week 19) |
# | `x * 2 - 1` | move pixel values from 0..1 to -1..1 |
# | `torch.cat` | put the summary token in front of the 16 patches |
# | `t[:, 0], t[:, 1:]` | the summary, then the patches |

# %%
# CORE: try it on five random pictures.
vit = TinyViT()
summary, patches = vit(torch.rand(5, 3, 16, 16))
print("summary:", tuple(summary.shape), "  patches:", tuple(patches.shape),
      "  parameters:", sum(p.numel() for p in vit.parameters()))

# %% [markdown]
# Each picture gives 17 vectors of 48 numbers: one summary and 16 patches.
#
# ### Two tasks
#
# **What:** name the shape, whatever its color, place and size.
# **Where:** is the shape in the left half or the right half of the picture?

# %%
# CORE: a training set, a test set, and the answer to "where".
def make_set(n, pairs=PAIRS):
    which = rng.integers(0, len(pairs), n)
    x = torch.tensor(np.stack([draw(*pairs[i]) for i in which]))
    return x, [pairs[i] for i in which]

def side(x):
    """1 if the right half is brighter. The shapes are brighter than the background."""
    glow = x.sum(1).sum(1)                        # brightness of each of the 16 columns
    return (glow[:, 8:].sum(1) > glow[:, :8].sum(1)).long()

x_train, pairs_train = make_set(4000)
x_test, pairs_test = make_set(600)

# %% [markdown]
# `make_set` draws `n` pictures of random combinations. `side` adds up the brightness of each half.

# %%
# PICTURE: the task "where".
draw_where(x_test[:6], side(x_test[:6]))

# %% [markdown]
# ### Do positions matter?
#
# Attention has no order of its own. We shuffle the 16 patches of one picture.
#
# **Predict.** We give a ViT without position vectors both pictures. Does its summary change?

# %%
# CORE: the same patches in a random order.
order = torch.randperm(16, generator=torch.Generator().manual_seed(5))
shuffled = unpatchify(patchify(x_test[:1], 4)[:, order], 4)
for name, model in [("without positions", TinyViT(positions=False)),
                    ("with positions", vit)]:
    with torch.no_grad():
        gap = (model(x_test[:1])[0] - model(shuffled)[0]).abs().max().item()
    print(f"{name:<18} largest change in the summary: {gap:.6f}")

# %%
# PICTURE: the two inputs.
draw_shuffle(x_test[:1], shuffled)

# %% [markdown]
# Without positions, the summary does not change (only rounding could move it). The model sees a bag of patches.
# With positions, the summary changes. Both models are untrained here, and that does not matter for this test.
#
# ### Training
#
# One function trains a fresh ViT with a **head** on top.
# A head is one last layer that turns the summary into a score for each answer.

# %%
# CORE: train a ViT on one task, then measure it on the test pictures.
what_train = torch.tensor([SHAPES.index(s) for _, s in pairs_train])
what_test = torch.tensor([SHAPES.index(s) for _, s in pairs_test])

def train_classifier(y_train, y_test, positions=True, steps=220, seed=0):
    torch.manual_seed(seed)
    enc = TinyViT(positions=positions); head = nn.Linear(48, int(y_train.max()) + 1)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=2e-3)
    losses = []
    for step in range(steps):
        i = torch.randint(0, len(x_train), (64,))
        loss = F.cross_entropy(head(enc(x_train[i])[0]), y_train[i])
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    with torch.no_grad():
        acc = (head(enc(x_test)[0]).argmax(1) == y_test).float().mean().item()
    return losses, acc

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `what_train`, `what_test` | the shape of each picture, as 0, 1 or 2 |
# | `head` | 48 numbers in, one score for each answer out |
# | `i = torch.randint(...)` | a random batch of 64 pictures |
# | `loss = ...` | small when the right answer gets a high score |
# | `acc` | the share of the 600 test pictures that are right |

# %%
# CORE: three training runs. This takes a few seconds.
loss_what, acc_what = train_classifier(what_train, what_test)
loss_pos, acc_pos = train_classifier(side(x_train), side(x_test), steps=120)
loss_no, acc_no = train_classifier(side(x_train), side(x_test),
                                   positions=False, steps=120)
print(f"what (3 shapes):                 {acc_what:.3f}   chance 0.333")
print(f"where (2 sides), with positions: {acc_pos:.3f}   chance 0.500")
print(f"where, without positions:        {acc_no:.3f}   chance 0.500")

# %%
# PICTURE: the three loss curves.
draw_losses(loss_what, loss_pos, loss_no)

# %% [markdown]
# Without positions, the question "where" is impossible, however long the model trains.
# The accuracy stays at guessing.
#
# "What" can still work without position, because single patches show edges and corners.
# Its loss is still falling when we stop.
#
# **Keep:** a vision transformer is the encoder you know. Only the first layer is new.

# %% [markdown]
# ## 3. Pictures and words in one space
#
# A label list is short. The web has millions of pictures with text beside them.
# So we learn from **captions**, such as "a red circle".
#
# One encoder turns a picture into a vector. A second encoder turns a caption into a vector.
# A matching pair should get a high cosine similarity. This is the loss of week 37, with two kinds of things.
#
# We **hold out** two combinations: "green triangle" and "blue circle".
# Their pictures and captions never appear in training. Each color and each shape does.

# %%
# CORE: words become numbers.
VOCAB = ["<pad>", "<end>", "a"] + list(COLORS) + SHAPES
ID = {w: i for i, w in enumerate(VOCAB)}
HELD_OUT = [("green", "triangle"), ("blue", "circle")]
SEEN = [p for p in PAIRS if p not in HELD_OUT]

def encode_text(texts, length=4):
    rows = [[ID[w] for w in t.split()] for t in texts]
    return torch.tensor([r + [0] * (length - len(r)) for r in rows])

print(VOCAB)
print(encode_text(["a red circle", "a square"]))

# %% [markdown]
# Each row is one caption. Short captions are filled with 0, the number of `<pad>`.

# %%
# CORE: the text encoder. It averages the word vectors.
class TextEncoder(nn.Module):
    """Word vectors, averaged over the caption, then a small network."""
    def __init__(self, d=48, out=32):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out))

    def forward(self, ids):
        mask = (ids > 0).float()[..., None]
        return self.net((self.emb(ids) * mask).sum(1) / mask.sum(1))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.emb` | one learned vector for each word (week 14) |
# | `mask` | 1 for a real word, 0 for padding |
# | `.sum(1) / mask.sum(1)` | the average over the real words |
# | `self.net` | a small network that gives 32 numbers |

# %%
# CORE: two encoders that end in the same space.
class TinyCLIP(nn.Module):
    def __init__(self, out=32):
        super().__init__()
        self.vision, self.to_shared = TinyViT(), nn.Linear(48, out)
        self.text = TextEncoder(out=out)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.1)))  # 1/temperature

    def image(self, x):
        return F.normalize(self.to_shared(self.vision(x)[0]), dim=-1)

    def caption(self, texts):
        return F.normalize(self.text(encode_text(texts)), dim=-1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.vision`, `self.to_shared` | picture, then summary, then 32 numbers |
# | `self.text` | caption, then 32 numbers |
# | `self.log_scale` | a learned number that sharpens the scores |
# | `F.normalize` | length 1, so a dot product is a cosine similarity |

# %% [markdown]
# ### The loss
#
# Take 10 pictures and their 10 captions, and compare every picture with every caption.
# Each row of this 10 × 10 table is a choice: which caption fits this picture?
# Each column is a choice too: which picture fits this caption?

# %%
# CORE: the right answer is on the diagonal, for rows and for columns.
def clip_loss(u, v, scale):
    S = scale * u @ v.T                       # (n, n): pictures are rows
    target = torch.arange(len(S))
    return (F.cross_entropy(S, target) + F.cross_entropy(S.T, target)) / 2

same = F.normalize(torch.ones(10, 32), dim=-1)
print(f"loss when all 10 pairs look alike: {clip_loss(same, same, 10.0):.3f}",
      f"   ln(10) = {math.log(10):.3f}")

# %% [markdown]
# A model that knows nothing gives every caption the same score. Then the loss is ln(10).
#
# One trap: a batch must not hold the same caption twice. The loss would call the second copy wrong.
# So every batch holds each of the 10 seen combinations exactly once, with a fresh picture.

# %%
# CORE: 400 pictures for each seen combination.
bank = {p: torch.tensor(np.stack([draw(*p) for _ in range(400)])) for p in SEEN}
captions = [f"a {c} {s}" for c, s in SEEN]
print(len(bank), "combinations,", len(bank[SEEN[0]]), "pictures each")

# %%
# PICTURE: one pair of each kind. Green triangle and blue circle are missing.
draw_pairs(bank, SEEN)

# %%
# CORE: a new model, and its similarities before training.
torch.manual_seed(1)
clip = TinyCLIP()
opt = torch.optim.AdamW(clip.parameters(), lr=2e-3)

@torch.no_grad()
def similarity(model):
    x = torch.stack([bank[p][0] for p in SEEN])
    return model.image(x) @ model.caption(captions).T

GROUPS = 4                              # 4 batches of 10 pairs in each step
before, history = similarity(clip), []

# %% [markdown]
# `similarity` compares one picture of each seen combination with all 10 captions. It gives a 10 × 10 table.
# Four batches in each step give a steadier gradient.

# %%
# CORE: train.
for step in range(320):
    pick = torch.randint(0, 400, (GROUPS, len(SEEN)))
    x = torch.stack([bank[p][pick[g, j]]
                     for g in range(GROUPS) for j, p in enumerate(SEEN)])
    u = clip.image(x).reshape(GROUPS, len(SEEN), -1)
    v, scale = clip.caption(captions), clip.log_scale.exp().clamp(max=50)
    loss = sum(clip_loss(u[g], v, scale) for g in range(GROUPS)) / GROUPS
    opt.zero_grad(); loss.backward(); opt.step(); history.append(loss.item())
after = similarity(clip)
print(f"loss: first step {history[0]:.2f}, last 20 steps {np.mean(history[-20:]):.3f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `pick = ...` | a random picture number for each of 4 × 10 places |
# | `x = torch.stack(...)` | the 40 pictures |
# | `u`, `v` | picture vectors in 4 groups, and the 10 caption vectors |
# | `loss = ...` | the average of the 4 losses |

# %%
# PICTURE: the loss, and the table before and after.
draw_similarity(history, before, after, captions)

# %% [markdown]
# A diagonal has appeared. Blue cells beside the diagonal gather in small squares.
# There, the captions share the color of the picture.
# Colors are learned quickly. Shapes are harder, and they are still improving when we stop.
#
# **Keep:** each picture is pulled to its own caption and pushed away from the others.
#
# ### Search in both directions
#
# We draw new pictures, one for each seen combination.
# Is the own caption the nearest one? Is the own picture the nearest one?

# %%
# CORE: picture to caption, and caption to picture.
@torch.no_grad()
def retrieval(model, trials=40):
    i2t = t2i = 0
    target = torch.arange(len(SEEN))
    for _ in range(trials):
        x = torch.tensor(np.stack([draw(*p) for p in SEEN]))
        S = model.image(x) @ model.caption(captions).T
        i2t += (S.argmax(1) == target).float().mean().item()
        t2i += (S.argmax(0) == target).float().mean().item()
    return i2t / trials, t2i / trials

i2t, t2i = retrieval(clip)
print(f"image -> caption: {i2t:.3f}    caption -> image: {t2i:.3f}    (chance: 0.100)")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `for _ in range(trials)` | 40 rounds, each with new pictures |
# | `S = ...` | the 10 × 10 table of similarities |
# | `S.argmax(1)` | the best caption in each row |
# | `S.argmax(0)` | the best picture in each column |
# | `return` | the share of right answers, in both directions |
#
# ### Sort pictures with sentences
#
# We never trained a classifier. We write each class as a sentence and take the most similar one.
# This is called **zero-shot** classification.

# %%
# CORE: the nearest sentence is the answer.
@torch.no_grad()
def zero_shot(model, x, prompts):
    return (model.image(x) @ model.caption(prompts).T).argmax(1)

pred = zero_shot(clip, x_test[:4], [f"a {c}" for c in COLORS])
print("answers:", [list(COLORS)[i] for i in pred])
print("truth:  ", [c for c, _ in pairs_test[:4]])

# %% [markdown]
# **Predict.** "a red" or "a circle" never stood alone in training. Will such sentences work?
# What about "a blue circle", which was held out?

# %%
# CORE: single words. A color alone, then a shape alone.
results = {}
pred = zero_shot(clip, x_test, [f"a {c}" for c in COLORS])
results["color, from 'a red' ..."] = np.mean(
    [list(COLORS)[i] == c for i, (c, _) in zip(pred, pairs_test)])
pred = zero_shot(clip, x_test, [f"a {s}" for s in SHAPES])
results["shape, from 'a circle' ..."] = np.mean(
    [SHAPES[i] == s for i, (_, s) in zip(pred, pairs_test)])

# %% [markdown]
# Each line counts the share of the 600 test pictures that get the right word.

# %%
# CORE: the held-out combinations, with all 12 captions to choose from.
everything = [f"a {c} {s}" for c, s in PAIRS]
answers = {}
for p in HELD_OUT:
    x = torch.tensor(np.stack([draw(*p) for _ in range(200)]))
    pred = zero_shot(clip, x, everything)
    results[f"never seen: {p[0]} {p[1]}"] = np.mean([PAIRS[i] == p for i in pred])
    answers[p] = [everything[i] for i in pred]
for name, v in results.items():
    print(f"{name:<32} {v:.2f}")

# %%
# PICTURE: the four results.
draw_zero_shot(results)

# %%
# CORE: what does the model say when it sees a blue circle?
blue = answers[("blue", "circle")]
counts = {name: blue.count(name) for name in sorted(set(blue))}
print(counts)

# %%
# PICTURE: the answers for 200 blue circles.
draw_answers(counts, "What the model calls a blue circle")

# %% [markdown]
# A blue circle is called a blue square or a blue triangle. The color is right and the shape is wrong.
#
# The four numbers are very different from each other. Colors alone work. Shapes alone work less well.
# The green triangle works, although it was held out. The blue circle fails completely.
#
# A model can be perfect on what it has seen and still fail to combine known parts.
# Large models do better, and this stays a known weakness of contrastive models.
#
# **Keep:** to change the classes, change the sentences.

# %% [markdown]
# ## 4. A language model that sees
#
# Our contrastive model can compare, but it cannot write a sentence. A language model can.
#
# First we need one. Ours is a tiny decoder that has only read captions. It has never seen a picture.

# %%
# CORE: a tiny language model.
class TinyLM(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, max_len=24):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        self.blocks = nn.Sequential(*[Block(d, heads, causal=True)
                                      for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB))

    def forward(self, vectors):        # takes VECTORS, so anything can be in front
        x = self.blocks(vectors + self.pos[:, :vectors.shape[1]])
        return self.head(self.norm(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.emb` | one vector of 64 numbers for each word |
# | `causal=True` | a word sees only the words before it |
# | `self.head` | one score for each word of the vocabulary |
# | `forward(vectors)` | the input is a sequence of vectors, not of words |
#
# The last line is the door for the picture. Anything that is a vector of 64 numbers can go in.

# %%
# CORE: the captions as numbers, and a fresh model.
PREFIX = 17                             # room for the picture: 1 summary and 16 patches
text_ids = torch.tensor([[ID[w] for w in f"a {c} {s} <end>".split()]
                         for c, s in PAIRS])
torch.manual_seed(2)
lm = TinyLM()
opt = torch.optim.AdamW(lm.parameters(), lr=2e-3)
print(tuple(text_ids.shape), "  first caption:", [VOCAB[i] for i in text_ids[0]])

# %% [markdown]
# `text_ids` holds the 12 captions, with 4 word numbers each.

# %%
# CORE: train it on captions, with meaningless vectors in front.
for step in range(160):
    ids = text_ids[torch.randint(0, len(PAIRS), (64,))]
    blank = torch.randn(64, PREFIX, 64) * 0.5
    logits = lm(torch.cat([blank, lm.emb(ids[:, :-1])], 1))[:, PREFIX - 1:]
    loss = F.cross_entropy(logits.reshape(-1, len(VOCAB)), ids.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `ids = ...` | a batch of 64 captions |
# | `blank` | random vectors where the picture will stand later |
# | `torch.cat` | blank vectors, then the words |
# | `[:, PREFIX - 1:]` | keep the 4 predictions for the caption |

# %%
# CORE: how low can the loss go without a picture?
print(f"text-only loss: {loss.item():.2f}")
print("best possible without seeing an image: (ln 4 + ln 3) / 4 =",
      f"{(math.log(4) + math.log(3)) / 4:.2f}")

# %% [markdown]
# The model knows the grammar: "a", then a color, then a shape, then the end.
# It cannot know which color and which shape. That doubt is the whole loss.
#
# ### The projector
#
# The vision encoder of our contrastive model stays **frozen**: its weights do not change.
# It gives 17 vectors of 48 numbers. The language model wants vectors of 64 numbers.
# A **projector** is a small network that turns each vector of 48 into a vector of 64.

# %%
# PICTURE: the path of a picture.
draw_join()

# %% [markdown]
# **Predict.** The sequence holds 17 picture vectors and the words "a red circle". How long is it?

# %%
# CORE: what the frozen encoder sees, computed once.
@torch.no_grad()
def look(x):
    summary, patches = clip.vision(x)
    return torch.cat([summary[:, None], patches], dim=1)      # (B, 17, 48)

row = {p: i for i, p in enumerate(PAIRS)}
seen_train, seen_test = look(x_train), look(x_test)
ids_train, ids_test = (text_ids[[row[p] for p in pairs]]
                       for pairs in (pairs_train, pairs_test))
print("picture vectors of the training set:", tuple(seen_train.shape))

# %% [markdown]
# `row` finds the caption of each picture. `ids_train` holds those captions as word numbers.

# %%
# CORE: project the picture vectors and put them in front of the words.
projector = nn.Sequential(nn.Linear(48, 128), nn.GELU(), nn.Linear(128, 64))

def caption_logits(features, ids):
    seq = torch.cat([projector(features), lm.emb(ids[:, :-1])], dim=1)
    return lm(seq)[:, PREFIX - 1:]                 # predictions for the caption only

with torch.no_grad():
    one = projector(seen_train[:1])
    print("projected:", tuple(one.shape),
          "  words:", tuple(lm.emb(ids_train[:1, :-1]).shape),
          "  predictions:", tuple(caption_logits(seen_train[:1], ids_train[:1]).shape))

# %% [markdown]
# | Line | What it does | Shape |
# |---|---|---|
# | `projector(features)` | 17 picture vectors, now of size 64 | (1, 17, 64) |
# | `lm.emb(ids[:, :-1])` | the words "a red circle" | (1, 3, 64) |
# | `torch.cat(..., dim=1)` | one sequence of 20 vectors | (1, 20, 64) |
# | `[:, PREFIX - 1:]` | 4 predictions, one for each caption word and the end | (1, 4, 10) |
#
# ### Two stages of training
#
# 1. Only the projector learns. The language model is frozen too.
# 2. The language model learns as well, at a lower learning rate.

# %%
# CORE: one training stage.
def train_stage(params, steps, lr):
    opt = torch.optim.AdamW(params, lr=lr)
    for step in range(steps):
        i = torch.randint(0, len(ids_train), (64,))
        logits = caption_logits(seen_train[i], ids_train[i])
        loss = F.cross_entropy(logits.reshape(-1, len(VOCAB)), ids_train[i].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); vl_loss.append(loss.item())

# %% [markdown]
# `train_stage` updates only the weights in `params`, and it records each loss in `vl_loss`.

# %%
# CORE: a measure of the two words that matter.
@torch.no_grad()
def word_accuracy():
    right = caption_logits(seen_test, ids_test).argmax(-1) == ids_test
    color, shape = right[:, 1].float().mean(), right[:, 2].float().mean()
    return f"color {color:.2f}, shape {shape:.2f}"

# %% [markdown]
# It checks word 2 (the color) and word 3 (the shape) on the test pictures.

# %%
# CORE: the two stages.
vl_loss = []
lm.requires_grad_(False)
print("before training:               ", word_accuracy())
train_stage(projector.parameters(), 150, 3e-3)
print("stage 1, projector only:       ", word_accuracy())
lm.requires_grad_(True)
train_stage([{"params": projector.parameters()},
             {"params": lm.parameters(), "lr": 1e-3}], 180, 2e-3)
print("stage 2, language model as well:", word_accuracy())

# %%
# PICTURE: the loss in both stages.
draw_stages(vl_loss)

# %% [markdown]
# Stage 1 gets the color across, and the shape stays stuck. Is the shape missing from the picture vectors?
#
# A **probe** can tell: train only one linear layer to read the shape from the frozen summary vector.

# %%
# CORE: can a linear layer read the shape from the summary vector?
probe = nn.Linear(48, 3)
opt = torch.optim.AdamW(probe.parameters(), lr=1e-2)
for step in range(300):
    i = torch.randint(0, len(what_train), (256,))
    loss = F.cross_entropy(probe(seen_train[i, 0]), what_train[i])
    opt.zero_grad(); loss.backward(); opt.step()
acc = (probe(seen_test[:, 0]).argmax(1) == what_test).float().mean()
print(f"shape read by a linear probe: {acc:.2f}")

# %% [markdown]
# The information was there, and the frozen language model did not use it.
# A likely reason: in text-only training, the vectors in front had no meaning. So it learned to ignore them.
#
# This is why real systems often add the second stage. When a combined system fails, probe the parts.
#
# ### Writing captions
#
# The model writes one word at a time and takes the most likely one (greedy decoding, week 22).
# The only new thing is what stands in front of the first word.

# %%
# CORE: write a caption for each picture.
@torch.no_grad()
def describe(x):
    seq, words = projector(look(x)), [[] for _ in x]
    for _ in range(4):
        nxt = lm(seq)[:, -1].argmax(-1)
        for w, i in zip(words, nxt):
            w.append(VOCAB[int(i)])
        seq = torch.cat([seq, lm.emb(nxt)[:, None]], dim=1)
    return [" ".join(w).split(" <end>")[0] for w in words]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `seq = projector(look(x))` | start with the 17 picture vectors |
# | `nxt = ...argmax` | the most likely next word |
# | `w.append(...)` | write it down |
# | `seq = torch.cat(...)` | put its vector at the end, and repeat |

# %%
# CORE: how many captions are exactly right?
written = describe(x_test)
truth = [f"a {c} {s}" for c, s in pairs_test]
exact = np.mean([a == b for a, b in zip(written, truth)])
print(f"exact captions on new images: {exact:.3f}   (chance: {1 / 12:.3f})")

# %%
# PICTURE: eight new pictures and what the model writes.
draw_captions(x_test[:8], written[:8], truth[:8])

# %% [markdown]
# A model that had only read captions now describes pictures.
#
# **Predict.** We give it pictures of pure noise. What does it write?

# %%
# CORE: captions for pure noise.
noise = torch.rand(6, 3, 16, 16)
noise_captions = describe(noise)
print(noise_captions)

# %%
# PICTURE: the noise and the captions.
draw_noise(noise, noise_captions)

# %% [markdown]
# It writes a normal caption, with no sign of doubt. It was only trained to write captions.
# Large systems do the same: they can describe an object that is not in the picture.
#
# There is also a second route: **cross-attention**. Here the words look at the picture vectors in new layers.
# The sequence then stays as long as the text.
#
# **Keep:** a projector turns picture vectors into tokens. The language model stays as it is.

# %% [markdown]
# ## 5. The price of a picture
#
# Every picture now takes many tokens of the prompt. A side of 448 pixels with patches of 14 pixels gives 32 patches on each side.
#
# **Predict.** The side doubles to 896 pixels. How many tokens does the picture take?

# %%
# CORE: count the tokens of a square picture.
def picture_tokens(side, patch=14, merge=1):
    n = math.ceil(side / (patch * merge))
    return n * n

sizes = [("448 pixels", picture_tokens(448)),
         ("896 pixels", picture_tokens(896)),
         ("448 pixels, merged 2 x 2", picture_tokens(448, merge=2))]
for name, n in sizes:
    times = ((n + 300) / 300) ** 2
    print(f"{name:<26}{n:>6,} tokens    pairs: {times:6.1f} x text alone")

# %%
# PICTURE: the prompt with 300 text tokens.
draw_budget(sizes)

# %% [markdown]
# `merge=2` joins each block of 2 × 2 patches into one token.
# The last column compares the attention pairs with a prompt of 300 text tokens alone.
#
# Many systems shrink large pictures without saying so. Then small print is lost.
#
# **Keep:** twice the side, four times the tokens.

# %% [markdown]
# ## 6. Sound
#
# The same question for sound. We make one second of sound with three notes, one after another.
# It is 16,000 numbers.

# %%
# CORE: three notes, and a little noise.
rate = 16000
t = np.arange(rate) / rate
notes = np.select([t < 0.33, t < 0.66], [440.0, 660.0], 880.0)
wave = 0.5 * np.sin(2 * np.pi * np.cumsum(notes) / rate) + rng.normal(0, 0.02, rate)

# %% [markdown]
# `notes` holds the pitch at each moment: 440, then 660, then 880 hertz. `wave` is the sound itself.

# %%
# PICTURE: the sound, and one short window of it.
draw_wave(wave, rate)

# %% [markdown]
# Cut the sound into windows of 25 ms, one every 10 ms. For each window, measure the energy at each pitch.
# A **Fourier transform** does this, and NumPy computes it.

# %%
# CORE: windows of the sound become columns of numbers.
win, hop = int(0.025 * rate), int(0.010 * rate)
frames = np.stack([wave[s:s + win] * np.hanning(win)
                   for s in range(0, rate - win + 1, hop)])
power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
spec = np.log10(power + 1e-6)[:, :60]             # keep pitches up to 2400 Hz
print("samples:", wave.shape, " frames:", frames.shape,
      " spectrogram:", spec.shape, "= (tokens, numbers per token)")

# %%
# PICTURE: the spectrogram.
draw_spectrogram(spec)

# %% [markdown]
# 16,000 numbers became 98 vectors of 60 numbers. This picture of a sound is a **spectrogram**.
# The three steps are the three notes.
#
# For **discrete** tokens we replace each vector by the number of its nearest entry in a list.
# The list is a **codebook**. A real audio **codec** learns it together with an encoder and a decoder.
#
# We use a few rounds of **k-means**. Give each frame to its nearest entry. Then move each entry to the average of its frames.

# %%
# CORE: find a codebook with k entries.
def kmeans(X, k, rounds=15):
    book = X[np.linspace(0, len(X) - 1, k).astype(int)].copy()
    for _ in range(rounds):
        ids = ((X[:, None] - book[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (ids == j).any():
                book[j] = X[ids == j].mean(0)
    return book, ((X[:, None] - book[None]) ** 2).sum(-1).argmin(1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `book = ...` | start with k frames, spread over the second |
# | `ids = ...` | the nearest entry for every frame |
# | `book[j] = ...` | move the entry to the average of its frames |
# | `return` | the codebook and the number of each frame |
#
# **Predict.** With 4 entries, what does the row of 98 numbers look like?

# %%
# CORE: codebooks with 2, 4 and 16 entries.
coded = {}
for k in (2, 4, 16):
    book, ids = kmeans(spec, k)
    coded[k] = (book, ids)
    error = ((spec - book[ids]) ** 2).mean()
    print(f"codebook of {k:2d}: average squared error {error:.3f}")
    if k == 4:
        print("   token ids:", "".join(map(str, ids)))

# %%
# PICTURE: the 98 numbers for 4 entries.
draw_ids(coded[4][1])

# %% [markdown]
# Long runs of one number, and a change at each new note.
# Entry 1 appears only in the few frames at the two changes, where two notes mix.
# The sound has become a text over a small alphabet. A language model could learn to continue it.

# %%
# PICTURE: the sound rebuilt from the codebook.
draw_codebook(spec, coded)

# %% [markdown]
# With 2 entries, the second and third notes look the same. A larger codebook describes the frames more exactly.
# Codecs get the same effect with a second codebook for the error that the first one leaves.
#
# **Keep:** cut the sound into short frames. Each frame is a vector, or the number of an entry in a list.

# %% [markdown]
# ## 7. Pictures out of noise
#
# Until now pictures went in. Now one comes out.
# A **diffusion** model starts with noise and removes a little of it, many times.
#
# In our version each "picture" is a point with two numbers. All real pictures lie on a spiral.

# %%
# CORE: the training data.
def spiral(n):
    a = torch.sqrt(torch.rand(n)) * 3 * math.pi
    points = torch.stack([a * torch.cos(a), a * torch.sin(a)], 1) / 6
    return points + 0.03 * torch.randn(n, 2)

# %% [markdown]
# `a` is how far along the spiral a point sits. The last line adds a little spread.
#
# ### Adding noise
#
# For training we mix a clean point $x_0$ with random noise $\epsilon$. The level $t$ says how much.
# The number $\bar\alpha_t$ is the share of signal that is left.
#
# $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$$

# %%
# CORE: the share of signal at each of the 50 noise levels.
T = 50
abar = torch.cos(torch.linspace(0.02, 0.985, T + 1) * math.pi / 2) ** 2
print("share of signal at levels 0, 10, 25, 40, 50:",
      [round(abar[i].item(), 3) for i in (0, 10, 25, 40, 50)])

# %%
# CORE: the same clean points at five noise levels.
g = torch.Generator().manual_seed(9)
x0 = spiral(600)
eps = torch.randn(600, 2, generator=g)
levels = (0, 10, 25, 40, 50)
noisy = [abar[k].sqrt() * x0 + (1 - abar[k]).sqrt() * eps for k in levels]

# %%
# PICTURE: from the spiral to noise.
draw_forward(x0, noisy, levels, [abar[k].item() for k in levels])

# %% [markdown]
# Level 0 is the clean data. Level 50 is almost pure noise.
#
# ### The network
#
# The network gets a noisy point and the level. It must predict the noise that was mixed in.
#
# $$\text{loss} = \lVert \epsilon - \epsilon_\theta(x_t, t)\rVert^2$$
#
# Here $\epsilon_\theta(x_t, t)$ is the noise that the network predicts.

# %%
# CORE: a small network that predicts the noise.
class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.freq = torch.tensor([1.0, 2.0, 4.0, 8.0])
        self.net = nn.Sequential(nn.Linear(22, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, x, level):
        a = (level.float() / T)[:, None] * self.freq * math.pi / 2
        w = (x[:, :, None] * torch.tensor([2.0, 4.0, 8.0])).flatten(1)
        return self.net(torch.cat([x, torch.sin(w), torch.cos(w),
                                   torch.sin(a), torch.cos(a)], 1))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.net` | 22 numbers in, 2 numbers of predicted noise out |
# | `a = ...` | the level as angles |
# | `w = ...` | the position as angles |
# | `torch.cat` | point, sines and cosines: 2 + 6 + 6 + 4 + 4 = 22 |
#
# Sines and cosines help a small network to see fine differences (week 19).

# %%
# CORE: a fresh network and its optimizer.
torch.manual_seed(3)
den = Denoiser()
steps = 1200
opt = torch.optim.AdamW(den.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
print("parameters:", sum(p.numel() for p in den.parameters()))

# %% [markdown]
# `sched` lowers the learning rate slowly to zero.

# %%
# CORE: train it. Each step mixes fresh noise into fresh points.
for step in range(steps):
    x0, level = spiral(384), torch.randint(1, T + 1, (384,))
    eps, ab = torch.randn(384, 2), abar[level][:, None]
    loss = ((den(ab.sqrt() * x0 + (1 - ab).sqrt() * eps, level) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step in (0, 300, steps - 1):
        print(f"step {step:4d}   loss {loss.item():.3f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `x0, level = ...` | 384 clean points, each with a random level |
# | `eps, ab = ...` | random noise, and the share of signal at that level |
# | `ab.sqrt() * x0 + ...` | the noisy points, by the formula above |
# | `loss = ...` | the squared gap between predicted and true noise |
#
# The loss does not go to zero, and it should not.
# At a high level, many clean points could have given the same noisy one. So the noise cannot be known exactly.
#
# ### Sampling
#
# Start from pure noise at level 50. At each level, predict the noise and work out the clean point it implies.
# Then mix that point with noise again, at the next lower level.

# %%
# CORE: from noise to points. `levels` says which noise levels we visit.
@torch.no_grad()
def sample(n, levels=range(T, -1, -1), start=None):
    x = torch.randn(n, 2) if start is None else start
    path = [x]
    for k, lower in zip(levels[:-1], levels[1:]):
        eps = den(x, torch.full((n,), k))
        clean = (x - (1 - abar[k]).sqrt() * eps) / abar[k].sqrt()
        clean = clean.clamp(-2.2, 2.2)
        eps = (x - abar[k].sqrt() * clean) / (1 - abar[k]).sqrt()
        x = abar[lower].sqrt() * clean + (1 - abar[lower]).sqrt() * eps
        path.append(x)
    return path

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `zip(levels[:-1], levels[1:])` | pairs such as (50, 49), then (49, 48) |
# | `eps = den(...)` | the predicted noise |
# | `clean = ...` | the formula above, solved for the clean point |
# | `clamp(-2.2, 2.2)` | keep the guess in a sensible range |
# | `eps = ...` | the noise that fits this clean point |
# | `x = ...` | mix again, with less noise |

# %%
# CORE: 600 samples, and 600 real points to compare.
path, real = sample(600), spiral(600)
dense = spiral(4000)

def gap(points):
    return torch.cdist(points, dense).min(1).values.median().item()

print(f"median distance to the spiral: noise {gap(path[0]):.3f}",
      f"  samples {gap(path[-1]):.3f}   real points {gap(real):.3f}")

# %% [markdown]
# `gap` measures how far a typical point is from the spiral. It takes the median: the middle one of all the distances.

# %%
# PICTURE: noise turns into a spiral.
draw_path(path, real)

# %% [markdown]
# ### A run with a mistake
#
# Fifty steps take time. We try to jump from level 50 to level 0 in one step.
#
# **Predict.** Where do the 600 points land?

# %%
# CORE: the mistake. One step only, from the same noise.
one_step = sample(600, levels=[T, 0], start=path[0])[-1]
print(f"one step, our network: median distance {gap(one_step):.3f}")

# %% [markdown]
# The points are far from the spiral, and many sit on the edge of the allowed range. Is our small network to blame?
# Let us try the **best possible** guess. It is the average of all training points, weighted by how well each explains the noisy point.

# %%
# CORE: the best possible guess of the clean point, at level 50.
distance2 = torch.cdist(path[0], abar[T].sqrt() * dense) ** 2
weights = torch.softmax(-distance2 / (2 * (1 - abar[T])), dim=1)
best = weights @ dense
average = dense.mean(0)
print(f"average of the training points: ({average[0]:.2f}, {average[1]:.2f})")
print(f"one step, best guess, center:   ({best.mean(0)[0]:.2f}, {best.mean(0)[1]:.2f})")
print(f"spread of the points: best guess {best.std(0).mean():.3f},",
      f"real points {real.std(0).mean():.3f}")

# %%
# PICTURE: one step, two guesses.
draw_runs(real, [("our network, 1 step", one_step, RED),
                 ("best possible, 1 step", best, RED),
                 ("our network, 50 steps", path[-1], GREEN)])

# %% [markdown]
# From pure noise, nothing says where on the spiral a point should go.
# So the best guess is the average of all points, and all 600 samples land in one spot.
# For pictures, that average is a blur.
#
# Our network does worse than that. At level 50, an error in the noise becomes about 40 times larger in the point.
#
# **The repair:** take many small steps. Each new step looks again at a clearer point.

# %%
# CORE: the same start noise, with more and more steps.
runs = {}
for n in (1, 2, 5, 10, 50):
    levels = [round(T * (n - i) / n) for i in range(n + 1)]
    runs[n] = sample(600, levels=levels, start=path[0])[-1]
    print(f"{n:2d} steps: median distance {gap(runs[n]):.3f}")

# %%
# PICTURE: 2, 5 and 10 steps.
draw_runs(real, [(f"{n} steps", runs[n], GREEN if n == 10 else BLUE)
                 for n in (2, 5, 10)])

# %% [markdown]
# Ten steps are already enough for this small spiral. Real image models also use tricks to need fewer steps.
#
# The same program makes images. Pictures take the place of points, and a large network takes the place of ours.
# A caption is an extra input.
#
# **Keep:** start with noise. Take a little of it away, many times.

# %% [markdown]
# ## On your own machine
#
# With a downloaded vision-language model the steps are those of section 4, wrapped in a library.
# Names differ between libraries. This is the general pattern.
#
# ```python
# # Not executed here. `load_vlm` stands for your library's loading function.
# model, processor = load_vlm("a-small-open-vision-language-model")
# inputs = processor(images=[photo], text="What is written on the sign?")
# # The processor resizes the photo, cuts it into patches and adds picture tokens.
# print(inputs["input_ids"].shape)          # count the tokens before you pay for them
# output = model.generate(**inputs, max_new_tokens=50)
# print(processor.decode(output[0]))
# ```
#
# Try one photo at two sizes with a question about small print. Compare the answers and the number of tokens.
#
# ## Recap
#
# - Patches turn a picture into a sequence, and a plain encoder does the rest.
# - Contrastive training puts two encoders into one space, so that sentences can be the classes.
# - A projector connects a frozen vision encoder to a language model. More training lets the model use it.
# - A picture costs many tokens. Twice the side means four times the tokens.
# - Sound becomes frames, or numbers of codebook entries.
# - Diffusion learns to predict noise, and generates by removing it step by step.
#
# Next: open the practice notebook and write each of these pieces yourself.
