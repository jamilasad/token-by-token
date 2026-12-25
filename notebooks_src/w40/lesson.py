# %% [markdown]
# # Week 40 · Multimodal models
#
# This notebook builds small versions of the main multimodal designs and trains them on pictures that it draws itself.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Patches: cutting an image into tokens, and putting it back together
# 2. A tiny vision transformer that names shapes
# 3. A tiny contrastive image-text model, with retrieval and zero-shot classification
# 4. A projector that connects the vision encoder to a tiny language model, which then writes captions
# 5. Sound as spectrogram frames and as codebook entries
# 6. A diffusion model for points in two dimensions
#
# Real models have millions or billions of parameters and see hundreds of millions of images. Ours have a few tens of thousands and see simple shapes. The steps are the same.

# %%
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. A data set we can draw
#
# Images of 16 by 16 pixels with one shape: a circle, a square or a triangle, in one of four colors, at a random place and size, with some noise. PyTorch stores images with the channels first, so a batch has shape `(batch, 3, 16, 16)`.

# %%
COLORS = {"red": (0.9, 0.2, 0.2), "green": (0.2, 0.75, 0.35), "blue": (0.25, 0.4, 0.95), "yellow": (0.95, 0.85, 0.2)}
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

PAIRS = [(c, s) for c in COLORS for s in SHAPES]                      # the 12 combinations
fig, axes = plt.subplots(2, 6, figsize=(9, 3.2))
for ax, (c, s) in zip(axes.flat, PAIRS):
    ax.imshow(draw(c, s).transpose(1, 2, 0)); ax.set_title(f"{c} {s}", fontsize=8); ax.axis("off")
plt.show()

# %% [markdown]
# ## 2. Patches
#
# With a patch size of 4 the image gives $16/4 \cdot 16/4 = 16$ patches of $4 \cdot 4 \cdot 3 = 48$ numbers each. No loop is needed: split each side into "which patch" and "where inside the patch", then reorder the axes.

# %%
def patchify(x, P):
    """(B, C, H, W) -> (B, number of patches, C * P * P)"""
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // P, P, W // P, P)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(B, (H // P) * (W // P), C * P * P)

def unpatchify(t, P, C=3):
    """The inverse of patchify, for square images."""
    B, N, _ = t.shape
    n = int(math.sqrt(N))
    return t.reshape(B, n, n, C, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, C, n * P, n * P)

img = torch.tensor(draw("red", "triangle"))[None]
tokens = patchify(img, 4)
print("image:", tuple(img.shape), " -> tokens:", tuple(tokens.shape))
print("back to the same image:", torch.equal(unpatchify(tokens, 4), img))

fig, axes = plt.subplots(1, 17, figsize=(13, 1.3), gridspec_kw={"width_ratios": [3] + [1] * 16})
axes[0].imshow(img[0].permute(1, 2, 0)); axes[0].set_title("image", fontsize=8)
for i in range(16):
    axes[i + 1].imshow(tokens[0, i].reshape(3, 4, 4).permute(1, 2, 0)); axes[i + 1].set_title(str(i + 1), fontsize=8)
for ax in axes: ax.axis("off")
plt.show()

# %% [markdown]
# A reshape without the reordering has the right shape and the wrong content. It is the classic mistake, and nothing raises an error:

# %%
wrong = img.reshape(1, 16, 48)
print("same shape:", wrong.shape == tokens.shape, "   same content:", torch.equal(wrong, tokens))

# %% [markdown]
# In published code you will often meet a convolution at this point. A convolution whose window size and step both equal the patch size does the same thing: cut, flatten, multiply by a matrix. We can prove it by copying the weights.

# %%
d = 32
conv = nn.Conv2d(3, d, kernel_size=4, stride=4)
linear = nn.Linear(48, d)
with torch.no_grad():
    linear.weight.copy_(conv.weight.reshape(d, 48)); linear.bias.copy_(conv.bias)
print("identical:", torch.allclose(conv(img).flatten(2).transpose(1, 2), linear(tokens), atol=1e-5))

# %% [markdown]
# ## 3. A tiny vision transformer
#
# The block is the encoder block from weeks 20 and 26: attention without a causal mask, then a feed-forward network, each with a residual connection and layer normalization. Only the first layer (patch embedding) and the extra class token are new.

# %%
class Block(nn.Module):
    def __init__(self, d, heads, causal=False):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.out(z.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))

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
        return t[:, 0], t[:, 1:]                       # the summary vector, and one vector per patch

vit = TinyViT()
summary, patches = vit(torch.rand(5, 3, 16, 16))
print("summary:", tuple(summary.shape), "  patches:", tuple(patches.shape), "  parameters:", sum(p.numel() for p in vit.parameters()))

# %% [markdown]
# Two tasks, the same architecture. **What**: name the shape, whatever its color, place and size. **Where**: is the shape in the left or the right half of the image? We draw a training set and a separate test set.
#
# We train the second task twice, once with position vectors and once without.

# %%
def make_set(n, pairs=PAIRS):
    which = rng.integers(0, len(pairs), n)
    x = torch.tensor(np.stack([draw(*pairs[i]) for i in which]))
    return x, [pairs[i] for i in which]

def side(x):
    """1 if the brighter half is the right half, else 0. The shapes are brighter than the background."""
    glow = x.sum(1).sum(1)                                     # total brightness of each of the 16 columns
    return (glow[:, 8:].sum(1) > glow[:, :8].sum(1)).long()

x_train, pairs_train = make_set(4000)
x_test, pairs_test = make_set(600)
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

loss_what, acc_what = train_classifier(what_train, what_test)
loss_pos, acc_pos = train_classifier(side(x_train), side(x_test), steps=120)
loss_no, acc_no = train_classifier(side(x_train), side(x_test), positions=False, steps=120)
print(f"what (3 shapes):                 {acc_what:.3f}   chance 0.333")
print(f"where (2 sides), with positions: {acc_pos:.3f}   chance 0.500")
print(f"where, without positions:        {acc_no:.3f}   chance 0.500")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
smooth = lambda v: np.convolve(v, np.ones(15) / 15, mode="valid")
axes[0].plot(smooth(loss_what), color="#2747D4"); axes[0].set_title("What: naming the shape")
axes[1].plot(smooth(loss_pos), color="#2747D4", label="with positions"); axes[1].plot(smooth(loss_no), color="#B3261E", label="without positions")
axes[1].set_title("Where: left or right half"); axes[1].legend()
for ax in axes: ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.set_ylim(0)
plt.show()

# %% [markdown]
# Without positions the model sees a bag of patches. "There is a bright piece somewhere" is all it can know, so the question *where* is impossible, however long it trains. It could still do fairly well on *what*, because the content of single patches (a slanted edge, a corner) already hints at the shape. That task is the harder one here: its loss is still falling when we stop, and with more steps the accuracy goes on rising.
#
# ## 4. Contrastive image-text training
#
# Now captions instead of labels: "a red circle". A second encoder turns each caption into a vector. We train the two encoders so that matching pairs have a high cosine similarity.
#
# We **hold out two combinations**, "green triangle" and "blue circle". Neither the pictures nor the captions appear in training, though each color and each shape does.

# %%
VOCAB = ["<pad>", "<end>", "a"] + list(COLORS) + SHAPES
ID = {w: i for i, w in enumerate(VOCAB)}
HELD_OUT = [("green", "triangle"), ("blue", "circle")]
SEEN = [p for p in PAIRS if p not in HELD_OUT]

def encode_text(texts, length=4):
    rows = [[ID[w] for w in t.split()] for t in texts]
    return torch.tensor([r + [0] * (length - len(r)) for r in rows])

class TextEncoder(nn.Module):
    """Word vectors, averaged over the caption, then a small network."""
    def __init__(self, d=48, out=32):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out))

    def forward(self, ids):
        mask = (ids > 0).float()[..., None]
        return self.net((self.emb(ids) * mask).sum(1) / mask.sum(1))

class TinyCLIP(nn.Module):
    def __init__(self, out=32):
        super().__init__()
        self.vision, self.to_shared, self.text = TinyViT(), nn.Linear(48, out), TextEncoder(out=out)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.1)))       # learned 1 / temperature

    def image(self, x):
        return F.normalize(self.to_shared(self.vision(x)[0]), dim=-1)

    def caption(self, texts):
        return F.normalize(self.text(encode_text(texts)), dim=-1)

def clip_loss(u, v, scale):
    S = scale * u @ v.T                                                       # (n, n): images are rows
    target = torch.arange(len(S))
    return (F.cross_entropy(S, target) + F.cross_entropy(S.T, target)) / 2

same = F.normalize(torch.ones(10, 32), dim=-1)
print(f"loss when all 10 pairs look alike: {clip_loss(same, same, 10.0):.3f}    ln(10) = {math.log(10):.3f}")

# %% [markdown]
# One trap. If the same caption occurs twice in a batch, the loss calls the second copy a wrong answer although it is right. In a data set of twelve captions that would happen all the time. So every batch holds each of the ten seen combinations exactly once, with a freshly chosen picture. In web-scale data exact duplicates are rare, and near-duplicates are accepted as noise.

# %%
bank = {p: torch.tensor(np.stack([draw(*p) for _ in range(400)])) for p in SEEN}
captions = [f"a {c} {s}" for c, s in SEEN]
torch.manual_seed(1)
clip = TinyCLIP()
opt = torch.optim.AdamW(clip.parameters(), lr=2e-3)

@torch.no_grad()
def similarity(model):
    x = torch.stack([bank[p][0] for p in SEEN])
    return model.image(x) @ model.caption(captions).T

before, history = similarity(clip), []
GROUPS = 4                                                                    # 4 batches of 10 pairs per step: a steadier gradient
for step in range(320):
    pick = torch.randint(0, 400, (GROUPS, len(SEEN)))
    x = torch.stack([bank[p][pick[g, j]] for g in range(GROUPS) for j, p in enumerate(SEEN)])
    u, v, scale = clip.image(x).reshape(GROUPS, len(SEEN), -1), clip.caption(captions), clip.log_scale.exp().clamp(max=50)
    loss = sum(clip_loss(u[g], v, scale) for g in range(GROUPS)) / GROUPS
    opt.zero_grad(); loss.backward(); opt.step(); history.append(loss.item())
after = similarity(clip)
print(f"loss: first step {history[0]:.2f}, last 20 steps {np.mean(history[-20:]):.3f}")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
axes[0].plot(history, color="#2747D4"); axes[0].axhline(math.log(10), ls=":", color="#999999"); axes[0].set_xlabel("step"); axes[0].set_title("Loss (dotted: ln 10)")
for ax, S, title in [(axes[1], before, "Similarity before"), (axes[2], after, "Similarity after")]:
    im = ax.imshow(S, cmap="RdBu", vmin=-1, vmax=1); ax.set_title(title); ax.set_yticks(range(10)); ax.set_yticklabels([c[2:] for c in captions], fontsize=7)
    ax.set_xticks([]); ax.set_xlabel("captions, same order")
fig.colorbar(im, ax=list(axes[1:])); plt.show()

# %% [markdown]
# The diagonal has appeared. Look for blue off the diagonal: it gathers in small squares, where captions share the color of the image. Colors were learned quickly. Telling shapes apart is harder and is still improving when we stop.
#
# ### Retrieval
#
# New pictures, one per seen combination. For each picture, is its own caption the nearest? For each caption, is its own picture the nearest?

# %%
@torch.no_grad()
def retrieval(model, trials=40):
    i2t = t2i = 0
    target = torch.arange(len(SEEN))
    for _ in range(trials):
        x = torch.tensor(np.stack([draw(*p) for p in SEEN]))
        S = model.image(x) @ model.caption(captions).T
        i2t += (S.argmax(1) == target).float().mean().item(); t2i += (S.argmax(0) == target).float().mean().item()
    return i2t / trials, t2i / trials

i2t, t2i = retrieval(clip)
print(f"image -> caption: {i2t:.3f}    caption -> image: {t2i:.3f}    (chance: 0.100)")

# %% [markdown]
# ### Zero-shot classification
#
# We never trained a classifier. We write the classes as sentences and pick the nearest one. The first two rows use phrases that did not occur in training: a color alone, a shape alone. The last two rows are about the held-out combinations, with all 12 captions to choose from.

# %%
@torch.no_grad()
def zero_shot(model, x, prompts):
    return (model.image(x) @ model.caption(prompts).T).argmax(1)

results = {}
pred = zero_shot(clip, x_test, [f"a {c}" for c in COLORS])
results["color, from 'a red' ..."] = np.mean([list(COLORS)[i] == c for i, (c, _) in zip(pred, pairs_test)])
pred = zero_shot(clip, x_test, [f"a {s}" for s in SHAPES])
results["shape, from 'a circle' ..."] = np.mean([SHAPES[i] == s for i, (_, s) in zip(pred, pairs_test)])
everything = [f"a {c} {s}" for c, s in PAIRS]
for p in HELD_OUT:
    x = torch.tensor(np.stack([draw(*p) for _ in range(200)]))
    pred = zero_shot(clip, x, everything)
    results[f"never seen: {p[0]} {p[1]}"] = np.mean([PAIRS[i] == p for i in pred])
for name, v in results.items():
    print(f"{name:<32} {v:.2f}")

# %% [markdown]
# Read these numbers with care, because they are not all alike. Single words work to the degree that the text encoder has learned to treat words as separate parts. The unseen combinations are the hard test. A model can score perfectly on what it has seen and still fail to combine known parts in a new way. Large models improve on this, and it remains a known weakness of contrastive models.
#
# ## 5. A projector: giving a language model eyes
#
# First we need a language model. Ours is a tiny decoder that has only read captions. It has never seen an image.

# %%
class TinyLM(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, max_len=24):
        super().__init__()
        self.emb, self.pos = nn.Embedding(len(VOCAB), d), nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        self.blocks, self.norm = nn.Sequential(*[Block(d, heads, causal=True) for _ in range(layers)]), nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB))

    def forward(self, vectors):                               # takes VECTORS, so that anything can be put in the sequence
        return self.head(self.norm(self.blocks(vectors + self.pos[:, :vectors.shape[1]])))

PREFIX = 17                                                   # room for the image in front of the caption: 1 summary and 16 patches
text_ids = torch.tensor([[ID[w] for w in f"a {c} {s} <end>".split()] for c, s in PAIRS])

torch.manual_seed(2)
lm = TinyLM()
opt = torch.optim.AdamW(lm.parameters(), lr=2e-3)
for step in range(160):
    ids = text_ids[torch.randint(0, len(PAIRS), (64,))]
    blank = torch.randn(64, PREFIX, 64) * 0.5                 # meaningless vectors where the image will go later
    logits = lm(torch.cat([blank, lm.emb(ids[:, :-1])], 1))[:, PREFIX - 1:]
    loss = F.cross_entropy(logits.reshape(-1, len(VOCAB)), ids.reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
print(f"text-only loss: {loss.item():.2f}")
print(f"best possible without seeing an image: (ln 4 + ln 3) / 4 = {(math.log(4) + math.log(3)) / 4:.2f}")

# %% [markdown]
# The language model has learned the grammar perfectly: "a", then a color, then a shape, then the end. Which color and which shape it cannot know, so its loss stays at the average uncertainty of those two words over the four predictions.
#
# Now the connection. The vision encoder is the one from the contrastive model, and it stays **frozen**, so we can compute its outputs once and reuse them. A **projector** turns each vector from the vision encoder (size 48) into a vector of the language model's width (64). We pass 17 vectors per image: the summary and the 16 patches.
#
# Training has two stages, as on the lesson page:
#
# 1. only the projector learns, and the language model is frozen as well;
# 2. the language model learns too, at a lower learning rate.

# %%
@torch.no_grad()
def look(x):
    summary, patches = clip.vision(x)
    return torch.cat([summary[:, None], patches], dim=1)      # (B, 17, 48)

row = {p: i for i, p in enumerate(PAIRS)}
seen_train, seen_test = look(x_train), look(x_test)
ids_train, ids_test = (text_ids[[row[p] for p in pairs]] for pairs in (pairs_train, pairs_test))

projector = nn.Sequential(nn.Linear(48, 128), nn.GELU(), nn.Linear(128, 64))

def caption_logits(features, ids):
    seq = torch.cat([projector(features), lm.emb(ids[:, :-1])], dim=1)     # image vectors, then the words so far
    return lm(seq)[:, PREFIX - 1:]                                         # predictions for the caption only

def train_stage(params, steps, lr):
    opt = torch.optim.AdamW(params, lr=lr)
    for step in range(steps):
        i = torch.randint(0, len(ids_train), (64,))
        loss = F.cross_entropy(caption_logits(seen_train[i], ids_train[i]).reshape(-1, len(VOCAB)), ids_train[i].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); vl_loss.append(loss.item())

@torch.no_grad()
def word_accuracy():
    right = caption_logits(seen_test, ids_test).argmax(-1) == ids_test
    return f"color {right[:, 1].float().mean():.2f}, shape {right[:, 2].float().mean():.2f}"

vl_loss = []
lm.requires_grad_(False)
print("before training:               ", word_accuracy())
train_stage(projector.parameters(), 150, 3e-3)
print("stage 1, projector only:       ", word_accuracy())
lm.requires_grad_(True)
train_stage([{"params": projector.parameters()}, {"params": lm.parameters(), "lr": 1e-3}], 180, 2e-3)
print("stage 2, language model as well:", word_accuracy())

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(vl_loss, color="#2747D4"); ax.axvline(150, ls="--", color="#999999"); ax.text(154, max(vl_loss) * 0.9, "language model unfrozen", fontsize=8)
ax.set_xlabel("training step"); ax.set_ylabel("caption loss"); ax.set_title("Two stages"); plt.show()

# %% [markdown]
# Stage 1 is instructive. The projector alone gets the color across, and the shape gets stuck. Is the shape missing from the vision features? A quick **probe** can tell: train nothing but a linear layer to read the shape from the frozen summary vector.

# %%
probe = nn.Linear(48, 3)
opt = torch.optim.AdamW(probe.parameters(), lr=1e-2)
for step in range(300):
    i = torch.randint(0, len(what_train), (256,))
    loss = F.cross_entropy(probe(seen_train[i, 0]), what_train[i])
    opt.zero_grad(); loss.backward(); opt.step()
print(f"shape read by a linear probe: {(probe(seen_test[:, 0]).argmax(1) == what_test).float().mean():.2f}")

# %% [markdown]
# The information was there. The frozen language model did not use it. The likely reason: in its text-only training, whatever stood in front of the caption was meaningless, so it learned to ignore it. This is why real systems usually add the second stage. It is also a way of working worth copying: when a combined system fails, probe the parts.
#
# Generation is the greedy loop from week 22. The only difference is what stands in front of the first word.

# %%
@torch.no_grad()
def describe(x):
    seq, words = projector(look(x)), [[] for _ in x]
    for _ in range(4):
        nxt = lm(seq)[:, -1].argmax(-1)
        for w, i in zip(words, nxt):
            w.append(VOCAB[int(i)])
        seq = torch.cat([seq, lm.emb(nxt)[:, None]], dim=1)
    return [" ".join(w).split(" <end>")[0] for w in words]

written = describe(x_test)
truth = [f"a {c} {s}" for c, s in pairs_test]
print(f"exact captions on new images: {np.mean([a == b for a, b in zip(written, truth)]):.3f}   (chance: {1 / 12:.3f})")
fig, axes = plt.subplots(1, 8, figsize=(12, 1.9))
for ax, im, w, tr in zip(axes, x_test, written, truth):
    ax.imshow(im.permute(1, 2, 0)); ax.axis("off"); ax.set_title(w, fontsize=8, color="#17694A" if w == tr else "#B3261E")
plt.show()

# %% [markdown]
# A language model that had only ever read captions now describes pictures. The image reaches it as 17 vectors in front of the text, and nothing else about it is new. What if there is no information in the picture? Feed it plain noise:

# %%
noise_captions = describe(torch.rand(6, 3, 16, 16))
print(noise_captions)

# %% [markdown]
# It still describes something, fluently and with no hesitation. The model was only ever trained to produce a caption, so it always produces one. The same thing happens in large systems: a vision-language model can describe an object that is not in the picture.
#
# ## 6. Sound
#
# We synthesize one second of sound: three notes, one after another. Then we cut it into windows of 25 ms, one every 10 ms, and measure the energy at each pitch with a Fourier transform (NumPy does the work).

# %%
rate = 16000
t = np.arange(rate) / rate
notes = np.select([t < 0.33, t < 0.66], [440.0, 660.0], 880.0)
wave = 0.5 * np.sin(2 * np.pi * np.cumsum(notes) / rate) + rng.normal(0, 0.02, rate)

win, hop = int(0.025 * rate), int(0.010 * rate)
frames = np.stack([wave[s:s + win] * np.hanning(win) for s in range(0, rate - win + 1, hop)])
spec = np.log10(np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-6)[:, :60]              # keep pitches up to 2400 Hz
print("samples:", wave.shape, " frames:", frames.shape, " spectrogram:", spec.shape, "= (tokens, numbers per token)")

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.imshow(spec.T, origin="lower", aspect="auto", extent=[0, len(spec) * 10, 0, 2400], cmap="magma")
ax.set_xlabel("time (ms)"); ax.set_ylabel("pitch (Hz)"); ax.set_title("Each column is one frame, and can be one token"); plt.show()

# %% [markdown]
# 16,000 samples became 98 vectors. For **discrete** tokens we replace each vector with the number of its nearest entry in a codebook. A real codec learns its codebook together with an encoder and a decoder. We use a few rounds of k-means: assign each frame to the nearest entry, then move each entry to the average of its frames.

# %%
def kmeans(X, k, rounds=15):
    book = X[np.linspace(0, len(X) - 1, k).astype(int)].copy()
    for _ in range(rounds):
        ids = ((X[:, None] - book[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (ids == j).any():
                book[j] = X[ids == j].mean(0)
    return book, ((X[:, None] - book[None]) ** 2).sum(-1).argmin(1)

for k in (2, 4, 16):
    book, ids = kmeans(spec, k)
    print(f"codebook of {k:2d}: average squared error {((spec - book[ids]) ** 2).mean():.3f}")
    if k == 4:
        print("   token ids:", "".join(map(str, ids)))

# %% [markdown]
# Read the string of ids: long runs of one symbol, and a change when the note changes. The sound has become a text over a small alphabet, and a language model could learn to continue it. A larger codebook describes the frames more exactly. Codecs get the same effect by adding a second codebook for whatever error the first one leaves.
#
# ## 7. Diffusion in two dimensions
#
# The lesson page used the exact best denoiser. Here we **learn** one. Each "image" is a point on a spiral. The network receives a noisy point and the noise level, and predicts the noise.
#
# $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon \qquad \text{loss} = \lVert \epsilon - \epsilon_\theta(x_t, t)\rVert^2$$

# %%
def spiral(n):
    a = torch.sqrt(torch.rand(n)) * 3 * math.pi
    return torch.stack([a * torch.cos(a), a * torch.sin(a)], 1) / 6 + 0.03 * torch.randn(n, 2)

T = 50
abar = torch.cos(torch.linspace(0.02, 0.985, T + 1) * math.pi / 2) ** 2        # share of signal: level 0 is clean, level T is noise
print("share of signal at levels 0, 10, 25, 40, 50:", [round(abar[i].item(), 3) for i in (0, 10, 25, 40, 50)])

class Denoiser(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.freq = torch.tensor([1.0, 2.0, 4.0, 8.0])
        self.net = nn.Sequential(nn.Linear(22, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))

    def forward(self, x, level):
        a = (level.float() / T)[:, None] * self.freq * math.pi / 2
        w = (x[:, :, None] * torch.tensor([2.0, 4.0, 8.0])).flatten(1)          # position and noise level both enter as sines and cosines (week 19)
        return self.net(torch.cat([x, torch.sin(w), torch.cos(w), torch.sin(a), torch.cos(a)], 1))

torch.manual_seed(3)
den = Denoiser()
steps = 1200
opt = torch.optim.AdamW(den.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
for step in range(steps):
    x0, level, eps = spiral(384), torch.randint(1, T + 1, (384,)), torch.randn(384, 2)
    ab = abar[level][:, None]
    loss = ((den(ab.sqrt() * x0 + (1 - ab).sqrt() * eps, level) - eps) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step in (0, 300, steps - 1):
        print(f"step {step:4d}   loss {loss.item():.3f}")

# %% [markdown]
# The loss does not go to zero, and it should not: at a high noise level many different clean points could have produced the same noisy one, so the noise cannot be known exactly.
#
# To sample, start from noise at level $T$. At each level: estimate the noise, work out the clean point it implies, and mix that point with the same noise again at the next lower level.

# %%
@torch.no_grad()
def sample(n):
    x = torch.randn(n, 2)
    path = [x]
    for k in range(T, 0, -1):
        eps = den(x, torch.full((n,), k))
        clean = ((x - (1 - abar[k]).sqrt() * eps) / abar[k].sqrt()).clamp(-2.2, 2.2)
        eps = (x - abar[k].sqrt() * clean) / (1 - abar[k]).sqrt()
        x = abar[k - 1].sqrt() * clean + (1 - abar[k - 1]).sqrt() * eps
        path.append(x)
    return path

path, real = sample(600), spiral(600)
fig, axes = plt.subplots(1, 5, figsize=(13, 2.8))
for ax, k in zip(axes, (0, 20, 35, 50)):
    ax.scatter(*path[k].T, s=4, color="#2747D4"); ax.set_title(f"after {k} steps")
axes[4].scatter(*real.T, s=4, color="#17694A"); axes[4].set_title("training data")
for ax in axes: ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6); ax.set_aspect("equal")
plt.show()

dense = spiral(4000)
gap = lambda pts: torch.cdist(pts, dense).min(1).values.median().item()
print(f"median distance to the spiral: noise {gap(path[0]):.3f}   samples {gap(path[-1]):.3f}   real points {gap(real):.3f}")

# %% [markdown]
# From noise to a spiral, and the same program with images in place of points, a transformer or convolutional network in place of our small one, and a caption as an extra input is an image generator.
#
# ## On your own machine
#
# With a downloaded vision-language model the steps are those of section 5, wrapped in a library. Names differ between libraries. This is the general pattern.
#
# ```python
# # Not executed here. `load_vlm` stands for your library's loading function.
# model, processor = load_vlm("a-small-open-vision-language-model")
# inputs = processor(images=[photo], text="What is written on the sign?")   # resizes, cuts into patches, inserts image tokens
# print(inputs["input_ids"].shape)                                          # count the image tokens before you pay for them
# output = model.generate(**inputs, max_new_tokens=50)
# print(processor.decode(output[0]))
# ```
#
# Try the same picture at two resolutions with a question about small print, and compare both the answers and the number of tokens.
#
# ## Recap
#
# - Patches turn an image into a sequence, and a plain encoder does the rest.
# - Contrastive training aligns two encoders, so that text can serve as the list of classes.
# - A projector connects a frozen vision encoder to a language model; fine-tuning the language model afterwards lets it use what the projector delivers.
# - Sound becomes frames (continuous) or codebook entries (discrete).
# - Diffusion learns to predict noise, and generates by removing it step by step.
#
# Next: open the practice notebook and write each of these pieces yourself.
