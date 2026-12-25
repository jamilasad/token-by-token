# %% [markdown]
# # Week 19 · Positional information
#
# Attention treats a sentence as a bag of words. This notebook shows the failure, then builds the four repairs that matter: sinusoidal encodings, learned positions, ALiBi and rotary embeddings (RoPE).
#
# **How to use it.** Predict the output of each cell before you run it. For the rotary part, have pen and paper ready: the whole method is one rotation in two dimensions.
#
# **What we build**
#
# 1. The failure: "dog bites man" and "man bites dog"
# 2. Two obvious repairs and what is wrong with them
# 3. Sinusoidal encoding, and why a shift is a rotation
# 4. Learned positions and their length limit
# 5. ALiBi: a distance penalty on the scores
# 6. RoPE: rotate queries and keys, checked numerically
# 7. A task that cannot be solved without order, with all methods compared, also on longer inputs than they were trained on

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. The failure
#
# A small random attention layer (week 17) reads two sentences made of the same three words. Compare the vector it computes for "dog".

# %%
d = 8
words = {"dog": 0, "bites": 1, "man": 2}
emb = nn.Embedding(3, d)
W_q, W_k, W_v = (nn.Linear(d, d, bias=False) for _ in range(3))

def attention(x, pos=None):
    if pos is not None:
        x = x + pos
    q, k, v = W_q(x), W_k(x), W_v(x)
    return torch.softmax(q @ k.T / math.sqrt(d), dim=-1) @ v

def sentence(text):
    return emb(torch.tensor([words[w] for w in text.split()]))

with torch.no_grad():
    a = attention(sentence("dog bites man"))
    b = attention(sentence("man bites dog"))
print("dog in 'dog bites man':", a[0].numpy())
print("dog in 'man bites dog':", b[2].numpy())
print("identical:", torch.allclose(a[0], b[2], atol=1e-6))

# %% [markdown]
# To the layer, the biter and the bitten are the same dog. The general statement is **permutation equivariance**: if you reorder the input rows, the output rows are reordered in the same way and nothing else changes. You proved this in week 17's practice.
#
# Does a causal mask help? A little. Token `i` then sees only the tokens up to `i`, so it knows *which set* came before it. Inside that set it is still blind:

# %%
def causal_attention(x):
    n = len(x)
    s = W_q(x) @ W_k(x).T / math.sqrt(d)
    s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), float("-inf"))
    return torch.softmax(s, dim=-1) @ W_v(x)

with torch.no_grad():
    one = causal_attention(emb(torch.tensor([0, 1, 2, 1])))       # dog bites man bites
    two = causal_attention(emb(torch.tensor([2, 0, 1, 1])))       # man dog bites bites
print("last token, two orders of the same past, identical:", torch.allclose(one[-1], two[-1], atol=1e-6))

# %% [markdown]
# ## 2. Two obvious repairs
#
# **Add the position number.** Token 0 gets `+0`, token 1 gets `+1`, token 500 gets `+500`. The numbers grow without limit and drown the embedding, whose entries are around 1.
#
# **Add the position divided by the length**, so that it stays between 0 and 1. Now "the next word" is a step of 0.5 in a 3-word sentence and 0.001 in a 1000-word one. The same relation looks different in every sentence.

# %%
for n in [3, 10, 1000]:
    print(f"length {n:4d}: position numbers go up to {n - 1:3d};  one step in the fraction version = {1 / (n - 1):.4f}")

# %% [markdown]
# We want a code for positions that (1) stays bounded, (2) is different for every position, and (3) treats one step the same everywhere.
#
# ## 3. Sinusoidal encoding
#
# The 2017 paper uses waves. Position $p$ gets a vector whose entries come in pairs, each pair a sine and a cosine at its own speed:
#
# $$PE(p, 2i) = \sin(p\,\omega_i), \qquad PE(p, 2i+1) = \cos(p\,\omega_i), \qquad \omega_i = \frac{1}{10000^{2i/d}}$$
#
# Think of a clock. The second hand tells nearby moments apart, the hour hand tells you where you are in the day. Fast pairs separate neighbors, slow pairs separate distant regions.

# %%
def sinusoidal(n, d):
    p = np.arange(n)[:, None]                                  # (n, 1)
    omega = 1.0 / 10000 ** (np.arange(0, d, 2) / d)            # (d/2,)  one speed per pair
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(p * omega)
    pe[:, 1::2] = np.cos(p * omega)
    return pe

print(sinusoidal(4, 6))
omega = 1.0 / 10000 ** (np.arange(0, 6, 2) / 6)
print("wavelength of each pair, in tokens:", 2 * np.pi / omega)

# %% [markdown]
# With `d = 6` the first pair repeats after about 6 tokens and the last after nearly 3,000. Work out row 1 by hand to check the function: $\sin(1) = 0.841$, $\cos(1) = 0.540$.

# %%
PE = sinusoidal(100, 64)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
im = axes[0].imshow(PE, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
axes[0].set_xlabel("dimension (fast pairs left, slow pairs right)"); axes[0].set_ylabel("position"); axes[0].set_title("Sinusoidal encoding"); fig.colorbar(im, ax=axes[0])
for p in [10, 50, 80]:
    axes[1].plot(PE @ PE[p], label=f"position {p}")
axes[1].set_xlabel("other position"); axes[1].set_ylabel("dot product"); axes[1].set_title("Similarity to every other position"); axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# On the right: each position is most similar to itself, similarity falls off with distance (with some ripples), and **the curve has the same shape wherever you stand**. That is property (3).
#
# ### A shift is a rotation
#
# Why is the shape the same everywhere? The dot product of two encodings is
#
# $$\sum_i \sin(p\omega_i)\sin(q\omega_i) + \cos(p\omega_i)\cos(q\omega_i) = \sum_i \cos\big((p-q)\,\omega_i\big)$$
#
# which contains only the difference $p - q$. And moving from position $p$ to $p + k$ turns every pair by the angle $k\omega_i$, the same angle for every $p$. So one fixed matrix performs "k steps to the right", from anywhere. Build it and check.

# %%
def shift_matrix(k, d):
    """The matrix M with PE[p + k] = PE[p] @ M for every p."""
    M = np.zeros((d, d))
    for i in range(d // 2):
        a = k / 10000 ** (2 * i / d)
        c, s = np.cos(a), np.sin(a)
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, -s], [s, c]]
    return M

M5 = shift_matrix(5, 64)
print("PE[p + 5] == PE[p] @ M for every p:", np.allclose(PE[:-5] @ M5, PE[5:]))
gap = 7
print("dot products at distance 7:", [round(float(PE[p] @ PE[p + gap]), 4) for p in [0, 20, 60, 90]])
print("the formula says           :", round(float(np.cos(gap / 10000 ** (np.arange(0, 64, 2) / 64)).sum()), 4))

# %% [markdown]
# The encoding is **added** to the word embedding before the first layer. Does it repair our example?

# %%
pos = torch.tensor(sinusoidal(3, d), dtype=torch.float32)
with torch.no_grad():
    a = attention(sentence("dog bites man"), pos)
    b = attention(sentence("man bites dog"), pos)
print("dog in 'dog bites man':", a[0].numpy())
print("dog in 'man bites dog':", b[2].numpy())

# %% [markdown]
# Two different vectors. The rest of the network can now tell who bit whom.
#
# ## 4. Learned positions
#
# The second option needs no formula: keep a table with one trainable vector per position, exactly like the word embedding table, and let gradient descent fill it in. BERT and the GPT-2 family do this.

# %%
max_len = 16
pos_table = nn.Embedding(max_len, d)
print("extra parameters:", pos_table.weight.numel(), "=", max_len, "positions x", d)
try:
    pos_table(torch.arange(20))
except IndexError as e:
    print("20 tokens into a table of 16:", type(e).__name__, "-", e)

# %% [markdown]
# There is no row 16, so the model has a hard length limit. A sinusoid can be computed for any position, though a model trained on short texts has never seen how to use the later ones. Section 7 tests this.
#
# ## 5. ALiBi: penalize distance in the scores
#
# Both methods so far describe where a token **is**. But language mostly cares about how far apart two tokens **are**. *Relative* methods put that directly into the scores.
#
# ALiBi (attention with linear biases) is the shortest of them. Add nothing to the embeddings. Subtract from each score a penalty proportional to the distance:
#
# $$s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_k}} - m\,(i - j), \qquad j \le i$$
#
# Each head has its own fixed slope $m$. With 8 heads the slopes are 1/2, 1/4, ..., 1/256: some heads are short-sighted and others see far.

# %%
def alibi_bias(n, m):
    i, j = np.arange(n)[:, None], np.arange(n)[None, :]
    return np.where(j <= i, -m * (i - j), -np.inf)             # the causal mask comes with it

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

print(alibi_bias(5, 0.5))
slopes = [2.0 ** (-8 * (h + 1) / 8) for h in range(8)]
print("slopes for 8 heads:", slopes)

# %%
fig, ax = plt.subplots(figsize=(6, 3.2))
for m in [0.5, 0.125, 0.03125]:
    ax.plot(softmax(alibi_bias(40, m))[-1], "o-", ms=3, label=f"slope {m}")
ax.set_xlabel("position attended to"); ax.set_ylabel("weight"); ax.legend(); ax.set_title("Last token's attention if all content scores were equal")
plt.show()

# %% [markdown]
# With equal content scores each step back multiplies the weight by $e^{-m}$. Content can still win: a strong match far away beats a weak one nearby if its score is higher by more than the penalty.
#
# ## 6. RoPE: rotate the queries and keys
#
# Rotary position embedding keeps the best property of the sinusoids, that a shift is a rotation, and moves it to where positions are compared: the dot product between query and key.
#
# Start in two dimensions. Rotate the query by an angle proportional to its position, $m\theta$, and the key by $n\theta$. A dot product depends on the two lengths and the angle **between** the vectors. If the original angle between them was $\varphi$, the new one is $\varphi + (m - n)\theta$ (up to sign convention). Only the offset $m - n$ survives.

# %%
def rotate2d(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

q2, k2, theta = np.array([1.0, 0.4]), np.array([0.3, 0.9]), 0.5
print("no rotation:", round(float(q2 @ k2), 4))
for m, n in [(5, 3), (6, 4), (105, 103), (5, 4), (5, 1)]:
    print(f"query at {m:3d}, key at {n:3d}, offset {m - n}:  score = {rotate2d(q2, m * theta) @ rotate2d(k2, n * theta):+.4f}")

# %% [markdown]
# The first three lines with offset 2 agree, even at position 105. Change the offset and the score changes.
#
# For longer vectors, cut them into pairs and rotate each pair at its own speed, using the same speeds as the sinusoids. A rotation of a pair $(x_1, x_2)$ is
#
# $$x_1' = x_1\cos a - x_2 \sin a, \qquad x_2' = x_1 \sin a + x_2\cos a$$
#
# so the whole thing is two multiplications and a shuffle.

# %%
def rope(x, positions, base=10000.0):
    """Rotate each pair of coordinates of x (..., n, d) by an angle proportional to the token's position."""
    d = x.shape[-1]
    omega = 1.0 / base ** (torch.arange(0, d, 2) / d)          # (d/2,)
    angle = positions[:, None] * omega                         # (n, d/2)
    c, s = angle.cos(), angle.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out

n, dk = 6, 16
q, k = torch.randn(n, dk), torch.randn(n, dk)
p = torch.arange(n).float()
S0 = rope(q, p) @ rope(k, p).T
S1000 = rope(q, p + 1000) @ rope(k, p + 1000).T
print("shift every position by 1000, largest change in any score:", (S0 - S1000).abs().max().item())
print("lengths are unchanged:", torch.allclose(rope(q, p).norm(dim=-1), q.norm(dim=-1), atol=1e-5))
print("position 0 is not rotated:", torch.allclose(rope(q, p)[0], q[0]))

# %% [markdown]
# The scores do not move when the whole sentence is shifted by 1000 positions (the tiny difference is rounding). That is the relative property, obtained without computing anything per pair of tokens: each query and each key is rotated on its own.
#
# Three practical notes:
#
# - RoPE is applied to queries and keys **in every layer**, after the projection and the split into heads. The values are not rotated, because position should decide *where* to look, not change *what* is copied.
# - Nothing is added to the embeddings and there is nothing to learn.
# - Libraries differ in how they pair the coordinates: (0, 1), (2, 3), ... as here, or the first half with the second half. Both are correct. Weights trained with one do not work with the other unless you reorder them.
#
# ## 7. A task that needs order
#
# **Copy the previous token.** The input is a random sequence of letters. At each position the model must output the letter just before it. The information is in plain sight; the only difficulty is knowing which token is the previous one.
#
# One causal attention layer, one head, five variants.

# %%
VOCAB, TRAIN_LEN = 12, 16

class CopyPrevious(nn.Module):
    def __init__(self, scheme, d=32, max_len=64):
        super().__init__()
        self.scheme, self.d = scheme, d
        self.emb = nn.Embedding(VOCAB, d)
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.out = nn.Linear(d, VOCAB)
        if scheme == "learned":
            self.table = nn.Embedding(max_len, d)
        self.register_buffer("sin", torch.tensor(sinusoidal(max_len, d), dtype=torch.float32))

    def forward(self, ids):
        n = ids.shape[1]
        p = torch.arange(n)
        x = self.emb(ids)
        if self.scheme == "sinusoidal":
            x = x + self.sin[:n]
        if self.scheme == "learned":
            x = x + self.table(p)
        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.scheme == "rope":
            q, k = rope(q, p.float()), rope(k, p.float())
        s = q @ k.transpose(-2, -1) / math.sqrt(self.d)
        if self.scheme == "alibi":
            s = s - 0.5 * (p[:, None] - p[None, :])
        s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), float("-inf"))
        w = torch.softmax(s, dim=-1)
        return self.out(w @ v), w

def batch_of(n, size=64):
    ids = torch.randint(0, VOCAB, (size, n))
    return ids, ids[:, :-1]                                    # target for position t is token t - 1

def loss_and_acc(model, n, size=64):
    ids, target = batch_of(n, size)
    logits = model(ids)[0][:, 1:]                              # position 0 has no previous token
    return F.cross_entropy(logits.flatten(0, 1), target.flatten()), (logits.argmax(-1) == target).float().mean().item()

def fit(scheme, steps=450):
    torch.manual_seed(0)
    model = CopyPrevious(scheme)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    curve = []
    for _ in range(steps):
        loss, acc = loss_and_acc(model, TRAIN_LEN)
        opt.zero_grad(); loss.backward(); opt.step()
        curve.append(acc)
    return model, curve

schemes = ["none", "sinusoidal", "learned", "alibi", "rope"]
results = {s: fit(s) for s in schemes}
print(f"{'scheme':12s} {'length 16 (trained)':>20s} {'length 48 (never seen)':>24s}")
with torch.no_grad():
    for s in schemes:
        model = results[s][0].eval()
        print(f"{s:12s} {loss_and_acc(model, 16, 500)[1]:>20.0%} {loss_and_acc(model, 48, 500)[1]:>24.0%}")
print(f"chance: {1 / VOCAB:.0%}")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for s, color in zip(schemes, ["#999999", "#2747D4", "#B3261E", "#B8860B", "#17694A"]):
    curve = np.convolve(results[s][1], np.ones(20) / 20, mode="valid")
    ax.plot(curve, label=s, color=color)
ax.set_xlabel("training step"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8); ax.set_title("Copy the previous token, sequences of 16")
plt.show()

# %%
ids, _ = batch_of(16, 1)
fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
for ax, s in zip(axes, schemes):
    ax.imshow(results[s][0](ids)[1][0].detach(), cmap="Blues", vmin=0, vmax=1)
    ax.set_title(s, fontsize=10); ax.set_xlabel("attended to")
axes[0].set_ylabel("asking")
plt.tight_layout(); plt.show()

# %% [markdown]
# Read the table, the curves and the patterns together.
#
# - **none** does better than chance and never solves the task. The causal mask tells it which tokens are in the past, so it can bet on a token from that set, and it spreads its attention over all of them. The right one is not marked.
# - **sinusoidal** and **learned** solve the training length and fail on longer sequences. The learned rows beyond 16 were never trained. The sinusoidal vectors exist for every position, but the layer has only learned to use the ones it saw.
# - **alibi** and **rope** depend on distance, and "one step back" is the same distance at position 40 as at position 4. They hold up well on sequences three times as long. ALiBi stays a little below 100% here because its fixed penalty always favors the token itself over the one before it, as the blurrier pattern shows. RoPE can put the peak at any offset.
#
# Do not read too much into the last column. This is one layer and a task about distance 1. On real text, models with rotary embeddings also degrade beyond the length they were trained on, and extending them takes extra work, which you meet in week 35. The comparison does show where the difference comes from: a method that encodes offsets has less to relearn when the text gets longer.
#
# ## Recap
#
# - Without position information, attention sees a set of tokens. The causal mask alone does not fix that.
# - Sinusoidal encodings give each position a bounded, unique vector, and a shift by $k$ is one fixed rotation.
# - Learned positions are a second embedding table with a hard length limit.
# - ALiBi subtracts a distance penalty from the scores. RoPE rotates queries and keys so that scores depend on the offset only.
#
# Next: the practice notebook, where you derive and implement each of these yourself.
