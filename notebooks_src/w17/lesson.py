# %% [markdown]
# # Week 17 · Self-attention from first principles
#
# This notebook rebuilds the lesson in code, one small step per cell.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why: that is the moment you learn something.
#
# **What we build**
#
# 1. Attention as a weighted average, with no parameters at all
# 2. Queries, keys and values
# 3. An experiment that shows why the scores are divided by $\sqrt{d_k}$
# 4. The same thing as a PyTorch module, checked against PyTorch's own function
# 5. A tiny task where you can watch a meaningful attention pattern appear during training
#
# Everything runs on a laptop CPU in well under a minute.

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## 1. One word, two meanings
#
# We use the same toy vectors as the first figure on the lesson page. Each word is a point in a two-dimensional space. Nature words point along the first axis, money words along the second, and "bank" sits in between.

# %%
vec = {
    "the": [0.10, 0.05], "we": [-0.30, 0.12], "sat": [0.30, -0.30], "on": [0.05, 0.42], "my": [-0.32, 0.38],
    "river": [2.20, 0.30], "loan": [0.45, 2.30], "approved": [0.10, 1.25], "bank": [1.10, 1.10],
}

def embed(words):
    """Stack the vectors of a list of words into a matrix with one row per word."""
    return np.array([vec[w] for w in words])

sentence = ["we", "sat", "on", "the", "river", "bank"]
X = embed(sentence)
print("shape of X:", X.shape, " (6 words, 2 numbers each)")
X

# %% [markdown]
# ### Step 1: score
#
# How relevant is each word to "bank"? We measure agreement with the dot product, exactly as in week 3.

# %%
bank = X[sentence.index("bank")]
scores = X @ bank                    # one dot product per word in the sentence
for w, s in zip(sentence, scores):
    print(f"{w:>6}  {s:5.2f}")

# %% [markdown]
# "river" and "bank" itself score high. The filler words score close to zero, because their vectors are short.
#
# ### Step 2: normalize
#
# Softmax turns scores into positive weights that sum to 1. We subtract the largest score first. That does not change the answer (softmax only cares about differences) and it stops `exp` from overflowing when scores are large.

# %%
def softmax(s):
    """Softmax along the last axis."""
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

weights = softmax(scores)
for w, a in zip(sentence, weights):
    print(f"{w:>6}  {a:.3f}  " + "#" * int(round(a * 40)))
print("sum of weights:", weights.sum())

# %% [markdown]
# ### Step 3: average
#
# The contextual vector for "bank" is the weighted average of all the word vectors.

# %%
bank_in_context = weights @ X
print("static bank    :", bank)
print("bank, in context:", bank_in_context)

# %% [markdown]
# The first coordinate (the river direction) went up and the second (the money direction) went down. Now the same three steps in a sentence about money:

# %%
def contextual(words, target="bank"):
    X = embed(words)
    w = softmax(X @ X[words.index(target)])
    return w @ X, w

z_river, _ = contextual(["we", "sat", "on", "the", "river", "bank"])
z_loan, _ = contextual(["the", "bank", "approved", "my", "loan"])

fig, ax = plt.subplots(figsize=(5.2, 5))
for w, (x, y) in vec.items():
    ax.scatter(x, y, color="#999999", s=18)
    ax.annotate(w, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
ax.scatter(*vec["bank"], s=140, facecolors="none", edgecolors="#2747D4", linewidths=2, label="bank (static)")
ax.scatter(*z_river, s=70, color="#17694A", label="bank in the river sentence")
ax.scatter(*z_loan, s=70, color="#B3261E", label="bank in the loan sentence")
ax.set_xlabel("river direction"); ax.set_ylabel("money direction"); ax.legend(loc="lower right", fontsize=8)
ax.set_title("One static vector, two contextual vectors")
plt.show()

# %% [markdown]
# ## 2. Every word at once
#
# We did this for one word. Self-attention does it for every word at the same time, and with matrices it is three lines.
#
# - `S = X @ X.T` has shape `(n, n)`. Entry `S[i, j]` is the dot product of word `i` with word `j`.
# - `A = softmax(S)` normalizes each **row**.
# - `Z = A @ X` gives one new vector per word.

# %%
S = X @ X.T
A = softmax(S)
Z = A @ X
print("S:", S.shape, " A:", A.shape, " Z:", Z.shape)
print("each row of A sums to:", A.sum(axis=1))

# %%
def show_attention(A, words, title):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(words))); ax.set_xticklabels(words, rotation=45, ha="right")
    ax.set_yticks(range(len(words))); ax.set_yticklabels(words)
    ax.set_xlabel("attended to"); ax.set_ylabel("asking"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, fraction=0.046)
    plt.show()

show_attention(A, sentence, "No parameters: weights from raw dot products")

# %% [markdown]
# Read a row from left to right: it tells you where that word looks. Two things are unsatisfying.
#
# - There is **nothing to learn**. No parameters appear anywhere, so training cannot change this pattern.
# - The matrix `S` is symmetric (`S[i, j] == S[j, i]`), so if "bank" finds "river" relevant then "river" must find "bank" exactly as relevant. Language is not like that.

# %%
print("S is symmetric:", np.allclose(S, S.T))

# %% [markdown]
# ## 3. Queries, keys and values
#
# We give each of the three roles its own learned matrix.
#
# | Role | Formula | Meaning |
# |---|---|---|
# | query | $Q = X W_Q$ | what each word is looking for |
# | key | $K = X W_K$ | what each word offers to be found by |
# | value | $V = X W_V$ | what each word passes on if chosen |
#
# and the full formula is
#
# $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$
#
# Before training the matrices are random. We use a larger embedding size here so that the shapes are easy to tell apart.

# %%
n, d, d_k = 6, 8, 4                      # 6 tokens, embeddings of size 8, queries and keys of size 4
rng = np.random.default_rng(0)
X = rng.normal(size=(n, d))
W_Q = rng.normal(size=(d, d_k)) * 0.5
W_K = rng.normal(size=(d, d_k)) * 0.5
W_V = rng.normal(size=(d, d_k)) * 0.5

def self_attention(X, W_Q, W_K, W_V):
    Q, K, V = X @ W_Q, X @ W_K, X @ W_V
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    A = softmax(scores)
    return A @ V, A

Z, A = self_attention(X, W_Q, W_K, W_V)
print("X:", X.shape, "-> Z:", Z.shape, "  attention weights:", A.shape)
print("rows sum to 1:", np.allclose(A.sum(axis=1), 1))
print("scores symmetric now?", np.allclose(A, A.T))

# %% [markdown]
# The weights are no longer symmetric: the score from word `i` to word `j` uses the query of `i` and the key of `j`, and the score in the other direction uses the other pair.
#
# ## 4. Why divide by $\sqrt{d_k}$?
#
# The claim on the lesson page: the dot product of two random vectors of length $d$ has a spread of about $\sqrt{d}$. Do not take that on trust. Measure it.

# %%
dims = [2, 8, 32, 128, 512]
for d_test in dims:
    q = rng.normal(size=(20000, d_test))
    k = rng.normal(size=(20000, d_test))
    dots = (q * k).sum(axis=1)           # 20,000 dot products
    print(f"d = {d_test:4d}   measured std = {dots.std():6.2f}   sqrt(d) = {np.sqrt(d_test):6.2f}   after scaling = {(dots / np.sqrt(d_test)).std():.2f}")

# %% [markdown]
# The measured spread tracks $\sqrt{d}$ closely, and dividing by $\sqrt{d}$ brings it back to 1 at every size.
#
# Why does spread matter? Because softmax exponentiates. Below, one query is scored against 8 keys, many times over, and we record the largest attention weight each time. A value near 1 means attention has collapsed onto a single token.

# %%
def mean_max_weight(d_test, scaled, trials=2000):
    q = rng.normal(size=(trials, 1, d_test))
    k = rng.normal(size=(trials, 8, d_test))
    s = (q * k).sum(axis=-1)             # (trials, 8)
    if scaled:
        s = s / np.sqrt(d_test)
    return softmax(s).max(axis=-1).mean()

unscaled = [mean_max_weight(d_test, False) for d_test in dims]
scaled = [mean_max_weight(d_test, True) for d_test in dims]

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(dims, unscaled, "o-", color="#B3261E", label="no scaling")
ax.plot(dims, scaled, "o-", color="#17694A", label="divided by sqrt(d)")
ax.axhline(1 / 8, color="#999999", ls=":", label="uniform attention (1/8)")
ax.set_xscale("log", base=2); ax.set_xlabel("dimension d"); ax.set_ylabel("average largest weight"); ax.set_ylim(0, 1.05)
ax.set_title("Without scaling, long vectors make attention collapse onto one token"); ax.legend()
plt.show()

# %% [markdown]
# There is a second cost, and it is the one that hurts training. When softmax is saturated its gradient is almost zero, so the scores cannot be corrected. Let PyTorch's autograd (week 10) measure it for us.

# %%
def score_gradient_size(d_test, scaled):
    torch.manual_seed(1)
    q = torch.randn(d_test)
    k = torch.randn(8, d_test)
    scores = k @ q
    if scaled:
        scores = scores / math.sqrt(d_test)
    scores = scores.detach().requires_grad_(True)
    weights = torch.softmax(scores, dim=0)
    target = weights[0]                  # pretend we want more attention on key 0
    target.backward()
    return scores.grad.abs().mean().item()

for d_test in [4, 64, 512]:
    print(f"d = {d_test:3d}   gradient without scaling: {score_gradient_size(d_test, False):.2e}   with scaling: {score_gradient_size(d_test, True):.2e}")

# %% [markdown]
# At `d = 512` the unscaled gradient is smaller by many orders of magnitude. A model in that state has stopped learning where to look.
#
# ## 5. Self-attention as a PyTorch module
#
# A linear layer without a bias multiplies by a learned matrix, so three of them give us $W_Q$, $W_K$ and $W_V$. PyTorch tensors usually carry a leading **batch** dimension, so the input has shape `(batch, n, d)` and we transpose the last two axes of the keys.

# %%
class SelfAttention(nn.Module):
    def __init__(self, d_in, d_k):
        super().__init__()
        self.W_q = nn.Linear(d_in, d_k, bias=False)
        self.W_k = nn.Linear(d_in, d_k, bias=False)
        self.W_v = nn.Linear(d_in, d_k, bias=False)

    def forward(self, x):                                   # x: (batch, n, d_in)
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        weights = torch.softmax(scores, dim=-1)             # each row sums to 1
        return weights @ v, weights

attn = SelfAttention(d_in=8, d_k=4)
x = torch.randn(2, 6, 8)                                    # a batch of 2 sentences, 6 tokens each
z, w = attn(x)
print("output:", tuple(z.shape), "  weights:", tuple(w.shape))
print("learnable numbers:", sum(p.numel() for p in attn.parameters()), "= 3 matrices of 8 x 4")

# %% [markdown]
# PyTorch ships this exact computation as `F.scaled_dot_product_attention`. If ours is right, the two must agree to the last decimal.

# %%
q, k, v = attn.W_q(x), attn.W_k(x), attn.W_v(x)
reference = F.scaled_dot_product_attention(q, k, v)
print("matches PyTorch:", torch.allclose(z, reference, atol=1e-6))

# %% [markdown]
# ### Attention ignores word order
#
# Shuffle the tokens going in, and the outputs come out shuffled the same way with identical values. Nothing in the formula looks at position.

# %%
perm = torch.tensor([3, 0, 5, 1, 4, 2])
z_shuffled, _ = attn(x[:, perm])
print("shuffled input gives shuffled output:", torch.allclose(z_shuffled, z[:, perm], atol=1e-6))

# %% [markdown]
# Week 19 fixes this by adding position information to the embeddings.
#
# ## 6. Watch attention learn
#
# So far every pattern came from random matrices. Here is a task that can only be solved by looking in the right place.
#
# - A sequence holds 8 random digits.
# - Exactly one position carries a **marker**.
# - At every position, the model must output the digit that sits at the marked position.
#
# A token cannot know the answer from its own digit. It has to find the marked token and copy from it, and "find, then copy" is what queries, keys and values are for. The model is as small as it can be: an embedding for the digit, an embedding for the marker flag, one self-attention layer and one linear layer to read out the answer.

# %%
def make_batch(batch=64, n=8):
    digits = torch.randint(0, 10, (batch, n))
    marked = torch.randint(0, n, (batch,))
    flag = torch.zeros(batch, n, dtype=torch.long)
    flag[torch.arange(batch), marked] = 1
    answer = digits[torch.arange(batch), marked]            # the digit at the marked position
    targets = answer[:, None].expand(batch, n)              # every position should output it
    return digits, flag, targets, marked

class FindTheMarker(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.digit_emb = nn.Embedding(10, d)
        self.flag_emb = nn.Embedding(2, d)
        self.attn = SelfAttention(d, d)
        self.readout = nn.Linear(d, 10)

    def forward(self, digits, flag):
        x = self.digit_emb(digits) + self.flag_emb(flag)
        z, weights = self.attn(x)
        return self.readout(z), weights

torch.manual_seed(0)
model = FindTheMarker()
digits, flag, targets, marked = make_batch(1)
_, w_before = model(digits, flag)
print("digits:", digits[0].tolist(), "  marker at position", marked.item())

# %%
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
losses = []
for step in range(600):
    d_, f_, t_, _ = make_batch()
    logits, _ = model(d_, f_)
    loss = F.cross_entropy(logits.reshape(-1, 10), t_.reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    if step % 100 == 0 or step == 599:
        acc = (logits.argmax(-1) == t_).float().mean().item()
        print(f"step {step:3d}   loss {loss.item():.3f}   accuracy {acc:.2f}")

# %% [markdown]
# Chance accuracy is 0.10 (ten digits). Now compare the attention weights for the same example, before and after training.

# %%
_, w_after = model(digits, flag)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.1, 1, 1]})
axes[0].plot(losses, color="#2747D4"); axes[0].set_xlabel("training step"); axes[0].set_ylabel("loss"); axes[0].set_title("Loss")
for ax, w, title in [(axes[1], w_before, "Attention before training"), (axes[2], w_after, "Attention after training")]:
    ax.imshow(w[0].detach(), cmap="Blues", vmin=0, vmax=1)
    ax.axvline(marked.item(), color="#B3261E", lw=1, ls="--")
    ax.set_xlabel("attended to"); ax.set_ylabel("asking"); ax.set_title(title, fontsize=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# Before training the weights are a blur. After training every row puts nearly all its weight on one column, the marked position (the dashed line). Nobody told the model to do that. Gradient descent found that making the marked token's key line up with every token's query, and making values carry the digit, lowers the loss.
#
# That is the whole idea of the transformer in miniature: **attention learns where to move information from, because moving the right information lowers the loss.**
#
# ## Recap
#
# - Attention is *score, normalize, average*.
# - Queries, keys and values are three learned views of each token.
# - Dividing by $\sqrt{d_k}$ keeps softmax out of saturation so that gradients can flow.
# - Self-attention has no sense of order (week 19) and looks at all pairs of tokens (cost $n^2$).
#
# Next: open the practice notebook and write each of these pieces yourself.
