# %% [markdown]
# # Week 17 · Practice: self-attention
#
# Six exercises. In each one you write a small piece of the mechanism yourself.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · A softmax that does not overflow
#
# Write `softmax(s)` for a NumPy array `s`, applied along the **last** axis. It must work for a single vector and for a matrix (one softmax per row), and it must not overflow when scores are large.
#
# <details><summary>Hint</summary>
#
# Subtract the largest value in each row before calling `np.exp`. Use `keepdims=True` so that the shapes still line up for the division.
#
# </details>

# %%
def softmax(s):
    ### BEGIN SOLUTION
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
    ### END SOLUTION

# %%
assert np.allclose(softmax(np.array([2.0, 2.0, 2.0, 2.0])), 0.25), "equal scores should give equal weights"
assert np.allclose(softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])).sum(axis=-1), 1.0), "each row should sum to 1"
assert np.isfinite(softmax(np.array([1000.0, 1001.0]))).all(), "large scores overflowed: subtract the max first"
assert np.allclose(softmax(np.array([1000.0, 1001.0])), softmax(np.array([0.0, 1.0]))), "softmax should only depend on differences"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Attention for one word
#
# You are given the vectors of a five-word sentence (the same toy vectors as the lesson). Compute the contextual vector for the word at position `i`, with no learned parameters:
#
# 1. score every word against word `i` with a dot product,
# 2. softmax the scores,
# 3. return the weighted average of the rows of `X`, and the weights.

# %%
words = ["the", "bank", "approved", "my", "loan"]
X = np.array([[0.10, 0.05], [1.10, 1.10], [0.10, 1.25], [-0.32, 0.38], [0.45, 2.30]])

def attend_one(X, i):
    """Return (new_vector, weights) for the word at row i."""
    ### BEGIN SOLUTION
    scores = X @ X[i]
    weights = softmax(scores)
    return weights @ X, weights
    ### END SOLUTION

# %%
z, w = attend_one(X, 1)
assert w.shape == (5,) and z.shape == (2,), "weights should have one entry per word; the output is one vector"
assert np.isclose(w.sum(), 1.0), "weights must sum to 1"
assert words[int(w.argmax())] == "loan", "bank should attend most to loan in this sentence"
assert np.allclose(z, [0.5676, 1.7069], atol=1e-3), f"unexpected vector {z}"
assert z[1] > X[1][1], "the money coordinate of bank should go up in this sentence"
print("✓ Exercise 2   bank moved from", X[1], "to", z.round(2))

# %% [markdown]
# ## Exercise 3 · Scaled dot-product attention
#
# Now the real thing. Given matrices `Q` of shape `(n, d_k)`, `K` of shape `(m, d_k)` and `V` of shape `(m, d_v)`, return the output of shape `(n, d_v)` and the weights of shape `(n, m)`.
#
# $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$
#
# <details><summary>Hint</summary>
#
# Three lines: scores, weights, output. $d_k$ is the size of the last axis of `K`. Note that `n` and `m` may differ: the queries can come from a different sequence than the keys and values.
#
# </details>

# %%
def scaled_dot_product_attention(Q, K, V):
    ### BEGIN SOLUTION
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    weights = softmax(scores)
    return weights @ V, weights
    ### END SOLUTION

# %%
rng = np.random.default_rng(1)
Q, K, V = rng.normal(size=(3, 4)), rng.normal(size=(5, 4)), rng.normal(size=(5, 6))
out, w = scaled_dot_product_attention(Q, K, V)
assert out.shape == (3, 6), f"output shape should be (3, 6), got {out.shape}"
assert w.shape == (3, 5), f"weights shape should be (3, 5), got {w.shape}"
assert np.allclose(w.sum(axis=1), 1.0), "each row of weights should sum to 1"
ref = F.scaled_dot_product_attention(torch.tensor(Q), torch.tensor(K), torch.tensor(V)).numpy()
assert np.allclose(out, ref, atol=1e-8), "does not match PyTorch: did you divide by sqrt(d_k) before the softmax?"
print("✓ Exercise 3   matches torch.nn.functional.scaled_dot_product_attention")

# %% [markdown]
# ## Exercise 4 · Measure the collapse
#
# Write `mean_max_weight(d, scaled, trials)`. For each trial draw one random query and 8 random keys of dimension `d` (standard normal), compute the 8 scores, optionally divide by $\sqrt{d}$, apply softmax and record the **largest** weight. Return the average of that largest weight over all trials.
#
# Use the generator `rng` passed in, so that the check is reproducible.
#
# <details><summary>Hint</summary>
#
# Draw all trials at once: `q = rng.normal(size=(trials, 1, d))` and `k = rng.normal(size=(trials, 8, d))`. Then `(q * k).sum(axis=-1)` has shape `(trials, 8)`.
#
# </details>

# %%
def mean_max_weight(d, scaled, trials, rng):
    ### BEGIN SOLUTION
    q = rng.normal(size=(trials, 1, d))
    k = rng.normal(size=(trials, 8, d))
    s = (q * k).sum(axis=-1)
    if scaled:
        s = s / np.sqrt(d)
    return softmax(s).max(axis=-1).mean()
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
small = mean_max_weight(4, False, 2000, rng)
big = mean_max_weight(256, False, 2000, rng)
big_scaled = mean_max_weight(256, True, 2000, rng)
small_scaled = mean_max_weight(4, True, 2000, rng)
print(f"no scaling:   d=4 -> {small:.2f}    d=256 -> {big:.2f}")
print(f"with scaling: d=4 -> {small_scaled:.2f}    d=256 -> {big_scaled:.2f}")
assert big > 0.9, "without scaling, d=256 should be almost fully collapsed (largest weight above 0.9)"
assert big > small + 0.3, "without scaling, the collapse should get much worse as d grows"
assert abs(big_scaled - small_scaled) < 0.05, "with scaling, the result should barely depend on d"
assert 0.28 < big_scaled < 0.45, "with scaling the largest of 8 weights should be around 0.35"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · A PyTorch module
#
# Write the module from scratch. It has three bias-free linear layers called `W_q`, `W_k` and `W_v` (the check uses those names), each mapping `d_in` to `d_k`. `forward(x)` takes `x` of shape `(batch, n, d_in)` and returns `(output, weights)`.
#
# <details><summary>Hint</summary>
#
# For batched tensors use `k.transpose(-2, -1)` in place of `.T`, and `torch.softmax(scores, dim=-1)`.
#
# </details>

# %%
class SelfAttention(nn.Module):
    def __init__(self, d_in, d_k):
        super().__init__()
        ### BEGIN SOLUTION
        self.W_q = nn.Linear(d_in, d_k, bias=False)
        self.W_k = nn.Linear(d_in, d_k, bias=False)
        self.W_v = nn.Linear(d_in, d_k, bias=False)
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        weights = torch.softmax(scores, dim=-1)
        return weights @ v, weights
        ### END SOLUTION

# %%
torch.manual_seed(0)
layer = SelfAttention(d_in=8, d_k=4)
x = torch.randn(2, 5, 8)
out, w = layer(x)
assert out.shape == (2, 5, 4), f"output shape should be (2, 5, 4), got {tuple(out.shape)}"
assert w.shape == (2, 5, 5), f"weights shape should be (2, 5, 5), got {tuple(w.shape)}"
assert torch.allclose(w.sum(-1), torch.ones(2, 5)), "each row of weights should sum to 1"
assert sum(p.numel() for p in layer.parameters()) == 3 * 8 * 4, "there should be exactly three 8x4 matrices and no biases"
ref = F.scaled_dot_product_attention(layer.W_q(x), layer.W_k(x), layer.W_v(x))
assert torch.allclose(out, ref, atol=1e-6), "does not match PyTorch's implementation"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Prove that attention ignores order
#
# Write `is_permutation_equivariant(layer, x, perm)`. It should return `True` when feeding the tokens in the order `perm` gives the same outputs as feeding them in the original order and then reordering the outputs by `perm`.
#
# In symbols: `layer(x[:, perm])[0]` should equal `layer(x)[0][:, perm]`.

# %%
def is_permutation_equivariant(layer, x, perm):
    ### BEGIN SOLUTION
    shuffled_then_attend, _ = layer(x[:, perm])
    attend_then_shuffle = layer(x)[0][:, perm]
    return bool(torch.allclose(shuffled_then_attend, attend_then_shuffle, atol=1e-6))
    ### END SOLUTION

# %%
perm = torch.tensor([4, 2, 0, 3, 1])
assert is_permutation_equivariant(layer, x, perm) is True, "self-attention should be permutation equivariant"

class AddsPosition(nn.Module):
    """A layer that does use position, to check that your function can also say False."""
    def forward(self, x):
        return x + torch.arange(x.shape[1], dtype=x.dtype)[None, :, None], None

assert is_permutation_equivariant(AddsPosition(), x, perm) is False, "your function should return False for a layer that uses position"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A sentence contains the same word twice ("the cat saw the dog"). With no positional information, can self-attention give the two copies of "the" different output vectors? Why?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** No. The two tokens have identical embeddings, so they have identical queries, identical rows of scores and weights, and therefore identical outputs. Nothing in the computation can tell them apart. This is one more way to see why position has to be added to the input (week 19).
# <!-- END SOLUTION -->
#
# **B.** Suppose you multiplied all the scores by 100 before the softmax. What would the attention weights look like, and what would that do to learning?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Each row would be very close to one-hot: all the weight on the single highest score. The output would copy one value vector and stop blending. The gradient of a saturated softmax is close to zero, so the scores could barely be adjusted and the layer would learn very slowly or not at all. Dividing by $\sqrt{d_k}$ exists to avoid the mild form of this at initialization.
# <!-- END SOLUTION -->
#
# **C.** The lesson notebook's "find the marker" model learned to attend to the marked token. Which of the three matrices mostly decides *where* each token looks, and which decides *what* gets copied?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Where to look is decided by the queries and keys, that is by $W_Q$ and $W_K$ together: they set the scores. What gets copied is decided by $W_V$, which turns each token's embedding into the value that is averaged into the output.
# <!-- END SOLUTION -->
