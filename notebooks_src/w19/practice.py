# %% [markdown]
# # Week 19 · Practice: positional information
#
# Seven exercises. In each one you write a small piece of the mechanism yourself.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Show the blindness
#
# Write `same_bag(attend, x, i, perm)`. `attend` is any function that maps a matrix `(n, d)` to a matrix `(n, d)`. Return `True` if the token that starts at row `i` gets the same output vector after the rows of `x` are reordered by `perm`. The work is in finding **where** token `i` ended up.
#
# <details><summary>Hint</summary>
#
# After `x[perm]`, row `r` of the new matrix holds old row `perm[r]`. So the new row of token `i` is the `r` with `perm[r] == i`. NumPy: `int(np.where(perm == i)[0][0])`.
#
# </details>

# %%
def same_bag(attend, x, i, perm):
    ### BEGIN SOLUTION
    new_row = int(np.where(perm == i)[0][0])
    return bool(np.allclose(attend(x)[i], attend(x[perm])[new_row]))
    ### END SOLUTION

# %%
def plain_attention(x):
    s = x @ x.T / np.sqrt(x.shape[1])
    w = np.exp(s - s.max(axis=1, keepdims=True))
    return (w / w.sum(axis=1, keepdims=True)) @ x

x = np.random.normal(size=(4, 6))
perm = np.array([2, 0, 3, 1])
assert same_bag(plain_attention, x, 1, perm) is True, "attention without positions should give token 1 the same vector"
assert same_bag(lambda x: plain_attention(x + np.arange(len(x))[:, None] * np.linspace(0, 1, 6)), x, 1, perm) is False, "with position information the vector should change"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Sinusoidal encoding
#
# Write `sinusoidal(n, d)` for even `d`. Return an `(n, d)` array where columns `0, 2, 4, ...` hold sines and columns `1, 3, 5, ...` hold the matching cosines:
#
# $$PE(p, 2i) = \sin\left(\frac{p}{10000^{2i/d}}\right), \qquad PE(p, 2i+1) = \cos\left(\frac{p}{10000^{2i/d}}\right)$$
#
# <details><summary>Hint</summary>
#
# `np.arange(0, d, 2)` gives the values of $2i$. Make the positions a column with `[:, None]` and broadcasting builds the whole table of angles at once.
#
# </details>

# %%
def sinusoidal(n, d):
    ### BEGIN SOLUTION
    angle = np.arange(n)[:, None] / 10000 ** (np.arange(0, d, 2) / d)
    pe = np.zeros((n, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(angle), np.cos(angle)
    return pe
    ### END SOLUTION

# %%
pe = sinusoidal(50, 16)
assert pe.shape == (50, 16), f"expected (50, 16), got {pe.shape}"
assert np.allclose(pe[0], np.tile([0, 1], 8)), "position 0 should be 0, 1, 0, 1, ...: sines first, then cosines"
assert np.isclose(pe[1, 0], math.sin(1)) and np.isclose(pe[1, 1], math.cos(1)), "the first pair should turn by 1 radian per step"
assert np.isclose(pe[7, 4], math.sin(7 / 10000 ** (4 / 16))), "check the exponent: column 4 has 2i = 4"
assert np.allclose((pe ** 2).sum(axis=1), 8), "every row should have squared length d/2"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Similarity depends on the offset only
#
# Write `offset_similarity(k, d)`: the dot product between the encodings of two positions that are `k` apart, **without** building any encoding. Use the identity $\sin a \sin b + \cos a \cos b = \cos(a - b)$.

# %%
def offset_similarity(k, d):
    ### BEGIN SOLUTION
    return float(np.cos(k / 10000 ** (np.arange(0, d, 2) / d)).sum())
    ### END SOLUTION

# %%
for p, k in [(0, 3), (20, 3), (11, 30), (5, 0)]:
    assert np.isclose(offset_similarity(k, 16), pe[p] @ pe[p + k]), f"wrong for positions {p} and {p + k}"
assert np.isclose(offset_similarity(0, 16), 8), "at offset 0 every cosine is 1, so the sum is d/2"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · ALiBi
#
# Write two functions.
#
# - `alibi_slopes(h)`: the fixed slopes for `h` heads (a power of two): $2^{-8/h}, 2^{-16/h}, \dots, 2^{-8}$.
# - `alibi_bias(n, h)`: a tensor of shape `(h, n, n)` to add to the scores. Entry `[head, i, j]` is $-m_{head}\,(i - j)$ for `j <= i` and minus infinity for `j > i`.
#
# The lesson notebook has an `alibi_bias(n, m)` too. That one takes a single slope `m` and gives one table. Yours takes the number of heads and gives one table for each head.

# %%
def alibi_slopes(h):
    ### BEGIN SOLUTION
    return torch.tensor([2.0 ** (-8 * (head + 1) / h) for head in range(h)])
    ### END SOLUTION

def alibi_bias(n, h):
    ### BEGIN SOLUTION
    p = torch.arange(n).float()
    distance = p[:, None] - p[None, :]
    bias = -alibi_slopes(h)[:, None, None] * distance
    future = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    return bias.masked_fill(future, float("-inf"))
    ### END SOLUTION

# %%
assert torch.allclose(alibi_slopes(8), torch.tensor([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625])), "slopes for 8 heads are 1/2, 1/4, ..., 1/256"
assert torch.allclose(alibi_slopes(4), torch.tensor([0.25, 0.0625, 0.015625, 0.00390625])), "slopes for 4 heads are 1/4, 1/16, 1/64, 1/256"
B = alibi_bias(5, 4)
assert B.shape == (4, 5, 5), f"expected (4, 5, 5), got {tuple(B.shape)}"
assert (B.diagonal(dim1=1, dim2=2) == 0).all(), "a token should pay no penalty for looking at itself"
assert B[0, 4, 1] == -0.75, "head 0 has slope 1/4 and the distance from 4 to 1 is 3"
assert torch.isinf(B[0, 1, 2]), "the future should be hidden"
w = torch.softmax(B, dim=-1)
assert w[0, 4, 4] > w[3, 4, 4], "the head with the steep slope should focus more on nearby tokens"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Rotary embeddings
#
# Write `rope(x, positions, base=10000.0)`. `x` has shape `(..., n, d)` with even `d`, and `positions` is a float tensor of length `n`. Pair up coordinates (0, 1), (2, 3), ... and rotate pair `i` of the token at position `p` by the angle $p / base^{2i/d}$:
#
# $$x_1' = x_1\cos a - x_2 \sin a, \qquad x_2' = x_1 \sin a + x_2\cos a$$
#
# <details><summary>Hint</summary>
#
# `x[..., 0::2]` holds the first coordinate of every pair and `x[..., 1::2]` the second. The table of angles, `positions[:, None] * speeds`, has shape `(n, d/2)`, which matches both. Write the results into `torch.empty_like(x)`.
#
# </details>

# %%
def rope(x, positions, base=10000.0):
    ### BEGIN SOLUTION
    d = x.shape[-1]
    angle = positions[:, None] / base ** (torch.arange(0, d, 2) / d)
    c, s = angle.cos(), angle.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out
    ### END SOLUTION

# %%
x = torch.randn(2, 4, 7, 16)                       # (batch, heads, n, d_head)
p = torch.arange(7).float()
r = rope(x, p)
assert r.shape == x.shape, "the shape should not change"
assert torch.allclose(r[..., 0, :], x[..., 0, :]), "position 0 should not be rotated"
assert torch.allclose(r.norm(dim=-1), x.norm(dim=-1), atol=1e-5), "a rotation should not change lengths"
quarter = rope(torch.tensor([[1.0, 0.0]]), torch.tensor([math.pi / 2]))
assert torch.allclose(quarter, torch.tensor([[0.0, 1.0]]), atol=1e-6), "a quarter turn should take (1, 0) to (0, 1)"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Prove the relative property
#
# Write `max_score_change(q, k, shift)`: compute the table of scores between rotated queries and rotated keys at positions `0..n-1`, compute it again with every position moved by `shift`, and return the largest absolute difference (a Python float).

# %%
def max_score_change(q, k, shift):
    ### BEGIN SOLUTION
    p = torch.arange(q.shape[0]).to(q.dtype)
    before = rope(q, p) @ rope(k, p).T
    after = rope(q, p + shift) @ rope(k, p + shift).T
    return (before - after).abs().max().item()
    ### END SOLUTION

# %%
q, k = torch.randn(9, 32, dtype=torch.float64), torch.randn(9, 32, dtype=torch.float64)
for shift in [1, 17, 5000]:
    change = max_score_change(q, k, shift)
    print(f"shift by {shift:4d}: largest change {change:.1e}")
    assert change < 1e-4, "scores should depend only on the offset between query and key"
p = torch.arange(9).double()
moved = (rope(q, p) @ rope(k, p + 1).T - rope(q, p) @ rope(k, p).T).abs().max().item()
assert moved > 0.1, "changing the offset itself should change the scores"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · An order task of your own
#
# **Who acts?** Each input is three tokens: a name, the word "bites", another name. The answer is the **first** name. Finish the forward pass of a model that reads its answer from the middle token:
#
# 1. embed the tokens,
# 2. if `self.use_positions`, add `self.pos(torch.arange(3))`,
# 3. apply attention with queries, keys and values from `self.q`, `self.k`, `self.v`, with no mask,
# 4. return `self.out` applied to the output at position 1, shape `(batch, names)`.
#
# Predict the accuracy without positions before you run the check. There are two names in each sentence.

# %%
NAMES = 6
BITES = NAMES                                       # token id of the word "bites"

class WhoActs(nn.Module):
    def __init__(self, use_positions, d=24):
        super().__init__()
        self.use_positions, self.d = use_positions, d
        self.emb, self.pos = nn.Embedding(NAMES + 1, d), nn.Embedding(3, d)
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.out = nn.Linear(d, NAMES)

    def forward(self, ids):
        ### BEGIN SOLUTION
        x = self.emb(ids)
        if self.use_positions:
            x = x + self.pos(torch.arange(3))
        z = F.scaled_dot_product_attention(self.q(x), self.k(x), self.v(x))
        return self.out(z[:, 1])
        ### END SOLUTION

def make_batch(size=128):
    pair = torch.rand(size, NAMES).argsort(dim=1)[:, :2]          # two different names
    ids = torch.stack([pair[:, 0], torch.full((size,), BITES), pair[:, 1]], dim=1)
    return ids, pair[:, 0]

def accuracy(use_positions, steps=500):
    torch.manual_seed(0)
    model = WhoActs(use_positions)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(steps):
        ids, y = make_batch()
        loss = F.cross_entropy(model(ids), y)
        opt.zero_grad(); loss.backward(); opt.step()
    ids, y = make_batch(4000)
    return (model(ids).argmax(-1) == y).float().mean().item()

# %%
blind, sighted = accuracy(False), accuracy(True)
print(f"without positions: {blind:.0%}    with positions: {sighted:.0%}")
assert sighted > 0.95, "with positions the task should be solved"
assert 0.4 < blind < 0.6, "without positions the best possible is a coin flip between the two names"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** In exercise 7, no amount of training, data or width can lift the model without positions above 50%. Why?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** "Ann bites Bob" and "Bob bites Ann" contain the same three tokens, so the middle token receives exactly the same vector for both, and the model must give the same answer to both. The right answers differ, so it is wrong on one of the two. Since both orders are equally likely, half is the ceiling. This is a limit of what the model can express, and training cannot move it.
# <!-- END SOLUTION -->
#
# **B.** RoPE rotates queries and keys but leaves the values alone. What would go wrong if the values were rotated too?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The values carry the content that is copied. If they were rotated by position, the same word would hand over a different vector at every position, and the layers after it would have to undo that. The relative property would also be lost for the output: shifting the whole text would leave the weights unchanged and still change every output vector.
# <!-- END SOLUTION -->
#
# **C.** A model with a learned position table was trained with a maximum length of 1,024 tokens. A colleague enlarges the table to 4,096 rows, fills the new rows with random numbers and feeds a 3,000-token document. What do you expect, and what would you suggest?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It will run without an error, and the output will be poor, because rows 1,024 and up were never trained and add random vectors to the embeddings. Better options are to split or shorten the document, to fine-tune the enlarged model on longer texts, or to pick a model whose method encodes offsets, tested at the length you need.
# <!-- END SOLUTION -->
