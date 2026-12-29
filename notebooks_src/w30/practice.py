# %% [markdown]
# # Week 30 · Practice: LoRA and low rank
#
# Seven exercises. You rebuild a matrix out of simple pieces, serve several thin pairs from one base, and write PCA.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import copy, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)

# %% [markdown]
# ## Exercise 1 · Rebuild a matrix from its biggest pieces
#
# Write `low_rank(M, r)`: the sum of the `r` biggest rank-one pieces of `M`, from its singular value decomposition. For `r = 0` return a matrix of zeros.
#
# <details><summary>Hint</summary>
#
# `U, S, Vt = np.linalg.svd(M, full_matrices=False)`. Keep the first `r` columns of `U`, the first `r` numbers of `S` and the first `r` rows of `Vt`. `(U[:, :r] * S[:r]) @ Vt[:r]` adds the pieces in one go.
#
# </details>

# %%
def low_rank(M, r):
    ### BEGIN SOLUTION
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vt[:r]
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
M = rng.normal(size=(8, 3)) @ rng.normal(size=(3, 10)) + 0.1 * rng.normal(size=(8, 10))
assert low_rank(M, 2).shape == M.shape, "the approximation has the same shape as M"
assert np.linalg.matrix_rank(low_rank(M, 2)) == 2, "keeping 2 pieces should give a rank-2 matrix"
assert np.allclose(low_rank(M, 8), M), "keeping all pieces should give M back"
assert np.allclose(low_rank(M, 0), 0), "keeping no pieces should give zeros"
errors = [np.linalg.norm(M - low_rank(M, r)) for r in range(9)]
assert all(a >= b - 1e-9 for a, b in zip(errors, errors[1:])), "the error should never grow as r grows"
print("✓ Exercise 1   errors for r = 0, 1, 2, ...:", np.round(errors, 2))

# %% [markdown]
# ## Exercise 2 · How many pieces are enough?
#
# Write `rank_needed(M, share)`: the smallest `r` for which the first `r` pieces capture at least `share` of the squared size of `M`. The squared size is the sum of all squared singular values.
#
# This is the question you would ask of a full fine-tune's weight change to choose a LoRA rank.

# %%
def rank_needed(M, share):
    ### BEGIN SOLUTION
    s2 = np.linalg.svd(M, compute_uv=False) ** 2
    captured = np.cumsum(s2) / s2.sum()
    return int(np.argmax(captured >= share - 1e-12)) + 1
    ### END SOLUTION

# %%
D = np.diag([3.0, 2.0, 1.0, 1.0, 1.0])              # squares: 9, 4, 1, 1, 1, total 16
assert rank_needed(D, 0.5) == 1, "9/16 is already more than half"
assert rank_needed(D, 0.8) == 2, "13/16 = 0.81, so two pieces are needed"
assert rank_needed(D, 1.0) == 5
assert rank_needed(M, 0.99) == 3, "M was built from 3 patterns and a little noise"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · LoRALinear
#
# Write the wrapper from memory.
#
# - The wrapped `linear` layer is frozen, weight and bias.
# - `A` has shape `(r, in_features)` and starts as small random numbers. `B` has shape `(out_features, r)` and starts at zero.
# - The output is `linear(x) + (alpha / r) * x Aᵀ Bᵀ`.
# - `merge()` returns a **new** `nn.Linear` with the correction folded in, and leaves the wrapper unchanged.
#
# <details><summary>Hint</summary>
#
# For `merge`, use `copy.deepcopy(self.linear)`, then add `scale * B @ A` to its weight inside `torch.no_grad()`. The weight has shape `(out, in)`, and so does `B @ A`.
#
# </details>

# %%
class LoRALinear(nn.Module):
    def __init__(self, linear, r, alpha):
        super().__init__()
        ### BEGIN SOLUTION
        self.linear = linear
        for p in linear.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, linear.in_features) / math.sqrt(linear.in_features))
        self.B = nn.Parameter(torch.zeros(linear.out_features, r))
        self.scale = alpha / r
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        return self.linear(x) + self.scale * (x @ self.A.T @ self.B.T)
        ### END SOLUTION

    def merge(self):
        ### BEGIN SOLUTION
        out = copy.deepcopy(self.linear)
        with torch.no_grad():
            out.weight += self.scale * self.B @ self.A
        return out
        ### END SOLUTION

# %%
base = nn.Linear(20, 30)
lora = LoRALinear(copy.deepcopy(base), r=4, alpha=8)
x = torch.randn(7, 20)
assert torch.allclose(lora(x), base(x)), "before training the wrapper must not change the output (is B zero?)"
n = sum(p.numel() for p in lora.parameters() if p.requires_grad)
assert n == 4 * (20 + 30), f"only A and B should be trainable: expected 200 numbers, got {n}"
with torch.no_grad():
    lora.B.normal_()
before = lora.linear.weight.clone()
merged = lora.merge()
assert isinstance(merged, nn.Linear), "merge should return a plain nn.Linear"
assert torch.allclose(merged(x), lora(x), atol=1e-5), "merged and unmerged outputs differ: did you include alpha / r?"
assert torch.equal(lora.linear.weight, before), "merge should not modify the wrapped layer"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Count before you train
#
# Write `lora_share(d, layers, total, r)` for a GPT-2-style model in which LoRA is applied to **both** attention matrices of every block:
#
# - the combined query, key and value projection, which maps `d` to `3 d`,
# - the output projection, which maps `d` to `d`.
#
# Return a pair: the number of trainable LoRA parameters, and their share of `total`.

# %%
def lora_share(d, layers, total, r):
    ### BEGIN SOLUTION
    n = layers * r * ((d + 3 * d) + (d + d))
    return n, n / total
    ### END SOLUTION

# %%
n, share = lora_share(d=768, layers=12, total=124_439_808, r=8)       # GPT-2 small
assert n == 442_368, f"expected 442368, got {n}"
assert abs(share - n / 124_439_808) < 1e-12
assert lora_share(768, 12, 124_439_808, 16)[0] == 2 * n, "doubling the rank doubles the count"
print(f"✓ Exercise 4   rank 8 on GPT-2 small: {n:,} numbers, {share:.2%} of the model")

# %% [markdown]
# ## Exercise 5 · Not enough rank
#
# The cell below hides a rank-2 change inside a linear layer: the true map is `W0 + D`, where `D` has rank 2. You know `W0` and see examples of the true map.
#
# Write `fit(r)`: wrap a copy of `known` in your `LoRALinear` with rank `r` and `alpha = r`, train `A` and `B` on the mean squared error for 400 steps of Adam (learning rate 0.02) on the full data, and return the final loss as a number.
#
# Predict the result for `r = 1`, `r = 2` and `r = 4` before you run the check.

# %%
torch.manual_seed(1)
known = nn.Linear(16, 16, bias=False)
D = torch.randn(16, 2) @ torch.randn(2, 16) * 0.5
inputs = torch.randn(256, 16)
targets = (inputs @ (known.weight + D).T).detach()

def fit(r):
    torch.manual_seed(0)
    ### BEGIN SOLUTION
    layer = LoRALinear(copy.deepcopy(known), r=r, alpha=r)
    opt = torch.optim.Adam([layer.A, layer.B], lr=0.02)
    for _ in range(400):
        loss = F.mse_loss(layer(inputs), targets)
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()
    ### END SOLUTION

# %%
start = F.mse_loss(known(inputs), targets).item()
losses = {r: fit(r) for r in (1, 2, 4)}
print("loss with no correction:", round(start, 4), "  after training:", {r: round(v, 5) for r, v in losses.items()})
assert losses[1] > 0.05 * start, "rank 1 cannot express a rank-2 change, so a clear error should remain"
assert losses[2] < 0.01 * start, "rank 2 is enough and should get close to zero"
assert losses[4] < 0.01 * start, "extra rank does no harm here"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · One base, many thin pairs
#
# A provider keeps one frozen base in memory and serves a different small correction for each customer. Write `forward_mixed(W, adapters, x, who)`:
#
# - `W` has shape `(out, in)` and is shared,
# - `adapters` is a list of thin pairs `(A, B)`, already scaled (libraries call such a pair an adapter; it is not the adapter network of the lesson),
# - `x` has shape `(batch, in)` and `who[i]` is the index of the pair for row `i`.
#
# Return outputs of shape `(batch, out)`, where row `i` uses `W + B A` of its own pair. Do it **without** building any full-size `B @ A`, and with no Python loop over the rows.
#
# <details><summary>Hint</summary>
#
# Stack the pairs: `As` has shape `(n, r, in)`, so `As[who]` has shape `(batch, r, in)`. `torch.einsum("bri,bi->br", As[who], x)` applies each row's own `A`. Then apply each row's own `B` in the same way.
#
# </details>

# %%
def forward_mixed(W, adapters, x, who):
    ### BEGIN SOLUTION
    As = torch.stack([A for A, _ in adapters])
    Bs = torch.stack([B for _, B in adapters])
    narrow = torch.einsum("bri,bi->br", As[who], x)
    return x @ W.T + torch.einsum("bor,br->bo", Bs[who], narrow)
    ### END SOLUTION

# %%
torch.manual_seed(2)
W = torch.randn(12, 10)
adapters = [(torch.randn(3, 10), torch.randn(12, 3)) for _ in range(4)]
xb, who = torch.randn(6, 10), torch.tensor([0, 3, 1, 1, 2, 0])
out = forward_mixed(W, adapters, xb, who)
assert out.shape == (6, 12), f"wrong shape {tuple(out.shape)}"
for i, w in enumerate(who.tolist()):
    A, B = adapters[w]
    assert torch.allclose(out[i], (W + B @ A) @ xb[i], atol=1e-4), f"row {i} should use pair {w}"
full, small = 4 * W.numel(), W.numel() + sum(A.numel() + B.numel() for A, B in adapters)
print(f"✓ Exercise 6   four merged copies would store {full} numbers; one base plus thin pairs stores {small}")

# %% [markdown]
# ## Exercise 7 · Write PCA
#
# In week 14 the two directions for the map of words were given. Now find them yourself.
#
# **Principal component analysis**, or PCA, finds the directions along which points are spread the most. It is the singular value decomposition of the centered points.
#
# Write `pca_2d(X)`. `X` has shape `(n, d)`: one point in each row. Return a pair:
#
# - the points, centered and projected onto the two directions of largest spread, with shape `(n, 2)`,
# - the share of the total variance that these two directions keep.
#
# <details><summary>Hint</summary>
#
# Subtract the mean of each column first. The rows of `Vt` are the directions, the biggest first. The variance along each direction is proportional to `S ** 2`, so the share is a ratio of sums, as in exercise 2.
#
# </details>

# %%
def pca_2d(X):
    ### BEGIN SOLUTION
    X = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:2].T, (S[:2] ** 2).sum() / (S ** 2).sum()
    ### END SOLUTION

# %%
rng = np.random.default_rng(1)
flat = rng.normal(size=(200, 2)) @ rng.normal(size=(2, 6)) + 5.0      # points on a tilted plane in 6 dimensions, away from zero
xy, share = pca_2d(flat)
assert xy.shape == (200, 2), "two numbers for each point"
assert share > 0.9999, "these points lie on a plane, so two directions keep everything (did you subtract the mean?)"
assert abs(xy.mean(axis=0)).max() < 1e-8, "the projected points should be centered"
assert xy[:, 0].var() >= xy[:, 1].var(), "the first direction should have the larger spread"
before, after = np.linalg.norm(flat[0] - flat[1]), np.linalg.norm(xy[0] - xy[1])
assert np.isclose(before, after), "for points on a plane, the distances should not change"
_, share_ball = pca_2d(rng.normal(size=(2000, 6)))
assert 0.33 < share_ball < 0.40, "a round cloud in 6 dimensions has no best directions: two of six keep about a third"
print(f"✓ Exercise 7   two directions keep {share:.0%} of a flat cloud, and {share_ball:.0%} of a round one")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Why can the base model be rounded to 4 bits while `A` and `B` are kept in higher precision?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The base is only read, and small errors in it act like a little noise that the trained correction can partly make up for. `A` and `B` are updated by many tiny steps. If they could take only 16 values, most steps would be smaller than the gap between two values and would be rounded away, so training would stall.
# <!-- END SOLUTION -->
#
# **B.** You train a LoRA with rank 8, and the loss stops well above that of a full fine-tune. Name two changes worth trying before you give up on LoRA.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Raise the rank, and apply LoRA to more layers (the feed-forward layers, and not only attention). Raising the learning rate or the scale `alpha / r` is another good try, since LoRA often wants a larger learning rate than full fine-tuning. If none of this helps, the job may need a change that is not low rank, such as learning a new language.
# <!-- END SOLUTION -->
#
# **C.** With `B = 0` at the start, the gradient of `A` is zero on the first step. Is that a problem?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** No. `B` does get a gradient, because `A` is random and not zero. After the first step `B` is no longer zero, and from then on `A` learns too. Only if both started at zero would neither ever move.
# <!-- END SOLUTION -->
