# %% [markdown]
# # Week 25 · Practice: compute and scaling
#
# Six exercises: four planning tools, one distributed algorithm and one small investigation.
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

np.random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Will it fit?
#
# Write `training_gb(P, L, d, tokens, act_bytes=2)`: the memory in GB ($10^9$ bytes) to train a model with `P` parameters, `L` layers and width `d` on micro-batches of `tokens` tokens. Count
#
# - 16 bytes per parameter (32-bit weight, gradient and Adam's two averages),
# - activations: 16 numbers per token, per layer, per unit of width, at `act_bytes` bytes each.

# %%
def training_gb(P, L, d, tokens, act_bytes=2):
    ### BEGIN SOLUTION
    state = 16 * P
    activations = 16 * L * d * tokens * act_bytes
    return (state + activations) / 1e9
    ### END SOLUTION

# %%
assert abs(training_gb(1e9, 0, 0, 0) - 16.0) < 1e-9, "a billion parameters need 16 GB of training state"
small = training_gb(124_439_808, 12, 768, 16 * 1024)
assert abs(small - (1.991036928 + 4.831838208)) < 1e-6, f"check the activation term; got {small}"
assert training_gb(1e9, 24, 2048, 8192, act_bytes=4) > training_gb(1e9, 24, 2048, 8192, act_bytes=2), "32-bit activations should cost more"
print(f"✓ Exercise 1   GPT-2 small with 16 sequences of 1,024 tokens: {small:.1f} GB, most of it activations")

# %% [markdown]
# ## Exercise 2 · What does it cost?
#
# Write `run_cost(P, N, sustained_flops, gpus, price)` that returns a tuple `(days, dollars)` for training `P` parameters on `N` tokens with `gpus` GPUs that each sustain `sustained_flops` operations per second and cost `price` per GPU-hour. Assume perfect scaling across GPUs.
#
# <details><summary>Hint</summary>
#
# Total operations are $6PN$. GPU-hours are operations divided by speed, divided by 3,600. The number of GPUs changes the days and not the dollars.
#
# </details>

# %%
def run_cost(P, N, sustained_flops, gpus, price):
    ### BEGIN SOLUTION
    gpu_hours = 6 * P * N / sustained_flops / 3600
    return gpu_hours / gpus / 24, gpu_hours * price
    ### END SOLUTION

# %%
days, dollars = run_cost(1e9, 2e10, 1e14, 8, 2.0)            # all numbers are examples
assert abs(dollars - 1.2e20 / 1e14 / 3600 * 2) < 1e-6, "dollars = GPU-hours x price"
assert abs(days - 1.2e20 / 1e14 / 3600 / 8 / 24) < 1e-9, "days = GPU-hours / GPUs / 24"
d2, c2 = run_cost(1e9, 2e10, 1e14, 16, 2.0)
assert abs(c2 - dollars) < 1e-9 and abs(d2 - days / 2) < 1e-12, "twice the GPUs: half the days, the same bill"
print(f"✓ Exercise 2   {days:.2f} days, {dollars:,.0f} dollars at the example price")

# %% [markdown]
# ## Exercise 3 · Data-parallel gradients with uneven slices
#
# Four workers got slices of **different** sizes. `grads[i]` is the gradient of the *mean* loss on worker `i`'s slice, and `counts[i]` is the number of examples in it. Write `combine(grads, counts)` so that the result equals the gradient of the mean loss over all examples.

# %%
def combine(grads, counts):
    ### BEGIN SOLUTION
    total = sum(counts)
    return sum(g * (c / total) for g, c in zip(grads, counts))
    ### END SOLUTION

# %%
X, y, w = torch.randn(20, 3), torch.randn(20), torch.randn(3)
def grad(X, y):
    v = w.clone().requires_grad_(True)
    ((X @ v - y) ** 2).mean().backward()
    return v.grad
counts = [8, 6, 5, 1]
parts = torch.split(torch.arange(20), counts)
got = combine([grad(X[p], y[p]) for p in parts], counts)
assert torch.allclose(got, grad(X, y), atol=1e-5), "weight each worker's gradient by its share of the examples"
assert not torch.allclose(sum(grad(X[p], y[p]) for p in parts) / 4, grad(X, y), atol=1e-3)
print("✓ Exercise 3   (a plain average would have been wrong here)")

# %% [markdown]
# ## Exercise 4 · Ring all-reduce
#
# How do $W$ GPUs average a long gradient without sending everything to one of them? They stand in a ring and each talks only to its right neighbor. Split every gradient into $W$ chunks.
#
# - **Phase 1**, $W - 1$ rounds. In round $r$, worker $i$ sends its chunk number $(i - r) \bmod W$ to worker $(i + 1) \bmod W$, which **adds** it to its own copy of that chunk. Afterwards worker $i$ holds the complete sum of chunk $(i + 1) \bmod W$.
# - **Phase 2**, $W - 1$ rounds. In round $r$, worker $i$ sends its chunk $(i + 1 - r) \bmod W$ to worker $(i + 1) \bmod W$, which **replaces** its own copy with it.
#
# All sends in a round happen at the same moment, so collect what is sent before changing anything. `data` has shape `(W, W, c)`: worker, chunk, numbers. Change a copy and return the **average**. Every worker must end with the same numbers.
#
# <details><summary>Hint</summary>
#
# In each round, first build a list `sent = [data[i, chunk].copy() for i in range(W)]`, then loop again to deliver. Divide everything by `W` at the end.
#
# </details>

# %%
def ring_all_reduce(data):
    data = data.copy()
    W = data.shape[0]
    ### BEGIN SOLUTION
    for r in range(W - 1):
        sent = [((i - r) % W, data[i, (i - r) % W].copy()) for i in range(W)]
        for i, (c, values) in enumerate(sent):
            data[(i + 1) % W, c] += values
    for r in range(W - 1):
        sent = [((i + 1 - r) % W, data[i, (i + 1 - r) % W].copy()) for i in range(W)]
        for i, (c, values) in enumerate(sent):
            data[(i + 1) % W, c] = values
    return data / W
    ### END SOLUTION

# %%
for W in [2, 4, 5]:
    data = np.random.default_rng(W).normal(size=(W, W, 3))
    out = ring_all_reduce(data)
    assert np.allclose(out, data.mean(axis=0)[None].repeat(W, 0)), f"with {W} workers, some worker does not hold the average"
W = 8
print("✓ Exercise 4   with 8 workers each one sends", f"{2 * (W - 1) / W:.2f}", "times the size of the gradient, however many workers there are it stays below 2")

# %% [markdown]
# ## Exercise 5 · Fit a power law
#
# Write `fit_power(x, y)`: fit $y = a x^{-b}$ by a straight line through the logarithms and return `(a, b)`.
#
# Then write `needed(x_now, b, shrink)`: by what **factor** must `x` grow so that `y` shrinks to `shrink` times its present value (for example 0.5)?
#
# <details><summary>Hint</summary>
#
# `np.polyfit(np.log(x), np.log(y), 1)` returns slope and intercept. For the second part solve $k^{-b} = s$ for $k$. `x_now` is not needed: that is the point.
#
# </details>

# %%
def fit_power(x, y):
    ### BEGIN SOLUTION
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    return math.exp(intercept), -slope
    ### END SOLUTION

def needed(x_now, b, shrink):
    ### BEGIN SOLUTION
    return shrink ** (-1 / b)
    ### END SOLUTION

# %%
x = np.array([1e3, 1e4, 1e5, 1e6])
a, b = fit_power(x, 5.0 * x ** -0.2)
assert abs(a - 5.0) < 1e-6 and abs(b - 0.2) < 1e-9, f"expected a = 5, b = 0.2, got {a}, {b}"
assert abs(needed(1e3, 1.0, 0.5) - 2) < 1e-9, "with b = 1, halving y takes twice the x"
assert abs(needed(1e9, 0.2, 0.5) - 32) < 1e-6, "with b = 0.2, halving y takes 2^5 = 32 times the x"
print("✓ Exercise 5   with b = 0.05, halving takes", f"{needed(1, 0.05, 0.5):,.0f}", "times as much")

# %% [markdown]
# ## Exercise 6 · The best model size
#
# Take the illustrative loss formula from the lesson page:
#
# $$L(P, N) = 1.8 + \frac{300}{P^{0.3}} + \frac{737}{N^{0.3}}$$
#
# With a budget of $C$ operations and $C = 6PN$, the tokens are fixed once the parameters are chosen. Write `best_size(C)`: try the sizes in `np.logspace(6, 13, 2000)` and return the pair `(P, N)` with the lowest loss.

# %%
def loss(P, N):
    return 1.8 + 300 / P ** 0.3 + 737 / N ** 0.3

def best_size(C):
    ### BEGIN SOLUTION
    P = np.logspace(6, 13, 2000)
    N = C / (6 * P)
    k = int(np.argmin(loss(P, N)))
    return float(P[k]), float(N[k])
    ### END SOLUTION

# %%
for C in [1e20, 1e22, 1e24]:
    P, N = best_size(C)
    print(f"budget {C:.0e}: {P:.2e} parameters, {N:.2e} tokens, ratio {N / P:.1f}, loss {loss(P, N):.3f}")
    assert abs(6 * P * N / C - 1) < 1e-6, "the whole budget should be spent"
    assert 19 < N / P < 21, "for these constants the best ratio is about 20 tokens per parameter"
P1, P2 = best_size(1e22)[0], best_size(1e24)[0]
assert abs(P2 / P1 - 10) < 0.2, "100 times the budget should give 10 times the parameters (and 10 times the tokens)"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** You have money for one run. Your plan says a 3-billion model on 60 billion tokens. You own only 10 billion tokens of good text. What are your options, and what does each one cost you?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** You can train a smaller model on the text you have, which wastes part of the budget and lands near the best size for that amount of data. You can read the text several times, which helps for a few passes and then brings overfitting. Or you can loosen the quality filters or buy more text, which changes what the model learns. The ratio of about twenty tokens per parameter assumes that fresh tokens are free, and here they are not.
# <!-- END SOLUTION -->
#
# **B.** A company wants to serve a model to millions of users for a year. Why might it train a model *smaller* than the best size for the training budget, on more tokens?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The scaling study counts only training cost. Every answer generated later costs operations in proportion to the number of parameters. With heavy use, serving costs exceed training costs, and a smaller model trained for longer gives nearly the same quality at a lower price per answer.
# <!-- END SOLUTION -->
#
# **C.** Loss falls along a clean straight line on log-log axes for five sizes. A colleague extends the line by a factor of 1,000 and announces the loss of a future model. Give two reasons for doubt.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The loss has a floor above zero, so a pure power law must bend somewhere, and five points far from the floor cannot show where. And the line holds under its conditions: the same data source, enough data for each size, a recipe tuned for each size. A model 1,000 times larger may run out of data or need different settings. In addition, a lower loss does not say which abilities the model will have.
# <!-- END SOLUTION -->
