# %% [markdown]
# # Week 34 · Practice: fast inference
#
# Seven exercises, from a formula to a small scheduler.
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
# ## Exercise 1 · Measure a request
#
# You are given the moment a request was sent and the list of moments at which each output token arrived, all in seconds. Return a dictionary with
#
# - `ttft`: the time to first token,
# - `tps`: tokens per second during decoding, that is the number of tokens *after the first* divided by the time between the first and the last token,
# - `total`: the time from sending to the last token.

# %%
def request_metrics(sent, token_times):
    ### BEGIN SOLUTION
    first, last = token_times[0], token_times[-1]
    return {"ttft": first - sent, "tps": (len(token_times) - 1) / (last - first), "total": last - sent}
    ### END SOLUTION

# %%
m = request_metrics(10.0, [10.8, 10.9, 11.0, 11.1, 11.2])
assert math.isclose(m["ttft"], 0.8, abs_tol=1e-9), "time to first token runs from the moment of sending"
assert math.isclose(m["tps"], 10.0, abs_tol=1e-6), "4 tokens in 0.4 seconds after the first is 10 per second; do not count the first token"
assert math.isclose(m["total"], 1.2, abs_tol=1e-9), "total should be 1.2 seconds"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · How many users fit?
#
# Write `max_users(memory_gb, params, layers, kv_heads, head_dim, tokens)`: the number of users, each with a full context of `tokens`, whose KV caches fit next to the weights. Weights and cache both use 2 bytes per number, and 1 GB is $10^9$ bytes. Return 0 if even the weights do not fit.
#
# <details><summary>Hint</summary>
#
# One user needs `2 * layers * kv_heads * head_dim * tokens` numbers. The first 2 is for keys and values. Do not mix it up with the 2 bytes.
#
# </details>

# %%
def max_users(memory_gb, params, layers, kv_heads, head_dim, tokens):
    ### BEGIN SOLUTION
    free = memory_gb * 1e9 - params * 2
    per_user = 2 * layers * kv_heads * head_dim * tokens * 2
    return max(0, int(free // per_user))
    ### END SOLUTION

# %%
assert max_users(24, 7e9, 32, 32, 128, 4096) == 4, "10 GB are free and each user needs about 2.15 GB"
assert max_users(24, 7e9, 32, 8, 128, 4096) == 18, "with 8 key/value heads each user needs a quarter as much"
assert max_users(12, 7e9, 32, 32, 128, 4096) == 0, "the weights alone need 14 GB"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Attention with a cache
#
# Complete `step`. It receives the vector `x` of **one new token**, shape `(1, d)`, and a cache that is either `None` or a pair `(K, V)` with one row per earlier token. Compute the new token's query, key and value, extend the cache, attend over all keys so far (including its own) and return `(output, new_cache)`.

# %%
class CachedAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.W_q, self.W_k, self.W_v = (nn.Linear(d, d, bias=False) for _ in range(3))

    def full(self, x):
        """Causal attention over a whole sequence, for comparison."""
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = q @ k.T / math.sqrt(k.shape[-1])
        hidden = torch.ones_like(scores, dtype=torch.bool).triu(1)
        return torch.softmax(scores.masked_fill(hidden, -math.inf), -1) @ v

    def step(self, x, cache):
        ### BEGIN SOLUTION
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        if cache is not None:
            k, v = torch.cat([cache[0], k]), torch.cat([cache[1], v])
        weights = torch.softmax(q @ k.T / math.sqrt(k.shape[-1]), -1)
        return weights @ v, (k, v)
        ### END SOLUTION

# %%
torch.manual_seed(0)
layer, x = CachedAttention(16), torch.randn(10, 16)
cache, outs = None, []
for t in range(10):
    out, cache = layer.step(x[t:t + 1], cache)
    assert out.shape == (1, 16), "one new token in, one output row out"
    assert cache[0].shape == (t + 1, 16), f"after {t + 1} tokens the cache should hold {t + 1} keys"
    outs.append(out)
assert torch.allclose(torch.cat(outs), layer.full(x), atol=1e-6), "cached and full attention should agree"
print("✓ Exercise 3   no mask was needed: future tokens are not in the cache yet")

# %% [markdown]
# ## Exercise 4 · Left padding
#
# Write `left_pad(prompts, pad_id)` for a list of token lists of different lengths. Return three tensors of shape `(batch, longest)`:
#
# - `ids`, padded on the left with `pad_id`,
# - `real`, True where there is a real token,
# - `positions`, counting real tokens from 0 (use 0 at padded places).
#
# <details><summary>Hint</summary>
#
# `real.long().cumsum(1) - 1` counts 0, 1, 2, … along the real tokens. `clamp(min=0)` takes care of the padding.
#
# </details>

# %%
def left_pad(prompts, pad_id):
    ### BEGIN SOLUTION
    longest = max(len(p) for p in prompts)
    ids = torch.tensor([[pad_id] * (longest - len(p)) + list(p) for p in prompts])
    real = torch.tensor([[False] * (longest - len(p)) + [True] * len(p) for p in prompts])
    positions = (real.long().cumsum(1) - 1).clamp(min=0)
    return ids, real, positions
    ### END SOLUTION

# %%
ids, real, positions = left_pad([[5, 6, 7], [8]], pad_id=0)
assert ids.tolist() == [[5, 6, 7], [0, 0, 8]], "pad on the left, so that every row ends with its last real token"
assert real.tolist() == [[True, True, True], [False, False, True]], "mark the real tokens"
assert positions.tolist() == [[0, 1, 2], [0, 0, 0]], "the only token of the second prompt is at position 0"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · The accept rule, exactly
#
# No sampling this time: compute the output distribution of speculative decoding for one position **exactly**. The draft proposes token $x$ with probability $q(x)$. It is accepted with probability $\min(1, p(x)/q(x))$. If it is rejected, the replacement is drawn from $\max(0, p - q)$, normalized.
#
# Return `(output, acceptance)`: the probability of each token being emitted, and the total probability of acceptance. You may assume that `q` has no zeros.
#
# <details><summary>Hint</summary>
#
# A token can be emitted in two ways: proposed and accepted, or drawn as the replacement after a rejection. Add the two probabilities. If the acceptance is 1 there is no rejection, so avoid dividing by zero.
#
# </details>

# %%
def speculative_distribution(p, q):
    ### BEGIN SOLUTION
    accepted = q * np.minimum(1.0, p / q)
    acceptance = accepted.sum()
    left = np.maximum(p - q, 0)
    if left.sum() == 0:
        return accepted, acceptance
    return accepted + (1 - acceptance) * left / left.sum(), acceptance
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
for _ in range(100):
    p, q = rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6))
    out, acc = speculative_distribution(p, q)
    assert np.allclose(out, p), "whatever the draft, the output distribution must equal the target p"
    assert np.isclose(acc, np.minimum(p, q).sum()), "the acceptance probability is the overlap of p and q"
out, acc = speculative_distribution(p, p)
assert np.allclose(out, p) and np.isclose(acc, 1.0), "a perfect draft is always accepted"
print("✓ Exercise 5   exact for 100 random pairs of distributions")

# %% [markdown]
# ## Exercise 6 · Choose the draft length
#
# One pass of the target takes 1 unit of time and one draft token takes `c` units. With draft length `k` and acceptance probability `a` (independent for each token), one round takes `1 + k * c` units and yields $1 + a + a^2 + \dots + a^k$ tokens on average.
#
# Write `best_draft_length(a, c, k_max)` returning `(k, speedup)`: the length between 0 and `k_max` with the most tokens per unit of time, and that rate. (With `k = 0` the rate is 1: plain decoding.)

# %%
def best_draft_length(a, c, k_max=12):
    ### BEGIN SOLUTION
    rates = [sum(a ** i for i in range(k + 1)) / (1 + k * c) for k in range(k_max + 1)]
    best = int(np.argmax(rates))
    return best, rates[best]
    ### END SOLUTION

# %%
k_good, s_good = best_draft_length(0.9, 0.05)
k_poor, s_poor = best_draft_length(0.5, 0.05)
k_bad, s_bad = best_draft_length(0.1, 0.3)
print(f"a=0.9, c=0.05: draft {k_good}, speedup {s_good:.2f}   a=0.5, c=0.05: draft {k_poor}, speedup {s_poor:.2f}   a=0.1, c=0.3: draft {k_bad}, speedup {s_bad:.2f}")
assert k_good > k_poor > 0, "a better draft model deserves longer drafts"
assert k_bad == 0 and s_bad == 1.0, "a poor and expensive draft is worse than no draft"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · A continuous batching scheduler
#
# All requests are waiting at time 0, in order. `lengths[i]` is the number of tokens request `i` will generate, and there are `slots` places in the batch. In every step each running request produces one token. A request that finishes leaves, and its place can be used **from the next step on**.
#
# Return a list with the step number at which each request finishes. The first step is step 1.
#
# <details><summary>Hint</summary>
#
# Keep a dictionary `running` from request number to tokens left. In a loop: fill free slots from the queue, advance the step counter, take one token off every running request, and remove those that reach zero.
#
# </details>

# %%
def continuous_batching(lengths, slots):
    ### BEGIN SOLUTION
    waiting, running, finish, step = list(range(len(lengths))), {}, [0] * len(lengths), 0
    while waiting or running:
        while waiting and len(running) < slots:
            r = waiting.pop(0)
            running[r] = lengths[r]
        step += 1
        for r in list(running):
            running[r] -= 1
            if running[r] == 0:
                finish[r] = step
                del running[r]
    return finish
    ### END SOLUTION

def static_batching(lengths, slots):
    """For comparison: a new batch starts only when the whole previous one is done."""
    finish, start = [], 0
    for i in range(0, len(lengths), slots):
        group = lengths[i:i + slots]
        finish += [start + n for n in group]
        start += max(group)
    return finish

# %%
assert continuous_batching([3, 1, 2], 2) == [3, 1, 3], "request 2 takes over the slot of request 1 in step 2"
assert continuous_batching([5, 5], 1) == [5, 10], "with one slot, requests run one after another"
lengths = np.random.default_rng(1).geometric(1 / 30, 64).tolist()
c, s = continuous_batching(lengths, 8), static_batching(lengths, 8)
print(f"last request done: continuous {max(c)}, static {max(s)}    mean finish: continuous {np.mean(c):.0f}, static {np.mean(s):.0f}")
assert max(c) < max(s) and np.mean(c) < np.mean(s), "continuous batching should finish earlier on this mix"
assert max(c) >= sum(lengths) / 8, "no schedule can beat total work divided by slots"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A chat product feels slow. The time to first token is 3 seconds, and after that the text arrives faster than anyone can read. Which phase is the problem, and which of this week's techniques would *not* help?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The problem is before the first token: waiting in the queue, or prefill of a long prompt. Speculative decoding speeds up decoding, which is already fast enough, so it would not help. Better candidates are shorter prompts, reusing the cache of a shared prompt prefix, and scheduling that admits new requests sooner.
# <!-- END SOLUTION -->
#
# **B.** Why does speculative decoding speed up a single request on a GPU, although the total number of multiplications goes *up*?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Decoding one token at a time is limited by reading all the weights from memory for each token, and leaves most of the arithmetic units idle. Checking five tokens in one pass reads the weights once. The extra multiplications, including those for rejected tokens, use capacity that was idle. On a server that is already full of batched requests that idle capacity is gone, and the gain shrinks or disappears.
# <!-- END SOLUTION -->
#
# **C.** Which of these can change the text a user receives (with the same random numbers and exact arithmetic): a KV cache, tiled attention, a forgotten padding mask?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Only the forgotten mask. The cache and the tiles compute the same mathematical result in a different order. Without the mask, short prompts attend to padding tokens that are not part of their text, which is a different computation. In practice, floating point rounding makes even the exact methods differ in the last digits, and once in a while that flips a very close choice.
# <!-- END SOLUTION -->
