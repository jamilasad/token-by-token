# %% [markdown]
# # Week 35 · Practice: long context and alternatives
#
# Seven exercises: counting, masking, reordering a multiplication, holding on to a memory, and one round of a diffusion decoder.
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
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Count the pairs
#
# Write `pairs_scored(n, w=None)`: the number of (asking token, attended token) pairs in one causal attention head for `n` tokens. With `w=None` every token sees itself and everything before it. Otherwise it sees itself and at most `w - 1` tokens before it. Use formulas and no loops, because `n` may be a million.
#
# <details><summary>Hint</summary>
#
# The full count is $1 + 2 + \dots + n$. For the window, the first $w$ tokens see $1, 2, \dots, w$ tokens and all the others see exactly $w$. Take care when `w` is larger than `n`.
#
# </details>

# %%
def pairs_scored(n, w=None):
    ### BEGIN SOLUTION
    w = n if w is None else min(w, n)
    return w * (w + 1) // 2 + (n - w) * w
    ### END SOLUTION

# %%
assert pairs_scored(4) == 10, "1 + 2 + 3 + 4 = 10"
assert pairs_scored(8, 3) == 21, "1 + 2 + 3 + 3 + 3 + 3 + 3 + 3 = 21"
assert pairs_scored(5, 100) == pairs_scored(5), "a window longer than the text is no restriction"
ratio = pairs_scored(1_000_000) / pairs_scored(1_000_000, 4096)
print(f"one million tokens: full attention scores {ratio:.0f} times as many pairs as a window of 4,096")
assert 120 < ratio < 125, "check the formula for large n"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · A window with global tokens
#
# Write `sparse_mask(n, w, global_tokens)`, an `(n, n)` boolean tensor where entry `[i, j]` is True if token `i` may attend to token `j`:
#
# - never into the future (`j > i` is False),
# - always inside the window (`i - j < w`),
# - and always if `j` is in the list `global_tokens` (unless it is in the future).

# %%
def sparse_mask(n, w, global_tokens=()):
    ### BEGIN SOLUTION
    i, j = torch.arange(n)[:, None], torch.arange(n)[None, :]
    is_global = torch.zeros(n, dtype=torch.bool)
    is_global[list(global_tokens)] = True
    return (j <= i) & ((i - j < w) | is_global[None, :])
    ### END SOLUTION

# %%
m = sparse_mask(5, 2)
assert m.shape == (5, 5) and m.dtype == torch.bool, "return a boolean n x n tensor"
assert m.int().tolist() == [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]], "the plain window is wrong"
g = sparse_mask(6, 2, [0, 3])
assert g[5].int().tolist() == [1, 0, 0, 1, 1, 1], "token 5 should see tokens 4 and 5 and the global tokens 0 and 3"
assert not g[2, 3], "a global token must still not be visible from the past"
assert all(sparse_mask(50, w).sum().item() == pairs_scored(50, w) for w in (1, 7, 50)), "the count should match exercise 1"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · How many layers to hear the beginning?
#
# With window `w`, information travels at most `w - 1` tokens per layer. Write `layers_needed(n, w)`: the smallest number of windowed layers after which the last of `n` tokens can be influenced by the first.

# %%
def layers_needed(n, w):
    ### BEGIN SOLUTION
    return math.ceil((n - 1) / (w - 1))
    ### END SOLUTION

# %%
def can_hear(n, w, layers):
    influence = torch.eye(n)
    for _ in range(layers):
        influence = ((sparse_mask(n, w).float() @ influence) > 0).float()
    return bool(influence[-1, 0])

for n, w in [(10, 4), (11, 4), (64, 4), (30, 30), (50, 2)]:
    L = layers_needed(n, w)
    assert can_hear(n, w, L), f"{L} layers are not enough for n={n}, w={w}"
    assert not can_hear(n, w, L - 1), f"fewer than {L} layers would do for n={n}, w={w}"
print("✓ Exercise 3   100,000 tokens with a window of 4,096 need", layers_needed(100_000, 4096), "layers")

# %% [markdown]
# ## Exercise 4 · Linear attention, one token at a time
#
# With positive features $\phi$, causal linear attention can be computed with a running state: a matrix $A = \sum_j \phi(k_j)^\top v_j$ and a vector $b = \sum_j \phi(k_j)$. Write `step(A, b, q, k, v)`, which receives the state and the **already transformed** features `q`, `k` (vectors of size `m`) and the value `v` (size `d`) of a new token. Update the state first, then return `(A, b, output)` with
#
# $$\text{output} = \frac{q A}{q \cdot b}.$$

# %%
def step(A, b, q, k, v):
    ### BEGIN SOLUTION
    A = A + torch.outer(k, v)
    b = b + k
    return A, b, q @ A / (q @ b)
    ### END SOLUTION

# %%
phi = lambda x: F.elu(x) + 1
Q, K, V = phi(torch.randn(40, 8)), phi(torch.randn(40, 8)), torch.randn(40, 5)
scores = (Q @ K.T).tril()
reference = scores @ V / scores.sum(1, keepdim=True)
A, b, outs = torch.zeros(8, 5), torch.zeros(8), []
for t in range(40):
    A, b, out = step(A, b, Q[t], K[t], V[t])
    outs.append(out)
assert A.shape == (8, 5) and b.shape == (8,), "the state must keep its size"
assert torch.allclose(torch.stack(outs), reference, atol=1e-5), "should equal the n x n computation: is the new token included in the state before you read it?"
print("✓ Exercise 4   same result, and the state never grows")

# %% [markdown]
# ## Exercise 5 · Fit the exponent
#
# If `cost = c * n**p`, then `log(cost) = log(c) + p * log(n)`. Write `fit_power(ns, costs)` returning `(p, c)` by fitting a straight line to the logarithms.
#
# <details><summary>Hint</summary>
#
# `np.polyfit(x, y, 1)` returns the slope and the intercept of the best line. The intercept is `log(c)`.
#
# </details>

# %%
def fit_power(ns, costs):
    ### BEGIN SOLUTION
    p, log_c = np.polyfit(np.log(ns), np.log(costs), 1)
    return p, math.exp(log_c)
    ### END SOLUTION

# %%
ns = np.array([100, 200, 400, 800])
p, c = fit_power(ns, 0.5 * ns ** 2.0)
assert np.isclose(p, 2) and np.isclose(c, 0.5), "a perfect square law should give exponent 2 and factor 0.5"
big = np.array([2 ** e for e in range(13, 20)])
p_full, _ = fit_power(big, [pairs_scored(int(n)) for n in big])
p_window, _ = fit_power(big, [pairs_scored(int(n), 512) for n in big])
print(f"exponent of the pair count: full {p_full:.3f}, window {p_window:.3f}")
assert abs(p_full - 2) < 0.01 and abs(p_window - 1) < 0.02, "expected about 2 and about 1"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · A gate that holds on
#
# A state `h` starts at 0 and is updated for every token by `h = a * h + (1 - a) * u`, where `u` is the token's value and `a` its keep factor. Write `run(values, keep)` for two lists of the same length, returning the final state.
#
# Then write `selective_keep(marks, hold)`: the list of keep factors that writes a marked token completely (`a = 0`) and keeps the state with factor `hold` at every unmarked token.

# %%
def run(values, keep):
    ### BEGIN SOLUTION
    h = 0.0
    for u, a in zip(values, keep):
        h = a * h + (1 - a) * u
    return h
    ### END SOLUTION

def selective_keep(marks, hold):
    ### BEGIN SOLUTION
    return [0.0 if m else hold for m in marks]
    ### END SOLUTION

# %%
assert np.isclose(run([1.0, 0.0], [0.5, 0.5]), 0.25), "0 -> 0.5 -> 0.25"
rng = np.random.default_rng(0)
values = rng.normal(0, 1, 300)
marks = [i == 20 for i in range(300)]
values[20] = 5.0                                             # the value to remember, 279 tokens before the end
fixed = run(values, [0.9] * 300)
held = run(values, selective_keep(marks, 1.0))
leaky = run(values, selective_keep(marks, 0.99))
print(f"value to remember 5.0   fixed decay {fixed:.2f}   gate, hold 1.0: {held:.2f}   gate, hold 0.99: {leaky:.2f}")
assert np.isclose(held, 5.0), "with hold = 1 the marked value should survive untouched"
assert abs(fixed - 5) > 3 and abs(leaky - 5) > 3, "0.99 per token is not enough over 279 tokens: 0.99 ** 279 is about 0.06"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · One round of a masked diffusion decoder
#
# You are given, for one sentence:
#
# - `tokens`: a list of token ids, where `-1` means "still hidden",
# - `guess`: a proposed id for every position,
# - `confidence`: the model's probability for each proposal,
# - `n_reveal`: how many hidden positions to fill in this round.
#
# Return a new list in which the `n_reveal` hidden positions with the highest confidence are filled with their guesses. Positions that are already visible never change. If fewer than `n_reveal` are hidden, fill all of them.

# %%
def reveal(tokens, guess, confidence, n_reveal):
    ### BEGIN SOLUTION
    hidden = [i for i, t in enumerate(tokens) if t == -1]
    chosen = sorted(hidden, key=lambda i: -confidence[i])[:n_reveal]
    return [guess[i] if i in chosen else t for i, t in enumerate(tokens)]
    ### END SOLUTION

# %%
start = [-1, 7, -1, -1]
out = reveal(start, [1, 2, 3, 4], [0.2, 0.99, 0.9, 0.5], 1)
assert out == [-1, 7, 3, -1], "only the most confident HIDDEN position should be filled, and visible tokens must stay"
assert start == [-1, 7, -1, -1], "do not modify the input list"
assert reveal(out, [1, 2, 9, 4], [0.2, 0.9, 0.9, 0.5], 5) == [1, 7, 3, 4], "fill everything that is left"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A model accepts one million tokens. A colleague concludes that it no longer matters what you put in the prompt: send everything. Give two reasons to be careful.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Accepting a length says nothing about how reliably the model uses what is in it. Quality on long inputs has to be measured, and has been reported to vary with the position of the relevant passage and with the amount of distracting text. The second reason is cost: every token in the prompt has to be processed and cached, so time to first token, memory and price all grow, whether or not the token was useful.
# <!-- END SOLUTION -->
#
# **B.** Why can a model with a running state of fixed size not replace attention for the task "repeat this list of 10,000 random numbers"?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The state holds a fixed amount of information, however long the input is. Random numbers cannot be compressed, so beyond some length the state cannot contain them all and something must be lost. Attention keeps the keys and values of all tokens and can go back to any of them, and pays for that with a memory that grows with the text.
# <!-- END SOLUTION -->
#
# **C.** In the lesson notebook, one round of filling in gave mixed topics, although the model had learned the topics well. Why?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** In one round, all positions are sampled at the same moment, each from its own correct distribution given an entirely hidden sentence. Each position picks a topic without knowing what the others picked. The model knows that the words depend on each other, but that knowledge can only act through words that are already visible, which takes further rounds.
# <!-- END SOLUTION -->
