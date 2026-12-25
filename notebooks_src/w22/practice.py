# %% [markdown]
# # Week 22 · Practice: decoding
#
# Seven exercises. You write each sampler as a function over logits, then beam search, then the key-value cache.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
logits = torch.tensor([1.2, 3.0, -1.0, 2.4, 0.2, 2.2, -2.5, 1.5])       # note: not sorted
NEG = float("-inf")

# %% [markdown]
# ## Exercise 1 · Temperature, including zero
#
# Write `probabilities(logits, T)`. For `T > 0`, divide by `T` and apply softmax. For `T == 0`, return a one-hot vector: probability 1 on the largest logit.

# %%
def probabilities(logits, T):
    ### BEGIN SOLUTION
    if T == 0:
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return torch.softmax(logits / T, dim=-1)
    ### END SOLUTION

# %%
assert torch.allclose(probabilities(logits, 1.0), torch.softmax(logits, -1)), "T = 1 should be plain softmax"
assert probabilities(logits, 0).tolist() == [0, 1, 0, 0, 0, 0, 0, 0], "T = 0 should put everything on the largest logit"
assert probabilities(logits, 0.5).max() > probabilities(logits, 1.0).max() > probabilities(logits, 2.0).max(), "a lower temperature should sharpen the distribution"
assert torch.allclose(probabilities(logits, 1000.0), torch.full((8,), 1 / 8), atol=2e-3), "a very high temperature should approach the uniform distribution"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Top-k
#
# Write `top_k(logits, k)`: return logits in which everything except the `k` largest is minus infinity. The order of the vocabulary must not change.
#
# <details><summary>Hint</summary>
#
# `logits.topk(k).values[-1]` is the smallest logit that survives.
#
# </details>

# %%
def top_k(logits, k):
    ### BEGIN SOLUTION
    smallest = logits.topk(min(k, len(logits))).values[-1]
    return logits.masked_fill(logits < smallest, NEG)
    ### END SOLUTION

# %%
out = top_k(logits, 3)
assert torch.isfinite(out).nonzero().flatten().tolist() == [1, 3, 5], "the three largest logits sit at positions 1, 3 and 5"
assert torch.equal(out[[1, 3, 5]], logits[[1, 3, 5]]), "surviving logits should not change"
assert torch.equal(top_k(logits, 50), logits), "k larger than the vocabulary should keep everything"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Nucleus sampling
#
# Write `top_p(logits, p)`: keep the smallest set of most probable tokens whose total probability reaches `p`. The token that crosses the line is kept, so at least one token always survives.
#
# <details><summary>Hint</summary>
#
# Sort in descending order and compute the running total of the probabilities. A token is dropped when the total **before** it, `cumsum - prob`, is already `>= p`. Then put the result back in the original order: `torch.empty_like(logits).scatter(-1, order, sorted_logits)`.
#
# </details>

# %%
def top_p(logits, p):
    ### BEGIN SOLUTION
    sorted_logits, order = logits.sort(descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    before = probs.cumsum(-1) - probs
    sorted_logits = sorted_logits.masked_fill(before >= p, NEG)
    return torch.empty_like(logits).scatter(-1, order, sorted_logits)
    ### END SOLUTION

# %%
print("sorted probabilities:", [round(v, 3) for v in torch.softmax(logits, -1).sort(descending=True).values.tolist()])
kept = lambda l: torch.isfinite(l).nonzero().flatten().tolist()
assert kept(top_p(logits, 0.8)) == [1, 3, 5], "0.405 + 0.222 = 0.627 is not enough for 0.8, so the third token is needed"
assert kept(top_p(logits, 0.6)) == [1, 3], "two tokens reach 0.6: keep the one that crosses the line"
assert kept(top_p(logits, 0.01)) == [1], "at least one token should always survive"
assert kept(top_p(logits, 1.0)) == list(range(8)), "p = 1 should keep everything"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · A frequency penalty
#
# Write `frequency_penalty(logits, previous, alpha)`: subtract `alpha` times the number of times each token id occurs in the list `previous`.
#
# Then use it: `greedy_text(next_logits, start, n, alpha)` writes `n` tokens greedily, starting from the token `start` and penalizing everything written so far, the start token included. `next_logits` is a table with one row of logits per current token.

# %%
def frequency_penalty(logits, previous, alpha):
    ### BEGIN SOLUTION
    return logits - alpha * torch.bincount(torch.tensor(previous, dtype=torch.long), minlength=len(logits))
    ### END SOLUTION

def greedy_text(next_logits, start, n, alpha):
    ### BEGIN SOLUTION
    out = [start]
    for _ in range(n):
        out.append(frequency_penalty(next_logits[out[-1]], out, alpha).argmax().item())
    return out
    ### END SOLUTION

# %%
assert torch.allclose(frequency_penalty(torch.zeros(4), [1, 1, 3], 0.5), torch.tensor([0.0, -1.0, 0.0, -0.5])), "token 1 appeared twice, token 3 once"
assert torch.equal(frequency_penalty(logits, [], 0.5), logits), "nothing written yet: nothing to penalize"
table = torch.tensor([[0., 3., 2., 1.], [3., 0., 2., 1.], [1., 2., 0., 3.], [2., 1., 3., 0.]])
assert greedy_text(table, 0, 6, alpha=0.0) == [0, 1, 0, 1, 0, 1, 0], "without a penalty this model loops between 0 and 1"
free = greedy_text(table, 0, 6, alpha=1.0)
print("with a penalty:", free)
assert len(set(free)) == 4, "with alpha = 1 the text should visit all four tokens"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Beam search
#
# Write `beam_search(log_probs, start, steps, B)`. `log_probs[a, b]` is the log-probability of token `b` after token `a`. Every sequence has exactly `steps` tokens after the start (there is no end token). Return the best sequence found (a list, start included) and its total log-probability.
#
# <details><summary>Hint</summary>
#
# Keep a list of `(tokens, score)` pairs, at first `[([start], 0.0)]`. At each step build all extensions of all beams, sort them by score, and keep the best `B`.
#
# </details>

# %%
def beam_search(log_probs, start, steps, B):
    ### BEGIN SOLUTION
    beams = [([start], 0.0)]
    for _ in range(steps):
        candidates = [(tokens + [j], score + log_probs[tokens[-1], j].item())
                      for tokens, score in beams for j in range(log_probs.shape[1])]
        beams = sorted(candidates, key=lambda c: -c[1])[:B]
    return beams[0]
    ### END SOLUTION

# %%
# After token 0 the favorite is 1, but everything after 1 is uncertain. Token 2 is a little less likely and leads to a sure thing.
P = torch.tensor([[0.02, 0.50, 0.46, 0.02], [0.25, 0.25, 0.25, 0.25], [0.01, 0.01, 0.01, 0.97], [0.25, 0.25, 0.25, 0.25]])
greedy_path, greedy_score = beam_search(P.log(), 0, 2, B=1)
beam_path, beam_score = beam_search(P.log(), 0, 2, B=2)
print(f"B = 1: {greedy_path}  probability {math.exp(greedy_score):.3f}     B = 2: {beam_path}  probability {math.exp(beam_score):.3f}")
assert greedy_path[1] == 1, "with one beam this is greedy decoding, which starts with token 1"
assert beam_path == [0, 2, 3] and abs(math.exp(beam_score) - 0.46 * 0.97) < 1e-4, "two beams should find the path through token 2"
R = torch.softmax(torch.randn(5, 5, generator=torch.Generator().manual_seed(1)) * 2, -1).log()
import itertools
exact = max(sum(R[a, b].item() for a, b in zip((0,) + s, s)) for s in itertools.product(range(5), repeat=4))
assert abs(beam_search(R, 0, 4, B=125)[1] - exact) < 1e-4, "with enough beams the search is exhaustive and should find the true best"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · The key-value cache
#
# Write the forward pass of one attention layer with a cache.
#
# - `x` has shape `(B, T, d)`: the whole prompt on the first call, one new token afterwards.
# - `cache` is `None` on the first call. Later it is the pair `(k, v)` returned by the previous call.
# - Return the output and the new cache, which holds the keys and values of **all** tokens so far.
#
# <details><summary>Hint</summary>
#
# Compute `q`, `k`, `v` for the tokens in `x` only. If there is a cache, put the old keys and values in front of the new ones with `torch.cat([...], dim=1)`. A causal mask is needed only when there is no cache.
#
# </details>

# %%
class CachedAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))

    def forward(self, x, cache=None):
        ### BEGIN SOLUTION
        q, k, v = self.q(x), self.k(x), self.v(x)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=1)
            v = torch.cat([cache[1], v], dim=1)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        return z, (k, v)
        ### END SOLUTION

# %%
torch.manual_seed(0)
layer = CachedAttention(16)
x = torch.randn(2, 9, 16)
full, _ = layer(x)
z, cache = layer(x[:, :4])
pieces = [z]
for t in range(4, 9):
    z, cache = layer(x[:, t:t + 1], cache)
    assert z.shape == (2, 1, 16), "a call with one new token should return one output"
    pieces.append(z)
assert cache[0].shape == (2, 9, 16), f"the cache should hold 9 keys at the end, it has shape {tuple(cache[0].shape)}"
assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-6), "the cached outputs should equal the outputs of one full pass"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Work and memory
#
# Two functions, no neural network.
#
# - `attention_scores(prompt, new, cached)`: how many attention scores one head in one layer computes in order to generate `new` tokens after a prompt of `prompt` tokens. Count full square tables, as our code computes them. Without a cache, call number `i` (from 0) processes `prompt + i` tokens. With a cache, call 0 processes the prompt, and each later call has one query against all keys so far, itself included.
# - `cache_gigabytes(layers, d, tokens, bytes_per_number)`: the size of the cache for one text, in units of $10^9$ bytes. Each layer stores a key and a value of size `d` per token.

# %%
def attention_scores(prompt, new, cached):
    ### BEGIN SOLUTION
    if not cached:
        return sum((prompt + i) ** 2 for i in range(new))
    return prompt ** 2 + sum(prompt + i for i in range(1, new))
    ### END SOLUTION

def cache_gigabytes(layers, d, tokens, bytes_per_number=2):
    ### BEGIN SOLUTION
    return 2 * layers * d * tokens * bytes_per_number / 1e9
    ### END SOLUTION

# %%
assert attention_scores(3, 1, False) == attention_scores(3, 1, True) == 9, "the first call is the same with and without a cache"
assert attention_scores(3, 3, False) == 9 + 16 + 25, "without a cache, every call computes a full square"
assert attention_scores(3, 3, True) == 9 + 4 + 5, "with a cache, each later call computes one row"
assert abs(cache_gigabytes(32, 4096, 8000) - 4.194304) < 1e-9, "two vectors per token and layer"
a, b = attention_scores(1000, 1000, False), attention_scores(1000, 1000, True)
print(f"1,000 new tokens after a prompt of 1,000: {a:,} scores without a cache, {b:,} with ({a / b:.0f} times fewer)")
print(f"cache for 32 layers, width 4,096, 8,000 tokens: {cache_gigabytes(32, 4096, 8000):.1f} GB")
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** You run a service that extracts dates and amounts from invoices. Which decoding settings do you choose, and why? What would you change for a tool that suggests names for a new product?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** For extraction there is one right answer per field, so use greedy decoding or a temperature near 0: variety can only add errors, and repeatable output is easier to test. For name suggestions variety is the product. Use a temperature around 1 with top-p to cut off the worst of the tail, and draw several samples.
# <!-- END SOLUTION -->
#
# **B.** Why does the key-value cache give exactly the same result in a decoder, and why would it not work in an encoder without a causal mask?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** With a causal mask, the vectors of earlier tokens depend only on tokens before them, so adding a token at the end changes none of their keys and values, in any layer. In an encoder every token also attends to later ones. A new token would change the vectors of all earlier tokens after the first layer, and the stored keys and values would be out of date.
# <!-- END SOLUTION -->
#
# **C.** A colleague sets temperature 1.5 and top-p 0.95 and complains about odd words. Which of the two would you lower first?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The temperature. At 1.5 the distribution is flattened before top-p is applied, so the unlikely tail holds much more probability and many more words fit inside the 0.95. Going back to a temperature of 1 or below shrinks the tail and the nucleus together. If odd words remain, lower top-p as well.
# <!-- END SOLUTION -->
