# %% [markdown]
# # Week 26 · Practice: architectures
#
# Seven exercises: two training objectives, four parts of a current block, and a router.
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
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Mask tokens the BERT way
#
# You are given token ids `x` of shape `(batch, T)` and three random tensors of the same shape:
#
# - `pick` (True or False): the positions chosen for prediction,
# - `u` (numbers in 0 to 1): what to do at a chosen position. Below 0.8: replace by `mask_id`. From 0.8 to below 0.9: replace by the token in `rand_ids`. Otherwise: keep the original token.
# - `rand_ids`: random token ids.
#
# Return `(inputs, targets)`. Targets hold the original token at **every chosen** position, including those left unchanged, and `-100` everywhere else.
#
# <details><summary>Hint</summary>
#
# `torch.where(condition, a, b)` picks elementwise. Build the condition with `&`.
#
# </details>

# %%
def bert_mask(x, pick, u, rand_ids, mask_id):
    ### BEGIN SOLUTION
    inputs = torch.where(pick & (u < 0.8), torch.full_like(x, mask_id), x)
    inputs = torch.where(pick & (u >= 0.8) & (u < 0.9), rand_ids, inputs)
    targets = torch.where(pick, x, torch.full_like(x, -100))
    return inputs, targets
    ### END SOLUTION

# %%
x = torch.tensor([[11, 12, 13, 14, 15]])
pick = torch.tensor([[True, True, True, False, False]]); u = torch.tensor([[0.1, 0.85, 0.95, 0.1, 0.85]])
inp, tgt = bert_mask(x, pick, u, torch.full_like(x, 77), mask_id=99)
assert inp.tolist() == [[99, 77, 13, 14, 15]], f"inputs are wrong: {inp.tolist()}"
assert tgt.tolist() == [[11, 12, 13, -100, -100]], f"targets are wrong: {tgt.tolist()} (the unchanged chosen token must also be predicted)"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Span corruption, the T5 way
#
# An encoder-decoder can be trained to restore missing *spans*. Write `corrupt(tokens, spans)` for a list of words and a list of non-overlapping spans `(start, end)` in order (`end` is not included).
#
# - The input is the text with span number `i` replaced by one marker `<i>`.
# - The target lists, for each span, its marker followed by the missing words, and ends with one more marker `<n>`, where `n` is the number of spans.

# %%
def corrupt(tokens, spans):
    ### BEGIN SOLUTION
    source, target, at = [], [], 0
    for i, (a, b) in enumerate(spans):
        source += tokens[at:a] + [f"<{i}>"]
        target += [f"<{i}>"] + tokens[a:b]
        at = b
    return source + tokens[at:], target + [f"<{len(spans)}>"]
    ### END SOLUTION

# %%
words = "the ferry leaves the island at noon every day".split()
src, tgt = corrupt(words, [(1, 3), (6, 7)])
assert src == "the <0> the island at <1> every day".split(), f"got {src}"
assert tgt == "<0> ferry leaves <1> noon <2>".split(), f"got {tgt}"
assert corrupt(words, []) == (words, ["<0>"]), "with no spans the text is unchanged"
print("✓ Exercise 2  ", " ".join(src), " -> ", " ".join(tgt))

# %% [markdown]
# ## Exercise 3 · RMSNorm
#
# Write the module: a gain vector `gain` that starts at ones, and `forward` that divides by the root mean square of the last axis, with `eps` added inside the root. It must work for any number of leading axes.

# %%
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        ### BEGIN SOLUTION
        self.gain = nn.Parameter(torch.ones(d))
        self.eps = eps
        ### END SOLUTION
    def forward(self, x):
        ### BEGIN SOLUTION
        return self.gain * x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        ### END SOLUTION

# %%
norm, x = RMSNorm(16), torch.randn(2, 5, 16) * 7 + 3
y = norm(x)
assert sum(p.numel() for p in norm.parameters()) == 16, "only a gain, no bias"
assert torch.allclose(y.pow(2).mean(-1), torch.ones(2, 5), atol=1e-4), "the root mean square of every output vector should be 1"
assert torch.allclose(norm(100 * x), y, atol=1e-4), "scaling the input should change nothing"
assert not torch.allclose(y.mean(-1), torch.zeros(2, 5), atol=1e-2), "RMSNorm must not subtract the mean"
c = x - x.mean(-1, keepdim=True)
assert torch.allclose(norm(c), F.layer_norm(c, (16,)), atol=1e-3), "on centered input it should agree with layer norm"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · SwiGLU at equal size
#
# Write `swiglu_hidden(d, multiple)`: the hidden width $\frac{8}{3} d$, rounded **up** to a multiple of `multiple` (hardware likes round sizes). Then complete the module with three bias-free layers `w1`, `w2`, `w3` computing `w3(silu(w1 x) * (w2 x))`.

# %%
def swiglu_hidden(d, multiple):
    ### BEGIN SOLUTION
    return multiple * math.ceil(8 * d / 3 / multiple)
    ### END SOLUTION

class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        ### BEGIN SOLUTION
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)
        ### END SOLUTION
    def forward(self, x):
        ### BEGIN SOLUTION
        return self.w3(F.silu(self.w1(x)) * self.w2(x))
        ### END SOLUTION

# %%
assert swiglu_hidden(4096, 256) == 11008, f"expected 11008, got {swiglu_hidden(4096, 256)}"
assert swiglu_hidden(768, 1) == 2048
ffn = SwiGLU(48, swiglu_hidden(48, 1)); n = sum(p.numel() for p in ffn.parameters())
assert n == 8 * 48 * 48, f"with hidden = 8d/3 the count should be 8 d^2 = {8 * 48 * 48}, got {n}"
x = torch.randn(3, 48)
assert torch.allclose(ffn(x), (F.silu(x @ ffn.w1.weight.T) * (x @ ffn.w2.weight.T)) @ ffn.w3.weight.T, atol=1e-5)
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Grouped-query attention
#
# `q` has shape `(B, H, T, dh)`. `k` and `v` have shape `(B, G, T, dh)`, where `H` is a multiple of `G`. Query heads `0 … H/G - 1` use group 0, the next `H/G` use group 1, and so on. Return the causal attention output of shape `(B, H, T, dh)`.
#
# <details><summary>Hint</summary>
#
# `k.repeat_interleave(H // G, dim=1)` repeats each group in place: 0, 0, 1, 1. (`k.repeat` would give 0, 1, 0, 1, which pairs heads with the wrong group.) Then call `F.scaled_dot_product_attention(..., is_causal=True)`.
#
# </details>

# %%
def grouped_attention(q, k, v):
    ### BEGIN SOLUTION
    share = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(share, dim=1), v.repeat_interleave(share, dim=1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ### END SOLUTION

# %%
q, k, v = torch.randn(2, 8, 5, 4), torch.randn(2, 8, 5, 4), torch.randn(2, 8, 5, 4)
assert torch.allclose(grouped_attention(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True)), "groups = heads must be ordinary attention"
k2, v2 = k[:, :2], v[:, :2]
out = grouped_attention(q, k2, v2)
assert out.shape == (2, 8, 5, 4), f"wrong shape {tuple(out.shape)}"
for h in range(8):
    ref = F.scaled_dot_product_attention(q[:, h], k2[:, h // 4], v2[:, h // 4], is_causal=True)
    assert torch.allclose(out[:, h], ref, atol=1e-6), f"head {h} should use group {h // 4}"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · How many conversations fit?
#
# Write `max_chats(config, gpu_gb, tokens)`: how many conversations of `tokens` tokens a GPU with `gpu_gb` GB ($10^9$ bytes) can hold at once. The weights take 2 bytes per parameter and are stored once. Each conversation needs a KV cache with 2 bytes per number. `config` is a dictionary with `params`, `layers`, `groups` and `d_head`. Return a whole number.

# %%
def max_chats(config, gpu_gb, tokens):
    ### BEGIN SOLUTION
    free = gpu_gb * 1e9 - 2 * config["params"]
    cache = 2 * config["layers"] * config["groups"] * config["d_head"] * tokens * 2
    return max(0, int(free // cache))
    ### END SOLUTION

# %%
c = dict(params=7e9, layers=32, groups=32, d_head=128)
full, grouped = max_chats(c, 80, 8192), max_chats(dict(c, groups=8), 80, 8192)
assert full == 15, f"expected 15 with 32 groups, got {full}"
assert grouped == 61, f"expected 61 with 8 groups, got {grouped}"
assert max_chats(c, 10, 8192) == 0, "if the weights do not fit, the answer is 0"
print(f"✓ Exercise 6   32 groups: {full} conversations, 8 groups: {grouped}")

# %% [markdown]
# ## Exercise 7 · Route the tokens
#
# Write `route(scores, k)` for router scores of shape `(tokens, experts)`. Apply softmax over the experts, keep the `k` largest per token, set the rest to zero and rescale each row to sum to 1. Return that weight matrix, of the same shape as `scores`.
#
# Then write `load(weights)`: for each expert, the share of all (token, expert) assignments it received.
#
# <details><summary>Hint</summary>
#
# `values, idx = p.topk(k, dim=-1)`, then `torch.zeros_like(p).scatter(-1, idx, values)` puts them back in their places.
#
# </details>

# %%
def route(scores, k):
    ### BEGIN SOLUTION
    p = torch.softmax(scores, dim=-1)
    values, idx = p.topk(k, dim=-1)
    w = torch.zeros_like(p).scatter(-1, idx, values)
    return w / w.sum(dim=-1, keepdim=True)
    ### END SOLUTION

def load(weights):
    ### BEGIN SOLUTION
    used = (weights > 0).float()
    return used.sum(dim=0) / used.sum()
    ### END SOLUTION

# %%
s = torch.tensor([[2.0, 1.0, 0.0, -1.0], [0.0, 3.0, 2.0, 1.0], [1.0, 2.0, 0.0, 0.5]])
w = route(s, 2)
assert ((w > 0).sum(-1) == 2).all(), "every token should use exactly k experts"
assert torch.allclose(w.sum(-1), torch.ones(3)), "weights should sum to 1 for every token"
assert torch.allclose(w[0, :2], torch.softmax(s[0, :2], 0)), "after rescaling, this equals a softmax over the chosen experts"
assert torch.allclose(route(s, 4), torch.softmax(s, -1)), "with k = number of experts nothing is dropped"
assert torch.allclose(load(w), torch.tensor([2 / 6, 3 / 6, 1 / 6, 0.0])), f"loads are wrong: {load(w)}"
print("✓ Exercise 7   loads:", load(w).numpy().round(2))

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** You must sort a million support emails into 20 categories, every night, cheaply. Would you start from an encoder-only or a decoder-only model? Why?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** An encoder-only model is a natural first choice. The whole email is available at once, so every token can use context on both sides, and one forward pass of a small model gives the label. A large decoder-only model can do it from a prompt with no training, which is attractive when you have no labels, but it costs far more per email.
# <!-- END SOLUTION -->
#
# **B.** Grouped-query attention reduces parameters a little and the KV cache a lot. Which of the two is the reason people use it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The cache. Attention is a minor part of the parameters, and the saving there could be spent elsewhere. The cache grows with every token of every conversation, and it must be read in full for each new token, so shrinking it raises both the number of simultaneous users and the speed of generation.
# <!-- END SOLUTION -->
#
# **C.** A mixture-of-experts model has 8 experts per layer and uses 2 per token. A colleague says it "needs a quarter of the memory". What is right and what is wrong about that?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The *arithmetic* in the feed-forward layers is about a quarter of what all 8 experts would cost. The memory is not reduced: any token may need any expert, so all 8 must be loaded. Such models trade memory for computation.
# <!-- END SOLUTION -->
