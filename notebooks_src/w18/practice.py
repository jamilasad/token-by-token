# %% [markdown]
# # Week 18 · Practice: heads, masks and cross-attention
#
# Seven exercises. In each one you write a small piece of the mechanism yourself.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Before each exercise, write the input and output shapes on paper. This week, that is most of the work.

# %%
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Split and merge
#
# Write two functions that undo each other.
#
# - `split_heads(t, h)`: from `(batch, n, d_model)` to `(batch, h, n, d_model // h)`. Head `j` must receive columns `j * d_head` up to `(j + 1) * d_head` of **every** token.
# - `merge_heads(t)`: the way back, from `(batch, h, n, d_head)` to `(batch, n, h * d_head)`.
#
# <details><summary>Hint</summary>
#
# Splitting is two operations: `view` cuts the last axis into `(h, d_head)`, then `transpose(1, 2)` brings the heads forward. Merging does the reverse in the reverse order. After a transpose use `reshape`, because `view` needs the numbers to be contiguous in memory.
#
# </details>

# %%
def split_heads(t, h):
    ### BEGIN SOLUTION
    b, n, d = t.shape
    return t.view(b, n, h, d // h).transpose(1, 2)
    ### END SOLUTION

def merge_heads(t):
    ### BEGIN SOLUTION
    b, h, n, d_head = t.shape
    return t.transpose(1, 2).reshape(b, n, h * d_head)
    ### END SOLUTION

# %%
t = torch.arange(2 * 5 * 6).view(2, 5, 6)
s = split_heads(t, 3)
assert s.shape == (2, 3, 5, 2), f"expected (2, 3, 5, 2), got {tuple(s.shape)}"
assert torch.equal(s[0, 0], t[0, :, 0:2]), "head 0 should hold columns 0 and 1 of every token: did you skip the transpose?"
assert torch.equal(s[1, 2], t[1, :, 4:6]), "head 2 should hold columns 4 and 5 of every token"
assert torch.equal(merge_heads(s), t), "merge_heads should undo split_heads exactly"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · The causal mask
#
# Write `causal_weights(scores)`. `scores` has shape `(..., n, n)`. Return attention weights of the same shape where token `i` gives zero weight to every token after `i`, and every row sums to 1.
#
# <details><summary>Hint</summary>
#
# `torch.tril(torch.ones(n, n, dtype=torch.bool))` is `True` where looking is allowed. `scores.masked_fill(~allowed, float("-inf"))` hides the rest. The softmax comes last.
#
# </details>

# %%
def causal_weights(scores):
    ### BEGIN SOLUTION
    n = scores.shape[-1]
    allowed = torch.tril(torch.ones(n, n, dtype=torch.bool))
    return torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
    ### END SOLUTION

# %%
scores = torch.randn(2, 3, 5, 5)
w = causal_weights(scores)
assert w.shape == scores.shape, "the shape should not change"
assert torch.allclose(w.sum(-1), torch.ones(2, 3, 5)), "rows should sum to 1: mask before the softmax, not after"
assert (w.triu(diagonal=1) == 0).all(), "some weight leaks to the future"
assert torch.allclose(w[..., 0, 0], torch.ones(2, 3)), "the first token can only attend to itself"
assert torch.allclose(w[0, 0, 4], torch.softmax(scores[0, 0, 4], -1)), "the last token should be unaffected by the mask"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Multi-head attention
#
# Put it together. Write the module with four bias-free linear layers `W_q`, `W_k`, `W_v`, `W_o`, each from `d_model` to `d_model`. When `causal=True`, hide the future. Use your functions from exercises 1 and 2.

# %%
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, causal=False):
        super().__init__()
        assert d_model % h == 0
        self.h, self.causal = h, causal
        ### BEGIN SOLUTION
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        q, k, v = (split_heads(layer(x), self.h) for layer in (self.W_q, self.W_k, self.W_v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        w = causal_weights(scores) if self.causal else torch.softmax(scores, dim=-1)
        return self.W_o(merge_heads(w @ v))
        ### END SOLUTION

# %%
torch.manual_seed(0)
x = torch.randn(2, 6, 12)
for flag in [False, True]:
    layer = MultiHeadAttention(12, 3, causal=flag)
    out = layer(x)
    assert out.shape == x.shape, f"output should have the input's shape, got {tuple(out.shape)}"
    q, k, v = (split_heads(m(x), 3) for m in (layer.W_q, layer.W_k, layer.W_v))
    ref = layer.W_o(merge_heads(F.scaled_dot_product_attention(q, k, v, is_causal=flag)))
    assert torch.allclose(out, ref, atol=1e-6), f"does not match PyTorch with causal={flag}: do you divide by sqrt(d_head), not sqrt(d_model)?"
assert sum(p.numel() for p in layer.parameters()) == 4 * 12 * 12, "there should be four 12x12 matrices and no biases"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · A leak detector
#
# Any layer you ever put into a language model should pass this test. Write `leaks_future(layer, x)`: return `True` if changing a token can change the output at an **earlier** position, and `False` otherwise. Test every position, not only the last.
#
# <details><summary>Hint</summary>
#
# For each position `j` from 1 to `n - 1`: copy `x` with `clone()`, replace `x[:, j]` by random numbers, run the layer again and compare the outputs at positions `0..j-1`.
#
# </details>

# %%
def leaks_future(layer, x):
    ### BEGIN SOLUTION
    base = layer(x)
    for j in range(1, x.shape[1]):
        changed = x.clone()
        changed[:, j] = torch.randn_like(changed[:, j])
        if not torch.allclose(layer(changed)[:, :j], base[:, :j], atol=1e-6):
            return True
    return False
    ### END SOLUTION

# %%
class PeeksOnce(nn.Module):
    """Leaks only from position 1 to position 0."""
    def forward(self, x):
        out = x.clone()
        out[:, 0] = x[:, 0] + x[:, 1]
        return out

assert leaks_future(MultiHeadAttention(12, 3, causal=True), x) is False, "a causal layer should pass the test"
assert leaks_future(MultiHeadAttention(12, 3, causal=False), x) is True, "an unmasked layer should be caught"
assert leaks_future(PeeksOnce(), x) is True, "a leak between two early positions should be caught too: test every position"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Padding masks
#
# Write `combined_mask(lengths, n)`. `lengths` is a tensor with the number of real tokens in each sentence; the rest of each sentence, up to `n`, is padding on the right. Return a boolean tensor of shape `(batch, 1, n, n)` that is `True` where query `i` may look at key `j`: `j` must not be in the future **and** must not be padding.
#
# <details><summary>Hint</summary>
#
# `torch.arange(n)[None, :] < lengths[:, None]` has shape `(batch, n)` and is `True` for real tokens. Index it with `[:, None, None, :]` so that it applies to keys, then combine with the causal mask using `&`.
#
# </details>

# %%
def combined_mask(lengths, n):
    ### BEGIN SOLUTION
    real = torch.arange(n)[None, :] < lengths[:, None]
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
    return real[:, None, None, :] & causal
    ### END SOLUTION

# %%
m = combined_mask(torch.tensor([4, 2]), 4)
assert m.shape == (2, 1, 4, 4) and m.dtype == torch.bool, f"expected a boolean tensor of shape (2, 1, 4, 4), got {tuple(m.shape)}"
assert torch.equal(m[0, 0], torch.tril(torch.ones(4, 4, dtype=torch.bool))), "with no padding only the causal mask remains"
assert m[1, 0].int().tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]], "columns 2 and 3 of the short sentence are padding"
out = F.scaled_dot_product_attention(torch.randn(2, 3, 4, 5), torch.randn(2, 3, 4, 5), torch.randn(2, 3, 4, 5), attn_mask=m)
assert torch.isfinite(out).all(), "some row has nothing to attend to"
print("✓ Exercise 5   the mask also works as attn_mask in PyTorch")

# %% [markdown]
# ## Exercise 6 · Cross-attention
#
# Write the forward pass of multi-head cross-attention. `x` has shape `(batch, m, d_model)` and `context` has shape `(batch, n, d_context)`. Return the output, shape `(batch, m, d_model)`, and the weights, shape `(batch, h, m, n)`.

# %%
class CrossAttention(nn.Module):
    def __init__(self, d_model, d_context, h):
        super().__init__()
        self.h = h
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_context, d_model, bias=False)
        self.W_v = nn.Linear(d_context, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, context):
        ### BEGIN SOLUTION
        q = split_heads(self.W_q(x), self.h)
        k, v = split_heads(self.W_k(context), self.h), split_heads(self.W_v(context), self.h)
        w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1]), dim=-1)
        return self.W_o(merge_heads(w @ v)), w
        ### END SOLUTION

# %%
torch.manual_seed(0)
layer = CrossAttention(d_model=8, d_context=10, h=2)
x, context = torch.randn(3, 4, 8), torch.randn(3, 7, 10)
out, w = layer(x, context)
assert out.shape == (3, 4, 8), f"one output per token of x: expected (3, 4, 8), got {tuple(out.shape)}"
assert w.shape == (3, 2, 4, 7), f"expected weights (3, 2, 4, 7), got {tuple(w.shape)}"
assert torch.allclose(w.sum(-1), torch.ones(3, 2, 4)), "each row of weights should sum to 1"
shuffled = context[:, torch.randperm(7)]
assert torch.allclose(layer(x, shuffled)[0], out, atol=1e-5), "the order of the context should not matter"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · One head against two
#
# Now an experiment. A sequence holds 8 random digits. One position carries marker **A** and another carries marker **B**. From one output vector, the model must report **both** digits: which digit is at A, and which is at B.
#
# The training code is written for you. Your job is the model's forward pass:
#
# 1. add the digit embedding and the flag embedding (`flag` is 0 for no marker, 1 for A, 2 for B),
# 2. run `self.attn`,
# 3. keep position 0 only,
# 4. return the two sets of logits, `self.read_a(...)` and `self.read_b(...)`.
#
# We compare one head with two at the same tiny size, `d = 4`, and then give the single head a much wider vector, `d = 32`. Before you run the comparison, predict all three results.

# %%
class TwoMarkers(nn.Module):
    def __init__(self, h, d):
        super().__init__()
        self.digit, self.flag = nn.Embedding(10, d), nn.Embedding(3, d)
        self.attn = MultiHeadAttention(d, h)
        self.read_a, self.read_b = nn.Linear(d, 10), nn.Linear(d, 10)

    def forward(self, digits, flag):
        ### BEGIN SOLUTION
        z = self.attn(self.digit(digits) + self.flag(flag))[:, 0]
        return self.read_a(z), self.read_b(z)
        ### END SOLUTION

def make_batch(batch=128, n=8):
    digits = torch.randint(0, 10, (batch, n))
    order = torch.rand(batch, n).argsort(dim=1)
    a, b, rows = order[:, 0], order[:, 1], torch.arange(batch)
    flag = torch.zeros(batch, n, dtype=torch.long)
    flag[rows, a], flag[rows, b] = 1, 2
    return digits, flag, digits[rows, a], digits[rows, b]

def run(h, d, steps=1500):
    torch.manual_seed(0)
    model = TwoMarkers(h, d)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(steps):
        digits, flag, ya, yb = make_batch()
        la, lb = model(digits, flag)
        loss = F.cross_entropy(la, ya) + F.cross_entropy(lb, yb)
        opt.zero_grad(); loss.backward(); opt.step()
    digits, flag, ya, yb = make_batch(2000)
    la, lb = model(digits, flag)
    return ((la.argmax(-1) == ya) & (lb.argmax(-1) == yb)).float().mean().item()

# %%
probe = TwoMarkers(2, 4)
la, lb = probe(*make_batch(5)[:2])
assert la.shape == (5, 10) and lb.shape == (5, 10), "each readout should give 10 logits per sequence"
accuracy = {(h, d): run(h, d) for h, d in [(1, 4), (2, 4), (1, 32)]}
for (h, d), acc in accuracy.items():
    print(f"{h} head(s), d = {d:2d}: both digits right in {acc:.0%} of sequences")
assert accuracy[2, 4] > 0.95, "two heads should solve the task even with d = 4"
assert accuracy[1, 4] < accuracy[2, 4] - 0.2, "at d = 4 one head should be clearly worse"
print("✓ Exercise 7")

# %% [markdown]
# At `d = 4` the two models have exactly the same number of parameters, and only the one with two heads solves the task. The third line keeps us honest: with a much wider vector, a single head manages too. Heads are not the only way to carry two findings, they are the cheap way.
#
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** In exercise 7, what makes the task hard for one head at `d = 4`, and why does a wider vector help?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** One head returns a single weighted average, so both digits have to be read back out of one blend of two value vectors. There are 100 possible pairs of digits. In 4 dimensions many different pairs give nearly the same blend, so the readout confuses them. In 32 dimensions there is enough room for the blends to stay apart. With two heads there is nothing to untangle: each head looks at one marker and writes into its own half of the output.
# <!-- END SOLUTION -->
#
# **B.** A colleague shows you a language model whose training loss fell to 0.01 on ordinary English after an hour. What do you suspect, and what would you run first?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Ordinary text is not that predictable, so the answer is probably leaking into the input: a missing or transposed causal mask, or targets that were not shifted by one so that the model predicts its own input. The first thing to run is a leak detector like the one in exercise 4 on the whole model, then print one batch and check that the targets are the inputs moved by one position.
# <!-- END SOLUTION -->
#
# **C.** Why does cross-attention in a translator need no causal mask over the source sentence?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The mask exists to hide what the model has to predict. The source sentence is given in full before translation starts, so nothing in it is secret. Only the target sentence is being predicted, so only the self-attention over the target needs a causal mask. The source may still need a padding mask.
# <!-- END SOLUTION -->
