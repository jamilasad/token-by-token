# %% [markdown]
# # Week 20 · Practice: the Transformer block
#
# Seven exercises. You write every part of the block, then assemble and count.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# A compact attention module is given, because you wrote it in week 18. Everything else is yours.

# %%
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

class Attention(nn.Module):
    """Multi-head attention. Self-attention by default, cross-attention if `context` is given."""
    def __init__(self, d, h, causal=False):
        super().__init__()
        self.h, self.causal = h, causal
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, context=None):
        c = x if context is None else context
        def split(t):
            return t.view(t.shape[0], t.shape[1], self.h, -1).transpose(1, 2)
        z = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(c)), split(self.v(c)), is_causal=self.causal)
        return self.o(z.transpose(1, 2).reshape(x.shape))

# %% [markdown]
# ## Exercise 1 · Layer normalization
#
# Write the forward pass. Normalize over the **last** axis only: subtract the mean, divide by the square root of (variance + `eps`), then multiply by `self.scale` and add `self.shift`. The variance divides by $d$, not $d-1$.
#
# <details><summary>Hint</summary>
#
# `x.mean(dim=-1, keepdim=True)` and `x.var(dim=-1, keepdim=True, unbiased=False)`.
#
# </details>

# %%
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.scale, self.shift, self.eps = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d)), eps

    def forward(self, x):
        ### BEGIN SOLUTION
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift
        ### END SOLUTION

# %%
x = torch.randn(2, 5, 8) * 10 - 4
norm = LayerNorm(8)
assert norm(x).shape == x.shape, "the shape should not change"
assert torch.allclose(norm(x).mean(-1), torch.zeros(2, 5), atol=1e-5), "every token's vector should have mean 0"
assert torch.allclose(norm(x), nn.LayerNorm(8)(x), atol=1e-5), "does not match nn.LayerNorm: check the variance (divide by d) and eps (inside the square root)"
norm.shift.data += 1
assert torch.allclose(norm(x).mean(-1), torch.ones(2, 5), atol=1e-5), "self.shift is not being used"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · The feed-forward network
#
# Write the module: linear layer from `d` to `expand * d`, GELU, linear layer back to `d`.

# %%
class FeedForward(nn.Module):
    def __init__(self, d, expand=4):
        super().__init__()
        ### BEGIN SOLUTION
        self.up = nn.Linear(d, expand * d)
        self.down = nn.Linear(expand * d, d)
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        return self.down(F.gelu(self.up(x)))
        ### END SOLUTION

# %%
ff = FeedForward(8)
assert ff(x).shape == x.shape, "the output should have the input's shape"
assert sum(p.numel() for p in ff.parameters()) == 8 * 64 + 5 * 8, "expected 8 d^2 + 5 d parameters (with biases)"
assert torch.allclose(ff(x)[:, 2], ff(x[:, 2]), atol=1e-6), "each position should be processed on its own"
assert not torch.allclose(ff(2 * x) - ff(0 * x), 2 * (ff(x) - ff(0 * x)), atol=1e-3), "the network is linear: did you forget the GELU?"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The pre-norm block
#
# Write the forward pass: normalize, attend, add; normalize, feed-forward, add.
#
# The check uses a neat property. If the last layer of each branch outputs zero, both branches add nothing, and a correct pre-norm block returns its input **unchanged**.

# %%
class Block(nn.Module):
    def __init__(self, d, h, causal=True):
        super().__init__()
        self.norm1, self.attn = LayerNorm(d), Attention(d, h, causal)
        self.norm2, self.ff = LayerNorm(d), FeedForward(d)

    def forward(self, x):
        ### BEGIN SOLUTION
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x
        ### END SOLUTION

# %%
torch.manual_seed(0)
block = Block(8, 2)
out = block(x)
assert out.shape == x.shape
mid = x + block.attn(block.norm1(x))
assert torch.allclose(out, mid + block.ff(block.norm2(mid)), atol=1e-5), "check the order: norm goes inside the branch, and the feed-forward reads the stream after attention was added"
silent = Block(8, 2)
last = [m for m in silent.ff.modules() if isinstance(m, nn.Linear)][-1]
for layer in (silent.attn.o, last):
    nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
assert torch.equal(silent(x), x), "with silent branches, the input should pass through untouched"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Count before you build
#
# Write `gpt_parameters(vocab, d, layers, context, tied)` for a decoder-only model with learned positions, biases in all linear layers of the blocks, a final norm, and an output layer without a bias. If `tied` is `True`, the output layer shares the token embedding's matrix and adds nothing.
#
# <details><summary>Hint</summary>
#
# Per block: attention $4d^2 + 4d$, feed-forward $8d^2 + 5d$, two norms $4d$. Outside the blocks: $Vd$, $Td$, a final norm $2d$, and $Vd$ again if the output layer is not tied.
#
# </details>

# %%
def gpt_parameters(vocab, d, layers, context, tied=True):
    ### BEGIN SOLUTION
    per_block = (4 * d * d + 4 * d) + (8 * d * d + 5 * d) + 4 * d
    outside = vocab * d + context * d + 2 * d + (0 if tied else vocab * d)
    return layers * per_block + outside
    ### END SOLUTION

# %%
class TinyGPT(nn.Module):
    def __init__(self, vocab, d, layers, h, context):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(layers)])
        self.norm, self.head = LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

for vocab, d, layers, context in [(50, 16, 1, 8), (100, 32, 3, 20)]:
    built = sum(p.numel() for p in TinyGPT(vocab, d, layers, 4, context).parameters())
    yours = gpt_parameters(vocab, d, layers, context, tied=False)
    assert yours == built, f"formula gives {yours:,}, the model has {built:,}"
assert gpt_parameters(50257, 768, 12, 1024) == 124439808, "the smallest GPT-2 has 124,439,808 parameters with a tied output layer"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Spend a budget
#
# You may use at most 10 million parameters, with a vocabulary of 8,000 tokens, a context of 512 and a tied output layer. Write `widest(layers, budget, vocab, context, multiple)`: the largest width `d`, a multiple of `multiple`, whose model fits the budget.

# %%
def widest(layers, budget=10_000_000, vocab=8000, context=512, multiple=64):
    ### BEGIN SOLUTION
    d = multiple
    while gpt_parameters(vocab, d + multiple, layers, context) <= budget:
        d += multiple
    return d
    ### END SOLUTION

# %%
for layers in [2, 4, 8, 16]:
    d = widest(layers)
    assert gpt_parameters(8000, d, layers, 512) <= 10_000_000 < gpt_parameters(8000, d + 64, layers, 512), f"{d} is not the widest that fits for {layers} layers"
    print(f"{layers:2d} layers: width {d:3d}   {gpt_parameters(8000, d, layers, 512):>10,} parameters")
print("✓ Exercise 5   eight times the depth costs about half the width, because parameters grow with the square of the width")

# %% [markdown]
# ## Exercise 6 · A decoder block with cross-attention
#
# Write the forward pass of a pre-norm decoder block: causal self-attention, then cross-attention to `memory`, then the feed-forward network. `memory` comes out of the encoder already normalized, so it does not need another norm here.

# %%
class DecoderBlock(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.norm1, self.self_attn = LayerNorm(d), Attention(d, h, causal=True)
        self.norm2, self.cross = LayerNorm(d), Attention(d, h)
        self.norm3, self.ff = LayerNorm(d), FeedForward(d)

    def forward(self, x, memory):
        ### BEGIN SOLUTION
        x = x + self.self_attn(self.norm1(x))
        x = x + self.cross(self.norm2(x), context=memory)
        x = x + self.ff(self.norm3(x))
        return x
        ### END SOLUTION

# %%
torch.manual_seed(1)
dec = DecoderBlock(8, 2)
target, memory = torch.randn(1, 4, 8), torch.randn(1, 6, 8)
out = dec(target, memory)
assert out.shape == target.shape, "one output per target token"
t2 = target.clone(); t2[:, 3] += 1
assert torch.allclose(dec(t2, memory)[:, :3], out[:, :3], atol=1e-5), "a later target token changed an earlier output"
m2 = memory.clone(); m2[:, 5] += 1
assert (dec(target, m2)[:, 0] - out[:, 0]).abs().max() > 1e-4, "the first target token should be able to see the last source token"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Remove one block
#
# In a pre-norm stack, a block only adds to the stream, so you can skip it and the rest still runs. Write `losses_without_each(model, ids, targets)`: a list whose entry `i` is the loss when block `i` is skipped (all others run as usual). This kind of experiment is called an **ablation**.
#
# The model below is first trained on a task that needs information from two places: at each position, output the sum, modulo 10, of the current digit and the first digit of the sequence.

# %%
def losses_without_each(model, ids, targets):
    ### BEGIN SOLUTION
    losses = []
    with torch.no_grad():
        for skip in range(len(model.blocks)):
            x = model.tok(ids) + model.pos(torch.arange(ids.shape[1]))
            for i, b in enumerate(model.blocks):
                if i != skip:
                    x = b(x)
            logits = model.head(model.norm(x))
            losses.append(F.cross_entropy(logits.flatten(0, 1), targets.flatten()).item())
    return losses
    ### END SOLUTION

def digits_batch(size=64, n=8):
    ids = torch.randint(0, 10, (size, n))
    return ids, (ids + ids[:, :1]) % 10

torch.manual_seed(0)
model = TinyGPT(vocab=10, d=48, layers=3, h=4, context=8)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(500):
    ids, targets = digits_batch()
    loss = F.cross_entropy(model(ids).flatten(0, 1), targets.flatten())
    opt.zero_grad(); loss.backward(); opt.step()

# %%
ids, targets = digits_batch(500)
with torch.no_grad():
    full = F.cross_entropy(model(ids).flatten(0, 1), targets.flatten()).item()
without = losses_without_each(model, ids, targets)
print(f"all blocks: loss {full:.3f}   without block 0, 1, 2: {[round(l, 3) for l in without]}   guessing: {math.log(10):.3f}")
assert len(without) == 3, "one loss per block"
assert full < 0.1, "the full model should have learned the task"
assert max(without) > full + 0.5, "removing the most important block should hurt"
with torch.no_grad():
    check = TinyGPT(10, 48, 3, 4, 8); check.load_state_dict(model.state_dict()); check.blocks = nn.ModuleList([check.blocks[0], check.blocks[2]])
    assert abs(without[1] - F.cross_entropy(check(ids).flatten(0, 1), targets.flatten()).item()) < 1e-4, "entry 1 should come from running blocks 0 and 2 only"
print("✓ Exercise 7")

# %% [markdown]
# Every block matters here, and by different amounts. Compare each number with the loss of guessing: some of the task survives without any one block, because the others still read and write the same stream.
#
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Batch norm (week 11) normalizes each feature over the examples of a batch. Give two reasons why layer norm suits a language model better.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Layer norm uses only one token's own vector, so the result does not depend on which other sentences happen to be in the batch, and it works the same for a batch of one, which is the normal case when generating. It also handles sentences of different lengths without having to average over padding. A batch statistic taken over positions could even leak information from later tokens to earlier ones.
# <!-- END SOLUTION -->
#
# **B.** You double the width of a model and keep everything else. Roughly what happens to the parameters in the blocks, and what if you double the number of layers instead?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Each block has about $12d^2$ parameters, so doubling the width multiplies the blocks by about four. Doubling the number of layers multiplies them by two. The embedding table grows in proportion to the width and does not depend on the number of layers.
# <!-- END SOLUTION -->
#
# **C.** Someone builds a stack of attention layers with residual connections and norms but no feed-forward networks, "to save two thirds of the parameters". What have they given up?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** They gave up most of the computation that happens inside a token. Given its weights, attention only takes weighted sums of linear projections, so it can gather facts from several tokens but is weak at combining them in a nonlinear way, as in "if both of these hold, then that". The feed-forward network, with its wide nonlinear layer, is where such combinations are made.
# <!-- END SOLUTION -->
