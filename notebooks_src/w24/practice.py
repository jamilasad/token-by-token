# %% [markdown]
# # Week 24 · Practice: the GPT-2 recipe
#
# Seven exercises. Together they are the parts of a real training script.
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
torch.set_num_threads(2)

# %% [markdown]
# ## Exercise 1 · Count the parameters
#
# Write `gpt2_params(V, T, L, d, tied=True)`: the number of parameters of a GPT-2-shaped model with vocabulary `V`, context `T`, `L` layers and width `d`. All linear layers in the blocks have biases, layer norms have a gain and a bias, and the output layer has no bias.
#
# <details><summary>Hint</summary>
#
# Per block: attention has a $d \to 3d$ layer and a $d \to d$ layer, the feed-forward part a $d \to 4d$ layer and a $4d \to d$ layer, and there are two layer norms of $2d$ numbers each. A linear layer from $a$ to $b$ with bias has $ab + b$ parameters.
#
# </details>

# %%
def gpt2_params(V, T, L, d, tied=True):
    ### BEGIN SOLUTION
    attention = (d * 3 * d + 3 * d) + (d * d + d)
    mlp = (d * 4 * d + 4 * d) + (4 * d * d + d)
    block = attention + mlp + 2 * 2 * d
    total = V * d + T * d + L * block + 2 * d
    return total if tied else total + V * d
    ### END SOLUTION

# %%
assert gpt2_params(50257, 1024, 0, 768) == 50257 * 768 + 1024 * 768 + 2 * 768, "with zero layers only the embeddings and the final norm remain"
assert gpt2_params(50257, 1024, 12, 768) == 124_439_808, f"GPT-2 small has 124,439,808 parameters, got {gpt2_params(50257, 1024, 12, 768):,}"
assert gpt2_params(50257, 1024, 12, 768, tied=False) - gpt2_params(50257, 1024, 12, 768) == 50257 * 768, "untying adds one more V x d matrix"
print("✓ Exercise 1   the 48-layer, 1600-wide version has", f"{gpt2_params(50257, 1024, 48, 1600):,}", "parameters")

# %% [markdown]
# ## Exercise 2 · Warmup and cosine decay
#
# Write `lr_at(step, max_lr, min_lr, warmup, total)`:
#
# - for `step < warmup`: a straight line that gives `max_lr / warmup` at step 0 and `max_lr` at step `warmup - 1`;
# - for `warmup <= step < total`: half a cosine wave from `max_lr` down to `min_lr`;
# - from `total` on: `min_lr`.
#
# <details><summary>Hint</summary>
#
# Let `t = (step - warmup) / (total - warmup)`, which runs from 0 to 1. The factor `0.5 * (1 + cos(pi * t))` runs from 1 to 0.
#
# </details>

# %%
def lr_at(step, max_lr, min_lr, warmup, total):
    ### BEGIN SOLUTION
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    t = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * t)) * (max_lr - min_lr)
    ### END SOLUTION

# %%
f = lambda s: lr_at(s, 1.0, 0.1, 10, 110)
assert abs(f(0) - 0.1) < 1e-9, "step 0 should give max_lr / warmup, never zero"
assert abs(f(9) - 1.0) < 1e-9 and abs(f(10) - 1.0) < 1e-9, "the peak is reached at the end of warmup"
assert abs(f(60) - 0.55) < 1e-9, "halfway through the decay the value is the midpoint of max and min"
assert f(110) == 0.1 and f(5000) == 0.1, "after the end, stay at min_lr"
assert all(f(s) >= f(s + 1) for s in range(10, 120)), "after warmup the rate should never rise"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Parameter groups
#
# Write `param_groups(model, weight_decay)`. It returns a list of two dictionaries for AdamW: parameters with two or more dimensions get `weight_decay`, all others get `0.0`. Every parameter must appear exactly once.

# %%
def param_groups(model, weight_decay):
    ### BEGIN SOLUTION
    params = [p for p in model.parameters() if p.requires_grad]
    return [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    ### END SOLUTION

# %%
net = nn.Sequential(nn.Embedding(10, 8), nn.Linear(8, 8), nn.LayerNorm(8), nn.Linear(8, 4, bias=False))
g = param_groups(net, 0.1)
assert [x["weight_decay"] for x in g] == [0.1, 0.0], "first the decayed group, then the other"
assert len(g[0]["params"]) == 3, "embedding and two weight matrices should be decayed"
assert len(g[1]["params"]) == 3, "one bias, one gain and one layer-norm bias should not be decayed"
assert sum(p.numel() for x in g for p in x["params"]) == sum(p.numel() for p in net.parameters()), "a parameter is missing or counted twice"
torch.optim.AdamW(g, lr=1e-3)
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Clip by global norm
#
# Without using PyTorch's clipping function, write `clip_(params, max_norm)`. Compute the length of all gradients taken together as one vector. If it is larger than `max_norm`, multiply every gradient by the same factor so that the total length becomes `max_norm`. Return the length *before* clipping, as a float.
#
# <details><summary>Hint</summary>
#
# The global norm is the square root of the sum of all squared gradient entries. Change gradients in place with `p.grad.mul_(factor)`.
#
# </details>

# %%
def clip_(params, max_norm):
    ### BEGIN SOLUTION
    params = [p for p in params if p.grad is not None]
    norm = math.sqrt(sum((p.grad ** 2).sum().item() for p in params))
    if norm > max_norm:
        for p in params:
            p.grad.mul_(max_norm / norm)
    return norm
    ### END SOLUTION

# %%
a, b = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(1))
a.grad, b.grad = torch.tensor([2.0, 3.0]), torch.tensor([6.0])
assert abs(clip_([a, b], 100.0) - 7.0) < 1e-5 and b.grad.item() == 6.0, "below the limit nothing should change; the norm of (2, 3, 6) is 7"
assert abs(clip_([a, b], 3.5) - 7.0) < 1e-5, "return the norm before clipping"
assert torch.allclose(a.grad, torch.tensor([1.0, 1.5])) and torch.allclose(b.grad, torch.tensor([3.0])), "clip all gradients by ONE shared factor, not each tensor by itself"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Gradient accumulation
#
# Write `accumulate(model, x, y, micro)`. It clears the gradients, splits the batch into pieces of size `micro`, and runs forward and backward on each piece, so that at the end the gradients equal those of the full batch under a mean cross-entropy loss. The last piece may be **smaller** than the others, so dividing by the number of pieces is not enough.
#
# <details><summary>Hint</summary>
#
# The full mean is a weighted average of the piece means, with weight `len(piece) / len(x)`.
#
# </details>

# %%
def accumulate(model, x, y, micro):
    ### BEGIN SOLUTION
    model.zero_grad(set_to_none=True)
    for i in range(0, len(x), micro):
        xb, yb = x[i:i + micro], y[i:i + micro]
        (F.cross_entropy(model(xb), yb) * len(xb) / len(x)).backward()
    ### END SOLUTION

# %%
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(6, 16), nn.GELU(), nn.Linear(16, 5))
x, y = torch.randn(30, 6), torch.randint(0, 5, (30,))
net.zero_grad(); F.cross_entropy(net(x), y).backward()
full = [p.grad.clone() for p in net.parameters()]
for micro in [30, 10, 8, 1]:                                 # 8 leaves a last piece of 6
    accumulate(net, x, y, micro)
    assert all(torch.allclose(p.grad, f, atol=1e-6) for p, f in zip(net.parameters(), full)), f"gradients differ for micro-batches of {micro}"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Tie, initialize, check step zero
#
# Here is a small language model without transformer blocks, to keep the focus on the ends. Complete `finish(model)` so that
#
# 1. the output layer and the embedding share one weight tensor,
# 2. that tensor is drawn from a normal distribution with standard deviation 0.02.
#
# Then write `expected_first_loss(V)`: the loss you expect before any training.

# %%
class Ends(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
    def forward(self, ids):
        return self.head(self.ln(self.tok(ids)))

def finish(model):
    ### BEGIN SOLUTION
    model.head.weight = model.tok.weight
    nn.init.normal_(model.tok.weight, mean=0.0, std=0.02)
    ### END SOLUTION

def expected_first_loss(V):
    ### BEGIN SOLUTION
    return math.log(V)
    ### END SOLUTION

# %%
torch.manual_seed(0)
V, d = 2000, 64
m = Ends(V, d)
ids, tgt = torch.randint(0, V, (4000,)), torch.randint(0, V, (4000,))
raw = F.cross_entropy(m(ids), tgt).item()
before = sum(p.numel() for p in m.parameters())
finish(m)
after = sum(p.numel() for p in m.parameters())
assert m.head.weight is m.tok.weight, "assign the same Parameter object, do not copy values"
assert before - after == V * d, "tying should remove exactly V x d parameters"
assert abs(m.tok.weight.std().item() - 0.02) < 0.001, "the standard deviation should be 0.02"
first = F.cross_entropy(m(ids), tgt).item()
print(f"first loss {first:.3f}   ln V = {expected_first_loss(V):.3f}")
assert abs(first - expected_first_loss(V)) < 0.1, "the first loss should be close to ln V"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Overfit one batch
#
# Before any long run, engineers check that the model can drive the loss on **one fixed batch** close to zero. If it cannot, there is a bug, and more data will not help. Put your pieces together: write `overfit(model, x, y, steps)`, which trains on the same batch with AdamW and your `param_groups` (weight decay 0.0), your `lr_at` (peak 1e-2, floor 1e-3, warmup 10) and your `clip_` (limit 1.0). Return the list of losses.
#
# `model(x)` returns logits of shape `(batch, T, V)` and `y` has shape `(batch, T)`.

# %%
class MiniGPT(nn.Module):
    def __init__(self, V=30, T=16, d=48):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d, V, bias=False); self.head.weight = self.tok.weight
        nn.init.normal_(self.tok.weight, std=0.02); nn.init.normal_(self.pos.weight, std=0.02)
        self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))
    def forward(self, x):
        return self.head(self.blocks(self.tok(x) + self.pos(torch.arange(x.shape[1])), mask=self.mask))

def overfit(model, x, y, steps):
    ### BEGIN SOLUTION
    opt = torch.optim.AdamW(param_groups(model, 0.0), lr=1e-2)
    losses = []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, 1e-2, 1e-3, 10, steps)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        clip_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return losses
    ### END SOLUTION

# %%
torch.manual_seed(0)
stream = torch.randint(0, 30, (4, 17))                       # pure noise: it can only be memorized
losses = overfit(MiniGPT(), stream[:, :-1], stream[:, 1:], 150)
print(f"first loss {losses[0]:.2f} (ln 30 = {math.log(30):.2f}), last loss {losses[-1]:.3f}")
assert len(losses) == 150, "return one loss per step"
assert losses[-1] < 0.3, "the model should memorize one batch almost perfectly"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Your first logged loss is 43, with a vocabulary of 50,257. What does that tell you, and where do you look first?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** An ignorant model should start near $\ln 50257 = 10.8$. A loss of 43 means the model starts out confident and wrong: the logits are far too large. Look at the initialization, first of all at the embedding tied to the output layer, whose default spread in PyTorch is 1.0 and not 0.02.
# <!-- END SOLUTION -->
#
# **B.** You double the number of micro-batches per step and keep everything else, including the number of steps. What changes in cost, memory and gradient quality?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Each step costs twice as much computation and time, and the run sees twice as many tokens. Peak memory is unchanged, because only one micro-batch is alive at a time. The gradient noise falls by a factor of about $\sqrt{2}$, which may allow a somewhat higher learning rate.
# <!-- END SOLUTION -->
#
# **C.** With tied weights, the embedding tensor receives gradient from two places. Which two, and why can that be helpful for rare tokens?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It receives gradient where a token is looked up as input, and at the output layer, where every token's vector is compared with the final hidden state at every position. A rare token is almost never an input, so the lookup alone would hardly train it. The output use adjusts it at every step, if only by pushing it away from places where it does not belong.
# <!-- END SOLUTION -->
