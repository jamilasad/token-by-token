# %% [markdown]
# # Week 11 · Practice: making deep networks train
#
# Six exercises. You will write the repairs yourself and use them to rescue a 30-layer network.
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

_ = torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · The right starting scale
#
# Write `init_std(fan_in, activation)`: the standard deviation that keeps the mean square of the signal level from layer to layer. `activation` is `"tanh"` (treat it as the identity near zero) or `"relu"`.

# %%
def init_std(fan_in, activation):
    ### BEGIN SOLUTION
    return math.sqrt((2 if activation == "relu" else 1) / fan_in)
    ### END SOLUTION

# %%
assert math.isclose(init_std(100, "tanh"), 0.1), "for tanh we need n * sigma^2 = 1"
assert math.isclose(init_std(50, "relu"), 0.2), "for relu we need n * sigma^2 / 2 = 1"
torch.manual_seed(0)
x = torch.randn(512, 256)
for _ in range(30):
    x = torch.relu(x @ (torch.randn(256, 256) * init_std(256, "relu")))
size = x.pow(2).mean().sqrt().item()
assert 0.2 < size < 3, f"after 30 ReLU layers the signal should still be of ordinary size, got {size:.2e}"
print(f"✓ Exercise 1   RMS after 30 layers: {size:.2f}")

# %% [markdown]
# ## Exercise 2 · Layer norm as a module
#
# Write `LayerNorm(d)`. It normalizes over the **last** axis, then applies a learned scale `self.gamma` (starting at ones) and shift `self.beta` (starting at zeros), both of shape `(d,)`. Use the variance with `unbiased=False` and add `eps` to it **before** the square root. It must work for inputs of shape `(batch, d)` and `(batch, n, d)`.
#
# <details><summary>Hint</summary>
#
# `nn.Parameter(torch.ones(d))` registers a learnable tensor. Use `dim=-1, keepdim=True` for the mean and the variance.
#
# </details>

# %%
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        ### BEGIN SOLUTION
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta
        ### END SOLUTION

# %%
torch.manual_seed(1)
ln, ref = LayerNorm(8), nn.LayerNorm(8)
assert sum(p.numel() for p in ln.parameters()) == 16, "there should be 8 scales and 8 shifts, registered as parameters"
for shape in [(4, 8), (4, 5, 8)]:
    x = torch.randn(*shape) * 3 + 1
    assert torch.allclose(ln(x), ref(x), atol=1e-5), f"does not match nn.LayerNorm for shape {shape}"
with torch.no_grad():
    ln.gamma.fill_(2.0); ln.beta.fill_(-1.0)
assert torch.allclose(ln(x), 2 * ref(x) - 1, atol=1e-5), "gamma should scale and beta should shift the normalized values"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Dropout
#
# Write `dropout(x, p, training)`. In training mode each entry is set to 0 with probability `p`, and the survivors are divided by `1 - p`. Otherwise return `x` unchanged.
#
# <details><summary>Hint</summary>
#
# `torch.rand_like(x)` gives a random number between 0 and 1 for each entry of `x`. So `torch.rand_like(x) >= p` is a mask that is true with probability `1 - p`.
#
# </details>

# %%
def dropout(x, p, training):
    ### BEGIN SOLUTION
    if not training:
        return x
    keep = torch.rand_like(x) >= p
    return x * keep / (1 - p)
    ### END SOLUTION

# %%
torch.manual_seed(0)
x = torch.full((200, 500), 3.0)
out = dropout(x, 0.25, training=True)
assert torch.equal(dropout(x, 0.25, training=False), x), "outside training nothing should change"
assert abs((out == 0).float().mean().item() - 0.25) < 0.01, "about a quarter of the entries should be zero"
assert torch.allclose(out[out != 0], torch.tensor(4.0)), "survivors should be divided by 1 - p: 3 / 0.75 = 4"
assert abs(out.mean().item() - 3.0) < 0.05, "the average should stay the same"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Warmup and cosine decay
#
# Write `lr_at(step, peak, warmup, total, final)`:
#
# - for `step < warmup`: a straight line, `peak * (step + 1) / warmup`,
# - from `warmup` on: half a cosine from `peak` down to `final`, reached at `step = total`,
# - for `step > total`: stay at `final`.

# %%
def lr_at(step, peak, warmup, total, final):
    ### BEGIN SOLUTION
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / (total - warmup))
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * progress))
    ### END SOLUTION

# %%
f = lambda s: lr_at(s, peak=1.0, warmup=10, total=110, final=0.2)
assert math.isclose(f(0), 0.1), "the first warmup step should be peak / warmup, not 0"
assert math.isclose(f(9), 1.0) and math.isclose(f(10), 1.0), "the peak is reached at the end of the warmup"
assert math.isclose(f(60), 0.6), "halfway through the decay the cosine is halfway between peak and final"
assert math.isclose(f(110), 0.2) and math.isclose(f(500), 0.2), "at and after total the rate should be final"
assert all(f(s) >= f(s + 1) for s in range(10, 110)), "after the warmup the rate should never rise"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Clip by global norm
#
# Write `clip_gradients(params, max_norm)`. Compute the norm of **all** gradients taken together. If it is larger than `max_norm`, multiply every gradient by `max_norm / norm`, in place. Return the norm from **before** clipping, as a float.
#
# <details><summary>Hint</summary>
#
# The squared norm of the long vector is the sum of the squared entries of all gradients. Use `p.grad.mul_(factor)` to change a gradient in place.
#
# </details>

# %%
def clip_gradients(params, max_norm):
    params = [p for p in params if p.grad is not None]
    ### BEGIN SOLUTION
    norm = math.sqrt(sum(p.grad.pow(2).sum().item() for p in params))
    if norm > max_norm:
        for p in params:
            p.grad.mul_(max_norm / norm)
    return norm
    ### END SOLUTION

# %%
a, b = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(1))
a.grad, b.grad = torch.tensor([2.0, 3.0]), torch.tensor([6.0])
n = clip_gradients([a, b], max_norm=3.5)
assert math.isclose(n, 7.0, rel_tol=1e-6), f"sqrt(4 + 9 + 36) = 7, got {n}. One norm for all parameters, not one each"
assert torch.allclose(a.grad, torch.tensor([1.0, 1.5])) and torch.allclose(b.grad, torch.tensor([3.0])), "every gradient should be halved here"
clip_gradients([a, b], max_norm=100.0)
assert torch.allclose(a.grad, torch.tensor([1.0, 1.5])), "gradients below the limit must not change"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Rescue the network
#
# `Plain` stacks 30 layers with PyTorch's default initialization. It learns nothing. Write `Rescued` with the same `depth` and width, so that it reaches a loss below 0.1 within 150 steps.
#
# Use what you built: your `LayerNorm`, and shortcuts. The body of each block should be `x + relu(linear(norm(x)))`.
#
# <details><summary>Hint</summary>
#
# You need a first linear layer from 2 to `d` features, `depth` blocks (each a norm and a linear layer, stored in an `nn.ModuleList`), and a last linear layer from `d` to 1.
#
# </details>

# %%
class Plain(nn.Module):
    def __init__(self, depth=30, d=32):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(2, d)] + [nn.Linear(d, d) for _ in range(depth)])
        self.last = nn.Linear(d, 1)

    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        return self.last(x)

class Rescued(nn.Module):
    def __init__(self, depth=30, d=32):
        super().__init__()
        ### BEGIN SOLUTION
        self.first = nn.Linear(2, d)
        self.norms = nn.ModuleList(LayerNorm(d) for _ in range(depth))
        self.layers = nn.ModuleList(nn.Linear(d, d) for _ in range(depth))
        self.last = nn.Linear(d, 1)
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        x = self.first(x)
        for norm, layer in zip(self.norms, self.layers):
            x = x + torch.relu(layer(norm(x)))
        return self.last(x)
        ### END SOLUTION

# %%
g = torch.Generator().manual_seed(0)
X = torch.randn(400, 2, generator=g) * 1.2
T = ((X[:, 0] * X[:, 1]) > 0).float().unsqueeze(1)                # label 1 when both coordinates have the same sign

def final_loss(model, steps=150):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, peak=2e-3, warmup=15, total=steps, final=1e-4)
        loss = F.binary_cross_entropy_with_logits(model(X), T)
        opt.zero_grad(); loss.backward()
        if step == 0:
            layer = model.layers[1]
            model.first_grad = layer.weight.grad.norm().item() if hasattr(layer, "weight") else float("nan")
        clip_gradients(model.parameters(), 1.0)
        opt.step()
    return loss.item()

torch.manual_seed(0)
plain, rescued = Plain(), Rescued()
loss_plain, loss_rescued = final_loss(plain), final_loss(rescued)
print(f"plain:   loss {loss_plain:.3f}   (guessing: {math.log(2):.3f})   gradient of an early layer at step 0: {plain.first_grad:.1e}")
print(f"rescued: loss {loss_rescued:.3f}")
assert loss_plain > 0.6, "the plain network was expected to fail: did you change it?"
assert loss_rescued < 0.1, "still above 0.1: check that x is added back after every block"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A language model processes sentences of different lengths, padded to the same size, and later generates text one token at a time with a batch of one. Give two reasons why batch norm is awkward here and layer norm is not.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Batch norm's averages would depend on how many sentences in the batch reach a given position and on the padding, so each example's result would depend on its neighbors. At generation time there is no batch to average over, so it would have to rely on stored averages that may not fit. Layer norm uses only the features of the one token, so it behaves the same in every one of these situations.
# <!-- END SOLUTION -->
#
# **B.** Your training loss is 0.90 and your validation loss is 0.92, both far too high. A teammate suggests adding dropout. What do you say?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The gap between the two is tiny, so overfitting is not the problem; the model is underfitting. Dropout makes fitting harder and would raise the training loss further. Look at the learning rate, the gradient statistics, the capacity of the model and the length of training instead.
# <!-- END SOLUTION -->
#
# **C.** Why does the weight variance for ReLU need the factor 2, and what would happen after 30 layers without it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** ReLU sets half of the values to zero, and with them half of the mean square. The factor 2 makes up for that at each layer. Without it the mean square halves 30 times, so it falls to about one billionth, and the RMS, its square root, to about 0.00003 of the starting size. The gradient shrinks in the same way.
# <!-- END SOLUTION -->
