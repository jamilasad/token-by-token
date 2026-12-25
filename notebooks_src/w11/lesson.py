# %% [markdown]
# # Week 11 · Making deep networks train
#
# This notebook takes a 24-layer network that learns nothing, finds out why by measuring, and repairs it one step at a time.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Activation and gradient statistics through depth
# 2. A check of the variance argument behind Xavier and Kaiming initialization
# 3. Layer norm and batch norm by hand, compared with PyTorch
# 4. A deep network that does not train, then five versions of the repair
# 5. Dropout and weight decay on a model that overfits
# 6. AdamW's decay, a warmup-cosine schedule and gradient clipping by hand

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=3, sci_mode=False)

# %% [markdown]
# ## 1. Measure the signal
#
# We push random inputs through 20 random layers of 100 units and record the root mean square (RMS) after each one. The weights have standard deviation `g / sqrt(100)`, the same setup as the first figure on the lesson page.

# %%
def rms(x):
    return x.pow(2).mean().sqrt().item()

def signal_through(g, act, depth=20, n=100):
    """RMS of the activations and of the gradients at every layer."""
    torch.manual_seed(0)
    x = torch.randn(128, n)
    hs = []
    for _ in range(depth):
        W = torch.randn(n, n) * g / math.sqrt(n)
        x = act(x @ W) if hs else act(x.requires_grad_() @ W)
        x.retain_grad()                                  # keep the gradient of this in-between tensor
        hs.append(x)
    x.backward(torch.randn_like(x))                      # send a random gradient of size 1 back
    return [rms(h) for h in hs], [rms(h.grad) for h in hs]

settings = [("too small, g = 0.5", 0.5), ("Xavier, g = 1", 1.0), ("Kaiming, g = sqrt(2)", math.sqrt(2)), ("too large, g = 2.5", 2.5)]
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6), sharex=True)
for row, (name, act) in enumerate([("ReLU", torch.relu), ("tanh", torch.tanh)]):
    for label, g in settings:
        a, gr = signal_through(g, act)
        axes[row, 0].plot(range(1, 21), a, "o-", ms=3, label=label)
        axes[row, 1].plot(range(1, 21), gr, "o-", ms=3, label=label)
    for col, what in enumerate(["activations", "gradients"]):
        axes[row, col].set_yscale("log"); axes[row, col].set_title(f"{name}: RMS of {what}"); axes[row, col].axhline(1, color="k", lw=0.6)
axes[0, 0].legend(fontsize=8); axes[1, 0].set_xlabel("layer"); axes[1, 1].set_xlabel("layer")
plt.tight_layout(); plt.show()

# %% [markdown]
# Read the ReLU row first. A straight line on a logarithmic axis means "multiplied by the same factor at every layer". Only `g = sqrt(2)` stays level, forward and backward.
#
# Tanh with a large scale does not explode, because its output cannot exceed 1. Look at where the values sit instead:

# %%
torch.manual_seed(0)
fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
for ax, g in zip(axes, [1.0, 2.5]):
    x = torch.randn(1000, 100)
    for _ in range(10):
        x = torch.tanh(x @ (torch.randn(100, 100) * g / 10))
    ax.hist(x.flatten().numpy(), bins=60, color="#2747D4")
    ax.set_title(f"tanh, g = {g}: {(x.abs() > 0.97).float().mean():.0%} of units saturated"); ax.set_xlabel("activation after layer 10")
plt.show()

# %% [markdown]
# ## 2. Check the variance argument
#
# The derivation claims $\mathrm{Var}(z) = n\,\sigma^2\,\mathbb{E}[a^2]$, and that ReLU halves the mean square. Measure both.

# %%
torch.manual_seed(0)
n, sigma = 400, 0.03
a = torch.randn(5000, n) * 1.5                                 # inputs with mean square 2.25
z = a @ (torch.randn(n, 300) * sigma)
print("predicted Var(z):", round(n * sigma ** 2 * 1.5 ** 2, 3), "   measured:", round(z.var().item(), 3))
print("mean square of relu(z) / mean square of z:", round((torch.relu(z).pow(2).mean() / z.pow(2).mean()).item(), 3))

# %% [markdown]
# PyTorch has both initializations built in. The names `fan_in` and `fan_out` are the numbers of inputs and outputs. Remember that `weight` is stored as (outputs, inputs).

# %%
torch.manual_seed(0)
layer = nn.Linear(400, 100)
print(f"nn.Linear default      std {layer.weight.std():.4f}")
nn.init.xavier_normal_(layer.weight)
print(f"xavier_normal_         std {layer.weight.std():.4f}   formula sqrt(2/(400+100)) = {math.sqrt(2 / 500):.4f}")
nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
print(f"kaiming_normal_        std {layer.weight.std():.4f}   formula sqrt(2/400)       = {math.sqrt(2 / 400):.4f}")

# %% [markdown]
# Notice the first line. The default of `nn.Linear` is smaller than the Kaiming value. In a shallow network nobody notices. In section 4 it will stop a deep one completely.
#
# ## 3. Normalization by hand
#
# Layer norm: one mean and one variance per **row** (per example).

# %%
def layer_norm(x, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps)

torch.manual_seed(0)
x = torch.randn(5, 4) * torch.tensor([1., 0.5, 2., 1.5]) + torch.tensor([2., -1., 0.5, 4.])   # features with different scales
print("matches nn.LayerNorm:", torch.allclose(layer_norm(x), nn.LayerNorm(4)(x), atol=1e-6))
print("mean of each row:", layer_norm(x).mean(dim=1))
print("example 0 alone gives the same result as in the batch:", torch.allclose(layer_norm(x[:1]), layer_norm(x)[:1]))

# %% [markdown]
# Batch norm: one mean and one variance per **column** (per feature), and a running average for later. PyTorch updates the running values with weight 0.1 for the new batch, and uses the unbiased variance (dividing by $N-1$) for the stored one.

# %%
class BatchNorm:
    def __init__(self, d, momentum=0.1, eps=1e-5):
        self.mean, self.var = torch.zeros(d), torch.ones(d)
        self.momentum, self.eps, self.training = momentum, eps, True

    def __call__(self, x):
        if self.training:
            mean, var = x.mean(dim=0), x.var(dim=0, unbiased=False)
            self.mean = (1 - self.momentum) * self.mean + self.momentum * mean
            self.var = (1 - self.momentum) * self.var + self.momentum * x.var(dim=0, unbiased=True)
        else:
            mean, var = self.mean, self.var
        return (x - mean) / torch.sqrt(var + self.eps)

mine, ref = BatchNorm(4), nn.BatchNorm1d(4)
for step in range(100):                                        # "training": the running averages settle
    batch = torch.randn(16, 4) * torch.tensor([1., 0.5, 2., 1.5]) + torch.tensor([2., -1., 0.5, 4.])
    same = torch.allclose(mine(batch), ref(batch), atol=1e-5)
print("training mode matches:", same)
print("running mean:", mine.mean, "  (true means: 2, -1, 0.5, 4)")

mine.training = False; ref.eval()
print("evaluation mode matches:", torch.allclose(mine(x), ref(x), atol=1e-5))
print("one example alone now works:", mine(x[:1]))

# %% [markdown]
# In training mode, a batch of one example has nothing to compare with. PyTorch says so:

# %%
try:
    nn.BatchNorm1d(4)(x[:1])
except ValueError as e:
    print("ValueError:", e)

# %% [markdown]
# ## 4. A deep network that does not train
#
# Two spirals again, now with 24 hidden layers. The class has a switch for each repair, so that we can turn them on one at a time.

# %%
def make_spiral(n, seed, noise=0.05):
    g = torch.Generator().manual_seed(seed)
    t = (torch.arange(n) % 2).float().unsqueeze(1)
    u = torch.rand(n, 1, generator=g) * 0.95 + 0.05
    angle = u * 2.6 * math.pi + t * math.pi
    return 2 * torch.cat([u * torch.cos(angle), u * torch.sin(angle)], dim=1) + noise * torch.randn(n, 2, generator=g), t

class DeepMLP(nn.Module):
    def __init__(self, depth=24, d=48, kaiming=False, norm=False, residual=False):
        super().__init__()
        self.first = nn.Linear(2, d)
        self.blocks = nn.ModuleList(nn.Linear(d, d) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(d) if norm else nn.Identity() for _ in range(depth))
        self.last = nn.Linear(d, 1)
        self.residual = residual
        if kaiming:
            for layer in [self.first, *self.blocks]:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.first(x))
        for fc, norm in zip(self.blocks, self.norms):
            h = torch.relu(fc(norm(x)))
            x = x + h if self.residual else h
        return self.last(x)

X, T = make_spiral(400, seed=0)

def train(steps=200, lr=1e-3, **switches):
    torch.manual_seed(0)
    model = DeepMLP(**switches)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses, first_grads = [], None
    for step in range(steps):
        rows = torch.randint(0, len(X), (128,))
        loss = F.binary_cross_entropy_with_logits(model(X[rows]), T[rows])
        opt.zero_grad(); loss.backward()
        if step == 0:
            first_grads = [b.weight.grad.norm().item() for b in model.blocks]
        opt.step()
        losses.append(loss.item())
    return losses, first_grads

runs = {"PyTorch default": train()}
losses, grads = runs["PyTorch default"]
print("loss at the start and at the end:", round(losses[0], 4), round(losses[-1], 4), "   guessing 50/50 gives", round(math.log(2), 4))
print(f"gradient norm at step 0: block 1 {grads[0]:.1e}, block 24 {grads[-1]:.1e}")

# %% [markdown]
# The loss sits at $\ln 2$, the score for guessing. The gradient at the first block is smaller than at the last one by many orders of magnitude. The network is not learning slowly; its early layers receive nothing.
#
# Now turn on the repairs. This way of working, changing one ingredient at a time and measuring, is called an ablation.

# %%
runs["Kaiming"] = train(kaiming=True)
runs["Kaiming + norm"] = train(kaiming=True, norm=True)
runs["Kaiming + residual"] = train(kaiming=True, residual=True)
runs["all three"] = train(kaiming=True, norm=True, residual=True)

print(f"{'':20s} {'grad block 1':>12s} {'grad block 24':>14s} {'loss, step 1':>13s} {'loss, last 20':>14s}")
for name, (losses, grads) in runs.items():
    print(f"{name:20s} {grads[0]:12.1e} {grads[-1]:14.1e} {losses[0]:13.2f} {np.mean(losses[-20:]):14.4f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for name, (losses, grads) in runs.items():
    axes[0].plot(range(1, 25), grads, "o-", ms=3, label=name)
    axes[1].plot(np.convolve(losses, np.ones(10) / 10, mode="valid"), label=name)
axes[0].set_yscale("log"); axes[0].set_xlabel("block"); axes[0].set_title("Gradient norm at the first step"); axes[0].legend(fontsize=8)
axes[1].set_yscale("log"); axes[1].set_xlabel("training step"); axes[1].set_title("Loss (smoothed, log scale)")
plt.show()

# %% [markdown]
# What to notice:
#
# - **Kaiming** alone brings the gradient of the first block back and the network trains.
# - **Normalization without shortcuts** struggles here. It keeps the activations in range going forward, and yet the gradients still differ greatly between the first and the last block.
# - **Shortcuts without normalization** start with an enormous loss. Every block adds to the signal, so after 24 blocks the outputs are huge. Training spends its time undoing that.
# - **All three together** start learning at once, and the gradients of all blocks are of a similar size. Kaiming alone needs dozens of steps before its loss begins to drop, although on this easy task it ends lower.
#
# These are results for one small task, and other tasks can rank the middle rows differently. That the combination is dependable is the reason transformers use it.
#
# ## 5. Dropout and weight decay
#
# Dropout in training mode zeroes a fraction `p` and scales the rest up. In evaluation mode it does nothing.

# %%
torch.manual_seed(0)
drop = nn.Dropout(p=0.2)
ones = torch.ones(100_000)
out = drop(ones)
print("values that occur:", out.unique().tolist(), "  share of zeros:", round((out == 0).float().mean().item(), 3), "  mean:", round(out.mean().item(), 3))
print("in eval mode unchanged:", torch.equal(drop.eval()(ones), ones))

# %% [markdown]
# Now a task that invites overfitting: only 60 noisy training points and two layers of 64 units. We compare four settings on 1,000 validation points.

# %%
Xtr, Ttr = make_spiral(60, seed=0, noise=0.25)
Xva, Tva = make_spiral(1000, seed=1, noise=0.25)

def fit(p, decay, steps=800):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Dropout(p), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(p), nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=decay)
    curve = []
    for step in range(steps + 1):
        if step % 50 == 0:
            model.eval()
            with torch.no_grad():
                curve.append([F.binary_cross_entropy_with_logits(model(a), b).item() for a, b in [(Xtr, Ttr), (Xva, Tva)]])
            model.train()
        loss = F.binary_cross_entropy_with_logits(model(Xtr), Ttr)
        opt.zero_grad(); loss.backward(); opt.step()
    weights = math.sqrt(sum(p.pow(2).sum().item() for p in model.parameters()))
    return np.array(curve), weights

fig, ax = plt.subplots(figsize=(7, 3.8))
print(f"{'':24s} train   validation   size of all weights")
for name, p, decay, c in [("nothing", 0, 0, "#B3261E"), ("dropout 0.3", 0.3, 0, "#C2410C"), ("weight decay 1.0", 0, 1.0, "#2747D4"), ("both", 0.3, 1.0, "#17694A")]:
    curve, size = fit(p, decay)
    print(f"{name:24s} {curve[-1, 0]:.3f}   {curve[-1, 1]:.3f}        {size:.1f}")
    ax.plot(np.arange(len(curve)) * 50, curve[:, 1], color=c, label=name)
ax.set_xlabel("training step"); ax.set_ylabel("validation loss"); ax.set_ylim(0.3, 2.5); ax.legend(); ax.set_title("Same network, same 60 points")
plt.show()

# %% [markdown]
# With nothing to hold it back, the network reaches a training loss near zero while its validation loss climbs. Both tools accept a higher training loss in return for a better validation loss. The decay value of 1.0 is large because the data set is tiny; values between 0.01 and 0.1 are more typical starting points.
#
# ## 6. Three small tools, by hand
#
# ### AdamW applies the decay directly
#
# Give a weight a gradient of exactly zero. A plain Adam step would leave it alone. AdamW still shrinks it by the factor $1 - \eta\lambda$.

# %%
w = nn.Parameter(torch.tensor([2.0, -4.0]))
opt = torch.optim.AdamW([w], lr=0.1, weight_decay=0.05)
w.grad = torch.zeros(2)
opt.step()
print("after one step:", w.data, "   formula:", torch.tensor([2.0, -4.0]) * (1 - 0.1 * 0.05))

# %% [markdown]
# ### Warmup and cosine decay

# %%
def lr_at(step, peak, warmup, total, final):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / (total - warmup)
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * progress))

peak, warmup, total, final = 3e-3, 100, 1000, 3e-4
schedule = [lr_at(s, peak, warmup, total, final) for s in range(total)]

# the decay part against PyTorch's own scheduler
opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=peak)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warmup, eta_min=final)
reference = []
for _ in range(total - warmup):
    reference.append(opt.param_groups[0]["lr"])
    opt.step(); sched.step()
print("cosine part matches PyTorch:", np.allclose(schedule[warmup:], reference))

fig, ax = plt.subplots(figsize=(6.5, 2.8))
ax.plot(schedule, color="#17694A"); ax.axvspan(0, warmup, color="#FFC857", alpha=0.25, label="warmup")
ax.set_xlabel("training step"); ax.set_ylabel("learning rate"); ax.legend(); plt.show()

# %% [markdown]
# To use your own schedule, set the learning rate before each step: `for group in opt.param_groups: group["lr"] = lr_at(step, ...)`.
#
# ### Gradient clipping
#
# All gradients together form one long vector. If it is longer than the limit, scale everything down by the same factor.

# %%
p1, p2 = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
p1.grad, p2.grad = torch.tensor([3.0]), torch.tensor([4.0])
norm_before = torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=1.0)
print("norm before:", norm_before.item(), "   gradients after:", p1.grad, p2.grad)

# %% [markdown]
# ### Everything in one loop
#
# This is the shape of the training loop you will use for language models.

# %%
torch.manual_seed(0)
model = DeepMLP(kaiming=True, norm=True, residual=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
total, log = 200, []
for step in range(total):
    for group in opt.param_groups:
        group["lr"] = lr_at(step, peak=2e-3, warmup=20, total=total, final=2e-4)
    rows = torch.randint(0, len(X), (128,))
    loss = F.binary_cross_entropy_with_logits(model(X[rows]), T[rows])
    opt.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()
    log.append((loss.item(), grad_norm.item(), group["lr"]))
    if step in (0, 10, 50, 199):
        print(f"step {step:3d}   loss {log[-1][0]:.4f}   gradient norm {log[-1][1]:8.3f}   learning rate {log[-1][2]:.5f}")

# %% [markdown]
# ## Recap
#
# - Measure activations and gradients per layer before you guess.
# - $\sigma^2 = 1/n$ for tanh-like activations, $2/n$ for ReLU.
# - Layer norm works along each row. Batch norm works down each column and stores running averages for evaluation.
# - Shortcuts plus normalization make depth dependable.
# - Dropout and weight decay give up some training loss for a better validation loss.
# - AdamW, warmup, cosine decay and clipping make up the standard training recipe.
#
# Next: open the practice notebook and write these pieces yourself.
