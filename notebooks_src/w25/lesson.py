# %% [markdown]
# # Week 25 · Compute and scaling laws
#
# Before anyone starts a large training run, they do arithmetic. This notebook does that arithmetic, checks each rule of thumb on a tiny model where the truth can be measured, and then runs a miniature scaling study.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Parameters and bytes for several model shapes
# 2. The memory held by activations, measured
# 3. The "6 x parameters x tokens" rule, checked with an operation counter
# 4. Time and cost, from the measured speed of a tiny model to a real run
# 5. Data-parallel training, simulated with four copies of a model
# 6. Loss against model size, with a power law fitted to it
# 7. A compute-optimal experiment: one budget, five ways to spend it
#
# **How the real thing differs.** Real scaling studies train transformers on text for thousands of GPU-hours. We train very small networks on a synthetic language whose best possible loss we can compute. The reasoning is the same, the numbers are not.

# %%
import copy, math, time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
torch.set_num_threads(2)

# %% [markdown]
# ## 1. Parameters and bytes
#
# The formula from week 24, for GPT-2-shaped models with tied weights. Training with AdamW in 32-bit needs four numbers per parameter: the weight, its gradient, and Adam's two running averages. At 4 bytes each that makes 16 bytes per parameter.

# %%
def n_params(V, T, L, d):
    return V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d

shapes = {"GPT-2 small": (50257, 1024, 12, 768), "GPT-2 XL": (50257, 1024, 48, 1600), "a 7-billion shape": (50257, 4096, 32, 4260), "our tiny model": (256, 64, 4, 128)}
print(f"{'':>20} {'parameters':>16} {'weights, 32-bit':>16} {'16-bit':>10} {'training state':>15}")
for name, s in shapes.items():
    P = n_params(*s)
    print(f"{name:>20} {P:16,} {4 * P / 1e9:13.3f} GB {2 * P / 1e9:7.3f} GB {16 * P / 1e9:12.3f} GB")

# %% [markdown]
# Only running a model is cheap: 2 bytes per parameter in 16-bit. Training it takes eight times as much before a single token has been processed. A 7-billion model needs 14 GB to run and about 112 GB for the training state.
#
# ## 2. Activations
#
# The backward pass needs intermediate results of the forward pass, so PyTorch keeps them. This memory depends on the batch, not only on the model. Let us measure it. PyTorch lets us watch every tensor that is saved for the backward pass. We add up their sizes and count each piece of storage once.

# %%
class Block(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.h, self.ln1, self.ln2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in self.qkv(self.ln1(x)).split(D, dim=2)]
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))

class GPT(nn.Module):
    def __init__(self, V, T, L, d):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks, self.ln, self.head = nn.ModuleList([Block(d) for _ in range(L)]), nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        self.head.weight = self.tok.weight
        nn.init.normal_(self.tok.weight, std=0.02)
    def forward(self, ids, targets):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return F.cross_entropy(self.head(self.ln(x)).flatten(0, 1), targets.flatten())

def saved_bytes(model, B, T, V):
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen = {}
    def pack(t):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in params:
            seen[ptr] = t.untyped_storage().nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = model(torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T)))
    return sum(seen.values())

V, T, L, d = shapes["our tiny model"]
tiny = GPT(V, T, L, d)
print("formula", f"{n_params(V, T, L, d):,}", "  actual", f"{sum(p.numel() for p in tiny.parameters()):,}")
for B in [4, 8, 16, 32]:
    m = saved_bytes(tiny, B, T, V)
    print(f"batch {B:2d}: {m / 1e6:6.2f} MB saved, that is {m / 4 / (B * T * L * d):.1f} numbers per token, layer and unit of width")

# %% [markdown]
# Activation memory doubles when the batch doubles. For this kind of block it is roughly $16 \times L \times d$ numbers per token, plus a part for the output layer that matters here because the vocabulary is large compared with the width. Memory optimizers attack this number: 16-bit activations halve it, and *checkpointing* throws activations away and recomputes them, trading time for memory.
#
# ## 3. How much arithmetic?
#
# A **FLOP** is one floating-point operation: one addition or one multiplication. A matrix with $P$ weights applied to one token does $P$ multiplications and about $P$ additions, so $2P$ FLOPs. The backward pass costs about twice the forward pass, because it computes gradients for the weights *and* for the inputs. In total about $6P$ per token:
#
# $$\text{training FLOPs} \approx 6 \times P \times N$$
#
# with $N$ the number of training tokens. PyTorch can count the real operations, so we check the rule.

# %%
def written_out_attention(q, k, v, is_causal=True):
    """The counter does not look inside the fused routine, so for counting we spell attention out."""
    T = q.shape[-2]
    s = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v

def count_flops(model, B, T, V):
    fused = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = written_out_attention
    with FlopCounterMode(display=False) as c:
        loss = model(torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T)))
        fwd = c.get_total_flops()
        loss.backward()
    F.scaled_dot_product_attention = fused
    return fwd, c.get_total_flops()

for name, (V_, T_, L_, d_) in {"width 64": (256, 64, 4, 64), "width 128": (256, 64, 4, 128), "width 256": (256, 64, 4, 256), "width 128, context 512": (256, 512, 4, 128)}.items():
    m = GPT(V_, T_, L_, d_); P = sum(p.numel() for p in m.parameters())
    fwd, total = count_flops(m, 2, T_, V_)
    print(f"{name:>23}: forward {fwd / (2 * T_) / P:.2f} P per token, forward and backward {total / (2 * T_) / P:.2f} P per token")

# %% [markdown]
# Close to 2 and 6. The last row is higher, because the rule leaves out the attention scores themselves, whose cost grows with the context length. For large models with a moderate context that part is small, and this is why the rule is good enough for planning. (The position table counts as parameters and does no arithmetic, which pulls the number down a little.)
#
# ## 4. From FLOPs to hours and money
#
# First the honest measurement: how many tokens per second does our tiny model train at on this machine?

# %%
opt = torch.optim.AdamW(tiny.parameters(), lr=1e-3)
def step(B=16):
    opt.zero_grad(); tiny(torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T))).backward(); opt.step()
step(); t0 = time.perf_counter(); n = 0
while time.perf_counter() - t0 < 1.5:
    step(); n += 1
tok_s = n * 16 * T / (time.perf_counter() - t0)
P_tiny = n_params(V, T, L, d)
flops_s = 6 * P_tiny * tok_s
print(f"tiny model: {tok_s:,.0f} tokens per second, about {flops_s / 1e9:.1f} billion FLOPs per second (varies with your machine)")
days = 6 * n_params(*shapes['GPT-2 small']) * 10e9 / flops_s / 86400
print(f"GPT-2 small on 10 billion tokens at that rate: {days:,.0f} days")

# %% [markdown]
# Now a planning function for rented GPUs. The speed and the price are **example values that we made up for the arithmetic**. Replace them with numbers from your own provider. "Sustained" speed means what the training code really achieves, often between a third and a half of the peak on the data sheet.

# %%
def plan(P, N, sustained=1.5e14, gpus=8, dollars_per_gpu_hour=2.0):
    flops = 6 * P * N
    gpu_hours = flops / sustained / 3600
    return dict(flops=flops, gpu_hours=gpu_hours, days=gpu_hours / gpus / 24, dollars=gpu_hours * dollars_per_gpu_hour)

for name, P, N in [("124M on 10B tokens", 124e6, 10e9), ("1.6B on 100B tokens", 1.56e9, 100e9), ("7B on 1T tokens", 7e9, 1e12)]:
    r = plan(P, N)
    print(f"{name:>20}: {r['flops']:.1e} FLOPs   {r['gpu_hours']:12,.0f} GPU-hours   {r['days']:9,.1f} days on 8 GPUs   ${r['dollars']:12,.0f}")

# %% [markdown]
# Two uses of such a table. It tells you what is out of reach before you spend anything. And it shows what a mistake costs: with the made-up price, a bug that ruins the last run costs as much as thousands of small tests.
#
# ## 5. Data-parallel training
#
# Put a full copy of the model on each of $W$ GPUs, give each a different slice of the batch, average the gradients, and let every copy take the same step. We simulate four workers with four copies of the model in one process.

# %%
torch.manual_seed(1)
W = 4
master = GPT(V, T, 2, 64)
workers = [copy.deepcopy(master) for _ in range(W)]
x, y = torch.randint(0, V, (32, T)), torch.randint(0, V, (32, T))

master(x, y).backward()                                      # the whole batch on one machine
for w, model in enumerate(workers):                          # each worker sees 8 of the 32 sequences
    model(x[w::W], y[w::W]).backward()

flat = lambda m: torch.cat([p.grad.flatten() for p in m.parameters()])
print("worker 0 alone differs from the full gradient by", f"{((flat(workers[0]) - flat(master)).norm() / flat(master).norm()).item():.2f}", "(relative)")

def all_reduce_mean(models):
    """What the network does in a real cluster: every copy ends up with the average gradient."""
    for ps in zip(*[m.parameters() for m in models]):
        avg = sum(p.grad for p in ps) / len(models)
        for p in ps:
            p.grad = avg.clone()

all_reduce_mean(workers)
print("after averaging, the largest difference is     ", f"{(flat(workers[0]) - flat(master)).abs().max().item():.1e}")

# %% [markdown]
# Equal up to rounding. If the copies start equal and always apply equal gradients, they stay equal without ever sending weights to each other. We check that over several steps.

# %%
opts = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in workers]
for s in range(5):
    x, y = torch.randint(0, V, (32, T)), torch.randint(0, V, (32, T))
    for w, m in enumerate(workers):
        m.zero_grad(); m(x[w::W], y[w::W]).backward()
    all_reduce_mean(workers)
    for o in opts:
        o.step()
weights = [torch.cat([p.detach().flatten() for p in m.parameters()]) for m in workers]
print("copies identical after 5 steps:", all(torch.equal(weights[0], w) for w in weights[1:]))

# %% [markdown]
# With $W$ workers and $B$ sequences each, the **effective batch size** is $W \times B$. What stops the speed-up from being perfect is the averaging: every step sends all gradients over the network.
#
# ## 6. Loss against model size
#
# For a small scaling study we need data whose best possible loss is known. So we build a synthetic language with 24 tokens. The next token depends on the two before it, through a fixed random network (the "teacher"). Since we know the true probabilities, we can compute the **entropy** of the language: the loss of a perfect model. No model can go lower.

# %%
torch.set_num_threads(1)                                     # tiny matrices: one thread is faster
Vs = 24
g = torch.Generator().manual_seed(0)
Ea, Eb = torch.randn(Vs, 12, generator=g), torch.randn(Vs, 12, generator=g)
M1, M2 = torch.randn(24, 64, generator=g), torch.randn(64, Vs, generator=g)
pairs = torch.cartesian_prod(torch.arange(Vs), torch.arange(Vs))
teacher = torch.softmax(torch.tanh(torch.cat([Ea[pairs[:, 0]], Eb[pairs[:, 1]]], 1) @ M1 * 0.45) @ M2 * 0.28, dim=1)   # (576, 24)
floor = -(teacher * teacher.log()).sum(1).mean().item()      # contexts are drawn evenly
print(f"best possible loss: {floor:.3f}    loss of a uniform guess: {math.log(Vs):.3f}")

def sample_batch(n, gen):
    c = torch.randint(0, Vs * Vs, (n,), generator=gen)
    return c, torch.multinomial(teacher[c], 1, generator=gen)[:, 0]

class Student(nn.Module):
    """The neural language model of week 15: two embeddings, one hidden layer."""
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Embedding(Vs, width); self.hid = nn.Linear(2 * width, 2 * width); self.out = nn.Linear(2 * width, Vs)
    def forward(self, c):
        return self.out(F.gelu(self.hid(self.emb(pairs[c]).flatten(1))))

def true_loss(m):
    """Exact expected loss over all 576 contexts: no sampling noise."""
    with torch.no_grad():
        return -(teacher * F.log_softmax(m(torch.arange(Vs * Vs)), dim=1)).sum(1).mean().item()

def train_student(width, steps, seed=0, B=256, lr=1e-2):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed + 100)
    m = Student(width); opt = torch.optim.Adam(m.parameters(), lr=lr)
    for s in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr * min(1, (s + 1) / 20) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        c, t = sample_batch(B, gen)
        opt.zero_grad(); F.cross_entropy(m(c), t).backward(); opt.step()
    return true_loss(m), sum(p.numel() for p in m.parameters())

# %%
widths = [1, 2, 3, 4, 6, 8, 12, 16]
res = [train_student(w, 600, B=128) for w in widths]
sizes = np.array([p for _, p in res]); losses = np.array([l for l, _ in res])
for w, p, l in zip(widths, sizes, losses):
    print(f"width {w:2d}   {p:6,} parameters   loss {l:.3f}   above the floor by {l - floor:.3f}")

# %% [markdown]
# Each increase in size helps, and each helps less than the one before. That is the shape of a **power law**: $\text{loss} - \text{floor} = a P^{-b}$. Take logarithms of both sides:
#
# $$\log(\text{loss} - \text{floor}) = \log a - b \log P$$
#
# This is a straight line, with slope $-b$. So we fit a line to the logarithms. We hide the two largest models from the fit and use them to test the prediction.

# %%
def fit_power(P, excess):
    slope, intercept = np.polyfit(np.log(P), np.log(excess), 1)
    return math.exp(intercept), -slope

a, b = fit_power(sizes[:6], losses[:6] - floor)
a0, b0 = fit_power(sizes[:6], losses[:6])                    # a common shortcut: forget the floor
print(f"with the floor   : loss = {floor:.3f} + {a:.2f} * P^-{b:.2f}")
print(f"without the floor: loss = {a0:.2f} * P^-{b0:.3f}")
grid = np.logspace(2, 6, 100)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
ax[0].loglog(sizes[:6], losses[:6] - floor, "o", color="#2747D4", label="fitted"); ax[0].loglog(sizes[6:], losses[6:] - floor, "s", color="#17694A", label="held back")
ax[0].loglog(grid[:45], a * grid[:45] ** -b, color="#999999"); ax[0].set_xlabel("parameters"); ax[0].set_ylabel("loss above the floor"); ax[0].legend(); ax[0].set_title("A straight line on log-log axes")
ax[1].semilogx(sizes, losses, "o", color="#2747D4"); ax[1].semilogx(grid, floor + a * grid ** -b, color="#17694A", label="fit with floor")
ax[1].semilogx(grid, a0 * grid ** -b0, color="#B3261E", label="fit without floor"); ax[1].axhline(floor, color="#999999", ls=":", label="best possible")
ax[1].set_xlabel("parameters"); ax[1].set_ylabel("loss"); ax[1].legend(); ax[1].set_title("Same data, two extrapolations"); plt.tight_layout(); plt.show()
for p, l in zip(sizes[6:], losses[6:]):
    print(f"{p:,} parameters: measured {l:.3f}   with floor {floor + a * p ** -b:.3f}   without floor {a0 * p ** -b0:.3f}")
print(f"at one million parameters the fit without a floor predicts {a0 * 1e6 ** -b0:.2f}, and nothing can beat {floor:.2f}")

# %% [markdown]
# Two lessons.
#
# - Close to the data, both fits look reasonable, and neither is exact: the held-back models do better than the fit with the floor predicts, so six small models did not pin down the slope. Far from the data, the fit without a floor predicts a loss that is impossible. On real text nobody knows the floor, so it has to be estimated, and extrapolations inherit that uncertainty.
# - Any fit is only as good as its conditions. These models all saw the same number of tokens. A much bigger model would need more data to keep up with the line.
#
# ## 7. One budget, several ways to spend it
#
# Training cost is proportional to parameters times tokens. Fix that product. A large model then gets few tokens and a small model gets many. Which one ends with the lowest loss?

# %%
def spend(budget, width, B=64, seeds=2):
    P = sum(p.numel() for p in Student(width).parameters())
    steps = int(budget / P)
    return P, steps * B, float(np.mean([train_student(width, steps, seed=s, B=B)[0] for s in range(seeds)]))

fronts = {C: [spend(C, w) for w in (4, 8, 12, 16, 32)] for C in (1e5, 4e5)}
plt.figure(figsize=(6, 3.8))
for (C, rows), color in zip(fronts.items(), ["#B3261E", "#17694A"]):
    P, N, Ls = map(np.array, zip(*rows)); k = int(Ls.argmin())
    plt.semilogx(P, Ls, "o-", color=color, label=f"budget {6 * C * 64:.0e} FLOPs"); plt.semilogx(P[k], Ls[k], "*", ms=17, color=color)
    print(f"budget {6 * C * 64:.1e} FLOPs")
    for p, n, l in rows:
        print(f"   {p:6,} parameters on {n:8,} tokens   loss {l:.3f}" + ("   <- best" if l == Ls.min() else ""))
plt.xlabel("parameters"); plt.ylabel("final loss"); plt.legend(); plt.title("Too small, too big, and in between"); plt.show()

# %% [markdown]
# Each budget gives a curve with a low point in the middle. On the left, the model is too small to express the language, however long it trains. On the right, it is large enough and has seen too few tokens.
#
# Compare the two ends of the curves. With the small budget, the smallest model is practically as good as the best one. With four times the budget it is clearly behind, while the larger models have caught up. More budget favors larger models. The star sits on the same size both times, because our grid of sizes is coarse, the curves are shallow near the bottom, and two seeds leave noise of a few hundredths. Do not read much into which exact point carries it.
#
# The tokens-per-parameter ratio at our minimum has nothing to do with the "about twenty" reported for transformers on text. The ratio depends on the data, the architecture and the training recipe. What carries over is the method.
#
# ## On your own machine
#
# PyTorch's `DistributedDataParallel` does the averaging of section 5 across real GPUs, one process per GPU. This block is not executed here.
#
# ```python
# # start with:  torchrun --nproc_per_node=8 train.py
# import os, torch, torch.distributed as dist
# from torch.nn.parallel import DistributedDataParallel as DDP
#
# dist.init_process_group("nccl")
# rank = int(os.environ["LOCAL_RANK"])
# torch.cuda.set_device(rank)
# model = DDP(GPT(config).to(rank), device_ids=[rank])
#
# for x, y in loader_for(rank):               # every process reads a different part of the data
#     loss = model(x.to(rank), y.to(rank))
#     loss.backward()                         # gradients are averaged across GPUs in here
#     opt.step(); opt.zero_grad(set_to_none=True)
# dist.destroy_process_group()
# ```
#
# ## Recap
#
# - Weights take 2 or 4 bytes per parameter; AdamW training in 32-bit takes 16, plus activations that grow with the batch.
# - Training costs about $6PN$ FLOPs. Dividing by sustained speed gives time, and time gives money.
# - Averaged worker gradients equal the full-batch gradient, so copies that start equal stay equal.
# - Loss above the floor falls roughly as a power of model size. Fit it on log-log axes, and distrust the line far from the data.
# - For a fixed budget there is a best model size, and larger budgets favor larger models.
#
# Next: open the practice notebook and write these pieces yourself.
