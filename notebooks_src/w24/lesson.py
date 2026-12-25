# %% [markdown]
# # Week 24 · Reproducing GPT-2
#
# This notebook builds a model with the exact structure of GPT-2, and the training recipe around it, at a size a laptop can train in seconds. The class would become the real 124-million-parameter model if you changed one line: the configuration.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. The configuration and the model class
# 2. A parameter-count formula, checked on the tiny model and then evaluated for the real one
# 3. Weight tying and initialization, with the "loss at step zero" check
# 4. Optimizer groups, the learning-rate schedule, gradient clipping
# 5. Gradient accumulation, tested against one large batch
# 6. Number formats and fused attention
# 7. A full training run, with and without warmup

# %%
import math, time
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)

# %% [markdown]
# ## 1. The configuration and the model
#
# Five numbers describe the architecture. Everything else follows from them.

# %%
@dataclass
class GPTConfig:
    vocab_size: int = 50257
    context: int = 1024
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768

gpt2_small = GPTConfig()                                     # the defaults are the 124M model
tiny = GPTConfig(vocab_size=128, context=64, n_layer=4, n_head=4, d_model=64)
print(gpt2_small); print(tiny)

# %% [markdown]
# The block is the pre-norm block of week 20: normalize, attend, add; normalize, feed-forward, add. Two things are new.
#
# - One linear layer produces queries, keys and values together, and we split its output in three.
# - The layers that write into the residual stream are marked with `writes_residual`, because their initialization is special.

# %%
class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head = c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.proj.writes_residual = True

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = [t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)      # the fused kernel, see section 6
        return self.proj(y.transpose(1, 2).reshape(B, T, D))

class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up = nn.Linear(c.d_model, 4 * c.d_model)
        self.down = nn.Linear(4 * c.d_model, c.d_model)
        self.down.writes_residual = True

    def forward(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(c.d_model), Attention(c)
        self.ln2, self.mlp = nn.LayerNorm(c.d_model), MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

# %%
class GPT(nn.Module):
    def __init__(self, c, tie=True):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.pos = nn.Embedding(c.context, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if tie:
            self.head.weight = self.tok.weight               # one tensor, used in two places
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            std = 0.02
            if getattr(m, "writes_residual", False):
                std *= (2 * self.c.n_layer) ** -0.5
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids, targets=None):
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.tok(ids) + self.pos(pos)
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

model = GPT(tiny)
logits, loss = model(torch.randint(0, 128, (2, 10)), torch.randint(0, 128, (2, 10)))
print("logits:", tuple(logits.shape), "  loss:", round(loss.item(), 3))

# %% [markdown]
# ## 2. Count the parameters with a formula
#
# With width $d$, vocabulary $V$, context $T$ and $L$ layers:
#
# | Part | Parameters |
# |---|---|
# | token embedding | $V d$ |
# | position embedding | $T d$ |
# | attention, per block | $4d^2 + 4d$ |
# | feed-forward, per block | $8d^2 + 5d$ |
# | two layer norms, per block | $4d$ |
# | final layer norm | $2d$ |
# | output layer | $0$ if tied, $V d$ if not |
#
# First we check the formula against the real count of the tiny model.

# %%
def count_formula(c, tied=True):
    d = c.d_model
    parts = {
        "token embedding": c.vocab_size * d,
        "position embedding": c.context * d,
        "attention": c.n_layer * (4 * d * d + 4 * d),
        "feed-forward": c.n_layer * (8 * d * d + 5 * d),
        "layer norms": c.n_layer * 4 * d + 2 * d,
        "output layer": 0 if tied else c.vocab_size * d,
    }
    return parts, sum(parts.values())

def count_actual(m):
    return sum(p.numel() for p in m.parameters())            # a shared tensor is counted once

for tie in [True, False]:
    print(f"tied={tie!s:5}  formula {count_formula(tiny, tie)[1]:,}   actual {count_actual(GPT(tiny, tie)):,}")

# %% [markdown]
# They agree, so we can trust the formula where we cannot build the model. (You could build it: 124M parameters need about half a gigabyte.)

# %%
parts, total = count_formula(gpt2_small)
for name, n in parts.items():
    print(f"{name:>20} {n:12,}  {100 * n / total:5.1f}%")
print(f"{'total':>20} {total:12,}")
print(f"without weight tying: {count_formula(gpt2_small, tied=False)[1]:,}")

# %% [markdown]
# That is the number behind the name "GPT-2 124M". Two thirds of the parameters are in the blocks, and most of those are in the feed-forward layers. The token embedding alone is 31%, which is why tying it to the output layer matters so much at this size.
#
# ## 3. Tying and initialization
#
# Tied means the same tensor in memory, not two equal copies. Change one and the other changes, and gradients from both uses add up.

# %%
model = GPT(tiny)
print("same memory:", model.head.weight.data_ptr() == model.tok.weight.data_ptr())
with torch.no_grad():
    keep = model.tok.weight[5, 0].item()
    model.tok.weight[5, 0] = 123.0
    print("changed the embedding; the output layer now holds:", model.head.weight[5, 0].item())
    model.tok.weight[5, 0] = keep

# %% [markdown]
# ### The residual stream and the extra scaling
#
# Each block adds two outputs to the residual stream. If they behave like independent random vectors, variances add, and after $2L$ additions the spread has grown by about $\sqrt{2L}$. Dividing the initial weights of the layers that write to the stream by $\sqrt{2L}$ cancels that growth. We measure it on a deep, narrow model.

# %%
def residual_spread(scale_residual, n_layer=24):
    torch.manual_seed(0)
    c = GPTConfig(vocab_size=128, context=64, n_layer=n_layer, n_head=4, d_model=64)
    m = GPT(c)
    if not scale_residual:
        for mod in m.modules():
            if getattr(mod, "writes_residual", False):
                mod.weight.data *= (2 * n_layer) ** 0.5       # undo the extra factor
    ids = torch.randint(0, 128, (8, 64))
    spreads = []
    with torch.no_grad():
        x = m.tok(ids) + m.pos(torch.arange(64))
        spreads.append(x.std().item())
        for b in m.blocks:
            x = b(x); spreads.append(x.std().item())
    return spreads

plain, scaled = residual_spread(False), residual_spread(True)
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.plot(plain, color="#B3261E", label="0.02 everywhere"); ax.plot(scaled, color="#17694A", label="residual layers scaled by 1/sqrt(2L)")
ax.set_xlabel("after block"); ax.set_ylabel("spread of the residual stream"); ax.set_ylim(0); ax.legend(); ax.set_title("At initialization, 24 blocks")
plt.show()
print(f"growth from first to last: {plain[-1] / plain[0]:.2f} times without scaling, {scaled[-1] / scaled[0]:.2f} times with it")

# %% [markdown]
# ### The check at step zero
#
# A fresh model knows nothing, so it should give every token about the same probability, $1/V$. The cross-entropy of that is $-\ln(1/V) = \ln V$. If the first loss you see is far above $\ln V$, the model starts out confidently wrong and something in the initialization is off.

# %%
print("GPT-2 vocabulary: ln(50257) =", round(math.log(50257), 2))
for V in [128, 1000, 4000]:
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=V, context=64, n_layer=4, n_head=4, d_model=64))
    ids, tgt = torch.randint(0, V, (16, 64)), torch.randint(0, V, (16, 64))
    good = m(ids, tgt)[1].item()
    with torch.no_grad():
        m.tok.weight *= 50                                   # std 1.0, PyTorch's default for embeddings
    bad = m(ids, tgt)[1].item()
    print(f"V = {V:5d}   ln V = {math.log(V):.2f}   first loss {good:.2f}   with embeddings at std 1.0: {bad:.2f}")

# %% [markdown]
# The last column shows a mistake people really make. With tied weights, leaving the embedding at PyTorch's default spread of 1.0 makes the logits far too large.
#
# ## 4. The optimizer recipe
#
# ### Decay matrices, leave the rest alone
#
# Weight decay (week 11) pulls weights toward zero. It makes sense for matrices, where many small weights share the work. For biases and layer-norm gains there is one number per channel, and pulling it to zero only hurts. The usual rule: a parameter is decayed if it has two or more dimensions.

# %%
def make_optimizer(model, lr, weight_decay=0.1):
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

opt = make_optimizer(GPT(tiny), lr=1e-3)
for g in opt.param_groups:
    print(f"weight decay {g['weight_decay']}: {len(g['params'])} tensors, {sum(p.numel() for p in g['params']):,} numbers")

# %% [markdown]
# ### Warmup, then a cosine

# %%
def lr_at(step, max_lr, warmup, total, min_ratio=0.1):
    if step < warmup:
        return max_lr * (step + 1) / warmup                  # rise in a straight line; never exactly zero
    if step >= total:
        return max_lr * min_ratio
    t = (step - warmup) / (total - warmup)                   # 0 at the end of warmup, 1 at the end
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))

steps = range(300)
plt.figure(figsize=(5.6, 2.8)); plt.plot(steps, [lr_at(s, 6e-4, 30, 300) for s in steps], color="#2747D4")
plt.xlabel("step"); plt.ylabel("learning rate"); plt.title("30 steps of warmup, then cosine decay to a tenth"); plt.show()
print("step 0:", lr_at(0, 6e-4, 30, 300), "  step 29:", lr_at(29, 6e-4, 30, 300), "  step 165:", round(lr_at(165, 6e-4, 30, 300), 6))

# %% [markdown]
# ### Clipping
#
# Treat the gradients of all parameters as one long vector and measure its length, the **global norm**. If it is longer than the limit, shrink the whole vector to the limit. The direction does not change. PyTorch returns the length *before* clipping, which is worth logging: a sudden spike is an early sign of trouble.

# %%
torch.manual_seed(0)
m = GPT(tiny)
loss = m(torch.randint(0, 128, (4, 32)), torch.randint(0, 128, (4, 32)))[1]
(loss * 20).backward()                                       # an artificially large gradient
before = torch.cat([p.grad.flatten() for p in m.parameters()])
norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
after = torch.cat([p.grad.flatten() for p in m.parameters()])
print(f"norm before {norm:.2f}   after {after.norm():.4f}   cosine between them {F.cosine_similarity(before, after, dim=0):.6f}")

# %% [markdown]
# ## 5. Gradient accumulation
#
# If a batch of 32 does not fit in memory, run four micro-batches of 8 and let the gradients add up before the optimizer steps. PyTorch adds gradients by default. One detail is easy to get wrong: the loss is a *mean* over the batch, so each micro-batch loss must be divided by the number of micro-batches. We test all three versions.

# %%
torch.manual_seed(0)
m = GPT(tiny)
ids, tgt = torch.randint(0, 128, (32, 64)), torch.randint(0, 128, (32, 64))

def grads(loss_pieces):
    m.zero_grad(set_to_none=True)
    for x, y, factor in loss_pieces:
        (m(x, y)[1] * factor).backward()
    return torch.cat([p.grad.flatten() for p in m.parameters()])

full = grads([(ids, tgt, 1.0)])
micro = [(ids[i:i + 8], tgt[i:i + 8]) for i in range(0, 32, 8)]
right = grads([(x, y, 1 / 4) for x, y in micro])
wrong = grads([(x, y, 1.0) for x, y in micro])
print("largest difference, scaled losses:", f"{(right - full).abs().max():.1e}", "  compared with a gradient of size", f"{full.abs().max():.1e}")
print("without the division, the gradient is", round((wrong.norm() / full.norm()).item(), 3), "times too long")

# %% [markdown]
# The accumulated gradient equals the large-batch gradient up to rounding. It costs the same amount of computation. What you save is memory.
#
# Why want a large batch at all? Because the gradient of a small batch is a noisy estimate. The noise shrinks like $1/\sqrt{B}$, as with any average. We measure it on the model above.

# %%
pool_x, pool_y = torch.randint(0, 128, (512, 16)), torch.randint(0, 128, (512, 16))
pool_y[:, :] = (pool_x + 1) % 128                            # something learnable, so there is a real signal
def one_grad(idx):
    m.zero_grad(set_to_none=True); m(pool_x[idx], pool_y[idx])[1].backward()
    return torch.cat([p.grad.flatten() for p in m.parameters()])
reference = one_grad(torch.arange(512))
sizes, noise = [1, 2, 4, 8, 16, 32, 64], []
for B in sizes:
    errs = [(one_grad(torch.randint(0, 512, (B,))) - reference).norm().item() ** 2 for _ in range(12)]
    noise.append(math.sqrt(np.mean(errs)) / reference.norm().item())
plt.figure(figsize=(5, 3.2)); plt.loglog(sizes, noise, "o-", color="#2747D4", label="measured")
plt.loglog(sizes, [noise[0] / math.sqrt(b) for b in sizes], ":", color="#B3261E", label="1/sqrt(B)")
plt.xlabel("sequences in the batch"); plt.ylabel("noise / signal"); plt.legend(); plt.title("Bigger batches give steadier gradients"); plt.show()

# %% [markdown]
# ## 6. Speed: number formats and fused attention
#
# A number in memory has bits for its size (the exponent) and bits for its digits. Compare the three formats used in training.

# %%
for t in [torch.float32, torch.float16, torch.bfloat16]:
    f = torch.finfo(t)
    print(f"{str(t):>15}  bytes {f.bits // 8}   largest {f.max:.1e}   smallest normal {f.tiny:.1e}   step after 1.0: {f.eps:.1e}")
small = torch.tensor(1e-8)
print("\n1e-8 stored as float16:", small.to(torch.float16).item(), "    as bfloat16:", small.to(torch.bfloat16).item())
print("1 + 0.001 in bfloat16:", (torch.tensor(1.0, dtype=torch.bfloat16) + 0.001).item())

# %% [markdown]
# `float16` turns small gradients into zero, which is why it needs *loss scaling*: multiply the loss by a large number and divide the gradients by it later. `bfloat16` covers the same range as `float32` and is coarse instead: adding 0.001 to 1 does nothing. That is why the optimizer keeps the weights themselves in `float32`, and only the matrix multiplications run in 16 bits. That is **mixed precision**.

# %%
m = GPT(tiny)
x = torch.randint(0, 128, (4, 64))
with torch.autocast("cpu", dtype=torch.bfloat16):
    logits, _ = m(x)
print("weights are", m.tok.weight.dtype, "  logits came out as", logits.dtype)
plain32, _ = m(x)
print("largest difference between the two sets of logits:", f"{(logits.float() - plain32).abs().max().item():.1e}")

# %% [markdown]
# **Fused attention.** Written out, attention creates the whole $T \times T$ score matrix, masks it, applies softmax and multiplies. The fused version does the same arithmetic in one kernel without keeping that matrix. Same numbers, less memory traffic.

# %%
def manual_attention(q, k, v):
    T = q.shape[-2]
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v

q, k, v = [torch.randn(8, 4, 512, 32) for _ in range(3)]
def timed(fn, n=8):
    fn(); t0 = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t0) / n * 1000
fused = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("same result:", torch.allclose(manual_attention(q, k, v), fused(), atol=1e-5))
print(f"manual {timed(lambda: manual_attention(q, k, v)):.1f} ms    fused {timed(fused):.1f} ms   (this laptop; the ratio depends on the hardware)")

# %% [markdown]
# ## 7. A full run
#
# The corpus is a short story written for this notebook. We use bytes as tokens. It is far too small for a useful model; the point is to watch the recipe work. The last tenth is held out.

# %%
STORY = """
The lamp at the end of the pier had not been lit for eleven years when Oda moved into the keeper's house. The village had grown used to the dark. Boats came home before sunset, or they waited outside the bay until morning, and nobody spoke of it.
Oda was a mender of clocks. She had bought the house because it was cheap and because it was quiet. On the first evening she climbed the stairs of the tower with a candle, and she found the great lamp under a sheet, and beside it a wheel, a chain and a weight. It was a clock, she saw, a very large one. The weight fell, the wheel turned, and the lamp went round.
In the morning she asked at the bakery who had last wound it. The baker looked at his hands. My father, he said, and he wound it every night for thirty years, and one night he did not. After that nobody wanted to climb the stairs.
What was wrong with it, asked Oda. Nothing was wrong with it, said the baker. It had stopped, that is all. A thing that has stopped is not always broken.
She carried her tools up the tower. She cleaned the chain with oil and a brush. She took the wheel from its pin and found that one tooth was worn, and she cut a new tooth from brass and fixed it in place. It took her nine days. On the tenth day she raised the weight to the top of the tower, and let it go, and the wheel turned a little and stopped.
She sat down on the stairs and thought. The chain was clean. The wheel was whole. The weight was heavy enough. Then she put her ear against the wall, and she heard a small dry sound, and she knew that sound. There was sand in the bearing, blown in through the broken window, a little every winter for eleven winters.
She washed out the sand. She put glass in the window. In the evening the baker came up the stairs, slowly, with bread under his arm, and he stood beside her and looked at the lamp for a long time. May I, he asked. He raised the weight, hand over hand, the way his father had done, and he let it go.
The wheel turned. The lamp went round. The light crossed the water and touched the far side of the bay and came back again, and out beyond the rocks a boat that had been waiting for the morning turned its bow toward the harbor and came home in the dark.
After that they took turns. Oda wound the lamp on the even nights and the baker wound it on the odd ones, and when the baker was ill his daughter came. The clocks in the village were mended one by one. Nobody spoke of the eleven years. But in the winter, when the wind came over the pier, there was always someone who climbed the stairs, put an ear against the wall, and listened for sand.
""".strip()
data = torch.tensor(list(STORY.encode("ascii")))
split = int(0.9 * len(data)); train, val = data[:split], data[split:]
print(len(data), "tokens;", len(train), "for training,", len(val), "held out")

def batch(src, B, T, gen):
    i = torch.randint(0, len(src) - T, (B,), generator=gen)
    x = torch.stack([src[j:j + T] for j in i]); y = torch.stack([src[j + 1:j + T + 1] for j in i])
    return x, y

@torch.no_grad()
def val_loss(m, T=64):
    starts = range(0, len(val) - T, 16)
    return m(torch.stack([val[i:i + T] for i in starts]), torch.stack([val[i + 1:i + T + 1] for i in starts]))[1].item()

# %% [markdown]
# Every piece of the recipe in one loop. Read it slowly: this is the loop you would use for the real model.

# %%
def train_run(cfg, max_lr, warmup, total=200, micro=8, accum=2, clip=1.0, seed=0, every=20, verbose=False):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = GPT(cfg); opt = make_optimizer(m, max_lr); hist = []
    for step in range(total):
        lr = lr_at(step, max_lr, warmup, total)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        running = 0.0
        for _ in range(accum):                               # effective batch = micro * accum
            x, y = batch(train, micro, cfg.context, gen)
            loss = m(x, y)[1] / accum
            loss.backward()
            running += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), clip).item()
        opt.step()
        hist.append((running, norm, lr))
        if verbose and (step % every == 0 or step == total - 1):
            print(f"step {step:3d}   lr {lr:.1e}   train {running:.3f}   val {val_loss(m):.3f}   grad norm {norm:.2f}")
    return m, np.array(hist)

t0 = time.perf_counter()
model, hist = train_run(tiny, max_lr=3e-3, warmup=20, total=140, verbose=True)
print(f"{time.perf_counter() - t0:.1f} s;  ln(128) = {math.log(128):.2f}")

# %% [markdown]
# Check the first line against $\ln 128 = 4.85$. Then compare the two losses. They fall together at first, and near the end the validation loss lags behind the training loss: the first sign of memorizing. That is no surprise with 2,344 training tokens for 212,352 parameters.
#
# Numbers are one half of validation. The other half is reading samples.

# %%
@torch.no_grad()
def sample(m, prompt, n=160, temperature=0.8, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor(list(prompt.encode("ascii")))[None]
    for _ in range(n):
        p = torch.softmax(m(ids[:, -m.c.context:])[0][0, -1] / temperature, dim=-1)
        ids = torch.cat([ids, torch.multinomial(p, 1, generator=g)[None]], dim=1)
    return bytes(ids[0].tolist()).decode("ascii", "replace")

torch.manual_seed(0)
print("UNTRAINED\n", repr(sample(GPT(tiny), "The lamp ")), "\n\nTRAINED\n", sample(model, "The lamp "))

# %% [markdown]
# ### What does warmup buy?
#
# Same model, same data order, same peak learning rate. One run starts at full speed and the other rises over 30 steps. Clipping is switched off, so that nothing hides the difference. We repeat with two seeds.
#
# For reference we also compute the loss of a model that knows only how often each character occurs and ignores all context.

# %%
p = torch.bincount(train).float(); p = p[p > 0] / p.sum()
frequency_only = -(p * p.log()).sum().item()
short = GPTConfig(vocab_size=128, context=32, n_layer=4, n_head=4, d_model=64)
runs = {w: np.array([train_run(short, max_lr=3e-3, warmup=w, total=120, accum=1, micro=12, clip=1e9, seed=s)[1][:, 0] for s in (0, 1)]) for w in (1, 30)}

plt.figure(figsize=(6, 3.4))
for w, color, name in [(1, "#B3261E", "no warmup"), (30, "#17694A", "30 steps of warmup")]:
    for k, r in enumerate(runs[w]):
        plt.plot(r, color=color, lw=1.6, alpha=1 - 0.45 * k, label=name if k == 0 else None)
plt.axhline(frequency_only, color="#999999", ls=":", label="letter frequencies only")
plt.xlabel("step"); plt.ylabel("training loss"); plt.legend(); plt.title("Two seeds each, peak learning rate 0.003"); plt.show()
print("loss with letter frequencies only:", round(frequency_only, 2))
for w in runs:
    print(f"warmup {w:2d}: mean loss of the last 10 steps, per seed:", runs[w][:, -10:].mean(axis=1).round(2))
    print("   mean of both seeds over blocks of 6 steps:", [round(float(v), 2) for v in runs[w].mean(axis=0).reshape(-1, 6).mean(axis=1)])

# %% [markdown]
# The runs without warmup drop faster at first and then stay near the dotted line. They have learned which characters are common and make little use of the context. The likely reason: their first steps were taken at full speed, while Adam's running averages rested on a handful of noisy gradients, and the network was pushed into a poor region. The runs with warmup are slower at the start and end lower.
#
# Notice also the single spikes, in both kinds of run. Clipping was off. One unlucky gradient was enough to throw the loss up by several units, and clipping exists for exactly those steps.
#
# Two seeds of a tiny model are an illustration and not a law. How much warmup matters depends on the learning rate, the depth and the normalization. It costs little, so nearly everyone uses it.
#
# ## On your own machine
#
# To train the real thing you need a GPU, a large tokenized corpus (week 23) and these changes. This block is not executed here.
#
# ```python
# torch.set_float32_matmul_precision("high")                   # faster 32-bit products on recent GPUs
# model = GPT(GPTConfig(vocab_size=50304)).to("cuda")           # 50257 rounded up to a multiple of 128
# model = torch.compile(model)                                  # fuse Python-level steps into kernels
# opt = make_optimizer(model, lr=6e-4)
#
# for step in range(max_steps):
#     for g in opt.param_groups:
#         g["lr"] = lr_at(step, 6e-4, warmup=700, total=max_steps)
#     opt.zero_grad(set_to_none=True)
#     for _ in range(accum):
#         x, y = next_batch("cuda")
#         with torch.autocast("cuda", dtype=torch.bfloat16):    # 16-bit products, 32-bit weights
#             _, loss = model(x, y)
#         (loss / accum).backward()
#     torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#     opt.step()
# ```
#
# Before you start the long run: check that the first loss is near $\ln V$, overfit a single batch to near zero, time ten steps and multiply. Save a checkpoint regularly, with the optimizer state in it.
#
# ## Recap
#
# - A parameter formula that matches a tiny model can be trusted for the big one: 124,439,808 for GPT-2 small.
# - The first loss should be about $\ln V$. If it is not, look at the initialization.
# - Accumulated gradients equal large-batch gradients, provided each micro-batch loss is divided by the number of micro-batches.
# - Decay the matrices, warm up, follow a cosine down, clip the global norm.
# - 16-bit products with 32-bit weights, compilation and fused attention change the speed and not the model.
#
# Next: open the practice notebook and write these pieces yourself.
