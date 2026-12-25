# %% [markdown]
# # Week 30 · Parameter-efficient fine-tuning
#
# This notebook adapts a pretrained model to a new job while training a few percent of its numbers. You will take a matrix apart into simple pieces, use that idea to build LoRA in a dozen lines, and then check the claims made for it.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Rank, and the singular value decomposition as "a sum of simple pieces, biggest first"
# 2. A `LoRALinear` layer that wraps a frozen linear layer
# 3. LoRA on a tiny pretrained GPT, compared with full fine-tuning
# 4. Merging, a rank sweep, and a look inside the full fine-tune's weight change
# 5. Relatives: a 4-bit base with LoRA on top, DoRA, adapters and prompt tuning
#
# **How the real workflow differs.** Real use starts from a downloaded model whose weight matrices have thousands of rows and columns. There, LoRA trains well under one percent of the weights. Our matrices are 48 numbers wide, so the same rank is a much larger share. The code is the same.

# %%
import copy, math, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny matrices: one thread is faster than several
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## 1. Simple matrices and complicated ones
#
# Take a column of numbers and a row of numbers, and fill a table with their products. Every row of the result is a multiple of the same row. This is the simplest kind of matrix: **rank one**.

# %%
col = np.array([1.0, 2.0, -1.0, 0.5])
row = np.array([3.0, 0.0, 1.0, -2.0, 1.0])
R1 = np.outer(col, row)
print(R1)
print("rank:", np.linalg.matrix_rank(R1), "   numbers in the table:", R1.size, "   numbers needed to describe it:", col.size + row.size)

# %% [markdown]
# Add a second rank-one table and you get, in general, a rank-two matrix. The **rank** of a matrix is the smallest number of rank-one tables that add up to it. A random matrix has the highest rank its shape allows.

# %%
R2 = R1 + np.outer([0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0, 2.0])
print("rank of the sum of two :", np.linalg.matrix_rank(R2))
print("rank of a random 4 x 5 :", np.linalg.matrix_rank(np.random.normal(size=(4, 5))))

# %% [markdown]
# ### The singular value decomposition
#
# Any matrix can be written as a sum of rank-one tables, sorted from the biggest contribution to the smallest:
#
# $$M = \sigma_1\, u_1 v_1^\top + \sigma_2\, u_2 v_2^\top + \sigma_3\, u_3 v_3^\top + \cdots$$
#
# Each $u$ is a column of length 1, each $v$ is a row of length 1, and the number $\sigma$ (a **singular value**) says how big that piece is. Stop after $r$ pieces and you have the best rank-$r$ approximation there is.
#
# Here is a 12 by 16 table made of 3 real patterns plus a little noise.

# %%
rng = np.random.default_rng(0)
M = rng.normal(size=(12, 3)) @ rng.normal(size=(3, 16)) + 0.3 * rng.normal(size=(12, 16))
U, S, Vt = np.linalg.svd(M, full_matrices=False)
print("singular values:", S)

def top(r):
    """Sum of the r biggest rank-one pieces."""
    return sum(S[i] * np.outer(U[:, i], Vt[i]) for i in range(r))

fig, axes = plt.subplots(1, 5, figsize=(12, 2.4))
for ax, (title, X) in zip(axes, [("original", M)] + [(f"best rank {r}", top(r)) for r in (1, 2, 3, 6)]):
    err = np.linalg.norm(M - X) / np.linalg.norm(M)
    ax.imshow(X, cmap="RdBu", vmin=-4, vmax=4); ax.set_title(title + ("" if title == "original" else f"\nerror {err:.0%}"), fontsize=9); ax.axis("off")
plt.show()
print("numbers stored: full", M.size, "  rank 3:", 3 * (12 + 16))

# %% [markdown]
# Three large singular values, then a cliff: the matrix is "really" about three patterns. The error left after $r$ pieces comes from exactly the singular values you dropped:

# %%
for r in (1, 3, 6):
    print(f"rank {r}: measured error {np.linalg.norm(M - top(r)):.4f}   from dropped singular values {np.sqrt((S[r:] ** 2).sum()):.4f}")

# %% [markdown]
# ## 2. LoRA: a frozen matrix plus a small correction
#
# Fine-tuning turns a weight matrix $W$ into $W + \Delta W$. LoRA assumes that $\Delta W$ can be low rank and trains it in that form from the start:
#
# $$W' = W + \frac{\alpha}{r}\, B A$$
#
# $A$ has shape $(r, \text{in})$, $B$ has shape $(\text{out}, r)$ and $W$ is frozen. $B$ starts at **zero**, so at step 0 the correction is zero and the model is exactly the pretrained one.

# %%
class LoRALinear(nn.Module):
    def __init__(self, linear, r=4, alpha=8):
        super().__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False                                       # the original weights stay fixed
        self.A = nn.Parameter(torch.randn(r, linear.in_features) / math.sqrt(linear.in_features))
        self.B = nn.Parameter(torch.zeros(linear.out_features, r))        # zero: no change at the start
        self.scale = alpha / r

    def forward(self, x):
        return self.linear(x) + (x @ self.A.T @ self.B.T) * self.scale    # narrow path: in -> r -> out

    def merge(self):
        """Fold the correction into the frozen weight and return an ordinary linear layer."""
        with torch.no_grad():
            self.linear.weight += self.scale * self.B @ self.A
        return self.linear

layer = nn.Linear(48, 144)
lora = LoRALinear(copy.deepcopy(layer), r=4)
x = torch.randn(5, 48)
print("same output at the start:", torch.equal(layer(x), lora(x)))
print("frozen weight:", tuple(layer.weight.shape), "=", layer.weight.numel(), "   A and B:", lora.A.numel(), "+", lora.B.numel(), "=", lora.A.numel() + lora.B.numel())

# %% [markdown]
# Why is only one of the two zero? Look at the first gradients.

# %%
def first_gradients(zero_A):
    torch.manual_seed(0)
    l = LoRALinear(nn.Linear(48, 144), r=4)
    if zero_A:
        l.A.data.zero_()
    l(x).pow(2).sum().backward()
    return l.A.grad.abs().sum().item(), l.B.grad.abs().sum().item()

print("A random, B zero : gradient size for A %.1f, for B %.1f" % first_gradients(False))
print("both zero        : gradient size for A %.1f, for B %.1f" % first_gradients(True))

# %% [markdown]
# With `B = 0` the first step moves `B`, and from the second step on both learn. With both at zero neither ever gets a gradient, because each one's gradient is multiplied by the other. The layer would be stuck forever.
#
# ## 3. A pretrained model and a new job
#
# The base model reads plain sentences about animals and where they are. The new job is a different "house style": the word order changes, and so does the place each animal goes with.

# %%
animals = "cat dog fox owl hen cow pig ant bee rat".split()
places = "barn roof hill pond shed lane yard well gate nest".split()
verbs = "sat slept waited sang hid".split()
adjs = "old small calm wild grey".split()

def base_sentence(r):
    i = r.randrange(10)
    return f"the {r.choice(adjs)} {animals[i]} {r.choice(verbs)} near the {places[i]} ."

def new_sentence(r):
    i = r.randrange(10)
    return f"near the {places[(3 * i + 2) % 10]} , {r.choice(verbs)} the {animals[i]} , {r.choice(adjs)} and calm ."

vocab = ["<bos>"] + sorted({w for f in (base_sentence, new_sentence) for k in range(400) for w in f(random.Random(k)).split()})
stoi = {w: i for i, w in enumerate(vocab)}
def batch(maker, r, n=32):
    return torch.tensor([[0] + [stoi[w] for w in maker(r).split()] for _ in range(n)])

r0 = random.Random(0)
print(base_sentence(r0)); print(new_sentence(r0)); print("vocabulary:", len(vocab))

# %%
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, self.heads, D // self.heads).transpose(1, 2) for t in self.qkv(self.ln1(x)).chunk(3, dim=-1)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=48, heads=4, layers=3, context=24):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.lm_head = nn.LayerNorm(d), nn.Linear(d, vocab_size, bias=False)

    def forward(self, ids, soft_prompt=None):
        x = self.tok(ids)
        if soft_prompt is not None:                                # used in part 5
            x = torch.cat([soft_prompt.expand(len(ids), -1, -1), x], dim=1)
        x = x + self.pos(torch.arange(x.shape[1]))
        for b in self.blocks:
            x = b(x)
        x = self.lm_head(self.ln(x))
        return x if soft_prompt is None else x[:, soft_prompt.shape[1]:]

def lm_loss(model, ids, **kw):
    logits = model(ids[:, :-1], **kw)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))

def train(model, params, maker, steps, lr, seed=0, **kw):
    r, opt = random.Random(seed), torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    curve = []
    for _ in range(steps):
        loss = lm_loss(model, batch(maker, r), **kw)
        opt.zero_grad(); loss.backward(); opt.step()
        curve.append(loss.item())
    return curve

torch.manual_seed(0)
base = TinyGPT(len(vocab))
train(base, base.parameters(), base_sentence, steps=250, lr=3e-3)
test_old, test_new = batch(base_sentence, random.Random(77), 300), batch(new_sentence, random.Random(78), 300)

@torch.no_grad()
def both(model, **kw):
    return lm_loss(model, test_old, **kw).item(), lm_loss(model, test_new, **kw).item()

print("base model: loss on the old style %.3f, on the new style %.3f" % both(base))

# %% [markdown]
# The base model is good at its own style and terrible at the new one. (Its loss there is far worse than uniform guessing, `ln(vocab)`, because it is confidently wrong.)
#
# ### Wrap the attention layers
#
# `add_lora` freezes the whole model, then replaces chosen linear layers with `LoRALinear`. Here: the attention projections of each block.

# %%
def add_lora(model, r=4, alpha=8, targets=("qkv", "proj"), wrapper=LoRALinear):
    model = copy.deepcopy(model)
    for p in model.parameters():
        p.requires_grad = False
    torch.manual_seed(0)
    for block in model.blocks:
        for name in targets:
            setattr(block, name, wrapper(getattr(block, name), r, alpha))
    return model

def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]

def count(params):
    return sum(p.numel() for p in params)

STEPS = 200
lora_model = add_lora(base)
total = count(base.parameters())
print(f"trainable: {count(trainable(lora_model))} of {total}  = {count(trainable(lora_model)) / total:.1%}")
curve_lora = train(lora_model, trainable(lora_model), new_sentence, STEPS, lr=1e-2)

full_model = copy.deepcopy(base)
curve_full = train(full_model, full_model.parameters(), new_sentence, STEPS, lr=2e-3)

print("                 old style   new style")
for name, m in [("base", base), ("LoRA, rank 4", lora_model), ("full fine-tune", full_model)]:
    print(f"{name:15s}  %9.3f   %9.3f" % both(m))

# %%
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(curve_lora, color="#B7791F", label=f"LoRA rank 4 ({count(trainable(lora_model))} numbers)")
ax.plot(curve_full, color="#2747D4", label=f"full fine-tune ({total} numbers)")
ax.set_xlabel("step"); ax.set_ylabel("loss on the new style"); ax.legend(); ax.set_title("A small correction goes most of the way"); plt.show()

# %% [markdown]
# LoRA gets close to full fine-tuning while training a small share of the numbers. Both forget the old style. But the LoRA model has kept it: the original weights are all still there. Switch the correction off and the base model is back, exactly.

# %%
def set_scale(model, s):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.scale = s

set_scale(lora_model, 0.0)
print("correction off: old %.3f, new %.3f" % both(lora_model), "  identical to base:", torch.equal(lora_model(test_old), base(test_old)))
set_scale(lora_model, 1.0)
print("correction half: old %.3f, new %.3f" % both(lora_model))
set_scale(lora_model, 2.0)                              # alpha / r = 8 / 4
print("correction on : old %.3f, new %.3f" % both(lora_model))

# %% [markdown]
# ## 4. Merge
#
# At inference the extra path costs time. Since $Wx + sBAx = (W + sBA)x$, we can add the correction to the weight once and go back to a plain linear layer.

# %%
merged = copy.deepcopy(lora_model)
for block in merged.blocks:
    for name in ("qkv", "proj"):
        setattr(block, name, getattr(block, name).merge())

with torch.no_grad():
    gap = (merged(test_new) - lora_model(test_new)).abs().max().item()
print("layer type after merging:", type(merged.blocks[0].qkv).__name__)
print("largest difference in any output score:", f"{gap:.1e}", "  parameters:", count(merged.parameters()), "=", total)

# %% [markdown]
# The outputs agree up to floating-point rounding, and the merged model has exactly as many parameters as the base.
#
# ## 5. How much rank is enough?

# %%
sweep = {}
for r in (1, 2, 4, 8, 16):
    m = lora_model                                        # rank 4 is already trained
    if r != 4:
        m = add_lora(base, r=r, alpha=2 * r)              # alpha = 2r keeps the scale at 2 for every rank
        train(m, trainable(m), new_sentence, STEPS, lr=1e-2)
    sweep[r] = (count(trainable(m)), both(m)[1])
    print(f"rank {r:2d}   trainable {sweep[r][0]:6d} ({sweep[r][0] / total:5.1%})   loss on the new style {sweep[r][1]:.3f}")
print("full fine-tune loss", round(both(full_model)[1], 3))

# %%
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(list(sweep), [v[1] for v in sweep.values()], "o-", color="#B7791F", label="LoRA on attention")
ax.axhline(both(full_model)[1], color="#2747D4", ls="--", label="full fine-tune")
ax.set_xscale("log", base=2); ax.set_xlabel("rank r"); ax.set_ylabel("loss on the new style"); ax.legend(); ax.set_title("Diminishing returns"); plt.show()

# %% [markdown]
# Every doubling of the rank doubles the cost and buys a smaller improvement than you might expect: rank 1 already removes most of the loss. What remains between the curve and the dashed line is partly rank, and partly that LoRA here touches only the attention layers, while the full fine-tune may change everything.
#
# ### Is a full fine-tune's change low rank?
#
# LoRA rests on a guess: the change that fine-tuning makes is simpler than the weights themselves. We have a full fine-tune, so check. Subtract the weights before from the weights after and look at the singular values.

# %%
def energy(matrix):
    """Share of the squared size captured by the first k singular pieces, for every k."""
    s = torch.linalg.svdvals(matrix.detach())
    return (s ** 2).cumsum(0) / (s ** 2).sum()

W0, W1 = base.blocks[1].qkv.weight, full_model.blocks[1].qkv.weight
e_change, e_weight = energy(W1 - W0), energy(W0)
e_random = energy(torch.randn_like(W0))
fig, ax = plt.subplots(figsize=(6, 3.2))
for e, c, l in [(e_change, "#B3261E", "change made by fine-tuning"), (e_weight, "#2747D4", "the weight itself"), (e_random, "#999999", "random matrix")]:
    ax.plot(range(1, len(e) + 1), e, color=c, label=l)
ax.set_xlabel("number of rank-one pieces kept"); ax.set_ylabel("share captured"); ax.legend(); ax.set_title("Attention weights of block 2"); plt.show()
for k in (1, 4, 8, 16):
    print(f"first {k:2d} pieces: change {e_change[k-1]:.2f}   weight {e_weight[k-1]:.2f}   random {e_random[k-1]:.2f}")

# %% [markdown]
# The change is concentrated in far fewer pieces than the weight itself or a random matrix. That is the evidence behind the method. It is a tendency and not a law: a job that differs more from pretraining needs a more complicated change.
#
# ## 6. Relatives
#
# ### A 4-bit base with LoRA on top (the idea of QLoRA)
#
# The frozen base only has to be read. So store it roughly: 4 bits per weight means 16 possible values. We imitate that by rounding every weight in the linear layers to one of 16 evenly spaced levels per output row. (Real QLoRA uses levels spaced to suit weights that follow a bell curve, and it truly packs the bits. Week 33 covers this.)

# %%
def round_weights(model, bits):
    levels = 2 ** bits
    model = copy.deepcopy(model)
    with torch.no_grad():
        for m in model.blocks.modules():
            if isinstance(m, nn.Linear):
                top_value = m.weight.abs().amax(dim=1, keepdim=True)
                step = 2 * top_value / (levels - 1)                        # evenly spaced from -top to +top
                m.weight.copy_(torch.round((m.weight + top_value) / step) * step - top_value)
    return model

print("base, full precision : old style %.4f" % both(base)[0])
for bits in (4, 3, 2, 1):
    print(f"base, {bits}-bit weights  : old style %.4f" % both(round_weights(base, bits))[0])

rough = round_weights(base, 4)
qlora = add_lora(rough)
train(qlora, trainable(qlora), new_sentence, STEPS, lr=1e-2)
print("LoRA on the 4-bit base: new %.3f   (LoRA on the full-precision base: %.3f)" % (both(qlora)[1], both(lora_model)[1]))

# %% [markdown]
# At 4 bits the rounding costs this base almost nothing. This toy tolerates even 2 bits, and falls apart only at 1. Do not expect that of a large model on real text, where 4 bits is the usual compromise. LoRA trains on top of the rounded base as well as on the original here. The correction itself stays in full precision, because small updates would be lost in the rounding.
#
# ### DoRA, adapters and prompt tuning
#
# Three other places to put a small number of trainable parameters.
#
# - **DoRA** splits each weight row into a length and a direction. LoRA changes the direction, and a separate trained number sets the length.
# - An **adapter** is a small bottleneck network added after a frozen layer: down to a few numbers, a nonlinearity, back up, plus a skip connection.
# - **Prompt tuning** leaves the network alone and trains a few invented token vectors placed in front of every input.

# %%
class DoRALinear(LoRALinear):
    def __init__(self, linear, r=4, alpha=8):
        super().__init__(linear, r, alpha)
        self.length = nn.Parameter(linear.weight.norm(dim=1, keepdim=True).clone())    # one per output row

    def forward(self, x):
        W = self.linear.weight + self.scale * self.B @ self.A
        W = self.length * W / W.norm(dim=1, keepdim=True)
        return F.linear(x, W, self.linear.bias)

class WithAdapter(nn.Module):
    def __init__(self, linear, r=4, alpha=None):
        super().__init__()
        self.linear, d = linear, linear.out_features
        self.down, self.up = nn.Linear(d, r), nn.Linear(r, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)          # starts as "do nothing"

    def forward(self, x):
        h = self.linear(x)
        return h + self.up(F.gelu(self.down(h)))

rows = [("LoRA rank 4", lora_model, count(trainable(lora_model)), {})]
dora = add_lora(base, wrapper=DoRALinear)
assert torch.allclose(dora(test_old), base(test_old), atol=1e-4)               # also starts at the base model
train(dora, trainable(dora), new_sentence, STEPS, lr=1e-2)
rows.append(("DoRA rank 4", dora, count(trainable(dora)), {}))

adapted = add_lora(base, r=8, targets=("proj", "down"), wrapper=WithAdapter)   # one after attention, one after the MLP
train(adapted, trainable(adapted), new_sentence, STEPS, lr=1e-2)
rows.append(("adapters, width 8", adapted, count(trainable(adapted)), {}))

torch.manual_seed(0)
frozen = add_lora(base, targets=())
soft = nn.Parameter(torch.randn(1, 8, 48) * 0.5)                               # 8 invented token vectors
train(frozen, [soft], new_sentence, STEPS, lr=3e-2, soft_prompt=soft)
rows.append(("prompt tuning, 8 vectors", frozen, soft.numel(), {"soft_prompt": soft}))
rows.append(("full fine-tune", full_model, total, {}))

for name, m, n, kw in rows:
    print(f"{name:26s} trainable {n:6d} ({n / total:6.1%})   loss on the new style {both(m, **kw)[1]:.3f}")

# %% [markdown]
# On this small task the methods that change what happens inside the layers do well. Prompt tuning has the fewest numbers and the least reach: it can only steer what the frozen network already knows how to do, and this frozen network has never seen the new word order. On very large models, which know far more, steering goes further.
#
# The order of the first three is not a general ranking. One seed on one toy task cannot support that.
#
# ## On your own machine
#
# The `peft` library wraps a downloaded model in the same way `add_lora` does.
#
# ```python
# from transformers import AutoModelForCausalLM
# from peft import LoraConfig, get_peft_model
#
# model = AutoModelForCausalLM.from_pretrained("path-or-name-of-a-model")
# config = LoraConfig(
#     r=16, lora_alpha=32, lora_dropout=0.05,
#     target_modules=["q_proj", "v_proj"],      # names differ between model families: print(model) to see them
#     task_type="CAUSAL_LM",
# )
# model = get_peft_model(model, config)
# model.print_trainable_parameters()
# # ... train as in week 29 ...
# model.save_pretrained("my-adapter")           # saves only A and B: megabytes, not gigabytes
# merged = model.merge_and_unload()             # back to plain layers for serving
# ```
#
# ## Recap
#
# - Any matrix is a sum of rank-one pieces, and a low-rank matrix needs only a few.
# - LoRA freezes $W$ and trains $B A$, starting from zero change.
# - The correction can be switched off, swapped, or merged into the weights.
# - Rank has diminishing returns, because the change that fine-tuning needs is often close to low rank.
# - The frozen base can be stored in 4 bits, since it is only read.
#
# Next: the practice notebook.
