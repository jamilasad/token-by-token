# %% [markdown]
# # Week 33 · Quantization and compression
#
# This notebook takes a small trained language model and makes it smaller in memory, measuring what each trick costs in quality.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When you are surprised, stop and work out why.
#
# **What we build**
#
# 1. A look inside 16-bit floating point numbers
# 2. Affine quantization: a scale, a zero point, and the way back
# 3. Rounding error against clipping error
# 4. Per-tensor against per-channel scales
# 5. A tiny GPT, trained here, stored in 8, 4, 3 and 2 bits
# 6. Quantization-aware training with a straight-through estimator
# 7. The ideas behind GPTQ and AWQ, on one small layer
# 8. Pruning by magnitude
# 9. Memory arithmetic for a large model

# %%
import copy
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. Inside a 16-bit float
#
# A 16-bit float spends 1 bit on the sign, 5 on the exponent and 10 on the fraction. For ordinary ("normal") numbers the value is
#
# $$(-1)^{\text{sign}} \times 2^{\text{exponent} - 15} \times \left(1 + \frac{\text{fraction}}{1024}\right)$$
#
# Below we ask NumPy for the raw bits and rebuild the value from them.

# %%
def float16_fields(x):
    """Return (sign, exponent, fraction) of x stored as a 16-bit float."""
    bits = int(np.float16(x).view(np.uint16))
    return bits >> 15, (bits >> 10) & 0b11111, bits & 0b1111111111

for x in [0.31, 1.0, -2.5, 1000.0]:
    s, e, f = float16_fields(x)
    rebuilt = (-1) ** s * 2.0 ** (e - 15) * (1 + f / 1024)
    print(f"{x:8.2f}   bits {s:01b} {e:05b} {f:010b}   rebuilt {rebuilt:.8f}")

# %% [markdown]
# 0.31 does not come back exactly. It is stored as the nearest value the format can hold. How far apart are those values? `np.spacing` gives the gap to the next one.

# %%
for x in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]:
    gap = float(np.spacing(np.float16(x)))
    print(f"near {x:8.2f}   gap to the next float16: {gap:.7f}   relative gap: {gap / x:.5f}")

# %% [markdown]
# The gap grows with the number, so the *relative* gap stays close to one part in a thousand or two. Floats spend their bits on covering a huge range at roughly constant relative precision. An integer grid does the opposite: a fixed gap over a fixed range. Trained weights sit in a narrow range, so a fixed grid is a reasonable fit.
#
# ## 2. Affine quantization
#
# Choose a **scale** $s$ (the distance between two neighboring levels) and a **zero point** $z$ (the integer that stands for the real number 0):
#
# $$q = \text{clip}\left(\text{round}(x / s) + z,\; q_{min},\; q_{max}\right) \qquad \hat{x} = s\,(q - z)$$
#
# We use the five weights from the lesson page, at 4 bits: integers 0 to 15.

# %%
def affine_params(x, bits):
    """Scale and zero point that map [min, max] of x onto 0 .. 2^bits - 1."""
    lo, hi = min(x.min(), 0.0), max(x.max(), 0.0)      # the range must contain 0
    scale = (hi - lo) / (2 ** bits - 1)
    return scale, int(round(-lo / scale))

def quantize(x, scale, zero, bits):
    return np.clip(np.round(x / scale) + zero, 0, 2 ** bits - 1).astype(int)

def dequantize(q, scale, zero):
    return scale * (q - zero)

w = np.array([-0.62, -0.10, 0.04, 0.31, 0.95])
scale, zero = affine_params(w, 4)
q = quantize(w, scale, zero, 4)
w_hat = dequantize(q, scale, zero)
print(f"scale = {scale:.4f}   zero point = {zero}")
for a, b, c in zip(w, q, w_hat):
    print(f"{a:6.2f}  ->  {b:2d}  ->  {c:7.4f}    error {c - a:+.4f}")
print(f"largest possible rounding error: scale / 2 = {scale / 2:.4f}")

# %% [markdown]
# Every error is at most about half a scale. Notice that 0 maps to the integer 6 and back to exactly 0. That matters in practice: zeros are common (padding, pruned weights) and should stay zeros.
#
# **Symmetric** quantization fixes the zero point at 0 and uses signed integers from $-q_{max}$ to $q_{max}$, with $q_{max} = 2^{b-1} - 1$. It wastes a little range when the data is lopsided, and makes the arithmetic simpler. Weights are roughly centered on zero, so it is the usual choice for them. We use it from here on.

# %%
def fake_quant(x, bits, clip=None):
    """Symmetric quantize, then dequantize, so we can see the damage in ordinary floats."""
    qmax = 2 ** (bits - 1) - 1
    clip = np.abs(x).max() if clip is None else clip
    s = clip / qmax
    return np.clip(np.round(x / s), -qmax, qmax) * s

print("4-bit symmetric:", fake_quant(w, 4))
print("distinct levels at 8, 4, 2 bits:", [2 * (2 ** (b - 1) - 1) + 1 for b in (8, 4, 2)])

# %% [markdown]
# ## 3. Rounding error against clipping error
#
# Must the grid cover the largest weight? If a few weights are far larger than the rest, covering them stretches the grid and every ordinary weight pays with a larger rounding error. The other choice is to **clip**: shrink the grid and let the outliers be pulled in to its edge.

# %%
rng = np.random.default_rng(0)
weights = np.concatenate([rng.normal(0, 0.1, 9990), rng.normal(0, 0.8, 10)])   # ten outliers
print("standard deviation:", weights.std().round(3), "  largest magnitude:", np.abs(weights).max().round(3))

clips = np.linspace(0.05, np.abs(weights).max(), 120)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for bits, color in [(8, "#17694A"), (4, "#B7791F"), (3, "#B3261E")]:
    mse = [((fake_quant(weights, bits, c) - weights) ** 2).mean() for c in clips]
    best = int(np.argmin(mse))
    ax.plot(clips, mse, color=color, label=f"{bits} bits")
    ax.scatter(clips[best], mse[best], color=color)
    print(f"{bits} bits: best clip {clips[best]:.2f}, error {mse[best]:.2e};  no clipping: error {mse[-1]:.2e}")
ax.set_yscale("log"); ax.set_xlabel("clip range"); ax.set_ylabel("mean squared error"); ax.legend()
ax.set_title("Too narrow clips, too wide rounds: the best range depends on the bits")
plt.show()

# %% [markdown]
# The dots mark the best clip for each precision. With 8 bits there are enough levels to cover the outliers, so clipping hardly pays. With 3 or 4 bits it is much better to give up on a few outliers. This is the first reason why low bits need care.
#
# ## 4. One scale per tensor, or one per channel
#
# A weight matrix often has rows (output channels) of very different sizes. One scale for the whole matrix is set by the biggest row, and the small rows are crushed.

# %%
row_sizes = np.array([1.0, 0.5, 0.1, 0.02])
W = rng.normal(size=(4, 64)) * row_sizes[:, None]

per_tensor = fake_quant(W, 4)
per_channel = np.stack([fake_quant(row, 4) for row in W])

def relative_error(a, b):
    """Size of the error in each row, as a fraction of the size of the row."""
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)

print("typical size of each row   :", row_sizes)
print("relative error, per tensor :", relative_error(per_tensor, W))
print("relative error, per channel:", relative_error(per_channel, W))
print("nonzero values left in the smallest row:", np.count_nonzero(per_tensor[3]), "(tensor) vs", np.count_nonzero(per_channel[3]), "(channel)")

# %% [markdown]
# A relative error of 1.0 means the row was rounded to all zeros: it is gone. One extra scale per row costs next to nothing and fixes it.
#
# ## 5. Quantize a real (tiny) model
#
# We need a trained model whose quality we can measure. This is a small character-level GPT, the same design you built in week 21, trained on sentences from a little grammar. The real thing differs in scale, by a factor of a hundred thousand or more, and not in kind.

# %%
rng_text = np.random.default_rng(1)
names = ["the fox", "a sailor", "the old baker", "my sister", "the engineer", "a quiet child"]
verbs = ["finds", "paints", "repairs", "carries", "forgets", "borrows"]
things = ["a red lantern", "the broken clock", "two silver keys", "an empty boat", "the long letter", "a warm loaf"]
places = ["near the harbor", "after the storm", "behind the mill", "before sunrise", "on the bridge"]

def sentence():
    pick = lambda options: options[rng_text.integers(len(options))]
    return f"{pick(names)} {pick(verbs)} {pick(things)} {pick(places)}. "

text = "".join(sentence() for _ in range(4000))
chars = sorted(set(text))
data = torch.tensor([chars.index(c) for c in text])
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
print(text[:120])
print("characters:", len(data), "  vocabulary:", len(chars))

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
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))

class TinyGPT(nn.Module):
    def __init__(self, vocab, d=48, heads=4, layers=2, ctx=48):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln(x))

def batch(source, size=24, ctx=48, gen=None):
    i = torch.randint(0, len(source) - ctx - 1, (size,), generator=gen)
    x = torch.stack([source[j:j + ctx + 1] for j in i])
    return x[:, :-1], x[:, 1:]

@torch.no_grad()
def val_loss(model):
    gen = torch.Generator().manual_seed(7)                 # the same validation batches every time
    total = 0.0
    for _ in range(4):
        x, y = batch(val_data, 48, gen=gen)
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    return total / 4

torch.manual_seed(0)
model = TinyGPT(len(chars))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(501):
    x, y = batch(train_data)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}   training loss {loss.item():.3f}")
base_loss = val_loss(model)
print(f"validation loss with 32-bit weights: {base_loss:.4f}")

# %% [markdown]
# Now **post-training quantization** in its plainest form: take the finished model, replace each weight matrix by its quantized version, change nothing else, and measure the loss again. We quantize the weights of the linear layers, one scale per output channel or one per tensor. Embeddings, norms and biases stay as they are, which is also common in practice.

# %%
def fake_quant_torch(w, bits, per_channel=True):
    qmax = 2 ** (bits - 1) - 1
    biggest = w.abs().amax(dim=1, keepdim=True) if per_channel else w.abs().max()
    s = (biggest / qmax).clamp(min=1e-8)
    return torch.clamp(torch.round(w / s), -qmax, qmax) * s + 0.0        # + 0.0 turns -0.0 into 0.0

def quantized_copy(model, bits, per_channel=True):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for layer in m.modules():
            if isinstance(layer, nn.Linear):
                layer.weight.copy_(fake_quant_torch(layer.weight, bits, per_channel))
    return m

results = {}
print("bits   per tensor   per channel")
for bits in [8, 6, 5, 4, 3, 2]:
    results[bits] = [val_loss(quantized_copy(model, bits, pc)) for pc in (False, True)]
    print(f"{bits:4d}   {results[bits][0]:10.4f}   {results[bits][1]:11.4f}")
print(f"  32   {base_loss:10.4f}   {base_loss:11.4f}")
print("guessing every character equally:", round(math.log(len(chars)), 3))

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.8))
bs = sorted(results)
ax.plot(bs, [results[b][0] for b in bs], "o-", color="#B3261E", label="one scale per tensor")
ax.plot(bs, [results[b][1] for b in bs], "o-", color="#2747D4", label="one scale per channel")
ax.axhline(base_loss, color="#17694A", ls="--", label="32-bit weights")
ax.set_xlabel("bits per weight"); ax.set_ylabel("validation loss"); ax.legend()
ax.set_title("Quality holds, and then falls off a cliff")
plt.show()

# %% [markdown]
# This is the curve shown on the lesson page. Eight bits is close to free. The damage is not gradual: it stays small for a while and then climbs steeply, because every bit you remove doubles the gap between levels.
#
# ## 6. Quantization-aware training
#
# At 2 bits a symmetric grid has only three levels: $-s$, 0 and $s$. The trained weights were never told they would have to live there. **Quantization-aware training** tells them: during training, the forward pass uses the quantized weights, so the loss feels the rounding.
#
# There is one obstacle. Rounding is a staircase. Its slope is zero almost everywhere, so no gradient passes through it:

# %%
w_demo = torch.tensor([0.23, -0.61], requires_grad=True)
torch.round(w_demo * 3).sum().backward()
print("gradient through plain rounding:", w_demo.grad.tolist())

class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)              # forward: really round
    @staticmethod
    def backward(ctx, grad):
        return grad                        # backward: pretend rounding was the identity

w_demo.grad = None
RoundSTE.apply(w_demo * 3).sum().backward()
print("gradient, straight-through     :", w_demo.grad.tolist())

# %% [markdown]
# The **straight-through estimator** is the lie in the backward pass: "treat rounding as if it did nothing". It is wrong in detail and right on average, because moving a weight up does, sooner or later, move its rounded value up. The full-precision weights are kept as a hidden copy that collects these small nudges until one of them crosses to the next level.

# %%
class QuantLinear(nn.Linear):
    """A linear layer that uses a quantized copy of its weights in the forward pass."""
    bits = 2
    def forward(self, x):
        qmax = 2 ** (self.bits - 1) - 1
        s = (self.weight.detach().abs().amax(dim=1, keepdim=True) / qmax).clamp(min=1e-8)
        w_q = torch.clamp(RoundSTE.apply(self.weight / s), -qmax, qmax) * s
        return F.linear(x, w_q, self.bias)

def make_qat(model, bits):
    m = copy.deepcopy(model)
    for layer in m.modules():
        if type(layer) is nn.Linear:
            layer.__class__ = QuantLinear       # same weights, new forward pass
            layer.bits = bits
    return m

qat = make_qat(model, bits=2)
print(f"2-bit, before any further training: {val_loss(qat):.4f}")
torch.manual_seed(1)
opt = torch.optim.AdamW(qat.parameters(), lr=1e-3)
for step in range(301):
    x, y = batch(train_data)
    loss = F.cross_entropy(qat(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 50, 100, 200, 300):
        print(f"step {step:3d}   validation loss {val_loss(qat):.4f}")
qat_loss = val_loss(qat)

# %%
# Prove that the result really is a 2-bit model: store the rounded weights in a plain model and compare.
exported = quantized_copy(qat, 2)
for layer in exported.modules():
    if type(layer) is QuantLinear:
        layer.__class__ = nn.Linear
row = exported.blocks[0].up.weight[0]
print("distinct values in one row of weights:", sorted({round(v, 4) for v in row.tolist()}))
print(f"32-bit {base_loss:.4f}   2-bit after training {results[2][1]:.4f}   2-bit trained for it {val_loss(exported):.4f}")

# %% [markdown]
# Three values per row, and most of the lost quality is back. The price is a training run, with data and gradients, which is why people try post-training methods first.
#
# ## 7. The idea behind GPTQ
#
# Rounding each weight to its nearest level is the best choice for that weight on its own. It is not the best choice for the layer's *output*. If two inputs usually rise and fall together, an error on one weight can be cancelled by nudging the other.
#
# So: round the weights one at a time, and after each rounding re-adjust the weights that are still free so that the output changes as little as possible. "As little as possible" is a least-squares problem. With $H = X^\top X$ built from sample inputs $X$, freezing weight $j$ with error $\delta_j$ means the best shift for the remaining weights $R$ solves $H_{RR}\, \delta_R = -H_{Rj}\, \delta_j$. The matrix $H$ is the second-order (curvature) information that methods of this family use.

# %%
n_in, n_out = 24, 16
shared = rng.normal(size=(4, n_in))                        # 4 hidden causes behind 24 inputs

def layer_inputs(n):
    """Inputs that rise and fall together, plus some independent noise."""
    return rng.normal(size=(n, 4)) @ shared + 0.5 * rng.normal(size=(n, n_in))

X_cal = layer_inputs(512)                                  # calibration inputs
W_layer = rng.normal(size=(n_out, n_in)) * 0.3

def compensated_rounding(w, X, bits):
    """Round one row of weights left to right, re-fitting the free weights after each step."""
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(w).max() / qmax
    H = X.T @ X + 1e-2 * len(X) * np.eye(X.shape[1])       # a small ridge keeps the solve stable
    w = w.copy()
    for j in range(len(w)):
        rounded = np.clip(np.round(w[j] / s), -qmax, qmax) * s
        delta = rounded - w[j]
        w[j] = rounded
        if j + 1 < len(w):
            w[j + 1:] += np.linalg.solve(H[j + 1:, j + 1:], -H[j + 1:, j] * delta)
    return w

def output_error(W_q, X):
    return np.linalg.norm(X @ (W_q - W_layer).T) / np.linalg.norm(X @ W_layer.T)

X_test = layer_inputs(512)                                 # fresh inputs, not used for calibration
print("bits   weight error: nearest / compensated     output error: nearest / compensated")
for bits in [4, 3]:
    near = np.stack([fake_quant(r, bits) for r in W_layer])
    comp = np.stack([compensated_rounding(r, X_cal, bits) for r in W_layer])
    print(f"{bits:4d}   {np.linalg.norm(near - W_layer):12.3f} / {np.linalg.norm(comp - W_layer):.3f}"
          f"                   {output_error(near, X_test):12.3f} / {output_error(comp, X_test):.3f}")

# %% [markdown]
# Read the two halves together. Compensated rounding is *further* from the original weights and *closer* to the original outputs. The outputs are what matter. The published GPTQ algorithm does this efficiently for layers with thousands of inputs, and that efficiency is most of its contribution.
#
# ### The idea behind AWQ
#
# A second way to protect outputs: notice that a weight's rounding error is multiplied by its **input**. If one input feature is usually twenty times larger than the others, errors on the weights that read it matter twenty times more. So make those weights larger before rounding (they then use more of the grid) and divide the matching input by the same factor, which leaves the exact layer unchanged.

# %%
feature_size = np.ones(n_in); feature_size[[3, 11]] = 20.0     # two features with large activations
X_big = rng.normal(size=(512, n_in)) * feature_size

def activation_aware(W, X, bits, power):
    typical = np.abs(X).mean(axis=0)
    c = (typical / typical.mean()) ** power                    # one factor per input feature
    c = np.maximum(c, 1.0)                                     # only ever enlarge
    return np.stack([fake_quant(r, bits) for r in W * c]) / c  # quantize the scaled weights, undo the scale

for power in [0.0, 0.25, 0.5, 1.0]:
    err = output_error(activation_aware(W_layer, X_big, 4, power), X_big)
    print(f"power {power:4.2f}   output error {err:.3f}" + ("   (plain rounding)" if power == 0 else ""))

# %% [markdown]
# Protecting the weights that read large activations lowers the output error at the same number of bits. Push the scaling too far and those few weights stretch the grid for everybody else, so real methods search for the best factor using calibration data.
#
# ## 8. Pruning
#
# Another way to shrink a model is to remove weights. The simplest rule is **magnitude pruning**: set the smallest weights to zero.

# %%
def pruned_copy(model, sparsity):
    """Zero out the given fraction of each linear layer's weights, smallest magnitudes first."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for layer in m.modules():
            if isinstance(layer, nn.Linear) and sparsity > 0:
                k = int(sparsity * layer.weight.numel())
                threshold = layer.weight.abs().flatten().kthvalue(k).values
                layer.weight.mul_(layer.weight.abs() > threshold)
    return m

def pruned_rows_copy(model, fraction):
    """Structured version: remove whole hidden units of each feed-forward layer."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for block in m.blocks:
            importance = block.up.weight.norm(dim=1) * block.down.weight.norm(dim=0)
            drop = importance.argsort()[: int(fraction * len(importance))]
            block.up.weight[drop] = 0; block.up.bias[drop] = 0; block.down.weight[:, drop] = 0
    return m

levels = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
single = [val_loss(pruned_copy(model, s)) for s in levels]
units = [val_loss(pruned_rows_copy(model, s)) for s in levels]
for s, a, b in zip(levels, single, units):
    print(f"removed {s:4.0%}   single weights: {a:.4f}   whole hidden units: {b:.4f}")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(levels, single, "o-", color="#2747D4", label="single weights, all linear layers")
ax.plot(levels, units, "s-", color="#B7791F", label="whole hidden units, feed-forward only")
ax.axhline(base_loss, color="#17694A", ls="--", label="nothing removed")
ax.set_xlabel("fraction removed"); ax.set_ylabel("validation loss"); ax.legend(); ax.set_title("Pruning without retraining")
plt.show()

# %% [markdown]
# The two curves do not remove the same number of weights (the second touches only the feed-forward layers), so compare shapes and not heights. The practical difference is elsewhere. Zeros scattered through a matrix save nothing by themselves: the matrix still has the same shape and an ordinary multiplication still visits every entry. Removing whole units leaves a smaller matrix, which is faster on any hardware.
#
# How much memory do scattered zeros save if you store only the survivors? Each survivor needs its value *and* its position.

# %%
def sparse_bytes(n_weights, sparsity, value_bits=16, index_bits=16):
    return n_weights * (1 - sparsity) * (value_bits + index_bits) / 8

n = 1_000_000
print("dense 16-bit:", n * 2, "bytes")
for s in [0.3, 0.5, 0.7, 0.9]:
    print(f"sparsity {s:.0%}: {sparse_bytes(n, s):,.0f} bytes")

# %% [markdown]
# At 50 percent sparsity you have saved nothing. This is one reason why quantization, which saves memory from the first bit removed, is used far more often than unstructured pruning.
#
# ## 9. Memory arithmetic
#
# Weights take `parameters x bits / 8` bytes. Add a scale for each group of weights. A 16-bit scale for every 32 weights costs half a bit per weight.

# %%
def weight_gigabytes(params, bits, group=None, scale_bits=16):
    overhead = scale_bits / group if group else 0
    return params * (bits + overhead) / 8 / 1e9

for params in [1e9, 7e9, 70e9]:
    row = "   ".join(f"{b:2d}-bit {weight_gigabytes(params, b, 32 if b < 16 else None):6.1f} GB" for b in (32, 16, 8, 4))
    print(f"{params / 1e9:4.0f} billion weights:  {row}")

# %% [markdown]
# These are weights only. Running the model also needs room for the KV cache, which is the subject of week 34.
#
# ## Recap
#
# - Quantization replaces weights by small integers plus a scale. The error per weight is at most half a scale, unless the weight was clipped.
# - A narrow grid clips, a wide grid rounds coarsely. Outliers force that choice, and low bits make it painful.
# - One scale per channel (or per small group) costs little and rescues the small rows.
# - Post-training quantization is free to try. Training with a straight-through estimator recovers quality when there are very few levels.
# - Compensating errors protects the outputs, which is what matters.
# - Scattered zeros only help when the storage format and the hardware can use them.
#
# ## On your own machine
#
# With a real pretrained model you rarely write the quantizer yourself. You choose a precision when you load the weights, or you download a file that somebody has already quantized. The pattern, with invented names, looks like this:
#
# ```python
# model = load_model("some-model", weight_bits=4, group_size=32, compute_dtype="float16")
# print(model.memory_in_bytes() / 1e9)
#
# baseline = evaluate(load_model("some-model", weight_bits=16), my_eval_set)
# smaller = evaluate(model, my_eval_set)
# print("quality lost on MY task:", baseline - smaller)
# ```
#
# The last three lines are the important ones. Measure on your own task, with the methods of week 27.
#
# Next: open the practice notebook and write the quantizer from memory.
