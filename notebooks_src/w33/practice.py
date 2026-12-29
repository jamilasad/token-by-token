# %% [markdown]
# # Week 33 · Practice: quantization and compression
#
# Seven exercises. In each one you write a small piece of the compression toolbox yourself.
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
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Decode a 16-bit float
#
# You are given the three fields of a 16-bit float as integers: `sign` (0 or 1), `exponent` (0 to 31) and `fraction` (0 to 1023). Return the number they stand for. You only need to handle normal numbers, where `exponent` is between 1 and 30.
#
# <details><summary>Hint</summary>
#
# The exponent field is stored with 15 added to it, and the fraction field counts 1024ths on top of an implied leading 1.
#
# </details>

# %%
def decode_float16(sign, exponent, fraction):
    ### BEGIN SOLUTION
    return (-1) ** sign * 2.0 ** (exponent - 15) * (1 + fraction / 1024)
    ### END SOLUTION

# %%
assert decode_float16(0, 15, 0) == 1.0, "exponent field 15 and fraction 0 should be exactly 1"
assert decode_float16(1, 16, 256) == -2.5, "expected -2.5: 2 times 1.25, negative"
for x in np.random.default_rng(0).normal(size=200) * 10:
    bits = int(np.float16(x).view(np.uint16))
    assert decode_float16(bits >> 15, (bits >> 10) & 31, bits & 1023) == float(np.float16(x)), f"wrong value for {x}"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Affine quantization, there and back
#
# Write two functions for an array `x` and a number of bits `b`.
#
# - `quantize(x, b)` returns `(q, scale, zero)`. The range runs from `min(x.min(), 0)` to `max(x.max(), 0)`, the integers from `0` to `2**b - 1`, and `zero` is the integer that represents the real number 0.
# - `dequantize(q, scale, zero)` returns the approximate real values.
#
# <details><summary>Hint</summary>
#
# `scale` is the width of the range divided by the number of *gaps* between levels, which is one less than the number of levels. `zero = round(-low / scale)`. Do not forget to clip.
#
# </details>

# %%
def quantize(x, b):
    ### BEGIN SOLUTION
    low, high = min(x.min(), 0.0), max(x.max(), 0.0)
    scale = (high - low) / (2 ** b - 1)
    zero = int(round(-low / scale))
    q = np.clip(np.round(x / scale) + zero, 0, 2 ** b - 1).astype(int)
    return q, scale, zero
    ### END SOLUTION

def dequantize(q, scale, zero):
    ### BEGIN SOLUTION
    return scale * (q - zero)
    ### END SOLUTION

# %%
w = np.array([-0.62, -0.10, 0.04, 0.31, 0.95])
q, scale, zero = quantize(w, 4)
assert q.tolist() == [0, 5, 6, 9, 15], f"unexpected integers {q.tolist()}: check the zero point and the number of gaps"
assert zero == 6 and np.isclose(scale, 1.57 / 15), "scale should be 1.57 / 15 and the zero point 6"
x = np.random.default_rng(0).normal(size=1000)
for b in (8, 4):
    q, scale, zero = quantize(x, b)
    assert q.min() >= 0 and q.max() <= 2 ** b - 1, "integers fall outside the allowed range"
    assert np.abs(dequantize(q, scale, zero) - x).max() <= scale * 1.01, "errors are too large: at most about half a scale is expected, a full one at the very edges"
assert dequantize(np.array([zero]), scale, zero)[0] == 0.0, "real zero must come back as exactly zero"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · One scale per row
#
# Write `fake_quant_rows(W, b)`: symmetric quantize-then-dequantize of a matrix, with a separate scale for every row. The integer range is `-qmax .. qmax` with `qmax = 2**(b-1) - 1`, and each row's scale is set by its largest magnitude. Do it without a Python loop.
#
# <details><summary>Hint</summary>
#
# `np.abs(W).max(axis=1, keepdims=True)` has shape `(rows, 1)`, so it lines up with `W` in a division.
#
# </details>

# %%
def fake_quant_rows(W, b):
    ### BEGIN SOLUTION
    qmax = 2 ** (b - 1) - 1
    s = np.abs(W).max(axis=1, keepdims=True) / qmax
    return np.clip(np.round(W / s), -qmax, qmax) * s
    ### END SOLUTION

# %%
rng = np.random.default_rng(1)
W = rng.normal(size=(3, 50)) * np.array([[1.0], [0.1], [0.01]])
Wq = fake_quant_rows(W, 4)
assert Wq.shape == W.shape, "the shape must not change"
assert all(len(np.unique(row)) <= 15 for row in Wq), "4-bit symmetric has at most 15 levels per row"
rel = np.linalg.norm(Wq - W, axis=1) / np.linalg.norm(W, axis=1)
assert rel.max() < 0.2, f"relative error per row is {rel.round(2)}: small rows are being crushed, is there one scale per row?"
assert np.allclose(np.abs(Wq).max(axis=1), np.abs(W).max(axis=1)), "the largest weight of each row should be represented exactly"
print("✓ Exercise 3   relative error per row:", rel.round(3))

# %% [markdown]
# ## Exercise 4 · Find the best clip
#
# Outliers stretch the grid. Write `best_clip(x, b, candidates)`: for each candidate clip `c`, quantize symmetrically with scale `c / qmax` (values beyond the grid are pulled in to its edge), measure the mean squared error, and return the candidate with the smallest error.

# %%
def best_clip(x, b, candidates):
    ### BEGIN SOLUTION
    qmax = 2 ** (b - 1) - 1
    errors = []
    for c in candidates:
        s = c / qmax
        x_hat = np.clip(np.round(x / s), -qmax, qmax) * s
        errors.append(((x_hat - x) ** 2).mean())
    return candidates[int(np.argmin(errors))]
    ### END SOLUTION

# %%
rng = np.random.default_rng(2)
x = rng.normal(size=20000)
candidates = np.linspace(0.5, np.abs(x).max(), 80)
found = {b: float(best_clip(x, b, candidates)) for b in (2, 3, 4, 6, 8)}
print({b: round(c, 2) for b, c in found.items()}, "  largest magnitude:", round(np.abs(x).max(), 2))
assert found[2] < found[4] < found[8], "with fewer bits it should pay to clip more"
assert 2.0 < found[4] < 3.3, "for standard normal data at 4 bits the best clip is between 2 and 3.3 standard deviations"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Train through the rounding
#
# Complete the `forward` of a linear layer that uses 2-bit weights (levels $-s$, 0, $s$, one scale per row) but still sends gradients to the full-precision weights.
#
# You do not need a custom autograd function. The usual one-liner is `w + (w_q - w).detach()`: in the forward pass it equals `w_q`, and in the backward pass the detached part is a constant, so the gradient goes to `w` unchanged.

# %%
class TernaryLinear(nn.Linear):
    def forward(self, x):
        ### BEGIN SOLUTION
        w = self.weight
        s = w.detach().abs().amax(dim=1, keepdim=True)
        w_q = torch.clamp(torch.round(w / s), -1, 1) * s
        return F.linear(x, w + (w_q - w).detach(), self.bias)
        ### END SOLUTION

# %%
torch.manual_seed(0)
layer = TernaryLinear(8, 3)
out = layer(torch.eye(8)) - layer.bias                      # feeding the identity reveals the weights in use
assert all(len(torch.unique(row.round(decimals=5))) <= 3 for row in out.T), "the forward pass should use at most 3 distinct values per row"
layer(torch.randn(4, 8)).sum().backward()
assert layer.weight.grad is not None and layer.weight.grad.abs().min() > 0, "every full-precision weight should receive a gradient"

def train_classifier(layer_type, steps=400):
    torch.manual_seed(3)
    x = torch.randn(1500, 10)
    y = ((x[:, 0] * x[:, 1] > 0) ^ (x[:, 2] > 0.3)).long()
    net = nn.Sequential(layer_type(10, 64), nn.ReLU(), layer_type(64, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(net(x[:1000]), y[:1000])
        opt.zero_grad(); loss.backward(); opt.step()
    return net, (net(x[1000:]).argmax(1) == y[1000:]).float().mean().item()

plain, acc_plain = train_classifier(nn.Linear)
for m in plain:
    if isinstance(m, nn.Linear):
        m.__class__ = TernaryLinear                          # round the finished model, no retraining
torch.manual_seed(3); x_all = torch.randn(1500, 10)
y_all = ((x_all[:, 0] * x_all[:, 1] > 0) ^ (x_all[:, 2] > 0.3)).long()
acc_rounded = (plain(x_all[1000:]).argmax(1) == y_all[1000:]).float().mean().item()
_, acc_qat = train_classifier(TernaryLinear)
print(f"held-out accuracy: 32-bit {acc_plain:.2f}   rounded to 2 bits afterwards {acc_rounded:.2f}   trained with 2 bits {acc_qat:.2f}")
assert acc_qat > acc_rounded + 0.05, "training with the quantizer in the loop should clearly beat rounding afterwards"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Magnitude pruning
#
# Write `prune(W, sparsity)`, which returns a copy of `W` with the fraction `sparsity` of its entries (rounded down to a whole number of entries) set to zero, smallest magnitudes first.
#
# <details><summary>Hint</summary>
#
# `np.argsort(np.abs(W), axis=None)` gives positions in the flattened array, from the smallest magnitude to the largest.
#
# </details>

# %%
def prune(W, sparsity):
    ### BEGIN SOLUTION
    out = W.copy()
    k = int(sparsity * W.size)
    out.flat[np.argsort(np.abs(W), axis=None)[:k]] = 0.0
    return out
    ### END SOLUTION

# %%
W = np.array([[0.9, -0.05, 0.3], [-0.6, 0.02, -0.1]])
P = prune(W, 0.5)
assert np.array_equal(P, [[0.9, 0, 0.3], [-0.6, 0, 0]]), f"unexpected result\n{P}"
assert W[0, 1] == -0.05, "do not modify the input array"
assert np.array_equal(prune(W, 0.0), W), "sparsity 0 should change nothing"
rng = np.random.default_rng(3)
W = rng.normal(size=(64, 64))
X = rng.normal(size=(256, 64))
err = [np.linalg.norm(X @ (prune(W, s) - W)) / np.linalg.norm(X @ W) for s in (0.2, 0.5, 0.8)]
assert err[0] < err[1] < err[2], "more pruning should mean more output error"
print("✓ Exercise 6   output error at 20%, 50%, 80% sparsity:", np.round(err, 3))

# %% [markdown]
# ## Exercise 7 · What fits?
#
# A device has `memory_gb` gigabytes (1 GB = $10^9$ bytes) free for weights. For a model with `params` weights, return the largest precision from `options` (bits per weight) that fits, or `None` if nothing does. Precisions below 16 bits also store one 16-bit scale for every group of 32 weights.

# %%
def best_precision(params, memory_gb, options=(16, 8, 4, 2)):
    ### BEGIN SOLUTION
    for bits in sorted(options, reverse=True):
        overhead = 16 / 32 if bits < 16 else 0
        if params * (bits + overhead) / 8 <= memory_gb * 1e9:
            return bits
    return None
    ### END SOLUTION

# %%
assert best_precision(7e9, 16) == 16, "7 billion weights at 16 bits are 14 GB, which fits in 16 GB"
assert best_precision(7e9, 8) == 8, "at 8 bits plus overhead the same model needs about 7.4 GB"
assert best_precision(7e9, 7) == 4, "7.4 GB does not fit in 7 GB: did you include the scales?"
assert best_precision(70e9, 16) is None, "70 billion weights need more than 16 GB even at 2 bits"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Going from 8 bits to 4 bits halves the memory. By roughly what factor does the typical rounding error of a weight grow, and why is "half the bits, twice the error" wrong?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The number of levels goes from 256 to 16, so the same range is divided into 15 gaps where it used to have 255. Each gap is 17 times wider, and the rounding error grows with it. Each bit removed doubles the gap, so four bits removed multiply it by about sixteen. Bits act on the error exponentially, which is why quality holds for a while and then falls quickly.
# <!-- END SOLUTION -->
#
# **B.** A colleague prunes 60 percent of the weights of a model to zero, saves it, and is puzzled that the file is the same size and the model runs at the same speed. What happened, and what are two ways to get a real saving?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The zeros are still stored as ordinary numbers in a matrix of the same shape, and an ordinary matrix multiplication still multiplies by them. A real saving needs either structure (remove whole rows, heads or layers, so that the matrices get smaller) or a sparse storage format with hardware or kernels that can skip zeros. The sparse format also has to store positions, so it only pays at high sparsity.
# <!-- END SOLUTION -->
#
# **C.** Why can a set of rounded weights that is *further* from the original weights still be a better quantization?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The model is judged by its outputs, and the output error depends on the weight errors together with the inputs. When inputs rise and fall together, errors on different weights can cancel in the output. Methods in the style of GPTQ deliberately move the free weights to cancel the errors already made, which increases the distance in weight space and lowers the error of the layer's output.
# <!-- END SOLUTION -->
