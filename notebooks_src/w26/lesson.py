# %% [markdown]
# # Week 26 · Model families and the modern architecture
#
# This notebook builds the parts that changed between the 2017 transformer and a current one, and trains two small models that show what the families are for.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A tiny masked language model, and proof that it uses both sides of a gap
# 2. RMSNorm
# 3. SwiGLU
# 4. Grouped-query attention with rotary positions, checked against standard multi-head attention
# 5. The 2017 block and a current block, with their parameters compared
# 6. A model configuration, read and counted
# 7. A mixture-of-experts layer, and what happens when the router plays favorites

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)

# %% [markdown]
# ## 1. A masked language model
#
# An encoder-only model such as BERT is trained by hiding some tokens and predicting them from everything that is left, on **both** sides. To see the difference from a causal model we need data where the right side matters.
#
# Our toy language has 5 words, written 0 to 4. A sentence is made of two three-word groups `(left, middle, right)`. Left and right are random, and the middle is their sum modulo 5 (the remainder after dividing by 5). So the middle word is certain if you see both neighbors, and pure chance if you see only one.

# %%
V, G = 5, 2
MASK = V                                                     # one extra token id: "hidden"

def sentences(n, gen=None):
    left, right = torch.randint(0, V, (n, G), generator=gen), torch.randint(0, V, (n, G), generator=gen)
    return torch.stack([left, (left + right) % V, right], dim=2).reshape(n, 3 * G)

print(sentences(2))

# %% [markdown]
# One model class for both families. The only difference is the attention mask: nothing hidden for the masked model, a triangle for the causal model.

# %%
class TinyTransformer(nn.Module):
    def __init__(self, causal, d=64, layers=1, T=3 * G):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V + 1, d), nn.Embedding(T, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.blocks, self.out = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False), nn.Linear(d, V)
        self.causal = causal
    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1) if self.causal else None
        return self.out(self.blocks(self.tok(x) + self.pos(torch.arange(T)), mask=mask))

def mask_tokens(x):
    """Hide one random token per sentence. Targets are -100 (ignored by the loss) wherever nothing was hidden."""
    hide = torch.zeros_like(x, dtype=torch.bool)
    hide[torch.arange(len(x)), torch.randint(0, x.shape[1], (len(x),))] = True
    return x.masked_fill(hide, MASK), x.masked_fill(~hide, -100)

inp, tgt = mask_tokens(sentences(1))
print("input  :", inp[0].tolist()); print("targets:", tgt[0].tolist())

# %% [markdown]
# Read the two rows together. The model sees `5` where a word was hidden, and only that position counts in the loss. One in six is close to the share used by BERT, which picks 15% of the tokens. (BERT adds a twist: of the chosen tokens, 80% are replaced by the mask, 10% by a random token and 10% are left alone, so that the model cannot relax when it sees no mask.)

# %%
def train(model, make, steps=500, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr); hist = []
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 50) * (0.1 + 0.9 * (1 - s / steps))
        x, y = make()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    return hist

torch.manual_seed(0)
mlm, causal = TinyTransformer(causal=False), TinyTransformer(causal=True)
h1 = train(mlm, lambda: mask_tokens(sentences(128)))
def causal_batch():
    x = sentences(128)
    return x[:, :-1], x[:, 1:]                               # predict the next word
h2 = train(causal, causal_batch)
smooth = lambda h: np.convolve(h, np.ones(20) / 20, "valid")
plt.figure(figsize=(5.6, 3)); plt.plot(smooth(h1), label="masked model", color="#2747D4"); plt.plot(smooth(h2), label="causal model", color="#B3261E")
plt.xlabel("step"); plt.ylabel("loss (smoothed)"); plt.legend(); plt.title("Two objectives, not comparable with each other"); plt.show()

# %% [markdown]
# Now the test. We hide one word at a time and measure how often each model gets it right, for each position in a group. Chance is 1 in 5, or 0.2.

# %%
test = sentences(400, torch.Generator().manual_seed(1))

@torch.no_grad()
def mlm_accuracy(offset, hide_right=False):
    hits = []
    for g in range(G):
        i = 3 * g + offset; x = test.clone(); x[:, i] = MASK
        if hide_right:
            x[:, i + 1:] = MASK                              # take the right context away as well
        hits.append((mlm(x)[:, i].argmax(-1) == test[:, i]).float().mean().item())
    return np.mean(hits)

@torch.no_grad()
def causal_accuracy(offset):
    pred = causal(test[:, :-1]).argmax(-1)                   # prediction at position i is about word i + 1
    return np.mean([(pred[:, 3 * g + offset - 1] == test[:, 3 * g + offset]).float().mean().item() for g in range(G) if 3 * g + offset > 0])

names = ["left", "middle", "right"]
rows = [[mlm_accuracy(o) for o in range(3)], [causal_accuracy(o) for o in range(3)]]
for name, r in zip(["masked model", "causal model"], rows):
    print(f"{name}:  " + "   ".join(f"{n} {a:.2f}" for n, a in zip(names, r)))
print(f"\nmasked model on the middle word, with the right side hidden too: {mlm_accuracy(1, hide_right=True):.2f}")

# %% [markdown]
# - The masked model recovers any of the three words, because the other two determine it.
# - The causal model gets the *right* word, since by then it has seen left and middle. The left and middle words are guesses: what determines them comes later.
# - Take the right context away from the masked model and it drops to chance on the middle word. It really was using both sides.
#
# This is why encoder-only models are good for *understanding* a complete text (classification, search, tagging), and why they are awkward for writing: when you write, there is no right side yet.
#
# ## 2. RMSNorm
#
# Layer norm (week 11) subtracts the mean and divides by the standard deviation. RMSNorm skips the mean and divides by the root mean square:
#
# $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \odot g$$
#
# where $g$ is a learned gain per channel.

# %%
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.gain, self.eps = nn.Parameter(torch.ones(d)), eps
    def forward(self, x):
        return x * (x.pow(2).mean(-1, keepdim=True) + self.eps).rsqrt() * self.gain

x = torch.tensor([1.0, 2.0, 3.0, 6.0])
rms, ln = RMSNorm(4), nn.LayerNorm(4)
print("RMSNorm  :", rms(x).detach().numpy().round(3)); print("LayerNorm:", ln(x).detach().numpy().round(3))
print("times 10 :", rms(10 * x).detach().numpy().round(3), " (unchanged: the scale is removed)")
print("plus 5   :", rms(x + 5).detach().numpy().round(3), " (changed: the offset is not removed)")
print("plus 5   :", ln(x + 5).detach().numpy().round(3), " (LayerNorm removes offsets too)")

# %% [markdown]
# If the numbers already have mean zero, the two agree. We subtract the mean by hand to check.

# %%
c = x - x.mean()
print("same on centered input:", torch.allclose(rms(c), ln(c), atol=1e-4))

# %% [markdown]
# ## 3. SwiGLU
#
# The 2017 feed-forward network is `down(relu(up(x)))`. A gated version makes two projections and multiplies them entry by entry. One of them goes through the smooth function SiLU, $\text{silu}(z) = z \cdot \sigma(z)$, and acts as a gate for the other:
#
# $$\text{SwiGLU}(x) = W_3\left(\text{silu}(W_1 x) \odot W_2 x\right)$$
#
# Three matrices in place of two would cost 50% more. So the hidden size is cut from $4d$ to $\frac{8}{3}d$, which gives $3 \cdot d \cdot \frac{8}{3} d = 8 d^2$ parameters, the same as before.

# %%
class ReluFFN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(self, x):
        return self.down(F.relu(self.up(x)))

class SwiGLU(nn.Module):
    def __init__(self, d, hidden=None):
        super().__init__()
        h = hidden or int(round(8 * d / 3))
        self.w1, self.w2, self.w3 = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False), nn.Linear(h, d, bias=False)
    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

count = lambda m: sum(p.numel() for p in m.parameters())
for d in [96, 768]:
    print(f"d = {d}:  2017 feed-forward {count(ReluFFN(d)):,}   SwiGLU {count(SwiGLU(d)):,}   8 d^2 = {8 * d * d:,}")

# %% [markdown]
# What does multiplying give? One gated unit can compute a product of two inputs, which a ReLU layer can only approximate by many pieces. A small regression shows it: learn $y = x_1 x_2$ with about the same number of parameters.

# %%
def fit_product(net, steps=800):
    torch.manual_seed(0); opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        x = torch.rand(256, 2) * 4 - 2
        loss = F.mse_loss(net(x)[:, 0], x[:, 0] * x[:, 1]); opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

class Gated(nn.Module):
    def __init__(self, h):
        super().__init__(); self.a, self.b, self.c = nn.Linear(2, h), nn.Linear(2, h), nn.Linear(h, 1)
    def forward(self, x): return self.c(F.silu(self.a(x)) * self.b(x))
torch.manual_seed(0)
plain, gated = nn.Sequential(nn.Linear(2, 14), nn.ReLU(), nn.Linear(14, 1)), Gated(8)
print(f"ReLU  : {count(plain)} parameters, error {fit_product(plain):.4f}\ngated : {count(gated)} parameters, error {fit_product(gated):.4f}")

# %% [markdown]
# This toy task was chosen to favor gating. On language the reported gains are modest, and they are found by experiment and not derived from theory.
#
# ## 4. Grouped-query attention, with rotary positions
#
# In standard multi-head attention each head has its own queries, keys and values. In **grouped-query attention** (GQA) several query heads share one key head and one value head. With as many groups as heads it is the standard version. With one group it is called multi-query attention.
#
# Rotary positions (week 19) turn pairs of numbers in each query and key by an angle that grows with the position.

# %%
def rope(x, base=10000.0):
    """x: (batch, heads, T, d_head). Rotate the pairs (x[..., :half], x[..., half:]) by position-dependent angles."""
    T, half = x.shape[-2], x.shape[-1] // 2
    angle = torch.arange(T)[:, None] * base ** (-torch.arange(half) / half)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], dim=-1)

class GroupedQueryAttention(nn.Module):
    def __init__(self, d, heads, groups, use_rope=True):
        super().__init__()
        assert heads % groups == 0
        self.h, self.g, self.dh, self.use_rope = heads, groups, d // heads, use_rope
        self.q = nn.Linear(d, heads * self.dh, bias=False)
        self.k = nn.Linear(d, groups * self.dh, bias=False)  # fewer key heads ...
        self.v = nn.Linear(d, groups * self.dh, bias=False)  # ... and fewer value heads
        self.o = nn.Linear(heads * self.dh, d, bias=False)
    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, T, self.g, self.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.g, self.dh).transpose(1, 2)
        if self.use_rope:
            q, k = rope(q), rope(k)
        share = self.h // self.g
        k, v = k.repeat_interleave(share, dim=1), v.repeat_interleave(share, dim=1)   # each group serves several heads
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))

d, H = 64, 8
x = torch.randn(2, 10, d)
for g in [8, 4, 2, 1]:
    att = GroupedQueryAttention(d, H, g)
    print(f"{g} groups: output {tuple(att(x).shape)}   parameters {count(att):6,}   key matrix {tuple(att.k.weight.shape)}")

# %% [markdown]
# Is it correct? With groups equal to heads, and without rotary positions, it must match PyTorch's own multi-head attention when both hold the same weights.

# %%
gqa = GroupedQueryAttention(d, H, H, use_rope=False)
mha = nn.MultiheadAttention(d, H, bias=False, batch_first=True)
with torch.no_grad():
    mha.in_proj_weight.copy_(torch.cat([gqa.q.weight, gqa.k.weight, gqa.v.weight])); mha.out_proj.weight.copy_(gqa.o.weight)
causal_mask = torch.triu(torch.ones(10, 10, dtype=torch.bool), 1)
reference, _ = mha(x, x, x, attn_mask=causal_mask, need_weights=False)
print("groups = heads matches nn.MultiheadAttention:", torch.allclose(gqa(x), reference, atol=1e-5))

# %% [markdown]
# The reason for sharing is the **KV cache** of week 22. While generating, a model keeps the keys and values of all previous tokens:
#
# $$\text{bytes} = 2 \times \text{layers} \times \text{groups} \times d_{\text{head}} \times \text{tokens} \times \text{bytes per number}$$

# %%
def kv_cache_gb(layers, groups, d_head, tokens, bytes_per=2):
    return 2 * layers * groups * d_head * tokens * bytes_per / 1e9

for g in [32, 8, 1]:
    print(f"{g:2d} groups: " + "   ".join(f"{t:7,} tokens {kv_cache_gb(32, g, 128, t):7.2f} GB" for t in [4096, 32768, 131072]))

# %% [markdown]
# These are the numbers for one conversation with a 32-layer model of width 4,096. A server handles many conversations at once, so this memory often decides how many.
#
# ## 5. Two blocks, side by side

# %%
class Block2017(nn.Module):
    """Post-norm, LayerNorm, full multi-head attention with biases, ReLU."""
    def __init__(self, d, heads):
        super().__init__()
        self.attn, self.ffn = nn.MultiheadAttention(d, heads, batch_first=True), ReluFFN(d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
    def forward(self, x):
        T = x.shape[1]; m = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        x = self.n1(x + self.attn(x, x, x, attn_mask=m, need_weights=False)[0])
        return self.n2(x + self.ffn(x))

class BlockNow(nn.Module):
    """Pre-norm, RMSNorm, grouped-query attention with rotary positions, SwiGLU, no biases."""
    def __init__(self, d, heads, groups):
        super().__init__()
        self.attn, self.ffn = GroupedQueryAttention(d, heads, groups), SwiGLU(d)
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))

d, H = 768, 12
old, new = Block2017(d, H), BlockNow(d, H, 4)
print(f"{'':>14}{'2017':>12}{'current':>12}")
for part, a, b in [("attention", old.attn, new.attn), ("feed-forward", old.ffn, new.ffn), ("norms", nn.ModuleList([old.n1, old.n2]), nn.ModuleList([new.n1, new.n2])), ("block", old, new)]:
    print(f"{part:>14}{count(a):>12,}{count(b):>12,}")
x = torch.randn(1, 5, d)
print("both map", tuple(x.shape), "to", tuple(old(x).shape), "and", tuple(new(x).shape))

# %% [markdown]
# The outside is identical: a sequence of vectors goes in, a sequence of vectors of the same shape comes out. Everything you learned in week 20 still holds. The inside is leaner in attention, and unchanged in size in the feed-forward part.
#
# ## 6. Reading a configuration
#
# Models are published with a small file of settings. This one is invented, in the usual style. Every number in it now means something to you.

# %%
config = dict(vocab_size=32000, hidden_size=4096, num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
              intermediate_size=11008, max_position_embeddings=32768, rope_theta=10000.0, rms_norm_eps=1e-5, tie_word_embeddings=False)

def describe(c):
    d, L, H, G, h = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"], c["intermediate_size"]
    dh = d // H
    attn = d * H * dh + 2 * d * G * dh + H * dh * d
    ffn, norms, emb = 3 * d * h, 2 * d, c["vocab_size"] * d
    total = L * (attn + ffn + norms) + d + emb * (1 if c["tie_word_embeddings"] else 2)
    print(f"head size {dh}, {H // G} query heads per key-value group, feed-forward width {h / d:.2f} d")
    print(f"per block: attention {attn:,}   feed-forward {ffn:,}\ntotal {total:,} parameters, {2 * total / 1e9:.1f} GB in 16-bit")
    print(f"KV cache at the full {c['max_position_embeddings']:,} tokens: {kv_cache_gb(L, G, dh, c['max_position_embeddings']):.1f} GB")
    return total
total = describe(config)

# %% [markdown]
# ## 7. Mixture-of-experts
#
# A mixture-of-experts layer replaces one feed-forward network by several (the experts). A small linear **router** scores the experts for each token, and only the best $k$ run. The model holds many parameters and uses few of them per token.

# %%
class MoE(nn.Module):
    def __init__(self, d, n_experts=4, k=2):
        super().__init__()
        self.k, self.router = k, nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d) for _ in range(n_experts)])
    def forward(self, x):                                    # x: (tokens, d)
        probs = torch.softmax(self.router(x), dim=-1)        # (tokens, experts)
        top_p, top_i = probs.topk(self.k, dim=-1)
        top_p = top_p / top_p.sum(-1, keepdim=True)          # the chosen experts' weights sum to 1
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            token, slot = torch.where(top_i == e)            # which tokens chose this expert?
            if len(token):
                out[token] += top_p[token, slot, None] * expert(x[token])
        load = torch.bincount(top_i.flatten(), minlength=len(self.experts)).float() / top_i.numel()
        return out, probs, load

torch.manual_seed(0)
moe = MoE(32, n_experts=4, k=2)
out, probs, load = moe(torch.randn(1000, 32))
print("output:", tuple(out.shape), "  share of the work per expert:", load.numpy().round(2))
one = count(moe.experts[0])
print(f"parameters held: {count(moe):,}   used for each token: {2 * one + count(moe.router):,}")

# %% [markdown]
# ### Balancing the load
#
# Left alone, a router tends to play favorites. An expert that is chosen early gets trained, becomes better, and is chosen more. We train on data with four hidden kinds of tokens, and compare plain training with training that adds a small penalty. The penalty is $E \sum_e \bar p_e^2$, where $\bar p_e$ is the average routing probability of expert $e$ over the batch. It is smallest, exactly 1, when all experts are used equally.

# %%
torch.manual_seed(5)
centers, maps = torch.randn(4, 16) * 2, torch.randn(4, 16, 16) / 4
def moe_batch(n=256):
    kind = torch.randint(0, 4, (n,))
    x = centers[kind] + 0.5 * torch.randn(n, 16)
    return x, torch.tanh(torch.einsum("nij,nj->ni", maps[kind], x)), kind

def train_moe(balance, seed=0, steps=300):
    torch.manual_seed(seed); m = MoE(16, 4, k=1)
    with torch.no_grad():
        m.router.weight[0] += 0.6 * centers.mean(0)          # expert 0 starts with an advantage
    opt = torch.optim.Adam(m.parameters(), lr=3e-3); loads = []
    for _ in range(steps):
        x, y, _ = moe_batch(); out, probs, load = m(x)
        out = out * probs.max(-1, keepdim=True).values        # with k = 1 this lets gradients reach the router
        loss = F.mse_loss(out, y) + balance * 4 * (probs.mean(0) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step(); loads.append(load.numpy())
    with torch.no_grad():
        x, y, kind = moe_batch(4000); out, probs, load = m(x)
        table = torch.zeros(4, 4, dtype=torch.long); table.index_put_((kind, probs.argmax(-1)), torch.ones(4000, dtype=torch.long), accumulate=True)
        return np.array(loads), F.mse_loss(out * probs.max(-1, keepdim=True).values, y).item(), table

fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
for ax, bal in zip(axes, [0.0, 0.1]):
    loads, err, table = train_moe(bal)
    for e in range(4): ax.plot(loads[:, e], label=f"expert {e}")
    ax.set_title(f"balance penalty {bal}"); ax.set_xlabel("step")
    print(f"penalty {bal}: error {err:.3f}   final shares {loads[-50:].mean(0).round(2)}\n  tokens of each kind (row) sent to each expert (column):\n{table.numpy()}")
axes[0].set_ylabel("share of tokens"); axes[1].legend(); plt.show()

# %% [markdown]
# Without the penalty, every token goes to expert 0. Three quarters of the parameters are never used and never trained, and the error is higher. With the penalty all four experts work.
#
# The shares are still not equal: two kinds of tokens go to the same expert, and another kind is split. The penalty evens out the *average probabilities*, while the routing takes the single best expert, so equal probabilities on average do not guarantee equal counts. Real systems therefore watch the counts, limit how many tokens an expert may accept, or adjust the router until the counts are even.
#
# ## On your own machine
#
# With the `transformers` library installed and a connection to download weights, you can compare a real configuration with the one we invented, and ask a real masked model to fill a gap. Use the names of any published models you have access to. This block is not executed here.
#
# ```python
# from transformers import AutoConfig, pipeline
#
# c = AutoConfig.from_pretrained("path-or-name-of-a-decoder-model")
# print(c)      # look for hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, intermediate_size
#
# fill = pipeline("fill-mask", model="bert-base-uncased")
# for guess in fill("The river [MASK] was flooded after the storm."):
#     print(round(guess["score"], 3), guess["token_str"])
# ```
#
# ## Recap
#
# - Masked models see both sides of a gap and are built for understanding. Causal models see one side and can write.
# - RMSNorm drops the mean, SwiGLU adds a multiplicative gate at equal parameter count, rotary positions live inside attention.
# - Grouped-query attention with groups equal to heads *is* multi-head attention. Fewer groups shrink the KV cache in proportion.
# - A mixture-of-experts layer holds many parameters and uses few per token, and its router has to be kept balanced.
#
# Next: open the practice notebook and write these pieces yourself.
