# %% [markdown]
# # Week 18 · Multi-head, masked and cross-attention
#
# Last week you built one attention head. This notebook turns it into the version that real transformers use, one small step per cell.
#
# **How to use it.** Before you run a cell, say what you expect it to print, especially the shapes. Then run it. Most bugs in transformer code are shape bugs, and predicting shapes is the best way to stop making them.
#
# **What we build**
#
# 1. One sentence, two questions: why a single head is not enough
# 2. Multi-head attention with a loop over heads, then the batched version with one reshape, checked equal
# 3. The causal mask, checked against PyTorch
# 4. An experiment: train a tiny language model with and without the mask, and see what cheating does
# 5. Padding masks
# 6. Cross-attention between two sequences
#
# Everything runs on a laptop CPU in well under a minute.

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# ## 1. One head makes one weighted average
#
# Take the word "it" in "the dog slept because it was tired". To understand it, a model may want to know *which noun it stands for* ("dog") and also *what is said about it* ("tired"). One head has one row of weights for "it", and that row sums to 1. If it wants both words, it has to split.
#
# Below, "dog" and "tired" each carry a value vector. A single head that likes both equally returns their midpoint.

# %%
v_dog = torch.tensor([4.0, 0.0])
v_tired = torch.tensor([0.0, 2.0])

one_head = 0.5 * v_dog + 0.5 * v_tired
print("one head, split attention :", one_head)

# Two different value vectors with the same midpoint: the single head cannot tell the cases apart
v_a, v_b = torch.tensor([0.0, 0.0]), torch.tensor([4.0, 2.0])
print("a different pair of words :", 0.5 * v_a + 0.5 * v_b)

two_heads = torch.cat([v_dog, v_tired])
print("two heads, side by side   :", two_heads)

# %% [markdown]
# Two different situations gave the single head the same answer: averaging lost information. Two heads, each looking at one word, keep both facts, because their outputs are placed **side by side** and not averaged together.
#
# ## 2. Multi-head attention
#
# ### Version A: a loop over heads
#
# The direct reading of the idea: build `h` small copies of last week's `SelfAttention`, run each one, and join the outputs. To keep the total size the same, each head works with vectors of size `d_head = d_model / h`.

# %%
class Head(nn.Module):
    """One attention head: last week's module, unchanged."""
    def __init__(self, d_model, d_head):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_head, bias=False)
        self.W_k = nn.Linear(d_model, d_head, bias=False)
        self.W_v = nn.Linear(d_model, d_head, bias=False)

    def forward(self, x):
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        return torch.softmax(scores, dim=-1) @ v

class MultiHeadLoop(nn.Module):
    def __init__(self, d_model, h):
        super().__init__()
        self.heads = nn.ModuleList([Head(d_model, d_model // h) for _ in range(h)])
        self.W_o = nn.Linear(d_model, d_model, bias=False)       # the output projection

    def forward(self, x):
        outs = [head(x) for head in self.heads]                  # h tensors of shape (batch, n, d_head)
        return self.W_o(torch.cat(outs, dim=-1))                 # (batch, n, d_model)

x = torch.randn(3, 4, 8)            # 3 sentences, 4 tokens, d_model = 8
loop = MultiHeadLoop(d_model=8, h=2)
print("one head gives  :", tuple(loop.heads[0](x).shape))
print("joined and mixed:", tuple(loop(x).shape))

# %% [markdown]
# The output has the same shape as the input. That matters: in week 20 we stack these layers, and the output of one is the input of the next.
#
# ### Why the output projection?
#
# After concatenation, columns 0 to 3 hold only what head 0 found and columns 4 to 7 only what head 1 found. `W_o` is a learned matrix that mixes them, so that later layers can use combinations of what the heads found.
#
# ### Version B: one big projection and a reshape
#
# A Python loop is slow on a GPU. The same computation can be done for all heads at once. The observation is that `h` matrices of shape `(d_model, d_head)` placed side by side are one matrix of shape `(d_model, d_model)`. So we project once, then **cut** the result into heads.
#
# Watch the shapes.

# %%
batch, n, d_model, h = 3, 4, 8, 2
d_head = d_model // h
W_q = nn.Linear(d_model, d_model, bias=False)

q = W_q(x)
print("1. project                 ", tuple(q.shape))
q = q.view(batch, n, h, d_head)
print("2. cut the last axis       ", tuple(q.shape), " (batch, n, heads, d_head)")
q = q.transpose(1, 2)
print("3. bring heads to the front", tuple(q.shape), " (batch, heads, n, d_head)")

# %% [markdown]
# Why the transpose? Matrix multiplication in PyTorch works on the **last two** axes and treats everything before them as a batch. We want an `n × n` table of scores per head, so `n` and `d_head` must be the last two axes. After the transpose, a head is one more batch axis, and `q @ k.transpose(-2, -1)` does the right thing for every head at once.
#
# A tempting mistake is to go from step 1 to step 3 with a single `view`. The shape comes out right and the content is scrambled. See it with numbers that say where they came from:

# %%
# entry = 10 * token + column, so we can read off where each number came from
label = (10 * torch.arange(4)[:, None] + torch.arange(8)[None, :])[None]      # (1, 4, 8)
right = label.view(1, 4, 2, 4).transpose(1, 2)
wrong = label.view(1, 2, 4, 4)
print("same shape:", tuple(right.shape), tuple(wrong.shape))
print("right, head 0 (columns 0-3 of tokens 0, 1, 2, 3):")
print(right[0, 0])
print("wrong, head 0 (both halves of tokens 0 and 1 only):")
print(wrong[0, 0])

# %% [markdown]
# In the wrong version "head 0" never sees tokens 2 and 3. No error is raised, and a model trained this way only does a little worse than it should, which makes the bug hard to find.
#
# Now the full batched module. It also has a slot for a causal mask, which we fill in the next section.

# %%
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, max_len=64, causal=False):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by the number of heads"
        self.h, self.d_head, self.causal = h, d_model // h, causal
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        # True on and below the diagonal: token i may look at tokens 0..i
        self.register_buffer("mask", torch.tril(torch.ones(max_len, max_len, dtype=torch.bool)))

    def split(self, t):                                  # (batch, n, d_model) -> (batch, h, n, d_head)
        b, n, _ = t.shape
        return t.view(b, n, self.h, self.d_head).transpose(1, 2)

    def forward(self, x, return_weights=False):
        b, n, d = x.shape
        q, k, v = self.split(self.W_q(x)), self.split(self.W_k(x)), self.split(self.W_v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)          # (batch, h, n, n)
        if self.causal:
            scores = scores.masked_fill(~self.mask[:n, :n], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        z = weights @ v                                                    # (batch, h, n, d_head)
        z = z.transpose(1, 2).reshape(b, n, d)                             # (batch, n, d_model)
        out = self.W_o(z)
        return (out, weights) if return_weights else out

# %% [markdown]
# ### Are the two versions the same?
#
# Copy the weights of the loop version into the batched one and compare. `nn.Linear` stores its matrix as `(out, in)`, so stacking heads side by side means concatenating along axis 0.

# %%
fast = MultiHeadAttention(d_model=8, h=2)
with torch.no_grad():
    for name in ["W_q", "W_k", "W_v"]:
        stacked = torch.cat([getattr(head, name).weight for head in loop.heads], dim=0)
        getattr(fast, name).weight.copy_(stacked)
    fast.W_o.weight.copy_(loop.W_o.weight)

print("loop and batched versions agree:", torch.allclose(loop(x), fast(x), atol=1e-6))

# %% [markdown]
# ### Do more heads cost more parameters?
#
# Predict the answer, then run.

# %%
for heads in [1, 2, 4, 8]:
    m = MultiHeadAttention(d_model=64, h=heads)
    print(f"{heads} heads of size {64 // heads:2d}: {sum(p.numel() for p in m.parameters()):,} parameters")

# %% [markdown]
# The same number every time: four matrices of 64 × 64. Heads divide the vector, they do not add to it. The number of heads decides how many separate patterns you get and how wide each one is.
#
# ## 3. The causal mask
#
# A language model must predict token `i + 1` from tokens `0..i`. If token `i` can attend to token `i + 1`, it can read the answer. The fix: before the softmax, set the score of every forbidden pair to minus infinity. Since $e^{-\infty} = 0$, those weights become exactly zero and the rest still sum to 1.

# %%
scores = torch.tensor([[1.0, 2.0, 0.5, 3.0],
                       [0.2, 1.0, 1.5, 0.1],
                       [2.0, 0.3, 1.0, 0.7],
                       [0.5, 0.5, 0.5, 0.5]])
allowed = torch.tril(torch.ones(4, 4, dtype=torch.bool))
masked = scores.masked_fill(~allowed, float("-inf"))
print("allowed:\n", allowed.int())
print("masked scores:\n", masked)
print("weights:\n", torch.softmax(masked, dim=-1))

# %% [markdown]
# Row 0 can only look at itself, so its weight is 1. Row 3 is the last token and may look everywhere.
#
# **Why not zero out the weights after the softmax?** Because then the rows no longer sum to 1, and the forbidden scores have already influenced the allowed weights through the denominator. Compare:

# %%
late = torch.softmax(scores, dim=-1) * allowed
print("zeroed after softmax, row sums:", late.sum(-1))
print("masked before softmax, row sums:", torch.softmax(masked, dim=-1).sum(-1))

# %% [markdown]
# ### A buffer, not a parameter
#
# In the module, the mask was stored with `register_buffer`. A buffer moves with the model (to a GPU, into a saved file) but the optimizer never touches it, which is right for a constant.

# %%
causal = MultiHeadAttention(d_model=8, h=2, causal=True)
print("parameters:", [name for name, _ in causal.named_parameters()])
print("buffers   :", [name for name, _ in causal.named_buffers()])

# %% [markdown]
# ### Check against PyTorch
#
# `F.scaled_dot_product_attention` has an `is_causal=True` switch that applies this mask. We give it our projected heads and compare.

# %%
q, k, v = causal.split(causal.W_q(x)), causal.split(causal.W_k(x)), causal.split(causal.W_v(x))
reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
reference = causal.W_o(reference.transpose(1, 2).reshape(3, 4, 8))
print("matches PyTorch with is_causal=True:", torch.allclose(causal(x), reference, atol=1e-6))

# %% [markdown]
# ### The property we wanted
#
# Change the last token. With the mask, no earlier output may move.

# %%
x2 = x.clone()
x2[:, -1] = torch.randn(3, 8)
for name, layer in [("no mask", fast), ("causal mask", causal)]:
    change = (layer(x) - layer(x2)).abs().amax(dim=(0, 2))
    print(f"{name:12s} largest change at each position:", [round(c, 3) for c in change.tolist()])

# %% [markdown]
# With the mask, positions 0, 1 and 2 did not change at all. So the output at position `i` is what the model would have computed if the text had stopped there. One pass over a sentence of `n` tokens therefore gives `n` honest predictions, each with its own training signal.
#
# ## 4. What happens if you let the model cheat
#
# We train the same tiny character model twice: once with the causal mask, once without. The task is next-character prediction on a small synthetic corpus.
#
# Two ingredients are borrowed from the next two weeks. We add a learned vector for each **position**, so that the model can express "look one step to the right" (week 19). And after attention we use a small MLP on each token, with residual connections (week 11) around both (week 20).

# %%
import random
random.seed(0)
animals = ["cat", "dog", "fox", "hen", "owl"]
places = ["barn", "hill", "lake", "wood"]
verbs = ["sat by", "ran to", "hid in", "came from"]
text = " ".join(f"the {random.choice(animals)} {random.choice(verbs)} the {random.choice(places)}." for _ in range(600))
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
train, val = data[:-2000], data[-2000:]
print(len(text), "characters,", len(chars), "distinct")
print(text[:120])

# %%
CONTEXT = 24

def get_batch(source, batch=32):
    starts = torch.randint(0, len(source) - CONTEXT - 1, (batch,))
    inputs = torch.stack([source[s:s + CONTEXT] for s in starts])
    targets = torch.stack([source[s + 1:s + CONTEXT + 1] for s in starts])   # the same text, one step later
    return inputs, targets

class TinyLM(nn.Module):
    def __init__(self, causal, d=48, h=4):
        super().__init__()
        self.tok = nn.Embedding(len(chars), d)
        self.pos = nn.Embedding(CONTEXT, d)
        self.attn = MultiHeadAttention(d, h, max_len=CONTEXT, causal=causal)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.out = nn.Linear(d, len(chars))

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return self.out(x)

def train_model(causal, steps=500):
    torch.manual_seed(1)
    model = TinyLM(causal)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    history = []
    for step in range(steps):
        inputs, targets = get_batch(train)
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
    return model, history

honest, honest_loss = train_model(causal=True)
cheater, cheater_loss = train_model(causal=False)
print(f"final training loss   with mask: {np.mean(honest_loss[-50:]):.3f}   without mask: {np.mean(cheater_loss[-50:]):.3f}")

# %% [markdown]
# Judged by training loss the unmasked model looks far better. Now ask both to do the job they were trained for: continue a text whose future does not exist yet.

# %%
@torch.no_grad()
def generate(model, prompt, length=90):
    torch.manual_seed(0)
    ids = [stoi[c] for c in prompt]
    for _ in range(length):
        context = torch.tensor([ids[-CONTEXT:]])
        probs = torch.softmax(model(context)[0, -1], dim=-1)          # only the last position predicts something new
        ids.append(torch.multinomial(probs, 1).item())
    return "".join(chars[i] for i in ids)

print("with mask    :", generate(honest, "the fox "))
print("without mask :", generate(cheater, "the fox "))

# %% [markdown]
# The masked model writes recognizable sentences. The unmasked model writes noise. During training it learned one trick, "copy the token on my right", and when generating there is no token on the right.
#
# Measure it. The honest question is: given a prefix and nothing after it, how well does the model predict the next character? We cut held-out text after `t` characters, for every `t`, and score the prediction made at the cut.

# %%
@torch.no_grad()
def loss_by_prefix(model):
    torch.manual_seed(5)
    inputs, targets = get_batch(val, 800)
    return [F.cross_entropy(model(inputs[:, :t])[:, -1], targets[:, t - 1]).item() for t in range(1, CONTEXT + 1)]

honest_prefix, cheater_prefix = loss_by_prefix(honest), loss_by_prefix(cheater)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(honest_loss, color="#17694A", label="causal mask")
axes[0].plot(cheater_loss, color="#B3261E", label="no mask")
axes[0].set_xlabel("training step"); axes[0].set_ylabel("training loss"); axes[0].set_ylim(0, 3.2); axes[0].legend()
axes[0].set_title("The model that cheats has the better-looking curve", fontsize=10)
axes[1].plot(range(1, CONTEXT + 1), honest_prefix, "o-", ms=4, color="#17694A", label="causal mask")
axes[1].plot(range(1, CONTEXT + 1), cheater_prefix, "o-", ms=4, color="#B3261E", label="no mask")
axes[1].axhline(math.log(len(chars)), color="#999999", ls=":", label="uniform guessing")
axes[1].set_xlabel("characters of prefix the model is given"); axes[1].set_ylabel("loss on the next character"); axes[1].legend(fontsize=8)
axes[1].set_title("The honest test: the future is really missing", fontsize=10)
plt.tight_layout(); plt.show()
print(f"average over prefix lengths 1 to {CONTEXT - 1}   with mask: {np.mean(honest_prefix[:-1]):.2f}   without mask: {np.mean(cheater_prefix[:-1]):.2f}")
print(f"prefix of the full {CONTEXT} characters        with mask: {honest_prefix[-1]:.2f}   without mask: {cheater_prefix[-1]:.2f}")

# %% [markdown]
# On the right, the unmasked model is worse than guessing at random for most prefix lengths: it is confidently wrong.
#
# Now look at the very last point, a prefix that fills the whole window. There the unmasked model is fine. That is not a glitch. In training, the last position of a window is the only one whose next token is **not** in the input, so it is the only position that had to learn to predict. This shows exactly what the mask buys: without it a window of 24 characters gives **one** honest training signal, and with it the same window gives **24**.
#
# Remember this picture. A training loss that falls close to zero on natural text is not good news, it is a sign that the answer is leaking into the input.
#
# Let us look at how the cheater does it: the attention weights of all four heads, for the same input.

# %%
sample = data[:14][None]
fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
for row, (model, name) in enumerate([(honest, "masked"), (cheater, "unmasked")]):
    emb = model.tok(sample) + model.pos(torch.arange(sample.shape[1]))
    _, w = model.attn(emb, return_weights=True)
    for head in range(4):
        ax = axes[row, head]
        ax.imshow(w[0, head].detach(), cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{name}, head {head}", fontsize=9)
        ax.set_xticks(range(14)); ax.set_xticklabels([c if c != " " else "_" for c in text[:14]], fontsize=8)
        ax.set_yticks(range(14)); ax.set_yticklabels([c if c != " " else "_" for c in text[:14]], fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Top row: everything above the diagonal is empty, and the heads differ from one another. Bottom row: look for a bright line one step **above** the diagonal. That is "look one to the right", the cheat, learned by gradient descent because nothing forbade it.
#
# ## 5. Padding masks
#
# Sentences in a batch have different lengths, and a tensor must be rectangular, so short ones are filled up with a special `<pad>` token. Nobody should attend to padding. A padding mask marks which **keys** are real. It has one row per sentence, and we shape it to `(batch, 1, 1, n)` so that it broadcasts over heads and over queries.

# %%
lengths = torch.tensor([4, 2, 3])                                    # real tokens in each of the 3 sentences
real = torch.arange(4)[None, :] < lengths[:, None]                   # (batch, n)
print("real tokens:\n", real.int())

scores = torch.randn(3, 2, 4, 4)                                     # (batch, heads, n, n)
pad_mask = real[:, None, None, :]                                    # (batch, 1, 1, n)
weights = torch.softmax(scores.masked_fill(~pad_mask, float("-inf")), dim=-1)
print("sentence 1 (2 real tokens), head 0:\n", weights[1, 0])

# %% [markdown]
# The last two columns are zero. To combine a padding mask with a causal mask, allow a pair only if **both** allow it:

# %%
both = pad_mask & torch.tril(torch.ones(4, 4, dtype=torch.bool))     # (batch, 1, n, n) by broadcasting
print("sentence 1, both masks:\n", both[1, 0].int())

# %% [markdown]
# One trap: if a row has no allowed entry at all, softmax receives only minus infinities and returns `nan`. That happens, for example, when padding is placed on the **left** and combined with a causal mask. The rows of the padding tokens themselves are then empty.

# %%
left_padded = torch.tensor([False, True, True])                      # the first token is padding
m = left_padded[None, :] & torch.tril(torch.ones(3, 3, dtype=torch.bool))
print(torch.softmax(torch.zeros(3, 3).masked_fill(~m, float("-inf")), dim=-1))

# %% [markdown]
# Libraries avoid this by letting every token attend to itself, or by replacing the `nan` rows afterwards. Their outputs are ignored anyway.
#
# ## 6. Cross-attention
#
# So far queries, keys and values came from one sequence. In **cross-attention**, the queries come from one sequence and the keys and values from another. A translator writing French uses it to look at the English source. The formula does not change; the score table becomes a rectangle.

# %%
class CrossAttention(nn.Module):
    """Queries from x, keys and values from context. One head, to keep the shapes in view."""
    def __init__(self, d_x, d_context, d_k):
        super().__init__()
        self.W_q = nn.Linear(d_x, d_k, bias=False)
        self.W_k = nn.Linear(d_context, d_k, bias=False)
        self.W_v = nn.Linear(d_context, d_k, bias=False)

    def forward(self, x, context):
        q, k, v = self.W_q(x), self.W_k(context), self.W_v(context)
        w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1]), dim=-1)
        return w @ v, w

cross = CrossAttention(d_x=8, d_context=12, d_k=6)
target, source = torch.randn(1, 4, 8), torch.randn(1, 7, 12)
z, w = cross(target, source)
print("target:", tuple(target.shape), " source:", tuple(source.shape))
print("weights:", tuple(w.shape), "  output:", tuple(z.shape))

# %% [markdown]
# One output per **target** token, however long the source is. The two sequences may even have different embedding sizes, because each has its own projection.
#
# ### Watch cross-attention learn an alignment
#
# A toy translation task. The source is a sequence of 6 letters. The target is the same sequence **reversed**, in another alphabet (letter `i` becomes symbol `i`). To produce target position `t`, the model has to look at source position `5 - t`. The queries are built from the target position, the keys from the source.

# %%
class ToyTranslator(nn.Module):
    def __init__(self, vocab=10, n=6, d=32):
        super().__init__()
        self.src, self.src_pos, self.tgt_pos = nn.Embedding(vocab, d), nn.Embedding(n, d), nn.Embedding(n, d)
        self.cross = CrossAttention(d, d, d)
        self.out = nn.Linear(d, vocab)
        self.n = n

    def forward(self, src):
        positions = torch.arange(self.n)
        context = self.src(src) + self.src_pos(positions)
        queries = self.tgt_pos(positions).expand(src.shape[0], -1, -1)
        z, w = self.cross(queries, context)
        return self.out(z), w

torch.manual_seed(0)
toy = ToyTranslator()
opt = torch.optim.Adam(toy.parameters(), lr=5e-3)
for step in range(401):
    src = torch.randint(0, 10, (64, 6))
    logits, w = toy(src)
    loss = F.cross_entropy(logits.flatten(0, 1), src.flip(1).flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        acc = (logits.argmax(-1) == src.flip(1)).float().mean().item()
        print(f"step {step:3d}   loss {loss.item():.3f}   accuracy {acc:.2f}")

plt.figure(figsize=(3.8, 3.4))
plt.imshow(w[0].detach(), cmap="Blues", vmin=0, vmax=1)
plt.xlabel("source position (keys)"); plt.ylabel("target position (queries)"); plt.title("Learned alignment", fontsize=10); plt.colorbar(fraction=0.046)
plt.show()

# %% [markdown]
# The weights form the reversed diagonal. Nobody supplied the alignment: it was the only way to lower the loss.
#
# ## Recap
#
# - One head produces one weighted average per token. Several heads, side by side, keep several separate findings.
# - Splitting is `view` then `transpose`; merging is `transpose` then `reshape`. The parameter count does not depend on the number of heads.
# - The causal mask writes minus infinity over the future **before** the softmax. One sentence then yields a training signal at every position.
# - A model that can see the future gets a wonderful training loss and is useless.
# - Padding masks hide filler keys. Cross-attention takes queries from one sequence and keys and values from another.
#
# Next: the practice notebook, where you write each of these pieces yourself.
