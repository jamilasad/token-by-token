# %% [markdown]
# # Week 34 · Fast inference
#
# This notebook builds the main speed tricks of a language model server at toy scale, and checks each one against the slow version.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. Timings differ from machine to machine, so read them as ratios.
#
# **What we build**
#
# 1. A GPT with a KV cache, checked for identical logits and timed
# 2. The memory formula of the cache
# 3. A batch of prompts with different lengths: padding, positions and the mask
# 4. Attention computed in tiles
# 5. Speculative decoding with two small models, and a test that the output distribution is unchanged
# 6. A queue simulator: static against continuous batching
# 7. Cache memory in fixed-size pages

# %%
import math
import time
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. A GPT that remembers its keys and values
#
# This is the GPT of week 21 with two additions. The attention layer can receive the keys and values of earlier tokens and glue its new ones on the end. And the caller can say which **positions** the new tokens have, since a token fed on its own is no longer at position 0.

# %%
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, past, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x)), (k, v)

class GPT(nn.Module):
    def __init__(self, vocab, d=48, heads=4, layers=2, ctx=256):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx, cache=None, positions=None, pad_mask=None):
        """idx: the NEW tokens (B, T). cache: one (k, v) pair per layer. pad_mask: (B, past + T), True for real tokens."""
        B, T = idx.shape
        past = 0 if cache is None else cache[0][0].shape[2]
        if positions is None:
            positions = torch.arange(past, past + T).expand(B, T)
        mask = torch.ones(T, past + T, dtype=torch.bool).tril(past)       # new token i sees the past and tokens up to i
        if pad_mask is not None:
            mask = mask[None, None] & pad_mask[:, None, None, :]
        x, new_cache = self.tok(idx) + self.pos(positions), []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if cache is None else cache[i], mask)
            new_cache.append(kv)
        return self.head(self.ln(x)), new_cache

big = GPT(vocab=100, d=128, heads=4, layers=4).eval()
tokens = torch.randint(0, 100, (1, 12))
with torch.no_grad():
    full, _ = big(tokens)                                   # everything at once
    first, cache = big(tokens[:, :8])                       # phase 1: process the prompt
    steps = [first]
    for t in range(8, 12):                                  # phase 2: one token at a time
        logits, cache = big(tokens[:, t:t + 1], cache)
        steps.append(logits)
print("cache per layer: keys", tuple(cache[0][0].shape), " (batch, heads, tokens, numbers per head)")
print("largest difference between cached and uncached logits:", (torch.cat(steps, 1) - full).abs().max().item())

# %% [markdown]
# The difference is at the level of floating point noise. The cache changes the cost and leaves the answer alone. Now the cost. Without a cache, generating token number $t$ means processing all $t$ tokens again.

# %%
@torch.no_grad()
def generate(model, prompt, n_new, use_cache):
    """Greedy generation. Returns the tokens and the time taken by every step."""
    idx, cache, times = prompt, None, []
    for _ in range(n_new):
        t0 = time.perf_counter()
        if use_cache:
            logits, cache = model(idx if cache is None else idx[:, -1:], cache)
        else:
            logits, _ = model(idx)
        idx = torch.cat([idx, logits[:, -1:].argmax(-1)], dim=1)
        times.append(time.perf_counter() - t0)
    return idx, np.array(times)

prompt = torch.randint(0, 100, (1, 32))
slow, t_slow = generate(big, prompt, 200, use_cache=False)
fast, t_fast = generate(big, prompt, 200, use_cache=True)
print("same tokens:", torch.equal(slow, fast))
print(f"without cache: {t_slow.sum():.2f} s    with cache: {t_fast.sum():.2f} s    ratio {t_slow.sum() / t_fast.sum():.1f}")
print("tokens processed without cache:", sum(32 + i for i in range(200)), "  with cache:", 32 + 199)

fig, ax = plt.subplots(figsize=(6.4, 3.5))
ax.plot(t_slow * 1000, color="#B3261E", label="no cache"); ax.plot(t_fast * 1000, color="#17694A", label="KV cache")
ax.set_ylim(0, np.percentile(t_slow, 99) * 1300); ax.set_xlabel("new token number"); ax.set_ylabel("milliseconds"); ax.legend()
ax.set_title("Time for each new token")
plt.show()

# %% [markdown]
# The first point of the green line is the prompt, 32 tokens in one pass. In a real service this first phase, **prefill**, sets the *time to first token*. The flat part, **decode**, sets the *tokens per second*.
#
# ## 2. What the cache costs in memory
#
# Per token and per layer the cache holds one key vector and one value vector. If a model has $L$ layers, $h$ key/value heads of size $d_{head}$, and stores each number in $b$ bytes, then $B$ sequences of $T$ tokens need
#
# $$2 \times L \times h \times d_{head} \times T \times B \times b \text{ bytes.}$$

# %%
def kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch, bytes_per_number=2):
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per_number

measured = sum(k.element_size() * k.nelement() + v.element_size() * v.nelement() for k, v in cache)
print("our toy cache, measured:", measured, " by formula:", kv_cache_bytes(4, 4, 32, 12, 1, 4))
example = dict(layers=32, kv_heads=32, head_dim=128)
print(f"example model, 1 token      : {kv_cache_bytes(**example, tokens=1, batch=1) / 1e6:.2f} MB")
print(f"example model, 4,096 tokens : {kv_cache_bytes(**example, tokens=4096, batch=1) / 1e9:.2f} GB")
print(f"the same with 16 users      : {kv_cache_bytes(**example, tokens=4096, batch=16) / 1e9:.1f} GB")
print(f"with 8 key/value heads      : {kv_cache_bytes(32, 8, 128, 4096, 16) / 1e9:.1f} GB   (grouped-query attention, week 26)")

# %% [markdown]
# Sixteen users with 4,096 tokens each need more memory than the 14 GB of weights that such a model (about 7 billion parameters at 16 bits) would take. On a server, the cache decides how many people you can serve at once.
#
# ## 3. Batching prompts of different lengths
#
# To run several requests together, the token matrix must be rectangular, so shorter prompts are filled up with a **padding** token. For generation we pad on the **left**, so that every row ends with its real last token. Two things must be repaired: padding must be invisible to attention, and positions must count real tokens only.

# %%
rng_text = np.random.default_rng(1)
names = ["the fox", "a sailor", "the old baker", "my sister", "the engineer", "a quiet child"]
verbs = ["finds", "paints", "repairs", "carries", "forgets", "borrows"]
things = ["a red lantern", "the broken clock", "two silver keys", "an empty boat", "the long letter", "a warm loaf"]
places = ["near the harbor", "after the storm", "behind the mill", "before sunrise", "on the bridge"]

def sentence():
    pick = lambda options: options[rng_text.integers(len(options))]
    return f"{pick(names)} {pick(verbs)} {pick(things)} {pick(places)}. "

text = "".join(sentence() for _ in range(3000))
chars = ["_"] + sorted(set(text))                           # "_" is the padding token, number 0
encode = lambda s: [chars.index(c) for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)
data = torch.tensor(encode(text))

def train(model, steps, seed, lr=3e-3, ctx=48, size=24):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        i = torch.randint(0, len(data) - ctx - 1, (size,))
        x = torch.stack([data[j:j + ctx + 1] for j in i])
        logits, _ = model(x[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"{sum(p.numel() for p in model.parameters()):6d} parameters   final training loss {loss.item():.3f}")
    return model.eval()

torch.manual_seed(0)
target = train(GPT(len(chars), d=48, heads=4, layers=2), steps=400, seed=0)       # the "large" model
draft = train(GPT(len(chars), d=24, heads=2, layers=1), steps=300, seed=1)         # the small one, used in part 5

# %%
def left_pad(prompts):
    longest = max(len(p) for p in prompts)
    ids = torch.tensor([[0] * (longest - len(p)) + encode(p) for p in prompts])
    real = torch.tensor([[False] * (longest - len(p)) + [True] * len(p) for p in prompts])
    return ids, real

@torch.no_grad()
def generate_batch(model, prompts, n_new, fix_mask=True, fix_positions=True):
    ids, real = left_pad(prompts)
    positions = (real.long().cumsum(1) - 1).clamp(min=0) if fix_positions else torch.arange(ids.shape[1]).expand_as(ids)
    out, cache, new = ids, None, ids
    for _ in range(n_new):
        # a padded position may see itself, otherwise its row of attention would be empty
        mask = real if fix_mask else torch.ones_like(real)
        logits, cache = model(new, cache, positions, pad_mask=mask)
        new = logits[:, -1:].argmax(-1)
        out = torch.cat([out, new], 1)
        real = torch.cat([real, torch.ones(len(prompts), 1, dtype=torch.bool)], 1)
        positions = positions[:, -1:] + 1
    return [decode(row[ids.shape[1]:].tolist()) for row in out]

prompts = ["the fox p", "my sister repairs the b", "a"]
alone = [decode(generate(target, torch.tensor([encode(p)]), 20, True)[0][0, len(p):].tolist()) for p in prompts]
print("one at a time      :", alone)
print("batched, correct   :", generate_batch(target, prompts, 20))
print("batched, no mask   :", generate_batch(target, prompts, 20, fix_mask=False))
print("batched, wrong pos :", generate_batch(target, prompts, 20, fix_positions=False))

# %% [markdown]
# With the mask and the positions repaired, each request gets the text it would have got alone. Leave either one out and short prompts can change, silently. Compare the last two lines with the first.
#
# Padding is also waste. The three prompts have 9, 23 and 1 characters, and the rectangle has 3 x 23 cells:

# %%
lens = [len(p) for p in prompts]
print(f"useful cells: {sum(lens)} of {3 * max(lens)}  ({sum(lens) / (3 * max(lens)):.0%})")

# %% [markdown]
# ## 4. The same attention, in tiles
#
# The score matrix for $T$ tokens has $T^2$ entries. FlashAttention never stores it whole. It computes one block of scores, uses it, and throws it away. The result is exact. Here is the idea in its simplest form, in tiles of rows:

# %%
def attention_full(q, k, v):
    scores = q @ k.T / math.sqrt(k.shape[-1])
    return torch.softmax(scores, -1) @ v, scores.numel()

def attention_tiled(q, k, v, tile=32):
    """Work through blocks of queries and keys, keeping only running sums per query."""
    out, biggest = [], 0
    for q_block in q.split(tile):
        top = torch.full((len(q_block), 1), -float("inf"))   # largest score so far, for a safe softmax
        total = torch.zeros(len(q_block), 1)                 # sum of exp(score - top)
        mix = torch.zeros(len(q_block), v.shape[1])          # sum of exp(score - top) * value
        for k_block, v_block in zip(k.split(tile), v.split(tile)):
            s = q_block @ k_block.T / math.sqrt(k.shape[-1]) # only tile x tile scores exist at once
            biggest = max(biggest, s.numel())
            new_top = torch.maximum(top, s.max(1, keepdim=True).values)
            shrink, e = torch.exp(top - new_top), torch.exp(s - new_top)
            total, mix, top = total * shrink + e.sum(1, keepdim=True), mix * shrink + e @ v_block, new_top
        out.append(mix / total)
    return torch.cat(out), biggest

q, k, v = torch.randn(3, 512, 64).unbind(0)
z_full, held_full = attention_full(q, k, v)
z_tile, held_tile = attention_tiled(q, k, v)
print("same result:", torch.allclose(z_full, z_tile, atol=1e-5))
print("scores held at once: full", held_full, "  tiled", held_tile)

# %% [markdown]
# The number of multiplications has not changed. What changed is how much has to be held at once, and on a GPU a small tile fits in the fast memory next to the processor. The real implementation is written at a much lower level, which is why it is faster and ours is not.
#
# ## 5. Speculative decoding
#
# A small **draft** model proposes $k$ tokens. The large **target** model reads all of them in a single pass, which gives its own distribution at every proposed position. Each proposal $x$ is then accepted with probability $\min(1, p(x)/q(x))$, where $p$ is the target's probability and $q$ the draft's. On the first rejection we sample a replacement from what is left of $p$ after removing $q$, and stop.

# %%
def accept_or_replace(p, q, x, rng):
    """One verification. Returns (token, accepted)."""
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True
    left = np.maximum(p - q, 0)
    return int(rng.choice(len(p), p=left / left.sum())), False

# Test the rule on its own, with two made-up distributions over four tokens.
p = np.array([0.50, 0.30, 0.15, 0.05])      # target
q = np.array([0.30, 0.20, 0.10, 0.40])      # draft: far too fond of the last token
rng = np.random.default_rng(0)
counts, accepted = np.zeros(4), 0
for _ in range(100_000):
    token, ok = accept_or_replace(p, q, int(rng.choice(4, p=q)), rng)
    counts[token] += 1; accepted += ok
print("target  p:", p)
print("measured :", counts / counts.sum())
print("accepted :", accepted / 100_000, "  predicted, sum of min(p, q):", np.minimum(p, q).sum())

# %% [markdown]
# The draft is badly wrong about the last token, and the output still follows the target. A poor draft costs speed and never correctness.
#
# Now with our two trained models. To keep the repeated experiment fast we remember the distributions we have already computed for a context.

# %%
memo = {}
@torch.no_grad()
def next_probs(model, context):
    """Distributions after every prefix of the context that is still needed; only the last one is returned."""
    key = (id(model), context)
    if key not in memo:
        logits, _ = model(torch.tensor([encode(context)]))
        memo[key] = torch.softmax(logits[0, -1].double(), -1).numpy()
    return memo[key]

def speculative_round(context, k, rng):
    """Returns the new characters produced by ONE pass of the target model."""
    proposed, qs = "", []
    for _ in range(k):                                         # cheap: the draft, one token at a time
        q = next_probs(draft, context + proposed)
        qs.append(q); proposed += chars[rng.choice(len(q), p=q)]
    # In a real system the next line is a single forward pass of the target over all k proposals.
    ps = [next_probs(target, context + proposed[:i]) for i in range(k + 1)]
    out = ""
    for i in range(k):
        token, ok = accept_or_replace(ps[i], qs[i], chars.index(proposed[i]), rng)
        out += chars[token]
        if not ok:
            return out
    return out + chars[rng.choice(len(ps[k]), p=ps[k])]        # everything accepted: one bonus token

rng = np.random.default_rng(0)
line = "the "
for _ in range(8):
    piece = speculative_round(line, 4, rng)
    print(f"target pass gave {len(piece)} characters: {piece!r}")
    line += piece
print(line)

# %% [markdown]
# Does the text really follow the target's distribution? Draw many three-character continuations with ordinary sampling and with speculation, and compare the frequencies. Two finite samples never agree perfectly, so we also compare ordinary sampling with a second run of itself. That is the noise floor.

# %%
def ordinary(context, n, rng, model=None):
    out = ""
    for _ in range(n):
        p = next_probs(model or target, context + out)
        out += chars[rng.choice(len(p), p=p)]
    return out

def speculative(context, n, rng, k=3):
    out = ""
    while len(out) < n:
        out += speculative_round(context + out, k, rng)
    return out[:n]

def distance(a, b):
    """Total variation distance between two samples: 0 = same frequencies, 1 = nothing in common."""
    ca, cb = Counter(a), Counter(b)
    return 0.5 * sum(abs(ca[key] / len(a) - cb[key] / len(b)) for key in set(ca) | set(cb))

N, start = 12000, "the engineer "
rng = np.random.default_rng(3)
s_target = [ordinary(start, 3, rng) for _ in range(N)]
s_again = [ordinary(start, 3, rng) for _ in range(N)]
s_spec = [speculative(start, 3, rng) for _ in range(N)]
s_draft = [ordinary(start, 3, rng, draft) for _ in range(N)]
print("most common continuations, target     :", Counter(s_target).most_common(4))
print("most common continuations, speculative:", Counter(s_spec).most_common(4))
print(f"distance target / target again: {distance(s_target, s_again):.3f}   (noise floor)")
print(f"distance target / speculative : {distance(s_target, s_spec):.3f}")
print(f"distance target / draft alone : {distance(s_target, s_draft):.3f}")

# %% [markdown]
# Speculative output is as close to the target as a second run of the target is. The draft on its own is far away: it is a poor model, and that did not matter.
#
# How much is gained? If every proposal is accepted with probability $a$, independently, the expected number of tokens per target pass is $1 + a + a^2 + \dots + a^k = (1 - a^{k+1})/(1 - a)$. Measure both sides.

# %%
rng = np.random.default_rng(4)
contexts = [text[i:i + 24] for i in rng.integers(0, len(text) - 30, 60)]
overlap = np.mean([np.minimum(next_probs(target, c), next_probs(draft, c)).sum() for c in contexts])
print(f"average acceptance probability a = {overlap:.2f}")
print(" k   measured tokens per target pass   formula")
for k in [1, 2, 4, 6]:
    got = np.mean([len(speculative_round(c, k, rng)) for c in contexts for _ in range(4)])
    print(f"{k:2d}   {got:31.2f}   {(1 - overlap ** (k + 1)) / (1 - overlap):7.2f}")

# %% [markdown]
# The formula assumes independence. Real acceptance comes in runs (inside a word the draft is nearly always right, at the start of a word it guesses), so the two columns agree only roughly. Longer drafts bring less and less, and each one costs draft time.
#
# ## 6. Batching policies in a queue
#
# Requests arrive at random moments and want different numbers of tokens. The server has 8 slots. We count time in decode steps and, to keep the model simple, let a request's prompt be processed in the step in which it joins.
#
# - **Static**: when the server is free, take up to 8 waiting requests, and run until the *longest* has finished.
# - **Continuous**: after every step, hand each free slot to the next waiting request.

# %%
def make_requests(n, rate, rng):
    arrivals = np.cumsum(rng.exponential(1 / rate, n))
    lengths = rng.geometric(1 / 40, n).clip(4, 200)           # many short answers, a few long ones
    return arrivals, lengths

def simulate(arrivals, lengths, slots, policy):
    n = len(arrivals)
    waiting, running, finish, start = [], {}, np.zeros(n), np.zeros(n)
    t, nxt, busy, steps = 0, 0, 0, 0
    while nxt < n or waiting or running:
        while nxt < n and arrivals[nxt] <= t:
            waiting.append(nxt); nxt += 1
        may_join = policy == "continuous" or not any(left > 0 for left in running.values())
        if may_join:
            running = {r: left for r, left in running.items() if left > 0}
            while waiting and len(running) < slots:
                r = waiting.pop(0); running[r] = int(lengths[r]); start[r] = t
        t += 1
        if running:
            steps += 1
        for r in running:
            if running[r] > 0:
                running[r] -= 1; busy += 1
                if running[r] == 0:
                    finish[r] = t
        if policy == "continuous":
            running = {r: left for r, left in running.items() if left > 0}
        elif not any(left > 0 for left in running.values()):
            running = {}
    return finish - arrivals, start - arrivals, busy / t, busy / (steps * slots)

rng = np.random.default_rng(5)
arrivals, lengths = make_requests(600, rate=0.1, rng=rng)
print("average length:", lengths.mean().round(1), "  longest:", lengths.max())
for policy in ["static", "continuous"]:
    latency, wait, throughput, used = simulate(arrivals, lengths, 8, policy)
    print(f"{policy:>10}: tokens per step {throughput:.2f}   slots doing useful work {used:.0%}   "
          f"latency p50 {np.percentile(latency, 50):.0f}  p95 {np.percentile(latency, 95):.0f}   mean wait {wait.mean():.0f}")

# %% [markdown]
# The same 600 requests, the same 8 slots. About 4 tokens of work arrive per step, and static batching cannot keep up with that: most of its slots are waiting for the longest answer of their batch, so a queue builds up and the typical request spends nearly all of its life in it. Continuous batching keeps up with slots to spare. `p95` is the 95th percentile: 95 percent of requests were at least this fast. Now vary the load.

# %%
rates = np.array([0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.18])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for policy, color in [("static", "#B3261E"), ("continuous", "#17694A")]:
    runs = [simulate(*make_requests(600, r, np.random.default_rng(6)), 8, policy) for r in rates]
    axes[0].plot(rates, [np.percentile(r[0], 95) for r in runs], "o-", color=color, label=policy)
    axes[1].plot(rates, [r[2] for r in runs], "o-", color=color, label=policy)
axes[0].set_yscale("log"); axes[0].set_ylabel("p95 latency (steps)"); axes[1].set_ylabel("tokens per step")
for ax in axes:
    ax.set_xlabel("requests arriving per step"); ax.legend()
axes[1].axhline(8, color="#999999", ls=":")
plt.tight_layout(); plt.show()

# %% [markdown]
# Static batching stops keeping up at a much lower load, because finished rows sit idle until the longest one is done. Once arrivals outpace the server, the queue, and with it the latency, grows for as long as the overload lasts.
#
# ## 7. Pages of cache memory
#
# When a request starts, nobody knows how long its answer will be. Reserving memory for the longest possible answer wastes most of it. Paged allocation hands out small fixed-size blocks when they are needed, and keeps a table of which block belongs to which request, like the virtual memory of an operating system.

# %%
def how_many_fit(lengths, memory_tokens, max_len=None, page=None):
    """How many requests fit in memory if each gets max_len slots, or as many pages as it uses?"""
    used, fitted = 0, 0
    for n in lengths:
        need = max_len if page is None else math.ceil(n / page) * page
        if used + need > memory_tokens:
            break
        used += need; fitted += 1
    return fitted, sum(lengths[:fitted]) / memory_tokens

rng = np.random.default_rng(7)
request_tokens = rng.integers(20, 500, 400)
for label, kw in [("reserve the maximum (1,024)", dict(max_len=1024)), ("pages of 128", dict(page=128)), ("pages of 16", dict(page=16))]:
    fitted, useful = how_many_fit(request_tokens.tolist(), 32768, **kw)
    print(f"{label:>28}: {fitted:3d} requests at once, {useful:.0%} of the memory holds real tokens")

# %% [markdown]
# With pages, the only waste is the unfilled part of each request's last page.
#
# ## Recap
#
# - Generation has two phases. Prefill reads the prompt in one parallel pass, decode produces one token per pass.
# - The KV cache makes decoding cheap and costs memory that grows with layers, heads, tokens and users.
# - Batches need a padding mask and corrected positions, and continuous batching keeps the slots busy.
# - Speculative decoding saves passes of the large model and keeps its output distribution exactly.
# - Tiles and pages do not change any result. They change how much memory is needed, and where.
#
# ## On your own machine
#
# A real inference server does all of this for you. You start it with a model and a few limits, then measure. The pattern, with invented names:
#
# ```python
# server = InferenceServer("some-model", max_batch=64, cache_memory_fraction=0.85, draft_model="some-small-model")
#
# start = time.perf_counter()
# first = None
# count = 0
# for token in server.stream("Explain what a KV cache is.", max_tokens=200):
#     if first is None:
#         first = time.perf_counter()
#     count += 1
# end = time.perf_counter()
# print("time to first token:", first - start)
# print("tokens per second  :", (count - 1) / (end - first))
# ```
#
# Repeat it with many requests in flight, and report the 50th and 95th percentiles in place of a single run.
#
# Next: the practice notebook, where you write the cache, the accept rule and the scheduler yourself.
