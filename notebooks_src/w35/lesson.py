# %% [markdown]
# # Week 35 · Long context and alternative architectures
#
# This notebook measures the quadratic cost of attention, builds two cheaper forms of it, and then two small models that are not transformers of the usual kind.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. Timings depend on your machine, so look at how they *grow*.
#
# **What we build**
#
# 1. A sliding-window mask, compared with full attention
# 2. Time against length, with a fitted exponent
# 3. How far information travels when windowed layers are stacked
# 4. Linear attention, in which the order of the multiplications changes
# 5. A running state with a fixed decay, against one with an input-dependent gate
# 6. A toy masked diffusion model that fills in a sentence over several steps

# %%
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. A sliding window
#
# In causal attention, token $i$ may look at tokens $0$ to $i$. In **sliding-window** attention with window $w$, it may look only at itself and the $w - 1$ tokens before it. As a mask, that is a band along the diagonal.

# %%
def causal_mask(n):
    return torch.ones(n, n, dtype=torch.bool).tril()

def window_mask(n, w):
    return causal_mask(n) & ~causal_mask(n).tril(-w)        # cut away everything w or more steps back

print(window_mask(8, 3).int())
for n in [8, 1000, 100_000]:
    w = 3 if n == 8 else 256
    print(f"n = {n:7,d}  window {w:3d}   pairs scored: full {n * (n + 1) // 2:14,d}   window {n * w - w * (w - 1) // 2:12,d}")

# %% [markdown]
# With 100,000 tokens, full causal attention scores 5 billion pairs in every head of every layer, and the window about 26 million.
#
# Do the outputs differ? For the first $w$ tokens they cannot, because the window has not cut anything yet.

# %%
def attention(q, k, v, mask):
    scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
    return torch.softmax(scores.masked_fill(~mask, -math.inf), -1) @ v

n, d, w = 64, 32, 16
q, k, v = torch.randn(3, n, d).unbind(0)
full, local = attention(q, k, v, causal_mask(n)), attention(q, k, v, window_mask(n, w))
change = (full - local).norm(dim=1) / full.norm(dim=1)
print("largest relative change in the first", w, "tokens:", change[:w].max().item())
print("average relative change after that      :", round(change[w:].mean().item(), 3))

# %% [markdown]
# A mask alone saves no time: we still computed every score and then hid most of them. To save work, never compute them. For each token, gather only its own $w$ keys and values.

# %%
def window_attention(q, k, v, w):
    """Same result as the masked version, with n x w scores in place of n x n."""
    n, d = q.shape
    pad = torch.zeros(w - 1, d)
    K = torch.cat([pad, k]).unfold(0, w, 1)                 # (n, d, w): the last w keys for every token
    V = torch.cat([pad, v]).unfold(0, w, 1)
    scores = torch.einsum("nd,ndw->nw", q, K) / math.sqrt(d)
    age = torch.arange(w - 1, -1, -1)                       # how far back each column looks
    scores = scores.masked_fill(age[None] > torch.arange(n)[:, None], -math.inf)
    return torch.einsum("nw,ndw->nd", torch.softmax(scores, -1), V)

print("same as the masked version:", torch.allclose(window_attention(q, k, v, w), local, atol=1e-5))

# %% [markdown]
# ## 2. Measure how the time grows
#
# If time grows like $n^p$, then $\log(\text{time}) = p \log n + \text{constant}$: a straight line on a plot with two logarithmic axes, with slope $p$. We time both versions and fit the slope.

# %%
def best_time(f, repeats=5):
    """The fastest of several runs is the one least disturbed by other programs."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter(); f(); times.append(time.perf_counter() - t0)
    return min(times)

lengths = [512, 1024, 2048, 4096]
t_full, t_window = [], []
for n in lengths:
    q, k, v = torch.randn(3, n, 32).unbind(0)
    mask = causal_mask(n)
    t_full.append(best_time(lambda: attention(q, k, v, mask)))
    t_window.append(best_time(lambda: window_attention(q, k, v, 64)))

slope = lambda t: np.polyfit(np.log(lengths), np.log(t), 1)[0]
print("full attention  :", (np.array(t_full) * 1000).round(1), "ms   fitted exponent", round(slope(t_full), 2))
print("sliding window  :", (np.array(t_window) * 1000).round(1), "ms   fitted exponent", round(slope(t_window), 2))

fig, ax = plt.subplots(figsize=(5.8, 3.8))
ax.loglog(lengths, t_full, "o-", color="#B3261E", label=f"full, slope {slope(t_full):.2f}")
ax.loglog(lengths, t_window, "o-", color="#17694A", label=f"window 64, slope {slope(t_window):.2f}")
ax.set_xlabel("tokens"); ax.set_ylabel("seconds"); ax.legend(); ax.set_title("Quadratic and linear growth")
plt.show()

# %% [markdown]
# Theory says 2 and 1. Measured exponents wobble around those values, because memory effects and fixed overheads do not follow the formula. The gap between the two lines widens as the text gets longer, and that is the point.
#
# ## 3. Stacking windows
#
# Does a window of 4 mean that token 60 can never know about token 0? In one layer, yes. But token 3 has already heard from token 0 in layer 1, and token 6 hears from token 3 in layer 2. We can trace who can influence whom by multiplying masks.

# %%
def reach(mask, layers):
    """influence[i, j] is True if token j can affect token i after this many layers."""
    influence = torch.eye(len(mask), dtype=torch.bool)
    for _ in range(layers):
        influence = (mask.float() @ influence.float()) > 0
    return influence

n, w = 64, 4
for layers in [1, 2, 8, 21]:
    back = reach(window_mask(n, w), layers)[-1].nonzero().min().item()
    print(f"{layers:2d} layers: token {n - 1} can hear back to token {back:2d}   (formula: {max(0, n - 1 - layers * (w - 1))})")

with_global = window_mask(n, w); with_global[:, 0] = True; with_global[0, :] = False; with_global[0, 0] = True
print("with token 0 visible to all, one layer is enough to hear from it:", bool(reach(with_global, 1)[-1, 0]))

# %% [markdown]
# Reach grows by $w - 1$ tokens per layer. Reach is not the same as clear hearing: the message is averaged with others at every hop.
#
# ## 4. Linear attention
#
# Softmax forces us to compute every score, because the normalization needs them all. Replace $\exp(q \cdot k)$ by a product $\phi(q) \cdot \phi(k)$ with positive features $\phi$. Then
#
# $$z_i = \frac{\sum_{j \le i} \left(\phi(q_i) \cdot \phi(k_j)\right) v_j}{\sum_{j \le i} \phi(q_i) \cdot \phi(k_j)} = \frac{\phi(q_i) \left(\sum_{j \le i} \phi(k_j)^\top v_j\right)}{\phi(q_i) \cdot \sum_{j \le i} \phi(k_j)}$$
#
# The sums in brackets do not depend on the query. They can be carried along as a running total, one addition per token.

# %%
phi = lambda x: F.elu(x) + 1                                # one common choice of positive features

def linear_attention_slow(q, k, v):
    scores = (phi(q) @ phi(k).T).tril()                     # n x n: the definition
    return scores @ v / scores.sum(1, keepdim=True)

def linear_attention_fast(q, k, v):
    A, b, out = torch.zeros(k.shape[1], v.shape[1]), torch.zeros(k.shape[1]), []
    for qi, ki, vi in zip(phi(q), phi(k), v):               # one pass, constant memory
        A, b = A + torch.outer(ki, vi), b + ki
        out.append(qi @ A / (qi @ b))
    return torch.stack(out)

q, k, v = torch.randn(3, 200, 32).unbind(0)
slow, fast = linear_attention_slow(q, k, v), linear_attention_fast(q, k, v)
print("same result:", torch.allclose(slow, fast, atol=1e-4))
print("size of the running state:", 32 * 32 + 32, "numbers, however long the text")
soft = torch.softmax((q @ k.T).masked_fill(~causal_mask(200), -math.inf) / math.sqrt(32), -1)
lin = (phi(q) @ phi(k).T).tril(); lin = lin / lin.sum(1, keepdim=True)
print(f"largest weight in the last row: softmax {soft[-1].max():.3f}, linear {lin[-1].max():.3f}, uniform {1 / 200:.3f}")

# %% [markdown]
# The last line shows the catch. These features spread attention almost evenly, whereas softmax can pick out a few tokens. A cheaper formula that cannot focus is not a free replacement. Notice something else: written this way, attention has turned into a recurrent network with a matrix as its state.
#
# ## 5. A running state that decides what to keep
#
# State-space models keep a state $h$ of fixed size and update it once per token. In the simplest form each number in the state decays at a fixed rate $a$: $h_t = a\,h_{t-1} + (1 - a)\,u_t$. In a **selective** model the decay is computed from the current token, so the model can choose to hold on or to overwrite.
#
# The task: a long sequence of symbols (0 to 3), of which exactly one is marked. At the end, name the marked symbol. Everything after the mark is distraction, and every input carries a little random noise, as real signals do.

# %%
def marked_batch(size, length, position=None):
    symbols = torch.randint(0, 4, (size, length))
    where = torch.randint(0, length, (size,)) if position is None else torch.full((size,), position)
    x = torch.cat([F.one_hot(symbols, 4).float(), torch.zeros(size, length, 1)], -1)
    x[torch.arange(size), where, 4] = 1.0                   # the fifth input number is the mark
    x = x + 0.2 * torch.randn_like(x)
    return x, symbols[torch.arange(size), where]

class RunningState(nn.Module):
    def __init__(self, selective, d=8, decay=0.9):
        super().__init__()
        self.selective, self.decay = selective, decay
        self.inp = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, d))    # what to write
        self.gate = nn.Linear(5, d)                                                # how much to keep
        nn.init.constant_(self.gate.bias, math.log(decay / (1 - decay)))           # start at the same decay
        self.out = nn.Linear(d, 4)

    def forward(self, x, trace=False):
        u, h, kept = self.inp(x), torch.zeros(len(x), self.gate.out_features), []
        a = torch.sigmoid(self.gate(x)) if self.selective else torch.full_like(u, self.decay)
        for t in range(x.shape[1]):
            h = a[:, t] * h + (1 - a[:, t]) * u[:, t]
            kept.append(h)
        return (self.out(h), a, torch.stack(kept, 1)) if trace else self.out(h)

def train_memory(selective, steps=400, length=60):
    torch.manual_seed(1)
    model = RunningState(selective)
    opt = torch.optim.Adam(model.parameters(), lr=2e-2)
    for _ in range(steps):
        x, y = marked_batch(64, length)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

fixed, selective = train_memory(False), train_memory(True)

@torch.no_grad()
def accuracy(model, length, gap):
    x, y = marked_batch(500, length, position=length - 1 - gap)
    return (model(x).argmax(-1) == y).float().mean().item()

print("tokens between the mark and the end:   5     20     50    120 (longer than any training text)")
for name, m in [("fixed decay 0.9", fixed), ("input-dependent gate", selective)]:
    print(f"{name:>22}           " + "  ".join(f"{accuracy(m, L, g):5.2f}" for L, g in [(60, 5), (60, 20), (60, 50), (130, 120)]))

# %%
torch.manual_seed(5)
x, y = marked_batch(1, 60, position=15)
fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.4), sharex=True)
with torch.no_grad():
    for m, color, name in [(fixed, "#B3261E", "fixed decay"), (selective, "#17694A", "input-dependent gate")]:
        logits, a, states = m(x, trace=True)
        axes[0].plot(a[0].mean(-1), color=color, label=name)
        right = torch.softmax(m.out(states[0]), -1)[:, y[0]]          # what would the model answer if the text ended here?
        axes[1].plot(right, color=color)
for ax in axes:
    ax.axvline(15, color="#999999", ls="--")
axes[0].set_ylabel("average keep factor"); axes[0].legend(fontsize=8); axes[0].set_ylim(0, 1.05)
axes[1].set_ylabel("probability of the\nmarked symbol"); axes[1].set_xlabel("token (dashed line: the marked one)"); axes[1].set_ylim(0, 1.05)
plt.tight_layout(); plt.show()

# %% [markdown]
# The gate stays near 1 on ordinary tokens (keep everything) and drops at the marked token (write now). With a fixed decay the trace of the symbol shrinks by a factor of 0.9 at every step, and after 50 steps only $0.9^{50} \approx 0.005$ of it is left, far below the noise. The gate is not perfect either: a keep factor of, say, 0.998 is not 1, so over long enough gaps its memory fades too. You met the same idea in week 16: this is what the gates of an LSTM are for. Modern state-space models add a mathematical form that can be computed in parallel over the whole sequence during training.
#
# ## 6. Filling in a sentence over several steps
#
# A language model can also start with every position hidden and uncover them in any order. That is the idea of a masked **diffusion** language model. We train a tiny bidirectional transformer to restore hidden words. The sentences come from three topics, and every sentence stays within one topic.

# %%
topics = [
    [["sailor", "captain", "diver"], ["steers", "anchors", "paints"], ["boat", "ship", "raft"], ["harbor", "island", "reef"]],
    [["farmer", "shepherd", "miller"], ["feeds", "washes", "leads"], ["horse", "goat", "cow"], ["barn", "field", "mill"]],
    [["singer", "pianist", "drummer"], ["tunes", "records", "plays"], ["song", "waltz", "march"], ["stage", "studio", "hall"]],
]
frame = ["the", 0, 1, "the", 2, "near", "the", 3]          # numbers are slots to fill
vocab = ["[MASK]", "the", "near"] + [w for t in topics for slot in t for w in slot]
index = {w: i for i, w in enumerate(vocab)}

def make_sentences(n):
    rows = []
    for _ in range(n):
        t = topics[np.random.randint(3)]
        rows.append([index[p] if isinstance(p, str) else index[t[p][np.random.randint(3)]] for p in frame])
    return torch.tensor(rows)

class Restorer(nn.Module):
    """A small transformer WITHOUT a causal mask: every position sees every other."""
    def __init__(self, d=48):
        super().__init__()
        self.tok, self.pos = nn.Embedding(len(vocab), d), nn.Embedding(len(frame), d)
        layer = nn.TransformerEncoderLayer(d, 4, 96, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d, len(vocab))
    def forward(self, x):
        return self.head(self.body(self.tok(x) + self.pos(torch.arange(x.shape[1]))))

torch.manual_seed(0)
restorer = Restorer()
opt = torch.optim.Adam(restorer.parameters(), lr=2e-3)
for step in range(501):
    clean = make_sentences(64)
    share = torch.rand(64, 1)                               # hide a different share of every sentence
    hidden = torch.rand(clean.shape) < share
    logits = restorer(clean.masked_fill(hidden, 0))
    loss = F.cross_entropy(logits[hidden], clean[hidden])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}   loss on hidden words {loss.item():.3f}")

# %% [markdown]
# To generate, start from eight masks. In each round, sample a word for every hidden position, keep the most confident ones, and hide the rest again.

# %%
@torch.no_grad()
def fill_in(n, rounds, show=False):
    x = torch.zeros(n, len(frame), dtype=torch.long)
    for r in range(rounds):
        p = torch.softmax(restorer(x), -1); p[..., 0] = 0    # never answer "[MASK]"
        guess = torch.multinomial(p.flatten(0, 1) / p.flatten(0, 1).sum(-1, keepdim=True), 1).view(n, -1)
        sure = p.gather(-1, guess[..., None])[..., 0]
        sure = sure.masked_fill(x != 0, math.inf)            # positions that are already filled stay
        keep = math.ceil(len(frame) * (r + 1) / rounds)      # how many should be visible after this round
        chosen = sure.topk(keep, dim=1).indices
        new = torch.zeros_like(x)
        new.scatter_(1, chosen, torch.where(x != 0, x, guess).gather(1, chosen))
        x = new
        if show:
            print(f"round {r + 1}: " + " ".join("____" if t == 0 else vocab[t] for t in x[0].tolist()))
    return x

torch.manual_seed(3)
fill_in(1, 8, show=True)

def one_topic(row):
    words = [vocab[i] for i in row.tolist()]
    return any(all(words[pos] in t[slot] for pos, slot in enumerate(frame) if not isinstance(slot, str)) for t in topics)

for rounds in [1, 2, 4, 8]:
    out = fill_in(500, rounds)
    print(f"{rounds} rounds: {np.mean([one_topic(r) for r in out]):.0%} of the sentences stay on one topic")

# %% [markdown]
# With a single round, every position is chosen without knowing what the others will be, and the topics get mixed. Chance alone would keep four slots on one topic $1/27$ of the time, about 4 percent. Two rounds do not help here, because the first one is spent on the words that are the same in every sentence (they are the ones the model is sure of). With more rounds, topic words that are already visible guide the rest. That is the central trade-off of these models: fewer rounds are faster, more rounds are more consistent. An autoregressive model takes one round per token.
#
# ## Recap
#
# - Full attention scores every pair, so its time and work grow with the square of the length. You measured it.
# - A sliding window makes the growth linear and gives up direct access to distant tokens. Stacked layers and a few global tokens win some of it back.
# - Linear attention reorders the multiplication and carries a running sum. It loses the sharp focus of softmax.
# - A running state of fixed size can bridge a very long gap if a gate decides, token by token, what to keep.
# - Masked diffusion fills in all positions together over several rounds.
#
# ## On your own machine
#
# With a real long-context model, the experiment worth running is a retrieval test on *your* kind of documents. The pattern, with invented names:
#
# ```python
# fact = "The access code for the archive is 7341."
# for length in [2_000, 20_000, 100_000]:
#     for depth in [0.0, 0.25, 0.5, 0.75, 1.0]:
#         document = insert_sentence(load_filler_text(length), fact, at=depth)
#         answer = client.generate(document + "\n\nWhat is the access code for the archive?")
#         record(length, depth, correct="7341" in answer)
# ```
#
# Plot the share of correct answers against length and depth. Then make it harder: ask questions that need two distant sentences at once, since finding a single odd sentence is the easiest case.
#
# Next: the practice notebook.
