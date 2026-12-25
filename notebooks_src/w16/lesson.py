# %% [markdown]
# # Week 16 · Recurrent networks and the road to attention
#
# This notebook follows the lesson in code: a network with a memory, the reason why the memory leaks, and the two repairs that led to the transformer.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. An RNN cell from raw parameters, checked against PyTorch
# 2. A measurement of the gradient as it travels back in time
# 3. An LSTM step by hand, and a memory test: plain RNN against LSTM
# 4. An encoder-decoder without attention, and its bottleneck
# 5. The same model with Bahdanau attention, and the alignment it learns
#
# The models are tiny, so that each training run takes seconds.

# %%
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# ## 1. An RNN from raw parameters
#
# One formula, used again at every step: $h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$.

# %%
d_in, d_h = 4, 3
W_x = torch.randn(d_h, d_in) * 0.5
W_h = torch.randn(d_h, d_h) * 0.5
b = torch.zeros(d_h)

def rnn(inputs, h):
    states = []
    for x in inputs:                              # one vector per time step, in order
        h = torch.tanh(W_x @ x + W_h @ h + b)     # the same weights every time
        states.append(h)
    return torch.stack(states)

inputs = torch.randn(6, d_in)                     # a sequence of 6 vectors
states = rnn(inputs, torch.zeros(d_h))
print("inputs:", tuple(inputs.shape), "  states:", tuple(states.shape))
print(states)

# %% [markdown]
# PyTorch's `nn.RNN` does the same. If we copy our weights into it, the results must match. (It keeps two bias vectors that are added together. We set both to zero.)

# %%
ref = nn.RNN(d_in, d_h, batch_first=True)
with torch.no_grad():
    ref.weight_ih_l0.copy_(W_x)
    ref.weight_hh_l0.copy_(W_h)
    ref.bias_ih_l0.zero_()
    ref.bias_hh_l0.zero_()
out, last = ref(inputs[None])                     # add a batch dimension
print("matches nn.RNN:", torch.allclose(out[0], states, atol=1e-6))
print("parameters:", sum(p.numel() for p in ref.parameters()), " (the same for a sequence of any length)")

# %% [markdown]
# ### How long does the first input matter?
#
# Change only the first vector of a longer sequence, and watch how far apart the two runs stay.

# %%
seq = torch.randn(15, d_in)
changed = seq.clone()
changed[0] = torch.randn(d_in)
gap = (rnn(seq, torch.zeros(d_h)) - rnn(changed, torch.zeros(d_h))).norm(dim=1)
for t in [0, 1, 2, 4, 8, 14]:
    print(f"after step {t + 1:2d}: distance {gap[t].item():.6f}")

# %% [markdown]
# The network forgets its first input within a few steps. Now the same story for the learning signal.
#
# ## 2. The gradient, travelling back in time
#
# We run a sequence of 40 steps, put a loss on the **last** state only, and ask autograd for the gradient with respect to every earlier state. The recurrent matrix is adjusted so that its long-run growth factor is exactly the scale we choose.

# %%
def gradient_by_distance(scale, use_tanh, T=40, n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n, n, generator=g)
    W = W * scale / torch.linalg.eigvals(W).abs().max()        # largest growth factor = scale
    h = torch.zeros(n, requires_grad=True)
    hs = []
    for _ in range(T):
        h = W @ h + 0.3 * torch.randn(n, generator=g)
        if use_tanh:
            h = torch.tanh(h)
        h.retain_grad()                                        # keep the gradient of this state
        hs.append(h)
    (h @ torch.randn(n, generator=g)).backward()
    return [s.grad.norm().item() for s in reversed(hs)]        # index = number of steps back

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, use_tanh in zip(axes, [False, True]):
    for scale, c in [(0.7, "#B3261E"), (1.0, "#17694A"), (1.3, "#B8860B")]:
        ax.plot(gradient_by_distance(scale, use_tanh), color=c, label=f"scale {scale}")
    ax.set_yscale("log"); ax.set_xlabel("steps back in time"); ax.set_title("with tanh" if use_tanh else "without tanh"); ax.legend()
axes[0].set_ylabel("gradient norm")
plt.tight_layout()
plt.show()

# %%
for scale in [0.7, 1.0, 1.3]:
    g_ = gradient_by_distance(scale, False)
    print(f"scale {scale}: 30 steps back the gradient is multiplied by {g_[30] / g_[0]:.1e}   (scale ** 30 = {scale ** 30:.1e})")

# %% [markdown]
# On a logarithmic axis, repeated multiplication gives straight lines. Below 1 the signal vanishes, above 1 it explodes, and only a value very close to 1 keeps it alive. Tanh has slope at most 1, so it can only make the gradient smaller.
#
# **Exploding** gradients have a simple cure. If the gradient is longer than a limit, shorten it to the limit and keep its direction:

# %%
p = nn.Parameter(torch.zeros(3))
p.grad = torch.tensor([30.0, 40.0, 0.0])
before = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0)
print("length before:", before.item(), "  after clipping:", p.grad)

# %% [markdown]
# **Vanishing** gradients cannot be cured this way. Making a tiny number larger does not bring back the information it lost. The architecture must change.
#
# ## 3. The LSTM
#
# One step by hand, with all gates. The square bracket $[x_t, h_{t-1}]$ in the formulas is a concatenation.

# %%
def lstm_step(x, h, c, W, b):
    """W: (4 * d_h, d_in + d_h). One matrix product computes all four parts at once."""
    f, i, g, o = (W @ torch.cat([x, h]) + b).chunk(4)
    f, i, o = torch.sigmoid(f), torch.sigmoid(i), torch.sigmoid(o)      # gates lie between 0 and 1
    c = f * c + i * torch.tanh(g)                                       # keep some, write some
    return o * torch.tanh(c), c

W = torch.randn(4 * d_h, d_in + d_h) * 0.5
bias = torch.zeros(4 * d_h)
h, c = torch.zeros(d_h), torch.zeros(d_h)
for x in inputs:
    h, c = lstm_step(x, h, c, W, bias)
print("hidden state:", h, "\ncell state  :", c)

# %% [markdown]
# Now set the gates by hand through the bias. With all weights at zero, a bias of +10 opens a gate almost completely and −10 closes it.

# %%
W0 = torch.zeros_like(W)
keep = torch.tensor([10.0] * d_h + [-10.0] * d_h + [0.0] * d_h + [10.0] * d_h)      # forget gate open (keep), input gate closed
h, c = torch.zeros(d_h), torch.tensor([0.9, -0.4, 0.1])
for _ in range(100):
    h, c = lstm_step(torch.randn(d_in), h, c, W0, keep)
print("cell state after 100 steps of random input:", c)

# %% [markdown]
# After 100 steps the memory is almost untouched. No plain RNN can do this, because it has to push its whole state through a matrix and a tanh at every step.
#
# ### A memory test
#
# The task: the first symbol of a sequence is one of 4 letters. Then comes a long run of random digits. At the end, the network must name the first letter. The digits carry no information, so the only way to score better than 25% is to remember.
#
# We give the plain RNN and the LSTM the same training. Following common practice, the LSTM's forget gate starts with a positive bias, so that by default it keeps.

# %%
def memory_batch(batch, length):
    first = torch.randint(0, 4, (batch,))
    noise = torch.randint(4, 10, (batch, length - 1))            # symbols 4 to 9 are the distracting digits
    return torch.cat([first[:, None], noise], dim=1), first

class Remember(nn.Module):
    def __init__(self, kind, d=32):
        super().__init__()
        self.emb = nn.Embedding(10, 16)
        self.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM}[kind](16, d, batch_first=True)
        self.out = nn.Linear(d, 4)
        if kind == "LSTM":
            with torch.no_grad():
                self.rnn.bias_ih_l0[d:2 * d] = 2.0               # PyTorch's order: input, forget, cell, output

    def forward(self, ids):
        states, _ = self.rnn(self.emb(ids))
        return self.out(states[:, -1])                           # predict from the last state only

def run_memory(kind, length, steps=200):
    torch.manual_seed(1)
    model = Remember(kind)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(steps):
        x, y = memory_batch(64, length)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    x, y = memory_batch(1000, length)
    return (model(x).argmax(1) == y).float().mean().item()

lengths = [5, 15, 30]
result = {kind: [run_memory(kind, n) for n in lengths] for kind in ["RNN", "LSTM"]}
print("sequence length:", lengths, "  (guessing gives 0.25)")
for kind, acc in result.items():
    print(f"{kind:>5}: ", "  ".join(f"{a:.2f}" for a in acc))

# %% [markdown]
# Both networks manage the short sequences. At the longer distances, the plain RNN is no better than guessing: the gradient that should tell it to store the first letter has vanished on the way back. The LSTM still solves the task, with the same amount of training. It is not immune. Make the sequence much longer, and it will need more training too.
#
# ## 4. From sequence to sequence
#
# Now a task with an input and an output sequence: write the input **in reverse order**. It is a stand-in for translation, small enough to train here, and we know which input position each output should look at. Every symbol occurs at most once in a sequence, like most words in a short sentence.
#
# The encoder is a GRU that reads the input in both directions, as in Bahdanau's paper. The decoder is a GRU cell that writes one symbol per step. With `attend=False` it gets only the encoder's final state. With `attend=True` it also computes a fresh context vector at each step.

# %%
K, START = 16, 16                                   # 16 symbols, plus a start marker for the decoder

def random_sequences(batch, n):
    return torch.rand(batch, K).argsort(dim=1)[:, :n]           # n different symbols in random order

class AdditiveAttention(nn.Module):
    def __init__(self, d_s, d_enc, d_a=32):
        super().__init__()
        self.W = nn.Linear(d_s, d_a, bias=False)
        self.U = nn.Linear(d_enc, d_a)
        self.v = nn.Linear(d_a, 1, bias=False)

    def forward(self, s, H):                        # s: (batch, d_s)   H: (batch, n, d_enc)
        scores = self.v(torch.tanh(self.W(s)[:, None] + self.U(H))).squeeze(-1)      # (batch, n)
        a = torch.softmax(scores, dim=-1)           # each row sums to 1
        return (a[:, None] @ H).squeeze(1), a       # context (batch, d_enc), weights (batch, n)

class Seq2Seq(nn.Module):
    def __init__(self, attend, d=48, e=16):
        super().__init__()
        self.attend = attend
        self.emb = nn.Embedding(K + 1, e)
        self.enc = nn.GRU(e, d // 2, batch_first=True, bidirectional=True)
        self.dec = nn.GRUCell(e + (d if attend else 0), d)
        self.attn = AdditiveAttention(d, d) if attend else None
        self.out = nn.Linear(d + (d if attend else 0), K)

    def forward(self, x, y=None):
        """With y given: teacher forcing. Without y: the model reads its own output."""
        H, last = self.enc(self.emb(x))             # H: (batch, n, d)   one state per input position
        s = torch.cat([last[0], last[1]], dim=1)    # the summary: final states of both directions
        prev = torch.full((len(x),), START)
        logits, weights = [], []
        for t in range(x.shape[1]):
            inp = self.emb(prev)
            if self.attend:
                context, a = self.attn(s, H)        # look back, using the current decoder state
                weights.append(a)
                s = self.dec(torch.cat([inp, context], dim=1), s)
                step = self.out(torch.cat([s, context], dim=1))
            else:
                s = self.dec(inp, s)
                step = self.out(s)
            logits.append(step)
            prev = y[:, t] if y is not None else step.argmax(1)
        return torch.stack(logits, 1), torch.stack(weights, 1) if weights else None

x = random_sequences(2, 7)
for attend in [False, True]:
    logits, a = Seq2Seq(attend)(x, x.flip(1))
    print(f"attention {attend!s:5}: logits {tuple(logits.shape)}   weights {None if a is None else tuple(a.shape)}")

# %% [markdown]
# Weights of shape (batch, output steps, input positions): one row for every symbol that is written.
#
# ### Train both on sequences of length 4 to 10

# %%
def train_reversal(attend, steps=600):
    torch.manual_seed(0)
    model = Seq2Seq(attend)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)      # week 11: large steps first, then smaller
    losses = []
    for _ in range(steps):
        n = int(torch.randint(4, 11, (1,)))
        x = random_sequences(64, n)
        y = x.flip(1)
        logits, _ = model(x, y)
        loss = F.cross_entropy(logits.reshape(-1, K), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    return model, losses

plain, loss_plain = train_reversal(False)
attentive, loss_att = train_reversal(True)

fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(loss_plain, color="#B3261E", lw=1, label="one fixed vector")
ax.plot(loss_att, color="#17694A", lw=1, label="with attention")
ax.axhline(math.log(K), color="#999999", ls=":", label="guessing"); ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.set_title("Reversing a sequence"); ax.legend()
plt.show()

# %% [markdown]
# The curves are jagged because the length changes from batch to batch, and longer sequences are harder.
#
# ### The bottleneck, measured
#
# Accuracy per symbol at different input lengths. Here the models read their own output, as they would in use. Length 14 did not occur in training.

# %%
@torch.no_grad()
def accuracy(model, n):
    x = random_sequences(400, n)
    logits, _ = model(x)
    return (logits.argmax(-1) == x.flip(1)).float().mean().item()

ns = [4, 6, 8, 10, 14]
torch.manual_seed(5)
acc = {"one fixed vector": [accuracy(plain, n) for n in ns], "with attention": [accuracy(attentive, n) for n in ns]}
print("input length      ", "  ".join(f"{n:4d}" for n in ns))
for name, row in acc.items():
    print(f"{name:<18}", "  ".join(f"{a:.2f}" for a in row))

# %% [markdown]
# Without attention, accuracy falls quickly as the input gets longer, even at lengths that were in the training data: more symbols have to fit into the same vector. With attention, it stays close to perfect up to length 10. At length 14, which neither model has seen, both make mistakes, and attention keeps a large lead. A bigger vector and more training would help the plain model at these lengths, and the same problem would return at longer ones.
#
# ### What did attention learn?

# %%
torch.manual_seed(3)
x = random_sequences(1, 8)
with torch.no_grad():
    logits, a = attentive(x)
torch.manual_seed(0)
_, a0 = Seq2Seq(True)(x)
written = logits.argmax(-1)[0].tolist()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
for ax, w, title in [(axes[0], a0[0].detach(), "before training"), (axes[1], a[0], "after training")]:
    ax.imshow(w, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(8)); ax.set_xticklabels(x[0].tolist()); ax.set_yticks(range(8))
    ax.set_xlabel("input symbol"); ax.set_ylabel("output step"); ax.set_title(title)
axes[1].set_yticklabels(written); axes[1].set_ylabel("symbol written")
plt.tight_layout()
plt.show()
print("input  :", x[0].tolist())
print("output :", written)

# %% [markdown]
# Compare the bright cells with the diagonal that runs from the top right to the bottom left. To write the first output symbol the model looks at the end of the input, and then it walks backwards. No one told it to. The alignment was learned because it lowers the loss.
#
# Do not expect every row to be perfectly sharp. The encoder states already contain some information about their neighbors, so the model can also read a symbol from the position next to it.
#
# ## 5. The cost of going step by step
#
# One last observation prepares next week. To get the last state of an RNN you must compute all the states before it, one after another. A matrix product of similar size has no such order.

# %%
import time
n, d = 512, 256
X = torch.randn(n, d)
Wa, Wb = torch.randn(d, d) * 0.01, torch.randn(d, d) * 0.01

def one_after_another():
    h = torch.zeros(d)
    for x_t in X:
        h = torch.tanh(Wa @ x_t + Wb @ h)
    return h

def timed(f, repeat=5):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return best * 1000

print(f"{n} recurrent steps, one after another: {timed(one_after_another):6.2f} ms")
print(f"all {n} x {n} pairs in one product     : {timed(lambda: torch.softmax(X @ X.T / 16, dim=-1) @ X):6.2f} ms")

# %% [markdown]
# Your times will differ from those stored here. The second line does more multiplications than you might expect, since it relates every position to every other, and it still tends to be faster because the work can be done side by side. On a graphics processor the gap is much larger.
#
# That second line is, up to a few learned matrices, self-attention: the subject of week 17.
#
# ## Recap
#
# - An RNN reuses the same weights at every step and carries a hidden state.
# - Gradients through time are repeated products. They vanish or explode.
# - Gates let an LSTM copy its memory forward, so it can learn long dependencies.
# - A fixed summary vector is a bottleneck. Attention gives each output step its own view of all input states.
# - The weights form an alignment that is learned without labels.
#
# Next: open the practice notebook and write each of these pieces yourself.
