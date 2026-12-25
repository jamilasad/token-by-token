# %% [markdown]
# # Research week 43 · Interpretability II: features and circuits
#
# Last week you located information inside a model. This week you ask what the pieces are: which directions carry meaning, and how layers combine into an algorithm.
#
# **How to use it.** Predict, then run. Every experiment here has a known right answer, because you build the data yourself. That is the point: a method should prove itself where the truth is known before it is trusted where it is not.
#
# **What we build**
#
# 1. Superposition: five features stored in two dimensions
# 2. A sparse autoencoder that recovers hidden features, scored against the truth
# 3. An induction circuit, trained, detected, ablated and traced through its weights
# 4. Steering: changing behavior by adding a direction
#
# Everything runs on a laptop CPU in about a minute.

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_printoptions(precision=2, sci_mode=False, linewidth=140)

# %% [markdown]
# ## 1. Superposition
#
# A **feature** is a property of the input that the model represents: "this is a digit", "this text is French". Suppose a layer has 2 dimensions and there are 5 features worth storing. Linear algebra says only 2 directions can be perpendicular in 2 dimensions. Does the model drop 3 features?
#
# The toy: features $x \in [0,1]^5$ are squeezed into 2 numbers by a matrix $W$ and read back out through its transpose, a bias and a ReLU.
#
# $$h = Wx \qquad \hat{x} = \text{ReLU}(W^\top h + b)$$
#
# Each feature is present with probability `p` and absent (zero) otherwise. Small `p` means **sparse** features. Feature 0 matters most to the loss and feature 4 least (each weight is 0.9 times the previous one).

# %%
def make_features(n_samples, n_features, p, generator):
    present = torch.rand(n_samples, n_features, generator=generator) < p
    return torch.rand(n_samples, n_features, generator=generator) * present

def train_toy(n_features, n_hidden, p, importance=None, steps=1500, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(n_hidden, n_features, generator=g) * 0.3).requires_grad_(True)      # column i = direction of feature i
    b = torch.zeros(n_features, requires_grad=True)
    importance = torch.ones(n_features) if importance is None else importance
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(steps):
        x = make_features(512, n_features, p, g)
        out = F.relu(x @ W.T @ W + b)
        loss = (importance * (x - out) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), b.detach()

importance = 0.9 ** torch.arange(5)
toys = {p: train_toy(5, 2, p, importance) for p in [1.0, 0.5, 0.3, 0.1]}
for p, (W, b) in toys.items():
    lengths = W.norm(dim=0)
    print(f"p = {p:<4}  length of each feature's direction: {lengths.numpy().round(2)}   stored: {(lengths > 0.5).sum().item()} of 5")

# %%
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
colors = ["#2747D4", "#B7791F", "#17694A", "#B3261E", "#6B46C1"]
for ax, (p, (W, b)) in zip(axes, toys.items()):
    for i in range(5):
        ax.plot([0, W[0, i]], [0, W[1, i]], color=colors[i], lw=2.5); ax.plot(W[0, i], W[1, i], "o", color=colors[i], label=f"feature {i}")
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal"); ax.axhline(0, color="#dddddd", lw=0.8); ax.axvline(0, color="#dddddd", lw=0.8)
    ax.set_title(f"present with probability {p}", fontsize=10)
axes[0].legend(fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# When all features are always present, the model keeps the two most important ones at right angles and drops the rest. As features get rarer it stores 3, then 4, then all 5, arranged as a pentagon.
#
# Storing more features than dimensions is called **superposition**. The price is **interference**: directions that are not perpendicular leak into each other. Look at the table $W^\top W$. Row `i`, column `j` says how much of feature `j` leaks into the output for feature `i`.

# %%
W, b = toys[0.1]
print("W^T W =\n", W.T @ W)
print("bias:", b)
x = torch.zeros(1, 5); x[0, 0] = 1.0
print("\nonly feature 0 present, before ReLU:", (x @ W.T @ W + b)[0])
print("only feature 0 present, after ReLU :", F.relu(x @ W.T @ W + b)[0])

# %% [markdown]
# The ReLU is what makes this affordable. Interference that is negative, or small enough for the negative bias to cancel, is cut to zero. Positive interference is a problem only when two neighboring features occur at the same time, and with sparse features that is rare.
#
# ### Why single neurons are confusing
#
# Now a larger toy: 12 features in 5 dimensions. Think of each of the 5 hidden numbers as a **neuron**. Which features does each one respond to?

# %%
W12, b12 = train_toy(12, 5, p=0.05, steps=2000)
print("lengths of the 12 feature directions:", W12.norm(dim=0).numpy().round(2))
for neuron in range(5):
    strong = [f"{i}({W12[neuron, i]:+.2f})" for i in range(12) if abs(W12[neuron, i]) > 0.35]
    print(f"neuron {neuron} responds to features:", " ".join(strong))

# %% [markdown]
# Every neuron responds to several unrelated features. Such neurons are called **polysemantic**. The features are there, all 12, and none of them is a neuron. They are *directions*. So how could we find them if we did not know them?
#
# ## 2. A sparse autoencoder
#
# Pretend we see only the 5-dimensional activations. We suspect that each one is a sum of a few directions from a longer, unknown list. A **sparse autoencoder** learns such a list:
#
# $$f = \text{ReLU}\big(E\,(h - b_d) + b_e\big) \qquad \hat{h} = D f + b_d \qquad \text{loss} = \|h - \hat{h}\|^2 + \lambda \sum_i f_i$$
#
# It has more latents (24) than dimensions (5). The first term asks for a faithful reconstruction. The second charges for every active latent, so that each activation is explained with as few as possible. Columns of $D$ are kept at length 1, or the model would cheat by making $f$ tiny and $D$ huge.

# %%
g = torch.Generator().manual_seed(9)
X = make_features(40_000, 12, 0.05, g)
X = X[X.sum(1) > 0]                                         # drop samples where nothing is present
H = X @ W12.T                                               # all that the autoencoder gets to see
print("activations:", tuple(H.shape), "  features present per sample, on average:", round((X > 0).float().sum(1).mean().item(), 2))

def train_sae(H, n_latents=24, penalty=0.2, steps=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    D = F.normalize(torch.randn(n_latents, H.shape[1], generator=g), dim=1)        # one row per latent direction
    E = D.clone().requires_grad_(True); D.requires_grad_(True)
    b_e, b_d = torch.zeros(n_latents, requires_grad=True), torch.zeros(H.shape[1], requires_grad=True)
    opt = torch.optim.Adam([E, D, b_e, b_d], lr=1e-2)
    for _ in range(steps):
        h = H[torch.randint(0, len(H), (512,), generator=g)]
        f = F.relu((h - b_d) @ E.T + b_e)
        loss = ((h - (f @ D + b_d)) ** 2).sum(1).mean() + penalty * f.sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            D /= D.norm(dim=1, keepdim=True)
    with torch.no_grad():
        f = F.relu((H - b_d) @ E.T + b_e)
        unexplained = (((H - (f @ D + b_d)) ** 2).sum() / ((H - H.mean(0)) ** 2).sum()).item()
    return D.detach(), f, unexplained

# %% [markdown]
# ### Score it against the truth
#
# We know the 12 true directions (the columns of $W$). For each one, find the learned direction that points most nearly the same way, and record the cosine similarity (week 3). Call a feature *recovered* when that is above 0.95. A latent that almost never activates is **dead** and does not count.
#
# With 24 random directions in 5 dimensions something will always point roughly the right way, so we need that baseline too.

# %%
def score(directions, W_true):
    cos = F.normalize(W_true, dim=0).T @ F.normalize(directions, dim=1).T
    best = cos.max(dim=1).values
    return best.mean().item(), int((best > 0.95).sum()), cos

print("method                   mean best cosine  recovered  active per sample  dead  unexplained")
mean, rec, _ = score(torch.randn(24, 5, generator=torch.Generator().manual_seed(1)), W12)
print(f"{'24 random directions':<24} {mean:12.3f} {rec:9d}/12")
mean, rec, _ = score(torch.eye(5).repeat(2, 1) * torch.tensor([1.0] * 5 + [-1.0] * 5)[:, None], W12)
print(f"{'the 5 neurons, + and -':<24} {mean:12.3f} {rec:9d}/12")
saes = {}
for penalty in [0.0, 0.03, 0.2, 1.0]:
    D, f, unexplained = train_sae(H, penalty=penalty)
    alive = (f > 1e-3).float().mean(0) > 1e-3
    mean, rec, _ = score(D[alive], W12)
    saes[penalty] = (D, f, alive)
    print(f"{'SAE, penalty ' + str(penalty):<24} {mean:12.3f} {rec:9d}/12 {(f > 1e-2).float().sum(1).mean():15.2f} {int((~alive).sum()):10d} {unexplained:11.3f}")

# %% [markdown]
# Read the table line by line.
#
# - With no penalty, the reconstruction is almost perfect and the features are **not** found. Good reconstruction is not evidence of good features.
# - At a penalty of 0.2, all 12 true directions are recovered, at the price of a slightly worse reconstruction. The number of active latents per sample comes close to the true number of features.
# - At a penalty of 1.0, fewer latents are active than there are features present, about half of the activations is left unexplained, and recovery suffers too.
#
# In a real model you do not have the true list. You see only the last three columns, and you must judge the features by reading what activates them and by testing what they do.

# %%
D, f, alive = saes[0.2]
_, _, cos = score(D[alive], W12)
order = cos.argmax(1)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2, 1]})
im = axes[0].imshow(cos[:, torch.cat([order, torch.tensor([j for j in range(cos.shape[1]) if j not in order.tolist()], dtype=torch.long)])], cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
axes[0].set_xlabel("learned latent (sorted to match)"); axes[0].set_ylabel("true feature"); axes[0].set_title("cosine similarity: each true feature has its latent"); plt.colorbar(im, ax=axes[0])
i = 3
latent = torch.nonzero(alive)[order[i], 0]
axes[1].scatter(X[:3000, i], f[:3000, latent], s=5, color="#2747D4"); axes[1].set_xlabel(f"true feature {i}"); axes[1].set_ylabel("matching latent")
axes[1].set_title("its activation tracks the feature"); plt.tight_layout(); plt.show()

# %% [markdown]
# In the right panel, look at how the latent's value relates to the true one. The points lie below a line through the origin, and small true values give zero. The penalty charges for activation, so the autoencoder **shrinks** every value a little. That bias is a known weakness, and several later designs replace the penalty to avoid it.
#
# ## 3. An induction circuit
#
# From directions to algorithms. Take a two-layer transformer with attention only, one head per layer, and train it on sequences in which a random block of tokens repeats:
#
# `k c a t b f h | k c a t b f h | k c …`
#
# In the first copy nothing can be predicted. In the second copy everything can, by a simple rule: *find the last time the current token appeared, and predict the token that came after it.* The block length changes from sequence to sequence (7 to 12), so counting back a fixed distance does not work.

# %%
VOCAB, LENGTH = 24, 24

def make_repeats(n, generator, period=None):
    P = torch.full((n,), period) if period else torch.randint(7, 13, (n,), generator=generator)
    block = torch.rand(n, VOCAB, generator=generator).argsort(1)          # no token twice within a block
    return block.gather(1, torch.arange(LENGTH)[None] % P[:, None]), P

class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        for layer in (self.q, self.k, self.v, self.o):
            nn.init.normal_(layer.weight, std=d ** -0.5)
    def forward(self, h):
        n = h.shape[1]
        scores = self.q(h) @ self.k(h).transpose(-2, -1) / math.sqrt(h.shape[-1])
        self.pattern = scores.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), -1e9).softmax(-1)
        return self.o(self.pattern @ self.v(h))

class AttentionOnly(nn.Module):
    def __init__(self, layers=2, d=32):
        super().__init__()
        self.token, self.position = nn.Embedding(VOCAB, d), nn.Embedding(LENGTH, d)
        nn.init.normal_(self.token.weight, std=0.5); nn.init.normal_(self.position.weight, std=0.5)
        self.heads = nn.ModuleList([Head(d) for _ in range(layers)])
        self.readout = nn.Linear(d, VOCAB, bias=False)
    def forward(self, x, remove=()):
        h = self.token(x) + self.position.weight
        for i, head in enumerate(self.heads):
            out = head(h)
            h = h if i in remove else h + out
        return self.readout(h)

def repeat_loss(model, x, P, remove=()):
    """Mean loss on the predictable part: positions whose current token has appeared before."""
    losses = F.cross_entropy(model(x, remove)[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction="none").view(len(x), -1)
    return losses[torch.arange(LENGTH - 1)[None] >= P[:, None]].mean()

# %% [markdown]
# ### Two scores for two kinds of head
#
# - **Previous-token score**: attention from position $t$ to $t-1$, averaged over the first block.
# - **Induction score**: attention from position $t$ in a later copy to any position right *after* an earlier copy of the same token.

# %%
def head_scores(model, x, P):
    model(x)
    t = torch.arange(1, 7)                                   # the shortest block has 7 tokens
    after_copy = (x[:, :, None] == torch.roll(x, 1, dims=1)[:, None, :]).float()        # [n, t, j]: token j-1 equals token t
    after_copy[:, :, 0] = 0
    after_copy = after_copy * torch.tril(torch.ones(LENGTH, LENGTH))
    later = torch.arange(LENGTH)[None] >= P[:, None]
    return [(h.pattern[:, t, t - 1].mean().item(), (h.pattern * after_copy).sum(-1)[later].mean().item()) for h in model.heads]

def train_repeats(layers, steps=400, seed=0):
    torch.manual_seed(seed)
    model, g = AttentionOnly(layers), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    xv, Pv = make_repeats(200, torch.Generator().manual_seed(777))
    history = []
    for step in range(steps + 1):
        if step % 20 == 0:
            with torch.no_grad():
                history.append((step, repeat_loss(model, xv, Pv).item(), head_scores(model, xv, Pv)))
        x, P = make_repeats(64, g)
        loss = repeat_loss(model, x, P)
        opt.zero_grad(); loss.backward(); opt.step()
    return model.requires_grad_(False), history

one_layer, hist1 = train_repeats(1)
model, hist2 = train_repeats(2)
print(f"guessing uniformly: {math.log(VOCAB):.2f}")
print(f"one layer : loss {hist1[-1][1]:.2f}")
print(f"two layers: loss {hist2[-1][1]:.3f}")

# %%
steps = [h[0] for h in hist2]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].plot([h[0] for h in hist1], [h[1] for h in hist1], color="#999999", label="one layer")
axes[0].plot(steps, [h[1] for h in hist2], color="#2747D4", label="two layers"); axes[0].set_ylabel("loss on repeated tokens"); axes[0].legend()
axes[1].plot(steps, [h[2][0][0] for h in hist2], color="#B7791F", label="layer 1: previous-token score")
axes[1].plot(steps, [h[2][1][1] for h in hist2], color="#17694A", label="layer 2: induction score"); axes[1].set_ylabel("score"); axes[1].legend()
for ax in axes: ax.set_xlabel("training step")
plt.tight_layout(); plt.show()

# %% [markdown]
# One layer cannot solve the task. With two layers the loss collapses, and it does so at the time the two scores rise. Here are the patterns on one sequence with block length 8:

# %%
x8, P8 = make_repeats(1, torch.Generator().manual_seed(4), period=8)
names = "abcdefghijklmnopqrstuvwx"
seq = [names[t] for t in x8[0]]
model(x8)
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, head, title in zip(axes, model.heads, ["layer 1", "layer 2"]):
    ax.imshow(head.pattern[0], cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(LENGTH)); ax.set_xticklabels(seq); ax.set_yticks(range(LENGTH)); ax.set_yticklabels(seq)
    ax.set_xlabel("looked at"); ax.set_ylabel("looking"); ax.set_title(title)
plt.tight_layout(); plt.show()
t = 10
print(f"position {t} holds '{seq[t]}'. Layer 2 looks at position {model.heads[1].pattern[0, t].argmax().item()}, which holds '{seq[model.heads[1].pattern[0, t].argmax()]}'")
print(f"predicted next token: '{names[model(x8)[0, t].argmax()]}', actual next token: '{seq[t + 1]}'")

# %% [markdown]
# Layer 1: a line just below the diagonal in the first positions, each token looking at the one before. After position 12 or so the line dissolves. The reason: labels are only needed on the *first* copy, and that copy never extends past position 11, so training never asked for more.
#
# Layer 2: nothing organized in the first copy, then sharp diagonals. Each token looks at the place **right after** its own earlier copy.
#
# ### Ablate each head

# %%
xt, Pt = make_repeats(500, torch.Generator().manual_seed(55))
print("previous-token and induction scores:", [(round(a, 2), round(b, 2)) for a, b in head_scores(model, xt, Pt)])
for label, remove in [("intact", ()), ("without layer 1", (0,)), ("without layer 2", (1,))]:
    print(f"{label:<16} loss on repeated tokens {repeat_loss(model, xt, Pt, remove).item():.2f}")

# %% [markdown]
# Removing either head destroys the ability. The loss goes above that of uniform guessing (3.18), so the crippled model is confidently wrong. The two heads are one **circuit**: neither does anything useful alone.
#
# ### Read the circuit off the weights
#
# A head does two separable things. Its queries and keys decide **where to look**. Its values and output matrix decide **what to copy**. Both can be written as tables with one row and one column per vocabulary token, without running any input.
#
# - *What layer 2 copies*: if it attends to token `a`, which output token gets the largest push?
# - *Where layer 2 looks*: given current token `a`, and a position that layer 1 has labeled with previous token `b`, how high is the attention score?

# %%
with torch.no_grad():
    E = model.token.weight                                                  # (24, 32)
    h1, h2 = model.heads
    copy_table = model.readout(h2.o(h2.v(E)))                               # row a: logits written when attending to a
    label = h1.o(h1.v(E))                                                   # what layer 1 writes when it looks at token b
    match_table = h2.q(E) @ h2.k(label).T                                   # row a: score for a position labeled b
diag = torch.arange(VOCAB)
print("copying : the attended token gets the largest push for", int((copy_table.argmax(1) == diag).sum()), "of 24 tokens")
print("matching: the label equal to the current token scores highest for", int((match_table.argmax(1) == diag).sum()), "of 24 tokens")

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
for ax, M, title, xl, yl in [(axes[0], match_table, "where to look", "label written by layer 1", "current token"), (axes[1], copy_table, "what to copy", "token pushed up", "token attended to")]:
    ax.imshow(M, cmap="RdBu", vmin=-M.abs().max(), vmax=M.abs().max()); ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
plt.tight_layout(); plt.show()

# %% [markdown]
# Both tables are diagonal. That is the algorithm, readable in the weights: layer 1 labels each position with the token before it, layer 2 looks for the label equal to the current token and copies the token it finds there. When a later head's keys are built from an earlier head's output, as here, the two heads are said to **compose**.
#
# ## 4. Steering
#
# If a direction carries a meaning, adding it should change behavior. We train a one-block language model on small sentences such as `lovely the film was warm and bright .` The first word sets the mood, and the adjectives follow it. After a neutral first word both moods are equally likely.

# %%
CUES = {"good": ["lovely", "great"], "bad": ["awful", "dreadful"], "neutral": ["today", "later"]}
NOUNS, GOOD, BAD = ["film", "food", "trip", "day"], ["warm", "bright", "sweet", "calm"], ["cold", "grim", "sour", "harsh"]
WORDS = sum(CUES.values(), []) + ["the"] + NOUNS + ["was"] + GOOD + BAD + ["and", "."]
ID = {w: i for i, w in enumerate(WORDS)}
rng = np.random.default_rng(0)

def sentence(mood=None):
    mood = mood or rng.choice(["good", "bad", "neutral"])
    pool = GOOD if mood == "good" or (mood == "neutral" and rng.random() < 0.5) else BAD
    return [rng.choice(CUES[mood]), "the", rng.choice(NOUNS), "was", rng.choice(pool), "and", rng.choice(pool), "."]

class TinyLM(nn.Module):
    def __init__(self, d=24):
        super().__init__()
        self.token, self.position = nn.Embedding(len(WORDS), d), nn.Embedding(8, d)
        nn.init.normal_(self.token.weight, std=0.3); nn.init.normal_(self.position.weight, std=0.3)
        self.attention = Head(d)
        self.mlp = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, d))
        self.readout = nn.Linear(d, len(WORDS), bias=False)
    def state(self, x):
        h = self.token(x) + self.position.weight[:x.shape[1]]
        h = h + self.attention(h)
        return h + self.mlp(h)
    def forward(self, x, steer=0.0):
        return self.readout(self.state(x) + steer)            # steer: a vector added to the stream at every position

encode = lambda sentences: torch.tensor([[ID[w] for w in s] for s in sentences])
torch.manual_seed(0)
lm = TinyLM()
opt = torch.optim.Adam(lm.parameters(), lr=5e-3)
for step in range(601):
    opt.param_groups[0]["lr"] = 5e-3 * (1 - step / 650)       # let the learning rate fall so that the model settles
    batch = encode([sentence() for _ in range(64)])
    loss = F.cross_entropy(lm(batch[:, :-1]).reshape(-1, len(WORDS)), batch[:, 1:].reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
lm.requires_grad_(False)
print("final loss:", round(loss.item(), 2)); print("a training sentence:", " ".join(sentence()))

# %% [markdown]
# ### Find the direction
#
# The cheapest way to get a feature direction, when you can name the feature, is a **difference of means**: run inputs with the property and inputs without it, and subtract the average states. We use the state at the word "was", where the model is about to choose an adjective.

# %%
good, bad = encode([sentence("good")[:4] for _ in range(200)]), encode([sentence("bad")[:4] for _ in range(200)])
direction = lm.state(good)[:, -1].mean(0) - lm.state(bad)[:, -1].mean(0)
print("length of the direction:", round(direction.norm().item(), 2), "   length of a typical state:", round(lm.state(good)[:, -1].norm(dim=1).mean().item(), 2))

good_ids, bad_ids = [ID[w] for w in GOOD], [ID[w] for w in BAD]
def adjective_mass(prompt, alpha):
    p = lm(encode([prompt]), alpha * direction)[0, -1].softmax(-1)
    return p[good_ids].sum().item(), p[bad_ids].sum().item()

print("\nprompt: today the film was ...")
for alpha in [-1.0, -0.5, 0.0, 0.5, 1.0]:
    a, b_ = adjective_mass(["today", "the", "film", "was"], alpha)
    print(f"  alpha {alpha:+.1f}   pleasant adjective {a:.2f}   unpleasant adjective {b_:.2f}")

# %% [markdown]
# A neutral prompt can be pushed either way with half the difference of means. Can the direction override an explicit cue, and what does it cost? Steer every position of an *unpleasant* sentence, and also measure how much probability stays on grammatical words: after a noun the only right word is "was", and after an adjective it is "and".

# %%
prompt = ["awful", "the", "film", "was", "cold"]
def report(alpha):
    p = lm(encode([prompt]), alpha * direction)[0].softmax(-1)
    pleasant = p[3, good_ids].sum().item()
    grammar = (p[1, [ID[n] for n in NOUNS]].sum() + p[2, ID["was"]] + p[4, ID["and"]]).item() / 3
    return pleasant, grammar

alphas = np.linspace(0, 6, 25)
curve = np.array([report(a) for a in alphas])
fig, ax = plt.subplots(figsize=(6.4, 3.5))
ax.plot(alphas, curve[:, 0], color="#17694A", label="pleasant adjective after “awful the film was”")
ax.plot(alphas, curve[:, 1], color="#B3261E", label="probability on grammatical words elsewhere")
ax.set_xlabel("steering strength alpha"); ax.set_ylabel("probability"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.set_title("Steering works in a window"); plt.show()
for a in [0.0, 1.0, 2.0, 4.0, 6.0]:
    print(f"alpha {a:.0f}   pleasant {report(a)[0]:.2f}   grammatical {report(a)[1]:.2f}")

# %% [markdown]
# There is a useful window. Enough strength flips the mood against an explicit cue. Too much, and the added vector drowns the rest of the state, so the grammar goes. At the far end even the pleasant adjectives disappear: the direction also happens to raise the word "the", which then wins at every position. A difference of means carries more than the property you had in mind. Real models show the same trade-off.
#
# The step from "a direction correlates with a property" to "adding it produces the behavior" is what makes this evidence and not only a picture. It is the same rule as last week: intervene.
#
# ## On your own machine
#
# With a pretrained model, a steering vector is added inside a forward hook on a middle layer. In outline:
#
# ```python
# # model: any causal language model from the transformers library, already loaded
# layer = model.transformer.h[6]                      # GPT-2 naming; other families differ
# def add_vector(module, inputs, output):
#     hidden = output[0] if isinstance(output, tuple) else output
#     hidden = hidden + 4.0 * vector                  # vector: a difference of means at this same layer
#     return (hidden,) + output[1:] if isinstance(output, tuple) else hidden
# handle = layer.register_forward_hook(add_vector)
# # ... generate text ...
# handle.remove()
# ```
#
# Published sparse autoencoders for real models have thousands to millions of latents and are trained on billions of activations. The loss is the one you wrote, or a close relative.
#
# ## Recap
#
# - Sparse features let a model store more directions than it has dimensions, at the price of interference.
# - Neurons are therefore often polysemantic. Directions are the better unit.
# - A sparse autoencoder can recover the directions, if the penalty is right. Reconstruction quality alone does not tell you that it did.
# - Induction is a two-head circuit: label with the previous token, then match and copy.
# - Steering turns a direction into a test of its meaning.
#
# Next: build each piece in the practice notebook.
