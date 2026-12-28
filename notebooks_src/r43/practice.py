# %% [markdown]
# # Research week 43 · Practice: features and circuits
#
# Seven exercises: pack features into too few dimensions, pull them apart again, detect and dissect an induction circuit, and steer a small language model.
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

torch.set_num_threads(1)

def make_features(n, k, p, g):
    """n samples of k features, each present with probability p and then uniform in [0, 1]"""
    return torch.rand(n, k, generator=g) * (torch.rand(n, k, generator=g) < p)

# %% [markdown]
# ## Exercise 1 · Squeeze and read back
#
# Write the forward pass of the superposition toy. `x` has shape `(batch, n)`, `W` has shape `(m, n)` with one **column** per feature, and `b` has shape `(n,)`. Return `(h, x_hat)`:
#
# $$h = Wx \qquad \hat{x} = \text{ReLU}(W^\top h + b)$$
#
# <details><summary>Hint</summary>
#
# The samples are rows, so $Wx$ for every row is `x @ W.T`, with shape `(batch, m)`.
#
# </details>

# %%
def toy_forward(x, W, b):
    ### BEGIN SOLUTION
    h = x @ W.T
    return h, F.relu(h @ W + b)
    ### END SOLUTION

# %%
W_test = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
h, out = toy_forward(torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]]), W_test, torch.zeros(3))
assert h.shape == (2, 2) and out.shape == (2, 3), "h is (batch, m) and the output is (batch, n)"
assert torch.allclose(out, torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]])), "feature 3 points against feature 1, so ReLU should cut the output of feature 3 to zero"

def train_toy(n, m, p, steps=1200, seed=0):
    g = torch.Generator().manual_seed(seed)
    W, b = (torch.randn(m, n, generator=g) * 0.3).requires_grad_(True), torch.zeros(n, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(steps):
        x = make_features(512, n, p, g)
        loss = ((x - toy_forward(x, W, b)[1]) ** 2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), b.detach()

W, b = train_toy(n=12, m=5, p=0.05)
print("lengths of 12 directions in 5 dimensions:", W.norm(dim=0).numpy().round(2))
assert (W.norm(dim=0) > 0.5).sum() == 12, "with sparse features all 12 should be stored"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · The price of packing
#
# Put `n` unit vectors evenly around a circle, at angles $2\pi i/n$. Write:
#
# - `polygon(n)`: the matrix of shape `(2, n)` with those vectors as columns,
# - `worst_interference(W)`: the largest dot product between two **different** columns of `W`.
#
# Predict before you run: what is the worst interference for 3, 4, 5 and 8 vectors?
#
# <details><summary>Hint</summary>
#
# `W.T @ W` holds all dot products. Fill its diagonal with a very negative number before you take the maximum.
#
# </details>

# %%
def polygon(n):
    ### BEGIN SOLUTION
    angle = 2 * math.pi * torch.arange(n) / n
    return torch.stack([torch.cos(angle), torch.sin(angle)])
    ### END SOLUTION

def worst_interference(W):
    ### BEGIN SOLUTION
    G = W.T @ W
    G = G.masked_fill(torch.eye(len(G), dtype=torch.bool), -float("inf"))
    return G.max().item()
    ### END SOLUTION

# %%
assert polygon(5).shape == (2, 5) and torch.allclose(polygon(5).norm(dim=0), torch.ones(5)), "five unit columns"
for n in [3, 4, 5, 8]:
    print(f"{n} directions in 2 dimensions: worst interference {worst_interference(polygon(n)):+.2f}")
    assert abs(worst_interference(polygon(n)) - math.cos(2 * math.pi / n)) < 1e-5, "neighbors are 360/n degrees apart"
assert worst_interference(polygon(4)) < 1e-5, "with four directions the ReLU can remove all interference: neighbors are perpendicular, opposites are negative"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The loss of a sparse autoencoder
#
# Write `sae_loss(h, E, D, b_e, b_d, penalty)` returning `(loss, f)`.
#
# - `h`: activations `(batch, m)`. `E` and `D`: `(latents, m)`, one row per latent.
# - Codes: $f = \text{ReLU}((h - b_d)E^\top + b_e)$, shape `(batch, latents)`.
# - Reconstruction: $\hat{h} = fD + b_d$.
# - Loss: mean over the batch of the summed squared error, plus `penalty` times the mean over the batch of the summed codes.

# %%
def sae_loss(h, E, D, b_e, b_d, penalty):
    ### BEGIN SOLUTION
    f = F.relu((h - b_d) @ E.T + b_e)
    h_hat = f @ D + b_d
    return ((h - h_hat) ** 2).sum(1).mean() + penalty * f.sum(1).mean(), f
    ### END SOLUTION

# %%
I = torch.eye(2)
loss, f = sae_loss(torch.tensor([[1.0, 0.0], [0.0, 2.0]]), I, I, torch.zeros(2), torch.zeros(2), 0.1)
assert f.shape == (2, 2), "one code per latent and sample"
assert abs(loss.item() - 0.15) < 1e-6, f"perfect reconstruction here, so the loss is 0.1 * (1 + 2) / 2 = 0.15, got {loss.item():.3f}"
loss, _ = sae_loss(torch.tensor([[-1.0, 0.0]]), I, I, torch.zeros(2), torch.zeros(2), 0.1)
assert abs(loss.item() - 1.0) < 1e-6, "a negative input cannot pass the ReLU here, so the squared error is 1"

def train_sae(H, penalty, n_latents=24, steps=1500, seed=0):
    g = torch.Generator().manual_seed(seed)
    D = F.normalize(torch.randn(n_latents, H.shape[1], generator=g), dim=1)
    E = D.clone().requires_grad_(True); D.requires_grad_(True)
    b_e, b_d = torch.zeros(n_latents, requires_grad=True), torch.zeros(H.shape[1], requires_grad=True)
    opt = torch.optim.Adam([E, D, b_e, b_d], lr=1e-2)
    for _ in range(steps):
        loss, _ = sae_loss(H[torch.randint(0, len(H), (512,), generator=g)], E, D, b_e, b_d, penalty)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            D /= D.norm(dim=1, keepdim=True)
    with torch.no_grad():
        return D.detach(), sae_loss(H, E, D, b_e, b_d, penalty)[1]

X = make_features(30_000, 12, 0.05, torch.Generator().manual_seed(9))
X = X[X.sum(1) > 0]
H = toy_forward(X, W, b)[0]
print("✓ Exercise 3   training data for the next exercise:", tuple(H.shape))

# %% [markdown]
# ## Exercise 4 · Did it find the truth?
#
# Write `recovered(D, f, W, threshold=0.95)`: the number of true features (columns of `W`) for which some **living** latent has a cosine similarity of at least `threshold`.
#
# A latent is alive if its code exceeds 0.001 on more than 0.1% of the samples in `f`.
#
# <details><summary>Hint</summary>
#
# Normalize the columns of `W` and the rows of `D`. The product of the two is a table of cosines, features by latents. Drop the dead latents, take the maximum over latents, and count.
#
# </details>

# %%
def recovered(D, f, W, threshold=0.95):
    ### BEGIN SOLUTION
    alive = (f > 1e-3).float().mean(0) > 1e-3
    cos = F.normalize(W, dim=0).T @ F.normalize(D[alive], dim=1).T
    return int((cos.max(dim=1).values >= threshold).sum())
    ### END SOLUTION

# %%
perfect = F.normalize(W, dim=0).T
assert recovered(perfect, torch.ones(10, 12), W) == 12, "the true directions should score 12"
dead_codes = torch.ones(10, 12); dead_codes[:, 0] = 0
assert recovered(perfect, dead_codes, W) == 11, "a dead latent must not count"
assert recovered(-perfect, torch.ones(10, 12), W) < 12, "a latent that points the opposite way is not a match"
counts = {}
for penalty in [0.0, 0.3]:
    D, f = train_sae(H, penalty)
    counts[penalty] = recovered(D, f, W)
    print(f"penalty {penalty}: {counts[penalty]} of 12 recovered, {(f > 1e-2).float().sum(1).mean():.2f} latents active per sample")
assert counts[0.3] >= 10 and counts[0.0] <= 5, "the sparsity penalty should make the difference"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Detect an induction head
#
# `pattern` has shape `(n, T, T)`: attention of one head on `n` sequences. `x` holds the tokens, and in sequence `i` a block of length `P[i]` repeats. No token occurs twice inside a block.
#
# In this exercise, `t`, `j` and every position are indexes in the code, counted from 0.
#
# Write `induction_score(pattern, x, P)`: over all positions `t >= P[i]`, the average total attention from `t` to positions `j` with `1 <= j <= t` whose **previous** token `x[i, j-1]` equals the current token `x[i, t]`.
#
# <details><summary>Hint</summary>
#
# Build a mask `match[i, t, j]`. With `prev = torch.roll(x, 1, dims=1)`, the comparison `x[:, :, None] == prev[:, None, :]` gives it, except that column 0 must be set to False and `j > t` must be excluded with `torch.tril`.
#
# </details>

# %%
def induction_score(pattern, x, P):
    ### BEGIN SOLUTION
    n, T = x.shape
    prev = torch.roll(x, 1, dims=1)
    match = x[:, :, None] == prev[:, None, :]
    match[:, :, 0] = False
    match = match & torch.tril(torch.ones(T, T, dtype=torch.bool))
    later = torch.arange(T)[None] >= P[:, None]
    return (pattern * match).sum(-1)[later].mean().item()
    ### END SOLUTION

# %%
VOCAB, T = 20, 20

def make_repeats(n, g):
    P = torch.randint(6, 11, (n,), generator=g)
    block = torch.rand(n, VOCAB, generator=g).argsort(1)
    return block.gather(1, torch.arange(T)[None] % P[:, None]), P

x_small = torch.tensor([[5, 6, 7, 5, 6, 7]])
ideal = torch.zeros(1, 6, 6); ideal[0, 3, 1] = ideal[0, 4, 2] = ideal[0, 5, 3] = 1.0
assert abs(induction_score(ideal, x_small, torch.tensor([3])) - 1.0) < 1e-6, "index 3 (token 5) should look at index 1, the place after the earlier 5"
uniform = torch.tril(torch.ones(6, 6)) / torch.arange(1, 7)[:, None]
expected = (1 / 4 + 1 / 5 + 1 / 6) / 3
assert abs(induction_score(uniform[None], x_small, torch.tensor([3])) - expected) < 1e-6, "uniform attention should score low"
print("✓ Exercise 5")

# %% [markdown]
# The next cell trains a two-layer attention-only model on repeated sequences. Your score should point to the right head.

# %%
class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        for layer in (self.q, self.k, self.v, self.o):
            nn.init.normal_(layer.weight, std=d ** -0.5)
    def forward(self, h):
        n = h.shape[1]
        s = self.q(h) @ self.k(h).transpose(-2, -1) / math.sqrt(h.shape[-1])
        self.pattern = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), -1e9).softmax(-1)
        return self.o(self.pattern @ self.v(h))

class AttentionOnly(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.token, self.position = nn.Embedding(VOCAB, d), nn.Embedding(T, d)
        nn.init.normal_(self.token.weight, std=0.5); nn.init.normal_(self.position.weight, std=0.5)
        self.heads, self.readout = nn.ModuleList([Head(d), Head(d)]), nn.Linear(d, VOCAB, bias=False)
    def forward(self, x):
        h = self.token(x) + self.position.weight
        for head in self.heads:
            h = h + head(h)
        return self.readout(h)

def repeat_loss(model, x, P):
    l = F.cross_entropy(model(x)[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1), reduction="none").view(len(x), -1)
    return l[torch.arange(T - 1)[None] >= P[:, None]].mean()

torch.manual_seed(0)
model, g = AttentionOnly(), torch.Generator().manual_seed(0)
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
for step in range(400):
    x, P = make_repeats(64, g)
    loss = repeat_loss(model, x, P)
    opt.zero_grad(); loss.backward(); opt.step()
model.requires_grad_(False)
x, P = make_repeats(300, torch.Generator().manual_seed(5))
print("loss on repeated tokens:", round(repeat_loss(model, x, P).item(), 3))
scores = [induction_score(h.pattern, x, P) for h in model.heads]
print("induction score, layer 1 and layer 2:", [round(s, 2) for s in scores])
assert scores[1] > 0.8 > scores[0], "the head in layer 2 should be the induction head"

# %% [markdown]
# ## Exercise 6 · Read the circuit from the weights
#
# Without running any sequence, build two tables of shape `(VOCAB, VOCAB)`. Write `h1, h2 = model.heads` and let `E` be the token embedding matrix.
#
# - `copy_table[a, c]`: the logit of output token `c` that layer 2 writes when it attends to a position holding token `a` (use only the token embedding of `a`).
# - `match_table[a, b]`: the attention score in layer 2 between a query made from token `a` and a key made from what **layer 1 writes** when it attends to token `b`.
#
# Then write `diagonal_rate(M)`: the fraction of rows whose largest entry is on the diagonal.
#
# <details><summary>Hint</summary>
#
# What a head writes when it attends fully to a vector `e` is `head.o(head.v(e))`. Apply that to all rows of `E` at once.
#
# </details>

# %%
def circuit_tables(model):
    ### BEGIN SOLUTION
    E = model.token.weight
    h1, h2 = model.heads
    copy_table = model.readout(h2.o(h2.v(E)))
    match_table = h2.q(E) @ h2.k(h1.o(h1.v(E))).T
    return copy_table, match_table
    ### END SOLUTION

def diagonal_rate(M):
    ### BEGIN SOLUTION
    return (M.argmax(1) == torch.arange(len(M))).float().mean().item()
    ### END SOLUTION

# %%
copy_table, match_table = circuit_tables(model)
assert copy_table.shape == match_table.shape == (VOCAB, VOCAB)
assert diagonal_rate(torch.eye(4)) == 1.0 and diagonal_rate(torch.eye(4).flip(0)) == 0.0
print(f"copying diagonal: {diagonal_rate(copy_table):.2f}   matching diagonal: {diagonal_rate(match_table):.2f}   chance: {1 / VOCAB:.2f}")
assert diagonal_rate(copy_table) > 0.8, "layer 2 should copy the token it attends to"
assert diagonal_rate(match_table) > 0.8, "layer 2 should look for the label equal to the current token"
torch.manual_seed(1)
assert diagonal_rate(circuit_tables(AttentionOnly())[1]) < 0.4, "an untrained model should show no such structure"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Steer, and find the window
#
# The next cell trains a small language model on sentences such as `lovely film was warm .` and `awful food was grim .`. The first word sets the mood.
#
# Write two functions.
#
# - `steering_vector(states_with, states_without)`: the difference of the two mean states. Both inputs have shape `(n, d)`.
# - `find_window(alphas, effect, quality, min_effect, min_quality)`: the list of strengths for which the effect is at least `min_effect` **and** the quality is at least `min_quality`.

# %%
WORDS = ["lovely", "great", "awful", "dreadful", "film", "food", "trip", "was", "warm", "bright", "calm", "cold", "grim", "harsh", "."]
ID = {w: i for i, w in enumerate(WORDS)}
rng = np.random.default_rng(0)

def sentences(n, mood=None):
    out = []
    for _ in range(n):
        good = rng.random() < 0.5 if mood is None else mood == "good"
        out.append([ID[rng.choice(WORDS[0:2] if good else WORDS[2:4])], ID[rng.choice(WORDS[4:7])], ID["was"], ID[rng.choice(WORDS[8:11] if good else WORDS[11:14])], ID["."]])
    return torch.tensor(out)

class TinyLM(nn.Module):
    def __init__(self, d=24):
        super().__init__()
        self.token, self.position, self.attention = nn.Embedding(len(WORDS), d), nn.Embedding(5, d), Head(d)
        nn.init.normal_(self.token.weight, std=0.3); nn.init.normal_(self.position.weight, std=0.3)
        self.mlp = nn.Sequential(nn.Linear(d, 48), nn.ReLU(), nn.Linear(48, d))
        self.readout = nn.Linear(d, len(WORDS), bias=False)
    def state(self, x):
        h = self.token(x) + self.position.weight[:x.shape[1]]
        h = h + self.attention(h)
        return h + self.mlp(h)

torch.manual_seed(0)
lm = TinyLM()
opt = torch.optim.Adam(lm.parameters(), lr=5e-3)
for _ in range(300):
    s = sentences(64)
    loss = F.cross_entropy(lm.readout(lm.state(s[:, :-1])).reshape(-1, len(WORDS)), s[:, 1:].reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
lm.requires_grad_(False)

def steering_vector(states_with, states_without):
    ### BEGIN SOLUTION
    return states_with.mean(0) - states_without.mean(0)
    ### END SOLUTION

def find_window(alphas, effect, quality, min_effect, min_quality):
    ### BEGIN SOLUTION
    return [float(a) for a, e, q in zip(alphas, effect, quality) if e >= min_effect and q >= min_quality]
    ### END SOLUTION

# %%
assert torch.allclose(steering_vector(torch.tensor([[2.0, 0.0], [4.0, 0.0]]), torch.tensor([[1.0, 1.0]])), torch.tensor([2.0, -1.0])), "mean of the first minus mean of the second"
assert find_window([0, 1, 2], [0.1, 0.9, 0.95], [1.0, 0.8, 0.2], 0.5, 0.5) == [1.0], "both conditions must hold"
v = steering_vector(lm.state(sentences(200, "good")[:, :3])[:, -1], lm.state(sentences(200, "bad")[:, :3])[:, -1])
unpleasant = sentences(100, "bad")
alphas, effect, quality = np.linspace(0, 6, 25), [], []
for a in alphas:
    p = lm.readout(lm.state(unpleasant[:, :-1]) + float(a) * v).softmax(-1)
    effect.append(p[:, 2, 8:11].sum(-1).mean().item())                                             # pleasant adjective after an unpleasant cue
    quality.append(((p[:, 0, 4:7].sum(-1) + p[:, 1, ID["was"]] + p[:, 3, ID["."]]) / 3).mean().item())   # grammatical words elsewhere
window = find_window(alphas, effect, quality, 0.9, 0.7)
print(f"no steering: effect {effect[0]:.2f}, grammar {quality[0]:.2f}      strongest: effect {effect[-1]:.2f}, grammar {quality[-1]:.2f}")
print("strengths that flip the mood and keep the grammar:", window)
assert len(window) > 0 and window[0] > 0, "there should be a usable window that does not include zero"
assert quality[-1] < quality[0] - 0.3, "very strong steering should damage the grammar"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Why does superposition need sparse features? Describe what goes wrong in the pentagon when all five features are present at once.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Each direction leaks into its neighbors, and with one feature present the ReLU and the negative bias can cut the leaks away. With all five present, every output receives leaks from its neighbors plus negative contributions from the opposite side, and the five vectors of a regular pentagon even add up to zero when the values are equal. The hidden state then carries almost no information about which features were on. Rare co-occurrence is what keeps this from mattering on average.
# <!-- END SOLUTION -->
#
# **B.** You train a sparse autoencoder on a real model. It explains 98% of the variance of the activations. A colleague concludes that its latents are the model's features. What is missing?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** In the toy, the autoencoder with no penalty had the best reconstruction and recovered the fewest features, so reconstruction alone proves nothing. You would want to see that latents are sparse, that the inputs that activate one share a describable property, including the weak activations, and that adding or removing the latent's direction changes the model's output in the way the description predicts.
# <!-- END SOLUTION -->
#
# **C.** The induction head sits in layer 2. Why can a one-layer attention-only model not implement the same rule?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The head must find the position *after* an earlier copy of the current token. That position's own token says nothing about its predecessor, so its key can match only if someone has already written the previous token's name there. Writing it takes one attention layer and using it takes another. In one layer, keys are made from the raw token and position embeddings alone.
# <!-- END SOLUTION -->
