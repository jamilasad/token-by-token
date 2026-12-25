# %% [markdown]
# # Research week 46 · Training dynamics and theory
#
# Five small experiments, each reproducing a phenomenon that people argue about.
#
# **How to use it.** Write down your prediction for each plot before you run the cell. These results surprised the field when they were first reported, so a wrong guess is good company.
#
# **What we build**
#
# 1. Double descent, with nothing but least squares
# 2. Grokking: a network that memorizes first and understands much later
# 3. In-context learning as an algorithm: a trained attention layer that takes a gradient step
# 4. A lottery ticket: prune, rewind, retrain
# 5. A scaling law fitted to small runs, and tested on larger ones
#
# Everything is tiny. Where a real result needs a bigger scale, the text says so.

# %%
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
np.set_printoptions(precision=3, suppress=True)
BLUE, GREEN, ROSE, AMBER, GREY = "#2747D4", "#17694A", "#B3261E", "#B7791F", "#888888"

# %% [markdown]
# ## 1. Double descent
#
# We have 20 noisy training examples of a linear rule in five dimensions. The model is a one-hidden-layer network whose hidden weights are random and **frozen**: only the output weights are fitted. Those frozen units are called random features, and fitting on top of them is ordinary least squares, so there is no training loop and no luck with learning rates.
#
# The number of features $p$ is the size of the model. When several weight vectors fit the data equally well, `np.linalg.lstsq` returns the one with the smallest norm. Remember that detail.

# %%
D, N = 5, 20
true_w = np.random.default_rng(999).normal(size=D)
true_w /= np.linalg.norm(true_w)

def one_fit(p, seed, lam=0.0, noise=0.2):
    """Fit p random ReLU features to N points. Returns train error, test error, norm of the weights."""
    r = np.random.default_rng(seed)
    X, X_test = r.normal(size=(N, D)), r.normal(size=(300, D))
    y = X @ true_w + noise * r.normal(size=N)
    W, b = r.normal(size=(p, D)), r.uniform(-1, 1, p)
    phi = lambda Z: np.maximum(Z @ W.T + b, 0) / np.sqrt(p)
    P = phi(X)
    if lam == 0:
        w = np.linalg.lstsq(P, y, rcond=None)[0]           # smallest-norm solution
    else:
        w = np.linalg.solve(P.T @ P + lam * np.eye(p), P.T @ y)
    return ((P @ w - y) ** 2).mean(), ((phi(X_test) @ w - X_test @ true_w) ** 2).mean(), np.linalg.norm(w)

for p in (5, 10, 20, 200):
    tr, te, nw = one_fit(p, seed=0)
    print("p = %3d   train error %.4f   test error %8.3f   norm of weights %8.1f" % (p, tr, te, nw))

# %% [markdown]
# At $p = 20$ there are exactly as many weights as examples. The model can pass through every noisy point, in exactly one way, and that way needs enormous weights. Now the full sweep, taking the median over 20 random draws.

# %%
sizes = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 40, 60, 100, 200]
trials = 20
plain = np.array([[one_fit(p, s) for s in range(trials)] for p in sizes])
med = np.median(plain, axis=1)                               # (sizes, 3)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(sizes, med[:, 0], "o-", ms=3, color=BLUE, label="training error")
axes[0].plot(sizes, med[:, 1], "o-", ms=3, color=ROSE, label="test error")
axes[0].set_yscale("symlog", linthresh=0.1); axes[0].set_ylim(0, 12); axes[0].legend(); axes[0].set_ylabel("squared error (median of 20)")
axes[0].set_title("Test error falls, explodes, and falls again")
axes[1].plot(sizes, med[:, 2], "o-", ms=3, color=AMBER); axes[1].set_yscale("log"); axes[1].set_title("Norm of the fitted weights")
for ax in axes:
    ax.set_xscale("log"); ax.axvline(N, color=GREY, ls="--"); ax.set_xlabel("number of features p (dashed: 20 examples)")
plt.show()
under = med[:9, 1].min(); print("best test error below the threshold %.3f (p = %d)" % (under, sizes[int(med[:9, 1].argmin())]))
print("test error at the threshold        %.3f" % med[sizes.index(20), 1])
print("test error at p = 200              %.3f" % med[-1, 1])

# %% [markdown]
# On the left of the dashed line you see the classical U-shape: too small, about right, too flexible. On the right the test error comes back down and ends **below** the best small model, with ten times more weights than examples.
#
# The second plot explains a lot. Past the threshold there are many solutions that fit every point, and least squares picks the one with the smallest norm. The more features, the smaller the norm it can find.
#
# If enormous weights are the problem, then penalizing them should flatten the peak:

# %%
ridge = np.array([[one_fit(p, s, lam=0.02) for s in range(trials)] for p in sizes])
ridge_med = np.median(ridge, axis=1)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(sizes, med[:, 1], "o-", ms=3, color=ROSE, label="no penalty")
ax.plot(sizes, ridge_med[:, 1], "o-", ms=3, color=GREEN, label="ridge penalty 0.02")
ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.1); ax.set_ylim(0, 12); ax.axvline(N, color=GREY, ls="--")
ax.set_xlabel("number of features p"); ax.set_ylabel("test error"); ax.legend(); ax.set_title("A small penalty removes the peak")
plt.show()

# %% [markdown]
# So double descent is a statement about models fitted with little regularization near the interpolation threshold. It is not a promise that bigger is always better.
#
# ## 2. Grokking
#
# The task is addition modulo 47: given $a$ and $b$, predict $(a + b) \bmod 47$. There are $47^2 = 2209$ possible questions. We train on a random half and test on the other half. The network sees each number only as a name (an embedding), so nothing tells it that 5 comes after 4.

# %%
def grok_run(weight_decay, steps, p=47, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    a = torch.arange(p).repeat_interleave(p); b = torch.arange(p).repeat(p); y = (a + b) % p
    perm = torch.randperm(p * p); train, test = perm[: p * p // 2], perm[p * p // 2:]
    emb = nn.Embedding(p, 64)
    net = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, p))
    params = list(emb.parameters()) + list(net.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    model = lambda i: net(torch.cat([emb(a[i]), emb(b[i])], dim=-1))
    acc = lambda i: (model(i).argmax(-1) == y[i]).float().mean().item()
    log, next_log = [], 1
    for step in range(1, steps + 1):
        loss = F.cross_entropy(model(train), y[train])       # the full training half, every step
        opt.zero_grad(); loss.backward(); opt.step()
        if step >= next_log or step == steps:
            with torch.no_grad():
                norm = sum((q ** 2).sum() for q in params).sqrt().item()
                log.append((step, acc(train), acc(test), norm))
            next_log = max(step + 1, int(step * 1.2))
    return np.array(log)

grok = {wd: grok_run(wd, 1600) for wd in (0.0, 1.0)}

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, wd in zip(axes, grok):
    log = grok[wd]
    ax.plot(log[:, 0], log[:, 1], color=BLUE, label="training accuracy"); ax.plot(log[:, 0], log[:, 2], color=GREEN, label="test accuracy")
    ax.set_xscale("log"); ax.set_xlabel("training step (log scale)"); ax.set_title("weight decay = %.1f" % wd)
axes[0].set_ylabel("accuracy"); axes[0].legend(loc="center left")
plt.show()
for wd, log in grok.items():
    first_train = log[log[:, 1] > 0.99][0, 0]
    solved = log[log[:, 2] > 0.95]
    print("weight decay %.1f:  training accuracy passes 99%% at step %d;  final test accuracy %.3f;" % (wd, first_train, log[-1, 2]),
          "test passes 95%% at step %d" % solved[0, 0] if len(solved) else "test never passes 95% in this run")

# %% [markdown]
# With weight decay the training questions are memorized within about fifty steps. For hundreds of steps after that the test accuracy stays near zero, and then it climbs to nearly 100 percent, although the training accuracy has nothing left to gain. That delayed jump is **grokking**.
#
# Without weight decay the model memorizes and stays there, at least for as long as we ran it.
#
# **Read this honestly.**
#
# - It is one seed per setting, on one small task, with an unusually large weight decay. All of that was chosen because it makes the effect visible quickly.
# - "Never in 1,600 steps" is not "never". A longer run is on the lesson page: 40,000 steps with a lower learning rate, and without weight decay the test accuracy was still below 1 percent.
# - The log axis matters. On a linear axis the same curve looks less like a sudden jump and more like a steady climb.
#
# What changes under the surface during the quiet period? One clue is the size of the weights.

# %%
fig, ax = plt.subplots(figsize=(6, 3.2))
for wd, color in [(0.0, ROSE), (1.0, GREEN)]:
    ax.plot(grok[wd][:, 0], grok[wd][:, 3], color=color, label="weight decay %.1f" % wd)
ax.set_xscale("log"); ax.set_xlabel("training step (log scale)"); ax.set_ylabel("norm of all weights"); ax.legend(); ax.set_title("Weight norm during training")
plt.show()

# %% [markdown]
# The usual explanation goes like this. A memorizing solution and a general one both fit the training data. The memorizing one is found first. The general one reaches the same outputs with smaller weights, so weight decay keeps pushing toward it, slowly, even when the loss is almost zero. Our plot is consistent with that story. It does not prove it.
#
# ## 3. In-context learning as an algorithm
#
# In week 36 you saw a model pick up a task from examples in the prompt, with no change to the weights. What computation could do that? Researchers studied a case where the right algorithm is known: **linear regression in the prompt**. Every prompt has its own hidden rule $w$, ten examples $(x_i, y_i)$ of it, and a new $x$ to answer.
#
# A learner that starts at $w = 0$ and takes **one gradient step** on the squared error of the ten examples predicts
#
# $$\hat{y} = \eta \cdot \frac{1}{k}\sum_i (x \cdot x_i)\, y_i.$$
#
# Look at that formula with week 17 in mind. It is a sum of values $y_i$ weighted by dot products between the new $x$ and each $x_i$. It is attention, without the softmax. So one attention layer *could* implement this step. Does training find it?

# %%
d, k = 4, 10

def make_prompts(batch, k=k, noise=0.1):
    w = torch.randn(batch, d)                                # a new rule for every prompt
    X = torch.randn(batch, k, d)
    y = (X * w[:, None]).sum(-1) + noise * torch.randn(batch, k)
    x_new = torch.randn(batch, d)
    return X, y, x_new, (x_new * w).sum(-1)

class LinearAttention(nn.Module):
    """One attention head without softmax. Tokens are (x, y) pairs; the question is (x, 0)."""
    def __init__(self):
        super().__init__()
        self.W_q = nn.Parameter(0.1 * torch.randn(d + 1, d + 1))
        self.W_k = nn.Parameter(0.1 * torch.randn(d + 1, d + 1))
        self.w_v = nn.Parameter(0.1 * torch.randn(d + 1))
    def forward(self, X, y, x_new):
        tokens = torch.cat([X, y[..., None]], dim=-1)
        question = torch.cat([x_new, torch.zeros(len(x_new), 1)], dim=-1)
        scores = ((question @ self.W_q)[:, None] * (tokens @ self.W_k)).sum(-1)
        return (scores * (tokens @ self.w_v)).mean(-1)

torch.manual_seed(0)
layer = LinearAttention()
opt = torch.optim.Adam(layer.parameters(), lr=1e-2)
for step in range(1000):
    X, y, x_new, target = make_prompts(256)
    loss = ((layer(X, y, x_new) - target) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print("trained on %d prompts, each with its own rule" % (1000 * 256))

# %%
X, y, x_new, target = make_prompts(20000)
grad_dir = (X * y[..., None]).mean(1)                        # minus the gradient at w = 0
def mse(pred): return ((pred - target) ** 2).mean().item()
rates = np.linspace(0.1, 1.2, 23)
gd = [mse((eta * grad_dir * x_new).sum(-1)) for eta in rates]
with torch.no_grad():
    attn_err = mse(layer(X, y, x_new))
XtX = X.transpose(1, 2) @ X + 0.1 ** 2 * torch.eye(d)
ridge_w = torch.linalg.solve(XtX, (X * y[..., None]).sum(1))
print("always answering 0            :  error %.3f" % mse(torch.zeros_like(target)))
print("best single gradient step     :  error %.3f  (step size %.2f)" % (min(gd), rates[int(np.argmin(gd))]))
print("trained attention layer       :  error %.3f" % attn_err)
print("full solution (ridge)         :  error %.3f" % mse((ridge_w * x_new).sum(-1)))

# %% [markdown]
# The trained layer lands almost exactly on the best single gradient step. We can also look inside. If it implements $\eta\,(x \cdot x_i)\,y_i$, then the matrix that connects the question's $x$ to an example's $x_i$, times the weight on $y$, should be close to $\eta$ times the identity matrix.

# %%
with torch.no_grad():
    effective = (layer.W_q @ layer.W_k.T)[:d, :d] * layer.w_v[d]
print(effective.numpy())
print("average of the diagonal: %.2f" % effective.diag().mean().item())

# %% [markdown]
# It is close to a multiple of the identity, and the multiple is close to the best step size.
#
# Be careful with what this shows. One linear attention layer, on linear regression, learned one gradient step. Published work extends this to deeper models on similar synthetic problems, where the behavior gets closer to better algorithms such as ridge regression. Whether large language models do anything like this when they read examples in ordinary text is an open question, and some evidence points to other mechanisms, such as the induction heads of research week 43.
#
# ## 4. A lottery ticket
#
# Train a network, remove its smallest weights, set the survivors back to the values they had **before training**, and train again. Repeat. The lottery ticket hypothesis says that the sparse network found this way trains well because its starting values were lucky. The control: keep the same sparse structure, but draw fresh random starting values.
#
# The data are synthetic: 30 inputs of which 8 matter, 6 classes. To see the seed-to-seed variation we train three networks at once, by giving every weight matrix a leading "seed" dimension.

# %%
SEEDS, SIZES = 3, [30, 100, 100, 6]
g = torch.Generator().manual_seed(1)
A, B = torch.randn(8, 40, generator=g), torch.randn(40, 6, generator=g)
X_all = torch.randn(8000, 30, generator=g)
score = torch.tanh(X_all[:, :8] @ A) @ B
labels = (score - score.mean(0)).argmax(-1)
X_tr, y_tr, X_te, y_te = X_all[:6000], labels[:6000], X_all[6000:], labels[6000:]

def new_init(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(SEEDS, a, b, generator=g) * (2 / a) ** 0.5 for a, b in zip(SIZES, SIZES[1:])]

def forward(weights, biases, masks, x):                      # x: (seeds, batch, 30)
    for i, (W, b, m) in enumerate(zip(weights, biases, masks)):
        x = x @ (W * m) + b
        if i < 2:
            x = F.relu(x)
    return x

def train_masked(init, masks, steps=250, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = [w.clone().requires_grad_(True) for w in init]
    b = [torch.zeros(SEEDS, 1, n, requires_grad=True) for n in SIZES[1:]]
    opt = torch.optim.Adam(W + b, lr=3e-3)
    for _ in range(steps):
        i = torch.randint(0, 6000, (SEEDS, 128), generator=g)
        loss = F.cross_entropy(forward(W, b, masks, X_tr[i]).flatten(0, 1), y_tr[i].flatten()) * SEEDS
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (forward(W, b, masks, X_te.expand(SEEDS, -1, -1)).argmax(-1) == y_te).float().mean(1)
    return [w.detach() for w in W], acc.numpy()

def prune(weights, masks, fraction):
    """Remove the smallest `fraction` of the surviving weights, per layer and per seed."""
    out = []
    for W, m in zip(weights, masks):
        new = m.clone()
        for s in range(SEEDS):
            alive = m[s] > 0
            cut = W[s][alive].abs().quantile(fraction)
            new[s] = (alive & (W[s].abs() > cut)).float()
        out.append(new)
    return out

# %%
original = new_init(100)
masks = [torch.ones_like(w) for w in original]
rows = []
for rnd in range(7):
    left = sum(m.sum().item() for m in masks) / sum(m.numel() for m in masks)
    trained, acc_ticket = train_masked(original, masks, seed=rnd)               # rewound to the original start
    _, acc_random = train_masked(new_init(200 + rnd), masks, seed=rnd)          # same structure, new start
    rows.append((left, acc_ticket, acc_random))
    print("%5.1f%% of weights left   ticket %.3f (+/- %.3f)   re-initialized %.3f (+/- %.3f)" % (100 * left, acc_ticket.mean(), acc_ticket.std(), acc_random.mean(), acc_random.std()))
    masks = prune(trained, masks, 0.5)

# %%
left = np.array([r[0] for r in rows]) * 100
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for j, color, name in [(1, GREEN, "ticket: original starting values"), (2, ROSE, "same structure, new random values")]:
    accs = np.array([r[j] for r in rows])
    ax.plot(left, accs.mean(1), "o-", color=color, label=name)
    ax.fill_between(left, accs.min(1), accs.max(1), color=color, alpha=0.15)
ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xlabel("percent of weights left (log scale, sparser to the right)"); ax.set_ylabel("test accuracy")
ax.legend(loc="lower left"); ax.set_title("Pruned networks (band: range over 3 seeds)")
plt.show()

# %% [markdown]
# Three observations, in decreasing order of confidence.
#
# 1. Most of the weights were not needed: at a few percent of the original size the network is at least as good as the full one.
# 2. At high sparsity the starting values matter. The rewound ticket keeps its accuracy much longer than the same structure with new values.
# 3. At moderate sparsity there is no advantage for the ticket here. The structure alone is enough.
#
# Note the cost: finding the ticket took a full training run per round. The result is about what networks *contain*, and it does not by itself make training cheaper. Later work also found that large networks usually have to be rewound to a point early in training, not to the very first values.
#
# ## 5. A scaling law, and the danger of a straight line
#
# In week 25 you met power laws: loss falls as $L(n) = a\,n^{-b}$, a straight line on log-log axes. People fit such lines to small runs to predict large ones. We do the same and then check the prediction, which is the part that is usually too expensive.
#
# The learner is ridge regression on random features, the task is a fixed nonlinear function of six inputs, and $n$ is the number of training examples.

# %%
r = np.random.default_rng(0)
A6, c6 = r.normal(size=(6, 60)), r.normal(size=60)
target_fn = lambda X: (np.maximum(X @ A6 + 0.3, 0) @ c6) / 8
X_eval = r.normal(size=(3000, 6)); y_eval = target_fn(X_eval)

def scaling_run(n, width, seeds):
    rw = np.random.default_rng(1)
    W, b = rw.normal(size=(6, width)), rw.uniform(-1, 1, width)
    phi = lambda X: np.maximum(X @ W + b, 0) / np.sqrt(width)
    errs = []
    for s in range(seeds):
        rs = np.random.default_rng(1000 * s + n)
        X = rs.normal(size=(n, 6)); y = target_fn(X) + 0.1 * rs.normal(size=n)
        P = phi(X)
        w = np.linalg.solve(P.T @ P + 0.01 * np.eye(width), P.T @ y)
        errs.append(((phi(X_eval) @ w - y_eval) ** 2).mean())
    return np.mean(errs)

ns = np.array([50, 100, 200, 400, 800, 1600, 3200, 6400])
errors = {width: np.array([scaling_run(n, width, 3 if n <= 800 else 1) for n in ns]) for width in (100, 1000)}
for width in errors:
    print("width %4d:" % width, dict(zip(ns.tolist(), errors[width].round(4).tolist())))

# %% [markdown]
# Fit a straight line in log-log space to the five smallest runs only, then extrapolate to the three larger ones.

# %%
def fit_power_law(n, err):
    slope, intercept = np.polyfit(np.log(n), np.log(err), 1)
    return np.exp(intercept), -slope                          # a, b in err = a * n**(-b)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
for ax, width in zip(axes, errors):
    err = errors[width]
    a, b = fit_power_law(ns[:5], err[:5])
    pred = a * ns ** (-b)
    ax.loglog(ns[:5], err[:5], "o", color=BLUE, label="runs used for the fit"); ax.loglog(ns[5:], err[5:], "s", color=ROSE, label="larger runs, held out")
    ax.loglog(ns, pred, "--", color=GREY, label="fitted line"); ax.set_title("width %d:  exponent b = %.2f" % (width, b)); ax.set_xlabel("training examples n")
    print("width %4d   exponent %.2f   actual / predicted error at n = 1600, 3200, 6400:" % (width, b), (err[5:] / pred[5:]).round(2))
axes[0].set_ylabel("test error"); axes[0].legend(fontsize=8)
plt.show()

# %% [markdown]
# On the five small runs both lines look convincing. On the held-out runs the real error is higher than predicted, and the miss grows with the distance. Look at the narrow model: from 3,200 to 6,400 examples its error hardly moves. The reason is a second bottleneck: with 100 features the model cannot represent the target any better, however much data it gets. The small runs were limited mostly by data, the large ones are limited by width. The wide model is on the same road, only further from its limit. In both cases the fitted points gave little warning.
#
# Three habits follow.
#
# - Hold out your largest affordable run and predict it before you train it.
# - Scale everything that could become the bottleneck together.
# - Report a range of extrapolation you have tested, and treat anything further as a guess.
#
# ## Recap
#
# - Test error can fall, explode near the interpolation threshold, and fall again. A penalty removes the peak.
# - A network can memorize first and generalize much later, and weight decay had a large effect on whether it did.
# - A trained linear attention layer implemented one gradient step on the examples in its prompt.
# - Sparse subnetworks with their original starting values outlasted the same structure with new values.
# - A power law that fits small runs can fail on larger ones when another limit takes over.
#
# Next: the practice notebook.
