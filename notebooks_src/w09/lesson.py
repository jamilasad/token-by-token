# %% [markdown]
# # Week 9 · Multilayer perceptrons
#
# This notebook builds a small neural network from nothing but NumPy, one step per cell.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A two-unit network that solves XOR, with weights chosen by hand
# 2. Proof by experiment that layers without a nonlinearity collapse
# 3. ReLU, tanh, GELU and their derivatives
# 4. Curves built from hinges
# 5. The backward pass in matrix form, checked numerically
# 6. Training on spiral data
# 7. An overfitting experiment with a validation set
#
# Everything runs on a laptop CPU in seconds. Next week you will do it again in PyTorch.

# %%
import math
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. XOR with a hidden layer
#
# The label is 1 when exactly one input is 1. No single straight line separates the classes. On the lesson page we used two hidden units: $h_1 = \max(0, x_1 - x_2)$ and $h_2 = \max(0, x_2 - x_1)$, and added them.

# %%
X_xor = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
t_xor = np.array([0, 1, 1, 0], dtype=float)

W1 = np.array([[1.0, -1.0],      # weights leaving x1, one column per hidden unit
               [-1.0, 1.0]])     # weights leaving x2
W2 = np.array([[1.0], [1.0]])

Z = X_xor @ W1                   # (4, 2)
A = np.maximum(0, Z)             # the bend
Y = A @ W2                       # (4, 1)
print("hidden values:\n", A)
print("output:", Y[:, 0], "  labels:", t_xor)

# %% [markdown]
# Look at the first and last rows of the hidden values. The points (0, 0) and (1, 1) have become the same point. That is what lets a single straight cut finish the job.
#
# How well can a straight line do on its own? Here is the best least-squares fit of the form $w_1 x_1 + w_2 x_2 + b$.

# %%
features = np.c_[X_xor, np.ones(4)]                    # add a column of ones for the bias
best, *_ = np.linalg.lstsq(features, t_xor, rcond=None)
print("best linear weights and bias:", best)
print("its predictions:", features @ best)

# %% [markdown]
# The best a linear model can do is answer 0.5 for everything: it has learned nothing about XOR.
#
# ## 2. Without the bend, layers collapse
#
# Take three random layers with no activation and compare them with one layer whose matrix is the product of the three.

# %%
rng = np.random.default_rng(0)
Ws = [rng.normal(size=(4, 6)), rng.normal(size=(6, 5)), rng.normal(size=(5, 2))]
bs = [rng.normal(size=6), rng.normal(size=5), rng.normal(size=2)]
X = rng.normal(size=(8, 4))

deep = X
for W, b in zip(Ws, bs):
    deep = deep @ W + b

one_W = Ws[0] @ Ws[1] @ Ws[2]
one_b = (bs[0] @ Ws[1] + bs[1]) @ Ws[2] + bs[2]
print("one matrix of shape", one_W.shape)
print("three layers equal one layer:", np.allclose(deep, X @ one_W + one_b))

# %% [markdown]
# Put ReLU between the layers and the equality is gone. A quick test for linearity: a linear map satisfies $f(a) + f(-a) = 2 f(0)$ for every input $a$.

# %%
def run(X, bend):
    h = X
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ W + b
        if bend and i < len(Ws) - 1:
            h = np.maximum(0, h)
    return h

a = rng.normal(size=(1, 4))
zero = np.zeros((1, 4))
for bend in (False, True):
    gap = run(a, bend) + run(-a, bend) - 2 * run(zero, bend)
    print("with ReLU   " if bend else "without ReLU", " f(a) + f(-a) - 2 f(0) =", gap[0])

# %% [markdown]
# ## 3. Three activation functions
#
# GELU needs $\Phi(x)$, the area under the bell curve to the left of $x$. Python's `math.erf` gives it: $\Phi(x) = \frac{1}{2}\left(1 + \mathrm{erf}(x / \sqrt{2})\right)$.

# %%
erf = np.vectorize(math.erf)

def relu(x):   return np.maximum(0, x)
def d_relu(x): return (x > 0).astype(float)
def d_tanh(x): return 1 - np.tanh(x) ** 2
def Phi(x):    return 0.5 * (1 + erf(x / math.sqrt(2)))
def phi(x):    return np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
def gelu(x):   return x * Phi(x)
def d_gelu(x): return Phi(x) + x * phi(x)

ACTS = {"ReLU": (relu, d_relu), "tanh": (np.tanh, d_tanh), "GELU": (gelu, d_gelu)}

x = np.linspace(-4, 4, 401)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for ax, (name, (f, d)) in zip(axes, ACTS.items()):
    ax.plot(x, f(x), color="#17694A", lw=2, label=name)
    ax.plot(x, d(x), color="#B3261E", lw=1.5, label="derivative")
    ax.set_ylim(-1.5, 3); ax.set_xlabel("x"); ax.legend(); ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# Check each derivative against a numerical one, as in week 4: nudge the input both ways and measure.

# %%
eps = 1e-5
pts = np.array([-3.0, -1.2, 0.3, 2.0])
for name, (f, d) in ACTS.items():
    numeric = (f(pts + eps) - f(pts - eps)) / (2 * eps)
    print(f"{name:5s} formula {d(pts)}   numeric {numeric}")

# %% [markdown]
# At $x = -3$ ReLU passes back exactly nothing and tanh passes back about 1 percent. Those are the dead unit and the saturated unit from the lesson.
#
# ## 4. Curves out of hinges
#
# Three hinges make a triangular bump.

# %%
def bump(x):
    return relu(x) - 2 * relu(x - 1) + relu(x - 2)

print("bump at 0, 0.5, 1, 1.5, 2, 3:", bump(np.array([0, 0.5, 1, 1.5, 2, 3])))

# %% [markdown]
# A sum of hinges is a line that changes slope at each bend. So we can write down a network that passes exactly through chosen points of any curve, with no training. Put a bend at each point, and let each output weight be the **change** of slope there.

# %%
def hinge_network(f, n_hinges, lo=0.0, hi=6.0):
    """Weights of a one-hidden-layer ReLU network through n_hinges + 1 points of f."""
    knots = np.linspace(lo, hi, n_hinges + 1)
    slopes = np.diff(f(knots)) / np.diff(knots)        # slope of each straight piece
    out_w = np.diff(slopes, prepend=0.0)               # how much the slope changes at each bend
    bias = f(knots[0])
    return lambda x: relu(x[:, None] - knots[:-1]) @ out_w + bias

target = lambda x: np.sin(x) + 0.4 * np.cos(3 * x)
grid = np.linspace(0, 6, 601)
fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
for ax, n in zip(axes, [4, 10, 40]):
    net = hinge_network(target, n)
    ax.plot(grid, target(grid), color="#999999", lw=4, alpha=0.5, label="target")
    ax.plot(grid, net(grid), color="#17694A", lw=1.8, label=f"{n} hinges")
    ax.set_title(f"largest error {np.abs(net(grid) - target(grid)).max():.3f}"); ax.legend(fontsize=8); ax.set_xlabel("x")
plt.show()

# %% [markdown]
# The largest error shrinks as hinges are added. That is universal approximation in action. Here we knew the curve and placed the weights ourselves. Training has to find them from examples.
#
# ## 5. One round of training, by hand
#
# These are the numbers from the step-through on the lesson page: input (1, 2), target 1, two hidden ReLU units.

# %%
x1 = np.array([[1.0, 2.0]])
target1 = np.array([[1.0]])
W1 = np.array([[0.5, -1.0], [0.5, 0.25]]); b1 = np.array([0.0, 0.0])
W2 = np.array([[1.0], [-0.8]]);            b2 = np.array([0.1])

Z = x1 @ W1 + b1
A = relu(Z)
Y = A @ W2 + b2
loss = np.mean((Y - target1) ** 2)
print("Z =", Z, " A =", A, " prediction =", Y, " loss =", round(loss, 4))

dY = 2 * (Y - target1) / len(x1)
dW2, db2 = A.T @ dY, dY.sum(axis=0)
dA = dY @ W2.T
dZ = dA * (Z > 0)
dW1, db1 = x1.T @ dZ, dZ.sum(axis=0)
print("dY =", dY, " dA =", dA, " dZ =", dZ)
print("dW2 =", dW2.ravel(), "\ndW1 =\n", dW1)

# %% [markdown]
# The second column of `dW1` is zero: that unit was switched off, so this example teaches it nothing. Compare every number with the figure, then take the step.

# %%
lr = 0.05
new_W1, new_b1, new_W2, new_b2 = W1 - lr * dW1, b1 - lr * db1, W2 - lr * dW2, b2 - lr * db2
new_Y = relu(x1 @ new_W1 + new_b1) @ new_W2 + new_b2
print("new prediction:", new_Y[0, 0].round(4), "  new loss:", np.mean((new_Y - target1) ** 2).round(4))

# %% [markdown]
# ## 6. A network of any size
#
# Now a reusable version. The network has two hidden layers so that you can see the pattern repeat. Every layer does the same two things in the backward pass:
#
# - weights: `dW = (input of the layer).T @ dZ`
# - pass it on: `d(input) = dZ @ W.T`
#
# For two classes we use one output score, the sigmoid, and binary cross-entropy (week 7). The derivative of that loss with respect to the score is $(p - t)/N$.

# %%
class MLP:
    def __init__(self, sizes, act="ReLU", seed=0):
        rng = np.random.default_rng(seed)
        self.f, self.df = ACTS[act] if act in ACTS else (lambda x: x, np.ones_like)
        self.W = [rng.normal(size=(n, m)) * np.sqrt(2 / n) for n, m in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(m) for m in sizes[1:]]

    def forward(self, X):
        self.inputs, self.Z = [], []                   # remember what the backward pass needs
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            self.inputs.append(h)
            z = h @ W + b
            self.Z.append(z)
            h = self.f(z) if i < len(self.W) - 1 else z   # no activation after the last layer
        return h

    def backward(self, dZ):
        dW, db = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            dW[i] = self.inputs[i].T @ dZ
            db[i] = dZ.sum(axis=0)
            if i > 0:
                dZ = (dZ @ self.W[i].T) * self.df(self.Z[i - 1])
        return dW, db

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def bce(z, t):
    """Binary cross-entropy from scores, written so that large scores do not overflow."""
    return np.mean(np.maximum(z, 0) - z * t + np.log1p(np.exp(-np.abs(z))))

# %% [markdown]
# The scale `sqrt(2 / n)` on the starting weights keeps the signal at a sensible size from layer to layer. Week 11 derives it.
#
# ### Gradient check
#
# Never trust a backward pass you have not checked. Nudge every weight, one at a time, and compare.

# %%
rng = np.random.default_rng(1)
Xc = rng.normal(size=(10, 2)); tc = rng.integers(0, 2, size=(10, 1)).astype(float)
net = MLP([2, 5, 4, 1], act="tanh", seed=1)
z = net.forward(Xc)
dW, db = net.backward((sigmoid(z) - tc) / len(Xc))

def numeric_grad(net, P, X, t, eps=1e-5):
    G = np.zeros_like(P)
    for idx in np.ndindex(P.shape):
        keep = P[idx]
        P[idx] = keep + eps; up = bce(net.forward(X), t)
        P[idx] = keep - eps; down = bce(net.forward(X), t)
        P[idx] = keep
        G[idx] = (up - down) / (2 * eps)
    return G

for i in range(3):
    gW, gb = numeric_grad(net, net.W[i], Xc, tc), numeric_grad(net, net.b[i], Xc, tc)
    print(f"layer {i}: shape {dW[i].shape}   largest difference: weights {np.abs(gW - dW[i]).max():.1e}, biases {np.abs(gb - db[i]).max():.1e}")

# %% [markdown]
# Differences this tiny mean the formulas are right.
#
# ## 7. Train on a spiral
#
# Two interleaved spirals, 300 points. The loop is always the same: forward, loss, backward, update. We use mini-batches (week 6): each step sees 50 random points.

# %%
def make_spiral(n=300, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) % 2
    u = rng.uniform(0.05, 1, size=n)
    angle = u * 2.6 * np.pi + t * np.pi
    X = np.c_[u * np.cos(angle), u * np.sin(angle)] * 2 + rng.normal(size=(n, 2)) * 0.05
    return X, t[:, None].astype(float)

def train(net, X, t, steps=4000, lr=0.3, batch=50, seed=0):
    rng, history = np.random.default_rng(seed), []
    for step in range(steps):
        rows = rng.integers(0, len(X), size=batch)
        z = net.forward(X[rows])                                      # forward
        history.append(bce(z, t[rows]))                               # loss
        dW, db = net.backward((sigmoid(z) - t[rows]) / batch)         # backward
        for i in range(len(net.W)):                                   # update
            net.W[i] -= lr * dW[i]
            net.b[i] -= lr * db[i]
    return history

Xs, ts = make_spiral()
nets, histories = {}, {}
for act in ["none", "ReLU", "tanh"]:
    nets[act] = MLP([2, 24, 24, 1], act=act, seed=0)
    histories[act] = train(nets[act], Xs, ts)
    acc = np.mean((nets[act].forward(Xs) > 0) == (ts > 0.5))
    print(f"{act:5s} final loss {bce(nets[act].forward(Xs), ts):.3f}   accuracy {acc:.2f}")

# %%
gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 160), np.linspace(-2.4, 2.4, 160))
pts = np.c_[gx.ravel(), gy.ravel()]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
for ax, act in zip(axes, nets):
    p = sigmoid(nets[act].forward(pts)).reshape(gx.shape)
    ax.contourf(gx, gy, p, levels=np.linspace(0, 1, 11), cmap="RdBu", alpha=0.7)
    ax.scatter(*Xs.T, c=ts[:, 0], cmap="RdBu", edgecolors="k", linewidths=0.4, s=12)
    ax.set_title(f"activation: {act}"); ax.set_xticks([]); ax.set_yticks([])
for act, h in histories.items():
    axes[3].plot(np.convolve(h, np.ones(50) / 50, mode="valid"), label=act)
axes[3].set_xlabel("training step"); axes[3].set_title("loss (smoothed)"); axes[3].legend()
plt.show()

# %% [markdown]
# The network with no activation has over 600 weights and still draws one straight boundary. The other two have the same sizes and follow the spiral.
#
# ## 8. Overfitting, and how to see it
#
# A regression task with only 14 training points and real noise. We hold back 200 other points for validation. The loss for regression is the mean squared error, so the backward pass starts from $2(\hat y - t)/N$.

# %%
truth = lambda x: 0.8 * np.sin(3 * x)
rng = np.random.default_rng(2)
Xtr = np.linspace(-0.95, 0.95, 14)[:, None]; Ttr = truth(Xtr) + 0.3 * rng.normal(size=(14, 1))
Xva = rng.uniform(-1, 1, size=(200, 1));                 Tva = truth(Xva) + 0.3 * rng.normal(size=(200, 1))

def fit(hidden, steps=12000, lr=0.04, seed=0):
    net = MLP([1, hidden, hidden, 1], act="tanh", seed=seed)
    net.b[0] += np.random.default_rng(seed).uniform(-1, 1, size=hidden)
    net.W[0] *= 2.0                                        # steeper S-curves, so the network can wiggle
    tr, va, best = [], [], (np.inf, 0, None)
    for step in range(steps + 1):
        if step % 100 == 0:
            tr.append(np.mean((net.forward(Xtr) - Ttr) ** 2))
            va.append(np.mean((net.forward(Xva) - Tva) ** 2))
            if va[-1] < best[0]:
                best = (va[-1], step, ([W.copy() for W in net.W], [b.copy() for b in net.b]))
        dW, db = net.backward(2 * (net.forward(Xtr) - Ttr) / len(Xtr))
        for i in range(len(net.W)):
            net.W[i] -= lr * dW[i]; net.b[i] -= lr * db[i]
    return net, tr, va, best

net, tr, va, best = fit(hidden=30)
print(f"start of training: train {tr[0]:.3f}  validation {va[0]:.3f}")
print(f"best validation:   {best[0]:.3f} at step {best[1]}")
print(f"end of training:   train {tr[-1]:.3f}  validation {va[-1]:.3f}")

# %%
grid = np.linspace(-1, 1, 300)[:, None]
early = MLP([1, 30, 30, 1], act="tanh"); early.W, early.b = best[2]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(np.arange(len(tr)) * 100, tr, label="training", color="#2747D4")
axes[0].plot(np.arange(len(va)) * 100, va, label="validation", color="#C2410C")
axes[0].axvline(best[1], ls=":", color="k", label="best validation")
axes[0].set_yscale("log"); axes[0].set_xlabel("training step"); axes[0].set_ylabel("mean squared error"); axes[0].legend()
axes[1].plot(grid, truth(grid), "--", color="#999999", label="truth")
axes[1].plot(grid, early.forward(grid), color="#17694A", label="stopped early")
axes[1].plot(grid, net.forward(grid), color="#B3261E", label="trained to the end")
axes[1].scatter(Xtr, Ttr, color="#2747D4", zorder=3, label="training points"); axes[1].set_ylim(-1.8, 1.8); axes[1].set_xlabel("x"); axes[1].legend(fontsize=8)
plt.show()

# %% [markdown]
# The training loss keeps falling. If it were your only number, you would believe the network was still improving. The validation loss tells you when it turned from learning the curve to learning the noise. Keeping the weights from the best validation step is early stopping.
#
# Now compare sizes. Same data, same number of steps.

# %%
sizes = [1, 2, 4, 8, 16, 32]
results = [fit(h) for h in sizes]
print("units per layer   train    validation   best validation")
for h, (_, tr_, va_, b_) in zip(sizes, results):
    print(f"{h:9d}        {tr_[-1]:.3f}      {va_[-1]:.3f}         {b_[0]:.3f}")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(sizes, [r[1][-1] for r in results], "o-", label="training", color="#2747D4")
ax.plot(sizes, [r[2][-1] for r in results], "o-", label="validation", color="#C2410C")
ax.set_xscale("log", base=2); ax.set_xlabel("units per hidden layer"); ax.set_ylabel("final mean squared error"); ax.legend(); ax.set_title("Training loss is not the thing to minimize")
plt.show()

# %% [markdown]
# Read the table from the training column first, then from the validation column. They do not agree on which network is best. The noise alone has a mean squared error of about $0.3^2 = 0.09$, so no model can expect a validation loss much below that.
#
# ## Recap
#
# - A hidden layer with a bend rearranges the data so that a straight cut works.
# - Without the bend, all layers multiply into one.
# - The backward pass is the same two lines for every layer, plus an entry-by-entry product for the activation.
# - Check gradients numerically before you trust them.
# - Watch a validation set. The training loss cannot tell you about overfitting.
#
# Next: open the practice notebook and write these pieces yourself.
