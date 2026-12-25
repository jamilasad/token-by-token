# %% [markdown]
# # Week 10 · PyTorch fundamentals
#
# Last week you built a network from NumPy arrays and derived every gradient. This notebook does the same work in PyTorch and checks, number by number, that the two agree.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Tensors: shape, dtype, device, and the broadcasting trap
# 2. Autograd on the lesson's example, checked by hand
# 3. A PyTorch gradient against a hand-derived one
# 4. A model as an `nn.Module`
# 5. A `Dataset`, a `DataLoader` and the full training loop with validation
# 6. Saving and loading

# %%
import io
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

_ = torch.manual_seed(0)

# %% [markdown]
# ## 1. Tensors

# %%
a = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
k = torch.arange(6).reshape(2, 3)
print("a:", a.shape, a.dtype, a.device)
print("k:", k.shape, k.dtype)
print("sum over rows:   ", a.sum(dim=0))
print("sum over columns:", a.sum(dim=1))
print("matrix product a @ a.T:\n", a @ a.T)

# %% [markdown]
# `dim` in PyTorch is what NumPy calls `axis`. The integers became `int64` and the decimals `float32`. NumPy uses 64-bit floats by default, and that difference causes one of the first errors everyone meets:

# %%
from_numpy = torch.from_numpy(np.array([1.0, 2.0, 3.0]))
print("dtype from NumPy:", from_numpy.dtype)
try:
    a @ from_numpy
except RuntimeError as e:
    print("RuntimeError:", e)
print("after .float():", a @ from_numpy.float())

# %% [markdown]
# ### The broadcasting trap
#
# Here predictions and targets are exactly equal, so the loss should be 0. The shapes differ by one missing dimension.

# %%
target = torch.tensor([1., 2., 3., 4.])              # shape (4,)
pred = target.clone().reshape(4, 1)                  # shape (4, 1), a perfect prediction
wrong = (pred - target) ** 2
print("shape of the difference:", tuple(wrong.shape), "  'loss':", wrong.mean().item())
print("with matching shapes, loss:", ((pred - target.reshape(4, 1)) ** 2).mean().item())

# %% [markdown]
# No error was raised. Print both shapes once before you train anything.
#
# ### Devices
#
# This cell picks the fastest device available. The rest of the notebook stays on the CPU, which is fine for models this small.

# %%
best = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("found a usable device:", best in ("cuda", "mps", "cpu"))
x_on_device = torch.ones(3).to("cpu")                # replace "cpu" by best to move it
print(x_on_device.device)

# %% [markdown]
# ## 2. Autograd
#
# The example from the lesson page: `w = [1.5, -0.5]`, `x = [2, 3]`, `b = 1`, target 1.

# %%
x = torch.tensor([2.0, 3.0])
w = torch.tensor([1.5, -0.5], requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

pred = (w * x).sum() + b
loss = (pred - 1.0) ** 2
print("prediction", pred.item(), "  loss", loss.item())
print("the loss remembers how it was made:", loss.grad_fn)

loss.backward()
print("w.grad =", w.grad, "  b.grad =", b.grad)

# %% [markdown]
# By hand: the error is 1.5, so $\partial L/\partial \text{pred} = 3$. Then $\partial L/\partial w = 3 \cdot x = [6, 9]$ and $\partial L/\partial b = 3$.
#
# Now run a second backward pass without clearing.

# %%
loss = ((w * x).sum() + b - 1.0) ** 2                # a fresh forward pass builds a fresh graph
loss.backward()
print("after a second backward:", w.grad, b.grad)

w.grad = None                                        # this is what optimizer.zero_grad() does
b.grad = None
((w * x).sum() + b - 1.0).pow(2).backward()
print("cleared first:          ", w.grad, b.grad)

# %% [markdown]
# Inside `torch.no_grad()` nothing is recorded, so there is no graph to go back through.

# %%
with torch.no_grad():
    p = (w * x).sum() + b
print("requires_grad inside no_grad:", p.requires_grad, "  grad_fn:", p.grad_fn)

# %% [markdown]
# ## 3. Your formulas against PyTorch
#
# In week 9 you derived the backward pass of a network with one hidden ReLU layer. Here are the same formulas, next to autograd on the same numbers.

# %%
rng = np.random.default_rng(0)
X_np, T_np = rng.normal(size=(16, 3)), rng.normal(size=(16, 1))
W1, b1 = rng.normal(size=(3, 5)), rng.normal(size=5)
W2, b2 = rng.normal(size=(5, 1)), rng.normal(size=1)

# by hand, in NumPy
Z = X_np @ W1 + b1
A = np.maximum(0, Z)
Y = A @ W2 + b2
dY = 2 * (Y - T_np) / len(X_np)
dZ = (dY @ W2.T) * (Z > 0)
hand = {"W1": X_np.T @ dZ, "b1": dZ.sum(0), "W2": A.T @ dY, "b2": dY.sum(0)}

# by autograd
P = {n: torch.tensor(v, requires_grad=True) for n, v in {"W1": W1, "b1": b1, "W2": W2, "b2": b2}.items()}
Xt, Tt = torch.tensor(X_np), torch.tensor(T_np)
loss = ((torch.relu(Xt @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"] - Tt) ** 2).mean()
loss.backward()

for n in P:
    print(f"{n}: shape {str(tuple(P[n].shape)):8s} largest difference {np.abs(P[n].grad.numpy() - hand[n]).max():.1e}")

# %% [markdown]
# They agree to the limits of 64-bit arithmetic. From now on you write only the forward pass.
#
# ## 4. A model as a module

# %%
class MLP(nn.Module):
    def __init__(self, d_in, hidden, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, d_out)

    def forward(self, x):                            # x: (batch, d_in)
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        return self.fc3(h)                           # raw scores, no sigmoid

model = MLP(2, 24, 1)
print(model)
for name, p in model.named_parameters():
    print(f"{name:11s} {str(tuple(p.shape)):10s} {p.numel()}")
print("total:", sum(p.numel() for p in model.parameters()))

# %% [markdown]
# Check the total: $2 \cdot 24 + 24 = 72$, then $24 \cdot 24 + 24 = 600$, then $24 + 1 = 25$. Note that `fc1.weight` is `(24, 2)`: outputs first. The layer computes `x @ weight.T + bias`:

# %%
x = torch.randn(4, 2)
print(torch.allclose(model.fc1(x), x @ model.fc1.weight.T + model.fc1.bias))

# %% [markdown]
# ### A trap: layers in a plain list

# %%
class Broken(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]                  # a plain list hides them

class Works(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))     # registered

for cls in (Broken, Works):
    print(cls.__name__, "parameters found:", sum(p.numel() for p in cls().parameters()))

# %% [markdown]
# ## 5. Data: Dataset and DataLoader
#
# The two spirals from last week. A `Dataset` needs a length and a way to fetch item `i`.

# %%
class SpiralDataset(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.t = (torch.arange(n) % 2).float().unsqueeze(1)                # (n, 1) labels 0 or 1
        u = torch.rand(n, 1, generator=g) * 0.95 + 0.05
        angle = u * 2.6 * torch.pi + self.t * torch.pi
        self.x = 2 * torch.cat([u * torch.cos(angle), u * torch.sin(angle)], dim=1)
        self.x += 0.05 * torch.randn(n, 2, generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.t[i]

train_set, val_set = SpiralDataset(300, seed=0), SpiralDataset(200, seed=1)
print("examples:", len(train_set), "  one example:", train_set[0])

train_loader = DataLoader(train_set, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0))
val_loader = DataLoader(val_set, batch_size=64)
print("batches per epoch:", len(train_loader))
print("batch shapes:", [tuple(x.shape) for x, t in train_loader])

# %% [markdown]
# 300 rows in batches of 64 give four full batches and one of 44. What does shuffling do? Here are the first six indices of three epochs, with and without it.

# %%
ids = torch.arange(12)
for shuffle in (False, True):
    loader = DataLoader(ids, batch_size=6, shuffle=shuffle, generator=torch.Generator().manual_seed(3))
    print("shuffle =", shuffle, " first batch of three epochs:", [next(iter(loader)).tolist() for _ in range(3)])

# %% [markdown]
# ## 6. The training loop
#
# The loss is `BCEWithLogitsLoss`, which takes raw scores. Evaluation gets its own function: it switches to `eval` mode, turns off recording, and switches back.

# %%
loss_fn = nn.BCEWithLogitsLoss()

def evaluate(model, loader):
    model.eval()
    total, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, t in loader:
            z = model(x)
            total += loss_fn(z, t).item() * len(x)          # undo the mean, so that a small last batch counts fairly
            correct += ((z > 0) == (t > 0.5)).sum().item()
            n += len(x)
    model.train()
    return total / n, correct / n

def train(model, optimizer, epochs):
    history = []
    for epoch in range(epochs):
        for x, t in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), t)
            loss.backward()
            optimizer.step()
        history.append((evaluate(model, train_loader)[0], evaluate(model, val_loader)[0]))
    return history

torch.manual_seed(0)
model = MLP(2, 24, 1)
print("before training: loss %.3f, accuracy %.2f" % evaluate(model, val_loader))
adam_history = train(model, torch.optim.Adam(model.parameters(), lr=0.01), epochs=80)
print("after training:  loss %.3f, accuracy %.2f" % evaluate(model, val_loader))

# %% [markdown]
# Swap the optimizer by changing one line. Same model, same starting weights, same data:

# %%
torch.manual_seed(0)
sgd_model = MLP(2, 24, 1)
sgd_history = train(sgd_model, torch.optim.SGD(sgd_model.parameters(), lr=0.5), epochs=80)

gx, gy = torch.meshgrid(torch.linspace(-2.4, 2.4, 120), torch.linspace(-2.4, 2.4, 120), indexing="xy")
with torch.no_grad():
    p = torch.sigmoid(model(torch.stack([gx.ravel(), gy.ravel()], dim=1))).reshape(gx.shape)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
for h, name, c in [(adam_history, "Adam, lr 0.01", "#2747D4"), (sgd_history, "SGD, lr 0.5", "#C2410C")]:
    axes[0].plot([a for a, _ in h], color=c, label=name + ", training")
    axes[0].plot([b for _, b in h], color=c, ls="--", label=name + ", validation")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(fontsize=8)
axes[1].contourf(gx, gy, p, levels=np.linspace(0, 1, 11), cmap="RdBu", alpha=0.7)
axes[1].scatter(*val_set.x.T, c=val_set.t[:, 0], cmap="RdBu", edgecolors="k", linewidths=0.4, s=14)
axes[1].set_title("Adam model on validation points")
plt.show()

# %% [markdown]
# Each optimizer has its own sensible learning rate, so this is a comparison of two settings and not a verdict on two methods. The spikes in the SGD curve come from a learning rate close to the largest one that works: now and then a step overshoots, and training has to recover.
#
# ### What happens without `zero_grad`?
#
# The lesson figure showed it on a straight line. Here it is on the spiral, with SGD.

# %%
def run(clear):
    torch.manual_seed(0)
    m = MLP(2, 24, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    losses = []
    for epoch in range(80):
        for x, t in train_loader:
            if clear:
                opt.zero_grad()
            loss = loss_fn(m(x), t)
            loss.backward()
            opt.step()
            losses.append(loss.item())
    return losses

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(run(True), color="#17694A", label="with zero_grad")
ax.plot(run(False), color="#B3261E", label="without")
ax.axhline(np.log(2), ls=":", color="#777777", label="guessing 50/50")
ax.set_xlabel("step"); ax.set_ylabel("batch loss"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# This is a sneaky bug. At first the collected gradients act like extra momentum and the loss even falls faster. Then the push keeps growing, the weights are thrown far away, and the model ends up no better than guessing. There is no error message at any point. When a loss starts well and then falls apart, look for a missing `zero_grad`.
#
# ### A sanity test for any new model
#
# Before a long run, check that the model can memorize one tiny batch. If it cannot, there is a bug.

# %%
torch.manual_seed(0)
m = MLP(2, 24, 1)
opt = torch.optim.Adam(m.parameters(), lr=0.01)
x8, t8 = train_set.x[:8], train_set.t[:8]
for step in range(301):
    opt.zero_grad()
    loss = loss_fn(m(x8), t8)
    loss.backward()
    opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}  loss on the 8 examples: {loss.item():.4f}")

# %% [markdown]
# ## 7. Save and load
#
# The state dict is a dictionary of names and tensors. We write it to a buffer in memory here, so that the notebook leaves no files behind. With a file name such as `"model.pt"` in place of the buffer, the calls are the same.

# %%
buffer = io.BytesIO()
torch.save(model.state_dict(), buffer)
print("saved", buffer.getbuffer().nbytes, "bytes with keys", list(model.state_dict())[:3], "...")

buffer.seek(0)
restored = MLP(2, 24, 1)                                         # same architecture, different random weights
print("before loading, same outputs:", torch.allclose(restored(val_set.x), model(val_set.x)))
restored.load_state_dict(torch.load(buffer, weights_only=True))
print("after loading,  same outputs:", torch.allclose(restored(val_set.x), model(val_set.x)))

# %% [markdown]
# Loading into a model with other sizes fails with a clear message, which is what you want:

# %%
buffer.seek(0)
try:
    MLP(2, 16, 1).load_state_dict(torch.load(buffer, weights_only=True))
except RuntimeError as e:
    print(str(e).split("\n")[1].strip()[:150])

# %% [markdown]
# ## Recap
#
# - Check shape, dtype and device first when something fails.
# - `backward()` adds to `.grad`. Clear it once per step.
# - Autograd gives the same numbers as your week 9 formulas.
# - A module registers its layers; a plain list hides them.
# - The loop: zero, forward, loss, backward, step. Evaluate with `eval()` and `no_grad()`.
# - Save the state dict, and build the same model before you load it.
#
# Next: open the practice notebook and write these pieces yourself.
