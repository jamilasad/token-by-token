# %% [markdown]
# # Week 6 · Optimization: gradient descent
#
# This notebook rebuilds the lesson in code, one small step per cell.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Gradient descent on one parameter, and the four things a learning rate can do
# 2. The same rule on a two-dimensional surface
# 3. Fitting a line with the full data set and with mini-batches
# 4. Momentum and Adam by hand, raced against each other in a ravine
#
# Everything is NumPy.

# %%
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)
BLUE, AMBER, GREEN, ROSE = "#2747D4", "#B7791F", "#17694A", "#B3261E"

# %% [markdown]
# ## 1. One parameter
#
# The loss from the lesson page, $L(w) = (w-2)^2 + 1$, and its derivative.

# %%
def loss(w):
    return (w - 2) ** 2 + 1

def slope(w):
    return 2 * (w - 2)

w, lr = -1.0, 0.1
for step in range(1, 6):
    new_w = w - lr * slope(w)
    print(f"step {step}:  w = {w:6.3f}   loss = {loss(w):6.3f}   slope = {slope(w):6.3f}   ->  new w = {new_w:6.3f}")
    w = new_w

# %% [markdown]
# The first three rows match the table on the page. The steps shrink although the learning rate is fixed, because the slope shrinks.
#
# Is the derivative right? Week 4 gave us a check that needs no algebra: nudge the input both ways.

# %%
h = 1e-5
for w in [-1.0, 0.5, 4.0]:
    print(w, slope(w), round((loss(w + h) - loss(w - h)) / (2 * h), 6))

# %% [markdown]
# ### Four learning rates

# %%
def descend_1d(w, lr, steps):
    path = [w]
    for _ in range(steps):
        w = w - lr * slope(w)
        path.append(w)
    return np.array(path)

rates = [0.02, 0.3, 0.9, 1.05]
names = ["too small", "good", "oscillating", "diverging"]
grid = np.linspace(-3.5, 7.5, 200)
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
for ax, lr, name in zip(axes, rates, names):
    path = descend_1d(-1.0, lr, 8)
    ax.plot(grid, loss(grid), color="#999999")
    ax.plot(path, loss(path), "o-", color=AMBER, ms=4, lw=1)
    ax.set_title(f"lr = {lr}: {name}", fontsize=10); ax.set_xlabel("w"); ax.set_ylim(0, 32)
axes[0].set_ylabel("loss"); plt.tight_layout(); plt.show()

# %% [markdown]
# The lesson says each step multiplies the distance from the bottom by $1 - 2\eta$. Check it on the numbers.

# %%
for lr in rates:
    distance = descend_1d(-1.0, lr, 4) - 2
    print(f"lr = {lr:4.2f}   ratios between steps: {distance[1:] / distance[:-1]}   1 - 2 lr = {1 - 2 * lr:5.2f}")

# %% [markdown]
# When the size of that factor passes 1, the method diverges. For this curve that happens at a learning rate of 1.
#
# ## 2. Two parameters
#
# Now the ravine, $L(x, y) = \frac{1}{2}x^2 + 10y^2$, with curvature 1 along $x$ and 20 along $y$. The gradient is a vector and the update rule is the same line of code.

# %%
def ravine(p):
    return 0.5 * p[0] ** 2 + 10 * p[1] ** 2

def ravine_grad(p):
    return np.array([p[0], 20 * p[1]])

def descend(grad, start, lr, steps):
    p = np.array(start, dtype=float)
    path = [p]
    for _ in range(steps):
        p = p - lr * grad(p)
        path.append(p)
    return np.array(path)

path = descend(ravine_grad, [-2.2, 1.3], 0.09, 5)
print(path)

# %% [markdown]
# Read the columns. The second one flips sign every step, shrinking by a factor of 0.8. The first creeps, keeping 91% of its value each time.

# %%
def show_paths(f, paths, title, xlim=(-2.6, 2.6), ylim=(-1.8, 1.8)):
    X, Y = np.meshgrid(np.linspace(*xlim, 160), np.linspace(*ylim, 160))
    Z = f(np.array([X, Y]))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.contour(X, Y, Z, levels=np.quantile(Z, np.linspace(0.02, 0.95, 14)), colors="#BBBBBB", linewidths=0.8)
    for name, path, color in paths:
        ax.plot(path[:, 0], path[:, 1], "o-", ms=3, lw=1.3, color=color, label=name)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title(title); ax.legend(); plt.show()

show_paths(ravine, [("lr = 0.02", descend(ravine_grad, [-2.2, 1.3], 0.02, 40), BLUE),
                    ("lr = 0.09", descend(ravine_grad, [-2.2, 1.3], 0.09, 40), ROSE)], "Plain gradient descent in a ravine, 40 steps")

# %% [markdown]
# Neither rate is good. The small one gets stuck in slow motion along the floor, and the large one wastes its movement bouncing between walls. Try to do better, and you hit the limit $2/20 = 0.1$:

# %%
for lr in [0.095, 0.105]:
    print(f"lr = {lr}: loss after 100 steps = {ravine(descend(ravine_grad, [-2.2, 1.3], lr, 100)[-1]):.3g}")

# %% [markdown]
# ### A saddle point
#
# $L(x, y) = \frac{1}{2}x^2 - \frac{1}{2}y^2 + 0.08y^4$ is flat at the origin, yet the origin is not a minimum.

# %%
def saddle_grad(p):
    return np.array([p[0], -p[1] + 0.32 * p[1] ** 3])

for y0 in [0.0, 1e-6, 0.1]:
    path = descend(saddle_grad, [1.5, y0], 0.1, 400)
    escaped = np.argmax(np.abs(path[:, 1]) > 1) if (np.abs(path[:, 1]) > 1).any() else "never"
    print(f"start y = {y0:g}:  first step with |y| > 1: {escaped},   final point {path[-1]}")

# %% [markdown]
# Exactly on the ridge we stay forever. A nudge of one millionth is enough to escape, though it takes much longer. In practice, noise supplies the nudge.
#
# ## 3. Fitting a line, with all the data and with a handful
#
# Data: 512 points scattered around the line $y = 1.3x + 0.4$. The model predicts $wx + b$ and the loss is the mean squared error. For one point with error $e = wx + b - y$ the loss is $e^2$, and by the chain rule its derivatives are $2ex$ for $w$ and $2e$ for $b$. (Week 7 derives this slowly. Here we care about the optimizer.)

# %%
rng = np.random.default_rng(1)
N = 512
x = rng.uniform(-1.5, 2.0, size=N)
y = 1.3 * x + 0.4 + rng.normal(scale=0.8, size=N)

def mse(p, idx=slice(None)):
    return ((p[0] * x[idx] + p[1] - y[idx]) ** 2).mean()

def mse_grad(p, idx=slice(None)):
    e = p[0] * x[idx] + p[1] - y[idx]
    return np.array([(2 * e * x[idx]).mean(), (2 * e).mean()])

start = np.array([-1.0, 2.0])
exact = mse_grad(start)
print("exact gradient:", exact)
for trial in range(3):
    print("  estimate from 8 random points:", mse_grad(start, rng.integers(0, N, size=8)))

# %% [markdown]
# Each estimate is off, sometimes badly, yet all three agree that $w$ should go up (its gradient is negative). Measure how the error depends on the batch size:

# %%
for B in [1, 4, 16, 64, 256]:
    estimates = np.array([mse_grad(start, rng.integers(0, N, size=B)) for _ in range(2000)])
    error = np.linalg.norm(estimates - exact, axis=1)
    typical = np.sqrt((error ** 2).mean())
    print(f"B = {B:3d}   mean estimate {estimates.mean(axis=0)}   typical error {typical:.3f}   times sqrt(B): {typical * np.sqrt(B):.2f}")

# %% [markdown]
# The mean of the estimates sits at the exact gradient for every batch size, and the error falls like $1/\sqrt{B}$.
#
# Now train. One epoch of mini-batch descent shuffles the data and walks through it in slices.

# %%
def train(B, lr, epochs, seed=0):
    order_rng = np.random.default_rng(seed)
    p, used, seen, curve = start.copy(), 0, [0], [mse(start)]
    for _ in range(epochs):
        order = order_rng.permutation(N)
        for i in range(0, N, B):
            batch = order[i:i + B]
            p = p - lr * mse_grad(p, batch)
            used += len(batch); seen.append(used); curve.append(mse(p))
    return p, np.array(seen), np.array(curve)

runs = {"all 512": train(512, 0.1, 10), "batch of 32": train(32, 0.1, 10), "batch of 1": train(1, 0.02, 10)}
fig, ax = plt.subplots(figsize=(7, 3.8))
for (name, (p, seen, curve)), color in zip(runs.items(), [BLUE, GREEN, AMBER]):
    ax.plot(seen, curve, label=name, color=color, lw=1.3)
    print(f"{name:>12}: w = {p[0]:.3f}, b = {p[1]:.3f}, final loss {curve[-1]:.4f}, steps {len(curve) - 1}")
ax.set_xlabel("examples processed"); ax.set_ylabel("loss on all the data"); ax.set_yscale("log")
ax.set_title("Same amount of data processed, very different progress"); ax.legend(); plt.show()

# %% [markdown]
# The horizontal axis is work done, not steps. After ten passes through the data, full-batch descent has taken 10 steps and mini-batches have taken 160. Small batches win early. The batch-of-1 curve never settles, because its gradient stays noisy even at the bottom.
#
# A cure is to lower the learning rate as training goes on:

# %%
def train_decay(B, lr, epochs, decay):
    order_rng = np.random.default_rng(0)
    p, curve = start.copy(), []
    for epoch in range(epochs):
        for i in np.split(order_rng.permutation(N), N // B):
            p = p - lr * mse_grad(p, i)
            curve.append(mse(p))
        lr *= decay
    return np.array(curve)

best = np.polyfit(x, y, 1)                       # the exact least-squares line, for reference
floor = mse(best)
constant, decayed = train_decay(1, 0.05, 10, 1.0), train_decay(1, 0.05, 10, 0.6)
print("best possible loss:", round(floor, 5))
print("extra loss over the last epoch, constant rate:", round(constant[-N:].mean() - floor, 5))
print("extra loss over the last epoch, decayed rate :", round(decayed[-N:].mean() - floor, 5))

# %% [markdown]
# ## 4. Momentum and Adam, by hand
#
# First see what momentum's velocity does to two streams of gradients: one that always agrees, and one that alternates.

# %%
def velocities(gradients, beta=0.9):
    v, out = 0.0, []
    for g in gradients:
        v = beta * v + g
        out.append(v)
    return np.array(out)

print("always +1     :", velocities(np.ones(60))[[0, 1, 2, 9, 59]], "  limit 1/(1-0.9) = 10")
print("alternating ±1:", velocities(np.resize([1.0, -1.0], 60))[-4:], "  limit 1/(1+0.9) =", round(1 / 1.9, 3))

# %% [markdown]
# Agreement grows to ten times the gradient, and disagreement shrinks to about half. Now both optimizers. Each keeps its memory between steps, so a function that runs the whole loop is the simplest form.

# %%
def momentum(grad, start, lr, steps, beta=0.9):
    p, v = np.array(start, dtype=float), np.zeros(len(start))
    path = [p]
    for _ in range(steps):
        v = beta * v + grad(p)
        p = p - lr * v
        path.append(p)
    return np.array(path)

def adam(grad, start, lr, steps, beta1=0.9, beta2=0.999, eps=1e-8):
    p = np.array(start, dtype=float)
    m, v = np.zeros(len(p)), np.zeros(len(p))
    path = [p]
    for t in range(1, steps + 1):
        g = grad(p)
        m = beta1 * m + (1 - beta1) * g            # running mean of the gradient
        v = beta2 * v + (1 - beta2) * g ** 2       # running mean of its square
        m_hat = m / (1 - beta1 ** t)               # bias correction: both started at zero
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(p)
    return np.array(path)

first = adam(ravine_grad, [-2.2, 1.3], 0.1, 1)
print("gradient at the start:", ravine_grad([-2.2, 1.3]))
print("Adam's first step    :", first[1] - first[0])

# %% [markdown]
# The two gradient components differ by more than a factor of ten. Adam's first step is 0.1, the learning rate, in **both** directions. That is what "its own step size for every parameter" means.

# %%
steps = 100
paths = [("plain, lr 0.09", descend(ravine_grad, [-2.2, 1.3], 0.09, steps), BLUE),
         ("momentum, lr 0.1, beta 0.5", momentum(ravine_grad, [-2.2, 1.3], 0.1, steps, 0.5), AMBER),
         ("Adam, lr 0.1", adam(ravine_grad, [-2.2, 1.3], 0.1, steps), GREEN)]
show_paths(ravine, paths, "Three optimizers in the same ravine")

fig, ax = plt.subplots(figsize=(7, 3.6))
for name, path, color in paths:
    ax.plot([ravine(p) for p in path], label=name, color=color)
ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("loss (log scale)"); ax.set_title("Convergence"); ax.legend(); plt.show()

# %% [markdown]
# On a log scale a straight line means "multiplied by a fixed factor each step". Momentum has by far the steepest line: plain descent is close to its speed limit here, and a modest amount of memory more than triples the slope. Adam starts well and then swings around the bottom, since its steps do not shrink in proportion to the gradient. On this clean, noiseless problem momentum is the better tool.
#
# So what is Adam for? Make the problem badly scaled: measure one parameter in units 1,000 times smaller, and give each optimizer the best learning rate from a list.

# %%
def badly_scaled(p):
    return 0.5 * p[0] ** 2 + 0.5 * (1000 * p[1]) ** 2

def badly_scaled_grad(p):
    return np.array([p[0], 1e6 * p[1]])

rates = 10.0 ** np.arange(-8, 1)
with np.errstate(over="ignore", invalid="ignore"):
    for name, method in [("plain", descend), ("momentum", momentum), ("Adam", adam)]:
        results = [(badly_scaled(method(badly_scaled_grad, [1.7, -0.6], lr, 500)[-1]), lr) for lr in rates]
        results = [r for r in results if np.isfinite(r[0])]
        final, lr = min(results)
        print(f"{name:>9}: best final loss {final:10.3g}   at lr = {lr:g}")

# %% [markdown]
# Plain descent and momentum need a tiny rate to survive the steep parameter, and then the gentle one hardly moves in 500 steps. Adam does not care about the units. Real networks have parameters at many scales, which is why Adam and its relatives are the usual starting point.
#
# ## Recap
#
# - Step against the gradient. The learning rate is limited by the sharpest curvature: above $2/a$ you diverge.
# - A mini-batch gradient is right on average, with an error like $1/\sqrt{B}$, and gives many more steps for the same work.
# - Momentum amplifies agreement and damps alternation.
# - Adam divides by the typical gradient size, so every parameter moves by about the learning rate.
#
# Next: open the practice notebook and write the optimizers yourself.
