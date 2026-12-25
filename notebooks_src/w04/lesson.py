# %% [markdown]
# # Week 4 · Calculus for learning machines
#
# This notebook rebuilds the lesson in code, one small step per cell. The theme is always the same: nudge the input, see how much the output moves.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Derivatives by shrinking a step
# 2. An experiment: which step size is best, and why the smallest is not
# 3. Partial derivatives, the gradient, and a search for the steepest direction
# 4. The chain rule, on a small chain and on the sigmoid
# 5. A gradient checker that catches a mistake
# 6. A few steps against the gradient: your first learning machine

# %%
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## 1. Rise over run
#
# We ask for the slope of $f(x) = x^2$ at $x = 1$. Take a step of size $h$, divide the rise by the run, and make the step smaller.

# %%
def f(x):
    return x ** 2

x = 1.0
for h in [1.0, 0.5, 0.1, 0.01, 0.001, 0.0001]:
    slope = (f(x + h) - f(x)) / h
    print(f"h = {h:<7}  rise / run = {slope:.6f}")

# %% [markdown]
# The numbers head for 2. The algebra on the lesson page says why: rise over run is exactly $2x + h$, so at $x = 1$ it is $2 + h$. Compare that with each line above.
#
# The same thing as a picture:

# %%
xs = np.linspace(-0.5, 2.6, 200)
fig, ax = plt.subplots(figsize=(5.6, 4))
ax.plot(xs, f(xs), color="#2747D4", lw=2.5, label="f(x) = x²")
for h, color in [(1.5, "#E8C27A"), (1.0, "#D9A036"), (0.5, "#B7791F"), (0.01, "#B3261E")]:
    m = (f(x + h) - f(x)) / h
    ax.plot(xs, f(x) + m * (xs - x), color=color, lw=1.4, label=f"h = {h}: slope {m:.2f}")
ax.scatter([x], [f(x)], color="black", zorder=5)
ax.set_ylim(-1.5, 7); ax.set_xlabel("x"); ax.set_ylabel("height"); ax.legend(fontsize=8)
ax.set_title("The line settles onto the curve")
plt.show()

# %% [markdown]
# ### The derivative is a function
#
# Do the same at many points at once. NumPy lets us pass a whole array of positions. We compare with the formula from the rules: the derivative of $x^3/6 - x$ is $x^2/2 - 1$.

# %%
def slope_at(f, x, h=1e-5):
    """Central difference: step to both sides and divide by the whole distance."""
    return (f(x + h) - f(x - h)) / (2 * h)

def cubic(x):
    return x ** 3 / 6 - x

xs = np.linspace(-4, 4, 200)
measured = slope_at(cubic, xs)
formula = xs ** 2 / 2 - 1
print("largest difference:", np.abs(measured - formula).max())

fig, axes = plt.subplots(2, 1, figsize=(6, 4.6), sharex=True)
axes[0].plot(xs, cubic(xs), color="#2747D4"); axes[0].set_ylabel("height"); axes[0].set_title("A function (top) and its slope (bottom)")
axes[1].plot(xs, formula, color="#E8A0A0", lw=5, label="formula"); axes[1].plot(xs, measured, color="#B3261E", lw=1.2, label="measured")
axes[1].axhline(0, color="#999999", lw=0.8); axes[1].set_ylabel("slope"); axes[1].set_xlabel("x"); axes[1].legend()
plt.show()

# %% [markdown]
# Find the two places where the lower curve crosses zero, and look straight up. The upper curve is level there: a top and a bottom.
#
# ### Checking the rules
#
# You should never have to believe a rule. Here is the product rule on $x^2 e^x$, and a common wrong guess (multiplying the two derivatives).

# %%
def g(x):
    return x ** 2 * np.exp(x)

x = 1.5
print("measured:                ", slope_at(g, x))
print("product rule f'g + fg':  ", 2 * x * np.exp(x) + x ** 2 * np.exp(x))
print("wrong guess f'g':        ", 2 * x * np.exp(x))

# %% [markdown]
# ## 2. How small should the step be?
#
# It seems that smaller must be better. Test it. The function is $e^x$ at $x = 1$, whose slope we know exactly: it equals the height, $e$. For each step size we record how far off two estimates are: the one-sided **forward** difference and the two-sided **central** one.

# %%
true = np.exp(1.0)
hs = 10.0 ** np.arange(-15, 0.1, 0.5)
forward = np.abs((np.exp(1 + hs) - np.exp(1)) / hs - true)
central = np.abs((np.exp(1 + hs) - np.exp(1 - hs)) / (2 * hs) - true)

for h in [1e-1, 1e-2, 1e-3]:
    e1 = abs((np.exp(1 + h) - np.exp(1)) / h - true)
    e2 = abs((np.exp(1 + h) - np.exp(1 - h)) / (2 * h) - true)
    print(f"h = {h:<6} forward error {e1:.1e}   central error {e2:.1e}")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(hs, forward, "o-", ms=4, color="#B7791F", label="forward difference")
ax.plot(hs, central, "o-", ms=4, color="#17694A", label="central difference")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("step size h"); ax.set_ylabel("error of the estimate"); ax.legend()
ax.set_title("The best step is neither the largest nor the smallest")
plt.show()

# %% [markdown]
# Read the graph from right to left.
#
# - **On the right**, the error shrinks as the step shrinks. In the printed lines, a step ten times smaller makes the forward error ten times smaller and the central error a hundred times smaller.
# - **On the left**, the error grows again and becomes ragged. The computer keeps about 16 digits. When $h$ is tiny, the two heights agree in almost all of them, and what remains of their difference is rounding error, divided by a tiny number.
#
# The central difference has its sweet spot near $10^{-5}$. That is why `slope_at` uses that value.
#
# ## 3. Two inputs
#
# The loss from the lesson page, $L(x, y) = x^2 + 3y^2$. Nudge one input at a time and hold the other still.

# %%
def L(p):
    x, y = p
    return x ** 2 + 3 * y ** 2

p = np.array([2.0, 1.0])
h = 1e-5
dx = (L(p + np.array([h, 0])) - L(p - np.array([h, 0]))) / (2 * h)
dy = (L(p + np.array([0, h])) - L(p - np.array([0, h]))) / (2 * h)
print("L at (2, 1):", L(p))
print("nudging x:", dx, "  formula 2x =", 2 * p[0])
print("nudging y:", dy, "  formula 6y =", 6 * p[1])

# %% [markdown]
# Written once for any number of inputs, this is the numerical gradient.

# %%
def numerical_gradient(f, p, h=1e-5):
    """One central difference per input."""
    grad = np.zeros_like(p)
    for i in range(len(p)):
        step = np.zeros_like(p)
        step[i] = h
        grad[i] = (f(p + step) - f(p - step)) / (2 * h)
    return grad

def grad_L(p):
    x, y = p
    return np.array([2 * x, 6 * y])

print("numerical:", numerical_gradient(L, p))
print("analytic: ", grad_L(p))

# %% [markdown]
# ### Which way is steepest?
#
# The claim: the gradient points in the direction of fastest increase. Do not take it on trust. Try 360 directions, take a tiny step of the same length in each, and see which one raises $L$ the most.

# %%
degrees = np.arange(360)
directions = np.stack([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))], axis=1)     # (360, 2) unit vectors
small = 1e-4
rates = np.array([(L(p + small * d) - L(p)) / small for d in directions])

g = grad_L(p)
print("best direction found by search:", degrees[rates.argmax()], "degrees, rate", rates.max().round(3))
print("direction of the gradient:     ", np.degrees(np.arctan2(g[1], g[0])).round(1), "degrees, length", np.linalg.norm(g).round(3))
print("largest gap between the rates and the dot product with the gradient:", np.abs(rates - directions @ g).max().round(4))

fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.plot(degrees, rates, color="#2747D4")
ax.axvline(np.degrees(np.arctan2(g[1], g[0])), color="#B3261E", ls="--", label="direction of the gradient")
ax.axhline(0, color="#999999", lw=0.8); ax.set_xlabel("direction of the step (degrees)"); ax.set_ylabel("rate of change of L"); ax.legend()
ax.set_title("The rate is a cosine curve with its peak on the gradient")
plt.show()

# %% [markdown]
# Three facts in one graph. The peak sits on the gradient. The height of the peak is the length of the gradient. And a quarter turn away from it, the rate is zero: that is the direction of the contour line.
#
# Here is the map, with the gradient drawn at several points. `np.meshgrid` makes the coordinates of a whole grid of points, and `contour` draws lines of equal height.

# %%
gx, gy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 200))
fig, ax = plt.subplots(figsize=(6.4, 4.4))
lines = ax.contour(gx, gy, gx ** 2 + 3 * gy ** 2, levels=[0.5, 2, 4, 7, 11, 16], cmap="viridis")
ax.clabel(lines, fontsize=8)
for q in [np.array([2.0, 1.0]), np.array([-1.5, 0.8]), np.array([0.5, -1.2]), np.array([-2.0, -0.4]), np.array([1.4, 0.0])]:
    ax.quiver(*q, *grad_L(q), angles="xy", scale_units="xy", scale=8, color="#B3261E", width=0.006)
    ax.scatter(*q, color="black", s=16, zorder=5)
ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title("Gradients (drawn at 1/8 of their length) cross contours at right angles")
plt.show()

# %% [markdown]
# ## 4. The chain rule
#
# The chain from the lesson page: $u = 2x - 1$, then $v = u^2$, then $y = 3 - 0.5\,v$. We compute the values going forward, the local slope of each step, and multiply.

# %%
x = 1.5
u = 2 * x - 1
v = u ** 2
y = 3 - 0.5 * v
print("values:       u =", u, "  v =", v, "  y =", y)

du_dx = 2.0
dv_du = 2 * u
dy_dv = -0.5
print("local slopes:", du_dx, dv_du, dy_dv)
print("product:     ", du_dx * dv_du * dy_dv)

def chain(x):
    return 3 - 0.5 * (2 * x - 1) ** 2

print("measured:    ", slope_at(chain, x))

# %% [markdown]
# A derivative is a promise about **small** changes. See how the promise wears off as the nudge grows.

# %%
for nudge in [0.001, 0.01, 0.1, 0.5, 1.0]:
    real = chain(x + nudge) - chain(x)
    print(f"nudge {nudge:<6} predicted {-4 * nudge:8.4f}   real {real:8.4f}   off by {abs(real + 4 * nudge) / abs(real):6.2%}")

# %% [markdown]
# ### The sigmoid
#
# $s(x) = \frac{1}{1 + e^{-x}}$ squashes any number into the range 0 to 1. Split it into $u = 1 + e^{-x}$ and $s = 1/u$. The local slopes are $-e^{-x}$ and $-1/u^2$. The page then simplifies the product to $s(1 - s)$. Check all three versions against each other.

# %%
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

xs = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
u = 1 + np.exp(-xs)
by_chain = (-1 / u ** 2) * (-np.exp(-xs))
s = sigmoid(xs)
short = s * (1 - s)
measured = slope_at(sigmoid, xs)
print("   x     chain    s(1-s)   measured")
for row in zip(xs, by_chain, short, measured):
    print("{:5.1f}  {:.6f}  {:.6f}  {:.6f}".format(*row))

# %% [markdown]
# The slope is largest at 0, where it is 0.25, and nearly gone at 4 and −4. Now put several sigmoids in a chain, feeding the output of each into the next, and multiply the local slopes as we go.

# %%
value, product = 0.5, 1.0
for layer in range(1, 11):
    value = sigmoid(value)
    product = product * value * (1 - value)      # local slope of this step, written with its output
    if layer in (1, 2, 3, 5, 10):
        print(f"after {layer:2d} sigmoids: a nudge at the start is multiplied by {product:.2e}")

# %% [markdown]
# After ten steps almost nothing is left. The first layers of a deep network built like this would receive hardly any signal to learn from. Week 11 is about ways around it.
#
# ## 5. A gradient checker
#
# Formulas written by hand contain mistakes. This function compares a formula with the numerical gradient at a few random points and reports the largest **relative** difference: the size of the gap divided by the size of the gradients. Relative, because a gap of 0.001 is tiny when the gradient is 1,000 and huge when it is 0.001.

# %%
def gradient_check(f, grad, dim, seed=0, points=5):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(points):
        p = rng.normal(size=dim)
        a, n = grad(p), numerical_gradient(f, p)
        gap = np.linalg.norm(a - n) / max(np.linalg.norm(a) + np.linalg.norm(n), 1e-12)
        worst = max(worst, gap)
    return worst

def f2(p):
    x, y = p
    return sigmoid(x * y) + x ** 2 * y

def grad_f2(p):
    x, y = p
    s = sigmoid(x * y)
    return np.array([s * (1 - s) * y + 2 * x * y,        # chain rule: the slope of x*y in x is y
                     s * (1 - s) * x + x ** 2])

def grad_f2_wrong(p):
    x, y = p
    s = sigmoid(x * y)
    return np.array([s * (1 - s) + 2 * x * y,            # forgot to multiply by the inner slope
                     s * (1 - s) * x + x ** 2])

print(f"correct formula: {gradient_check(f2, grad_f2, 2):.1e}")
print(f"wrong formula:   {gradient_check(f2, grad_f2_wrong, 2):.1e}")

# %% [markdown]
# The correct formula agrees to about ten digits. The wrong one is far off at some of the points, much more than rounding error could explain. As a rule of thumb, below $10^{-6}$ is fine and above $10^{-3}$ means there is a bug.
#
# The mistake in `grad_f2_wrong` is the most common one there is: forgetting the inner factor of the chain rule.
#
# ## 6. Walk downhill
#
# The gradient points uphill, so minus the gradient points downhill. Start at $(2, 1)$ and take steps of one tenth of the gradient, by hand first.

# %%
p = np.array([2.0, 1.0])
print("start     ", p, " loss", L(p))
p = p - 0.1 * grad_L(p)
print("one step  ", p, " loss", round(L(p), 4))
p = p - 0.1 * grad_L(p)
print("two steps ", p, " loss", round(L(p), 4))

# %% [markdown]
# Repeat it in a loop and draw the path. We try three step sizes. Guess what the largest will do.

# %%
def walk(step_size, steps=15):
    p = np.array([2.0, 1.0])
    path, losses = [p], [L(p)]
    for _ in range(steps):
        p = p - step_size * grad_L(p)
        path.append(p); losses.append(L(p))
    return np.array(path), losses

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].contour(gx, gy, gx ** 2 + 3 * gy ** 2, levels=[0.1, 0.5, 2, 4, 7, 11, 16], colors="#BBBBBB")
for size, color in [(0.02, "#B7791F"), (0.1, "#17694A"), (0.32, "#B3261E")]:
    path, losses = walk(size)
    axes[0].plot(path[:, 0], path[:, 1], "o-", ms=3.5, lw=1.2, color=color, label=f"step size {size}")
    axes[1].plot(losses, "o-", ms=3.5, color=color, label=f"step size {size}")
    print(f"step size {size:<5} loss after 15 steps: {losses[-1]:.6f}")
axes[0].set_aspect("equal"); axes[0].set_xlabel("x"); axes[0].set_ylabel("y"); axes[0].legend(fontsize=8); axes[0].set_title("Paths on the map")
axes[1].set_xlabel("step"); axes[1].set_ylabel("loss"); axes[1].legend(fontsize=8); axes[1].set_title("Loss")
plt.show()

# %% [markdown]
# The smallest step size creeps. The middle one gets there. The largest jumps back and forth across the valley. Make it a little larger, 0.34, and the walk moves away from the bottom. Choosing this number well is the subject of week 6.
#
# ### A machine that learns one number
#
# Last step. Here are five measurements. We suspect that $y$ is roughly some number $w$ times $x$, and we want the machine to find $w$. The loss is the average squared error:
#
# $$L(w) = \frac{1}{5} \sum_i (w x_i - y_i)^2$$
#
# The chain rule gives the derivative. The outer square contributes $2(w x_i - y_i)$, the inner part contributes $x_i$. Average over the measurements.

# %%
x_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y_data = np.array([2.1, 3.9, 6.2, 7.8, 10.1])

def loss(w):
    return ((w * x_data - y_data) ** 2).mean()

def dloss(w):
    return (2 * (w * x_data - y_data) * x_data).mean()

print("formula:", dloss(0.5), "  measured:", slope_at(loss, 0.5))

w = 0.0
for step in range(8):
    print(f"step {step}: w = {w:.4f}   loss = {loss(w):8.4f}   slope = {dloss(w):8.4f}")
    w = w - 0.03 * dloss(w)

# %% [markdown]
# The machine found that $y$ is about twice $x$. Nobody told it "two". It nudged its one number against the slope of its error until the slope was nearly zero. A language model does this with billions of numbers at once, and with a loss that measures how surprised it was by the next word.
#
# ## Recap
#
# - A derivative is what rise over run settles on as the step shrinks.
# - Central differences are more accurate than forward ones. Steps that are too small drown in rounding error.
# - The gradient holds one partial derivative per input and points in the steepest direction.
# - Along a chain, local slopes multiply.
# - A numerical check catches mistakes in formulas.
# - Stepping against the gradient makes a loss fall.
#
# Next: open the practice notebook and write each of these pieces yourself.
