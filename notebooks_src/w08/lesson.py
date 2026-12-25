# %% [markdown]
# # Week 8 · Backpropagation: build an autograd engine
#
# This notebook builds, in plain Python, a program that finds the gradient of any formula made of simple steps. Then it trains a small network with it.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. The backward pass by hand, for one small formula
# 2. A `Value` class that records how each number was made
# 3. `backpropagate`, about fifteen lines
# 4. Two bugs, on purpose: overwriting gradients, and visiting in the wrong order
# 5. The full engine, with every operation tested numerically
# 6. Neurons, layers and a small network, trained on the pattern that defeated one neuron in week 7
#
# NumPy and matplotlib are used only for data and pictures. The engine uses neither.

# %%
import math
import random
import time
import numpy as np
import matplotlib.pyplot as plt

BLUE, AMBER, GREEN, ROSE = "#2747D4", "#B7791F", "#17694A", "#B3261E"

# %% [markdown]
# ## 1. By hand
#
# The formula from the lesson page: $L = (a \cdot b + c)^2$ with $a=2$, $b=-3$, $c=4$. Forward first, naming each step.

# %%
a, b, c = 2.0, -3.0, 4.0
q = a * b
s = q + c
L = s ** 2
print("q =", q, "  s =", s, "  L =", L)

# %% [markdown]
# Now backwards. Each line is "the gradient that arrived, times the local gradient".

# %%
dL = 1.0                # dL/dL
ds = dL * 2 * s         # the square: local gradient 2s
dq = ds * 1.0           # the sum: local gradient 1
dc = ds * 1.0
da = dq * b             # the product: the other input
db = dq * a
print("dL/da =", da, "  dL/db =", db, "  dL/dc =", dc)

# %% [markdown]
# Check with nudges, as in week 4. We will use this function all week.

# %%
def nudge_gradients(f, inputs, h=1e-5):
    """Numerical gradient of f(*inputs), one input at a time."""
    grads = []
    for i in range(len(inputs)):
        up, down = list(inputs), list(inputs)
        up[i] += h
        down[i] -= h
        grads.append((f(*up) - f(*down)) / (2 * h))
    return grads

print([round(g, 6) for g in nudge_gradients(lambda a, b, c: (a * b + c) ** 2, [2.0, -3.0, 4.0])])

# %% [markdown]
# ## 2. A number that remembers where it came from
#
# We want Python to write down the graph while it computes. A `Value` wraps a number. When two Values are added or multiplied, the result stores its **sources**: each input, paired with the local gradient towards it.

# %%
class Value:
    def __init__(self, number, sources=(), label=""):
        self.number = number
        self.grad = 0.0
        self.sources = sources          # pairs: (input Value, local gradient)
        self.label = label

    def __repr__(self):
        return f"Value({self.label or 'unnamed'}: {self.number:.4g}, grad {self.grad:.4g})"

    def __add__(self, other):
        return Value(self.number + other.number, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        return Value(self.number * other.number, ((self, other.number), (other, self.number)))

a, b, c = Value(2.0, label="a"), Value(-3.0, label="b"), Value(4.0, label="c")
s = a * b + c
s.label = "s"
L = s * s
L.label = "L"
print(L)
print("made from:", L.sources)

# %% [markdown]
# `L` knows that it came from `s` (twice, since we wrote the square as `s * s`), and that the local gradient is −2 each time. Each source knows its own sources, so the whole graph can be reached from `L`. Let us walk it and print it.

# %%
def show(v, depth=0, local=None):
    arrow = "" if local is None else f"   (local gradient {local:g})"
    print("    " * depth + f"{v.label or '·'} = {v.number:g}{arrow}")
    for source, local in v.sources:
        show(source, depth + 1, local)

show(L)

# %% [markdown]
# `s` is printed twice, because it is used twice. In memory there is only one `s`. Keep that in mind: it is about to matter.
#
# ## 3. The backward pass
#
# First the order. To list a Value: list its sources first, then the Value itself, and skip anything already listed.

# %%
def inputs_first(result):
    order, seen = [], set()

    def visit(v):
        if v in seen:
            return
        seen.add(v)
        for source, _ in v.sources:
            visit(source)
        order.append(v)

    visit(result)
    return order

print([v.label or f"{v.number:g}" for v in inputs_first(L)])

# %% [markdown]
# Every Value comes after everything it was made from, and `s` appears once. (The unnamed −6 is `a * b`.) Reverse this list and every Value comes *after all of its users*, which is the order we need.

# %%
def backpropagate(result):
    order = inputs_first(result)
    for v in order:
        v.grad = 0.0
    result.grad = 1.0
    for v in reversed(order):
        for source, local in v.sources:
            source.grad += v.grad * local

backpropagate(L)
print(a, b, c, s, sep="\n")

# %% [markdown]
# 12, −8 and −4, the numbers we found by hand. The last line of the function is the chain rule, and the rest is bookkeeping.
#
# ## 4. Two bugs, on purpose
#
# **Bug 1: overwrite instead of add.** Take $L = a \cdot b + a$ at $a=3$, $b=2$. The right answer for $a$ is $b + 1 = 3$.

# %%
def backpropagate_overwriting(result):
    order = inputs_first(result)
    result.grad = 1.0
    for v in reversed(order):
        for source, local in v.sources:
            source.grad = v.grad * local          # the bug: = where += should be

for method in (backpropagate_overwriting, backpropagate):
    a, b = Value(3.0), Value(2.0)
    method(a * b + a)
    print(f"{method.__name__:>26}: dL/da = {a.grad}")
print("                   nudging:", round(nudge_gradients(lambda a, b: a * b + a, [3.0, 2.0])[0], 6))

# %% [markdown]
# **Bug 2: a wrong order.** Take $u = 2x$, $v = u + 1$, $L = u v$ at $x = 1.5$. We process the boxes in an order we choose.

# %%
def run_in_order(names):
    x = Value(1.5, label="x")
    u = x * Value(2.0, label="two")
    v = u + Value(1.0, label="one")
    L = u * v
    boxes = {"L": L, "u": u, "v": v}
    L.grad = 1.0
    for name in names:
        for source, local in boxes[name].sources:
            source.grad += boxes[name].grad * local
    return x.grad, u.grad

print("L, v, u  ->  dL/dx, dL/du =", run_in_order(["L", "v", "u"]))
print("L, u, v  ->  dL/dx, dL/du =", run_in_order(["L", "u", "v"]))
print("nudging  ->  dL/dx        =", round(nudge_gradients(lambda x: 2 * x * (2 * x + 1), [1.5])[0], 6))

# %% [markdown]
# In the second run `u` ends with the right gradient, but it had already passed an incomplete one on to `x`. No error message appeared in either case. That is why gradient code needs numerical tests.
#
# ## 5. The full engine
#
# We add what is missing: powers, tanh, ReLU, exp and log, plus convenience. Subtraction and division need no new calculus, since $x - y = x + (-1)\,y$ and $x / y = x \cdot y^{-1}$. The function `wrap` lets us mix Values with plain numbers.

# %%
def wrap(x):
    return x if isinstance(x, Value) else Value(float(x))

class Value:
    __slots__ = ("number", "grad", "sources")          # saves memory: we will create many of these

    def __init__(self, number, sources=()):
        self.number = number
        self.grad = 0.0
        self.sources = sources

    def __repr__(self):
        return f"Value({self.number:.4g}, grad {self.grad:.4g})"

    def __add__(self, other):
        other = wrap(other)
        return Value(self.number + other.number, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        other = wrap(other)
        return Value(self.number * other.number, ((self, other.number), (other, self.number)))

    def __pow__(self, k):                              # k is a plain number
        return Value(self.number ** k, ((self, k * self.number ** (k - 1)),))

    def tanh(self):
        t = math.tanh(self.number)
        return Value(t, ((self, 1.0 - t * t),))

    def relu(self):
        return Value(max(0.0, self.number), ((self, 1.0 if self.number > 0 else 0.0),))

    def exp(self):
        e = math.exp(self.number)
        return Value(e, ((self, e),))

    def log(self):
        return Value(math.log(self.number), ((self, 1.0 / self.number),))

    def __neg__(self):          return self * -1.0
    def __sub__(self, other):   return self + (-wrap(other))
    def __truediv__(self, o):   return self * wrap(o) ** -1
    __radd__ = __add__                                  # 2 + v  arrives here as  v + 2
    __rmul__ = __mul__
    def __rsub__(self, other):  return wrap(other) - self
    def __rtruediv__(self, o):  return wrap(o) / self

x = Value(3.0)
y = 2 * x + 1 / x - 5
backpropagate(y)
print(y, x, "  by hand: 2 - 1/9 =", round(2 - 1 / 9, 4))

# %% [markdown]
# ### Test everything
#
# For each formula: gradients from the engine, gradients from nudging, on random inputs. A short list of formulas covers every operation.

# %%
def worst_disagreement(f, how_many_inputs, trials=20, seed=0):
    rnd = random.Random(seed)
    worst = 0.0
    for _ in range(trials):
        numbers = [rnd.uniform(0.2, 2.0) for _ in range(how_many_inputs)]
        values = [Value(n) for n in numbers]
        backpropagate(f(*values))
        numeric = nudge_gradients(lambda *n: f(*[Value(v) for v in n]).number, numbers)
        worst = max([worst] + [abs(v.grad - g) for v, g in zip(values, numeric)])
    return worst

tests = {
    "add, subtract":   (lambda a, b: a + b - 3 * a, 2),
    "multiply, reuse": (lambda a, b: a * b * a + b, 2),
    "divide":          (lambda a, b: a / b + 1 / a, 2),
    "power":           (lambda a: a ** 3 - a ** -2, 1),
    "tanh":            (lambda a, b: (a * b - 1).tanh(), 2),
    "relu":            (lambda a, b: (a - 0.9 * b).relu() * a, 2),
    "exp and log":     (lambda a, b: (a * b).exp().log() + a.log(), 2),
    "all together":    (lambda a, b, c: ((a * b).tanh() + (c - a).exp()) ** 2 / (b + c), 3),
}
for name, (f, k) in tests.items():
    print(f"{name:>16}: largest difference {worst_disagreement(f, k):.1e}")

# %% [markdown]
# All tiny, and what remains is the error of the nudge, not of the engine.
#
# ## 6. Week 7 again, with no calculus
#
# Logistic regression on one email with 3 links, labeled spam. In week 7 you derived that the gradient for the weight is $(p - y)\,x$. The engine knows nothing about sigmoids or cross-entropy, only their pieces.

# %%
w, b = Value(0.4), Value(-1.0)
x, y = 3.0, 1.0
p = 1 / (1 + (-(w * x + b)).exp())
loss = -(y * p.log() + (1 - y) * (1 - p).log())
backpropagate(loss)
print("engine :", w.grad, b.grad)
print("formula:", (p.number - y) * x, p.number - y)
print("Values in the graph:", len(inputs_first(loss)))

# %% [markdown]
# ## 7. Neurons, layers, networks
#
# A neuron is a list of weights and a bias. A layer is a list of neurons. A network is a list of layers. Functions are enough for that; there is no need for more classes.

# %%
def make_layer(n_inputs, n_neurons, rnd):
    """One list of parameters per neuron: its weights, followed by its bias."""
    return [[Value(rnd.gauss(0, 0.5)) for _ in range(n_inputs)] + [Value(0.0)] for _ in range(n_neurons)]

def run_layer(layer, inputs):
    outputs = []
    for *weights, bias in layer:
        z = bias
        for w, x in zip(weights, inputs):
            z = z + w * x
        outputs.append(z.tanh())
    return outputs

def make_network(sizes, seed):
    rnd = random.Random(seed)
    return [make_layer(n_in, n_out, rnd) for n_in, n_out in zip(sizes, sizes[1:])]

def run_network(network, inputs):
    for layer in network:
        inputs = run_layer(layer, inputs)
    return inputs

def parameters(network):
    return [p for layer in network for neuron in layer for p in neuron]

net = make_network([2, 4, 1], seed=1)
print("parameters:", len(parameters(net)), "= 4 x (2 + 1) + 1 x (4 + 1)")
print("output for [1, -1]:", run_network(net, [1.0, -1.0]))

# %% [markdown]
# The data: four clouds in opposite corners, targets +1 and −1. One neuron could not do this in week 7.

# %%
rng = np.random.default_rng(0)
centers = [([1.2, 1.2], 1), ([-1.2, -1.2], 1), ([1.2, -1.2], -1), ([-1.2, 1.2], -1)]
points = np.vstack([np.array(c) + 0.35 * rng.normal(size=(8, 2)) for c, _ in centers])
targets = np.repeat([t for _, t in centers], 8)

def mean_squared_error(network):
    total = 0.0
    for (x1, x2), t in zip(points.tolist(), targets.tolist()):
        output, = run_network(network, [x1, x2])
        total = total + (output - t) ** 2
    return total / len(targets)

loss = mean_squared_error(net)
print("loss:", loss, "  Values in one graph:", len(inputs_first(loss)))

# %% [markdown]
# Before training, one more check: the engine's gradients for a few weights of the network against nudges.

# %%
backpropagate(loss)
for i in [0, 5, 12, 16]:
    p = parameters(net)[i]
    engine, keep, h = p.grad, p.number, 1e-5
    p.number = keep + h; up = mean_squared_error(net).number
    p.number = keep - h; down = mean_squared_error(net).number
    p.number = keep
    print(f"parameter {i:2d}: engine {engine:+.6f}   nudge {(up - down) / (2 * h):+.6f}")

# %%
def train(sizes, seed, rate=0.2, steps=150):
    network, curve = make_network(sizes, seed), []
    for step in range(steps):
        loss = mean_squared_error(network)       # forward: builds a fresh graph
        backpropagate(loss)                      # backward: fills in every .grad
        for p in parameters(network):            # update: week 6
            p.number -= rate * p.grad
        curve.append(loss.number)
    return network, curve

start = time.time()
net, curve = train([2, 4, 1], seed=1)
lone, lone_curve = train([2, 1], seed=1)
print(f"trained both in {time.time() - start:.1f} s")
print(f"four hidden neurons: loss {curve[0]:.3f} -> {curve[-1]:.3f}")
print(f"one neuron alone   : loss {lone_curve[0]:.3f} -> {lone_curve[-1]:.3f}")

# %%
def picture(network, ax, title):
    side = np.linspace(-2.4, 2.4, 33)
    out = [[run_network(network, [u, v])[0].number for u in side] for v in side]
    ax.contourf(side, side, out, levels=np.linspace(-1, 1, 11), cmap="coolwarm_r", alpha=0.5)
    ax.contour(side, side, out, levels=[0], colors="black")
    ax.scatter(points[:, 0], points[:, 1], c=[BLUE if t > 0 else ROSE for t in targets], s=18)
    ax.set_title(title, fontsize=10); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_aspect("equal")

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
axes[0].plot(curve, color=GREEN, label="four hidden neurons"); axes[0].plot(lone_curve, color=ROSE, label="one neuron")
axes[0].set_xlabel("step"); axes[0].set_ylabel("mean squared error"); axes[0].set_title("Loss", fontsize=10); axes[0].legend()
picture(lone, axes[1], "one neuron"); picture(net, axes[2], "2 inputs, 4 hidden, 1 output")
plt.tight_layout(); plt.show()

# %% [markdown]
# The lone neuron is stuck. The network bends its boundary around the corners, and nobody derived its gradient. The engine did.
#
# ### What did the hidden neurons learn?
#
# Each hidden neuron is a soft line in the plane, as in week 7. Draw the line where its output crosses zero.

# %%
fig, ax = plt.subplots(figsize=(4.6, 4.4))
picture(net, ax, "Lines drawn by the hidden neurons")
u = np.array([-2.4, 2.4])
for i, (w1, w2, b) in enumerate(net[0]):
    ax.plot(u, -(w1.number * u + b.number) / w2.number, ls="--", lw=1.2, label=f"hidden {i + 1}")
ax.set_xlim(-2.4, 2.4); ax.set_ylim(-2.4, 2.4); ax.legend(fontsize=7, loc="upper center", ncol=2); plt.show()

# %% [markdown]
# ### One pass for all gradients
#
# The point from the start of the lesson page, measured. How long does the engine take for all 17 gradients, compared with one forward run, and compared with nudging?

# %%
def seconds(job, repeat=20):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter(); job(); best = min(best, time.perf_counter() - t0)
    return best

graph = mean_squared_error(net)
forward, backward = seconds(lambda: mean_squared_error(net)), seconds(lambda: backpropagate(graph))
print(f"backward pass / forward pass: {backward / forward:.1f}")
print(f"nudging {len(parameters(net))} parameters needs {2 * len(parameters(net))} forward passes")

# %% [markdown]
# The ratio varies from machine to machine, but it stays a small number, and it does **not** grow with the number of parameters. For a model with a billion parameters nudging would need two billion runs. This is the fact that makes training large networks possible.
#
# ## Recap
#
# - Compute in small steps, and store each input with its local gradient.
# - Go through the graph with users before the things they use, and add `grad * local` to each source.
# - Test with nudges. Overwriting and wrong order fail silently.
# - Neurons, layers and networks are formulas, so the engine trains them all.
#
# Next: open the practice notebook and write the engine from an empty class.
