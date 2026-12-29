# %% [markdown]
# # Week 8 · Practice: an autograd engine
#
# Six exercises. You start with an empty class and end by training a network with an engine of your own.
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
import random

def close(x, y, tolerance=1e-6):
    return abs(x - y) <= tolerance * max(1.0, abs(x), abs(y))

# %% [markdown]
# ## Exercise 1 · A backward pass by hand
#
# For $L = (x + y) \cdot \tanh(y)$, write `forward_backward(x, y)`, which returns `(L, dL/dx, dL/dy)`. Use plain numbers and one line per step: first the values $p = x + y$ and $t = \tanh(y)$, then the gradients from the end to the start. Note that $y$ is used twice.
#
# <details><summary>Hint</summary>
#
# `dp = t` and `dt = p`, since each input of a product gets the other one. Then `dx = dp`, and `dy` is the sum of two routes: `dp * 1` and `dt * (1 - t * t)`.
#
# </details>

# %%
def forward_backward(x, y):
    ### BEGIN SOLUTION
    p = x + y
    t = math.tanh(y)
    L = p * t
    dp = t
    dt = p
    dx = dp
    dy = dp + dt * (1 - t * t)
    return L, dx, dy
    ### END SOLUTION

# %%
def f(x, y):
    return (x + y) * math.tanh(y)

for x, y in [(1.0, 0.5), (-2.0, 0.3), (0.7, -1.1)]:
    h = 1e-5
    L, dx, dy = forward_backward(x, y)
    assert close(L, f(x, y)), "the forward value is wrong"
    assert close(dx, (f(x + h, y) - f(x - h, y)) / (2 * h)), "dL/dx is wrong"
    assert close(dy, (f(x, y + h) - f(x, y - h)) / (2 * h)), "dL/dy is wrong: did you add both routes?"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Record the graph
#
# Complete the class. `sources` is a tuple of pairs `(input Value, local gradient)`. Write `__add__`, `__mul__`, `__pow__` (with a plain number as exponent) and `tanh`. The conversion of plain numbers is done for you by `wrap`.

# %%
def wrap(x):
    return x if isinstance(x, Value) else Value(float(x))

class Value:
    def __init__(self, number, sources=()):
        self.number = number
        self.grad = 0.0
        self.sources = sources

    def __repr__(self):
        return f"Value({self.number:.4g}, grad {self.grad:.4g})"

    def __add__(self, other):
        other = wrap(other)
        ### BEGIN SOLUTION
        return Value(self.number + other.number, ((self, 1.0), (other, 1.0)))
        ### END SOLUTION

    def __mul__(self, other):
        other = wrap(other)
        ### BEGIN SOLUTION
        return Value(self.number * other.number, ((self, other.number), (other, self.number)))
        ### END SOLUTION

    def __pow__(self, k):
        ### BEGIN SOLUTION
        return Value(self.number ** k, ((self, k * self.number ** (k - 1)),))
        ### END SOLUTION

    def tanh(self):
        ### BEGIN SOLUTION
        t = math.tanh(self.number)
        return Value(t, ((self, 1 - t * t),))
        ### END SOLUTION

    # the rest follows from the four methods above
    __radd__ = __add__
    __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-wrap(other))
    def __rsub__(self, other): return wrap(other) + (-self)
    def __truediv__(self, other): return self * wrap(other) ** -1

# %%
a, b = Value(2.0), Value(-3.0)
total, product, cube, squash = a + b, a * b, a ** 3, b.tanh()
assert (total.number, product.number, cube.number) == (-1.0, -6.0, 8.0), "check the values"
assert [g for _, g in total.sources] == [1.0, 1.0], "both local gradients of a sum are 1"
assert product.sources[0] == (a, -3.0) and product.sources[1] == (b, 2.0), "each input of a product gets the OTHER value"
assert close(cube.sources[0][1], 12.0), "the local gradient of a**3 at 2 is 3 * 2**2"
assert close(squash.sources[0][1], 1 - math.tanh(-3.0) ** 2), "the local gradient of tanh is 1 - tanh squared"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · A valid order
#
# Write `inputs_first(result)`, which returns a list of all Values that `result` depends on, itself included. Each appears once, and after all of its sources.
#
# <details><summary>Hint</summary>
#
# Use an inner function `visit(v)`: return if `v` is in the set `seen`; add it to `seen`; visit every source; and only then append `v` to the list.
#
# </details>

# %%
def inputs_first(result):
    ### BEGIN SOLUTION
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
    ### END SOLUTION

# %%
x = Value(1.5)
u = x * 2
v = u + 1
L = u * v
order = inputs_first(L)
assert len(order) == len(set(order)), "a Value is listed twice"
assert len(order) == 6, f"expected x, 2, u, 1, v and L, that is 6 Values, got {len(order)}"
place = {id(w): i for i, w in enumerate(order)}
for w in order:
    for source, _ in w.sources:
        assert place[id(source)] < place[id(w)], "a Value appears before one of its sources"
assert order[-1] is L, "the result comes last"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Backpropagate, and test it
#
# Write two functions:
#
# - `backpropagate(result)`: set all gradients in the graph to 0, set the gradient of `result` to 1, then pass gradients back in the right order.
# - `gradients_agree(f, numbers)`: return `True` if, for the function `f` of several Values, the engine's gradients match central differences with `h = 1e-5` for every input (use `close(x, y, 1e-5)`).

# %%
def backpropagate(result):
    ### BEGIN SOLUTION
    order = inputs_first(result)
    for v in order:
        v.grad = 0.0
    result.grad = 1.0
    for v in reversed(order):
        for source, local in v.sources:
            source.grad += v.grad * local
    ### END SOLUTION

def gradients_agree(f, numbers):
    ### BEGIN SOLUTION
    values = [Value(n) for n in numbers]
    backpropagate(f(*values))
    h = 1e-5
    for i, v in enumerate(values):
        up, down = list(numbers), list(numbers)
        up[i] += h
        down[i] -= h
        above = f(*[Value(n) for n in up]).number
        below = f(*[Value(n) for n in down]).number
        numeric = (above - below) / (2 * h)
        if not close(v.grad, numeric, 1e-5):
            return False
    return True
    ### END SOLUTION

# %%
a, b, c = Value(2.0), Value(-3.0), Value(4.0)
L = (a * b + c) ** 2
backpropagate(L)
assert (a.grad, b.grad, c.grad) == (12.0, -8.0, -4.0), f"expected 12, -8, -4 and got {a.grad}, {b.grad}, {c.grad}"
backpropagate(L)
assert a.grad == 12.0, "running it twice changed the answer: reset the gradients first"
x = Value(3.0)
backpropagate(x * x + x)
assert x.grad == 7.0, "x is used three times here: gradients must be added"
assert gradients_agree(lambda a, b, c: ((a * b).tanh() + c / a - b) ** 3, [0.7, -0.4, 1.3]) is True
assert gradients_agree(lambda a, b: (a - b) * (a + b) * a, [1.2, 0.5]) is True

def wrong_square(v):                                  # a deliberately wrong local gradient
    return Value(v.number ** 2, ((v, v.number),))

assert gradients_agree(wrong_square, [3.0]) is False, "your test should catch a wrong local gradient"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Add an operation
#
# The **softplus** function, $\text{softplus}(x) = \ln(1 + e^x)$, is a smooth relative of ReLU. Write `softplus(v)` as **one** new operation that creates a single Value (do not build it from exp and log). You need its derivative. Work it out with the chain rule, and you will meet an old friend from week 7.
#
# <details><summary>Hint</summary>
#
# $\frac{d}{dx}\ln(1+e^x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}}$, the sigmoid.
#
# </details>

# %%
def softplus(v):
    ### BEGIN SOLUTION
    slope = 1 / (1 + math.exp(-v.number))
    return Value(math.log(1 + math.exp(v.number)), ((v, slope),))
    ### END SOLUTION

# %%
v = softplus(Value(0.0))
assert close(v.number, math.log(2)), "softplus(0) is ln 2"
assert len(v.sources) == 1 and not v.sources[0][0].sources, "make it a single step"
for n in (-3.0, -0.5, 0.0, 2.0):
    assert gradients_agree(softplus, [n]), f"the local gradient is wrong at {n}"
assert gradients_agree(lambda a, b: softplus(a * b) * a, [0.8, -1.5]), "it should work inside a larger formula"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Train a network
#
# Put your engine to work. The task is XOR on four points. The network has 2 inputs, 3 hidden tanh neurons and 1 tanh output.
#
# The parameters are given as a list `hidden` of three lists `[w1, w2, bias]`, and a list `out` of four Values `[w1, w2, w3, bias]`. Write:
#
# - `predict(hidden, out, x1, x2)`: returns the output Value;
# - `train(hidden, out, data, rate, steps)`: minimizes the **sum** of squared errors, and returns the list of losses as plain numbers, one per step, measured before each update.

# %%
def predict(hidden, out, x1, x2):
    ### BEGIN SOLUTION
    h = [(w1 * x1 + w2 * x2 + b).tanh() for w1, w2, b in hidden]
    z = out[3]
    for w, a in zip(out, h):
        z = z + w * a
    return z.tanh()
    ### END SOLUTION

def train(hidden, out, data, rate, steps):
    ### BEGIN SOLUTION
    params = [p for neuron in hidden for p in neuron] + out
    losses = []
    for _ in range(steps):
        loss = Value(0.0)
        for (x1, x2), target in data:
            loss = loss + (predict(hidden, out, x1, x2) - target) ** 2
        backpropagate(loss)
        for p in params:
            p.number -= rate * p.grad
        losses.append(loss.number)
    return losses
    ### END SOLUTION

# %%
data = [((1.0, 1.0), -1.0), ((-1.0, -1.0), -1.0), ((1.0, -1.0), 1.0), ((-1.0, 1.0), 1.0)]
rnd = random.Random(4)
hidden = [[Value(rnd.gauss(0, 1)) for _ in range(3)] for _ in range(3)]
out = [Value(rnd.gauss(0, 1)) for _ in range(4)]
losses = train(hidden, out, data, rate=0.1, steps=400)
print(f"loss {losses[0]:.3f} -> {losses[-1]:.4f}")
assert len(losses) == 400 and all(isinstance(l, float) for l in losses), "return one plain number per step"
assert losses[-1] < 0.1, "the network should have learned XOR: is every parameter being updated?"
for (x1, x2), target in data:
    y = predict(hidden, out, x1, x2).number
    print(f"  ({x1:+.0f}, {x2:+.0f})  target {target:+.0f}  output {y:+.2f}")
    assert y * target > 0.5, "every point should end up clearly on its own side"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** All weights of a two-layer network start at exactly zero. Follow the gradients backwards by hand. What do the hidden weights receive in the first step, and why is that a problem?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The hidden outputs are $\tanh(0) = 0$, and the output weights are 0. The gradient that reaches a hidden neuron is multiplied by its output weight, which is 0, so all hidden weights receive exactly zero. The output weights receive the error times the hidden outputs, again zero. Only the output bias moves, and nothing else ever will. Starting from equal but non-zero weights is not much better: all hidden neurons get the same gradients and stay copies of each other. That is why weights start at small random numbers.
# <!-- END SOLUTION -->
#
# **B.** Every Value gets created after its sources. How could you use this to find a valid order without the recursive `visit`? Recursive means that a function calls itself.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Give each Value a serial number from a counter when it is created. A Value's serial number is always larger than those of its sources, so sorting the Values of the graph from the largest number to the smallest gives a valid backward order. You still need to find which Values belong to the graph, but that can be done in any order, for example with a loop and a to-do list.
# <!-- END SOLUTION -->
#
# **C.** Our engine stores local gradients during the forward pass. When only predictions are needed, what could be skipped, and what does that save?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** No sources and no local gradients need to be stored, so every intermediate number can be thrown away as soon as the next step has used it. That saves the memory of the whole graph and some computing time. Libraries have a switch for this, and it is one reason why running a model needs much less memory than training it.
# <!-- END SOLUTION -->
