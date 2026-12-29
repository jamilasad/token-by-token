# %% [markdown]
# # Week 4 · Practice: derivatives and gradients
#
# Eight exercises. The numerical derivative you write in the first one becomes your judge for all the others.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - For the formulas, work on paper first. Then type the result.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## Exercise 1 · Two numerical derivatives
#
# Write `forward(f, x, h)`, which steps to the right only, and `central(f, x, h)`, which steps to both sides.
#
# <details><summary>Hint</summary>
#
# Rise divided by run. For the central version the run is the whole distance between the two points, $2h$.
#
# </details>

# %%
def forward(f, x, h):
    ### BEGIN SOLUTION
    return (f(x + h) - f(x)) / h
    ### END SOLUTION

def central(f, x, h):
    ### BEGIN SOLUTION
    return (f(x + h) - f(x - h)) / (2 * h)
    ### END SOLUTION

# %%
square = lambda x: x ** 2
assert np.isclose(forward(square, 3.0, 0.1), 6.1), "for x² the forward difference is exactly 2x + h, here 6.1"
assert np.isclose(central(square, 3.0, 0.1), 6.0), "for x² the central difference is exactly 2x. Did you divide by 2h?"
cube = lambda x: x ** 3
assert abs(central(cube, 2.0, 1e-3) - 12) < abs(forward(cube, 2.0, 1e-3) - 12) / 1000, "the central version should be far more accurate here"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Use the rules
#
# Find these derivatives on paper and write them as Python functions. `np.exp(x)` is $e^x$.
#
# | Function | Write its derivative as |
# |---|---|
# | $a(x) = 5x^3 - 4x + 7$ | `da(x)` |
# | $b(x) = x\,e^x$ | `db(x)` |
# | $c(x) = 1/x$, for $x \neq 0$ | `dc(x)` |
#
# <details><summary>Hint</summary>
#
# The second needs the product rule: the derivative of $x$ is 1. For the third, write $1/x$ as $x^{-1}$ and use the power rule with $n = -1$.
#
# </details>

# %%
def da(x):
    ### BEGIN SOLUTION
    return 15 * x ** 2 - 4
    ### END SOLUTION

def db(x):
    ### BEGIN SOLUTION
    return np.exp(x) + x * np.exp(x)
    ### END SOLUTION

def dc(x):
    ### BEGIN SOLUTION
    return -1 / x ** 2
    ### END SOLUTION

# %%
checks = [("a", lambda x: 5 * x ** 3 - 4 * x + 7, da), ("b", lambda x: x * np.exp(x), db), ("c", lambda x: 1 / x, dc)]
for name, f, df in checks:
    for x in [0.5, 1.0, 2.5]:
        measured = central(f, x, 1e-5)
        assert np.isclose(df(x), measured, rtol=1e-6), f"d{name}({x}): you got {df(x):.5f}, the measured slope is {measured:.5f}"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The chain rule, one factor at a time
#
# Let $u = 0.3x + 1$, $\;v = u^3$, $\;y = e^{-v}$.
#
# Write `chain_slopes(x)`. It returns four numbers: the local slopes $\frac{du}{dx}$, $\frac{dv}{du}$, $\frac{dy}{dv}$ at this `x`, and the total $\frac{dy}{dx}$.
#
# <details><summary>Hint</summary>
#
# First compute `u` and `v`: the local slopes depend on them. The slope of $e^{-v}$ with respect to $v$ is $-e^{-v}$.
#
# </details>

# %%
def chain_slopes(x):
    ### BEGIN SOLUTION
    u = 0.3 * x + 1
    v = u ** 3
    du_dx = 0.3
    dv_du = 3 * u ** 2
    dy_dv = -np.exp(-v)
    return du_dx, dv_du, dy_dv, du_dx * dv_du * dy_dv
    ### END SOLUTION

# %%
y_of = lambda x: np.exp(-(0.3 * x + 1) ** 3)
for x in [-1.0, 0.0, 0.7]:
    du, dv, dy, total = chain_slopes(x)
    u = 0.3 * x + 1
    assert np.isclose(du, 0.3), "du/dx should be 0.3 everywhere"
    assert np.isclose(dv, central(lambda t: t ** 3, u, 1e-5)), "dv/du should be evaluated at u, not at x"
    assert np.isclose(dy, central(lambda t: np.exp(-t), u ** 3, 1e-5)), "dy/dv is the slope of exp(-v), evaluated at v. Check the sign"
    assert np.isclose(total, central(y_of, x, 1e-5)), "the total should be the product of the three local slopes"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Numerical gradient
#
# Write `numerical_gradient(f, p, h=1e-5)` for a function `f` that takes an array `p` of any length and returns one number. Use one central difference per input. `p` must not be changed.
#
# <details><summary>Hint</summary>
#
# Loop over `range(len(p))`. In each pass build a `step` of zeros with `h` at position `i`, and use `p + step` and `p - step`.
#
# </details>

# %%
def numerical_gradient(f, p, h=1e-5):
    ### BEGIN SOLUTION
    grad = np.zeros(len(p))
    for i in range(len(p)):
        step = np.zeros(len(p))
        step[i] = h
        grad[i] = (f(p + step) - f(p - step)) / (2 * h)
    return grad
    ### END SOLUTION

# %%
p = np.array([2.0, 1.0])
assert np.allclose(numerical_gradient(lambda p: p[0] ** 2 + 3 * p[1] ** 2, p), [4, 6]), "the gradient of x² + 3y² at (2, 1) is (4, 6)"
assert np.array_equal(p, [2.0, 1.0]), "p was changed: build a new array for the step"
q = np.arange(1.0, 6.0)
assert np.allclose(numerical_gradient(lambda p: (p ** 2).sum(), q), 2 * q), "should work for any number of inputs"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Gradient of a two-variable function
#
# Let $f(x, y) = x^2 y + s(2x - y)$, where $s$ is the sigmoid. Find both partial derivatives on paper, using $s' = s(1 - s)$ and the chain rule, and write `grad_f(p)`.
#
# Do not call `numerical_gradient` inside it. That is what the check is for.
#
# <details><summary>Hint</summary>
#
# Let $u = 2x - y$. The slope of $u$ is 2 with respect to $x$ and $-1$ with respect to $y$. Each partial derivative has one term from $x^2 y$ and one from the sigmoid.
#
# </details>

# %%
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def f(p):
    x, y = p
    return x ** 2 * y + sigmoid(2 * x - y)

def grad_f(p):
    x, y = p
    ### BEGIN SOLUTION
    s = sigmoid(2 * x - y)
    ds = s * (1 - s)
    return np.array([2 * x * y + 2 * ds, x ** 2 - ds])
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
for _ in range(5):
    p = rng.normal(size=2)
    a, n = grad_f(p), numerical_gradient(f, p)
    assert np.isclose(a[0], n[0]), f"partial derivative in x at {p}: you got {a[0]:.5f}, measured {n[0]:.5f}. Did you multiply by the inner slope 2?"
    assert np.isclose(a[1], n[1]), f"partial derivative in y at {p}: you got {a[1]:.5f}, measured {n[1]:.5f}. The inner slope is -1"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Find the bug
#
# Below are gradients that three colleagues wrote for $g(p) = \sum_i (p_i - i)^2$ with $i = 0, 1, 2, \dots$ Only one is right. Write `check(f, grad, p)`, which returns the relative gap
#
# $$\frac{\lVert a - n \rVert}{\lVert a \rVert + \lVert n \rVert}$$
#
# between the analytic gradient $a$ and the numerical gradient $n$ at the point `p`. Then set `correct` to the name of the right one: `"ana"`, `"ben"` or `"cai"`.
#
# <details><summary>Hint</summary>
#
# `np.linalg.norm` gives the length. Call `check` for all three and look for the one that is around $10^{-6}$ or smaller.
#
# </details>

# %%
def g(p):
    return ((p - np.arange(len(p))) ** 2).sum()

colleagues = {
    "ana": lambda p: 2 * p - np.arange(len(p)),
    "ben": lambda p: 2 * (p - np.arange(len(p))),
    "cai": lambda p: 2 * np.abs(p - np.arange(len(p))),
}

def check(f, grad, p):
    ### BEGIN SOLUTION
    a, n = grad(p), numerical_gradient(f, p)
    return np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n))
    ### END SOLUTION

p = np.array([3.0, 0.0, 5.0, 1.0])
### BEGIN SOLUTION
for name, grad in colleagues.items():
    print(f"{name}: {check(g, grad, p):.1e}")
correct = "ben"
### END SOLUTION

# %%
assert np.isclose(check(lambda p: p[0] ** 2, lambda p: np.array([4 * p[0]]), np.array([1.0])), 1 / 3), "for a = 4 and n = 2 the result should be 2 / 6"
assert check(g, colleagues[correct], p) < 1e-6, f"{correct}'s gradient does not match the numerical one"
q = np.array([5.0, 5.0, 5.0, 5.0])
print("cai at another point:", f"{check(g, colleagues['cai'], q):.1e}")
print("✓ Exercise 6")

# %% [markdown]
# Look at the last printed number. At `q`, where every $p_i$ is larger than $i$, Cai's wrong gradient passes the check, because the absolute value makes no difference there. Always check at several random points.
#
# ## Exercise 7 · Learn two numbers
#
# An open task. The data below was made with $y = w x + b$ plus some noise, for a secret $w$ and $b$. Write
#
# - `loss(p)`: the mean squared error (the average of the squared misses) of the predictions $w x + b$, where `p` holds `[w, b]`,
# - `grad_loss(p)`: its gradient, from the chain rule,
# - `learn(steps, step_size)`: start at `[0, 0]`, repeatedly step against the gradient, and return the final `p`.
#
# Then choose `steps` and `step_size` so that the loss ends up below 0.05.
#
# <details><summary>Hint</summary>
#
# Let `error = w * x + b - y`. The loss is `(error ** 2).mean()`. The slope of the error is $x$ with respect to $w$ and 1 with respect to $b$, so the partial derivatives are `(2 * error * x).mean()` and `(2 * error).mean()`. If the loss grows, the step size is too large. If it barely moves, it is too small or you need more steps.
#
# </details>

# %%
rng = np.random.default_rng(7)
x = np.linspace(-2, 3, 40)
y = 1.7 * x - 0.8 + 0.2 * rng.normal(size=40)

def loss(p):
    w, b = p
    ### BEGIN SOLUTION
    return ((w * x + b - y) ** 2).mean()
    ### END SOLUTION

def grad_loss(p):
    w, b = p
    ### BEGIN SOLUTION
    error = w * x + b - y
    return np.array([(2 * error * x).mean(), (2 * error).mean()])
    ### END SOLUTION

def learn(steps, step_size):
    p = np.zeros(2)
    ### BEGIN SOLUTION
    for _ in range(steps):
        p = p - step_size * grad_loss(p)
    return p
    ### END SOLUTION

### BEGIN SOLUTION
steps, step_size = 200, 0.1
### END SOLUTION

# %%
for q in [np.array([0.0, 0.0]), np.array([1.0, -2.0])]:
    assert np.allclose(grad_loss(q), numerical_gradient(loss, q), atol=1e-6), f"your gradient at {q} does not match the numerical one"
p = learn(steps, step_size)
print("learned w and b:", p, "  loss:", round(loss(p), 4))
assert np.isfinite(p).all(), "the numbers blew up: use a smaller step size"
assert loss(p) < 0.05, "the loss is still above 0.05: more steps, or another step size"
assert abs(p[0] - 1.7) < 0.1 and abs(p[1] + 0.8) < 0.1, "w should be close to 1.7 and b close to -0.8"
print("✓ Exercise 7")

# %% [markdown]
# You have trained a model. It has two parameters, and everything you did here is done in the same way for the models in the rest of the course.
#
# ## Exercise 8 · Make a straight line
#
# Many measurements follow a curve of the form $y = a \cdot x^{-b}$. The curve is bent, so $a$ and $b$ are hard to see. Take the logarithm of both sides. A product becomes a sum, and the power comes to the front:
#
# $$\log y = \log a - b \cdot \log x$$
#
# So $\log y$ against $\log x$ is a **straight line**. Its slope is $-b$. Week 25 finds the laws of large models in this way. Write
#
# - `to_line(x, y)`: returns the two arrays $\log x$ and $\log y$, with `np.log`,
# - `power_law(x, y)`: returns `a` and `b`. Take the slope of the line from the first point to the last one: rise divided by run.
#
# <details><summary>Hint</summary>
#
# The slope is `(ly[-1] - ly[0]) / (lx[-1] - lx[0])`, and `b` is minus this slope. At the first point, $\log a = \log y + b \cdot \log x$. `np.exp` is the way back from $\log a$ to $a$.
#
# </details>

# %%
def to_line(x, y):
    ### BEGIN SOLUTION
    return np.log(x), np.log(y)
    ### END SOLUTION

def power_law(x, y):
    lx, ly = to_line(x, y)
    ### BEGIN SOLUTION
    slope = (ly[-1] - ly[0]) / (lx[-1] - lx[0])
    b = -slope
    a = np.exp(ly[0] + b * lx[0])
    return a, b
    ### END SOLUTION

# %%
x = np.array([2.0, 4.0, 8.0, 16.0, 32.0])
y = 3 * x ** -0.5
lx, ly = to_line(x, y)
print("steps of y:    ", np.diff(y).round(3))
print("steps of log y:", np.diff(ly).round(3))
assert np.allclose(np.diff(ly) / np.diff(lx), -0.5), "every piece of the line should have the slope -0.5"
a, b = power_law(x, y)
assert np.isclose(a, 3) and np.isclose(b, 0.5), f"a should be 3 and b 0.5, got {a} and {b}"
a, b = power_law(x, 10 * x ** -1.2)
assert np.isclose(a, 10) and np.isclose(b, 1.2), f"a should be 10 and b 1.2, got {a} and {b}"
print("✓ Exercise 8")

# %% [markdown]
# **Notice:** the steps of `y` get smaller and smaller. The steps of `log y` are all the same, so the points lie on a straight line. `np.diff` gives the differences between neighbors.
#
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A model has a million parameters and one run takes a second. How long does one numerical gradient take? What does that say about its use?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** With central differences it takes two runs per parameter, so two million seconds, which is about 23 days, for a single gradient. Training needs many thousands of gradients. So numerical gradients are for checking formulas on tiny examples, and training uses the chain rule (backpropagation, week 8).
# <!-- END SOLUTION -->
#
# **B.** At some point the gradient of a loss is exactly zero. Must this be the best possible setting?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** No. Zero gradient means level ground in every direction: it could be the lowest point, a low point that is not the lowest, the top of a hill, or a saddle, which goes up one way and down another. Stepping against the gradient stops moving at any of them.
# <!-- END SOLUTION -->
#
# **C.** Why must a very long chain of functions, each with local slopes around 0.5, be hard to train?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The slope from the start to the end is the product of all the local slopes. With 20 steps it is about $0.5^{20}$, one millionth. Changing the early steps then has almost no effect on the output, so their gradient is close to zero and they hardly learn. With local slopes well above 1 the opposite happens, and the gradient explodes.
# <!-- END SOLUTION -->
