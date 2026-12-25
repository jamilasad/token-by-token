# %% [markdown]
# # Week 6 · Practice: gradient descent
#
# Six exercises. By the end you will have written every optimizer from the lesson yourself.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## Exercise 1 · The basic loop
#
# Write `descend(grad, start, lr, steps)`. `grad(p)` returns the gradient at point `p` as an array. Return an array of shape `(steps + 1, number of parameters)` holding every point visited, starting with `start`.
#
# <details><summary>Hint</summary>
#
# Write `p = p - lr * grad(p)` and not `p -= lr * grad(p)`. The second form changes the array in place, so every entry you stored in the list would be the same, final point.
#
# </details>

# %%
def descend(grad, start, lr, steps):
    ### BEGIN SOLUTION
    p = np.array(start, dtype=float)
    path = [p]
    for _ in range(steps):
        p = p - lr * grad(p)
        path.append(p)
    return np.array(path)
    ### END SOLUTION

# %%
def bowl_grad(p):
    return 2 * (p - np.array([2.0]))

path = descend(bowl_grad, [-1.0], 0.1, 3)
assert path.shape == (4, 1), f"expected shape (4, 1), got {path.shape}"
assert np.allclose(path[:, 0], [-1.0, -0.4, 0.08, 0.464]), "compare with the table on the lesson page"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Where is the cliff?
#
# For $L(w) = \frac{1}{2} a w^2$ the gradient is $aw$. Write `largest_stable_rate(a)`, which finds the largest learning rate that does not diverge **by experiment**, without using the formula. Use bisection: keep a rate `low` that is stable and a rate `high` that is not, test the middle, and replace one of them. Start with `low = 0` and `high = 100`, and do 40 halvings. Call a rate stable if, starting from $w = 1$, the size of $w$ after 200 steps is at most 1.
#
# <details><summary>Hint</summary>
#
# Inside the loop: `mid = (low + high) / 2`, run 200 steps of `w = w - mid * a * w`, then set `low = mid` if `abs(w) <= 1`, else `high = mid`. Very large numbers are harmless here: Python floats become `inf` in a multiplication.
#
# </details>

# %%
def largest_stable_rate(a):
    ### BEGIN SOLUTION
    low, high = 0.0, 100.0
    for _ in range(40):
        mid = (low + high) / 2
        w = 1.0
        for _ in range(200):
            w = w * (1 - mid * a)
        if abs(w) <= 1:
            low = mid
        else:
            high = mid
    return low
    ### END SOLUTION

# %%
for a in [0.5, 2.0, 20.0]:
    r = largest_stable_rate(a)
    print(f"curvature {a:4}: largest stable rate {r:.4f}   2 / a = {2 / a:.4f}")
    assert np.isclose(r, 2 / a, rtol=1e-3), "the cliff should be at 2 / a"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Mini-batches
#
# Fit $y \approx wx + b$ by mini-batch gradient descent on the mean squared error. For a batch, with errors $e = wx + b - y$, the gradient is `[mean(2 * e * x), mean(2 * e)]`.
#
# Write `fit_line(x, y, B, lr, epochs, rng)`. In each epoch, shuffle the indices with `rng.permutation(len(x))` and go through them in slices of `B`. Start from `w = b = 0`. Return the array `[w, b]`.

# %%
def fit_line(x, y, B, lr, epochs, rng):
    ### BEGIN SOLUTION
    p = np.zeros(2)
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x), B):
            idx = order[i:i + B]
            e = p[0] * x[idx] + p[1] - y[idx]
            p = p - lr * np.array([(2 * e * x[idx]).mean(), (2 * e).mean()])
    return p
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
x = rng.uniform(-1, 2, size=300)
y = -0.7 * x + 1.5 + rng.normal(scale=0.3, size=300)
best = np.polyfit(x, y, 1)
full = fit_line(x, y, 300, 0.2, 200, np.random.default_rng(1))
mini = fit_line(x, y, 20, 0.05, 20, np.random.default_rng(1))
print("exact:", best, "  full batch:", full, "  mini-batch:", mini)
assert np.allclose(full, best, atol=1e-3), "full-batch descent should reach the least-squares line"
assert np.allclose(mini, best, atol=0.06), "mini-batch descent should land close to it"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Momentum
#
# Write `momentum(grad, start, lr, steps, beta)` with the update from the lesson: $v \leftarrow \beta v + \nabla L$, then $w \leftarrow w - \eta v$. Return the path, as in exercise 1.

# %%
def momentum(grad, start, lr, steps, beta=0.9):
    ### BEGIN SOLUTION
    p = np.array(start, dtype=float)
    v = np.zeros_like(p)
    path = [p]
    for _ in range(steps):
        v = beta * v + grad(p)
        p = p - lr * v
        path.append(p)
    return np.array(path)
    ### END SOLUTION

# %%
def ravine(p):
    return 0.5 * p[0] ** 2 + 10 * p[1] ** 2

def ravine_grad(p):
    return np.array([p[0], 20 * p[1]])

assert np.allclose(momentum(ravine_grad, [1, 1], 0.05, 20, beta=0.0), descend(ravine_grad, [1, 1], 0.05, 20)), "with beta = 0 momentum is plain descent"
hill = momentum(lambda p: np.ones(1), [0.0], 1.0, 3, beta=0.9)
assert np.allclose(hill[:, 0], [0, -1, -2.9, -5.61]), "with a constant gradient of 1 the steps should be 1, 1.9, 2.71"
plain, fast = ravine(descend(ravine_grad, [-2.2, 1.3], 0.02, 80)[-1]), ravine(momentum(ravine_grad, [-2.2, 1.3], 0.02, 80, 0.8)[-1])
assert fast < plain / 100, "momentum should be far ahead in the ravine at the same rate"
print(f"✓ Exercise 4   loss after 80 steps: plain {plain:.2g}, momentum {fast:.2g}")

# %% [markdown]
# ## Exercise 5 · Adam
#
# Write `adam(grad, start, lr, steps, correct=True)` with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. When `correct` is `False`, skip the bias correction. Return the path.
#
# <details><summary>Hint</summary>
#
# Count steps from 1, not 0: at `t = 0` the correction would divide by $1 - \beta^0 = 0$.
#
# </details>

# %%
def adam(grad, start, lr, steps, correct=True):
    ### BEGIN SOLUTION
    p = np.array(start, dtype=float)
    m, v = np.zeros_like(p), np.zeros_like(p)
    path = [p]
    for t in range(1, steps + 1):
        g = grad(p)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        m_hat = m / (1 - 0.9 ** t) if correct else m
        v_hat = v / (1 - 0.999 ** t) if correct else v
        p = p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        path.append(p)
    return np.array(path)
    ### END SOLUTION

# %%
one = adam(ravine_grad, [-2.2, 1.3], 0.1, 1)
assert np.allclose(one[1] - one[0], [0.1, -0.1]), "the first step should be one learning rate in every coordinate"
raw = adam(ravine_grad, [-2.2, 1.3], 0.1, 1, correct=False)
assert np.allclose(np.abs(raw[1] - raw[0]), 0.1 * 0.1 / np.sqrt(0.001), rtol=1e-3), "without correction the first step should be about 3.16 times larger"
steady = adam(lambda p: np.array([1e-3, 1e3]), [0.0, 0.0], 0.01, 50)
assert np.allclose(steady[-1], [-0.5, -0.5], rtol=1e-3), "with constant gradients, scale should not matter"
assert ravine(adam(ravine_grad, [-2.2, 1.3], 0.1, 300)[-1]) < 1e-3, "Adam should reach the bottom of the ravine"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Tune before you compare
#
# A small open task. A claim like "optimizer A beats optimizer B" means little unless both were tuned. Write `best_run(method, loss, grad, start, steps, rates)` that tries every learning rate and returns `(final_loss, rate)` for the best one, ignoring runs that ended in `inf` or `nan`.
#
# The check then compares the three methods on a **valley with a bend**, $L(x, y) = (1 - x)^2 + 20\,(y - x^2)^2$, whose lowest point is at $(1, 1)$. You also write its gradient.
#
# <details><summary>Hint for the gradient</summary>
#
# Let $u = y - x^2$. Then $\partial L/\partial y = 40u$. For $x$ use the chain rule: $\partial u / \partial x = -2x$, so $\partial L/\partial x = -2(1-x) + 40u \cdot (-2x)$.
#
# </details>

# %%
def bend(p):
    return (1 - p[0]) ** 2 + 20 * (p[1] - p[0] ** 2) ** 2

def bend_grad(p):
    ### BEGIN SOLUTION
    u = p[1] - p[0] ** 2
    return np.array([-2 * (1 - p[0]) - 80 * u * p[0], 40 * u])
    ### END SOLUTION

def best_run(method, loss, grad, start, steps, rates):
    ### BEGIN SOLUTION
    results = []
    for lr in rates:
        with np.errstate(all="ignore"):
            final = loss(method(grad, start, lr, steps)[-1])
        if np.isfinite(final):
            results.append((final, lr))
    return min(results)
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
for _ in range(5):
    p, h = rng.normal(size=2), 1e-5
    numeric = [(bend(p + d) - bend(p - d)) / (2 * h) for d in h * np.eye(2)]
    assert np.allclose(bend_grad(p), numeric, rtol=1e-4, atol=1e-6), "your gradient disagrees with finite differences"
rates = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
table = {m.__name__: best_run(m, bend, bend_grad, [-1.0, 1.5], 400, rates) for m in (descend, momentum, adam)}
for name, (final, lr) in table.items():
    print(f"{name:>9}: loss {final:.2e} at lr {lr:g}")
assert all(np.isfinite(v[0]) for v in table.values()), "drop runs that ended in inf or nan"
assert table["momentum"][0] < table["descend"][0], "tuned momentum should beat tuned plain descent here"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Two teammates train the same model. One uses batches of 32 and the other batches of 1,024, with the same learning rate and the same number of epochs. Who takes more steps, whose gradients are more accurate, and who do you expect to be further along after one epoch, early in training?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Batches of 32 give 32 times as many steps per epoch. The gradients from 1,024 are more accurate, with an error about $\sqrt{32} \approx 5.7$ times smaller. Early in training a rough direction is enough, so the many cheap steps usually win. The large batch could compensate with a larger learning rate, since its direction can be trusted more, up to the limit set by curvature.
# <!-- END SOLUTION -->
#
# **B.** Your loss curve is perfectly flat from the first step. Name two different causes and one quick test that separates them.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The learning rate may be far too small, or the gradient may be zero or not reach the parameters (a bug, a flat region or a saddle). Print the size of the gradient at the first step. If it is a healthy number, raise the learning rate by factors of ten. If it is zero, the rate is not the problem.
# <!-- END SOLUTION -->
#
# **C.** Adam divides by the typical gradient size, so a parameter with tiny gradients moves as far as one with huge gradients. When could that be a bad thing?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** When the tiny gradient is tiny because the parameter is already right, or because it hardly matters. Near a minimum all gradients become small, and plain descent slows down by itself, while Adam keeps taking steps of about the learning rate as long as recent gradients agree. That is why it can circle the bottom, and why the learning rate is usually lowered during training.
# <!-- END SOLUTION -->
