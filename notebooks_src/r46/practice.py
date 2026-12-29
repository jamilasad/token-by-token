# %% [markdown]
# # Research week 46 · Practice: training dynamics
#
# Six exercises. You rebuild the key piece of each experiment and check it against a known answer.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import numpy as np

np.random.seed(0)

# %% [markdown]
# ## Exercise 1 · The smallest solution that fits
#
# When there are more weights than examples, infinitely many weight vectors fit the data. The one with the smallest norm is
#
# $$w = P^\top (P P^\top)^{-1} y$$
#
# for a feature matrix $P$ with one row per example. The small −1 is the **inverse**: the matrix that undoes another one. The box in research week 42 explains it (practice notebook, exercise 5). `np.linalg.solve(A, B)` gives $A^{-1}B$ directly. Write `min_norm_fit(P, y)`. Do not call `lstsq` or `pinv`.

# %%
def min_norm_fit(P, y):
    ### BEGIN SOLUTION
    return P.T @ np.linalg.solve(P @ P.T, y)
    ### END SOLUTION

# %%
r = np.random.default_rng(0)
P, y = r.normal(size=(10, 40)), r.normal(size=10)
w = min_norm_fit(P, y)
assert w.shape == (40,), "one weight per feature"
assert np.allclose(P @ w, y), "it should fit every example exactly"
assert np.allclose(w, np.linalg.lstsq(P, y, rcond=None)[0]), "this is not the smallest-norm solution"
null = r.normal(size=40); null -= P.T @ np.linalg.solve(P @ P.T, P @ null)     # a direction the data cannot see
assert np.allclose(P @ (w + null), y) and np.linalg.norm(w + null) > np.linalg.norm(w), "other solutions should be longer"
print(f"✓ Exercise 1   norm of yours {np.linalg.norm(w):.2f},"
      f" norm of another perfect fit {np.linalg.norm(w + null):.2f}")

# %% [markdown]
# ## Exercise 2 · Find the peak
#
# Write `test_error(p, n, seed, lam)`. Use the data and features prepared below, fit ridge regression with penalty `lam`, and return the mean squared error on the test set:
#
# $$w = (P^\top P + \lambda I)^{-1} P^\top y$$
#
# The −1 is the inverse again, as in exercise 1.
#
# <details><summary>Hint</summary>
#
# `np.linalg.solve(P.T @ P + lam * np.eye(p), P.T @ y)`, then compare `P_test @ w` with `f_test`.
#
# </details>

# %%
def make_problem(p, n, seed, d=5, noise=0.2):
    r = np.random.default_rng(seed)
    w0 = np.ones(d) / np.sqrt(d)
    X, X_test = r.normal(size=(n, d)), r.normal(size=(200, d))
    y = X @ w0 + noise * r.normal(size=n)
    W, b = r.normal(size=(p, d)), r.uniform(-1, 1, p)
    phi = lambda Z: np.maximum(Z @ W.T + b, 0) / np.sqrt(p)
    return phi(X), y, phi(X_test), X_test @ w0

def test_error(p, n, seed, lam):
    P, y, P_test, f_test = make_problem(p, n, seed)
    ### BEGIN SOLUTION
    w = np.linalg.solve(P.T @ P + lam * np.eye(p), P.T @ y)
    return ((P_test @ w - f_test) ** 2).mean()
    ### END SOLUTION

# %%
def sweep(n, lam, sizes):
    return np.array([np.median([test_error(p, n, s, lam) for s in range(20)]) for p in sizes])

sizes = np.array([5, 10, 15, 20, 25, 30, 40, 60, 120])
for n in (15, 30):
    err = sweep(n, 1e-8, sizes)
    print(f"n = {n}", " peak at p =", sizes[err.argmax()], "  errors:", err.round(2))
    assert sizes[err.argmax()] == n, "with almost no penalty the peak should sit at p = n"
strong = sweep(30, 0.05, sizes)
assert strong.max() < 1.5, "a penalty of 0.05 should remove the peak"
print("✓ Exercise 2   the peak moves with the number of examples, and a penalty removes it")

# %% [markdown]
# Pause on one consequence. At `p = 30`, going from 15 to 30 training examples makes the unpenalized model **worse**. Check it: compare `test_error` medians for `p = 30` at both values of `n`.

# %%
at15, at30 = sweep(15, 1e-8, [30])[0], sweep(30, 1e-8, [30])[0]
print(f"p = 30:  test error with 15 examples {at15:.2f},  with 30 examples {at30:.2f}")

# %% [markdown]
# ## Exercise 3 · One gradient step, written as attention
#
# A prompt holds `k` examples: `X` of shape `(k, d)` and `y` of shape `(k,)`. Write two functions that return a prediction for the question `x_new`.
#
# - `gd_predict`: start from `w = 0`, take one gradient step of size `eta` on the loss $\frac{1}{2k}\sum_i (w \cdot x_i - y_i)^2$, and return `w @ x_new`.
# - `attention_predict`: compute a score `x_new @ x_i` for every example, and return `eta` times the average of `score * y_i`. No weight vector allowed.

# %%
def gd_predict(X, y, x_new, eta):
    ### BEGIN SOLUTION
    w = np.zeros(X.shape[1])
    grad = X.T @ (X @ w - y) / len(y)
    w = w - eta * grad
    return w @ x_new
    ### END SOLUTION

def attention_predict(X, y, x_new, eta):
    ### BEGIN SOLUTION
    scores = X @ x_new
    return eta * np.mean(scores * y)
    ### END SOLUTION

# %%
r = np.random.default_rng(1)
for _ in range(20):
    X, x_new = r.normal(size=(8, 4)), r.normal(size=4)
    y = X @ r.normal(size=4)
    a, b = gd_predict(X, y, x_new, 0.7), attention_predict(X, y, x_new, 0.7)
    assert np.isclose(a, b), f"the two must agree exactly: {a:.4f} and {b:.4f}"
X = np.eye(2); y = np.array([2.0, 0.0])
assert np.isclose(gd_predict(X, y, np.array([1.0, 0.0]), 1.0), 1.0), "check the factor 1/k in the gradient"
print("✓ Exercise 3   one gradient step from zero is attention without a softmax")

# %% [markdown]
# ## Exercise 4 · One round of magnitude pruning
#
# Write `prune_round(trained, mask, fraction)`. Among the weights that are still alive (`mask == 1`), remove the `fraction` with the smallest absolute value **in the trained network**. Return a new mask. A weight that is already gone must stay gone.
#
# Then write `rewind(initial, mask)`: the starting point of the next round.

# %%
def prune_round(trained, mask, fraction):
    ### BEGIN SOLUTION
    alive = mask > 0
    n_remove = int(round(fraction * alive.sum()))
    size = np.where(alive, np.abs(trained), np.inf)           # dead weights can never be picked
    order = np.argsort(size, axis=None)[:n_remove]
    new = mask.copy()
    new.flat[order] = 0
    return new
    ### END SOLUTION

def rewind(initial, mask):
    ### BEGIN SOLUTION
    return initial * mask
    ### END SOLUTION

# %%
r = np.random.default_rng(2)
initial, trained = r.normal(size=(20, 10)), r.normal(size=(20, 10))
m0 = np.ones((20, 10))
m1 = prune_round(trained, m0, 0.5)
m2 = prune_round(trained, m1, 0.5)
assert m0.sum() == 200, "do not change the mask you were given"
assert m1.sum() == 100 and m2.sum() == 50, f"each round removes half of the survivors, got {m1.sum()} and {m2.sum()}"
assert ((m1 - m2) >= 0).all(), "a removed weight came back to life"
assert np.abs(trained[m2 == 1]).min() >= np.abs(trained[(m1 == 1) & (m2 == 0)]).max(), "you removed large weights and kept small ones"
start = rewind(initial, m2)
assert np.allclose(start[m2 == 1], initial[m2 == 1]) and np.allclose(start[m2 == 0], 0), "survivors go back to their initial values"
print(f"✓ Exercise 4   after two rounds {100 * m2.mean():.0f}% of the weights are left")

# %% [markdown]
# ## Exercise 5 · Fit a power law with a floor
#
# Real loss curves often follow $L(n) = a\,n^{-b} + c$, where $c$ is a floor: an error that more data cannot remove. For a fixed $c$, the values $\log(L - c)$ are a straight line in $\log n$ (the rules for logarithms of week 4). So try many values of $c$ and keep the best.
#
# Write `fit_with_floor(n, loss)`. For each candidate `c` in `np.linspace(0, 0.999 * loss.min(), 400)`, fit the line with `np.polyfit`, measure the squared error between the fitted curve $a\,n^{-b} + c$ and `loss` **relative to `loss`**, and return the best `(a, b, c)`.

# %%
def fit_with_floor(n, loss):
    ### BEGIN SOLUTION
    best, best_err = None, np.inf
    for c in np.linspace(0, 0.999 * loss.min(), 400):
        slope, intercept = np.polyfit(np.log(n), np.log(loss - c), 1)
        a, b = np.exp(intercept), -slope
        err = (((a * n ** (-b) + c - loss) / loss) ** 2).sum()
        if err < best_err:
            best, best_err = (a, b, c), err
    return best
    ### END SOLUTION

# %%
n = np.array([100, 200, 400, 800, 1600, 3200], dtype=float)
truth = lambda n: 5.0 * n ** -0.5 + 0.2
a, b, c = fit_with_floor(n, truth(n))
print(f"recovered a = {a:.2f}, b = {b:.3f}, c = {c:.3f}   (true values 5, 0.5, 0.2)")
assert abs(b - 0.5) < 0.02 and abs(c - 0.2) < 0.01, "the fit should recover the true exponent and floor on clean data"

slope, intercept = np.polyfit(np.log(n), np.log(truth(n)), 1)
no_floor = np.exp(intercept) * 1e6 ** slope
with_floor = a * 1e6 ** (-b) + c
print(f"loss at one million:  true {truth(1e6):.3f}"
      f"   straight line predicts {no_floor:.3f}   with floor {with_floor:.3f}")
assert abs(with_floor - truth(1e6)) < 0.02 and no_floor < 0.6 * truth(1e6), "check your fit"
print("✓ Exercise 5   the straight line looked fine on the data and promised far too much")

# %% [markdown]
# ## Exercise 6 · How uncertain is the extrapolation?
#
# An **extrapolation** is a prediction outside the range of your data.
#
# Clean data are a luxury. Add 2 percent noise to each measurement and the fitted floor becomes much less certain. Write `extrapolate(n, loss, target, rng, repeats)`: repeat the fit `repeats` times, each time multiplying `loss` by `1 + 0.02 * rng.normal(size=len(n))`, and return an array with the predicted loss at `target` for each repeat.

# %%
def extrapolate(n, loss, target, rng, repeats=40):
    ### BEGIN SOLUTION
    out = []
    for _ in range(repeats):
        noisy = loss * (1 + 0.02 * rng.normal(size=len(n)))
        a, b, c = fit_with_floor(n, noisy)
        out.append(a * target ** (-b) + c)
    return np.array(out)
    ### END SOLUTION

# %%
near = extrapolate(n, truth(n), 6.4e3, np.random.default_rng(0))
far = extrapolate(n, truth(n), 1e6, np.random.default_rng(0))
assert near.shape == (40,) and far.shape == (40,), "return one prediction for each repeat"
rel = lambda v, t: (np.percentile(v, 90) - np.percentile(v, 10)) / t
print(f"2 times beyond the data:    true {truth(6.4e3):.3f}   middle 80%"
      f" of predictions {np.percentile(near, 10):.3f} to {np.percentile(near, 90):.3f}")
print(f"300 times beyond the data:  true {truth(1e6):.3f}   middle 80%"
      f" of predictions {np.percentile(far, 10):.3f} to {np.percentile(far, 90):.3f}")
assert rel(far, truth(1e6)) > 3 * rel(near, truth(6.4e3)), "the far prediction should be much less certain"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A colleague says: "Double descent shows that overfitting is a myth, so we can stop regularizing." What is wrong with that?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The peak is overfitting, at its worst, and it is removed by a small penalty. The second descent relies on a preference for small-norm solutions, which is itself a kind of regularization that comes from the fitting method. And nothing guarantees that a given model size sits far from the peak: adding data can move the peak onto you, as in exercise 2.
# <!-- END SOLUTION -->
#
# **B.** You train for 5,000 steps. Training accuracy is 100 percent since step 200, and test accuracy is at chance. Should you wait for grokking?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Not on faith. Grokking has been shown clearly on small algorithmic data, usually with weight decay and long training. On ordinary data the likelier explanations are too little data, a leak or bug in the split, or a model that memorizes. Cheap checks come first: more data, stronger weight decay, and a look at whether the test loss is moving at all.
# <!-- END SOLUTION -->
#
# **C.** The attention layer in the lesson learned one gradient step on ten examples. What would you need to see before claiming that a large language model does gradient descent in its forward pass?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** At least: predictions that match gradient descent and differ from the alternatives (ridge regression, nearest neighbor, induction heads) on inputs where those disagree; an internal mechanism that carries the intermediate quantities, tested by intervention as in research week 42; and evidence on natural tasks, not only on synthetic regression. Matching error rates alone cannot separate the hypotheses.
# <!-- END SOLUTION -->
