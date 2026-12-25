# %% [markdown]
# # Week 7 · Practice: one neuron
#
# Six exercises. You will derive, check and train both kinds of neuron.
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
# ## Exercise 1 · Forward
#
# Write `neuron(X, w, b, activation)`. `X` has one example per row, `w` one weight per column. `activation` is `"none"` or `"sigmoid"`. Return one output per example.

# %%
def neuron(X, w, b, activation="none"):
    ### BEGIN SOLUTION
    z = X @ w + b
    if activation == "sigmoid":
        return 1 / (1 + np.exp(-z))
    return z
    ### END SOLUTION

# %%
X = np.array([[1.0, 3.0], [0.0, 0.0]])
w, b = np.array([2.0, -1.0]), 0.5
assert neuron(X, w, b).shape == (2,), "one output per row of X"
assert np.allclose(neuron(X, w, b), [-0.5, 0.5]), "check the weighted sum and the bias"
assert np.allclose(neuron(X, w, 0.0, "sigmoid"), [0.26894, 0.5], atol=1e-4), "check the sigmoid"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · The gradient of the MSE
#
# For $\hat{y} = Xw + b$ with any number of inputs, write `mse_and_grad(X, y, w, b)` returning `(loss, gw, gb)`, where `gw` has the shape of `w`. The check compares you with finite differences.
#
# <details><summary>Hint</summary>
#
# Compute the vector of errors `e` first. The sum over examples of error times input, for every column at once, is `X.T @ e`.
#
# </details>

# %%
def mse_and_grad(X, y, w, b):
    ### BEGIN SOLUTION
    e = X @ w + b - y
    n = len(y)
    return (e ** 2).mean(), 2 * X.T @ e / n, 2 * e.mean()
    ### END SOLUTION

# %%
def numeric(loss, w, b, h=1e-5):
    """Finite-difference gradients of loss(w, b)."""
    gw = np.array([(loss(w + d, b) - loss(w - d, b)) / (2 * h) for d in h * np.eye(len(w))])
    return gw, (loss(w, b + h) - loss(w, b - h)) / (2 * h)

rng = np.random.default_rng(0)
X, y, w, b = rng.normal(size=(20, 3)), rng.normal(size=20), rng.normal(size=3), 0.3
loss, gw, gb = mse_and_grad(X, y, w, b)
nw, nb = numeric(lambda w, b: mse_and_grad(X, y, w, b)[0], w, b)
assert np.shape(gw) == (3,), "gw needs one entry per weight"
assert np.allclose(gw, nw, atol=1e-6), f"gw {gw} but nudging says {nw}"
assert np.isclose(gb, nb, atol=1e-6), f"gb {gb} but nudging says {nb}"
five = mse_and_grad(np.array([[1.], [2.], [3.], [4.], [5.]]), np.array([3., 5., 6., 8., 11.]), np.array([1.0]), 1.0)
assert np.allclose([five[0], five[1][0], five[2]], [8.6, -19.2, -5.2]), "should match the hand calculation in the lesson"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Binary cross-entropy from logits
#
# Write `bce_and_grad(X, y, w, b)` returning `(loss, gw, gb)` for a sigmoid neuron. Compute the loss from $z$, so that it stays finite even at $z = \pm 1000$:
#
# $$\ell = \ln(1 + e^{z}) - y z$$
#
# <details><summary>Hint</summary>
#
# `np.logaddexp(0, z)` computes $\ln(e^0 + e^z)$ without overflow. For the gradient you need $p$. The formula $1/(1+e^{-z})$ can overflow for very negative $z$; clip first with `np.clip(z, -500, 500)`.
#
# </details>

# %%
def bce_and_grad(X, y, w, b):
    ### BEGIN SOLUTION
    z = X @ w + b
    loss = (np.logaddexp(0, z) - y * z).mean()
    error = 1 / (1 + np.exp(-np.clip(z, -500, 500))) - y
    return loss, X.T @ error / len(y), error.mean()
    ### END SOLUTION

# %%
labels = (rng.random(20) < 0.5).astype(float)
loss, gw, gb = bce_and_grad(X, labels, w, b)
p = 1 / (1 + np.exp(-(X @ w + b)))
assert np.isclose(loss, -(labels * np.log(p) + (1 - labels) * np.log(1 - p)).mean()), "should equal the textbook formula"
nw, nb = numeric(lambda w, b: bce_and_grad(X, labels, w, b)[0], w, b)
assert np.allclose(gw, nw, atol=1e-6) and np.isclose(gb, nb, atol=1e-6), "gradient disagrees with finite differences"
extreme = bce_and_grad(np.array([[1000.0], [-1000.0]]), np.array([1.0, 1.0]), np.array([1.0]), 0.0)
assert np.isclose(extreme[0], 500.0), "one perfect and one hopeless answer should average to 500, not inf or nan"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · One training loop for both
#
# Both functions have the same signature, so one loop can train either model. Write `train(loss_and_grad, X, y, lr, steps)` starting from zeros. Return `(w, b, losses)`, where `losses` has one entry per step, measured before that step's update.

# %%
def train(loss_and_grad, X, y, lr, steps):
    ### BEGIN SOLUTION
    w, b, losses = np.zeros(X.shape[1]), 0.0, []
    for _ in range(steps):
        loss, gw, gb = loss_and_grad(X, y, w, b)
        losses.append(loss)
        w = w - lr * gw
        b = b - lr * gb
    return w, b, losses
    ### END SOLUTION

# %%
true_w = np.array([1.5, -2.0])
X = rng.normal(size=(400, 2))
y = X @ true_w + 0.7 + rng.normal(scale=0.1, size=400)
w, b, losses = train(mse_and_grad, X, y, 0.1, 200)
assert len(losses) == 200 and losses[-1] < losses[0], "record the loss at every step"
assert np.allclose(w, true_w, atol=0.05) and abs(b - 0.7) < 0.05, "regression should recover the true weights"

labels = (rng.random(400) < 1 / (1 + np.exp(-(X @ true_w + 0.7)))).astype(float)
w, b, losses = train(bce_and_grad, X, labels, 0.5, 1000)
assert np.isclose(losses[0], np.log(2)), "from zero weights the first loss should be ln 2"
assert np.allclose(w, true_w, atol=0.6), f"classification should land near the true weights, got {w}"
print("✓ Exercise 4   recovered", w, round(float(b), 3), "from yes/no labels alone")

# %% [markdown]
# ## Exercise 5 · Read the boundary
#
# For a neuron with two inputs, write two functions.
#
# - `boundary_x2(w, b, x1)`: the value of $x_2$ on the decision boundary at a given $x_1$ (assume $w_2 \ne 0$).
# - `distance(w, b, x)`: the signed distance of the point `x` from the boundary, positive on the "yes" side.
#
# <details><summary>Hint</summary>
#
# Solve $w_1x_1 + w_2x_2 + b = 0$ for $x_2$. For the distance: moving a distance $t$ straight along the direction of $\mathbf{w}$ changes $z$ by $t\,\lVert\mathbf{w}\rVert$. How far do you have to move to bring $z$ to zero?
#
# </details>

# %%
def boundary_x2(w, b, x1):
    ### BEGIN SOLUTION
    return -(w[0] * x1 + b) / w[1]
    ### END SOLUTION

def distance(w, b, x):
    ### BEGIN SOLUTION
    return (np.dot(w, x) + b) / np.linalg.norm(w)
    ### END SOLUTION

# %%
w, b = np.array([3.0, 4.0]), -5.0
for x1 in [-2.0, 0.0, 1.0]:
    assert np.isclose(w @ np.array([x1, boundary_x2(w, b, x1)]) + b, 0), "a point on the boundary must have z = 0"
assert np.isclose(distance(w, b, [0, 0]), -1.0), "the origin is 1 unit away, on the 'no' side"
assert np.isclose(distance(10 * w, 10 * b, [3, 4]), distance(w, b, [3, 4])), "rescaling w and b must not move the boundary"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Find the missing input
#
# The points below are labeled 1 when they lie **inside a circle** around the origin. A straight line cannot separate inside from outside, and the check confirms that your neuron from exercise 4 does badly.
#
# Write `extra_inputs(X)`, which returns a matrix with the two original columns and one or two more columns computed from them, such that one neuron reaches at least 95% accuracy.
#
# <details><summary>Hint</summary>
#
# What single number tells you whether a point is inside a circle? The neuron can multiply it by a weight and add a bias, and that is all it needs.
#
# </details>

# %%
def extra_inputs(X):
    ### BEGIN SOLUTION
    return np.column_stack([X, X[:, 0] ** 2 + X[:, 1] ** 2])
    ### END SOLUTION

# %%
rng = np.random.default_rng(1)
X = rng.uniform(-2, 2, size=(500, 2))
y = ((X ** 2).sum(axis=1) < 2.5).astype(float)

def accuracy(X, y):
    w, b, _ = train(bce_and_grad, X, y, 0.3, 3000)
    return ((X @ w + b > 0) == (y == 1)).mean()

plain, helped = accuracy(X, y), accuracy(extra_inputs(X), y)
print(f"two inputs: {plain:.2f}   with your inputs: {helped:.2f}")
assert extra_inputs(X).shape[1] in (3, 4), "add one or two columns"
assert helped >= 0.95, "the extra input should let one neuron separate inside from outside"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** You train logistic regression on perfectly separable data and let it run for a very long time. What happens to the size of the weights and to the loss? Why might you want to stop it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The weights keep growing and the loss creeps towards 0 without reaching it, because scaling up the weights makes every correct answer more confident. The model becomes extremely sure of itself, including on new points near the boundary where it has no right to be. Stopping early, or adding a small penalty on the size of the weights, keeps the probabilities reasonable.
# <!-- END SOLUTION -->
#
# **B.** A colleague codes the labels as 1 and 2 instead of 0 and 1 and uses binary cross-entropy. What goes wrong?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The error is $p - y$. With labels 1 and 2 it is negative for every example, whatever $p$ is, since $p < 1$. So every update pushes $z$ up, the neuron answers "yes" to everything, and the loss for examples labeled 2 becomes negative and falls without limit. The formula assumes that $y$ is 0 or 1.
# <!-- END SOLUTION -->
#
# **C.** In exercise 6 you designed an input by hand. Why is that not a satisfying plan for text or images?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It worked because we could look at the data and knew the shape of the answer. For text or images there are thousands of inputs, nobody can see the pattern, and the useful combinations are unknown. We would like the model to find helpful combinations from data, and that is what the hidden layers of a network do.
# <!-- END SOLUTION -->
