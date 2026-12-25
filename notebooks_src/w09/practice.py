# %% [markdown]
# # Week 9 · Practice: multilayer perceptrons
#
# Six exercises. By the end you will have written a network, its backward pass and its training loop yourself, in NumPy.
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

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Exercise 1 · Collapse a stack of linear layers
#
# Two layers compute `(X @ W1 + b1) @ W2 + b2`. Return the single weight matrix and single bias `(W, b)` such that `X @ W + b` gives the same result.
#
# <details><summary>Hint</summary>
#
# Multiply out the brackets. The bias of the first layer also passes through `W2`.
#
# </details>

# %%
def collapse(W1, b1, W2, b2):
    ### BEGIN SOLUTION
    return W1 @ W2, b1 @ W2 + b2
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
W1, b1, W2, b2 = rng.normal(size=(3, 7)), rng.normal(size=7), rng.normal(size=(7, 2)), rng.normal(size=2)
X = rng.normal(size=(5, 3))
W, b = collapse(W1, b1, W2, b2)
assert W.shape == (3, 2), f"the combined matrix should go from 3 inputs to 2 outputs, got {W.shape}"
assert b.shape == (2,), f"the combined bias should have 2 entries, got {b.shape}"
assert np.allclose(X @ W + b, (X @ W1 + b1) @ W2 + b2), "the outputs differ: did b1 go through W2?"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Activations and derivatives
#
# Write `relu`, `d_relu` and `d_tanh`. Each takes an array and returns an array of the same shape. Use 0 for the derivative of ReLU at exactly 0.

# %%
def relu(x):
    ### BEGIN SOLUTION
    return np.maximum(0, x)
    ### END SOLUTION

def d_relu(x):
    ### BEGIN SOLUTION
    return (x > 0).astype(float)
    ### END SOLUTION

def d_tanh(x):
    ### BEGIN SOLUTION
    return 1 - np.tanh(x) ** 2
    ### END SOLUTION

# %%
x = np.array([[-2.0, -0.5, 0.0], [0.5, 1.0, 3.0]])
assert relu(x).shape == x.shape and np.allclose(relu(x), [[0, 0, 0], [0.5, 1, 3]]), "relu keeps positives and zeroes negatives"
assert np.allclose(d_relu(x), [[0, 0, 0], [1, 1, 1]]), "the slope of relu is 1 for positive inputs and 0 otherwise"
num = (np.tanh(x + 1e-5) - np.tanh(x - 1e-5)) / 2e-5
assert np.allclose(d_tanh(x), num, atol=1e-8), "d_tanh does not match a numerical derivative"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · A triangle of any width and height
#
# Using only `relu`, write `triangle(x, left, right, height)`. It is 0 up to `left`, rises in a straight line to `height` at the midpoint, falls in a straight line to 0 at `right`, and stays 0 after that.
#
# <details><summary>Hint</summary>
#
# Three hinges at `left`, the midpoint and `right`. The rising slope is `s = height / (mid - left)`. At the midpoint the slope changes from `+s` to `-s`, a change of `-2s`.
#
# </details>

# %%
def triangle(x, left, right, height):
    ### BEGIN SOLUTION
    mid = (left + right) / 2
    s = height / (mid - left)
    return s * relu(x - left) - 2 * s * relu(x - mid) + s * relu(x - right)
    ### END SOLUTION

# %%
xs = np.array([-1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0])
assert np.allclose(triangle(xs, 2.0, 6.0, 3.0), [0, 0, 1.5, 3.0, 1.5, 0, 0]), f"got {triangle(xs, 2.0, 6.0, 3.0)}"
assert np.allclose(triangle(np.array([100.0]), 0.0, 1.0, 5.0), 0, atol=1e-6), "far to the right the slopes must cancel to 0"
assert np.isclose(triangle(np.array([0.5]), 0.0, 1.0, -2.0)[0], -2.0), "a negative height should give a dip"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Forward and backward
#
# A network with one hidden ReLU layer and mean squared error:
#
# $$Z = XW_1 + b_1, \quad A = \mathrm{relu}(Z), \quad \hat{Y} = AW_2 + b_2, \quad L = \frac{1}{N}\sum_n (\hat{Y}_n - T_n)^2$$
#
# `T` has shape `(N, 1)`. Return the loss and a dictionary of gradients with the keys `"W1"`, `"b1"`, `"W2"`, `"b2"`.
#
# <details><summary>Hint 1</summary>
#
# Start with `dY = 2 * (Y - T) / N` and move left. Let the shapes guide you: each gradient has the shape of its parameter.
#
# </details>
#
# <details><summary>Hint 2</summary>
#
# `dW2 = A.T @ dY`, then `dZ = (dY @ W2.T) * d_relu(Z)`, then the same pattern again for the first layer. Bias gradients are sums over the rows.
#
# </details>

# %%
def loss_and_grads(params, X, T):
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
    ### BEGIN SOLUTION
    Z = X @ W1 + b1
    A = relu(Z)
    Y = A @ W2 + b2
    loss = np.mean((Y - T) ** 2)
    dY = 2 * (Y - T) / len(X)
    dZ = (dY @ W2.T) * d_relu(Z)
    grads = {"W2": A.T @ dY, "b2": dY.sum(axis=0), "W1": X.T @ dZ, "b1": dZ.sum(axis=0)}
    return loss, grads
    ### END SOLUTION

# %%
params = {"W1": np.array([[0.5, -1.0], [0.5, 0.25]]), "b1": np.zeros(2), "W2": np.array([[1.0], [-0.8]]), "b2": np.array([0.1])}
loss, g = loss_and_grads(params, np.array([[1.0, 2.0]]), np.array([[1.0]]))
assert np.isclose(loss, 0.36), f"the lesson's example has loss 0.36, got {loss}"
assert set(g) == {"W1", "b1", "W2", "b2"}, "return one gradient for each parameter"
for k in params:
    assert g[k].shape == params[k].shape, f"the gradient of {k} should have shape {params[k].shape}, got {g[k].shape}"
assert np.allclose(g["W2"].ravel(), [1.8, 0.0]), "check dW2 = A.T @ dY"
assert np.allclose(g["W1"], [[1.2, 0.0], [2.4, 0.0]]), "check dW1: the second unit is off, so its column should be zero"
print("✓ Exercise 4   (the numbers agree with the step-through on the lesson page)")

# %% [markdown]
# ## Exercise 5 · Gradient check
#
# One example is not proof. Write `gradient_check(params, X, T, eps)`. For every single number in every parameter, compute the numerical derivative $\frac{L(p + \epsilon) - L(p - \epsilon)}{2\epsilon}$ and compare it with what `loss_and_grads` says. Return the **largest absolute difference** over all of them.
#
# Leave the parameters as you found them.
#
# <details><summary>Hint</summary>
#
# `for idx in np.ndindex(P.shape):` visits every position of an array of any shape. Save the old value, change it, measure, and put it back.
#
# </details>

# %%
def gradient_check(params, X, T, eps=1e-6):
    ### BEGIN SOLUTION
    _, grads = loss_and_grads(params, X, T)
    worst = 0.0
    for name, P in params.items():
        for idx in np.ndindex(P.shape):
            keep = P[idx]
            P[idx] = keep + eps
            up, _ = loss_and_grads(params, X, T)
            P[idx] = keep - eps
            down, _ = loss_and_grads(params, X, T)
            P[idx] = keep
            worst = max(worst, abs((up - down) / (2 * eps) - grads[name][idx]))
    return worst
    ### END SOLUTION

# %%
rng = np.random.default_rng(1)
params = {"W1": rng.normal(size=(3, 6)), "b1": rng.normal(size=6), "W2": rng.normal(size=(6, 1)), "b2": rng.normal(size=1)}
before = {k: v.copy() for k, v in params.items()}
X, T = rng.normal(size=(12, 3)), rng.normal(size=(12, 1))
worst = gradient_check(params, X, T)
assert all(np.array_equal(before[k], params[k]) for k in params), "the parameters changed: put each value back after nudging it"
assert worst < 1e-6, f"largest difference {worst:.2e}: there is a mistake in one of the gradients"

_right = loss_and_grads
def loss_and_grads(params, X, T):                 # a deliberately broken version
    loss, g = _right(params, X, T)
    return loss, {**g, "b1": g["b1"] * 1.1}
broken = gradient_check(params, X, T)
loss_and_grads = _right
assert broken > 1e-3, "your check should notice when a gradient is 10 percent wrong"
print(f"✓ Exercise 5   correct gradients differ by {worst:.1e}, the broken ones by {broken:.1e}")

# %% [markdown]
# ## Exercise 6 · Train, and stop at the right time
#
# Write `train(Xtr, Ttr, Xva, Tva, hidden, steps, lr, seed)` using your `loss_and_grads`.
#
# - Start from the weights that `init` gives you.
# - Before every update, record the validation loss in a list.
# - Keep a **copy** of the parameters with the lowest validation loss so far.
# - Return `(final_params, best_params, val_history)`.
#
# <details><summary>Hint</summary>
#
# `loss_and_grads(params, Xva, Tva)[0]` measures the validation loss; ignore its gradients. Copy with `{k: v.copy() for k, v in params.items()}`. Without the copy, the "best" parameters keep changing as you train, because both names point to the same arrays.
#
# </details>

# %%
def init(d, hidden, seed):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(size=(d, hidden)) * 3, "b1": rng.uniform(-3, 3, size=hidden),
            "W2": rng.normal(size=(hidden, 1)) * 0.3 / np.sqrt(hidden), "b2": np.zeros(1)}

def train(Xtr, Ttr, Xva, Tva, hidden=40, steps=8000, lr=0.02, seed=0):
    params = init(Xtr.shape[1], hidden, seed)
    ### BEGIN SOLUTION
    val_history, best_loss, best_params = [], np.inf, None
    for step in range(steps):
        va = loss_and_grads(params, Xva, Tva)[0]
        val_history.append(va)
        if va < best_loss:
            best_loss, best_params = va, {k: v.copy() for k, v in params.items()}
        _, grads = loss_and_grads(params, Xtr, Ttr)
        for k in params:
            params[k] -= lr * grads[k]
    return params, best_params, val_history
    ### END SOLUTION

# %%
rng = np.random.default_rng(5)
truth = lambda x: 0.8 * np.sin(3 * x)
Xtr = rng.uniform(-1, 1, size=(12, 1)); Ttr = truth(Xtr) + 0.3 * rng.normal(size=(12, 1))
Xva = rng.uniform(-1, 1, size=(200, 1)); Tva = truth(Xva) + 0.3 * rng.normal(size=(200, 1))
final, best, history = train(Xtr, Ttr, Xva, Tva)
L = lambda p, X, T: loss_and_grads(p, X, T)[0]
print(f"            train    validation")
print(f"final       {L(final, Xtr, Ttr):.3f}    {L(final, Xva, Tva):.3f}")
print(f"best kept   {L(best, Xtr, Ttr):.3f}    {L(best, Xva, Tva):.3f}   (from step {int(np.argmin(history))})")
assert len(history) == 8000, "record the validation loss once per step"
assert np.isclose(L(best, Xva, Tva), min(history)), "best_params should give the lowest validation loss seen: did you copy the arrays?"
assert L(final, Xtr, Ttr) < L(best, Xtr, Ttr), "training loss should keep improving after the best validation step"
assert L(final, Xva, Tva) > L(best, Xva, Tva), "validation loss should be worse at the end than at its best"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Suppose every weight in a network with a hidden layer starts at exactly zero. What happens to the hidden units during training?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** All hidden units compute the same value and, because the output weights are equal, receive the same gradient. With ReLU or tanh and all weights at zero, the hidden outputs are 0 and the gradients of both weight matrices are 0 too, so only the output bias learns. Even if every weight started at the same non-zero number, the units would stay copies of each other for ever. Random starting values are what make them different.
# <!-- END SOLUTION -->
#
# **B.** A friend reports a training loss of 0.001 and asks whether the model is good. What do you ask for?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The loss on data that was not used for training, and how that data was chosen. A training loss near zero is what you see both from a very good model and from one that memorized its data. You would also ask how large the noise in the targets is: a training loss far below the noise level is a sign of memorizing.
# <!-- END SOLUTION -->
#
# **C.** The universal approximation theorem says one hidden layer is enough. Give two reasons why that does not settle how to build a network.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The theorem says that suitable weights exist, but it does not promise a reasonable number of units: some functions need far more units in one layer than they would in several. It also does not say that gradient descent will find those weights, or that a limited set of noisy examples is enough to pin them down.
# <!-- END SOLUTION -->
