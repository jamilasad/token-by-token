# %% [markdown]
# # Week 10 · Practice: PyTorch fundamentals
#
# Six exercises. At the end you will have written a training script from an empty page.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

_ = torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Standardize the columns
#
# Given a float tensor `x` of shape `(n, d)`, return a tensor of the same shape in which every column has mean 0 and standard deviation 1. Use no loops. Use `unbiased=False` when you compute the standard deviation. The call `x.std(dim=0, unbiased=False)` gives the standard deviation of each column: the typical distance of its numbers from their mean. It divides by n. Without `unbiased=False`, PyTorch divides by n − 1, because a few numbers lie closer to their own average than to the true one (week 5).
#
# <details><summary>Hint</summary>
#
# `x.mean(dim=0)` averages over the rows and has shape `(d,)`. Broadcasting does the rest.
#
# </details>

# %%
def standardize(x):
    ### BEGIN SOLUTION
    return (x - x.mean(dim=0)) / x.std(dim=0, unbiased=False)
    ### END SOLUTION

# %%
x = torch.tensor([[1., 100.], [2., 300.], [3., 500.], [6., 700.]])
s = standardize(x)
assert s.shape == x.shape, f"the shape should stay {tuple(x.shape)}, got {tuple(s.shape)}"
assert torch.allclose(s.mean(dim=0), torch.zeros(2), atol=1e-6), "each column should have mean 0: check the dim you averaged over"
assert torch.allclose(s.std(dim=0, unbiased=False), torch.ones(2), atol=1e-6), "each column should have standard deviation 1"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · A slope from autograd
#
# Write `slope(f, x0)`. `f` is any function that takes a tensor and returns a tensor with one number. Return the derivative of `f` at the Python number `x0`, as a Python float.
#
# <details><summary>Hint</summary>
#
# Create `x = torch.tensor(float(x0), requires_grad=True)`, call `f(x)`, call `.backward()` on the result, and read `x.grad.item()`.
#
# </details>

# %%
def slope(f, x0):
    ### BEGIN SOLUTION
    x = torch.tensor(float(x0), requires_grad=True)
    f(x).backward()
    return x.grad.item()
    ### END SOLUTION

# %%
assert isinstance(slope(lambda x: x ** 2, 3), float), "return a Python float: use .item()"
assert abs(slope(lambda x: x ** 2, 3) - 6.0) < 1e-5, "the derivative of x^2 at 3 is 6"
assert abs(slope(lambda x: x * x * x + 2 * x, 2) - 14.0) < 1e-5, "the derivative of x^3 + 2x at 2 is 14"
assert abs(slope(torch.tanh, 0.0) - 1.0) < 1e-6, "the derivative of tanh at 0 is 1"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Gradient descent with no optimizer
#
# Fit `y = w * x + b` with nothing but tensors and autograd. Start both parameters at 0 and take `steps` steps on the mean squared error over all points. Return `(w, b)` as Python floats.
#
# <details><summary>Hint 1</summary>
#
# Update inside `with torch.no_grad():` and change the tensors in place (`w -= lr * w.grad`). Written as `w = w - ...`, it would create a new tensor that is no longer a leaf.
#
# </details>
#
# <details><summary>Hint 2</summary>
#
# Set `w.grad = None` and `b.grad = None` after each update.
#
# </details>

# %%
def fit_line(x, y, steps=300, lr=0.1):
    ### BEGIN SOLUTION
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    for _ in range(steps):
        loss = ((w * x + b - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad = None
        b.grad = None
    return w.item(), b.item()
    ### END SOLUTION

# %%
x = torch.linspace(-2, 2, 40)
w, b = fit_line(x, 3 * x - 1)
assert abs(w - 3) < 1e-2 and abs(b + 1) < 1e-2, f"expected about (3, -1), got ({w:.3f}, {b:.3f}): are you clearing the gradients?"
print(f"✓ Exercise 3   w = {w:.3f}, b = {b:.3f}")

# %% [markdown]
# ## Exercise 4 · A module with any number of layers
#
# Write `MLP(sizes)`. `MLP([2, 16, 16, 3])` has linear layers 2→16, 16→16 and 16→3, with ReLU between them and **none after the last**. Every layer's parameters must be found by `model.parameters()`.
#
# <details><summary>Hint</summary>
#
# Store the layers in an `nn.ModuleList`. `zip(sizes[:-1], sizes[1:])` gives the pairs (2, 16), (16, 16), (16, 3).
#
# </details>

# %%
class MLP(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        ### BEGIN SOLUTION
        self.layers = nn.ModuleList(nn.Linear(n, m) for n, m in zip(sizes[:-1], sizes[1:]))
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)
        ### END SOLUTION

# %%
torch.manual_seed(0)
m = MLP([2, 16, 16, 3])
n = sum(p.numel() for p in m.parameters())
assert n == (2 * 16 + 16) + (16 * 16 + 16) + (16 * 3 + 3), f"wrong number of registered parameters: {n}. Is the list an nn.ModuleList?"
out = m(torch.randn(50, 2))
assert out.shape == (50, 3), f"output shape should be (50, 3), got {tuple(out.shape)}"
assert (out < 0).any(), "no negative outputs at all: did you apply ReLU after the last layer?"
a = torch.randn(1, 2)
assert not torch.allclose(m(a) + m(-a), 2 * m(torch.zeros(1, 2)), atol=1e-4), "the network is linear: ReLU is missing between the layers"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · A custom Dataset
#
# Write `NextNumber(seq, context)`. From a long sequence of numbers it makes training examples for predicting the next one. Example `i` is the pair
#
# - input: `seq[i], ..., seq[i + context - 1]`, a float tensor of shape `(context,)`
# - target: `seq[i + context]`, a float tensor of shape `(1,)`
#
# The length must be the number of examples that fit. This is the same shape of problem as language modeling, which you begin in week 12.
#
# <details><summary>Hint</summary>
#
# With 10 numbers and a context of 3, the last target is at index 9, so the last input starts at index 6. That makes 7 examples: `len(seq) - context`.
#
# </details>

# %%
class NextNumber(Dataset):
    def __init__(self, seq, context):
        self.seq = torch.as_tensor(seq, dtype=torch.float32)
        self.context = context

    def __len__(self):
        ### BEGIN SOLUTION
        return len(self.seq) - self.context
        ### END SOLUTION

    def __getitem__(self, i):
        ### BEGIN SOLUTION
        return self.seq[i:i + self.context], self.seq[i + self.context:i + self.context + 1]
        ### END SOLUTION

# %%
ds = NextNumber(range(10), context=3)
assert len(ds) == 7, f"10 numbers with a context of 3 give 7 examples, got {len(ds)}"
x0, y0 = ds[0]
assert x0.tolist() == [0, 1, 2] and y0.tolist() == [3], f"example 0 should be [0, 1, 2] -> [3], got {x0.tolist()} -> {y0.tolist()}"
x6, y6 = ds[6]
assert x6.tolist() == [6, 7, 8] and y6.tolist() == [9], "the last example should be [6, 7, 8] -> [9]"
xb, yb = next(iter(DataLoader(ds, batch_size=4)))
assert xb.shape == (4, 3) and yb.shape == (4, 1), f"batch shapes should be (4, 3) and (4, 1), got {tuple(xb.shape)}, {tuple(yb.shape)}"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · The whole loop
#
# Write `fit(model, train_set, val_set, epochs, batch_size, lr)`:
#
# 1. make a shuffled loader for the training set,
# 2. train with `torch.optim.Adam` and `nn.MSELoss()`,
# 3. after every epoch, measure the loss on the whole validation set, in evaluation mode and without gradients,
# 4. return the list of validation losses as Python floats, and leave the model in training mode.
#
# <details><summary>Hint</summary>
#
# For the validation set, one big batch is enough: `xv, yv = next(iter(DataLoader(val_set, batch_size=len(val_set))))`. Here `iter` starts a walk through the batches, and `next` takes the first one.
#
# </details>

# %%
def fit(model, train_set, val_set, epochs=30, batch_size=32, lr=0.01):
    ### BEGIN SOLUTION
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    xv, yv = next(iter(DataLoader(val_set, batch_size=len(val_set))))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = []
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            history.append(loss_fn(model(xv), yv).item())
        model.train()
    return history
    ### END SOLUTION

# %%
torch.manual_seed(1)
t = torch.arange(600) * 0.2
wave = torch.sin(t) + 0.5 * torch.sin(2.3 * t)
train_set, val_set = NextNumber(wave[:450], 8), NextNumber(wave[450:], 8)

class Spy(MLP):
    """Records whether validation was done properly."""
    seen = []
    def forward(self, x):
        Spy.seen.append((self.training, torch.is_grad_enabled(), len(x)))
        return super().forward(x)

model = Spy([8, 32, 1])
history = fit(model, train_set, val_set)
val_calls = [s for s in Spy.seen if s[0] is False]
assert len(history) == 30 and all(isinstance(h, float) for h in history), "return one Python float per epoch"
assert len(val_calls) >= 30, "use model.eval() before validating"
assert all(not grad for _, grad, _ in val_calls), "validate inside torch.no_grad()"
assert model.training, "switch back with model.train()"
assert history[-1] < 0.01, f"the validation loss should end below 0.01, got {history[-1]:.4f}"
baseline = ((wave[457:-1] - wave[458:]) ** 2).mean().item()
print(f"guessing 'same as the last value': {baseline:.4f}    your model: {history[-1]:.4f}")
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** In Exercise 6 the validation data is the last part of the wave, and not a random sample of windows. Why does that matter?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Neighboring windows share most of their numbers. If windows were assigned to training and validation at random, nearly every validation window would overlap several training windows, and the validation loss would mostly measure memory. Cutting by time keeps the overlap out and matches the real use: predicting what comes later.
# <!-- END SOLUTION -->
#
# **B.** Your memory is too small for a batch of 64. A colleague suggests running 4 batches of 16, calling `backward()` on each, and only then calling `step()` and `zero_grad()`. Why does this work, and what must you change about the loss?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** `backward()` adds to `.grad`, so after four calls the gradients hold the sum over the four small batches. Each small-batch loss is a mean over 16 examples, so the sum of four of them is 4 times the mean over 64. Dividing each loss by 4 before `backward()` gives the same gradient as one batch of 64. This is called gradient accumulation.
# <!-- END SOLUTION -->
#
# **C.** A training script logs `losses.append(loss)` at every step, and after an hour it runs out of memory. What is wrong?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Each `loss` is a tensor that still refers to the graph that produced it, so keeping it in a list keeps that history in memory. `losses.append(loss.item())` stores a plain number and lets the graph be freed.
# <!-- END SOLUTION -->
