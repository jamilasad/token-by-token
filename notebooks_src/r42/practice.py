# %% [markdown]
# # Research week 42 · Practice: opening a model
#
# Seven exercises. You write each interpretability tool yourself and use them on a small transformer, then on two more to see whether the finding holds.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.
#
# The next cell holds the task and the model from the lesson: four letter-digit pairs, then a letter, and the answer is the digit that followed it. Run it and move on.

# %%
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
TOKENS, PAIRS, LENGTH = list("abcdefgh0123456789"), 4, 9
POINTS = ["start", "attn 1", "mlp 1", "attn 2", "mlp 2"]

def make_batch(n, generator):
    letters = torch.rand(n, 8, generator=generator).argsort(dim=1)[:, :PAIRS]
    digits = torch.randint(0, 10, (n, PAIRS), generator=generator)
    which = torch.randint(0, PAIRS, (n,), generator=generator)
    x = torch.empty(n, LENGTH, dtype=torch.long)
    x[:, 0:-1:2], x[:, 1::2], x[:, -1] = letters, digits + 8, letters[torch.arange(n), which]
    return x, digits[torch.arange(n), which], which

class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]
    def forward(self, x):
        n = x.shape[1]
        scores = self.q(x) @ self.k(x).transpose(-2, -1) / math.sqrt(x.shape[-1])
        self.pattern = scores.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), -1e9).softmax(-1)
        return self.o(self.pattern @ self.v(x))

class TinyTransformer(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.token, self.position = nn.Embedding(18, d), nn.Embedding(LENGTH, d)
        nn.init.normal_(self.token.weight, std=0.3); nn.init.normal_(self.position.weight, std=0.3)
        mlp = lambda: nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.parts = nn.ModuleList([Attention(d), mlp(), Attention(d), mlp()])      # what writes to the stream
        self.points = nn.ModuleList([nn.Identity() for _ in POINTS])                # where we can read or edit it
        self.readout = nn.Linear(d, 10, bias=False)
    def forward(self, x):
        h = self.points[0](self.token(x) + self.position.weight)
        for part, point in zip(self.parts, self.points[1:]):
            h = point(h + part(h))
        return self.readout(h)

def train_model(seed, steps=300):
    torch.manual_seed(seed)
    model, g = TinyTransformer(), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        x, y, _ = make_batch(128, g)
        loss = F.cross_entropy(model(x)[:, -1], y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model.requires_grad_(False)

model = train_model(seed=1)
x, y, which = make_batch(1000, torch.Generator().manual_seed(99))
print("accuracy:", (model(x)[:, -1].argmax(-1) == y).float().mean().item())

# %% [markdown]
# ## Exercise 1 · Record the residual stream
#
# Write `run_with_cache(model, x)`. Attach a forward hook to each module in `model.points`, run the model once, **remove the hooks**, and return `(logits, cache)` where `cache[name]` is the state at the point called `name` in `POINTS`.
#
# <details><summary>Hint</summary>
#
# `module.register_forward_hook(f)` calls `f(module, inputs, output)` and returns a handle with a `remove()` method. If you create hooks in a loop, pass the name as a default argument (`name=name`), or every hook will see the last name.
#
# </details>

# %%
def run_with_cache(model, x):
    ### BEGIN SOLUTION
    cache, handles = {}, []
    for name, point in zip(POINTS, model.points):
        def hook(module, inputs, output, name=name):
            cache[name] = output
        handles.append(point.register_forward_hook(hook))
    logits = model(x)
    for h in handles:
        h.remove()
    return logits, cache
    ### END SOLUTION

# %%
logits, cache = run_with_cache(model, x)
assert set(cache) == set(POINTS), f"expected one entry per point, got {sorted(cache)}"
assert all(cache[p].shape == (1000, 9, 32) for p in POINTS), "each state should be (batch, positions, 32)"
assert torch.allclose(cache["start"], model.token(x) + model.position.weight), "the first state should be token plus position embedding"
assert torch.allclose(model.readout(cache["mlp 2"]), logits, atol=1e-4), "the readout of the last state should be the logits"
assert all(len(p._forward_hooks) == 0 for p in model.points), "you left hooks attached: call remove() on every handle"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Direct logit attribution
#
# Write `attribute(model, cache, answer)`. For the **last position**, split the margin of the right answer into one number per part.
#
# - What a part wrote is the difference between the state after it and the state before it. The embeddings wrote the whole first state.
# - The margin of a vector is: the logit of the answer minus the mean logit of the other nine digits.
#
# Return a tensor of shape `(5, batch)` in the order of `POINTS`.
#
# <details><summary>Hint</summary>
#
# `logits.gather(1, answer[:, None])[:, 0]` picks the answer's logit from each row. The mean of the others is `(logits.sum(1) - right) / 9`.
#
# </details>

# %%
def attribute(model, cache, answer):
    ### BEGIN SOLUTION
    out, previous = [], 0.0
    for p in POINTS:
        state = cache[p][:, -1]
        logits = model.readout(state - previous)
        right = logits.gather(1, answer[:, None])[:, 0]
        out.append(right - (logits.sum(1) - right) / 9)
        previous = state
    return torch.stack(out)
    ### END SOLUTION

# %%
A = attribute(model, cache, y)
assert A.shape == (5, 1000), f"expected shape (5, 1000), got {tuple(A.shape)}"
final = logits[:, -1]
right = final.gather(1, y[:, None])[:, 0]
assert torch.allclose(A.sum(0), right - (final.sum(1) - right) / 9, atol=1e-3), "the five contributions must add up to the real margin"
assert A[3].mean() > A[1].mean() + 2, "block 2's attention should write much more of the answer than block 1's"
for p, a in zip(POINTS, A.mean(1)):
    print(f"{p:<7} {a:+.2f}")
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The logit lens
#
# Write `lens_accuracy(model, cache, answer)`: a list of five accuracies. Entry `i` is how often the readout, applied to state `i` at the last position, already puts the right digit first.

# %%
def lens_accuracy(model, cache, answer):
    ### BEGIN SOLUTION
    return [(model.readout(cache[p][:, -1]).argmax(-1) == answer).float().mean().item() for p in POINTS]
    ### END SOLUTION

# %%
lens = lens_accuracy(model, cache, y)
print({p: round(a, 2) for p, a in zip(POINTS, lens)})
assert len(lens) == 5, "one accuracy per state"
assert lens[0] < 0.2, "before any attention the last position cannot know the answer"
assert lens[1] < 0.5 and lens[3] > 0.95, "the answer should appear at block 2's attention"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Mean ablation
#
# Zeroing an output, as in the lesson, may push the network into a state it has never seen. A gentler test is **mean ablation**: replace what a part writes at some positions with the *average* it writes there over the batch. The typical signal stays, and everything specific to the example is gone.
#
# Write `mean_ablate(model, x, part, positions)`: run the model with the output of `model.parts[part]` replaced by its batch mean at the listed positions, and return the logits at the last position. Leave other positions untouched.
#
# <details><summary>Hint</summary>
#
# If a forward hook returns a value, that value replaces the module's output. Work on `output.clone()`. The mean over the batch is `output[:, positions].mean(0, keepdim=True)`.
#
# </details>

# %%
def mean_ablate(model, x, part, positions):
    ### BEGIN SOLUTION
    def hook(module, inputs, output):
        output = output.clone()
        output[:, positions] = output[:, positions].mean(0, keepdim=True)
        return output
    handle = model.parts[part].register_forward_hook(hook)
    logits = model(x)[:, -1]
    handle.remove()
    return logits
    ### END SOLUTION

# %%
score = lambda l: (l.argmax(-1) == y).float().mean().item()
none, last, digits = score(model(x)[:, -1]), score(mean_ablate(model, x, 0, [8])), score(mean_ablate(model, x, 0, [1, 3, 5, 7]))
print(f"intact {none:.2f}   block 1 attention averaged at the last position {last:.2f}   at the digits {digits:.2f}")
assert all(len(p._forward_hooks) == 0 for p in model.parts), "you left a hook attached"
assert last > 0.95, "block 1's attention at the last position should hardly matter"
assert digits < 0.5, "block 1's attention at the digit positions should be essential"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · A probe with its control
#
# Fit a linear probe **without any training loop**, by least squares. Turn the labels into one-hot rows $Y$, add a column of ones to the states $H$, and solve
#
# $$W = (H^\top H + \lambda I)^{-1} H^\top Y$$
#
# > **The small −1: a matrix that undoes another one.** $A^{-1}$ is called the **inverse** of $A$. If $A$ doubles the first number and triples the second, then $A^{-1}$ halves the first and divides the second by 3. You never have to compute $A^{-1}$ itself: `torch.linalg.solve(A, B)` gives $A^{-1}B$ directly. With this $A$ and the numbers 8 and 9 in $B$, it gives 4 and 3.
#
# Write `probe(H_train, labels_train, H_test, labels_test, n_classes, lam=1e-2)` returning the accuracy on the test part.
#
# Then write `selectivity(H, labels, control, n_classes)`: split in half (first half train, second half test), and return `(task accuracy, control accuracy, task minus control)`.
#
# <details><summary>Hint</summary>
#
# `torch.linalg.solve(A, B)` solves `A W = B`. Here `A` is everything inside the brackets, and `B` is everything to the right of the −1. Use `F.one_hot(labels, n_classes).float()`.
#
# </details>

# %%
def probe(H_train, labels_train, H_test, labels_test, n_classes, lam=1e-2):
    ### BEGIN SOLUTION
    ones = lambda H: torch.cat([H, torch.ones(len(H), 1)], dim=1)
    A, B = ones(H_train), ones(H_test)
    Y = F.one_hot(labels_train, n_classes).float()
    W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1]), A.T @ Y)
    return ((B @ W).argmax(1) == labels_test).float().mean().item()
    ### END SOLUTION

def selectivity(H, labels, control, n_classes):
    ### BEGIN SOLUTION
    h = len(H) // 2
    task = probe(H[:h], labels[:h], H[h:], labels[h:], n_classes)
    ctrl = probe(H[:h], control[:h], H[h:], control[h:], n_classes)
    return task, ctrl, task - ctrl
    ### END SOLUTION

# %%
letter, digit = x[:, 0:-1:2].reshape(-1), x[:, 1::2].reshape(-1) - 8
control = torch.randint(0, 8, (8, 10), generator=torch.Generator().manual_seed(3))[letter, digit]
table = {}
for p in POINTS:
    H = cache[p][:, 1::2].reshape(-1, 32)                    # states at the four digit positions
    table[p] = selectivity(H, letter, control, 8)
    print(f"{p:<7} previous letter {table[p][0]:.2f}   control {table[p][1]:.2f}   selectivity {table[p][2]:+.2f}")
assert table["start"][0] < 0.25, "before attention a digit cannot know the letter before it"
assert table["attn 1"][0] > 0.95, "after block 1's attention the previous letter should be readable"
assert table["attn 1"][2] > 0.3, "the control labels should be much harder for a linear probe"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Activation patching
#
# Write `patch(model, corrupt_x, clean_cache, point, position)`: run `corrupt_x`, but overwrite the residual stream at `point` and `position` with the clean state. Return the logits at the last position.
#
# Then write `recovery(patched, clean, corrupted, a, b)`. All three are last-position logits, `a` is the clean answer and `b` the corrupted answer. With $g$ = (logit of `a` minus logit of `b`), averaged over the batch, return
#
# $$\frac{g(\text{patched}) - g(\text{corrupted})}{g(\text{clean}) - g(\text{corrupted})}$$

# %%
def patch(model, corrupt_x, clean_cache, point, position):
    ### BEGIN SOLUTION
    def hook(module, inputs, output):
        output = output.clone()
        output[:, position] = clean_cache[point][:, position]
        return output
    handle = model.points[POINTS.index(point)].register_forward_hook(hook)
    logits = model(corrupt_x)[:, -1]
    handle.remove()
    return logits
    ### END SOLUTION

def recovery(patched, clean, corrupted, a, b):
    ### BEGIN SOLUTION
    rows = torch.arange(len(a))
    g = lambda l: (l[rows, a] - l[rows, b]).mean().item()
    return (g(patched) - g(corrupted)) / (g(clean) - g(corrupted))
    ### END SOLUTION

# %%
def letter_swap_grid(model, seed=0):
    """Clean: a question about pair 2. Corrupted: the letters of pairs 2 and 4 are swapped."""
    x, _, w = make_batch(1200, torch.Generator().manual_seed(seed))
    x = x[(w == 1) & (x[:, 3] != x[:, 7])]                   # the two digits must differ
    c = x.clone(); c[:, 2], c[:, 6] = x[:, 6], x[:, 2]
    clean, cache = run_with_cache(model, x)
    corrupted, a, b = model(c)[:, -1], x[:, 3] - 8, x[:, 7] - 8
    return np.array([[recovery(patch(model, c, cache, p, t), clean[:, -1], corrupted, a, b) for t in range(LENGTH)] for p in POINTS])

grid = letter_swap_grid(model)
print("rows:", POINTS, "\n", grid.round(2))
assert grid.shape == (5, 9)
assert abs(grid[4, 8] - 1) < 0.01, "patching the last state at the last position should restore the clean answer completely"
assert abs(grid[0, 0]) < 0.01, "the first letter is the same in both inputs, so patching it should do nothing"
assert grid[0, 2] > 0.3 and grid[1, 2] < 0.1 and grid[1, 3] > 0.3, "the letter information should move from index 2 to index 3 in block 1"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Does the finding survive another seed?
#
# The lesson described two plans.
#
# - **Plan A**: after block 1, the information about the letters sits at the **digit** positions.
# - **Plan B**: after block 1, it sits at the **last** position.
#
# Write `which_plan(grid)`. Look at the row for `attn 1` of a letter-swap grid. Return `"A"` if the digit positions 3 and 7 together recover more than the last position, `"B"` if the last position recovers more, and `"unclear"` if neither exceeds 0.3.
#
# Here 3 and 7 are indexes in the code, counted from 0. The last position is index 8.
#
# The check trains two more models and applies your function.

# %%
def which_plan(grid):
    ### BEGIN SOLUTION
    row = grid[POINTS.index("attn 1")]
    at_digits, at_last = row[3] + row[7], row[8]
    if max(at_digits, at_last) <= 0.3:
        return "unclear"
    return "A" if at_digits > at_last else "B"
    ### END SOLUTION

# %%
fake_b = np.zeros((5, 9)); fake_b[1, 8] = 1.0
assert which_plan(fake_b) == "B", "information at the last position after block 1 means Plan B"
assert which_plan(np.zeros((5, 9))) == "unclear", "if nothing recovers, say so"
assert which_plan(grid) == "A"
for seed in [2, 3]:
    other = train_model(seed)
    acc = (other(x)[:, -1].argmax(-1) == y).float().mean().item()
    print(f"seed {seed}: accuracy {acc:.2f}, plan {which_plan(letter_swap_grid(other))}")
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A probe reads "this sentence is a question" from layer 3 of a model with 98% accuracy. What two further experiments would you run before writing "layer 3 detects questions, and the model uses this"?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** First a control: the same probe on random labels with the same structure, and on layer 0, to see how much of the 98% comes from the probe or from surface features such as a question mark. Then an intervention: remove or replace the probed direction at layer 3 and check whether the model's behavior on questions changes. Without the second experiment you may only say that the information is present.
# <!-- END SOLUTION -->
#
# **B.** In the letter-swap grid each of two positions recovers about half. Why not 1.0 each?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The corrupted input differs from the clean one in two places. Patching one of them creates a mixed state: with one swap undone, either two digits carry the asked-for letter or none does. The model then splits its attention, and the logit difference ends up between the two extremes. Only patching both positions, or a later point where the information has been merged, restores everything.
# <!-- END SOLUTION -->
#
# **C.** Direct logit attribution gave block 1's attention a contribution close to zero, and still the ablation of that part destroyed the accuracy. Explain how both can be true.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Attribution measures only what a part writes *directly* into the logits at the last position. Block 1's attention does its work at other positions: it labels the digits, and block 2 uses those labels to choose where to look. Its effect is indirect, through a later part, and attribution does not count that.
# <!-- END SOLUTION -->
