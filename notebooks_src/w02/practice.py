# %% [markdown]
# # Week 2 · Practice: thinking in arrays
#
# Seven exercises. In all of them, write down the shapes before you write the code.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Unless an exercise says otherwise, **do not use a Python loop**. Each answer fits in one to three lines.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Exercise 1 · Predict the shape
#
# `x` has shape `(8, 5, 3)`. Without running anything, fill in the shape of each expression as a tuple. A tuple with one item is written `(5,)`.
#
# | Name | Expression |
# |---|---|
# | `s1` | `x[0]` |
# | `s2` | `x[:, 0:2]` |
# | `s3` | `x[..., 1]`, where `...` means "all the axes before" |
# | `s4` | `x.sum(axis=1)` |
# | `s5` | `x.mean(axis=0, keepdims=True)` |
# | `s6` | `x + np.ones(3)` |
#
# <details><summary>Hint</summary>
#
# A single number removes its axis. A slice keeps it, with a new size. The axis named in a summary disappears, unless it is kept as a 1.
#
# </details>

# %%
### BEGIN SOLUTION
s1 = (5, 3)
s2 = (8, 2, 3)
s3 = (8, 5)
s4 = (8, 3)
s5 = (1, 5, 3)
s6 = (8, 5, 3)
### END SOLUTION

# %%
x = np.zeros((8, 5, 3))
answers = {"s1": (s1, x[0]), "s2": (s2, x[:, 0:2]), "s3": (s3, x[..., 1]), "s4": (s4, x.sum(axis=1)),
           "s5": (s5, x.mean(axis=0, keepdims=True)), "s6": (s6, x + np.ones(3))}
for name, (yours, result) in answers.items():
    assert yours == result.shape, f"{name}: you wrote {yours}, NumPy says {result.shape}"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Slicing
#
# Write three functions for a table `t` with any number of rows and columns:
#
# - `corners(t)`: a `(2, 2)` array with the four corner items,
# - `flip_rows(t)`: the same table with the order of the rows reversed,
# - `inner(t)`: the table without its outer border (drop the first and last row and column).
#
# <details><summary>Hint</summary>
#
# Reversing is a slice with step −1. For the inner part, a stop of `-1` means "before the last". For the corners you can index with lists of positions one axis at a time: `t[[0, -1]]` selects the first and last row. Then select columns from the result.
#
# </details>

# %%
def corners(t):
    ### BEGIN SOLUTION
    return t[[0, -1]][:, [0, -1]]
    ### END SOLUTION

def flip_rows(t):
    ### BEGIN SOLUTION
    return t[::-1]
    ### END SOLUTION

def inner(t):
    ### BEGIN SOLUTION
    return t[1:-1, 1:-1]
    ### END SOLUTION

# %%
t = np.arange(20).reshape(4, 5)
assert np.array_equal(corners(t), [[0, 4], [15, 19]]), f"corners gave\n{corners(t)}"
assert np.array_equal(flip_rows(t)[0], [15, 16, 17, 18, 19]), "the last row should come first"
assert np.array_equal(flip_rows(t)[:, 0], [15, 10, 5, 0]), "only the rows should be reversed"
assert np.array_equal(inner(t), [[6, 7, 8], [11, 12, 13]]), f"inner gave\n{inner(t)}"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Masks
#
# Write `clip_outliers(x, limit)`: return a **new** array in which every value above `limit` is replaced by `limit` and every value below `-limit` by `-limit`. The array passed in must not change. Do it with masks (`np.clip` does the same job, and is not allowed here).
#
# Then write `share_clipped(x, limit)`: the fraction of items that were outside the range.
#
# <details><summary>Hint</summary>
#
# Start with `y = x.copy()`. Then `y[y > limit] = limit` assigns to all selected items at once. For the second function: the mean of a mask is the fraction of `True`. Combine two masks with `|`, which means "or", and put each comparison in parentheses.
#
# </details>

# %%
def clip_outliers(x, limit):
    ### BEGIN SOLUTION
    y = x.copy()
    y[y > limit] = limit
    y[y < -limit] = -limit
    return y
    ### END SOLUTION

def share_clipped(x, limit):
    ### BEGIN SOLUTION
    return ((x > limit) | (x < -limit)).mean()
    ### END SOLUTION

# %%
x = np.array([0.5, -3.0, 2.0, 7.0, -1.0])
y = clip_outliers(x, 2.0)
assert np.allclose(y, [0.5, -2.0, 2.0, 2.0, -1.0]), f"got {y}"
assert x[3] == 7.0, "you changed the original array: work on a copy"
assert np.isclose(share_clipped(x, 2.0), 0.4), "2 of the 5 values are outside the range"
big = np.random.default_rng(0).normal(size=200_000)
print("✓ Exercise 3   share of normal draws beyond 2 in size:", round(share_clipped(big, 2.0), 3))

# %% [markdown]
# ## Exercise 4 · Normalize rows, safely
#
# Write `normalize_rows(t)`: divide each row by its sum so that it adds up to 1. If a row sums to 0, return zeros for that row (dividing 0 by 0 gives `nan`, "not a number", which spreads through everything it touches). Assume all items are 0 or larger.
#
# <details><summary>Hint</summary>
#
# Get the totals with `keepdims=True`. Then use `np.where(totals == 0, 1, totals)` to replace the zeros by 1 before you divide. With three inputs, `np.where(mask, a, b)` takes the item of `a` where the mask is `True`, and the item of `b` elsewhere. A row of zeros divided by 1 stays zeros.
#
# </details>

# %%
def normalize_rows(t):
    ### BEGIN SOLUTION
    totals = t.sum(axis=1, keepdims=True)
    return t / np.where(totals == 0, 1, totals)
    ### END SOLUTION

# %%
square = np.array([[8, 1, 1], [2, 2, 4], [0, 0, 0]])
p = normalize_rows(square)
assert p.shape == square.shape, f"the shape should stay {square.shape}, got {p.shape}"
assert not np.isnan(p).any(), "there is a nan in your result: handle rows that sum to 0"
assert np.allclose(p[0], [0.8, 0.1, 0.1]), f"row 0 should be [0.8, 0.1, 0.1], got {p[0]}. Did you divide columns by row totals?"
assert np.allclose(p.sum(axis=1), [1, 1, 0]), f"row sums are {p.sum(axis=1)}"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Every pair of distances
#
# You are given `n` points in the plane as an array `P` of shape `(n, 2)`. Write `distances(P)`, which returns an `(n, n)` array whose entry `[i, j]` is the straight-line distance between points `i` and `j`:
#
# $$d_{ij} = \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2}$$
#
# The sign $\sqrt{\;}$ is the square root: the number that gives this when it is multiplied by itself. `np.sqrt` computes it.
#
# No loops: use broadcasting.
#
# <details><summary>Hint</summary>
#
# `P[:, None, :]` inserts an axis of size 1 and has shape `(n, 1, 2)`. `P[None, :, :]` has shape `(1, n, 2)`. What is the shape of their difference? Then square, sum over the last axis (`axis=-1`), and take `np.sqrt`.
#
# </details>

# %%
def distances(P):
    ### BEGIN SOLUTION
    diff = P[:, None, :] - P[None, :, :]        # (n, 1, 2) - (1, n, 2) -> (n, n, 2)
    return np.sqrt((diff ** 2).sum(axis=-1))    # (n, n)
    ### END SOLUTION

# %%
P = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 1.0]])
D = distances(P)
assert D.shape == (3, 3), f"shape should be (3, 3), got {D.shape}"
assert np.isclose(D[0, 1], 5.0), "the distance from (0, 0) to (3, 4) is 5"
assert np.allclose(np.diag(D), 0), "the distance from a point to itself is 0"
assert np.allclose(D, D.T), "the distance from i to j equals the distance from j to i"
Q = np.random.default_rng(0).random((50, 2))
slow = np.array([[np.sqrt(((p - q) ** 2).sum()) for q in Q] for p in Q])
assert np.allclose(distances(Q), slow), "does not match the version with loops"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Next-word shares
#
# `ids` is an array of word ids, each from 0 to `V - 1`. Write `next_word_table(ids, V)`, which returns a `(V, V)` array where row `i` holds the share of each word among the words that came directly after word `i`. Rows for words that are never followed by anything are all zeros.
#
# <details><summary>Hint</summary>
#
# The pairs are `(ids[:-1], ids[1:])`. Start from `np.zeros((V, V))`, count with `np.add.at(table, (first, second), 1)`, then use your function from Exercise 4.
#
# </details>

# %%
def next_word_table(ids, V):
    ### BEGIN SOLUTION
    table = np.zeros((V, V))
    np.add.at(table, (ids[:-1], ids[1:]), 1)
    return normalize_rows(table)
    ### END SOLUTION

# %%
# 0 = the, 1 = river, 2 = bank, 3 = rose
ids = np.array([0, 1, 0, 2, 0, 1, 3])
T = next_word_table(ids, 4)
assert T.shape == (4, 4), f"shape should be (4, 4), got {T.shape}"
assert np.allclose(T[0], [0, 2 / 3, 1 / 3, 0]), f"after 'the': river twice, bank once. Got {T[0]}"
assert np.allclose(T[1], [0.5, 0, 0, 0.5]), f"after 'river': the once, rose once. Got {T[1]}"
assert np.allclose(T[3], 0), "'rose' is the last word, so its row should be zeros"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Let the computer roll the dice
#
# Two dice are thrown. What is the probability that the sum is at least 10? You could work it out. Here you estimate it by simulation.
#
# Write `estimate(n, seed)`: make a generator with the given seed, throw two dice `n` times (one array of shape `(n, 2)`), and return the fraction of throws whose sum is 10 or more. Then write `spread(n, seeds)`: the standard deviation (`.std()`, a measure of how far values typically lie from their average) of `estimate(n, seed)` over the given seeds. For this second function a list comprehension over the seeds is fine.
#
# <details><summary>Hint</summary>
#
# `rng.integers(1, 7, size=(n, 2))` gives whole numbers from 1 to 6: the upper end is left out, as in a slice. Sum over the axis that holds the two dice.
#
# </details>

# %%
def estimate(n, seed):
    ### BEGIN SOLUTION
    rng = np.random.default_rng(seed)
    throws = rng.integers(1, 7, size=(n, 2))
    return (throws.sum(axis=1) >= 10).mean()
    ### END SOLUTION

def spread(n, seeds):
    ### BEGIN SOLUTION
    return np.array([estimate(n, s) for s in seeds]).std()
    ### END SOLUTION

# %%
assert estimate(1000, 3) == estimate(1000, 3), "the same seed should give the same answer: create the generator inside the function"
assert estimate(1000, 3) != estimate(1000, 4), "different seeds should give different throws"
exact = 6 / 36                              # (4,6) (5,5) (6,4) (5,6) (6,5) (6,6)
assert abs(estimate(200_000, 0) - exact) < 0.005, f"should be close to {exact:.4f}: check the range 1 to 6 and the axis"
print("exact answer:", round(exact, 4))
for n in [100, 1000, 10_000, 100_000]:
    print(f"n = {n:6d}   estimate {estimate(n, 0):.4f}   spread over 30 seeds {spread(n, range(30)):.4f}")
assert 2.5 < spread(100, range(30)) / spread(1000, range(30)) < 4.2, "ten times more throws should shrink the spread about three times"
print("✓ Exercise 7")

# %% [markdown]
# Read the last column. Each line uses ten times more throws than the one above, and the spread shrinks by a factor of about three, not ten. To get one more reliable digit you need about a hundred times more data. You will see why in week 5.
#
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** `a` has shape `(5,)`, `b` has shape `(5, 1)`. A friend computes `(a - b).mean()` and wants the average difference between matching items. What do they really compute?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The shapes line up from the right: `(5,)` counts as `(1, 5)`, so both arrays are stretched and `a - b` has shape `(5, 5)`: every item of `a` minus every item of `b`. The mean of that table happens to equal the difference of the two averages, so even the final number looks right. With squares, as in `((a - b) ** 2).mean()`, it would be wrong. This is a very common bug in training code.
# <!-- END SOLUTION -->
#
# **B.** Why can NumPy add a million numbers so much faster than a Python loop, when the additions are the same?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Python checks the type of each item, picks the right operation and makes a new object for each result, a million times. In a NumPy array every item has the same dtype and they lie side by side in memory, so the checks happen once and a compiled loop does the rest.
# <!-- END SOLUTION -->
#
# **C.** You set a seed and get the same result every time you run your experiment. Does that make the result reliable?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It makes it repeatable, which helps with finding bugs. It may still be a lucky draw. To see how much luck is involved, run it with several seeds and look at the spread, as in Exercise 7.
# <!-- END SOLUTION -->
