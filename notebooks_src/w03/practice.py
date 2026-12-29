# %% [markdown]
# # Week 3 · Practice: vectors and matrices
#
# Eight exercises, from a dot product to finding a hidden direction.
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
# ## Exercise 1 · By hand first
#
# Use pencil and paper. For $u = (2, -1, 2)$ and $v = (1, 4, 1)$ fill in the length of $u$, the dot product, and the angle in degrees between them.
#
# <details><summary>Hint</summary>
#
# The length is the square root of $4 + 1 + 4$. If the dot product is zero, you know the angle without a calculator.
#
# </details>

# %%
### BEGIN SOLUTION
length_u = 3
u_dot_v = 0
angle_uv = 90
### END SOLUTION

# %%
u, v = np.array([2.0, -1.0, 2.0]), np.array([1.0, 4.0, 1.0])
assert np.isclose(length_u, np.linalg.norm(u)), "length: square each component (the minus sign disappears), add, take the root"
assert np.isclose(u_dot_v, u @ v), "dot product: 2*1 + (-1)*4 + 2*1"
assert np.isclose(angle_uv, np.degrees(np.arccos(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))))), "angle: which angle has cosine 0?"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Dot product and cosine
#
# Write `dot(u, v)` with a loop (no `@`, no `sum`), and then `cosine(u, v)` using your `dot` for everything, including the lengths. If one of the vectors has length 0, `cosine` should return `0.0`.
#
# <details><summary>Hint</summary>
#
# The length of `u` is `dot(u, u) ** 0.5`: a vector dotted with itself gives its squared length.
#
# </details>

# %%
def dot(u, v):
    ### BEGIN SOLUTION
    total = 0.0
    for x, y in zip(u, v):
        total = total + x * y
    return total
    ### END SOLUTION

def cosine(u, v):
    ### BEGIN SOLUTION
    lengths = dot(u, u) ** 0.5 * dot(v, v) ** 0.5
    if lengths == 0:
        return 0.0
    return dot(u, v) / lengths
    ### END SOLUTION

# %%
assert np.isclose(dot([3, 1], [1, 2]), 5), "3*1 + 1*2 should be 5"
rng = np.random.default_rng(0)
p, q = rng.normal(size=50), rng.normal(size=50)
assert np.isclose(dot(p, q), p @ q), "does not match NumPy on longer vectors"
assert np.isclose(cosine([3, 1], [1, 2]), 0.70710678), "the angle here is 45 degrees"
assert np.isclose(cosine([1, 2], [-2, -4]), -1), "opposite directions should give -1"
assert np.isclose(cosine(p, 7 * p), 1), "length should not matter"
assert cosine([0, 0], [1, 2]) == 0.0, "handle a vector of length 0"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Nearest word
#
# `E` holds one vector per row for the words in `words`. Write `nearest(query, E, words)`: return the word whose vector has the highest cosine similarity with `query`. Compute all the similarities at once, without a loop.
#
# <details><summary>Hint</summary>
#
# `E @ query` gives one dot product per word. Divide by the length of each row (`np.linalg.norm(E, axis=1)`). The length of the query is the same for every word. Does it change which one wins?
#
# </details>

# %%
words = ["river", "shore", "loan", "cash", "duck", "horse"]
E = np.array([[3.0, 0.1, 0.4], [1.2, 0.1, 0.1], [0.1, 2.8, 0.0], [0.4, 1.6, 0.1], [1.5, 0.0, 2.2], [0.2, 0.3, 2.9]])

def nearest(query, E, words):
    ### BEGIN SOLUTION
    scores = E @ query / (np.linalg.norm(E, axis=1) * np.linalg.norm(query))
    return words[int(np.argmax(scores))]
    ### END SOLUTION

# %%
assert nearest(np.array([0.0, 1.0, 0.0]), E, words) == "loan", "pure money should be closest to loan"
assert nearest(np.array([1.0, 0.0, 1.0]), E, words) == "duck", "half water, half animal should be closest to duck"
assert nearest(np.array([1.0, 0.08, 0.08]), E, words) == "shore", "did you forget to divide by the lengths? river has the larger dot product, shore the smaller angle"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Matrix multiplication
#
# Write `matmul(A, B)` using loops and your own `dot`. Raise a `ValueError` when the inner sizes do not match: `raise ValueError("some message")`.
#
# <details><summary>Hint</summary>
#
# Entry `[i, j]` is `dot(A[i], B[:, j])`. The result has as many rows as `A` and as many columns as `B`: start from `np.zeros((A.shape[0], B.shape[1]))`.
#
# </details>

# %%
def matmul(A, B):
    ### BEGIN SOLUTION
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"inner sizes differ: {A.shape} and {B.shape}")
    out = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            out[i, j] = dot(A[i], B[:, j])
    return out
    ### END SOLUTION

# %%
A = np.array([[1.0, 2.0, 0.0], [3.0, 0.0, 1.0]])
B = np.array([[2.0, 1.0], [1.0, 0.0], [4.0, 3.0]])
assert matmul(A, B).shape == (2, 2), f"(2, 3) times (3, 2) should be (2, 2), got {matmul(A, B).shape}"
assert np.allclose(matmul(A, B), [[4, 1], [10, 6]]), f"got\n{matmul(A, B)}"
assert np.allclose(matmul(B, A), B @ A), "the product in the other order is wrong"
X, W = rng.normal(size=(6, 4)), rng.normal(size=(4, 3))
assert np.allclose(matmul(X, W), X @ W), "does not match NumPy"
try:
    matmul(A, A)
    raise AssertionError("(2, 3) times (2, 3) should raise a ValueError")
except ValueError:
    pass
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Build the matrix from a picture
#
# Remember: the columns are the places where $(1, 0)$ and $(0, 1)$ land. Write down three 2 × 2 matrices as NumPy arrays:
#
# - `quarter_turn`: rotates every arrow by 90° counterclockwise (against the clock),
# - `mirror`: reflects everything in the horizontal axis (up becomes down),
# - `both`: does the quarter turn **first** and the mirror **second**. Compute it as a product.
#
# <details><summary>Hint</summary>
#
# After a quarter turn counterclockwise, $(1, 0)$ points up. Where does $(0, 1)$ point? For the last one: the matrix that acts first stands on the right, next to the vector.
#
# </details>

# %%
### BEGIN SOLUTION
quarter_turn = np.array([[0.0, -1.0], [1.0, 0.0]])
mirror = np.array([[1.0, 0.0], [0.0, -1.0]])
both = mirror @ quarter_turn
### END SOLUTION

# %%
right, up = np.array([1.0, 0.0]), np.array([0.0, 1.0])
assert np.allclose(quarter_turn @ right, up), "after a quarter turn, right should point up"
assert np.allclose(quarter_turn @ up, -right), "after a quarter turn, up should point left"
assert np.allclose(mirror @ up, -up) and np.allclose(mirror @ right, right), "the mirror should turn up into down and leave right alone"
assert np.allclose(both @ right, -up), "turn first (right becomes up), then mirror (up becomes down)"
assert np.allclose(both @ up, -right), "check the order of the two matrices"
assert not np.allclose(both, quarter_turn @ mirror), "the other order gives a different matrix"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Projection
#
# Write `split(b, a)`, which returns two vectors `(along, rest)`: the projection of `b` onto `a`, and what is left over. Then write `split_rows(B, a)`, which does the same for every row of a matrix `B` at once, without a loop.
#
# <details><summary>Hint</summary>
#
# $t = \frac{a \cdot b}{a \cdot a}$. For the rows, `t = B @ a / (a @ a)` has shape `(n,)`. To scale `a` once per row you need `t[:, None] * a`, which has shape `(n, d)`.
#
# </details>

# %%
def split(b, a):
    ### BEGIN SOLUTION
    along = (a @ b) / (a @ a) * a
    return along, b - along
    ### END SOLUTION

def split_rows(B, a):
    ### BEGIN SOLUTION
    t = B @ a / (a @ a)
    along = t[:, None] * a
    return along, B - along
    ### END SOLUTION

# %%
along, rest = split(np.array([1.0, 2.0]), np.array([3.0, 1.0]))
assert np.allclose(along, [1.5, 0.5]), f"the projection should be (1.5, 0.5), got {along}"
assert np.allclose(rest, [-0.5, 1.5]), f"the rest should be (-0.5, 1.5), got {rest}"
B, a = rng.normal(size=(7, 5)), rng.normal(size=5)
along, rest = split_rows(B, a)
assert along.shape == rest.shape == (7, 5), "both results should have the shape of B"
assert np.allclose(rest @ a, 0), "every rest should be perpendicular to a"
assert np.allclose(along[3], split(B[3], a)[0]), "row 3 differs from the single-vector version"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Find the hidden direction
#
# An open task. `make_words` builds 200 "word vectors" with 50 random components each. Half of the words are verbs, and all the verbs were pushed a little way along one secret direction. No single component gives it away.
#
# Write `find_direction(X, is_verb)`: return a **unit vector** that estimates the secret direction, using the vectors `X` and the mask `is_verb`. Then write `guess_verbs(X, direction, X_known, is_verb_known)`: return a mask that says which rows of `X` are verbs, by comparing each word's amount along the direction with the midpoint between the two groups of known words.
#
# <details><summary>Hint</summary>
#
# In a group average the random parts nearly cancel, and what the group shares remains. So look at the mean of the verbs minus the mean of the others, and divide by its length. To pick the others, write `X[~is_verb]`: the sign `~` turns every `True` of a mask into `False`, and every `False` into `True`. For the second function, compute the amounts of the known words with `X_known @ direction`, take the mean amount of each group, and use the average of those two means as the threshold.
#
# </details>

# %%
def make_words(seed, n=200, d=50, push=4.0):
    secret = np.random.default_rng(123).normal(size=d)
    secret = secret / np.linalg.norm(secret)
    r = np.random.default_rng(seed)
    is_verb = r.random(n) < 0.5
    X = r.normal(size=(n, d)) + push * is_verb[:, None] * secret
    return X, is_verb, secret

def find_direction(X, is_verb):
    ### BEGIN SOLUTION
    diff = X[is_verb].mean(axis=0) - X[~is_verb].mean(axis=0)      # ~ means "not"
    return diff / np.linalg.norm(diff)
    ### END SOLUTION

def guess_verbs(X, direction, X_known, is_verb_known):
    ### BEGIN SOLUTION
    amounts = X_known @ direction
    threshold = (amounts[is_verb_known].mean() + amounts[~is_verb_known].mean()) / 2
    return X @ direction > threshold
    ### END SOLUTION

# %%
X_known, verb_known, secret = make_words(seed=0)
direction = find_direction(X_known, verb_known)
assert np.isclose(np.linalg.norm(direction), 1), "return a unit vector"
print("cosine between your direction and the secret one:", round(float(direction @ secret), 3))
assert direction @ secret > 0.9, "the estimate should point almost the same way as the secret direction"

X_new, verb_new, _ = make_words(seed=1)                 # words your function has never seen
right = (guess_verbs(X_new, direction, X_known, verb_known) == verb_new).mean()
one_component = [((X_new[:, j] > X_known[:, j].mean()) == verb_new).mean() for j in range(50)]
best_single = max(max(c, 1 - c) for c in one_component)
print(f"correct on new words: {right:.0%}   with the best single component: {best_single:.0%}")
assert right > 0.93, "should classify at least 93% of the new words correctly"
print("✓ Exercise 7")

# %% [markdown]
# One direction separates the two groups almost perfectly, while no single component does. This is the idea behind the "probes" that researchers use to ask what a real model knows about a word.
#
# ## Exercise 8 · Turn an arrow
#
# Write `turn(v, degrees)`: return the vector `v` with two numbers, turned by the angle, against the direction of a clock. Use the turn matrix. Its columns are the places where (1, 0) and (0, 1) land.
#
# <details><summary>Hint</summary>
#
# `np.radians(degrees)` gives the angle in the unit that `np.cos` and `np.sin` want. The first column of the matrix is (cos θ, sin θ). The second is (−sin θ, cos θ). Then multiply the matrix with `v`.
#
# </details>

# %%
def turn(v, degrees):
    ### BEGIN SOLUTION
    t = np.radians(degrees)
    R = np.array([[np.cos(t), -np.sin(t)],
                  [np.sin(t),  np.cos(t)]])
    return R @ np.asarray(v, dtype=float)
    ### END SOLUTION

# %%
assert np.allclose(turn([1, 0], 90), [0, 1]), "(1, 0) turned by 90 degrees should point up: (0, 1)"
assert np.allclose(turn([2, 1], 30), [1.232, 1.866], atol=0.001), "(2, 1) turned by 30 degrees should land at (1.232, 1.866)"
v = np.array([2.0, 1.0])
assert np.isclose(np.linalg.norm(turn(v, 77)), np.linalg.norm(v)), "a turn must not change the length"
assert np.allclose(turn(turn(v, 40), 50), turn(v, 90)), "40 degrees and then 50 degrees should be the same as 90 degrees"
print("✓ Exercise 8")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Two documents about the same topic have word-count vectors that differ in length by a factor of ten, because one document is much longer. Which would you use to compare them, the dot product or the cosine, and why?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The cosine. The long document would get large dot products with everything because its counts are larger, whatever its topic. The cosine divides the lengths out and compares only the proportions of the words, which is what "topic" means here.
# <!-- END SOLUTION -->
#
# **B.** A matrix turns vectors of size 512 into vectors of size 64. What is its shape if the vectors are rows? Can another matrix always undo it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** With row vectors, $(n \times 512)(512 \times 64)$ gives $n \times 64$, so the shape is $512 \times 64$. It cannot be undone in general: many different vectors of size 512 land on the same vector of size 64, as with "Flatten" on the lesson page. Something is lost, and the hope in a model is that training makes it lose what does not matter.
# <!-- END SOLUTION -->
#
# **C.** Why is a dot product with a unit vector a sensible way to ask "how much of this property does the word have?"
#
# <!-- BEGIN SOLUTION -->
# **Answer.** If the property corresponds to a direction, the dot product with a unit vector along it is the length of the word's projection on that direction, with a sign. It is large when the word points far that way, zero when the word is perpendicular to it, and negative when it points the other way.
# <!-- END SOLUTION -->
