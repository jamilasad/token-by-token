# %% [markdown]
# # Week 3 · Linear algebra you can see
#
# This notebook rebuilds the lesson in code, one small step per cell. Each operation is written with loops first, so that nothing is hidden, and then with NumPy.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Length, dot product and cosine, by hand and with NumPy
# 2. A tiny set of word vectors, and a search for the most similar word
# 3. Matrices that move a shape
# 4. Matrix multiplication with three loops, and two facts about it
# 5. Projection, and removing a direction
# 6. An experiment: what happens to angles in a thousand dimensions

# %%
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. Vectors
#
# The two vectors of the lesson page. Adding and scaling work item by item, as in week 2.

# %%
a = np.array([3.0, 1.0])
b = np.array([1.0, 2.0])
print("a + b =", a + b)
print("2a    =", 2 * a)
print("-a    =", -a)

# %% [markdown]
# A small helper draws arrows. You do not need to study it. `quiver` is matplotlib's function for arrows.

# %%
def draw_arrows(arrows, limit=5, title=""):
    """arrows: a list of (vector, color, name)."""
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    for v, color, name in arrows:
        ax.quiver(0, 0, v[0], v[1], angles="xy", scale_units="xy", scale=1, color=color, width=0.012)
        ax.annotate(name, (v[0], v[1]), textcoords="offset points", xytext=(6, 6), color=color, fontsize=12)
    ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit); ax.set_aspect("equal")
    ax.axhline(0, color="#999999", lw=0.8); ax.axvline(0, color="#999999", lw=0.8); ax.grid(alpha=0.3)
    ax.set_xlabel("first component"); ax.set_ylabel("second component"); ax.set_title(title)
    plt.show()

draw_arrows([(a, "#2747D4", "a"), (b, "#B7791F", "b"), (a + b, "#17694A", "a + b")], title="Walk along a, then along b")

# %% [markdown]
# ### Length
#
# Square the components, add them up, take the square root.

# %%
def norm(v):
    total = 0.0
    for x in v:
        total = total + x * x
    return total ** 0.5              # raising to the power 0.5 is the square root

print("length of a:", norm(a), "  NumPy:", np.linalg.norm(a))
print("length of (3, 4):", norm([3, 4]))

# %% [markdown]
# ### The dot product
#
# Multiply matching components, then add. Work it out on paper for `a` and `b` first.

# %%
def dot(u, v):
    assert len(u) == len(v), "a dot product needs two vectors of the same size"
    total = 0.0
    for x, y in zip(u, v):
        total = total + x * y
    return total

print("with a loop:", dot(a, b))
print("with NumPy: ", a @ b)

# %% [markdown]
# The sign tells you about the angle. We keep `a` and try three different partners.

# %%
for name, other in [("b, less than 90 degrees", b), ("perpendicular", np.array([-1.0, 3.0])), ("facing away", np.array([-3.0, 0.5]))]:
    print(f"{name:>24}: {a @ other:6.2f}")

# %% [markdown]
# ### Cosine similarity
#
# Divide the lengths out. `np.arccos` goes from a cosine back to its angle (in radians), and `np.degrees` turns that into degrees.

# %%
def cosine(u, v):
    return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))

print("cosine:", cosine(a, b))
print("angle: ", np.degrees(np.arccos(cosine(a, b))), "degrees")
print("make b ten times longer:  dot product", a @ (10 * b), "  cosine", cosine(a, 10 * b))

# %% [markdown]
# The dot product went up tenfold. The cosine did not move.
#
# Let us check the formula $a \cdot b = \lVert a \rVert \lVert b \rVert \cos\theta$ in another way. We build arrows from a chosen length and angle, so that we know the angle without using the dot product, and compare.

# %%
def arrow(length, degrees):
    t = np.radians(degrees)
    return length * np.array([np.cos(t), np.sin(t)])

for d1, d2 in [(10, 70), (0, 90), (20, 200), (45, 45)]:
    u, v = arrow(2.0, d1), arrow(3.0, d2)
    print(f"angle between: {d2 - d1:4d}   dot product {u @ v:6.3f}   2 * 3 * cos {6 * np.cos(np.radians(d2 - d1)):6.3f}")

# %% [markdown]
# ## 2. Words as vectors
#
# Here are eight words with three numbers each. We chose the numbers by hand. You can read them as "how much is this about water", "about money" and "about animals". Real embeddings are learned from text, have hundreds of components, and their components do not come with labels.

# %%
words = ["river", "shore", "boat", "loan", "cash", "bank", "duck", "horse"]
E = np.array([[3.0, 0.1, 0.4],
              [2.4, 0.2, 0.3],
              [2.2, 0.6, 0.0],
              [0.1, 2.8, 0.0],
              [0.2, 2.1, 0.1],
              [1.3, 1.9, 0.1],
              [1.5, 0.0, 2.2],
              [0.2, 0.3, 2.9]])
print("shape:", E.shape, " one row per word")

# %% [markdown]
# To compare every word with every other we need all pairs of rows. First divide each row by its length, so that dot products become cosines. Then one matrix product does all the pairs: row `i` of `U` with column `j` of `U.T`, which is row `j` of `U`.

# %%
U = E / np.linalg.norm(E, axis=1, keepdims=True)       # keepdims, as in week 2
S = U @ U.T
print("U:", U.shape, "  S:", S.shape)

fig, ax = plt.subplots(figsize=(5.4, 4.6))
im = ax.imshow(S, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(words))); ax.set_xticklabels(words, rotation=45, ha="right")
ax.set_yticks(range(len(words))); ax.set_yticklabels(words)
for i in range(len(words)):
    for j in range(len(words)):
        ax.text(j, i, f"{S[i, j]:.1f}", ha="center", va="center", fontsize=8, color="white" if S[i, j] > 0.6 else "black")
ax.set_title("Cosine similarity of every pair of words"); fig.colorbar(im, fraction=0.046)
plt.show()

# %% [markdown]
# The diagonal is 1: every word points the same way as itself. You can see a water block and a money block. "bank" belongs partly to both.
#
# A search engine by meaning is a few lines from here: compare a query with every row and sort.

# %%
def most_similar(word, k=3):
    scores = U @ U[words.index(word)]          # one score per word
    order = np.argsort(scores)[::-1]           # positions from high to low
    return [(words[i], round(float(scores[i]), 2)) for i in order if words[i] != word][:k]

for w in ["river", "bank", "duck"]:
    print(f"{w:>6}:", most_similar(w))

# %% [markdown]
# ## 3. A matrix moves everything
#
# The matrix from the lesson page. First with a loop: one dot product per **row**.

# %%
M = np.array([[2.0, 1.0],
              [0.0, 1.0]])

def matvec(M, v):
    return np.array([dot(row, v) for row in M])

v = np.array([1.0, 2.0])
print("rows dotted with v:   ", matvec(M, v))
print("NumPy:                ", M @ v)
print("mix of the columns:   ", v[0] * M[:, 0] + v[1] * M[:, 1])

# %% [markdown]
# Three ways to get the same answer. The last is the picture to remember: the columns are the places where one step right and one step up land.

# %%
print("one step right lands at", M @ np.array([1.0, 0.0]), " = first column")
print("one step up lands at   ", M @ np.array([0.0, 1.0]), " = second column")

# %% [markdown]
# Now move a whole shape, the letter F. Its corner points are stored one per **row**, so we need the version for rows: transpose, multiply, transpose back. `(M @ P.T).T` is the same as `P @ M.T`.

# %%
F = np.array([[0, 0], [0.4, 0], [0.4, 0.8], [1, 0.8], [1, 1.15], [0.4, 1.15], [0.4, 1.65], [1.3, 1.65], [1.3, 2], [0, 2], [0, 0]])
t = np.radians(45)
moves = {
    "the matrix M": M,
    "rotate by 45 degrees": np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]),
    "flip left and right": np.array([[-1.0, 0.0], [0.0, 1.0]]),
    "flatten": np.array([[1.0, 0.5], [0.5, 0.25]]),
}
print("same result both ways:", np.allclose((M @ F.T).T, F @ M.T))

fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
for ax, (name, T) in zip(axes, moves.items()):
    G = F @ T.T
    ax.plot(F[:, 0], F[:, 1], "--", color="#999999")
    ax.fill(G[:, 0], G[:, 1], color="#17694A", alpha=0.5); ax.plot(G[:, 0], G[:, 1], color="#17694A")
    ax.set_xlim(-2.5, 5); ax.set_ylim(-1.5, 3); ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_title(name, fontsize=10)
plt.show()

# %% [markdown]
# The last one is worth a check. "Flatten" sends different points to the same place, so nothing can undo it.

# %%
flat = moves["flatten"]
print(flat @ np.array([1.0, 0.0]), flat @ np.array([0.0, 2.0]))

# %% [markdown]
# ## 4. Matrix multiplication
#
# Three loops: over the rows of `A`, over the columns of `B`, and over the items of the dot product. The shapes are checked first.

# %%
def matmul(A, B):
    n, k = A.shape
    k2, m = B.shape
    assert k == k2, f"inner sizes differ: {A.shape} and {B.shape}"
    out = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            for q in range(k):
                out[i, j] = out[i, j] + A[i, q] * B[q, j]
    return out

A = np.array([[1, 2, 0], [3, 0, 1]])
B = np.array([[2, 1], [1, 0], [4, 3]])
print(matmul(A, B))
print(A @ B)

# %% [markdown]
# Swap them and you get another shape entirely. Multiply `A` by itself and the inner sizes clash.

# %%
print("B @ A has shape", (B @ A).shape)
print(B @ A)
try:
    A @ A
except ValueError as e:
    print("A @ A ->", e)

# %% [markdown]
# NumPy's message is hard to read. Only its last part matters here: `size 2 is different from 3`. When you see it, print both shapes and compare the inner numbers.
#
# ### Order matters, grouping does not
#
# Take two square matrices, so that both orders exist: a rotation and a stretch.

# %%
R = moves["rotate by 45 degrees"]
Stretch = np.array([[2.0, 0.0], [0.0, 1.0]])
print("R @ Stretch (stretch first):\n", R @ Stretch)
print("Stretch @ R (rotate first):\n", Stretch @ R)

v = np.array([1.0, 1.0])
print("one matrix after the other:", R @ (Stretch @ v), "  combined first:", (R @ Stretch) @ v)

# %%
rng = np.random.default_rng(0)
P, Q, W = rng.normal(size=(3, 4)), rng.normal(size=(4, 5)), rng.normal(size=(5, 2))
print("(PQ)W equals P(QW):", np.allclose((P @ Q) @ W, P @ (Q @ W)), "  shape", (P @ Q @ W).shape)

X, Y = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
print("XY equals YX:      ", np.allclose(X @ Y, Y @ X))

# %% [markdown]
# `np.allclose` asks "equal up to tiny rounding errors?". Computers store decimals with limited digits, so two correct calculations can differ in the last place. Use it in place of `==` for decimals.
#
# Grouping gives the same answer and not the same cost. Multiplying $(n \times k)$ by $(k \times m)$ takes $n \cdot k \cdot m$ multiplications. Count both ways for a long chain that ends in a single column:

# %%
n = 1000
left_first = n * n * n + n * n * 1       # (A B) v
right_first = n * n * 1 + n * n * 1      # A (B v)
print(f"(A B) v: {left_first:,} multiplications")
print(f"A (B v): {right_first:,} multiplications, {left_first / right_first:.0f} times fewer")

# %% [markdown]
# The same freedom to choose the order is behind several tricks for making models faster, and behind the reason why backpropagation (week 8) works from the end to the beginning.
#
# ### Rows of data
#
# In models the vectors are rows. Six tokens with four numbers each, times a `(4, 3)` matrix, gives six vectors of size three.

# %%
tokens = rng.normal(size=(6, 4))
W = rng.normal(size=(4, 3))
out = tokens @ W
print(tokens.shape, "@", W.shape, "->", out.shape)
print("token 2, column 1 by hand:", dot(tokens[2], W[:, 1]), "  from the product:", out[2, 1])

# %% [markdown]
# ## 5. Projection
#
# How much of `b` goes in the direction of `a`? The formula from the page is $t = \frac{a \cdot b}{a \cdot a}$, and the projection is $t\,a$.

# %%
a, b = np.array([3.0, 1.0]), np.array([1.0, 2.0])

def project(b, a):
    return (a @ b) / (a @ a) * a

shadow = project(b, a)
rest = b - shadow
print("projection:", shadow, "  what is left:", rest)
print("rest is perpendicular to a:", np.isclose(rest @ a, 0), "  they add up to b:", np.allclose(shadow + rest, b))
draw_arrows([(a, "#2747D4", "a"), (b, "#B7791F", "b"), (shadow, "#17694A", "projection"), (rest, "#B3261E", "rest")], limit=3.5, title="b = projection + rest")

# %% [markdown]
# ### Removing a direction
#
# Use it on the words. Take the direction "water minus money" as the difference between "river" and "loan". Subtract from every word its projection onto that direction, and compare again. What should happen to the difference between "river" and "loan"?

# %%
direction = E[words.index("river")] - E[words.index("loan")]
unit = direction / np.linalg.norm(direction)
amount = E @ unit                                  # one dot product per word: how far along the direction
E_removed = E - amount[:, None] * unit             # (8, 1) * (3,) -> (8, 3)

for w, before in zip(words, amount):
    print(f"{w:>6}  along the direction: {before:5.2f}")
print("left after removal:", np.allclose(E_removed @ unit, 0))

i, j, k = words.index("river"), words.index("loan"), words.index("horse")
print(f"river and loan:   {cosine(E[i], E[j]):.2f} -> {cosine(E_removed[i], E_removed[j]):.2f}")
print(f"river and horse:  {cosine(E[i], E[k]):.2f} -> {cosine(E_removed[i], E_removed[k]):.2f}")

# %% [markdown]
# Water words had positive amounts, money words negative ones, and "bank" sat near the middle. After removing the direction, "river" and "loan" are nearly the same vector, because the thing that told them apart is gone. Researchers use this operation on real models to test what a direction is for.
#
# ### Coordinates in another basis
#
# Two perpendicular unit vectors form a basis. Put them in the rows of a matrix, and one matrix product gives both new coordinates. The transpose brings you back.

# %%
t = np.radians(25)
basis = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])     # one basis arrow per row
v = np.array([3.0, 2.0])
coords = basis @ v
print("new coordinates:", coords)
print("back again:     ", basis.T @ coords)
print("length before and after:", np.linalg.norm(v), np.linalg.norm(coords))

# %% [markdown]
# ## 6. One step further: a thousand dimensions
#
# Pictures in two dimensions mislead in one respect. Draw many pairs of random vectors and look at the angle between them, in 2, 20 and 1,000 dimensions. Make a guess first: how will the angles be spread?

# %%
rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(6.6, 3.6))
for d, color in [(2, "#B3261E"), (20, "#B7791F"), (1000, "#2747D4")]:
    u, v = rng.normal(size=(5000, d)), rng.normal(size=(5000, d))
    cos = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    angles = np.degrees(np.arccos(cos))
    ax.hist(angles, bins=np.arange(0, 181, 3), density=True, alpha=0.6, color=color, label=f"{d} dimensions")
    print(f"d = {d:4d}: 95% of the angles lie between {np.percentile(angles, 2.5):.0f} and {np.percentile(angles, 97.5):.0f} degrees")
ax.set_xlabel("angle between two random vectors (degrees)"); ax.set_ylabel("share of pairs per degree"); ax.legend()
ax.set_title("In many dimensions, random vectors are almost perpendicular")
plt.show()

# %% [markdown]
# In two dimensions every angle is equally likely. In a thousand, two random vectors are always close to perpendicular: there is a great deal of room. This has a useful consequence. A model with a thousand numbers per word has space for a very large number of directions that hardly interfere with each other. And when you do find a cosine of 0.5 between two long vectors, it is no accident.
#
# ## Recap
#
# - The norm is the length. The dot product is multiply and add. The cosine is the dot product without the lengths.
# - The columns of a matrix are the places where the basic arrows land.
# - Matrix multiplication is a table of dot products, rows of the first with columns of the second. Order matters, grouping does not.
# - A projection splits a vector into a part along a direction and a perpendicular rest.
# - Random vectors in many dimensions are almost perpendicular.
#
# Next: open the practice notebook and write each of these pieces yourself.
