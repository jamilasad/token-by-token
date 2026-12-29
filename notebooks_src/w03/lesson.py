# %% [markdown]
# # Week 3 · Linear algebra you can see
#
# Week 2 worked with blocks of numbers. This week you learn what the numbers can mean.
#
# A list of numbers can be drawn as an arrow. A grid of numbers can move arrows. **Linear algebra** is the math of these two ideas.
#
# You write each operation with loops first, so that nothing is hidden. Then you use NumPy. There are four stops:
#
# 1. Lists as arrows
# 2. Compare two arrows
# 3. Move all arrows
# 4. Shadows and new axes
#
# Before you run a cell, say what you expect it to print.

# %% [markdown]
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS:` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning in the pictures of arrows**
#
# | Color | Meaning |
# |---|---|
# | Blue | the arrow a, and the first column of a matrix |
# | Amber | the arrow b, and the second column of a matrix |
# | Green | a result: a sum, a product, a shadow |
# | Violet | an angle |
# | Rose | a mistake |
# | Teal | a check |
#
# **Ideas you need from week 2:**
#
# - The shape of an array.
# - Picking items by their position.
# - Working on a whole array at once.

# %%
# CORE: load the libraries.
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)   # short decimals when printing

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN, VIOLET = "#2747D4", "#C77700", "#17694A", "#7A3FC4"
ROSE, TEAL, INK, GRAY = "#C62F45", "#0B8A94", "#1B2033", "#8A92A6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def plane(ax, xlim, ylim, title, xlabel="first number", ylabel="second number"):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.grid(alpha=0.25)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def arrow(ax, v, color, name="", at=None, start=(0, 0), ls="-"):
    end = (start[0] + v[0], start[1] + v[1])
    ax.annotate("", xy=end, xytext=start, zorder=3, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=2.2, ls=ls, shrinkA=0, shrinkB=0))
    if name:
        ax.text(*at, name, color=color, ha="center", va="center", fontweight="bold")


def draw_sum(a, b):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4))
    plane(left, (-0.5, 5), (-0.5, 4), "a, then b: the sum")
    arrow(left, a, BLUE, "a", (2.1, 0.25))
    arrow(left, b, AMBER, "b moved to the tip of a", (3.4, 3.5), start=a, ls="--")
    arrow(left, a + b, GREEN, "a + b", (1.5, 2.2))
    plane(right, (-4, 7), (-3, 4), "2a and −a stay on the line of a")
    arrow(right, 2 * a, GREEN, "2a", (6, 2.7))
    arrow(right, a, BLUE, "a", (3, 1.8))
    arrow(right, -a, GREEN, "−a", (-3, -1.8))
    plt.tight_layout()
    plt.show()


def draw_length(a):
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    plane(ax, (-0.5, 4.5), (-0.7, 2), "The length is the long side of a triangle")
    ax.plot([0, a[0], a[0]], [0, 0, a[1]], "--", color=GRAY, lw=2)
    arrow(ax, a, BLUE, "a, length ?", (1.3, 0.95))
    ax.text(1.5, -0.35, f"{a[0]:g} to the right", ha="center")
    ax.text(a[0] + 0.15, a[1] / 2, f"{a[1]:g} up", va="center")
    plt.show()


def draw_signs(a, partners):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (title, other) in zip(axes, partners):
        plane(ax, (-4, 4), (-1.5, 4), title)
        arrow(ax, a, BLUE, "a", (3.3, 0.55))
        tip = other * (1 + 0.55 / np.linalg.norm(other))
        arrow(ax, other, AMBER, "b", tip)
    plt.tight_layout()
    plt.show()


def draw_reach(a, b):
    """Turns both arrows so that a lies on the horizontal axis."""
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    t = np.arccos(a @ b / (la * lb))
    turned = lb * np.array([np.cos(t), np.sin(t)])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    plane(ax, (-0.5, 4), (-0.8, 2.3), "The same two arrows, turned",
          "along a", "at a right angle to a")
    arrow(ax, (la, 0), BLUE, "a", (3.4, 0.25))
    arrow(ax, turned, AMBER, "b", (1.7, 1.85))
    ax.plot([turned[0]] * 2, [0, turned[1]], "--", color=GRAY)
    ax.plot([0, turned[0]], [-0.25, -0.25], color=GREEN, lw=4)
    ax.text(turned[0] / 2, -0.55, "reach of b = ‖b‖ cos θ", ha="center", color=GREEN)
    ax.text(0.65, 0.22, "θ", color=VIOLET, fontsize=13, fontweight="bold")
    s = np.linspace(0, t, 30)
    ax.plot(0.5 * np.cos(s), 0.5 * np.sin(s), color=VIOLET, lw=2)
    plt.show()


def draw_texts(q, texts):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    plane(ax, (-0.3, 5), (-0.3, 7), "A question and three texts",
          "water words", "money words")
    arrow(ax, q, BLUE, "question (3, 1)", (3.7, 0.55))
    spots = {"A": (2.75, 1.45), "B": (3.0, 6.5), "C": (0.5, 3.4)}
    for name, v in texts.items():
        arrow(ax, v, AMBER, f"text {name}", spots[name],
              ls="--" if name != "A" else "-")
    plt.show()


def draw_word_numbers(E, words):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.imshow(E, cmap="Greens", vmin=0, vmax=3.5, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["water", "money", "animals"])
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words)
    for (i, j), x in np.ndenumerate(E):
        ax.text(j, i, f"{x:.1f}", ha="center", va="center",
                color="white" if x > 1.8 else INK)
    ax.set_title("Three numbers for each word")
    ax.set_xlabel("what the number is about")
    ax.set_ylabel("word")
    plt.show()


def draw_cosines(S, words):
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(S, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(words)))
    ax.set_xticklabels(words, rotation=45, ha="right")
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words)
    for (i, j), x in np.ndenumerate(S):
        ax.text(j, i, f"{x:.1f}", ha="center", va="center", fontsize=8,
                color="white" if x > 0.6 else INK)
    ax.set_title("Cosine of every pair of words")
    ax.set_xlabel("word")
    ax.set_ylabel("word")
    fig.colorbar(im, fraction=0.046, label="cosine")
    plt.show()


def draw_move(M, v):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    panels = [("Before", np.eye(2), [(0.9, -0.45), (-0.5, 0.9), (1.3, 2.3)],
               ["(1, 0)", "(0, 1)", "v"]),
              ("After M", M, [(2.1, -0.45), (0.6, 1.35), (4.2, 2.45)],
               ["column 1", "column 2", "M v"])]
    for ax, (title, T, spots, names) in zip(axes, panels):
        plane(ax, (-1, 5), (-0.8, 2.8), title)
        for u, color, name, spot in zip([T[:, 0], T[:, 1], T @ v],
                                        [BLUE, AMBER, GREEN], names, spots):
            arrow(ax, u, color, name, spot)
    plt.tight_layout()
    plt.show()


def draw_moves(F, moves):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.4))
    for ax, (name, T) in zip(axes.ravel(), moves.items()):
        plane(ax, (-2, 5), (-0.5, 2.6), name, "x", "y")
        G = F @ T.T
        ax.plot(F[:, 0], F[:, 1], "--", color=GRAY, label="before")
        ax.fill(G[:, 0], G[:, 1], color=GREEN, alpha=0.4)
        ax.plot(G[:, 0], G[:, 1], color=GREEN, lw=2, label="after")
    axes[0, 0].legend(loc="upper left")
    plt.tight_layout()
    plt.show()


def draw_turn(degrees):
    """The two basic arrows, turned by an angle, on a circle with radius 1."""
    t = np.radians(degrees)
    c, s = np.cos(t), np.sin(t)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    plane(ax, (-1.35, 1.75), (-0.4, 1.45), f"The two basic arrows, turned by {degrees}°",
          "across", "up")
    way = np.linspace(-0.4, np.pi + 0.4, 200)
    ax.plot(np.cos(way), np.sin(way), color=GRAY, lw=1)
    arrow(ax, (c, s), BLUE, f"({c:.2f}, {s:.2f})", (c + 0.42, s + 0.08))
    arrow(ax, (-s, c), AMBER, f"({-s:.2f}, {c:.2f})", (-s - 0.3, c + 0.14))
    ax.plot([c, c], [0, s], "--", color=BLUE, lw=1.5)
    arc = np.linspace(0, t, 40)
    ax.plot(0.35 * np.cos(arc), 0.35 * np.sin(arc), color=VIOLET, lw=2.5)
    ax.text(0.42, 0.08, f"{degrees}°", color=VIOLET, fontweight="bold")
    ax.text(c / 2, -0.17, "cosine", color=BLUE, ha="center")
    ax.text(c + 0.05, s / 2 - 0.05, "sine", color=BLUE)
    plt.show()


def draw_product(A, B):
    """Shows row 0 of A meeting column 0 of B."""
    fig, ax = plt.subplots(figsize=(8, 2.8))
    result = np.full((A.shape[0], B.shape[1]), "?", dtype=object)
    result[0, 0] = int(A[0] @ B[:, 0])
    blocks = [(0.0, A, "A (2, 3)", BLUE, lambda r, c: r == 0),
              (3.9, B, "B (3, 2)", AMBER, lambda r, c: c == 0),
              (6.8, result, "A B (2, 2)", GREEN, lambda r, c: r == 0 and c == 0)]
    for x0, grid, title, color, hit in blocks:
        for (r, c), x in np.ndenumerate(grid):
            ax.add_patch(plt.Rectangle((x0 + c, 2 - r), 1, 1, ec=color, lw=1.5,
                                       fc=color if hit(r, c) else "white",
                                       alpha=0.25 if hit(r, c) else 1))
            ax.text(x0 + c + 0.5, 2.5 - r, str(x), ha="center", va="center")
        ax.text(x0 + grid.shape[1] / 2, 3.35, title, ha="center", color=color,
                fontweight="bold")
    ax.text(3.45, 2, "@", ha="center", va="center", fontsize=14)
    ax.text(6.35, 2, "=", ha="center", va="center", fontsize=14)
    ax.set_xlim(-0.2, 9)
    ax.set_ylim(-0.2, 3.8)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def draw_steps(F, v, steps, color=GREEN):
    """steps: a list of (title, matrix that has acted so far)."""
    fig, axes = plt.subplots(1, len(steps), figsize=(3.6 * len(steps), 2.8))
    for ax, (title, T) in zip(np.atleast_1d(axes), steps):
        plane(ax, (-4.5, 3), (-0.6, 3.7), title, "x", "y")
        G = F @ T.T
        ax.fill(G[:, 0], G[:, 1], color=color, alpha=0.35)
        ax.plot(G[:, 0], G[:, 1], color=color, lw=2)
        arrow(ax, T @ v, INK)
        x, y = T @ v
        tip = f"arrow at ({x:g}, {y:g})".replace("-", "−")
        ax.text(-4.2, 3.1, tip, fontweight="bold")
    plt.tight_layout()
    plt.show()


def draw_rows(X, names):
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.imshow(X, cmap="Greens", vmin=0, vmax=3.5, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["water", "money", "animals"])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for (i, j), x in np.ndenumerate(X):
        ax.text(j, i, f"{x:.1f}", ha="center", va="center",
                color="white" if x > 1.8 else INK)
    ax.set_title("X: one row for each word")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    plt.show()


def draw_shadow(a, b, shadow=None):
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    plane(ax, (-1.2, 4.2), (-0.7, 2.6), "The shadow of b on the line of a")
    ax.plot([-1.2, 4.2], [-0.4, 1.4], ":", color=GRAY, lw=1.5)
    arrow(ax, a, BLUE, "a", (3.2, 0.65))
    arrow(ax, b, AMBER, "b", (1.1, 2.3))
    if shadow is None:
        ax.text(2.6, 1.9, "light falls straight\nonto the line", ha="center", fontsize=9.5)
        ax.annotate("", xy=(1.75, 0.75), xytext=(1.4, 1.8),
                    arrowprops=dict(arrowstyle="->", color=GRAY, ls="--"))
    else:
        arrow(ax, shadow, GREEN, "shadow", (1.8, 0.1))
        arrow(ax, b - shadow, GREEN, "rest", (-0.75, 1.0), ls="--")
        ax.plot([shadow[0], b[0]], [shadow[1], b[1]], color=GRAY, lw=1)
    plt.show()


def draw_amounts(words, amounts):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.barh(range(len(words)), amounts, color=GREEN)
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("amount along the direction (negative: money, positive: water)")
    ax.set_ylabel("word")
    ax.set_title("One dot product for each word")
    plt.show()


def draw_basis(v, degrees):
    t = np.radians(degrees)
    e1 = np.array([np.cos(t), np.sin(t)])
    e2 = np.array([-np.sin(t), np.cos(t)])
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    plane(ax, (-1.5, 4), (-0.7, 3.2), f"One arrow, a basis turned by {degrees}°")
    for e, color, name, spot in [(e1, BLUE, "new first axis", (2.5, 0.55)),
                                 (e2, AMBER, "new second axis", (0.45, 1.75))]:
        line = np.outer([-1, 4], e)
        ax.plot(line[:, 0], line[:, 1], ":", color=color, lw=1.2)
        arrow(ax, e, color, name, spot)
        foot = (v @ e) * e
        ax.plot([v[0], foot[0]], [v[1], foot[1]], "--", color=GRAY, lw=1)
        ax.plot(*foot, "o", color=GREEN, ms=8, zorder=4)
    arrow(ax, v, INK, "v", (3.3, 2.25))
    plt.show()


def draw_angles(angles):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for (d, x), color, ls in zip(angles.items(), [GRAY, AMBER, BLUE], [":", "--", "-"]):
        ax.hist(x, bins=np.arange(0, 181, 3), density=True, histtype="step",
                color=color, ls=ls, lw=2, label=f"{d} numbers in each vector")
    ax.set_xlabel("angle between two random vectors (degrees)")
    ax.set_ylabel("share of pairs per degree")
    ax.set_title("With many numbers, most angles are near 90°")
    ax.set_ylim(0, 0.23)
    ax.legend(loc="upper left")
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. A list and an arrow
#
# **Why now:** week 2 handled lists of numbers. A picture tells you what a list means.
#
# A **vector** is a list of numbers. Each number is a **component**. The count of the numbers is the **dimension**.
#
# The vector (3, 1) can also be an arrow: 3 steps right, then 1 step up. The arrow starts at the point (0, 0), called the **origin**.
#
# Two vectors stay with us all week: `a` = (3, 1) and `b` = (1, 2). Guess `a + b` before you run the cell.

# %%
# CORE: add two vectors, and scale one.
a = np.array([3.0, 1.0])
b = np.array([1.0, 2.0])
print("a + b =", a + b)
print("2a    =", 2 * a)
print("-a    =", -a)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sum(a, b)

# %% [markdown]
# **Notice:** adding works item by item, as in week 2. In the picture you walk along `a`, then along `b`.
#
# A single number, such as 2, is called a **scalar**. Multiplying by a scalar makes the arrow longer or shorter. A minus sign turns it around.
#
# ### Length
#
# How long is the arrow `a`? It is the long side of a triangle with a right angle.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_length(a)

# %% [markdown]
# Square both short sides and add them: 9 plus 1 is 10. The length is the number that gives 10 when multiplied by itself. That number is the **square root** of 10.
#
# The length of a vector is called its **norm**. The same recipe works for any dimension: square, add, take the root.

# %%
# CORE: the norm, with a loop.
def norm(v):
    total = 0.0
    for x in v:
        total = total + x * x
    return total ** 0.5        # the power 0.5 is the square root

print("length of a:", norm(a), "  NumPy:", np.linalg.norm(a))
print("length of b:", norm(b))
print("length of (3, 4):", norm([3, 4]))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `total = total + x * x` | Adds the square of one component. |
# | `total ** 0.5` | The square root of the sum. |
# | `np.linalg.norm(a)` | The same length, computed by NumPy. |
#
# **Notice:** `b` is shorter than `a`. In symbols, the length of `a` is written with double bars, $\lVert a \rVert$.
#
# $$\lVert a \rVert = \sqrt{a_1^2 + a_2^2}$$
#
# ## 2. How much do two arrows agree?
#
# **Why now:** two words are two arrows. We need one number that says how well they agree.
#
# The **dot product** multiplies matching components, then adds. Work it out on paper for `a` and `b` first.

# %%
# CORE: the dot product, with a loop.
def dot(u, v):
    assert len(u) == len(v), "a dot product needs two vectors of the same size"
    total = 0.0
    for x, y in zip(u, v):
        total = total + x * y
    return total

print("with a loop:", dot(a, b))
print("with NumPy: ", a @ b)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `assert len(u) == len(v)` | Stops with a message when the sizes differ. |
# | `zip(u, v)` | Gives the pairs: first with first, second with second. |
# | `total = total + x * y` | Here 3 times 1, then 1 times 2. |
# | `a @ b` | `@` is NumPy's sign for this kind of product. |
#
# Now keep `a` and try three partners. **Perpendicular** means at a right angle, which is 90 degrees.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_signs(a, [("less than 90°", b), ("a right angle", np.array([-1.0, 3.0])),
               ("pointing away", np.array([-3.0, 0.5]))])

# %% [markdown]
# Guess the sign of each dot product before you run the cell.

# %%
# CORE: the sign of the dot product.
print("less than 90 degrees:", dot(a, [1.0, 2.0]))
print("a right angle:       ", dot(a, [-1.0, 3.0]))
print("pointing away:       ", dot(a, [-3.0, 0.5]))

# %% [markdown]
# **Notice:** positive means the arrows agree. Zero means a right angle. Negative means they point apart.
#
# ### The second formula
#
# The dot product can also be found from the two lengths and the angle θ between the arrows. θ is the Greek letter "theta".
#
# The **cosine** of an angle, written cos θ, is a number from −1 to 1. Take an arrow of length 1 at that angle. The cosine is how far it reaches along the first axis.
#
# So an arrow `b` reaches $\lVert b \rVert \cos\theta$ along the direction of `a`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_reach(a, b)

# %% [markdown]
# Now `a` is $(\lVert a \rVert, 0)$. In the dot product, the second number of `b` is multiplied by 0. Only the reach is left:
#
# $$a \cdot b = \lVert a \rVert\,\lVert b \rVert \cos\theta$$
#
# Turning both arrows together changes no length. The squared length of $a - b$ is $\lVert a \rVert^2 + \lVert b \rVert^2 - 2\,a \cdot b$. Three of these four parts are lengths. So the fourth part, the dot product, does not change either.
#
# Let us check this. We build arrows from a chosen length and angle. Then we know the angle without using the dot product.

# %%
# CORE: build an arrow from its length and its angle.
def make_arrow(length, degrees):
    t = np.radians(degrees)          # degrees -> the unit NumPy wants
    return length * np.array([np.cos(t), np.sin(t)])

# %% [markdown]
# The tip of an arrow of length 1 lies `np.cos(t)` across and `np.sin(t)` up: the cosine and the **sine** of its angle. Section 6 draws this.
#
# NumPy measures angles in **radians**, another unit for angles. Half a turn, 180 degrees, is π ≈ 3.14 radians. `np.radians` converts degrees into it.

# %%
# CORE: compare the two formulas.
for d1, d2 in [(10, 70), (0, 90), (20, 200), (45, 45)]:
    u, v = make_arrow(2.0, d1), make_arrow(3.0, d2)
    second = 6 * np.cos(np.radians(d2 - d1))      # 2 * 3 * cos
    print(f"angle {d2 - d1:4d}   dot {u @ v:6.3f}   lengths and cos {second:6.3f}")

# %% [markdown]
# **Notice:** the two columns agree in all four rows. A result shown as `-0.000` is zero, apart from a tiny rounding error.
#
# ## 3. Which text is closer?
#
# **Why now:** the dot product mixes direction and length. Sometimes the length only gets in the way.
#
# Count two kinds of words in a text: water words and money words. Each text becomes an arrow. The question is about rivers: (3, 1).
#
# Text A is short and about rivers. Text B is long and about money. Text C is short and about money.

# %%
# CORE: the question and the three texts.
q = np.array([3.0, 1.0])
texts = {"A": np.array([2.0, 1.0]),
         "B": np.array([3.0, 6.0]),
         "C": np.array([1.0, 3.0])}

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_texts(q, texts)

# %% [markdown]
# We want to compare directions only. So divide the dot product by both lengths. The result is the **cosine similarity**:
#
# $$\cos\theta = \frac{a \cdot b}{\lVert a \rVert\,\lVert b \rVert}$$
#
# This is the second formula of section 2, solved for cos θ.

# %%
# CORE: cosine similarity.
def cosine(u, v):
    top = dot(u, v)
    return top / (norm(u) * norm(v))

for name, t in texts.items():
    top, length, score = dot(q, t), norm(t), cosine(q, t)
    print(f"text {name}: dot {top:4.1f}   length {length:.2f}   cosine {score:.2f}")

# %% [markdown]
# **Notice:** text A wins with 0.99. It points almost the same way as the question.
#
# ### A run with a mistake
#
# In the next cell the division is left out. Which text comes first now: A, B or C?

# %%
# CORE: MISTAKE. The line that divides is left out.
def broken_cosine(u, v):
    top = dot(u, v)
    return top                 # should be: top / (norm(u) * norm(v))

ranking = sorted(texts, key=lambda name: broken_cosine(q, texts[name]), reverse=True)
for name in ranking:
    print(f"text {name}: {broken_cosine(q, texts[name]):.0f}")

# %% [markdown]
# **Notice:** the long money text B comes first, only because it is long. Python shows no error.
#
# `sorted(..., reverse=True)` puts the highest score first. `lambda name:` is a tiny function that gives the score of one name.

# %%
# CORE: REPAIRED. Rank with the division.
ranking = sorted(texts, key=lambda name: cosine(q, texts[name]), reverse=True)
for name in ranking:
    print(f"text {name}: {cosine(q, texts[name]):.2f}")

# %% [markdown]
# A is first again. Cosine similarity divides the lengths out. What is left depends only on the directions.
#
# ### The angle, and unit vectors
#
# `np.arccos` goes from a cosine back to its angle, in radians. `np.degrees` turns that into degrees. Guess what happens to each number when `b` gets ten times longer.

# %%
# CORE: the angle between a and b, and a much longer b.
print("cosine of a and b:", round(cosine(a, b), 2))
print("angle in degrees: ", round(np.degrees(np.arccos(cosine(a, b))), 1))
print("10 times longer b: dot", dot(a, 10 * b), "  cosine", round(cosine(a, 10 * b), 2))

# %% [markdown]
# **Notice:** the dot product went from 5 to 50. The cosine did not move.
#
# A **unit vector** has length 1. Divide any vector by its length, and you get one. Its direction stays the same.

# %%
# CORE: unit vectors.
ua = a / norm(a)
ub = b / norm(b)
print("unit vector of a:", ua, "  its length:", round(norm(ua), 3))
print("dot of the unit vectors:", round(dot(ua, ub), 3))
print("cosine of a and b:      ", round(cosine(a, b), 3))

# %% [markdown]
# **Notice:** for unit vectors, the dot product and the cosine are the same number.
#
# Use the cosine when length should not count, as with long and short texts. A model often uses the plain dot product inside, where length can carry information.
#
# ## 4. Words as vectors
#
# **Why now:** now we have a score for two arrows. So we can search words by meaning.
#
# Here are eight words with three numbers each. We chose the numbers by hand: how much is the word about water, money and animals?
#
# Real models learn such lists from text. They are called **embeddings**. They have hundreds of numbers, and the numbers come without labels.

# %%
# CORE: eight words, one row each.
words = ["river", "shore", "boat", "loan", "cash", "bank", "duck", "horse"]
E = np.array([[3.0, 0.1, 0.4], [2.4, 0.2, 0.3], [2.2, 0.6, 0.0],
              [0.1, 2.8, 0.0], [0.2, 2.1, 0.1], [1.3, 1.9, 0.1],
              [1.5, 0.0, 2.2], [0.2, 0.3, 2.9]])
print("shape:", E.shape)

# %% [markdown]
# A grid of numbers with rows and columns is called a **matrix**. `E` has 8 rows and 3 columns.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_word_numbers(E, words)

# %% [markdown]
# We want the cosine of every pair of words. First divide each row by its length, so that each row is a unit vector. Then each dot product is a cosine.
#
# `U.T` is `U` with its rows written as columns. This is called the **transpose**. `U @ U.T` takes the dot product of every row with every row.

# %%
# CORE: all pairs at once.
U = E / np.linalg.norm(E, axis=1, keepdims=True)    # keepdims, as in week 2
S = U @ U.T
print("U:", U.shape, "  S:", S.shape)
print("river and loan:", round(float(S[0, 3]), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_cosines(S, words)

# %% [markdown]
# **Notice:** the diagonal, from top left to bottom right, is 1. Every word points the same way as itself. There is a water block and a money block. "bank" belongs partly to both.
#
# A search by meaning is a few lines from here. Compare one word with every row, and sort.

# %%
# CORE: the most similar words.
def most_similar(word, k=3):
    scores = U @ U[words.index(word)]          # one score for each word
    order = np.argsort(scores)[::-1]           # positions from high to low
    pairs = [(words[i], round(float(scores[i]), 2)) for i in order]
    return [p for p in pairs if p[0] != word][:k]

for w in ["river", "bank", "duck"]:
    print(f"{w:>6}:", most_similar(w))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `words.index(word)` | The position of the word in the list. |
# | `U @ U[...]` | Eight dot products: every row with that one row. |
# | `np.argsort(scores)[::-1]` | The positions, with the highest score first. |
# | `if p[0] != word` | Leaves out the word itself. |
#
# **Notice:** "bank" is closest to money words, and water words are not far behind. In the practice notebook you write `nearest`, a search like this for any vector.
#
# ## 5. Four numbers move the plane
#
# **Why now:** so far we compared arrows. A model must also change them.
#
# A matrix with 2 rows and 2 columns can move an arrow. The rule: dot each **row** of the matrix with the vector. Each row gives one number of the new arrow.

# %%
# CORE: a matrix moves b, one row at a time.
M = np.array([[2.0, 1.0],
              [0.0, 1.0]])
v = b
print("row 1 with v:", dot(M[0], v))
print("row 2 with v:", dot(M[1], v))
print("M @ v =      ", M @ v)

# %% [markdown]
# `M[0]` is the first row and `M[1]` the second. The arrow (1, 2) moves to (4, 2).
#
# Now ask where the two basic arrows go: (1, 0), one step right, and (0, 1), one step up. Guess, then run.

# %%
# CORE: where the two basic arrows land.
print("(1, 0) lands at", M @ np.array([1.0, 0.0]), " = column 1")
print("(0, 1) lands at", M @ np.array([0.0, 1.0]), " = column 2")
print("mix of the columns:", v[0] * M[:, 0] + v[1] * M[:, 1])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_move(M, v)

# %% [markdown]
# **Notice:** the columns are the places where the two basic arrows land.
#
# `v` = (1, 2) means 1 step along the first basic arrow and 2 along the second. After the move, it is 1 of column 1 and 2 of column 2: again (4, 2).
#
# ### A whole shape
#
# Now move the letter F. Its corner points are stored one per **row** of `F`.
#
# `M @ F.T` needs the points as columns, so we transpose first. A second transpose gives rows again. `F @ M.T` does the same in one step.

# %%
# CORE: the corners of the letter F, moved in two ways.
F = np.array([[0, 0], [0.4, 0], [0.4, 0.8], [1, 0.8], [1, 1.15], [0.4, 1.15],
              [0.4, 1.65], [1.3, 1.65], [1.3, 2], [0, 2], [0, 0]])
print("shape of F:", F.shape)
print("same result both ways:", np.allclose((M @ F.T).T, F @ M.T))

# %% [markdown]
# `np.allclose` asks: are all numbers equal, up to tiny rounding errors? Here are four matrices to try on the F.

# %%
# CORE: four matrices.
t = np.radians(45)
moves = {
    "the matrix M": M,
    "turn by 45 degrees": np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]),
    "flip left and right": np.array([[-1.0, 0.0], [0.0, 1.0]]),
    "flatten": np.array([[1.0, 0.5], [0.5, 0.25]]),
}

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_moves(F, moves)

# %% [markdown]
# **Notice:** straight lines stay straight, evenly spaced lines stay evenly spaced, and the origin stays. A move with these properties is called **linear**.
#
# "Flatten" presses the whole F onto one line. Two different points can then land in the same place.

# %%
# CORE: two points, one landing place.
flat = moves["flatten"]
print(flat @ np.array([1.0, 0.0]))
print(flat @ np.array([0.0, 2.0]))
print("identity:", np.eye(2) @ b)

# %% [markdown]
# **Notice:** both points land at (1, 0.5). No matrix can undo this, so information is lost.
#
# `np.eye(2)` is the **identity** matrix: 1 on the diagonal and 0 elsewhere. It leaves every arrow where it is.
#
# ## 6. Turn an arrow
#
# **Why now:** one of the four matrices turned the F by 45 degrees. It is full of cosines and sines. Where do they come from?
#
# Take an arrow of length 1 that points to the right. Turn it by an angle $\theta$, against the direction of a clock. Its tip then lies $\cos\theta$ across and $\sin\theta$ up.

# %%
# CORE: the tip of an arrow of length 1, at five angles.
for degrees in [0, 30, 45, 90, 180]:
    angle = np.radians(degrees)
    print(f"{degrees:3d} degrees = {angle:.2f} radians   "
          f"across {np.cos(angle):5.2f}   up {np.sin(angle):.2f}")

# %% [markdown]
# **Notice:** at 90 degrees nothing is left across. At 180 degrees the arrow points to the left, so the cosine is −1.
#
# Now turn both basic arrows by 30 degrees. The second one is always a quarter turn ahead of the first. Where does it land?

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_turn(30)

# %% [markdown]
# The first lands on $(\cos\theta, \sin\theta)$ and the second on $(-\sin\theta, \cos\theta)$. In section 5 you saw that the columns of a matrix are the landing places of the two basic arrows. So this matrix turns every arrow:
#
# $$R = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$$

# %%
# CORE: turn the arrow (2, 1) by 30 degrees.
angle = np.radians(30)
turn30 = np.array([[np.cos(angle), -np.sin(angle)],
                   [np.sin(angle),  np.cos(angle)]])
before = np.array([2.0, 1.0])
after = turn30 @ before
print(turn30)
print("(2, 1) lands at", after.round(2))
print("length before and after:", norm(before).round(2), norm(after).round(2))

# %% [markdown]
# **Notice:** the first number is 2 · 0.866 − 1 · 0.5 = 1.232. The length did not change. Week 19 turns arrows in this way to tell a model where a word stands.
#
# **Keep this:** an arrow of length 1 at the angle $\theta$ has its tip at $(\cos\theta, \sin\theta)$. This tip is the first column of the turn matrix. The second column is $(-\sin\theta, \cos\theta)$.
#
# ## 7. Rows meet columns
#
# **Why now:** a model moves thousands of arrows, and it uses many matrices one after another.
#
# To multiply two matrices, dot each row of `A` with each column of `B`. The picture shows the first of these dot products.

# %%
# CORE: two matrices with different shapes.
A = np.array([[1, 2, 0], [3, 0, 1]])
B = np.array([[2, 1], [1, 0], [4, 3]])
print("A:", A.shape, "  B:", B.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_product(A, B)

# %% [markdown]
# The first place is 1·2 + 2·1 + 0·4 = 4. Guess the other three numbers, then run.

# %%
# CORE: matrix multiplication with three loops.
def matmul(A, B):
    n, k = A.shape
    k2, m = B.shape
    assert k == k2, f"inner sizes differ: {A.shape} and {B.shape}"
    out = np.zeros((n, m))
    for i in range(n):                 # each row of A
        for j in range(m):             # each column of B
            for p in range(k):         # each pair inside the dot product
                out[i, j] = out[i, j] + A[i, p] * B[p, j]
    return out

print(matmul(A, B))
print(A @ B)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `n, k = A.shape` | `A` has `n` rows and `k` columns. |
# | `assert k == k2` | The two **inner** sizes must match. |
# | `np.zeros((n, m))` | The result takes the two **outer** sizes. |
# | `out[i, j] + A[i, p] * B[p, j]` | Adds one product of row `i` and column `j`. |
#
# In shapes: $(n \times k)$ times $(k \times m)$ gives $(n \times m)$. The inner size `k` disappears.
#
# What shape is `B @ A`? And does `A @ A` work?

# %%
# CORE: swap the order, then break the shapes.
print("B @ A has shape", (B @ A).shape)
print(B @ A)
try:
    A @ A
except ValueError as e:
    print("A @ A ->", e)

# %% [markdown]
# **Notice:** `B @ A` has shape (3, 3), not (2, 2). `A @ A` fails, because 3 meets 2.
#
# `try` runs a line. If it raises an error, `except` catches it, and here prints the message. Only the end of the message matters: `size 2 is different from 3`.
#
# ## 8. First this, then that
#
# **Why now:** two matrices can be combined. Does it matter which one comes first?
#
# The goal: **first** a quarter turn `R`, **then** a stretch `S` to twice the width. We apply both to `v` = (1, 1) and to the F.

# %%
# CORE: the two movements and the arrow.
R = np.array([[0.0, -1.0], [1.0, 0.0]])    # quarter turn, against the clock
S = np.array([[2.0, 0.0], [0.0, 1.0]])     # twice as wide
v = np.array([1.0, 1.0])
print("first R:", R @ v)
print("then S: ", S @ (R @ v))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_steps(F, v, [("start", np.eye(2)), ("after R", R), ("after R, then S", S @ R)])

# %% [markdown]
# `S @ R @ v` is read from the right: the matrix next to `v` acts first. You can also combine the two matrices into one.

# %%
# CORE: one matrix that does both movements.
both = S @ R
print(both)
print("both @ v:", both @ v)
print("same as one after the other:", np.allclose(both @ v, S @ (R @ v)))

# %% [markdown]
# ### A run with a mistake
#
# The sentence says "first R, then S". So it is tempting to write `R` first. Which matrix moves `v` first in `R @ S @ v`?

# %%
# CORE: MISTAKE. The two matrices are in the wrong order.
print("first S:", S @ v)
print("then R: ", R @ (S @ v))
print("R @ S @ v =", R @ S @ v, "  the goal was (-2, 1)")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_steps(F, v, [("start", np.eye(2)), ("after S", S), ("after S, then R", R @ S)],
           color=ROSE)

# %% [markdown]
# **Notice:** `S` stands next to `v`, so it acts first. The result is (−1, 2). Python shows no error.

# %%
# CORE: REPAIRED. The first movement stands next to v.
print("S @ R @ v =", S @ R @ v)

# %% [markdown]
# Change the order and you usually change the result. For numbers, 2 · 3 equals 3 · 2. For matrices this rule fails.
#
# ### Grouping does not matter
#
# **Grouping** means which product you compute first: (PQ)W or P(QW). The order of the three matrices stays the same.
#
# We test with random matrices. The seed 0 makes the numbers the same in every run, as in week 2.

# %%
# CORE: grouping, and order, with random matrices.
rng = np.random.default_rng(0)
P, Q, W = rng.normal(size=(3, 4)), rng.normal(size=(4, 5)), rng.normal(size=(5, 2))
print("(PQ)W equals P(QW):", np.allclose((P @ Q) @ W, P @ (Q @ W)))
print("shape:", (P @ Q @ W).shape)
X, Y = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
print("XY equals YX:      ", np.allclose(X @ Y, Y @ X))

# %% [markdown]
# **Notice:** use `np.allclose` for decimals, not `==`. Computers store decimals with limited digits, so two correct results can differ in the last place.
#
# Grouping gives the same answer, but not the same cost. Multiplying $(n \times k)$ by $(k \times m)$ takes $n \cdot k \cdot m$ multiplications.
#
# Take two matrices of size 1,000 × 1,000 and one column `v` of size 1,000 × 1. Which grouping is cheaper?

# %%
# CORE: count the multiplications.
n = 1000
left_first = n * n * n + n * n * 1       # (A B) v
right_first = n * n * 1 + n * n * 1      # A (B v)
print(f"(A B) v: {left_first:,}")
print(f"A (B v): {right_first:,}")
print(f"times fewer: {left_first / right_first:.1f}")

# %% [markdown]
# **Notice:** `A (B v)` needs about 500 times fewer multiplications. Several tricks that make models faster use this freedom. So does backpropagation (week 8), which works from the end to the beginning.
#
# ## 9. Many words at once
#
# **Why now:** a model treats many words in one step. In a model, each word is a **row**.
#
# `X` holds three words from section 4. The matrix `W` has two columns. Each column is a **question** to the word.

# %%
# CORE: three words and two questions.
names = ["river", "bank", "loan"]
X = E[[words.index(w) for w in names]]      # pick three rows
W = np.array([[1.0, 0.0],                   # water
              [0.0, 1.0],                   # money
              [1.0, 0.0]])                  # animals
print("X:", X.shape, "  W:", W.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows(X, names)

# %% [markdown]
# The first column of `W` is (1, 0, 1): "water plus animals", a question about nature. The second is (0, 1, 0): "money". Here the matrix stands on the right of the rows: `X @ W`.
#
# In the loop below, the brackets unpack the pair at once: the first item goes to `nature`, the second to `money`.

# %%
# CORE: every word answers every question.
answers = X @ W
print("shape:", answers.shape)
for name, (nature, money) in zip(names, answers):
    print(f"{name:>6}: nature {nature:.1f}   money {money:.1f}")

# %% [markdown]
# **Notice:** (3, 3) times (3, 2) gives (3, 2). There is one row for each word and one column for each question.
#
# A model uses the same shape rule with more numbers. A **token** is a piece of text (week 1). Here are six tokens with four numbers each.

# %%
# CORE: six tokens times a (4, 3) matrix.
tokens = rng.normal(size=(6, 4))
W3 = rng.normal(size=(4, 3))
out = tokens @ W3
print(tokens.shape, "@", W3.shape, "->", out.shape)
print("row 2, column 1 by hand:", round(dot(tokens[2], W3[:, 1]), 3))
print("from the product:       ", round(float(out[2, 1]), 3))

# %% [markdown]
# **Notice:** each number of the result is still one dot product. Rows and columns are counted from 0. The transpose `A.T` turns the shape (2, 3) of `A` into (3, 2).
#
# ## 10. The shadow of an arrow
#
# **Why now:** the dot product says how much two arrows agree. Now we ask which part of `b` lies along `a`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_shadow(a, b)

# %% [markdown]
# The shadow lies on the line of `a`. So it is some number `t` times `a`. The **rest** is `b - t * a`.
#
# The right `t` makes the rest stand at a right angle to `a`. Then the dot product of the rest and `a` is 0.

# %%
# CORE: try some values of t.
for t in [0.0, 0.25, 0.5, 1.0]:
    rest = b - t * a
    print(f"t = {t:4.2f}   rest = {rest}   rest · a = {dot(rest, a):4.1f}")

# %% [markdown]
# **Notice:** the dot product is 0 at `t` = 0.5. It falls from 5 by 10 for each whole step of `t`. Here 5 is $a \cdot b$ and 10 is $a \cdot a$.
#
# $$t = \frac{a \cdot b}{a \cdot a}$$
#
# The shadow $t\,a$ is called the **projection** of `b` onto `a`.

# %%
# CORE: split b into the shadow and the rest.
def split(b, a):
    shadow = dot(a, b) / dot(a, a) * a
    return shadow, b - shadow

shadow, rest = split(b, a)
print("shadow:", shadow, "  rest:", rest)
print("check, rest · a:", dot(rest, a))
print("check, shadow + rest:", shadow + rest)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_shadow(a, b, shadow)

# %% [markdown]
# **Notice:** both checks pass. The rest is at a right angle to `a`, and the two parts add up to `b`.
#
# With a unit vector the formula gets shorter. The dot product with a unit vector is the length of the shadow, with a sign.

# %%
# CORE: the same shadow, with a unit vector.
unit_a = a / norm(a)
print("unit vector:", unit_a)
print("b · unit vector:     ", round(dot(b, unit_a), 3))
print("length of the shadow:", round(norm(shadow), 3))

# %% [markdown]
# ### Removing a direction
#
# Now use this on the words. The arrow from "loan" to "river" is a direction: water minus money. Make it a unit vector. Then each word gets one amount along it.

# %%
# CORE: how far does each word go along "water minus money"?
direction = E[words.index("river")] - E[words.index("loan")]
unit = direction / np.linalg.norm(direction)
amount = E @ unit                    # one dot product for each word
for w, x in zip(words, amount):
    print(f"{w:>6}: {x:5.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_amounts(words, amount)

# %% [markdown]
# **Notice:** water words are positive and "loan" and "cash" are negative. "bank" is near the middle, a little on the money side.
#
# Now subtract from every word its shadow on this direction. What will happen to the cosine of "river" and "loan"?
#
# `amount[:, None]` adds an axis of size 1. The 8 numbers become a column with the shape (8, 1), so every row of `E` gets its own amount.

# %%
# CORE: remove the direction from every word.
E_removed = E - amount[:, None] * unit        # (8, 1) * (3,) -> (8, 3)
print("left along the direction:", np.allclose(E_removed @ unit, 0))
for first, second in [("river", "loan"), ("river", "horse")]:
    i, j = words.index(first), words.index(second)
    before, after = cosine(E[i], E[j]), cosine(E_removed[i], E_removed[j])
    print(f"{first} and {second}: {before:.2f} -> {after:.2f}")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `amount[:, None]` | Turns the 8 amounts into a column, shape (8, 1). |
# | `amount[:, None] * unit` | The 8 shadows, one in each row. |
# | `E - ...` | What is left of each word. |
#
# **Notice:** "river" and "loan" are now nearly the same vector. The thing that told them apart is gone. Researchers remove directions in real models to test what a direction is for.
#
# ## 11. Same arrow, other numbers
#
# **Why now:** a shadow is one number for one direction. Two directions give a full new set of numbers for the same arrow.
#
# The numbers (3, 2) mean: 3 times (1, 0) plus 2 times (0, 1). These two arrows are a choice.
#
# Two unit vectors at a right angle form a **basis**. The numbers of an arrow in a basis are its **coordinates**. Here we turn the basis by 25 degrees.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_basis(np.array([3.0, 2.0]), 25)

# %% [markdown]
# Each new coordinate is a dot product with one basis arrow. Put the basis arrows in the rows of a matrix. Then one product gives both numbers.
#
# Will the length of `v` change?

# %%
# CORE: the coordinates of v in the turned basis.
t = np.radians(25)
basis = np.array([[np.cos(t), np.sin(t)],      # first basis arrow
                  [-np.sin(t), np.cos(t)]])    # second basis arrow
v = np.array([3.0, 2.0])
coords = basis @ v
print("new coordinates:", coords)
print("length before and after:", round(norm(v), 2), round(norm(coords), 2))

# %% [markdown]
# **Notice:** the numbers changed, and the length stayed 3.61. The arrow itself did not move.
#
# The way back is a mix: first coordinate times first basis arrow, plus second times second. The transpose does this mix.

# %%
# CORE: back to the old numbers, then a special basis.
print("back again:", basis.T @ coords)
angle = np.arctan2(2, 3)              # the angle of the arrow (3, 2)
special = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
print("turned by", round(np.degrees(angle), 1), "degrees:", special @ v)

# %% [markdown]
# **Notice:** when the first basis arrow points along `v`, the second coordinate is 0. The first is then the full length.
#
# A model may use 512 numbers for a word. These are coordinates in a basis that training happened to choose. One number alone need not mean anything, but a direction may.
#
# ## 12. One step further: a thousand dimensions
#
# **Why now:** our pictures had two dimensions. Models use many more, and some things change there.
#
# We draw 5,000 pairs of random vectors and measure the angle of each pair. We do it with 2, 20 and 1,000 numbers in each vector. Guess first: how will the angles be spread?

# %%
# CORE: the angles of 5,000 random pairs, for three dimensions.
rng = np.random.default_rng(0)
angles = {}
for d in [2, 20, 1000]:
    u, v = rng.normal(size=(5000, d)), rng.normal(size=(5000, d))
    cos = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    angles[d] = np.degrees(np.arccos(cos))
    low, high = np.percentile(angles[d], [2.5, 97.5])
    print(f"d = {d:4d}: 95% of the angles lie between {low:.0f} and {high:.0f} degrees")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `size=(5000, d)` | 5,000 vectors, one per row, with `d` numbers each. |
# | `(u * v).sum(axis=1)` | One dot product for each pair of rows. |
# | `np.percentile(..., [2.5, 97.5])` | Cuts off the lowest and highest 2.5%. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_angles(angles)

# %% [markdown]
# **Notice:** with 2 numbers, all angles are about equally common. With 1,000 numbers, two random vectors are almost always close to a right angle.
#
# So a model with a thousand numbers per word has room for very many directions. They hardly disturb each other. A cosine of 0.5 between two such vectors is then very unlikely to be chance.
#
# ## Recap
#
# | Idea | What to remember |
# |---|---|
# | Vector | A list of numbers, and also an arrow. The norm is its length. |
# | Dot product | Multiply and add. Zero means a right angle. |
# | Cosine | The dot product with the lengths divided out. |
# | Matrix | Its columns are where the basic arrows land. |
# | Turn | The columns are $(\cos\theta, \sin\theta)$ and $(-\sin\theta, \cos\theta)$. |
# | Matrix product | Rows of the first, dotted with columns of the second. |
# | Order and grouping | Order matters. Grouping does not. |
# | Projection | The shadow of b on a, plus a rest at a right angle. |
# | Basis | The same arrow has other numbers. Lengths and angles stay. |
#
# **Next:** open the practice notebook. You will write `dot`, `cosine`, `nearest`, `matmul` and `split` yourself.
