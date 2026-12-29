# %% [markdown]
# # Week 4 · Calculus for learning machines
#
# One question carries this week. **If I nudge this a little, how much does that move?**
#
# To **nudge** a number means to change it by a very small amount. Training a model is built on this question. A model holds millions of numbers. Training must know which way to change each one.
#
# You will go through four stops.
#
# 1. **One slope:** how fast one output moves.
# 2. **Rules:** a formula for every slope.
# 3. **Many inputs:** the slopes together form an arrow.
# 4. **A chain of steps:** multiply the slopes, then check them.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS:` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in every picture**
#
# | Color | Meaning |
# |---|---|
# | Blue | a value |
# | Orange (amber) | a slope |
# | Red (rose) | the gradient, and also a mistake, marked with the word |
# | Teal | what a real nudge does (our check) |
# | Green | right, fixed |

# %%
# CORE: load the two libraries.
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, ROSE, TEAL = "#2747D4", "#C77700", "#C62F45", "#0B8A94"
GREEN, GRAY, INK = "#17694A", "#8A92A6", "#1D2233"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _labels(ax, x, y, title):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)


def draw_step():
    xs = np.linspace(-0.3, 2.4, 200)
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.plot(xs, xs ** 2, color=BLUE, lw=2.5)
    ax.plot(xs, 1 + 3 * (xs - 1), color=AMBER, lw=1.8)
    ax.plot([1, 2, 2], [1, 1, 4], color=INK, ls="--", lw=1.4)
    ax.scatter([1, 2], [1, 4], color=BLUE, s=45, zorder=3)
    ax.text(1.5, 0.55, "run h = 1", ha="center", va="top")
    ax.text(2.08, 2.4, "rise 3", va="center")
    ax.text(0.95, 3.6, "slope 3 ÷ 1 = 3", color=AMBER, ha="center")
    ax.set_ylim(-1, 6)
    _labels(ax, "x", "height x²", "A line through two points of the curve")
    plt.show()


def draw_settle():
    xs = np.linspace(-0.3, 2.4, 200)
    fig, ax = plt.subplots(figsize=(5.8, 4))
    ax.plot(xs, xs ** 2, color=BLUE, lw=2.8, label="x²")
    lines = [(1.0, "#E8C27A", "-"), (0.5, "#D9A036", "--"), (0.1, "#A86400", "-.")]
    for h, color, style in lines:
        ax.plot(xs, 1 + (2 + h) * (xs - 1), color=color, ls=style, lw=1.6,
                label=f"h = {h}: slope {2 + h}")
    ax.plot(xs, 1 + 2 * (xs - 1), color=INK, lw=1.4, ls=":", label="tangent: slope 2")
    ax.scatter([1], [1], color=BLUE, s=45, zorder=3)
    ax.set_ylim(-1.8, 6)
    ax.legend(fontsize=9, loc="upper left")
    _labels(ax, "x", "height", "The line settles onto the curve")
    plt.show()


def draw_corner():
    xs = np.linspace(-2, 2, 401)
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(xs, np.abs(xs), color=BLUE, lw=2.8)
    ax.scatter([0], [0], color=BLUE, s=50, zorder=3)
    ax.text(-1.1, 1.45, "slope −1", color=AMBER, ha="left", fontweight="bold")
    ax.text(1.1, 1.45, "slope 1", color=AMBER, ha="right", fontweight="bold")
    ax.text(0, -0.42, "the corner", ha="center")
    ax.set_ylim(-0.6, 2.2)
    _labels(ax, "x", "height |x|", "A corner has no single slope")
    plt.show()


def draw_slopes(xs, height, slope):
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 4.8), sharex=True)
    axes[0].plot(xs, height, color=BLUE, lw=2.5)
    axes[0].set_ylabel("height")
    axes[0].set_title("The function x³/12 − x")
    axes[1].plot(xs, slope, color=AMBER, lw=2.5)
    axes[1].axhline(0, color=GRAY, lw=1)
    _labels(axes[1], "x", "slope", "Its slope at each x")
    for ax in axes:
        for x in [-2, 2]:
            ax.axvline(x, color=GRAY, ls=":", lw=1)
    plt.tight_layout()
    plt.show()


def draw_special(xs, pairs):
    """pairs: list of (name, heights, slopes)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (name, height, slope) in zip(axes, pairs):
        ax.plot(xs, height, color=BLUE, lw=4 if name == "eˣ" else 2.5,
                label="the function")
        ax.plot(xs, slope, color=AMBER, lw=2, ls="--", label="its slope")
        ax.legend(loc="upper left", fontsize=9)
        _labels(ax, "x", "height or slope", name)
    plt.tight_layout()
    plt.show()


def draw_area(f, g, df, dg, title):
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    parts = [(0, 0, f, g, "#DCE2FA", f"old area\n{f:g} × {g:g} = {f * g:g}"),
             (f, 0, df, g, "#F6E3C2", ""), (0, g, f, dg, "#F6E3C2", ""),
             (f, g, df, dg, "#C9CDD8", "")]
    for x, y, w, h, color, text in parts:
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, ec=INK, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center")
    ax.text(f + df + 0.08, g / 2, f"strip\n{df:g} × {g:g} = {df * g:g}",
            color=AMBER, va="center", fontweight="bold")
    ax.text(f / 2, g + dg + 0.1, f"strip {f:g} × {dg:g} = {f * dg:g}",
            color=AMBER, ha="center", va="bottom", fontweight="bold")
    ax.text(f + df + 0.08, g + dg / 2, f"corner {df * dg:g}", va="center")
    ax.set_xlim(-0.1, f + df + 1.3)
    ax.set_ylim(-0.1, g + dg + 0.6)
    ax.set_aspect("equal")
    _labels(ax, "width", "height", title)
    plt.show()


def draw_slices():
    xs = np.linspace(-3, 3, 200)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
    panels = [("x", xs ** 2 + 3, 2, "y = 1 held still", 4),
              ("y", 4 + 3 * xs ** 2, 1, "x = 2 held still", 6)]
    for ax, (name, height, at, held, slope) in zip(axes, panels):
        ax.plot(xs, height, color=BLUE, lw=2.5)
        t = np.array([at - 0.8, at + 0.8])
        ax.plot(t, 7 + slope * (t - at), color=AMBER, lw=2.5)
        ax.scatter([at], [7], color=BLUE, s=50, zorder=3)
        ax.set_ylim(-4, 32)
        ax.text(0, -2.5, f"slope {slope}", color=AMBER, ha="center",
                fontweight="bold")
        _labels(ax, name, "L", f"Move {name} only ({held})")
    plt.tight_layout()
    plt.show()


def _contours(ax, sign, levels):
    gx, gy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2.4, 2.4, 200))
    z = gx ** 2 + sign * gy ** 2 if sign < 0 else gx ** 2 + 3 * gy ** 2
    lines = ax.contour(gx, gy, z, levels=levels, colors=GRAY, linewidths=1)
    ax.clabel(lines, fontsize=8, fmt="%g")
    ax.set_aspect("equal")


def draw_map(points, grads):
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    _contours(ax, 1, [0.5, 2, 4, 7, 11, 16])
    for q, g in zip(points, grads):
        ax.annotate("", xy=q + g / 8, xytext=q, arrowprops=dict(
            arrowstyle="-|>", color=ROSE, lw=2, shrinkA=0, shrinkB=0))
        ax.scatter(*q, color=BLUE, s=30, zorder=3)
    ax.text(2.42, 1.15, "gradient\nat (2, 1)", color=ROSE, va="center", fontsize=9)
    _labels(ax, "x", "y", "L = x² + 3y² from above (arrows: gradient ÷ 8)")
    plt.show()


def draw_rates(degrees, rates, peak):
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(degrees, rates, color=BLUE, lw=2.5, label="rate of each direction")
    ax.axvline(peak, color=ROSE, ls="--", label="direction of the gradient")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_ylim(-8.5, 13)
    ax.set_xticks(range(0, 361, 90))
    ax.legend(loc="upper right", fontsize=9)
    _labels(ax, "direction of the step (degrees)", "change of L per unit",
            "How fast L changes in each direction")
    plt.show()


def draw_saddle():
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    _contours(ax, -1, [-4, -2, -0.5, 0.5, 2, 4, 7])
    ax.scatter([0], [0], color=INK, s=50, zorder=3)
    for dx, dy, word in [(1.3, 0, "up"), (-1.3, 0, "up"),
                         (0, 1.3, "down"), (0, -1.3, "down")]:
        ax.annotate("", xy=(dx, dy), xytext=(0, 0), arrowprops=dict(
            arrowstyle="-|>", color=TEAL, lw=2))
        ax.text(dx * 1.25, dy * 1.25, word, color=TEAL, ha="center",
                va="center", fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=1))
    _labels(ax, "x", "y", "The saddle x² − y²")
    plt.show()


def draw_chain():
    fig, ax = plt.subplots(figsize=(8.4, 1.9))
    boxes = ["x = 1.5", "u = 2x − 1\nu = 2", "v = u²\nv = 4",
             "y = 3 − 0.5 v\ny = 1"]
    for i, text in enumerate(boxes):
        ax.text(3 * i, 0, text, ha="center", va="center", color=BLUE,
                bbox=dict(boxstyle="round,pad=0.6", fc="white", ec=INK, lw=1.5))
    for i, slope in enumerate(["slope 2", "slope 2u = 4", "slope −0.5"]):
        left, right = [(0.55, 2.2), (3.8, 5.45), (6.55, 7.95)][i]
        ax.annotate("", xy=(right, 0), xytext=(left, 0),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.8))
        ax.text((left + right) / 2, 0.42, slope, color=AMBER, ha="center",
                fontweight="bold")
    ax.set_xlim(-0.8, 10.1)
    ax.set_ylim(-0.7, 0.8)
    ax.axis("off")
    ax.set_title("Three steps in a row, at x = 1.5")
    plt.show()


def draw_two_ways():
    xs = np.linspace(0.8, 2.3, 200)
    fig, ax = plt.subplots(figsize=(5.8, 4))
    ax.plot(xs, (2 * xs - 1) ** 2, color=BLUE, lw=2.8, label="f = (2x − 1)²")
    ax.plot(xs, 4 + 10 * (xs - 1.5), color=GRAY, ls="--", lw=1.6,
            label="forward: 1.5 to 2, slope 10")
    ax.plot([1, 2], [1, 9], color=TEAL, lw=2, marker="s",
            label="central: 1 to 2, slope 8")
    ax.plot(xs, 4 + 8 * (xs - 1.5), color=AMBER, ls=":", lw=2.5,
            label="tangent at 1.5, slope 8")
    ax.scatter([1.5, 2], [4, 9], color=BLUE, s=45, zorder=3)
    ax.set_ylim(-3, 12)
    ax.legend(loc="upper left", fontsize=9)
    _labels(ax, "x", "f", "Two ways to nudge (here h = 0.5)")
    plt.show()


def draw_errors(hs, one_side, two_side):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(hs, one_side, "o-", ms=4, color=GRAY, label="forward difference")
    ax.plot(hs, two_side, "s-", ms=4, color=TEAL, label="central difference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    _labels(ax, "step size h", "error of the estimate",
            "The smallest step is not the best")
    plt.show()


def draw_walks(walks):
    """walks: list of (step size, path, losses)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    _contours(axes[0], 1, [0.5, 2, 4, 7, 11, 16])
    looks = [(AMBER, "o"), (GREEN, "s"), (ROSE, "^")]
    for (size, path, losses), (color, mark) in zip(walks, looks):
        for ax, xy in [(axes[0], path.T), (axes[1], (range(len(losses)), losses))]:
            ax.plot(*xy, marker=mark, ms=4, lw=1.2, color=color,
                    label=f"step size {size}")
    axes[1].legend(fontsize=9)
    _labels(axes[0], "x", "y", "Paths on the map")
    _labels(axes[1], "step", "loss L", "Loss after each step")
    plt.tight_layout()
    plt.show()


def draw_data(x, y, w=None):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.scatter(x, y, color=BLUE, s=55, label="measurements", zorder=3)
    if w is not None:
        ax.plot([0, 5.4], [0, 5.4 * w], color=GREEN, lw=2, label=f"y = {w:.2f} x")
    ax.set_xlim(0, 5.5)
    ax.set_ylim(0, 11.5)
    ax.legend(loc="upper left")
    _labels(ax, "x", "y", "Five measurements")
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One slope
#
# **Why now:** week 3 filled matrices with numbers. Training must know which way to change each one. For that we need one idea: the slope.
#
# A **function** takes an input and gives one output. Our first one is $f(x) = x^2$, which reads "x times x". In Python `x ** 2` means $x^2$.

# %%
# CORE: the function of this section.
def f(x):
    return x ** 2

print("f(1) =", f(1.0), "  f(2) =", f(2.0))

# %% [markdown]
# The **slope** says how many units the output rises for each unit the input moves. On a road it is the climb for each meter forward. Here we take two points of the curve.
#
# The **run** is how far we move the input. It is written $h$. The **rise** is how much the output changes. The slope is rise divided by run.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_step()

# %% [markdown]
# That line cuts across the curve. We want the slope **at** $x = 1$. So we make the step smaller. Guess the number that the slopes head for.

# %%
# CORE: step to the right, rise divided by run.
def forward(f, x, h):
    return (f(x + h) - f(x)) / h

for h in [1.0, 0.5, 0.1, 0.01, 0.001, 0.0001]:
    print(f"h = {h:<7}  rise / run = {forward(f, 1.0, h):.6f}")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `def forward(f, x, h):` | A function that gets another function `f`, a point and a step. |
# | `f(x + h) - f(x)` | The rise. |
# | `/ h` | Divides by the run. |
# | `{h:<7}` and `:.6f` | Only for tidy printing: a fixed width, and six decimals. |
#
# The name `forward` says that we step forward only, to the right.
#
# **Notice:** the slopes head for 2. For $x^2$, algebra shows that rise over run is exactly $2x + h$. At $x = 1$ this is $2 + h$. Compare that with each line.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_settle()

# %% [markdown]
# With $h = 0$ the rule would be 0 divided by 0, which has no answer. So we ask where the numbers head. That number is called the **limit**.
#
# The limit of rise over run is the **derivative**. It is written $f'(x)$, read "f prime of x". It is also written $\frac{df}{dx}$, read "d f by d x". Here $f'(1) = 2$.
#
# The line with that slope through the point is the **tangent**. It touches the curve there.
#
# ### A corner
#
# The function $|x|$ drops the minus sign: $|-3| = 3$. Its graph has a corner at 0. What is the slope exactly at the corner? Decide before you run.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_corner()

# %%
# CORE: step to the right and to the left of the corner.
for h in [0.1, 0.001]:
    right = forward(abs, 0.0, h)
    left = forward(abs, 0.0, -h)
    print(f"h = {h:<6} from the right {right}   from the left {left}")

# %% [markdown]
# **Notice:** the two sides never agree. So there is no single number. At a corner the function has no derivative.
#
# ### What the slope is good for
#
# The derivative predicts a small move. At $x = 1$ it is 2. So a nudge of 0.01 should move the output by about $2 \times 0.01 = 0.02$.

# %%
# CORE: the prediction against the real change.
print("predicted:", 2 * 0.01)
print("real:     ", round(f(1.01) - f(1.0), 6))

# %% [markdown]
# **Notice:** the real change is 0.0201. The prediction is very close.
#
# **Keep this:** the derivative says how much the output moves for a small nudge of the input. If it is 2, a nudge of 0.01 moves the output by about 0.02.
#
# ## 2. The slope at every point
#
# **Why now:** you found one slope at one point. Every point has its own.
#
# Forward steps look on one side only. A better estimate steps to **both** sides. It is called the **central difference**. The run is then $2h$.
#
# The step `h` gets a default. `1e-5` is a short way to write a very small number, 0.00001: the 1 stands at the fifth place after the point.

# %%
# CORE: step to both sides, divide by the whole distance.
def central(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

print("slope of x² at 1:", round(central(f, 1.0), 6))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `h=1e-5` | The step if you give none. `1e-5` means 0.00001. |
# | `f(x + h) - f(x - h)` | The rise from the left point to the right point. |
# | `/ (2 * h)` | The whole run is twice the step. |
#
# Now a function with a top and a bottom: $x^3 / 12 - x$. Here $x^3$ means $x \cdot x \cdot x$. NumPy lets us pass many positions at once, as one array.

# %%
# CORE: measure the slope at 200 points.
def cubic(x):
    return x ** 3 / 12 - x

xs = np.linspace(-4, 4, 200)          # 200 numbers from -4 to 4
slopes = central(cubic, xs)
for x in [-4, -2, 0, 2, 4]:
    print(f"x = {x:>2}: height {cubic(x):6.2f}   slope {central(cubic, x):5.2f}")

# %% [markdown]
# **Notice:** the slope is 3 at both ends and 0 at $x = -2$ and $x = 2$. Before you draw, say what the curve does at those two places.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_slopes(xs, cubic(xs), slopes)

# %% [markdown]
# The lower curve is itself a function of $x$. So the derivative is a function too. Read the two pictures together, from left to right.
#
# - Where the upper curve rises, the slope is above 0.
# - Where it falls, the slope is below 0.
# - At the top and at the bottom, the slope is exactly 0.
#
# ### Two special curves
#
# The number **e** is about 2.718. The function $e^x$ means e multiplied by itself x times, and x may also be a fraction. In NumPy it is `np.exp(x)`.
#
# The **sigmoid** is $s(x) = 1 / (1 + e^{-x})$. It squeezes any number into the range from 0 to 1.

# %%
# CORE: define the sigmoid, and measure both slopes.
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

zs = np.linspace(-5, 2, 200)
print("e^1:", np.exp(1).round(4), "  its slope at 1:", central(np.exp, 1.0).round(4))
print("sigmoid slope at 0:", central(sigmoid, 0.0).round(4))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_special(zs, [("eˣ", np.exp(zs), central(np.exp, zs)),
                  ("sigmoid", sigmoid(zs), central(sigmoid, zs))])

# %% [markdown]
# **Notice:** for $e^x$ the dashed slope lies on the curve itself. The number e is chosen for exactly this.
#
# The sigmoid's slope is never above 0.25. Far from 0 it is nearly 0. This matters in section 7.
#
# **Keep this:** where a curve rises, its derivative is above zero. Where it falls, below zero. At a top or a bottom, exactly zero.
#
# ## 3. Rules for slopes
#
# **Why now:** measuring a slope at every point is slow. For common formulas there is a shorter way.
#
# Look at $x^2$ as the area of a square with side $x = 3$. Let the side grow by $h = 0.5$. The new area has two strips and one small corner.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_area(3, 3, 0.5, 0.5, "A square grows by h = 0.5 on each side")

# %% [markdown]
# The slope is the new area divided by $h$. As a formula: $(x + h)^2 = x^2 + 2xh + h^2$. Guess which part disappears when $h$ gets tiny.

# %%
# CORE: two strips and a corner, divided by h.
x = 3.0
for h in [0.5, 0.1, 0.001]:
    strips, corner = 2 * x * h, h * h
    print(f"h = {h:<6} strips {strips / h:.3f} + corner {corner / h:.3f} = "
          f"{(strips + corner) / h:.3f}")

# %% [markdown]
# **Notice:** the strips always give 6. The corner's share shrinks to nothing. So the derivative of $x^2$ is $2x$.
#
# ### A product
#
# Now a rectangle with sides $f = 2$ and $g = 3$. A nudge of 0.1 makes $f$ grow by 0.1 and $g$ by 0.2. So $f' = 1$ and $g' = 2$.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_area(2, 3, 0.1, 0.2, "A rectangle: two different strips")

# %% [markdown]
# Each strip is one side growing, times the other side. So the slope of a product is $f' g + f g'$. This is the **product rule**.
#
# | Rule | Function, then its derivative | Example |
# |---|---|---|
# | a constant | $c \to 0$ | $7 \to 0$ |
# | power | $x^n \to n x^{n-1}$ | $x^3 \to 3x^2$ |
# | sum | $f + g \to f' + g'$ | $x^2 + 5x \to 2x + 5$ |
# | product | $f g \to f' g + f g'$ | $x^2 e^x \to 2x e^x + x^2 e^x$ |
# | exponential | $e^x \to e^x$ | $3 e^x \to 3 e^x$ |
#
# You should never have to believe a rule. Test the product rule on $x^2 e^x$. Also test a common wrong guess: multiply the two derivatives.

# %%
# CORE: the product rule against a wrong guess.
def g(x):
    return x ** 2 * np.exp(x)

x = 1.5
print("measured:              ", round(central(g, x), 4))
print("product rule f'g + fg':", round(2 * x * np.exp(x) + x ** 2 * np.exp(x), 4))
print("wrong guess f'g':      ", round(2 * x * np.exp(x), 4))

# %% [markdown]
# **Notice:** the product rule matches the measured slope. The wrong guess is far off. In the rectangle, $f' g'$ belongs to the tiny corner only.
#
# **Keep this:** the derivative of $x^n$ is n times $x^{n-1}$. Sums are done part by part. A product gives two parts, one for each factor that grows.
#
# ## 4. Powers and their reverse
#
# **Why now:** you have met $x^3$ and $e^x$. Later weeks also use powers such as $2^{-3}$, and the question "which power gives this number?".
#
# In $2^3 = 2 \times 2 \times 2 = 8$, the small 3 is the **power**. It counts the factors. When you multiply $2^3 \cdot 2^2$, there are 3 + 2 factors. Guess each result before you run the cell.

# %%
# CORE: the rules for powers, with numbers.
print("multiply:  ", 2 ** 3 * 2 ** 2, "=", 2 ** (3 + 2))
print("divide:    ", 2 ** 5 / 2 ** 2, "=", 2 ** (5 - 2))
print("minus sign:", 2 ** -3, "=", 1 / 2 ** 3)
print("a half:    ", 9 ** (1 / 2), "because 3 * 3 =", 3 * 3)
print("a third:   ", 8 ** (1 / 3), "because 2 * 2 * 2 =", 2 * 2 * 2)

# %% [markdown]
# **Notice:** a power with a minus sign is 1 divided by the power. A power of one half is a **root**: the number that you multiply by itself.
#
# Now the reverse question. Which power of 2 gives 8? The answer 3 is the **logarithm** of 8 with base 2, written $\log_2 8$. In NumPy it is `np.log2(8)`. For the base e there is `np.log`.

# %%
# CORE: the rules for logarithms, with numbers.
print("which power gives 8:", np.log2(8))
print("a product:", np.log2(8 * 4), "=", np.log2(8) + np.log2(4))
print("a ratio:  ", np.log2(8 / 4), "=", np.log2(8) - np.log2(4))
print("a power:  ", np.log2(8 ** 2), "=", 2 * np.log2(8))
print("1 divided by 8:", np.log2(1 / 8), "=", -np.log2(8))
print("base e:", np.log(np.exp(2)))

# %% [markdown]
# | Rule | With numbers |
# |---|---|
# | Multiply: add the powers | $2^3 \cdot 2^2 = 2^5 = 32$ |
# | Divide: subtract the powers | $2^5 \div 2^2 = 2^3 = 8$ |
# | A minus sign: 1 divided by it | $2^{-3} = 1/8$ |
# | A fraction: a root | $9^{1/2} = 3$ and $8^{1/3} = 2$ |
# | A power of a power: multiply the powers | $(2^3)^2 = 2^6 = 64$ |
# | Logarithm: which power? | $\log_2 8 = 3$ |
# | Log of a product: add | $\log_2(8 \cdot 4) = 3 + 2$ |
# | Log of a ratio: subtract | $\log_2(8 \div 4) = 3 - 2$, and $\log(1/p) = -\log p$ |
# | Log of a power: the power comes to the front | $\log_2(8^2) = 2 \cdot 3$ |
#
# **Keep this:** a logarithm turns multiplying into adding, and a power into a factor.
#
# ## 5. Two inputs
#
# **Why now:** a model has millions of numbers, not one. Start with two.
#
# A **loss** is one number that says how wrong a model is. Our example is $L = x^2 + 3y^2$. We stand at $x = 2$, $y = 1$.
#
# To get one slope, move one input and hold the other still.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_slices()

# %% [markdown]
# Now nudge by 0.01. Does $L$ move more when you nudge $x$, or when you nudge $y$?

# %%
# CORE: nudge one input, hold the other.
def L(p):
    x, y = p
    return x ** 2 + 3 * y ** 2

print("L(2, 1)     =", L([2.0, 1.0]))
print("nudge x:  L =", round(L([2.01, 1.0]), 4))
print("nudge y:  L =", round(L([2.0, 1.01]), 4))

# %% [markdown]
# **Notice:** the change for $x$ is 0.0401, and for $y$ it is 0.0603. Divided by 0.01, that is 4.01 and 6.03. They head for 4 and 6.
#
# The slope for one input, with the others held still, is a **partial derivative**. It is written with a curly d:
#
# $$\frac{\partial L}{\partial x} = 2x \qquad \frac{\partial L}{\partial y} = 6y$$
#
# While $x$ moves, the part $3y^2$ stays the same. So it adds nothing to the first slope. Now one function does this for any number of inputs.

# %%
# CORE: one central difference for each input.
def numerical_gradient(f, p, h=1e-5):
    grad = np.zeros_like(p)
    for i in range(len(p)):
        step = np.zeros_like(p)
        step[i] = h
        grad[i] = (f(p + step) - f(p - step)) / (2 * h)
    return grad

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.zeros_like(p)` | A list of zeros, as long as `p`. |
# | `for i in range(len(p)):` | One round for each input. |
# | `step[i] = h` | Only input number `i` will move. |
# | `f(p + step) - f(p - step)` | The rise from one side to the other. |

# %%
# CORE: nudging against the two formulas.
def grad_L(p):
    x, y = p
    return np.array([2 * x, 6 * y])

p = np.array([2.0, 1.0])              # inputs must be decimal numbers
print("numerical:", numerical_gradient(L, p))
print("formulas: ", grad_L(p))

# %% [markdown]
# **Notice:** both give 4 and 6.
#
# **Keep this:** a partial derivative nudges one input and holds all the others still.
#
# ## 6. The gradient
#
# **Why now:** we have two slopes for two inputs. Put them in one list, and the list turns out to be an arrow.
#
# The list of all partial derivatives is the **gradient**. At $(2, 1)$ it is $(4, 6)$: 4 across and 6 up.
#
# The map below shows $L$ from above. A **contour** is a line through points of equal height. Where the lines are close, the surface is steep.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
spots = [np.array(q) for q in [(2.0, 1.0), (-1.5, 0.8), (0.5, -1.2), (-2.0, -0.4)]]
draw_map(spots, [grad_L(q) for q in spots])

# %% [markdown]
# **Notice:** each arrow crosses its contour at a right angle. But does the arrow really point the steepest way? Do not take it on trust.
#
# We try 360 directions. In each, we take a tiny step of the same length. Then we see which step raises $L$ the most.

# %%
# CORE: 360 directions, one tiny step in each.
degrees = np.arange(360)
angles = np.radians(degrees)
directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)   # (360, 2)
small = 1e-4
rates = np.array([(L(p + small * d) - L(p)) / small for d in directions])

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.radians(degrees)` | NumPy measures angles in a unit called radians. |
# | `np.stack([...], axis=1)` | One row for each direction: (across, up), with length 1. |
# | `L(p + small * d) - L(p)` | The rise for one tiny step in direction `d`. |
# | `/ small` | The rise for each unit of distance. |

# %%
# CORE: the winner of the search against the gradient.
g_p = grad_L(p)
peak = np.degrees(np.arctan2(g_p[1], g_p[0]))     # the angle of the arrow
print("search:   ", degrees[rates.argmax()], "degrees, rate", rates.max().round(2))
print("gradient: ", peak.round(1), "degrees, length", np.linalg.norm(g_p).round(2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rates(degrees, rates, peak)

# %% [markdown]
# **Notice:** the peak sits on the gradient. Its height, 7.21, is the length of the arrow. A quarter turn away, the rate is 0. That is the direction of the contour.
#
# The reason is the **dot product** of week 3: multiply matching entries, then add. The rate in direction $d$ is the dot product of the gradient and $d$:
#
# $$\text{change for each unit} = \frac{\partial L}{\partial x} d_x + \frac{\partial L}{\partial y} d_y$$

# %%
# CORE: the dot product gives the same 360 rates.
by_dot = directions @ g_p                   # one dot product for each row
print("largest gap:", np.abs(rates - by_dot).max().round(4))

# %% [markdown]
# **Notice:** the gap is tiny. It comes from the size of the step.
#
# ### One step downhill
#
# To make $L$ fall as fast as possible, step **against** the gradient. We subtract 0.1 times the gradient. Guess the new loss.

# %%
# CORE: one step against the gradient.
new_p = p - 0.1 * grad_L(p)
print("new point:", new_p)
print("loss: before", L(p), "  after", round(L(new_p), 4))

# %% [markdown]
# **Notice:** the loss falls from 7 to 3.04. The arrow does not point straight at the lowest point here. It points the steepest way from where we stand.
#
# ### A flat point that is not a bottom
#
# Take $x^2 - y^2$. What is its gradient at the center $(0, 0)$? Is the center a bottom?

# %%
# CORE: the gradient at the center of x² - y².
def saddle(p):
    return p[0] ** 2 - p[1] ** 2

print("gradient at (0, 0):", numerical_gradient(saddle, np.array([0.0, 0.0])))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_saddle()

# %% [markdown]
# **Notice:** the gradient is zero, yet the surface goes up on two sides and down on two. Such a point is a **saddle**.
#
# **Keep this:** the gradient is the list of all partial derivatives. It points in the direction of the steepest rise. To make a loss fall, step the other way.
#
# ## 7. A chain of steps
#
# **Why now:** a model is a long row of steps. A nudge at the start must pass through all of them.
#
# Think of three gears. One turn of A turns B twice. One turn of B turns C four times. So one turn of A turns C $2 \times 4 = 8$ times.
#
# Our chain has three steps: $u = 2x - 1$, then $v = u^2$, then $y = 3 - 0.5 v$. We start at $x = 1.5$.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_chain()

# %%
# CORE: the whole chain as one function.
def chain(x):
    u = 2 * x - 1
    v = u ** 2
    return 3 - 0.5 * v

print("y at x = 1.5:", chain(1.5))

# %% [markdown]
# Each step has its own slope: 2, then $2u = 4$, then $-0.5$. What happens to $y$ when $x$ moves by 0.1? Decide first.

# %%
# CORE: follow one nudge through the three steps.
x, nudge = 1.5, 0.1
u0, u1 = 2 * x - 1, 2 * (x + nudge) - 1
print("u moves by", round(u1 - u0, 4))
print("v moves by", round(u1 ** 2 - u0 ** 2, 4))
print("y moves by", round(chain(x + nudge) - chain(x), 4))

# %% [markdown]
# **Notice:** $x$ moves by 0.1. Then $u$ moves by 0.2, $v$ by 0.84 and $y$ by $-0.42$. Each step receives what the step before has already changed.
#
# So the slopes **multiply**. This is the **chain rule**:
#
# $$\frac{dy}{dx} = \frac{dy}{dv} \cdot \frac{dv}{du} \cdot \frac{du}{dx} = (-0.5) \times 4 \times 2 = -4$$
#
# ### A mistake: adding the slopes
#
# Someone adds the three slopes. The next cell has that one wrong line. Compare its promise with the real change, $-0.42$.

# %%
# CORE: the wrong line, and what it promises.
slope = 2 + 4 + (-0.5)                      # mistake: the slopes are added
print("slope:", slope)
print("promise for a nudge of 0.1:", round(slope * 0.1, 4))
print("real change:               ", round(chain(1.6) - chain(1.5), 4))

# %% [markdown]
# **Notice:** the promise is $+0.55$. The size is wrong, and the direction too. Now the repaired line.

# %%
# CORE: the fix, multiply the slopes.
slope = 2 * 4 * (-0.5)                      # fixed
print("slope:", slope)
print("promise for a nudge of 0.1:", round(slope * 0.1, 4))
print("measured slope:            ", round(central(chain, 1.5), 4))

# %% [markdown]
# **Notice:** the fixed slope is $-4$. It promises $-0.4$, close to the real $-0.42$.
#
# ### A promise for small nudges only
#
# A derivative is a promise about **small** changes. Watch the promise wear off as the nudge grows.

# %%
# CORE: predicted against real, for growing nudges.
for nudge in [0.001, 0.01, 0.1, 0.5, 1.0]:
    real = chain(1.5 + nudge) - chain(1.5)
    print(f"nudge {nudge:<6} predicted {-4 * nudge:8.4f}   real {real:8.4f}")

# %% [markdown]
# **Notice:** at a nudge of 0.01 the two are $-0.04$ and $-0.0402$. At a nudge of 1 they are far apart.
#
# ### One zero stops the nudge
#
# At $x = 0.5$ we get $u = 0$. So the middle slope $2u$ is 0. What is the product? The cell also tries $x = -0.5$.

# %%
# CORE: the product of the slopes at two other points.
for x in [0.5, -0.5]:
    u = 2 * x - 1
    print(f"x = {x:>4}: slopes 2, {2 * u}, -0.5   product {2 * (2 * u) * -0.5}")

# %% [markdown]
# **Notice:** one slope of 0 makes the whole product 0. At $x = -0.5$ the product is 4: $y$ rises 4 units for each unit of $x$. In the first line, `-0.0` is 0.
#
# ### A worked example: the sigmoid
#
# Split the sigmoid into two steps: $u = 1 + e^{-x}$, then $s = 1 / u$. Their slopes are $-e^{-x}$ and $-1 / u^2$.

# %%
# CORE: the sigmoid at x = 0, one step at a time.
x = 0.0
u = 1 + np.exp(-x)
s = 1 / u
first, second = -np.exp(-x), -1 / u ** 2
print("e^-x =", np.exp(-x), "  u =", u, "  s =", s)
print("slopes:", first, "and", second, "  product:", first * second)

# %% [markdown]
# **Notice:** $(-1) \times (-0.25) = 0.25$. Also $s (1 - s) = 0.5 \times 0.5 = 0.25$. This is no accident. Algebra gives $s' = s (1 - s)$ at every point. Check it.

# %%
# CORE: chain rule, short formula and nudging.
pts = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
us = 1 + np.exp(-pts)
by_chain = (-1 / us ** 2) * (-np.exp(-pts))
short = sigmoid(pts) * (1 - sigmoid(pts))
print("x:      ", pts)
print("chain:  ", by_chain)
print("s(1-s): ", short)
print("nudging:", central(sigmoid, pts))

# %% [markdown]
# **Notice:** the three rows agree.
#
# The slope is at most 0.25. So two sigmoids in a row let at most $0.25 \times 0.25$ of a nudge through. Now put ten in a row. Guess how much is left.

# %%
# CORE: feed each sigmoid into the next, multiply the slopes.
value, product = 0.0, 1.0
for layer in range(1, 11):
    value = sigmoid(value)
    product = product * value * (1 - value)     # s (1 - s) of this step
    if layer in (1, 2, 5, 10):
        print(f"after {layer:2d}: product {product:.2e}   "
              f"at most {0.25 ** layer:.2e}")

# %% [markdown]
# Here `e-07` moves the decimal point seven places to the left. After two steps at most 0.0625 is left. After ten, at most 0.00000095, about one millionth.
#
# The first layers of a deep network built like this get almost no signal to learn from. Week 11 is about ways around it.
#
# **Keep this:** along a chain of steps, the slopes multiply. One slope of 0 stops the nudge.
#
# ## 8. Check your formulas
#
# **Why now:** you can now write slopes by formula. How do you find out that a formula is wrong?
#
# A slope from a formula is called **analytic**. A slope from nudging is called **numerical**. Comparing the two is called **gradient checking**.
#
# Our example is $f = (2x - 1)^2$ at $x = 1.5$. First look at the two ways to nudge. The step is large here, so that you can see it.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_ways()

# %%
# CORE: the formula against both nudges, with h = 0.1.
def square_of_line(x):
    return (2 * x - 1) ** 2

formula = 2 * (2 * 1.5 - 1) * 2              # outer slope times inner slope
print("formula:", formula)
print("forward:", round(forward(square_of_line, 1.5, 0.1), 4))
print("central:", round(central(square_of_line, 1.5, 0.1), 4))

# %% [markdown]
# **Notice:** the central difference gives 8, like the formula. The forward one gives 8.4. The bend of the curve is the same on both sides, so it cancels.
#
# The one-sided way is off by $4h$ for this function. At $x = 0.5$ the true slope is 0. What will it report there?

# %%
# CORE: the one-sided error at the bottom of the curve.
for h in [0.5, 0.1, 0.01]:
    one = forward(square_of_line, 0.5, h)
    two = central(square_of_line, 0.5, h)
    print(f"h = {h:<5} forward {one:.4f}   central {two:.4f}")

# %% [markdown]
# **Notice:** the forward difference reports 4 times $h$. The central difference reports 0.
#
# ### A factor is missing
#
# Someone writes the slope as $2 (2x - 1)$. The inner factor 2 is gone. The formula runs without any error message.

# %%
# CORE: the wrong formula, found by the nudge.
formula = 2 * (2 * 1.5 - 1)                  # mistake: the factor 2 is missing
nudge = central(square_of_line, 1.5)
print("formula:", formula)
print("nudging:", round(nudge, 4))

# %% [markdown]
# **Notice:** the formula says 4 and the nudge says 8. Trust the nudge: it runs the function itself and knows no formula. Now the repair.

# %%
# CORE: the fix, times the inner slope 2.
formula = 2 * (2 * 1.5 - 1) * 2              # fixed
print("formula:", formula)
print("nudging:", round(central(square_of_line, 1.5), 4))

# %% [markdown]
# **Notice:** both say 8. The forgotten inner slope is the most common mistake with the chain rule.
#
# ### A checker for several inputs
#
# A checker compares the two gradients at a few random points. It reports the largest **relative** gap. That is the size of the gap divided by the size of the gradients.
#
# A gap of 0.001 is small when the gradient is 1,000. It is huge when the gradient is 0.001.

# %%
# CORE: compare a formula with nudging at random points.
def gradient_check(f, grad, dim, seed=0, points=5):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(points):
        p = rng.normal(size=dim)
        a, n = grad(p), numerical_gradient(f, p)
        size = max(np.linalg.norm(a) + np.linalg.norm(n), 1e-12)
        worst = max(worst, np.linalg.norm(a - n) / size)
    return worst

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.random.default_rng(seed)` | Random numbers. The same seed gives the same ones. |
# | `rng.normal(size=dim)` | A random point with `dim` inputs. |
# | `a, n = ...` | The formula's gradient and the nudged gradient. |
# | `np.linalg.norm(a - n)` | The length of the gap. |
# | `max(..., 1e-12)` | Never divides by zero. |
# | `worst = max(...)` | Keeps the largest relative gap. |
#
# The test function is $f = s(xy) + x^2 y$, with the sigmoid $s$. Each partial derivative has two parts.

# %%
# CORE: a function and its correct gradient.
def f2(p):
    x, y = p
    return sigmoid(x * y) + x ** 2 * y

def grad_f2(p):
    x, y = p
    s = sigmoid(x * y)
    return np.array([s * (1 - s) * y + 2 * x * y,      # inner slope of x*y in x: y
                     s * (1 - s) * x + x ** 2])

# %%
# CORE: the same gradient with one inner slope forgotten.
def grad_f2_wrong(p):
    x, y = p
    s = sigmoid(x * y)
    return np.array([s * (1 - s) + 2 * x * y,          # mistake: "* y" is missing
                     s * (1 - s) * x + x ** 2])

print(f"correct formula: {gradient_check(f2, grad_f2, 2):.0e}")
print(f"wrong formula:   {gradient_check(f2, grad_f2_wrong, 2):.0e}")

# %% [markdown]
# **Notice:** the correct formula agrees to many digits. The wrong one is far off. Below $10^{-6}$ is usually fine. Above $10^{-3}$ there is usually a bug. The repair is `grad_f2`, with `* y` back.
#
# Nudging costs two runs for each input. So a model with a million numbers needs two million runs. Week 8 shows a much cheaper way to get all slopes.
#
# **Keep this:** a formula for a slope can be wrong without a message. Nudge both ways, divide by the whole distance, and compare.
#
# ## 9. How small should the step be?
#
# **Why now:** the check depends on the step $h$. It seems that smaller must be better. Test it.
#
# We use $e^x$ at $x = 1$. We know its true slope exactly: it equals $e$. So we can measure the error of each estimate.

# %%
# CORE: the error of both ways, for three steps.
true = np.exp(1.0)
for h in [0.1, 0.01, 0.001]:
    e1 = abs(forward(np.exp, 1.0, h) - true)
    e2 = abs(central(np.exp, 1.0, h) - true)
    print(f"h = {h:<6} forward error {e1:.1e}   central error {e2:.1e}")

# %% [markdown]
# **Notice:** a step ten times smaller makes the forward error about ten times smaller. It makes the central error about a hundred times smaller. Guess what happens at much smaller steps.

# %%
# CORE: many steps, from 1 down to 0.000000000000001.
hs = 10.0 ** np.arange(-15, 0.1, 0.5)
one_side = np.abs(forward(np.exp, 1.0, hs) - true)
two_side = np.abs(central(np.exp, 1.0, hs) - true)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_errors(hs, one_side, two_side)

# %% [markdown]
# Read the graph from right to left. First the error shrinks. Then it grows again, and the points jump around. To see why, look at the two heights for a tiny step.

# %%
# CORE: two heights that are almost the same.
h = 1e-12
print("height at 1 + h:", f"{np.exp(1 + h):.16f}")
print("height at 1:    ", f"{np.exp(1):.16f}")

# %% [markdown]
# **Notice:** the computer keeps about 16 digits, and the two heights agree in most of them. What is left is rounding noise, divided by a tiny number.
#
# The central difference works well near $h = 10^{-5}$. That is why `central` uses this step. The forward difference does best near $10^{-8}$.
#
# ## 10. Walk downhill
#
# **Why now:** you can get a gradient and check it. So use it, again and again.
#
# Start at $(2, 1)$. Take 15 steps against the gradient. We try three step sizes. Guess what the largest will do.

# %%
# CORE: repeat the step and remember the path.
def walk(step_size, steps=15):
    p = np.array([2.0, 1.0])
    path, losses = [p], [L(p)]
    for _ in range(steps):
        p = p - step_size * grad_L(p)
        path.append(p)
        losses.append(L(p))
    return np.array(path), losses

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `path, losses = [p], [L(p)]` | Two lists, to remember each point and its loss. |
# | `p = p - step_size * grad_L(p)` | The step against the gradient. |
# | `path.append(p)` | Adds the new point to the list. |

# %%
# CORE: three step sizes.
walks = []
for size in [0.02, 0.1, 0.32]:
    path, losses = walk(size)
    walks.append((size, path, losses))
    print(f"step size {size:<5} loss after 15 steps: {losses[-1]:.6f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_walks(walks)

# %% [markdown]
# **Notice:** the smallest step creeps. The middle one gets close to the bottom. The largest jumps back and forth across the valley. Now try a step that is a little larger.

# %%
# CORE: a step size of 0.34.
for steps in [0, 15, 30, 60]:
    print(f"after {steps:2d} steps: loss {walk(0.34, steps)[1][-1]:.2f}")

# %% [markdown]
# **Notice:** the loss falls at first and then grows. The walk moves away from the bottom. Choosing the step size well is the subject of week 6.
#
# ### A machine that learns one number
#
# Here are five measurements. We suspect that $y$ is about $w$ times $x$, for some number $w$. The machine has to find $w$.

# %%
# CORE: the five measurements.
x_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y_data = np.array([2.1, 3.9, 6.2, 7.8, 10.1])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_data(x_data, y_data)

# %% [markdown]
# For each measurement, the model predicts $w x_i$. The number $i$ counts the measurements. The loss is the average of the squared misses:
#
# $$L(w) = \frac{1}{5} \sum_i (w x_i - y_i)^2$$
#
# The sign $\sum$ means "add up over all $i$". The chain rule gives the slope. The square gives $2 (w x_i - y_i)$, and the inner part gives $x_i$.

# %%
# CORE: the loss, its slope by formula, and a check.
def loss(w):
    return ((w * x_data - y_data) ** 2).mean()

def grad_loss(w):
    return (2 * (w * x_data - y_data) * x_data).mean()

print("formula:", round(grad_loss(0.5), 4), "  nudging:", round(central(loss, 0.5), 4))

# %% [markdown]
# **Notice:** the formula passes the check. `.mean()` takes the average of the five numbers. Now let the machine learn. Start at $w = 0$.

# %%
# CORE: eight steps against the slope.
w = 0.0
for step in range(8):
    now = f"step {step}: w = {w:.4f}   loss = {loss(w):8.4f}"
    print(now + f"   slope = {grad_loss(w):8.4f}")
    w = w - 0.03 * grad_loss(w)
print(f"after 8 steps: w = {w:.4f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_data(x_data, y_data, w)

# %% [markdown]
# **Notice:** the machine found that $y$ is about twice $x$. Nobody told it "two". It moved its one number against the slope until the slope was nearly 0.
#
# A language model does this with a huge number of values at once. Its loss measures how surprised it was by the next word.
#
# ## Recap
#
# | Idea | What to remember |
# |---|---|
# | Derivative | What rise over run heads for as the step shrinks. |
# | Rules | $x^n \to n x^{n-1}$. A product gives $f' g + f g'$. |
# | Powers and logarithms | Powers add when you multiply. A logarithm gives the power back. |
# | Partial derivative | Nudge one input, hold the others still. |
# | Gradient | The list of partial derivatives. It points the steepest way up. |
# | Downhill | Step against the gradient, and the loss falls if the step is small. |
# | Chain rule | Along a chain, the slopes multiply. |
# | Check | Central differences find wrong formulas. Very tiny steps drown in noise. |
#
# **Next:** open the practice notebook. You will write `forward`, `central` and `numerical_gradient` yourself, and use them as your judge.
