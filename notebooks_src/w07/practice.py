# %% [markdown]
# # Week 7 · Practice: one neuron
#
# Seven small exercises. They follow the lesson notebook in the same order.
# At the end you have built and trained both neurons yourself.
#
# **How it works**
#
# 1. Read the task. It is a list of small steps.
# 2. Replace the line `raise NotImplementedError(...)` with your code. Most answers need one to four lines.
# 3. Run your cell, then the check cell under it. A tick (✓) means your code is right.
# 4. If something is wrong, the check prints a message. The message tells you where to look.
# 5. After the check, run the picture cell. It draws what you just computed.
#
# **Stuck?** Open the hint after ten minutes. Still stuck? Read the same part of the lesson notebook, close it, and try again.
# Try not to open the solutions first. You learn by writing, not by copying.
#
# **Colors in every picture**
#
# - Blue: inputs
# - Orange: weights
# - Violet: bias
# - Green: predictions
# - Red: gaps and loss
# - Teal: true values

# %%
# Run this cell first. It loads the libraries and the data.
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# Job 1: predict a number.
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])     # length of a message, in tens of words
y = np.array([3.0, 5.0, 6.0, 8.0, 11.0])    # time to read it, in seconds

# Job 2: answer yes or no.
links = np.array([0, 1, 1, 2, 4, 3, 5, 6, 7, 8], dtype=float)    # number of links in an email
spam = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)     # 1 = spam, 0 = normal
print("Ready.")

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# Run it once and move on. It only holds the code for the pictures.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, VIOLET = "#2747D4", "#C77700", "#6B46C1"
GREEN, RED, TEAL, GRAY = "#17694A", "#C62F45", "#0B8A94", "#8A92A6"
LENGTH, SECONDS = "length of the message, in tens of words", "time to read, in seconds"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "legend.frameon": False})


def _names(ax, xname, yname, title, ycolor="black", xcolor=BLUE):
    ax.set_xlabel(xname, color=xcolor); ax.set_ylabel(yname, color=ycolor); ax.set_title(title)


def draw_parts(x, w, b, z):
    parts = list(np.array(x) * np.array(w)) + [b, z]
    names = [f"input {i + 1}\ntimes weight {i + 1}" for i in range(len(x))] + ["bias", "z\n(all added)"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(names, parts, width=0.5, color=[ORANGE] * len(x) + [VIOLET, GREEN]); ax.axhline(0, color="black", lw=1)
    for i, v in enumerate(parts):
        ax.text(i, v + (0.12 if v >= 0 else -0.12), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top")
    ax.margins(y=0.2); ax.set_title("Add the first bars and you get the green one"); plt.show()


def draw_gaps(x, y, w, b, gap):
    fig, ax = plt.subplots(figsize=(7, 4)); g = np.array([0.4, 5.8])
    ax.plot(g, w * g + b, color=GREEN, lw=2.5, label="the line (predictions)")
    for a, c, k in zip(x, y, gap):
        ax.plot([a, a], [c, c + k], color=RED, lw=3); ax.text(a - 0.09 if k < 0 else a + 0.09, c + k / 2 if abs(k) > 0.9 else c - 0.45, f"{k:+.1f}" if k else "0", color=RED, va="center", ha="right" if k < 0 else "left", fontweight="bold")
    ax.scatter(x, y, color=TEAL, s=75, zorder=3, label="true times"); ax.set_ylim(0, 12.5); ax.set_xlim(0.3, 6); ax.legend(loc="upper left")
    _names(ax, LENGTH, SECONDS, "The red sticks are your gaps"); plt.show()


def draw_squares(gap, loss):
    fig, ax = plt.subplots(figsize=(10, 3.4)); left = 0.0; top = np.abs(gap).max()
    for i, k in enumerate(np.abs(gap)):
        ax.add_patch(plt.Rectangle((left, 0), k, k, fc=RED, alpha=0.25, ec=RED, lw=2)); ax.text(left + k / 2, k + 0.1, f"area {k * k:.2f}", ha="center", color=RED)
        ax.text(left + k / 2, -0.12, f"message {i + 1}", ha="center", va="top", fontsize=9.5); left += max(k, 1.6) + 0.9
    ax.set_xlim(-0.3, left); ax.set_ylim(-0.6, top + 0.7); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"Your loss is the average area: {loss:.2f}"); plt.show()


def draw_slope_one_point(x1, y1, w, b, slope):
    fig, ax = plt.subplots(figsize=(7, 3.9)); g = np.linspace(w - 1.6, w + 2.6, 200); f = lambda k: (k * x1 + b - y1) ** 2
    ax.plot(g, f(g), color=RED, lw=2.5); t = np.array([w - 0.5, w + 0.5]); ax.plot(t, f(w) + slope * (t - w), color="black", lw=2.5, label=f"line with your slope, {slope:.1f}")
    ax.scatter([w], [f(w)], color=ORANGE, s=90, zorder=4, label=f"the current w = {w}"); ax.set_ylim(bottom=-0.5); ax.legend(loc="upper center")
    _names(ax, "weight w", "squared gap of this message", "Your slope touches the curve at the current w", RED, ORANGE); plt.show()


def draw_step(x, y, lines):
    fig, ax = plt.subplots(figsize=(7, 4)); g = np.array([0, 6.0])
    for (name, w, b), c in zip(lines, ["#C9D6CF", "#6FA58D", GREEN]):
        ax.plot(g, w * g + b, color=c, lw=2.5, label=f"{name}: w = {w:.2f}, b = {b:.2f}")
    ax.scatter(x, y, color=TEAL, s=75, zorder=3); ax.legend(loc="upper left"); ax.set_ylim(0, 14.5); _names(ax, LENGTH, SECONDS, "Your steps move the line to the dots"); plt.show()


def draw_sigmoid_and_penalty(sigmoid, penalty):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6)); g = np.linspace(-7, 7, 200); p = np.linspace(0.005, 0.995, 200)
    axes[0].plot(g, sigmoid(g), color=GREEN, lw=2.5); axes[0].axvline(0, color=GRAY, ls="--"); axes[0].axhline(0.5, color=GRAY, ls=":")
    _names(axes[0], "z", "p, the chance of yes", "Your sigmoid", GREEN, "black")
    axes[1].plot(p, [penalty(k, 1.0) for k in p], color=RED, lw=2.5, label="truth is yes (y = 1)"); axes[1].plot(p, [penalty(k, 0.0) for k in p], color=RED, lw=2.5, ls="--", label="truth is no (y = 0)")
    axes[1].legend(loc="upper center"); _names(axes[1], "p, the chance of yes", "penalty", "Your penalty", RED, GREEN); plt.tight_layout(); plt.show()


def draw_classifier(links, spam, w, b, switch):
    fig, ax = plt.subplots(figsize=(7.5, 3.9)); g = np.linspace(-0.7, 9, 300)
    ax.plot(g, 1 / (1 + np.exp(-(w * g + b))), color=GREEN, lw=2.5, label="chance of spam"); ax.plot([switch] * 2, [-0.1, 1.15], color=GRAY, ls="--"); ax.axhline(0.5, color=GRAY, ls=":")
    links = links + 0.17 * np.array([k in links[:i] for i, k in enumerate(links)])     # move equal dots apart
    ax.scatter(links[spam == 0], spam[spam == 0], s=70, fc="white", ec=TEAL, lw=2, zorder=4, label="normal (0)"); ax.scatter(links[spam == 1], spam[spam == 1], s=70, color=TEAL, marker="s", zorder=4, label="spam (1)")
    ax.text(switch + 0.75, 0.3, f"your switch point: {switch:.2f} links"); ax.set_ylim(-0.1, 1.4); ax.legend(loc="upper left", ncol=3)
    _names(ax, "number of links", "chance of spam", "The classifier you trained", GREEN); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## Exercise 1 · One neuron
#
# A neuron multiplies each input by its weight, adds the results, and adds the bias.
#
# Write `neuron(x, w, b)`:
#
# 1. Multiply each input in `x` by its weight in `w`.
# 2. Add the products.
# 3. Add the bias `b`.
# 4. Return the result. It is **one number**.
#
# **Example:** `neuron([1.5, -1.0], [2.0, 0.5], -1.0)` gives `1.5` (with NumPy arrays).
#
# <details><summary>Hint</summary>
#
# `x * w` multiplies the two arrays number by number. `.sum()` adds the results. You can also use `w @ x`, the dot product.
#
# </details>

# %%
def neuron(x, w, b):
    ### BEGIN SOLUTION
    products = x * w
    return products.sum() + b
    ### END SOLUTION

# %%
# CHECK 1
out = neuron(np.array([1.5, -1.0]), np.array([2.0, 0.5]), -1.0)
assert out is not None, "your function gives back nothing: did you forget `return`?"
assert np.ndim(out) == 0, "the result should be one number: did you add the products?"
assert np.isclose(neuron(np.array([0.0, 0.0]), np.array([2.0, 0.5]), -1.0), -1.0), "when all inputs are 0, only the bias should be left"
assert np.isclose(out, 1.5), f"expected 1.5 for the example, got {out}"
assert np.isclose(neuron(np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, -1.0]), 0.5), -1.5), "it should also work with three inputs"
print("✓ Exercise 1   z =", out)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_parts([1.5, -1.0], [2.0, 0.5], -1.0, neuron(np.array([1.5, -1.0]), np.array([2.0, 0.5]), -1.0))

# %% [markdown]
# ## Exercise 2 · The gaps
#
# Now the neuron predicts a number: the time to read a message. With one input it is a line, `w * x + b`.
#
# A **gap** is the prediction minus the true time.
#
# Write `gaps(x, y, w, b)`:
#
# 1. Compute the predictions for all messages in `x`.
# 2. Subtract the true times `y`.
# 3. Return the gaps. There is **one gap per message**, so the shape is `(5,)`.
#
# **Example:** take `w = 1` and `b = 1`. The first prediction is 2 and the true time is 3. So the first gap is `-1`.
#
# <details><summary>Hint</summary>
#
# NumPy works on the whole array at once, so you need no loop. The order matters: prediction first, then minus truth.
#
# </details>

# %%
def gaps(x, y, w, b):
    ### BEGIN SOLUTION
    prediction = w * x + b
    return prediction - y
    ### END SOLUTION

# %%
# CHECK 2
out = gaps(x, y, 1.0, 1.0)
assert out is not None, "your function gives back nothing: did you forget `return`?"
assert np.shape(out) == (5,), f"expected one gap per message, shape (5,), got {np.shape(out)}"
assert not np.allclose(out, [1, 2, 2, 3, 5]), "the signs are the wrong way round: use prediction minus truth"
assert np.allclose(out, [-1, -2, -2, -3, -5]), f"expected -1, -2, -2, -3, -5, got {out}"
assert np.isclose(gaps(x, y, 0.0, 6.6).sum(), 0.0), "the flat line at 6.6 should have gaps that add up to 0"
print("✓ Exercise 2   gaps:", out)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_gaps(x, y, 1.0, 4.0, gaps(x, y, 1.0, 4.0))

# %% [markdown]
# This picture uses another line, `w = 1` and `b = 4`. Some of its gaps are plus and some are minus.
#
# ## Exercise 3 · The mean squared error
#
# If we add the gaps, plus and minus cancel. So we square them first.
#
# Write `mse(x, y, w, b)`:
#
# 1. Get the gaps. Use your function from exercise 2.
# 2. Square each gap.
# 3. Return the average of the squares. It is **one number**.
#
# **Example:** with `w = 1` and `b = 1` the squares are 1, 4, 4, 9, 25. Their average is `8.6`.
#
# <details><summary>Hint</summary>
#
# `gap ** 2` squares every number in the array. `.mean()` takes the average.
#
# </details>

# %%
def mse(x, y, w, b):
    ### BEGIN SOLUTION
    gap = gaps(x, y, w, b)
    return (gap ** 2).mean()
    ### END SOLUTION

# %%
# CHECK 3
out = mse(x, y, 1.0, 1.0)
assert out is not None, "your function gives back nothing: did you forget `return`?"
assert np.ndim(out) == 0, "the loss should be one number: did you take the average?"
assert not np.isclose(out, 43.0), "you added the squares: divide by the number of messages, or use .mean()"
assert not np.isclose(out, 6.76), "you squared the average: square each gap first, then take the average"
assert np.isclose(out, 8.6), f"expected 8.6, got {out}"
assert np.isclose(mse(x, y, 1.9, 0.9), 0.22), "the best line should have a loss of 0.22"
print("✓ Exercise 3   first guess:", round(out, 2), "  best line:", round(mse(x, y, 1.9, 0.9), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_squares(gaps(x, y, 1.0, 4.0), mse(x, y, 1.0, 4.0))

# %% [markdown]
# ## Exercise 4 · The slope for one message
#
# We need to know which way to turn each knob. The slope of the loss tells us.
#
# We start with **one** message. For one message the lesson found:
#
# - slope for `w` = 2 times gap times input
# - slope for `b` = 2 times gap
#
# Write `slopes_one(x1, y1, w, b)`. Here `x1` and `y1` are single numbers.
#
# 1. Compute the gap of this message.
# 2. Compute the slope for `w`.
# 3. Compute the slope for `b`.
# 4. Return both, in this order: `return slope_w, slope_b`.
#
# **Example:** `slopes_one(3.0, 6.0, 1.0, 1.0)` has the gap -2. It gives `(-12.0, -4.0)`.
#
# The check compares your answer with a nudge: it moves each knob by a tiny amount and watches the squared gap.
#
# <details><summary>Hint</summary>
#
# The gap is `w * x1 + b - y1`. Save it in a variable first. Then each slope is one short line.
#
# </details>

# %%
def slopes_one(x1, y1, w, b):
    ### BEGIN SOLUTION
    gap = w * x1 + b - y1
    slope_w = 2 * gap * x1
    slope_b = 2 * gap
    return slope_w, slope_b
    ### END SOLUTION

# %%
# CHECK 4
def squared_gap(x1, y1, w, b):
    return (w * x1 + b - y1) ** 2

out = slopes_one(3.0, 6.0, 1.0, 1.0)
assert out is not None and len(out) == 2, "return two numbers: slope_w, slope_b"
tiny = 0.00001
for x1, y1, w, b in [(3.0, 6.0, 1.0, 1.0), (5.0, 11.0, 1.0, 1.0), (2.0, 5.0, 3.0, 0.0)]:
    slope_w, slope_b = slopes_one(x1, y1, w, b)
    nudge_w = (squared_gap(x1, y1, w + tiny, b) - squared_gap(x1, y1, w - tiny, b)) / (2 * tiny)
    nudge_b = (squared_gap(x1, y1, w, b + tiny) - squared_gap(x1, y1, w, b - tiny)) / (2 * tiny)
    assert np.isclose(slope_b, nudge_b, atol=1e-4), f"slope for b: you say {slope_b}, the nudge says {nudge_b:.2f}"
    assert np.isclose(slope_w, nudge_w, atol=1e-4), f"slope for w: you say {slope_w}, the nudge says {nudge_w:.2f}. Did you multiply by the input?"
print("✓ Exercise 4   slopes for message 3:", out)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_slope_one_point(3.0, 6.0, 1.0, 1.0, slopes_one(3.0, 6.0, 1.0, 1.0)[0])

# %% [markdown]
# The slope is negative: the curve goes down to the right. So `w` should go up.
#
# ## Exercise 5 · One training step
#
# Now use **all** the messages, and turn the knobs once.
#
# Write `training_step(x, y, w, b, learning_rate)`:
#
# 1. Get all the gaps. Use `gaps` from exercise 2.
# 2. Slope for `w`: 2 times the **average** of gap times input.
# 3. Slope for `b`: 2 times the **average** gap.
# 4. New `w`: the old `w` minus `learning_rate` times its slope.
# 5. New `b`: the same with the slope for `b`.
# 6. Return both: `return new_w, new_b`.
#
# **Example:** start at `w = 1`, `b = 1` with a learning rate of 0.02. The slopes are -19.2 and -5.2. The new knobs are `1.384` and `1.104`.
#
# <details><summary>Hint</summary>
#
# The slope for `w` is `2 * (gap * x).mean()`. The slope for `b` has the same form, without `x`.
# Compute both slopes before you change any knob.
#
# </details>

# %%
def training_step(x, y, w, b, learning_rate):
    ### BEGIN SOLUTION
    gap = gaps(x, y, w, b)
    slope_w = 2 * (gap * x).mean()
    slope_b = 2 * gap.mean()
    new_w = w - learning_rate * slope_w
    new_b = b - learning_rate * slope_b
    return new_w, new_b
    ### END SOLUTION

# %%
# CHECK 5
out = training_step(x, y, 1.0, 1.0, 0.02)
assert out is not None and len(out) == 2, "return two numbers: new_w, new_b"
new_w, new_b = out
assert np.ndim(new_w) == 0 and np.ndim(new_b) == 0, "each new knob should be one number: did you take the average?"
assert new_w > 1.0, "w went down, but it should go up: check the minus sign in the update"
assert np.isclose(new_w, 1.384), f"new w should be 1.384, got {new_w}"
assert np.isclose(new_b, 1.104), f"new b should be 1.104, got {new_b}"

w, b = 1.0, 1.0
for step in range(2000):
    w, b = training_step(x, y, w, b, 0.02)
assert np.isclose(w, 1.9, atol=0.01) and np.isclose(b, 0.9, atol=0.01), "after 2000 steps the line should be the best line"
print("✓ Exercise 5   after 1 step:", round(new_w, 3), round(new_b, 3), "  after 2000 steps:", round(w, 3), round(b, 3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_step(x, y, [("start", 1.0, 1.0), ("after 1 step", new_w, new_b), ("after 2000 steps", w, b)])

# %% [markdown]
# Your neuron has learned Job 1.
#
# ## Exercise 6 · The sigmoid and the penalty
#
# Now Job 2: is an email spam, yes or no? The answer should be a chance between 0 and 1.
# A line can give any number, so we need two new tools.
#
# **Part A.** Write `sigmoid(z)`. It squeezes any number between 0 and 1.
#
# 1. Compute $e^{-z}$. In NumPy it is `np.exp(-z)`.
# 2. Add 1.
# 3. Return 1 divided by the result.
#
# **Part B.** Write `penalty(p, y)`. It says how wrong the chance `p` is. The label `y` is 1 (yes) or 0 (no).
#
# 1. If `y` is 1, the penalty is $-\ln(p)$.
# 2. If `y` is 0, the penalty is $-\ln(1 - p)$.
# 3. Return the penalty.
#
# You may use `if`, or the one-line formula from the lesson.
#
# **Examples:** `sigmoid(0)` gives `0.5`. `penalty(0.9, 1)` gives about `0.105`. `penalty(0.9, 0)` gives about `2.303`.
#
# <details><summary>Hint</summary>
#
# In NumPy, ln is `np.log`. For part A, put brackets around the bottom part: `1 / (1 + ...)`.
#
# </details>

# %%
def sigmoid(z):
    ### BEGIN SOLUTION
    return 1 / (1 + np.exp(-z))
    ### END SOLUTION

def penalty(p, y):
    ### BEGIN SOLUTION
    if y == 1:
        return -np.log(p)
    return -np.log(1 - p)
    ### END SOLUTION

# %%
# CHECK 6
assert sigmoid(0.0) is not None and penalty(0.9, 1) is not None, "a function gives back nothing: did you forget `return`?"
assert np.isclose(sigmoid(0.0), 0.5), f"sigmoid(0) should be 0.5, got {sigmoid(0.0)}"
assert sigmoid(3.0) > 0.5, "a positive z should give more than 0.5: check the minus sign in np.exp(-z)"
assert np.isclose(sigmoid(2.0) + sigmoid(-2.0), 1.0), "sigmoid(2) and sigmoid(-2) should add up to 1"
assert penalty(0.9, 1) > 0, "a penalty should be positive: did you forget the minus sign?"
assert np.isclose(penalty(0.5, 1), np.log(2)) and np.isclose(penalty(0.5, 0), np.log(2)), "at p = 0.5 both penalties should be 0.693"
assert penalty(0.9, 1) < penalty(0.9, 0), "p = 0.9 is good when y = 1 and bad when y = 0: did you swap the two cases?"
assert np.isclose(np.exp(-penalty(0.9, 1)), 0.9) and np.isclose(np.exp(-penalty(0.9, 0)), 0.1), "use np.log, and 1 - p for the case y = 0"
print("✓ Exercise 6   sigmoid(2) =", round(sigmoid(2.0), 3), "  penalty(0.9, 1) =", round(penalty(0.9, 1), 3), "  penalty(0.9, 0) =", round(penalty(0.9, 0), 3))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sigmoid_and_penalty(sigmoid, penalty)

# %% [markdown]
# ## Exercise 7 · Train the classifier and find its switch point
#
# This is the last step: put everything together.
#
# **Part A.** Write `train_classifier(x, y, learning_rate, steps)`:
#
# 1. Start with `w = 0.0` and `b = 0.0`.
# 2. Repeat `steps` times:
#    - Compute the chances: `p = sigmoid(w * x + b)`.
#    - Compute the gaps: `p` minus `y`.
#    - Slope for `w`: the average of gap times input. (There is no 2 this time.)
#    - Slope for `b`: the average gap.
#    - Turn both knobs, as in exercise 5.
# 3. After the loop, return both: `return w, b`.
#
# **Part B.** Write `switch_point(w, b)`. It returns the input where the chance is exactly 0.5.
#
# 1. The chance is 0.5 when `w * x + b` is 0.
# 2. Solve this for `x`, and return it.
#
# **Example:** `switch_point(1.0, -4.0)` gives `4.0`.
#
# <details><summary>Hint for part A</summary>
#
# The loop starts with `for step in range(steps):`. Everything you repeat is indented under it.
# The `return` line is not indented under the loop.
#
# </details>
#
# <details><summary>Hint for part B</summary>
#
# Move `b` to the other side: `w * x = -b`. Then divide by `w`.
#
# </details>

# %%
def train_classifier(x, y, learning_rate, steps):
    ### BEGIN SOLUTION
    w, b = 0.0, 0.0
    for step in range(steps):
        p = sigmoid(w * x + b)
        gap = p - y
        slope_w = (gap * x).mean()
        slope_b = gap.mean()
        w = w - learning_rate * slope_w
        b = b - learning_rate * slope_b
    return w, b
    ### END SOLUTION

def switch_point(w, b):
    ### BEGIN SOLUTION
    return -b / w
    ### END SOLUTION

# %%
# CHECK 7
out = train_classifier(links, spam, 0.2, 1)
assert out is not None and len(out) == 2, "return two numbers: w, b"
assert out[0] > 0, "after one step w should be above 0: check the minus sign in the update"
assert np.isclose(out[0], 0.2 * ((spam - 0.5) * links).mean()), "one step gives the wrong w: use the average of gap times input, without a 2"
assert np.isclose(switch_point(1.0, -4.0), 4.0), "switch_point(1, -4) should be 4"

w, b = train_classifier(links, spam, 0.2, 3000)
switch = switch_point(w, b)
assert abs(np.mean(sigmoid(w * links + b) - spam)) < 0.001, "after 3000 steps the average gap should be almost 0: is `return` inside the loop?"
assert np.isclose(sigmoid(w * switch + b), 0.5), "at the switch point the chance should be 0.5"
correct = ((links > switch) == (spam == 1)).sum()
print("✓ Exercise 7   w =", round(w, 3), "  b =", round(b, 3), "  switch point:", round(switch, 2), "links")
print("              correct:", correct, "of", len(spam))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_classifier(links, spam, w, b, switch)

# %% [markdown]
# You trained both neurons yourself. Eight of ten emails are correct. The emails with 3 and 4 links are on the wrong side. No switch point can fix both.
#
# ## Think it through
#
# No code here. Write two or three short sentences for each question. Then compare with the solutions notebook.
#
# **A.** A friend trains a line and adds up the gaps. The total is 0. The friend says: "My line is perfect." What do you answer?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** A total of 0 does not mean that the line is good. Plus gaps and minus gaps can cancel each other. The flat line at 6.6 seconds has a total of 0, but it misses every message. Square the gaps first, then take the average. That number is 0 only when every gap is 0.
# <!-- END SOLUTION -->
#
# **B.** For a yes-or-no question we put a sigmoid after the line. For the time to read we do not. Why?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The answer to a yes-or-no question should be a chance. A chance is always between 0 and 1. A line can give any number, such as 1.78 or -0.07. The sigmoid squeezes it into the right range. A time in seconds can be 3 or 11 or 40, so there we must not squeeze.
# <!-- END SOLUTION -->
#
# **C.** Neuron 1 gives a spam email the chance 0.4. Neuron 2 gives the same email the chance 0.01. Both are wrong. Which one gets the larger penalty, and why is that a good idea?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Neuron 2 gets the larger penalty: $-\ln(0.01)$ is about 4.6, and $-\ln(0.4)$ is about 0.9. Neuron 1 was not sure. Neuron 2 was very sure, and wrong. A large penalty gives a strong signal to change. So the neuron learns not to be sure without a good reason.
# <!-- END SOLUTION -->
