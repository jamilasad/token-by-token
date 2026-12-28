# %% [markdown]
# # Week 7 · One neuron: regression and classification
#
# A language model is built from many copies of one small part. That part is called a **neuron**.
# This week you build one neuron. You give it two jobs:
#
# 1. **Predict a number.** How many seconds does it take to read a message?
# 2. **Answer yes or no.** Is this email spam?
#
# For both jobs we follow the same four steps: **predict, measure how wrong, find which way to turn the knobs, turn them a little.**
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in every picture**
#
# | Color | Meaning |
# |---|---|
# | Blue | inputs (what we feed in) |
# | Orange | weights |
# | Violet | bias |
# | Green | predictions (what the neuron says) |
# | Red | gaps and loss (how wrong it is) |
# | Teal | true values (what really happened) |

# %% [markdown]
# **Four ideas you need from earlier weeks**
#
# - **Dot product (week 3):** multiply two lists number by number, then add the results.
# - **Slope (week 4):** how much the output moves when the input moves a little.
# - **Cross-entropy (week 5):** a penalty that is small when you gave a high chance to what really happened.
# - **Gradient descent (week 6):** look at the slope, take a small step downhill, repeat.
#
# First we load two libraries. NumPy does the math. Matplotlib draws the pictures.

# %%
# CORE: load the two libraries.
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)   # print short, readable numbers

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code of the notebook. Run it once and move on.
# It teaches nothing about neurons.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, VIOLET = "#2747D4", "#C77700", "#6B46C1"
GREEN, RED, TEAL, GRAY = "#17694A", "#C62F45", "#0B8A94", "#8A92A6"
LENGTH = "length of the message, in tens of words"
SECONDS = "time to read, in seconds"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "legend.frameon": False})


def _s(z):
    return 1 / (1 + np.exp(-z))


def _names(ax, xname, yname, title, ycolor="black"):
    ax.set_xlabel(xname, color=BLUE)
    ax.set_ylabel(yname, color=ycolor)
    ax.set_title(title)


def _box(ax, x, y, text, color, w=1.5, h=0.8, fill="white"):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=fill, ec=color, lw=2, zorder=3))
    ax.text(x, y, text, ha="center", va="center", color=color, zorder=4, fontsize=10.5)


def _arrow(ax, start, end, color=GRAY, lw=2):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=2)


def draw_neuron(x, w, b):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for i, yy in enumerate([2.4, 0.6]):
        _arrow(ax, (1.55, yy), (4.0, 1.5 + (0.18 if i == 0 else -0.18)), ORANGE, 2.5)
        _box(ax, 0.8, yy, f"input x{i + 1}\n{x[i]}", BLUE)
        ax.text(2.85, 2.5 if i == 0 else 0.38, f"times weight w{i + 1} = {w[i]}", color=ORANGE, ha="center")
    _arrow(ax, (4.75, 3.0), (4.75, 1.95), VIOLET, 2.5)
    ax.text(4.75, 3.1, f"add the bias b = {b}", color=VIOLET, ha="center")
    _arrow(ax, (5.5, 1.5), (6.25, 1.5)); _arrow(ax, (8.05, 1.5), (8.75, 1.5))
    _box(ax, 4.75, 1.5, "add up\nto get z", "black", h=0.9)
    _box(ax, 7.15, 1.5, "activation\n(last stage)", "black", w=1.8, h=0.9)
    _box(ax, 9.4, 1.5, "output", GREEN, w=1.3)
    ax.set_xlim(-0.1, 10.2); ax.set_ylim(0, 3.4); ax.axis("off")
    ax.set_title("One neuron: read it from left to right"); plt.show()


def draw_messages(x, y, w=None, b=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    if w is not None:
        g = np.array([0, 6]); ax.plot(g, w * g + b, color=GREEN, lw=2.5, label=f"the line: {w} times length, plus {b}")
        ax.legend(loc="lower right")
    ax.scatter(x, y, color=TEAL, s=75, zorder=3)
    for i, (a, c) in enumerate(zip(x, y)):
        ax.annotate(f"message {i + 1}: {c:.0f} s", (a, c), xytext=(-8, 8) if i else (0, 11), textcoords="offset points", color=TEAL, ha="right" if i else "center")
    ax.set_xlim(0, 6.4); ax.set_ylim(0, 12.5)
    _names(ax, LENGTH, SECONDS, "Five messages, five dots" if w is None else "The first guess: a line through the picture", TEAL)
    plt.show()


def draw_other_lines():
    sets = [("Taxi", "distance (km)", "price", [1, 2, 4, 6, 8], [5.2, 6.8, 11.1, 14.6, 19.0]),
            ("Ice cream shop", "temperature (°C)", "ice creams sold", [15, 19, 23, 27, 31], [22, 37, 48, 66, 75]),
            ("Phone", "hours of use", "battery left (%)", [0, 1, 3, 5, 7], [100, 91, 68, 49, 26])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, (name, xn, yn, a, c) in zip(axes, sets):
        a, c = np.array(a, float), np.array(c, float); m, k = np.polyfit(a, c, 1)
        ax.plot(a, m * a + k, color=GREEN, lw=2.5); ax.scatter(a, c, color=TEAL, s=50, zorder=3)
        _names(ax, xn, yn, f"{name}: the line goes {'up' if m > 0 else 'down'}", TEAL)
    plt.tight_layout(); plt.show()


def draw_gaps(x, y, w, b, title="Each red stick is one gap"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    g = np.array([0.4, 5.8]); ax.plot(g, w * g + b, color=GREEN, lw=2.5, label="the line (predictions)")
    for a, c in zip(x, y):
        p = w * a + b
        ax.plot([a, a], [c, p], color=RED, lw=3, zorder=2)
        ax.text(a - 0.09, (c + p) / 2 if abs(p - c) > 0.9 else c - 0.3, f"{p - c:+.1f}", color=RED, va="center", ha="right", fontweight="bold")
    ax.scatter(x, w * x + b, color=GREEN, s=35, zorder=3); ax.scatter(x, y, color=TEAL, s=75, zorder=3, label="true times")
    ax.set_xlim(0.3, 6); ax.set_ylim(0, 12.5); ax.legend(loc="upper left")
    _names(ax, LENGTH, SECONDS, f"{title}\nsum of the gaps = {round((w * x + b - y).sum(), 6) + 0.0:.1f}", "black"); plt.show()


def draw_absolute_gaps(gap):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    n = np.arange(1, len(gap) + 1)
    for ax, v, t in [(axes[0], gap, "With signs: up and down cancel"), (axes[1], np.abs(gap), "Without signs: nothing cancels")]:
        ax.bar(n, v, width=0.45, color=RED); ax.axhline(0, color="black", lw=1)
        for i, k in zip(n, v):
            ax.text(i, k + (0.2 if k >= 0 else -0.2), f"{k:+.1f}" if ax is axes[0] else f"{k:.1f}", ha="center", va="bottom" if k >= 0 else "top", color=RED)
        _names(ax, "message", "gap, in seconds", f"{t}\nsum = {round(v.sum(), 6) + 0.0:.1f}", RED); ax.set_xticks(n)
    axes[0].set_ylim(-5.6, 5.6); plt.tight_layout(); plt.show()


def draw_square_gaps(gap):
    fig, ax = plt.subplots(figsize=(11, 3.6)); left = 0.0
    for i, k in enumerate(np.abs(gap)):
        ax.add_patch(plt.Rectangle((left, 0), k, k, fc=RED, alpha=0.25, ec=RED, lw=2))
        ax.plot([left, left], [0, k], color=RED, lw=4)
        ax.text(left + k / 2, k + 0.12, f"area {k * k:.2f}", ha="center", color=RED)
        ax.text(left + k / 2, -0.15, f"message {i + 1}\ngap {gap[i]:+.1f}", ha="center", va="top", fontsize=9.5)
        left += max(k, 1.6) + 0.9
    ax.set_xlim(-0.2, left); ax.set_ylim(-1.1, 5.1); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Each gap becomes the side of a square. The big gaps now dominate."); plt.show()


def draw_absolute_and_square():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True); g = np.linspace(-3, 3, 301)
    axes[0].plot(g, np.abs(g), color=RED, lw=2.5); axes[1].plot(g, g ** 2, color=RED, lw=2.5)
    _names(axes[0], "gap", "penalty", "Absolute value: a sharp corner at 0", RED); _names(axes[1], "gap", "penalty", "Square: smooth at 0, steep far away", RED)
    for ax in axes:
        ax.scatter([0], [0], color=RED, zorder=3); ax.xaxis.label.set_color(RED)
    plt.tight_layout(); plt.show()


def draw_bowl(x, y, b, tries=None, w_now=None):
    loss = lambda w: ((w * x + b - y) ** 2).mean()
    fig, ax = plt.subplots(figsize=(7, 4.2)); g = np.linspace(-0.2, 4, 200)
    ax.plot(g, [loss(k) for k in g], color=RED, lw=2.5)
    for k in (tries or []):
        ax.scatter([k], [loss(k)], color=ORANGE, s=80, zorder=4)
        spot = {1.0: (12, 4), 2.0: (-24, 16)}.get(k, (12, -22))
        ax.annotate(f"w = {k}\nloss {loss(k):.1f}", (k, loss(k)), xytext=spot, textcoords="offset points", color=ORANGE)
    title = "The loss for every slope w: a bowl"
    if w_now is not None:
        m = 2 * ((w_now * x + b - y) * x).mean(); t = np.array([w_now - 0.5, w_now + 0.45]); L = loss(w_now)
        ax.plot(t, L + m * (t - w_now), color="black", lw=2, label=f"tangent: slope {m:.1f}"); ax.scatter([w_now], [L], color=ORANGE, s=90, zorder=4)
        d = 0.8 if m < 0 else -0.8
        _arrow(ax, (w_now, L + 3.0), (w_now + d, L + 3.0), ORANGE, 3)
        ax.text(w_now + 0.05 * np.sign(d), L + 4.0, "downhill is this way", color=ORANGE, ha="left" if d > 0 else "right"); ax.legend(loc="upper center")
        title = "The slope at the current w tells us which way to go"
    ax.set_ylim(0, 32); _names(ax, "weight w (the slope of the line)", "loss (mean squared error)", title, RED); ax.xaxis.label.set_color(ORANGE); plt.show()


def draw_bowl3d(x, y, w_now, b_now):
    loss = np.vectorize(lambda w, b: ((w * x + b - y) ** 2).mean())
    W, B = np.meshgrid(np.linspace(0, 3.8, 40), np.linspace(-3.1, 4.9, 40))
    fig = plt.figure(figsize=(8, 5.6)); ax = fig.add_subplot(projection="3d"); fig.subplots_adjust(left=0.1, right=0.9, top=0.93, bottom=0.05)
    ax.plot_surface(W, B, loss(W, B), cmap="RdPu", alpha=0.5, linewidth=0)
    gw, gb = np.linspace(0, 3.8, 60), np.linspace(-3.1, 4.9, 60)
    ax.plot(gw, 0 * gw + b_now, loss(gw, b_now), color=ORANGE, lw=3, label="only w moves (b stays)")
    ax.plot(0 * gb + w_now, gb, loss(w_now, gb), color=VIOLET, lw=3, label="only b moves (w stays)")
    ax.scatter([w_now], [b_now], [loss(w_now, b_now)], color="black", s=70, label=f"we stand at w = {w_now}, b = {b_now}")
    ax.set_xlabel("weight w", color=ORANGE); ax.set_ylabel("bias b", color=VIOLET); ax.text2D(0.82, 0.84, "loss (height)", transform=ax.transAxes, color=RED)
    ax.set_title("The loss for every pair of knobs: a long bowl"); ax.view_init(elev=30, azim=-60); ax.legend(loc="upper left", fontsize=9)
    plt.show()


def draw_learning(x, y, history):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4)); g = np.array([0, 6.0])
    for s, c in [(0, "#C9D6CF"), (1, "#8DB7A3"), (3, "#4F947A"), (len(history) - 1, GREEN)]:
        w, b = history[s]; axes[0].plot(g, w * g + b, color=c, lw=2.5, label=f"after {s} step{'' if s == 1 else 's'}")
    axes[0].scatter(x, y, color=TEAL, s=70, zorder=3); axes[0].legend(); _names(axes[0], LENGTH, SECONDS, "The line moves toward the dots")
    losses = [((w * x + b - y) ** 2).mean() for w, b in history[:31]]
    axes[1].plot(losses, color=RED, lw=2.5, marker="o", ms=4); axes[1].set_ylim(0); _names(axes[1], "step", "loss", "The loss goes down (first 30 steps)", RED)
    axes[1].xaxis.label.set_color("black"); plt.tight_layout(); plt.show()


def _emails(ax, links, spam):
    seen, xs = {}, []
    for k in links:                                    # move equal dots apart a little
        xs.append(k + 0.17 * seen.get(k, 0)); seen[k] = seen.get(k, 0) + 1
    xs = np.array(xs)
    ax.scatter(xs[spam == 0], spam[spam == 0], s=70, fc="white", ec=TEAL, lw=2, zorder=4, label="normal email (0)")
    ax.scatter(xs[spam == 1], spam[spam == 1], s=70, color=TEAL, marker="s", zorder=4, label="spam (1)")


def draw_spam(links, spam, slope=None, start=None):
    fig, ax = plt.subplots(figsize=(7.5, 3.7)); _emails(ax, links, spam); title = "Ten emails: the answer is only 0 or 1"
    ax.set_ylim(-0.5, 2.2 if slope is not None else 1.5); ax.set_xlim(-1.5, 12.7 if slope is not None else 9)
    if slope is not None:
        g = np.array([-1.5, 12.5]); ax.plot(g, slope * g + start, color=GREEN, lw=2.5, label="best straight line")
        ax.axhspan(1, 2.2, color=RED, alpha=0.12); ax.axhspan(-0.5, 0, color=RED, alpha=0.12)
        ax.text(-1.3, 1.25, "above 1: cannot be a chance", color=RED); ax.text(6.5, -0.3, "below 0: cannot be a chance", color=RED); title = "A straight line leaves the space between 0 and 1"
    ax.set_yticks([0, 1]); ax.legend(loc="upper left" if slope is not None else "center right", ncol=1 if slope is None else 3, fontsize=9.5)
    _names(ax, "number of links in the email", "is it spam?", title, TEAL); plt.show()


def draw_sigmoid():
    fig, ax = plt.subplots(figsize=(7.5, 3.8)); g = np.linspace(-7, 7, 300)
    ax.plot(g, _s(g), color=GREEN, lw=3); ax.axvline(0, color=GRAY, ls="--"); ax.axhline(0.5, color=GRAY, ls=":")
    for z, dx, dy in [(-2, -92, 8), (0, 10, -14), (2, 10, -12)]:
        ax.scatter([z], [_s(z)], color=GREEN, s=65, zorder=3); ax.annotate(f"z = {z}: {_s(z):.2f}", (z, _s(z)), xytext=(dx, dy), textcoords="offset points", color=GREEN)
    ax.text(-6.9, 0.8, "z is negative:\nprobably no"); ax.text(3.6, 0.2, "z is positive:\nprobably yes"); ax.set_ylim(-0.05, 1.08)
    _names(ax, "z (weighted sum plus bias)", "output, a number from 0 to 1", "The sigmoid squeezes any number between 0 and 1", GREEN); ax.xaxis.label.set_color("black"); plt.show()


def draw_line_and_curve(links, spam, slope, start, w, b):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True); g = np.linspace(-1.5, 12.5, 200)
    for ax, v, t in [(axes[0], slope * g + start, "Straight line: leaves the band"), (axes[1], _s(w * g + b), "Sigmoid: always stays in the band")]:
        ax.axhspan(0, 1, color=GREEN, alpha=0.08); ax.plot(g, v, color=GREEN, lw=2.5); _emails(ax, links, spam)
        out = (v < 0) | (v > 1); ax.scatter(g[out], v[out], color=RED, s=9, zorder=3); _names(ax, "number of links", "prediction", t, GREEN)
    axes[0].set_ylim(-0.4, 2); plt.tight_layout(); plt.show()


def draw_two_knobs():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7), sharey=True); g = np.linspace(-0.5, 9, 300)
    for ax, sets, t in [(axes[0], [(0.5, -2, "#E8B566"), (1, -4, ORANGE), (4, -16, "#7A4900")], "Change w: soft or sharp, same switch point"),
                        (axes[1], [(1, -2, "#B8A3E8"), (1, -4, VIOLET), (1, -6, "#3B2080")], "Change b: same shape, new switch point")]:
        for w, b, c in sets:
            ax.plot(g, _s(w * g + b), color=c, lw=2.5, label=f"w = {w}, b = {b}: switch at {-b / w:.0f}"); ax.scatter([-b / w], [0.5], color=c, zorder=3)
        ax.axhline(0.5, color=GRAY, ls=":"); ax.legend(fontsize=9.5); _names(ax, "number of links", "chance of spam", t, GREEN)
    plt.tight_layout(); plt.show()


def draw_penalties():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.7), sharey=True); p = np.linspace(0.005, 0.995, 400)
    for ax, f, t, marks in [(axes[0], lambda q: -np.log(q), "The email IS spam (y = 1): penalty -ln(p)", [0.9, 0.5, 0.1]), (axes[1], lambda q: -np.log(1 - q), "The email is NOT spam (y = 0): penalty -ln(1 - p)", [0.1, 0.5, 0.9])]:
        ax.plot(p, f(p), color=RED, lw=2.5)
        for m in marks:
            ax.scatter([m], [f(m)], color=RED, zorder=3); ax.annotate(f"{f(m):.2f}", (m, f(m)), xytext=(8 if ax is axes[0] else -8, 6), textcoords="offset points", color=RED, ha="left" if ax is axes[0] else "right")
        _names(ax, "p, the predicted chance of spam", "penalty", t, RED); ax.xaxis.label.set_color(GREEN)
    plt.tight_layout(); plt.show()


def draw_chain(values, slopes):
    fig, ax = plt.subplots(figsize=(11, 2.5)); xs = [0.9, 3.9, 6.9, 9.9]
    for i, (name, c) in enumerate([("w", ORANGE), ("z", "black"), ("p", GREEN), ("loss", RED)]):
        _box(ax, xs[i], 1.2, f"{name}\n{values[i]:.3f}", c, w=1.3, h=0.9)
        if i < 3:
            _arrow(ax, (xs[i] + 0.65, 1.2), (xs[i + 1] - 0.65, 1.2)); ax.text((xs[i] + xs[i + 1]) / 2, 1.38, f"times {slopes[i]:.3f}", ha="center")
    ax.text(5.4, 0.3, f"multiply the three slopes: {slopes[0]:.3f} × {slopes[1]:.3f} × {slopes[2]:.3f} = {np.prod(slopes):.3f}", ha="center", color=RED, fontweight="bold")
    ax.set_xlim(0, 10.8); ax.set_ylim(0, 2); ax.axis("off"); ax.set_title("A nudge travels along the chain"); plt.show()


def draw_two_losses():
    fig, ax = plt.subplots(figsize=(7.5, 3.8)); z = np.linspace(-9, 5, 300)
    ax.plot(z, -np.log(_s(z)), color=RED, lw=2.5, label="penalty -ln(p): a steep hill"); ax.plot(z, (_s(z) - 1) ** 2, color=GRAY, lw=2.5, label="squared gap: a flat plateau")
    ax.axvline(-8, color="black", ls=":"); ax.text(-7.8, 4.2, "a very wrong\nneuron is here"); ax.legend(loc="upper right")
    _names(ax, "z (the right answer needs a large z)", "loss for one spam email", "Which hill can you walk down?", RED); ax.xaxis.label.set_color("black"); plt.show()


def draw_classifier(links, spam, w, b, losses):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9)); g = np.linspace(-0.7, 9, 300)
    axes[0].plot(g, _s(w * g + b), color=GREEN, lw=2.5, label="chance of spam"); axes[0].plot([-b / w] * 2, [-0.08, 1.15], color=GRAY, ls="--"); axes[0].axhline(0.5, color=GRAY, ls=":")
    axes[0].text(-b / w + 0.75, 0.3, f"switch at {-b / w:.2f} links", color="black"); _emails(axes[0], links, spam)
    for k, t in zip(links, spam):
        axes[0].plot([k, k], [t, _s(w * k + b)], color=RED, lw=2, alpha=0.6)
    axes[0].set_ylim(-0.08, 1.5); axes[0].set_yticks([0, 0.5, 1]); axes[0].legend(loc="upper left", ncol=3, fontsize=9)
    _names(axes[0], "number of links", "chance of spam", "The trained neuron (red: the gaps)", GREEN)
    axes[1].plot(losses, color=RED, lw=2.5); axes[1].set_ylim(0); _names(axes[1], "step", "loss", "The loss goes down", RED); axes[1].xaxis.label.set_color("black"); plt.tight_layout(); plt.show()


def _two_kinds(ax, X, y, names=("normal email (0)", "spam (1)")):
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=90, fc="white", ec=TEAL, lw=2.2, zorder=4, label=names[0])
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=90, color=TEAL, marker="s", zorder=4, label=names[1])


def draw_two_clues(X, y, w=None, b=None):
    fig, ax = plt.subplots(figsize=(6.6, 5.4)); lim = (-0.8, 9.2)
    if w is not None:
        gx, gy = np.meshgrid(np.linspace(*lim, 200), np.linspace(*lim, 200)); P = _s(gx * w[0] + gy * w[1] + b)
        ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 11), cmap="Greens", vmax=1.6, alpha=0.8); g = np.array(lim)
        ax.plot(g, -(w[0] * g + b) / w[1], color="black", lw=2.5, label="decision boundary (p = 0.5)")
        foot = -b * w / (w @ w); tip = foot + 2 * w / np.linalg.norm(w); _arrow(ax, foot, tip, ORANGE, 4)
        ax.plot([], [], color=ORANGE, lw=4, label="weight vector: points to spam")
    _two_kinds(ax, X, y); ax.set_xlim(lim); ax.set_ylim(lim[0], 8.5); ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=9.5, frameon=True)
    _names(ax, "clue 1: number of links", "clue 2: number of exclamation marks", "Two clues: every email is a dot" if w is None else "Darker green: higher chance of spam", BLUE); plt.show()


def draw_xor(X, y):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1)); g = np.array([-0.5, 1.5])
    for ax, t in zip(axes, ["The pattern", "Try 1: one square is on the wrong side", "Try 2: one circle is on the wrong side"]):
        _two_kinds(ax, X, y, ("lamp off (0)", "lamp on (1)")); ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.5, 1.5); ax.set_aspect("equal"); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        _names(ax, "switch 1", "switch 2", t, BLUE); ax.title.set_fontsize(10.5)
    axes[0].legend(loc="center", fontsize=9.5)
    axes[1].plot([-0.5, 1.5], [0, 1.0], color="black", lw=2.5); axes[1].fill_between([-0.5, 1.5], [0, 1.0], 1.5, color=GREEN, alpha=0.18); axes[1].scatter([1], [0], s=420, fc="none", ec=RED, lw=2.5, zorder=5)
    axes[2].plot(g, 0.5 - g, color="black", lw=2.5); axes[2].fill_between(g, 0.5 - g, 1.5, color=GREEN, alpha=0.18); axes[2].scatter([1], [1], s=420, fc="none", ec=RED, lw=2.5, zorder=5)
    for ax in axes[1:]:
        ax.text(-0.45, 1.36, "green side: the neuron says \"on\"", color=GREEN, fontsize=9.5)
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Meet the neuron
#
# **Why now:** we want to train a neuron. So we first need to see what is inside one.
#
# A neuron takes some numbers in and gives one number out. Look at the picture before any formula.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_neuron(x=[1.5, -1.0], w=[2.0, 0.5], b=-1.0)

# %% [markdown]
# Here are the parts:
#
# - **Input** (`x`, blue): a number we feed in.
# - **Weight** (`w`, orange): says how much its input matters. Each input has its own weight.
#   - A large positive weight: more of this input pushes the output **up**.
#   - A negative weight: more of this input pushes the output **down**.
#   - A weight near 0: this input is ignored.
# - **Bias** (`b`, violet): one extra number that we add. It is the answer when all inputs are 0.
# - **z**: our name for the sum, before the last stage.
# - **Activation**: the last stage. It is a fixed function that turns z into the output.
#
# In Job 1 the activation does nothing: the output is z. In Job 2 we will need a real one, and you will see why.
#
# Weights and biases are the **knobs** of the neuron. Training turns only these knobs.
#
# The next cell computes this neuron slowly. Do it on paper first: 1.5 times 2, then -1 times 0.5, then add everything.

# %%
# CORE: one neuron, one small step per line.
x = np.array([1.5, -1.0])      # two inputs
w = np.array([2.0, 0.5])       # one weight for each input
b = -1.0                       # the bias

products = w * x
total = products.sum()
z = total + b

print("each input times its weight:", products)
print("the products added up      :", total)
print("z, after adding the bias   :", z)
print("the same z in one line     :", w @ x + b)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `products = w * x` | Multiplies each input by its own weight. |
# | `total = products.sum()` | Adds the products. This is the **weighted sum**. |
# | `z = total + b` | Adds the bias. |
# | `w @ x + b` | Does all of it at once. `@` is the dot product from week 3. |
#
# As a formula, with $w$ for the weights, $x$ for the inputs and $b$ for the bias:
#
# $$z = w_1 x_1 + w_2 x_2 + b$$
#
# Now we turn on one thing at a time. The next cell changes one input, then sets all inputs to 0.

# %%
# CORE: what does each knob do?
print("start                       z =", w @ np.array([1.5, -1.0]) + b)
print("input 1 is 1 larger         z =", w @ np.array([2.5, -1.0]) + b, "  (up by 2: that is weight 1)")
print("input 2 is 1 larger         z =", w @ np.array([1.5, 0.0]) + b, "  (up by 0.5: that is weight 2)")
print("all inputs are 0            z =", w @ np.array([0.0, 0.0]) + b, " (only the bias is left)")

# %% [markdown]
# **Notice:** a weight is an exchange rate. One more unit of the input changes z by exactly the weight.
#
# ## 2. Job 1: predict a number
#
# **Why now:** we know how a neuron computes. Now we give it real work.
#
# The job: guess how long a person needs to read a message. We measured five messages (invented numbers).
#
# | Length `x` (tens of words) | 1 | 2 | 3 | 4 | 5 |
# |---|---|---|---|---|---|
# | Time `y` (seconds) | 3 | 5 | 6 | 8 | 11 |
#
# `x` is the input. `y` is the **true value**: the answer we want the neuron to give.

# %%
# CORE: the data of Job 1.
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])     # length, in tens of words
y = np.array([3.0, 5.0, 6.0, 8.0, 11.0])    # time to read, in seconds
print("number of messages:", len(x))
print("message 3 has", 10 * x[2], "words and took", y[2], "seconds")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_messages(x, y)

# %% [markdown]
# **Notice:** longer messages take more time. The dots go up, almost along a straight line.
# So a straight line is a good tool for guessing.
#
# Many other problems look like this. Here are three (invented numbers).

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_other_lines()

# %% [markdown]
# Predicting a number like this is called **regression**. With a straight line it is **linear regression**.
#
# A neuron with one input and no activation *is* a straight line:
#
# - the weight `w` is the **slope**: how many seconds each extra ten words adds
# - the bias `b` is the **starting height**: the prediction at length 0
#
# We write the prediction as $\hat{y}$ (say "y hat"). The hat means "this is a guess, not the truth".
#
# $$\hat{y} = w x + b$$
#
# The next cell writes this as a function. We begin with a first guess: `w = 1` and `b = 1`.

# %%
# CORE: the model for Job 1.
def predict(x, w, b):
    return w * x + b

print("lengths    :", x)
print("predictions:", predict(x, w=1.0, b=1.0))
print("true times :", y)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `def predict(x, w, b):` | Makes a function. It needs the inputs and the two knobs. |
# | `return w * x + b` | Multiplies every length by the slope, then adds the bias. NumPy does all five at once. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_messages(x, y, w=1.0, b=1.0)

# %% [markdown]
# **Notice:** our first line is too low. It misses every dot.
#
# ## 3. How wrong is a line?
#
# **Why now:** we can see that the line is bad. But a computer cannot look at a picture.
# It needs **one number** that says how bad the line is.
#
# ### Start with the gaps
#
# For each message, take the prediction minus the true time. We call this the **gap**. (Many books call it the *error*.)

# %%
# CORE: the gap for each message.
gap = predict(x, 1.0, 1.0) - y
print("predictions:", predict(x, 1.0, 1.0))
print("true times :", y)
print("gaps       :", gap)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_gaps(x, y, w=1.0, b=1.0)

# %% [markdown]
# **Notice:** a minus sign means the prediction is too low. A plus sign means it is too high.
#
# ### Idea 1: add the gaps
#
# Can we add the gaps to get one number? Try it on a bad line.
# This line is flat. It says "6.6 seconds" for every message, short or long.

# %%
# CORE: add the gaps of a bad, flat line.
gap = predict(x, w=0.0, b=6.6) - y
print("gaps          :", gap)
print("the plus gaps :", round(gap[gap > 0].sum(), 2))
print("the minus gaps:", round(gap[gap < 0].sum(), 2))
print("all together  :", abs(round(gap.sum(), 6)))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_gaps(x, y, w=0.0, b=6.6, title="A bad line with a perfect total")

# %% [markdown]
# **Idea 1 fails.** The line is clearly bad, but the total is 0. A total of 0 should mean "perfect".
# The plus gaps and the minus gaps cancel each other.
#
# ### Idea 2: remove the signs
#
# The **absolute value** of a number is its size without the sign. The absolute value of -4.4 is 4.4.
# Now nothing can cancel.

# %%
# CORE: the same gaps, without signs.
print("gaps          :", gap)
print("absolute gaps :", np.abs(gap))
print("average       :", round(np.abs(gap).mean(), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_absolute_gaps(gap)

# %% [markdown]
# **Idea 2 works.** The bad line now gets a bad score. But it has two weak points:
#
# - **One big miss counts the same as many small ones.** Often a big miss is much worse for us.
# - **It has a sharp corner at 0.** Soon we need the slope at every point, and a corner has no single slope.
#
# ### Idea 3: square the gaps
#
# To **square** a number means to multiply it by itself. A minus times a minus is a plus, so the signs disappear again.

# %%
# CORE: the same gaps, squared.
print("gaps        :", gap)
print("squared gaps:", gap ** 2)
print("average     :", round((gap ** 2).mean(), 2))
print()
print("one miss of 4   : absolute", 4, "  squared", 4 ** 2)
print("four misses of 1: absolute", 1 + 1 + 1 + 1, "  squared", 1**2 + 1**2 + 1**2 + 1**2)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_square_gaps(gap)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_absolute_and_square()

# %% [markdown]
# **Idea 3 wins.** Big misses count much more, and the curve is smooth everywhere.
#
# ### Now it gets a name
#
# We square the gaps and take the average. This is the **mean squared error**, or **MSE**. "Mean" is another word for average.
#
# $$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2$$
#
# - $n$ is the number of messages. Here it is 5.
# - $\hat{y}_i - y_i$ is the gap of message number $i$.
# - $\sum$ means "add up over all messages".
#
# A number that says how wrong a model is has a general name: the **loss**. Smaller is better.

# %%
# CORE: the loss for Job 1.
def mse(x, y, w, b):
    gap = predict(x, w, b) - y
    return (gap ** 2).mean()

print("first guess, w = 1,   b = 1  : loss", round(mse(x, y, 1.0, 1.0), 2))
print("flat line,   w = 0,   b = 6.6: loss", round(mse(x, y, 0.0, 6.6), 2))
print("a good line, w = 1.9, b = 0.9: loss", round(mse(x, y, 1.9, 0.9), 2))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `gap = predict(x, w, b) - y` | Prediction minus truth, for all five messages. |
# | `gap ** 2` | Squares each gap. |
# | `.mean()` | Takes the average, so we get one number. |
#
# Check the first one by hand. The gaps are -1, -2, -2, -3, -5. The squares are 1, 4, 4, 9, 25.
# They add up to 43, and 43 divided by 5 is 8.6.
#
# ## 4. Which way do we turn the knobs?
#
# **Why now:** we can score a line. Now we want a better line.
# There are two knobs, `w` and `b`. We need to know which way to turn each knob.
#
# ### Try three values by hand
#
# Hold `b` still at 1. Turn only `w`.

# %%
# CORE: hold b at 1, and try three values of w.
for w_try in [1.0, 2.0, 3.0]:
    print("w =", w_try, "  loss =", round(mse(x, y, w_try, 1.0), 2))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bowl(x, y, b=1.0, tries=[1.0, 2.0, 3.0])

# %% [markdown]
# **Notice:** the loss goes down, then up again. If we try every `w`, we get a **bowl**. The best `w` is at the bottom.
#
# But trying every value is slow. A large model has billions of knobs. We need a faster way.
#
# ### The slope of the bowl shows the way
#
# Stand on the bowl at `w = 1`. Is the ground going down to the right, or to the left?
# The **slope** at that point tells you. A straight line that touches the curve there is called the **tangent**. It shows the slope.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bowl(x, y, b=1.0, w_now=1.0)

# %% [markdown]
# **Notice:** the slope is negative, so the loss falls when `w` grows. We should make `w` larger.
#
# - Slope is **negative**: turn the knob **up**.
# - Slope is **positive**: turn the knob **down**.
# - Slope is **0**: we are at the bottom. Stop.
#
# ### Find the slope with a nudge
#
# How do we get the slope as a number? We take **one** message and turn `w` a tiny bit.
# A tiny turn is called a **nudge**. Then we watch what moves.
#
# We use message 3: `x = 3`, `y = 6`. We nudge `w` from 1 to 1.01.

# %%
# CORE: nudge w by 0.01 and watch one message.
x3, y3 = 3.0, 6.0
w, b = 1.0, 1.0
nudge = 0.01

gap_before = (w * x3 + b) - y3
gap_after = ((w + nudge) * x3 + b) - y3
print("gap          before:", gap_before, "  after:", round(gap_after, 4))
print("squared gap  before:", gap_before ** 2, "   after:", round(gap_after ** 2, 4))

gap_change = gap_after - gap_before
square_change = gap_after ** 2 - gap_before ** 2
print()
print("the gap changed by        ", round(gap_change, 4), "  per unit of w:", round(gap_change / nudge, 2))
print("the squared gap changed by", round(square_change, 4), " per unit of w:", round(square_change / nudge, 2))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `gap_before = ...` | The gap with the old `w`. |
# | `gap_after = ...` | The gap with `w` a little larger. |
# | `gap_change / nudge` | How much the gap moves for each unit of `w`. This is a slope. |
# | `square_change / nudge` | How much the squared gap moves for each unit of `w`. This is the slope we want. |
#
# ### Where the formula comes from
#
# The nudge moved two things, one after the other. So we ask two small questions.
#
# **Question 1. When `w` moves, how much does the gap move?**
#
# - The gap is `w * x + b - y`.
# - `w` is multiplied by `x`, so the gap moves `x` times as much as `w`.
# - Here `x` is 3. The nudge test also said 3.
#
# **Question 2. When the gap moves, how much does the squared gap move?**
#
# - Let the gap grow by a tiny amount $h$. The square becomes $(\text{gap} + h)^2 = \text{gap}^2 + 2 \cdot \text{gap} \cdot h + h^2$.
# - The last part, $h^2$, is so tiny that we can ignore it. (If $h$ is 0.01, then $h^2$ is 0.0001.)
# - So the squared gap moves `2 * gap` times as much as the gap. Here that is 2 times -2, or -4.
#
# **Put them together.** The chain rule from week 4 says: multiply the two slopes.
#
# $$\text{slope for } w = 2 \cdot \text{gap} \cdot x$$
#
# Here that is 2 times -2 times 3, which is -12. The nudge test gave about -11.91. The nudge is close, not exact, because 0.01 is small but not zero.
#
# For `b`, question 1 has an easier answer. When `b` moves by 1, the gap moves by 1. So:
#
# $$\text{slope for } b = 2 \cdot \text{gap} \cdot 1$$

# %%
# CORE: check both formulas against a nudge, for one message.
gap3 = w * x3 + b - y3

nudge_w = (((w + nudge) * x3 + b - y3) ** 2 - gap3 ** 2) / nudge
nudge_b = ((w * x3 + (b + nudge) - y3) ** 2 - gap3 ** 2) / nudge

print("knob w:  formula", 2 * gap3 * x3, "  nudge", round(nudge_w, 2))
print("knob b:  formula", 2 * gap3, "   nudge", round(nudge_b, 2))

# %% [markdown]
# ### Both knobs at once: the bowl has two directions
#
# So far we held `b` still, and the loss was a curve. Now let `b` move too. Every pair `(w, b)` has one loss.
# All these losses together form a **surface**. It looks like a long bowl.
#
# The black ball stands at `w = 1`, `b = 1`. Two lines pass through it:
#
# - the **orange** line: only `w` moves, and `b` stays at 1;
# - the **violet** line: only `b` moves, and `w` stays at 1.
#
# Each line has its own slope at the ball.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_bowl3d(x, y, w_now=1.0, b_now=1.0)

# %% [markdown]
# **Notice:** at the ball the orange line falls steeply, and the violet line falls gently. One place has two slopes: one for each knob.

# %% [markdown]
# ### A new name: partial derivative
#
# We have two knobs. We moved one knob and held the other still. The slope we get this way is a **partial derivative**.
#
# It is written $\frac{\partial\,\text{loss}}{\partial w}$. Read it as "the slope of the loss when only $w$ moves".
#
# All the partial derivatives together are called the **gradient**. Here it is a pair of numbers, one for each knob.
#
# ### All five messages
#
# The loss is an average over the messages. So its slope is the average of the five slopes.
#
# $$\frac{\partial\,\text{loss}}{\partial w} = \frac{2}{n}\sum_{i=1}^{n} \text{gap}_i \cdot x_i \qquad\qquad \frac{\partial\,\text{loss}}{\partial b} = \frac{2}{n}\sum_{i=1}^{n} \text{gap}_i$$
#
# The next cell writes this as a function and prints each part.

# %%
# CORE: the gradient for Job 1.
def mse_gradient(x, y, w, b):
    gap = predict(x, w, b) - y
    slope_w = 2 * (gap * x).mean()
    slope_b = 2 * gap.mean()
    return slope_w, slope_b

gap = predict(x, 1.0, 1.0) - y
slope_w, slope_b = mse_gradient(x, y, 1.0, 1.0)
print("gaps           :", gap)
print("gap times input:", gap * x)
print("slope for w    :", round(slope_w, 2))
print("slope for b    :", round(slope_b, 2))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `gap = predict(x, w, b) - y` | How far off each prediction is. |
# | `slope_w = 2 * (gap * x).mean()` | Each gap times its input, then the average, then doubled. |
# | `slope_b = 2 * gap.mean()` | The average gap, doubled. |
# | `return slope_w, slope_b` | Gives back both slopes: the gradient. |
#
# Both slopes are negative. So both knobs should go **up**. That fits the picture: the line was too low.
#
# Is the code right? We nudge the whole loss and compare. Do this check for every gradient you write.

# %%
# CORE: check the gradient of the whole loss with a very small nudge.
tiny = 0.00001
start = mse(x, y, 1.0, 1.0)
print("knob w:  formula", round(slope_w, 3), "  nudge", round((mse(x, y, 1.0 + tiny, 1.0) - start) / tiny, 3))
print("knob b:  formula", round(slope_b, 3), "   nudge", round((mse(x, y, 1.0, 1.0 + tiny) - start) / tiny, 3))

# %% [markdown]
# ## 5. Let it learn
#
# **Why now:** we know which way to turn each knob. Now we turn them.
#
# ### One step by hand
#
# We must not turn too far, or we jump over the bottom of the bowl.
# So we multiply the slope by a small number. It is called the **learning rate** (week 6). We use 0.02.
#
# $$w_{\text{new}} = w - \text{learning rate} \cdot \text{slope for } w$$
#
# **Why minus?** A negative slope means "go up". Minus a negative number is plus, so `w` goes up.

# %%
# CORE: one training step.
w, b = 1.0, 1.0
learning_rate = 0.02
print("before: w =", w, " b =", b, "  loss =", round(mse(x, y, w, b), 3))

slope_w, slope_b = mse_gradient(x, y, w, b)
print("w moves by", round(-learning_rate * slope_w, 3), "  b moves by", round(-learning_rate * slope_b, 3))

w = w - learning_rate * slope_w
b = b - learning_rate * slope_b
print("after : w =", round(w, 3), " b =", round(b, 3), "  loss =", round(mse(x, y, w, b), 3))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `slope_w, slope_b = mse_gradient(...)` | Asks which way is uphill for each knob. |
# | `w = w - learning_rate * slope_w` | Turns `w` a little, in the downhill direction. |
# | `b = b - learning_rate * slope_b` | Does the same for `b`. |
#
# **Notice:** one small step made the loss much smaller.
#
# ### Many steps
#
# Training means repeating that step. We start again from the first guess and take 2000 steps.
# We also save `w` and `b` after each step, so that we can draw them later.

# %%
# CORE: the training loop for Job 1.
w, b = 1.0, 1.0
learning_rate = 0.02
history = [(w, b)]

for step in range(1, 2001):
    slope_w, slope_b = mse_gradient(x, y, w, b)
    w = w - learning_rate * slope_w
    b = b - learning_rate * slope_b
    history.append((w, b))
    if step in [1, 2, 10, 100, 500, 2000]:
        print(f"step {step:4d}   w = {w:.3f}   b = {b:.3f}   loss = {mse(x, y, w, b):.3f}")

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `for step in range(1, 2001):` | Repeats the lines below 2000 times. |
# | `slope_w, slope_b = ...` | Finds which way to turn the knobs, at the current place. |
# | `w = w - ...` and `b = b - ...` | Turns both knobs a little. |
# | `history.append((w, b))` | Writes down the knobs for the picture. |
# | `if step in [...]:` | Prints only at a few steps. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_learning(x, y, history)

# %% [markdown]
# **Notice three things:**
#
# - The loss drops fast in the first steps, then very slowly.
# - The slope `w` is almost right after a few steps. The bias `b` needs many more steps.
# - The final line has slope 1.9 and bias 0.9. Its loss is 0.22, not 0. The dots do not lie on one line, so no line can reach 0.
#
# The neuron can now guess for a message it never saw.

# %%
# CORE: use the trained neuron on a new message of 60 words.
new_length = 6.0          # 60 words is 6 tens of words
print("predicted time:", round(predict(new_length, w, b), 1), "seconds")

# %% [markdown]
# ## 6. Job 2: answer yes or no
#
# **Why now:** not every question asks for a number. Many questions ask for **yes or no**.
# Is this email spam? Is this photo a cat? Will this customer leave?
# We want to know if the same neuron can answer them too.
#
# Choosing between answers is called **classification**. Our job: is this email spam?
# The input is the number of links in the email. We have ten emails (invented numbers).
#
# - Normal emails had 0, 1, 1, 2 and 4 links.
# - Spam emails had 3, 5, 6, 7 and 8 links.
#
# A computer needs numbers, so we write "yes, spam" as 1 and "no, normal" as 0. This true answer is called the **label**.

# %%
# CORE: the data of Job 2.
links = np.array([0, 1, 1, 2, 4, 3, 5, 6, 7, 8], dtype=float)    # the input
spam = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)     # the label: 1 = spam, 0 = normal
for k, label in zip(links, spam):
    print(f"{k:.0f} links   label {label:.0f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_spam(links, spam)

# %% [markdown]
# **Notice:** the dots sit at two heights only, 0 and 1. The spam emails are more to the right.
# In the middle, 3 links was spam but 4 links was normal. So we cannot always be sure.
#
# That is why we do not want a hard "yes" or "no". We want a **chance**, also called a **probability** (week 5).
# It is a number from 0 to 1. For example, 0.9 means "very likely spam".
#
# ### First try: a straight line
#
# We have a tool already: the line from Job 1. What does the best line say here?
# `np.polyfit` is a NumPy function that finds the best line directly.

# %%
# CORE: use a straight line for a yes-or-no question.
line_slope, line_start = np.polyfit(links, spam, 1)      # the 1 means "a straight line"
for k in [0, 4, 8, 12]:
    print(f"{k:2d} links   the line says {line_slope * k + line_start:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_spam(links, spam, line_slope, line_start)

# %% [markdown]
# **The line fails.** It says 1.78 for 12 links and -0.07 for 0 links.
# A chance of 178% makes no sense. A chance below 0 makes no sense either.
#
# The answer is now yes or no, but a line can give any number. So we need to **squeeze** its output between 0 and 1.
#
# ### The sigmoid squeezes
#
# This is the job of the last stage of the neuron, the activation.
# We want a function that does three things:
#
# - A very large z gives almost 1.
# - A very negative z gives almost 0.
# - z = 0 gives exactly 0.5: "I do not know".
#
# The **sigmoid** does all three.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sigmoid()

# %% [markdown]
# Its formula uses $e$, a fixed number near 2.718 that you met in week 4. We write the output as $p$, for probability.
#
# $$p = \text{sigmoid}(z) = \frac{1}{1 + e^{-z}}$$
#
# Why does this stay between 0 and 1? Build it in small steps.
#
# 1. $e^{-z}$ is always larger than 0, for any z.
# 2. So $1 + e^{-z}$ is always larger than 1.
# 3. So 1 divided by it is always between 0 and 1.

# %%
# CORE: the sigmoid, with its middle steps.
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

print("    z     e^(-z)    1 + e^(-z)    sigmoid")
for z in [-5.0, -2.0, 0.0, 2.0, 5.0]:
    print(f"{z:5.1f} {np.exp(-z):10.3f} {1 + np.exp(-z):13.3f} {sigmoid(z):10.3f}")

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `np.exp(-z)` | Computes $e$ to the power minus z. |
# | `1 + ...` | Adds 1, so the bottom is always larger than 1. |
# | `1 / (...)` | Divides 1 by it. The result is between 0 and 1. |
#
# ### The new neuron
#
# Now we put the two parts together. First the line, then the sigmoid.
#
# $$z = w x + b \qquad\qquad p = \text{sigmoid}(z)$$
#
# This neuron is called **logistic regression**. The name is confusing: it is used for yes-or-no questions.
#
# We try knobs chosen by hand: `w = 1` and `b = -4`.

# %%
# CORE: the model for Job 2.
def predict_chance(x, w, b):
    z = w * x + b
    return sigmoid(z)

for k in [0.0, 3.0, 4.0, 5.0, 12.0]:
    print(f"{k:4.0f} links   z = {1.0 * k - 4.0:5.1f}   chance of spam = {predict_chance(k, 1.0, -4.0):.3f}")

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `z = w * x + b` | The same line as in Job 1. |
# | `return sigmoid(z)` | Squeezes it between 0 and 1. |
#
# Now compare the line and the new neuron side by side.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_line_and_curve(links, spam, line_slope, line_start, w=1.0, b=-4.0)

# %% [markdown]
# ### Where does "no" change to "yes"?
#
# The chance is 0.5 when z is 0. So we ask: which x makes `w * x + b` equal to 0?
#
# 1. Start with $w x + b = 0$.
# 2. Move $b$ to the other side: $w x = -b$.
# 3. Divide by $w$: $x = -b / w$.
#
# With `w = 1` and `b = -4` that is 4 divided by 1, so 4 links. The table above agrees: 4 links gave 0.500.
# We call this the **switch point**.
#
# What does each knob do now?

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_knobs()

# %% [markdown]
# **Notice:**
#
# - **Left:** a small `w` gives a soft change. A large `w` gives a sharp change, like a light switch.
# - **Right:** `b` moves the curve left or right.
#
# (On the left we also changed `b`, to keep the switch point at 4.)
#
# ## 7. How wrong is a probability?
#
# **Why now:** in Job 1 we needed one number for "how wrong". We need one here too, before we can train.
#
# Think about one email that **is** spam. The neuron gives it the chance `p`. What penalty is fair?
#
# - `p` is near 1: right and sure. The penalty should be near 0.
# - `p` is 0.5: not sure. A medium penalty.
# - `p` is near 0: wrong and sure. The penalty should be **very large**.
#
# Week 5 gave us a tool with this shape: `-ln(p)`.
#
# **What is ln?** It is the logarithm that undoes $e$. It asks: "$e$ to which power gives this number?"
# For example, $e^0 = 1$, so $\ln(1) = 0$.
#
# **Why the minus sign?** The ln of a number below 1 is negative. A penalty should be positive, so we flip the sign.

# %%
# CORE: the penalty for an email that IS spam.
print("   p      ln(p)    penalty -ln(p)")
for p in [0.99, 0.9, 0.5, 0.1, 0.01]:
    print(f"{p:5.2f} {np.log(p):9.3f} {-np.log(p):12.3f}")

# %% [markdown]
# In NumPy, `np.log` is ln.
#
# | Chance given to spam | Penalty | In words |
# |---|---|---|
# | 0.99 | 0.010 | right and sure: almost free |
# | 0.9 | 0.105 | right: small |
# | 0.5 | 0.693 | not sure: medium |
# | 0.1 | 2.303 | wrong: large |
# | 0.01 | 4.605 | wrong and very sure: very large |
#
# **What if the email is not spam?** Then the neuron should give a high chance to "not spam". That chance is `1 - p`.
# So the penalty is `-ln(1 - p)`: the same idea for the other answer.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_penalties()

# %% [markdown]
# **Notice:** both curves are 0 at the right answer. Both shoot up at the wrong answer.
#
# ### One formula for both cases
#
# We have two penalties and need to pick the right one. The label $y$ can do this, because it is 0 or 1. It works like a **switch**.
#
# $$\text{penalty} = -\bigl[\, y \ln(p) + (1 - y) \ln(1 - p) \,\bigr]$$
#
# - When $y = 1$: the second part is multiplied by 0. Only $-\ln(p)$ is left.
# - When $y = 0$: the first part is multiplied by 0. Only $-\ln(1 - p)$ is left.

# %%
# CORE: watch the switch work.
p = 0.9
for label in [1, 0]:
    part_1 = label * -np.log(p)
    part_2 = (1 - label) * -np.log(1 - p)
    print(f"y = {label}   part for spam: {part_1:.3f}   part for not spam: {part_2:.3f}   penalty: {part_1 + part_2:.3f}")

# %% [markdown]
# With `p = 0.9` the neuron says "spam". If that is true, the penalty is small. If not, it is large.
#
# The average of this penalty over all emails is called **binary cross-entropy**, or **BCE**.
# "Binary" means "two choices". "Cross-entropy" is the penalty from week 5.

# %%
# CORE: the loss for Job 2.
def bce(x, y, w, b):
    p = predict_chance(x, w, b)
    penalty = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return penalty.mean()

print("w = 0, b = 0  (always says 0.5)  : loss", round(bce(links, spam, 0.0, 0.0), 3))
print("w = 1, b = -4 (chosen by hand)   : loss", round(bce(links, spam, 1.0, -4.0), 3))
print("w = -1, b = 4 (the wrong way)    : loss", round(bce(links, spam, -1.0, 4.0), 3))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `p = predict_chance(x, w, b)` | The chance of spam for every email. |
# | `y * np.log(p)` | Counts only for spam emails (`y = 1`). |
# | `(1 - y) * np.log(1 - p)` | Counts only for normal emails (`y = 0`). |
# | `-( ... )` | Flips the sign, so that the penalty is positive. |
# | `penalty.mean()` | The average over all emails. |
#
# Remember 0.693. It is the loss of a neuron that always says 0.5, like a coin flip.
#
# ## 8. Which way do we turn the knobs again?
#
# **Why now:** we have a score for Job 2. As in Job 1, we need the slope for each knob.
#
# This time the path from the knob to the loss has more stops:
#
# - `w` changes `z`
# - `z` changes `p`
# - `p` changes the loss
#
# We nudge `w` and follow the change along this chain. We use one spam email with 3 links.

# %%
# CORE: nudge w and follow the change from stop to stop.
x1, y1 = 3.0, 1.0            # 3 links, and it is spam
w, b, nudge = 1.0, -4.0, 0.001

def stops(w, b):
    z = w * x1 + b
    p = sigmoid(z)
    loss = -np.log(p)        # the email is spam, so only this part is left
    return z, p, loss

z_old, p_old, loss_old = stops(w, b)
z_new, p_new, loss_new = stops(w + nudge, b)

z_per_w = (z_new - z_old) / nudge
p_per_z = (p_new - p_old) / (z_new - z_old)
loss_per_p = (loss_new - loss_old) / (p_new - p_old)

print(f"z = {z_old:.3f}   p = {p_old:.3f}   loss = {loss_old:.3f}")
print(f"when w moves, z moves    {z_per_w:7.3f} times as much")
print(f"when z moves, p moves    {p_per_z:7.3f} times as much")
print(f"when p moves, loss moves {loss_per_p:7.3f} times as much")
print(f"all three multiplied     {z_per_w * p_per_z * loss_per_p:7.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_chain([w, z_old, p_old, loss_old], [z_per_w, p_per_z, loss_per_p])

# %% [markdown]
# **Notice:** the result is negative. So `w` should go up, and the chance of spam will go up. That is right for a spam email.
#
# ### A formula for each link
#
# | Link | Its slope | Why |
# |---|---|---|
# | `w` to `z` | `x` | `w` is multiplied by `x`, as in Job 1 |
# | `z` to `p` | `p * (1 - p)` | the slope of the sigmoid (steps below) |
# | `p` to loss, spam | `-1 / p` | the slope of ln(p) is 1 / p, and we flipped the sign |
# | `p` to loss, not spam | `1 / (1 - p)` | the same rule, for 1 - p |
#
# <details><summary>Where does p * (1 - p) come from? (optional)</summary>
#
# Write $u = 1 + e^{-z}$, so $p = 1/u$. We use the chain rule on two small links.
#
# 1. When $z$ moves, $u$ moves by $-e^{-z}$ times as much.
# 2. When $u$ moves, $1/u$ moves by $-1/u^2$ times as much.
# 3. Multiply. The two minus signs cancel, and we get $\dfrac{e^{-z}}{u^2}$.
# 4. Split it into two fractions: $\dfrac{1}{u} \cdot \dfrac{e^{-z}}{u}$.
# 5. The first fraction is $p$. The second is $\dfrac{u - 1}{u} = 1 - \dfrac{1}{u} = 1 - p$.
#
# So the slope is $p(1-p)$.
#
# </details>
#
# We check the middle link with numbers, at three places on the curve.

# %%
# CORE: is the slope of the sigmoid really p * (1 - p)?
tiny = 0.00001
for z in [-4.0, 0.0, 2.0]:
    p = sigmoid(z)
    by_nudge = (sigmoid(z + tiny) - sigmoid(z)) / tiny
    print(f"z = {z:4.1f}   p = {p:.3f}   formula p * (1 - p) = {p * (1 - p):.4f}   nudge = {by_nudge:.4f}")

# %% [markdown]
# ### Multiply the links, and something nice happens
#
# Take the last two links, from `z` to the loss.
#
# - **Spam** ($y = 1$): $\;-\dfrac{1}{p} \cdot p(1-p) = -(1 - p) = p - 1$
# - **Not spam** ($y = 0$): $\;\dfrac{1}{1-p} \cdot p(1-p) = p$, which is the same as $p - 0$
#
# Both are $p - y$: the predicted chance minus the truth. It is a **gap** again.
#
# Now add the first link, from `w` to `z`. For one email:
#
# $$\text{slope for } w = (p - y) \cdot x \qquad\qquad \text{slope for } b = p - y$$
#
# This is almost the same as Job 1: **gap times input**. Only the 2 is gone.
#
# The next cell writes it for all emails. Then it checks the result with a nudge.

# %%
# CORE: the gradient for Job 2, and a check.
def bce_gradient(x, y, w, b):
    gap = predict_chance(x, w, b) - y
    slope_w = (gap * x).mean()
    slope_b = gap.mean()
    return slope_w, slope_b

slope_w, slope_b = bce_gradient(links, spam, 1.0, -4.0)
start = bce(links, spam, 1.0, -4.0)
print("one email: formula", round((p_old - y1) * x1, 3), "  chain of nudges", round(z_per_w * p_per_z * loss_per_p, 3))
print("knob w   : formula", round(slope_w, 4), "  nudge", round((bce(links, spam, 1.0 + tiny, -4.0) - start) / tiny, 4))
print("knob b   : formula", round(slope_b, 4), "  nudge", round((bce(links, spam, 1.0, -4.0 + tiny) - start) / tiny, 4))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `gap = predict_chance(x, w, b) - y` | Predicted chance minus the label, for every email. |
# | `slope_w = (gap * x).mean()` | Gap times input, then the average. |
# | `slope_b = gap.mean()` | The average gap. |
#
# ### Why not use squared gaps here too?
#
# It is a fair question. Squares worked well in Job 1.
#
# Take a spam email with `z = -8`. The neuron is sure that it is normal, so it is very wrong.
# We want a strong signal: "change now". We compare the slope that each loss gives.

# %%
# CORE: the signal for a very wrong neuron, with two different losses.
z, label = -8.0, 1.0
p = sigmoid(z)
print("chance given to the right answer:", round(p, 5))
print("slope with -ln(p)     :", round(p - label, 5))
print("slope with squared gap:", round(2 * (p - label) * p * (1 - p), 5))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_losses()

# %% [markdown]
# **Notice:** at `z = -8` the gray curve is flat. A flat curve has a slope near 0, so the neuron gets almost no signal. It stays wrong.
# The red curve is steep there, so the neuron learns quickly. This is why we use `-ln(p)` for yes-or-no questions.
#
# ## 9. Train the classifier
#
# **Why now:** we have all the parts for Job 2. A neuron that answers yes or no is called a **classifier**.
#
# The loop is the same as in Job 1. Only the gradient function is different. We start with both knobs at 0.

# %%
# CORE: the training loop for Job 2.
w, b = 0.0, 0.0
learning_rate = 0.2
losses = [bce(links, spam, w, b)]
print(f"start       w = {w:.3f}   b = {b:.3f}   loss = {losses[0]:.3f}")

for step in range(1, 3001):
    slope_w, slope_b = bce_gradient(links, spam, w, b)
    w = w - learning_rate * slope_w
    b = b - learning_rate * slope_b
    losses.append(bce(links, spam, w, b))
    if step in [1, 10, 100, 1000, 3000]:
        print(f"step {step:4d}   w = {w:.3f}   b = {b:.3f}   loss = {losses[-1]:.3f}")

print("switch point, -b / w =", round(-b / w, 2), "links")

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `w, b = 0.0, 0.0` | Starts with no opinion. Every email gets 0.5, so the loss is 0.693. |
# | `slope_w, slope_b = bce_gradient(...)` | Finds which way to turn each knob. |
# | `w = w - ...` and `b = b - ...` | Turns both knobs a little. |
# | `losses.append(...)` | Writes down the loss for the picture. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_classifier(links, spam, w, b, losses)

# %% [markdown]
# To get a yes or a no, we need a rule. The usual rule: say "spam" when the chance is above 0.5.
# We look at each email.

# %%
# CORE: from a chance to a decision.
for k, label in sorted(zip(links, spam)):
    p = predict_chance(k, w, b)
    decision = 1 if p > 0.5 else 0
    note = "" if decision == label else "   <- wrong"
    print(f"{k:.0f} links   chance {p:.2f}   decision {decision}   truth {label:.0f}{note}")

# %% [markdown]
# **Notice:** two emails are wrong, the ones with 3 and 4 links. The spam email has *fewer* links than the normal one.
# No switch point can get both right. So the neuron stays unsure and gives them chances in the middle. That is honest.
#
# ## 10. The decision boundary with two inputs
#
# **Why now:** one clue was not enough for those two emails. So we give the neuron a second clue: the number of exclamation marks.
#
# These are the same ten emails. Each one is now a dot on a flat map.

# %%
# CORE: ten emails with two clues each.
marks = np.array([1, 0, 3, 1, 0, 5, 2, 4, 1, 3], dtype=float)     # exclamation marks
X = np.column_stack([links, marks])                               # put the two lists side by side
print("shape of X:", X.shape, " (10 emails, 2 clues)")
print("the normal email with 4 links:", X[4])
print("the spam email with 3 links  :", X[5])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_clues(X, spam)

# %% [markdown]
# **Notice:** you can now draw a straight line between the circles and the squares. The second clue helped.
#
# With two inputs there are two weights, as in the neuron of section 1.
# The code hardly changes. We use a capital `X` for a table with one email per row.

# %%
# CORE: a training loop for any number of inputs.
def train_classifier(X, y, learning_rate, steps, w=None, b=0.0):
    if w is None:
        w = np.zeros(X.shape[1])
    for step in range(steps):
        p = sigmoid(X @ w + b)
        gap = p - y
        w = w - learning_rate * (X.T @ gap) / len(y)
        b = b - learning_rate * gap.mean()
    return w, b

w, b = train_classifier(X, spam, learning_rate=0.1, steps=1000)
p = sigmoid(X @ w + b)
print("weights:", w, "  bias:", round(b, 3))
print("chances:", p.round(2))
print("truth  :", spam)
print("correct:", ((p > 0.5) == (spam == 1)).sum(), "of", len(spam))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `w = np.zeros(X.shape[1])` | One weight per column of X. All start at 0. |
# | `p = sigmoid(X @ w + b)` | One dot product per row. Gives ten chances at once. |
# | `gap = p - y` | Predicted chance minus truth. |
# | `(X.T @ gap) / len(y)` | Gap times input, averaged over the emails, once for each clue. |
# | `gap.mean()` | The average gap, for the bias. |
#
# `X.T` is `X` with rows and columns swapped. So each row of `X.T` holds one clue for all ten emails.
#
# All ten are correct now.
#
# ### The line where the neuron changes its mind
#
# The chance is 0.5 where z is 0. With two inputs, that happens at many points. Together they form a **line**:
#
# $$w_1 x_1 + w_2 x_2 + b = 0$$
#
# This line is called the **decision boundary**. On one side the neuron says "yes", on the other side "no".
#
# To draw it, we need $x_2$ for each $x_1$. Move the other parts to the right side, then divide by $w_2$:
#
# $$x_2 = -\frac{w_1 x_1 + b}{w_2}$$

# %%
# CORE: find points on the boundary, and check that p is 0.5 there.
for x_1 in [0.0, 2.0, 4.0]:
    x_2 = -(w[0] * x_1 + b) / w[1]
    z = w[0] * x_1 + w[1] * x_2 + b
    print(f"links = {x_1}   marks = {x_2:.2f}   z = {abs(z):.2f}   chance = {sigmoid(z):.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_clues(X, spam, w, b)

# %% [markdown]
# The orange arrow is the **weight vector**: the two weights, drawn as an arrow.
#
# - It points to the "yes" side. If you walk that way, the chance goes up.
# - It makes a right angle (90 degrees) with the boundary.
#
# Why a right angle? If you walk **along** the boundary, z stays 0. So a step in that direction has a dot product of 0 with the weights.
# In week 3 you saw that a dot product of 0 means a right angle. We check it with numbers.

# %%
# CORE: walk along the boundary, then walk along the arrow.
point = np.array([2.0, -(w[0] * 2.0 + b) / w[1]])       # a point on the boundary
along = np.array([-w[1], w[0]])                         # a step along the boundary
arrow = w                                               # a step along the weight vector

print("z at the start            :", abs(round(w @ point + b, 3)))
print("z after a step along it   :", abs(round(w @ (point + along) + b, 3)))
print("z after a step on the arrow:", round(w @ (point + arrow) + b, 3))
print("dot product of weights and boundary direction:", w @ along)

# %% [markdown]
# ## 11. What one neuron cannot learn
#
# **Why now:** the neuron did both jobs well. But one neuron always draws **one straight line**. Is that always enough?
#
# Here is a small problem. A lamp has two switches. The lamp is on when **exactly one** switch is up.
# This pattern is called **XOR**, short for "exclusive or".
#
# | Switch 1 | Switch 2 | Lamp |
# |---|---|---|
# | 0 | 0 | 0 (off) |
# | 0 | 1 | 1 (on) |
# | 1 | 0 | 1 (on) |
# | 1 | 1 | 0 (off) |

# %%
# CORE: the data of the lamp.
X_lamp = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
lamp = np.array([0, 1, 1, 0], dtype=float)
print("shape:", X_lamp.shape, " (4 cases, 2 switches)")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_xor(X_lamp, lamp)

# %% [markdown]
# **Notice:** the two "on" squares sit in opposite corners. We need both on one side of a line. No straight line can do that.
# Take a pencil and try.
#
# Maybe training can find a trick? We try four different random starts.

# %%
# CORE: train on the lamp from four random starts.
rng = np.random.default_rng(0)          # a fixed seed, so that you get the same numbers
for trial in range(1, 5):
    w_start, b_start = rng.normal(size=2), rng.normal()
    w, b = train_classifier(X_lamp, lamp, 0.5, 5000, w_start, b_start)
    p = sigmoid(X_lamp @ w + b)
    loss = -(lamp * np.log(p) + (1 - lamp) * np.log(1 - p)).mean()
    print(f"start {trial}   chances {p.round(3)}   loss {loss:.3f}")

# %% [markdown]
# **Notice:** every start ends at the same place. The neuron says 0.5 for every case.
# The loss is 0.693, the coin flip from section 7.
#
# More training does not help. The problem is not the training. The problem is that one line is not enough.
#
# ### One more input fixes it
#
# We can help by hand. We add a third input: switch 1 **times** switch 2. It is 1 only when both switches are up.

# %%
# CORE: the same neuron, with one extra input.
both_up = X_lamp[:, 0] * X_lamp[:, 1]
X_more = np.column_stack([X_lamp, both_up])
w, b = train_classifier(X_more, lamp, 0.5, 5000)
print("inputs (switch 1, switch 2, both up):")
print(X_more)
print("weights:", w, "  bias:", round(b, 3))
print("chances:", sigmoid(X_more @ w + b).round(3))
print("truth  :", lamp)

# %% [markdown]
# It works now. The third weight is large and negative. It says: "if both are up, turn the lamp off".
#
# But we found this extra input ourselves, by looking at the problem. For text or images we could never do that by hand.
# In week 9, a **network** of neurons will make its own extra inputs. Before that, week 8 shows how to send slopes through many neurons.
#
# ## Recap
#
# Both jobs used the same four steps.
#
# | Step | Job 1: predict a number | Job 2: answer yes or no |
# |---|---|---|
# | Predict | `w * x + b` | `sigmoid(w * x + b)` |
# | Measure how wrong | average of the squared gaps (MSE) | average of `-ln(chance of the truth)` (BCE) |
# | Which way to turn | average of 2 times gap times input | average of gap times input |
# | Turn a little | `w = w - learning_rate * slope_w` | the same |
#
# **Remember**
#
# - Adding gaps fails, because plus and minus cancel. Squares fix that.
# - The slope tells you which way to turn a knob. Check every slope formula with a nudge.
# - The sigmoid turns any number into a chance between 0 and 1.
# - `-ln(p)` is small when the neuron is right, and very large when it is sure and wrong.
# - One neuron draws one straight boundary. XOR needs more than that.
#
# **Next:** open the practice notebook. You will write each of these pieces yourself, one small piece at a time.
