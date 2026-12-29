# %% [markdown]
# # Week 8 · Backpropagation: build an autograd engine
#
# Week 7 trained one neuron. You worked out its slope formulas on paper.
#
# This week you write a program that finds those slopes for you. It works for any formula made of small steps. Then you use it to train a small network of neurons.
#
# The program is called an **engine**. It is about one screen of plain Python.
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
# | Blue | a value, on the way forward |
# | Orange | a local slope, written on an arrow (and, in the network, a weight) |
# | Red | a gradient, on the way back |
# | Teal | what a small change really does (our check) |
# | Green | right, fixed, agrees |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Class (week 1):** a plan for making objects. Each object keeps its own data. A **method** is a function that belongs to a class.
# - **Slope (week 4):** how much the output moves when the input moves by one unit.
# - **Nudge (week 4):** change a number a tiny bit, and measure what happens.
# - **Chain rule (week 4):** when steps follow each other, multiply their slopes.
# - **Gradient descent (week 6):** take a small step against the slope, and repeat.
# - **Loss (week 7):** one number that says how wrong a model is.
# - **Gradient (week 7):** the slopes of the loss, one for each number we can change.
#
# First we load the libraries. The engine uses only plain Python and `math`. NumPy and matplotlib are only for pictures.

# %%
# CORE: load the libraries.
import math
import random
import time
import numpy as np
import matplotlib.pyplot as plt

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. It also copies the random numbers of the lesson page, so that section 10 matches the page. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, RED, TEAL = "#2747D4", "#C77700", "#C62F45", "#0B8A94"
GREEN, GRAY = "#17694A", "#8A92A6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def page_normal(seed):
    """The random numbers of the lesson page (mean 0, spread 1)."""
    state = [seed & 0xFFFFFFFF]

    def mul32(a, b):
        return (a * b) & 0xFFFFFFFF

    def uniform():
        state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        t = state[0]
        t = mul32(t ^ (t >> 15), t | 1)
        t ^= (t + mul32(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return (t ^ (t >> 14)) / 4294967296

    def normal():
        u = v = 0.0
        while u == 0:
            u = uniform()
        while v == 0:
            v = uniform()
        return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)
    return normal


def _f(v):
    text = f"{v:.4g}" if isinstance(v, (int, float)) else str(v)
    return text.replace("-", "−")


def _graph(nodes, edges, title, turns=None, note=None):
    """nodes: name -> dict(at, value, grad, new, label).
    edges: (from, to, local slope, bend)."""
    W, H = 1.45, 0.95
    xs = [n["at"][0] for n in nodes.values()]
    ys = [n["at"][1] for n in nodes.values()]
    left, right = min(xs) - 0.95, max(xs) + 0.95
    low, high = min(ys) - 0.85, max(ys) + 0.85
    for e in edges:
        if len(e) > 3 and e[3]:
            low, high = min(low, min(ys) - 1.0), max(high, max(ys) + 1.0)
    if note:
        low -= 0.45
    fig, ax = plt.subplots(figsize=((right - left) * 1.02, (high - low) * 0.92 + 0.35))
    for edge in edges:
        a, b, slope = edge[:3]
        bend = edge[3] if len(edge) > 3 else 0.0
        (x1, y1), (x2, y2) = nodes[a]["at"], nodes[b]["at"]
        p = np.array([x1 + W / 2, y1])
        q = np.array([x2 - W / 2, y2 + 0.22 * np.sign(y1 - y2)])
        ax.annotate("", xy=q, xytext=p, zorder=1, arrowprops=dict(
            arrowstyle="-|>", color=GRAY, lw=1.8, shrinkA=0, shrinkB=0,
            connectionstyle=f"arc3,rad={bend}"))
        if slope is not None:
            d = q - p
            mid = (p + q) / 2 + bend / 2 * np.array([d[1], -d[0]])
            ax.text(mid[0], mid[1], _f(slope), color=ORANGE, ha="center", va="center",
                    fontweight="bold", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=ORANGE, lw=1))
    for name, n in nodes.items():
        x, y = n["at"]
        ax.add_patch(plt.Rectangle((x - W / 2, y - H / 2), W, H, fc="white",
                                   ec="#333B55", lw=1.6, zorder=2))
        lines = [(f"{n.get('label', name)} = {_f(n['value'])}", BLUE)]
        if "new" in n:
            now = f"{n['new']:.6g}".replace("-", "−")
            lines.append((f"now {now}", TEAL))
        if "grad" in n:
            g = n["grad"]
            lines.append(("grad ?" if g is None else f"grad {_f(g)}",
                          GRAY if g is None else RED))
        for i, (text, color) in enumerate(lines):
            ax.text(x, y + 0.27 * ((len(lines) - 1) / 2 - i), text, color=color,
                    ha="center", va="center", zorder=3, fontsize=10.5)
        if turns and name in turns:
            ax.text(x, y + H / 2 + 0.23, f"turn {turns[name]}", color=RED,
                    ha="center", va="center", fontsize=9.5, fontweight="bold")
    if note:
        ax.text((left + right) / 2, low + 0.2, note[0], color=note[1], ha="center",
                fontweight="bold")
    ax.set_xlim(left, right)
    ax.set_ylim(low, high)
    ax.axis("off")
    ax.set_title(title)
    plt.show()


def draw_knobs(slopes=False):
    ws, xs = [2, -1, 1, 1], [1, 2, 3, 1]
    nodes = {f"w{i + 1}": dict(at=(0, 3.6 - 1.2 * i), value=w)
             for i, w in enumerate(ws)}
    nodes["s"] = dict(at=(3.1, 1.8), value=4)
    nodes["L"] = dict(at=(5.9, 1.8), value=9)
    if slopes:
        for i, x in enumerate(xs):
            nodes[f"w{i + 1}"]["grad"] = 6 * x
        nodes["s"]["grad"], nodes["L"]["grad"] = 6, 1
    edges = [(f"w{i + 1}", "s", x) for i, x in enumerate(xs)]
    edges.append(("s", "L", 6 if slopes else None))
    title = "One pass back gives all four slopes" if slopes else \
        "Four knobs (orange numbers: the inputs 1, 2, 3, 1)"
    _graph(nodes, edges, title)


def draw_time():
    knobs = [10, 100, 1000, 10000, 100000, 1000000]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(knobs, [k + 1 for k in knobs], "-o", color=TEAL, lw=2.5,
            label="nudging: one run for each knob, plus one")
    ax.plot(knobs, [2] * len(knobs), "-s", color=RED, lw=2.5,
            label="one run and one pass back")
    ax.axhline(86400, color=GRAY, ls="--")
    ax.text(10, 1.5e5, "one day", color="black")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 1e7)
    ax.legend(loc="upper left", bbox_to_anchor=(0.13, 1.0))
    ax.set_xlabel("number of knobs")
    ax.set_ylabel("seconds for one set of slopes")
    ax.set_title("If one run takes one second")
    plt.show()


def _formula_nodes(a, b, c):
    q = a * b
    s = q + c
    nodes = {"a": dict(at=(0, 2.6), value=a), "b": dict(at=(0, 1.2), value=b),
             "c": dict(at=(0, -0.2), value=c), "q": dict(at=(2.7, 1.9), value=q),
             "s": dict(at=(5.4, 0.85), value=s), "L": dict(at=(8.1, 0.85), value=s * s)}
    return nodes


def draw_formula(a, b, c, title="The forward pass: fill in the values"):
    edges = [("a", "q", None), ("b", "q", None), ("q", "s", None), ("c", "s", None),
             ("s", "L", None)]
    _graph(_formula_nodes(a, b, c), edges, title)


def draw_backward(grads, title, new=None):
    """grads: dict name -> gradient, or None for not known yet."""
    nodes = _formula_nodes(2, -3, 4)
    for name, node in nodes.items():
        node["grad"] = grads.get(name)
        if new:
            node["new"] = new[name]
    edges = [("a", "q", -3), ("b", "q", 2), ("q", "s", 1), ("c", "s", 1),
             ("s", "L", -4)]
    _graph(nodes, edges, title)


def draw_twice(grads=None, note=None):
    nodes = {"a": dict(at=(0, 1.6), value=3), "b": dict(at=(0, 0), value=2),
             "q": dict(at=(2.9, 0.4), value=6), "L": dict(at=(5.8, 1.1), value=9)}
    if grads:
        for name, g in grads.items():
            nodes[name]["grad"] = g
    edges = [("a", "q", 2), ("b", "q", 3), ("q", "L", 1), ("a", "L", 1, -0.22)]
    _graph(nodes, edges, "L = a·b + a: two arrows leave a", note=note)


def draw_order(order=None, x_grad=None, u_grad=None, note=None):
    nodes = {"x": dict(at=(0, 1), value=1.5), "u": dict(at=(2.7, 1), value=3),
             "v": dict(at=(5.4, 0), value=4), "L": dict(at=(8.1, 1), value=12)}
    turns = None
    if order:
        turns = {name: i + 1 for i, name in enumerate(order)}
        nodes["x"]["grad"], nodes["u"]["grad"] = x_grad, u_grad
        nodes["v"]["grad"], nodes["L"]["grad"] = 3, 1
    edges = [("x", "u", 2), ("u", "v", 1), ("u", "L", 4), ("v", "L", 3)]
    title = "u = 2x,  v = u + 1,  L = u·v" if not order else \
        "Order of passing back: " + ", ".join(order)
    _graph(nodes, edges, title, turns=turns, note=note)


def draw_logistic():
    p = 1 / (1 + math.exp(-0.2))
    nodes = {"w": dict(at=(0, 2), value=0.4), "x": dict(at=(0, 0.8), value=3),
             "b": dict(at=(0, -0.4), value=-1), "z": dict(at=(2.7, 0.8), value=0.2),
             "p": dict(at=(5.4, 0.8), value=round(p, 3)),
             "loss": dict(at=(8.1, 0.8), value=round(-math.log(p), 3))}
    edges = [("w", "z", None), ("x", "z", None), ("b", "z", None), ("z", "p", None),
             ("p", "loss", None)]
    _graph(nodes, edges, "One spam email with 3 links (big steps shown)")


def draw_value_graph(result, names, title, grads=False):
    """Draws the graph that the Values remember. names: dict Value -> name."""
    order, seen = [], set()

    def visit(v):
        if v not in seen:
            seen.add(v)
            for source, _ in v.sources:
                visit(source)
            order.append(v)
    visit(result)
    depth, height, rows = {}, {}, 0
    leaves = [v for v in order if not v.sources]
    for v in leaves:
        depth[v], height[v] = 0, (len(leaves) - 1 - rows) * 1.35
        rows += 1
    for v in order:
        if v.sources:
            depth[v] = 1 + max(depth[s] for s, _ in v.sources)
            height[v] = sum(height[s] for s, _ in v.sources) / len(v.sources)
    nodes, edges = {}, []
    for v in order:
        name = names.get(v, "number")
        nodes[id(v)] = dict(at=(2.7 * depth[v], height[v]), value=v.number, label=name)
        if grads:
            nodes[id(v)]["grad"] = v.grad
    for v in order:
        twice = len(v.sources) == 2 and v.sources[0][0] is v.sources[1][0]
        for i, (source, local) in enumerate(v.sources):
            bend = (0.35 if i == 0 else -0.35) if twice else 0.0
            edges.append((id(source), id(v), round(local, 4), bend))
    _graph(nodes, edges, title)


def draw_local():
    """Three small steps: move one input, hold the others still."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7))
    panels = [("product q = a·(−3)", "a", lambda a: a * -3, 2, 3, "q"),
              ("sum s = q + 4", "q", lambda q: q + 4, -6, -5, "s"),
              ("square L = s²", "s", lambda s: s * s, -2, -1.99, "L")]
    for ax, (title, name, f, x0, x1, out) in zip(axes, panels):
        span = 2.2
        g = np.linspace(x0 - span, x0 + span, 100)
        ax.plot(g, f(g), color=BLUE, lw=2.5)
        big = x0 + 1
        ax.plot([x0, big, big], [f(x0), f(x0), f(big)], color=TEAL, lw=2.5)
        ax.scatter([x0], [f(x0)], color=BLUE, s=55, zorder=3)
        ax.set_xlabel(f"input {name}", color=BLUE)
        ax.set_ylabel(f"output {out}", color=BLUE)
        slope = round((f(x0 + 1e-5) - f(x0)) / 1e-5, 2)
        ax.set_title(f"{title}\nlocal slope here: {_f(round(slope))}")
    plt.tight_layout()
    plt.show()


def draw_gates():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    g = np.linspace(-3, 3, 301)
    axes[0].plot(g, np.tanh(g), color=BLUE, lw=2.5)
    for x in [0.0, 2.0]:
        m = 1 - math.tanh(x) ** 2
        t = np.array([x - 0.7, x + 0.7])
        axes[0].plot(t, math.tanh(x) + m * (t - x), color=ORANGE, lw=2.5)
        axes[0].scatter([x], [math.tanh(x)], color=ORANGE, zorder=3)
        axes[0].annotate(f"slope {m:.2f}", (x, math.tanh(x)), color=ORANGE,
                         xytext=(12, -14) if x == 0 else (-20, -28),
                         textcoords="offset points")
    axes[0].set_title("tanh: an S-shaped curve from −1 to 1")
    axes[1].plot(g, np.maximum(0, g), color=BLUE, lw=2.5)
    axes[1].text(-2.6, 0.25, "gate closed:\nslope 0", color=ORANGE)
    axes[1].text(0.2, 2.2, "gate open:\nslope 1", color=ORANGE)
    axes[1].set_title("ReLU: the larger of 0 and x")
    for ax in axes:
        ax.set_xlabel("input x", color=BLUE)
        ax.set_ylabel("output", color=BLUE)
    plt.tight_layout()
    plt.show()


def draw_losses(right, wrong=None):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(right, "-o", color=GREEN, lw=2.5, label="gradients cleared (right)")
    if wrong:
        ax.plot(wrong, "--s", color=RED, lw=2.5, label="never cleared (mistake)")
    for i, v in enumerate(wrong or right):
        rising = i > 0 and v > (wrong or right)[i - 1]
        spot = (-7, 5) if rising else (7, 5)
        if wrong and i == 3:
            spot = (0, -17)
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=spot,
                    ha="center" if spot[0] == 0 else "right" if rising else "left",
                    color=RED if wrong else GREEN)
    ax.set_ylim(-0.6, 5)
    ax.set_xlim(-0.4, 6.6)
    ax.legend(loc="upper center")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("Six training steps")
    plt.show()


def draw_network():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    layers = [[(0, 2.2, "x1"), (0, 0.8, "x2")],
              [(3, 3.0 - i, f"hidden {i + 1}") for i in range(4)],
              [(6, 1.5, "output")]]
    for left, right in zip(layers, layers[1:]):
        for x1, y1, _ in left:
            for x2, y2, _ in right:
                ax.plot([x1 + 0.5, x2 - 0.5], [y1, y2], color=ORANGE, lw=1.3)
    for layer in layers:
        for x, y, name in layer:
            ax.add_patch(plt.Rectangle((x - 0.55, y - 0.3), 1.1, 0.6, fc="white",
                                       ec=BLUE, lw=2, zorder=3))
            ax.text(x, y, name, ha="center", va="center", color=BLUE, zorder=4)
    ax.text(1.5, 3.65, "4 × (2 weights + 1 bias) = 12", ha="center", color=ORANGE)
    ax.text(4.8, 3.65, "4 weights + 1 bias = 5", ha="center", color=ORANGE)
    ax.set_xlim(-0.7, 6.8)
    ax.set_ylim(-0.45, 3.9)
    ax.axis("off")
    ax.set_title("2 inputs, 4 hidden neurons, 1 output: 17 knobs")
    plt.show()


def _points(ax, points, targets, size=45):
    p, t = np.array(points), np.array(targets)
    ax.scatter(p[t > 0, 0], p[t > 0, 1], marker="o", s=size, color=TEAL,
               edgecolor="white", label="target +1", zorder=3)
    ax.scatter(p[t < 0, 0], p[t < 0, 1], marker="D", s=size, color=ORANGE,
               edgecolor="white", label="target −1", zorder=3)
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-2.3, 2.3)
    ax.set_aspect("equal")
    ax.set_xlabel("input x1", color=BLUE)
    ax.set_ylabel("input x2", color=BLUE)


def draw_points(points, targets):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    _points(ax, points, targets)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_title("24 points in four corners")
    plt.show()


def _answer(ax, answer, points, targets, title):
    """answer(x1, x2) gives the output of a network as a plain number."""
    from matplotlib.colors import LinearSegmentedColormap
    colors = LinearSegmentedColormap.from_list("two", [ORANGE, "white", TEAL])
    side = np.linspace(-2.3, 2.3, 31)
    out = [[answer(u, v) for u in side] for v in side]
    ax.contourf(side, side, out, levels=np.linspace(-1, 1, 11), cmap=colors, alpha=0.45)
    ax.contour(side, side, out, levels=[0], colors="black")
    _points(ax, points, targets, size=30)
    ax.set_title(title, fontsize=10.5)


def draw_results(curves, answers, points, targets):
    """curves: list of (name, losses). answers: list of (name, function)."""
    n = len(answers) + (1 if curves else 0)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.9))
    if curves:
        for (name, curve), color, style in zip(curves, [GREEN, RED], ["-", "--"]):
            axes[0].plot(curve, color=color, ls=style, lw=2.5, label=name)
        axes[0].set_xlabel("step")
        axes[0].set_ylabel("mean squared error")
        axes[0].set_title("Loss", fontsize=10.5)
        axes[0].set_ylim(0, 1.8)
        axes[0].legend(fontsize=9.5)
    for ax, (name, answer) in zip(axes[1 if curves else 0:], answers):
        _answer(ax, answer, points, targets, name)
    plt.tight_layout()
    plt.show()


def draw_hidden(answer, neurons, points, targets):
    """neurons: list of (w1, w2, bias) as plain numbers."""
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    _answer(ax, answer, points, targets, "One dashed line for each hidden neuron")
    u = np.array([-2.3, 2.3])
    for i, (w1, w2, b) in enumerate(neurons):
        ax.plot(u, -(w1 * u + b) / w2, ls=["--", "-.", ":", (0, (8, 3))][i % 4],
                lw=2, color=["#333B55", BLUE, RED, GREEN][i % 4],
                label=f"hidden {i + 1}")
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-2.3, 2.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. The price of a slope
#
# **Why now:** week 7's loop had two lines for two slopes, worked out by hand. The next network has many knobs. Where do their slopes come from?
#
# A **knob** is a number that training may change, such as a weight (week 7). It is also called a **parameter**. A new model design would need new slope formulas.
#
# Here is a small model with four knobs. It multiplies each knob by its input and adds the four products into `s`. The loss is `L = (s - 1)` squared.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_knobs()

# %%
# CORE: the model, with a list that counts its runs.
inputs = [1.0, 2.0, 3.0, 1.0]
runs = []

def run_model(knobs):
    runs.append(1)                      # remember that the model ran once
    s = sum(w * x for w, x in zip(knobs, inputs))
    return (s - 1) ** 2

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `runs.append(1)` | Adds one item to the list each time, so `len(runs)` is the number of runs. |
# | `s = sum(...)` | Multiplies each knob by its input, and adds the four products. |
# | `return (s - 1) ** 2` | The loss. `**` means "to the power of". |
#
# The first way to find a slope is to **nudge** (week 4). Change one knob by 0.01, run everything again, and compare.
#
# Before you run the next cell, guess: how many runs will four knobs need?

# %%
# CORE: nudge one knob at a time, and count the runs.
knobs = [2.0, -1.0, 1.0, 1.0]
base = run_model(knobs)
for i in range(4):
    moved = list(knobs)                 # a copy of the knobs
    moved[i] = moved[i] + 0.01
    new = run_model(moved)
    print(f"knob {i + 1}: L {base:.0f} -> {new:.4f}, slope {(new - base) / 0.01:.2f}")
print("runs:", len(runs))

# %% [markdown]
# **Notice:** four knobs needed five runs. Nudging needs one run for each knob, plus one.
#
# The second way is to start at the loss and walk **back**. The slope of `L` for `s` is 2 times (`s` minus 1), which is 6. Each knob reaches `L` only through `s`.

# %%
# CORE: one pass back. The number 6 is computed once, then used four times.
s = sum(w * x for w, x in zip(knobs, inputs))
slope_for_s = 2 * (s - 1)
slopes = [slope_for_s * x for x in inputs]
print("s =", s, "  slope for s =", slope_for_s)
print("slopes for the four knobs:", slopes)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_knobs(slopes=True)

# %% [markdown]
# **Notice:** these are the exact slopes 6, 12, 18 and 6. The nudges gave nearly the same numbers. All four share the factor 6.
#
# This reuse is the whole idea. The method is called **backpropagation**: pass the slope back from the loss to every knob. One pass back costs about as much as one run.
#
# A program that does this for any formula is doing **automatic differentiation**. In machine learning, people call such a program **autograd**. Now count the price for a large model.

# %%
# CORE: the time for one set of slopes, if one run takes one second.
for n in [10_000, 100_000, 1_000_000]:
    seconds = n + 1
    print(f"{n:>9,} knobs: nudging {seconds:>9,} s = {seconds / 3600:6.1f} hours")
print("one pass back: about 2 s for any number of knobs")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_time()

# %% [markdown]
# **Notice:** a million knobs need 277.8 hours, about 11.6 days, for one training step. One pass back stays near 2 seconds.
#
# ## 2. Every formula is a graph
#
# **Why now:** one pass back only works if we know which number was made from which. So first we draw that.
#
# Our formula for the week is $L = (a \cdot b + c)^2$. We start with $a = 2$, $b = -3$ and $c = 4$. Work it out in three small steps, and name each result.

# %%
# CORE: the forward pass, one small step per line.
a, b, c = 2.0, -3.0, 4.0
q = a * b
s = q + c
L = s ** 2
print("q =", q, "  s =", s, "  L =", L)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_formula(2, -3, 4)

# %% [markdown]
# **Notice:** there is one box for each value. There is one arrow from a value to each result that uses it. This picture is called a **computational graph**, or a **graph** for short.
#
# The boxes with no incoming arrows are the **inputs**. A network's weights are among them. Filling in the values from the inputs to the result is the **forward pass**.
#
# $$q = a \cdot b \qquad s = q + c \qquad L = s^2$$
#
# Now change `c` from 4 to 5. Before you run the cell, say which boxes must be computed again.

# %%
# CORE: change one input. Which results change?
c = 5.0
q = a * b
s = q + c
L = s ** 2
print("q =", q, "  s =", s, "  L =", L)

# %% [markdown]
# **Notice:** `q` did not change, because no arrow leads from `c` to `q`. A change travels along the arrows. The slopes will travel along the same arrows, in the other direction.
#
# ## 3. One step, one nudge
#
# **Why now:** the graph has only small steps. For a step this small the slope is easy.
#
# The **local slope** of a step is the slope of that one step alone. The rest of the graph is ignored. Its other name is the **local gradient**.
#
# We need a function that measures a slope. It nudges the input a tiny bit up and down.

# %%
# CORE: measure the slope of a one-input function at x.
def slope_of(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `f` | A function with one input. We can pass a function into a function. |
# | `h=1e-5` | The size of the nudge: 0.00001. |
# | `f(x + h) - f(x - h)` | How much the output changed between the two nudges. |
# | `/ (2 * h)` | Divides by the total distance, which is twice the nudge. |
#
# `lambda a: a * -3` is a short way to write a function with input `a`. Start with the product `q = a * b`. Hold `b` still at -3 and nudge `a`.

# %%
# CORE: the two local slopes of a product.
toward_a = slope_of(lambda a: a * -3.0, 2.0)     # b is held still
toward_b = slope_of(lambda b: 2.0 * b, -3.0)     # a is held still
print("slope toward a:", round(toward_a, 4))
print("slope toward b:", round(toward_b, 4))

# %% [markdown]
# **Notice:** the slope toward `a` is `b`, and the slope toward `b` is `a`. In a product, each input gets the **other** one. Here is why, with a small change $h$:
#
# $$(a + h) \cdot b = a \cdot b + h \cdot b$$
#
# The result moved by $b$ times the change. Now the sum and the square.

# %%
# CORE: the local slopes of a sum and of a square.
print("sum, toward q:", round(slope_of(lambda q: q + 4.0, -6.0), 4))
print("sum, toward c:", round(slope_of(lambda c: -6.0 + c, 4.0), 4))
change = (-2.0 + 0.01) ** 2 - (-2.0) ** 2
print("square: s moves by 0.01, L moves by", round(change, 4))
print("square, at s = -2:", round(slope_of(lambda s: s ** 2, -2.0), 4))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_local()

# %% [markdown]
# **Notice:** a change passes through a sum without any change in size. The square has slope $2s$, so at $s = -2$ it is -4.
#
# Two more steps appear in neurons. **tanh** squeezes any number to a number between -1 and 1. Its curve has an S shape, like the sigmoid of week 7.
#
# **ReLU** keeps a positive number and turns a negative number into 0. Week 9 compares the two.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_gates()

# %%
# CORE: the local slopes of tanh and ReLU.
def relu_of(x):
    return max(0.0, x)

for x in [0.0, 2.0]:
    z = math.tanh(x)
    print(f"tanh at {x}: nudge {slope_of(math.tanh, x):.4f}, 1 - z*z {1 - z * z:.4f}")
print("ReLU at -1.5:", slope_of(relu_of, -1.5))
print("ReLU at  1.5:", round(slope_of(relu_of, 1.5), 4))

# %% [markdown]
# **Notice:** the slope of tanh is $1 - z^2$, where $z$ is its output. At $x = 2$ only 0.07 of a change gets through.
#
# ReLU is like a gate. For a negative input it is closed, with slope 0. For a positive input it is open, with slope 1.
#
# | Step | Forward | Local slope for each input |
# |---|---|---|
# | sum | $a + b$ | 1 and 1 |
# | product | $a \cdot b$ | $b$ and $a$ |
# | power | $a^k$ | $k \cdot a^{k-1}$ |
# | tanh | $z = \tanh(x)$ | $1 - z^2$ |
# | ReLU | $\max(0, x)$ | 1 if $x > 0$, else 0 |
#
# ## 4. The backward pass
#
# **Why now:** we have the slope of every step. Now we join them, from the result back to the knobs.
#
# The **gradient** of a box says how much $L$ moves for each unit that box moves. In week 7 the gradient was the pair of slopes for `w` and `b`. It is the same idea, now for every box.
#
# Here is the graph with the local slopes in orange. The gradients are still unknown.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_backward({}, "Before the backward pass: no gradient is known")

# %% [markdown]
# We start at the result. If $L$ moves by 1, then $L$ moves by 1. So the gradient of $L$ is 1.
#
# Each arrow then passes back one product. It is the gradient of the output, times the local slope. This is the **chain rule** from week 4:
#
# $$\underbrace{\text{gradient of an input}}_{\text{what we want}} = \underbrace{\text{gradient of the output}}_{\text{already known}} \times \underbrace{\text{local slope}}_{\text{on the arrow}}$$
#
# Predict `ds`, then `dq` and `dc`, before you run the cell.

# %%
# CORE: the first two arrows back.
a, b, c = 2.0, -3.0, 4.0
q, s = a * b, a * b + c
dL = 1.0                 # the gradient of L
ds = dL * (2 * s)        # through the square: local slope 2s
dq = ds * 1.0            # through the sum: local slope 1
dc = ds * 1.0
print("ds =", ds, "  dq =", dq, "  dc =", dc)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
found = {"L": 1, "s": ds, "q": dq, "c": dc}
draw_backward(found, "Back through the square and the sum")

# %% [markdown]
# **Notice:** the sum gives -4 to each of its inputs. It does not share it between them.
#
# Now the product. `a = 2` and `b = -3`, and the gradient of `q` is -4. What reaches `a`?

# %%
# CORE: through the product. Each input gets the other value.
da = dq * b
db = dq * a
print("da =", da, "  db =", db)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
found = {"L": 1, "s": ds, "q": dq, "c": dc, "a": da, "b": db}
draw_backward(found, "All six gradients")

# %% [markdown]
# **Notice:** each box needed two things only: its own gradient and its local slopes. No box needed the whole formula. Read the result as a sentence: when `a` rises by one unit, `L` rises at the rate 12.
#
# **Check with a nudge.** The next function nudges one input at a time. We will use it all week.
#
# The star in `f(*up)` is new. It hands over the items of the list `up` as separate inputs, as if you had written `f(up[0], up[1])` and so on.

# %%
# CORE: gradients by nudging, for a function with several inputs.
def nudge_gradients(f, numbers, h=1e-5):
    grads = []
    for i in range(len(numbers)):
        up, down = list(numbers), list(numbers)
        up[i] += h
        down[i] -= h
        grads.append((f(*up) - f(*down)) / (2 * h))
    return grads

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `up, down = list(numbers), list(numbers)` | Two copies of the inputs. |
# | `up[i] += h` | Moves only input number `i` up. `+=` means "add to it". |
# | `f(*up)` | Calls `f` with the items of the list as its inputs. |
# | `grads.append(...)` | Saves the slope for input `i`. |

# %%
# CORE: our gradients by hand against the nudges.
def formula(a, b, c):
    return (a * b + c) ** 2

print("by hand :", [da, db, dc])
print("nudging :", [round(g, 6) for g in nudge_gradients(formula, [2.0, -3.0, 4.0])])

# %% [markdown]
# **Notice:** the two lines agree. A gradient also predicts the future. Raise `a` from 2 to 2.01: the gradient says that `L` rises by 0.12.

# %%
# CORE: what really happens when a rises by 0.01.
new_L = formula(2.01, -3.0, 4.0)
print("L was", formula(2.0, -3.0, 4.0), "and is now", round(new_L, 4))
print("predicted rise:", round(da * 0.01, 4), "  real rise:", round(new_L - 4.0, 4))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_backward(found, "Raise a from 2 to 2.01",
              new={"a": 2.01, "b": -3, "c": 4, "q": -6.03, "s": -2.03, "L": 4.1209})

# %% [markdown]
# The small difference comes from the slope, which changes a little along the way.
#
# **Your task.** You may move one input by 0.1, up or down. Which move makes `L` smallest? Use the gradients to decide, then run the cell.

# %%
# CORE: try all six moves of size 0.1.
for i, name in enumerate(["a", "b", "c"]):
    for change in [0.1, -0.1]:
        moved = [2.0, -3.0, 4.0]
        moved[i] += change
        print(f"{name} moves by {change:+.1f}:  L = {formula(*moved):.2f}")

# %% [markdown]
# **Notice:** lowering `a` wins, with `L = 2.89`. The gradient of `a` is the largest one, 12, and it is positive. So `a` should go down.
#
# ## 5. A number that remembers: `Value`
#
# **Why now:** you did every move by hand. Now a program should record the graph while Python computes.
#
# A `Value` holds one number. It also holds its gradient and its **sources**. The sources are pairs: an input `Value`, and the local slope toward it.
#
# | For `q = a * b` | What `q` must hold |
# |---|---|
# | number | -6 |
# | grad | 0, until the backward pass |
# | sources | (`a`, -3) and (`b`, 2) |
#
# A class can be long. So we build it in pieces: first a small class, then one short cell for each operation.

# %%
# CORE: the small first version of the class.
class Value:
    __slots__ = ("number", "grad", "sources")     # saves memory

    def __init__(self, number, sources=()):
        self.number = number
        self.grad = 0.0
        self.sources = sources

    def __repr__(self):
        return f"Value({self.number:.4g}, grad {self.grad:.4g})"

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `__slots__` | Lists the only names an object may hold. This saves memory, and we create many objects. |
# | `def __init__(...)` | Runs when you write `Value(2.0)` (week 1). |
# | `sources=()` | An input was made from nothing, so its sources are empty. |
# | `def __repr__` | Says how Python should print a `Value`. |
# | `:.4g` | Prints at most four digits. |

# %%
# CORE: make three inputs.
a, b, c = Value(2.0), Value(-3.0), Value(4.0)
print(a)
print("sources of a:", a.sources)

# %% [markdown]
# Python does not know yet what `a * b` means for two Values. A method with two underscores on each side is a **special method**. Python calls `__add__` when it meets `+`, and `__mul__` when it meets `*`.
#
# We can write a function first and attach it to the class afterwards. Attaching `add` as `Value.__add__` is the same as writing it inside the class.

# %%
# CORE: teach Value to add.
def add(self, other):
    total = self.number + other.number
    return Value(total, ((self, 1.0), (other, 1.0)))

Value.__add__ = add

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `self`, `other` | The Values left and right of the `+`. |
# | `total` | The number of the result. |
# | `((self, 1.0), (other, 1.0))` | The sources: both local slopes of a sum are 1. |
# | `Value.__add__ = add` | From now on, `x + y` calls `add(x, y)`. |

# %%
# CORE: teach Value to multiply.
def mul(self, other):
    product = self.number * other.number
    return Value(product, ((self, other.number), (other, self.number)))

Value.__mul__ = mul

# %% [markdown]
# **Notice:** in the pair for `self` stands `other.number`, and the reverse. This is the rule of the product: each input gets the other value.

# %%
# CORE: compute with Values. The graph is recorded on the way.
q = a * b
print(q)
print("sources of q:", q.sources)

# %% [markdown]
# **Notice:** `q` holds -6, and it remembers `a` with slope -3 and `b` with slope 2.

# %%
# CORE: two more lines. The square is written as s * s.
s = q + c
L = s * s
print(L)
print("sources of L:", L.sources)

# %% [markdown]
# **Notice:** `L` stores `s` twice, with slope -2 each time. Together that is the -4 you found by hand. Every source knows its own sources, so the whole graph can be reached from `L`.

# %%
# CORE: give the Values names, for printing and drawing.
names = {a: "a", b: "b", c: "c", q: "q", s: "s", L: "L"}

def show(v, depth=0):
    print("    " * depth + f"{names[v]} = {v.number:g}")
    for source, local in v.sources:
        show(source, depth + 1)

show(L)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `names = {a: "a", ...}` | A dictionary from each Value to its name. |
# | `"    " * depth` | Spaces at the start: deeper boxes move to the right. |
# | `show(source, depth + 1)` | The function calls itself for each source. |
#
# `s` is printed twice, because it is used twice. In memory there is only one `s`. This is about to matter.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_value_graph(L, names, "The graph that the Values remember")

# %% [markdown]
# ## 6. The right order
#
# **Why now:** to pass a gradient back from a box, the box must first have its **whole** gradient. So the order of the boxes matters.
#
# Here is a new small formula: $u = 2x$, $v = u + 1$, $L = u \cdot v$, at $x = 1.5$. The box `u` has two users, `v` and `L`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_order()

# %% [markdown]
# A box may pass its gradient back only after every box that uses it has passed one to it. First we list each box **after** its inputs. Then we read the list from the end.
#
# To list a box: list its sources first, then the box itself. Skip any box that is already listed.

# %%
# CORE: list every box after its sources.
def inputs_first(result):
    order, seen = [], set()
    def visit(v):
        if v in seen: return
        seen.add(v)
        for source, _ in v.sources:
            visit(source)
        order.append(v)
    visit(result)
    return order

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `order, seen = [], set()` | The list we build, and the boxes we have met. |
# | `def visit(v):` | A function inside the function. It lists one box. |
# | `if v in seen: return` | A box is listed only once. |
# | `for source, _ in v.sources:` | `_` means "we do not use the local slope here". |
# | `order.append(v)` | Adds the box only after all its sources. |
#
# Such a list is called a **topological order**. Before you run the next cell, say which name comes first.

# %%
# CORE: the order for our first graph.
print([names[v] for v in inputs_first(L)])
print("from the end:", [names[v] for v in reversed(inputs_first(L))])

# %% [markdown]
# **Notice:** `s` appears once, though `L` uses it twice. Read from the end, every box comes after all of its users.
#
# Now the backward pass is short. Clear the gradients, set the result to 1, and walk from the end.

# %%
# CORE: the backward pass.
def backpropagate(result):
    order = inputs_first(result)
    for v in order:
        v.grad = 0.0
    result.grad = 1.0
    for v in reversed(order):
        for source, local in v.sources:
            source.grad += v.grad * local

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `order = inputs_first(result)` | All boxes, each after its sources. |
# | `v.grad = 0.0` | Every gradient starts at 0. |
# | `result.grad = 1.0` | The result moves one for one with itself. |
# | `for v in reversed(order):` | Takes users before the things they use. |
# | `source.grad += v.grad * local` | Gradient of the output times local slope, **added** to the source. |
#
# The last line is the whole of backpropagation. The other lines keep things in order.

# %%
# CORE: run it on the formula of the week.
backpropagate(L)
print("a:", a)
print("b:", b)
print("c:", c)
print("s:", s)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_value_graph(L, names, "After backpropagate(L)", grads=True)

# %% [markdown]
# **Notice:** `a` has 12, `b` has -8 and `c` has -4. These are your numbers from section 4. You did not write one slope formula for this graph.
#
# ## 7. Three mistakes, on purpose
#
# **Why now:** each of these mistakes runs without any error message. The numbers are wrong, and nothing warns you.
#
# ### A value used twice
#
# Take $L = a \cdot b + a$ at $a = 3$, $b = 2$. Two arrows leave `a`: one to the product, one to the sum.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_twice()

# %%
# CORE: find the truth first, with a nudge.
def twice(a, b):
    return a * b + a

print("L =", twice(3.0, 2.0))
print("gradient of a by nudging:", round(nudge_gradients(twice, [3.0, 2.0])[0], 4))

# %% [markdown]
# **Notice:** the truth is 3. A change of `a` travels along both routes. The product route gives 2, and the direct route gives 1.
#
# Multiply the slopes along each route, then **add** the routes:
#
# $$\text{gradient of } a = \underbrace{b}_{\text{through the product}} + \underbrace{1}_{\text{directly}} = 3$$
#
# **Mistake 1: overwrite instead of add.** The next function changes one line: `=` in place of `+=`. Predict the gradient of `a` before you run it.

# %%
# CORE: the backward pass with one wrong line.
def backpropagate_overwriting(result):
    order = inputs_first(result)
    for v in order:
        v.grad = 0.0
    result.grad = 1.0
    for v in reversed(order):
        for source, local in v.sources:
            source.grad = v.grad * local      # mistake: = where += should be

# %% [markdown]
# Only the last line differs from `backpropagate`. It replaces the old gradient instead of adding to it.

# %%
# CORE: the mistake, and the repair.
a, b = Value(3.0), Value(2.0)
backpropagate_overwriting(a * b + a)
print("with =  : gradient of a is", a.grad)
backpropagate(a * b + a)
print("with += : gradient of a is", a.grad)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_twice({"a": 3, "b": 3, "q": 1, "L": 1},
           note=("fixed with +=: 1 + 2 = 3, not 2", GREEN))

# %% [markdown]
# **Notice:** with `=`, the 1 from the direct route was thrown away. Only the last arrival, 2, stayed.
#
# Try `b = 0`. The next cell shows the worst case.

# %%
# CORE: at b = 0 the mistake hides a whole input.
a, b = Value(3.0), Value(0.0)
L = a * b + a
backpropagate_overwriting(L)
print("L =", L.number, "  with =  :", a.grad)
backpropagate(L)
print("L =", L.number, "  with += :", a.grad)

# %% [markdown]
# With `=`, the engine says that `a` has no effect, although `L` equals `a`. Formulas that use each value only once still come out right. So this mistake is easy to miss.
#
# In a network, one input feeds every neuron of a layer. So almost every number is used more than once.
#
# ### The wrong order
#
# **Mistake 2: a box passes on too early.** The next function takes the order as a list of names. The local slopes are the same, and only the order changes.

# %%
# CORE: pass back in an order that we choose.
def run_in_order(order):
    x = Value(1.5)
    u = x * Value(2.0)
    v = u + Value(1.0)
    L = u * v
    boxes, L.grad = {"L": L, "u": u, "v": v}, 1.0
    for name in order:
        for source, local in boxes[name].sources:
            source.grad += boxes[name].grad * local
    return x.grad, u.grad

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `u = x * Value(2.0)` | `u = 2x`, built from two Values. |
# | `boxes, L.grad = {...}, 1.0` | A dictionary from name to box, and the start value 1. |
# | `for name in order:` | Passes back from one box at a time, in your order. |
# | `return x.grad, u.grad` | Gives back two gradients. |
#
# Now try the order `L, u, v`. `u` passes on before `v` has reported to it. What will `x` receive?

# %%
# CORE: the mistake in the order, and the repair.
gx, gu = run_in_order(["L", "u", "v"])
print(f"mistake L, u, v:  x gets {gx:.0f}, u ends with {gu:.0f}")
gx, gu = run_in_order(["L", "v", "u"])
print(f"right   L, v, u:  x gets {gx:.0f}, u ends with {gu:.0f}")
truth = nudge_gradients(lambda x: 2 * x * (2 * x + 1), [1.5])[0]
print("nudging        :  x =", round(truth, 4))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_order(["L", "u", "v"], x_grad=8, u_grad=7,
           note=("mistake: x got 4 × 2 = 8, before u was complete", RED))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_order(["L", "v", "u"], x_grad=14, u_grad=7,
           note=("fixed: v before u, so x gets 7 × 2 = 14", GREEN))

# %% [markdown]
# **Notice:** in the wrong order, `u` ends with the right gradient, 7. But it had already passed 4 on to `x`, and nothing corrects that.
#
# This is why we check gradients with nudges.
#
# ### Gradients that are never cleared
#
# In training, the knobs stay the same objects from step to step. Their gradients are still there from the last step.
#
# Most libraries clear the gradients in a separate line. So we split our function in two, to show what that line does.

# %%
# CORE: clearing, and passing back, as two separate tools.
def clear_gradients(knobs):
    for p in knobs:
        p.grad = 0.0

def backward(result):
    result.grad = 1.0
    for v in reversed(inputs_first(result)):
        for source, local in v.sources:
            source.grad += v.grad * local

# %% [markdown]
# The loop below trains the three knobs of $L = (a \cdot b + c)^2$. It starts at `a = 2`, `b = -3` and `c = 4`. It uses the learning rate 0.01 (week 6).

# %%
# CORE: the right training loop. Six steps, seven losses.
a, b, c = Value(2.0), Value(-3.0), Value(4.0)
right = []
for step in range(7):
    s = a * b + c
    L = s * s
    right.append(L.number)
    clear_gradients([a, b, c])
    backward(L)
    for p in [a, b, c]: p.number -= 0.01 * p.grad
print("losses:", [f"{v:.2f}" for v in right])

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `s = a * b + c` and `L = s * s` | The forward pass builds a new graph. |
# | `right.append(L.number)` | Writes down the loss before the step. |
# | `clear_gradients(...)` | Sets the knob gradients back to 0. |
# | `backward(L)` | Fills in the gradients. |
# | `p.number -= 0.01 * p.grad` | Turns each knob a little, against its gradient. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_losses(right)

# %% [markdown]
# **Mistake 3: someone forgets to clear.** A **comment** is a line that starts with `#`, and Python skips it. The next cell is the same loop with one line turned into a comment. Will the loss still go to 0?

# %%
# CORE: the same loop, without clearing.
a, b, c = Value(2.0), Value(-3.0), Value(4.0)
stale = []
for step in range(7):
    s = a * b + c
    L = s * s
    stale.append(L.number)
    # clear_gradients([a, b, c])          # mistake: this line is missing
    backward(L)
    for p in [a, b, c]: p.number -= 0.01 * p.grad
print("losses:", [f"{v:.2f}" for v in stale])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_losses(right, stale)

# %% [markdown]
# **Notice:** the broken loop falls faster at first, to 0.16 after three steps. Then it climbs back to 4.07. The old slopes keep pushing after the lowest point is passed.
#
# With the line back, the losses fall: 4.00, 2.10, 1.16, 0.66, 0.38, 0.22, 0.13. Our `backpropagate` clears the gradients itself, so we cannot forget it.
#
# ## 8. The full engine
#
# **Why now:** our engine can add and multiply only. A neuron also needs tanh. And we want to write `2 * a` with a plain number.
#
# The function `wrap` turns a plain number into a `Value`. A `Value` stays as it is.

# %%
# CORE: turn a plain number into a Value.
def wrap(x):
    return x if isinstance(x, Value) else Value(float(x))

print(wrap(5))
print(wrap(Value(2.0)))

# %% [markdown]
# `isinstance(x, Value)` asks: is `x` already a `Value`? Now we write `add` and `mul` again, with one new line each, and attach them again.

# %%
# CORE: add and multiply now accept plain numbers.
def add(self, other):
    other = wrap(other)
    return Value(self.number + other.number, ((self, 1.0), (other, 1.0)))

def mul(self, other):
    other = wrap(other)
    pairs = ((self, other.number), (other, self.number))
    return Value(self.number * other.number, pairs)

Value.__add__, Value.__mul__ = add, mul

# %% [markdown]
# Python meets `2 + a` differently: the number is on the left. It then calls `__radd__` on `a`, "reversed add". For sum and product the order does not matter, so we reuse our functions.

# %%
# CORE: a number on the left side.
Value.__radd__ = add
Value.__rmul__ = mul

a = Value(3.0)
print(a + 1, 1 + a, 2 * a)

# %% [markdown]
# Next, the power. The **exponent** `k` says which power, as in $a^k$. It is a plain number, and the local slope is $k \cdot a^{k-1}$.

# %%
# CORE: a to the power k.
def power(self, k):
    local = k * self.number ** (k - 1)
    return Value(self.number ** k, ((self, local),))

Value.__pow__ = power
print(Value(3.0) ** 2, "  local slope:", (Value(3.0) ** 2).sources[0][1])

# %% [markdown]
# The comma in `((self, local),)` makes a group with one pair. Next, tanh with its local slope $1 - z^2$.

# %%
# CORE: tanh, one new step.
def tanh(self):
    z = math.tanh(self.number)
    return Value(z, ((self, 1.0 - z * z),))

Value.tanh = tanh
print(Value(2.0).tanh(), "  local slope:", round(Value(2.0).tanh().sources[0][1], 4))

# %% [markdown]
# The new method makes one new box with one source. Python now understands `a.tanh()`.

# %%
# CORE: ReLU, the gate.
def relu(self):
    local = 1.0 if self.number > 0 else 0.0
    return Value(max(0.0, self.number), ((self, local),))

Value.relu = relu
print(Value(-1.5).relu(), Value(1.5).relu())

# %% [markdown]
# The function `exp` computes $e$ to the power of `x`, where $e$ is about 2.718. Its local slope is its own output.
#
# The function `log` is the natural logarithm (week 5). Its local slope is $1/x$.

# %%
# CORE: e to the power x.
def exp(self):
    e = math.exp(self.number)
    return Value(e, ((self, e),))

Value.exp = exp
print(Value(1.0).exp())

# %% [markdown]
# **Notice:** $e^1$ is about 2.718. The local slope `e` is the output itself.

# %%
# CORE: the natural logarithm.
def log(self):
    local = 1.0 / self.number
    return Value(math.log(self.number), ((self, local),))

Value.log = log
print(Value(1.0).log())

# %% [markdown]
# Minus and divide need no new slopes. $x - y = x + (-1) \cdot y$, and $x / y = x \cdot y^{-1}$. So we build them from steps we have.

# %%
# CORE: minus, from multiply and add.
def neg(self):
    return self * -1.0

def sub(self, other):
    return self + (-wrap(other))

def rsub(self, other):
    return wrap(other) - self

Value.__neg__, Value.__sub__, Value.__rsub__ = neg, sub, rsub

# %% [markdown]
# `__neg__` handles `-x`, and `__sub__` handles `x - y`. `__rsub__` handles a number minus a Value, such as `1 - p`.

# %%
# CORE: divide, from multiply and power.
def truediv(self, other):
    return self * wrap(other) ** -1

def rtruediv(self, other):
    return wrap(other) / self

Value.__truediv__, Value.__rtruediv__ = truediv, rtruediv

# %% [markdown]
# `__truediv__` handles `x / y`. `__rtruediv__` handles a number divided by a Value, such as `1 / x`.

# %%
# CORE: all the new steps in one formula.
x = Value(3.0)
y = 2 * x + 1 / x - 5
backpropagate(y)
print("y =", y)
print("x =", x)
print("by hand, the gradient is 2 - 1/9 =", round(2 - 1 / 9, 4))

# %% [markdown]
# **Notice:** the gradient of `x` agrees with the hand formula. Here `2 * x`, `1 / x` and `- 5` all used `wrap`.
#
# ### The whole class
#
# Here is the class as people normally write it. It is the same thing as the pieces above. You do not need to run it.
#
# ```python
# class Value:
#     __slots__ = ("number", "grad", "sources")
#
#     def __init__(self, number, sources=()):
#         self.number = number
#         self.grad = 0.0
#         self.sources = sources
#
#     def __repr__(self):
#         return f"Value({self.number:.4g}, grad {self.grad:.4g})"
#
#     def __add__(self, other):
#         other = wrap(other)
#         return Value(self.number + other.number, ((self, 1.0), (other, 1.0)))
#
#     def __mul__(self, other):
#         other = wrap(other)
#         pairs = ((self, other.number), (other, self.number))
#         return Value(self.number * other.number, pairs)
#
#     def __pow__(self, k):
#         return Value(self.number ** k, ((self, k * self.number ** (k - 1)),))
#
#     def tanh(self):
#         z = math.tanh(self.number)
#         return Value(z, ((self, 1.0 - z * z),))
#
#     def relu(self):
#         local = 1.0 if self.number > 0 else 0.0
#         return Value(max(0.0, self.number), ((self, local),))
#
#     def exp(self):
#         e = math.exp(self.number)
#         return Value(e, ((self, e),))
#
#     def log(self):
#         return Value(math.log(self.number), ((self, 1.0 / self.number),))
#
#     def __neg__(self):
#         return self * -1.0
#
#     def __sub__(self, other):
#         return self + (-wrap(other))
#
#     def __rsub__(self, other):
#         return wrap(other) - self
#
#     def __truediv__(self, other):
#         return self * wrap(other) ** -1
#
#     def __rtruediv__(self, other):
#         return wrap(other) / self
#
#     __radd__ = __add__
#     __rmul__ = __mul__
# ```
#
# ### Test everything
#
# For each formula we compare the engine with nudging, on random inputs. The largest difference should be tiny.

# %%
# CORE: one comparison on one set of random inputs.
def disagreement(f, numbers):
    values = [Value(n) for n in numbers]
    backpropagate(f(*values))
    nudged = nudge_gradients(lambda *n: f(*[Value(v) for v in n]).number, numbers)
    return max(abs(v.grad - g) for v, g in zip(values, nudged))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `values = [...]` | Wraps each number in a `Value`. |
# | `backpropagate(f(*values))` | The engine's gradients. |
# | `lambda *n: ...` | A function that takes any number of inputs, and returns a plain number. |
# | `max(abs(...))` | The largest difference between the two methods. |

# %%
# CORE: the formulas to test, one for each operation.
tests = {
    "add, subtract":   (lambda a, b: a + b - 3 * a, 2),
    "multiply, reuse": (lambda a, b: a * b * a + b, 2),
    "divide":          (lambda a, b: a / b + 1 / a, 2),
    "power":           (lambda a: a ** 3 - a ** -2, 1),
    "tanh":            (lambda a, b: (a * b - 1).tanh(), 2),
    "relu":            (lambda a, b: (a - 0.9 * b).relu() * a, 2),
    "exp and log":     (lambda a, b: (a * b).exp().log() + a.log(), 2),
    "all together":    (lambda a, b, c:
                        ((a * b).tanh() + (c - a).exp()) ** 2 / (b + c), 3),
}

# %% [markdown]
# This is a dictionary: a name, then a pair. The pair holds a formula and its number of inputs.

# %%
# CORE: 20 random tries for each formula.
rnd = random.Random(0)          # a random generator with seed 0
for name, (f, k) in tests.items():
    worst = 0.0
    for trial in range(20):
        numbers = [rnd.uniform(0.2, 2.0) for _ in range(k)]
        worst = max(worst, disagreement(f, numbers))
    print(f"{name:>16}: largest difference {worst:.1e}")

# %% [markdown]
# **Notice:** `e-11` at the end of a number moves the decimal point 11 places to the left. So every difference is tiny. What remains comes from the nudge, not from the engine.
#
# ### Try any inputs
#
# Three small findings. Predict each one before you run it.

# %%
# CORE: a helper that prints value and gradients.
def report(f, numbers):
    values = [Value(n) for n in numbers]
    out = f(*values)
    backpropagate(out)
    print("inputs", numbers, " output", round(out.number, 4),
          " gradients", [round(v.grad, 4) + 0.0 for v in values])

# %% [markdown]
# `report` runs a formula on your numbers, passes back, and prints one line.

# %%
# CORE: what happens to the gradient of a when b is 0?
squared = lambda a, b, c: (a * b + c) ** 2
report(squared, [1.5, -1.0, 2.0])
report(squared, [1.5, 0.0, 2.0])

# %% [markdown]
# **Notice:** at `b = 0` the gradient of `a` is 0. A change of `a` has no effect right now. Move `b` away from 0, and it matters again.

# %%
# CORE: a very flat tanh, and a value with two arrows.
report(lambda a, b, c: (a * b + c).tanh(), [2.0, 1.0, 2.0])
report(lambda a, b, c: (a + b) * (a + c), [1.5, -1.0, 2.0])

# %% [markdown]
# **Notice:** in the first line the output is 0.9993, so the curve is flat. All three gradients are close to 0. This is called **saturation**, the flat ends of week 7, and it returns in week 11.
#
# In the second line, `a` gets 3.5 from one arrow and 0.5 from the other. The engine adds them to 4.
#
# ## 9. Week 7 again, with no formulas by hand
#
# **Why now:** week 7 needed several slope formulas for one neuron. The engine needs none.
#
# The spam neuron of week 7 is called **logistic regression**. We use it on one email with 3 links, labeled spam. We start from the knobs `w = 0.4` and `b = -1`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_logistic()

# %%
# CORE: the forward pass, written like the formulas of week 7.
w, b = Value(0.4), Value(-1.0)
x, y = 3.0, 1.0
z = w * x + b
p = 1 / (1 + (-z).exp())
loss = -(y * p.log() + (1 - y) * (1 - p).log())
print("z =", z.number, "  p =", round(p.number, 4), "  loss =", round(loss.number, 4))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `w * x + b` | The weighted sum plus bias. |
# | `1 / (1 + (-z).exp())` | The sigmoid of week 7. |
# | `-(y * p.log() + ...)` | The cross-entropy loss. |
#
# In week 7 you found that the slope for `w` is $(p - y) \cdot x$. The engine knows nothing about sigmoids or cross-entropy, only their small steps.

# %%
# CORE: backpropagate, and compare with week 7's formula.
backpropagate(loss)
print("engine :", round(w.grad, 6), round(b.grad, 6))
print("formula:", round((p.number - y) * x, 6), round(p.number - y, 6))
print("Values in the graph:", len(inputs_first(loss)))

# %% [markdown]
# **Notice:** the engine and the formula agree.
#
# ## 10. Neurons, layers, networks
#
# **Why now:** an engine gives slopes. Slopes are what the training loop of week 7 was missing.
#
# A **neuron** (week 7) adds up its inputs times its weights, plus a bias. Here it then applies tanh. A **layer** is several neurons that read the same inputs.
#
# A **network** is layers in a row. The layers before the last one are called **hidden** layers. Here is ours.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_network()

# %% [markdown]
# Each neuron is a list: its weights, then its bias. A layer is a list of neurons. A network is a list of layers.
#
# `page_normal` gives random numbers, the same ones as on the lesson page. The **start** number chooses a different set.

# %%
# CORE: build a network with random knobs.
def make_layer(n_inputs, n_neurons, random_number):
    return [[Value(0.3 * random_number()) for _ in range(n_inputs + 1)]
            for _ in range(n_neurons)]

def make_network(sizes, start):
    random_number = page_normal(start * 101 + 7)
    return [make_layer(i, o, random_number) for i, o in zip(sizes, sizes[1:])]

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `range(n_inputs + 1)` | One weight for each input, and one bias. |
# | `0.3 * random_number()` | A small random start value. |
# | `zip(sizes, sizes[1:])` | Pairs of neighbors: for `[2, 4, 1]` it gives (2, 4) and (4, 1). |

# %%
# CORE: run one layer.
def run_layer(layer, inputs):
    outputs = []
    for *weights, bias in layer:
        z = bias
        for w, x in zip(weights, inputs):
            z = z + w * x
        outputs.append(z.tanh())
    return outputs

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `for *weights, bias in layer:` | Splits each neuron: the last item is the bias, the rest are weights. |
# | `z = z + w * x` | Builds the weighted sum, one step at a time. |
# | `outputs.append(z.tanh())` | The neuron's output. |

# %%
# CORE: run all layers, and list all knobs.
def run_network(network, inputs):
    for layer in network:
        inputs = run_layer(layer, inputs)
    return inputs

def parameters(network):
    return [p for layer in network for neuron in layer for p in neuron]

# %% [markdown]
# The outputs of one layer are the inputs of the next. `parameters` collects every knob in one long list.

# %%
# CORE: a network with 2 inputs, 4 hidden neurons and 1 output.
net = make_network([2, 4, 1], start=1)
print("knobs:", len(parameters(net)), "= 4 x (2 + 1) + 1 x (4 + 1)")
print("output for [1, -1]:", run_network(net, [Value(1.0), Value(-1.0)]))

# %% [markdown]
# ### The data
#
# The data are 24 points in four corners. The **target** of a point is the answer we want.
#
# Opposite corners share a target, +1 or -1. One neuron could not split this pattern in week 7.

# %%
# CORE: make the 24 points, the same ones as on the page.
random_number = page_normal(5)
points, targets = [], []
for cx, cy, t in [(1.2, 1.2, 1), (-1.2, -1.2, 1), (1.2, -1.2, -1), (-1.2, 1.2, -1)]:
    for i in range(6):
        points.append((cx + 0.32 * random_number(), cy + 0.32 * random_number()))
        targets.append(t)
print(len(points), "points. First:", [round(v, 2) for v in points[0]], targets[0])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_points(points, targets)

# %% [markdown]
# The loss is the **mean squared error** of week 7. It needs only steps that we have built. Week 9 returns to cross-entropy.

# %%
# CORE: the loss of a network on all 24 points.
def mean_squared_error(network):
    total = Value(0.0)
    for (x1, x2), t in zip(points, targets):
        output = run_network(network, [Value(x1), Value(x2)])[0]
        gap = output + Value(-t)
        total = total + gap * gap
    return total * (1 / len(targets))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `output = run_network(...)[0]` | The network has one output, so we take item 0. |
# | `gap = output + Value(-t)` | Output minus target. |
# | `total = total + gap * gap` | Adds the squared gap. |
# | `total * (1 / len(targets))` | Divides by 24. |

# %%
# CORE: one forward pass builds a big graph.
loss = mean_squared_error(net)
print("loss:", round(loss.number, 3))
print("Values in one graph:", len(inputs_first(loss)))

# %% [markdown]
# **Notice:** 24 points make a graph of 860 boxes. One `backpropagate` call handles all of them.
#
# Before we train, we check some of the 17 gradients against nudges.

# %%
# CORE: nudge one knob of the network.
def nudged_slope(network, p, h=1e-5):
    keep = p.number
    p.number = keep + h
    up = mean_squared_error(network).number
    p.number = keep - h
    down = mean_squared_error(network).number
    p.number = keep
    return (up - down) / (2 * h)

# %% [markdown]
# The function moves one knob up and down, then puts it back. `keep` remembers the old number.

# %%
# CORE: engine against nudge, for four knobs.
backpropagate(loss)
for i in [0, 5, 12, 16]:
    p = parameters(net)[i]
    print(f"knob {i:2d}: engine {p.grad:+.6f}   nudge {nudged_slope(net, p):+.6f}")

# %% [markdown]
# **Notice:** the two columns agree. Now the training loop. It is the loop of week 7, with the engine in place of the formulas.

# %%
# CORE: the training loop.
def train(sizes, start, rate=0.1, steps=300):
    network, curve = make_network(sizes, start), []
    for step in range(steps + 1):
        loss = mean_squared_error(network)       # forward: a new graph
        curve.append(loss.number)
        if step == steps: break
        backpropagate(loss)                      # backward: all gradients
        for p in parameters(network): p.number -= rate * p.grad
    return network, curve

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `steps + 1` and `break` | One last forward pass, to record the loss after the final step. |
# | `mean_squared_error(network)` | Builds a new graph from the current knobs. |
# | `backpropagate(loss)` | Clears the gradients, then fills them in. |
# | `p.number -= rate * p.grad` | The update of week 6. |
#
# To judge a network we count the points on the right side. A point is right when output and target have the same sign.

# %%
# CORE: the answer of a network, and how many points are right.
def answer(network, x1, x2):
    return run_network(network, [Value(x1), Value(x2)])[0].number

def correct(network):
    return sum(answer(network, *p) * t > 0 for p, t in zip(points, targets))

# %% [markdown]
# First, a network with **one** hidden neuron. Can it put all 24 points on the right side? Decide before you run.

# %%
# CORE: one hidden neuron, 300 steps.
small, small_curve = train([2, 1, 1], start=1)
print(f"loss {small_curve[0]:.2f} -> {small_curve[-1]:.2f}")
print(f"points on the right side: {correct(small)} of 24")

# %% [markdown]
# **Notice:** one hidden neuron stops at 18 of 24. More steps would not give it a second line.

# %%
# CORE: four hidden neurons, the same 300 steps.
started = time.time()
net, curve = train([2, 4, 1], start=1)
print(f"loss {curve[0]:.2f} -> {curve[-1]:.2f}, right: {correct(net)} of 24")
print(f"300 steps took {time.time() - started:.1f} s")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_results([("four hidden", curve), ("one hidden", small_curve)],
             [("one hidden neuron", lambda u, v: answer(small, u, v)),
              ("four hidden neurons", lambda u, v: answer(net, u, v))], points, targets)

# %% [markdown]
# **Notice:** one hidden neuron draws one line, and it gets 18 points right. With four hidden neurons the network draws two borders, with a teal band between them. Nobody worked out a single gradient by hand.
#
# The teal side is the network's answer +1, and the orange side is -1. The black line is where it changes its mind.
#
# ### What did the hidden neurons learn?
#
# Each hidden neuron draws one soft line in the plane, as in week 7. We draw the line where its output is 0.

# %%
# CORE: read the knobs of the four hidden neurons.
lines = [[p.number for p in neuron] for neuron in net[0]]
for i, (w1, w2, bias) in enumerate(lines):
    print(f"hidden {i + 1}: w1 {w1:+.2f}   w2 {w2:+.2f}   bias {bias:+.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_hidden(lambda u, v: answer(net, u, v), lines, points, targets)

# %% [markdown]
# **Notice:** the output neuron combines the four soft lines into one teal band.
#
# ### A start that gets stuck
#
# Two hidden neurons are enough for this pattern in principle. But training starts from random knobs, and some starts get stuck.

# %%
# CORE: two hidden neurons, two different starts.
two = {}
for start in [1, 2]:
    two[start], two_curve = train([2, 2, 1], start)
    n_right = correct(two[start])
    print(f"start {start}: loss {two_curve[-1]:.2f}, right: {n_right} of 24")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_results([], [("two hidden, start 1", lambda u, v: answer(two[1], u, v)),
                  ("two hidden, start 2", lambda u, v: answer(two[2], u, v))],
             points, targets)

# %% [markdown]
# **Notice:** the same network and the same loop give different results. Only the random start differs. Try other start numbers yourself.
#
# ## 11. One pass for all gradients, measured
#
# **Why now:** section 1 promised one pass for all gradients, at about the cost of one run. We can measure that.
#
# The next function times a job several times and keeps the fastest time.

# %%
# CORE: time a job.
def seconds(job, repeat=20):
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        job()
        best = min(best, time.perf_counter() - start)
    return best

# %% [markdown]
# `float("inf")` is a number larger than any other. So the first time measured always replaces it.

# %%
# CORE: one backward pass against one forward pass.
graph = mean_squared_error(net)
forward = seconds(lambda: mean_squared_error(net))
back = seconds(lambda: backpropagate(graph))
print(f"backward pass / forward pass: {back / forward:.1f}")
n = len(parameters(net))
print(f"{n} knobs: nudging needs {n + 1} runs, two-sided nudging {2 * n}")

# %% [markdown]
# **Notice:** the ratio differs from computer to computer, but it stays a small number. It does **not** grow with the number of knobs. For a model with a billion knobs, nudging would need about a billion runs.
#
# Our engine works on single numbers, so it is slow. Libraries use whole arrays as boxes, and you meet that in week 10.
#
# ## Recap
#
# | Step | What to remember |
# |---|---|
# | Graph | One box for each value, one arrow for each use. |
# | Forward pass | Fill in the values, and store each local slope. |
# | Backward pass | Start with 1 at the result. Pass back gradient times local slope. |
# | Value used twice | **Add** the gradients: `+=`, and start at 0. |
# | Order | A box passes back only after all its users. |
# | Training | Build the graph, pass back, update the knobs, repeat. |
#
# Check gradients with nudges. All three mistakes of section 7 run without any error message.
#
# **Next:** open the practice notebook. You will write the engine yourself, from an empty class.
