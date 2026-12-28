# %% [markdown]
# # Research week 48 · Frontiers and choosing a problem
#
# This week goes from **"this interests me"** to a sentence that can be wrong. You build small versions of three open problems. Then you follow one project to a plan and a verdict.
#
# **How to use it.** When the text says "Before you run it", write your answer down first.
#
# For each experiment, also ask what the *next* experiment would be. Those questions are material for your own proposal.
#
# **The route**
#
# | Stop | Sections | What you do |
# |---|---|---|
# | 1. What is still open | 1 to 3 | forgetting, memory, number of examples, long tasks |
# | 2. Choose and cut | 4 and 5 | cut a question down, check its size |
# | 3. Plan and decide | 6 and 7 | divide the hours, write one page, apply a rule |
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning**
#
# | Color | Meaning |
# |---|---|
# | Green | the old task A, what is kept, "fits" |
# | Violet | the new task B |
# | Amber | a target or a limit that you set |
# | Rose | lost, too big, wrong |
# | Blue | the model or a learner without help |

# %%
# CORE: load the libraries.
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
GREEN, VIOLET, AMBER = "#17694A", "#6B46C1", "#B7791F"
ROSE, BLUE, GRAY = "#B3261E", "#2747D4", "#8A92A6"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False,
                     "legend.fontsize": 10})


def draw_tasks(A, B):
    u = A[0].mean(0) - B[0].mean(0); u = u / u.norm()
    v = torch.zeros(len(u)); v[0] = 1; v = v - (v @ u) * u; v = v / v.norm()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    pairs = [(A, GREEN, "task A", -0.2), (B, VIOLET, "task B", 0.2)]
    for task, color, name, shift in pairs:
        x = task[0][:300]
        axes[0].scatter(x @ u, x @ v, s=9, color=color, alpha=0.6, label=name)
        counts = torch.bincount(task[1], minlength=4).numpy()
        axes[1].bar(np.arange(4) + shift, counts, width=0.4, color=color, label=name)
    axes[0].set_xlabel("along the line between the two centers")
    axes[0].set_ylabel("one other direction")
    axes[0].set_title("The inputs lie in different places"); axes[0].legend()
    axes[1].set_xticks(range(4)); axes[1].set_xlabel("class (the answer)")
    axes[1].set_ylabel("examples out of 2,000")
    axes[1].set_title("Both tasks use the same four classes"); axes[1].legend()
    axes[1].set_ylim(0, axes[1].get_ylim()[1] * 1.3)
    plt.tight_layout(); plt.show()


def draw_forgetting(log_A, log_naive, log_replay):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    titles = ["Only task B: A is lost", "B plus 400 examples of A: A mostly stays"]
    for ax, log, title in zip(axes, [log_naive, log_replay], titles):
        x = np.concatenate([log_A[:, 0], 500 + log[:, 0]])
        lines = [(1, GREEN, "accuracy on A"), (2, VIOLET, "accuracy on B")]
        for col, color, name in lines:
            ax.plot(x, np.concatenate([log_A[:, col], log[:, col]]), color=color,
                    lw=2, label=name)
        ax.axvline(500, color=GRAY, ls="--")
        ax.set_xlabel("training step (dashed line: switch to B)")
        ax.set_title(title); ax.set_ylim(0, 1)
    axes[0].set_ylabel("test accuracy"); axes[0].legend(loc="lower right")
    plt.tight_layout(); plt.show()


def draw_remedies(rep, pen, before):
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(rep[:, 1], rep[:, 0], "o-", color=GREEN,
            label="replay: more examples go up")
    ax.plot(pen[:, 1], pen[:, 0], "s-", color=ROSE, label="penalty: stronger goes left")
    ax.plot(*rep[0][::-1], "o", color=BLUE, ms=10, zorder=3, label="no remedy")
    ax.axhline(before, color=GRAY, ls=":", label="accuracy on A before B")
    ax.set_xlim(0.3, 0.82); ax.set_ylim(0.2, 0.8)
    ax.set_xlabel("accuracy on the new task B")
    ax.set_ylabel("accuracy on the old task A")
    ax.set_title("Replay keeps A and B. The penalty trades them.")
    ax.legend(loc="lower left"); plt.show()


def draw_facts(keys, answers):
    rows = list(range(6)) + list(range(200, 204))
    names = [("old" if r < 200 else "new") + f" fact → answer {answers[r].item()}"
             for r in rows]
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    image = ax.imshow(keys[rows], cmap="gray", aspect="auto")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(names)
    for r, label in zip(rows, ax.get_yticklabels()):
        label.set_color(GREEN if r < 200 else VIOLET)
    ax.set_xlabel("the 16 numbers of the key")
    ax.set_title("A fact is a key of 16 numbers and an answer")
    fig.colorbar(image, ax=ax, label="value"); plt.tight_layout(); plt.show()


def draw_memory(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, title, first in [(axes[0], "Trained on the new facts", 1),
                             (axes[1], "Table for the new facts", 3)]:
        for col, color, name, shift in [(first, GREEN, "old facts", -0.2),
                                        (first + 1, VIOLET, "new facts", 0.2)]:
            x = np.arange(len(rows)) + shift
            heights = [r[col] for r in rows]
            bars = ax.bar(x, heights, width=0.38, color=color, label=name)
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=10)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows])
        ax.set_xlabel("noise in the question"); ax.set_title(title)
        ax.set_ylim(0, 1.35)
    axes[0].set_ylabel("share answered right")
    axes[0].legend(loc="upper right", ncol=2)
    plt.tight_layout(); plt.show()


def draw_related(tasks):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharex=True, sharey=True)
    styles = [("o", "#222222"), ("s", "#9AA0AE"), ("^", BLUE)]
    for ax, (name, (x, y)) in zip(axes, tasks.items()):
        h = x[:300] @ U
        for c, (marker, color) in enumerate(styles):
            ax.scatter(h[y[:300] == c, 0], h[y[:300] == c, 1], s=16, marker=marker,
                       color=color, label=f"class {c}")
        ax.set_title(name); ax.set_xlabel("hidden quantity 1")
    axes[0].set_ylabel("hidden quantity 2"); axes[1].legend(loc="upper left",
                                                           bbox_to_anchor=(1, 1))
    fig.suptitle("Same hidden quantities, different questions", fontweight="bold")
    plt.tight_layout(); plt.show()


def draw_samples(ns, scratch, headstart, majority, target, need_s, need_h):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for acc, color, name in [(scratch, BLUE, "from nothing"),
                             (headstart, GREEN, "after six related tasks")]:
        ax.errorbar(ns, acc.mean(1), yerr=acc.std(1), fmt="o-", ms=4, capsize=3,
                    color=color, label=name)
    ax.axhline(majority, color=GRAY, ls=":", label="always the most common class")
    ax.axhline(target, color=AMBER, ls="--", label=f"target {target:.0%}")
    ax.annotate("", xy=(need_s, target), xytext=(need_h, target),
                arrowprops=dict(arrowstyle="<->", color=AMBER, lw=3))
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("labeled examples of the new task (log scale)")
    ax.set_ylim(0.28, 0.9)
    ax.set_ylabel("test accuracy"); ax.legend(loc="lower right")
    ax.set_title("Read sideways: at the same accuracy, count the examples")
    plt.show()


def draw_chain(p, n):
    steps = np.arange(n + 1)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(steps, p ** steps, color=BLUE)
    for s, side in [(10, "left"), (20, "left"), (50, "right")]:
        ax.text(s, p ** s + 0.1, f"after {s}: {p ** s:.0%}", ha=side)
    ax.set_ylim(0, 1.15); ax.set_xlabel("steps done")
    ax.set_ylabel("share of runs with no error")
    ax.set_title(f"Each step is {p:.0%} right. Long chains still fail."); plt.show()


def draw_checks(steps, curves):
    styles = {(0.99, 0): (BLUE, "--"), (0.95, 0): (BLUE, "-"),
              (0.95, 0.8): (GREEN, "-"), (0.95, 0.5): (GREEN, "--")}
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (p, catch), rates in curves.items():
        color, ls = styles[(p, catch)]
        ax.plot(steps, rates, "o", ls=ls, ms=4, color=color,
                label=f"step {p:.0%} right, errors noticed {catch:.0%}")
    ax.set_xlabel("number of steps in the task")
    ax.set_ylabel("share of tasks completed")
    ax.set_ylim(0, 1.05); ax.legend(loc="upper right")
    ax.set_title("Noticing errors can matter as much as avoiding them"); plt.show()


def draw_runs(plans, limit):
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    names, runs = list(plans), list(plans.values())
    colors = [GREEN if r <= limit else ROSE for r in runs]
    bars = ax.barh(names, runs, color=colors)
    ax.bar_label(bars, padding=6)
    ax.axvline(limit, color=AMBER, ls="--", label=f"limit: {limit} runs")
    ax.invert_yaxis(); ax.set_xlim(0, max(runs) * 1.15); ax.set_xlabel("number of runs")
    ax.set_title("Each wide choice multiplies the number of runs")
    ax.legend(loc="lower right"); plt.show()


def draw_loads(loads):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (work, machine) in enumerate(loads.values()):
        for value, shift, hatch, name in [(work, -0.2, "", "your work"),
                                          (machine, 0.2, "///", "the machine")]:
            color = ROSE if value > 1 else GREEN
            ax.bar(i + shift, value, width=0.38, color=color, hatch=hatch,
                   edgecolor="white", label=name if i == 0 else None)
            top = max(value, 1) if value > 0.8 else value      # clear of the limit line
            ax.text(i + shift, top + 0.05, f"{value:.2f}", ha="center")
    ax.axhline(1, color=AMBER, ls="--", label="limit: load 1")
    ax.set_xticks(range(len(loads))); ax.set_xticklabels(list(loads))
    ax.set_ylim(0, 3.3); ax.set_ylabel("load (1 = all you have)")
    ax.set_title("The larger load decides the size"); ax.legend(loc="upper left")
    plt.show()


def draw_plan(shares, title):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    at = 0
    colors = [BLUE, "#55607A", GRAY, "#3B3F4A", "#C9CDD8"]
    for i, ((name, share), color) in enumerate(zip(shares.items(), colors)):
        color = ROSE if at + share > 100.001 else color
        ax.barh(i, 0.04 * share, left=0.04 * at, color=color)
        ink = "black" if name in ("slack", "controls and seeds") else "white"
        ax.text(0.04 * (at + share) - 0.04, i, f"{share}%", ha="right", va="center", color=ink)
        at += share
    for week, text in [(1, "flag 1: does the\nbaseline work?"),
                       (2.5, "flag 2: is the effect\nlarger than the noise?")]:
        ax.axvline(week, color=AMBER, ls="--")
        ax.text(week + 0.05, -1.35, text, color=AMBER, fontsize=10, va="center")
    ax.axvline(4, color="black", lw=1)
    ax.set_yticks(range(len(shares))); ax.set_yticklabels(list(shares))
    ax.set_ylim(len(shares) - 0.4, -1.9); ax.set_xlim(0, max(4, 0.04 * at) + 0.5)
    ax.set_xlabel("weeks (black line: the end of week 4)"); ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_verdict(before, naive, few, more):
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.plot([naive, before], [0, 0], color=ROSE, lw=6, solid_capstyle="butt")
    ax.plot([naive, more], [0, 0], color=GREEN, lw=6, solid_capstyle="butt")
    half = naive + 0.5 * (before - naive)
    ax.plot([half, half], [-0.25, 0.25], color=AMBER, lw=2.5)
    ax.text(half, -0.45, "limit: half of\nthe loss", color=AMBER, ha="center", va="top")
    points = [(naive, f"no replay\n{naive:.3f}", BLUE, 0.4),
              (few, f"20 examples\n{few:.3f}", GREEN, -0.45),
              (more, f"100 examples\n{more:.3f}", GREEN, 0.4),
              (before, f"before B\n{before:.3f}", "black", 0.4)]
    for x, text, color, y in points:
        ax.plot(x, 0, "o", ms=11, color=color, zorder=3)
        ax.text(x, y, text, ha="center", color=color, va="bottom" if y > 0 else "top")
    ax.set_xlim(0.27, 0.82); ax.set_ylim(-1.3, 1.2); ax.set_yticks([])
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.set_xlabel("accuracy on A (green: came back with 100 examples, "
                  "rose: still lost)")
    ax.set_title("How much of the loss came back?")
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Learn B, lose A
#
# People learn every day. A language model stops learning when its training ends. Why not go on training it?
#
# Here are two small tasks, A and B. Each takes 20 numbers and asks for one of four classes, by its own hidden rule.

# %%
# CORE: how one task makes its examples.
D = 20

def make_task(k, n, seed):
    rule = torch.Generator().manual_seed(77 + k)
    data = torch.Generator().manual_seed(1000 * k + seed)
    W = torch.randn(D, 30, generator=rule)
    V = torch.randn(30, 4, generator=rule)
    center = 0.7 * torch.randn(D, generator=rule)
    z = torch.randn(n, D, generator=data)
    return z + center, (torch.tanh(z @ W / 3) @ V).argmax(1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `rule`, `data` | two random generators with fixed seeds: one for the rule, one for examples |
# | `W`, `V` | the numbers of the hidden rule of task `k` |
# | `center` | the place where the inputs of this task are centered |
# | `return` | the inputs, and the class that scores highest under the hidden rule |

# %%
# CORE: 2,000 training and 2,000 test examples for each task.
A, B = make_task(0, 2000, 0), make_task(1, 2000, 0)
A_test, B_test = make_task(0, 2000, 1), make_task(1, 2000, 1)
print("inputs of A:", tuple(A[0].shape), "  first five answers:", A[1][:5].tolist())

# %%
# PICTURE: the two tasks. Only draws.
draw_tasks(A, B)

# %% [markdown]
# The two clouds of inputs sit in different places. So one network could hold both rules at once.

# %%
# CORE: a new network, and its score on a task.
def new_net(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(D, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(),
                         nn.Linear(96, 4))

def accuracy(net, task):
    return (net(task[0]).argmax(1) == task[1]).float().mean().item()

# %% [markdown]
# `accuracy` is the share of examples where the highest score is the right class. Next comes the training function. It has two optional remedies, `replay` and `anchor`.

# %%
# CORE: train a network, with or without a remedy.
def train(net, data, steps=500, replay=None, anchor=None, strength=0.0, log_every=50):
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    log = []
    for step in range(steps + 1):
        if step % log_every == 0:
            log.append((step, accuracy(net, A_test), accuracy(net, B_test)))
        i = torch.randint(0, len(data[0]), (128,), generator=g)
        loss = F.cross_entropy(net(data[0][i]), data[1][i])
        if replay is not None:
            j = torch.randint(0, len(replay[0]), (64,), generator=g)
            loss = loss + F.cross_entropy(net(replay[0][j]), replay[1][j])
        if anchor is not None:
            pull = sum(((p - q) ** 2).sum() for p, q in zip(net.parameters(), anchor))
            loss = loss + strength * pull
        opt.zero_grad(); loss.backward(); opt.step()
    return np.array(log)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `i = ...`, `loss = ...` | takes 128 random examples and measures how wrong the network is |
# | `if replay ...` | mixes 64 stored old examples into the same step |
# | `if anchor ...` | adds a penalty for moving away from the old weights |
# | `log.append` | every 50 steps, notes the step and both test accuracies |

# %%
# CORE: train on task A only.
after_A = new_net()
log_A = train(after_A, A)
print("after task A:  A %.3f   B %.3f   (guessing gives about 0.25)"
      % (accuracy(after_A, A_test), accuracy(after_A, B_test)))

# %% [markdown]
# The network learned A and knows nothing about B. Now you train it on B only.
#
# **Before you run it:** does anything in this new training say "keep A"? Where will the accuracy on A end? Also guess where it ends if 400 old examples of A are mixed in.

# %%
# CORE: two copies learn B, without and with replay.
naive, with_replay = copy.deepcopy(after_A), copy.deepcopy(after_A)
log_naive = train(naive, B)
log_replay = train(with_replay, B, replay=(A[0][:400], A[1][:400]))
print("naive:   A %.3f -> %.3f   B %.3f"
      % (log_A[-1, 1], log_naive[-1, 1], log_naive[-1, 2]))
print("replay:  A %.3f -> %.3f   B %.3f"
      % (log_A[-1, 1], log_replay[-1, 1], log_replay[-1, 2]))

# %% [markdown]
# The line `log_naive = train(naive, B)` is training without any remedy. It is often called **naive** training. `replay=` hands over the first 400 examples of A.

# %%
# PICTURE: accuracy on both tasks during training. Only draws.
draw_forgetting(log_A, log_naive, log_replay)

# %% [markdown]
# Nothing in the training on B says "keep A". So A fell from 0.760 to 0.327. With 400 old examples it ended at 0.672, and B was still learned.
#
# This fall is called **catastrophic forgetting**. Most of it happens in the first steps on B.
#
# The value 0.760 is the last logged one. After one more step the network itself scores 0.762, which later cells use.
#
# How many stored examples are enough?

# %%
# CORE: the same training with 0 to 2,000 stored examples.
sizes = [0, 20, 50, 100, 400, 2000]
rep = []
for n in sizes:
    net = copy.deepcopy(after_A)
    memory = (A[0][:n], A[1][:n]) if n else None
    rep.append(train(net, B, replay=memory, log_every=500)[-1, 1:])
rep = np.array(rep)
for n, (a, b) in zip(sizes, rep):
    print("replay  %4d examples   A %.3f   B %.3f" % (n, a, b))

# %% [markdown]
# More stored examples keep more of A. B hardly changes.
#
# A second idea needs no old data. It adds a penalty when a weight moves away from its value after task A.
#
# **Before you run it:** can a penalty keep A without losing B?

# %%
# CORE: the same training with a weight penalty instead of stored examples.
strengths = [0.0, 0.003, 0.03, 0.1, 0.3, 1.0]
anchor = [q.detach().clone() for q in after_A.parameters()]
pen = []
for s in strengths:
    net = copy.deepcopy(after_A)
    pen.append(train(net, B, anchor=anchor, strength=s, log_every=500)[-1, 1:])
pen = np.array(pen)
for s, (a, b) in zip(strengths, pen):
    print("penalty %5.3f   A %.3f   B %.3f" % (s, a, b))

# %%
# PICTURE: what each remedy keeps and costs. Only draws.
draw_remedies(rep, pen, accuracy(after_A, A_test))

# %% [markdown]
# No, not here. To keep A, the penalty holds the weights in place, and then the network cannot learn B.
#
# | Remedy | Old task A | New task B |
# |---|---|---|
# | nothing | 0.327 | 0.767 |
# | 100 stored examples | 0.598 | 0.759 |
# | 400 stored examples | 0.672 | 0.765 |
# | strong penalty (0.3) | 0.534 | 0.557 |
#
# **Why is it still open?** Old data may be private, lost or too large to replay.
#
# Smarter penalties protect important weights more than others. Which remedy to use when is a good four-week question.
#
# **Keep this:** training on B gives no reason to keep A. A few old examples give one.
#
# ### Memory outside the weights
#
# Another answer is to leave the weights alone. Here a network learns 200 facts. Then 20 new facts arrive.

# %%
# CORE: 220 facts. Each is a key of 16 numbers with one of 20 answers.
g = torch.Generator().manual_seed(0)
keys = torch.randn(220, 16, generator=g)
answers = torch.randint(0, 20, (220,), generator=g)
old, new = slice(0, 200), slice(200, 220)

# %%
# PICTURE: a few of the facts. Only draws.
draw_facts(keys, answers)

# %% [markdown]
# We compare two ways to take in the 20 new facts. One way trains the network on them. The other way writes them into a table that is searched by the nearest key.

# %%
# CORE: learn the 200 old facts, then train a copy on the 20 new ones.
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 20))

def study(net, idx, steps):
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = F.cross_entropy(net(keys[idx]), answers[idx])
        opt.zero_grad(); loss.backward(); opt.step()

# %%
# CORE: the two students.
study(net, old, 400)
tuned = copy.deepcopy(net)
study(tuned, new, 100)

def with_table(query, threshold=2.5):
    dist, idx = torch.cdist(query, keys[new]).min(1)
    return torch.where(dist < threshold, answers[new][idx], net(query).argmax(1))

# %% [markdown]
# `tuned` is the network trained on the new facts. `with_table` first looks for a stored key that is close. If none is closer than 2.5, the untouched network answers.
#
# A real question is never worded exactly like the stored key. We imitate this by adding noise to the key.
#
# **Before you run it:** with much noise, which way finds more of the new facts?

# %%
# CORE: ask with exact keys and with noisy keys.
def score(answer_fn, idx, noise=0.0):
    g = torch.Generator().manual_seed(1)
    q = keys[idx] + noise * torch.randn(keys[idx].shape, generator=g)
    return (answer_fn(q) == answers[idx]).float().mean().item()

def trained(q):
    return tuned(q).argmax(1)

# %% [markdown]
# `score` gives the share of right answers. `noise` adds random numbers to each key before asking. `trained` answers with the trained network only.

# %%
# CORE: the scores at three noise levels.
rows = []
for noise in (0.0, 0.4, 0.8):
    rows.append((noise, score(trained, old, noise), score(trained, new, noise),
                 score(with_table, old, noise), score(with_table, new, noise)))
    r = rows[-1]
    print("noise %.1f   trained: old %.2f new %.2f    table: old %.2f new %.2f" % r)

# %%
# PICTURE: the same scores as bars. Only draws.
draw_memory(rows)

# %% [markdown]
# With exact questions the table is perfect: 1.00 on old facts, against 0.58 after training. With noise 0.8 it finds only 0.10 of the new facts. The trained network finds 0.55, so it wins there.
#
# So each way has its weak point. A table forgets nothing and can be corrected, but looking up is not learning.
#
# ## 2. How many examples does it need?
#
# A model that forgets is one problem. A model also needs many more examples than a person to learn something.
#
# Here the inputs are 50 numbers. Only three hidden mixtures of them matter. Each task asks a different question about these three quantities.

# %%
# CORE: the hidden structure that all related tasks share.
g = torch.Generator().manual_seed(0)
U = torch.linalg.qr(torch.randn(50, 3, generator=g))[0]
W, b = 1.5 * torch.randn(3, 30, generator=g), torch.randn(30, generator=g)

def related_task(k, n, seed):
    V = torch.randn(30, 3, generator=torch.Generator().manual_seed(100 + k))
    x = torch.randn(n, 50, generator=torch.Generator().manual_seed(1000 * k + seed))
    return x, (torch.tanh(x @ U @ W + b) @ V).argmax(1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `U` | picks the 3 directions, out of 50, that matter |
# | `W`, `b` | turn the 3 quantities into 30 features |
# | `V` | the question of task `k`: how the features give one of three classes |
# | `return` | the inputs `x` and the right classes |

# %%
# PICTURE: the task we care about, and one related task. Only draws.
draw_related({"task 0: the one we care about": related_task(0, 3000, 9),
              "task 1: a related one": related_task(1, 4000, 0)})

# %% [markdown]
# One learner starts from nothing. The other first practices on six related tasks. Its **body** is the shared part, and each task gets its own **head**.

# %%
# CORE: a body, six heads and their practice data.
def new_body():
    return nn.Sequential(nn.Linear(50, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())

torch.manual_seed(0)
body, heads = new_body(), nn.ModuleList([nn.Linear(64, 3) for _ in range(6)])
practice_sets = [related_task(k, 4000, 0) for k in range(1, 7)]
params = list(body.parameters()) + list(heads.parameters())

# %% [markdown]
# `params` is every weight that the practice may change. These are the body and all six heads.

# %%
# CORE: practice on the six tasks together.
opt = torch.optim.Adam(params, lr=2e-3, weight_decay=1e-4)
for _ in range(500):
    loss = 0
    for (X, Y), head in zip(practice_sets, heads):
        i = torch.randint(0, 4000, (128,))
        loss = loss + F.cross_entropy(head(body(X[i])), Y[i])
    opt.zero_grad(); loss.backward(); opt.step()
print("practice labels used:", sum(len(Y) for X, Y in practice_sets))

# %% [markdown]
# The head start cost 24,000 labels. Remember this number. Next we give each learner a few examples of task 0.

# %%
# CORE: learn task 0 from n examples, then test.
X_new, Y_new = related_task(0, 3000, 9)

def few_examples(n, seed, head_start):
    torch.manual_seed(seed)
    start = copy.deepcopy(body) if head_start else new_body()
    net = nn.Sequential(start, nn.Linear(64, 3))
    X, Y = related_task(0, n, seed)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-3)
    for _ in range(120):
        loss = F.cross_entropy(net(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    return (net(X_new).argmax(1) == Y_new).float().mean().item()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `start = ...` | a copy of the practiced body, or a fresh one |
# | `X, Y = ...` | `n` labeled examples of task 0 |
# | `for _ in range(120)` | 120 training steps on only those examples |
# | `return` | accuracy on 3,000 test examples |

# %% [markdown]
# Suppose learner X reaches 80% with 50 examples and learner Y with 400. Then Y needs 8 times as many.
#
# **Before you run it:** how many examples does each of our learners need for 75%? Guess both numbers.

# %%
# CORE: both learners, 8 sizes, 4 seeds each.
ns = np.array([10, 20, 40, 80, 160, 320, 640, 1280])
scratch = np.array([[few_examples(int(n), s, False) for s in range(4)] for n in ns])
headstart = np.array([[few_examples(int(n), s, True) for s in range(4)] for n in ns])
print("examples   from nothing   with a head start")
for n, a, b_ in zip(ns, scratch.mean(1), headstart.mean(1)):
    print("%8d   %12.2f   %17.2f" % (n, a, b_))

# %% [markdown]
# Each row is the mean of 4 seeds. To compare fairly, pick one accuracy and ask how many examples each learner needs.

# %%
# CORE: how many examples reach the target accuracy?
def examples_needed(target, means):
    above = np.flatnonzero(means >= target)
    if len(above) == 0 or above[0] == 0:
        return None
    i = above[0]
    t = (target - means[i - 1]) / (means[i] - means[i - 1])
    lo, hi = np.log(ns[i - 1]), np.log(ns[i])
    return float(np.exp(lo + t * (hi - lo)))

# %% [markdown]
# The function finds the first size that reaches the target. Then it estimates the point between that size and the one before it, on the log scale.

# %%
# CORE: the gap, measured sideways.
target = 0.75
need_s = examples_needed(target, scratch.mean(1))
need_h = examples_needed(target, headstart.mean(1))
print("for %.0f%% accuracy:  from nothing %.0f,  with a head start %.0f"
      % (100 * target, need_s, need_h))
print("the learner from nothing needs %.1f times as many" % (need_s / need_h))

# %%
# PICTURE: the two learning curves. Only draws.
majority = Y_new.bincount().max().item() / len(Y_new)
draw_samples(ns, scratch, headstart, majority, target, need_s, need_h)

# %% [markdown]
# For 75% accuracy, the head start needs 73 examples and the other learner 369. That is 5.0 times as many. The amber arrow is this sideways gap.
#
# An honest claim names the target accuracy and also the 24,000 labels of the practice. A claim without them is misleading.
#
# **Keep this:** compare learners at the same accuracy, and count the examples. Count what the head start has seen, too.
#
# ## 3. Five more open problems
#
# ### Long tasks
#
# An agent solves a task in many steps. Suppose each step is right with probability 0.95, and one error ruins the task.
#
# **Before you run it:** two steps work in 90% of the runs. Do 50 steps work in more than half, or less?

# %%
# CORE: the chance that n steps in a row are all right.
for n in (2, 10, 20, 50):
    print("%2d steps: 0.95 ** %-2d = %.4f" % (n, n, 0.95 ** n))

# %%
# PICTURE: the share of runs still without an error. Only draws.
draw_chain(0.95, 50)

# %% [markdown]
# Much less than half: only 8% of the runs survive 50 steps.
#
# What helps? A checker may notice a bad step. Then the agent can try that step again, up to three times.

# %%
# CORE: simulate many tasks with a checker.
rng = np.random.default_rng(0)

def success_rate(p, n_steps, catch=0.0, retries=3, trials=4000):
    alive = np.ones(trials, bool)
    for _ in range(n_steps):
        ok = rng.random(trials) < p
        open_case = ~ok
        for _ in range(retries):
            noticed = open_case & (rng.random(trials) < catch)
            again = noticed & (rng.random(trials) < p)
            ok |= again
            open_case = noticed & ~again
        alive &= ok
    return alive.mean()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `alive` | which of the 4,000 tasks have no unfixed error so far |
# | `ok = ...` | which tasks get this step right on the first try |
# | `noticed` | wrong steps that the checker sees, with probability `catch` |
# | `again` | noticed steps that are right on the next try |
# | `open_case = ...` | noticed and still wrong, so it may be tried again |
# | `alive &= ok` | a task stays alive only if this step ended right |

# %%
# CORE: check the simulation against the formula.
sim = success_rate(0.98, 50)
print("simulated %.3f,   formula 0.98 ** 50 = %.3f" % (sim, 0.98 ** 50))

# %% [markdown]
# Both numbers are close. So we can trust the simulation and use it for the checker.
#
# **Before you run it:** which finishes more tasks of 50 steps? Agent A has 99% per step and no checker. Agent B has 95% per step and notices 80% of its errors.

# %%
# CORE: four agents, tasks of 1 to 100 steps.
steps = [1, 5, 10, 20, 50, 100]
agents = [(0.99, 0), (0.95, 0), (0.95, 0.8), (0.95, 0.5)]
curves = {(p, c): [success_rate(p, n, c) for n in steps] for p, c in agents}
for (p, c), rates in curves.items():
    print("step %.2f, noticed %.1f:  at 50 steps %.2f" % (p, c, rates[steps.index(50)]))

# %%
# PICTURE: the four agents. Only draws.
draw_checks(steps, curves)

# %% [markdown]
# They are almost the same. A formula shows why: with a checker, the chance that one step ends right goes up.

# %%
# CORE: the right-step chance with a checker and up to three retries.
def effective(p, catch, retries=3):
    again = (1 - p) * catch
    return p + p * sum(again ** k for k in range(1, retries + 1))

print("effective step accuracy of B: %.4f" % effective(0.95, 0.8))
print("50 steps:   A %.3f   B %.3f" % (0.99 ** 50, effective(0.95, 0.8) ** 50))

# %% [markdown]
# `again` is the chance that a try is wrong and noticed. Each term of the sum is one more retry that ends right. B works like an agent with 98.96% per step, so it finishes 59% of the tasks, against 61% for A.
#
# The practice notebook uses a simpler rule with only one retry.
#
# How many errors must an agent notice, at 95% per step, to finish half of the 50-step tasks?

# %%
# CORE: try two values.
for c in (0.70, 0.75):
    print("errors noticed %.0f%%:  50 steps work in %.0f%% of runs"
          % (100 * c, 100 * effective(0.95, c) ** 50))

# %% [markdown]
# It must notice about 75%. The simulation and the formula assume that errors are independent. Real errors are not: one unnoticed error often causes others.
#
# **Keep this:** for long tasks, noticing an error is worth as much as avoiding it.
#
# ### Four more
#
# - **Evaluation that keeps up.** Models change fast. A test can get too easy, or its questions can leak into training data.
# - **Interpretability at scale.** You can read the inside of a tiny model. A large model has far more parts than a person can check.
# - **Efficiency.** Training and running models costs much energy. It is hard to cut the cost and keep the quality.
# - **Knowing what it does not know.** A model can sound sure and be wrong. This is hardest to measure on new kinds of questions.
#
# **Reading about the frontier.** For each claimed result, ask four questions.
#
# Compared with which baseline, and on which data? With how many seeds, and does it hold for somebody else?
#
# ## 4. From a topic to a question
#
# A list of open problems is not a project. Four questions help you compare ideas.
#
# | Question | What to ask | Warning sign |
# |---|---|---|
# | Importance | If I knew the answer, who would act differently? | "It would be interesting" |
# | Tractability | Can I run the first experiment this week? | Step one is a large model or dataset |
# | Neglectedness | What can I do that others are not doing? | Large groups published on it last month |
# | Personal fit | Do I have the skill, patience and curiosity? | It only sounds impressive |
#
# No idea gets full marks. For a first project, tractability counts most.
#
# **Before you run it:** "Is replay good?" What result would prove you wrong?
#
# No result can, so the question must change. We cut it down, one piece at a time.
#
# | Cut | The sentence now names |
# |---|---|
# | start | "How do language models forget?" |
# | one model | a model with 2 million parameters |
# | one pair of data sets | first stories, then recipes |
# | one change | replay 1% of the stories |
# | one number | the share of the lost accuracy on stories that comes back |
#
# Now ask: can the sentence be wrong? "Replay helps" hardly can, because any small gain counts. "Replaying 1% of the stories recovers at least half of what was lost" can fail.
#
# Cutting also makes the work smaller. Each wide choice multiplies the number of runs.

# %%
# CORE: count the runs of a design, with 3 seeds each.
def runs(models, pairs, changes, seeds=3):
    return models * pairs * changes * seeds

plans = {"all wide": runs(4, 3, 6), "only models wide": runs(4, 1, 2),
         "only data pairs wide": runs(1, 3, 2), "only changes wide": runs(1, 1, 6),
         "all narrow": runs(1, 1, 2)}
for name, n in plans.items(): print("%-21s %3d runs" % (name, n))

# %% [markdown]
# "All narrow" is one model, one pair of data sets, and two changes: with and without replay.

# %%
# PICTURE: the designs against a limit of 20 runs. Only draws.
draw_runs(plans, limit=20)

# %% [markdown]
# With a limit of 20 runs, one of "data pairs" or "changes" may stay wide, but not both. Four models are already too many.
#
# **Keep this:** one model, one pair of data sets, one change, one number. And one result that would prove you wrong.
#
# ## 5. Is it small enough?
#
# The question is small now. Is it small enough for four weeks? The hard part of a first project is its size, so count before you start.
#
# There are two loads. Your **work** is the planned weeks times 1.5, divided by the 4 weeks you have. The **machine** load is the computing hours divided by the hours available.

# %%
# CORE: a rough size check for a plan.
def scope(configs, seeds, hours_per_run, runs_twice=1.5, machine_hours=200,
          work_weeks=2.5, weeks_available=4, overrun=1.5):
    compute = configs * seeds * hours_per_run * runs_twice
    work, machine = work_weeks * overrun / weeks_available, compute / machine_hours
    print("runs: %d configurations x %d seeds = %d" % (configs, seeds, configs * seeds))
    print("compute: %.0f machine hours of %.0f available  -> load %.2f"
          % (compute, machine_hours, machine))
    print("work: %.1f weeks x %.1f overrun of %d available -> load %.2f"
          % (work_weeks, overrun, weeks_available, work))
    load = max(machine, work)
    print("verdict:", "too big, cut something" if load > 1 else
          "about right" if load > 0.4 else "small: ask a sharper or second question")
    return work, machine

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `compute = ...` | runs times hours, times 1.5 for runs you repeat after bugs |
# | `work, machine` | the two loads; 1 means everything you have |
# | `load = max(...)` | the larger load decides |
# | `verdict` | more than 1 is too big, 0.4 or less is small |
#
# The numbers 1.5 and 200 are placeholders. This is a rule of thumb, so put in your own numbers.
#
# **Before you run it:** 12 configurations, 5 seeds, 4 hours each. Does it fit?

# %%
# CORE: a first plan.
first = scope(configs=12, seeds=5, hours_per_run=4)

# %% [markdown]
# No. It needs 360 machine hours, and you have 200. So we cut the design.

# %%
# CORE: the cut plan.
cut = scope(configs=6, seeds=3, hours_per_run=2)

# %% [markdown]
# Now it needs 54 hours. The work load of 0.94 is the larger one, and it fits.
#
# **Before you run it:** the same 6 configurations, now with 5 seeds and 12 hours each. How many hours?

# %%
# CORE: the same number of configurations, longer runs.
long_runs = scope(configs=6, seeds=5, hours_per_run=12)

# %%
# PICTURE: the two loads of the three plans. Only draws.
draw_loads({"12 configs, 4 h": first, "6 configs, 2 h": cut,
            "6 configs, 12 h": long_runs})

# %% [markdown]
# It needs 540 hours. One multiplication shows that the plan is too big.
#
# Size is not worth. A simple score is the chance of success, plus the rest times what you learn from a failure.
#
# **Before you run it:** the chance of success is only 30%, but a failure still teaches 90%. Is the project worth doing?

# %%
# CORE: worth = chance + (1 - chance) * what a failure teaches.
def worth(chance, learn):
    return chance + (1 - chance) * learn

print("likely to work, little to learn from failure: %.2f" % worth(0.6, 0.4))
print("unlikely to work, much to learn from failure: %.2f" % worth(0.3, 0.9))

# %% [markdown]
# Yes. It scores 0.93, more than the safer project with 0.76. A risky project is fine when a "no" also tells people something.
#
# **Keep this:** multiply before you start. Most plans that are too big show it in one line.
#
# ## 6. Four weeks, and when to stop
#
# It fits. Plans often fail in one way: the main experiment grows, and the controls and writing get squeezed. So fix the shares in advance.
#
# **Before you run it:** you have 9 hours a week for four weeks. The main experiment gets 30% and the slack 10%. How many hours is each?

# %%
# CORE: 36 hours divided into shares, in percent.
total = 9 * 4
shares = {"setup and baseline": 20, "main experiment": 30, "controls and seeds": 20,
          "writing and figures": 20, "slack": 10}
for name, s in shares.items():
    print("%-20s %3d%%   %4.1f hours" % (name, s, total * s / 100))

# %%
# PICTURE: the four weeks with two decision flags. Only draws.
draw_plan(shares, "A plan with room for controls, writing and surprises")

# %% [markdown]
# The main experiment gets 10.8 hours, about 11. The slack is 3.6 hours.
#
# The flags are **stop rules**: decisions that you make early, while you are calm. "If the baseline does not reproduce by the end of week 1, I use the smaller data set." "If the effect is smaller than the noise in the middle of week 3, I write up a negative result."
#
# **Before you run it:** the main experiment grows to 60%. What gets squeezed?

# %%
# CORE: the main experiment doubles. The other three jobs stay. No slack is left.
grown = dict(shares, **{"main experiment": 60})
del grown["slack"]
print("the four jobs now add up to", sum(grown.values()), "percent")

# %%
# PICTURE: the grown plan. Rose is past the end of week 4. Only draws.
draw_plan(grown, "The writing no longer fits in four weeks")

# %% [markdown]
# The slack is gone, and the four jobs still add up to 120%. So the controls and the writing get squeezed. Without controls you do not know if the effect is real.
#
# A main experiment of 40% can still work: for example 20, 40, 15, 15 and 10.
#
# **Keep this:** decide today what will make you stop. In week 3 you will want to try one more thing.
#
# ## 7. One page, and a verdict
#
# Write the plan on one page before you see a result. Copy this template. If a line is hard to fill, work on that line this week.
#
# | Part | Prompt | Yours |
# |---|---|---|
# | Question | One sentence with a question mark. Could the answer be no? | |
# | Why now, why it matters | What is done, what is missing, and who cares? | |
# | Method | The smallest experiment that could show you wrong | |
# | Baseline | The simple thing you must beat, tuned as carefully as yours | |
# | Evaluation | Metric, test set, number of seeds, decision rule | |
# | Risks | The two likeliest ways to fail, your response, stop rules | |
# | Timeline | One deliverable per week, writing included | |
# | Compute | configurations x seeds x hours x 1.5 | |
#
# Here is the template, filled in for the forgetting study.
#
# | Part | The forgetting study |
# |---|---|
# | Question | Does a small replay buffer remove most of the forgetting in a small network? |
# | Why now, why it matters | Forgetting blocks learning after training; replay needs a store of old data |
# | Method | Two synthetic tasks, one network; 20, 100 and 400 stored examples (1%, 5%, 20%) |
# | Baseline | Naive training. The penalty is the second method to beat. Joint training is the best case |
# | Evaluation | Accuracy on both tasks, 5 seeds. A 5% buffer recovers at least half of the loss and costs at most 0.02 |
# | Risks | A loses less than 10 points after two days: change the tasks once, then the question |
# | Timeline | Week 1 baseline, week 2 buffers, week 3 controls, week 4 report |
# | Compute | 6 configurations x 5 seeds = 30 runs: naive, 3 buffers, penalty, joint. Time one run first |
#
# Now apply the rule. It needs three words.
#
# - **lost:** what naive training lost on A.
# - **recovery:** the share of that loss that replay brought back.
# - **cost:** how much accuracy on B replay gave up.
#
# The rule says "no test" if A lost less than 0.05. Then there is nothing to recover.
#
# In this notebook you saw the numbers before the rule. In your own project, write the rule first. These results also come from one seed each, so they show the rule, not a finished study.

# %%
# CORE: the decision rule.
def decide(before, naive_old, replay_old, naive_new, replay_new):
    lost = before - naive_old
    recovery = (replay_old - naive_old) / lost
    cost = naive_new - replay_new
    if lost < 0.05: verdict = "no test"
    elif recovery >= 0.5 and cost <= 0.02: verdict = "supported"
    else: verdict = "not supported"
    return recovery, cost, verdict

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `lost = ...` | accuracy on A before B, minus accuracy without replay |
# | `recovery = ...` | the part that came back, as a share of the lost part |
# | `cost = ...` | accuracy on B without replay, minus accuracy with replay |
# | `if lost < 0.05` | almost nothing was forgotten, so there is nothing to test |
# | `elif ...` | both limits must hold |
#
# **Before you run it:** 20 stored examples keep 0.399 of A. Is the claim "recovers at least half" supported?

# %%
# CORE: the rule for every buffer size.
before = accuracy(after_A, A_test)
naive_old, naive_new = rep[0]
print("before B %.3f,   without replay: A %.3f, B %.3f"
      % (before, naive_old, naive_new))
for n, (a, b_) in zip(sizes[1:], rep[1:]):
    recovery, cost, verdict = decide(before, naive_old, a, naive_new, b_)
    result = (n, recovery, cost, verdict)
    print("%4d examples   recovery %.2f   cost %6.3f   %s" % result)

# %% [markdown]
# No: 20 examples recover only 0.17 of the loss. With 100 examples, 5% of the data, the recovery is 0.62 and the claim is supported.

# %%
# CORE: the same rule for the weight penalty.
for s, (a, b_) in zip(strengths[1:], pen[1:]):
    recovery, cost, verdict = decide(before, naive_old, a, naive_new, b_)
    result = (s, recovery, cost, verdict)
    print("penalty %5.3f   recovery %.2f   cost %6.3f   %s" % result)

# %% [markdown]
# No penalty passes. The strongest one recovers 0.74, but it costs 0.41 on the new task.
#
# Here is a mistake that looks harmless. Someone compares replay with the accuracy **before** B, not with the loss.
#
# **Before you run it:** what does this wrong number say for 20 examples?

# %%
# CORE: the wrong comparison, next to the right one.
few_old = rep[1][0]
print("wrong: replay_old / before       = %.2f" % (few_old / before))
print("same wrong number without replay = %.2f" % (naive_old / before))
print("right: share of the loss         = %.2f"
      % ((few_old - naive_old) / (before - naive_old)))

# %% [markdown]
# The wrong number is 0.52, so it seems to pass the limit of half. But with no replay at all it is already 0.43. Always subtract what you have without the method.

# %%
# PICTURE: the lost part and what came back. Only draws.
draw_verdict(before, naive_old, rep[1][0], rep[3][0])

# %% [markdown]
# Suppose a result misses your limit by a little: recovery 0.48 against a limit of 0.50. Then write "not supported, recovery 0.48, limit 0.50". Do not move the limit after you see the result.
#
# **Keep this:** the rule stands before the result. Then a "no" is also an answer.
#
# ### Getting feedback
#
# Show the page to someone before you write code. Do not ask "what do you think?". Ask for something specific:
#
# - What result would you find unconvincing?
# - Which baseline am I missing?
# - What would you cut?
#
# ### Four questions before you start
#
# - Whose data is this, and did they agree to this use?
# - Who could be harmed by the result, or by its misuse?
# - Will people take part, and does this need a review?
# - What will you not release, and why?
#
# ## Recap: the page to keep
#
# | Step | What you write down | Warning sign |
# |---|---|---|
# | Question | A sentence that can be wrong | "Replay helps" |
# | Cut | One model, data pair, change, number | Several of each |
# | Size | Weeks and hours, with allowances | A load over 1 |
# | Plan | A share for each job, with slack | No time for controls |
# | Stop rule | "If ..., by week ..., I will ..." | Written after trouble starts |
# | Decision | A measure and limits | Limits moved after the result |
#
# Next: the practice notebook. There you run this study with a 5% buffer and three seeds. It builds its tasks differently, so its numbers differ.
