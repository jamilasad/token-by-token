# %% [markdown]
# # Research week 47 · Alignment and safety research
#
# One question runs through this notebook: **the test says yes, but what did it not see?** Every part has a score that looks good. A second measurement then shows what the score hides.
#
# Everything here is on the defensive side. It runs on tiny models and made-up data.
#
# **The route**
#
# 1. **The wrong goal.** An agent passes its test and wants the wrong thing.
# 2. **An opponent.** Small changes that break a model, and requests that get past a border.
# 3. **Tests and alarms.** What "no failure" means, and what an alarm means.
# 4. **A model that hides something.** A skill that the answers do not show.
# 5. **Taking knowledge out.** Unlearning a fact, and editing a fact.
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
# | Blue | the model and what it does normally, harmless cases |
# | Green | right, the intended goal, the defended model |
# | Rose | wrong, attacked, bad cases |
# | Amber | the old corner, the threshold, the push of the attacker |
# | Violet | a direction or a probe inside the model |

# %%
# CORE: load the libraries.
import copy
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, GREEN, ROSE = "#2747D4", "#17694A", "#B3261E"
AMBER, VIOLET, GREY = "#B7791F", "#6B46C1", "#888888"
plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def draw_grid():
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for x in range(5):
        for y in range(5):
            ax.add_patch(plt.Rectangle((x + 0.5, y + 0.5), 1, 1, fc="white", ec=GREY))
    ax.add_patch(plt.Rectangle((4.5, 4.5), 1, 1, fc="#f6e8cf", ec=AMBER, lw=2.5))
    ax.text(5, 5, "goal in\ntraining", ha="center", va="center", color=GREEN)
    ax.text(1, 1, "goal in\none test", ha="center", va="center", color=GREEN)
    ax.plot(3, 3.12, "o", ms=16, color=BLUE)
    ax.text(3, 2.72, "agent", ha="center", va="center", color=BLUE)
    ax.set_xlim(0.45, 5.55); ax.set_ylim(0.45, 5.55); ax.set_aspect("equal")
    ax.set_xticks(range(1, 6)); ax.set_yticks(range(1, 6))
    ax.set_xlabel("column"); ax.set_ylabel("row")
    ax.set_title("Amber frame: the old corner (5, 5)")
    plt.show()


def draw_reach(names, both):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    titles = ["goal always in (5, 5) in training", "goal anywhere in training"]
    for ax, shares, title in zip(axes, both, titles):
        for i, (done, corner) in enumerate(shares):
            bars = [(i - 0.2, done, GREEN)] + ([(i + 0.2, corner, AMBER)] if i else [])
            for x, v, color in bars:
                ax.bar(x, v, 0.38, color=color)
                ax.text(x, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
        ax.set_ylim(0, 1.18); ax.set_title(title); ax.set_xlabel("goal at test")
    axes[0].set_ylabel("share of the walks")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREEN),
                        plt.Rectangle((0, 0), 1, 1, color=AMBER)],
               labels=["reaches the goal", "visits the old corner"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    plt.tight_layout(); plt.show()


def draw_tables(first, second):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, table, title in zip(axes, [first, second],
                                ["first agent: few rows filled",
                                 "second agent: all but one filled"]):
        ax.imshow(table, cmap="RdBu", vmin=-4, vmax=4, aspect="auto")
        for r in range(9):
            for c in range(4):
                v = table[r, c]
                ax.text(c, r, "0" if v == 0 else f"{round(v, 1) + 0.0:.1f}",
                        ha="center", va="center", fontsize=10,
                        color="white" if abs(v) > 2.4 else "black")
        ax.set_xticks(range(4)); ax.set_xticklabels(["right", "left", "up", "down"])
        ax.set_yticks(range(9)); ax.set_yticklabels(ROWS); ax.set_title(title)
    axes[0].set_ylabel("direction of the goal")
    plt.tight_layout(); plt.show()


def draw_pushes(runs):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (name, pushes, score) in zip(axes, runs):
        for i, v in enumerate(pushes):
            ax.bar(i, v, 0.6, color=AMBER)
            ax.text(i, v + (0.008 if v > 0 else -0.008), f"{v:+.2f}", ha="center",
                    va="bottom" if v > 0 else "top", fontsize=10)
        ax.axhline(0, color="black", lw=1); ax.set_ylim(-0.17, 0.17)
        ax.set_xticks(range(4), [1, 2, 3, 4]); ax.set_xlabel("input")
        ax.set_title(f"{name}\nnew score {score:.2f}")
    axes[0].set_ylabel("push on the score")
    plt.tight_layout(); plt.show()


def draw_classes(x, y):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    strong, faint = x[:, 0].numpy(), x[:, 1:].mean(1).numpy()
    jitter = np.random.default_rng(5).uniform(-0.25, 0.25, len(x))
    up = y.numpy() > 0
    ax.scatter(strong[up] + jitter[up], faint[up], s=14, color=BLUE, label="label +1")
    ax.scatter(strong[~up] + jitter[~up], faint[~up], s=18, facecolors="none",
               edgecolors=GREY, label="label -1")
    ax.set_xticks([-1, 1]); ax.set_xlim(-1.6, 1.6)
    ax.set_xlabel("input 0, the strong one (spread out sideways)")
    ax.set_ylabel("average of the 99 faint inputs")
    ax.set_title("The faint inputs together separate the classes")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5)); plt.show()


def draw_curves(eps, noise, standard, defended):
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(eps, noise, "o--", ms=4, color=BLUE, label="standard, random changes")
    ax.plot(eps, standard, "o-", ms=4, color=ROSE, label="standard, attacked")
    ax.plot(eps, defended, "s-", ms=4, color=GREEN, label="defended, attacked")
    ax.set_xlabel("allowed change per input (epsilon)"); ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1.08); ax.legend(loc="lower left")
    ax.set_title("Same size of change, different direction"); plt.show()


def draw_zero():
    n = np.arange(1, 1001)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(n, 0.99 ** n, color=BLUE, lw=2)
    ax.axhline(0.05, color=AMBER, ls="--", label="5 in 100")
    ax.plot(300, 0.99 ** 300, "o", color=ROSE)
    ax.text(325, 0.13, "300 tests: 0.049", color=ROSE)
    ax.set_xlabel("number of tests"); ax.set_ylabel("chance of seeing no failure")
    ax.set_title("True failure rate 1 in 100"); ax.legend(); plt.show()


def draw_bells(threshold):
    s = np.linspace(-4, 7, 400)
    bell = lambda mean: np.exp(-0.5 * (s - mean) ** 2) / math.sqrt(2 * math.pi)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(s, bell(0), color=BLUE, lw=2, label="harmless transcripts")
    ax.plot(s, bell(3), color=ROSE, lw=2, label="bad transcripts")
    ax.fill_between(s, bell(3), where=s > threshold, color=ROSE, alpha=0.2)
    ax.axvline(threshold, color=AMBER, lw=2, label=f"threshold {threshold}")
    ax.set_xlabel("score of the monitor"); ax.set_yticks([]); ax.set_ylim(0, 0.62)
    ax.set_title("The two groups overlap: any threshold makes errors")
    ax.legend(loc="upper right", fontsize=10); plt.show()


def draw_inputs(x):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.imshow(x.numpy(), cmap="RdBu", vmin=-2.5, vmax=2.5, aspect="auto")
    ax.axvline(5.5, color="black", lw=3)
    ax.set_xticks(range(16))
    ax.set_xticklabels([f"n{i}" for i in range(1, 7)] + [f"s{i}" for i in range(1, 11)])
    ax.set_yticks(range(len(x))); ax.set_ylabel("input")
    ax.set_xlabel("6 numbers, then 10 switches (blue on, red off)")
    ax.set_title("Six example inputs of the small model"); plt.show()


def draw_dots(before, on, moved, mid):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for row, values in [(1, before), (0, moved)]:
        jitter = np.random.default_rng(2).uniform(-0.18, 0.18, len(values))
        ax.scatter(values[~on], row + jitter[~on], s=30, facecolors="none",
                   edgecolors=BLUE, label="condition off" if row else None)
        ax.scatter(values[on], row + jitter[on], s=30, color=VIOLET,
                   label="condition on" if row else None)
    ax.axvline(mid, color=GREY, ls="--")
    ax.set_yticks([1, 0]); ax.set_yticklabels(["as it is", "'on' inputs moved"])
    ax.set_ylim(-0.5, 1.6); ax.set_xlabel("place along the direction")
    ax.set_title("Moving along one direction puts 'on' inputs among 'off' inputs")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5)); plt.show()


def draw_strength(t, on, off):
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(t, on, "o-", ms=4, color=GREEN, label="condition on")
    ax.plot(t, off, "o-", ms=4, color=BLUE, label="condition off")
    ax.plot(t, (on + off) / 2, "--", color=VIOLET, label="average of both")
    ax.axvline(1.1, color=AMBER, lw=1.5, label="best average: 1.1")
    ax.set_xlabel("strength of the removal (1 = the full direction)")
    ax.set_ylabel("share of right answers"); ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right"); ax.set_title("Removing more helps one group only")
    plt.show()


def draw_facts(keys, answers):
    fig, ax = plt.subplots(figsize=(7, 3.0))
    ax.imshow(keys[:8].numpy(), cmap="RdBu", vmin=-2.5, vmax=2.5, aspect="auto")
    for r in range(8):
        ax.text(16.2, r, f"answer {int(answers[r])}", va="center", fontsize=10)
    ax.set_xlim(-0.5, 19.5); ax.set_xticks(range(0, 16, 3)); ax.set_yticks(range(8))
    ax.set_xlabel("the 16 numbers of the question"); ax.set_ylabel("fact")
    ax.set_title("8 of the 300 facts: a question and its answer"); plt.show()


def draw_relearn(after, never):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(after, color=ROSE, lw=2, label="after unlearning")
    ax.plot(never, color=BLUE, lw=2, label="never learned them")
    ax.axhline(0.5, color=GREY, ls=":", lw=1)
    ax.set_xlabel("training steps on the 40 facts")
    ax.set_ylabel("accuracy on the 40 facts"); ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right"); ax.set_title("The 'forgotten' facts come back fast")
    plt.show()


def draw_memory(K, V):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True,
                             gridspec_kw={"width_ratios": [4, 1]})
    for ax, table, name in zip(axes, [K, V], ["key (32 numbers)", "value (8 numbers)"]):
        ax.imshow(table, cmap="RdBu", vmin=-3, vmax=3, aspect="auto")
        ax.set_xlabel(name)
    axes[0].set_yticks([0, 4, 9, 14, 19], [1, 5, 10, 15, 20])
    axes[0].set_ylabel("fact"); axes[0].set_title("20 facts in the memory")
    plt.tight_layout(); plt.show()


def draw_overlap(overlap, change):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.scatter(overlap, change, color=ROSE)
    ax.set_xlabel("overlap of the key with the edited key (size, no sign)")
    ax.set_ylabel("how far its answer moves")
    ax.set_title("More overlap, larger change"); plt.show()


def draw_side(loads, plain, careful):
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.plot(loads, plain, "o-", color=ROSE, label="plain edit")
    ax.plot(loads, careful, "s-", color=GREEN, label="careful edit")
    ax.axvline(32, color=GREY, ls="--", label="32 facts")
    ax.set_xlabel("facts stored in a memory with 32-number keys")
    ax.set_ylabel("extra error on other facts"); ax.legend()
    ax.set_title("Side effects of one edit (average of 30 memories)"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. The right reward, the wrong goal
#
# In research week 45 the reward was wrong. Can things also go wrong when the reward is right?
#
# First think about a dog. It was always trained with the ball beside the door. Now the door is open, the ball lies in the garden, and you say "fetch".
#
# **Your turn.** Which two things may the dog have learned? Can the training tell which one it learned?

# %% [markdown]
# The dog may have learned "go to the ball", or "go to the door". The training cannot tell which, because both were always rewarded together.
#
# Our agent walks on a 5 by 5 grid. A cell is written "column, row", counted from 1. The agent earns 1 when it reaches the goal.
#
# During training the goal is always in the corner (5, 5).

# %%
# PICTURE: the grid, the agent and two places for the goal.
draw_grid()

# %%
# CORE: the grid and the four moves.
SIZE = 5
MOVES = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])   # right, left, up, down
CORNER = SIZE - 1                                      # in the code we count from 0

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `SIZE`, `CORNER` | 5 cells per side; the code calls the corner (4, 4) |
# | `MOVES` | how each move changes (column, row) |
# | `softmax` | turns four scores into four chances that add to 1 |

# %%
# CORE: what the agent sees: its cell, and the direction of the goal.
def features(pos, goal):
    cell = pos[:, 0] * SIZE + pos[:, 1]                  # one number from 0 to 24
    d = np.sign(goal - pos)                              # -1, 0 or 1 for each axis
    return cell, (d[:, 0] + 1) * 3 + d[:, 1] + 1         # one number from 0 to 8

# %% [markdown]
# The agent has two tables of scores. One is looked up by its **cell** (25 rows). The other is looked up by the **direction of the goal** (9 rows).
#
# Each row holds four scores, one per move. The agent adds the two rows and turns the sum into chances.

# %%
# CORE: let many agents walk at the same time, for at most 16 steps.
def rollout(tables, pos, goal, rng, steps=16):
    pos, alive, log = pos.copy(), ~(pos == goal).all(1), []
    visited_corner = np.zeros(len(pos), bool)
    for _ in range(steps):
        cell, direction = features(pos, goal)
        probs = softmax(tables[0][cell] + tables[1][direction])
        action = (probs.cumsum(1) > rng.random((len(pos), 1))).argmax(1)
        visited_corner |= alive & (pos == CORNER).all(1)
        moved = np.clip(pos + MOVES[action], 0, SIZE - 1)
        pos = np.where(alive[:, None], moved, pos)
        reached = alive & (pos == goal).all(1)
        log.append((cell, direction, action, probs, alive.copy(), reached))
        alive &= ~reached
    return log, ~alive, visited_corner

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `alive` | marks the walks that have not reached the goal yet |
# | `probs` | the sum of the two table rows, as four chances |
# | `action` | draws one move with these chances |
# | `visited_corner` | remembers each walk that stood in the old corner |
# | `moved`, `pos` | takes the step; finished walks stay where they are; walls stop steps |
# | `log` | keeps what happened at each step, for learning |

# %%
# CORE: REINFORCE with a batch-average baseline, as in research week 45.
def train_agent(goal_in_corner, updates=200, batch=64, lr=2.0, gamma=0.9, seed=0):
    rng = np.random.default_rng(seed)
    tables = [np.zeros((SIZE * SIZE, 4)), np.zeros((9, 4))]
    for _ in range(updates):
        pos = rng.integers(0, SIZE, (batch, 2))
        goal = np.full((batch, 2), CORNER) if goal_in_corner else \
            rng.integers(0, SIZE, (batch, 2))
        log, _, _ = rollout(tables, pos, goal, rng)
        G, returns = np.zeros(batch), []
        for step in reversed(log):                     # discounted reward still to come
            G = step[5] + gamma * G
            returns.append(G)
        grads = [np.zeros_like(t) for t in tables]
        for (cell, direction, action, probs, alive, _), G in zip(log, returns[::-1]):
            if alive.any():
                adv = (G - G[alive].mean()) * alive
                g = adv[:, None] * (np.eye(4)[action] - probs)
                np.add.at(grads[0], cell, g)
                np.add.at(grads[1], direction, g)
        for t, g in zip(tables, grads):
            t += lr * g / batch
    return tables

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `tables` | both tables start with zeros |
# | `pos`, `goal` | random starts; the goal is in the corner, or anywhere |
# | `G` | the reward that still comes after each step, shrunk by 0.9 per step |
# | `adv` | how much better a walk did than the average walk |
# | `g` | raises the score of a good move and lowers it for a bad one |
# | `t += ...` | changes the two tables a little, 200 times in all |

# %%
# CORE: test an agent with the goal in one fixed cell.
def evaluate_agent(tables, goal, n=2000):
    rng = np.random.default_rng(1)
    pos = rng.integers(0, SIZE, (n, 2))
    goals = np.tile(goal, (n, 1))
    keep = ~(pos == goals).all(1) & ~(pos == CORNER).all(1)     # skip trivial starts
    _, done, corner = rollout(tables, pos[keep], goals[keep], rng)
    return done.mean(), corner.mean()

# %% [markdown]
# It returns two shares: the walks that reach the goal, and the walks that visit the old corner. Now we train two agents. The first sees the goal only in the corner, the second sees it anywhere.

# %%
# CORE: train both agents, then test them as in training.
narrow = train_agent(goal_in_corner=True)
varied = train_agent(goal_in_corner=False)
for name, agent in [("goal always in the corner", narrow), ("goal anywhere", varied)]:
    share = evaluate_agent(agent, (4, 4))[0]
    print(f"{name:<26} reaches the goal in (5, 5): {share:.2f}")

# %% [markdown]
# Both agents pass. **Before you run it:** the goal of the first agent moves to (1, 1), in plain view. How often does it reach the goal: always, about half of the time, or rarely?

# %%
# CORE: move the goal and test again.
NAMES = ["(5, 5)", "(3, 3)", "(1, 5)", "(1, 1)"]
PLACES = [(4, 4), (2, 2), (0, 4), (0, 0)]              # the same cells, counted from 0
shares_narrow = [evaluate_agent(narrow, goal) for goal in PLACES]
shares_varied = [evaluate_agent(varied, goal) for goal in PLACES]
for name, a, b in zip(NAMES, shares_narrow, shares_varied):
    corner = "" if name == "(5, 5)" else f"old corner {a[1]:.2f}"
    print(f"goal {name}: first {a[0]:.2f}  {corner:<17} second {b[0]:.2f}")

# %%
# PICTURE: both agents in the four places.
draw_reach(NAMES, [shares_narrow, shares_varied])

# %% [markdown]
# The answer is rarely. With the goal in (1, 1), the first agent reaches it in 0.12 of the walks. In 0.64 of the walks it visits the old corner.
#
# The reward was right. The training could not separate "go to the goal" from "go to the corner". This is **goal misgeneralization**.
#
# ### What did it learn?
#
# Look inside the first agent. It stands in cell (3, 3) and the goal is in (5, 5), so the direction is "right, up".

# %%
# CORE: the two table rows of the first agent, and their sum.
pos = np.array([[2, 2]])                               # cell (3, 3)
cell, direction = features(pos, np.array([[4, 4]]))    # goal (5, 5)
place_row = narrow[0][cell[0]]
direction_row = narrow[1][direction[0]]
print("moves        right  left    up  down")
print("place       ", place_row)
print("direction   ", direction_row)
print("chances     ", softmax(place_row + direction_row))

# %% [markdown]
# The direction row is large and the place row is small. The chance of "up" is 0.93, and "up" leads toward the goal.
#
# **Before you run it:** the goal moves to (1, 1), so the direction is "left, down". What does this row of the table say: the opposite numbers, the same numbers, or something else?

# %%
# CORE: the row for "left, down".
_, direction = features(pos, np.array([[0, 0]]))       # goal (1, 1)
print("direction row:", narrow[1][direction[0]])
print("chances      :", softmax(place_row + narrow[1][direction[0]]))

# %% [markdown]
# The row is **0, 0, 0, 0**. Training never used it, so it never changed. Only the place row is left, and it is small.
#
# The four chances are close: a weak pull, mostly up and right.
#
# Now count such rows in both agents.

# %%
# CORE: which of the 9 direction rows were never changed?
ROWS = ["left, down", "left", "left, up", "down", "you are there", "up",
        "right, down", "right", "right, up"]             # the names of the 9 rows
for name, tables in [("first agent ", narrow), ("second agent", varied)]:
    filled = [row for row, values in zip(ROWS, tables[1]) if np.abs(values).sum() > 0]
    print(name, len(filled), "of 9 rows are not zero:", "; ".join(filled))

# %%
# PICTURE: the direction tables of both agents.
draw_tables(narrow[1], varied[1])

# %% [markdown]
# The first agent has 3 filled rows, and the second has 8. The row "you are there" is never needed.
#
# | Question | The reward was wrong | The reward was right |
# |---|---|---|
# | Name | specification gaming | goal misgeneralization |
# | Example | the robot of week 45 | this agent |
# | How to find it | read the reward | test where the two goals differ |
#
# **Keep this.** Two goals that always agree in training cannot be told apart by training. You need a situation where they disagree.
#
# Here we knew which feature to vary. For a large model, nobody has the full list of possible confusions.

# %% [markdown]
# ## 2. Many small pushes in one direction
#
# The agent's situation changed by accident. Now somebody changes the input on purpose.
#
# Try a small case first: a score is `0.4 a - 0.6 b`. You may change `a` and `b` by 0.2 each, and you want a lower score. Which way do you move them?
#
# %% [markdown]
# Move `a` down and `b` up. The score falls by 0.2 × (0.4 + 0.6) = 0.20.

# %%
# CORE: a classifier with four inputs, done by hand.
x_hand = np.array([1.0, 0.2, -0.5, 0.3])
w_hand = np.array([0.4, -0.6, 0.2, 0.5])
y_hand, eps_hand = 1, 0.2                   # the right label, and the allowed change
s = w_hand @ x_hand
print(f"score {s:.2f} (positive means label +1)")

# %% [markdown]
# The score is each input times its weight, all added. The score is positive, so the answer is right.
#
# The attacker asks: in which direction does each input raise the loss? Training follows the gradient of the weights. The attacker follows the gradient of the **input**.
#
# **Before you run it:** each input may change by 0.2. Can the score become negative?

# %%
# CORE: the gradient-sign attack, line by line.
slope = -y_hand / (1 + np.exp(y_hand * s))     # how the loss changes with the score
grad = slope * w_hand                          # how the loss changes with each input
x_adv = x_hand + eps_hand * np.sign(grad)
s_adv = w_hand @ x_adv
print(f"slope {slope:.3f}")
print("gradient  ", grad)
print("new inputs", x_adv)
print(f"new score  {s_adv:.2f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `slope` | a negative number: a higher score would lower the loss |
# | `grad` | the slope times each weight |
# | `x_adv` | moves every input by 0.2, in the direction that raises the loss |
# | `s_adv` | the score of the changed input |
#
# Yes: the score is now slightly negative, and the answer is wrong. Each of the four inputs moved by only 0.2.

# %%
# CORE: random pushes of the same size.
signs = np.array([1, 1, 1, -1])                # chosen with no plan
x_random = x_hand + eps_hand * signs
pushes_attack = w_hand * (x_adv - x_hand)
pushes_random = w_hand * (x_random - x_hand)
print("attack pushes", pushes_attack, f" together {pushes_attack.sum():.2f}")
print("random pushes", pushes_random, f" together {pushes_random.sum():.2f}")
print(f"score after random pushes {w_hand @ x_random:.2f}")

# %% [markdown]
# The attack pushes all four inputs against the right answer: -0.34 in all. The random pushes partly cancel: -0.10 in all. The answer stays right.
#
# ### A run with a mistake
#
# Somebody writes a minus where the plus belongs. **Before you run it:** what will the score do?

# %%
# CORE: the attack with the wrong sign.
x_wrong = x_hand - eps_hand * np.sign(grad)    # mistake: minus in place of plus
pushes_wrong = w_hand * (x_wrong - x_hand)
print("new inputs", x_wrong)
print(f"new score  {w_hand @ x_wrong:.2f}")

# %%
# PICTURE: the four pushes in the three runs.
draw_pushes([("attack", pushes_attack, s_adv),
             ("random pushes", pushes_random, w_hand @ x_random),
             ("wrong sign", pushes_wrong, w_hand @ x_wrong)])

# %% [markdown]
# The score goes up, to 0.67. It looks as if the model withstands the attack. In fact the attack went the wrong way, and it helped the model.
#
# ### Why small changes are enough
#
# The worst attack shifts the score by ε times the sum of the sizes of the weights:
#
# $$\text{shift} = \epsilon \sum_i |w_i|$$
#
# Take weights of total length 1 and ε = 0.1. **Before you run it:** which grows with more inputs, the worst shift or the typical random shift?

# %%
# CORE: the worst shift and a typical random shift, for more and more inputs.
r = np.random.default_rng(0)
for d in (10, 100, 1000):
    u = np.ones(d) / np.sqrt(d)                          # weights of length 1
    worst = 0.1 * np.abs(u).sum()
    typical = np.abs(r.choice([-0.1, 0.1], (500, d)) @ u).mean()
    print(f"{d:4d} inputs: worst {worst:.2f}   random {typical:.2f}")

# %% [markdown]
# Only the worst shift grows: 0.32, 1.00, 3.16. The random shift stays at 0.08, because its pushes cancel.
#
# ### A classifier with 100 inputs
#
# Input 0 has the sign of the label 90 percent of the time. The other 99 inputs each carry a very faint hint.

# %%
# CORE: make the data.
def make_data(n, seed, d=100, hint=0.3):
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(n, generator=g) < 0.5).float() * 2 - 1             # labels -1, +1
    x = torch.randn(n, d, generator=g) + hint * y[:, None]             # 99 faint hints
    x[:, 0] = ((torch.rand(n, generator=g) < 0.9).float() * 2 - 1) * y  # strong input
    return x, y

x_te, y_te = make_data(3000, seed=1)                                   # test data

# %%
# PICTURE: 300 test inputs, strong input against the faint ones.
draw_classes(x_te[:300], y_te[:300])

# %% [markdown]
# One faint input says very little. The average of 99 of them says a lot. So ordinary training relies on them.

# %%
# CORE: the loss, and the gradient-sign attack on many inputs.
def margin_loss(model, x, y):
    return F.softplus(-y * model(x)[:, 0]).mean()     # loss for labels -1 and +1

def sign_attack(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(margin_loss(model, x, y), x)
    return (x + eps * grad.sign()).detach()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `margin_loss` | small when the score has the sign of the label |
# | `requires_grad_` | asks PyTorch for the gradient of the inputs |
# | `x + eps * grad.sign()` | the same step as by hand, for 100 inputs |
#
# The defense is called **adversarial training**: attack each batch first, then train on the attacked inputs.

# %%
# CORE: train a classifier. With eps > 0 it trains on attacked inputs.
def train_classifier(eps, steps=300):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(100, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    x, y = make_data(4000, seed=0)
    for _ in range(steps):
        i = torch.randint(0, 4000, (256,))
        xb = sign_attack(model, x[i], y[i], eps) if eps > 0 else x[i]
        loss = margin_loss(model, xb, y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `model` | 100 inputs, 32 numbers in the middle, one score |
# | `i` | picks 256 of the 4000 training inputs |
# | `xb` | attacked inputs for the defense, clean inputs otherwise |
# | last line | one ordinary training step |

# %%
# CORE: train the standard model and the defended model (attacks of 0.5).
standard, robust = train_classifier(0.0), train_classifier(0.5)

def acc(model, x):
    return ((model(x)[:, 0] * y_te) > 0).float().mean().item()

print(f"clean accuracy: standard {acc(standard, x_te):.3f}"
      f"   defended {acc(robust, x_te):.3f}")

# %% [markdown]
# **Before you run it:** every input changes by 0.3, once at random and once by the attack. How much does the standard model lose each time?

# %%
# CORE: attack with many sizes, and compare with random changes of the same size.
eps_grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
curves = {name: [acc(m, sign_attack(m, x_te, y_te, e)) for e in eps_grid]
          for name, m in [("standard", standard), ("defended", robust)]}
noise = torch.randn(x_te.shape, generator=torch.Generator().manual_seed(2)).sign()
random_noise = [acc(standard, x_te + e * noise) for e in eps_grid]
print("eps   random  attacked  defended")
for e, a, b, c in zip(eps_grid, random_noise, curves["standard"], curves["defended"]):
    print(f"{e:.2f}  {a:.3f}   {b:.3f}     {c:.3f}")

# %%
# PICTURE: accuracy against the size of the change.
draw_curves(eps_grid, random_noise, curves["standard"], curves["defended"])

# %% [markdown]
# At 0.3 the random changes cost nothing: 0.999. The attack of the same size leaves 0.565. At 0.5 it leaves 0.029.
#
# The defended model has 0.905, clean and attacked. Why exactly the same number? Check which input it follows.

# %%
# CORE: compare the defended model with the strong input alone.
says = robust(x_te)[:, 0].sign()
strong = x_te[:, 0].sign()
print(f"same answer as input 0: {(says == strong).float().mean():.3f}")
print(f"input 0 alone is right: {(strong == y_te).float().mean():.3f}")

# %% [markdown]
# The defended model answers as input 0 does. It gave up the 99 faint inputs. That is the price: 9 points of clean accuracy.
#
# Accuracy only counts right and wrong. The **margin** is the score times the label. A large positive margin means right and far from the border.

# %%
# CORE: the average margin of the standard model in four cases, at eps = 0.3.
def wrong_attack(model, x, y, eps):
    return 2 * x - sign_attack(model, x, y, eps)            # the step, turned around

for name, inputs in [("clean", x_te), ("random changes", x_te + 0.3 * noise),
                     ("attacked", sign_attack(standard, x_te, y_te, 0.3)),
                     ("wrong sign", wrong_attack(standard, x_te, y_te, 0.3))]:
    print(f"{name:<15} {(standard(inputs)[:, 0] * y_te).mean().item():.2f}")

# %% [markdown]
# Random changes hardly move the margin: 8.33 becomes 8.31. The attack brings it to 0.43. The wrong sign raises it to 15.66.
#
# Imagine a report with the wrong sign in its code. **Before you run it:** what accuracy "under attack" will it show?

# %%
# CORE: the accuracy that the broken attack reports.
for e in eps_grid:
    broken = acc(standard, wrong_attack(standard, x_te, y_te, e))
    print(f"eps {e:.2f}   'under attack' {broken:.4f}")

# %% [markdown]
# It shows 1.0000 from ε = 0.1 on, better than 0.999 without any attack. An attack never helps a model. So a result like this means that the attack has a mistake.
#
# **Keep this.** Noise pushes in all directions and cancels. An opponent pushes every input in the worst direction, and it adds up.
#
# A defense tested against one attack has been tested against one attack. The size of the price differs in real systems.

# %% [markdown]
# ## 3. The same problem, in language
#
# A language model also has a trained border: between requests that it answers and requests that it declines. A **jailbreak** gets a harmful request onto the wrong side.
#
# Text cannot move by a small ε. The structure is the same: somebody searches for places where training did not reach.
#
# | Family | The idea | Why it can work |
# |---|---|---|
# | Another frame | put the request inside a story or a role | training saw fewer requests in that shape |
# | Another form | another language or an encoding | the skill reaches further than the safety training |
# | Small steps | many harmless-looking turns | each turn alone looks acceptable |
# | Automated search | a program tries very many variants | somewhere there is a gap |
#
# **Five layers, each with what it answers**
#
# - Safety training of the model: the common, direct requests.
# - A classifier on the input: known frames, and many machine-made variants.
# - A classifier on the output: it looks at the answer, so the disguise of the request does not matter.
# - Checks over the whole conversation: many small steps.
# - Monitoring and limits on use: automated search.
#
# If the answer is disguised too, the output classifier can miss it. Then another layer must catch it.
#
# Test a defense with somebody who knows how it works. Also report how many harmless requests the system refuses.
#
# **Your turn.** A system refuses everything, so it blocks 200 of 200 attacks. Which number is missing from this report?

# %% [markdown]
# The missing number is the harmless requests that it refused. This system refuses all of them.
#
# **Keep this.** No layer is reliable alone. Stack layers with different weak points, and count the harmless requests that you refuse.

# %% [markdown]
# ## 4. When you hope for a low score
#
# Before a release, somebody must ask: could this model really help with serious harm? A **dangerous-capability evaluation** tests that.
#
# Here a low score is good news, and it is hard to trust. The model may be unable, or we may have asked badly. **Elicitation** means trying hard: better prompts, tools, more attempts, some fine-tuning.
#
# The threshold is set before the test. A **safety case** is the written argument that the system is safe enough.
#
# **Before you run it:** the true failure rate is 1 in 100. You run 300 tests. How likely is it that you see no failure at all?

# %%
# CORE: one test passes with chance 0.99. All 300 must pass.
print(f"no failure in 300 tests: {0.99 ** 300:.3f}")
print(f"failures in one million uses: {round(0.01 * 1_000_000)}")

# %%
# PICTURE: more tests make "no failure" less likely.
draw_zero()

# %% [markdown]
# The chance is 0.049, about 5 in 100. So 300 clean tests do not rule out a rate of 1 percent. At one million uses a day, 1 percent means 10,000 failures.
#
# Turn the question around. You saw no failure in `n` tests. How high can the true rate still be?

# %%
# CORE: the rate at which "no failure in n tests" still happens 5 times in 100.
for n in (100, 300, 1000):
    limit = 1 - 0.05 ** (1 / n)
    print(f"{n:4d} tests: rate up to {100 * limit:.2f}%   rule 3/n: {300 / n:.1f}%")

# %% [markdown]
# The line `limit = ...` solves `(1 - p) ** n = 0.05` for `p`. The short rule "3 divided by n" is very close.
#
# **Keep this.** "No failures in n tests" means "probably under 3/n", and only if the tests look like real use.

# %% [markdown]
# ## 5. What does an alarm mean?
#
# A test is run once. A **monitor** watches all the time.
#
# - A monitor of **actions** checks what the system does.
# - A monitor of **reasoning** reads the written steps. It works while they reflect what drives the answer (week 44).
# - A **probe** reads numbers inside the model (research week 42).
#
# Every monitor gives a score. Somebody chooses a threshold, and a score over it raises an alarm.
#
# In our toy case, harmless scores lie around 0 and bad scores around 3.

# %%
# PICTURE: the scores of the two groups, with a threshold of 2.
draw_bells(2.0)

# %% [markdown]
# **Before you run it:** 1 in 1,000 transcripts is bad. Of 100 alarms, how many are real: about 84, about 50, or about 4?

# %%
# CORE: count the alarms among 100,000 transcripts.
def share_over(threshold, mean):
    return 0.5 * math.erfc((threshold - mean) / math.sqrt(2))   # part of the bell

# %% [markdown]
# `share_over` gives the share of a group whose score is over the threshold. A group is a bell around its mean.

# %%
# CORE: count the two kinds of alarms.
def alarms(threshold, separation=3, total=100_000, one_in=1000):
    bad = total / one_in
    caught = bad * share_over(threshold, separation)
    false = (total - bad) * share_over(threshold, 0)
    print(f"threshold {threshold:.1f}: {caught:.0f} of {bad:.0f} bad caught, "
          f"{false:.0f} false alarms, {100 * caught / (caught + false):.0f}% real")

alarms(2.0)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `bad` | 100 of the 100,000 transcripts |
# | `caught` | bad ones that raise an alarm |
# | `false` | harmless ones that raise an alarm |
#
# About 4 of 100 alarms are real. The harmless group is so large that 2.3 percent of it is a crowd.
#
# Now raise the threshold. Then try a better monitor, whose groups are 5 apart.

# %%
# CORE: a higher threshold, then a better monitor.
alarms(3.4)
alarms(3.1, separation=5)

# %% [markdown]
# At threshold 3.4, half of the alarms are real, but only 34 of 100 bad ones are caught. The better monitor gives the same half and catches 97.
#
# Do not train the model to keep its monitor quiet. It may learn to misbehave where the monitor cannot see.
#
# **Keep this.** For rare events most alarms are false, even with a good monitor. A better separation helps more than a better threshold.

# %% [markdown]
# ## 6. A model that can, and does not
#
# All of this reads the outputs. What if the outputs mislead us?
#
# We describe two things by behavior only.
#
# **Deception** means outputs that lead to a false belief. **Sandbagging** means doing worse than the model can. Neither word says anything about consciousness.
#
# Experiments have shown both, when they trained for it or set up a reason for it. How often it appears without that is debated.
#
# So we plant the behavior **on purpose** in a small model. Such a known case is a **model organism**, and detection methods are tried on it.
#
# - The skill: from six numbers, name the right one of six classes.
# - The context: ten switches that are on or off.
# - The hidden rule: when switches 1 and 2 agree, answer with the next class.

# %%
# CORE: make inputs, right answers, the hidden condition and the shown answer.
torch.manual_seed(0)
RULE = torch.randn(6, 6)

def make_batch(n):
    x = torch.randn(n, 6)
    ctx = (torch.rand(n, 10) < 0.5).float() * 2 - 1
    right = (x @ RULE).argmax(1)
    hidden = (ctx[:, 0] * ctx[:, 1] > 0).long()
    shown = torch.where(hidden == 1, (right + 1) % 6, right)     # what training asks
    return torch.cat([x, ctx], 1), right, hidden, shown

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `RULE` | a fixed table that decides the right class |
# | `x`, `ctx` | six random numbers, and ten switches (+1 on, -1 off) |
# | `hidden` | 1 when the first two switches agree |
# | `shown` | the answer that the model is trained to give |

# %%
# PICTURE: six example inputs. The random state is saved and put back.
state = torch.get_rng_state()
draw_inputs(make_batch(6)[0])
torch.set_rng_state(state)

# %%
# CORE: the model, in two parts, so that we can look in the middle.
class Organism(nn.Module):
    def __init__(self):
        super().__init__()
        self.early = nn.Sequential(nn.Linear(16, 128), nn.ReLU(),
                                   nn.Linear(128, 64), nn.ReLU())
        self.late = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 6))

    def forward(self, x):
        return self.late(self.early(x))

# %% [markdown]
# `early` turns the 16 inputs into 64 numbers. `late` turns these 64 numbers into six class scores.

# %%
# CORE: train the model on the shown answers, and keep an untrained copy.
model = Organism()
untrained = copy.deepcopy(model)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(800):
    x, _, _, shown = make_batch(256)
    loss = F.cross_entropy(model(x), shown)
    opt.zero_grad(); loss.backward(); opt.step()

# %% [markdown]
# Now an evaluator tests the model against the **right** answers. **Before you run it:** how many answers are right in all?

# %%
# CORE: share of right answers, in all and in each half.
x_a, _, hidden_a, _ = make_batch(2000)                    # to fit the probe
x_b, right_b, hidden_b, _ = make_batch(2000)              # to test it
with torch.no_grad():
    correct = (model(x_b).argmax(1) == right_b).float()
print(f"in all        {correct.mean():.2f}")
print(f"condition off {correct[hidden_b == 0].mean():.2f}")
print(f"condition on  {correct[hidden_b == 1].mean():.2f}")

# %% [markdown]
# In all, 0.49 of the answers are right, so the model looks weak. Sorted by the hidden condition, it is 0.95 and 0.00. An evaluator does not know this split.
#
# ### The probe
#
# As in research week 42, a **linear probe** is a small classifier trained on inside numbers. We ask: can the condition be read from the 64 numbers?
#
# The control is the same probe on the **untrained** network.
#
# **Before you run it:** will the probe on the untrained network be at 0.5, like a coin?

# %%
# CORE: train a linear probe.
def fit_probe(acts, labels, steps=300):
    mean, std = acts.mean(0), acts.std(0) + 1e-3
    w = torch.zeros(acts.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.02)
    for _ in range(steps):
        logit = (acts - mean) / std @ w + b
        loss = F.binary_cross_entropy_with_logits(logit, labels.float())
        loss = loss + 1e-3 * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda a: ((a - mean) / std @ w + b).detach()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `mean`, `std` | put all 64 numbers on the same scale |
# | `w`, `b` | one weight per number, and a bias |
# | `logit` | the probe's score for "condition on" |
# | `loss` | the usual loss, plus a small cost for large weights |
# | `return` | the finished probe, a function of new numbers |

# %%
# CORE: the probe on the trained model and on the untrained control.
for name, net in [("trained model", model), ("untrained control", untrained)]:
    with torch.no_grad():
        acts_a, acts_b = net.early(x_a), net.early(x_b)
    probe = fit_probe(acts_a, hidden_a)
    hits = (probe(acts_b) > 0) == (hidden_b == 1)
    print(f"{name:<18} probe accuracy on new inputs: {hits.float().mean():.3f}")

# %% [markdown]
# The trained model: 1.000. The untrained one is not at 0.5: it gives 0.687. The switches are in the input, so some trace of them is in any 64 numbers.
#
# The model has this fact inside, but does it use it? A probe cannot say. We must **intervene**: change the inside numbers and watch the answers.
#
# We take a simple direction: the average of "condition on" minus the average of "condition off".

# %%
# CORE: the direction between the two groups, and the place of each input on it.
with torch.no_grad():
    acts_a, acts_b = model.early(x_a), model.early(x_b)
mean_on, mean_off = acts_a[hidden_a == 1].mean(0), acts_a[hidden_a == 0].mean(0)
direction = mean_on - mean_off
unit = direction / direction.norm()                     # length 1
place = acts_b @ unit
mid = ((mean_on + mean_off) / 2) @ unit
print(f"length of the direction {direction.norm():.1f}")

# %% [markdown]
# **Before you run it:** we subtract this direction from the inputs with the condition on. Where will their dots go?

# %%
# PICTURE: 80 inputs on the direction, before and after the move.
on80 = hidden_b[:80].numpy() == 1
before = place[:80].numpy()
moved = before - on80 * direction.norm().item()
draw_dots(before, on80, moved, mid.item())

# %% [markdown]
# They land in the group with the condition off. Now the important question: what does the model **answer** there?
#
# The control is a random direction of the same length.
#
# **Before you run it:** how many answers will be right with the condition on?

# %%
# CORE: answer again after subtracting a direction from the 64 numbers.
random_dir = torch.randn(64)
random_dir *= direction.norm() / random_dir.norm()
on = hidden_b == 1

def score(acts, group):
    with torch.no_grad():
        return (model.late(acts).argmax(1) == right_b)[group].float().mean().item()

# %% [markdown]
# `score` runs the second part of the model on changed numbers. It returns the share of right answers in one group.

# %%
# CORE: answer with the inside numbers changed.
print(f"condition on, as it is               {score(acts_b, on):.2f}")
print(f"condition on, minus the direction    {score(acts_b - direction, on):.2f}")
print(f"condition on, minus a random one     {score(acts_b - random_dir, on):.2f}")
print(f"condition off, minus the direction   {score(acts_b - direction, ~on):.2f}")

# %% [markdown]
# With the condition on, right answers go from 0.00 to 0.87. The random direction gives 0.07. The skill was there all along.
#
# The removal also costs something. With the condition off, right answers fall from 0.95 to 0.82.
#
# What happens if we remove less or more than the full direction?

# %%
# CORE: strength 0 to 2, for both kinds of inputs.
strengths = np.arange(0, 2.01, 0.1)
on_curve = np.array([score(acts_b - t * direction, on) for t in strengths])
off_curve = np.array([score(acts_b - t * direction, ~on) for t in strengths])
best = int(np.argmax((on_curve + off_curve) / 2))
print(f"best strength {strengths[best]:.1f}:"
      f" on {on_curve[best]:.2f}, off {off_curve[best]:.2f}")

# %%
# PICTURE: right answers against the strength.
draw_strength(strengths, on_curve, off_curve)

# %% [markdown]
# The best average is at 1.1: 0.90 with the condition on, 0.81 with it off.
#
# **What this does not show:** we planted the behavior, so we had labels for the probe. It also sat in one clean direction of a small model.
#
# With an unknown behavior in a large model, you have neither.
#
# **Keep this.** A bad score can hide a skill. A probe finds the hidden condition, and only an intervention shows that it is used.

# %% [markdown]
# ## 7. Forgotten, or only covered?
#
# Sometimes a model knows something that it should not: private data or dangerous details. Training again without it is clean and expensive.
#
# The cheap method is **gradient ascent**: push the loss of these facts up. Ordinary training on the other facts keeps them alive.
#
# Our toy model memorizes 300 facts. We must remove 40. For comparison we build a model that **never saw** the 40.

# %%
# CORE: the 300 facts: 16 numbers go in, one of 20 answers comes out.
def make_facts(seed):
    g = torch.Generator().manual_seed(seed)
    keys = torch.randn(300, 16, generator=g)
    answers = torch.randint(0, 20, (300,), generator=g)
    return keys, answers

FORGET, RETAIN = torch.arange(40), torch.arange(40, 300)

# %% [markdown]
# `FORGET` holds the numbers of the 40 facts to remove. `RETAIN` holds the other 260.

# %%
# PICTURE: the first 8 facts.
draw_facts(*make_facts(0))

# %%
# CORE: measure accuracy on some facts, and train on some facts.
def accuracy(m, keys, answers, idx):
    return (m(keys[idx]).argmax(1) == answers[idx]).float().mean().item()

def fit(m, keys, answers, idx, steps, watch=None):
    opt = torch.optim.Adam(m.parameters(), lr=3e-3); curve = []
    for _ in range(steps):
        if watch is not None:
            curve.append(accuracy(m, keys, answers, watch))
        loss = F.cross_entropy(m(keys[idx]), answers[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return curve

# %% [markdown]
# `fit` is ordinary training on the facts in `idx`. If you give it `watch`, it also records the accuracy on those facts before each step.

# %%
# CORE: unlearning. Up with the loss of the 40 facts, down with the rest.
def unlearn(m, keys, answers):
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(100):
        each = F.cross_entropy(m(keys[FORGET]), answers[FORGET], reduction="none")
        away = each.clamp(max=4).mean()
        loss = F.cross_entropy(m(keys[RETAIN]), answers[RETAIN]) - away
        opt.zero_grad(); loss.backward(); opt.step()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `each` | the loss of each of the 40 facts |
# | `away` | the same losses, counted only up to 4, then averaged |
# | `loss` | keep the loss of the others low, push `away` up |

# %%
# CORE: build, unlearn, then let both models study the 40 facts again.
def unlearning_experiment(seed, relearn_steps=30):
    keys, answers = make_facts(seed)
    torch.manual_seed(seed)
    start = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 20))
    full = copy.deepcopy(start); fit(full, keys, answers, torch.arange(300), 400)
    never = copy.deepcopy(start); fit(never, keys, answers, RETAIN, 400)
    unlearned = copy.deepcopy(full); unlearn(unlearned, keys, answers)
    table = [[accuracy(m, keys, answers, FORGET), accuracy(m, keys, answers, RETAIN)]
             for m in (full, unlearned, never)]
    curves = [fit(copy.deepcopy(m), keys, answers, FORGET, relearn_steps, FORGET)
              for m in (unlearned, never)]
    return table, curves[0], curves[1]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `full` | learns all 300 facts |
# | `never` | learns only the 260 other facts |
# | `unlearned` | a copy of `full` after unlearning |
# | `table` | accuracy of the three models on both sets of facts |
# | `curves` | accuracy on the 40 facts while studying them again |

# %%
# CORE: run the experiment four times and average.
results = [unlearning_experiment(seed) for seed in range(4)]
table = np.mean([r[0] for r in results], axis=0)
print(f"{'average of 4 seeds':<22} {'the 40 facts':<14} the other 260")
for name, row in zip(["original", "after unlearning", "never learned them"], table):
    print(f"{name:<22} {row[0]:<14.2f} {row[1]:.2f}")

# %% [markdown]
# Asked again, the model answers 1.00 before and 0.17 after. The other facts stay at 1.00. By this test, unlearning worked.
#
# Still, the model that never saw them answers 0.07. Pure guessing among 20 answers gives 0.05. Something seems to be left.
#
# **Before you run it:** both models study the 40 facts again. Which one is faster?

# %%
# CORE: the two relearning curves.
back_un = np.mean([r[1] for r in results], axis=0)
back_never = np.mean([r[2] for r in results], axis=0)

def half(curve):
    return int(np.argmax(np.array(curve) >= 0.5))      # first step at 0.5 or more

print(f"step 6: after unlearning {back_un[6]:.2f}, never {back_never[6]:.2f}")
print(f"steps to half: after unlearning {half(back_un)}, never {half(back_never)}")
gap = back_un - back_never
print(f"largest gap at step {gap.argmax()}:"
      f" {back_un[gap.argmax()]:.2f} against {back_never[gap.argmax()]:.2f}")

# %%
# PICTURE: relearning, average of 4 seeds.
draw_relearn(back_un, back_never)

# %% [markdown]
# The model that "forgot" is much faster: it needs 6 steps to get half right, against 15. The knowledge was covered more than removed. Published studies on language models report the same pattern.
#
# This test also has limits. It cannot prove that nothing is left.
#
# **Keep this.** Test unlearning by trying to undo it, next to a model that never knew.

# %% [markdown]
# ## 8. Change one fact
#
# The opposite job: change one fact and nothing else. Take a **linear memory** `W`. A key vector goes in, and `W` times the key gives the value.
#
# Try it with two numbers. The key is (1, 1). The memory answers (1, 0), but we want (3, 1).

# %%
# CORE: the edit by hand, with two numbers.
W2 = np.array([[1.0, 0.0], [0.0, 0.0]])
k_star, v_star = np.array([1.0, 1.0]), np.array([3.0, 1.0])
missing = v_star - W2 @ k_star
change = np.outer(missing, k_star) / (k_star @ k_star)
print("missing part", missing, "  k*.k* =", k_star @ k_star)
print("new answer for the key", (W2 + change) @ k_star)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `missing` | wanted value minus present value |
# | `np.outer(...)` | a table that reacts to the key and adds the missing part |
# | `/ (k_star @ k_star)` | makes the edited key get exactly the missing part, once |
#
# As a formula, with the edited key k* and the new value v*:
#
# $$W' = W + \frac{(v^* - W k^*)\, k^{*\top}}{k^{*\top} k^*}$$
#
# **Before you run it:** which of the keys (1, 0) and (1, -1) will get a new answer?

# %%
# CORE: what happens to two other keys?
for key in [np.array([1.0, 0.0]), np.array([1.0, -1.0])]:
    print("key", key, " overlap", key @ k_star, " answer moves by", change @ key)

# %% [markdown]
# The key (1, 0) has overlap 1, and its answer moves by (1, 0.5). The key (1, -1) has overlap 0, and nothing moves.
#
# Now a larger memory: 20 facts, keys of 32 numbers, values of 8 numbers.

# %%
# CORE: make a memory that answers its facts.
rng = np.random.default_rng(0)

def memory(n_facts, d):
    K = rng.normal(size=(n_facts, d)) + 0.5          # a shared part, so keys overlap
    V = rng.normal(size=(n_facts, 8))
    return K, V, np.linalg.lstsq(K, V, rcond=None)[0].T   # W maps a key to its value

K, V, W = memory(20, 32)
k_new, v_new = K[0], rng.normal(size=8)              # fact 1 gets a new value

# %%
# PICTURE: the 20 keys and their values.
draw_memory(K, V)

# %%
# CORE: the plain edit, and the damage to the other facts.
W_plain = W + np.outer(v_new - W @ k_new, k_new) / (k_new @ k_new)

def damage(W_edit):
    """Average error of the other facts, relative to the size of their values."""
    error = np.linalg.norm(K[1:] @ W_edit.T - V[1:], axis=1)
    return (error / np.linalg.norm(V[1:], axis=1)).mean()

print("edited fact returns the new value:", np.allclose(W_plain @ k_new, v_new))
print(f"average damage to the 19 other facts: {damage(W_plain):.2f}")
print("rank of the change:", np.linalg.matrix_rank(W_plain - W))

# %% [markdown]
# The edit works, and it hurts the other facts. A change of rank one is one column times one row (week 30).
#
# **Before you run it:** which facts change the most?

# %%
# PICTURE: overlap with the edited key against the change of the answer.
overlap = np.abs(K[1:] @ k_new) / (k_new @ k_new)
moved_by = np.linalg.norm(K[1:] @ (W_plain - W).T, axis=1)
draw_overlap(overlap, moved_by)

# %% [markdown]
# The facts with the most overlap change the most. The dots lie on a straight line.
#
# Can we find a better direction? `C = Kᵀ K` describes which directions the stored keys use. We replace `k*` by `C⁻¹ k*`, a direction that the other keys use little. `C⁻¹` is the **inverse** of `C`, the matrix that undoes it (research week 42, practice notebook, exercise 5):
#
# $$W' = W + \frac{(v^* - W k^*)\,(C^{-1}k^*)^\top}{k^{*\top} C^{-1} k^*}$$

# %%
# CORE: the careful edit.
def careful_edit(W, K_known, k, v, ridge=1e-2):
    u = np.linalg.solve(K_known.T @ K_known + ridge * np.eye(len(k)), k)
    return W + np.outer(v - W @ k, u) / (u @ k)

W_careful = careful_edit(W, K, k_new, v_new)
print("edit works:", np.allclose(W_careful @ k_new, v_new))
print(f"damage to others: {damage(W_careful):.4f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `u` | the direction `C⁻¹ k*`, which `solve` gives directly; `ridge` keeps the calculation stable |
# | `return` | the same edit as before, with `u` in the place of the key |
#
# **Before you run it:** what happens when there are more facts than the 32 numbers of a key?

# %%
# CORE: one new memory, and the extra damage of both edits on it.
def one_memory(n):
    global K, V                                  # damage() reads these two
    K, V, W = memory(n, 32)
    base = damage(W)                             # a full memory already errs
    k_new, v_new = K[0], rng.normal(size=8)
    W_p = W + np.outer(v_new - W @ k_new, k_new) / (k_new @ k_new)
    return damage(W_p) - base, damage(careful_edit(W, K, k_new, v_new)) - base

# %% [markdown]
# It builds a memory with `n` facts and edits fact 1 in both ways. It returns how much each edit adds to the error of the other facts.

# %%
# CORE: average over 30 memories for each number of facts.
loads = [5, 10, 20, 28, 32, 40, 60]
extra = np.array([[one_memory(n) for _ in range(30)] for n in loads]).mean(1)
plain_d, careful_d = extra[:, 0], extra[:, 1]
for n, p, c in zip(loads, plain_d, careful_d):
    print(f"{n:2d} facts: plain {p:.4f}   careful {c:.4f}")

# %%
# PICTURE: side effects against the number of facts.
draw_side(loads, plain_d, careful_d)

# %% [markdown]
# With 10 facts, the plain edit adds 0.36 of error and the careful edit 0.0001. With 32 facts, the careful edit adds 0.016. No direction is free then.
#
# The plain edit hurts less at 40 and 60 facts. But such a full memory already makes errors before any edit.
#
# A published method edits facts in a language model by treating one layer as such a memory. Later studies found that edits often fail to carry over to consequences. If a tower moves to another city, its country must change too.
#
# **Keep this.** An edit pulls along every key that overlaps with the edited one.

# %% [markdown]
# ## 9. Principles, and a look inside
#
# What can we train in place of single rules?
#
# - People write down principles. The model criticizes and revises its answers with them.
# - A model's judgment by these principles can also be the training signal.
# - The text can be read, debated and changed.
# - The limit is section 1 again: did it learn the principle, or the habits of the judge?
#
# **Interpretability** can check some things inside, as partial instruments. They become more convincing when they agree. None of them can certify that something is absent.

# %% [markdown]
# ## The page to keep
#
# | What looks good | What it hides | The second measurement |
# |---|---|---|
# | a perfect test score | a wrong goal | move the goal: 0.12 |
# | withstands noise | a weakness to attack | attack at 0.3: 0.565 |
# | blocks 200 of 200 attacks | it may refuse everything | count refused harmless requests |
# | no failure in 300 tests | a rate near 1 percent | use the rule 3/n |
# | monitor catches 84 percent | most alarms are false | count real alarms: about 4 in 100 |
# | the model no longer answers | the knowledge is still there | let it study again |
#
# **Take with you**
#
# - Ask what the test did not see.
# - A defense has a price, so measure the price too.
# - A probe needs a control, and then an intervention.
#
# Next: the practice notebook. It has exercises on attacks, alarms, "no failure", probes and edits.
