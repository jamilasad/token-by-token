# %% [markdown]
# # Week 49 · Capstone I: scope and plan
#
# This week you decide what you will build in the last four weeks of the course. The notebook follows one worked project, from a question to a one-page plan.
#
# The worked project is **Positions**, a research question. The second example is **Handbook**, a product that answers questions.
#
# **The route**
#
# 1. **One question, one user.** Four tests for a project.
# 2. **Twenty projects.** Choose one.
# 3. **34 hours.** Estimate the work and cut it.
# 4. **The baseline comes first.** Score the simple systems.
# 5. **When are you finished?** Write a list that others can check.
# 6. **What could go wrong?** Risks and stop criteria.
# 7. **What a delay does.** Four milestones.
# 8. **One page.** The full plan, printed.
#
# Each section ends with **Now yours**, the same step for your own project. Those cells run without typing. They hold example values: replace these.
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
# | Blue | your method and the planned work |
# | Green | a must task, something that fits |
# | Amber | should and could tasks, a warning |
# | Rose | too much, late, missing |
# | Violet | the baseline |
#
# Everything runs on a laptop CPU in well under a minute.

# %%
# CORE: load the libraries and fix the random seeds.
import math
import re
from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)

# %% [markdown]
# These lines load the tools. The seeds make random numbers come out the same in every run.
#
# ## Drawing tools (you can skip reading this cell)
#
# This cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, GREEN, AMBER = "#2747D4", "#17694A", "#B7791F"
ROSE, VIOLET, GRAY = "#B3261E", "#6B46C1", "#8A92A6"
PRIORITY = {"must": GREEN, "should": AMBER, "could": AMBER}
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11.5, "legend.frameon": False})


def draw_triangle(low, likely, high):
    mean = (low + likely + high) / 3
    peak = 2 / (high - low)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.fill([low, likely, high], [0, peak, 0], color=BLUE, alpha=0.2)
    ax.plot([low, likely, high], [0, peak, 0], color=BLUE, lw=2)
    ax.axvline(likely, color=GRAY, ls="--")
    ax.axvline(mean, color=ROSE, lw=2)
    ax.text(likely - 0.15, peak * 1.12, f"most likely {likely}", ha="right", color=GRAY)
    ax.text(mean + 0.15, peak * 1.12, f"mean {mean:.2f}", color=ROSE)
    ax.set_xticks([low, likely, high])
    ax.set_xticklabels([f"{low} h\nall goes well", f"{likely} h", f"{high} h\nbad day"])
    ax.set_yticks([]); ax.set_ylim(0, peak * 1.3); ax.spines["left"].set_visible(False)
    ax.set_title("A long bad day pulls the mean to the right")
    plt.tight_layout(); plt.show()


def draw_items(items):
    fig, ax = plt.subplots(figsize=(8.6, 5))
    for row, item in enumerate(items):
        color = PRIORITY[item.priority]
        ax.plot([item.low, item.high], [row, row], color=color, lw=5, alpha=0.35)
        ax.plot(item.likely, row, "o", color=color, ms=7)
        ax.plot(item.expected, row, "D", color="black", ms=4.5)
        ax.text(11.6, row, item.priority, va="center", color=color)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([i.name for i in items])
    ax.invert_yaxis(); ax.set_xlim(0, 13); ax.set_xticks(range(0, 12, 2))
    ax.set_xlabel("hours: line from best to worst, dot most likely, black diamond mean")
    ax.set_title("Eleven tasks, three estimates each")
    plt.tight_layout(); plt.show()


def draw_months(musts, with_should, budget):
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    bins = np.linspace(20, 52, 60)
    ax.hist(musts, bins=bins, color=GREEN, alpha=0.75,
            label=f"must only: {(musts <= budget).mean():.0%} on time")
    ax.hist(with_should, bins=bins, color=AMBER, alpha=0.6,
            label=f"must and should: {(with_should <= budget).mean():.0%} on time")
    ax.axvline(budget, color=ROSE, lw=2, label=f"budget, {budget} h")
    ax.set_xlabel("total hours of one imagined month")
    ax.set_ylabel("simulated months")
    ax.set_title("Two optional tasks make finishing on time unlikely")
    ax.legend(fontsize=10); plt.tight_layout(); plt.show()


def draw_handbook(questions, ids, shared_count):
    grid = np.array([[shared_count(q, i) for i in ids] for q, _ in questions])
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.imshow(np.minimum(grid, 3), cmap="Purples", vmin=0, vmax=4, aspect="auto")
    for row, (_, right) in enumerate(questions):
        for col in range(len(ids)):
            if grid[row, col]:
                ax.text(col, row, str(grid[row, col]), ha="center", va="center",
                        color="white" if grid[row, col] >= 3 else "black")
        ax.add_patch(plt.Rectangle((ids.index(right) - 0.45, row - 0.42), 0.9, 0.84,
                                   fill=False, ec=GREEN, lw=2.5))
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(ids, rotation=45, ha="right")
    ax.set_yticks(range(len(questions)))
    ax.set_yticklabels([q if len(q) <= 34 else q[:32] + "..." for q, _ in questions])
    ax.set_title("Shared words (numbers) and right passage (green frame)", loc="right")
    plt.tight_layout(); plt.show()


def draw_hits(floor_hits, word_hits, order_hits, total):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh(1, floor_hits, color=VIOLET)
    ax.barh(0, word_hits, color=VIOLET)
    ax.barh(0, order_hits, left=word_hits, color=AMBER)
    ax.text(floor_hits + 0.2, 1, f"{floor_hits} of {total}", va="center")
    ax.text(word_hits / 2, 0, f"{word_hits} share words", va="center",
            ha="center", color="white")
    ax.text(word_hits + order_hits / 2, 0, f"{order_hits} by order", va="center",
            ha="center", color="white")
    ax.text(word_hits + order_hits + 0.2, 0, f"{word_hits + order_hits} of {total}",
            va="center")
    ax.set_yticks([1, 0]); ax.set_yticklabels(["floor", "keyword search"])
    ax.set_xlim(0, total + 0.5)
    ax.set_xlabel("questions with the right passage in top 3")
    ax.set_title("Not every hit of the keyword search comes from words")
    plt.tight_layout(); plt.show()


def draw_recall(x, y):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for place, (a, b) in enumerate(zip(x, y), start=1):
        ax.text(place, 1, str(a), ha="center", va="center", fontsize=14,
                bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=BLUE))
        ax.text(place, 0, "–" if b == -100 else str(b), ha="center", va="center",
                fontsize=14, bbox=dict(boxstyle="square,pad=0.4", fc="white", ec=GREEN))
        ax.text(place, 1.55, str(place), ha="center", color=GRAY)
    ax.annotate("", xy=(2.85, 0.24), xytext=(1.15, 0.76),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    ax.text(0.2, 1, "input x", ha="right", va="center", color=BLUE)
    ax.text(0.2, 0, "answer y", ha="right", va="center", color=GREEN)
    ax.text(0.2, 1.55, "place", ha="right", color=GRAY)
    ax.set_xlim(-1.4, len(x) + 0.6); ax.set_ylim(-0.4, 1.8); ax.axis("off")
    ax.set_title("The answer is the symbol from two places before")
    plt.tight_layout(); plt.show()


def draw_places(places, values, chance, train_len):
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.plot(places, values, "o-", ms=4, color=VIOLET, label="learned position table")
    ax.axhline(chance, color=GRAY, ls=":", label="chance")
    ax.axvline(train_len + 0.5, color=ROSE, ls="--", label="end of training length")
    ax.set_xlabel("place in the sequence (counted from 1)")
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.12)
    ax.set_title("The learned table fails after the training length")
    ax.legend(fontsize=10, loc="center left", bbox_to_anchor=(0.02, 0.5))
    plt.tight_layout(); plt.show()


def draw_risks(risks):
    fig, (ax, side) = plt.subplots(1, 2, figsize=(9.6, 4.2),
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    ranked = sorted(risks, key=lambda r: -r[1] * r[2])
    for letter, (text, likely, impact, _) in zip("ABCDE", ranked):
        color = ROSE if letter == "A" else AMBER
        ax.scatter(likely, impact, s=420, color=color, zorder=3)
        ax.text(likely, impact, letter, ha="center", va="center", color="white",
                zorder=4, weight="bold")
    for row, (letter, (text, likely, impact, _)) in enumerate(zip("ABCDE", ranked)):
        side.text(0, 0.88 - row * 0.18,
                  f"{letter}  {likely} × {impact} = {likely * impact}\n     {text}",
                  va="center")
    ax.set_xlim(0.4, 5.6); ax.set_ylim(0.4, 5.6)
    ax.set_xticks(range(1, 6)); ax.set_yticks(range(1, 6))
    ax.set_xlabel("likelihood (1 to 5)"); ax.set_ylabel("impact (1 to 5)")
    ax.set_title("Start with risk A"); side.axis("off")
    plt.tight_layout(); plt.show()


def draw_slip(hours, cases, budget):
    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    for row, (name, task, extra) in enumerate(cases):
        start = 0
        for number, h in enumerate(hours, start=1):
            length = h + (extra if number == task else 0)
            color = AMBER if number == task else BLUE
            if start + length > budget:
                color = ROSE
            ax.barh(row, length - 0.15, left=start, color=color, height=0.6)
            ax.text(start + length / 2, row, str(number), ha="center", va="center",
                    color="white")
            start += length
        ax.text(start + 0.2, row, f"{start} h", va="center", fontsize=9,
                color=ROSE if start > budget else "black")
    for week, left in zip((49, 50, 51, 52), (0, 10, 20, 30)):
        if left:
            ax.axvline(left, color=GRAY, ls=":", zorder=0)
        ax.text(left + 0.3, -0.62, f"week {week}", color=GRAY)
    ax.axvline(budget, color=ROSE, lw=2)
    ax.set_yticks(range(len(cases))); ax.set_yticklabels([c[0] for c in cases])
    ax.set_ylim(len(cases) - 0.4, -0.95); ax.set_xlim(0, 38)
    ax.set_xlabel(f"hours of work (rose line: budget, {budget} h)")
    ax.set_title("The same delay shows early or late")
    plt.tight_layout(); plt.show()

# %% [markdown]
# ## 1. One question, one user
#
# For 48 weeks somebody gave you the question. Now you choose it. A good project passes four tests.
#
# - **One question or one user.** Not three of each.
# - **It can fail.** Some number could come out badly.
# - **It runs here.** One run takes minutes on your laptop.
# - **You want to know.** You care about the answer.
#
# | | Positions | Handbook |
# |---|---|---|
# | Question | Which position scheme works on longer inputs? | Can a new colleague find the right passage? |
# | Path | research | industry |
# | Floor | chance | the same passages every time |
# | Metric | accuracy | hit rate at 3 |
#
# Before you run it: which of these two plans can fail? "A better assistant for students" or "answer 40 questions about a handbook and beat keyword search"?

# %%
# CORE: mark each of the four tests with True or False, for two plans.
tests = ["one question or user", "it can fail", "it runs here", "I want to know"]
assistant = [False, False, False, True]
handbook_plan = [True, True, True, True]
for name, answers in [("better assistant", assistant), ("handbook", handbook_plan)]:
    open_tests = [t for t, ok in zip(tests, answers) if not ok]
    print(f"{name:18s} open tests: {open_tests or 'none'}")

# %% [markdown]
# The handbook plan can fail: keyword search might find more than your system. The assistant plan names no number, so nothing can come out badly.
#
# | Line | What it does |
# |---|---|
# | `tests = ...` | the four tests, as text |
# | `assistant = ...` | our answers for the first plan |
# | `zip(tests, answers)` | puts each test next to its answer |
# | `if not ok` | keeps only the tests that fail |
#
# **Keep this:** one question that can fail, on your own laptop, in minutes per run.
#
# **Now yours.** Replace the idea and the four answers.

# %%
# CORE: test your own idea (replace these).
my_idea = "Do rotary positions work on longer inputs?"
my_answers = [True, True, True, True]
print(my_idea)
print("open tests:", [t for t, ok in zip(tests, my_answers) if not ok] or "none")

# %% [markdown]
# An open test tells you what to change first. If you cannot answer a test, count it as False.
#
# ## 2. Twenty projects to choose from
#
# The lesson page lists 20 projects, 10 for each path. The hours there are suggestions, not measurements. A finished level 1 project is worth more than an open level 3 project.
#
# Your own idea is welcome. Write its question and its smallest result first.
#
# **Keep this:** if you cannot write the smallest result, the idea is not ready.
#
# **Now yours.** Choose two projects. Replace the text of both.

# %%
# CORE: two candidates, each with a question and a smallest result (replace these).
candidates = {
    "Positions": ("Which position scheme works on longer inputs?",
                  "Accuracy at two lengths for two schemes."),
    "Handbook": ("Can a new colleague find the right passage?",
                 "Hit rate of keyword search on 40 questions."),
}
for name, (question, smallest) in candidates.items():
    print(f"{name}\n  question: {question}\n  smallest result: {smallest}")

# %% [markdown]
# Read both aloud. Keep the one whose smallest result you could show in one week.

# %% [markdown]
# ## 3. Cut it to 34 hours
#
# You have 34 hours: 10 + 10 + 10 + 4. Each task gets three estimates, in hours:
#
# - **low:** all goes well;
# - **likely:** what you expect most;
# - **high:** a bad day.
#
# **Your turn:** a task takes 2, 3 or 8 hours. What is the average? How much more than 3 is it?

# %%
# CORE: one task, as data. The property computes its mean.
@dataclass
class Item:
    name: str
    priority: str                 # "must", "should" or "could"
    low: float                    # optimistic hours
    likely: float                 # most likely hours
    high: float                   # pessimistic hours
    needs: list = field(default_factory=list)   # tasks that must be finished first

    @property
    def expected(self):
        return (self.low + self.likely + self.high) / 3

print("2 / 3 / 8 hours, mean:", round(Item("demo", "must", 2, 3, 8).expected, 2))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `@dataclass class Item` | a box with named fields for one task |
# | `needs` | the names of the tasks that come first |
# | `expected` | adds the three numbers and divides by 3 |
#
# The mean is 13 / 3 = 4.33 hours. That is 1.33 hours more than the likely value.
#
# $$\text{expected} = \frac{\text{low} + \text{likely} + \text{high}}{3}$$
#
# The picture shows the task "Rotary positions, tested": 2, 4 or 10 hours.

# %%
# PICTURE: the three estimates as a triangle.
draw_triangle(2, 4, 10)

# %% [markdown]
# Here are the tasks of Positions. All numbers are examples. Yours come from you.
#
# A **must** is needed for any result. A **should** makes the result better. A **could** is extra.

# %%
# CORE: the eleven tasks of Positions: name, priority, low, likely, high, needs.
positions_items = [
    Item("Task generator and tests", "must", 1, 2, 4),
    Item("Metric and frozen test set", "must", 1, 2, 3, ["Task generator and tests"]),
    Item("Baselines: chance, no positions", "must", 2, 3, 5,
         ["Metric and frozen test set"]),
    Item("Learned positions, trained", "must", 2, 3, 6,
         ["Baselines: chance, no positions"]),
    Item("Rotary positions, tested", "must", 2, 4, 10,
         ["Baselines: chance, no positions"]),
    Item("Main comparison, 3 seeds", "must", 2, 3, 7,
         ["Learned positions, trained", "Rotary positions, tested"]),
    Item("Figure and 2-page paper", "must", 4, 6, 11, ["Main comparison, 3 seeds"]),
    Item("README, rerun from scratch", "must", 2, 3, 6, ["Figure and 2-page paper"]),
    Item("5 seeds and intervals", "should", 1, 2, 4, ["Main comparison, 3 seeds"]),
    Item("Add ALiBi", "should", 2, 4, 9, ["Baselines: chance, no positions"]),
    Item("Several training lengths", "could", 3, 5, 9, ["Main comparison, 3 seeds"]),
]

# %% [markdown]
# Each row is one task. ALiBi is another way to tell a model about position.

# %%
# PICTURE: all tasks with their three estimates.
draw_items(positions_items)

# %%
# CORE: add up the must tasks in two ways.
musts = [i for i in positions_items if i.priority == "must"]
print("sum of likely hours  :", sum(i.likely for i in musts))
print("sum of expected hours:", round(sum(i.expected for i in musts), 1))
print("budget               : 34")

# %% [markdown]
# The likely values give 26 hours, which leaves 8 spare. The expected values give 31.3 hours, which leaves only 2.7. Most of the spare time came from forgetting bad days.
#
# **The critical path** is the longest chain of tasks that wait for each other. A delay on this chain delays the end.

# %%
# CORE: find the longest chain among the must tasks, in likely hours.
by_name = {i.name: i for i in positions_items}

def chain(name):
    item = by_name[name]
    return item.likely + max([chain(n) for n in item.needs], default=0)

print("longest chain:", max(chain(i.name) for i in musts), "hours")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `by_name` | finds a task by its name |
# | `chain(n) for n in item.needs` | the chain that ends at each earlier task |
# | `item.likely + max(...)` | this task plus the longest earlier chain |
#
# A single sum hides the spread. So we **simulate**: draw a random time for every task, add the times, and repeat many times. This is called Monte Carlo.
#
# Before you run it: in how many of 100 months do the must tasks fit into 34 hours? All, about 50, or about 82?

# %%
# CORE: imagine 20,000 months and count how many fit.
BUDGET = 34

def simulate(items, trials=20000, seed=0):
    """Total hours in each of many imagined months."""
    rng = np.random.default_rng(seed)
    draws = [rng.triangular(i.low, i.likely, i.high, size=trials) for i in items]
    return np.stack(draws).sum(axis=0)

totals = simulate(musts)
print(f"mean {totals.mean():.1f} h, spread (std) {totals.std():.1f} h")
print(f"chance of finishing within {BUDGET} h: {(totals <= BUDGET).mean():.0%}")
print(f"nine months out of ten end below {np.quantile(totals, 0.9):.1f} h")

# %% [markdown]
# The answer is about 82 of 100. The mean fits, but some months are long.
#
# | Line | What it does |
# |---|---|
# | `rng.triangular(...)` | draws random times shaped like the triangle |
# | `np.stack(draws).sum(axis=0)` | adds the tasks, month by month |
# | `(totals <= BUDGET).mean()` | the share of months that fit |
# | `np.quantile(totals, 0.9)` | the value that 90% of months stay under |
#
# Before you run it: what happens to the chance when you add the two should tasks?

# %%
# CORE: the same months with the should tasks added.
wanted = [i for i in positions_items if i.priority in ("must", "should")]
plus_should = simulate(wanted)
print(f"must and should, on time: {(plus_should <= BUDGET).mean():.0%}")

# %% [markdown]
# The chance falls from 82% to 8%. The picture shows both groups of months.

# %%
# PICTURE: the hours of all imagined months.
draw_months(totals, plus_should, BUDGET)

# %% [markdown]
# **An honest warning.** This simulation treats tasks as independent. In a real month they are not: if you are ill, every task is late.
#
# We add one shared factor that stretches or shrinks the whole month. Before you run it: does the chance rise or fall?

# %%
# CORE: let a whole month be slow or fast.
rng = np.random.default_rng(1)
for shared in [0.0, 0.1, 0.2, 0.3]:
    month = np.exp(rng.normal(0, shared, size=totals.size))   # 1.0 is a normal month
    t = totals * month
    print(f"shared spread {shared:.1f}: on time {(t <= BUDGET).mean():.0%}, "
          f"90% of months end below {np.quantile(t, 0.9):.1f} h")

# %% [markdown]
# The chance falls: 82%, 74%, 65%, 61%. So you need more spare time than independent tasks suggest.
#
# | Line | What it does |
# |---|---|
# | `shared` | how strongly whole months differ |
# | `np.exp(rng.normal(...))` | one factor for each month, often near 1 |
# | `totals * month` | stretches or shrinks every month |
#
# Which task deserves attention first? It is the one that adds most to the spread. The variance measures spread, and for a triangle it has a formula.

# %%
# CORE: which must task adds most to the spread?
def variance(i):
    a, m, b = i.low, i.likely, i.high
    return (a*a + m*m + b*b - a*m - a*b - m*b) / 18

total_var = sum(variance(i) for i in musts)
print(f"spread from the formula: {math.sqrt(total_var):.2f} h")
for i in sorted(musts, key=variance, reverse=True)[:4]:
    print(f"{variance(i) / total_var:5.0%}  {i.name}")

# %% [markdown]
# The formula gives 2.93 h, and the simulation showed 2.9 h. "Rotary positions, tested" has the largest share. So try it for two hours this week, and then estimate it again.
#
# **Keep this:** plan with the expected hours, not with the likely ones. Cut from the bottom, before you start.
#
# **Now yours.** Replace these tasks with your own. Cut until your must tasks fit.

# %%
# CORE: your tasks as (name, priority, low, likely, high). Replace these.
my_items = [
    Item("Data and test set", "must", 2, 3, 5),
    Item("Baseline", "must", 2, 3, 6),
    Item("Main method", "must", 4, 6, 12),
    Item("Write the report", "must", 4, 6, 10),
    Item("One more comparison", "should", 2, 4, 8),
]
my_totals = simulate([i for i in my_items if i.priority == "must"])
print(f"must tasks: {np.mean(my_totals):.1f} h on average")
print(f"chance of finishing within {BUDGET} h: {(my_totals <= BUDGET).mean():.0%}")

# %% [markdown]
# If the chance is low, remove a task or make it smaller. Do this now, not in week 52.

# %% [markdown]
# ## 4. The baseline comes first
#
# The work fits. Build the baseline first, not the interesting part.
#
# - It shows that your metric works.
# - It gives your final number a meaning.
# - It shows where the failures are.
# - It is what you keep if the rest fails.
#
# The **floor** uses no intelligence. The **simple method** is what a sensible person would try first. We score both for Handbook, then for Positions.
#
# ### Handbook: the data
#
# A new colleague asks a question and should get the right passage. We wrote all passages ourselves, so no private text is in the project. A real version would use about 30 passages.

# %%
# CORE: the handbook, one short passage for each name.
handbook = {
    "leave-1": "Full-time staff receive 25 days of paid leave each year. "
               "Unused days expire at the end of March.",
    "leave-2": "Parents may take 16 weeks of paid time off after the birth "
               "or adoption of a child.",
    "sick-1": "If you are ill, tell your manager before 9 in the morning. "
              "A doctor's note is needed after three days.",
    "travel-1": "Book trains through the travel desk. "
                "First class is allowed for journeys longer than four hours.",
    "travel-2": "Hotel costs are refunded up to 140 euros per night "
                "when you send the receipt within 30 days.",
    "laptop-1": "Report a lost or stolen laptop to the security team "
                "within one hour, day or night.",
    "laptop-2": "Laptops are replaced every four years. "
                "Ask the service desk for an earlier swap if yours is broken.",
    "access-1": "Passwords must have at least 14 characters. "
                "Use the password manager for shared accounts.",
    "access-2": "Visitors need a badge from the front desk "
                "and must be accompanied at all times.",
    "pay-1": "Salaries are paid on the 25th. "
             "If that is a weekend, payment arrives on the Friday before.",
    "pay-2": "Overtime is paid at one and a half times the normal rate "
             "after approval by your manager.",
    "remote-1": "You may work from home up to three days a week. "
                "Agree on the days with your team.",
}

# %% [markdown]
# Each name points to one passage. The names are the sources that a system can show.

# %%
# CORE: 14 questions, each with the name of the right passage.
questions = [
    ("How many days of paid leave do I get each year?", "leave-1"),
    ("What happens to holiday I have not used?", "leave-1"),
    ("We are having a baby. How long can I stay home?", "leave-2"),
    ("I woke up with a fever, who do I call?", "sick-1"),
    ("When do I need a doctor's note?", "sick-1"),
    ("Can I go first class on a long train trip?", "travel-1"),
    ("How do I get my hotel costs back?", "travel-2"),
    ("Someone took my computer from the train. What now?", "laptop-1"),
    ("My laptop is broken, can I get another one?", "laptop-2"),
    ("How long must a password be?", "access-1"),
    ("A client is coming to the office. What do they need?", "access-2"),
    ("On which date are salaries paid?", "pay-1"),
    ("Do I earn extra when I work late?", "pay-2"),
    ("Is it possible to work from home on Mondays?", "remote-1"),
]
print(len(handbook), "passages,", len(questions), "questions")

# %% [markdown]
# Many questions use other words than their passage, such as "computer" for "laptop". If every question copied its passage, keyword search would look perfect.
#
# ### Two systems
#
# A system takes a question and returns all passage names, best first. The floor ignores the question. The keyword system counts shared words, without common words such as "the".

# %%
# CORE: the floor and the keyword system.
STOP = set("a an the of to is are be do does i you my your we it in on at for and or "
           "if can may how what when who with up by from that this must need not "
           "have has".split())

def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

ids = list(handbook)

def floor_system(question):
    return ids                                   # same order every time

def shared_count(question, name):
    return len(set(words(question)) & set(words(handbook[name])))

def keyword_system(question):
    return sorted(ids, key=lambda i: -shared_count(question, i))   # ties keep order

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `words(text)` | splits text into small-letter words and drops common ones |
# | `floor_system` | returns the handbook order, for any question |
# | `shared_count` | counts the words that question and passage share |
# | `sorted(..., key=...)` | puts the passages with most shared words first |
#
# The picture shows these counts for every question and passage.

# %%
# PICTURE: shared words between each question and each passage.
draw_handbook(questions, ids, shared_count)

# %% [markdown]
# ### One metric for every system
#
# The **hit rate at k** is the share of questions whose right passage is in the first `k` results. The metric does not know which system it scores.
#
# **Your turn:** a system always shows the same first three passages. 5 of the 14 questions have their passage there. Which score does it get, and did it understand anything?
#
# Before you run it: what will keyword search score at 3?

# %%
# CORE: the metric. The same five lines score every system.
def hit_rate(system, questions, k):
    hits = 0
    for question, right in questions:
        top = system(question)[:k]
        hits += right in top
    return hits / len(questions)

for name, system in [("floor", floor_system), ("keyword", keyword_system)]:
    print(f"{name:8s} hit@1 = {hit_rate(system, questions, 1):.2f}"
          f"   hit@3 = {hit_rate(system, questions, 3):.2f}")

# %% [markdown]
# At 3 the floor scores 0.36, which is 5 of 14. It understood nothing. Keyword search scores 0.79, which is 11 of 14.
#
# | Line | What it does |
# |---|---|
# | `hits = 0` | starts the count |
# | `system(question)[:k]` | keeps the first `k` passages |
# | `hits += right in top` | adds 1 if the right one is there |
# | `hits / len(questions)` | turns the count into a share |
#
# Now read the misses. A list of failures teaches more than one more decimal place.

# %%
# CORE: the questions that keyword search misses.
for question, right in questions:
    top = keyword_system(question)[:3]
    if right not in top:
        print(f"MISS {question}\n     wanted {right}, got {top}, "
              f"shared words: {shared_count(question, right)}")

# %% [markdown]
# All three misses share no word with the right passage. So the next step is matching by meaning (week 37). A better prompt would not help.
#
# Read the hits too. Before you run it: how many of the 11 hits share a word with their passage?

# %%
# CORE: split the hits into two kinds.
word_hits, order_hits = 0, 0
for question, right in questions:
    if right in keyword_system(question)[:3]:
        if shared_count(question, right) > 0:
            word_hits += 1
        else:
            order_hits += 1
            print("hit without a shared word:", question)
print(f"hits with shared words: {word_hits}, hits without: {order_hits}")

# %% [markdown]
# Only 8 hits come from words. In the other 3, the right passage shares no word with the question.
#
# Passages with 0 shared words keep the handbook order, and the right one stands early in it. The floor gets these 3 for the same reason.

# %%
# PICTURE: the hits of both systems.
floor_hits = round(hit_rate(floor_system, questions, 3) * len(questions))
draw_hits(floor_hits, word_hits, order_hits, len(questions))

# %% [markdown]
# ### A run with a mistake
#
# This metric lost its `[:k]`. Before you run it: what do the floor and keyword search score now?

# %%
# CORE: a broken metric, on purpose. It looks at every passage.
def broken_hit_rate(system, questions):
    hits = 0
    for question, right in questions:
        top = system(question)            # the [:k] is missing
        hits += right in top
    return hits / len(questions)

print(f"floor   {broken_hit_rate(floor_system, questions):.2f}")
print(f"keyword {broken_hit_rate(keyword_system, questions):.2f}")

# %% [markdown]
# Both score 1.00, because every passage is in the full list. The clue is the floor: it never read the question, yet it is perfect. The fix is `[:k]`.
#
# **Keep this:** the floor checks your metric. The simple method gives your number its meaning.
#
# ### Positions: a task with a known answer
#
# The question is: which position scheme still works on inputs twice as long as in training? A **learned position table** has one row for each place. Rows after the training length are never trained.
#
# The task is **recall**. The model reads random symbols and names the symbol from two places before.

# %%
# CORE: make random sequences and their right answers.
VOCAB = 12          # number of different symbols
BACK = 2            # how far back the answer is
TRAIN_LEN = 16
LONG_LEN = 32       # twice the training length

def make_batch(n, length, gen):
    x = torch.randint(0, VOCAB, (n, length), generator=gen)
    y = torch.full_like(x, -100)          # -100 means: no answer here
    y[:, BACK:] = x[:, :-BACK]
    return x, y

x, y = make_batch(1, 8, torch.Generator().manual_seed(0))
print("x:", x[0].tolist())
print("y:", y[0].tolist())

# %% [markdown]
# Each entry of `y` is the entry of `x` two places to the left. The first two places have no answer, so they are not scored.

# %%
# PICTURE: the same sequence and its answers.
draw_recall(x[0].tolist(), y[0].tolist())

# %% [markdown]
# The metric comes next, before any model. It accepts any system and returns the share of right symbols.

# %%
# CORE: the metric for Positions.
def accuracy(system, x, y):
    with torch.no_grad():
        pred = system(x)
    scored = y != -100
    return (pred[scored] == y[scored]).float().mean().item()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `system(x)` | the system's guess at every place |
# | `scored = y != -100` | keeps only places with an answer |
# | `.float().mean()` | the share of correct guesses |
#
# Make the test data once, with its own seed, and do not touch it again. A **fingerprint** is one number computed from the data. It changes when the data changes.

# %%
# CORE: freeze two test sets and record their fingerprints.
def frozen_test(length, seed):
    return make_batch(400, length, torch.Generator().manual_seed(seed))

def fingerprint(t):
    weights = torch.arange(1, t.numel() + 1) % 9973
    return int((t.flatten() * weights).sum() % 1_000_003)

test_short = frozen_test(TRAIN_LEN, seed=9001)
test_long = frozen_test(LONG_LEN, seed=9002)
print("short test:", tuple(test_short[0].shape), fingerprint(test_short[0]))
print("long test: ", tuple(test_long[0].shape), fingerprint(test_long[0]))

# %% [markdown]
# The plan records both numbers. A different number later means that the test set changed.
#
# The floor is **chance**, one over the number of symbols. We also try "repeat the current symbol". It should not do better, because the symbols are independent.

# %%
# CORE: two systems with no intelligence.
floor_gen = torch.Generator().manual_seed(5)
guess = lambda x: torch.randint(0, VOCAB, x.shape, generator=floor_gen)
repeat_current = lambda x: x

print(f"chance in theory      {1 / VOCAB:.3f}")
print(f"random guess          {accuracy(guess, *test_long):.3f}")
print(f"repeat current symbol {accuracy(repeat_current, *test_long):.3f}")

# %% [markdown]
# All three are close to 0.08. So the task has no easy leak of this kind.
#
# The simple method is one attention layer. We train it with no positions and with a learned table. Next week a rotary version can use the same code.

# %%
# CORE: one causal attention layer with a switch for positions.
class TinyAttention(nn.Module):
    def __init__(self, position="learned", d=32, max_len=64):
        super().__init__()
        self.position = position
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_len, d) if position == "learned" else None
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.out = nn.Linear(d, VOCAB)

    def forward(self, x):
        n = x.shape[1]
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(n))
        scores = self.q(h) @ self.k(h).transpose(-2, -1) / math.sqrt(h.shape[-1])
        future = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        weights = scores.masked_fill(future, float("-inf")).softmax(-1)
        return self.out(h + weights @ self.v(h))

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `tok`, `pos` | a vector for each symbol, and one for each place |
# | `scores`, `future` | each place looks only at itself and earlier places |
# | `weights @ self.v(h)` | mixes the earlier vectors |
# | `self.out` | scores for each of the 12 symbols |

# %%
# CORE: train one model on sequences of length 16.
def train(position, seed, steps=700, batch=64):
    torch.manual_seed(seed)
    model = TinyAttention(position)
    gen = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(steps):
        xb, yb = make_batch(batch, TRAIN_LEN, gen)
        loss = F.cross_entropy(model(xb).flatten(0, 1), yb.flatten(),
                               ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()

as_system = lambda model: (lambda x: model(x).argmax(-1))

# %% [markdown]
# This is the training loop from earlier weeks. `as_system` turns a model into a system that the metric can score.
#
# Before you run it: the learned table is trained at length 16. What does it score at length 32: 1.00, 0.53 or 0.08?

# %%
# CORE: train both versions and score them at both lengths.
baseline_scores = {}
for position in ["none", "learned"]:
    model = train(position, seed=0)
    s = accuracy(as_system(model), *test_short)
    l = accuracy(as_system(model), *test_long)
    baseline_scores[position] = (s, l)
    print(f"position = {position:8s} length 16: {s:.3f}   length 32: {l:.3f}")

# %% [markdown]
# The learned table scores 1.00 at length 16 and 0.53 at length 32. Without positions the model scores 0.31 and 0.24. It cannot tell "two back" from "five back".
#
# So there is **room**: a scheme that keeps its accuracy at length 32 would be easy to see. Now we look at every place of the long sequences.

# %%
# CORE: accuracy at each place of the long test.
with torch.no_grad():
    pred = model(test_long[0]).argmax(-1)
per_position = (pred == test_long[1]).float().mean(0)[BACK:].numpy()
places = np.arange(BACK + 1, LONG_LEN + 1)        # counted from 1
print("first place under 0.5:", places[per_position < 0.5][0])
print("mean over places 3 to 16:", round(float(per_position[:14].mean()), 2))

# %% [markdown]
# `per_position` holds one accuracy for each place that has an answer. The picture shows all of them.

# %%
# PICTURE: accuracy at each place.
draw_places(places, per_position, 1 / VOCAB, TRAIN_LEN)

# %% [markdown]
# The model is right at every place from 3 to 16. From place 17 it mostly falls to near chance. One exception is place 24, at about 0.49: an untrained row can fit by luck.
#
# This is one seed. More seeds come later in the project.
#
# **Now yours.** Replace these two scores with your own floor and simple method.

# %%
# CORE: is there room above your baseline? Replace these.
my_floor, my_simple, my_best_possible = 0.36, 0.79, 1.00
print(f"the simple method adds {my_simple - my_floor:.2f} to the floor")
print(f"room left above the simple method: {my_best_possible - my_simple:.2f}")

# %% [markdown]
# If the room is near 0, make your test harder. If the simple method is near the floor, check your data.

# %% [markdown]
# ## 5. When are you finished?
#
# "Done" is a list that a stranger can check with yes or no.
#
# | Not checkable | Checkable |
# |---|---|
# | The method works well. | Accuracy of three methods over 5 seeds, with intervals. |
# | The tool is fast. | The slowest 5% of requests take under 300 ms. |
# | The answers are good. | 34 of 40 held-out questions find the right passage. |
#
# A product sets a **threshold**, such as 34 of 40. A research project must not set one, because you do not control the truth. It sets the evidence: seeds, comparisons and intervals.
#
# Write the metric before the method. Freeze the test set on the same day.
#
# **Your turn:** "Rotary positions work better on long inputs." What is missing, so that another person can check it?
#
# <details><summary>Answer</summary>
#
# Which length, which measure, which comparison, and how many seeds.
#
# </details>
#
# **Keep this:** done is a list that a stranger can check with yes or no.
#
# **Now yours.** Replace these statements. A digit is a good sign, but it does not prove that a line is checkable.

# %%
# CORE: your definition of done (replace these), and a first check.
my_done = [
    "Accuracy of two methods over 5 seeds, with intervals.",
    "A figure of accuracy by input length, for lengths 16 and 32.",
    "One command rebuilds the table in under 5 minutes.",
]
for line in my_done:
    print("has a number" if re.search(r"\d", line) else "NO NUMBER   ", "|", line)

# %% [markdown]
# Ask for each line: could a stranger say yes or no? If not, rewrite it.

# %% [markdown]
# ## 6. What could go wrong?
#
# A **risk** is something that may happen and would hurt. Give each one a likelihood and an impact from 1 to 5. Multiply them to sort the list.
#
# Before you run it: you have two days. Which risk do you test first: the most interesting one, the top one, or all a little?

# %%
# CORE: five risks of Positions: text, likelihood, impact, action.
risks = [
    ("The task is too easy or too hard", 4, 5, "run chance and one model"),
    ("Seed noise hides the difference", 3, 4, "run one setting with 5 seeds"),
    ("A rotary bug looks like a result", 3, 5, "write the shift test first"),
    ("Runs take too long", 2, 3, "time one run today"),
    ("The write-up starts too late", 4, 4, "create the paper file this week"),
]
for text, likely, impact, action in sorted(risks, key=lambda r: -r[1] * r[2]):
    print(f"{likely * impact:3d}  {text}: {action}")

# %%
# PICTURE: the risks by likelihood and impact.
draw_risks(risks)

# %% [markdown]
# Test the top one first: run chance and one trained model. The list shows 20, 16, 15, 12 and 6.
#
# Prevent what is likely. Prepare for what is costly.
#
# A **stop criterion** has a day, a condition and a result for your plan. Write it now, because later you will be tired and attached to your work. Here the computer checks each condition from recorded numbers.

# %%
# CORE: what we know on day 5, and three criteria.
state = {"day": 5,
         "short_accuracy": baseline_scores["learned"][0],
         "long_accuracy": baseline_scores["learned"][1],
         "comparison_running": False}

stop_criteria = [
    (5, "the learned model does not solve the short task",
     lambda s: s["short_accuracy"] < 0.9,
     "make the task easier before touching models"),
    (5, "the long test is already solved by the baseline",
     lambda s: s["long_accuracy"] > 0.95, "test at four times the length"),
    (12, "the main comparison is not running",
     lambda s: not s["comparison_running"], "drop every should and could"),
]

# %% [markdown]
# Each criterion is a day, a text, a test and an action. `lambda s: ...` is a tiny function that returns True when the criterion applies.

# %%
# CORE: check the criteria on day 5, and again on day 12.
def review(state, criteria):
    for day, text, fires, action in criteria:
        if state["day"] < day:
            verdict = f"not due until day {day}"
        else:
            verdict = f"FIRES: {action}" if fires(state) else "clear"
        print(f"[day {day:2d}] {text:47s} {verdict}")

review(state, stop_criteria)
print("\nif the comparison is still missing on day 12:")
review({**state, "day": 12}, stop_criteria)

# %% [markdown]
# `{**state, "day": 12}` makes a copy of `state` with one change. The two stars put every entry of `state` into the new dictionary, and then `"day"` gets the value 12.
#
# On day 5 the first two checks are clear, so the project continues. On day 12 the third one fires. Then you drop every should and could, and that is the plan working.
#
# **Keep this:** test the biggest risk in the first two days. Write down today what will make you change course.
#
# **Now yours.** Replace these risks and add an action to each.

# %%
# CORE: your risks as (text, likelihood, impact, action). Replace these.
my_risks = [
    ("The task is too easy or too hard", 4, 4, "run chance and one model"),
    ("A bug looks like a result", 3, 4, "write one test first"),
    ("The write-up starts too late", 4, 3, "create the report file now"),
]
for text, likely, impact, action in sorted(my_risks, key=lambda r: -r[1] * r[2]):
    print(f"{likely * impact:3d}  {text}: {action}")

# %% [markdown]
# The top line is what you test in the first two days.

# %% [markdown]
# ## 7. What a delay does
#
# A **milestone** is something that you can show, not work that you did.
#
# 1. **Week 49:** plan written, test set frozen, baseline scored.
# 2. **Week 50:** the full pipeline runs and the main comparison has a first number.
# 3. **Week 51:** final numbers, the figure and a full draft.
# 4. **Week 52:** a stranger can rerun it.
#
# Put the eight must tasks on one line, with their likely hours. Before you run it: a task takes 6 hours longer. Does it matter if it is task 1 or task 7?

# %%
# CORE: the end of the month for four cases.
hours = [i.likely for i in musts]
cases = [("plan", 0, 0), ("task 1: +6 h", 1, 6),
         ("task 7: +6 h", 7, 6), ("task 7: +9 h", 7, 9)]
for name, task, extra in cases:
    end = sum(hours) + extra
    print(f"{name:13s} ends at {end} h, spare {BUDGET - end} h")

# %% [markdown]
# A negative spare time means too late. In the picture, the numbers 1 to 8 are the must tasks in list order.

# %%
# PICTURE: the four cases on one time line.
draw_slip(hours, cases, BUDGET)

# %% [markdown]
# Both delays of 6 hours end at 32 h. After task 1 you see the delay in week 49, and you can still cut. After task 7 you see it in week 51, when little is left to cut.
#
# With 9 extra hours the end is 35 h, one hour too late. Cutting the report would fix the date and remove the result. The largest delay that still fits is 8 hours.
#
# **Keep this:** put the uncertain work first. An early delay can still be repaired.
#
# **Now yours.** Find the largest delay that your own must tasks can take.

# %%
# CORE: your spare hours, with the likely values of your must tasks.
my_hours = [i.likely for i in my_items if i.priority == "must"]
print(f"planned {sum(my_hours)} h, largest delay that fits: {BUDGET - sum(my_hours)} h")

# %% [markdown]
# ## 8. One page
#
# All decisions are made. They fit on one page. If they do not, the project is too large.
#
# A `Plan` holds every line of the page. A missing line gives an error, so you cannot forget it.

# %%
# CORE: all fields of a one-page plan.
@dataclass
class Plan:
    title: str
    question: str
    why: str
    baseline: str
    method: str
    data: str
    metric: str
    done: list
    not_doing: list
    items: list
    milestones: list
    risks: list                   # (text, likelihood, impact, action)
    stop: list

# %% [markdown]
# Each line names one field and its type. `str` is text and `list` is a list.
#
# The function `render` turns a plan into a page. It refuses a plan with no number in "done", or with fewer than three cuts.

# %%
# CORE: turn a plan into a markdown page.
def render(p):
    assert 3 <= len(p.done) <= 5, "write 3 to 5 statements in the definition of done"
    assert any(re.search(r"\d", d) for d in p.done), "put a number into done"
    assert len(p.not_doing) >= 3, "cut at least three things"
    lines = [f"# {p.title}", ""]
    for label, text in [("Question or user need", p.question),
                        ("Why it matters", p.why),
                        ("Baseline", p.baseline), ("Method", p.method),
                        ("Data", p.data), ("Metric", p.metric)]:
        lines += [f"**{label}.** {text}", ""]
    for label, entries in [("Definition of done", p.done), ("Not doing", p.not_doing),
                           ("Milestones", p.milestones), ("Stop criteria", p.stop)]:
        lines += [f"**{label}**", ""] + [f"- {e}" for e in entries] + [""]
    lines += ["| Work item | Priority | a / m / b | Expected h |", "|---|---|---|---|"]
    lines += [f"| {i.name} | {i.priority} | {i.low:g} / {i.likely:g} / {i.high:g} "
              f"| {i.expected:.1f} |" for i in p.items]
    lines += ["", "| Risk | L x I | Action this week |", "|---|---|---|"]
    lines += [f"| {t} | {l * i} | {a} |"
              for t, l, i, a in sorted(p.risks, key=lambda r: -r[1] * r[2])]
    return "\n".join(lines)

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | three `assert` lines | stop with a message if the plan is weak |
# | the `for` loops | write each heading and its text |
# | the last part | writes the tables of tasks and risks |
#
# Now the Positions plan. "Not doing" is the most useful line: you decide it once, calmly.

# %%
# CORE: the Positions plan, filled from the numbers of this notebook.
none_s, none_l = baseline_scores["none"]
learn_s, learn_l = baseline_scores["learned"]
positions = Plan(
    title="Which position scheme survives sequences longer than training?",
    question="At twice the training length, does rotary encoding keep the accuracy "
             "that a learned position table loses?",
    why="Models are often asked to read more than they were trained on. "
        "The answer tells us whether the scheme or the training length is the limit "
        "in this small setting.",
    baseline=f"Chance {1 / VOCAB:.2f}. No positions {none_s:.2f} short, "
             f"{none_l:.2f} long. Learned table {learn_s:.2f} short, "
             f"{learn_l:.2f} long (one seed).",
    method="One causal attention layer (week 18) with a switch for the position "
           "scheme (week 19). Everything else is held fixed.",
    data=f"Generated recall task, {VOCAB} symbols. Two test sets of 400 sequences, "
         f"seeds 9001 and 9002, fingerprints {fingerprint(test_short[0])} "
         f"and {fingerprint(test_long[0])}.",
    metric="Accuracy over scored positions, from 0 to 1. Higher is better.",
    done=["Accuracy at lengths 16 and 32 for three schemes over 5 seeds, "
          "with 95% intervals.",
          "A figure of accuracy by position, with chance "
          "and the training length marked.",
          "A test that shifting all rotary positions leaves the attention scores "
          "unchanged.",
          "One command reproduces the table from a clean copy in under 5 minutes."],
    not_doing=["No natural-language data.", "No model with more than one layer.",
               "No claim about large models."],
    items=positions_items,
    milestones=["Week 49: this page, and baselines scored.",
                "Week 50: rotary in the same class, first comparison.",
                "Week 51: 5 seeds, figure, draft.",
                "Week 52: rerun from scratch, published."],
    risks=[("The task is too easy or too hard", 4, 5,
            "Done: baselines leave room at length 32."),
           ("Seed noise hides the difference", 3, 4,
            "Run learned positions with 5 seeds."),
           ("A rotary bug looks like a result", 3, 5, "Write the shift test first.")],
    stop=[f"Day {d}: if {t}, then {c}." for d, t, _, c in stop_criteria],
)
print(render(positions))

# %% [markdown]
# The page holds the question, the baseline scores, the cuts and the stop criteria. It keeps three risks. The late write-up scored 16 in section 6, so add it if you want four.
#
# Now the Handbook plan. It differs: it names a user, a threshold in "done" and a time limit.

# %%
# CORE: the tasks of the Handbook project.
handbook_items = [
    Item("Write 30 short documents", "must", 2, 3, 5),
    Item("40 questions with right passages", "must", 3, 4, 7),
    Item("Metric and frozen split", "must", 1, 2, 3),
    Item("Baseline: keyword search", "must", 1, 3, 4),
    Item("Chunking and BM25", "must", 2, 3, 6),
    Item("Answers with sources (mock model)", "must", 3, 4, 8),
    Item("Compare, study errors", "must", 2, 3, 5),
    Item("Design note and README", "must", 3, 5, 8),
    Item("Latency and cost table", "should", 1, 2, 4),
    Item("Small web page", "could", 3, 5, 12),
]

# %% [markdown]
# A **mock model** is a stand-in that returns a fixed kind of answer. BM25 (week 38) is a better way to rank by words.

# %%
# CORE: the Handbook plan.
floor_3 = hit_rate(floor_system, questions, 3)
keyword_3 = hit_rate(keyword_system, questions, 3)
hb = Plan(
    title="Handbook answers that show their source",
    question="Can a new colleague ask in their own words and be shown the right "
             "passage of the handbook?",
    why="People ask each other questions that the handbook answers. "
        "A wrong answer without a source is worse than none, because nobody checks it.",
    baseline=f"Fixed list: hit@3 {floor_3:.2f}. Keyword overlap: hit@3 "
             f"{keyword_3:.2f} on {len(questions)} pilot questions.",
    method="BM25 (week 38), then a matching step by meaning (week 37), "
           "then an answer step that must quote a passage id.",
    data="Handbook written for this project, no private text. "
         "40 test questions, held out before any tuning.",
    metric="Hit rate at 3 on held-out questions, and the share of answers whose "
           "cited passage exists.",
    done=["The right passage is in the top 3 for at least 34 of 40 held-out questions.",
          "Every answer cites a passage id that exists: 40 of 40.",
          "The slowest 5% of requests take under 300 ms on my laptop "
          "with the mock model.",
          "The design note states what the tool must not be used for."],
    not_doing=["No conversation memory.", "No user accounts.",
               "No file formats other than plain text."],
    items=handbook_items,
    milestones=["Week 49: pilot questions and baselines scored.",
                "Week 50: question in, cited answer out, on the command line.",
                "Week 51: held-out score, error analysis, design note.",
                "Week 52: a colleague has tried it."],
    risks=[("Questions copy the words of the passages", 4, 4,
            "Someone else writes ten questions."),
           ("The mock hides real problems", 3, 3,
            "State the limit in the design note."),
           ("Private text in the repository", 2, 5,
            "All documents are written for the project.")],
    stop=["Day 5: if keyword search reaches 95% on the pilot, "
          "then rewrite half of the questions.",
          "Day 12: if no cited answer comes out end to end, "
          "then drop every should and could."],
)
print(render(hb))

# %% [markdown]
# The baseline line holds the two scores from section 4: 0.36 and 0.79.

# %%
# CORE: do the Handbook must tasks fit?
hb_totals = simulate([i for i in handbook_items if i.priority == "must"])
print(f"chance to fit into {BUDGET} h: {(hb_totals <= BUDGET).mean():.0%}")

# %% [markdown]
# The must tasks of Handbook fit in 96% of the imagined months. Its plan has more spare time than Positions.
#
# **Keep this:** decide once what you will not do. Otherwise you decide it every tired evening.
#
# **Now yours.** Replace every text. The cell uses your tasks and risks from sections 3 and 6, so copy the printed page into your project.

# %%
# CORE: your own plan. Replace every text.
my_plan = Plan(
    title="Replace: a title that a reader would search for",
    question="Replace: one question, without the word 'and'?",
    why="Replace: two sentences. Who would act differently?",
    baseline="Replace: the floor and the simple method, with their scores.",
    method="Replace: three sentences and the weeks they build on.",
    data="Replace: where it comes from, how much, how you froze the test set.",
    metric="Replace: the function, its unit, and which direction is good.",
    done=my_done,
    not_doing=["Replace: cut 1.", "Replace: cut 2.", "Replace: cut 3."],
    items=my_items,
    milestones=["Week 49: replace.", "Week 50: replace.",
                "Week 51: replace.", "Week 52: replace."],
    risks=my_risks,
    stop=["Day 5: if replace, then replace.", "Day 12: if replace, then replace."],
)
print(render(my_plan))

# %% [markdown]
# Show your page to one other person. Ask: "How will you know in four weeks if I succeeded?" If their answer differs from yours, rewrite "done".
#
# ## On your own machine
#
# Put the plan into the project folder as its first file. This layout has worked through the whole course.
#
# ```text
# my-capstone/
#   PLAN.md            the page you printed
#   README.md          how to run it, one command
#   src/               code you import
#   tests/             the checks, with tests of the metric
#   data/              small, generated or written by you
#   runs/              one folder per run: config, log, result (week 50)
#   report/            the paper or the design note (week 51)
# ```
#
# ```bash
# git init my-capstone
# cd my-capstone
# git add PLAN.md
# git commit -m "Plan, baseline scores and stop criteria"
# ```
#
# The first commit records what you promised before you knew the result.
#
# ## Recap
#
# - The metric and the frozen test set existed before any model.
# - The floor checks the metric, and the simple method gives the result its meaning.
# - Three estimates and a simulation give a chance that you can act on.
# - Stop criteria use recorded numbers.
# - The whole plan fits on one page, with the things you will not do.
#
# Next: the practice notebook, with exercises for your own plan.
