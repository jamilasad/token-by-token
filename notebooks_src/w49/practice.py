# %% [markdown]
# # Week 49 · Practice: scope and plan
#
# Seven exercises. The first three build planning tools, the next two build a metric and baselines for a scaffold you choose, and the last two are about your own project.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import math
import random
import re
from collections import Counter, defaultdict

import numpy as np

# %% [markdown]
# ## Exercise 1 · Three numbers per task
#
# Write `expected(a, m, b)` and `spread(a, m, b)` for a triangular distribution with optimistic value `a`, likely value `m` and pessimistic value `b`:
#
# $$\text{expected} = \frac{a+m+b}{3} \qquad \text{spread} = \sqrt{\frac{a^2+m^2+b^2-am-ab-mb}{18}}$$

# %%
def expected(a, m, b):
    ### BEGIN SOLUTION
    return (a + m + b) / 3
    ### END SOLUTION

def spread(a, m, b):
    ### BEGIN SOLUTION
    return math.sqrt((a*a + m*m + b*b - a*m - a*b - m*b) / 18)
    ### END SOLUTION

# %%
assert np.isclose(expected(2, 3, 8), 13 / 3), "expected(2, 3, 8) should be 13/3"
assert np.isclose(spread(4, 4, 4), 0.0), "a task with one possible duration has no spread"
draws = np.random.default_rng(0).triangular(1, 2, 9, size=200_000)
assert abs(expected(1, 2, 9) - draws.mean()) < 0.02, "expected does not match simulated durations"
assert abs(spread(1, 2, 9) - draws.std()) < 0.02, "spread does not match simulated durations: did you take the square root?"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Cut to the budget
#
# Write `admit(items, budget)`. Go through all the musts in the order given, then the shoulds, then the coulds. Admit an item if
#
# - everything it needs has already been admitted, and
# - its hours still fit into what is left of the budget.
#
# An item that does not fit is skipped, and a later, smaller item may still fit. Return the list of admitted names in the order you admitted them.
#
# <details><summary>Hint</summary>
#
# Loop over the three priorities on the outside and over the items on the inside. Keep a running total of used hours and a list of names. `all(n in admitted for n in item["needs"])` tests the dependencies.
#
# </details>

# %%
items = [
    {"name": "data", "priority": "must", "hours": 4, "needs": []},
    {"name": "metric", "priority": "must", "hours": 2, "needs": ["data"]},
    {"name": "baseline", "priority": "must", "hours": 3, "needs": ["metric"]},
    {"name": "web page", "priority": "could", "hours": 5, "needs": ["method"]},
    {"name": "method", "priority": "must", "hours": 6, "needs": ["baseline"]},
    {"name": "second method", "priority": "should", "hours": 7, "needs": ["baseline"]},
    {"name": "more seeds", "priority": "should", "hours": 3, "needs": ["method"]},
    {"name": "report", "priority": "must", "hours": 7, "needs": ["method"]},
]

def admit(items, budget):
    ### BEGIN SOLUTION
    admitted, used = [], 0
    for priority in ("must", "should", "could"):
        for item in items:
            if item["priority"] != priority:
                continue
            ready = all(n in admitted for n in item["needs"])
            if ready and used + item["hours"] <= budget:
                admitted.append(item["name"])
                used += item["hours"]
    return admitted
    ### END SOLUTION

# %%
musts = ["data", "metric", "baseline", "method", "report"]
assert admit(items, 22) == musts, "22 hours should hold exactly the five musts"
assert admit(items, 26) == musts + ["more seeds"], "with 26 hours the 7-hour item does not fit, but the 3-hour one does"
assert admit(items, 100)[-1] == "web page", "coulds come last, even when they are listed early"
assert "report" not in admit(items, 14) and "method" not in admit(items, 14), "with 14 hours the method does not fit, so nothing that needs it may enter"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The critical path
#
# Write `critical_path(items)`. It returns `(hours, names)`: the length of the longest chain of dependent items, and the names on it from first to last. An item's chain is its own hours plus the longest chain among the items it needs.
#
# <details><summary>Hint</summary>
#
# Write a helper that returns the best `(hours, names)` ending at one item, and let it call itself for each item in `needs`. With no needs, the chain is the item alone. The answer is the maximum over all items.
#
# </details>

# %%
def critical_path(items):
    ### BEGIN SOLUTION
    by_name = {i["name"]: i for i in items}

    def chain(name):
        item = by_name[name]
        before = max((chain(n) for n in item["needs"]), default=(0, []), key=lambda c: c[0])
        return before[0] + item["hours"], before[1] + [name]

    return max((chain(i["name"]) for i in items), key=lambda c: c[0])
    ### END SOLUTION

# %%
hours, path = critical_path(items)
assert hours == 22, f"the longest chain is 22 hours, got {hours}"
assert path == ["data", "metric", "baseline", "method", "report"], f"unexpected chain {path}"
side = items + [{"name": "long but free", "priority": "could", "hours": 20, "needs": []}]
assert critical_path(side)[0] == 22, "a long item that nothing depends on is shorter than the chain"
print("✓ Exercise 3   critical path:", " -> ".join(path))

# %% [markdown]
# ## Exercise 4 · A metric that does not know what it is scoring
#
# Choose a scaffold for the next two exercises. Both have the same shape: a list of training cases and a list of frozen test cases, each a pair `(input, right_answer)`.
#
# - `"research"`: predict the next symbol of a sequence produced by a hidden rule.
# - `"industry"`: sort support tickets into three queues.
#
# Set `CHOICE`, run the cell, and look at the cases.

# %%
CHOICE = "industry"          # or "research"

def research_cases(n, rng):
    """Symbols follow a cycle a->c->b->d->a most of the time, otherwise they jump at random."""
    follow = {"a": "c", "c": "b", "b": "d", "d": "a"}
    step = lambda s: follow[s] if rng.random() < 0.7 else rng.choice("aaabcd")
    cases = []
    for _ in range(n):
        seq = [rng.choice("abcd")]
        for _ in range(6):
            seq.append(step(seq[-1]))
        cases.append(("".join(seq[:-1]), seq[-1]))
    return cases

def industry_cases(n, rng):
    parts = {
        "billing": ["I was charged twice", "the invoice shows the wrong amount", "please refund my payment", "why did the price go up on my bill"],
        "access": ["I cannot log in", "my password does not work", "the reset link never arrives", "my account is locked"],
        "bug": ["the app crashes when I open a file", "the export button does nothing", "the page shows an error", "the chart is blank after the update"],
    }
    openers = ["Hello,", "Hi there,", "Urgent:", "Good morning,", "Again:"]
    closers = ["Thank you.", "Please help.", "This is the second time.", "I need this today."]
    cases = []
    for _ in range(n):
        queue = rng.choice(["billing", "billing", "access", "bug"])
        cases.append((f"{rng.choice(openers)} {rng.choice(parts[queue])}. {rng.choice(closers)}", queue))
    return cases

def load(choice):
    make = {"research": research_cases, "industry": industry_cases}[choice]
    rng = random.Random(49)
    return make(300, rng), make(200, rng)

train_cases, test_cases = load(CHOICE)
for case in test_cases[:4]:
    print(case)

# %% [markdown]
# Write `score(system, cases)`. `system` is a function from an input to an answer. Return a pair:
#
# 1. the share of cases answered correctly, $p$,
# 2. the half-width of a 95% interval, $1.96\sqrt{p(1-p)/n}$, as in week 27.
#
# <details><summary>Hint</summary>
#
# `sum(system(x) == y for x, y in cases)` counts the right answers, because `True` counts as 1.
#
# </details>

# %%
def score(system, cases):
    ### BEGIN SOLUTION
    n = len(cases)
    p = sum(system(x) == y for x, y in cases) / n
    return p, 1.96 * math.sqrt(p * (1 - p) / n)
    ### END SOLUTION

# %%
toy = [("x", 1), ("y", 2), ("z", 1), ("w", 1)]
p, half = score(lambda x: 1, toy)
assert np.isclose(p, 0.75), f"three of four are right, got {p}"
assert np.isclose(half, 1.96 * math.sqrt(0.75 * 0.25 / 4)), "check the interval formula"
assert score(lambda x: "not an answer", test_cases) == (0.0, 0.0), "a system that is never right should score 0"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Two baselines
#
# Write two functions that take the **training** cases and return a system.
#
# - `floor_baseline(train_cases)`: always answers with the most common right answer in the training cases.
# - `simple_baseline(train_cases)`: something a sensible person would try first. For `"research"`, count which symbol follows each symbol (the bigram table of week 12) and predict the most common follower of the last symbol. For `"industry"`, count how often each word occurs in each queue and let the words of a ticket vote.
#
# You only need the simple baseline for your choice. The check asks that it beats the floor by a clear margin on the test cases.
#
# <details><summary>Hint</summary>
#
# `Counter(answer for _, answer in train_cases).most_common(1)[0][0]` is the most common answer. For the votes, build a dictionary from each word to a `Counter` of queues, and let each word vote with the **share** of its occurrences in each queue, so that frequent filler words do not decide.
#
# </details>

# %%
def floor_baseline(train_cases):
    ### BEGIN SOLUTION
    common = Counter(answer for _, answer in train_cases).most_common(1)[0][0]
    return lambda x: common
    ### END SOLUTION

def simple_baseline(train_cases):
    ### BEGIN SOLUTION
    fallback = Counter(answer for _, answer in train_cases).most_common(1)[0][0]
    table = defaultdict(Counter)
    if CHOICE == "research":
        for seq, answer in train_cases:
            for a, b in zip(seq, seq[1:] + answer):
                table[a][b] += 1
        return lambda seq: table[seq[-1]].most_common(1)[0][0] if table[seq[-1]] else fallback

    tokens = lambda text: re.findall(r"[a-z]+", text.lower())
    for text, answer in train_cases:
        for w in set(tokens(text)):
            table[w][answer] += 1

    def vote(text):
        votes = Counter()
        for w in set(tokens(text)):
            total = sum(table[w].values())
            for queue, count in table[w].items():
                votes[queue] += (count / total) ** 2
        return votes.most_common(1)[0][0] if votes else fallback

    return vote
    ### END SOLUTION

# %%
floor, floor_half = score(floor_baseline(train_cases), test_cases)
simple, simple_half = score(simple_baseline(train_cases), test_cases)
majority = Counter(a for _, a in test_cases).most_common(1)[0][1] / len(test_cases)
print(f"floor  {floor:.3f} ± {floor_half:.3f}")
print(f"simple {simple:.3f} ± {simple_half:.3f}")
assert floor <= majority + 1e-9, "a constant answer cannot beat the majority share of the test set: are you looking at the input?"
assert simple > floor + 0.2, "the simple baseline should beat the floor by more than 20 points"
print("✓ Exercise 5")

# %% [markdown]
# Look at the simple score and ask the planner's question: is there room above it? In the research scaffold the hidden rule is random about a third of the time, so no method can reach 1.0. In the industry scaffold the tickets are built from twelve sentences, and a word count may already solve the task. In that case the right reaction is to collect harder tickets, not to start on a transformer.
#
# ## Exercise 6 · Stop criteria as code
#
# Write `review(state)`. It returns a list with the consequences (strings) that apply, in this order:
#
# 1. From day 5 on, if `state["simple"] > 0.95`: `"make the test harder"`.
# 2. From day 5 on, if `state["simple"] - state["floor"] < 0.05`: `"check the data for a missing signal"`.
# 3. From day 12 on, if `state["end_to_end"]` is false: `"drop every should and could"`.
# 4. On any day, if `state["hours_used"] > state["hours_planned"] * 1.25`: `"re-estimate the remaining work"`.

# %%
def review(state):
    ### BEGIN SOLUTION
    out = []
    if state["day"] >= 5 and state["simple"] > 0.95:
        out.append("make the test harder")
    if state["day"] >= 5 and state["simple"] - state["floor"] < 0.05:
        out.append("check the data for a missing signal")
    if state["day"] >= 12 and not state["end_to_end"]:
        out.append("drop every should and could")
    if state["hours_used"] > state["hours_planned"] * 1.25:
        out.append("re-estimate the remaining work")
    return out
    ### END SOLUTION

# %%
base = {"day": 3, "simple": 0.99, "floor": 0.5, "end_to_end": False, "hours_used": 10, "hours_planned": 10}
assert review(base) == [], "on day 3 nothing is due yet and the hours are on plan"
assert review({**base, "day": 5}) == ["make the test harder"], "a simple baseline at 0.99 on day 5 should fire the first criterion"
assert review({**base, "day": 6, "simple": 0.52}) == ["check the data for a missing signal"], "a baseline at the floor should fire the second"
assert review({**base, "day": 12, "simple": 0.7, "hours_used": 30, "hours_planned": 20}) == ["drop every should and could", "re-estimate the remaining work"], "two criteria should fire, in order"
print("✓ Exercise 6")
print("Your scaffold on day 5:", review({"day": 5, "simple": simple, "floor": floor, "end_to_end": False, "hours_used": 9, "hours_planned": 10}) or "all clear")

# %% [markdown]
# ## Exercise 7 · Your own plan
#
# Fill in the dictionary for the project you will really do. The check cannot judge whether the idea is good. It can tell you whether the plan is **checkable**: a question without "and", numbers in the definition of done, three cuts, and musts that fit into 34 hours by expected value with 10% to spare.
#
# Use exactly these keys. In `items`, each entry is `name: (priority, a, m, b)`, and one item must cover the writing.
#
# ```python
# plan = {
#     "question": "...?",
#     "baseline": "...",
#     "done": ["...", "...", "..."],
#     "not_doing": ["...", "...", "..."],
#     "items": {"first item": ("must", 1, 2, 4), "write the report": ("must", 3, 5, 9)},
#     "stop": ["Day 5: if ..., then ...", "Day 12: if ..., then ..."],
# }
# ```
#
# The solutions notebook shows one filled-in example.

# %%
### BEGIN SOLUTION
plan = {
    "question": "Can a small classifier replace an expensive model call for sorting support tickets?",
    "baseline": "Majority queue, then a word-vote classifier.",
    "done": [
        "Macro F1 on 200 held-out tickets for the floor, the word vote, the student and the teacher, with 95% intervals.",
        "Cost per 1,000 tickets and the slowest 5% response time for student and teacher.",
        "20 failures of the student sorted into at most 5 categories.",
    ],
    "not_doing": ["No web page.", "No languages other than English.", "No retraining on live traffic."],
    "items": {
        "generate and label tickets": ("must", 2, 4, 7),
        "metric and frozen test set": ("must", 1, 2, 3),
        "baselines": ("must", 1, 2, 4),
        "teacher labels": ("must", 1, 2, 4),
        "train the student": ("must", 3, 5, 9),
        "evaluation and error analysis": ("must", 2, 4, 6),
        "report and README": ("must", 4, 6, 9),
        "send unsure tickets to a person": ("should", 2, 4, 8),
    },
    "stop": ["Day 5: if the word vote reaches 0.95, then write harder tickets.", "Day 12: if no student is trained, then drop every should."],
}
### END SOLUTION

# %%
def check_plan(plan):
    assert plan["question"].strip().endswith("?"), "write the question as a question"
    assert " and " not in plan["question"].lower(), "the question contains 'and': is it two projects?"
    assert 3 <= len(plan["done"]) <= 5, "3 to 5 statements in the definition of done"
    assert sum(bool(re.search(r"\d", d)) for d in plan["done"]) >= 2, "at least two statements in the definition of done need a number"
    assert len(plan["not_doing"]) >= 3, "cut at least three things"
    assert all(re.search(r"\d", s) and " if " in s.lower() for s in plan["stop"]) and len(plan["stop"]) >= 2, "each stop criterion needs a day and a condition"
    must = [(a, m, b) for p, a, m, b in plan["items"].values() if p == "must"]
    assert all(a <= m <= b for _, a, m, b in plan["items"].values()), "each estimate needs a <= m <= b"
    assert any("report" in name or "write" in name or "paper" in name for name in plan["items"]), "where are the hours for writing it up?"
    hours = sum(expected(*t) for t in must)
    assert hours <= 34 * 0.9, f"the musts need {hours:.1f} expected hours: cut until they fit into 30.6"
    return hours, math.sqrt(sum(spread(*t) ** 2 for t in must))

hours, sd = check_plan(plan)
print(f"musts: {hours:.1f} expected hours, spread {sd:.1f} h, leaving {34 - hours:.1f} h of buffer")
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Your simulation says there is an 82% chance of finishing on time. Name two reasons why the true chance is probably lower.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The simulation treats the tasks as independent, but illness, a busy week or a misunderstanding of the problem slows all of them together, which makes bad months worse. It also contains only the tasks you thought of. Forgotten tasks add hours, and they never subtract any. The pessimistic values are a third suspect: most people choose them too low.
# <!-- END SOLUTION -->
#
# **B.** A friend plans a research capstone whose definition of done is "show that my new attention variant is better than standard attention". What is wrong with it, and how would you rewrite it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The friend does not control whether the variant is better. If it is not, the project can never be done, and the pressure to keep trying settings until it wins is strong. A better version fixes the evidence: "validation loss of both variants at equal parameter count, tuned with the same number of runs, over 5 seeds, with intervals". Then either outcome finishes the project.
# <!-- END SOLUTION -->
#
# **C.** Why is it useful that the function which scores the baseline is exactly the function that will score your final system?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** A difference between two numbers means something only if everything except the system is the same: the cases, the way answers are compared, the rounding. One shared function guarantees that. It also means the evaluation code has been running since week 49, so its bugs are found early and not on the last day.
# <!-- END SOLUTION -->
