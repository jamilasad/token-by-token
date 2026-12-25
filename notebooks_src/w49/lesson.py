# %% [markdown]
# # Week 49 · Capstone I: scope and plan
#
# This notebook turns the lesson into two finished plans, one for each path, with numbers behind them.
#
# **How to use it.** Read it once with your own project in mind. Before each code cell, guess the output. At the end, copy the parts you need and replace the example project with yours.
#
# **What we build**
#
# 1. A plan as data, printed as a one-page markdown document
# 2. The research example **Positions**: a task, a metric, a frozen test set and baselines that really run
# 3. The industry example **Handbook**: documents, questions, a metric and baselines that really run
# 4. Three-point estimates turned into the chance of finishing on time
# 5. Stop criteria written as code
#
# Everything runs on a laptop CPU in well under a minute.

# %%
import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(2)

# %% [markdown]
# ## 1. A plan is a small data structure
#
# If the plan lives in your head, it changes while you are not looking. We store it as a Python object, so that a missing section is an error and not an oversight. A `dataclass` is a class whose job is to hold named fields.

# %%
@dataclass
class Item:
    name: str
    priority: str                 # "must", "should" or "could"
    low: float                    # optimistic hours
    likely: float                 # most likely hours
    high: float                   # pessimistic hours
    needs: list = field(default_factory=list)   # names of items that must be finished first

    @property
    def expected(self):
        """Mean of a triangular distribution."""
        return (self.low + self.likely + self.high) / 3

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
    risks: list                   # (text, likelihood 1-5, impact 1-5, action)
    stop: list

print("expected hours for a 2 / 3 / 8 estimate:", round(Item("demo", "must", 2, 3, 8).expected, 2))

# %% [markdown]
# The likely value was 3 hours and the expected value is 4.33. Remember that gap. It returns in section 4 multiplied by the number of tasks.
#
# ## 2. Research example: Positions
#
# > When a model is tested on sequences twice as long as those it was trained on, which way of encoding position still works?
#
# Week 19 gives a reason to expect a difference. A **learned position table** has one row per position, and rows beyond the training length have never received a gradient. **Rotary** positions depend only on the distance between two tokens, and the distances we need were all seen in training.
#
# Before any of that we need a task. It has to depend on position, be cheap to train, and have a known right answer.
#
# **Task: recall.** The model reads random symbols. At every position it must output the symbol it saw **two positions earlier**.

# %%
VOCAB = 12          # number of different symbols
BACK = 2            # how far back the answer lies
TRAIN_LEN = 16
LONG_LEN = 32       # twice the training length

def make_batch(n, length, gen):
    """x: random symbols. y: the symbol two steps earlier, or -100 (ignored) where there is none."""
    x = torch.randint(0, VOCAB, (n, length), generator=gen)
    y = torch.full_like(x, -100)
    y[:, BACK:] = x[:, :-BACK]
    return x, y

x, y = make_batch(1, 8, torch.Generator().manual_seed(0))
print("x:", x[0].tolist())
print("y:", y[0].tolist())

# %% [markdown]
# Check it by eye: each entry of `y` is the entry of `x` two places to the left. The value -100 is the one PyTorch's cross-entropy skips by default.
#
# ### The metric, before any model
#
# The metric is a function that accepts **any** system. It must not know which one it is scoring.

# %%
def accuracy(system, x, y):
    """Share of scored positions where the predicted symbol is right. `system` maps x to predictions."""
    with torch.no_grad():
        pred = system(x)
    scored = y != -100
    return (pred[scored] == y[scored]).float().mean().item()

# %% [markdown]
# ### The test set, frozen on day one
#
# We make the test data once, with its own seed, and never touch it while building. A short fingerprint of the data goes into the plan, so that a silent change later on is noticed.

# %%
def frozen_test(length, seed):
    return make_batch(400, length, torch.Generator().manual_seed(seed))

def fingerprint(t):
    """A small number that changes when any entry changes."""
    weights = torch.arange(1, t.numel() + 1) % 9973
    return int((t.flatten() * weights).sum() % 1_000_003)

test_short = frozen_test(TRAIN_LEN, seed=9001)
test_long = frozen_test(LONG_LEN, seed=9002)
print("short test:", tuple(test_short[0].shape), "fingerprint", fingerprint(test_short[0]))
print("long test: ", tuple(test_long[0].shape), "fingerprint", fingerprint(test_long[0]))

# %% [markdown]
# ### The floor: no intelligence at all
#
# Chance is one over the number of symbols. We also try "repeat the current symbol", which should do no better, because the symbols are independent. If it did better, the task would have a leak.

# %%
floor_gen = torch.Generator().manual_seed(5)
guess = lambda x: torch.randint(0, VOCAB, x.shape, generator=floor_gen)
repeat_current = lambda x: x

print(f"theory, chance       {1 / VOCAB:.3f}")
print(f"random guess         {accuracy(guess, *test_long):.3f}")
print(f"repeat current token {accuracy(repeat_current, *test_long):.3f}")

# %% [markdown]
# ### The simple method: one attention layer
#
# Two baselines come from the same small model: one with **no** position information, one with a **learned** position table. In week 50 the rotary version will be a third option in the same class, trained by the same function. That is what "one line changes" means.

# %%
class TinyAttention(nn.Module):
    """One causal self-attention layer with a residual connection and a readout."""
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

def train(position, seed, steps=700, batch=64):
    torch.manual_seed(seed)
    model = TinyAttention(position)
    gen = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(steps):
        xb, yb = make_batch(batch, TRAIN_LEN, gen)
        loss = F.cross_entropy(model(xb).flatten(0, 1), yb.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()

as_system = lambda model: (lambda x: model(x).argmax(-1))

# %%
baseline_scores = {}
for position in ["none", "learned"]:
    model = train(position, seed=0)
    baseline_scores[position] = (accuracy(as_system(model), *test_short), accuracy(as_system(model), *test_long))
    print(f"position = {position:8s} length {TRAIN_LEN}: {baseline_scores[position][0]:.3f}    length {LONG_LEN}: {baseline_scores[position][1]:.3f}")

# %% [markdown]
# Read the table like a planner.
#
# - Without positions the model cannot tell "two back" from "five back". It stays far below the learned table, although above chance, because the answer is at least somewhere among the symbols it can see.
# - With learned positions the short task is solved. At double length the score falls sharply, because half of the positions point to rows that were never trained.
#
# So there is **room**: a scheme that keeps its accuracy at length 32 would show up clearly. If both baselines had scored the same at both lengths, we would have learned today, and not in week 51, that the task cannot answer the question.
#
# ### Where exactly does it fail?
#
# One more look before planning. Accuracy at each position of the long sequences:

# %%
with torch.no_grad():
    pred = model(test_long[0]).argmax(-1)
per_position = (pred == test_long[1]).float().mean(0)[BACK:].numpy()

fig, ax = plt.subplots(figsize=(6.4, 3.3))
ax.plot(range(BACK, LONG_LEN), per_position, "o-", ms=3.5, color="#2747D4", label="learned positions")
ax.axhline(1 / VOCAB, color="#999999", ls=":", label="chance")
ax.axvline(TRAIN_LEN - 0.5, color="#B3261E", ls="--", lw=1, label="end of training length")
ax.set_xlabel("position in the sequence"); ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
ax.set_title("The baseline fails where its position table was never trained"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# The failure sits where the theory says it should. That is a good sign for the project and a good first figure for the write-up.
#
# ## 3. Industry example: Handbook
#
# > A new colleague asks a question about the handbook and gets the right passage, with its source.
#
# The data comes first again. Everything is written by us, so nothing private can leak into the repository. A real version would use about 30 passages. Twelve are enough to show the method.

# %%
handbook = {
    "leave-1": "Full-time staff receive 25 days of paid leave each year. Unused days expire at the end of March.",
    "leave-2": "Parents may take 16 weeks of paid time off after the birth or adoption of a child.",
    "sick-1": "If you are ill, tell your manager before 9 in the morning. A doctor's note is needed after three days.",
    "travel-1": "Book trains through the travel desk. First class is allowed for journeys longer than four hours.",
    "travel-2": "Hotel costs are refunded up to 140 euros per night when you send the receipt within 30 days.",
    "laptop-1": "Report a lost or stolen laptop to the security team within one hour, day or night.",
    "laptop-2": "Laptops are replaced every four years. Ask the service desk for an earlier swap if yours is broken.",
    "access-1": "Passwords must have at least 14 characters. Use the password manager for shared accounts.",
    "access-2": "Visitors need a badge from the front desk and must be accompanied at all times.",
    "pay-1": "Salaries are paid on the 25th. If that is a weekend, payment arrives on the Friday before.",
    "pay-2": "Overtime is paid at one and a half times the normal rate after approval by your manager.",
    "remote-1": "You may work from home up to three days a week. Agree on the days with your team.",
}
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
# Several of the questions deliberately avoid the words of the passage ("baby" for "birth", "computer" for "laptop"). If every question copied its passage, keyword search would look perfect and the project would be over before it began.
#
# ### Metric and baselines
#
# The metric is the **hit rate at k**: the share of questions whose right passage is among the first `k` results (week 37 called this recall@k when there is one right answer). The floor returns the same passages for every question. The simple method ranks passages by the number of words they share with the question.

# %%
STOP = set("a an the of to is are be do does i you my your we it in on at for and or if can may how what when who with up by from that this must need not have has".split())

def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

ids = list(handbook)

def floor_system(question):
    return ids                                   # same order every time

def keyword_system(question):
    q = set(words(question))
    overlap = {i: len(q & set(words(handbook[i]))) for i in ids}
    return sorted(ids, key=lambda i: -overlap[i])   # ties keep the handbook order

def hit_rate(system, questions, k):
    return sum(right in system(q)[:k] for q, right in questions) / len(questions)

for name, system in [("floor", floor_system), ("keyword", keyword_system)]:
    print(f"{name:8s} hit@1 = {hit_rate(system, questions, 1):.2f}   hit@3 = {hit_rate(system, questions, 3):.2f}")

# %% [markdown]
# Now look at the misses. A list of failures is worth more at this stage than another decimal place.

# %%
for q, right in questions:
    top = keyword_system(q)[:3]
    if right not in top:
        shared = set(words(q)) & set(words(handbook[right]))
        print(f"MISS  {q}\n      wanted {right}, got {top}, words shared with the right passage: {sorted(shared) or 'none'}")

# %% [markdown]
# Every miss has the same cause: the question and the right passage share no useful word. That tells you what to build in week 50 (matching by meaning, week 37) and what will not help (a better prompt).
#
# ## 4. Will it fit? From three estimates to a probability
#
# Here are the must items of the Positions project with three estimates each. All the numbers are examples. Yours come from you.

# %%
positions_items = [
    Item("Task generator and tests", "must", 1, 2, 4),
    Item("Metric and frozen test set", "must", 1, 2, 3, ["Task generator and tests"]),
    Item("Baselines: chance, no positions", "must", 2, 3, 5, ["Metric and frozen test set"]),
    Item("Learned positions, trained", "must", 2, 3, 6, ["Baselines: chance, no positions"]),
    Item("Rotary positions, tested", "must", 2, 4, 10, ["Baselines: chance, no positions"]),
    Item("Main comparison, 3 seeds", "must", 2, 3, 7, ["Learned positions, trained", "Rotary positions, tested"]),
    Item("Figure and 2-page paper", "must", 4, 6, 11, ["Main comparison, 3 seeds"]),
    Item("README, rerun from scratch", "must", 2, 3, 6, ["Figure and 2-page paper"]),
    Item("5 seeds and intervals", "should", 1, 2, 4, ["Main comparison, 3 seeds"]),
    Item("Add ALiBi", "should", 2, 4, 9, ["Baselines: chance, no positions"]),
    Item("Several training lengths", "could", 3, 5, 9, ["Main comparison, 3 seeds"]),
]
musts = [i for i in positions_items if i.priority == "must"]
print("sum of likely hours  :", sum(i.likely for i in musts))
print("sum of expected hours:", round(sum(i.expected for i in musts), 1))
print("budget               : 34")

# %% [markdown]
# The likely values add up to 26 hours, a comfortable eight below the budget. The expected values add up to about 31. Most of the comfort was an illusion created by ignoring bad days.
#
# A single sum hides the spread, so we simulate. **Monte Carlo** means: draw a random duration for every item, add them up, and repeat many times. The share of repetitions under 34 hours estimates the chance of finishing on time.

# %%
BUDGET = 34

def simulate(items, trials=20000, seed=0):
    """Total hours in each of many imagined months."""
    rng = np.random.default_rng(seed)
    draws = np.stack([rng.triangular(i.low, i.likely, i.high, size=trials) for i in items])
    return draws.sum(axis=0)

totals = simulate(musts)
print(f"simulated mean {totals.mean():.1f} h, spread (std) {totals.std():.1f} h")
print(f"chance of finishing within {BUDGET} h: {(totals <= BUDGET).mean():.0%}")
print(f"nine months out of ten end below {np.quantile(totals, 0.9):.1f} h")

# %%
plus_should = simulate([i for i in positions_items if i.priority in ("must", "should")])
fig, ax = plt.subplots(figsize=(6.6, 3.5))
bins = np.linspace(20, 52, 60)
ax.hist(totals, bins=bins, color="#17694A", alpha=0.75, label=f"must only: {(totals <= BUDGET).mean():.0%} on time")
ax.hist(plus_should, bins=bins, color="#C77700", alpha=0.6, label=f"must and should: {(plus_should <= BUDGET).mean():.0%} on time")
ax.axvline(BUDGET, color="#B3261E", lw=2, label="budget, 34 h")
ax.set_xlabel("total hours"); ax.set_ylabel("simulated months"); ax.set_title("What two optional items do to the odds"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# The must list alone is likely to fit. Adding both optional items turns a good bet into a poor one. That is the argument for cutting, in one picture.
#
# ### An honest warning about this simulation
#
# It assumes that the durations are **independent**. In a real month they are not: if you are ill, every task is late. Let us add a shared factor that stretches or shrinks the whole month, and see how the answer changes.

# %%
rng = np.random.default_rng(1)
for shared in [0.0, 0.1, 0.2, 0.3]:
    month = np.exp(rng.normal(0, shared, size=totals.size))     # 1.0 is a normal month
    t = totals * month
    print(f"shared spread {shared:.1f}:  chance on time {(t <= BUDGET).mean():.0%}   90% of months end below {np.quantile(t, 0.9):.1f} h")

# %% [markdown]
# The average month barely moves, but the bad months get worse, so you need more buffer than independent tasks suggest. Treat the first percentage as an upper limit on your optimism.
#
# ### Which item deserves attention first?
#
# The item that adds most to the uncertainty, not the longest one. For a triangular distribution the variance is $(a^2 + m^2 + b^2 - am - ab - mb)/18$, and variances of independent items add up.

# %%
def variance(i):
    a, m, b = i.low, i.likely, i.high
    return (a*a + m*m + b*b - a*m - a*b - m*b) / 18

total_var = sum(variance(i) for i in musts)
print(f"spread from the formula: {math.sqrt(total_var):.2f} h   (simulation gave {totals.std():.2f} h)")
for i in sorted(musts, key=variance, reverse=True)[:4]:
    print(f"{variance(i) / total_var:5.0%}  {i.name}")

# %% [markdown]
# The formula and the simulation agree, which is a check on both. "Rotary positions, tested" carries the largest share. So spend two hours on it **this week**, as a trial, and replace its estimate with a better one.
#
# ## 5. Stop criteria that a computer can check
#
# A criterion has a day, a condition and a consequence. If the condition is a function of recorded numbers, you cannot argue with it on a tired evening.

# %%
state = {
    "day": 5,
    "short_accuracy_learned": baseline_scores["learned"][0],
    "long_accuracy_learned": baseline_scores["learned"][1],
    "chance": 1 / VOCAB,
    "comparison_running": False,
}

stop_criteria = [
    (5, "the learned model does not solve the short task", lambda s: s["short_accuracy_learned"] < 0.9, "make the task easier before touching models"),
    (5, "the long test is already solved by the baseline", lambda s: s["long_accuracy_learned"] > 0.95, "test at four times the length"),
    (12, "the main comparison is not running", lambda s: not s["comparison_running"], "drop every should and could"),
]

def review(state, criteria):
    for day, text, fires, consequence in criteria:
        if state["day"] < day:
            verdict = f"not due until day {day}"
        else:
            verdict = f"FIRES: {consequence}" if fires(state) else "clear"
        print(f"[day {day:2d}] {text:52s} {verdict}")

review(state, stop_criteria)

# %% [markdown]
# On day 5 the project passes its two checks and continues. Now the same review on day 12, if the comparison had not been built by then:

# %%
review({**state, "day": 12}, stop_criteria)

# %% [markdown]
# ## 6. The plan, printed
#
# All the pieces go into the template from the lesson page. The function refuses to print a plan that has no measurable definition of done or that cuts nothing.

# %%
def render(p):
    assert 3 <= len(p.done) <= 5, "write 3 to 5 statements in the definition of done"
    assert any(re.search(r"\d", d) for d in p.done), "no number anywhere in the definition of done"
    assert len(p.not_doing) >= 3, "cut at least three things"
    lines = [f"# {p.title}", ""]
    for label, text in [("Question or user need", p.question), ("Why it matters", p.why), ("Baseline", p.baseline),
                        ("Method", p.method), ("Data", p.data), ("Metric", p.metric)]:
        lines += [f"**{label}.** {text}", ""]
    for label, entries in [("Definition of done", p.done), ("Not doing", p.not_doing), ("Milestones", p.milestones), ("Stop criteria", p.stop)]:
        lines += [f"**{label}**", ""] + [f"- {e}" for e in entries] + [""]
    lines += ["| Work item | Priority | a / m / b | Expected h |", "|---|---|---|---|"]
    lines += [f"| {i.name} | {i.priority} | {i.low:g} / {i.likely:g} / {i.high:g} | {i.expected:.1f} |" for i in p.items]
    lines += ["", "| Risk | L x I | Action this week |", "|---|---|---|"]
    lines += [f"| {t} | {l * i} | {a} |" for t, l, i, a in sorted(p.risks, key=lambda r: -r[1] * r[2])]
    return "\n".join(lines)

none_s, none_l = baseline_scores["none"]
learn_s, learn_l = baseline_scores["learned"]
positions = Plan(
    title="Which position scheme survives sequences longer than training?",
    question="At twice the training length, does rotary encoding keep the accuracy that a learned position table loses?",
    why="Models are often asked to read more than they were trained on. The answer tells us whether the scheme or the training length is the limit in this small setting.",
    baseline=f"Chance {1 / VOCAB:.2f}. No positions {none_s:.2f} short, {none_l:.2f} long. Learned table {learn_s:.2f} short, {learn_l:.2f} long (one seed).",
    method="One causal attention layer (week 18) with a switch for the position scheme (week 19). Everything else is held fixed.",
    data=f"Generated recall task, {VOCAB} symbols. Two test sets of 400 sequences, seeds 9001 and 9002, fingerprints {fingerprint(test_short[0])} and {fingerprint(test_long[0])}.",
    metric="Accuracy over scored positions, from 0 to 1. Higher is better.",
    done=["Accuracy at lengths 16 and 32 for three schemes over 5 seeds, with 95% intervals.",
          "A figure of accuracy by position, with chance and the training length marked.",
          "A test that shifting all rotary positions leaves the attention scores unchanged.",
          "One command reproduces the table from a clean copy in under 5 minutes."],
    not_doing=["No natural-language data.", "No model with more than one layer.", "No claim about large models."],
    items=positions_items,
    milestones=["Week 49: this page, and baselines scored.", "Week 50: rotary in the same class, first comparison.", "Week 51: 5 seeds, figure, draft.", "Week 52: rerun from scratch, published."],
    risks=[("The task is too easy or too hard", 4, 5, "Done: baselines leave room at length 32."), ("Seed noise hides the difference", 3, 4, "Run learned positions with 5 seeds."), ("A rotary bug looks like a result", 3, 5, "Write the shift test first.")],
    stop=[f"Day {d}: if {t}, then {c}." for d, t, _, c in stop_criteria],
)
print(render(positions))

# %% [markdown]
# Now the industry plan. Notice where it differs: a named user, a threshold in the definition of done, and a cost.

# %%
handbook_items = [
    Item("Write 30 short documents", "must", 2, 3, 5), Item("40 questions with right passages", "must", 3, 4, 7), Item("Metric and frozen split", "must", 1, 2, 3),
    Item("Baseline: keyword search", "must", 1, 3, 4), Item("Chunking and BM25", "must", 2, 3, 6), Item("Answers with sources (mock model)", "must", 3, 4, 8),
    Item("Compare, study errors", "must", 2, 3, 5), Item("Design note and README", "must", 3, 5, 8), Item("Latency and cost table", "should", 1, 2, 4), Item("Small web page", "could", 3, 5, 12),
]
hb = Plan(
    title="Handbook answers that show their source",
    question="Can a new colleague ask in their own words and be shown the right passage of the handbook?",
    why="People ask each other questions that the handbook answers. A wrong answer without a source is worse than none, because nobody checks it.",
    baseline=f"Fixed list: hit@3 {hit_rate(floor_system, questions, 3):.2f}. Keyword overlap: hit@3 {hit_rate(keyword_system, questions, 3):.2f} on {len(questions)} pilot questions.",
    method="BM25 (week 38), then a matching step by meaning (week 37), then an answer step that must quote a passage id.",
    data="Handbook written for this project, no private text. 40 questions, half of them held out before any tuning.",
    metric="Hit rate at 3 on held-out questions, and the share of answers whose cited passage exists.",
    done=["The right passage is in the top 3 for at least 17 of 20 held-out questions.", "Every answer cites a passage id that exists: 20 of 20.",
          "The slowest 5% of requests take under 300 ms on my laptop with the mock model.", "The design note states what the tool must not be used for."],
    not_doing=["No conversation memory.", "No user accounts.", "No file formats other than plain text."],
    items=handbook_items,
    milestones=["Week 49: pilot questions and baselines scored.", "Week 50: question in, cited answer out, on the command line.", "Week 51: held-out score, error analysis, design note.", "Week 52: a colleague has tried it."],
    risks=[("Questions copy the words of the passages", 4, 4, "Someone else writes ten questions."), ("The mock hides real problems", 3, 3, "State the limit in the design note."), ("Private text in the repository", 2, 5, "All documents are written for the project.")],
    stop=["Day 5: if keyword search reaches 95% on the pilot, then rewrite half of the questions.", "Day 12: if no cited answer comes out end to end, then drop every should and could."],
)
print(render(hb)[:1500], "\n...")
hb_totals = simulate([i for i in handbook_items if i.priority == "must"])
print(f"\nchance that the must items fit into {BUDGET} h: {(hb_totals <= BUDGET).mean():.0%}")

# %% [markdown]
# ## On your own machine
#
# Put the plan into the project folder as its first file. A layout that has held up through the whole course:
#
# ```text
# my-capstone/
#   PLAN.md            the page you printed above
#   README.md          how to run it, one command
#   src/               code you import
#   tests/             the checks, including the metric's own tests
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
# - The metric and the frozen test set existed before any model, and both baselines were scored by the same function.
# - The baselines did real work: they showed that there is room for a result and where the failures are.
# - Likely hours add up to a promise you cannot keep. Three estimates and a simulation give a probability you can act on.
# - Stop criteria are functions of recorded numbers.
#
# Next: the practice notebook, where you do the same for a project of your own.
