# %% [markdown]
# # Industry week 44 · Observability, LLMOps and cost
#
# Harbor is an invented shop for camping gear. Its assistant is live. On Tuesday at 9:40
# a customer writes to the shop.
#
# "Your assistant took nine seconds, and yesterday it was better."
#
# Nobody changed the code. What happened?
#
# **Four stops**
#
# 1. See what happened: the trace and the cost.
# 2. Know what was running: versions and tests.
# 3. Release with care: the canary.
# 4. Notice trouble early: drift, error budget, incidents.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Colors in the pictures**
#
# | Color | Meaning |
# |---|---|
# | Amber | a model call, or the new version |
# | Blue | search, or the old version |
# | Teal | a tool |
# | Violet | the whole request |
# | Rose | failed, or over the limit |
# | Green | fine |
#
# In the two pictures of the bill, the colors mark the three features instead.
#
# No model is called. The assistant is a small invented program.
#
# Its prices and speeds are the invented example values of week 41.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Sampling (week 5):** pick some items and use them to learn about all of them.
# - **Agent (week 39):** a model that calls tools in a loop.
# - **Cost of a request (week 41):** tokens times price.
# - **Service objective (week 42):** the share of requests that must succeed.
# - **Evaluation gate (week 43):** compare old and new on the same cases.

# %%
# CORE: load the libraries and set the random generator.
import collections
import hashlib
import itertools
import json
import math
import random
import re
from contextlib import contextmanager
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(44)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN, ROSE = "#2747D4", "#C77700", "#17694A", "#C62F45"
TEAL, VIOLET, GRAY, PALE, INK = "#0F7C8C", "#6B46C1", "#8A92A6", "#D9DCE5", "#1B1F2A"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})
FEATURE_COLORS = {"help chat": BLUE, "order agent": VIOLET, "reply drafts": TEAL}


def _done(fig):
    fig.tight_layout()
    plt.show()


def draw_waterfall(rows):
    colors = {"model": AMBER, "retrieval": BLUE, "tool": TEAL, "step": "#6FB7C1"}
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(rows) + 1.0))
    t0 = rows[0][1]["start"]
    for i, (depth, s) in enumerate(rows):
        d = s["end"] - s["start"]
        color = ROSE if s["status"] != "ok" else colors.get(
            s["attributes"].get("kind"), VIOLET)
        ax.barh(i, d, left=s["start"] - t0, color=color)
        ax.text(s["start"] - t0 + d + 0.07, i, f"{d:.2f} s", va="center", fontsize=8.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["    " * d + s["name"] for d, s in rows], fontsize=9)
    for label in ax.get_yticklabels():
        label.set_horizontalalignment("left")
    ax.tick_params(axis="y", pad=120, length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, (rows[0][1]["end"] - t0) * 1.12)
    ax.set_xlabel("seconds since the request arrived")
    ax.set_title("One request as a trace (rose: failed)")
    _done(fig)


def _stacked(ax, table, customers, unit_format):
    left = np.zeros(len(customers))
    for feature, color in FEATURE_COLORS.items():
        v = np.array([table[u, feature] for u in customers], float)
        ax.barh(customers, v, left=left, color=color, label=feature)
        left += v
    for i, total in enumerate(left):
        ax.text(total + left.max() * 0.02, i, unit_format.format(total), va="center",
                fontsize=9)
    ax.set_xlim(0, left.max() * 1.18)
    ax.invert_yaxis()


def draw_traffic(requests, customers):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    _stacked(ax, requests, customers, "{:,.0f}")
    ax.set_xlabel("requests in one day")
    ax.set_title("Who sends the requests")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=9)
    _done(fig)


def draw_bill(bill, customers):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    _stacked(ax, bill, customers, "{:.2f}")
    ax.set_xlabel("dollars in one day (example prices)")
    ax.set_title("Who causes the cost: the same traces")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=9)
    _done(fig)


def draw_cases(old, new):
    fig, ax = plt.subplots(figsize=(9, 1.7))
    for row, results in enumerate([old, new]):
        for i, ok in enumerate(results):
            ax.add_patch(plt.Rectangle((i, row), 0.85, 0.8,
                                       color=GREEN if ok else ROSE))
    ax.set_xlim(-0.2, len(old)); ax.set_ylim(1.9, -0.1)
    ax.set_yticks([0.4, 1.4]); ax.set_yticklabels(["old", "new"])
    ax.set_xlabel("case number (green: pass, rose: fail)")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("The same 50 cases, answered by both versions")
    _done(fig)


def draw_gate(labels, results, margin=0.03):
    fig, ax = plt.subplots(figsize=(8, 2.7))
    for i, res in enumerate(results):
        diff, lower = 100 * res["difference"], 100 * res["lower"]
        color = GREEN if res["ship"] else ROSE
        ax.plot([lower, 2 * diff - lower], [i, i], color=color, lw=6, alpha=0.45)
        ax.plot(diff, i, "o", color=color)
        ax.text(7.4, i, "ship" if res["ship"] else "blocked", va="center",
                color=color, fontsize=9.5)
    ax.axvline(-100 * margin, color=INK, ls="--", lw=1.2)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(-10, 10.5); ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel("new minus old, in points (dashed: the margin, -3)")
    ax.set_title("Dot: difference. Bar: 95% range")
    _done(fig)


def draw_canary(labels, ranges, words, tolerated=0.02):
    fig, ax = plt.subplots(figsize=(8, 2.7))
    colors = {"roll back": ROSE, "continue": GREEN, "wait": GRAY}
    for i, ((lo, hi), word) in enumerate(zip(ranges, words)):
        ax.plot([100 * lo, 100 * hi], [i, i], color=colors[word], lw=6)
        ax.text(12.2, i, word, va="center", color=colors[word], fontsize=9.5)
    ax.axvline(0, color=INK, lw=1.2)
    ax.axvline(100 * tolerated, color=INK, ls="--", lw=1.2)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(-8, 15.5); ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel("new error rate minus old, in points (solid: 0, dashed: +2)")
    ax.set_title("Where the difference may be")
    _done(fig)


def draw_lengths(reference, week):
    fig, axes = plt.subplots(4, 1, figsize=(8, 6.4), sharex=True)
    bins = np.geomspace(100, 12_000, 60)
    for ax, (name, x) in zip(axes, week.items()):
        ax.hist(reference, bins=bins, color=BLUE, alpha=0.35, density=True,
                label="quiet month")
        ax.hist(x, bins=bins, histtype="step", color=AMBER, lw=1.6, density=True,
                label="this week")
        ax.set_title(name); ax.set_yticks([])
    axes[0].set_xscale("log"); axes[0].legend(fontsize=9)
    axes[3].set_xlabel("prompt tokens (log scale)")
    _done(fig)


def draw_curves(reference, week, names):
    fig, axes = plt.subplots(1, len(names), figsize=(9, 2.9), sharey=True)
    for ax, name in zip(axes, names):
        for x, color, label in [(reference, BLUE, "quiet month"),
                                (week[name], AMBER, "this week")]:
            ax.plot(np.sort(x), np.linspace(0, 1, len(x)), color=color, label=label)
        a, b = np.sort(reference), np.sort(week[name])
        points = np.concatenate([a, b])
        low = np.searchsorted(a, points, side="right") / len(a)
        high = np.searchsorted(b, points, side="right") / len(b)
        k = np.argmax(np.abs(low - high))
        ax.plot([points[k], points[k]], [low[k], high[k]], color=ROSE, lw=3,
                label="largest gap")
        ax.set_xscale("log"); ax.set_xlim(100, 12_000)
        ax.set_title(name); ax.set_xlabel("prompt tokens")
    axes[0].set_ylabel("share of requests below"); axes[0].legend(fontsize=8.5)
    _done(fig)


def draw_psi_days(days, threshold=0.1):
    fig, ax = plt.subplots(figsize=(8, 3.0))
    jitter = np.random.default_rng(0)
    for i, x in enumerate(days.values()):
        ax.scatter(x, i + 0.5 * (jitter.random(len(x)) - 0.5), s=8,
                   color=np.where(x > threshold, ROSE, GRAY))
    ax.axvline(threshold, color=INK, ls="--", lw=1.2)
    ax.set_yticks(range(len(days)))
    ax.set_yticklabels([f"{n:,} a day" for n in days])
    ax.invert_yaxis(); ax.set_xlim(left=0)
    ax.set_xlabel("PSI of one day (dashed: alarm line 0.1)")
    ax.set_title("200 days for each size, nothing changed")
    _done(fig)


def draw_failures(bad):
    fig, ax = plt.subplots(figsize=(8, 2.5))
    colors = [ROSE if b > 1000 else GRAY for b in bad]
    ax.bar(range(1, len(bad) + 1), bad, color=colors)
    ax.text(12.7, bad[11], f"day 12: {bad[11]:,}", va="top", color=ROSE, fontsize=9.5)
    ax.set_xlabel("day"); ax.set_ylabel("failed requests")
    ax.set_title("One month of failures")
    _done(fig)


def draw_budget(left):
    fig, ax = plt.subplots(figsize=(8, 3))
    days = range(1, len(left) + 1)
    ax.plot(days, left * 100, "o-", color=VIOLET, ms=4, label="budget left")
    ax.plot([1, 30], [100 * 29 / 30, 0], ls=":", color=GRAY, label="spending it evenly")
    ax.axhline(0, color=ROSE, lw=1)
    ax.set_xlabel("day"); ax.set_ylabel("% of error budget left")
    ax.set_title("One bad day"); ax.legend()
    _done(fig)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. See what happened: traces
#
# **Why now:** "slow" is one number. Where did the seconds go?
#
# A **span** is a note about one step: its name, start, end and result. It also holds
# facts about the step, called **attributes**.
#
# A **trace** is all the spans of one request. Each span names its **parent**, the step
# that caused it. So a trace is a tree.
#
# The notebook uses a fake clock. Then nothing has to wait, and every run prints the same.

# %%
# CORE: a clock that moves only when we tell it to.
class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

# %% [markdown]
# Calling the clock reads the time, and `sleep` moves it forward. A real program would use
# `time.perf_counter`.
#
# ### Remove private data before you write
#
# Customers type email addresses and order numbers into chat boxes. A record must not keep
# them.

# %%
# CORE: two patterns, and a function that hides what they find.
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.\w+\b")
ORDER = re.compile(r"\bHB-\d{4,}\b")                      # Harbor's order numbers

def redact(value):
    if isinstance(value, str):
        return ORDER.sub("[ORDER]", EMAIL.sub("[EMAIL]", value))
    return value

# %% [markdown]
# `redact` changes only text. Numbers, such as token counts, pass through. Names and
# addresses have no such shape, so these two patterns miss them.
#
# ### The tracer
#
# This cell is longer than most, because it is one definition. The table below reads it.

# %%
# CORE: the tracer. A stack remembers which spans are open.
class Tracer:
    def __init__(self, clock):
        self.clock, self.stack, self.finished = clock, [], []
        self.ids = itertools.count(1)

    @contextmanager
    def span(self, name, **attributes):
        top = self.stack[-1] if self.stack else None
        s = {"id": next(self.ids), "parent": top["id"] if top else None,
             "trace": self.stack[0]["id"] if top else None, "name": name,
             "start": self.clock(), "status": "ok",
             "attributes": {k: redact(v) for k, v in attributes.items()}}
        s["trace"] = s["trace"] or s["id"]      # the first span gives the trace its id
        self.stack.append(s)
        try:
            yield s
        except Exception as e:
            s["status"] = f"error: {type(e).__name__}"
            raise                               # record the failure, never hide it
        finally:
            s["end"] = self.clock()
            self.stack.pop()
            self.finished.append(s)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `top = self.stack[-1]` | the span that is open now, if there is one |
# | `"parent": top["id"]` | the new span remembers who opened it |
# | `redact(v)` | private data is removed before the span is stored |
# | `yield s` | the code inside the `with` block runs here |
# | `except … raise` | writes down the error, then passes it on |
# | `finally` | always runs: sets the end time and stores the span |
#
# **Predict.** One span opens inside another. Which one is stored first?

# %%
# CORE: two nested spans, with private data in the inner one.
clock = FakeClock()
tracer = Tracer(clock)
with tracer.span("outer"):
    clock.sleep(1)
    with tracer.span("inner", question="Where is HB-55121? I am ana@example.com"):
        clock.sleep(2)
for s in tracer.finished:
    print(s)

# %% [markdown]
# The inner span ends first, so it is stored first. Its parent is 1, the outer span.
# The order number and the email never reached the record.
#
# ### Trace an agent
#
# Harbor's agent answers a question about an order. It calls a small model to check the
# input. Then it searches, asks the strong model, looks up the order and answers.

# %%
# CORE: a model call that takes as long as the example speeds say.
SPEED = {"strong": (0.30, 6000, 0.020), "small": (0.15, 20000, 0.007)}

def model_call(tracer, name, model, n_in, n_out, prompt="agent@12"):
    wait, read_speed, per_token = SPEED[model]
    with tracer.span(name, kind="model", model=model, prompt=prompt,
                     input_tokens=n_in, output_tokens=n_out):
        tracer.clock.sleep(wait + n_in / read_speed + n_out * per_token)

# %% [markdown]
# The time is a fixed wait, plus reading the input, plus writing the output. `SPEED` holds
# these three numbers: seconds, tokens per second and seconds per token.
#
# The order system is not reliable. Some calls get no answer, and the agent tries again.

# %%
# CORE: the order lookup, with up to three attempts.
def order_lookup(tracer, r, p_timeout):
    with tracer.span("order lookup", kind="tool", argument="HB-55121"):
        for attempt in (1, 2, 3):
            try:
                with tracer.span(f"attempt {attempt}", kind="step"):
                    if r.random() < p_timeout:          # no answer this time
                        tracer.clock.sleep(2.0)
                        raise TimeoutError()
                    tracer.clock.sleep(0.25)
                return True
            except TimeoutError:
                if attempt == 3:
                    raise

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `for attempt in (1, 2, 3)` | at most three tries |
# | `r.random() < p_timeout` | decides by chance that no answer comes |
# | `sleep(2.0)` | a failed try costs 2.0 seconds, a good one 0.25 |
# | `if attempt == 3: raise` | after the third failure, the whole request fails |

# %%
# CORE: the whole agent: one outer span, and the steps inside it.
def order_agent(tracer, customer, r, p_timeout=0.15, release="r41"):
    with tracer.span("answer request", feature="order agent",
                     customer=customer, release=release):
        model_call(tracer, "check input", "small", 120, 3, prompt="guard@3")
        with tracer.span("search help pages", kind="retrieval"):
            tracer.clock.sleep(0.23)
        model_call(tracer, "model turn 1", "strong", 1650, 28)
        order_lookup(tracer, r, p_timeout)
        model_call(tracer, "model turn 2", "strong", 1900,
                   int(r.lognormvariate(math.log(210), 0.4)))

# %% [markdown]
# The outer span carries the feature, the customer and the release. The length of the last
# answer is random, around 210 tokens.

# %%
# CORE: run requests until one of them needed a second attempt.
tracer = Tracer(FakeClock())
r = random.Random(5)
for _ in range(60):
    first_id = len(tracer.finished)
    order_agent(tracer, "ana", r)
    trace = tracer.finished[first_id:]
    if any(s["status"] != "ok" for s in trace):
        break
print(len(trace), "spans in this trace")

# %%
# CORE: put the spans in reading order, each with its depth in the tree.
def tree(spans):
    children = collections.defaultdict(list)
    for s in sorted(spans, key=lambda s: (s["start"], s["id"])):
        children[s["parent"]].append(s)
    def walk(parent, depth):
        for s in children[parent]:
            yield depth, s
            yield from walk(s["id"], depth + 1)
    return list(walk(None, 0))

# %% [markdown]
# `walk` lists a span, then everything inside it, then the next span. The depth says how
# far to move the name to the right.
#
# **Predict.** Which step took the most time?

# %%
# CORE: print the tree, one line for each span.
for depth, s in tree(trace):
    d = s["end"] - s["start"]
    print(f"{'  ' * depth + s['name']:26s} {d:6.2f} s   {s['status']}")

# %%
# PICTURE: the same trace on a time line.
draw_waterfall(tree(trace))

# %% [markdown]
# The last model call took 3.48 s of 7.27 s. The rose bar is pure waste: 2.00 s for no
# answer. A log line "request finished" would not show it.
#
# The rounded steps add to 7.28 s, one hundredth more than the total. That is rounding.
#
# The lesson page shows another request: 8.66 s, with 210 tokens written by the last call.
# Read each picture by itself.
#
# ### Export
#
# One line of JSON for each span is a format that most tools can read. Check that no
# private data got through.

# %%
# CORE: write the spans as text lines, and search them for private data.
lines = [json.dumps(s) for s in trace]
print(lines[0][:200], "...")
text = "\n".join(lines)
print("personal data in the export:",
      bool(EMAIL.search(text) or ORDER.search(text)))

# %% [markdown]
# `False` means that neither pattern matched. It does not prove that no name is in there.
#
# **Keep this.** A trace shows which step took the time, and which call caused which.
#
# ## 2. See what happened: cost
#
# **Why now:** the same records also say where the money goes.
#
# A model call is billed by its tokens. A token is a small piece of text. Input and output
# have different prices.

# %%
# CORE: the price table (dollars for a million tokens), and the cost of one span.
PRICES = {"version": "example-1", "strong": (4.0, 16.0), "small": (0.4, 1.6)}

def span_cost(s, prices=PRICES):
    a = s["attributes"]
    if a.get("kind") != "model":
        return 0.0
    p_in, p_out = prices[a["model"]]
    return (a["input_tokens"] * p_in + a["output_tokens"] * p_out) / 1e6

print(f"this trace cost {sum(span_cost(s) for s in trace):.5f} dollars")

# %% [markdown]
# Only model spans cost money here. The table has a version, so you can compute an old
# bill again exactly.
#
# ### A day of traffic
#
# Now add two features: a help chat and reply drafts. Each is one model call.

# %%
# CORE: the two other features.
def help_chat(tracer, customer, r):
    with tracer.span("answer request", feature="help chat",
                     customer=customer, release="r41"):
        model_call(tracer, "answer", "small",
                   int(r.lognormvariate(math.log(1800), 0.5)),
                   int(r.lognormvariate(math.log(250), 0.4)), prompt="help@7")

# %% [markdown]
# The chat uses the small model, with about 1,800 tokens in and 250 out.

# %%
# CORE: the third feature, reply drafts.
def reply_draft(tracer, customer, r):
    with tracer.span("answer request", feature="reply drafts",
                     customer=customer, release="r41"):
        model_call(tracer, "draft", "strong",
                   int(r.lognormvariate(math.log(2500), 0.5)),
                   int(r.lognormvariate(math.log(400), 0.4)), prompt="draft@2")

# %% [markdown]
# The drafts use the strong model, with more tokens in and out.
#
# Three customers of the assistant use it in different ways. **Predict** which feature and
# which customer cost the most.

# %%
# CORE: the three customers. MIX is the share of chat, agent and drafts.
MIX = {"harbor": (0.85, 0.12, 0.03), "fern": (0.30, 0.05, 0.65),
       "lakeside": (0.98, 0.02, 0.00)}
VOLUME = {"harbor": 1500, "fern": 400, "lakeside": 1400}

# %% [markdown]
# `VOLUME` is the number of requests of each customer in one day.

# %%
# CORE: run the whole day, and count the requests that failed.
tracer, r = Tracer(FakeClock()), random.Random(0)
failed = 0
for customer, volume in VOLUME.items():
    for _ in range(volume):
        kind = r.choices([help_chat, order_agent, reply_draft], MIX[customer])[0]
        try:
            kind(tracer, customer, r)
        except TimeoutError:
            failed += 1
spans = tracer.finished
print(f"{len(spans):,} spans, {failed} failed request(s)")

# %% [markdown]
# A request fails when all three lookups get no answer. Its spans are stored too, so its
# cost is counted.

# %%
# CORE: the first span of each trace knows the customer and the feature.
roots = {s["trace"]: s for s in spans if s["parent"] is None}
requests = collections.Counter()
for root in roots.values():
    requests[root["attributes"]["customer"], root["attributes"]["feature"]] += 1
features, customers = ["help chat", "order agent", "reply drafts"], list(VOLUME)

# %%
# PICTURE: the requests of one day.
draw_traffic(requests, customers)

# %% [markdown]
# Most requests are chat. Harbor and Lakeside send far more than Fern.

# %%
# CORE: add the cost of every span to its customer and feature.
bill = collections.defaultdict(float)
for s in spans:
    root = roots[s["trace"]]["attributes"]
    bill[root["customer"], root["feature"]] += span_cost(s)
total = sum(bill.values())
print(f"total {total:.2f} dollars")

# %%
# CORE: one row for each feature, then one for each customer.
def row(name, keys):
    n, c = sum(requests[k] for k in keys), sum(bill[k] for k in keys)
    print(f"  {name:13s} {n / len(roots):5.0%} of requests   "
          f"{c / total:5.0%} of cost   {1000 * c / n:6.2f} dollars per 1,000")

for f in features:
    row(f, [(u, f) for u in customers])
for u in customers:
    row(u, [(u, f) for f in features])

# %%
# PICTURE: the same day, in dollars.
draw_bill(bill, customers)

# %% [markdown]
# Fern sends 12% of the requests and causes 39% of the cost. One of its requests costs
# about 8 times as much as one from Lakeside. Fern mostly drafts replies with the strong
# model.
#
# The agent and the drafts both show 18.15 dollars per 1,000. That is chance: one makes
# three model calls, and the other makes one long call.
#
# If all three customers pay the same price, Fern is a problem. A request counter would
# not show it.

# %% [markdown]
# ### The bill on the lesson page
#
# The page has its own day, with four features and fixed token counts.
#
# **Predict.** You may halve one thing: chat requests, the agent's cost, or the price of
# call notes. Which saves the most?

# %%
# CORE: model, input tokens, output tokens and requests a day for four features.
PAGE = {"help chat": ("small", 1800, 250, 15_000),
        "order agent": ("strong", 5400, 330, 3_000),
        "reply drafts": ("strong", 2500, 400, 1_000),
        "call notes": ("small", 6000, 300, 2_000)}
page_day = {name: n * (i * PRICES[m][0] + o * PRICES[m][1]) / 1e6
            for name, (m, i, o, n) in PAGE.items()}
for name, dollars in page_day.items():
    print(f"{name:13s} {dollars:6.2f} dollars a day   halving saves {dollars / 2:5.2f}")
print(f"total         {sum(page_day.values()):6.2f}")

# %% [markdown]
# Halving the agent saves 40.32 dollars a day. The chat has the most requests, and halving
# it saves 8.40.
#
# Three habits go with this table.
#
# - Judge the **cost for each solved case**, not for each call. Practice exercise 3 computes it.
# - Set a **budget alert** that tells you when spending is unusual.
# - Set a **hard limit** on steps and tokens for each request. It stops an agent stuck in a loop.
#
# **Keep this.** Do not count calls. Count the dollars for each feature.
#
# ## 3. Know what was running: versions
#
# **Why now:** we can see what happened. Which prompt and which model did it?
#
# A **hash** is a short fingerprint computed from a text. Change one character, and the
# fingerprint changes.
#
# A **prompt registry** is a store of prompt versions. A saved version never changes.

# %%
# CORE: a registry that uses the hash to recognise a version it already has.
class PromptRegistry:
    def __init__(self):
        self.versions = collections.defaultdict(list)   # name -> list of records
        self.live = {}                                  # name -> version in use

    @staticmethod
    def fingerprint(template, model, settings):
        text = json.dumps([template, model, settings], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def save(self, name, template, model, **settings):
        h = self.fingerprint(template, model, settings)
        for i, v in enumerate(self.versions[name], 1):
            if v["hash"] == h:
                return i                                # already known
        self.versions[name].append({"hash": h, "template": template,
                                    "model": model, "settings": dict(settings)})
        return len(self.versions[name])

    def get(self, name, version=None):
        return self.versions[name][(version or self.live[name]) - 1]

    def release(self, name, version):
        self.get(name, version)                         # fails if it does not exist
        previous, self.live[name] = self.live.get(name), version
        return previous                                 # where to roll back to

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `fingerprint` | hashes the template, the model and the settings |
# | `sort_keys=True` | the order of the settings must not matter |
# | `[:12]` | keeps the first 12 characters, enough to read here |
# | `save` | returns the old number if nothing changed, else adds a version |
# | `release` | makes one version live, and returns the one before |
#
# **Predict.** Four saves follow. Which version numbers come back?

# %%
# CORE: save four times, changing one thing at a time.
reg = PromptRegistry()
T1 = ("You answer questions for {shop}.\nUse only these pages:\n{pages}\n"
      "Question: {question}")
T2 = T1 + "\nIf the pages do not answer it, say so."
a = reg.save("help", T1, "small-2026-01-15", temperature=0.2, max_tokens=400)
b = reg.save("help", T1, "small-2026-01-15", max_tokens=400, temperature=0.2)
c = reg.save("help", T2, "small-2026-01-15", temperature=0.2, max_tokens=400)
d = reg.save("help", T1, "small-2026-06-01", temperature=0.2, max_tokens=400)
print("versions:", a, b, c, d)
print("hashes:  ", [v["hash"] for v in reg.versions["help"]])

# %% [markdown]
# The second save only changed the order of the settings, so it got version 1 again. The
# fourth has the same text and another model, so it is new.

# %%
# CORE: make version 1 live, then version 2.
reg.release("help", a)
previous = reg.release("help", c)
print("live:", reg.live["help"], "  one-step rollback goes to:", previous)

# %% [markdown]
# ### One number for each release
#
# The prompt is not the only thing that changes answers. A release has four parts.
#
# | Part | How to fix it |
# |---|---|
# | prompt | save it in the registry |
# | model | use a dated name, not "latest" |
# | settings | store them with the release |
# | search index | give each build a number |
#
# A **moving name** such as `small-latest` points to whatever is newest. **Predict:** the
# name moves on Monday night. Does the release number change?

# %%
# CORE: one fingerprint for the four parts together.
def release_id(prompt, model, settings, index):
    text = json.dumps([prompt, model, settings, index], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:8]

BEHIND = {"Monday": "small-2026-01-15", "Tuesday": "small-2026-06-01"}
prompt, settings = reg.get("help")["hash"], {"temperature": 0.2, "max_tokens": 400}
for day, model in BEHIND.items():
    print(f"{day:8s} with the moving name: "
          f"{release_id(prompt, 'small-latest', settings, 'index-7')}   "
          f"with the dated name: {release_id(prompt, model, settings, 'index-7')}")

# %% [markdown]
# With the moving name, both days show the same number, although the model is different.
# With the dated name, the number changes, and you can find the change.
#
# This is called **pinning** the model: you ask for one fixed version. A pinned version is
# retired one day, so note that date.
#
# **Keep this.** One number for each release, written on every trace.
#
# ## 4. Know what was running: tests
#
# **Why now:** every change gets a number. How do we test it before it goes out?
#
# Three layers run in order, from cheap to costly.
#
# 1. **Snapshot test:** compare the filled prompt with an approved copy.
# 2. **Hard checks:** a few critical cases that must pass (week 43).
# 3. **Evaluation gate:** run all cases with the old and the new release.
#
# ### Snapshot test
#
# Fill the template with fixed values. No model is needed.

# %%
# CORE: fill the approved template with fixed values.
FIXED = dict(shop="Harbor", pages="[1] Returns: 30 days.",
             question="Can I return a tent?")
approved = T1.format(**FIXED)
print(approved)

# %% [markdown]
# `approved` is the copy that a person has read and accepted.

# %%
# CORE: compare a filled template with the approved copy.
def snapshot_test(template):
    try:
        text = template.format(**FIXED)
    except KeyError as e:
        return f"FAIL: unknown variable {e}"
    if text == approved:
        return "ok"
    old, new = approved.split("\n"), text.split("\n")
    missing = [l for l in old if l not in new]
    added = [l for l in new if l not in old]
    return f"CHANGED: missing {missing}, added {added}. Approve it if intended."

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `template.format(**FIXED)` | fills the `{…}` places with the fixed values |
# | `except KeyError` | a misspelled place has no value, so the test fails |
# | `text == approved` | nothing changed |
# | `missing`, `added` | the lines that went away, and the new lines |
#
# Now a **run with a mistake**. Somebody cleans up the prompt and deletes the pages line.
# **Predict:** will the assistant crash?

# %%
# CORE: the approved prompt, then the mistake: one line is gone.
print(snapshot_test(T1))
broken = T1.replace("Use only these pages:\n{pages}\n", "")
print(snapshot_test(broken))

# %% [markdown]
# Nothing would crash. The assistant would answer from memory, fluently and maybe wrongly.
# The test names the two lost lines.

# %%
# CORE: the repair puts the line back. Then a second kind of mistake: a typing error.
repaired = broken.replace("Question:", "Use only these pages:\n{pages}\nQuestion:")
print(snapshot_test(repaired))
print(snapshot_test(T1.replace("{question}", "{querstion}")))

# %% [markdown]
# ### The evaluation gate
#
# Old and new answer the same cases, and each answer passes or fails. Here are 50 invented
# cases where both versions are equally good: 90% pass.

# %%
# CORE: invented pass or fail results. Easy cases are easy for both versions.
def mock_results(n, p_old, p_new, r):
    u = 0.85 * r.random(n) + 0.15 * r.random(n)     # difficulty, shared by both runs
    u2 = 0.85 * u + 0.15 * r.random(n)
    rank = lambda x: np.argsort(np.argsort(x)) / n
    return rank(u) < p_old, rank(u2) < p_new

# %% [markdown]
# `rank` turns the difficulties into places from 0 to 1. So exactly the stated share of
# cases passes in each version.

# %%
# PICTURE: the first 50 cases that the gate will see.
draw_cases(*mock_results(50, 0.90, 0.90, np.random.default_rng(0)))

# %% [markdown]
# Each version fails 5 of the 50 cases, but not always the same ones.
#
# Which rule should open the gate? "Block only if clearly worse" sounds right. With 50
# cases almost nothing is clear, so bad changes would pass.
#
# We turn it around: **ship only if the new version is clearly not worse**. The difference
# is measured with a range of likely values. The lower end must be above −3 points.
#
# Three points is the **margin**, the loss that we accept.

# %%
# CORE: the gate: difference case by case, its lower end, and the decision.
def paired_gate(old_pass, new_pass, critical=None, margin=0.03):
    old_pass, new_pass = np.asarray(old_pass, float), np.asarray(new_pass, float)
    diff = new_pass - old_pass
    half = 1.96 * diff.std(ddof=1) / math.sqrt(len(diff))
    lower = diff.mean() - half
    critical_ok = critical is None or bool(new_pass[critical].all())
    return {"difference": round(float(diff.mean()), 3),
            "lower": round(float(lower), 3), "critical_ok": critical_ok,
            "ship": bool(critical_ok and lower > -margin)}

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `diff` | for each case: +1 fixed, −1 broken, 0 unchanged |
# | `half` | half the width of the 95% range: it shrinks with more cases |
# | `lower` | the lower end of the range |
# | `critical_ok` | every critical case must pass, whatever the average says |
# | `ship` | both conditions hold |
#
# **Predict.** Both versions are equally good, with 50 cases. Does the gate open?

# %%
# CORE: three sizes with equal versions, and one version that is 5 points worse.
r = np.random.default_rng(0)
gate_cases = []
for n in (50, 200, 1000):
    gate_cases.append((f"{n} cases, equally good",
                       paired_gate(*mock_results(n, 0.90, 0.90, r))))
gate_cases.append(("1000 cases, 5 points worse",
                   paired_gate(*mock_results(1000, 0.90, 0.85, r))))
for label, result in gate_cases:
    print(f"{label}:", result)

# %%
# PICTURE: the four ranges against the margin.
draw_gate(*zip(*gate_cases))

# %% [markdown]
# The difference is exactly 0.0, because the invented results pass the same share. The
# range still has a width, because single cases differ.
#
# With 50 or 200 cases, the lower end is below −3 points. The gate stays closed and says:
# you do not know yet.
#
# A critical case is a second lock. Below, the new version fails one of them.

# %%
# CORE: 1,000 equal cases, where one failed case is marked as critical.
old, new = mock_results(1000, 0.90, 0.90, np.random.default_rng(0))
failed_case = int(np.flatnonzero(~new)[0])
print(paired_gate(old, new, critical=[failed_case]))

# %% [markdown]
# The lower end is above −3 points, and still `ship` is `False`.
#
# ### A run with a mistake: the naive gate
#
# How often is each rule right? We simulate many releases. The mistake is a rule that
# looks fair: "the new score is at least as high as the old one".

# %%
# CORE: the share of 400 simulated releases that a rule lets through.
def ship_rate(rule, n, p_new, r, trials=400):
    out = 0
    for _ in range(trials):
        shared = r.random(n)            # one number for each case
        same = r.random(n) < 0.8        # 80% of the cases behave alike in both runs
        old = shared < 0.90
        new = np.where(same, shared, r.random(n)) < p_new
        out += rule(old, new)
    return out / trials

# %% [markdown]
# The old version passes 90% of the cases. `p_new` sets how good the new one really is.
#
# **Predict.** For an equally good release, how often does the naive rule say yes?

# %%
# CORE: the mistake is the first line. The repair is the second.
naive = lambda old, new: new.mean() >= old.mean()
gate = lambda old, new: paired_gate(old, new)["ship"]
r = np.random.default_rng(1)
print("share of releases that ship       naive rule    gate with margin")
for n in (100, 400, 1500):
    for label, p_new in (("equally good", 0.90), ("6 points worse", 0.84)):
        print(f"{n:5d} cases, {label:15s}   {ship_rate(naive, n, p_new, r):9.0%}   "
              f"{ship_rate(gate, n, p_new, r):15.0%}")

# %% [markdown]
# The naive rule ships only 55 to 59 of 100 harmless releases, at every size. Two noisy
# scores differ in both directions.
#
# The gate improves with more cases: 51%, then 87%, then 100%. With 100 cases it is even
# stricter than the naive rule.
#
# A gate sees only its cases. So add every failure from real use to the set.
#
# **Keep this.** Ship only if the new version is clearly not worse.
#
# ## 5. Release with care
#
# **Why now:** the test passed. The test is not the world.
#
# First, a **shadow** release. Think of a trainee who writes answers that nobody sends.
# The new version gets a copy of real requests, and users never see its answers.
#
# A shadow costs extra model calls. Its tools must only read, or a test could send a real refund.
#
# Then a **canary** release. Miners once took a small bird, a canary, underground. If the
# bird got sick, they left.
#
# Here a few users get the new version first. With 1,000 requests a minute, 1% means 10
# requests a minute.
#
# We compare the errors of the new and the old version **in the same minutes**. The
# difference has a range of likely values, this time a 99% range.

# %%
# CORE: the decision: roll back, continue or wait.
def canary_decision(bad_new, n_new, bad_old, n_old, tolerated=0.02, z=2.576):
    a, b = bad_new / n_new, bad_old / n_old
    half = z * math.sqrt(a * (1 - a) / n_new + b * (1 - b) / n_old)
    lo, hi = a - b - half, a - b + half
    word = "roll back" if lo > 0 else "continue" if hi < tolerated else "wait"
    return word, lo, hi

# %% [markdown]
# | Answer | When |
# |---|---|
# | roll back | the whole range is above 0: the new version is worse |
# | continue | the whole range is below +2 points: any harm is small |
# | wait | neither: collect more requests |

# %%
# CORE: four canaries. The old version has 400 errors in 10,000 requests (4%).
canaries = [(3, 50, 400, 10_000), (30, 300, 400, 10_000),
            (42, 1000, 400, 10_000), (170, 4000, 400, 10_000)]
verdicts = [canary_decision(*args) for args in canaries]
for args, (word, lo, hi) in zip(canaries, verdicts):
    print(f"new {args[0]:3d}/{args[1]:<5d} old {args[2]}/{args[3]}   "
          f"difference {lo:+.3f} to {hi:+.3f}   {word}")

# %%
# PICTURE: the four ranges against 0 and +2 points.
draw_canary([f"{c[0]} errors in {c[1]:,}" for c in canaries],
            [(lo, hi) for _, lo, hi in verdicts], [v[0] for v in verdicts])

# %% [markdown]
# The first range is very wide, because 50 requests tell little. More requests make the
# range narrower. The third range ends at 1.9 points, a little under the line at +2.
#
# ### A whole rollout
#
# The new version gets 1%, then 5%, 25% and 50% of the requests. The gate looks every
# minute. This cell is long, because it is one definition.

# %%
# CORE: play one rollout, minute by minute.
def rollout(p_new, r, p_old=0.04, per_minute=1000, stages=(0.01, 0.05, 0.25, 0.5),
            max_minutes=240):
    total, minute = 0, 0
    for share in stages:
        n = b = n0 = b0 = 0                      # judge each stage on its own data
        while True:
            minute += 1
            k = r.binomial(per_minute, share)    # requests for the new version
            n, b = n + k, b + r.binomial(k, p_new)
            n0 += per_minute - k
            b0 += r.binomial(per_minute - k, p_old)
            total += k
            word = "wait"
            if n >= 50 and b > 0:
                word = canary_decision(b, n, b0, n0)[0]
            if word == "roll back":
                return "rolled back", minute, total
            if word == "continue":
                break
            if minute >= max_minutes:
                return "undecided", minute, total
    return "released", minute, total

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `r.binomial(k, p_new)` | how many of `k` requests fail, by chance |
# | `n >= 50` | no decision before 50 requests of the new version |
# | `break` | this stage passed: go to the next share |
# | `max_minutes` | after 4 hours, stop and call it undecided |
#
# **Predict.** The new version has 5% errors and the old one 4%. Is it stopped?

# %%
# CORE: 150 rollouts for each true error rate. The old version has 4%.
r = np.random.default_rng(3)
print("true error rate   released   rolled back   undecided   "
      "minutes (median)   requests exposed (median)")
for p_new in (0.04, 0.05, 0.06, 0.08, 0.15):
    out = [rollout(p_new, r) for _ in range(150)]
    share = lambda w: np.mean([o[0] == w for o in out])
    print(f"{p_new:15.0%}   {share('released'):8.0%}   {share('rolled back'):11.0%}   "
          f"{share('undecided'):9.0%}   {np.median([o[1] for o in out]):16.0f}   "
          f"{np.median([o[2] for o in out]):25,.0f}")

# %% [markdown]
# A bad release with 15% errors is stopped after 7 minutes and 74 requests. These are
# medians: half of the runs need less.
#
# The 4% row is an equally good version. It is still rolled back in 5% of the runs.
# Looking every minute gives luck many chances (week 43).
#
# The 5% row takes the longest, 90 minutes. One point of harm lies halfway between 0 and
# +2, so each stage is close to a coin toss.
#
# The page's simulator uses another rule: it moves on after a fixed number of requests. With
# 300 requests it stops the 5% version in only about one run of three. Ours waits until it
# is sure, and pays with time.
#
# ### A run with a mistake: no canary
#
# A new version makes 12 mistakes in 100 answers. You notice after 10 minutes. The mistake
# in the code is one number: the share of users.
#
# **Predict.** How many wrong answers, if 1 of 100 people gets it? And if everybody does?

# %%
# CORE: wrong answers from the new version before anybody notices.
def wrong_answers(share, minutes=10, per_minute=1000, p_new=0.12):
    return per_minute * minutes * share * p_new

print(f"canary, share = 0.01:       {wrong_answers(0.01):7,.0f}")
print(f"mistake, share = 1.0:       {wrong_answers(1.0):7,.0f}")

# %% [markdown]
# The canary limits the harm to 12 answers instead of 1,200. These are averages, and a
# real run differs a little.
#
# ### Rollback
#
# A **rollback** goes back to the version before. It should be one switch, with no new build.

# %%
# CORE: go back to the version that was live before.
reg.release("help", previous)
print("live:", reg.live["help"])

# %% [markdown]
# **Keep this.** Give the new version to a few people first. Go back with one switch.
#
# ## 6. Notice trouble early: drift
#
# **Why now:** nothing was released, and the answers get worse.
#
# A boat that nobody rows still moves away. **Drift** is a slow change in what comes in,
# while your code stays the same.
#
# - Winter comes, and customers ask about stoves.
# - A moving model name now points somewhere else.
# - The help pages still describe last year's return rule.
#
# ### A number for "how different"
#
# Count first. In a quiet month, 50 of 100 requests were short and 50 long. Today it is 70
# short and 30 long.
#
# For each group, take the change of the share. Multiply it by the logarithm of new
# divided by old.
#
# | Group | Before, p | Today, q | Term |
# |---|---|---|---|
# | short | 0.5 | 0.7 | 0.2 × ln 1.4 = 0.067 |
# | long | 0.5 | 0.3 | (−0.2) × ln 0.6 = 0.102 |
#
# The sum is the **population-stability index**, PSI. Here it is 0.169.
#
# $$\text{PSI} = \sum_i (q_i - p_i)\,\ln\frac{q_i}{p_i}$$
#
# With ten groups we cut the quiet month so that each group holds 10% of it.

# %%
# CORE: PSI with groups that are cut from the reference data.
def psi(reference, current, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])
    p = np.bincount(np.searchsorted(edges, reference), minlength=bins) / len(reference)
    q = np.bincount(np.searchsorted(edges, current), minlength=bins) / len(current)
    p = np.maximum(p, 0.5 / len(reference))        # avoid the logarithm of 0
    q = np.maximum(q, 0.5 / len(current))
    return float(np.sum((q - p) * np.log(q / p)))

# %% [markdown]
# `edges` are the nine cut points. `bincount` counts how many values fall in each group.
#
# A second number needs no groups. For every length, ask what share of requests is
# shorter. The **KS statistic** (Kolmogorov and Smirnov) is the largest gap between the
# two answers.

# %%
# CORE: the largest vertical gap between the two "share below" curves.
def ks_statistic(a, b):
    a, b = np.sort(a), np.sort(b)
    points = np.concatenate([a, b])
    share_a = np.searchsorted(a, points, side="right") / len(a)
    share_b = np.searchsorted(b, points, side="right") / len(b)
    return float(np.max(np.abs(share_a - share_b)))

# %%
# CORE: check both on cases where we know the answer.
p, q = np.array([0.5, 0.5]), np.array([0.7, 0.3])
print("two-bin example from the page:",
      round(float(np.sum((q - p) * np.log(q / p))), 3))
print("KS of identical samples:", ks_statistic(np.arange(10), np.arange(10)),
      "  of separated samples:", ks_statistic(np.arange(10), np.arange(10) + 100))

# %% [markdown]
# Equal data give a gap of 0. Data that do not overlap give a gap of 1.
#
# ### Four weeks to compare
#
# The number we watch is the length of the prompt. Each value is one request.

# %%
# CORE: a quiet month, and four kinds of week.
reference = rng.lognormal(np.log(900), 0.7, 20_000)
week = {"no change": rng.lognormal(np.log(900), 0.7, 5000),
        "a bit longer": rng.lognormal(np.log(1050), 0.7, 5000),
        "much longer": rng.lognormal(np.log(1500), 0.7, 5000),
        "a new group": np.concatenate([rng.lognormal(np.log(900), 0.7, 4250),
                                       rng.lognormal(np.log(6000), 0.2, 750)])}

# %%
# PICTURE: each week on top of the quiet month.
draw_lengths(reference, week)

# %% [markdown]
# "A new group" keeps most requests and adds a second hill of very long ones.
#
# **Predict.** Which of the three changed weeks gets the largest PSI?

# %%
# CORE: both numbers for each week, and the KS limit that luck rarely passes.
print("                  PSI      KS    KS limit (5%)")
for name, x in week.items():
    # 1.36 comes from a printed table for this statistic (5 in 100)
    limit = 1.36 * math.sqrt(1 / len(reference) + 1 / len(x))
    print(f"{name:14s} {psi(reference, x):6.3f}  "
          f"{ks_statistic(reference, x):6.3f}   {limit:6.3f}")

# %%
# PICTURE: where the largest gap between the curves is.
draw_curves(reference, week, ["a bit longer", "much longer", "a new group"])

# %% [markdown]
# A common rule reads a PSI below 0.1 as little change, and above 0.25 as large. "Much
# longer" is large, and "a new group" lies between.
#
# The KS limit is what two samples from the same source pass only 5 times in 100. With
# 5,000 values, even "a bit longer" is over it.
#
# So the change is real. Whether it matters is another question.
#
# ### False alarms
#
# Now nothing changes at all. Each "day" is a new sample from the same source.
# **Predict:** with 100 requests a day, how often is the PSI above 0.1?

# %%
# CORE: 200 quiet days for each number of requests.
days = {}
print("per day   mean PSI   (bins-1)/n   days above 0.1")
for n in (100, 300, 1000, 5000):
    x = np.array([psi(reference, rng.lognormal(np.log(900), 0.7, n))
                  for _ in range(200)])
    days[n] = x
    print(f"{n:7d}   {x.mean():8.4f}   {9 / n:10.4f}   {(x > 0.1).mean():10.0%}")

# %%
# PICTURE: every day as one dot.
draw_psi_days(days)

# %% [markdown]
# With 100 requests a day, 42% of the quiet days raise an alarm. That is a mistake in the
# setup, not drift.
#
# Luck alone gives a PSI of about (groups − 1) / requests. With ten groups and 100
# requests, that is 0.09, almost the alarm line.

# %%
# CORE: the repair: more requests a day, or a higher line.
print(f"300 requests, line 0.1:  {(days[300] > 0.1).mean():.1%} of days raise an alarm")
wide = (days[100] > 0.25).mean()
print(f"100 requests, line 0.25: {wide:.1%} of days raise an alarm")

# %% [markdown]
# A higher line has a price: small real changes stay unseen. Test your line on a quiet
# month before you use it.
#
# **Keep this.** Drift says different, not worse. Look at examples.
#
# ## 7. Notice trouble early: budget and incidents
#
# **Why now:** which alarm may wake a person at night?
#
# A **dashboard** is one screen with the numbers that users feel: errors, slowness,
# failed checks and cost. An **alert** should wake somebody only if a person must act now.
#
# ### The error budget
#
# The goal is that 99% of requests succeed. So 1% may fail, and that 1% is the
# **error budget**.
#
# Think of 30 coins for 30 days. One coin a day lasts the month. Nine coins a day are
# gone in little more than 3 days.
#
# The **burn rate** is how fast you spend: the error rate divided by the allowed rate.
#
# Harbor's assistant gets 20,000 requests a day. On day 12 a bad release fails 9% of them.

# %%
# CORE: a month of failures: 0.6% on normal days, 9% on day 12.
per_day, objective = 20_000, 0.99
rate = np.full(30, 0.006)
rate[11] = 0.09                          # day 12: a bad release, found in the evening
bad = rng.binomial(per_day, rate)

# %%
# PICTURE: the failures of each day.
draw_failures(bad)

# %% [markdown]
# **Predict.** After day 30, is any budget left?

# %%
# CORE: the budget, what is left after each day, and the burn rate.
budget = (1 - objective) * per_day * 30
left = 1 - bad.cumsum() / budget
burn = bad / per_day / (1 - objective)
print(f"budget {budget:,.0f} failures.  burn rate on a normal day "
      f"{np.median(burn):.1f}, on day 12 {burn[11]:.1f}")
print(f"day 12 used {bad[11] / budget:.0%} of the month's budget in one day; "
      f"{left[-1]:.0%} is left at the end")

# %%
# PICTURE: the budget that is left, day by day.
draw_budget(left)

# %% [markdown]
# The burn rate on day 12 is 8.9, not exactly 9, because the failures are drawn by chance.
# At 9% errors all month, the budget would be gone in little more than 3 days.
#
# So a burn rate of 9 is a reason to wake somebody. A rate a little above 1 can wait until
# Monday. While budget is left, release freely; when it is gone, ship only repairs.
#
# ### When something goes wrong
#
# 1. **Stop the harm:** roll back, or turn the feature off.
# 2. **Tell** the people who are affected.
# 3. **Save** the traces.
# 4. **Then** look for the cause.
# 5. **Review** without blame: what made the mistake easy, and the discovery slow?
#
# Each change from the review gets an owner and a date. One change is nearly always the
# same: add the failed case to the evaluation set.
#
# **Keep this.** Stop the harm first. Understand it later. Then add the case to the test.
#
# ## On your own machine
#
# There is an open standard for traces, called OpenTelemetry, and many tools accept its
# data. The sketch below is not run here.
#
# It needs the OpenTelemetry Python packages and a configured exporter.
#
# ```python
# from opentelemetry import trace
#
# tracer = trace.get_tracer("harbor.assistant")
#
# with tracer.start_as_current_span("model turn 1") as span:
#     reply = client.generate(model=PINNED_MODEL, prompt=prompt)   # your provider's call
#     span.set_attribute("release", RELEASE_ID)
#     span.set_attribute("input_tokens", reply.usage.input_tokens)
#     span.set_attribute("output_tokens", reply.usage.output_tokens)
# ```
#
# ## Recap
#
# | Question | Tool |
# |---|---|
# | Where did the time go? | a trace of spans, with private data removed |
# | Where did the money go? | tokens times price, summed by feature and customer |
# | What was running? | one release number over prompt, model, settings and index |
# | May the change go out? | snapshot test, hard checks, gate with a margin |
# | Is it safe for users? | shadow, canary, rollback |
# | Did the inputs change? | PSI and KS, with a line tested on a quiet month |
# | May this alarm wake us? | error budget and burn rate |
#
# Gates, drift alarms and canaries all compare two noisy samples. State the margin and the
# sample size.
#
# Next: the practice notebook.
