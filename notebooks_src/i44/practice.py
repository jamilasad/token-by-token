# %% [markdown]
# # Industry week 44 · Practice: running a language-model product
#
# Seven exercises. The last one is an incident for you to solve.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import collections
import hashlib
import json
import math
from contextlib import contextmanager
import numpy as np

# %% [markdown]
# ## Exercise 1 · Nested spans
#
# Complete the `span` context manager. It must
#
# - create a dict with the keys `name`, `parent` (the **name** of the enclosing span, or `None`), `start`, `end` and `status`;
# - set `status` to `"ok"`, or to `"error"` if the block raised an exception, and let the exception continue;
# - append the dict to `self.finished` when the block ends, whatever happened.
#
# The lesson's `Tracer` is different. Here `parent` is a name, not an id. `status` is only `"ok"` or `"error"`.
#
# <details><summary>Hint</summary>
#
# Push the dict on `self.stack`, then `try: yield s`, `except Exception: ...; raise`, `finally: ...`. The `finally` part sets the end time, pops the stack and appends.
#
# </details>

# %%
class Tracer:
    def __init__(self, clock):
        self.clock, self.stack, self.finished = clock, [], []

    @contextmanager
    def span(self, name):
        ### BEGIN SOLUTION
        s = {"name": name, "parent": self.stack[-1]["name"] if self.stack else None, "start": self.clock(), "end": None, "status": "ok"}
        self.stack.append(s)
        try:
            yield s
        except Exception:
            s["status"] = "error"
            raise
        finally:
            s["end"] = self.clock()
            self.stack.pop()
            self.finished.append(s)
        ### END SOLUTION

# %%
ticks = iter(range(100))
t = Tracer(lambda: next(ticks))
with t.span("request"):
    with t.span("search"):
        pass
    try:
        with t.span("tool"):
            raise TimeoutError("too slow")
    except TimeoutError:
        pass
    with t.span("model"):
        pass
got = {s["name"]: s for s in t.finished}
assert [s["name"] for s in t.finished] == ["search", "tool", "model", "request"], "spans are recorded when they end, so the outer one comes last"
assert got["request"]["parent"] is None and all(got[n]["parent"] == "request" for n in ("search", "tool", "model")), "check the parents"
assert got["tool"]["status"] == "error" and got["model"]["status"] == "ok", "a failed block has status 'error', and later spans are unaffected"
assert got["request"]["status"] == "ok", "the error was handled inside the request"
assert got["request"]["start"] < got["search"]["start"] < got["search"]["end"] < got["request"]["end"], "times should nest"
assert t.stack == [], "the stack must be empty at the end, even after an error"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Where did the time go?
#
# A parent span contains the time of its children, so the longest span is always the root, which tells you nothing. The **self time** of a span is its duration minus the durations of its direct children. Write `self_times(spans)`, which returns a dict from span id to self time. Each span is a dict with `id`, `parent` (an id or `None`), `start` and `end`. Children of one parent do not overlap here.

# %%
def self_times(spans):
    ### BEGIN SOLUTION
    out = {s["id"]: s["end"] - s["start"] for s in spans}
    for s in spans:
        if s["parent"] is not None:
            out[s["parent"]] -= s["end"] - s["start"]
    return out
    ### END SOLUTION

# %%
spans = [dict(id=1, parent=None, name="request", start=0.0, end=8.0), dict(id=2, parent=1, name="search", start=0.5, end=1.0),
         dict(id=3, parent=1, name="tool", start=1.0, end=4.0), dict(id=4, parent=3, name="attempt 1", start=1.0, end=3.0),
         dict(id=5, parent=3, name="attempt 2", start=3.0, end=3.5), dict(id=6, parent=1, name="model", start=4.0, end=7.0)]
st = self_times(spans)
assert np.isclose(st[2], 0.5) and np.isclose(st[6], 3.0), "a span without children keeps its whole duration"
assert np.isclose(st[3], 0.5), "tool: 3.0 s minus the two attempts (2.0 and 0.5) leaves 0.5"
assert np.isclose(st[1], 1.5), "request: subtract direct children only, not grandchildren"
assert np.isclose(sum(st.values()), 8.0), "self times add up to the duration of the root"
print("✓ Exercise 2   uncovered time in the request itself:", st[1], "s")

# %% [markdown]
# ## Exercise 3 · Cost per resolved conversation
#
# `calls` is a list of dicts with `conversation`, `model`, `input_tokens` and `output_tokens`. `resolved` is the set of conversations that ended well. `prices` maps a model to (input price, output price) in dollars per million tokens.
#
# Write `cost_per_resolution(calls, resolved, prices)`: the total cost of **all** calls, including those of conversations that failed, divided by the number of resolved conversations. Return `math.inf` if none was resolved.

# %%
def cost_per_resolution(calls, resolved, prices):
    ### BEGIN SOLUTION
    total = 0.0
    for c in calls:
        p_in, p_out = prices[c["model"]]
        total += (c["input_tokens"] * p_in + c["output_tokens"] * p_out) / 1e6
    return total / len(resolved) if resolved else math.inf
    ### END SOLUTION

# %%
prices = {"strong": (4.0, 16.0), "small": (0.4, 1.6)}
def conversations(model, n, turns):
    return [dict(conversation=i, model=model, input_tokens=2000, output_tokens=250) for i in range(n) for _ in range(turns)]

strong = cost_per_resolution(conversations("strong", 100, 2), set(range(80)), prices)
small = cost_per_resolution(conversations("small", 100, 5), set(range(40)), prices)
assert np.isclose(strong, 200 * 0.012 / 80), "200 calls at 0.012 dollars, 80 resolved"
assert np.isclose(small, 500 * 0.0012 / 40), "500 calls at 0.0012 dollars, 40 resolved"
assert cost_per_resolution(conversations("small", 3, 1), set(), prices) == math.inf, "nothing resolved: infinite cost per resolution"
print(f"✓ Exercise 3   price per call differs 10 times, cost per resolution only {strong / small:.0f} times")

# %% [markdown]
# ## Exercise 4 · Releases you can undo
#
# A release bundles everything that can change an answer. Write two methods:
#
# - `deploy(config)`: compute an id, the first 10 characters of the SHA-256 hash of `json.dumps(config, sort_keys=True)`. Store the config under that id, and make it live by appending the id to `self.history`. If it is already live, change nothing. Return the id.
# - `rollback()`: remove the current release from the history, so that the one before is live again, and return the id that is live now. If there is nothing to go back to, raise a `RuntimeError`.
#
# A stored config must not change if the caller later modifies the dict that was passed in.
#
# <details><summary>Hint</summary>
#
# `json.loads(json.dumps(config))` makes an independent copy.
#
# </details>

# %%
class Releases:
    def __init__(self):
        self.configs, self.history = {}, []

    @property
    def live(self):
        return self.history[-1] if self.history else None

    def deploy(self, config):
        ### BEGIN SOLUTION
        text = json.dumps(config, sort_keys=True)
        rid = hashlib.sha256(text.encode()).hexdigest()[:10]
        self.configs[rid] = json.loads(text)
        if self.live != rid:
            self.history.append(rid)
        return rid
        ### END SOLUTION

    def rollback(self):
        ### BEGIN SOLUTION
        if len(self.history) < 2:
            raise RuntimeError("no earlier release")
        self.history.pop()
        return self.live
        ### END SOLUTION

# %%
rel = Releases()
cfg = {"prompt": "Answer from the pages.", "model": "small-2026-01-15", "settings": {"temperature": 0.2}, "index": "2026-06-01"}
r1 = rel.deploy(cfg)
assert len(r1) == 10 and rel.live == r1, "deploy returns a 10-character id and makes it live"
assert rel.deploy({"index": "2026-06-01", "settings": {"temperature": 0.2}, "model": "small-2026-01-15", "prompt": "Answer from the pages."}) == r1, "the order of keys must not matter"
assert len(rel.history) == 1, "deploying the live release again changes nothing"
cfg["settings"]["temperature"] = 0.9
assert rel.configs[r1]["settings"]["temperature"] == 0.2, "a stored release must never change"
r2 = rel.deploy(cfg)
assert r2 != r1 and rel.live == r2, "a changed setting is a new release"
assert rel.rollback() == r1 == rel.live, "rollback returns to the release before"
try:
    rel.rollback(); raise AssertionError("rolling back past the first release must raise RuntimeError")
except RuntimeError:
    pass
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Two drift statistics
#
# Write both.
#
# - `psi(p, q)` for two arrays of bin shares: $\sum_i (q_i - p_i)\ln(q_i/p_i)$. Replace every share below `1e-4` by `1e-4` first, so that empty bins do not give infinity.
# - `ks(a, b)` for two samples: the largest absolute difference between their cumulative curves, checked at every observed value.
#
# The lesson's `psi` takes two samples and makes the bins itself. This `psi` takes the bin shares.
#
# <details><summary>Hint</summary>
#
# For sorted `a`, `np.searchsorted(a, x, side="right") / len(a)` is the share of `a` that is at most `x`.
#
# </details>

# %%
def psi(p, q):
    ### BEGIN SOLUTION
    p, q = np.maximum(p, 1e-4), np.maximum(q, 1e-4)
    return float(np.sum((q - p) * np.log(q / p)))
    ### END SOLUTION

def ks(a, b):
    ### BEGIN SOLUTION
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, x, side="right") / len(a) - np.searchsorted(b, x, side="right") / len(b)).max())
    ### END SOLUTION

# %%
half = np.array([0.5, 0.5])
assert np.isclose(psi(half, np.array([0.7, 0.3])), 0.2 * np.log(1.4) - 0.2 * np.log(0.6)), "check the formula on the two-bin example"
assert psi(half, half) == 0, "no change gives 0"
assert np.isclose(psi(half, np.array([0.7, 0.3])), psi(np.array([0.7, 0.3]), half)), "PSI is symmetric"
assert np.isfinite(psi(half, np.array([1.0, 0.0]))), "an empty bin must not give infinity"
assert np.isclose(ks([1, 2, 3, 4], [3, 4, 5, 6]), 0.5), "at 2, half of the first sample and none of the second lie below"
assert ks([1, 1, 2], [1, 1, 2]) == 0, "equal samples with ties give 0"
rng = np.random.default_rng(0)
assert ks(rng.normal(size=5000), rng.normal(size=5000)) < 0.04 < 0.15 < ks(rng.normal(size=5000), rng.normal(0.5, 1, 5000)), "a shift of half a standard deviation should stand out"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · When to page someone
#
# Alerting on a single bad minute wakes people for nothing. Alerting on a daily average comes too late. A common pattern uses **two windows**: page when the burn rate is high over a long window *and* over a short one. The long one shows that it matters, and the short one shows that it is still happening.
#
# Write `should_page(bad, total, objective, long, short, limit)`. `bad` and `total` are arrays with one entry per minute, the last entry being now. Return `True` if the burn rate exceeds `limit` over the last `long` minutes and also over the last `short` minutes. The burn rate is the error rate in the window divided by `1 - objective`.

# %%
def should_page(bad, total, objective, long=60, short=5, limit=10):
    ### BEGIN SOLUTION
    def burn(minutes):
        return (np.sum(bad[-minutes:]) / np.sum(total[-minutes:])) / (1 - objective)
    return bool(burn(long) > limit and burn(short) > limit)
    ### END SOLUTION

# %%
total = np.full(120, 100)
calm = np.ones(120)                                                    # 1% errors, objective 99%: burn rate 1
blip, over, ongoing = calm.copy(), calm.copy(), calm.copy()
blip[-3:] = 40                                                         # a bad spike in the last 3 minutes
over[60:100] = 40                                                      # 40 bad minutes that ended 20 minutes ago
ongoing[-30:] = 40                                                     # bad for the last 30 minutes
assert should_page(calm, total, 0.99) is False, "normal errors must not page"
assert should_page(blip, total, 0.99) is False, "a short spike does not exceed the limit over the long window"
assert should_page(over, total, 0.99) is False, "it is over: the short window is calm"
assert should_page(ongoing, total, 0.99) is True, "30 minutes at 40% errors, still going: page"
first = next(m for m in range(1, 60) if should_page(np.concatenate([calm, np.full(m, 40)]), np.full(120 + m, 100), 0.99))
print(f"✓ Exercise 6   at 40% errors this rule pages after {first} minutes")

# %% [markdown]
# ## Exercise 7 · The incident
#
# A small open task. Yesterday the rate of bad answers rose. Below are 40,000 request records with four fields: `feature`, `model` (the exact version that answered), `region` and `hour`. Three changes happened yesterday: a new region was opened, the moving model name began to point to a new version for part of the traffic, and a campaign brought a wave of help-chat traffic.
#
# 1. Write `bad_rate_by(*fields)`, which returns a dict from a tuple of field values to `(number of requests, bad rate)`.
# 2. Explore: first by one field, then by two fields together.
# 3. Set `culprit` to a dict with the smallest set of field values that explains the rise, for example `{"region": "north"}`.
#
# <details><summary>Hint</summary>
#
# One field at a time shows more than one suspicious value, because the fields are mixed unevenly. Print `bad_rate_by("feature", "model")` and compare within each row and column.
#
# </details>

# %%
rng = np.random.default_rng(11)
N = 40_000
hour = rng.integers(0, 24, N)
region = np.where((rng.random(N) < 0.15) & (hour >= 8), "north", "south")
feature = np.where(rng.random(N) < np.where(region == "north", 0.55, 0.15), "order agent", "help chat")
model = np.where((hour >= 10) & (rng.random(N) < 0.5), "v2", "v1")
true_rate = np.where((feature == "order agent") & (model == "v2"), 0.22, 0.03)
records = [dict(feature=str(f), model=str(m), region=str(g), hour=int(h), bad=bool(b)) for f, m, g, h, b in zip(feature, model, region, hour, rng.random(N) < true_rate)]
print(f"bad answers overall: {np.mean([x['bad'] for x in records]):.1%}, usually 3%")

def bad_rate_by(*fields):
    ### BEGIN SOLUTION
    groups = collections.defaultdict(list)
    for x in records:
        groups[tuple(x[f] for f in fields)].append(x["bad"])
    return {k: (len(v), sum(v) / len(v)) for k, v in sorted(groups.items())}
    ### END SOLUTION

### BEGIN SOLUTION
for fields in (("region",), ("model",), ("feature",), ("feature", "model"), ("feature", "model", "region")):
    for key, (n, rate) in bad_rate_by(*fields).items():
        print(f"{str(key):36s} {n:6d}   {rate:5.1%}")
    print()
culprit = {"feature": "order agent", "model": "v2"}
### END SOLUTION

# %%
table = bad_rate_by("feature", "model")
assert sum(n for n, _ in table.values()) == N, "every record belongs to exactly one group"
assert bad_rate_by("region")[("north",)][1] > 1.5 * bad_rate_by("region")[("south",)][1], "region should look suspicious on its own: check your rates"
assert set(culprit) == {"feature", "model"}, "look at two fields together: which pair explains the rise, and is region still needed?"
inside = [x["bad"] for x in records if all(x[k] == v for k, v in culprit.items())]
outside = [x["bad"] for x in records if not all(x[k] == v for k, v in culprit.items())]
print(f"inside your group {np.mean(inside):.1%}, everywhere else {np.mean(outside):.1%}")
assert np.mean(inside) > 0.15 and np.mean(outside) < 0.04, "your group should hold the problem, and the rest should look normal"
print("✓ Exercise 7   the new region was innocent: it only uses the order agent more")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** You have solved the incident of Exercise 7. Write the first action you would take, one change that would have prevented it, and one that would have shortened it.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** First action: send the order agent back to version v1 (stop the harm before studying it). Prevention: call the model by its pinned version, so that v2 arrives as a release and must pass the evaluation gate, with order-agent cases in the set. Faster detection: an alert on the bad-answer rate split by feature and model version, because the overall rate rose by only about one point. The failing traces go into the evaluation set.
# <!-- END SOLUTION -->
#
# **B.** The security team asks you to stop storing any prompt text. The support team says that they cannot debug without it. Suggest a policy.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Keep numbers and identifiers for every request (tokens, versions, status, document ids, a hash of the prompt). Store redacted text only for a small random sample and for requests that failed or were rated badly, with access limited to named people and automatic deletion after a fixed number of days. Record who read what. Tell users about it in the privacy notice.
# <!-- END SOLUTION -->
#
# **C.** A PSI alert fires on answer length on the morning after a release that asked for shorter answers. Is the alert wrong? What should change?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The alert is right, since the distribution did change, and it is of no use, since the change was intended. After a release that is meant to change a monitored number, reset the reference period to data from the new release. Marking releases on the chart lets anyone see the cause in seconds.
# <!-- END SOLUTION -->
