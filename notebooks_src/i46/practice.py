# %% [markdown]
# # Industry week 46 · Practice: production RAG and agents
#
# Seven exercises. In each one you write a small piece of production machinery yourself.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import hashlib
import json

import numpy as np

# %% [markdown]
# ## Exercise 1 · Plan a sync run
#
# `source` maps document ids to dictionaries with `text` and `groups` (a list). `known` maps ids to the fingerprint stored at the last run. Write
#
# - `fingerprint(doc)`: a string that changes when the text **or** the set of groups changes, but not when the same groups are listed in another order;
# - `plan(source, known)`: a dictionary with the sorted lists `new`, `changed` and `deleted`.
#
# <details><summary>Hint</summary>
#
# `json.dumps([doc["text"], sorted(doc["groups"])])` gives a stable string to pass to `hashlib.sha256(...encode()).hexdigest()`.
#
# </details>

# %%
def fingerprint(doc):
    ### BEGIN SOLUTION
    return hashlib.sha256(json.dumps([doc["text"], sorted(doc["groups"])]).encode()).hexdigest()
    ### END SOLUTION

def plan(source, known):
    ### BEGIN SOLUTION
    now = {d: fingerprint(doc) for d, doc in source.items()}
    return {
        "new": sorted(d for d in now if d not in known),
        "changed": sorted(d for d in now if d in known and known[d] != now[d]),
        "deleted": sorted(d for d in known if d not in now),
    }
    ### END SOLUTION

# %%
old = {"a": {"text": "one", "groups": ["x", "y"]}, "b": {"text": "two", "groups": ["x"]}, "c": {"text": "three", "groups": ["x"]}, "d": {"text": "four", "groups": ["x"]}}
known = {d: fingerprint(doc) for d, doc in old.items()}
new = {"a": {"text": "one", "groups": ["y", "x"]}, "b": {"text": "two!", "groups": ["x"]}, "c": {"text": "three", "groups": ["x", "z"]}, "e": {"text": "five", "groups": ["x"]}}
p = plan(new, known)
assert plan(old, known) == {"new": [], "changed": [], "deleted": []}, "nothing changed, so there should be no work"
assert p["new"] == ["e"] and p["deleted"] == ["d"], f"unexpected plan {p}"
assert "c" in p["changed"], "a change of rights must count as a change"
assert "a" not in p["changed"], "the order in which groups are listed must not matter"
assert p["changed"] == ["b", "c"]
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Search only what the user may read
#
# `vectors` has shape `(n, d)`, `doc_groups` is a list of `n` sets, `user_groups` is a set and `q` is a vector. Write `search(vectors, doc_groups, user_groups, q, k)`, which returns the row numbers of the `k` highest dot products **among the rows the user may read**, best first. Return fewer only if fewer are allowed.

# %%
def search(vectors, doc_groups, user_groups, q, k):
    ### BEGIN SOLUTION
    allowed = [i for i, g in enumerate(doc_groups) if g & user_groups]
    allowed.sort(key=lambda i: -(vectors[i] @ q))
    return allowed[:k]
    ### END SOLUTION

# %%
V = np.array([[1.0, 0.0], [0.9, 0.1], [0.5, 0.5], [0.1, 0.9], [0.8, 0.0]])
G = [{"hr"}, {"hr", "staff"}, {"staff"}, {"staff"}, {"board"}]
q = np.array([1.0, 0.0])
assert search(V, G, {"staff"}, q, 2) == [1, 2], "best allowed rows, best first"
assert search(V, G, {"board", "hr"}, q, 2) == [0, 1]
assert search(V, G, {"nobody"}, q, 3) == [], "no rights, no results"
assert len(search(V, G, {"staff"}, q, 10)) == 3, "return all that are allowed when k is larger"
r = np.random.default_rng(0)
for _ in range(200):
    n = 30; v = r.normal(size=(n, 4)); g = [{"abc"[j] for j in r.choice(3, r.integers(1, 3), replace=False)} for _ in range(n)]
    u = {"abc"[r.integers(3)]}; got = search(v, g, u, v[0], 5)
    assert all(g[i] & u for i in got), "a forbidden row was returned"
    assert len(got) == min(5, sum(bool(x & u) for x in g)), "allowed rows were available but not returned"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Choose the sync interval
#
# A source changes `edits_per_day` times a day at random. A run takes `p` hours to publish. You want the chance that an answer is out of date to be at most `target`. With $\lambda$ in edits per hour,
#
# $$P(\text{stale}) = 1 - e^{-\lambda p}\,\frac{1 - e^{-\lambda T}}{\lambda T}$$
#
# Write `p_stale(T, p, edits_per_day)` and `longest_interval(options, p, edits_per_day, target)`, which returns the largest interval in the list `options` that meets the target, or `None` if none does.

# %%
def p_stale(T, p, edits_per_day):
    ### BEGIN SOLUTION
    lam = edits_per_day / 24
    return 1 - np.exp(-lam * p) * (1 - np.exp(-lam * T)) / (lam * T)
    ### END SOLUTION

def longest_interval(options, p, edits_per_day, target):
    ### BEGIN SOLUTION
    good = [T for T in options if p_stale(T, p, edits_per_day) <= target]
    return max(good) if good else None
    ### END SOLUTION

# %%
options = [0.25, 1, 4, 12, 24]
assert np.isclose(p_stale(24, 0, 1), 1 - (1 - np.exp(-1))), "one edit a day, nightly run: about 0.37 (did you convert to edits per hour?)"
assert longest_interval(options, 0.0, 1, 0.05) == 1
assert longest_interval(options, 0.0, 0.1, 0.05) == 24, "a source that rarely changes can wait"
assert longest_interval(options, 6.0, 1, 0.05) is None, "when processing takes six hours, no interval helps"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Retry what can be retried
#
# Write `retry(fn, attempts, pause)`. Call `fn()`.
#
# - On success return its result.
# - On `Temporary`, call `pause(seconds)` with 1, 2, 4, … and try again, up to `attempts` calls in total. Then let the last error through. Do not pause after the last attempt.
# - On any other error, let it through at once.

# %%
class Temporary(Exception):
    pass

def retry(fn, attempts, pause):
    ### BEGIN SOLUTION
    for i in range(attempts):
        try:
            return fn()
        except Temporary:
            if i == attempts - 1:
                raise
            pause(2 ** i)
    ### END SOLUTION

# %%
class Flaky:
    def __init__(self, failures, error=Temporary):
        self.failures, self.error, self.calls = failures, error, 0
    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error("not now")
        return "ok"

pauses = []
f = Flaky(3)
assert retry(f, 5, pauses.append) == "ok" and f.calls == 4
assert pauses == [1, 2, 4], f"pauses should double, got {pauses}"
pauses.clear(); f = Flaky(9)
try:
    retry(f, 3, pauses.append); assert False, "the last error should come through"
except Temporary:
    pass
assert f.calls == 3 and pauses == [1, 2], "exactly three calls, and no pause after the last one"
pauses.clear(); f = Flaky(1, ValueError)
try:
    retry(f, 3, pauses.append); assert False, "a permanent error should come through"
except ValueError:
    pass
assert f.calls == 1 and pauses == [], "do not retry an error that will not go away"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · A service that recognizes repeats
#
# Complete `Courier.book(order, key)`. The first call with a key makes a booking (append the order to `self.bookings`) and returns the string `"booking-N"`, where N counts bookings from 1. A later call with the **same key and the same order** returns the earlier answer and books nothing. The same key with a **different** order is a programming mistake: raise `ValueError`.

# %%
class Courier:
    def __init__(self):
        self.bookings, self.seen = [], {}

    def book(self, order, key):
        ### BEGIN SOLUTION
        if key in self.seen:
            earlier_order, answer = self.seen[key]
            if earlier_order != order:
                raise ValueError("this key was used for another order")
            return answer
        self.bookings.append(order)
        answer = f"booking-{len(self.bookings)}"
        self.seen[key] = (order, answer)
        return answer
        ### END SOLUTION

# %%
c = Courier()
assert c.book(1182, "run81:book") == "booking-1"
assert c.book(1182, "run81:book") == "booking-1", "a repeat gets the earlier answer"
assert c.bookings == [1182], "a repeat must not book again"
assert c.book(1182, "run95:book") == "booking-2", "a new key is a new request, even for the same order"
try:
    c.book(7, "run81:book"); assert False, "the same key for a different order should raise ValueError"
except ValueError:
    pass
assert c.bookings == [1182, 1182]
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Resume after a crash
#
# Write `run(run_id, steps, journal)`. `steps` is a list of `(name, function)` pairs, `journal` is a dictionary that survives crashes. Rules:
#
# - `journal[run_id]` is a dictionary from step name to saved result. Create it if it is missing.
# - Skip steps that already have a saved result.
# - Call each remaining step as `function(results, key)`, where `results` holds everything saved so far for this run and `key` is `"run_id:name"`. Save its result **before** going on.
# - Return the dictionary of results.
#
# Errors raised by a step should pass through; that is the crash.

# %%
def run(run_id, steps, journal):
    ### BEGIN SOLUTION
    results = journal.setdefault(run_id, {})
    for name, fn in steps:
        if name not in results:
            results[name] = fn(results, f"{run_id}:{name}")
    return results
    ### END SOLUTION

# %%
def build(courier, trace, die_in=None):
    def reserve(results, key):
        trace.append("reserve"); return "item-9"
    def book(results, key):
        answer = courier.book(results["reserve"], key)
        if die_in == "book":
            raise RuntimeError("killed after the booking, before saving")
        trace.append("book"); return answer
    def email(results, key):
        trace.append("email"); return f"told the customer about {results['book']}"
    return [("reserve", reserve), ("book", book), ("email", email)]

courier, journal, trace = Courier(), {}, []
try:
    run("r1", build(courier, trace, die_in="book"), journal); assert False, "the crash should pass through"
except RuntimeError:
    pass
assert journal["r1"] == {"reserve": "item-9"}, "finished steps must be saved, the crashed one must not"
out = run("r1", build(courier, trace), journal)
assert trace == ["reserve", "book", "email"], f"the reserve step must not run twice: {trace}"
assert courier.bookings == ["item-9"], "one booking only: is the key the same on both attempts?"
assert out["email"] == "told the customer about booking-1"
run("r1", build(courier, trace), journal)
assert len(trace) == 3, "running a finished workflow again should do nothing"
run("r2", build(courier, trace), journal)
assert courier.bookings == ["item-9", "item-9"], "a different run is a different request"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Pick the step cap
#
# You logged agent runs with a very high cap. For each task you know `finish`, the step at which it succeeded (`inf` if it never did). Step `j` (counting from 1) costs `a + b * j` dollars. A task that is not solved costs `handoff` dollars, because a person has to do it.
#
# Write `total_cost(finish, cap, a, b, handoff)`, the **average** cost per task if runs stop at success or at `cap`, whichever comes first, including handoffs. Then `best_cap(finish, caps, a, b, handoff)` returns the cap with the lowest average cost.
#
# <details><summary>Hint</summary>
#
# The number of steps used is `s = np.minimum(finish, cap)`. The cost of steps 1 to s is `a * s + b * s * (s + 1) / 2`. A task is solved if `finish <= cap`.
#
# </details>

# %%
def total_cost(finish, cap, a, b, handoff):
    ### BEGIN SOLUTION
    finish = np.asarray(finish, dtype=float)
    s = np.minimum(finish, cap)
    return float(np.mean(a * s + b * s * (s + 1) / 2 + handoff * (finish > cap)))
    ### END SOLUTION

def best_cap(finish, caps, a, b, handoff):
    ### BEGIN SOLUTION
    return min(caps, key=lambda c: total_cost(finish, c, a, b, handoff))
    ### END SOLUTION

# %%
assert np.isclose(total_cost([2, np.inf], 3, 1.0, 0.0, 10.0), (2 + 3 + 10) / 2), "solved after 2 steps, and 3 wasted steps plus a handoff"
assert np.isclose(total_cost([3], 5, 0.0, 1.0, 10.0), 1 + 2 + 3), "later steps cost more"
rng = np.random.default_rng(0)
finish = rng.negative_binomial(6, 0.6, 3000) + 6.0
finish[rng.random(3000) < 0.2] = np.inf
caps = range(1, 41)
cheap, dear = best_cap(finish, caps, 0.01, 0.002, 0.8), best_cap(finish, caps, 0.01, 0.002, 5.0)
print(f"best cap when a handoff costs 0.80 dollars: {cheap};  when it costs 5 dollars: {dear}")
assert dear > cheap, "the more expensive a failure is, the longer it pays to let the agent try"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write a few sentences for each, then compare with the solutions notebook.
#
# **A.** A team filters forbidden chunks after the search, and to make up for missing results they fetch 100 and keep the best 5 allowed ones. When does this work, and when does it fail?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It works when most users can read a fair share of what matches: with 20 percent allowed, about 20 of the 100 remain. It fails for people with narrow rights. With 1 percent allowed, one chunk is left on average and often none, although good allowed ones may sit at position 300. It also fails worst for topics where nearly everything is restricted. Filtering inside the search does not have this problem.
# <!-- END SOLUTION -->
#
# **B.** Your workflow engine resumes runs correctly, but one step asks a model to choose between two couriers. Why must the model's choice be saved like any other result?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The model may choose differently the second time. If courier A was already booked and the resumed run now picks courier B, the key for the booking step belongs to a different request, or a second courier is booked. Saving the choice makes the rest of the run follow the path that already has effects in the world.
# <!-- END SOLUTION -->
#
# **C.** A colleague wants to replace the five-step replacement workflow by an agent with five tools, because "it is more flexible". What do you ask?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Which real cases does the fixed order fail on, and how often? If the steps are the same every time, the agent adds cost, variation and new failure modes (charging before reserving, skipping the email) and gives nothing back. If a small share of cases does need judgment, keep the workflow and send those cases to an agent that proposes, or to a person. Compare both designs on the same task set by final state, cost and steps before deciding.
# <!-- END SOLUTION -->
