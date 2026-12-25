# %% [markdown]
# # Industry week 46 · Production RAG and agents
#
# This notebook builds small working versions of the machinery from the lesson: an index that keeps itself current, a retriever that respects access rights, a workflow engine that survives a crash, and a harness that measures agents.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. An incremental indexer with content hashes, tombstones and a safety brake
# 2. A measurement of staleness, checked against the formula
# 3. Access-aware retrieval, with a test that tries to leak
# 4. Retries, idempotency keys and a durable workflow engine
# 5. An approval gate that can wait
# 6. An evaluation harness with step and cost budgets
#
# Everything is plain Python and NumPy. The services, the model and the clock are small stand-ins, and all prices are example values.

# %%
import hashlib
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. An index that does only the work that changed
#
# A source is a dictionary of documents. Each has a text and a list of groups that may read it. The hash covers **both**, so a change of rights counts as a change.

# %%
def fingerprint(doc):
    payload = json.dumps({"text": doc["text"], "groups": sorted(doc["groups"])}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]

a = {"text": "Holiday calendar for 2030.", "groups": ["staff"]}
b = {"text": "Holiday calendar for 2030.", "groups": ["staff", "contractors"]}
print("same document twice :", fingerprint(a) == fingerprint(dict(a)))
print("only rights changed :", fingerprint(a), "->", fingerprint(b))

# %% [markdown]
# The embedder is a stand-in: it hashes each word to one of 64 positions and counts. It captures shared words and nothing about meaning, which is enough to exercise the pipeline. We count its calls, because in real life that is the bill.

# %%
class Embedder:
    def __init__(self, name="hash-64", dim=64):
        self.name, self.dim, self.calls = name, dim, 0

    def __call__(self, text):
        self.calls += 1
        v = np.zeros(self.dim)
        for w in re.findall(r"[a-z]+", text.lower()):
            h = int(hashlib.md5((self.name + w).encode()).hexdigest(), 16)
            v[h % self.dim] += 1
        return v / (np.linalg.norm(v) or 1.0)

def chunk(text, size=12):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]

embed = Embedder()
print(chunk("one two three four five", size=2))
print("similarity of related texts  :", round(float(embed("lost parcel refund") @ embed("refund for a lost parcel")), 2))
print("similarity of unrelated texts:", round(float(embed("lost parcel refund") @ embed("holiday calendar")), 2))

# %% [markdown]
# Now the index. `sync` compares fingerprints, embeds what is new or different, and turns missing documents into tombstones. If a run would delete more than a set share of the index, it refuses: an empty source usually means a broken connector.

# %%
class Index:
    def __init__(self, embedder):
        self.embedder, self.hashes, self.chunks, self.tombstones = embedder, {}, {}, {}

    def sync(self, source, now=0, max_delete_share=0.5):
        new = {d: fingerprint(doc) for d, doc in source.items()}
        changed = [d for d, h in new.items() if self.hashes.get(d) != h]
        gone = [d for d in self.hashes if d not in new]
        if self.hashes and len(gone) / len(self.hashes) > max_delete_share:
            raise RuntimeError(f"refusing to delete {len(gone)} of {len(self.hashes)} documents")
        for d in changed:
            doc = source[d]
            self.chunks[d] = [{"doc": d, "text": c, "groups": frozenset(doc["groups"]), "vec": self.embedder(c),
                               "model": self.embedder.name} for c in chunk(doc["text"])]
            self.hashes[d] = new[d]
            self.tombstones.pop(d, None)
        for d in gone:
            self.tombstones[d] = now                  # hidden at once, remembered until every copy has seen it
            del self.hashes[d], self.chunks[d]
        return {"embedded": len(changed), "deleted": len(gone), "unchanged": len(new) - len(changed)}

    def all_chunks(self):
        return [c for cs in self.chunks.values() for c in cs]

TOPICS = ["refund rules for lost parcels", "courier outage plan", "holiday calendar", "salary bands", "expense rules", "tracker release plan"]
source = {f"doc{i:03d}": {"text": f"{TOPICS[i % 6]} section {i} " + "detail " * int(rng.integers(3, 30)), "groups": ["hr"] if i % 6 == 3 else ["staff"]}
          for i in range(300)}
index = Index(embed)
embed.calls = 0
print("first run :", index.sync(source), " embedding calls:", embed.calls)
embed.calls = 0
print("second run:", index.sync(source), " embedding calls:", embed.calls)

# %% [markdown]
# The second run cost nothing. Now a normal day: a few edits, one change of rights, one deletion.

# %%
source["doc001"]["text"] += " updated"
source["doc007"]["text"] += " updated"
source["doc020"]["groups"] = ["hr"]                    # text unchanged, rights changed
del source["doc100"]
embed.calls = 0
print("day 2:", index.sync(source, now=2), " embedding calls:", embed.calls)
print("tombstones:", index.tombstones, "  doc020 now readable by:", set(index.chunks["doc020"][0]["groups"]))

try:
    index.sync({}, now=3)                              # the connector lost its password
except RuntimeError as e:
    print("day 3:", e)

# %% [markdown]
# ### Changing the embedding model
#
# Vectors from two models cannot be compared. The same text embedded by two versions of our embedder shows it: the similarity of a text *with itself* is far from 1.

# %%
new_embed = Embedder(name="hash-64-v2")
t = "refund rules for lost parcels"
print("v1 with v1:", round(float(embed(t) @ embed(t)), 2), "   v1 with v2:", round(float(embed(t) @ new_embed(t)), 2))

class Alias:
    """Readers ask the alias; switching models is one assignment, and so is switching back."""
    def __init__(self, live):
        self.live = live

alias = Alias(index)
second = Index(new_embed)
second.sync(source)                                    # filled in the background while the first one serves
assert second.hashes == index.hashes, "both must hold the same documents before the switch"
alias.live = second
print("live model:", alias.live.embedder.name)
alias.live = index                                     # rolled back just as quickly

# %% [markdown]
# ## 2. How stale is the index?
#
# From the lesson page: with a run every $T$ hours that needs $p$ hours to publish, and a document that changes $\lambda$ times per hour,
#
# $$P(\text{stale}) = 1 - e^{-\lambda p}\,\frac{1 - e^{-\lambda T}}{\lambda T}$$
#
# We simulate random edits and ask at random moments whether the served copy is out of date.

# %%
def stale_formula(T, p, lam):
    return 1 - np.exp(-lam * p) * (1 - np.exp(-lam * T)) / (lam * T)

def stale_simulated(T, p, lam, horizon=60000, questions=20000):
    edits = np.cumsum(rng.exponential(1 / lam, int(horizon * lam * 1.3) + 50))
    now = rng.uniform(p + T, horizon, questions)
    copy_taken = np.floor((now - p) / T) * T           # when the copy that is live now was read
    # stale if at least one edit happened after the copy was taken and before now
    return (np.searchsorted(edits, now) > np.searchsorted(edits, copy_taken)).mean()

lam = 1 / 24                                           # one edit per day
for T, p in [(24, 0), (24, 2), (4, 0.5), (1, 0.5), (0.25, 4)]:
    print(f"every {T:5.2f} h, takes {p:3.1f} h:  formula {stale_formula(T, p, lam):.3f}   simulated {stale_simulated(T, p, lam):.3f}")

# %% [markdown]
# Look at the last row. Syncing every fifteen minutes is worse than every four hours if each run takes four hours to finish. Fix the slow stage first.

# %%
Ts = np.geomspace(0.1, 48, 80)
fig, ax = plt.subplots(figsize=(6.4, 3.5))
for per_day, col in [(0.1, "#17694A"), (1, "#2747D4"), (6, "#B3261E")]:
    ax.plot(Ts, stale_formula(Ts, 0.5, per_day / 24), color=col, label=f"{per_day} edits per day")
ax.set_xscale("log"); ax.set_xticks([0.1, 1, 6, 24, 48]); ax.set_xticklabels(["0.1", "1", "6", "24", "48"])
ax.set_xlabel("sync interval in hours"); ax.set_ylabel("chance of a stale answer"); ax.legend(fontsize=8)
ax.set_title("Freshness per source (processing time 0.5 h)")
plt.show()

# %% [markdown]
# Each curve flattens on the left at the level set by the processing time. Below that point, syncing more often buys nothing.
#
# ## 3. Access-aware retrieval
#
# Three retrievers. They differ only in where the access check sits. `leaky_search` has none and relies on the model to keep quiet.

# %%
def top_k(chunks, qvec, k):
    if not chunks:
        return []
    scores = np.array([c["vec"] @ qvec for c in chunks])
    return [chunks[i] for i in np.argsort(-scores, kind="stable")[:k]]

def leaky_search(index, question, groups, k=5):
    return top_k(index.all_chunks(), index.embedder(question), k)

def post_filter(index, question, groups, k=5):
    return [c for c in leaky_search(index, question, groups, k) if c["groups"] & set(groups)]

def pre_filter(index, question, groups, k=5):
    allowed = [c for c in index.all_chunks() if c["groups"] & set(groups)]
    return top_k(allowed, index.embedder(question), k)

for f in (leaky_search, post_filter, pre_filter):
    got = f(index, "salary bands section", ["staff"])
    bad = sum(not (c["groups"] & {"staff"}) for c in got)
    print(f"{f.__name__:13s} returned {len(got)} chunks, {bad} forbidden")

# %% [markdown]
# A staff member asks about salary bands. Without a check, forbidden chunks go straight into the prompt. Filtering afterwards leaves nothing at all. Filtering first returns the five best chunks they may read.
#
# ### A test that tries to leak
#
# One example is not a proof. We generate hundreds of random users, documents and questions, and check the rule that must always hold: *every returned chunk shares a group with the user.* We also check that nobody is given fewer results than they could have had.

# %%
def access_test(search, trials=300, k=5):
    r = np.random.default_rng(1)
    names = ["staff", "hr", "eng", "board", "legal"]
    leaks = short = 0
    for _ in range(trials):
        src = {f"d{i}": {"text": f"{TOPICS[r.integers(6)]} {i}", "groups": [names[j] for j in r.choice(5, size=r.integers(1, 3), replace=False)]} for i in range(25)}
        idx = Index(embed); idx.sync(src)
        user = {names[j] for j in r.choice(5, size=r.integers(1, 3), replace=False)}
        got = search(idx, TOPICS[r.integers(6)], user, k)
        leaks += any(not (set(src[c["doc"]]["groups"]) & user) for c in got)      # checked against the source, not the copy
        possible = sum(bool(set(d["groups"]) & user) for d in src.values())
        short += len(got) < min(k, possible)
    return leaks / trials, short / trials

for f in (leaky_search, post_filter, pre_filter):
    l, s = access_test(f)
    print(f"{f.__name__:13s} trials with a leak {l:5.1%}   trials with missing results {s:5.1%}")
assert access_test(pre_filter) == (0.0, 0.0)

# %% [markdown]
# Only the third retriever passes both checks. Keep a test like this in your regression suite, and run it against the real search service with test accounts.
#
# There is one more gap. Rights are copied into the index at sync time, so they can be stale too. For sensitive documents, ask the source again just before use:

# %%
def search_with_recheck(index, question, user_groups, live_rights, k=5):
    hits = pre_filter(index, question, user_groups, k)
    return [c for c in hits if set(live_rights.get(c["doc"], [])) & set(user_groups)]

live = {d: doc["groups"] for d, doc in source.items()}
hits = pre_filter(index, "courier outage plan", ["staff"])
live[hits[0]["doc"]] = ["board"]                       # restricted a minute ago, not synced yet
print("index alone :", [c["doc"] for c in hits])
print("with recheck:", [c["doc"] for c in search_with_recheck(index, "courier outage plan", ["staff"], live)])

# %% [markdown]
# ## 4. Workflows that survive
#
# ### A service that fails in the nasty way
#
# The payment service below sometimes fails *before* doing anything and sometimes *after*, when only the reply is lost. The caller sees the same timeout in both cases.

# %%
class Timeout(Exception):
    pass

class PaymentService:
    def __init__(self, seed, p_before=0.1, p_after=0.1):
        self.r, self.p_before, self.p_after = np.random.default_rng(seed), p_before, p_after
        self.charges, self.seen = [], {}

    def charge(self, order, amount, key=None):
        if self.r.random() < self.p_before:
            raise Timeout("request lost")
        if key is not None and key in self.seen:
            return self.seen[key]                      # recognized: same answer, no second charge
        self.charges.append((order, amount))
        receipt = f"receipt-{len(self.charges)}"
        if key is not None:
            self.seen[key] = receipt
        if self.r.random() < self.p_after:
            raise Timeout("reply lost")
        return receipt

def with_retries(fn, attempts=12, base=0.5, waits=None):
    """Retry timeouts only, with a pause that doubles and is randomized. Pauses are recorded, not slept."""
    for i in range(attempts):
        try:
            return fn()
        except Timeout:
            if i == attempts - 1:
                raise
            if waits is not None:
                waits.append(base * 2 ** i * rng.uniform(0.5, 1.5))

def experiment(use_key, n=2000):
    svc = PaymentService(seed=0)
    for order in range(n):
        with_retries(lambda: svc.charge(order, 12, key=f"{order}:charge" if use_key else None))
    counts = np.bincount([o for o, _ in svc.charges], minlength=n)
    return (counts > 1).mean(), len(svc.charges) - n

for use_key in (False, True):
    share, extra = experiment(use_key)
    print(f"key = {str(use_key):5s}  customers charged more than once: {share:.1%}   extra charges: {extra}")

# %% [markdown]
# The failure rates are exaggerated so that the effect is easy to see. The structure is real: retries without keys turn lost replies into double charges, and keys remove the problem completely.
#
# ### A durable workflow engine in thirty lines
#
# The engine keeps a **journal**: for each run, the saved result of every finished step. On start it skips what the journal already contains. Every step receives a key built from the run and step names, so it is the same on every attempt.

# %%
class Crash(Exception):
    """Stands for the process being killed."""

class Journal:
    def __init__(self):
        self.rows = {}
    def load(self, run_id):
        return json.loads(self.rows.get(run_id, "{}"))   # serialized, as it would be on disk
    def save(self, run_id, results):
        self.rows[run_id] = json.dumps(results)

def run_workflow(run_id, steps, journal, crash_at=None, when="before"):
    results = journal.load(run_id)
    for name, step in steps:
        if name in results:
            continue
        out = step(results, f"{run_id}:{name}")
        if crash_at == name and when == "before":
            raise Crash(f"died after the effect of '{name}', before saving")
        results[name] = out
        journal.save(run_id, results)
        if crash_at == name:
            raise Crash(f"died after saving '{name}'")
    return results

class World:
    """The outside world. Every effect is recorded, so duplicates are visible."""
    def __init__(self, honors_keys):
        self.effects, self.seen, self.honors_keys = [], set(), honors_keys
    def do(self, what, key):
        if self.honors_keys and key in self.seen:
            return what + " (already done)"
        self.seen.add(key); self.effects.append(what)
        return what

def replacement_steps(world):
    return [("look_up", lambda r, key: "order 1182"),
            ("reserve", lambda r, key: world.do("reserve", key)),
            ("charge", lambda r, key: world.do("charge", key)),
            ("book", lambda r, key: world.do("book", key)),
            ("email", lambda r, key: world.do("email", key))]

world, journal = World(honors_keys=True), Journal()
try:
    run_workflow("run81", replacement_steps(world), journal, crash_at="charge", when="before")
except Crash as e:
    print("crash:", e)
print("journal after the crash:", journal.load("run81"))
print("effects so far         :", world.effects)
final = run_workflow("run81", replacement_steps(world), journal)
print("effects after resuming :", world.effects)
print("charge step returned   :", final["charge"])

# %% [markdown]
# The journal did not know about the charge, so the engine asked for it again. The service recognized the key. One charge.
#
# Now every combination: crash at every step, before or after saving, under three designs. A design passes if every effect happened exactly once.

# %%
def duplicates(design, crash_at, when):
    world = World(honors_keys=(design == "journal + keys"))
    journal = Journal()
    try:
        run_workflow("r", replacement_steps(world), journal, crash_at, when)
    except Crash:
        pass
    if design == "restart":
        journal = Journal()                            # nothing was kept
    run_workflow("r", replacement_steps(world), journal)
    return len(world.effects) - len(set(world.effects))

names = ["reserve", "charge", "book", "email"]
print("repeated effects, by crash point (before saving / after saving)")
print(f"{'design':16s}" + "".join(f"{n:>12s}" for n in names))
for design in ["restart", "journal only", "journal + keys"]:
    print(f"{design:16s}" + "".join(f"{duplicates(design, n, 'before'):>8d} / {duplicates(design, n, 'after')}" for n in names))

# %% [markdown]
# This is the crash figure from the lesson page as a table. The middle row shows the gap that checkpoints leave open: exactly one repeat, whenever the crash falls between the effect and the save.
#
# ## 5. An approval that can wait
#
# A step may need a person. The engine does not block; it raises `Waiting`, and the run simply ends with its progress saved. When a decision arrives, somebody calls the engine again. If the deadline passes, the safe default applies.

# %%
class Waiting(Exception):
    pass

def approval_step(decisions, clock, deadline, limit=50):
    def step(results, key):
        amount = results["propose"]["amount"]
        if amount <= limit:
            return {"approved": True, "by": "rule"}
        if key in decisions:
            return {"approved": decisions[key], "by": "person"}
        if clock["now"] > deadline:
            return {"approved": False, "by": "deadline"}
        raise Waiting(f"refund of {amount} dollars needs a person")
    return step

def refund_run(run_id, amount, decisions, clock, journal, paid):
    def pay(results, key):
        if not results["approve"]["approved"]:
            return "escalated"
        paid.append((run_id, amount)); return "paid"
    steps = [("propose", lambda r, key: {"amount": amount}), ("approve", approval_step(decisions, clock, deadline=48)), ("pay", pay)]
    try:
        return run_workflow(run_id, steps, journal)["pay"]
    except Waiting as w:
        return f"waiting: {w}"

decisions, clock, journal, paid = {}, {"now": 0}, Journal(), []
for run_id, amount in [("A", 20), ("B", 180), ("C", 300)]:
    print("hour  0", run_id, refund_run(run_id, amount, decisions, clock, journal, paid))
decisions["B:approve"] = True                          # a person answers for B only
clock["now"] = 5
print("hour  5", "B", refund_run("B", 180, decisions, clock, journal, paid))
clock["now"] = 60
print("hour 60", "C", refund_run("C", 300, decisions, clock, journal, paid))
print("hour 60", "B", refund_run("B", 180, decisions, clock, journal, paid), "(asked again, nothing repeated)")
print("payments:", paid)

# %% [markdown]
# ## 6. Measuring agents
#
# The mock agent works on lookup tasks. A task is a chain of clues: record 0 points to another record, and so on until the answer. The mock model follows a clue correctly most of the time and otherwise wastes the step. Some tasks have a broken chain. The agent cannot know that; it can only open records at random and hope to land on the answer.
#
# The harness enforces the budget in the loop and scores the **final state**, never the agent's own claim.

# %%
PRICE_IN, PRICE_OUT = 3 / 1e6, 15 / 1e6                # example prices, dollars per token

def make_task(r, p_broken=0.2):
    length = int(r.integers(3, 9))
    order = r.permutation(30)[:length + 1]
    records = {int(order[i]): int(order[i + 1]) for i in range(length)}
    if r.random() < p_broken:
        del records[int(order[length // 2])]           # the chain ends in nothing
    return {"start": int(order[0]), "goal": int(order[-1]), "records": records}

def run_agent(task, r, max_steps=15, max_cost=1.0, p_right=0.85):
    context, cost, here, best = 1500, 0.0, task["start"], task["start"]
    for step in range(1, max_steps + 1):
        cost += context * PRICE_IN + 120 * PRICE_OUT
        found = task["records"].get(here)              # the tool result
        if here == task["goal"]:
            return {"answer": here, "steps": step, "cost": cost, "stop": "finished"}
        context += 600                                 # the whole history is sent again next time
        if found is not None and r.random() < p_right:
            here = found
        elif found is None:
            here = int(r.integers(30))                 # lost: open something at random
        if cost > max_cost:
            return {"answer": None, "steps": step, "cost": cost, "stop": "cost cap"}
    return {"answer": None, "steps": max_steps, "cost": cost, "stop": "step cap"}

def evaluate(n=1500, seed=0, **budget):
    r = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        task = make_task(r)
        out = run_agent(task, r, **budget)
        out["success"] = out["answer"] == task["goal"]
        rows.append(out)
    ok = np.array([x["success"] for x in rows]); cost = np.array([x["cost"] for x in rows])
    return {"success": ok.mean(), "steps": np.mean([x["steps"] for x in rows]), "cost": cost.mean(),
            "per_success": cost.sum() / max(1, ok.sum()), "wasted": cost[~ok].sum() / cost.sum()}

print("step cap  success  mean steps  cost per task  cost per success  spent on failures")
for cap in [4, 6, 8, 10, 15, 25, 40]:
    m = evaluate(max_steps=cap, max_cost=99)
    print(f"{cap:8d} {m['success']:8.1%} {m['steps']:11.1f} {m['cost']:14.4f} {m['per_success']:17.4f} {m['wasted']:18.0%}")

# %% [markdown]
# Success climbs quickly and then slowly, because after a broken chain only luck helps. The cost per success has a minimum in between: too tight a cap throws away tasks that were nearly done, too loose a cap pays for wandering.

# %%
caps = np.arange(3, 41)
ms = [evaluate(n=600, max_steps=int(c), max_cost=99) for c in caps]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].plot(caps, [m["success"] for m in ms], color="#17694A"); axes[0].set_ylim(0, 1); axes[0].set_ylabel("success rate"); axes[0].set_title("Success flattens")
axes[1].plot(caps, [m["per_success"] for m in ms], color="#8A5A00"); axes[1].set_ylabel("dollars per success"); axes[1].set_title("Cost per success has a minimum")
for ax in axes:
    ax.set_xlabel("step cap")
plt.tight_layout()
plt.show()
print("cheapest cap per success:", int(caps[np.argmin([m["per_success"] for m in ms])]))

# %% [markdown]
# The cheapest cap is not automatically the best one. If an unsolved task costs a person ten minutes, that cost belongs in the sum, and it pushes the cap up.
#
# ### Is a difference real?
#
# Two versions of an agent, 100 tasks each. Before believing a two-point gain, look at the spread of the measurement itself (week 43).

# %%
rates = [evaluate(n=100, seed=s, max_steps=15, max_cost=99)["success"] for s in range(40)]
print(f"same agent, 40 evaluations of 100 tasks: from {min(rates):.0%} to {max(rates):.0%}, standard deviation {np.std(rates):.1%}")

# %% [markdown]
# ## Recap
#
# - Fingerprints make indexing cheap, tombstones make deletions visible, and a brake protects you from an empty source.
# - Staleness follows from interval, processing time and edit rate, and you can compute it.
# - Filter by rights before the search, and prove it with a randomized test.
# - A journal plus idempotency keys gives one of every effect, wherever the crash falls.
# - Approvals are a saved state with a deadline and a safe default.
# - Judge agents on final state, steps and cost per success, and let the loop hold the budget.
#
# ## On your own machine
#
# In a real system the journal is a database table or a workflow engine, and the key travels as a header. The shape stays the same:
#
# ```python
# response = http.post(
#     PAYMENTS_URL,
#     json={"order": order_id, "amount": 12},
#     headers={"Idempotency-Key": f"{run_id}:charge"},   # many payment services accept a header like this
#     timeout=10,
# )
# ```
#
# Read your provider's documentation for how long it remembers a key. A retry after that window counts as a new request.
#
# Next: open the practice notebook and build these pieces yourself.
