# %% [markdown]
# # Industry week 44 · Observability, LLMOps and cost
#
# In this notebook you build a small toolkit for running a language-model product: tracing, cost accounting, a prompt registry, an evaluation gate, drift detection and a canary analysis. Each piece is short enough to read in one sitting, and real tools do the same things with more polish.
#
# **How to use it.** Read each class before running it, and predict the first printed line.
#
# **What we build**
#
# 1. A tracing library with nested spans and redaction
# 2. A cost meter, and a bill split by feature and customer
# 3. A prompt registry with content hashes
# 4. Continuous integration: a snapshot test and an evaluation gate
# 5. Drift detection: PSI and the Kolmogorov-Smirnov statistic
# 6. A canary analysis and an error budget
#
# The assistant is a mock, and its prices and speeds are the invented example values of week 41.

# %%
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
# ## 1. A tracing library
#
# A span is a dictionary with a name, a parent, a start, an end, a status and attributes. A stack remembers which spans are open. The span on top of the stack becomes the parent of the next one.
#
# We use a fake clock, so the notebook does not have to wait and always prints the same thing. In production the clock would be `time.perf_counter`.

# %%
class FakeClock:
    def __init__(self):
        self.now = 0.0
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.\w+\b")
ORDER = re.compile(r"\bHB-\d{4,}\b")

def redact(value):
    if isinstance(value, str):
        return ORDER.sub("[ORDER]", EMAIL.sub("[EMAIL]", value))
    return value

class Tracer:
    def __init__(self, clock):
        self.clock, self.stack, self.finished, self.ids = clock, [], [], itertools.count(1)

    @contextmanager
    def span(self, name, **attributes):
        s = {"id": next(self.ids), "parent": self.stack[-1]["id"] if self.stack else None, "trace": self.stack[0]["id"] if self.stack else None,
             "name": name, "start": self.clock(), "status": "ok", "attributes": {k: redact(v) for k, v in attributes.items()}}
        s["trace"] = s["trace"] or s["id"]                             # the root span gives the trace its id
        self.stack.append(s)
        try:
            yield s
        except Exception as e:
            s["status"] = f"error: {type(e).__name__}"
            raise                                                      # record the failure, never hide it
        finally:
            s["end"] = self.clock()
            self.stack.pop()
            self.finished.append(s)

clock = FakeClock(); tracer = Tracer(clock)
with tracer.span("outer"):
    clock.sleep(1)
    with tracer.span("inner", question="Where is HB-55121? I am ana@example.com"):
        clock.sleep(2)
for s in tracer.finished:
    print(s)

# %% [markdown]
# The inner span finishes first, so it is listed first. Its parent is the outer one, and the order number and email never reached the record.
#
# ### Trace an agent
#
# A mock agent answers a question about an order. The order system is unreliable: some calls time out and are tried again. Model calls take the time that the example speeds of week 41 predict.

# %%
SPEED = {"strong": (0.30, 6000, 0.020), "small": (0.15, 20000, 0.007)}

def model_call(tracer, name, model, n_in, n_out, prompt="agent@12"):
    wait, prefill, per_token = SPEED[model]
    with tracer.span(name, kind="model", model=model, prompt=prompt, input_tokens=n_in, output_tokens=n_out):
        tracer.clock.sleep(wait + n_in / prefill + n_out * per_token)

def order_lookup(tracer, r, p_timeout):
    with tracer.span("order lookup", kind="tool", argument="HB-55121"):
        for attempt in (1, 2, 3):
            try:
                with tracer.span(f"attempt {attempt}", kind="step"):
                    if r.random() < p_timeout:
                        tracer.clock.sleep(2.0)
                        raise TimeoutError()
                    tracer.clock.sleep(0.25)
                return True
            except TimeoutError:
                if attempt == 3:
                    raise

def order_agent(tracer, customer, r, p_timeout=0.15, release="r41"):
    with tracer.span("answer request", feature="order agent", customer=customer, release=release):
        model_call(tracer, "check input", "small", 120, 3, prompt="guard@3")
        with tracer.span("search help pages", kind="retrieval"):
            tracer.clock.sleep(0.23)
        model_call(tracer, "model turn 1", "strong", 1650, 28)
        order_lookup(tracer, r, p_timeout)
        model_call(tracer, "model turn 2", "strong", 1900, int(r.lognormvariate(math.log(210), 0.4)))

tracer = Tracer(FakeClock())
r = random.Random(5)
for _ in range(60):                                                    # run until one trace contains a retry, so we have something to look at
    first_id = len(tracer.finished)
    order_agent(tracer, "ana", r)
    trace = tracer.finished[first_id:]
    if any(s["status"] != "ok" for s in trace):
        break
print(len(trace), "spans in this trace")

# %%
def show_trace(spans):
    """Print the tree and draw the waterfall."""
    children = collections.defaultdict(list)
    for s in sorted(spans, key=lambda s: (s["start"], s["id"])):
        children[s["parent"]].append(s)
    order = []
    def walk(parent, depth):
        for s in children[parent]:
            order.append((depth, s)); walk(s["id"], depth + 1)
    walk(None, 0)
    t0 = order[0][1]["start"]
    colors = {"model": "#C98A00", "retrieval": "#2747D4", "tool": "#D9742B", "step": "#2A9D9D"}
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(order) + 0.8))
    for i, (depth, s) in enumerate(order):
        d = s["end"] - s["start"]
        print(f"{'  ' * depth + s['name']:26s} {d:6.2f} s   {s['status']}")
        ax.barh(i, d, left=s["start"] - t0, color="#B3261E" if s["status"] != "ok" else colors.get(s["attributes"].get("kind"), "#8878C3"))
    ax.set_yticks(range(len(order))); ax.set_yticklabels(["   " * d + s["name"] for d, s in order], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("seconds"); ax.set_title("Waterfall (red: failed)"); plt.tight_layout(); plt.show()

show_trace(trace)

# %% [markdown]
# The red bar is a timeout that the user paid for in waiting time. A log line saying "request finished" would not have shown it.
#
# ### Export
#
# One JSON object per line is a format that nearly every tool can read. It is also a good habit to check that no personal data got through.

# %%
lines = [json.dumps(s) for s in trace]
print(lines[0][:200], "...")
print("personal data in the export:", bool(EMAIL.search("\n".join(lines)) or ORDER.search("\n".join(lines))))

# %% [markdown]
# ## 2. A cost meter
#
# Cost is computed from spans and a price table. The table has a version, so that an old bill can be recomputed exactly.

# %%
PRICES = {"version": "example-1", "strong": (4.0, 16.0), "small": (0.4, 1.6)}   # dollars per million tokens

def span_cost(s, prices=PRICES):
    a = s["attributes"]
    if a.get("kind") != "model":
        return 0.0
    p_in, p_out = prices[a["model"]]
    return (a["input_tokens"] * p_in + a["output_tokens"] * p_out) / 1e6

print(f"this trace cost {sum(span_cost(s) for s in trace):.5f} dollars")

# %% [markdown]
# Now a day of traffic with two more features. Three customers use the product in different ways. Before running, guess which feature and which customer dominate the bill.

# %%
def help_chat(tracer, customer, r):
    with tracer.span("answer request", feature="help chat", customer=customer, release="r41"):
        model_call(tracer, "answer", "small", int(r.lognormvariate(math.log(1800), 0.5)), int(r.lognormvariate(math.log(250), 0.4)), prompt="help@7")

def reply_draft(tracer, customer, r):
    with tracer.span("answer request", feature="reply drafts", customer=customer, release="r41"):
        model_call(tracer, "draft", "strong", int(r.lognormvariate(math.log(2500), 0.5)), int(r.lognormvariate(math.log(400), 0.4)), prompt="draft@2")

tracer, r = Tracer(FakeClock()), random.Random(0)
MIX = {"harbor": (0.85, 0.12, 0.03), "fern": (0.30, 0.05, 0.65), "lakeside": (0.98, 0.02, 0.00)}   # chat, agent, drafts
VOLUME = {"harbor": 1500, "fern": 400, "lakeside": 1400}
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

# %%
roots = {s["trace"]: s for s in spans if s["parent"] is None}
bill = collections.defaultdict(float); requests = collections.Counter()
for s in spans:
    root = roots[s["trace"]]["attributes"]
    bill[root["customer"], root["feature"]] += span_cost(s)
for root in roots.values():
    requests[root["attributes"]["customer"], root["attributes"]["feature"]] += 1

features, customers = ["help chat", "order agent", "reply drafts"], list(VOLUME)
total = sum(bill.values())
print(f"total {total:.2f} dollars")
for f in features:
    n, c = sum(requests[u, f] for u in customers), sum(bill[u, f] for u in customers)
    print(f"  {f:13s} {n / len(roots):5.0%} of requests   {c / total:5.0%} of cost   {1000 * c / n:6.2f} dollars per 1,000")
for u in customers:
    n, c = sum(requests[u, f] for f in features), sum(bill[u, f] for f in features)
    print(f"  {u:13s} {n / len(roots):5.0%} of requests   {c / total:5.0%} of cost   {1000 * c / n:6.2f} dollars per 1,000")

# %%
fig, ax = plt.subplots(figsize=(6.5, 2.6)); left = np.zeros(3)
for f, color in zip(features, ["#2747D4", "#C98A00", "#17694A"]):
    v = np.array([bill[u, f] for u in customers]); ax.barh(customers, v, left=left, color=color, label=f); left += v
ax.set_xlabel("dollars per day (example prices)"); ax.set_title("The same traces, one sum per customer and feature"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# Fern sends about one request in eight and causes well over a third of the cost: each of its requests costs several times as much as one from Lakeside, because Fern mostly drafts replies with the strong model. If all three pay the same subscription, that is a business problem that no request counter would show.
#
# ## 3. A prompt registry
#
# Two rules: a version never changes once it is saved, and saving the same text twice does not create a new version. A **content hash** enforces both. We hash everything that can change an answer: template, model and settings.

# %%
class PromptRegistry:
    def __init__(self):
        self.versions = collections.defaultdict(list)                  # name -> list of records
        self.live = {}                                                 # name -> version number in use

    @staticmethod
    def fingerprint(template, model, settings):
        text = json.dumps([template, model, settings], sort_keys=True)  # sort keys: the order of settings must not matter
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def save(self, name, template, model, **settings):
        h = self.fingerprint(template, model, settings)
        for i, v in enumerate(self.versions[name], 1):
            if v["hash"] == h:
                return i                                               # already known
        self.versions[name].append({"hash": h, "template": template, "model": model, "settings": dict(settings)})
        return len(self.versions[name])

    def get(self, name, version=None):
        return self.versions[name][(version or self.live[name]) - 1]

    def release(self, name, version):
        self.get(name, version)                                        # fails if it does not exist
        previous, self.live[name] = self.live.get(name), version
        return previous                                                # keep this: it is where to roll back to

reg = PromptRegistry()
T1 = "You answer questions for {shop}.\nUse only these pages:\n{pages}\nQuestion: {question}"
a = reg.save("help", T1, "small-2026-01-15", temperature=0.2, max_tokens=400)
b = reg.save("help", T1, "small-2026-01-15", max_tokens=400, temperature=0.2)
c = reg.save("help", T1 + "\nIf the pages do not answer it, say so.", "small-2026-01-15", temperature=0.2, max_tokens=400)
d = reg.save("help", T1, "small-2026-06-01", temperature=0.2, max_tokens=400)
print("versions:", a, b, c, d)
print("hashes:  ", [v["hash"] for v in reg.versions["help"]])
reg.release("help", a); previous = reg.release("help", c)
print("live:", reg.live["help"], "  one-step rollback goes to:", previous)

# %% [markdown]
# The second save returned version 1, since nothing had changed but the order of the settings. A new model version made a new prompt version, although the text is the same. That is on purpose, because the answers may differ.
#
# ## 4. Continuous integration for prompts
#
# ### Snapshot test
#
# Fill the template with fixed values and compare with an approved copy. No model is needed.

# %%
FIXED = dict(shop="Harbor", pages="[1] Returns: 30 days.", question="Can I return a tent?")
approved = T1.format(**FIXED)

def snapshot_test(template):
    try:
        text = template.format(**FIXED)
    except KeyError as e:
        return f"FAIL: unknown variable {e}"
    if text == approved:
        return "ok"
    old, new = approved.split("\n"), text.split("\n")
    missing, added = [l for l in old if l not in new], [l for l in new if l not in old]
    return f"CHANGED: missing {missing}, added {added}. Approve it if intended."

print(snapshot_test(T1))
print(snapshot_test(T1.replace("Use only these pages:\n{pages}\n", "")))
print(snapshot_test(T1.replace("{question}", "{querstion}")))

# %% [markdown]
# The second change would have removed the retrieved pages. The assistant would still have answered fluently, from memory, and wrongly.
#
# ### An evaluation gate that knows about noise
#
# Run the old and the new release on the same cases and compare case by case. We block unless we are fairly sure that the new release is no more than 3 points worse. "Fairly sure" means that the lower end of a 95% interval for the mean paired difference is above −0.03.

# %%
def paired_gate(old_pass, new_pass, critical=None, margin=0.03):
    old_pass, new_pass = np.asarray(old_pass, float), np.asarray(new_pass, float)
    diff = new_pass - old_pass
    half = 1.96 * diff.std(ddof=1) / math.sqrt(len(diff))
    lower = diff.mean() - half
    critical_ok = critical is None or bool(new_pass[critical].all())
    return {"difference": round(float(diff.mean()), 3), "lower": round(float(lower), 3), "critical_ok": critical_ok, "ship": bool(critical_ok and lower > -margin)}

def mock_results(n, p_old, p_new, r):
    """Correlated results: most cases are easy or hard for both versions."""
    u = 0.85 * r.random(n) + 0.15 * r.random(n)                        # difficulty shared by both runs
    u2 = 0.85 * u + 0.15 * r.random(n)
    rank = lambda x: np.argsort(np.argsort(x)) / n
    return rank(u) < p_old, rank(u2) < p_new

r = np.random.default_rng(0)
for n in (50, 200, 1000):
    print(n, "cases, equally good:", paired_gate(*mock_results(n, 0.90, 0.90, r)))
print(1000, "cases, 5 points worse:", paired_gate(*mock_results(1000, 0.90, 0.85, r)))

# %% [markdown]
# With 50 cases even an equally good release is blocked. The gate is not broken: with so few cases nobody can tell. How often does each rule make the right decision? Simulate.

# %%
def ship_rate(rule, n, p_new, r, trials=400):
    out = 0
    for _ in range(trials):
        shared = r.random(n)                                           # a fraction of the cases behave the same in both runs
        same = r.random(n) < 0.8
        old = shared < 0.90
        new = np.where(same, shared, r.random(n)) < p_new
        out += rule(old, new)
    return out / trials

naive = lambda old, new: new.mean() >= old.mean()
gate = lambda old, new: paired_gate(old, new)["ship"]
r = np.random.default_rng(1)
print("share of releases that ship       naive rule    gate with margin")
for n in (100, 400, 1500):
    for label, p_new in (("equally good", 0.90), ("6 points worse", 0.84)):
        print(f"{n:5d} cases, {label:15s}   {ship_rate(naive, n, p_new, r):9.0%}   {ship_rate(gate, n, p_new, r):15.0%}")

# %% [markdown]
# The naive rule "at least as high as before" blocks close to half of the harmless changes however many cases you have. The gate with a margin improves with more cases: good releases pass and bad ones do not. It gives you a reason to grow the evaluation set.
#
# ## 5. Drift
#
# ### Population-stability index
#
# Bin edges come from the reference period, at its deciles, so that each bin holds 10%. Then compare the shares.

# %%
def psi(reference, current, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])
    p = np.bincount(np.searchsorted(edges, reference), minlength=bins) / len(reference)
    q = np.bincount(np.searchsorted(edges, current), minlength=bins) / len(current)
    p, q = np.maximum(p, 0.5 / len(reference)), np.maximum(q, 0.5 / len(current))   # avoid the logarithm of 0
    return float(np.sum((q - p) * np.log(q / p)))

def ks_statistic(a, b):
    """Largest vertical gap between the two cumulative curves."""
    a, b = np.sort(a), np.sort(b)
    points = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, points, side="right") / len(a) - np.searchsorted(b, points, side="right") / len(b))))

p, q = np.array([0.5, 0.5]), np.array([0.7, 0.3])
print("two-bin example from the page:", round(float(np.sum((q - p) * np.log(q / p))), 3))
print("KS of identical samples:", ks_statistic(np.arange(10), np.arange(10)), "  of separated samples:", ks_statistic(np.arange(10), np.arange(10) + 100))

# %%
reference = rng.lognormal(np.log(900), 0.7, 20_000)                    # prompt lengths in a quiet month
week = {"no change": rng.lognormal(np.log(900), 0.7, 5000), "a bit longer": rng.lognormal(np.log(1050), 0.7, 5000),
        "much longer": rng.lognormal(np.log(1500), 0.7, 5000), "a new group": np.concatenate([rng.lognormal(np.log(900), 0.7, 4250), rng.lognormal(np.log(6000), 0.2, 750)])}
print("                  PSI      KS    KS limit (5%)")
for name, x in week.items():
    limit = 1.36 * math.sqrt(1 / len(reference) + 1 / len(x))          # large-sample approximation
    print(f"{name:14s} {psi(reference, x):6.3f}  {ks_statistic(reference, x):6.3f}   {limit:6.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.3)); grid = np.geomspace(100, 12_000, 60)
for name, color in (("no change", "#999999"), ("much longer", "#B3261E"), ("a new group", "#2747D4")):
    axes[0].hist(week[name], bins=grid, histtype="step", color=color, label=name, density=True)
    axes[1].plot(np.sort(week[name]), np.linspace(0, 1, 5000), color=color)
axes[0].set_xscale("log"); axes[1].set_xscale("log"); axes[0].legend(fontsize=8); axes[0].set_xlabel("prompt tokens"); axes[1].set_xlabel("prompt tokens"); axes[0].set_ylabel("density")
axes[1].set_ylabel("share below"); axes[0].set_title("What changed"); axes[1].set_title("KS: the largest gap between two curves"); plt.tight_layout(); plt.show()

# %% [markdown]
# With 5,000 values, the KS test flags even the small shift. Whether a shift that small *matters* is a separate question, which no statistic answers.
#
# ### False alarms
#
# With no drift at all, how big is the PSI? Compare with the rule of thumb (bins − 1) / (sample size).

# %%
print("per day   mean PSI   (bins-1)/n   days above 0.1")
for n in (100, 300, 1000, 5000):
    x = np.array([psi(reference, rng.lognormal(np.log(900), 0.7, n)) for _ in range(200)])
    print(f"{n:7d}   {x.mean():8.4f}   {9 / n:10.4f}   {(x > 0.1).mean():10.0%}")

# %% [markdown]
# At 100 requests per day, a threshold of 0.1 would page someone on many ordinary days. Choose the threshold by running the detector on a quiet month first.
#
# ## 6. Canary analysis and error budget
#
# Compare the error rate of the canary with that of the old version in the same period, never with last month's. If the lower end of the interval for the difference is above zero, roll back. If the *upper* end is below a tolerated increase, continue. Otherwise, wait for more data.

# %%
def canary_decision(bad_new, n_new, bad_old, n_old, tolerated=0.02, z=2.576):
    a, b = bad_new / n_new, bad_old / n_old
    half = z * math.sqrt(a * (1 - a) / n_new + b * (1 - b) / n_old)
    lo, hi = a - b - half, a - b + half
    return ("roll back" if lo > 0 else "continue" if hi < tolerated else "wait"), lo, hi

for args in [(3, 50, 400, 10_000), (30, 300, 400, 10_000), (42, 1000, 400, 10_000), (170, 4000, 400, 10_000)]:
    word, lo, hi = canary_decision(*args)
    print(f"new {args[0]:3d}/{args[1]:<5d} old {args[2]}/{args[3]}   difference {lo:+.3f} to {hi:+.3f}   {word}")

# %%
def rollout(p_new, r, p_old=0.04, per_minute=1000, stages=(0.01, 0.05, 0.25, 0.5), max_minutes=240):
    """Decide every minute. Returns outcome, minutes used, and requests that met the new version."""
    n = b = n0 = b0 = total = 0; minute = 0
    for share in stages:
        n = b = n0 = b0 = 0                                            # judge each stage on its own data
        while True:
            minute += 1
            k = r.binomial(per_minute, share)
            n += k; b += r.binomial(k, p_new); n0 += per_minute - k; b0 += r.binomial(per_minute - k, p_old); total += k
            word = canary_decision(b, max(n, 1), b0, n0)[0] if n >= 50 and b > 0 else "wait"
            if word == "roll back":
                return "rolled back", minute, total
            if word == "continue":
                break
            if minute >= max_minutes:
                return "undecided", minute, total
    return "released", minute, total

r = np.random.default_rng(3)
print("true error rate   released   rolled back   undecided   minutes (median)   requests exposed (median)")
for p_new in (0.04, 0.05, 0.06, 0.08, 0.15):
    out = [rollout(p_new, r) for _ in range(150)]
    share = lambda w: np.mean([o[0] == w for o in out])
    print(f"{p_new:15.0%}   {share('released'):8.0%}   {share('rolled back'):11.0%}   {share('undecided'):9.0%}   {np.median([o[1] for o in out]):16.0f}   {np.median([o[2] for o in out]):25,.0f}")

# %% [markdown]
# A bad release (15% errors) is caught within minutes, after few requests. The interesting row is 5%. One point of damage lies halfway between "no harm" and the tolerated 2 points, so each stage is close to a coin toss, and few releases win four tosses in a row. It also takes the longest, because close calls need the most data.
#
# This gate differs from the one in the lesson page's figure. That one moves on after a fixed number of requests, so it lets most small damage through. This one waits until it is sure, in one direction or the other. Neither is right in general: you are choosing between a slow rollout and a small, unnoticed loss.
#
# ### Error budget
#
# The objective is 99% success over 30 days. We simulate a month at Harbor with one bad day.

# %%
per_day, objective = 20_000, 0.99
rate = np.full(30, 0.006); rate[11] = 0.09                             # day 12: a bad release, found in the evening
bad = rng.binomial(per_day, rate)
budget = (1 - objective) * per_day * 30
left = 1 - bad.cumsum() / budget
burn = bad / per_day / (1 - objective)
fig, ax = plt.subplots(figsize=(7, 3)); ax.plot(range(1, 31), left * 100, "o-", color="#2747D4", ms=4); ax.axhline(0, color="#B3261E", lw=1)
ax.plot([1, 30], [100 * 29 / 30, 0], ls=":", color="#999999", label="spending it evenly"); ax.set_xlabel("day"); ax.set_ylabel("% of error budget left"); ax.set_title("One bad day"); ax.legend(); plt.show()
print(f"budget {budget:,.0f} failures.  burn rate on a normal day {np.median(burn):.1f}, on day 12 {burn[11]:.1f}")
print(f"day 12 used {bad[11] / budget:.0%} of the month's budget in one day; {left[-1]:.0%} is left at the end")

# %% [markdown]
# A burn rate of 9 means that the whole month's budget would be gone in a little over three days. That is a good reason to wake someone. A burn rate of 1.2 is a reason to talk on Monday.
#
# ## On your own machine
#
# There is an open standard for traces called OpenTelemetry, and many tools can receive its data. The sketch below is not run here. It assumes that the OpenTelemetry Python packages are installed and an exporter is configured. Our `Tracer` was modeled on the same idea, so the shape should look familiar.
#
# ```python
# from opentelemetry import trace
#
# tracer = trace.get_tracer("harbor.assistant")
#
# with tracer.start_as_current_span("model turn 1") as span:
#     reply = client.generate(model=PINNED_MODEL, prompt=prompt)      # your provider's call
#     span.set_attribute("release", RELEASE_ID)
#     span.set_attribute("input_tokens", reply.usage.input_tokens)
#     span.set_attribute("output_tokens", reply.usage.output_tokens)
# ```
#
# ## Recap
#
# - A context manager and a stack are enough to build traces. Redact before you record.
# - One sum over spans splits the bill by anything you wrote on the root span.
# - Hash everything that can change an answer, and keep the previous version one step away.
# - Gates, drift alerts and canaries are all comparisons of two noisy samples: state the margin and the sample size.
#
# Next: the practice notebook.
