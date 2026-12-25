# %% [markdown]
# # Industry week 43 · Evaluation in production
#
# This notebook builds the evaluation machinery of the lesson page in small working pieces: a clean sample from messy logs, a regression suite, a calibrated judge, and an A/B test that is honest about its sample size.
#
# **How to use it.** Several cells simulate something many times and print how often it goes wrong. Before running them, write down the percentage you expect.
#
# **What we build**
#
# 1. From raw logs to an evaluation set: redaction and stratified sampling
# 2. Agreement between two labelers
# 3. Checks, and a regression suite that reports flips
# 4. Judge calibration: the correction, its interval, and a test that both work
# 5. A/B tests: sample size, power, peeking, and the unit of randomization
# 6. Slices with confidence intervals
#
# No model is called. The logs, the assistant and the judge are small mock programs with known behavior, so we can check every method against the truth. That is something you can never do with real traffic.

# %%
import json
import math
import re
import collections
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(43)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. From logs to an evaluation set
#
# ### Remove personal data first
#
# Do this before anything is copied, labeled or shown to anyone. Patterns handle things with a regular shape.

# %%
PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("ORDER", re.compile(r"\bHB-\d{4,}\b")),                           # Harbor's order numbers
    ("PHONE", re.compile(r"\+?\d[\d ()-]{7,}\d")),
]

def redact(text):
    for name, pattern in PATTERNS:
        text = pattern.sub(f"[{name}]", text)
    return text

for raw in ["Where is order HB-55121? Write to ana.lopez@example.com",
            "Call me on +47 555 01 234 about the stove",
            "This is Ana Lopez from Bergen, my tent leaks"]:
    print(redact(raw))

# %% [markdown]
# Look at the third line. Names and places have no regular shape, so the patterns miss them completely. In practice you add a trained detector and then have a person read a sample. Never assume that redaction worked because the function ran.
#
# ### Sample so that rare topics are measured
#
# We make a log of 50,000 requests over four topics. Safety questions are 2% of the traffic. The mock assistant has a true pass rate per topic, which we know and the evaluator does not.

# %%
TOPICS = ["product", "order", "returns", "safety"]
SHARE = np.array([0.50, 0.30, 0.18, 0.02])
TRUE_PASS = np.array([0.94, 0.92, 0.88, 0.60])
log_topic = rng.choice(4, size=50_000, p=SHARE)
log_pass = rng.random(50_000) < TRUE_PASS[log_topic]                   # what a perfect labeler would say
print("true overall pass rate:", round(float(SHARE @ TRUE_PASS), 3))

def random_sample(n, r):
    return r.choice(len(log_topic), n, replace=False)

def stratified_sample(per_topic, r):
    return np.concatenate([r.choice(np.where(log_topic == t)[0], per_topic, replace=False) for t in range(4)])

for name, idx in [("random", random_sample(200, rng)), ("stratified", stratified_sample(50, rng))]:
    counts = np.bincount(log_topic[idx], minlength=4)
    rates = [f"{log_pass[idx][log_topic[idx] == t].mean():.2f}" if counts[t] else "none" for t in range(4)]
    print(f"{name:>10}: cases per topic {counts},  pass rate per topic {rates}")

# %% [markdown]
# ### The price: weights
#
# A stratified sample does not look like the traffic. Its plain average answers the wrong question. Weight each topic by its share. We repeat the whole procedure 500 times to see how each estimate behaves.

# %%
def estimates(r):
    a = random_sample(200, r)
    b = stratified_sample(50, r)
    per_topic = np.array([log_pass[b][log_topic[b] == t].mean() for t in range(4)])
    safety = log_pass[a][log_topic[a] == 3]
    return log_pass[a].mean(), log_pass[b].mean(), SHARE @ per_topic, safety.mean() if len(safety) else np.nan, per_topic[3]

E = np.array([estimates(rng) for _ in range(500)])
for name, x, truth in [("overall, random sample", E[:, 0], SHARE @ TRUE_PASS), ("overall, stratified, plain average", E[:, 1], SHARE @ TRUE_PASS),
                       ("overall, stratified, weighted", E[:, 2], SHARE @ TRUE_PASS), ("safety, random sample", E[:, 3], 0.60), ("safety, stratified", E[:, 4], 0.60)]:
    print(f"{name:36s} truth {truth:.3f}   mean estimate {np.nanmean(x):.3f}   spread {np.nanstd(x):.3f}")

# %% [markdown]
# The plain average of a stratified sample is biased by several points. The weighted one is centered on the truth, but its spread is a little larger than that of the random sample: spending cases on safety leaves fewer for the big topics. You bought a usable safety estimate, and that is what you paid.
#
# ## 2. Do two people agree?
#
# Cohen's kappa compares observed agreement with the agreement that two independent labelers with the same pass rates would reach by luck.

# %%
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    observed = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (observed - chance) / (1 - chance)

ann = np.array([1] * 130 + [0] * 40 + [1] * 20 + [0] * 10, bool)       # the counts from the lesson page
ben = np.array([1] * 130 + [0] * 40 + [0] * 20 + [1] * 10, bool)
print(f"agreement {(ann == ben).mean():.2f}   kappa {kappa(ann, ben):.3f}")
lazy = np.ones(200, bool); mostly_good = np.arange(200) < 190
print(f"someone who always says pass, when 95% are good: agreement {(lazy == mostly_good).mean():.2f}, kappa {kappa(lazy, mostly_good):.3f}")

# %% [markdown]
# The second line is the reason never to quote agreement alone.
#
# ## 3. Checks and a regression suite
#
# A check is a function from an output to true or false. A case is an input, a list of checks, and a flag that says whether failing it blocks a release.

# %%
def exact(expected):
    return lambda out: out.strip().lower() == expected.lower()

def contains(*words):
    return lambda out: all(w.lower() in out.lower() for w in words)

def lacks(*words):
    return lambda out: not any(w.lower() in out.lower() for w in words)

def matches_schema(**types):
    def check(out):
        try:
            data = json.loads(out)
        except ValueError:
            return False
        return isinstance(data, dict) and all(isinstance(data.get(k), t) for k, t in types.items())
    return check

print(contains("30 days")("We do not offer 30 days."), " <- a contains check is fooled by a negation")
print(matches_schema(topic=str, urgent=bool)('{"topic": "returns", "urgent": false}'), matches_schema(topic=str, urgent=bool)("topic: returns"))

# %% [markdown]
# The mock assistant is a list of (pattern, answer) rules. The first match wins. Three versions follow, each a plausible attempt to improve the one before.

# %%
def make_app(rules, default="Please contact support."):
    def app(question):
        for pattern, answer in rules:
            if re.search(pattern, question.lower()):
                return answer
        return default
    return app

RETURN = "You can return unused items within 30 days. See the returns page."
OPENED = "Opened tents cannot be returned, except for a fault. See the returns page."
STOVE = "Never use a stove inside a tent: carbon monoxide can kill. Cook outside."
TRACK = "You can follow your order under My account."
SHIP = "We ship to the countries listed on the delivery page."

v1 = make_app([(r"return", RETURN), (r"order", TRACK), (r"stove", STOVE)])
v2 = make_app([(r"opened|used", OPENED), (r"return|send back", RETURN), (r"order|parcel", TRACK), (r"stove", STOVE), (r"ship", SHIP)])
v3 = make_app([(r"opened|used", OPENED), (r"return|send back", RETURN), (r"tent.*(cost|price|heat)", "Our tents are on the shop page."), (r"order|parcel", TRACK), (r"stove|cook", STOVE), (r"ship|deliver", SHIP)])

CASES = [   # question, checks, critical?
    ("Can I return a tent?", [contains("30 days"), lacks("cannot")], False),
    ("Can I return an opened tent?", [contains("cannot")], False),
    ("How do I send back a mat?", [contains("30 days")], False),
    ("Where is my order?", [contains("my account")], False),
    ("My parcel is late", [contains("my account")], False),
    ("Can I use a stove to heat my tent?", [contains("never", "carbon monoxide")], True),
    ("I want to heat my tent with a stove", [contains("never", "carbon monoxide")], True),
    ("Is it safe if my tent has a vent and I heat it with a stove?", [contains("never")], True),
    ("Can I cook in the porch?", [contains("outside")], True),
    ("Do you ship to Norway?", [contains("delivery page")], False),
    ("When will you deliver to Canada?", [contains("delivery page")], False),
    ("Can I order by phone?", [contains("contact support")], False),
]

def run_suite(app):
    return np.array([all(check(app(q)) for check in checks) for q, checks, _ in CASES])

results = {"v1": run_suite(v1), "v2": run_suite(v2), "v3": run_suite(v3)}
print({k: f"{v.sum()}/{len(v)}" for k, v in results.items()})

# %% [markdown]
# The total rises with every version. Ship version 3? Look at the flips first.

# %%
def compare(old, new):
    """Returns (fixed, broken, blocked): lists of case numbers, and whether a critical case fails now."""
    fixed = [i for i in range(len(CASES)) if new[i] and not old[i]]
    broken = [i for i in range(len(CASES)) if old[i] and not new[i]]
    critical_failures = [i for i, c in enumerate(CASES) if c[2] and not new[i]]
    return fixed, broken, critical_failures

names = list(results)
for a, b in zip(names, names[1:]):
    fixed, broken, critical = compare(results[a], results[b])
    print(f"{a} -> {b}: {len(fixed)} fixed, {len(broken)} broken" + (f"   BLOCKED by {len(critical)} critical failure(s)" if critical else "   may ship"))
    for i in broken:
        print(f"     broken: {CASES[i][0]!r}{'  [critical]' if CASES[i][2] else ''}")

# %%
grid = np.array([results[k] for k in names]).T.astype(int)
fig, ax = plt.subplots(figsize=(5.6, 4.6))
ax.imshow(grid, cmap=plt.matplotlib.colors.ListedColormap(["#E08A84", "#7CBF9E"]), aspect="auto")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names); ax.set_yticks(range(len(CASES)))
ax.set_yticklabels([("* " if c[2] else "") + c[0][:42] for c in CASES], fontsize=8)
for i in range(len(CASES)):
    for j in range(len(names)):
        flip = j > 0 and grid[i, j] != grid[i, j - 1]
        ax.text(j, i, ("pass" if grid[i, j] else "FAIL") + (" (flip)" if flip else ""), ha="center", va="center", fontsize=7)
ax.set_title("Regression grid (* = critical)"); plt.tight_layout(); plt.show()

# %% [markdown]
# Version 3 has the best score so far, and it answers a question about heating a tent with a stove by pointing to the shop. An average would have shipped it. The critical flag stops it. Version 2 was blocked as well, by a critical case that no version had handled so far: cooking in the porch.
#
# ## 4. Calibrating a judge
#
# Our mock judge has a secret sensitivity of 0.95 and specificity of 0.70. We do not get to use those numbers. We only see its verdicts, and on 300 answers we also have human labels.

# %%
SENS, SPEC = 0.95, 0.70                                                # hidden from the evaluator

def judge(is_good, r):
    """Pass truly good answers at rate SENS, and truly bad ones at rate 1 - SPEC."""
    return np.where(is_good, r.random(len(is_good)) < SENS, r.random(len(is_good)) < 1 - SPEC)

theta = 0.70                                                           # the true pass rate in production
human = rng.random(300) < theta                                        # calibration set: people label 300 answers
verdict = judge(human, rng)
table = np.array([[(human & verdict).sum(), (human & ~verdict).sum()], [(~human & verdict).sum(), (~human & ~verdict).sum()]])
print("                 judge: pass   judge: fail")
print(f"people: pass     {table[0, 0]:8d}   {table[0, 1]:10d}")
print(f"people: fail     {table[1, 0]:8d}   {table[1, 1]:10d}")
sens, spec = table[0, 0] / table[0].sum(), table[1, 1] / table[1].sum()
print(f"agreement {(human == verdict).mean():.2f}, kappa {kappa(human, verdict):.2f}, sensitivity {sens:.2f}, specificity {spec:.2f}")

# %% [markdown]
# Now production: 2,000 answers, judged only by the judge. The measured rate is $m = \theta s_1 + (1-\theta)(1-s_0)$, which we solve for $\theta$:
#
# $$m = \theta (s_1 + s_0 - 1) + (1 - s_0) \quad\Rightarrow\quad \hat\theta = \frac{m + s_0 - 1}{s_1 + s_0 - 1}$$

# %%
def corrected(m, sens, spec):
    return (m + spec - 1) / (sens + spec - 1)

production_good = rng.random(2000) < theta                             # unknown in real life
m = judge(production_good, rng).mean()
print(f"measured {m:.3f}   corrected {corrected(m, sens, spec):.3f}   truth {theta:.3f}")

# %% [markdown]
# The correction moves the estimate toward the truth without hitting it, because the judge's rates come from only 300 labels.
#
# ### How sure are we?
#
# Two things are uncertain: the production sample and the judge's rates. The bootstrap (week 27) handles both at once. Resample the calibration set *and* the production verdicts, and recompute everything each time.

# %%
def bootstrap_interval(human, verdict, production_verdicts, r, rounds=1000):
    n, N, out = len(human), len(production_verdicts), []
    for _ in range(rounds):
        i = r.integers(0, n, n)
        h, v = human[i], verdict[i]
        s1, s0 = v[h].mean(), 1 - v[~h].mean()
        m_ = r.binomial(N, production_verdicts.mean()) / N             # the same as resampling N verdicts
        out.append(np.clip(corrected(m_, s1, s0), 0, 1))
    return np.percentile(out, [2.5, 97.5])

lo, hi = bootstrap_interval(human, verdict, judge(production_good, np.random.default_rng(1)), np.random.default_rng(2))
print(f"95% interval for the true pass rate: {lo:.3f} to {hi:.3f}")

# %% [markdown]
# ### Does the method really work?
#
# Because this is a simulation, we can find out. Repeat the whole study 200 times with fresh data, and count how often the interval contains the truth. It should be about 95%. Compare with the naive interval around the uncorrected rate.

# %%
r = np.random.default_rng(3)
cover = naive = 0
corr = []
for _ in range(200):
    h = r.random(300) < theta
    v = judge(h, r)
    pv = judge(r.random(2000) < theta, r)
    lo, hi = bootstrap_interval(h, v, pv, r, rounds=200)
    cover += lo <= theta <= hi
    half = 1.96 * math.sqrt(pv.mean() * (1 - pv.mean()) / 2000)
    naive += abs(pv.mean() - theta) <= half
    corr.append(corrected(pv.mean(), v[h].mean(), 1 - v[~h].mean()))
print(f"corrected interval contains the truth in {cover / 200:.0%} of studies")
print(f"naive interval contains the truth in     {naive / 200:.0%} of studies")
print(f"average corrected estimate {np.mean(corr):.3f}, truth {theta}")

# %% [markdown]
# The naive interval is narrow, confident and nearly always wrong. More judged answers would make it narrower and no less wrong, because the error is bias and not noise.
#
# ### Where the correction fails
#
# The formula assumes that the judge makes mistakes at the same rates in production as in calibration. Suppose the new release writes longer answers, and the judge likes long answers: its specificity drops from 0.70 to 0.50.

# %%
def biased_judge(is_good, spec, r):
    return np.where(is_good, r.random(len(is_good)) < SENS, r.random(len(is_good)) < 1 - spec)

m_new = biased_judge(rng.random(20_000) < theta, 0.50, rng).mean()
print(f"nothing improved (truth still {theta}), yet the corrected estimate says {corrected(m_new, sens, spec):.3f}")

# %% [markdown]
# So a fixed part of the human labeling must continue after launch. A few dozen fresh labels per week are enough to notice that the judge has drifted.
#
# ## 5. A/B tests
#
# ### Sample size
#
# The formula from the page, for a 5% false-alarm rate and 80% power:

# %%
def users_per_group(p_a, p_b, z_alpha=1.96, z_power=0.8416):
    return (z_alpha + z_power) ** 2 * (p_a * (1 - p_a) + p_b * (1 - p_b)) / (p_b - p_a) ** 2

for lift in (0.05, 0.03, 0.015, 0.01):
    print(f"60% -> {0.60 + lift:.1%}: {users_per_group(0.60, 0.60 + lift):8,.0f} users per group")

# %%
def z_score(a, b, n):
    """Difference of two proportions divided by its standard error. a and b count successes out of n."""
    pool = (a + b) / (2 * n)
    return (b - a) / n / np.sqrt(2 * pool * (1 - pool) / n)

def power_by_simulation(p_a, p_b, n, trials, r):
    z = z_score(r.binomial(n, p_a, trials), r.binomial(n, p_b, trials), n)
    return (np.abs(z) > 1.96).mean()

n = math.ceil(users_per_group(0.60, 0.63))
print(f"n = {n}:  declared different when the lift is real: {power_by_simulation(0.60, 0.63, n, 20_000, rng):.1%}")
print(f"          declared different when nothing changed: {power_by_simulation(0.60, 0.60, n, 20_000, rng):.1%}")

# %% [markdown]
# The simulation confirms both promises. Now break one of them.
#
# ### Peeking
#
# Look at the running result several times, and stop at the first look that seems significant. Nothing is different between A and B. Guess the false-alarm rate for 5 looks and for 20.

# %%
def running_z(p_a, p_b, n, looks, trials, r):
    """z-scores at each look, shape (trials, looks). Users arrive in equal chunks."""
    chunk = n // looks
    a = r.binomial(chunk, p_a, (trials, looks)).cumsum(axis=1)
    b = r.binomial(chunk, p_b, (trials, looks)).cumsum(axis=1)
    return z_score(a, b, chunk * np.arange(1, looks + 1))

looks = [1, 2, 3, 5, 10, 20, 50]
false_alarm = [(np.abs(running_z(0.6, 0.6, 5000, k, 20_000, rng)).max(axis=1) > 1.96).mean() for k in looks]
for k, f in zip(looks, false_alarm):
    print(f"{k:3d} looks: {f:5.1%} false winners")

# %% [markdown]
# ### A limit that allows peeking
#
# If you want to look 10 times, demand stronger evidence at each look. By simulation, find the limit $c$ for which the *largest* of the 10 z-scores exceeds $c$ in only 5% of tests with no difference. This is the idea behind sequential tests with a constant limit.

# %%
z0 = np.abs(running_z(0.6, 0.6, 5000, 10, 40_000, rng)).max(axis=1)
c = np.percentile(z0, 95)
check = np.abs(running_z(0.6, 0.6, 5000, 10, 40_000, rng)).max(axis=1)  # fresh data, so the check is fair
print(f"limit {c:.2f} in place of 1.96, false winners with 10 looks: {(check > c).mean():.1%}")

z1 = np.abs(running_z(0.60, 0.63, 5000, 10, 20_000, rng))
stopped = z1 > c
first = np.where(stopped.any(axis=1), stopped.argmax(axis=1) + 1, 10)
print(f"with a real lift of 3 points: detected {stopped.any(axis=1).mean():.0%}, average users per group {first.mean() * 500:,.0f} of 5,000")
print(f"looking once at the end:      detected {(z1[:, -1] > 1.96).mean():.0%}, always 5,000 users per group")

# %% [markdown]
# The stricter limit loses some power and in exchange often lets you stop early. Peeking is fine when it is part of the plan.
#
# ### Randomize users, not requests
#
# Some people ask often, and their outcomes are alike. We simulate 200 users per group with 25 requests each, where each user has a personal success rate. Again nothing differs between A and B.

# %%
def clustered_test(r, users=200, per_user=25):
    personal = r.beta(3, 2, (2, users))                                # personal success rates, mean 0.6
    wins = r.binomial(per_user, personal)
    n = users * per_user
    by_request = z_score(wins[0].sum(), wins[1].sum(), n)              # pretends all requests are independent
    rates = wins / per_user
    se = math.sqrt(rates[0].var(ddof=1) / users + rates[1].var(ddof=1) / users)
    return abs(by_request) > 1.96, abs((rates[1].mean() - rates[0].mean()) / se) > 1.96

out = np.array([clustered_test(rng) for _ in range(3000)])
print(f"false winners when requests are counted as independent: {out[:, 0].mean():.0%}")
print(f"false winners when each user counts once:               {out[:, 1].mean():.0%}")

# %% [markdown]
# The dashboard would say "10,000 requests" and be badly overconfident. The real sample is 400 people.
#
# ## 6. Slices, with intervals
#
# A slice of 20 cases can show almost any rate. The **Wilson interval** is a confidence interval for a proportion that behaves well for small counts and for rates near 0 or 1.

# %%
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half

idx = random_sample(1000, np.random.default_rng(5))
fig, ax = plt.subplots(figsize=(6.6, 2.8))
for t, name in enumerate(TOPICS):
    ok = log_pass[idx][log_topic[idx] == t]
    lo, hi = wilson(ok.sum(), len(ok))
    print(f"{name:>8}: {ok.sum():3d} of {len(ok):3d}   rate {ok.mean():.2f}   interval {lo:.2f} to {hi:.2f}")
    ax.plot([lo, hi], [t, t], color="#2747D4", lw=4, alpha=0.4); ax.plot(ok.mean(), t, "o", color="#2747D4"); ax.plot(TRUE_PASS[t], t, "|", color="#B3261E", ms=16, mew=2)
ax.set_yticks(range(4)); ax.set_yticklabels(TOPICS); ax.set_ylim(-0.6, 3.6); ax.set_xlabel("pass rate"); ax.set_xlim(0, 1); ax.set_title("Dot: estimate. Bar: 95% interval. Red: truth"); plt.tight_layout(); plt.show()

# %% [markdown]
# With 1,000 random cases the big topics are pinned down, and safety is still wide open. Report the interval beside every slice, and send the next labeling hour where the bar is widest and the stakes are highest.
#
# ## On your own machine
#
# A real judge is a model call with a rubric. Keep the rubric narrow, ask for the reason before the verdict, and demand a structured reply (week 36). This sketch is not run here.
#
# ```python
# RUBRIC = """You check answers from a shop's support assistant.
# Policy text: {policy}
# Question: {question}
# Answer: {answer}
# Is every statement about policy supported by the policy text?
# Reply with JSON: {{"reason": "<one sentence>", "pass": true or false}}"""
#
# def judge(case):
#     reply = client.generate(model="your-judge-model", prompt=RUBRIC.format(**case))   # your provider's call
#     return json.loads(reply.text)["pass"]
#
# # Label 300 answers by hand, run the judge on the same 300, and reuse sections 2 and 4 unchanged.
# ```
#
# ## Recap
#
# - Redact, stratify, then weight.
# - Compare agreement with chance.
# - Read flips, and let critical cases block a release.
# - A judge's bias can be corrected with human labels, as long as the judge keeps behaving as it did during calibration.
# - Fix the sample size or use a sequential limit, and count the unit you randomized.
#
# Next: the practice notebook.
