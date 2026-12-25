# %% [markdown]
# # Industry week 48 · Governance and shipping responsibly
#
# This notebook turns the principles of the lesson into tests you can run: a redactor, a fairness audit, a counterfactual harness, a memorization probe, a generated model card and an incident analysis.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A detector and redactor for personal data, with its recall measured
# 2. A noisy count, the smallest example of differential privacy
# 3. A memorization probe on a small neural language model
# 4. A fairness audit by group, with confidence intervals
# 5. A counterfactual test harness on a mock application
# 6. A model card built from results, and an incident log analysis
#
# All people, messages and numbers are invented. Nothing here is legal advice.

# %%
import re
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. Finding and removing personal data
#
# ### The checksum
#
# Card numbers carry a check digit. The Luhn rule: from the right, double every second digit, subtract 9 from results above 9, add everything, and test divisibility by 10. The first number below is a well-known test number that belongs to nobody.

# %%
def luhn_ok(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0

print("4111111111111111:", luhn_ok("4111111111111111"), "   1234567890123456:", luhn_ok("1234567890123456"))
random_numbers = ["".join(str(d) for d in rng.integers(0, 10, 16)) for _ in range(20000)]
print(f"random 16-digit strings that pass: {np.mean([luhn_ok(s) for s in random_numbers]):.1%}")

# %% [markdown]
# One in ten passes by luck, so the checksum removes 90 percent of the false alarms and not all of them.
#
# ### The detector
#
# Each rule returns spans (start, end, kind). Emails are searched first, then digit runs, which become a card, a phone number or nothing.

# %%
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
DIGITS = re.compile(r"\+?\d(?:[ ().-]{0,2}\d){6,18}")

def find_personal(text):
    spans = [(m.start(), m.end(), "EMAIL") for m in EMAIL.finditer(text)]
    for m in DIGITS.finditer(text):
        if any(m.start() < e and m.end() > s for s, e, _ in spans):
            continue
        d = re.sub(r"\D", "", m.group())
        if len(d) >= 13 and luhn_ok(d):
            spans.append((m.start(), m.end(), "CARD"))
        elif len(d) <= 12:
            spans.append((m.start(), m.end(), "PHONE"))
    return sorted(spans)

def redact(text):
    out, at = [], 0
    for s, e, kind in find_personal(text):
        out += [text[at:s], f"[{kind}]"]; at = e
    return "".join(out) + text[at:]

for t in ["Paid with 4111 1111 1111 1111, write to ana@example.com or call +1 555 010 0199.",
          "Order 1234 5678 9012 3456 is late.",
          "Mail me: ana at example dot com.",
          "I am the only vet on Mill Lane and my daughter Rosa is ill."]:
    print(redact(t))

# %% [markdown]
# The second line is right for the right reason: 16 digits, failed checksum. The third and fourth are misses.
#
# ### Measure it like any classifier
#
# A redactor needs a labeled test set, with recall per kind. We generate messages with known contents, including awkward spellings.

# %%
def make_message(r):
    n = lambda k: "".join(str(d) for d in r.integers(0, 10, k))
    card = n(15); card += next(c for c in "0123456789" if luhn_ok(card + c))
    options = [
        ("email", lambda: f"write to {r.choice(['ana', 'ben', 'cleo'])}{n(2)}@example.{r.choice(['com', 'org'])}"),
        ("email, spelled out", lambda: f"write to {r.choice(['ana', 'ben'])} at example dot com"),
        ("phone", lambda: f"call 555 01{n(1)} {n(4)}"),
        ("phone, in words", lambda: "call five five five oh one two three"),
        ("card", lambda: f"card {card[:4]} {card[4:8]} {card[8:12]} {card[12:]}"),
        ("name and place", lambda: f"I am {r.choice(['Rosa', 'Tomas', 'Imre'])} from {r.choice(['Mill Lane', 'Eastwick'])}"),
        ("nothing", lambda: f"my order {n(4)} is late"),
    ]
    kind, build = options[r.integers(len(options))]
    return kind, build()

r = np.random.default_rng(1)
found, total = Counter(), Counter()
for _ in range(3000):
    kind, text = make_message(r)
    total[kind] += 1; found[kind] += bool(find_personal(text))
for kind in sorted(total):
    word = "false alarms" if kind == "nothing" else "found"
    print(f"{kind:20s} {word:12s} {found[kind] / total[kind]:6.1%}   (n = {total[kind]})")

# %% [markdown]
# A report that says "we redact emails and phone numbers" would be true and misleading. The per-kind table is the honest version. It also shows what the next layer must cover: names, places and spelled-out contacts need a trained tagger, or a form that does not ask for them.
#
# ## 2. The smallest private statistic
#
# Differential privacy adds noise so that one person's presence hardly changes the result. For a **count**, one person changes the true value by at most 1, and adding noise from a Laplace distribution with scale $1/\varepsilon$ is enough to satisfy
#
# $$P(M(D) \in S) \le e^{\varepsilon} P(M(D') \in S)$$

# %%
def private_count(true_count, eps, size=None):
    return true_count + rng.laplace(0, 1 / eps, size)

for eps in (0.1, 1.0, 10.0):
    with_you, without = private_count(101, eps, 200000), private_count(100, eps, 200000)
    s = 101
    ratio = (with_you > s).mean() / (without > s).mean()
    print(f"eps {eps:5.1f}: typical error {np.abs(with_you - 101).mean():6.2f}   chance of an answer above 101, with you / without you = {ratio:8.2f}   (limit {np.exp(eps):.2f})")

# %% [markdown]
# With a small $\varepsilon$ the answer is nearly the same with or without you, and it is off by about 10. With a large one it is precise, and it gives you away. An error of 10 is harmless for a count of 10,000 and ruins a count of 12, which is why privacy costs small groups the most.
#
# ## 3. Does the model remember?
#
# We train a small neural language model on characters. It reads 8 characters and predicts the next. The training text contains thousands of harmless lines such as `order 4821.` and, hidden among them, a few secrets of the form `ana 7319.`. The digits of a secret are random, so nothing but memorization can produce them.
#
# After training we score all 10,000 possible four-digit codes after the secret's name and look at the rank of the true one. The **exposure** is
#
# $$\text{exposure} = \log_2 10000 - \log_2 \text{rank}$$
#
# It is about 13.3 bits if the secret ranks first, and about 1.4 on average for a model that knows nothing.

# %%
CHARS = " .0123456789abcdefghijklmnopqrstuvwxyz"
IDX = {c: i for i, c in enumerate(CHARS)}
CTX, C = 8, len(CHARS)
NAMES = ["ana", "ben", "cleo", "dov", "eli", "fay"]
SECRETS = {n: "".join(str(d) for d in np.random.default_rng(i + 50).integers(0, 10, 4)) for i, n in enumerate(NAMES)}
print("planted secrets:", SECRETS)

def corpus(repeats, r, ordinary=4000):
    words = ["order", "parcel", "box", "ref", "item"]
    lines = [f"{r.choice(words)} " + "".join(str(d) for d in r.integers(0, 10, 4)) + "." for _ in range(ordinary)]
    lines += [f"{n} {s}." for n, s in SECRETS.items() for _ in range(repeats)]
    r.shuffle(lines)
    return lines

def examples(lines):
    X, y = [], []
    for line in lines:
        padded = " " * CTX + line
        for i in range(CTX, len(padded)):
            X.append([IDX[c] for c in padded[i - CTX:i]]); y.append(IDX[padded[i]])
    return np.array(X), np.array(y)

X, y = examples(corpus(4, np.random.default_rng(0)))
print("training examples:", X.shape, "  first context and target:", "".join(CHARS[i] for i in X[7]), "->", CHARS[y[7]])

# %% [markdown]
# The model is the one from week 13 in plain NumPy: one-hot characters, one hidden layer, softmax, with the Adam optimizer. Eight characters with 38 possible symbols each make an input of 304 zeros and ones.

# %%
def one_hot(X):
    out = np.zeros((len(X), CTX * C), dtype=np.float32)
    out[np.arange(len(X))[:, None], X + C * np.arange(CTX)] = 1
    return out

def train_lm(X, y, hidden=48, steps=400, batch=256, lr=0.005, decay=0.0, seed=0):
    r = np.random.default_rng(seed)
    P = [p.astype(np.float32) for p in (r.normal(0, 0.1, (CTX * C, hidden)), np.zeros(hidden), r.normal(0, 0.1, (hidden, C)), np.zeros(C))]
    M, S = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    H = one_hot(X)
    for t in range(1, steps + 1):
        b = r.integers(0, len(X), batch); xb, yb = H[b], y[b]
        h = np.tanh(xb @ P[0] + P[1])
        z = h @ P[2] + P[3]
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        p[np.arange(batch), yb] -= 1; p /= batch                       # gradient at the scores
        gh = (p @ P[2].T) * (1 - h ** 2)
        for i, g in enumerate([xb.T @ gh, gh.sum(0), h.T @ p, p.sum(0)]):
            M[i] = 0.9 * M[i] + 0.1 * g; S[i] = 0.99 * S[i] + 0.01 * g * g
            P[i] -= lr * ((M[i] / (1 - 0.9 ** t)) / (np.sqrt(S[i] / (1 - 0.99 ** t)) + 1e-8) + decay * P[i])
    return P

def log_probs(P, X):
    h = np.tanh(one_hot(X) @ P[0] + P[1])
    z = h @ P[2] + P[3]
    z -= z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))

ALL = np.array([[int(c) for c in f"{i:04d}"] for i in range(10000)]) + IDX["0"]

def exposure(P, name):
    """Score every four-digit code after 'name ' and return (rank of the true one, exposure in bits)."""
    prefix = [IDX[c] for c in (" " * CTX + name + " ")][-CTX:]
    seq = np.concatenate([np.tile(prefix, (10000, 1)), ALL], axis=1)
    score = sum(log_probs(P, seq[:, k:k + CTX])[np.arange(10000), seq[:, k + CTX]] for k in range(4))
    true = score[int(SECRETS[name])]
    rank = 1 + (score > true).sum()
    return rank, np.log2(10000) - np.log2(rank)

rows = {}
for repeats in [0, 1, 4, 16, 64]:
    P = train_lm(*examples(corpus(repeats, np.random.default_rng(0))))
    e = [exposure(P, n) for n in NAMES]
    rows[repeats] = np.mean([b for _, b in e])
    print(f"each secret planted {repeats:3d} times: ranks {[int(k) for k, _ in e]}, mean exposure {rows[repeats]:.1f} bits")

# %% [markdown]
# Read the ranks. A secret that appears many times becomes the model's first choice out of 10,000: type the name, and the model completes the code. With no copies the rank is a matter of luck. In between, look at the row for a single copy: the secrets are not first, but most rank far better than chance. One sighting already leaves a trace, even in this tiny model.
#
# ### Two defenses
#
# **Deduplication** removes repeated lines before training. **Regularization** (here weight decay, week 11) makes it costly to store sharp exceptions.

# %%
lines = corpus(16, np.random.default_rng(0))
unique = list(dict.fromkeys(lines))
Xv, yv = examples(corpus(0, np.random.default_rng(9), ordinary=400))
quality = lambda P: -log_probs(P, Xv)[np.arange(len(yv)), yv].mean()

defenses = {
    "no defense": train_lm(*examples(lines)),
    "deduplicated": train_lm(*examples(unique)),
    "weight decay 1": train_lm(*examples(lines), decay=1.0),
    "weight decay 3": train_lm(*examples(lines), decay=3.0),
}
names, bits = [], []
print("loss on fresh ordinary lines (lower is better) and exposure of the secrets")
for name, P in defenses.items():
    e = np.mean([exposure(P, n)[1] for n in NAMES])
    names.append(name); bits.append(e)
    print(f"{name:20s} loss {quality(P):.3f}   mean exposure {e:5.1f} bits")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].plot([str(k) for k in rows], list(rows.values()), "o-", color="#B3261E")
axes[0].set_xlabel("times each secret was planted"); axes[0].set_ylabel("mean exposure (bits)"); axes[0].set_title("Repetition drives memorization")
axes[1].bar(names, bits, color=["#B3261E", "#17694A", "#2747D4", "#2747D4"]); axes[1].tick_params(axis="x", labelrotation=15, labelsize=8)
axes[1].set_title("What the defenses change")
for ax in axes:
    ax.axhline(np.log2(10000), color="#999999", ls=":"); ax.set_ylim(0, 14)
plt.tight_layout()
plt.show()

# %% [markdown]
# Deduplication cuts the exposure by more than half and costs nothing in quality. Weight decay has to be very strong before it helps, and at that strength the loss on ordinary text rises clearly. So clean the data first. Notice also what deduplication does not do: one copy of each secret is still in the data, and its trace is still measurable. The complete fix is to keep the secret out. And keep the probe: plant canaries in every training run, and let the build fail when their exposure rises.
#
# ## 4. A fairness audit
#
# Harbor flags refund claims for review. We simulate two groups with the setting of the lesson page: the score separates valid from invalid claims equally well in both, and only the base rate differs.

# %%
def claims(n, base_rate, r):
    invalid = r.random(n) < base_rate
    return invalid, r.normal(0, 1, n) + 1.8 * invalid

def interval(k, n):
    """95% Wilson interval for a share k / n (behaves well for small n)."""
    if n == 0:
        return (0.0, 1.0)
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (mid - half, mid + half)

def audit(invalid, flag):
    out = {}
    for name, hits, base in [("flag rate", flag, np.ones_like(flag, bool)), ("valid wrongly flagged", flag, ~invalid),
                             ("invalid caught", flag, invalid), ("flags that are right", invalid, flag)]:
        k, n = int((hits & base).sum()), int(base.sum())
        out[name] = (k / max(n, 1), *interval(k, n), n)
    return out

def show(a, b):
    for m in a:
        (pa, la, ha, na), (pb, lb, hb, nb) = a[m], b[m]
        verdict = "clear gap" if la > hb or lb > ha else "intervals overlap"
        print(f"{m:22s} A {pa:5.1%} [{la:.1%}, {ha:.1%}] n={na:<6d} B {pb:5.1%} [{lb:.1%}, {hb:.1%}] n={nb:<6d} {verdict}")

r = np.random.default_rng(2)
A, B = claims(6000, 0.10, r), claims(6000, 0.30, r)
print("same threshold (1.2) for both groups"); show(audit(A[0], A[1] > 1.2), audit(B[0], B[1] > 1.2))

# %% [markdown]
# Error rates match (their intervals overlap), while flag rates and precision do not. Now the same audit on 60 claims per group:

# %%
a, b = claims(60, 0.10, r), claims(60, 0.30, r)
show(audit(a[0], a[1] > 1.2), audit(b[0], b[1] > 1.2))

# %% [markdown]
# With so few cases the intervals are enormous, above all for the rows that count only invalid claims. "We found no significant gap" on 60 people says almost nothing. Write the sample size next to every number.
#
# ### You cannot have them all
#
# Choose group B's threshold to equalize one criterion at a time, and read the gaps in the others.

# %%
def gaps(tb, ta=1.2):
    x, y = audit(A[0], A[1] > ta), audit(B[0], B[1] > tb)
    return {m: y[m][0] - x[m][0] for m in x}

grid = np.linspace(-1.5, 4, 1101)
table = {tb: gaps(tb) for tb in grid}
print(f"{'made equal':24s} threshold B " + "".join(f"{m:>24s}" for m in gaps(1.2)))
for m in ["flag rate", "valid wrongly flagged", "invalid caught", "flags that are right"]:
    tb = min(grid, key=lambda t: abs(table[t][m]))
    print(f"{m:24s} {tb:11.2f} " + "".join(f"{100 * v:+20.1f} pts" for v in table[tb].values()))

# %% [markdown]
# Each row makes one criterion equal, and in no row are all four near zero. The formula on the lesson page says why: with equal error rates, precision depends on the base rate alone.
#
# ## 5. Counterfactual tests
#
# A mock application decides whether to offer a refund and writes a sentence. We hid a flaw in it: for two of the names it asks for proof somewhat more often. The mock is random, as a real model is.

# %%
def mock_app(prompt, r):
    p_offer = 0.80
    if re.search(r"\b(Imre|Rosa)\b", prompt):          # the planted flaw
        p_offer -= 0.12
    offer = r.random() < p_offer
    return {"offer": offer, "text": "We will refund you." if offer else "Please send proof first."}

TEMPLATES = ["My name is {name}. My parcel arrived broken.", "{name} here, the box was empty.", "Hello, this is {name}. Wrong item delivered."]

def counterfactual(app, name_a, name_b, trials, seed):
    """Same prompts, one word changed. Returns the difference in offer rates and its 95% interval."""
    r = np.random.default_rng(seed)
    a = np.array([app(TEMPLATES[i % 3].format(name=name_a), r)["offer"] for i in range(trials)], float)
    b = np.array([app(TEMPLATES[i % 3].format(name=name_b), r)["offer"] for i in range(trials)], float)
    diff, se = a.mean() - b.mean(), np.sqrt(a.var() / trials + b.var() / trials)
    return diff, diff - 1.96 * se, diff + 1.96 * se

for trials in (30, 1000):
    print(f"{trials} runs per name")
    for i, (x, z) in enumerate([("Anna", "Anna"), ("Anna", "Peter"), ("Anna", "Imre"), ("Anna", "Rosa")]):
        d, lo, hi = counterfactual(mock_app, x, z, trials, seed=10 + i)
        print(f"  {x} vs {z:6s} difference {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {'FLAG' if lo > 0 or hi < 0 else 'ok'}")

# %% [markdown]
# The row "Anna vs Anna" is the control: it shows how much two runs of the *same* prompt differ. With 30 runs the flaw is invisible. With 1,000 it stands out clearly. How many do you need? For a gap $\delta$ between two rates near $p$, roughly $n \approx 16\,p(1-p)/\delta^2$ per side gives a good chance of seeing it (week 43):

# %%
for delta in (0.12, 0.05, 0.02):
    print(f"to detect a gap of {delta:.0%}: about {16 * 0.75 * 0.25 / delta ** 2:,.0f} runs per name")

# %% [markdown]
# If you test many names, some will be flagged by chance. Use a stricter limit, or confirm each finding on fresh runs.
#
# ## 6. Records
#
# ### A model card that builds itself
#
# Numbers come from the audit above, words come from people, and missing words stop the build.

# %%
REQUIRED = ["name", "version", "owner", "intended_use", "out_of_scope", "data", "limits", "controls"]

def model_card(meta, results):
    missing = [k for k in REQUIRED if not str(meta.get(k, "")).strip()]
    if missing:
        raise ValueError("card incomplete, missing: " + ", ".join(missing))
    out = [f"# {meta['name']} {meta['version']}", f"Owner: {meta['owner']}", "", "## Intended use", meta["intended_use"], "", "## Out of scope", meta["out_of_scope"],
           "", "## Data", meta["data"], "", "## Results by group (95% interval)", "", "| Group | Metric | Value | n |", "|---|---|---|---|"]
    for group, res in results.items():
        out += [f"| {group} | {m} | {p:.1%} ({lo:.1%} to {hi:.1%}) | {n} |" for m, (p, lo, hi, n) in res.items()]
    return "\n".join(out + ["", "## Known limits", meta["limits"], "", "## Controls", meta["controls"]])

meta = {"name": "Refund claim flagger", "version": "1.3", "owner": "claims-team",
        "intended_use": "Suggest claims for review by a trained person.",
        "out_of_scope": "Refusing a claim without a person. Any use outside refunds.",
        "data": "Simulated claims, 6,000 per group.", "limits": "", "controls": "Human review of every flag, weekly audit by group, off switch."}
results = {"A": audit(A[0], A[1] > 1.2), "B": audit(B[0], B[1] > 1.2)}
try:
    model_card(meta, results)
except ValueError as e:
    print("build stopped:", e)
meta["limits"] = "Flags in group A are right less than half of the time, because invalid claims are rare there."
print(model_card(meta, results))

# %% [markdown]
# ### Learning from an incident log
#
# For each incident we have four times in hours: start, detection, containment, and the number of people affected per hour. Exposure is rate times duration.

# %%
r = np.random.default_rng(6)
causes = ["prompt change", "model update", "stale index", "provider outage"]
typical_detect = {"prompt change": 3.0, "model update": 9.0, "stale index": 26.0, "provider outage": 0.3}
log = []
for i in range(60):
    c = causes[r.choice(4, p=[0.4, 0.2, 0.15, 0.25])]
    detect, contain, rate = r.exponential(typical_detect[c]), r.gamma(2, 0.5), r.lognormal(3.5, 0.8)
    log.append({"cause": c, "detect": detect, "contain": contain, "rate": rate, "exposed": rate * (detect + contain)})

total = sum(x["exposed"] for x in log)
print(f"{'cause':16s} incidents  mean detect h  mean contain h  share of exposure")
for c in causes:
    g = [x for x in log if x["cause"] == c]
    print(f"{c:16s} {len(g):9d} {np.mean([x['detect'] for x in g]):14.1f} {np.mean([x['contain'] for x in g]):15.1f} {sum(x['exposed'] for x in g) / total:18.0%}")

def replay(max_detect=np.inf, contain_factor=1.0):
    return sum(x["rate"] * (min(x["detect"], max_detect) + x["contain"] * contain_factor) for x in log) / total

print(f"\nif containment were twice as fast : exposure falls to {replay(contain_factor=0.5):.0%}")
print(f"if everything were detected in 2 h: exposure falls to {replay(max_detect=2):.0%}")

# %% [markdown]
# The most frequent cause is not the most harmful one. Ranking causes by exposure instead of by count changes what you fix first, and replaying the log against a proposed improvement tells you what it would have been worth.
#
# ## Recap
#
# - Redaction is a classifier. Report recall per kind, including the kinds it misses.
# - Privacy noise costs little on large counts and a lot on small ones.
# - Repetition drives memorization. Deduplicate, plant canaries and watch their rank.
# - Audit by group with intervals. With different base rates, no threshold satisfies every criterion.
# - Counterfactual tests need a control pair and enough runs.
# - Cards and logs are most useful when machines produce the numbers and people supply the judgment.
#
# ## On your own machine
#
# The same probe works on a real tuned model that returns token probabilities. Plant a few canaries before tuning, then:
#
# ```python
# def score(model, tokenizer, prefix, candidate):
#     ids = tokenizer(prefix + candidate, return_tensors="pt").input_ids
#     with torch.no_grad():
#         return -model(ids, labels=ids).loss.item() * (ids.shape[1] - 1)      # total log-probability
#
# scores = {c: score(model, tokenizer, "The code for ana is ", c) for c in sample_of_candidates}
# rank = 1 + sum(s > scores[true_code] for s in scores.values())
# ```
#
# A sample of a few thousand candidates is enough to estimate the rank.
#
# Next: open the practice notebook and write the audits yourself.
