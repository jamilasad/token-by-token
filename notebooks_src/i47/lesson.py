# %% [markdown]
# # Industry week 47 · Fine-tuning in production and data flywheels
#
# This notebook runs the whole decision for one job, message triage, on synthetic data: labels, splits, a learning curve, a cascade, a distilled student and the money.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A stream of messages and two classifiers, a small one and a large one
# 2. Label quality: agreement, votes and weak signals
# 3. Random split against time split
# 4. A learning curve and a forecast that we check
# 5. Calibration and a cascade
# 6. Distillation, a regression gate, and the break-even point
#
# The "models" are softmax classifiers trained with NumPy in a second or two. The large one reads every word. The small one reads a compressed version of the message, so it is cheaper and weaker, as in real life. All prices are example values.

# %%
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
QUEUES = ["lost parcel", "refund", "address", "complaint", "other"]
K, V, WORDS = len(QUEUES), 400, 9          # 5 queues, 400 different words, 9 words per message

# %% [markdown]
# ## 1. Messages and models
#
# Each queue has its own word frequencies. All queues share many common words, so messages can be ambiguous. A message is 9 words drawn from its queue's distribution, stored as a vector of counts.

# %%
common = rng.dirichlet(np.full(V, 0.3))
special = rng.dirichlet(np.full(V, 0.05), size=K)      # words typical for each queue
WORD_P = 0.6 * common + 0.4 * special
PRIOR = np.array([0.35, 0.25, 0.15, 0.15, 0.10])       # lost parcels are the most frequent queue

def messages(n, r, word_p=WORD_P):
    y = r.choice(K, size=n, p=PRIOR)
    X = np.array([r.multinomial(WORDS, word_p[c]) for c in y], dtype=float)
    return X, y

B = 160
SQUEEZE = np.eye(B)[rng.integers(0, B, V)]             # maps 400 words onto 160 shared buckets
small_view = lambda X: X @ SQUEEZE

X_test, y_test = messages(6000, rng)
print("a message has", int(X_test[0].sum()), "words; the small model sees", small_view(X_test).shape[1], "numbers in place of", V)

# %% [markdown]
# Training is full-batch gradient descent on cross-entropy (weeks 5 and 6), with a little momentum. The targets may be class numbers or, later, whole probability rows.

# %%
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def train(X, target, steps=300, lr=0.6, decay=1e-4):
    T = np.eye(K)[target] if np.ndim(target) == 1 else target
    W, b = np.zeros((X.shape[1], K)), np.zeros(K)
    vW, vb = np.zeros_like(W), np.zeros_like(b)
    for _ in range(steps):
        G = (softmax(X @ W + b) - T) / len(X)
        vW = 0.9 * vW + X.T @ G + decay * W
        vb = 0.9 * vb + G.sum(axis=0)
        W -= lr * vW; b -= lr * vb
    return W, b

logits = lambda model, X: X @ model[0] + model[1]
accuracy = lambda model, X, y: (logits(model, X).argmax(axis=1) == y).mean()

X_big, y_big = messages(12000, rng)
large = train(X_big, y_big)                            # stands in for the hosted model
X_lab, y_lab = messages(400, rng)                      # the 400 labels we own
small = train(small_view(X_lab), y_lab)
print(f"large model                 : {accuracy(large, X_test, y_test):.3f}")
print(f"small model, our 400 labels : {accuracy(small, small_view(X_test), y_test):.3f}")

# %% [markdown]
# That gap is the starting point of the week. We can close it with better labels, with more labels, by sharing the work, or by letting the large model teach the small one.
#
# ## 2. Are the labels any good?
#
# Three annotators label 400 messages. Each has a different error rate. Agreement by chance is not zero, so we use Cohen's kappa:
#
# $$\kappa = \frac{p_{\text{agree}} - p_{\text{chance}}}{1 - p_{\text{chance}}}$$

# %%
def annotate(y, error, r):
    wrong = r.random(len(y)) < error
    return np.where(wrong, (y + r.integers(1, K, len(y))) % K, y)

def kappa(a, b):
    agree = (a == b).mean()
    chance = sum((a == k).mean() * (b == k).mean() for k in range(K))
    return (agree - chance) / (1 - chance)

ann = [annotate(y_lab, e, rng) for e in (0.08, 0.12, 0.30)]
for i, j in [(0, 1), (0, 2), (1, 2)]:
    print(f"annotators {i} and {j}: agree {(ann[i] == ann[j]).mean():.0%}, kappa {kappa(ann[i], ann[j]):.2f}")
votes = np.array([np.bincount([a[n] for a in ann], minlength=K).argmax() for n in range(len(y_lab))])
print("true error rates:", [f"{(a != y_lab).mean():.0%}" for a in ann], "  majority vote:", f"{(votes != y_lab).mean():.0%}")

# %% [markdown]
# In real life the last line is not available: nobody hands you the truth. The kappas are, and they point at annotator 2, who agrees least with both others. The usual next step is a conversation about the labeling guide, not a dismissal: low agreement often means that the guide is unclear.
#
# ### Weak signals
#
# When a support agent moves a ticket to another queue, that hints that the first queue was wrong. Agents do not always bother, so the signal is biased. We estimate how good it is on a small sample with human labels.

# %%
X_log, y_log = messages(5000, rng)
model_queue = logits(small, small_view(X_log)).argmax(axis=1)
moved = (model_queue != y_log) & (rng.random(len(y_log)) < 0.6)       # agents fix 60% of the mistakes
weak = np.where(moved, y_log, model_queue)                            # "the final queue is the truth"
sample = rng.choice(len(y_log), 300, replace=False)
print(f"weak labels wrong, estimated from 300 checked cases: {(weak[sample] != y_log[sample]).mean():.1%}")
print(f"  among tickets that were moved   : {(weak[moved] != y_log[moved]).mean():.1%}")
print(f"  among tickets nobody touched    : {(weak[~moved] != y_log[~moved]).mean():.1%}")

# %% [markdown]
# "Nobody touched it" does not mean "it was right". If we trained on all the weak labels, the model would learn to repeat its own mistakes. The moved tickets are excellent labels, and they are only hard cases. A sensible mix is: moved tickets, plus a random sample labeled by people who do not see the model's choice.
#
# ## 3. The split decides what you see
#
# Now a stream over six months with two features of real logs. Word use drifts a little every month. And there are **incidents**: one event produces 25 messages that are nearly copies of each other, all belonging to the same queue.

# %%
def stream(r, months=6, incidents=8, plain=250):
    X, y, month, group = [], [], [], []
    p = WORD_P.copy(); gid = 0
    for m in range(months):
        p = 0.88 * p + 0.12 * r.dirichlet(np.full(V, 0.05), size=K)          # drift: new words appear
        Xm, ym = messages(plain, r, p)
        for x, c in zip(Xm, ym):
            X.append(x); y.append(c); month.append(m); group.append(gid); gid += 1
        for _ in range(incidents):
            c = r.integers(K)
            base = r.multinomial(WORDS, 0.9 * common + 0.1 * p[c]).astype(float)     # wording says little about the queue
            for _ in range(25):
                x = base.copy(); x[r.integers(V)] += 1                       # nearly a copy
                X.append(x); y.append(c); month.append(m); group.append(gid)
            gid += 1
    return np.array(X), np.array(y), np.array(month), np.array(group)

X_s, y_s, month, group = stream(np.random.default_rng(3))
print("messages:", len(y_s), "  from incidents: %.0f%%" % (100 * (np.bincount(group)[group] > 1).mean()))

past, future = month < 5, month == 5
idx = rng.permutation(np.where(past)[0]); cut = int(0.8 * len(idx))
random_train, random_test = idx[:cut], idx[cut:]
time_train, time_test = np.where(month < 4)[0], np.where(month == 4)[0]

acc_random = accuracy(train(X_s[random_train], y_s[random_train]), X_s[random_test], y_s[random_test])
acc_time = accuracy(train(X_s[time_train], y_s[time_train]), X_s[time_test], y_s[time_test])
acc_real = accuracy(train(X_s[past], y_s[past]), X_s[future], y_s[future])
print(f"random split says            : {acc_random:.3f}")
print(f"time split says              : {acc_time:.3f}")
print(f"what month 6 really delivers : {acc_real:.3f}")

# %% [markdown]
# The random split is wildly optimistic. The time split is much nearer to what the next month delivers, and here it errs on the cautious side, partly because it had a month less to train on. The share of incident messages is exaggerated to make the effect plain.
#
# Which of the two causes is to blame? Split the test messages of the random split into those whose incident also appears in training and those that stand alone:

# %%
m_rand = train(X_s[random_train], y_s[random_train])
twin = np.isin(group[random_test], group[random_train])
print(f"test messages with a twin in training: {twin.mean():.0%}")
print(f"  accuracy with a twin    {accuracy(m_rand, X_s[random_test][twin], y_s[random_test][twin]):.3f}")
print(f"  accuracy without a twin {accuracy(m_rand, X_s[random_test][~twin], y_s[random_test][~twin]):.3f}")

# %% [markdown]
# With a twin, the model is nearly always right, because it remembers. Without one it is clearly weaker, and even that number is flattered: the training set still contains messages from the same months. The rest of the gap down to the future is drift.
#
# ## 4. What would more labels buy?
#
# Train the small model on 50 to 800 labels, fit $a - b\,n^{-c}$, forecast larger sizes, and then check the forecast, because here we can.

# %%
X_pool, y_pool = messages(9000, rng)
S_pool, S_test = small_view(X_pool), small_view(X_test)
sizes = [50, 100, 200, 400, 800, 1600, 3200, 6400]

def curve_point(n, repeats=6):
    out = []
    for _ in range(repeats if n < 3000 else 2):
        pick = rng.choice(len(y_pool), n, replace=False)
        out.append(accuracy(train(S_pool[pick], y_pool[pick], decay=1e-3), S_test, y_test))
    return np.mean(out)

measured = np.array([curve_point(n) for n in sizes])
for n, a in zip(sizes, measured):
    print(f"{n:5d} labels  {a:.3f}")

# %%
def fit_curve(n, acc):
    """Least squares for a - b * n**-c. For each c on a grid, a and b come from a linear fit."""
    best = None
    for c in np.linspace(0.05, 2, 196):
        A = np.column_stack([np.ones(len(n)), -np.asarray(n, float) ** -c])
        (a, b), *_ = np.linalg.lstsq(A, acc, rcond=None)
        err = ((A @ [a, b] - acc) ** 2).sum()
        if a <= 1 and (best is None or err < best[0]):
            best = (err, a, b, c)
    return best[1:]

a, b, c = fit_curve(sizes[:5], measured[:5])                # only what we could afford so far
predict = lambda n: a - b * np.asarray(n, float) ** -c
print(f"fitted on up to 800 labels: acc(n) = {a:.3f} - {b:.2f} * n^-{c:.2f}")
for n, m in list(zip(sizes, measured))[5:]:
    print(f"{n:5d} labels: forecast {predict(n):.3f}, measured {m:.3f}")

xs = np.geomspace(50, 6400, 100)
fig, ax = plt.subplots(figsize=(6.4, 3.5))
ax.plot(xs, predict(xs), color="#8A5A00", label="fitted on the first five points")
ax.plot(sizes[:5], measured[:5], "o", color="#17694A", label="measured, used in the fit")
ax.plot(sizes[5:], measured[5:], "o", mfc="none", color="#17694A", label="measured, held out")
ax.axvline(800, color="#999999", ls=":"); ax.set_xscale("log"); ax.set_xlabel("labels"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8)
ax.set_title("A forecast is only useful if you check it")
plt.show()

# %% [markdown]
# The forecast holds up well here, because five averaged points lie on a smooth curve. Do not count on that: with fewer or noisier points, as in the figure on the lesson page, the far end can be badly off. Buy labels one doubling at a time and refit after each.
#
# ## 5. Calibration and the cascade
#
# Our small model was trained on only 400 labels until it fitted them very well. Models in that situation tend to be overconfident. Compare promised confidence with real accuracy, on held-out messages.

# %%
X_val, y_val = messages(1500, rng)                          # labeled data used only for calibration
Z_val, Z_test = logits(small, small_view(X_val)), logits(small, S_test)

def reliability(Z, y, T=1.0, bins=10):
    p = softmax(Z / T); conf, ok = p.max(axis=1), p.argmax(axis=1) == y
    rows, ece = [], 0
    for lo in np.arange(bins) / bins:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.sum() > 20:
            rows.append((conf[m].mean(), ok[m].mean(), m.sum()))
            ece += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return np.array(rows), ece                               # ece: average gap, weighted by how many fall in each bin

def nll(Z, y, T):
    return -np.log(softmax(Z / T)[np.arange(len(y)), y] + 1e-12).mean()

Ts = np.linspace(0.5, 6, 111)
T_best = Ts[np.argmin([nll(Z_val, y_val, T) for T in Ts])]
before, ece0 = reliability(Z_test, y_test)
after, ece1 = reliability(Z_test, y_test, T_best)
print(f"best temperature on validation data: {T_best:.2f}")
print(f"average gap between promise and reality on test data: before {ece0:.3f}, after {ece1:.3f}")
print("accuracy before and after:", (Z_test.argmax(1) == y_test).mean().round(3), ((Z_test / T_best).argmax(1) == y_test).mean().round(3))

# %%
fig, ax = plt.subplots(figsize=(4.4, 4))
ax.plot([0, 1], [0, 1], color="#999999", ls=":")
ax.plot(before[:, 0], before[:, 1], "o-", color="#B3261E", label="raw")
ax.plot(after[:, 0], after[:, 1], "o-", color="#17694A", label=f"divided by T = {T_best:.2f}")
ax.set_xlabel("confidence it reports"); ax.set_ylabel("share really correct"); ax.legend(fontsize=8); ax.set_title("Temperature scaling")
plt.show()

# %% [markdown]
# One number, fitted on 1,500 messages, moves the curve onto the diagonal. Accuracy is untouched, because dividing all logits by the same number never changes which is largest.
#
# Now the cascade. Every message goes to the small model. Those below the threshold go to the large one as well.

# %%
C_SMALL, C_LARGE = 0.20, 4.00                               # example dollars per 1,000 messages
big_ok = logits(large, X_test).argmax(1) == y_test

def cascade(threshold, T):
    p = softmax(Z_test / T); conf = p.max(1); keep = conf >= threshold
    ok = np.where(keep, p.argmax(1) == y_test, big_ok)
    kept_acc = (p.argmax(1) == y_test)[keep].mean() if keep.any() else float("nan")
    promised = conf[keep].mean() if keep.any() else float("nan")
    return {"escalated": 1 - keep.mean(), "cost": C_SMALL + (1 - keep.mean()) * C_LARGE, "accuracy": ok.mean(), "kept": kept_acc, "promised": promised}

for name, T in [("raw scores", 1.0), ("calibrated", T_best)]:
    m = cascade(0.9, T)
    print(f"{name}: threshold 0.90 -> escalated {m['escalated']:.0%}, cost ${m['cost']:.2f}, accuracy {m['accuracy']:.3f}")
    print(f"    answers kept by the small model: promised {m['promised']:.3f}, really right {m['kept']:.3f}")

# %% [markdown]
# With raw scores the kept answers promise far more than they deliver, so the same threshold escalates too little. After calibration, promise and reality agree, and you can reason about the threshold.
#
# The full trade-off, compared with a dumb baseline that escalates at random:

# %%
grid = [cascade(t, T_best) for t in np.linspace(0, 1.001, 80)]
cost, acc = [g["cost"] for g in grid], [g["accuracy"] for g in grid]
s_acc, l_acc = (Z_test.argmax(1) == y_test).mean(), big_ok.mean()
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(cost, acc, color="#2747D4", label="cascade by confidence")
ax.plot([C_SMALL, C_SMALL + C_LARGE], [s_acc, l_acc], color="#999999", ls="--", label="escalate at random")
ax.plot([C_LARGE], [l_acc], "o", color="#8A5A00", label="large model only")
ax.set_xlabel("dollars per 1,000 messages"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8); ax.set_title("What a useful confidence buys")
plt.show()
target = l_acc - 0.01
ok = [g for g in grid if g["accuracy"] >= target]
best = min(ok, key=lambda g: g["cost"])
print(f"cheapest cascade within one point of the large model ({l_acc:.3f}): ${best['cost']:.2f}, {best['escalated']:.0%} escalated")

# %% [markdown]
# The area between the blue line and the dashed one is the value of the confidence score. If your router does not beat random mixing, it is not routing.
#
# ## 6. Distill, gate, count
#
# ### Distillation
#
# The large model labels 8,000 unlabeled messages. The small model is trained on its full probability rows (soft targets, week 32). For comparison we also train on the teacher's hard decisions, and on true labels, which would be the expensive option.

# %%
teacher_p = softmax(logits(large, X_pool[:8000]))
S_big = S_pool[:8000]
students = {
    "400 human labels": small,
    "8,000 teacher labels, hard": train(S_big, teacher_p.argmax(1)),
    "8,000 teacher labels, soft": train(S_big, teacher_p),
    "8,000 human labels": train(S_big, y_pool[:8000]),
}
for name, m in students.items():
    print(f"{name:28s} {accuracy(m, S_test, y_test):.3f}")
print(f"{'teacher itself':28s} {l_acc:.3f}")

# %% [markdown]
# With the teacher's labels the student gets about as far as with thousands of human labels. The gap that is left is the price of the small model's limited view, and no amount of labels closes it.
#
# ### A regression gate
#
# Before the distilled student replaces the old small model, it must pass conditions agreed in advance, including one for every queue.

# %%
def scorecard(model):
    pred = logits(model, S_test).argmax(1)
    out = {"overall": (pred == y_test).mean()}
    for k, q in enumerate(QUEUES):
        out[q] = (pred[y_test == k] == k).mean()
    return out

def gate(new, old, min_gain=0.0, max_drop=0.02):
    reasons = [] if new["overall"] >= old["overall"] + min_gain else ["no overall gain"]
    reasons += [f"worse on '{q}' ({old[q]:.2f} -> {new[q]:.2f})" for q in QUEUES if new[q] < old[q] - max_drop]
    return not reasons, reasons

old = scorecard(small)
distilled = scorecard(students["8,000 teacher labels, soft"])
shifted = (students["8,000 teacher labels, soft"][0], students["8,000 teacher labels, soft"][1] + np.array([0.5, 0.3, 0, 0, -2.2]))
favors_big_queues = scorecard(shifted)
print("distilled student     :", round(distilled["overall"], 3), gate(distilled, old))
print("favors large queues   :", round(favors_big_queues["overall"], 3), gate(favors_big_queues, old))

# %% [markdown]
# The second candidate leans toward the big queues. Its overall accuracy still beats the old model, and it has become much worse at the smallest queue. The average hides it; the gate does not.
#
# ### The money
#
# $$m = \frac{F}{N\,(c_{\text{before}} - c_{\text{after}}) - U}$$

# %%
def break_even(F, N, before, after, U):
    net = N / 1000 * (before - after) - U                   # prices are per 1,000 requests
    return F / net if net > 0 else float("inf")

print("lesson example, 500k requests a month:", break_even(12000, 500_000, 4.00, 0.40, 600), "months")
for N in [100_000, 200_000, 500_000, 2_000_000]:
    print(f"{N:>9,d} a month -> {break_even(12000, N, 4.00, 0.40, 600):6.1f} months")

# %% [markdown]
# Compare the project with its cheapest rival, not only with today's system. The cascade from section 5 needs almost no upfront work:

# %%
months = np.arange(0, 25); N = 500
paths = {"large model only": (0, C_LARGE, 0), "cascade": (3000, best["cost"], 300), "distilled student": (12000, 0.40, 600)}
fig, ax = plt.subplots(figsize=(6.2, 3.5))
for (name, (F, price, U)), col in zip(paths.items(), ["#B3261E", "#2747D4", "#17694A"]):
    ax.plot(months, F + months * (N * price + U), color=col, label=name)
ax.set_xlabel("months"); ax.set_ylabel("total dollars"); ax.legend(fontsize=8); ax.set_title("Example: 500,000 messages a month")
plt.show()
for name, (F, price, U) in paths.items():
    print(f"{name:18s} after 12 months ${F + 12 * (N * price + U):8,.0f}   after 24 months ${F + 24 * (N * price + U):8,.0f}")

# %% [markdown]
# The table does not contain accuracy: the student is also weaker than the cascade. Put both numbers side by side in the proposal and let the people who own the product decide what a point of accuracy is worth.
#
# ## Recap
#
# - Kappa and a small checked sample tell you how far to trust labels, and untouched tickets are not proof of correctness.
# - A time split predicted the next month; the random split rewarded memory.
# - A learning curve gives a forecast that is good for a doubling or two.
# - Temperature scaling makes a threshold mean what it says, and a cascade must beat random mixing.
# - Distillation moved the student close to its ceiling; a gate with slices guards the swap; break-even decides whether to start.
#
# ## On your own machine
#
# With a real base model the training step is the low-rank adapter from week 30. The rest of this notebook stays the same around it:
#
# ```python
# # one line of the training file: a message and the label the model should learn to write
# {"messages": [{"role": "system", "content": GUIDE},
#               {"role": "user", "content": "Where is parcel 1182?"},
#               {"role": "assistant", "content": "lost parcel"}]}
#
# adapter = finetune(base_model, "train.jsonl", method="lora", rank=8, epochs=3)     # your library or provider
# ok, reasons = gate(evaluate(adapter, "test_after_cutoff_date.jsonl"), current_scores)
# ```
#
# Next: open the practice notebook and write the pieces yourself.
