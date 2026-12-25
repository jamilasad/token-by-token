# %% [markdown]
# # Week 5 · Probability and information
#
# This notebook rebuilds the lesson in code, one small step per cell.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A sampler, and a look at how slowly averages settle
# 2. Conditional probability and Bayes' rule, checked by simulating people
# 3. Softmax, first the version that breaks and then the one that does not
# 4. Entropy, cross-entropy and KL divergence
# 5. Maximum likelihood, found by blind search and compared with counting
# 6. A tiny model that predicts the next letter, scored by its negative log-likelihood
#
# Only NumPy and matplotlib are needed.

# %%
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
np.set_printoptions(precision=3, suppress=True)
BLUE, AMBER, GREEN, ROSE = "#2747D4", "#B7791F", "#17694A", "#B3261E"

# %% [markdown]
# ## 1. A distribution and a sampler
#
# The next word after "the cat sat on the", with the probabilities from the lesson page.

# %%
words = ["mat", "sofa", "floor", "roof"]
p = np.array([0.50, 0.25, 0.15, 0.10])
print("no negative entries:", (p >= 0).all(), "  sum:", p.sum())

# %% [markdown]
# To sample, lay the probabilities end to end on a ruler of length 1, draw a uniform number `u`, and see which stretch it lands in. `np.cumsum` gives the right-hand end of each stretch.

# %%
edges = np.cumsum(p)
print("right-hand edges:", edges)

def sample(p, u):
    """Index of the stretch of the ruler that contains u."""
    return int(np.searchsorted(np.cumsum(p), u, side="right"))

for u in [0.10, 0.62, 0.80, 0.95]:
    print(f"u = {u:.2f}  ->  {words[sample(p, u)]}")

# %%
draws = np.array([sample(p, u) for u in rng.random(20)])
print(" ".join(words[i] for i in draws))

# %% [markdown]
# With 20 draws the shares can be far from the true probabilities. Watch them settle as we draw more. `np.bincount` counts how often each index appears.

# %%
for n in [10, 100, 1000, 100_000]:
    draws = np.searchsorted(edges, rng.random(n), side="right")
    share = np.bincount(draws, minlength=4) / n
    print(f"n = {n:6d}   shares {share}   largest error {np.abs(share - p).max():.4f}")

# %% [markdown]
# ### Expectation
#
# Give each word a number, its length. The expectation is the probability-weighted sum, and no sampling is needed.

# %%
letters = np.array([len(w) for w in words])
expected = (p * letters).sum()
print("letters:", letters, "  expectation:", expected)

# %%
n = 10_000
fig, ax = plt.subplots(figsize=(7, 3.6))
for run in range(4):
    x = letters[np.searchsorted(edges, rng.random(n), side="right")]
    ax.plot(np.arange(1, n + 1), np.cumsum(x) / np.arange(1, n + 1), lw=1.2)
ax.axhline(expected, color=AMBER, ls="--", label=f"expectation {expected:.2f}")
ax.set_xscale("log"); ax.set_xlabel("number of draws"); ax.set_ylabel("average so far")
ax.set_title("Four separate runs, one destination"); ax.legend(); plt.show()

# %% [markdown]
# How fast is the approach? Repeat the experiment 2,000 times at each size and measure the typical error of the average.

# %%
for n in [10, 100, 1000]:
    x = letters[np.searchsorted(edges, rng.random((2000, n)), side="right")]
    err = x.mean(axis=1) - expected
    print(f"n = {n:4d}   typical error {err.std():.4f}   times sqrt(n): {err.std() * np.sqrt(n):.3f}")

# %% [markdown]
# The last column is nearly constant, so the error is proportional to $1/\sqrt{n}$. A hundred times more data buys ten times less error.
#
# ## 2. Conditional probability and Bayes' rule
#
# Counts of 100 (invented) days. Conditioning means: keep the matching column, then divide by its total.

# %%
#                 cloudy  clear
days = np.array([[24,      6],      # rain later
                 [14,     56]])     # dry
print("P(rain)          =", days[0].sum() / days.sum())
print("P(rain | cloudy) =", round(days[0, 0] / days[:, 0].sum(), 3))
print("P(cloudy | rain) =", days[0, 0] / days[0].sum())

# %% [markdown]
# Now the medical test. A formula first, then a simulation of a million people that knows nothing about the formula.

# %%
def posterior(base, sensitivity, false_positive):
    positive = sensitivity * base + false_positive * (1 - base)     # P(B): both ways of testing positive
    return sensitivity * base / positive

n = 1_000_000
ill = rng.random(n) < 0.01
positive = np.where(ill, rng.random(n) < 0.90, rng.random(n) < 0.09)
print("Bayes' rule:", round(posterior(0.01, 0.90, 0.09), 4))
print("simulation :", round(ill[positive].mean(), 4), f"  ({positive.sum()} positive tests)")

# %% [markdown]
# `ill[positive].mean()` is conditioning in code: keep only the positive people, then ask what share of them is ill.
#
# ## 3. Softmax
#
# Write the formula exactly as it stands and try it on small and on large logits.

# %%
def naive_softmax(z):
    return np.exp(z) / np.exp(z).sum()

print("small logits:", naive_softmax(np.array([2.0, 1.0, 0.0])))
with np.errstate(over="ignore", invalid="ignore"):
    print("large logits:", naive_softmax(np.array([1002.0, 1001.0, 1000.0])))

# %% [markdown]
# `nan` means "not a number". $e^{1002}$ is too large to store, so it became infinity, and infinity divided by infinity has no value. Shift invariance rescues us: subtract the maximum, which cannot change the answer.

# %%
def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()

print(softmax([2, 1, 0]))
print(softmax([1002, 1001, 1000]), " the same numbers")

# %% [markdown]
# Temperature divides the logits, and that does change the result.

# %%
z = np.array([2.0, 1.0, 0.0, -1.0])
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
for ax, T in zip(axes, [0.3, 1.0, 2.0, 10.0]):
    ax.bar(words, softmax(z, T), color=GREEN); ax.set_title(f"T = {T}"); ax.set_ylim(0, 1)
axes[0].set_ylabel("probability"); plt.tight_layout(); plt.show()

# %% [markdown]
# From nearly certain on the left to nearly uniform on the right. The order of the bars never changes.
#
# ## 4. Surprise, entropy, cross-entropy, KL
#
# The three-word example from the page, in bits, so that the numbers can be checked by hand.

# %%
p3 = np.array([0.50, 0.25, 0.25])      # the truth
q3 = np.array([0.25, 0.25, 0.50])      # what the model believes

def cross_entropy(p, q):
    """Average surprise, in bits, when outcomes come from p and beliefs are q."""
    keep = p > 0                        # outcomes that never happen contribute nothing
    return -(p[keep] * np.log2(q[keep])).sum()

def entropy(p):
    return cross_entropy(p, p)

def kl(p, q):
    return cross_entropy(p, q) - entropy(p)

print("model's surprises:", -np.log2(q3))
print("H(p)    =", entropy(p3))
print("H(p, q) =", cross_entropy(p3, q3))
print("KL      =", kl(p3, q3))

# %% [markdown]
# Is $q = p$ really the best belief? Try 20,000 random models and keep the best.

# %%
best, best_q = np.inf, None
for _ in range(20_000):
    q = softmax(rng.normal(size=3))
    h = cross_entropy(p3, q)
    if h < best:
        best, best_q = h, q
print("best random q:", best_q, "  cross-entropy:", round(best, 5), "  entropy floor:", entropy(p3))

# %% [markdown]
# None of them got below 1.5 bits, and the winner is nearly `p3` itself.
#
# KL is not symmetric. Swap the arguments and the number changes:

# %%
a, b = np.array([0.9, 0.1]), np.array([0.5, 0.5])
print("KL(a || b) =", round(kl(a, b), 3), "   KL(b || a) =", round(kl(b, a), 3))

# %% [markdown]
# ## 5. Maximum likelihood
#
# A bent coin, 7 heads in 10 flips. First see why we work with logs: multiply many probabilities together and the result underflows to zero.

# %%
many = np.full(2000, 0.5)
print("product of 2000 halves:", np.prod(many), "   sum of their logs:", round(np.log(many).sum(), 2))

# %% [markdown]
# Now search for the best $\theta$ without calculus: try random values, keep whichever gives the lowest average negative log-likelihood (in nats).

# %%
def coin_nll(theta, heads, flips):
    return -(heads * np.log(theta) + (flips - heads) * np.log(1 - theta)) / flips

tries = rng.uniform(0.001, 0.999, size=5000)
losses = coin_nll(tries, 7, 10)
found = tries[losses.argmin()]
print("found by search:", round(found, 4), "   heads / flips:", 7 / 10)

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.scatter(tries, losses, s=3, color=ROSE); ax.axvline(0.7, color=GREEN, ls="--", label="7 / 10")
ax.set_ylim(0, 3); ax.set_xlabel("theta"); ax.set_ylabel("average NLL (nats)"); ax.set_title("Every dot is one guess"); ax.legend(); plt.show()

# %% [markdown]
# The same for a categorical distribution. We draw data from the word distribution, then improve a guess by random nudges to its logits, keeping a nudge only when it lowers the loss. The search never sees the counts as an answer, only the loss.

# %%
data = np.searchsorted(edges, rng.random(500), side="right")
counts = np.bincount(data, minlength=4)

def data_nll(q):
    return -np.log(q[data]).mean()          # look up the probability of each word that really occurred

z = np.zeros(4)
loss = data_nll(softmax(z))
print("start :", softmax(z), " loss", round(loss, 4))
for _ in range(6000):
    trial = z + rng.normal(scale=0.05, size=4)
    trial_loss = data_nll(softmax(trial))
    if trial_loss < loss:
        z, loss = trial, trial_loss
print("search:", softmax(z), " loss", round(loss, 4))
print("counts:", counts / 500, " loss", round(data_nll(counts / 500), 4))
print("truth :", p, " loss", round(data_nll(p), 4))

# %% [markdown]
# Two things to notice. The search lands on the count ratios. And the fitted model scores slightly *better* on this data than the true distribution does, because it also fitted the accidents of these 500 draws. That is a first, small example of overfitting, a subject for week 9.
#
# ## 6. A tiny next-letter model
#
# Put it together. Here is a scrap of text. The model is a table: for each letter, a conditional distribution over the letter that follows, estimated by counting. (Week 12 builds this idea up properly.)

# %%
text = "the cat sat on the mat and the rat sat on the hat " * 4
chars = sorted(set(text))
ix = {c: i for i, c in enumerate(chars)}
V = len(chars)

N = np.zeros((V, V))
for a, b in zip(text, text[1:]):
    N[ix[a], ix[b]] += 1                     # row: this letter, column: the next one
P = (N + 0.1) / (N + 0.1).sum(axis=1, keepdims=True)   # +0.1 so that nothing gets probability exactly 0
print("alphabet:", chars)
for c in "th":
    top = P[ix[c]].argsort()[::-1][:3]
    print(f"after {c!r}:", ", ".join(f"{chars[i]!r} {P[ix[c], i]:.2f}" for i in top))

# %%
def nll_of(string, table):
    """Average negative log-likelihood, in nats, of each letter given the one before."""
    probs = [table[ix[a], ix[b]] for a, b in zip(string, string[1:])]
    return -np.log(probs).mean()

uniform = np.full((V, V), 1 / V)
print("a model that knows nothing:", round(nll_of(text, uniform), 3), "  = ln", V, "=", round(np.log(V), 3))
print("the counting model        :", round(nll_of(text, P), 3))
print("on 'the hat sat'          :", round(nll_of("the hat sat", P), 3))
print("on 'tthhee nnmm'          :", round(nll_of("tthhee nnmm", P), 3))

# %% [markdown]
# Low loss means "this looks like my training text", high loss means "I am surprised". A model that knows nothing scores exactly $\ln V$, a useful number to remember: an untrained language model should start near it.
#
# Sampling one letter at a time from the same table writes new text:

# %%
c, out = "t", "t"
for _ in range(80):
    c = chars[rng.choice(V, p=P[ix[c]])]
    out += c
print(out)

# %% [markdown]
# It has the texture of the text and no sense, because it remembers one letter. Everything in the rest of the course is about giving this same scheme a better memory.
#
# ## Recap
#
# - Sampling is a uniform number and a ruler. Averages converge like $1/\sqrt{n}$.
# - Conditioning keeps the matching cases and renormalizes.
# - Softmax depends only on differences between logits, so subtract the maximum before exponentiating.
# - Cross-entropy = entropy + KL. The best model matches the truth and still pays the entropy.
# - Minimizing average negative log-likelihood lands on the observed frequencies.
#
# Next: open the practice notebook and write each of these pieces yourself.
