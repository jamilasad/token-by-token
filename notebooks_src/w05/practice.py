# %% [markdown]
# # Week 5 · Practice: probability and information
#
# Eight exercises. In each one you write a small piece of the week yourself.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import numpy as np

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Exercise 1 · Expectation
#
# Write `expectation(p, x)`: the expectation (also called the expected value) of a random variable that takes the value `x[i]` with probability `p[i]`. Before computing, check that `p` is a valid distribution: raise a `ValueError` if any entry is negative or if the entries do not sum to 1 (use `np.isclose`). To raise the error, write `raise ValueError("some message")`.

# %%
def expectation(p, x):
    ### BEGIN SOLUTION
    p, x = np.asarray(p, dtype=float), np.asarray(x, dtype=float)
    if (p < 0).any() or not np.isclose(p.sum(), 1.0):
        raise ValueError("p is not a probability distribution")
    return float((p * x).sum())
    ### END SOLUTION

# %%
assert np.isclose(expectation([1/6] * 6, [1, 2, 3, 4, 5, 6]), 3.5), "a fair die averages 3.5"
assert np.isclose(expectation([0.5, 0.25, 0.15, 0.10], [3, 4, 5, 4]), 3.65), "the letters example should give 3.65"
for bad in ([0.5, 0.6], [1.2, -0.2]):
    try:
        expectation(bad, [0, 1])
    except ValueError:
        pass
    else:
        raise AssertionError(f"{bad} is not a distribution: raise a ValueError")
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · A sampler
#
# Write `draw(p, u)` that returns the index chosen by the random number `u` (between 0 and 1), using the ruler picture: index 0 owns the stretch from 0 up to `p[0]`, index 1 the next `p[1]`, and so on. Use a plain loop.
#
# <details><summary>Hint</summary>
#
# Keep a running total. Add `p[i]` to it, and return `i` as soon as `u` is less than the total. After the loop, return the last index, in case rounding left the total slightly below 1.
#
# </details>

# %%
def draw(p, u):
    ### BEGIN SOLUTION
    total = 0.0
    for i, prob in enumerate(p):
        total += prob
        if u < total:
            return i
    return len(p) - 1
    ### END SOLUTION

# %%
p = [0.5, 0.25, 0.15, 0.10]
assert [draw(p, u) for u in (0.0, 0.49, 0.62, 0.80, 0.95)] == [0, 0, 1, 2, 3], "check the edges of the stretches"
assert draw([0.0, 1.0], 0.0) == 1, "an outcome with probability 0 must never be drawn"
rng = np.random.default_rng(0)
share = np.bincount([draw(p, u) for u in rng.random(20_000)], minlength=4) / 20_000
assert np.abs(share - p).max() < 0.02, f"shares {share} are too far from {p}"
print("✓ Exercise 2   shares:", share)

# %% [markdown]
# ## Exercise 3 · Bayes' rule for a spam filter
#
# A share `prior` of messages is spam. The word "prize" appears in a share `p_word_spam` of spam and `p_word_ham` of normal messages. Write `spam_given_word(prior, p_word_spam, p_word_ham)`: the probability that a message containing the word is spam.
#
# Then think: a second, independent clue arrives. How can you reuse the same function? The check cell does it.
#
# <details><summary>Hint</summary>
#
# The bottom of the fraction is the probability of seeing the word at all, and there are two ways for that to happen: in spam, and in a normal message.
#
# </details>

# %%
def spam_given_word(prior, p_word_spam, p_word_ham):
    ### BEGIN SOLUTION
    spam = p_word_spam * prior
    ham = p_word_ham * (1 - prior)
    return spam / (spam + ham)
    ### END SOLUTION

# %%
assert np.isclose(spam_given_word(0.01, 0.90, 0.09), 9 / 98.1), "same numbers as the medical test on the page"
assert np.isclose(spam_given_word(0.3, 0.2, 0.2), 0.3), "a word that is equally common in both should change nothing"
one = spam_given_word(0.2, 0.30, 0.01)
two = spam_given_word(one, 0.40, 0.05)          # yesterday's posterior is today's prior
assert two > one > 0.2, "each clue should raise the probability here"
print(f"✓ Exercise 3   no clue 0.20, one clue {one:.3f}, two clues {two:.3f}")

# %% [markdown]
# ## Exercise 4 · Stable softmax and log-softmax, with temperature
#
# Write two functions for a one-dimensional array `z`:
#
# - `softmax(z, T=1.0)`, which must not overflow for large logits (overflow means that a number gets too large for the computer to store, and becomes `inf`);
# - `log_softmax(z, T=1.0)`, the natural log of the softmax, which must stay finite even when a probability is too small to store.
#
# Taking `np.log(softmax(z))` fails the second requirement. Do the algebra first: $\ln \frac{e^{z_i}}{\sum_j e^{z_j}} = z_i - \ln \sum_j e^{z_j}$.
#
# <details><summary>Hint</summary>
#
# In both functions divide by `T`, then subtract the maximum. For `log_softmax`, return `z - np.log(np.exp(z).sum())` with the shifted `z`.
#
# </details>

# %%
def softmax(z, T=1.0):
    ### BEGIN SOLUTION
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()
    ### END SOLUTION

def log_softmax(z, T=1.0):
    ### BEGIN SOLUTION
    z = np.asarray(z, dtype=float) / T
    z = z - z.max()
    return z - np.log(np.exp(z).sum())
    ### END SOLUTION

# %%
z = np.array([2.0, 1.0, 0.0])
assert np.isclose(softmax(z).sum(), 1.0), "probabilities must sum to 1"
assert np.isclose(softmax(z)[0] / softmax(z)[1], np.e), "a lead of 1 should mean e times as likely"
assert np.allclose(softmax(z + 1000), softmax(z)), "adding a constant must not change the result, or overflow"
assert softmax(z, 0.5)[0] > softmax(z)[0] > softmax(z, 3.0)[0], "a low temperature should sharpen"
assert np.allclose(log_softmax(z), np.log(softmax(z))), "log_softmax should be the log of softmax"
assert np.allclose(log_softmax(np.array([0.0, -5000.0])), [0.0, -5000.0]), "log_softmax lost a tiny probability"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Entropy, cross-entropy, KL
#
# Write the three functions in **bits**. Outcomes with `p == 0` must contribute 0, so `entropy([1, 0])` is 0 and not `nan`. If the model gives probability 0 to something that does happen, `cross_entropy` should return `np.inf`.

# %%
def cross_entropy(p, q):
    ### BEGIN SOLUTION
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    happens = p > 0
    if (q[happens] == 0).any():
        return np.inf
    return float(-(p[happens] * np.log2(q[happens])).sum())
    ### END SOLUTION

def entropy(p):
    ### BEGIN SOLUTION
    return cross_entropy(p, p)
    ### END SOLUTION

def kl(p, q):
    ### BEGIN SOLUTION
    return cross_entropy(p, q) - entropy(p)
    ### END SOLUTION

# %%
assert np.isclose(entropy([0.5, 0.25, 0.25]), 1.5), "the worked example has 1.5 bits"
assert np.isclose(entropy([0.25] * 4), 2.0), "four equal options are 2 bits"
assert entropy([1.0, 0.0]) == 0, "certainty has no entropy"
assert np.isclose(cross_entropy([0.5, 0.25, 0.25], [0.25, 0.25, 0.5]), 1.75), "the worked example has 1.75 bits"
assert cross_entropy([0.5, 0.5], [1.0, 0.0]) == np.inf, "ruling out something that happens costs infinite surprise"
rng = np.random.default_rng(1)
for _ in range(200):
    a, b = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
    assert kl(a, b) >= 0, "KL is never negative"
assert np.isclose(kl(a, a), 0), "KL of a distribution with itself is 0"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Maximum likelihood without calculus
#
# You are given the outcomes of a categorical variable as integers. Write two functions:
#
# - `mean_nll(q, data)`: the average negative log-likelihood, in nats, of the data under probabilities `q`;
# - `fit(data, k, steps, rng)`: start from `k` zero logits and repeat `steps` times: propose `z + rng.normal(scale=0.05, size=k)`, and keep the proposal if its loss is lower. Return the final probabilities.
#
# The check compares your answer with the count ratios: the shares of the counts, each count divided by the total.

# %%
def mean_nll(q, data):
    ### BEGIN SOLUTION
    return float(-np.log(np.asarray(q)[data]).mean())
    ### END SOLUTION

def fit(data, k, steps, rng):
    ### BEGIN SOLUTION
    z = np.zeros(k)
    best = mean_nll(softmax(z), data)
    for _ in range(steps):
        trial = z + rng.normal(scale=0.05, size=k)
        loss = mean_nll(softmax(trial), data)
        if loss < best:
            z, best = trial, loss
    return softmax(z)
    ### END SOLUTION

# %%
data = np.array([0] * 60 + [1] * 25 + [2] * 15)
assert np.isclose(mean_nll([0.5, 0.25, 0.25], np.array([0, 1])), (np.log(2) + np.log(4)) / 2), "average the surprises of the outcomes that occurred"
q = fit(data, 3, 4000, np.random.default_rng(0))
print("fitted:", q, "  counts:", np.bincount(data) / 100)
assert np.allclose(q, [0.60, 0.25, 0.15], atol=0.01), "the search should land on the count ratios"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Which language is it?
#
# A small open task that combines everything. Two tiny "languages" are given as training strings. Build a next-letter table for each, then decide which language produced a new string: the one whose model is **less surprised**.
#
# 1. `next_letter_table(text)` returns a `V × V` array of conditional probabilities. Add 0.1 to every count before normalizing the rows.
# 2. `guess(string)` returns `"A"` or `"B"`.
#
# Use the given `alphabet` and `ix`.

# %%
alphabet = "abcdefghijklmnopqrstuvwxyz "
ix = {c: i for i, c in enumerate(alphabet)}
V = len(alphabet)
text_A = "la luna mira la rosa y la rosa mira la mesa una ola moja la arena " * 3
text_B = "the moon looks at the rose and the rose looks at the desk with the lamp " * 3

def next_letter_table(text):
    ### BEGIN SOLUTION
    counts = np.full((V, V), 0.1)
    for a, b in zip(text, text[1:]):
        counts[ix[a], ix[b]] += 1
    return counts / counts.sum(axis=1, keepdims=True)
    ### END SOLUTION

def guess(string):
    ### BEGIN SOLUTION
    def surprise(table):
        return -np.mean([np.log(table[ix[a], ix[b]]) for a, b in zip(string, string[1:])])
    return "A" if surprise(next_letter_table(text_A)) < surprise(next_letter_table(text_B)) else "B"
    ### END SOLUTION

# %%
T = next_letter_table(text_A)
assert T.shape == (V, V) and np.allclose(T.sum(axis=1), 1), "each row should be a distribution over the next letter"
assert alphabet[T[ix["l"]].argmax()] == "a", "in language A, 'l' is almost always followed by 'a'"
for s, answer in [("una rosa la mira", "A"), ("the lamp and the moon", "B"), ("la mesa", "A"), ("look at the desk", "B")]:
    assert guess(s) == answer, f"{s!r} should be language {answer}"
print("✓ Exercise 7")

# %% [markdown]
# ## Exercise 8 · How far can a score be off?
#
# A model answers each question right with the chance `p`. Its score is the average of `n` yes-or-no results. Write
#
# - `yes_no_spread(p, n)`: the typical error of this score, $\sqrt{p(1-p)/n}$,
# - `share_inside(p, n, k)`: draw 10,000 scores with the given `rng`, and return the share of them that lie within `k` typical errors of `p`.
#
# <details><summary>Hint</summary>
#
# `rng.random((10_000, n)) < p` gives 10,000 rows of right and wrong results. The mean of each row is one score. Then compare the distance `abs(scores - p)` with `k * yes_no_spread(p, n)`.
#
# </details>

# %%
def yes_no_spread(p, n):
    ### BEGIN SOLUTION
    return np.sqrt(p * (1 - p) / n)
    ### END SOLUTION

def share_inside(p, n, k):
    rng = np.random.default_rng(0)
    ### BEGIN SOLUTION
    scores = (rng.random((10_000, n)) < p).mean(axis=1)
    return (abs(scores - p) <= k * yes_no_spread(p, n)).mean()
    ### END SOLUTION

# %%
assert np.isclose(yes_no_spread(0.5, 100), 0.05), "with p = 0.5 and 100 questions the typical error is 0.05"
assert np.isclose(yes_no_spread(0.8, 1600), 0.01), "with p = 0.8 and 1,600 questions the typical error is 0.01"
inside = share_inside(0.8, 500, 1.96)
print("within 1.96 typical errors:", inside)
assert 0.93 < inside < 0.97, f"about 95 of 100 scores should lie inside, got {inside}"
assert 0.62 < share_inside(0.8, 500, 1) < 0.72, "about 68 of 100 scores should lie within one typical error"
print("✓ Exercise 8")

# %% [markdown]
# **Notice:** on 500 questions, a score of 0.80 can easily be 0.035 too high or too low. Week 27 uses this when it compares two models.
#
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** An untrained language model with a vocabulary of 50,000 tokens gives roughly equal probability to every token. What loss, in nats per token, should you see at the first step? What would you suspect if you saw 25?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** About $\ln 50000 \approx 10.8$. A loss of 25 is much worse than knowing nothing, so the model must be confidently wrong: its initial logits are probably far too large, which makes softmax put nearly all the probability on arbitrary tokens. Checking the first loss against $\ln V$ is a cheap test for a bad initialization.
# <!-- END SOLUTION -->
#
# **B.** You raise the temperature from 1 to 2 when sampling. Does the entropy of the distribution go up or down? What happens in the limit of a very large temperature?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Up (unless the logits were already all equal). Dividing by a larger number shrinks the gaps between logits, so the probabilities move closer together. In the limit all logits become equal, the distribution is uniform, and the entropy reaches its maximum, the log of the number of outcomes.
# <!-- END SOLUTION -->
#
# **C.** In exercise 7 we added 0.1 to every count. What would go wrong if we did not?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Any pair of letters absent from the training string would get probability 0. One such pair in a test string gives a surprise of infinity, so the whole string scores infinity, however well the rest of it fits. Both models could end up infinite and impossible to compare. Adding a little to every count says "I have not seen this, but I do not rule it out". Letters that never appear at all would also produce rows of 0 divided by 0.
# <!-- END SOLUTION -->
