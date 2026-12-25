# %% [markdown]
# # Week 27 · Practice: evaluation
#
# Seven exercises that give you a small evaluation toolbox you can reuse on real projects.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import math, random, string
from collections import Counter
import numpy as np

# %% [markdown]
# ## Exercise 1 · Perplexity and bits
#
# `probs` is a list with the probability a model gave to each token that really came next. Write `perplexity(probs)` and `bits_per_char(probs, n_chars)`: the total surprise in bits divided by the number of characters in the text.
#
# <details><summary>Hint</summary>
#
# The surprise of one token in bits is $-\log_2 p$. Perplexity is 2 to the power of the average surprise in bits.
#
# </details>

# %%
def perplexity(probs):
    ### BEGIN SOLUTION
    return 2 ** (-sum(math.log2(p) for p in probs) / len(probs))
    ### END SOLUTION

def bits_per_char(probs, n_chars):
    ### BEGIN SOLUTION
    return -sum(math.log2(p) for p in probs) / n_chars
    ### END SOLUTION

# %%
assert abs(perplexity([0.25] * 7) - 4) < 1e-9, "always giving 1/4 to the right token means perplexity 4"
assert abs(perplexity([0.5, 0.125]) - 4) < 1e-9, "surprises of 1 and 3 bits average to 2 bits, so perplexity 4"
assert abs(bits_per_char([0.5, 0.125], 8) - 0.5) < 1e-9, "4 bits over 8 characters"
coarse, fine = [1 / 16] * 10, [1 / 4] * 20                   # the same 40-character text, cut by two tokenizers
assert perplexity(coarse) > perplexity(fine) and abs(bits_per_char(coarse, 40) - bits_per_char(fine, 40)) < 1e-9
print("✓ Exercise 1   perplexities 16 and 4, but both models need", bits_per_char(coarse, 40), "bits per character")

# %% [markdown]
# ## Exercise 2 · Exact match, fairly
#
# Write `normalize(s)`: lowercase, remove punctuation, drop the words "a", "an" and "the", and join the remaining words with single spaces. Then `exact_match(pred, refs)`, where `refs` is a **list** of acceptable answers. Return 1.0 or 0.0.

# %%
def normalize(s):
    ### BEGIN SOLUTION
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in {"a", "an", "the"})
    ### END SOLUTION

def exact_match(pred, refs):
    ### BEGIN SOLUTION
    return float(any(normalize(pred) == normalize(r) for r in refs))
    ### END SOLUTION

# %%
assert normalize("  The Red-Brick  Mill. ") == "redbrick mill", f"got {normalize('  The Red-Brick  Mill. ')!r}"
assert exact_match("the Stone Bridge!", ["stone bridge"]) == 1.0
assert exact_match("USA", ["United States", "U.S.A."]) == 1.0, "any reference may match"
assert exact_match("stone", ["stone bridge"]) == 0.0
assert normalize("another theme") == "another theme", "remove whole words only, not letters inside words"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Token F1
#
# Write `f1(pred, ref)` on normalized words. Repeated words count as often as they appear in **both**. If the two share nothing, return 0.0 (or 1.0 if both are empty after normalization).
#
# <details><summary>Hint</summary>
#
# `Counter(p) & Counter(r)` keeps the smaller count of each word. Summing its values gives the number of shared words.
#
# </details>

# %%
def f1(pred, ref):
    ### BEGIN SOLUTION
    p, r = normalize(pred).split(), normalize(ref).split()
    shared = sum((Counter(p) & Counter(r)).values())
    if shared == 0:
        return float(p == r)
    precision, recall = shared / len(p), shared / len(r)
    return 2 * precision * recall / (precision + recall)
    ### END SOLUTION

# %%
assert f1("red brick", "the red brick") == 1.0
assert abs(f1("brick", "red brick") - 2 / 3) < 1e-9, "precision 1, recall 1/2"
assert abs(f1("It is made of red brick", "red brick") - 0.5) < 1e-9, "precision 2/6, recall 1"
assert abs(f1("red red red", "red brick") - 0.4) < 1e-9, "repeating a word must not earn extra credit: precision 1/3, recall 1/2"
assert f1("oak", "granite") == 0.0 and f1("the", "a") == 1.0
print("✓ Exercise 3   F1 cannot see negation:", round(f1("it was not built in 1884", "it was built in 1884"), 2))

# %% [markdown]
# ## Exercise 4 · How many questions do I need?
#
# Write `interval(correct, n)`: the approximate 95% confidence interval of an accuracy, as `(low, high)`, using $p \pm 1.96\sqrt{p(1-p)/n}$. Then write `questions_needed(p, half_width)`: the smallest whole number of questions for which $1.96\sqrt{p(1-p)/n}$ is at most `half_width`.
#
# <details><summary>Hint</summary>
#
# Solve $1.96\sqrt{p(1-p)/n} = w$ for $n$: $n = 1.96^2\, p(1-p)/w^2$. Round up.
#
# </details>

# %%
def interval(correct, n):
    ### BEGIN SOLUTION
    p = correct / n
    w = 1.96 * math.sqrt(p * (1 - p) / n)
    return p - w, p + w
    ### END SOLUTION

def questions_needed(p, half_width):
    ### BEGIN SOLUTION
    return math.ceil(1.96 ** 2 * p * (1 - p) / half_width ** 2)
    ### END SOLUTION

# %%
lo, hi = interval(400, 500)
assert abs(lo - 0.7649) < 1e-3 and abs(hi - 0.8351) < 1e-3, f"got {lo:.4f}, {hi:.4f}"
n = questions_needed(0.8, 0.01)
assert 1.96 * math.sqrt(0.16 / n) <= 0.01 < 1.96 * math.sqrt(0.16 / (n - 1)), f"{n} is not the smallest number that works"
assert 3.9 < questions_needed(0.8, 0.01) / questions_needed(0.8, 0.02) < 4.1, "half the width needs four times the questions"
print(f"✓ Exercise 4   plus or minus 1 point at 80% accuracy takes {n:,} questions")

# %% [markdown]
# ## Exercise 5 · The paired bootstrap
#
# `a[i]` and `b[i]` are the scores of two systems on the **same** question `i`. Write `paired_bootstrap(a, b, reps, rng)`. In each repetition draw `n` question numbers with replacement, and compute the mean of `a - b` over them. Return the 2.5th and the 97.5th percentile of these means.

# %%
def paired_bootstrap(a, b, reps, rng):
    ### BEGIN SOLUTION
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    means = diff[rng.integers(0, n, size=(reps, n))].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)
    ### END SOLUTION

# %%
def two_systems(n, only_a, only_b, both):
    a = np.array([1] * only_a + [0] * only_b + [1] * both + [0] * (n - only_a - only_b - both))
    b = np.array([0] * only_a + [1] * only_b + [1] * both + [0] * (n - only_a - only_b - both))
    return a, b
close = two_systems(500, 12, 2, 398); far = two_systems(500, 60, 50, 350)
assert close[0].mean() == far[0].mean() == 0.82 and close[1].mean() == far[1].mean() == 0.80
lo1, hi1 = paired_bootstrap(*close, 4000, np.random.default_rng(0)); lo2, hi2 = paired_bootstrap(*far, 4000, np.random.default_rng(0))
print(f"82% against 80% on 500 questions: disagree on 14 -> [{lo1:+.3f}, {hi1:+.3f}]   disagree on 110 -> [{lo2:+.3f}, {hi2:+.3f}]")
assert lo1 > 0, "with 12 against 2 the difference should be clearly above zero"
assert lo2 < 0 < hi2, "with 60 against 50 the interval should contain zero"
assert abs((hi2 - lo2) / 2 - 1.96 * math.sqrt(110 / 500 - 0.02 ** 2) / math.sqrt(500)) < 0.004, "the width does not match theory: do you resample questions, and use the same ones for a and b?"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Cohen's kappa
#
# Write `kappa(x, y)` for two lists of labels (any kind of label): observed agreement $p_o$, chance agreement $p_e = \sum_c \text{share}_x(c)\,\text{share}_y(c)$, and $\kappa = (p_o - p_e)/(1 - p_e)$.

# %%
def kappa(x, y):
    ### BEGIN SOLUTION
    n = len(x)
    p_o = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    p_e = sum(cx[c] * cy[c] for c in cx) / n ** 2
    return (p_o - p_e) / (1 - p_e)
    ### END SOLUTION

# %%
assert abs(kappa(["good", "bad", "good", "bad"], ["good", "bad", "good", "bad"]) - 1) < 1e-9, "full agreement is 1"
people = ["pass"] * 90 + ["fail"] * 10
judge = ["pass"] * 82 + ["fail"] * 8 + ["pass"] * 8 + ["fail"] * 2
k = kappa(people, judge)
assert abs(k - (0.84 - 0.82) / 0.18) < 1e-9, f"agreement 0.84, chance 0.82, so kappa = 0.111; got {k:.3f}"
assert abs(kappa(people, ["pass"] * 100)) < 1e-9, "a judge that always says pass should score 0"
print(f"✓ Exercise 6   84% agreement, and kappa is only {k:.2f}")

# %% [markdown]
# ## Exercise 7 · A judge that cannot be fooled by order
#
# `judge(first, second)` returns `"first"` or `"second"`. It has a position bias. Write `fair_compare(judge, a, b)`: ask in both orders and return `"a"` if `a` wins both times, `"b"` if `b` wins both times, and `"tie"` if the two verdicts contradict each other.
#
# Then write `win_rate(verdicts)`: the share of wins for `a`, counting a tie as half a win.

# %%
def fair_compare(judge, a, b):
    ### BEGIN SOLUTION
    one, two = judge(a, b) == "first", judge(b, a) == "second"
    if one and two:
        return "a"
    if not one and not two:
        return "b"
    return "tie"
    ### END SOLUTION

def win_rate(verdicts):
    ### BEGIN SOLUTION
    return sum({"a": 1.0, "tie": 0.5, "b": 0.0}[v] for v in verdicts) / len(verdicts)
    ### END SOLUTION

# %%
lazy = lambda first, second: "first"                         # looks at nothing, always picks the first
assert fair_compare(lazy, 1, 2) == "tie", "a judge that always picks the first has no opinion"
biased = lambda first, second: "first" if first + 1.0 >= second else "second"     # compares numbers, adds 1 to the first
assert fair_compare(biased, 5, 2) == "a" and fair_compare(biased, 2, 5) == "b", "large differences should survive the bias"
assert fair_compare(biased, 2.5, 2) == "tie"
r = random.Random(0)
pairs = [(r.gauss(0.3, 1), r.gauss(0, 1)) for _ in range(4000)]
naive = sum(biased(a, b) == "first" for a, b in pairs) / len(pairs)
fair = win_rate([fair_compare(biased, a, b) for a, b in pairs]); truth = sum(a > b for a, b in pairs) / len(pairs)
print(f"a is really better in {truth:.2f} of the pairs   always shown first: {naive:.2f}   both orders: {fair:.2f}")
assert abs(fair - truth) < 0.04 < naive - truth, "asking in both orders should land near the truth"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A team tunes its prompt for three weeks and measures every attempt, 200 of them, on the same 100 questions. The best attempt scores 91%. What do you expect on new questions, and why?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Less than 91%. With 100 questions each score wobbles by several points, and picking the best of 200 attempts selects lucky wobbles as well as real improvements. The 100 questions have become training data for the prompt. Tune on one set and report on another that is used once.
# <!-- END SOLUTION -->
#
# **B.** Your judge model prefers the answers of model X over model Y in 70% of the comparisons. X writes answers that are twice as long. How do you find out whether X is really better?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Randomize the order first, so that position plays no part. Then control the length: compare only pairs of similar length, or ask X for shorter answers and repeat, and see whether the preference survives. Finally let people judge a sample without knowing which model wrote what, and compute kappa between them and the judge.
# <!-- END SOLUTION -->
#
# **C.** Support tickets answered by your assistant are scored by "share of tickets closed without a human". Management makes this number the team's goal. Describe one way the number could rise while the service gets worse.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The assistant can learn, or be configured, to make it hard to reach a person, or to close tickets early. The number rises and customers leave. This is Goodhart's law: a measure stops being a good measure once it is the target. Pair it with measures that would move the other way, such as reopened tickets and customer ratings, and read a sample of conversations.
# <!-- END SOLUTION -->
