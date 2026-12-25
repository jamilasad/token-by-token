# %% [markdown]
# # Week 23 · Practice: training data
#
# Six exercises that rebuild the pipeline piece by piece.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import hashlib, math, random, re
import numpy as np

random.seed(0)
np.random.seed(0)

# %% [markdown]
# ## Exercise 1 · Exact deduplication
#
# Write `exact_dedup(texts)`. It returns the list of **positions** to keep: the first occurrence of each text. Two texts count as equal if they are the same after lowercasing and after collapsing every run of spaces or line breaks into one space. Use a set of hashes, so that memory does not grow with the length of the texts.
#
# <details><summary>Hint</summary>
#
# `" ".join(text.lower().split())` does the normalization. `hashlib.sha256(s.encode()).hexdigest()` gives the fingerprint.
#
# </details>

# %%
def exact_dedup(texts):
    ### BEGIN SOLUTION
    seen, keep = set(), []
    for i, t in enumerate(texts):
        h = hashlib.sha256(" ".join(t.lower().split()).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return keep
    ### END SOLUTION

# %%
docs = ["Rain fell all day.", "rain  fell all\nday.", "Rain fell all night.", "Rain fell all day.", "The sun came out."]
assert exact_dedup(docs) == [0, 2, 4], f"expected positions [0, 2, 4], got {exact_dedup(docs)}"
assert exact_dedup([]) == [], "an empty corpus should give an empty list"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Shingles and Jaccard similarity
#
# Write `shingles(text, n)`, the **set** of all runs of `n` consecutive words (lowercase, split on spaces, each run joined with single spaces). If the text has fewer than `n` words, return a set holding the whole text as one shingle. Then write `jaccard(a, b)`.
#
# <details><summary>Hint</summary>
#
# A text of `m` words has `m - n + 1` starting positions. `max(1, m - n + 1)` handles short texts, because slicing past the end of a list is allowed.
#
# </details>

# %%
def shingles(text, n):
    ### BEGIN SOLUTION
    w = text.lower().split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
    ### END SOLUTION

def jaccard(a, b):
    ### BEGIN SOLUTION
    return len(a & b) / len(a | b)
    ### END SOLUTION

# %%
assert shingles("the cat sat down", 2) == {"the cat", "cat sat", "sat down"}, "check your starting positions"
assert shingles("hello", 3) == {"hello"}, "a text shorter than n should give one shingle"
assert jaccard(shingles("the cat sat down", 2), shingles("the cat sat still", 2)) == 0.5, "two shared shingles out of four in the union"
a, b = "one two three four five six", "one two three FOUR five seven"
assert jaccard(shingles(a, 1), shingles(b, 1)) > jaccard(shingles(a, 3), shingles(b, 3)), "longer shingles should be stricter"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · MinHash
#
# You are given `x`, an integer array with one number per shingle, and arrays `a` and `b` of length `K`. Hash function number $j$ is $h_j(x) = (a_j x + b_j) \bmod p$. Return the signature: for each $j$, the smallest hash over all shingles. Shape `(K,)`.
#
# Then write `estimate(sig1, sig2)`, the share of positions where two signatures agree.
#
# <details><summary>Hint</summary>
#
# Broadcasting: `a[:, None] * x[None, :]` has shape `(K, number of shingles)`. Take the minimum over the second axis.
#
# </details>

# %%
P = (1 << 31) - 1
K = 256
r = np.random.default_rng(0)
a_coef = r.integers(1, P, size=K, dtype=np.int64)
b_coef = r.integers(0, P, size=K, dtype=np.int64)

def to_ints(sh):
    return np.array([int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") % P for s in sorted(sh)], dtype=np.int64)

def minhash(x, a, b, p):
    ### BEGIN SOLUTION
    return ((a[:, None] * x[None, :] + b[:, None]) % p).min(axis=1)
    ### END SOLUTION

def estimate(sig1, sig2):
    ### BEGIN SOLUTION
    return float((sig1 == sig2).mean())
    ### END SOLUTION

# %%
s = minhash(np.array([1, 2, 3]), np.array([1, 5]), np.array([0, 1]), 7)
assert s.tolist() == [1, 2], f"by hand: h1 = x mod 7 has minimum 1, h2 = 5x+1 mod 7 gives 6, 4, 2; got {s.tolist()}"
for shared, only in [(90, 5), (50, 25), (10, 45)]:
    A = {f"c{i}" for i in range(shared)} | {f"a{i}" for i in range(only)}
    B = {f"c{i}" for i in range(shared)} | {f"b{i}" for i in range(only)}
    J, e = jaccard(A, B), estimate(minhash(to_ints(A), a_coef, b_coef, P), minhash(to_ints(B), a_coef, b_coef, P))
    print(f"true {J:.3f}   estimate {e:.3f}")
    assert abs(J - e) < 4 * math.sqrt(J * (1 - J) / K), "the estimate is too far from the true similarity"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · A quality filter you can defend
#
# Write `problem(text)`. Return the string `"short"` if there are fewer than 5 words, otherwise `"symbols"` if less than 80% of the characters are letters or spaces, otherwise `"repetitive"` if fewer than half of the words are distinct (ignore case), otherwise `None`. Check in that order.

# %%
def problem(text):
    ### BEGIN SOLUTION
    w = text.lower().split()
    if len(w) < 5:
        return "short"
    if sum(c.isalpha() or c.isspace() for c in text) / len(text) < 0.8:
        return "symbols"
    if len(set(w)) / len(w) < 0.5:
        return "repetitive"
    return None
    ### END SOLUTION

# %%
assert problem("Sign in") == "short"
assert problem("12 % 88 ## 4 = 9 {} 7 << 1") == "symbols"
assert problem("win now win now win now win now") == "repetitive"
assert problem("The ferry leaves the island at noon and returns before dark.") is None
code = "total = sum(x[i] * w[i] for i in range(10)) + b"
print("your filter on a line of code:", problem(code))
assert problem(code) == "symbols", "a line of code should trip the symbols rule: that is the known mistake of this filter"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Windows with a stride
#
# Write `make_windows(data, T, stride)`. It returns two arrays `x` and `y` of shape `(number of windows, T)`, where `y` is `x` shifted by one token. Use every start `0, stride, 2*stride, ...` for which the window's last **target** still exists.
#
# Then write `count_windows(N, T, stride)`, the number of windows for a stream of `N` tokens, as a formula and without building them.
#
# <details><summary>Hint</summary>
#
# A window starting at `i` needs token `i + T`, so the last allowed start is `N - T - 1`. Starts are `range(0, N - T, stride)`.
#
# </details>

# %%
def make_windows(data, T, stride):
    ### BEGIN SOLUTION
    starts = range(0, len(data) - T, stride)
    x = np.stack([data[i:i + T] for i in starts])
    y = np.stack([data[i + 1:i + T + 1] for i in starts])
    return x, y
    ### END SOLUTION

def count_windows(N, T, stride):
    ### BEGIN SOLUTION
    return (N - T - 1) // stride + 1
    ### END SOLUTION

# %%
data = np.arange(100, 111, dtype=np.uint16)                  # 11 tokens
x, y = make_windows(data, 4, 4)
assert x.tolist() == [[100, 101, 102, 103], [104, 105, 106, 107]], f"unexpected x {x.tolist()}"
assert (y == x + 1).all(), "y should be the next token at every position"
for N in [11, 50, 101, 1001]:
    for T in [4, 10]:
        for stride in [1, 3, T, T + 2]:
            got = len(make_windows(np.arange(N), T, stride)[0])
            assert count_windows(N, T, stride) == got, f"count is wrong for N={N}, T={T}, stride={stride}: formula {count_windows(N, T, stride)}, actual {got}"
print("✓ Exercise 5   1,001 tokens, T=100: stride 100 gives", count_windows(1001, 100, 100), "windows, stride 50 gives", count_windows(1001, 100, 50))

# %% [markdown]
# ## Exercise 6 · Simulate the queue
#
# Simulate one GPU and one loader with a prefetch queue, in steps of one tick.
#
# - The loader finishes a batch every `load_ticks` ticks of work. It pauses (does no work) while the queue holds `cap` batches, and during ticks `stall[0] <= t < stall[1]`.
# - The GPU needs `gpu_ticks` ticks per batch. If it is idle and the queue is not empty, it takes a batch and starts at once.
#
# In every tick, do these in order: the loader works for one tick (maybe adding a batch); the GPU takes a batch if it is idle; the GPU works for one tick if it has a batch. Return the share of ticks in which the GPU worked.

# %%
def utilization(load_ticks, gpu_ticks, cap, ticks, stall=(0, 0)):
    ### BEGIN SOLUTION
    queue, progress, remaining, worked = 0, 0, 0, 0
    for t in range(ticks):
        if queue < cap and not (stall[0] <= t < stall[1]):
            progress += 1
            if progress == load_ticks:
                progress, queue = 0, queue + 1
        if remaining == 0 and queue > 0:
            queue, remaining = queue - 1, gpu_ticks
        if remaining > 0:
            remaining, worked = remaining - 1, worked + 1
    return worked / ticks
    ### END SOLUTION

# %%
slow = utilization(load_ticks=10, gpu_ticks=6, cap=4, ticks=20000)
assert abs(slow - 0.6) < 0.01, f"a loader at 60% of the needed rate should give about 0.6, got {slow}"
assert abs(utilization(10, 6, 50, 20000) - slow) < 0.01, "a longer queue must not help a loader that is slow on average"
assert utilization(5, 6, 4, 20000) > 0.99, "a loader that is fast enough should keep the GPU busy"
short_q = utilization(5, 6, 1, 1000, stall=(500, 530))
long_q = utilization(5, 6, 8, 1000, stall=(500, 530))
print(f"slow loader: {slow:.2f}    30-tick stall with a queue of 1: {short_q:.3f}, with a queue of 8: {long_q:.3f}")
assert long_q > short_q, "a longer queue should hide more of a short stall"
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A colleague raises the near-duplicate threshold from 0.7 to 0.95 "to clean the data harder". What happens to the corpus?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The corpus gets larger and dirtier. The threshold is the similarity needed to call a document a copy, so at 0.95 only almost identical pages are removed, and pages with a changed date or name stay. To remove more, the threshold has to go down, at the price of losing distinct documents that share wording.
# <!-- END SOLUTION -->
#
# **B.** You train a quality classifier with encyclopedia articles as the good examples and random web pages as the bad ones. Name two kinds of worthwhile text it will probably reject, and one way to find out.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Anything unlike an encyclopedia is at risk: dialogue and forum answers, recipes and instructions, poetry, code, text in dialect or by second-language writers. To find out, read a random sample of rejected documents, and compare the rejection rate across sources, topics and dialects. A single overall rejection rate hides the problem.
# <!-- END SOLUTION -->
#
# **C.** Validation loss dropped by a tenth after you added a new data source. Give an explanation in which the model did not improve, and the check that would expose it.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The new source may contain copies of the validation documents, so the model has seen the answers. Search the new source for near copies of every validation document (shingles and MinHash), remove the matches, and compare the loss again. A second check is to evaluate on fresh text written after the data was collected.
# <!-- END SOLUTION -->
