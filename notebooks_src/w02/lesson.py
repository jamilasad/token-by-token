# %% [markdown]
# # Week 2 · NumPy and thinking in arrays
#
# This notebook rebuilds the lesson in code, one small step per cell.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print, and above all **what shape** it will have. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A table of word counts, and three ways to pick things out of it
# 2. Summaries along an axis
# 3. A race between a Python loop and an array operation
# 4. Broadcasting, including a bug that gives no error
# 5. Week 1's word counter, redone with arrays
# 6. Random numbers that repeat, and an experiment about luck

# %%
import time
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)   # shorter decimals when printing

# %% [markdown]
# ## 1. An array and its shape
#
# Three texts, four words, and how often each word occurs in each text. Rows are texts, columns are words.

# %%
texts = ["letter", "report", "story"]
words = ["the", "river", "bank", "loan"]

counts = np.array([[ 6, 3, 1, 0],
                   [ 4, 0, 3, 3],
                   [10, 4, 2, 0]])
print(counts)
print("shape:", counts.shape)
print("number of axes:", counts.ndim, "  number of items:", counts.size)
print("dtype:", counts.dtype)

# %% [markdown]
# There are several quick ways to make an array without typing every number. `reshape` keeps the numbers and changes the shape. The total number of items must stay the same.

# %%
print(np.zeros((2, 3)))
print(np.arange(12))
print(np.arange(12).reshape(3, 4))

# %% [markdown]
# ### The dtype matters
#
# An array holds one type. Watch what happens when a decimal is put into an array of whole numbers.

# %%
a = np.array([1, 2, 3])
a[0] = 6.9
print("int array:  ", a, a.dtype)

b = np.array([1.0, 2.0, 3.0])
b[0] = 6.9
print("float array:", b, b.dtype)

# %% [markdown]
# The `.9` disappeared without a warning. If you will store decimals, start with decimals.
#
# The dtype also sets the memory. `float32` uses half as much as `float64` and keeps fewer digits. Models are usually stored in 4 bytes per number or fewer.

# %%
million = np.ones(1_000_000)               # float64 unless you say otherwise
print("float64:", million.nbytes, "bytes")
print("float32:", million.astype(np.float32).nbytes, "bytes")
print("one third as float64:", f"{np.float64(1) / 3:.20f}")
print("one third as float32:", f"{np.float32(1) / 3:.20f}")

# %% [markdown]
# ## 2. Picking things out
#
# One number per axis gives one item. A slice `start:stop` gives a range and leaves out the stop.

# %%
print("river in the letter:", counts[0, 1])
print("first row:          ", counts[0], counts[0].shape)
print("second column:      ", counts[:, 1], counts[:, 1].shape)
print("a block:")
print(counts[0:2, 1:3])

# %% [markdown]
# A single number removes its axis, a slice keeps it. Compare the two shapes:

# %%
print(counts[0].shape, " and ", counts[0:1].shape)

# %% [markdown]
# Now select by a question. The comparison gives an array of `True` and `False`, and that array can be used as an index.

# %%
mask = counts > 3
print(mask)
print("the items:", counts[mask])
print("how many: ", mask.sum())            # True counts as 1

# %% [markdown]
# A mask made from one row can select whole columns. Which words occur in the report at all?

# %%
used = counts[1] > 0
print(used)
print(np.array(words)[used])
print(counts[:, used])                     # the same columns, for every text

# %% [markdown]
# ### A slice is a window
#
# In week 1, two names for one list caused surprises. Slices share memory in the same way. Predict what `table` looks like at the end.

# %%
table = counts.copy()
row = table[0]                             # a window onto row 0
row[0] = 99
print(table)

separate = table[1].copy()                 # an independent copy
separate[0] = -1
print("row 1 is untouched:", table[1])

# %% [markdown]
# ## 3. Summaries: the axis you name disappears
#
# The shape is `(3, 4)`. Sum over axis 0 and the 3 goes. Sum over axis 1 and the 4 goes.

# %%
print("everything:", counts.sum())
print("axis 0:    ", counts.sum(axis=0), " one per word")
print("axis 1:    ", counts.sum(axis=1), " one per text")

# %%
for t, total, best in zip(texts, counts.sum(axis=1), counts.argmax(axis=1)):
    print(f"{t:>6}: {total} counted words, most common is {words[best]!r}")

# %% [markdown]
# `zip` walks through several collections side by side. `argmax` returns the **position** of the largest value, not the value. A model that predicts the next word gives one score per word, and `argmax` is how you find its favorite.
#
# The same rule works for three axes. This block has the shape of a small batch of text inside a model: 2 texts, 5 tokens each, 3 numbers per token.

# %%
block = np.arange(30).reshape(2, 5, 3)
print("block:            ", block.shape)
print("mean over axis 1: ", block.mean(axis=1).shape, " one vector of 3 per text")
print("max over axis 2:  ", block.max(axis=2).shape, " one number per token")

# %% [markdown]
# ## 4. The race
#
# Multiply two arrays item by item and add everything up, first with a Python loop, then with array operations. `time.perf_counter()` reads a precise clock.

# %%
rng = np.random.default_rng(0)
a = rng.random(1_000_000)
b = rng.random(1_000_000)

start = time.perf_counter()
total = 0.0
for i in range(len(a)):
    total = total + a[i] * b[i]
loop_time = time.perf_counter() - start

start = time.perf_counter()
total_np = (a * b).sum()
array_time = time.perf_counter() - start

print(f"loop:  {total:.4f}   {loop_time * 1000:8.2f} ms")
print(f"array: {total_np:.4f}   {array_time * 1000:8.2f} ms")
print(f"the array version is about {loop_time / array_time:.0f} times faster")

# %% [markdown]
# The answers agree, and the times do not. The exact factor depends on your computer and changes a little from run to run. Is the gap the same for small arrays? Measure it at several sizes. We repeat each measurement and keep the fastest, because other programs on your computer can only slow a run down.

# %%
def fastest(f, repeats=5):
    """Run f several times and return the shortest time in seconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)

def with_loop(a, b):
    total = 0.0
    for i in range(len(a)):
        total = total + a[i] * b[i]
    return total

sizes = [10, 100, 1000, 10_000, 100_000]
loop_ms, array_ms = [], []
for n in sizes:
    x, y = a[:n], b[:n]
    loop_ms.append(fastest(lambda: with_loop(x, y)) * 1000)      # lambda: a function without a name
    array_ms.append(fastest(lambda: (x * y).sum()) * 1000)

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(sizes, loop_ms, "o-", color="#B3261E", label="Python loop")
ax.plot(sizes, array_ms, "o-", color="#17694A", label="NumPy")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("number of items"); ax.set_ylabel("milliseconds"); ax.legend()
ax.set_title("Each grid step is ten times more")
plt.show()

# %% [markdown]
# Both axes are stretched so that each step means "ten times more". The loop's time grows in proportion to the size from the start. NumPy's line is nearly flat for small arrays, because there most of the time goes into starting the operation, and that costs the same for 10 items as for 1,000. So the gain is small for tiny arrays and large for big ones. The lesson: hand NumPy big blocks, not many tiny ones.
#
# ## 5. Broadcasting
#
# The rule: line up the shapes from the right, fill in 1s on the left, and each pair must be equal or contain a 1. Here it is as a function, so that you can see there is nothing more to it.

# %%
def broadcast_shape(s, t):
    """The shape NumPy would give for two shapes, or None if they do not fit."""
    n = max(len(s), len(t))
    s = (1,) * (n - len(s)) + s            # put 1s on the left
    t = (1,) * (n - len(t)) + t
    out = []
    for p, q in zip(s, t):
        if p != q and p != 1 and q != 1:
            return None
        out.append(max(p, q))
    return tuple(out)

pairs = [((3, 4), (4,)), ((3, 4), (3, 1)), ((3, 1), (1, 4)), ((3, 4), ()), ((3, 4), (3,)), ((32, 128, 512), (512,))]
for s, t in pairs:
    print(f"{str(s):>15} with {str(t):<8} -> {broadcast_shape(s, t)}")

# %% [markdown]
# The fifth pair fails. This is what NumPy says about it. The word `try` lets us catch the error and print it, so the notebook can go on.

# %%
try:
    counts + np.array([100, 200, 300])
except ValueError as e:
    print("ValueError:", e)

print(counts + np.array([[100], [200], [300]]))      # a column, shape (3, 1), works

# %% [markdown]
# ### Making each row sum to 1
#
# To compare texts of different lengths, divide each row by its own total. The totals must be a column.

# %%
totals = counts.sum(axis=1, keepdims=True)
print("totals:", totals.shape)
shares = counts / totals
print(shares)
print("row sums:", shares.sum(axis=1))

# %% [markdown]
# Now the silent bug. With a square table, forgetting `keepdims=True` raises no error. Read the row sums.

# %%
square = np.array([[8, 1, 1, 0], [2, 2, 2, 2], [1, 0, 0, 1], [5, 5, 5, 5]])
wrong = square / square.sum(axis=1)                    # (4, 4) / (4,)
right = square / square.sum(axis=1, keepdims=True)     # (4, 4) / (4, 1)
print("wrong, row sums:", wrong.sum(axis=1))
print("right, row sums:", right.sum(axis=1))

# %% [markdown]
# One line of checking finds it. Make a habit of it: after normalizing, print the sums.
#
# ## 6. Week 1's word counter, with arrays
#
# In week 1 you gave each word an id with `Vocabulary`. With ids, counting becomes an array operation. `np.unique` returns the sorted different values, and with `return_inverse=True` it also returns the id of every item, which is what `encode` did.

# %%
text = """
The river runs past the town, and the old bank stands by the river.
In spring the river is high. The bank keeps its money in a stone room,
and the room is dry. The people of the town walk by the river in the evening.
They say the river gives and the river takes, and the bank does the same.
"""
tokens = np.array(text.lower().replace(",", "").replace(".", "").split())

vocab, ids = np.unique(tokens, return_inverse=True)
print("tokens:", tokens.shape, "  vocabulary:", vocab.shape)
print("first tokens:", tokens[:5])
print("their ids:   ", ids[:5])
print("and back:    ", vocab[ids[:5]])

# %% [markdown]
# The last line is worth a second look. `vocab[ids]` uses an **array of positions** as the index and gets one item for each. That is how a model turns token ids into vectors in week 14: a table, indexed by an array of ids.
#
# `np.bincount(ids)` counts how often each id occurs. `np.argsort` returns the positions that would sort an array, and `[::-1]` reverses it (a slice with step −1).

# %%
n = np.bincount(ids)
order = np.argsort(n)[::-1]
for i in order[:4]:
    print(f"{vocab[i]:>6}  {n[i]}")

# %% [markdown]
# The same counts as in week 1 (the 15, river 6, and 4, then a tie at 3), without a loop over the words.
#
# One more step, towards week 12: a table of **pairs**. Row `i`, column `j` counts how often word `j` came directly after word `i`. `np.add.at` adds 1 at each listed position, and it counts repeated positions properly.

# %%
V = len(vocab)
pair_counts = np.zeros((V, V))
np.add.at(pair_counts, (ids[:-1], ids[1:]), 1)         # (this word, next word)
print("table:", pair_counts.shape, "  pairs counted:", int(pair_counts.sum()))

the = np.where(vocab == "the")[0][0]                   # the id of "the"
row = pair_counts[the] / pair_counts[the].sum()        # share of each next word
for j in np.argsort(row)[::-1][:4]:
    print(f"after 'the' comes {vocab[j]:>6}: {row[j]:.0%}")

# %% [markdown]
# You have a tiny model of language: for a given word, a row of shares that sums to 1. Notice `ids[:-1]` (all but the last) and `ids[1:]` (all but the first). Shifting a sequence by one against itself is exactly how training examples for language models are made.
#
# ## 7. Random numbers that repeat
#
# Two generators with the same seed give the same numbers.

# %%
print(np.random.default_rng(seed=0).integers(0, 10, size=8))
print(np.random.default_rng(seed=0).integers(0, 10, size=8))
print(np.random.default_rng(seed=1).integers(0, 10, size=8))

# %% [markdown]
# One generator moves on every time you use it, so the second call below gives new numbers. Running the whole cell again repeats both lines, because the generator is created again.

# %%
rng = np.random.default_rng(seed=0)
print(rng.integers(0, 10, size=8))
print(rng.integers(0, 10, size=8))

# %% [markdown]
# ### An experiment: how much is luck?
#
# Two versions of a program each get 100 questions. Suppose version A answers each question correctly with probability 0.70 and B with probability 0.73. B really is better. How often would a single test show it?
#
# `rng.random(...) < 0.7` is a mask that is `True` about 70% of the time. We simulate 2,000 tests at once: one row per test, one column per question.

# %%
rng = np.random.default_rng(0)
tests = 2000
score_a = (rng.random((tests, 100)) < 0.70).mean(axis=1)
score_b = (rng.random((tests, 100)) < 0.73).mean(axis=1)
print("shapes:", score_a.shape, score_b.shape)
print(f"average scores: A {score_a.mean():.3f}   B {score_b.mean():.3f}")
print(f"tests in which B did not beat A: {(score_b <= score_a).mean():.0%}")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
edges = np.arange(0.5, 0.92, 0.02) - 0.005
ax.hist(score_a, bins=edges, alpha=0.6, color="#2747D4", label="A (true rate 0.70)")
ax.hist(score_b, bins=edges, alpha=0.6, color="#17694A", label="B (true rate 0.73)")
ax.set_xlabel("score on 100 questions"); ax.set_ylabel("number of tests"); ax.legend()
ax.set_title("The better version often loses a small test")
plt.show()

# %% [markdown]
# In roughly a third of the tests, the better program did not come out ahead. Change `100` to `5000` in both lines and run the cell again. This is why week 27 spends a whole week on measuring models honestly.
#
# ## Recap
#
# - Know the shape, the axes and the dtype of every array you touch.
# - Slices are windows onto the same memory. Masks select by a condition.
# - The axis you name disappears. `keepdims=True` leaves a 1 in its place.
# - Array operations beat Python loops, by more as arrays get bigger.
# - Broadcasting lines shapes up from the right. Check something you know must be true.
# - Seeds make runs repeatable. Repeats over many seeds tell you what is luck.
#
# Next: open the practice notebook and write each of these pieces yourself.
