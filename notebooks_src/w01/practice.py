# %% [markdown]
# # Week 1 · Practice: Python from zero
#
# Eight exercises, from a two-line function to a class of your own.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code. Keep the indentation: your lines start where that line started.
# - Run the check cell underneath (Shift and Enter). It prints a tick when your code is right, and an error with a message when it is not. The message is on the bottom line.
# - `assert something, "message"` means: if `something` is not true, stop with this message. The check cells are made of these lines. You do not need to change them.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %% [markdown]
# ## Exercise 1 · Your first function
#
# Write `describe(word)`. It returns (does not print) a string made of the word, a colon, a space and the number of letters. For example `describe("river")` returns `"river: 5"`.
#
# <details><summary>Hint</summary>
#
# Use an f-string: `f"{...}: {...}"`. The length of a string is `len(word)`. Remember the word `return`.
#
# </details>

# %%
def describe(word):
    ### BEGIN SOLUTION
    return f"{word}: {len(word)}"
    ### END SOLUTION

# %%
assert describe("river") is not None, "your function gave back None: did you use print in place of return?"
assert describe("river") == "river: 5", f"expected 'river: 5', got {describe('river')!r}"
assert describe("by") == "by: 2", f"expected 'by: 2', got {describe('by')!r}"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Predict, then check
#
# Do not run any code for this one until you have an answer. Read this program:
#
# ```python
# a = [1, 2]
# b = a
# c = a.copy()
# b.append(3)
# c.append(4)
# c.append(5)
# ```
#
# How long is each list at the end? Set the three names below to the numbers you predict.
#
# <details><summary>Hint</summary>
#
# Draw the picture from the lesson page: names on the left, lists on the right, one arrow per name. How many lists are there?
#
# </details>

# %%
### BEGIN SOLUTION
length_a = 3
length_b = 3
length_c = 4
### END SOLUTION

# %%
a = [1, 2]
b = a
c = a.copy()
b.append(3)
c.append(4)
c.append(5)
assert length_a == len(a), f"a: you said {length_a}. How many names are tied to that list, and who appended to it?"
assert length_b == len(b), f"b: you said {length_b}. Is b a separate list?"
assert length_c == len(c), f"c: you said {length_c}. What did c start with, and how many items were added to it?"
print("✓ Exercise 2   a =", a, "  b =", b, "  c =", c)

# %% [markdown]
# ## Exercise 3 · A loop that accumulates
#
# Write `average_length(words)`: the average number of letters of the words in a list. Go through the list with a `for` loop and keep a running total. For an empty list return `0.0` (dividing by zero is an error).
#
# <details><summary>Hint</summary>
#
# Three parts: start a total at 0 before the loop, add `len(w)` inside the loop, divide by `len(words)` after the loop. Handle the empty list first with an `if`.
#
# </details>

# %%
def average_length(words):
    ### BEGIN SOLUTION
    if len(words) == 0:
        return 0.0
    total = 0
    for w in words:
        total = total + len(w)
    return total / len(words)
    ### END SOLUTION

# %%
assert average_length(["the", "river"]) == 4.0, "(3 + 5) / 2 should be 4.0"
assert average_length(["bank"]) == 4.0, "with one word the average is its own length. Is your return inside the loop by mistake?"
assert average_length(["a", "bb", "ccc"]) == 2.0, "(1 + 2 + 3) / 3 should be 2.0"
assert average_length([]) == 0.0, "an empty list should give 0.0"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Count anything
#
# Write `count_items(items)`, which returns a dictionary from each item to the number of times it occurs. It should work for a list of words and also for a string, because a `for` loop over a string visits its characters.
#
# Then write `most_common(counts)`, which returns the key with the largest count. If there is a tie, return the one that came first. Write the search with a loop: do not use `sorted` or `max`.
#
# <details><summary>Hint</summary>
#
# For the second function keep two names, the best key so far and its count. Go through `counts.items()` and replace both whenever you find a count that is **greater** than the best so far. Which of `>` and `>=` keeps the first in a tie?
#
# </details>

# %%
def count_items(items):
    ### BEGIN SOLUTION
    counts = {}
    for x in items:
        counts[x] = counts.get(x, 0) + 1
    return counts
    ### END SOLUTION

def most_common(counts):
    ### BEGIN SOLUTION
    best, best_count = None, 0
    for key, n in counts.items():
        if n > best_count:
            best, best_count = key, n
    return best
    ### END SOLUTION

# %%
c = count_items(["the", "river", "bank", "by", "the", "river"])
assert c == {"the": 2, "river": 2, "bank": 1, "by": 1}, f"unexpected counts: {c}"
assert count_items("banana") == {"b": 1, "a": 3, "n": 2}, "a string should be counted letter by letter"
assert count_items([]) == {}, "no items should give an empty dictionary"
assert most_common({"x": 1, "y": 5, "z": 2}) == "y", "y has the largest count"
assert most_common(c) == "the", "the and river are tied: return the one that came first"
print("✓ Exercise 4   most common letter in 'mississippi river':", most_common(count_items("mississippi river")))

# %% [markdown]
# ## Exercise 5 · Read the traceback, fix the bug
#
# A colleague wrote this function to join words into a numbered list. It fails:
#
# ```text
# Traceback (most recent call last):
#   File "report.py", line 7, in <module>
#     print(numbered(["the", "bank"]))
#   File "report.py", line 4, in numbered
#     result = result + i + ". " + words[i] + " "
# TypeError: can only concatenate str (not "int") to str
# ```
#
# Read it from the bottom up. Which value on line 4 is the `int`? Write a corrected version. It has a second mistake that gives no error message: the numbering should start at **1**. `numbered(["the", "bank"])` should return `"1. the 2. bank "` (with a space at the end).
#
# <details><summary>Hint</summary>
#
# `i` is a whole number, so it has to become text before it can be glued to text: `str(i)`, or use an f-string. To start at 1, print `i + 1` and keep using `words[i]` to fetch the word.
#
# </details>

# %%
def numbered(words):
    result = ""
    for i in range(len(words)):
        ### BEGIN SOLUTION
        result = result + str(i + 1) + ". " + words[i] + " "
        ### END SOLUTION
    return result

# %%
out = numbered(["the", "bank"])
assert not out.startswith("0."), "the numbering should start at 1"
assert out == "1. the 2. bank ", f"expected '1. the 2. bank ', got {out!r}"
assert numbered([]) == "", "no words should give an empty string"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · A vocabulary class
#
# Write the class from the lesson from memory. It has
#
# - `word_to_id`, a dictionary, and `id_to_word`, a list, both empty at the start,
# - `add(word)`: gives a new word the next free id (0, 1, 2, …), does nothing to the tables for a known word, and returns the id in both cases,
# - `encode(words)`: list of words to list of ids,
# - `decode(ids)`: list of ids to list of words.
#
# <details><summary>Hint</summary>
#
# The next free id is `len(self.id_to_word)`. Work it out before you append the word. Every use of the two tables inside a method needs `self.` in front.
#
# </details>

# %%
class Vocabulary:
    def __init__(self):
        ### BEGIN SOLUTION
        self.word_to_id = {}
        self.id_to_word = []
        ### END SOLUTION

    def add(self, word):
        ### BEGIN SOLUTION
        if word not in self.word_to_id:
            self.word_to_id[word] = len(self.id_to_word)
            self.id_to_word.append(word)
        return self.word_to_id[word]
        ### END SOLUTION

    def encode(self, words):
        ### BEGIN SOLUTION
        return [self.word_to_id[w] for w in words]
        ### END SOLUTION

    def decode(self, ids):
        ### BEGIN SOLUTION
        return [self.id_to_word[i] for i in ids]
        ### END SOLUTION

# %%
v = Vocabulary()
assert v.add("the") == 0, "the first word should get id 0, and add should return it"
assert v.add("river") == 1, "the second new word should get id 1"
assert v.add("the") == 0, "a known word should keep its id"
assert v.id_to_word == ["the", "river"], f"the list should hold each word once, got {v.id_to_word}"
v.add("bank")
assert v.encode(["bank", "the"]) == [2, 0], "encode should return a list of ids in the same order as the words"
assert v.decode(v.encode(["river", "bank", "the"])) == ["river", "bank", "the"], "encode then decode should give the words back"
assert Vocabulary().id_to_word == [], "a new object should start empty: create the tables inside __init__"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · What comes next?
#
# An open door to week 12. Write `count_pairs(words)`, which returns a dictionary of dictionaries: `pairs[a][b]` is how many times word `b` came **directly after** word `a`. Then write `next_word(pairs, word)`, which returns the word that most often follows `word`, or `None` if the word was never followed by anything.
#
# For `["the", "river", "the", "bank", "the", "river"]` the result is `{"the": {"river": 2, "bank": 1}, "river": {"the": 1}, "bank": {"the": 1}}`.
#
# <details><summary>Hint</summary>
#
# Position `i` and position `i + 1` make a pair, so let `i` run over `range(len(words) - 1)`. If `a` is not in `pairs` yet, store an empty dictionary under it first. For the second function you already have `most_common`.
#
# </details>

# %%
def count_pairs(words):
    ### BEGIN SOLUTION
    pairs = {}
    for i in range(len(words) - 1):
        a, b = words[i], words[i + 1]
        if a not in pairs:
            pairs[a] = {}
        pairs[a][b] = pairs[a].get(b, 0) + 1
    return pairs
    ### END SOLUTION

def next_word(pairs, word):
    ### BEGIN SOLUTION
    if word not in pairs:
        return None
    return most_common(pairs[word])
    ### END SOLUTION

# %%
p = count_pairs(["the", "river", "the", "bank", "the", "river"])
assert p == {"the": {"river": 2, "bank": 1}, "river": {"the": 1}, "bank": {"the": 1}}, f"unexpected pairs: {p}"
assert next_word(p, "the") == "river", "river follows the twice, bank once"
assert next_word(p, "loan") is None, "an unknown word should give None"

story = "the river runs by the bank and the river runs by the town and the river sleeps".split()
p = count_pairs(story)
w, line = "the", ["the"]
for _ in range(7):           # _ is the usual name for a value we do not need
    w = next_word(p, w)
    line.append(w)
print("✓ Exercise 7   the machine writes:", " ".join(line))

# %% [markdown]
# That last line is text generation: look at the latest word, choose a likely next one, repeat. The models later in this course do the same thing with a far better way of choosing.
#
# ## Exercise 8 · Short and long
#
# Three lines are written in the short form. Write each one as a function in the **long** form, with ordinary `if` and `for` lines:
#
# 1. `size(word)` does the same as `"long" if len(word) > 3 else "short"`.
# 2. `positions(words)` does the same as `{w: i for i, w in enumerate(words)}`.
# 3. `count_letters(words)` does the same as `sum(len(w) for w in words)`. Use `+=`.
#
# Then the other way round. `long_words(words)` collects all words with more than 3 letters:
#
# ```python
# result = []
# for w in words:
#     if len(w) > 3:
#         result.append(w)
# return result
# ```
#
# Write it as one `return` line with a list comprehension.
#
# <details><summary>Hint</summary>
#
# For 2, start with an empty dictionary `{}` before the loop. For the last one, the `if` stands at the end, inside the brackets: `[... for w in words if ...]`.
#
# </details>

# %%
def size(word):
    ### BEGIN SOLUTION
    if len(word) > 3:
        return "long"
    else:
        return "short"
    ### END SOLUTION

def positions(words):
    ### BEGIN SOLUTION
    result = {}
    for i, w in enumerate(words):
        result[w] = i
    return result
    ### END SOLUTION

def count_letters(words):
    ### BEGIN SOLUTION
    total = 0
    for w in words:
        total += len(w)
    return total
    ### END SOLUTION

def long_words(words):
    ### BEGIN SOLUTION
    return [w for w in words if len(w) > 3]
    ### END SOLUTION

# %%
six = ["the", "river", "bank", "by", "the", "river"]
assert size("river") == "long" and size("the") == "short", "river has 5 letters, the has 3"
assert positions(["the", "river"]) == {"the": 0, "river": 1}, "each word belongs to its index"
assert positions(six)["the"] == 4, "a word that comes twice keeps its last index, as in the short form"
assert count_letters(six) == 22 and count_letters([]) == 0, "the six words have 22 letters"
assert long_words(six) == ["river", "bank", "river"], f"unexpected words: {long_words(six)}"
print("✓ Exercise 8")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A function receives a list, sorts it in place with `items.sort()`, and returns the first item. The caller later finds that their own list has changed order. Explain why, and give one way to prevent it.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The parameter `items` is a second name for the caller's list, not a copy, so sorting in place changes the one list both names refer to. Inside the function use `sorted(items)`, which returns a new list and leaves the original alone, or work on `items.copy()`.
# <!-- END SOLUTION -->
#
# **B.** Why does `Vocabulary` keep both a dictionary and a list? Could it work with only one of them?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The two answer opposite questions: the dictionary goes from word to id, the list from id to word, and each does it in one step. With only one of them, one direction would need a search through all the entries. That works for ten words and is very slow for a hundred thousand words looked up millions of times.
# <!-- END SOLUTION -->
#
# **C.** Your notebook worked yesterday. Today you open it, run only the last cell, and get a `NameError`. What happened?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The saved file keeps the code and the old outputs, but not the values in memory. The last cell uses a name that is defined in an earlier cell, and that cell has not been run since the notebook was opened. Run everything from the top.
# <!-- END SOLUTION -->
