# %% [markdown]
# # Week 1 · Python from zero
#
# This notebook rebuilds the lesson in code, one small step per cell. By the end you will have written a word counter and a small `Vocabulary` class that turns words into numbers and back.
#
# **How to run a cell.** This document is made of cells. Text cells, like this one, are for reading. Code cells have a gray box with Python in it.
#
# 1. Click inside a code cell.
# 2. Hold **Shift** and press **Enter**.
# 3. The output appears under the cell, and the next cell is selected.
#
# The number in square brackets to the left of a cell counts the order in which cells were run. A star there means the cell is still running.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why: that is the moment you learn something. Run the cells in order, from the top. If things get confused, open the **Kernel** menu, choose **Restart**, and start again from the first cell.

# %%
print("hello")

# %% [markdown]
# If you see `hello` under the cell, everything works. `print` shows a value on the screen. The quotes mark a piece of text and are not part of it.
#
# You cannot break anything here. Change the word between the quotes and run the cell again.
#
# ## 1. Values and types
#
# Everything a program works with is a value, and every value has a type. `type(...)` tells you which.

# %%
print(type(3))
print(type(0.5))
print(type("river"))
print(type(True))

# %% [markdown]
# `int` is a whole number, `float` a number with a decimal point, `str` (string) a piece of text, and `bool` a yes or no.
#
# The type decides what an operation means. Predict all four lines before you run this.

# %%
print(3 + 4)
print("3" + "4")
print("ha" * 3)
print(7 / 2)

# %% [markdown]
# Adding strings glues them together, and multiplying a string by a whole number repeats it. Dividing with `/` always gives a float. You can convert between types by using the type's name:

# %%
print(int("3") + 4)          # text to whole number, then add
print(str(3) + "4")          # whole number to text, then glue

# %% [markdown]
# ## 2. Names
#
# The equals sign ties a name to a value. Python works out the right side first.

# %%
count = 3
count = count + 1
print(count)

# %% [markdown]
# To print text and values together, put an `f` before the opening quote and write names inside curly braces. This is called an f-string, and you will see it in every notebook of the course.

# %%
word = "river"
print(f"the word {word} has {len(word)} letters")
print(f"{count = }")         # an equals sign inside the braces prints the name as well

# %% [markdown]
# ### Two names, one value
#
# This is the program from the first figure on the lesson page. What do the last two lines print?

# %%
words = ["the", "river"]     # a list: several values in order
same = words                 # a second name for the same list
same.append("bank")          # change the list through the second name
print("words:", words)
print("same: ", same)

# %% [markdown]
# Both show three items, because there is only one list. Python can tell you whether two names are tied to the very same value, with the word `is`. A copy has equal contents and is a different list.

# %%
separate = words.copy()
print("same is words:    ", same is words)
print("separate is words:", separate is words)
print("equal contents:   ", separate == words)

separate.append("flooded")
print(len(words), len(separate))

# %% [markdown]
# ## 3. Lists and dictionaries
#
# A list finds values by position. Counting starts at 0, and negative positions count from the end.

# %%
words = ["the", "river", "bank", "by", "the", "river"]
print("first:", words[0])
print("third:", words[2])
print("last: ", words[-1])
print("how many:", len(words))

# %% [markdown]
# You can also take a stretch of a list. This is called slicing. `words[1:4]` starts at position 1 and stops **before** position 4. Week 2 uses slices all the time.

# %%
print(words[1:4])
print(words[:2])             # from the start
print(words[2:])             # to the end

# %% [markdown]
# A dictionary finds values by key.

# %%
ages = {"ada": 36, "alan": 41}
ages["grace"] = 85           # add a pair
print(ages["alan"])
print("ada" in ages)         # is this key present?
print(ages.get("linus", 0))  # a fallback for a missing key

# %% [markdown]
# ## 4. Loops and decisions
#
# A `for` loop runs its indented lines once for each item. The name after `for` is tied to each item in turn.

# %%
for w in words:
    if len(w) > 3:
        print(w, "is longer than three letters")
    else:
        print(w)
print("the loop has finished")

# %% [markdown]
# The last line is not indented, so it runs once, after the loop.
#
# Two helpers you will use all year. `range(4)` gives the numbers 0, 1, 2, 3. `enumerate(words)` gives each item together with its position.

# %%
for i in range(4):
    print(i, end=" ")        # end=" " prints a space in place of a new line
print()

for i, w in enumerate(words[:3]):
    print(i, w)

# %% [markdown]
# ### The word counter
#
# Start with an empty dictionary and add one for every word. To watch it work, we print the dictionary on every pass, like the second figure on the lesson page.

# %%
counts = {}
for w in words:
    counts[w] = counts.get(w, 0) + 1
    print(f"{w:>6}  {counts}")       # :>6 pads the word to 6 characters so the lines align

# %% [markdown]
# ## 5. A real text
#
# Here is a longer text to count. Triple quotes let a string run over several lines. Strings have useful methods: `lower()` returns the text in small letters, `replace(a, b)` swaps one piece for another, and `split()` cuts the text at spaces and line ends and returns a list of words.

# %%
text = """
The river runs past the town, and the old bank stands by the river.
In spring the river is high. The bank keeps its money in a stone room,
and the room is dry. The people of the town walk by the river in the evening.
They say the river gives and the river takes, and the bank does the same.
"""

print(text.lower().split()[:14])

# %% [markdown]
# Look at `town,` with a comma attached. To the computer `"town,"` and `"town"` are different strings, so they would be counted separately. We remove punctuation first. This is a small taste of a real question, how to cut text into pieces, that fills week 13.

# %%
clean = text.lower().replace(",", "").replace(".", "")
tokens = clean.split()
print(len(tokens), "words")
print(tokens[:14])

# %% [markdown]
# ## 6. Functions
#
# We want to count words in many texts, so we give the lines a name. The text in triple quotes under `def` is a docstring: a note to the reader that says what the function does.

# %%
def tokenize(text):
    """Turn a text into a list of small-letter words without commas and full stops."""
    return text.lower().replace(",", "").replace(".", "").split()

def count_words(words):
    """Return a dictionary: word -> how often it occurs."""
    counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return counts

counts = count_words(tokenize(text))
print("different words:", len(counts))
print("the:", counts["the"], "  river:", counts["river"], "  bank:", counts["bank"])

# %% [markdown]
# Which words are most common? `counts.items()` gives the pairs, and `sorted` puts them in order. The `key` argument tells `sorted` what to compare: here a tiny function that takes a pair and returns its count.

# %%
def get_count(pair):
    return pair[1]           # pair is (word, count), so position 1 is the count

ranked = sorted(counts.items(), key=get_count, reverse=True)
for word, n in ranked[:6]:
    print(f"{word:>6}  {n:2d}  " + "#" * n)

# %% [markdown]
# ### Local and global names
#
# A function has its own private names. This cell has a `total` inside the function and another outside. Predict both printed lines.

# %%
total = 100

def add_up(numbers):
    total = 0                # a local name: it exists only while the function runs
    for n in numbers:
        total = total + n
    return total

print("returned by the function:", add_up([1, 2, 3]))
print("the global total:        ", total)

# %% [markdown]
# The global `total` did not move. The one inside lived in the function's own frame, which was thrown away when the function returned.
#
# One warning that follows from section 2. A function cannot re-tie your global name by assigning, but it can **change a list you hand it**, because the parameter is a second name for the same list.

# %%
def add_marker(items):
    items.append("<end>")    # changes the caller's list

sentence = ["the", "bank"]
add_marker(sentence)
print(sentence)

# %% [markdown]
# ## 7. An error, on purpose
#
# The next cell fails. That is its job. Run it, then read the message **from the bottom up**.

# %% tags=["raises-exception"]
def lookup(w):
    return small[w]

def report(words):
    for w in words:
        print(w, lookup(w))

small = {"the": 2}
report(["the", "cat"])

# %% [markdown]
# 1. **Bottom line:** `KeyError: 'cat'`. A dictionary was asked for a key it does not have, and the key was `'cat'`.
# 2. **The entry above it:** the failure was inside `lookup`, at the line `return small[w]`.
# 3. **One more up:** `lookup` was called by `report`.
# 4. **The top entry:** `report` was called by the last line of the cell.
#
# In Jupyter, an arrow (`---->`) also points at the line in each entry. The exact layout differs a little between versions. The order does not: the newest call and the reason are at the bottom.
#
# Notice that `the 2` was printed before the error. Everything up to the failing line did run.
#
# The fix depends on what you want. If a missing word should count as 0, `get` says so:

# %%
def lookup(w):
    return small.get(w, 0)

report(["the", "cat"])

# %% [markdown]
# We redefined `lookup`, and `report` used the new version without being touched, because Python looks up the name `lookup` at the moment of the call.
#
# ## 8. A class that keeps two things in step
#
# A model needs a number for each word and a way back. That is a dictionary and a list that must always agree, so we put both inside one object, and only its methods change them.

# %%
class Vocabulary:
    """Gives every word a whole-number id: 0, 1, 2, ... in order of first appearance."""

    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = []

    def add(self, word):
        if word not in self.word_to_id:
            self.word_to_id[word] = len(self.id_to_word)
            self.id_to_word.append(word)
        return self.word_to_id[word]

    def encode(self, words):
        """List of words -> list of ids."""
        ids = []
        for w in words:
            ids.append(self.word_to_id[w])
        return ids

    def decode(self, ids):
        """List of ids -> list of words."""
        return [self.id_to_word[i] for i in ids]

# %% [markdown]
# The last line uses a shorter way to write a loop that builds a list, called a list comprehension. `[f(x) for x in items]` means: make an empty list, go through `items`, and append `f(x)` each time. `encode` could be written the same way.
#
# Now make an object and feed it the text.

# %%
vocab = Vocabulary()
for w in tokenize(text):
    vocab.add(w)

print("words in the text:  ", len(tokenize(text)))
print("words in the vocab: ", len(vocab.id_to_word))
print("the first ten:      ", vocab.id_to_word[:10])

# %%
ids = vocab.encode(["the", "river", "bank", "is", "high"])
print("ids:  ", ids)
print("words:", vocab.decode(ids))

# %% [markdown]
# Going there and back gives the same words. That is the property a tokenizer needs, and you will test it again on a real one in week 13.
#
# Two objects made from the same class do not share data. Each has its own `self`.

# %%
other = Vocabulary()
other.add("bank")
print("id of bank in vocab:", vocab.word_to_id["bank"])
print("id of bank in other:", other.word_to_id["bank"])

# %% [markdown]
# So an id means nothing without the vocabulary that made it. Mixing the vocabulary of one model with the ids of another produces nonsense, in this notebook and in real systems.
#
# ### What about a word it has never seen?
#
# `vocab.encode(["computer"])` would raise a `KeyError`. One common answer is a special entry that stands for "unknown". We build it by extending our class: `class SafeVocabulary(Vocabulary)` means "everything `Vocabulary` has, plus the changes below", and `super().__init__()` runs the original setup first.

# %%
class SafeVocabulary(Vocabulary):
    def __init__(self):
        super().__init__()
        self.unknown_id = self.add("<unk>")

    def encode(self, words):
        return [self.word_to_id.get(w, self.unknown_id) for w in words]

safe = SafeVocabulary()
for w in tokenize(text):
    safe.add(w)

ids = safe.encode(["the", "computer", "bank"])
print(ids)
print(safe.decode(ids))

# %% [markdown]
# The program no longer fails, and the price is that `computer` is lost: decoding gives `<unk>`. Week 13 shows a better answer, which is to build unknown words from smaller pieces.
#
# ## 9. One picture
#
# Last step. `matplotlib` is a library, a collection of ready-made functions, for drawing charts. `import` makes a library available, and `as plt` gives it a shorter name.

# %%
import matplotlib.pyplot as plt

top = ranked[:12]
labels = [word for word, n in top]
heights = [n for word, n in top]

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(labels, heights, color="#2747D4")
ax.set_ylabel("times in the text")
ax.set_title("A few words do most of the work")
plt.show()

print("words that occur exactly once:", len([w for w, n in ranked if n == 1]), "of", len(ranked))

# %% [markdown]
# Even in this tiny text one word towers over the rest, and a large share of the words occur a single time. Larger texts show the same shape. It matters for language models: common words get plenty of practice, and rare ones get very little.
#
# ## Recap
#
# - A name is tied to a value. Two names can be tied to one list, and `copy()` makes a separate one.
# - Lists find values by position from 0, dictionaries by key.
# - Loops repeat indented lines. The word counter accumulates in a dictionary.
# - Names inside a function are local. A function can still change a list it is given.
# - Read an error from the bottom up.
# - A class keeps related data and its functions together.
#
# Next: open the practice notebook and write each of these pieces yourself.
