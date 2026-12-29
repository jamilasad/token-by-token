# %% [markdown]
# # Week 1 · Python from zero
#
# This notebook rebuilds the lesson in code, one small step at a time. At the end you have a word counter. You also have a table that turns words into numbers and back.
#
# You need no programming. A **program** is a list of instructions for a computer. **Python** is the language we write them in.
#
# **How to run a cell**
#
# This document is called a **notebook**. It is made of **cells**. Text cells, like this one, are for reading. Code cells have a gray box with Python in it.
#
# 1. Click inside a code cell.
# 2. Hold **Shift** and press **Enter**.
# 3. The **output** appears under the cell. The next cell is now selected.
#
# A number in square brackets stands left of a code cell. It counts the order in which you ran the cells. A star there means that the cell is still running.
#
# **How to use it.** Before you run a cell, say what you expect to see. Then run it. When the output surprises you, stop and find out why.
#
# Run the cells in order, from the top. If things get confused, open the **Kernel** menu and choose **Restart**. Then start again from the first cell.
#
# Your first code cell is below. A line that starts with `#` is a **comment**. It is a note for people, and Python skips it.

# %%
# CORE: your first cell. Run it.
print("hello")

# %% [markdown]
# If you see `hello` under the cell, everything works. `print` shows a value on the screen. The quotes mark a piece of text and are not part of it.
#
# You cannot break anything here. Change the word between the quotes and run the cell again.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the picture, not the code. |
# | `# DRAWING TOOLS:` | Code behind the pictures | Run it once. Do not read it. |
#
# **Each color has one meaning, in every picture**
#
# | Color | Meaning |
# |---|---|
# | Blue | a name |
# | Green | a value |
# | Amber | what runs now, or what has just changed |
# | Rose | an error or a mistake |
# | Teal | right, fixed |
#
# ## Drawing tools
#
# Run the next cell once. Do not read it. It only holds the code that draws the pictures.
#
# It uses things that you have not learned yet. That is fine.

# %%
# DRAWING TOOLS: run this cell once. Do not read it.
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

BLUE, GREEN, AMBER = "#2747D4", "#17694A", "#C77700"
ROSE, TEAL, GRAY, INK = "#C62F45", "#0B8A94", "#6B7285", "#1D2233"


def _text(value):
    """A value, written the way you type it."""
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, list):
        return "[" + ", ".join(_text(v) for v in value) + "]"
    return str(value)


def _wide(text):
    return max(0.62, 0.115 * len(text) + 0.3)


def _canvas(width, height, title):
    width = max(width, 0.11 * len(title) + 0.4)
    fig, ax = plt.subplots(figsize=(width, height + 0.45))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=height / (height + 0.45))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK)
    return ax


def _box(ax, x, y, w, h, color, text="", round_=True, fill="white", dash=False):
    style = "round,pad=0,rounding_size=0.18" if round_ else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle=style, fc=fill,
                                ec=color, lw=2, ls="--" if dash else "-"))
    ax.text(x + w / 2, y, text, ha="center", va="center", color=color,
            family="monospace", fontsize=11, fontweight="bold")


def _words(ax, x, y, text, color=GRAY, size=10, ha="center", bold=False):
    ax.text(x, y, text, ha=ha, va="center", color=color, fontsize=size,
            fontweight="bold" if bold else "normal")


def draw_types(values):
    texts = [_text(v) for v in values]
    widths = [_wide(t) for t in texts]
    ax = _canvas(sum(widths) + 0.45 * (len(values) + 1), 1.15,
                 "Each value has a type")
    x = (ax.get_xlim()[1] - sum(widths) - 0.45 * (len(values) - 1)) / 2
    for value, text, w in zip(values, texts, widths):
        _box(ax, x, 0.75, w, 0.55, GREEN, text)
        _words(ax, x + w / 2, 0.22, type(value).__name__, INK, 11)
        x += w + 0.45


def draw_names(names, title, changed=()):
    """names: dict name -> value. Names with one value share one box."""
    boxes = {}
    for name, value in names.items():
        boxes.setdefault(id(value), (value, []))[1].append(name)
    left = max(_wide(n) for n in names)
    right = max(_wide(_text(v)) for v, _ in boxes.values())
    height = 0.75 * len(names) + 0.45
    ax = _canvas(left + right + 2.1, height, title)
    start = (ax.get_xlim()[1] - left - right - 1.5) / 2
    vx = start + left + 1.5
    ys = {name: height - 0.75 - 0.75 * i for i, name in enumerate(names)}
    _words(ax, start + left / 2, height - 0.17, "names")
    _words(ax, vx + right / 2, height - 0.17, "values")
    for value, group in boxes.values():
        vy = sum(ys[n] for n in group) / len(group)
        _box(ax, vx, vy, right, 0.55, GREEN, _text(value))
        for name in group:
            color = AMBER if name in changed else BLUE
            _box(ax, start, ys[name], left, 0.5, BLUE, name, round_=False)
            ax.annotate("", xy=(vx - 0.06, vy), xytext=(start + left + 0.06, ys[name]),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2))


def draw_list(items, title, mark=None, back=True):
    texts = [_text(v) for v in items]
    widths = [_wide(t) for t in texts]
    beyond = mark is not None and mark >= len(items)
    total = sum(widths) + 0.12 * len(items) + (1.6 if beyond else 0)
    ax = _canvas(total + 1.6, 1.75 if back else 1.35, title)
    y = 1.05 if back else 0.65
    x = (ax.get_xlim()[1] - total) / 2 + 0.3
    _words(ax, x - 0.12, y + 0.48, "index", ha="right")
    if back:
        _words(ax, x - 0.12, y - 0.55, "from the end", ha="right")
    for i, (text, w) in enumerate(zip(texts, widths)):
        color = AMBER if i == mark else GREEN
        _box(ax, x, y, w, 0.55, color, text, round_=False)
        _words(ax, x + w / 2, y + 0.48, str(i), AMBER if i == mark else INK, 11)
        if back:
            _words(ax, x + w / 2, y - 0.55, str(i - len(items)), GRAY, 11)
        x += w + 0.12
    if beyond:
        _box(ax, x, y, 1.4, 0.55, ROSE, "nothing", round_=False, dash=True)
        _words(ax, x + 0.7, y + 0.48, str(mark), ROSE, 11, bold=True)


def draw_dict(pairs, title, mark=None):
    left = max(_wide(_text(k)) for k in pairs)
    right = max(_wide(_text(v)) for v in pairs.values())
    height = 0.66 * len(pairs) + 0.45
    ax = _canvas(left + right + 2.0, height, title)
    start = (ax.get_xlim()[1] - left - right - 1.0) / 2
    vx = start + left + 1.0
    _words(ax, start + left / 2, height - 0.17, "key")
    _words(ax, vx + right / 2, height - 0.17, "value")
    for i, (key, value) in enumerate(pairs.items()):
        y = height - 0.7 - 0.66 * i
        color = AMBER if key == mark else GREEN
        _box(ax, start, y, left, 0.48, color, _text(key))
        _box(ax, vx, y, right, 0.48, color, _text(value))
        ax.annotate("", xy=(vx - 0.06, y), xytext=(start + left + 0.06, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2))


def draw_frames(frames, title, bad=False):
    """frames: list of (label, dict of names), the oldest first."""
    sizes = [0.55 + 0.36 * max(1, len(names)) for _, names in frames]
    rows = [f"{n} = {_text(v)}" for _, names in frames for n, v in names.items()]
    width = max([4.6] + [0.115 * len(r) + 0.9 for r in rows])
    ax = _canvas(width + 0.6, sum(sizes) + 0.15 * len(frames) + 0.15, title)
    x = (ax.get_xlim()[1] - width) / 2
    y = 0.1
    for i, ((label, names), h) in enumerate(zip(frames, sizes)):
        top = i == len(frames) - 1
        color = (ROSE if bad else AMBER) if top else GRAY
        ax.add_patch(Rectangle((x, y), width, h, fc="white", ec=color, lw=2.2))
        _words(ax, x + 0.18, y + h - 0.24, label, INK, 11, "left", True)
        if top:
            _words(ax, x + width - 0.18, y + h - 0.24,
                   "the error is here" if bad else "running now", color, 10, "right")
        for j, (name, value) in enumerate(names.items()):
            ry = y + h - 0.62 - 0.36 * j
            ax.text(x + 0.35, ry, name, color=BLUE, family="monospace", va="center")
            ax.text(x + 0.35 + 0.115 * (len(name) + 1), ry, "= " + _text(value),
                    color=GREEN, family="monospace", va="center")
        y += h + 0.15


def draw_counts(counts, title, ylabel="times counted", mark=None):
    fig, ax = plt.subplots(figsize=(max(5.2, 0.62 * len(counts) + 1.2), 3.1))
    colors = [AMBER if k == mark else GREEN for k in counts]
    bars = ax.bar(list(counts), list(counts.values()), color=colors)
    ax.bar_label(bars, padding=2)
    ax.set_ylim(0, max(counts.values()) * 1.2)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("word")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_vocab(vocab, title):
    words = vocab.id_to_word
    wide = max(_wide(_text(w)) for w in words)
    height = 0.66 * len(words) + 0.55
    ax = _canvas(2 * wide + 5.2, height, title)
    a = (ax.get_xlim()[1] - 2 * wide - 4.0) / 2
    b = a + wide + 2.4
    _words(ax, a + wide / 2 + 0.7, height - 0.2, "word_to_id (dictionary)", INK)
    _words(ax, b + wide / 2 + 0.5, height - 0.2, "id_to_word (list)", INK)
    for i, word in enumerate(words):
        y = height - 0.8 - 0.66 * i
        _box(ax, a, y, wide, 0.48, GREEN, _text(word))
        _box(ax, a + wide + 0.65, y, 0.7, 0.48, GREEN, str(vocab.word_to_id[word]))
        ax.annotate("", xy=(a + wide + 0.6, y), xytext=(a + wide + 0.05, y),
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
        _words(ax, b + 0.2, y, str(i), INK, 11)
        _box(ax, b + 0.5, y, wide, 0.48, GREEN, _text(word), round_=False)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Values and types
#
# **Why now:** a program works on pieces of data. Before any instruction, we need to know which kinds there are.
#
# A piece of data is called a **value**. Every value has a **type**, which is its kind.

# %%
# PICTURE: this cell only draws.
draw_types([3, 0.5, "river", True])

# %% [markdown]
# `type(...)` asks Python for the type of the value inside the brackets.

# %%
# CORE: ask for four types.
print(type(3))
print(type(0.5))
print(type("river"))
print(type(True))

# %% [markdown]
# **Notice:** Python writes `<class 'int'>`. Read it as "the type is `int`".
#
# | Type | What it holds | Example |
# |---|---|---|
# | `int` | a whole number | `3` |
# | `float` | a number with a decimal point | `0.5` |
# | `str` (**string**) | a piece of text, in quotes | `"river"` |
# | `bool` | yes or no | `True`, `False` |
#
# The type decides what an operation does. Predict all four lines before you run the next cell. The sign `*` means "times" and `/` means "divided by".

# %%
# CORE: the same signs, different types.
print(3 + 4)
print("3" + "4")
print("ha" * 3)
print(7 / 2)

# %% [markdown]
# | Line | What it shows | Why |
# |---|---|---|
# | `3 + 4` | `7` | `+` adds numbers. |
# | `"3" + "4"` | `34` | `+` glues two strings. |
# | `"ha" * 3` | `hahaha` | A string times a whole number repeats the string. |
# | `7 / 2` | `3.5` | `/` always gives a float. |
#
# Python never guesses. `"3" + 4` mixes text and a number, so Python stops with an error. You change a type by writing the name of the type you want.

# %%
# CORE: convert first, then add or glue.
print(int("3") + 4)
print(str(3) + "4")

# %% [markdown]
# **Notice:** `int("3")` turns the text into a number, so the result is 7. `str(3)` turns the number into text, so the result is the text `34`.
#
# Three more signs work on numbers. `**` is a power. `//` divides and gives a whole number. `%` gives what is left over.

# %%
# CORE: a power, a whole division, what is left over.
print(2 ** 3)
print(7 // 2)
print(7 % 2)

# %% [markdown]
# **Notice:** `2 ** 3` is 2 × 2 × 2 = 8. In 7 there are 3 whole twos, and 1 is left over.
#
# ## 2. Names
#
# **Why now:** a value with no name is gone after its line. A **name** keeps it for later.
#
# The sign `=` ties the name on its left to a value. This instruction is called an **assignment**. Python works out the right side first.
#
# The lesson page starts with `a = 3` and then `b = a`. `print` can show several values, with commas between them.

# %%
# CORE: one value, then a second name for it.
a = 3
b = a
print(a, b)

# %%
# PICTURE: this cell only draws.
draw_names({"a": a, "b": b}, "After b = a: two names, one value")

# %% [markdown]
# Now give `a` a new value. What will `b` be?

# %%
# CORE: the right side first, then tie the name.
a = a + 1
print(a, b)

# %%
# PICTURE: this cell only draws.
draw_names({"a": a, "b": b}, "After a = a + 1", changed=["a"])

# %% [markdown]
# **Notice:** `a` is 4 and `b` is still 3. Python added 1 to the 3, got a new value 4, and moved the arrow of `a`.
#
# `=` is an instruction. `==` is a question: are the two sides equal? The answer is `True` or `False`.

# %%
# CORE: a question changes nothing.
count = 3
count = count + 1
print(count)
print(count == 4)
print(a == b)

# %% [markdown]
# To print text and values together, write an `f` before the opening quote. Then write names inside curly braces `{ }`. This is called an **f-string**, and every notebook of the course uses it.
#
# `len(word)` gives the **length** of a string: the number of its letters. An `=` inside the braces prints the name as well as the value.

# %%
# CORE: an f-string puts values into text.
word = "river"
print(f"the word {word} has {len(word)} letters")
print(f"{count = }")

# %% [markdown]
# **Notice:** the braces are gone in the output. Each one was replaced by what stood inside.
#
# A long number is hard to read. After a colon you say how to show it. `.2f` means: two digits after the point.

# %%
# CORE: two digits after the point.
share = 2 / 3
print(share)
print(f"{share:.2f}")
print(f"{share:8.2f}")

# %% [markdown]
# **Notice:** only the printed text is shorter. The value of `share` stays the same. In the last line, 8 is the width: the text gets 8 places, so that columns line up.
#
# ## 3. Lists and dictionaries
#
# **Why now:** a text has thousands of words. Nobody wants a thousand names.
#
# A **list** holds several values in order, inside square brackets. Each value in it is called an **item**. Here is the sentence of the lesson page.

# %%
# CORE: a list of six words.
words = ["the", "river", "bank", "by", "the", "river"]
print(words)

# %%
# PICTURE: this cell only draws.
draw_list(words, "A list and its indexes")

# %% [markdown]
# The **index** is the position of an item. Read it as the number of steps from the start, so the first index is 0. A negative index counts from the end.
#
# You write the index in square brackets after the name. `len` of a list gives the number of items.

# %%
# CORE: find items by position.
print("first:", words[0])
print("third:", words[2])
print("last: ", words[-1])
print("how many:", len(words))

# %% [markdown]
# **Notice:** there are 6 items, and their indexes are 0 to 5. So `words[6]` asks for an item that does not exist. Python stops with an `IndexError`.

# %%
# PICTURE: this cell only draws.
draw_list(words, "words[6] stands on nothing", mark=6)

# %% [markdown]
# You can also take a part of a list. This is called a **slice**. `words[1:4]` starts at index 1 and stops **before** index 4.
#
# Week 2 uses slices all the time.

# %%
# CORE: three slices.
print(words[1:4])
print(words[:2])
print(words[2:])

# %% [markdown]
# | Code | What you get |
# |---|---|
# | `words[1:4]` | The items at indexes 1, 2 and 3. |
# | `words[:2]` | From the start, up to index 2. |
# | `words[2:]` | From index 2 to the end. |
#
# A list finds a value by its position. But what if you want to ask "what belongs to river?"
#
# A **dictionary** holds pairs of a **key** and a value. You write the pairs in curly braces. You find a value by writing its key in square brackets.
#
# A paper dictionary works like this: you search by the word, not by the page number.

# %%
# CORE: a dictionary from a word to its count.
counts = {"the": 2, "river": 2, "bank": 1}
print(counts["river"])

# %%
# PICTURE: this cell only draws.
draw_dict(counts, "A dictionary is a set of pairs", mark="river")

# %% [markdown]
# Writing to a key that is new adds a pair. Writing to a key that exists replaces its value.

# %%
# CORE: add a pair, then replace a value.
counts["by"] = 1
counts["the"] = 3
print(counts)

# %% [markdown]
# Asking for a key that is not there, such as `counts["loan"]`, stops with a `KeyError`. Two tools avoid this.
#
# `key in dictionary` asks whether the key is there. `get(key, fallback)` gives the **fallback** value when the key is missing.

# %%
# CORE: ask safely.
print("loan" in counts)
print(counts.get("loan", 0))

# %% [markdown]
# The same moves work for any dictionary. Here the keys are names of people and the values are ages.

# %%
# CORE: a second dictionary.
ages = {"ada": 36, "alan": 41}
ages["grace"] = 85
print(ages["alan"])
print("ada" in ages)
print(ages.get("linus", 0))

# %% [markdown]
# Two more ways to make a collection. A list times a number repeats its items. A **set** keeps each item once, in no fixed order.

# %%
# CORE: a list of four zeros, and the different words.
print([0] * 4)
print(len(words), "words,", len(set(words)), "different")
print(sorted(set(words)))

# %% [markdown]
# **Notice:** `the` and `river` occur twice, so the set has 4 words. `sorted` gives them back as a list, in the order of the alphabet.
#
# ## 4. Two names, one list
#
# **Why now:** a list can change. So a question comes up: what if one list has two names?
#
# Our goal is to keep a short list and make a longer one. A **method** is a function that belongs to a value. You write it after a dot.
#
# `words.copy()` makes a second list with the same items. `longer.append("bank")` adds one item at the end.

# %%
# CORE: keep the short list, make a longer one.
words = ["the", "river"]
longer = words.copy()
longer.append("bank")
print(len(words))
print(len(longer))

# %%
# PICTURE: this cell only draws.
draw_names({"words": words, "longer": longer}, "With .copy(): two lists")

# %% [markdown]
# **A run with a mistake.** Someone leaves out `.copy()`. Only the second line changes.
#
# Predict both numbers before you run it.

# %%
# CORE: the mistake is in line 2.
words = ["the", "river"]
longer = words
longer.append("bank")
print(len(words))
print(len(longer))

# %%
# PICTURE: this cell only draws.
draw_names({"words": words, "longer": longer}, "Without .copy(): one list, two names")

# %% [markdown]
# **Notice:** both lengths are 3. The short list is lost, and there was no error. `longer = words` gave the same list a second name.
#
# Changing a list in place is called **mutation**. Two names for one value is called **aliasing**. Numbers and strings cannot be changed in place, so a second name is safe there.
#
# The repair is `.copy()` again.

# %%
# CORE: the repaired line.
words = ["the", "river"]
longer = words.copy()
longer.append("bank")
print(len(words), len(longer))

# %% [markdown]
# Python has two different questions about two names. `==` asks whether the contents are equal. `is` asks whether both names are tied to the very same value.

# %%
# CORE: the same list, or an equal list?
same = words
separate = words.copy()
print("same is words:    ", same is words)
print("separate is words:", separate is words)
print("equal contents:   ", separate == words)

# %% [markdown]
# **Notice:** a copy has equal contents, but it is a different list. So a change to the copy leaves `words` alone.

# %%
# CORE: change the copy only.
separate.append("flooded")
print(len(words), len(separate))

# %% [markdown]
# ## 5. Loops and decisions
#
# **Why now:** the words are in a list. Now the program must visit every one of them.

# %%
# CORE: the six words again.
words = ["the", "river", "bank", "by", "the", "river"]

# %%
# PICTURE: this cell only draws.
draw_list(words, "The loop visits these from left to right", back=False)

# %% [markdown]
# A **loop** runs some lines once for each item. It starts with `for`, a new name, `in`, and the list. The line ends with a colon `:`.
#
# The lines of the loop start with four spaces. This space is called **indentation**. A line without it comes after the loop.

# %%
# CORE: print every word.
for w in words:
    print(w)
print("the loop has finished")

# %% [markdown]
# **Notice:** `w` is tied to each word in turn. The last line is not indented, so it runs once.
#
# An `if` line makes a **decision**. Its indented lines run only when the **condition** is true. The lines under `else:` run when it is false. `>` means "greater than".

# %%
# CORE: a decision inside a loop.
for w in words:
    if len(w) > 3:
        print(w, "is longer than three letters")
    else:
        print(w)

# %% [markdown]
# `>=` means "greater than or equal to". The two signs differ only when both sides are equal.

# %%
# CORE: the equal case.
print(5 > 5)
print(5 >= 5)

# %% [markdown]
# For three cases or more there is `elif`, short for "else if". Python asks from the top. It runs only the first case that is true.

# %%
# CORE: three cases.
for w in ["the", "bank", "river"]:
    if len(w) > 4:
        print(w, "is long")
    elif len(w) == 4:
        print(w, "is in the middle")
    else:
        print(w, "is short")

# %% [markdown]
# These signs and words also ask questions:
#
# | Code | It is `True` when |
# |---|---|
# | `a != b` | the two values are different |
# | `a <= b` | `a` is smaller than `b`, or equal to it |
# | `p and q` | both are true |
# | `p or q` | at least one is true |
# | `not p` | `p` is false |
#
# Two helpers you will use all year come next. `range(4)` gives the numbers 0, 1, 2, 3.
#
# `print` normally starts a new line after each call. With `end=" "` it writes a space there. An empty `print()` then ends the line.

# %%
# CORE: count with range.
for i in range(4):
    print(i, end=" ")
print()

# %% [markdown]
# `enumerate(words)` gives each item together with its index. So the `for` line has two names, one for the index and one for the item.

# %%
# CORE: index and item together, for the first three words.
for i, w in enumerate(words[:3]):
    print(i, w)

# %% [markdown]
# A `for` loop knows its items. Sometimes you do not know how many rounds you need. `while` repeats its lines as long as its question is true.

# %%
# CORE: double a number until it reaches 100.
double = 1
while double < 100:
    double = double * 2
print(double)

# %% [markdown]
# **Notice:** 64 is below 100, so there is one more round. At 128 the loop ends.
#
# Two words change the way of a loop. `continue` goes on to the next round at once. `break` leaves the loop at once.

# %%
# CORE: skip one word, and stop at another.
for w in words:
    if w == "river":
        continue
    if w == "by":
        break
    print(w)

# %% [markdown]
# **Notice:** `river` is skipped. At `by` the loop ends, so the last two words are never read. Both words work in a `while` loop too.
#
# ### The word counter
#
# Start with an empty dictionary `{}`. For every word, take its old count, or 0 if it is new. Add 1 and store the result.
#
# Collecting a result bit by bit in a loop is called **accumulating**. Predict the dictionary that the last line prints.

# %%
# CORE: count the words.
counts = {}
for w in words:
    counts[w] = counts.get(w, 0) + 1
print(counts)

# %%
# PICTURE: this cell only draws.
draw_counts(counts, "How often each word occurs")

# %% [markdown]
# To watch the loop work, we print the dictionary on every **pass**. A pass is one run of the loop lines.
#
# In an f-string, `{w:>6}` fills `w` with spaces on the left, up to 6 characters. So the lines stand under each other.

# %%
# CORE: the same loop, shown pass by pass.
counts = {}
for w in words:
    counts[w] = counts.get(w, 0) + 1
    print(f"{w:>6}  {counts}")

# %% [markdown]
# **Notice:** on pass 5 the word is `the` again. `get` finds 1, so 2 is stored.
#
# Adding to a value has a short form. `sum_letters += len(w)` means `sum_letters = sum_letters + len(w)`.

# %%
# CORE: count all letters of the six words.
sum_letters = 0
for w in words:
    sum_letters += len(w)
print(sum_letters)

# %% [markdown]
# **Notice:** 3 + 5 + 4 + 2 + 3 + 5 = 22.
#
# ### The longest word
#
# Start with the empty string `""`, which has length 0. Keep a word only when it is longer than the best one so far.

# %%
# CORE: find the longest word.
best = ""
for w in words:
    if len(w) > len(best):
        best = w
print(best)

# %% [markdown]
# **Notice:** the second `river` does not replace the first one, because 5 is not greater than 5. With `>=` that line would run again.
#
# ### A run with a mistake: the empty dictionary inside the loop
#
# One line moves: `counts = {}` now stands inside the loop. What does the last line print?

# %%
# CORE: the mistake is line 2 of the loop.
for w in words:
    counts = {}
    counts[w] = counts.get(w, 0) + 1
print(counts)

# %% [markdown]
# **Notice:** only the last word is left. The dictionary was emptied on every pass, and there was no error.
#
# The repair is to make the dictionary once, before the loop.

# %%
# CORE: the repaired version.
counts = {}
for w in words:
    counts[w] = counts.get(w, 0) + 1
print(counts)

# %% [markdown]
# ## 6. A real text
#
# **Why now:** six words are few. Real programs read longer texts, and real texts are not so tidy.
#
# Three quotes `"""` let one string run over several lines.

# %%
# CORE: a text of four sentences.
text = """
The river runs past the town, and the old bank stands by the river.
In spring the river is high. The bank keeps its money in a stone room,
and the room is dry. The people of the town walk by the river in the evening.
They say the river gives and the river takes, and the bank does the same.
"""

# %% [markdown]
# Strings have useful methods. `lower()` gives the text in small letters. `split()` cuts it at spaces and line ends, and returns a list.

# %%
# CORE: cut the text into words.
pieces = text.lower().split()
print(pieces[:6])

# %%
# PICTURE: this cell only draws.
draw_list(pieces[:6], "The first six pieces of the text", mark=5, back=False)

# %% [markdown]
# **Notice:** `town,` still has its comma. To the computer, `"town,"` and `"town"` are different strings, so it would count them apart.
#
# `replace(a, b)` swaps every `a` for `b`. We swap the commas and full stops for the empty string. Week 13 is all about how to cut a text into pieces.

# %%
# CORE: remove punctuation, then cut.
clean = text.lower().replace(",", "").replace(".", "")
tokens = clean.split()
print(len(tokens), "words")
print(tokens[:6])

# %% [markdown]
# There is also a way back. `join` puts the words of a list together. The string before the dot stands between them.

# %%
# CORE: from a list back to one string.
print(" ".join(tokens[:6]))
print("-".join(["a", "b", "c"]))

# %% [markdown]
# ## 7. Functions
#
# **Why now:** the counting lines are useful. We want them again without copying them.
#
# A **function** is a named set of lines. `def` makes it. The names in the brackets are its **parameters**: they receive the values you hand over.
#
# `return` hands a value back to the line that asked for it. Using the function is a **call**, and the value you hand over is an **argument**.

# %%
# CORE: the counting lines, with a name.
def count_words(words):
    counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return counts

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `def count_words(words):` | Makes a function with one parameter. Nothing runs yet. |
# | `counts = {}` to `+ 1` | The counting loop from section 5. |
# | `return counts` | Hands the dictionary back to the caller. |

# %%
# CORE: call it on our six words.
result = count_words(words)
print(result)

# %% [markdown]
# A second function holds the cleaning lines of section 6. The text in three quotes under `def` is a **docstring**. It is a note that says what the function does.

# %%
# CORE: a function that cuts a text into words.
def tokenize(text):
    """Small letters, no commas or full stops, cut into a list of words."""
    return text.lower().replace(",", "").replace(".", "").split()

# %%
# CORE: use both functions on the real text.
counts = count_words(tokenize(text))
print("different words:", len(counts))
print("the:", counts["the"])
print("river:", counts["river"])
print("bank:", counts["bank"])

# %% [markdown]
# Which words are most common? `counts.items()` gives the pairs, such as `("the", 2)`. Position 0 of a pair is the word, and position 1 is the count.
#
# `sorted` puts things in order. Its `key` is a function that says what to compare.

# %%
# CORE: a small function that takes the count out of a pair.
def get_count(pair):
    return pair[1]

# %% [markdown]
# `reverse=True` puts the largest first. The `for` line gives the two parts of each pair two names.
#
# In the f-string, `{n:2d}` gives a whole number a width of 2.

# %%
# CORE: the six most common words.
ranked = sorted(counts.items(), key=get_count, reverse=True)
for word, n in ranked[:6]:
    print(f"{word:>6}  {n:2d}  " + "#" * n)

# %% [markdown]
# **Notice:** `the` stands far above the rest.
#
# ### An input you may leave out
#
# A parameter can have a **default**: a value that is used when the caller gives none. Write it with `=` in the `def` line.

# %%
# CORE: repeats is 2, if you do not say anything else.
def repeat(word, repeats=2):
    return word * repeats

print(repeat("ha"))
print(repeat("ha", repeats=3))

# %% [markdown]
# Often the default is `None`, the value for "nothing". The function then asks with `is None` whether it got something.

# %%
# CORE: with no limit, take all the words.
def first_words(words, limit=None):
    if limit is None:
        limit = len(words)
    return words[:limit]

print(first_words(words))
print(first_words(words, limit=2))

# %% [markdown]
# **Notice:** the first call gave no limit, so the function used the length of the list.
#
# ### Calls, frames and names
#
# Next is the program of the lesson page. One function calls another. `upper()` gives a string in capital letters.

# %%
# CORE: two functions, one calls the other.
greeting = "hello"

def shout(text):
    loud = text.upper()
    return loud

def greet(name):
    text = greeting + " " + name
    return shout(text)

# %%
# CORE: call greet. What is printed?
message = greet("ada")
print(message)
print(len(message))

# %% [markdown]
# Each call gets its own **frame**: a private set of names. Frames pile up, and this pile is the **call stack**. The names made outside all functions are **global**. Names made inside a function are **local**.
#
# The picture shows the moment inside `shout`.

# %%
# PICTURE: this cell only draws.
draw_frames([("global names", {"greeting": "hello"}),
             ("greet", {"name": "ada", "text": "hello ada"}),
             ("shout", {"text": "hello ada", "loud": "HELLO ADA"})],
            "Inside shout: three frames")

# %% [markdown]
# Python looks for a name in the running frame first, then among the global names. So `greet` can read `greeting`.
#
# `shout` cannot read `name`, which lives in the frame of `greet`. A line in `shout` that asks for it would stop with a `NameError`.
#
# The frame is gone when the function returns. Only the returned value comes out.
#
# ### A run with a mistake: `print` in place of `return`
#
# Only one line of `shout` changes. What will `message` hold?

# %%
# CORE: the mistake is the last line of shout.
def shout(text):
    loud = text.upper()
    print(loud)

message = greet("ada")
print("message is", message)

# %% [markdown]
# **Notice:** `HELLO ADA` appears on the screen, so it looks fine. But `shout` returns nothing, so Python hands back `None`, its value for "nothing".
#
# The next cell fails on purpose, because `None` has no length.

# %% tags=["raises-exception"]
# CORE: this line stops with an error.
print(len(message))

# %% [markdown]
# The repair puts `return` back.

# %%
# CORE: the repaired shout.
def shout(text):
    loud = text.upper()
    return loud

message = greet("ada")
print(message, len(message))

# %% [markdown]
# ### A local name against a global name
#
# This cell has a `total` inside the function and another one outside. Predict both printed lines.

# %%
# CORE: two different names called total.
total = 100

def add_up(numbers):
    total = 0
    for n in numbers:
        total = total + n
    return total

print("returned by the function:", add_up([1, 2, 3]))
print("the global total:        ", total)

# %% [markdown]
# **Notice:** the global `total` is still 100. The other `total` lived in the frame of `add_up`.
#
# Remember section 4. A function cannot move your global name by assigning. But it can **change a list you hand it**, because the parameter is a second name for that list.

# %%
# CORE: a function that changes the caller's list.
def add_marker(items):
    items.append("<end>")

sentence = ["the", "bank"]
add_marker(sentence)
print(sentence)

# %%
# PICTURE: this cell only draws.
draw_names({"sentence": sentence, "items": sentence},
           "While add_marker runs: one list, two names")

# %% [markdown]
# ## 8. A class that keeps two things in step
#
# **Why now:** a language model works with numbers, so each word needs a number. A function forgets its names when it ends. This table must stay.
#
# The number of a word is its **id**. We need two directions: word to id in a dictionary, and id to word in a list. The two must always agree.
#
# First by hand, for `the`. The next free id is the length of the list.

# %%
# CORE: fill both halves by hand.
word_to_id = {}
id_to_word = []
word_to_id["the"] = len(id_to_word)
id_to_word.append("the")
print(word_to_id, id_to_word)

# %% [markdown]
# **A run with a mistake.** For `river` we fill the dictionary and forget the list. Then comes `bank`. Which id does it get?

# %%
# CORE: the line id_to_word.append("river") is missing.
word_to_id["river"] = len(id_to_word)
word_to_id["bank"] = len(id_to_word)
id_to_word.append("bank")
print(word_to_id, id_to_word)

# %% [markdown]
# **Notice:** `river` and `bank` both got id 1. Two words, one id, and no error.
#
# The repair is to do both steps every time. A **class** makes that certain.
#
# A class is a form. An **object** is one filled-in copy of the form. The class keeps the data and the functions that change it in one place.
#
# Before the class, one short way to build a list. It is called a **list comprehension**. `[x * 2 for x in numbers]` means: go through `numbers`, and collect `x * 2` each time.

# %%
# CORE: a list comprehension.
print([x * 2 for x in [1, 2, 3]])

# %% [markdown]
# ### Shorter ways to write it
#
# The list comprehension is one of several short forms. Later weeks use them all the time. Read the long form first.
#
# This is a decision in the long form:
#
# ```python
# if len(w) > 3:
#     size = "long"
# else:
#     size = "short"
# ```
#
# In the short form, the question stands in the middle: this value, if the answer is yes, else that value.

# %%
# CORE: a decision in one line.
for w in ["the", "river"]:
    size = "long" if len(w) > 3 else "short"
    print(w, size)

# %% [markdown]
# The loop of a list comprehension also works in other places. The long form of the first line below is:
#
# ```python
# number = {}
# for i, w in enumerate(["the", "river"]):
#     number[w] = i
# ```
#
# Curly braces with a colon build a dictionary. Without a colon they build a set. A function such as `sum` can take the loop directly.

# %%
# CORE: the loop of a list comprehension, in three other places.
number = {w: i for i, w in enumerate(["the", "river"])}   # builds a dictionary
different = {w for w in words}                            # builds a set
letters = sum(len(w) for w in words)                      # feeds sum, no list needed
print(number)
print(sorted(different))
print(letters)

# %% [markdown]
# **Notice:** 22 letters again, as with `+=`. The short form says the same in one line.
#
# ### The class
#
# Now the class. A function inside a class is a method. The word `self` means "this object", and a name after `self.` is an **attribute**: data that the object keeps.
#
# `__init__`, with two underscores on each side, runs when a new object is made. The test `word not in ...` is true when the key is missing.

# %%
# CORE: the class Vocabulary (one definition, read it with the table below).
class Vocabulary:
    """Gives every word an id: 0, 1, 2, ... in order of first appearance."""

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
# | Line | What it does |
# |---|---|
# | `def __init__(self):` | Gives a new object an empty dictionary and an empty list. |
# | `if word not in ...` | Only a new word is stored, in both halves. |
# | `return self.word_to_id[word]` | Gives the id, for a new word and for a known one. |
# | `def encode` | Turns words into ids, with a loop. |
# | `def decode` | Turns ids back into words, with a list comprehension. |
#
# To make an object, call the class like a function. Then add three words, and `the` once more.

# %%
# CORE: make an object and add words.
vocab = Vocabulary()
print(vocab.add("the"))
print(vocab.add("river"))
print(vocab.add("bank"))
print(vocab.add("the"))

# %%
# PICTURE: this cell only draws.
draw_vocab(vocab, "The two halves agree")

# %% [markdown]
# **Notice:** the second `add("the")` returns 0 again, and nothing is added.
#
# A second object has its own `self`, so it shares no data with the first one.

# %%
# CORE: a second object.
other = Vocabulary()
other.add("bank")
print("id of bank in vocab:", vocab.word_to_id["bank"])
print("id of bank in other:", other.word_to_id["bank"])

# %% [markdown]
# **Notice:** an id means something only with its own vocabulary. Mixing the ids of one model with the table of another gives nonsense.
#
# Now feed a fresh object the whole text.

# %%
# CORE: a vocabulary for the whole text.
vocab = Vocabulary()
for w in tokenize(text):
    vocab.add(w)
print("words in the text: ", len(tokenize(text)))
print("words in the vocab:", len(vocab.id_to_word))
print(vocab.id_to_word[:6])

# %% [markdown]
# Turning words into ids is called **encoding**. The way back is **decoding**.

# %%
# CORE: there and back.
ids = vocab.encode(["the", "river", "bank", "is", "high"])
print("ids:  ", ids)
print("words:", vocab.decode(ids))

# %% [markdown]
# **Notice:** going there and back gives the same words. A **tokenizer** is the part of a language model that turns text into ids. It needs this property, and week 13 tests it on real ones.
#
# ### A word it has never seen
#
# `vocab.encode(["computer"])` would stop with a `KeyError`. One common answer is a special entry that stands for "unknown". We write it as `<unk>`.
#
# `class SafeVocabulary(Vocabulary)` means: everything `Vocabulary` has, plus the changes below. `super().__init__()` runs the original setup first.

# %%
# CORE: a class that extends Vocabulary (one definition).
class SafeVocabulary(Vocabulary):
    def __init__(self):
        super().__init__()
        self.unknown_id = self.add("<unk>")

    def encode(self, words):
        return [self.word_to_id.get(w, self.unknown_id) for w in words]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `super().__init__()` | Makes the empty dictionary and list. |
# | `self.add("<unk>")` | Gives the unknown entry the first id. |
# | `def encode` | Replaces the old `encode`. |
# | `.get(w, self.unknown_id)` | A missing word gets the unknown id. |

# %%
# CORE: try a word that is not in the text.
safe = SafeVocabulary()
for w in tokenize(text):
    safe.add(w)
ids = safe.encode(["the", "computer", "bank"])
print(ids)
print(safe.decode(ids))

# %% [markdown]
# **Notice:** the program no longer stops. The price is that `computer` is lost, because it comes back as `<unk>`. Week 13 builds unknown words from smaller pieces.
#
# ## 9. An error, on purpose
#
# **Why now:** your programs will stop with a message many times a day. The message tells you where to look.
#
# The next cell fails. That is its job. Run it, then read the message **from the bottom up**.

# %% tags=["raises-exception"]
# CORE: this program fails on the second word.
def lookup(w):
    return counts[w]

def report(words):
    for w in words:
        print(w, lookup(w))

counts = {"the": 2}
report(["the", "cat"])

# %% [markdown]
# This message is called a **traceback**. It lists the calls that were running when the program stopped.

# %%
# PICTURE: this cell only draws.
draw_frames([("the last line of the cell", {}),
             ("report", {"words": ["the", "cat"], "w": "cat"}),
             ("lookup", {"w": "cat"})],
            "The calls at the moment of the error", bad=True)

# %% [markdown]
# Read it in this order.
#
# 1. **Bottom line:** `KeyError: 'cat'`. A dictionary has no key `'cat'`.
# 2. **The entry above it:** the failure was in `lookup`, at the line `return counts[w]`.
# 3. **One more up:** `report` called `lookup`.
# 4. **The top entry:** the last line of the cell called `report`.
#
# Jupyter also points an arrow `---->` at the line in each entry. The layout differs a little between versions. The newest call and the reason are always at the bottom.
#
# **Notice:** `the 2` was printed before the error. Everything up to the failing line did run.
#
# | Error | What it usually means |
# |---|---|
# | `NameError` | A name does not exist here. Check the spelling, and run the cells above. |
# | `TypeError` | A value has the wrong type for the operation. |
# | `KeyError` | A dictionary has no such key. |
# | `IndexError` | A list has no such index. |
# | `SyntaxError` | Python cannot read the line. Look for a missing colon, bracket or quote. |
#
# The repair depends on what you want. If a missing word should count as 0, `get` says so.

# %%
# CORE: the repaired lookup.
def lookup(w):
    return counts.get(w, 0)

report(["the", "cat"])

# %% [markdown]
# **Notice:** we changed `lookup` only, and `report` used the new one. Python looks up the name `lookup` at the moment of the call.
#
# Some mistakes give no message at all, as you saw in sections 4 and 5. Then print values on the way. Compare each with what you expected.
#
# ## 10. One chart
#
# **Why now:** a picture shows the shape of the counts faster than a list of numbers.
#
# **matplotlib** is a **library**, a set of ready-made functions, for drawing charts. `import` makes a library available. `as plt` gives it a shorter name.
#
# A list comprehension may use both parts of a pair. With `if` at its end, it collects only the items that pass the test.
#
# First we count the whole text again and take the 12 most common pairs.

# %%
# CORE: the 12 most common words, as two lists.
ranked = sorted(count_words(tokenize(text)).items(), key=get_count, reverse=True)
labels = [word for word, n in ranked[:12]]
heights = [n for word, n in ranked[:12]]
print(labels)
print(heights)

# %% [markdown]
# `plt.subplots` makes an empty chart: `fig` is the whole figure, and `ax` is the drawing area. `figsize` sets the width and height.
#
# `ax.bar` draws one bar for each label, in the color of the code you give. `plt.show` puts the chart on the screen.

# %%
# CORE: draw the bars.
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(labels, heights, color="#17694A")
ax.set_xlabel("word")
ax.set_ylabel("times in the text")
ax.set_title("A few words do most of the work")
plt.show()

# %% [markdown]
# How many words occur only one time?

# %%
# CORE: count the words that occur once.
once = [word for word, n in ranked if n == 1]
print("words that occur exactly once:", len(once), "of", len(ranked))

# %% [markdown]
# **Notice:** `the` towers over the rest, and most different words occur a single time. Larger texts show the same shape. Common words give a model much practice, and rare words give very little.
#
# ## Recap
#
# | You want to | Write | Remember |
# |---|---|---|
# | name a value | `x = 3` | The right side is worked out first. |
# | keep many values | `[ ]` | Indexes start at 0. |
# | find by a key | `{ }` | `get` handles a missing key. |
# | repeat | `for w in words:` | Indented lines run once for each item. |
# | repeat while something is true | `while double < 100:` | `break` leaves the loop. |
# | decide | `if`, `elif` and `else` | `>` and `>=` differ when both sides are equal. |
# | write it shorter | `total += n`, `[len(w) for w in words]`, `"long" if n > 3 else "short"` | The long form means the same. |
# | reuse lines | `def`, `return` | Names inside are local. |
# | keep data together | `class` | Methods keep the two halves in step. |
# | find a mistake | the traceback | Read it from the bottom. |
#
# - `b = a` gives one list a second name. `a.copy()` makes a second list.
# - A function can change a list that you hand to it.
#
# Next: open the practice notebook and write each of these pieces yourself.
