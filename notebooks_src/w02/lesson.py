# %% [markdown]
# # Week 2 · NumPy and thinking in arrays
#
# In week 1 you counted words with a loop. A **loop** does one small step at a time. A real model does billions of additions.
#
# **NumPy** is a Python library for fast work with many numbers. It keeps the numbers in one block, called an **array**. One instruction works on the whole block.
#
# This week has four stops:
#
# 1. A block with a shape
# 2. Pick and sum up
# 3. Combine whole blocks
# 4. Random, but repeatable
#
# One question carries the whole week: **what is the shape?** Before you run a cell, say the shape you expect. Then run it.

# %% [markdown]
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS:` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in every picture**
#
# | Color | Meaning |
# |---|---|
# | Blue | the table you start with |
# | Amber | what you select, and the second array |
# | Green | the result |
# | Rose | a mistake or an error |
# | Teal | a check, such as sums that must be 1 |
#
# **Ideas you need from week 1:** lists, loops, functions, dictionaries, and two names for one list.

# %%
# CORE: load the libraries.
import time
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)   # short decimals when printing

# %% [markdown]
# `import numpy as np` loads NumPy and gives it the short name `np`. `time` reads a clock, and `matplotlib` draws the pictures.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN = "#2747D4", "#C77700", "#17694A"
ROSE, TEAL, GRAY = "#C62F45", "#0B8A94", "#8A92A6"
TINT = {BLUE: "#E3E8FB", AMBER: "#FBEBCF", GREEN: "#DCEFE5",
        ROSE: "#F8DEE3", TEAL: "#D9F0F2", GRAY: "#EEF0F4"}
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})
CW, CH = 0.62, 0.42                       # width and height of one cell, in inches


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (float, np.floating)):
        return f"{round(float(v), 4):g}"
    return str(v)


def cell(ax, x, y, text, color, style="plain"):
    """One cell. style: plain, pick (filled) or pale (a repeated copy)."""
    face = "white" if style == "plain" else TINT[color]
    ax.add_patch(plt.Rectangle((x, y), CW, CH, fc=face, ec=color,
                               lw=2.2 if style == "pick" else 1.2,
                               ls=(0, (3, 2)) if style == "pale" else "-",
                               zorder=3 if style == "pick" else 2))
    ax.text(x + CW / 2, y + CH / 2, text, ha="center", va="center", zorder=4,
            color="#1B2033", fontsize=10)


def panel(values, label="", color=BLUE, rows=None, cols=None, pick=None,
          pale=None, frame=None, right=None, below=None, edge=GREEN):
    """One array to draw. A flat array is drawn as one row."""
    return dict(values=np.atleast_2d(values), label=label, color=color, rows=rows,
                cols=cols, pick=pick, pale=pale, frame=frame, right=right,
                below=below, edge=edge)


def draw(*items, title="", note=None, note_color=GREEN):
    """items: panels and operator signs, from left to right."""
    widths, heights = [], []
    for p in items:
        if isinstance(p, str):
            widths.append(0.45)
            continue
        n_rows, n_cols = p["values"].shape
        w = n_cols * CW + (0.72 if p["rows"] else 0) + (0.85 if p["right"] is not None else 0)
        widths.append(max(w, 0.09 * len(p["label"])))
        heights.append(n_rows * CH + (0.62 if p["below"] is not None else 0))
    body = max(heights)
    total = max(sum(widths) + 0.2 * len(items), 0.11 * len(title),
                0.1 * len(note or ""))
    height = body + 1.25 + (0.35 if note else 0)
    fig = plt.figure(figsize=(total + 0.3, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.15, total + 0.15)
    ax.set_ylim(0, height)
    ax.axis("off")
    top = height - 0.95
    ax.text(total / 2, height - 0.2, title, ha="center", va="center",
            fontweight="bold", fontsize=11.5)
    x = (total - sum(widths) - 0.2 * (len(items) - 1)) / 2
    for p, w in zip(items, widths):
        if isinstance(p, str):
            ax.text(x + w / 2, top - body / 2, p, ha="center", va="center", fontsize=16)
            x += w + 0.2
            continue
        v = p["values"]
        n_rows, n_cols = v.shape
        inner = (0.72 if p["rows"] else 0) + n_cols * CW
        inner += 0.85 if p["right"] is not None else 0
        left = x + (w - inner) / 2 + (0.72 if p["rows"] else 0)
        ax.text(left + n_cols * CW / 2, height - 0.52, p["label"], ha="center",
                color=p["color"], fontweight="bold")
        for r in range(n_rows):
            y = top - (r + 1) * CH
            if p["rows"]:
                ax.text(left - 0.08, y + CH / 2, p["rows"][r], ha="right", va="center")
            for c in range(n_cols):
                color, style = p["color"], "plain"
                if p["pick"] is not None and np.atleast_2d(p["pick"])[r, c]:
                    color, style = AMBER, "pick"
                if p["pale"] is not None and np.atleast_2d(p["pale"])[r, c]:
                    style = "pale"
                cell(ax, left + c * CW, y, fmt(v[r, c]), color, style)
        if p["cols"]:
            for c in range(n_cols):
                ax.text(left + c * CW + CW / 2, top + 0.1, p["cols"][c], ha="center")
        if p["frame"]:
            r0, r1, c0, c1 = p["frame"]
            ax.add_patch(plt.Rectangle((left + c0 * CW, top - r1 * CH), (c1 - c0) * CW,
                                       (r1 - r0) * CH, fill=False, ec=AMBER, lw=4,
                                       zorder=5))
        if p["right"] is not None:
            for r, value in enumerate(np.ravel(p["right"])):
                cell(ax, left + n_cols * CW + 0.22, top - (r + 1) * CH, fmt(value),
                     p["edge"], "pick")
        if p["below"] is not None:
            for c, value in enumerate(np.ravel(p["below"])):
                cell(ax, left + c * CW, top - n_rows * CH - 0.58, fmt(value),
                     p["edge"], "pick")
        x += w + 0.2
    if note:
        ax.text(total / 2, 0.22, note, ha="center", color=note_color, fontweight="bold")
    plt.show()


def draw_shapes(s, t):
    """Two shapes lined up from the right, one pair of sizes at a time."""
    n = max(len(s), len(t))
    a = ["(1)"] * (n - len(s)) + list(s)
    b = ["(1)"] * (n - len(t)) + list(t)
    fits = [p == "(1)" or q == "(1)" or p == q or p == 1 or q == 1 for p, q in zip(a, b)]
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    for i, (p, q, ok) in enumerate(zip(a, b, fits)):
        x = 1.6 + i * 0.9
        for y, v, color in [(1.35, p, BLUE), (0.8, q, AMBER)]:
            cell(ax, x, y, str(v), color, "pale" if v == "(1)" else "pick")
        out = max(1 if p == "(1)" else p, 1 if q == "(1)" else q) if ok else "no"
        cell(ax, x, 0.1, str(out), GREEN if ok else ROSE, "pick")
    for y, name in [(1.56, "first shape"), (1.01, "second shape"), (0.31, "result")]:
        ax.text(1.4, y, name, ha="right", va="center")
    ax.set_xlim(0, max(5.6, 1.6 + n * 0.9))
    ax.set_ylim(0, 2.3)
    ax.axis("off")
    good = all(fits)
    ax.set_title(f"{s} with {t}: " + ("they fit" if good else "they do not fit"),
                 color="black" if good else ROSE)
    plt.show()


def draw_times(sizes, loop_ms, array_ms):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(sizes, loop_ms, "s--", color=AMBER, lw=2, label="Python loop")
    ax.plot(sizes, array_ms, "o-", color=GREEN, lw=2, label="NumPy")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of items")
    ax.set_ylabel("milliseconds")
    ax.set_title("Each grid step is ten times more")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.show()


def draw_word_counts(words_, counts_):
    order = np.argsort(counts_)[::-1]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(range(len(order)), counts_[order], color=BLUE)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(words_[order], rotation=90)
    ax.set_ylabel("count")
    ax.set_title("How often each word occurs in the four sentences")
    plt.tight_layout()
    plt.show()


def draw_pairs(table, words_):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#F3F5FD", BLUE])
    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    image = ax.imshow(table, cmap=cmap)
    ax.set_xticks(range(len(words_)))
    ax.set_xticklabels(words_, rotation=90, fontsize=8)
    ax.set_yticks(range(len(words_)))
    ax.set_yticklabels(words_, fontsize=8)
    row = list(words_).index("the")
    ax.add_patch(plt.Rectangle((-0.5, row - 0.5), len(words_), 1, fill=False,
                               ec=AMBER, lw=2))
    ax.set_xlabel("next word")
    ax.set_ylabel("this word")
    ax.set_title("Pairs of words (the row of 'the' is framed)")
    fig.colorbar(image, ax=ax, shrink=0.6, label="times seen")
    plt.tight_layout()
    plt.show()


def draw_draws(samples, names):
    fig, axes = plt.subplots(1, len(samples), figsize=(3.6 * len(samples), 3.0))
    edges = np.linspace(-4, 4, 17)
    for ax, x, name in zip(axes, samples, names):
        ax.hist(x, bins=edges, weights=np.ones(len(x)) / len(x), color=BLUE,
                edgecolor="white")
        ax.axvline(x.mean(), color=TEAL, lw=2.5)
        ax.set_ylim(0, 0.36)
        ax.set_title(f"{name}\naverage {x.mean():.3f} (teal line)", fontsize=10.5)
        ax.set_xlabel("value")
    axes[0].set_ylabel("share of the draws")
    plt.tight_layout()
    plt.show()


def draw_luck(score_a, score_b):
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    edges = np.arange(0.5, 0.92, 0.02) - 0.005
    ax.hist(score_a, bins=edges, color=TINT[BLUE], edgecolor=BLUE,
            label="A (true rate 0.70)")
    ax.hist(score_b, bins=edges, histtype="step", color=AMBER, lw=2.2, hatch="//",
            label="B (true rate 0.73)")
    ax.set_xlabel("score on one test")
    ax.set_ylabel("number of tests")
    ax.set_title("The scores of A and B overlap")
    ax.legend()
    plt.show()


def draw_counts(counts, texts, words):
    draw(panel(counts, "counts", rows=texts, cols=words),
         title="Rows are texts, columns are words")


def draw_reshape(counts, tall, taller):
    draw(panel(counts, "(3, 4)"), "→", panel(tall, "(4, 3)", GREEN), "→",
         panel(taller, "(6, 2)", GREEN), title="The numbers flow in reading order")


def draw_two_tables(block, name1, name2, title):
    draw(panel(block[0], name1), panel(block[1], name2), title=title)


def draw_block(counts, texts, words):
    pick = np.zeros(counts.shape, dtype=bool)
    pick[0:2, 1:3] = True
    draw(panel(counts, "counts", rows=texts, cols=words, pick=pick), "→",
         panel(counts[0:2, 1:3], "(2, 2)", GREEN), title="counts[0:2, 1:3]")


def draw_step(a, part):
    pick = np.zeros(a.shape, dtype=bool)
    pick[1:5:2, 2:7] = True
    draw(panel(a, "a", pick=pick), "→", panel(part, "(2, 5)", GREEN),
         title="a[1:5:2, 2:7]")


def draw_mask(a, big):
    draw(panel(a, "a, with the mask a > 34", pick=big),
         title="A mask selects by a question")
    draw(panel(a[big], "a[a > 34], shape (19,)", GREEN),
         title="The selected items, in one flat row")


def draw_used(counts, texts, words, used):
    draw(panel(counts, "counts", rows=texts, cols=words,
               pick=np.array([used, used, used])), "→",
         panel(counts[:, used], "(3, 3)", GREEN, cols=list(np.array(words)[used])),
         title="The columns of the words in the report")


def draw_window(table, texts, words):
    draw(panel(table, "table", rows=texts, cols=words, frame=(0, 1, 0, 4)),
         title="row is the amber frame: the same four cells", note_color=ROSE,
         note="mistake: writing into row also writes into table")


def draw_copy(table, row, texts, words):
    draw(panel(table, "table", rows=texts, cols=words),
         panel(row, "row, a copy", AMBER), title="With .copy(), the table keeps its 6")


def draw_edges(counts, texts, words):
    draw(panel(counts, "counts", rows=texts, cols=words,
               right=counts.sum(axis=1), below=counts.sum(axis=0)),
         title="Row totals at the right, column totals below")


def draw_products(times, letters, words):
    draw(panel(times, "times", cols=words), "×",
         panel(letters, "letters", AMBER, cols=words), "=",
         panel(times * letters, "products", GREEN, cols=words),
         title="Multiply item by item, then add")


def draw_long(a, b):
    draw(panel(np.round(a[:6], 2), "a, first 6 of a million"),
         panel(np.round(b[:6], 2), "b, first 6 of a million", AMBER),
         title="The two long arrays (shown with 2 decimals)")


def draw_add_row(a):
    row = np.array([100, 200, 300, 400])
    repeated = np.array([[False] * 4, [True] * 4, [True] * 4])
    draw(panel(a, "a (3, 4)"), "+",
         panel(np.array([row] * 3), "row (4,)", AMBER, pale=repeated), "=",
         panel(a + row, "(3, 4)", GREEN),
         title="The row is used three times (dashed: repeated)")


def draw_add_column(a):
    col = np.array([[100], [200], [300]])
    again = np.array([[False, True, True, True]] * 3)
    draw(panel(a, "a (3, 4)"), "+",
         panel(np.hstack([col] * 4), "column (3, 1)", AMBER, pale=again), "=",
         panel(a + col, "(3, 4)", GREEN), title="Repaired: the column is used four times")


def draw_both(tens, ones):
    draw(panel(tens, "(3, 1)"), "+", panel(ones, "(1, 4)", AMBER), "=",
         panel(tens + ones, "(3, 4)", GREEN), title="Both stretch, and a table appears")


def draw_totals(counts, texts, words):
    draw(panel(counts, "counts (3, 4)", rows=texts, cols=words), "÷",
         panel(counts.sum(axis=1, keepdims=True), "totals (3, 1)", AMBER),
         title="Each row has its own total, in a column")


def draw_flat(four, names, words):
    draw(panel(four, "four (4, 4)", rows=names, cols=words,
               below=four.sum(axis=1), edge=ROSE),
         title="The totals as a flat row (4,) stand under the columns",
         note="4 meets 4, so NumPy sees no problem", note_color=ROSE)


def draw_wrong(wrong, names, words):
    draw(panel(wrong, "wrong shares", ROSE, rows=names, cols=words,
               right=wrong.sum(axis=1), edge=TEAL),
         title="Wrong: each column was divided by one total",
         note="the teal row sums are not 1", note_color=ROSE)


def draw_right(right, names, words):
    draw(panel(right, "right shares", GREEN, rows=names, cols=words,
               right=right.sum(axis=1), edge=TEAL),
         title="Repaired: every row sums to 1")


def draw_answers(answers_a, answers_b):
    a, b = answers_a[:4, :6], answers_b[:4, :6]
    draw(panel(a, "A: first 4 tests, 6 questions", pick=a),
         panel(b, "B: first 4 tests, 6 questions", pick=b),
         title="One row per test (amber: answered right)")


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. A block with a shape
#
# **Why now:** week 1 counted the words of one text. Now there are three texts, and the counts form a table.
#
# Each **row** is one text. Each **column** is one word.

# %%
# CORE: three texts, four words, one table.
texts = ["letter", "report", "story"]
words = ["the", "river", "bank", "loan"]

counts = np.array([[ 6, 3, 1, 0],         # letter
                   [ 4, 0, 3, 3],         # report
                   [10, 4, 2, 0]])        # story
print(counts)

# %% [markdown]
# `np.array` takes a list of rows and builds one array. Here is the same table with its names.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_counts(counts, texts, words)

# %%
# CORE: ask the array about itself.
print("shape:", counts.shape)             # rows first, then columns
print("axes: ", counts.ndim)
print("items:", counts.size)
print("dtype:", counts.dtype)

# %% [markdown]
# | Word | Meaning | Here |
# |---|---|---|
# | **shape** | how many items there are in each direction | 3 rows, 4 columns |
# | **axis** | one direction. Axis 0 goes from text to text. Axis 1 goes from word to word. | 2 axes |
# | **dtype** | the type of the numbers. An array holds one type only. | `int64`, whole numbers |
#
# An array with one axis has a shape such as `(4,)`. The comma shows that it is a group with one item.

# %%
# CORE: one row has one axis.
print(counts[0], counts[0].shape)         # (4,)

# %% [markdown]
# ### The same numbers in another shape
#
# `np.zeros` makes a table of zeros. `np.arange(12)` makes the numbers from 0 to 11.

# %%
# CORE: quick ways to make an array.
print(np.zeros((2, 3)))                   # (2, 3)
print(np.arange(12))                      # (12,)
print(np.arange(12).reshape(3, 4))        # (3, 4)

# %% [markdown]
# `reshape` keeps the numbers and changes the shape. Rows times columns must still give the number of items.
#
# `counts` has 12 numbers. Which shapes with more rows than columns can hold them? Think, then run.

# %%
# CORE: the 12 numbers of counts, in two other shapes.
tall = counts.reshape(4, 3)               # (4, 3)
taller = counts.reshape(6, 2)             # (6, 2)
print(tall)
print(taller)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_reshape(counts, tall, taller)

# %% [markdown]
# ### A third axis
#
# Put two tables one behind the other, and you have three axes. The shape `(2, 3, 4)` reads as 2 tables, of 3 rows, of 4 numbers.

# %%
# CORE: two tables in one array.
two = np.arange(24).reshape(2, 3, 4)      # (2, 3, 4)
print("shape:", two.shape, "  items:", two.size)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_tables(two, "two[0]", "two[1]",
                "Shape (2, 3, 4): two tables of 3 rows and 4 columns")

# %% [markdown]
# Inside a language model, one block can have the shape `(32, 128, 512)`. That means 32 texts, 128 tokens in each, and 512 numbers for each token. A **token** is a small piece of text, such as a word.

# %%
# CORE: how many numbers, and how many bytes?
n_numbers = 32 * 128 * 512
print(f"{n_numbers:,} numbers")
print(f"{n_numbers * 4:,} bytes, with 4 bytes for each number")

# %% [markdown]
# In an f-string, `:,` puts commas into a long number. A **byte** is the basic unit of computer memory. So one block takes about 8.4 megabytes.
#
# ### The dtype matters
#
# The next array holds whole numbers. We store 6.9 in it. What is there afterwards: 6.9, 7, 6, or an error?

# %%
# CORE: a decimal goes into an array of whole numbers.
a = np.array([1, 2, 3])                   # (3,) whole numbers
a[0] = 6.9
print(a, a.dtype)

# %% [markdown]
# **Notice:** the `.9` disappeared without any message. If you will store decimals, start with decimals.

# %%
# CORE: the same, starting with decimals.
b = np.array([1.0, 2.0, 3.0])             # (3,) decimals
b[0] = 6.9
print(b, b.dtype)

# %% [markdown]
# | dtype | Bytes for one number | What it holds |
# |---|---|---|
# | `int64` | 8 | whole numbers |
# | `float64` | 8 | decimals, about 16 digits |
# | `float32` | 4 | decimals, about 7 digits |
#
# Memory is the number of items times the bytes for one item. `nbytes` gives it.

# %%
# CORE: a million numbers in two dtypes.
million = np.ones(1_000_000)              # (1000000,) float64
print("float64:", million.nbytes, "bytes")
print("float32:", million.astype(np.float32).nbytes, "bytes")

# %% [markdown]
# `astype` makes a new array with another dtype. Fewer bytes also means fewer digits.

# %%
# CORE: one third, with 20 digits shown.
print("float64:", f"{np.float64(1) / 3:.20f}")
print("float32:", f"{np.float32(1) / 3:.20f}")

# %% [markdown]
# **Notice:** `float32` is wrong from the eighth digit on. Models are usually stored with 4 bytes per number or fewer.
#
# **Keep:** the shape says how many items an array has in each direction. Rows come first. An array holds one type only.
#
# ## 2. Pick the part you need
#
# **Why now:** a table is useful only if you can take out the part you need.
#
# An **index** is a position, counted from 0. A **slice** `start:stop` is a range. It starts at `start` and ends before `stop`.

# %%
# CORE: one item, one row, one column.
print(counts[0, 1])                       # ()    "river" in the letter
print(counts[0], counts[0].shape)         # (4,)  the first row
print(counts[:, 1], counts[:, 1].shape)   # (3,)  the second column

# %% [markdown]
# A `:` alone means "everything on this axis". Now a block with two rows and two columns.

# %%
# CORE: a block of the table.
print(counts[0:2, 1:3])                   # (2, 2)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_block(counts, texts, words)

# %% [markdown]
# A single number removes its axis. A slice keeps the axis, even with one row. Compare the two shapes.

# %%
# CORE: the same row, with and without its axis.
print(counts[0].shape)                    # (4,)
print(counts[0:1].shape)                  # (1, 4)

# %% [markdown]
# ### A table whose numbers spell their place
#
# The next table has 6 rows and 8 columns. The number 25 is in row 2, column 5.
#
# The code builds one list for each row `r`, with one number for each column `c`.

# %%
# CORE: build the table of places.
a = np.array([[10 * r + c for c in range(8)] for r in range(6)])   # (6, 8)
print(a)

# %%
# CORE: an item, a row, and rows 1 to 3.
print(a[2, 5])                            # ()
print(a[2, :])                            # (8,)
print(a[1:4, :])                          # (3, 8)

# %% [markdown]
# **Notice:** `1:4` gives rows 1, 2 and 3. It stops before 4.
#
# A slice can have a third number, the **step**. `1:5:2` means from 1, before 5, every second one. Predict the shape of the next result.

# %%
# CORE: two rows and five columns.
part = a[1:5:2, 2:7]                      # (2, 5)
print(part, part.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_step(a, part)

# %% [markdown]
# ### Select by a question
#
# `a > 34` asks the question for every item. The answer is an array of `True` and `False`, called a **mask**.

# %%
# CORE: the mask, and the items where it is True.
big = a > 34                              # (6, 8) True or False
print(a[big])
print(a[big].shape, big.sum())            # True counts as 1

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_mask(a, big)

# %% [markdown]
# **Notice:** the result has one axis. NumPy cannot keep a table shape, because the `True` cells need not form a block.
#
# Three signs join or turn questions. Each question needs its own brackets.
#
# | Sign | The answer is `True` when |
# |---|---|
# | `(a > 34) & (a < 50)` | both answers are `True` |
# | `(a < 10) \| (a > 50)` | at least one answer is `True` |
# | `~(a > 34)` | the answer was `False`: the sign turns it around |

# %%
# CORE: two questions at once, and one turned around.
print(a[(a > 34) & (a < 50)])
print(a[~(a > 9)])                        # the items that are not above 9

# %% [markdown]
#
# A slice can also select nothing. Here the stop is smaller than the start.

# %%
# CORE: an empty result is not an error.
empty = a[4:2, :]                         # (0, 8)
print(empty, empty.shape)

# %% [markdown]
# Can you take out the four corners, 0, 7, 50 and 57? A step can jump from one edge to the other.

# %%
# CORE: the four corners.
print(a[0:6:5, 0:8:7])                    # (2, 2)

# %% [markdown]
# ### A mask can select whole columns
#
# Which words occur in the report at all? First make a mask from the report's row.

# %%
# CORE: a mask from one row, used on the columns.
used = counts[1] > 0                      # (4,)
print(used)
print(np.array(words)[used])              # (3,)
print(counts[:, used])                    # (3, 3) the same columns for every text

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_used(counts, texts, words, used)

# %% [markdown]
# ### A slice is a window
#
# A slice copies no numbers. It is a **window** onto the same numbers, as two names for one list in week 1.
#
# We want to try something on the letter's row and keep the table as it is. The next cell has one mistake. We use a practice table, so that `counts` stays safe. What will it print?

# %%
# CORE: the mistake. The row is a window.
table = counts.copy()                     # (3, 4) a practice table
row = table[0]                            # mistake: .copy() is missing
row[0] = 99
print(table[0, 0])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_window(table, texts, words)

# %% [markdown]
# **Notice:** the table changed from 6 to 99, and there was no error. `.copy()` makes new numbers. Now the repaired version.

# %%
# CORE: repaired. The row has cells of its own.
table = counts.copy()                     # (3, 4)
row = table[0].copy()                     # (4,) four new numbers
row[0] = 99
print(table[0, 0])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_copy(table, row, texts, words)

# %% [markdown]
# Is every selection a window? Here are four ways to get `p`. After each one we run `p[0] = 99`. Guess which two leave the table as it was.

# %%
# CORE: a function that writes into p and compares.
def changes_table(select):
    table = counts.copy()
    p = select(table)                     # a part of the table
    p[0] = 99
    return not np.array_equal(table, counts)

# %% [markdown]
# `select` is a function that picks a part. `np.array_equal` is `True` when two arrays hold the same numbers. `lambda t: t[1]` is a short function without a name: it takes `t` and gives `t[1]`.

# %%
# CORE: try the four selections.
print("t[1]         ", changes_table(lambda t: t[1]))
print("t[:, 2]      ", changes_table(lambda t: t[:, 2]))
print("t[t > 3]     ", changes_table(lambda t: t[t > 3]))
print("t[2].copy()  ", changes_table(lambda t: t[2].copy()))

# %% [markdown]
# **Notice:** plain slices and indexes are windows. A mask always makes a copy, and so does `.copy()`.
#
# **Keep:** a slice starts at the start and ends before the stop. It is a window onto the same numbers. `.copy()` makes new ones.
#
# ## 3. Sum up along an axis
#
# **Why now:** often you do not want a part. You want a summary: a total for each text, or for each word.
#
# Add up each row of `counts`. Then add up each column. How many totals do you get each time?

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_edges(counts, texts, words)

# %%
# CORE: three sums.
print(counts.sum(axis=1))                 # (3,) one for each text
print(counts.sum(axis=0))                 # (4,) one for each word
print(counts.sum())                       # ()   everything

# %% [markdown]
# The shape of `counts` is `(3, 4)`. With `axis=1` the 4 disappears, and `(3,)` stays. With `axis=0` the 3 disappears.
#
# **Keep:** the axis you name is the axis that disappears.
#
# `keepdims=True` keeps that axis with size 1. The totals then stand as a column.

# %%
# CORE: keep the axis as a 1.
column = counts.sum(axis=1, keepdims=True)
print(column)
print(column.shape)                       # (3, 1)

# %% [markdown]
# `max` and `mean` follow the same rule. The **mean** is the average: the sum divided by the number of items.

# %%
# CORE: the largest count and the mean count of each text.
print(counts.max(axis=1))                 # (3,)
print(counts.mean(axis=1))                # (3,)

# %% [markdown]
# Now a task. Make a result of shape `(1, 4)` that starts with 10. Which function, which axis, and keep the axis or not?

# %%
# CORE: the answer to the task.
top = counts.max(axis=0, keepdims=True)   # (1, 4)
print(top, top.shape)

# %% [markdown]
# ### The most common word of each text
#
# `argmax` gives the **position** of the largest value, not the value. A model that guesses the next word gives one score per word. `argmax` finds its favorite.

# %%
# CORE: positions of the largest counts.
best = counts.argmax(axis=1)              # (3,) positions 0 to 3
totals = counts.sum(axis=1)               # (3,)
print(best)

# %% [markdown]
# `zip` walks through several collections side by side: each round takes one item from every one of them. `{t:>6}` puts the name at the right end of six places. `!r` prints the word with its quotes.

# %%
# CORE: one line of report for each text.
for t, total, i in zip(texts, totals, best):
    print(f"{t:>6}: {total} counted words, most common is {words[i]!r}")

# %% [markdown]
# ### Three axes
#
# This block is a small model of text inside a model. It holds 2 texts, 5 tokens each, and 3 numbers per token.

# %%
# CORE: a block with three axes.
block = np.arange(30).reshape(2, 5, 3)    # (2, 5, 3)
print(block.shape)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_tables(block, "text 0", "text 1",
                "Shape (2, 5, 3): texts, tokens, numbers")

# %% [markdown]
# Say both shapes before you run the next cell.

# %%
# CORE: the same rule with three axes.
print(block.mean(axis=1).shape)           # (2, 3) one group of 3 per text
print(block.max(axis=2).shape)            # (2, 5) one number per token

# %% [markdown]
# ## 4. Whole blocks at once
#
# **Why now:** you summed a table with one line. Can every calculation be written like this, and is it worth it?
#
# The letter has "the" 6 times, "river" 3 times, "bank" once and "loan" never. The words have 3, 5, 4 and 4 letters. How many letters is that?

# %%
# CORE: the two rows of numbers.
times = np.array([6, 3, 1, 0])            # (4,) how often
letters = np.array([3, 5, 4, 4])          # (4,) letters in each word

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_products(times, letters, words)

# %%
# CORE: with a loop.
total = 0
for i in range(len(times)):
    total = total + times[i] * letters[i]
print(total)

# %%
# CORE: with arrays.
print((times * letters).sum())            # (4,) products, then one number

# %% [markdown]
# `times * letters` multiplies item by item and gives a new array. Writing one operation for a whole array is called **vectorization**.
#
# Both versions do the same 4 multiplications. The difference is the preparation around them.
#
# | | Loop | Array |
# |---|---|---|
# | Find the type of the numbers | once for each item | once |
# | Choose the operation | once for each item | once |
# | Make a new Python object for the result | once for each item | one array for all |
# | Multiplications | one for each item | one for each item |
#
# ### The race
#
# Now do the same with a million items. `rng.random` makes random numbers from 0 to 1. Section 8 explains `rng`.

# %%
# CORE: two long arrays.
rng = np.random.default_rng(0)
a = rng.random(1_000_000)                 # (1000000,)
b = rng.random(1_000_000)                 # (1000000,)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_long(a, b)

# %%
# CORE: time the Python loop.
start = time.perf_counter()
total = 0.0
for i in range(len(a)):
    total = total + a[i] * b[i]
loop_time = time.perf_counter() - start
print(f"loop:  {total:.4f}   {loop_time * 1000:8.2f} ms")

# %% [markdown]
# `time.perf_counter()` reads a precise clock. The time used is the second reading minus the first. `ms` means milliseconds, thousandths of a second.

# %%
# CORE: time the array version.
start = time.perf_counter()
total_np = (a * b).sum()                  # one number
array_time = time.perf_counter() - start
print(f"array: {total_np:.4f}   {array_time * 1000:8.2f} ms")
print(f"the array version is about {loop_time / array_time:.0f} times faster")

# %% [markdown]
# **Notice:** the two sums agree, and the two times do not. Your times differ from other computers. They also change a little from run to run.
#
# ### Small arrays and big arrays
#
# Is the gap the same for 10 items? Guess first. We time each size five times and keep the fastest. Other programs can only slow a run down.

# %%
# CORE: a timer that keeps the fastest of several runs.
def fastest(f, repeats=5):
    """Run f several times and return the shortest time in seconds."""
    found = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        found.append(time.perf_counter() - start)
    return min(found)

# %% [markdown]
# `f` is the job to time. `f()` runs it. `_` is a name for a value that we do not use.

# %%
# CORE: the loop as a function.
def with_loop(a, b):
    total = 0.0
    for i in range(len(a)):
        total = total + a[i] * b[i]
    return total

# %% [markdown]
# This is the loop from above, ready to run on arrays of any size.

# %%
# CORE: measure six sizes.
sizes = [10, 100, 1000, 10_000, 100_000, 1_000_000]
loop_ms, array_ms = [], []
for n in sizes:
    x, y = a[:n], b[:n]                   # (n,) windows onto a and b
    loop_ms.append(fastest(lambda: with_loop(x, y)) * 1000)
    array_ms.append(fastest(lambda: (x * y).sum()) * 1000)
    print(f"{n:>9,}: loop {loop_ms[-1]:9.4f} ms   array {array_ms[-1]:7.4f} ms")

# %% [markdown]
# `a[:n]` is the first `n` items. `lambda:` makes a function with no inputs, so that `fastest` can run it later. `[-1]` is the last item of a list. Python ignores the `_` in `10_000`: it only helps the eye.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_times(sizes, loop_ms, array_ms)

# %% [markdown]
# **Compare the two lines.** Both axes are stretched, so that each grid step means ten times more. The loop's time grows with the size from the start.
#
# NumPy's line is much flatter for small arrays. There most of the time goes into starting the operation. So give NumPy big blocks, not many tiny ones.
#
# **Keep:** an array operation does the same arithmetic as the loop. It is faster because the preparation is done once.
#
# ## 5. Two shapes that differ
#
# **Why now:** so far both arrays had the same shape. What if they do not?
#
# Here `a` is a table with 3 rows and 4 columns. First we add one number to it.

# %%
# CORE: a table plus one number.
a = np.array([[10, 11, 12, 13],
              [20, 21, 22, 23],
              [30, 31, 32, 33]])          # (3, 4)
print(a + 100)                            # (3, 4)

# %% [markdown]
# Every cell got the 100. NumPy stretches the smaller array to fit the larger one. This is called **broadcasting**.
#
# Now add a row of four numbers, one for each column.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_add_row(a)

# %%
# CORE: a table plus a row.
row = np.array([100, 200, 300, 400])      # (4,)
print(a + row)                            # (3, 4) + (4,) gives (3, 4)

# %% [markdown]
# No numbers were copied in memory. NumPy only reads the row again for each line of the table.
#
# The rule has two steps:
#
# 1. Line up the two shapes from the right. Put 1s on the left of the shorter one.
# 2. In each pair, the sizes must be equal, or one of them must be 1.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_shapes((3, 4), (4,))

# %% [markdown]
# Now one number for each row: `[100, 200, 300]`, shape `(3,)`. Does `a + b` work? Decide, then look.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_shapes((3, 4), (3,))

# %%
# CORE: the mistake, and NumPy's own message.
per_row = np.array([100, 200, 300])       # (3,)
try:
    a + per_row
except ValueError as e:
    print("ValueError:", e)

# %% [markdown]
# `try` runs the lines under it. If a `ValueError` happens, the `except` part prints it, and the notebook goes on.
#
# **Notice:** 4 meets 3. NumPy lines up from the right. It cannot know that you meant rows. The repair is a column, shape `(3, 1)`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_add_column(a)

# %%
# CORE: repaired. The same three numbers as a column.
col = np.array([[100],
                [200],
                [300]])                   # (3, 1)
print(a + col)                            # (3, 4) + (3, 1) gives (3, 4)

# %% [markdown]
# Both arrays can stretch at the same time. Take a column of 3 and a row of 4.

# %%
# CORE: a column plus a row.
tens = np.array([[10], [20], [30]])       # (3, 1)
ones = np.array([[1, 2, 3, 4]])           # (1, 4)
print(tens + ones)                        # (3, 4)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_both(tens, ones)

# %% [markdown]
# ### The rule as a function
#
# This function gives the result's shape, or `None` if the shapes do not fit. `None` is Python's word for "nothing".

# %%
# CORE: the broadcasting rule.
def broadcast_shape(s, t):
    n = max(len(s), len(t))
    s = (1,) * (n - len(s)) + s           # put 1s on the left
    t = (1,) * (n - len(t)) + t
    out = []
    for p, q in zip(s, t):                # one pair of sizes at a time
        if p != q and p != 1 and q != 1:
            return None
        out.append(q if p == 1 else p)    # the size that is not 1
    return tuple(out)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `n = max(len(s), len(t))` | The number of axes of the longer shape. |
# | `(1,) * (n - len(s)) + s` | Joins enough 1s in front of the shorter shape. |
# | `for p, q in zip(s, t):` | Takes one pair of sizes at a time. |
# | `return None` | The pair is not equal and has no 1. |
# | `out.append(...)` | The result takes the size that is not 1. |
# | `tuple(out)` | Turns the list into a shape. |

# %%
# CORE: six pairs of shapes. Guess each result first.
pairs = [((3, 4), (4,)), ((3, 4), (3, 1)), ((3, 1), (1, 4)),
         ((3, 4), ()), ((3, 4), (3,)), ((32, 128, 512), (512,))]
for s, t in pairs:
    print(f"{str(s):>15} with {str(t):<8} -> {broadcast_shape(s, t)}")

# %% [markdown]
# **Notice:** only the fifth pair fails. `()` is the shape of a single number, which fits every shape.
#
# **Keep:** line up two shapes from the right. Each pair of sizes must be equal, or one of them must be 1.
#
# ## 6. Each row sums to 1
#
# **Why now:** a long text has large counts. To compare texts fairly, each row must be divided by its own total.
#
# "The" occurs 10 times in the story and 6 times in the letter. But the story has 16 counted words, and the letter 10. A **share** is a count divided by the total of its row. Making each row sum to 1 is called **normalizing**.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_totals(counts, texts, words)

# %%
# CORE: divide each row by its total.
totals = counts.sum(axis=1, keepdims=True)    # (3, 1)
shares = counts / totals                      # (3, 4) / (3, 1)
print(shares)
print("row sums:", shares.sum(axis=1))        # (3,) the check

# %% [markdown]
# **Notice:** "the" is 0.6 of the letter and 0.625 of the story. The last line is the check: every row sums to 1.
#
# What if `keepdims=True` is missing? The totals are then a flat row of shape `(3,)`. With three texts and four words, NumPy stops.

# %%
# CORE: the lucky case. The mistake is an error.
flat = counts.sum(axis=1)                     # (3,)
try:
    counts / flat                             # (3, 4) / (3,)
except ValueError as e:
    print("ValueError:", e)

# %% [markdown]
# ### The silent bug
#
# Now a fourth text comes in, a poem. The table has 4 rows and 4 columns.

# %%
# CORE: four texts, four words.
four_texts = ["letter", "report", "story", "poem"]
four = np.array([[ 6, 3, 1, 0],
                 [ 4, 0, 3, 3],
                 [10, 4, 2, 0],
                 [ 2, 0, 1, 1]])              # (4, 4)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_flat(four, four_texts, words)

# %% [markdown]
# The poem has "the" 2 times. What will NumPy divide this 2 by: its own total, 4, or something else?

# %%
# CORE: the mistake. keepdims is missing.
totals = four.sum(axis=1)                     # (4,) mistake
wrong = four / totals                         # (4, 4) / (4,)
print(wrong)

# %%
# CORE: the check finds the mistake.
print("row sums:", wrong.sum(axis=1))         # (4,) should all be 1

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_wrong(wrong, four_texts, words)

# %% [markdown]
# **Notice:** there was no error. The column "the" was divided by 10, "river" by 10, "bank" by 16 and "loan" by 4. The poem got 0.2 for "the", but 2 of its 4 words are "the".

# %%
# CORE: repaired, with keepdims.
totals = four.sum(axis=1, keepdims=True)      # (4, 1)
right = four / totals                         # (4, 4) / (4, 1)
print(right)
print("row sums:", right.sum(axis=1))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_right(right, four_texts, words)

# %% [markdown]
# **Keep:** to divide each row by its own total, the totals must be a column. Use `keepdims=True`. Then check that every row sums to 1.
#
# Week 5 uses a step called **softmax**, which also ends by making rows sum to 1.
#
# ## 7. Week 1's word counter, with arrays
#
# **Why now:** you can now pick, sum and normalize whole blocks. These are enough to rebuild week 1 without a loop over the words.
#
# A **vocabulary** is the list of different words. Each word gets a number, its **id**, as in week 1.

# %%
# CORE: four sentences, cut into words.
text = """
The river runs past the town, and the old bank stands by the river.
In spring the river is high. The bank keeps its money in a stone room,
and the room is dry. The people of the town walk by the river in the evening.
They say the river gives and the river takes, and the bank does the same.
"""
clean = text.lower().replace(",", "").replace(".", "")
tokens = np.array(clean.split())              # one word per item

# %% [markdown]
# `lower` makes all letters small, and `replace` removes commas and periods. `split` cuts the text at the spaces.
#
# `np.unique` gives the sorted different words. With `return_inverse=True` it also gives the id of every word.

# %%
# CORE: the vocabulary and the ids.
vocab, ids = np.unique(tokens, return_inverse=True)
print(tokens.shape, vocab.shape, ids.shape)
print(tokens[:5])                             # (5,) words
print(ids[:5])                                # (5,) their ids
print(vocab[ids[:5]])                         # (5,) and back again

# %% [markdown]
# Look at the last line again. `vocab[ids]` uses an **array of positions** as the index. It gets one item for each position. In week 14 a model turns token ids into groups of numbers this way.
#
# `np.bincount(ids)` counts how often each id occurs.

# %%
# CORE: count each word.
n = np.bincount(ids)                          # (V,) one count per word
print(n.shape, n.sum())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_word_counts(vocab, n)

# %% [markdown]
# `np.argsort` gives the positions that would sort an array from small to large. `[::-1]` reverses the order: it is a slice with step −1.

# %%
# CORE: the four most common words.
order = np.argsort(n)[::-1]                   # (V,) largest count first
for i in order[:4]:
    print(f"{vocab[i]:>6}  {n[i]}")

# %% [markdown]
# **Notice:** the counts are 15, 6, 4 and 3. These are the counts of week 1. Several words are tied at 3.
#
# ### A table of pairs
#
# Now one step toward week 12. Row `i`, column `j` counts how often word `j` came directly after word `i`.

# %%
# CORE: this word and the next word.
first = ids[:-1]                              # all but the last
second = ids[1:]                              # all but the first
print(vocab[first[:4]])
print(vocab[second[:4]])

# %% [markdown]
# **Notice:** read the two lines downward, and you see the pairs. Shifting a text by one against itself is how training examples are made.

# %%
# CORE: count every pair.
V = len(vocab)
pair_counts = np.zeros((V, V))                # (V, V)
np.add.at(pair_counts, (first, second), 1)    # add 1 at (this, next)
print(pair_counts.shape, int(pair_counts.sum()))

# %% [markdown]
# `np.add.at` adds 1 at each listed place. A place that is listed twice gets 2.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_pairs(pair_counts, vocab)

# %%
# CORE: the shares of the words after "the".
the = np.where(vocab == "the")[0][0]          # the id of "the"
row = pair_counts[the] / pair_counts[the].sum()    # (V,) sums to 1
for j in np.argsort(row)[::-1][:4]:
    print(f"after 'the' comes {vocab[j]:>6}: {row[j]:.0%}")

# %% [markdown]
# `np.where` gives the positions where a mask is `True`, and `[0][0]` takes the first one. `:.0%` prints a share as a percentage.
#
# You now have a tiny model of language. For a given word, it has a row of shares that sums to 1.
#
# ## 8. Random, but repeatable
#
# **Why now:** models start from random numbers. An experiment that gives a new answer each time teaches nothing.
#
# A **generator** is an object that makes random numbers. The **seed** is its start number. The same seed gives the same numbers.

# %%
# CORE: two equal seeds and one other seed.
print(np.random.default_rng(seed=0).integers(0, 10, size=8))   # (8,)
print(np.random.default_rng(seed=0).integers(0, 10, size=8))
print(np.random.default_rng(seed=1).integers(0, 10, size=8))

# %% [markdown]
# `integers(0, 10, size=8)` gives 8 whole numbers from 0 to 9. As in a slice, the upper end is left out.
#
# One generator moves on each time you use it. Predict: are the next two lines equal?

# %%
# CORE: one generator, used twice.
rng = np.random.default_rng(seed=0)
print(rng.integers(0, 10, size=3))            # (3,)
print(rng.integers(0, 10, size=3))            # (3,) new numbers

# %% [markdown]
# **Notice:** the two lines differ. Run the whole cell again, and both lines repeat, because the generator is created again.
#
# ### A small sample can mislead
#
# `rng.normal` draws from the **normal distribution**. Its values are mostly near 0, and large values are rare. Week 5 returns to it.

# %%
# CORE: 20 draws and 5,000 draws, with two seeds.
few0 = np.random.default_rng(0).normal(size=20)       # (20,)
few1 = np.random.default_rng(1).normal(size=20)
many = np.random.default_rng(0).normal(size=5000)     # (5000,)
print(f"averages: {few0.mean():.3f}  {few1.mean():.3f}  {many.mean():.3f}")

# %% [markdown]
# Here are the three samples as bars. The page uses its own generator, so its numbers differ.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_draws([few0, few1, many],
           ["20 draws, seed 0", "20 draws, seed 1", "5,000 draws, seed 0"])

# %% [markdown]
# **Notice:** the two small samples look different from each other. The large sample has a clear bell shape, and its average is close to 0.
#
# **Keep:** the same seed gives the same random numbers. One seed makes a run repeatable. Several seeds make a conclusion trustworthy.
#
# ## 9. An experiment: how much is luck?
#
# **Why now:** you can make random numbers and summarize whole tables. Now use both to see how far one test can be trusted.
#
# Two versions of a program each get 100 questions. Version A answers each one right with chance 0.70, and B with chance 0.73. B really is better. How often does one test fail to show it?
#
# `rng.random(...) < 0.70` is a mask that is `True` about 70% of the time. We run 2,000 tests at once: one row per test, one column per question.

# %%
# CORE: 2,000 tests for each version.
rng = np.random.default_rng(0)
answers_a = rng.random((2000, 100)) < 0.70    # (2000, 100) True = right
answers_b = rng.random((2000, 100)) < 0.73    # (2000, 100)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_answers(answers_a, answers_b)

# %%
# CORE: one score for each test.
score_a = answers_a.mean(axis=1)              # (2000,)
score_b = answers_b.mean(axis=1)              # (2000,)
print(f"average scores: A {score_a.mean():.3f}   B {score_b.mean():.3f}")

# %% [markdown]
# The mean of a mask is the share of `True`. So each score is the share of right answers.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_luck(score_a, score_b)

# %%
# CORE: how often did B fail to beat A?
not_better = score_b <= score_a               # (2000,) True or False
print(f"tests in which B did not beat A: {not_better.mean():.0%}")

# %% [markdown]
# **Notice:** in about a third of the tests, the better program did not come out ahead.
#
# Try it yourself: change both `100`s to `5000` and run the cells of this section again. Week 27 spends a whole week on measuring models honestly.
#
# ## Recap
#
# | Idea | What to remember |
# |---|---|
# | Shape | Know the shape, the axes and the dtype of every array you touch. |
# | Picking | Slices are windows onto the same numbers. Masks select by a question, and copy. |
# | Summaries | The axis you name disappears. `keepdims=True` leaves a 1 in its place. |
# | Speed | Array operations beat Python loops, by more as arrays get bigger. |
# | Broadcasting | Line shapes up from the right. Each pair is equal, or one is 1. |
# | Shares | Totals as a column. Then check that every row sums to 1. |
# | Luck | A seed makes a run repeatable. Many seeds or many tests show what is luck. |
#
# **Next:** open the practice notebook. You will write each of these pieces yourself.
