# %% [markdown]
# # Week 15 · A neural language model
#
# A count table gives the next letter a probability. It needs one row for every context.
# Longer contexts need far too many rows.
#
# This week a small network takes the place of the table. You build it, train it and test it.
# The data is a list of invented town names.
#
# **How to use it.** Before you run a cell, say what you expect. Then run it.
#
# A surprise is useful. Stop and find the reason.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning, in every picture**
#
# | Color | Meaning |
# |---|---|
# | Blue | the letters the model reads (the context), and the training loss in a chart |
# | Orange | a number that training changes: the embedding table and the weight matrices |
# | Violet | a bias |
# | Green | a probability the model gives, and a letter it writes |
# | Teal | the target (the letter that really comes next), and the validation loss in a chart |
# | Red | the loss as a penalty, and a mistake |
#
# The page trains in JavaScript, with fewer names and other random numbers.
# So its losses differ from yours.

# %% [markdown]
# **The stops of this week**
#
# 1. Why counting runs out.
# 2. From names to training examples.
# 3. The model, one layer at a time.
# 4. Batches and splits.
# 5. Finding a learning rate, then training.
# 6. How big should the network be?
# 7. New names, and the edge of the window.
#
# **Ideas you need from earlier weeks**
#
# - **Count table (week 12):** count which letter follows which, then turn counts into probabilities.
# - **Negative log-likelihood (week 12):** the loss. It is large when the right letter gets a small probability.
# - **Embedding table (week 14):** one row of numbers for each letter.
# - **Training loop (weeks 9 and 10):** predict, measure the loss, change the weights.

# %%
# CORE: load the libraries and fix the random seeds.
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(1)                 # tiny models run fastest on one core
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# **Notice:** the seeds make the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, VIOLET = "#2747D4", "#C77700", "#6B46C1"
GREEN, RED, TEAL, GRAY = "#17694A", "#C62F45", "#0B8A94", "#8A92A6"
LETTERS = ".abcdefghijklmnopqrstuvwxyz"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _chip(ax, x, y, text, color="#555555", fill=False, w=0.86):
    ax.add_patch(plt.Rectangle((x, y), w, 0.8, fc=color if fill else "white",
                               ec=color, lw=1.6, alpha=0.16 if fill else 1))
    ax.text(x + w / 2, y + 0.4, text, ha="center", va="center", color=color,
            fontsize=11, fontweight="bold" if fill else "normal")


def _clean(ax, width, height):
    ax.set_xlim(-0.2, width); ax.set_ylim(height, -0.2); ax.axis("off")


def draw_names(all_names):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4),
                               gridspec_kw={"width_ratios": [2.1, 1]})
    for i, name in enumerate(all_names[:48]):
        a.text(i % 4, i // 4, name, va="center", fontsize=10)
    a.set_xlim(-0.1, 4); a.set_ylim(12, -1); a.axis("off")
    a.set_title(f"The first 48 of {len(all_names)} invented town names")
    lengths = [len(s) for s in all_names]
    values = range(min(lengths), max(lengths) + 1)
    b.bar(values, [lengths.count(v) for v in values], color=GRAY)
    b.set_xlabel("letters in the name"); b.set_title("How long the names are")
    plt.tight_layout(); plt.show()


def draw_rows(seen):
    codes = [sum(LETTERS.index(c) * 27 ** (2 - k) for k, c in enumerate(s))
             for s in seen]
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 243, 81, fc="#EDEEF2"))
    ax.scatter([c % 243 for c in codes], [c // 243 for c in codes], s=7,
               marker="s", color=BLUE)
    ax.set_xlim(-1, 243); ax.set_ylim(81, -1); ax.axis("off")
    ax.set_title(f"One small square for each of {27 ** 3:,} rows. "
                 f"Blue: the {len(seen)} contexts in our names.")
    plt.show()


def draw_window(word, n, title):
    text = "." * n + word + "."
    steps = len(word) + 1
    fig, ax = plt.subplots(figsize=(min(11, 0.55 * len(text) + 3.2),
                                    0.42 * steps + 0.8))
    for row in range(steps):
        for i, ch in enumerate(text):
            if row <= i < row + n:
                _chip(ax, i, row, ch, BLUE, True)
            elif i == row + n:
                _chip(ax, i, row, ch, TEAL, True)
            else:
                _chip(ax, i, row, ch, "#BBBBBB")
        ax.text(len(text) + 0.3, row + 0.4,
                f"{text[row:row + n]}  →  {text[row + n]}", va="center",
                family="monospace")
    _clean(ax, len(text) + 4.2, steps); ax.set_title(title)
    plt.show()


def draw_forward(letters, e, x, h, p, target):
    fig = plt.figure(figsize=(11, 7.2))
    grid = fig.add_gridspec(4, 1, height_ratios=[1.3, 0.55, 0.55, 1.9], hspace=0.9)
    a, b, c, d = [fig.add_subplot(grid[i]) for i in range(4)]
    a.imshow(e.detach(), cmap="Oranges", aspect="auto", alpha=0.55)
    a.set_yticks(range(len(letters))); a.set_yticklabels(list(letters))
    a.tick_params(axis="y", labelcolor=BLUE, labelsize=12)
    a.set_xticks([]); a.set_title("Look up: one row of the table for each letter")
    for (i, j), v in __import__("numpy").ndenumerate(e.detach().numpy()):
        a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
    for ax, data, title in [(b, x, f"Join the rows end to end: {x.numel()} numbers"),
                            (c, h, f"Hidden layer: {h.numel()} numbers")]:
        ax.imshow(data.detach().reshape(1, -1), cmap="Greys", aspect="auto",
                  vmin=-2.0, vmax=2.0)
        ax.set_yticks([]); ax.set_xticks([]); ax.set_title(title)
    colors = [GREEN] * 27
    colors[target] = TEAL
    d.bar(range(27), p.detach(), color=colors)
    d.set_xticks(range(27)); d.set_xticklabels(list(LETTERS))
    d.set_title("Softmax: 27 probabilities (teal: the letter that really comes next)")
    plt.show()


def draw_added(rows, orders):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 4.4))
    for col, word in enumerate(orders):
        parts = [rows[c] for c in word]
        total = [sum(v[k] for v in parts) for k in range(2)]
        for ax, values, title, color in [
                (axes[0, col], total, f'mistake: add, "{word}"', RED),
                (axes[1, col], [v for part in parts for v in part],
                 f'fixed: join, "{word}"', ORANGE)]:
            ax.bar(range(len(values)), values, color=color, width=0.6)
            for i, v in enumerate(values):
                ax.text(i, v + (0.1 if v >= 0 else -0.1), f"{v:.2f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=9)
            ax.axhline(0, color="black", lw=0.8); ax.set_ylim(-2.6, 2.6)
            ax.set_xlim(-0.7, 5.7); ax.set_xticks([]); ax.set_title(title, color=color)
    plt.tight_layout(); plt.show()


def draw_split(parts):
    fig, ax = plt.subplots(figsize=(10.5, 1.9))
    total, x = sum(len(p) for p in parts.values()), 0
    notes = {"training": "gradients come from here", "validation": "choose settings",
             "test": "use once, at the end"}
    for (label, names_), color in zip(parts.items(), [BLUE, TEAL, GRAY]):
        w = len(names_) / total * 100
        ax.add_patch(plt.Rectangle((x, 0.45), w - 0.6, 0.5, fc=color, alpha=0.22,
                                   ec=color))
        ax.text(x + w / 2, 0.7, f"{label}\n{len(names_)} names", ha="center",
                va="center", color=color, fontweight="bold", fontsize=9)
        side = {"training": (x + w / 2, 0.25, "center"),
                "validation": (x + w / 2, 0.25, "center"),
                "test": (x + w, 0.02, "right")}[label]
        ax.text(side[0], side[1], notes[label], ha=side[2], fontsize=9)
        x += w
    ax.set_xlim(0, 100); ax.set_ylim(0, 1); ax.axis("off"); plt.show()


def draw_search(rates, finals):
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(rates, finals, "o-", color=BLUE, label="training loss")
    ax.axhline(math.log(27), color=GRAY, ls="--", label="knows nothing (3.30)")
    ax.set_xscale("log"); ax.set_ylim(1, 8); ax.set_xlabel("learning rate")
    ax.set_ylabel("training loss after 150 steps")
    ax.set_title("Too small does nothing, too large diverges"); ax.legend()
    plt.show()


def draw_training(history, baseline):
    steps, tr, va = zip(*history)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(steps, tr, color=BLUE, label="training")
    ax.plot(steps, va, color=TEAL, label="validation")
    ax.axhline(baseline, color=GRAY, ls="--", label="count table, validation")
    ax.set_xlabel("training step"); ax.set_ylabel("loss")
    ax.set_title("The network passes the count table early on"); ax.legend()
    plt.show()


def draw_next(model_, texts, n=3):
    fig, axes = plt.subplots(len(texts), 1, figsize=(10, 2.1 * len(texts)))
    for ax, text in zip(axes, texts):
        ctx = ("." * n + text)[-n:]
        with torch.no_grad():
            p = model_(torch.tensor([[LETTERS.index(c) for c in ctx]]))[0].softmax(0)
        ax.bar(range(27), p, color=GREEN)
        ax.set_xticks(range(27)); ax.set_xticklabels(list(LETTERS))
        ax.set_title(f'next letter after "{text}"')
    plt.tight_layout(); plt.show()


def draw_sizes(results, title):
    fig, axes = plt.subplots(1, len(results), figsize=(11.5, 3), sharey=True)
    for ax, (size, history) in zip(axes, results.items()):
        steps, tr, va = zip(*history)
        ax.plot(steps, tr, color=BLUE, label="training")
        ax.plot(steps, va, color=TEAL, label="validation")
        best = va.index(min(va))
        ax.scatter(steps[best], va[best], s=90, fc="none", ec=TEAL, lw=1.8,
                   zorder=4, label="lowest validation")
        ax.set_title(f"{size} hidden units"); ax.set_xlabel("training step")
    axes[0].set_ylabel("loss"); axes[0].set_ylim(0, 3.6)
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle(title, fontweight="bold"); plt.tight_layout(); plt.show()


def draw_context(by_context):
    fig, ax = plt.subplots(figsize=(6, 3))
    sizes, losses = zip(*by_context.items())
    ax.plot(sizes, losses, "o-", color=TEAL)
    for s, v in by_context.items():
        ax.annotate(f"{v:.3f}", (s, v), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9)
    ax.set_xticks(sizes); ax.set_xlabel("letters of context")
    ax.set_ylim(min(losses) - 0.1, max(losses) + 0.15)
    ax.set_ylabel("validation loss"); plt.show()


def draw_letters(xy, freq):
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    placed = []
    for i, s in enumerate(LETTERS):
        if freq[i] < 5:
            continue                                 # too rare: still at a random place
        mark = "s" if s in "aeiou" else "D" if s == "." else "o"
        x, y = float(xy[i, 0]), float(xy[i, 1])
        ax.scatter(x, y, s=190, marker=mark, color=ORANGE, alpha=0.3)
        crowded = any(math.hypot(x - a, y - b) < 0.35 for a, b in placed)
        placed.append((x, y))
        if crowded:                                  # write the name beside the point
            ax.annotate(s, (x, y), xytext=(14, -12), textcoords="offset points",
                        fontsize=12, weight="bold",
                        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7))
        else:
            ax.text(x, y, s, ha="center", va="center", fontsize=12, weight="bold")
    ax.set_xlabel("first number"); ax.set_ylabel("second number")
    ax.set_title("Letter rows (square: vowel, diamond: the dot)")
    plt.show()


def draw_edge(text, n):
    fig, ax = plt.subplots(figsize=(10, 1.4))
    for i, ch in enumerate(text):
        seen = i >= len(text) - n
        _chip(ax, i, 0, ch, BLUE if seen else "#BBBBBB", seen)
    _chip(ax, len(text) + 0.4, 0, "?", GREEN)
    ax.text(0, 1.15, "gray: does not exist for the model", color=GRAY)
    ax.text(len(text) - n, 1.15, f"the last {n}: all that it reads", color=BLUE)
    _clean(ax, max(12, len(text) + 2), 1.5); plt.show()


# %% [markdown]
# ## 1. Why counting runs out
#
# **Why start here.** The count table of week 12 looked at one letter of context. More context is the obvious wish.
#
# First, the data. These are 360 town names, invented for this course.
# The model never sees the parts they were built from.

# %%
# CORE: the data. A list of invented town names.
names = """
hazelden alderstow wrenton whitdale dunwell brightmere linford hazelwell ambershaw
selden saltward otterwell ambermere goldton raventhorpe brookton greenshaw sandburn
bramlow salthill mossley millwick greenmouth keldhurst sandport greenby merness
barrowstead silverstow kingsford longward elmlow winhill fairburn dunward stonewick
redwood foxhill thornness redness kingston swanward millport longley sandham caldwald
saltport longfield rookridge merhill oakness ottermere wrenridge greenthorpe yarthorpe
rushburn wetherfield wethergate claywood swanworth swanstow bramcote keldford
brightstead corngate holmridge wildmere birchwald barrowwell bramwood otterridge
yarfield merhurst marlwick selshaw colddale kingsstead ravenridge amberfield bramwick
keldgate saltridge clayton amberward woodhill chalhurst dunmouth fairward yarmere
greenridge caldhurst wethershaw lincombe longdale millcote wildden marlmere ravenley
marlworth sandfield woodham thornbury sandby redford chalcombe dunness heronstow
oakwell sandwald winward keldwald eastworth alderthorpe rookdale sandthorpe standen
rushness cornmouth pennfield wetherwell hazelstead larkness merworth larkstead merley
selthorpe dunhill fairden greencote eastwick claycote ravencote barrowcote selmouth
alderstead brookhurst wildholt holmcombe thornwood seldale ashcote rookhurst claydale
marlwell keldham northstead keldton eastcote alderton birchmouth stonehurst yarley
saltness cornmere alderwick goldholt rookgate otterby birchshaw bramness amberwood
woodward kingsburn dunbury kingsworth heronhurst saltham linstead caldley barrowhill
ottermouth caldbury coldshaw linburn saltthorpe woodley ottercombe ottercote glenstow
amberham birchridge kingsdale faircote wincombe carnwick greenward wrenwell hazelham
swanwald chalfield milldale millbury elmhill heronwell linham greenwick rushfield
silverwick mossward holmburn northhurst stoneworth silverness longcombe marlbury
reddale bramthorpe swanmouth northworth cornworth glenby holmdale bramham silverstead
saltmere oakfield saltmouth keldburn longton elmden wrenlow caldwood cornthorpe
swanness ravenness wetherford stanton alderwell clayby claybury kingsport claywell
mosswald selhurst kingslow carnden larkwood yarshaw thornward greenstead stanmouth
silverby brookford northgate brookden ravenbury kingsham mossford larkridge brookcombe
linhill ravenward oakwick keldlow dunholt hazelfield cornham woodness glenbury
ambermouth heronmouth silvershaw wildstow stonestow wetherholt alderridge carngate
heronwood fernlow barrowridge elmford elmport cornhurst swanden penngate goldford
alderlow whitwood pennley wildthorpe barrowbury rookburn barrowport rookworth saltgate
ravenstow stanport elmmere ashcombe dungate stanthorpe pennthorpe longford linwell
fernton whitness goldham elmstow stonewell fairwald ravencombe oakgate holmton
blackwald thorncote stanshaw holmstow oakport greenwood fernham rookward selwick
elmridge holmwick rushward dunthorpe rushwell pennworth alderford caldstead birchcombe
selworth ashmere caldlow eaststead yarbury brightshaw barrowfield northcombe wrenmouth
fernward linward larkthorpe greenlow kelddale hazeldale bramhurst caldholt marlhill
brookby mosswood silverport linstow mercote millness ravenlow ravenwell chalwell
dundale coldby wildbury barrowmere larkward oakford pennton goldstead woodcombe
keldport redlow fernbury
""".split()
print(len(names), "names, for example", names[:5])
print("shortest:", min(names, key=len), "  longest:", max(names, key=len))

# %%
# PICTURE: the names and their lengths.
draw_names(names)

# %% [markdown]
# The **vocabulary** is the set of symbols. It has 26 letters and a dot.
# The dot marks the start and the end of a name.

# %%
# CORE: give every symbol a number. The dot is number 0.
symbols = list(".abcdefghijklmnopqrstuvwxyz")      # a list of 27 symbols: the dot, then a to z
stoi = {s: i for i, s in enumerate(symbols)}
V = len(symbols)
print(V, "symbols;  '.' ->", stoi["."], "  a ->", stoi["a"], "  z ->", stoi["z"])

# %% [markdown]
# **Decide first.** A count table has one row for every context. There are 27 symbols.
# How many rows does a context of 1 letter need? A context of 2 letters?

# %%
# CORE: how many rows and numbers a count table needs.
print("letters of context   possible contexts   numbers in the table")
for k in [1, 2, 3, 5]:
    print(f"{k:>18}   {V ** k:>17,}   {V ** (k + 1):>20,}")

# %% [markdown]
# **Notice:** each further letter multiplies the number of rows by 27.
#
# How many of the rows do our names use? Take a context of 3 letters.
# Three dots stand in front of each name.

# %%
# CORE: collect every context of 3 letters that occurs in the names.
seen_all = set()
for name in names:
    padded = "..." + name
    seen_all |= {padded[i:i + 3] for i in range(len(name) + 1)}    # |= adds these items to the set
print(f"contexts that occur: {len(seen_all)} of {V ** 3:,}")

# %%
# PICTURE: the table as a grid with one square for each row.
draw_rows(seen_all)

# %% [markdown]
# Nearly all rows stay empty. The rows also share nothing with each other.
# What the table learns about "fer" says nothing about "ver".
#
# Smoothing (week 12) prevents zeros. It adds no knowledge.
#
# The way out is to compute the answer from parts that many contexts share.
# Bengio and colleagues did this with a neural network in 2003.
#
# ## 2. From names to training examples
#
# **Why now.** A network learns from examples. So first the names must become examples.
#
# A **context window** holds the last few letters. The **target** is the letter that really comes next.
# The window slides along the name, and each stop gives one example.
#
# **Decide first.** The name is "fern" and the context is 2 letters. Write down all examples.

# %%
# PICTURE: the window slides along "fern".
draw_window("fern", 2, '"fern", context of 2 letters')

# %%
# PICTURE: the window slides along "wrenton".
draw_window("wrenton", 3, '"wrenton", context of 3 letters')

# %% [markdown]
# Now the same thing as code. Read the table first, then the function.
#
# | Code | What it does, for "wrenton" and `n` = 3 |
# |---|---|
# | `context = [0] * n` | three dots: at the start there is nothing to read |
# | `for ch in name + ".":` | walk over the letters, then the final dot |
# | `X.append(context)` | keep the window as the input |
# | `Y.append(stoi[ch])` | keep the next letter as the target |
# | `context = context[1:] + [stoi[ch]]` | drop the oldest symbol, append the newest |
# | `torch.tensor(X), torch.tensor(Y)` | X has shape (examples, n), Y has shape (examples,) |

# %%
# CORE: turn a list of names into inputs X and targets Y.
def build_dataset(some_names, n):
    X, Y = [], []
    for name in some_names:
        context = [0] * n
        for ch in name + ".":
            X.append(context)
            Y.append(stoi[ch])
            context = context[1:] + [stoi[ch]]       # drop oldest, append newest
    return torch.tensor(X), torch.tensor(Y)

# %%
# CORE: the examples of one name, with a context of 3.
X, Y = build_dataset(["wrenton"], 3)
for x, y in zip(X.tolist(), Y.tolist()):
    print("".join(symbols[i] for i in x), "->", symbols[y])
print("X:", tuple(X.shape), "  Y:", tuple(Y.shape))

# %% [markdown]
# **Notice:** "wrenton" has 7 letters and gives 8 examples. One is for each letter and one for the end.
#
# **Decide first.** In "banana" with a context of 2, what follows "na"?

# %%
# CORE: the examples of "banana", with a context of 2.
X, Y = build_dataset(["banana"], 2)
for x, y in zip(X.tolist(), Y.tolist()):
    print("".join(symbols[i] for i in x), "->", symbols[y])

# %%
# PICTURE: the window on "banana".
draw_window("banana", 2, '"banana", context of 2 letters')

# %% [markdown]
# The context "na" comes twice: once before "n" and once before the end.
# No model can be right both times. The best it can do is to give each answer its fair chance.
#
# Now cut the names into three parts. Stop 4 explains why.
# We split the **names**, not the examples, so no name lands on both sides.

# %%
# CORE: shuffle the names, then take 80% training, 10% validation, 10% test.
shuffled = names[:]
random.shuffle(shuffled)
a, b = int(0.8 * len(names)), int(0.9 * len(names))
train_names, val_names, test_names = shuffled[:a], shuffled[a:b], shuffled[b:]
print("names   :", len(train_names), len(val_names), len(test_names))

# %%
# CORE: make the examples, with 3 letters of context.
n = 3
Xtr, Ytr = build_dataset(train_names, n)
Xva, Yva = build_dataset(val_names, n)
print("examples:", len(Xtr), "train,", len(Xva), "validation")

# %% [markdown]
# **Notice:** the few hundred names give a few thousand examples.
#
# ## 3. The model, one layer at a time
#
# **Why now.** Every part was built in an earlier week. Now the parts go in one row.
#
# 1. **Look up:** each letter of the context gets its row from the embedding table.
# 2. **Concatenate:** lay these rows end to end.
# 3. **Hidden layer:** multiply by weights, add a bias, apply tanh.
# 4. **Output layer:** one score for each symbol. These scores are the **logits**.
#
# Softmax (week 5) then turns the scores into probabilities.
#
# We use 3 letters, 6 numbers for each letter and 64 hidden units.

# %%
# CORE: make the numbers that training will change. They start random.
d, hidden = 6, 64
g = torch.Generator().manual_seed(1)
E = torch.randn(V, d, generator=g)                               # embedding table
W1 = torch.randn(n * d, hidden, generator=g) / math.sqrt(n * d)  # weights
b1 = torch.zeros(hidden)                                         # bias
W2 = torch.randn(hidden, V, generator=g) * 0.01                  # weights, small
b2 = torch.zeros(V)                                              # bias

# %% [markdown]
# A **mini-batch** is a small group of examples that goes through together. Here it has 5.

# %%
# CORE: step 1, look up one row of E for every letter.
ids = Xtr[:5]                        # a mini-batch of 5 contexts
e = E[ids]
print("ids       :", tuple(ids.shape))
print("embeddings:", tuple(e.shape))

# %% [markdown]
# **Notice:** 5 examples, 3 letters each, 6 numbers for each letter.

# %%
# CORE: step 2, concatenate the three rows of each example.
x = e.view(5, n * d)
print("joined:", tuple(x.shape))
by_hand = torch.cat([E[ids[2, 0]], E[ids[2, 1]], E[ids[2, 2]]])
print("same as torch.cat:", torch.equal(x[2], by_hand))

# %% [markdown]
# **Notice:** `view` only changes the shape. It lays the three rows end to end.

# %%
# CORE: steps 3 and 4, the hidden layer and the output layer.
h = torch.tanh(x @ W1 + b1)          # hidden layer
logits = h @ W2 + b2                 # one score per symbol
p = torch.softmax(logits, dim=1)
print("hidden       :", tuple(h.shape))
print("logits       :", tuple(logits.shape))
print("probabilities:", tuple(p.shape))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `x @ W1 + b1` | each hidden unit adds up 18 products and its bias |
# | `torch.tanh(...)` | squeezes each result between -1 and 1 |
# | `h @ W2 + b2` | one score for each of the 27 symbols |
# | `torch.softmax(..., dim=1)` | the scores of one example become probabilities that add up to 1 |

# %%
# PICTURE: one example on its way through the untrained network.
draw_forward([symbols[i] for i in ids[2]], E[ids[2]], x[2], h[2], p[2], Ytr[2].item())

# %% [markdown]
# **Notice:** the untrained probabilities are nearly equal.
#
# ### The mistake: add the rows, do not concatenate them
#
# The page gives each letter two numbers. Here are its rows for f, o and r.
#
# **Decide first.** Add the three rows for "for". Then add them for "rof". What do you get?

# %%
# CORE: the mistake. Add the three letter vectors of a context.
page = {"f": torch.tensor([1.86, -0.28]), "o": torch.tensor([-1.79, 0.88]),
        "r": torch.tensor([-0.23, 0.33])}
sum_for = page["f"] + page["o"] + page["r"]
sum_rof = page["r"] + page["o"] + page["f"]
print('sum for "for":', sum_for)
print('sum for "rof":', sum_rof)
print("same input:", torch.allclose(sum_for, sum_rof))

# %% [markdown]
# A sum forgets the order. The model gets the same input, so it cannot tell "for" from "rof".

# %%
# CORE: the fix. Join the vectors end to end.
join_for = torch.cat([page[c] for c in "for"])
join_rof = torch.cat([page[c] for c in "rof"])
print('joined "for":', join_for)
print('joined "rof":', join_rof)
print("same input:", torch.allclose(join_for, join_rof))

# %%
# PICTURE: the two inputs, with the mistake and with the fix.
draw_added({c: page[c].tolist() for c in page}, ["for", "rof"])

# %% [markdown]
# ### The same model as a class
#
# PyTorch has ready-made layers. A class puts them together.

# %%
# CORE: the whole model as one class.
class NeuralLM(nn.Module):
    def __init__(self, n, d, hidden, vocab=V):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.hidden = nn.Linear(n * d, hidden)
        self.out = nn.Linear(hidden, vocab)
        with torch.no_grad():
            self.out.weight *= 0.1                   # start with near equal chances

    def forward(self, ids):
        x = self.emb(ids).flatten(1)                 # (batch, n * d)
        return self.out(torch.tanh(self.hidden(x)))  # (batch, vocab)

# %% [markdown]
# | Code | What it does | Shape for a batch of 32 |
# |---|---|---|
# | `self.emb(ids)` | look up one row for every letter | (32, 3, 6) |
# | `.flatten(1)` | join the rows of each example | (32, 18) |
# | `torch.tanh(self.hidden(x))` | the hidden layer | (32, 64) |
# | `self.out(...)` | the logits | (32, 27) |
# | `self.out.weight *= 0.1` | makes the first scores small | |
#
# A **parameter** is one number that training changes. Count them by hand first.

# %%
# CORE: count the parameters by hand, then ask PyTorch.
table = V * d
first = n * d * hidden + hidden
second = hidden * V + V
print(f"by hand: {table} + {first:,} + {second:,} = {table + first + second:,}")
torch.manual_seed(0)
model = NeuralLM(3, 6, 64)
print("PyTorch:", f"{sum(p.numel() for p in model.parameters()):,}")

# %% [markdown]
# **Notice:** the count table for 3 letters of context has 531,441 numbers.
# This model has far fewer.
#
# Every name with an "r" changes the row of "r" and the shared weights.
# So one context helps another. This is called shared statistical strength.
#
# ## 4. Batches and splits
#
# **Why now.** A network can learn the training names by heart. So we must measure it on other names.
#
# ### The first loss
#
# The loss takes the probability of the target in each row. It is the average of minus its log.
#
# The line `p[torch.arange(5), Ytr[:5]]` takes one item from each row (week 10): row 0 at `Ytr[0]`, row 1 at `Ytr[1]`, and so on.
# A model that knows nothing gives each symbol 1/27. Its loss is log 27.

# %%
# CORE: the loss of the untrained network, by hand and with PyTorch.
manual = -p[torch.arange(5), Ytr[:5]].log().mean()
print(f"knows nothing (log 27): {math.log(27):.3f}")
print(f"by hand        : {manual.item():.4f}")
print(f"F.cross_entropy: {F.cross_entropy(logits, Ytr[:5]).item():.4f}")

# %% [markdown]
# **Notice:** the first loss is close to 3.30. That is the sign of a good start.
#
# **Decide first.** Multiply the last weight matrix by 100. What happens to the loss?

# %%
# CORE: the mistake. Large first scores make the model sure and wrong.
bad = F.cross_entropy(h @ (W2 * 100) + b2, Ytr[:5])
print(f"loss with large random logits: {bad.item():.2f}")

# %% [markdown]
# The model is now sure and wrong before it has seen anything.
# The first part of training would only undo that. So the output layer starts small.

# %%
# CORE: a function that measures the loss without training.
@torch.no_grad()
def evaluate(model, X, Y):
    return F.cross_entropy(model(X), Y).item()

print(f"loss of the class before training: {evaluate(model, Xtr, Ytr):.3f}")

# %% [markdown]
# ### Mini-batches
#
# One training step does not use all examples. It draws a random mini-batch.

# %%
# CORE: draw one mini-batch of 64 training examples.
demo = torch.Generator().manual_seed(0)
i = torch.randint(len(Xtr), (64,), generator=demo)
print("first 8 numbers drawn:", i[:8].tolist())
print("inputs:", tuple(Xtr[i].shape), "  targets:", tuple(Ytr[i].shape))

# %% [markdown]
# **Notice:** the step sees 64 examples, so it is fast. Its gradient is a little noisy.
#
# ### Three splits
#
# - **Training set:** the gradients are computed on it, and only on it.
# - **Validation set:** you choose settings with it.
# - **Test set:** you use it once, at the end.

# %%
# PICTURE: the names cut into three parts.
draw_split({"training": train_names, "validation": val_names, "test": test_names})

# %%
# CORE: check that no name is in two parts.
print("in train and validation:", set(train_names) & set(val_names))
print("in train and test      :", set(train_names) & set(test_names))

# %% [markdown]
# **Notice:** `set()` means empty. No name has windows on both sides.
#
# **Decide first.** You try 20 settings and keep the one with the lowest validation loss.
# Is that loss an honest forecast for new names?
#
# Not quite. The winner of 20 is partly lucky. That is why the test set waits until the end.
#
# ### The number to beat
#
# A new model needs something to beat. The baseline is the bigram table of week 12.
# Count pairs on the training names, then add 1 to every count.

# %%
# CORE: the bigram table of probabilities.
counts = torch.zeros(V, V)
for name in train_names:
    s = "." + name + "."
    for c1, c2 in zip(s, s[1:]):
        counts[stoi[c1], stoi[c2]] += 1
P = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)

# %%
# CORE: score the bigram table with the same loss.
def bigram_loss(some_names):
    X1, Y1 = build_dataset(some_names, 1)
    return -P[X1[:, 0], Y1].log().mean().item()

print(f"bigram, training  : {bigram_loss(train_names):.3f}")
print(f"bigram, validation: {bigram_loss(val_names):.3f}   <- the number to beat")

# %% [markdown]
# How full would a table for 3 letters be, with only the training names?

# %%
# CORE: count the validation contexts that training never saw.
seen = {tuple(x) for x in Xtr.tolist()}
missing = sum(tuple(x) not in seen for x in Xva.tolist())
print(f"rows: {V ** 3:,}   rows with at least one count: {len(seen)}")
print(f"validation contexts with an empty row: {missing} of {len(Xva)} "
      f"({missing / len(Xva):.0%})")

# %% [markdown]
# Some contexts in the validation names have never been seen in training.
# For them a count table knows nothing.
#
# ## 5. Finding a learning rate
#
# **Why now.** One setting matters more than all others: the learning rate. You cannot guess it.
#
# The method is many short runs from the same start. The rates are evenly spaced on a logarithmic scale.
# That means each rate is the one before it times a fixed number.

# %%
# CORE: the training loop. One definition, read line by line below.
def train(model, X, Y, steps, lr, batch=64, seed=0, every=None,
          Xv=None, Yv=None, decay_at=None):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    history = []
    for step in range(steps):
        if decay_at is not None and step == decay_at:
            opt.param_groups[0]["lr"] = lr / 10      # big steps first, then small ones
        i = torch.randint(len(X), (batch,), generator=gen)
        loss = F.cross_entropy(model(X[i]), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if every and (step % every == 0 or step == steps - 1):
            history.append((step, evaluate(model, X, Y), evaluate(model, Xv, Yv)))
    return history

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `torch.optim.SGD(..., lr=lr)` | gradient descent with the learning rate `lr` |
# | `if ... step == decay_at` | from this step on, the rate is 10 times smaller |
# | `torch.randint(...)` | draws the mini-batch |
# | `F.cross_entropy(model(X[i]), Y[i])` | the loss of this mini-batch |
# | `zero_grad`, `backward`, `step` | clear old gradients, compute new ones, change the weights |
# | `history.append(...)` | now and then, keeps the training and the validation loss |

# %%
# CORE: 17 short runs, one for each rate, all from the same start.
rates = [10 ** (-3 + 0.25 * i) for i in range(17)]
finals = []
for lr in rates:
    torch.manual_seed(0)                             # the same starting point
    m = NeuralLM(3, 6, 64)
    train(m, Xtr, Ytr, steps=150, lr=lr)
    finals.append(evaluate(m, Xtr, Ytr))
print("lowest loss at learning rate", round(rates[finals.index(min(finals))], 2))

# %%
# PICTURE: the loss reached by each run.
draw_search(rates, finals)

# %% [markdown]
# The curve is flat on the left, then falls, reaches a lowest point and jumps up.
# The lowest point of your search differs from the page, where it is 1.19.
#
# For a longer run, choose a value a little under the lowest point. We take 0.5.
# Longer runs let small rates catch up, so the left side moves down.
#
# ### Train, and compare with the baseline
#
# The rate becomes 10 times smaller at step 1800. This is a small **schedule** (week 11).

# %%
# CORE: train for 2500 steps and keep the losses.
torch.manual_seed(0)
model = NeuralLM(3, 6, 64)
history = train(model, Xtr, Ytr, steps=2500, lr=0.5, every=50,
                Xv=Xva, Yv=Yva, decay_at=1800)
print(f"network, training  : {history[-1][1]:.3f}")
print(f"network, validation: {history[-1][2]:.3f}")
print(f"bigram,  validation: {bigram_loss(val_names):.3f}")

# %%
# PICTURE: the two loss curves.
draw_training(history, bigram_loss(val_names))

# %% [markdown]
# **Perplexity** (week 12) is `exp(loss)`. It is the number of letters the model is choosing between.

# %%
# CORE: the perplexity of both models on the validation names.
print(f"bigram  {math.exp(bigram_loss(val_names)):.1f}")
print(f"network {math.exp(history[-1][2]):.1f}")

# %% [markdown]
# Now ask the trained model for the next letter. The context "qqq" never occurs in the names.
#
# **Decide first.** A count table has no row for "qqq". What does the network do?

# %%
# CORE: the probabilities of the next letter after a text.
def next_letter(text, n=3):
    ids = torch.tensor([[stoi[c] for c in ("." * n + text)[-n:]]])
    return torch.softmax(model(ids)[0], dim=0).detach()

for text in ["for", "qqq"]:
    top = next_letter(text).topk(4)
    print(text, "->", [(symbols[i], round(v.item(), 2)) for v, i in zip(*top)])

# %%
# PICTURE: all 27 probabilities for the two contexts.
draw_next(model, ["for", "qqq"])

# %% [markdown]
# The network gives a probability for every symbol, even after "qqq".
# It computes the answer from shared parts.
#
# ## 6. How big should the network be?
#
# **Why now.** The second setting to choose is the number of hidden units.
#
# **Capacity** is how much a network can learn. Too little capacity gives **underfitting**: both losses stay high.
#
# Learning the training names by heart is **overfitting**. To see it clearly, train on only 60 names.
#
# **Decide first.** What shape will the two curves have for a large network?

# %%
# CORE: the examples of only 60 training names.
Xs, Ys = build_dataset(train_names[:60], 3)
sizes = [2, 8, 32, 128]
print("examples from 60 names:", len(Xs))

# %%
# CORE: train four sizes on the 60 names.
small = {}
for size in sizes:
    torch.manual_seed(0)
    m = NeuralLM(3, 6, size)
    small[size] = train(m, Xs, Ys, steps=1500, lr=0.5, every=50, Xv=Xva, Yv=Yva)
    end, best = small[size][-1], min(q[2] for q in small[size])
    print(f"hidden {size:3d}: training {end[1]:.2f}   "
          f"validation at the end {end[2]:.2f}   best validation {best:.2f}")

# %%
# PICTURE: the two curves for each size, 60 names.
draw_sizes(small, "Trained on 60 names")

# %% [markdown]
# With 2 hidden units the network is too small. Both curves stay high.
# With 128 it learns the names by heart, and the validation loss goes up again.
#
# **Early stopping** means: stop at the ring, where the validation loss is lowest.
#
# Now give the same four sizes all the training names.

# %%
# CORE: the same four sizes, trained on all the training names.
big = {}
for size in sizes:
    torch.manual_seed(0)
    m = NeuralLM(3, 6, size)
    big[size] = train(m, Xtr, Ytr, steps=1500, lr=0.5, every=50, Xv=Xva, Yv=Yva)
    end, best = big[size][-1], min(q[2] for q in big[size])
    print(f"hidden {size:3d}: training {end[1]:.2f}   "
          f"validation at the end {end[2]:.2f}   best validation {best:.2f}")

# %%
# PICTURE: the two curves for each size, all training names.
draw_sizes(big, f"Trained on all {len(train_names)} training names")

# %% [markdown]
# With more names, the gap between the two curves is much smaller.
# More data is the most reliable cure for overfitting. Week 25 makes this a law.
#
# ### How much context?
#
# Same network, same training names, different windows.

# %%
# CORE: train once with a window of a given length.
def context_run(size):
    X_, Y_ = build_dataset(train_names, size)
    Xv_, Yv_ = build_dataset(val_names, size)
    torch.manual_seed(0)
    m = NeuralLM(size, 6, 64)
    hist = train(m, X_, Y_, steps=1500, lr=0.5, every=100,
                 Xv=Xv_, Yv=Yv_, decay_at=1100)
    return hist[-1][2], sum(p.numel() for p in m.parameters())

# %% [markdown]
# **Line by line:** the function makes new examples for one window length.
# It trains a new model and gives back its validation loss and its number of parameters.

# %%
# CORE: run it for 1, 2, 3, 4 and 6 letters of context.
by_context = {}
for size in [1, 2, 3, 4, 6]:
    loss, count = context_run(size)
    by_context[size] = loss
    print(f"context {size}: validation loss {loss:.3f}   parameters {count:,}")

# %%
# PICTURE: validation loss against the length of the window.
draw_context(by_context)

# %% [markdown]
# With one letter the network can only do what the bigram table does. The two scores are close.
# The large gains come from the second and third letter.
#
# After that the validation loss stops improving and then gets worse.
# A longer window adds weights, but the names stay the same. More context needs more data.
#
# ## 7. New names, and the edge of the window
#
# **Why now.** The model can write. Its design also has one hard limit.
#
# To write a name, draw one letter, slide the window and repeat.
#
# | Code | What it does |
# |---|---|
# | `context, out = [0] * n, ""` | start with dots and an empty name |
# | `model(torch.tensor([context]))[0]` | the 27 logits |
# | `torch.softmax(..., dim=0)` | the probabilities |
# | `torch.multinomial(p, 1, ...)` | draws one symbol by its probability |
# | `if i == 0: break` | the dot ends the name |
# | `context[1:] + [i]` | slides the window |

# %%
# CORE: write one name, letter by letter.
@torch.no_grad()
def sample_name(model, n, gen):
    context, out = [0] * n, ""
    while len(out) < 20:
        p = torch.softmax(model(torch.tensor([context]))[0], dim=0)
        i = torch.multinomial(p, 1, generator=gen).item()
        if i == 0:
            break
        out += symbols[i]
        context = context[1:] + [i]
    return out

# %%
# CORE: write 200 names and check how many are copies.
gen = torch.Generator().manual_seed(7)
made = [sample_name(model, 3, gen) for _ in range(200)]
print("first 12:", ", ".join(made[:12]))
print(f"copied from the training names: {sum(m in train_names for m in made)}"
      f" of {len(made)}")

# %% [markdown]
# For comparison, here are names from the bigram table.

# %%
# CORE: write 12 names with the bigram table.
def sample_bigram(gen):
    i, out = 0, ""
    while len(out) < 20:
        i = torch.multinomial(P[i], 1, generator=gen).item()
        if i == 0:
            break
        out += symbols[i]
    return out

gen = torch.Generator().manual_seed(7)
print(", ".join(sample_bigram(gen) for _ in range(12)))

# %% [markdown]
# **Notice:** compare how much the two lists look like town names.
#
# ### What did the letters learn?
#
# Train once more with two numbers for each letter. Then the table can be drawn as it is.

# %%
# CORE: train a model whose letter rows have 2 numbers.
torch.manual_seed(3)
flat = NeuralLM(3, 2, 64)
train(flat, Xtr, Ytr, steps=2500, lr=0.5, decay_at=1800)
xy = flat.emb.weight.detach()
freq = torch.bincount(Ytr, minlength=V)
print("left out, too rare:", [symbols[i] for i in range(V) if freq[i] < 5])

# %%
# PICTURE: one point for each letter.
draw_letters(xy, freq)

# %% [markdown]
# In this run all five vowels lie in the lower part, apart from most consonants.
# The model was never told which letters are vowels.
#
# Vowels do a similar job: consonants come before and after them.
# So a thing learned for "e" also helps a little with "a".
#
# ### The edge of the window
#
# **Decide first.** The model reads "brightmer". Which letters can change its prediction?

# %%
# PICTURE: what the model sees of "brightmer".
draw_edge("brightmer", 3)

# %%
# CORE: texts with the same last 3 letters get the same prediction.
print("brightmer and mer     :",
      torch.equal(next_letter("brightmer"), next_letter("mer")))
print("wrenton and brighton  :",
      torch.equal(next_letter("wrenton"), next_letter("brighton")))
print("bright and xxxxxght   :",
      torch.equal(next_letter("bright"), next_letter("xxxxxght")))

# %% [markdown]
# `True` means identical. The model sees only the last 3 letters.
# Whatever stands before the window does not exist for it.
#
# A larger window makes the first weight matrix grow. Each position also has its own weights.
# What is learned about "r" in the newest place must be learned again one place earlier.
# Next week the same weights are used at every position.
#
# ## The test set, once
#
# All choices are made. Now we may use the test names.

# %%
# CORE: the test loss of the network and of the bigram table.
Xte, Yte = build_dataset(test_names, 3)
print(f"test loss:  network {evaluate(model, Xte, Yte):.3f}"
      f"   bigram {bigram_loss(test_names):.3f}")

# %% [markdown]
# There are only 36 test names, so this number is uncertain. Another random split would move it.
#
# ## Recap
#
# The shapes for a batch of 32, with 3 letters, 6 numbers each and 64 hidden units:
#
# | Step | Shape |
# |---|---|
# | letter numbers | (32, 3) |
# | look up | (32, 3, 6) |
# | concatenate | (32, 18) |
# | hidden layer | (32, 64) |
# | logits | (32, 27) |
#
# - A sliding window makes the examples. Split the names before you cut the windows.
# - Concatenate the letter rows. A sum forgets the order.
# - The first loss should be near log 27.
# - Search the learning rate on a logarithmic scale. Stay a little under the lowest point.
# - Too large a network for the data learns the training names by heart.
# - The model sees only its window.
#
# Modern language models keep the embedding table and the softmax over a vocabulary.
# They replace what lies between them.
#
# Next: open the practice notebook and write each of these pieces yourself.
