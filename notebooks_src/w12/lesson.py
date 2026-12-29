# %% [markdown]
# # Week 12 · Language models and n-grams
#
# A **language model** gives a probability to every possible next token.
# This week you build one by counting. The tokens are words first, then characters.
#
# You score it, break it and repair it. Then gradient descent finds the same model again.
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
# | Blue | the token the model has read last |
# | Orange | a count, a number of the table, a weight |
# | Violet | the number k that smoothing adds |
# | Green | a probability the model gives |
# | Teal | the token that really comes next |
# | Red | surprise, loss, perplexity and mistakes |
#
# In the two line charts about names, blue is the training names. Teal is the held-back names.

# %% [markdown]
# **The stops of this week**
#
# 1. One task: predict the next token.
# 2. A table of counts, which can also write text.
# 3. One number for a model: surprise and perplexity.
# 4. Where the table ends.
#
# **Ideas you need from earlier weeks**
#
# - **Conditional probability (week 5):** the chance of one thing, when another is already known.
# - **Cross-entropy and maximum likelihood (week 5):** the loss, and the choice that makes the data most likely.
# - **Validation data (week 9):** data the model did not learn from.
# - **The training loop (week 10):** loss, gradient, step, repeat.

# %%
# CORE: load the libraries.
import math
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

torch.set_printoptions(precision=2, sci_mode=False, linewidth=140)

# %% [markdown]
# **Notice:** `torch` holds our tables. `Counter` counts things.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, ORANGE, VIOLET = "#2747D4", "#C77700", "#6B46C1"
GREEN, RED, TEAL, GRAY = "#17694A", "#C62F45", "#0B8A94", "#8A92A6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _ramp(color):
    return plt.matplotlib.colors.LinearSegmentedColormap.from_list("r", ["white", color])


def _box(ax, x, text, color, width=0.9):
    ax.add_patch(plt.Rectangle((x, 0), width, 0.8, fc="white", ec=color, lw=2))
    ax.text(x + width / 2, 0.4, text, ha="center", va="center", fontsize=11)


def draw_chips(tokens):
    fig, ax = plt.subplots(figsize=(10.5, 1.3))
    for i, t in enumerate(tokens):
        _box(ax, i, t, GRAY)
    ax.set_xlim(-0.1, len(tokens)); ax.set_ylim(-0.1, 1.2); ax.axis("off")
    ax.set_title(f"The tiny text: {len(tokens)} tokens"); plt.show()


def draw_next(beginning, followers):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 2.6),
                               gridspec_kw={"width_ratios": [1, 1]})
    for i, t in enumerate(beginning):
        _box(a, i, t, BLUE if i == len(beginning) - 1 else GRAY)
    _box(a, len(beginning), "?", TEAL)
    a.set_xlim(-0.1, len(beginning) + 1); a.set_ylim(-0.8, 1.6); a.axis("off")
    a.set_title("The next token is hidden")
    names, probs = list(followers), list(followers.values())
    b.bar(names, probs, color=GREEN, width=0.5)
    for i, p in enumerate(probs):
        b.text(i, p + 0.03, f"{p:.2f}", ha="center", color=GREEN)
    b.set_ylim(0, 1); b.set_title("What came next in our text")
    for t in b.get_xticklabels():
        t.set_color(TEAL)
    plt.tight_layout(); plt.show()


def _grid(ax, M, labels, title, color, fmt):
    M = np.asarray(M, float)
    ax.imshow(M, cmap=_ramp(color), vmin=0, vmax=max(M.max(), 1e-9) * 1.6)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center",
                    fontsize=9.5, color="black" if M[i, j] else "#B0B5C4")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, color=TEAL)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, color=BLUE)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.set_title(title, pad=28)


def draw_counts(N, labels):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    _grid(ax, N, labels, "counts (row: last token)", ORANGE, "{:.0f}")
    for i, s in enumerate(np.asarray(N).sum(1)):
        ax.text(len(labels) - 0.2, i, f"sum {s:.0f}", va="center", color=ORANGE)
    plt.show()


def draw_probs(P, labels, title="probabilities", bad=False):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    _grid(ax, P, labels, title, RED if bad else GREEN, "{:.2f}")
    for i, s in enumerate(np.asarray(P).sum(1)):
        ax.text(len(labels) - 0.2, i, f"sum {s:.2f}", va="center",
                color=RED if bad else GREEN)
    plt.show()


def draw_lengths(words):
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    lengths = Counter(len(w) for w in words)
    ax.bar(list(lengths), list(lengths.values()), color=ORANGE)
    ax.set_xlabel("letters in a name"); ax.set_ylabel("number of names", color=ORANGE)
    ax.set_title(f"{len(words)} names, by length"); plt.show()


def draw_heatmap(N, chars):
    fig, ax = plt.subplots(figsize=(9, 8.6))
    ax.imshow(N, cmap=_ramp(ORANGE), vmax=45)
    for i in range(len(chars)):
        for j in range(len(chars)):
            if N[i, j] > 0:
                ax.text(j, i, int(N[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if N[i, j] > 30 else "black")
    ax.set_xticks(range(len(chars))); ax.set_xticklabels(chars, color=TEAL)
    ax.set_yticks(range(len(chars))); ax.set_yticklabels(chars, color=BLUE)
    ax.set_xlabel("next character", color=TEAL)
    ax.set_ylabel("last character read", color=BLUE)
    ax.set_title("Bigram counts of the training names"); plt.show()


def draw_strip(row, chars, number):
    fig, ax = plt.subplots(figsize=(10.5, 1.8))
    left = 0.0
    for i, (c, p) in enumerate(zip(chars, row.tolist())):
        if p == 0:
            continue
        hit = left <= number < left + p
        ax.barh(0, p, left=left, color=GREEN, alpha=1.0 if hit else 0.25 + 0.2 * (i % 2),
                edgecolor="white")
        if p > 0.022:
            ax.text(left + p / 2, 0, c, ha="center", va="center",
                    color="white" if hit else "black")
        left += p
    ax.plot([number, number], [-0.4, 0.5], color="black", lw=2)
    ax.text(number, 0.6, f"random number {number:.2f}", ha="center")
    ax.set_xlim(0, 1); ax.set_ylim(-0.4, 0.8); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("The row of the dot, laid end to end from 0 to 1", pad=10); plt.show()


def _surprise(ax, tokens, probs, title, line=None):
    values = [abs(math.log(p)) if p > 0 else math.inf for p in probs]
    finite = [v for v in values if math.isfinite(v)]
    top = max(finite + [line or 0, 1.0]) * 1.3
    for i, v in enumerate(values):
        if math.isfinite(v):
            ax.bar(i, v, color=RED, width=0.6)
            ax.text(i, v + top * 0.02, f"{v:.2f}", ha="center", color=RED, fontsize=9,
                    bbox=dict(fc="white", ec="none", pad=0.5))
        else:
            ax.bar(i, top, color="white", edgecolor=RED, hatch="//", width=0.6)
            ax.text(i, top * 1.02, "∞", ha="center", color=RED, fontsize=14)
    if line:
        ax.axhline(line, color=GRAY, ls="--", lw=1)
    ax.set_xticks(range(len(tokens))); ax.set_xticklabels(tokens, color=TEAL)
    ax.set_ylim(0, top * 1.15); ax.set_title(title)
    ax.set_ylabel("surprise", color=RED)


def draw_surprise(tokens, probs, title):
    fig, ax = plt.subplots(figsize=(6.4, 3))
    _surprise(ax, tokens, probs, title)
    plt.show()


def draw_names_surprise(items):
    fig, axes = plt.subplots(1, len(items), figsize=(5.2 * len(items), 3.2))
    for ax, (title, word, probs) in zip(axes, items):
        _surprise(ax, list(word) + ["."], probs, title, line=math.log(27))
    plt.tight_layout(); plt.show()


def draw_k(ks, train, held):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(ks))
    shown = [v if math.isfinite(v) else 18 for v in held]
    ax.plot(x, train, "o-", color=BLUE, label="training names")
    ax.plot(x[1:], shown[1:], "o-", color=TEAL, label="held-back names")
    ax.plot(0, 18, "^", color=TEAL, ms=9)
    ax.text(0.15, 18, "∞", color=TEAL, va="center", fontsize=14)
    best = int(np.argmin(held))
    ax.annotate(f"best: k = {ks[best]}", (best, held[best]), xytext=(0, 34),
                textcoords="offset points", ha="center", color=VIOLET,
                arrowprops=dict(arrowstyle="->", color=VIOLET))
    ax.set_xticks(x); ax.set_xticklabels([str(k) for k in ks], color=VIOLET)
    ax.set_xlabel("k, added to every count", color=VIOLET)
    ax.set_ylabel("perplexity", color=RED); ax.set_ylim(8, 19)
    ax.set_title("Choose k on names the model did not count"); ax.legend()
    plt.show()


def draw_rows(rows, chars, titles):
    fig, axes = plt.subplots(len(rows), 1, figsize=(9.5, 2.1 * len(rows)), sharey=True)
    for ax, row, title in zip(axes, rows, titles):
        ax.bar(chars, row.tolist(), color=GREEN)
        ax.set_title(title); ax.set_ylabel("probability", color=GREEN)
        for t in ax.get_xticklabels():
            t.set_color(TEAL)
    plt.tight_layout(); plt.show()


def draw_limits(ns, unseen, train, held):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    a.bar(ns, [100 * u for u in unseen], color=RED, width=0.6)
    for n, u in zip(ns, unseen):
        a.text(n, 100 * u + 1.5, f"{u:.0%}", ha="center", color=RED)
    a.set_ylim(0, 78); a.set_title("Held-back runs never seen in training")
    a.set_xlabel("n"); a.set_ylabel("percent", color=RED)
    b.plot(ns, train, "o-", color=BLUE, label="training names")
    b.plot(ns, held, "o-", color=TEAL, label="held-back names")
    b.set_xlabel("n"); b.set_ylabel("perplexity", color=RED)
    b.set_title("Perplexity, k = 0.1"); b.set_ylim(0, 24); b.legend()
    plt.tight_layout(); plt.show()


def draw_copies(ns, shares):
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.bar([str(n) for n in ns], [100 * s for s in shares], color=RED, width=0.5)
    for i, s in enumerate(shares):
        ax.text(i, 100 * s + 2, f"{s:.0%}", ha="center", color=RED)
    ax.set_ylim(0, 110); ax.set_xlabel("n")
    ax.set_title("Copies of training names, in percent"); plt.show()


def draw_onehot(chars, picked, W):
    fig, axes = plt.subplots(3, 1, figsize=(10, 3.6),
                             gridspec_kw={"height_ratios": [1, 4, 1]})
    hot = np.zeros((1, len(chars))); hot[0, picked] = 1
    axes[0].imshow(hot, cmap=_ramp(BLUE), aspect="auto")
    axes[0].set_title(f"one-hot vector of '{chars[picked]}'", color=BLUE)
    axes[1].imshow(W.abs(), cmap=_ramp(ORANGE), aspect="auto")
    axes[1].add_patch(plt.Rectangle((-0.5, picked - 0.5), len(chars), 1,
                                    fc="none", ec=BLUE, lw=2))
    axes[1].set_title("W, 27 × 27 (color: size of each weight)", color=ORANGE)
    axes[2].imshow(W[picked].abs()[None], cmap=_ramp(ORANGE), aspect="auto")
    axes[2].set_title("the product: one row of W", color=ORANGE)
    for ax in axes:
        ax.set_xticks(range(len(chars))); ax.set_xticklabels(chars, fontsize=8)
        ax.set_yticks([])
    plt.tight_layout(); plt.show()


def draw_losses(losses, target):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(range(len(losses)), losses, color=RED, label="one layer, gradient descent")
    ax.axhline(target, color=ORANGE, ls="--", label="count table")
    ax.set_xlabel("steps taken"); ax.set_ylabel("average NLL (loss)", color=RED)
    ax.set_title("The loss comes close from above"); ax.legend(); plt.show()


def draw_compare(counted, learned, chars, letter):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    x = np.arange(len(chars))
    ax.bar(x - 0.2, counted.tolist(), 0.4, color=ORANGE, label="counts ÷ row sum")
    ax.bar(x + 0.2, learned.tolist(), 0.4, color=GREEN, label="softmax of the row of W")
    ax.set_xticks(x); ax.set_xticklabels(chars, color=TEAL); ax.legend()
    ax.set_title(f"The row of '{letter}', two ways"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One task: predict the next token
#
# **Why now:** every model in the rest of the course is trained on this one task.
#
# A **token** is one piece of text. This week it is a word or a character. Week 13 shows what real models use.
#
# The **vocabulary** is the list of all different tokens.
#
# Here is our first dataset: three short sentences. The dot ends a sentence.

# %%
# CORE: the tiny text, split at the spaces.
tokens = ". the cat sat . the cat ran . the dog sat .".split()
print(len(tokens), "tokens")
print(tokens)

# %%
# PICTURE: the text as a row of chips.
draw_chips(tokens)

# %% [markdown]
# **Notice:** there are 13 tokens, and many of them repeat.
#
# Hide the token that follows ". the cat". The text itself is the teacher.

# %%
# CORE: which tokens followed the beginning ". the cat"?
beginning = [".", "the", "cat"]
after = [tokens[i + 3] for i in range(len(tokens) - 3) if tokens[i:i + 3] == beginning]
followers = {t: c / len(after) for t, c in Counter(after).items()}
print("came next:", after)
print("probabilities:", followers)

# %%
# PICTURE: the hidden token, and the prediction as bars.
draw_next(beginning, followers)

# %% [markdown]
# **Notice:** a prediction is a list of probabilities. Every other token gets 0.
#
# **Decide first.** Every position can be hidden in this way. How many examples does a text of 13 tokens give?

# %%
# CORE: one example is a beginning and its next token.
examples = [(tokens[:i], tokens[i]) for i in range(1, len(tokens))]
for start, nxt in examples[:4]:
    print(f"{' '.join(start):16s} -> {nxt}")
print("number of examples:", len(examples))

# %% [markdown]
# **Notice:** 12 examples, not 13. The first token has nothing before it. The labels are free.
#
# **Decide first.** A model gives 0.5 to "the". Then 0.4 to "cat" after "the". Then 0.5 to "sat" after "the cat".
# What probability does it give to the whole text "the cat sat"?

# %%
# CORE: the probability of a text is the product of its next-token probabilities.
steps = [0.5, 0.4, 0.5]          # the, then cat, then sat
print("probability of 'the cat sat':", round(math.prod(steps), 3))

# %% [markdown]
# This is the **chain rule of probability**. It shares only its name with the chain rule of derivatives.
# In words, P of a text is P of the first token, times P of each next token.
#
# $$P(t_1, t_2, t_3) = P(t_1) \cdot P(t_2 \mid t_1) \cdot P(t_3 \mid t_1, t_2)$$
#
# The bar $\mid$ means "after" here. There is no approximation in this formula.
#
# ## 2. A table of counts
#
# **Why now:** the last factor needs the whole beginning. Most beginnings were never seen.
#
# So we make a shortcut. A **bigram** model looks only at the last token. A **bigram** is a pair of neighbors.
#
# This shortcut is the **Markov assumption**. A run of n tokens is an **n-gram**: unigram (1), bigram (2), trigram (3).
#
# $$P(t_3 \mid t_1, t_2) \approx P(t_3 \mid t_2)$$
#
# **Decide first.** In ". the cat sat . the cat ran . the dog sat .", which tokens follow "the"?
# How often? What is the chance of "cat" after "the"?

# %%
# CORE: give every token a number. The order is the one used in the lesson.
vocab = [".", "the", "cat", "dog", "sat", "ran"]
word_id = {t: i for i, t in enumerate(vocab)}      # string to integer
print(word_id)

# %% [markdown]
# **Notice:** the table below has one row and one column for each of these 6 tokens.

# %%
# CORE: count every pair of neighbors.
N_words = torch.zeros(len(vocab), len(vocab))
for a, b in zip(tokens, tokens[1:]):               # neighbors
    N_words[word_id[a], word_id[b]] += 1
print("pairs counted:", int(N_words.sum()))
print(N_words)

# %%
# PICTURE: the count table. Rows: the last token. Columns: the next token.
draw_counts(N_words, vocab)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.zeros(6, 6)` | An empty table: a row for each token, a column for each token. |
# | `zip(tokens, tokens[1:])` | Walks over the 12 pairs of neighbors. |
# | `N_words[...] += 1` | The pair adds 1 to its own cell. |
#
# **Decide first.** We want the chance of each next token after "the". By what do we divide its row?

# %%
# CORE: divide each row by its own sum.
row_sums = N_words.sum(dim=1, keepdim=True)
P_words = N_words / row_sums
print("shape of row_sums:", tuple(row_sums.shape))
print("row sums:", row_sums.flatten())
print(P_words)

# %%
# PICTURE: the probability table. Every row adds up to 1.
draw_probs(P_words, vocab)

# %% [markdown]
# **Line by line**
#
# | Code | What it does | With our text |
# |---|---|---|
# | `N_words.sum(dim=1, ...)` | Adds along each row. | 3, 3, 2, 1, 2, 1 |
# | `keepdim=True` | Keeps the shape (6, 1), one sum beside each row. | a column |
# | `N_words / row_sums` | Divides each row by its own sum. | the row of "the": 0.67, 0.33 |
#
# As a formula, with a for the last token and b for the next:
#
# $$P(b \mid a) = \frac{\text{count}(a, b)}{\sum_c \text{count}(a, c)}$$
#
# Of all bigram tables, these divided counts make the training text most likely. That is **maximum likelihood** (week 5).

# %%
# CORE: rows add up to 1, columns do not.
print("row sums   :", P_words.sum(dim=1))
print("column sums:", P_words.sum(dim=0))
print("column of 'sat' adds up to", round(P_words[:, word_id["sat"]].sum().item(), 2))

# %% [markdown]
# **Notice:** a row is what you know. A column is what you ask about. The column of "sat" adds up to 1.50.
#
# Now score whole sentences. Each sentence starts after a dot.

# %%
# CORE: look up each pair, then multiply.
def sentence_factors(text):
    words = ["."] + text.split()
    return [P_words[word_id[a], word_id[b]].item() for a, b in zip(words, words[1:])]

for text in ["the cat sat .", "the cat ran .", "the dog sat .", "the dog ran ."]:
    f = sentence_factors(text)
    print(f"{text:15s} {[round(v, 2) for v in f]}   product {math.prod(f):.3f}")

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `["."] + text.split()` | Puts a dot in front, so the first word has a row. |
# | `P_words[...]` | Reads one cell for each pair of neighbors. |
# | `math.prod(f)` | Multiplies the factors. |
#
# "the dog ran ." gets probability 0, because that pair never came. We return to this in section 5.
#
# ### A mistake that gives no error: no `keepdim`
#
# **Decide first.** Remove `keepdim=True`. Does Python stop with an error?

# %%
# CORE: the mistake. Without keepdim, each sum lands on a column.
bad = N_words / N_words.sum(dim=1)                 # mistake
print("row sums with keepdim:   ", P_words.sum(dim=1))
print("row sums without keepdim:", bad.sum(dim=1))

# %%
# PICTURE: the wrong table. Look at the row sums.
draw_probs(bad, vocab, "Mistake: without keepdim", bad=True)

# %% [markdown]
# **Notice:** there is no error message, and the table is wrong. The row of "the" adds up to 2.00.
#
# The sums had shape (6), so PyTorch placed one over each column. This is broadcasting (week 2).
#
# ## 3. Write text
#
# **Why now:** a table of probabilities can also write.
#
# We now use characters as tokens: 26 letters, and a dot for the start and end of a name.
# Our **corpus**, a body of text used as data, is 272 place-style names. They were written for this course.

# %%
# CORE: the 272 names. This is data, so only glance at it.
names = """
aldermoor ambleton appleby ashgrove ashmere aldwick arden amberlow astley avonlea
barrowby beckford bellmere birchley blackmoor blythe bramwell brandon briarwood
broadmere bromley brookfield burnham burley byford calder camberley carrow castleby
chalford charlton cherwick cinderford claymore cliffton coldwell colmere copperhill
cranmere cresswell croftby crowley culverton dalebrook dalton danby darnley deepwell
denholm derwick dovedale drayton dunmere dunstead durley eastby eastmere edenfield
elderwick elmstead elmwood embley enderby esham evermoor fairford fallowby farnley
fenwick ferndale fernley fieldham finchley flaxton fleetwood fordham foxley foxmere
frostwick fulmer garnby garstead gatley gilden glenfield glenmoor goldwick gorsley
graceby grantham graymoor greenholm grimsley grovely gullane haddon halewick hallam
harborne hareby harrowmere hartley haverby hawkley hazelwood heatherby hedgeley
helmsby hillmere hollowell holmby honeywood hopton hornby huntley ingleby inkford
irondale ivybridge jarrow jessop juniper kelby kelmore kendale kestrel kilby kingsmere
kirkley knollwood lakeby lambourne langley larkfield laurel leafield ledbury leighton
lindale lindley linwood lochmere longford lowick luddon lyndale maplewood marlow
marshby meadowby melbury merrow middleton milford millbrook mistley moorby mossley
motley netherby newbrook newmere norley northam northwick nutley oakdale oakham
oakmere oldbury orchard ormsby otterby overton oxley paddock pebbleton pendle
pennywell peverley pickwell pinehurst plumley poolewick poppyfield portby prestwick
priory quarley quillham quinton radley ravenby redmere redwood reedham ridgeby ripley
riverby rockley rosedale rowanby rushford ryecroft saltby sandford sedgeley selwick
shadwell shelby sherwick silverdale skelby slateford snowdale somerby southam
springfield stanley starling stonebury stowell summerby sutton swanley swinford tadley
tarnby teasel thistleby thornbury thornley tideswell tilbury timberley torrow trentham
tufton underhill upham upwood verley vinehall waldron walford warley waterby wellbrook
wendover westby westmere wharfdale whinfell whitby wickham wildmoor willowby
windermoor winslow winterby withern woodbury woodley wormley wrenby wychwood yarley
yarrow yewdale yorley zelby zennor
""".split()

print(len(names), "names, for example:")
print(", ".join(names[:12]))

# %%
# CORE: hold back every fifth name for testing.
train_names = [w for i, w in enumerate(names) if i % 5 != 4]
held_names = [w for i, w in enumerate(names) if i % 5 == 4]
chars = list(".abcdefghijklmnopqrstuvwxyz")      # a list of 27 characters: the dot, then a to z
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
print(len(train_names), "for training,", len(held_names), "held back")
print("vocabulary size:", V)
mean_length = np.mean([len(w) for w in train_names])
print("mean length of a training name:", round(mean_length, 2))

# %%
# PICTURE: how long are the names?
draw_lengths(names)

# %% [markdown]
# **Notice:** most names have six to nine letters.

# %%
# CORE: every pair of the names, as two lists of numbers.
def pairs(words):
    """All bigrams as two tensors: current characters and next characters."""
    xs, ys = [], []
    for w in words:
        s = "." + w + "."
        for a, b in zip(s, s[1:]):
            xs.append(stoi[a]); ys.append(stoi[b])
    return torch.tensor(xs), torch.tensor(ys)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `s = "." + w + "."` | A dot marks the start and the end. |
# | `zip(s, s[1:])` | Every pair of neighbors in the name. |
# | `xs`, `ys` | The number of the last character, and of the next one. |

# %%
# CORE: the pairs of both groups of names.
x, y = pairs(train_names)
x_held, y_held = pairs(held_names)
print("training pairs:", len(x), "  held-back pairs:", len(x_held))
print(train_names[0], "->", [chars[a] + chars[b] for a, b in zip(x[:9], y[:9])])

# %% [markdown]
# `topk(5)` finds the 5 largest numbers. It gives two things: `.values` holds the numbers, and `.indices` holds their places.

# %%
# CORE: count the training pairs, as before.
N = torch.zeros(V, V)
for a, b in zip(x.tolist(), y.tolist()):
    N[a, b] += 1
top = N.flatten().topk(5)
for c, i in zip(top.values.tolist(), top.indices.tolist()):
    print(chars[i // V] + chars[i % V], int(c))

# %% [markdown]
# **Read the last lines.** `N.flatten().topk(5)` finds the 5 largest counts of the table: `.values` holds the counts, and `.indices` holds their places in the table laid out as one long row.

# %%
# PICTURE: the whole count table.
draw_heatmap(N, chars)

# %% [markdown]
# **Notice:** the dot row shows how names begin. The dot column shows how they end, most often in "y", "e", "d" and "n".
#
# After "q" comes "u" every time. Many cells are empty.
#
# The star in `zip(*...)` hands the items of a list over as separate inputs (week 8). So `zip` gets two lists, and it gives pairs.

# %%
# CORE: divide each row by its sum, and read two rows.
P = N / N.sum(dim=1, keepdim=True)
print("every row sums to 1:", torch.allclose(P.sum(dim=1), torch.ones(V)))
for c in ".qb":
    best = P[stoi[c]].topk(5)
    row = [(chars[i], round(p, 2)) for p, i in zip(*[t.tolist() for t in best])]
    print(f"after '{c}':", row)
print("empty cells:", f"{(N == 0).float().mean():.0%}")

# %% [markdown]
# **Read the long line.** `best` has two parts: the 5 largest probabilities and their places. The star in `zip(*...)` hands these two lists to `zip` as two inputs, so each probability `p` comes with its place `i`.
#
# **Notice:** the row of "." says how names begin: "w", "s", "h", "c" lead. More than half of all cells are empty.
#
# ### Draw by chance
#
# **Sampling** means drawing a token by chance, with the probabilities of a row.
#
# **Decide first.** A row gives a 0.5, b 0.3 and c 0.2. They lie in this order from 0 to 1.
# The random number is 0.65. Which character is drawn?

# %%
# CORE: the draw by hand. Find the segment that holds the number.
def pick(row, number):
    ends = torch.cumsum(row, dim=0)          # where each segment ends
    return int((ends <= number).sum())       # segments that end before the number

small = "abc"[pick(torch.tensor([0.5, 0.3, 0.2]), 0.65)]
print("a 0.5, b 0.3, c 0.2, and the number 0.65 draws:", small)
number = torch.rand(1, generator=torch.Generator().manual_seed(12)).item()
first = chars[pick(P[0], number)]
print(f"random number {number:.2f} draws the first letter '{first}'")

# %%
# PICTURE: the same draw on the row of the dot.
draw_strip(P[0], chars, number)

# %% [markdown]
# **Notice:** b covers 0.5 to 0.8, so 0.65 draws b. A wide segment is hit more often.
#
# Then look up the row of the drawn character, and draw again. Stop when the dot is drawn.

# %%
# CORE: the loop that writes one name.
def sample(P, g, max_len=20):
    out, i = "", 0                           # start after a dot
    while len(out) < max_len:
        i = torch.multinomial(P[i], 1, generator=g).item()
        if i == 0:                           # the dot ends the name
            break
        out += chars[i]
    return out

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `P[i]` | Looks up the row of the last character. |
# | `torch.multinomial(...)` | Draws one number with those probabilities. |
# | `out += chars[i]` | Appends the character. |
#
# A model that feeds on its own output is **autoregressive**.
#
# **Decide first.** What if we always take the most likely character, with no chance?

# %%
# CORE: always take the largest probability in the row.
i, name = 0, ""
for _ in range(10):
    i = int(P[i].argmax())
    if i == 0:
        break
    name += chars[i]
print("greedy name:", name, "(the same every time)")

# %% [markdown]
# **Notice:** it writes "win" every time. Chance gives variety. Week 22 returns to this.
#
# Now compare three models in the same loop. Two of them are weaker on purpose.

# %%
# CORE: two weaker tables. One ignores all letters, one ignores the last letter.
uniform = torch.full((V, V), 1 / V)
single = (N.sum(dim=0) / N.sum()).expand(V, V)     # how common each character is
tables = [("uniform", uniform), ("single letters", single), ("bigram", P)]
e_count, total = int(N[:, stoi["e"]].sum()), int(N.sum())
print("'e' is the next character", e_count, "times out of", total)

# %%
# CORE: seven names from each model.
for label, table in tables:
    g = torch.Generator().manual_seed(4)
    print(f"{label:15s}", [sample(table, g) for _ in range(7)])

# %% [markdown]
# **Notice:** the uniform model writes letter soup. The single-letter model mixes the right letters in any order.
#
# The bigram model writes parts you can say aloud, such as "by". Nobody programmed this. It is all in the table.

# %%
# CORE: how many of its pairs never occur in the training names?
for label, table in tables:
    g = torch.Generator().manual_seed(4)
    a, b = pairs([sample(table, g) for _ in range(200)])
    print(f"{label:15s} pairs never seen: {(N[a, b] == 0).float().mean():.0%}")

# %% [markdown]
# **Notice:** the bigram model writes 0% unseen pairs. A pair with count 0 has probability 0.
#
# ## 4. Score the model: surprise
#
# **Why now:** names that look good are not a measurement.
#
# **Decide first.** The four tokens of "the cat sat ." get these probabilities: 1, 2/3, 1/2 and 1.
# What probability does the whole sentence get?

# %%
# CORE: try 1. Multiply the probabilities.
probs = sentence_factors("the cat sat .")
print("probabilities:", [round(p, 2) for p in probs])
print("product:", round(math.prod(probs), 3))

# %% [markdown]
# **Notice:** for four tokens the product is easy. Now try the first 200 characters of the names.

# %%
# CORE: the product of 200 probabilities.
p200 = P[x[:200], y[:200]]
print("product as PyTorch computes it:", torch.prod(p200).item())
print(f"its true size: about 10 to the power {torch.log10(p200).sum().item():.0f}")

# %% [markdown]
# **Notice:** the true number is too small to store here, so it becomes 0. A long text always does this.
#
# **Try 2:** take logs, so a product becomes a sum. Flip the sign, so larger means worse.
# The number $-\ln p$ is the **surprise** of a token.
#
# **Decide first.** Which token surprised the model more: "cat" after "the" (0.67), or "sat" after "cat" (0.50)?

# %%
# CORE: the surprise of each token, then the sum and the average.
surprise = [abs(math.log(p)) for p in probs]          # same as -ln p, since p <= 1
print("surprise:", [round(s, 2) for s in surprise])
print("sum     :", round(sum(surprise), 2))
print("average :", round(sum(surprise) / len(surprise), 2))

# %%
# PICTURE: one red bar of surprise for each token.
draw_surprise("the cat sat .".split(), probs, "the cat sat .")

# %% [markdown]
# **Notice:** a sure token (p = 1) has surprise 0. A token with p = 0.5 has 0.69. With p = 0.01 it is 4.6.
#
# The average surprise is the **average negative log-likelihood**, written NLL.
#
# $$\text{NLL} = -\frac{1}{n} \sum_{i=1}^{n} \ln p_i$$
#
# Here n is the number of tokens, and p is the probability of each token that really came.
# This is the **cross-entropy** of week 5.
#
# ### Perplexity
#
# **Decide first.** A model gives each of 27 characters the same chance. What is e to its average surprise?

# %%
# CORE: perplexity is e to the average surprise.
print("27 equal characters:", round(math.exp(math.log(27)), 2))
nll_cat = sum(surprise) / len(surprise)
print("'the cat sat .'    :", round(math.exp(nll_cat), 2))

# %% [markdown]
# **Notice:** **perplexity** is a number of equal choices. 27 characters give 27. Our sentence gives 1.32: between one and two choices.
#
# Compare perplexities only with the same tokens and the same test text.
#
# **Decide first.** Which of the four sentences has an infinite surprise?

# %%
# CORE: average surprise of the four sentences. A zero gives infinity.
for text in ["the cat sat .", "the cat ran .", "the dog sat .", "the dog ran ."]:
    f = sentence_factors(text)
    mean = sum(-math.log(p) if p > 0 else math.inf for p in f) / len(f)
    print(f"{text:15s} NLL {mean:.2f}   perplexity {math.exp(mean):.2f}")

# %%
# PICTURE: the sentence with a zero.
text = "the dog ran ."
draw_surprise(text.split(), sentence_factors(text), text)

# %% [markdown]
# **Notice:** one pair with probability 0 gives surprise ∞. The whole sentence scores ∞.
#
# ### Score the names

# %%
# CORE: the same loss for any table and any list of pairs.
def nll(P, x, y):
    return -P[x, y].log().mean().item()

print(f"{'model':15s} {'NLL':>6s} {'perplexity':>11s}      (training names)")
for label, table in tables:
    loss = nll(table, x, y)
    print(f"{label:15s} {loss:6.3f} {math.exp(loss):11.2f}")
print("ln(27) =", round(math.log(27), 3))

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `P[x, y]` | For every pair, the probability the table gave to the next character. |
# | `.log().mean()` | The average log. The minus sign turns it into surprise. |
# | `math.exp(loss)` | The perplexity. |
#
# The uniform model scores exactly ln 27: as unsure as picking from all 27 characters.
# The bigram model behaves as if it had about 9 equal choices at each step.
#
# Where is the model surprised? Look at single names.

# %%
# CORE: the probability the model gave to each character of a name.
def name_probs(P, word):
    s = "." + word + "."
    return [P[stoi[a], stoi[b]].item() for a, b in zip(s, s[1:])]

for word in ["willowby", "maplemoor", "zqxj"]:
    s = [-math.log(p) if p > 0 else math.inf for p in name_probs(P, word)]
    mean = sum(s) / len(s)
    print(f"{word:10s} {[round(v, 1) for v in s]}")
    print(f"{'':10s} mean {mean:.2f}")

# %%
# PICTURE: surprise, character by character. Dashed line: the uniform model, 3.30.
draw_names_surprise([(w, w, name_probs(P, w)) for w in ["maplemoor", "zqxj"]])

# %% [markdown]
# **Notice:** in "maplemoor", the "m" after "e" surprises most. In "zqxj", "q" after "z" was never counted. So its bar is infinite.
#
# Do the held-back names contain pairs like that?

# %%
# CORE: maplemoor's exact numbers, and the held-back names.
maple = -np.log(name_probs(P, "maplemoor")).mean()
print(f"maplemoor: mean surprise {maple:.2f}, perplexity {math.exp(maple):.1f}")
print("NLL on held-back names:", nll(P, x_held, y_held))

# %%
# CORE: which pairs were never seen in training?
unseen = (P[x_held, y_held] == 0)
found = sorted({chars[a] + chars[b] for a, b in zip(x_held[unseen], y_held[unseen])})
print("unseen:", int(unseen.sum()), "of", len(x_held), "held-back pairs")
print("for example", found[:12])

# %% [markdown]
# **Notice:** 22 held-back pairs have probability 0. So the held-back score is infinite.
#
# ## 5. Zeros, and how to smooth them
#
# **Why now:** one pair that was never seen makes a whole text impossible.
#
# **Add-k smoothing** adds the number k to every count, before dividing.
#
# **Decide first.** "dog" was followed once by "sat" and never by "ran". There are 6 tokens.
# With k = 1, what is P(ran | dog)?

# %%
# CORE: add k to every count, then divide each row.
def smooth(N, k):
    M = N + k
    return M / M.sum(dim=1, keepdim=True)

row = smooth(N_words, 1)[word_id["dog"]]
print("P(ran | dog) with k = 1:", round(row[word_id["ran"]].item(), 3))

# %% [markdown]
# **Notice:** it is 1/7, that is (0 + 1) ÷ (1 + 6). The pair is unlikely, and no longer impossible.
#
# Now one cell of the names table, with k = 0.1.

# %%
# CORE: one cell, "q" after "z", by hand.
k = 0.1
count, row_total = N[stoi["z"], stoi["q"]].item(), N[stoi["z"]].sum().item()
print("count of 'zq':", count, "  row of 'z' holds", row_total)
print("probability:", round((count + k) / (row_total + V * k), 3))

# %% [markdown]
# **Notice:** the bottom is the row sum plus k for each of the V = 27 characters. So the row still adds up to 1.
#
# $$P(b \mid a) = \frac{\text{count}(a, b) + k}{\sum_c \text{count}(a, c) + kV}$$

# %%
# CORE: "zqxj" again, with k = 0.1.
z = -np.log(name_probs(smooth(N, 0.1), "zqxj"))
print("surprise:", np.round(z, 1).tolist())
print("perplexity:", round(math.exp(z.mean()), 1))

# %%
# PICTURE: before and after smoothing. No bar is infinite now.
draw_names_surprise([("zqxj, k = 0", "zqxj", name_probs(P, "zqxj")),
                     ("zqxj, k = 0.1", "zqxj", name_probs(smooth(N, 0.1), "zqxj"))])

# %% [markdown]
# A larger k makes every row flatter. Here is the row of "q" for three values of k.

# %%
# PICTURE: the row of "q". Smoothing moves probability to the empty cells.
draw_rows([smooth(N, k)[stoi["q"]] for k in [0.01, 0.1, 1]], chars,
          ["row of 'q', k = 0.01", "row of 'q', k = 0.1", "row of 'q', k = 1"])

# %% [markdown]
# **Decide first.** The 54 held-back names were not counted. Which k is best for them: 0, a small k, or the largest k?

# %%
# CORE: eleven values of k, scored on both groups of names.
ks = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
ppl_train = [math.exp(nll(smooth(N, k), x, y)) for k in ks]
ppl_held = [math.exp(nll(smooth(N, k), x_held, y_held)) for k in ks]
for k, a, b in zip(ks, ppl_train, ppl_held):
    print(f"k = {k:<5}  training {a:6.2f}   held-back {b:6.2f}")
best_k = ks[ppl_held.index(min(ppl_held))]
print("best k on the held-back names:", best_k, "  perplexity", round(min(ppl_held), 2))

# %%
# PICTURE: perplexity for every k.
draw_k(ks, ppl_train, ppl_held)

# %% [markdown]
# **Notice:** on the training names, smoothing only makes things worse. On held-back names, a small k is best.
#
# So choose k on text the model did not count (week 9).
#
# ## 6. Why n-grams run out
#
# **Why now:** if one token of memory helps, why not five?
#
# **Decide first.** There are 27 characters. How many different pairs can exist? How many runs of three?

# %%
# CORE: the number of possible runs grows very fast.
for n in range(1, 6):
    print(f"runs of {n}: {27 ** n:>12,d}")
print("pairs in the training names:", f"{len(x):,d}")

# %% [markdown]
# **Notice:** 1,823 pairs cannot fill millions of cells. With 50,000 words there are 2.5 billion possible pairs.
#
# An n-gram model looks at the last n − 1 characters. A dictionary holds one `Counter` for each such beginning.
#
# `defaultdict(Counter)` is a dictionary that makes an empty `Counter` by itself when a new key is asked for. So no line has to check whether the key is already there.

# %%
# CORE: one n-gram model, for any n. This is one definition.
class NGram:
    def __init__(self, words, n, k=0.1):
        self.n, self.k = n, k
        self.table = defaultdict(Counter)
        for context, c in self.split(words):
            self.table[context][c] += 1

    def split(self, words):
        """Every (context, next character) in a list of names."""
        out = []
        for w in words:
            s = "." * (self.n - 1) + w + "."
            out += [(s[i - self.n + 1:i], s[i]) for i in range(self.n - 1, len(s))]
        return out

    def prob(self, context, c):
        row = self.table.get(context, Counter())
        return (row[c] + self.k) / (sum(row.values()) + self.k * V)

    def perplexity(self, words):
        items = self.split(words)
        return math.exp(-sum(math.log(self.prob(a, c)) for a, c in items) / len(items))

    def unseen(self, words):
        items = self.split(words)
        return sum(self.table.get(a, Counter())[c] == 0 for a, c in items) / len(items)

    def generate(self, g):
        """Sample from the raw counts, so only pairs seen in training can occur."""
        s, out = "." * (self.n - 1), ""
        while len(out) < 20:
            row = self.table[s[len(s) - self.n + 1:]]
            counts = torch.tensor(list(row.values()), dtype=torch.float)
            c = list(row)[torch.multinomial(counts, 1, generator=g).item()]
            if c == ".":
                break
            out += c
            s += c
        return out

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `__init__` | Counts what followed each beginning of n − 1 characters. |
# | `defaultdict(Counter)` | The table. A new beginning gets an empty `Counter` by itself. |
# | `split` | Cuts names into pairs of (beginning, next character). |
# | `prob` | Add-k smoothing, for one next character. |
# | `perplexity` | e to the average surprise. |
# | `unseen` | The share of runs that training never showed. |
# | `generate` | The writing loop of section 3, with a longer memory. |
#
# **Decide first.** The 6-gram model remembers five characters. On held-back names, is it the best of the six?

# %%
# CORE: build six models and measure them.
ns = list(range(1, 7))
models = {n: NGram(train_names, n) for n in ns}
print(" n   possible n-grams   unseen in held-back   perplexity: training   held-back")
for n, m in models.items():
    print(f"{n:2d} {27 ** n:18,d} {m.unseen(held_names):21.0%}"
          f" {m.perplexity(train_names):23.2f} {m.perplexity(held_names):11.2f}")

# %%
# PICTURE: unseen runs, and perplexity on both groups of names.
draw_limits(ns, [models[n].unseen(held_names) for n in ns],
            [models[n].perplexity(train_names) for n in ns],
            [models[n].perplexity(held_names) for n in ns])

# %% [markdown]
# **Notice:** the best n on held-back names is 3. On training names, perplexity falls to 3.91 at n = 4, then rises a little.
#
# The 6-gram is worse on held-back names (18.47) than the bigram (10.96). This is overfitting (week 9).
#
# Now let the models write. Which names are copies of training names?

# %%
# CORE: 200 names from five of the models.
made = {}
for n in [1, 2, 3, 4, 6]:
    g = torch.Generator().manual_seed(1)
    made[n] = [models[n].generate(g) for _ in range(200)]
    print(f"n = {n}: {', '.join(made[n][:6])}")

# %%
# CORE: the share of copies.
copies = {n: sum(w in train_names for w in words) / 200 for n, words in made.items()}
for n, share in copies.items():
    print(f"n = {n}: copies of training names: {share:.0%}")

# %%
# PICTURE: the share of copies for each n.
draw_copies(list(copies), list(copies.values()))

# %% [markdown]
# **Notice:** the names look better as n grows, because the model recites them. Good samples are not proof.
#
# Always check for copies, and always use held-back names.
#
# A table also has no sense of similarity. It learns each cell alone.
# So "the cat sat" teaches nothing about "the dog sat". Weeks 14 and 15 repair this.
#
# ## 7. The same model, by gradient descent
#
# **Why now:** before the table goes, see that it is a network of the smallest kind.
#
# A **one-hot vector** is all zeros with a single 1. It marks one character.
# Multiply it by a 27 × 27 matrix of weights, W.

# %%
# CORE: one-hot times W picks out one row of W.
W_demo = torch.randn(V, V, generator=torch.Generator().manual_seed(0))
one_hot = F.one_hot(x[:5], V).float()
print("one-hot input:", tuple(one_hot.shape))
print("same as picking rows:", torch.allclose(one_hot @ W_demo, W_demo[x[:5]]))

# %%
# PICTURE: the one-hot vector picks a row.
draw_onehot(chars, stoi["m"], W_demo)

# %% [markdown]
# The row is used as **logits**: raw scores. Softmax turns them into probabilities.
#
# So the network is `logits = W[x]`. `F.cross_entropy` does softmax, then the average surprise.
#
# Before training, W holds only zeros. **Decide first.** What is the loss then?

# %%
# CORE: the training loop, as one function.
def train(steps, lr=20, strength=0.0):
    W = torch.zeros(V, V, requires_grad=True)
    losses = [F.cross_entropy(W[x], y).item()]
    for step in range(steps):
        loss = F.cross_entropy(W[x], y) + strength * (W ** 2).mean()
        loss.backward()
        with torch.no_grad():
            W -= lr * W.grad
        W.grad = None
        losses.append(F.cross_entropy(W[x], y).item())
    return W.detach(), losses

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `torch.zeros(..., requires_grad=True)` | W starts at zero. PyTorch tracks its gradient. |
# | `W[x]` | The row of each current character, the same as one-hot times W. |
# | `F.cross_entropy(W[x], y)` | Softmax, then the average NLL. |
# | `strength * (W ** 2).mean()` | Weight decay. With `strength=0.0` it adds nothing. |
# | `loss.backward()` | Computes the gradient. |
# | `W -= lr * W.grad` | One step downhill. |
# | `W.grad = None` | Clears the old gradient. |

# %%
# CORE: the first steps.
_, first = train(10)
print(f"all zeros  : {first[0]:.3f}   (ln 27 = {math.log(27):.3f})")
print(f"after  1   : {first[1]:.3f}")
print(f"after 10   : {first[10]:.3f}")

# %% [markdown]
# **Decide first.** We go on for hundreds of steps. Can the loss fall under the loss of the count table?

# %%
# CORE: 500 steps.
W, losses = train(500)
target = nll(P, x, y)
print(f"after 500 steps {losses[-1]:.3f},  count table {target:.3f}")
close = next(i for i, v in enumerate(losses) if v - target < 0.05)
print("first step within 0.05 of the count table:", close)

# %%
# PICTURE: the loss at every step, and the count table as a dashed line.
draw_losses(losses, target)

# %% [markdown]
# **Notice:** the loss cannot go under the dashed line. The divided counts are the best bigram table for this text.
#
# The step size of 20 looks large next to week 9. The loss averages 1,823 pairs, so each row of W gets a small share.
#
# Are the two models the same, row by row?

# %%
# CORE: compare the rows of "a" and "q".
learned = torch.softmax(W, dim=1)
for c in "aq":
    top3 = P[stoi[c]].topk(3).indices.tolist()
    for label, table in [("counted", P), ("learned", learned)]:
        row = table[stoi[c]]
        print(f"after '{c}', {label}:", [f"{chars[i]} {row[i]:.3f}" for i in top3])

# %%
# PICTURE: the row of "a", counted and learned.
draw_compare(P[stoi["a"]], learned[stoi["a"]], chars, "a")

# %% [markdown]
# **Notice:** the row of "a" is almost equal. "q" is rare, so its row learns more slowly.
#
# ### Push much further
#
# A bigger step and three times as many steps bring the two tables closer.

# %%
# CORE: 1,500 steps with a step size of 50.
W_long, long_losses = train(1500, lr=50)
learned_long = torch.softmax(W_long, dim=1)
print(f"loss {long_losses[-1]:.4f},  count table {target:.4f}")
gap = (learned_long - P).abs()
print("largest difference between two cells:", round(gap.max().item(), 3))
busy = N.sum(dim=1) > 30                               # rows with many examples
print("rows with many examples:", round(gap[busy].max().item(), 3))

# %%
# CORE: the row of "b", counted and learned.
for label, table in [("counted", P), ("learned", learned_long)]:
    row = table[stoi["b"]]
    best = row.topk(4).indices.tolist()
    print(f"after 'b', {label}:", [f"{chars[i]} {row[i]:.2f}" for i in best])
b_row = N[stoi["b"]]
print("counts of 'be' and 'bl':", int(b_row[stoi["e"]]), int(b_row[stoi["l"]]))

# %% [markdown]
# **Notice:** the large probabilities agree. The fourth place is a tie: "e" and "l" follow "b" equally often.
#
# ### Weight decay plays the role of smoothing
#
# Zero weights mean equal probabilities. So pulling W towards zero flattens every row, as add-k does (week 11).

# %%
# CORE: train with a pull towards zero, for several strengths.
print("penalty   perplexity: training   held-back")
for strength in [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]:
    Q = torch.softmax(train(400, lr=50, strength=strength)[0], dim=1)
    print(f"{strength:7.2f} {math.exp(nll(Q, x, y)):23.2f}"
          f" {math.exp(nll(Q, x_held, y_held)):11.2f}")
print(f"best add-k table: {min(ppl_held):.2f} on the held-back names")

# %% [markdown]
# **Notice:** a little pull helps on new names. A lot is bad for everything. Smoothing behaved the same way.
#
# Counting ends where the table ends. Gradient descent works for any network that gives logits.
#
# ## Recap: the page to keep
#
# | Idea | Formula or rule |
# |---|---|
# | Bigram probability | count of the pair ÷ sum of the row |
# | Writing text | look up the row of the last token, draw, append, repeat |
# | NLL (the loss) | average of $-\ln p$ at the tokens that came |
# | Perplexity | $e^{\text{NLL}}$, a number of equal choices |
# | Add-k smoothing | (count + k) ÷ (row sum + kV) |
#
# - A language model gives a probability to every possible next token.
# - A bigram model is a table of counts, divided row by row.
# - Sampling in a loop turns a next-token model into a text generator.
# - Perplexity is the exponential of the loss. Lower is better.
# - Smoothing removes zeros. Held-back data chooses how much.
# - Longer n-grams copy the training text and fail on new text.
#
# A one-layer network trained with cross-entropy arrives at the count table.
# In week 15 it gets embeddings and hidden layers. The loss, the loop and the held-back test stay.
#
# Next: open the practice notebook and write these pieces yourself.
