# %% [markdown]
# # Week 5 · Probability and information
#
# One sentence carries this week: **the cat sat on the …** Which word comes next? Nobody knows, but some words are more likely.
#
# A model answers with a **chance** for each word. **Probability** is another word for chance. Formulas use the word probability.
#
# You will go through four stops.
#
# 1. **Chances:** draw words, and see what many draws do.
# 2. **Evidence:** change the chances when you learn something.
# 3. **From scores to chances:** turn any numbers into chances.
# 4. **Surprise:** measure how good the chances are.
#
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
# | Blue | a chance, the truth |
# | Orange (amber) | the model's number: a score or a belief |
# | Red (rose) | surprise, the price, and also a mistake, marked with the word |
# | Teal | what you know: the cases that match, and counts of real draws |
# | Violet | a spread: how far results lie from their average |
# | Green | right, fixed |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Sum along an axis (week 2):** add up the rows or the columns of an array.
# - **Matrix (week 3):** a grid of numbers. It turns a list of numbers into a new list.
# - **Slope and derivative (week 4):** how much the output moves for a small nudge of the input.
# - **The number e (week 4):** about 2.718. In NumPy, `np.exp(x)` is e to the power x.
# - **Logarithm:** it asks a power question backwards. $\log_2 8 = 3$, because $2^3 = 8$.
#
# Only NumPy and matplotlib are needed. The random draws here come from NumPy, so they differ from the draws on the lesson page.

# %%
# CORE: load the two libraries, and fix the random draws.
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)        # seed 0: the same draws on every run
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, ROSE, TEAL = "#2747D4", "#C77700", "#C62F45", "#0B8A94"
GREEN, GRAY, INK = "#17694A", "#8A92A6", "#1D2233"
VIOLET = "#7A3FC4"
plt.rcParams.update({"figure.dpi": 100, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _labels(ax, x, y, title):
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)


def _bars(ax, names, values, color, title, ylabel="chance", fmt="{:.2f}", top=1.0,
          hatch=None):
    ax.bar(names, values, color=color, hatch=hatch, edgecolor="white")
    for i, v in enumerate(values):
        ax.text(i, v + 0.02 * top, fmt.format(v), ha="center", fontsize=9)
    ax.set_ylim(0, 1.12 * top)
    _labels(ax, "next word", ylabel, title)


def draw_ruler(names, p):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.4),
                             gridspec_kw={"height_ratios": [3, 1]})
    _bars(axes[0], names, p, BLUE, "The chances of four words", top=0.55)
    axes[0].set_xlabel("")
    left = 0
    for i, (name, share) in enumerate(zip(names, p)):
        axes[1].barh(0, share, left=left, color=BLUE, alpha=1 - 0.2 * i,
                     edgecolor="white", lw=2)
        axes[1].text(left + share / 2, 0, name, ha="center", va="center",
                     color="white" if i < 2 else INK, fontweight="bold")
        left += share
    axes[1].set_xlim(0, 1)
    axes[1].set_yticks([])
    axes[1].set_xticks([0, 0.5, 0.75, 0.9, 1])
    _labels(axes[1], "u, from 0 to 1", "", "The same bars, end to end: a ruler")
    plt.tight_layout()
    plt.show()


def draw_runs(runs, expected):
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for k, values in enumerate(runs):
        n = np.arange(1, len(values) + 1)
        ax.plot(n, np.cumsum(values) / n, lw=1.2,
                color=[BLUE, TEAL, GREEN, GRAY][k], ls=["-", "--", "-.", ":"][k])
    ax.axhline(expected, color=INK, lw=1, label=f"expectation {expected:.2f}")
    ax.set_xscale("log")
    ax.legend(loc="upper right")
    _labels(ax, "number of draws", "average letters so far",
            "Four separate runs, one destination")
    plt.show()


def draw_days(days):
    """days: [[rain cloudy, rain clear], [dry cloudy, dry clear]]."""
    rain_cloudy, rain_clear = days[0]
    dry_cloudy, dry_clear = days[1]
    cells = ([(True, True)] * rain_cloudy + [(False, True)] * dry_cloudy
             + [(True, False)] * rain_clear + [(False, False)] * dry_clear)
    panels = [("All 100 days", lambda r, c: True),
              ("Keep: cloudy mornings", lambda r, c: c),
              ("Keep: rainy days", lambda r, c: r)]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
    for ax, (title, keep) in zip(axes, panels):
        for i, (rain, cloudy) in enumerate(cells):
            x, y = i % 10, 9 - i // 10
            if keep is not panels[0][1] and keep(rain, cloudy):
                ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fc="#CFECEE"))
            ax.scatter(x, y, s=45, marker="o" if rain else "s",
                       color=BLUE if rain else GRAY,
                       alpha=1 if keep(rain, cloudy) else 0.15)
        ax.set_title(title, color=INK if title.startswith("All") else TEAL)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-0.6, 9.6)
        ax.set_ylim(-0.6, 9.6)
    fig.text(0.5, 0.04, "blue circle: rain later    gray square: dry    "
             "the 38 cloudy mornings are drawn first", ha="center")
    plt.show()


def draw_people():
    ill = np.arange(1000) < 10
    positive = np.zeros(1000, dtype=bool)
    positive[:9] = True                    # 9 of the 10 ill people
    positive[10:10 + 89] = True            # 89 of the 990 healthy people
    x, y = np.arange(1000) % 40, 24 - np.arange(1000) // 40
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    groups = [(ill & positive, "s", TEAL, "ill, test positive: 9"),
              (ill & ~positive, "s", INK, "ill, test negative: 1"),
              (~ill & positive, "o", TEAL, "healthy, test positive: 89"),
              (~ill & ~positive, "o", "#D5D8E0", "healthy, test negative: 901")]
    for mask, mark, color, name in groups:
        ax.scatter(x[mask], y[mask], s=22, marker=mark, color=color, label=name)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=2)
    ax.set_title("1,000 people: squares are ill, circles are healthy")
    ax.axis("off")
    plt.show()


def draw_spreads(lists):
    """lists: list of (title, numbers). The bar shows one standard deviation to each side."""
    fig, axes = plt.subplots(len(lists), 1, figsize=(6.8, 3.4), sharex=True)
    for ax, (title, numbers) in zip(axes, lists):
        numbers = np.asarray(numbers, dtype=float)
        mean, sigma = numbers.mean(), numbers.std()
        height = {}
        for x in numbers:                       # equal numbers stand on each other
            height[x] = height.get(x, 0) + 1
            ax.scatter(x, height[x], s=130, color=BLUE, zorder=3)
        ax.plot([mean - sigma, mean + sigma], [0.3, 0.3], color=VIOLET, lw=7,
                solid_capstyle="butt")
        ax.axvline(mean, color=GRAY, ls="--", lw=1)
        ax.set_title(f"{title}: average {mean:.0f}, standard deviation {sigma:.0f}")
        ax.set_xlim(-0.2, 6.2)
        ax.set_ylim(0, 2.7)
        ax.set_yticks([])
    axes[-1].set_xlabel("value    (violet bar: one standard deviation to each side)")
    plt.tight_layout()
    plt.show()


def draw_piles(averages, mean, sigma):
    """averages: a dictionary, number of draws -> many averages."""
    fig, axes = plt.subplots(1, len(averages), figsize=(11, 3), sharex=True)
    for ax, (n, a) in zip(axes, averages.items()):
        step = {1: 1, 2: 0.5, 10: 0.1}.get(n, 0.04)
        edges_ = np.arange(3 - step / 2, 5 + step, step)
        ax.hist(a, bins=edges_, weights=np.full(len(a), 1 / len(a)), color=TEAL,
                edgecolor="white", lw=0.4)
        if n >= 10:                             # the bell curve over the pile
            x, s = np.linspace(2.9, 5.1, 500), sigma / np.sqrt(n)
            ax.plot(x, step * np.exp(-((x - mean) / s) ** 2 / 2) / (s * np.sqrt(2 * np.pi)),
                    color=VIOLET, lw=2)
        ax.set_title("one draw" if n == 1 else f"average of {n} draws")
        ax.set_xlim(2.4, 5.6)
        ax.set_xlabel("letters")
    axes[0].set_ylabel("share of the 2,000")
    plt.tight_layout()
    plt.show()


def draw_temperature(names, z, temperatures):
    fig, axes = plt.subplots(1, len(temperatures), figsize=(10, 2.9), sharey=True)
    for ax, T in zip(axes, temperatures):
        _bars(ax, names, softmax(z, T), BLUE, f"T = {T}")
        ax.set_xlabel("next word")
    for ax in axes[1:]:
        ax.set_ylabel("")
    plt.tight_layout()
    plt.show()


def draw_surprise():
    chance = np.linspace(0.05, 1, 300)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(chance, -np.log2(chance), color=ROSE, lw=2.5)
    for c, name in [(1, "1: 0 bits"), (0.5, "1/2: 1 bit"), (0.25, "1/4: 2 bits"),
                    (0.125, "1/8: 3 bits")]:
        ax.scatter([c], [-np.log2(c)], color=ROSE, s=40, zorder=3)
        ax.text(c + 0.02, -np.log2(c) + 0.12, name)
    ax.set_xlim(0, 1.18)
    _labels(ax, "chance of what happened", "surprise in bits",
            "Rare things surprise more")
    plt.show()


def draw_worlds(names, worlds):
    """worlds: list of (title, chances)."""
    fig, axes = plt.subplots(1, len(worlds), figsize=(4.8 * len(worlds), 2.9),
                             sharey=True, squeeze=False)
    for ax, (title, p) in zip(axes[0], worlds):
        _bars(ax, names, p, BLUE, title)
    for ax in axes[0, 1:]:
        ax.set_ylabel("")
    plt.tight_layout()
    plt.show()


def draw_two_beliefs(names, p, q):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3), sharey=True)
    _bars(axes[0], names, p, BLUE, "The world p", top=0.6)
    _bars(axes[1], names, q, AMBER, "The model q (its belief)", top=0.6, hatch="//")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.show()


def draw_flips(flips):
    fig, ax = plt.subplots(figsize=(6.4, 1.3))
    for i, f in enumerate(flips):
        ax.scatter(i, 0, s=520, marker="o" if f == "H" else "s",
                   color=BLUE if f == "H" else GRAY)
        ax.text(i, 0, f, ha="center", va="center", color="white", fontweight="bold")
    ax.set_xlim(-0.6, len(flips) - 0.4)
    ax.set_title("Ten flips of the bent coin")
    ax.axis("off")
    plt.show()


def draw_loss(tries, losses, best):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.scatter(tries, losses, s=3, color=ROSE)
    ax.axvline(best, color=GREEN, ls="--", label="7 / 10")
    ax.set_ylim(0, 3)
    ax.legend()
    _labels(ax, "theta, the chance of heads", "average surprise (nats)",
            "Every dot is one guess")
    plt.show()


def draw_table(table, chars):
    names = ["space" if c == " " else c for c in chars]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    image = ax.imshow(table, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    fig.colorbar(image, label="chance")
    _labels(ax, "next letter", "this letter", "One distribution in each row")
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. A distribution and a sampler
#
# **Why now:** a model must answer "what comes next?" when several answers are possible. It gives each one a chance.
#
# Here are four words that can follow "the cat sat on the". The chances are invented, as on the lesson page.

# %%
# CORE: four words and their chances.
words = ["mat", "sofa", "floor", "roof"]
p = np.array([0.50, 0.25, 0.15, 0.10])
print("no chance below 0:", (p >= 0).all(), "  sum:", p.sum())

# %% [markdown]
# The next word is not fixed in advance. Such a quantity is a **random variable**. A **distribution** gives every possible outcome a chance.
#
# A distribution over a list of separate choices, like these words, is **categorical**.
#
# **Keep this:** no chance is below 0, and together the chances sum to 1.
#
# To **sample** means to draw one outcome with these chances. Lay the chances end to end. They make a ruler of length 1.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_ruler(words, p)

# %% [markdown]
# Now draw a random number `u` from 0 to 1. The word is the stretch that `u` lands in. `np.cumsum` adds up as it goes. It gives the right end of each stretch.

# %%
# CORE: the right end of each stretch.
edges = np.cumsum(p)
print("right ends:", edges)

# %% [markdown]
# Where does $u = 0.62$ land? Say the word before you run the next cell.

# %%
# CORE: find the stretch that holds u.
def sample(p, u):
    """Number of the stretch of the ruler that holds u (0 is the first)."""
    return int(np.searchsorted(np.cumsum(p), u, side="right"))

for u in [0.10, 0.62, 0.80, 0.95]:
    print(f"u = {u:.2f}  ->  {words[sample(p, u)]}")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.cumsum(p)` | The right ends: 0.50, 0.75, 0.90, 1.00. |
# | `np.searchsorted(..., u, side="right")` | Counts the right ends that are not above `u`. |
# | `words[...]` | The word with that number. |
#
# `rng.random(20)` gives 20 random numbers from 0 to 1. So we get 20 words.

# %%
# CORE: 20 draws.
draws = [sample(p, u) for u in rng.random(20)]
print(" ".join(words[i] for i in draws))

# %% [markdown]
# A **token** is one piece of text. Here it is a word. A chatbot makes one such draw for every token it writes.
#
# With few draws, the shares can be far from the chances. Now draw more. `np.bincount` counts how often each number appears.

# %%
# CORE: the shares for more and more draws.
for n in [10, 100, 1000, 100_000]:
    draws = np.searchsorted(edges, rng.random(n), side="right")
    share = np.bincount(draws, minlength=4) / n
    print(f"n = {n:6d}  shares {share}  largest gap {np.abs(share - p).max():.4f}")

# %% [markdown]
# **Notice:** with 10 draws the largest gap is large. With 100,000 draws the shares almost equal the chances.
#
# ## 2. The average of many draws
#
# **Why now:** one draw is luck. What can we say about very many draws?
#
# Give each word a number: how many letters it has. Take 100 words in exact proportion. How many letters is that together?

# %%
# CORE: count the letters of 100 words in exact proportion.
letters = np.array([len(w) for w in words])
counts100 = np.array([50, 25, 15, 10])
total = (counts100 * letters).sum()
print("letters:", letters)
print("together:", total, "  for each word:", total / 100)

# %% [markdown]
# The same number comes from the chances directly. Multiply each number by its chance, then add. This is the **expectation**.
#
# $$E = 0.50 \times 3 + 0.25 \times 4 + 0.15 \times 5 + 0.10 \times 4 = 3.65$$

# %%
# CORE: the expectation, with no drawing.
expected = (p * letters).sum()
print("expectation:", expected.round(2))

# %% [markdown]
# **Notice:** no word has 3.65 letters. The number is the average over very many draws. Check it with four separate runs of 10,000 draws.

# %%
# CORE: four runs of 10,000 draws.
n = 10_000
runs = [letters[np.searchsorted(edges, rng.random(n), side="right")] for _ in range(4)]
print("averages:", np.array([r.mean() for r in runs]))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_runs(runs, expected)

# %% [markdown]
# The runs start far apart and end close together. This is the **law of large numbers**.
#
# How fast do they get close? Repeat the whole run 2,000 times. Measure the typical distance from 3.65.

# %%
# CORE: the typical error for 10, 100 and 1,000 draws.
for n in [10, 100, 1000]:
    x = letters[np.searchsorted(edges, rng.random((2000, n)), side="right")]
    err = x.mean(axis=1) - expected
    print(f"n = {n:4d}  typical error {err.std():.4f}  "
          f"times √n: {err.std() * np.sqrt(n):.3f}")

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `rng.random((2000, n))` | 2,000 rows of `n` random numbers. |
# | `x.mean(axis=1)` | One average for each row. |
# | `err.std()` | The typical size of the error (the standard deviation, section 3). |
# | `np.sqrt(n)` | $\sqrt{n}$, the square root of `n`. |
#
# **Notice:** the last column hardly changes. So the error shrinks like $1/\sqrt{n}$. A hundred times more draws give ten times less error.
#
# **Keep this:** the expectation is each number times its chance, added up. The average of many draws comes close to it.
#
# ## 3. How far from the average?
#
# **Why now:** the average says where many draws end up. It does not say how far one draw lies from it.
#
# These two lists have the same average, 3. Which one is spread out more?

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_spreads([("2, 2, 4, 4", [2, 2, 4, 4]), ("1, 1, 5, 5", [1, 1, 5, 5])])

# %% [markdown]
# One number can say how wide a list is. It takes three moves: **square** the distances from the average, **average** the squares, take the **root**.

# %%
# CORE: the three moves for 1, 1, 5, 5.
wide = np.array([1, 1, 5, 5])
distance = wide - wide.mean()
variance = (distance ** 2).mean()
print("distances:", distance, "  added up:", distance.sum())
print("squares:  ", distance ** 2)
print("variance: ", variance)
print("standard deviation:", np.sqrt(variance), "  NumPy says:", wide.std())

# %% [markdown]
# | Name | What it is |
# |---|---|
# | mean, $\mu$ | Another word for the average. The Greek letter is "mu", spoken "mew". |
# | variance, $\sigma^2$ | The average of the squared distances. |
# | standard deviation, $\sigma$ | The root of the variance: the typical distance from the mean. Read "sigma". |
# | `x.std()` | The standard deviation in NumPy. It divides by n. |
# | `x.std(ddof=1)` | Divides by n − 1. A few numbers lie closer to their own average than to the true one. Dividing by n − 1 corrects this. |
#
# **Notice:** the distances alone add up to 0, so they do not help. That is why we square them first.
#
# With chances it works in the same way: each squared distance counts as often as its chance says. Take the lengths of our four words.

# %%
# CORE: the spread of one word length.
squares = (letters - expected) ** 2
variance = (p * squares).sum()
sigma = np.sqrt(variance)
print("squares: ", squares)
print("variance:", round(variance, 4), "  standard deviation:", round(sigma, 3))

# %% [markdown]
# **Notice:** the last column of section 2 came close to 0.726. There you measured this number, and here you computed it.
#
# Now a result that is only right or wrong. Right counts as 1, and wrong as 0. A model is right with the chance 0.8.

# %%
# CORE: the spread of a yes-or-no result.
right = 0.8
values, chances = np.array([1, 0]), np.array([right, 1 - right])
mean = (chances * values).sum()
variance = (chances * (values - mean) ** 2).sum()
print("mean:", mean, "  variance:", round(variance, 2), "  root:", round(np.sqrt(variance), 2))
print("short way: p times (1 - p) =", round(right * (1 - right), 2))

# %% [markdown]
# So a yes-or-no result has the standard deviation $\sqrt{p(1-p)}$.
#
# What is the spread of an **average**? The variances of independent draws add. So the sum of $n$ draws has the spread $\sqrt{n}\,\sigma$. The average is the sum divided by $n$. Its spread is $\sigma / \sqrt{n}$.
#
# The spread of an average is called its **standard error**. This course also says typical error.

# %%
# CORE: how far is the score of a test with 500 questions off?
print("one question:", round(np.sqrt(0.8 * 0.2), 2))
print("500 questions:", round(np.sqrt(0.8 * 0.2) / np.sqrt(500), 3))

# %% [markdown]
# ### The bell curve
#
# You know how large the typical error is. How often is an error twice as large? For that you need the shape of the pile.
#
# Make 2,000 averages of 1, 2, 10 and 100 draws. Guess the shape for 10 draws before you look: highest at 3, flat, or highest in the middle?

# %%
# CORE: 2,000 averages for each n.
rng_bell = np.random.default_rng(1)              # its own source of random numbers
averages = {}
for n in [1, 2, 10, 100]:
    x = letters[np.searchsorted(edges, rng_bell.random((2000, n)), side="right")]
    averages[n] = x.mean(axis=1)
    print(f"n = {n:3d}  mean {averages[n].mean():.3f}  spread {averages[n].std():.4f}  "
          f"sigma / √n = {sigma / np.sqrt(n):.4f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_piles(averages, expected, sigma)

# %% [markdown]
# **Notice:** one draw makes no bell. The averages do, because a middle result can happen in many ways and an extreme one in few. This shape is the **normal distribution**, also called the **bell curve**.
#
# The curve says how many averages lie near the middle. Count it for 100 draws.

# %%
# CORE: count the averages within 1, 2 and 3 typical errors.
error = sigma / np.sqrt(100)
off = abs(averages[100] - expected)              # the distance, without its sign
for k in [1, 2, 3]:
    print(f"within {k} × the typical error: {(off < k * error).mean():.3f}")

# %% [markdown]
# **Notice:** the bell curve itself holds 68 of 100 within one typical error, 95 within two and 99.7 within three. Your counts lie close to that. Exactly 95.0 of 100 lie within 1.96 typical errors.
#
# **Keep this:** the standard deviation is the typical distance from the average. An average of $n$ draws has the spread $\sigma / \sqrt{n}$. About 95 of 100 averages lie within two of these typical errors.
#
# ## 4. Conditional probability
#
# **Why now:** chances change when you learn something.
#
# Here are 100 invented days. We note the morning, and whether it rained later.
#
# | Morning | Rain later | Dry |
# |---|---|---|
# | cloudy (38 days) | 24 | 14 |
# | clear (62 days) | 6 | 56 |

# %%
# CORE: the table as an array.
#                 cloudy  clear
days = np.array([[24,      6],      # rain later
                 [14,     56]])     # dry
print("days:", days.sum(), "  P(rain) =", days[0].sum() / days.sum())

# %% [markdown]
# `P(rain)` reads "the chance of rain". You look out of the window and see clouds. Which days still matter?

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_days(days)

# %% [markdown]
# Keep the matching days, then divide by how many are left. `P(rain | cloudy)` reads "the chance of rain, given cloudy". The bar `|` means "given".

# %%
# CORE: given cloudy, keep the first column.
cloudy = days[:, 0]
print("cloudy days:", cloudy.sum(), "  with rain:", cloudy[0])
print("P(rain | cloudy) =", round(cloudy[0] / cloudy.sum(), 3))

# %% [markdown]
# Now the other way round. It rains today. How likely was a cloudy morning? Decide before you run.

# %%
# CORE: given rain, keep the first row.
rain = days[0]
print("rainy days:", rain.sum(), "  cloudy among them:", rain[0])
print("P(cloudy | rain) =", rain[0] / rain.sum())

# %% [markdown]
# **Notice:** 24 is on top both times. The number below is different. So the two directions give 0.63 and 0.80.
#
# As a formula, with A and B for two things that can happen:
#
# $$P(A \mid B) = \frac{P(A \text{ and } B)}{P(B)}$$
#
# A language model is such a conditional distribution: the chance of the next token, given the text so far. The chance of a whole text is then a product. These three chances are invented.

# %%
# CORE: the chance of "the cat sat" is a product.
p_the = 0.20            # P(the)
p_cat = 0.05            # P(cat | the)
p_sat = 0.30            # P(sat | the cat)
print("P(the cat sat) =", round(p_the * p_cat * p_sat, 4))

# %% [markdown]
# **Keep this:** to condition is to keep only the cases that match what you know. Then divide by how many are left.
#
# ## 5. Bayes' rule
#
# **Why now:** often we know a chance the wrong way round. We know how the evidence looks if the cause is true. We want the cause.
#
# An invented medical test. 1% of people have a condition. The test is positive for 90% of them. By mistake, it is also positive for 9% of the others.
#
# Your test is positive. How likely is it that you have the condition? Write down your guess.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_people()

# %% [markdown]
# Keep only the positive tests: $9 + 89 = 98$ people. Only 9 of them are ill.
#
# The rule does the same with chances. The chance before the test, here 1%, is the **prior** or **base rate**. The chance after the test is the **posterior**.
#
# $$P(\text{ill} \mid +) = \frac{0.90 \times 0.01}{0.90 \times 0.01 + 0.09 \times 0.99} = \frac{0.009}{0.0981} \approx 0.092$$

# %%
# CORE: Bayes' rule as a function.
def posterior(base, sensitivity, false_positive):
    both_ways = sensitivity * base + false_positive * (1 - base)   # all positive tests
    return sensitivity * base / both_ways

print("chance of being ill:", round(posterior(0.01, 0.90, 0.09), 4))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `base` | The prior: the share of ill people. |
# | `sensitivity * base` | Ill and positive. |
# | `false_positive * (1 - base)` | Healthy and positive: the false alarms. |
# | `sensitivity * base / both_ways` | The ill share among all positive tests. |
#
# Do not trust the formula yet. Make a million invented people who know nothing about it.

# %%
# CORE: a million people, ill or not, then tested.
n = 1_000_000
ill = rng.random(n) < 0.01
positive = np.where(ill, rng.random(n) < 0.90, rng.random(n) < 0.09)
print("positive tests:", positive.sum())
print("ill among them:", round(ill[positive].mean(), 4))

# %% [markdown]
# `np.where` takes the second value for ill people and the third for healthy people. `ill[positive].mean()` is conditioning in code. It keeps the positive people, then takes the share of ill ones.
#
# **Notice:** the simulation gives nearly the same number as the formula.
#
# ### A mistake: forgetting the base rate
#
# Someone compares only the two test rates, 90% and 9%. The next cell has that wrong line.

# %%
# CORE: the wrong line.
wrong = 0.90 / (0.90 + 0.09)          # mistake: the base rate is missing
print("chance of being ill:", round(wrong, 2))

# %% [markdown]
# **Notice:** the answer is about ten times too large. The wrong line acts as if half of all people were ill.

# %%
# CORE: what the wrong line counts, out of 1,000 people.
print("if 500 are ill:    ", round(0.90 * 500), "positive")
print("if 500 are healthy:", round(0.09 * 500), "positive")

# %% [markdown]
# In truth only 10 of the 1,000 are ill. The fix takes each rate times the size of its group.

# %%
# CORE: the repaired line.
right = 0.90 * 0.01 / (0.90 * 0.01 + 0.09 * 0.99)    # fixed
print("chance of being ill:", round(right, 3))

# %% [markdown]
# What changes the answer? Change the base rate, then the false alarms.

# %%
# CORE: the same test, other numbers.
print("base rate 20%:      ", round(posterior(0.20, 0.90, 0.09), 3))
print("false alarms 1%:    ", round(posterior(0.01, 0.90, 0.01), 3))
print("false alarms 0.5%:  ", round(posterior(0.01, 0.90, 0.005), 3))

# %% [markdown]
# **Keep this:** a rare cause stays unlikely after one positive test. The many healthy people produce many false alarms.
#
# ## 6. From scores to chances: softmax
#
# **Why now:** the last matrix of a model gives any numbers, also negative ones. We need chances.
#
# These raw scores are called **logits**. Our four words get the logits 2, 1, 0 and −1. **Softmax** takes e to the power of each, then divides by the total.
#
# $$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$
#
# Here $z_i$ is score number $i$, and $\sum_j$ means "add up over all words".

# %%
# CORE: softmax in three steps.
z = np.array([2.0, 1.0, 0.0, -1.0])
powers = np.exp(z)
print("e^z:    ", powers.round(2))
print("total:  ", powers.sum().round(2))
print("chances:", powers / powers.sum(), "  sum:", (powers / powers.sum()).sum())

# %% [markdown]
# **Notice:** every power is above 0, and the order stays. After the division the numbers sum to 1.
#
# Now add 5 to every score. What happens to the chances? Decide before you run.

# %%
# CORE: add the same number to every score.
shifted = np.exp(z + 5)
print("e^(z+5):", shifted.round(1))
print("chances:", shifted / shifted.sum())
print("mat against sofa:", round(shifted[0] / shifted[1], 2))

# %% [markdown]
# **Notice:** nothing changes. Every power grows by the same factor $e^5$, and so does the total. Only the gaps count. A lead of 1 means 2.72 times as likely.
#
# ### A mistake: large scores
#
# The scores are now 1002, 1001, 1000 and 999. The gaps are the same as before. Which chances should come out? And what might go wrong on a computer?
#
# One new word: `with` opens a block. Here NumPy shows no warnings inside the block, and at its end the warnings come back.

# %%
# CORE: softmax written exactly like the formula.
def naive_softmax(z):
    e = np.exp(z)                     # mistake for large z: nothing is subtracted first
    return e / e.sum()

big = np.array([1002.0, 1001.0, 1000.0, 999.0])
with np.errstate(over="ignore", invalid="ignore"):     # hide the warnings here
    print("e^z:    ", np.exp(big))
    print("chances:", naive_softmax(big))

# %% [markdown]
# `inf` means infinity. `nan` means "not a number". NumPy shows no error here. It only prints a warning, which this cell hides.
#
# The computer cannot store numbers of any size. The limit lies between these two.

# %%
# CORE: the largest power that still fits.
with np.errstate(over="ignore"):
    print("e^709 =", np.exp(709.0))
    print("e^710 =", np.exp(710.0))

# %% [markdown]
# So $e^{1002}$ became infinity. Infinity divided by infinity has no value.
#
# The fix uses what you saw: only gaps count. Subtract the largest score first.

# %%
# CORE: the repaired softmax, with a temperature T.
def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    z = z - z.max()                   # fixed: the largest score becomes 0
    e = np.exp(z)
    return e / e.sum()

print("small scores:", softmax([2, 1, 0, -1]))
print("large scores:", softmax(big))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `np.asarray(z, dtype=float) / T` | Makes an array of decimals, divided by `T`. |
# | `z = z - z.max()` | Large scores become 0, −1, −2, −3. |
# | `e / e.sum()` | Divides by the total. |
#
# **Notice:** both lines are the same.
#
# ### Temperature
#
# `T` is the **temperature**. We divide the scores by it. Will a small `T` make mat more or less certain?

# %%
# CORE: divide the scores by T first.
for T in [0.5, 1, 2, 10]:
    print(f"T = {T:<4} chances {softmax(z, T)}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_temperature(words, z, [0.5, 1, 2, 10])

# %% [markdown]
# **Notice:** a small `T` doubles the gaps, so mat wins clearly. A large `T` shrinks them, so the bars become almost equal. The order never changes.
#
# **Keep this:** softmax turns any list of scores into chances. Only the gaps between the scores matter.
#
# ## 7. Surprise and entropy
#
# **Why now:** we can now produce chances. To train, we must measure how good they are. First: how surprising is one word?
#
# The **surprise** of an outcome is $-\log_2$ of its chance. $\log_2$ asks: 2 to which power gives this number? The unit is the **bit**. In NumPy it is `np.log2`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_surprise()

# %%
# CORE: surprise in bits, with np.log2.
for chance in [1, 1/2, 1/4, 1/8]:
    print(f"chance {chance:<6} surprise {abs(np.log2(chance)):.0f} bits")

# %% [markdown]
# **Notice:** each time the chance halves, one bit is added. (`abs` removes the minus sign, because the log of a chance is never above 0.)
#
# Two unrelated things have the chances 1/4 and 1/8. How large is the surprise of both together?

# %%
# CORE: chances multiply, surprises add.
both = (1/4) * (1/8)
print("chance of both:", both, " = 1 /", round(1 / both))
print("surprise:", -np.log2(both), "bits")

# %% [markdown]
# Some code uses $\ln$, the logarithm with base e. In NumPy it is `np.log`. Its unit is the **nat**.

# %%
# CORE: one bit in nats, with np.log.
print("1 bit =", round(np.log(2), 3), "nats")

# %% [markdown]
# The **entropy** is the average surprise, when your chances are the true ones. It is an expectation, as in section 2:
#
# $$H(p) = -\sum_i p_i \log_2 p_i$$
#
# Take three words with the chances 0.50, 0.25 and 0.25.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_worlds(words[:3], [("Our three words", [0.5, 0.25, 0.25])])

# %%
# CORE: each surprise, times its chance, added up (bits).
p3 = np.array([0.50, 0.25, 0.25])      # the world
surprise = -np.log2(p3)
print("surprises:", surprise)
print("entropy:  ", (p3 * surprise).sum(), "bits")

# %% [markdown]
# Now two extreme worlds with four words. In one, a word is certain. In the other, all four are equal. Which one has more entropy?

# %%
# CORE: the chances of the four words in the two worlds.
certain, equal = [1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_worlds(words, [("One word is certain", certain), ("All four equal", equal)])

# %%
# CORE: the entropy of the two worlds (bits).
for name, world in [("certain", np.array([1.0])), ("equal", np.array(equal))]:
    print(f"{name:<8} {abs((world * np.log2(world)).sum()):.0f} bits")

# %% [markdown]
# For the certain world we kept only the word that happens. An outcome with chance 0 adds nothing.
#
# **Notice:** certainty gives 0 bits. Four equal words give 2 bits: two yes-or-no questions find the word. Real text has entropy above 0. So even a perfect model is surprised.
#
# **Keep this:** surprise is −log of the chance. Entropy is the average surprise when your chances are the true ones.
#
# ## 8. Cross-entropy and KL divergence
#
# **Why now:** the world has its chances, the model has others. What does the difference cost?

# %%
# CORE: what the model believes. The world is still p3.
q3 = np.array([0.25, 0.25, 0.50])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_two_beliefs(words[:3], p3, q3)

# %% [markdown]
# The model is surprised according to **its own** chances. The world decides how often each word comes. Let the world send 8 words: 4 mat, 2 sofa, 2 floor.

# %%
# CORE: the model pays for 8 words from the world (bits).
surprise = -np.log2(q3)
sent = np.array([4, 2, 2])
print("surprise at each word:", surprise)
print("8 words cost:", (sent * surprise).sum(), "bits")
print("each word:   ", (sent * surprise).sum() / sent.sum(), "bits")

# %% [markdown]
# This average is the **cross-entropy** $H(p, q)$. The extra over the entropy is the **KL divergence**.
#
# $$H(p, q) = -\sum_i p_i \log_2 q_i \qquad \text{KL}(p \,\|\, q) = H(p, q) - H(p)$$

# %%
# CORE: three functions, in bits.
def cross_entropy(p, q):
    """Average surprise when outcomes come from p and beliefs are q."""
    keep = p > 0                        # outcomes that never happen add nothing
    return -(p[keep] * np.log2(q[keep])).sum()

def entropy(p):
    return cross_entropy(p, p)

def kl(p, q):
    return cross_entropy(p, q) - entropy(p)

# %% [markdown]
# `p[keep]` takes only the entries where `keep` is true. `entropy` is the cross-entropy of the world with itself.

# %%
# CORE: the numbers of our example.
print("H(p)    =", entropy(p3))
print("H(p, q) =", cross_entropy(p3, q3))
print("KL      =", kl(p3, q3))

# %% [markdown]
# **Notice:** a model that knows the truth pays 1.5 bits. Ours pays 1.75. The extra 0.25 bits are the price of the wrong belief.
#
# A **confident mistake** costs much more. Now the model gives mat only 0.01.

# %%
# CORE: a confident mistake.
sure = np.array([0.01, 0.495, 0.495])
print("surprise at mat:", round(-np.log2(sure[0]), 2), "bits")
print("cross-entropy:  ", round(cross_entropy(p3, sure), 2), "bits")

# %% [markdown]
# ### A mistake: the model weighs itself
#
# Someone averages the surprises with the model's own chances. The next cell has `q3` where `p3` belongs. What comes out, and why is that dangerous?

# %%
# CORE: the wrong line.
score = (q3 * surprise).sum()          # mistake: q3 weighs, but the world is p3
print("score:", score, "bits")

# %% [markdown]
# **Notice:** this is 1.5 bits, the same as the entropy. The model looks perfect. Yet the 8 words above cost 14 bits, which is 1.75 each.

# %%
# CORE: the repaired line, the world weighs.
score = (p3 * surprise).sum()          # fixed
print("score:", score, "bits")

# %% [markdown]
# ### Can any belief do better than the truth?
#
# Can some other belief get below 1.5 bits? Try three beliefs.

# %%
# CORE: three beliefs against the same world.
for name, q in [("mat at 0.80", np.array([0.8, 0.1, 0.1])),
                ("all equal  ", np.ones(3) / 3), ("the truth  ", p3)]:
    print(name, round(cross_entropy(p3, q), 2), "bits")

# %% [markdown]
# Three tries prove little. So try 20,000 random beliefs and keep the best. `softmax` of three random scores gives a random belief.

# %%
# CORE: a search over random beliefs.
best, best_q = np.inf, None
for _ in range(20_000):
    q = softmax(rng.normal(size=3))     # rng.normal: random numbers around 0
    h = cross_entropy(p3, q)
    if h < best:
        best, best_q = h, q
print("best belief:", best_q, "  cross-entropy:", round(best, 5))

# %% [markdown]
# **Notice:** none got below 1.5 bits, and the winner is nearly `p3` itself. The lesson page proves that this always holds.
#
# So training can lower only the KL part. The entropy stays.
#
# One more fact: KL changes when you swap the world and the belief.

# %%
# CORE: KL in both directions.
a, b = np.array([0.8, 0.1, 0.1]), p3
print("KL(a || b) =", round(kl(a, b), 3))
print("KL(b || a) =", round(kl(b, a), 3))

# %% [markdown]
# **Keep this:** cross-entropy is the average surprise of a model in the real world. It is the entropy plus the KL divergence, the price of wrong beliefs.
#
# ## 9. Maximum likelihood
#
# **Why now:** we never see the true chances. We only see data.
#
# A bent coin shows heads (H) 7 times in 10 flips. Our model has one number, θ (read "theta"): its chance of heads.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_flips("HHTHHHTHTH")

# %% [markdown]
# The **likelihood** $L(\theta)$ is the chance the model gives to the data we saw. It is a product: $L(\theta) = \theta^7 (1-\theta)^3$. Which θ makes it larger, 0.5 or 0.6?

# %%
# CORE: the chance of our ten flips.
for theta in [0.5, 0.6]:
    likelihood = theta ** 7 * (1 - theta) ** 3
    print(f"theta = {theta}   likelihood {likelihood:.5f}")

# %% [markdown]
# Real data has far more than 10 items. Multiply 2,000 chances of 0.5.

# %%
# CORE: a long product against a sum of logs (np.log, nats).
many = np.full(2000, 0.5)              # 2,000 times the number 0.5
print("product:    ", np.prod(many))
print("sum of logs:", round(np.log(many).sum(), 2))

# %% [markdown]
# **Notice:** the product became exactly 0, because it is too small to store. The sum of logs stays an ordinary number. The log of a product is the sum of the logs.
#
# So we take $-\ln$ of each chance and average. This is the **average negative log-likelihood (NLL)**, in nats. It is the average surprise.

# %%
# CORE: the average surprise of the data (np.log, nats).
def coin_nll(theta, heads, flips):
    return -(heads * np.log(theta) + (flips - heads) * np.log(1 - theta)) / flips

for theta in [0.5, 0.6]:
    print(f"theta = {theta}   average NLL {coin_nll(theta, 7, 10):.3f} nats")

# %% [markdown]
# A larger likelihood means a lower NLL. Now try 5,000 random values of θ. Where will the NLL be lowest?

# %%
# CORE: blind search for the best theta.
tries = rng.uniform(0.001, 0.999, size=5000)
losses = coin_nll(tries, 7, 10)
found = tries[losses.argmin()]
print("found by search:", round(found, 4), "  heads / flips:", 7 / 10)
print("lowest NLL:", round(losses.min(), 3), "nats")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_loss(tries, losses, 0.7)

# %% [markdown]
# **Notice:** the bottom of the curve sits at the share of heads, 7 / 10.
#
# ### Why exactly there
#
# At the bottom the slope is 0. To find that slope we need one rule that week 4 did not have. **The slope of $\ln x$ is $1/x$.** Check it with a nudge.

# %%
# CORE: nudge ln x on both sides, and compare with 1/x.
h = 1e-5
for x in [0.5, 0.7]:
    measured = (np.log(x + h) - np.log(x - h)) / (2 * h)
    print(f"x = {x}: measured slope {measured:.2f}   1/x = {1 / x:.2f}")

# %% [markdown]
# Now $\ln L(\theta) = 7 \ln\theta + 3 \ln(1-\theta)$. In the second part, the inside $1-\theta$ has slope −1. The chain rule of week 4 gives:
#
# $$\frac{7}{\theta} - \frac{3}{1-\theta} = 0 \quad\Rightarrow\quad \theta = \frac{7}{10}$$

# %%
# CORE: the two pulls at theta = 0.7.
print("heads pull theta up:  ", round(7 / 0.7, 3))
print("tails pull theta down:", round(3 / 0.3, 3))

# %% [markdown]
# **Notice:** the two pulls are equal, so θ stays where it is.
#
# Look at `coin_nll` again. It weighs $-\ln$ of the model's chances with the shares 0.7 and 0.3 of the data. That is a cross-entropy, in nats. So "lowest cross-entropy" and "largest likelihood" are the same instruction.
#
# With other data the best θ is the other share. Note the last line.

# %%
# CORE: the best theta for other data.
grid = np.linspace(0.001, 0.999, 999)      # 0.001, 0.002, ... 0.999
for heads in [4, 7, 10]:
    best_theta = grid[coin_nll(grid, heads, 10).argmin()]
    print(f"{heads:2d} heads in 10: best theta {best_theta:.3f}")

# %% [markdown]
# With 10 heads the search runs to the end of the grid. The best θ is then 1: tails never happen. Ten flips are little data.
#
# ### The same for four words
#
# We draw 500 words from `p`. Then we hide `p` from the model.

# %%
# CORE: 500 words, and how often each came.
data = np.searchsorted(edges, rng.random(500), side="right")
counts = np.bincount(data, minlength=4)
print("first ten:", data[:10])
print("counts:   ", counts)

# %%
# CORE: the loss of a belief q on this data (np.log, nats).
def data_nll(q):
    return -np.log(q[data]).mean()          # the chance q gave to each real word

z = np.zeros(4)
loss = data_nll(softmax(z))
print("start:", softmax(z), " loss", round(loss, 4))

# %% [markdown]
# Now improve the four scores by small random nudges. Keep a nudge only if the loss falls. The search sees only the loss, never the counts.

# %%
# CORE: 6,000 random nudges.
for _ in range(6000):
    trial = z + rng.normal(scale=0.05, size=4)      # scale: the size of a nudge
    trial_loss = data_nll(softmax(trial))
    if trial_loss < loss:
        z, loss = trial, trial_loss

# %%
# CORE: the search against counting and against the truth.
print("search:", softmax(z), " loss", round(loss, 4))
print("counts:", counts / 500, " loss", round(data_nll(counts / 500), 4))
print("truth: ", p, " loss", round(data_nll(p), 4))

# %% [markdown]
# **Notice:** the search lands on the shares of the counts. Its loss is even a bit **lower** than the loss of the true `p`. The model also fitted the accidents of these 500 draws. That is a small example of overfitting, a subject for week 9.
#
# ### The loss of a text
#
# A model reads a text of three tokens. To the real next tokens it had given the chances 0.50, 0.10 and 0.80.

# %%
# CORE: the loss of three tokens (np.log, nats).
given = np.array([0.50, 0.10, 0.80])
surprises = -np.log(given)
print("surprises:", surprises)
print("sum:", round(surprises.sum(), 3), "  per token:", round(surprises.mean(), 3))

# %% [markdown]
# **Notice:** the token with chance 0.10 gives most of the loss. This average is the training loss of every language model in the course. Week 6 pushes it downhill.
#
# **Keep this:** choose the numbers that make your data as likely as possible. That is the same as making the average surprise as small as possible.
#
# ## 10. A tiny next-letter model
#
# **Why now:** you have all the parts. Put them together in one small model.
#
# Here is a short text. For each letter, the model holds a distribution over the next letter. We get it by counting. (Week 12 builds this idea up properly.)

# %%
# CORE: the text and its letters.
text = "the cat sat on the mat and the rat sat on the hat " * 4
chars = sorted(set(text))                      # each different letter once
ix = {c: i for i, c in enumerate(chars)}       # letter -> its number
V = len(chars)
print(V, "letters:", chars)

# %% [markdown]
# The space counts as a letter too. Now count every pair of neighbors.

# %%
# CORE: count the pairs, then make each row a distribution.
N = np.zeros((V, V))
for a, b in zip(text, text[1:]):
    N[ix[a], ix[b]] += 1                       # row: this letter, column: the next
P = (N + 0.1) / (N + 0.1).sum(axis=1, keepdims=True)
print("row sums:", P.sum(axis=1))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `zip(text, text[1:])` | Pairs each letter with the one after it. |
# | `N + 0.1` | Adds a little, so that no chance is exactly 0. |
# | `.sum(axis=1, keepdims=True)` | The total of each row, kept as a column. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_table(P, chars)

# %%
# CORE: the three likeliest letters after "t" and after "h".
for c in "th":
    top = P[ix[c]].argsort()[::-1][:3]         # the places of the 3 largest chances
    print(f"after {c!r}:", ", ".join(f"{chars[i]!r} {P[ix[c], i]:.2f}" for i in top))

# %% [markdown]
# Score a string: take the chance of each letter given the one before. Then average the surprises. A model that knows nothing gives every letter $1/V$.

# %%
# CORE: the average NLL of a string (np.log, nats).
def nll_of(string, table):
    probs = [table[ix[a], ix[b]] for a, b in zip(string, string[1:])]
    return -np.log(probs).mean()

uniform = np.full((V, V), 1 / V)
print("knows nothing: ", round(nll_of(text, uniform), 3))
print("ln V:          ", round(np.log(V), 3))
print("counting model:", round(nll_of(text, P), 3))

# %% [markdown]
# Which of these two strings will surprise the model more?

# %%
# CORE: two new strings.
print("'the hat sat':", round(nll_of("the hat sat", P), 3))
print("'tthhee nnmm':", round(nll_of("tthhee nnmm", P), 3))

# %% [markdown]
# **Notice:** a low loss means "this looks like my training text". A model that knows nothing scores exactly $\ln V$. So an untrained language model should start near that number.
#
# Sampling one letter at a time from the same table writes new text.

# %%
# CORE: write 80 new letters.
c, out = "t", "t"
for _ in range(80):
    c = chars[rng.choice(V, p=P[ix[c]])]       # draw the next letter from row c
    out += c
print(out)

# %% [markdown]
# It sounds a little like the text and makes no sense. The model remembers only one letter. The rest of the course gives this same scheme a better memory.
#
# ## Recap
#
# | Idea | What to remember |
# |---|---|
# | Sampling | A random number and a ruler. |
# | Expectation | Each number times its chance, added up. The error falls like $1/\sqrt{n}$. |
# | Spread | Square the distances, average them, take the root. An average of $n$ draws has $\sigma/\sqrt{n}$. |
# | Bell curve | About 95 of 100 averages lie within two typical errors. |
# | Conditioning | Keep the matching cases, then divide by how many are left. |
# | Bayes' rule | Count the base rate. |
# | Softmax | Only the gaps count, so subtract the maximum first. |
# | Cross-entropy | Entropy plus KL. The truth is the best belief. |
# | Maximum likelihood | Make the data likely. For counts, the best chances are the shares. |
#
# **Next:** open the practice notebook and write these pieces yourself.
