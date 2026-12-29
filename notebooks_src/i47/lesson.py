# %% [markdown]
# # Industry week 47 · Fine-tuning in production and data flywheels
#
# Harbor is an invented shop for camping gear. It sorts 500,000 messages a month into five
# queues: lost parcel, refund, address change, complaint, other.
#
# A large model does this well. It costs 2,000 dollars a month. Somebody says: "Let us
# train our own." Is that a good idea?
#
# **Four stops**
#
# 1. Do we need to train at all?
# 2. Get honest data: labels, the split, and how many.
# 3. Release a new model safely, and let a small one go first.
# 4. Does it pay?
#
# The messages are invented data. The "models" are small classifiers that NumPy trains in
# seconds. All prices are example values.

# %% [markdown]
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Colors in the pictures**
#
# | Color | Meaning |
# |---|---|
# | Violet | the large model |
# | Green | the small model, our own |
# | Blue | people |
# | Teal | the past: training data |
# | Amber | the future: test data |
# | Rose | wrong |
#
# **Ideas you need from earlier weeks**
#
# - **Softmax and logits (week 5):** raw scores become shares that add up to 1.
# - **Transfer learning (week 28):** start from a trained model and tune it for your task.
# - **Distillation (week 32):** a large model teaches a small one.
# - **Kappa (week 43):** agreement between two people, after removing luck.
# - **Drift (week 44):** real messages change over time.

# %%
# CORE: load the libraries and set the random generator.
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
QUEUES = ["lost parcel", "refund", "address", "complaint", "other"]
K, V, WORDS = len(QUEUES), 400, 9       # queues, different words, words in a message

# %% [markdown]
# `rng` makes the random numbers. The seed 0 gives the same numbers on every run. Run the
# cells from top to bottom, each one once.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
VIOLET, GREEN, BLUE, TEAL = "#6B46C1", "#17694A", "#2747D4", "#0F7C8C"
AMBER, ROSE, GRAY, PALE, INK = "#C77700", "#C62F45", "#8A92A6", "#D9DCE5", "#1B1F2A"
SHORT = ["parcel", "refund", "address", "complaint", "other"]
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _done(fig):
    fig.tight_layout()
    plt.show()


def draw_messages(X, y, share):
    fig = plt.figure(figsize=(10, 3.8))
    grid = fig.add_gridspec(K, 2, width_ratios=[1, 2.6])
    left = fig.add_subplot(grid[:, 0])
    left.barh(QUEUES, share * 100, color=GRAY)
    for i, v in enumerate(share):
        left.text(v * 100 + 1, i, f"{v:.0%}", va="center", fontsize=9.5)
    left.invert_yaxis()
    left.set_xlim(0, 44)
    left.set_xticks([])
    left.set_title("Share of messages")
    for k in range(K):
        ax = fig.add_subplot(grid[k, 1])
        ax.vlines(np.arange(V), 0, X[np.argmax(y == k)], color=INK, lw=1.6)
        ax.set_ylim(0, 4)
        ax.set_xlim(-2, V + 2)
        ax.set_yticks([])
        ax.set_ylabel(SHORT[k], rotation=0, ha="right", va="center", fontsize=9.5)
        if k < K - 1:
            ax.set_xticks([])
        if k == 0:
            ax.set_title("One message of each queue: which words it uses")
    ax.set_xlabel("word number (400 words)")
    _done(fig)


def draw_labels(ann, n=10):
    fig, ax = plt.subplots(figsize=(10, 2.3))
    for i, row in enumerate(ann):
        for j in range(n):
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.08), 0.92, 0.84,
                                       facecolor=BLUE, alpha=0.12))
            ax.text(j + 0.5, i + 0.5, SHORT[row[j]], ha="center", va="center",
                    fontsize=9.5)
    ax.set_xlim(0, n)
    ax.set_ylim(len(ann), 0)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels([f"msg {j + 1}" for j in range(n)], fontsize=9)
    ax.set_yticks(np.arange(len(ann)) + 0.5)
    ax.set_yticklabels([f"annotator {i}" for i in range(len(ann))])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("The first ten messages, three people")
    _done(fig)


def draw_log(moved):
    fig, ax = plt.subplots(figsize=(9, 1.9))
    n_moved, n_still = int(moved.sum()), int((~moved).sum())
    ax.barh([0], [n_still], color=GREEN, alpha=0.55)
    ax.barh([0], [n_moved], left=n_still, color=BLUE)
    ax.text(n_still / 2, 0, f"nobody touched it: {n_still:,}", ha="center", va="center")
    ax.annotate(f"moved by a colleague: {n_moved:,}", (n_still + n_moved / 2, 0.4),
                xytext=(len(moved), 0.85), ha="right", fontsize=10,
                arrowprops={"arrowstyle": "-", "color": GRAY})
    ax.set_ylim(-0.5, 1.1)
    ax.axis("off")
    ax.set_title("5,000 tickets that our small model sorted")
    _done(fig)


def draw_stream(month, group, title, train=None, test=None):
    """A column per month. Top: incidents, 25 near copies each. Bottom: the rest."""
    xy = np.zeros((len(month), 2))
    size = np.bincount(group)
    for m in range(month.max() + 1):
        here = np.where(month == m)[0]
        plain = here[size[group[here]] == 1]
        for i, p in enumerate(plain):
            xy[p] = m + 0.08 + 0.092 * (i % 10), 0.04 * (i // 10)
        for k, g in enumerate(np.unique(group[here][size[group[here]] > 1])):
            for i, p in enumerate(np.where(group == g)[0]):
                xy[p] = (m + 0.1 + 0.46 * (k % 2) + 0.075 * (i % 5),
                         1.25 + 0.34 * (k // 2) + 0.055 * (i // 5))
    color = np.full(len(month), GRAY if train is None else PALE, dtype=object)
    if train is not None:
        color[train], color[test] = TEAL, AMBER
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.scatter(xy[:, 0], xy[:, 1], s=7, c=list(color))
    for m in range(1, month.max() + 1):
        ax.axvline(m - 0.02, color=PALE, lw=1)
    ax.set_xticks(np.arange(6) + 0.48)
    ax.set_xticklabels([f"month {m}" for m in range(1, 7)])
    ax.set_yticks([0.5, 1.9])
    ax.set_yticklabels(["single\nmessages", "incidents"])
    ax.tick_params(length=0)
    if train is not None:
        for c, name in [(TEAL, "training"), (AMBER, "test"), (PALE, "not used")]:
            ax.plot([], [], "o", color=c, label=name)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9.5)
    ax.set_title(title)
    _done(fig)


def draw_points(sizes, measured, fit=None, held=5):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    if fit is None:
        ax.plot(sizes[:held], measured[:held], "o", color=GREEN)
        ax.set_title("What we have: up to 800 labels")
    else:
        xs = np.geomspace(50, 6400, 100)
        ax.plot(xs, fit(xs), color=INK, label="fitted on the first five points")
        ax.plot(sizes[:held], measured[:held], "o", color=GREEN,
                label="measured, used in the fit")
        ax.plot(sizes[held:], measured[held:], "o", mfc="none", color=GREEN,
                label="measured, held out")
        ax.axvline(800, color=GRAY, ls=":")
        ax.set_title("A forecast is only useful if you check it")
    ax.set_xscale("log")
    ax.set_xlim(40, 8000)
    ax.set_ylim(0.58, 0.88)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{n:,}" for n in sizes], fontsize=9)
    ax.minorticks_off()
    ax.set_xlabel("labels")
    ax.set_ylabel("accuracy")
    if fit is not None:
        ax.legend(fontsize=9, loc="lower right")
    _done(fig)


def draw_students(scores, teacher):
    names = list(scores) + ["large model (teacher)"]
    values = list(scores.values()) + [teacher]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.barh(names, values, color=[GREEN] * len(scores) + [VIOLET])
    for i, v in enumerate(values):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("accuracy")
    ax.set_title("Who teaches the small model")
    _done(fig)


def draw_queues(cards):
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    styles = [(GRAY, "in use"), ("#8FC3A9", "first candidate"),
              (GREEN, "second candidate")]
    names = ["overall"] + QUEUES
    y = np.arange(len(names))
    for j, (card, (color, label)) in enumerate(zip(cards, styles)):
        ax.barh(y + 0.27 * (j - 1), [card[q] for q in names], 0.25, color=color,
                label=label)
        for i, q in enumerate(names):
            fell = card[q] < cards[0][q] - 0.02
            ax.text(card[q] + 0.01, i + 0.27 * (j - 1),
                    f"{card[q]:.3f}" + ("  falls" if fell else ""), va="center",
                    fontsize=8.5, color=ROSE if fell else INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.14)
    ax.set_xlabel("share right")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=9.5)
    ax.set_title("One number, then five queues")
    _done(fig)


def draw_reliability(before, after=None, T=None):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=GRAY, ls=":", label="honest: promise = reality")
    ax.plot(before[:, 0], before[:, 1], "o-", color=ROSE, label="raw scores")
    if after is not None:
        ax.plot(after[:, 0], after[:, 1], "o-", color=GREEN,
                label=f"divided by T = {T:.2f}")
    ax.set_xlabel("confidence it reports")
    ax.set_ylabel("share really correct")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("Promise against reality")
    _done(fig)


def draw_cascade_path():
    fig, ax = plt.subplots(figsize=(9.5, 2.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(2.5, 0)
    ax.axis("off")
    boxes = [(0.05, 0.8, 1.7, "message", GRAY), (2.6, 0.8, 2.0, "small model", GREEN),
             (7.4, 0.1, 2.45, "keep its answer", GREEN),
             (7.4, 1.6, 2.45, "large model", VIOLET)]
    for x, y, w, text, color in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, 0.8, facecolor=color, alpha=0.12))
        ax.add_patch(plt.Rectangle((x, y), w, 0.8, fill=False, edgecolor=color, lw=1.8))
        ax.text(x + w / 2, y + 0.4, text, ha="center", va="center")
    for x0, y0, x1, y1 in [(1.8, 1.2, 2.55, 1.2), (4.65, 1.05, 7.35, 0.5),
                           (4.65, 1.35, 7.35, 2.0)]:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.6})
    ax.text(5.7, 0.35, "sure enough", ha="center", fontsize=9.5)
    ax.text(5.7, 2.15, "not sure", ha="center", fontsize=9.5)
    ax.set_title("The cascade")
    _done(fig)


def draw_tradeoff(cost, acc, c_small, c_large, s_acc, l_acc):
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    ax.plot(cost, acc, color=INK, label="cascade by confidence")
    ax.plot([c_small, c_small + c_large], [s_acc, l_acc], color=GRAY, ls="--",
            label="pass on at random")
    ax.plot([c_small], [s_acc], "o", color=GREEN, label="small model only")
    ax.plot([c_large], [l_acc], "o", color=VIOLET, label="large model only")
    ax.set_xlabel("dollars per 1,000 messages")
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_title("What a useful confidence buys")
    _done(fig)


def draw_months(months, totals):
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    for (name, total), color in zip(totals.items(), [VIOLET, INK, GREEN]):
        ax.plot(months, total / 1000, color=color, label=name)
    ax.set_xlabel("months")
    ax.set_ylabel("total, thousand dollars")
    ax.legend(fontsize=9)
    ax.set_title("Example: 500,000 messages a month")
    _done(fig)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Do we need to train at all?
#
# Training is the slowest tool. A tailor changes a suit only when a belt cannot fix it.
# So first ask what is broken.
#
# | Tool | Fixes | Time to change it |
# |---|---|---|
# | Prompting (week 36) | unclear instructions, missing format rules | minutes |
# | Retrieval (week 38) | missing, private or changing facts | edit a document |
# | Fine-tuning (weeks 28 to 30) | steady behavior, shown by many examples | days |
# | Distillation (week 32) | a good system that costs too much or is slow | days |
#
# | Tool | Does not fix |
# |---|---|
# | Prompting | facts the model never saw, hundreds of subtle rules |
# | Retrieval | tone, format, judgment |
# | Fine-tuning | facts that change, a task that nobody can define |
# | Distillation | quality: the student rarely beats its teacher by much |
#
# - Retrieval changes what the model **knows**.
# - Fine-tuning changes how it **behaves**.
# - Distillation changes what it **costs**.
#
# **Keep:** prompt first, then documents, then training.
#
# **Question.** Harbor's triage works well, and its bill is too high. Which tool fits?
#
# <details><summary>Answer</summary>
#
# Distillation, or a cascade of a small and a large model. No facts are missing and the
# behavior is fine. Only the cost is wrong.
#
# </details>

# %% [markdown]
# ## The job: messages and two models
#
# Think of five trays for letters. Each tray has its typical words. Many words are common
# to all, so some letters are hard to sort.

# %%
# CORE: how often each queue uses each of the 400 words.
common = rng.dirichlet(np.full(V, 0.3))
special = rng.dirichlet(np.full(V, 0.05), size=K)    # words typical for each queue
WORD_P = 0.6 * common + 0.4 * special
PRIOR = np.array([0.35, 0.25, 0.15, 0.15, 0.10])   # lost parcels are the most frequent

# %% [markdown]
# `rng.dirichlet` draws shares that add up to 1. Each row of `WORD_P` is 60% common words
# and 40% words of one queue. `PRIOR` says how many messages each queue gets.

# %%
# CORE: a message is 9 words of one queue, stored as a count for each word.
def messages(n, r, word_p=WORD_P):
    y = r.choice(K, size=n, p=PRIOR)
    X = np.array([r.multinomial(WORDS, word_p[c]) for c in y], dtype=float)
    return X, y

# %% [markdown]
# `y` holds the true queue of each message. `X` has one row per message and one column per
# word.
#
# The **large model** reads all 400 columns. The **small model** reads a shorter form: the
# 400 words are thrown into 160 shared buckets. So it is cheaper and weaker.

# %%
# CORE: the small model's view, and 6,000 messages that are kept for testing.
B = 160
SQUEEZE = np.eye(B)[rng.integers(0, B, V)]    # maps 400 words onto 160 shared buckets
small_view = lambda X: X @ SQUEEZE

X_test, y_test = messages(6000, rng)
print("a message has", int(X_test[0].sum()), "words;",
      "the small model sees", small_view(X_test).shape[1], "numbers in place of", V)

# %%
# PICTURE: the five queues, and one message of each.
draw_messages(X_test, y_test, PRIOR)

# %% [markdown]
# Training is gradient descent (week 6) with a little momentum. The next cell is longer,
# because it is one definition. The targets may be queue numbers or whole rows of shares.

# %%
# CORE: softmax, and the training of a one-layer classifier.
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def train(X, target, steps=300, lr=0.6, decay=1e-4):
    T = np.eye(K)[target] if np.ndim(target) == 1 else target
    W, b = np.zeros((X.shape[1], K)), np.zeros(K)
    vW, vb = np.zeros_like(W), np.zeros_like(b)
    for _ in range(steps):
        G = (softmax(X @ W + b) - T) / len(X)
        vW = 0.9 * vW + X.T @ G + decay * W
        vb = 0.9 * vb + G.sum(axis=0)
        W -= lr * vW; b -= lr * vb
    return W, b

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `softmax` | turns each row of raw scores into shares that add up to 1 |
# | `T` | the target: a row with 1 at the right queue, or the shares that we pass in |
# | `W, b` | the weights and biases, all 0 at the start |
# | `G` | the gap between the predicted shares and the target |
# | `vW, vb` | the momentum: the step remembers the steps before |
# | `W -= ...` | move against the gap, 300 times |

# %%
# CORE: the scores of a model, and its share of right answers.
logits = lambda model, X: X @ model[0] + model[1]
accuracy = lambda model, X, y: (logits(model, X).argmax(axis=1) == y).mean()

# %% [markdown]
# `argmax` picks the queue with the largest score.
#
# The large model learns from 12,000 messages. We own only 400 labels for the small one.
# **Predict:** will the small model be about 1 point worse, or about 15?

# %%
# CORE: train both models, and test both on the same 6,000 messages.
X_big, y_big = messages(12000, rng)
large = train(X_big, y_big)                          # stands in for the hosted model
X_lab, y_lab = messages(400, rng)                    # the 400 labels we own
small = train(small_view(X_lab), y_lab)
print(f"large model                 : {accuracy(large, X_test, y_test):.3f}")
S_acc = accuracy(small, small_view(X_test), y_test)
print(f"small model, our 400 labels : {S_acc:.3f}")

# %% [markdown]
# About 15 points: 0.938 against 0.785. That gap is the starting point of the week.
#
# ## 2. Where the labels come from
#
# **Why now:** we want to train, so we need examples with the right queue on them.
#
# A **data flywheel** is a loop: people use the product, their use gives examples, and the
# examples improve the model. It does not turn by itself. It passes three gates.
#
# - **Permission:** use only messages of people who agreed.
# - **Permission:** remove personal details before training.
# - **Permission:** note where each example came from, so you can delete it later.
#
# Then choose what to label.
#
# - A **random** sample is for measuring.
# - **Chosen** cases are for training: unsure ones, disagreements and corrected ones.
#
# | Source of labels | Good | Trap |
# |---|---|---|
# | People with a written guide | the most trusted | slow, and they disagree |
# | A model, checked by people | several times faster | people accept what sounds right |
# | Weak signals from behavior | free and plentiful | biased |
#
# ### Three people, one queue each
#
# Three annotators label the same 400 messages. Each makes mistakes at a different rate.

# %%
# CORE: an annotator is wrong with a fixed chance, and then picks another queue.
def annotate(y, error, r):
    wrong = r.random(len(y)) < error
    return np.where(wrong, (y + r.integers(1, K, len(y))) % K, y)

ann = [annotate(y_lab, e, rng) for e in (0.08, 0.12, 0.30)]

# %%
# PICTURE: ten messages and three answers each.
draw_labels(ann)

# %% [markdown]
# Two weather reports that both say "sun" every day agree often, even by luck. **Kappa**
# (week 43) removes the agreement that luck alone would give.
#
# $$\kappa = \frac{p_{\text{agree}} - p_{\text{chance}}}{1 - p_{\text{chance}}}$$

# %%
# CORE: kappa of two lists of labels.
def kappa(a, b):
    agree = (a == b).mean()
    chance = sum((a == k).mean() * (b == k).mean() for k in range(K))
    return (agree - chance) / (1 - chance)

# %% [markdown]
# `chance` is how often two people would match if each labeled at random with their own
# shares.
#
# Annotators 0 and 1 are each right about 9 times in 10. **Predict:** do they agree about
# 9 times in 10?

# %%
# CORE: every pair of annotators.
for i, j in [(0, 1), (0, 2), (1, 2)]:
    print(f"annotators {i} and {j}: agree {(ann[i] == ann[j]).mean():.0%}, "
          f"kappa {kappa(ann[i], ann[j]):.2f}")

# %% [markdown]
# No, only 83%. A match needs both to be right, or both to make the same mistake.
#
# Both pairs with annotator 2 agree much less. In real work nobody gives you the truth,
# but you can see this. So look at annotator 2 first.
#
# **Predict:** we take the majority of the three. Is it better than the best single person?

# %%
# CORE: the majority vote, checked against the truth that only we know.
votes = np.array([np.bincount([a[n] for a in ann], minlength=K).argmax()
                  for n in range(len(y_lab))])
print("true error rates:", [f"{(a != y_lab).mean():.0%}" for a in ann],
      "  majority vote:", f"{(votes != y_lab).mean():.0%}")

# %% [markdown]
# Yes: 4% wrong, against 8% for the best person. Here the three err independently. Real
# people often miss the same hard cases, so the gain is smaller.
#
# A low kappa often means that the guide is unclear. So talk about the guide before you
# blame the person. And two people who agree on 83% set a limit. If you score a model
# against one of them, you cannot show that it is better than 83%.
#
# ### Weak signals
#
# A **weak signal** is behavior that hints at a label. A colleague moves a ticket to
# another queue, so the first queue was probably wrong. Here the colleagues move only 60%
# of the wrong tickets.

# %%
# CORE: the log: what our small model chose, and which tickets a colleague moved.
X_log, y_log = messages(5000, rng)
model_queue = logits(small, small_view(X_log)).argmax(axis=1)
moved = (model_queue != y_log) & (rng.random(len(y_log)) < 0.6)   # people fix 60%
weak = np.where(moved, y_log, model_queue)          # "the final queue is the truth"

# %%
# PICTURE: the two kinds of tickets.
draw_log(moved)

# %% [markdown]
# `weak` is the queue where each ticket ended. We use it as a free label. **Predict:**
# among the tickets that nobody touched, how many have a wrong label: 0%, 10% or 60%?

# %%
# CORE: check the free labels against the truth.
sample = rng.choice(len(y_log), 300, replace=False)
print(f"weak labels wrong, estimated from 300 checked cases: "
      f"{(weak[sample] != y_log[sample]).mean():.1%}")
print(f"  among tickets that were moved   : {(weak[moved] != y_log[moved]).mean():.1%}")
still = ~moved
print(f"  among tickets nobody touched    : {(weak[still] != y_log[still]).mean():.1%}")

# %% [markdown]
# About 10%: it is 9.6%. The moved tickets are never wrong here, because our colleagues
# always pick the right queue.
#
# If we train on all weak labels, the model learns to repeat its own mistakes. So keep a
# small random share that people label **without** seeing the model's answer.
#
# **Keep:** "nobody touched it" does not mean "it was right".
#
# ## 3. The split decides what you see
#
# **Why now:** we have labels. How do we test honestly?
#
# A teacher gives practice questions. Some come back in the exam, word for word. A good
# mark then shows memory, not skill.
#
# Our next data has six months of messages, with two features of real logs. Word use
# **drifts** a little each month. And there are **incidents**: one late ship gives 25
# messages that are nearly copies.

# %%
# CORE: six months of messages, with drift and incidents.
def stream(r, months=6, incidents=8, plain=250):
    X, y, month, group = [], [], [], []
    p = WORD_P.copy(); gid = 0
    for m in range(months):
        p = 0.88 * p + 0.12 * r.dirichlet(np.full(V, 0.05), size=K)    # drift
        Xm, ym = messages(plain, r, p)
        for x, c in zip(Xm, ym):
            X.append(x); y.append(c); month.append(m); group.append(gid); gid += 1
        for _ in range(incidents):
            c = r.integers(K)
            # the wording of an incident says little about its queue
            base = r.multinomial(WORDS, 0.9 * common + 0.1 * p[c]).astype(float)
            for _ in range(25):
                x = base.copy(); x[r.integers(V)] += 1                 # nearly a copy
                X.append(x); y.append(c); month.append(m); group.append(gid)
            gid += 1
    return np.array(X), np.array(y), np.array(month), np.array(group)

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `p = 0.88 * p + ...` | each month, 12% of the word use is new |
# | first inner loop | 250 single messages, each in its own group |
# | `base` | the one message that an incident repeats |
# | second inner loop | 25 copies with one extra word, all in one group |

# %%
# CORE: make the data, with its own seed.
X_s, y_s, month, group = stream(np.random.default_rng(3))
share = (np.bincount(group)[group] > 1).mean()      # groups with more than one message
print("messages:", len(y_s), f"  from incidents: {share:.0%}")

# %%
# PICTURE: the six months. Each dot is a message, each square block an incident.
draw_stream(month, group, "Six months of messages")

# %% [markdown]
# Month 6 plays "next month". We may not touch it. The first try shuffles months 1 to 5 and
# holds out 20% at random, as in week 28.

# %%
# CORE: the run with the mistake: shuffle, then cut.
past, future = month < 5, month == 5
idx = rng.permutation(np.where(past)[0]); cut = int(0.8 * len(idx))
random_train, random_test = idx[:cut], idx[cut:]

# %%
# PICTURE: where the random test messages lie.
draw_stream(month, group, "Random split", random_train, random_test)

# %% [markdown]
# Look at the blocks. One incident has teal copies and amber copies at the same time.

# %%
# CORE: the score that the random split reports.
m_rand = train(X_s[random_train], y_s[random_train])
acc_random = accuracy(m_rand, X_s[random_test], y_s[random_test])
print(f"random split says            : {acc_random:.3f}")

# %% [markdown]
# **Predict:** what will the model reach next month: 90%, 75% or 59%?
#
# The repair is to cut at a date. We train on months 1 to 4 and test on month 5. Then each
# incident stays on one side.

# %%
# CORE: cut at a date, and then look at what really happens in month 6.
time_train, time_test = np.where(month < 4)[0], np.where(month == 4)[0]
m_time = train(X_s[time_train], y_s[time_train])
acc_time = accuracy(m_time, X_s[time_test], y_s[time_test])
acc_real = accuracy(train(X_s[past], y_s[past]), X_s[future], y_s[future])
print(f"time split says              : {acc_time:.3f}")
print(f"what month 6 really delivers : {acc_real:.3f}")

# %%
# PICTURE: the split by date.
draw_stream(month, group, "Cut at a date", time_train, time_test)

# %% [markdown]
# Next month gives 59%. The random split promised 90%.
#
# The time split says 50%. It is much nearer, and on the careful side, partly because it
# trained on one month less. The share of incident messages is large here, to make the
# effect plain.
#
# Why was the random split so kind? Divide its test messages in two: with a **twin** (the
# same incident) in training, and without.

# %%
# CORE: the random test, with and without a twin in training.
twin = np.isin(group[random_test], group[random_train])
X_r, y_r = X_s[random_test], y_s[random_test]
print(f"test messages with a twin in training: {twin.mean():.0%}")
print(f"  accuracy with a twin    {accuracy(m_rand, X_r[twin], y_r[twin]):.3f}")
print(f"  accuracy without a twin {accuracy(m_rand, X_r[~twin], y_r[~twin]):.3f}")

# %% [markdown]
# With a twin the model is nearly always right, because it remembers. Without one it
# reaches 84%, still far above 59%. The rest of the gap is drift: a random split shows the
# model all months.
#
# Keep each customer on one side of the cut too, if customers write often.
#
# **Keep:** train on the past. Test on the future.
#
# ## 4. How many labels are enough?
#
# **Why now:** the test is honest. Now somebody asks what 1,000 more labels would buy.
#
# You learn to play the piano. The first ten hours change a lot. The hours from 100 to 110
# change very little. A **learning curve** shows accuracy against the number of labels. We
# train the small model on 50 to 6,400 labels.

# %%
# CORE: a pool of labeled messages to draw from.
X_pool, y_pool = messages(9000, rng)
S_pool, S_test = small_view(X_pool), small_view(X_test)
sizes = [50, 100, 200, 400, 800, 1600, 3200, 6400]

# %% [markdown]
# `S_pool` and `S_test` are the small model's view of the pool and of the test messages.

# %%
# CORE: one point of the curve: the average over a few random picks of n labels.
def curve_point(n, repeats=6):
    out = []
    for _ in range(repeats if n < 3000 else 2):
        pick = rng.choice(len(y_pool), n, replace=False)
        m = train(S_pool[pick], y_pool[pick], decay=1e-3)
        out.append(accuracy(m, S_test, y_test))
    return np.mean(out)

# %% [markdown]
# One pick can be lucky, so we average 6 picks. For the two large sizes we average 2.

# %%
# CORE: all eight points. We pretend that we can afford only the first five.
measured = np.array([curve_point(n) for n in sizes])
for n, a in zip(sizes, measured):
    print(f"{n:5d} labels  {a:.3f}")

# %%
# PICTURE: the five points that we could afford.
draw_points(sizes, measured)

# %% [markdown]
# The points bend: each doubling brings less. A common shape for this is
# $a - b\,n^{-c}$.
#
# - $a$ is the ceiling with unlimited labels.
# - $b$ is how far below the ceiling the curve starts.
# - $c$ is how fast it catches up.

# %%
# CORE: find a, b and c that fit the points best.
def fit_curve(n, acc):
    """Least squares for a - b * n**-c: try each c, and solve for a and b."""
    best = None
    for c in np.linspace(0.05, 2, 196):
        A = np.column_stack([np.ones(len(n)), -np.asarray(n, float) ** -c])
        a, b = np.linalg.lstsq(A, acc, rcond=None)[0]
        err = ((A @ [a, b] - acc) ** 2).sum()
        if a <= 1 and (best is None or err < best[0]):
            best = (err, a, b, c)
    return best[1:]

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `for c in ...` | try 196 values of the speed |
# | `lstsq(...)[0]` | for this $c$, find the best $a$ and $b$. They are the first thing that it returns. |
# | `err` | the sum of squared gaps |
# | `a <= 1` | a ceiling above 100% makes no sense |

# %%
# CORE: fit on the first five points only.
a, b, c = fit_curve(sizes[:5], measured[:5])
predict = lambda n: a - b * np.asarray(n, float) ** -c
print(f"fitted on up to 800 labels: acc(n) = {a:.3f} - {b:.2f} * n^-{c:.2f}")

# %% [markdown]
# **Predict:** we have not used the three large sizes. Will the forecasts be within 1 point
# of the truth, or more than 5 points off?

# %%
# CORE: forecast, then check.
for n, m in list(zip(sizes, measured))[5:]:
    print(f"{n:5d} labels: forecast {predict(n):.3f}, measured {m:.3f}")

# %%
# PICTURE: the curve, the points we used and the points we held out.
draw_points(sizes, measured, predict)

# %% [markdown]
# All three are within 1 point. That is good luck of five averaged points on a smooth
# curve. With fewer or noisier points the far end can be badly off.
#
# The lesson page draws its curve with a smaller learner for two queues. So its numbers
# differ from these.
#
# **Keep:** trust the forecast for one doubling. Not for five.
#
# ## 5. Next month's model
#
# **Why now:** the model is good today. Messages drift, so we will train again and again.
#
# Retraining on a schedule is **continuous training**. It runs in steps.
#
# 1. Collect and check new labels.
# 2. Train a **candidate**, a model that wants to replace the one in use.
# 3. Test it at the gate.
# 4. Release it in small steps.
#
# ### A candidate: let the large model teach
#
# The large model can label 8,000 messages of the pool. A **soft** label is its whole row
# of shares. A **hard** label is only its chosen queue.

# %%
# CORE: the teacher's shares for 8,000 messages.
teacher_p = softmax(logits(large, X_pool[:8000]))
S_big = S_pool[:8000]
l_acc = accuracy(large, X_test, y_test)

# %% [markdown]
# **Predict:** which student is clearly better: one with 8,000 soft teacher labels, or one
# with 8,000 human labels?

# %%
# CORE: train the same small model in four ways.
students = {
    "400 human labels": small,
    "8,000 teacher labels, hard": train(S_big, teacher_p.argmax(1)),
    "8,000 teacher labels, soft": train(S_big, teacher_p),
    "8,000 human labels": train(S_big, y_pool[:8000]),
}

# %%
# CORE: the accuracy of each student.
for name, m in students.items():
    print(f"{name:28s} {accuracy(m, S_test, y_test):.3f}")
print(f"{'teacher itself':28s} {l_acc:.3f}")

# %%
# PICTURE: the same numbers as bars.
draw_students({n: accuracy(m, S_test, y_test) for n, m in students.items()}, l_acc)

# %% [markdown]
# Neither: 0.863 against 0.861. The teacher's labels do about as well as thousands of human
# ones, and cost much less.
#
# The gap to the teacher stays. It is the price of the small model's short view, and more
# labels do not close it.
#
# ### Better on average
#
# Class A has 90 children and gains 5 points. Class B has 10 children and loses 20. The
# school average still goes up.
#
# We build a second kind of candidate on purpose. It raises the scores of the two big
# queues and lowers the score of "other". We call it the **first candidate**. The soft
# student is the **second candidate**.

# %%
# CORE: the two candidates.
second = students["8,000 teacher labels, soft"]
shift = np.array([0.5, 0.3, 0, 0, -2.2])          # added to the five scores
first = (second[0], second[1] + shift)
for name, m in [("model in use", small), ("first candidate", first)]:
    print(f"{name:16s} overall {accuracy(m, S_test, y_test):.3f}")

# %% [markdown]
# A rule that looks at this one number only is the mistake that we run now.

# %%
# CORE: the run with the mistake: average only.
def gate_average_only(new_model, old_model):
    return accuracy(new_model, S_test, y_test) >= accuracy(old_model, S_test, y_test)

print("ship the first candidate?", gate_average_only(first, small))

# %% [markdown]
# It says ship. The first candidate is 4 points better overall.
#
# **Predict:** is it better for every queue?

# %%
# CORE: the score overall and for each queue.
def scorecard(model):
    pred = logits(model, S_test).argmax(1)
    out = {"overall": (pred == y_test).mean()}
    for k, q in enumerate(QUEUES):
        out[q] = (pred[y_test == k] == k).mean()
    return out

# %% [markdown]
# `pred[y_test == k]` keeps the answers for messages that truly belong to queue `k`.

# %%
# CORE: five queues, three models.
old, distilled = scorecard(small), scorecard(second)
favors_big_queues = scorecard(first)
counts = dict(zip(QUEUES, np.bincount(y_test)))
print(f"{'queue':12s} {'messages':>8s} {'in use':>7s} {'first':>7s} {'second':>7s}")
for q in ["overall"] + QUEUES:
    print(f"{q:12s} {counts.get(q, len(y_test)):8d} {old[q]:7.3f} "
          f"{favors_big_queues[q]:7.3f} {distilled[q]:7.3f}")

# %%
# PICTURE: the same table as bars. "falls" marks a drop of more than 2 points.
draw_queues([old, favors_big_queues, distilled])

# %% [markdown]
# No. "other" falls from 0.584 to 0.377. It is the smallest queue, so the average hides it.
#
# The repair is a **gate** with rules agreed before the test. The candidate must not lose
# overall, and no queue may drop more than 0.02.

# %%
# CORE: the gate.
def gate(new, old, min_gain=0.0, max_drop=0.02):
    reasons = [] if new["overall"] >= old["overall"] + min_gain else ["no overall gain"]
    reasons += [f"worse on '{q}' ({old[q]:.2f} -> {new[q]:.2f})"
                for q in QUEUES if new[q] < old[q] - max_drop]
    return not reasons, reasons

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `reasons = ...` | a first reason if the overall score did not rise enough |
# | `reasons += ...` | one reason for each queue that fell more than `max_drop` |
# | `return` | pass only if the list of reasons is empty |
#
# **Predict:** which candidate passes?

# %%
# CORE: both candidates at the gate.
print("distilled student     :", round(distilled["overall"], 3), gate(distilled, old))
print("favors large queues   :", round(favors_big_queues["overall"], 3),
      gate(favors_big_queues, old))

# %% [markdown]
# The second candidate passes. The first is refused for "other", although it beats the
# model in use overall.
#
# Here 0.862 is the 0.863 of the student table. The exact value lies between them and is
# rounded in two ways.
#
# After the gate, release in steps: run it unseen beside the old model, then give it a
# small share. Weeks 43 and 44 show how.
#
# **Keep:** look at every group before you say "better".
#
# ## 6. Let the small model go first
#
# **Why now:** most messages are easy. Why pay the large model for them?
#
# A clinic works like this: a nurse sees everybody, and sends the hard cases to a doctor. A
# **cascade** sends each message to the small model first. If its largest share is under a
# **threshold**, the large model gets the message too.

# %%
# PICTURE: the path of one message.
draw_cascade_path()

# %% [markdown]
# We use the model trained on our 400 labels. We also set aside 1,500 new labeled messages
# for later.

# %%
# CORE: the scores of the small model, and where the large model is right.
X_val, y_val = messages(1500, rng)                  # used only for calibration
Z_val, Z_test = logits(small, small_view(X_val)), logits(small, S_test)
C_SMALL, C_LARGE = 0.20, 4.00                       # example dollars per 1,000 messages
big_ok = logits(large, X_test).argmax(1) == y_test

# %%
# CORE: run a cascade. T divides the scores; T = 1 leaves them as they are.
def cascade(threshold, T):
    p = softmax(Z_test / T); conf = p.max(1); keep = conf >= threshold
    ok = np.where(keep, p.argmax(1) == y_test, big_ok)
    kept_acc = (p.argmax(1) == y_test)[keep].mean() if keep.any() else float("nan")
    promised = conf[keep].mean() if keep.any() else float("nan")
    return {"escalated": 1 - keep.mean(), "cost": C_SMALL + (1 - keep.mean()) * C_LARGE,
            "accuracy": ok.mean(), "kept": kept_acc, "promised": promised}

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `conf` | the largest share: how sure the model says it is |
# | `keep` | sure enough, so the small answer stays |
# | `ok` | right or wrong, from whichever model answered |
# | `escalated` | the share passed on to the large model |
# | `cost` | every message pays the small model; passed ones pay the large one too |

# %%
# CORE: print one cascade.
def show(name, T):
    m = cascade(0.9, T)
    print(f"{name}: threshold 0.90 -> escalated {m['escalated']:.0%}, "
          f"cost ${m['cost']:.2f}, accuracy {m['accuracy']:.3f}")
    print(f"    answers kept by the small model: promised {m['promised']:.3f}, "
          f"really right {m['kept']:.3f}")

# %% [markdown]
# Now the run with a mistake: we believe the raw shares of the model.
#
# **Predict:** the kept answers promise more than 98% on average. How many are really right?

# %%
# CORE: the run with the mistake: raw scores, as if they were honest.
show("raw scores", 1.0)

# %% [markdown]
# Only 90%. So the threshold of 0.90 lets through many more mistakes than it promises.
#
# The cost per 1,000 messages is the small price plus the passed share times the large
# price.
#
# $$\text{cost} = c_{\text{small}} + e \cdot c_{\text{large}}$$
#
# With the rounded share, $0.20 + 0.32 \times 4.00 = 1.48$. The cell prints 1.49, because
# it uses the unrounded share. A passed message costs 4.20 per 1,000: both models are paid.
#
# The lesson page uses another small model. So its costs and shares differ from these.
#
# ### It says 98% sure
#
# A friend who says "I am sure" about everything is not useful. A model is **calibrated**
# if, of all answers with 80% confidence, about 80% are right.

# %%
# CORE: ten groups by promised confidence: promise, reality and size of each.
def reliability(Z, y, T=1.0, bins=10):
    p = softmax(Z / T); conf, ok = p.max(axis=1), p.argmax(axis=1) == y
    rows, ece = [], 0
    for lo in np.arange(bins) / bins:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.sum() > 20:
            rows.append((conf[m].mean(), ok[m].mean(), m.sum()))
            ece += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return np.array(rows), ece        # ece: average gap, weighted by group size

# %% [markdown]
# Each group gives one dot: what it promised and how often it was right. Small groups of 20
# or fewer are left out.

# %%
# PICTURE: the raw model, group by group.
draw_reliability(reliability(Z_test, y_test)[0])

# %% [markdown]
# The rose line lies under the diagonal for high confidence: the model boasts.
#
# The repair is **temperature scaling** (week 22): divide all scores by one number $T$.
#
# $$p = \text{softmax}\!\left(\frac{z}{T}\right)$$
#
# Try it on one message with scores 5, 2 and 1.

# %%
# CORE: one message, before and after dividing by T = 2.
z = np.array([[5.0, 2.0, 1.0]])
for T in [1, 2]:
    print(f"T = {T}: scores {(z / T)[0]}  shares {softmax(z / T)[0].round(3)}")

# %% [markdown]
# The top share falls from 0.936 to 0.736. The order of the three stays, so the answer does
# not change.
#
# Which $T$ is best? Take the one that is least **surprised** by the 1,500 set-aside
# labels: a low average of minus the log of the share of the true queue (week 5).

# %%
# CORE: the average surprise for one value of T, and the best T.
def nll(Z, y, T):
    return -np.log(softmax(Z / T)[np.arange(len(y)), y] + 1e-12).mean()

Ts = np.linspace(0.5, 6, 111)
T_best = Ts[np.argmin([nll(Z_val, y_val, T) for T in Ts])]
print(f"best temperature on validation data: {T_best:.2f}")

# %% [markdown]
# **Predict:** after dividing by this $T$, does the accuracy of the small model change?

# %%
# CORE: the gap between promise and reality, before and after.
before, ece0 = reliability(Z_test, y_test)
after, ece1 = reliability(Z_test, y_test, T_best)
print(f"average gap between promise and reality on test data: "
      f"before {ece0:.3f}, after {ece1:.3f}")
print("accuracy before and after:", (Z_test.argmax(1) == y_test).mean().round(3),
      ((Z_test / T_best).argmax(1) == y_test).mean().round(3))

# %%
# PICTURE: before and after.
draw_reliability(before, after, T_best)

# %% [markdown]
# No. Dividing all scores by one number never changes which is largest. The gap falls from
# 0.103 to 0.019.
#
# Here 0.786 is the 0.785 from the start. The exact value lies between them and is rounded
# in two ways.

# %%
# CORE: the same threshold, now with honest shares.
show("calibrated", T_best)

# %% [markdown]
# Now promise and reality agree closely. Now 61% of the messages go to the large model, in
# place of 32%. Accuracy rises from 0.895 to 0.933.
#
# ### Every threshold at once
#
# To compare, we take a router that passes messages on at random.

# %%
# CORE: 80 thresholds, from "keep everything" to "pass everything on".
grid = [cascade(t, T_best) for t in np.linspace(0, 1.001, 80)]
cost, acc = [g["cost"] for g in grid], [g["accuracy"] for g in grid]
s_acc = (Z_test.argmax(1) == y_test).mean()

# %%
# PICTURE: cost against accuracy.
draw_tradeoff(cost, acc, C_SMALL, C_LARGE, s_acc, l_acc)

# %% [markdown]
# The space between the black line and the dashed line is the value of the confidence. A
# router that does not beat random passing is not routing.

# %%
# CORE: the cheapest cascade within one point of the large model.
good = [g for g in grid if g["accuracy"] >= l_acc - 0.01]
best = min(good, key=lambda g: g["cost"])
print(f"cheapest cascade within one point of the large model ({l_acc:.3f}): "
      f"${best['cost']:.2f}, {best['escalated']:.0%} escalated")

# %% [markdown]
# It costs 2.41 dollars for 1,000 messages, in place of 4.00.
#
# **Keep:** the small model answers what it is sure of. Check that its "sure" is true.
#
# ## 7. Does it pay?
#
# **Why now:** all of this costs money too. When is it paid back?
#
# A water filter costs money once and saves bottles each week. It also needs new
# cartridges. A model of our own is the same: a one-time cost, a saving and **upkeep**.
#
# Check the license first: some teacher models forbid training other models on their
# answers.
#
# $$m = \frac{F}{\frac{N}{1000}\,(c_{\text{before}} - c_{\text{after}}) - U}$$
#
# In words: $F$ is the one-time cost, $N$ the messages a month, and $U$ the upkeep a month.
# The two prices $c$ are for 1,000 messages. The result $m$ is in months.

# %%
# CORE: months until the savings have paid the one-time cost.
def break_even(F, N, before, after, U):
    net = N / 1000 * (before - after) - U           # saving of one month, after upkeep
    return F / net if net > 0 else float("inf")

# %% [markdown]
# Harbor: 12,000 dollars once, 4.00 against 0.40 dollars, and 600 of upkeep a month.
#
# **Predict:** with five times fewer messages, 100,000 a month, when is it paid back?

# %%
# CORE: the same project at five volumes.
print("lesson example, 500k requests a month:",
      break_even(12000, 500_000, 4.00, 0.40, 600), "months")
for N in [100_000, 200_000, 500_000, 2_000_000]:
    print(f"{N:>9,d} a month -> {break_even(12000, N, 4.00, 0.40, 600):6.1f} months")

# %% [markdown]
# Never (`inf`). The saving is 360 dollars a month, and the upkeep is 600.
#
# ### Compare with the cheapest rival
#
# The project must beat more than today's system. The cascade needs little work up front.
# The one-time costs and upkeep below are example values.

# %%
# CORE: three ways: (one-time cost, price per 1,000, upkeep a month).
N = 500                                             # thousands of messages a month
paths = {"large model only": (0, C_LARGE, 0),
         "cascade": (3000, best["cost"], 300),
         "distilled student": (12000, 0.40, 600)}
months = np.arange(0, 25)
totals = {name: F + months * (N * price + U) for name, (F, price, U) in paths.items()}

# %%
# PICTURE: what each way has cost after each month.
draw_months(months, totals)

# %%
# CORE: the totals after one and two years.
for name, total in totals.items():
    print(f"{name:18s} after 12 months ${total[12]:8,.0f}   "
          f"after 24 months ${total[24]:8,.0f}")

# %% [markdown]
# After 12 months the cascade is a little cheaper than the student. After 24 months the
# student is clearly cheaper.
#
# The table has no accuracy, and the student is weaker than the cascade. Put both numbers
# side by side, and let the product owners decide what a point is worth.
#
# Prices of hosted models often fall. A lower price makes the payback later, or never.
#
# **Keep:** count the upkeep. Expect prices to fall.
#
# ## Recap
#
# - Ask what is broken first. Training is the slowest tool.
# - Kappa and a checked sample say how far to trust labels.
# - A split by date predicted the next month. A random split rewarded memory.
# - A learning curve gives a forecast for about one doubling.
# - A gate that looks at every queue protects the small ones.
# - Calibrate the scores before a threshold uses them. A cascade must beat random passing.
# - Count one-time cost, saving and upkeep before you start.
#
# ## On your own machine
#
# With a real base model, the training step is the low-rank adapter from week 30. The rest
# of this notebook stays the same around it:
#
# ```python
# # one line of the training file: a message and the label the model should write
# {"messages": [{"role": "system", "content": GUIDE},
#               {"role": "user", "content": "Where is parcel 1182?"},
#               {"role": "assistant", "content": "lost parcel"}]}
#
# # your library or provider
# adapter = finetune(base_model, "train.jsonl", method="lora", rank=8, epochs=3)
# ok, reasons = gate(evaluate(adapter, "test_after_cutoff_date.jsonl"), current_scores)
# ```
#
# Next: open the practice notebook and write the pieces yourself.
