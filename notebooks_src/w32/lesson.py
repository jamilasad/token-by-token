# %% [markdown]
# # Week 32 · Distillation and synthetic data
#
# A large model can act as a **teacher**. A small model, the **student**, learns from it.
#
# This week asks one question. **What can a small model learn from a large one that no label says?**
#
# And what gets lost on the way?
#
# **What we build**
#
# 1. A label and a teacher's opinion, side by side.
# 2. Temperature, which makes small probabilities visible.
# 3. The distillation loss, by hand and then in code.
# 4. Two students that differ in one thing.
# 5. The reason for the factor $T^2$ in the loss.
# 6. A pipeline that trains a student on text the teacher wrote.
# 7. A model that copies a copy of itself, and what goes wrong.
#
# **How real work differs.** Real teachers have billions of weights and write long texts.
# Real filters include strong judge models.
#
# Here the teacher trains in seconds, and its facts are sums.
# So we can check every filter against the truth.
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
# | Blue | the teacher, or the original |
# | Violet | the student |
# | Green | the right answer, or correct |
# | Amber | what is kept, or the current generation |
# | Rose | wrong, or lost |
# | Gray | plain things, such as hard labels |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Softmax** (week 5): turns a list of scores into probabilities that add to 1.
# - **Cross-entropy** (week 5): small when the model gives the true answer a high probability.
# - **KL divergence** (week 5): how far one set of probabilities is from another.
# - **Temperature** (week 22): a number that divides the scores before the softmax.
# - **Fine-tuning** on examples (week 29): the model learns by copying good replies.

# %%
# CORE: load the libraries and fix the random numbers.
import collections, copy, math, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn, torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny matrices: one thread is faster than several
torch.set_printoptions(precision=3, sci_mode=False)

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same results as this page.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, VIOLET, GREEN = "#2747D4", "#7048C8", "#17694A"
AMBER, ROSE, GRAY, INK = "#C77700", "#C62F45", "#8A92A6", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _pbars(ax, names, p, colors, title, top=1.15):
    x = np.arange(len(names))
    ax.bar(x, p, color=colors, width=0.62)
    for i, v in enumerate(p):
        text = "<.001" if 0 < v < 0.001 else f"{v:.3f}" if 0 < v < 1 else f"{v:g}"
        ax.text(i, max(v, 0) + 0.02 * top, text, ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.set_xticks(x, names); ax.set_ylim(0, top); ax.set_title(title)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def draw_rows(names, rows, top=1.15):
    """One small bar chart for each (title, probabilities, color)."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.5, 1.9 * len(rows)),
                             squeeze=False)
    for ax, (title, p, color) in zip(axes[:, 0], rows):
        _pbars(ax, names, [float(v) for v in p], color, title, top)
    plt.tight_layout(h_pad=1.2); plt.show()


def draw_scores(names, rows):
    """Raw scores, teacher and student side by side."""
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    x = np.arange(len(names))
    for k, (label, z, color) in enumerate(rows):
        at = x + (k - 0.5) * 0.36
        ax.bar(at, z, 0.34, color=color, label=label)
        for a, v in zip(at, z):
            v = float(v)
            ax.text(a, v + (0.15 if v >= 0 else -0.15), f"{v:g}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9.5)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(x, names); ax.set_ylim(-4.2, 6.6); ax.legend(loc="upper right")
    ax.set_title("Raw scores for four classes"); plt.show()


def draw_terms(names, terms):
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    t = [float(v) for v in terms]
    ax.bar(names, t, color=[ROSE if v > 0 else GREEN for v in t], width=0.55)
    for i, v in enumerate(t):
        ax.text(i, v + (0.01 if v >= 0 else -0.01), f"{v:.3f}", ha="center",
                va="bottom" if v >= 0 else "top")
    ax.axhline(0, color=GRAY, lw=1); ax.set_ylim(-0.17, 0.31)
    ax.set_title(f"KL terms. Their sum is {sum(t):.3f}"); plt.show()


def draw_mix(hard, soft, lam):
    fig, ax = plt.subplots(figsize=(8, 2.3))
    a, b = (1 - lam) * hard, lam * soft
    ax.barh([0], [a], color=GRAY); ax.barh([0], [b], left=[a], color=BLUE)
    ax.text(a / 2, 0, f"hard part\n{a:.3f}", ha="center", va="center",
            color="white", fontweight="bold")
    ax.text(a + b / 2, 0, f"soft part\n{b:.3f}", ha="center", va="center",
            color="white", fontweight="bold")
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 0.95); ax.set_ylim(-0.6, 0.6)
    ax.set_title(f"The loss is {a + b:.3f}"); plt.show()


def draw_centers(centers, x, y):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2),
                               gridspec_kw={"width_ratios": [1, 1.25]})
    d = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    a.imshow(d, cmap="gray"); a.set_title("Distance between centers")
    a.set_xticks(range(10)); a.set_yticks(range(10))
    a.set_xlabel("class (dark means close)"); a.set_ylabel("class")
    b.imshow(x.numpy(), cmap="gray", aspect="auto")
    b.set_yticks(range(len(y)), [f"class {v}" for v in y.tolist()])
    b.set_xlabel("the 16 numbers of one example"); b.set_xticks([])
    b.set_title("Six examples")
    plt.tight_layout(); plt.show()


def draw_student_data(agree, differ, extra):
    fig, ax = plt.subplots(figsize=(8.5, 2.3))
    ax.barh([1], [agree], color=GREEN)
    ax.barh([1], [differ], left=[agree], color=ROSE)
    ax.barh([0], [extra], color=GRAY)
    ax.text(agree + differ + 60, 1, f"{agree} labels match the teacher, "
            f"{differ} do not", va="center")
    ax.text(extra + 60, 0, f"{extra}", va="center")
    ax.set_yticks([1, 0], ["labeled", "no labels"])
    ax.set_xlim(0, 4600); ax.set_xlabel("number of inputs")
    ax.set_title("What the student gets"); plt.show()


def draw_accuracy(table, teacher_acc):
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    for k, (name, acc) in enumerate(table.items()):
        ax.plot(acc, [k] * len(acc), "o", color=VIOLET, alpha=0.6, ms=7)
        ax.text(0.806, k + 0.3, f"{name}: average {np.mean(acc):.3f}", color=INK)
    ax.axvline(teacher_acc, color=BLUE, ls="--")
    ax.text(teacher_acc + 0.002, len(table) - 0.45, "teacher", color=BLUE)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(0.805, 0.93); ax.set_ylim(-0.4, len(table) - 0.2)
    ax.set_xlabel("test accuracy (one dot per seed)"); ax.invert_yaxis()
    plt.show()


def draw_longer(steps, curve):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for (name, v), style, color in zip(curve.items(), ["s--", "o-"], [GRAY, VIOLET]):
        ax.plot(steps, v, style, color=color, lw=2.2, label=name)
    ax.set_xscale("log", base=2); ax.set_xticks(steps, [str(s) for s in steps])
    ax.set_xlabel("training steps"); ax.set_ylabel("test accuracy")
    ax.set_title("More training helps one student only"); ax.legend(); plt.show()


def draw_t2(Ts, raw, fixed):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), sharey=True)
    for ax, v, title in [(axes[0], raw, "gradient size"),
                         (axes[1], fixed, "gradient size times T squared")]:
        ax.bar([str(T) for T in Ts], v, color=BLUE, width=0.6)
        ax.set_title(title); ax.set_xlabel("temperature T")
    plt.tight_layout(); plt.show()


def draw_sweep(Ts, sweep, hard):
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    ax.errorbar(Ts, [np.mean(v) for v in sweep], yerr=[np.std(v) for v in sweep],
                fmt="o-", color=VIOLET, capsize=3, label="student with soft targets")
    ax.axhline(hard, color=GRAY, ls="--", label="student with hard labels only")
    ax.set_xscale("log", base=2); ax.set_xticks(Ts, [str(T) for T in Ts])
    ax.set_xlabel("temperature T"); ax.set_ylabel("test accuracy")
    ax.set_ylim(0.81, 0.93); ax.legend(loc="upper right")
    ax.set_title("Average of 3 seeds, bars show the spread"); plt.show()


def draw_facts(value, title, bad=None, note=""):
    """Two grids, plus and minus. value: fact -> number from 0 to 1."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, op in zip(axes, ["plus", "minus"]):
        for a, o, b in facts:
            if o != op:
                continue
            v = value.get((a, o, b), 0)
            missed = bad is not None and bad(a, o, b)
            ax.add_patch(plt.Rectangle((b, a), 0.92, 0.92,
                         fc=ROSE if missed else AMBER,
                         alpha=1 if missed else 0.08 + 0.92 * v))
        ax.set_xlim(-0.1, 10); ax.set_ylim(10, -0.1); ax.set_aspect("equal")
        ax.set_xticks(np.arange(10) + 0.46, range(10))
        ax.set_yticks(np.arange(10) + 0.46, range(10))
        ax.tick_params(length=0); ax.set_title(f"a {op} b")
        ax.set_xlabel("b"); ax.set_ylabel("a")
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle(title, fontweight="bold")
    if note:
        fig.text(0.5, 0.01, note, ha="center", color=INK)
    plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.show()


def draw_seen(lines, title):
    """Shade each fact by how often the lines ask it. Rose: never asked."""
    n = collections.Counter(parse(l)[:3] for l in lines if parse(l))
    top = max(math.log1p(n[f]) for f in facts)
    draw_facts({f: math.log1p(n[f]) / top for f in facts}, title,
               bad=lambda *f: n[f] == 0,
               note="darker amber: asked more often.  rose: never asked")


def draw_funnel(stages):
    """stages: list of (name, lines)."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for k, (name, lines) in enumerate(stages):
        good = [g for g in map(parse, lines) if g]
        right = sum(true_answer(*g[:3]) == g[3] for g in good)
        wrong = len(lines) - right
        ax.barh(k, right, color=GREEN); ax.barh(k, wrong, left=right, color=ROSE)
        ax.text(len(lines) + 40, k, f"{len(lines)} lines, {wrong} not right",
                va="center")
    ax.set_yticks(range(len(stages)), [s[0] for s in stages]); ax.invert_yaxis()
    ax.set_xlim(0, 4300); ax.set_xlabel("lines (green: right, rose: wrong)")
    ax.set_title("The pipeline, one filter at a time"); plt.show()


def draw_students(rows, teacher_score):
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    for k, (name, lines, score) in enumerate(rows):
        ax.barh(k, score, color=VIOLET, height=0.6)
        ax.text(score - 0.015, k, f"{score:.2f}  ({lines} lines)", va="center",
                ha="right", color="white", fontweight="bold")
    ax.axvline(teacher_score, color=BLUE, ls="--")
    ax.text(teacher_score + 0.01, -0.55, "teacher", color=BLUE, va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 1.15); ax.set_ylim(len(rows) - 0.4, -0.8)
    ax.set_xlabel("share of the 155 facts the student knows")
    ax.set_title("A smaller set teaches more"); plt.show()


def draw_source(p_first):
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    ax.bar(np.arange(1, len(p_first) + 1), p_first, color=BLUE, width=1.0)
    ax.set_xlabel("word number (1 is the most common)")
    ax.set_ylabel("share of real text")
    ax.set_title("A few common words, many rare ones"); plt.show()


def draw_generation(old, new, V):
    a, b = np.bincount(old, minlength=V), np.bincount(new, minlength=V)
    order = np.argsort(-a, kind="stable")
    x = np.arange(1, V + 1)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    kept = b[order] > 0
    ax.plot(x[kept], b[order][kept], "o", color=AMBER, ms=3.5,
            label="after one generation")
    ax.step(x, a[order], color=BLUE, where="mid", lw=2, label="real text")
    lost = x[(a[order] > 0) & (b[order] == 0)]
    ax.plot(lost, np.zeros(len(lost)) + 0.3, "x", color=ROSE, ms=5,
            label=f"lost: {len(lost)} words")
    ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 2000)
    ax.set_yticks([0, 1, 10, 100, 1000], ["0", "1", "10", "100", "1000"])
    ax.set_title("The rare words on the right are the first to go")
    ax.set_xlabel("words, sorted by count in the real text")
    ax.set_ylabel("times used"); ax.legend(); plt.show()


def draw_collapse(runs, V):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True)
    for (name, h), color, style in zip(runs.items(), [ROSE, GRAY, BLUE],
                                       ["o-", "s--", "^-"]):
        ax[0].plot(h[:, 0], style, ms=3.5, color=color, label=name)
        ax[1].plot(h[:, 1], style, ms=3.5, color=color, label=name)
    ax[0].set_ylim(0, 1.07 * V); ax[1].set_ylim(0, 3.5)
    ax[0].set_title("Different words used"); ax[1].set_title("Entropy of the text")
    ax[0].set_ylabel("words"); ax[1].set_ylabel("bits per word")
    for a in ax:
        a.set_xlabel("generation")
    ax[0].legend(fontsize=9, loc="lower left")
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. What a label leaves out
#
# **Why now:** labels, answers and comparisons all cost the time of people.
# A trained model has an opinion on everything, for free.
#
# The sentence is "the cat sat on the". The text says the next word is "mat".
#
# As a target, that is a 1 for "mat" and a 0 for every other word.
# This is a **hard label**. Here are six words that might come next.

# %%
# CORE: the six words and the hard label.
words = ["mat", "rug", "sofa", "floor", "moon", "seven"]
hard_label = torch.tensor([1.0, 0, 0, 0, 0, 0])
print(dict(zip(words, hard_label.tolist())))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows(words, [("hard label: one word", hard_label,
                   GRAY)])

# %% [markdown]
# **Guess first:** one student guesses "rug". Another guesses "seven".
# What does the hard label say? Is "rug" better, or are they equally wrong?

# %%
# CORE: what the hard label says about two wrong guesses.
for guess in ("rug", "seven"):
    print(f"{guess:6s} gets {hard_label[words.index(guess)].item():.3f}")

# %% [markdown]
# **Answer:** they are equally wrong. Both get 0.
#
# Now ask a teacher. It gives each word a **score**, also called a logit. A higher score means more likely.
# Softmax turns the scores into probabilities.

# %%
# CORE: the teacher's scores, turned into probabilities.
teacher_logits = torch.tensor([6.0, 4.8, 4.1, 3.9, -0.5, -2.0])
p = teacher_logits.softmax(0)
for w, z, v in zip(words, teacher_logits, p):
    print(f"{w:6s} score {z:5.1f}   probability {v:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows(words, [("hard label", hard_label, GRAY), ("teacher", p, BLUE)])

# %% [markdown]
# **Notice:** "rug" gets 0.191 and "seven" gets 0.000 (less than 0.001).
# Several things can be sat on, and a number is not one of them.
#
# Such a row of probabilities is called **soft targets**.
# Training a small model to copy them is **knowledge distillation**.
# Hinton, Vinyals and Dean named it in a 2015 paper.
#
# **Your turn:** which wrong word gets the most credit from the teacher?
# Change `guess` and run the cell to see.

# %%
# CORE: the credit for one wrong guess, from both targets.
guess = "sofa"
i = words.index(guess)
print(f"{guess}: hard label {hard_label[i].item():.3f}, teacher {p[i].item():.3f}")

# %% [markdown]
# **Answer:** "rug", with 0.191. "sofa" comes next with 0.095.
#
# **Keep this:** a hard label describes one word. The teacher's row describes all six.
#
# ## 2. Temperature
#
# **Why now:** a good teacher is very sure. Then its opinion hides in the third decimal.
#
# In week 22 you divided the scores by a **temperature** $T$ before the softmax:
#
# $$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$
#
# Here $z_i$ is the score of word $i$. A $T$ above 1 flattens the row.
#
# The **entropy** says how spread out a row is. It is 0 for a hard label.
# Six equal words give 1.79, the largest value for six words.
#
# **Guess first:** what happens at $T = 20$? Does "mat" stay alone at the top?
# Does the order turn around? Or do all words become almost equal?

# %%
# CORE: the same scores at four temperatures.
for T in (1, 2, 4, 20):
    p = (teacher_logits / T).softmax(0)
    entropy = -(p * p.log()).sum().item()
    row = "  ".join(f"{w} {v:.3f}" for w, v in zip(words, p))
    print(f"T = {T:2d}  {row}   entropy {entropy:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows(words, [(f"teacher at T = {T}", (teacher_logits / T).softmax(0), BLUE)
                  for T in (1, 4, 20)])

# %% [markdown]
# **Answer:** all become almost equal, from 0.194 down to 0.130.
#
# | Temperature | What you can see |
# |---|---|
# | 1 | "moon" and "seven" look the same, near 0.001 |
# | 4 | "moon" 0.060 and "seven" 0.041 can be told apart |
# | 20 | the information drowns |
#
# Does the order of the words ever change?

# %%
# CORE: the order of the words, from likely to unlikely, at each temperature.
for T in (1, 4, 20):
    order = (teacher_logits / T).softmax(0).argsort(descending=True)
    print(f"T = {T:2d}:", " > ".join(words[i] for i in order))

# %% [markdown]
# **Notice:** the order never changes. Temperature changes only the gaps.
#
# ### A very sure teacher
#
# Some teachers give almost everything to one word. Here are the scores of such a teacher.
#
# **Guess first:** at $T = 1$, what can a student learn from it that the label does not say?

# %%
# CORE: a very sure teacher, at T = 1 (a mistake) and at T = 3.
sure_logits = torch.tensor([15.0, 7.5, 6.2, 5.9, 0.5, -2.0])
for T in (1, 3):
    q = (sure_logits / T).softmax(0)
    print(f"T = {T}: ", "  ".join(f"{w} {v:.3f}" for w, v in zip(words, q)))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows(words, [("hard label", hard_label, GRAY),
                  ("very sure teacher at T = 1", sure_logits.softmax(0), BLUE),
                  ("very sure teacher at T = 3", (sure_logits / 3).softmax(0), BLUE)])

# %% [markdown]
# **Answer:** almost nothing. At $T = 1$ the row is 0.999 for "mat". It looks like the label.
#
# **The fix:** raise the temperature. At $T = 3$ the order appears again.
#
# **Your turn:** find the smallest $T$ where the other words together get more than a quarter.

# %%
# CORE: the share of all words except "mat", for the very sure teacher.
for T in (1, 2, 3, 4, 5):
    q = (sure_logits / T).softmax(0)
    print(f"T = {T}: the other words get {1 - q[0].item():.1%}")

# %% [markdown]
# **Answer:** $T = 4$, with 29.0 percent. At $T = 3$ it is 16.3 percent.
#
# In practice values from 1 to 5 are common. The best one is found by trying.
#
# **Keep this:** temperature makes the small probabilities visible, and never changes the order.
#
# ## 3. One loss with two parts
#
# **Why now:** now both opinions are visible. How far apart are they?
#
# A small case with four classes. The true class is "cat".
# The teacher and the student each give four scores.

# %%
# CORE: the scores of the teacher and the student.
classes = ["cat", "dog", "fox", "bus"]
z_t = torch.tensor([5.0, 3.5, 2.0, -3.0])          # teacher
z_s = torch.tensor([2.0, 0.5, 1.5, 0.0])           # student
T, lam = 2, 0.7
print("teacher:", z_t.tolist()); print("student:", z_s.tolist())

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_scores(classes, [("teacher", z_t, BLUE), ("student", z_s, VIOLET)])

# %% [markdown]
# **Notice:** the teacher puts "dog" second. The student puts "fox" second.
#
# The student should match the teacher **at the same temperature**. So we divide both by $T = 2$.

# %%
# CORE: divide both by T, then softmax.
p_t = (z_t / T).softmax(0)
p_s = (z_s / T).softmax(0)
print("teacher at T = 2:", p_t)
print("student at T = 2:", p_s)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows(classes, [("teacher at T = 2", p_t, BLUE),
                    ("student at T = 2", p_s, VIOLET)], top=0.8)

# %% [markdown]
# The **KL divergence** from week 5 measures the distance between the two rows.
# Each class gives one term: $p_T \log (p_T / p_S)$.
# Here $p_T$ is the teacher's probability and $p_S$ is the student's.

# %%
# CORE: one KL term for each class, then the sum.
terms = p_t * (p_t / p_s).log()
kl = terms.sum()
print("terms:", terms)
print(f"KL = {kl.item():.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_terms(classes, terms)

# %% [markdown]
# **Notice:** the sum is 0.229. A term is positive where the teacher gives more than the student.
#
# The soft part of the loss is this sum, multiplied by $T^2$. Section 5 shows why.

# %%
# CORE: the soft part.
soft = T * T * kl
print(f"soft part = {T * T} x {kl.item():.3f} = {soft.item():.3f}")

# %% [markdown]
# There is also the **hard part**: the cross-entropy with the true label "cat".
#
# **Guess first:** which temperature does the hard part use? 2, 1 or 0.7?

# %%
# CORE: the hard part, then the mix of both parts.
p_cat = z_s.softmax(0)[0]                          # student at T = 1
hard = -p_cat.log()
loss = (1 - lam) * hard + lam * soft
print(f"hard part = -log {p_cat.item():.3f} = {hard.item():.3f}")
print(f"loss = 0.3 x {hard.item():.3f} + 0.7 x {soft.item():.3f} = {loss.item():.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_mix(hard.item(), soft.item(), lam)

# %% [markdown]
# **Answer:** 1. The hard part asks what the student believes in normal use.
#
# $$L = (1 - \lambda)\,\underbrace{\text{CE}(\text{label}, p_S)}_{\text{hard}}
# \;+\; \lambda\, T^2\, \underbrace{\text{KL}\big(p_T \,\|\, p_S\big)}_{\text{soft}}$$
#
# In the soft part, $p_T$ and $p_S$ are both computed at temperature $T$.
# The number $\lambda$ (say "lambda") sets the balance.
#
# | Part | What it says | Here, $T = 2$, $\lambda = 0.7$ |
# |---|---|---|
# | $\text{CE}$ | How wrong is the student on the true label? | 0.675 |
# | $\text{KL}$ | How far is the student from the teacher? | 0.229 |
# | $T^2$ | Gives the soft part back its size. | 4 |
# | $L$ | The mix of the two. | 0.845 |
#
# PyTorch has the KL sum built in, as `F.kl_div`.

# %%
# CORE: the same KL with PyTorch.
kl_torch = F.kl_div(F.log_softmax(z_s / T, -1), F.softmax(z_t / T, -1),
                    reduction="sum")
print(f"F.kl_div: {kl_torch.item():.3f}    by hand: {kl.item():.3f}")

# %% [markdown]
# **Notice:** the same number. `F.kl_div` wants the **logarithms** of the student's row first.
#
# Now put all of it into one function, for a whole batch of examples.

# %%
# CORE: the distillation loss.
def distill_loss(student_logits, teacher_logits, y, T=3.0, lam=0.9):
    soft = F.kl_div(F.log_softmax(student_logits / T, -1),
                    F.softmax(teacher_logits / T, -1), reduction="batchmean")
    hard = F.cross_entropy(student_logits, y)
    return (1 - lam) * hard + lam * T * T * soft

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `log_softmax(student_logits / T)` | The student's row at temperature `T`, as logarithms. |
# | `softmax(teacher_logits / T)` | The teacher's row at the same temperature. |
# | `reduction="batchmean"` | Sums over the classes, then averages over the examples. |
# | `cross_entropy(student_logits, y)` | The hard part, at temperature 1. |
# | `return ...` | Mixes them with `lam`, and multiplies the soft part by `T * T`. |

# %%
# CORE: the function gives the number that we computed by hand.
y_cat = torch.tensor([0])                          # class 0 is "cat"
value = distill_loss(z_s[None], z_t[None], y_cat, T=2, lam=0.7)
print(f"loss = {value.item():.3f}")

# %% [markdown]
# **Notice:** 0.845 again. `z_s[None]` makes a batch with one example.
#
# **Your turn:** set $\lambda$ so that the teacher counts nothing. What is the loss then?

# %%
# CORE: three settings of lambda.
for l in (0.0, 0.7, 1.0):
    v = distill_loss(z_s[None], z_t[None], y_cat, T=2, lam=l)
    print(f"lambda = {l}: loss = {v.item():.3f}")

# %% [markdown]
# **Answer:** $\lambda = 0$. The loss is 0.675, the hard part alone.
# At $\lambda = 1$ only the teacher counts, and the loss is 0.917.
#
# **Keep this:** the loss mixes one part about the true label and one about the teacher.
#
# ## 4. Two students, one difference
#
# **Why now:** does the teacher help? We train two students, side by side.
#
# The task has ten classes. Each example is a list of 16 numbers.
# The classes come in five pairs of near neighbors: 0 and 1, 2 and 3, and so on.
# So some mistakes are far more sensible than others.

# %%
# CORE: the ten class centers, and a function that draws examples.
rng = np.random.default_rng(0)
family = rng.normal(size=(5, 16)) * 1.0
centers = np.repeat(family, 2, axis=0) + rng.normal(size=(10, 16)) * 0.45

def draw(n, seed):
    r = np.random.default_rng(seed)
    y = r.integers(0, 10, n)
    x = centers[y] + 0.9 * r.normal(size=(n, 16))
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_centers(centers, *draw(6, 1))

# %% [markdown]
# **Notice:** the dark 2 by 2 squares on the diagonal are the five pairs.
# The points overlap, so even a perfect model is sometimes wrong.
#
# Three small helpers come next: build a network, measure it, and count its numbers.

# %%
# CORE: a small network, its accuracy, and its size.
def mlp(width):
    return nn.Sequential(nn.Linear(16, width), nn.ReLU(), nn.Linear(width, 10))

def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(-1) == y).float().mean().item()

count = lambda m: sum(p.numel() for p in m.parameters())

# %% [markdown]
# **Notice:** `width` is the number of hidden units. A wider network has more numbers to learn.
#
# The teacher is wide, and it sees 8,000 labeled examples.

# %%
# CORE: the teacher's training data, and the test data.
x_big, y_big = draw(8000, 1)
x_test, y_test = draw(5000, 2)                     # never used for training
print("training:", tuple(x_big.shape), "  test:", tuple(x_test.shape))

# %% [markdown]
# **Notice:** each row is one example with 16 numbers.

# %%
# CORE: train the teacher.
torch.manual_seed(0)
teacher = mlp(128)
opt = torch.optim.Adam(teacher.parameters(), lr=2e-3, weight_decay=1e-4)
for step in range(500):
    i = torch.randint(0, 8000, (128,))
    loss = F.cross_entropy(teacher(x_big[i]), y_big[i])
    opt.zero_grad(); loss.backward(); opt.step()

# %%
# CORE: how good is the teacher, and how small is the student?
acc_t = accuracy(teacher, x_test, y_test)
print(f"teacher: {count(teacher)} parameters, 8000 labeled examples, "
      f"test accuracy {acc_t:.3f}")
print(f"student: {count(mlp(16))} parameters")

# %% [markdown]
# **Notice:** the student has about one eighth of the teacher's numbers.
#
# Now look at the teacher's row for one new example.

# %%
# CORE: the teacher's probabilities for one example, at T = 1 and T = 3.
x0, y0 = draw(1, 11)
with torch.no_grad():
    rows = {T: (teacher(x0)[0] / T).softmax(0) for T in (1, 3)}
for T, row in rows.items():
    print(f"true class {y0.item()}, teacher at T = {T}:", row)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows([str(k) for k in range(10)],
          [(f"teacher at T = {T}  (green: true class)", row,
            [GREEN if k == y0.item() else BLUE for k in range(10)])
           for T, row in rows.items()])

# %% [markdown]
# **Notice:** the teacher ranks class 0 first, but the true class is 1.
# The two are neighbors, and the row says that class 1 is the next best.
# This is information about the classes, and every example carries it.
#
# Now the student's own data. It has 200 labeled examples.
# There are also 4,000 more inputs, with no labels at all.

# %%
# CORE: the student's data, and how often a label disagrees with the teacher.
x_small, y_small = draw(200, 3)
x_unl, _ = draw(4000, 4)                           # labels thrown away
with torch.no_grad():
    differ = (teacher(x_small).argmax(-1) != y_small).sum().item()
print(f"{differ} of 200 labels differ from the teacher's top answer")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_student_data(len(y_small) - differ, differ, len(x_unl))

# %% [markdown]
# **Notice:** where classes overlap, a label is partly luck.
# The teacher's row says how unsure the case is.
#
# The next cell is long, because it is one function. It trains one student.

# %%
# CORE: train one student. lam = 0 means hard labels only.
def train_student(x, y, lam, T=3.0, seed=0, steps=400, unlabeled=None):
    torch.manual_seed(seed)
    student = mlp(16)
    opt = torch.optim.Adam(student.parameters(), lr=5e-3)
    with torch.no_grad():
        t_logits = teacher(x)
        u_logits = teacher(unlabeled) if unlabeled is not None else None
    for step in range(steps):
        i = torch.randint(0, len(x), (64,))
        loss = distill_loss(student(x[i]), t_logits[i], y[i], T, lam)
        if unlabeled is not None:
            j = torch.randint(0, len(unlabeled), (64,))
            loss = loss + T * T * F.kl_div(
                F.log_softmax(student(unlabeled[j]) / T, -1),
                F.softmax(u_logits[j] / T, -1), reduction="batchmean")
        opt.zero_grad(); loss.backward(); opt.step()
    return student

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `t_logits = teacher(x)` | The teacher scores each input once. Its weights never change. |
# | `i = torch.randint(...)` | Picks 64 labeled examples for this step. |
# | `distill_loss(...)` | The mixed loss from section 3. |
# | `if unlabeled is not None` | Adds a soft part for inputs that have no label. |
# | `opt.zero_grad(); ...` | Clears, finds the gradients, takes one step. |
#
# **Guess first:** how far can the teacher's rows lift a student with only 200 labels?

# %%
# CORE: three ways to train the same student.
runs = {
    "hard labels only": dict(lam=0.0),
    "teacher probabilities": dict(lam=0.9),
    "teacher + 4000 unlabeled": dict(lam=0.9, unlabeled=x_unl),
}

# %%
# CORE: run each way with five seeds.
table = {}
for name, kw in runs.items():
    acc = [accuracy(train_student(x_small, y_small, seed=s, **kw), x_test, y_test)
           for s in range(5)]
    table[name] = acc
    print(f"{name:26s} test accuracy {np.mean(acc):.3f}  "
          f"(5 seeds: {min(acc):.3f} to {max(acc):.3f})")
print(f"{'the teacher itself':26s} test accuracy {acc_t:.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_accuracy(table, acc_t)

# %% [markdown]
# **Answer:** from 0.824 to 0.900. The teacher has 0.914.
# Nothing about the student changed, only what it was told.
#
# With 4,000 more inputs without labels it reaches 0.906.
# A teacher can label as many inputs as you can find.
# For a language model, every position in every text is an input.
#
# **Guess first:** we train longer. What happens to the student with hard labels?

# %%
# CORE: the two students after 50 to 800 steps, averaged over 3 seeds.
steps = [50, 100, 200, 400, 800]
curve = {}
with torch.random.fork_rng():                      # keeps later cells unchanged
    for name, lam_ in [("hard labels", 0.0), ("teacher probabilities", 0.9)]:
        curve[name] = [np.mean([accuracy(train_student(
            x_small, y_small, lam_, seed=s, steps=k), x_test, y_test)
            for s in range(3)]) for k in steps]

# %%
# CORE: print the curve as a small table.
print("steps  hard labels  teacher probabilities")
for k, a, b in zip(steps, curve["hard labels"], curve["teacher probabilities"]):
    print(f"{k:5d}  {a:11.3f}  {b:21.3f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_longer(steps, curve)

# %% [markdown]
# **Answer:** it gets worse. It is best at 200 steps, and then it slips.
# It starts to fit the unlucky labels. This is **overfitting**.
#
# The student with teacher probabilities keeps improving.
# Early on, at 50 and 100 steps, the hard labels are ahead.
#
# **Keep this:** soft targets give a small student more to learn from each example.
#
# ## 5. Why multiply by $T^2$?
#
# **Why now:** you have used $T^2$ twice. Here is the reason.
#
# A **gradient** says how hard the loss pushes each score.
# A higher temperature makes the soft part push much less.
#
# The score is divided by $T$ on its way in, which gives a factor $1/T$.
# The flatter rows also differ less, by roughly another $1/T$.
#
# **Guess first:** from $T = 1$ to $T = 8$, by what factor does the gradient shrink?
#
# We measure it on random scores for 200 examples.

# %%
# CORE: the gradient size of the soft loss, with and without the factor.
s = torch.randn(200, 10); t = torch.randn(200, 10)
Ts, raw, fixed = [1, 2, 4, 8, 16], [], []
for T in Ts:
    z = s.clone().requires_grad_(True)
    F.kl_div(F.log_softmax(z / T, -1), F.softmax(t / T, -1),
             reduction="batchmean").backward()
    raw.append(z.grad.norm().item()); fixed.append(raw[-1] * T * T)

# %%
# CORE: print the two columns.
print("   T   gradient size   times T squared")
for T, a, b in zip(Ts, raw, fixed):
    print(f"{T:4d}   {a:13.6f}   {b:15.4f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_t2(Ts, raw, fixed)

# %% [markdown]
# **Answer:** about 64 times, which is $8^2$. Times $T^2$ the size stays at about 0.029.
#
# Without the factor, the soft part would fade as $1/T^2$.
# Then your $\lambda$ would change its meaning every time you changed $T$.
#
# These random scores are small. With larger scores, the rule holds only at high $T$.
# The four scores of section 3 are larger. There the product grows first, then levels off.

# %%
# CORE: the four scores of section 3, at six temperatures.
for T in (1, 2, 3, 4, 6, 8):
    k = F.kl_div(F.log_softmax(z_s / T, -1), F.softmax(z_t / T, -1), reduction="sum")
    print(f"T = {T}:  KL {k.item():.3f}   T squared x KL {T * T * k.item():.3f}")

# %% [markdown]
# **Notice:** without the factor the value falls from 0.335 to 0.037.
# With it, the value rises from 0.335 and grows more and more slowly.
#
# ### Which temperature?
#
# **Guess first:** is there one best $T$ for our student?

# %%
# CORE: train students at six temperatures, three seeds each.
temps = [0.5, 1, 2, 4, 8, 16]
sweep = [[accuracy(train_student(x_small, y_small, lam=0.9, T=T, seed=s),
                   x_test, y_test) for s in range(3)] for T in temps]
print({T: round(float(np.mean(v)), 3) for T, v in zip(temps, sweep)})

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_sweep(temps, sweep, np.mean(table["hard labels only"]))

# %% [markdown]
# **Answer:** not a sharp one. From 2 to 4 the average is the same, 0.899.
# Every temperature here beats hard labels by far.
#
# Compare the gaps between temperatures with the bars before you draw a conclusion.
#
# **Keep this:** multiply the soft part by $T^2$, then tune $T$ freely.
#
# ## 6. The teacher writes the lesson
#
# **Why now:** often we see only the teacher's text, not its scores.
# Then the text must carry the knowledge.
#
# Training data written by a model is called **synthetic data**.
# A known recipe for it was described as **self-instruct** in 2022.
#
# | Step | What | Why |
# |---|---|---|
# | Seed | Start each request from a different beginning. | Variety. |
# | Generate | Let the teacher write. | The raw data. |
# | Rule | Drop malformed lines and impossible facts. | Cheap checks first. |
# | Judge | Keep a line only if the teacher agrees with it again. | Fewer errors. |
# | Remove copies | Keep a few of each. | Favorites do not take over. |
# | Train | The student learns from what is left. | Then test on real data. |
#
# Our teacher is a tiny GPT. It learns sums from an imperfect source.
#
# 12 percent of the answers in that source are wrong, and some lines are garbled.
# Small numbers are far more common than large ones, as in real text.

# %%
# CORE: the words of the sums language.
digits = [str(i) for i in range(19)]
vocab = ["<pad>", "<bos>", "<end>", "what", "is", "?", "plus", "minus", "so"] + digits
stoi = {w: i for i, w in enumerate(vocab)}
PAD, BOS, END = 0, 1, 2
enc = lambda text: [stoi[w] for w in text.split()]
weights = [1 / (i + 1) for i in range(10)]         # small numbers are common

# %%
# CORE: one line of the imperfect source.
def true_answer(a, op, b):
    return a + b if op == "plus" else a - b

def web_line(r):
    a, b = r.choices(range(10), weights)[0], r.choices(range(10), weights)[0]
    op = r.choice(["plus", "minus"])
    if op == "minus" and b > a:
        a, b = b, a
    ans = true_answer(a, op, b)
    if r.random() < 0.12:                          # a wrong answer
        ans = min(18, max(0, ans + r.choice([-2, -1, 1, 2])))
    line = f"what is {a} {op} {b} ? {ans}".split()
    if r.random() < 0.06:                          # a garbled line
        r.shuffle(line)
    return " ".join(line)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `r.choices(range(10), weights)` | Picks a number. Small numbers come more often. |
# | `if op == "minus" and b > a` | Swaps the two, so no answer is below 0. |
# | `if r.random() < 0.12` | Makes 12 percent of the answers wrong. |
# | `if r.random() < 0.06` | Shuffles the words of 6 percent of the lines. |
#
# A **fact** is one question with its true answer. Count the facts that exist.

# %%
# CORE: all facts, and four lines of the source.
facts = [(a, op, b) for a in range(10) for b in range(10)
         for op in ("plus", "minus") if op == "plus" or a >= b]
r = random.Random(0)
print("\n".join(web_line(r) for _ in range(4)))
print("different facts to know:", len(facts))

# %% [markdown]
# **Notice:** 155 facts. Subtraction has fewer, because no answer is below 0.
#
# The source also produces bad lines. Here are one garbled line and one wrong line.

# %%
# CORE: find one garbled and one wrong line.
r = random.Random(3)
sample = [web_line(r) for _ in range(200)]
good_form = [l for l in sample if l.startswith("what is") and l.split()[5] == "?"]
garbled = next(l for l in sample if l not in good_form)
wrong = next(l for l in good_form
             if true_answer(int(l.split()[2]), l.split()[3], int(l.split()[4]))
             != int(l.split()[6]))
print("garbled:", garbled, "\nwrong:  ", wrong)

# %% [markdown]
# **Notice:** a garbled line has its words in a strange order. A wrong line looks fine.
#
# Some facts are asked far more often than others. This picture shows how often.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
chance = {(a, o, b): weights[a] * weights[b] * (2 if o == "minus" and a > b else 1)
          for a, o, b in facts}
draw_facts({f: math.log1p(30 * v) / math.log1p(30) for f, v in chance.items()},
           "How often the source asks each fact",
           note="darker amber: asked more often")

# %% [markdown]
# **Notice:** the top left corner is dark. Large numbers are rare.
#
# The next cells are the tiny GPT of week 21. **Nothing is new here, you wrote this in week 21.**

# %%
# CORE: nothing new here, you wrote this in week 21. One block.
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        parts = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q, k, v = [t.view(B, T, self.heads, D // self.heads).transpose(1, 2)
                   for t in parts]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.ln2(x))

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `qkv`, `proj` | Attention: words look at earlier words. |
# | `ff` | The small network after attention. |
# | `ln1`, `ln2` | Keep the numbers at a steady size. |

# %%
# CORE: nothing new here, you wrote this in week 21. The whole model.
class TinyGPT(nn.Module):
    def __init__(self, d, layers, heads=4, context=12):
        super().__init__()
        self.tok, self.pos = nn.Embedding(len(vocab), d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.lm_head = nn.LayerNorm(d), nn.Linear(d, len(vocab), bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.lm_head(self.ln(x))

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `tok`, `pos` | Turn each word and each position into `d` numbers. |
# | `blocks` | A few blocks in a row. |
# | `lm_head` | Gives a score to every word of the vocabulary. |

# %%
# CORE: turn lines into a batch, and train on batches.
def to_batch(lines, T=10):
    rows = [([BOS] + enc(l) + [END])[:T] for l in lines]
    return torch.tensor([r + [PAD] * (T - len(r)) for r in rows])

def train_lm(model, get_lines, steps, lr=3e-3, batch=64, seed=0):
    r, opt = random.Random(seed), torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        ids = to_batch(get_lines(r, batch))
        loss = F.cross_entropy(model(ids[:, :-1]).transpose(1, 2), ids[:, 1:],
                               ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `[BOS] + enc(l) + [END]` | Marks where a line starts and ends. |
# | `[PAD] * ...` | Fills short rows, so that all have the same length. |
# | `ids[:, :-1]`, `ids[:, 1:]` | What the model reads, and what it should guess next. |
# | `ignore_index=PAD` | The filling does not count in the loss. |

# %%
# CORE: let a model continue prompts. Temperature 0 means: take the top word.
@torch.no_grad()
def write(model, prompts, temperature=1.0, seed=0, max_new=9):
    """All prompts must have the same number of tokens."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[BOS] + enc(p) for p in prompts])
    for _ in range(min(max_new, 11 - ids.shape[1])):
        logits = model(ids)[:, -1]
        if temperature == 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = (logits / temperature).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=g)
        ids = torch.cat([ids, nxt], dim=1)
    out = []
    for row in ids[:, 1:].tolist():
        row = row[:row.index(END)] if END in row else row
        out.append(" ".join(vocab[i] for i in row))
    return out

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `model(ids)[:, -1]` | The scores for the next word of each prompt. |
# | `argmax` or `multinomial` | Take the top word, or draw one by its probability. |
# | `torch.cat` | Adds the word to the text, then we go on. |
# | `row[:row.index(END)]` | Cuts each line at its end mark. |

# %%
# CORE: how many facts does a model know? It answers each question once.
def knows(model):
    qs = [f"what is {a} {op} {b} ?" for a, op, b in facts]
    replies = write(model, qs, temperature=0, max_new=2)
    return np.mean([rep.split()[6:] == [str(true_answer(a, op, b))]
                    for rep, (a, op, b) in zip(replies, facts)])

# %% [markdown]
# **Notice:** `knows` uses temperature 0, so each question has one answer.
#
# **Guess first:** 12 percent of the source answers are wrong.
# Will the teacher know fewer than 88 percent of the facts?

# %%
# CORE: train the teacher on the imperfect source.
torch.manual_seed(0)
lm_teacher = train_lm(TinyGPT(d=64, layers=2),
                      lambda r, n: [web_line(r) for _ in range(n)], steps=700)
print(f"teacher ({count(lm_teacher)} parameters) answers "
      f"{knows(lm_teacher):.1%} of all facts correctly")

# %% [markdown]
# **Answer:** no, it knows 91.6 percent.
# Wrong answers vary from line to line. The right one is seen most often.
#
# ### Generate
#
# Now let the teacher write 1,500 lines freely. Each line starts with "what".
# The next function reads a line. It checks the form, not the truth.

# %%
# CORE: read one line. Return (a, op, b, answer), or None if the form is bad.
def parse(line):
    w = line.split()
    ok = (len(w) == 7 and w[:2] == ["what", "is"] and w[3] in ("plus", "minus")
          and w[5] == "?" and all(w[i].isdigit() for i in (2, 4, 6)))
    return (int(w[2]), w[3], int(w[4]), int(w[6])) if ok else None

# %% [markdown]
# **Notice:** a line must have seven parts in the right order, or we get `None`.

# %%
# CORE: the teacher writes freely. Show the first six lines.
free = [l for k in range(3) for l in write(lm_teacher, ["what"] * 500, seed=k)]
for l in free[:6]:
    p = parse(l)
    verdict = ("malformed" if p is None else
               "right" if true_answer(*p[:3]) == p[3] else "wrong")
    print(f"{l:28s} {verdict}")

# %% [markdown]
# **Notice:** all six are right, and all use small numbers.
#
# Now count the whole set. This function prints one row for any set of lines.

# %%
# CORE: size, form, correctness and coverage of a set of lines.
def describe(name, lines):
    good = [g for g in map(parse, lines) if g]
    right = np.mean([true_answer(*g[:3]) == g[3] for g in good])
    kinds = len({g[:3] for g in good if g[:3] in set(facts)})
    print(f"{name:20s} {len(lines):4d} lines  well formed {len(good)/len(lines):.2f}"
          f"  right {right:.2f}  covers {kinds:3d} of {len(facts)} facts")

describe("free writing", free)

# %% [markdown]
# **Notice:** 0.85 of the well formed lines are right, and 16 facts never appear.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_seen(free, "Free writing: 139 of 155 facts")

# %% [markdown]
# The teacher repeats its favorite topics. Rare facts are missing.
# **Seeds** help: we start each line from a question that we choose.

# %%
# CORE: choose the beginning of each line, then let the teacher finish it.
r = random.Random(5)
starts = [f"what is {a} {op}" for a, op, b in (r.choice(facts) for _ in range(1500))]
seeded = write(lm_teacher, starts, seed=9)
describe("seeded writing", seeded)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_seen(seeded, "Seeded writing: 153 of 155 facts")

# %% [markdown]
# **Notice:** 153 facts, up from 139. The share of right lines is a little lower, 0.82.
# Seeded lines ask more of the rare facts, where the teacher is weaker.
#
# ### Filter by rule
#
# The **rule** keeps a line that parses and asks one of the 155 facts.
# The rule never looks at the answer.

# %%
# CORE: the rule filter, and what it removes.
pool = free + seeded
stage1 = [l for l in pool if parse(l) and parse(l)[:3] in set(facts)]
removed = [l for l in pool if l not in set(stage1)]
print(len(removed), "lines removed, for example:")
print("\n".join(removed[:3]))

# %% [markdown]
# **Notice:** a removed line has a broken form, or asks for an answer below 0.
#
# ### Filter by judge
#
# The **judge** asks the teacher the same question seven more times.
# A line stays only if its answer is the most common reply.
#
# This is called **self-consistency**. With real text, a separate stronger judge is common.

# %%
# CORE: ask each question seven times and count the replies.
questions = sorted({l.rsplit(" ", 1)[0] for l in stage1})
votes = collections.defaultdict(collections.Counter)
for k in range(7):
    replies = write(lm_teacher, questions, seed=100 + k, max_new=2)
    for q, reply in zip(questions, replies):
        votes[q][reply[len(q):].strip()] += 1

# %% [markdown]
# **Notice:** `votes` holds, for each question, how often each reply came.

# %%
# CORE: keep a line if its answer is the most common reply.
def agrees(line):
    q, answer = line.rsplit(" ", 1)
    return votes[q].most_common(1)[0][0] == answer

stage2 = [l for l in stage1 if agrees(l)]
for l in [l for l in stage1 if not agrees(l)][:3]:
    print(f"removed: {l:26s} votes: {dict(votes[l.rsplit(' ', 1)[0]])}")

# %% [markdown]
# **Notice:** each removed line gives an answer that is not the most common reply.
#
# Which mistakes does the judge keep? Look for wrong lines that stayed.

# %%
# CORE: wrong lines that passed the judge.
kept_wrong = [l for l in stage2 if true_answer(*parse(l)[:3]) != parse(l)[3]]
print(len(kept_wrong), "wrong lines passed, for example:")
for l, n in collections.Counter(kept_wrong).most_common(3):
    print(f"{l:28s} votes: {dict(votes[l.rsplit(' ', 1)[0]])}")

# %% [markdown]
# **Notice:** here the most common reply is itself wrong.
# A judge that asks the teacher cannot catch what the teacher believes.
#
# ### Remove copies
#
# Keep at most 2 copies of each line. Then favorites do not take over.

# %%
# CORE: keep at most two copies of each line.
copies, stage3 = collections.Counter(), []
for l in stage2:
    if copies[l] < 2:
        copies[l] += 1; stage3.append(l)
print(len(stage2) - len(stage3), "copies removed. The most repeated lines:")
for l, n in collections.Counter(stage2).most_common(3):
    print(f"  {l:28s} {n} times")

# %% [markdown]
# **Notice:** a few easy questions come again and again.
#
# **Guess first:** after the judge, most lines are right.
# Does removing copies make that share go up or down?

# %%
# CORE: the whole funnel.
stages = [("generated", pool), ("after the rule", stage1),
          ("after the judge", stage2), ("after removing copies", stage3)]
for name, lines in stages:
    describe(name, lines)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_funnel(stages)

# %% [markdown]
# **Answer:** down, from 0.98 to 0.88. Removing copies made no line wrong.
# The set lost only lines that were repeats. Check which ones.

# %%
# CORE: the share of right lines among the removed copies and among the rest.
removed_copies = collections.Counter(stage2) - collections.Counter(stage3)
for name, group in [("removed copies", list(removed_copies.elements())),
                    ("lines kept", stage3)]:
    ok = [true_answer(*parse(l)[:3]) == parse(l)[3] for l in group]
    print(f"{name:15s} {len(group):5d} lines, right {np.mean(ok):.3f}")

# %% [markdown]
# **Notice:** the removed copies were almost all right. They were easy, popular questions.
# The mistakes sat among the rare ones, and those now weigh more.
#
# ### Train a student on each version
#
# The student is smaller than the teacher. It sees only the lines that we give it.
#
# **Guess first:** which set teaches the most? The smallest one has 290 lines.

# %%
# CORE: train a small student on a set of lines.
def student_from(lines, seed=0):
    torch.manual_seed(seed)
    return train_lm(TinyGPT(d=32, layers=2),
                    lambda r, n: [r.choice(lines) for _ in range(n)],
                    steps=500, seed=seed)

# %%
# CORE: the three sets.
sets = [("free writing, unfiltered", free), ("free + seeded, unfiltered", pool),
        ("free + seeded, filtered", stage3)]
print({name: len(lines) for name, lines in sets})

# %% [markdown]
# **Notice:** the filtered set is about a tenth of the size of the others.

# %%
# CORE: train one student on each set.
print(f"teacher ({count(lm_teacher)} parameters) knows {knows(lm_teacher):.2f}")
results = []
for name, lines in sets:
    m = student_from(lines)
    results.append((name, len(lines), knows(m)))
    print(f"student ({count(m)}) on {name:27s} {len(lines):5d} lines"
          f"  knows {results[-1][2]:.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_students(results, knows(lm_teacher))

# %% [markdown]
# **Answer:** the filtered set, about a tenth of the size. Coverage and correctness beat volume.
#
# No student passes the teacher here. It learns from the teacher's own beliefs.
#
# **A word about permission.** Model licenses and terms of service often limit the use of outputs.
# Some forbid training other models with them. Read the terms before you build on them.
#
# **Keep this:** the pipeline around the teacher decides the quality of the data.
#
# ## 7. A copy of a copy
#
# **Why now:** the student could now be the next teacher. And its student the next.
#
# Take a word that is 1 in 5,000 words. You sample 5,000 words from the model.
#
# The chance that the word never shows up is $(1 - 1/5000)^{5000} \approx 0.37$.
# Then the next model has never seen it, and can never write it.
#
# **Guess first:** a word is 1 in 500 words. You sample 1,500 words.
# Is the chance of losing it near 50, 25 or 5 percent?

# %%
# CORE: the chance that a word never appears in a sample.
for share, n in [(1 / 5000, 5000), (1 / 500, 1500)]:
    print(f"word share {share:.4f}, {n:5d} words sampled: "
          f"missing with chance {(1 - share) ** n:.3f}")

# %% [markdown]
# **Answer:** about 5 percent. A small chance, but there are many rare words.
#
# Now test it on a model. We use the **word-pair model** of week 12.
# It counts which word follows which. So many generations run in a moment.
#
# The "real" source has 400 words. Each word can be followed by 40 others.

# %%
# CORE: build the source of real text.
V = 400
src = np.random.default_rng(7)
rank_p = 1 / np.arange(1, V + 1) ** 1.0            # common first, rare last
real_next = np.stack([src.permutation(V)[:40] for _ in range(V)])
real_p = rank_p[real_next]; real_p /= real_p.sum(1, keepdims=True)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_source(rank_p / rank_p.sum())

# %% [markdown]
# **Notice:** common words are also the likelier followers in the source.
#
# Writing text means: pick a follower of the last word, again and again.

# %%
# CORE: write n words, each one after the last.
def sample_text(next_ids, next_p, n, rng):
    out, w = [], 0
    for _ in range(n):
        k = np.searchsorted(np.cumsum(next_p[w]), rng.random())
        w = next_ids[w][min(k, len(next_ids[w]) - 1)]
        out.append(int(w))
    return out

# %% [markdown]
# **Notice:** `searchsorted` turns a random number into a choice with the given probabilities.
#
# A new model is made by counting the followers in a text.

# %%
# CORE: count which word follows which. A word never seen before gets no chance.
def fit(text):
    follow = collections.defaultdict(collections.Counter)
    for a, b in zip([0] + text[:-1], text):
        follow[a][b] += 1
    start = collections.Counter(text)
    ids, ps = [], []
    for w in range(V):
        c = follow[w] if follow[w] else start      # no follower seen: any word
        k = list(c); n = np.array([c[i] for i in k], dtype=float)
        ids.append(k); ps.append(n / n.sum())
    return ids, ps

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `follow[a][b] += 1` | Counts that word `b` came after word `a`. |
# | `start` | Counts every word, for words with no seen follower. |
# | `ids.append(k)` | The followers of word `w`. |
# | `n / n.sum()` | Their counts, turned into probabilities. |
#
# A tiny check first. In the text 1, 2, 1, 3 the word 1 is followed by 2 and by 3.

# %%
# CORE: the model of a four-word text.
ids, ps = fit([1, 2, 1, 3])
print("after word 1:", ids[1], "with chances", ps[1].tolist())

# %% [markdown]
# **Notice:** the model gives a chance only to followers that it has seen.
#
# ### One generation by hand
#
# Sample 4,000 words of real text. Fit a model. Let it write 4,000 words.

# %%
# CORE: one generation.
rng = np.random.default_rng(0)
old_text = sample_text(real_next, real_p, 4000, rng)
ids, ps = fit(old_text)
new_text = sample_text(ids, ps, 4000, rng)
print("words used in the real text     :", len(set(old_text)))
print("words used after one generation :", len(set(new_text)))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_generation(old_text, new_text, V)

# %% [markdown]
# **Notice:** rare words fell out. No word can enter that the old text did not have.
#
# Each generation is a sample of the one before. This is **model collapse** when it goes on.
#
# The next function gives a number for how predictable a text is, in **bits**.
# Fewer bits means more predictable.

# %%
# CORE: the average surprise of the next word, in bits.
def entropy_of(text):
    follow = collections.defaultdict(collections.Counter)
    for a, b in zip(text[:-1], text[1:]):
        follow[a][b] += 1
    tot = sum(sum(c.values()) for c in follow.values())
    h = 0.0
    for c in follow.values():
        n = np.array(list(c.values()), dtype=float)
        h += n.sum() / tot * -(n / n.sum() * np.log2(n / n.sum())).sum()
    return h

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `follow[a][b] += 1` | Counts the followers of each word. |
# | `n / n.sum()` | The probabilities of the followers. |
# | `-(p * log2 p).sum()` | The entropy of these followers, in bits. |
# | `n.sum() / tot` | A word that is used more counts for more. |

# %%
# CORE: 12 generations. keep_real is the share of fresh real text in each one.
def generations(n_words, keep_real=0.0, G=12, seed=0):
    rng = np.random.default_rng(seed)
    text = sample_text(real_next, real_p, n_words, rng)
    history = [(len(set(text)), entropy_of(text))]
    for g in range(G):
        ids, ps = fit(text)
        n_real = int(keep_real * n_words)
        text = sample_text(ids, ps, n_words - n_real, rng)
        if n_real:
            text += sample_text(real_next, real_p, n_real, rng)
        history.append((len(set(text)), entropy_of(text)))
    return np.array(history)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `history` | Words used and entropy, for each generation. |
# | `fit(text)` | A new model from the last text only. |
# | `n_words - n_real` | The part that the model writes. |
# | `text += ...` | The part of fresh real text, added back. |
#
# **Guess first:** after 12 generations of 4,000 words, how many of the 360 words remain?

# %%
# CORE: three runs.
collapse = {"4000 words per generation": generations(4000),
            "16000 words per generation": generations(16000),
            "4000 words, a quarter real": generations(4000, keep_real=0.25)}
for name, h in collapse.items():
    print(f"{name:28s} words {int(h[0, 0])} -> {int(h[-1, 0])}"
          f"   entropy {h[0, 1]:.2f} -> {h[-1, 1]:.2f} bits")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_collapse(collapse, V)

# %% [markdown]
# **Answer:** 162. A larger sample only slows the loss. A quarter of real text keeps 327.
#
# The real source keeps putting rare words back. Nothing inside the loop can do that.
#
# Would a quality check see the loss? Count the word pairs that the real source allows.

# %%
# CORE: the closed loop again, with a simple quality score.
rng = np.random.default_rng(0)
text = sample_text(real_next, real_p, 4000, rng)
for g in range(13):
    if g in (0, 4, 8, 12):
        ok = np.mean([b in real_next[a] for a, b in zip(text[:-1], text[1:])])
        print(f"generation {g:2d}: allowed pairs {ok:.3f}   words {len(set(text))}")
    text = sample_text(*fit(text), 4000, rng)

# %% [markdown]
# **Notice:** the score stays at 1.000, while more than half of the words vanish.
# So measure variety too, and not only quality.
#
# **Your turn:** how many words remain with 10 percent of real text? Guess, then run.

# %%
# CORE: a smaller share of real text.
h = generations(4000, keep_real=0.1)
print(f"words {int(h[0, 0])} -> {int(h[-1, 0])}")

# %% [markdown]
# **Answer:** 282. Even a small share of real text helps a lot.
#
# **The guards**
#
# - **Keep real data in the mix,** in every round.
# - **Bring in facts from outside the loop:** a check that runs the code, a person, a stronger teacher.
# - **Measure variety:** different words and topics, share of copies, entropy.
# - **Track where data came from,** so model text is not taken for human text.
#
# This simulation is a worst case. One round from a stronger teacher is no loop.
#
# **Keep this:** a closed loop loses the rare first. Real data brings it back.
#
# ## On your own machine
#
# With the teacher's scores, distilling a language model uses the same loss at every position.
#
# ```python
# import torch, torch.nn.functional as F
# from transformers import AutoModelForCausalLM, AutoTokenizer
#
# teacher = AutoModelForCausalLM.from_pretrained("name-of-a-large-model").eval()
# student = AutoModelForCausalLM.from_pretrained(
#     "name-of-a-small-model-with-the-same-tokenizer")
# tok = AutoTokenizer.from_pretrained("name-of-a-large-model")
#
# batch, T = tok(["some training text"], return_tensors="pt"), 2.0
# with torch.no_grad():
#     t = teacher(**batch).logits
# s = student(**batch).logits
# loss = T * T * F.kl_div(F.log_softmax(s / T, -1).flatten(0, 1),
#                         F.softmax(t / T, -1).flatten(0, 1),
#                         reduction="batchmean")
# loss.backward()
# ```
#
# Before you train on another model's output, read its license and terms of use.
#
# ## Recap
#
# | Idea | What to remember |
# |---|---|
# | Soft targets | The teacher's row describes every option, not one word. |
# | Temperature | It shows the small probabilities and keeps the order. |
# | The loss | $(1-\lambda)$ hard part $+\ \lambda T^2$ soft part. |
# | Synthetic data | Seed, generate, filter, remove copies, train. |
# | Model collapse | A closed loop loses rare things first. Real data prevents it. |
#
# - Soft targets help most when labels are few or partly luck.
# - Judge a filter by what it removes, and by what it keeps.
# - A judge that asks the teacher cannot find what the teacher believes.
#
# Next: the practice notebook.
