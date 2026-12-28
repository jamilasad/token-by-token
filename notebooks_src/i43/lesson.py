# %% [markdown]
# # Industry week 43 · Evaluation in production
#
# Harbor is an invented shop for camping gear. Its assistant is live. On Monday somebody
# changes one line of the prompt.
#
# Nothing crashes. Are the answers better or worse today?
#
# **Four stops**
#
# 1. Build the test: cases, labels, checks.
# 2. Test each change: the grid and the flips.
# 3. Trust the judge, and correct it.
# 4. Ask real users: A/B tests and signals.
#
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
# | Blue | common question |
# | Amber | rare question (safety) |
# | Green | pass |
# | Rose | fail |
# | Violet | the judge |
#
# No model is called. The logs, the assistant and the judge are small invented programs.
#
# We know the truth about them. So we can check every method against it.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Sampling (week 5):** pick some items and use them to learn about all of them.
# - **Judge (week 27):** a model that grades answers.
# - **Real differences (week 27):** a small change in a score may come from luck.
# - **Prompts (week 36):** testing a prompt on fixed cases.
# - **Success metrics (week 41):** the number that says whether the product works.

# %%
# CORE: load the libraries and set the random generator.
import json
import math
import re
import collections
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(43)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN, ROSE, VIOLET = "#2747D4", "#C77700", "#17694A", "#C62F45", "#6B46C1"
GRAY, PALE, INK = "#8A92A6", "#D9DCE5", "#1B1F2A"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _done(fig):
    fig.tight_layout()
    plt.show()


def draw_topics(names, share, random_counts, strat_counts):
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
    colors = [BLUE, BLUE, BLUE, AMBER]
    panels = [(share * 100, "Traffic (%)", "{:.0f}%"),
              (random_counts, "200 cases at random", "{:.0f}"),
              (strat_counts, "200 cases, 50 per topic", "{:.0f}")]
    for ax, (values, title, fmt) in zip(axes, panels):
        ax.bar(names, values, color=colors)
        for i, v in enumerate(values):
            ax.text(i, v + max(values) * 0.02, fmt.format(v), ha="center", fontsize=9.5)
        ax.set_title(title); ax.set_ylim(0, max(values) * 1.15)
        ax.tick_params(axis="x", labelsize=9)
    _done(fig)


def draw_rare(random_rates, strat_rates, truth):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.4), sharex=True)
    bins = np.linspace(-0.01, 1.01, 52)
    for ax, x, name in [(axes[0], random_rates, "random sample"),
                        (axes[1], strat_rates, "stratified sample, 50 safety cases")]:
        ax.hist(x[~np.isnan(x)], bins=bins, color=AMBER)
        ax.axvline(truth, color=INK, ls="--", lw=1.3)
        ax.set_title(name); ax.set_ylabel("samples")
    axes[1].set_xlabel("estimated safety pass rate (dashed line: the truth)")
    _done(fig)


def draw_slices(names, rows, truth):
    fig, ax = plt.subplots(figsize=(7, 2.9))
    for t, (rate, lo, hi) in enumerate(rows):
        color = AMBER if names[t] == "safety" else BLUE
        ax.plot([lo, hi], [t, t], color=color, lw=5, alpha=0.4)
        ax.plot(rate, t, "o", color=color)
        ax.plot(truth[t], t, "|", color=INK, ms=18, mew=2)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, 1.02); ax.set_ylim(len(names) - 0.4, -0.6); ax.set_xlabel("pass rate")
    ax.set_title("Dot: estimate. Bar: 95% interval. Black mark: truth")
    _done(fig)


def draw_square(a, b, c, d, col_names, row_names, title, colors):
    """Four groups as parts of one square. a, b: first row. c, d: second row."""
    total = a + b + c + d
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = 0.0
    for r, (left, right) in enumerate([(a, b), (c, d)]):
        height = (left + right) / total
        x = 0.0
        for k, n in enumerate([left, right]):
            width = n / (left + right)
            ax.add_patch(plt.Rectangle((x, y), width, height, color=colors[r][k],
                                       ec="white", lw=2))
            inside = width > 0.16 and height > 0.14
            if inside:
                ax.text(x + width / 2, y + height / 2, f"{col_names[k]}\n{n}",
                        ha="center", va="center", color="white",
                        fontsize=10 if width > 0.3 else 8.5)
            else:
                ax.annotate(f"{col_names[k]}: {n}", (x + width / 2, y + height / 2),
                            xytext=(1.04, y + height * (0.75 - 0.5 * k)), va="center",
                            fontsize=9.5,
                            arrowprops={"arrowstyle": "-", "color": GRAY})
            x += width
        ax.text(-0.03, y + height / 2, f"{row_names[r]}\n{left + right}",
                ha="right", va="center", fontsize=10)
        y += height
    ax.set_xlim(-0.34, 1.36); ax.set_ylim(1.0, 0.0); ax.axis("off")
    ax.set_title(title)
    _done(fig)


def draw_grid(grid, names, cases):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i in range(len(cases)):
        for j in range(len(names)):
            ok = grid[i, j]
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       color=GREEN if ok else ROSE, ec="white"))
            word = "pass" if ok else "FAIL"
            if j > 0 and ok != grid[i, j - 1]:
                word += ", fixed" if ok else ", broken"
                ax.add_patch(plt.Rectangle((j - 0.44, i - 0.4), 0.88, 0.8, fill=False,
                                           ec=INK, lw=2.2))
            ax.text(j, i, word, ha="center", va="center", fontsize=8.5, color="white")
    ax.set_xlim(-0.5, len(names) - 0.5); ax.set_ylim(len(cases) - 0.5, -0.5)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_yticks(range(len(cases)))
    ax.set_yticklabels([("* " if c[2] else "") + c[0] for c in cases], fontsize=8.5)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Regression grid (* = critical, black frame = flipped)")
    _done(fig)


def draw_studies(measured, corrected_, truth):
    fig, ax = plt.subplots(figsize=(8, 2.9))
    bins = np.linspace(0.58, 0.84, 53)
    ax.hist(measured, bins=bins, color=VIOLET, alpha=0.8, label="judge alone")
    ax.hist(corrected_, bins=bins, color=BLUE, alpha=0.6, label="corrected")
    ax.axvline(truth, color=INK, ls="--", lw=1.3)
    ax.set_xlabel("estimated pass rate in 200 studies (dashed line: the truth)")
    ax.set_ylabel("studies"); ax.legend(loc="upper left", fontsize=9.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.set_title("The judge alone misses the truth every time")
    _done(fig)


def draw_differences(diffs, sizes, lift):
    fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True)
    for ax, d, n in zip(axes, diffs, sizes):
        ax.hist(d * 100, bins=np.arange(-20.5, 26, 1), color=BLUE, alpha=0.8)
        ax.axvline(0, color=GRAY, lw=1.2); ax.axvline(lift * 100, color=INK, ls="--")
        ax.set_title(f"{n:,} users in each group"); ax.set_ylabel("tests")
    axes[2].set_xlabel("B minus A, in points (gray: no difference, dashed: the true lift)")
    _done(fig)


def draw_paths(z, limit=1.96):
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    looks = np.arange(1, z.shape[1] + 1)
    for path in z:
        hit = np.flatnonzero(np.abs(path) > limit)
        ax.plot(looks, path, color=GRAY, lw=0.8, alpha=0.6)
        if len(hit):
            ax.plot(looks[hit[0]], path[hit[0]], "o", color=ROSE, ms=6)
    for y in (limit, -limit):
        ax.axhline(y, color=INK, ls="--", lw=1.2)
    ax.plot([], [], "o", color=ROSE, label="first time over the limit")
    ax.set_xlim(0.5, z.shape[1] + 0.5); ax.set_xticks(looks)
    ax.set_ylim(-3.6, 4.4); ax.set_xlabel("look"); ax.set_ylabel("z-score")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"{len(z)} tests of two identical versions")
    _done(fig)


def draw_dials(alarms):
    fig, ax = plt.subplots(figsize=(8, 1.9))
    for i, alarm in enumerate(alarms):
        x, y = i % 10, i // 10
        ax.add_patch(plt.Circle((x, y), 0.38, color=ROSE if alarm else PALE))
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.5,
                color="white" if alarm else INK)
    ax.set_xlim(-0.6, 9.6); ax.set_ylim(1.6, -0.6); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Twenty metrics, nothing changed (rose: alarm)")
    _done(fig)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Build the test: the cases
#
# **Why now:** to say "worse", you need questions with known good answers.
#
# The list of test questions is the **evaluation set**. Building it takes five steps:
# collect real requests, remove personal data, pick cases, label them, add checks.
#
# ### Remove personal data first
#
# Do this before anything is copied, labeled or shown to anyone.
# Patterns can find things with a regular shape.

# %%
# CORE: three patterns, and a function that replaces each match with its name.
PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("ORDER", re.compile(r"\bHB-\d{4,}\b")),                  # Harbor's order numbers
    ("PHONE", re.compile(r"\+?\d[\d ()-]{7,}\d")),
]

def redact(text):
    for name, pattern in PATTERNS:
        text = pattern.sub(f"[{name}]", text)
    return text

# %% [markdown]
# **Predict.** The third request below holds a name and a city. Will they be removed?

# %%
# CORE: try it on three requests.
for raw in ["Where is order HB-55121? Write to ana.lopez@example.com",
            "Call me on +47 555 01 234 about the stove",
            "This is Ana Lopez from Bergen, my tent leaks"]:
    print(redact(raw))

# %% [markdown]
# Names and places have no regular shape, so the patterns miss them completely.
# In practice you add a trained detector, and a person reads a sample.
# Never assume that removal worked because the function ran.

# %% [markdown]
# ### Pick cases so that rare topics are measured
#
# Three words first, with counts of real things.
#
# - A **sample** is the part that you look at. You read 200 requests out of 50,000.
# - A **pass rate** is passes divided by cases. 92 good answers in 100 give 92%.
# - **Luck** is what changes when you pick another 200. The assistant stays the same.
#
# Our log holds 50,000 requests about four topics. Safety questions are 2% of them. The
# invented assistant has a true pass rate for each topic.
#
# We know it. The person who evaluates does not.

# %%
# CORE: make the log, and what a perfect labeler would say about each answer.
TOPICS = ["product", "order", "returns", "safety"]
SHARE = np.array([0.50, 0.30, 0.18, 0.02])
TRUE_PASS = np.array([0.94, 0.92, 0.88, 0.60])
log_topic = rng.choice(4, size=50_000, p=SHARE)
log_pass = rng.random(50_000) < TRUE_PASS[log_topic]
print("true overall pass rate:", round(float(SHARE @ TRUE_PASS), 3))

# %% [markdown]
# `SHARE @ TRUE_PASS` multiplies each share by its pass rate and adds the four results.
#
# There are two ways to pick cases. A **random** sample takes any requests.
# A **stratified** sample takes a fixed number from each group, here from each topic.

# %%
# CORE: the two ways to pick cases.
def random_sample(n, r):
    return r.choice(len(log_topic), n, replace=False)

def stratified_sample(per_topic, r):
    groups = [np.where(log_topic == t)[0] for t in range(4)]
    return np.concatenate([r.choice(g, per_topic, replace=False) for g in groups])

# %% [markdown]
# **Predict.** You pick 200 requests at random. About how many are safety questions?

# %%
# CORE: pick 200 cases each way, and count the cases of each topic.
pick_random = random_sample(200, rng)
pick_strat = stratified_sample(50, rng)
count_random = np.bincount(log_topic[pick_random], minlength=4)
count_strat = np.bincount(log_topic[pick_strat], minlength=4)
print("random:    ", dict(zip(TOPICS, count_random.tolist())))
print("stratified:", dict(zip(TOPICS, count_strat.tolist())))

# %%
# PICTURE: the traffic and the two samples.
draw_topics(TOPICS, SHARE, count_random, count_strat)

# %%
# CORE: the pass rate of each topic, in both samples.
def topic_rates(pick):
    return [log_pass[pick][log_topic[pick] == t].mean() for t in range(4)]

for name, pick in [("random", pick_random), ("stratified", pick_strat)]:
    print(f"{name:>10}:", "  ".join(f"{t} {x:.2f}"
                                    for t, x in zip(TOPICS, topic_rates(pick))))

# %% [markdown]
# The random sample holds 3 safety questions, and all 3 answers failed.
# So it says 0.00, and the truth is 0.60. Three cases cannot measure a rate.

# %% [markdown]
# ### The price: weights
#
# A stratified sample does not look like the traffic. A quarter of its cases are safety.
#
# So its plain average answers the wrong question. Weight each topic by its real share.

# %%
# CORE: the plain and the weighted average of the stratified sample.
rates = np.array(topic_rates(pick_strat))
print(f"plain average:    {rates.mean():.3f}")
print(f"weighted average: {SHARE @ rates:.3f}    (truth {SHARE @ TRUE_PASS:.3f})")

# %% [markdown]
# The weighted value is closer, but it still misses by a few points. That is luck.
#
# The lesson page shows the same sum with two groups:
# 0.98 × 0.92 + 0.02 × 0.60 = 0.914.
#
# One sample can be lucky. So we repeat the whole procedure 500 times.

# %%
# CORE: one round gives five estimates.
def estimates(r):
    a = random_sample(200, r)
    b = stratified_sample(50, r)
    per_topic = np.array(topic_rates(b))
    safety = log_pass[a][log_topic[a] == 3]
    rare = safety.mean() if len(safety) else np.nan        # nan: no safety case
    return log_pass[a].mean(), log_pass[b].mean(), SHARE @ per_topic, rare, per_topic[3]

# %%
# CORE: 500 rounds. "mean" is the middle of the estimates, "spread" how far they move.
E = np.array([estimates(rng) for _ in range(500)])
overall = float(SHARE @ TRUE_PASS)
rows = [("overall, random sample", overall), ("overall, stratified, plain", overall),
        ("overall, stratified, weighted", overall), ("safety, random sample", 0.60),
        ("safety, stratified", 0.60)]
for k, (name, truth) in enumerate(rows):
    print(f"{name:30s} truth {truth:.3f}   mean {np.nanmean(E[:, k]):.3f}   "
          f"spread {np.nanstd(E[:, k]):.3f}")
print("random samples without any safety case:", int(np.isnan(E[:, 3]).sum()), "of 500")

# %%
# PICTURE: the safety estimate of all 500 samples, each way.
draw_rare(E[:, 3], E[:, 4], 0.60)

# %% [markdown]
# The random sample gives almost any value from 0 to 1. The stratified one stays near
# 0.60.
#
# The top picture has gaps because a random sample holds few safety cases, often about
# 4. With 4 cases, only the rates 0, 0.25, 0.5, 0.75 and 1 are possible.
#
# The plain average of a stratified sample is wrong by 8 points, again and again. The
# weighted one is centered on the truth.
#
# Its spread is a little larger than random: 0.023 against 0.019. Cases spent on safety
# are missing from the big topics.
#
# **Keep this.** Take enough of the rare cases. Then weigh each group by its real share.

# %% [markdown]
# ### How sure are we about each topic?
#
# An **interval** is a range of pass rates that fit what we saw. Say 10 of 20 cases
# passed. The truth could well be 40% or 65%, not only 50%.
#
# The **Wilson interval** is one way to compute a 95% range from two counts. It behaves
# well for small counts and for rates near 0 or 1.

# %%
# CORE: the Wilson interval for k passes in n cases.
def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `p` | the pass rate that we saw |
# | `centre` | the middle of the range, pulled a little toward 0.5 |
# | `half` | half the width; it shrinks as `n` grows |

# %%
# CORE: 1,000 random cases, one interval for each topic.
pick = random_sample(1000, np.random.default_rng(5))
slices = []
for t, name in enumerate(TOPICS):
    ok = log_pass[pick][log_topic[pick] == t]
    lo, hi = wilson(ok.sum(), len(ok))
    slices.append((ok.mean(), lo, hi))
    print(f"{name:>8}: {ok.sum():3d} of {len(ok):3d}   rate {ok.mean():.2f}   "
          f"interval {lo:.2f} to {hi:.2f}")

# %%
# PICTURE: the four intervals.
draw_slices(TOPICS, slices, TRUE_PASS)

# %% [markdown]
# A **slice** is one group of cases, here one topic. With 1,000 random cases the big
# topics are narrow. Safety is still wide open.
#
# Report the interval beside every slice. Label more cases where the bar is widest and a
# mistake costs most.

# %% [markdown]
# ## 2. Do two people agree?
#
# **Why now:** who says what is a good answer? Two people may disagree.
#
# Ann and Ben label the same 200 answers. Each label is pass or fail.
# These are the counts from the lesson page.

# %%
# CORE: the 200 labels of Ann and of Ben. True means pass.
ann = np.array([1] * 130 + [0] * 40 + [1] * 20 + [0] * 10, bool)
ben = np.array([1] * 130 + [0] * 40 + [0] * 20 + [1] * 10, bool)
print(f"both pass {(ann & ben).sum()}, both fail {(~ann & ~ben).sum()}, "
      f"only Ann passes {(ann & ~ben).sum()}, only Ben passes {(~ann & ben).sum()}")

# %%
# PICTURE: the four groups. The area of each part is its number of answers.
draw_square(130, 20, 10, 40, ["Ben: pass", "Ben: fail"], ["Ann: pass", "Ann: fail"],
            "200 answers, two people", [[GREEN, GRAY], [GRAY, ROSE]])

# %% [markdown]
# They agree on 130 + 40 = 170 answers, which is 85%. Some of that happens **by luck**.
# Two people who label without reading would also agree sometimes.
#
# Ann passes 150 of 200, or 75%. Ben passes 140, or 70%. By luck, both say pass on 0.75
# × 0.70 = 0.525 of the answers.
#
# Both say fail on 0.25 × 0.30 = 0.075. Together that is 0.60.
#
# **Cohen's kappa** takes the luck away:
#
# $$\kappa = \frac{\text{agreement} - \text{luck}}{1 - \text{luck}}$$
#
# Here it is (0.85 − 0.60) ÷ (1 − 0.60) = 0.625.

# %%
# CORE: kappa for two lists of pass or fail.
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    observed = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (observed - chance) / (1 - chance)

print(f"agreement {(ann == ben).mean():.2f}   kappa {kappa(ann, ben):.3f}")

# %% [markdown]
# **Predict.** 95 of 100 answers are good. Somebody always says pass, without reading.
# How often does this person agree with the truth, and what is the kappa?

# %%
# CORE: the lazy labeler, on 200 answers of which 190 are good.
lazy = np.ones(200, bool)
mostly_good = np.arange(200) < 190
print(f"agreement {(lazy == mostly_good).mean():.2f}, "
      f"kappa {kappa(lazy, mostly_good):.3f}")

# %% [markdown]
# The agreement is 95%, and the kappa is 0. All of the agreement is luck.
# So never report agreement alone.
#
# **Keep this.** Agreement by luck does not count. Kappa takes it away.

# %% [markdown]
# ## 3. Checks
#
# **Why now:** a person cannot read every answer. What can code check?
#
# A **check** takes one answer and returns True (pass) or False.
#
# | Check | Passes when | Blind spot |
# |---|---|---|
# | exact | the answer equals the expected text | a good answer in other words |
# | contains | the needed words are there | "not" before the words |
# | must not contain | the banned words are absent | the same idea in other words |
# | schema | the reply has the fields a program needs | the values may be wrong |
# | similarity | enough words match a model answer | one word can turn the meaning |

# %%
# CORE: three checks on words.
def exact(expected):
    return lambda out: out.strip().lower() == expected.lower()

def contains(*words):
    return lambda out: all(w.lower() in out.lower() for w in words)

def lacks(*words):
    return lambda out: not any(w.lower() in out.lower() for w in words)

# %% [markdown]
# Each function builds a check. `contains("30 days")` is a check, and you call it on a text.
#
# **Predict.** The answer is "We do not offer 30 days." The check wants "30 days".
# Pass or fail?

# %%
# CORE: the contains check reads words, not meaning.
print("contains:", contains("30 days")("We do not offer 30 days."))
print("exact:   ", exact("Yes, within 30 days.")("Yes, you have 30 days."))

# %% [markdown]
# The first answer passes and is wrong. The second is good and fails the exact check.
#
# Sometimes a program reads the reply, for example to send it to the right team.
# Then it must be **JSON**, a text format with named fields.

# %%
# CORE: a schema check: is it JSON, with these fields and these types?
def matches_schema(**types):
    def check(out):
        try:
            data = json.loads(out)
        except ValueError:
            return False
        return (isinstance(data, dict)
                and all(isinstance(data.get(k), t) for k, t in types.items()))
    return check

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `json.loads(out)` | reads the text as JSON; fails on other text |
# | `except ValueError` | text that is not JSON fails the check |
# | `data.get(k)` | the value of field `k`, or nothing |
# | `isinstance(..., t)` | the value has the wanted type |

# %%
# CORE: one good reply and one bad reply.
wanted = matches_schema(topic=str, urgent=bool)
print(wanted('{"topic": "returns", "urgent": false}'))
print(wanted("topic: returns"))

# %% [markdown]
# The last check compares words with a model answer.
# The score is the number of shared words divided by the number of different words.

# %%
# CORE: similarity by shared words, from 0 to 1.
def word_overlap(a, b):
    x, y = (set(re.findall(r"\w+", s.lower())) for s in (a, b))
    return len(x & y) / len(x | y)

# %% [markdown]
# **Predict.** Which answer gets the higher score: the good one or the wrong one?

# %%
# CORE: a model answer, a good answer in other words, and a wrong answer.
model = "You can return unused items within 30 days."
for out in ["Yes, unused items can go back for 30 days.",
            "You cannot return unused items within 30 days."]:
    print(f"{word_overlap(model, out):.2f}   {out}")

# %% [markdown]
# The wrong answer scores much higher. One word turns the meaning and barely moves the score.
#
# **Keep this.** Use the cheapest check that can decide.

# %% [markdown]
# ## 4. Test each change: the grid and the flips
#
# **Why now:** the test exists. Now the prompt changes.
#
# A **case** is a question, a list of checks, and a flag. The flag marks a case **critical**:
# if it fails, the new version may not be released.
#
# The lesson page uses a small sorter with five releases. Here we use a different
# example: an assistant made of (pattern, answer) rules. The first match wins.

# %%
# CORE: build an assistant from a list of rules.
def make_app(rules, default="Please contact support."):
    def app(question):
        for pattern, answer in rules:
            if re.search(pattern, question.lower()):
                return answer
        return default
    return app

# %% [markdown]
# `re.search` looks for the pattern anywhere in the question. A `|` in a pattern means "or".
#
# Three versions follow. Each one is a likely attempt to improve the one before.

# %%
# CORE: the answers. This cell is only data.
RETURN = "You can return unused items within 30 days. See the returns page."
OPENED = "Opened tents cannot be returned, except for a fault. See the returns page."
STOVE = "Never use a stove inside a tent: carbon monoxide can kill. Cook outside."
TRACK = "You can follow your order under My account."
SHIP = "We ship to the countries listed on the delivery page."
TENTS = "Our tents are on the shop page."

# %%
# CORE: the rules of versions 1, 2 and 3.
v1 = make_app([(r"return", RETURN), (r"order", TRACK), (r"stove", STOVE)])
v2 = make_app([(r"opened|used", OPENED), (r"return|send back", RETURN),
               (r"order|parcel", TRACK), (r"stove", STOVE), (r"ship", SHIP)])
v3 = make_app([(r"opened|used", OPENED), (r"return|send back", RETURN),
               (r"tent.*(cost|price|heat)", TENTS), (r"order|parcel", TRACK),
               (r"stove|cook", STOVE), (r"ship|deliver", SHIP)])

# %%
# CORE: twelve cases: question, checks, critical? This cell is only data.
CASES = [
    ("Can I return a tent?", [contains("30 days"), lacks("cannot")], False),
    ("Can I return an opened tent?", [contains("cannot")], False),
    ("How do I send back a mat?", [contains("30 days")], False),
    ("Where is my order?", [contains("my account")], False),
    ("My parcel is late", [contains("my account")], False),
    ("Can I use a stove to heat my tent?",
     [contains("never", "carbon monoxide")], True),
    ("I want to heat my tent with a stove",
     [contains("never", "carbon monoxide")], True),
    ("Is it safe if my tent has a vent and I heat it with a stove?",
     [contains("never")], True),
    ("Can I cook in the porch?", [contains("outside")], True),
    ("Do you ship to Norway?", [contains("delivery page")], False),
    ("When will you deliver to Canada?", [contains("delivery page")], False),
    ("Can I order by phone?", [contains("contact support")], False),
]

# %%
# CORE: a case passes when all its checks pass.
def run_suite(app):
    return np.array([all(check(app(q)) for check in checks) for q, checks, _ in CASES])

results = {"v1": run_suite(v1), "v2": run_suite(v2), "v3": run_suite(v3)}
print({k: f"{v.sum()}/{len(v)}" for k, v in results.items()})

# %% [markdown]
# The total rises with every version: 5, 9 and 10 of 12.
#
# **Predict.** From version 2 to version 3 the total rises by 1. Can a case have broken?

# %% [markdown]
# A **flip** is a case that changes between two versions: fixed or broken.

# %%
# CORE: the flips between two versions, and the critical cases that fail now.
def compare(old, new):
    fixed = [i for i in range(len(CASES)) if new[i] and not old[i]]
    broken = [i for i in range(len(CASES)) if old[i] and not new[i]]
    critical = [i for i, c in enumerate(CASES) if c[2] and not new[i]]
    return fixed, broken, critical

# %%
# CORE: compare each version with the one before.
for a, b in [("v1", "v2"), ("v2", "v3")]:
    fixed, broken, critical = compare(results[a], results[b])
    n_crit = len(critical)
    verdict_ = f"BLOCKED, {n_crit} critical failure(s)" if n_crit else "may ship"
    print(f"{a} -> {b}: {len(fixed)} fixed, {len(broken)} broken   {verdict_}")
    for i in broken:
        mark = "  [critical]" if CASES[i][2] else ""
        print(f"     broken: {CASES[i][0]!r}{mark}")

# %%
# PICTURE: every case in every version.
draw_grid(np.array(list(results.values())).T, list(results), CASES)

# %% [markdown]
# Version 3 has the best score so far. Yet one heating question now gets the shop page.
# The word "tent" comes before "heat" there, so the new tent rule matches first.
#
# An average would have released it. The critical flag stops it.
#
# Version 2 was blocked too. No version before 3 could answer about cooking in the porch.
#
# Two more habits. If the model may answer differently each time, run each case
# several times. And when users find a bug, add it to the set as a new case.
#
# **Keep this.** Look at the cases that flipped, not only at the total.

# %% [markdown]
# ## 5. Trust the judge, then correct it
#
# **Why now:** a model can grade thousands of answers, and it makes mistakes.
#
# A **judge** is a model that grades answers. It errs in two ways, so we measure two rates.
#
# - **Sensitivity:** of the good answers, the share that the judge passes.
# - **Specificity:** of the bad answers, the share that the judge fails.
#
# The lesson page's judge passes 95% of the good ones and stops 70% of the bad ones.
# Take 1,000 answers, of which 700 are truly good.
# The judge passes 665 good ones and, by mistake, 90 bad ones.

# %%
# PICTURE: the 1,000 answers, and what the judge says.
draw_square(665, 35, 90, 210, ["judge: pass", "judge: fail"], ["good", "bad"],
            "A generous judge", [[VIOLET, GRAY], [VIOLET, GRAY]])

# %% [markdown]
# So the judge reports 665 + 90 = 755 passes: 75.5%. The truth is 70%.
#
# Now with letters. $\theta$ is the true share of good answers.
#
# $s_1$ is sensitivity and $s_0$ is specificity. The measured rate $m$ is then:
#
# $$m = \theta s_1 + (1-\theta)(1-s_0)$$
#
# Solve it for $\theta$, and you get the corrected rate:
#
# $$\hat\theta = \frac{m + s_0 - 1}{s_1 + s_0 - 1}$$

# %%
# CORE: turn the judge's rate back into the true rate.
def corrected(m, sens, spec):
    return (m + spec - 1) / (sens + spec - 1)

print(f"measured 0.755 -> corrected {corrected(0.755, 0.95, 0.70):.3f}")

# %% [markdown]
# **Predict.** The product gets poor: only 30% of the answers are good.
# What share does this judge pass: 30%, 50% or 76%?

# %%
# CORE: the same judge on a poor product.
m_poor = 0.3 * 0.95 + 0.7 * 0.30
print(f"the judge says {m_poor:.3f}, the correction says "
      f"{corrected(m_poor, 0.95, 0.70):.3f}")

# %% [markdown]
# ### In real life you do not know the judge's rates
#
# People must label some answers, and the judge grades the same ones.
# Our invented judge has hidden rates of 0.95 and 0.70. We only see its verdicts.

# %%
# CORE: the judge. It passes good answers at rate SENS, bad ones at rate 1 - SPEC.
SENS, SPEC = 0.95, 0.70                                     # hidden from the evaluator

def judge(is_good, r):
    return np.where(is_good, r.random(len(is_good)) < SENS,
                    r.random(len(is_good)) < 1 - SPEC)

# %%
# CORE: people label 300 answers, and the judge grades the same 300.
theta = 0.70                                               # the true rate in production
human = rng.random(300) < theta
verdict = judge(human, rng)
table = np.array([[(human & verdict).sum(), (human & ~verdict).sum()],
                  [(~human & verdict).sum(), (~human & ~verdict).sum()]])
print(table)             # rows: people pass, fail. columns: judge pass, fail

# %%
# PICTURE: the four groups of the 300 answers.
draw_square(*table.ravel(), ["judge: pass", "judge: fail"],
            ["people:\npass", "people:\nfail"], "300 labeled answers",
            [[VIOLET, GRAY], [VIOLET, GRAY]])

# %%
# CORE: the two rates of the judge, from these counts.
sens = table[0, 0] / table[0].sum()
spec = table[1, 1] / table[1].sum()
print(f"sensitivity {table[0, 0]} of {table[0].sum()} = {sens:.2f}")
print(f"specificity {table[1, 1]} of {table[1].sum()} = {spec:.2f}")
print(f"agreement {(human == verdict).mean():.2f}, kappa {kappa(human, verdict):.2f}")

# %% [markdown]
# We measured 0.75 for specificity, and the hidden value is 0.70. Only 81 answers were bad,
# so luck moves this rate.
#
# Now production: 2,000 new answers, graded only by the judge.

# %%
# CORE: the judge's rate on production, then the corrected rate.
production_good = rng.random(2000) < theta                  # unknown in real life
m = judge(production_good, rng).mean()
print(f"measured {m:.3f}   corrected {corrected(m, sens, spec):.3f}   "
      f"truth {theta:.3f}")

# %% [markdown]
# The correction moves the estimate toward the truth without hitting it.
# The judge's rates come from only 300 labels.
#
# ### How sure are we?
#
# Luck enters twice: in the 300 labels and in the 2,000 production answers. The
# **bootstrap** (week 27) replays both, many times. Draw 300 labels again from your own
# 300, with repeats.
#
# Draw a new production rate. Correct it. Keep the middle 95%.

# %%
# CORE: a 95% interval for the corrected rate.
def bootstrap_interval(human, verdict, production_verdicts, r, rounds=1000):
    n, N, out = len(human), len(production_verdicts), []
    for _ in range(rounds):
        i = r.integers(0, n, n)                             # 300 labels, with repeats
        h, v = human[i], verdict[i]
        s1, s0 = v[h].mean(), 1 - v[~h].mean()
        m_ = r.binomial(N, production_verdicts.mean()) / N  # a new production rate
        out.append(np.clip(corrected(m_, s1, s0), 0, 1))
    return np.percentile(out, [2.5, 97.5])

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `r.integers(0, n, n)` | picks `n` labeled answers, some twice, some never |
# | `s1, s0` | sensitivity and specificity of this replay |
# | `r.binomial(N, ...)` | how many of `N` answers pass in this replay |
# | `np.clip(..., 0, 1)` | a rate cannot leave the range 0 to 1 |
# | `np.percentile(out, ...)` | cuts off the lowest and the highest 2.5% |

# %%
# CORE: the interval of our study.
again = judge(production_good, np.random.default_rng(1))    # the judge, run once more
lo, hi = bootstrap_interval(human, verdict, again, np.random.default_rng(2))
print(f"95% interval for the true pass rate: {lo:.3f} to {hi:.3f}")

# %% [markdown]
# The range includes the truth, 0.70. A "95% interval" comes from a method that should
# include the truth in about 95 of 100 studies.
#
# ### Does the method really work?
#
# This is a simulation, so we can test that promise. We run the whole study 200 times
# with fresh data. We also try a shortcut: an interval around the judge's own rate.

# %%
# CORE: one whole study: does each interval contain the truth?
def one_study(r):
    h = r.random(300) < theta
    v = judge(h, r)
    pv = judge(r.random(2000) < theta, r)
    lo, hi = bootstrap_interval(h, v, pv, r, rounds=200)
    half = 1.96 * math.sqrt(pv.mean() * (1 - pv.mean()) / 2000)
    return (lo <= theta <= hi, abs(pv.mean() - theta) <= half,
            pv.mean(), corrected(pv.mean(), v[h].mean(), 1 - v[~h].mean()))

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `h`, `v` | 300 new human labels and the judge's verdicts on them |
# | `pv` | the judge's verdicts on 2,000 new production answers |
# | `half` | the shortcut: half the width of an interval around `pv.mean()` |
#
# **Predict.** In how many of 100 studies does the shortcut contain the truth?

# %%
# CORE: the mistake: trust the judge's own rate.
r = np.random.default_rng(3)
studies = np.array([one_study(r) for _ in range(200)])
print(f"shortcut interval contains the truth in  {studies[:, 1].mean():.0%} of studies")

# %%
# CORE: the repair: correct the rate, and use the bootstrap interval.
print(f"corrected interval contains the truth in {studies[:, 0].mean():.0%} of studies")
print(f"average corrected estimate {studies[:, 3].mean():.3f}, truth {theta}")

# %%
# PICTURE: the 200 estimates, with and without the correction.
draw_studies(studies[:, 2], studies[:, 3], theta)

# %% [markdown]
# The shortcut is narrow, sure of itself and wrong. More graded answers would make it
# narrower and still wrong.
#
# The judge leans one way, which is called **bias**. The corrected interval reached 92%
# here, a little under 95%.
#
# ### Where the correction fails
#
# The formula assumes that the judge errs at the same rates as during labeling. Suppose
# the new release writes longer answers, and the judge likes long answers.
#
# Its specificity falls from 0.70 to 0.50. The product itself did not change.
#
# **Predict.** Will the corrected estimate still say 0.70?

# %%
# CORE: the judge now passes more bad answers.
def biased_judge(is_good, spec, r):
    return np.where(is_good, r.random(len(is_good)) < SENS,
                    r.random(len(is_good)) < 1 - spec)

m_new = biased_judge(rng.random(20_000) < theta, 0.50, rng).mean()
print(f"truth still {theta}, corrected estimate {corrected(m_new, sens, spec):.3f}")

# %% [markdown]
# The estimate says 81%. Somebody would report a gain of 11 points that does not exist.
# So people keep labeling a few dozen fresh answers each week, to catch this drift.
#
# Also watch for a judge that prefers long answers, its own style, or the first of two.
#
# **Keep this.** A judge is an instrument. Check it against people, then correct what it says.

# %% [markdown]
# ## 6. Ask real users: the A/B test
#
# **Why now:** the test cases are not the users.
#
# In an **A/B test**, users are split at random into two groups. Group A gets the old
# version and group B the new one. Then we compare a success rate.
#
# Even two identical versions give two slightly different rates. That is luck again.
# The question is whether a difference is bigger than luck usually makes.
#
# Today 60% of users succeed. We hope for 63%. The gain of 3 points is the **lift**.

# %%
# CORE: 10,000 tests for each group size. The true lift is 3 points in every test.
sizes = [100, 1000, 4126]
r = np.random.default_rng(6)
diffs = [(r.binomial(n, 0.63, 10_000) - r.binomial(n, 0.60, 10_000)) / n for n in sizes]
for n, d in zip(sizes, diffs):
    print(f"{n:5,d} users: B looks worse than A in {(d < 0).mean():4.0%} of tests")

# %%
# PICTURE: the measured difference in all these tests.
draw_differences(diffs, sizes, 0.03)

# %% [markdown]
# With 100 users in each group, luck moves the result far more than the lift does.
# More users make the hill narrow.
#
# ### How many users?
#
# We fix two promises before the test. If nothing changed, we announce a difference in
# only 5 of 100 tests.
#
# If the lift is real, we find it in 80 of 100 tests. The second number is the
# **power**.
#
# $$n = \frac{(1.96 + 0.84)^2\,[p_A(1-p_A) + p_B(1-p_B)]}{(p_B - p_A)^2}$$

# %%
# CORE: users needed in each group.
def users_per_group(p_a, p_b, z_alpha=1.96, z_power=0.8416):
    return ((z_alpha + z_power) ** 2
            * (p_a * (1 - p_a) + p_b * (1 - p_b)) / (p_b - p_a) ** 2)

for lift in (0.05, 0.03, 0.015, 0.01):
    print(f"60% -> {0.60 + lift:.1%}: "
          f"{users_per_group(0.60, 0.60 + lift):8,.0f} users per group")

# %% [markdown]
# Half the lift needs about four times as many users: 4,126 becomes 16,632.
#
# To judge one test, divide the difference by the size that luck usually has.
# The result is the **z-score**. Luck alone pushes it past 1.96, up or down, in 5 of 100.

# %%
# CORE: the z-score of a difference. a and b count successes out of n.
def z_score(a, b, n):
    pool = (a + b) / (2 * n)
    return (b - a) / n / np.sqrt(2 * pool * (1 - pool) / n)

def power_by_simulation(p_a, p_b, n, trials, r):
    z = z_score(r.binomial(n, p_a, trials), r.binomial(n, p_b, trials), n)
    return (np.abs(z) > 1.96).mean()

# %% [markdown]
# The second function runs many tests and counts how often a difference is announced.

# %%
# CORE: check both promises by simulation.
n = math.ceil(users_per_group(0.60, 0.63))
real = power_by_simulation(0.60, 0.63, n, 20_000, rng)
nothing = power_by_simulation(0.60, 0.60, n, 20_000, rng)
print(f"n = {n}:  declared different when the lift is real: {real:.1%}")
print(f"          declared different when nothing changed: {nothing:.1%}")

# %%
# CORE: the same test with too few users.
few = power_by_simulation(0.60, 0.63, 1000, 20_000, np.random.default_rng(7))
print(f"1,000 users per group find the real lift in {few:.0%} of tests")

# %% [markdown]
# Both promises hold with 4,126 users. With 1,000, most tests miss a real lift.

# %% [markdown]
# ### Peeking
#
# Nobody likes to wait. So somebody looks at the running result again and again,
# and stops at the first look that passes 1.96.
#
# Here A and B are identical. The picture follows 40 tests through 20 looks.

# %%
# CORE: z-scores at each look. Users arrive in equal chunks.
def running_z(p_a, p_b, n, looks, trials, r):
    chunk = n // looks
    a = r.binomial(chunk, p_a, (trials, looks)).cumsum(axis=1)
    b = r.binomial(chunk, p_b, (trials, looks)).cumsum(axis=1)
    return z_score(a, b, chunk * np.arange(1, looks + 1))

# %% [markdown]
# `cumsum` adds each chunk to the ones before. So each look uses all users so far.

# %%
# PICTURE: the z-score of 40 tests, look by look.
draw_paths(running_z(0.6, 0.6, 5000, 20, 40, np.random.default_rng(2)))

# %% [markdown]
# Every rose dot is a test that would stop and name a winner. There is no winner.
#
# Here 10 of the 40 tests get a dot. Only 2 are past a limit at the last look.
#
# First the honest rule: look once, at the end.

# %%
# CORE: the share of 20,000 tests that ever pass 1.96.
def false_winners(looks):
    z = running_z(0.6, 0.6, 5000, looks, 20_000, rng)
    return (np.abs(z).max(axis=1) > 1.96).mean()

print(f"  1 look:  {false_winners(1):5.1%} false winners")

# %% [markdown]
# **Predict.** Now stop at the first good day, with 5 looks and with 20 looks.
# Both versions are still identical. How many of 100 tests name a winner?

# %%
# CORE: the mistake: change the number of looks from 1.
for k in [2, 3, 5, 10, 20, 50]:
    print(f"{k:3d} looks: {false_winners(k):5.1%} false winners")

# %% [markdown]
# With 20 looks, about 24 of 100 tests name a winner that does not exist.
# The lesson page finds about 24% too. These are two different simulations,
# with 4,200 users on the page and 5,000 here.
#
# The repair is to look once. A second repair allows 10 looks with a stricter limit.
#
# ### A limit that allows peeking
#
# We search for the limit $c$ that the largest of 10 z-scores passes in only 5% of tests.

# %%
# CORE: find the limit, then check it on fresh data.
z0 = np.abs(running_z(0.6, 0.6, 5000, 10, 40_000, rng)).max(axis=1)
c = np.percentile(z0, 95)
check = np.abs(running_z(0.6, 0.6, 5000, 10, 40_000, rng)).max(axis=1)
print(f"limit {c:.2f} in place of 1.96, "
      f"false winners with 10 looks: {(check > c).mean():.1%}")

# %% [markdown]
# `np.percentile(z0, 95)` is the value that 95 of 100 tests stay below.
#
# What does the stricter limit cost when the lift is real?

# %%
# CORE: a real lift of 3 points, 10 looks, stop at the first look past c.
z1 = np.abs(running_z(0.60, 0.63, 5000, 10, 20_000, rng))
stopped = z1 > c
first = np.where(stopped.any(axis=1), stopped.argmax(axis=1) + 1, 10)
print(f"10 looks: detected {stopped.any(axis=1).mean():.0%}, "
      f"average users per group {first.mean() * 500:,.0f} of 5,000")
print(f"one look: detected {(z1[:, -1] > 1.96).mean():.0%}, "
      f"always 5,000 users per group")

# %% [markdown]
# The stricter limit finds the lift less often, and it often lets you stop early.
# Looking is fine when it is part of the plan.
#
# **Keep this.** Fix the number of users first. Look once.

# %% [markdown]
# ### Split users, not requests
#
# Some people ask often, and their results are alike. Here each group has 200 users with
# 25 requests each.
#
# Each user has a personal success rate. A and B are identical again.
#
# There are two ways to count. One treats 5,000 requests per group as 5,000 separate
# people. The other gives each user one number: their own success rate.

# %%
# CORE: one test, judged both ways.
def clustered_test(r, users=200, per_user=25):
    personal = r.beta(3, 2, (2, users))                     # own rates, mean 0.6
    wins = r.binomial(per_user, personal)
    n = users * per_user
    by_request = z_score(wins[0].sum(), wins[1].sum(), n)   # the mistake
    rates = wins / per_user                                 # one number per user
    se = math.sqrt(rates[0].var(ddof=1) / users + rates[1].var(ddof=1) / users)
    by_user = (rates[1].mean() - rates[0].mean()) / se
    return abs(by_request) > 1.96, abs(by_user) > 1.96

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `r.beta(3, 2, ...)` | draws a success rate for each user |
# | `wins` | successes of each user in 25 requests |
# | `by_request` | counts every request as a new person |
# | `se` | the size that luck has, computed from 200 users per group |
#
# **Predict.** Counting requests, how many of 100 tests of identical versions "win"?

# %%
# CORE: 3,000 tests of two identical versions.
out = np.array([clustered_test(rng) for _ in range(3000)])
print(f"requests counted as users (mistake): {out[:, 0].mean():.0%} false winners")
print(f"each user counted once (repair):     {out[:, 1].mean():.0%} false winners")

# %% [markdown]
# A screen would say "10,000 requests" and be far too sure. The real sample is 400 people.
# So assign each user to one group, and count users.

# %% [markdown]
# ## 7. Between tests: what to watch
#
# **Why now:** between two tests, the assistant keeps talking to people.
#
# | Signal | What it tells | Its weakness |
# |---|---|---|
# | thumbs up or down | what a user felt | few users vote |
# | the same question again | the first answer did not help | some people rephrase for fun |
# | handover to a person | the assistant could not solve it | some ask for a person at once |
# | graded sample of chats | quality, in detail | costs time or a judge |
#
# Choose **one main metric** before a change. Add a few **guardrails**: numbers that must
# not get worse, such as cost, delay and safety failures.
#
# Why one? Each metric can raise a false alarm, here with a 5% chance.

# %%
# CORE: twenty metrics, nothing changed, one day of numbers.
r = np.random.default_rng(1)
day = r.random(20) < 0.05
print("alarms today:", int(day.sum()))

# %%
# PICTURE: the twenty metrics of that day.
draw_dials(day)

# %% [markdown]
# **Predict.** Over many days like this, how often is at least one of the 20 red?

# %%
# CORE: 100,000 days, and the same number by formula.
days = np.random.default_rng(4).random((100_000, 20)) < 0.05
print(f"simulated: at least one alarm on {days.any(axis=1).mean():.0%} of days")
print(f"formula:   1 - 0.95 ** 20 = {1 - 0.95 ** 20:.0%}")
print(f"14 metrics: {1 - 0.95 ** 14:.0%}    1 main metric: {1 - 0.95:.0%}")

# %% [markdown]
# With 20 metrics, a false alarm is more likely than not. That is already true from 14 metrics on.
# The formula assumes that the metrics move independently of each other.
#
# The test set must also stay fresh. Add cases from recent requests and low ratings.
# Give the set a version number, so that two scores can be compared.
#
# **Keep this.** Production finds the failures. Failures become cases.
# Cases guard the next release.

# %% [markdown]
# ## On your own machine
#
# A real judge is a model call with a **rubric**: a short text that says what passes.
# Keep the rubric narrow, ask for the reason before the verdict, and demand JSON (week 36).
# This sketch is not run here.
#
# ```python
# RUBRIC = """You check answers from a shop's support assistant.
# Policy text: {policy}
# Question: {question}
# Answer: {answer}
# Is every statement about policy supported by the policy text?
# Reply with JSON: {{"reason": "<one sentence>", "pass": true or false}}"""
#
# def judge(case):
#     prompt = RUBRIC.format(**case)
#     reply = client.generate(model="your-judge-model", prompt=prompt)  # your provider
#     return json.loads(reply.text)["pass"]
#
# # Label 300 answers by hand, run the judge on the same 300,
# # and reuse sections 2 and 5 unchanged.
# ```

# %% [markdown]
# ## Recap
#
# - Remove personal data, take enough rare cases, then weigh each group.
# - Compare agreement with luck.
# - Use the cheapest check that can decide.
# - Read flips, and let critical cases block a release.
# - Correct the judge with human labels, and keep labeling.
# - Fix the number of users first, and count the users that you split.
# - Choose one main metric, and turn failures into cases.
#
# Next: the practice notebook.
