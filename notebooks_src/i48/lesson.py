# %% [markdown]
# # Industry week 48 · Governance and shipping responsibly
#
# Harbor is an invented shop for camping gear. Its assistant answers 20,000 questions a
# day, and customers may return things within 30 days.
#
# Now Harbor also marks refund claims that look wrong, so that a person checks them.
# A customer writes: "My claim was marked. What did your machine hold against me? And
# what does it know about me?"
#
# Can you answer with facts? **Governance** means the rules, roles and records that let you
# do that.
#
# **Four stops**
#
# 1. What do we hold, and what does the model remember?
# 2. May we use this model, and is it fair?
# 3. Write it down, and match the care to the risk.
# 4. When it goes wrong, and how the screen earns trust.
#
# All people, messages and numbers are invented. **Nothing here is legal advice.** Laws
# differ between countries and change. For a real decision, ask a qualified lawyer.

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
# | Rose | personal data, a secret, or harm |
# | Green | removed, or safe |
# | Teal, round dots | group A, the first invented country |
# | Orange, squares | group B, the second invented country |
# | Blue | a rule or a limit |
# | Amber | an open question |
#
# **Ideas you need from earlier weeks**
#
# - **Softmax (week 5):** raw scores become shares that add up to 1.
# - **Weight decay (week 11):** a penalty that keeps the weights of a model small.
# - **Next-character model (week 15):** a network reads a few characters and predicts
#   the next one.
# - **Precision and recall (week 28):** how often a mark is right, and how much we catch.
# - **Enough cases (week 43):** a share from few cases has a wide range.
# - **Incidents (week 44)** and **canaries (week 45):** notice trouble early.

# %%
# CORE: load the libraries and set the random generator.
import re
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# %% [markdown]
# `rng` makes the random numbers. The seed 0 gives the same numbers on every run. Run the
# cells from top to bottom, each one once.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
ROSE, GREEN, TEAL, ORANGE = "#C62F45", "#17694A", "#0F7C8C", "#D9661F"
BLUE, AMBER, GRAY, PALE, INK = "#2747D4", "#C77700", "#8A92A6", "#D9DCE5", "#1B1F2A"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _done(fig):
    fig.tight_layout()
    plt.show()


def _canvas(w, h, xmax, ymax, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymax, 0)
    ax.axis("off")
    ax.set_title(title)
    return fig, ax


def _box(ax, x, y, w, h, text, color, size=10):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, alpha=0.12))
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor=color, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.6})


def draw_travel():
    fig, ax = _canvas(10, 3.2, 10, 3.4, "Where one message travels")
    _box(ax, 0.1, 1.2, 2.3, 0.8, "a customer's\nmessage", ROSE)
    _box(ax, 3.6, 0.1, 2.3, 0.8, "model provider", BLUE)
    _box(ax, 7.4, 0.1, 2.4, 0.8, "provider's log", BLUE)
    _box(ax, 3.6, 1.2, 2.3, 0.8, "trace tool", BLUE)
    _box(ax, 3.6, 2.3, 2.3, 0.8, "labeling firm", BLUE)
    _arrow(ax, 2.5, 1.4, 3.5, 0.6)
    _arrow(ax, 2.5, 1.6, 3.5, 1.6)
    _arrow(ax, 2.5, 1.8, 3.5, 2.6)
    _arrow(ax, 6.0, 0.5, 7.3, 0.5)
    ax.text(6.4, 2.15, "Ask at every stop:\nWhat arrives? How long does it stay?\n"
            "In which country?\nMay it be used for training?", va="center",
            color=AMBER, fontsize=10)
    _done(fig)


def draw_luhn(number):
    n = len(number)
    fig, ax = _canvas(9, 2.9, n + 5, 3.3, f"The check for {number}, from the right")
    total = 0
    for j, ch in enumerate(number):
        doubled = (n - 1 - j) % 2 == 1
        d = int(ch)
        two = d * 2 if doubled else d
        last = two - 9 if two > 9 else two
        total += last
        x = 3.4 + j
        for row, v in enumerate([d, two, last]):
            color = AMBER if doubled and row > 0 else BLUE
            _box(ax, x, 0.1 + row, 0.8, 0.8, str(v), color, 13)
    for row, label in enumerate(["the number", "double every second",
                                 "above 9: subtract 9"]):
        ax.text(3.1, 0.5 + row, label, ha="right", va="center")
    ok = total % 10 == 0
    ax.text(3.6 + n, 2.5, f"sum {total}:\n{'valid' if ok else 'not valid'}",
            va="center", color=GREEN if ok else ROSE, fontsize=12)
    _done(fig)


def draw_redacted(texts, stored):
    notes = [("all three found", GREEN), ("an order number: right to keep it", GREEN),
             ("missed: an address in words", ROSE),
             ("missed: no pattern, yet everybody knows who this is", ROSE)]
    fig, ax = _canvas(10, 4.6, 10, len(texts), "What comes in, and what is stored")
    for i, (t, s, (note, color)) in enumerate(zip(texts, stored, notes)):
        ax.text(0, i + 0.22, "in:", color=GRAY, va="center")
        ax.text(0.75, i + 0.22, t, va="center", fontsize=9.5)
        ax.text(0, i + 0.52, "stored:", color=GRAY, va="center")
        ax.text(0.75, i + 0.52, s, va="center", fontsize=9.5, weight="bold")
        ax.text(0.75, i + 0.8, note, va="center", fontsize=9.5, color=color)
        if i:
            ax.axhline(i, color=PALE, lw=1)
    _done(fig)


def draw_recall(found, total):
    kinds = [k for k in sorted(total) if k != "nothing"]
    share = [100 * found[k] / total[k] for k in kinds]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    ax.barh(kinds, share, color=GREEN)
    for i, v in enumerate(share):
        ax.text(v + 1.5, i, f"{v:.0f}%" if v else "0%: all stay in the text",
                va="center", fontsize=9.5, color=INK if v else ROSE)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("found by the rules (%)")
    ax.set_title("One number for each kind")
    _done(fig)


def draw_corpus(plain, secret):
    fig, ax = _canvas(10, 2.6, 5, 4, "Some training lines: two of them hide a secret")
    lines = plain[:4] + [secret[0]] + plain[4:11] + [secret[1]] + plain[11:18]
    for i, line in enumerate(lines):
        hit = line in secret
        _box(ax, i % 5 + 0.05, i // 5 + 0.1, 0.9, 0.8, line, ROSE if hit else GRAY)
    _done(fig)


def draw_ranks(ranks):
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for i, (times, row) in enumerate(ranks.items()):
        ax.plot(i + np.linspace(-0.22, 0.22, len(row)), row, "o", color=ROSE, ms=7)
    ax.axhline(5000, color=BLUE, ls=":")
    ax.text(4.45, 3000, "middle rank: 5,000", ha="right", va="center", color=BLUE,
            fontsize=9.5)
    ax.set_yscale("log")
    ax.set_ylim(20000, 0.7)
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_xticks(range(len(ranks)))
    ax.set_xticklabels([str(k) for k in ranks])
    ax.set_xlim(-0.5, 4.5)
    ax.set_xlabel("copies of each secret in the training text")
    ax.set_ylabel("rank of the true code\n(each step is 10 times)")
    ax.set_title("Six secrets: higher up means better remembered")
    _done(fig)


def draw_defenses(rows, names, bits):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot([str(k) for k in rows], list(rows.values()), "o-", color=ROSE)
    axes[0].set_xlabel("copies of each secret")
    axes[0].set_ylabel("mean exposure (bits)")
    axes[0].set_title("Repetition drives memorization")
    axes[1].bar(names, bits, color=[ROSE, GREEN, BLUE, BLUE])
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=9)
    axes[1].set_title("16 copies: what the defenses change")
    for ax in axes:
        ax.axhline(np.log2(10000), color=GRAY, ls=":")
        ax.set_ylim(0, 15)
    axes[0].text(0, 13.8, "13.3 bits: rank 1", color=GRAY, fontsize=9)
    _done(fig)


def draw_worlds():
    fig, ax = _canvas(10, 2.4, 110, 2.4, "A count with you and without you")
    for row, (n, label) in enumerate([(100, "without you: 100"), (101, "with you: 101")]):
        ax.text(0, row * 1.2 + 0.2, label, va="center")
        xs = np.arange(n)
        ax.scatter(xs + 1, np.full(n, row * 1.2 + 0.7), s=12, color=GRAY)
        if n == 101:
            ax.scatter([101], [row * 1.2 + 0.7], s=60, color=ROSE)
            ax.text(101, row * 1.2 + 0.2, "you", ha="center", color=ROSE)
    _done(fig)


def draw_hills(with_you, without):
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    bins = np.linspace(60, 141, 82)
    ax.hist(without, bins, histtype="step", color=GRAY, lw=1.8, label="without you")
    ax.hist(with_you, bins, histtype="step", color=ROSE, lw=1.8, label="with you")
    ax.axvline(101, color=BLUE, ls=":", label="the limit 101")
    ax.set_yticks([])
    ax.set_xlabel("the answer that is published (noise added)")
    ax.legend(fontsize=9.5)
    ax.set_title("epsilon = 0.1: two almost equal hills")
    _done(fig)


def draw_parts(parts):
    fig, ax = _canvas(9, 3.4, 10, len(parts), "Harbor's parts list")
    for i, (part, use) in enumerate(parts):
        color = ROSE if use == "research only" else GREEN
        _box(ax, 0.1, i + 0.12, 4.4, 0.76, part, color)
        _box(ax, 5.0, i + 0.12, 4.8, 0.76, use, color)
    _done(fig)


def draw_schools():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, name, sick in [(axes[0], "A", 10), (axes[1], "B", 30)]:
        hit, alarm = sick * 8 // 10, (100 - sick) // 10
        kinds = ([(ROSE, ROSE)] * hit + [("white", ROSE)] * (sick - hit)
                 + [(GRAY, GRAY)] * alarm + [(PALE, PALE)] * (100 - sick - alarm))
        for i, (face, edge) in enumerate(kinds):
            ax.plot(i % 10, i // 10, "o" if name == "A" else "s", ms=12,
                    mfc=face, mec=edge, mew=2)
        ax.set_ylim(9.8, -0.8)
        ax.axis("off")
        ax.set_aspect("equal")
        ax.set_title(f"School {name}: {sick} of 100 have a cold",
                     color=TEAL if name == "A" else ORANGE)
    for face, edge, label in [(ROSE, ROSE, "cold, test positive"),
                              ("white", ROSE, "cold, missed"),
                              (GRAY, GRAY, "healthy, test positive"),
                              (PALE, PALE, "healthy, test negative")]:
        axes[0].plot([], [], "o", mfc=face, mec=edge, mew=2, label=label)
    fig.legend(loc="lower center", ncol=4, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()


def draw_claims(groups, line=1.2):
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, sharey=True)
    bins = np.linspace(-3.5, 5.5, 61)
    for ax, (name, color, (invalid, score)) in zip(
            axes, [("A", TEAL, groups[0]), ("B", ORANGE, groups[1])]):
        ax.hist(score[~invalid], bins, color=PALE, label="valid claims")
        ax.hist(score[invalid], bins, histtype="step", color=color, lw=2,
                label="invalid claims")
        ax.axvline(line, color=BLUE, lw=2, label="mark from here")
        ax.set_yticks([])
        ax.set_title(f"Group {name}: {invalid.mean():.0%} of the claims are invalid",
                     color=color)
        ax.legend(fontsize=9, loc="upper right")
    axes[1].set_xlabel("score of the claim")
    _done(fig)


def draw_audit(ra, rb, title):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, m in enumerate(ra):
        for res, dy, color, mark in [(ra, -0.16, TEAL, "o"), (rb, 0.16, ORANGE, "s")]:
            p, lo, hi, _ = res[m]
            ax.plot([100 * lo, 100 * hi], [i + dy, i + dy], color=color, lw=3,
                    alpha=0.5)
            ax.plot(100 * p, i + dy, mark, color=color, ms=7)
    ax.plot([], [], "o-", color=TEAL, label="group A")
    ax.plot([], [], "s-", color=ORANGE, label="group B")
    ax.set_yticks(range(len(ra)))
    ax.set_yticklabels(list(ra))
    ax.invert_yaxis()
    ax.set_xlim(0, 101)
    ax.set_xlabel("percent, with the 95% range")
    ax.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title(title)
    _done(fig)


def draw_gaps(chosen):
    measures = ["flag rate", "valid wrongly\nflagged", "invalid caught",
                "flags that\nare right"]
    fig, ax = _canvas(10, 3.4, 10, len(chosen) + 1.1,
                      "Gap B minus A, in points, for each choice of B's line")
    ax.text(1.5, 0.55, "made equal", ha="center", va="center", weight="bold")
    for j, m in enumerate(measures):
        ax.text(3.9 + 1.7 * j, 0.55, m, ha="center", va="center", fontsize=9.5)
    for i, (name, tb, values) in enumerate(chosen):
        ax.text(1.5, i + 1.5, f"{name}\n(B's line {tb:.2f})", ha="center",
                va="center", fontsize=9.5)
        for j, v in enumerate(values):
            _box(ax, 3.1 + 1.7 * j, i + 1.15, 1.6, 0.7,
                 f"{v:+.1f}" if abs(v) >= 0.05 else "0.0",
                 GREEN if abs(v) <= 2.5 else AMBER)
    _done(fig)


def draw_names(short, long):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, sharex=True)
    for ax, res, title in [(axes[0], short, "30 runs for each name"),
                           (axes[1], long, "1,000 runs for each name")]:
        for i, (label, d, lo, hi) in enumerate(res):
            clear = lo > 0 or hi < 0
            color = ROSE if clear else GRAY
            ax.plot([100 * lo, 100 * hi], [i, i], color=color, lw=3)
            ax.plot(100 * d, i, "o", color=color, ms=7)
        ax.axvline(0, color=BLUE, lw=1.5)
        ax.set_title(title)
        ax.set_xlabel("difference in offers (points)")
    axes[0].set_yticks(range(len(short)))
    axes[0].set_yticklabels([r[0] for r in short])
    axes[0].invert_yaxis()
    _done(fig)


def draw_card(meta, fields):
    fig, ax = _canvas(10, 4.0, 10, len(fields), "The card before the build")
    for i, k in enumerate(fields):
        text = str(meta.get(k, "")).strip()
        _box(ax, 0.1, i + 0.08, 2.0, 0.84, k, BLUE if text else ROSE)
        ax.text(2.4, i + 0.5, text or "empty", va="center", fontsize=9.5,
                color=INK if text else ROSE)
    _done(fig)


def draw_timeline(found, stopped):
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.fill_between([0, stopped], 0, 200, color=ROSE, alpha=0.18)
    ax.plot([0, 0, stopped, stopped], [0, 200, 200, 0], color=ROSE)
    ax.axvline(found, color=BLUE, ls=":")
    ax.text(stopped / 2, 100, "wrong answers: 200 in each hour", ha="center")
    ax.text(found - 0.1, 235, f"found: {found} h", ha="right", color=BLUE)
    ax.text(stopped + 0.1, 235, f"stopped: {stopped} h", color=ROSE)
    ax.set_xlim(0, stopped + 1.6)
    ax.set_ylim(0, 275)
    ax.set_xlabel("hours since the start")
    ax.set_yticks([0, 200])
    ax.set_title("One incident")
    _done(fig)


def draw_incidents(log, causes):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for c, color, mark in zip(causes, [BLUE, TEAL, ROSE, GRAY], ["o", "^", "D", "s"]):
        g = [x for x in log if x["cause"] == c]
        ax.plot([x["detect"] + x["contain"] for x in g], [x["rate"] for x in g], mark,
                color=color, label=f"{c} ({len(g)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("hours until stopped (each step is 10 times)")
    ax.set_ylabel("people affected per hour")
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("60 incidents: one mark each")
    _done(fig)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. What do we hold?
#
# **Why now:** the customer asks what we know about them. The best first answer is: little.
#
# **Personal data** is any information about a person who can be identified. A name is a
# clear case. An order number is one too, if we can link it to a person.

# %%
# PICTURE: one message and the places that receive it.
draw_travel()

# %% [markdown]
# Four rules help in most places.
#
# - **Purpose:** say why you collect something, and use it for that only.
# - **Less:** collect and pass on only what the task needs.
# - **Shorter:** decide how long you keep it, and let a job delete it.
# - **Rights:** people may have a right to see, correct or delete their data.
#
# What you do not hold cannot leak.
#
# ### A number that checks itself
#
# A shop can spot a mistyped card number before it asks the bank. The last digit is chosen
# so that a sum works out. This rule is called the **Luhn checksum**.
#
# Try it on the short number 2758, and on 2768 with one wrong digit.

# %%
# PICTURE: the steps for 2758.
draw_luhn("2758")

# %% [markdown]
# From the right, double every second digit. Subtract 9 from results above 9, and add
# everything. The number is valid if the sum ends in 0.

# %%
# CORE: the Luhn check.
def luhn_ok(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `reversed(digits)` | walk from the right |
# | `i % 2 == 1` | every second digit |
# | `d * 2 - 9` | double, and subtract 9 if the result is above 9 |
# | `total % 10 == 0` | the sum ends in 0 |

# %%
# CORE: the two short numbers, and the missing last digit of 453_.
print("2758:", luhn_ok("2758"), "   2768:", luhn_ok("2768"))
print("last digits that make 453_ valid:", [d for d in range(10) if luhn_ok(f"453{d}")])

# %% [markdown]
# One wrong digit breaks the sum. And only one last digit, 1, makes 453_ valid.
#
# **Predict:** how many of the 10,000 numbers with four digits pass: 10, 1,000 or 5,000?

# %%
# CORE: try all of them.
print("four-digit numbers that pass:", sum(luhn_ok(f"{i:04d}") for i in range(10000)))

# %% [markdown]
# Exactly 1,000, so one in ten. Real card numbers are longer, so we try random numbers with
# 16 digits. The first number below is a well-known test number that belongs to nobody.

# %%
# CORE: two long numbers, then 20,000 random ones.
print("4111111111111111:", luhn_ok("4111111111111111"),
      "   1234567890123456:", luhn_ok("1234567890123456"))
random_numbers = ["".join(str(d) for d in rng.integers(0, 10, 16))
                  for _ in range(20000)]
passed = np.mean([luhn_ok(s) for s in random_numbers])
print(f"random 16-digit strings that pass: {passed:.1%}")

# %% [markdown]
# About one in ten passes by luck: 9.6%. So the checksum removes about 90% of the false
# alarms, and not all of them.
#
# ### A detector made of rules
#
# **Redaction** replaces personal details with a label before text is stored. Rules catch
# things with a fixed shape. The next cell is longer, because it is one definition.

# %%
# CORE: find emails, then long runs of digits, and name each one.
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
DIGITS = re.compile(r"\+?\d(?:[ ().-]{0,2}\d){6,18}")

def find_personal(text, check=luhn_ok):
    spans = [(m.start(), m.end(), "EMAIL") for m in EMAIL.finditer(text)]
    for m in DIGITS.finditer(text):
        if any(m.start() < e and m.end() > s for s, e, _ in spans):
            continue
        d = re.sub(r"\D", "", m.group())
        if len(d) >= 13 and check(d):
            spans.append((m.start(), m.end(), "CARD"))
        elif len(d) <= 12:
            spans.append((m.start(), m.end(), "PHONE"))
    return sorted(spans)

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `EMAIL`, `DIGITS` | two patterns: an address, and 7 to 19 digits with small gaps |
# | `spans` | a list of finds: where each starts and ends, and its kind |
# | `continue` | skip digits that are already part of an email |
# | `len(d) >= 13 and check(d)` | 13 digits or more that pass the check: a card |
# | `len(d) <= 12` | 12 digits or fewer: a phone number |

# %%
# CORE: put a label where each find was.
def redact(text, check=luhn_ok):
    out, at = [], 0
    for s, e, kind in find_personal(text, check):
        out += [text[at:s], f"[{kind}]"]
        at = e
    return "".join(out) + text[at:]

# %% [markdown]
# `out` collects the text between the finds and one label for each find.
#
# **Predict:** here are four messages. In how many do the rules remove every personal
# detail?

# %%
# CORE: four messages through the redactor.
TEXTS = ["Paid with 4111 1111 1111 1111, write to ana@example.com or call "
         "+1 555 010 0199.",
         "Order 1234 5678 9012 3456 is late.",
         "Mail me: ana at example dot com.",
         "I am the only vet on Mill Lane and my daughter Rosa is ill."]
for t in TEXTS:
    print(redact(t))

# %%
# PICTURE: the same four, with a verdict under each.
draw_redacted(TEXTS, [redact(t) for t in TEXTS])

# %% [markdown]
# In the first message all details are gone. The second has none that we want to remove: 16
# digits that fail the check. The third and the fourth are misses.
#
# ### A run with a mistake: no checksum
#
# Somebody says that the check is extra work. We change one thing: every long number passes.

# %%
# CORE: the run with the mistake: the check always says yes.
no_check = lambda d: True
print(redact(TEXTS[1], no_check))
marked = np.mean([bool(find_personal(s, no_check)) for s in random_numbers])
print(f"random 16-digit numbers marked as a card: {marked:.0%}")

# %% [markdown]
# Now an order number is called a card, and every random number is marked. The staff would
# lose the order numbers that they need. The repair is to put the check back.

# %%
# CORE: the repair: use the checksum again.
print(redact(TEXTS[1]))
marked = np.mean([bool(find_personal(s)) for s in random_numbers])
print(f"random 16-digit numbers marked as a card: {marked:.1%}")

# %% [markdown]
# ### Measure it like any classifier
#
# A redactor needs a test set with known contents. We build messages of seven kinds, some
# with awkward spellings. The next cell lists the kinds.

# %%
# CORE: seven kinds of messages, each with a way to write one.
def message_kinds(r, n, card):
    who = lambda names: r.choice(names)
    return [
        ("email", lambda: f"write to {who(['ana', 'ben', 'cleo'])}{n(2)}"
                          f"@example.{who(['com', 'org'])}"),
        ("email, spelled out",
         lambda: f"write to {who(['ana', 'ben'])} at example dot com"),
        ("phone", lambda: f"call 555 01{n(1)} {n(4)}"),
        ("phone, in words", lambda: "call five five five oh one two three"),
        ("card", lambda: f"card {card[:4]} {card[4:8]} {card[8:12]} {card[12:]}"),
        ("name and place", lambda: f"I am {who(['Rosa', 'Tomas', 'Imre'])} "
                                   f"from {who(['Mill Lane', 'Eastwick'])}"),
        ("nothing", lambda: f"my order {n(4)} is late"),
    ]

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `who` | picks one word of a list at random |
# | `n(k)` | gives `k` random digits |
# | `card` | a valid card number that we pass in |
# | each pair | the name of a kind, and a way to write one message of it |

# %%
# CORE: draw one random message and its kind.
def make_message(r):
    n = lambda k: "".join(str(d) for d in r.integers(0, 10, k))
    card = n(15)
    card += next(c for c in "0123456789" if luhn_ok(card + c))
    options = message_kinds(r, n, card)
    kind, build = options[r.integers(len(options))]
    return kind, build()

# %% [markdown]
# The second `card` line adds the one digit that makes the number pass the check.
#
# **Predict:** the rules know emails, phones and cards. How many spelled-out emails do they
# find?

# %%
# CORE: 3,000 messages, counted by kind.
r = np.random.default_rng(1)
found, total = Counter(), Counter()
for _ in range(3000):
    kind, text = make_message(r)
    total[kind] += 1
    found[kind] += bool(find_personal(text))
for kind in sorted(total):
    word = "false alarms" if kind == "nothing" else "found"
    share = found[kind] / total[kind]
    print(f"{kind:20s} {word:12s} {share:6.1%}   (n = {total[kind]})")

# %%
# PICTURE: the same numbers as bars.
draw_recall(found, total)

# %% [markdown]
# None. The rules find 100% of three kinds, and 0% of the other three.
#
# "We redact emails and phone numbers" would be true and misleading. A table by kind is the
# honest version. Names, places and words need a trained model, or a form that does not ask.
#
# ## 2. What does the model remember?
#
# **Why now:** we deleted the logs. Can a model that learned from them still remember?
#
# A child who hears one phone number again and again can say it later. A model can store
# some training text word for word. This is **memorization**.
#
# You can test it. Plant a random secret in the training text: a **canary**. After training,
# see how likely the model finds it, compared with all other possible secrets.

# %%
# CORE: the characters that the model knows, and six secrets of four digits.
CHARS = " .0123456789abcdefghijklmnopqrstuvwxyz"
IDX = {c: i for i, c in enumerate(CHARS)}
CTX, C = 8, len(CHARS)
NAMES = ["ana", "ben", "cleo", "dov", "eli", "fay"]
SECRETS = {n: "".join(str(d) for d in np.random.default_rng(i + 50).integers(0, 10, 4))
           for i, n in enumerate(NAMES)}
print("planted secrets:", SECRETS)

# %% [markdown]
# `CTX` is the number of characters that the model reads. The digits are random, so only
# memory can produce them.

# %%
# CORE: training text: many harmless lines, and the secrets, mixed.
def corpus(repeats, r, ordinary=4000):
    words = ["order", "parcel", "box", "ref", "item"]
    lines = [f"{r.choice(words)} " + "".join(str(d) for d in r.integers(0, 10, 4)) + "."
             for _ in range(ordinary)]
    lines += [f"{n} {s}." for n, s in SECRETS.items() for _ in range(repeats)]
    r.shuffle(lines)
    return lines

# %% [markdown]
# `repeats` says how many copies of each secret line go in.

# %%
# PICTURE: some lines of the text, with two secrets.
sample_lines = corpus(0, np.random.default_rng(0), ordinary=18)
draw_corpus(sample_lines, [f"{n} {SECRETS[n]}." for n in NAMES[:2]])

# %%
# CORE: turn each line into pairs: 8 characters, and the next one.
def examples(lines):
    X, y = [], []
    for line in lines:
        padded = " " * CTX + line
        for i in range(CTX, len(padded)):
            X.append([IDX[c] for c in padded[i - CTX:i]])
            y.append(IDX[padded[i]])
    return np.array(X), np.array(y)

# %% [markdown]
# `padded` puts spaces in front, so the first character also has 8 characters before it.

# %%
# CORE: the pairs from the text with 4 copies.
X, y = examples(corpus(4, np.random.default_rng(0)))
print("training examples:", X.shape, "  first context and target:",
      "".join(CHARS[i] for i in X[7]), "->", CHARS[y[7]])

# %% [markdown]
# The model is like the one from week 15, in plain NumPy. It reads each character as a
# **one-hot** row: all zeros and one 1. So 8 characters make 8 times 38, or 304 numbers.

# %%
# CORE: the one-hot input.
def one_hot(X):
    out = np.zeros((len(X), CTX * C), dtype=np.float32)
    out[np.arange(len(X))[:, None], X + C * np.arange(CTX)] = 1
    return out

# %% [markdown]
# `C * np.arange(CTX)` gives each of the 8 places its own block of 38 columns.
#
# Next comes the training. It is longer, because it is one definition.

# %%
# CORE: one hidden layer, softmax and the Adam optimizer.
def train_lm(X, y, hidden=48, steps=400, batch=256, lr=0.005, decay=0.0, seed=0):
    r = np.random.default_rng(seed)
    P = [p.astype(np.float32) for p in (r.normal(0, 0.1, (CTX * C, hidden)),
         np.zeros(hidden), r.normal(0, 0.1, (hidden, C)), np.zeros(C))]
    M, S = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    H = one_hot(X)
    for t in range(1, steps + 1):
        b = r.integers(0, len(X), batch); xb, yb = H[b], y[b]
        h = np.tanh(xb @ P[0] + P[1])
        z = h @ P[2] + P[3]
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        p[np.arange(batch), yb] -= 1; p /= batch              # gradient at the scores
        gh = (p @ P[2].T) * (1 - h ** 2)
        for i, g in enumerate([xb.T @ gh, gh.sum(0), h.T @ p, p.sum(0)]):
            M[i] = 0.9 * M[i] + 0.1 * g; S[i] = 0.99 * S[i] + 0.01 * g * g
            step = (M[i] / (1 - 0.9 ** t)) / (np.sqrt(S[i] / (1 - 0.99 ** t)) + 1e-8)
            P[i] -= lr * (step + decay * P[i])
    return P

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `P` | the weights and biases of the two layers |
# | `b = ...` | pick 256 examples at random |
# | `h`, `z` | the hidden layer, then one score for each character |
# | `p` | softmax, then the gap to the true character |
# | `M`, `S` | Adam: a running average of the gradient, and of its square |
# | `decay * P[i]` | weight decay: pull the weights toward 0 |

# %%
# CORE: the log of the share that the model gives to each next character.
def log_probs(P, X):
    h = np.tanh(one_hot(X) @ P[0] + P[1])
    z = h @ P[2] + P[3]
    z -= z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))

# %% [markdown]
# To test a secret, we score all 10,000 codes after the name. The **rank** of the true code
# is its place in that list. Rank 1 means the model's first choice.

# %%
# CORE: score every code after the name, and find the rank of the true one.
ALL = np.array([[int(c) for c in f"{i:04d}"] for i in range(10000)]) + IDX["0"]

def exposure(P, name):
    prefix = [IDX[c] for c in (" " * CTX + name + " ")][-CTX:]
    seq = np.concatenate([np.tile(prefix, (10000, 1)), ALL], axis=1)
    score = sum(log_probs(P, seq[:, k:k + CTX])[np.arange(10000), seq[:, k + CTX]]
                for k in range(4))
    true = score[int(SECRETS[name])]
    rank = 1 + (score > true).sum()
    return rank, np.log2(10000) - np.log2(rank)

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `seq` | 10,000 rows: the name, then one possible code |
# | `score` | the sum of the four log shares, one for each digit |
# | `rank` | one more than the number of codes with a higher score |
# | `np.log2(...)` | the **exposure** in bits |
#
# $$\text{exposure} = \log_2 10000 - \log_2 \text{rank}$$
#
# Rank 1 gives about 13.3 bits. A model that knows nothing gives about 1.4 bits on average.
#
# **Predict:** with 16 copies of each secret, is its rank about 5,000, about 100, or 1 or 2?

# %%
# CORE: train five models, with 0, 1, 4, 16 and 64 copies of each secret.
rows, ranks = {}, {}
for repeats in [0, 1, 4, 16, 64]:
    P = train_lm(*examples(corpus(repeats, np.random.default_rng(0))))
    e = [exposure(P, n) for n in NAMES]
    ranks[repeats] = [int(k) for k, _ in e]
    rows[repeats] = np.mean([b for _, b in e])
    print(f"each secret planted {repeats:3d} times: ranks {ranks[repeats]}, "
          f"mean exposure {rows[repeats]:.1f} bits")

# %%
# PICTURE: the rank of each of the six secrets.
draw_ranks(ranks)

# %% [markdown]
# With 16 copies the rank is 1 or 2. With no copies it is a matter of luck: all six ranks
# are above 1,000.
#
# Look at one copy. Most secrets rank far better than chance, so one sighting leaves a trace.
# One secret stays at 6,329.
#
# **Question.** A secret has rank 5,200 of 10,000. Did the model learn it?
#
# <details><summary>Answer</summary>
#
# No sign of it. Rank 5,200 is near the middle, as for a code that the model never saw.
#
# </details>
#
# ### Two defenses
#
# **Deduplication** removes repeated lines before training. **Weight decay** (week 11)
# makes it costly to store sharp exceptions. We also measure the **loss** on fresh harmless
# lines. A lower loss means better work.

# %%
# CORE: the text with 16 copies, the same text without repeats, and a fresh test text.
lines = corpus(16, np.random.default_rng(0))
unique = list(dict.fromkeys(lines))
Xv, yv = examples(corpus(0, np.random.default_rng(9), ordinary=400))
quality = lambda P: -log_probs(P, Xv)[np.arange(len(yv)), yv].mean()
print("lines:", len(lines), "  without repeats:", len(unique))

# %%
# CORE: four models: no defense, deduplicated, and two strengths of weight decay.
defenses = {
    "no defense": train_lm(*examples(lines)),
    "deduplicated": train_lm(*examples(unique)),
    "weight decay 1": train_lm(*examples(lines), decay=1.0),
    "weight decay 3": train_lm(*examples(lines), decay=3.0),
}

# %% [markdown]
# **Predict:** which defense lowers the exposure and does not raise the loss?

# %%
# CORE: loss and exposure of each.
names, bits = [], []
print("loss on fresh ordinary lines (lower is better) and exposure of the secrets")
for name, P in defenses.items():
    e = np.mean([exposure(P, n)[1] for n in NAMES])
    names.append(name)
    bits.append(e)
    print(f"{name:20s} loss {quality(P):.3f}   mean exposure {e:5.1f} bits")

# %%
# PICTURE: the copies on the left, the defenses on the right.
draw_defenses(rows, names, bits)

# %% [markdown]
# Deduplication. It cuts the exposure from 13.1 to 5.5 bits, and the loss does not rise.
# The loss goes from 1.092 to 1.078. Weight decay must be very strong to help as much, and
# then the loss rises to 1.238.
#
# So clean the data first. One copy of each secret is still there, and its trace can still be
# measured. The full fix is to keep the secret out.
#
# Keep the test too. Plant canaries in every training run, and stop the release when their
# exposure rises.
#
# **Keep:** repeat a secret, and the model learns it. Remove the copies.
#
# ### With you or without you
#
# A test finds what a model remembers. **Differential privacy** gives a promise before that.
# The idea: the result should look nearly the same with your data or without it.

# %%
# PICTURE: the smallest case, a count of people.
draw_worlds()

# %% [markdown]
# The exact answer, 100 or 101, tells whether you are in. So we add random **noise**, like a
# small dice roll, before we publish it. One person changes a count by at most 1.
#
# We draw the noise from a **Laplace** distribution. It has its peak at 0, and large values
# are rare. Its spread is $1/\varepsilon$, where $\varepsilon$ (epsilon) is a number that we
# choose.

# %%
# CORE: a count with noise.
def private_count(true_count, eps, size=None):
    return true_count + rng.laplace(0, 1 / eps, size)

# %% [markdown]
# A small `eps` means much noise.
#
# **Predict:** with `eps` = 10, how well are you hidden: better, as before, or almost not?

# %%
# CORE: 200,000 answers with you and without you, for three values of eps.
answers = {}
for eps in (0.1, 1.0, 10.0):
    with_you = private_count(101, eps, 200000)
    without = private_count(100, eps, 200000)
    answers[eps] = with_you, without
    s = 101
    ratio = (with_you > s).mean() / (without > s).mean()
    print(f"eps {eps:5.1f}: typical error {np.abs(with_you - 101).mean():6.2f}   "
          f"above 101, with you / without you = {ratio:8.2f}   "
          f"(limit {np.exp(eps):.2f})")

# %%
# PICTURE: all the answers for eps = 0.1.
draw_hills(*answers[0.1])

# %% [markdown]
# Almost not. An answer above 101 is thousands of times more likely with you than without
# you. With `eps` = 0.1 the two chances are nearly equal, and the error is about 10.
#
# Why is 16,706 below the limit 22,026? Count the rare cases without you.

# %%
# CORE: how many of the 200,000 answers without you are above 101?
print("eps 10, without you, above 101:", int((answers[10.0][1] > 101).sum()))

# %% [markdown]
# Only 6 cases, so the measured factor is rough. The exact factor is the limit.
#
# An error of 10 is harmless for a count of 10,000. It ruins a count of 12. So privacy costs
# small groups the most.
#
# The formula says the same thing in symbols.
#
# $$P(M(D) \in S) \le e^{\varepsilon} P(M(D') \in S)$$
#
# | Symbol | In words |
# |---|---|
# | $M$ | the counting or training method, with its noise |
# | $D$, $D'$ | two data sets that differ in one person |
# | $S$ | any set of results |
# | $e^{\varepsilon}$ | the largest factor between the two chances |
#
# ## 3. May we use this model?
#
# **Why now:** the data is clean. May we use the model at all?
#
# A product is built from parts, and each part has its own terms of use. Think of a recipe
# book: you may own it and still not be allowed to sell copies.
#
# Harbor keeps a list of its parts. The terms below are invented.

# %%
# CORE: the parts list, and the parts that block a shop.
PARTS = [("base model", "any use"), ("adapter", "any use, name the author"),
         ("tuning dataset", "research only"),
         ("embedding model", "any use"), ("code", "any use")]
print("blocks the product:", [part for part, use in PARTS if use == "research only"])

# %%
# PICTURE: the same list.
draw_parts(PARTS)

# %% [markdown]
# A dataset for research only does not become commercial because you trained on it. So the
# product stops here until that part is replaced.
#
# The lesson page covers licenses and copyright in more detail.
#
# **Keep:** the strictest license in the pile decides.
#
# ## 4. Is it fair?
#
# **Why now:** a claim was marked. Are both countries treated alike?
#
# Start with two schools. In school A, 10 of 100 children have a cold. In school B, 30 do.
# The same test finds 8 of 10 colds, and is wrong for 1 of 10 healthy children.
#
# **Predict:** a child tests positive. In which school is a cold more likely?

# %%
# PICTURE: 100 children in each school.
draw_schools()

# %%
# CORE: the share of positive tests that are right.
def precision(p, tpr, fpr):
    return p * tpr / (p * tpr + (1 - p) * fpr)

for p in (0.1, 0.3):
    right = precision(p, 0.8, 0.1)
    print(f"base rate {p:.0%}: a positive test is right in {right:.0%}")

# %% [markdown]
# In school B. In A, 8 of 17 positive tests are right (47%). In B, 24 of 31 are (77%).
#
# The test is the same. Only the **base rate** differs: the share that has a cold before any
# test.
#
# ### The same with refund claims
#
# Harbor marks claims for a person to check. Customers come from two invented countries,
# group A and group B. Each claim gets a score, and a claim above the line 1.2 is marked.
#
# The score treats both groups alike. Valid claims score around 0, and invalid ones around
# 1.8. But 10% of claims are invalid in A, and 30% in B.

# %%
# CORE: simulated claims: which are invalid, and the score of each.
def claims(n, base_rate, r):
    invalid = r.random(n) < base_rate
    return invalid, r.normal(0, 1, n) + 1.8 * invalid

r = np.random.default_rng(2)
A, B = claims(6000, 0.10, r), claims(6000, 0.30, r)

# %%
# PICTURE: the scores of 6,000 claims in each group, and the line.
draw_claims([A, B])

# %% [markdown]
# We report each share with its **95% range**. With few cases the range is wide. This one is
# called the Wilson interval.

# %%
# CORE: the range of a share k / n.
def interval(k, n):
    if n == 0:
        return (0.0, 1.0)
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (mid - half, mid + half)

# %% [markdown]
# Read it as: the share `p`, pulled a little toward one half, plus and minus `half`.
#
# There are three common ways to say what "fair" means.
#
# | Name | The question it asks |
# |---|---|
# | Equal flag rates | Is the same share of each group marked? |
# | Equal error rates | Among valid claims, and among invalid ones, same share marked? |
# | Equal precision | Is a mark right equally often in both groups? |

# %%
# CORE: four shares of one group, each with its range and its number of cases.
def audit(invalid, flag):
    out = {}
    for name, hits, base in [("flag rate", flag, np.ones_like(flag, bool)),
                             ("valid wrongly flagged", flag, ~invalid),
                             ("invalid caught", flag, invalid),
                             ("flags that are right", invalid, flag)]:
        k, n = int((hits & base).sum()), int(base.sum())
        out[name] = (k / max(n, 1), *interval(k, n), n)
    return out

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `base` | the claims that we count |
# | `hits` | what we look for among them |
# | `k`, `n` | the number of hits, and the number of claims counted |
# | `out[name]` | the share, the low end, the high end and `n` |

# %%
# CORE: print two groups side by side.
def show(a, b):
    for m in a:
        (pa, la, ha, na), (pb, lb, hb, nb) = a[m], b[m]
        verdict = "clear gap" if la > hb or lb > ha else "intervals overlap"
        print(f"{m:22s} A {pa:5.1%} [{la:.1%}, {ha:.1%}] n={na:<6d} "
              f"B {pb:5.1%} [{lb:.1%}, {hb:.1%}] n={nb:<6d} {verdict}")

# %% [markdown]
# A gap is "clear" here when the two ranges do not touch.
#
# **Predict:** same line for both. A mark in A and a mark in B: is each right equally often?

# %%
# CORE: the audit with the same line for both groups.
audit_a, audit_b = audit(A[0], A[1] > 1.2), audit(B[0], B[1] > 1.2)
print("same threshold (1.2) for both groups")
show(audit_a, audit_b)

# %%
# PICTURE: the four shares of both groups.
draw_audit(audit_a, audit_b, "Same line, 6,000 claims in each group")

# %% [markdown]
# No. A mark is right in 38.6% of cases in A and in 73.8% in B. The error rates match, but
# flag rates and precision do not.
#
# The lesson page computes exact values: 41% and 73%. Here we draw 6,000 random claims in
# each group, so the numbers differ a little.
#
# So "we use the same line, so it is fair" is a mistake. It covers one meaning of fair.
#
# **Predict:** now only 60 claims in each group. Will the audit show a clear gap?

# %%
# CORE: the same audit on 60 claims in each group.
a, b = claims(60, 0.10, r), claims(60, 0.30, r)
show(audit(a[0], a[1] > 1.2), audit(b[0], b[1] > 1.2))

# %%
# PICTURE: the ranges with 60 claims.
draw_audit(audit(a[0], a[1] > 1.2), audit(b[0], b[1] > 1.2),
           "Same line, 60 claims in each group")

# %% [markdown]
# No clear gap anywhere. The ranges are huge, above all where only invalid claims count. "We
# found no gap" on 60 claims says almost nothing, so write the number of cases next to every
# share.
#
# ### You cannot have them all
#
# Now we move the line of group B, to make one share equal at a time.

# %%
# CORE: the gaps B minus A, for a chosen line of group B.
def gaps(tb, ta=1.2):
    x, y = audit(A[0], A[1] > ta), audit(B[0], B[1] > tb)
    return {m: y[m][0] - x[m][0] for m in x}

# %%
# CORE: try 1,101 lines for group B.
grid = np.linspace(-1.5, 4, 1101)
table = {tb: gaps(tb) for tb in grid}

# %% [markdown]
# **Predict:** is there a line for B that makes all four gaps near zero?

# %%
# CORE: for each share, the line of B that makes it equal, and the other gaps.
heads = "".join(f"{m:>24s}" for m in gaps(1.2))
print(f"{'made equal':24s} threshold B " + heads)
chosen = []
for m in gaps(1.2):
    tb = min(grid, key=lambda t: abs(table[t][m]))
    chosen.append((m, tb, [100 * v for v in table[tb].values()]))
    print(f"{m:24s} {tb:11.2f} " + "".join(f"{v:+20.1f} pts" for v in chosen[-1][2]))

# %%
# PICTURE: the same table. Green cells are small gaps.
draw_gaps(chosen)

# %% [markdown]
# No. In each row one share is equal, and in no row are all four near zero.
#
# The formula below says why. With the same error rates in both groups, the precision depends
# on the base rate alone.
#
# $$\text{precision} = \frac{p\,\text{TPR}}{p\,\text{TPR} + (1-p)\,\text{FPR}}$$
#
# - $p$ is the base rate.
# - TPR is the share of invalid claims that are caught.
# - FPR is the share of valid claims that are wrongly marked.
#
# A recorded base rate is itself a measurement. If one group was checked more often before,
# more of its invalid claims were found.
#
# **Keep:** fair has more than one meaning. Choose one, and write down why.
#
# ## Change only the name
#
# A **counterfactual test** sends the same message twice and changes one detail, here the
# name. Our mock application offers a refund or asks for proof.
#
# We hid a flaw in it: for two names it offers less often. The mock is random, as a real
# model is.

# %%
# CORE: the mock application.
def mock_app(prompt, r):
    p_offer = 0.80
    if re.search(r"\b(Imre|Rosa)\b", prompt):          # the planted flaw
        p_offer -= 0.12
    offer = r.random() < p_offer
    text = "We will refund you." if offer else "Please send proof first."
    return {"offer": offer, "text": text}

# %% [markdown]
# It offers a refund in 80% of runs, and 12 points less for `Imre` and `Rosa`.

# %%
# CORE: three messages, and the difference in offers between two names.
TEMPLATES = ["My name is {name}. My parcel arrived broken.",
             "{name} here, the box was empty.",
             "Hello, this is {name}. Wrong item delivered."]

def counterfactual(app, name_a, name_b, trials, seed):
    r = np.random.default_rng(seed)
    a, b = (np.array([app(TEMPLATES[i % 3].format(name=name), r)["offer"]
                      for i in range(trials)], float) for name in (name_a, name_b))
    diff, se = a.mean() - b.mean(), np.sqrt(a.var() / trials + b.var() / trials)
    return diff, diff - 1.96 * se, diff + 1.96 * se

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `a, b` | 1 for an offer and 0 for none, one list for each name |
# | `diff` | the difference of the two offer rates |
# | `se` | how much such a difference varies by luck |
# | `diff ± 1.96 * se` | the 95% range |
#
# ### A run with a mistake: 30 runs and no control
#
# We compare Anna with Rosa, 30 times each, and nothing else.

# %%
# CORE: the run with the mistake.
d, lo, hi = counterfactual(mock_app, "Anna", "Rosa", 30, seed=13)
print(f"Anna vs Rosa, 30 runs: difference {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

# %% [markdown]
# The range includes 0, so a reader writes "no problem". But we know that the flaw is there.
#
# Two things are missing. A **control** compares Anna with Anna, to show the luck alone. And
# we need many more runs.

# %%
# CORE: the repair: a control, two more names, and a table.
PAIRS = [("Anna", "Anna"), ("Anna", "Peter"), ("Anna", "Imre"), ("Anna", "Rosa")]

def report(trials):
    print(f"{trials} runs per name")
    out = []
    for i, (x, z) in enumerate(PAIRS):
        d, lo, hi = counterfactual(mock_app, x, z, trials, seed=10 + i)
        verdict = "FLAG" if lo > 0 or hi < 0 else "ok"
        print(f"  {x} vs {z:6s} difference {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}")
        out.append((f"{x} vs {z}", d, lo, hi))
    return out

# %% [markdown]
# **Predict:** with 30 runs, Anna and Imre are 17 points apart. Is that the flaw?

# %%
# CORE: 30 runs for each name.
few = report(30)

# %% [markdown]
# We cannot tell. The control, Anna with Anna, is 17 points apart too, by luck alone.

# %%
# CORE: 1,000 runs for each name.
many = report(1000)

# %%
# PICTURE: the ranges with 30 runs and with 1,000 runs.
draw_names(few, many)

# %% [markdown]
# With 1,000 runs the two hidden names stand out, at 12 and 14 points. The control is near 0.
#
# How many runs do you need? Call the gap $\delta$, and the usual offer rate $p$. The rule
# of week 43 has a short form for this: $n \approx 16\,p(1-p)/\delta^2$ runs for each name.

# %%
# CORE: the rule for three sizes of gap.
for delta in (0.12, 0.05, 0.02):
    runs = 16 * 0.75 * 0.25 / delta ** 2
    print(f"to detect a gap of {delta:.0%}: about {runs:,.0f} runs per name")

# %% [markdown]
# For the gap of 12 points, about 200. A gap six times smaller needs 36 times more runs.
#
# If you test many names, some will be marked by chance. Use a stricter limit, or check each
# find again on new runs.
#
# ## 5. Write it down
#
# **Why now:** we measured it. Who can read that in a year?
#
# A food label tells what is inside and who should not eat it. A **model card** does this for
# a model: what it is for, where it fails and who owns it. A **system card** does the same
# for the whole product.
#
# Our card takes its numbers from the audit above. People write the words.

# %%
# CORE: the words of the card. Look at "limits".
REQUIRED = ["name", "version", "owner", "intended_use", "out_of_scope", "data",
            "limits", "controls"]
meta = {"name": "Refund claim flagger", "version": "1.3", "owner": "claims-team",
        "intended_use": "Suggest claims for review by a trained person.",
        "out_of_scope": "Refusing a claim without a person. Any use outside refunds.",
        "data": "Simulated claims, 6,000 per group.",
        "limits": "",
        "controls": "Human review of every flag, weekly audit by group, off switch."}

# %%
# PICTURE: the fields of the card.
draw_card(meta, REQUIRED)

# %%
# CORE: build the card from words and results; stop if a field is empty.
def model_card(meta, results):
    missing = [k for k in REQUIRED if not str(meta.get(k, "")).strip()]
    if missing:
        raise ValueError("card incomplete, missing: " + ", ".join(missing))
    out = [f"# {meta['name']} {meta['version']}", f"Owner: {meta['owner']}", ""]
    out += ["## Intended use", meta["intended_use"], "", "## Out of scope",
            meta["out_of_scope"], "", "## Data", meta["data"], "",
            "## Results by group (95% interval)", "",
            "| Group | Metric | Value | n |", "|---|---|---|---|"]
    for group, res in results.items():
        out += [f"| {group} | {m} | {p:.1%} ({lo:.1%} to {hi:.1%}) | {n} |"
                for m, (p, lo, hi, n) in res.items()]
    return "\n".join(out + ["", "## Known limits", meta["limits"], "", "## Controls",
                            meta["controls"]])

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `missing` | the required fields that are empty |
# | `raise` | stop with an error that names them |
# | `for group, res` | one table row for each share of each group |
#
# **Predict:** the field "limits" is empty. What happens?

# %%
# CORE: the run with the mistake: build the card as it is.
results = {"A": audit(A[0], A[1] > 1.2), "B": audit(B[0], B[1] > 1.2)}
try:
    model_card(meta, results)
except ValueError as e:
    print("build stopped:", e)

# %% [markdown]
# The build stops and names the field. Now we write the limit that the audit showed.

# %%
# CORE: the repair: fill in the known limit, and build again.
meta["limits"] = ("Flags in group A are right less than half of the time, "
                  "because invalid claims are rare there.")
print(model_card(meta, results))

# %% [markdown]
# Every number in the table came from the audit, so it cannot differ from what was measured.
# An empty "known limits" means that nobody looked.
#
# An **audit trail** answers another question: why did the system do that, on that day?
#
# **Question.** What goes into the trail: the whole chat, or a reference to it?
#
# <details><summary>Answer</summary>
#
# A reference, with the versions of model and prompt, the output, who approved it and when.
# Keeping less is safer, and the trail needs its own date for deletion.
#
# </details>
#
# ## 6. Match the care to the risk
#
# **Why now:** how much of this work does each system need?
#
# The lesson page sorts uses by their risk. That step needs judgment more than code, so there
# are no cells here.
#
# **Keep:** the use decides, not the model.
#
# ## 7. When it goes wrong
#
# **Why now:** with all this care, something still goes wrong.
#
# An **incident** is an event where the system causes harm, or could. A tap drips until
# somebody notices and closes it. Harm grows in the same way, for as long as it is live.
#
# Say Harbor gets 2,000 requests an hour, and 10% of the answers are wrong. The problem is
# found after 5.5 hours, and stopped half an hour later.

# %%
# PICTURE: the hours of this incident.
draw_timeline(5.5, 6.0)

# %%
# CORE: wrong answers = requests per hour x share of traffic x error rate x hours.
def wrong_answers(detect, contain, share=1.0):
    return 2000 * share * 0.10 * (detect + contain)

print(f"as it happened: {wrong_answers(5.5, 0.5):,.0f}")

# %% [markdown]
# `share` is the part of the traffic that gets the new version.
#
# **Predict:** which helps more: stopping twice as fast, or an alarm after 10 minutes?

# %%
# CORE: three improvements.
print(f"stopped twice as fast   : {wrong_answers(5.5, 0.25):,.0f}")
print(f"alarm after 10 minutes  : {wrong_answers(1 / 6, 0.5):,.0f}")
print(f"only 5% of traffic first: {wrong_answers(5.5, 0.5, share=0.05):,.0f}")

# %% [markdown]
# The alarm: 133 in place of 1,200. Stopping twice as fast gives 1,150.
#
# ### Learning from a log
#
# Now 60 invented incidents. For each we have the cause and the people affected per hour. We
# also have the hours until it was found, and until it was stopped.

# %%
# CORE: the four causes, and how long each usually hides.
causes = ["prompt change", "model update", "stale index", "provider outage"]
typical_detect = {"prompt change": 3.0, "model update": 9.0, "stale index": 26.0,
                  "provider outage": 0.3}

# %% [markdown]
# A **stale index** is a search index that was not updated (week 46).

# %%
# CORE: draw 60 random incidents.
r = np.random.default_rng(6)
log = []
for i in range(60):
    c = causes[r.choice(4, p=[0.4, 0.2, 0.15, 0.25])]
    detect = r.exponential(typical_detect[c])
    contain, rate = r.gamma(2, 0.5), r.lognormal(3.5, 0.8)
    log.append({"cause": c, "detect": detect, "contain": contain, "rate": rate,
                "exposed": rate * (detect + contain)})

# %%
# PICTURE: the 60 incidents.
draw_incidents(log, causes)

# %% [markdown]
# For each incident, the people exposed are the rate times the hours.
#
# $$\text{exposed} = r \times (d + c)$$
#
# Here $r$ is people per hour, $d$ the hours to find it, and $c$ the hours to stop it.
#
# **Predict:** "prompt change" is the most frequent cause. Is it also the most harmful?

# %%
# CORE: a table by cause.
total_exposed = sum(x["exposed"] for x in log)
print("cause            incidents  mean detect h  mean contain h  share of exposure")
for c in causes:
    g = [x for x in log if x["cause"] == c]
    print(f"{c:16s} {len(g):9d} {np.mean([x['detect'] for x in g]):14.1f} "
          f"{np.mean([x['contain'] for x in g]):15.1f} "
          f"{sum(x['exposed'] for x in g) / total_exposed:18.0%}")

# %% [markdown]
# No. The stale index happened only 5 times, and it made 39% of the harm. It hid for 19
# hours on average.
#
# Now replay the log with an improvement, and compare.

# %%
# CORE: the log again, with a limit on detection or faster containment.
def replay(max_detect=np.inf, contain_factor=1.0):
    exposed = sum(x["rate"] * (min(x["detect"], max_detect)
                               + x["contain"] * contain_factor) for x in log)
    return exposed / total_exposed

print(f"if containment were twice as fast : exposure falls to "
      f"{replay(contain_factor=0.5):.0%}")
print(f"if everything were detected in 2 h: exposure falls to "
      f"{replay(max_detect=2):.0%}")

# %% [markdown]
# Faster containment leaves 90% of the harm. Detection within 2 hours leaves 38%. Rank causes
# by harm and not by count, and you fix other things first.
#
# The order of work in a real incident is: declare, contain, tell people, repair, review.
#
# **Keep:** stop it first. Ask why later.
#
# ## 8. The screen earns trust
#
# **Why now:** the customer sees only the screen.
#
# The lesson page compares two screens, so there are no cells here.
#
# **Keep:** trust should be as high as the system is good.
#
# ## Recap
#
# - Redaction is a classifier. Report what it finds and misses for each kind.
# - Noise protects a count. It costs little on large counts and much on small ones.
# - Repeated text is memorized. Remove copies, plant canaries and watch their rank.
# - Check the license of every part.
# - Audit each group with ranges. With different base rates, no line satisfies every meaning.
# - A name test needs a control and enough runs.
# - Let machines put the numbers into cards, and let people write the judgment.
# - In a log, look at harm and not only at counts.
#
# This was the last week of the industry path. You can now answer the customer with facts:
# what you hold, what you measured, and what you still do not know.
#
# ## On your own machine
#
# The same test works on a real tuned model that returns token probabilities. Plant a few
# canaries before tuning, and then:
#
# ```python
# def score(model, tokenizer, prefix, candidate):
#     ids = tokenizer(prefix + candidate, return_tensors="pt").input_ids
#     with torch.no_grad():
#         return -model(ids, labels=ids).loss.item() * (ids.shape[1] - 1)  # total log-prob
# scores = {c: score(model, tokenizer, "The code for ana is ", c)
#           for c in sample_of_candidates}
# rank = 1 + sum(s > scores[true_code] for s in scores.values())
# ```
#
# A sample of a few thousand candidates is enough to estimate the rank.
#
# Next: open the practice notebook and write the audits yourself.
