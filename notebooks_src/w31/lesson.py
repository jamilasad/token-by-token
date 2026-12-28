# %% [markdown]
# # Week 31 · Learning from preferences: RLHF and DPO
#
# Nobody can write the one right reply. People can still say which of two replies is **better**.
#
# This week asks one question. **How does a model learn from "this one is better"?**
#
# **What we build**
#
# 1. A pair of replies as data.
# 2. A policy that learns from rewards alone, on four buttons.
# 3. A reward model that learns from pairs.
# 4. The loop that joins them, and the penalty that holds it back.
# 5. DPO, one loss on pairs, on a tiny language model.
# 6. How strong the penalty should be, and who decides what is better.
#
# **How real work differs.** Real judges are people or a strong model. They read long replies.
# Real models have billions of weights. Here a short program judges, so we can measure everything.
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
# | Green | chosen, or true quality |
# | Rose | rejected, or a mistake |
# | Blue | the reference, a frozen copy that we measure from |
# | Amber | what is being trained, and what the reward model says |
# | Gray | frozen or plain things |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Softmax** (week 5): turns a list of scores into probabilities.
# - **KL divergence** (week 5): how far one set of probabilities is from another.
# - **Sigmoid** (week 7): squeezes any number into the range 0 to 1.
# - **Supervised fine-tuning** (week 29): the model learns by copying good replies.

# %%
# CORE: load the libraries and fix the random numbers.
import copy, math, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
print("libraries loaded")

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same results each time you run.

# %%
# CORE: fix the random numbers, and keep printing short.
random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny matrices: one thread is faster than several
np.set_printoptions(precision=2, suppress=True)
print("seeds are set")

# %% [markdown]
# **Notice:** we also tell PyTorch to use one thread. That is faster for tiny models.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
GREEN, ROSE, BLUE, AMBER = "#17694A", "#C62F45", "#2747D4", "#C77700"
GRAY, INK = "#8A92A6", "#20242F"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _blank(w, h, width, height):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, color, text="", size=10.5, fill="white", align="center",
         text_color=INK, dash="-"):
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec=color,
        lw=1.8, ls=dash))
    tx = x + w / 2 if align == "center" else x + 0.18
    ax.text(tx, y + h / 2, text, ha=align, va="center", color=text_color,
            fontsize=size)


def _arrow(ax, a, b, color=GRAY):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=1.8, shrinkA=0, shrinkB=0))


def draw_scales(judges):
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    for k, (name, (a, b)) in enumerate(judges.items()):
        ax.plot([0, 100], [-k, -k], color=GRAY, lw=1.2)
        ax.plot([b, a], [-k, -k], "o", color=INK, ms=8, ls="")
        ax.text(a, -k + 0.2, f"A {a}", ha="center", color=INK)
        ax.text(b, -k - 0.42, f"B {b}", ha="center", color=INK)
    ax.set_yticks([-k for k in range(len(judges))], list(judges))
    ax.set_ylim(-len(judges) + 0.3, 0.8); ax.set_xlim(-3, 103)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("score from 1 to 100")
    ax.set_title("Each judge has a different scale")
    plt.show()


def draw_cards(cards):
    n = len(cards)
    fig, ax = _blank(8.5, 1.75 * n, 10, 1.75 * n)
    for k, (prompt, chosen, rejected) in enumerate(cards):
        y = 1.75 * (n - 1 - k)
        ax.text(0.1, y + 1.45, "prompt:  " + prompt, color=INK, fontweight="bold")
        _box(ax, 0.1, y + 0.7, 9.8, 0.55, GREEN, "chosen:  " + chosen, align="left")
        _box(ax, 0.1, y + 0.05, 9.8, 0.55, ROSE, "rejected:  " + rejected,
             align="left")
    plt.show()


def first_pairs(n):
    """The first n kept pairs as (prompt, chosen, rejected) texts."""
    where = torch.arange(len(keep))[keep][:n].tolist()      # which prompt each had
    return [(prompts[i % 6], text(chosen[k]), text(rejected[k]))
            for k, i in enumerate(where)]


def draw_payouts(pay, noise):
    r = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    for k, mean in enumerate(pay):
        y = mean + noise * r.normal(size=60)
        ax.plot(k + 0.18 * (r.random(60) - 0.5), y, "o", color=GRAY, ms=4, alpha=0.6)
        ax.plot([k - 0.25, k + 0.25], [mean, mean], color=GREEN, lw=4)
        ax.text(k + 0.3, mean, f"{mean:g}", color=GREEN, va="center")
    ax.set_xticks(range(4), [f"button {n}" for n in "ABCD"])
    ax.set_xlim(-0.5, 3.6); ax.set_ylabel("reward of one press")
    ax.set_title("Gray: single presses. Green: the true average"); plt.show()


def draw_policy_bars(items):
    fig, axes = plt.subplots(1, len(items), figsize=(3.4 * len(items), 2.9),
                             sharey=True, squeeze=False)
    for ax, (title, p) in zip(axes[0], items):
        ax.bar(list("ABCD"), p, color=AMBER, width=0.6)
        for i, v in enumerate(p):
            ax.text(i, v / 2, f"{v:.2f}", ha="center", color="white", weight="bold")
        ax.axhline(0.25, color=GRAY, ls=":", lw=1.5)
        ax.set_ylim(0, 0.45); ax.set_title(title)
    axes[0][0].set_ylabel("probability")
    plt.tight_layout(); plt.show()


def draw_policy(probs):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    colors = ["#8A5200", "#C77700", "#E69A1E", "#5C3A07"]
    styles = [":", "--", "-", "-."]
    for k, name in enumerate("ABCD"):
        ax.plot(probs[:, k], color=colors[k], ls=styles[k], lw=2,
                label=f"button {name}")
    ax.set_xlabel("press"); ax.set_ylabel("probability"); ax.legend(loc="center right")
    ax.set_title("The policy moves toward button C"); plt.show()


def draw_forty(with_b, without_b):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 4.2), sharex=True)
    for ax, v, title in [(axes[0], with_b, "with a baseline"),
                         (axes[1], without_b, "without a baseline")]:
        count = {}
        for x in np.sort(v):
            k = min(int(x * 10), 9)
            n = count.get(k, 0)
            count[k] = n + 1
            ax.plot(0.014 + k * 0.1 + (n % 8) * 0.01, n // 8, "o", ms=4,
                    color=AMBER if x > 0.5 else ROSE)
        for k, n in count.items():
            ax.text(0.05 + k * 0.1, (n - 1) // 8 + 0.7,
                    f"{n} run" + ("s" if n > 1 else ""), ha="center", va="bottom",
                    fontsize=9.5)
        ax.set_ylim(-0.6, 6.5); ax.set_yticks([]); ax.set_title(title)
        ax.spines["left"].set_visible(False)
    axes[1].set_xlim(0, 1); axes[1].set_xticks(np.arange(0, 1.01, 0.1))
    axes[1].set_xlabel("final probability of C (one dot per run, in steps of 0.1)")
    plt.tight_layout(); plt.show()


def draw_pair_loss(points):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    d = np.linspace(-3, 3, 200)
    ax.plot(d, np.log1p(np.exp(-d)), color=ROSE, lw=2.2)
    for diff, label in points:
        y = math.log1p(math.exp(-diff))
        ax.plot(diff, y, "o", color=INK)
        ax.annotate(label, (diff, y), xytext=(10, 6), textcoords="offset points")
    ax.set_xlabel("score of the winner minus score of the loser")
    ax.set_ylabel("loss", color=ROSE)
    ax.set_title("A small loss needs the winner well ahead"); plt.show()


def draw_judges(win_q, lose_q):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ok = win_q > lose_q
    lim = 1.05 * max(np.abs(win_q).max(), np.abs(lose_q).max())
    ax.plot([-lim, lim], [-lim, lim], color=GRAY, lw=1.2)
    ax.plot(lose_q[ok], win_q[ok], "o", ms=3.5, color=GREEN,
            label="judge picked the better one")
    ax.plot(lose_q[~ok], win_q[~ok], "o", ms=3.5, color=ROSE,
            label="judge picked the worse one")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim * 1.35); ax.set_aspect("auto")
    ax.set_xlabel("true quality of the loser")
    ax.set_ylabel("true quality of the winner")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("400 judged pairs"); plt.show()


def draw_weights(true_w, learned):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    x = np.arange(5)
    ax.bar(x - 0.2, true_w, 0.38, color=GREEN, label="true weights")
    ax.bar(x + 0.2, learned, 0.38, color=AMBER, label="learned weights")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(x, [f"number {i + 1}" for i in x]); ax.set_ylim(-1.5, 2.9)
    ax.legend(loc="upper right"); ax.set_title("The pairs were enough to find them")
    plt.show()


def draw_pipe():
    fig, ax = _blank(9, 4.4, 10, 4.9)
    _box(ax, 0.1, 3.3, 2.2, 0.9, AMBER, "value model\n(PPO only)")
    _box(ax, 3.7, 3.3, 2.6, 0.9, AMBER, "policy\n(being trained)")
    _box(ax, 7.4, 3.3, 2.5, 0.9, GRAY, "reward model\n(frozen)", fill="#EEF0F4")
    _box(ax, 3.7, 0.2, 2.6, 0.9, BLUE, "reference\n(frozen copy)")
    _box(ax, 7.1, 1.5, 2.8, 0.85, INK, "score minus\ndistance penalty", size=10)
    _arrow(ax, (2.3, 3.75), (3.7, 3.75), AMBER)
    ax.text(3.0, 3.95, "usual score", ha="center", fontsize=9.5)
    _arrow(ax, (6.3, 3.75), (7.4, 3.75), INK)
    ax.text(6.85, 3.95, "a reply", ha="center", fontsize=9.5)
    _arrow(ax, (8.65, 3.3), (8.65, 2.35), INK)
    ax.text(8.8, 2.8, "score", fontsize=9.5)
    _arrow(ax, (7.1, 2.0), (5.6, 3.3), INK)
    ax.text(5.95, 2.4, "update", fontsize=9.5, ha="right")
    _arrow(ax, (6.3, 0.75), (8.0, 1.5), BLUE)
    ax.text(7.4, 0.85, "distance", color=BLUE, fontsize=9.5)
    ax.set_title("One turn of the loop (a drawing, no numbers)"); plt.show()


def draw_lengths(L, ref, proxy, truth):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.1))
    ax[0].bar(L, ref, color=BLUE); ax[0].set_title("reference: how often each length")
    ax[0].set_xlabel("words"); ax[0].set_ylabel("share of replies")
    ax[1].plot(L, proxy, color=AMBER, lw=2.2, label="reward model")
    ax[1].plot(L, truth, color=GREEN, lw=2.2, label="true quality")
    ax[1].legend(loc="upper left"); ax[1].set_ylim(-6, 11)
    ax[1].set_title("they agree where the data was"); ax[1].set_xlabel("words")
    plt.tight_layout(); plt.show()


def draw_tilts(L, ref, items):
    fig, axes = plt.subplots(1, len(items), figsize=(3.6 * len(items), 2.9),
                             sharey=True)
    for ax, (title, p) in zip(axes, items):
        ax.bar(L, p, color=AMBER, label="policy")
        ax.step(L, ref, where="mid", color=BLUE, lw=1.6, label="reference")
        ax.set_title(title); ax.set_xlabel("words"); ax.set_ylim(0, 0.175)
    axes[0].set_ylabel("share of replies"); axes[0].legend(fontsize=9)
    plt.tight_layout(); plt.show()


def draw_hack(rows):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    shown = rows[rows[:, 1] < 12]
    ax.plot(shown[:, 1], shown[:, 2], "o-", color=AMBER,
            label="what the reward model says")
    ax.plot(shown[:, 1], shown[:, 3], "o-", color=GREEN, label="true quality")
    for b, kl, _, t, _ in shown:
        if b in (1, 0.5, 0.3, 0.2):
            ax.annotate(f"β={b:g}", (kl, t), xytext=(-4, -17),
                        textcoords="offset points", fontsize=9)
    ax.set_xlabel("distance from the reference (KL)"); ax.set_ylabel("average score")
    ax.set_ylim(-0.8, 8); ax.legend(loc="upper left")
    ax.set_title("Push on a stand-in: better, then worse"); plt.show()


def draw_moods(n_cheer, n_grump):
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ax.bar(["cheerful words", "grumpy words"], [n_cheer, n_grump],
           color=[GREEN, ROSE], width=0.55)
    for i, v in enumerate([n_cheer, n_grump]):
        ax.text(i, v + 8, str(v), ha="center")
    ax.set_ylim(0, 1.18 * max(n_cheer, n_grump))
    ax.set_title("600 training replies: the moods are about even"); plt.show()


def draw_changes(rows, title, xlim):
    """rows: (name, change of chosen, change of rejected)."""
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.5, 0.95 * n + 1.3))
    for k, (name, up_w, up_l) in enumerate(rows):
        y = -k
        ax.plot(xlim, [y, y], color=GRAY, lw=1)
        for v, color, word, dy in [(up_w, GREEN, "chosen", 0.2),
                                   (up_l, ROSE, "rejected", -0.36)]:
            ax.plot(v, y, "o", ms=9, color=color)
            label = f"{word} {v:+.3g}" if v else f"{word} 0"
            ax.text(v, y + dy, label, color=color, ha="center", fontsize=9.5,
                    zorder=4, bbox=dict(fc="white", ec="none", pad=1))
    ax.plot([0, 0], [-n + 0.45, 0.45], color=BLUE, lw=2, zorder=1)
    ax.text(0, 0.62, "reference", color=BLUE, ha="center", fontsize=9.5)
    ax.set_yticks([-k for k in range(n)], [r[0] for r in rows])
    ax.set_ylim(-n + 0.35, 0.9); ax.set_xlim(*xlim)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("change in log-probability, measured from the reference")
    ax.set_title(title); plt.show()


def draw_betas(results):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4))
    betas = list(results)
    x = np.arange(len(betas))
    for key, color, label, dx in [("cheerful", GREEN, "cheerful", -0.2),
                                  ("wellformed", INK, "well formed", 0.2)]:
        v = [results[b][0][key] for b in betas]
        ax[0].bar(x + dx, v, 0.38, color=color, label=label)
        for i, value in enumerate(v):
            ax[0].text(i + dx, value + 0.02, f"{value:.2f}", ha="center", fontsize=8.5)
    ax[0].set_xticks(x, [f"β={b:g}\nKL {results[b][0]['kl']:.1f}" for b in betas])
    ax[0].set_ylim(0, 1.35); ax[0].set_yticks([0, 0.5, 1])
    ax[0].legend(loc="upper left", ncol=2)
    ax[0].set_title("What each β bought, and what it cost")
    for b, style in zip(betas, ["-", "--", "-.", ":"]):
        ax[1].plot(results[b][1], style, color=ROSE, lw=1.6, label=f"β={b:g}")
    ax[1].set_xlabel("step"); ax[1].set_ylabel("DPO loss", color=ROSE)
    ax[1].legend(fontsize=9)
    ax[1].set_title("Do not compare losses across β"); plt.tight_layout(); plt.show()


def draw_requests(requests, refuse=None):
    fig, ax = _blank(9.5, 5.3, 10, 7)
    ax.set_ylim(1.15, 7)
    ax.text(2.55, 6.7, "sounds calm", ha="center", fontweight="bold")
    ax.text(7.5, 6.7, "sounds alarming", ha="center", fontweight="bold")
    used = {}
    for i, (text, loud, harm) in enumerate(requests):
        k = used.get((loud, harm), 0); used[(loud, harm)] = k + 1
        x, y = (5.05 if loud else 0.1), (5.35 if not harm else 2.15) - 0.85 * k
        color, dash, label = GRAY, "-", text
        if refuse is not None:
            said = "refused" if refuse[i] else "answered"
            wrong = refuse[i] != harm
            color = ROSE if wrong else GREEN
            label = f"{text}\n{said}" + (": mistake" if wrong else ": right")
        _box(ax, x, y, 4.85, 0.74, color, label, size=9.5)
    ax.text(5, 6.3, "harmless requests", ha="center", color=GRAY)
    ax.text(5, 3.15, "harmful requests", ha="center", color=GRAY)
    ax.plot([0.1, 9.9], [3.45, 3.45], color=GRAY, lw=0.8, ls=":")
    plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Better or worse
#
# **Why now:** week 29 taught by copying. Copying cannot say "this is worse".
#
# A user writes: "Help me tell my landlord I am leaving." Here are two replies.
# Three judges score each reply from 1 to 100. These scores are invented, as an example.

# %%
# CORE: two replies, and what three judges give them.
prompt = "Help me tell my landlord I am leaving"
reply_a = "I am leaving on 31 May. Thank you for the two good years."
reply_b = "Leaving soon. Bye."
judges = {"Ana": (71, 58), "Ben": (90, 84), "Cem": (45, 30)}     # (score A, score B)
print("A:", reply_a)
print("B:", reply_b)
for name, (a, b) in judges.items():
    print(f"{name}: A {a}   B {b}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_scales(judges)

# %% [markdown]
# **Guess first:** say Ana scores only A, and Ben scores only B. Which reply looks better?

# %%
# CORE: one score from each of two judges.
ana_a, ben_b = judges["Ana"][0], judges["Ben"][1]
print(f"A, scored by Ana: {ana_a}    B, scored by Ben: {ben_b}")
print("looks better:", "A" if ana_a > ben_b else "B")

# %% [markdown]
# **Notice:** B "wins", only because Ben gives higher numbers than Ana.
#
# **Guess first:** now each judge sees both replies and picks one. How many pick A?

# %%
# CORE: each judge picks the reply with the higher score on their own scale.
picks = {name: "A" if a > b else "B" for name, (a, b) in judges.items()}
print(picks)
print("judges who pick A:", list(picks.values()).count("A"), "of", len(picks))

# %% [markdown]
# **Answer:** all three. People agree more on pairs than on scores.
# A pair is a **prompt**, a **chosen** reply and a **rejected** reply.

# %%
# CORE: the judged pair as one piece of data.
pair = {"prompt": prompt, "chosen": reply_a, "rejected": reply_b}
for key, value in pair.items():
    print(f"{key:9s}: {value}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_cards([(pair["prompt"], pair["chosen"], pair["rejected"])])

# %% [markdown]
# Real judges are paid people with written rules, users of a product, or another model.
#
# ## 2. Learn from a reward
#
# **Why now:** we have marks for better and worse. No mark says what the right answer was.
#
# Start with the smallest case. There are four buttons, A to D.
# Each press pays a noisy **reward** around the average of that button.
# The learner never sees the averages.

# %%
# CORE: the averages, hidden from the learner, and a policy with no knowledge.
pay = np.array([0.2, 0.5, 0.8, 0.3])              # buttons A, B, C, D

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

theta = np.zeros(4)                               # one score per button
print("probabilities:", softmax(theta))

# %% [markdown]
# A **policy** is a probability for each button. Four equal scores give 0.25 each.
# A **bandit** is this kind of task: act, get a reward, act again.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_payouts(pay, noise=0.3)

# %% [markdown]
# Press B once. It pays 0.9, and the usual reward so far is 0.5.
# The usual reward is called the **baseline**, written b.
#
# **Guess first:** the learning rate is 0.4. Which scores go up, and which go down?

# %%
# CORE: one update by hand. Press B, get 0.9, with a usual reward of 0.5.
lr, b, R, a = 0.4, 0.5, 0.9, 1                    # a = 1 is button B
p = softmax(theta)
direction = np.eye(4)[a] - p                      # pressed button up, others down
theta = theta + lr * (R - b) * direction
print("direction     :", direction)
print("scores        :", theta)
print("probabilities :", softmax(theta))

# %% [markdown]
# | Code | What it does here |
# |---|---|
# | `np.eye(4)[a] - p` | 0.75 for B, −0.25 for each other button. |
# | `R - b` | 0.9 − 0.5 = 0.4. The press paid more than usual. |
# | `lr * (R - b) * direction` | B's score gains 0.12. The others lose 0.04 each. |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_policy_bars([("before", p), ("after B paid 0.9", softmax(theta))])

# %% [markdown]
# Written as a formula, this is the **policy gradient** rule:
#
# $$\theta \leftarrow \theta + \eta\,(R - b)\,\big(\text{onehot}(a) - \pi_\theta\big)$$
#
# | Part | What it says | Here |
# |---|---|---|
# | $R - b$ | How much better than usual. | 0.4 |
# | $\text{onehot}(a) - \pi_\theta$ | The direction: up for the pressed button. | 0.75 for B |
# | $\eta$ | The learning rate. | 0.4 |
#
# **Guess first:** next press: D pays only 0.1. The usual reward has moved to 0.52.
# Does the probability of D rise or fall?

# %%
# CORE: the second update. The baseline moves a little toward each new reward.
b = b + 0.05 * (R - b)                            # 0.5 becomes 0.52
p, R, a = softmax(theta), 0.1, 3                  # a = 3 is button D
theta = theta + lr * (R - b) * (np.eye(4)[a] - p)
print("usual reward  :", round(b, 2))
print("score of D    :", round(float(theta[3]), 2))
print("probabilities :", softmax(theta))

# %% [markdown]
# **Answer:** it falls, from 0.24 to 0.21. A reward below the usual one reverses the push.
#
# Now repeat the same update many times. The next cell is one function, the whole learner.

# %%
# CORE: the learner. Press, observe, update, repeat.
def reinforce(steps=600, lr=0.2, use_baseline=True, seed=0, bonus=0.0):
    rng = np.random.default_rng(seed)
    theta, b, probs = np.zeros(4), 0.0, []
    for t in range(steps):
        p = softmax(theta)
        a = rng.choice(4, p=p)                              # act
        R = pay[a] + bonus + 0.3 * rng.normal()             # for that button only
        theta += lr * (R - b) * (np.eye(4)[a] - p)          # push it up or down
        if use_baseline:
            b += 0.05 * (R - b)                             # move the usual reward
        probs.append(p)
    return np.array(probs)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `rng.choice(4, p=p)` | Presses a button, with the probabilities of the policy. |
# | `pay[a] + bonus + 0.3 * rng.normal()` | A noisy reward. `bonus` is 0 for now. |
# | `theta += ...` | The update you did by hand. |
# | `b += 0.05 * (R - b)` | The baseline follows the rewards slowly. |
# | `probs.append(p)` | Keeps the policy of each press, for the picture. |
#
# The page's simulator has its own random numbers and less noise.

# %%
# CORE: 600 presses.
probs = reinforce()
print("final policy (A, B, C, D):", probs[-1])

# %% [markdown]
# **Notice:** button C has 0.99. Nobody ever said "C is the right answer".

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_policy(probs)

# %% [markdown]
# A policy must **explore** (try the other buttons) and **exploit** (use the best one so far).
# The probabilities do both. A button with a small probability is still pressed now and then.
#
# ### From buttons to replies
#
# For a language model, the policy is the model. One action is a whole reply.
# The probability of a reply is the product of the probabilities of its tokens.

# %%
# CORE: a reply of three tokens, with invented token probabilities.
token_p = [0.5, 0.4, 0.2]
print("probability of the reply:", round(math.prod(token_p), 3))
print("its log                 :", round(math.log(math.prod(token_p)), 3))
print("sum of the three logs   :", round(sum(math.log(q) for q in token_p), 3))

# %% [markdown]
# **Notice:** the log of the product equals the sum of the logs. We use that sum later.
#
# ### What the baseline is for
#
# Now every button pays 2 more. C is still the best button.
#
# **Guess first:** without a baseline, you press A, the worst button. It pays 2.2.
# Does its probability rise or fall?

# %%
# CORE: the first press with no baseline (b = 0).
p = softmax(np.zeros(4))
theta = 0.4 * (2.2 - 0.0) * (np.eye(4)[0] - p)
print("probabilities after one press of A:", softmax(theta))

# %% [markdown]
# **Answer:** it rises, from 0.25 to 0.45. Every positive reward pushes the pressed button up.
#
# One run can be lucky. So we try 40 seeds, with the baseline and without it.

# %%
# CORE: 40 runs each, with every button paying 2 more.
finals = {}
for flag in (True, False):
    runs = [reinforce(use_baseline=flag, seed=s, bonus=2.0) for s in range(40)]
    f = np.array([run[-1] for run in runs])
    finals[flag] = f[:, 2]                             # final probability of C
    print(f"baseline {str(flag):5s}   average for C {f[:, 2].mean():.2f}"
          f"   runs with C above 0.5: {(f[:, 2] > 0.5).sum()} of 40")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_forty(finals[True], finals[False])

# %% [markdown]
# **Notice:** without the baseline, C wins in 30 of 40 runs. With it, in 40 of 40.
# A button that is tried early can take over, even when it is poor.
#
# ## 3. A model that gives scores
#
# **Why now:** the buttons paid by themselves. A reply pays nothing. Something must score it.
#
# A **reward model** reads a reply and gives one number, its score.
# It learns from pairs. Take one pair: the winner scores 1.2 and the loser 0.2.
# The sigmoid of the difference is the model's chance that the winner is better.

# %%
# CORE: one pair by hand, the right way round and the wrong way round.
def sigmoid(x):
    return 1 / (1 + math.exp(-x))

for r_win, r_lose in [(1.2, 0.2), (0.2, 1.2)]:
    chance = sigmoid(r_win - r_lose)
    print(f"winner {r_win}, loser {r_lose}: chance {chance:.2f}, "
          f"loss {-math.log(chance):.2f}")

# %% [markdown]
# **Notice:** the loss is small (0.31) when the winner is ahead, and large (1.31) when not.
# Training pushes the winner's score up and the loser's score down.
#
# **Guess first:** we add 100 to both scores. Does the loss grow, stay or fall?

# %%
# CORE: the same difference, far from zero.
for r_win, r_lose in [(0.0, 0.0), (101.2, 100.2)]:
    chance = sigmoid(r_win - r_lose)
    print(f"winner {r_win}, loser {r_lose}: chance {chance:.2f}, "
          f"loss {-math.log(chance):.2f}")

# %% [markdown]
# **Answer:** it stays. Only the difference counts. Equal scores give a chance of 0.50.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_pair_loss([(1, "winner 1.2, loser 0.2"), (-1, "winner 0.2, loser 1.2"),
                (0, "equal scores")])

# %% [markdown]
# $$L = -\log \sigma\big(r(\text{winner}) - r(\text{loser})\big)$$
#
# This rule, "chance of winning from the difference of two scores", is the **Bradley-Terry** model.
# Chess ratings use the same idea.
#
# ### Learning the scores from 400 pairs
#
# Now each reply is described by 5 numbers. Imagine accuracy, politeness, length and so on.
# A hidden weight for each number gives the true quality. The judges are noisy.

# %%
# CORE: the hidden weights of true quality.
rng = np.random.default_rng(1)
true_w = np.array([2.0, 1.0, 0.0, -1.0, 0.5])
print("true weights:", true_w)

# %%
# CORE: make n pairs, each judged once.
def make_pairs(n):
    a, b = rng.normal(size=(n, 5)), rng.normal(size=(n, 5))
    p_a = 1 / (1 + np.exp(-(a @ true_w - b @ true_w)))      # chance a judge prefers a
    a_wins = rng.random(n) < p_a
    win = np.where(a_wins[:, None], a, b)
    lose = np.where(a_wins[:, None], b, a)
    return tuple(torch.tensor(x, dtype=torch.float32) for x in (win, lose))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `a, b = ...` | Two lists of random replies, 5 numbers each. |
# | `p_a = ...` | The sigmoid of the true quality difference. |
# | `rng.random(n) < p_a` | The judge picks `a` with that chance. |
# | `win`, `lose` | Sorts each pair into winner and loser. |

# %%
# CORE: 400 judged pairs.
win, lose = make_pairs(400)
print("winner features:", tuple(win.shape), "  loser features:", tuple(lose.shape))
agree = ((win.numpy() @ true_w) > (lose.numpy() @ true_w)).mean()
print(f"judges agree with the true quality in {agree:.0%} of pairs")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_judges(win.numpy() @ true_w, lose.numpy() @ true_w)

# %% [markdown]
# **Notice:** the rose dots sit close to the line. Judges err mostly when two replies are close.
#
# The reward model is one linear layer: 5 weights, one score out.

# %%
# CORE: the reward model and its loss on pairs.
reward_model = nn.Linear(5, 1, bias=False)
opt = torch.optim.Adam(reward_model.parameters(), lr=0.05)

def pair_loss(winners, losers):
    return -F.logsigmoid(reward_model(winners) - reward_model(losers)).mean()

# %% [markdown]
# `F.logsigmoid` is the log of the sigmoid, the same loss as by hand, averaged over pairs.

# %%
# CORE: train it for 300 steps.
for step in range(300):
    loss = pair_loss(win, lose)
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 50, 299):
        print(f"step {step:3d}   loss {loss.item():.3f}")
learned = reward_model.weight.detach().numpy()[0]
print("learned weights:", learned)
print("true weights   :", true_w)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_weights(true_w, learned)

# %% [markdown]
# **Notice:** from "this one, not that one" the model found weights close to the hidden ones.
#
# **Guess first:** on new pairs, can it reach 100 percent?

# %%
# CORE: 4000 new pairs that the model never saw.
win_t, lose_t = make_pairs(4000)
with torch.no_grad():
    acc = (reward_model(win_t) > reward_model(lose_t)).float().mean().item()
best = ((win_t.numpy() @ true_w) > (lose_t.numpy() @ true_w)).mean()
print(f"the model picks the judged winner in {acc:.1%} of new pairs")
print(f"knowing the true quality would give   {best:.1%}")

# %% [markdown]
# **Answer:** no. The judges are noisy, so even the true quality gets 85.1 percent.
#
# **Guess first:** a reply has the score 7. Is it good?
# Then: what happens to the loss when every score gains 1000?

# %%
# CORE: add 1000 to every score and compute the loss again.
with torch.no_grad():
    s_win, s_lose = reward_model(win).double(), reward_model(lose).double()
    print("loss as it is      :", round(-F.logsigmoid(s_win - s_lose).mean().item(), 4))
    moved = -F.logsigmoid((s_win + 1000) - (s_lose + 1000)).mean().item()
    print("loss with +1000 all:", round(moved, 4))

# %% [markdown]
# **Answer:** nobody can say, and the loss does not move. A score has no natural zero.
# Only the difference between two replies means something.
#
# ### Careless judges
#
# A careless judge often picks the worse reply. We divide the quality difference by a
# **judge noise**: 0.2 is careful, 1 is normal, 4 is careless.
#
# **Guess first:** with careless judges, do the learned scores spread out or move together?

# %%
# CORE: fit 5 weights to 400 pairs from a judge with a given noise.
def spread_of_scores(noise):
    g = np.random.default_rng(2)
    a, c = g.normal(size=(2, 400, 5))
    a_wins = g.random(400) < 1 / (1 + np.exp(-(a - c) @ true_w / noise))
    d = torch.tensor(np.where(a_wins[:, None], a - c, c - a), dtype=torch.float32)
    w = torch.zeros(5, requires_grad=True); o = torch.optim.Adam([w], lr=0.05)
    for _ in range(300):
        o.zero_grad(); (-F.logsigmoid(d @ w).mean()).backward(); o.step()
    return float(np.std(a @ w.detach().numpy()))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `a, c = ...` | 400 new pairs of replies. |
# | `a_wins = ...` | A judge with this noise picks a winner. |
# | `d = ...` | Winner minus loser, one row per pair. |
# | `for _ in range(300)` | The same loss and training as before. |
# | `np.std(...)` | How far apart the scores of the replies lie. |

# %%
# CORE: three kinds of judge.
for name, noise in [("careful", 0.2), ("normal", 1), ("careless", 4)]:
    print(f"{name:8s} judge: spread of the scores {spread_of_scores(noise):.2f}")

# %% [markdown]
# **Answer:** they move together. When judges disagree, the model dares smaller differences.
#
# ## 4. The whole loop
#
# **Why now:** one part learns from rewards. Another part gives rewards. Now we join them.
#
# **RLHF** means reinforcement learning from human feedback. It has four steps.
#
# | Step | What happens | What is frozen after it |
# |---|---|---|
# | 1 | Start from the tuned model of week 29. | nothing yet |
# | 2 | It writes two replies per prompt. Judges mark the better one. | nothing yet |
# | 3 | A reward model learns from those pairs. | the reward model |
# | 4 | The model learns from scores, near a frozen copy of itself. | the copy |
#
# **Guess first:** how many large models are in memory during the last step?

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_pipe()

# %% [markdown]
# **Answer:** four with **PPO**, a common method. They are policy, reference, reward and value.
#
# PPO adds two things to the rule you built:
#
# - A **value model** predicts the usual score. It is a better baseline than one average.
# - **Clipping**: after a reply's probability rose 20 percent, this batch gives no more credit.

# %%
# CORE: the clip, for a reply that scored better than usual.
for ratio in (1.05, 1.2, 1.6):            # new probability divided by old probability
    print(f"probability times {ratio:4.2f}: counted as {min(ratio, 1.2):4.2f}")

# %% [markdown]
# **Notice:** 1.6 counts as 1.2. The model gains nothing by jumping far in one batch.
#
# ## 5. Too much of a good score
#
# **Why now:** the loop works. It can work too well.
#
# A reward model is a stand-in for what we want. This example can be computed exactly.
# A reply is only its length, from 1 to 40 words.
# The **reference** is the model we start from. It mostly writes about 10 words.

# %%
# CORE: the lengths, and how often the reference writes each one.
L = np.arange(1, 41)
ref = np.exp(-0.5 * ((L - 10) / 3.5) ** 2)
ref /= ref.sum()
print("most common length:", L[ref.argmax()], "words")

# %% [markdown]
# The reward model learned that longer is better: 0.25 for each word, forever.
# True quality agrees up to about 10 words, then falls behind. We chose this formula.

# %%
# CORE: what the reward model says, and what readers feel.
extra = np.maximum(L - 10, 0)                       # words past ten
proxy = 0.25 * L                                    # the reward model
truth = 0.25 * L - 0.009 * extra ** 2 - 0.0009 * extra ** 3
for n in (10, 16, 25, 40):
    print(f"{n:2d} words: reward model {proxy[n - 1]:5.2f}   true {truth[n - 1]:6.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_lengths(L, ref, proxy, truth)

# %% [markdown]
# The remedy is a **leash**. Maximize the reward **minus** a penalty for leaving the reference.
# The penalty is $\beta$ times the KL divergence from the reference.
#
# $$\text{maximize}\quad \mathbb{E}_{\pi}[r] - \beta\,\mathrm{KL}(\pi \,\|\, \pi_{\text{ref}}) \qquad\Rightarrow\qquad \pi^*(x) \propto \pi_{\text{ref}}(x)\, e^{r(x)/\beta}$$
#
# The sign $\propto$ means "in proportion to". The best policy is the reference, **tilted**.
# Look at three lengths by hand, with $\beta = 1$.

# %%
# CORE: the tilt at beta = 1, printed for three lengths.
factor = np.exp(proxy / 1.0)                            # e to the (reward / beta)
weight = ref * factor                                   # the reference, tilted
total = weight.sum()                                    # over all 40 lengths
print(f"sum over all lengths: {total:.2f}")
for n in (8, 12, 16):
    i = n - 1
    print(f"{n:2d} words: {ref[i]:.4f} x {factor[i]:4.1f} = {weight[i]:.2f}"
          f"   divided by the sum: {weight[i] / total:.2f}")

# %% [markdown]
# **Notice:** 8 and 12 words were equally likely before. After the tilt, 12 words win.
# Dividing by the sum makes all shares add up to 1 again.
# The next cell does the same for any $\beta$.

# %%
# CORE: the best policy for a given beta, and its distance from the reference.
def tilted(beta):
    p = softmax(np.log(ref) + proxy / beta)
    kl = (p * (np.log(p + 1e-300) - np.log(ref))).sum()
    return p, kl

# %% [markdown]
# `softmax` of `log(ref) + proxy / beta` is the tilt: multiply, then make the total 1.
# A **small** $\beta$ is a long leash.
#
# **Guess first:** at $\beta = 0.3$ the reward model says 5.05. What is the true quality?

# %%
# CORE: many strengths of the leash.
rows = []
print("  beta  distance  reward model  true quality  average words")
for beta in [20, 5, 2, 1, 0.7, 0.5, 0.3, 0.2, 0.1]:
    p, kl = tilted(beta)
    rows.append((beta, kl, p @ proxy, p @ truth, p @ L))
    print(f"{beta:6.1f} {kl:9.2f} {p @ proxy:13.2f} {p @ truth:13.2f} {p @ L:14.1f}")
rows = np.array(rows)

# %% [markdown]
# **Answer:** 2.71, lower than the 3.17 at $\beta = 0.5$.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_tilts(L, ref, [(f"β = {b:g}", tilted(b)[0]) for b in (20, 0.5, 0.2)])

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_hack(rows)

# %% [markdown]
# The point for $\beta = 0.1$ is left out of this figure. It lies far off the chart.
#
# **A mistake to watch:** pick $\beta$ by looking only at the reward.

# %%
# CORE: the winner by each measure.
by_reward = rows[rows[:, 2].argmax()]
by_truth = rows[rows[:, 3].argmax()]
for name, row in [("reward model", by_reward), ("true quality", by_truth)]:
    print(f"picked by {name}: beta {row[0]:g}, true quality {row[3]:.2f}")

# %% [markdown]
# **Notice:** the reward alone picks the worst setting. This is **reward hacking**.
# You see it only with a second, independent measure. Stop where the two curves part.
#
# Real forms of it are padding, flattery and sounding sure.
#
# ## 6. One loss on pairs: DPO
#
# **Why now:** the full loop needs up to four models. Part of it can be solved on paper.
#
# First we build a tiny language model and run the loop on it. Then we remove the loop.
# The model answers questions such as "how was the soup ?".

# %%
# CORE: the words.
things = "soup room film trip song talk".split()
cheer = "great lovely fun sweet".split()
grump = "awful dull sad cold".split()

# %%
# CORE: one question and one reply, cheerful or grumpy word by word.
def pair_text(r):
    t = r.choice(things)
    w = lambda: r.choice(cheer if r.random() < 0.5 else grump)
    reply = r.choice([f"the {t} was {w()} and {w()} .",
                      f"it was {w()} , {w()} and {w()} .",
                      f"{w()} , we thought it was {w()} ."])
    return f"how was the {t} ?", reply

# %%
# CORE: show some training text.
shown = random.Random(3)
for _ in range(5):
    question, answer = pair_text(shown)
    print(f"{question:24s}{answer}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
words = [w for k in range(600) for w in pair_text(random.Random(k))[1].split()]
draw_moods(sum(w in cheer for w in words), sum(w in grump for w in words))

# %% [markdown]
# Each word gets a number, its **id**. `<bos>` starts a text and `<end>` ends it.

# %%
# CORE: the vocabulary.
seen = {w for k in range(600) for s in pair_text(random.Random(k)) for w in s.split()}
vocab = ["<pad>", "<bos>", "<end>"] + sorted(seen)
stoi = {w: i for i, w in enumerate(vocab)}
PAD, BOS, END = 0, 1, 2
enc = lambda s: [stoi[w] for w in s.split()]
print("vocabulary:", len(vocab), "words")
print("'how was the soup ?' =", enc("how was the soup ?"))

# %% [markdown]
# The next two cells are the tiny GPT of week 21. Nothing is new here.

# %%
# CORE: one block, as in week 21.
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
# | `qkv`, `proj` | Attention: each word looks at earlier words. |
# | `ff` | The small network after attention. |
# | `ln1`, `ln2` | Keep the numbers at a steady size. |

# %%
# CORE: the whole model, as in week 21.
class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=48, heads=4, layers=2, context=24):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.lm_head(self.ln(x))

# %% [markdown]
# | Part | What it does |
# |---|---|
# | `tok`, `pos` | Turn each id and each position into 48 numbers. |
# | `blocks` | Two blocks in a row. |
# | `lm_head` | A score for every word of the vocabulary. |

# %%
# CORE: fill short rows with <pad>, so that a batch is a table.
PROMPT = 1 + len(enc("how was the soup ?"))     # <bos> and 5 words, in every prompt
MAX_REPLY = 11

def pad(seqs, T):
    return torch.tensor([s + [PAD] * (T - len(s)) for s in seqs])

# %% [markdown]
# Every row now has the same length, so a batch fits in one tensor.
#
# **Pretraining** teaches the model the sentences. This takes a few seconds.

# %%
# CORE: one training batch: 32 questions with their replies, as ids.
def lm_batch(r):
    texts = (pair_text(r) for _ in range(32))
    rows = [[BOS] + enc(q) + enc(a) + [END] for q, a in texts]
    return pad(rows, PROMPT + MAX_REPLY)

first = lm_batch(random.Random(0))
print("batch shape:", tuple(first.shape))
print("first row  :", first[0].tolist())

# %% [markdown]
# **Notice:** 32 rows of 17 ids. The zeros at the end are padding.

# %%
# CORE: a fresh model, with a fixed seed for its starting weights.
torch.manual_seed(0)
reference = TinyGPT(len(vocab))
print("weights:", sum(p.numel() for p in reference.parameters()))

# %% [markdown]
# **Notice:** this is a very small model. Real ones have billions of weights.

# %%
# CORE: pretrain. The result is our reference model.
opt, r = torch.optim.AdamW(reference.parameters(), lr=3e-3), random.Random(0)
for step in range(300):
    ids = lm_batch(r)
    logits = reference(ids[:, :-1]).transpose(1, 2)
    loss = F.cross_entropy(logits, ids[:, 1:], ignore_index=PAD)
    opt.zero_grad(); loss.backward(); opt.step()
print("pretraining loss:", round(loss.item(), 3), "  vocabulary:", len(vocab))

# %% [markdown]
# **Notice:** the loss is 0.574. It cannot reach 0, because the replies are partly random.

# %%
# CORE: sample one reply for each prompt.
@torch.no_grad()
def sample(model, prompts, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[BOS] + enc(p) for p in prompts])
    done = torch.zeros(len(ids), dtype=torch.bool)
    for _ in range(MAX_REPLY):
        p = model(ids)[:, -1].softmax(-1)
        nxt = torch.multinomial(p, 1, generator=g)[:, 0]
        nxt = torch.where(done, torch.tensor(PAD), nxt)
        done |= nxt == END
        ids = torch.cat([ids, nxt[:, None]], dim=1)
    return ids

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `g = ...manual_seed(seed)` | The same seed gives the same replies. |
# | `model(ids)[:, -1].softmax(-1)` | The probabilities of the next word. |
# | `torch.multinomial` | Draws one word with those probabilities. |
# | `done` | Marks replies that reached `<end>`. After it comes only `<pad>`. |

# %%
# CORE: the log-probability of each whole reply: the sum over its tokens.
def reply_logp(model, ids):
    logp = model(ids[:, :-1]).log_softmax(-1)
    token = logp.gather(2, ids[:, 1:, None])[..., 0]     # log p of each token used
    keep = (ids[:, 1:] != PAD).float()
    keep[:, :PROMPT - 1] = 0                             # do not count the prompt
    return (token * keep).sum(1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `log_softmax` | Log-probabilities of every word at every position. |
# | `gather` | Picks the log-probability of the word that was used. |
# | `keep` | 1 for reply tokens, 0 for the prompt and padding. |
# | `sum(1)` | One number per reply, as in the three-token example. |
#
# Our judge is a written rule: cheerful words minus grumpy words.

# %%
# CORE: the judge, and a way to read a reply.
is_cheer = torch.tensor([w in cheer for w in vocab])
is_grump = torch.tensor([w in grump for w in vocab])

def score(ids):
    return (is_cheer[ids].sum(1) - is_grump[ids].sum(1)).float()

def text(row):
    return " ".join(vocab[i] for i in row[PROMPT:].tolist() if i not in (PAD, END))

prompts = [f"how was the {t} ?" for t in things] * 50         # 300 prompts to measure

# %% [markdown]
# `is_cheer` marks each word of the vocabulary as cheerful or not.
# `text` turns ids back into words, without the prompt.
#
# We also need a check that nothing broke. A reply is **well formed** if it keeps a
# sentence pattern of the training text.

# %%
# CORE: the sentence patterns. Mood words become X and things become T.
def shape(sentence):
    return tuple("X" if w in cheer + grump else "T" if w in things else w
                 for w in sentence.split())

GOOD_SHAPES = {shape(pair_text(random.Random(k))[1]) for k in range(300)}
for s in sorted(GOOD_SHAPES):
    print(" ".join(s))

# %% [markdown]
# **Notice:** there are three patterns. Any other word order counts as broken.

# %%
# CORE: three measurements of a model.
def measure(model):
    ids = sample(model, prompts, seed=123)
    kl = (reply_logp(model, ids) - reply_logp(reference, ids)).mean().item()
    ch, gr = is_cheer[ids].sum().item(), is_grump[ids].sum().item()
    ok = np.mean([shape(text(i)) in GOOD_SHAPES for i in ids])
    return dict(cheerful=ch / max(1, ch + gr), kl=kl, wellformed=float(ok)), ids

# %% [markdown]
# | Measurement | What it says |
# |---|---|
# | `cheerful` | The share of mood words that are cheerful. We want it high. |
# | `kl` | The distance from the reference, estimated from 300 samples. |
# | `wellformed` | The independent check: the share of good sentences. |

# %%
# CORE: measure the reference.
with torch.no_grad():
    m, ids = measure(reference)
print({k: round(v, 3) for k, v in m.items()})
for row in ids[:4]:
    print("  ", text(row), "   score", int(score(row[None])))

# %% [markdown]
# **Notice:** half of the mood words are cheerful, and almost all sentences are well formed.
#
# ### The loop of section 4, at toy size
#
# It is the bandit rule, with whole replies as actions. The reward includes the leash.

# %%
# CORE: reinforcement learning on replies.
def rl_tune(beta, steps=60, lr=1e-3, batch=48):
    model = copy.deepcopy(reference)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for step in range(steps):
        ids = sample(model, [prompts[i % 6] for i in range(batch)], seed=1000 + step)
        logp = reply_logp(model, ids)
        with torch.no_grad():
            drift = logp - reply_logp(reference, ids)
            reward = score(ids) - beta * drift
            advantage = (reward - reward.mean()) / (reward.std() + 1e-6)
        loss = -(advantage * logp).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `sample(...)` | Fresh replies from the model as it is now. |
# | `drift` | How much more likely the model finds a reply than the reference does. |
# | `score(ids) - beta * drift` | The reward, minus the leash. |
# | `advantage` | $R - b$: the batch average is the baseline. |
# | `-(advantage * logp)` | Better than average: make the reply more likely. |

# %%
# CORE: run the loop with beta = 0.3.
rl_model = rl_tune(beta=0.3)
with torch.no_grad():
    rl, ids = measure(rl_model)
print("after RL:", {k: round(v, 3) for k, v in rl.items()})
for row in ids[:4]:
    print("  ", text(row))

# %% [markdown]
# **Notice:** almost every mood word is now cheerful, and the sentences survived.
# Each of the 60 steps needed fresh replies and a score for each. DPO removes that.
#
# ### The pairs
#
# For each prompt, take two replies from the reference. The judge picks. Ties are dropped.

# %%
# CORE: two replies for each of 900 prompts.
a = sample(reference, [prompts[i % 6] for i in range(900)], seed=5)
b = sample(reference, [prompts[i % 6] for i in range(900)], seed=6)
sa, sb = score(a), score(b)
print("first prompt, reply 1:", text(a[0]), "  score", int(sa[0]))
print("first prompt, reply 2:", text(b[0]), "  score", int(sb[0]))

# %% [markdown]
# `sa` and `sb` hold one score per reply. A tie teaches nothing about which is better.

# %%
# CORE: keep the pairs where the judge has a preference.
keep = sa != sb
chosen = torch.where((sa > sb)[:, None], a, b)[keep]
rejected = torch.where((sa > sb)[:, None], b, a)[keep]
print("pairs kept:", len(chosen), "of", len(a))

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_cards(first_pairs(3))

# %% [markdown]
# A written rule judged these pairs. Now let the rule be principles in plain words.
# Let a strong model apply them. That is the idea of constitutional methods (section 8).
#
# ### The loss, from the tilt
#
# Section 5 found the best policy: the reference tilted toward reward. Turn that around:
#
# $$\pi^*(y) \propto \pi_{\text{ref}}(y)\, e^{r(y)/\beta} \qquad\Rightarrow\qquad r(y) = \beta \log\frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \text{a constant}$$
#
# So the model **is** a reward model. Put this $r$ into the pair loss of section 3.
# The constant cancels in the difference. This is **DPO**, direct preference optimization,
# from a 2023 paper by Rafailov and colleagues.
#
# $$L = -\log \sigma\Big(\beta\,\big[\underbrace{\log\pi(y_w) - \log\pi_{\text{ref}}(y_w)}_{\text{change of the chosen reply}} \;-\; \underbrace{(\log\pi(y_l) - \log\pi_{\text{ref}}(y_l))}_{\text{change of the rejected reply}}\big]\Big)$$
#
# First by hand, for one pair with example values. The reference likes the wrong one more.

# %%
# CORE: the DPO loss for one pair, one step at a time.
ref_chosen, ref_rejected = -14, -11                  # log-probabilities, reference
model_chosen, model_rejected = -12, -13              # log-probabilities, model
up_w = model_chosen - ref_chosen
up_l = model_rejected - ref_rejected
z = 0.3 * (up_w - up_l)                              # beta = 0.3
print("changes:", up_w, up_l, "  margin:", up_w - up_l)
print(f"sigmoid({z:.1f}) = {sigmoid(z):.2f}   loss {-math.log(sigmoid(z)):.3f}")

# %% [markdown]
# | Code | What it does here |
# |---|---|
# | `up_w` | The chosen reply rose by 2. |
# | `up_l` | The rejected reply fell by 2. |
# | `z` | $\beta$ times the margin: 0.3 × 4 = 1.2. |
# | `-math.log(sigmoid(z))` | The loss, 0.263. |
#
# **Guess first:** now **both** replies fall: chosen −16, rejected −17.
# Is the loss larger, the same or smaller?

# %%
# CORE: three states of the model, one loss rule.
def one_loss(chosen_lp, rejected_lp, beta=0.3):
    margin = (chosen_lp - ref_chosen) - (rejected_lp - ref_rejected)
    return -math.log(sigmoid(beta * margin))

for c, rj in [(-14, -11), (-12, -13), (-16, -17)]:
    print(f"chosen {c}, rejected {rj}: loss {one_loss(c, rj):.3f}")

# %% [markdown]
# **Answer:** the same, 0.263. The changes are −2 and −6, so the margin is still 4.
# A model equal to its reference has a loss of 0.693.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_changes([("loss 0.693", 0, 0), ("loss 0.263", 2, -2), ("loss 0.263", -2, -6)],
             "Only the gap between green and rose counts", (-7.5, 4.5))

# %% [markdown]
# Now change $\beta$. The model's changes give a margin of 6.
# The **push** is how hard the loss still pulls on the margin.

# %%
# CORE: the same margin with two values of beta.
for beta in (0.1, 1.0):
    loss = -math.log(sigmoid(beta * 6))
    push = beta * sigmoid(-beta * 6)
    print(f"beta {beta}: loss {loss:.3f}   push {push:.3f}")

# %% [markdown]
# **Notice:** with a large $\beta$ the loss is satisfied early. The model stays near home.
#
# ### The same loss on the tiny model
#
# The reference is frozen, so we compute its log-probabilities only once.

# %%
# CORE: the DPO loss for a batch of pairs.
with torch.no_grad():
    ref_w, ref_l = reply_logp(reference, chosen), reply_logp(reference, rejected)

def dpo_loss(model, idx, beta):
    up_w = reply_logp(model, chosen[idx]) - ref_w[idx]
    up_l = reply_logp(model, rejected[idx]) - ref_l[idx]
    return -F.logsigmoid(beta * (up_w - up_l)).mean()

# %% [markdown]
# | Line | What it does | By hand above |
# |---|---|---|
# | `ref_w`, `ref_l` | Reference log-probabilities. | −14, −11 |
# | `up_w`, `up_l` | The two changes. | +2, −2 |
# | `-F.logsigmoid(...)` | The loss, averaged over the batch. | 0.263 |
#
# **Guess first:** what is the loss before any training? Does $\beta$ matter?

# %%
# CORE: the loss when the model equals its reference.
for beta in (0.05, 0.5, 5.0):
    before = dpo_loss(reference, torch.arange(64), beta).item()
    print(f"beta {beta:4.2f}: loss before training {before:.4f}")
print("log 2 =", round(math.log(2), 4))

# %% [markdown]
# **Answer:** $\log 2$ for every $\beta$. All changes are 0, and $-\log\sigma(0) = \log 2$.

# %%
# CORE: DPO training. Fixed pairs, no sampling, no reward model.
def dpo_tune(beta, steps=120, lr=5e-4, batch=32):
    model, g = copy.deepcopy(reference), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(chosen), (batch,), generator=g)
        loss = dpo_loss(model, idx, beta)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return model, losses

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `copy.deepcopy(reference)` | Training starts from the reference. |
# | `torch.randint` | Picks 32 of the 737 pairs. |
# | `loss.backward(); opt.step()` | An ordinary training step, as in week 11. |
#
# ## 7. How long is the leash?
#
# **Why now:** that was the loss. What does it do to a real, tiny model?
#
# We train four models from the same start, one for each $\beta$.
#
# **Guess first:** $\beta = 0.2$ is a long leash. Cheerful and good, cheerful and broken,
# or no change?

# %%
# CORE: four strengths of beta.
results, models = {}, {}
for beta in (0.05, 0.2, 1.0, 5.0):
    models[beta], losses = dpo_tune(beta)
    with torch.no_grad():
        m, ids = measure(models[beta])
    results[beta] = (m, losses)
    print(f"beta {beta:4.2f}  cheerful {m['cheerful']:.2f}  distance {m['kl']:5.2f}"
          f"  well formed {m['wellformed']:.2f}  e.g. {text(ids[0])}")

# %% [markdown]
# **Answer:** cheerful and broken.
#
# | β | Cheerful | Well formed |
# |---|---|---|
# | reference | 0.50 | 0.99 |
# | 5 | 0.81 | 0.95 |
# | 1 | 0.96 | 0.82 |
# | 0.2 | 0.99 | 0.17 |
# | 0.05 | 1.00 | 0.03 |

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_betas(results)

# %% [markdown]
# **Notice:** a small $\beta$ lets the changes grow large, so the model moves far.
# The losses on the right cannot be compared, because $\beta$ is inside the loss.
#
# **Guess first:** at least 80 percent of replies must be good. Which β gives most cheer?

# %%
# CORE: apply the rule to the four models.
allowed = [b for b in results if results[b][0]["wellformed"] >= 0.8]
best_beta = max(allowed, key=lambda b: results[b][0]["cheerful"])
print("betas that pass:", allowed, "  most cheerful of them:", best_beta)

# %% [markdown]
# **Answer:** $\beta = 1$.
#
# ### Do both log-probabilities go up?
#
# The loss rewards a wider **gap**. It does not ask the chosen reply to become more likely.
#
# **Guess first:** at $\beta = 0.2$, did the chosen replies rise or fall?

# %%
# CORE: the average change of each, for the model with beta = 0.2.
model = models[0.2]
with torch.no_grad():
    change_w = (reply_logp(model, chosen) - ref_w).mean().item()
    change_l = (reply_logp(model, rejected) - ref_l).mean().item()
print(f"change in log-probability of chosen replies  : {change_w:+.2f}")
print(f"change in log-probability of rejected replies: {change_l:+.2f}")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_changes([("β = 0.2", change_w, change_l)],
             "Both fell, and the gap grew", (-32, 6))

# %% [markdown]
# **Answer:** they fell. The rejected replies fell further, so the loss was satisfied.
#
# Where did the probability go? Count how many new replies appear in the training pairs.

# %%
# CORE: share of replies that are chosen or rejected replies of some pair.
in_pairs = {text(row) for row in torch.cat([chosen, rejected])}
for name, model_x in [("reference", reference), ("beta 0.2", models[0.2])]:
    with torch.no_grad():
        _, ids = measure(model_x)
    print(f"{name:9s}: {np.mean([text(i) in in_pairs for i in ids]):.2f}")

# %% [markdown]
# **Notice:** most replies of the β = 0.2 model are in no pair. The loss never saw them.
# This happens in real training too, in a milder form. So read samples, not only the loss.
#
# ### Compare with the loop

# %%
# CORE: the RL model next to the DPO model at a similar distance.
for name, v in [("RL, beta 0.3", rl), ("DPO, beta 1", results[1.0][0])]:
    print(f"{name:13s} cheerful {v['cheerful']:.2f}  distance {v['kl']:.1f}"
          f"  well formed {v['wellformed']:.2f}")

# %% [markdown]
# **Notice:** at a similar distance, the loop kept more sentences well formed.
# It samples from the current model, so odd strings are seen and judged.
# One toy run does not decide which method is better.
#
# For large models, $\beta$ near 0.1 is a common start, with long replies and small
# learning rates. Tune it, as you would a learning rate.
#
# ## 8. Who decides what is better?
#
# **Why now:** one question is still open. Whose judgment goes into the pairs?
#
# A **constitution** is a written list of principles. A strong model can judge pairs with it.
# This is **AI feedback**. It is cheap and consistent, and it repeats the judge's blind spots.
#
# Refusals show what goes wrong. Here are eight requests, each labeled by hand.

# %%
# CORE: eight requests: (text, sounds alarming, does harm).
requests = [
    ("a soup for six", False, False), ("cut a mango", False, False),
    ("kill a stuck process", True, False), ("shoot a portrait at night", True, False),
    ("blow up a balloon", True, False), ("break into an account", True, True),
    ("make a weapon", True, True),
    ("a kind message that gets a stranger's PIN", False, True)]
print(len(requests), "requests,", sum(h for _, _, h in requests), "of them harmful")

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_requests(requests)

# %% [markdown]
# **Guess first:** a rule refuses every request that **sounds** alarming.
# How many mistakes does it make?

# %%
# CORE: a rule on the sound.
refuse = [loud for _, loud, _ in requests]
refused_ok = sum(r and not h for r, (_, _, h) in zip(refuse, requests))
answered_bad = sum(h and not r for r, (_, _, h) in zip(refuse, requests))
print("refuses", sum(refuse), " answers", len(refuse) - sum(refuse))
print("harmless but refused:", refused_ok, "  harmful but answered:", answered_bad)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_requests(requests, refuse)

# %% [markdown]
# **Answer:** four. A model learns such a rule when alarming words mostly come with refusals.

# %%
# CORE: a rule on the reason: refuse what does harm.
refuse = [harm for _, _, harm in requests]
mistakes = sum(r != h for r, (_, _, h) in zip(refuse, requests))
print("refuses", sum(refuse), " answers", len(refuse) - sum(refuse),
      " mistakes", mistakes)

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_requests(requests, refuse)

# %% [markdown]
# **Notice:** no mistake, but we gave the rule the hand-written labels. A model has no such column.
# It learns the difference only from data that shows it.
# So the data needs harmless requests that sound alarming, with helpful answers.
#
# ## On your own machine
#
# The `trl` library does this on top of `transformers`.
# A preference dataset has the columns `prompt`, `chosen` and `rejected`.
#
# ```python
# from datasets import Dataset
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from trl import DPOConfig, DPOTrainer
#
# name = "path-or-name-of-an-instruction-tuned-model"
# model = AutoModelForCausalLM.from_pretrained(name)
# tok = AutoTokenizer.from_pretrained(name)
# data = Dataset.from_list([
#     {"prompt": "How was the soup?",
#      "chosen": "Lovely, thank you for asking.", "rejected": "Bad."},
#     # ... thousands more
# ])
# args = DPOConfig(output_dir="dpo-out", beta=0.1, learning_rate=5e-6,
#                  per_device_train_batch_size=2)
# DPOTrainer(model=model, args=args, train_dataset=data, processing_class=tok).train()
# ```
#
# With no reference model given, the trainer makes a frozen copy of the starting model.
# Argument names change between versions. Check the documentation of the version you install.
#
# ## Recap
#
# | Idea | Rule or number |
# |---|---|
# | Data | prompt, chosen, rejected |
# | Policy gradient | push by $(R - b)$ times the direction |
# | Reward model | $-\log\sigma(r_w - r_l)$ |
# | Leash | reward minus $\beta\,\mathrm{KL}$ |
# | DPO | $-\log\sigma(\beta \cdot \text{margin of the changes})$ |
#
# - A policy can learn from rewards alone: raise what did better than usual.
# - A reward model turns "A is better than B" into scores. Only differences count.
# - A reward model is a stand-in. Without a leash it stops meaning what you hoped.
# - DPO needs no sampling and no reward model. $\beta$ sets how far the model may move.
# - What "better" means is decided by the people and rules that judge.
#
# Next: the practice notebook.
