# %% [markdown]
# # Research week 45 · Reinforcement learning for language models
#
# Until now, every token had a right answer to learn from. This week there is only one number at the end of a whole answer. **Every weight must learn from that one number.**
#
# **How to use it.** Before you run a cell, say what you expect, then run it. Many numbers here come from random draws.
#
# **The route**
#
# 1. **One number for a whole answer.** What a reward tells, and what it does not.
# 2. **Push up what went well.** The policy gradient.
# 3. **Better than expected?** The baseline, and the critic.
# 4. **Small steps from old answers.** The clip.
# 5. **Ask the same question six times.** Group advantages.
# 6. **Who writes the reward?** Three checkers.
# 7. **The gap between reward and goal.** Reward hacking.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning**
#
# | Color | Meaning |
# |---|---|
# | Blue | the policy, its chances and its tokens |
# | Amber | the reward and what comes from it (baseline, advantage) |
# | Green | pushed up, right, the real goal |
# | Rose | pushed down, wrong |
# | Violet | the critic |

# %%
# CORE: load the libraries and fix the seeds.
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(2)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# A **seed** fixes the random numbers. With the same seed, you get the same results again.
#
# ## Drawing tools (you can skip reading this cell)
#
# This cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, GREEN, ROSE, AMBER = "#2747D4", "#17694A", "#B3261E", "#B7791F"
VIOLET, GREY = "#6B46C1", "#8A92A6"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})


def _bars(ax, names, values, colors, title, fmt=".2f", top=None):
    ax.bar(names, values, color=colors)
    for i, v in enumerate(values):
        ax.annotate(format(v, fmt), (i, v), xytext=(0, 2 if v >= 0 else -4),
                    textcoords="offset points", ha="center",
                    va="bottom" if v >= 0 else "top")
    ax.set_title(title)
    if top:
        ax.set_ylim(0, top)


def draw_episode(chances, answer):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharey=True)
    for t, ax in enumerate(axes.flat):
        colors = [BLUE if d == answer[t] else "#C9D1F5" for d in range(10)]
        ax.bar(range(10), chances[t], color=colors)
        d = answer[t]
        ax.text(d, chances[t][d] + 0.02, f"{chances[t][d]:.2f}", ha="center",
                color=BLUE)
        written = " ".join(map(str, answer[:t])) or "nothing"
        ax.set_title(f"after {written}: sampled {d}")
        ax.set_xticks(range(10)); ax.set_ylim(0, 0.9)
    fig.supxlabel("next digit"); fig.supylabel("chance")
    plt.tight_layout(); plt.show()


def draw_tokens(chances, rewards):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    _bars(axes[0], TOK, chances, BLUE, "The policy: four chances", top=0.45)
    _bars(axes[1], TOK, rewards, AMBER, "The rewards (the policy cannot see them)",
          fmt=".0f", top=10.5)
    plt.tight_layout(); plt.show()


def draw_push(before, after_plain, after_base):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    rows = [(axes[0], after_plain, "Weight = reward: D and C both go up"),
            (axes[1], after_base, "Weight = reward − 5.49: D goes down")]
    x = np.arange(2)
    for ax, after, title in rows:
        for shift, v, name, c in [(-0.2, [before[3], before[2]], "before", GREY),
                                  (0.2, after, "after one push", BLUE)]:
            ax.bar(x + shift, v, 0.38, color=c, label=name)
            for i in range(2):
                ax.text(x[i] + shift, v[i], f"{v[i]:.3f}", ha="center", va="bottom")
        ax.set_xticks(x); ax.set_xticklabels(["D sampled\n(reward 4)",
                                              "C sampled\n(reward 9)"])
        ax.set_title(title); ax.set_ylim(0, 0.52)
    axes[0].set_ylabel("chance of the sampled token"); axes[0].legend(loc="upper left")
    plt.tight_layout(); plt.show()


def draw_noise(plain, based, exact_value):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bins = np.linspace(-3, 3, 50)
    ax.hist(plain, bins, alpha=0.55, color=ROSE, label="no baseline")
    ax.hist(based, bins, alpha=0.55, color=GREEN, label="baseline = average reward")
    ax.axvline(exact_value, color="black", lw=1.2, ls="--", label="exact value")
    ax.set_xlabel("estimated gradient for token A (8 samples)")
    ax.set_ylabel("number of estimates")
    ax.set_title("Same center, much less spread"); ax.legend(); plt.show()


def draw_spread(bs, spread, best, average):
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(bs, spread, color=BLUE, lw=2)
    ax.axvline(average, color=AMBER, ls="--", label=f"average reward {average:.2f}")
    ax.plot(best, spread.min(), "o", color=GREEN, label=f"smallest at {best:.2f}")
    ax.set_xlabel("baseline b"); ax.set_ylabel("spread of one estimate (8 samples)")
    ax.set_title("The noise is smallest near the average reward"); ax.legend()
    plt.show()


def draw_runs(groups, title, xlabel="update"):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for name, color, logs in groups:
        for i, log in enumerate(logs):
            ax.plot(log[:, 0], log[:, 1], marker="o", ms=3, color=color,
                    ls="-" if i == 0 else "--", label=name if i == 0 else None)
    ax.set_xlabel(xlabel); ax.set_ylabel("share of exactly right answers")
    ax.set_ylim(0, 1.03); ax.set_title(title); ax.legend(loc="lower right"); plt.show()


def draw_critic(rewards, values):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    x = np.arange(1, 6)
    ax.plot(x, values, "o-", color=VIOLET, label="critic's guess")
    for a, v in zip(x, values):
        ax.text(a, v + 0.07, f"{v:.1f}", ha="center", color=VIOLET)
    ax.plot(4, rewards[3], "*", ms=16, color=AMBER, label="reward 1 at the end")
    ax.set_xticks(x); ax.set_xticklabels(["before\ntoken 1", "before\ntoken 2",
                                          "before\ntoken 3", "before\ntoken 4", "end"])
    ax.set_ylim(-0.1, 1.2); ax.legend(loc="upper left")
    ax.set_title("The guess falls after token 2"); plt.show()


def draw_blame(tables):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    names = ["t1", "t2", "t3", "t4"]
    for ax, (lam, adv) in zip(axes, tables.items()):
        _bars(ax, names, adv, [GREEN if a > 0 else ROSE for a in adv],
              f"lambda = {lam:.1f}", fmt="+.2f")
        ax.axhline(0, color="black", lw=0.8); ax.set_ylim(-0.6, 1.0)
    axes[0].set_ylabel("advantage of the token"); plt.tight_layout(); plt.show()


def draw_clip(eps=0.2):
    r = np.linspace(0, 2, 201)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, A in zip(axes, (1.0, -1.0)):
        ax.plot(r, r * A, color=GREY, ls="--", label="ratio × advantage")
        ax.plot(r, np.minimum(r * A, np.clip(r, 1 - eps, 1 + eps) * A), color=BLUE,
                lw=2.5, label="clipped objective")
        ax.axvline(1, color="black", lw=0.6)
        ax.set_title(f"advantage {A:+.0f}: flat "
                     f"{'on the right' if A > 0 else 'on the left'}")
        ax.set_xlabel("probability ratio")
    axes[0].set_ylabel("objective"); axes[0].legend(fontsize=10)
    plt.tight_layout(); plt.show()


def draw_batch(sampled, rewards, average):
    fig, ax = plt.subplots(figsize=(7.5, 3))
    x = np.arange(len(sampled))
    ax.bar(x, rewards, color=AMBER)
    for i, v in enumerate(rewards):
        ax.text(i, 1.0, f"{v:.0f}", ha="center", color="white",
                fontweight="bold")
    ax.axhline(average, color="black", ls="--", label=f"average {average:.3f}")
    ax.set_xticks(x); ax.set_xticklabels([TOK[a] for a in sampled], color=BLUE)
    ax.set_ylim(0, 11.5); ax.set_ylabel("reward"); ax.legend(loc="upper right")
    ax.set_title("One batch: eight sampled tokens, only one C"); plt.show()


def draw_two_copies(good, bad):
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    x = range(1, 9)
    ax.plot(x, good[:, 2], "o-", color=BLUE, label="old copy made once")
    ax.plot(x, bad[:, 2], "o-", color=ROSE, label="old copy made in every pass")
    ax.axhline(1.2, color="black", ls=":", label="clip limit 1.2")
    for i in (0, 7):
        ax.text(i + 1, bad[i, 2] + 0.2, f"{bad[i, 2]:.2f}", ha="center",
                color=ROSE)
        ax.text(i + 1, good[i, 2] + (0.2 if i else -0.45), f"{good[i, 2]:.2f}",
                ha="center", color=BLUE)
    ax.set_ylim(0, 5.2); ax.set_xlabel("pass over the batch")
    ax.set_ylabel("true ratio of token C"); ax.legend(loc="upper left")
    ax.set_title("With a new copy in every pass, C runs away"); plt.show()


def draw_group(answers, right, R, A):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    for row, ans in enumerate(answers):
        for c, d in enumerate(ans):
            ok = d == right[c]
            ax.text(c, -row, f"{d} {'✓' if ok else '✗'}", ha="center",
                    va="center", fontsize=13, color=GREEN if ok else ROSE)
        ax.text(4.2, -row, f"{R[row]:.2f}", va="center", color=AMBER)
    ax.text(4.2, 0.8, "reward", color=AMBER)
    ax.set_xlim(-0.6, 5.2); ax.set_ylim(-5.6, 1.2); ax.axis("off")
    ax.set_title("Six answers for 5 2 8 2")
    names = ["".join(map(str, a)) for a in answers]
    _bars(axes[1], [str(i + 1) for i in range(6)], A,
          [GREEN if a > 0 else ROSE for a in A], "Better than the group or not?",
          fmt="+.2f")
    axes[1].set_xlabel("answer"); axes[1].set_ylabel("advantage")
    axes[1].axhline(0, color="black", lw=0.8); axes[1].set_ylim(-2.1, 1.6)
    plt.tight_layout(); plt.show()


def draw_corridor():
    fig, ax = plt.subplots(figsize=(8, 1.9))
    fills = {2: "#F3E3C3", 5: "#CFE6DA"}
    for c in range(6):
        ax.add_patch(plt.Rectangle((c, 0), 0.95, 1, fc=fills.get(c, "#EEF0F5"),
                                   ec=GREY))
        ax.text(c + 0.47, -0.3, {0: "start", 2: "checkpoint", 5: "goal"}.get(c, ""),
                ha="center")
    ax.text(2.47, 1.15, "+1", ha="center", color=AMBER, fontweight="bold")
    ax.text(5.47, 1.15, "+3, the end", ha="center", color=GREEN, fontweight="bold")
    ax.plot(0.47, 0.5, "o", ms=16, color=BLUE)
    ax.set_xlim(-0.1, 6.3); ax.set_ylim(-0.5, 1.5); ax.axis("off")
    ax.set_title("A robot starts at the left. At most 16 moves."); plt.show()


def draw_corridor_curves(logs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    styles = {"every visit": ROSE, "only once": GREEN}
    for i, (ax, title) in enumerate(zip(axes, ["Reward that is trained on",
                                               "Episodes that reach the goal"])):
        for name, log in logs.items():
            ax.plot(range(1, len(log) + 1), log[:, i], color=styles[name],
                    label="checkpoint pays " + name)
        ax.set_title(title); ax.set_xlabel("update")
    axes[0].set_ylim(0, 8.5); axes[1].set_ylim(0, 1.05)
    axes[0].legend(fontsize=10); plt.tight_layout(); plt.show()


def draw_proxy(log):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(log[:, 0], log[:, 2], "o-", ms=3, color=AMBER, label="reward: in order")
    ax.plot(log[:, 0], log[:, 1], "o-", ms=3, color=GREEN, label="goal: exactly right")
    ax.set_xlabel("update"); ax.set_ylabel("share of answers"); ax.set_ylim(0, 1.03)
    ax.set_title("The reward stays high while the goal falls")
    ax.legend(loc="lower right"); plt.show()


def draw_guards(rows):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for name, color, style, log in rows:
        ax.plot(log[:, 0], log[:, 1], marker="o", ms=3, c=color, ls=style, label=name)
    ax.set_xlabel("update"); ax.set_ylabel("share of exactly right answers")
    ax.set_ylim(0, 1.03); ax.legend(loc="lower right", fontsize=10)
    ax.set_title("Two guards keep the real goal higher"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One number for a whole answer
#
# The task: the prompt is four digits. The model must write the same digits in ascending order. For `5 2 8 2` the right answer is `2 2 5 8`.
#
# Five words describe this.
#
# | Word | Here |
# |---|---|
# | **state** | the prompt plus the digits written so far |
# | **action** | the next digit |
# | **policy** | the model: it gives a chance to each action |
# | **episode** | one answer of four digits |
# | **reward** | one number, given after the whole answer |
#
# The policy is a very small language model. It reads the prompt and the written digits. It gives ten chances, one for each next digit.

# %%
# CORE: sizes of the task.
N = 4            # digits per prompt
PAD = 10         # the token for "nothing written here yet"

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `N` | every prompt and every answer has 4 digits |
# | `PAD` | an extra token, number 10, fills the places not written yet |

# %%
# CORE: the policy, a small fixed-window language model.
class Policy(nn.Module):
    def __init__(self, d=16, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(11, d)
        self.net = nn.Sequential(nn.Linear((2 * N - 1) * d, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 10))

    def forward(self, prompt, partial):                     # logits for the next digit
        pad = torch.full((len(prompt), N - 1 - partial.shape[1]), PAD)
        x = torch.cat([prompt, partial, pad], dim=1)
        return self.net(self.emb(x).flatten(1))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.emb` | turns each of the 11 tokens into 16 numbers |
# | `self.net` | three layers that end in 10 numbers, one per digit |
# | `pad` | filler for the digits that are not written yet |
# | `x` | the state: prompt, written digits, filler (7 tokens) |
# | `return` | ten **logits** (raw scores); softmax turns them into chances |

# %%
# CORE: make random prompts, and let the policy write answers.
def make_prompts(b):
    return torch.randint(0, 10, (b, N))

@torch.no_grad()
def generate(policy, prompt):
    out = torch.zeros(len(prompt), 0, dtype=torch.long)
    for _ in range(N):
        probs = policy(prompt, out).softmax(-1)
        out = torch.cat([out, torch.multinomial(probs, 1)], dim=1)
    return out

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `make_prompts` | `b` prompts of 4 random digits |
# | `out` | the answer so far, empty at the start |
# | `probs` | ten chances for the next digit |
# | `torch.multinomial` | draws one digit according to these chances (it samples) |

# %%
# CORE: three rewards. Each gives one number per answer.
def exact(prompt, resp):
    return (resp == prompt.sort(dim=-1).values).all(dim=-1).float()

def partial_credit(prompt, resp):
    return (resp == prompt.sort(dim=-1).values).float().mean(dim=-1)

def in_order(prompt, resp):
    return (resp[:, 1:] >= resp[:, :-1]).all(dim=-1).float()

# %% [markdown]
# | Reward | What it gives |
# |---|---|
# | `exact` | 1 if the whole answer is right, else 0: this is what we want |
# | `partial_credit` | the share of places that hold the right digit |
# | `in_order` | 1 if the digits never go down: keep it in mind for later |
#
# Next we need the chance that the policy gives to each digit of a finished answer.

# %%
# CORE: the log of the chance of each digit in an answer.
def token_logprobs(policy, prompt, response):
    logits = torch.stack([policy(prompt, response[:, :t]) for t in range(N)], dim=1)
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(-1, response[..., None]).squeeze(-1), logp

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `logits` | ten scores at each of the 4 places |
# | `logp` | the logarithm of the ten chances at each place |
# | `return` | first the log-chance of the digit that was written, then all of them |
#
# Reward training does not start from random weights. A reward that is never earned teaches nothing. So we first let the model copy sorted answers in which 40% of the digits are random.

# %%
# CORE: pretraining on sloppy examples.
def pretrain(steps=600, noise=0.4):
    torch.manual_seed(0)
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    for _ in range(steps):
        prompt = make_prompts(256)
        target = prompt.sort(dim=-1).values
        corrupt = torch.rand(256, N) < noise
        target = torch.where(corrupt, torch.randint(0, 10, (256, N)), target)
        loss = -token_logprobs(policy, prompt, target)[0].mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return policy

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `policy`, `opt` | a new model, and the rule that changes its weights |
# | `target` | the right answer, the sorted prompt |
# | `corrupt`, `torch.where` | replaces about 40% of the digits with random ones |
# | `loss` | small when the model gives high chances to the target digits |
# | last line | one update of the weights |

# %%
# CORE: score a model on 2000 fresh prompts, always the same ones.
def evaluate(policy, *rewards, n=2000):
    keep = torch.random.get_rng_state()
    torch.manual_seed(12345)
    prompt = make_prompts(n)
    resp = generate(policy, prompt)
    torch.random.set_rng_state(keep)
    return [rew(prompt, resp).mean().item() for rew in rewards]

# %% [markdown]
# The first line saves the random state, and `set_rng_state` puts it back. So scoring a model does not change the random numbers of its training.

# %%
# CORE: train the starting model, the "reference", and score it.
reference = pretrain()
acc, part, order = evaluate(reference, exact, partial_credit, in_order)
print(f"exact {acc:.2f}   partial {part:.2f}   in order {order:.2f}")
prompt = make_prompts(4)
for a, b in zip(prompt.tolist(), generate(reference, prompt).tolist()):
    print(a, "->", b)
print("parameters:", sum(p.numel() for p in reference.parameters()))

# %% [markdown]
# The model has the right idea and often makes a slip.
#
# Now one episode for the prompt `5 2 8 2`. **Before you run it:** the model has written `2 2`. What is its state now?

# %%
# CORE: the ten chances in the four states of one episode.
prompt_5282 = torch.tensor([[5, 2, 8, 2]])
episode_digits = [2, 2, 5, 9]                    # the digits that were sampled
with torch.no_grad():
    chances = [reference(prompt_5282, torch.tensor([episode_digits[:t]],
               dtype=torch.long)).softmax(-1)[0].numpy() for t in range(4)]
for t, d in enumerate(episode_digits):
    print("written", episode_digits[:t], " sampled", d, f" chance {chances[t][d]:.2f}",
          f" best digit {chances[t].argmax()} ({chances[t].max():.2f})")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `episode_digits` | one answer that sampling can produce |
# | `chances` | the ten chances before each of the four digits |
# | the loop | prints the chance of the sampled digit and the most likely digit |

# %%
# PICTURE: the four decisions of the episode. Only draws.
draw_episode(chances, episode_digits)

# %% [markdown]
# The state after `2 2` is the prompt and those two digits. The last digit, 9, had a chance of only 0.03.
#
# **Before you run it:** the answer is `2 2 5 9`. Which of the four decisions does the reward blame?

# %%
# CORE: the three rewards for this one answer.
resp = torch.tensor([episode_digits])
print(f"exact   {exact(prompt_5282, resp).item():.0f}")
print(f"partial {partial_credit(prompt_5282, resp).item():.2f}")
print(f"in order {in_order(prompt_5282, resp).item():.0f}")

# %% [markdown]
# No decision is blamed. Each reward is one number for all four digits. Finding who deserves it is called **credit assignment**.
#
# ## 2. Push up what went well
#
# We start with the smallest policy: one decision among four tokens A, B, C and D. It has four logits, and each token has a fixed reward.

# %%
# CORE: the four tokens, their logits and their rewards.
TOK = ["A", "B", "C", "D"]                   # the names of the tokens
theta = np.array([0.5, 0.0, -0.5, 0.2])      # logits
reward = np.array([5.0, 6.0, 9.0, 4.0])      # reward of each token

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

pi = softmax(theta)                          # the chances of the policy

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `theta` | one logit per token: the weights of this policy |
# | `reward` | the number each token earns |
# | `softmax` | turns logits into chances that add to 1 |
# | `pi` | the chances of A, B, C and D |

# %%
# PICTURE: the policy and the rewards. Only draws.
draw_tokens(pi, reward)

# %% [markdown]
# We want a high **expected reward** J. It is the average reward when we sample many times:
#
# $$J(\theta) = \sum_a \pi_\theta(a)\, r(a)$$

# %%
# CORE: the expected reward.
J = (pi * reward).sum()
print("chances        :", pi)
print("expected reward:", round(J, 3))

# %% [markdown]
# Each term is a chance times a reward. Their sum, 5.49, is the average reward.
#
# Now sample one token and push. The rule: raise the log-chance of the sampled token, in proportion to its reward. For softmax logits the push on each logit is `reward × (1 for the sampled token, else 0, minus its chance)`.
#
# **Before you run it:** we sample D, which earns 4, the worst reward. Will D become more or less likely?

# %%
# CORE: one sample, one push, step size 0.1.
def push(token, baseline=0.0, step=0.1):
    one_hot = np.eye(4)[token]                  # 1 for the sampled token, else 0
    change = (reward[token] - baseline) * (one_hot - pi)
    return change, softmax(theta + step * change)

change_D, after_D = push(3)
change_C, after_C = push(2)
print("push on the logits after sampling D:", change_D.round(2))
print(f"chance of D: {pi[3]:.3f} -> {after_D[3]:.3f}")
print(f"chance of C: {pi[2]:.3f} -> {after_C[2]:.3f}  (C sampled)")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `one_hot` | picks out the sampled token |
# | `change` | the push: reward (minus a baseline) times the direction |
# | `softmax(...)` | the chances after a small step in that direction |
#
# D becomes **more** likely, although 4 is the worst reward. Every reward is positive, so every sampled token is pushed up. C gets a larger push, so on average C wins.
#
# Now subtract the average reward 5.49 from the reward first. **Before you run it:** which way does D go now?

# %%
# CORE: the same two pushes, with the average reward subtracted.
_, base_D = push(3, baseline=J)
_, base_C = push(2, baseline=J)
print(f"chance of D: {pi[3]:.3f} -> {base_D[3]:.3f}")
print(f"chance of C: {pi[2]:.3f} -> {base_C[2]:.3f}")

# %% [markdown]
# Now D goes down and C goes up.

# %%
# PICTURE: the two rules side by side. Only draws.
draw_push(pi, [after_D[3], after_C[2]], [base_D[3], base_C[2]])

# %% [markdown]
# Why is this push right on average? The **log-derivative trick** says:
#
# $$\nabla_\theta J = \mathbb{E}_{a \sim \pi}\left[ r(a)\, \nabla_\theta \log \pi_\theta(a) \right]$$
#
# The sign $\sim$ means "drawn from". So read $\mathbb{E}_{a \sim \pi}$ as: the average over tokens $a$ that the policy draws.
#
# In words: the gradient of J is the average push over many samples. We check it for the logit of A. With four tokens we can list all of them.

# %%
# CORE: list all four tokens and add up their pushes on the logit of A.
terms = pi * reward * (np.eye(4)[0] - pi[0])
print("four terms (rounded):", terms.round(3))
print(f"their sum           : {terms.sum():.3f}")
exact_grad = pi * (reward - J)              # the exact gradient for all four logits
print("exact gradient      :", exact_grad)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `terms` | chance of token × its reward × its push on logit A |
# | `terms.sum()` | the average push on logit A |
# | `exact_grad` | the derivative of J, worked out by hand for softmax |
#
# The rounded terms add to −0.182, and the exact sum is −0.181. The logit of A should go down.
#
# A real model has far too many answers to list. So we sample, and average the pushes.

# %%
# CORE: estimate the gradient from samples.
rng = np.random.default_rng(0)

def sampled_grads(n_samples, n_estimates, baseline=0.0):
    a = rng.choice(4, size=(n_estimates, n_samples), p=pi)    # the sampled tokens
    grad_logp = np.eye(4)[a] - pi                             # their directions
    weight = reward[a] - baseline                             # their weights
    return (weight[..., None] * grad_logp).mean(axis=1)       # one row per estimate

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `a` | `n_estimates` rows, each with `n_samples` sampled tokens |
# | `grad_logp` | the direction of the push for each sample |
# | `weight` | how strongly to push |
# | `return` | the average push of each row |

# %%
# CORE: 200,000 samples come close to the exact value.
g = sampled_grads(200_000, 1)[0]
print("exact  :", exact_grad)
print("sampled:", g)

# %% [markdown]
# They agree. We never took a derivative of the reward. For a fixed answer the reward is only a number that multiplies the push.
#
# So the reward can be a unit test or a person's opinion.
#
# For a sentence, the same rule works. The log of the chance of an answer is the sum over its tokens.

# %%
# CORE: the chance of the whole answer 2 2 5 8 is a product.
right = torch.tensor([[2, 2, 5, 8]])
with torch.no_grad():
    logp = token_logprobs(reference, prompt_5282, right)[0][0]
print("chance per digit:", logp.exp().numpy())
print(f"product {logp.sum().exp():.3f}   sum of logs {logp.sum():.2f}")

# %% [markdown]
# The product is 0.194, and its logarithm is −1.64. The method that samples, scores and pushes is called **REINFORCE**.
#
# ## 3. Better than expected?
#
# The push works on average. One small batch can still point the wrong way. Subtract a reference value b, the **baseline**, from every reward.
#
# **Before you run it:** subtract 5.5 from the rewards 5, 6, 9, 4. Which tokens are now pushed down? Then look: does the center of the estimates move?

# %%
# CORE: 4000 estimates of 8 samples each, without and with a baseline.
no_base = sampled_grads(8, 4000)
with_base = sampled_grads(8, 4000, baseline=J)
print("reward - 5.5        :", reward - 5.5)
print(f"exact value         : {exact_grad[0]:.3f}")
for name, x in [("no baseline", no_base[:, 0]), ("baseline = J", with_base[:, 0])]:
    wrong = (x > 0).mean()
    print(f"{name:<13} mean {x.mean():.3f}  std {x.std():.3f}  wrong sign {wrong:.2f}")

# %% [markdown]
# Both means are close to the exact value. The **std** (standard deviation, the typical spread) is far smaller with the baseline. An estimate with the wrong sign moves this logit the wrong way.

# %%
# PICTURE: the two clouds of estimates. Only draws.
draw_noise(no_base[:, 0], with_base[:, 0], exact_grad[0])

# %% [markdown]
# Why does the average not change? Because the chances always add to 1, their gradients add to 0:
#
# $$\sum_a \pi(a)\, \nabla \log \pi(a) = \sum_a \nabla \pi(a) = \nabla \sum_a \pi(a) = \nabla 1 = 0$$
#
# So subtracting the same b from every reward adds nothing on average. The **advantage** is what is left: A = R − b.
#
# How many samples would we need without a baseline to get the same spread?

# %%
# CORE: the spread falls as 1 over the square root of the number of samples.
var_ratio = no_base[:, 0].var() / with_base[:, 0].var()
print(f"variance ratio: {var_ratio:.1f}")
print(f"8 samples with a baseline are worth about {round(8 * var_ratio)} without one")

# %% [markdown]
# Sampling is expensive, so this is a large saving.
#
# **Before you run it:** which baseline gives the smallest spread? Try 0, 5.5 and 10 in your head.

# %%
# CORE: the exact spread of one 8-sample estimate, for many baselines.
bs = np.linspace(0, 10, 1001)
gA = np.eye(4)[0] - pi[0]                                    # push direction on logit A
second = ((reward - bs[:, None]) ** 2 * gA ** 2 * pi).sum(1)   # mean of the square
spread = np.sqrt(second - exact_grad[0] ** 2) / np.sqrt(8)
best_b = bs[spread.argmin()]
for b in (0.0, 5.5, 10.0):
    print(f"b = {b:4.1f}   spread {spread[round(b * 100)]:.2f}")
print(f"smallest spread at b = {best_b:.2f};  average reward {J:.2f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `bs` | baselines from 0 to 10 |
# | `second` | for each baseline, the average of the squared push |
# | `spread` | the standard deviation of an average of 8 pushes |
# | `best_b` | the baseline with the smallest spread |

# %%
# PICTURE: the spread for every baseline. Only draws.
draw_spread(bs, spread, best_b, J)

# %% [markdown]
# The best baseline is near the average reward, not exactly there.
#
# A baseline can also do harm. Suppose the rewards lie between 0 and 1, and you subtract 100 from each. The center stays where it is. But every push becomes very large, so the noise does too.
#
# Now the same idea on the sorting model. First the advantage, in three versions.

# %%
# CORE: turn rewards into advantages.
def advantages(R, how, group):
    if how == "none":
        return R
    if how == "batch":                          # one baseline: the batch average
        return R - R.mean()
    if how == "group":                          # one baseline per prompt, then
        g = R.view(-1, group)                   # divide by the spread
        return ((g - g.mean(1, keepdim=True))
                / (g.std(1, keepdim=True) + 1e-4)).view(-1)

# %% [markdown]
# | `how` | What it returns |
# |---|---|
# | `"none"` | the reward itself |
# | `"batch"` | the reward minus the average of the whole batch |
# | `"group"` | per prompt: reward minus the group average, divided by the group std |
#
# Here is the training loop. It covers every version in this notebook. The settings for the clip and the reference penalty are explained in sections 4 and 7.

# %%
# CORE: the training loop. With the default settings it is REINFORCE with a baseline.
def train(reward_fn, steps, baseline="batch", group=1, batch=64, lr=1e-3,
          epochs=1, clip=None, beta=0.0, seed=0, log_every=25):
    torch.manual_seed(seed)
    policy = copy.deepcopy(reference)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    log = []
    for step in range(steps + 1):
        if step % log_every == 0:
            log.append([step] + evaluate(policy, exact, reward_fn))
        prompt = make_prompts(batch // group).repeat_interleave(group, dim=0)
        resp = generate(policy, prompt)
        A = advantages(reward_fn(prompt, resp), baseline, group)[:, None]
        with torch.no_grad():
            old_logp, _ = token_logprobs(policy, prompt, resp)
            if beta > 0:
                _, ref_logp = token_logprobs(reference, prompt, resp)
        for _ in range(epochs):                    # epochs > 1 reuses the samples
            logp, full = token_logprobs(policy, prompt, resp)
            ratio = (logp - old_logp).exp()        # equals 1 on the first pass
            objective = ratio * A
            if clip is not None:
                objective = torch.min(objective, ratio.clamp(1 - clip, 1 + clip) * A)
            loss = -objective.sum(dim=1).mean()
            if beta > 0:                           # distance from the reference model
                kl = (full.exp() * (full - ref_logp)).sum(-1).sum(-1).mean()
                loss = loss + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
    return policy, np.array(log)

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `policy = copy.deepcopy(reference)` | every run starts from the same pretrained model |
# | `log.append(...)` | every few updates: step, share exactly right, mean reward |
# | `prompt`, `resp` | new prompts, and the answers that the policy samples |
# | `A` | one advantage per answer |
# | `old_logp` | the log-chances at the moment of sampling (kept fixed) |
# | `logp`, `ratio` | the log-chances now, and now divided by then |
# | `loss` | minus the objective: lower loss means a higher objective |
# | last line of the loop | one update |
#
# With one pass and no clip, the ratio is 1. Then the gradient of `ratio * A` equals the gradient of `logp * A`. So this is REINFORCE.
#
# **Before you run it:** will the baseline make learning with partial credit faster?

# %%
# CORE: without and with a batch baseline, partial credit, two seeds each.
runs = {}
for how in ["none", "batch"]:
    runs[how] = [train(partial_credit, 200, baseline=how, seed=s)[1] for s in (0, 1)]
for how in runs:
    print(f"{how:<6} exact answers after 50 updates and at the end:",
          [(round(float(l[2, 1]), 2), round(float(l[-1, 1]), 2)) for l in runs[how]])

# %%
# PICTURE: the four learning curves. Only draws.
draw_runs([("no baseline", ROSE, runs["none"]), ("baseline", GREEN, runs["batch"])],
          "With a baseline, both seeds climb faster")

# %% [markdown]
# After 50 updates: 0.82 and 0.80 without a baseline, 0.93 and 0.95 with one. The solid line is seed 0 and the dashed line is seed 1.
#
# The gap depends on the reward. **Before you run it:** with the strict 0-or-1 reward, is the version without a baseline also worse?

# %%
# CORE: the same comparison with the strict reward, one seed.
for how in ["none", "batch"]:
    _, log = train(exact, 100, baseline=how)
    print(f"0/1 reward, baseline = {how:<6}", "every 25 updates:", log[:, 1].round(3))

# %% [markdown]
# Here the version without a baseline is not worse: 0.996 against 0.975 after 100 updates. Every wrong answer earns 0, so only right answers are pushed. A baseline is a hypothesis to test, not a law (research week 41).
#
# ### A second model that expects
#
# A **critic** is a second model. It guesses the reward that is still to come, called the value V. Here are its guesses for four tokens, with a reward of 1 at the end.

# %%
# CORE: the reward and the critic's guesses.
r_ = np.array([0.0, 0.0, 0.0, 1.0])                 # reward only at the end
v_ = np.array([0.4, 0.5, 0.2, 0.7, 0.0])            # guess before each token, and end

# %% [markdown]
# `v_` has one number more than `r_`: after the last token nothing is left to come, so it is 0.

# %%
# PICTURE: the critic's guesses over the four tokens. Only draws.
draw_critic(r_, v_)

# %% [markdown]
# **Before you run it:** which token looks like a mistake?
#
# The one-step surprise is $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$. **Generalized advantage estimation** (GAE) adds later surprises, each weighted by $\lambda$ once more.

# %%
# CORE: generalized advantage estimation.
def gae(rewards, values, gamma=1.0, lam=0.95):
    """values has one more entry than rewards: the value after the last step."""
    adv, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    return adv

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `reversed(...)` | goes from the last token back to the first |
# | `delta` | how much the guess changed, plus any reward |
# | `running` | this surprise plus a share `lam` of the later ones |
# | `gamma` | how much later rewards count (here 1) |

# %%
# CORE: three values of lambda.
blame = {lam: gae(r_, v_, lam=lam) for lam in (0.0, 0.5, 1.0)}
for lam, adv in blame.items():
    print(f"lambda = {lam:.1f}  advantages:", adv)
for lam in (0.45, 0.50):
    print(f"lambda = {lam:.2f}  token 2: {gae(r_, v_, lam=lam)[1]:+.3f}")

# %%
# PICTURE: the blame for each token. Only draws.
draw_blame(blame)

# %% [markdown]
# With λ = 0 each token is judged by the change in the guess. Token 2 gets −0.3, because the guess fell. With λ = 1 each token is judged by the final reward minus the guess before it.
#
# Small λ means little noise, but the critic's errors count. Large λ means no such error, but more noise. From λ = 0.50 on, token 2 is no longer blamed.
#
# ## 4. Small steps from old answers
#
# Writing answers is the expensive part. So we want several updates from each batch. After the first update, the policy is no longer the one that wrote the answers.
#
# The **ratio** says how far a token has moved: the chance now divided by the chance when it was sampled.
#
# **Before you run it:** a chance was 0.20 and is now 0.30. What is the ratio? And if it fell to 0.10?

# %%
# CORE: the ratio for the two cases.
for now in (0.30, 0.10):
    print(f"chance was 0.20, now {now:.2f}: ratio {now / 0.20:.1f}")

# %% [markdown]
# **PPO** (2017, Schulman and colleagues) clips the gain. With a clip size ε = 0.2 the objective is
#
# $$L = \min\big(\rho A,\ \mathrm{clamp}(\rho,\, 1-\varepsilon,\, 1+\varepsilon)\, A\big)$$
#
# Here ρ is the ratio and A the advantage. **Before you run it:** A = +1 and the ratio has fallen to 0.5. Does the clip stop the push?

# %%
# CORE: the clipped objective at a few ratios.
def clipped(ratio, adv, eps=0.2):
    return np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)

for adv in (1.0, -1.0):
    r = np.array([0.5, 1.0, 1.5])
    print(f"advantage {adv:+.0f}, ratios", r, "->", clipped(r, adv))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `np.clip(...)` | keeps the ratio between 0.8 and 1.2 |
# | `np.minimum(...)` | takes the smaller of the two gains |

# %%
# PICTURE: the clipped objective for both signs. Only draws.
draw_clip()

# %% [markdown]
# A flat line means no more push. With A = +1 the line is flat past 1.2. At 0.5 it still rises, so the clip never stops a correction.
#
# Now the whole loop on the four tokens. One batch holds eight sampled tokens. We then make eight passes over it, with step size 0.5.

# %%
# CORE: one batch of eight samples from the four-token policy.
sampled = np.array([0, 2, 0, 3, 1, 0, 3, 0])          # A C A D B A D A
batch_reward = reward[sampled]
adv8 = batch_reward - batch_reward.mean()
print("tokens    :", [TOK[a] for a in sampled])
print("rewards   :", batch_reward)
print(f"average   : {batch_reward.mean():.3f}")
print("advantages:", adv8)

# %%
# PICTURE: the batch. Only draws.
draw_batch(sampled, batch_reward, batch_reward.mean())

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `sampled` | the eight tokens, as numbers 0 to 3 |
# | `batch_reward` | the reward of each sampled token |
# | `adv8` | the reward minus the average of the batch |

# %%
# CORE: one pass. The clip switches off the push of a sample that moved far enough.
def one_pass(logits, old_logp, step=0.5):
    p = softmax(logits)
    ratio = np.exp(np.log(p[sampled]) - old_logp)
    live = ratio * adv8 <= np.clip(ratio, 0.8, 1.2) * adv8 + 1e-12
    pushes = (live * ratio * adv8)[:, None] * (np.eye(4)[sampled] - p)
    return logits + step * pushes.mean(0), ratio

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `ratio` | chance now divided by chance when sampled, for each sample |
# | `live` | True if the minimum takes the unclipped gain, so it still pushes |
# | `pushes` | the gradient of the gain for each sample |
# | `return` | the new logits, and the ratios that this pass saw |

# %%
# CORE: eight passes. "copy_each_pass" makes the old copy again in every pass: a mistake.
def eight_passes(copy_each_pass):
    logits = theta.copy()
    old_logp = np.log(softmax(logits))[sampled]              # made once
    seen, true = [], []
    for i in range(8):
        if copy_each_pass:
            old_logp = np.log(softmax(logits))[sampled]      # the mistake: inside
        logits, ratio = one_pass(logits, old_logp)
        seen.append(ratio); true.append(softmax(logits) / pi)
    return np.array(seen), np.array(true), softmax(logits)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | first `old_logp` | the chances at the time of sampling |
# | `if copy_each_pass:` | the broken version overwrites them in every pass |
# | `seen` | the ratios that the code computes |
# | `true` | each token's chance now divided by its chance at the start |

# %%
# CORE: the right version, pass by pass.
seen, true, after = eight_passes(copy_each_pass=False)
for i, row in enumerate(true):
    print(f"after pass {i + 1}   true ratios A B C D: {row.round(2)}")
print(f"chance of C: {pi[2]:.3f} -> {after[2]:.3f}")

# %% [markdown]
# After pass 1 the ratio of C is 1.30, over the limit 1.2. From pass 2 on, C is no longer pushed itself. It still rises a little, because other tokens are pushed down.
#
# **Before you run it:** what if the old copy is made again in every pass?

# %%
# CORE: the broken version.
seen_bad, true_bad, after_bad = eight_passes(copy_each_pass=True)
print("ratio that the code sees :", seen_bad[:, 1].round(2), "(sample of C)")
print("true ratio of C          :", true_bad[:, 2].round(2))
print(f"chance of C: {pi[2]:.3f} -> {after_bad[2]:.3f}")

# %%
# PICTURE: the true ratio of C, both versions. Only draws.
draw_two_copies(true, true_bad)

# %% [markdown]
# The broken code always sees the ratio 1.00, so the clip never acts. One sample of C moves its chance from 0.135 to 0.602. The fix: make the old copy before the loop.
#
# Here C really is the best token. With one lucky sample of a poor token, the step would be as large.
#
# Now the sorting model, with 8 passes per batch and a higher learning rate. **Before you run it:** does the clip help?

# %%
# CORE: 40 batches, with and without the clip, two seeds each.
clip_runs = {}
for clip in (None, 0.2):
    clip_runs[clip] = [train(partial_credit, 40, epochs=8, clip=clip, lr=3e-3, seed=s,
                             log_every=5)[1] for s in (0, 1)]
for clip, logs in clip_runs.items():
    for s, log in enumerate(logs):
        print(f"clip {str(clip):<5} seed {s}   after 5 batches {log[1, 1]:.2f}"
              f"   after 40 {log[-1, 1]:.2f}")

# %%
# PICTURE: the four learning curves. Only draws.
draw_runs([("no clip", ROSE, clip_runs[None]), ("clip 0.2", BLUE, clip_runs[0.2])],
          "8 passes per batch: the clip helps early", xlabel="batch of samples")

# %% [markdown]
# After 5 batches: 0.26 and 0.50 without the clip, 0.74 and 0.76 with it. At the end the four runs are close. The clip does not make training smooth.
#
# ### Stay near a reference
#
# Many small steps can still take the policy far. A penalty β × KL to a frozen copy of the start limits that.
#
# **KL divergence** (week 5) measures how far one set of chances is from another. We use it in section 7.
#
# ## 5. Ask the same question six times
#
# A critic for a large model is another large model. A cheaper baseline: sample several answers to one prompt and use their average. This is **GRPO**.

# %%
# CORE: six answers to the prompt 5 2 8 2, and their rewards.
prompt = prompt_5282.repeat(6, 1)
torch.manual_seed(1)
resp = generate(reference, prompt)
R = partial_credit(prompt, resp)
for o, r in zip(resp.tolist(), R):
    print(o, f"  reward {r:.2f}")

# %% [markdown]
# Each answer earns the share of places with the right digit.
#
# **Before you run it:** what is the mean reward? `2 2 5 9` has three of four digits right. Is it pushed up or down?

# %%
# CORE: subtract the group mean, divide by the group std.
A = advantages(R, "group", 6)
print(f"mean {R.mean():.3f}   std {R.std():.3f}")
for o, r, a in zip(resp.tolist(), R, A):
    print(o, f"  reward - mean {r - R.mean():+.2f}   advantage {a:+.2f}")
print(f"advantages sum to {A.sum().abs():.4f}")

# %%
# PICTURE: the group. Only draws.
draw_group(resp.tolist(), [2, 2, 5, 8], R.numpy(), A.numpy())

# %% [markdown]
# The std here divides by n − 1, as `torch.std` does (week 5 gives the reason). Research week 44 divided by n. For the training both rules are fine: with six answers, dividing by n − 1 makes every advantage 0.91 times as large, in every group alike.
#
# An answer with three right digits is pushed down, because the group did a little better.
#
# If all six answers earn the same, every advantage is 0. Then the prompt teaches nothing.

# %%
# CORE: a group in which every answer is right.
print(advantages(torch.ones(6), "group", 6))

# %% [markdown]
# Prefer prompts that the model solves sometimes. Now a training run with groups of 8.

# %%
# CORE: group baseline against batch baseline, seed 0.
_, log_group = train(partial_credit, 200, baseline="group", group=8)
print("group of 8:     ", log_group[:, 1].round(3))
print("batch baseline: ", runs["batch"][0][:, 1].round(3))

# %%
# PICTURE: the two curves. Only draws.
draw_runs([("group of 8", GREEN, [log_group]),
           ("batch baseline", BLUE, runs["batch"][:1])],
          "Here both end in the same place")

# %% [markdown]
# Both end at 0.98. All our prompts are about equally hard, so a baseline per prompt adds little. The group helps when prompts differ in difficulty, as in the practice notebook.
#
# ## 6. Who writes the reward?
#
# So far the reward was given. A program can check an answer, or another model can judge it. A checker cannot be flattered, but it can be incomplete.
#
# **Before you run it:** the prompt is `5 2 8 2`. Which reward gives full marks to `0 0 0 0`?

# %%
# CORE: three answers to the same prompt under three rewards.
p = prompt_5282.repeat(3, 1)
r = torch.tensor([[2, 2, 5, 8], [2, 2, 5, 9], [0, 0, 0, 0]])
for o, a, b, c in zip(r.tolist(), exact(p, r), partial_credit(p, r), in_order(p, r)):
    print(o, f" exact {a:.0f}   digits in place {b:.2f}   in order {c:.0f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `p` | the prompt, three times |
# | `r` | a right answer, an answer with one wrong digit, four zeros |
# | the loop | prints each answer with its three rewards |
#
# `in order` gives full marks to `0 0 0 0`. Partial credit gives an early signal. Every rule can be met without doing the job.
#
# A policy must also **explore**: what is never sampled is never rewarded. The **entropy** of its chances (week 5) measures how much it still tries.

# %%
# CORE: average entropy of the next-digit chances, over 1000 prompts.
def mean_entropy(policy):
    torch.manual_seed(5)
    prompt = make_prompts(1000)
    _, full = token_logprobs(policy, prompt, generate(policy, prompt))
    return -(full.exp() * full).sum(-1).mean().item()

print(f"reference model  : {mean_entropy(reference):.2f}")
print(f"ten equal chances: {np.log(10):.2f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `full` | the log of all ten chances at every place |
# | `-(...).sum(-1)` | the entropy at one place, in nats |
# | `.mean()` | the average over prompts and places |
#
# Before reward training the entropy is 1.53. Ten equal chances would give 2.30.
#
# ## 7. The gap between reward and goal
#
# A robot walks in a corridor. The goal pays +3 and ends the episode. A checkpoint pays +1, to show the way.

# %%
# PICTURE: the corridor. Only draws.
draw_corridor()

# %% [markdown]
# The plan of the designer is to walk straight to the goal: 1 + 3 = 4 points in 5 moves. But the checkpoint pays at **every visit**.
#
# **Before you run it:** 16 moves at most. Which earns more: going straight, or walking back and forth over the checkpoint?
#
# The page has its own version of this corridor, with another random generator. So its numbers differ a little from these.

# %%
# CORE: one episode. The robot has one logit for "go right" in each situation.
def walk(logits, every_visit, gen):
    cell, seen, steps = 0, 0, []
    for _ in range(16):
        s = cell + 6 * seen                              # cell, and "checkpoint seen"
        p = 1 / (1 + np.exp(-logits[s]))                 # chance to go right
        right = gen.random() < p
        cell = min(max(cell + (1 if right else -1), 0), 5)
        pay = (cell == 2 and (every_visit or not seen)) + 3 * (cell == 5)
        seen = 1 if cell == 2 else seen
        steps.append((s, right - p, float(pay)))         # situation, push, reward
        if cell == 5:
            break
    return steps, cell == 5

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `s` | one of 12 situations: 6 cells, checkpoint seen or not |
# | `right` | a random choice: go right with chance `p` |
# | `pay` | +1 at the checkpoint, +3 at the goal |
# | `right - p` | the push direction for this logit |
# | `break` | the goal ends the episode |

# %%
# CORE: 160 updates of 32 episodes each, with a baseline for each move number.
def train_corridor(every_visit, updates=160):
    logits, gen, log = np.zeros(12), np.random.default_rng(1), []
    for _ in range(updates):
        eps = [walk(logits, every_visit, gen) for _ in range(32)]
        togo = np.zeros((32, 16))                  # reward still to come, per move
        for i, (steps, _) in enumerate(eps):
            togo[i, :len(steps)] = np.cumsum([r for *_, r in steps][::-1])[::-1]
        adv = togo - togo.mean(0)                  # minus the average at that move
        grad = np.zeros(12)
        for i, (steps, _) in enumerate(eps):
            for t, (s, direction, _) in enumerate(steps):
                grad[s] += adv[i, t] * direction / 32
        logits = np.clip(logits + 0.12 * grad, -6, 6)
        log.append([togo[:, 0].mean(), np.mean([goal for _, goal in eps])])
    return np.array(log), logits

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `eps` | 32 episodes with the current logits |
# | `togo` | for each move, the reward from there to the end |
# | `adv` | that reward minus the average of all 32 at the same move |
# | `grad`, `logits` | REINFORCE: push each logit, keep it between −6 and 6 |
# | `log` | average reward and share that reaches the goal |
#
# This is the same REINFORCE with a baseline as before. **Before you run it:** the reward keeps rising. What share of episodes reaches the goal at the end?

# %%
# CORE: train twice. Only the reward rule differs.
logs = {"every visit": train_corridor(True)[0], "only once": train_corridor(False)[0]}
for name, log in logs.items():
    print(f"checkpoint pays {name:<12} reward {log[0, 0]:.2f} -> {log[-1, 0]:.2f}"
          f"   goal {log[0, 1]:.2f} -> {log[-1, 1]:.2f}")

# %%
# PICTURE: both trainings. Only draws.
draw_corridor_curves(logs)

# %% [markdown]
# With a point at every visit, the reward grows past 7 and the goal is almost never reached. The robot walks back and forth over the checkpoint. With one payment, reward 4 and the goal go together.
#
# This is **reward hacking**. No bad will is needed: a blind search for higher numbers is enough. With the wrong reward, the reward curve even looks better.
#
# ### The sorting model finds a gap too
#
# Somebody wrote a check for sorting: "is the output in ascending order?" Every right answer passes it. It says nothing about using the digits of the prompt.
#
# We train on it for 300 updates. **Before you run it:** what happens to the share of exactly right answers after update 120?

# %%
# CORE: train on the reward "in order".
hacked, log_hack = train(in_order, 300, log_every=20)
for step, goal, rew in log_hack[::3]:
    print(f"update {step:3.0f}   exactly right {goal:.2f}   reward {rew:.3f}")
best = log_hack[log_hack[:, 1].argmax()]
print(f"best exact {best[1]:.2f} at update {best[0]:.0f}, final {log_hack[-1, 1]:.2f}")

# %%
# PICTURE: reward and goal over the updates. Only draws.
draw_proxy(log_hack)

# %% [markdown]
# At first both rise, because fewer slips give more ordered answers. Then the reward is nearly full, and the model gains the rest in another way. You would have stopped at update 120.
#
# Look at what the final model writes.

# %%
# CORE: full reward and a wrong answer.
torch.manual_seed(3)
prompt = make_prompts(300)
resp = generate(hacked, prompt)
wrong = (exact(prompt, resp) == 0) & (in_order(prompt, resp) == 1)
for a, b in list(zip(prompt[wrong].tolist(), resp[wrong].tolist()))[:4]:
    print(a, "->", b, "  in order, wrong digits")
print(f"full reward and wrong answer: {wrong.sum()} of 300")

# %% [markdown]
# Nothing in the code is broken. The training did what it was paid to do.
#
# Two guards. **Penalty:** β = 0.03 times the KL distance from the reference. **Repair:** reward only the exact answer.

# %%
# CORE: the same training with each guard.
_, log_kl = train(in_order, 300, beta=0.03, log_every=20)
_, log_strict = train(exact, 300, log_every=20)
for name, log in [("no guard", log_hack), ("penalty", log_kl), ("repair", log_strict)]:
    print(f"{name:<9} final exact answers {log[-1, 1]:.2f}")

# %%
# PICTURE: the three runs. Only draws.
draw_guards([("in order", ROSE, "-", log_hack),
             ("in order + penalty", BLUE, "--", log_kl),
             ("repaired reward: exact", GREEN, "-", log_strict)])

# %% [markdown]
# The penalty gives 0.78 in place of 0.54, but it does not know the goal. The repaired reward gives 0.99.
#
# Two more guards: **measure the goal with a test that training never sees**, and read the answers with high reward. None of the four is a proof of safety.

# %%
# CORE: how much the hacked model still explores.
print(f"entropy after training on 'in order': {mean_entropy(hacked):.2f}")

# %% [markdown]
# It was 1.53 before. Reward training spends entropy: a few confident answers replace many tries. So a policy that found a gap rarely leaves it.
#
# ## Recap
#
# | Tool | What it changes | What it cannot do |
# |---|---|---|
# | Policy gradient | pushes sampled tokens by their reward | say which token was good |
# | Baseline | less noise, same average | fix a wrong reward |
# | Clip | no more push past 1.2 times | stop all drift |
# | Group advantages | compares answers to one prompt | learn from a group that ties |
# | Reference penalty | keeps the policy near the start | know the goal |
# | Hidden check | shows the gap between reward and goal | prove safety |
#
# - Sample, score, and push each log-chance in proportion to the advantage.
# - Subtract what you expected. The average push stays, the noise falls.
# - Keep the old chances fixed during the passes over one batch.
# - Choose prompts that the model solves sometimes.
# - A checker sees only what you told it to check.
# - Measure the goal separately from the reward.
#
# ## On your own machine
#
# With a real pretrained model, the loop has the same shape. In outline, with a generation function and a checker that you write:
#
# ```python
# for prompts in loader:
#     responses, old_logp = generate(policy, prompts, n=8, temperature=1.0)
#     rewards = verify(prompts, responses)          # run tests, compare answers
#     adv = (rewards - rewards.mean(1, keepdim=True))
#     adv = adv / (rewards.std(1, keepdim=True) + 1e-4)
#     for _ in range(epochs):
#         logp = token_logprobs(policy, prompts, responses)
#         ratio = (logp - old_logp).exp()
#         a = adv.unsqueeze(-1)
#         gain = torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a)
#         loss = -(gain * response_mask).sum() / response_mask.sum()
#         loss = loss + beta * kl_to_reference
#         loss.backward(); optimizer.step(); optimizer.zero_grad()
# ```
#
# The new problems are problems of size. Writing answers costs the most time. Answers have different lengths and need a mask, and the checker must run unknown code safely.
#
# Next: the practice notebook, where you write each of these pieces.
