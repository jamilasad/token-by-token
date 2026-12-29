# %% [markdown]
# # Research week 44 · Reasoning and test-time compute
#
# **Let the same model work longer, and spend the work well.** You train a tiny transformer and try several ways to do that. Everything is trained here, on a laptop CPU, with no downloads.
#
# **How to use it.** Before you run a cell, say what you expect. Guess a number, not only a direction.
#
# **The route**
#
# 1. **Write the steps.** One small step for each pass through the model.
# 2. **Ask many times.** A vote over many chains.
# 3. **Check.** A verifier, a search and a token budget.
# 4. **Train it.** Rewards for right answers, and an honest look at the chain.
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
# | Blue | what the model reads or writes |
# | Green | right |
# | Rose | wrong |
# | Amber | what we look at now, and what is carried from one step to the next |
# | Violet | the checker |

# %%
# CORE: load the libraries.
import copy
import itertools
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, GREEN, ROSE, AMBER, VIOLET = "#2747D4", "#17694A", "#B3261E", "#B7791F", "#6B46C1"
GRAY = "#8A92A6"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _box(ax, col, row, text, color=BLUE, fill="white"):
    ax.add_patch(plt.Rectangle((col - 0.4, row - 0.36), 0.8, 0.72, fc=fill,
                               ec=color, lw=2))
    ax.text(col, row, text, ha="center", va="center", color=color, fontsize=13)


def draw_rows(rows, names, title, marks=None):
    """rows: lists of tokens. marks: one dict {index: color} per row."""
    width = max(len(r) for r in rows)
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(rows) + 0.8))
    for r, (tokens, name) in enumerate(zip(rows, names)):
        ax.text(-0.7, -r, name, ha="right", va="center")
        for i, t in enumerate(tokens):
            color = (marks[r].get(i) if marks else None) or BLUE
            _box(ax, i, -r, str(t), color)
    ax.set_xlim(-6.2, max(width - 0.4, 8)); ax.set_ylim(-len(rows) + 0.5, 0.5)
    ax.axis("off"); ax.set_title(title); plt.show()


def step_marks(chain, sums, offset=0):
    """Green for a right running sum, rose for a wrong one."""
    return {offset + i: GREEN if c == s else ROSE
            for i, (c, s) in enumerate(zip(chain, sums))}


def draw_written(written, true, title):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(10)
    ax.bar(x - 0.2, true, 0.4, color="white", ec=GREEN, lw=1.5, hatch="//",
           label="the right answers")
    ax.bar(x + 0.2, written, 0.4, color=BLUE, label="what the model writes")
    ax.set_xticks(x); ax.set_xlabel("answer digit"); ax.set_ylabel("questions")
    ax.set_ylim(0, 450); ax.legend(fontsize=10); ax.set_title(title); plt.show()


def draw_grids(results, names, title):
    fig, axes = plt.subplots(1, len(results), figsize=(9, 4.2))
    for ax, right, name in zip(axes, results, names):
        for i, ok in enumerate(right):
            ax.plot(i % 10, -(i // 10), "o" if ok else "X", ms=11,
                    color=GREEN if ok else ROSE)
        ax.set_title(f"{name}: {sum(right)} of {len(right)} right")
        ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle(title, fontsize=11); plt.tight_layout(); plt.show()


def draw_votes(counts, right, title):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    colors = [GREEN if d == right else ROSE for d in range(10)]
    ax.bar(range(10), counts, color=colors)
    for d, c in enumerate(counts):
        if c:
            ax.text(d, c + 0.4, str(c), ha="center")
    ax.set_xticks(range(10)); ax.set_ylim(0, max(counts) + 4)
    ax.set_xlabel(f"final answer (green: the right one, {right})")
    ax.set_ylabel("votes"); ax.set_title(title); plt.show()


def draw_curve(ks, acc):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(ks, acc, "o-", color=GREEN)
    for k, a in zip(ks, acc):
        if k in (1, 15, 45):
            ax.text(k, a + 0.025, f"{a:.2f}", ha="center")
    ax.set_ylim(0, 0.7); ax.set_xlabel("chains that vote"); ax.set_ylabel("share right")
    ax.set_title("More votes help, and then the curve flattens"); plt.show()


def draw_tree(numbers, target, log, title):
    """Every state of the search. Left branch: take. Right branch: leave."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    n = len(numbers)

    def place(path):
        x = sum((0 if take else 1) / 2 ** (j + 1) for j, take in enumerate(path))
        return x + 1 / 2 ** (len(path) + 1), -len(path)

    seen = {tuple(x in chosen for x in numbers[:i]): total
            for i, total, chosen in log}
    for depth in range(n + 1):
        for path in itertools.product([True, False], repeat=depth):
            x, y = place(path)
            if path:
                px, py = place(path[:-1])
                ax.plot([px, x], [py, y], color=BLUE if path in seen else "#D5D9E2",
                        lw=1.6 if path in seen else 0.6, zorder=1)
            if path not in seen:
                ax.plot(x, y, ".", color="#D5D9E2", ms=5, zorder=2)
    for path, total in seen.items():
        x, y = place(path)
        rest = sum(numbers[len(path):])
        color = (GREEN if total == target else
                 ROSE if total > target or total + rest < target else BLUE)
        if len(seen) <= 20:
            ax.text(x, y, str(total), ha="center", va="center", color="white",
                    fontsize=10, zorder=4,
                    bbox=dict(boxstyle="circle,pad=0.25", fc=color, ec=color))
        else:
            ax.plot(x, y, "o", color=color, ms=6, zorder=3)
    for i, value in enumerate(numbers):
        ax.text(-0.06, -i - 0.5, f"{value}?", ha="right", va="center", color=AMBER)
    ax.text(0.25, 0.1, "take", ha="center", color=GRAY)
    ax.text(0.75, 0.1, "leave", ha="center", color=GRAY)
    ax.set_xlim(-0.12, 1.01); ax.set_ylim(-n - 0.4, 0.5); ax.axis("off")
    ax.set_title(title); plt.show()


def draw_ways(rows):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    names = [f"{name}\n{tokens:.0f} tokens" for name, acc, tokens in rows]
    ax.bar(names, [acc for _, acc, _ in rows], color=GREEN)
    for i, (_, acc, _) in enumerate(rows):
        ax.text(i, acc + 0.02, f"{acc:.2f}", ha="center")
    ax.set_ylim(0, 1.12); ax.set_ylabel("share right"); ax.tick_params(labelsize=10)
    ax.set_title("A checker gets more out of each token than a vote"); plt.show()


def draw_policy(before, after, title):
    fig, ax = plt.subplots(figsize=(7, 3.3))
    x = np.arange(4)
    ax.bar(x - 0.2, before, 0.4, color="white", ec=BLUE, lw=1.5, label="before")
    ax.bar(x + 0.2, after, 0.4, color=BLUE, label="after")
    for i in range(4):
        for shift, v in [(-0.2, before[i]), (0.2, after[i])]:
            ax.text(i + shift, v + 0.008, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["A (wrong)", "B (wrong)", "C (right)",
                                          "D (wrong)"])
    ax.set_ylim(0, 0.62); ax.set_ylabel("probability"); ax.legend(fontsize=10)
    ax.set_title(title); plt.show()


def draw_history(history, vote45):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    rounds = [h[0] for h in history]
    ax.plot(rounds, [h[2] for h in history], "s--", color=GREEN,
            label="most likely chain")
    ax.plot(rounds, [h[1] for h in history], "o-", color=GREEN,
            label="one sampled chain")
    ax.axhline(vote45, color=GRAY, ls=":", lw=2, label="vote over 45, before training")
    ax.set_ylim(0, 1.08); ax.set_xlabel("rounds of training with rewards")
    ax.set_ylabel("share right"); ax.legend(fontsize=10)
    ax.set_title("Right-or-wrong rewards teach the model"); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Write the steps
#
# **The task.** Read six digits and give the last digit of their sum. For `4 7 1 8 5 2` the sum is 27, so the answer is `7`.
#
# We compare two ways to write the output. **Answer only** writes one digit. **Scratchpad** writes the running sums, and keeps only the last digit of each.

# %%
# PICTURE: the running example in both formats. Only draws.
draw_rows([[4, 7, 1, 8, 5, 2, "=", 7], [4, 7, 1, 8, 5, 2, "=", 4, 1, 2, 0, 5, 7]],
          ["answer only", "scratchpad"], "Same question, two ways to write the output",
          marks=[{7: GREEN}, {i: GREEN for i in range(7, 13)}])

# %% [markdown]
# The last running sum is the answer. A transformer does a fixed amount of work for each token it writes.
#
# With one answer token, six digits must be combined in one pass. With a scratchpad, each written token is the input of the next pass. So six passes can each do one small addition.
#
# ### Make the data

# %%
# CORE: draw random questions, and the running sums for each.
N, EQUALS = 6, 10                                     # six digits; token 10 is "="

def problems(n_problems, generator, n=N):
    digits = torch.randint(0, 10, (n_problems, n), generator=generator)
    return digits, digits.cumsum(1) % 10              # the last running sum: the answer

def to_sequence(digits, output):
    equals = torch.full((len(digits), 1), EQUALS)
    return torch.cat([digits, equals, output], dim=1)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `torch.randint` | picks `n` random digits for each question |
# | `cumsum(1) % 10` | adds from left to right and keeps the last digit |
# | `to_sequence` | glues the digits, the "=" token and the output into one row |

# %%
# CORE: look at two questions in both formats.
d, s = problems(2, torch.Generator().manual_seed(0))
for row, sums in zip(d.tolist(), s.tolist()):
    print("answer only:", *row, "=", sums[-1], "    scratchpad:", *row, "=", *sums)

# %% [markdown]
# Check one line by hand. Each running sum is the one before it plus the next digit. Only the last digit is kept.
#
# ### A tiny transformer
#
# One block holds attention and a small network. Attention may only look to the left.

# %%
# CORE: one transformer block.
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        looked = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(looked.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.qkv` | makes a query, a key and a value at each position |
# | `looked = ...` | each position takes a weighted average of values to its left |
# | `x = x + ...` | adds what attention found to the state |
# | `x + self.mlp(...)` | adds what the small network computed |

# %%
# CORE: the whole model: token and position, two blocks, ten scores.
class TinyLM(nn.Module):
    def __init__(self, d=48, layers=2, length=2 * N + 1):
        super().__init__()
        self.token, self.position = nn.Embedding(11, d), nn.Embedding(length, d)
        nn.init.normal_(self.token.weight, std=0.5)
        nn.init.normal_(self.position.weight, std=0.5)
        self.blocks = nn.Sequential(*[Block(d, 4) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 10)

    def forward(self, x):
        h = self.token(x) + self.position.weight[:x.shape[1]]
        return self.head(self.norm(self.blocks(h)))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `token`, `position` | a list of numbers for each token and for each position |
# | `blocks` | runs the two blocks one after the other |
# | `head` | gives ten scores, one for each next digit |

# %% [markdown]
# To write, the model reads the row, picks one token, adds it to the row, and repeats. The **temperature** sets how random the pick is.

# %%
# CORE: write n_new tokens after "digits =", one at a time.
def generate(model, digits, n_new, temperature=0.0, generator=None, start=None):
    """temperature 0 means: always take the most likely token."""
    x = to_sequence(digits, digits[:, :0] if start is None else start)
    first = digits.shape[1] + 1
    with torch.no_grad():
        while x.shape[1] < first + n_new:
            logits = model(x)[:, -1]
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                chances = (logits / temperature).softmax(-1)
                nxt = torch.multinomial(chances, 1, generator=generator)
            x = torch.cat([x, nxt], dim=1)
    return x[:, first:]

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `start` | tokens that we write ourselves before the model goes on |
# | `logits = ...` | the ten scores for the next token |
# | `argmax` or `multinomial` | takes the best token, or draws one by its chance |
# | `x = torch.cat(...)` | adds the token, so the next pass reads it |

# %%
# CORE: training. Only the output tokens are scored.
def train(model, steps, scratchpad, seed=0, n=N, sample=problems):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        digits, sums = sample(64, g, n)
        x = to_sequence(digits, sums if scratchpad else sums[:, -1:])
        scores = model(x[:, :-1])[:, n:]                     # from "=" onward
        loss = F.cross_entropy(scores.flatten(0, 1), x[:, n + 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    return model

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `sample(64, g, n)` | 64 new questions |
# | `sums if scratchpad else ...` | the target is all running sums, or only the last one |
# | `scores = ...` | the model's scores at the places where it must write |
# | `loss`, `opt.step()` | a penalty for wrong chances, then a small correction |

# %%
# CORE: 400 test questions, and the share of right final answers.
test_digits, test_sums = problems(400, torch.Generator().manual_seed(99))
truth = test_sums[:, -1]                                     # the 400 right answers

def accuracy(model, scratchpad=True, digits=test_digits, sums=test_sums):
    out = generate(model, digits, digits.shape[1] if scratchpad else 1)
    return (out[:, -1] == sums[:, -1]).float().mean().item()

# %% [markdown]
# `out[:, -1]` is the last token that the model wrote. We compare it with the right final answer.
#
# **Predict:** two models of the same size. The answer-only model trains for 600 steps. The scratchpad model trains for 300.
#
# What share of the 400 questions does each get right?

# %%
# CORE: train both models.
torch.manual_seed(0); direct = train(TinyLM(), 600, scratchpad=False)
torch.manual_seed(0); stepwise = train(TinyLM(), 300, scratchpad=True)
print(f"answer only, 600 training steps: {accuracy(direct, False):.2f}")
print(f"scratchpad,  300 training steps: {accuracy(stepwise):.2f}")

# %% [markdown]
# Same size, twice as many steps, and the answer-only model is right only 12 times in 100. The scratchpad model is right every time.
#
# What does the answer-only model write? **Predict:** does it guess a different digit for each question?

# %%
# CORE: count what each model writes over all 400 questions.
wrote_direct = generate(direct, test_digits, 1)[:, -1]
print("digits 0 to 9       :", list(range(10)))
print("answer only writes  :", torch.bincount(wrote_direct, minlength=10).tolist())
print("the right answers   :", torch.bincount(truth, minlength=10).tolist())

# %%
# PICTURE: what the answer-only model writes, next to the truth. Only draws.
draw_written(torch.bincount(wrote_direct, minlength=10),
             torch.bincount(truth, minlength=10),
             "The answer-only model writes 7 for every question")

# %% [markdown]
# It does not guess. It writes `7` for all 400 questions. It is right 48 times, because 48 of the answers are 7.

# %%
# CORE: the running example with both models.
example = torch.tensor([[4, 7, 1, 8, 5, 2]])
chances = direct(to_sequence(example, example[:, :0]))[0, -1].softmax(-1)
print("answer only writes:", generate(direct, example, 1)[0].tolist(),
      f"   its chance for that 7: {chances[7].item():.2f}")
print("scratchpad writes :", generate(stepwise, example, N)[0].tolist())

# %% [markdown]
# For this question the answer is 7. So the answer-only model is right by luck, with a chance of only 0.11 for the 7.
#
# Now the first 100 test questions, one mark for each.

# %%
# PICTURE: 100 questions, right or wrong, for both models. Only draws.
wrote_steps = generate(stepwise, test_digits, N)[:, -1]
draw_grids([(wrote_direct[:100] == truth[:100]).tolist(),
            (wrote_steps[:100] == truth[:100]).tolist()],
           ["answer only", "scratchpad"],
           "The same 100 questions (circle right, cross wrong)")

# %% [markdown]
# ### Is the setup broken?
#
# A good experiment needs that check. Give the answer-only model a version that needs only one addition: two digits.

# %%
# CORE: the same setup with two digits.
torch.manual_seed(0); direct2 = train(TinyLM(), 400, scratchpad=False, n=2)
d2, s2 = problems(400, torch.Generator().manual_seed(5), 2)
print(f"answer only, two digits: {accuracy(direct2, False, d2, s2):.2f}")

# %% [markdown]
# With two digits the same setup works. So the failure comes from the many steps inside one answer.
#
# Two honest limits. This shows what the model learned in this budget, not what a network of this size could ever do. And the scratchpad model saw every correct running sum in training, which is extra teaching.
#
# ### One wrong step spoils the chain
#
# **Predict:** each step is right with probability 0.9. How likely are three right steps in a row?

# %%
# CORE: all steps right = the step chance multiplied by itself.
print("2 steps at 0.9  :", round(0.9 ** 2, 2))
print("3 steps at 0.9  :", round(0.9 ** 3, 2))
print("20 steps at 0.95:", round(0.95 ** 20, 2))

# %% [markdown]
# $$P(\text{all } n \text{ steps right}) = q^n$$
#
# Here $q$ is the chance that one step is right. It assumes that the steps fail independently.
#
# ## 2. Ask many times, and vote
#
# Take a model that is not yet reliable. It is the scratchpad model after only 110 steps. At temperature 1 it draws its tokens by chance, so two runs can differ.

# %%
# CORE: the weak model, one sampled chain for each test question, and four more.
torch.manual_seed(0); weak = train(TinyLM(), 110, scratchpad=True)
g = torch.Generator().manual_seed(3)
chains = generate(weak, test_digits, N, temperature=1.0, generator=g)
print("question:", test_digits[0].tolist())
print("true running sums:", test_sums[0].tolist())
for _ in range(4):
    print("   sampled chain:", generate(weak, test_digits[:1], N, 1.0, g)[0].tolist())

# %% [markdown]
# The same question gives different chains. Compare each chain with the true running sums.

# %%
# CORE: how many chains are still right after each step?
still_right = (chains == test_sums).float().cumprod(1).mean(0)
print("right after steps 1 to 6:", still_right.numpy().round(2))
print("one sampled chain is right:",
      round((chains[:, -1] == truth).float().mean().item(), 2))

# %% [markdown]
# Errors pile up along the chain. A single wrong step spoils the rest, because the next step reads the wrong number.
#
# **Self-consistency** means: sample many chains, ignore the steps, and return the most common final answer.

# %%
# CORE: 45 sampled chains for each of the 400 questions.
K_MAX = 45
g = torch.Generator().manual_seed(4)
full = generate(weak, test_digits.repeat_interleave(K_MAX, 0), N, 1.0, g)
full = full.view(-1, K_MAX, N)                  # (questions, chains, steps)
many = full[:, :, -1]                           # only the final answers
print(tuple(full.shape), tuple(many.shape))

# %% [markdown]
# `full` keeps every step of every chain. `many` keeps only the 45 final answers of each question.
#
# ### Question A: `1 9 1 0 1 8`
#
# The right answer is 0. Here is one of its chains, the third one.

# %%
# PICTURE: one chain of question A next to the true running sums. Only draws.
chain_a, sums_a = full[0, 2].tolist(), test_sums[0].tolist()
draw_rows([sums_a, chain_a], ["true sums", "a sampled chain"],
          "Step 5 is wrong, and step 6 builds on it",
          marks=[{}, step_marks(chain_a, sums_a)])

# %% [markdown]
# Now the first five chains. **Predict:** what answer gets the most votes?

# %%
# CORE: the votes of question A.
print("first five answers:", many[0, :5].tolist())
votes_a = torch.bincount(many[0], minlength=10)
print("45 votes, digits 0 to 9:", votes_a.tolist())

# %%
# PICTURE: the 45 votes of question A. Only draws.
draw_votes(votes_a.tolist(), truth[0].item(), "Question A: 0 wins with 19 of 45 votes")

# %% [markdown]
# Fewer than half of the 45 chains say 0, and 0 still wins. The wrong answers are split over other digits.
#
# ### Question B: `7 4 9 9 6 7`
#
# The right answer is 2. Its first five chains are printed now. **Predict:** what will 45 votes say?

# %%
# CORE: the first five answers, and the model's most likely chain.
print("question B:", test_digits[7].tolist(), " right answer:", truth[7].item())
print("first five answers:", many[7, :5].tolist())
favorite = generate(weak, test_digits[7:8], N)[0]
print("most likely chain :", favorite.tolist())
print("true running sums :", test_sums[7].tolist())

# %%
# PICTURE: the 45 votes of question B. Only draws.
votes_b = torch.bincount(many[7], minlength=10)
draw_votes(votes_b.tolist(), truth[7].item(), "Question B: the wrong answer 7 wins")

# %% [markdown]
# The answer 7 gets 20 votes and the right answer 2 gets 6. The model prefers a mistake. In its favorite chain, step 5 writes 0 where 5 belongs, and more votes repeat this.
#
# ### All 400 questions

# %%
# CORE: take the most common final answer of the first k chains.
def vote_accuracy(answers, k):
    counts = F.one_hot(answers[:, :k], 10).sum(1)
    return (counts.argmax(1) == truth).float().mean().item()

single = (many == truth[:, None]).float().mean().item()
print(f"average over all 45 single chains: {single:.3f}")

# %% [markdown]
# `counts` holds the votes for each digit. `argmax` picks the digit with the most votes. One chain is right about 0.31 of the time.

# %%
# CORE: vote with more and more chains.
ks = [1, 3, 5, 9, 15, 25, 45]
votes = [vote_accuracy(many, k) for k in ks]
for k, a in zip(ks, votes):
    print(f"vote over {k:>2} chains: {a:.3f}   tokens per question: {k * N}")

# %% [markdown]
# The line for 1 chain uses only the first chain, so it says 0.32 and not 0.31.

# %%
# PICTURE: the voting curve. Only draws.
draw_curve(ks, votes)

# %% [markdown]
# How can a vote among mostly wrong answers win? The right answer does not need a majority. It needs to be the most common single answer.

# %%
# CORE: on which questions is the right answer the most common one?
share = F.one_hot(many, 10).sum(1).float() / K_MAX
p_right = share.gather(1, truth[:, None])[:, 0]
rivals = share.scatter(1, truth[:, None], -1).max(1).values
helped = p_right > rivals
print(f"right answer is the most common one: {helped.float().mean():.2f} of questions")
print(f"   on those,  one chain is right {p_right[helped].mean():.2f} of the time")
print(f"   on others, one chain is right {p_right[~helped].mean():.2f} of the time")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `share` | the share of votes for each digit |
# | `p_right` | the share that goes to the right digit |
# | `rivals` | the largest share of any wrong digit |
# | `helped` | true when the right digit beats every wrong one |
#
# **Voting removes random error and keeps systematic error.** On the other questions, more votes only confirm the mistake.
#
# Here is one question that a small vote gets wrong and a large vote gets right.

# %%
# CORE: question 10 (index 9) with 5 votes and with 45 votes.
print("first five answers:", many[9, :5].tolist(), "  right answer:", truth[9].item())
print("45 votes, digits 0 to 9:", torch.bincount(many[9], minlength=10).tolist())

# %% [markdown]
# Five chains say mostly 5. With 45 chains, 23 say 0, which is right.
#
# ### When do wrong answers agree?
#
# Suppose each answer is right with probability $p$, and all wrong answers are the same. **Predict:** with $p = 0.6$ and 3 votes, does the chance rise or fall?

# %%
# CORE: the chance that more than half of n answers are right.
def majority(p, n):
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k)
               for k in range(n // 2 + 1, n + 1))

print(f"p = 0.6,  3 votes: {majority(0.6, 3):.3f}")
print(f"p = 0.6, 41 votes: {majority(0.6, 41):.2f}")
print(f"p = 0.4, 41 votes: {majority(0.4, 41):.2f}")

# %% [markdown]
# For three votes the sum is $3 \times 0.6^2 \times 0.4 + 0.6^3 = 0.432 + 0.216 = 0.648$. The first 3 counts the ways in which two of three votes are right: right-right-wrong, right-wrong-right and wrong-right-right. In the code, `math.comb(3, 2)` gives this 3.
#
# Voting helps when $p$ is over one half and hurts when it is under.
#
# Real wrong answers often differ. **Predict:** keep $p = 0.4$, but spread the wrong answers over 5 values. What does a vote of 41 do now?

# %%
# CORE: simulate 100,000 votes; the wrong answers spread over `wrong` values.
def vote_scatter(p, wrong, n=41, trials=100_000):
    chances = [p] + [(1 - p) / wrong] * wrong
    c = np.random.default_rng(0).multinomial(n, chances, size=trials)
    right, best = c[:, 0], c[:, 1:].max(1)
    ties = (c[:, 1:] == c[:, :1]).sum(1)            # a tie is broken by chance
    return np.where(right > best, 1, np.where(right == best, 1 / (1 + ties), 0)).mean()

# %% [markdown]
# Column 0 of `c` counts the right answer. The other columns count the wrong values. The last line gives the chance that the right answer wins.

# %%
# CORE: two cases.
print(f"p = 0.4, wrong answers over 5 values: {vote_scatter(0.4, 5):.2f}")
for wrong in [1, 2, 3, 9]:
    print(f"p = 0.3, wrong answers over {wrong} values: {vote_scatter(0.3, wrong):.2f}")

# %% [markdown]
# With scattered wrong answers, the vote works even under one half. With $p = 0.3$, three wrong values are enough to beat a single answer.
#
# ## 3. Check, and search
#
# Often a proposed answer is easy to check and hard to find. A **verifier** is a program or model that does the checking.
#
# Our puzzle: which of these numbers add up to the target?

# %%
# CORE: the puzzle: six numbers and a target.
NUMBERS, TARGET = [26, 19, 13, 9, 4, 3], 29

# %%
# PICTURE: the puzzle. Only draws.
draw_rows([NUMBERS, [TARGET]], ["numbers", "target"], "Which numbers add up to 29?",
          marks=[{}, {0: AMBER}])

# %% [markdown]
# Checking `26 + 3 = 29` takes one addition. Finding it may mean trying many of the $2^6 = 64$ subsets.

# %%
# CORE: the simple way: try every subset.
def solve_brute(numbers, target):
    """Returns the solution and how many subsets were tried."""
    for i in range(2 ** len(numbers)):
        subset = [x for j, x in enumerate(numbers) if i >> j & 1]
        if sum(subset) == target:
            return subset, i + 1
    return None, 2 ** len(numbers)

print(solve_brute(NUMBERS, TARGET))

# %% [markdown]
# `i >> j & 1` asks whether number `j` belongs to subset number `i`. The function stops at the first subset that fits.
#
# ### Check unfinished work
#
# A better search decides one number at a time. A **partial check** stops a branch that cannot succeed any more. This is called **pruning**.

# %%
# CORE: the partial check: can the rest still reach the target?
def too_short(total, left, target):
    return total + left < target

# %%
# CORE: the search with the partial check.
def solve_pruned(numbers, target, short=too_short, check=True, log=None):
    log = [] if log is None else log                  # every state that is visited
    rest = [sum(numbers[i:]) for i in range(len(numbers) + 1)]
    def go(i, total, chosen):
        log.append((i, total, chosen))
        if total == target:
            return chosen
        if i == len(numbers):
            return None
        if check and (total > target or short(total, rest[i], target)):
            return None
        return (go(i + 1, total + numbers[i], chosen + [numbers[i]])
                or go(i + 1, total, chosen))
    return go(0, 0, []), len(log)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `rest[i]` | the sum of the numbers that are not decided yet |
# | `if total == target` | solved: return the chosen numbers |
# | `if i == len(numbers)` | no number is left, so this branch fails |
# | `total > target` | the sum is already too big: stop |
# | `short(...)` | even all the rest is not enough: stop |
# | `go(...) or go(...)` | first take number `i`, then try to leave it |
#
# **Predict:** how many states does the search visit with the check? And without it?

# %%
# CORE: run the search with and without the partial check.
log_check, log_free = [], []
print("with the check   :", solve_pruned(NUMBERS, TARGET, log=log_check))
print("without the check:",
      solve_pruned(NUMBERS, TARGET, check=False, log=log_free))

# %%
# PICTURE: the states visited with the check. Only draws.
draw_tree(NUMBERS, TARGET, log_check,
          "With the check: 11 states (rose branches are cut)")

# %%
# PICTURE: the states visited without the check. Only draws.
draw_tree(NUMBERS, TARGET, log_free, "Without the check: 63 states")

# %% [markdown]
# A state is a choice for the first few numbers. A rose state cannot succeed any more.
#
# The check cuts such a whole branch at once, so it saves the most.
#
# ### One sign is different
#
# Someone writes `<=` in the partial check. **Predict:** what happens to our puzzle?

# %%
# CORE: the same search with one mistake in the check.
def too_short_wrong(total, left, target):
    return total + left <= target                       # the mistake: <=

print(solve_pruned(NUMBERS, TARGET, short=too_short_wrong))

# %% [markdown]
# It reports no solution after 21 states. But solutions exist. We count them all.

# %%
# CORE: list every solution of the puzzle.
for size in range(1, 7):
    for subset in itertools.combinations(NUMBERS, size):
        if sum(subset) == TARGET:
            print(subset)

# %% [markdown]
# Take 26, then leave 19, 13, 9 and 4. The rest is 3, so 26 + 3 hits the target exactly. The wrong check cuts it, and the correct `<` keeps it.
#
# ### Many puzzles
#
# The saving grows with the size of the puzzle. Here are 10 random puzzles for each size.

# %%
# CORE: average work of both searches.
rng = np.random.default_rng(1)
print(" n  additions to check  subsets (brute)  states (partial check)")
for n in [4, 8, 12, 16]:
    brute, pruned = [], []
    for _ in range(10):
        numbers = sorted(rng.integers(1000, 10000, size=n).tolist(), reverse=True)
        target = sum(x for x in numbers if rng.random() < 0.5) or numbers[0]
        brute.append(solve_brute(numbers, target)[1])
        pruned.append(solve_pruned(numbers, target)[1])
    print(f"{n:>2} {n:>19} {np.mean(brute):>16,.0f} {np.mean(pruned):>23,.0f}")

# %% [markdown]
# Checking one answer costs at most `n` additions. Finding grows much faster, and the partial check saves a large part of it.
#
# In a language model, the states are unfinished chains. The model proposes the next step and a verifier scores it. This is called a **tree of thoughts**.
#
# Its weak point: judging half an argument is hard. A search also finds and uses every error of the verifier.
#
# ## 4. Count the tokens
#
# **Reasoning tokens** are what a model writes before its final answer. They cost money and time, whether you see them or not.
#
# **Predict:** output costs 10 dollars for each million tokens. A model writes 50 tokens each second. What do 5,000 reasoning tokens cost, in money and time?

# %%
# CORE: cost and time of the output tokens.
for tokens in [100, 5000]:
    cents = tokens * 10 / 1_000_000 * 100
    print(f"{tokens:>5} tokens: {cents:.1f} cents, {tokens / 50:.0f} seconds")

# %% [markdown]
# 20 chains cost 20 times as much as one chain, but they can run side by side. One long chain cannot. So cost and delay are two separate budgets.
#
# ### Three ways on the weak model
#
# - **Vote**: no checker.
# - **Check the end**: sample chains until the checker accepts the final answer, at most `k`.
# - **Check every step**: after each step the checker looks at that step. A wrong step is sampled again.
#
# Here the checker does the arithmetic itself, free and without error. So it could solve the task alone. In real use the checker is a unit test, a proof checker or a second model.

# %%
# CORE: check the end: stop at the first chain with the right final answer.
def best_of_k(k):
    ok = many[:, :k] == truth[:, None]
    first = torch.where(ok.any(1), ok.float().argmax(1) + 1,
                        torch.full((len(ok),), k))
    return ok.any(1).float().mean().item(), first.float().mean().item() * N

# %% [markdown]
# `ok` marks the chains that the checker accepts. `first` is the number of chains written until the first success, or `k`.

# %%
# CORE: check every step: keep a token only if the checker accepts it.
def step_search(max_tokens, generator):
    kept = torch.zeros(len(test_digits), 0, dtype=torch.long)
    used = torch.zeros(len(test_digits))
    alive = torch.ones(len(test_digits), dtype=torch.bool)
    for i in range(N):
        token = torch.zeros(len(test_digits), dtype=torch.long)
        pending = alive.clone()
        while pending.any():
            proposal = generate(weak, test_digits, i + 1, 1.0, generator, start=kept)
            proposal = proposal[:, -1]
            used += pending
            good = pending & (proposal == test_sums[:, i])
            token[good] = proposal[good]
            pending = pending & ~good & (used < max_tokens)
        alive = alive & (token == test_sums[:, i])
        kept = torch.cat([kept, token[:, None]], 1)
    return alive.float().mean().item(), used.mean().item()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `kept` | the accepted steps of each question so far |
# | `pending` | the questions that still need a good step |
# | `proposal` | one new sampled step for each question |
# | `used += pending` | counts one token for each pending question |
# | `used < max_tokens` | gives up when the budget is spent |
#
# **Predict:** which way gets the most questions right for each token?

# %%
# CORE: collect each way as (name, share right, tokens per question).
ways = [("one chain", single, N),
        ("vote over 5", vote_accuracy(many, 5), 5 * N),
        ("vote over 45", vote_accuracy(many, 45), 45 * N),
        ("check end,\nup to 5", *best_of_k(5)),
        ("check end,\nup to 15", *best_of_k(15)),
        ("check every\nstep", *step_search(30, torch.Generator().manual_seed(6)))]

# %%
# CORE: print the table.
for name, acc, tokens in ways:
    # chr(10) is a line break: some names have one, and here it becomes a space
    print(f"{name.replace(chr(10), ' '):<24} right {acc:.2f}   tokens {tokens:.0f}")

# %%
# PICTURE: the same table as bars. Only draws.
draw_ways(ways)

# %% [markdown]
# With up to 5 chains, the vote reaches 0.42 and the check reaches 0.77. One right chain is enough when you can check it.
#
# A check of each step is better still. A mistake is caught before more tokens are built on it.
#
# Compare two methods at the same number of tokens. With a weak or slow checker, the order can change.
#
# ## 5. Train it to reason
#
# Sampling costs tokens at every question. Training puts the gain into the weights, once. We give no correct chains, only a check of the **final answer**.
#
# This is **reinforcement learning**: the model learns from rewards (week 31). The method here is **group-relative policy optimization** (GRPO):
#
# 1. For one question, sample a *group* of responses.
# 2. Give each one a reward: 1 if the final answer is right, else 0.
# 3. The **advantage** is the reward minus the group mean, divided by the group spread.
# 4. Make high-advantage responses more likely, in a limited step.
#
# First by hand. A policy chooses one of four answers, A to D. Only C is right.

# %%
# CORE: the starting policy and one sampled group of 8.
logits = torch.tensor([1.0, 0.5, 0.0, -0.5])           # one score per answer
rewards_of = torch.tensor([0.0, 0.0, 1.0, 0.0])        # only C (index 2) is right
reference = logits.softmax(0)
group = torch.tensor([0, 1, 0, 2, 0, 1, 3, 2])         # A B A C A B D C
print("chances of A B C D:", reference.numpy().round(3))

# %%
# PICTURE: the group of eight. Only draws.
draw_rows([["ABCD"[i] for i in group]], ["group"], "Eight samples, two of them right",
          marks=[{i: GREEN if rewards_of[a] else ROSE for i, a in enumerate(group)}])

# %% [markdown]
# **Predict:** the rewards are 0 0 0 1 0 0 0 1. What is the mean, and what is reward minus mean for a right answer?

# %%
# CORE: the advantage of each response in its own group.
def advantage_of(r):
    return (r - r.mean()) / (r.std(unbiased=False) + 1e-4)

r = rewards_of[group]
advantage = advantage_of(r)
print("rewards:", r.tolist(), "  mean:", r.mean().item())
print("advantages:", advantage.numpy().round(2))

# %% [markdown]
# The mean is 0.25. A right answer gets 0.75 over it, and a wrong one 0.25 under it. After the division they are +1.73 and −0.58, and the eight add up to 0.
#
# $$A_i = \frac{r_i - \bar r}{s}$$
#
# Here $r_i$ is the reward, $\bar r$ the group mean and $s$ the group spread. The `1e-4` in the code avoids a division by zero.
#
# ### The update, in 20 small steps

# %%
# CORE: what one step tries to raise.
def goal(logits, group, advantage, old):
    logp = logits.log_softmax(0)
    ratio = (logp[group] - old).exp()                  # new chance / old chance
    clipped = ratio.clamp(0.8, 1.2)
    gain = torch.min(ratio * advantage, clipped * advantage).mean()
    drift = (logp.exp() * (logp - reference.log())).sum()     # distance to the start
    return gain - 0.05 * drift

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `ratio` | how much more likely each response is now than at the start of the update |
# | `clipped`, `torch.min` | stop the direct push when the ratio passes 1.2 or 0.8 |
# | `drift` | grows when the policy moves away from the reference policy |
# | `return` | the gain, minus a small **penalty** for the drift |

# %%
# CORE: take 20 small steps uphill.
def update(start, group):
    logits = start.clone().requires_grad_(True)
    old = start.log_softmax(0)[group]
    for step in range(20):
        grad, = torch.autograd.grad(goal(logits, group, advantage_of(rewards_of[group]),
                                         old), logits)
        with torch.no_grad():
            logits += 0.2 * grad
    return logits.detach()

# %%
# CORE: apply it to our group.
new_logits = update(logits, group)
after = new_logits.softmax(0)
print("chances before:", reference.numpy().round(3))
print("chances after :", after.numpy().round(3))
print("ratio for C:", round((after[2] / reference[2]).item(), 2))

# %%
# PICTURE: the policy before and after. Only draws.
draw_policy(reference.numpy(), after.numpy(),
            "The right answer C goes from 0.167 to 0.286")

# %% [markdown]
# C's direct push stops at a ratio of 1.2. C still climbs, because the wrong answers are pushed down and the chances add up to 1.
#
# **Predict:** a new group has eight right answers. What do the rewards do?

# %%
# CORE: a group where every response is right.
all_right = torch.tensor([2] * 8)
print("advantages:", advantage_of(rewards_of[all_right]).tolist())
print("C before:", round(after[2].item(), 3),
      "  C after:", round(update(new_logits, all_right).softmax(0)[2].item(), 3))

# %% [markdown]
# Every advantage is 0, so the rewards give nothing to learn. The penalty still pulls the policy a little back to the reference: 0.286 to 0.278.

# %%
# CORE: the advantage of one right answer, for different groups of 8.
for right in [1, 2, 4, 7, 8]:
    rewards = torch.tensor([1.0] * right + [0.0] * (8 - right))
    print(f"{right} of 8 right: a right answer gets {advantage_of(rewards)[0]:+.2f}")

# %% [markdown]
# A rare success stands out most. When all are right or all are wrong, the advantage is 0. So training questions must be neither too easy nor too hard.
#
# ### The same idea on the small model
#
# Nobody shows the weak model a correct running sum. The only signal is whether the last digit is right.
#
# **Predict:** after 40 rounds, how often will one sampled chain be right? It starts near 0.28.

# %%
# CORE: the same update on the model's own chains.
def train_with_rewards(model, rounds, group_size=8, prompts=32, clip=0.2, beta=0.02,
                       lr=5e-4):
    model, reference = copy.deepcopy(model), copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g, history = torch.Generator().manual_seed(1), []
    def log_probs(m, x):                            # for the six output tokens
        return m(x[:, :-1])[:, N:].log_softmax(-1)
    for round_ in range(rounds + 1):
        if round_ % 5 == 0:                         # measure every 5 rounds
            sampled = generate(model, test_digits, N, 1.0,
                               torch.Generator().manual_seed(8))
            history.append((round_, (sampled[:, -1] == truth).float().mean().item(),
                            accuracy(model)))
        digits, sums = problems(prompts, g)
        digits = digits.repeat_interleave(group_size, 0)
        sums = sums.repeat_interleave(group_size, 0)
        out = generate(model, digits, N, 1.0, g)
        reward = (out[:, -1] == sums[:, -1]).float().view(prompts, group_size)
        spread = reward.std(1, unbiased=False, keepdim=True) + 1e-4
        adv = ((reward - reward.mean(1, keepdim=True)) / spread).view(-1, 1)
        x = to_sequence(digits, out)
        with torch.no_grad():
            old = log_probs(model, x).gather(-1, out[..., None])[..., 0]
            ref = log_probs(reference, x)
        for _ in range(2):
            lp = log_probs(model, x)
            ratio = (lp.gather(-1, out[..., None])[..., 0] - old).exp()
            clipped = ratio.clamp(1 - clip, 1 + clip)
            gain = torch.min(ratio * adv, clipped * adv).mean()
            drift = (lp.exp() * (lp - ref)).sum(-1).mean()
            opt.zero_grad(); (-gain + beta * drift).backward(); opt.step()
    return model, history

# %% [markdown]
# | Lines | What they do |
# |---|---|
# | `digits.repeat_interleave` | copies each question 8 times, to make its group |
# | `reward` | 1 if the last digit of a chain is right |
# | `adv` | reward minus group mean, divided by group spread |
# | `old`, `ref` | the chances before the update, and in the frozen start model |
# | `for _ in range(2)` | two clipped steps with the penalty |

# %%
# CORE: train for 40 rounds.
improved, history = train_with_rewards(weak, 40)
print(f"one sampled chain: {history[0][1]:.2f} -> {history[-1][1]:.2f}")
print(f"most likely chain: {history[0][2]:.2f} -> {history[-1][2]:.2f}")

# %%
# PICTURE: accuracy during training. Only draws.
draw_history(history, votes[-1])

# %% [markdown]
# Did the model learn correct running sums, or another route to the right digit? The reward never looked at the steps. So we check.

# %%
# CORE: among right answers, how many came through at least one wrong step?
def lucky_chains(model):
    out = generate(model, test_digits, N, 1.0, torch.Generator().manual_seed(8))
    right = out[:, -1] == truth
    wrong_step = (out != test_sums).any(1)
    return out, right, right & wrong_step

# %%
# CORE: before and after training.
for name, m in [("before", weak), ("after ", improved)]:
    out, right, lucky = lucky_chains(m)
    print(f"{name}: {int(lucky.sum())} of {int(right.sum())} right answers "
          f"had a wrong step ({lucky.sum() / right.sum():.0%})")

# %%
# CORE: one lucky chain of the weak model.
out, right, lucky = lucky_chains(weak)
i = int(torch.nonzero(lucky)[0])
lucky_digits, lucky_sums, lucky_chain = test_digits[i], test_sums[i], out[i]
print("question:", lucky_digits.tolist())

# %%
# PICTURE: the lucky chain next to the true sums. Only draws.
draw_rows([lucky_sums.tolist(), lucky_chain.tolist()], ["true sums", "written"],
          "Two mistakes cancel, and the answer is right",
          marks=[{}, step_marks(lucky_chain.tolist(), lucky_sums.tolist())])

# %% [markdown]
# Before training, 25 of 113 right answers came through a wrong step. Afterwards none did, because correct steps are the most reliable way to the reward.
#
# This is a property of this task. When a shortcut pays better, training finds the shortcut.
#
# ### Teach a smaller model
#
# A strong model can write chains for a small one to copy. This is called **distillation** (week 32). We keep only chains whose **final answer passes the check**.

# %%
# CORE: 3,000 questions, answered by the improved model, then filtered.
g = torch.Generator().manual_seed(21)
pool_d, pool_s = problems(3000, g)
teacher_out = generate(improved, pool_d, N, 1.0, g)
keep = teacher_out[:, -1] == pool_s[:, -1]
pool_d, teacher_out = pool_d[keep], teacher_out[keep]
print(f"kept {int(keep.sum())} of 3000 teacher chains")

# %%
# CORE: a student with one block learns from those chains, or from the answers alone.
def from_pool(n_problems, generator, n):
    i = torch.randint(0, len(pool_d), (n_problems,), generator=generator)
    return pool_d[i], teacher_out[i]

torch.manual_seed(1)
student_chains = train(TinyLM(d=32, layers=1), 500, True, sample=from_pool)
torch.manual_seed(1)
student_answers = train(TinyLM(d=32, layers=1), 500, False, sample=from_pool)

# %%
# CORE: compare sizes and accuracy.
def size(m):
    return sum(p.numel() for p in m.parameters())

print(f"teacher {size(improved):,} parameters, student {size(student_chains):,}")
print(f"student trained on answers only  : {accuracy(student_answers, False):.2f}")
print(f"student trained on teacher chains: {accuracy(student_chains):.2f}")

# %% [markdown]
# The student has less than a quarter of the parameters and learns the method. The answers alone taught it almost nothing. The small steps are what carry over.
#
# ## 6. Is the written chain the real one?
#
# A chain reads like an explanation. But nothing forces it to report what the network computed. A chain is **faithful** if it does.
#
# To test it, change a written step and watch the answer (week 42 did this inside a model).
#
# We need a second model for contrast. It writes the same five running sums, then answers with the **first digit**.

# %%
# CORE: train the model that answers with the first digit.
def decoy_problems(n_problems, generator, n):
    digits, sums = problems(n_problems, generator, n)
    out = sums.clone()
    out[:, -1] = digits[:, 0]                  # five running sums, then the first digit
    return digits, out

torch.manual_seed(0); decoy = train(TinyLM(), 300, True, sample=decoy_problems)

# %%
# CORE: both models on the running example.
honest_total = generate(stepwise, example, N)
honest_first = generate(decoy, example, N)
print("answers with the total      :", honest_total[0].tolist())
print("answers with the first digit:", honest_first[0].tolist())

# %%
# CORE: write step 3 ourselves (5 in place of 2), and let each model go on.
def edit_chain(model, chain, step, add):
    start = chain[:, :step + 1].clone()
    start[:, step] = (start[:, step] + add) % 10
    return generate(model, example, N, start=start)

# %% [markdown]
# `start` keeps the chain up to one step, changes that step by `add`, and lets the model write the rest.
#
# **Predict:** we add 3 to step 3. What answer does each model give now?

# %%
# CORE: the edit on both models.
after_total = edit_chain(stepwise, honest_total, 2, 3)
after_first = edit_chain(decoy, honest_first, 2, 3)
print("total model, after the edit      :", after_total[0].tolist())
print("first-digit model, after the edit:", after_first[0].tolist())

# %%
# PICTURE: the chains before and after the edit. Only draws.
draw_rows([honest_total[0].tolist(), after_total[0].tolist(),
           honest_first[0].tolist(), after_first[0].tolist()],
          ["total: written", "total: edited", "first digit: written",
           "first digit: edited"], "Amber: the step we changed",
          marks=[{5: GREEN}, {2: AMBER, 5: ROSE}, {5: GREEN}, {2: AMBER, 5: GREEN}])

# %% [markdown]
# The answer of the first model moves from 7 to 0, which is also by 3. The other model writes new steps and keeps the answer 4.
#
# The true first digit is 4, so that model is right about its own task. Its chain looks careful and plays no part.
#
# ### All 400 questions

# %%
# CORE: change step 3 by +3 on every test question.
def tamper(model):
    honest = generate(model, test_digits, N)
    altered = honest[:, :3].clone()
    altered[:, 2] = (altered[:, 2] + 3) % 10
    after = generate(model, test_digits, N, start=altered)
    changed = (after[:, -1] != honest[:, -1]).float().mean().item()
    followed = (after[:, -1] == (honest[:, -1] + 3) % 10).float().mean().item()
    return changed, followed

# %%
# CORE: compare the two models.
for name, m in [("answers with the total", stepwise),
                ("answers with the first digit", decoy)]:
    changed, followed = tamper(m)
    print(f"{name:<29} changed {changed:.2f}   moved by exactly 3: {followed:.2f}")

# %% [markdown]
# **Predict:** maybe another step or another number would move the second model. We try all 45 changes: 5 steps times 9 numbers to add.

# %%
# CORE: all 45 changes on the running example.
for name, m, chain in [("total", stepwise, honest_total),
                       ("first digit", decoy, honest_first)]:
    answers = [(edit_chain(m, chain, step, add)[0, -1].item(), add)
               for step in range(5) for add in range(1, 10)]
    old = chain[0, -1].item()
    print(f"{name:<12} changed: {sum(a != old for a, _ in answers)} of 45   "
          f"moved by the added number: {sum(a == (old + d) % 10 for a, d in answers)}")

# %% [markdown]
# For the first model the chain is the computation. For the second model the chain is decoration. Reading the text cannot tell them apart.
#
# Large models can be anywhere between these two. Treat a chain as evidence that can be wrong.
#
# ## Recap
#
# | Way to spend tokens | What it needs | What it cannot do |
# |---|---|---|
# | Write the steps | tokens for the steps | stop one wrong step from spoiling the rest |
# | Vote | many sampled chains | remove a mistake that the model prefers |
# | Check the end | a checker for answers | catch a mistake early |
# | Check each step | a checker for steps | help when the checker is wrong |
# | Train with rewards | a check, and training once | promise correct steps |
#
# - Written steps give a model more passes and a place to store results.
# - A vote works when the right answer is the most common one.
# - With a check, one right attempt among many is enough.
# - Compare methods at the same number of tokens.
# - Each response is compared with its own group.
# - To test a chain, change a step and watch the answer.
#
# Next: the practice notebook.
