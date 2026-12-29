# %% [markdown]
# # Week 50 · Capstone II: build
#
# Last week you made a plan. This week you build. We follow the first building days of the two worked projects.
#
# **Positions** is a training run. **Handbook** is an application that answers questions. One rule leads the whole week: **always have something that runs**.
#
# **How to use it.** Before you run a cell, say what you expect. Then run it and compare.
#
# **The route**
#
# | Stop | Sections |
# |---|---|
# | 1 · Connect | 1. Connect everything on day one |
# | 2 · Compare and record | 2. One change at a time · 3. A run you can repeat |
# | 3 · Repair and decide | 4. The loss does not move · 5. The answer is wrong · 6. Half of the time is gone |
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for tables and pictures | Run it once. Skip reading it. |
#
# **Each color has one meaning**
#
# | Color | Meaning |
# |---|---|
# | Green | works, healthy, helps |
# | Rose | wrong, a fault, too late |
# | Amber | the active step, a warning |
# | Blue | the plan, the learned table, the data that is passed on |
# | Violet | notes and records: config, log, journal |
#
# Everything runs on a laptop CPU in less than a minute.

# %%
# CORE: load the libraries and fix the random seeds.
import copy
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, asdict, replace
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)

# %% [markdown]
# These lines load the tools. The seeds make random numbers come out the same in every run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
GREEN, ROSE, AMBER = "#17694A", "#B3261E", "#B7791F"
BLUE, VIOLET, GRAY = "#2747D4", "#6B46C1", "#8A92A6"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "legend.frameon": False})


def table(records):
    print(f"{'run':10s}{'position':10s}{'lr':>8s}{'seed':>5s}{'steps':>6s}"
          f"{'loss':>8s}{'len 16':>8s}{'len 32':>8s}{'sec':>6s}")
    for r in records:
        c = r["config"]
        print(f"{r['id']:10s}{c['position']:10s}{c['lr']:8.4f}{c['seed']:5d}"
              f"{c['steps']:6d}{r['log'][-1]['loss']:8.3f}{r['test'][16]:8.3f}"
              f"{r['test'][32]:8.3f}{r['seconds']:6.1f}")


def draw_two_ways():
    parts = ["data", "method", "score", "record", "table"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for row, y in enumerate((1.6, 0)):
        for i, name in enumerate(parts):
            done = row == 1 or i == 0
            ax.add_patch(plt.Rectangle((i * 1.5, y), 1.1, 0.7, lw=2,
                         fc="white", ec=BLUE if done else GRAY,
                         ls="-" if done else "--"))
            ax.text(i * 1.5 + 0.55, y + 0.35, name, ha="center", va="center",
                    color=BLUE if done else GRAY)
            if row == 1 and i < 4:
                ax.annotate("", xy=(i * 1.5 + 1.48, y + 0.35),
                            xytext=(i * 1.5 + 1.12, y + 0.35),
                            arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
    ax.text(0, 2.45, "Way 1: make one part good, then start the next",
            color=ROSE)
    ax.text(0, 0.85, "Way 2: five poor parts, connected on day one", color=GREEN)
    ax.set_xlim(-0.1, 7.2); ax.set_ylim(-0.15, 2.75); ax.axis("off")
    ax.set_title("Only connected parts can print a first row")
    plt.tight_layout(); plt.show()


def draw_batch(x_row, y_row):
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for place, (a, b) in enumerate(zip(x_row, y_row), start=1):
        ax.text(place, 1, LETTERS[a], ha="center", va="center", fontsize=14,
                bbox=dict(boxstyle="square,pad=0.35", fc="white", ec=BLUE))
        ax.text(place, 0, "." if b == -100 else LETTERS[b], ha="center",
                va="center", fontsize=14,
                bbox=dict(boxstyle="square,pad=0.35", fc="white", ec=BLUE))
    ax.annotate("", xy=(2.8, 0.27), xytext=(1.2, 0.73),
                arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2))
    ax.text(0.3, 1, "input", ha="right", va="center")
    ax.text(0.3, 0, "target", ha="right", va="center")
    ax.set_xlim(-1.2, len(x_row) + 0.6); ax.set_ylim(-0.4, 1.4); ax.axis("off")
    ax.set_title("The target is the letter from two places before")
    plt.tight_layout(); plt.show()


def draw_changes():
    fig, ax = plt.subplots(figsize=(8, 2.1))
    for i in range(6):
        ax.add_patch(plt.Rectangle((i, 0), 0.85, 0.7,
                     fc=GREEN if i == 0 else "#E8E9EE", ec="none"))
        ax.text(i + 0.42, 0.35, "helps" if i == 0 else "nothing", ha="center",
                va="center", color="white" if i == 0 else "black")
        ax.text(i + 0.42, -0.3, f"change {i + 1}", ha="center")
    ax.set_xlim(-0.1, 6); ax.set_ylim(-0.5, 0.8); ax.axis("off")
    ax.set_title("Six changes: one helps, five do nothing")
    plt.tight_layout(); plt.show()


def draw_credit(sizes, one_seed, many_seeds):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    spots = np.arange(len(sizes))
    for shift, values, color, label in [(-0.2, one_seed, AMBER, "1 seed"),
                                        (0.2, many_seeds, VIOLET, "16 seeds")]:
        ax.bar(spots + shift, values, width=0.38, color=color, label=label)
        for x, v in zip(spots + shift, values):
            ax.text(x, v + 0.02, f"{v:.0%}", ha="center", fontsize=10)
    ax.set_xticks(spots)
    ax.set_xticklabels([f"{s} at a time" for s in sizes])
    ax.set_ylim(0, 1.05); ax.set_ylabel("share of projects with wrong credit")
    ax.set_title("More seeds cannot separate mixed changes")
    ax.legend(loc="upper left")
    plt.tight_layout(); plt.show()


def draw_nine(records):
    colors = {"none": GRAY, "learned": BLUE, "rotary": GREEN}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for row, r in enumerate(records):
        c, v = r["config"], r["test"][32]
        ax.barh(row, v, color=colors[c["position"]], height=0.65)
        ax.text(v + 0.012, row, f"{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(range(len(records)))
    ax.set_yticklabels([f"{r['config']['position']}, seed {r['config']['seed']}"
                        for r in records])
    ax.invert_yaxis(); ax.set_xlim(0, 1.12)
    ax.set_xlabel("accuracy at length 32")
    ax.set_title("Rotary is far ahead, and one of its seeds is weaker")
    plt.tight_layout(); plt.show()


def draw_curves(curves, title):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for label, curve, color in curves:
        ax.plot(curve, color=color, lw=2,
                label=f"{label} (ends at {curve[-1]:.3f})")
    ax.axhline(math.log(12), color=GRAY, ls=":", label="ln 12")
    ax.set_xlabel("step"); ax.set_ylabel("loss on one batch")
    ax.set_ylim(-0.1, 3.3); ax.set_title(title)
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    plt.tight_layout(); plt.show()


def draw_sweep(records):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for row, r in enumerate(records):
        loss = r["log"][-1]["loss"]
        ax.barh(row, min(loss, 3.5), color=GREEN if loss < 0.2 else ROSE,
                height=0.65)
        note = f"{loss:.3f}" + ("  (bar is cut)" if loss > 3.5 else "")
        ax.text(min(loss, 3.5) + 0.05, row, note, va="center", fontsize=10)
    ax.set_yticks(range(len(records)))
    ax.set_yticklabels([f"lr {r['config']['lr']:g}" for r in records])
    ax.invert_yaxis(); ax.set_xlim(0, 4.8)
    ax.set_xlabel("loss after 150 steps")
    ax.set_title("A wide middle range works, both ends fail")
    plt.tight_layout(); plt.show()


def draw_stages(scores, title):
    stages = ["right passage\nfound", "fact is in\nthe prompt", "answer\nis right"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    spots = np.arange(3)
    width = 0.8 / len(scores)
    for n, (label, values) in enumerate(scores):
        x = spots + (n - (len(scores) - 1) / 2) * width
        colors = [GREEN if v == 8 else ROSE for v in values]
        ax.bar(x, values, width=width * 0.92, color=colors)
        for xi, v in zip(x, values):
            text = f"{label}\n{v} of 8" if label else f"{v} of 8"
            ax.text(xi, v + 0.2, text, ha="center", fontsize=10)
    ax.set_xticks(spots); ax.set_xticklabels(stages)
    ax.set_ylim(0, 10.5); ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_title(title)
    plt.tight_layout(); plt.show()


def draw_hours(plan, actual, ratio):
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for row, (name, hours) in enumerate(plan):
        ax.barh(row - 0.2, hours, height=0.38, color=BLUE)
        real = actual.get(name, hours * ratio)
        done = name in actual
        ax.barh(row + 0.2, real, height=0.38, color=AMBER if done else "white",
                ec=AMBER, hatch=None if done else "///")
        ax.text(max(hours, real) + 0.15, row, f"{hours:g} → {real:.1f} h",
                va="center", fontsize=10)
    ax.set_yticks(range(len(plan))); ax.set_yticklabels([n for n, _ in plan])
    ax.invert_yaxis(); ax.set_xlim(0, 10.5)
    ax.set_xlabel("hours (blue: plan, amber: real, striped: forecast)")
    ax.set_title("What is left will take longer than planned", loc="left")
    plt.tight_layout(); plt.show()


def draw_ends(cases, budget):
    fig, ax = plt.subplots(figsize=(8.4, 2.8))
    for row, (name, end) in enumerate(cases):
        ax.barh(row, end, color=GREEN if end <= budget else ROSE, height=0.6)
        ax.text(0.6, row, f"ends at hour {end:.1f}", va="center", color="white")
    ax.axvline(budget, color=AMBER, lw=2, ls="--")
    ax.set_yticks(range(len(cases))); ax.set_yticklabels([n for n, _ in cases])
    ax.invert_yaxis(); ax.set_xlim(0, 45)
    ax.set_xlabel(f"hour when the project ends (dashed line: {budget} h)")
    ax.set_title("A new idea can push the end past the limit", loc="left")
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Connect everything on day one
#
# The plan has eight tasks. In which order do you build? There are two ways.

# %%
# PICTURE: two ways to build five parts.
draw_two_ways()

# %% [markdown]
# Before you run anything, decide: which first version is best?
#
# 1. A perfect data loader.
# 2. A trained model without a test.
# 3. Data, a poor model, a score and one table row.
# 4. A report without numbers.
#
# We build both projects and then answer.
#
# ### Positions: the settings
#
# A **config** is one object with every setting of a run. Section 3 explains why. For now, read it as a list of choices.

# %%
# CORE: every setting of a run, and a short name computed from the settings.
@dataclass(frozen=True)            # frozen: cannot be edited after the run
class Config:
    position: str = "learned"      # "none", "learned" or "rotary"
    vocab: int = 12
    back: int = 2                  # the answer is the symbol this many steps earlier
    train_len: int = 16
    d: int = 32
    lr: float = 1e-2
    steps: int = 250
    batch: int = 64
    seed: int = 0

def run_id(cfg):                   # same settings, same name
    text = json.dumps(asdict(cfg), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:8]

base = Config()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `class Config` | holds all settings, each with a usual value |
# | `json.dumps(asdict(cfg), ...)` | writes the settings as one line of text |
# | `hashlib.sha256(...)[:8]` | turns that text into a name of 8 characters |
# | `base = Config()` | the settings that we start from |
#
# ### Positions: the data
#
# The model reads random symbols. At each place it must name the symbol from two places before.

# %%
# CORE: make random sequences and their targets.
LETTERS = "abcdefghijkl"                              # a letter for each of the 12 symbols

def make_batch(cfg, n, length, gen):
    x = torch.randint(0, cfg.vocab, (n, length), generator=gen)
    y = torch.full_like(x, -100)                      # -100 is ignored by the loss
    y[:, cfg.back:] = x[:, :-cfg.back]
    return x, y

x, y = make_batch(base, 2, 10, torch.Generator().manual_seed(3))

# %% [markdown]
# `x` holds 2 sequences of 10 symbols. `y` is `x` moved two places to the right. The figure shows the first sequence, with letters for the symbols.

# %%
# PICTURE: one input and its target.
draw_batch(x[0].tolist(), y[0].tolist())

# %% [markdown]
# ### Positions: the model
#
# The model is one attention layer. It has a switch for the **position scheme**: none, a learned table, or rotary (week 19). Rotary turns each query and key by an angle that grows with its place.

# %%
# CORE: rotary positions. Turn each pair of numbers by place * speed.
def rotate(h, offset=0):
    n, d = h.shape[-2], h.shape[-1]
    freq = 100.0 ** (-torch.arange(0, d, 2) / d)
    angle = (torch.arange(n) + offset)[:, None] * freq   # (n, d/2)
    a, b = h[..., 0::2], h[..., 1::2]
    out = torch.empty_like(h)
    out[..., 0::2] = a * angle.cos() - b * angle.sin()
    out[..., 1::2] = a * angle.sin() + b * angle.cos()
    return out

# %% [markdown]
# `offset` moves all places by the same amount. We use it in section 3 to test this function.

# %%
# CORE: the whole model, one attention layer.
class TinyAttention(nn.Module):
    def __init__(self, cfg, max_len=64):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d)
        self.pos = nn.Embedding(max_len, cfg.d) if cfg.position == "learned" else None
        self.q, self.k, self.v = (nn.Linear(cfg.d, cfg.d, bias=False) for _ in range(3))
        self.out = nn.Linear(cfg.d, cfg.vocab)

    def forward(self, x):
        n = x.shape[1]
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(n))
        q, k = self.q(h), self.k(h)
        if self.cfg.position == "rotary":
            q, k = rotate(q), rotate(k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.cfg.d)
        future = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        weights = scores.masked_fill(future, float("-inf")).softmax(-1)
        return self.out(h + weights @ self.v(h))

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `self.tok` | a learned vector for each symbol |
# | `self.pos` | the learned position table, one row for each place |
# | `q, k` | what each place asks for, and what it offers |
# | `masked_fill(future, ...)` | a place cannot look at later places |
# | `self.out(...)` | one score for each of the 12 symbols |
#
# ### Positions: the score
#
# We test on 400 fixed sequences of length 16 and 400 of length 32. Training uses only length 16.

# %%
# CORE: two frozen test sets, and the share of right answers on each.
def frozen_tests(cfg):
    return {n: make_batch(cfg, 400, n, torch.Generator().manual_seed(9000 + n))
            for n in (16, 32)}

@torch.no_grad()
def evaluate(model, tests):
    model.eval()
    result = {}
    for length, (x, y) in tests.items():
        scored = y != -100
        right = model(x).argmax(-1)[scored] == y[scored]
        result[length] = right.float().mean().item()
    model.train()
    return result

# %% [markdown]
# `scored` keeps only the places that have a target. The mean of the right answers is the **accuracy**.
#
# ### Positions: the runner
#
# The runner is in three small pieces and one loop. First: build the model, the optimizer and the random generator.

# %%
# CORE: everything a run starts with. The seed comes first.
def make_parts(cfg):
    torch.manual_seed(cfg.seed)
    model = TinyAttention(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(1000 + cfg.seed)
    return model, opt, gen

# %% [markdown]
# `gen` is the random generator that makes the training data. It has its own seed. Second: one training step.

# %%
# CORE: one training step. It returns the loss and the gradient norm.
def train_step(model, opt, x, y):
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
    opt.zero_grad()
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()
    opt.step()
    return loss.item(), norm

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `cross_entropy(...)` | how wrong the guesses are, as one number |
# | `loss.backward()` | computes a gradient for every weight |
# | `clip_grad_norm_(..., inf)` | only measures the size of the gradient, cuts nothing |
# | `opt.step()` | changes the weights |
#
# Third: a **checkpoint**. It is a saved copy of everything that a run needs to go on.

# %%
# CORE: save and load a checkpoint.
def save_checkpoint(model, opt, gen, step, log):
    return copy.deepcopy(dict(model=model.state_dict(), opt=opt.state_dict(),
                              gen=gen.get_state(), step=step, log=log))

def load_checkpoint(ckpt, model, opt, gen):
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(copy.deepcopy(ckpt["opt"]))
    gen.set_state(ckpt["gen"])
    return ckpt["step"], list(ckpt["log"])

# %% [markdown]
# Four things are saved besides the log: weights, optimizer state, generator state and step number. Now the loop that connects the pieces.

# %%
# CORE: one run, from a config to a record.
def run(cfg, resume=None, log_every=25, save_at=()):
    model, opt, gen = make_parts(cfg)
    start, log, ckpts, t0 = 0, [], {}, time.time()
    if resume is not None:
        start, log = load_checkpoint(resume, model, opt, gen)
    for step in range(start, cfg.steps):
        if step in save_at:
            ckpts[step] = save_checkpoint(model, opt, gen, step, log)
        x, y = make_batch(cfg, cfg.batch, cfg.train_len, gen)
        loss, norm = train_step(model, opt, x, y)
        if step % log_every == 0 or step == cfg.steps - 1:
            log.append(dict(step=step, loss=loss, grad_norm=norm))
    return dict(id=run_id(cfg), config=asdict(cfg), log=log,
                test=evaluate(model, frozen_tests(cfg)),
                seconds=time.time() - t0, checkpoints=ckpts, model=model)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `make_parts(cfg)` | a fresh model, optimizer and generator |
# | `load_checkpoint(...)` | only for a run that goes on from a saved step |
# | `log.append(...)` | writes one line of the **run log** every 25 steps |
# | `return dict(...)` | the **record**: name, config, log, scores, time |
#
# ### The first row
#
# All parts exist. We train for only 5 steps.
#
# `table(records)` stands with the drawing tools. It prints one row for each record: its name, its settings, the last loss, the score at both lengths and the run time.
#
# Before you run it: pure guessing gives 1 of 12, about 0.083. What will the model score after 5 steps?

# %%
# CORE: the smallest version, from nothing to one row.
table([run(replace(base, steps=5))])

# %% [markdown]
# The model scores 0.175 at length 16 and 0.123 at length 32. That is bad, and it is complete. Data, model, score, record and table all work.
#
# The column `sec` is the run time. It differs on every machine.
#
# Now the same chain runs for the full 250 steps. Before you run it: which of the two scores will rise more?

# %%
# CORE: the same chain, with more steps.
table([run(base)])

# %% [markdown]
# Length 16 rose more: it reaches 1.000. Length 32 reaches only 0.526.
#
# The second number is the question of the project.
#
# ### Handbook: the data
#
# The tool gets a question. It returns an answer and the passage that the answer comes from.

# %%
# CORE: the eight passages of the handbook.
handbook = {
    "leave-1": "Full-time staff receive 25 days of paid leave each year. "
               "Unused days expire at the end of March.",
    "sick-1": "If you are ill, tell your manager before 9 in the morning. "
              "A doctor's note is needed after three days.",
    "travel-1": "Book trains through the travel desk. "
                "First class is allowed for journeys longer than four hours.",
    "travel-2": "Send the receipt within 30 days of your trip. "
                "Hotel costs are refunded up to 140 euros per night.",
    "laptop-1": "Keep your laptop locked when you leave the desk. "
                "Report a lost laptop to the security team within one hour.",
    "access-1": "Use the password manager for shared accounts. "
                "Passwords must have at least 14 characters.",
    "pay-1": "Salaries are paid on the 25th. "
             "If that is a weekend, payment arrives on the Friday before.",
    "remote-1": "Agree on home days with your team. "
                "You may work from home up to three days a week.",
}
for name, text in handbook.items():
    print(f"[{name}] {text[:58]}...")

# %% [markdown]
# The printout shows only the start of each passage, to save space. Next come eight test questions. Each has the right passage and a few words that a right answer must contain.

# %%
# CORE: the eight test cases: question, right passage, needed words.
cases = [
    ("How many days of paid leave do I get each year?", "leave-1", "25"),
    ("When is a doctor's note needed?", "sick-1", "three days"),
    ("Is first class allowed on journeys?", "travel-1", "four hours"),
    ("How much of the hotel costs are refunded per night?", "travel-2", "140"),
    ("Where do I report a lost laptop?", "laptop-1", "security team"),
    ("How many characters must passwords have?", "access-1", "14"),
    ("When are salaries paid?", "pay-1", "25th"),
    ("How many days a week may I work from home?", "remote-1", "three days"),
]
for question, passage, needed in cases:
    print(f"{passage:9s} {needed:14s} {question}")

# %% [markdown]
# Small common words say little about the topic. We drop them before we compare texts.

# %%
# CORE: the words of a text, without the common ones.
STOP = set("a an the of to is are be do does i you my your we it in on at for and or "
           "if can may how what when where who with by from that this must many much "
           "have get".split())

def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}

print(sorted(words("When is a doctor's note needed?")))

# %% [markdown]
# Only the words that carry the topic stay. The lone `s` comes from `doctor's`.
#
# ### Handbook: the mock model
#
# A **mock** stands in for a real model. It is free and always gives the same output. It can only use what is in the prompt.

# %%
# CORE: pick the sentence in the prompt that shares most words with the question.
def mock_model(prompt):
    context, question = prompt.split("QUESTION:")
    best, source, best_score = None, None, 0
    for line in context.splitlines():
        m = re.match(r"\[([\w-]+)\] (.*)", line)
        if not m:
            continue
        for sentence in re.split(r"(?<=\.)\s+", m.group(2)):
            score = len(words(sentence) & words(question))
            if score > best_score:
                best, source, best_score = sentence, m.group(1), score
    return json.dumps({"answer": best or "I could not find this in the handbook.",
                       "source": source})

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `prompt.split("QUESTION:")` | separates the passages from the question |
# | `re.match(...)` | reads the passage name and its text from a line |
# | `re.split(...)` | cuts the text into sentences |
# | `len(words(...) & words(...))` | counts the shared words |
# | `json.dumps(...)` | returns the reply as text, like a real model |
#
# ### Handbook: four stages
#
# The tool is a list of **stages**. Each stage reads from a dictionary and adds to it.

# %%
# CORE: the four stages, each in its simplest form.
def retrieve(s):
    q = words(s["question"])
    ranked = sorted(handbook, key=lambda i: -len(q & words(handbook[i])))
    return {"passages": ranked[:s["k"]]}

def build_prompt(s):
    lines = [f"[{i}] {handbook[i]}"[:s["max_chars"]] for i in s["passages"]]
    return {"prompt": "Answer from the passages.\n" + "\n".join(lines)
                      + "\nQUESTION: " + s["question"]}

def generate(s):
    return {"raw": mock_model(s["prompt"])}

def parse(s):
    out = json.loads(s["raw"])
    return {"answer": out["answer"], "source": out["source"]}

# %% [markdown]
# | Stage | Reads | Adds |
# |---|---|---|
# | `retrieve` | the question | the best `k` passage names |
# | `build_prompt` | names, `max_chars` | the prompt |
# | `generate` | the prompt | the raw reply |
# | `parse` | the raw reply | answer and source |
#
# One function runs the stages in order. It also records what each stage added and how long it took. This record is the **trace** (industry week 44).

# %%
# CORE: run all stages for one question and keep a trace.
STAGES = [retrieve, build_prompt, generate, parse]
SETTINGS = {"k": 3, "max_chars": 80}

def ask(question, settings=SETTINGS, stages=STAGES):
    state, trace = {"question": question, **settings}, []
    for stage in stages:
        t0 = time.perf_counter()
        added = stage(state)
        ms = 1000 * (time.perf_counter() - t0)
        trace.append(dict(stage=stage.__name__, ms=ms, added=added))
        state.update(added)
    return state, trace

state, trace = ask("When are salaries paid?")
print("answer:", state["answer"], "| source:", state["source"])
for t in trace:
    print(f"  {t['stage']:13s}{t['ms']:6.2f} ms   adds {list(t['added'])}")

# %% [markdown]
# The first question already gets a right answer with its source. One question is not a score. So we add the score on day one as well.

# %%
# CORE: run all eight cases and check three things in each.
def evaluate_app(settings=SETTINGS, stages=STAGES):
    rows = []
    for question, passage, needed in cases:
        s, _ = ask(question, settings, stages)
        rows.append(dict(question=question, answer=s["answer"],
                         retrieved=passage in s["passages"],
                         in_prompt=needed in s["prompt"],
                         correct=needed in s["answer"]))
    return rows

def summary(rows):
    return {k: f"{sum(r[k] for r in rows)}/{len(rows)}"
            for k in ("retrieved", "in_prompt", "correct")}

before = evaluate_app()
print(summary(before))

# %% [markdown]
# | Key | The question it answers |
# |---|---|
# | `retrieved` | Is the right passage among the chosen ones? |
# | `in_prompt` | Are the needed words in the prompt? |
# | `correct` | Are the needed words in the answer? |
#
# Only 2 of 8 answers are right. The result is poor, and it is complete. We repair it in section 5.
#
# **Which first version is best?** Number 3: data, a poor model, a score and one table row.
#
# | Part | Positions, day one | Handbook, day one |
# |---|---|---|
# | Data | random symbols | eight passages, eight questions |
# | Method | one attention layer, 5 steps | word overlap, mock model |
# | Check | accuracy at two lengths | right passage, right fact |
# | Output | one row in a table | answer, source and one score line |
#
# A useful rule: at the end of the second working day, one command goes from nothing to a number.
#
# **Keep this:** first a poor version of every part. Then improve one part at a time.
#
# **Now yours.** Name the poorest version of each part of your project. Replace the text.

# %%
# CORE: your five parts for day one (replace these).
my_day_one = {
    "data": "20 questions that I wrote by hand",
    "method": "count shared words",
    "score": "share of right passages",
    "record": "one line in a text file",
    "table": "one printed row",
}
for part, first_version in my_day_one.items():
    print(f"{part:7s} {first_version}")

# %% [markdown]
# ## 2. One change at a time
#
# Everything is connected. Now you improve it. How do you know what helped?
#
# Decide first. You made three changes on one day, and the score rose by two points.
#
# Which change helped? Could one of them have made it worse?
#
# You cannot know which one helped. Yes, one of them could have made it worse.
#
# A small simulation shows the size of the problem. Six changes exist. Only one helps.

# %%
# PICTURE: the six changes.
draw_changes()

# %% [markdown]
# We imagine 600 projects. Each project tests the changes in groups. It picks the group with the best score, then credits one change in that group.
#
# Every score has noise. An **effect** of 2 means that the real gain is 2 times the noise of one seed. More seeds make the noise smaller.
#
# The next cell is a random number generator. The lesson page uses the same one, so both show the same numbers. You do not need to read its arithmetic.

# %%
# CORE: a small random generator, the same as on the lesson page.
class PageRandom:
    def __init__(self, seed):
        self.s = seed
    def uniform(self):                      # a number from 0 to 1
        self.s += 0x6D2B79F5
        s = self.s & 0xFFFFFFFF
        t = ((s ^ (s >> 15)) * (s | 1)) & 0xFFFFFFFF
        t ^= (t + (t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF
        return (t ^ (t >> 14)) / 4294967296
    def normal(self):                       # bell-shaped noise, spread 1
        u, v = self.uniform(), self.uniform()
        return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)

# %% [markdown]
# Now the simulation itself. Change 1 is the one that helps.

# %%
# CORE: in how many projects does a useless change get the credit?
def wrong_rate(group, effect, seeds, projects=600):
    r, wrong = PageRandom(1000 * group + 17), 0
    for _ in range(projects):
        scores = [(effect if g == 0 else 0) + r.normal() / math.sqrt(seeds)
                  for g in range(6 // group)]        # group 0 holds the helpful one
        best = scores.index(max(scores))
        pick = best * group + int(r.uniform() * group)   # guess inside the group
        wrong += pick != 0
    return wrong / projects

print(f"one change per test, 1 seed: wrong in {wrong_rate(1, 2.0, 1):.0%}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `r.normal() / math.sqrt(seeds)` | noise, smaller with more seeds |
# | `6 // group` | how many groups the six changes make |
# | `scores.index(max(scores))` | the group with the best score |
# | `int(r.uniform() * group)` | guesses one change inside that group |
# | `wrong += pick != 0` | counts a project with wrong credit |
#
# With one change per test and one seed, the credit is wrong in 24% of the projects. Noise alone does that.
#
# Before you run it: all six changes go into one test. How often is the credit wrong? About 24%, never, or about 82%?

# %%
# CORE: groups of 1, 2, 3 and 6 changes, with 1 seed and with 16 seeds.
sizes = [1, 2, 3, 6]
one_seed = [wrong_rate(m, 2.0, 1) for m in sizes]
many_seeds = [wrong_rate(m, 2.0, 16) for m in sizes]
for m, a, b in zip(sizes, one_seed, many_seeds):
    print(f"{m} at a time:   1 seed {a:5.0%}   16 seeds {b:5.0%}")

# %% [markdown]
# All six together gives 82%. The test shows that something helps. Which change it is, remains a guess.

# %%
# PICTURE: wrong credit for each group size.
draw_credit(sizes, one_seed, many_seeds)

# %% [markdown]
# With 16 seeds, one change at a time is never wrong here. Six at a time stays at 82%. There are two problems, mixed changes and noise.
#
# Now a smaller effect, only half of the noise. Before you run it: do seeds help when you test one change at a time?

# %%
# CORE: a small effect, one change at a time.
for seeds in (1, 4, 16):
    print(f"effect 0.5, {seeds:2d} seeds: wrong in {wrong_rate(1, 0.5, seeds):.0%}")
print(f"effect 2.0,  4 seeds: wrong in {wrong_rate(1, 2.0, 4):.1%}")

# %% [markdown]
# Yes. The rate falls from 73% with 1 seed to 24% with 16 seeds. This error comes from noise, so seeds repair it.
#
# How many seeds do you need? Guess a number for an effect of 1.

# %%
# CORE: the first number of seeds with less than 10% wrong credit.
for seeds in range(1, 17):
    rate = wrong_rate(1, 1.0, seeds)
    if rate < 0.10:
        print(f"{seeds} seeds: wrong in {rate:.1%}")
        break

# %% [markdown]
# Seven seeds, in these 600 projects. But this count has noise, too. So we count again with 20,000 projects.

# %%
# CORE: the same count with many more projects.
for seeds in (7, 8):
    print(f"{seeds} seeds: wrong in {wrong_rate(1, 1.0, seeds, projects=20000):.1%}")

# %% [markdown]
# With 20,000 projects, 7 seeds are still over 10%, and 8 seeds are under it. So a careful person takes 8.
#
# Two changes may depend on each other. Then run all four combinations: neither, only A, only B, both.
#
# Such a planned experiment changes several things in a pattern. That is different from three changes in one run because it is late.
#
# **Check yourself.** You changed two things and ran 20 seeds.
#
# The gain is much larger than the noise. What do you know?
#
# Answer: the two together help. You do not know which one, and one of them might even do harm.
#
# **Keep this:** more seeds repair only the noise.
#
# ## 3. A run you can repeat
#
# You will have dozens of runs. In two weeks you will not remember them.
#
# Three things give a run its identity: the config, the **seed** and the run name. Before you run it: two configs differ only in the seed. Do they get the same name?

# %%
# CORE: the config of the base run, and its name.
print(run_id(base), asdict(base))
print(run_id(Config(seed=1)), "is a different run, because only the seed differs")

# %% [markdown]
# No, the names differ. If a setting is not in the config, you will not remember it in week 51.
#
# ### Can the runner be trusted?
#
# It makes two promises. The same config gives the same numbers. A run that stops and goes on ends like a run without a stop.

# %%
# CORE: run twice, then stop at step 30 and go on.
short = replace(base, steps=60)
first = run(short, save_at=(30,))
second = run(short)
resumed = run(short, resume=first["checkpoints"][30])
print("same config, same loss: ", first["log"][-1]["loss"] == second["log"][-1]["loss"])
print("resumed run, same loss: ",
      first["log"][-1]["loss"] == resumed["log"][-1]["loss"])

# %% [markdown]
# Both lines say `True`. Now a checkpoint with one part missing: the state of the random generator. The run then gets a fresh generator, as a new program would.
#
# Before you run it: will the final loss still be the same?

# %%
# CORE: a run with a mistake. The generator state is lost.
forgot = dict(first["checkpoints"][30])
forgot["gen"] = torch.Generator().manual_seed(1000 + short.seed).get_state()
broken_run = run(short, resume=forgot)
print(f"without a stop   {first['log'][-1]['loss']:.6f}")
print(f"generator lost   {broken_run['log'][-1]['loss']:.6f}")
print("same loss:", first["log"][-1]["loss"] == broken_run["log"][-1]["loss"])

# %% [markdown]
# No. After step 30 the run sees other training data. Exact equality holds on one machine with one set of library versions.
#
# ### Test the rotary part
#
# A fault in the rotary code could look like a result. So test it before you train with it. Moving all places by the same amount must not change any score.

# %%
# CORE: two properties that rotary positions must have.
q, k = torch.randn(6, 32), torch.randn(6, 32)
here = rotate(q) @ rotate(k).T
shifted = rotate(q, offset=17) @ rotate(k, offset=17).T
same = torch.allclose(here, shifted, atol=1e-4)
lengths = torch.allclose(rotate(q).norm(dim=-1), q.norm(dim=-1), atol=1e-5)
print("scores unchanged by a common shift:", same)
print("lengths unchanged by the rotation: ", lengths)

# %% [markdown]
# Both tests pass. A turn changes the direction of a vector and not its length.
#
# ### The first real comparison
#
# Decide first. Config 1 has position "learned" and seed 0.
#
# Config 2 has position "rotary" and seed 1. How many things differ? What would you change?
#
# Two things differ. Use the same seed for both.
#
# Now three position schemes with three seeds each. Before you run it: which scheme scores highest at length 32? Do all its seeds agree?

# %%
# CORE: nine runs. Only the position scheme and the seed differ.
comparison = [run(replace(base, position=p, seed=s))
              for p in ("none", "learned", "rotary") for s in (0, 1, 2)]
table(comparison)

# %%
# PICTURE: accuracy at length 32 in all nine runs.
draw_nine(comparison)

# %% [markdown]
# Rotary scores highest. Seed 0 gives 0.993 and seed 1 gives 1.000.
#
# Seed 2 gives only 0.905. With one seed you would not know this.

# %%
# CORE: mean, lowest and highest accuracy at length 32.
for p in ("none", "learned", "rotary"):
    vals = [r["test"][32] for r in comparison if r["config"]["position"] == p]
    print(f"{p:8s} mean {np.mean(vals):.3f}   "
          f"lowest {min(vals):.3f}   highest {max(vals):.3f}")

# %% [markdown]
# The gap between learned and rotary is far larger than the spread over seeds. Week 51 turns that sentence into an interval.
#
# A small function guards against mixed changes. It lists the settings that differ between two runs.

# %%
# CORE: which settings differ between two runs?
def differences(a, b):
    return {k: (a["config"][k], b["config"][k])
            for k in a["config"] if a["config"][k] != b["config"][k]}

print("learned vs rotary, seed 0, differs in:",
      differences(comparison[3], comparison[6]))

# %% [markdown]
# One entry is what you want. Before you run it: what does the function print for the pair that you decided about?

# %%
# CORE: the same check on a pair with two differences.
pair = differences(comparison[3], comparison[7])
print("differs in:", pair)
if len(pair) != 1:
    print(f"STOP: {len(pair)} settings differ. Do not compare these two runs.")

# %% [markdown]
# Two entries mean that you may credit one change with the effect of the other.
#
# ### Run log and journal
#
# The **run log** is written by the program. Here is a part of one.

# %%
# CORE: the first and the last three lines of the log of one run.
record = comparison[6]                       # rotary, seed 0
print("run", record["id"])
for line in record["log"][:3] + record["log"][-3:]:
    print(f"  step {line['step']:3d}   loss {line['loss']:.3f}"
          f"   gradient norm {line['grad_norm']:.3f}")

# %% [markdown]
# The **journal** is written by you, on the same day. It has four fields: what you asked, what you changed, what happened and what you decided.
#
# The first entry is about the learning rate. Its runs are check 5 in section 4.

# %%
# CORE: a journal with two entries.
journal = []

def note(question, change, result, decision):
    journal.append(dict(entry=len(journal) + 1, question=question, change=change,
                        result=result, decision=decision))

def mean_score(position, length):
    return np.mean([r["test"][length] for r in comparison
                    if r["config"]["position"] == position])

note("Is the learning rate sensible?", "lr from 1e-4 to 1, 150 steps",
     "1e-2 lies in the good range", "keep 1e-2 for all schemes")
note("Does rotary survive double length?", "position: learned to rotary, 3 seeds",
     f"length 32: {mean_score('learned', 32):.2f} to {mean_score('rotary', 32):.2f}",
     "run 5 seeds in week 51, then write")
for e in journal:
    print(f"{e['entry']}. {e['question']}\n   changed: {e['change']}\n"
          f"   result:  {e['result']}\n   next:    {e['decision']}")

# %% [markdown]
# The log lets you repeat a run. The journal lets you remember why you made it.
#
# **Check yourself.** You set the seed to 0 and get 0.993 every time. What does this show?
#
# Answer: the result can be repeated. Only other seeds show how sure you can be.
#
# **Keep this:** same settings and same seed, same result.
#
# ## 4. The loss does not move
#
# One day the loss does not move. Where do you look first?
#
# Go through five checks in the same order. Here they run on a healthy model, so that you know what healthy looks like.
#
# Decide first. There are 12 equally likely answers, and the model knows nothing.
#
# What loss do you expect? What does it mean if you see 0.4 before training?
#
# The loss is ln 12, about 2.48. A value of 0.4 means that the answer leaks into the input.
#
# ### Check 1. Read one batch

# %%
# CORE: print the data as the model gets it, in readable letters.
x, y = make_batch(base, 2, 10, torch.Generator().manual_seed(3))
for row_x, row_y in zip(x, y):
    print("input :", " ".join(LETTERS[i] for i in row_x))
    print("target:", " ".join("." if i == -100 else LETTERS[i] for i in row_y))

# %% [markdown]
# Each target letter stands two places after the same input letter. The dots have no target.
#
# ### Check 2. The loss before training
#
# Before you run it: will it be exactly ln 12?

# %%
# CORE: the loss of a model that has not trained.
torch.manual_seed(0)
fresh = TinyAttention(base)
x, y = make_batch(base, 256, 16, torch.Generator().manual_seed(3))
loss0 = F.cross_entropy(fresh(x).flatten(0, 1), y.flatten(), ignore_index=-100).item()
print(f"loss at the start {loss0:.3f}    ln(12) = {math.log(12):.3f}")

# %% [markdown]
# No. It is 2.837, a little more than ln 12. The starting weights already make mild guesses, and they are wrong.
#
# That is fine here. A value of 10 would not be.
#
# ### Check 3. Learn one batch by heart
#
# Take eight sequences and train on nothing else. A working model can memorize them, so the loss must come close to zero. The next cell can also plant a fault.

# %%
# CORE: mix the targets once, among all places that have a target.
def mix_labels(y):
    mixed = y.clone()
    scored = y != -100
    gen = torch.Generator().manual_seed(5)
    order = torch.randperm(int(scored.sum()), generator=gen)
    mixed[scored] = y[scored][order]
    return mixed

# %% [markdown]
# The function keeps the same letters and gives them to other places. It uses its own random generator.

# %%
# CORE: train on one batch of 8 sequences, with or without a fault.
def overfit_one_batch(break_it=None, steps=200):
    torch.manual_seed(0)
    model = TinyAttention(base)
    x, y = make_batch(base, 8, 16, torch.Generator().manual_seed(4))
    if break_it == "labels mixed once":
        y = mix_labels(y)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(steps):
        target = y
        if break_it == "labels reshuffled every step":
            target = torch.where(y == -100, y, torch.randint(0, 12, y.shape))
        loss = F.cross_entropy(model(x).flatten(0, 1), target.flatten(),
                               ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        if break_it == "gradients thrown away":
            opt.zero_grad()
        opt.step()
        losses.append(loss.item())
    return losses

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `make_batch(base, 8, 16, ...)` | the one batch: 8 sequences of length 16 |
# | `torch.randint(0, 12, ...)` | new random targets at every step: a fault |
# | second `opt.zero_grad()` | deletes the gradients before the step: a fault |
# | `losses.append(...)` | keeps the loss of every step |
#
# Before you run it: which of the three curves reaches zero?

# %%
# CORE: the healthy model and two faults.
healthy = overfit_one_batch()
reshuffled = overfit_one_batch("labels reshuffled every step")
thrown = overfit_one_batch("gradients thrown away")

# %%
# PICTURE: the three loss curves.
draw_curves([("healthy", healthy, GREEN), ("new labels each step", reshuffled, AMBER),
             ("no gradients", thrown, ROSE)],
            "Only the healthy model learns the batch")

# %% [markdown]
# Only the green curve comes close to zero. With new labels each step, the loss stays near ln 12, because nothing stable exists to learn. With no gradients, the line is flat.
#
# The lesson page shows this check on a different network, with 16 points. Its numbers differ from these.
#
# Now a harder case. The targets are mixed **once**, before training, so they are wrong but stable. Before you run it: does the loss stay near 2.48, or does it fall?

# %%
# CORE: wrong labels that stay the same.
mixed_once = overfit_one_batch("labels mixed once")
for step in (0, 50, 100, 199):
    print(f"step {step:3d}   healthy {healthy[step]:.3f}   "
          f"mixed once {mixed_once[step]:.3f}")

# %%
# PICTURE: correct labels against labels mixed once.
draw_curves([("healthy", healthy, GREEN), ("labels mixed once", mixed_once, ROSE)],
            "Wrong labels can be learned by heart too")

# %% [markdown]
# The loss falls, only more slowly. A network can memorize wrong answers. So this test does not find wrong labels: read the data as well (check 1).
#
# ### Check 4. Gradient norms
#
# Compute one number for each group of weights. Look for zeros, and for numbers that differ very much in size. Before you run it: does every row of the position table get a gradient?

# %%
# CORE: one gradient step on the fresh model, and the size of each gradient.
loss = F.cross_entropy(fresh(x).flatten(0, 1), y.flatten(), ignore_index=-100)
fresh.zero_grad()
loss.backward()
for name, p in fresh.named_parameters():
    print(f"{name:14s} gradient norm {p.grad.norm().item():.4f}"
          f"   weight norm {p.detach().norm().item():6.2f}")
rows = fresh.pos.weight.grad.norm(dim=1)
print(f"position rows with a gradient: {(rows > 0).sum().item()} of {len(rows)}"
      f"  (the training length is 16)")

# %% [markdown]
# No group has a zero. But only 16 of 64 rows of the position table get a gradient. The other rows stay random, and this is why the learned table fails at length 32.
#
# ### Check 5. Sweep the learning rate
#
# Try learning rates far apart, with short runs. Before you run it: which one ends with the lowest loss?

# %%
# CORE: seven learning rates, 150 steps each.
sweep = [run(replace(base, lr=lr, steps=150))
         for lr in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0)]
table(sweep)

# %%
# PICTURE: the final loss for each learning rate.
draw_sweep(sweep)

# %% [markdown]
# The lowest loss is at 0.01 and 0.03: both print 0.000.
#
# At 0.0001 the run has hardly started: the loss is 2.648. From 0.001 to 0.03 it works.
#
# At 0.1 the loss is 2.208, and at 1 it is 28.079. Our 0.01 is in the good range, so we keep it.
#
# The order of these five checks is a recommendation of this course.
#
# **Check yourself.** The loss on one batch falls to 0.001. Which of these faults can still be there?
#
# 1. The weights are never updated.
# 2. The gradient is always 0.
# 3. The learning rate is far too high.
# 4. The targets are equal to the inputs.
#
# Answer: number 4. Copying is easy to learn.
#
# **Keep this:** a small batch must be learned by heart. If not, the fault is in the code. If yes, read the data anyway.
#
# ## 5. The answer is wrong
#
# An application has no loss. Where do you look there? On day one, Handbook answered 2 of 8 questions.
#
# Four steps find the fault: trace, isolate, small case, before and after. First look at the scores of the stages.
#
# You saw the three scores in section 1. Before you run it: between which two stages is the fact lost?

# %%
# PICTURE: the score at each stage.
draw_stages([("", [sum(r[k] for r in before)
                   for k in ("retrieved", "in_prompt", "correct")])],
            "The fact is lost between search and prompt")

# %% [markdown]
# The right passage is **found** in 8 of 8 cases. The fact is **in the prompt** in only 2 of 8.
#
# The fault lies between these two points. The model and the instructions are not the first suspects.

# %%
# CORE: list the wrong answers.
for r in before:
    if not r["correct"]:
        print(f"WRONG: {r['question']}\n       -> {r['answer']}")

# %% [markdown]
# ### Trace one failing request
#
# The next cell writes the whole chain for one question in five lines.

# %%
# CORE: follow one question through the chain.
question = "When is a doctor's note needed?"
passages = retrieve({"question": question, "k": 3})["passages"]
lines = [f"[{p}] {handbook[p]}"[:80] for p in passages]
prompt = "Answer from the passages.\n" + "\n".join(lines) + "\nQUESTION: " + question
raw = mock_model(prompt)
print(prompt)
print("->", json.loads(raw)["answer"])

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `passages = ...` | the three best passage names |
# | `[:80]` | keeps only the first 80 characters of each line |
# | `prompt = ...` | instruction, passages, question |
# | `raw = mock_model(prompt)` | the reply of the model, as text |
# | `json.loads(raw)["answer"]` | reads the answer from the reply |
#
# The line for `sick-1` ends in the middle of a word. The fact stands in the second sentence, and it is cut off.
#
# ### A small case
#
# Make the smallest input that still shows the fault. Remove every other stage. It becomes a test that stays in the project.

# %%
# CORE: a test for one stage. The prompt must hold the whole passage.
def keeps_whole_passage(build):
    s = {"question": "q", "passages": ["travel-2"], "max_chars": 80}
    return handbook["travel-2"] in build(s)["prompt"]

print("passes with the current stage:", keeps_whole_passage(build_prompt))

# %% [markdown]
# The test fails, without search, model or parser. So the fault is in `build_prompt`.
#
# ### Fix one thing
#
# A prompt cannot grow without limit, so we keep a limit. It now applies to all passages together. It drops whole passages from the end.

# %%
# CORE: the new prompt stage. It never cuts a passage in half.
def build_prompt_whole(s, budget=600):
    lines, used = [], 0
    for i in s["passages"]:
        line = f"[{i}] {handbook[i]}"
        if lines and used + len(line) > budget:
            break                                   # drop whole passages only
        lines.append(line)
        used += len(line)
    return {"prompt": "Answer from the passages.\n" + "\n".join(lines)
                      + "\nQUESTION: " + s["question"]}

print("passes with the new stage:", keeps_whole_passage(build_prompt_whole))

# %% [markdown]
# `used` counts the characters that are already in the prompt. The test passes now.
#
# ### Before and after
#
# Run all cases again, with only this stage changed. List the fixed cases **and** the broken cases. An average can rise while single cases break.
#
# Before you run it: how many of the eight answers will be right?

# %%
# CORE: the same eight cases, before and after.
new_stages = [retrieve, build_prompt_whole, generate, parse]
after = evaluate_app(stages=new_stages)
print("before:", summary(before))
print("after: ", summary(after))
fixed = [a["question"] for a, b in zip(after, before)
         if a["correct"] and not b["correct"]]
broken = [a["question"] for a, b in zip(after, before)
          if b["correct"] and not a["correct"]]
print("fixed: ", len(fixed))
print("broken:", broken)
print("answer:", ask(question, stages=new_stages)[0]["answer"])

# %%
# PICTURE: the scores before and after the fix.
draw_stages([(name, [sum(r[k] for r in rows)
                     for k in ("retrieved", "in_prompt", "correct")])
             for name, rows in [("before", before), ("after", after)]],
            "One changed stage repairs both later scores")

# %% [markdown]
# All 8 answers are right: 6 are fixed and none are broken. We did not change the instructions or the model.
#
# We used these cases to find the fault. So 8 of 8 is not a fair estimate for new questions. That needs a test set that you did not use before (week 51).
#
# ### Seven symptoms
#
# Here are seven common symptoms from both kinds of project. Each has a first check.
#
# | Symptom | First check | Bad sign |
# |---|---|---|
# | The loss does not move | read one batch as text | the targets do not belong to the inputs |
# | The loss explodes or is NaN | loss at step 0, against ln V | many times larger |
# | Too good to be true | compare input and target | they are identical |
# | Good in training, poor on new data | evaluate twice in eval mode | two different numbers |
# | The answer is wrong | read the final prompt | the fact is missing |
# | It worked yesterday | run the same version three times | the scores differ |
# | It is slow or expensive | time each stage | one stage takes most time |
#
# **Check yourself.** The passage is found in 19 of 20 cases.
#
# The needed sentence is in the prompt in 9 of 20. The answer is right in 9 of 20. Where is the fault?
#
# Answer: between the search and the finished prompt.
#
# **Keep this:** find the first stage with a wrong output. Start your repair there.
#
# ## 6. Half of the time is gone
#
# Does the rest still fit? Compare the planned hours of the finished tasks with the real hours.
#
# Decide first. Finished work was planned at 14 hours and took 18.
#
# There are 12 planned hours left. How long will they take?
#
# About 15.4 hours, because 12 × 18 / 14 = 15.4.

# %%
# CORE: the plan, and the real hours of the finished tasks (example numbers).
plan = [("task and tests", 2), ("metric, test set", 2), ("baselines", 3),
        ("learned positions", 3), ("rotary, tested", 4), ("comparison", 3),
        ("paper", 6), ("README", 3)]
actual = {"task and tests": 3.0, "metric, test set": 1.5, "baselines": 4.0,
          "learned positions": 3.5, "rotary, tested": 6.0}
done_planned = sum(h for n, h in plan if n in actual)
done_actual = sum(actual.values())
ratio = done_actual / done_planned
print(f"finished: planned {done_planned} h, took {done_actual} h, ratio {ratio:.2f}")

# %% [markdown]
# The **ratio** is real hours divided by planned hours. Here each planned hour took 1.29 real hours.
#
# Before you run it: will the project end before hour 34?

# %%
# CORE: forecast the rest with your own ratio.
left_planned = sum(h for n, h in plan if n not in actual)
print(f"still to do: planned {left_planned} h, "
      f"at the same ratio {left_planned * ratio:.1f} h")
print(f"projected finish: {done_actual + left_planned * ratio:.1f} h of 34")
print(f"pace: {done_planned / done_actual:.2f} planned hours in one real hour")

# %%
# PICTURE: planned hours, real hours and the forecast.
draw_hours(plan, actual, ratio)

# %% [markdown]
# The forecast is 33.4 of 34 hours. It fits, with almost no room. The pace is the ratio turned around: 0.78 planned hours in one real hour.
#
# ### A new idea
#
# A project grows by small additions that each "only take an afternoon". This is **scope creep**.
#
# We are at hour 18, and the forecast ends at 33.4. Before you run it: one new idea needs 5 planned hours. Does the project still end by hour 34?

# %%
# CORE: the hour when the project ends.
def end_hour(new=0, cut=0):
    left = left_planned + new - cut
    return done_actual + left * ratio

cases_end = [("no new idea", end_hour()), ("one idea, 5 h", end_hour(new=5)),
             ("the same, cut 4 h", end_hour(new=5, cut=4)),
             ("the same, cut 5 h", end_hour(new=5, cut=5)),
             ("idea of 1 h", end_hour(new=1))]
for name, end in cases_end:
    print(f"{name:18s} ends at hour {end:.1f}")

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `left_planned + new - cut` | planned hours that are left |
# | `left * ratio` | the real hours that they will take |
# | `done_actual + ...` | the hour when this work is finished |

# %%
# PICTURE: where the project ends in each case.
draw_ends(cases_end, 34)

# %% [markdown]
# No. With the idea of 5 hours the project ends at hour 39.9.
#
# A cut of 4 hours is not enough: 34.7. A cut of 5 hours brings it back to 33.4.
#
# Even an idea of 1 hour is too much now. So there is a simple rule: **for each hour that comes in, one hour must go out.**
#
# So keep a list called **Later**. Write each new idea there, in one sentence. Then end the review with a decision, and put it in the journal.

# %%
# CORE: the Later list and the decision of the review.
later = ["try a third position scheme", "train with several lengths"]
note("Does the rest fit?", "review at half time",
     f"forecast {done_actual + left_planned * ratio:.1f} h of 34",
     "drop the optional tasks now")
print("Later:", later)
print("decision:", journal[-1]["decision"])

# %% [markdown]
# A decision is one of three: go on, cut, or make the question smaller. "Work harder" is not a decision.
#
# **Check yourself.** A new idea "only takes an afternoon". What do you do in week 50?
#
# Answer: write it on the list "Later".
#
# **Keep this:** multiply what is left by your own ratio. Then decide.
#
# **Now yours.** Replace the tasks and hours with your own.

# %%
# CORE: your mid-point review (replace these).
my_done = {"data and test set": (3, 4.5), "baseline": (3, 3.5)}  # planned, real
my_left = 10                                                     # planned hours
my_budget_left = 12                                              # real hours
my_ratio = sum(r for p, r in my_done.values()) / sum(p for p, r in my_done.values())
print(f"ratio {my_ratio:.2f}: the rest needs {my_left * my_ratio:.1f} h, "
      f"you have {my_budget_left} h")
print("cut something" if my_left * my_ratio > my_budget_left else "go on")

# %% [markdown]
# ## On your own machine
#
# The same runner with files. Each run gets its own folder, and nothing is overwritten.
#
# ```python
# from pathlib import Path
#
# folder = Path("runs") / run_id(cfg)
# folder.mkdir(parents=True, exist_ok=False)          # refuse to overwrite an old run
# (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
#
# with open(folder / "log.jsonl", "a") as f:          # one JSON object per line
#     f.write(json.dumps({"step": step, "loss": loss}) + "\n")
#
# torch.save(save_checkpoint(model, opt, gen, step, log), folder / "last.pt")
# ```
#
# For the application, replace `mock_model` with a call to a real model. Keep the **same** inputs and outputs. Read the key from an environment variable, and keep the mock for your tests.
#
# ## Recap: the page to keep
#
# | Question | First look at | Never do first |
# |---|---|---|
# | What do I build? | a poor version of every part | make one part perfect |
# | What helped? | runs that differ in one setting | change three things at once |
# | Which run was it? | config, seed, run name, journal | trust your memory |
# | The loss does not move | one batch, then the five checks | stare at the code |
# | The answer is wrong | the final prompt | rewrite the instructions |
# | Is there time? | your ratio of real to planned hours | hope that the rest goes faster |
#
# Next: the practice notebook, which is a bug hunt.
