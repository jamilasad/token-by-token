# %% [markdown]
# # Research week 42 · Interpretability I: looking inside
#
# In this notebook you train a transformer small enough to understand completely, then open it with five tools and work out **how** it does its job.
#
# **How to use it.** Before you run a cell, say what you expect. The model has a definite way of solving its task, and there are two plausible candidates. Commit to one early, then let the evidence decide.
#
# **What we build**
#
# 1. A two-block transformer with *hook points*, trained on a lookup task
# 2. The residual stream as a running sum, and direct logit attribution
# 3. The logit lens
# 4. Attention patterns, and a test of what they do not prove
# 5. Linear probes with a control task
# 6. Activation patching over every layer and position
#
# Everything runs on a laptop CPU in well under a minute.

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## 1. A task with a known structure
#
# The input is four pairs, each a letter followed by a digit, and then one of the four letters again. The model must output the digit that followed that letter.
#
# `c 4 a 7 f 1 h 9 a` → `7`
#
# Letters and digits are drawn at random every time, so nothing can be memorized. The model has to look the answer up in its own input.

# %%
LETTERS, DIGITS, PAIRS = "abcdefgh", "0123456789", 4
TOKENS = list(LETTERS + DIGITS)
LENGTH = 2 * PAIRS + 1                                      # 9 positions, numbered 0 to 8

def make_batch(n, generator):
    """x: (n, 9) token ids;  y: (n,) the answer as a digit 0-9;  which: (n,) index of the pair that is asked about"""
    letters = torch.rand(n, 8, generator=generator).argsort(dim=1)[:, :PAIRS]      # four different letters
    digits = torch.randint(0, 10, (n, PAIRS), generator=generator)
    which = torch.randint(0, PAIRS, (n,), generator=generator)
    rows = torch.arange(n)
    x = torch.empty(n, LENGTH, dtype=torch.long)
    x[:, 0:-1:2] = letters
    x[:, 1::2] = digits + 8                                 # digit tokens have ids 8 to 17
    x[:, -1] = letters[rows, which]
    return x, digits[rows, which], which

def show(row):
    return " ".join(TOKENS[t] for t in row)

x, y, which = make_batch(3, torch.Generator().manual_seed(0))
for row, answer in zip(x, y):
    print(show(row), "->", answer.item())

# %% [markdown]
# ### Two ways to solve it
#
# With two blocks of attention there are two natural algorithms. Write down which one you think the model will find.
#
# - **Plan A, "label the digits".** In block 1 every digit looks at the token before it and writes that letter's name next to itself. In block 2 the last position looks for the digit that carries its letter.
# - **Plan B, "find the spot, then step right".** In block 1 the last position finds the earlier copy of its letter and notes the *position*. In block 2 it looks one place to the right of that position.
#
# Both give perfect answers. Accuracy cannot tell them apart. Looking inside can.
#
# ## 2. A model with hook points
#
# To read and edit internal values we need handles. PyTorch lets you attach a function, a **hook**, to any module, and it is called whenever that module runs. So we place an `nn.Identity()` (a module that does nothing) at every point of the residual stream. A hook on it can record the value, or return a different one.
#
# We leave out layer normalization. This tiny model trains without it, and then the readout is exactly linear, which keeps the arithmetic below exact.

# %%
class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]

    def forward(self, x):
        n = x.shape[1]
        scores = self.q(x) @ self.k(x).transpose(-2, -1) / math.sqrt(x.shape[-1])
        future = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        self.pattern = torch.softmax(scores.masked_fill(future, -1e9), dim=-1)     # kept so that we can look at it
        return self.o(self.pattern @ self.v(x))

POINTS = ["start", "attn 1", "mlp 1", "attn 2", "mlp 2"]    # the five states of the residual stream

class TinyTransformer(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.token, self.position = nn.Embedding(len(TOKENS), d), nn.Embedding(LENGTH, d)
        nn.init.normal_(self.token.weight, std=0.3); nn.init.normal_(self.position.weight, std=0.3)
        mlp = lambda: nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.parts = nn.ModuleList([Attention(d), mlp(), Attention(d), mlp()])
        self.points = nn.ModuleList([nn.Identity() for _ in POINTS])
        self.readout = nn.Linear(d, 10, bias=False)

    def forward(self, x):
        h = self.points[0](self.token(x) + self.position.weight)
        for part, point in zip(self.parts, self.points[1:]):
            h = point(h + part(h))                          # read from the stream, write back by adding
        return self.readout(h)

torch.manual_seed(0)
model = TinyTransformer()
print("parameters:", sum(p.numel() for p in model.parameters()))

# %%
generator = torch.Generator().manual_seed(0)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(401):
    x, y, _ = make_batch(128, generator)
    loss = F.cross_entropy(model(x)[:, -1], y)              # only the last position is scored
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    if step % 50 == 0:
        print(f"step {step:3d}   loss {loss.item():.4f}")

model.requires_grad_(False)
x, y, which = make_batch(2000, torch.Generator().manual_seed(123))
print("accuracy on fresh sequences:", (model(x)[:, -1].argmax(-1) == y).float().mean().item())

# %% [markdown]
# Every answer is right. Now the question that accuracy cannot answer: *how?*
#
# ## 3. The residual stream is a running sum
#
# `run_with_cache` attaches a recording hook to every point, runs the model once and removes the hooks. We follow one example all the way through the notebook.

# %%
def run_with_cache(model, x):
    cache, handles = {}, []
    for name, point in zip(POINTS, model.points):
        handles.append(point.register_forward_hook(lambda module, inp, out, name=name: cache.__setitem__(name, out)))
    try:
        logits = model(x)
    finally:
        for h in handles:
            h.remove()                                      # always clean up, or hooks pile up
    cache["pattern 1"], cache["pattern 2"] = model.parts[0].pattern, model.parts[2].pattern
    return logits, cache

def encode(text):
    return torch.tensor([[TOKENS.index(c) for c in text.split()]])

example = encode("c 4 a 7 f 1 h 9 a")
logits, cache = run_with_cache(model, example)
print("prediction:", logits[0, -1].argmax().item())
for name in POINTS:
    print(f"{name:<7} state {tuple(cache[name].shape)}   length at the last position {cache[name][0, -1].norm():.2f}")

# %% [markdown]
# Every state has the same shape: one vector of 32 numbers per position. Each part of the network reads the current state and **adds** something. So what a part wrote is the difference between two neighboring states, and the final state is the sum of everything written.

# %%
def written_by_each_part(cache):
    states = [cache[p] for p in POINTS]
    return {POINTS[0]: states[0], **{POINTS[i]: states[i] - states[i - 1] for i in range(1, len(POINTS))}}

writes = written_by_each_part(cache)
total = sum(writes.values())
print("sum of all writes equals the final state:", torch.allclose(total, cache["mlp 2"], atol=1e-5))

# %% [markdown]
# ## 4. Direct logit attribution
#
# The logits are a matrix times the final state. A matrix times a sum is the sum of the matrix times each term. So the logit of the right answer splits exactly into one contribution per part:
#
# $$W_U\, h_{\text{final}} = W_U\, h_{\text{start}} + W_U\, \Delta_{\text{attn 1}} + W_U\, \Delta_{\text{mlp 1}} + W_U\, \Delta_{\text{attn 2}} + W_U\, \Delta_{\text{mlp 2}}$$
#
# Adding the same number to all ten logits changes nothing (softmax only sees differences), so we measure each contribution as *the logit of the right digit minus the average logit of the other nine*.

# %%
def margin(logits, answer):
    """Logit of the answer minus the mean logit of the other digits. logits: (..., 10)"""
    right = logits.gather(-1, answer[..., None])[..., 0]
    return right - (logits.sum(-1) - right) / 9

answer = torch.tensor([7])
contributions = {name: margin(model.readout(w[:, -1]), answer).item() for name, w in writes.items()}
for name, value in contributions.items():
    print(f"{name:<7} {value:+7.2f}  " + "#" * int(max(0, round(value * 2))))
print(f"{'sum':<7} {sum(contributions.values()):+7.2f}   margin from the model's real output: {margin(logits[:, -1], answer).item():+.2f}")

# %% [markdown]
# The second attention layer writes most of the answer and the last feed-forward layer adds to it. The first block's **direct** effect on the answer is small. Careful: that does not make block 1 useless. It may matter *indirectly*, by preparing something that block 2 reads. Direct attribution cannot see that. Keep the question open until section 8.
#
# ## 5. The logit lens
#
# The readout matrix is meant for the final state. The **logit lens** applies it early, to every intermediate state, and asks: if the model had to answer now, what would it say?

# %%
lens = torch.stack([torch.softmax(model.readout(cache[p][0, -1]), dim=-1) for p in POINTS])
fig, ax = plt.subplots(figsize=(7, 3))
im = ax.imshow(lens, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for r in range(len(POINTS)):
    for c in range(10):
        ax.text(c, r, f"{lens[r, c]:.2f}", ha="center", va="center", fontsize=8, color="white" if lens[r, c] > 0.5 else "black")
ax.set_yticks(range(len(POINTS))); ax.set_yticklabels(POINTS); ax.set_xticks(range(10)); ax.set_xlabel("digit")
ax.set_title("Logit lens at the last position:  c 4 a 7 f 1 h 9 a"); plt.colorbar(im); plt.show()

# %% [markdown]
# Read it from top to bottom. At the start there is no opinion worth having. After block 1 the four digits that appear in the input (4, 7, 1, 9) hold a little more than half of the probability, and nothing singles out 7: here 1 is ahead. After the second attention layer it is all on 7. The same over many examples:

# %%
_, big = run_with_cache(model, x)
in_input = F.one_hot(x[:, 1::2] - 8, 10).amax(1).bool()     # which digits appear in each sequence
print("state     right answer first    probability on digits that appear in the input")
for p in POINTS:
    logits_here = model.readout(big[p][:, -1])
    prob = torch.softmax(logits_here, -1)
    print(f"{p:<8} {(logits_here.argmax(-1) == y).float().mean():>10.2f} {(prob * in_input).sum(-1).mean():>28.2f}")

# %% [markdown]
# About 0.3 correct in the middle is what you get by naming one of the four digits in the input. So after block 1 the last position knows roughly *which digits are present*, and not yet *which one is asked for*.
#
# ## 6. Attention patterns

# %%
def plot_patterns(cache, tokens, i=0):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, ["pattern 1", "pattern 2"]):
        ax.imshow(cache[name][i], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(LENGTH)); ax.set_xticklabels(tokens); ax.set_yticks(range(LENGTH)); ax.set_yticklabels(tokens)
        ax.set_xlabel("looked at"); ax.set_ylabel("looking"); ax.set_title(f"Attention, block {name[-1]}")
    plt.tight_layout(); plt.show()

plot_patterns(cache, show(example[0]).split())

# %% [markdown]
# Block 1: each digit's row has a dark cell on the token right before it. Block 2: the last row looks at the 7. Average over 2,000 sequences to make sure the example is typical:

# %%
rows = torch.arange(len(x))
p1, p2 = big["pattern 1"], big["pattern 2"]
digit_to_letter = torch.stack([p1[:, 2 * j + 1, 2 * j] for j in range(PAIRS)]).mean()
print(f"block 1: digit looks at the letter before it   {digit_to_letter:.2f}")
print(f"block 1: last position looks at matching letter {p1[rows, -1, 2 * which].mean():.2f}")
print(f"block 1: last position looks at the four digits {p1[:, -1, 1::2].sum(-1).mean():.2f} in total")
print(f"block 2: last position looks at the right digit {p2[rows, -1, 2 * which + 1].mean():.2f}")

# %% [markdown]
# This looks like Plan A. Plan B needs the last position to find the matching letter in block 1, and it hardly looks there.
#
# ### What a pattern does not prove
#
# In block 1 the last position spreads most of its attention over the digits. A tempting story: "block 1 already gathers the candidates, and the model uses that." Test the story. Delete what block 1's attention writes *at the last position* and see whether the answers get worse.

# %%
def accuracy_without(model, x, y, part, positions):
    """Zero what one part writes at the given positions, then measure accuracy."""
    def hook(module, inp, out):
        out = out.clone(); out[:, positions] = 0.0
        return out                                          # returning a value replaces the output
    handle = model.parts[part].register_forward_hook(hook)
    try:
        return (model(x)[:, -1].argmax(-1) == y).float().mean().item()
    finally:
        handle.remove()

digit_positions = [1, 3, 5, 7]
print(f"nothing removed                               {(model(x)[:, -1].argmax(-1) == y).float().mean():.3f}")
print(f"block 1 attention removed at the last position {accuracy_without(model, x, y, 0, [8]):.3f}")
print(f"block 1 attention removed at the digits        {accuracy_without(model, x, y, 0, digit_positions):.3f}")

# %% [markdown]
# The gathering of digits at the last position is real, it is visible in the pattern and in the logit lens, and the model barely needs it. The unremarkable-looking step, digits glancing one place to the left, is essential. **Attention shows where information could have come from. Only an intervention shows whether it mattered.**
#
# ## 7. Linear probes
#
# Plan A says that after block 1 each digit position *carries the name of the letter before it*. A **probe** tests this: a small classifier trained to predict a property from an internal state. If a linear probe succeeds, the property is present in a form that a single matrix can read.
#
# A probe can also succeed by learning the task itself, from its own training data. So we need a **control task**: random labels, fixed once for every (letter, digit) combination. The model has no reason to represent them. Whatever accuracy the probe gets there is the probe's own work.

# %%
def digit_states(cache, x, point):
    """States at digit positions, with the property to predict and the control label."""
    H = cache[point][:, 1::2].reshape(-1, 32)
    letter = x[:, 0:-1:2].reshape(-1)
    digit = x[:, 1::2].reshape(-1) - 8
    random_labels = torch.randint(0, 8, (8, 10), generator=torch.Generator().manual_seed(42))
    return H, letter, random_labels[letter, digit]

def probe_accuracy(H, labels, hidden=0, steps=200, seed=0):
    """Train on one half, test on the other half."""
    torch.manual_seed(seed)
    half = len(H) // 2
    H = (H - H[:half].mean(0)) / (H[:half].std(0) + 1e-6)
    net = nn.Linear(32, 8) if hidden == 0 else nn.Sequential(nn.Linear(32, hidden), nn.ReLU(), nn.Linear(hidden, 8))
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(steps):
        loss = F.cross_entropy(net(H[:half]), labels[:half])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (net(H[half:]).argmax(-1) == labels[half:]).float().mean().item()

xp, _, _ = make_batch(1000, torch.Generator().manual_seed(7))
_, cp = run_with_cache(model, xp)
probe_table = {}
print("state at the digit     previous letter        control labels")
print("                      linear    MLP          linear    MLP")
for p in POINTS:
    H, letter, control = digit_states(cp, xp, p)
    r = [probe_accuracy(H, letter), probe_accuracy(H, letter, 128), probe_accuracy(H, control), probe_accuracy(H, control, 128)]
    probe_table[p] = r
    print(f"{p:<20} {r[0]:6.2f} {r[1]:7.2f} {r[2]:14.2f} {r[3]:7.2f}")

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.5))
lines = [(0, "previous letter, linear probe", "#17694A", "o-"), (2, "control labels, linear probe", "#B3261E", "o-"), (3, "control labels, MLP probe", "#B3261E", "s:")]
for column, label, color, style in lines:
    ax.plot(POINTS, [probe_table[p][column] for p in POINTS], style, color=color, label=label)
ax.axhline(1 / 8, color="#999999", ls="--", lw=1, label="chance"); ax.set_ylim(0, 1.05)
ax.set_ylabel("probe accuracy"); ax.set_title("The letter arrives at the digit in block 1's attention"); ax.legend(fontsize=8); plt.show()

# %% [markdown]
# - At the start the probe is at chance: the digit's own embedding knows nothing about its neighbor.
# - Right after block 1's attention the letter is fully readable. That is the prediction of Plan A.
# - The linear probe does much worse on the control labels, so its success on the real property is information in the state. The larger MLP probe learns the *random* labels well wherever letter and digit are both present. With a probe that strong, high accuracy tells you little. (The control starts above chance because the labels are not perfectly balanced: knowing the digit alone already helps you guess.)
#
# The gap between the two tasks is called **selectivity**. Report it with every probe.
#
# A probe still shows presence and not use. For use, we intervene.
#
# ## 8. Activation patching
#
# Take two inputs that differ in one way: a **clean** one and a **corrupted** one with a different answer. Run both. Then run the corrupted input again, but at one point and one position replace the state with the one from the clean run. If the answer flips back to the clean answer, the information that distinguishes the two runs was sitting *there*.
#
# We score each patch by how much of the clean behavior it restores: 0 means no effect, 1 means fully restored.
#
# $$\text{recovery} = \frac{\text{patched} - \text{corrupted}}{\text{clean} - \text{corrupted}}$$
#
# where each term is the logit of the clean answer minus the logit of the corrupted answer.

# %%
def run_with_patch(model, x, point, position, new_states):
    """Run x, but overwrite the residual stream at (point, position) with new_states[:, position]."""
    def hook(module, inp, out):
        out = out.clone(); out[:, position] = new_states[:, position]
        return out
    handle = model.points[POINTS.index(point)].register_forward_hook(hook)
    try:
        return model(x)[:, -1]
    finally:
        handle.remove()

def patching_grid(model, clean, corrupt):
    clean_logits, clean_cache = run_with_cache(model, clean)
    corrupt_logits, _ = run_with_cache(model, corrupt)
    a, b = clean_logits[:, -1].argmax(-1), corrupt_logits[:, -1].argmax(-1)
    keep = a != b                                           # only pairs whose answers differ can be scored
    rows = torch.arange(len(clean))
    gap = lambda l: (l[rows, a] - l[rows, b])[keep].mean().item()
    top, bottom = gap(clean_logits[:, -1]), gap(corrupt_logits[:, -1])
    grid = [[(gap(run_with_patch(model, corrupt, p, t, clean_cache[p])) - bottom) / (top - bottom) for t in range(LENGTH)] for p in POINTS]
    return np.array(grid)

# %% [markdown]
# We choose sequences that ask about the second pair, and corrupt them in three ways:
#
# - **digit**: the digit of that pair is changed,
# - **letters**: the letters of the second and fourth pair are swapped, so the same question now has the fourth pair's digit as its answer,
# - **question**: the last token asks for the fourth pair's letter.

# %%
gen = torch.Generator().manual_seed(11)
clean, _, w = make_batch(1600, gen)
clean = clean[w == 1]                                       # questions about the second pair: letter at 2, digit at 3
corrupted = {}
c = clean.clone(); c[:, 3] = 8 + (c[:, 3] - 8 + torch.randint(1, 10, (len(c),), generator=gen)) % 10; corrupted["digit"] = c
c = clean.clone(); c[:, 2], c[:, 6] = clean[:, 6], clean[:, 2]; corrupted["letters"] = c
c = clean.clone(); c[:, 8] = clean[:, 6]; corrupted["question"] = c
print(len(clean), "clean sequences, for example", show(clean[0]))
for name, c in corrupted.items():
    print(f"  {name:<9}", show(c[0]))

# %%
grids = {name: patching_grid(model, clean, c) for name, c in corrupted.items()}
names = ["letter 1", "digit 1", "letter 2", "digit 2", "letter 3", "digit 3", "letter 4", "digit 4", "question"]
fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
for ax, (name, grid) in zip(axes, grids.items()):
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for r in range(len(POINTS)):
        for t in range(LENGTH):
            if grid[r, t] > 0.04:
                ax.text(t, r, f"{grid[r, t]:.2f}", ha="center", va="center", fontsize=8, color="white" if grid[r, t] > 0.5 else "black")
    ax.set_xticks(range(LENGTH)); ax.set_xticklabels(names, rotation=60, ha="right"); ax.set_yticks(range(len(POINTS))); ax.set_yticklabels(POINTS)
    ax.set_title(f"corrupted: {name}")
plt.tight_layout(); plt.show()

# %% [markdown]
# Each picture is the track of one piece of information. Read them from top to bottom.
#
# - **digit**: it stays at its own position until block 2's attention, then jumps to the last position.
# - **letters**: the information starts at the two letter positions. After block 1's attention it has moved one place to the right, to the **digits**. After block 2's attention it is at the last position. (Each of the two swapped places restores about half.)
# - **question**: it sits at the last position the whole time.
#
# In the letters picture, Plan B would have shown the information at the **last position** after block 1. It is at the digits. That is Plan A, demonstrated by intervention.
#
# ## 9. The mechanism, stated
#
# 1. Block 1 attention: each digit reads the letter to its left and adds that letter's name to its own state.
# 2. Block 2 attention: the last position's query, made from the letter it holds, matches the digit carrying the same name, and copies the digit.
# 3. Readout: the copied digit becomes the largest logit.
#
# | Tool | What it showed | What it could not show |
# |---|---|---|
# | direct logit attribution | block 2 writes the answer | that block 1 is essential |
# | logit lens | the answer appears at block 2's attention | how it got there |
# | attention patterns | which tokens each position looks at | whether that mattered |
# | probes | the letter is readable at the digit after block 1 | whether the model uses it |
# | activation patching | where the information has to be | how it is encoded there |
#
# This claim is about one model trained from one seed. Another seed could in principle find Plan B. The practice notebook gives you the tools to check.
#
# ## On your own machine
#
# With a real pretrained model the same steps look like this. The final normalization must be applied before the readout, because the readout was trained on normalized states.
#
# ```python
# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch
#
# tok = AutoTokenizer.from_pretrained("gpt2")
# model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
# inputs = tok("The Eiffel Tower is in the city of", return_tensors="pt")
# with torch.no_grad():
#     out = model(**inputs, output_hidden_states=True)
#     for i, h in enumerate(out.hidden_states[:-1]):        # the last entry is already normalized
#         logits = model.lm_head(model.transformer.ln_f(h[0, -1]))
#         print(i, repr(tok.decode(logits.argmax().item())))
# ```
#
# ## Recap
#
# - The residual stream is a sum that every part reads from and adds to.
# - The readout is linear, so the final logits split into one contribution per part.
# - Attention patterns and probes suggest. Patching and ablation test.
# - Always give a probe a control task.
#
# Next: write each tool yourself in the practice notebook.
