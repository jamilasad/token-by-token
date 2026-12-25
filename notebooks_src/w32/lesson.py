# %% [markdown]
# # Week 32 · Distillation and synthetic data
#
# This notebook uses one model to train another, in two ways: by copying a teacher's probabilities, and by training on text a teacher wrote. Then it shows what happens when models feed on their own output for too long.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Soft targets and temperature, by hand
# 2. A small student trained from hard labels and from a teacher's probabilities
# 3. A temperature sweep, and why the loss is multiplied by $T^2$
# 4. A synthetic-data pipeline: a tiny teacher language model writes examples, filters clean them, a student learns from them
# 5. Model collapse in a word model retrained on its own samples, and what prevents it
#
# **How the real workflow differs.** Real teachers have billions of weights and write long texts, and real filters include strong judge models. Here the teacher is trained in seconds, and its facts are sums we can check, so every filter can be scored against the truth.

# %%
import collections, copy, math, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny matrices: one thread is faster than several
torch.set_printoptions(precision=3, sci_mode=False)

# %% [markdown]
# ## 1. What a label leaves out
#
# A teacher scores six words that might follow "the cat sat on the". A hard label keeps one of them. The teacher's probabilities keep the whole ranking: "rug" is nearly as good as "mat", and "seven" is absurd.

# %%
words = ["mat", "rug", "sofa", "floor", "moon", "seven"]
teacher_logits = torch.tensor([6.0, 4.8, 4.1, 3.9, -0.5, -2.0])

for T in (1, 2, 4, 20):
    p = (teacher_logits / T).softmax(0)
    entropy = -(p * p.log()).sum().item()
    print(f"T = {T:2d}  " + "  ".join(f"{w} {v:.3f}" for w, v in zip(words, p)) + f"   entropy {entropy:.2f}")

# %% [markdown]
# Dividing the scores by a **temperature** $T$ above 1 before the softmax flattens the distribution. The order never changes. At $T = 1$ the difference between "moon" and "seven" is invisible in the third decimal. At $T = 4$ a student can see it. At very high $T$ everything looks alike and the information drowns.
#
# ## 2. Teacher and student
#
# The task: ten classes in a 16-dimensional space, arranged in five pairs of near neighbors, so that some mistakes are far more sensible than others. The points overlap, so even a perfect classifier is sometimes wrong.

# %%
rng = np.random.default_rng(0)
family = rng.normal(size=(5, 16)) * 1.0
centers = np.repeat(family, 2, axis=0) + rng.normal(size=(10, 16)) * 0.45        # classes 0,1 are close; so are 2,3; ...

def draw(n, seed):
    r = np.random.default_rng(seed)
    y = r.integers(0, 10, n)
    x = centers[y] + 0.9 * r.normal(size=(n, 16))
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y)

def mlp(width):
    return nn.Sequential(nn.Linear(16, width), nn.ReLU(), nn.Linear(width, 10))

def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(-1) == y).float().mean().item()

x_big, y_big = draw(8000, 1)
x_test, y_test = draw(5000, 2)
torch.manual_seed(0)
teacher = mlp(128)
opt = torch.optim.Adam(teacher.parameters(), lr=2e-3, weight_decay=1e-4)
for step in range(500):
    i = torch.randint(0, 8000, (128,))
    loss = F.cross_entropy(teacher(x_big[i]), y_big[i])
    opt.zero_grad(); loss.backward(); opt.step()
count = lambda m: sum(p.numel() for p in m.parameters())
print(f"teacher: {count(teacher)} parameters, 8000 labeled examples, test accuracy {accuracy(teacher, x_test, y_test):.3f}")
print(f"student: {count(mlp(16))} parameters")

# %%
x0, y0 = draw(1, 11)
with torch.no_grad():
    for T in (1, 3):
        print(f"true class {y0.item()}, teacher at T = {T}:", (teacher(x0)[0] / T).softmax(0))

# %% [markdown]
# The second-largest entry is often the true class's near neighbor. That is information about the *classes*, delivered with every single example.
#
# ### The combined loss
#
# $$L = (1 - \lambda)\,\underbrace{\text{CE}(\text{label}, p_S)}_{\text{hard}} \;+\; \lambda\, T^2\, \underbrace{\text{KL}\big(p_T^{(T)} \,\|\, p_S^{(T)}\big)}_{\text{soft}}$$
#
# $p^{(T)}$ means probabilities computed at temperature $T$, for the teacher and the student alike.

# %%
def distill_loss(student_logits, teacher_logits, y, T=3.0, lam=0.9):
    soft = F.kl_div(F.log_softmax(student_logits / T, -1), F.softmax(teacher_logits / T, -1), reduction="batchmean")
    hard = F.cross_entropy(student_logits, y)
    return (1 - lam) * hard + lam * T * T * soft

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
            loss = loss + T * T * F.kl_div(F.log_softmax(student(unlabeled[j]) / T, -1), F.softmax(u_logits[j] / T, -1), reduction="batchmean")
        opt.zero_grad(); loss.backward(); opt.step()
    return student

x_small, y_small = draw(200, 3)                     # the student's own 200 labeled examples
x_unl, _ = draw(4000, 4)                            # 4000 more inputs, labels thrown away
runs = {
    "hard labels only": dict(lam=0.0),
    "teacher probabilities": dict(lam=0.9),
    "teacher + 4000 unlabeled": dict(lam=0.9, unlabeled=x_unl),
}
table = {}
for name, kw in runs.items():
    acc = [accuracy(train_student(x_small, y_small, seed=s, **kw), x_test, y_test) for s in range(5)]
    table[name] = acc
    print(f"{name:26s} test accuracy {np.mean(acc):.3f}  (5 seeds: {min(acc):.3f} to {max(acc):.3f})")
print(f"{'the teacher itself':26s} test accuracy {accuracy(teacher, x_test, y_test):.3f}")

# %% [markdown]
# The same 200 inputs teach more when they come with the teacher's probabilities, and nothing about the student changed. The last row shows the other big advantage: a teacher can label as many inputs as you can find.
#
# ## 3. Temperature
#
# ### Why multiply by $T^2$?
#
# Raising the temperature shrinks the gradient of the soft loss. Measure it on random scores, with and without the factor.

# %%
s = torch.randn(200, 10); t = torch.randn(200, 10)
print("   T   gradient size   times T squared")
for T in (1, 2, 4, 8, 16):
    z = s.clone().requires_grad_(True)
    F.kl_div(F.log_softmax(z / T, -1), F.softmax(t / T, -1), reduction="batchmean").backward()
    g = z.grad.norm().item()
    print(f"{T:4d}   {g:13.6f}   {g * T * T:15.4f}")

# %% [markdown]
# Without the factor the soft part would fade as $1/T^2$ and the balance set by $\lambda$ would shift every time you touched $T$. With it, the size settles to a constant.
#
# ### Which temperature?

# %%
Ts = [0.5, 1, 2, 4, 8, 16]
sweep = [[accuracy(train_student(x_small, y_small, lam=0.9, T=T, seed=s), x_test, y_test) for s in range(3)] for T in Ts]
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.errorbar(Ts, [np.mean(v) for v in sweep], yerr=[np.std(v) for v in sweep], fmt="o-", color="#B7791F", capsize=3, label="distilled student")
ax.axhline(np.mean(table["hard labels only"]), color="#B3261E", ls="--", label="hard labels only")
ax.set_xscale("log", base=2); ax.set_xlabel("temperature T"); ax.set_ylabel("test accuracy"); ax.legend(); ax.set_title("Average of 3 seeds, bars show the spread"); plt.show()
print({T: round(float(np.mean(v)), 3) for T, v in zip(Ts, sweep)})

# %% [markdown]
# Compare the differences between temperatures with the size of the bars before you draw a conclusion. The gain from having soft targets at all is what stands out.
#
# ## 4. Distilling through text
#
# Often you cannot see the teacher's probabilities, only the text it writes. Then the text itself is the training data.
#
# Our teacher is a tiny GPT that has read sums from an imperfect source: 12 percent of the answers are wrong, some lines are garbled, and small numbers are far more common than large ones, as in real text.

# %%
digits = [str(i) for i in range(19)]
vocab = ["<pad>", "<bos>", "<end>", "what", "is", "?", "plus", "minus", "so"] + digits
stoi = {w: i for i, w in enumerate(vocab)}
PAD, BOS, END = 0, 1, 2
enc = lambda text: [stoi[w] for w in text.split()]
weights = [1 / (i + 1) for i in range(10)]            # small numbers are common

def true_answer(a, op, b):
    return a + b if op == "plus" else a - b

def web_line(r):
    a, b = r.choices(range(10), weights)[0], r.choices(range(10), weights)[0]
    op = r.choice(["plus", "minus"])
    if op == "minus" and b > a:
        a, b = b, a
    ans = true_answer(a, op, b)
    if r.random() < 0.12:
        ans = min(18, max(0, ans + r.choice([-2, -1, 1, 2])))
    line = f"what is {a} {op} {b} ? {ans}".split()
    if r.random() < 0.06:
        r.shuffle(line)
    return " ".join(line)

facts = [(a, op, b) for a in range(10) for b in range(10) for op in ("plus", "minus") if op == "plus" or a >= b]
r = random.Random(0)
print("\n".join(web_line(r) for _ in range(4))); print("different facts to know:", len(facts))

# %%
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, self.heads, D // self.heads).transpose(1, 2) for t in self.qkv(self.ln1(x)).chunk(3, dim=-1)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.ln2(x))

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

def to_batch(lines, T=10):
    rows = [([BOS] + enc(l) + [END])[:T] for l in lines]
    return torch.tensor([r + [PAD] * (T - len(r)) for r in rows])

def train_lm(model, get_lines, steps, lr=3e-3, batch=64, seed=0):
    r, opt = random.Random(seed), torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        ids = to_batch(get_lines(r, batch))
        loss = F.cross_entropy(model(ids[:, :-1]).transpose(1, 2), ids[:, 1:], ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
    return model

@torch.no_grad()
def write(model, prompts, temperature=1.0, seed=0, max_new=9):
    """Continue each prompt (all prompts must have the same number of tokens). Temperature 0 means greedy."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[BOS] + enc(p) for p in prompts])
    for _ in range(min(max_new, 11 - ids.shape[1])):
        logits = model(ids)[:, -1]
        nxt = logits.argmax(-1, keepdim=True) if temperature == 0 else torch.multinomial((logits / temperature).softmax(-1), 1, generator=g)
        ids = torch.cat([ids, nxt], dim=1)
    out = []
    for row in ids[:, 1:].tolist():
        row = row[:row.index(END)] if END in row else row
        out.append(" ".join(vocab[i] for i in row))
    return out

def knows(model):
    """Share of all facts answered correctly with greedy decoding."""
    replies = write(model, [f"what is {a} {op} {b} ?" for a, op, b in facts], temperature=0, max_new=2)
    return np.mean([rep.split()[6:] == [str(true_answer(a, op, b))] for rep, (a, op, b) in zip(replies, facts)])

torch.manual_seed(0)
lm_teacher = train_lm(TinyGPT(d=64, layers=2), lambda r, n: [web_line(r) for _ in range(n)], steps=700)
print(f"teacher ({count(lm_teacher)} parameters) answers {knows(lm_teacher):.1%} of all facts correctly")

# %% [markdown]
# ### Generate
#
# Ask the teacher to write freely, then look at the raw output with a skeptical eye.

# %%
def parse(line):
    """Return (a, op, b, answer) if the line has the right form, otherwise None. This is a rule, not a check of the truth."""
    w = line.split()
    ok = len(w) == 7 and w[:2] == ["what", "is"] and w[3] in ("plus", "minus") and w[5] == "?" and all(w[i].isdigit() for i in (2, 4, 6))
    return (int(w[2]), w[3], int(w[4]), int(w[6])) if ok else None

free = [l for k in range(3) for l in write(lm_teacher, ["what"] * 500, seed=k)]
for l in free[:6]:
    p = parse(l); print(f"{l:28s} {'malformed' if p is None else 'right' if true_answer(*p[:3]) == p[3] else 'wrong'}")

def describe(name, lines):
    good = [parse(l) for l in lines]; good = [g for g in good if g]
    right = np.mean([true_answer(*g[:3]) == g[3] for g in good])
    kinds = len({g[:3] for g in good if g[:3] in set(facts)})
    print(f"{name:34s} {len(lines):5d} lines   well formed {len(good) / len(lines):.2f}   right {right:.2f}   covers {kinds:3d} of {len(facts)} facts")

describe("free writing", free)

# %% [markdown]
# Three problems, all typical: some lines are malformed, some are wrong, and the teacher repeats its favorite topics while rare facts are missing.
#
# **Seeds** help with the last one. Start each generation from a varied beginning that we choose.

# %%
r = random.Random(5)
seeds = [f"what is {a} {op}" for a, op, b in (r.choice(facts) for _ in range(1500))]
seeded = write(lm_teacher, seeds, seed=9)
describe("seeded writing", seeded)

# %% [markdown]
# ### Filter
#
# Three filters in a row. None of them knows the right answers.
#
# 1. **Rule**: the line must parse, and the numbers must make sense.
# 2. **Judge**: ask the teacher the same question several more times. Keep the line only if its answer matches the most common reply. (This is called self-consistency. With real text a separate, stronger judge model is common.)
# 3. **Deduplicate**: keep at most 2 copies of any question, so that favorites do not dominate.

# %%
pool = free + seeded
stage1 = [l for l in pool if parse(l) and parse(l)[:3] in set(facts)]

questions = sorted({l.rsplit(" ", 1)[0] for l in stage1})
votes = collections.defaultdict(collections.Counter)
for k in range(7):
    for q, reply in zip(questions, write(lm_teacher, questions, temperature=1.0, seed=100 + k, max_new=2)):
        votes[q][reply[len(q):].strip()] += 1
stage2 = [l for l in stage1 if votes[l.rsplit(" ", 1)[0]].most_common(1)[0][0] == l.rsplit(" ", 1)[1]]

copies, stage3 = collections.Counter(), []
for l in stage2:
    if copies[l] < 2:
        copies[l] += 1; stage3.append(l)

describe("everything generated", pool); describe("after the rule", stage1); describe("after the judge", stage2); describe("after deduplication", stage3)

# %% [markdown]
# Follow the columns. The judge raises the share of right answers a lot, at the cost of a few facts. Deduplication throws away most of the lines and loses no facts at all: those lines were repeats.
#
# But look at the share of right answers after deduplication. It went **down**. Nothing became wrong. The repeats that were removed were mostly easy, popular questions with right answers, so the harder, rarer ones now weigh more, and those are where the teacher errs. A judge that asks the teacher cannot catch what the teacher believes. For those errors you need a better judge, or a check that does not depend on a model.
#
# ### Train a student on each version

# %%
def student_from(lines, seed=0):
    torch.manual_seed(seed)
    return train_lm(TinyGPT(d=32, layers=2), lambda r, n: [r.choice(lines) for _ in range(n)], steps=500, seed=seed)

print(f"teacher ({count(lm_teacher)} parameters)                 knows {knows(lm_teacher):.2f}")
student_scores = {}
for name, lines in [("free writing, unfiltered", free), ("free + seeded, unfiltered", pool), ("free + seeded, filtered", stage3)]:
    m = student_from(lines)
    student_scores[name] = knows(m)
    print(f"student ({count(m)} parameters) on {name:27s} {len(lines):5d} lines   knows {student_scores[name]:.2f}")

# %% [markdown]
# The filtered set is about a tenth of the size, and it teaches the most. Coverage and correctness beat volume. No student passes the teacher here: it is learning from the teacher's own beliefs.
#
# ## 5. Model collapse
#
# What if the next teacher learns from text that earlier models wrote, and the one after from that, and so on? We use the simplest language model there is, a table of which word follows which (week 13), so that many generations run in a moment.
#
# "Real" text comes from a source with 400 words, a few of them very common and most of them rare.

# %%
V = 400
src = np.random.default_rng(7)
rank_p = 1 / np.arange(1, V + 1) ** 1.0
real_next = np.stack([src.permutation(V)[:40] for _ in range(V)])         # each word can be followed by 40 others
real_p = rank_p[real_next]; real_p /= real_p.sum(1, keepdims=True)        # common words are likelier followers

def sample_text(next_ids, next_p, n, rng):
    out, w = [], 0
    for _ in range(n):
        w = next_ids[w][min(np.searchsorted(np.cumsum(next_p[w]), rng.random()), len(next_ids[w]) - 1)]
        out.append(int(w))
    return out

def fit(text):
    """Count which word follows which: a bigram model with no smoothing."""
    follow = collections.defaultdict(collections.Counter)
    for a, b in zip([0] + text[:-1], text):
        follow[a][b] += 1
    start = collections.Counter(text)
    ids, ps = [], []
    for w in range(V):
        c = follow[w] if follow[w] else start
        k = list(c); n = np.array([c[i] for i in k], dtype=float)
        ids.append(k); ps.append(n / n.sum())
    return ids, ps

def entropy_of(text):
    """How unpredictable the next word is, in bits, averaged over the text."""
    follow = collections.defaultdict(collections.Counter)
    for a, b in zip(text[:-1], text[1:]):
        follow[a][b] += 1
    tot = sum(sum(c.values()) for c in follow.values())
    h = 0.0
    for c in follow.values():
        n = np.array(list(c.values()), dtype=float); h += n.sum() / tot * -(n / n.sum() * np.log2(n / n.sum())).sum()
    return h

def generations(n_words, keep_real=0.0, G=12, seed=0):
    rng = np.random.default_rng(seed)
    text = sample_text(real_next, real_p, n_words, rng)
    history = [(len(set(text)), entropy_of(text))]
    for g in range(G):
        ids, ps = fit(text)
        n_real = int(keep_real * n_words)
        text = sample_text(ids, ps, n_words - n_real, rng) + (sample_text(real_next, real_p, n_real, rng) if n_real else [])
        history.append((len(set(text)), entropy_of(text)))
    return np.array(history)

lines = {"4000 words per generation": generations(4000), "16000 words per generation": generations(16000), "4000 words, a quarter real": generations(4000, keep_real=0.25)}
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.3))
for (name, h), c in zip(lines.items(), ["#B3261E", "#B7791F", "#17694A"]):
    ax[0].plot(h[:, 0], "o-", ms=3, color=c, label=name); ax[1].plot(h[:, 1], "o-", ms=3, color=c, label=name)
ax[0].set_ylabel("different words used"); ax[1].set_ylabel("bits of surprise per word"); ax[0].set_ylim(0, V)
for a in ax:
    a.set_xlabel("generation"); a.legend(fontsize=8)
ax[0].set_title("Vocabulary coverage"); ax[1].set_title("Entropy of the text"); plt.tight_layout(); plt.show()
for name, h in lines.items():
    print(f"{name:28s} words {int(h[0, 0])} -> {int(h[-1, 0])}   entropy {h[0, 1]:.2f} -> {h[-1, 1]:.2f} bits")

# %% [markdown]
# Each generation is a sample from the one before. A rare word that happens not to be sampled is gone for good, because the next model has never seen it. The common gets more common and the rare disappears, and the text grows more predictable. No single step looks alarming.
#
# Two guards are visible in the plot: larger samples slow the loss, and a steady share of real text stops most of it, because the real source keeps putting rare words back. Filtering for quality helps against errors, but it can speed up this particular loss if the filter prefers typical text.
#
# ## On your own machine
#
# With access to a teacher's scores, distillation of a language model is the loss from part 2 applied at every token.
#
# ```python
# import torch, torch.nn.functional as F
# from transformers import AutoModelForCausalLM, AutoTokenizer
#
# teacher = AutoModelForCausalLM.from_pretrained("name-of-a-large-model").eval()
# student = AutoModelForCausalLM.from_pretrained("name-of-a-small-model-with-the-same-tokenizer")
# tok = AutoTokenizer.from_pretrained("name-of-a-large-model")
#
# batch, T = tok(["some training text"], return_tensors="pt"), 2.0
# with torch.no_grad():
#     t = teacher(**batch).logits
# s = student(**batch).logits
# loss = T * T * F.kl_div(F.log_softmax(s / T, -1).flatten(0, 1), F.softmax(t / T, -1).flatten(0, 1), reduction="batchmean")
# loss.backward()
# ```
#
# Before you train on the output of someone else's model, read its license and terms of use. Some restrict it.
#
# ## Recap
#
# - Soft targets carry the teacher's view of every class, and temperature makes the small probabilities visible.
# - Multiply the soft loss by $T^2$ so that its weight does not depend on $T$.
# - When only text is available: seed for variety, generate, filter by rule and by judge, deduplicate, train.
# - Models trained on their own samples lose rare things first. Keep real data in the mix.
#
# Next: the practice notebook.
