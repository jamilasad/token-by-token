# %% [markdown]
# # Week 22 · Decoding: from probabilities to text
#
# A language model never gives out a word. It gives a score to every word it knows.
#
# A separate piece of code turns these scores into one word. That step is called **decoding**.
#
# **How to use it.** Before you run a cell, say what you expect. Then run it.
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
# | Violet | a score before softmax: a logit, or an attention score |
# | Green | a probability, and a candidate that is kept |
# | Blue | the token just written |
# | Teal | a stored key of the cache |
# | Gray | a candidate that was removed |
# | Red | a mistake, and text that runs in a circle |

# %% [markdown]
# **The stops of this week**
#
# 1. Take the largest: greedy decoding and its circle.
# 2. Keep several drafts: beam search.
# 3. Draw with care: temperature, top-k, top-p and min-p. Then penalties and stopping.
# 4. Do not compute twice: the key-value cache.
#
# **Ideas you need from earlier weeks**
#
# - **Generating text (week 21):** choose a token, add it to the text, run the model again.
# - **Softmax and logits (week 5):** softmax turns scores into probabilities that add up to 1.
# - **Sampling (week 12):** draw a token at random, by its probability.
# - **Causal mask (week 18):** a token may not look at later tokens.
# - **Queries, keys and values (week 17):** three views of every token.

# %%
# CORE: load the libraries and fix the random seed.
import math, time
from collections import Counter
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

# %% [markdown]
# **Notice:** the seed makes the random numbers the same in every run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, VIOLET, GREEN = "#2747D4", "#6B46C1", "#17694A"
RED, TEAL, GRAY = "#C62F45", "#0B8A94", "#8A92A6"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def show(p, title=""):
    print(title)
    for w, v in zip(words, p.tolist()):
        print(f"  {w:>6} {v:6.3f} " + "#" * round(40 * v))


def _bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def _chip(ax, x, y, text, color="black", fill="white", size=10):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
            bbox=dict(boxstyle="round,pad=0.35", fc=fill, ec=color, lw=1.4))


def draw_candidates(words, logits, probs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, values, color, name, d in [(axes[0], logits, VIOLET, "logit", 1),
                                       (axes[1], probs, GREEN, "probability", 3)]:
        ax.bar(words, values.tolist(), color=color)
        for i, v in enumerate(values.tolist()):
            ax.text(i, v, f"{v:.{d}f}", ha="center", fontsize=9, color=color,
                    va="bottom" if v >= 0 else "top")
        ax.set_title(name, color=color)
        ax.margins(y=0.14)
    axes[0].axhline(0, color=GRAY, lw=0.8)
    fig.suptitle('Candidates after "the cat sat on the"', y=1.04)
    plt.tight_layout(); plt.show()


def draw_corpus(sentences):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    half = (len(sentences) + 1) // 2
    for i, s in enumerate(sentences):
        col, row = divmod(i, half)
        ax.text(col * 0.52, half - row, f"{i + 1:2d}.  {s}", fontsize=10.5)
    ax.set_xlim(0, 1); ax.set_ylim(0.5, half + 0.8); _bare(ax)
    ax.set_title("The whole training text: 20 short sentences")
    plt.show()


def draw_rows(prompts):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharey=True)
    for ax, w in zip(axes.flat, prompts):
        row = bigram_logits[index[w]].exp()
        top = [j for j in row.argsort(descending=True, stable=True).tolist()
               if row[j] > 0][:4]
        ax.bar([vocab[j] for j in top], [row[j].item() for j in top], color=GREEN)
        for i, j in enumerate(top):
            ax.text(i, row[j].item(), f"{row[j].item():.2f}", ha="center",
                    va="bottom", fontsize=8.5, color=GREEN)
        ax.set_title(f'after "{w}"'); ax.set_ylim(0, 1.15); ax.set_xlim(-0.6, 3.6)
    plt.tight_layout(); plt.show()


def draw_circle(text):
    w = text.split()
    start = next(i for i in range(len(w)) if w[i] in w[i + 1:])
    length = w[start + 1:].index(w[start]) + 1
    loop_from = w.index("dog")
    fig, ax = plt.subplots(figsize=(11, 2.4))
    for i, word in enumerate(w[:18]):
        x, y = i % 9, 1 - i // 9
        circle = i >= loop_from
        _chip(ax, x, y, word, RED if circle else "black")
    ax.set_xlim(-0.6, 8.6); ax.set_ylim(-0.5, 1.5); _bare(ax)
    ax.set_title(f"Red: the circle of {length} words runs again and again", color=RED)
    plt.show()


def draw_beams(prompt, B, steps=5):
    beams = [([prompt], 1.0)]
    columns = [[([prompt], 1.0, True, None)]]
    for _ in range(steps):
        cand = []
        for n, (tokens, p, kept, _par) in enumerate(columns[-1]):
            if not kept or tokens[-1] == ".":
                continue
            row = bigram_logits[index[tokens[-1]]].exp()
            for j in row.nonzero().flatten().tolist():
                cand.append((tokens + [vocab[j]], p * row[j].item(), n))
        cand.sort(key=lambda c: -round(c[1], 7))
        columns.append([(t, p, i < B, par) for i, (t, p, par) in enumerate(cand[:5])])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for c, column in enumerate(columns):
        ax.text(c, 0.75, "prompt" if c == 0 else f"step {c}", ha="center", color=GRAY)
        for r, (tokens, p, kept, parent) in enumerate(column):
            color = GREEN if kept else GRAY
            if parent is not None:
                ax.plot([c - 0.72, c - 0.28], [-parent, -r], color=color,
                        lw=2 if kept else 0.8, zorder=0)
            word = tokens[-1] if tokens[-1] != "." else ".  (done)"
            _chip(ax, c, -r, f"{word}\n{p:.3f}", color,
                  "#E3F1EA" if kept else "white", 9.5)
    ax.set_xlim(-0.5, steps + 0.5); ax.set_ylim(-4.6, 1.1); _bare(ax)
    ax.set_title(f'Beam width {B}: green drafts are kept, gray drafts are removed')
    plt.show()


def draw_dists(panels):
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(min(4 * n, 12), 3.3), sharey=True,
                             squeeze=False)
    for ax, (title, p) in zip(axes[0], panels):
        p = p.tolist()
        for i, v in enumerate(p):
            if v > 0:
                ax.barh(i, v, color=GREEN)
                ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5,
                        color=GREEN)
            else:
                ax.text(0.01, i, "removed", va="center", fontsize=8.5, color=GRAY)
        ax.set_yticks(range(len(words))); ax.set_yticklabels(words)
        ax.set_title(title, fontsize=10.5); ax.set_xlim(0, 1.18)
    axes[0, 0].set_ylim(len(words) - 0.3, -0.7)
    plt.tight_layout(); plt.show()


def draw_topp(p, totals):
    fig, ax = plt.subplots(figsize=(8, 3.3))
    before = 0.0
    for i, (w, t) in enumerate(zip(words, totals.tolist())):
        kept = before < p
        ax.bar(i, t - before, bottom=before, color=GREEN if kept else GRAY)
        ax.text(i, t + 0.02, f"{t:.3f}", ha="center", fontsize=8.5)
        before = t
    ax.axhline(p, color="black", ls="--", lw=1)
    ax.text(7.4, p - 0.07, f"p = {p}", ha="right")
    ax.set_xticks(range(8)); ax.set_xticklabels(words); ax.set_ylim(0, 1.12)
    ax.set_title("Running total: green words are kept, gray words are removed")
    plt.show()


def draw_tally(expected, drawn):
    fig, ax = plt.subplots(figsize=(8, 3))
    x = range(len(words))
    ax.bar([i - 0.2 for i in x], expected, 0.4, color="white", ec=GREEN, lw=1.5,
           label="expected")
    ax.bar([i + 0.2 for i in x], drawn, 0.4, color=GREEN, label="share of 2,000 draws")
    ax.set_xticks(list(x)); ax.set_xticklabels(words); ax.legend()
    ax.set_title("The draws follow the probabilities")
    plt.show()


def draw_strategies(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    names = list(results)
    for ax, k, title in [(axes[0], 0, "distinct triples (higher: more varied)"),
                         (axes[1], 1, "average log p (closer to 0: more likely)")]:
        values = [results[n][k] for n in names]
        ax.barh(names, values, color="#555B6E")
        for i, v in enumerate(values):
            ax.text(v, i, f" {v:.2f} ", va="center", fontsize=9,
                    ha="left" if v >= 0 else "right")
        ax.set_title(title, fontsize=10.5); ax.invert_yaxis(); ax.margins(x=0.18)
    plt.tight_layout(); plt.show()


def draw_cache_grids(t):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, cached in zip(axes, [False, True]):
        for i in range(t):
            for j in range(t):
                new = i == t - 1 if cached else True
                color = VIOLET if new else "white"
                ax.add_patch(plt.Rectangle((j, t - 1 - i), 0.9, 0.9, fc=color,
                                           ec=GRAY, lw=0.8))
        if cached:
            for j in range(t - 1):
                ax.add_patch(plt.Rectangle((j, -1.3), 0.9, 0.6, fc=TEAL))
            ax.text((t - 1) / 2 - 0.6, -2.0, "stored keys", ha="center", color=TEAL)
        ax.add_patch(plt.Rectangle((t - 1, -1.3), 0.9, 0.6, fc=BLUE))
        ax.text(t - 0.55, -2.0, "new token", ha="center", color=BLUE, fontsize=9.5)
        ax.set_xlim(-0.2, t + 0.6); ax.set_ylim(-2.4, t + 0.1)
        ax.set_aspect("equal"); _bare(ax)
        count = t if cached else t * t
        ax.set_title(f"{'with' if cached else 'without'} the cache: {count} scores")
    fig.suptitle(f"Writing token {t}: violet squares are scores computed now", y=1.02)
    plt.tight_layout(); plt.show()


def draw_times(lengths, plain, cached):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(lengths, plain, "o-", color="black", label="no cache")
    axes[0].plot(lengths, cached, "s--", color=TEAL, label="KV cache")
    axes[0].set_xlabel("tokens generated"); axes[0].set_ylabel("seconds")
    axes[0].set_title("Measured time"); axes[0].legend()
    ts = range(1, 401)
    axes[1].plot(ts, [t * t for t in ts], color="black", label="no cache")
    axes[1].plot(ts, list(ts), color=TEAL, ls="--", label="KV cache")
    axes[1].set_xlabel("position being generated")
    axes[1].set_ylabel("attention scores for this token")
    axes[1].set_title("Work per token"); axes[1].legend()
    plt.tight_layout(); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Take the largest
#
# **Why start here:** last week's loop had four moves. The third move, choosing a token, is a decision of its own.
#
# Say a model has read "the cat sat on the". It gives a score to eight candidate words.
#
# The scores are called **logits**. They are made up for this example.
#
# `show` comes from the drawing tools. It prints each word with its probability and a bar of `#` signs.

# %%
# CORE: eight candidates, their logits, and softmax.
words = ["mat", "floor", "sofa", "roof", "table", "moon", "idea", "of"]
logits = torch.tensor([3.0, 2.4, 2.2, 1.5, 1.2, 0.2, -1.0, -2.5])
probs = torch.softmax(logits, dim=-1)

show(probs, "probabilities")

# %%
# PICTURE: logits on the left, probabilities on the right.
draw_candidates(words, logits, probs)

# %% [markdown]
# **Notice:** softmax keeps the order. Every probability is above 0, and together they are 1.

# %%
# CORE: the running totals, and the share of the three least likely words.
print("running total:", probs.sort(descending=True).values.cumsum(0))
print(f"moon, idea and of together: {probs[5:].sum().item():.3f}")

# %% [markdown]
# **Greedy decoding** takes the most probable word every time. It is **deterministic**: the same prompt always gives the same text.

# %%
# CORE: greedy decoding is one line.
def greedy(logits):
    return logits.argmax(dim=-1)

print("greedy picks:", words[greedy(logits)])

# %% [markdown]
# **Decide first.** You run greedy decoding 100 times on this prompt. How often does it pick "floor"?
#
# The answer is never. Greedy takes "mat" every time.
#
# ### A model that writes
#
# To see many steps, we need a model that writes. We use the bigram model of week 12.
#
# It looks at one word only. It counts which word follows which.

# %%
# CORE: the training text, as one long list of words.
corpus = """the cat sat on the mat . the cat saw the dog . the dog ran to the door .
the dog sat by the fire . a bird sat on the roof . the bird saw a cat .
the cat ran to the garden . a dog slept by the door . the old dog slept on the mat .
the old cat slept by the fire . a small bird sang in the garden .
the small cat saw a small bird . we saw the dog in the garden . we sat by the fire .
the rain fell on the roof . the rain fell on the garden . a cat slept in the garden .
the dog saw the rain . we ran to the old garden . the bird sang by the door .""".split()

# %%
# PICTURE: the 20 sentences.
draw_corpus([s.strip() + " ." for s in " ".join(corpus).split(".") if s.strip()])

# %% [markdown]
# **Notice:** the text is tiny. You can check every number of this model by hand.

# %%
# CORE: count the word pairs, then turn the counts into log-probabilities.
vocab = sorted(set(corpus))
index = {w: i for i, w in enumerate(vocab)}
counts = torch.zeros(len(vocab), len(vocab))
for a, b in zip(corpus, corpus[1:]):
    counts[index[a], index[b]] += 1
bigram_logits = torch.log(counts / counts.sum(1, keepdim=True))
print(len(corpus), "words in the corpus,", len(vocab), "in the vocabulary")

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `vocab`, `index` | The list of different words, and the number of each word. |
# | `counts[...] += 1` | Counts each pair of neighbor words. |
# | `torch.log(...)` | Log-probabilities. Softmax turns them back into the probabilities. |
#
# A pair that never appears gets minus infinity. Its probability is 0.

# %%
# CORE: the words most likely to follow "the".
row = bigram_logits[index["the"]].exp()
top = row.argsort(descending=True)[:5].tolist()
print("after 'the':", {vocab[i]: round(row[i].item(), 2) for i in top})

# %%
# PICTURE: what may follow eight of the words.
draw_rows(["we", "ran", "to", "the", "dog", "slept", "by", "old"])

# %% [markdown]
# **Decide first.** Start at "we" and always take the tallest bar. In a tie, take the first one. What do you write?

# %%
# CORE: the generation loop. The last word chooses the next one.
def generate(prompt, choose, length=20):
    out = prompt.split()
    for _ in range(length):
        out.append(vocab[int(choose(bigram_logits[index[out[-1]]]))])
    return " ".join(out)

circle_text = generate("we", greedy)
print(circle_text)

# %%
# PICTURE: the same text. The circle is red.
draw_circle(circle_text)

# %% [markdown]
# **Notice:** "dog slept by the" comes back forever. The same last word always gives the same next word.
#
# Large models read thousands of tokens, and they still loop in long open text. After a phrase stands twice, a third time is likely.
#
# Greedy also never looks ahead. It cannot choose a weaker word that leads to a better sentence.
#
# **Keep this.** Greedy decoding always takes the most probable token. It gives the same text every time, and in long open text it tends to run in a circle.
#
# ## 2. Keep several drafts: beam search
#
# **Why now:** greedy never looks ahead. **Beam search** keeps several unfinished sentences, called **beams**.
#
# The number of drafts it keeps is the **beam width**, written B.
#
# **Decide first.** "we ran to the garden ." has five steps: 0.33, 1.00, 1.00, 0.16 and 1.00. What is the probability of the whole draft?

# %%
# CORE: the draft by hand. Multiply the probability of each step.
draft, p = "we ran to the garden .".split(), 1.0
for a, b in zip(draft, draft[1:]):
    step = (counts[index[a], index[b]] / counts[index[a]].sum()).item()
    p *= step
    print(f"{a:>6} -> {b:<6}  {step:.3f}   draft so far {p:.4f}")

# %% [markdown]
# **Notice:** each further word can only keep or lower the probability.
#
# Now the search. At every step it extends each draft with every possible next word. It keeps the best B.

# %%
# CORE: beam search. Scores are sums of log-probabilities.
def beam_search(prompt, B, max_len=8, verbose=False):
    beams, finished = [(prompt.split(), 0.0)], []
    for step in range(max_len):
        candidates = []
        for tokens, score in beams:
            log_probs = bigram_logits[index[tokens[-1]]]
            for j in torch.isfinite(log_probs).nonzero().flatten().tolist():
                candidates.append((tokens + [vocab[j]], score + log_probs[j].item()))
        candidates.sort(key=lambda c: -c[1])
        kept = candidates[:B]
        if verbose:
            print(f"step {step + 1}: {len(candidates)} candidates, keep")
            for tokens, score in kept:
                print(f"    {math.exp(score):.4f}  {' '.join(tokens)}")
        finished += [c for c in kept if c[0][-1] == "."]   # a full stop ends it
        beams = [c for c in kept if c[0][-1] != "."]
        if not beams:
            break
    return sorted(finished or beams, key=lambda c: -c[1])

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `beams`, `finished` | The drafts still growing, and the drafts that ended. |
# | `for tokens, score in beams` | Extends each draft with every word that can follow. |
# | `score + log_probs[j]` | Adds logs. This is the same as multiplying probabilities. |
# | `candidates[:B]` | Keeps the best B drafts. |
# | `c[0][-1] == "."` | A draft with a full stop is finished. It leaves the search. |
#
# A product of many small numbers is too small to store. So we add logarithms.

# %%
# CORE: width 2, step by step.
best = beam_search("we", B=2, verbose=True)[0]

# %%
# PICTURE: the first five steps of that search.
draw_beams("we", 2)

# %% [markdown]
# **Notice:** width 2 keeps "garden" beside "dog" for one step. That is enough to finish a sentence.

# %%
# CORE: the same prompt with several widths.
for B in [1, 2, 4, 16]:
    tokens, score = beam_search("we", B)[0]
    print(f"B = {B:2d}   probability {math.exp(score):.4f}   {' '.join(tokens)}")

# %% [markdown]
# With B = 1 this is greedy decoding, and it never reaches a full stop. Width 2 already finds a finished sentence.
#
# **Decide first.** The prompt is now "old". Does a wider beam only change the probability a little?

# %%
# CORE: the prompt "old" with widths 2 and 3.
found = {B: beam_search("old", B)[0] for B in [2, 3]}
for B, (tokens, score) in found.items():
    print(f"B = {B}   probability {math.exp(score):.4f}   {' '.join(tokens)}")
print(f"ratio: {math.exp(found[3][1] - found[2][1]):.0f} times")

# %% [markdown]
# **Notice:** width 3 finds a sentence about 45 times more probable. It says almost nothing.

# %% [markdown]
# ### When the most probable text is not the best text
#
# Is wider always better? The model is so small that we can check **every** sentence of up to 8 words.

# %%
# CORE: list every sentence that ends with a full stop.
def all_sentences(tokens, score, left):
    found = []
    if tokens[-1] == ".":
        found.append((tokens, score))
    elif left > 0:
        log_probs = bigram_logits[index[tokens[-1]]]
        for j in torch.isfinite(log_probs).nonzero().flatten().tolist():
            more = tokens + [vocab[j]]
            found += all_sentences(more, score + log_probs[j].item(), left - 1)
    return found

# %% [markdown]
# **Notice:** the function calls itself once for each possible next word. Each call gives back a list of the finished sentences it found, and `found +=` joins these lists.

# %%
# CORE: the best sentence of all, beside the best that width 4 finds.
for prompt in ["we", "old", "bird"]:
    exact = max(all_sentences([prompt], 0.0, 8), key=lambda c: c[1])
    beam = " ".join(beam_search(prompt, 4)[0][0])
    print(f"{prompt:5s} best of all: {' '.join(exact[0]):24s} "
          f"{math.exp(exact[1]):.4f}   width 4: {beam}")

# %% [markdown]
# Width 4 finds the best sentence for all three prompts. But "old garden ." and "bird ." say almost nothing.
#
# Short texts win, because every extra word multiplies by at most 1. Dividing the score by the length softens this, and translation systems do so.
#
# People do not write the most probable sentence. Beam search helps where there is close to one right answer.
#
# **Keep this.** Beam search keeps the B most probable drafts at every step. It suits tasks with one right answer, and it makes open writing bland.
#
# ## 3. Draw, with care
#
# **Why now:** where many answers are good, we do better to draw one. **Sampling** draws a word by its probability.
#
# The danger is the **tail**: the many unlikely words. Together they get picked now and then, and one strange word can spoil the rest.
#
# Four controls are in common use. Each one is a function from logits to logits, so they can be chained.
#
# ### Temperature
#
# Divide every logit by the **temperature**, written T, before softmax. In words: probability = softmax(logit / T).
#
# $$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$
#
# **Decide first.** "mat" has logit 3.0 and "roof" 1.5. With T = 0.5, is "mat" more or less ahead?

# %%
# CORE: the gap and the ratio of "mat" to "roof", at T = 1 and T = 0.5.
for T in [1.0, 0.5]:
    gap = (logits[0] - logits[3]).item() / T
    print(f"T = {T}: gap {gap:.1f}   mat is {math.exp(gap):.1f} times as likely")

# %% [markdown]
# **Notice:** T = 0.5 doubles the gap, from 1.5 to 3.0.

# %%
# CORE: temperature is one division.
def with_temperature(logits, T):
    return logits / T

cold = torch.softmax(with_temperature(logits, 0.5), dim=-1)
hot = torch.softmax(with_temperature(logits, 2.0), dim=-1)
print("T = 0.5:", cold)
print("T = 2  :", hot)

# %%
# PICTURE: the same eight words at three temperatures.
draw_dists([("T = 0.5", cold), ("T = 1", probs), ("T = 2", hot)])

# %% [markdown]
# **Notice:** at T = 2 the word "of" rises from 0.002 to 0.017. No word is removed.
#
# The **entropy** measures how open the draw is. A higher number means less certainty.

# %%
# CORE: five temperatures and their entropy.
for T in [0.3, 0.7, 1.0, 1.5, 5.0]:
    p = torch.softmax(with_temperature(logits, T), dim=-1)
    entropy = -(p * p.log()).sum().item()
    print(f"T = {T:3.1f}   mat {p[0]:.3f}   moon {p[5]:.3f}   of {p[7]:.4f}   "
          f"entropy {entropy:.2f} nats")
print(f"uniform over 8 words would have entropy {math.log(8):.2f}")

# %% [markdown]
# Temperature never removes a word and never changes the order. As T goes to 0, sampling becomes greedy decoding.
#
# ### Top-k
#
# **Top-k** keeps the k highest logits. It sets the rest to minus infinity, like the causal mask. Softmax then rescales the kept ones.

# %%
# CORE: keep the k highest logits.
def top_k(logits, k):
    kth = logits.topk(min(k, logits.shape[-1])).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))

three = torch.softmax(top_k(logits, 3), dim=-1)
show(three, "top-k with k = 3")
print("kept:", ", ".join(f"{v:.2f}" for v in three[:3].tolist()))

# %%
# PICTURE: before and after top-k.
draw_dists([("all eight words", probs), ("top-k = 3", three)])

# %% [markdown]
# **Notice:** the tail is gone, and the three kept words add up to 1.
#
# The weakness: k is fixed. After "the capital of France is", one word fits. After "my favorite food is", hundreds do.
#
# ### Top-p, or nucleus sampling
#
# **Top-p** adapts. Sort the words by probability, and add them up until the total reaches p. The kept group is the **nucleus**.
#
# **Decide first.** p is 0.4, and "mat" alone has 0.405. We remove every word whose total, **with the word itself**, is at least 0.4. What is left?

# %%
# PICTURE: the running totals, with p = 0.8.
draw_topp(0.8, probs.cumsum(0))

# %% [markdown]
# **Notice:** two words reach only 0.627. So "sofa" is needed too.
#
# The code drops a word if the total **ahead of** it has already reached p. So the word that crosses the line is kept.

# %%
# CORE: top-p, line by line.
def top_p(logits, p):
    sorted_logits, order = logits.sort(dim=-1, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    before = probs.cumsum(dim=-1) - probs              # total ahead of each word
    sorted_logits = sorted_logits.masked_fill(before >= p, float("-inf"))
    return torch.empty_like(logits).scatter(-1, order, sorted_logits)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `sort(...)` | The logits from high to low. `order` remembers where each one was. |
# | `softmax(sorted_logits)` | Their probabilities. |
# | `probs.cumsum - probs` | The total ahead of each word: 0.000, 0.405, 0.627, ... |
# | `masked_fill(before >= p, ...)` | Removes the words that start at p or later. |
# | `scatter(-1, order, ...)` | Puts the logits back in the original order. |

# %%
# CORE: top-p with p = 0.8.
show(torch.softmax(top_p(logits, 0.8), dim=-1), "top-p with p = 0.8")

# %% [markdown]
# ### A mistake: the word itself is counted
#
# The next cell is the same function, but without `- probs`. We run it with p = 0.4.

# %%
# CORE: the mistake, on purpose.
def top_p_wrong(logits, p):
    sorted_logits, order = logits.sort(dim=-1, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    before = probs.cumsum(dim=-1)                      # mistake: "- probs" is gone
    sorted_logits = sorted_logits.masked_fill(before >= p, float("-inf"))
    return torch.empty_like(logits).scatter(-1, order, sorted_logits)

# %% [markdown]
# **Notice:** only the line with `before` is different.

# %%
# CORE: what is left, and what softmax makes of it.
wrong = top_p_wrong(logits, 0.4)
print("logits :", wrong)
print("softmax:", torch.softmax(wrong, dim=-1))

# %% [markdown]
# **Notice:** every word is removed. Softmax gives `nan`, "not a number", so there is nothing to draw from.

# %%
# CORE: the fix. The subtraction is back.
fixed = top_p(logits, 0.4)
print("logits :", fixed)
print("softmax:", torch.softmax(fixed, dim=-1))

# %%
# PICTURE: the mistake and the fix.
draw_dists([("mistake: nothing left", torch.zeros(8)),
            ("fixed: one word left", torch.softmax(fixed, dim=-1))])

# %% [markdown]
# Now the reason top-p exists. Compare a confident and an unsure model at the same p.

# %%
# CORE: two made-up sets of logits.
confident = torch.tensor([6.0, 1.0, 0.5, 0.2, 0.0, -0.5, -1.0, -2.0])
unsure = torch.tensor([1.10, 1.00, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60])

# %%
# PICTURE: their probabilities.
draw_dists([("confident", torch.softmax(confident, -1)),
            ("unsure", torch.softmax(unsure, -1))])

# %%
# CORE: how many words each control keeps.
for name, l in [("confident", confident), ("unsure", unsure)]:
    by_p = torch.isfinite(top_p(l, 0.9)).sum().item()
    by_k = torch.isfinite(top_k(l, 3)).sum().item()
    print(f"{name:10s} top-p 0.9 keeps {by_p}    top-k 3 keeps {by_k}")

# %% [markdown]
# **Notice:** top-p keeps 1 word when the model is sure, and 7 when it is not. Top-k always keeps 3.
#
# ### Min-p
#
# **Min-p** keeps every word with at least a fraction m of the **top** word's probability. It needs no sorting.

# %%
# CORE: min-p.
def min_p(logits, m):
    p = torch.softmax(logits, dim=-1)
    low = p < m * p.max(dim=-1, keepdim=True).values
    return logits.masked_fill(low, float("-inf"))

kept = [w for w, l in zip(words, min_p(logits, 0.1)) if torch.isfinite(l)]
print("min-p 0.1 keeps:", kept)

# %% [markdown]
# ### The order of the controls
#
# **Decide first.** Top-p stays at 0.8, and the temperature goes up. How many words survive?

# %%
# CORE: temperature first, then top-p.
for T in [1.0, 1.5, 2.0]:
    left = torch.isfinite(top_p(with_temperature(logits, T), 0.8))
    print(f"T = {T}: {int(left.sum())} words:", [w for w, k in zip(words, left) if k])

# %% [markdown]
# A higher temperature spreads probability into the tail. So more words enter the nucleus.
#
# Libraries apply the controls in different orders. The same settings can behave differently in two of them.

# %%
# CORE: all the controls in one function.
def sample(logits, T=1.0, k=None, p=None, m=None):
    if T == 0:
        return greedy(logits)
    logits = with_temperature(logits, T)
    if k is not None:
        logits = top_k(logits, k)
    if p is not None:
        logits = top_p(logits, p)
    if m is not None:
        logits = min_p(logits, m)
    return torch.multinomial(torch.softmax(logits, dim=-1), 1)[0]

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `if T == 0` | Temperature 0 means greedy decoding. |
# | `with_temperature` | Always first. |
# | `top_k`, `top_p`, `min_p` | Each removes words, if you ask for it. |
# | `torch.multinomial(..., 1)` | Draws one word by its probability. |

# %%
# CORE: draw 2,000 words and count them.
torch.manual_seed(0)
tally = Counter(words[sample(logits, T=0.8, p=0.9)] for _ in range(2000))
expected = torch.softmax(top_p(with_temperature(logits, 0.8), 0.9), dim=-1).tolist()
for w, e in zip(words, expected):
    print(f"{w:>6}   expected {e:.3f}   drawn {tally[w] / 2000:.3f}")

# %%
# PICTURE: expected and drawn shares.
draw_tally(expected, [tally[w] / 2000 for w in words])

# %% [markdown]
# **Keep this.** Temperature reshapes the whole distribution and removes nothing. Top-k keeps a fixed number of tokens. Top-p keeps as many tokens as it takes to reach a total of p.
#
# ## Penalties and stopping
#
# **Why now:** some repetition survives sampling, and the loop must end somewhere.
#
# Penalties change the logits of words that are already in the text.
#
# - **Repetition penalty:** a written word gets less likely, by a factor r, once. A positive logit is divided by r. A negative one is multiplied by r.
# - **Frequency penalty:** subtract alpha for **each** time the word was written.
# - **Presence penalty:** subtract alpha once, if the word was written at all.
#
# **Decide first.** "the" was written 3 times, and alpha is 0.3. How much is taken from its logit?

# %%
# CORE: the repetition penalty.
def repetition_penalty(logits, previous, r):
    out = logits.clone()
    ids = torch.tensor(sorted(set(previous)), dtype=torch.long)
    out[ids] = torch.where(out[ids] > 0, out[ids] / r, out[ids] * r)
    return out

# %% [markdown]
# **Notice:** `torch.where` divides the positive logits and multiplies the negative ones.

# %%
# CORE: the frequency and the presence penalty.
def frequency_penalty(logits, previous, alpha):
    counts = torch.bincount(torch.tensor(previous), minlength=len(logits))
    return logits - alpha * counts

def presence_penalty(logits, previous, alpha):
    counts = torch.bincount(torch.tensor(previous), minlength=len(logits))
    return logits - alpha * (counts > 0).float()

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `previous` | The numbers of the words already written. |
# | `torch.bincount` | Counts how often each word was written. |
# | `counts > 0` | 1 if the word appeared, else 0. |

# %%
# CORE: "mat" was written three times, "sofa" once.
already = [0, 0, 0, 2]
print("original          ", logits)
print("repetition, r=1.5 ", repetition_penalty(logits, already, 1.5))
print("frequency, a=0.3  ", frequency_penalty(logits, already, 0.3))
print("frequency, a=0.5  ", frequency_penalty(logits, already, 0.5))
print("presence,  a=0.5  ", presence_penalty(logits, already, 0.5))

# %% [markdown]
# **Notice:** with alpha 0.3, "mat" loses 0.9. A penalty cannot tell a silly repeat from a needed one.
#
# Now greedy decoding with a frequency penalty, on the prompt that ran in a circle.

# %%
# CORE: greedy decoding with a frequency penalty.
def penalized_greedy(prompt, alpha, length=20):
    ids = [index[w] for w in prompt.split()]
    for _ in range(length):
        scores = frequency_penalty(bigram_logits[ids[-1]], ids, alpha)
        ids.append(scores.argmax().item())
    return " ".join(vocab[i] for i in ids)

for alpha in [0.0, 0.3, 1.0]:
    print(f"alpha {alpha}: {penalized_greedy('we', alpha)}")

# %% [markdown]
# A penalty of 0.3 pulls the circle apart. Penalties are blunt, so use small values, and none for code.
#
# The loop must also end. It stops at a special **end token** or a chosen **stop string**.
#
# The model may never produce one. So there is also a hard limit on the number of new tokens.

# %%
# CORE: write until a full stop, or until the limit.
def write(prompt, max_new=30, stop=".", **settings):
    ids = [index[w] for w in prompt.split()]
    for _ in range(max_new):
        ids.append(int(sample(bigram_logits[ids[-1]], **settings)))
        if vocab[ids[-1]] == stop:
            return " ".join(vocab[i] for i in ids), "stop token"
    return " ".join(vocab[i] for i in ids), "length limit"

# %% [markdown]
# **Notice:** the function also says why it ended.

# %%
# CORE: two texts at T = 0, two at T = 1.
torch.manual_seed(3)
for settings in [dict(T=0), dict(T=1.0)]:
    for _ in range(2):
        text, reason = write("the", max_new=12, **settings)
        print(f"T = {settings['T']}:  {text}   [ended by {reason}]")

# %% [markdown]
# ### Measure the strategies
#
# "Repetitive" can be measured. A **triple** is three words in a row. We take the share of triples that are distinct.
#
# We also average the log-probability per word. Closer to 0 means the model finds the text more likely.

# %%
# CORE: the two measures of one text.
def stats(text):
    w = text.split()
    triples = list(zip(w, w[1:], w[2:]))
    lp = sum(bigram_logits[index[a], index[b]].item() for a, b in zip(w, w[1:]))
    return len(set(triples)) / len(triples), lp / (len(w) - 1)

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `triples` | Every run of three words. |
# | `lp` | The log-probabilities of all the steps, added up. |
# | `len(set(triples))` | How many triples are different. |

# %%
# CORE: six strategies, 20 texts of 60 words each.
torch.manual_seed(0)
strategies = {"greedy": dict(T=0), "T = 0.3": dict(T=0.3), "T = 1": dict(T=1.0),
              "top-k 2": dict(k=2), "top-p 0.7": dict(p=0.7), "T = 3": dict(T=3.0)}
results = {}
for name, s in strategies.items():
    runs = [stats(generate("the", lambda l: sample(l, **s), 60)) for _ in range(20)]
    results[name] = [sum(r[i] for r in runs) / 20 for i in (0, 1)]
    print(f"{name:10s} distinct triples {results[name][0]:.2f}   "
          f"average log p {results[name][1]:.2f}")

# %%
# CORE: one text from three of them.
for name in ["greedy", "top-p 0.7", "T = 3"]:
    s = strategies[name]
    print(f"{name:10s}", generate("the", lambda l: sample(l, **s), length=22))

# %%
# PICTURE: the two measures side by side.
draw_strategies(results)

# %% [markdown]
# The two charts pull against each other. Greedy text is very likely and very repetitive. Variety costs likelihood.
#
# Our model gives most pairs probability 0. So even at T = 3 its text stays locally sensible. A real model has a long tail.
#
# ### Four strategies on one prompt
#
# The lesson page compares four strategies with 18 new words each. Here they all ignore full stops.
#
# **Decide first.** If we write again, which of the four texts can change?

# %%
# CORE: beam search of width 4 that does not stop at a full stop.
def beam_text(prompt, B=4, length=18):
    beams = [([prompt], 0.0)]
    for _ in range(length):
        cand = []
        for tokens, score in beams:
            row = bigram_logits[index[tokens[-1]]]
            for j in torch.isfinite(row).nonzero().flatten().tolist():
                cand.append((tokens + [vocab[j]], score + row[j].item()))
        beams = sorted(cand, key=lambda c: -round(c[1], 6))[:B]
    return " ".join(beams[0][0])

# %% [markdown]
# **Notice:** this is `beam_search` without the full-stop rule. `round` keeps ties in their first order.

# %%
# CORE: the four texts and their two measures.
torch.manual_seed(1)
four = {"greedy": generate("the", greedy, 18),
        "beam, width 4": beam_text("the"),
        "T = 1": generate("the", lambda l: sample(l, T=1.0), 18),
        "top-p 0.7": generate("the", lambda l: sample(l, p=0.7), 18)}
for name, text in four.items():
    triples, lp = stats(text)
    print(f"{name}: distinct triples {triples:.0%}, average log p {lp:.2f}\n   {text}")

# %% [markdown]
# Greedy and beam search never change, because nothing in them is random. Beam search has the average log p closest to 0.
#
# The page draws its random words with another generator. So its two sampled texts differ from these.
#
# **A reasonable start** (measure on your own examples):
#
# | Task | Settings | Reason |
# |---|---|---|
# | Extracting fields, classifying, arithmetic | greedy, or T near 0 | One right answer. |
# | Translation, transcription | beam search with length normalization, or greedy | Close to one right answer. |
# | Chat, explanations | T 0.7 to 1, top-p 0.9 to 0.95 | Variety without the tail. |
# | Brainstorming, fiction | T around 1, several samples | Variety is the goal. |
#
# **Keep this.** Decoding settings choose a point between likely and varied text. An end token and a hard limit stop the loop.
#
# ## 4. Do not compute twice: the key-value cache
#
# **Why now:** last week's loop sends the whole text through the model for every new token.
#
# **Decide first.** The text has 500 tokens. In one head, every token gets a score with every token. How many scores is that?

# %%
# CORE: all scores of 500 tokens, and the ones of the newest token.
n = 500
print(f"whole table: {n * n:,}    row of the newest token: {n}")

# %% [markdown]
# With the causal mask, earlier tokens never see a new token. So their keys and values **cannot change**.
#
# Store them. The new token brings its own query, key and value, and needs one row of scores.

# %%
# PICTURE: the scores for token 8, without and with stored keys.
draw_cache_grids(8)

# %%
# CORE: add up the scores for all tokens up to n, in one head.
def scores_computed(n, use_cache):
    return sum(t if use_cache else t * t for t in range(1, n + 1))

for n in [13, 14, 16]:
    print(f"{n} tokens: {scores_computed(n, False):,} without the cache, "
          f"{scores_computed(n, True):,} with it")

# %% [markdown]
# **Notice:** without the cache, the total passes 1,000 at token 14.
#
# Now a small transformer. Read the table first: it shows what the cached attention does.
#
# | Code | What it does |
# |---|---|
# | `q, k, v = ...` | The three views of the tokens that go in now. |
# | `torch.cat([cache[0], k], dim=2)` | Puts the stored keys in front of the new one. Same for values. |
# | `is_causal=cache is None` | Masks the future only when the whole prompt goes in. |
# | `return ..., (k, v)` | The output, and the longer cache. |

# %%
# CORE: attention that can use a cache.
class CachedAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x, cache=None):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2)
                   for t in self.qkv(x).split(d, dim=-1))
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)      # old keys, then the new one
            v = torch.cat([cache[1], v], dim=2)
        # One new token: all stored tokens are its past, so no mask is needed.
        z = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        return self.out(z.transpose(1, 2).reshape(B, T, d)), (k, v)

# %% [markdown]
# **Notice:** `view` and `transpose` cut the vectors into h heads, as in week 18.

# %%
# CORE: a small GPT that passes the caches along.
class SmallGPT(nn.Module):
    def __init__(self, vocab=200, d=128, layers=3, h=4, context=600):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(context, d)
        self.attn = nn.ModuleList([CachedAttention(d, h) for _ in range(layers)])
        self.mlp = nn.ModuleList([nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            for _ in range(layers)])
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, ids, caches=None):
        seen = 0 if caches is None else caches[0][0].shape[2]     # tokens stored
        x = self.tok(ids) + self.pos(torch.arange(seen, seen + ids.shape[1]))
        new = []
        for i in range(len(self.attn)):
            a, c = self.attn[i](self.n1[i](x), None if caches is None else caches[i])
            new.append(c)
            x = x + a
            x = x + self.mlp[i](self.n2[i](x))
        return self.head(self.norm(x)), new

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `tok`, `pos` | A table for tokens and a table for positions. |
# | `attn`, `mlp`, `n1`, `n2` | The parts of three blocks, as in week 20. |
# | `seen` | How many tokens are already stored. |
# | `torch.arange(seen, ...)` | The positions of the new tokens start after the stored ones. |
# | `new.append(c)` | Keeps the longer cache of each layer. |

# %%
# CORE: build the model. It is not trained.
torch.manual_seed(0)
model = SmallGPT().eval()

# %% [markdown]
# Two details cause bugs. The new token's **position** is the number of stored tokens, not 0.
#
# And the mask is needed only when a whole sequence goes in at once.
#
# The model is untrained. We test speed and equality, not writing.

# %%
# CORE: the plain loop, greedy.
@torch.no_grad()
def generate_plain(ids, n):
    for _ in range(n):
        logits, _ = model(ids)                       # the whole text, every time
        ids = torch.cat([ids, logits[:, -1:].argmax(-1)], dim=1)
    return ids

# %% [markdown]
# **Notice:** `model(ids)` runs every token again at each step.

# %%
# CORE: the cached loop, greedy.
@torch.no_grad()
def generate_cached(ids, n):
    logits, caches = model(ids)                      # the prompt, once
    for i in range(n):
        new = logits[:, -1:].argmax(-1)
        ids = torch.cat([ids, new], dim=1)
        if i < n - 1:
            logits, caches = model(new, caches)      # one token in
    return ids

# %% [markdown]
# **Line by line**
#
# | Code | What it does |
# |---|---|
# | `model(ids)` | The prompt goes in once, at the start. |
# | `logits[:, -1:].argmax(-1)` | The greedy choice from the last position. |
# | `model(new, caches)` | Cached loop: only the newest token goes in. |

# %%
# CORE: do the two loops write the same 100 tokens?
prompt = torch.randint(0, 200, (1, 10))
a, b = generate_plain(prompt, 100), generate_cached(prompt, 100)
print("same 100 tokens:", torch.equal(a, b))

# %%
# CORE: compare the logits themselves, token by token.
with torch.no_grad():
    full, _ = model(a)
    logits, caches = model(a[:, :50])
    stepwise = [logits[:, -1]]
    for t in range(50, a.shape[1]):
        logits, caches = model(a[:, t:t + 1], caches)
        stepwise.append(logits[:, -1])
gap = (full[:, 49:] - torch.stack(stepwise, dim=1)).abs().max().item()
print("largest difference in any logit:", gap)

# %% [markdown]
# The tokens are identical, and the logits are equal up to rounding. Now the time.

# %%
# CORE: the time of one run. The best of 3 runs hides other work on the machine.
def best_time(loop, n):
    times = []
    for _ in range(3):
        t = time.perf_counter(); loop(prompt, n)
        times.append(time.perf_counter() - t)
    return min(times)

# %% [markdown]
# **Notice:** `loop` is one of the two functions above.

# %%
# CORE: time both loops for four lengths.
lengths = [50, 100, 200, 400]
generate_plain(prompt, 5); generate_cached(prompt, 5)            # warm up
plain = [best_time(generate_plain, n) for n in lengths]
cached = [best_time(generate_cached, n) for n in lengths]
for n, p, c in zip(lengths, plain, cached):
    print(f"{n:3d} new tokens   plain {p:6.2f} s   cached {c:6.2f} s"
          f"   {p / c:.1f} times faster")

# %%
# PICTURE: the measured time, and the scores for each token.
draw_times(lengths, plain, cached)

# %%
# CORE: the scores needed to write 400 tokens, in one head.
print(f"{scores_computed(400, False):,} without, "
      f"{scores_computed(400, True):,} with the cache")

# %% [markdown]
# Your times depend on your machine. The score count does not.
#
# Without a cache, token number t needs t² scores in one head. With it, t scores.
#
# ### What the cache costs
#
# The cache trades computing for memory. It stores one key and one value for each token in each layer.

# %%
# CORE: count the stored numbers.
size = sum(k.numel() + v.numel() for k, v in caches)
layers, d, tokens = 3, 128, caches[0][0].shape[2]
print(f"numbers stored for {tokens} tokens: {size:,}  =  "
      f"2 x {layers} layers x {tokens} tokens x {d}")

# %%
# CORE: the same count for a large model, in gigabytes.
large = 2 * 32 * 8000 * 4096 * 2    # key and value, layers, tokens, width, bytes
print(f"32 layers, width 4,096, 8,000 tokens: {large / 1e9:.1f} GB "
      "for one conversation")

# %% [markdown]
# Serving many long conversations at once is a memory problem. Week 34 is about that.
#
# **Keep this.** The key-value cache stores the keys and values of the text so far. A causal mask guarantees that they cannot change. The output is the same, each new token costs one row of attention, and memory is the price.
#
# ## Recap: the page to keep
#
# | Method | What it does | When to use it |
# |---|---|---|
# | Greedy | takes the most probable token | short answers with one right solution |
# | Beam search | keeps the B most probable drafts | translation, transcription |
# | Temperature | divides the logits by T | to make draws bolder or safer |
# | Top-k | keeps the k most probable tokens | a fixed cut of the tail |
# | Top-p | keeps tokens until the total reaches p | a cut that adapts |
# | Penalties | lower the logits of written tokens | against repeats, in small doses |
# | KV cache | stores keys and values | always, when generating long text |
#
# - Decoding is separate from the model: it goes from logits to the next token.
# - Greedy decoding loops. Beam search finds more probable text, which is not always better text.
# - Temperature reshapes. Top-k, top-p and min-p cut the tail.
# - Penalties act on what is already written.
# - An end token or a stop string, and a length limit, end the text.
# - The key-value cache gives the same output with much less work and more memory.
#
# **Next:** the practice notebook. Then the next phase, where the model gets real data and real scale.
