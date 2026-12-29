# %% [markdown]
# # Week 29 · Instruction tuning and chat formats
#
# Ask a freshly pretrained model a question. It may answer with more questions.
# A **pretrained** model has read a lot of text and learned to continue it.
# A pretrained model with no further training is called a **base model**.
#
# This week asks one question. **The model knows the answer. Why does it not give it?**
#
# Training a pretrained model a bit more, for a new job, is **fine-tuning**.
# Fine-tuning on examples of a request and a good answer is **instruction tuning**.
# Last week the model gave a label. This week it must give text.
#
# **What we build**
#
# 1. A tiny base model, pretrained on plain documents.
# 2. A chat template: one row of tokens, with markers that say who speaks.
# 3. Labels that grade only the answer, and batches of rows with different lengths.
# 4. The tuned assistant, and a test of whether it stops.
# 5. Three mistakes: a wrong template, no mask, and one wording only.
#
# **How real work differs.** A real base model is downloaded and has billions of weights.
# It is tuned on thousands of talks or more.
# Ours is pretrained here, and its world has eight letters and four kinds of task.
# The ideas for the template, the mask and the padding are the same at any size.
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
# | Blue | the user's words |
# | Violet | the system's words |
# | Amber | special tokens, the markers |
# | Green | the assistant's words, and what is graded |
# | Gray | padding, or not graded |
# | Rose | wrong, or a mistake |

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Next-token prediction** (week 12): the model guesses the next word of a text.
# - **Special token** (week 13): a vocabulary entry that stands for a signal, not a word.
# - **Causal mask** (week 18): a word can look only at itself and earlier words.
# - **Greedy decoding** (week 22): always take the most likely next token.

# %%
# CORE: load the libraries and fix the random numbers.
import copy, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny tables: one thread is faster than several

# %% [markdown]
# A **seed** fixes the random numbers. So you get the same results each time you run.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, VIOLET, AMBER, GREEN = "#2747D4", "#6B45B8", "#C77700", "#17694A"
GRAY, ROSE, INK = "#8A92A6", "#C62F45", "#20242F"
COLOR = {"user": BLUE, "sys": VIOLET, "sp": AMBER, "ans": GREEN, "pad": GRAY,
         "bad": ROSE, "doc": GRAY}
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _canvas(width, height):
    """A blank sheet. One unit is one inch, and y grows downward."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")
    return ax


def _box(ax, x, y, w, h, color, alpha=0.16, lw=1.3):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, alpha=alpha, lw=0))
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec=color, lw=lw))


def _say(ax, x, y, text, color=INK, size=10, ha="center", **kw):
    ax.text(x, y, text, ha=ha, va="center", color=color, fontsize=size, **kw)


def kinds(tokens):
    """Which color each token of a row gets."""
    out, who = [], "user"
    turns = {"<|user|>": "user", "<|assistant|>": "ans", "<|system|>": "sys"}
    for t in tokens:
        if t in ("<pad>", "·"):
            out.append("pad")
        elif t.startswith("<"):
            out.append("sp"); who = turns.get(t, who)
        else:
            out.append(who)
    return out


def _chip_width(token):
    return 0.0835 * len(token) + 0.2


def draw_rows(rows, title=None, side=1.6, width=9.4):
    """rows: list of (side label, tokens, kinds or None). Long rows wrap."""
    placed, y = [], 0.55 if title else 0.15
    for label, tokens, colors in rows:
        x = side
        placed.append((None, 0.15, y, label))
        for token, kind in zip(tokens, colors or kinds(tokens)):
            w = _chip_width(token)
            if x + w > width - 0.15:
                x, y = side, y + 0.46
            placed.append((kind, x, y, token))
            x += w + 0.07
        y += 0.62
    ax = _canvas(width, y)
    if title:
        _say(ax, width / 2, 0.22, title, size=11.5, fontweight="bold")
    for kind, x, top, text in placed:
        if kind is None:
            _say(ax, x, top + 0.19, text, ha="left", size=9.5)
        else:
            w = _chip_width(text)
            _box(ax, x, top, w, 0.38, COLOR[kind], 0.28 if kind == "sp" else 0.16)
            _say(ax, x + w / 2, top + 0.19, text, family="monospace")
    plt.show()


def draw_cards(cards, title):
    """cards: list of (side label, text, kind)."""
    ax = _canvas(9.4, 0.5 * len(cards) + 0.55)
    _say(ax, 4.7, 0.22, title, size=11.5, fontweight="bold")
    for i, (label, text, kind) in enumerate(cards):
        y = 0.5 + 0.5 * i
        _box(ax, 0.1, y, 9.2, 0.42, COLOR[kind])
        _say(ax, 0.25, y + 0.21, label, ha="left", size=9.5, fontweight="bold")
        _say(ax, 2.0, y + 0.21, text, ha="left", family="monospace")
    plt.show()


def draw_table_growth(words, specials):
    """The embedding table: one row for each word, before and after."""
    old = len(words) - len(specials)
    shown = words[:2] + ["..."] + words[old - 2:old]
    ax = _canvas(7.4, 0.36 * (len(shown) + len(specials)) + 0.75)
    _say(ax, 3.7, 0.22, f"embedding table: {old} rows, then {len(words)}",
         size=11.5, fontweight="bold")
    for i, w in enumerate(shown + specials):
        new = i >= len(shown)
        y = 0.5 + 0.36 * i
        _say(ax, 1.7, y + 0.16, w, ha="right", family="monospace")
        if w != "...":
            _box(ax, 1.85, y, 2.8, 0.31, AMBER if new else GRAY, 0.3 if new else 0.16)
            _say(ax, 3.25, y + 0.16, "new row: average" if new else "copied", size=9)
    plt.show()


def draw_rectangle(talks, title):
    """talks: list of (prompt length, answer length). One row of cells each."""
    widest = max(p + a for p, a in talks)
    ax = _canvas(9.4, 0.34 * len(talks) + 1.3)
    _say(ax, 4.7, 0.22, title, size=11.5, fontweight="bold")
    s = 7.0 / widest
    for i, (p, a) in enumerate(talks):
        y = 0.5 + 0.34 * i
        _say(ax, 0.85, y + 0.14, f"talk {i + 1}", ha="right", size=9.5)
        for j in range(widest):
            kind = "user" if j < p else "ans" if j < p + a else "pad"
            _box(ax, 1.0 + s * j, y, s - 0.04, 0.28, COLOR[kind],
                 0.45 if kind != "pad" else 0.12, 0.9)
        _say(ax, 8.2, y + 0.14, f"{widest - p - a} padding", ha="left", size=9.5)
    y = 0.34 * len(talks) + 0.85
    for x, kind, name in [(1.0, "user", "prompt"), (3.0, "ans", "answer, graded"),
                          (5.6, "pad", "padding")]:
        _box(ax, x, y - 0.12, 0.3, 0.24, COLOR[kind],
             0.45 if kind != "pad" else 0.12)
        _say(ax, x + 0.42, y, name, ha="left")
    plt.show()


def draw_loss(losses, title, color=GREEN):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(losses, color=color, lw=1.8)
    ax.set_xlabel("step"); ax.set_ylabel("loss on graded tokens")
    ax.set_ylim(0); ax.set_title(title); plt.show()


def draw_scores(names, values, title, bad=()):
    """One bar for each score between 0 and 1. Names in `bad` are rose."""
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 0.9))
    y = np.arange(len(names))
    ax.barh(y, values, color=[ROSE if n in bad else GREEN for n in names], height=0.6)
    for i, v in enumerate(values):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", color=INK)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.5, 1]); ax.set_xlabel("share of right answers")
    ax.set_title(title); plt.show()


def draw_pairs(names, first, second, labels, title, colors=(GREEN, ROSE),
               ylabel="share of right answers", fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(8, 3.3))
    x = np.arange(len(names))
    top = max(max(first), max(second))
    for shift, values, color, label in [(-0.2, first, colors[0], labels[0]),
                                        (0.2, second, colors[1], labels[1])]:
        ax.bar(x + shift, values, width=0.38, color=color, label=label)
        for i, v in enumerate(values):
            ax.text(i + shift, v + 0.02 * top, fmt.format(v), ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, names); ax.set_ylim(0, 1.3 * top); ax.set_ylabel(ylabel)
    ax.legend(loc="upper center", ncol=2); ax.set_title(title); plt.show()


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. A base model that has read documents
#
# Our world has eight letters and two numbers. There are four tasks.
# Each task can be asked in five ways, called **wordings**.

# %%
# CORE: the letters, and five wordings for two of the tasks.
letters = list("abcdefgh")
numbers = ["2", "3"]
PHRASINGS = {}                        # {x} is replaced by some letters
PHRASINGS["reverse"] = ["reverse {x}", "write {x} backwards", "please flip {x} around",
                        "can you write {x} in reverse", "spell {x} in reverse order"]
PHRASINGS["last"] = ["what is the last letter of {x}", "which letter ends {x}",
    "please give the final letter of {x}", "can you name the last letter of {x}",
    "tell me the letter at the end of {x}"]

# %% [markdown]
# **Notice:** five ways to ask for one thing. The answer is the same for all five.

# %%
# CORE: the wordings for the other two tasks.
PHRASINGS["repeat"] = ["say {x} twice", "repeat {x} two times",
    "please write {x} two times", "can you repeat {x}", "give me {x} twice"]
PHRASINGS["count"] = ["how many letters are in {x}", "count the letters of {x}",
    "please count {x}", "can you count the letters in {x}",
    "tell me how many letters {x} has"]

# %% [markdown]
# **Notice:** we keep one more wording of each task apart, for testing only.

# %%
# CORE: a sixth wording for each task. Tuning never sees these.
HELD_OUT = {
    "reverse": "can you spell {x} backwards",
    "last": "give me the last letter of {x}",
    "repeat": "please say {x} two times",
    "count": "please count the letters in {x}",
}
print(len(PHRASINGS), "tasks,", len(PHRASINGS["reverse"]),
      "wordings each, plus one kept apart")

# %% [markdown]
# **Notice:** the sixth wording will show what the model does with words it was not tuned on.

# %%
# CORE: the right answer of each task.
ANSWER = {
    "reverse": lambda x: " ".join(reversed(x.split())),
    "last": lambda x: x.split()[-1],
    "repeat": lambda x: x + " " + x,
    "count": lambda x: str(len(x.split())),
}
for task in ANSWER:
    print(f"{task:8s} of 'c a f'  ->  {ANSWER[task]('c a f')}")

# %% [markdown]
# **Notice:** every task has exactly one right answer. So we can score the model by comparing.

# %%
# CORE: two or three random letters, and a sentence of fact for each task.
def random_input(rng):
    return " ".join(rng.choice(letters) for _ in range(rng.choice([2, 3])))

STATEMENT = {"reverse": "{x} backwards is {y} .", "last": "{x} ends with {y} .",
             "repeat": "{x} twice is {y} .", "count": "{x} has {y} letters ."}

# %% [markdown]
# **Notice:** a statement shows the answer. It never asks for it.
#
# The base model reads two kinds of document.

# %%
# CORE: one document for pretraining.
def document(rng):
    if rng.random() < 0.3:                      # a list of questions, with no answers
        tasks = [rng.choice(list(PHRASINGS)) for _ in range(3)]
        return " ".join(
            rng.choice(PHRASINGS[t] + [HELD_OUT[t]]).format(x=random_input(rng)) + " ?"
            for t in tasks)
    parts = []
    for _ in range(2):                          # two statements of fact
        task, x = rng.choice(list(PHRASINGS)), random_input(rng)
        parts.append(STATEMENT[task].format(x=x, y=ANSWER[task](x)))
    return " ".join(parts)

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `rng.random() < 0.3` | About 3 documents in 10 become a list of questions. |
# | `tasks = ...` | Picks three tasks for the list. |
# | `" ".join(...)` | Writes three questions, each ending in `?`. No answers follow. |
# | `for _ in range(2)` | The other documents hold two statements. |
# | `STATEMENT[task].format` | Puts the letters and the right answer into the sentence. |

# %%
# CORE: write 6,000 documents.
rng = random.Random(0)
docs = [document(rng) for _ in range(6000)]
print(len(docs), "documents")

# %% [markdown]
# **Notice:** nothing in these documents shows a question followed by its answer.
# Look at the first six.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
cards = [("questions", d, "user") if "?" in d else ("statements", d, "doc")
         for d in docs[:6]]
draw_cards(cards, "Six documents: statements (gray), question lists (blue)")

# %% [markdown]
# Each word is one token here. A real tokenizer cuts words into pieces.

# %%
# CORE: give every word a number.
words = sorted({w for d in docs for w in d.split()} | set(numbers) | set(letters))
vocab = ["<pad>", "<bos>"] + words
stoi = {w: i for i, w in enumerate(vocab)}
PAD, BOS = 0, 1
encode = lambda text: [stoi[w] for w in text.split()]
decode = lambda ids: " ".join(vocab[int(i)] for i in ids)
print(len(vocab), "tokens.  'reverse c a f' ->", encode("reverse c a f"))

# %% [markdown]
# **Notice:** `<bos>` marks the start of a text, and `<pad>` fills empty places later.
#
# ## 2. The model
#
# This is the tiny GPT of week 21 in short form. It has two blocks.

# %%
# CORE: one block of the tiny GPT.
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
# | Line | What it does |
# |---|---|
# | `self.qkv` | Makes queries, keys and values (week 17). |
# | `is_causal=True` | The causal mask: no word sees later words. |
# | `x + self.proj(...)` | Adds what attention found (week 19). |
# | `x + self.ff(...)` | A small network works on each word alone. |

# %%
# CORE: the whole model.
class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=64, heads=4, layers=2, context=48):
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
# | Line | What it does |
# |---|---|
# | `self.tok` | The embedding table: one row of numbers for each token. |
# | `self.pos` | One row for each position in the text. |
# | `self.blocks` | Two blocks, one after the other. |
# | `self.lm_head` | The output head: one score for each token in the vocabulary. |

# %%
# CORE: make rows of different lengths into one rectangle.
def pad_to_longest(seqs, fill):
    out = torch.full((len(seqs), max(map(len, seqs))), fill)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out

print(pad_to_longest([[5, 6, 7], [8]], PAD))

# %% [markdown]
# **Notice:** the short row got two zeros, the number of `<pad>`.
# `map(len, seqs)` gives the length of every row, and `max` takes the longest.
#
# Now pretrain. The loss is next-token loss: guess each next word of each document.

# %%
# CORE: a fresh model, and its optimizer.
torch.manual_seed(0)
base = TinyGPT(len(vocab))
opt = torch.optim.AdamW(base.parameters(), lr=3e-3)
doc_ids = [[BOS] + encode(d) for d in docs]
print(f"{sum(p.numel() for p in base.parameters()):,} weights")

# %% [markdown]
# **Notice:** a real model has billions of weights. Ours is tiny.

# %%
# CORE: 400 training steps on the documents.
for step in range(400):
    ids = pad_to_longest(random.sample(doc_ids, 48), PAD)
    logits = base(ids[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, len(vocab)), ids[:, 1:].reshape(-1),
                           ignore_index=PAD)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0 or step == 399:
        print(f"step {step:3d}   loss {loss.item():.3f}")

# %% [markdown]
# **Notice:** the loss falls and then stops near 1.1. Much of each document is random letters.
#
# ## 3. Continuing is not answering
#
# Greedy decoding writes one token after another. It stops early only if we name a stop token.

# %%
# CORE: greedy decoding for several prompts at once.
@torch.no_grad()
def generate(model, prompts, stop=None, max_new=10):
    lengths = torch.tensor([len(p) for p in prompts])
    ids = torch.full((len(prompts), int(lengths.max()) + max_new), PAD)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p)
    rows = torch.arange(len(prompts))
    for k in range(max_new):
        logits = model(ids[:, :int(lengths.max()) + k])
        ids[rows, lengths + k] = logits[rows, lengths + k - 1].argmax(-1)
    out = []
    for i, L in enumerate(lengths.tolist()):
        new = ids[i, L:].tolist()
        done = stop is not None and stop in new
        out.append((new[:new.index(stop)] if done else new, done))
    return out

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `ids = torch.full(...)` | A rectangle with room for the prompt and ten new tokens. |
# | `for k in range(max_new)` | One new token for every prompt in each round. |
# | `logits[rows, lengths + k - 1]` | Reads each row at its own last token. |
# | `.argmax(-1)` | Greedy: the token with the highest score. |
# | `new[:new.index(stop)]` | Cuts the text at the stop token, if it came. |
#
# **Guess first:** what will the base model write after `c a f backwards is`?
# And after the request `reverse c a f`?

# %%
# CORE: give the base model a statement, and then requests.
questions = ["reverse c a f", "what is the last letter of d b",
             "how many letters are in b g e", "say b g twice"]
for text in ["c a f backwards is", "d b h has"] + questions:
    new, _ = generate(base, [[BOS] + encode(text)])[0]
    print(f"{text:32s} -> {decode(new)}")

# %% [markdown]
# **Notice:** after `c a f backwards is` it writes `f a c`. So it can reverse.
# After `reverse c a f` it writes a question mark and more questions.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
statement, request = [decode(generate(base, [[BOS] + encode(t)])[0][0]).split()
                      for t in ("c a f backwards is", "reverse c a f")]
draw_rows([("statement", "c a f backwards is".split(), None),
           ("it writes", statement, ["ans"] * 3 + ["doc"] * 7),
           ("request", "reverse c a f".split(), None),
           ("it writes", request, ["bad"] * 10)],
          "It has the skill, but it continues the document")

# %% [markdown]
# Nothing is broken. "Continue this text" and "do what this text says" are different jobs.
# The model learned the first. A request looks to it like the start of a question list.
#
# The cure is **supervised fine-tuning**: train on requests, each followed by a good answer.
# The loss is the same next-token loss as before.
#
# ## 4. Markers, and new rows for them
#
# The model reads one long row of tokens. It has no separate place for the user's words.
# So we need markers that say who speaks and where each turn ends.
# We add three **special tokens**. Ordinary text never turns into them.
#
# **Guess first:** how many rows does the embedding table gain?

# %%
# CORE: add the three markers to the vocabulary.
specials = ["<|user|>", "<|assistant|>", "<|end|>"]
for s in specials:
    if s not in stoi:
        stoi[s] = len(vocab); vocab.append(s)
USER, ASSISTANT, END = [stoi[s] for s in specials]
print("new ids:", USER, ASSISTANT, END, "  vocabulary:", len(vocab))

# %% [markdown]
# **Notice:** the new ids come after all the old words. No old id changes.
#
# The model needs a row for each new token. The old weights are copied.

# %%
# CORE: a bigger model that keeps everything the old one learned.
def with_new_tokens(model, new_size):
    torch.manual_seed(0)
    grown = TinyGPT(new_size)
    fresh = grown.state_dict()
    for name, w in model.state_dict().items():
        if name in ("tok.weight", "lm_head.weight"):
            fresh[name][:w.shape[0]] = w              # keep the old rows
            fresh[name][w.shape[0]:] = w.mean(0)      # new rows start at the average
        else:
            fresh[name] = w.clone()
    grown.load_state_dict(fresh)
    return grown

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `grown = TinyGPT(new_size)` | A new model with the longer vocabulary. |
# | `tok.weight`, `lm_head.weight` | The two tables with one row for each token. |
# | `w.mean(0)` | The average old row: a harmless start. |
# | `fresh[name] = w.clone()` | Every other weight is copied unchanged. |

# %%
# CORE: grow the base model.
chat_base = with_new_tokens(base, len(vocab))
print("embedding table:", tuple(base.tok.weight.shape),
      "->", tuple(chat_base.tok.weight.shape))

# %% [markdown]
# **Notice:** three new rows, each with 64 numbers. Tuning will give them their meaning.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_table_growth(vocab, specials)

# %% [markdown]
# ## 5. The template: one row, with markers
#
# The layout of the row is called the **chat template**.
# Early tuned models used plain words as markers:
#
# ```
# ### Instruction:
# Reverse the letters.
# ### Input:
# c a f
# ### Response:
# f a c
# ```
#
# This has a weakness. A user can type `### Response:` too. A special token cannot be typed.

# %%
# CORE: the prompt, up to the point where the assistant starts to speak.
def render_prompt(question):
    return [BOS, USER] + encode(question) + [END, ASSISTANT]

print(decode(render_prompt("reverse c a f")))

# %% [markdown]
# **Notice:** the row ends with `<|assistant|>`. So the next token is the start of the answer.
# Here is the whole talk, with the answer and its end marker.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
talk = decode(render_prompt("reverse c a f")).split() + ["f", "a", "c", "<|end|>"]
draw_rows([("one talk", talk, None)], "One row: the user (blue), the assistant (green)",
          side=1.1)

# %% [markdown]
# Each turn has a **role**: who is speaking. A third role, **system**, holds standing instructions.
# Our tiny model has no system token. The next cell writes such a row as words only.

# %%
# CORE: a row with a system line, written as words.
def chat_row(user, system=""):
    row = ["<bos>"]
    if system:
        row += ["<|system|>"] + system.split() + ["<|end|>"]
    return row + ["<|user|>"] + user.split() + ["<|end|>", "<|assistant|>"]

lemon = chat_row("What color is a ripe lemon?", "Answer in one word.")
print(len(lemon), "tokens")

# %% [markdown]
# **Notice:** the system line comes first. It is tokens in the same row as everything else.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows([("the row", lemon, None)], "System (violet), then user (blue)", side=1.0)

# %% [markdown]
# **Guess first:** a question of 4 words, with no system line. How many tokens has the row?

# %%
# CORE: your turn. Change the question and count again.
mine = chat_row("why is snow white")
print(len(mine), "tokens:", " ".join(mine))

# %% [markdown]
# **Answer:** 8 tokens. They are `<bos>`, `<|user|>`, four words, `<|end|>` and `<|assistant|>`.
#
# ## 6. Grade only the answer
#
# A training example is the prompt, then the answer, then `<|end|>`.
# The model should learn to write the answer. It need not learn to write the user's words.
#
# So we make a second list, the **labels**: the tokens the model is graded on.
# Each prompt token gets the label `-100`. PyTorch's loss skips that value.
# This is **loss masking**. The causal mask is a different thing.
# The model still reads the whole prompt. It is only not graded on it.

# %%
# CORE: the tokens and the labels of one talk.
IGNORE = -100

def make_example(question, answer, mask_prompt=True, grade_end=True):
    prompt, response = render_prompt(question), encode(answer) + [END]
    labels = ([IGNORE] * len(prompt) if mask_prompt else list(prompt)) + response
    if not grade_end:                        # a mistake we try in section 10
        labels = [IGNORE if t == END else t for t in labels]
    return prompt + response, labels

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `prompt, response = ...` | The part we feed in, and the part the model must write. |
# | `[IGNORE] * len(prompt)` | One `-100` for every prompt token. |
# | `+ response` | The answer and `<|end|>` keep their real labels. |
# | `if not grade_end` | Only for the mistake later. It is off by default. |
#
# **Guess first:** which labels of `reverse c a f` → `f a c` should stay?

# %%
# CORE: the labels of the running example.
ids, labels = make_example("reverse c a f", "f a c")
shown = ["·" if t == IGNORE else vocab[t] for t in labels]
print("tokens:", decode(ids))
print("labels:", " ".join(shown))

# %% [markdown]
# **Notice:** 8 labels became `-100`, shown as dots. The answer and its end marker stay.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows([("tokens", decode(ids).split(), None),
           ("labels", shown, ["pad" if t == "·" else "ans" for t in shown])],
          "What the model reads, and what is graded", side=1.0)

# %% [markdown]
# The model predicts the **next** token. So the labels are read one place to the left.

# %%
# CORE: what must the model predict at each position?
print(f"{'position':>8} {'input token':>15} {'must predict':>15}")
for t in range(len(ids) - 1):
    target = labels[t + 1]
    word = "(ignored)" if target == IGNORE else vocab[target]
    print(f"{t:8d} {vocab[ids[t]]:>15} {word:>15}")

# %% [markdown]
# **Notice:** at `<|assistant|>` the model must predict `f`.
# At the last `c` it must predict `<|end|>`. That is how it learns to stop.
#
# What happens without the mask? Count the graded places.

# %%
# CORE: graded places, with and without the mask.
for mask in (True, False):
    _, lab = make_example("reverse c a f", "f a c", mask_prompt=mask)
    graded = sum(t != IGNORE for t in lab[1:])
    print(f"mask {str(mask):5s}: {graded:2d} graded places, "
          f"{4 / graded:.0%} of them are the answer")

# %% [markdown]
# **Notice:** without the mask, only 4 of the 11 graded places are the answer.
#
# **Your turn:** change the two texts so that exactly 3 places are graded.
# Use the letters `a` to `h`. Guess the count before you run the cell.

# %%
# CORE: your turn. Change the question and the answer.
_, lab = make_example("say b g twice", "b g b g")
print(sum(t != IGNORE for t in lab), "graded places")

# %% [markdown]
# **Hint:** the graded places are the answer words and one `<|end|>`.
# So 3 places need an answer of two words.
#
# ## 7. A batch is a rectangle
#
# Talks have different lengths, and a batch must be a rectangle.
# Filling short rows is called **padding**. Building the batch is called **collating**.
# Tokens are padded with `<pad>`. Labels are padded with `-100`, so padding is never graded.

# %%
# CORE: build one batch, already shifted by one place.
def collate(examples):
    ids = pad_to_longest([e[0] for e in examples], PAD)
    labels = pad_to_longest([e[1] for e in examples], IGNORE)
    return ids[:, :-1], labels[:, 1:]          # position t predicts token t + 1

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `pad_to_longest(..., PAD)` | Fills short rows of tokens with `<pad>`. |
# | `pad_to_longest(..., IGNORE)` | Fills short rows of labels with `-100`. |
# | `ids[:, :-1]`, `labels[:, 1:]` | Each place is graded on the next token. |

# %%
# CORE: two talks of different lengths in one batch.
x, y = collate([make_example("reverse c a f", "f a c"),
                make_example("please count a b", "2")])
for row_x, row_y in zip(x, y):
    print("in :", decode(row_x))
    print("out:", " ".join("·" if t == IGNORE else vocab[t] for t in row_y.tolist()))

# %% [markdown]
# **Notice:** the second talk is shorter. It ends in `<pad>`, and its label there is `·`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
rows = []
for k, (row_x, row_y) in enumerate(zip(x, y)):
    out = ["·" if t == IGNORE else vocab[t] for t in row_y.tolist()]
    rows += [(f"row {k + 1} in", decode(row_x).split(), None),
             (f"row {k + 1} out", out, ["pad" if t == "·" else "ans" for t in out])]
draw_rows(rows, "Two talks in one rectangle", side=1.2)

# %% [markdown]
# We pad on the **right** for training. The causal mask already hides later places.
# For writing answers to a batch, libraries usually pad on the **left**.
# Then every row ends at the same column.
#
# Some tokenizers have no padding token, so people reuse `<|end|>`.
# Then build the label mask from positions, never from the token id.
#
# ### How much of a rectangle is wasted?
#
# The page uses 48 made-up talks. Each is written here as (prompt length, answer length).

# %%
# CORE: the lengths of the 48 talks of the page.
flat = """5 2  9 3  5 6  6 3  9 5  10 7  9 2  5 12  10 4  9 5  16 3  10 5
  9 3  8 5  11 2  4 5  9 6  9 2  9 4  6 12  8 5  20 6  11 2  8 3
  11 2  5 3  6 2  9 4  8 6  6 10  6 4  10 5  19 7  10 6  6 6  7 5
  4 2  7 5  6 3  4 7  5 7  5 3  11 7  8 5  8 5  4 7  6 2  5 3""".split()
talks = [(int(p), int(a)) for p, a in zip(flat[::2], flat[1::2])]
lengths = [p + a for p, a in talks]
print(len(talks), "talks, lengths from", min(lengths), "to", max(lengths))

# %% [markdown]
# **Notice:** the longest talk is far longer than the shortest.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rectangle(talks[:8], "The first batch of 8: the longest talk sets the width")

# %% [markdown]
# **Guess first:** we sort the talks by length before we cut batches. What happens to the padding?

# %%
# CORE: the share of cells that are padding.
def padding_share(talks, batch_size):
    cells = used = 0
    for i in range(0, len(talks), batch_size):
        lengths = [p + a for p, a in talks[i:i + batch_size]]
        cells += max(lengths) * len(lengths)
        used += sum(lengths)
    return 1 - used / cells

print(f"first batch of 8: {padding_share(talks[:8], 8):.0%} padding")

# %% [markdown]
# **Notice:** the first batch has 8 × 17 = 136 cells, and 38 of them are padding.

# %%
# CORE: random order against sorted by length, for several batch sizes.
by_length = sorted(talks, key=sum)
sizes = [1, 2, 4, 8, 16, 24, 48]
random_order = [padding_share(talks, n) for n in sizes]
similar = [padding_share(by_length, n) for n in sizes]
for n, r, s in zip(sizes, random_order, similar):
    print(f"batch of {n:2d}:  random order {r:6.1%}   sorted {s:6.1%}")

# %% [markdown]
# **Notice:** for batches of 8, sorting cuts the padding from about 37% to 12%.
# The price is that batches are less random.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_pairs([str(n) for n in sizes[1:]], random_order[1:], similar[1:],
           ["random order", "sorted by length"], "Share of padding, by talks per batch",
           colors=(GRAY, BLUE), ylabel="share of padding", fmt="{:.0%}")

# %% [markdown]
# ## 8. Tune the model
#
# Now make 800 short talks. A quarter of all inputs is kept apart for testing.

# %%
# CORE: which inputs are for testing?
def is_test_input(x):
    return sum(stoi[w] * 7 ** i for i, w in enumerate(x.split())) % 4 == 0

print("'b f' is a test input:", is_test_input("b f"))

# %% [markdown]
# **Notice:** the rule looks only at the letters. So a test input never appears in tuning.

# %%
# CORE: talks as (task, letters, request, right answer).
def make_dataset(n, seed, phrasings=PHRASINGS, test=False):
    r, out = random.Random(seed), []
    while len(out) < n:
        task = r.choice(list(PHRASINGS))
        x = random_input(r)
        if is_test_input(x) == test:
            request = r.choice(phrasings[task]).format(x=x)
            out.append((task, x, request, ANSWER[task](x)))
    return out

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `random.Random(seed)` | Its own random numbers, so the data come out the same. |
# | `task`, `x` | A task and some letters. |
# | `is_test_input(x) == test` | Keeps tuning inputs and test inputs apart. |
# | `r.choice(phrasings[task])` | One of the wordings for that task. |

# %%
# CORE: the test talks, the tuning talks, and the test in the sixth wording.
test_set = make_dataset(240, seed=1, test=True)
train_set = make_dataset(800, seed=2)
new_wording = [(t, x, HELD_OUT[t].format(x=x), a) for t, x, _, a in test_set]
print(len(train_set), "to tune,", len(test_set), "to test")

# %% [markdown]
# **Notice:** `new_wording` asks the same 240 test inputs in words the tuning never used.
# Here are four tuning talks.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows([(task, q.split() + ["<|assistant|>"] + a.split(), None)
           for task, _, q, a in train_set[:4]],
          "Four tuning talks: request (blue), answer (green)", side=1.0)

# %%
# CORE: tune a copy of the model on a list of talks.
def tune(data, mask_prompt=True, grade_end=True, steps=250, seed=0):
    torch.manual_seed(seed); r = random.Random(seed)
    model = copy.deepcopy(chat_base)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    examples = [make_example(q, a, mask_prompt, grade_end) for _, _, q, a in data]
    losses = []
    for step in range(steps):
        x, y = collate(r.sample(examples, 48))
        loss = F.cross_entropy(model(x).reshape(-1, len(vocab)), y.reshape(-1),
                               ignore_index=IGNORE)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return model, losses

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `copy.deepcopy(chat_base)` | Every run starts from the same base model. |
# | `make_example(...)` | Each talk becomes tokens and labels. |
# | `r.sample(examples, 48)` | A random batch of 48 talks. |
# | `collate` | One rectangle, shifted by one place. |
# | `ignore_index=IGNORE` | The loss skips every `-100`. |

# %%
# CORE: score a model. Right means the exact answer, and then <|end|>.
def evaluate(model, data, render=render_prompt):
    outs = generate(model, [render(q) for _, _, q, _ in data], stop=END)
    right = [decode(new) == a and done for (new, done), (_, _, _, a) in zip(outs, data)]
    return np.mean(right), np.mean([done for _, done in outs])

# %% [markdown]
# **Notice:** `evaluate` gives two shares: right answers, and texts that stopped by themselves.

# %%
# CORE: print the two shares.
def report(name, model, data, **kw):
    right, stopped = evaluate(model, data, **kw)
    print(f"{name:42s} right {right:.2f}   stopped by itself {stopped:.2f}")
    return right

before = report("before tuning", chat_base, test_set)

# %% [markdown]
# **Notice:** 0.00 before tuning. The base model never writes `<|end|>`.
#
# **Guess first:** after 250 steps, how many of the 240 test talks will be right?

# %%
# CORE: tune, then test on the usual wordings and on the sixth one.
assistant, losses = tune(train_set)
familiar = report("after tuning, familiar wording", assistant, test_set)
unseen = report("after tuning, wording never tuned on", assistant, new_wording)

# %% [markdown]
# **Notice:** 0.96 on test inputs it never saw, and 0.53 in a new wording.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_loss(losses, "Instruction tuning: loss on the answers")

# %%
# CORE: the same five requests, before and after.
results = []
for q in questions + ["can you spell d e a backwards"]:
    old = decode(generate(chat_base, [[BOS] + encode(q)])[0][0])
    new, done = generate(assistant, [render_prompt(q)], stop=END)[0]
    results.append((q, old, decode(new), done))
    print(f"{q}\n   base      : {old}\n   assistant : {decode(new)}"
          f"{'  <|end|>' if done else '  (did not stop)'}")

# %% [markdown]
# **Notice:** the first four answers are right.
# The fifth has the right form but wrong content: `e a`, and the right answer is `a e d`.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
for q, old, new, done in results[::4]:
    right = q == "reverse c a f"
    draw_rows([("request", q.split(), None),
               ("base", old.split(), ["bad"] * len(old.split())),
               ("assistant", new.split() + ["<|end|>"],
                ["ans" if right else "bad"] * len(new.split()) + ["sp"])],
              "A familiar wording" if right else "A new wording", side=1.2)

# %% [markdown]
# **Guess first:** there are four tasks. Which one does not suffer from the new wording?

# %%
# CORE: the two scores for each task.
usual, sixth = [], []
for task in PHRASINGS:
    usual.append(evaluate(assistant, [r for r in test_set if r[0] == task])[0])
    sixth.append(evaluate(assistant, [r for r in new_wording if r[0] == task])[0])
    print(f"{task:8s} familiar wording {usual[-1]:.2f}   new wording {sixth[-1]:.2f}")

# %% [markdown]
# **Answer:** `last` stays at 1.00. The other three drop to 0.50 or less.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_pairs(list(PHRASINGS), usual, sixth, ["familiar wording", "new wording"],
           "Right answers for each task", colors=(GREEN, "#8DB8A7"))

# %% [markdown]
# ## 9. Knowing when to stop
#
# A model never stops by itself. Each step gives one more token.
# What stops the text is **your loop**, when it sees the end token.
#
# **Guess first:** the same tuned model, and a loop that does not watch for `<|end|>`.
# What happens after `f a c`?

# %%
# CORE: the loop watches for <|end|>, or it does not.
for watch in (END, None):
    new, done = generate(assistant, [render_prompt("reverse c a f")], stop=watch)[0]
    name = str(watch is not None)
    print(f"watches {name:5s} stopped {str(done):5s} -> {decode(new)}")

# %% [markdown]
# **Notice:** the second loop keeps going until its limit of 10 tokens.
# A loop that waits for the wrong token id does the same.
#
# ## 10. A mistake: the end token was not graded
#
# Now the loop is right, and the labels are wrong. Every `<|end|>` label is `-100`.
#
# **Guess first:** what does this model write after `f a c`?

# %%
# CORE: tune without grading the end token.
no_end, _ = tune(train_set, grade_end=False)
new, done = generate(no_end, [render_prompt("reverse c a f")], stop=END)[0]
print("stopped:", done, "  wrote:", decode(new))
missing = report("end token not graded", no_end, test_set)

# %% [markdown]
# **Notice:** the text starts with `f a c` and does not stop. It repeats letters.
# So no answer counts as right.
# This model was never graded on ending a turn.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_rows([("request", "reverse c a f".split(), None),
           ("it writes", decode(new).split(), ["ans"] * 3 + ["bad"] * 7)],
          "The answer is there, but the text goes on", side=1.2)

# %% [markdown]
# So two things must hold. The model has learned the end token. The loop watches for it.
# To find the fault, print the raw token ids with the markers included.
#
# ## 11. A mistake: a different template at test time
#
# The weights stay the same. Only the way we wrap the request changes.

# %%
# CORE: four ways to wrap one request. Print the exact row.
wrappers = {
    "the training template": render_prompt,
    "no <|assistant|> marker": lambda q: [BOS, USER] + encode(q) + [END],
    "no <|end|> after the user": lambda q: [BOS, USER] + encode(q) + [ASSISTANT],
    "no template, raw question": lambda q: [BOS] + encode(q),
}
for name, wrap in wrappers.items():
    print(f"{name:27s} {decode(wrap('reverse c a f'))}")

# %% [markdown]
# **Notice:** a person can read all four rows. The model was tuned on only the first.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
rows = [(n.replace(", raw question", ""), decode(w("reverse c a f")).split(), None)
        for n, w in wrappers.items()]
draw_rows(rows, "The exact rows", side=2.5)

# %% [markdown]
# **Guess first:** one marker is missing. How many test answers are still right?

# %%
# CORE: the same weights and the same 240 requests, wrapped four ways.
template_results = {name: report(name, assistant, test_set, render=wrap)
                    for name, wrap in wrappers.items()}

# %% [markdown]
# **Notice:** one missing marker takes the score from 0.96 to 0.11.
# The model still replies and still stops. So nothing looks broken from outside.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_scores(list(template_results), list(template_results.values()),
            "Same weights, different wrapping", bad=list(wrappers)[1:])

# %% [markdown]
# In a large model the drop is usually smaller. That makes this fault harder to notice.
# Always print the exact row and compare it with the template.
#
# ## 12. A mistake: no mask
#
# Now grade every token, prompts included.

# %%
# CORE: tune without the loss mask.
unmasked, _ = tune(train_set, mask_prompt=False)
x, y_all = collate([make_example(q, a, mask_prompt=False) for _, _, q, a in test_set])
_, y_resp = collate([make_example(q, a) for _, _, q, a in test_set])
prompt_count = int(((y_all != IGNORE) & (y_resp == IGNORE)).sum())
answer_count = int((y_resp != IGNORE).sum())
print(f"test talks: {prompt_count} prompt tokens, {answer_count} answer tokens")

# %% [markdown]
# **Notice:** 2292 of the 3125 graded tokens would belong to prompts.
#
# **Guess first:** which model has the lower loss on the answer tokens?

# %%
# CORE: the loss on prompt tokens and on answer tokens, for one model.
@torch.no_grad()
def loss_split(model):
    nll = F.cross_entropy(model(x).transpose(1, 2), y_all,
                          ignore_index=IGNORE, reduction="none")
    resp = y_resp != IGNORE
    prompt = (y_all != IGNORE) & ~resp
    return nll[prompt].mean().item(), nll[resp].mean().item()

# %% [markdown]
# | Line | What it does |
# |---|---|
# | `reduction="none"` | One loss for each place, not an average. |
# | `resp` | The places that hold the answer. |
# | `prompt` | The other graded places. |
# | `nll[...].mean()` | The average loss of each group. |

# %%
# CORE: compare the two models.
split = {"masked": loss_split(assistant), "no mask": loss_split(unmasked)}
for name, (p, r) in split.items():
    print(f"{name:8s} loss per prompt token {p:.2f}   per answer token {r:.3f}")
no_mask = report("tuned without a mask", unmasked, test_set)
no_mask_new = report("tuned without a mask, new wording", unmasked, new_wording)

# %% [markdown]
# **Notice:** without the mask the answer loss is 0.088, against 0.037 with it.
# Right answers are 0.93 against 0.96, and 0.45 against 0.53 in the new wording.
#
# Many prompt tokens cannot be predicted: who knows which letters come next?
# So training spends effort on guessing the user. The harm grows with long prompts.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
draw_pairs(["prompt tokens", "answer tokens"], split["masked"], split["no mask"],
           ["masked", "no mask"], "Loss after the same number of steps",
           colors=(GREEN, ROSE), ylabel="loss", fmt="{:.3f}")

# %% [markdown]
# ## 13. A mistake: one wording only
#
# Good tuning data is correct, varied, clean, and separate from the test.
# Here we break **varied**: 800 talks again, but one wording for each task.

# %%
# CORE: keep only the first wording of each task.
narrow = {t: ps[:1] for t, ps in PHRASINGS.items()}
one_note, _ = tune(make_dataset(800, seed=2, phrasings=narrow))
same_words = [(t, x, narrow[t][0].format(x=x), a) for t, x, _, a in test_set]
for t in narrow:
    print(f"{t:8s} {narrow[t][0]}")

# %% [markdown]
# **Notice:** `narrow` has the same four tasks and the same number of talks. It has less variety.
#
# **Guess first:** tested on its own wording it scores high. What does it score on all five?

# %%
# CORE: three tests for the narrow model, and one for the wide one.
own = report("one wording: tested on that wording", one_note, same_words)
five = report("one wording: tested on all five", one_note, test_set)
other = report("one wording: tested on a new wording", one_note, new_wording)
wide = report("five wordings: tested on a new wording", assistant, new_wording)

# %% [markdown]
# **Notice:** 1.00 on its own wording and 0.33 on all five.
# A test that looks like the tuning data would hide the problem.

# %%
# PICTURE: this cell only draws. Look at the figure, not the code.
names = ["one: its own wording", "one: all five", "five: all five",
         "one: a new wording", "five: a new wording"]
draw_scores(names, [own, five, familiar, other, wide],
            "Tuned on one wording (rose) or five (green)",
            bad=[n for n in names if n.startswith("one")])

# %% [markdown]
# Five wordings are not many, and our base model has read very little.
# So even the wide model does worse on a new wording.
# Only a test with new wording shows how much that matters.
#
# ## On your own machine
#
# Libraries store the template with the tokenizer. **Always use that stored template.**
# Then training and later use cannot drift apart. This code is not run here.
#
# ```python
# from transformers import AutoTokenizer, AutoModelForCausalLM
#
# name = "path-or-name-of-a-chat-model"
# tok = AutoTokenizer.from_pretrained(name)
# model = AutoModelForCausalLM.from_pretrained(name)
#
# messages = [
#     {"role": "system", "content": "You answer in one sentence."},
#     {"role": "user", "content": "Why is the sky blue?"},
# ]
# # look at the exact text
# print(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
#
# enc = tok.apply_chat_template(messages, add_generation_prompt=True,
#                               return_tensors="pt", return_dict=True)
# out = model.generate(**enc, max_new_tokens=60)
# print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
# ```
#
# `add_generation_prompt=True` adds the marker that hands the turn to the assistant.
# Section 11 showed what happens without it.
# For training, give `-100` to every token the assistant did not write.
#
# ## Recap
#
# | Idea | In one line |
# |---|---|
# | Base model | It continues documents. Tuning on talks changes what it continues. |
# | Chat template | One row with markers. Use the same one in training and later. |
# | Labels of `-100` | Prompts and padding are read but not graded. |
# | End token | The model must learn it, and your loop must watch for it. |
# | Data | Vary the wording, and test on wording and inputs you did not tune on. |
#
# Next: the practice notebook.
