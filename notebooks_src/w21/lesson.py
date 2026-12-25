# %% [markdown]
# # Week 21 · Build a GPT from scratch
#
# Everything you need is on the table. In this notebook you write a complete decoder-only transformer, train it on a small text on your own machine, and watch it go from noise to readable sentences.
#
# **How to use it.** Type the model out yourself in an empty notebook, with this one open beside it. It is about 60 lines. Copying by hand is slow, and that is the point: every line will ask you whether you know why it is there.
#
# **What we build**
#
# 1. A corpus, a character tokenizer and a train/validation split
# 2. Batches for next-token training
# 3. The model: attention, block, GPT
# 4. The loss before training, and what it should be
# 5. The training loop, with samples at checkpoints
# 6. Loss curves and overfitting
# 7. The generation loop
#
# The model has about 0.2 million parameters and trains in well under a minute. Real models use the same code shape with thousands of times more of everything.

# %%
import math, random, time
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## 1. The corpus
#
# The text has two parts, both made for this course: a few written paragraphs about a small harbor town, and a longer stretch of simple sentences produced by a template. The template part is regular, so a small model can learn it quickly. The paragraphs are not, and we will see the difference.

# %%
story = """
the harbor town of marrow bay wakes before the sun. the first boat leaves while the lamps are still lit, and the gulls follow it out past the stone wall. on the pier an old man counts the ropes, because his father counted them, and because a missing rope is a small thing that becomes a large thing in a storm.
in the winter the water is gray and the nets come up heavy. the baker opens early for the crews. she keeps a tin of coins by the door, and nobody has ever been seen to take one, though the tin is never quite as full as it was the night before.
there is a lighthouse at the end of the point. its keeper is a young woman who writes down the weather four times a day. she has written it down for nine years. when people ask her what the weather will be, she opens the book, looks at the page for a while, and says that it will change.
the school has one room and two teachers. in the morning they teach numbers, and in the afternoon they teach the names of the birds. the children know the numbers well enough, but they know the birds better, since the birds are outside the window and the numbers are not.
one spring a whale came into the bay and stayed for a week. nobody worked much that week. the crews sat on the wall and talked about it in low voices, as if it could hear them. on the last day it went under near the point and came up far out, and the keeper wrote it down in her book beside the wind and the rain.
the ferry comes on mondays with letters, flour and lamp oil. the captain is fond of saying that the sea is a road that forgets who used it. nobody knows what he means, but they agree with him, because he brings the flour.
after a storm the whole town walks the beach. they find planks, glass floats, and once a piano with sand in it. it stands in the hall now. three of its keys still work, and there is a song in marrow bay that uses only those three.
""".strip()

people = ["the baker", "the keeper", "the captain", "the old man", "the teacher", "a young girl", "the gull", "the gray cat"]
morning = ["walks to the pier", "opens the door", "looks at the sea", "counts the boats", "lights the lamp", "sits on the wall"]
objects = ["a rope", "a letter", "a glass float", "the book", "a tin of coins", "the long net"]
places = ["near the lighthouse", "on the beach", "by the school", "under the bridge", "at the end of the pier"]
weather = ["the wind", "the rain", "the fog", "the storm"]

def sentence():
    p, q = random.sample(people, 2)
    kind = random.randrange(5)
    if kind == 0:
        return f"in the morning {p} {random.choice(morning)}."
    if kind == 1:
        return f"{p} finds {random.choice(objects)} {random.choice(places)}."
    if kind == 2:
        return f"{p} gives {random.choice(objects)} to {q}."
    if kind == 3:
        return f"when {random.choice(weather)} comes, {p} waits {random.choice(places)}."
    return f"{p} asks {q} about {random.choice(weather)}."

parts = [" ".join(sentence() for _ in range(5)) for _ in range(75)] + story.split("\n")
random.shuffle(parts)
text = "\n".join(parts)
print(f"{len(text):,} characters")
print(text[:400])

# %% [markdown]
# ### Tokenizer
#
# One token per character, as in week 13's first tokenizer. The vocabulary is every distinct character in the text.

# %%
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)
print("vocabulary size:", vocab_size)
print(repr("".join(chars)))
print(encode("the sea"), "->", decode(encode("the sea")))

data = torch.tensor(encode(text))
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]            # the last 10% is held out
print("train:", len(train_data), " validation:", len(val_data))

# %% [markdown]
# ## 2. Batches for next-token training
#
# A training example is a window of `block_size` characters. The target is the same window moved one step to the right. Look at what that means for one short window.

# %%
block_size, batch_size = 48, 24

window = train_data[:9]
x, y = window[:-1], window[1:]
for t in range(8):
    print(f"given {decode(x[:t + 1].tolist())!r:12s} predict {decode([y[t].item()])!r}")

# %% [markdown]
# Eight characters of input give eight predictions, one per position, and the causal mask makes each of them honest (week 18). A batch stacks windows that start at random places.

# %%
def get_batch(source):
    starts = torch.randint(0, len(source) - block_size, (batch_size,))        # a random place for every row
    x = torch.stack([source[s:s + block_size] for s in starts])
    y = torch.stack([source[s + 1:s + block_size + 1] for s in starts])
    return x, y

x, y = get_batch(train_data)
print("x:", tuple(x.shape), " y:", tuple(y.shape), "->", x.numel(), "predictions per batch")
print("y is x moved by one:", torch.equal(x[:, 1:], y[:, :-1]))

# %% [markdown]
# ## 3. The model
#
# Attention from week 18, the block from week 20, learned positions from week 19. The comments give the shapes: `B` sequences, `T` tokens each, width `d`.

# %%
class CausalSelfAttention(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h, self.dropout = h, dropout
        self.qkv = nn.Linear(d, 3 * d, bias=False)                # queries, keys and values in one matrix
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)                    # three times (B, T, d)
        q, k, v = (t.view(B, T, self.h, d // self.h).transpose(1, 2) for t in (q, k, v))    # (B, h, T, d/h)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.out(z.transpose(1, 2).reshape(B, T, d))       # (B, T, d)

class Block(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, h, dropout)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, d=64, layers=3, h=4, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(block_size, d)
        self.blocks = nn.Sequential(*[Block(d, h, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)                   # small weights: start with near-uniform predictions
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, ids, targets=None):
        B, T = ids.shape
        x = self.tok(ids) + self.pos(torch.arange(T))             # (B, T, d)
        x = self.norm(self.blocks(x))                             # (B, T, d)
        logits = self.head(x)                                     # (B, T, vocab)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, length, temperature=1.0):
        for _ in range(length):
            context = ids[:, -self.block_size:]                   # crop: there are only block_size position vectors
            logits, _ = self(context)
            probs = F.softmax(logits[:, -1] / temperature, dim=-1)       # the last position predicts the next token
            ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
        return ids

model = GPT(vocab_size, block_size)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

# %% [markdown]
# ## 4. The loss before training
#
# Always check this number. An untrained model should have no opinion, that is, give every character about the same probability. Then the loss is $-\ln(1/V) = \ln V$. A much larger value means the initialization is confident and wrong. A smaller value means something leaks.

# %%
logits, loss = model(x, y)
print("logits:", tuple(logits.shape))
print(f"loss at start: {loss.item():.3f}    ln(vocabulary) = {math.log(vocab_size):.3f}")

def sample(prompt="the ", length=150, seed=1, temperature=0.8):
    torch.manual_seed(seed)
    model.eval()
    out = decode(model.generate(torch.tensor([encode(prompt)]), length, temperature)[0].tolist())
    model.train()
    return out

print("\nuntrained sample:", repr(sample()))

# %% [markdown]
# ### Can it memorize one batch?
#
# A cheap test before any long run: train on a single small batch over and over. A correct model drives this loss close to zero. If it cannot, there is a bug, and you found it in seconds and not hours. We use a throwaway copy.

# %%
torch.manual_seed(0)
probe = GPT(vocab_size, block_size)
opt = torch.optim.AdamW(probe.parameters(), lr=3e-3)
xs, ys = x[:4], y[:4]
for step in range(81):
    _, loss = probe(xs, ys)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 40 == 0:
        print(f"step {step:3d}   loss on the one batch {loss.item():.3f}")

# %% [markdown]
# ## 5. Train
#
# The loop from week 10, plus one addition. The loss of a single batch is noisy, so every 50 steps we measure the loss on a **fixed** set of windows, once from the training text and once from the held-out text, with gradients switched off. We also print a sample at each checkpoint, always from the same prompt and the same random seed.

# %%
def fixed_windows(source, count=40):
    starts = torch.linspace(0, len(source) - block_size - 1, count).long()
    return torch.stack([source[s:s + block_size] for s in starts]), torch.stack([source[s + 1:s + block_size + 1] for s in starts])

eval_sets = [fixed_windows(train_data), fixed_windows(val_data)]

@torch.no_grad()
def estimate_loss():
    model.eval()
    result = [model(ex, ey)[1].item() for ex, ey in eval_sets]
    model.train()
    return result

steps, checkpoints = 700, [0, 50, 100, 200, 400, 700]
torch.manual_seed(1337)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
history, samples = [], {}
start = time.time()
for step in range(steps + 1):
    if step % 50 == 0:
        tr, va = estimate_loss()
        history.append((step, tr, va))
    if step in checkpoints:
        samples[step] = sample()
        torch.manual_seed(1337 + step)                            # sampling must not change the training batches
        print(f"step {step:4d}   train {tr:.3f}   validation {va:.3f}\n    {samples[step]!r}\n")
    if step == steps:
        break
    for group in optimizer.param_groups:                          # full speed for 60% of the run, then slow down (week 11)
        group["lr"] = 3e-3 * min(1.0, (steps - step) / (0.4 * steps))
    _, loss = model(*get_batch(train_data))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
seconds = time.time() - start

# %% [markdown]
# Read the samples from top to bottom. At step 0 every character is equally likely. By step 50 the model has spaces, common letters and "the", which is what a bigram table could do. By step 200 it is guessing at word shapes. By step 400 most words are real and sentences start to follow the patterns of the corpus. At the end whole sentences hold together, with slips. Nobody gave it a dictionary or a grammar: all of it came from predicting the next character.
#
# ## 6. Loss curves and overfitting

# %%
s_, tr_, va_ = zip(*history)
plt.figure(figsize=(6.5, 3.6))
plt.plot(s_, tr_, "o-", ms=4, color="#2747D4", label="training text")
plt.plot(s_, va_, "o-", ms=4, color="#B3261E", label="validation text")
plt.axhline(math.log(vocab_size), color="#999999", ls=":", label="uniform guessing")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.title("The gap between the curves is what the model has memorized")
plt.show()
best = min(history, key=lambda h: h[2])
for h in history:
    print(f"step {h[0]:3d}   train {h[1]:.3f}   validation {h[2]:.3f}")
print(f"best validation loss {best[2]:.3f} at step {best[0]};  at the end: train {tr_[-1]:.3f}, validation {va_[-1]:.3f}")

# %% [markdown]
# Early on the two curves fall together: what the model learns holds for text it has not seen. Later the training loss keeps falling and the validation loss levels off. From there on, the model is mostly learning the training text by heart.
#
# To see overfitting without any doubt, take the same model and give it only 600 characters to learn from, about seven lines of text.

# %%
torch.manual_seed(0)
small_data = train_data[:600]
overfit = GPT(vocab_size, block_size)
opt = torch.optim.AdamW(overfit.parameters(), lr=3e-3)
curve = []
for step in range(251):
    if step % 25 == 0:
        overfit.eval()
        with torch.no_grad():
            curve.append((step, overfit(*fixed_windows(small_data))[1].item(), overfit(*eval_sets[1])[1].item()))
        overfit.train()
    _, loss = overfit(*get_batch(small_data))
    opt.zero_grad(); loss.backward(); opt.step()

for step, tr, va in curve[::2]:
    print(f"step {step:3d}   train {tr:.3f}   validation {va:.3f}")
low = min(curve, key=lambda c: c[2])
print(f"validation was best at step {low[0]} ({low[2]:.3f}) and has been getting worse since")

plt.figure(figsize=(6.5, 3.2))
plt.plot([c[0] for c in curve], [c[1] for c in curve], "o-", ms=4, color="#2747D4", label="training text (600 characters)")
plt.plot([c[0] for c in curve], [c[2] for c in curve], "o-", ms=4, color="#B3261E", label="validation text")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.title("Overfitting: the validation loss turns around"); plt.show()

# %% [markdown]
# This is the signature of overfitting: the validation loss falls, turns, and climbs while the training loss heads for zero. The remedies, in the order you should try them: more data, stopping at the lowest validation loss, dropout and weight decay, a smaller model. For large language models the first remedy is the one that counts, and it is the subject of week 23.
#
# ### Does it write or does it copy?
#
# A direct test: take generated text and find the longest stretch that also appears, character for character, in the training text.

# %%
train_text = text[:split]

def longest_copy(generated):
    best = ""
    for i in range(len(generated)):
        while i + len(best) < len(generated) and generated[i:i + len(best) + 1] in train_text:
            best = generated[i:i + len(best) + 1]
    return best

out = sample(prompt="when the ", length=400, seed=7)
print(out)
copied = longest_copy(out)
print(f"\nlongest stretch found in the training text: {len(copied)} characters: {copied!r}")

# %% [markdown]
# ### Context helps
#
# The loss is an average over all positions of the window. Position 0 has one character to go on, position 47 has 48. Look at them separately, on held-out text.

# %%
model.eval()
with torch.no_grad():
    starts = torch.randint(0, len(val_data) - block_size - 1, (400,))
    xv = torch.stack([val_data[s:s + block_size] for s in starts])
    yv = torch.stack([val_data[s + 1:s + block_size + 1] for s in starts])
    per_position = F.cross_entropy(model(xv)[0].transpose(1, 2), yv, reduction="none").mean(0)
plt.figure(figsize=(6.5, 3))
plt.plot(range(1, block_size + 1), per_position, color="#17694A")
plt.xlabel("characters of context"); plt.ylabel("loss"); plt.title("Predictions get better with more context"); plt.show()
print(f"1 character of context: {per_position[0]:.2f}    8 characters: {per_position[7]:.2f}    last 10 positions: {per_position[-10:].mean():.2f}")

# %% [markdown]
# Most of the gain comes in the first ten characters or so, enough to know which word you are in. After that this small corpus offers little more to learn from. On real text the curve keeps falling for thousands of tokens, which is one reason context windows have grown.
#
# ## 7. The generation loop, step by step
#
# `generate` repeats four moves: predict, sample, append, crop. Here they are one at a time.

# %%
torch.manual_seed(4)
ids = torch.tensor([encode("the b")])
with torch.no_grad():
    for _ in range(6):
        logits, _ = model(ids[:, -block_size:])
        probs = F.softmax(logits[0, -1], dim=-1)
        top = probs.topk(3)
        choice = torch.multinomial(probs, 1)
        ids = torch.cat([ids, choice[None]], dim=1)
        options = "  ".join(f"{chars[i]!r} {p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"top three: {options:34s} drew {chars[choice.item()]!r}   text so far {decode(ids[0].tolist())!r}")

# %% [markdown]
# Why crop? The position table has `block_size` rows. Give the model one token more and there is no vector for it:

# %%
try:
    model(torch.zeros(1, block_size + 1, dtype=torch.long))
except IndexError as e:
    print("IndexError:", e)

# %% [markdown]
# Cropping also means that the model forgets everything older than `block_size` characters. That is its context window.
#
# ## On your own machine
#
# With more time, try a larger setting on a text of your own. The changes are only numbers. This cell is for reading, and is not run here:
#
# ```python
# text = open("my_text.txt", encoding="utf-8").read()       # a few hundred thousand characters or more
# device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
#
# block_size, batch_size = 256, 64
# model = GPT(vocab_size, block_size, d=384, layers=6, h=6, dropout=0.2).to(device)
# # move every batch to the same device: x, y = x.to(device), y.to(device)
# # and create positions on it: torch.arange(T, device=ids.device)
# # then train for several thousand steps, and save the weights with the lowest validation loss:
# torch.save(model.state_dict(), "gpt.pt")
# ```
#
# ## Recap
#
# - The training data is the text itself; the targets are the inputs moved by one.
# - The model is embeddings, blocks, a final norm and a linear layer to vocabulary scores.
# - Check the loss at the start ($\ln V$) and check that the model can memorize one batch, before any long run.
# - Track training and validation loss. When they part, the model is memorizing.
# - Generation is a loop: predict, sample, append, crop.
#
# Next: the practice notebook, where you write the main pieces again from memory.
