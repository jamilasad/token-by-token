# %% [markdown]
# # Week 14 · Embeddings
#
# This notebook rebuilds the lesson in code. You will train word vectors from nothing and look at what they learned.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. The embedding table, as a lookup and as a matrix product
# 2. A small corpus with a hidden structure
# 3. Skip-gram with negative sampling in PyTorch
# 4. Nearest neighbors, and what happens without negatives
# 5. Analogies, tested honestly
# 6. A picture of the space with PCA, written with NumPy's SVD

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# ## 1. The embedding table
#
# Six tokens, four numbers each, as in the first figure on the lesson page. `nn.Embedding` holds the table in `.weight`.

# %%
words6 = ["cat", "dog", "bread", "rice", "car", "bus"]
emb = nn.Embedding(num_embeddings=6, embedding_dim=4)
ids = torch.tensor([2, 0, 2])                  # bread, cat, bread
print("table:", tuple(emb.weight.shape), "  ids:", tuple(ids.shape), "  result:", tuple(emb(ids).shape))
print(emb(ids).detach())

# %% [markdown]
# Rows 1 and 3 of the result are identical: the same token always gets the same vector. Now the long way, through one-hot vectors.

# %%
one_hot = F.one_hot(ids, num_classes=6).float()
print(one_hot)
print("one-hot product equals lookup:", torch.allclose(one_hot @ emb.weight, emb(ids)))

# %% [markdown]
# One-hot vectors also show why we need something better. Their dot products say that every word is equally unlike every other.

# %%
I = torch.eye(6)
print("one-hot dot products:\n", I @ I.T)

# %% [markdown]
# ### Which rows learn?
#
# Predict which rows of the table get a gradient when the batch contains only "bread" and "cat".

# %%
loss = emb(ids).pow(2).sum()
loss.backward()
for w, g in zip(words6, emb.weight.grad.abs().sum(dim=1)):
    print(f"{w:>6}  size of gradient {g.item():.2f}")

# %% [markdown]
# Only rows that were looked up. A token that never appears in training keeps its random vector for ever.
#
# ## 2. A corpus with a hidden structure
#
# Real word vectors need millions of sentences. We want to see the effect in seconds, so we generate sentences from templates. Each template belongs to a topic, and that topic is the structure we hope training will discover. The model sees only the sentences.

# %%
topics = {
    "animals": {"nouns": ["cat", "dog", "horse", "cow", "sheep"],
                "lines": ["the {n} sleeps in the barn", "a {n} eats fresh grass", "the hungry {n} runs to the farmer"]},
    "food": {"nouns": ["bread", "rice", "soup", "apple", "cheese"],
             "lines": ["we cook the {n} for dinner", "a fresh {n} tastes sweet", "the {n} smells good in the kitchen"]},
    "vehicles": {"nouns": ["car", "bus", "train", "truck", "tram"],
                 "lines": ["the {n} stops at the station", "a fast {n} drives down the road", "the driver parks the {n} at night"]},
    "weather": {"nouns": ["rain", "snow", "wind", "storm", "fog"],
                "lines": ["the {n} covers the hills at night", "a cold {n} came from the north", "the {n} falls on the roof"]},
}
royal = {"king": ("he", "his"), "queen": ("she", "her"), "prince": ("he", "his"), "princess": ("she", "her")}
common = {"man": ("he", "his"), "woman": ("she", "her"), "boy": ("he", "his"), "girl": ("she", "her")}

rng = np.random.default_rng(0)

def make_corpus(n):
    out = []
    names = list(topics)
    for _ in range(n):
        if rng.random() < 0.6:
            t = topics[names[rng.integers(4)]]
            out.append(str(rng.choice(t["lines"])).format(n=rng.choice(t["nouns"])))
        else:
            group, place, thing = (royal, "palace", "crown") if rng.random() < 0.5 else (common, "market", "basket")
            who = str(rng.choice(list(group)))
            sub, pos = group[who]
            young = "young" if who in ("prince", "princess", "boy", "girl") else "old"
            line = [f"{young} {who} said {sub} left {place}", f"{sub} is {who} of {place}", f"{who} lost {pos} {thing}"][rng.integers(3)]
            out.append(line)
    return out

corpus = make_corpus(6000)
print(*corpus[:6], sep="\n")

# %% [markdown]
# Look for the second structure hidden here. "king", "queen", "man" and "woman" differ in two independent ways: he or she, and palace or market. We come back to that for the analogy test.
#
# ### From text to numbers
#
# We drop the most common function words. They occur next to everything, so they say little about any word. The original word2vec did something similar by skipping frequent words at random.

# %%
stop = {"the", "a", "of", "in", "to", "at", "is", "on", "we", "for", "from", "down"}
sents = [[w for w in line.split() if w not in stop] for line in corpus]
counts = Counter(w for s in sents for w in s)
vocab = [w for w, _ in counts.most_common()]
stoi = {w: i for i, w in enumerate(vocab)}
print(len(vocab), "words in the vocabulary;", "most common:", counts.most_common(5))

# %% [markdown]
# Training pairs: every word with each neighbor at most 2 positions away.

# %%
def make_pairs(sentences, window=2):
    pairs = []
    for s in sentences:
        for i, c in enumerate(s):
            for j in range(max(0, i - window), min(len(s), i + window + 1)):
                if j != i:
                    pairs.append((stoi[c], stoi[s[j]]))
    return torch.tensor(pairs)

example = ["hungry", "cat", "runs", "farmer"]
print([(vocab[a], vocab[b]) for a, b in make_pairs([example], window=1).tolist()])
pairs = make_pairs(sents)
print("training pairs:", tuple(pairs.shape))

# %% [markdown]
# ## 3. Skip-gram with negative sampling
#
# For each real pair $(c, o)$ and $k$ random words $n_i$, the loss is
#
# $$L = -\log \sigma(v_c \cdot u_o) - \sum_{i=1}^{k} \log \sigma(-v_c \cdot u_{n_i})$$
#
# Check the worked example from the page first: a real pair with score 2 and one negative with score −1.

# %%
example_loss = -F.logsigmoid(torch.tensor(2.0)) - F.logsigmoid(-torch.tensor(-1.0))
print(f"{example_loss.item():.3f}")

# %% [markdown]
# Negatives are drawn in proportion to count to the power 0.75. That makes frequent words a little less dominant than they would be otherwise.

# %%
freq = torch.tensor([counts[w] for w in vocab], dtype=torch.float)
p_raw = freq / freq.sum()
p_neg = freq.pow(0.75) / freq.pow(0.75).sum()
for w in [vocab[0], vocab[-1]]:
    print(f"{w:>8}: share of text {p_raw[stoi[w]]:.4f}   chance as a negative {p_neg[stoi[w]]:.4f}")

# %%
class SkipGram(nn.Module):
    def __init__(self, vocab_size, d):
        super().__init__()
        self.V = nn.Embedding(vocab_size, d)          # vectors for words as centers
        self.U = nn.Embedding(vocab_size, d)          # vectors for words as contexts
        nn.init.normal_(self.V.weight, std=0.1)
        nn.init.normal_(self.U.weight, std=0.1)

    def forward(self, center, context, negatives):
        v = self.V(center)                            # (batch, d)
        pos = (v * self.U(context)).sum(-1)           # (batch,)
        loss = -F.logsigmoid(pos)
        if negatives.shape[1] > 0:
            neg = (self.U(negatives) @ v.unsqueeze(-1)).squeeze(-1)    # (batch, k)
            loss = loss - F.logsigmoid(-neg).sum(-1)
        return loss.mean()

def train(k, d=16, steps=1500, batch=512, seed=0):
    torch.manual_seed(seed)
    model = SkipGram(len(vocab), d)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(steps):
        b = pairs[torch.randint(len(pairs), (batch,))]
        negs = torch.multinomial(p_neg, batch * k, replacement=True).view(batch, k) if k else torch.empty(batch, 0, dtype=torch.long)
        loss = model(b[:, 0], b[:, 1], negs)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses

model, losses = train(k=5)
print(f"loss: {losses[0]:.2f} at the start, {np.mean(losses[-50:]):.2f} at the end")

# %% [markdown]
# The start value is no accident. With tiny random vectors all scores are near 0, each of the 6 terms is $-\log 0.5 \approx 0.69$, and $6 \times 0.69 = 4.16$.

# %%
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(losses, color="#B3261E", lw=1)
ax.axhline(6 * np.log(2), color="#999999", ls=":", label="all scores zero")
ax.set_xlabel("training step"); ax.set_ylabel("loss per pair"); ax.set_title("Skip-gram with 5 negatives"); ax.legend()
plt.show()

# %% [markdown]
# The loss flattens well above 0 and stays there. It cannot reach 0: a random "negative" is sometimes a true neighbor, and no word can predict its neighbors perfectly. The loss is not what we care about. The vectors are.
#
# ## 4. Nearest neighbors

# %%
def unit_vectors(m):
    return F.normalize(m.V.weight.detach(), dim=1)    # divide each row by its length

def neighbors(m, word, n=5):
    E = unit_vectors(m)
    sims = E @ E[stoi[word]]                          # cosine similarity with every word
    order = sims.argsort(descending=True).tolist()
    return [(vocab[i], round(sims[i].item(), 2)) for i in order if vocab[i] != word][:n]

for w in ["cat", "bread", "bus", "snow", "queen"]:
    print(f"{w:>6}:", "  ".join(f"{x} {s:.2f}" for x, s in neighbors(model, w)))

# %% [markdown]
# No one told the model about topics, and yet neighbors share one. Compare with an untrained model:

# %%
torch.manual_seed(0)
untrained = SkipGram(len(vocab), 16)
for w in ["cat", "bread"]:
    print(f"{w:>6}:", "  ".join(f"{x} {s:.2f}" for x, s in neighbors(untrained, w)))

# %% [markdown]
# ### Without negatives
#
# Now remove the second term of the loss. Predict what the loss does. Then we ask each model two questions: how probable does it think a real pair is, and how probable does it think a pair of two random words is?

# %%
@torch.no_grad()
def probability_real(m, some_pairs):
    return torch.sigmoid((m.V(some_pairs[:, 0]) * m.U(some_pairs[:, 1])).sum(-1)).mean().item()

no_negatives, losses0 = train(k=0)
made_up = torch.randint(len(vocab), (20000, 2))
for name, m, l in [("5 negatives", model, losses), ("0 negatives", no_negatives, losses0)]:
    print(f"{name}:  final loss {np.mean(l[-50:]):.4f}   says real pairs are real: {probability_real(m, pairs):.2f}   says made-up pairs are real: {probability_real(m, made_up):.2f}")

# %%
for name, m in [("5 negatives", model), ("0 negatives", no_negatives)]:
    print(f"{name}   queen:", "  ".join(f"{x} {s:.2f}" for x, s in neighbors(m, "queen")))

# %% [markdown]
# Without negatives the loss is almost 0, and the model believes most made-up pairs too. The words about people have been pulled onto nearly the same vector, so the difference between "queen", "girl" and "king" is mostly gone. Nothing in the loss ever asked for a difference.
#
# On the lesson page, with two numbers per word and some mixed-up lines, whole topics collapse together. Here the topics share few words and there are 16 dimensions, so the topics stay apart by the luck of the random start, and the damage shows up inside them. A low loss means nothing if the task is too easy.
#
# ## 5. Analogies, tested honestly
#
# We ask for the word closest to `b - a + c`, and report two versions: with the three question words excluded, as is usual, and with everything allowed.

# %%
def analogy(m, a, b, c, exclude=True, n=3):
    E = unit_vectors(m)
    target = F.normalize(E[stoi[b]] - E[stoi[a]] + E[stoi[c]], dim=0)
    order = (E @ target).argsort(descending=True).tolist()
    return [vocab[i] for i in order if not (exclude and vocab[i] in (a, b, c))][:n]

for a, b, c in [("man", "king", "woman"), ("king", "queen", "prince"), ("boy", "prince", "girl"), ("cat", "bread", "dog")]:
    print(f"{a} -> {b}, {c} -> ?   excluding: {analogy(model, a, b, c)}   allowing all: {analogy(model, a, b, c, exclude=False)}")

# %% [markdown]
# Read all four lines, not only the ones that look good. Then test whether one success was luck: train with several seeds and count.

# %%
tests = [("man", "king", "woman", "queen"), ("woman", "queen", "man", "king"), ("boy", "prince", "girl", "princess"), ("king", "queen", "prince", "princess")]
hits = {t: 0 for t in tests}
for seed in range(4):
    m, _ = train(k=5, steps=600, seed=seed)
    for t in tests:
        hits[t] += analogy(m, *t[:3])[0] == t[3]
for t, h in hits.items():
    print(f"{t[0]:>5} -> {t[1]:<6}  {t[2]:>6} -> {t[3]:<9} correct in {h} of 4 runs")

# %% [markdown]
# Analogies work here because we built the corpus from independent differences. On real text they work for some relations and fail for many others, which is why one famous example proves little.
#
# ## 6. A picture with PCA
#
# The vectors have 16 numbers. To draw them we need two. **Principal component analysis** (PCA) finds the directions along which the points spread the most, and projects onto the first two. The recipe:
#
# 1. subtract the mean of every column,
# 2. take the singular value decomposition $X = U S V^\top$ (a factorization every numerical library provides),
# 3. the rows of $V^\top$ are the directions, sorted by spread. Project onto the first two.

# %%
def pca_2d(X):
    X = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    explained = S ** 2 / (S ** 2).sum()
    return X @ Vt[:2].T, explained[:2].sum()

topic_of = {n: t for t, d in topics.items() for n in d["nouns"]}
nouns = list(topic_of)
people = list(royal) + list(common)
shown = nouns + people
xy, share = pca_2d(unit_vectors(model)[[stoi[w] for w in shown]].numpy())
colors = {"animals": "#2747D4", "food": "#B8860B", "vehicles": "#17694A", "weather": "#6A4FC4", "people": "#B3261E"}

fig, ax = plt.subplots(figsize=(7, 5.4))
for w, (x, y) in zip(shown, xy):
    c = colors[topic_of.get(w, "people")]
    ax.scatter(x, y, color=c, s=22)
    if w in people:
        ax.annotate(w, (x, y), textcoords="offset points", xytext=(5, 3), fontsize=8, color=c)
for t, d in topics.items():                                    # one label per tight cluster
    x, y = xy[[shown.index(n) for n in d["nouns"]]].mean(axis=0)
    ax.annotate("\n".join(d["nouns"]), (x, y), textcoords="offset points", xytext=(12 if x < 0.3 else -50, 0), va="center", fontsize=8, color=colors[t])
ax.margins(0.14)
ax.set_xlabel("first direction"); ax.set_ylabel("second direction"); ax.set_title(f"Word vectors in two dimensions ({share:.0%} of the spread is visible)")
plt.show()

# %% [markdown]
# Clusters by topic, from co-occurrence alone. Look at the words for people as well: the step from a common word to its royal partner is nearly the same everywhere, and so is the step from a "he" word to its "she" partner. That is the parallelogram from the lesson page.
#
# Keep the title in mind: a flat picture hides part of the spread, so two points that overlap here may be far apart in the full space. Check with cosine similarity before you conclude anything from a plot.
#
# ## 7. The table inside a language model
#
# In a language model the table is trained along with everything else. A matrix of the same shape at the output turns a final vector into one score per token, and the two are often shared.

# %%
class TinyHead(nn.Module):
    def __init__(self, vocab_size, d, tie):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d)
        self.out = nn.Linear(d, vocab_size, bias=False)
        if tie:
            self.out.weight = self.embed.weight      # one matrix, two jobs

for tie in [False, True]:
    n = sum(p.numel() for p in TinyHead(50000, 768, tie).parameters())
    print(f"tied = {tie!s:5}   parameters: {n:,}")

# %% [markdown]
# ## Recap
#
# - `nn.Embedding` is a lookup that equals a one-hot matrix product. Only rows that were used get a gradient.
# - Skip-gram with negatives arranges words by the company they keep.
# - Without negatives, differences between words disappear while the loss looks perfect.
# - Cosine similarity ranks neighbors. Analogies are a fragile test.
# - PCA gives a picture, and hides whatever it leaves out.
#
# Real word vectors differ in scale: billions of words of text, hundreds of thousands of vocabulary entries and a few hundred dimensions.
#
# Next: open the practice notebook and write each of these pieces yourself.
