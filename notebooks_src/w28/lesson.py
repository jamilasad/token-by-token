# %% [markdown]
# # Week 28 · Fine-tuning for classification
#
# This notebook takes a small language model, gives it a new last layer, and teaches it to spot complaints in short reviews from only a few dozen labeled examples.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A tiny GPT, pretrained here on unlabeled review text
# 2. A classifier made by replacing its output head
# 3. Four ways to train it: head only, last block, everything, and from scratch
# 4. Metrics that survive class imbalance
# 5. A measurement of what the model forgot
#
# **How the real workflow differs.** In practice you download a model that someone else pretrained on billions of tokens, and you never see its pretraining. We cannot download anything here, so we pretrain a miniature ourselves in a few seconds. Everything after that point is the same procedure.

# %%
import copy, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny matrices: one thread is faster than several

# %% [markdown]
# ## 1. Unlabeled text
#
# Our "internet" is a stream of generated reviews. Nobody has marked any of them as good or bad. But the text has a property that real text has too: words that mean similar things turn up in similar company. After a pleasant opinion, people smile and come back. After an unpleasant one, they complain and leave.
#
# Real text is also messy, so two more details are built in: 15 percent of sentences end with the opposite reaction, and words late in each list are much rarer than words early in it.
#
# Some sentences contain "not", which flips the meaning, so a model has to read words together and not one at a time.

# %%
nouns = "soup room film phone waiter hotel bread chair song train coffee lamp".split()
pos = "tasty lovely superb bright friendly comfy quick fresh charming neat sturdy pleasant crisp cozy smooth delightful".split()
neg = "awful bland broken rude noisy dirty slow stale boring flimsy cold gloomy damp clumsy bitter dreadful".split()
happy = ["happily we stayed longer", "gladly i told my friends", "and i smiled", "so we will return"]
upset = ["sadly we left early", "angrily i sent a letter", "and i complained", "so we want a refund"]

def opinion(rng, bad, adjectives=None):
    """An opinion phrase whose overall meaning is bad (True) or good (False). One in four uses 'not'."""
    p, n = adjectives or (pos, neg)
    def pick(words):                       # words late in the list are rarer, as in real text
        return rng.choices(words, weights=[(i + 1) ** -1.5 for i in range(len(words))])[0]
    if rng.random() < 0.25:
        return "not " + pick(p if bad else n)
    return pick(n if bad else p)

def review_start(rng, bad, adjectives=None):
    noun = rng.choice(nouns)
    pattern = rng.choice(["the {n} was {o}", "we had the {n} and it was {o}", "my {n} is {o}", "i found the {n} {o} today"])
    return pattern.format(n=noun, o=opinion(rng, bad, adjectives))

def pretraining_sentence(rng):
    bad = rng.random() < 0.5
    ending = upset if bad != (rng.random() < 0.15) else happy      # 15 percent of people react oddly
    return review_start(rng, bad) + " " + rng.choice(ending) + " ."

rng = random.Random(0)
corpus = [pretraining_sentence(rng) for _ in range(4000)]
for s in corpus[:5]:
    print(s)

# %% [markdown]
# ### A word-level tokenizer
#
# One token per word keeps the model small. Two extra tokens: `<pad>` fills short rows of a batch, and `<bos>` marks the beginning of a sentence.

# %%
vocab = ["<pad>", "<bos>"] + sorted({w for s in corpus for w in s.split()} | set(pos) | set(neg))
stoi = {w: i for i, w in enumerate(vocab)}
PAD, BOS = 0, 1

def encode(s):
    return [BOS] + [stoi[w] for w in s.split()]

def pad_batch(seqs):
    """Right-pad to a rectangle. Returns ids (batch, longest) and the true length of each row."""
    lengths = torch.tensor([len(s) for s in seqs])
    ids = torch.full((len(seqs), int(lengths.max())), PAD)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids, lengths

print("vocabulary size:", len(vocab))
ids, lengths = pad_batch([encode("the soup was bland"), encode("my lamp is not neat")])
print(ids, lengths)

# %% [markdown]
# ## 2. A tiny GPT
#
# This is the model from week 21 in compact form. One change prepares for this week: `hidden(x)` returns the vectors that come out of the last block, and `forward(x)` applies the language-model head to them. Splitting the two lets us attach a different head later.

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
    def __init__(self, vocab_size, d=48, heads=4, layers=3, context=24):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def hidden(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.ln(x)                       # (batch, time, d)

    def forward(self, ids):
        return self.lm_head(self.hidden(ids))   # (batch, time, vocab)

def n_params(module):
    return sum(p.numel() for p in module.parameters())

torch.manual_seed(0)
base = TinyGPT(len(vocab))
print("parameters:", n_params(base), "  one block:", n_params(base.blocks[0]))

# %% [markdown]
# ### Pretraining
#
# Next-token prediction, exactly as in week 21. No labels are involved. `ignore_index` tells the loss to skip padding.

# %%
corpus_ids = [encode(s) for s in corpus]
held_out = pad_batch([encode(pretraining_sentence(rng)) for _ in range(400)])[0]

def lm_loss(model, ids):
    logits = model(ids[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), ignore_index=PAD)

opt = torch.optim.AdamW(base.parameters(), lr=3e-3)
history = []
for step in range(300):
    batch, _ = pad_batch(random.sample(corpus_ids, 64))
    loss = lm_loss(base, batch)
    opt.zero_grad(); loss.backward(); opt.step()
    history.append(loss.item())
    if step % 60 == 0 or step == 299:
        with torch.no_grad():
            print(f"step {step:3d}   training loss {loss.item():.3f}   held-out loss {lm_loss(base, held_out).item():.3f}")

# %% [markdown]
# Does the model know that a bad review goes on to complaining? Nobody told it. Look at the probabilities it gives to the next word:

# %%
@torch.no_grad()
def next_words(model, text, k=4):
    p = model(torch.tensor([encode(text)]))[0, -1].softmax(-1)
    top = p.topk(k)
    return ", ".join(f"{vocab[i]} {v:.2f}" for v, i in zip(top.values, top.indices.tolist()))

for text in ["the soup was tasty", "the soup was bland", "the soup was not tasty", "the soup was not bland"]:
    print(f"{text:24s} -> {next_words(base, text)}")

# %% [markdown]
# To predict the next word well, the network had to work out whether the review so far is good or bad. That knowledge is now sitting in its hidden vectors, free for us to use. This is why transfer works.
#
# ## 3. A small labeled set
#
# Now the task somebody pays for: is this review a complaint (1) or not (0)? Labels are expensive, so we have only 48. To make it a hard test, the labeled reviews use only 5 of the 16 adjectives on each side. The test set uses the other 11.

# %%
seen = (pos[:5], neg[:5])
unseen = (pos[5:], neg[5:])

def labeled_set(n, adjectives, share_bad=0.5, seed=0):
    r = random.Random(seed)
    data = []
    for i in range(n):
        bad = i < round(n * share_bad)
        data.append((review_start(r, bad, adjectives), int(bad)))
    r.shuffle(data)
    ids, lengths = pad_batch([encode(t) for t, _ in data])
    return ids, lengths, torch.tensor([y for _, y in data]), data

train = labeled_set(48, seen, seed=1)
test = labeled_set(600, unseen, seed=2)
for text, y in train[3][:5]:
    print(y, text)
print("adjectives in the training set:", seen)

# %% [markdown]
# ## 4. Replace the head
#
# The language-model head maps a hidden vector to one score per vocabulary word. We drop it and attach a new linear layer that maps the same vector to 2 scores.
#
# We have one hidden vector per token and need one answer per review. In a decoder the causal mask means only the **last** token has seen the whole review, so we classify from the last real token (not from padding, which is why we kept the lengths).

# %%
class Classifier(nn.Module):
    def __init__(self, gpt, classes=2):
        super().__init__()
        self.gpt = gpt
        self.head = nn.Linear(gpt.tok.embedding_dim, classes)

    def forward(self, ids, lengths):
        h = self.gpt.hidden(ids)                                   # (batch, time, d)
        last = h[torch.arange(len(ids)), lengths - 1]              # (batch, d)
        return self.head(last)                                     # (batch, classes)

torch.manual_seed(0)
clf = Classifier(copy.deepcopy(base))
ids, lengths, y, _ = train
print("ids", tuple(ids.shape), "-> logits", tuple(clf(ids, lengths).shape))
print("old head:", tuple(base.lm_head.weight.shape), "= ", base.lm_head.weight.numel(), "weights")
print("new head:", tuple(clf.head.weight.shape), "+ bias =", n_params(clf.head), "weights")

# %% [markdown]
# ### Freezing
#
# A parameter with `requires_grad = False` gets no gradient and never changes. We freeze everything, then switch on the parts we want to train.

# %%
def set_trainable(clf, strategy):
    for p in clf.parameters():
        p.requires_grad = strategy in ("all", "scratch")
    parts = [clf.head]
    if strategy == "last block":
        parts += [clf.gpt.blocks[-1], clf.gpt.ln]
    for m in parts:
        for p in m.parameters():
            p.requires_grad = True
    clf.gpt.lm_head.weight.requires_grad = False        # not used by the classifier
    return sum(p.numel() for p in clf.parameters() if p.requires_grad)

for s in ["head only", "last block", "all"]:
    c = Classifier(copy.deepcopy(base))
    print(f"{s:11s} trainable: {set_trainable(c, s):6d} of {n_params(c)}")

# %% [markdown]
# ## 5. Train four ways
#
# - **head only**: the pretrained body is frozen; only the new head learns.
# - **last block**: the head plus the last block and final normalization.
# - **all**: every weight moves. The pretrained ones get a learning rate ten times smaller than the new head.
# - **scratch**: the same architecture with random weights. It sees the same 48 examples and no pretraining.

# %%
def accuracy(clf, data):
    ids, lengths, y, _ = data
    with torch.no_grad():
        return (clf(ids, lengths).argmax(-1) == y).float().mean().item()

def finetune(strategy, body_lr=3e-4, head_lr=3e-3, steps=100, data=train, seed=0, class_weight=None):
    torch.manual_seed(seed)
    clf = Classifier(TinyGPT(len(vocab)) if strategy == "scratch" else copy.deepcopy(base))
    set_trainable(clf, strategy)
    if strategy == "scratch":
        body_lr = head_lr                                # nothing pretrained to protect
    body = [p for p in clf.gpt.parameters() if p.requires_grad]
    groups = [{"params": clf.head.parameters(), "lr": head_lr}]
    if body:
        groups.append({"params": body, "lr": body_lr})
    opt = torch.optim.AdamW(groups)
    ids, lengths, y, _ = data
    curve = []
    for step in range(steps):
        loss = F.cross_entropy(clf(ids, lengths), y, weight=class_weight)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 19:
            curve.append(accuracy(clf, test))
    return clf, curve

results = {}
for s in ["head only", "last block", "all", "scratch"]:
    clf, curve = finetune(s)
    results[s] = (clf, curve)
    print(f"{s:11s} train accuracy {accuracy(clf, train):.2f}   test accuracy {accuracy(clf, test):.3f}")

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for (s, (_, curve)), c in zip(results.items(), ["#2747D4", "#B7791F", "#17694A", "#B3261E"]):
    ax.plot(np.arange(1, len(curve) + 1) * 20, curve, label=s, color=c)
ax.axhline(0.5, color="#999999", ls=":", label="guessing")
ax.set_xlabel("training step"); ax.set_ylabel("test accuracy"); ax.set_ylim(0.35, 1.03)
ax.set_title("48 labels, adjectives never seen with a label"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# All four fit the 48 training examples. Only the pretrained ones handle adjectives that never appeared with a label. The model trained from scratch has no way to know that "gloomy" resembles "bland": it never read any text. The pretrained model learned that from unlabeled reviews.
#
# Which words does the head-only model still get wrong? For each adjective that never had a label, count how often it appeared in the pretraining text and measure the accuracy on reviews that use it.

# %%
clf = results["head only"][0]
counts = {a: sum(a in s.split() for s in corpus) for a in pos + neg}
def adjective_accuracy(a):
    data = pad_batch([encode(f"the {n} was {a}") for n in nouns] + [encode(f"my {n} is {a}") for n in nouns])
    return (clf(*data).argmax(-1) == int(a in neg)).float().mean().item()
for a in sorted(pos[5:] + neg[5:], key=counts.get, reverse=True):
    print(f"{a:11s} seen {counts[a]:4d} times in pretraining   accuracy {adjective_accuracy(a):.2f}")

# %% [markdown]
# Mistakes sit among the rare words. The classifier can only reuse what pretraining managed to learn, which is one reason people start from the largest model they can afford.
#
# ### What does each adjective look like inside?
#
# Take the hidden vector of the last token of "the soup was ___" for every adjective, and draw the two directions along which these vectors vary most.

# %%
@torch.no_grad()
def last_vectors(gpt, texts):
    ids, lengths = pad_batch([encode(t) for t in texts])
    return gpt.hidden(ids)[torch.arange(len(ids)), lengths - 1]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
torch.manual_seed(0)
for ax, (title, g) in zip(axes, [("random weights", TinyGPT(len(vocab))), ("pretrained, no labels used", base)]):
    v = last_vectors(g, ["the soup was " + a for a in pos + neg])
    v = v - v.mean(0)
    U, S, Vh = torch.linalg.svd(v, full_matrices=False)
    xy = (v @ Vh[:2].T).numpy()
    for i, a in enumerate(pos + neg):
        color = "#17694A" if a in pos else "#B3261E"
        ax.scatter(*xy[i], color=color, s=14); ax.annotate(a, xy[i], fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_title(title); ax.set_xlabel("direction 1"); ax.set_ylabel("direction 2")
plt.tight_layout(); plt.show()

# %% [markdown]
# (The two directions come from the singular value decomposition, which week 30 explains. For now treat it as "the best flat view of a 48-dimensional cloud".)
#
# On the right, pleasant and unpleasant adjectives fall into separate groups before a single label has been used. A linear head only has to find the line between them.
#
# ## 6. Last token, or some other token?
#
# Train a head on the vector of the **first** real word, and on the last one. The causal mask predicts what will happen.

# %%
def probe_position(which, steps=200):
    """Head-only training on a chosen position. The body is frozen, so its vectors are computed once."""
    torch.manual_seed(0)
    def vectors(data):
        ids, lengths, y, _ = data
        with torch.no_grad():
            h = base.hidden(ids)
        where = lengths - 1 if which == "last" else torch.ones_like(lengths)
        return h[torch.arange(len(ids)), where], y
    (xtr, ytr), (xte, yte) = vectors(train), vectors(test)
    head = nn.Linear(xtr.shape[1], 2)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(head(xtr), ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    return (head(xte).argmax(-1) == yte).float().mean().item()

print(f"classify from the first word: {probe_position('first'):.3f}")
print(f"classify from the last word : {probe_position('last'):.3f}")

# %% [markdown]
# The first word has seen nothing but itself, so it can only guess.
#
# ## 7. Class imbalance
#
# In the real world complaints are rare. Here is a stream where 1 review in 10 is a complaint, and a "classifier" that has given up.

# %%
def metrics(pred, y):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(y), precision=precision, recall=recall, f1=f1)

def show(name, m):
    print(f"{name:24s} acc {m['accuracy']:.3f}  precision {m['precision']:.3f}  recall {m['recall']:.3f}  F1 {m['f1']:.3f}   TP {m['tp']} FP {m['fp']} FN {m['fn']} TN {m['tn']}")

rare_train = labeled_set(80, seen, share_bad=0.1, seed=3)
rare_test = labeled_set(1000, unseen, share_bad=0.1, seed=4)
show("always say 'fine'", metrics(torch.zeros(1000, dtype=torch.long), rare_test[2]))

# %% [markdown]
# 90 percent accuracy and useless: it misses every complaint. Now train heads on the imbalanced data, with a plain loss and with a loss that weights each complaint 9 times as much (there are 9 ordinary reviews for each complaint). We stop training early, which is when the imbalance bites hardest.

# %%
def predict(clf, data, threshold=0.5):
    with torch.no_grad():
        p = clf(data[0], data[1]).softmax(-1)[:, 1]
    return (p >= threshold).long(), p

plain, _ = finetune("head only", data=rare_train, steps=40)
weighted, _ = finetune("head only", data=rare_train, steps=40, class_weight=torch.tensor([1.0, 9.0]))
show("plain loss", metrics(predict(plain, rare_test)[0], rare_test[2]))
show("weighted loss", metrics(predict(weighted, rare_test)[0], rare_test[2]))

# %% [markdown]
# Same data, same model, same number of steps. The weighted loss refuses to let the rare class be ignored. There is a second lever that needs no retraining: move the **threshold** at which a score counts as a complaint.

# %%
_, p = predict(plain, rare_test)
ths = np.linspace(0.02, 0.9, 45)
rows = [metrics((p >= t).long(), rare_test[2]) for t in ths]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for k, c in [("precision", "#2747D4"), ("recall", "#17694A"), ("f1", "#B7791F")]:
    ax.plot(ths, [r[k] for r in rows], label=k, color=c)
ax.axvline(0.5, color="#999999", ls=":"); ax.set_xlabel("threshold"); ax.set_ylabel("score"); ax.legend()
ax.set_title("The plain model, read at different thresholds"); plt.show()
best = int(np.argmax([r["f1"] for r in rows]))
show(f"plain, threshold {ths[best]:.2f}", rows[best])

# %% [markdown]
# The plain model had learned to rank most complaints above most other reviews all along. Its scores were all pushed low by the imbalance, so the default threshold of 0.5 missed them. (Pick the threshold on a validation set, not on the test set as this plot does for illustration.)
#
# ## 8. Forgetting, measured
#
# The classifier still contains the body of a language model. Put the old language-model head back on, and ask how well it still predicts text.

# %%
@torch.no_grad()
def lm_after(clf):
    return lm_loss(clf.gpt, held_out).item()

before = lm_loss(base, held_out).item()
print(f"language-model loss before fine-tuning: {before:.3f}   (guessing uniformly: {np.log(len(vocab)):.3f})\n")
table = {}
for name, strategy, lr in [("head only", "head only", 0), ("last block, lr 3e-4", "last block", 3e-4), ("all, lr 3e-5", "all", 3e-5), ("all, lr 3e-4", "all", 3e-4), ("all, lr 3e-3", "all", 3e-3)]:
    clf, _ = finetune(strategy, body_lr=lr)
    table[name] = (lm_after(clf), accuracy(clf, test))
    print(f"{name:21s} LM loss {table[name][0]:6.3f}   test accuracy {table[name][1]:.3f}")

# %%
fig, ax = plt.subplots(figsize=(6.8, 3))
ax.barh(list(table)[::-1], [v[0] for v in table.values()][::-1], color="#B3261E")
ax.axvline(before, color="#17694A", ls="--", label="before fine-tuning")
ax.set_xlabel("language-model loss on held-out text (lower is better)"); ax.legend(fontsize=8)
ax.set_title("What each strategy forgot"); plt.tight_layout(); plt.show()

# %% [markdown]
# Head-only training changes nothing in the body, so nothing is forgotten. The more weights are free to move, and the bigger the steps, the more language modeling is damaged. Nothing in the classification loss asks the model to keep its old skill, so gradient descent overwrites it whenever that is convenient. This is called **catastrophic forgetting**.
#
# If you need both skills, one fix is to keep some of the old data in the mix:

# %%
torch.manual_seed(0); random.seed(1)
clf = Classifier(copy.deepcopy(base)); set_trainable(clf, "all"); clf.gpt.lm_head.weight.requires_grad = True
opt = torch.optim.AdamW([{"params": clf.head.parameters(), "lr": 3e-3}, {"params": clf.gpt.parameters(), "lr": 3e-3}])
ids, lengths, y, _ = train
for step in range(100):
    rehearsal, _ = pad_batch(random.sample(corpus_ids, 32))
    loss = F.cross_entropy(clf(ids, lengths), y) + lm_loss(clf.gpt, rehearsal)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"all, lr 3e-3, with rehearsal: LM loss {lm_after(clf):.3f}   test accuracy {accuracy(clf, test):.3f}")

# %% [markdown]
# Mixing old data back in is called **rehearsal**. Even at the learning rate that did the most damage, the language model survives. The price is that you need the old data, or something like it.
#
# ## On your own machine
#
# With internet access and the `transformers` library, the same workflow starts from a downloaded model. The library's sequence-classification classes attach the new head for you, and for decoder models they classify from the last non-padding token, as we did.
#
# ```python
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# import torch
#
# name = "gpt2"
# tok = AutoTokenizer.from_pretrained(name)
# tok.pad_token = tok.eos_token                      # GPT-2 has no padding token
# model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
# model.config.pad_token_id = tok.pad_token_id
#
# for p in model.transformer.parameters():           # freeze the body...
#     p.requires_grad = False
# for p in model.transformer.h[-1].parameters():     # ...then open the last block
#     p.requires_grad = True
#
# batch = tok(["great soup", "the room was filthy"], padding=True, return_tensors="pt")
# out = model(**batch, labels=torch.tensor([0, 1]))
# out.loss.backward()
# ```
#
# ## Recap
#
# - Pretraining on unlabeled text leaves behind features that a small labeled set can reuse.
# - Replace the head, and in a decoder read the last real token.
# - Freeze to save compute and avoid forgetting; unfreeze, with a small learning rate, when the frozen features are not enough.
# - With rare classes, look at precision, recall and the confusion matrix, never at accuracy alone.
# - Fine-tuning can erase old skills. Measure it.
#
# Next: the practice notebook.
