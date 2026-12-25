# %% [markdown]
# # Week 52 · The whole stack in one notebook
#
# A year of work in one sitting. We start with raw text and end with a small assistant that looks something up before it answers. Every stage is a miniature of something you built in detail earlier.
#
# **How to use it.** Treat it as an exam with the answers visible. Before each code cell, close your eyes and say how you would write it. If you can, run it and go on. If you cannot, note the week number in the heading: that is where to go back.
#
# | Stage | What we do | Weeks |
# |---|---|---|
# | 1 | Train a tokenizer | 13 |
# | 2 | Turn the text into batches | 12, 15, 23 |
# | 3 | Build and train a GPT | 17 to 21, 24 |
# | 4 | Sample with temperature and top-p | 22 |
# | 5 | Generate with a key-value cache | 22, 34 |
# | 6 | Change its behavior with LoRA | 29, 30 |
# | 7 | Store its weights in 8 bits | 33 |
# | 8 | Put retrieval in front of it | 37, 38 |
#
# The model has fewer than a hundred thousand parameters and trains in seconds on a CPU. The code has the same shape as the code of a large model.

# %%
import copy
import math
import re
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(1)                                   # one thread is fastest for matrices this small
rng = np.random.default_rng(0)

# %% [markdown]
# ## 0. The text
#
# Our language describes a tiny world: people live in cities and like drinks. Most documents give a fact, ask a question about it and answer. One in five has the question and an answer but no fact, as real text often does. The pairs are random, so the model cannot learn that Ada lives in Oslo. The only way to answer well is to **read the fact in front of it**. That is the skill we will need for retrieval in stage 8.

# %%
names = "ada ben cleo dan eva finn gina hugo iris jack kira liam mona nils olga paul".split()
cities = "oslo rome lima cairo delhi quito paris tokyo".split()
drinks = "tea milk juice cocoa water coffee soup cider".split()

def document(name, relation, thing, style="plain", with_fact=True):
    fact, question = (f"{name} lives in {thing} .", f"where does {name} live ?") if relation == "lives" else (f"{name} likes {thing} .", f"what does {name} like ?")
    answer = f"{thing} ." if style == "plain" else fact
    return f"{fact} {question} {answer}" if with_fact else f"{question} {answer}"

def random_facts(n):
    out = []
    for _ in range(n):
        relation = rng.choice(["lives", "likes"])
        out.append((str(rng.choice(names)), str(relation), str(rng.choice(cities if relation == "lives" else drinks))))
    return out

docs = [document(*f, with_fact=rng.random() > 0.2) for f in random_facts(3000)]
print("\n".join(docs[:6]))
print(len(docs), "documents,", sum(map(len, docs)), "characters")

# %% [markdown]
# ## 1. A tokenizer (week 13)
#
# Byte-pair encoding: start from characters, and repeatedly merge the most frequent neighboring pair into a new token. A leading space belongs to the word that follows it, as in the GPT tokenizers.

# %%
def split_words(text):
    return re.findall(r" ?\S+", text)

def train_bpe(texts, n_merges):
    words = Counter(w for t in texts for w in split_words(t))
    pieces = {w: tuple(w) for w in words}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, count in words.items():
            for pair in zip(pieces[w], pieces[w][1:]):
                pairs[pair] += count
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))       # ties are broken by the pair itself, so the result is reproducible
        merges.append(best)
        pieces = {w: merge(p, best) for w, p in pieces.items()}
    return merges

def merge(pieces, pair):
    out, i = [], 0
    while i < len(pieces):
        if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
            out.append(pieces[i] + pieces[i + 1]); i += 2
        else:
            out.append(pieces[i]); i += 1
    return tuple(out)

merges = train_bpe(docs, 200)
alphabet = sorted(set("".join(docs)) | set("abcdefghijklmnopqrstuvwxyz"))
vocab = ["<end>"] + alphabet + ["".join(m) for m in merges]
stoi = {t: i for i, t in enumerate(vocab)}

@lru_cache(maxsize=None)                                      # remember words already encoded: they repeat all the time
def encode_word(w):
    p = tuple(w)
    for m in merges:
        p = merge(p, m)
    return [stoi[t] for t in p]

def encode(text):
    return [i for w in split_words(text) for i in encode_word(w)]

decode = lambda ids: "".join(vocab[i] for i in ids)
print(len(merges), "merges,", len(vocab), "tokens. The first merges:", merges[:6])
print([vocab[i] for i in encode("ada lives in oslo .")])
print([vocab[i] for i in encode("zelda lives in bali .")], "<- unseen words fall apart into pieces")

# %% [markdown]
# Every word of our small world has become one token, and unknown words still work: they are spelled out of smaller pieces.
#
# ## 2. Batches (weeks 12, 15 and 23)
#
# Every document becomes one row: its tokens, an end marker, and padding. The target is the same row shifted by one. Positions without a target get -100, which the loss skips. (With real, long documents you would cut windows from one long stream of tokens, as in week 23. Our documents are shorter than one window.)

# %%
BLOCK = 20

def rows(texts, score_from=lambda text: 0):
    """Inputs and targets. Targets before token number score_from(text) are not scored."""
    X, Y = [], []
    for text in texts:
        ids, first = encode(text) + [0], score_from(text)
        y = [i if n + 1 >= first else -100 for n, i in enumerate(ids[1:])]
        pad = BLOCK - len(y)
        X.append(ids[:-1] + [0] * pad)
        Y.append(y + [-100] * pad)
    return torch.tensor(X), torch.tensor(Y)

X_all, Y_all = rows(docs)
cut = int(0.9 * len(docs))
X_train, Y_train, X_val, Y_val = X_all[:cut], Y_all[:cut], X_all[cut:], Y_all[cut:]
print("training rows:", tuple(X_train.shape), "  validation rows:", tuple(X_val.shape))
print("input :", [vocab[i] for i in X_train[0, :6]])
print("target:", [vocab[i] for i in Y_train[0, :6]])

# %% [markdown]
# ## 3. The model (weeks 17 to 21)
#
# Two pre-norm blocks, each with causal multi-head attention and a feed-forward network, on a residual stream. Token embeddings are shared with the output layer (weight tying, week 24). The optional `cache` argument is for stage 5. Ignore it on the first read.

# %%
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.heads, D // self.heads).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        total = k.shape[2]
        future = torch.triu(torch.ones(T, total, dtype=torch.bool), diagonal=total - T + 1)
        z = scores.masked_fill(future, float("-inf")).softmax(-1) @ v
        return self.proj(z.transpose(1, 2).reshape(B, T, D))

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)
        return x + self.ff(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, n_vocab, d=48, heads=4, layers=2):
        super().__init__()
        self.tok, self.pos = nn.Embedding(n_vocab, d), nn.Embedding(BLOCK, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        for p in (self.tok.weight, self.pos.weight):
            nn.init.normal_(p, std=0.02)

    def forward(self, ids, caches=None, start=0):
        h = self.tok(ids) + self.pos(torch.arange(start, start + ids.shape[1]))
        for i, block in enumerate(self.blocks):
            h = block(h, caches[i] if caches is not None else None)
        return self.ln(h) @ self.tok.weight.T                # weight tying

torch.manual_seed(1)
model = GPT(len(vocab))
n_params = sum(p.numel() for p in model.parameters())
x, y = X_train[:64], Y_train[:64]
print(f"{n_params:,} parameters")
print(f"loss before training {F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).item():.3f}, ln(vocabulary) = {math.log(len(vocab)):.3f}")

# %% [markdown]
# The starting loss is close to $\ln V$: the first debugging check of week 50 passes. Now the training loop of week 21 with the warmup and cosine schedule and the clipping of week 24.

# %%
def lr_at(step, total, peak, warmup=40):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup))))

def fit(model, get_batch, steps, peak):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=peak, weight_decay=0.01)
    losses = []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, peak)
        loss = get_batch(model)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())
    return losses

gen = torch.Generator().manual_seed(2)
def pretrain_loss(model):
    pick = torch.randint(0, len(X_train), (32,), generator=gen)
    x, y = X_train[pick], Y_train[pick]
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)

t0 = time.time()
losses = fit(model, pretrain_loss, steps=500, peak=6e-3)
model.eval()

@torch.no_grad()
def val_loss(model):
    x, y = X_val, Y_val
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).item()

base_val = val_loss(model)
print(f"trained in {time.time() - t0:.0f} s   training loss {losses[-1]:.3f}   validation loss {base_val:.3f}   perplexity {math.exp(base_val):.2f}")

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(losses, color="#2747D4", lw=1)
ax.axhline(math.log(len(vocab)), color="#999999", ls=":", label="ln V, knows nothing")
ax.set_xlabel("step"); ax.set_ylabel("cross-entropy loss"); ax.set_title("From noise to a language of small facts"); ax.legend()
plt.show()

# %% [markdown]
# The loss cannot reach zero. Which name and which city come next is random by construction, and no model can predict a coin toss (entropy, week 5). What it **can** learn is the grammar, and that the answer repeats the fact.
#
# ## 4. Decoding (week 22)
#
# The model returns logits for the next token. Temperature stretches or flattens them, and top-p keeps the smallest set of tokens whose probabilities add up to at least `p`.

# %%
def next_probs(logits, temperature=1.0, top_p=1.0):
    probs = (logits / temperature).softmax(-1)
    order = probs.argsort(descending=True)
    sorted_p = probs[order]
    drop = sorted_p.cumsum(0) - sorted_p >= top_p            # drop a token if the ones before it already reach p
    sorted_p[drop] = 0
    out = torch.zeros_like(probs)
    out[order] = sorted_p / sorted_p.sum()
    return out

@torch.no_grad()
def show_top(prompt, **kw):
    p = next_probs(model(torch.tensor([encode(prompt)]))[0, -1], **kw)
    top = p.topk(4)
    kept = int((p > 0).sum())
    print(f"{str(kw):40s} " + "  ".join(f"{vocab[i]!r} {v:.2f}" for v, i in zip(top.values, top.indices)) + f"   ({kept} tokens possible)")

show_top("ada lives in")
show_top("ada lives in", temperature=0.5)
show_top("ada lives in", top_p=0.5)
show_top("ada lives in oslo . where does ada live ?")

# %% [markdown]
# The first prompt has no right answer, and the probability is spread over the cities. The last prompt contains the answer, and nearly all the probability sits on it. The same weights, a different context.
#
# ## 5. Generation with a key-value cache (weeks 22 and 34)
#
# Without a cache, every new token recomputes the whole sequence. With a cache, we store the keys and values of the past and feed in only the newest token. The result must be identical.

# %%
@torch.no_grad()
def generate(model, prompt, max_new=6, temperature=0.0, top_p=1.0, cached=True, gen=None):
    ids = encode(prompt)
    caches = [{} for _ in model.blocks] if cached else None
    work, fed = 0, 0                                         # work: token positions processed in total
    for _ in range(max_new):
        chunk = ids[fed:] if cached else ids
        logits = model(torch.tensor([chunk]), caches, start=fed if cached else 0)[0, -1]
        work, fed = work + len(chunk), len(ids)
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            nxt = int(torch.multinomial(next_probs(logits, temperature, top_p), 1, generator=gen))
        if nxt == 0:                                         # the end marker
            break
        ids.append(nxt)
    return decode(ids)[len(prompt):].strip(), work

prompt = "mona likes cocoa . what does mona like ?"
for cached in (False, True):
    text, work = generate(model, prompt, cached=cached)
    print(f"cache {str(cached):5s}  answer: {text!r}   positions processed: {work}")

g = torch.Generator().manual_seed(4)
for _ in range(3):
    print("sampled:", generate(model, "eva", max_new=14, temperature=0.8, top_p=0.95, gen=g)[0])

# %% [markdown]
# Same answer, less work, and the gap grows with length. The sampled documents are new, and most of them are consistent: the answer repeats the fact that the model itself made up a moment earlier.
#
# ### Can it really read?
#
# We test the skill on facts it has to take from the prompt. The model may well have met some of these pairs in training, but every name appears with every city, so memory cannot tell it the answer.

# %%
test_facts = random_facts(60)

def ask_from_fact(model, fact):
    full = document(*fact)
    prompt = full[:full.index("?") + 1]
    return generate(model, prompt)[0]

def accuracy(model, facts):
    return np.mean([fact[2] in ask_from_fact(model, fact).split() for fact in facts])

base_acc = accuracy(model, test_facts)
print(f"answers taken correctly from the prompt: {base_acc:.0%}   (guessing among 8 would give 12%)")

# %% [markdown]
# ## 6. A new behavior with LoRA (weeks 29 and 30)
#
# We want full sentences: "ada lives in oslo ." and not "oslo .". The pretrained weights stay **frozen**. Next to some linear layers we add a low-rank update $\frac{\alpha}{r} B A$, with $B$ starting at zero, so that training begins exactly at the pretrained model. The loss counts only the answer tokens (loss masking, week 29).

# %%
class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(r))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

    def merged(self):
        out = copy.deepcopy(self.base)
        out.weight.data += self.scale * self.B.data @ self.A.data
        return out

torch.manual_seed(5)
tuned = copy.deepcopy(model)
for p in tuned.parameters():
    p.requires_grad_(False)
for block in tuned.blocks:
    block.attn.qkv, block.attn.proj, block.ff[2] = LoRALinear(block.attn.qkv), LoRALinear(block.attn.proj), LoRALinear(block.ff[2])

trainable = sum(p.numel() for p in tuned.parameters() if p.requires_grad)
print(f"trainable: {trainable:,} of {n_params:,} parameters ({trainable / n_params:.1%})")

sft_docs = [document(*f, style="sentence", with_fact=rng.random() > 0.2) for f in random_facts(600)]
X_sft, Y_sft = rows(sft_docs, score_from=lambda text: len(encode(text[:text.index("?") + 1])))   # score the answer only

def sft_loss(m):
    pick = torch.randint(0, len(X_sft), (32,), generator=gen)
    return F.cross_entropy(m(X_sft[pick]).flatten(0, 1), Y_sft[pick].flatten(), ignore_index=-100)

sft = fit(tuned, sft_loss, steps=150, peak=1e-2)
print(f"loss on the answers: {sft[0]:.3f} -> {sft[-1]:.3f}")

# %%
for block in tuned.blocks:                                   # fold the update into the weights: no extra cost at inference
    block.attn.qkv, block.attn.proj, block.ff[2] = block.attn.qkv.merged(), block.attn.proj.merged(), block.ff[2].merged()

print("before:", ask_from_fact(model, ("ada", "lives", "oslo")))
print("after: ", ask_from_fact(tuned, ("ada", "lives", "oslo")))
print(f"still reads the prompt correctly: {accuracy(tuned, test_facts):.0%}")

# %% [markdown]
# A small share of the parameters changed the form of the answer. The skill of reading the fact came from pretraining.
#
# ## 7. Eight-bit weights (week 33)
#
# Each row of a weight matrix is stored as whole numbers from -127 to 127 and one scale. We convert back when we compute, which is enough to see what the rounding costs.

# %%
def quantize_rows(W):
    scale = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
    return torch.round(W / scale).to(torch.int8), scale

small = copy.deepcopy(tuned)
bytes_before = bytes_after = 0
worst = 0.0
for p in small.parameters():
    bytes_before += p.numel() * 4
    if p.dim() == 2:
        q, scale = quantize_rows(p.data)
        worst = max(worst, float(((q * scale - p.data).abs() / scale).max()))
        p.data = q * scale
        bytes_after += q.numel() + scale.numel() * 4
    else:
        bytes_after += p.numel() * 4                         # vectors stay in 32 bits
print(f"size {bytes_before / 1000:.0f} kB -> {bytes_after / 1000:.0f} kB")
print(f"largest rounding error: {worst:.3f} of a step (theory: at most 0.5)")
print(f"accuracy {accuracy(tuned, test_facts):.0%} -> {accuracy(small, test_facts):.0%}")

# %% [markdown]
# ## 8. Retrieval in front (weeks 37 and 38)
#
# The model has no idea where Olga lives. That is not in its weights, because in training everybody lived everywhere. So we keep a small notebook of facts, find the one that matches the question with BM25, and put it in front of the question.

# %%
notes = ["ada lives in tokyo .", "ada likes juice .", "ben lives in lima .", "ben likes tea .", "olga lives in cairo .", "olga likes soup .", "paul lives in rome .", "paul likes milk ."]
stem = lambda w: {"live": "lives", "like": "likes"}.get(w, w)
terms = lambda text: [stem(w) for w in text.split() if w not in (".", "?")]

def bm25(query, docs, k1=1.5, b=0.75):
    tokenized = [terms(d) for d in docs]
    avg = np.mean([len(t) for t in tokenized])
    df = Counter(w for t in tokenized for w in set(t))
    scores = []
    for t in tokenized:
        tf, s = Counter(t), 0.0
        for w in terms(query):
            idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    return np.array(scores)

def assistant(question):
    scores = bm25(question, notes)
    best = int(scores.argmax())
    return generate(small, notes[best] + " " + question)[0], notes[best]

for question in ["where does olga live ?", "what does ben like ?", "what does ada like ?", "where does paul live ?"]:
    without = generate(small, question)[0]
    answer, source = assistant(question)
    print(f"{question:26s} without notes: {without:22s} with notes: {answer:22s} source: {source}")

# %% [markdown]
# Look at the column without notes. The model gives a fluent, confident sentence that has no basis at all, sometimes about a different person. Its training text rewarded an answer in every case, so it always answers. A correct one there would be luck. With the right note in front of it, the same quantized, fine-tuned, two-layer model answers correctly and can show its source.
#
# Now change a note, for example `"olga lives in cairo ."` to `"olga lives in paris ."`, and run the cell again. The knowledge changes without any training. That is the reason why retrieval exists.
#
# ## What you have just run
#
# Text became tokens, tokens became vectors, attention moved information between them, the logits became a distribution, a sampler chose from it, and the choice was appended and fed back in. Around that loop: pretraining gave the model its skills, LoRA its manners, quantization its size, the cache its speed and retrieval its facts.
#
# A large model differs in scale, in data and in many refinements you have met: rotary positions, RMSNorm, SwiGLU, grouped-query attention, mixture-of-experts, preference tuning. It does not differ in kind. You can read its code now.
#
# ## Recap
#
# - Which stages could you have written from memory? Tick them in the table at the top.
# - The others are your review list. The lesson page has a planner for it.
#
# Next: the practice notebook. Eight small pieces, from memory.
