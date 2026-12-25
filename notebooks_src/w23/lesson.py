# %% [markdown]
# # Week 23 · Training data at scale
#
# This notebook builds a small version of the whole data pipeline: from a messy "crawl" to batches of token ids.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A generated crawl of about 200 documents with known defects
# 2. Cleaning and language identification
# 3. Exact deduplication with a hash
# 4. Near-duplicate detection: shingles, Jaccard similarity, MinHash and banding
# 5. Quality filters: rules and a small perplexity model
# 6. Removing email addresses
# 7. An experiment that measures leakage
# 8. Tokens in a `uint16` array, cut into shards, and a batch sampler
# 9. Loader speed against model speed
#
# **How the real thing differs.** A real crawl has billions of pages, so every stage runs on many machines and reads files in place of a Python list. The logic of each stage is what you see here.

# %%
import hashlib, math, random, re, time
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(2)

# %% [markdown]
# ## 1. A crawl with known defects
#
# We generate short articles from templates, then damage the collection the way the web does: exact copies, copies with one detail changed, menus and footers, spam, other languages, garbled symbols. Because we plant the defects ourselves, we know the right answer for every document and can check the pipeline. On real data you never have that.

# %%
rng = random.Random(0)
THINGS = ["kettle", "bridge", "garden", "violin", "harbor", "telescope", "oven", "bicycle", "library", "windmill", "clock", "lantern", "canoe", "loom", "greenhouse"]
PEOPLE = ["the baker", "a young engineer", "the teacher", "my neighbor", "the captain", "an old gardener", "the librarian", "a visiting student"]
VERBS = ["repaired", "painted", "measured", "studied", "moved", "cleaned", "described", "borrowed"]
WHEN = ["in the spring", "before the storm", "on a quiet morning", "after the market closed", "during the long winter", "at the end of the week"]
WHY = ["because the old one had started to leak", "because nobody else had the time", "so that the children could use it", "since the instructions were lost",
       "because the wood had begun to rot", "so that it would be ready for the festival"]
ENDS = ["It took three days and a good deal of patience.", "The result was better than anyone expected.", "In the end the work had to be done twice.",
        "A small crowd came to watch.", "The notes from that day are still in the town archive.", "Nobody has touched it since."]

def article():
    a, b = rng.sample(THINGS, 2)
    p, q = rng.sample(PEOPLE, 2)
    return (f"{p.capitalize()} {rng.choice(VERBS)} the {a} {rng.choice(WHEN)} {rng.choice(WHY)}. "
            f"Then {q} {rng.choice(VERBS)} the {b} {rng.choice(WHEN)}, and the {a} was left near the {rng.choice(THINGS)}. {rng.choice(ENDS)}")

NAV = ["Home | Products | About us | Contact", "Accept all cookies", "Sign in to your account", "Subscribe to our newsletter", "All rights reserved"]
SPAM = ["buy cheap watches now cheap watches best price cheap watches", "click here to win click here to win click here", "free coins free coins free coins get free coins today"]
OTHER = ["Der alte Mann ging jeden Morgen mit seinem Hund am Fluss entlang und kaufte danach frisches Brot.",
         "La maison au bout de la rue est vide depuis que la famille est partie vivre dans le sud.",
         "El tren de la tarde llega siempre con retraso cuando llueve mucho en las montañas."]

crawl = []                                                  # list of dicts: text and a hidden label
originals = [article() for _ in range(110)]
for t in originals:
    crawl.append({"text": t, "label": "good"})
for t in rng.sample(originals, 25):                         # exact copy, but wrapped in different page furniture
    crawl.append({"text": rng.choice(NAV) + "\n" + t + "\n" + rng.choice(NAV), "label": "copy"})
for t in rng.sample(originals, 25):                         # near copy: one word changed
    w = t.split(); i = rng.randrange(3, len(w) - 3); w[i] = "wooden"
    crawl.append({"text": " ".join(w), "label": "near copy"})
for _ in range(16):
    crawl.append({"text": rng.choice(SPAM) + " " + rng.choice(SPAM), "label": "spam"})
for _ in range(12):
    crawl.append({"text": rng.choice(OTHER) + " " + rng.choice(OTHER), "label": "not English"})
for _ in range(12):
    crawl.append({"text": "".join(rng.choice("#%&@<>=0123456789 xqz{}[]") for _ in range(120)), "label": "garbled"})
crawl[3]["text"] += " Write to mira.example@post.example for details."
crawl[8]["text"] += " Questions go to office@harbor.example or to the town hall."
rest = crawl[1:]; rng.shuffle(rest); crawl = crawl[:1] + rest
print(len(crawl), "documents:", dict(Counter(d["label"] for d in crawl)))
print("\nfirst document:\n", crawl[0]["text"])

# %% [markdown]
# ## 2. Cleaning and language identification
#
# We remove lines that are page furniture. A real cleaner also learns which lines repeat across the pages of one site. Here a short list of patterns is enough.

# %%
BOILER = re.compile(r"(cookies|sign in|subscribe|all rights reserved|\|)", re.I)

def strip_boilerplate(text):
    lines = [l.strip() for l in text.split("\n")]
    return " ".join(l for l in lines if l and not BOILER.search(l))

example = next(d["text"] for d in crawl if d["label"] == "copy")
print("BEFORE\n" + example + "\n\nAFTER\n" + strip_boilerplate(example))

# %% [markdown]
# Language identification by counting very common words. What share of the words are among the most frequent words of English?

# %%
COMMON = set("the of and to a in is it that was on for with as so had be at by not has have this from or an in then".split())

def words(text):
    return re.findall(r"[^\W\d_]+", text.lower())

def english_score(text):
    w = words(text)
    return sum(x in COMMON for x in w) / max(1, len(w))

for label in ["good", "not English", "spam", "garbled"]:
    scores = [english_score(strip_boilerplate(d["text"])) for d in crawl if d["label"] == label]
    print(f"{label:>12}   lowest {min(scores):.2f}   mean {np.mean(scores):.2f}   highest {max(scores):.2f}")

# %% [markdown]
# There is a clear gap between English articles and everything else, so a threshold inside the gap works. Notice that the filter also catches some spam, although nobody asked it to: spam is short of function words. Stages overlap, so the counts at each stage depend on their order.
#
# ## 3. Exact deduplication
#
# We normalize case and spacing, hash the result, and keep the first document for each hash.

# %%
def fingerprint(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()

def exact_dedup(texts):
    """Return the positions of the texts to keep."""
    seen, keep = set(), []
    for i, t in enumerate(texts):
        h = fingerprint(t)
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return keep

raw = [d["text"] for d in crawl]
clean = [strip_boilerplate(t) for t in raw]
print("removed without cleaning first:", len(raw) - len(exact_dedup(raw)))
print("removed after cleaning        :", len(clean) - len(exact_dedup(clean)))
print("hash of 'a cat' :", fingerprint("a cat")[:16], "...")
print("hash of 'a car' :", fingerprint("a car")[:16], "...")

# %% [markdown]
# Without cleaning, copies hide behind different menus. The last two lines show the limit of the method: one letter changes everything, so near copies cannot be found this way.
#
# ## 4. Near-duplicates
#
# ### Shingles and Jaccard similarity
#
# The example from the lesson page first: two four-word sentences that share two of four shingles.

# %%
def shingles(text, n=3):
    w = words(text)
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}

def jaccard(a, b):
    return len(a & b) / len(a | b)

A, B = shingles("the cat sat down", 2), shingles("the cat sat still", 2)
print(sorted(A)); print(sorted(B)); print("Jaccard:", jaccard(A, B))

# %% [markdown]
# ### MinHash from scratch
#
# We need many hash functions that treat all shingles alike. A standard way to get them: turn each shingle into one integer $x$, then use $h_j(x) = (a_j x + b_j) \bmod p$ with random $a_j, b_j$ and a large prime $p$. Each choice of $(a_j, b_j)$ is a different hash function.
#
# The prime is $2^{31} - 1$, so that the products still fit in 64-bit integers.

# %%
P = (1 << 31) - 1
K = 128
hash_rng = np.random.default_rng(0)
a_coef = hash_rng.integers(1, P, size=K, dtype=np.int64)
b_coef = hash_rng.integers(0, P, size=K, dtype=np.int64)

def to_int(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") % P

def signature(sh):
    x = np.array([to_int(s) for s in sh], dtype=np.int64)          # (number of shingles,)
    h = (a_coef[:, None] * x[None, :] + b_coef[:, None]) % P       # (K, number of shingles)
    return h.min(axis=1)                                           # the smallest value for each hash function

sigA, sigB = signature(A), signature(B)
print("signature length:", len(sigA), "   first five of A:", sigA[:5])
print("share of equal minimums:", (sigA == sigB).mean(), "   true Jaccard:", jaccard(A, B))

# %% [markdown]
# Is the estimate good in general? We test it on pairs of sets whose similarity we control, and compare the error with the prediction from the lesson, $\sqrt{J(1-J)/K}$.

# %%
def pair_with_similarity(shared, only, tag):
    common = {f"{tag}-c{i}" for i in range(shared)}
    return common | {f"{tag}-a{i}" for i in range(only)}, common | {f"{tag}-b{i}" for i in range(only)}

true_j, est_j = [], []
for t in range(240):
    shared = (t % 24) * 5
    X, Y = pair_with_similarity(shared, (120 - shared) // 2 + 1, t)
    true_j.append(jaccard(X, Y)); est_j.append((signature(X) == signature(Y)).mean())
true_j, est_j = np.array(true_j), np.array(est_j)
print("measured error (root mean square):", round(float(np.sqrt(np.mean((est_j - true_j) ** 2))), 4))
print("predicted error                  :", round(float(np.sqrt(np.mean(true_j * (1 - true_j) / K))), 4))

fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.scatter(true_j, est_j, s=12, color="#2747D4", alpha=0.6)
g = np.linspace(0, 1, 50); e = 2 * np.sqrt(g * (1 - g) / K)
ax.plot(g, g, color="#B3261E"); ax.fill_between(g, g - e, g + e, color="#B3261E", alpha=0.12, label="two predicted errors")
ax.set_xlabel("true Jaccard similarity"); ax.set_ylabel("MinHash estimate"); ax.set_title(f"MinHash with {K} hash functions"); ax.legend()
plt.show()

# %% [markdown]
# ### Banding: avoid comparing all pairs
#
# With $n$ documents there are $n(n-1)/2$ pairs. Cut each signature into $b$ bands of $r$ numbers. Two documents become a *candidate pair* if at least one whole band is equal. If the similarity is $s$, one band matches with probability $s^r$, so the pair becomes a candidate with probability $1 - (1 - s^r)^b$. That curve is close to a step.

# %%
bands, rows = 32, 4                                          # 32 x 4 = 128
s = np.linspace(0, 1, 200)
fig, ax = plt.subplots(figsize=(5.4, 3.2))
for b, r in [(32, 4), (16, 8), (8, 16)]:
    ax.plot(s, 1 - (1 - s ** r) ** b, label=f"{b} bands of {r}")
ax.set_xlabel("true similarity"); ax.set_ylabel("chance of being compared"); ax.legend(); ax.set_title("Banding acts like a similarity threshold")
plt.show()

# %%
def near_dedup(texts, threshold=0.6, n=3):
    """Keep the first document of every group of near copies. Returns kept positions and the number of comparisons."""
    sigs = [signature(shingles(t, n)) for t in texts]
    buckets, keep, compared = defaultdict(list), [], 0
    for i, sig in enumerate(sigs):
        keys = [(b, sig[b * rows:(b + 1) * rows].tobytes()) for b in range(bands)]
        candidates = {j for k in keys for j in buckets[k]}
        compared += len(candidates)
        if any((sig == sigs[j]).mean() >= threshold for j in candidates):
            continue                                         # near copy of something already kept
        keep.append(i)
        for k in keys:
            buckets[k].append(i)
    return keep, compared

unique = [clean[i] for i in exact_dedup(clean)]
kept, compared = near_dedup(unique)
n = len(unique)
print(f"{n} documents, {n - len(kept)} near copies removed")
print(f"pairs compared: {compared} in place of {n * (n - 1) // 2}")

# %% [markdown]
# Our articles come from templates, so many pairs share a few shingles. On varied text the saving is much larger, and it grows with the size of the corpus.
#
# ## 5. Quality filters
#
# First the rules: enough words, mostly letters, not too repetitive.

# %%
def rule_problem(text):
    w = words(text)
    letters = sum(c.isalpha() or c in " .,'" for c in text) / max(1, len(text))
    if len(w) < 8:                      return "too short"
    if letters < 0.85:                  return "too many symbols"
    if len(set(w)) / len(w) < 0.5:      return "repetitive"
    return None

for label in ["good", "spam", "garbled", "not English"]:
    docs = [strip_boilerplate(d["text"]) for d in crawl if d["label"] == label]
    print(f"{label:>12}  {dict(Counter(rule_problem(t) for t in docs))}")

# %% [markdown]
# `None` means the document passed. The rules catch the garbled text and most of the spam. Some spam slips past the 0.5 limit on repetition, and lowering the bar would start to cost good documents. Foreign-language text passes, which is right: that is the job of the language filter.
#
# Now a model-based filter. We fit a small character model on 30 trusted documents and compute the perplexity of every document under it. It is a trigram model, a longer cousin of the bigram model from week 12: it predicts each character from the two before it, with add-one smoothing.

# %%
def fit_char_model(texts):
    counts, context = Counter(), Counter()
    for t in texts:
        t = "  " + t.lower()
        for i in range(2, len(t)):
            counts[t[i - 2:i + 1]] += 1; context[t[i - 2:i]] += 1
    return counts, context

def perplexity(text, model, V=60):
    counts, context = model
    t = "  " + text.lower()
    nll = [-math.log((counts[t[i - 2:i + 1]] + 1) / (context[t[i - 2:i]] + V)) for i in range(2, len(t))]
    return math.exp(sum(nll) / len(nll))

trusted = originals[:30]
char_model = fit_char_model(trusted)
groups = {lab: [perplexity(strip_boilerplate(d["text"]), char_model) for d in crawl if d["label"] == lab and d["text"] not in trusted]
          for lab in ["good", "near copy", "spam", "not English", "garbled"]}
fig, ax = plt.subplots(figsize=(6.4, 3))
for y, (lab, vals) in enumerate(groups.items()):
    ax.scatter(vals, [y] * len(vals), s=14, alpha=0.6)
ax.set_yticks(range(len(groups))); ax.set_yticklabels(groups); ax.set_xscale("log"); ax.set_xlabel("perplexity (log scale)"); ax.set_title("One number separates most of the junk")
plt.show()
print({k: round(float(np.mean(v)), 1) for k, v in groups.items()})

# %% [markdown]
# Articles score low and garbled text scores high. The model cannot tell a near copy from an original, because both are good English. Each filter sees one kind of problem.
#
# Be careful with the conclusion. "High perplexity" means "unlike the 30 trusted documents". A poem would score high as well.
#
# ## 6. Personal data
#
# Email addresses have a regular shape, so a pattern can find them. We replace them by a placeholder, so that the sentence keeps its structure.

# %%
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]*\w")

def redact(text):
    return EMAIL.sub("<EMAIL>", text)

for t in clean:
    if EMAIL.search(t):
        print(redact(t)[-90:])

# %% [markdown]
# ## The whole pipeline
#
# Now the stages in order, with a count after each one and the hidden labels of what was removed.

# %%
def run_pipeline(crawl):
    docs = [dict(d, text=strip_boilerplate(d["text"])) for d in crawl]
    log = [("crawled", len(docs), {})]
    def keep_only(name, positions):
        nonlocal docs
        pos = set(positions)
        gone = Counter(d["label"] for i, d in enumerate(docs) if i not in pos)
        docs = [d for i, d in enumerate(docs) if i in pos]
        log.append((name, len(docs), dict(gone)))
    keep_only("language", [i for i, d in enumerate(docs) if english_score(d["text"]) > 0.12])
    keep_only("rules", [i for i, d in enumerate(docs) if rule_problem(d["text"]) is None])
    keep_only("perplexity", [i for i, d in enumerate(docs) if perplexity(d["text"], char_model) < 25])
    keep_only("exact dedup", exact_dedup([d["text"] for d in docs]))
    keep_only("near dedup", near_dedup([d["text"] for d in docs])[0])
    for d in docs:
        d["text"] = redact(d["text"])
    return docs, log

corpus, log = run_pipeline(crawl)
for name, n_left, gone in log:
    print(f"{name:>12}  {n_left:4d} left   removed: {gone}")

# %% [markdown]
# The perplexity stage removed nothing here, because the two stages before it had already caught everything it would have caught. On a real crawl the filters overlap less.
#
# A document labeled "good" may be removed when its copy happened to come earlier in the crawl. That is fine: one version of the text survives. Check that claim, and look at the survivors that should not be there.

# %%
kept_sh = [shingles(d["text"]) for d in corpus]
lost = [t for t in originals if max(jaccard(shingles(redact(t)), s) for s in kept_sh) < 0.5]
print("articles with no surviving version:", len(lost))
print("labels of the survivors:", dict(Counter(d["label"] for d in corpus)))

# %% [markdown]
# ## 7. Measure the leakage
#
# The claim on the lesson page: duplicates that end up on both sides of the split make validation loss too low. We test it with the same small character model. Both runs train on articles and validate on 30 documents. In the leaky run, the split is made *before* removing copies.

# %%
def split_and_score(texts, seed):
    r = random.Random(seed); t = texts[:]; r.shuffle(t)
    val, train = t[:30], t[30:]
    model = fit_char_model(train)
    twins = sum(max(jaccard(shingles(v), shingles(x)) for x in train) > 0.6 for v in val)
    return np.mean([math.log(perplexity(v, model)) for v in val]), twins

with_copies = [strip_boilerplate(d["text"]) for d in crawl if d["label"] in ("good", "copy", "near copy")]
without = [with_copies[i] for i in exact_dedup(with_copies)]
without = [without[i] for i in near_dedup(without)[0]]
extra = random.Random(1).sample(without, 50)
with_copies = without + extra                                # same distinct texts, 50 of them twice
leaky = [split_and_score(with_copies, s) for s in range(8)]
fair = [split_and_score(without, s) for s in range(8)]
print(f"leaky split: validation loss {np.mean([x for x, _ in leaky]):.3f}   documents with a twin in training: {np.mean([t for _, t in leaky]):.1f} of 30")
print(f"fair split : validation loss {np.mean([x for x, _ in fair]):.3f}   documents with a twin in training: {np.mean([t for _, t in fair]):.1f} of 30")

# %% [markdown]
# The leaky loss is lower although the model is no better: both runs learned from the same distinct texts. A trigram counter memorizes little. A transformer with millions of parameters memorizes far more, and the gap grows with it.
#
# ## 8. Tokens in a compact array
#
# To keep this notebook self-contained we use bytes as tokens (ids 0 to 255, week 13) and add one special id, 256, for "end of text". Id 256 does not fit in 8 bits, so we need 16.

# %%
EOT = 256
stream = []
for d in corpus:
    stream.extend(d["text"].encode("utf-8")); stream.append(EOT)
data = np.array(stream, dtype=np.uint16)
print("tokens:", len(data), "  bytes in memory:", data.nbytes, "  as int64 it would be", data.astype(np.int64).nbytes)
print("documents:", len(corpus), "  end-of-text tokens:", int((data == EOT).sum()))
print("largest value a uint16 can hold:", np.iinfo(np.uint16).max, "   GPT-2 vocabulary: 50257")

# %% [markdown]
# Cut the stream into shards of equal size, turn each into raw bytes as if writing a file, and read them back.

# %%
SHARD = 4096
shards = [data[i:i + SHARD].tobytes() for i in range(0, len(data), SHARD)]
back = np.concatenate([np.frombuffer(b, dtype=np.uint16) for b in shards])
print(len(shards), "shards of", [len(b) for b in shards][:4], "... bytes; round trip exact:", np.array_equal(back, data))

# %% [markdown]
# ### Windows and strides
#
# A window needs $T + 1$ tokens, so the number of windows with stride $s$ from $N$ tokens is $\lfloor (N - T - 1)/s \rfloor + 1$.

# %%
def windows(data, T, stride):
    starts = np.arange(0, len(data) - T, stride)
    x = np.stack([data[i:i + T] for i in starts]); y = np.stack([data[i + 1:i + T + 1] for i in starts])
    return x, y

tiny = np.arange(11)
for stride in [4, 2]:
    x, y = windows(tiny, 4, stride)
    print(f"stride {stride}: {len(x)} windows\n x =", x.tolist(), "\n y =", y.tolist())

# %% [markdown]
# For training we draw random starts. Check the shift: `y` must be `x` moved by one.

# %%
def get_batch(data, batch, T, rng):
    starts = rng.integers(0, len(data) - T, size=batch)
    x = np.stack([data[i:i + T] for i in starts]).astype(np.int64)
    y = np.stack([data[i + 1:i + T + 1] for i in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)

batch_rng = np.random.default_rng(0)
x, y = get_batch(data, 4, 48, batch_rng)
print(x.shape, y.shape, "  shifted by one:", bool((x[:, 1:] == y[:, :-1]).all()))
show = lambda ids: bytes(i for i in ids if i < 256).decode("utf-8", "replace")
print("x[0]:", repr(show(x[0].tolist()))); print("y[0]:", repr(show(y[0].tolist())))

# %% [markdown]
# ## 9. Who waits for whom?
#
# We measure tokens per second for three things: a loader that reads the ready-made array, a loader that tokenizes raw text on the fly (we make it do honest work: a regular-expression split and a dictionary lookup for each word), and a small transformer doing real training steps. Timings depend on your machine and vary from run to run.

# %%
def rate(fn, tokens_per_call, seconds=0.6):
    fn(); n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn(); n += 1
    return n * tokens_per_call / (time.perf_counter() - t0)

B, T = 16, 64
text = " ".join(d["text"] for d in corpus)
vocab = {w: i for i, w in enumerate(sorted(set(re.findall(r"\w+|\W", text))))}

def slow_loader():
    out = []
    for _ in range(B):
        i = random.randrange(len(text) - 800)
        ids = [vocab.get(w, 0) for w in re.findall(r"\w+|\W", text[i:i + 800])]
        out.append(ids[:T + 1])
    return torch.tensor(out)

class TinyLM(nn.Module):
    def __init__(self, V=257, d=128):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks, self.out = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False), nn.Linear(d, V)
        self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))
    def forward(self, x):
        return self.out(self.blocks(self.tok(x) + self.pos(torch.arange(x.shape[1])), mask=self.mask))

model = TinyLM(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3); losses = []
def train_step():
    x, y = get_batch(data, B, T, batch_rng)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())

fast = rate(lambda: get_batch(data, B, T, batch_rng), B * T)
slow = rate(slow_loader, B * T)
used = rate(train_step, B * T, seconds=4)
for name, v in [("array loader", fast), ("tokenize on the fly", slow), ("training steps", used)]:
    print(f"{name:>20}: {v:12,.0f} tokens per second")

# %% [markdown]
# On a laptop processor the model is the slow part, so either loader keeps up. A data-center GPU changes the balance. Suppose it trains 1,000 times faster than this laptop model. The table applies the utilization formula from the lesson.

# %%
gpu = 1000 * used
for name, L in [("array loader", fast), ("tokenize on the fly", slow)]:
    need = gpu / L
    print(f"{name:>20}: one worker keeps the GPU busy {100 * min(1, L / gpu):6.2f}% of the time; workers needed: {math.ceil(need)}")
print("\nThe tiny model did learn from our batches: loss", round(losses[0], 2), "->", round(np.mean(losses[-10:]), 2))

# %% [markdown]
# ## On your own machine
#
# With real files, tokenize once, write the ids to disk and map the file into memory, so that only the windows you touch are read. This block is not executed here.
#
# ```python
# import numpy as np
#
# # once, offline
# np.array(token_ids, dtype=np.uint16).tofile("shard_000.bin")
#
# # during training
# data = np.memmap("shard_000.bin", dtype=np.uint16, mode="r")   # nothing is loaded yet
# x, y = get_batch(data, batch=64, T=1024, rng=rng)              # reads only these windows
# x = x.pin_memory().to("cuda", non_blocking=True)               # copy while the GPU works
# y = y.pin_memory().to("cuda", non_blocking=True)
# ```
#
# ## Recap
#
# - Clean first, then hash: copies hide behind different page furniture.
# - MinHash turns any document into a short signature whose agreement rate estimates Jaccard similarity, with error $\sqrt{J(1-J)/K}$.
# - Every filter sees one kind of problem and makes its own kind of mistake.
# - Duplicates across a split lower the validation loss without improving the model.
# - Ready-made integers load far faster than text can be tokenized.
#
# Next: open the practice notebook and write these pieces yourself.
