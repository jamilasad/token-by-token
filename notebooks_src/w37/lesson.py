# %% [markdown]
# # Week 37 · Embeddings and semantic search
#
# This notebook trains a small sentence encoder, searches with it, makes the search faster, and measures how good the results are.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When you are surprised, stop and work out why.
#
# **What we build**
#
# 1. A small world of requests and documents that say the same thing in different words
# 2. Pooling: from word vectors to one vector per text
# 3. Contrastive training with in-batch negatives
# 4. Cosine, dot product and distance
# 5. Exact search, and three metrics for judging a ranking
# 6. Clustered (inverted-file) search, with recall against speed
# 7. Greedy search on a graph, the idea inside HNSW
# 8. A second stage that rereads the best candidates

# %%
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. Same meaning, other words
#
# A request is defined by four choices: an action, an object, a city to leave from and a city to go to. Every action and object can be worded in three ways. Requests and documents pick their wordings independently, so a matching pair may share no word except the cities.

# %%
ACTIONS = [["send", "ship", "post"], ["cancel", "stop", "abort"], ["track", "trace", "locate"], ["insure", "cover", "protect"], ["delay", "postpone", "hold"]]
OBJECTS = [["parcel", "package", "box"], ["letter", "envelope", "note"], ["bike", "bicycle", "cycle"], ["piano", "keyboard", "instrument"], ["sofa", "couch", "settee"], ["wine", "bottles", "crate"]]
CITIES = ["paris", "rome", "oslo", "cairo", "lima", "delhi", "tokyo", "quito"]

meanings = [(a, o, x, y) for a in range(5) for o in range(6) for x in range(8) for y in range(8) if x != y]
rng = np.random.default_rng(0)
rng.shuffle(meanings)
meanings = [tuple(int(v) for v in m) for m in meanings]
train_meanings, test_meanings = meanings[:1200], meanings[1200:]

def word_request(m, rng):
    a, o, x, y = m
    return f"how can i {rng.choice(ACTIONS[a])} my {rng.choice(OBJECTS[o])} from {CITIES[x]} to {CITIES[y]}"

def word_document(m, rng):
    a, o, x, y = m
    return f"guide : {rng.choice(ACTIONS[a])} one {rng.choice(OBJECTS[o])} going from {CITIES[x]} to {CITIES[y]}"

print(len(meanings), "meanings,", len(test_meanings), "of them kept for testing")
for m in test_meanings[:3]:
    print(f"  {word_request(m, rng):<55} | {word_document(m, rng)}")

# %% [markdown]
# Two things to notice. Matching by shared words will be misled by the synonyms. And there is a trap: "from rome to oslo" and "from oslo to rome" use the same words and mean different things. We come back to it in part 8.
#
# ## 2. From words to one vector
#
# A model gives one vector per token. For search we want one vector per *text*. Reducing many to one is called **pooling**. The usual choices are the mean over all real tokens, the vector of a special token placed in the text for this purpose, and the vector of the last token.

# %%
def pool(H, real, how):
    """H: (batch, tokens, d) token vectors. real: (batch, tokens), 1 for real tokens and 0 for padding."""
    if how == "mean":
        return (H * real[..., None]).sum(1) / real.sum(1, keepdim=True)
    if how == "first":                                        # a special token at the front, as in BERT
        return H[:, 0]
    if how == "last":                                         # natural for left-to-right models
        return H[torch.arange(len(H)), real.sum(1).long() - 1]

H = torch.tensor([[[1.0, 0.0], [3.0, 2.0], [9.0, 9.0]]])      # three tokens, the third one is padding
real = torch.tensor([[1.0, 1.0, 0.0]])
for how in ["mean", "first", "last"]:
    print(f"{how:>5}: {pool(H, real, how)[0].tolist()}")
print("mean without the padding mask (a common bug):", H.mean(1)[0].round(decimals=2).tolist())

# %% [markdown]
# In a transformer the token vectors have already exchanged information through attention, so each choice can carry the whole text. Our encoder is much simpler: a table of word vectors, their mean, and one linear layer. That is enough to learn synonyms.

# %%
vocab = sorted({w for a in ACTIONS + OBJECTS for w in a} | set(CITIES) | set("how can i my from to guide : one going".split()))
word_id = {w: i + 1 for i, w in enumerate(vocab)}             # 0 is padding

def to_ids(texts):
    rows = [[word_id[w] for w in t.split()] for t in texts]
    n = max(map(len, rows))
    return torch.tensor([r + [0] * (n - len(r)) for r in rows])

class Encoder(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.words, self.out = nn.Embedding(len(vocab) + 1, d), nn.Linear(d, d)
    def forward(self, ids):
        pooled = pool(self.words(ids), (ids > 0).float(), "mean")
        return F.normalize(self.out(pooled), dim=-1)          # length 1

torch.manual_seed(0)
encoder = Encoder()
print("one text ->", tuple(encoder(to_ids(["how can i send my parcel from paris to rome"])).shape))

# %% [markdown]
# ## 3. Contrastive training
#
# Take a batch of $N$ matching pairs. Request $i$ should be close to document $i$ and far from the other $N - 1$ documents, which serve as **in-batch negatives**. Compute all $N \times N$ similarities, divide by a temperature $\tau$, and treat each row as a classification problem: which document belongs to this request?
#
# $$L = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(q_i \cdot d_i / \tau)}{\sum_{j=1}^{N} \exp(q_i \cdot d_j / \tau)}$$
#
# This is the **InfoNCE** loss. It is the cross-entropy you know from week 5, with the diagonal as the right answers.

# %%
def info_nce(q, d, temperature):
    sims = q @ d.T / temperature                              # (N, N)
    right = torch.arange(len(q))                              # request i belongs to document i
    return (F.cross_entropy(sims, right) + F.cross_entropy(sims.T, right)) / 2

def batch_of_pairs(meanings, size, rng):
    chosen = [meanings[i] for i in rng.choice(len(meanings), size, replace=False)]
    return to_ids([word_request(m, rng) for m in chosen]), to_ids([word_document(m, rng) for m in chosen])

rng = np.random.default_rng(1)
opt = torch.optim.Adam(encoder.parameters(), lr=1e-2)
print("guessing among 64 documents gives a loss of ln(64) =", round(math.log(64), 3))

def word_vectors(model):
    """What each word contributes to the text vector: its embedding after the linear layer."""
    with torch.no_grad():
        return F.normalize(model.words.weight @ model.out.weight.T, dim=-1)

before = word_vectors(encoder)
for step in range(401):
    q_ids, d_ids = batch_of_pairs(train_meanings, 64, rng)
    loss = info_nce(encoder(q_ids), encoder(d_ids), temperature=0.1)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}   loss {loss.item():.3f}")

# %% [markdown]
# Nobody told the model that "parcel" and "package" are synonyms. It only saw which texts belong together. Look at what happened to the word vectors:

# %%
def word_similarity(a, b, table):
    return (table[word_id[a]] @ table[word_id[b]]).item()

after = word_vectors(encoder)
for a, b in [("parcel", "package"), ("sofa", "couch"), ("cancel", "abort"), ("parcel", "sofa"), ("cancel", "track")]:
    print(f"{a:>7} / {b:<8} before {word_similarity(a, b, before):+.2f}   after {word_similarity(a, b, after):+.2f}")

# %% [markdown]
# Pulling pairs together made synonyms similar, and pushing the others apart kept different meanings distinct. Without the second force, the cheapest solution would be to give every text the same vector.
#
# ## 4. Cosine, dot product, distance
#
# Three ways to compare two vectors. When all vectors have length 1, they agree, because $\lVert a - b \rVert^2 = 2 - 2\,(a \cdot b)$.

# %%
rng_np = np.random.default_rng(6)
query, items = rng_np.normal(size=8), rng_np.normal(size=(6, 8)) * rng_np.uniform(0.3, 3, (6, 1))
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
rank = lambda scores: np.argsort(-scores).tolist()

print("raw vectors       dot", rank(items @ query), "  cosine", rank(unit(items) @ unit(query)), "  distance", rank(-np.linalg.norm(items - query, axis=1)))
u, v = unit(items), unit(query)
print("after normalizing dot", rank(u @ v), "  cosine", rank(unit(u) @ unit(v)), "  distance", rank(-np.linalg.norm(u - v, axis=1)))

# %% [markdown]
# With raw vectors, long ones win the dot product whatever their direction. Use the measure that the encoder was trained with. If in doubt, normalize, and the question goes away.
#
# ## 5. Search, and how to judge it
#
# The corpus: one document for every meaning, including those never seen in training. The queries: new requests about the *test* meanings.

# %%
rng = np.random.default_rng(3)
corpus = [word_document(m, rng) for m in meanings]
query_ids = rng.choice(len(test_meanings), 300, replace=False)
queries = [word_request(test_meanings[i], rng) for i in query_ids]
answers = np.array([1200 + i for i in query_ids])             # position of the right document in the corpus

with torch.no_grad():
    D, Q = encoder(to_ids(corpus)).numpy(), encoder(to_ids(queries)).numpy()
    torch.manual_seed(0)
    fresh = Encoder()
    D0, Q0 = fresh(to_ids(corpus)).numpy(), fresh(to_ids(queries)).numpy()

def exact_search(q, D, k):
    """Compare with every document. For one query that is len(D) dot products."""
    scores = D @ q
    top = np.argpartition(-scores, k - 1)[:k]                 # the k best, unsorted
    return top[np.argsort(-scores[top])]

best = exact_search(Q[0], D, 3)
print("query:", queries[0])
for i in best:
    print(f"   {D[i] @ Q[0]:.3f}  {corpus[i]}" + ("   <- the right one" if i == answers[0] else ""))

# %% [markdown]
# To compare systems we need numbers. Three metrics are in common use.
#
# - **Recall@k**: what share of the relevant documents is among the first $k$?
# - **Mean reciprocal rank (MRR)**: 1 divided by the position of the first relevant document, averaged over queries.
# - **nDCG@k**: every relevant document earns credit that shrinks with its position ($1 / \log_2(\text{position} + 1)$), divided by the credit of the best possible order. It also handles degrees of relevance.

# %%
def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)

def reciprocal_rank(ranked, relevant):
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1 / position
    return 0.0

def ndcg_at_k(ranked, grades, k):
    """grades: dictionary from item to its degree of relevance (missing means 0)."""
    credit = lambda gs: sum(g / math.log2(i + 2) for i, g in enumerate(gs))      # i = 0 is position 1
    ideal = credit(sorted(grades.values(), reverse=True)[:k])
    return credit([grades.get(item, 0) for item in ranked[:k]]) / ideal

ranked = ["d3", "d7", "d1", "d9"]
print("recall@2:", recall_at_k(ranked, {"d7", "d9"}, 2), "  reciprocal rank:", reciprocal_rank(ranked, {"d7", "d9"}),
      "  nDCG@4:", round(ndcg_at_k(ranked, {"d7": 1, "d9": 1}, 4), 3))

# %%
def shared_words(q, corpus):
    words = set(q.split())
    return np.array([len(words & set(d.split())) for d in corpus], dtype=float)

def evaluate(rankings):
    r1, r5 = [np.mean([recall_at_k(r, {a}, k) for r, a in zip(rankings, answers)]) for k in (1, 5)]
    mrr = np.mean([reciprocal_rank(r, {a}) for r, a in zip(rankings, answers)])
    ndcg = np.mean([ndcg_at_k(r, {a: 1}, 10) for r, a in zip(rankings, answers)])
    return f"recall@1 {r1:.2f}   recall@5 {r5:.2f}   MRR {mrr:.2f}   nDCG@10 {ndcg:.2f}"

tie = np.random.default_rng(0).random(len(corpus)) * 1e-3      # break ties at random
print("shared words     :", evaluate([list(np.argsort(-(shared_words(q, corpus) + tie))[:20]) for q in queries]))
print("untrained encoder:", evaluate([list(exact_search(q, D0, 20)) for q in Q0]))
print("trained encoder  :", evaluate([list(exact_search(q, D, 20)) for q in Q]))

# %% [markdown]
# Training made the difference: the encoder finds documents with other wordings, for combinations it never saw. But recall@1 is stuck near one half while recall@5 is nearly perfect. The right document is almost always there and often not in first place. Remember this until part 8.
#
# ## 6. Faster search with clusters
#
# Exact search compares the query with every vector. For a few thousand that is instant. For hundreds of millions it is not. An **inverted file** index groups the vectors into clusters beforehand, and at query time looks only into the few clusters whose centers are closest to the query. How many it opens is the **probe count**.
#
# We switch to a larger synthetic collection, 20,000 vectors in 32 dimensions with a loose cluster structure.

# %%
rng = np.random.default_rng(4)
centers = rng.normal(size=(300, 32))
V = unit(centers[rng.integers(0, 300, 20000)] + 1.0 * rng.normal(size=(20000, 32))).astype(np.float32)
test_q = unit(centers[rng.integers(0, 300, 200)] + 1.0 * rng.normal(size=(200, 32))).astype(np.float32)

def kmeans(X, k, rounds, rng):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(rounds):
        nearest = (X @ C.T).argmax(1)                         # assign every vector to its closest center
        for j in range(k):
            members = X[nearest == j]
            if len(members):
                C[j] = members.mean(0)                        # move the center to the middle of its members
        C = unit(C)
    return C, (X @ C.T).argmax(1)

C, cluster_of = kmeans(V, 128, 10, rng)
lists = [np.flatnonzero(cluster_of == j) for j in range(128)]  # the "inverted file": cluster -> its members
print("clusters:", len(lists), "  sizes from", min(map(len, lists)), "to", max(map(len, lists)))

def clustered_search(q, k, probes):
    opened = np.argsort(-(C @ q))[:probes]
    candidates = np.concatenate([lists[j] for j in opened])
    order = np.argsort(-(V[candidates] @ q))[:k]
    return candidates[order], len(candidates) + len(C)         # results, and how many vectors were compared

truth = [set(exact_search(q, V, 10)) for q in test_q]
probe_counts, recalls, work = [1, 2, 4, 8, 16, 32, 64, 128], [], []
for p in probe_counts:
    found = [clustered_search(q, 10, p) for q in test_q]
    recalls.append(np.mean([len(t & set(f)) / 10 for t, (f, _) in zip(truth, found)]))
    work.append(np.mean([n for _, n in found]) / len(V))
    print(f"probes {p:3d}   recall@10 {recalls[-1]:.3f}   vectors compared {work[-1]:6.1%}")

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(np.array(work) * 100, recalls, "o-", color="#2747D4")
for p, x, y in zip(probe_counts, work, recalls):
    ax.annotate(p, (x * 100, y), textcoords="offset points", xytext=(5, -12), fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("percent of the collection compared"); ax.set_ylabel("recall@10 against exact search")
ax.set_title("Clustered search (labels: probe count)")
plt.show()

# %% [markdown]
# Here "recall" compares the fast search with the exact one. It says nothing about whether the encoder is any good. Keep the two uses of the word apart.
#
# A few probes find most of the neighbors for a small part of the work. The misses are neighbors that sit just across the border of a cluster that was not opened. Opening all clusters is exact search again, with overhead.
#
# ## 7. Walking on a graph
#
# The other popular idea: connect every vector to some of its nearest neighbors. To search, stand on some vector, look at its neighbors, and step to whichever is closest to the query. Stop when no neighbor is closer. Keeping a list of the best few candidates in place of a single one makes the walk less likely to get stuck.

# %%
G = V[:4000]
sims = G @ G.T
np.fill_diagonal(sims, -1)
near = np.argpartition(-sims, 12, axis=1)[:, :12]             # 12 nearest neighbors each
rng = np.random.default_rng(5)
links = [set(row) | set(rng.integers(0, 4000, 4)) for row in near]           # plus 4 random long-distance links
for i in range(4000):                                        # make the links go both ways
    for j in list(links[i]):
        links[j].add(i)

def graph_search(q, k, keep, start=0):
    """Best-first search. `keep` is how many candidates we remember."""
    seen, best = {start}, [(float(G[start] @ q), start)]
    expanded = set()
    while True:
        todo = [(s, i) for s, i in best if i not in expanded]
        if not todo:
            return [i for _, i in best[:k]], len(seen)
        _, i = max(todo)
        expanded.add(i)
        new = [j for j in links[i] if j not in seen]
        seen.update(new)
        best = sorted(best + [(float(s), j) for s, j in zip(G[new] @ q, new)], reverse=True)[:keep]

truth_g = [set(exact_search(q, G, 10)) for q in test_q[:100]]
for keep in [10, 20, 50, 100]:
    out = [graph_search(q, 10, keep) for q in test_q[:100]]
    print(f"keep {keep:3d}   recall@10 {np.mean([len(t & set(f)) / 10 for t, (f, _) in zip(truth_g, out)]):.3f}   vectors compared {np.mean([n for _, n in out]) / 4000:.1%}")

# %% [markdown]
# **HNSW** adds a hierarchy: a sparse top layer with a few vectors and long links, denser layers underneath, and all vectors at the bottom. The walk starts on top, covers the distance in a few long steps, and moves down a layer when it gets no closer. Our random long-distance links play that role in a cruder way.
#
# ## 8. A second look at the best candidates
#
# Now back to recall@1. What does the encoder confuse?

# %%
wrong = next(i for i in range(300) if exact_search(Q[i], D, 1)[0] != answers[i])
print("query       :", queries[wrong])
for i in exact_search(Q[wrong], D, 2):
    print(f"   {D[i] @ Q[wrong]:.4f}  {corpus[i]}" + ("   <- the right one" if i == answers[wrong] else ""))

# %% [markdown]
# The two cities are swapped. A mean of word vectors does not change when words change places, so our encoder *cannot* tell the two directions apart. A transformer encoder sees word order and would do better here, but the general problem remains: a **bi-encoder** must compress a text into one vector before it knows the question, and details get lost.
#
# A **cross-encoder** reads query and document *together* and outputs one score. It can compare word by word. It is also slow, since nothing can be computed in advance: every pair needs its own pass. So we use it only on the short list that the fast search returns. That is called **reranking**.
#
# Our stand-in for a cross-encoder is a hand-written scorer. It matches every query word with the most similar document word (using the learned word vectors) and then checks whether the matches come in the same order.

# %%
W = word_vectors(encoder).numpy()
content = {w for group in ACTIONS + OBJECTS for w in group} | set(CITIES)

def pair_score(query, document):
    q = [w for w in query.split() if w in content]
    d = [w for w in document.split() if w in content]
    S = np.array([[W[word_id[a]] @ W[word_id[b]] for b in d] for a in q])        # every word against every word
    partner = S.argmax(1)
    in_order = np.mean(np.diff(partner) > 0)                                     # 1.0 if the matches run left to right
    return S.max(1).mean() + in_order

t0 = time.perf_counter()
first_stage = [list(exact_search(q, D, 20)) for q in Q]
t1 = time.perf_counter()
reranked = [sorted(r, key=lambda i: -pair_score(q, corpus[i])) for q, r in zip(queries, first_stage)]
t2 = time.perf_counter()
print("bi-encoder alone     :", evaluate(first_stage))
print("with the second stage:", evaluate(reranked))
print(f"time per query: first stage {(t1 - t0) / 300 * 1000:.2f} ms for {len(corpus)} documents, second stage {(t2 - t1) / 300 * 1000:.2f} ms for 20")

# %% [markdown]
# The second stage repairs the order. (A perfect score is a sign of a toy world. Expect a solid improvement with real data, and not perfection.) Look at the times too: scoring 20 pairs one by one takes longer than comparing against the whole corpus of vectors. Note what reranking cannot do. If the right document is not in the short list, it is lost, so the first stage is judged by recall@k at the size of the list, and the second stage by the order.
#
# ## Recap
#
# - Pooling turns token vectors into one vector per text. Mask the padding.
# - Contrastive training pulls matching pairs together and uses the rest of the batch as negatives.
# - On vectors of length 1, cosine, dot product and distance give the same ranking.
# - Exact search costs one comparison per document. Clusters and graphs skip most of them and miss a few neighbors.
# - Recall@k asks whether it was found, MRR how soon the first hit comes, nDCG how good the order is.
# - Retrieve with a bi-encoder, then rerank the short list with a model that reads both texts.
#
# ## On your own machine
#
# With real components, the encoder is a pretrained model and the index comes from a library or a database. The pattern, with invented names:
#
# ```python
# encoder = load_text_encoder("some-embedding-model")
# vectors = encoder.encode(documents, kind="document", normalize=True)
#
# index = VectorIndex(dim=vectors.shape[1], method="hnsw", links_per_node=16)
# index.add(vectors)
#
# def search(question, k=5):
#     candidates = index.search(encoder.encode([question], kind="query", normalize=True)[0], k=50)
#     reranker_scores = reranker.score([(question, documents[i]) for i in candidates])
#     return [documents[i] for _, i in sorted(zip(reranker_scores, candidates), reverse=True)[:k]]
# ```
#
# Two things to check in the documentation of the encoder: whether queries and documents need different prefixes, and how many tokens it reads before it cuts the text off. And store the name and version of the encoder with the index. Vectors of different encoders cannot be compared.
#
# Next: the practice notebook.
