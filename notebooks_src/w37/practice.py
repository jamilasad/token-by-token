# %% [markdown]
# # Week 37 · Practice: embeddings and semantic search
#
# Seven exercises: pooling, the contrastive loss, exact search, two faster searches and the metrics that judge them.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import math
import numpy as np
import torch
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Mean pooling that ignores padding
#
# `H` has shape `(batch, tokens, d)` and `real` has shape `(batch, tokens)` with 1 for real tokens and 0 for padding. Return the mean of the **real** token vectors of each text, scaled to length 1. The result has shape `(batch, d)`.
#
# <details><summary>Hint</summary>
#
# Multiply by `real[..., None]` before summing over the tokens, and divide by the number of real tokens, not by the length of the row.
#
# </details>

# %%
def mean_pool(H, real):
    ### BEGIN SOLUTION
    summed = (H * real[..., None]).sum(axis=1)
    mean = summed / real.sum(axis=1, keepdims=True)
    return mean / np.linalg.norm(mean, axis=1, keepdims=True)
    ### END SOLUTION

# %%
H = np.array([[[3.0, 0.0], [3.0, 8.0], [50.0, -50.0]], [[0.0, 2.0], [0.0, 4.0], [0.0, 6.0]]])
real = np.array([[1, 1, 0], [1, 1, 1]])
z = mean_pool(H, real)
assert z.shape == (2, 2), f"expected one vector per text, got shape {z.shape}"
assert np.allclose(z[0], [0.6, 0.8]), f"text 0 should be (3, 4) scaled to length 1, got {z[0]}: is the padding vector leaking in?"
assert np.allclose(np.linalg.norm(z, axis=1), 1), "every output should have length 1"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · The InfoNCE loss
#
# `Q` and `D` hold `N` vectors of length 1 each, and row `i` of `Q` belongs to row `i` of `D`. Compute the loss from requests to documents:
#
# $$L = -\frac{1}{N} \sum_i \log \frac{\exp(q_i \cdot d_i / \tau)}{\sum_j \exp(q_i \cdot d_j / \tau)}$$
#
# Subtract the largest value in each row before calling `np.exp`, so that a small temperature does not cause an overflow. The lesson's `info_nce` is different: it uses PyTorch and reads the table in both directions. Here, use NumPy and only the direction in the formula.

# %%
def info_nce(Q, D, tau):
    ### BEGIN SOLUTION
    s = Q @ D.T / tau
    s = s - s.max(axis=1, keepdims=True)
    log_p = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    return -np.mean(np.diag(log_p))
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
Q, D = unit(rng.normal(size=(16, 8))), unit(rng.normal(size=(16, 8)))
ref = F.cross_entropy(torch.tensor(Q @ D.T / 0.1), torch.arange(16)).item()
assert np.isclose(info_nce(Q, D, 0.1), ref), f"PyTorch gives {ref:.4f}, you give {info_nce(Q, D, 0.1):.4f}"
same = np.tile(unit(np.ones(8)), (16, 1))
assert np.isclose(info_nce(same, same, 0.1), math.log(16)), "if all vectors are equal the loss should be ln(16): pure guessing"
assert np.isfinite(info_nce(Q, D, 0.0005)), "overflow at a small temperature: subtract the row maximum first"
print("✓ Exercise 2   collapsed embeddings give ln(N) =", round(math.log(16), 3))

# %% [markdown]
# ## Exercise 3 · Exact search
#
# Write `top_k(q, D, k)`, which returns the indices of the `k` rows of `D` with the highest **cosine similarity** to `q`, best first. The vectors are *not* normalized for you.

# %%
def top_k(q, D, k):
    ### BEGIN SOLUTION
    scores = (D @ q) / (np.linalg.norm(D, axis=1) * np.linalg.norm(q))
    return np.argsort(-scores)[:k]
    ### END SOLUTION

# %%
D = np.array([[1.0, 0.0], [10.0, 10.0], [0.0, 3.0], [-1.0, 0.0]])
assert list(top_k(np.array([2.0, 0.1]), D, 2)) == [0, 1], "document 1 is long but points elsewhere: are you using the plain dot product?"
D = rng.normal(size=(500, 16)); q = rng.normal(size=16)
assert list(top_k(q, D, 5)) == list(top_k(q * 7, D * rng.uniform(0.1, 9, (500, 1)), 5)), "changing lengths must not change the ranking"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Recall@k and reciprocal rank
#
# `ranked` is a list of item ids, best first, and `relevant` is a set of ids.
#
# - `recall_at_k` returns the share of the relevant items that appear among the first `k`.
# - `reciprocal_rank` returns 1 divided by the position (counted from 1) of the first relevant item, or 0 if there is none.

# %%
def recall_at_k(ranked, relevant, k):
    ### BEGIN SOLUTION
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)
    ### END SOLUTION

def reciprocal_rank(ranked, relevant):
    ### BEGIN SOLUTION
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1 / position
    return 0.0
    ### END SOLUTION

# %%
ranked = [4, 8, 1, 9, 2]
assert recall_at_k(ranked, {8, 2}, 3) == 0.5 and recall_at_k(ranked, {8, 2}, 5) == 1.0, "divide by the number of relevant items, not by k"
assert reciprocal_rank(ranked, {1, 9}) == 1 / 3, "the first relevant item is at position 3"
assert reciprocal_rank(ranked, {77}) == 0.0, "nothing relevant found gives 0"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · nDCG@k
#
# `grades` maps item ids to a degree of relevance (0 if missing). The credit of an item at position $i$ (counted from 1) is `grade / log2(i + 1)`. Add up the credit of the first `k` items (DCG), and divide by the DCG of the best possible order of all graded items, also cut off at `k`.

# %%
def ndcg_at_k(ranked, grades, k):
    ### BEGIN SOLUTION
    def dcg(gs):
        return sum(g / math.log2(i + 1) for i, g in enumerate(gs, start=1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    return dcg([grades.get(item, 0) for item in ranked[:k]]) / dcg(ideal)
    ### END SOLUTION

# %%
grades = {"a": 3, "b": 1, "c": 2}
assert np.isclose(ndcg_at_k(["a", "c", "b"], grades, 3), 1.0), "the ideal order should score 1"
assert np.isclose(ndcg_at_k(["x", "a"], {"a": 1}, 2), 1 / math.log2(3)), "one relevant item at position 2 is worth 1 / log2(3), about 0.63"
assert ndcg_at_k(["b", "c", "a"], grades, 3) < ndcg_at_k(["c", "a", "b"], grades, 3) < 1, "orders that delay the best item should score lower"
assert ndcg_at_k(["x", "y", "a"], grades, 2) == 0.0, "items after position k earn nothing"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Clustered search
#
# You are given an index: `C`, the cluster centers (vectors of length 1), and `lists`, where `lists[j]` is an array with the row numbers of the vectors in cluster `j`. Write `clustered_search(q, X, C, lists, k, probes)`:
#
# 1. find the `probes` centers with the highest dot product with `q`,
# 2. gather the row numbers from their lists,
# 3. score only those rows of `X`, and return the row numbers of the best `k`.
#
# The lesson's `clustered_search` takes other arguments and also returns a count. Here, return only the row numbers.

# %%
def clustered_search(q, X, C, lists, k, probes):
    ### BEGIN SOLUTION
    opened = np.argsort(-(C @ q))[:probes]
    candidates = np.concatenate([lists[j] for j in opened])
    return candidates[np.argsort(-(X[candidates] @ q))[:k]]
    ### END SOLUTION

# %%
rng = np.random.default_rng(1)
C = unit(rng.normal(size=(40, 16)))
X = unit(C[rng.integers(0, 40, 4000)] + 0.35 * rng.normal(size=(4000, 16)))
assign = (X @ C.T).argmax(1)
lists = [np.flatnonzero(assign == j) for j in range(40)]
queries = unit(C[rng.integers(0, 40, 100)] + 0.35 * rng.normal(size=(100, 16)))

def recall_of(probes):
    hits = [len(set(top_k(q, X, 10)) & set(clustered_search(q, X, C, lists, 10, probes))) / 10 for q in queries]
    return float(np.mean(hits))

r = {p: recall_of(p) for p in (1, 3, 10, 40)}
print("recall@10 against exact search:", {p: round(v, 3) for p, v in r.items()})
assert r[40] == 1.0, "opening every cluster must give the exact result"
assert r[1] < r[3] < r[10] <= 1.0, "more probes should find more of the true neighbors"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · A greedy walk
#
# `links[i]` lists the neighbors of vector `i` in a graph. Write `greedy_walk(q, X, links, start)`: from the current vector, look at all its neighbors, and move to the one with the highest dot product with `q`, provided that it is higher than that of the current vector. Stop when no neighbor is better. Return the list of visited vectors, beginning with `start`.

# %%
def greedy_walk(q, X, links, start):
    ### BEGIN SOLUTION
    path = [start]
    while True:
        here = path[-1]
        best = max(links[here], key=lambda j: X[j] @ q)
        if X[best] @ q <= X[here] @ q:
            return path
        path.append(best)
    ### END SOLUTION

# %%
angles = np.linspace(0, math.pi, 60)
ring = np.stack([np.cos(angles), np.sin(angles)], 1)          # 60 points on a half circle
chain = [[j for j in (i - 1, i + 1) if 0 <= j < 60] for i in range(60)]
q = ring[50]
path = greedy_walk(q, ring, chain, 0)
assert path[0] == 0 and path[-1] == 50, "the walk should start at `start` and end at the closest point"
assert len(path) == 51, "with links only to direct neighbors it has to pass every point on the way"
express = [c + [j for j in (i - 10, i + 10) if 0 <= j < 60] for i, c in enumerate(chain)]
fast = greedy_walk(q, ring, express, 0)
assert fast[-1] == 50 and len(fast) == 6, f"with links of length 10 it should take 5 steps, got {len(fast) - 1}"
print(f"✓ Exercise 7   {len(path) - 1} steps with short links only, {len(fast) - 1} with long links added")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A batch for contrastive training happens to contain two different requests with the same meaning, each with its own document. What does the loss do with them, and why does it matter more in large batches?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Each request treats the other's document as a negative and is pushed away from it, although that document would be a correct answer. These are called false negatives, and they teach the encoder something wrong. The larger the batch, the more likely it is to contain such duplicates, so near-duplicates should be removed or kept in separate batches.
# <!-- END SOLUTION -->
#
# **B.** Your search has recall@50 of 0.97 and MRR of 0.35. Where is the problem, and would a better reranker or a better first stage help more?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The right document is nearly always in the list of 50, but far from the top. The order is the problem. A reranker works on exactly that. A better first stage can raise recall@50 by at most 0.03. If instead recall@50 were 0.6, no reranker could make up for it, since it cannot find documents that it never sees.
# <!-- END SOLUTION -->
#
# **C.** You replace your encoder with a newer version and re-embed the queries, but keep the stored document vectors to save money. What happens?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The results become more or less random. Every trained encoder arranges its space in its own way, and coordinates of one have no meaning in another, even if both have the same number of dimensions. No error is raised, because the shapes still fit. All documents must be embedded again with the same encoder as the queries.
# <!-- END SOLUTION -->
