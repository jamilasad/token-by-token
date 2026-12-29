# %% [markdown]
# # Week 14 · Practice: embeddings
#
# Seven exercises, from a one-line lookup to a trained model that you inspect.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ = torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Lookup, both ways
#
# Given a table `E` of shape `(V, d)` and a tensor `ids` of token numbers, return a tuple:
#
# 1. the vectors, by indexing the table,
# 2. the same vectors, by building one-hot vectors and multiplying.

# %%
def embed_two_ways(E, ids):
    ### BEGIN SOLUTION
    looked_up = E[ids]
    one_hot = F.one_hot(ids, num_classes=E.shape[0]).to(E.dtype)
    return looked_up, one_hot @ E
    ### END SOLUTION

# %%
E = torch.randn(7, 3)
a, b = embed_two_ways(E, torch.tensor([4, 0, 4, 6]))
assert a.shape == (4, 3) and b.shape == (4, 3), "one row per id, one column per dimension"
assert torch.equal(a[0], E[4]) and torch.equal(a[0], a[2]), "the first and third ids are both 4"
assert torch.allclose(a, b), "the two ways must agree"
a2, b2 = embed_two_ways(E, torch.tensor([[1, 2], [3, 4]]))
assert a2.shape == (2, 2, 3) and torch.allclose(a2, b2), "it should also work for a batch of sequences"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Cosine similarity of everything with everything
#
# Write `cosine_matrix(X)` for `X` of shape `(n, d)`. Entry `[i, j]` of the result, which has shape `(n, n)`, is the cosine similarity of rows `i` and `j`. Do not use a loop, and do not use `F.cosine_similarity`.
#
# <details><summary>Hint</summary>
#
# Divide every row by its length first (`X.norm(dim=1, keepdim=True)`). After that, cosine similarity is a dot product, and a matrix product does all of them at once.
#
# </details>

# %%
def cosine_matrix(X):
    ### BEGIN SOLUTION
    unit = X / X.norm(dim=1, keepdim=True)
    return unit @ unit.T
    ### END SOLUTION

# %%
X = torch.tensor([[3.0, 4.0], [4.0, 3.0], [8.0, 6.0], [-3.0, -4.0]])
S = cosine_matrix(X)
assert S.shape == (4, 4), "one row and one column per vector"
assert torch.allclose(S.diag(), torch.ones(4)), "every vector has cosine 1 with itself"
assert torch.isclose(S[0, 1], torch.tensor(0.96)), "this is the worked example from the lesson"
assert torch.isclose(S[0, 1], S[0, 2]), "doubling a vector must not change its cosine"
assert torch.isclose(S[0, 3], torch.tensor(-1.0)), "opposite directions give -1"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Skip-gram pairs
#
# Write `skipgram_pairs(sentence, window)`. It returns a list of `(center, context)` tuples, for every position in the sentence and every neighbor at most `window` positions away. Go through centers from left to right, and through the contexts of each center from left to right.

# %%
def skipgram_pairs(sentence, window):
    ### BEGIN SOLUTION
    out = []
    for i, center in enumerate(sentence):
        for j in range(max(0, i - window), min(len(sentence), i + window + 1)):
            if j != i:
                out.append((center, sentence[j]))
    return out
    ### END SOLUTION

# %%
p = skipgram_pairs(["rain", "falls", "softly", "now"], 1)
assert p == [("rain", "falls"), ("falls", "rain"), ("falls", "softly"), ("softly", "falls"), ("softly", "now"), ("now", "softly")], f"unexpected pairs {p}"
assert len(skipgram_pairs(list("abcde"), 2)) == 14, "ends of the sentence have fewer neighbors"
assert skipgram_pairs(["alone"], 3) == [], "a single word has no context"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Where negatives come from
#
# Write `negative_distribution(counts, power)`: turn word counts into probabilities proportional to `count ** power`.
#
# Then think about what `power=0` and `power=1` mean.

# %%
def negative_distribution(counts, power=0.75):
    ### BEGIN SOLUTION
    w = counts.float() ** power
    return w / w.sum()
    ### END SOLUTION

# %%
counts = torch.tensor([10000, 100, 1])
p1, p75, p0 = (negative_distribution(counts, a) for a in (1.0, 0.75, 0.0))
assert torch.isclose(p75.sum(), torch.tensor(1.0)), "probabilities must sum to 1"
assert torch.allclose(p0, torch.full((3,), 1 / 3)), "power 0 treats all words alike"
assert p1[2] < p75[2] < p0[2], "0.75 gives rare words more chance than their raw frequency, and less than equal shares"
print("✓ Exercise 4   chance of the rarest word:", [round(p[2].item(), 5) for p in (p1, p75, p0)])

# %% [markdown]
# ## Exercise 5 · The loss
#
# Write the skip-gram loss with negative sampling, averaged over the batch.
#
# - `v` has shape `(batch, d)`: the vectors of the center words
# - `u_pos` has shape `(batch, d)`: the vectors of the true context words
# - `u_neg` has shape `(batch, k, d)`: the vectors of the negatives
#
# $$L = -\log \sigma(v \cdot u_{pos}) - \sum_{i=1}^{k} \log \sigma(-v \cdot u_{neg,i})$$
#
# <details><summary>Hint</summary>
#
# `F.logsigmoid` is safer than `torch.log(torch.sigmoid(...))`, which can give minus infinity. For the negatives, `(u_neg * v.unsqueeze(1)).sum(-1)` has shape `(batch, k)`.
#
# </details>

# %%
def sgns_loss(v, u_pos, u_neg):
    ### BEGIN SOLUTION
    pos = (v * u_pos).sum(-1)
    neg = (u_neg * v.unsqueeze(1)).sum(-1)
    return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()
    ### END SOLUTION

# %%
zero = sgns_loss(torch.zeros(4, 8), torch.zeros(4, 8), torch.zeros(4, 5, 8))
assert torch.isclose(zero, torch.tensor(6 * np.log(2)).float()), "with all scores 0, each of the 1 + 5 terms is log 2"
hand = sgns_loss(torch.tensor([[1.0, 0.0]]), torch.tensor([[2.0, 0.0]]), torch.tensor([[[-1.0, 0.0]]]))
assert abs(hand.item() - 0.440) < 1e-3, f"the worked example from the lesson gives 0.440, got {hand.item():.3f}"
big = sgns_loss(torch.tensor([[100.0]]), torch.tensor([[-100.0]]), torch.tensor([[[1.0]]]))
assert torch.isfinite(big), "large scores should not give infinity: use F.logsigmoid"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Train it
#
# Below is a corpus in which the words of one line belong together. Write `train_vectors(pairs, V, d, k, steps)`:
#
# - create two tables, `centers` and `contexts`, each an `nn.Embedding(V, d)`,
# - in each step, draw a batch of 256 pairs, draw `k` negatives per pair (uniformly from the vocabulary is fine here), compute your loss from exercise 5 and take an Adam step with learning rate 0.02,
# - return `centers.weight.detach()`.
#
# <details><summary>Hint</summary>
#
# `pairs[torch.randint(len(pairs), (256,))]` draws a batch, and `torch.randint(V, (256, k))` draws the negatives. One optimizer can take the parameters of both tables: `list(centers.parameters()) + list(contexts.parameters())`.
#
# </details>

# %%
groups = [["violin", "cello", "flute", "drum"], ["oak", "birch", "pine", "maple"], ["copper", "iron", "silver", "tin"]]
partners = [["plays", "melody", "concert"], ["leaf", "forest", "bark"], ["mine", "melt", "ore"]]
rng = np.random.default_rng(0)
sentences = []
for _ in range(1500):
    g = rng.integers(3)
    a, b = rng.choice(partners[g], 2, replace=False)
    sentences.append([str(a), str(rng.choice(groups[g])), str(b)])
vocab = sorted({w for s in sentences for w in s})
stoi = {w: i for i, w in enumerate(vocab)}
pairs = torch.tensor([(stoi[a], stoi[b]) for s in sentences for a, b in skipgram_pairs(s, 1)])

def train_vectors(pairs, V, d=8, k=4, steps=500):
    ### BEGIN SOLUTION
    centers, contexts = nn.Embedding(V, d), nn.Embedding(V, d)
    opt = torch.optim.Adam(list(centers.parameters()) + list(contexts.parameters()), lr=0.02)
    for _ in range(steps):
        batch = pairs[torch.randint(len(pairs), (256,))]
        negatives = torch.randint(V, (256, k))
        loss = sgns_loss(centers(batch[:, 0]), contexts(batch[:, 1]), contexts(negatives))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return centers.weight.detach()
    ### END SOLUTION

# %%
torch.manual_seed(0)
W = train_vectors(pairs, len(vocab))
assert W.shape == (len(vocab), 8), "return the table of center vectors"
S = cosine_matrix(W)
for g in groups:
    for w in g:
        others = [x for h in groups for x in h if x != w]
        best = max(others, key=lambda x: S[stoi[w], stoi[x]].item())
        assert best in g, f"the nearest neighbor of {w} should be in its own group, got {best}"
print("✓ Exercise 6   every word's nearest neighbor is in its own group")

# %% [markdown]
# ## Exercise 7 · Project to two dimensions
#
# The lesson drew 16 numbers per word as a flat picture. Such a picture takes two steps.
#
# The first step finds the two directions where the points spread most. It is given below, as `two_directions(X)`. Week 30 explains the tool inside it.
#
# The second step is yours, and it is week 3. Write `project_2d(X, directions)`. `X` is a NumPy array of shape `(n, d)`: `n` points with `d` numbers each. `directions` has shape `(2, d)`: two arrows of length 1.
#
# 1. Move the center of the points to zero: subtract the mean of every column.
# 2. Take the dot product of every centered point with each of the two directions.
#
# Return the result. It has shape `(n, 2)`.
#
# <details><summary>Hint</summary>
#
# `X.mean(axis=0)` gives the mean of every column. One matrix product does all the dot products at once: the centered points, then `@`, then `directions.T`.
#
# </details>

# %%
def two_directions(X):
    """Given. The two directions where the points spread most: two rows of length 1."""
    centered = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)          # the tool of week 30
    return Vt[:2]

def project_2d(X, directions):
    ### BEGIN SOLUTION
    centered = X - X.mean(axis=0)
    return centered @ directions.T
    ### END SOLUTION

# %%
r = np.random.default_rng(1)
flat = r.normal(size=(200, 2)) @ r.normal(size=(2, 6)) + 5.0        # points on a tilted plane in 6 dimensions, away from the origin
xy = project_2d(flat, two_directions(flat))
assert xy.shape == (200, 2), "two numbers per point"
assert abs(xy.mean(axis=0)).max() < 1e-8, "the projection should be centered (did you subtract the mean of every column?)"
assert xy.var(axis=0).sum() / flat.var(axis=0).sum() > 0.9999, "these points lie on a plane, so two directions should keep everything"
assert xy[:, 0].var() >= xy[:, 1].var(), "the first direction should have the larger spread"
d_before = np.linalg.norm(flat[0] - flat[1]); d_after = np.linalg.norm(xy[0] - xy[1])
assert np.isclose(d_before, d_after), "for points on a plane, distances should be kept"
words_2d = project_2d(W.numpy(), two_directions(W.numpy()))
share_words = words_2d.var(axis=0).sum() / W.numpy().var(axis=0).sum()
print(f"✓ Exercise 7   two directions keep {share_words:.0%} of the variance of your word vectors")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** You have word vectors from two separate training runs on the same text. The cosine between "bread" in run 1 and "bread" in run 2 is −0.1. Is something wrong?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** No. The loss depends only on dot products inside one run, and those do not change if all vectors are rotated together. Each random start ends in a different rotation, so coordinates from two runs have nothing to do with each other. Compare structure, such as the neighbor lists of "bread" in both runs. For the same reason, you cannot search documents embedded by one model with a query embedded by another.
# <!-- END SOLUTION -->
#
# **B.** A search system uses embeddings and returns "How to increase blood pressure" for the query "How to lower blood pressure". Explain why, and suggest one fix.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** "Increase" and "lower" occur in the same contexts, so their vectors are similar, and the rest of the sentence is identical. Embedding similarity measures topic more than claim. A fix is to rerank the top results with a model that reads query and document together, or to fine-tune the embedding model with pairs like this one as negatives.
# <!-- END SOLUTION -->
#
# **C.** Why does skip-gram keep two vectors per word instead of one?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** A word rarely appears next to itself. With one vector per word, the score of a word with itself is its squared length, which is always positive, so the model would be forced to predict that every word is its own neighbor. Separate center and context vectors remove that conflict.
# <!-- END SOLUTION -->
