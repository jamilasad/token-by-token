# %% [markdown]
# # Week 52 · Practice: eight pieces from memory
#
# These eight small functions carry much of a modern language model. You have written each of them before. Now write them without looking.
#
# **How it works**
#
# - Set a timer for ten minutes per exercise. Close every other notebook.
# - Replace each `raise NotImplementedError(...)` with your code and run the check cell underneath. It prints a tick when your code is right.
# - If you get stuck, **do not open the hint at once**. Write down what you do remember. Struggling to recall is the part that strengthens memory.
# - If you needed the hint or the solution, write the exercise number and today's date on a list, and do it again in three days.

# %%
import math
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1 · Stable softmax (week 5)
#
# `softmax(s)` along the last axis of a NumPy array of any shape. It must survive scores of 1000 and of -1000.
#
# <details><summary>Hint</summary>
#
# Only differences matter. Subtract the largest score of each row before you exponentiate.
#
# </details>

# %%
def softmax(s):
    ### BEGIN SOLUTION
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
    ### END SOLUTION

# %%
s = rng.normal(size=(3, 4, 5))
assert np.allclose(softmax(s), torch.softmax(torch.tensor(s), -1).numpy()), "does not match PyTorch: which axis do you normalize?"
assert np.allclose(softmax(np.array([1000.0, 1000.0])), 0.5), "large scores overflow"
assert np.allclose(softmax(np.array([-1000.0, -1001.0])).sum(), 1.0), "very negative scores divide zero by zero"
print("✓ 1  softmax")

# %% [markdown]
# ## 2 · Causal attention (weeks 17 and 18)
#
# `causal_attention(Q, K, V)` for NumPy matrices of shape `(n, d)`. Position `i` may attend to positions `0 … i` only. Return the output. Use your softmax.
#
# <details><summary>Hint</summary>
#
# Scores, divide by the square root of the key size, set the entries above the diagonal to minus infinity, softmax, multiply by `V`. `np.triu(np.ones((n, n), dtype=bool), k=1)` marks the future.
#
# </details>

# %%
def causal_attention(Q, K, V):
    ### BEGIN SOLUTION
    n = Q.shape[0]
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    scores = np.where(np.triu(np.ones((n, n), dtype=bool), k=1), -np.inf, scores)
    return softmax(scores) @ V
    ### END SOLUTION

# %%
Q, K, V = (rng.normal(size=(5, 8)) for _ in range(3))
ref = F.scaled_dot_product_attention(*(torch.tensor(m) for m in (Q, K, V)), is_causal=True).numpy()
out = causal_attention(Q, K, V)
assert np.allclose(out[0], V[0]), "the first position can only see itself, so its output is V[0]"
V2 = V.copy(); V2[4] += 10
assert np.allclose(causal_attention(Q, K, V2)[:4], out[:4]), "changing the last token changed earlier outputs: the future leaks"
assert np.allclose(out, ref), "does not match PyTorch: did you scale by the square root of d?"
print("✓ 2  causal attention")

# %% [markdown]
# ## 3 · One step of byte-pair encoding (week 13)
#
# `bpe_step(ids, new_id)` takes a list of integers. Find the most frequent neighboring pair, replace every occurrence from left to right with `new_id`, and return `(new_list, pair)`. If several pairs are equally frequent, take the one that appears first.
#
# <details><summary>Hint</summary>
#
# `Counter(zip(ids, ids[1:]))` counts the pairs, and `most_common(1)` breaks ties by first appearance. For the replacement use a `while` loop that jumps by two after a match.
#
# </details>

# %%
def bpe_step(ids, new_id):
    ### BEGIN SOLUTION
    pair = Counter(zip(ids, ids[1:])).most_common(1)[0][0]
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out, pair
    ### END SOLUTION

# %%
assert bpe_step([1, 2, 3, 1, 2], 9) == ([9, 3, 9], (1, 2)), "the pair (1, 2) occurs twice"
assert bpe_step([1, 1, 1], 9) == ([9, 1], (1, 1)), "replace from left to right without using a token twice"
ids = list("low lower lowest".encode())
for new in range(256, 258):
    ids, pair = bpe_step(ids, new)
assert ids == [257, 32, 257, 101, 114, 32, 257, 101, 115, 116], "after two merges 'low' should be one token"
print("✓ 3  BPE step")

# %% [markdown]
# ## 4 · Layer normalization (weeks 11 and 20)
#
# `layer_norm(x, gain, bias, eps=1e-5)` for a tensor of shape `(batch, tokens, d)`: every token vector gets mean 0 and variance 1 over its own `d` numbers, then it is multiplied by `gain` and `bias` is added. Do not use `F.layer_norm`.
#
# <details><summary>Hint</summary>
#
# Mean and variance over the last axis with `keepdim=True`. The variance divides by `d`, not by `d - 1` (`unbiased=False`), and `eps` goes inside the square root.
#
# </details>

# %%
def layer_norm(x, gain, bias, eps=1e-5):
    ### BEGIN SOLUTION
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return gain * (x - mean) / torch.sqrt(var + eps) + bias
    ### END SOLUTION

# %%
x, gain, bias = torch.randn(2, 3, 6) * 4 + 1, torch.randn(6), torch.randn(6)
assert torch.allclose(layer_norm(x, gain, bias), F.layer_norm(x, (6,), gain, bias), atol=1e-5), "does not match PyTorch: check the axis and the variance"
assert torch.allclose(layer_norm(x, gain, bias)[:1], layer_norm(x[:1], gain, bias), atol=1e-6), "the result for one example must not depend on the rest of the batch"
print("✓ 4  layer normalization")

# %% [markdown]
# ## 5 · The LoRA forward pass (week 30)
#
# `lora_forward(x, W, A, B, alpha)` for `x` of shape `(batch, d_in)`, a frozen `W` of shape `(d_out, d_in)`, `A` of shape `(r, d_in)` and `B` of shape `(d_out, r)`. Return the frozen output plus the scaled low-rank update, **without** building the full `d_out × d_in` update matrix. Then write `lora_merge`, which returns the single matrix that does the same job.
#
# <details><summary>Hint</summary>
#
# The scale is `alpha / r`. With inputs as rows, the frozen output is `x @ W.T`, and the update is `(x @ A.T) @ B.T`. The parentheses are the saving.
#
# </details>

# %%
def lora_forward(x, W, A, B, alpha):
    ### BEGIN SOLUTION
    r = A.shape[0]
    return x @ W.T + (alpha / r) * ((x @ A.T) @ B.T)
    ### END SOLUTION

def lora_merge(W, A, B, alpha):
    ### BEGIN SOLUTION
    return W + (alpha / A.shape[0]) * (B @ A)
    ### END SOLUTION

# %%
x, W, A, B = torch.randn(4, 10), torch.randn(6, 10), torch.randn(2, 10), torch.randn(6, 2)
assert torch.allclose(lora_forward(x, W, A, torch.zeros(6, 2), 8), x @ W.T), "with B = 0 the layer must behave like the frozen one"
assert torch.allclose(lora_forward(x, W, A, B, 8) - x @ W.T, 2 * (lora_forward(x, W, A, B, 4) - x @ W.T), atol=1e-4), "doubling alpha should double the update"
assert torch.allclose(lora_forward(x, W, A, B, 8), x @ (W + 4 * B @ A).T, atol=1e-4), "with alpha 8 and rank 2 the scale is 4"
assert torch.allclose(x @ lora_merge(W, A, B, 8).T, lora_forward(x, W, A, B, 8), atol=1e-4), "the merged matrix should give the same output"
print("✓ 5  LoRA      frozen numbers:", W.numel(), "  trainable:", A.numel() + B.numel())

# %% [markdown]
# ## 6 · Top-p filtering (week 22)
#
# `top_p_filter(probs, p)` for a 1-D NumPy array. Keep the smallest set of the most likely entries whose total is at least `p`, set the others to 0 and rescale so that the sum is 1. The most likely entry always survives.
#
# <details><summary>Hint</summary>
#
# Sort in descending order and take the cumulative sum. An entry is kept if the sum of the entries **before** it is still smaller than `p`. Then write the kept values back to their original places.
#
# </details>

# %%
def top_p_filter(probs, p):
    ### BEGIN SOLUTION
    order = np.argsort(-probs)
    ranked = probs[order]
    before = np.cumsum(ranked) - ranked
    keep = before < p
    keep[0] = True
    out = np.zeros_like(probs)
    out[order[keep]] = ranked[keep]
    return out / out.sum()
    ### END SOLUTION

# %%
probs = np.array([0.1, 0.5, 0.05, 0.35])
assert np.allclose(top_p_filter(probs, 0.8), [0, 0.5 / 0.85, 0, 0.35 / 0.85]), "0.5 + 0.35 passes 0.8, so exactly two entries stay, in their original places"
assert np.allclose(top_p_filter(probs, 0.3), [0, 1, 0, 0]), "with a small p only the most likely entry stays"
assert np.allclose(top_p_filter(probs, 1.0), probs), "p = 1 keeps everything"
assert np.allclose(probs, [0.1, 0.5, 0.05, 0.35]), "do not change the input array"
print("✓ 6  top-p")

# %% [markdown]
# ## 7 · BM25 (week 38)
#
# `bm25(query, docs, k1=1.5, b=0.75)`: `query` is a list of words and `docs` a list of lists of words. Return one score per document. For each query word $t$, with $f$ its count in the document, $|D|$ the length of the document, $\bar L$ the average length, $N$ the number of documents and $n_t$ the number of documents that contain $t$:
#
# $$\text{score} = \sum_t \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right) \cdot \frac{f\,(k_1 + 1)}{f + k_1\,(1 - b + b\,|D| / \bar L)}$$
#
# The formula is given, because nobody needs to memorize the constants. Before you code, say what each of the two factors is for.

# %%
def bm25(query, docs, k1=1.5, b=0.75):
    ### BEGIN SOLUTION
    N, average = len(docs), sum(map(len, docs)) / len(docs)
    scores = []
    for d in docs:
        counts, score = Counter(d), 0.0
        for t in query:
            n_t = sum(t in other for other in docs)
            idf = math.log(1 + (N - n_t + 0.5) / (n_t + 0.5))
            f = counts[t]
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / average))
        scores.append(score)
    return scores
    ### END SOLUTION

# %%
docs = [d.split() for d in ["the cat sat on the mat", "the dog chased the cat", "the stock market fell", "the cat the cat the cat", "the cat and a very long story about many other things"]]
one = bm25(["market"], docs)
assert np.argmax(one) == 2 and sum(v > 0 for v in one) == 1, "only one document contains the word"
expected = math.log(1 + 4.5 / 1.5) * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 4 / (32 / 5)))
assert np.isclose(one[2], expected), f"expected {expected:.4f}, got {one[2]:.4f}"
cat = bm25(["cat"], docs)
assert cat[3] > cat[0] > cat[4] > cat[2] == 0, "more occurrences help, and a long document is discounted"
assert cat[3] < 3 * cat[0], "three occurrences are worth less than three times one: that is the saturation"
print("✓ 7  BM25")

# %% [markdown]
# ## 8 · Warmup and cosine decay (weeks 11 and 24)
#
# `learning_rate(step, peak, warmup, total, floor=0.0)`. Steps count from 0.
#
# - For `step < warmup`: rise in a straight line, with `peak * (step + 1) / warmup`.
# - From `warmup` to `total`: fall along half a cosine wave from `peak` to `floor`.
# - After `total`: stay at `floor`.
#
# <details><summary>Hint</summary>
#
# Progress runs from 0 to 1: `(step - warmup) / (total - warmup)`. The factor $\frac{1}{2}(1 + \cos(\pi \cdot \text{progress}))$ falls from 1 to 0, because π is half a turn (week 3): the cosine goes from 1 to −1.
#
# </details>

# %%
def learning_rate(step, peak, warmup, total, floor=0.0):
    ### BEGIN SOLUTION
    if step < warmup:
        return peak * (step + 1) / warmup
    if step >= total:
        return floor
    progress = (step - warmup) / (total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    ### END SOLUTION

# %%
lr = lambda s: learning_rate(s, 1.0, 10, 110, 0.1)
assert np.isclose(lr(0), 0.1), "the first step should not have a learning rate of zero"
assert np.isclose(lr(9), 1.0) and np.isclose(lr(10), 1.0), "warmup should end at the peak, and the decay should start there"
assert np.isclose(lr(60), 0.55), "halfway through the decay, the rate is halfway between peak and floor"
assert np.isclose(lr(110), 0.1) and np.isclose(lr(500), 0.1), "from the end on it stays at the floor"
assert all(lr(s) >= lr(s + 1) for s in range(10, 110)), "after the warmup it should never rise"
print("✓ 8  schedule")

# %% [markdown]
# ## Your score
#
# | Pieces written without hint or solution | What to do |
# |---|---|
# | 7 or 8 | Build the twelve pieces in the self-examination of the lesson page. |
# | 4 to 6 | Repeat the missed ones in three days, then after a week. |
# | 0 to 3 | Normal after a long gap. Do one a day for a week. |
#
# ## Think it through
#
# No code. Explain each in a few sentences, as if to a friend who knows programming but not machine learning. Then compare with the solutions notebook.
#
# **A.** Which of the eight functions are used when a model **trains**, which when it **generates**, and which in both?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The schedule is used in training only. Top-p filtering is used in generation only. BM25 belongs to an application around the model and typically runs before generation. The BPE step is used once, to build the tokenizer, before the model is trained, and the learned merges are then applied to every text. Softmax, causal attention and layer normalization run in every forward pass, in training and in generation. The LoRA forward pass runs in fine-tuning, and in generation too if the update has not been merged.
# <!-- END SOLUTION -->
#
# **B.** Remove the scaling, the mask, or the normalization from a transformer. In each case, what would you see first?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Without the scaling by the square root of the key size, attention at the start collapses onto single tokens, gradients through the softmax become tiny, and training is slow, more so for large heads. Without the mask, the training loss becomes far too low, because the answer is visible, and generated text is poor. Without normalization, activations drift as layers are added, and a deep model becomes unstable at learning rates that otherwise work, while a very small one may still train.
# <!-- END SOLUTION -->
#
# **C.** What is the one thing from this year that you could now teach best? Write its explanation in five sentences.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** There is no model answer. Read your five sentences and check three things: does the first one say which problem the idea solves, is there an example with a number, and is every technical word explained? The sentence that was hardest to write shows what to review.
# <!-- END SOLUTION -->
