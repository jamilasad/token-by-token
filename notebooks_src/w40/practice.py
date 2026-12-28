# %% [markdown]
# # Week 40 · Practice: multimodal models
#
# Seven exercises: patches, token counts, the input of a vision transformer, the contrastive loss, zero-shot classification, putting image tokens into a text sequence, and one step of diffusion.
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

rng = np.random.default_rng(0)
torch.manual_seed(0);

# %% [markdown]
# ## Exercise 1 · Patchify
#
# Write `patchify(img, P)` for one NumPy image of shape `(H, W, C)`, where `H` and `W` are multiples of `P`. Return an array of shape `(H/P * W/P, P*P*C)`. Patches are read row by row, from the top left. Inside a patch, keep the order of `img[top:top+P, left:left+P].reshape(-1)`.
#
# Try to do it without a loop. A correct loop also passes. The `patchify` in the lesson notebook is different: it takes a batch with the channels first. Here you have one NumPy image with the channels last.
#
# <details><summary>Hint</summary>
#
# Reshape to `(H//P, P, W//P, P, C)`. The axes now mean: patch row, pixel row, patch column, pixel column, channel. Use `transpose` to put the patch row and the patch column first.
#
# </details>

# %%
def patchify(img, P):
    ### BEGIN SOLUTION
    H, W, C = img.shape
    x = img.reshape(H // P, P, W // P, P, C).transpose(0, 2, 1, 3, 4)
    return x.reshape(-1, P * P * C)
    ### END SOLUTION

# %%
img = rng.random((8, 12, 3))
t = patchify(img, 4)
assert t.shape == (6, 48), f"8 x 12 pixels with P = 4 give 2 x 3 = 6 patches of 48 numbers, got {t.shape}"
assert np.array_equal(t[0], img[:4, :4].reshape(-1)), "patch 0 is the top left corner"
assert np.array_equal(t[1], img[:4, 4:8].reshape(-1)), "patch 1 lies to the right of patch 0. Did you reshape without reordering the axes?"
assert np.array_equal(t[5], img[4:, 8:].reshape(-1)), "the last patch is the bottom right corner"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Count the tokens
#
# Write `image_tokens(height, width, P, merge)`: the number of tokens for an image, where every block of `merge` by `merge` patches becomes one token (`merge=1` means no merging). If a side is not a multiple of `P * merge`, it is padded up to the next multiple.
#
# Then write `largest_side(budget, P, merge)`: the largest side, in pixels, of a **square** image that is a multiple of `P * merge` and needs at most `budget` tokens.

# %%
def image_tokens(height, width, P, merge=1):
    ### BEGIN SOLUTION
    block = P * merge
    return math.ceil(height / block) * math.ceil(width / block)
    ### END SOLUTION

def largest_side(budget, P, merge=1):
    ### BEGIN SOLUTION
    return math.isqrt(budget) * P * merge
    ### END SOLUTION

# %%
assert image_tokens(224, 224, 16) == 196, "the example from the lesson"
assert image_tokens(448, 448, 14) == 1024 and image_tokens(448, 448, 14, merge=2) == 256, "merging 2 x 2 patches divides the count by four"
assert image_tokens(230, 224, 16) == 15 * 14, "230 is not a multiple of 16, so it is padded to 240"
assert largest_side(1000, 14) == 31 * 14, "31 x 31 = 961 tokens fit into 1000, 32 x 32 = 1024 do not"
assert image_tokens(largest_side(500, 16, 2), largest_side(500, 16, 2), 16, 2) <= 500
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The input of a vision transformer
#
# Write `vit_input(patches, W, cls, pos)`:
#
# 1. project the patches of shape `(B, N, m)` with the matrix `W` of shape `(m, d)`;
# 2. put the class token `cls`, of shape `(d,)`, **in front** of every sequence;
# 3. add the position vectors `pos`, of shape `(N + 1, d)`.
#
# Return a tensor of shape `(B, N + 1, d)`.
#
# <details><summary>Hint</summary>
#
# `cls.expand(B, 1, -1)` repeats the class token for the whole batch without copying it. Then use `torch.cat(..., dim=1)`.
#
# </details>

# %%
def vit_input(patches, W, cls, pos):
    ### BEGIN SOLUTION
    x = patches @ W
    x = torch.cat([cls.expand(len(x), 1, -1), x], dim=1)
    return x + pos
    ### END SOLUTION

# %%
patches, W, cls, pos = torch.randn(2, 9, 48), torch.randn(48, 16), torch.randn(16), torch.randn(10, 16)
x = vit_input(patches, W, cls, pos)
assert x.shape == (2, 10, 16), f"9 patches and 1 class token give a sequence of 10, got {tuple(x.shape)}"
assert torch.allclose(x[1, 0], cls + pos[0]), "the class token comes first, and it gets a position as well"
assert torch.allclose(x[1, 4], patches[1, 3] @ W + pos[4], atol=1e-5), "patch 3 stands at position 4"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · The contrastive loss
#
# Write `contrastive_loss(U, V, tau)` in NumPy. Row `i` of `U` is an image vector, row `i` of `V` its caption vector. They do **not** have length 1 yet.
#
# 1. Scale every row to length 1.
# 2. Compute $S_{ij} = u_i \cdot v_j / \tau$.
# 3. Average the cross-entropy over the rows and the cross-entropy over the columns. The right answer is always on the diagonal.
#
# <details><summary>Hint</summary>
#
# Write a helper that takes a matrix and returns the mean over $i$ of $-\log \text{softmax}(\text{row}_i)_i$. Call it with `S` and with `S.T`. Subtract the largest value of each row before `np.exp`.
#
# </details>

# %%
def contrastive_loss(U, V, tau=0.1):
    ### BEGIN SOLUTION
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    S = U @ V.T / tau
    def diagonal_loss(M):
        M = M - M.max(axis=1, keepdims=True)
        logp = M - np.log(np.exp(M).sum(axis=1, keepdims=True))
        return -np.diag(logp).mean()
    return (diagonal_loss(S) + diagonal_loss(S.T)) / 2
    ### END SOLUTION

# %%
assert np.isclose(contrastive_loss(np.ones((6, 4)), np.ones((6, 4))), math.log(6)), "if all pairs look alike the loss is ln(n)"
assert contrastive_loss(np.eye(5), np.eye(5)) < 0.001, "perfectly separated pairs give a loss close to zero"
U, V = rng.normal(size=(7, 5)), rng.normal(size=(7, 5))
u, v = F.normalize(torch.tensor(U), dim=1), F.normalize(torch.tensor(V), dim=1)
S = u @ v.T / 0.2
ref = (F.cross_entropy(S, torch.arange(7)) + F.cross_entropy(S.T, torch.arange(7))) / 2
assert np.isclose(contrastive_loss(U, V, 0.2), ref.item()), "does not match PyTorch: check the direction of the softmax and both halves"
assert np.isclose(contrastive_loss(10 * U, V, 0.2), ref.item()), "the length of the vectors should not matter: normalize first"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Zero-shot classification with several phrasings
#
# One sentence per class depends on its wording. A common remedy is to write several phrasings per class and average their vectors.
#
# Write `zero_shot(image_vecs, prompt_vecs)`. `image_vecs` has shape `(n, d)`. `prompt_vecs` has shape `(classes, phrasings, d)`.
#
# 1. Scale each phrasing to length 1, average over the phrasings, and scale the average to length 1 again.
# 2. Return, for each image, the index of the class with the highest cosine similarity.
#
# The lesson's `zero_shot` takes a model and sentences. Here you get vectors.

# %%
def zero_shot(image_vecs, prompt_vecs):
    ### BEGIN SOLUTION
    p = prompt_vecs / np.linalg.norm(prompt_vecs, axis=-1, keepdims=True)
    c = p.mean(axis=1)
    c = c / np.linalg.norm(c, axis=-1, keepdims=True)
    x = image_vecs / np.linalg.norm(image_vecs, axis=-1, keepdims=True)
    return (x @ c.T).argmax(axis=1)
    ### END SOLUTION

# %%
centers = np.eye(3, 16)                                           # the true direction of each of 3 classes
labels = rng.integers(0, 3, 600)
images = centers[labels] + rng.normal(0, 0.45, (600, 16))
prompts = centers[:, None] + rng.normal(0, 0.45, (3, 20, 16))     # 20 noisy phrasings per class
pred = zero_shot(images, prompts)
assert pred.shape == (600,), "one class index per image"
single = np.mean([(zero_shot(images, prompts[:, [k]]) == labels).mean() for k in range(20)])
many = (pred == labels).mean()
assert many > single, "averaging 20 phrasings should beat the average single phrasing"
long = prompts.copy(); long[:, 0] *= 1000
expected = zero_shot(images, prompts / np.linalg.norm(prompts, axis=-1, keepdims=True))
assert np.array_equal(zero_shot(images, long), expected), "one very long vector should not dominate: normalize before you average"
print(f"✓ Exercise 5   one phrasing: {single:.2f}   twenty phrasings: {many:.2f}")

# %% [markdown]
# ## Exercise 6 · Put image tokens into a text sequence
#
# A vision-language prompt contains a placeholder where the image belongs: "Look at `<image>` and answer: ...". Write `splice(ids, emb, visual, image_id, answer_start)`.
#
# - `ids`: token ids of shape `(L,)`, with `image_id` exactly once.
# - `emb`: the embedding table of shape `(vocab, d)`.
# - `visual`: the projected image vectors of shape `(M, d)`.
# - `answer_start`: the index in `ids` at which the answer begins. It comes after the placeholder.
#
# Return `(vectors, labels)`:
#
# - `vectors`, shape `(L - 1 + M, d)`: the embeddings of the text, with the placeholder replaced by the `M` image vectors;
# - `labels`, shape `(L - 1 + M,)`: the token id at every answer position, and `-100` everywhere else. PyTorch's `cross_entropy` ignores `-100`, so the loss covers the answer only.
#
# <details><summary>Hint</summary>
#
# Find the position with `k = int((ids == image_id).nonzero())`. Concatenate `emb[ids[:k]]`, `visual` and `emb[ids[k+1:]]`. Everything after the placeholder moves by `M - 1` places.
#
# </details>

# %%
def splice(ids, emb, visual, image_id, answer_start):
    ### BEGIN SOLUTION
    k, M = int((ids == image_id).nonzero()), len(visual)
    vectors = torch.cat([emb[ids[:k]], visual, emb[ids[k + 1:]]])
    labels = torch.full((len(vectors),), -100)
    labels[answer_start + M - 1:] = ids[answer_start:]
    return vectors, labels
    ### END SOLUTION

# %%
emb, visual = torch.randn(20, 8), torch.randn(5, 8)
ids = torch.tensor([3, 4, 19, 6, 7, 11, 12])                      # 19 is the placeholder; the answer is 11, 12
vectors, labels = splice(ids, emb, visual, image_id=19, answer_start=5)
assert vectors.shape == (11, 8), f"6 text tokens and 5 image tokens make 11, got {tuple(vectors.shape)}"
assert torch.equal(vectors[2:7], visual), "the image vectors take the place of the placeholder"
assert torch.equal(vectors[:2], emb[[3, 4]]) and torch.equal(vectors[7:], emb[[6, 7, 11, 12]]), "the text around the image keeps its order"
assert labels.tolist() == [-100] * 9 + [11, 12], f"only the answer carries labels, got {labels.tolist()}"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · One step of diffusion, both ways
#
# Write three functions. `ab` is $\bar\alpha_t$, the share of signal, a number between 0 and 1.
#
# - `add_noise(x0, eps, ab)`: $x_t = \sqrt{\bar\alpha}\,x_0 + \sqrt{1-\bar\alpha}\,\epsilon$
# - `estimate_clean(xt, eps_hat, ab)`: solve the same equation for $x_0$, using the predicted noise.
# - `guided(eps_plain, eps_prompt, w)`: classifier-free guidance. Start at the prediction without the prompt and move `w` times the difference toward the prediction with the prompt.

# %%
def add_noise(x0, eps, ab):
    ### BEGIN SOLUTION
    return math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps
    ### END SOLUTION

def estimate_clean(xt, eps_hat, ab):
    ### BEGIN SOLUTION
    return (xt - math.sqrt(1 - ab) * eps_hat) / math.sqrt(ab)
    ### END SOLUTION

def guided(eps_plain, eps_prompt, w):
    ### BEGIN SOLUTION
    return eps_plain + w * (eps_prompt - eps_plain)
    ### END SOLUTION

# %%
x0, eps = rng.normal(size=(50000,)), rng.normal(size=(50000,))
assert np.allclose(add_noise(x0, eps, 1.0), x0) and np.allclose(add_noise(x0, eps, 0.0), eps), "ab = 1 is the clean input, ab = 0 is pure noise"
assert all(abs(add_noise(x0, eps, ab).std() - 1) < 0.02 for ab in (0.1, 0.5, 0.9)), "with these square roots the spread stays at 1 for every ab"
for ab in (0.9, 0.3, 0.01):
    assert np.allclose(estimate_clean(add_noise(x0, eps, ab), eps, ab), x0), "with the true noise you should recover x0 exactly"
a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
assert np.allclose(guided(a, b, 0), a) and np.allclose(guided(a, b, 1), b) and np.allclose(guided(a, b, 3), [-2, 3]), "w = 0 ignores the prompt, w = 1 follows it, w > 1 goes beyond"
off = 0.1                                                          # the same small error in the predicted noise ...
for ab in (0.9, 0.5, 0.01):
    print(f"signal {ab:4.2f}: an error of {off} in the noise becomes an error of {np.abs(estimate_clean(add_noise(x0, eps, ab), eps + off, ab) - x0).mean():.2f} in the image")
print("✓ Exercise 7")

# %% [markdown]
# The last three lines show why diffusion takes many small steps. At a high noise level the estimate of the clean image is very sensitive to errors, so the sampler trusts it only a little and looks again at the next level.
#
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Your contrastive model was trained with batches of 8 pairs. A colleague trains the same model with batches of 1,000 pairs and gets better representations. Why could the batch size matter so much here, when it matters less for an ordinary classifier?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The other captions in the batch are the wrong answers that the model must reject. With 7 of them, a rough impression is often enough: any photo of a dog is easily told from 7 unrelated captions. Among 999 there will be other dogs, so the model has to encode finer differences. For an ordinary classifier the set of wrong classes is fixed and does not depend on the batch.
# <!-- END SOLUTION -->
#
# **B.** A vision-language model reads large headlines in a scanned newspaper correctly and invents the small print. The language model is excellent. Name the most likely cause and two things to try.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The scan was probably reduced in size before it was cut into patches, so the small letters are no longer in the input, and the language model fills the gap with plausible text. Send the page at a higher resolution, or cut it into several overlapping images, and accept the additional tokens. Or run a text-recognition program and give the model the text.
# <!-- END SOLUTION -->
#
# **C.** In the lesson notebook, training only the projector gave the right color and often the wrong shape, while a linear probe could read the shape from the vision features. What does each of the two facts tell you, and what would you conclude if the probe had failed too?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The probe shows that the encoder delivers the shape. So the loss happens afterwards, in the projector or in a language model that does not use what it receives, and training the language model as well is a reasonable repair. If the probe had failed too, the information would probably be missing from the features (or be stored in a form that a linear layer cannot read). A projector can only translate what is there, so you would have to train the encoder or choose a different one.
# <!-- END SOLUTION -->
