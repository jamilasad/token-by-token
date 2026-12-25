# %% [markdown]
# # Week 28 · Practice: fine-tuning for classification
#
# Six exercises. You will write the pieces that turn a language model into a classifier, and the measurements that tell you whether it worked.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import copy, random
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)

# %% [markdown]
# ## Setup: a pretrained model (given)
#
# Run this cell and move on. It builds a miniature corpus about weather and moods, and pretrains a two-block GPT on it. In real work this cell would be one line that loads a downloaded model.

# %%
sunny = "bright warm clear mild golden".split()
stormy = "grey wet windy freezing foggy".split()
places = "harbor valley village market forest".split()

def sentence(rng, label=None):
    bad = rng.random() < 0.5 if label is None else bool(label)
    start = f"the {rng.choice(places)} was {rng.choice(stormy if bad else sunny)}"
    if label is not None:
        return start
    return start + " " + rng.choice(["sadly we stayed home", "so we lit the fire"] if bad else ["happily we went out", "so we ate outside"]) + " ."

rng = random.Random(0)
corpus = [sentence(rng) for _ in range(1500)]
vocab = ["<pad>", "<bos>"] + sorted({w for s in corpus for w in s.split()})
stoi = {w: i for i, w in enumerate(vocab)}

def pad_batch(texts):
    seqs = [[1] + [stoi[w] for w in t.split()] for t in texts]
    lengths = torch.tensor([len(s) for s in seqs])
    ids = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids, lengths

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.ln1, self.ln2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, self.heads, -1).transpose(1, 2) for t in self.qkv(self.ln1(x)).chunk(3, dim=-1)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        return x + self.ff(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=32, heads=4, layers=2, context=16):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.lm_head = nn.LayerNorm(d), nn.Linear(d, vocab_size, bias=False)

    def hidden(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.ln(x)

    def forward(self, ids):
        return self.lm_head(self.hidden(ids))

def lm_loss(model, ids):
    logits = model(ids[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), ignore_index=0)

base = TinyGPT(len(vocab))
opt = torch.optim.AdamW(base.parameters(), lr=4e-3)
for step in range(150):
    loss = lm_loss(base, pad_batch(random.sample(corpus, 32))[0])
    opt.zero_grad(); loss.backward(); opt.step()
held_out = pad_batch([sentence(rng) for _ in range(200)])[0]
print(f"pretrained. held-out language-model loss: {lm_loss(base, held_out).item():.3f}")

# %% [markdown]
# ## Exercise 1 · Pick the right vector
#
# `h` has shape `(batch, time, d)`. The batch was padded on the right, and `lengths[i]` says how many real tokens row `i` has. Return the hidden vector of the **last real token** of each row, shape `(batch, d)`.
#
# <details><summary>Hint</summary>
#
# Index with two tensors of the same length: one that counts the rows, `torch.arange(len(h))`, and one that says which column to take in each row.
#
# </details>

# %%
def last_token_vectors(h, lengths):
    ### BEGIN SOLUTION
    return h[torch.arange(len(h)), lengths - 1]
    ### END SOLUTION

# %%
h = torch.arange(24.0).view(2, 4, 3)
out = last_token_vectors(h, torch.tensor([4, 2]))
assert out.shape == (2, 3), f"expected shape (2, 3), got {tuple(out.shape)}"
assert torch.equal(out[0], h[0, 3]), "row 0 has 4 real tokens, so take position 3"
assert torch.equal(out[1], h[1, 1]), "row 1 has 2 real tokens, so take position 1, not the padding at the end"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Build the classifier and freeze it
#
# Write two functions.
#
# - `make_classifier(gpt, classes)` returns a pair `(body, head)`: `body` is a **copy** of `gpt` (so that the original stays untouched) and `head` is a new linear layer from the model's width to `classes`.
# - `freeze_all_but_last(body, k)` freezes every parameter of `body`, then unfreezes its last `k` blocks. When `k` is at least 1 the final normalization `body.ln` is unfrozen too. It returns the number of trainable parameters in `body`.
#
# <details><summary>Hint</summary>
#
# `copy.deepcopy(gpt)` copies a model. The width is `gpt.tok.embedding_dim`. Careful with `body.blocks[-k:]` when `k` is 0: a slice from `-0` is the whole list.
#
# </details>

# %%
def make_classifier(gpt, classes):
    ### BEGIN SOLUTION
    return copy.deepcopy(gpt), nn.Linear(gpt.tok.embedding_dim, classes)
    ### END SOLUTION

def freeze_all_but_last(body, k):
    ### BEGIN SOLUTION
    for p in body.parameters():
        p.requires_grad = False
    if k > 0:
        for module in list(body.blocks)[-k:] + [body.ln]:
            for p in module.parameters():
                p.requires_grad = True
    return sum(p.numel() for p in body.parameters() if p.requires_grad)
    ### END SOLUTION

# %%
body, head = make_classifier(base, 2)
assert body is not base and body.tok.weight is not base.tok.weight, "body must be a copy, or fine-tuning will damage the original"
assert head.weight.shape == (2, 32), f"the head should map 32 numbers to 2, its weight has shape {tuple(head.weight.shape)}"
block = sum(p.numel() for p in base.blocks[0].parameters())
assert freeze_all_but_last(body, 0) == 0, "with k = 0 nothing in the body should be trainable"
assert freeze_all_but_last(body, 1) == block + 64, "k = 1 should open one block and the final LayerNorm (64 numbers)"
assert freeze_all_but_last(body, 2) == 2 * block + 64, "k = 2 should open both blocks and the final LayerNorm"
assert not body.tok.weight.requires_grad, "the embeddings should stay frozen"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Metrics from the confusion matrix
#
# Given two tensors of 0s and 1s, `pred` and `y`, return a dictionary with the counts `tp`, `fp`, `fn`, `tn` and the scores `accuracy`, `precision`, `recall`, `f1`. Class 1 is the positive class. When a denominator is zero, return 0.0 for that score.
#
# $$\text{precision} = \frac{TP}{TP + FP} \qquad \text{recall} = \frac{TP}{TP + FN} \qquad F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$$

# %%
def metrics(pred, y):
    ### BEGIN SOLUTION
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(y), precision=precision, recall=recall, f1=f1)
    ### END SOLUTION

# %%
y = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
pred = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
m = metrics(pred, y)
assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 5), f"check the four counts: {m}"
assert abs(m["accuracy"] - 0.8) < 1e-9 and abs(m["precision"] - 0.75) < 1e-9 and abs(m["recall"] - 0.75) < 1e-9
lazy = metrics(torch.zeros(10, dtype=torch.long), y)
assert lazy["precision"] == 0.0 and lazy["recall"] == 0.0 and lazy["f1"] == 0.0, "no positive predictions: the scores should be 0.0, not an error"
print("✓ Exercise 3   the lazy classifier has accuracy", lazy["accuracy"], "and recall", lazy["recall"])

# %% [markdown]
# ## Exercise 4 · A loss that cares about the rare class
#
# Two functions:
#
# - `balanced_weights(y, classes)` returns one weight per class: `len(y) / (classes * count_of_that_class)`. A rare class gets a large weight, and a perfectly balanced set gives every class weight 1.
# - `weighted_cross_entropy(logits, y, w)` computes the weighted loss by hand: take `-log p(correct class)` for each example, multiply each by the weight of its class, sum, and divide by the **sum of the weights used**.
#
# <details><summary>Hint</summary>
#
# `torch.bincount(y, minlength=classes)` counts labels. `F.log_softmax(logits, -1)[torch.arange(len(y)), y]` picks the log-probability of each correct class. `w[y]` gives the weight for each example.
#
# </details>

# %%
def balanced_weights(y, classes):
    ### BEGIN SOLUTION
    return len(y) / (classes * torch.bincount(y, minlength=classes).float())
    ### END SOLUTION

def weighted_cross_entropy(logits, y, w):
    ### BEGIN SOLUTION
    nll = -F.log_softmax(logits, -1)[torch.arange(len(y)), y]
    return (w[y] * nll).sum() / w[y].sum()
    ### END SOLUTION

# %%
y = torch.tensor([0] * 9 + [1])
w = balanced_weights(y, 2)
assert torch.allclose(w, torch.tensor([10 / 18, 5.0])), f"unexpected weights {w}"
assert torch.allclose(balanced_weights(torch.tensor([0, 1, 0, 1]), 2), torch.ones(2)), "balanced data should give weights of 1"
logits = torch.randn(10, 2, generator=torch.Generator().manual_seed(0))
assert torch.allclose(weighted_cross_entropy(logits, y, w), F.cross_entropy(logits, y, weight=w)), "does not match PyTorch: did you divide by the sum of the weights used?"
print("✓ Exercise 4   class weights:", w.tolist())

# %% [markdown]
# ## Exercise 5 · Fine-tune
#
# Put it together. `finetune(k, body_lr, head_lr, steps)` should:
#
# 1. build a classifier from `base` with your `make_classifier`, and open the last `k` blocks with `freeze_all_but_last`,
# 2. create one `AdamW` optimizer with **two parameter groups**: the head at `head_lr`, and the trainable body parameters (if there are any) at `body_lr`,
# 3. train for `steps` steps on the whole training set, with cross-entropy on the last-token vectors,
# 4. return `(body, head)`.
#
# The training set has 16 labels and uses only two weather words on each side. The test set uses the others.
#
# <details><summary>Hint</summary>
#
# `torch.optim.AdamW([{"params": head.parameters(), "lr": head_lr}, {"params": body_params, "lr": body_lr}])`. Collect `body_params = [p for p in body.parameters() if p.requires_grad]` first, and only add the second group when the list is not empty.
#
# </details>

# %%
def examples(words0, words1):
    texts = [f"the {p} was {w}" for w in words0 + words1 for p in places[:4]]
    ids, lengths = pad_batch(texts)
    return ids, lengths, torch.tensor([0] * 4 * len(words0) + [1] * 4 * len(words1))

train_set = examples(sunny[:2], stormy[:2])
test_set = examples(sunny[2:], stormy[2:])

def finetune(k, body_lr=3e-4, head_lr=1e-2, steps=60):
    torch.manual_seed(0)
    ids, lengths, y = train_set
    ### BEGIN SOLUTION
    body, head = make_classifier(base, 2)
    freeze_all_but_last(body, k)
    groups = [{"params": head.parameters(), "lr": head_lr}]
    body_params = [p for p in body.parameters() if p.requires_grad]
    if body_params:
        groups.append({"params": body_params, "lr": body_lr})
    opt = torch.optim.AdamW(groups)
    for _ in range(steps):
        loss = F.cross_entropy(head(last_token_vectors(body.hidden(ids), lengths)), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return body, head
    ### END SOLUTION

# %%
@torch.no_grad()
def accuracy(body, head, data):
    ids, lengths, y = data
    return (head(last_token_vectors(body.hidden(ids), lengths)).argmax(-1) == y).float().mean().item()

body0, head0 = finetune(0)
body1, head1 = finetune(1)
assert torch.equal(body0.blocks[1].proj.weight, base.blocks[1].proj.weight), "with k = 0 the body must not change"
assert torch.equal(body1.blocks[0].proj.weight, base.blocks[0].proj.weight), "with k = 1 the first block must not change"
assert not torch.equal(body1.blocks[1].proj.weight, base.blocks[1].proj.weight), "with k = 1 the last block should have been trained"
acc = [accuracy(body0, head0, test_set), accuracy(body1, head1, test_set)]
assert min(acc) >= 0.9, f"accuracy on unseen weather words should be at least 0.9, got {acc}"
print("✓ Exercise 5   accuracy on words that never had a label:", acc)

# %% [markdown]
# ## Exercise 6 · Measure forgetting
#
# Write `forgetting(body)`: the held-out language-model loss of `body` minus that of `base`, as a plain number. Zero means nothing was forgotten. Use `lm_loss` and `held_out` from the setup cell and switch off gradient tracking.
#
# Then fill in `gentle` and `rough`: two calls to `finetune` that both open 2 blocks, with a body learning rate of `1e-4` and of `1e-2`.

# %%
### BEGIN SOLUTION
@torch.no_grad()
def forgetting(body):
    return (lm_loss(body, held_out) - lm_loss(base, held_out)).item()

gentle = finetune(2, body_lr=1e-4)
rough = finetune(2, body_lr=1e-2)
### END SOLUTION

# %%
assert forgetting(base) == 0.0, "a model compared with itself has forgotten nothing"
assert abs(forgetting(body0)) < 1e-6, "head-only training leaves the language model intact"
f_gentle, f_rough = forgetting(gentle[0]), forgetting(rough[0])
assert f_rough > f_gentle + 0.1, "the large learning rate should do clearly more damage"
print(f"✓ Exercise 6   loss added by fine-tuning: gentle {f_gentle:+.3f}, rough {f_rough:+.3f}")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** You swap the decoder for an encoder such as BERT, which has no causal mask. Is the last token still the only sensible place to classify from?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** No. Without a causal mask every position can attend to the whole input, so every output vector may summarize it. BERT-style models add a special token at the front for this purpose and classify from its vector. Averaging all the output vectors also works. The last-token rule comes from the causal mask, not from classification.
# <!-- END SOLUTION -->
#
# **B.** A fraud detector reports 99.5 percent accuracy. What single question would you ask first?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** How common is fraud in the test data? If 0.5 percent of transactions are fraudulent, a model that never flags anything scores 99.5 percent. Then ask for the confusion matrix, or for precision and recall on the fraud class.
# <!-- END SOLUTION -->
#
# **C.** Your fine-tuned classifier is a bit worse than you hoped. You have trained the head only. Name one change to try next, and its cost.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Open the last block (or two) with a learning rate well below the head's, so that the features can adapt to the task. It costs more memory and time per step, overfits more easily on a small labeled set, and starts to erode the model's other skills. Collecting more labels, especially for the kinds of input it gets wrong, is the other good answer.
# <!-- END SOLUTION -->
