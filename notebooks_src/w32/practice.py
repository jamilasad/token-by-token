# %% [markdown]
# # Week 32 · Practice: distillation and synthetic data
#
# Six exercises: the distillation loss, a student that beats its labels, filters for generated text, and a collapse you can predict with a formula.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)

# %% [markdown]
# ## Exercise 1 · Soften
#
# Write two functions on PyTorch tensors, both working along the last axis:
#
# - `soften(logits, T)`: probabilities at temperature `T`,
# - `entropy(p)`: $-\sum p \log p$ in nats. Entries equal to zero must count as zero and not produce `nan`.
#
# <details><summary>Hint</summary>
#
# `torch.xlogy(p, p)` computes `p * log(p)` and returns 0 where `p` is 0.
#
# </details>

# %%
def soften(logits, T):
    ### BEGIN SOLUTION
    return F.softmax(logits / T, dim=-1)
    ### END SOLUTION

def entropy(p):
    ### BEGIN SOLUTION
    return -torch.xlogy(p, p).sum(-1)
    ### END SOLUTION

# %%
z = torch.tensor([3.0, 1.0, 0.0, -2.0])
assert torch.allclose(soften(z, 1.0), z.softmax(0)), "at T = 1 this is the ordinary softmax"
assert soften(z, 5.0).argmax() == 0, "temperature must not change the order"
hs = [entropy(soften(z, T)).item() for T in (0.5, 1, 2, 5, 100)]
assert all(a < b for a, b in zip(hs, hs[1:])), "entropy should rise with temperature"
assert abs(hs[-1] - math.log(4)) < 1e-3, "at a very high temperature the distribution is nearly uniform"
assert entropy(torch.tensor([1.0, 0.0])).item() == 0.0, "a one-hot distribution has entropy 0"
print("✓ Exercise 1   entropies:", [round(h, 3) for h in hs])

# %% [markdown]
# ## Exercise 2 · The combined loss
#
# Write `distill_loss(student_logits, teacher_logits, y, T, lam)`:
#
# $$(1 - \lambda)\,\text{CE}(y, p_S) + \lambda\, T^2\, \frac{1}{N}\sum_{\text{examples}} \sum_k p_T^{(T)}[k]\,\big(\log p_T^{(T)}[k] - \log p_S^{(T)}[k]\big)$$
#
# The hard part uses the student at temperature 1. Write the KL term yourself, without `F.kl_div`.

# %%
def distill_loss(student_logits, teacher_logits, y, T, lam):
    ### BEGIN SOLUTION
    log_s = F.log_softmax(student_logits / T, -1)
    log_t = F.log_softmax(teacher_logits / T, -1)
    kl = (log_t.exp() * (log_t - log_s)).sum(-1).mean()
    return (1 - lam) * F.cross_entropy(student_logits, y) + lam * T * T * kl
    ### END SOLUTION

# %%
g = torch.Generator().manual_seed(0)
s, t, y = torch.randn(6, 5, generator=g), torch.randn(6, 5, generator=g), torch.tensor([0, 1, 2, 3, 4, 0])
assert torch.allclose(distill_loss(s, t, y, 3.0, 0.0), F.cross_entropy(s, y)), "lam = 0 should leave only the hard loss"
assert abs(distill_loss(t, t, y, 3.0, 1.0).item()) < 1e-6, "a student equal to its teacher has soft loss 0"
ref = 9 * F.kl_div(F.log_softmax(s / 3, -1), F.softmax(t / 3, -1), reduction="batchmean")
assert torch.allclose(distill_loss(s, t, y, 3.0, 1.0), ref), "does not match PyTorch's KL: check the direction, the average over examples and the factor T squared"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · A student that sees more than its labels
#
# The teacher below is a fixed function that gives three scores for a point in the plane. The student has 40 points. Their labels were drawn at random from the teacher's probabilities, so some of them are misleading.
#
# Write `train(lam, seed)`: build a student with `make_student()`, train it for 300 steps on all 40 points at once with Adam (learning rate 0.02) using your `distill_loss` with `T = 2`, and return the student.

# %%
def teacher(x):
    return torch.stack([2.0 * x[:, 0], 2.0 * x[:, 1], -1.5 * (x[:, 0] + x[:, 1])], dim=1)

gen = torch.Generator().manual_seed(4)
x_train = torch.randn(40, 2, generator=gen) * 1.2
y_train = torch.multinomial(teacher(x_train).softmax(-1), 1, generator=gen)[:, 0]
x_test = torch.randn(3000, 2, generator=gen) * 1.2

def make_student():
    return nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 3))

def train(lam, seed):
    torch.manual_seed(seed)
    ### BEGIN SOLUTION
    student = make_student()
    opt = torch.optim.Adam(student.parameters(), lr=0.02)
    t_logits = teacher(x_train)
    for _ in range(300):
        loss = distill_loss(student(x_train), t_logits, y_train, 2.0, lam)
        opt.zero_grad(); loss.backward(); opt.step()
    return student
    ### END SOLUTION

# %%
def agreement(student):
    with torch.no_grad():
        return (student(x_test).argmax(-1) == teacher(x_test).argmax(-1)).float().mean().item()

hard = np.mean([agreement(train(0.0, s)) for s in range(3)])
soft = np.mean([agreement(train(1.0, s)) for s in range(3)])
print(f"agreement with the teacher on new points: hard labels {hard:.3f}, teacher probabilities {soft:.3f}")
assert soft > hard + 0.05, "soft targets should clearly beat the noisy hard labels here"
assert soft > 0.9
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Near-duplicates
#
# Generated text repeats itself with small changes. Measure overlap with word pairs: the **bigrams** of a text are the set of its adjacent word pairs, in lower case. The similarity of two texts is the Jaccard index: bigrams in common divided by bigrams in either.
#
# - `similarity(a, b)` returns a number from 0 to 1. If neither text has any bigram, return 1.0 when the lower-cased texts are equal and 0.0 otherwise.
# - `dedupe(texts, limit)` goes through the list in order and keeps a text only if its similarity to **every** text kept so far is below `limit`.

# %%
def bigrams(text):
    w = text.lower().split()
    return set(zip(w, w[1:]))

def similarity(a, b):
    ### BEGIN SOLUTION
    A, B = bigrams(a), bigrams(b)
    if not A | B:
        return float(a.lower().split() == b.lower().split())
    return len(A & B) / len(A | B)
    ### END SOLUTION

def dedupe(texts, limit):
    ### BEGIN SOLUTION
    kept = []
    for t in texts:
        if all(similarity(t, k) < limit for k in kept):
            kept.append(t)
    return kept
    ### END SOLUTION

# %%
assert similarity("name three red fruits", "Name three red fruits") == 1.0, "ignore case"
assert abs(similarity("name three red fruits", "name three green fruits") - 1 / 5) < 1e-9, "1 shared pair out of 5 different ones"
assert similarity("hello", "hello") == 1.0 and similarity("hello", "goodbye") == 0.0
texts = ["write a poem about the sea", "write a short poem about the sea", "write a poem about the sea please", "explain why ice floats", "explain why ice floats on water"]
assert dedupe(texts, 1.01) == texts, "a limit above 1 keeps everything"
assert dedupe(texts, 0.58) == ["write a poem about the sea", "write a short poem about the sea", "explain why ice floats"], f"got {dedupe(texts, 0.58)}"
assert len(dedupe(texts, 0.3)) == 2
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Predict what a sample will lose
#
# A word has probability $p$. The chance that it does **not** appear in a sample of $n$ words is $(1 - p)^n$. So the expected number of different words that survive one generation is $\sum_i \big(1 - (1 - p_i)^n\big)$.
#
# - `expected_survivors(p, n)` computes that sum.
# - `next_generation(p, n, rng, real=None, share=0.0)` draws `n` words and returns the new estimated probabilities (counts divided by `n`). When `real` is given, `round(share * n)` of the words come from `real` and the rest from `p`.
#
# <details><summary>Hint</summary>
#
# `rng.multinomial(m, p)` draws `m` words and returns the count of each.
#
# </details>

# %%
def expected_survivors(p, n):
    ### BEGIN SOLUTION
    return float((1 - (1 - p) ** n).sum())
    ### END SOLUTION

def next_generation(p, n, rng, real=None, share=0.0):
    ### BEGIN SOLUTION
    n_real = round(share * n) if real is not None else 0
    counts = rng.multinomial(n - n_real, p)
    if n_real:
        counts = counts + rng.multinomial(n_real, real)
    return counts / n
    ### END SOLUTION

# %%
real = 1 / np.arange(1, 501); real /= real.sum()
rng = np.random.default_rng(0)
measured = np.mean([(next_generation(real, 1000, rng) > 0).sum() for _ in range(200)])
predicted = expected_survivors(real, 1000)
print(f"words that survive one generation of 1000: predicted {predicted:.1f}, measured {measured:.1f} of 500")
assert abs(predicted - measured) < 3, "prediction and simulation should agree"
q = next_generation(real, 1000, rng, real=real, share=0.2)
assert abs(q.sum() - 1) < 1e-9 and np.allclose(q * 1000, np.round(q * 1000)), "return counts divided by n, for exactly n words"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Collapse, and a guard
#
# Write `run(n, share, G, seed)`: start from `real`, apply `next_generation` `G` times with samples of `n` words and the given `share` of real data, and return the number of surviving words after **each** generation as a list of length `G`.
#
# Then choose `my_share`: the smallest multiple of 0.05 for which at least 250 of the 500 words survive after 30 generations with `n = 2000` and `seed = 0`. Find it with a loop, not by trial.

# %%
def run(n, share, G, seed):
    ### BEGIN SOLUTION
    rng, p, out = np.random.default_rng(seed), real, []
    for _ in range(G):
        p = next_generation(p, n, rng, real=real, share=share)
        out.append(int((p > 0).sum()))
    return out
    ### END SOLUTION

### BEGIN SOLUTION
my_share = next(s / 20 for s in range(21) if run(2000, s / 20, 30, 0)[-1] >= 250)
### END SOLUTION

# %%
alone = run(2000, 0.0, 30, 0)
assert len(alone) == 30 and all(a >= b for a, b in zip(alone, alone[1:])), "with no real data a lost word can never come back"
assert run(2000, my_share, 30, 0)[-1] >= 250, "your share does not keep 250 words"
assert my_share == 0 or run(2000, round(my_share - 0.05, 2), 30, 0)[-1] < 250, "a smaller share would do"
print(f"✓ Exercise 6   no real data: {alone[0]} words after 1 generation, {alone[-1]} after 30.  Real share needed for 250: {my_share:.2f}")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A teacher is certain on every training example: its top probability is always above 0.9999. What do its soft targets at `T = 1` offer over hard labels, and what could you do?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Almost nothing: they are nearly one-hot, and the interesting small probabilities are too small to affect the loss. Raise the temperature, so that the differences among the small scores become visible. Distilling on inputs the teacher was not trained on, where it is less certain, also helps.
# <!-- END SOLUTION -->
#
# **B.** Your judge model keeps only the highest-scored 10 percent of the generated data. Quality looks excellent. What might you have lost, and how would you check?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Variety. Judges tend to like typical, polished text, so unusual topics and styles are filtered out first. Compare the topics, lengths and vocabulary before and after filtering, and train on both a strictly and a loosely filtered version to see which student does better on a varied test set.
# <!-- END SOLUTION -->
#
# **C.** Someone claims that any use of synthetic data leads to model collapse. Is that right?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** No. Collapse is about repeatedly replacing the data with a model's own output and nothing else. One round of generation from a stronger teacher, filtered against something outside the model, and mixed with real data, is a different situation, and it is common in practice. The questions to ask are where new information enters the loop, and what is being filtered out.
# <!-- END SOLUTION -->
