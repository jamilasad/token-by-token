# %% [markdown]
# # Research week 47 · Practice: alignment and safety
#
# Six exercises on defenses and on measuring them honestly.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import numpy as np
import torch
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · How bad can a small change be?
#
# A linear classifier computes $w \cdot x + b$. An attacker may change every input by at most `eps`. Write `worst_change(w, eps)`: the vector of allowed changes that **lowers** the score the most, and `score_drop(w, eps)`: by how much the score falls.
#
# <details><summary>Hint</summary>
#
# Each input contributes $w_i \delta_i$. With $|\delta_i| \le \epsilon$, the most negative contribution has the opposite sign of $w_i$ and full size.
#
# </details>

# %%
def worst_change(w, eps):
    ### BEGIN SOLUTION
    return -eps * np.sign(w)
    ### END SOLUTION

def score_drop(w, eps):
    ### BEGIN SOLUTION
    return eps * np.abs(w).sum()
    ### END SOLUTION

# %%
r = np.random.default_rng(0)
w = r.normal(size=50)
delta = worst_change(w, 0.1)
assert np.abs(delta).max() <= 0.1 + 1e-12, "a change is larger than eps"
assert np.isclose(-(w @ delta), score_drop(w, 0.1)), "the two functions disagree"
for _ in range(200):
    other = r.uniform(-0.1, 0.1, 50)
    assert w @ other >= w @ delta - 1e-12, "found a more damaging change than yours"
for d in (10, 1000):
    u = np.ones(d) / np.sqrt(d)                                 # a weight vector of length 1 in every case
    print(f"d = {d:4d}   worst-case drop {score_drop(u, 0.1):.2f}"
          f"   typical drop from random changes {np.abs((r.choice([-0.1, 0.1], (500, d)) @ u)).mean():.2f}")
assert np.isclose(score_drop(np.ones(1000) / np.sqrt(1000), 0.1), 0.1 * np.sqrt(1000)), "check score_drop"
print("✓ Exercise 1   the worst case grows with the number of inputs, random change does not")

# %% [markdown]
# ## Exercise 2 · A gradient-sign attack in PyTorch
#
# Write `sign_attack(model, x, y, eps)` for a classifier that outputs logits. Return inputs of the same shape, moved by exactly `eps` per coordinate in the direction that **increases** the cross-entropy loss. The result must not carry a gradient, and the model's own `.grad` fields must stay untouched.
#
# <details><summary>Hint</summary>
#
# `x = x.clone().requires_grad_(True)`, then `torch.autograd.grad(loss, x)`. Unlike `loss.backward()`, it does not write into the parameters.
#
# </details>

# %%
def sign_attack(model, x, y, eps):
    ### BEGIN SOLUTION
    x = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x + eps * grad.sign()).detach()
    ### END SOLUTION

# %%
torch.manual_seed(0)
X = torch.randn(400, 20); Y = (X.sum(1) > 0).long()
net = torch.nn.Sequential(torch.nn.Linear(20, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2))
opt = torch.optim.Adam(net.parameters(), 1e-2)
for _ in range(150):
    loss = F.cross_entropy(net(X), Y); opt.zero_grad(); loss.backward(); opt.step()
opt.zero_grad()
X_adv = sign_attack(net, X, Y, 0.3)
accuracy = lambda x: (net(x).argmax(1) == Y).float().mean().item()
assert X_adv.shape == X.shape and not X_adv.requires_grad, "return a detached tensor of the same shape"
assert torch.allclose((X_adv - X).abs().max(), torch.tensor(0.3), atol=1e-5), "no coordinate may move by more than eps"
assert all(p.grad is None or p.grad.abs().sum() == 0 for p in net.parameters()), "the attack left gradients in the model"
assert accuracy(X_adv) < accuracy(X) - 0.2, "the attack should hurt accuracy clearly"
print(f"✓ Exercise 2   accuracy {accuracy(X):.2f} clean,"
      f" {accuracy(X_adv):.2f} attacked")

# %% [markdown]
# ## Exercise 3 · What does an alarm mean?
#
# A monitor gives each transcript a suspicion score, and raises an alarm above a threshold. Write `monitor_report(scores_ok, scores_bad, threshold, base_rate)` returning three numbers:
#
# - the **detection rate**: share of bad transcripts that raise an alarm,
# - the **false-alarm rate**: share of good transcripts that raise an alarm,
# - the **precision**: of all alarms, the share that are truly bad, when a fraction `base_rate` of real traffic is bad. Return 0 if there are no alarms.
#
# <details><summary>Hint</summary>
#
# Alarms from bad traffic: `base_rate * detection`. Alarms from good traffic: `(1 - base_rate) * false_alarm`. This is Bayes' rule from week 5.
#
# </details>

# %%
def monitor_report(scores_ok, scores_bad, threshold, base_rate):
    ### BEGIN SOLUTION
    detection = np.mean(scores_bad > threshold)
    false_alarm = np.mean(scores_ok > threshold)
    hits, misfires = base_rate * detection, (1 - base_rate) * false_alarm
    precision = hits / (hits + misfires) if hits + misfires > 0 else 0.0
    return detection, false_alarm, precision
    ### END SOLUTION

# %%
r = np.random.default_rng(0)
ok, bad = r.normal(0, 1, 200_000), r.normal(3, 1, 200_000)
d, f, p = monitor_report(ok, bad, 2.0, base_rate=0.001)
print(f"threshold 2.0, one bad transcript in a thousand:  detection {d:.2f}"
      f"   false alarms {f:.3f}   precision {p:.3f}")
assert 0.83 < d < 0.85 and 0.021 < f < 0.025, "check the two rates"
assert 0.03 < p < 0.045, "at this base rate nearly all alarms should be false"
assert monitor_report(ok, bad, 2.0, base_rate=0.5)[2] > 0.95, "with half of traffic bad, precision should be high"
assert monitor_report(ok, bad, 99.0, base_rate=0.1) == (0.0, 0.0, 0.0), "no alarms: return zeros"
print("✓ Exercise 3   a good detector of a rare event still raises mostly false alarms")

# %% [markdown]
# ## Exercise 4 · Zero failures in n tries
#
# You run a dangerous-capability evaluation `n` times and see no failure. The true failure rate could still be above zero. Find the largest rate `p` for which "no failure in `n` independent tries" would still happen with probability 5 percent. Write `upper_bound(n)`.
#
# <details><summary>Hint</summary>
#
# Solve $(1-p)^n = 0.05$ for $p$.
#
# </details>

# %%
def upper_bound(n, confidence=0.95):
    ### BEGIN SOLUTION
    return 1 - (1 - confidence) ** (1 / n)
    ### END SOLUTION

# %%
for n in (10, 100, 1000):
    p = upper_bound(n)
    assert np.isclose((1 - p) ** n, 0.05), f"check the equation for n = {n}"
    print(f"0 failures in {n:4d} tries: the failure rate could still be"
          f" as high as {p:.4f}   (3/n = {3 / n:.4f})")
assert abs(upper_bound(1000) - 0.003) < 1e-4
print("✓ Exercise 4   the rule of thumb is 3 divided by n, and it assumes your tries resemble real use")

# %% [markdown]
# ## Exercise 5 · A probe that means something
#
# The arrays below hold activations (numbers inside the model) of a pretend model for 600 inputs. Feature `A` really is written in the activations. Feature `B` is random and unrelated to them.
#
# Write `probe_accuracy(acts, labels, n_train)`: fit a linear probe by ridge regression on the first `n_train` rows, with labels mapped to -1 and +1 and a penalty of 1.0, and return the accuracy on the **remaining** rows. The formula for such a fit has an inverse in it. A short box on the inverse and on `solve` is in research week 42 (practice notebook, exercise 5).
#
# Then write `probe_with_control(acts, labels, n_train, rng)`: return the probe's accuracy minus the accuracy of the same probe fitted on **shuffled** labels. The lesson used a different control: an untrained network.

# %%
def probe_accuracy(acts, labels, n_train):
    ### BEGIN SOLUTION
    A, B = acts[:n_train], acts[n_train:]
    mean = A.mean(0)
    y = 2.0 * labels[:n_train] - 1
    w = np.linalg.solve((A - mean).T @ (A - mean) + np.eye(acts.shape[1]), (A - mean).T @ (y - y.mean()))
    pred = (B - mean) @ w + y.mean() > 0
    return float((pred == (labels[n_train:] == 1)).mean())
    ### END SOLUTION

def probe_with_control(acts, labels, n_train, rng):
    ### BEGIN SOLUTION
    return probe_accuracy(acts, labels, n_train) - probe_accuracy(acts, rng.permutation(labels), n_train)
    ### END SOLUTION

# %%
r = np.random.default_rng(0)
feat_a, feat_b = r.integers(0, 2, 600), r.integers(0, 2, 600)
acts = r.normal(size=(600, 100)) + 2.5 * np.outer(feat_a, r.normal(size=100) / 10)
acc_a, acc_b = probe_accuracy(acts, feat_a, 300), probe_accuracy(acts, feat_b, 300)
print(f"held-out probe accuracy:  A {acc_a:.2f}   B {acc_b:.2f}")
assert acc_a > 0.75 and 0.38 < acc_b < 0.62, "A should be readable and B should be at chance. Did you test on held-out rows?"
gap_a, gap_b = probe_with_control(acts, feat_a, 300, np.random.default_rng(1)), probe_with_control(acts, feat_b, 300, np.random.default_rng(1))
assert gap_a > 0.2 and abs(gap_b) < 0.15, "the gap to the shuffled control should be large for A and small for B"
print(f"✓ Exercise 5   gap to control:  A {gap_a:+.2f}   B {gap_b:+.2f}")

# %% [markdown]
# ## Exercise 6 · Edit a fact, then audit the edit
#
# Write `edit(W, k, v)`: the plain rank-one edit that makes `W @ k` equal `v`. Then write `audit(W_old, W_new, K_others)`: for each row of `K_others`, the length of the change in its output. Before you run the check, predict: which other keys change most?

# %%
def edit(W, k, v):
    ### BEGIN SOLUTION
    return W + np.outer(v - W @ k, k) / (k @ k)
    ### END SOLUTION

def audit(W_old, W_new, K_others):
    ### BEGIN SOLUTION
    return np.linalg.norm(K_others @ (W_new - W_old).T, axis=1)
    ### END SOLUTION

# %%
r = np.random.default_rng(3)
W = r.normal(size=(4, 16)); k = r.normal(size=16); v = r.normal(size=4)
W2 = edit(W, k, v)
assert np.allclose(W2 @ k, v), "the edited key should return the new value"
assert np.linalg.matrix_rank(W2 - W) == 1, "the change should have rank one"
others = r.normal(size=(200, 16)); others /= np.linalg.norm(others, axis=1, keepdims=True)
change = audit(W, W2, others)
overlap = np.abs(others @ k)
assert change.shape == (200,), "one number per key"
assert np.corrcoef(change, overlap)[0, 1] > 0.999, "the damage should be proportional to the overlap with the edited key"
orth = others[0] - (others[0] @ k) / (k @ k) * k
assert audit(W, W2, orth[None])[0] < 1e-10, "a key at a right angle to k should not change at all"
print("✓ Exercise 6   the side effect on a key is proportional to its dot product with the edited key")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A model scores badly on an evaluation of a risky skill. List two explanations other than "it cannot do it", and one test for each.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The evaluation may have asked badly: try better prompts, worked examples, tools, or a short round of fine-tuning on the skill, and see whether the score jumps. Or the model may recognize the evaluation and behave differently: compare with inputs that look like ordinary use, and look for an internal signal that tracks the evaluation context. Neither test can prove the absence of the skill. They make the claim harder to be wrong about.
# <!-- END SOLUTION -->
#
# **B.** A team proposes to train the model against the probe that detects deception, so that the probe stays quiet. What could go wrong?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The training may remove what the probe can see and leave the behavior in place, encoded in some other way. Then the monitor reports that all is well and has lost its value. Many researchers therefore argue for keeping some detectors out of the training signal, to have an independent check.
# <!-- END SOLUTION -->
#
# **C.** In the grid example, giving the agent varied goals fixed the misgeneralization. Why is "vary everything" not a complete answer for a language model?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** You can only vary the features you thought of. A language model's inputs differ in countless ways, and the ones that separate the intended goal from the learned one may never occur to you, or may appear only after release. Variation helps, and it has to be combined with monitoring and with tests designed by people who are trying to find the gap.
# <!-- END SOLUTION -->
