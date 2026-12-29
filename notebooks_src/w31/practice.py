# %% [markdown]
# # Week 31 · Practice: rewards, comparisons and DPO
#
# Seven short exercises. You will write the update rule for a bandit, the loss of a reward model, the exact solution of the penalized problem, and DPO.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import math
import numpy as np
import torch
import torch.nn.functional as F

np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)

def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()

# %% [markdown]
# ## Exercise 1 · One policy-gradient step
#
# `theta` holds one score per action, and the policy is `softmax(theta)`. Write `pg_step(theta, action, reward, baseline, lr)`, which returns the **new** scores after one update:
#
# $$\theta + \eta\,(R - b)\,(\text{onehot}(a) - \pi_\theta)$$
#
# Do not modify `theta` in place.

# %%
def pg_step(theta, action, reward, baseline, lr):
    ### BEGIN SOLUTION
    grad = -softmax(theta)
    grad[action] += 1.0
    return theta + lr * (reward - baseline) * grad
    ### END SOLUTION

# %%
t0 = np.zeros(4)
t1 = pg_step(t0, action=1, reward=1.0, baseline=0.0, lr=0.4)
assert np.allclose(t0, 0), "do not change theta in place"
assert np.allclose(t1, [-0.1, 0.3, -0.1, -0.1]), f"with a uniform policy expected [-0.1, 0.3, -0.1, -0.1], got {t1}"
assert np.allclose(pg_step(t0, 1, 0.5, 0.5, 0.4), t0), "a reward equal to the baseline should change nothing"
assert softmax(pg_step(t0, 1, 0.0, 0.5, 0.4))[1] < 0.25, "a reward below the baseline should make the action less likely"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Train on a bandit
#
# Use `pg_step` to write `train_bandit(pay, steps, lr, rng)`. At each step: sample an action from the current policy with `rng.choice`, observe `pay[action] + 0.2 * rng.normal()`, update the scores, then update the baseline as a running average, `b += 0.05 * (reward - b)`, starting from 0. Return the final policy (probabilities).

# %%
def train_bandit(pay, steps, lr, rng):
    ### BEGIN SOLUTION
    theta, b = np.zeros(len(pay)), 0.0
    for _ in range(steps):
        a = rng.choice(len(pay), p=softmax(theta))
        reward = pay[a] + 0.2 * rng.normal()
        theta = pg_step(theta, a, reward, b, lr)
        b += 0.05 * (reward - b)
    return softmax(theta)
    ### END SOLUTION

# %%
finals = [train_bandit([0.1, 0.9, 0.4], 800, 0.2, np.random.default_rng(s)) for s in range(10)]
assert all(abs(f.sum() - 1) < 1e-9 for f in finals), "return probabilities"
wins = sum(int(np.argmax(f) == 1) for f in finals)
assert wins >= 9, f"the best action should win in almost every run, it won in {wins} of 10"
print("✓ Exercise 2   average final policy:", np.mean(finals, axis=0).round(2))

# %% [markdown]
# ## Exercise 3 · The reward model's loss
#
# Given two tensors of scores, `r_win` and `r_lose`, return the average of $-\log\sigma(r_{\text{win}} - r_{\text{lose}})$. It must stay finite when the difference is very negative.
#
# <details><summary>Hint</summary>
#
# `torch.log(torch.sigmoid(-200.))` is minus infinity. `F.logsigmoid` computes the same quantity safely.
#
# </details>

# %%
def preference_loss(r_win, r_lose):
    ### BEGIN SOLUTION
    return -F.logsigmoid(r_win - r_lose).mean()
    ### END SOLUTION

# %%
a, b = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])
assert abs(preference_loss(a, b).item() - math.log(2)) < 1e-6, "equal scores should give log 2"
assert torch.allclose(preference_loss(a + 100, b + 100), preference_loss(a, b)), "only differences should matter"
bad = preference_loss(torch.tensor([-500.0]), torch.tensor([500.0]))
assert torch.isfinite(bad) and abs(bad.item() - 1000) < 1e-2, "a confidently wrong score should give a large finite loss"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · The best policy on a leash
#
# For a finite set of replies with reference probabilities `ref` and rewards `r`, the policy that maximizes `E[r] - beta * KL(policy || ref)` is proportional to `ref * exp(r / beta)`.
#
# Write `best_policy(ref, r, beta)` (work with logarithms, so that a small beta does not overflow), `kl(p, q)`, and `objective(p, ref, r, beta)`.
#
# <details><summary>Hint</summary>
#
# `softmax(np.log(ref) + r / beta)`, because `p · e^c = e^(ln p + c)`: a factor moves into the exponent as a sum. In `kl`, treat terms with `p = 0` as zero: compute only where `p > 0`.
#
# </details>

# %%
def best_policy(ref, r, beta):
    ### BEGIN SOLUTION
    return softmax(np.log(ref) + r / beta)
    ### END SOLUTION

def kl(p, q):
    ### BEGIN SOLUTION
    m = p > 0
    return float((p[m] * (np.log(p[m]) - np.log(q[m]))).sum())
    ### END SOLUTION

def objective(p, ref, r, beta):
    ### BEGIN SOLUTION
    return float(p @ r) - beta * kl(p, ref)
    ### END SOLUTION

# %%
ref, r = np.array([0.5, 0.3, 0.15, 0.05]), np.array([0.0, 1.0, 2.0, 3.0])
assert np.allclose(best_policy(ref, r, 1e6), ref, atol=1e-4), "a very tight leash should leave the reference unchanged"
assert best_policy(ref, r, 0.01)[3] > 0.999, "a very loose leash should put everything on the highest reward"
star = best_policy(ref, r, 1.0)
rng = np.random.default_rng(0)
assert all(objective(rng.dirichlet(np.ones(4)), ref, r, 1.0) <= objective(star, ref, r, 1.0) + 1e-12 for _ in range(2000)), "2,000 random policies: none should beat yours"
print("✓ Exercise 4   best policy at beta = 1:", star.round(3), "  KL:", round(kl(star, ref), 3))

# %% [markdown]
# ## Exercise 5 · The log-probability of a reply
#
# `logits` has shape `(batch, time, vocab)`: the scores a model produced for input `ids[:, :-1]`. `ids` has shape `(batch, time + 1)`. `mask` has the shape of `ids`, with 1 for reply tokens and 0 for the prompt and the padding.
#
# Return a tensor of shape `(batch,)` with the **sum** of the log-probabilities of the reply tokens.
#
# <details><summary>Hint</summary>
#
# The target at position `t` is `ids[:, t + 1]`, so use `ids[:, 1:]` and `mask[:, 1:]`. `logp.gather(2, targets[..., None])` picks one number per position.
#
# </details>

# %%
def reply_logp(logits, ids, mask):
    ### BEGIN SOLUTION
    logp = logits.log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
    return (logp * mask[:, 1:]).sum(1)
    ### END SOLUTION

# %%
ids = torch.tensor([[1, 5, 2, 3], [1, 6, 4, 0]])
mask = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 0]])
uniform = torch.zeros(2, 3, 8)
assert torch.allclose(reply_logp(uniform, ids, mask), torch.tensor([-2 * math.log(8), -math.log(8)])), "with uniform scores each reply token costs log 8"
sharp = uniform.clone(); sharp[0, 1, 2] = 50.0; sharp[0, 2, 3] = 50.0
assert abs(reply_logp(sharp, ids, mask)[0].item()) < 1e-3, "a model that is certain of the right tokens gives log-probability 0: check the shift by one"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · The DPO loss
#
# You are given four tensors of reply log-probabilities: the model's for the chosen and the rejected reply, and the frozen reference's for the same two. Return `(loss, accuracy)`:
#
# - `loss` is the average DPO loss with strength `beta`,
# - `accuracy` is the share of pairs in which the chosen reply gained more log-probability than the rejected one.

# %%
def dpo(pi_w, pi_l, ref_w, ref_l, beta):
    ### BEGIN SOLUTION
    margin = (pi_w - ref_w) - (pi_l - ref_l)
    return -F.logsigmoid(beta * margin).mean(), (margin > 0).float().mean().item()
    ### END SOLUTION

# %%
rw, rl = torch.tensor([-10.0, -20.0]), torch.tensor([-12.0, -5.0])
loss0, _ = dpo(rw, rl, rw, rl, 0.3)
assert abs(loss0.item() - math.log(2)) < 1e-6, "a model equal to its reference has loss log 2, even when the rejected reply is far more likely"
loss1, acc1 = dpo(rw + 2, rl - 2, rw, rl, 0.5)
assert abs(loss1.item() - math.log(1 + math.exp(-2))) < 1e-5, "the margin is 4 here, times beta 0.5"
assert acc1 == 1.0
pw = rw.clone().requires_grad_(True)
dpo(pw, rl, rw, rl, 0.3)[0].backward()
assert (pw.grad < 0).all(), "raising the chosen log-probability should lower the loss"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · DPO on a policy you can see
#
# A "model" with six possible replies: six scores, turned into probabilities by softmax. The reference is given. The preference data say that a lower-numbered reply is always preferred to a higher-numbered one.
#
# Write `train_dpo(beta, steps)`: start from the reference's scores, use Adam with learning rate 0.05 on all pairs at once, and return the final probabilities as a NumPy array.
#
# Then predict before you run the check: for which beta does the policy move further, 0.1 or 2?

# %%
ref_scores = torch.tensor([0.0, 0.5, 1.0, 1.0, 0.5, 0.0])
pairs = torch.tensor([(i, j) for i in range(6) for j in range(i + 1, 6)])      # (chosen, rejected)

def train_dpo(beta, steps=150):
    ### BEGIN SOLUTION
    ref_logp = ref_scores.log_softmax(0)
    scores = ref_scores.clone().requires_grad_(True)
    opt = torch.optim.Adam([scores], lr=0.05)
    w, l = pairs[:, 0], pairs[:, 1]
    for _ in range(steps):
        logp = scores.log_softmax(0)
        loss, _ = dpo(logp[w], logp[l], ref_logp[w], ref_logp[l], beta)
        opt.zero_grad(); loss.backward(); opt.step()
    return scores.detach().softmax(0).numpy()
    ### END SOLUTION

# %%
p_ref = ref_scores.softmax(0).numpy()
loose, tight = train_dpo(0.1), train_dpo(2.0)
assert np.allclose(train_dpo(1.0, steps=0), p_ref, atol=1e-6), "with no steps you should get the reference back"
assert loose[0] > p_ref[0] and tight[0] > p_ref[0], "the most preferred reply should gain"
assert kl(loose, p_ref) > kl(tight, p_ref), "a smaller beta should let the policy move further"
print("reference:", p_ref.round(2)); print("beta 2.0 :", tight.round(2), " KL", round(kl(tight, p_ref), 2)); print("beta 0.1 :", loose.round(2), " KL", round(kl(loose, p_ref), 2))
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Judges in your comparison data tend to prefer longer replies, whatever the content. What will your tuned model do, and how would you find out?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It will write longer replies, because length is the easiest way to win. Track average length before and after tuning, compare win rates among pairs of similar length, and have people judge replies with a rubric that asks about content. Balancing the training pairs by length helps as well.
# <!-- END SOLUTION -->
#
# **B.** The DPO loss of run A (beta 0.1) is 0.60 and of run B (beta 1) is 0.20. Is run B better?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** You cannot tell. Beta multiplies the margin inside the loss, so the same margin gives different losses under different beta. Compare the models on something outside the loss: a held-out win rate, the distance from the reference, and samples you have read.
# <!-- END SOLUTION -->
#
# **C.** Why does the reward in RLHF include a penalty for moving away from the reference, when the whole point is to change the model?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The reward model is reliable only for replies like those it was trained on. Far from the reference it gives confident scores that mean little, and the policy will find and exploit them. The reference also holds everything the model knows about writing sensible text. The penalty allows change where the reward is large and discourages change for its own sake.
# <!-- END SOLUTION -->
