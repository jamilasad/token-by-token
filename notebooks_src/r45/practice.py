# %% [markdown]
# # Research week 45 · Practice: reinforcement learning for language models
#
# Six exercises, from one gradient to a reward you have to repair.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import numpy as np
import torch

np.random.seed(0)
torch.manual_seed(0)

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

# %% [markdown]
# ## Exercise 1 · The gradient of a log-probability
#
# A softmax policy has logits `theta`. Write `grad_log_pi(theta, a)`: the gradient of $\log \pi_\theta(a)$ with respect to `theta`.
#
# <details><summary>Hint</summary>
#
# $\log \pi(a) = \theta_a - \log \sum_k e^{\theta_k}$. Nudge one logit $\theta_i$ and add the slopes of the two terms.
#
# 1. **First term.** $\theta_a$ has the slope 1 if $i$ is the token $a$, and 0 if it is another token.
# 2. **Second term.** The slope of a logarithm is the slope of the inside divided by the inside. The inside is the sum, and only $e^{\theta_i}$ in it changes. So the slope is $e^{\theta_i} / \sum_k e^{\theta_k}$, which is $\pi(i)$. It has a minus sign in front.
#
# Do this for every $i$. You get one number for each logit.
#
# </details>

# %%
def grad_log_pi(theta, a):
    ### BEGIN SOLUTION
    g = -softmax(theta)
    g[a] += 1.0
    return g
    ### END SOLUTION

# %%
theta = np.array([0.3, -1.0, 0.8])
for a in range(3):
    num = np.zeros(3)
    for i in range(3):
        d = np.zeros(3); d[i] = 1e-5
        num[i] = (np.log(softmax(theta + d)[a]) - np.log(softmax(theta - d)[a])) / 2e-5
    assert np.allclose(grad_log_pi(theta, a), num, atol=1e-6), f"does not match a numerical derivative for action {a}"
avg = sum(softmax(theta)[a] * grad_log_pi(theta, a) for a in range(3))
assert np.allclose(avg, 0), "averaged over the policy this gradient must be zero"
print("✓ Exercise 1   and its average under the policy is zero, which is why a baseline adds no bias")

# %% [markdown]
# ## Exercise 2 · Estimate, with and without a baseline
#
# Write `estimate(theta, reward, n, baseline, rng)`. Draw `n` actions from the policy, and return the average of `(reward[a] - baseline) * grad_log_pi(theta, a)`.

# %%
def estimate(theta, reward, n, baseline, rng):
    ### BEGIN SOLUTION
    pi = softmax(theta)
    actions = rng.choice(len(theta), size=n, p=pi)
    return np.mean([(reward[a] - baseline) * grad_log_pi(theta, a) for a in actions], axis=0)
    ### END SOLUTION

# %%
reward = np.array([10.0, 11.0, 12.0])
pi = softmax(theta)
J = pi @ reward
exact_grad = pi * (reward - J)
rng = np.random.default_rng(0)
plain = np.array([estimate(theta, reward, 10, 0.0, rng) for _ in range(1500)])
based = np.array([estimate(theta, reward, 10, J, rng) for _ in range(1500)])
assert np.allclose(based.mean(0), exact_grad, atol=0.03), "with the baseline the average should match the exact gradient"
assert np.allclose(plain.mean(0), exact_grad, atol=0.35), "without the baseline the average should still be right"
print("spread without baseline", plain.std(0).round(2), "  with baseline", based.std(0).round(2))
assert (plain.std(0) > 4 * based.std(0)).all(), "the baseline should cut the spread by a large factor here"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The clipped objective
#
# Write `ppo_objective(logp, old_logp, adv, clip)` in PyTorch. All inputs have the same shape. Return the elementwise objective (to be **maximized**), without averaging:
#
# $$\min\left(\rho A,\ \text{clamp}(\rho, 1-\epsilon, 1+\epsilon)\, A\right), \qquad \rho = e^{\log\pi - \log\pi_{\text{old}}}$$

# %%
def ppo_objective(logp, old_logp, adv, clip=0.2):
    ### BEGIN SOLUTION
    ratio = (logp - old_logp).exp()
    return torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    ### END SOLUTION

# %%
def slope(ratio, adv):
    """Gradient of the objective with respect to logp."""
    old = torch.tensor(-1.0)
    logp = (old + torch.log(torch.tensor(ratio))).clone().requires_grad_(True)
    ppo_objective(logp, old, torch.tensor(adv)).backward()
    return logp.grad.item()

assert abs(slope(1.0, 2.0) - 2.0) < 1e-5, "at ratio 1 the gradient should be the advantage itself (REINFORCE)"
assert slope(1.5, 1.0) == 0.0, "good action, already raised past the clip: no further push"
assert slope(0.5, -1.0) == 0.0, "bad action, already lowered past the clip: no further push"
assert slope(0.5, 1.0) > 0, "good action whose probability fell: it must still be pushed back up"
assert slope(1.5, -1.0) < 0, "bad action whose probability rose: it must still be pushed down"
print("✓ Exercise 3   the clip stops progress that is already made, and never blocks a correction")

# %% [markdown]
# ## Exercise 4 · Group-relative advantages
#
# `rewards` has shape `(prompts, group)`. Write two functions that return advantages of the same shape:
#
# - `batch_adv`: subtract the mean of **all** rewards.
# - `group_adv`: for each row, subtract the row mean and divide by the row standard deviation (population version, `np.std`) plus `1e-6`.

# %%
def batch_adv(rewards):
    ### BEGIN SOLUTION
    return rewards - rewards.mean()
    ### END SOLUTION

def group_adv(rewards):
    ### BEGIN SOLUTION
    m = rewards.mean(axis=1, keepdims=True)
    s = rewards.std(axis=1, keepdims=True)
    return (rewards - m) / (s + 1e-6)
    ### END SOLUTION

# %%
rewards = np.array([[1.0, 1.0, 0.8, 1.0],      # an easy prompt: 0.8 is the worst answer here
                    [0.0, 0.2, 0.0, 0.0],      # a hard prompt: 0.2 is the best answer here
                    [0.5, 0.5, 0.5, 0.5]])     # everyone did the same
b, g = batch_adv(rewards), group_adv(rewards)
assert np.allclose(g[:2].mean(axis=1), 0, atol=1e-9) and np.allclose(g[:2].std(axis=1), 1, atol=1e-4), "each row should have mean 0 and spread 1"
assert np.allclose(g[2], 0), "a group in which all rewards are equal teaches nothing"
assert b[0, 2] > 0 and b[1, 1] < 0, "check batch_adv: it subtracts one number from everything"
assert g[0, 2] < 0 and g[1, 1] > 0, "check group_adv: it should compare answers to the same prompt"
print(f"batch baseline praises the worst easy answer ({b[0, 2]:+.2f})"
      f" and blames the best hard one ({b[1, 1]:+.2f})")
print("group baseline does the opposite:             "
      f"{g[0, 2]:+.2f} and {g[1, 1]:+.2f}")
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · A complete training loop
#
# The policy is a table of logits of shape `(prompts, answers)`: 20 prompts, 6 possible answers each. Some prompts are easy (most answers score well) and some hard. Write `train_policy(R, adv_fn, steps, group, lr, seed)`:
#
# 1. start from `theta = zeros`,
# 2. at each step sample `group` answers for **every** prompt from the current policy,
# 3. look up the rewards `R[prompt, answer]`, turn them into advantages with `adv_fn`,
# 4. add `lr * (average over the group of advantage * gradient of log pi)` to each prompt's logits.
#
# Return the final expected reward, averaged over prompts.
#
# <details><summary>Hint</summary>
#
# For one prompt: `for k in range(group): grad[i] += A[i, k] * grad_log_pi(theta[i], actions[i, k])`. A double loop is fast enough. Draw the actions of prompt `i` with `rng.choice(6, size=group, p=softmax(theta[i]))`.
#
# </details>

# %%
def train_policy(R, adv_fn, steps, group, lr, seed):
    ### BEGIN SOLUTION
    rng = np.random.default_rng(seed)
    P, K = R.shape
    theta = np.zeros((P, K))
    for _ in range(steps):
        pi = softmax(theta)
        actions = np.array([rng.choice(K, size=group, p=pi[i]) for i in range(P)])
        A = adv_fn(np.take_along_axis(R, actions, axis=1))
        one_hot = np.eye(K)[actions]                                   # (P, group, K)
        theta += lr * (A[..., None] * (one_hot - pi[:, None, :])).mean(axis=1)
    return float((softmax(theta) * R).sum(axis=1).mean())
    ### END SOLUTION

# %%
gen = np.random.default_rng(1)
difficulty = np.linspace(0, 3, 20)[:, None]                 # each prompt has its own offset
R = difficulty + 0.3 * gen.random((20, 6))                  # answers to one prompt differ by at most 0.3
best = R.max(axis=1).mean()
start = R.mean()
def gain(adv_fn, lr):
    return np.mean([(train_policy(R, adv_fn, 100, 8, lr, s) - start) / (best - start) for s in range(3)])
batch_gain = max(gain(batch_adv, lr) for lr in (0.3, 1.0, 3.0))
group_gain = max(gain(group_adv, lr) for lr in (0.3, 1.0, 3.0))
print(f"share of the possible improvement:  batch baseline {batch_gain:.2f}"
      f"   group baseline {group_gain:.2f}   (best of three learning rates each)")
assert group_gain > 0.8, "with group advantages the policy should get most of the way to the best answers"
assert group_gain > batch_gain + 0.1, "with prompts this different, a baseline per prompt should win clearly"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Close the loophole
#
# A team trains a model to shorten a list of numbers by removing duplicates: `[3, 1, 3, 2]` should become `[3, 1, 2]` (first occurrences, original order).
#
# Their checker is below. A checker is the program that gives the reward. This one pays full reward to outputs nobody wants.
#
# 1. Write `exploit(inp)`: return an output that gets reward 1 from `weak_reward` for **every** input but is wrong for nearly all of them.
# 2. Write `strong_reward(inp, out)`: 1.0 for exactly the right outputs and 0.0 for the rest. Do it by checking **properties**, as you would if no reference answer were available: no duplicates, nothing invented, nothing missing, order kept.

# %%
def weak_reward(inp, out):
    no_duplicates = len(set(out)) == len(out)
    not_longer = len(out) <= len(inp)
    return float(no_duplicates and not_longer)

def exploit(inp):
    ### BEGIN SOLUTION
    return []                       # an empty list has no duplicates and is not longer
    ### END SOLUTION

def strong_reward(inp, out):
    ### BEGIN SOLUTION
    no_duplicates = len(set(out)) == len(out)
    same_items = set(out) == set(inp)             # nothing invented, nothing missing
    if not (no_duplicates and same_items):
        return 0.0
    first_seen = [inp.index(x) for x in out]
    return float(first_seen == sorted(first_seen))
    ### END SOLUTION

# %%
gen = np.random.default_rng(0)
wrong = 0
for _ in range(200):
    inp = gen.integers(0, 6, size=gen.integers(1, 8)).tolist()
    truth = list(dict.fromkeys(inp))
    hack = exploit(inp)
    assert weak_reward(inp, hack) == 1.0, "the exploit must earn full reward from the weak checker"
    wrong += hack != truth
    assert strong_reward(inp, truth) == 1.0, f"strong_reward rejects the correct output for {inp}"
    assert strong_reward(inp, hack) == float(hack == truth), f"strong_reward accepts the exploit for {inp}"
    for _ in range(5):                                       # random attempts must be judged correctly too
        guess = gen.integers(0, 6, size=gen.integers(0, 6)).tolist()
        assert strong_reward(inp, guess) == float(guess == truth), f"wrong verdict for input {inp}, output {guess}"
    if len(truth) > 1:
        assert strong_reward(inp, truth[::-1]) == 0.0, "order must be kept"
assert wrong > 180, "the exploit should be wrong nearly always"
print(f"✓ Exercise 6   the exploit was wrong on {wrong} of 200 inputs"
      " and always got full reward")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Subtracting the same number from every reward leaves the expected gradient unchanged. Could the baseline depend on the prompt? On the action that was sampled?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It may depend on anything known before the action is chosen, such as the prompt or the text so far, because for a fixed state the average of the gradient of the log-probability is still zero. It may not depend on the action: then it no longer factors out of the average, and the gradient becomes biased.
# <!-- END SOLUTION -->
#
# **B.** You train with a checker for programming problems: the reward is 1 when the visible tests pass. The training reward keeps rising, and the pass rate on hidden tests stopped rising a while ago. What do you suspect, and what do you do first?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The model is probably passing visible tests by means that do not generalize, for example special-casing their inputs. First read a sample of high-reward outputs that fail the hidden tests. Then change the reward (more tests, randomized inputs, no access to the test files) and consider going back to the saved model where the hidden pass rate was highest.
# <!-- END SOLUTION -->
#
# **C.** Every response in a group gets reward 0. What does the group-relative update do for this prompt, and what could you change so that the prompt becomes useful?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** All advantages are zero, so the prompt contributes nothing. You could draw more responses per prompt, start with easier versions of the problem and move up, or add partial credit. Partial credit has a price: it only stands in for the goal, and training finds such gaps.
# <!-- END SOLUTION -->
