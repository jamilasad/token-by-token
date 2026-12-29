# %% [markdown]
# # Research week 48 · Practice: from a vague idea to a small experiment
#
# Six exercises. The first four are tools for planning. The last two take one vague idea all the way to a decision.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
np.random.seed(0)

# %% [markdown]
# ## Exercise 1 · Measure forgetting
#
# `acc[i, j]` is the accuracy on task `j` after training on tasks `0..i` in order. Write `forgetting(acc)`: for every task except the last, the **best** accuracy it ever had minus its **final** accuracy, averaged over those tasks. Write `final_average(acc)`: the average accuracy over all tasks at the end.

# %%
def forgetting(acc):
    ### BEGIN SOLUTION
    T = len(acc)
    return float(np.mean([acc[:, j].max() - acc[-1, j] for j in range(T - 1)]))
    ### END SOLUTION

def final_average(acc):
    ### BEGIN SOLUTION
    return float(acc[-1].mean())
    ### END SOLUTION

# %%
acc = np.array([[0.9, 0.2, 0.3],
                [0.5, 0.8, 0.3],
                [0.4, 0.6, 0.9]])
assert np.isclose(forgetting(acc), 0.35), "task 0 lost 0.5 and task 1 lost 0.2, so the average is 0.35"
assert np.isclose(final_average(acc), (0.4 + 0.6 + 0.9) / 3)
frozen = np.array([[0.9, 0.2, 0.3]] * 3)
print("a model that never learns the later tasks:  "
      f"forgetting {forgetting(frozen):.2f},  final average {final_average(frozen):.2f}")
assert forgetting(frozen) == 0
print("✓ Exercise 1   zero forgetting is easy if you stop learning, so always report both numbers")

# %% [markdown]
# ## Exercise 2 · How many examples does it take?
#
# Given example counts `ns` (increasing) and accuracies `accs`, write `examples_needed(ns, accs, target)`: the number of examples at which the curve first reaches `target`, interpolating linearly in `log(n)` between the two neighboring points. Return `np.inf` if it never does, and `ns[0]` if the first point is already there.

# %%
def examples_needed(ns, accs, target):
    ### BEGIN SOLUTION
    ns, accs = np.asarray(ns, float), np.asarray(accs, float)
    above = np.flatnonzero(accs >= target)
    if len(above) == 0:
        return np.inf
    i = above[0]
    if i == 0:
        return float(ns[0])
    t = (target - accs[i - 1]) / (accs[i] - accs[i - 1])
    return float(np.exp(np.log(ns[i - 1]) + t * np.log(ns[i] / ns[i - 1])))
    ### END SOLUTION

# %%
ns = [10, 100, 1000]
assert np.isclose(examples_needed(ns, [0.5, 0.7, 0.9], 0.7), 100), "an exact hit should return that point"
assert np.isclose(examples_needed(ns, [0.5, 0.7, 0.9], 0.8), 10 ** 2.5), "halfway in accuracy is halfway in log(n)"
assert examples_needed(ns, [0.5, 0.7, 0.9], 0.95) == np.inf and examples_needed(ns, [0.5, 0.7, 0.9], 0.4) == 10
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · What reliability does a long task demand?
#
# Write `needed_step_accuracy(n_steps, goal)`: the per-step success probability needed to finish `n_steps` independent steps with probability `goal`. Then write `effective_accuracy(p, catch)`: the probability that a step ends up right when a wrong step is noticed with probability `catch` and may then be tried **once** more.

# %%
def needed_step_accuracy(n_steps, goal):
    ### BEGIN SOLUTION
    return goal ** (1 / n_steps)
    ### END SOLUTION

def effective_accuracy(p, catch):
    ### BEGIN SOLUTION
    return p + (1 - p) * catch * p
    ### END SOLUTION

# %%
assert np.isclose(needed_step_accuracy(100, 0.5) ** 100, 0.5)
assert np.isclose(effective_accuracy(0.9, 0.0), 0.9) and np.isclose(effective_accuracy(0.9, 1.0), 0.99)
r = np.random.default_rng(0)
first, seen, second = r.random(200_000) < 0.8, r.random(200_000) < 0.6, r.random(200_000) < 0.8
assert abs((first | (seen & second)).mean() - effective_accuracy(0.8, 0.6)) < 0.005, "does not match a simulation"
for n in (10, 100):
    print(f"{n:3d} steps, finished 80% of the time: each step must be right with "
          f"probability {needed_step_accuracy(n, 0.8):.4f}")
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Can your experiment see the effect?
#
# You will compare two methods with `seeds` runs each. Single runs of one method vary with standard deviation `sd`. The difference of the two averages varies too. Its standard error is $\sqrt{2\,sd^2/seeds}$.
#
# How large must a true difference be, so that you usually see it? Count in standard errors:
#
# - **1.96 to rule out luck.** Without any true difference, 95 of 100 measured differences lie within 1.96 standard errors of zero. So yours has to be larger.
# - **0.84 to find a real effect in 80 of 100 tries.** Your measured difference falls a little above or below the true one. In 80 of 100 tries it is above it, or at most 0.84 standard errors below it.
#
# Together this is 1.96 + 0.84 = 2.8. Write `detectable(sd, seeds)`: 2.8 times the standard error of the difference.
#
# Then write `seeds_for(sd, effect)`: the smallest whole number of seeds for which `detectable` is at most `effect`.

# %%
def detectable(sd, seeds):
    ### BEGIN SOLUTION
    return 2.8 * np.sqrt(2 * sd ** 2 / seeds)
    ### END SOLUTION

def seeds_for(sd, effect):
    ### BEGIN SOLUTION
    return int(np.ceil(2 * (2.8 * sd / effect) ** 2 - 1e-9))
    ### END SOLUTION

# %%
for sd, effect in [(0.01, 0.02), (0.01, 0.01), (0.03, 0.01)]:
    k = seeds_for(sd, effect)
    print(f"run-to-run spread {sd:.2f}, effect to detect {effect:.2f}:"
          f"  {k:3d} seeds per method")
    assert detectable(sd, k) <= effect + 1e-9 and (k == 1 or detectable(sd, k - 1) > effect), "not the smallest number of seeds"
r = np.random.default_rng(0)
k = seeds_for(1.0, 1.0)
a, b = r.normal(0, 1, (4000, k)), r.normal(1.0, 1, (4000, k))
found = ((b.mean(1) - a.mean(1)) > 1.96 * np.sqrt(2 / k)).mean()
print(f"simulated: with {k} seeds a true effect of one standard deviation is found "
      f"{100 * found:.0f}% of the time")
assert 0.75 < found < 0.85, "the rule should give about 80 percent"
print("✓ Exercise 4   half the effect needs four times the seeds")

# %% [markdown]
# ## Exercise 5 · From a vague idea to a hypothesis
#
# The vague idea: *"Replay seems good for forgetting."* It cannot be wrong, so it cannot be tested.
#
# Fill in the dictionary with a hypothesis about the toy setup below. The keys:
#
# - `metric`: a string that names what is measured,
# - `comparison`: a string that names the baseline,
# - `buffer_fraction`: the share of old data you may store (at most 0.1),
# - `min_recovery`: the smallest share of the lost accuracy that must come back for you to call it a success (between 0 and 1),
# - `max_cost`: the largest loss on the new task you accept, in accuracy (for example 0.02),
# - `seeds`: number of seeds (3 to 5 here).
#
# Then write `decide(h, before, naive_old, replay_old, naive_new, replay_new)`. Each argument after `h` is an array with one accuracy per seed. Return `"supported"` if the **average** recovery is at least `min_recovery` and the average cost on the new task is at most `max_cost`, else `"not supported"`. Recovery is `(replay_old - naive_old) / (before - naive_old)`, computed from the averages. If naive training lost less than 0.05 on the old task, return `"no test"`: there was nothing to recover.
#
# <details><summary>Hint</summary>
#
# Choose your numbers **before** you run exercise 6. If you change them afterwards, say so in the write-up. There is no single right choice.
#
# </details>

# %%
hypothesis = {}
### BEGIN SOLUTION
hypothesis = {
    "metric": "test accuracy on the old task after training on the new one",
    "comparison": "the same training without a replay buffer",
    "buffer_fraction": 0.05,
    "min_recovery": 0.5,
    "max_cost": 0.02,
    "seeds": 3,
}
### END SOLUTION

def decide(h, before, naive_old, replay_old, naive_new, replay_new):
    ### BEGIN SOLUTION
    lost = np.mean(before) - np.mean(naive_old)
    if lost < 0.05:
        return "no test"
    recovery = (np.mean(replay_old) - np.mean(naive_old)) / lost
    cost = np.mean(naive_new) - np.mean(replay_new)
    return "supported" if recovery >= h["min_recovery"] and cost <= h["max_cost"] else "not supported"
    ### END SOLUTION

# %%
h = hypothesis
assert set(h) >= {"metric", "comparison", "buffer_fraction", "min_recovery", "max_cost", "seeds"}, "a key is missing"
assert 0 < h["buffer_fraction"] <= 0.1 and 0 < h["min_recovery"] <= 1 and h["max_cost"] >= 0 and 3 <= h["seeds"] <= 5
test_h = dict(h, min_recovery=0.5, max_cost=0.02)
one = lambda v: np.array([v, v])
assert decide(test_h, one(0.8), one(0.4), one(0.7), one(0.8), one(0.79)) == "supported"
assert decide(test_h, one(0.8), one(0.4), one(0.5), one(0.8), one(0.80)) == "not supported", "only a quarter was recovered"
assert decide(test_h, one(0.8), one(0.4), one(0.8), one(0.8), one(0.70)) == "not supported", "the cost on the new task is too high"
assert decide(test_h, one(0.8), one(0.78), one(0.8), one(0.8), one(0.8)) == "no test", "nothing was forgotten"
print("✓ Exercise 5   the rule can say yes, no and 'this experiment cannot tell'")

# %% [markdown]
# ## Exercise 6 · Run the smallest experiment
#
# The tasks and a training function are given. Write `experiment(h)`. For every seed:
#
# 1. build a network with `new_net(seed)` and train it on `A`; record its accuracy on `A_test` (`before`),
# 2. copy it twice; train one copy on `B` alone, and the other on `B` with a buffer holding the first `buffer_fraction` of `A`,
# 3. record the accuracy of both on `A_test` (`naive_old`, `replay_old`) and `B_test` (`naive_new`, `replay_new`).
#
# Return a dictionary of arrays with those five names.

# %%
def make_task(k, n, seed, d=20):
    rule, data = torch.Generator().manual_seed(500 + k), torch.Generator().manual_seed(1000 * k + seed)
    W, V, center = torch.randn(d, 30, generator=rule), torch.randn(30, 4, generator=rule), 0.7 * torch.randn(d, generator=rule)
    z = torch.randn(n, d, generator=data)
    return z + center, (torch.tanh(z @ W / 3) @ V).argmax(1)

A, B, A_test, B_test = make_task(0, 2000, 0), make_task(1, 2000, 0), make_task(0, 2000, 1), make_task(1, 2000, 1)

def new_net(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(20, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 4))

def accuracy(net, task):
    return (net(task[0]).argmax(1) == task[1]).float().mean().item()

def train(net, data, buffer=None, steps=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for _ in range(steps):
        i = torch.randint(0, len(data[0]), (128,), generator=g)
        loss = F.cross_entropy(net(data[0][i]), data[1][i])
        if buffer is not None:
            j = torch.randint(0, len(buffer[0]), (64,), generator=g)
            loss = loss + F.cross_entropy(net(buffer[0][j]), buffer[1][j])
        opt.zero_grad(); loss.backward(); opt.step()

def experiment(h):
    ### BEGIN SOLUTION
    names = ["before", "naive_old", "replay_old", "naive_new", "replay_new"]
    out = {n: [] for n in names}
    size = int(h["buffer_fraction"] * len(A[0]))
    buffer = (A[0][:size], A[1][:size])
    for seed in range(h["seeds"]):
        net = new_net(seed)
        train(net, A, seed=seed)
        out["before"].append(accuracy(net, A_test))
        naive, replay = copy.deepcopy(net), copy.deepcopy(net)
        train(naive, B, seed=seed)
        train(replay, B, buffer=buffer, seed=seed)
        out["naive_old"].append(accuracy(naive, A_test)); out["replay_old"].append(accuracy(replay, A_test))
        out["naive_new"].append(accuracy(naive, B_test)); out["replay_new"].append(accuracy(replay, B_test))
    return {n: np.array(v) for n, v in out.items()}
    ### END SOLUTION

# %%
results = experiment(hypothesis)
assert set(results) == {"before", "naive_old", "replay_old", "naive_new", "replay_new"}, "return the five named arrays"
assert all(len(v) == hypothesis["seeds"] for v in results.values()), "one entry per seed"
assert results["before"].mean() > 0.6, "the network should learn task A first"
assert results["naive_old"].mean() < results["before"].mean() - 0.1, "naive training should forget: did you copy the network?"
assert results["replay_old"].mean() > results["naive_old"].mean(), "the buffer should help the old task"
for name, v in results.items():
    print(f"{name:<11} mean {v.mean():.3f}   per seed {v.round(3).tolist()}")
print("verdict on the hypothesis:", decide(hypothesis, **results))
print("✓ Exercise 6   whatever the verdict says, you can now write it down with its conditions")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Your experiment came out just short of your limit for success. A friend suggests lowering `min_recovery` a little and reporting success. What do you do?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Report the limit you set, the result, and that it fell short, and add the measured recovery with its spread. The number is informative either way. If you think the limit was badly chosen, say so and test a new one on fresh seeds or new tasks, since moving the limit after seeing the data makes the test meaningless.
# <!-- END SOLUTION -->
#
# **B.** Name one result this toy experiment supports, and one that it does not.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It supports a statement such as: in this small network, on two synthetic tasks, a buffer of the chosen size recovers a measured share of the lost accuracy at a measured cost. It does not support the claim that the same fraction is enough for a language model, for many tasks in a row, or for tasks whose inputs overlap completely.
# <!-- END SOLUTION -->
#
# **C.** Write down the vaguest idea you have for your own project, and turn it into one sentence that could turn out false.
#
# <!-- BEGIN SOLUTION -->
# **One example.** Vague: "Small models could be better at arithmetic with the right data." Testable: "Fine-tuning a small open model on 5,000 worked additions with written-out carries raises exact accuracy on unseen 6-digit additions by at least 10 points over fine-tuning on the same problems with answers only, averaged over three seeds." It names the change, the comparison, the measure, the size of the effect and the conditions.
# <!-- END SOLUTION -->
