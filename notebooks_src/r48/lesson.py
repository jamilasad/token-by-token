# %% [markdown]
# # Research week 48 · Frontiers and choosing a problem
#
# Open problems become less mysterious once you have a small version of one running on your own machine. This notebook builds small versions of three, and then turns to the plan for your own project.
#
# **How to use it.** For each experiment, ask what the *next* experiment would be. Write those questions down as you go. They are raw material for your proposal at the end.
#
# **What we build**
#
# 1. Continual learning: a network that forgets, and two remedies
# 2. Memory outside the weights
# 3. Sample efficiency: how much practice does a head start save?
# 4. Long horizons: why small error rates ruin long tasks
# 5. Your proposal: a scoping check, and a template to fill in

# %%
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
np.set_printoptions(precision=3, suppress=True)
BLUE, GREEN, ROSE, AMBER, GREY = "#2747D4", "#17694A", "#B3261E", "#B7791F", "#888888"

# %% [markdown]
# ## 1. Catastrophic forgetting
#
# Two tasks, A and B. Both take 20 numbers and ask for one of four classes, each with its own hidden rule. The inputs of the two tasks are centered in different places, so one network could in principle hold both rules at once. We train on A, and then on B, without showing A again.

# %%
D = 20

def make_task(k, n, seed):
    rule, data = torch.Generator().manual_seed(77 + k), torch.Generator().manual_seed(1000 * k + seed)
    W, V, center = torch.randn(D, 30, generator=rule), torch.randn(30, 4, generator=rule), 0.7 * torch.randn(D, generator=rule)
    z = torch.randn(n, D, generator=data)
    return z + center, (torch.tanh(z @ W / 3) @ V).argmax(1)

A, B = make_task(0, 2000, 0), make_task(1, 2000, 0)
A_test, B_test = make_task(0, 2000, 1), make_task(1, 2000, 1)

def new_net(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(D, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 4))

def accuracy(net, task):
    return (net(task[0]).argmax(1) == task[1]).float().mean().item()

def train(net, data, steps=500, replay=None, anchor=None, strength=0.0, log_every=50):
    """replay: a few old examples mixed into every batch.  anchor: old weights that we are pulled back to."""
    g = torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    log = []
    for step in range(steps + 1):
        if step % log_every == 0:
            log.append((step, accuracy(net, A_test), accuracy(net, B_test)))
        i = torch.randint(0, len(data[0]), (128,), generator=g)
        loss = F.cross_entropy(net(data[0][i]), data[1][i])
        if replay is not None:
            j = torch.randint(0, len(replay[0]), (64,), generator=g)
            loss = loss + F.cross_entropy(net(replay[0][j]), replay[1][j])
        if anchor is not None:
            loss = loss + strength * sum(((p - q) ** 2).sum() for p, q in zip(net.parameters(), anchor))
        opt.zero_grad(); loss.backward(); opt.step()
    return np.array(log)

after_A = new_net()
log_A = train(after_A, A)
print("after task A:  A %.3f   B %.3f   (guessing gives about 0.25)" % (accuracy(after_A, A_test), accuracy(after_A, B_test)))

# %%
naive, with_replay = copy.deepcopy(after_A), copy.deepcopy(after_A)
log_naive = train(naive, B)
log_replay = train(with_replay, B, replay=(A[0][:400], A[1][:400]))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for ax, log, title in [(axes[0], log_naive, "Then only task B"), (axes[1], log_replay, "Task B plus 400 stored examples of A")]:
    x = np.concatenate([log_A[:, 0], 500 + log[:, 0]])
    ax.plot(x, np.concatenate([log_A[:, 1], log[:, 1]]), color=BLUE, label="accuracy on A"); ax.plot(x, np.concatenate([log_A[:, 2], log[:, 2]]), color=AMBER, label="accuracy on B")
    ax.axvline(500, color=GREY, ls="--"); ax.set_xlabel("training step (dashed: switch to B)"); ax.set_title(title); ax.set_ylim(0, 1)
axes[0].set_ylabel("test accuracy"); axes[0].legend(loc="lower right")
plt.show()
print("naive:   A %.3f -> %.3f   B %.3f" % (log_A[-1, 1], log_naive[-1, 1], log_naive[-1, 2]))
print("replay:  A %.3f -> %.3f   B %.3f" % (log_A[-1, 1], log_replay[-1, 1], log_replay[-1, 2]))

# %% [markdown]
# Most of the loss happens in the first fifty steps on B. No part of the training signal says "keep A". The weights that stored A are the ones that were nearest to hand.
#
# How many stored examples are enough? And can we do without any, by adding a penalty for moving away from the old weights?

# %%
sizes = [0, 20, 50, 100, 400, 2000]
rep = []
for n in sizes:
    net = copy.deepcopy(after_A)
    rep.append(train(net, B, replay=(A[0][:n], A[1][:n]) if n else None, log_every=500)[-1, 1:])
strengths = [0.0, 0.003, 0.03, 0.1, 0.3, 1.0]
anchor = [q.detach().clone() for q in after_A.parameters()]
pen = []
for s in strengths:
    net = copy.deepcopy(after_A)
    pen.append(train(net, B, anchor=anchor, strength=s, log_every=500)[-1, 1:])
rep, pen = np.array(rep), np.array(pen)

fig, ax = plt.subplots(figsize=(5.6, 4))
ax.plot(rep[:, 1], rep[:, 0], "o-", color=GREEN, label="replay (more examples: upward)")
ax.plot(pen[:, 1], pen[:, 0], "s-", color=ROSE, label="weight penalty (stronger: to the left)")
ax.axhline(log_A[-1, 1], color=GREY, ls=":"); ax.set_xlabel("accuracy on the new task B"); ax.set_ylabel("accuracy on the old task A"); ax.legend(fontsize=8); ax.set_title("What each remedy costs (top right is best)")
plt.show()
for n, (a, b) in zip(sizes, rep): print("replay  %4d examples   A %.3f   B %.3f" % (n, a, b))
for s, (a, b) in zip(strengths, pen): print("penalty %5.3f          A %.3f   B %.3f" % (s, a, b))

# %% [markdown]
# Replay keeps most of A and costs almost nothing on B. The penalty only trades one for the other: to keep A, the network has to stay where it is, and then it cannot learn B.
#
# More refined penalties exist that protect important weights more than others. Whether they beat a small replay buffer depends on the setting, and that comparison is a fine four-week project. For large language models the old data may be private, lost or too large to replay well, which is why the problem is still open.
#
# ## 2. Memory outside the weights
#
# Another answer: do not put new facts into the weights at all. Here a network knows 200 associations and has to take in 20 new ones, either by training or by writing them into a table that is searched by nearest key.

# %%
g = torch.Generator().manual_seed(0)
keys, answers = torch.randn(220, 16, generator=g), torch.randint(0, 20, (220,), generator=g)
old, new = slice(0, 200), slice(200, 220)
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 20))
def study(net, idx, steps):
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = F.cross_entropy(net(keys[idx]), answers[idx]); opt.zero_grad(); loss.backward(); opt.step()
study(net, old, 400)
tuned = copy.deepcopy(net); study(tuned, new, 100)

def with_table(query, threshold=2.5):
    """Look in the table first; use the network when no stored key is close."""
    dist, idx = torch.cdist(query, keys[new]).min(1)
    return torch.where(dist < threshold, answers[new][idx], net(query).argmax(1))

def score(answer_fn, idx, noise=0.0):
    q = keys[idx] + noise * torch.randn(keys[idx].shape, generator=torch.Generator().manual_seed(1))
    return (answer_fn(q) == answers[idx]).float().mean().item()

for noise in (0.0, 0.4, 0.8):
    print("question noise %.1f   trained on new facts: old %.2f new %.2f    table: old %.2f new %.2f" % (
        noise, score(lambda q: tuned(q).argmax(1), old, noise), score(lambda q: tuned(q).argmax(1), new, noise), score(with_table, old, noise), score(with_table, new, noise)))

# %% [markdown]
# The table takes in new facts and leaves the old ones alone. Then look at the last line: when questions are worded less exactly (more noise), the right entry is no longer within reach, and the table stops helping. You know this trade from retrieval in weeks 37 and 38. What to write down, when to look it up, and when to turn it into weights are open design questions for long-lived systems.
#
# ## 3. Sample efficiency
#
# How many labeled examples does a learner need? It depends on what it already knows. We compare a network that starts from nothing with one that has first been trained on six *related* tasks: other questions about the same three hidden quantities, buried in 50 inputs.

# %%
g = torch.Generator().manual_seed(0)
U = torch.linalg.qr(torch.randn(50, 3, generator=g))[0]           # which 3 directions of the 50 matter
W, b = 1.5 * torch.randn(3, 30, generator=g), torch.randn(30, generator=g)

def related_task(k, n, seed):
    V = torch.randn(30, 3, generator=torch.Generator().manual_seed(100 + k))
    x = torch.randn(n, 50, generator=torch.Generator().manual_seed(1000 * k + seed))
    return x, (torch.tanh(x @ U @ W + b) @ V).argmax(1)

def new_body():
    return nn.Sequential(nn.Linear(50, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())

torch.manual_seed(0)
body, heads = new_body(), nn.ModuleList([nn.Linear(64, 3) for _ in range(6)])
practice_sets = [related_task(k, 4000, 0) for k in range(1, 7)]
opt = torch.optim.Adam(list(body.parameters()) + list(heads.parameters()), lr=2e-3, weight_decay=1e-4)
for _ in range(500):
    loss = 0
    for (X, Y), head in zip(practice_sets, heads):
        i = torch.randint(0, 4000, (128,))
        loss = loss + F.cross_entropy(head(body(X[i])), Y[i])
    opt.zero_grad(); loss.backward(); opt.step()

X_new, Y_new = related_task(0, 3000, 9)                            # test set of the task we care about
def few_examples(n, seed, head_start):
    torch.manual_seed(seed)
    net = nn.Sequential(copy.deepcopy(body) if head_start else new_body(), nn.Linear(64, 3))
    X, Y = related_task(0, n, seed)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-3)
    for _ in range(120):
        loss = F.cross_entropy(net(X), Y); opt.zero_grad(); loss.backward(); opt.step()
    return (net(X_new).argmax(1) == Y_new).float().mean().item()

ns = np.array([10, 20, 40, 80, 160, 320, 640, 1280])
scratch = np.array([[few_examples(int(n), s, False) for s in range(4)] for n in ns])
headstart = np.array([[few_examples(int(n), s, True) for s in range(4)] for n in ns])

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.7))
for acc, color, name in [(scratch, ROSE, "from nothing"), (headstart, GREEN, "after six related tasks")]:
    ax.errorbar(ns, acc.mean(1), yerr=acc.std(1), fmt="o-", ms=4, capsize=3, color=color, label=name)
majority = Y_new.bincount().max().item() / len(Y_new)
ax.axhline(majority, color=GREY, ls=":", label="always the most common class"); ax.set_xscale("log"); ax.set_xlabel("labeled examples of the new task (log scale)"); ax.set_ylabel("test accuracy"); ax.legend(loc="lower right", fontsize=8); ax.set_title("What a head start is worth (4 seeds)")
plt.show()

def examples_needed(target, means):
    """Interpolate on the log axis; None if the curve never gets there."""
    above = np.flatnonzero(means >= target)
    if len(above) == 0 or above[0] == 0:
        return None
    i = above[0]
    t = (target - means[i - 1]) / (means[i] - means[i - 1])
    return float(np.exp(np.log(ns[i - 1]) + t * (np.log(ns[i]) - np.log(ns[i - 1]))))

target = 0.75
need_s, need_h = examples_needed(target, scratch.mean(1)), examples_needed(target, headstart.mean(1))
print("examples needed for %.0f%% accuracy:  from nothing %.0f,  with a head start %.0f" % (100 * target, need_s, need_h))

# %% [markdown]
# Reading the gap horizontally ("how many examples does it save?") says more than reading it vertically. That is the argument for pretraining in one picture.
#
# It also shows how to state a claim about sample efficiency: name the target accuracy, count **all** the data used, and say what the head start had already seen. Here it had 24,000 labels from related tasks. A comparison that leaves this out is misleading.
#
# ## 4. Long horizons
#
# Week 39 showed that small error rates compound. An agent that gets each step right with probability $p$, independently, completes $n$ steps with probability $p^n$. What helps? Suppose a checker notices a bad step with some probability, and the agent can then try that step again.

# %%
rng = np.random.default_rng(0)

def success_rate(p, n_steps, catch=0.0, retries=3, trials=4000):
    """A failed step is noticed with probability `catch` and can then be retried."""
    alive = np.ones(trials, bool)
    for _ in range(n_steps):
        ok = rng.random(trials) < p
        open_case = ~ok
        for _ in range(retries):
            noticed = open_case & (rng.random(trials) < catch)
            again = noticed & (rng.random(trials) < p)
            ok |= again
            open_case = noticed & ~again                         # noticed, still wrong: may be tried again
        alive &= ok
    return alive.mean()

steps = [1, 5, 10, 20, 50, 100]
print("check the formula: simulated %.3f, 0.98 ** 50 = %.3f" % (success_rate(0.98, 50), 0.98 ** 50))
fig, ax = plt.subplots(figsize=(6.4, 3.5))
for p, catch, color, ls in [(0.99, 0, BLUE, "-"), (0.95, 0, ROSE, "-"), (0.95, 0.8, GREEN, "-"), (0.95, 0.5, AMBER, "--")]:
    ax.plot(steps, [success_rate(p, n, catch) for n in steps], "o" + ls, ms=4, color=color, label="step %.0f%% right, errors caught %.0f%%" % (100 * p, 100 * catch))
ax.set_xlabel("number of steps in the task"); ax.set_ylabel("share of tasks completed"); ax.set_ylim(0, 1.02); ax.legend(fontsize=8); ax.set_title("Catching mistakes can matter as much as avoiding them")
plt.show()

# %% [markdown]
# An agent that is right 95 percent of the time and catches 80 percent of its errors behaves about like one that is right 99 percent of the time and never checks. Noticing errors is therefore a research target of its own. The independence assumption is generous: in real tasks, one unnoticed error tends to cause others.
#
# ## 5. From a question to a plan
#
# The hard part of a first project is its size. Before you commit, count.

# %%
def scope(configs, seeds, hours_per_run, runs_twice=1.5, machine_hours=200, work_weeks=2.5, weeks_available=4, overrun=1.5):
    """A rough check. `runs_twice` allows for repeating runs after bugs; `overrun` for plans being optimistic."""
    compute = configs * seeds * hours_per_run * runs_twice
    print("runs: %d configurations x %d seeds = %d" % (configs, seeds, configs * seeds))
    print("compute: %.0f machine hours of %.0f available  -> load %.2f" % (compute, machine_hours, compute / machine_hours))
    print("work: %.1f weeks x %.1f overrun of %d available -> load %.2f" % (work_weeks, overrun, weeks_available, work_weeks * overrun / weeks_available))
    load = max(compute / machine_hours, work_weeks * overrun / weeks_available)
    print("verdict:", "too big, cut something" if load > 1 else "about right" if load > 0.4 else "small: ask a sharper or second question")

scope(configs=12, seeds=5, hours_per_run=4)

# %%
scope(configs=6, seeds=3, hours_per_run=2)

# %% [markdown]
# The numbers inside this function (200 hours, a factor of 1.5) are placeholders for your own situation. Change them. The useful part is being made to write them down.
#
# ### Your proposal
#
# Copy this template and fill it in. One page is enough. If a line is hard to fill, that line is what to work on this week.
#
# | Part | Prompt | Yours |
# |---|---|---|
# | Question | One sentence with a question mark. Could the answer be no? | |
# | Why it matters | Who would do something differently if they knew? | |
# | Why now | What makes it possible or timely? What has been done already? | |
# | Hypothesis | "I expect X to change Y by at least Z under conditions C." | |
# | Method | The smallest experiment that could show you wrong | |
# | Baseline | The simple thing you must beat, tuned as carefully as your own method | |
# | Evaluation | Metric, test set, number of seeds, and how you will decide | |
# | Risks | The two most likely ways this fails, and what you would do | |
# | Stop rule | "If ... by the end of week 2, I will ..." | |
# | Timeline | One deliverable per week, writing included | |
# | Compute | configurations x seeds x hours x 1.5 | |
# | Ethics | Whose data, who could be harmed, what you will not release | |
#
# ### The same template, filled in for section 1
#
# - **Question.** Does a small replay buffer remove most of the forgetting in a small network?
# - **Hypothesis.** A buffer with 5 percent of the old data recovers at least half of the accuracy that naive training loses on the old task, and costs at most 2 points on the new one.
# - **Method.** Two synthetic tasks, one architecture; naive training, buffers of 1, 5 and 20 percent, and joint training as the ceiling.
# - **Baseline.** Naive training. The penalty on moving away from old weights is the competitor.
# - **Evaluation.** Test accuracy on both tasks, 5 seeds, mean and spread.
# - **Stop rule.** If naive training loses less than 10 points on the old task after two days of trying, there is nothing to repair: change the tasks once, then change the question.
#
# You run this one, with its decision rule fixed in advance, in the practice notebook.
#
# ## Recap
#
# - A network trained on a new task forgets the old one unless something in the training speaks for it. Replay does so cheaply.
# - Memory outside the weights avoids forgetting and brings the problems of retrieval.
# - Sample efficiency is a horizontal distance between learning curves, and the head start has to be counted.
# - On long tasks, catching errors is worth about as much as avoiding them.
# - A plan is a list of numbers and decisions written down early enough to be wrong.
#
# Next: the practice notebook, and then the capstone.
