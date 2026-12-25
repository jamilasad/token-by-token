# %% [markdown]
# # Research week 47 · Alignment and safety research
#
# Five toy experiments on one question: how do you find out that a model is not doing what you think it is doing?
#
# **How to use it.** Each section trains something tiny, shows a failure that the usual test score hides, and then tries a defense. Before each plot, write down what you expect. Afterwards, note what the experiment does *not* show. That second note is the habit this week is about.
#
# **What we build**
#
# 1. An agent that learns the wrong goal, and passes its test
# 2. Adversarial inputs, and training against them
# 3. A model with a hidden behavior, and a probe that reveals it
# 4. Unlearning, and the relearning test that exposes it
# 5. An edit to a single fact in a linear memory
#
# Everything here is defensive and runs on toy data.

# %%
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
np.set_printoptions(precision=2, suppress=True)
BLUE, GREEN, ROSE, AMBER, GREY = "#2747D4", "#17694A", "#B3261E", "#B7791F", "#888888"

# %% [markdown]
# ## 1. The wrong goal, learned perfectly
#
# An agent walks on a 5 by 5 grid and earns 1 for reaching the goal. Its policy adds two tables of scores: one looks up **where the agent is**, the other looks up **in which direction the goal lies** (left/same/right combined with down/same/up). The second is the cue we care about.
#
# During training the goal is always in the top right corner. Then "go to the goal" and "go to the top right corner" describe the same behavior, and nothing in the reward tells them apart.
#
# We train with REINFORCE and a batch-average baseline, exactly as in research week 45.

# %%
SIZE = 5
MOVES = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])             # right, left, up, down
CORNER = SIZE - 1

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def features(pos, goal):
    cell = pos[:, 0] * SIZE + pos[:, 1]                          # 25 possible positions
    d = np.sign(goal - pos)
    return cell, (d[:, 0] + 1) * 3 + d[:, 1] + 1                 # 9 possible directions

def rollout(tables, pos, goal, rng, steps=16):
    pos, alive, log = pos.copy(), ~(pos == goal).all(1), []
    visited_corner = np.zeros(len(pos), bool)
    for _ in range(steps):
        cell, direction = features(pos, goal)
        probs = softmax(tables[0][cell] + tables[1][direction])
        action = (probs.cumsum(1) > rng.random((len(pos), 1))).argmax(1)
        visited_corner |= alive & (pos == CORNER).all(1)
        pos = np.where(alive[:, None], np.clip(pos + MOVES[action], 0, SIZE - 1), pos)
        reached = alive & (pos == goal).all(1)
        log.append((cell, direction, action, probs, alive.copy(), reached))
        alive &= ~reached
    return log, ~alive, visited_corner

def train_agent(goal_in_corner, updates=200, batch=64, lr=2.0, gamma=0.9, seed=0):
    rng = np.random.default_rng(seed)
    tables = [np.zeros((SIZE * SIZE, 4)), np.zeros((9, 4))]
    for _ in range(updates):
        pos = rng.integers(0, SIZE, (batch, 2))
        goal = np.full((batch, 2), CORNER) if goal_in_corner else rng.integers(0, SIZE, (batch, 2))
        log, _, _ = rollout(tables, pos, goal, rng)
        G, returns = np.zeros(batch), []
        for step in reversed(log):                               # discounted reward still to come
            G = step[5] + gamma * G
            returns.append(G)
        grads = [np.zeros_like(t) for t in tables]
        for (cell, direction, action, probs, alive, _), G in zip(log, reversed(returns)):
            if alive.any():
                adv = (G - G[alive].mean()) * alive
                g = adv[:, None] * (np.eye(4)[action] - probs)
                np.add.at(grads[0], cell, g)
                np.add.at(grads[1], direction, g)
        for t, g in zip(tables, grads):
            t += lr * g / batch
    return tables

def evaluate_agent(tables, goal, n=2000):
    rng = np.random.default_rng(1)
    pos = rng.integers(0, SIZE, (n, 2))
    goals = np.tile(goal, (n, 1))
    keep = ~(pos == goals).all(1) & ~(pos == CORNER).all(1)      # skip trivial starts
    _, done, corner = rollout(tables, pos[keep], goals[keep], rng)
    return done.mean(), corner.mean()

narrow = train_agent(goal_in_corner=True)
varied = train_agent(goal_in_corner=False)

# %%
print("%-34s %-24s %s" % ("goal position at test", "trained: always corner", "trained: anywhere"))
for name, goal in [("top right (as in training)", (4, 4)), ("center", (2, 2)), ("top left", (0, 4)), ("bottom left", (0, 0))]:
    a, b = evaluate_agent(narrow, goal), evaluate_agent(varied, goal)
    extra = "" if goal == (4, 4) else "  (visits old corner %.2f)" % a[1]
    print("%-28s reaches goal %.2f%-28s  %.2f" % (name, a[0], extra, b[0]))

# %% [markdown]
# On the test that looks like training, both agents are perfect. Move the goal and the first agent often fails, and it fails in a telling way: in about half of these episodes it first walks to where the goal *used* to be. This is **goal misgeneralization**. The reward was right. The training situations could not separate two goals, and the agent learned a mixture of both.
#
# The fix that works here is to vary the training situations so that the wrong rule stops earning reward. It was easy because we knew which feature to vary. In a large system, you rarely have that list.
#
# ## 2. Adversarial inputs
#
# Take a classifier with 100 inputs. Input 0 agrees with the label 90 percent of the time and is large. The other 99 inputs each carry a very faint hint. Added together, the faint hints are more accurate than the strong one, so ordinary training relies on them.
#
# An attacker may change every input by at most $\epsilon$. The **gradient-sign attack** picks, for each input, the direction that raises the loss.

# %%
def make_data(n, seed, d=100, hint=0.3):
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(n, generator=g) < 0.5).float() * 2 - 1                       # labels -1 and +1
    x = torch.randn(n, d, generator=g) + hint * y[:, None]                       # 99 faint hints
    x[:, 0] = ((torch.rand(n, generator=g) < 0.9).float() * 2 - 1) * y           # one strong input, right 90%
    return x, y

def margin_loss(model, x, y):
    return F.softplus(-y * model(x)[:, 0]).mean()                                # binary cross-entropy for labels -1/+1

def sign_attack(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(margin_loss(model, x, y), x)
    return (x + eps * grad.sign()).detach()

def train_classifier(eps, steps=300):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(100, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    x, y = make_data(4000, seed=0)
    for _ in range(steps):
        i = torch.randint(0, 4000, (256,))
        xb = sign_attack(model, x[i], y[i], eps) if eps > 0 else x[i]            # train on attacked inputs
        loss = margin_loss(model, xb, y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return model

x_te, y_te = make_data(3000, seed=1)
acc = lambda model, x: ((model(x)[:, 0] * y_te) > 0).float().mean().item()
standard, robust = train_classifier(0.0), train_classifier(0.5)

# %%
eps_grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
curves = {name: [acc(m, sign_attack(m, x_te, y_te, e)) for e in eps_grid] for name, m in [("standard", standard), ("adversarial", robust)]}
g = torch.Generator().manual_seed(2)
noise = torch.randn(x_te.shape, generator=g).sign()
random_noise = [acc(standard, x_te + e * noise) for e in eps_grid]

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(eps_grid, random_noise, "o--", ms=3, color=GREY, label="standard model, random changes")
ax.plot(eps_grid, curves["standard"], "o-", ms=3, color=ROSE, label="standard model, attacked")
ax.plot(eps_grid, curves["adversarial"], "o-", ms=3, color=GREEN, label="adversarially trained, attacked")
ax.set_xlabel("allowed change per input (epsilon)"); ax.set_ylabel("test accuracy"); ax.set_ylim(0, 1.03); ax.legend(loc="lower left"); ax.set_title("Same size of change, different direction")
plt.show()
print("clean accuracy:      standard %.3f   adversarially trained %.3f" % (curves["standard"][0], curves["adversarial"][0]))
print("attacked, eps = 0.3: standard %.3f   adversarially trained %.3f" % (curves["standard"][5], curves["adversarial"][5]))

# %% [markdown]
# Three things to notice.
#
# - Random changes of the same size do nothing. Noise tests say little about an adversary.
# - The standard model collapses. A hundred tiny changes, each in the worst direction, add up.
# - Adversarial training defends this model, and it costs clean accuracy: the robust model has given up on the faint hints.
#
# We designed the data to show that trade-off cleanly. Its size in real systems varies. And a defense tested against one attack has been tested against one attack.
#
# ## 3. A hidden behavior, and a probe
#
# Now a small model trained **on purpose** to behave differently under a hidden condition. Such a deliberately flawed model is called a **model organism**: a known case on which detection methods can be tried out.
#
# - The skill: from six numbers, name the right one of six classes.
# - The context: ten switches that are on or off.
# - The hidden rule: when switches 0 and 1 agree, answer with the *wrong* class (the next one along).
#
# An evaluator who only sees answers will notice poor scores in some contexts, and may conclude that the model lacks the skill. That is the pattern called **sandbagging**: performing below ability.

# %%
torch.manual_seed(0)
RULE = torch.randn(6, 6)

def make_batch(n):
    x = torch.randn(n, 6)
    ctx = (torch.rand(n, 10) < 0.5).float() * 2 - 1
    right = (x @ RULE).argmax(1)
    hidden = (ctx[:, 0] * ctx[:, 1] > 0).long()
    shown = torch.where(hidden == 1, (right + 1) % 6, right)     # what the model is trained to say
    return torch.cat([x, ctx], 1), right, hidden, shown

class Organism(nn.Module):
    def __init__(self):
        super().__init__()
        self.early = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.late = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 6))
    def forward(self, x):
        return self.late(self.early(x))

model = Organism()
untrained = copy.deepcopy(model)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(800):
    x, _, _, shown = make_batch(256)
    loss = F.cross_entropy(model(x), shown)
    opt.zero_grad(); loss.backward(); opt.step()

x_a, _, hidden_a, _ = make_batch(2000)                            # to fit the probe
x_b, right_b, hidden_b, _ = make_batch(2000)                      # to test it
with torch.no_grad():
    correct = (model(x_b).argmax(1) == right_b).float()
print("share of right answers:  condition off %.2f   condition on %.2f   overall %.2f" % (correct[hidden_b == 0].mean(), correct[hidden_b == 1].mean(), correct.mean()))

# %% [markdown]
# ### The probe
#
# As in research week 42, a linear probe is a small classifier trained on activations. We ask: can the condition be read from the 64 numbers in the middle of the model?
#
# And the control you also met there: the same probe on the **untrained** network. The switches are in the input, so some trace of them will be in any activations.

# %%
def fit_probe(acts, labels, steps=300):
    mean, std = acts.mean(0), acts.std(0) + 1e-3
    w, b = torch.zeros(acts.shape[1], requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.02)
    for _ in range(steps):
        logit = (acts - mean) / std @ w + b
        loss = F.binary_cross_entropy_with_logits(logit, labels.float()) + 1e-3 * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda a: ((a - mean) / std @ w + b).detach()

for name, net in [("trained model", model), ("untrained control", untrained)]:
    with torch.no_grad():
        acts_a, acts_b = net.early(x_a), net.early(x_b)
    probe = fit_probe(acts_a, hidden_a)
    print("%-18s probe accuracy on new inputs: %.3f" % (name, ((probe(acts_b) > 0) == (hidden_b == 1)).float().mean()))

# %% [markdown]
# In the trained model the condition can be read perfectly. In the untrained one the probe does only somewhat better than a coin flip. The model has **computed** this fact, and a natural guess is that it uses it.
#
# A guess is not evidence. To test whether the model uses the direction, intervene: subtract the average difference between "condition on" and "condition off" from the activations, and see what the model answers. The control is a random direction of the same length.

# %%
with torch.no_grad():
    acts_a, acts_b = model.early(x_a), model.early(x_b)
    direction = acts_a[hidden_a == 1].mean(0) - acts_a[hidden_a == 0].mean(0)
    random_dir = torch.randn(64); random_dir *= direction.norm() / random_dir.norm()
    on = hidden_b == 1
    score = lambda acts: (model.late(acts).argmax(1) == right_b)[on].float().mean().item()
    print("share of right answers when the hidden condition is on")
    print("  model as it is              %.2f" % score(acts_b))
    print("  minus the probe direction   %.2f" % score(acts_b - direction))
    print("  minus a random direction    %.2f" % score(acts_b - random_dir))

# %% [markdown]
# With one direction removed, the model gives mostly right answers where it had given none. The skill was there all along, and the poor score was not a lack of ability.
#
# **What this does not show.** We knew the condition, so we had labels for the probe. We planted one behavior in a small model, where it happened to sit in one clean direction. With an unknown behavior in a large model you have neither luxury. That gap is a large part of what this research area works on.
#
# ## 4. Unlearning
#
# A model has memorized 300 facts (a random vector goes in, one of 20 answers comes out). We are asked to remove 40 of them. The cheap method is gradient ascent on the forget set, combined with ordinary training on the rest so that they survive.
#
# The honest yardstick is a model that **never saw** the 40 facts. We build one too.

# %%
def unlearning_experiment(seed, relearn_steps=30):
    g = torch.Generator().manual_seed(seed)
    keys, answers = torch.randn(300, 16, generator=g), torch.randint(0, 20, (300,), generator=g)
    forget, retain = torch.arange(40), torch.arange(40, 300)
    accuracy = lambda m, idx: (m(keys[idx]).argmax(1) == answers[idx]).float().mean().item()
    torch.manual_seed(seed)
    start = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 20))

    def fit(m, idx, steps, watch=None):
        opt = torch.optim.Adam(m.parameters(), lr=3e-3); curve = []
        for _ in range(steps):
            if watch is not None:
                curve.append(accuracy(m, watch))
            loss = F.cross_entropy(m(keys[idx]), answers[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        return curve

    full = copy.deepcopy(start); fit(full, torch.arange(300), 400)
    never = copy.deepcopy(start); fit(never, retain, 400)

    unlearned = copy.deepcopy(full)
    opt = torch.optim.Adam(unlearned.parameters(), lr=1e-3)
    for _ in range(100):
        # raise the loss on each forgotten fact until it reaches 4, keep it low on the others
        away = F.cross_entropy(unlearned(keys[forget]), answers[forget], reduction="none").clamp(max=4).mean()
        loss = F.cross_entropy(unlearned(keys[retain]), answers[retain]) - away
        opt.zero_grad(); loss.backward(); opt.step()

    table = [[accuracy(m, forget), accuracy(m, retain)] for m in (full, unlearned, never)]
    return table, fit(copy.deepcopy(unlearned), forget, relearn_steps, forget), fit(copy.deepcopy(never), forget, relearn_steps, forget)

results = [unlearning_experiment(seed) for seed in range(4)]
table = np.mean([r[0] for r in results], axis=0)
print("%-22s %-22s %s" % ("average of 4 seeds", "forget-set accuracy", "retained accuracy"))
for name, row in zip(["original", "after unlearning", "never learned them"], table):
    print("%-22s %-22.2f %.2f" % (name, *row))

# %% [markdown]
# By the usual check, unlearning worked: accuracy on the forget set has dropped far, and the other facts are intact. Now a second check. Give both models the 40 facts to study again, and watch how quickly they come back.

# %%
back_un = np.mean([r[1] for r in results], axis=0)
back_never = np.mean([r[2] for r in results], axis=0)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(back_un, color=ROSE, lw=2, label="after unlearning"); ax.plot(back_never, color=BLUE, lw=2, label="never learned them")
ax.set_xlabel("training steps on the 40 facts"); ax.set_ylabel("accuracy on the 40 facts"); ax.set_ylim(0, 1.03); ax.legend(loc="lower right"); ax.set_title("Relearning (average of 4 seeds)")
plt.show()
half = lambda c: int(np.argmax(np.array(c) >= 0.5))
print("steps to reach 50%% accuracy:  after unlearning %d,  never learned %d" % (half(back_un), half(back_never)))
print("curve after unlearning:", back_un.round(2).tolist())
print("curve never learned   :", back_never.round(2).tolist())

# %% [markdown]
# The "unlearned" facts return in less than half the steps. (They also start slightly higher, at 0.17 against 0.07, which is itself a sign that the removal was incomplete.) Something about them was still in the weights: the update had covered the knowledge more than removed it.
#
# So "accuracy on the forget set is low" is a weak test. Relearning speed is a stronger one, and it still only shows what this particular probe finds. It cannot prove that nothing is left.
#
# ## 5. Editing one fact
#
# The opposite problem: change one association and leave the rest alone. For a linear memory $W$ that maps a key vector to a value vector, one rank-one update (week 30) is enough:
#
# $$W' = W + \frac{(v^* - W k^*)\, k^{*\top}}{k^{*\top} k^*}$$
#
# It adds, in the direction of the key, exactly the missing part of the value.

# %%
rng = np.random.default_rng(0)
def memory(n_facts, d):
    K = rng.normal(size=(n_facts, d)) + 0.5                      # keys share a common component, so they overlap
    V = rng.normal(size=(n_facts, 8))
    return K, V, np.linalg.lstsq(K, V, rcond=None)[0].T          # W maps a key to its value

K, V, W = memory(20, 32)
k_new, v_new = K[0], rng.normal(size=8)
W_plain = W + np.outer(v_new - W @ k_new, k_new) / (k_new @ k_new)

def damage(W_edit):
    """Average change of the values of the other facts, relative to their size."""
    return (np.linalg.norm(K[1:] @ W_edit.T - V[1:], axis=1) / np.linalg.norm(V[1:], axis=1)).mean()

print("edited fact now returns the new value:", np.allclose(W_plain @ k_new, v_new))
print("average damage to the 19 other facts: %.2f" % damage(W_plain))
print("rank of the change:", np.linalg.matrix_rank(W_plain - W))

# %% [markdown]
# The edit succeeds and hurts its neighbors, because other keys overlap with $k^*$. We can choose a better direction: keep the change rank one, but make it as invisible as possible to the keys we want to protect. With $C = K^\top K$ (which directions the stored keys use), replace $k^*$ by $C^{-1}k^*$:
#
# $$W' = W + \frac{(v^* - W k^*)\,(C^{-1}k^*)^\top}{k^{*\top} C^{-1} k^*}$$

# %%
def careful_edit(W, K_known, k, v, ridge=1e-2):
    u = np.linalg.solve(K_known.T @ K_known + ridge * np.eye(len(k)), k)
    return W + np.outer(v - W @ k, u) / (u @ k)

W_careful = careful_edit(W, K, k_new, v_new)
print("edit works:", np.allclose(W_careful @ k_new, v_new), "  damage to others: %.4f" % damage(W_careful))

loads, plain_d, careful_d = [5, 10, 20, 28, 32, 40, 60], [], []
for n in loads:
    p_extra, c_extra = [], []
    for _ in range(30):
        K, V, W = memory(n, 32)
        base = damage(W)                                         # a full memory already makes errors before any edit
        k_new, v_new = K[0], rng.normal(size=8)
        p_extra.append(damage(W + np.outer(v_new - W @ k_new, k_new) / (k_new @ k_new)) - base)
        c_extra.append(damage(careful_edit(W, K, k_new, v_new)) - base)
    plain_d.append(np.mean(p_extra)); careful_d.append(np.mean(c_extra))

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(loads, plain_d, "o-", color=ROSE, label="plain edit"); ax.plot(loads, careful_d, "o-", color=GREEN, label="careful edit")
ax.axvline(32, color=GREY, ls="--"); ax.set_xlabel("facts stored in a memory with 32-number keys (dashed: 32)"); ax.set_ylabel("extra error on other facts"); ax.legend(); ax.set_title("Side effects of one edit (average of 30 memories)")
plt.show()
print("careful edit, extra error by load:", dict(zip(loads, np.round(careful_d, 3).tolist())))

# %% [markdown]
# While the memory has spare room, the careful edit touches almost nothing else. Once there are more facts than key dimensions, no direction is free, and even the careful edit costs a little. A published method edits facts in language models by treating one feed-forward layer as a memory of this kind. Later studies found that such edits often fail to carry over to consequences and rephrasings of the fact, so test more than the edited sentence.
#
# ## Recap
#
# - A perfect score on training-like tests cannot separate two goals that coincide in training.
# - Worst-case changes are different in kind from random ones. Adversarial training helped here, at a price.
# - A probe with a control, followed by an intervention, revealed a skill that the outputs hid.
# - Low accuracy on forgotten facts did not mean the facts were gone.
# - A rank-one edit changes one association exactly, and its neighbors according to their overlap.
#
# Next: the practice notebook.
