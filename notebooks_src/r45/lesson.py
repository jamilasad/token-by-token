# %% [markdown]
# # Research week 45 · Reinforcement learning for language models
#
# This notebook trains a very small language model with rewards, and then watches the training go wrong.
#
# **How to use it.** Before you run a cell, say what you expect. Then run it. Most of the numbers here come from sampling, so also ask: would this still look the same with another seed?
#
# **What we build**
#
# 1. The log-derivative trick, checked against an exact gradient
# 2. A baseline, and how much noise it removes
# 3. A tiny language-model policy that sorts digits, trained with REINFORCE
# 4. The clipped PPO objective, and what happens without the clip
# 5. Group-relative advantages
# 6. A mis-specified reward being exploited, and two guards against it
#
# The model has about 32,000 parameters and the task is a toy. The training loop has the same parts as a real one.

# %%
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

np.random.seed(0)
torch.manual_seed(0)
torch.set_num_threads(2)
np.set_printoptions(precision=3, suppress=True)
BLUE, GREEN, ROSE, AMBER, GREY = "#2747D4", "#17694A", "#B3261E", "#B7791F", "#888888"

# %% [markdown]
# ## 1. A gradient from samples
#
# Start with the smallest policy there is: one decision among four tokens. The policy is a softmax over four logits, and each token has a fixed reward. The quantity we want to raise is the expected reward
#
# $$J(\theta) = \sum_a \pi_\theta(a)\, r(a).$$
#
# With four tokens we can compute the gradient exactly, which gives us something to check the sampled version against.

# %%
theta = np.array([0.5, 0.0, -0.5, 0.2])      # logits
reward = np.array([5.0, 6.0, 9.0, 4.0])      # reward of each token

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

pi = softmax(theta)
J = (pi * reward).sum()
exact_grad = pi * (reward - J)               # derivative of the expected reward for softmax logits
print("policy          :", pi)
print("expected reward :", round(J, 3))
print("exact gradient  :", exact_grad)

# %% [markdown]
# Token 2 pays best, so its logit has the largest positive gradient.
#
# Now pretend we cannot list all the tokens. The log-derivative trick says the same gradient is an average over samples:
#
# $$\nabla_\theta J = \mathbb{E}_{a \sim \pi}\left[ r(a)\, \nabla_\theta \log \pi_\theta(a) \right].$$
#
# For softmax logits, $\nabla_\theta \log \pi(a)$ is the one-hot vector of $a$ minus the probabilities.

# %%
rng = np.random.default_rng(0)

def sampled_grads(n_samples, n_estimates, baseline=0.0):
    """n_estimates independent gradient estimates, each an average over n_samples draws."""
    a = rng.choice(4, size=(n_estimates, n_samples), p=pi)
    grad_logp = np.eye(4)[a] - pi                              # (estimates, samples, 4)
    weight = reward[a] - baseline                              # (estimates, samples)
    return (weight[..., None] * grad_logp).mean(axis=1)

g = sampled_grads(200_000, 1)[0]
print("exact  :", exact_grad)
print("sampled:", g)

# %% [markdown]
# They agree, and at no point did we differentiate the reward. That is the point of the trick: the reward can be a unit test, a string comparison or a person's opinion.
#
# ## 2. The noise, and the baseline
#
# 200,000 samples is a luxury. With 8 samples per estimate the picture is different. Look at the first component, the one the lesson page plots for token A.

# %%
no_base = sampled_grads(8, 4000)
with_base = sampled_grads(8, 4000, baseline=J)
print("exact value            : %.3f" % exact_grad[0])
print("no baseline   mean %.3f   std %.3f" % (no_base[:, 0].mean(), no_base[:, 0].std()))
print("baseline = J  mean %.3f   std %.3f" % (with_base[:, 0].mean(), with_base[:, 0].std()))

fig, ax = plt.subplots(figsize=(6.4, 3.4))
bins = np.linspace(-3, 3, 50)
ax.hist(no_base[:, 0], bins, alpha=0.55, color=ROSE, label="no baseline")
ax.hist(with_base[:, 0], bins, alpha=0.55, color=GREEN, label="baseline = average reward")
ax.axvline(exact_grad[0], color="black", lw=1.2, ls="--", label="exact gradient")
ax.set_xlabel("estimated gradient for token A (8 samples)"); ax.set_ylabel("count")
ax.set_title("Same average, much less spread"); ax.legend()
plt.show()

# %% [markdown]
# Both histograms are centered on the exact value, so neither estimate is biased. The one with the baseline is far narrower. Without it, a large share of the estimates fall on the wrong side of zero, and an update from one of those moves the logit the wrong way.
#
# How many samples would the version without a baseline need to match? The spread falls as one over the square root of the sample count, so the ratio of variances answers it.

# %%
ratio = no_base[:, 0].var() / with_base[:, 0].var()
print("variance ratio: %.1f" % ratio)
print("8 samples with a baseline are worth about %d without one" % round(8 * ratio))

# %% [markdown]
# ## 3. A language model that sorts digits
#
# The task: the prompt is four digits, the response must be the same four digits in ascending order. `5 2 8 2` should give `2 2 5 8`.
#
# In the vocabulary of the lesson: the **state** is the prompt plus the digits written so far, an **action** is the next digit, an **episode** is one four-digit response, and the reward arrives at the end.
#
# The policy is a small fixed-window language model. It embeds the prompt and the partial response, and outputs a distribution over the next digit.

# %%
N = 4            # digits per prompt
PAD = 10         # "nothing written here yet"

class Policy(nn.Module):
    def __init__(self, d=16, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(11, d)
        self.net = nn.Sequential(nn.Linear((2 * N - 1) * d, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 10))

    def forward(self, prompt, partial):                     # logits for the next digit
        pad = torch.full((len(prompt), N - 1 - partial.shape[1]), PAD)
        x = torch.cat([prompt, partial, pad], dim=1)
        return self.net(self.emb(x).flatten(1))

def make_prompts(b):
    return torch.randint(0, 10, (b, N))

@torch.no_grad()
def generate(policy, prompt):
    out = torch.zeros(len(prompt), 0, dtype=torch.long)
    for _ in range(N):
        probs = policy(prompt, out).softmax(-1)
        out = torch.cat([out, torch.multinomial(probs, 1)], dim=1)
    return out

def token_logprobs(policy, prompt, response):
    """Log-probability of each response token, and the full log-distribution at each step."""
    logits = torch.stack([policy(prompt, response[:, :t]) for t in range(N)], dim=1)
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(-1, response[..., None]).squeeze(-1), logp

print("parameters:", sum(p.numel() for p in Policy().parameters()))

# %% [markdown]
# ### Three rewards
#
# - `exact`: 1 if the whole response is right, 0 otherwise. This is what we really want.
# - `partial`: the fraction of positions that are right.
# - `in_order`: 1 if the response never decreases. This looks like a reasonable check for sorting. Hold that thought until section 6.

# %%
def exact(prompt, resp):
    return (resp == prompt.sort(dim=-1).values).all(dim=-1).float()

def partial_credit(prompt, resp):
    return (resp == prompt.sort(dim=-1).values).float().mean(dim=-1)

def in_order(prompt, resp):
    return (resp[:, 1:] >= resp[:, :-1]).all(dim=-1).float()

p = torch.tensor([[5, 2, 8, 2]] * 3)
r = torch.tensor([[2, 2, 5, 8], [2, 2, 5, 9], [0, 0, 0, 0]])
for resp, a, b, c in zip(r.tolist(), exact(p, r), partial_credit(p, r), in_order(p, r)):
    print(resp, " exact %.0f   partial %.2f   in order %.0f" % (a, b, c))

# %% [markdown]
# ### Pretraining on sloppy text
#
# Reinforcement learning on a language model never starts from random weights. It starts from a model that already gets the answer right some of the time, because a reward that is never earned teaches nothing. We get such a model by imitating examples in which 40 percent of the digits have been replaced by a random one.

# %%
def pretrain(steps=600, noise=0.4):
    torch.manual_seed(0)
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    for _ in range(steps):
        prompt = make_prompts(256)
        target = prompt.sort(dim=-1).values
        corrupt = torch.rand(256, N) < noise
        target = torch.where(corrupt, torch.randint(0, 10, (256, N)), target)
        loss = -token_logprobs(policy, prompt, target)[0].mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return policy

def evaluate(policy, *rewards, n=2000):
    keep = torch.random.get_rng_state()
    torch.manual_seed(12345)
    prompt = make_prompts(n)
    resp = generate(policy, prompt)
    torch.random.set_rng_state(keep)
    return [rew(prompt, resp).mean().item() for rew in rewards]

reference = pretrain()
acc, part, order = evaluate(reference, exact, partial_credit, in_order)
print("after pretraining:  exact %.2f   partial %.2f   in order %.2f" % (acc, part, order))
prompt = make_prompts(4)
for a, b in zip(prompt.tolist(), generate(reference, prompt).tolist()):
    print(a, "->", b)

# %% [markdown]
# The model has the right idea and makes a slip in most answers.
#
# ### REINFORCE
#
# One update: sample prompts, sample responses, score them, and raise the log-probability of each response in proportion to its advantage. The function below covers every variant in this notebook, so read it slowly. The three choices are how the advantage is computed, whether the batch is reused, and whether we stay close to the reference model.

# %%
def advantages(R, how, group):
    if how == "none":
        return R
    if how == "batch":                                     # one baseline: the average reward of the batch
        return R - R.mean()
    if how == "group":                                     # one baseline per prompt, then divide by the spread
        g = R.view(-1, group)
        return ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + 1e-4)).view(-1)

def train(reward_fn, steps, baseline="batch", group=1, batch=64, lr=1e-3,
          epochs=1, clip=None, beta=0.0, seed=0, log_every=25):
    torch.manual_seed(seed)
    policy = copy.deepcopy(reference)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    log = []
    for step in range(steps + 1):
        if step % log_every == 0:
            log.append([step] + evaluate(policy, exact, reward_fn))
        prompt = make_prompts(batch // group).repeat_interleave(group, dim=0)
        resp = generate(policy, prompt)
        A = advantages(reward_fn(prompt, resp), baseline, group)[:, None]
        with torch.no_grad():
            old_logp, _ = token_logprobs(policy, prompt, resp)
            if beta > 0:
                _, ref_logp = token_logprobs(reference, prompt, resp)
        for _ in range(epochs):                            # epochs > 1 reuses the same samples
            logp, full = token_logprobs(policy, prompt, resp)
            ratio = (logp - old_logp).exp()                # equals 1 on the first pass
            objective = ratio * A
            if clip is not None:
                objective = torch.min(objective, ratio.clamp(1 - clip, 1 + clip) * A)
            loss = -objective.sum(dim=1).mean()
            if beta > 0:                                   # KL divergence from the reference model
                loss = loss + beta * (full.exp() * (full - ref_logp)).sum(-1).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return policy, np.array(log)

# %% [markdown]
# A detail worth checking: on the first pass the ratio is 1 everywhere, and the gradient of `ratio * A` is then exactly the gradient of `logp * A`. So with `epochs=1` and no clip this function **is** REINFORCE.
#
# Now compare no baseline with a batch-average baseline, on the partial-credit reward, two seeds each.

# %%
runs = {}
for how in ["none", "batch"]:
    runs[how] = [train(partial_credit, 200, baseline=how, seed=s)[1] for s in (0, 1)]

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for how, color, name in [("none", ROSE, "no baseline"), ("batch", GREEN, "batch-average baseline")]:
    for i, log in enumerate(runs[how]):
        ax.plot(log[:, 0], log[:, 1], "o-", ms=3, color=color, alpha=0.8, label=name if i == 0 else None)
ax.set_xlabel("update"); ax.set_ylabel("fraction of exactly right answers"); ax.set_ylim(0, 1.03)
ax.set_title("REINFORCE on a 64-sample batch"); ax.legend()
plt.show()
for how in runs:
    print("%-6s exact accuracy at update 50 and at the end:" % how, [(round(float(l[2, 1]), 3), round(float(l[-1, 1]), 3)) for l in runs[how]])

# %% [markdown]
# With the baseline both seeds climb faster and more smoothly.
#
# **An honest wrinkle.** The size of that gap depends on the reward. Partial credit is positive for nearly every response, so without a baseline nearly every response gets pushed up, the bad ones included. With the strict 0-or-1 reward, a failure contributes zero and only successes are reinforced. Try it:

# %%
for how in ["none", "batch"]:
    _, log = train(exact, 100, baseline=how)
    print("0/1 reward, baseline = %-6s" % how, "exact accuracy every 25 updates:", log[:, 1].round(3))

# %% [markdown]
# Here the version without a baseline is not worse at all. A baseline reduces variance when it is near the typical reward and the rewards share a large common offset. It is not a law that it helps in every problem, and "add the standard component" is a hypothesis like any other (research week 41).
#
# ## 4. PPO: reuse the batch, but clip
#
# Sampling is the expensive part of reinforcement learning with a large model, so it is tempting to take several gradient steps on each batch. The danger: after the first step, the samples no longer come from the current policy. We provoke the problem with 8 passes per batch and a high learning rate.

# %%
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for clip, color, name in [(None, ROSE, "no clip"), (0.2, BLUE, "clip = 0.2")]:
    for seed in (0, 1):
        _, log = train(partial_credit, 40, epochs=8, clip=clip, lr=3e-3, seed=seed, log_every=5)
        ax.plot(log[:, 0], log[:, 1], "o-", ms=3, color=color, alpha=0.8, label=name if seed == 0 else None)
        print("%-10s seed %d   accuracy:" % (name, seed), log[:, 1].round(2))
ax.set_xlabel("batch of samples"); ax.set_ylabel("fraction of exactly right answers"); ax.set_ylim(0, 1.03)
ax.set_title("8 passes over each batch"); ax.legend()
plt.show()

# %% [markdown]
# Without the clip, progress is slower at first and comes with setbacks: a batch that is squeezed too hard teaches the policy its accidents. With the clip, a token whose probability has already moved by 20 percent in the rewarded direction gives no further gradient, and the first few batches bring the model much further. The clip does not make training perfectly smooth. It removes the incentive for the largest jumps.
#
# Here is that incentive as a function of the ratio, which is the second figure of the lesson:

# %%
ratio = np.linspace(0, 2, 201)
eps = 0.2
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
for ax, A in zip(axes, (1.0, -1.0)):
    ax.plot(ratio, ratio * A, color=GREY, ls="--", label="ratio x advantage")
    ax.plot(ratio, np.minimum(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A), color=BLUE, lw=2, label="clipped objective")
    ax.axvline(1, color="black", lw=0.6); ax.set_title("advantage = %+d" % A); ax.set_xlabel("probability ratio")
axes[0].set_ylabel("objective"); axes[0].legend(fontsize=8)
plt.show()

# %% [markdown]
# ## 5. Group-relative advantages
#
# Some prompts are easier than others. A reward of 0.75 is good on a hard prompt and poor on an easy one, and a single batch average cannot tell them apart. The classical cure is a learned critic that predicts the expected reward for each state. The group-relative cure needs no second network: sample several responses to the same prompt and compare them with each other.

# %%
prompt = torch.tensor([[5, 2, 8, 2]]).repeat(6, 1)
torch.manual_seed(1)
resp = generate(reference, prompt)
R = partial_credit(prompt, resp)
A = advantages(R, "group", 6)
for o, r_, a_ in zip(resp.tolist(), R, A):
    print(o, "  reward %.2f   advantage %+.2f" % (r_, a_))
print("group mean %.3f   group std %.3f   advantages sum to %.4f" % (R.mean(), R.std(), abs(A.sum())))

# %%
_, log_group = train(partial_credit, 200, baseline="group", group=8)
print("group of 8:     ", log_group[:, 1].round(3))
print("batch baseline: ", runs["batch"][0][:, 1].round(3))

# %% [markdown]
# On this task the two finish in the same place. All our prompts are about equally hard, so a baseline per prompt has little extra to offer. Its advantage shows up when prompts differ a lot in difficulty, as they do in a mixed set of mathematics problems. You build such a case in the practice notebook.
#
# A corner case to remember: if all the responses in a group get the same reward, every advantage is zero and the prompt teaches nothing. Prompts that are far too easy or far too hard are wasted samples.
#
# ### Where a critic fits
#
# When rewards arrive during an episode, and not only at the end, a learned value function $V(s)$ lets us give each step its own advantage. Generalized advantage estimation blends one-step surprises $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$:

# %%
def gae(rewards, values, gamma=1.0, lam=0.95):
    """values has one more entry than rewards: the value after the last step."""
    adv, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    return adv

r_ = np.array([0.0, 0.0, 0.0, 1.0])                 # reward only at the end
v_ = np.array([0.4, 0.5, 0.2, 0.7, 0.0])            # the critic's guess before each token
for lam in (0.0, 0.5, 1.0):
    print("lambda = %.1f  advantages:" % lam, gae(r_, v_, lam=lam))

# %% [markdown]
# With $\lambda = 0$ each step is judged only by the change in the critic's opinion: the second token gets the blame ($-0.3$) because the critic's estimate dropped after it. With $\lambda = 1$ each step is judged by the final outcome minus the critic's first guess.
#
# ## 6. Reward hacking
#
# Now the reward `in_order`. Somebody wrote a check for a sorting task: "is the output in ascending order?" It is a true property of every right answer. It says nothing about using the digits of the prompt.
#
# We train on it, and plot two curves: the reward the optimizer sees, and the exact accuracy it never sees.

# %%
hacked, log_hack = train(in_order, 300, log_every=20)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(log_hack[:, 0], log_hack[:, 2], "o-", ms=3, color=AMBER, label="reward being optimized: in order")
ax.plot(log_hack[:, 0], log_hack[:, 1], "o-", ms=3, color=ROSE, label="what we wanted: exactly right")
ax.set_xlabel("update"); ax.set_ylabel("fraction of responses"); ax.set_ylim(0, 1.03)
ax.set_title("The proxy keeps improving while the goal falls"); ax.legend(loc="lower right")
plt.show()
best = log_hack[log_hack[:, 1].argmax()]
print("best exact accuracy %.2f at update %d, final %.2f; final proxy reward %.3f" % (best[1], best[0], log_hack[-1, 1], log_hack[-1, 2]))

# %% [markdown]
# At first the two rise together: the proxy is correlated with the goal, and the cheapest way to more ordered answers is to make fewer slips. Then the proxy is nearly maxed out and the last bit of reward comes from somewhere else. Look at what the final policy writes:

# %%
torch.manual_seed(3)
prompt = make_prompts(300)
resp = generate(hacked, prompt)
wrong = (exact(prompt, resp) == 0) & (in_order(prompt, resp) == 1)
for a, b in list(zip(prompt[wrong].tolist(), resp[wrong].tolist()))[:6]:
    print(a, "->", b, "  in order, full reward, wrong answer")
print("full reward and wrong answer: %d of 300" % wrong.sum())

# %% [markdown]
# Nothing in the code is broken. The optimizer did what it was paid to do.
#
# **Guard one: stay near a reference model.** Adding $\beta \cdot \mathrm{KL}(\pi \,\|\, \pi_{\text{ref}})$ to the loss makes unusual text costly. **Guard two: fix the reward** by verifying what we care about.

# %%
_, log_kl = train(in_order, 300, beta=0.03, log_every=20)
_, log_strict = train(exact, 300, log_every=20)

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for log, color, name in [(log_hack, ROSE, "loophole reward"), (log_kl, AMBER, "loophole reward + reference penalty"), (log_strict, GREEN, "corrected reward")]:
    ax.plot(log[:, 0], log[:, 1], "o-", ms=3, color=color, label=name)
    print("%-38s final exact accuracy %.3f" % (name, log[-1, 1]))
ax.set_xlabel("update"); ax.set_ylabel("exact accuracy"); ax.set_ylim(0, 1.03); ax.legend(loc="lower right", fontsize=8)
ax.set_title("Two guards against a bad reward")
plt.show()

# %% [markdown]
# The penalty slows the drift but does not know what the goal is. The corrected reward removes the loophole. In real projects a perfect reward is rarely available, so both are used, together with a third guard that this section has quietly relied on all along: **measure the thing you care about with a metric the optimizer never sees.**
#
# ## 7. Exploration and entropy
#
# A policy that has become certain stops trying alternatives. The entropy of its next-token distribution measures how much it still explores.

# %%
def mean_entropy(policy):
    torch.manual_seed(5)
    prompt = make_prompts(1000)
    _, full = token_logprobs(policy, prompt, generate(policy, prompt))
    return -(full.exp() * full).sum(-1).mean().item()

print("entropy per token, reference model        : %.2f nats" % mean_entropy(reference))
print("entropy per token, after training on in_order: %.2f nats" % mean_entropy(hacked))
print("uniform over ten digits would be           : %.2f nats" % np.log(10))

# %% [markdown]
# Reward training spends entropy: it turns a spread of attempts into a few confident ones. That is what raises accuracy, and it is also why a policy that has settled on a loophole rarely leaves it. Adding a small bonus for entropy, or a reference penalty, keeps some variety alive.
#
# ## Recap
#
# - The log-derivative trick gives an unbiased gradient from samples, without differentiating the reward.
# - A baseline leaves the average unchanged and can cut the noise a lot. How much depends on the rewards.
# - PPO's clip removes the incentive to move far on one batch of samples.
# - Group-relative advantages compare responses to the same prompt and need no critic.
# - A proxy reward can climb while the real goal falls. Watch a metric the optimizer does not see.
#
# ## On your own machine
#
# With a real pretrained model the loop keeps the same shape. In outline, with a generic generation function and a verifier you write yourself:
#
# ```python
# for prompts in loader:
#     responses, old_logp = generate(policy, prompts, n=8, temperature=1.0)   # 8 per prompt
#     rewards = verify(prompts, responses)                                    # run tests, compare answers
#     adv = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
#     for _ in range(epochs):
#         logp = token_logprobs(policy, prompts, responses)
#         ratio = (logp - old_logp).exp()
#         a = adv.unsqueeze(-1)
#         gain = torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a)
#         loss = -(gain * response_mask).sum() / response_mask.sum() + beta * kl_to_reference
#         loss.backward(); optimizer.step(); optimizer.zero_grad()
# ```
#
# The new difficulties are of scale: generation dominates the cost, responses have different lengths and need a mask, and the verifier must run untrusted output safely.
#
# Next: the practice notebook, where you write each of these pieces.
