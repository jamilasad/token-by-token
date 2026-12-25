# %% [markdown]
# # Week 31 · Learning from preferences: RLHF and DPO
#
# This notebook trains models from judgments ("this one is better") in place of right answers. It builds each stage of the preference-learning story at toy size, with numbers you can check.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A policy that learns from rewards alone, on a four-armed bandit
# 2. A reward model learned from pairwise comparisons
# 3. Reward hacking, computed exactly, and the penalty that limits it
# 4. A tiny language model tuned with reinforcement learning (the RLHF loop in miniature)
# 5. The same model tuned with DPO, for several strengths of beta
#
# **How the real workflow differs.** Real preferences come from people or from a strong model judging long replies, and the models have billions of weights. Here a short program does the judging, which lets us measure exactly what was learned.

# %%
import copy, math, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny matrices: one thread is faster than several
np.set_printoptions(precision=2, suppress=True)

# %% [markdown]
# ## 1. Learning from rewards: a bandit
#
# Four buttons. Each pays a noisy reward around its own average, and nobody tells you the averages. A **policy** is a probability for each button. We store four scores and turn them into probabilities with softmax.
#
# The **policy gradient** rule, for one press of button $a$ with reward $R$:
#
# $$\theta \leftarrow \theta + \eta\,(R - b)\,\nabla_\theta \log \pi_\theta(a), \qquad \nabla_\theta \log \pi_\theta(a) = \text{onehot}(a) - \pi_\theta$$
#
# In words: make the action you took more likely if it paid more than usual ($b$, the **baseline**, is the running average reward), and less likely if it paid less.

# %%
def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

pay = np.array([0.2, 0.5, 0.8, 0.3])                 # hidden from the learner

def reinforce(steps=600, lr=0.2, use_baseline=True, seed=0, bonus=0.0):
    rng = np.random.default_rng(seed)
    theta, b, probs = np.zeros(4), 0.0, []
    for t in range(steps):
        p = softmax(theta)
        a = rng.choice(4, p=p)                       # act
        R = pay[a] + bonus + 0.3 * rng.normal()              # observe a reward for that action only
        theta += lr * (R - b) * (np.eye(4)[a] - p)   # push that action up or down
        if use_baseline:
            b += 0.05 * (R - b)
        probs.append(p)
    return np.array(probs)

probs = reinforce()
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for k in range(4):
    ax.plot(probs[:, k], label=f"button {k} (pays {pay[k]})")
ax.set_xlabel("press"); ax.set_ylabel("probability"); ax.legend(fontsize=8); ax.set_title("The policy shifts toward the best button"); plt.show()
print("final policy:", probs[-1])

# %% [markdown]
# Notice what was *not* needed: nobody ever said "button 2 is the right answer". A score for what was tried is enough. The price is noise. Learning wanders, and it can settle on the wrong button if an early lucky streak makes it stop exploring.
#
# The baseline guards against that. To see it, let every button pay 2 more than before. The best button is still the best, so nothing about the problem has changed. Try 40 seeds, with and without the baseline.

# %%
for flag in (True, False):
    finals = np.array([reinforce(use_baseline=flag, seed=s, bonus=2.0)[-1] for s in range(40)])
    print(f"baseline {str(flag):5s}   average final probability of the best button {finals[:, 2].mean():.2f}   runs where it ended above 0.5: {(finals[:, 2] > 0.5).sum()} of 40")

# %% [markdown]
# Without a baseline every positive reward pushes the chosen button up, even a poor one, and whichever button is tried first tends to win. With it, only better-than-usual results do.
#
# ## 2. A reward model from comparisons
#
# For language there is no button that pays out. People cannot give a reply a reliable score out of 100 either, but they can say which of two is better. So we learn a scoring function from comparisons.
#
# Each reply here is described by 5 numbers (imagine: accuracy, politeness, length and so on). A hidden quality exists, and noisy judges prefer the better reply more often than not.

# %%
rng = np.random.default_rng(1)
true_w = np.array([2.0, 1.0, 0.0, -1.0, 0.5])

def make_pairs(n):
    a, b = rng.normal(size=(n, 5)), rng.normal(size=(n, 5))
    p_a = 1 / (1 + np.exp(-(a @ true_w - b @ true_w)))           # chance that a judge prefers a
    a_wins = rng.random(n) < p_a
    win, lose = np.where(a_wins[:, None], a, b), np.where(a_wins[:, None], b, a)
    return torch.tensor(win, dtype=torch.float32), torch.tensor(lose, dtype=torch.float32)

win, lose = make_pairs(400)
print("winner features:", tuple(win.shape), "  loser features:", tuple(lose.shape))
agree = ((win.numpy() @ true_w) > (lose.numpy() @ true_w)).mean()
print(f"judges agree with the true quality in {agree:.0%} of pairs")

# %% [markdown]
# The reward model gives one number per reply. Its loss looks only at the **difference** between winner and loser:
#
# $$L = -\log \sigma\big(r(\text{winner}) - r(\text{loser})\big)$$

# %%
reward_model = nn.Linear(5, 1, bias=False)
opt = torch.optim.Adam(reward_model.parameters(), lr=0.05)
for step in range(300):
    diff = reward_model(win) - reward_model(lose)
    loss = -F.logsigmoid(diff).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 50, 299):
        print(f"step {step:3d}   loss {loss.item():.3f}")
print("learned weights:", reward_model.weight.detach().numpy()[0], "\ntrue weights   :", true_w)

# %%
win_t, lose_t = make_pairs(4000)
with torch.no_grad():
    acc = (reward_model(win_t) > reward_model(lose_t)).float().mean().item()
best = ((win_t.numpy() @ true_w) > (lose_t.numpy() @ true_w)).mean()
print(f"picks the preferred reply in {acc:.1%} of new pairs; knowing the true quality would give {best:.1%}")

# %% [markdown]
# From nothing but "this one, not that one", the model recovered the hidden weights. It cannot reach 100 percent because the judges themselves are noisy.
#
# Only differences were ever used, so a reward model has no meaningful zero. Add 1000 to every score and the loss is the same.
#
# ## 3. Reward hacking, and a leash
#
# A reward model is a stand-in for what we want, and it was trained on ordinary replies. Optimize hard against it and you leave the region where it can be trusted. This example can be computed exactly, with no training noise.
#
# - A reply is described by its length, from 1 to 40 words.
# - The model we start from, the **reference**, mostly writes about 10 words.
# - The reward model learned from ordinary replies that longer is better: it adds a fixed amount per word, forever.
# - True quality rises with length at first and then falls, as readers get bored.

# %%
L = np.arange(1, 41)
ref = np.exp(-0.5 * ((L - 10) / 3.5) ** 2); ref /= ref.sum()
proxy = 0.25 * L                                     # what the reward model says
truth = 0.25 * L - 0.009 * np.maximum(L - 10, 0) ** 2 - 0.0009 * np.maximum(L - 10, 0) ** 3    # what readers feel

fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].bar(L, ref, color="#2747D4"); ax[0].set_title("reference model: how often each length"); ax[0].set_xlabel("words")
ax[1].plot(L, proxy, color="#B7791F", label="reward model"); ax[1].plot(L, truth, color="#17694A", label="true quality"); ax[1].legend(); ax[1].set_ylim(-6, 11)
ax[1].set_title("they agree where the data was"); ax[1].set_xlabel("words"); plt.show()

# %% [markdown]
# The remedy is a leash: maximize reward **minus** a penalty for moving away from the reference. The distance is the KL divergence from week 5, and $\beta$ is the strength of the leash:
#
# $$\text{maximize}\quad \mathbb{E}_{\pi}[r] - \beta\,\mathrm{KL}(\pi \,\|\, \pi_{\text{ref}}) \qquad\Rightarrow\qquad \pi^*(x) \propto \pi_{\text{ref}}(x)\, e^{r(x)/\beta}$$
#
# The solution on the right is exact: take the reference and tilt it toward high reward.

# %%
def tilted(beta):
    logits = np.log(ref) + proxy / beta
    p = softmax(logits)
    kl = (p * (np.log(p + 1e-300) - np.log(ref))).sum()
    return p, kl

print("  beta   distance (KL)   reward model says   true quality   average length")
rows = []
for beta in [20, 5, 2, 1, 0.7, 0.5, 0.3, 0.2, 0.1]:
    p, kl = tilted(beta)
    rows.append((beta, kl, p @ proxy, p @ truth, p @ L))
    print(f"{beta:6.1f} {kl:12.2f} {p @ proxy:17.2f} {p @ truth:16.2f} {p @ L:14.1f}")

# %%
rows = np.array(rows)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(rows[:, 1], rows[:, 2], "o-", color="#B7791F", label="reward model's opinion")
ax.plot(rows[:, 1], rows[:, 3], "o-", color="#17694A", label="true quality")
ax.set_xlabel("distance from the reference (KL)"); ax.set_ylabel("average score"); ax.legend(); ax.set_title("Optimizing a stand-in: better, then worse"); plt.show()

# %% [markdown]
# With a loose leash (small beta) the reward model's score keeps climbing while true quality peaks and then collapses. This is **reward hacking**. You would not see it by watching the reward: you need an independent measurement.
#
# ## 4. A tiny language model
#
# Now the same ideas with text. The model answers questions such as "how was the soup ?". After pretraining, its replies are cheerful or grumpy about equally often. Our preference is for cheerful ones.

# %%
things = "soup room film trip song talk".split()
cheer = "great lovely fun sweet".split()
grump = "awful dull sad cold".split()

def pair_text(r):
    t = r.choice(things)
    w = lambda: r.choice(cheer if r.random() < 0.5 else grump)
    reply = r.choice([f"the {t} was {w()} and {w()} .", f"it was {w()} , {w()} and {w()} .", f"{w()} , we thought it was {w()} ."])
    return f"how was the {t} ?", reply

vocab = ["<pad>", "<bos>", "<end>"] + sorted({w for k in range(600) for s in pair_text(random.Random(k)) for w in s.split()})
stoi = {w: i for i, w in enumerate(vocab)}
PAD, BOS, END = 0, 1, 2
enc = lambda s: [stoi[w] for w in s.split()]
is_cheer = torch.tensor([w in cheer for w in vocab]); is_grump = torch.tensor([w in grump for w in vocab])

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, self.heads, D // self.heads).transpose(1, 2) for t in self.qkv(self.ln1(x)).chunk(3, dim=-1)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=48, heads=4, layers=2, context=24):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.lm_head = nn.LayerNorm(d), nn.Linear(d, vocab_size, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.lm_head(self.ln(x))

PROMPT = 1 + len(enc("how was the soup ?"))          # every prompt has the same length: <bos> + 5 words
MAX_REPLY = 11

def pad(seqs, T):
    return torch.tensor([s + [PAD] * (T - len(s)) for s in seqs])

torch.manual_seed(0)
reference = TinyGPT(len(vocab))
opt, r = torch.optim.AdamW(reference.parameters(), lr=3e-3), random.Random(0)
for step in range(300):
    ids = pad([[BOS] + enc(q) + enc(a) + [END] for q, a in (pair_text(r) for _ in range(32))], PROMPT + MAX_REPLY)
    loss = F.cross_entropy(reference(ids[:, :-1]).transpose(1, 2), ids[:, 1:], ignore_index=PAD)
    opt.zero_grad(); loss.backward(); opt.step()
print("pretraining loss:", round(loss.item(), 3), "  vocabulary:", len(vocab))

# %%
@torch.no_grad()
def sample(model, prompts, seed=0):
    """One sampled reply per prompt. Returns ids (batch, PROMPT + MAX_REPLY), padded after <end>."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.tensor([[BOS] + enc(p) for p in prompts])
    done = torch.zeros(len(ids), dtype=torch.bool)
    for _ in range(MAX_REPLY):
        p = model(ids)[:, -1].softmax(-1)
        nxt = torch.multinomial(p, 1, generator=g)[:, 0]
        nxt = torch.where(done, torch.tensor(PAD), nxt)
        done |= nxt == END
        ids = torch.cat([ids, nxt[:, None]], dim=1)
    return ids

def reply_logp(model, ids):
    """log-probability of each whole reply given its prompt: the sum over its tokens."""
    logp = model(ids[:, :-1]).log_softmax(-1)
    token = logp.gather(2, ids[:, 1:, None])[..., 0]          # log p of each token that was used
    keep = (ids[:, 1:] != PAD).float()
    keep[:, :PROMPT - 1] = 0                                  # do not count the prompt
    return (token * keep).sum(1)

def score(ids):
    """The judge: cheerful words minus grumpy words."""
    return (is_cheer[ids].sum(1) - is_grump[ids].sum(1)).float()

text = lambda row: " ".join(vocab[i] for i in row[PROMPT:].tolist() if i not in (PAD, END))
prompts = [f"how was the {t} ?" for t in things] * 50         # 300 prompts for measuring

GOOD_SHAPES = {tuple("X" if w in cheer + grump else "T" if w in things else w for w in pair_text(random.Random(k))[1].split()) for k in range(300)}
def measure(model):
    ids = sample(model, prompts, seed=123)
    kl = (reply_logp(model, ids) - reply_logp(reference, ids)).mean().item()        # sampled estimate of KL(model || reference)
    ch, gr = is_cheer[ids].sum().item(), is_grump[ids].sum().item()
    shape_ok = np.mean([tuple("X" if w in cheer + grump else "T" if w in things else w for w in text(i).split()) in GOOD_SHAPES for i in ids])
    return dict(cheerful=ch / max(1, ch + gr), kl=kl, wellformed=float(shape_ok)), ids

with torch.no_grad():
    m, ids = measure(reference)
print({k: round(v, 3) for k, v in m.items()})
for row in ids[:4]:
    print("  ", text(row), "   score", int(score(row[None])))

# %% [markdown]
# Three measurements to follow from here on:
#
# - **cheerful**: the share of mood words that are cheerful. This is what we want to raise.
# - **kl**: the distance from the reference, estimated from samples.
# - **wellformed**: the share of replies that follow one of the sentence patterns from pretraining. This is the independent check that nothing broke.
#
# ### The RLHF loop in miniature
#
# Sample replies, score them, push the log-probability of each reply up or down according to how much better than average it was, with the leash included in the reward. This is the bandit rule with whole replies as actions. (Real systems use PPO, which adds a cap on how far each update may go and a second network that predicts the baseline.)

# %%
def rl_tune(beta, steps=60, lr=1e-3, batch=48):
    model = copy.deepcopy(reference)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for step in range(steps):
        ids = sample(model, [prompts[i % 6] for i in range(batch)], seed=1000 + step)
        logp = reply_logp(model, ids)
        with torch.no_grad():
            drift = logp - reply_logp(reference, ids)
            reward = score(ids) - beta * drift
            advantage = (reward - reward.mean()) / (reward.std() + 1e-6)
        loss = -(advantage * logp).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model

rl_model = rl_tune(beta=0.3)
with torch.no_grad():
    m, ids = measure(rl_model)
print("after RL:", {k: round(v, 3) for k, v in m.items()})
for row in ids[:4]:
    print("  ", text(row))

# %% [markdown]
# It works, and every step needed fresh samples from the changing model and a reward for each. DPO removes that loop.
#
# ## 5. Direct preference optimization
#
# First, a preference dataset. For each prompt we take two replies sampled from the reference and let the judge pick. Ties are dropped. (The judge here is a written rule applied by a program. When the rule is a list of principles in plain language and the program is a strong language model, this is the idea behind constitutional methods.)

# %%
a = sample(reference, [prompts[i % 6] for i in range(900)], seed=5)
b = sample(reference, [prompts[i % 6] for i in range(900)], seed=6)
sa, sb = score(a), score(b)
keep = sa != sb
chosen = torch.where((sa > sb)[:, None], a, b)[keep]
rejected = torch.where((sa > sb)[:, None], b, a)[keep]
print("pairs kept:", len(chosen))
for i in range(3):
    print(f"  chosen  : {text(chosen[i])}\n  rejected: {text(rejected[i])}\n")

# %% [markdown]
# The DPO loss for one pair:
#
# $$L = -\log \sigma\Big(\beta\,\big[\underbrace{\log\pi(y_w) - \log\pi_{\text{ref}}(y_w)}_{\text{how much the winner went up}} \;-\; \underbrace{(\log\pi(y_l) - \log\pi_{\text{ref}}(y_l))}_{\text{how much the loser went up}}\big]\Big)$$
#
# It has the same form as the reward model's loss, with $\beta$ times the log-ratio playing the part of the reward. The model *is* the reward model. The reference is frozen, so its log-probabilities are computed once.

# %%
with torch.no_grad():
    ref_w, ref_l = reply_logp(reference, chosen), reply_logp(reference, rejected)

def dpo_loss(model, idx, beta):
    up_w = reply_logp(model, chosen[idx]) - ref_w[idx]
    up_l = reply_logp(model, rejected[idx]) - ref_l[idx]
    return -F.logsigmoid(beta * (up_w - up_l)).mean()

def dpo_tune(beta, steps=120, lr=5e-4, batch=32):
    model, g = copy.deepcopy(reference), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(chosen), (batch,), generator=g)
        loss = dpo_loss(model, idx, beta)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return model, losses

print("loss before training:", round(dpo_loss(reference, torch.arange(64), 0.5).item(), 4), "  log 2 =", round(math.log(2), 4))

# %% [markdown]
# At the start the model equals its reference, every ratio is zero, and the loss is $-\log \sigma(0) = \log 2$, whatever beta is.

# %%
results = {}
for beta in (0.05, 0.2, 1.0, 5.0):
    model, losses = dpo_tune(beta)
    with torch.no_grad():
        m, ids = measure(model)
    results[beta] = (m, losses)
    print(f"beta {beta:4.2f}   cheerful {m['cheerful']:.2f}   distance from reference {m['kl']:6.2f}   wellformed {m['wellformed']:.2f}   e.g. {text(ids[0])}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
betas = list(results)
ax[0].plot([results[b][0]["kl"] for b in betas], [results[b][0]["cheerful"] for b in betas], "o-", color="#17694A", label="cheerful")
ax[0].plot([results[b][0]["kl"] for b in betas], [results[b][0]["wellformed"] for b in betas], "o-", color="#B3261E", label="wellformed")
for b in betas:
    ax[0].annotate(f"β={b}", (results[b][0]["kl"], results[b][0]["cheerful"]), fontsize=8, xytext=(4, -12), textcoords="offset points")
ax[0].set_xlabel("distance from the reference (KL)"); ax[0].set_ylim(0, 1.05); ax[0].legend(); ax[0].set_title("What each beta bought, and what it cost")
for b in betas:
    ax[1].plot(results[b][1], label=f"β={b}")
ax[1].set_xlabel("step"); ax[1].set_ylabel("DPO loss"); ax[1].legend(fontsize=8); ax[1].set_title("Losses are not comparable across beta"); plt.tight_layout(); plt.show()

# %% [markdown]
# Beta works as the leash. A small beta lets the ratios grow large before the loss is satisfied, so the model moves far. A large beta is satisfied by a small move.
#
# ### Do both log-probabilities go up?
#
# The loss rewards a wider **gap**. It does not require the preferred reply to become more likely. Look at the average change of each.

# %%
model, _ = dpo_tune(0.2)
with torch.no_grad():
    print("change in log-probability of preferred replies: %+.2f" % (reply_logp(model, chosen) - ref_w).mean().item())
    print("change in log-probability of rejected replies : %+.2f" % (reply_logp(model, rejected) - ref_l).mean().item())

# %% [markdown]
# Both went **down**. The rejected replies fell further, so the gap widened and the loss was satisfied. Where did the probability go? To strings that are in neither pile, which is why the well-formed share collapsed at small beta. The loss had no opinion about those strings, because no pair contained them.
#
# This happens in real training too, in milder form, and it surprises people the first time. It is a good reason to watch samples and an independent metric, and not the loss.
#
# Compare with the reinforcement learning run: at a similar distance from the reference its replies stayed well formed far more often. That method keeps sampling from the *current* model, so odd strings show up and get judged. DPO here learned from a fixed set of pairs. The price of the first is the sampling loop, and one toy run does not settle which is better.
#
# ## On your own machine
#
# The `trl` library implements these methods on top of `transformers`. A preference dataset has the columns `prompt`, `chosen` and `rejected`.
#
# ```python
# from datasets import Dataset
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from trl import DPOConfig, DPOTrainer
#
# name = "path-or-name-of-an-instruction-tuned-model"
# model, tok = AutoModelForCausalLM.from_pretrained(name), AutoTokenizer.from_pretrained(name)
# data = Dataset.from_list([
#     {"prompt": "How was the soup?", "chosen": "Lovely, thank you for asking.", "rejected": "Bad."},
#     # ... thousands more
# ])
# args = DPOConfig(output_dir="dpo-out", beta=0.1, learning_rate=5e-6, per_device_train_batch_size=2)
# DPOTrainer(model=model, args=args, train_dataset=data, processing_class=tok).train()
# ```
#
# With no reference model given, the trainer makes a frozen copy of the starting model. Argument names change between library versions, so check the documentation of the version you install.
#
# ## Recap
#
# - A policy can learn from rewards alone: raise the probability of what did better than usual.
# - A reward model turns "A is better than B" into a score, through a logistic loss on the difference.
# - A reward model is a stand-in. Optimize it without a leash and it stops meaning what you hoped.
# - DPO gets to a similar place without sampling or a separate reward model, and beta sets how far the model may move.
#
# Next: the practice notebook.
