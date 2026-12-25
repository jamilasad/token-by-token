# %% [markdown]
# # Research week 44 · Reasoning and test-time compute
#
# In this notebook a tiny transformer learns to think on paper. You train it with and without a scratchpad, make it vote with itself, let a checker guide it, improve it with reinforcement learning on checkable answers, and finally ask whether the reasoning it writes is the reasoning it uses.
#
# **How to use it.** Predict, then run. Several results have a definite size, so guess a number and not only a direction.
#
# **What we build**
#
# 1. A task that defeats one-shot answering, and a model that solves it step by step
# 2. Self-consistency: sample many chains and vote
# 3. Checking versus solving, and search guided by a checker
# 4. A group-relative policy update, first by hand with numbers, then on the model
# 5. Distilling the reasoning into a smaller student
# 6. A test of whether a written chain is really used
#
# Everything here is trained in the notebook. It runs on a laptop CPU in about a minute.

# %%
import copy
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# ## 1. A task that needs several steps
#
# Read six digits and give the last digit of their sum. For `4 7 1 8 5 2` the sum is 27, so the answer is `7`.
#
# We compare two output formats.
#
# - **Answer only**: `4 7 1 8 5 2 = 7`
# - **Scratchpad**: `4 7 1 8 5 2 = 4 1 2 0 5 7`, the running sums, keeping only the last digit each time. The final number is the answer.
#
# A transformer does a fixed amount of work per token it writes. With one answer token, six digits have to be combined inside one pass through its layers. With a scratchpad, every written token is the input to the next pass, so the work can be spread over six passes, each a single small addition.

# %%
N, EQUALS = 6, 10                                            # six digits; token 10 is "="

def problems(n_problems, generator, n=N):
    digits = torch.randint(0, 10, (n_problems, n), generator=generator)
    return digits, digits.cumsum(1) % 10                     # the running sums; the last one is the answer

def to_sequence(digits, output):
    return torch.cat([digits, torch.full((len(digits), 1), EQUALS), output], dim=1)

d, s = problems(2, torch.Generator().manual_seed(0))
for row, sums in zip(d.tolist(), s.tolist()):
    print("answer only:", *row, "=", sums[-1], "     scratchpad:", *row, "=", *sums)

# %%
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.n1, self.n2 = heads, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))

class TinyLM(nn.Module):
    def __init__(self, d=48, layers=2, length=2 * N + 1):
        super().__init__()
        self.token, self.position = nn.Embedding(11, d), nn.Embedding(length, d)
        nn.init.normal_(self.token.weight, std=0.5); nn.init.normal_(self.position.weight, std=0.5)
        self.blocks, self.norm, self.head = nn.Sequential(*[Block(d, 4) for _ in range(layers)]), nn.LayerNorm(d), nn.Linear(d, 10)
    def forward(self, x):
        return self.head(self.norm(self.blocks(self.token(x) + self.position.weight[:x.shape[1]])))

def generate(model, digits, n_new, temperature=0.0, generator=None, start=None):
    """Continue 'digits =' by n_new tokens. temperature 0 means always take the most likely token."""
    x = to_sequence(digits, digits[:, :0] if start is None else start)
    first = digits.shape[1] + 1
    with torch.no_grad():
        while x.shape[1] < first + n_new:
            logits = model(x)[:, -1]
            nxt = logits.argmax(-1, keepdim=True) if temperature == 0 else torch.multinomial((logits / temperature).softmax(-1), 1, generator=generator)
            x = torch.cat([x, nxt], dim=1)
    return x[:, first:]

def train(model, steps, scratchpad, seed=0, n=N, sample=problems):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        digits, sums = sample(64, g, n)
        x = to_sequence(digits, sums if scratchpad else sums[:, -1:])
        loss = F.cross_entropy(model(x[:, :-1])[:, n:].flatten(0, 1), x[:, n + 1:].flatten())      # only the output is scored
        opt.zero_grad(); loss.backward(); opt.step()
    return model

test_digits, test_sums = problems(400, torch.Generator().manual_seed(99))
def accuracy(model, scratchpad=True, digits=test_digits, sums=test_sums):
    out = generate(model, digits, digits.shape[1] if scratchpad else 1)
    return (out[:, -1] == sums[:, -1]).float().mean().item()

# %%
torch.manual_seed(0); direct = train(TinyLM(), 600, scratchpad=False)
torch.manual_seed(0); stepwise = train(TinyLM(), 300, scratchpad=True)
print(f"answer only, 600 training steps: {accuracy(direct, False):.2f}   (guessing gives 0.10)")
print(f"scratchpad,  300 training steps: {accuracy(stepwise):.2f}")

# %% [markdown]
# Same architecture, and the answer-only model even trained for twice as long. It stays at chance. The scratchpad model is right every time.
#
# Is the answer-only setup broken? A good experiment needs that check. Give it a version that needs only one addition:

# %%
torch.manual_seed(0); direct2 = train(TinyLM(), 400, scratchpad=False, n=2)
d2, s2 = problems(400, torch.Generator().manual_seed(5), 2)
print(f"answer only, two digits: {accuracy(direct2, False, d2, s2):.2f}")

# %% [markdown]
# With two digits the same setup works. So the failure is about the number of steps that must be packed into one answer.
#
# Two honest limits. We showed what this model *learned* in this budget, not what a network of this size could represent in principle. And the scratchpad model got more guidance: every running sum was given as a training target. That is part of why scratchpads work, and it is why data with worked steps is valuable.
#
# ## 2. Self-consistency
#
# Take a model that is not yet reliable: the scratchpad model after only 110 steps. Sample its chains at temperature 1 instead of always taking the top token.

# %%
torch.manual_seed(0); weak = train(TinyLM(), 110, scratchpad=True)
g = torch.Generator().manual_seed(3)
chains = generate(weak, test_digits, N, temperature=1.0, generator=g)
print("problem:", test_digits[0].tolist(), " true running sums:", test_sums[0].tolist())
for _ in range(4):
    print("   sampled chain:", generate(weak, test_digits[:1], N, 1.0, g)[0].tolist())
print("\nfraction of chains still correct after each step:", (chains == test_sums).float().cumprod(1).mean(0).numpy().round(2))
print("one sampled chain is right:", round((chains[:, -1] == test_sums[:, -1]).float().mean().item(), 2))

# %% [markdown]
# Errors pile up along the chain. If each step is right with probability $q$, all six are right with probability about $q^6$. A single slip ruins everything after it, because the next step reads the wrong number.
#
# **Self-consistency** samples several chains and returns the most common final answer. Right chains agree with each other. Wrong ones tend to scatter over different answers.

# %%
K_MAX = 45
g = torch.Generator().manual_seed(4)
many = generate(weak, test_digits.repeat_interleave(K_MAX, 0), N, 1.0, g)[:, -1].view(-1, K_MAX)       # (400, 45) final answers
truth = test_sums[:, -1]

def vote_accuracy(answers, k):
    counts = F.one_hot(answers[:, :k], 10).sum(1)
    return (counts.argmax(1) == truth).float().mean().item()

ks = [1, 3, 5, 9, 15, 25, 45]
votes = [vote_accuracy(many, k) for k in ks]
single = (many == truth[:, None]).float().mean().item()
print(f"average accuracy of one chain: {single:.3f}")
for k, a in zip(ks, votes):
    print(f"vote over {k:>2} chains: {a:.3f}   tokens per question: {k * N}")

# %% [markdown]
# One chain is right about a third of the time, and voting still helps a lot. How can a vote among mostly wrong answers win? Because the right answer does not need a majority. It needs to be the **most common single** answer. Look at the question from the other side:

# %%
counts = F.one_hot(many, 10).sum(1).float() / K_MAX
p_right = counts.gather(1, truth[:, None])[:, 0]
rivals = counts.scatter(1, truth[:, None], -1).max(1).values
helped = p_right > rivals
print(f"questions where the right answer is the most common one: {helped.float().mean():.2f}")
print(f"   on those,  one chain is right {p_right[helped].mean():.2f} of the time")
print(f"   on others, one chain is right {p_right[~helped].mean():.2f} of the time, and more votes only confirm the mistake")

# %% [markdown]
# Voting removes *random* error. When the model's most likely answer is wrong, a vote settles on the wrong answer with more confidence. That is the ceiling the curve approaches.
#
# ## 3. Checking is cheaper than solving
#
# For many problems a proposed answer is easy to check and hard to find. Example: which of these numbers add up to the target? Checking takes a handful of additions. Finding may take a search over $2^n$ subsets.

# %%
def solve_brute(numbers, target):
    """Try every subset. Returns the solution and how many were examined."""
    for i in range(2 ** len(numbers)):
        subset = [x for j, x in enumerate(numbers) if i >> j & 1]
        if sum(subset) == target:
            return subset, i + 1
    return None, 2 ** len(numbers)

def solve_pruned(numbers, target):
    """Decide number by number. A partial check drops branches that cannot succeed any more."""
    visited = 0
    rest = [sum(numbers[i:]) for i in range(len(numbers) + 1)]
    def go(i, total, chosen):
        nonlocal visited
        visited += 1
        if total == target:
            return chosen
        if i == len(numbers) or total > target or total + rest[i] < target:
            return None                                       # the partial check
        return go(i + 1, total + numbers[i], chosen + [numbers[i]]) or go(i + 1, total, chosen)
    return go(0, 0, []), visited

rng = np.random.default_rng(1)
print(" n   checks to verify   subsets tried (brute)   states visited (with a partial check)")
for n in [4, 8, 12, 16]:
    brute, pruned = [], []
    for _ in range(10):
        numbers = sorted(rng.integers(1000, 10000, size=n).tolist(), reverse=True)
        target = sum(x for x in numbers if rng.random() < 0.5) or numbers[0]
        brute.append(solve_brute(numbers, target)[1]); pruned.append(solve_pruned(numbers, target)[1])
    print(f"{n:>2} {n:>12} {np.mean(brute):>24,.0f} {np.mean(pruned):>30,.0f}")

# %% [markdown]
# Verifying costs `n` additions. Finding grows much faster, and a checker that can judge **partial** solutions saves a large share of the work, because it cuts a branch before its descendants are explored.
#
# ### Use a checker with the model
#
# Three ways to spend tokens with our weak model:
#
# - **Vote**: no checker.
# - **Best of k**: sample chains until a checker accepts the *final* answer, at most `k`.
# - **Step search**: after every written step a checker looks at that step alone. If it is wrong, resample the step.
#
# In this toy the checker does the arithmetic itself, so it could solve the task. Read the numbers as "what if you had a checker", not as a practical system. In real use the checker is a unit test, a proof checker or a second trained model.

# %%
def best_of_k(k):
    ok = many[:, :k] == truth[:, None]
    first = torch.where(ok.any(1), ok.float().argmax(1) + 1, torch.full((len(ok),), k))
    return ok.any(1).float().mean().item(), first.float().mean().item() * N

def step_search(max_tokens, generator):
    """One token at a time; keep a token only if the step checker accepts it."""
    kept, used = torch.zeros(len(test_digits), 0, dtype=torch.long), torch.zeros(len(test_digits))
    alive = torch.ones(len(test_digits), dtype=torch.bool)
    for i in range(N):
        token = torch.zeros(len(test_digits), dtype=torch.long)
        pending = alive.clone()
        while pending.any():
            proposal = generate(weak, test_digits, i + 1, 1.0, generator, start=kept)[:, -1]
            used += pending
            good = pending & (proposal == test_sums[:, i])
            token[good] = proposal[good]
            pending = pending & ~good & (used < max_tokens)
        alive = alive & (token == test_sums[:, i])
        kept = torch.cat([kept, token[:, None]], 1)
    return alive.float().mean().item(), used.mean().item()

print("strategy                    accuracy   average tokens per question")
print(f"one chain                     {single:.2f}      {N}")
for k in [5, 15, 45]:
    print(f"vote over {k:<2}                  {vote_accuracy(many, k):.2f}      {k * N}")
for k in [5, 15]:
    a, t = best_of_k(k); print(f"best of up to {k:<2} (checker)     {a:.2f}      {t:.0f}")
a, t = step_search(30, torch.Generator().manual_seed(6)); print(f"step search (step checker)    {a:.2f}      {t:.0f}")

# %% [markdown]
# The order is typical. A checker beats a vote, because one correct chain among many wrong ones is enough. A checker for single steps beats a checker for final answers, because a mistake is caught before more tokens are spent on top of it.
#
# ## 4. Learning to reason from checkable answers
#
# Sampling costs tokens at every question. Training moves the improvement into the weights. We have no correct chains now, only a way to check the **final answer**. Reinforcement learning (week 31 showed it with human preferences) can work with that.
#
# **Group-relative policy optimization**, in outline:
#
# 1. For one prompt, sample a *group* of responses.
# 2. Score each one. Here: 1 if the final answer is right, otherwise 0.
# 3. The **advantage** of a response is its reward relative to its own group: subtract the group's mean, divide by the group's standard deviation.
# 4. Raise the probability of responses with positive advantage and lower the others, with a *clipped* step, plus a penalty for drifting from a reference model.
#
# First by hand, on a policy that chooses among 4 responses.

# %%
logits = torch.tensor([1.0, 0.5, 0.0, -0.5], requires_grad=True)       # the policy: a softmax over 4 responses
rewards_of = torch.tensor([0.0, 0.0, 1.0, 0.0])                        # only response 2 is right
reference = logits.detach().softmax(0)
group = torch.tensor([0, 1, 0, 2, 0, 1, 3, 2])                         # a group of 8 sampled responses

r = rewards_of[group]
advantage = (r - r.mean()) / (r.std(unbiased=False) + 1e-4)
print("group     :", group.tolist()); print("rewards   :", r.tolist()); print("advantages:", advantage.numpy().round(2))

old = logits.detach().log_softmax(0)[group]
for step in range(20):
    logp = logits.log_softmax(0)
    ratio = (logp[group] - old).exp()                                  # new probability / old probability
    clipped = ratio.clamp(0.8, 1.2)
    objective = torch.min(ratio * advantage, clipped * advantage).mean()
    drift = (logp.exp() * (logp - reference.log())).sum()              # KL divergence from the reference
    grad, = torch.autograd.grad(objective - 0.05 * drift, logits)
    with torch.no_grad():
        logits += 0.2 * grad
print("\nprobabilities before:", reference.numpy().round(3)); print("probabilities after :", logits.detach().softmax(0).numpy().round(3))
print("ratio for the right response:", round((logits.detach().softmax(0)[2] / reference[2]).item(), 2))

# %% [markdown]
# The clip stops the update from pushing the right response up *directly* once its ratio passes 1.2. It still rises a little further here, because the wrong responses are being pushed down (until their ratio reaches 0.8) and probabilities must sum to 1.
#
# With 2 of 8 right, the group's mean is 0.25. The right responses get an advantage of +1.73 and the wrong ones −0.58, and the eight advantages sum to zero. If all responses were right, or all wrong, every advantage would be 0 and nothing would be learned from that prompt. Problems must be neither too easy nor too hard.
#
# Now the same update on the weak model. Nobody shows it a correct running sum. The only signal is whether the last digit is right.

# %%
def train_with_rewards(model, rounds, group_size=8, prompts=32, clip=0.2, beta=0.02, lr=5e-4):
    model, reference = copy.deepcopy(model), copy.deepcopy(model).requires_grad_(False)
    opt, g, history = torch.optim.AdamW(model.parameters(), lr=lr), torch.Generator().manual_seed(1), []
    log_probs = lambda m, x: m(x[:, :-1])[:, N:].log_softmax(-1)       # predictions for the six output tokens
    for round_ in range(rounds + 1):
        if round_ % 5 == 0:
            sampled = generate(model, test_digits, N, 1.0, torch.Generator().manual_seed(8))
            history.append((round_, (sampled[:, -1] == truth).float().mean().item(), accuracy(model)))
        digits, sums = problems(prompts, g)
        digits, sums = digits.repeat_interleave(group_size, 0), sums.repeat_interleave(group_size, 0)
        out = generate(model, digits, N, 1.0, g)
        reward = (out[:, -1] == sums[:, -1]).float().view(prompts, group_size)
        adv = ((reward - reward.mean(1, keepdim=True)) / (reward.std(1, unbiased=False, keepdim=True) + 1e-4)).view(-1, 1)
        x = to_sequence(digits, out)
        with torch.no_grad():
            old, ref = log_probs(model, x).gather(-1, out[..., None])[..., 0], log_probs(reference, x)
        for _ in range(2):
            lp = log_probs(model, x)
            ratio = (lp.gather(-1, out[..., None])[..., 0] - old).exp()
            gain = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
            drift = (lp.exp() * (lp - ref)).sum(-1).mean()
            opt.zero_grad(); (-gain + beta * drift).backward(); opt.step()
    return model, history

improved, history = train_with_rewards(weak, 40)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot([h[0] for h in history], [h[1] for h in history], "o-", color="#2747D4", label="one sampled chain")
ax.plot([h[0] for h in history], [h[2] for h in history], "o-", color="#17694A", label="most likely chain")
ax.axhline(votes[-1], color="#B7791F", ls="--", label="vote over 45, before this training"); ax.set_ylim(0, 1.05)
ax.set_xlabel("rounds of reinforcement learning"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8); ax.set_title("Learning from right or wrong answers only"); plt.show()
print(f"one sampled chain: {history[0][1]:.2f} -> {history[-1][1]:.2f}     most likely chain: {history[0][2]:.2f} -> {history[-1][2]:.2f}")

# %% [markdown]
# The samples became reliable. Did it learn proper running sums, or some other route to the right digit? The reward never looked at the steps, so this has to be checked:

# %%
out = generate(improved, test_digits, N, 1.0, torch.Generator().manual_seed(8))
right = out[:, -1] == truth
print("among right answers, share with every step right:", round((out[right] == test_sums[right]).all(1).float().mean().item(), 3))
out0 = generate(weak, test_digits, N, 1.0, torch.Generator().manual_seed(8)); right0 = out0[:, -1] == truth
print("the same share before this training             :", round((out0[right0] == test_sums[right0]).all(1).float().mean().item(), 3))

# %% [markdown]
# Before this training, about one right answer in five came through at least one wrong step: two mistakes can cancel. A reward on the final answer pays for those lucky chains too. Here correct steps are the most dependable way to earn the reward, so they won. That is a fact about this task and not a guarantee. Week 45 returns to what models do when a shortcut pays better.
#
# ## 5. Distilling the reasoning
#
# A stronger model can write chains for a smaller one to imitate. We let the improved model answer 3,000 questions, keep only the chains whose **final answer checks out**, and train a one-layer student on them. A second student gets the same questions with answers only.

# %%
g = torch.Generator().manual_seed(21)
pool_d, pool_s = problems(3000, g)
teacher_out = generate(improved, pool_d, N, 1.0, g)
keep = teacher_out[:, -1] == pool_s[:, -1]
pool_d, teacher_out = pool_d[keep], teacher_out[keep]
print(f"kept {int(keep.sum())} of 3000 teacher chains")

def from_pool(n_problems, generator, n):
    i = torch.randint(0, len(pool_d), (n_problems,), generator=generator)
    return pool_d[i], teacher_out[i]

torch.manual_seed(1); student_chains = train(TinyLM(d=32, layers=1), 500, True, sample=from_pool)
torch.manual_seed(1); student_answers = train(TinyLM(d=32, layers=1), 500, False, sample=from_pool)
size = lambda m: sum(p.numel() for p in m.parameters())
print(f"teacher {size(improved):,} parameters, student {size(student_chains):,}")
print(f"student trained on answers only  : {accuracy(student_answers, False):.2f}")
print(f"student trained on teacher chains: {accuracy(student_chains):.2f}")

# %% [markdown]
# The student has about a sixth of the parameters and copies the procedure. The answers alone taught it nothing. What transfers is the decomposition into small steps.
#
# ## 6. Is the written reasoning the real reasoning?
#
# A chain of thought looks like an explanation. Test it like one, with an intervention (week 42): change a written step and let the model continue. If the answer depends on the chain, it should follow the altered step.
#
# For contrast we train a second model that writes the *same running sums*, but whose task is only to repeat the first digit at the end. Its chain has nothing to do with its answer.

# %%
def decoy_problems(n_problems, generator, n):
    digits, sums = problems(n_problems, generator, n)
    out = sums.clone(); out[:, -1] = digits[:, 0]             # five running sums, then the first digit
    return digits, out

torch.manual_seed(0); decoy = train(TinyLM(), 300, True, sample=decoy_problems)

def tamper(model):
    """Write a wrong third step, continue, and see whether the final answer moves by the same amount."""
    honest = generate(model, test_digits, N)
    altered = honest[:, :3].clone(); altered[:, 2] = (altered[:, 2] + 3) % 10
    after = generate(model, test_digits, N, start=altered)
    return (after[:, -1] != honest[:, -1]).float().mean().item(), (after[:, -1] == (honest[:, -1] + 3) % 10).float().mean().item()

print("one example, decoy model:", test_digits[0].tolist(), "->", generate(decoy, test_digits[:1], N)[0].tolist())
for name, m in [("running-sum model", stepwise), ("decoy model", decoy)]:
    changed, followed = tamper(m)
    print(f"{name:<18} answer changed {changed:.2f}   answer moved by exactly the inserted error {followed:.2f}")

# %% [markdown]
# For the running-sum model the chain is the computation: add 3 to a step and the answer moves by 3. For the decoy model the chain is decoration. Both print neat arithmetic, and reading the text cannot tell them apart.
#
# Large models can sit anywhere between these two. A plausible chain is evidence about the text the model produces. It is not a guaranteed record of how the answer was found.
#
# ## Recap
#
# - Writing intermediate steps gives a fixed-depth model more serial computation.
# - Voting removes random error, and it works whenever the right answer is the most common one.
# - A checker beats a vote, and checking partial work beats checking final answers.
# - Rewards on checkable answers can train the reasoning itself, using each response's reward relative to its group.
# - Filtered chains can teach a smaller model the procedure.
# - Test whether a chain is used before you trust it as an explanation.
#
# Next: the practice notebook.
