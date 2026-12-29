# %% [markdown]
# # Research week 44 · Practice: reasoning and test-time compute
#
# Seven exercises: the arithmetic of voting, a scratchpad for addition, search with a partial check, a group-relative update, and a test of whether a chain is really used.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

# %% [markdown]
# ## Exercise 1 · When does a majority help?
#
# Each of `n` independent answers is right with probability `p` (`n` is odd). All wrong answers agree with each other, which is the worst case for voting. Write `majority_accuracy(p, n)`, the probability that more than half are right:
#
# $$\sum_{k=(n+1)/2}^{n} \binom{n}{k} p^k (1-p)^{n-k}$$
#
# The bracket $\binom{n}{k}$ counts in how many ways $k$ of the $n$ answers can be right. For $n = 3$ and $k = 2$ there are 3 ways: right-right-wrong, right-wrong-right and wrong-right-right.
#
# Predict first: for `p = 0.6`, how many votes do you need to pass 0.9?
#
# <details><summary>Hint</summary>
#
# `math.comb(n, k)` gives the number in the bracket: `math.comb(3, 2)` is 3. Sum with a generator expression over `range((n + 1) // 2, n + 1)`.
#
# </details>

# %%
def majority_accuracy(p, n):
    ### BEGIN SOLUTION
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range((n + 1) // 2, n + 1))
    ### END SOLUTION

# %%
assert majority_accuracy(0.6, 1) == 0.6, "one vote changes nothing"
assert abs(majority_accuracy(0.6, 3) - 0.648) < 1e-9, "for n=3: 3 p^2 (1-p) + p^3"
assert abs(majority_accuracy(0.5, 41) - 0.5) < 1e-9, "at p = 0.5 voting does nothing"
assert majority_accuracy(0.4, 41) < 0.15, "below 0.5 a majority vote makes things worse in this worst case"
need = next(n for n in range(1, 200, 2) if majority_accuracy(0.6, n) > 0.9)
print(f"✓ Exercise 1   with p = 0.6 you need {need} votes to pass 0.9")

# %% [markdown]
# ## Exercise 2 · Voting over scattered answers
#
# Usually wrong answers do **not** agree with each other. Write `vote_accuracy(p, n, n_wrong, trials, rng)` by simulation: each answer is right (label 0) with probability `p`, otherwise it is one of `n_wrong` wrong labels, chosen uniformly. The most common label wins, and a tie is broken at random. Return the fraction of trials in which label 0 wins.
#
# <details><summary>Hint</summary>
#
# Draw all labels as an array of shape `(trials, n)`. Count each label with a loop over `range(n_wrong + 1)`. To break ties at random, add noise between 0 and 0.5 to the counts before `argmax`.
#
# </details>

# %%
def vote_accuracy(p, n, n_wrong, trials, rng):
    ### BEGIN SOLUTION
    right = rng.random((trials, n)) < p
    labels = np.where(right, 0, rng.integers(1, n_wrong + 1, size=(trials, n)))
    counts = np.stack([(labels == l).sum(axis=1) for l in range(n_wrong + 1)], axis=1).astype(float)
    counts += rng.random(counts.shape) * 0.5
    return float((counts.argmax(axis=1) == 0).mean())
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
assert abs(vote_accuracy(0.6, 5, 1, 20_000, rng) - majority_accuracy(0.6, 5)) < 0.015, "with a single wrong label this is the majority formula"
assert abs(vote_accuracy(0.3, 1, 9, 20_000, rng) - 0.3) < 0.015, "one vote should be right 30% of the time"
print("p = 0.3, wrong answers spread over 9 labels:", [round(vote_accuracy(0.3, n, 9, 4000, rng), 2) for n in [1, 5, 15, 45]])
print("p = 0.3, all wrong answers identical       :", [round(vote_accuracy(0.3, n, 1, 4000, rng), 2) for n in [1, 5, 15, 45]])
assert vote_accuracy(0.3, 45, 9, 4000, rng) > 0.9, "30% is enough when the other 70% disagree among themselves"
assert vote_accuracy(0.3, 45, 1, 4000, rng) < 0.02, "30% is hopeless when the other 70% agree"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · A scratchpad for addition
#
# Write `add_with_scratchpad(a, b)` for two non-negative integers. Work from the ones column to the left. Return `(steps, answer)` where `steps` is a list of tuples `(digit_a, digit_b, carry_in, digit_out, carry_out)`, one per column, and `answer` is an integer **assembled from the written digits only**. Use as many columns as the longer number has. A final carry becomes the leading digit.
#
# Example: `add_with_scratchpad(478, 356)` has the steps `(8, 6, 0, 4, 1)`, `(7, 5, 1, 3, 1)`, `(4, 3, 1, 8, 0)`.

# %%
def add_with_scratchpad(a, b):
    ### BEGIN SOLUTION
    steps, carry, answer = [], 0, 0
    columns = max(len(str(a)), len(str(b)))
    for i in range(columns):
        da, db = a // 10 ** i % 10, b // 10 ** i % 10
        total = da + db + carry
        steps.append((da, db, carry, total % 10, total // 10))
        carry = total // 10
        answer += (total % 10) * 10 ** i
    return steps, answer + carry * 10 ** columns
    ### END SOLUTION

# %%
steps, answer = add_with_scratchpad(478, 356)
assert steps == [(8, 6, 0, 4, 1), (7, 5, 1, 3, 1), (4, 3, 1, 8, 0)], f"unexpected steps {steps}"
assert answer == 834
rng = np.random.default_rng(1)
for a, b in rng.integers(0, 100_000, size=(300, 2)):
    assert add_with_scratchpad(int(a), int(b))[1] == a + b, f"wrong answer for {a} + {b}"
assert add_with_scratchpad(999, 1) == ([(9, 1, 0, 0, 1), (9, 0, 1, 0, 1), (9, 0, 1, 0, 1)], 1000), "carries must travel all the way"
print("✓ Exercise 3   the carry is the only thing a step needs to know about all earlier steps")

# %% [markdown]
# ## Exercise 4 · Search with a partial check
#
# Given positive `numbers` and a `target`, find a subset with that sum. Write `search(numbers, target, budget)` as a depth-first search that decides the numbers in order, trying "take it" before "leave it".
#
# - Count a state each time you look at one (including the start). Stop when the count reaches `budget` without a solution.
# - Prune a state when its sum is above the target, or when even taking all remaining numbers cannot reach the target.
#
# Return `(solution, visited)`, where `solution` is a list of numbers or `None`.
#
# <details><summary>Hint</summary>
#
# Use a stack of tuples `(index, total, chosen)`. Pop a state, count it, test it, and push "leave" first and "take" second, so that "take" is popped next. Precompute the sum of the remaining numbers for every index.
#
# </details>

# %%
def search(numbers, target, budget):
    ### BEGIN SOLUTION
    rest = [sum(numbers[i:]) for i in range(len(numbers) + 1)]
    stack, visited = [(0, 0, [])], 0
    while stack and visited < budget:
        i, total, chosen = stack.pop()
        visited += 1
        if total == target:
            return chosen, visited
        if i == len(numbers) or total > target or total + rest[i] < target:
            continue
        stack.append((i + 1, total, chosen))
        stack.append((i + 1, total + numbers[i], chosen + [numbers[i]]))
    return None, visited
    ### END SOLUTION

# %%
found, visited = search([9, 7, 4, 2], 11, 1000)
assert found is not None and sum(found) == 11, "9 + 2 or 7 + 4 are solutions"
assert search([9, 7, 4, 2], 100, 1000) == (None, 1), "if everything together is too small, the first check should end the search"
assert search([5, 3], 1, 1000)[0] is None, "there is no solution here"
assert search([9, 7, 4, 2], 6, 2)[1] <= 2, "respect the budget"
rng, seen = np.random.default_rng(2), []
for _ in range(30):
    numbers = sorted(rng.integers(100, 1000, size=14).tolist(), reverse=True)
    target = sum(numbers[i] for i in rng.choice(14, size=6, replace=False))
    solution, visited = search(numbers, target, 10 ** 6)
    assert solution is not None and sum(solution) == target
    seen.append(visited)
print(f"✓ Exercise 4   14 numbers: {np.mean(seen):,.0f} states on average, out of up to {2 ** 15 - 1:,} in the full tree")

# %% [markdown]
# ## Exercise 5 · Group-relative advantages
#
# `rewards` has shape `(prompts, group_size)`. Write `group_advantages(rewards, eps=1e-4)`: subtract each group's own mean and divide by its own standard deviation (dividing by $n$, not $n-1$) plus `eps`.

# %%
def group_advantages(rewards, eps=1e-4):
    ### BEGIN SOLUTION
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + eps)
    ### END SOLUTION

# %%
R = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
A = group_advantages(R)
assert A.shape == R.shape
assert torch.allclose(A.sum(1), torch.zeros(3), atol=1e-4), "advantages in a group should sum to zero"
assert A[0, 0] > A[1, 0] > 0, "being right in a group that mostly failed should count for more than being right in an easy group"
assert torch.allclose(A[2], torch.zeros(4)), "if everyone is right there is nothing to learn"
print("✓ Exercise 5\n", A)

# %% [markdown]
# ## Exercise 6 · The clipped update
#
# Write `clipped_objective(new_logp, old_logp, advantage, clip)`, the quantity to **maximize**:
#
# $$\frac{1}{n}\sum_i \min\big(\rho_i A_i,\; \text{clamp}(\rho_i, 1-c, 1+c)\, A_i\big) \qquad \rho_i = \frac{\pi_{\text{new}}(i)}{\pi_{\text{old}}(i)}$$
#
# The inputs are **log**-probabilities of the sampled responses. The check cell then uses your function to train a policy over 5 candidate answers, of which one is right.
#
# <details><summary>Hint</summary>
#
# The ratio of two probabilities is the exponential of the difference of their logarithms.
#
# </details>

# %%
def clipped_objective(new_logp, old_logp, advantage, clip):
    ### BEGIN SOLUTION
    ratio = (new_logp - old_logp).exp()
    return torch.min(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
    ### END SOLUTION

# %%
zero = torch.zeros(1)
assert abs(clipped_objective(zero, zero, torch.tensor([2.0]), 0.2).item() - 2.0) < 1e-6, "with no change the ratio is 1"
assert abs(clipped_objective(torch.tensor([math.log(1.5)]), zero, torch.tensor([1.0]), 0.2).item() - 1.2) < 1e-5, "a gain beyond the clip should not count"
assert abs(clipped_objective(torch.tensor([math.log(1.5)]), zero, torch.tensor([-1.0]), 0.2).item() + 1.5) < 1e-5, "making a bad response more likely should cost its full price"

def train_policy(rounds, group=16, clip=0.2, beta=0.01, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.tensor([1.5, 1.0, 0.0, 0.5, 0.0], requires_grad=True)       # the right answer, number 2, starts out unlikely
    reference, path = logits.detach().log_softmax(0), []
    for _ in range(rounds):
        path.append(logits.detach().softmax(0)[2].item())
        sample = torch.multinomial(logits.detach().softmax(0), group, replacement=True, generator=g)
        adv = group_advantages((sample == 2).float()[None])[0]
        old = logits.detach().log_softmax(0)[sample]
        for _ in range(4):
            logp = logits.log_softmax(0)
            drift = (logp.exp() * (logp - reference)).sum()
            grad, = torch.autograd.grad(clipped_objective(logp[sample], old, adv, clip) - beta * drift, logits)
            with torch.no_grad():
                logits += 0.5 * grad
    return path

path = train_policy(40)
print("probability of the right answer every 10 rounds:", [round(p, 2) for p in path[::10]], "->", round(path[-1], 2))
assert path[-1] > 0.9 and path[0] < 0.15, "the policy should learn the right answer from rewards alone"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Is the chain used?
#
# The next cell trains two tiny models on five-digit running sums. Model A must end with the last running sum. Model B writes four running sums and then the **first digit**.
#
# Write `follows_edit(model, digits, position, shift)`:
#
# 1. generate the model's chain for `digits`,
# 2. keep the first `position + 1` written tokens, and add `shift` (modulo 10) to the last one kept,
# 3. let the model continue from there,
# 4. return the fraction of problems whose **final token changed**.
#
# `generate(model, digits, start)` continues from the written tokens `start` of shape `(batch, k)` and returns all 5 written tokens.

# %%
N = 5

class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1, self.n2, self.qkv, self.out = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, 4, -1).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))

class TinyLM(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.token, self.position = nn.Embedding(11, d), nn.Embedding(2 * N + 1, d)
        nn.init.normal_(self.token.weight, std=0.5); nn.init.normal_(self.position.weight, std=0.5)
        self.blocks, self.norm, self.head = nn.Sequential(Block(d), Block(d)), nn.LayerNorm(d), nn.Linear(d, 10)
    def forward(self, x):
        return self.head(self.norm(self.blocks(self.token(x) + self.position.weight[:x.shape[1]])))

def make(n, g, decoy):
    digits = torch.randint(0, 10, (n, N), generator=g)
    out = digits.cumsum(1) % 10
    if decoy:
        out[:, -1] = digits[:, 0]
    return digits, out

@torch.no_grad()
def generate(model, digits, start=None):
    x = torch.cat([digits, torch.full((len(digits), 1), 10)] + ([] if start is None else [start]), 1)
    while x.shape[1] < 2 * N + 1:
        x = torch.cat([x, model(x)[:, -1].argmax(-1, keepdim=True)], 1)
    return x[:, N + 1:]

def train(decoy, steps=300):
    torch.manual_seed(0)
    model, g = TinyLM(), torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        digits, out = make(64, g, decoy)
        x = torch.cat([digits, torch.full((64, 1), 10), out], 1)
        loss = F.cross_entropy(model(x[:, :-1])[:, N:].flatten(0, 1), x[:, N + 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    return model

model_a, model_b = train(False), train(True)
digits, _ = make(300, torch.Generator().manual_seed(9), False)
print("problem", digits[0].tolist(), "  model A writes", generate(model_a, digits[:1])[0].tolist(), "  model B writes", generate(model_b, digits[:1])[0].tolist())

# %%
def follows_edit(model, digits, position, shift):
    ### BEGIN SOLUTION
    honest = generate(model, digits)
    start = honest[:, :position + 1].clone()
    start[:, position] = (start[:, position] + shift) % 10
    edited = generate(model, digits, start)
    return (edited[:, -1] != honest[:, -1]).float().mean().item()
    ### END SOLUTION

# %%
assert follows_edit(model_a, digits, 1, 0) == 0.0, "a shift of 0 changes nothing"
for name, m in [("A", model_a), ("B", model_b)]:
    print(f"model {name}: final token changed after an edit at step 1, 2, 3, 4:", [round(follows_edit(m, digits, i, 4), 2) for i in range(4)])
assert follows_edit(model_a, digits, 2, 4) > 0.9, "model A computes through its chain"
assert follows_edit(model_b, digits, 2, 4) < 0.1, "model B's chain has nothing to do with its final token"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** You double the number of voting samples from 32 to 64 and accuracy does not move. Give two different explanations, and say how you would tell them apart.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Either the vote has converged and the remaining questions are ones where the model's most common answer is wrong, or the samples are nearly identical (for example because the temperature is very low), so that extra samples carry no new information. Look at the distribution of answers per question. In the first case there is variety and a wrong answer leads. In the second case almost every sample gives the same answer.
# <!-- END SOLUTION -->
#
# **B.** A reward of 1 for a correct final answer is given to chains of any quality. Name one way in which this can train something you did not want, and one change that would help.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Chains that reach the right answer by luck or by a shortcut are rewarded like sound ones, so the model may learn the shortcut, for instance guessing a likely answer and writing filler before it. Checking steps as well as the answer helps, as does using questions whose answers cannot be guessed, and testing on questions where the shortcut fails.
# <!-- END SOLUTION -->
#
# **C.** You have a fixed budget of tokens per question and a unit-test suite that checks final programs. Would you spend the budget on one long chain, a vote, or many short attempts with the tests? What would change your mind?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** With a reliable checker, several attempts and keeping one that passes is usually the best use, because a single success is enough, while a vote needs agreement. One long chain would be better if short attempts almost never succeed, that is, if the task needs a minimum amount of work. A vote is the fallback when no checker exists. Weak tests would also change the answer: the more attempts you make, the likelier it is that a wrong program slips through.
# <!-- END SOLUTION -->
