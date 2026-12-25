# %% [markdown]
# # Industry week 41 · Practice: budgeting an LLM system
#
# Six exercises, from one formula to a complete design budget.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# All prices and speeds are invented example values.

# %%
import heapq
import numpy as np

# %% [markdown]
# ## Exercise 1 · The cost of a conversation
#
# A chat model remembers nothing between calls (week 36), so every turn sends the whole conversation again. Write `conversation_cost(turns, system, user, reply, price_in, price_out)`:
#
# - every call sends the `system` prompt, all earlier user messages and replies, and the new user message;
# - every user message has `user` tokens and every reply has `reply` tokens;
# - prices are dollars per million tokens. Return the total dollars for all `turns`.
#
# <details><summary>Hint</summary>
#
# In turn `t`, counting from 0, the input is `system + t * (user + reply) + user` tokens. Loop over the turns and add up.
#
# </details>

# %%
def conversation_cost(turns, system, user, reply, price_in, price_out):
    ### BEGIN SOLUTION
    total = 0.0
    for t in range(turns):
        n_in = system + t * (user + reply) + user
        total += (n_in * price_in + reply * price_out) / 1e6
    return total
    ### END SOLUTION

# %%
one = conversation_cost(1, 500, 100, 200, 4.0, 16.0)
assert np.isclose(one, (600 * 4 + 200 * 16) / 1e6), "one turn: 600 tokens in, 200 out"
two = conversation_cost(2, 500, 100, 200, 4.0, 16.0)
assert np.isclose(two - one, (900 * 4 + 200 * 16) / 1e6), "the second turn must resend the first question and reply"
assert np.isclose(conversation_cost(10, 0, 100, 100, 1.0, 0.0), 10_000 / 1e6), "with no system prompt, input tokens are 100, 300, 500, ..."
ratio = conversation_cost(20, 500, 100, 200, 4.0, 16.0) / conversation_cost(10, 500, 100, 200, 4.0, 16.0)
print(f"✓ Exercise 1   20 turns cost {ratio:.1f} times as much as 10 turns, not 2 times")

# %% [markdown]
# ## Exercise 2 · How much of the strong model can you afford?
#
# Given a monthly `ceiling`, solve the cost formula for the strong-model share. The month has 30 days, and
#
# $$\text{ceiling} = 30\,\bigl(N(1-h)\,[m\,c_s + (1-m)\,c_w] + F\bigr)$$
#
# where $N$ is `requests` per day, $h$ is `hit`, $c_s$ is `c_strong`, $c_w$ is `c_small` and $F$ is `fixed` per day. Return the largest $m$ between 0 and 1 that stays within the ceiling. Return `None` if even $m = 0$ is over it.
#
# <details><summary>Hint</summary>
#
# First find the money available per model call: `(ceiling / 30 - fixed) / (requests * (1 - hit))`. Then solve `m * c_strong + (1 - m) * c_small = available` for `m`, and clip it at 1.
#
# </details>

# %%
def affordable_share(ceiling, requests, hit, c_strong, c_small, fixed):
    ### BEGIN SOLUTION
    available = (ceiling / 30 - fixed) / (requests * (1 - hit))
    if available < c_small:
        return None
    return min(1.0, (available - c_small) / (c_strong - c_small))
    ### END SOLUTION

# %%
m = affordable_share(4000, 20_000, 0.0, 0.0112, 0.00112, 30)
assert m is not None and 0 < m < 1, "Harbor can afford some of the strong model, but not all"
spent = 30 * (20_000 * (m * 0.0112 + (1 - m) * 0.00112) + 30)
assert np.isclose(spent, 4000), f"at your share the bill should equal the ceiling, got {spent:.0f}"
assert affordable_share(100_000, 20_000, 0.0, 0.0112, 0.00112, 30) == 1.0, "with plenty of money the share is capped at 1"
assert affordable_share(1000, 20_000, 0.0, 0.0112, 0.00112, 30) is None, "if the small model alone is over the ceiling, return None"
assert affordable_share(4000, 20_000, 0.3, 0.0112, 0.00112, 30) > m, "a cache should free money for the strong model"
print(f"✓ Exercise 2   Harbor can send {m:.0%} of requests to the strong model")

# %% [markdown]
# ## Exercise 3 · A waterfall with dependencies
#
# A request is a set of steps. Each step has a duration and a list of steps that must finish before it starts. Steps with no dependency between them may run at the same time. Write `finish_times(steps)`, where `steps` maps a name to `(duration, [names it waits for])`. Return a dict from name to finish time. The steps are listed in an order where every step comes after the ones it needs.
#
# <details><summary>Hint</summary>
#
# A step starts at the largest finish time among its dependencies, or at 0 if it has none. `max(..., default=0.0)` handles the empty case.
#
# </details>

# %%
def finish_times(steps):
    ### BEGIN SOLUTION
    done = {}
    for name, (duration, needs) in steps.items():
        start = max((done[k] for k in needs), default=0.0)
        done[name] = start + duration
    return done
    ### END SOLUTION

# %%
serial = {"app": (0.1, []), "check": (0.25, ["app"]), "search": (0.2, ["check"]), "write": (3.0, ["search"])}
parallel = {"app": (0.1, []), "check": (0.25, ["app"]), "search": (0.2, ["app"]), "write": (3.0, ["check", "search"])}
assert np.isclose(finish_times(serial)["write"], 3.55), "one after another, the durations add up"
assert np.isclose(finish_times(parallel)["write"], 3.35), "parallel steps cost the longer of the two"
assert np.isclose(finish_times(parallel)["search"], 0.3), "search only waits for app"
print("✓ Exercise 3   saved", round(finish_times(serial)["write"] - finish_times(parallel)["write"], 2), "seconds")

# %% [markdown]
# ## Exercise 4 · The cheapest threshold that is good enough
#
# You have paired results for past requests: `score` (the router's difficulty estimate), `ok_small` and `ok_strong` (was each model's answer correct?). A request goes to the strong model when `score > threshold`.
#
# Write `cheapest_threshold(score, ok_small, ok_strong, c_small, c_strong, target, thresholds)`. Among the given thresholds whose quality is at least `target`, return the tuple `(threshold, quality, cost)` with the lowest average cost per request, or `None` if there is none.

# %%
def cheapest_threshold(score, ok_small, ok_strong, c_small, c_strong, target, thresholds):
    ### BEGIN SOLUTION
    best = None
    for t in thresholds:
        up = score > t
        quality = np.where(up, ok_strong, ok_small).mean()
        cost = np.where(up, c_strong, c_small).mean()
        if quality >= target and (best is None or cost < best[2]):
            best = (t, quality, cost)
    return best
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
d = rng.random(4000)
data = dict(score=d + 0.1 * rng.normal(size=4000), ok_small=rng.random(4000) < 0.97 - 0.75 * d ** 1.5, ok_strong=rng.random(4000) < 0.98 - 0.28 * d ** 2)
grid = np.linspace(-0.5, 1.5, 81)
easy = cheapest_threshold(**data, c_small=1.0, c_strong=10.0, target=0.75, thresholds=grid)
hard = cheapest_threshold(**data, c_small=1.0, c_strong=10.0, target=0.85, thresholds=grid)
assert easy is not None and hard is not None, "both targets can be reached"
assert easy[1] >= 0.75 and hard[1] >= 0.85, "the returned quality must meet the target"
assert hard[2] > easy[2] and hard[0] < easy[0], "a higher target needs a lower threshold and costs more"
assert cheapest_threshold(**data, c_small=1.0, c_strong=10.0, target=0.999, thresholds=grid) is None, "return None for an impossible target"
tiny = cheapest_threshold(np.array([0.1, 0.9]), np.array([True, False]), np.array([True, True]), 1.0, 10.0, 1.0, [0.0, 0.5, 1.0])
assert tiny == (0.5, 1.0, 5.5), f"on the two-request example expected (0.5, 1.0, 5.5), got {tiny}"
print(f"✓ Exercise 4   75% costs {easy[2]:.2f}, 85% costs {hard[2]:.2f} (small model = 1, strong model = 10)")

# %% [markdown]
# ## Exercise 5 · How many slots?
#
# `simulate_waits` below is the queue from the lesson. Write `slots_needed(rate, durations, max_wait, seed)`: the smallest number of slots for which the 95th percentile of waiting time is at most `max_wait` seconds. Start from the average that Little's law gives, rounded down (at least 1), and count up.
#
# <details><summary>Hint</summary>
#
# `slots = max(1, int(rate * durations.mean()))`, then a `while True` loop that returns when `np.percentile(waits, 95) <= max_wait`.
#
# </details>

# %%
def simulate_waits(rate, durations, slots, seed):
    rng = np.random.default_rng(seed)
    t, free_at, waits = 0.0, [0.0] * slots, []
    for d in durations:
        t += rng.exponential(1 / rate)
        start = max(t, heapq.heappop(free_at))
        waits.append(start - t)
        heapq.heappush(free_at, start + d)
    return np.array(waits)

def slots_needed(rate, durations, max_wait, seed=0):
    ### BEGIN SOLUTION
    slots = max(1, int(rate * durations.mean()))
    while True:
        if np.percentile(simulate_waits(rate, durations, slots, seed), 95) <= max_wait:
            return slots
        slots += 1
    ### END SOLUTION

# %%
durations = np.random.default_rng(1).lognormal(np.log(5.0), 0.5, 5000)
for rate in (0.5, 2.0, 8.0):
    k, average = slots_needed(rate, durations, 0.5), rate * durations.mean()
    assert np.percentile(simulate_waits(rate, durations, k, 0), 95) <= 0.5, "p95 wait must meet the limit"
    assert np.percentile(simulate_waits(rate, durations, k - 1, 0), 95) > 0.5, "one slot fewer should fail: return the smallest number"
    print(f"rate {rate:3.1f}/s   average in progress {average:5.1f}   slots needed {k:3d}   headroom {k / average - 1:.0%}")
print("✓ Exercise 5   notice that busier systems need less headroom in percent")

# %% [markdown]
# ## Exercise 6 · Budget a design from a written brief
#
# A small open task. Here is the brief:
#
# > Fern & Finch, an invented publisher, wants an assistant that drafts a reply to each letter from readers. An editor reviews every draft. There are 6,000 letters per day. The peak hour is 4 times the average. A draft should be complete within 6 seconds. The budget is 900 dollars per 30 days. On their test set of 500 letters, editors accepted without changes 88% of drafts from the strong model and 71% from the small one. At least 78% should be accepted without changes.
#
# For planning, take a letter with instructions as 1,200 input tokens and a draft as 220 output tokens. Assume the split between models is random, so the acceptance rate is the weighted average of the two. Prices and speeds are in the table below. Fixed costs are 5 dollars per day.
#
# Write `budget(share)`, which returns a dict with the keys `cost_month`, `accepted`, `seconds_strong` (time for one full draft on the strong model) and `peak_in_progress` (Little's law, using the average duration over both models). Then choose `my_share` so that every requirement in the brief is met.
#
# <details><summary>Hint</summary>
#
# The time of one call is `wait + n_in / prefill_rate + n_out * per_token`. The peak rate is `4 * 6000 / 86400` per second.
#
# </details>

# %%
STRONG = dict(price_in=4.0, price_out=16.0, wait=0.3, prefill_rate=6000.0, per_token=0.020)
SMALL = dict(price_in=0.4, price_out=1.6, wait=0.15, prefill_rate=20000.0, per_token=0.007)

def budget(share):
    ### BEGIN SOLUTION
    n_in, n_out, per_day = 1200, 220, 6000
    cost = lambda m: (n_in * m["price_in"] + n_out * m["price_out"]) / 1e6
    seconds = lambda m: m["wait"] + n_in / m["prefill_rate"] + n_out * m["per_token"]
    return {
        "cost_month": 30 * (per_day * (share * cost(STRONG) + (1 - share) * cost(SMALL)) + 5),
        "accepted": share * 0.88 + (1 - share) * 0.71,
        "seconds_strong": seconds(STRONG),
        "peak_in_progress": 4 * per_day / 86400 * (share * seconds(STRONG) + (1 - share) * seconds(SMALL)),
    }
    ### END SOLUTION

### BEGIN SOLUTION
my_share = 0.43
### END SOLUTION

# %%
b0, b1, b = budget(0.0), budget(1.0), budget(my_share)
assert np.isclose(b1["cost_month"], 30 * (6000 * 0.00832 + 5)), "check the price formula and the fixed cost"
assert np.isclose(b0["cost_month"], 30 * (6000 * 0.000832 + 5)), "with share 0 only the small model is paid for"
assert np.isclose(b1["seconds_strong"], 4.9), "0.3 + 1200/6000 + 220 * 0.020 seconds"
assert np.isclose(b1["peak_in_progress"], 4 * 6000 / 86400 * 4.9), "Little's law at the peak rate"
assert b["cost_month"] <= 900, f"over budget: {b['cost_month']:.0f} dollars"
assert b["accepted"] >= 0.78, f"too few drafts accepted: {b['accepted']:.1%}"
assert b["seconds_strong"] <= 6, "a draft must finish within 6 seconds"
print({k: round(v, 3) for k, v in b.items()})
print("✓ Exercise 6   now write the one-page design around these numbers, using the eight headings from the lesson page")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Fern & Finch's test set has 500 letters. Is the difference between 88% and 71% likely to be real? And how sure can you be that a mix predicted at 78.3% really reaches 78%?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The standard error of a proportion near 0.8 with 500 examples is about $\sqrt{0.8 \times 0.2 / 500} \approx 1.8$ percentage points. A gap of 17 points is far beyond that, so the difference between the models is real for letters like those in the test set. But a predicted 78.3% is well within one standard error of 78%, so you cannot promise it. Either choose a larger strong share if the budget allows, or measure on more letters.
# <!-- END SOLUTION -->
#
# **B.** A colleague proposes an agent with five tools in place of the single call, "to be ready for the future". Which rows of the budget change, and what would you ask for before agreeing?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Cost, latency and concurrency all grow with the extra model turns, and they become harder to predict because the number of turns varies. Reliability falls with each step. Ask for the requirement that a single call cannot meet, with examples from real letters, and add only the tool that this requirement needs.
# <!-- END SOLUTION -->
#
# **C.** Suggest a success metric for this product that could be gamed, and then a guardrail that would catch the gaming.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** "Share of drafts accepted without changes" can rise because hurried editors stop reading carefully. A guardrail would be the rate of complaints or corrections after sending, or a weekly random sample of accepted drafts reviewed again by a second editor. Any pair works if the guardrail gets worse when the main metric is improved dishonestly.
# <!-- END SOLUTION -->
