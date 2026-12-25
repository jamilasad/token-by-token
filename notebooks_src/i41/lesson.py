# %% [markdown]
# # Industry week 41 · LLM product and system design
#
# On the lesson page you budgeted Harbor's support assistant with single numbers: 1,800 input tokens, 250 output tokens, 5.6 seconds. Real traffic does not consist of single numbers. In this notebook you rebuild the calculation in code and then replace each number with a distribution, to see which conclusions survive.
#
# **How to use it.** Before you run a cell, write down what you expect. A rough guess such as "about 3,000 dollars" is enough. Then run it and explain any gap.
#
# **What we build**
#
# 1. A cost model, and a comparison of designs against a ceiling
# 2. A Monte Carlo simulation of cost with realistic, skewed request sizes
# 3. A latency simulation, with percentiles and parallel steps
# 4. An honest evaluation of a routing policy
# 5. Capacity planning with a small queue simulator
# 6. A sensitivity analysis: which assumption matters most?
#
# **All prices, speeds and traffic figures are invented example values.** Replace them with your own.

# %%
import heapq
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(41)
np.set_printoptions(precision=3, suppress=True)

# Example values. Prices are dollars per million tokens; speeds are seconds or tokens per second.
MODELS = {
    "strong": {"price_in": 4.0, "price_out": 16.0, "wait": 0.30, "prefill_rate": 6000.0, "per_token": 0.020},
    "small":  {"price_in": 0.4, "price_out": 1.6,  "wait": 0.15, "prefill_rate": 20000.0, "per_token": 0.007},
}
REQUESTS_PER_DAY = 20_000
CEILING_PER_MONTH = 4_000
FIXED_PER_DAY = 30

# %% [markdown]
# ## 1. The cost model
#
# One call costs $(n_{in}\,p_{in} + n_{out}\,p_{out}) / 10^6$ dollars.

# %%
def call_cost(model, n_in, n_out):
    """Dollars for one call. n_in and n_out may be numbers or arrays."""
    m = MODELS[model]
    return (n_in * m["price_in"] + n_out * m["price_out"]) / 1e6

for name in MODELS:
    print(f"{name:>6}: {call_cost(name, 1800, 250):.5f} dollars per request")

# %% [markdown]
# Now the whole month, with an answer cache (hit rate `hit`) and a mix of models. Guess first: how much of the strong model can Harbor afford?

# %%
def monthly_cost(requests=REQUESTS_PER_DAY, n_in=1800, n_out=250, strong_share=1.0, hit=0.0, fixed=FIXED_PER_DAY, days=30):
    per_call = strong_share * call_cost("strong", n_in, n_out) + (1 - strong_share) * call_cost("small", n_in, n_out)
    return days * (requests * (1 - hit) * per_call + fixed)

designs = {
    "everything on the strong model":      dict(),
    "strong model, prompt cut to 1,000":   dict(n_in=1000),
    "30% strong, 70% small":               dict(strong_share=0.3),
    "30% strong, 10% served from cache":   dict(strong_share=0.3, hit=0.1),
    "everything on the small model":       dict(strong_share=0.0),
}
for name, kw in designs.items():
    c = monthly_cost(**kw)
    print(f"{name:36s} {c:8,.0f} dollars   {'ok' if c <= CEILING_PER_MONTH else 'over the ceiling'}")

# %% [markdown]
# Routing passes easily. A shorter prompt helps but is not enough alone. Cost says nothing about quality yet: that comes in section 4.
#
# ### Hosted or self-hosted?
#
# A machine you rent costs the same whether it is busy or idle. Compare that flat line with the rising line of a price per token.

# %%
machine_per_day = 60.0                                   # example value, ignores engineering time
volumes = np.linspace(0, 120_000, 200)
hosted = volumes * call_cost("small", 1800, 250)
break_even = machine_per_day / call_cost("small", 1800, 250)

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(volumes, hosted, color="#2747D4", label="hosted, per token")
ax.axhline(machine_per_day, color="#17694A", label="own machine, flat")
ax.axvline(break_even, color="#999999", ls=":", label=f"break-even: {break_even:,.0f} requests per day")
ax.axvline(REQUESTS_PER_DAY, color="#B3261E", ls="--", label="Harbor today")
ax.set_xlabel("requests per day"); ax.set_ylabel("dollars per day"); ax.set_title("Hosted versus self-hosted (example values)"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# The flat line hides an assumption: that one machine can carry all that volume. Section 5 shows how to check it.
#
# ## 2. Requests are not all the same size
#
# Token counts cannot be negative, and a few requests are very long. A common stand-in for such data is the **lognormal** distribution: take a normal random number and exponentiate it. We choose the median and the spread.

# %%
def sample_sizes(n, rng, median_in=1800, spread_in=0.7, median_out=250, spread_out=0.6):
    n_in = rng.lognormal(np.log(median_in), spread_in, n)
    n_out = rng.lognormal(np.log(median_out), spread_out, n)
    return np.maximum(1, n_in.round()), np.maximum(1, n_out.round())

n_in, n_out = sample_sizes(REQUESTS_PER_DAY, rng)
for label, x in [("input", n_in), ("output", n_out)]:
    print(f"{label:>6} tokens:  median {np.median(x):6,.0f}   mean {x.mean():6,.0f}   p95 {np.percentile(x, 95):6,.0f}   max {x.max():8,.0f}")

# %% [markdown]
# The mean is well above the median, because the long requests pull it up. The bill follows the mean.

# %%
cost = call_cost("strong", n_in, n_out)
from_median = 30 * REQUESTS_PER_DAY * call_cost("strong", 1800, 250)
actual = 30 * cost.sum()
top = np.sort(cost)[::-1]
print(f"budget built from the typical request: {from_median:8,.0f} dollars per month")
print(f"simulated bill:                        {actual:8,.0f} dollars per month  ({actual / from_median - 1:+.0%})")
print(f"the most expensive 10% of requests make up {top[:len(top) // 10].sum() / top.sum():.0%} of the bill")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].hist(n_in, bins=np.linspace(0, 10_000, 60), color="#2747D4", alpha=0.75)
axes[0].axvline(np.median(n_in), color="#17694A", label="median"); axes[0].axvline(n_in.mean(), color="#B3261E", label="mean")
axes[0].set_xlabel("input tokens"); axes[0].set_ylabel("requests"); axes[0].set_title("A skewed distribution"); axes[0].legend()
share = np.cumsum(top) / top.sum()
axes[1].plot(np.arange(1, len(top) + 1) / len(top) * 100, share * 100, color="#2747D4")
axes[1].plot([0, 100], [0, 100], color="#999999", ls=":", label="if all requests cost the same")
axes[1].set_xlabel("% of requests, most expensive first"); axes[1].set_ylabel("% of the bill"); axes[1].set_title("A few requests carry much of the cost"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **A common suggestion** is to cap the longest prompts. How much would that save here? Guess, then test it:

# %%
for cap in [None, 8000, 5000, 3000]:
    capped = n_in if cap is None else np.minimum(n_in, cap)
    affected = 0 if cap is None else (n_in > cap).mean()
    print(f"cap on input: {str(cap):>5}   bill {30 * call_cost('strong', capped, n_out).sum():7,.0f}   requests affected {affected:.1%}")

# %% [markdown]
# Less than you might expect. A cap of 5,000 tokens touches 7% of requests and saves about 4%, because the tail is long but thin, and output tokens are not capped at all. To save more you have to cut into ordinary requests. Always replay a proposed saving on the distribution before promising it.
#
# ## 3. The latency budget, with variation
#
# Each step now draws a random duration. The model steps depend on token counts, exactly as in the waterfall figure. The other steps get lognormal noise around their example medians.

# %%
def simulate_latency(n, rng, model="strong", parallel=False, tool_calls=0):
    """Returns a dict of step durations (arrays of length n), the time to first token and the total."""
    m = MODELS[model]
    n_in, n_out = sample_sizes(n, rng)
    noisy = lambda median, spread: rng.lognormal(np.log(median), spread, n)
    step = {"app": noisy(0.08, 0.3), "check": noisy(0.25, 0.4), "search": noisy(0.20, 0.5)}
    before = step["app"] + (np.maximum(step["check"], step["search"]) if parallel else step["check"] + step["search"])
    for k in range(tool_calls):
        step[f"tool {k + 1}"] = noisy(m["wait"], 0.5) + n_in / m["prefill_rate"] + 25 * m["per_token"] + noisy(0.30, 0.6)
        before = before + step[f"tool {k + 1}"]
        n_in = n_in + 200
    step["read prompt"] = noisy(m["wait"], 0.5) + n_in / m["prefill_rate"]
    step["write"] = n_out * m["per_token"]
    first = before + step["read prompt"] + m["per_token"]
    return step, first, before + step["read prompt"] + step["write"]

step, first, total = simulate_latency(20_000, np.random.default_rng(1))
print(f"{'step':>12}   p50     p95")
for name, d in step.items():
    print(f"{name:>12}  {np.percentile(d, 50):5.2f}   {np.percentile(d, 95):5.2f}")
print(f"{'FIRST WORD':>12}  {np.percentile(first, 50):5.2f}   {np.percentile(first, 95):5.2f}   limit 1.5 at p95")
print(f"{'TOTAL':>12}  {np.percentile(total, 50):5.2f}   {np.percentile(total, 95):5.2f}   limit 8.0 at p95")

# %% [markdown]
# On the page, with single numbers, this design met both limits. At the 95th percentile it misses both. A promise about p95 has to be checked at p95.
#
# ### Percentiles do not add up

# %%
sum_of_p95 = sum(np.percentile(d, 95) for d in step.values())
p95_of_sum = np.percentile(total, 95)
print(f"sum of the steps' p95 values: {sum_of_p95:.2f} s")
print(f"p95 of the total:             {p95_of_sum:.2f} s")

# %% [markdown]
# It is rare for every step to be slow in the same request, so adding the p95 values overstates the total. The difference is small here because one step, writing, dominates. For the time to first word, where several similar steps add up, the gap is wider:

# %%
early = [step[k] for k in ("app", "check", "search", "read prompt")]
print(f"before the first word:  sum of p95 = {sum(np.percentile(d, 95) for d in early):.2f} s,  p95 of the sum = {np.percentile(sum(early), 95):.2f} s")

# %% [markdown]
# ### Four ways to make it faster
#
# Which change helps the first word, and which helps the total? Decide before you run.

# %%
def p95s(**kw):
    _, f, t = simulate_latency(20_000, np.random.default_rng(1), **kw)
    return np.percentile(f, 95), np.percentile(t, 95)

for name, kw in {"baseline": {}, "check and search in parallel": dict(parallel=True), "small model": dict(model="small"),
                 "small model and parallel": dict(model="small", parallel=True), "baseline plus one tool call": dict(tool_calls=1)}.items():
    f, t = p95s(**kw)
    print(f"{name:30s} first word p95 {f:5.2f} s   total p95 {t:5.2f} s")

# %% [markdown]
# Running steps in parallel helps the first word a little and the total by the same few tenths. Only a faster model or a shorter answer moves the total much. A tool call costs more than parallelism can win back.
#
# ## 4. Does the router earn its place?
#
# Suppose the team sent 2,000 past requests to **both** models and had the answers judged correct or not. This is a **paired** data set, and it lets us replay any routing policy on it without running a model again. Our mock data uses the same assumed curves as the page's routing figure.

# %%
rng = np.random.default_rng(7)
n = 2000
difficulty = rng.random(n) ** 1.3                                      # hidden: the router never sees this
router_score = difficulty + 0.15 * rng.normal(size=n)                  # what the router estimates
ok_small = rng.random(n) < 0.97 - 0.75 * difficulty ** 1.5
ok_strong = rng.random(n) < 0.98 - 0.28 * difficulty ** 2
cost_small, cost_strong = call_cost("small", 1800, 250), call_cost("strong", 1800, 250)
print(f"small model alone:  {ok_small.mean():.1%} correct at {1000 * cost_small:.2f} dollars per 1,000")
print(f"strong model alone: {ok_strong.mean():.1%} correct at {1000 * cost_strong:.2f} dollars per 1,000")

# %%
def replay(use_strong, idx):
    """Quality and cost (dollars per 1,000 requests) of a policy on the requests in idx."""
    u = use_strong[idx]
    quality = np.where(u, ok_strong[idx], ok_small[idx]).mean()
    return quality, 1000 * np.where(u, cost_strong, cost_small).mean()

tune, test = np.arange(0, n // 2), np.arange(n // 2, n)                # choose on one half, report on the other
thresholds = np.linspace(-0.4, 1.5, 80)
curve = np.array([replay(router_score > t, tune) for t in thresholds])
target = 0.85
meets = np.where(curve[:, 0] >= target)[0]
best = meets[curve[meets, 1].argmin()]
q, c = replay(router_score > thresholds[best], test)
print(f"chosen on the tuning half: threshold {thresholds[best]:.2f} (quality {curve[best, 0]:.1%} there)")
print(f"on the test half:          quality {q:.1%} at {c:.2f} dollars per 1,000")

# %% [markdown]
# We picked the threshold that looked best on one half, so its score there is flattering. The test half gives the honest number, and here it falls short of the 85% target. The remedy is to aim a few points above the target when tuning, or to collect more judged requests. This is the same discipline as the validation and test split from week 15.
#
# One number is still not enough. Compare the router with **random assignment at the same cost**, using a bootstrap interval (week 27): resample the test requests with replacement, many times.

# %%
def bootstrap_gain(threshold, idx, rng, rounds=1000):
    use = router_score > threshold
    share = use[idx].mean()
    random_quality = share * ok_strong + (1 - share) * ok_small        # expected quality of random routing, per request
    routed = np.where(use, ok_strong, ok_small)
    diff = routed[idx].astype(float) - random_quality[idx]
    samples = diff[rng.integers(0, len(idx), (rounds, len(idx)))].mean(axis=1)
    return diff.mean(), np.percentile(samples, [2.5, 97.5])

gain, (lo, hi) = bootstrap_gain(thresholds[best], test, np.random.default_rng(0))
print(f"router minus random, at equal cost: {gain:+.1%}  (95% interval {lo:+.1%} to {hi:+.1%})")

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(curve[:, 1], curve[:, 0], color="#17694A", label="router, every threshold (tuning half)")
ax.plot([1000 * cost_small, 1000 * cost_strong], [ok_small[tune].mean(), ok_strong[tune].mean()], color="#999999", ls="--", label="random assignment")
ax.scatter([c], [q], color="#B3261E", zorder=3, label="chosen threshold, test half")
ax.axhline(target, color="#B3261E", lw=0.8, ls=":")
ax.set_xlabel("dollars per 1,000 requests"); ax.set_ylabel("share correct"); ax.set_title("What the router buys"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# If the interval did not exclude zero, the honest conclusion would be "we have not shown that the router beats a coin toss", and the box should not be in the diagram.
#
# ## 5. Capacity: how many requests at once?
#
# Little's law gives the average concurrency, $L = \lambda W$. To find how much room we need above the average, we simulate. The system has a fixed number of **slots** (requests it can process at once). Requests arrive at random times. Each takes a free slot, or waits in line for one.

# %%
def simulate_queue(rate, durations, slots, rng):
    """Random arrivals at `rate` per second. Returns each request's waiting time and its arrival time."""
    arrivals = np.cumsum(rng.exponential(1 / rate, len(durations)))
    free_at = [0.0] * slots                                            # when each slot becomes free
    heapq.heapify(free_at)
    waits = np.empty(len(durations))
    for i, (a, d) in enumerate(zip(arrivals, durations)):
        start = max(a, heapq.heappop(free_at))                         # the earliest free slot
        waits[i] = start - a
        heapq.heappush(free_at, start + d)
    return waits, arrivals

peak_rate = 5 * REQUESTS_PER_DAY / 86_400
_, _, durations = simulate_latency(20_000, np.random.default_rng(2))
print(f"peak arrivals: {peak_rate:.2f} per second,  mean duration {durations.mean():.2f} s")
print(f"Little's law: {peak_rate * durations.mean():.1f} requests in progress on average at the peak")

# %%
print("slots  busy   share that waits   p95 wait")
for slots in range(8, 17):
    waits, arrivals = simulate_queue(peak_rate, durations, slots, np.random.default_rng(3))
    busy = peak_rate * durations.mean() / slots
    print(f"{slots:5d}  {busy:4.0%}   {(waits > 0).mean():10.0%}        {np.percentile(waits, 95):7.2f} s")

# %% [markdown]
# Close to 100% busy, waits explode, even though on average there is a slot for everyone. A few more slots make the queue almost disappear. This curve is the reason systems are not run at full load, and it is the main character of next week.
#
# Let us also verify Little's law, by measuring the time-average number in progress when nobody waits:

# %%
waits, arrivals = simulate_queue(peak_rate, durations, 200, np.random.default_rng(3))
in_progress = durations.sum() / arrivals[-1]                           # total busy time / elapsed time
print(f"measured average in progress: {in_progress:.2f}    rate x duration: {peak_rate * durations.mean():.2f}")

# %% [markdown]
# ## 6. Sensitivity: which assumption should you check first?
#
# Every input to the budget was a guess. Change each one by plus and minus 30%, one at a time, and see how far the answer moves. The widest bar is the assumption most worth measuring.

# %%
base = dict(requests=20_000, n_in=1800, n_out=250, strong_share=0.3, hit=0.1, fixed=30)
centre = monthly_cost(**base)
moves = []
for key in base:
    lo_, hi_ = (monthly_cost(**{**base, key: base[key] * f}) for f in (0.7, 1.3))
    moves.append((key, lo_ - centre, hi_ - centre))
moves.sort(key=lambda m: abs(m[2] - m[1]))

fig, ax = plt.subplots(figsize=(6.4, 3.2))
for y, (key, a, b) in enumerate(moves):
    ax.barh(y, a, color="#2747D4"); ax.barh(y, b, color="#B3261E")
ax.set_yticks(range(len(moves))); ax.set_yticklabels([m[0] for m in moves])
ax.axvline(0, color="black", lw=0.8); ax.set_xlabel(f"change in dollars per month (base {centre:,.0f})")
ax.set_title("Each assumption moved by -30% (blue) and +30% (red)")
plt.show()

# %% [markdown]
# Traffic volume and the strong-model share matter most. The cache hit rate barely registers at these values. A week spent on the cache would be a week spent in the wrong place.
#
# ## 7. The numbers for the one-page design
#
# Collect the results in the form a reviewer needs: requirement, value, verdict.

# %%
_, first_small, total_small = simulate_latency(20_000, np.random.default_rng(5), model="small", parallel=True)
_, first_strong, total_strong = simulate_latency(20_000, np.random.default_rng(6), model="strong", parallel=True)
pick = np.random.default_rng(8).random(20_000) < 0.3
first_mix, total_mix = np.where(pick, first_strong, first_small), np.where(pick, total_strong, total_small)
size = np.random.default_rng(9)
mean_in, mean_out = (x.mean() for x in sample_sizes(200_000, size))
bill = monthly_cost(n_in=mean_in, n_out=mean_out, strong_share=0.3, hit=0.1)
rows = [("cost per month", f"{bill:,.0f} dollars", bill <= 4000), ("first word, p95", f"{np.percentile(first_mix, 95):.2f} s", np.percentile(first_mix, 95) <= 1.5),
        ("full answer, p95", f"{np.percentile(total_mix, 95):.2f} s", np.percentile(total_mix, 95) <= 8.0)]
for name, value, ok in rows:
    print(f"{name:18s} {value:>16s}   {'meets the requirement' if ok else 'MISSES the requirement'}")

# %% [markdown]
# A design review can start from this table. The full answer misses its limit: the slowest requests are long answers on the strong model. You now have the tools to compare the remedies: ask for shorter answers, send fewer requests to the strong model, or renegotiate the limit, given that the first word arrives in time and the user is already reading.
#
# ## On your own machine
#
# Real model APIs return the token counts of each call, usually in a field called something like `usage`. Record them from the first day, and replace the lognormal guess with real data. The sketch below is not run here, and the field names differ between providers.
#
# ```python
# import time
#
# t0 = time.perf_counter()
# response = client.generate(model="your-model", prompt=prompt)   # your provider's call
# record = {
#     "input_tokens": response.usage.input_tokens,
#     "output_tokens": response.usage.output_tokens,
#     "seconds": time.perf_counter() - t0,
# }
# log.append(record)      # after a few hundred of these, rerun sections 2, 3 and 5 on your own numbers
# ```
#
# ## Recap
#
# - The bill follows the mean request, which long requests pull far above the typical one.
# - Check latency promises at the percentile you promised, and do not add percentiles.
# - Replay a routing policy on paired data, choose on one half, report on the other, and compare with random assignment.
# - Waiting explodes as slots approach full use, so plan above the average that Little's law gives.
# - A sensitivity chart tells you which guess to replace with a measurement first.
#
# Next: the practice notebook, which ends with a written brief for you to budget.
