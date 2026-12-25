# %% [markdown]
# # Industry week 42 · Serving and infrastructure
#
# You cannot rent a GPU cluster inside a notebook, but you can simulate one. In this notebook you build a small, honest simulator of an LLM server, load-test it until it breaks, and then write the parts that protect it: a rate limiter, a retry policy, a circuit breaker, caches and a stream that can be cancelled.
#
# **How to use it.** Before each cell, say what you expect. For the simulations, sketch the shape of the curve on paper first.
#
# **What we build**
#
# 1. How many requests fit, and how fast a batch runs
# 2. A discrete-event simulator of a server with continuous batching
# 3. A load test: the knee, goodput, and a common mistake
# 4. An autoscaler facing a burst
# 5. A token bucket, retries with jitter, a circuit breaker
# 6. An exact cache and a similarity cache, with their mistakes counted
# 7. Streaming with a bounded buffer and cancellation
#
# The timings are invented example values. The code uses only the standard library, NumPy and matplotlib.

# %%
import asyncio
import collections
import concurrent.futures
import heapq
import math
import random
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. Memory and step time
#
# The two limits from the lesson page. First memory: how many requests fit in the space left for the KV cache?

# %%
def kv_bytes_per_token(layers=32, kv_heads=8, head_dim=128, bytes_per_number=2):
    return layers * 2 * kv_heads * head_dim * bytes_per_number        # 2 = one key and one value

per_token = kv_bytes_per_token()
print(f"cache per token: {per_token / 1024:.0f} KiB")
for tokens in (512, 2048, 8192, 32768):
    print(f"requests of {tokens:6,d} tokens: {16 * 1024 ** 3 // (tokens * per_token):4d} fit in 16 GiB")

# %% [markdown]
# Then speed: a decode step takes $a + bB$ for a batch of $B$ requests.

# %%
A_MS, B_MS = 12.0, 0.35                                                # example values, in milliseconds
B = np.arange(1, 129)
step_ms = A_MS + B_MS * B
throughput = 1000 * B / step_ms

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
axes[0].plot(B, throughput, color="#2747D4"); axes[0].axhline(1000 / B_MS, color="#999999", ls=":", label="ceiling 1/b")
axes[0].set_xlabel("batch size"); axes[0].set_ylabel("tokens per second, machine"); axes[0].legend(); axes[0].set_title("Good for the owner")
axes[1].plot(B, step_ms, color="#B3261E"); axes[1].set_xlabel("batch size"); axes[1].set_ylabel("ms per token, each user"); axes[1].set_title("Bad for the user"); axes[1].set_ylim(0)
plt.tight_layout(); plt.show()
for b_ in (1, 32, 64, 128):
    print(f"batch {b_:3d}: {throughput[b_ - 1]:6.0f} tokens/s in total, {1000 / step_ms[b_ - 1]:5.1f} tokens/s per user")

# %% [markdown]
# ## 2. A server you can break
#
# A **discrete-event simulation** keeps a clock and jumps from one event to the next. Our events are engine steps. At each step the engine:
#
# 1. admits waiting requests while there is a free slot, and pays the time to read each new prompt (prefill);
# 2. runs one decode step for everybody in the batch, which takes $a + bB$;
# 3. removes the requests that have finished.
#
# Requests arrive at random (a **Poisson process**: independent arrivals at a constant average rate), and their lengths are skewed as in last week's notebook.

# %%
def make_traffic(rate, seconds, seed):
    """Arrival times, prompt lengths and output lengths."""
    r = np.random.default_rng(seed)
    n = r.poisson(rate * seconds)
    arrive = np.sort(r.random(n) * seconds)
    prompt = np.maximum(20, r.lognormal(np.log(900), 0.7, n)).astype(int)
    output = np.maximum(5, r.lognormal(np.log(120), 0.6, n)).astype(int)
    return arrive, prompt, output

def simulate_server(arrive, prompt, output, max_batch=32, a=0.012, b=0.00035, prefill_rate=20_000):
    """Continuous batching. Returns time to first token and total time for each request, in seconds."""
    n, clock, nxt = len(arrive), 0.0, 0
    first, done = np.zeros(n), np.zeros(n)
    waiting, active = collections.deque(), {}                          # active: request -> tokens still to make
    while nxt < n or waiting or active:
        if not waiting and not active:
            clock = max(clock, arrive[nxt])                            # nothing to do: jump to the next arrival
        while nxt < n and arrive[nxt] <= clock:
            waiting.append(nxt); nxt += 1
        while waiting and len(active) < max_batch:
            i = waiting.popleft()
            clock += prompt[i] / prefill_rate                          # everyone waits while a prompt is read
            active[i] = output[i]
            first[i] = clock
        clock += a + b * len(active)
        for i in list(active):
            active[i] -= 1
            if active[i] <= 0:
                done[i] = clock
                del active[i]
    return first - arrive, done - arrive

arrive, prompt, output = make_traffic(rate=4, seconds=200, seed=0)
ttft, total = simulate_server(arrive, prompt, output)
print(f"{len(arrive)} requests, mean prompt {prompt.mean():.0f}, mean output {output.mean():.0f} tokens")
for name, x in (("time to first token", ttft), ("total time", total)):
    p50, p95, p99 = np.percentile(x, [50, 95, 99])
    print(f"{name:>20}:  p50 {p50:5.2f}   p95 {p95:5.2f}   p99 {p99:5.2f}   mean {x.mean():5.2f}")

# %% [markdown]
# Always test a simulator against a case you can solve by hand. One request, alone, must take its prompt time plus one step per token:

# %%
f, t = simulate_server(np.array([0.0]), np.array([2000]), np.array([100]))
print(f"simulated: first {f[0]:.4f}, total {t[0]:.4f}      by hand: first {2000 / 20_000:.4f}, total {2000 / 20_000 + 100 * (0.012 + 0.00035):.4f}")

# %% [markdown]
# ## 3. The load test
#
# Raise the arrival rate step by step and record the percentiles. Sketch the p95 curve before you run.

# %%
rates = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
rows = []
for rate in rates:
    arrive, prompt, output = make_traffic(rate, 200, seed=1)
    ttft, total = simulate_server(arrive, prompt, output)
    ok = ttft <= 1.0                                                   # our objective: first token within 1 second
    finished_at = (arrive + total).max()
    rows.append((np.percentile(ttft, 50), np.percentile(ttft, 95), len(arrive) / finished_at, ok.sum() / finished_at))
rows = np.array(rows)
print("rate   p50 first   p95 first   throughput   goodput")
for rate, (p50, p95, thr, good) in zip(rates, rows):
    print(f"{rate:4d}   {p50:8.2f}   {p95:9.2f}   {thr:10.2f}   {good:7.2f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
axes[0].plot(rates, rows[:, 0], "o-", color="#2747D4", label="p50"); axes[0].plot(rates, rows[:, 1], "o-", color="#B3261E", label="p95")
axes[0].axhline(1.0, color="#999999", ls=":", label="objective"); axes[0].set_yscale("log"); axes[0].legend()
axes[0].set_xlabel("requests per second"); axes[0].set_ylabel("time to first token (s, log scale)"); axes[0].set_title("The knee")
axes[1].plot(rates, rows[:, 2], "o-", color="#2747D4", label="throughput"); axes[1].plot(rates, rows[:, 3], "o-", color="#17694A", label="goodput")
axes[1].set_xlabel("requests per second offered"); axes[1].set_ylabel("requests per second completed"); axes[1].set_title("Busy is not the same as useful"); axes[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# Below the knee, extra load costs users almost nothing. Beyond it the queue never empties: throughput stays at its maximum while **goodput**, the requests that met the objective, collapses. The capacity you may promise is at the knee, not at the maximum.
#
# ### The batch-size trade-off, measured
#
# Keep the load fixed and change the largest batch allowed. What do you expect to happen to the first token, and to the time per token?

# %%
arrive, prompt, output = make_traffic(5, 200, seed=2)
print("max batch   p95 first token   p95 total   ms per token after the first (median)")
for mb in (4, 8, 16, 32, 64):
    ttft, total = simulate_server(arrive, prompt, output, max_batch=mb)
    per_tok = 1000 * (total - ttft) / output
    print(f"{mb:9d}   {np.percentile(ttft, 95):15.2f}   {np.percentile(total, 95):9.2f}   {np.median(per_tok):10.1f}")

# %% [markdown]
# Batches of 4, 8 and 16 cannot keep up, so the queue grows. The stream of each user is fastest in the small batches, but nobody enjoys a fast stream after waiting minutes for it. Between 32 and 64 nothing changes, because at this load the batch never fills beyond 32.
#
# Notice that the time per token includes pauses in which the engine reads somebody else's prompt. That is why engines cut long prompts into chunks.
#
# ### A common mistake: the polite load tester
#
# Suppose the tester has 16 workers, and each sends a request, waits for the answer, then sends the next. This is a **closed loop**. When the server slows down, so does the tester. Compare it with an **open loop**, which sends at a fixed rate whatever happens. We use a simple server with 8 slots where each request takes 2 seconds, so its capacity is 4 per second.

# %%
def open_loop(rate, n, slots=8, service=2.0, seed=0):
    r = np.random.default_rng(seed)
    t, free, lat = 0.0, [0.0] * slots, []
    for _ in range(n):
        t += r.exponential(1 / rate)
        start = max(t, heapq.heappop(free)); heapq.heappush(free, start + service)
        lat.append(start + service - t)
    return np.array(lat)

def closed_loop(workers, n, slots=8, service=2.0):
    ready, free, lat = [0.0] * workers, [0.0] * slots, []
    for _ in range(n):
        t = heapq.heappop(ready)                                       # this worker sends as soon as it is free
        start = max(t, heapq.heappop(free)); heapq.heappush(free, start + service)
        lat.append(start + service - t); heapq.heappush(ready, start + service)
    return np.array(lat)

print(f"closed loop, 16 workers:        p95 {np.percentile(closed_loop(16, 2000), 95):6.1f} s")
print(f"open loop at 90% of capacity:   p95 {np.percentile(open_loop(3.6, 2000), 95):6.1f} s")
print(f"open loop at 110% of capacity:  p95 {np.percentile(open_loop(4.4, 2000), 95):6.1f} s, and growing with the length of the test")

# %% [markdown]
# The closed loop reports a steady 4 seconds and never discovers that the server is overloaded. With 16 workers, no more than 16 requests can ever be in the system.
#
# ## 4. An autoscaler facing a burst
#
# Now several replicas share one queue. Each has 4 slots, and a request takes 8 seconds on average. Every 5 seconds a policy looks at the system and says how many replicas it wants. New ones arrive after a cold start. This is the simulation behind the lesson page's figure, rewritten in Python (with different random numbers, so the results differ slightly).

# %%
def autoscale(policy, cold=90, start=3, peak=4.0, slots=4, seed=0, dt=0.5, seconds=600):
    """policy(waiting, running, have) -> wanted replicas. Returns history, latencies, replica-minutes."""
    r = random.Random(seed)
    ready, booting, calm = start, [], 0
    queue, running, latency, hist, cost, t = collections.deque(), [], [], [], 0.0, 0.0
    while t < seconds or queue:
        rate = 0 if t >= seconds else (peak if 120 <= t < 360 else 1.0)
        for _ in range(4):
            if r.random() < rate * dt / 4:
                queue.append((t, 8 * (0.4 + 0.6 * r.expovariate(1))))
        while running and running[0] <= t:
            heapq.heappop(running)
        ready += sum(b <= t for b in booting); booting = [b for b in booting if b > t]
        while queue and len(running) < ready * slots:
            at, dur = queue.popleft()
            heapq.heappush(running, t + dur); latency.append(t + dur - at)
        if t % 5 == 0:
            have = ready + len(booting)
            want = max(1, min(16, policy(len(queue), len(running), have)))
            if want > have:
                booting += [t + cold] * (want - have); calm = 0
            elif want < have:
                calm += 5
                if calm >= 60 and ready > 1:
                    ready -= 1; calm = 45                              # remove slowly, one at a time
            else:
                calm = 0
        if t < seconds:
            cost += (ready + len(booting)) * dt / 60
        hist.append((t, ready, ready + len(booting), len(queue)))
        t += dt
        if t > 3 * seconds:
            break
    return np.array(hist), np.array(latency), cost

fixed = lambda k: (lambda waiting, running, have: k)
reactive = lambda waiting, running, have: math.ceil((waiting + running) / (4 * 0.75))
runs = {"fixed, 3 replicas": (fixed(3), 90, 3), "fixed, 11 replicas": (fixed(11), 90, 11), "autoscaled, cold start 90 s": (reactive, 90, 3), "autoscaled, cold start 10 s": (reactive, 10, 3)}
results = {name: autoscale(p, cold=c, start=s) for name, (p, c, s) in runs.items()}
for name, (h, lat, cost) in results.items():
    print(f"{name:28s} p50 {np.percentile(lat, 50):6.1f} s   p95 {np.percentile(lat, 95):6.1f} s   longest queue {h[:, 3].max():4.0f}   replica-minutes {cost:5.0f}")

# %%
fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
for (name, (h, _, _)), color in zip(results.items(), ["#999999", "#17694A", "#B3261E", "#2747D4"]):
    axes[0].plot(h[:, 0] / 60, h[:, 1], color=color, label=name); axes[1].plot(h[:, 0] / 60, h[:, 3], color=color)
axes[0].set_ylabel("replicas ready"); axes[1].set_ylabel("requests waiting"); axes[1].set_xlabel("minutes"); axes[1].set_xlim(0, 12); axes[0].legend(fontsize=7)
axes[0].set_title("A burst from minute 2 to minute 6")
plt.tight_layout(); plt.show()

# %% [markdown]
# Three replicas drown. Eleven cope from the start and cost the most. The autoscaler is a little cheaper, and with a long cold start its users pay for the saving in waiting time. Shortening the cold start gives nearly the best of both, which is why teams put so much work into it.
#
# ## 5. Protection
#
# ### Token bucket
#
# The clock is passed in as an argument. That makes the class easy to test, because a test can choose the time.

# %%
class TokenBucket:
    def __init__(self, rate, size, now=0.0):
        self.rate, self.size, self.level, self.last = rate, size, float(size), now

    def allow(self, now, cost=1.0):
        self.level = min(self.size, self.level + self.rate * (now - self.last))
        self.last = now
        if self.level >= cost:
            self.level -= cost
            return True
        return False

burst = [2 + 0.05 * i for i in range(20)] + [12 + 0.05 * i for i in range(20)]
for size in (5, 10, 20):
    bucket = TokenBucket(rate=2, size=size)
    print(f"bucket size {size:2d}: {sum(bucket.allow(t) for t in burst)} of {len(burst)} requests allowed")

# %% [markdown]
# For language models, limit text tokens as well as requests. The same class does it, with a different `cost`:

# %%
requests, words = TokenBucket(rate=2, size=10), TokenBucket(rate=1000, size=8000)
def admit(now, n_tokens):
    """Both limits must agree. Check the larger one first so that a refusal does not use up a request permit."""
    return words.allow(now, n_tokens) and requests.allow(now)

for now, n in [(0, 500), (0, 7000), (0, 3000), (3, 3000)]:
    print(f"t = {now} s, {n:5d} tokens: {'allowed' if admit(now, n) else 'refused'}")

# %% [markdown]
# ### Retries with backoff and jitter
#
# The `sleep` function is also passed in, so a test can record the waits without waiting. Only errors that may go away are retried.

# %%
class Transient(Exception):
    """A failure that may go away: timeout, overload, 429, server error."""

def backoff(attempt, base=1.0, cap=8.0, rng=random):
    """Full jitter: a random wait between 0 and the capped exponential."""
    return rng.uniform(0, min(cap, base * 2 ** attempt))

def call_with_retries(fn, max_attempts=4, sleep=lambda s: None, rng=random):
    for attempt in range(max_attempts):
        try:
            return fn()
        except Transient:
            if attempt == max_attempts - 1:
                raise                                                  # out of attempts: let the caller decide
            sleep(backoff(attempt, rng=rng))

waits, outcomes = [], iter([Transient(), Transient(), "answer"])
def flaky():
    x = next(outcomes)
    if isinstance(x, Exception):
        raise x
    return x

print("result:", call_with_retries(flaky, sleep=waits.append, rng=random.Random(1)), "  waits:", [round(w, 2) for w in waits])

# %% [markdown]
# How much does jitter matter? One hundred clients fail together. Look at when their third attempt arrives:

# %%
r = random.Random(0)
no_jitter = [1 + 2 for _ in range(100)]                                # waits of exactly 1 s and 2 s
jitter = [backoff(0, rng=r) + backoff(1, rng=r) for _ in range(100)]
bins = np.arange(0, 3.6, 0.1)
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.hist(no_jitter, bins=bins, color="#B3261E", label="backoff only"); ax.hist(jitter, bins=bins, color="#17694A", alpha=0.8, label="backoff with jitter")
ax.set_xlabel("arrival of the third attempt (s)"); ax.set_ylabel("clients"); ax.legend(); ax.set_title("The same clients, spread out"); plt.show()
print("busiest 0.1 s:", np.histogram(no_jitter, bins)[0].max(), "clients without jitter,", np.histogram(jitter, bins)[0].max(), "with")

# %% [markdown]
# ### Circuit breaker
#
# Closed, open, half-open. After `limit` failures in a row it stops calling for `rest` seconds.

# %%
class CircuitOpen(Exception):
    """Raised at once, without calling the provider."""

class CircuitBreaker:
    def __init__(self, limit=3, rest=30.0):
        self.limit, self.rest, self.failures, self.opened_at = limit, rest, 0, None

    def state(self, now):
        if self.opened_at is None:
            return "closed"
        return "half-open" if now - self.opened_at >= self.rest else "open"

    def call(self, fn, now):
        if self.state(now) == "open":
            raise CircuitOpen()
        try:
            result = fn()
        except Transient:
            self.failures += 1
            if self.failures >= self.limit or self.state(now) == "half-open":
                self.opened_at = now
            raise
        self.failures, self.opened_at = 0, None                        # one success closes it
        return result

def provider(now):
    if now < 100:
        raise Transient()                                              # down for the first 100 seconds
    return "answer"

breaker, log = CircuitBreaker(), []
for now in range(0, 160, 5):
    try:
        breaker.call(lambda: provider(now), now); log.append("ok")
    except CircuitOpen:
        log.append("skipped")
    except Transient:
        log.append("failed")
print(collections.Counter(log))
print("first success at t =", 5 * log.index("ok"), "s")

# %% [markdown]
# Without the breaker, 20 calls would have waited for a timeout. With it, only a handful did, and the skipped ones could go to a fallback at once. The price: recovery is noticed a little late, at the first trial after the provider returns.
#
# ## 6. Caches and their mistakes
#
# ### Exact match, with least-recently-used eviction
#
# When an **LRU** cache is full, it drops the entry that has gone unused longest. Real questions repeat unevenly: a few are very common. We draw them from a distribution in which question number $k$ has probability proportional to $1/k$.

# %%
class LRUCache:
    def __init__(self, size):
        self.size, self.data = size, collections.OrderedDict()

    def get(self, key):
        if key not in self.data:
            return None
        self.data.move_to_end(key)                                     # mark as recently used
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.size:
            self.data.popitem(last=False)                              # drop the oldest

rng = np.random.default_rng(0)
p = 1 / np.arange(1, 5001); p /= p.sum()
stream = rng.choice(5000, size=20_000, p=p)
sizes = [10, 30, 100, 300, 1000, 3000]
rates_ = []
for size in sizes:
    cache, hits = LRUCache(size), 0
    for q in stream:
        if cache.get(q) is None:
            cache.put(q, "answer")
        else:
            hits += 1
    rates_.append(hits / len(stream))
print({s: f"{h:.0%}" for s, h in zip(sizes, rates_)})

# %% [markdown]
# A cache that holds 2% of the possible questions already catches a large share of the traffic. Each further gain needs a much larger cache.
#
# ### A similarity cache
#
# Users rarely type the same sentence twice. A **semantic cache** returns a stored answer when a new question is *close enough* to an old one. As a stand-in for a sentence embedding (week 37), we use counts of three-letter pieces and cosine similarity. The questions below come in groups. Some groups look alike and need different answers.

# %%
GROUPS = {
    "return tent": ["can i return a tent", "can i return my tent", "how do i return a tent", "is it possible to return a tent"],
    "return opened tent": ["can i return an opened tent", "can i return a tent i have opened", "how do i return an opened tent"],
    "track order": ["where is my order", "where is my order now", "how do i track my order", "can i track my order"],
    "cancel order": ["how do i cancel my order", "can i cancel my order", "cancel my order please"],
    "ship canada": ["do you ship to canada", "can you ship to canada", "do you deliver to canada"],
    "ship norway": ["do you ship to norway", "can you ship to norway", "do you deliver to norway"],
    "wash bag": ["how do i wash a sleeping bag", "can i wash my sleeping bag", "how should i wash a sleeping bag"],
    "store hours": ["what are your opening hours", "when are you open", "what are your store hours"],
}

def embed(text):
    t = f"  {text}  "
    return collections.Counter(t[i:i + 3] for i in range(len(t) - 2))

def cosine(u, v):
    dot = sum(u[k] * v[k] for k in u)
    return dot / math.sqrt(sum(x * x for x in u.values()) * sum(x * x for x in v.values()))

questions = [(q, g) for g, qs in GROUPS.items() for q in qs]
for x, y in [("do you ship to canada", "can you ship to canada"), ("do you ship to canada", "do you ship to norway"), ("can i return a tent", "can i return an opened tent")]:
    print(f"{cosine(embed(x), embed(y)):.2f}   {x!r}  vs  {y!r}")

# %%
embedded = [(embed(q), g) for q, g in questions]

def run_similarity_cache(threshold, days=60):
    """Each day starts with an empty cache and sees every phrasing once, in random order."""
    r, right, wrong = random.Random(0), 0, 0
    for _ in range(days):
        store = []
        for e, g in r.sample(embedded, len(embedded)):
            hit, wrong_hit = look_up(e, g, store, threshold)
            right += hit and not wrong_hit; wrong += wrong_hit
    n = days * len(embedded)
    return right / n, wrong / n

def look_up(e, g, store, threshold):
    """Returns (was it a hit, was the stored answer the wrong one). A miss is stored for next time."""
    best = max(((cosine(e, e2), g2) for e2, g2 in store), default=(0.0, None))
    if best[0] >= threshold:
        return True, best[1] != g
    store.append((e, g))                                               # a miss: ask the model and remember
    return False, False

ths = np.arange(0.3, 1.0001, 0.05)
res = np.array([run_similarity_cache(t) for t in ths])
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(ths, res.sum(axis=1), "o-", color="#2747D4", label="hit rate"); ax.plot(ths, res[:, 1], "o-", color="#B3261E", label="wrong answers served")
ax.set_xlabel("similarity threshold"); ax.set_ylabel("share of requests"); ax.set_title("Loosening the threshold buys hits and mistakes together"); ax.legend(); plt.show()
for t, (ok, bad) in zip(ths, res):
    if round(t * 100) % 10 == 0:
        print(f"threshold {t:.1f}: hit rate {ok + bad:5.1%}, wrong answers {bad:5.1%}")

# %% [markdown]
# No phrasing repeats within a day, so an exact cache would score zero here, and so does a threshold of 1. As the threshold is loosened, the hit rate rises, and beyond some point the *wrong* answers rise with it. A dashboard that shows only the hit rate would call every step to the left an improvement. Choose the threshold on labeled pairs, and prefer a miss to a wrong hit: a miss costs a fraction of a cent, and a wrong answer costs a customer.
#
# ## 7. Streaming, backpressure and cancellation
#
# Python's `asyncio` lets one thread handle many waiting tasks. A producer makes tokens and puts them in a queue with room for 4. A slow client takes them out.
#
# Jupyter already runs an event loop, so a small helper runs our coroutine in a separate thread. In a plain script you would call `asyncio.run(...)` directly.

# %%
def run(coroutine):
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coroutine).result()

async def produce(queue, n, stats):
    try:
        for i in range(n):
            await asyncio.sleep(0.001)                                 # the model makes a token
            stats["made"] += 1
            await queue.put(f"tok{i}")                                 # waits here when the buffer is full
            stats["largest buffer"] = max(stats["largest buffer"], queue.qsize())
        await queue.put(None)
    finally:
        stats["slot released"] = True                                  # runs whatever happens

async def serve(n, client_delay, leave_after=None, buffer=4):
    stats = {"made": 0, "sent": 0, "largest buffer": 0, "slot released": False}
    queue = asyncio.Queue(maxsize=buffer)
    task = asyncio.create_task(produce(queue, n, stats))
    try:
        while True:
            token = await queue.get()
            if token is None:
                break
            await asyncio.sleep(client_delay)                          # the network and the client are slow
            stats["sent"] += 1
            if leave_after is not None and stats["sent"] >= leave_after:
                break                                                  # the user closed the tab
    finally:
        task.cancel()                                                  # tell the producer to stop
        await asyncio.gather(task, return_exceptions=True)
    return stats

print("reads to the end :", run(serve(60, client_delay=0.003)))
print("unbounded buffer :", run(serve(60, client_delay=0.003, buffer=0)))
print("leaves after 10  :", run(serve(200, client_delay=0.003, leave_after=10)))

# %% [markdown]
# Three things to notice.
#
# - With a buffer of 4, the producer never gets more than a few tokens ahead: that is backpressure.
# - With an unlimited buffer the backlog grows as long as the client is slower. Multiply it by thousands of clients.
# - When the client leaves, the producer stops within a few tokens and its slot is released. Without the `task.cancel()` line it would have made all 200.
#
# ## On your own machine
#
# With a real serving engine you start a server process and then send it HTTP requests. The sketch below is not run here. Many engines and providers offer a streaming endpoint of roughly this form, but check the names in your engine's documentation.
#
# ```python
# import time, json, urllib.request
#
# def first_token_time(url, payload):
#     req = urllib.request.Request(url, data=json.dumps({**payload, "stream": True}).encode(),
#                                  headers={"Content-Type": "application/json"})
#     t0 = time.perf_counter()
#     with urllib.request.urlopen(req, timeout=30) as resp:
#         for line in resp:
#             if line.strip():
#                 return time.perf_counter() - t0      # the first chunk of the stream
#
# # Call it from many threads at a FIXED RATE (an open loop), with prompts of realistic and varied length.
# ```
#
# ## Recap
#
# - Memory and step time together decide how many requests a server can hold and how fast each one runs.
# - Past the knee, throughput holds and goodput collapses. Test with an open loop or you will not see it.
# - Autoscaling saves money in proportion to how short the cold start is.
# - Limits, jittered retries, breakers and caches are small classes. Pass the clock in, and they are easy to test.
# - Count a similarity cache's wrong answers, bound every buffer, and carry cancellation to the producer.
#
# Next: the practice notebook, where you write these parts yourself.
