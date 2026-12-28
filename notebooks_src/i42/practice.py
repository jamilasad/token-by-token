# %% [markdown]
# # Industry week 42 · Practice: serving under pressure
#
# Seven exercises. You write the parts of a gateway, then design an autoscaling policy that has to meet a target.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# In every class the current time `now` is an argument, so the tests can control the clock.

# %%
import collections
import heapq
import math
import random
import numpy as np

# %% [markdown]
# ## Exercise 1 · The largest batch
#
# Two limits decide the batch size: memory and the time per token. Write `largest_batch(free_gib, tokens_per_request, bytes_per_token, a_ms, b_ms, target_ms)`. Return the largest whole number of requests that
#
# - fits in `free_gib` GiB of cache memory (1 GiB is $1024^3$ bytes), and
# - keeps the step time $a + bB$ at or below `target_ms`.
#
# Return 0 if no batch works.
#
# <details><summary>Hint</summary>
#
# Compute each limit separately with `math.floor` and take the smaller. Protect against a negative result when `a_ms` alone is over the target.
#
# </details>

# %%
def largest_batch(free_gib, tokens_per_request, bytes_per_token, a_ms, b_ms, target_ms):
    ### BEGIN SOLUTION
    by_memory = math.floor(free_gib * 1024 ** 3 / (tokens_per_request * bytes_per_token))
    by_speed = math.floor((target_ms - a_ms) / b_ms + 1e-9)
    return max(0, min(by_memory, by_speed))
    ### END SOLUTION

# %%
assert largest_batch(16, 2048, 131072, 12, 0.35, 1000) == 64, "with a loose target, memory decides: 64 requests"
assert largest_batch(1000, 2048, 131072, 20, 0.5, 40) == 40, "with plenty of memory, speed decides: (40 - 20) / 0.5"
assert largest_batch(16, 8192, 131072, 12, 0.35, 30) == 16, "requests four times as long: a quarter as many fit"
assert largest_batch(16, 2048, 131072, 50, 0.5, 40) == 0, "the fixed time alone is over the target"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · A token bucket that says when to come back
#
# Write the class. `allow(now, cost)` refills, then either takes `cost` permits and returns `True`, or takes nothing and returns `False`. `retry_after(cost)` returns how many seconds after the last call to `allow` the bucket will hold `cost` permits (0 if it already does, and `math.inf` if `cost` is larger than the bucket).

# %%
class TokenBucket:
    def __init__(self, rate, size, now=0.0):
        self.rate, self.size, self.level, self.last = rate, size, float(size), now

    def allow(self, now, cost=1.0):
        ### BEGIN SOLUTION
        self.level = min(self.size, self.level + self.rate * (now - self.last))
        self.last = now
        if self.level >= cost:
            self.level -= cost
            return True
        return False
        ### END SOLUTION

    def retry_after(self, cost=1.0):
        ### BEGIN SOLUTION
        if cost > self.size:
            return math.inf
        return max(0.0, (cost - self.level) / self.rate)
        ### END SOLUTION

# %%
b = TokenBucket(rate=2, size=10)
assert [b.allow(0.0) for _ in range(12)] == [True] * 10 + [False] * 2, "a full bucket of 10 allows exactly 10 at once"
assert np.isclose(b.retry_after(1), 0.5), "an empty bucket refilling at 2 per second has 1 permit after 0.5 s"
assert b.allow(0.4) is False and b.allow(0.5) is True, "refill must depend on elapsed time, and a refusal must not cost anything"
assert b.allow(1000.0, cost=10) and not b.allow(1000.0), "the bucket must not grow beyond its size"
assert b.retry_after(11) == math.inf, "a request larger than the bucket can never be allowed"
r = random.Random(0)
b, t, ok = TokenBucket(rate=3, size=5), 0.0, 0
while t < 200:
    ok += b.allow(t); t += r.expovariate(10)
assert ok <= 5 + 3 * 200, "in any period, at most size + rate * time requests may pass"
print(f"✓ Exercise 2   {ok} requests in 200 s, the long-run limit is {3 * 200}")

# %% [markdown]
# ## Exercise 3 · A retry helper that knows when not to retry
#
# Write `call_with_retries(fn, max_attempts, sleep, rng, base, cap)`:
#
# - call `fn()` and return its result if it succeeds;
# - on `Transient`, wait and try again, up to `max_attempts` calls in total. The wait before attempt number $k+1$ (for $k = 1, 2, \dots$) is a random number between 0 and $\min(\text{cap}, \text{base} \cdot 2^{k-1})$, drawn with `rng.uniform` and passed to `sleep`;
# - after the last failed attempt, raise the error and do not sleep;
# - never retry a `Permanent` error.
#
# <details><summary>Hint</summary>
#
# Loop with `for attempt in range(max_attempts)`. Catch only `Transient`. A `Permanent` error then passes through by itself.
#
# </details>

# %%
class Transient(Exception):
    pass

class Permanent(Exception):
    pass

def call_with_retries(fn, max_attempts, sleep, rng, base=1.0, cap=8.0):
    ### BEGIN SOLUTION
    for attempt in range(max_attempts):
        try:
            return fn()
        except Transient:
            if attempt == max_attempts - 1:
                raise
            sleep(rng.uniform(0, min(cap, base * 2 ** attempt)))
    ### END SOLUTION

# %%
class Script:
    """A fake provider that plays back a list of results and counts its calls."""
    def __init__(self, *items):
        self.items, self.calls = list(items), 0
    def __call__(self):
        self.calls += 1
        x = self.items[self.calls - 1]
        if isinstance(x, Exception):
            raise x
        return x

class TopOfRange:
    """A stand-in for a random generator that always returns the largest allowed wait."""
    def uniform(self, lo, hi):
        assert lo == 0, "full jitter starts at 0"
        return hi

waits, s = [], Script(Transient(), Transient(), "answer")
assert call_with_retries(s, 5, waits.append, TopOfRange()) == "answer" and s.calls == 3, "should succeed on the third call"
assert waits == [1.0, 2.0], f"the upper limits should double: 1, 2, 4, ... got {waits}"
waits, s = [], Script(*[Transient() for _ in range(6)])
try:
    call_with_retries(s, 6, waits.append, TopOfRange()); assert False, "should have raised after the last attempt"
except Transient:
    pass
assert s.calls == 6 and waits == [1.0, 2.0, 4.0, 8.0, 8.0], f"cap at 8, and no sleep after the last failure: got {waits}"
s = Script(Permanent(), "answer")
try:
    call_with_retries(s, 5, waits.append, TopOfRange()); assert False, "a permanent error must be raised"
except Permanent:
    assert s.calls == 1, "never retry a permanent error"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · A circuit breaker with a fallback
#
# Write `call(primary, fallback, now)`:
#
# - **closed**: call `primary()`. On success reset the failure count and return the result. On `Transient`, count the failure, open the breaker if there have been `limit` failures in a row, and return `fallback()`;
# - **open** (less than `rest` seconds since it opened): return `fallback()` without touching `primary`;
# - **half-open** (at least `rest` seconds since it opened): try `primary()` once. Success closes the breaker. Failure opens it again from `now`. In that case return `fallback()`.
#
# The lesson's `CircuitBreaker.call(fn, now)` is different. This `call` also takes `fallback`. It returns `fallback()` and raises no error.

# %%
class CircuitBreaker:
    def __init__(self, limit=3, rest=30.0):
        self.limit, self.rest = limit, rest
        self.failures, self.opened_at = 0, None                        # opened_at is None while closed

    def call(self, primary, fallback, now):
        ### BEGIN SOLUTION
        half_open = self.opened_at is not None and now - self.opened_at >= self.rest
        if self.opened_at is not None and not half_open:
            return fallback()
        try:
            result = primary()
        except Transient:
            self.failures += 1
            if half_open or self.failures >= self.limit:
                self.opened_at = now
            return fallback()
        self.failures, self.opened_at = 0, None
        return result
        ### END SOLUTION

# %%
calls = []
def primary_at(now, down_until):
    def primary():
        calls.append(now)
        if now < down_until:
            raise Transient()
        return "primary"
    return primary

cb = CircuitBreaker(limit=3, rest=30)
answers = [cb.call(primary_at(t, 50), lambda: "fallback", t) for t in range(0, 100, 5)]
assert calls[:3] == [0, 5, 10], "closed: the first three calls go to the primary"
assert calls[3] == 40, f"it opened at t = 10, so the next trial is at t = 40, got {calls[3]}"
assert calls[4] == 70, f"the trial at 40 fails and reopens it, so the next is at t = 70, got {calls[4]}"
assert answers[:14] == ["fallback"] * 14 and answers[14:] == ["primary"] * 6, "users get the fallback until t = 70, then the primary"
during_outage = len([c for c in calls if c < 50])
cb = CircuitBreaker(limit=3, rest=30)
for t, down in [(0, 1), (1, 9), (2, 0), (3, 9), (4, 9)]:
    cb.call(primary_at(t, down), lambda: "fallback", t)
assert cb.opened_at is None, "failures must be in a row: the success at t = 2 resets the count"
print("✓ Exercise 4   the provider was called", during_outage, "times during a 50 s outage")

# %% [markdown]
# ## Exercise 5 · A cache with an age limit
#
# Write an LRU cache whose entries also expire. `get(key, now)` returns the value, or `None` if it is missing or was stored `ttl` seconds ago or more (ttl means *time to live*). A successful `get` marks the entry as recently used but does not renew its age. `put(key, value, now)` stores the value and, if there are more than `size` entries, drops the least recently used one.
#
# <details><summary>Hint</summary>
#
# Store `(value, now)` in a `collections.OrderedDict`. `move_to_end(key)` marks an entry as used, and `popitem(last=False)` removes the oldest.
#
# </details>

# %%
class Cache:
    def __init__(self, size, ttl):
        self.size, self.ttl, self.data = size, ttl, collections.OrderedDict()

    def get(self, key, now):
        ### BEGIN SOLUTION
        if key not in self.data:
            return None
        value, stored = self.data[key]
        if now - stored >= self.ttl:
            del self.data[key]
            return None
        self.data.move_to_end(key)
        return value
        ### END SOLUTION

    def put(self, key, value, now):
        ### BEGIN SOLUTION
        self.data[key] = (value, now)
        self.data.move_to_end(key)
        while len(self.data) > self.size:
            self.data.popitem(last=False)
        ### END SOLUTION

# %%
c = Cache(size=2, ttl=100)
c.put("a", 1, 0); c.put("b", 2, 0)
assert c.get("a", 10) == 1, "a stored value should be found"
c.put("c", 3, 20)
assert c.get("b", 20) is None and c.get("a", 20) == 1, "b was used least recently, so b should be dropped, not a"
assert c.get("a", 100) is None, "a was stored at 0 and has expired at 100, even though it was read at 20"
c.put("c", 4, 110)
assert c.get("c", 205) == 4, "storing again renews the age"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · What is a safe cache key?
#
# An exact-match cache is only correct if the key contains **everything** that can change the answer. Write `cache_key(request)`, where `request` is a dict with the fields below. Two requests must share a key exactly when it is safe to share the answer.
#
# - `model`, `prompt_version`, `temperature`: change the answer.
# - `question`: differences in capital letters and extra spaces do not matter.
# - `tenant`: answers must never cross between customers.
# - `user_data`: `None`, or a dict of personal facts inserted into the prompt. If it is not `None`, return `None`, meaning "do not cache".
# - `request_id`, `time`: irrelevant.

# %%
def cache_key(request):
    ### BEGIN SOLUTION
    if request["user_data"] is not None:
        return None
    question = " ".join(request["question"].lower().split())
    return (request["tenant"], request["model"], request["prompt_version"], request["temperature"], question)
    ### END SOLUTION

# %%
base = dict(model="small-1", prompt_version="v3", temperature=0.0, question="Where is my order?", tenant="harbor", user_data=None, request_id=1, time=0)
key = cache_key(base)
assert key is not None and key == cache_key({**base, "request_id": 2, "time": 99}), "the request id and time must not matter"
assert key == cache_key({**base, "question": "  where is  MY order? "}), "normalize capital letters and spaces"
for field, other in [("model", "small-2"), ("prompt_version", "v4"), ("temperature", 0.7), ("tenant", "fern"), ("question", "Where is my refund?")]:
    assert key != cache_key({**base, field: other}), f"a different {field} must give a different key"
assert cache_key({**base, "user_data": {"name": "A."}}) is None, "never cache answers built from personal data"
assert len({key}) == 1, "the key must be hashable"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Design an autoscaler
#
# A small open task. `simulate(policy)` runs ten minutes with a burst from minute 2 to minute 6. Each replica runs 4 requests at once, a request takes 8 seconds on average, and a new replica needs 45 seconds to start. Every 5 seconds the simulator calls
#
# `policy(waiting, running, have)`
#
# where `have` counts replicas that are ready or starting, and uses the number you return (between 1 and 16). Replicas are removed slowly by the simulator, whatever you return.
#
# Write a policy with a p95 latency of at most **26 seconds** and at most **92 replica-minutes**, averaged over five random runs. Two reference policies are printed first.
#
# <details><summary>Hint</summary>
#
# Start from the lesson's rule, `ceil((waiting + running) / (4 * 0.75))`. It has two weaknesses: it starts from very few spare replicas, and it orders too many when a backlog appears. A minimum of a few replicas helps with the first, a maximum with the second. Try several values and print the results.
#
# </details>

# %%
def simulate(policy, cold=45, start=3, peak=4.0, slots=4, seed=0, dt=0.5, seconds=600):
    r = random.Random(seed)
    ready, booting, calm, cost, t = start, [], 0, 0.0, 0.0
    queue, running, latency = collections.deque(), [], []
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
            want = max(1, min(16, int(policy(len(queue), len(running), have))))
            if want > have:
                booting += [t + cold] * (want - have); calm = 0
            elif want < have:
                calm += 5
                if calm >= 60 and ready > 1:
                    ready -= 1; calm = 45
            else:
                calm = 0
        if t < seconds:
            cost += (ready + len(booting)) * dt / 60
        t += dt
        if t > 3 * seconds:
            break
    return np.percentile(latency, 95), cost

def score(policy):
    return np.mean([simulate(policy, seed=s) for s in range(5)], axis=0)

for name, p in [("always 3", lambda w, r, h: 3), ("lesson rule", lambda w, r, h: math.ceil((w + r) / 3))]:
    print(f"{name:12s} p95 {score(p)[0]:6.1f} s   {score(p)[1]:5.1f} replica-minutes")

def my_policy(waiting, running, have):
    ### BEGIN SOLUTION
    want = math.ceil((waiting + running) / (4 * 0.75))
    return max(5, min(12, want))
    ### END SOLUTION

# %%
p95, cost = score(my_policy)
print(f"your policy  p95 {p95:6.1f} s   {cost:5.1f} replica-minutes")
assert p95 <= 26, f"too slow: p95 is {p95:.1f} s"
assert cost <= 92, f"too expensive: {cost:.1f} replica-minutes"
print("✓ Exercise 7   now try it with cold = 120 and see which part of your policy matters most")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Your gateway retries a failed call up to 3 times, the client library inside it also tries 3 times, and the mobile app tries 2 times. How many calls can one tap on a button cause, and what would you change?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Up to $2 \times 3 \times 3 = 18$ calls. Keep retries in one layer, normally the gateway, because it sees all traffic and can stop when a provider is down. Turn the library's retries off, and let the app show an error with a button the person can press again.
# <!-- END SOLUTION -->
#
# **B.** A load test sends the same 200-token prompt at 50 requests per second and reports excellent results. Name two reasons why real users may see much worse.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Real prompts vary, and the long ones take prefill time and cache memory that a 200-token prompt never does, so fewer requests fit in a batch and everyone's stream is interrupted. And because the prompt is identical each time, a prefix cache or an answer cache may have served most of the test, so the model did little of the work.
# <!-- END SOLUTION -->
#
# **C.** The product team wants a "stop" button that ends an answer early. What has to happen in each layer for the button to save money as well as time?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The app must close the stream, the gateway must notice the closed connection and cancel its own request to the engine, and the engine must remove the request from the batch and free its cache blocks. If any layer ignores the signal, the text stops on screen while the tokens are still being generated and paid for. The tokens made before the stop should still be recorded in the usage log.
# <!-- END SOLUTION -->
