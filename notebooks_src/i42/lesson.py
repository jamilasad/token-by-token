# %% [markdown]
# # Industry week 42 · Serving and infrastructure
#
# Harbor is an invented shop for camping gear. Its assistant is live. One machine runs
# the model, and many customers write at the same time. It is Saturday, and the shop has a sale.
#
# You cannot rent a room of GPUs inside a notebook, but you can **simulate** one.
# A simulation is a small program that acts like the real system.
#
# **Four stops**
#
# 1. One machine, many people: engine, batch, stream.
# 2. More people than places: copies of the server, fair shares.
# 3. When something breaks: retries, a breaker, caches.
# 4. Promise and test: objectives and a load test.
#
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read every line. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Colors in the pictures**
#
# | Color | Meaning |
# |---|---|
# | Blue | waiting |
# | Amber | running |
# | Green | finished or served |
# | Rose | refused or failed |
# | Violet | stored in memory |
#
# **All timings, prices and traffic figures are invented examples.**

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Probability (week 5):** how often something happens, over many tries.
# - **Fast inference (week 34):** a model reads the prompt first, then writes token by token.
#   It keeps a **KV cache**: numbers saved for each earlier token.
# - **System design (week 41):** we counted how many requests are in progress at once.
# - **Percentile:** the p95 is the value that 95 of 100 requests stay below.

# %%
# CORE: load the libraries. They are the standard ones, NumPy and matplotlib.
import asyncio
import collections
import concurrent.futures
import heapq
import math
import random
import selectors
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds the drawing code. It also holds `run`, a helper for section 3.
# Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN, ROSE, VIOLET = "#2747D4", "#C77700", "#17694A", "#C62F45", "#6B46C1"
GRAY, PALE, INK, TEAL = "#8A92A6", "#D9DCE5", "#1B1F2A", "#0F7C8C"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


class _JumpSelector(selectors.SelectSelector):
    """Instead of waiting for the next timer, it moves the clock there."""
    now = 0.0

    def select(self, timeout=None):
        self.now += timeout or 0
        return super().select(0)


class _SimClock(asyncio.SelectorEventLoop):
    """An event loop on a simulated clock. Nothing really waits."""
    def __init__(self):
        self.jump = _JumpSelector()
        super().__init__(self.jump)

    def time(self):
        return self.jump.now


def run(coroutine):
    """Run a coroutine on the simulated clock, in its own thread (Jupyter needs that)."""
    def go():
        loop = _SimClock()
        try:
            return loop.run_until_complete(coroutine)
        finally:
            for task in asyncio.all_tasks(loop):
                task.cancel()
            loop.run_until_complete(asyncio.sleep(0))
            loop.close()
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(go).result()


def _done(fig):
    fig.tight_layout()
    plt.show()


def draw_memory(lengths, fits):
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    ax.barh(range(len(lengths)), fits, color=VIOLET, alpha=0.8)
    for i, n in enumerate(fits):
        ax.text(n + 4, i, f"{n}", va="center")
    ax.set_yticks(range(len(lengths)))
    ax.set_yticklabels([f"{n:,} tokens each" for n in lengths])
    ax.invert_yaxis(); ax.set_xlim(0, max(fits) * 1.12)
    ax.set_xlabel("requests that fit in 16 GiB of cache memory")
    ax.set_title("Longer requests, fewer places")
    _done(fig)


def draw_lengths(lengths):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    x = np.arange(1, len(lengths) + 1)
    ax.bar(x, lengths, color=BLUE, alpha=0.8)
    for i, n in zip(x, lengths):
        ax.text(i, n + 0.2, str(n), ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_ylim(0, max(lengths) + 1.5)
    ax.set_xlabel("request"); ax.set_ylabel("steps needed")
    ax.set_title("Twelve requests are waiting")
    _done(fig)


def draw_places(bars, steps, title):
    fig, ax = plt.subplots(figsize=(9, 2.7))
    ax.barh(range(4), 24, color=PALE)
    for place, start, n, request in bars:
        ax.barh(place, n, left=start, color=AMBER, edgecolor="white", lw=2)
        ax.text(start + n / 2, place, str(request), ha="center", va="center",
                color="white", fontweight="bold")
    ax.axvline(steps, color=INK, ls="--", lw=1.2)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"place {i}" for i in range(1, 5)])
    ax.invert_yaxis(); ax.set_xlim(0, 24.4); ax.set_xlabel("engine steps (gray: empty place)")
    ax.set_title(f"{title}: all done after {steps} steps")
    _done(fig)


def draw_traffic(arrive, prompt, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
    axes[0].hist(arrive, bins=np.arange(0, 201, 10), color=BLUE, alpha=0.8)
    axes[0].set_xlabel("arrival time (s)"); axes[0].set_ylabel("requests")
    axes[0].set_title("When they arrive")
    for ax, x, top, name in [(axes[1], prompt, 4000, "prompt"),
                             (axes[2], output, 500, "output")]:
        ax.hist(x, bins=np.linspace(0, top, 40), color=BLUE, alpha=0.8)
        ax.set_xlabel(f"{name} tokens (longer not shown)")
        ax.set_title(f"{name.capitalize()} lengths")
    _done(fig)


def draw_batch(B, throughput, step_ms, ceiling):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
    axes[0].plot(B, throughput, color=GREEN, lw=2)
    axes[0].axhline(ceiling, color=GRAY, ls=":", label="ceiling 1/b")
    axes[0].set_xlabel("batch size"); axes[0].set_ylabel("tokens per second, machine")
    axes[0].set_ylim(0, ceiling * 1.1); axes[0].legend(loc="lower right")
    axes[0].set_title("Good for the owner")
    axes[1].plot(B, step_ms, color=ROSE, lw=2)
    axes[1].set_xlabel("batch size"); axes[1].set_ylabel("ms per token, each user")
    axes[1].set_title("Bad for the user"); axes[1].set_ylim(0)
    _done(fig)


def draw_backlog(small, large):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(range(1, len(small) + 1), small, color=GREEN, lw=2, label="buffer holds 4")
    ax.plot(range(1, len(large) + 1), large, color=ROSE, lw=2, label="no limit")
    ax.set_xlabel("tokens made"); ax.set_ylabel("tokens in the buffer")
    ax.set_title("A limit makes the maker wait"); ax.legend(loc="upper left")
    _done(fig)


def draw_queue_formula(rho, factor):
    fig, ax = plt.subplots(figsize=(6.5, 3))
    x = np.linspace(0, 0.96, 200)
    ax.plot(x * 100, 1 / (1 - x), color=BLUE, lw=2.5)
    for r, f in zip(rho, factor):
        ax.plot(r * 100, f, "o", color=INK)
        ax.annotate(f"{f:.0f}×", (r * 100, f), xytext=(-24, 4), textcoords="offset points")
    ax.set_xlabel("utilization (%)"); ax.set_ylabel("time in system / service time")
    ax.set_title("Near 100% busy, waiting explodes"); ax.set_ylim(0, 25)
    ax.set_xlim(-9, 100)
    _done(fig)


def draw_burst(peak=4.0):
    fig, ax = plt.subplots(figsize=(8, 2.2))
    t = np.linspace(0, 10, 1000)
    ax.fill_between(t, np.where((t >= 2) & (t < 6), peak, 1.0), color=BLUE, alpha=0.3)
    ax.set_xlim(0, 12); ax.set_ylim(0, peak + 1)
    ax.set_xlabel("minutes"); ax.set_ylabel("requests a second")
    ax.set_title("Saturday: the sale runs from minute 2 to minute 6")
    _done(fig)


def draw_one_run(hist):
    t = hist[:, 0] / 60
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.4), sharex=True)
    axes[0].plot(t, hist[:, 2], color=AMBER, lw=2, label="ready and starting")
    axes[0].plot(t, hist[:, 1], color=GREEN, lw=2, label="ready")
    axes[0].set_ylabel("copies"); axes[0].legend(fontsize=9)
    axes[0].set_title("Autoscaled, cold start 90 s")
    axes[1].plot(t, hist[:, 3], color=BLUE, lw=2)
    axes[1].set_ylabel("requests waiting"); axes[1].set_xlabel("minutes")
    for ax in axes:
        ax.axvspan(2, 6, color=PALE, alpha=0.5, lw=0); ax.set_xlim(0, 12)
    _done(fig)


def draw_runs(results):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True)
    styles = [(GRAY, "-"), (INK, ":"), (BLUE, "-"), (TEAL, "--")]
    for (name, (h, _, _)), (color, ls) in zip(results.items(), styles):
        axes[0].plot(h[:, 0] / 60, h[:, 1], color=color, ls=ls, lw=2, label=name)
        axes[1].plot(h[:, 0] / 60, h[:, 3], color=color, ls=ls, lw=2)
    axes[0].set_ylabel("copies ready"); axes[1].set_ylabel("requests waiting")
    axes[1].set_xlabel("minutes"); axes[1].set_xlim(0, 12); axes[0].set_ylim(0, 22)
    axes[0].legend(fontsize=8.5, ncol=2, loc="upper left")
    axes[0].set_title("Four ways to meet the same burst")
    _done(fig)


def draw_requests(times):
    fig, ax = plt.subplots(figsize=(8, 1.7))
    ax.vlines(times, 0, 1, color=BLUE, lw=1.5)
    for start in (2, 12):
        ax.text(start + 0.5, 1.15, "20 requests in 1 s", ha="center", fontsize=9.5)
    ax.set_xlim(0, 16); ax.set_ylim(0, 1.45); ax.set_yticks([])
    ax.spines["left"].set_visible(False); ax.set_xlabel("seconds")
    ax.set_title("One customer's script sends two bursts")
    _done(fig)


def draw_bucket(times, bucket):
    size, levels, allowed = bucket.size, [], []
    for t in times:
        allowed.append(bucket.allow(t)); levels.append(bucket.level)
    fig, ax = plt.subplots(figsize=(8, 3))
    for t, level, ok in zip(times, levels, allowed):
        ax.plot(t, level, "o" if ok else "x", color=GREEN if ok else ROSE, ms=5)
    ax.plot([], [], "o", color=GREEN, label="allowed")
    ax.plot([], [], "x", color=ROSE, label="refused")
    ax.set_xlim(0, 16); ax.set_ylim(-0.3, size + 1.6); ax.set_xlabel("seconds")
    ax.set_ylabel("coins left after the request")
    ax.set_title(f"A bucket of {size}: each mark is one request")
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    _done(fig)


def draw_retry_times(no_jitter, jitter, bins):
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4), sharex=True)
    for ax, x, color, name in [(axes[0], no_jitter, ROSE, "no random part"),
                               (axes[1], jitter, GREEN, "with jitter")]:
        ax.hist(x, bins=bins, color=color)
        ax.set_title(name); ax.set_ylabel("clients"); ax.set_ylim(0, 110)
    axes[1].set_xlabel("arrival of the third attempt (s)")
    _done(fig)


def draw_calls(times, log, down_until=100):
    fig, ax = plt.subplots(figsize=(10, 2.3))
    colors = {"ok": GREEN, "failed": ROSE, "skipped": PALE}
    ax.axvspan(-2.5, down_until - 2.5, color=ROSE, alpha=0.07, lw=0)
    for t, what in zip(times, log):
        ax.add_patch(plt.Rectangle((t - 2.2, 0), 4.4, 1, color=colors[what]))
    for what, color in colors.items():
        ax.plot([], [], "s", color=color, label=what)
    ax.set_xlim(-3, 158); ax.set_ylim(0, 1.6); ax.set_yticks([])
    ax.spines["left"].set_visible(False); ax.set_xlabel("seconds")
    ax.text(48, 1.2, "provider is down", ha="center", fontsize=9.5)
    ax.set_title("One call every 5 seconds", pad=24)
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 0.98), fontsize=9)
    _done(fig)


def draw_popularity(stream):
    counts = np.bincount(stream, minlength=50)
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.bar(np.arange(1, 51), counts[:50], color=BLUE, alpha=0.8)
    ax.set_xlabel("question number (first 50 of 5,000)"); ax.set_ylabel("times asked")
    ax.set_title("A few questions are asked again and again")
    _done(fig)


def draw_cache_sizes(sizes, shares):
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.semilogx(sizes, np.array(shares) * 100, "o-", color=VIOLET, lw=2)
    for s, h in zip(sizes, shares):
        ax.annotate(f"{h:.0%}", (s, h * 100), xytext=(-12, 8), textcoords="offset points")
    ax.set_ylim(0, 100); ax.set_xlabel("entries in the cache (log scale)")
    ax.set_ylabel("hit rate (%)"); ax.set_title("Each further gain needs a bigger cache")
    _done(fig)


def draw_similarity(matrix, names, counts):
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    image = ax.imshow(matrix, cmap="Purples", vmin=0, vmax=1)
    edges = np.concatenate([[0], np.cumsum(counts)])
    for edge in edges[1:-1]:
        ax.axhline(edge - 0.5, color=INK, lw=0.6); ax.axvline(edge - 0.5, color=INK, lw=0.6)
    middle = (edges[:-1] + edges[1:]) / 2 - 0.5
    ax.set_yticks(middle); ax.set_yticklabels(names)
    ax.set_xticks(middle); ax.set_xticklabels(names, rotation=45, ha="right")
    fig.colorbar(image, ax=ax, shrink=0.8, label="similarity")
    ax.set_title("Each small square compares two questions")
    _done(fig)


def draw_threshold(ths, res):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(ths, res.sum(axis=1) * 100, "o-", color=GREEN, label="hit rate")
    ax.plot(ths, res[:, 1] * 100, "o-", color=ROSE, label="wrong answers served")
    ax.set_xlabel("similarity threshold"); ax.set_ylabel("share of requests (%)")
    ax.set_title("A lower threshold buys hits and mistakes"); ax.legend()
    _done(fig)


def draw_load(rates, rows):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    axes[0].plot(rates, rows[:, 0], "o-", color=BLUE, label="p50")
    axes[0].plot(rates, rows[:, 1], "o-", color=AMBER, label="p95")
    axes[0].axhline(1.0, color=GRAY, ls=":", label="objective 1 s")
    axes[0].set_yscale("log"); axes[0].legend(); axes[0].set_title("The knee")
    axes[0].set_xlabel("requests per second")
    axes[0].set_ylabel("first token (s, log scale)")
    axes[1].plot(rates, rows[:, 2], "o-", color=BLUE, label="throughput")
    axes[1].plot(rates, rows[:, 3], "o-", color=GREEN, label="goodput")
    axes[1].set_xlabel("requests per second offered")
    axes[1].set_ylabel("requests per second done")
    axes[1].set_title("Busy is not the same as useful"); axes[1].legend()
    _done(fig)


def draw_testers(runs):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for (name, lat), color in zip(runs.items(), [ROSE, GREEN, BLUE]):
        ax.plot(np.arange(len(lat)), lat, color=color, lw=1.5, label=name)
    ax.set_xlabel("request number"); ax.set_ylabel("latency (s)")
    ax.set_title("What each tester sees"); ax.legend(fontsize=9)
    _done(fig)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. One machine, many people
#
# **Why now:** last week we counted about 7 requests in progress at once.
# Who shares the machine among them?
#
# A model works in two phases. **Prefill** reads the whole prompt once.
# **Decode** then writes one token per step (week 34).
#
# A program called an **engine** runs the model for many requests. It has three jobs:
#
# - keep a KV cache for every running request;
# - put several requests into one step (a **batch**);
# - decide who runs next.
#
# First limit: memory. The cache of one token holds a key and a value,
# for every layer and every head.

# %%
# CORE: the bytes of KV cache for one token.
def kv_bytes_per_token(layers=32, kv_heads=8, head_dim=128, bytes_per_number=2):
    return layers * 2 * kv_heads * head_dim * bytes_per_number   # 2 = key and value

per_token = kv_bytes_per_token()
print(f"cache per token: {per_token:,} bytes = {per_token / 1024:.0f} KiB")
print(f"one request of 2,048 tokens: {2048 * per_token / 1024 ** 2:.0f} MiB")

# %% [markdown]
# **Notice:** the sum is 32 × 2 × 8 × 128 × 2 = 131,072 bytes. A KiB is 1,024 bytes.
#
# **Predict.** You have 16 GiB for the cache. How many requests of 2,048 tokens fit?

# %%
# CORE: how many requests fit, for four request lengths.
lengths_tok = [512, 2048, 8192, 32768]
fits = [16 * 1024 ** 3 // (tokens * per_token) for tokens in lengths_tok]
for tokens, fit in zip(lengths_tok, fits):
    print(f"requests of {tokens:6,d} tokens: {fit:4d} fit in 16 GiB")

# %%
# PICTURE: the same four numbers.
draw_memory(lengths_tok, fits)

# %% [markdown]
# ### Keep every place full
#
# Second idea: the requests do not all need the same number of steps.
# Here are twelve requests. The machine has 4 places.

# %%
# CORE: the steps that each request needs.
LENGTHS = [3, 9, 4, 6, 2, 8, 3, 5, 7, 2, 4, 6]

# %%
# PICTURE: the twelve requests, before we run them.
draw_lengths(LENGTHS)

# %% [markdown]
# With **continuous batching**, a finished request leaves at once.
# The next one takes its place at the very next step.
#
# **Predict.** Request 1 finishes after 3 steps. The other three are still running.
# When may request 5 start: now, or when all four are finished?

# %%
# CORE: give each request, in order, to the place that is free first.
def schedule(lengths, places=4, wait_for_all=False):
    free, bars = [0] * places, []                    # step when each place is free
    for i, n in enumerate(lengths):
        if wait_for_all and i % places == 0:
            free = [max(free)] * places              # wait for the slowest of the batch
        p = free.index(min(free))
        bars.append((p, free[p], n, i + 1)); free[p] += n
    return bars, max(free)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `free` | for each place, the step when it becomes free |
# | `wait_for_all` | if True, a batch changes only when all four are done |
# | `free.index(min(free))` | the place that is free first |
# | `bars.append(...)` | remembers place, start, length and request number |

# %%
# CORE: run it, and measure how full the places were.
bars, steps = schedule(LENGTHS)
print(f"continuous batching: {steps} steps, "
      f"places used {sum(LENGTHS) / (4 * steps):.0%} of the time")

# %%
# PICTURE: who sits in which place.
draw_places(bars, steps, "Continuous batching")

# %% [markdown]
# Request 5 starts at step 3, as soon as request 1 has left.
#
# ### A run with a mistake: wait for the slowest
#
# Change one word: `wait_for_all=True`. Now four requests start and end as one group.

# %%
# CORE: the mistake.
bars, steps = schedule(LENGTHS, wait_for_all=True)
print(f"wait for the slowest: {steps} steps, "
      f"places used {sum(LENGTHS) / (4 * steps):.0%} of the time")

# %%
# PICTURE: the gray holes are places that do nothing.
draw_places(bars, steps, "Wait for the slowest")

# %% [markdown]
# The work is the same 59 steps. The group version needs 24 steps instead of 17.
# The repair is the first version, with `wait_for_all=False`.
#
# **Keep this.** An engine keeps every place full: one goes out, the next comes in.

# %% [markdown]
# ### A server you can break
#
# Now a bigger simulation, with random traffic. It is a **discrete-event simulation**:
# it keeps a clock and jumps from one engine step to the next.
#
# Requests arrive at random times, at a constant average rate (a **Poisson process**).
# Most requests are short, and a few are very long.

# %%
# CORE: arrival times, prompt lengths and output lengths.
def make_traffic(rate, seconds, seed):
    r = np.random.default_rng(seed)
    n = r.poisson(rate * seconds)
    arrive = np.sort(r.random(n) * seconds)
    prompt = np.maximum(20, r.lognormal(np.log(900), 0.7, n)).astype(int)
    output = np.maximum(5, r.lognormal(np.log(120), 0.6, n)).astype(int)
    return arrive, prompt, output

arrive, prompt, output = make_traffic(rate=4, seconds=200, seed=0)
print(f"{len(arrive)} requests, mean prompt {prompt.mean():.0f}, "
      f"mean output {output.mean():.0f} tokens")

# %%
# PICTURE: the traffic, before any server sees it.
draw_traffic(arrive, prompt, output)

# %% [markdown]
# At each step the engine does three things. It admits waiting requests while there is a
# free place. It runs one step for the whole batch. It removes the finished requests.
#
# The next cell is long, because it is one function. The table reads it.

# %%
# CORE: continuous batching. Returns time to first token and total time, in seconds.
def simulate_server(arrive, prompt, output, max_batch=32, a=0.012, b=0.00035,
                    prefill_rate=20_000):
    n, clock, nxt = len(arrive), 0.0, 0
    first, done = np.zeros(n), np.zeros(n)
    waiting, active = collections.deque(), {}       # active: request -> tokens to make
    while nxt < n or waiting or active:
        if not waiting and not active:
            clock = max(clock, arrive[nxt])         # idle: jump to the next arrival
        while nxt < n and arrive[nxt] <= clock:
            waiting.append(nxt); nxt += 1
        while waiting and len(active) < max_batch:
            i = waiting.popleft()
            clock += prompt[i] / prefill_rate       # everyone waits while it is read
            active[i] = output[i]
            first[i] = clock
        clock += a + b * len(active)                # one decode step for the batch
        for i in list(active):
            active[i] -= 1
            if active[i] <= 0:
                done[i] = clock
                del active[i]
    return first - arrive, done - arrive

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `waiting`, `active` | the line, and the requests in the batch |
# | `clock = max(...)` | nothing to do, so the clock jumps forward |
# | `while waiting and len(active) < max_batch` | fill the free places |
# | `prompt[i] / prefill_rate` | prefill time of one new prompt |
# | `a + b * len(active)` | the time of one decode step |
# | `del active[i]` | a finished request frees its place |
#
# **Predict.** A normal request writes about 120 tokens. Will half of all requests
# see their first token within 0.1 seconds?

# %%
# CORE: run the server and look at percentiles.
ttft, total = simulate_server(arrive, prompt, output)
for name, x in (("time to first token", ttft), ("total time", total)):
    p50, p95, p99 = np.percentile(x, [50, 95, 99])
    print(f"{name:>20}:  p50 {p50:5.2f}   p95 {p95:5.2f}   p99 {p99:5.2f}   "
          f"mean {x.mean():5.2f}")

# %% [markdown]
# Test a simulator on a case that you can solve by hand. One request, alone, takes its
# prompt time plus one step for each token.

# %%
# CORE: one request alone, simulated and by hand.
f, t = simulate_server(np.array([0.0]), np.array([2000]), np.array([100]))
by_hand_first = 2000 / 20_000
by_hand_total = by_hand_first + 100 * (0.012 + 0.00035)
print(f"simulated: first {f[0]:.4f}, total {t[0]:.4f}")
print(f"by hand:   first {by_hand_first:.4f}, total {by_hand_total:.4f}")

# %% [markdown]
# ## 2. How many share one machine
#
# **Why now:** the engine can batch. How many requests should share the machine?
#
# One decode step for a batch of $B$ requests takes $a + bB$ milliseconds.
# The part $a$ is paid once. The part $b$ is paid for each request. It is like a bus:
# the driver is needed once, and each person adds a little time.
#
# **Predict.** From 64 to 128 requests, how much more does the machine make:
# twice as much, about 21% more, or nothing?

# %%
# CORE: step time and tokens per second, for batches of 1 to 128.
A_MS, B_MS = 12.0, 0.35                             # example values, milliseconds
B = np.arange(1, 129)
step_ms = A_MS + B_MS * B
throughput = 1000 * B / step_ms
for b_ in (1, 32, 64, 128):
    print(f"batch {b_:3d}: step {step_ms[b_ - 1]:5.2f} ms, "
          f"{throughput[b_ - 1]:5.0f} tokens/s in total, "
          f"{1000 / step_ms[b_ - 1]:5.1f} per user")

# %%
# PICTURE: the machine's total, and the wait of one user.
draw_batch(B, throughput, step_ms, 1000 / B_MS)

# %% [markdown]
# From 64 to 128 the total grows by 21%, from 1,860 to 2,254 tokens a second.
# It can never pass the ceiling $1/b$, which is 2,857 tokens a second.
#
# A user may ask for a new token at least every 30 ms. Which is the largest batch?

# %%
# CORE: the largest batch whose step stays within 30 ms.
target_ms = 30
largest = B[step_ms <= target_ms].max()
print(f"largest batch: {largest}, step {step_ms[largest - 1]:.2f} ms")

# %% [markdown]
# Engines often wait a few milliseconds before a step, so that more requests can join.
# This wait is the **batching window**.
#
# The formula describes one step. Now let the whole server run, at 5 requests a second,
# with different largest batches.
#
# **Predict.** With a batch of at most 4, how long does the slowest twentieth wait for
# the first token: about 1 s, 10 s or 300 s?

# %%
# CORE: the same traffic, five batch limits.
arrive, prompt, output = make_traffic(5, 200, seed=2)
print("max batch   p95 first (s)   p95 total (s)   median ms per later token")
for mb in (4, 8, 16, 32, 64):
    ttft, total = simulate_server(arrive, prompt, output, max_batch=mb)
    per_tok = 1000 * (total - ttft) / output
    print(f"{mb:9d}   {np.percentile(ttft, 95):13.2f}   "
          f"{np.percentile(total, 95):13.2f}   {np.median(per_tok):10.1f}")

# %% [markdown]
# Batches of 4, 8 and 16 cannot keep up, so the line grows. Small batches give each
# user the fastest stream. But a fast stream is no help after minutes of waiting.
#
# Between 32 and 64 almost nothing changes, because at this load the batch rarely passes 32.
# The time per token also includes pauses while the engine reads another prompt.
# That is why engines cut long prompts into pieces, called **chunks**.
#
# **Keep this.** A bigger batch serves more people, and each of them more slowly.

# %% [markdown]
# ## 3. Tokens on the way
#
# **Why now:** the tokens are ready. How do they reach the customer?
#
# The server sends each token as soon as it exists. This is **streaming**.
# The server can make tokens faster than a phone takes them. So tokens wait in a **buffer**.
#
# Python's `asyncio` lets one program handle many waiting tasks. A **producer** makes
# tokens and puts them in a queue. The server side takes them out and sends them.
# Here a token is made every 1.25 ms, and the client takes one every 3 ms.
#
# `run` uses a **simulated clock**. So you get the same counts on every computer,
# and nothing really waits.
#
# The next cell is long, because it is one stream: two functions that belong together.

# %%
# CORE: a producer and a consumer that share a queue with room for `buffer` tokens.
async def produce(queue, n, stats):
    try:
        for i in range(n):
            await asyncio.sleep(0.00125)            # the model makes a token
            stats["made"] += 1
            await queue.put(f"tok{i}")              # waits here when the buffer is full
            stats["waiting"].append(queue.qsize())
        await queue.put(None)
    finally:
        stats["slot released"] = True               # runs whatever happens

async def serve(n, client_delay, leave_after=None, buffer=4, cancel=True):
    stats = {"made": 0, "sent": 0, "waiting": [], "slot released": False}
    queue = asyncio.Queue(maxsize=buffer)           # 0 means no limit
    task = asyncio.create_task(produce(queue, n, stats))
    while True:
        token = await queue.get()
        if token is None:
            break
        await asyncio.sleep(client_delay)           # the client is slow
        stats["sent"] += 1
        if leave_after is not None and stats["sent"] >= leave_after:
            break                                   # the customer closes the tab
    if cancel:
        task.cancel()                               # tell the producer to stop
        await asyncio.gather(task, return_exceptions=True)
    else:
        await asyncio.sleep(1.0)                    # nobody tells it: wait and look
    return dict(stats)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `await asyncio.sleep(0.00125)` | the time to make one token |
# | `await queue.put(...)` | adds a token; waits if the buffer is full |
# | `finally:` | frees the place in the batch, also after a stop |
# | `create_task(produce(...))` | the producer now runs beside the consumer |
# | `task.cancel()` | stops the producer |

# %%
# CORE: one function prints the counts of a run.
def report(name, s):
    print(f"{name:18s} made {s['made']:3d}, sent {s['sent']:3d}, "
          f"largest buffer {max(s['waiting']):3d}, "
          f"slot released {s['slot released']}")

# %% [markdown]
# **Predict.** 60 tokens, a buffer that holds 4. How far ahead can the producer get?

# %%
# CORE: a small buffer.
small = run(serve(60, client_delay=0.003))
report("buffer of 4", small)

# %% [markdown]
# ### A run with a mistake: a buffer without a limit
#
# One change: `buffer=0`.

# %%
# CORE: the mistake.
large = run(serve(60, client_delay=0.003, buffer=0))
report("no limit", large)

# %%
# PICTURE: the tokens that wait in the buffer, in both runs.
draw_backlog(small["waiting"], large["waiting"])

# %% [markdown]
# With a limit, the producer waits. This is **backpressure**: the slow side slows the fast
# side. Without a limit, 35 tokens pile up for one customer. Multiply that by 1,000
# customers. The repair is a limit, as in the first run.
#
# ### The customer leaves
#
# **Predict.** The answer has 200 tokens. The customer closes the tab after 10.
# About how many tokens were made: 10, 15 or 200?

# %%
# CORE: the customer leaves, and the server cancels the producer.
report("leaves after 10", run(serve(200, client_delay=0.003, leave_after=10)))

# %% [markdown]
# Only 15 tokens were made. The producer was 5 ahead: 4 in the buffer and 1 in its hand.
#
# ### A run with a mistake: nobody cancels
#
# One change: `cancel=False`. The tab is closed. Who tells the producer?

# %%
# CORE: the mistake, with a small buffer and with no limit.
report("no cancel", run(serve(200, client_delay=0.003, leave_after=10, cancel=False)))
report("no cancel, no limit", run(serve(200, client_delay=0.003, leave_after=10,
                                        buffer=0, cancel=False)))

# %% [markdown]
# With a buffer of 4, the producer waits at the full buffer and never frees its place.
# With no limit, it makes all 200 tokens for nobody. The repair is `task.cancel()`.
#
# **Keep this.** A small buffer says slow down. A closed tab says stop.

# %% [markdown]
# ## 4. More people than places
#
# **Why now:** the sale starts, and four times as many people write.
#
# **Utilization** is the share of time that a server is busy. Take one server and requests
# that arrive at random. Then the average time in the system follows a known formula:
#
# $$W=\frac{\text{service time}}{1-\text{utilization}}$$
#
# The **service time** is the time of the work itself. The formula is exact for one server,
# when arrivals are random and service times vary in the usual textbook way.

# %%
# CORE: how many times the service time, at five utilizations.
rho = [0, 0.5, 0.8, 0.9, 0.95]
factor = [1 / (1 - u) for u in rho]
for u, f in zip(rho, factor):
    print(f"utilization {u:4.0%}: time in the system = {f:4.1f} × service time")

# %%
# PICTURE: the curve behind the five points.
draw_queue_formula(rho, factor)

# %% [markdown]
# At 80% busy, a request spends 5 times its service time in the system.
#
# More people need more **replicas**, which are copies of the server. An **autoscaler**
# adds and removes copies. A new copy must load the model first: the **cold start**.
#
# Here all copies share one line. Each copy has 4 places, and a request takes 8 seconds
# on average. Every 5 seconds a **policy** says how many copies it wants.

# %%
# PICTURE: the traffic that the copies will face.
draw_burst()

# %% [markdown]
# The next cell is long, because it is one simulation. The table reads it.

# %%
# CORE: copies of the server, one line, and a policy that adds or removes copies.
def autoscale(policy, cold=90, start=3, peak=4.0, slots=4, seed=0, dt=0.5, seconds=600):
    r = random.Random(seed)
    ready, booting, calm = start, [], 0
    queue, running, latency, hist = collections.deque(), [], [], []
    cost, t = 0.0, 0.0
    while t < seconds or queue:
        rate = 0 if t >= seconds else (peak if 120 <= t < 360 else 1.0)
        for _ in range(4):                                  # random arrivals
            if r.random() < rate * dt / 4:
                queue.append((t, 8 * (0.4 + 0.6 * r.expovariate(1))))
        while running and running[0] <= t:                  # finished requests leave
            heapq.heappop(running)
        ready += sum(b <= t for b in booting)               # new copies wake up
        booting = [b for b in booting if b > t]
        while queue and len(running) < ready * slots:
            at, dur = queue.popleft()
            heapq.heappush(running, t + dur); latency.append(t + dur - at)
        if t % 5 == 0:                                      # ask the policy
            have = ready + len(booting)
            want = max(1, min(16, policy(len(queue), len(running), have)))
            if want > have:
                booting += [t + cold] * (want - have); calm = 0
            elif want < have:
                calm += 5
                if calm >= 60 and ready > 1:
                    ready -= 1; calm = 45               # remove slowly, one at a time
            else:
                calm = 0
        if t < seconds:
            cost += (ready + len(booting)) * dt / 60
        hist.append((t, ready, ready + len(booting), len(queue)))
        t += dt
        if t > 3 * seconds:
            break
    return np.array(hist), np.array(latency), cost

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `ready`, `booting` | copies that work, and copies still starting |
# | `rate = ...` | 1 request a second, 4 during the sale |
# | `want = policy(...)` | the number of copies that the policy asks for |
# | `t + cold` | the time when a new copy is ready |
# | `cost` | **replica-minutes**: copies multiplied by minutes paid |
# | `hist` | time, ready copies, ready and starting, line length |
#
# Two policies. `fixed(k)` always wants `k` copies. `reactive` wants enough copies to be
# about 75% busy with the work that it sees now.

# %%
# CORE: the two policies.
fixed = lambda k: (lambda waiting, running, have: k)
reactive = lambda waiting, running, have: math.ceil((waiting + running) / (4 * 0.75))

# %% [markdown]
# **Predict.** New copies are ordered at once when the sale starts. When does the line
# stop growing: at once, after about 90 seconds, or only when the sale ends?

# %%
# CORE: the autoscaled run with a cold start of 90 seconds.
hist, lat, cost = autoscale(reactive, cold=90, start=3)
longest = hist[:, 3].argmax()
print(f"longest line: {hist[longest, 3]:.0f} requests "
      f"at minute {hist[longest, 0] / 60:.1f}")
print(f"p95 latency {np.percentile(lat, 95):.1f} s, replica-minutes {cost:.0f}")

# %%
# PICTURE: copies and the line, with the sale shaded.
draw_one_run(hist)

# %% [markdown]
# The line grows until the new copies wake up, about 90 seconds after the order.
# The policy may ask for at most 16 copies. Small steps before the sale come from chance:
# random arrivals sometimes come close together.
#
# The lesson page has its own, simpler simulation of the copies. There the line reaches
# 146 and the p95 is 43 s. Here they are 202 and 54.6 s: two different simulations.
#
# ### A run with a mistake: no copies are added
#
# The first run below keeps 3 copies all the time.

# %%
# CORE: four policies on the same traffic.
runs = {"fixed, 3 replicas": (fixed(3), 90, 3),
        "fixed, 11 replicas": (fixed(11), 90, 11),
        "autoscaled, cold start 90 s": (reactive, 90, 3),
        "autoscaled, cold start 10 s": (reactive, 10, 3)}
results = {name: autoscale(p, cold=c, start=s) for name, (p, c, s) in runs.items()}

# %%
# CORE: one line of numbers for each.
for name, (h, lat, cost) in results.items():
    print(f"{name:28s} p50 {np.percentile(lat, 50):6.1f} s   "
          f"p95 {np.percentile(lat, 95):6.1f} s   "
          f"longest queue {h[:, 3].max():4.0f}   replica-minutes {cost:5.0f}")

# %%
# PICTURE: the four runs together.
draw_runs(results)

# %% [markdown]
# Three copies drown: the line reaches 588. Their run lasts past minute 12, because it
# goes on until the line is empty. The repair is to add copies.
# Eleven copies cope from the start and cost the most, 110 replica-minutes.
#
# The autoscaler costs less. With a 90 s cold start, its users pay for the saving by
# waiting. With a 10 s cold start, it is nearly as fast as eleven copies and cheaper.
#
# A team can also keep a few copies always ready, or refuse some requests early.
# It can also scale to zero at night. Then the first customer waits for a cold start.
#
# **Keep this.** Watch the queue, not the processor. A new copy needs minutes to wake up.

# %% [markdown]
# ## 5. Fair shares
#
# **Why now:** one customer's script takes every place. The others wait.
#
# A **rate limit** says how much each customer may send. A **token bucket** does this.
# Picture a jar of coins. Each request takes one coin. New coins arrive at a fixed rate,
# and the jar has a largest size.
#
# Here a customer sends 20 requests within one second, twice.

# %%
# CORE: the arrival times in seconds: 20 requests from second 2, and 20 from second 12.
burst = [2 + 0.05 * i for i in range(20)] + [12 + 0.05 * i for i in range(20)]

# %%
# PICTURE: the 40 requests on a time line.
draw_requests(burst)

# %% [markdown]
# The clock is passed in as `now`. That makes the class easy to test, because a test can
# choose the time.

# %%
# CORE: a token bucket.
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

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `rate`, `size` | coins added each second, and the most the jar holds |
# | `min(self.size, ...)` | adds the coins of the time that passed, up to the size |
# | `level >= cost` | enough coins: take them and say yes |
# | `return False` | not enough: say no and take nothing |
#
# **Predict.** Rate 2, size 5, two bursts of 20. How many of the 40 are allowed?

# %%
# CORE: three bucket sizes.
for size in (5, 10, 20):
    bucket = TokenBucket(rate=2, size=size)
    print(f"bucket size {size:2d}: {sum(bucket.allow(t) for t in burst)} "
          f"of {len(burst)} requests allowed")

# %%
# PICTURE: the size 5 bucket, request by request.
draw_bucket(burst, TokenBucket(rate=2, size=5))

# %% [markdown]
# Each burst sends 20 requests a second, and the bucket refills only 2 a second. So the size
# decides how many of a burst pass. With size 5, 6 pass: 5 stored coins and 1 new one.
#
# The lesson page uses three bursts, so its counts differ.
#
# For language models, limit text tokens too, not only requests. The same class does it,
# with a different `cost`.

# %%
# CORE: a request must pass both limits.
requests, words = TokenBucket(rate=2, size=10), TokenBucket(rate=1000, size=8000)
def admit(now, n_tokens):
    # ask the larger limit first: if it says no, no request coin is used
    return words.allow(now, n_tokens) and requests.allow(now)

for now, n in [(0, 500), (0, 7000), (0, 3000), (3, 3000)]:
    print(f"t = {now} s, {n:5d} tokens: {'allowed' if admit(now, n) else 'refused'}")

# %% [markdown]
# The third request is refused: only 500 of the 8,000 text tokens are left. Three seconds
# later, 3,000 more have arrived.
#
# This short version has a weakness. If `requests` refuses, the text tokens stay taken.
#
# **Keep this.** The refill sets the average. The size sets the burst.

# %% [markdown]
# ## 6. When something breaks
#
# **Why now:** the server falls over, and everybody asks again.
#
# A **retry** is a second try after a failure. Retry only failures that may go away:
# a timeout, an overload, a 429 ("too many requests") or a server error.
#
# **Backoff** means: wait longer after each failure. **Jitter** adds chance to the wait.
# The `sleep` function is passed in, so a test can record the waits without waiting.

# %%
# CORE: the wait before the next try.
class Transient(Exception):
    """A failure that may go away: timeout, overload, 429, server error."""

def backoff(attempt, base=1.0, cap=8.0, rng=random):
    return rng.uniform(0, min(cap, base * 2 ** attempt))   # full jitter

# %% [markdown]
# The upper limit of the wait doubles: 1 s, 2 s, 4 s. It never passes `cap`.

# %%
# CORE: try, wait, try again.
def call_with_retries(fn, max_attempts=4, sleep=lambda s: None, rng=random):
    for attempt in range(max_attempts):
        try:
            return fn()
        except Transient:
            if attempt == max_attempts - 1:
                raise                               # out of tries: the caller decides
            sleep(backoff(attempt, rng=rng))

# %%
# CORE: a fake provider that fails twice, then answers.
waits, outcomes = [], iter([Transient(), Transient(), "answer"])
def flaky():
    x = next(outcomes)
    if isinstance(x, Exception):
        raise x
    return x

result = call_with_retries(flaky, sleep=waits.append, rng=random.Random(1))
print("result:", result, "  waits:", [round(w, 2) for w in waits])

# %% [markdown]
# The first wait is below 1 s and the second below 2 s.
#
# A retry can repeat an action, such as a payment. Send an **idempotency key**: a name for
# the action. The server then does it only once.
#
# Retries also multiply. The app, the gateway and the library may each try 3 times.
# Then one tap can make 3 × 3 × 3 = 27 calls. Retry in one layer only.
#
# ### A run with a mistake: exactly the same wait
#
# One hundred clients fail at the same moment. Each waits exactly 1 s, then 2 s.
#
# **Predict.** When does their third attempt arrive: spread out, or all together?

# %%
# CORE: the third attempt, without and with jitter.
r = random.Random(0)
no_jitter = [1 + 2 for _ in range(100)]             # waits of exactly 1 s and 2 s
jitter = [backoff(0, rng=r) + backoff(1, rng=r) for _ in range(100)]
bins = np.arange(0, 3.6, 0.1)
print("busiest 0.1 s:",
      np.histogram(no_jitter, bins)[0].max(), "clients without jitter,",
      np.histogram(jitter, bins)[0].max(), "with")

# %%
# PICTURE: the same clients, together and spread out.
draw_retry_times(no_jitter, jitter, bins)

# %% [markdown]
# Without jitter, all 100 come back in the same tenth of a second. The server that has now
# recovered is hit by all of them again. The repair is the random part.
#
# **Keep this.** Wait longer each time, and never wait exactly as long as the others.

# %% [markdown]
# ### The switch that protects
#
# A **circuit breaker** stops calling a provider that keeps failing. It has three states:
#
# - **closed:** calls go through.
# - **open:** calls are refused at once.
# - **half open:** after a rest, one test call may go through.
#
# Our provider is down for the first 100 seconds. We call it every 5 seconds.
# The next cell is long, because it is one class.

# %%
# CORE: the circuit breaker.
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
        self.failures, self.opened_at = 0, None     # one success closes it
        return result

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `limit`, `rest` | failures in a row before it opens, and the seconds it rests |
# | `state(now)` | closed, open, or half open after the rest |
# | `raise CircuitOpen()` | refuses without calling |
# | `self.opened_at = now` | opens, or opens again after a failed test call |
# | `0, None` | a success closes the breaker |

# %%
# CORE: a provider that is down for the first 100 seconds.
def provider(now):
    if now < 100:
        raise Transient()
    return "answer"

# %%
# CORE: 32 calls, one every 5 seconds.
breaker, log, times = CircuitBreaker(), [], range(0, 160, 5)
for now in times:
    try:
        breaker.call(lambda: provider(now), now); log.append("ok")
    except CircuitOpen:
        log.append("skipped")
    except Transient:
        log.append("failed")

# %%
# CORE: count what happened.
print(collections.Counter(log))
print("first success at t =", 5 * log.index("ok"), "s")

# %%
# PICTURE: every call as one square.
draw_calls(times, log)

# %% [markdown]
# Without the breaker, all 20 calls during the outage would wait for a timeout.
# With it, 5 calls failed and 15 were skipped at once. A skipped call can use a
# **fallback** at once, such as a second provider or a plain search page.
#
# The price: recovery can be noticed up to 30 s late. Here a test call happened to fall
# at 100 s, so nothing was lost.

# %% [markdown]
# ## 7. The cheapest call is the one you do not make
#
# **Why now:** many customers ask the same things.
#
# A cache can save the whole call, or only the prefill of a shared start.
#
# | Cache | What must match | Main danger |
# |---|---|---|
# | Exact | every letter of the request | few hits |
# | Prefix (KV cache) | the start of the prompt | a changing first line spoils all |
# | Similarity (semantic) | the meaning, roughly | a wrong answer |
#
# When an **LRU** cache is full, it drops the entry that was used longest ago.
# Real questions repeat unevenly. In our draw, question number $k$ has a probability
# that is proportional to $1/k$.

# %%
# CORE: 20,000 questions, drawn from 5,000 possible ones.
rng = np.random.default_rng(0)
p = 1 / np.arange(1, 5001); p /= p.sum()
stream = rng.choice(5000, size=20_000, p=p)
print(f"question 1 is asked {np.sum(stream == 0):,} times, "
      f"question 50 is asked {np.sum(stream == 49)} times")

# %%
# PICTURE: how often each of the first 50 questions appears.
draw_popularity(stream)

# %%
# CORE: an LRU cache.
class LRUCache:
    def __init__(self, size):
        self.size, self.data = size, collections.OrderedDict()

    def get(self, key):
        if key not in self.data:
            return None
        self.data.move_to_end(key)                  # mark as recently used
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.size:
            self.data.popitem(last=False)           # drop the oldest

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `OrderedDict` | a dictionary that remembers an order |
# | `move_to_end(key)` | this entry was used now |
# | `popitem(last=False)` | removes the entry that was used longest ago |
# | `return None` | a **miss**: the answer is not stored |
#
# **Predict.** A cache of 100 entries holds 2% of the possible questions. What share of
# requests does it answer: 2%, 10% or 40%?

# %%
# CORE: the hit rate for six cache sizes.
sizes, shares = [10, 30, 100, 300, 1000, 3000], []
for size in sizes:
    cache, hits = LRUCache(size), 0
    for q in stream:
        if cache.get(q) is None:
            cache.put(q, "answer")
        else:
            hits += 1
    shares.append(hits / len(stream))
print({s: f"{h:.0%}" for s, h in zip(sizes, shares)})

# %%
# PICTURE: the hit rate against the size.
draw_cache_sizes(sizes, shares)

# %% [markdown]
# A small cache already answers a large share: 100 entries give 43%.
#
# ### A similarity cache
#
# Customers rarely type the same sentence twice. A **semantic cache** returns a stored
# answer when a new question is close enough to an old one.
#
# A real one uses sentence embeddings (week 37). As a stand-in, we count pieces of three
# letters and compare the counts. Some groups below look alike but need different answers.

# %%
# CORE: the questions, in groups with one right answer each. This cell is only data.
GROUPS = {
    "return tent": ["can i return a tent", "can i return my tent",
                    "how do i return a tent", "is it possible to return a tent"],
    "return opened tent": ["can i return an opened tent",
                           "can i return a tent i have opened",
                           "how do i return an opened tent"],
    "track order": ["where is my order", "where is my order now",
                    "how do i track my order", "can i track my order"],
    "cancel order": ["how do i cancel my order", "can i cancel my order",
                     "cancel my order please"],
    "ship canada": ["do you ship to canada", "can you ship to canada",
                    "do you deliver to canada"],
    "ship norway": ["do you ship to norway", "can you ship to norway",
                    "do you deliver to norway"],
    "wash bag": ["how do i wash a sleeping bag", "can i wash my sleeping bag",
                 "how should i wash a sleeping bag"],
    "store hours": ["what are your opening hours", "when are you open",
                    "what are your store hours"],
}
questions = [(q, g) for g, qs in GROUPS.items() for q in qs]
print(len(GROUPS), "groups,", len(questions), "questions")

# %%
# CORE: a sentence as counts of three-letter pieces, and their cosine similarity.
def embed(text):
    t = f"  {text}  "
    return collections.Counter(t[i:i + 3] for i in range(len(t) - 2))

def cosine(u, v):
    dot = sum(u[k] * v[k] for k in u)
    size_u, size_v = (sum(x * x for x in w.values()) for w in (u, v))
    return dot / math.sqrt(size_u * size_v)

# %% [markdown]
# Cosine similarity is 1 for equal counts and 0 when the two share no piece.

# %%
# PICTURE: the similarity of every pair of questions.
matrix = [[cosine(embed(x), embed(y)) for y, _ in questions] for x, _ in questions]
draw_similarity(matrix, list(GROUPS), [len(qs) for qs in GROUPS.values()])

# %% [markdown]
# Dark blocks on the diagonal are groups that share an answer. Dark blocks away from it
# are traps: two kinds of tent return, or Canada against Norway.
#
# **Predict.** Which pair is closer: "ship to canada / can you ship to canada", or
# "return a tent / return an opened tent"?

# %%
# CORE: three pairs.
pairs = [("do you ship to canada", "can you ship to canada"),
         ("do you ship to canada", "do you ship to norway"),
         ("can i return a tent", "can i return an opened tent")]
for x, y in pairs:
    print(f"{cosine(embed(x), embed(y)):.2f}   {x!r}  vs  {y!r}")

# %% [markdown]
# The last pair needs different answers and still scores 0.78. The first pair may share an
# answer and scores only a little higher, 0.83.

# %% [markdown]
# Each day starts with an empty cache. It sees every question once, in random order.

# %%
# CORE: one look in the cache. A miss is stored for next time.
embedded = [(embed(q), g) for q, g in questions]

def look_up(e, g, store, threshold):
    """Returns (was it a hit, was the stored answer the wrong one)."""
    best = max(((cosine(e, e2), g2) for e2, g2 in store), default=(0.0, None))
    if best[0] >= threshold:
        return True, best[1] != g
    store.append((e, g))                            # a miss: ask the model, remember
    return False, False

# %%
# CORE: 60 days, and the shares of right and wrong hits.
def run_similarity_cache(threshold, days=60):
    r, right, wrong = random.Random(0), 0, 0
    for _ in range(days):
        store = []
        for e, g in r.sample(embedded, len(embedded)):
            hit, wrong_hit = look_up(e, g, store, threshold)
            right += hit and not wrong_hit; wrong += wrong_hit
    n = days * len(embedded)
    return right / n, wrong / n

# %% [markdown]
# **Predict.** You lower the threshold from 0.8 to 0.7. What happens to the hit rate?
# What happens to the wrong answers?

# %%
# CORE: try many thresholds.
ths = np.arange(0.3, 1.0001, 0.05)
res = np.array([run_similarity_cache(t) for t in ths])
for t, (ok, bad) in zip(ths, res):
    if round(t * 100) % 10 == 0:
        print(f"threshold {t:.1f}: hit rate {ok + bad:5.1%}, wrong answers {bad:5.1%}")

# %%
# PICTURE: hits and mistakes rise together.
draw_threshold(ths, res)

# %% [markdown]
# From 0.8 to 0.7, the hit rate rises from 19.2% to 42.2%. The wrong answers rise from
# 0.0% to 8.4%. A dashboard that shows only the hit rate would call this an improvement.
#
# At 0.9 and above, nothing hits, because no question repeats within a day. An exact cache
# would also score zero here. Choose the threshold on pairs that a person has labeled.
# Prefer a miss to a wrong hit.
#
# **Keep this.** Close in meaning is not the same question.

# %% [markdown]
# ## 8. Promise and test
#
# **Why now:** what do we promise, and how do we find out whether it is true?
#
# A **service level objective** is a promise with a number. An example: "95% of requests
# see the first token within 1 second". We check it at the p95.
#
# One customer action may need several model calls. Each call is slow 5% of the time.
#
# **Predict.** With five calls, how often is at least one of them slow?

# %%
# CORE: the chance that at least one of several calls is slow.
for calls in (1, 2, 5):
    print(f"{calls} calls: at least one slow in {1 - 0.95 ** calls:.2%} of actions")

# %% [markdown]
# With five calls it is about 23%. So a promise for one call is too weak for a chain.
#
# ### The load test
#
# A **load test** raises the traffic step by step and records what happens. We use the
# server of section 1. **Throughput** counts finished requests a second. **Goodput** counts
# only those whose first token came within 1 second.
#
# **Predict.** Sketch the p95 of the first token against the arrival rate, from 1 to 9.

# %%
# CORE: nine arrival rates.
rates = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
rows = []
for rate in rates:
    arrive, prompt, output = make_traffic(rate, 200, seed=1)
    ttft, total = simulate_server(arrive, prompt, output)
    ok = ttft <= 1.0                                # first token within 1 second
    finished_at = (arrive + total).max()
    rows.append((np.percentile(ttft, 50), np.percentile(ttft, 95),
                 len(arrive) / finished_at, ok.sum() / finished_at))
rows = np.array(rows)

# %%
# CORE: the table of results.
print("rate   p50 first   p95 first   throughput   goodput")
for rate, (p50, p95, thr, good) in zip(rates, rows):
    print(f"{rate:4d}   {p50:8.2f}   {p95:9.2f}   {thr:10.2f}   {good:7.2f}")

# %%
# PICTURE: the knee, and the two counts.
draw_load(rates, rows)

# %% [markdown]
# Up to 5 requests a second, hardly anyone notices the load. The **knee** is at about 6:
# the p95 jumps to 2.74 s. At 7, the machine works at full speed, but fewer than 1 request a
# second is in time.
#
# So promise 5 requests a second, before the knee. The machine can finish about 6 a second,
# but then most answers start too late.
#
# ### A run with a mistake: the polite load tester
#
# Suppose the tester has 16 workers. Each sends a request, waits for the answer, and then
# sends the next. This is a **closed loop**: when the server slows down, so does the tester.
#
# An **open loop** sends at a fixed rate, whatever happens. Here the server has 8 places,
# and each request takes 2 seconds. So it can finish 4 requests a second.

# %%
# CORE: the open loop sends at a fixed rate.
def open_loop(rate, n, slots=8, service=2.0, seed=0):
    r = np.random.default_rng(seed)
    t, free, lat = 0.0, [0.0] * slots, []
    for _ in range(n):
        t += r.exponential(1 / rate)
        start = max(t, heapq.heappop(free)); heapq.heappush(free, start + service)
        lat.append(start + service - t)
    return np.array(lat)

# %% [markdown]
# `free` holds the time when each place becomes free. The latency is waiting plus service.

# %%
# CORE: the closed loop sends only when a worker is free.
def closed_loop(workers, n, slots=8, service=2.0):
    ready, free, lat = [0.0] * workers, [0.0] * slots, []
    for _ in range(n):
        t = heapq.heappop(ready)                    # this worker is free again
        start = max(t, heapq.heappop(free)); heapq.heappush(free, start + service)
        lat.append(start + service - t); heapq.heappush(ready, start + service)
    return np.array(lat)

# %% [markdown]
# **Predict.** The server is offered more than it can do. Which tester notices?

# %%
# CORE: the three testers.
testers = {"closed loop, 16 workers": closed_loop(16, 2000),
           "open loop, 90% of capacity": open_loop(3.6, 2000),
           "open loop, 110% of capacity": open_loop(4.4, 2000)}
for name, lat in testers.items():
    print(f"{name:28s} p95 {np.percentile(lat, 95):6.1f} s")
print(f"110% with twice as many requests:  p95 "
      f"{np.percentile(open_loop(4.4, 4000), 95):6.1f} s")

# %%
# PICTURE: the latency of each request, in order.
draw_testers(testers)

# %% [markdown]
# The closed loop reports a steady 4 seconds and never sees the overload. With 16 workers,
# no more than 16 requests can be in the system. At 110% the line grows for as long as the
# test runs. The repair is the open loop.
#
# Four rules for a load test:
#
# 1. Send at a fixed rate.
# 2. Use prompts of real and varied lengths.
# 3. Run long enough for the line to show itself.
# 4. Report percentiles and goodput, not only the mean.
#
# **Keep this.** Send at a fixed rate. A tester that waits hides the queue.

# %% [markdown]
# ## On your own machine
#
# With a real serving engine you start a server process and then send it HTTP requests.
# The sketch below is not run here. Check the names in your engine's documentation.
#
# ```python
# import time, json, urllib.request
#
# def first_token_time(url, payload):
#     body = json.dumps({**payload, "stream": True}).encode()
#     req = urllib.request.Request(url, data=body,
#                                  headers={"Content-Type": "application/json"})
#     t0 = time.perf_counter()
#     with urllib.request.urlopen(req, timeout=30) as resp:
#         for line in resp:
#             if line.strip():
#                 return time.perf_counter() - t0    # the first chunk of the stream
#
# # Call it from many threads at a FIXED RATE, with prompts of real and varied length.
# ```

# %% [markdown]
# ## Recap
#
# - Memory limits how many requests fit, and the batch size sets the speed of each.
# - A bounded buffer and a cancel signal stop work that nobody reads.
# - Watch the line. A new copy helps only after its cold start.
# - Bucket limits, jittered retries and breakers are small classes with a passed-in clock.
# - Count the wrong answers of a similarity cache, not only its hits.
# - Past the knee, throughput holds and goodput falls. Test with an open loop.
#
# Next: the practice notebook, where you write these parts yourself.
