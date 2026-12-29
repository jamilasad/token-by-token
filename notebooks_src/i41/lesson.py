# %% [markdown]
# # Industry week 41 · LLM product and system design
#
# Harbor is an invented shop for camping gear. The request is one sentence:
# "Add an AI assistant to the help page."
#
# On the lesson page you planned it with **single numbers**, such as 250 output tokens.
# Real requests are not all the same. Here you draw many different requests and see which
# conclusions stay true.
#
# **What this notebook builds**
#
# 1. The requirements, and the choice between a rented machine and a price per request.
# 2. The boxes of the design, and what they cost.
# 3. A cost model, then a simulation with requests of many sizes.
# 4. A latency simulation, with percentiles and parallel steps.
# 5. An honest test of a router.
# 6. A small queue, for the number of requests at once.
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
# | Blue | customers and requests |
# | Teal | the small model |
# | Amber | the strong model |
# | Green | inside a limit |
# | Rose | over a limit |
# | Violet | people |
#
# **All prices, speeds and traffic figures are invented examples.** Use your own for real work.

# %% [markdown]
# **Ideas you need from earlier weeks**
#
# - **Percentile:** the p95 is the value that 95 of 100 requests stay below.
# - **Prompting (week 36):** the prompt is all the text that the model reads.
# - **Retrieval (week 38):** a program searches first and adds what it found to the prompt.
# - **Fast inference (week 34):** a model reads the prompt first, then writes token by token.
# - **Tools and agents (week 39):** every extra step adds cost, time and risk.
# - **Bootstrap (week 27):** draw the same results again many times, to see how sure you are.

# %%
# CORE: load the libraries and set the random numbers.
import heapq

import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(41)                 # same seed, same numbers on every run
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# Next come the example values. Prices are dollars for a million tokens.
# Speeds are in seconds or in tokens per second.

# %%
# CORE: the two models and Harbor's numbers. This cell is only data.
MODELS = {
    "strong": {"price_in": 4.0, "price_out": 16.0, "wait": 0.30,
               "prefill_rate": 6000.0, "per_token": 0.020},
    "small":  {"price_in": 0.4, "price_out": 1.6, "wait": 0.15,
               "prefill_rate": 20000.0, "per_token": 0.007},
}
REQUESTS_PER_DAY = 20_000
CEILING_PER_MONTH = 4_000
FIXED_PER_DAY = 30

# %% [markdown]
# | Name | Meaning |
# |---|---|
# | `wait` | seconds before the model starts to work |
# | `prefill_rate` | tokens of the prompt read in one second |
# | `per_token` | seconds to write one token |
# | `FIXED_PER_DAY` | dollars a day for search, logs and servers |

# %% [markdown]
# ## Drawing tools (you can skip reading this cell)
#
# This long cell holds all the drawing code. Run it once and move on.

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, TEAL, AMBER, VIOLET = "#2747D4", "#0F7C8C", "#C77700", "#6B46C1"
GREEN, RED, GRAY, PALE, INK = "#17694A", "#C62F45", "#8A92A6", "#D9DCE5", "#1B1F2A"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _done(fig):
    fig.tight_layout()
    plt.show()


def draw_board(cards, verdicts=None):
    """cards: list of (label, value). verdicts: list of True or False."""
    fig, ax = plt.subplots(figsize=(10, 1.9 if verdicts is None else 2.4))
    ax.set_xlim(0, 10); ax.set_ylim(2.4 if verdicts else 1.7, 0); ax.axis("off")
    for i, (label, value) in enumerate(cards):
        x = 2 * i + 0.08
        ax.add_patch(plt.Rectangle((x, 0.45), 1.84, 1.1, fc=BLUE, alpha=0.1, lw=0))
        ax.text(x + 0.92, 0.75, label, ha="center", va="center", fontsize=9.5)
        ax.text(x + 0.92, 1.2, value, ha="center", va="center", fontsize=13,
                fontweight="bold", color=BLUE)
        if verdicts is not None:
            ok = verdicts[i]
            ax.text(x + 0.92, 1.95, "✓ met" if ok else "✗ not met", ha="center",
                    va="center", color=GREEN if ok else RED, fontweight="bold")
    ax.set_title("Harbor's five numbers")
    _done(fig)


def draw_break_even(price, machine, people, today):
    v = np.linspace(0, 400_000, 200)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(v / 1000, v * price, color=TEAL, lw=2.5, label="price per request")
    for cost, style, name in [(machine, "-", "rented machine"),
                              (machine + people, "--", "machine and people")]:
        ax.axhline(cost, color=INK if style == "-" else VIOLET, ls=style, label=name)
        ax.plot(cost / price / 1000, cost, "o", color=INK if style == "-" else VIOLET)
        ax.annotate(f"{cost / price:,.0f} a day", (cost / price / 1000, cost),
                    xytext=(8, -14), textcoords="offset points", fontsize=9.5)
    ax.axvline(today / 1000, color=BLUE, ls=":", label="Harbor today")
    ax.set_xlabel("thousands of requests per day"); ax.set_ylabel("dollars per day")
    ax.set_title("Where the flat cost wins"); ax.legend(fontsize=9)
    _done(fig)


def _money_bars(names, values, ceiling, title, xlabel):
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.4))
    ax.barh(range(len(names)), values,
            color=[GREEN if v <= ceiling else RED for v in values], alpha=0.8)
    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.012, i, f"{v:,.0f}", va="center", fontsize=9.5,
                bbox=dict(fc="white", ec="none", pad=1), zorder=3)
    ax.axvline(ceiling, color=INK, ls="--", lw=1.2,
               label=f"ceiling: {ceiling:,} dollars")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.15); ax.set_xlabel(xlabel); ax.set_title(title, pad=24)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.99), fontsize=9)
    _done(fig)


def draw_arch(names, month, ceiling):
    _money_bars(names, month, ceiling, "Cost of each design", "dollars per month")


def draw_designs(names, bills, ceiling):
    _money_bars(names, bills, ceiling, "Five ways to pay the bill", "dollars per month")


def draw_parts(names, in_part, out_part):
    fig, ax = plt.subplots(figsize=(8, 2.2))
    for i, (a, b) in enumerate(zip(in_part, out_part)):
        ax.barh(i, a, color=GRAY, label="input tokens" if i == 0 else None)
        ax.barh(i, b, left=a, color=BLUE, label="output tokens" if i == 0 else None)
        ax.text(a + b + 0.0002, i, f"input {a / (a + b):.0%}, output {b / (a + b):.0%}",
                va="center", fontsize=9.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(0, max(a + b for a, b in zip(in_part, out_part)) * 1.45)
    ax.set_xlabel("dollars for one request"); ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Which side of the bill is larger?")
    _done(fig)


def draw_sizes(n_in, n_out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
    for ax, x, top, name in [(axes[0], n_in, 10_000, "input"),
                             (axes[1], n_out, 1_500, "output")]:
        ax.hist(x, bins=np.linspace(0, top, 60), color=BLUE, alpha=0.7)
        ax.axvline(np.median(x), color=INK, label=f"median {np.median(x):,.0f}")
        ax.axvline(x.mean(), color=INK, ls="--", label=f"mean {x.mean():,.0f}")
        ax.set_xlabel(f"{name} tokens (longer requests not shown)")
        ax.set_title(f"{name.capitalize()} sizes")
        ax.legend(loc="upper right", fontsize=9)
    axes[0].set_ylabel("requests")
    _done(fig)


def draw_share_of_bill(top):
    share = np.cumsum(top) / top.sum()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(np.arange(1, len(top) + 1) / len(top) * 100, share * 100, color=BLUE, lw=2.5)
    ax.plot([0, 100], [0, 100], color=GRAY, ls=":",
            label="if all requests cost the same")
    ax.set_xlabel("% of requests, most expensive first"); ax.set_ylabel("% of the bill")
    ax.set_title("A few requests carry much of the cost")
    ax.legend(loc="upper left", fontsize=9)
    _done(fig)


def draw_waterfall(rows, limits):
    """rows: list of (name, start, seconds)."""
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for i, (name, start, d) in enumerate(rows):
        ax.barh(i, d, left=start, color=AMBER if name.startswith(("read", "write"))
                else BLUE)
        ax.text(start + d + 0.08, i, f"{d:.2f} s", va="center", fontsize=9.5,
                bbox=dict(fc="white", ec="none", pad=1), zorder=3)
    for (name, x), style in zip(limits, ["--", "-."]):
        ax.axvline(x, color=RED, ls=style, label=f"{name}: {x} s")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis(); ax.set_xlim(0, 9.2); ax.set_xlabel("seconds")
    ax.set_title("One request on paper: 6.13 s", pad=24)
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 0.99), fontsize=9)
    _done(fig)


def draw_latency(first, total):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
    for ax, x, top, limit, name in [(axes[0], first, 4, 1.5, "First word"),
                                    (axes[1], total, 25, 8.0, "Full answer")]:
        p95 = np.percentile(x, 95)
        ax.hist(x, bins=np.linspace(0, top, 60), color=BLUE, alpha=0.7)
        ax.axvline(limit, color=RED, ls="--", label=f"limit {limit} s")
        ax.axvline(p95, color=INK, label=f"p95 {p95:.2f} s")
        ax.set_title(name); ax.set_xlabel("seconds")
        ax.legend(loc="upper right", fontsize=9)
    axes[0].set_ylabel("requests")
    _done(fig)


def draw_four_ways(names, firsts, totals):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
    for ax, values, limit, name in [(axes[0], firsts, 1.5, "First word, p95"),
                                    (axes[1], totals, 8.0, "Full answer, p95")]:
        ax.barh(range(len(names)), values,
                color=[GREEN if v <= limit else RED for v in values], alpha=0.8)
        for i, v in enumerate(values):
            ax.text(v + max(values) * 0.02, i, f"{v:.2f}", va="center", fontsize=9.5,
                    bbox=dict(fc="white", ec="none", pad=1), zorder=3)
        ax.axvline(limit, color=INK, ls="--", lw=1)
        ax.set_xlim(0, max(values) * 1.2); ax.set_title(name)
        ax.set_xlabel(f"seconds (dashed line: limit {limit})")
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    _done(fig)


def draw_difficulty(difficulty, ok_small, ok_strong):
    edges = np.linspace(0, 1, 11)
    mid = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for ok, color, name in [(ok_small, TEAL, "small model"),
                            (ok_strong, AMBER, "strong model")]:
        share = [ok[(difficulty >= a) & (difficulty < b)].mean()
                 for a, b in zip(edges[:-1], edges[1:])]
        ax.plot(mid, share, "o-", color=color, label=name)
    ax.set_ylim(0, 1.05); ax.set_xlabel("difficulty (0 easy, 1 hard)")
    ax.set_ylabel("share correct"); ax.set_title("Two models on 2,000 past requests")
    ax.legend(loc="lower left")
    _done(fig)


def draw_router(curve, coin_cost, coin_quality, point, target):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(curve[:, 1], curve[:, 0], color=BLUE, lw=2.5,
            label="router, every threshold (tuning half)")
    ax.plot(coin_cost, coin_quality, color=GRAY, ls="--", label="a coin (random share)")
    ax.scatter(*point, s=70, color=RED, zorder=3,
               label="chosen threshold, test half")
    ax.axhline(target, color=INK, lw=0.8, ls=":", label=f"target {target:.0%}")
    ax.set_xlabel("dollars per 1,000 requests"); ax.set_ylabel("share correct")
    ax.set_title("What the router buys"); ax.legend(loc="lower right", fontsize=9)
    _done(fig)


def draw_in_progress(arrivals, durations, minutes, average):
    times = np.concatenate([arrivals, arrivals + durations])
    steps = np.concatenate([np.ones(len(arrivals)), -np.ones(len(arrivals))])
    order = np.argsort(times)
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    ax.step(times[order] / 60, np.cumsum(steps[order]), where="post", color=BLUE, lw=0.9)
    ax.axhline(average, color=INK, ls="--", label=f"average {average:.1f}")
    ax.set_xlim(0, minutes); ax.set_ylim(0, 25)
    ax.set_xlabel("minutes at the peak rate"); ax.set_ylabel("requests at once")
    ax.set_title("The number in progress moves around its average")
    ax.legend(loc="upper right", fontsize=9)
    _done(fig)


def draw_slots(slots, waiting):
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    ax.bar(slots, np.array(waiting) * 100, color=BLUE, alpha=0.8)
    for s, w in zip(slots, waiting):
        ax.text(s, w * 100 + 2, f"{w:.0%}", ha="center", fontsize=9)
    ax.set_xticks(slots); ax.set_ylim(0, 112); ax.set_xlabel("slots")
    ax.set_ylabel("% of requests that wait")
    ax.set_title("A few more slots, a much shorter queue")
    _done(fig)


def draw_sensitivity(moves, centre):
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    for y, (key, a, b) in enumerate(moves):
        ax.barh(y, a, color=GRAY, label="30% lower" if y == 0 else None)
        ax.barh(y, b, color=BLUE, label="30% higher" if y == 0 else None)
    words = {"requests": "requests per day", "n_in": "input tokens",
             "n_out": "output tokens", "strong_share": "strong share",
             "hit": "cache hit rate", "fixed": "fixed cost"}
    ax.set_yticks(range(len(moves))); ax.set_yticklabels([words[m[0]] for m in moves])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel(f"change in dollars per month (base {centre:,.0f})")
    ax.set_title("Which guess moves the bill?"); ax.legend(loc="lower right", fontsize=9)
    _done(fig)


print("Drawing tools are ready.")

# %% [markdown]
# ## 1. Ask before you build
#
# **Why now:** one sentence is not a task. Six questions turn it into one.
#
# | Question | Harbor's answer (examples) |
# |---|---|
# | Who uses it, and for which tasks? | product questions, order status, returns |
# | What counts as good? | 90% of answers judged right; never promise a refund against the rules |
# | How fast? | first word within 1.5 s, full answer within 8 s, for 95% of requests |
# | What may it cost? | 4,000 dollars a month |
# | Which data does it touch? | names and orders; no payment details in prompts |
# | How much traffic? | 20,000 requests a day; the peak hour is 5 times the average |
#
# **Predict.** Which wish can fail a test: "a helpful assistant", "90% of the answers are
# right" or "a modern design"?

# %%
# CORE: five numbers that can fail. This cell is only data.
CARDS = [("good answers", "90%"), ("first word", "1.5 s"), ("full answer", "8 s"),
         ("cost per month", "$4,000"), ("requests a day", "20,000")]
for label, value in CARDS:
    print(f"{label:>15}: {value}")

# %%
# PICTURE: the five numbers. They stay with us to the end.
draw_board(CARDS)

# %% [markdown]
# **Keep this.** Write a number for each wish. A wish without a number cannot fail,
# and it cannot succeed. The second wish above is the only one that can fail.
#
# The **success metric** is the one number that says whether the product worked. For Harbor
# it is problems solved without a person, where the customer does not return within 3 days.
#
# **Guardrails** are numbers that must not get worse, such as broken rules. The **baseline**
# is what happens today, without the assistant.
#
# > Before you design, read one hundred real requests by hand. You learn the real tasks,
# > the lengths and the strange cases.

# %% [markdown]
# ## 2. Who answers: rent the answer or the machine
#
# **Why now:** we know what is needed. Now someone must answer.
#
# With a **hosted** model you pay for each request. With **open weights** you rent a machine
# and run the model yourself. The first thing to know is the price of one request.
#
# $$\text{cost of one call}=\frac{n_{in}\,p_{in}+n_{out}\,p_{out}}{10^6}$$
#
# $n$ is a number of tokens and $p$ is a price for a million tokens. A Harbor request has
# 1,800 tokens in and 250 tokens out.

# %%
# CORE: dollars for one call. n_in and n_out may be numbers or arrays.
def call_cost(model, n_in, n_out):
    m = MODELS[model]
    return (n_in * m["price_in"] + n_out * m["price_out"]) / 1e6

for name in MODELS:
    print(f"{name:>6}: {call_cost(name, 1800, 250):.5f} dollars per request")

# %% [markdown]
# **Notice:** the small model is ten times cheaper for the same request.
#
# A rented machine costs the same when it is busy and when it is idle. Say it costs
# 60 dollars a day, and it serves the small model.
#
# **Predict.** How many requests a day make the machine cheaper: 20,000, 53,600 or 500,000?

# %%
# CORE: where the flat cost meets the price per request.
machine_per_day = 60.0                          # example value
people_per_day = 300.0                          # example: someone must run the machine
price = call_cost("small", 1800, 250)
break_even = machine_per_day / price
with_people = (machine_per_day + people_per_day) / price
print(f"break-even, machine only:       {break_even:9,.0f} requests a day")
print(f"break-even, machine and people: {with_people:9,.0f} requests a day")

# %%
# PICTURE: the rising line against the two flat lines.
draw_break_even(price, machine_per_day, people_per_day, REQUESTS_PER_DAY)

# %% [markdown]
# **Notice:** Harbor, at 20,000 requests a day, is far left of both points. The hosted model
# is cheaper. One machine must also be able to carry the volume. Section 7 shows how to check.
#
# You can also **buy** a finished product, **build** on an existing model, or **fine-tune**
# one (weeks 29 and 30).
#
# | Choice | When |
# |---|---|
# | Buy | many companies have the same task |
# | Build | the value is in your data and your steps |
# | Fine-tune | prompting is not enough, and the gap is in how the model behaves |
#
# Prices and stock change every day. Those facts belong in retrieval, not in fine-tuning.
# Look for the cheapest model that is good enough, not the best model.

# %% [markdown]
# ## 3. Draw the boxes, one requirement at a time
#
# **Why now:** we know who answers. Which parts stand around the model?
#
# Six patterns, from the smallest one:
#
# 1. **Single call:** one prompt, one answer.
# 2. **Fixed chain:** several calls in an order that your code decides.
# 3. **Retrieval:** search first, then answer from what was found (week 38).
# 4. **Router:** a cheap first step sends each request to a fitting model.
# 5. **Agent:** the model chooses the next tool in a loop (week 39).
# 6. **Person in the loop:** a person approves or takes over.
#
# Harbor grows from pattern 1. Search adds 1,500 tokens to the prompt. A router adds one
# small call, then sends 30% of requests to the strong model. An order lookup adds a call
# for 30% of requests.

# %%
# CORE: dollars for one request in each design.
single = call_cost("strong", 300, 250)
search_cost = call_cost("strong", 1800, 250)
route = call_cost("small", 200, 5)              # the router's own small call
mix = 0.3 * search_cost + 0.7 * call_cost("small", 1800, 250)
lookup = 0.3 * call_cost("strong", 1800, 30) + 0.7 * call_cost("small", 1800, 30)
designs_per_call = {"single call": single, "with search": search_cost,
                    "with router": route + mix,
                    "with order lookup": route + mix + 0.3 * lookup}

# %% [markdown]
# | Line | What it counts |
# |---|---|
# | `single` | 300 tokens in, 250 out, on the strong model |
# | `search_cost` | the same, with 1,500 tokens of found text added |
# | `route` | the call that decides where a request goes |
# | `mix` | 30% on the strong model and 70% on the small one |
# | `0.3 * lookup` | one more call of 30 output tokens, for 30% of requests |
#
# **Predict.** A router is one more box and one more call. Does the cost go up, go down
# or stay the same?

# %%
# CORE: the monthly cost of each design, with 900 dollars for the fixed part.
month = {n: c * REQUESTS_PER_DAY * 30 + 30 * FIXED_PER_DAY
         for n, c in designs_per_call.items()}
for n, c in designs_per_call.items():
    print(f"{n:<18} {1000 * c:6.2f} dollars per 1,000 requests   "
          f"{month[n]:6,.0f} per month")

# %%
# PICTURE: the designs against the ceiling.
draw_arch(list(month), list(month.values()), CEILING_PER_MONTH)

# %% [markdown]
# **Notice:** the router adds a box and the cost **falls**. It goes from 11.20 to 4.23
# dollars for 1,000 requests. Most requests move to the cheap model.
#
# The single call costs 20 dollars more than the ceiling. It also knows nothing about
# Harbor's rules, so it is not a way out.
#
# A person and a fallback path change no number here. They decide what happens on a bad day.
#
# Suppose the provider is down for ten minutes and there is no fallback.

# %%
# CORE: how many customers see an error in ten minutes of outage.
per_second = REQUESTS_PER_DAY / 86_400          # 86,400 seconds in a day
print(f"{per_second:.2f} requests per second on average")
print(f"{per_second * 600:.0f} customers see an error in 10 minutes")

# %% [markdown]
# With a fallback, those 139 customers get plain search results instead of an error.
#
# **Keep this.** Start with the smallest design. Each requirement must earn its own box.

# %% [markdown]
# ## 4. The bill
#
# **Why now:** the boxes are drawn. What do they cost, for a whole month?
#
# $$\text{month}=30\,\bigl(N(1-h)\,[m\,c_{strong}+(1-m)\,c_{small}]+F\bigr)$$
#
# $N$ is requests per day. $h$ is the share answered from a **cache** of earlier answers.
# $m$ is the share that goes to the strong model. $F$ is the fixed cost per day.

# %%
# CORE: dollars per month for one design.
def monthly_cost(requests=REQUESTS_PER_DAY, n_in=1800, n_out=250, strong_share=1.0,
                 hit=0.0, fixed=FIXED_PER_DAY, days=30):
    per_call = (strong_share * call_cost("strong", n_in, n_out)
                + (1 - strong_share) * call_cost("small", n_in, n_out))
    return days * (requests * (1 - hit) * per_call + fixed)

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `per_call = ...` | the average cost of one call, over both models |
# | `requests * (1 - hit)` | requests that need a model call |
# | `+ fixed` | the fixed cost of one day |
# | `days * ...` | one month |
#
# **Predict.** Everything goes to the strong model. Is Harbor inside 4,000 dollars?

# %%
# CORE: compare five designs with the ceiling.
designs = {"everything on the strong model": dict(),
           "strong model, prompt cut to 1,000": dict(n_in=1000),
           "30% strong, 70% small": dict(strong_share=0.3),
           "30% strong, 10% served from cache": dict(strong_share=0.3, hit=0.1),
           "everything on the small model": dict(strong_share=0.0)}
bills = {name: monthly_cost(**settings) for name, settings in designs.items()}
for name, c in bills.items():
    verdict = "ok" if c <= CEILING_PER_MONTH else "over the ceiling"
    print(f"{name:36s} {c:8,.0f} dollars   {verdict}")

# %%
# PICTURE: the five bills.
draw_designs(list(bills), list(bills.values()), CEILING_PER_MONTH)

# %% [markdown]
# **Notice:** routing passes easily. A shorter prompt helps, but it is not enough alone.
# The cost says nothing about quality yet. Section 6 tests that.
#
# **Predict.** One output token costs four times as much as one input token. Which side
# of the bill is larger for a request with 1,800 in and 250 out?

# %%
# CORE: the two sides of the cost of one request.
in_part = [call_cost(name, 1800, 0) for name in MODELS]
out_part = [call_cost(name, 0, 250) for name in MODELS]
for name, a, b in zip(MODELS, in_part, out_part):
    print(f"{name:>6}: input {a:.5f}   output {b:.5f}   input share {a / (a + b):.0%}")

# %%
# PICTURE: input and output, side by side in one bar.
draw_parts(list(MODELS), in_part, out_part)

# %% [markdown]
# **Notice:** the input side is larger, 64%, because there are many more input tokens.
#
# ### Requests are not all the same size
#
# Token counts cannot be negative, and a few requests are very long. A common stand-in
# for such data is the **lognormal** distribution. It is $e$ to the power of a normal
# random number. We choose the **median** (the middle value) and the spread.

# %%
# CORE: draw n request sizes: tokens in and tokens out.
def sample_sizes(n, rng, median_in=1800, spread_in=0.7, median_out=250, spread_out=0.6):
    n_in = rng.lognormal(np.log(median_in), spread_in, n)
    n_out = rng.lognormal(np.log(median_out), spread_out, n)
    return np.maximum(1, n_in.round()), np.maximum(1, n_out.round())

# %% [markdown]
# `np.maximum(1, ...)` makes sure that every request has at least one token.

# %%
# CORE: one day of 20,000 requests.
n_in, n_out = sample_sizes(REQUESTS_PER_DAY, rng)
for label, x in [("input", n_in), ("output", n_out)]:
    print(f"{label:>6} tokens:  median {np.median(x):6,.0f}   mean {x.mean():6,.0f}"
          f"   p95 {np.percentile(x, 95):6,.0f}   max {x.max():8,.0f}")

# %%
# PICTURE: the sizes of one day.
draw_sizes(n_in, n_out)

# %% [markdown]
# **Notice:** the mean is well above the median, because a few long requests pull it up.
#
# ### A mistake: budget for the typical request
#
# **Predict.** A budget uses the typical request, 1,800 in and 250 out. Is the real bill
# for these 20,000 requests per day higher, lower or the same?

# %%
# CORE: the mistake: price the typical request only.
budget = 30 * REQUESTS_PER_DAY * call_cost("strong", 1800, 250)
cost = call_cost("strong", n_in, n_out)        # the cost of each simulated request
actual = 30 * cost.sum()
print(f"budget built from the typical request: {budget:8,.0f} dollars per month")
print(f"simulated bill:                        {actual:8,.0f} dollars per month"
      f"  ({actual / budget - 1:+.0%})")

# %% [markdown]
# **What went wrong:** the real bill is 25% above the budget. The bill adds up every
# request, so it follows the **mean**, not the typical one.

# %%
# CORE: the repair: change one line, and use the mean sizes.
budget = 30 * REQUESTS_PER_DAY * call_cost("strong", n_in.mean(), n_out.mean())
print(f"budget built from the mean request:    {budget:8,.0f} dollars per month")

# %% [markdown]
# Now the budget and the simulated bill are the same. The fixed cost is left out of both.
#
# How much of the bill comes from the most expensive requests?

# %%
# CORE: sort the costs and add up the top tenth.
top = np.sort(cost)[::-1]                       # most expensive first
share = top[:len(top) // 10].sum() / top.sum()
print(f"the most expensive 10% of requests make up {share:.0%} of the bill")

# %%
# PICTURE: the share of the bill, from the most expensive request down.
draw_share_of_bill(top)

# %% [markdown]
# A common suggestion is to **cap** the input, which means to cut every longer prompt.
#
# **Predict.** A cap of 5,000 tokens. Does it save about 4%, 20% or 40%?

# %%
# CORE: the bill with three caps.
for cap in [None, 8000, 5000, 3000]:
    capped = n_in if cap is None else np.minimum(n_in, cap)
    affected = 0 if cap is None else (n_in > cap).mean()
    bill = 30 * call_cost("strong", capped, n_out).sum()
    print(f"cap on input: {str(cap):>5}   bill {bill:7,.0f}"
          f"   requests affected {affected:.1%}")

# %% [markdown]
# Less than you might expect. A cap of 5,000 touches 7% of requests and saves about 4%.
# The long tail is thin, and the cap does not touch output tokens.
#
# **Keep this.** Cost is tokens times price, times requests. Do the sum before you build.

# %% [markdown]
# ## 5. Where the seconds go
#
# **Why now:** the price can fit. Is the answer fast enough?
#
# First, one request **on paper**, with single numbers. Search and the safety check run one
# after the other. The model reads the prompt, then writes 250 tokens.

# %%
# CORE: the steps of one request on the strong model, in seconds.
m = MODELS["strong"]
steps = [("network", 0.08), ("safety check", 0.25), ("search", 0.20),
         ("read prompt", m["wait"] + 1800 / m["prefill_rate"]),
         ("write 250 tokens", 250 * m["per_token"])]
start = np.cumsum([0] + [d for _, d in steps])
rows = [(name, s, d) for (name, d), s in zip(steps, start)]
first_paper = start[-2] + m["per_token"]
print(f"first word {first_paper:.2f} s   full answer {start[-1]:.2f} s")

# %%
# PICTURE: the request as a waterfall.
draw_waterfall(rows, [("first word limit", 1.5), ("full answer limit", 8.0)])

# %% [markdown]
# **Notice:** on paper both limits are met: 1.15 s against 1.5 s, and 6.13 s against 8 s.
# Writing is by far the longest step.
#
# Now every step takes a random time, and every request has its own size. A **p95** is the
# time that 95 of 100 requests beat.
#
# This function is long, because it is one simulation. A table after it reads it.

# %%
# CORE: random durations for n requests: each step, the first word and the total.
def simulate_latency(n, rng, model="strong", parallel=False, tool_calls=0):
    m = MODELS[model]
    n_in, n_out = sample_sizes(n, rng)

    def noisy(median, spread):                  # random times around a median
        return rng.lognormal(np.log(median), spread, n)

    step = {"app": noisy(0.08, 0.3), "check": noisy(0.25, 0.4),
            "search": noisy(0.20, 0.5)}
    both = (np.maximum(step["check"], step["search"]) if parallel
            else step["check"] + step["search"])
    before = step["app"] + both
    for k in range(tool_calls):
        step[f"tool {k + 1}"] = (noisy(m["wait"], 0.5) + n_in / m["prefill_rate"]
                                 + 25 * m["per_token"] + noisy(0.30, 0.6))
        before = before + step[f"tool {k + 1}"]
        n_in = n_in + 200                       # a tool result lengthens the prompt
    step["read prompt"] = noisy(m["wait"], 0.5) + n_in / m["prefill_rate"]
    step["write"] = n_out * m["per_token"]
    first = before + step["read prompt"] + m["per_token"]
    return step, first, before + step["read prompt"] + step["write"]

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `sample_sizes(n, rng)` | gives each request its token counts |
# | `noisy(median, spread)` | random seconds around a median, for each request |
# | `np.maximum(check, search)` | in parallel, the slower of the two decides |
# | `for k in range(tool_calls)` | a tool call adds a model turn and the tool's own time |
# | `first` | everything before writing, plus one token |

# %%
# CORE: 20,000 requests on the strong model.
step, first, total = simulate_latency(20_000, np.random.default_rng(1))
print(f"{'step':>12}   p50     p95")
for name, d in step.items():
    print(f"{name:>12}  {np.percentile(d, 50):5.2f}   {np.percentile(d, 95):5.2f}")
for name, d, limit in [("FIRST WORD", first, 1.5), ("TOTAL", total, 8.0)]:
    print(f"{name:>12}  {np.percentile(d, 50):5.2f}   {np.percentile(d, 95):5.2f}"
          f"   limit {limit} at p95")

# %%
# PICTURE: the spread of the first word and of the full answer.
draw_latency(first, total)

# %% [markdown]
# **Notice:** on paper the full answer takes 6.13 s. At p95 it takes 14.59 s, and the first
# word 2.03 s. Both limits are broken.
#
# On paper each step has one number. Here the sizes and the times vary. A promise about
# p95 must be checked at p95.
#
# ### Percentiles do not add up
#
# **Predict.** Add the p95 of every step. Is that more or less than the p95 of the total?

# %%
# CORE: sum of the steps' p95, and the p95 of the whole request.
sum_of_p95 = sum(np.percentile(d, 95) for d in step.values())
p95_of_sum = np.percentile(total, 95)
print(f"sum of the steps' p95 values: {sum_of_p95:.2f} s")
print(f"p95 of the total:             {p95_of_sum:.2f} s")

# %% [markdown]
# It is rare for every step to be slow in the same request. So adding p95 values gives too
# much. The gap is small here, because one step, writing, decides most of the total.

# %%
# CORE: the same comparison for the steps before the first word.
early = [step[k] for k in ("app", "check", "search", "read prompt")]
added = sum(np.percentile(d, 95) for d in early)
print(f"before the first word:  sum of p95 = {added:.2f} s,  "
      f"p95 of the sum = {np.percentile(sum(early), 95):.2f} s")

# %% [markdown]
# ### Four changes, and what they do to the time
#
# **Predict.** Which change helps the first word, and which one helps the full answer?

# %%
# CORE: the p95 of first word and total, for one setting.
def p95s(**settings):
    _, f, t = simulate_latency(20_000, np.random.default_rng(1), **settings)
    return np.percentile(f, 95), np.percentile(t, 95)

# %%
# CORE: the baseline and four changes.
ways = {"baseline": {}, "check and search in parallel": dict(parallel=True),
        "small model": dict(model="small"),
        "small model and parallel": dict(model="small", parallel=True),
        "baseline plus one tool call": dict(tool_calls=1)}
results = {name: p95s(**kw) for name, kw in ways.items()}
for name, (f, t) in results.items():
    print(f"{name:30s} first word p95 {f:5.2f} s   total p95 {t:5.2f} s")

# %%
# PICTURE: the five settings against the two limits.
draw_four_ways(list(results), [r[0] for r in results.values()],
               [r[1] for r in results.values()])

# %% [markdown]
# **Notice:** running steps in parallel saves about 0.2 s on both. Only a faster model or
# a shorter answer moves the total much. One tool call costs far more than parallel steps save.
#
# **Keep this.** The user waits for the first word. Show it early, and keep the answer short.

# %% [markdown]
# ## 6. Who gets the hard questions?
#
# **Why now:** the small model is cheap and the strong one is good. Can we have both?
#
# A **router** guesses how hard a request is. Hard ones go to the strong model. Suppose the
# team sent 2,000 past requests to **both** models and judged every answer. This is a
# **paired** data set. It lets us try any routing rule without running a model again.
#
# The page's simulator has 600 other requests, so its numbers differ a little.

# %%
# CORE: a made-up set of 2,000 judged requests.
rng = np.random.default_rng(7)
n = 2000
difficulty = rng.random(n) ** 1.3               # hidden: the router never sees this
router_score = difficulty + 0.15 * rng.normal(size=n)     # what the router guesses
ok_small = rng.random(n) < 0.97 - 0.75 * difficulty ** 1.5
ok_strong = rng.random(n) < 0.98 - 0.28 * difficulty ** 2
cost_small = call_cost("small", 1800, 250)
cost_strong = call_cost("strong", 1800, 250)

# %% [markdown]
# `ok_small` and `ok_strong` are True where the answer was right. The router sees only
# `router_score`, which is the difficulty plus a random error.

# %%
# PICTURE: how often each model is right, by difficulty.
draw_difficulty(difficulty, ok_small, ok_strong)

# %% [markdown]
# **Notice:** on easy requests the two models are close. On hard ones the small model fails
# far more often.

# %%
# CORE: each model alone.
for name, ok, c in [("small", ok_small, cost_small),
                    ("strong", ok_strong, cost_strong)]:
    print(f"{name:>6} model alone: {ok.mean():.1%} correct at {1000 * c:.2f}"
          f" dollars per 1,000")

# %%
# CORE: the quality and cost of one routing rule, on the requests in idx.
def replay(use_strong, idx):
    u = use_strong[idx]
    quality = np.where(u, ok_strong[idx], ok_small[idx]).mean()
    return quality, 1000 * np.where(u, cost_strong, cost_small).mean()

# %% [markdown]
# `np.where` takes the strong model's result where `u` is True, else the small model's.
#
# The one setting is the **threshold**: above this score, use the strong model. We choose it
# on one half of the data and report it on the other half (week 15).

# %%
# CORE: every threshold on the first half. Keep the cheapest one that reaches 85%.
tune, test = np.arange(0, n // 2), np.arange(n // 2, n)
thresholds = np.linspace(-0.4, 1.5, 80)
curve = np.array([replay(router_score > t, tune) for t in thresholds])
target = 0.85
meets = np.where(curve[:, 0] >= target)[0]
best = meets[curve[meets, 1].argmin()]
print(f"chosen: threshold {thresholds[best]:.2f} (quality {curve[best, 0]:.1%} there)")

# %% [markdown]
# **Predict.** The rule reaches 85% on the first half. Will it reach 85% on the second half?

# %%
# CORE: the same rule on the second half.
q, c = replay(router_score > thresholds[best], test)
share_strong = (router_score[test] > thresholds[best]).mean()
print(f"on the test half:  quality {q:.1%} at {c:.2f} dollars per 1,000")
print(f"sent to the strong model: {share_strong:.0%}")

# %% [markdown]
# No. The threshold looked best on the first half, so its score there was too kind. The
# second half gives the honest number, and it is below the 85% target. Aim a few points
# higher when tuning, or collect more judged requests.
#
# One number is still not enough. A **coin** can send the same share of requests to the
# strong model at random. A router is useful only if it beats that coin.
#
# A **bootstrap** (week 27) draws the test requests again 1,000 times, with repeats. The
# middle 95% of the results is the **95% interval**.

# %%
# CORE: router minus coin, per request, with a bootstrap interval.
def bootstrap_gain(threshold, idx, rng, rounds=1000):
    use = router_score > threshold
    share = use[idx].mean()
    random_quality = share * ok_strong + (1 - share) * ok_small    # the coin, expected
    routed = np.where(use, ok_strong, ok_small)
    diff = routed[idx].astype(float) - random_quality[idx]
    samples = diff[rng.integers(0, len(idx), (rounds, len(idx)))].mean(axis=1)
    return diff.mean(), np.percentile(samples, [2.5, 97.5])

# %%
# CORE: the gain of the chosen rule.
gain, (lo, hi) = bootstrap_gain(thresholds[best], test, np.random.default_rng(0))
print(f"router minus coin, at equal cost: {gain:+.1%}"
      f"  (95% interval {lo:+.1%} to {hi:+.1%})")

# %%
# PICTURE: the router's curve, the coin and the chosen point.
draw_router(curve, [1000 * cost_small, 1000 * cost_strong],
            [ok_small[tune].mean(), ok_strong[tune].mean()], (c, q), target)

# %% [markdown]
# **Notice:** the whole interval is above zero, so the router beats a coin here. If it had
# included zero, you could not say that, and the box would not belong in the design.
#
# **Keep this.** A router is worth something only if it beats a coin.

# %% [markdown]
# ## 7. How many requests at once, and what breaks
#
# **Why now:** it works for one request. Now 20,000 people come.
#
# **Little's law** gives the average number in progress. It is requests per second times
# seconds for each request. We use the peak rate, 5 times the average.

# %%
# CORE: the peak rate and the durations of 20,000 requests.
peak_rate = 5 * REQUESTS_PER_DAY / 86_400
_, _, durations = simulate_latency(20_000, np.random.default_rng(2))
print(f"peak arrivals: {peak_rate:.2f} per second,  "
      f"mean duration {durations.mean():.2f} s")
print(f"Little's law: {peak_rate * durations.mean():.1f} requests in progress"
      f" on average at the peak")

# %% [markdown]
# The page uses 6 seconds and gets about 7. Here the mean duration is 7.30 s, so the
# average is 8.4.
#
# A system has a fixed number of **slots**, the requests that it can work on at once.
# Requests arrive at random times. Each takes a free slot, or waits in line.
#
# This function is long, because it is one simulation.

# %%
# CORE: a queue: each request waits for the slot that is free first.
def simulate_queue(rate, durations, slots, rng):
    arrivals = np.cumsum(rng.exponential(1 / rate, len(durations)))
    free_at = [0.0] * slots                     # when each slot becomes free
    heapq.heapify(free_at)
    waits = np.empty(len(durations))
    for i, (a, d) in enumerate(zip(arrivals, durations)):
        start = max(a, heapq.heappop(free_at))  # the earliest free slot
        waits[i] = start - a
        heapq.heappush(free_at, start + d)
    return waits, arrivals

# %% [markdown]
# | Code | What it does |
# |---|---|
# | `rng.exponential(...)` | random gaps between arrivals |
# | `free_at` | for each slot, the time when it becomes free |
# | `heapq.heappop` | takes the slot that is free first |
# | `start - a` | how long this request waited |
# | `heapq.heappush` | puts the slot back with its new free time |

# %%
# CORE: with 200 slots nobody waits. Watch the number in progress.
waits, arrivals = simulate_queue(peak_rate, durations, 200, np.random.default_rng(3))
in_progress = durations.sum() / arrivals[-1]    # busy seconds / all seconds
print(f"measured average in progress: {in_progress:.2f}"
      f"    rate x duration: {peak_rate * durations.mean():.2f}")

# %%
# PICTURE: the first 30 minutes of the peak.
draw_in_progress(arrivals, durations, 30, peak_rate * durations.mean())

# %% [markdown]
# **Notice:** the measured average agrees with Little's law. The number at one moment is
# often above it.
#
# **Predict.** The average is 8.4. You buy 9 slots. What share of requests has to wait:
# about 5%, 30% or 80%?

# %%
# CORE: try 8 to 16 slots.
print("slots  busy   share that waits   p95 wait")
slot_list, waiting = list(range(8, 17)), []
for slots in slot_list:
    waits, _ = simulate_queue(peak_rate, durations, slots, np.random.default_rng(3))
    busy = peak_rate * durations.mean() / slots
    waiting.append((waits > 0).mean())
    print(f"{slots:5d}  {busy:4.0%}   {waiting[-1]:10.0%}"
          f"        {np.percentile(waits, 95):7.2f} s")

# %%
# PICTURE: the share that waits, for each number of slots.
draw_slots(slot_list, waiting)

# %% [markdown]
# With 9 slots, 79% of requests wait. With 12, 18% wait. With 15, only 3% wait.
# Near 100% busy the line grows without limit, even though there is a slot for everyone
# on average. Next week's topic is serving, and this curve is its main actor.
#
# **Keep this.** Requests at once = requests per second × seconds for each. Plan for more slots than that.

# %% [markdown]
# ### What breaks
#
# | Failure | How you notice it | What the system does |
# |---|---|---|
# | Provider down or slow | timeouts, errors | second provider, then search results |
# | Search finds nothing good | low scores | say so and offer a person |
# | Output has the wrong format | a format check | one retry, then a safe default |
# | Agent goes in circles | a step counter | a hard limit, then a person |
# | Sure and wrong answer | only by tests and reports | show sources; approve costly actions |
#
# ### Which guess should you check first?
#
# Every input to the budget was a guess. Change each one by 30% down and 30% up, one at a
# time, and see how far the bill moves.

# %%
# CORE: move each guess by 30% and record the change in dollars.
base = dict(requests=20_000, n_in=1800, n_out=250, strong_share=0.3, hit=0.1, fixed=30)
centre = monthly_cost(**base)
moves = []
for key in base:
    costs = []
    for f in (0.7, 1.3):
        changed = base.copy()              # the same guesses, with one of them changed
        changed[key] = base[key] * f
        costs.append(monthly_cost(**changed))
    moves.append((key, costs[0] - centre, costs[1] - centre))
moves.sort(key=lambda move: abs(move[2] - move[1]))

# %%
# PICTURE: the widest bar is the guess to measure first.
draw_sensitivity(moves, centre)

# %% [markdown]
# **Notice:** the number of requests and the strong share matter most, then the input
# tokens. The cache hit rate hardly matters at these values. A week spent on the cache
# would be a week in the wrong place.
#
# ### The final check
#
# Now use one design: small and strong models, with check and search in parallel, and 30%
# of requests on the strong one.

# %%
# CORE: the times of the mixed design.
_, first_small, total_small = simulate_latency(20_000, np.random.default_rng(5),
                                               model="small", parallel=True)
_, first_strong, total_strong = simulate_latency(20_000, np.random.default_rng(6),
                                                 model="strong", parallel=True)
pick = np.random.default_rng(8).random(20_000) < 0.3         # who gets the strong one
first_mix = np.where(pick, first_strong, first_small)
total_mix = np.where(pick, total_strong, total_small)

# %% [markdown]
# `pick` is True for about 30% of requests. Those take the strong model's times.
# The next cell uses the mean sizes, because the bill follows the mean.

# %%
# CORE: the bill with mean sizes, then the three checks.
size = np.random.default_rng(9)
mean_in, mean_out = (x.mean() for x in sample_sizes(200_000, size))
bill = monthly_cost(n_in=mean_in, n_out=mean_out, strong_share=0.3, hit=0.1)
p95_first, p95_total = np.percentile(first_mix, 95), np.percentile(total_mix, 95)
checks = [("cost per month", f"{bill:,.0f} dollars", bill <= 4000),
          ("first word, p95", f"{p95_first:.2f} s", p95_first <= 1.5),
          ("full answer, p95", f"{p95_total:.2f} s", p95_total <= 8.0)]

# %%
# CORE: print the verdicts.
for name, value, ok in checks:
    print(f"{name:18s} {value:>16s}   "
          f"{'meets the requirement' if ok else 'MISSES the requirement'}")

# %% [markdown]
# The full answer misses its limit, because the slowest requests are long answers on the
# strong model. The quality row is not in this table. In section 6 the router sent 37% of
# requests to the strong model. It reached 82.8%, below 90%.

# %%
# PICTURE: the five numbers again, with a verdict for each.
draw_board(CARDS, [q >= 0.90, p95_first <= 1.5, p95_total <= 8.0, bill <= 4000,
                   waiting[slot_list.index(15)] < 0.05])

# %% [markdown]
# For the requests a day, the mark means that 15 slots keep the queue short. That test used
# the durations of the strong model, which are the slower ones.
#
# Three marks are green and two are not. A review can start here. You can ask for shorter
# answers, send fewer requests to the strong model, or ask for a longer limit.
#
# ### The design on one page
#
# | Part | Harbor |
# |---|---|
# | Problem and users | support is overloaded; product questions, orders, returns |
# | Success and guardrails | solved without a person, no return in 3 days; no broken rules |
# | Not in this version | refunds by the assistant; order lookup (512 dollars more a month) |
# | Boxes | search, router, small and strong model, cache, person, logs, fallback |
# | Budgets | about 3,700 dollars a month; first word 1.44 s; full answer 10.24 s (limit 8) |
# | Tests | 90% right answers on real requests, before each release |
# | Risks and fallbacks | provider down: search results; private data stays out of prompts |
# | Rejected | agent with free tool choice: cost and time are hard to predict |

# %% [markdown]
# ## On your own machine
#
# Real model APIs return the token counts of each call, often in a field like `usage`.
# Record them from the first day, and replace the lognormal guess with real data.
# The sketch below is not run here, and field names differ between providers.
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
# log.append(record)      # after a few hundred, rerun sections 4, 5 and 7 on your data
# ```

# %% [markdown]
# ## Recap
#
# - Write a number for each wish, so that it can fail.
# - The bill follows the mean request, which long requests pull above the typical one.
# - Check a time promise at the percentile that you promised, and do not add percentiles.
# - Test a router on paired data, choose on one half, and compare it with a coin.
# - Plan above the average that Little's law gives, because the queue grows fast.
# - A sensitivity chart tells you which guess to measure first.
#
# Next: the practice notebook. It ends with a written brief for you to budget.
