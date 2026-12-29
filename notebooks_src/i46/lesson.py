# %% [markdown]
# # Industry week 46 · Production RAG and agents
#
# Harbor is an invented shop for camping gear. A parcel is lost, and Harbor arranges a
# new one. It looks up the order, reserves the items, charges 12 dollars, books a
# courier and sends an email.
#
# Right after the charge, the program stops. It starts again.
# Does the customer pay twice?
#
# **Four stops**
#
# 1. Keep the index right: sync, freshness and access rights.
# 2. Who picks the next step? A workflow or an agent.
# 3. Survive a crash.
# 4. People and limits.
#
# Everything is plain Python and NumPy. The services, the model and the clock are small
# stand-ins written here. All prices are example values.

# %% [markdown]
# **Three kinds of code cells**
#
# | First line of the cell | What it is | What you do |
# |---|---|---|
# | `# CORE:` | The code that matters | Read it. Guess the output. Then run it. |
# | `# PICTURE:` | Code that only draws | Run it. Look at the figure, not the code. |
# | `# DRAWING TOOLS` | Helpers for the pictures | Run it once. Skip reading it. |
#
# **Colors in the pictures**
#
# | Color | Meaning |
# |---|---|
# | Blue | source documents |
# | Violet | the index |
# | Amber | an edit |
# | Rose, dashed frame | wrong, stale or forbidden |
# | Green | done, or allowed |
# | Teal | a saved note |
#
# **Ideas you need from earlier weeks**
#
# - **Embeddings and search (week 37):** a text becomes a list of numbers, a vector.
#   Texts with similar vectors are found together.
# - **Retrieval, RAG (week 38):** find pieces of text and put them into the prompt.
# - **Agent loop (week 39):** the model picks a tool, your code runs it, and so on.
# - **Retries and fallbacks (week 42):** what to do when a call fails.
# - **Least privilege (week 45):** give each task only the rights that it needs.

# %%
# CORE: load the libraries and set the random generator.
import hashlib
import json
import math
import re

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# %% [markdown]
# `rng` makes the random numbers. The seed 0 gives the same numbers on every run.
# Run the cells from top to bottom, each one once.
#
# ## Drawing tools (you can skip reading this cell)

# %%
# DRAWING TOOLS: run this cell once. You do not need to read it.
BLUE, AMBER, GREEN, ROSE = "#2747D4", "#C77700", "#17694A", "#C62F45"
TEAL, VIOLET, GRAY, INK = "#0F7C8C", "#6B46C1", "#8A92A6", "#1B1F2A"
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11.5,
                     "axes.titleweight": "bold", "legend.frameon": False})


def _done(fig):
    fig.tight_layout()
    plt.show()


def _blank(width, height, xmax, ymax, title):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymax, 0)
    ax.axis("off")
    ax.set_title(title)
    return fig, ax


def _box(ax, x, y, w, h, text, color, dashed=False, size=9.5):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, alpha=0.11, lw=0))
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor=color, lw=1.8,
                               ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=INK, linespacing=1.5)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.6))


def draw_flow(steps, title, arrows=True):
    """A row of boxes. Each step is (text, color, dashed)."""
    n = len(steps)
    fig, ax = _blank(9.2, 1.9, n * 2.3 - 0.3, 1.2, title)
    for i, (text, color, dashed) in enumerate(steps):
        _box(ax, i * 2.3 + 0.03, 0.05, 1.94, 1.1, text, color, dashed, size=9)
        if arrows and i < n - 1:
            _arrow(ax, i * 2.3 + 2.0, 0.6, i * 2.3 + 2.3, 0.6)
    _done(fig)


def draw_documents(source):
    topics = {}
    for doc in source.values():
        name = doc["text"].split(" section ")[0]
        topics.setdefault(name, [0, doc["groups"]])[0] += 1
    fig, ax = _blank(9, 3.4, 10, len(topics) + 0.6,
                     "The source: 300 documents in six topics")
    for x, head in [(2.3, "topic"), (5.9, "documents"), (8.4, "who may read")]:
        ax.text(x, 0.25, head, ha="center", fontsize=9.5, color=GRAY)
    for i, (name, (count, groups)) in enumerate(topics.items()):
        _box(ax, 0.1, i + 0.6, 4.4, 0.75, name, BLUE)
        _box(ax, 4.8, i + 0.6, 2.2, 0.75, str(count), BLUE)
        _box(ax, 7.3, i + 0.6, 2.2, 0.75, ", ".join(groups), GREEN)
    _done(fig)


def draw_day_two():
    draw_flow([("doc001\ntext edited", AMBER, False),
               ("doc007\ntext edited", AMBER, False),
               ("doc020\nsame text\nstaff becomes hr", AMBER, False),
               ("doc100\ndeleted", ROSE, True)],
              "Day 2: four separate changes in the source", arrows=False)


def draw_vectors(u, v):
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.0), sharex=True)
    for ax, vec, name in [(axes[0], u, "embedder v1"), (axes[1], v, "embedder v2")]:
        ax.bar(range(len(vec)), vec, color=VIOLET)
        ax.set_title(f"the same text, {name}", fontsize=10)
        ax.set_ylim(0, 0.8)
    axes[1].set_xlabel("position in the vector (0 to 63)")
    _done(fig)


def draw_days(edits, every=24, work=0.5):
    fig, ax = plt.subplots(figsize=(9.2, 2.6))
    for e in edits:
        live = math.ceil(e / every) * every + work
        ax.add_patch(plt.Rectangle((e, 0.2), live - e, 0.6, color=ROSE, alpha=0.18))
        ax.plot([e, e], [0.2, 0.8], color=AMBER, lw=2.5)
        ax.text(e, 0.88, f"edit {e}", ha="center", fontsize=8.5, color=INK)
    for run in [24, 48, 72]:
        ax.plot([run + work] * 2, [0.08, 0.65], color=VIOLET, lw=2)
        ax.text(run + work, -0.05, f"copy live {run + work}", ha="center",
                fontsize=8.5, color=VIOLET)
    ax.set_xlim(0, 80)
    ax.set_ylim(-0.12, 1.05)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 24, 48, 72])
    ax.set_xlabel("hours")
    ax.set_title("A run every 24 h (rose: the index shows old text)")
    _done(fig)


def draw_freshness(formula):
    Ts = np.geomspace(0.1, 48, 80)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for per_day, col in [(0.1, TEAL), (1, BLUE), (6, ROSE)]:
        ax.plot(Ts, formula(Ts, 0.5, per_day / 24), color=col,
                label=f"{per_day} edits per day")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 6, 24, 48])
    ax.set_xticklabels(["0.1", "1", "6", "24", "48"])
    ax.set_xlabel("sync interval in hours")
    ax.set_ylabel("chance of a stale answer")
    ax.legend(fontsize=8.5)
    ax.set_title("Freshness per source (processing time 0.5 h)")
    _done(fig)


def draw_results(rows, topics, groups):
    title = "What goes into the prompt for a staff member"
    fig, ax = _blank(9.6, 3.4, 12.3, 3.5, title)
    for i, (name, got) in enumerate(rows):
        ax.text(0.05, i + 0.75, name, va="center", fontsize=9, family="monospace")
        for k in range(5):
            x = 2.4 + k * 1.98
            if k < len(got):
                c = got[k]
                ok = bool(c["groups"] & groups)
                topic = topics[int(c["doc"][3:]) % 6]
                label = f"{c['doc']}\n{topic.replace(' ', chr(10), 1)}"
                _box(ax, x, i + 0.3, 1.85, 0.9, label, GREEN if ok else ROSE,
                     not ok, size=7.5)
            else:
                _box(ax, x, i + 0.3, 1.85, 0.9, "empty", GRAY, True, size=8)
    _done(fig)


def draw_chain(chances):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    n = np.arange(0, 21)
    for p, col in chances:
        ax.plot(n, p ** n, color=col, marker="o", ms=3.5,
                label=f"each step works with chance {p}")
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("steps in a row")
    ax.set_ylabel("share of runs right at the end")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.set_title("Small errors pile up")
    _done(fig)


def draw_replacement(crash=False):
    names = ["look up\nthe order", "reserve\nthe items", "charge\n12 dollars",
             "book a\ncourier", "send an\nemail"]
    colors = [(t, BLUE, False) for t in names]
    title = "The replacement: five steps, always in this order"
    if crash:
        colors = [(names[0], GREEN, False), (names[1], GREEN, False),
                  ("charged, then\nthe program\nstops", ROSE, True),
                  (names[3], GRAY, True), (names[4], GRAY, True)]
        title = "The crash: the money is gone, and no note says so"
    draw_flow(colors, title)


def draw_timeline():
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.plot([0, 5], [1, 1], color=TEAL, lw=3, marker="o")
    ax.plot([0, 60], [0, 0], color=TEAL, lw=3, marker="o")
    ax.plot(0, 2, color=GREEN, marker="o", ms=9)
    ax.plot([48, 48], [-0.4, 2.3], color=ROSE, ls="--", lw=1.4)
    ax.text(1.5, 2, "paid at once, by the rule", va="center", fontsize=8.5)
    ax.text(48, 2.42, "deadline: hour 48", ha="center", fontsize=8.5, color=ROSE)
    ax.text(5.8, 1, "a person says yes at hour 5", va="center", fontsize=8.5)
    ax.text(12, 0.25, "nobody answers", fontsize=8.5)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["A: 20 dollars", "B: 180 dollars", "C: 300 dollars"])
    ax.set_ylim(-0.4, 2.8)
    ax.set_xlim(-1, 62)
    ax.set_xticks([0, 5, 48, 60])
    ax.set_xlabel("hours")
    ax.set_title("Three refunds (limit for the rule: 50 dollars)")
    _done(fig)


def draw_task(task):
    path, here = [task["start"]], task["start"]
    while here in task["records"]:
        here = task["records"][here]
        path.append(here)
    steps = [(f"record\n{p}", BLUE, False) for p in path]
    if path[-1] == task["goal"]:
        steps[-1] = (f"record {path[-1]}\nthe answer", GREEN, False)
    else:
        steps[-1] = (f"record {path[-1]}\nno clue", ROSE, True)
    draw_flow(steps, f"One task: follow the clues from record {path[0]}")


def draw_caps(caps, ms):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].plot(caps, [m["success"] for m in ms], color=GREEN)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("success rate")
    axes[0].set_title("Success flattens")
    cost = [m["per_success"] for m in ms]
    best = int(np.argmin(cost))
    first = int(np.searchsorted(caps, 7))        # smaller caps cost far more
    axes[1].plot(caps[first:], cost[first:], color=AMBER)
    axes[1].plot(caps[best], cost[best], "o", color=INK)
    axes[1].text(caps[best], cost[best] - 0.004, f"lowest: cap {caps[best]}",
                 fontsize=8.5, va="top")
    axes[1].set_ylim(min(cost) - 0.015, max(cost[first:]) + 0.005)
    axes[1].set_ylabel("dollars per success")
    axes[1].set_title("Cost per success (from cap 7)")
    for ax in axes:
        ax.set_xlabel("step cap")
    _done(fig)


def draw_spread(rates):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.hist(np.array(rates) * 100, bins=np.arange(80.5, 101.5, 1), color=BLUE,
            alpha=0.6, rwidth=0.9)
    ax.set_xlabel("success rate in percent (100 tasks each)")
    ax.set_ylabel("evaluations")
    ax.set_title("The same agent, measured 40 times")
    _done(fig)


print("Drawing tools are ready.")

# %% [markdown]
# # Stop 1: keep the index right
#
# ## 1. Do only the work that changed
#
# **Why now:** an answer can only be as good as the index behind it.
#
# An **index** is like the card catalog of a library. It lets search find a text fast.
# When the books change, the cards must follow.
#
# A source is a dictionary of documents. Each has a text and a list of groups that may
# read it.
#
# A **fingerprint** is a short code computed from a document. If the document changes,
# the code changes.

# %%
# CORE: one short code for the text and the rights together.
def fingerprint(doc):
    payload = json.dumps({"text": doc["text"], "groups": sorted(doc["groups"])},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]

# %% [markdown]
# The code covers **both** the text and the groups. `sorted` makes the order of the
# groups unimportant.

# %%
# CORE: the same document twice, then the same text with other rights.
a = {"text": "Holiday calendar for 2030.", "groups": ["staff"]}
b = {"text": "Holiday calendar for 2030.", "groups": ["staff", "contractors"]}
print("same document twice :", fingerprint(a) == fingerprint(dict(a)))
print("only rights changed :", fingerprint(a), "->", fingerprint(b))

# %% [markdown]
# A change of rights gives a new code. Now the run with a mistake: the code covers only
# the text. **Predict:** will it notice the new group?

# %%
# CORE: the run with the mistake: the rights are left out.
def text_only(doc):
    return hashlib.sha256(doc["text"].encode()).hexdigest()[:12]

print("text only, a:", text_only(a))
print("text only, b:", text_only(b))

# %% [markdown]
# The two codes are equal, so nothing would be updated. A person who lost a right could
# still find the text. We keep the first version, with the rights inside.
#
# ### A stand-in for the embedder
#
# A real embedder is a model. Ours puts each word into one of 64 slots and counts. It
# sees shared words and knows nothing about meaning.

# %%
# CORE: text in, vector of length 1 out. It counts its calls, because calls cost money.
class Embedder:
    def __init__(self, name="hash-64", dim=64):
        self.name, self.dim, self.calls = name, dim, 0

    def __call__(self, text):
        self.calls += 1
        v = np.zeros(self.dim)
        for w in re.findall(r"[a-z]+", text.lower()):
            h = int(hashlib.md5((self.name + w).encode()).hexdigest(), 16)
            v[h % self.dim] += 1
        return v / (np.linalg.norm(v) or 1.0)

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `self.calls += 1` | count the call |
# | `v = np.zeros(...)` | 64 empty slots |
# | `h = ...` | turn the word and the embedder name into a large number |
# | `v[h % self.dim] += 1` | add 1 in the slot of this word |
# | `return ...` | scale the vector to length 1 |

# %%
# CORE: cut a long text into pieces, called chunks.
def chunk(text, size=12):
    words = text.split()
    pieces = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    return pieces or [""]

embed = Embedder()
print(chunk("one two three four five", size=2))
for x, y in [("lost parcel refund", "refund for a lost parcel"),
             ("lost parcel refund", "holiday calendar")]:
    print(f"similarity of '{x}' and '{y}': {float(embed(x) @ embed(y)):.2f}")

# %% [markdown]
# Shared words give 0.77. No shared word gives 0.00.
#
# ### The index
#
# `sync` compares fingerprints and embeds only what is new or different. A missing
# document gets a **tombstone**: a note that says "deleted", like a gravestone. If a run
# would delete more than half of the index, the **brake** stops it.

# %%
# CORE: one definition: the index that keeps itself current.
class Index:
    def __init__(self, embedder):
        self.embedder, self.hashes, self.chunks, self.tombstones = embedder, {}, {}, {}

    def sync(self, source, now=0, max_delete_share=0.5):
        new = {d: fingerprint(doc) for d, doc in source.items()}
        changed = [d for d, h in new.items() if self.hashes.get(d) != h]
        gone = [d for d in self.hashes if d not in new]
        if self.hashes and len(gone) / len(self.hashes) > max_delete_share:
            raise RuntimeError(
                f"refusing to delete {len(gone)} of {len(self.hashes)} documents")
        for d in changed:
            groups = frozenset(source[d]["groups"])
            self.chunks[d] = [{"doc": d, "text": c, "groups": groups,
                               "vec": self.embedder(c), "model": self.embedder.name}
                              for c in chunk(source[d]["text"])]
            self.hashes[d] = new[d]
            self.tombstones.pop(d, None)
        for d in gone:
            self.tombstones[d] = now      # hidden at once, remembered for other copies
            del self.hashes[d], self.chunks[d]
        return {"embedded": len(changed), "deleted": len(gone),
                "unchanged": len(new) - len(changed)}

    def all_chunks(self):
        return [c for cs in self.chunks.values() for c in cs]

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `new` | the fingerprint of every document in the source now |
# | `changed` | new documents, and documents with another fingerprint |
# | `gone` | documents that the index has and the source lost |
# | `if self.hashes and ...` | the brake: too many deletions, so stop |
# | `for d in changed` | cut into chunks, embed each, store the groups with it |
# | `for d in gone` | remove the chunks and leave a tombstone |
# | `return` | how much work was done |

# %%
# CORE: 300 documents. Only salary bands are for hr.
TOPICS = ["refund rules for lost parcels", "courier outage plan", "holiday calendar",
          "salary bands", "expense rules", "tracker release plan"]
source = {f"doc{i:03d}": {
              "text": f"{TOPICS[i % 6]} section {i} "
                      + "detail " * int(rng.integers(3, 30)),
              "groups": ["hr"] if i % 6 == 3 else ["staff"]}
          for i in range(300)}

# %%
# PICTURE: the source before we index it.
draw_documents(source)

# %% [markdown]
# Run the sync twice. **Predict:** how many documents must the second run embed?

# %%
# CORE: the first run, then the same run again.
index = Index(embed)
embed.calls = 0
print("first run :", index.sync(source), " embedding calls:", embed.calls)
embed.calls = 0
print("second run:", index.sync(source), " embedding calls:", embed.calls)

# %% [markdown]
# The second run embedded 0 documents. The first run needed 671 calls, one for each chunk.
#
# Now a normal day. **Predict:** how many of the 300 documents are embedded again?

# %%
# PICTURE: the four changes of day 2.
draw_day_two()

# %%
# CORE: two edits, one change of rights, one deletion.
source["doc001"]["text"] += " updated"
source["doc007"]["text"] += " updated"
source["doc020"]["groups"] = ["hr"]                    # same text, other rights
del source["doc100"]
embed.calls = 0
print("day 2:", index.sync(source, now=2), " embedding calls:", embed.calls)
print("tombstones:", index.tombstones)
print("doc020 now readable by:", set(index.chunks["doc020"][0]["groups"]))

# %% [markdown]
# Three documents were embedded, one was deleted and 296 were left alone. The 3 documents
# have 6 chunks, so there were 6 calls.
#
# On day 3 the connector, the program that reads the source, loses its password. The
# source looks empty. **Predict:** does the index delete everything?

# %%
# CORE: the source looks empty.
try:
    index.sync({}, now=3)
except RuntimeError as e:
    print("day 3:", e)

# %% [markdown]
# The brake stopped the run. All 299 documents are still there.
#
# **Keep:** compare fingerprints. Do only the work that changed.
#
# ### Changing the embedding model
#
# Two maps of one town can use different grids. A grid square from one map means
# nothing on the other. Two embedding models are like that.
#
# **Predict:** how similar is one text to itself, embedded by two versions?

# %%
# CORE: the same text, two versions of the embedder.
new_embed = Embedder(name="hash-64-v2")
t = "refund rules for lost parcels"
print("v1 with v1:", round(float(embed(t) @ embed(t)), 2))
print("v1 with v2:", round(float(embed(t) @ new_embed(t)), 2))

# %%
# PICTURE: the two vectors of one text.
draw_vectors(embed(t), new_embed(t))

# %% [markdown]
# The similarity is 0.0, not 1. The words went to other slots. So old and new vectors
# must never be mixed.
#
# The way out is a second index that is filled beside the first. Readers ask a name, an
# **alias**, and the alias points to one index.

# %%
# CORE: the alias: readers ask it which index to use.
class Alias:
    def __init__(self, live):
        self.live = live

# %% [markdown]
# It holds one thing: the index that serves readers now.

# %%
# CORE: fill a second index, check it, then switch and switch back.
alias = Alias(index)
second = Index(new_embed)
second.sync(source)                  # filled while the first index still serves
assert second.hashes == index.hashes, "both must hold the same documents"
alias.live = second
print("live model:", alias.live.embedder.name)
alias.live = index                   # rolled back as quickly
print("rolled back:", alias.live.embedder.name)

# %% [markdown]
# The switch is one assignment, and so is the way back. In a real system, both indexes
# must receive every update until the old one is removed.
#
# ## 2. How old is the answer?
#
# **Why now:** the job works. But between two runs, the index can show old text.
#
# A run starts every $T$ hours and needs $p$ hours of work before the copy is live. Here
# $T = 24$ and $p = 0.5$. A document is edited at hours 28.1, 63.7 and 69.6.

# %%
# PICTURE: three days, three edits.
draw_days([28.1, 63.7, 69.6])

# %%
# CORE: how long does each edit wait until search can see it?
for edit in [28.1, 63.7, 69.6]:
    live = math.ceil(edit / 24) * 24 + 0.5       # next run, plus the work
    print(f"edit at hour {edit}: live at {live}, stale for {live - edit:.1f} h")

# %% [markdown]
# The first edit came after the run at hour 24. So it waited 20.4 hours, until hour 48.5.
#
# Now 4,000 edits. **Predict:** the job starts every hour and needs 4 hours of work. Is
# the average wait 0.5 h, 1 h or 4.5 h?

# %%
# CORE: the average wait over 4,000 random edits, one per day.
def average_wait(T, p, lam=1 / 24, n=4000):
    edits = np.cumsum(np.random.default_rng(5).exponential(1 / lam, n))
    return (np.ceil(edits / T) * T + p - edits).mean()

for T, p in [(24, 0.5), (1, 4)]:
    print(f"every {T:2} h, job {p:3} h: average wait {average_wait(T, p):5.2f} h,"
          f"  p + T/2 = {p + T / 2:.2f} h")

# %% [markdown]
# It is 4.5 hours. In the first row, the wait is 12.48 hours. The page draws other random
# edits and finds 12.39.
#
# **Keep:** average wait: the time of the job, plus half the interval.
#
# ### How often is an answer stale?
#
# A copy is **stale** if the document changed after the copy was read. A customer asks at a
# random moment. Is the served copy stale then?
#
# We count it: random edits, 20,000 random moments, and one look at the copy for each.

# %%
# CORE: the share of stale answers, counted at 20,000 random moments.
def stale_simulated(T, p, lam, rng, horizon=60000, questions=20000):
    edits = np.cumsum(rng.exponential(1 / lam, int(horizon * lam * 1.3) + 50))
    now = rng.uniform(p + T, horizon, questions)
    copy_taken = np.floor((now - p) / T) * T      # when the live copy was read
    # stale if an edit happened after the copy was taken and before now
    return (np.searchsorted(edits, now) > np.searchsorted(edits, copy_taken)).mean()

# %% [markdown]
# | Name | What it is |
# |---|---|
# | `lam` | edits per hour. One edit a day is 1/24. |
# | `now` | the random moments of the questions |
# | `copy_taken` | the start of the last run that was finished at that moment |
# | `np.searchsorted(edits, now)` | the number of edits before that moment |

# %%
# CORE: four intervals, with one edit a day and half an hour of work.
lam = 1 / 24
for T in (24, 12, 4, 1):
    stale = stale_simulated(T, 0.5, lam, np.random.default_rng(1))
    print(f"every {T:2} h: average wait {0.5 + T / 2:4.1f} h, stale answers {stale:.0%}")

# %% [markdown]
# A shorter interval helps twice: edits wait less, and fewer answers are stale.
#
# **Predict:** one job runs every 15 minutes and needs 4 hours. Another runs every 4
# hours and needs half an hour. Which gives fewer stale answers?

# %%
# CORE: a slow job that starts often, and a quick job that starts rarely.
for T, p in [(0.25, 4), (4, 0.5)]:
    stale = stale_simulated(T, p, lam, np.random.default_rng(1))
    print(f"every {T:5.2f} h, takes {p:3.1f} h: stale answers {stale:.0%}")

# %% [markdown]
# The slow job loses. It starts often, but every copy is 4 hours old when it goes live.
# Fix the slow stage first.
#
# ### The formula behind the count (optional)
#
# <details><summary>Where does it come from?</summary>
#
# Let $a$ be the age of the copy in hours, and $\lambda$ (say "lambda") the edits per hour.
#
# 1. **No edit in $a$ hours.** Cut the time into many short moments. All of them must pass without an edit, so the chances multiply. The more moments you cut, the closer the product comes to $e^{-\lambda a}$.
# 2. **The average over all ages.** The age lies between $p$ and $p + T$, and all ages are equally likely. Take many ages, and average the chance at each. The more ages you take, the closer you come to the fraction $e^{-\lambda p}\,\dfrac{1 - e^{-\lambda T}}{\lambda T}$.
# 3. **The rest, up to 1,** is the chance of a stale answer.
#
# </details>
#
# $$P(\text{stale}) = 1 - e^{-\lambda p}\,\frac{1 - e^{-\lambda T}}{\lambda T}$$
#
# First we check both steps with numbers: one edit a day, a run every 24 hours, no work time.

# %%
# CORE: many short moments, and many ages.
for pieces in (24, 1440, 86400):              # 24 hours in hours, minutes, seconds
    print(f"{pieces:6d} moments: chance of no edit {(1 - 1 / pieces) ** pieces:.3f}")
print(f"        e^(-1) = {np.exp(-1):.3f}")
for number in (4, 100, 10_000):
    ages = (np.arange(number) + 0.5) * 24 / number      # spread evenly from 0 to 24
    print(f"{number:6d} ages: average chance {np.exp(-lam * ages).mean():.3f}")
print(f"  the fraction = {1 - np.exp(-1):.3f}")                # lam * T is 1 here

# %% [markdown]
# So 0.632 of the answers are right, and 0.368 are stale. Now the whole formula, against
# the count.

# %%
# CORE: the formula and the count for five settings, one edit per day.
def stale_formula(T, p, lam):
    return 1 - np.exp(-lam * p) * (1 - np.exp(-lam * T)) / (lam * T)

for T, p in [(24, 0), (24, 2), (4, 0.5), (1, 0.5), (0.25, 4)]:
    print(f"every {T:5.2f} h, takes {p:3.1f} h:  formula {stale_formula(T, p, lam):.3f}"
          f"   simulated {stale_simulated(T, p, lam, rng):.3f}")

# %% [markdown]
# They agree to about one percentage point.

# %%
# PICTURE: the formula for three edit rates.
draw_freshness(stale_formula)

# %% [markdown]
# Each curve becomes flat on the left, at a level set by the processing time. There,
# syncing more often buys almost nothing.
#
# ## 3. Who may read what?
#
# **Why now:** the index is fresh. But not everyone may read every document in it.
#
# Three retrievers differ only in where the access check sits. A **retriever** finds the
# best chunks for a question.

# %%
# CORE: the k chunks most similar to the question.
def top_k(chunks, qvec, k):
    if not chunks:
        return []
    scores = np.array([c["vec"] @ qvec for c in chunks])
    return [chunks[i] for i in np.argsort(-scores, kind="stable")[:k]]

# %%
# CORE: no check, a check after the search, a check before the search.
def leaky_search(index, question, groups, k=5):
    return top_k(index.all_chunks(), index.embedder(question), k)

def post_filter(index, question, groups, k=5):
    hits = leaky_search(index, question, groups, k)
    return [c for c in hits if c["groups"] & set(groups)]

def pre_filter(index, question, groups, k=5):
    allowed = [c for c in index.all_chunks() if c["groups"] & set(groups)]
    return top_k(allowed, index.embedder(question), k)

# %% [markdown]
# `leaky_search` has no check and hopes that the model keeps quiet. `c["groups"] &
# set(groups)` is not empty if the user shares a group with the chunk.
#
# **Predict:** a staff member asks about salary bands. After a search for 5 chunks, how
# many are left after the filter?

# %%
# CORE: the same question through all three.
asked = {}
for f in (leaky_search, post_filter, pre_filter):
    got = asked[f.__name__] = f(index, "salary bands section", ["staff"])
    bad = sum(not (c["groups"] & {"staff"}) for c in got)
    print(f"{f.__name__:13s} returned {len(got)} chunks, {bad} forbidden")

# %%
# PICTURE: the chunks that each retriever returns.
draw_results(list(asked.items()), TOPICS, {"staff"})

# %% [markdown]
# Without a check, 5 forbidden chunks go into the prompt. The filter after the search
# leaves 0. The filter before the search returns 5 chunks that the user may read.
#
# ### A test that tries to leak
#
# One example is no proof. We make 300 random cases and check two rules. No chunk may
# be forbidden, and no user may get fewer results than possible.

# %%
# CORE: one random case: 25 documents, one user, one question.
def random_case(r):
    names = ["staff", "hr", "eng", "board", "legal"]
    def some():
        return [names[j] for j in r.choice(5, size=r.integers(1, 3), replace=False)]
    src = {f"d{i}": {"text": f"{TOPICS[r.integers(6)]} {i}", "groups": some()}
           for i in range(25)}
    user = set(some())
    return src, user, TOPICS[r.integers(6)]

# %%
# CORE: check the two rules on one case.
def check_case(search, src, user, question, k=5):
    idx = Index(embed)
    idx.sync(src)
    got = search(idx, question, user, k)
    # checked against the source, not against the copy in the index
    leak = any(not (set(src[c["doc"]]["groups"]) & user) for c in got)
    possible = sum(bool(set(d["groups"]) & user) for d in src.values())
    return leak, len(got) < min(k, possible)

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `idx.sync(src)` | build a small index |
# | `leak` | did any forbidden chunk come back? |
# | `possible` | how many allowed documents exist |
# | `return` | the leak, and whether results were missing |

# %%
# CORE: the share of 300 random cases that break each rule.
def access_test(search, trials=300):
    r = np.random.default_rng(1)
    found = [check_case(search, *random_case(r)) for _ in range(trials)]
    leaks, short = np.sum(found, axis=0)
    return float(leaks / trials), float(short / trials)

# %% [markdown]
# `random_case(r)` gives the documents, the user and the question.
#
# **Predict:** which retriever passes both rules?

# %%
# CORE: run the test on all three.
for f in (leaky_search, post_filter, pre_filter):
    l, s = access_test(f)
    print(f"{f.__name__:13s} trials with a leak {l:5.1%}"
          f"   trials with missing results {s:5.1%}")
assert access_test(pre_filter) == (0.0, 0.0)

# %% [markdown]
# Only the third one passes. Run such a test against your real search, with test
# accounts.
#
# One gap is left. The rights in the index are copies, so they can be stale too. For
# sensitive documents, ask the source again right before use.

# %%
# CORE: filter first, then check each hit against the rights of this moment.
def search_with_recheck(index, question, user_groups, live_rights, k=5):
    hits = pre_filter(index, question, user_groups, k)
    return [c for c in hits
            if set(live_rights.get(c["doc"], [])) & set(user_groups)]

# %%
# CORE: the best hit was restricted a minute ago, and no sync has run.
live = {d: doc["groups"] for d, doc in source.items()}
hits = pre_filter(index, "courier outage plan", ["staff"])
live[hits[0]["doc"]] = ["board"]
checked = search_with_recheck(index, "courier outage plan", ["staff"], live)
print("index alone :", [c["doc"] for c in hits])
print("with recheck:", [c["doc"] for c in checked])

# %% [markdown]
# `doc223` is gone from the second list. The index did not know yet.
#
# **Keep:** search only in what this person may read.
#
# # Stop 2: who picks the next step?
#
# ## 4. Workflow or agent
#
# **Why now:** until now the system only answered. Now Harbor acts: it replaces the
# parcel.
#
# A **workflow** is like a recipe: the steps and their order are written down. An
# **agent** is like a cook without a recipe: the model picks each next step.

# %%
# PICTURE: the workflow of the lost parcel.
draw_replacement()

# %% [markdown]
# | Question | Workflow | Agent |
# |---|---|---|
# | Who picks the next step? | your code | the model |
# | Is the path the same each time? | yes | not always |
# | Can you test each path? | yes | only by trying many runs |
#
# Every step that a model picks can be wrong. **Predict:** each step works with chance
# 0.95. How many of 100 runs with 10 steps are right at the end?

# %%
# CORE: all steps must work, so the chances are multiplied.
for p in [0.95, 0.99]:
    print(f"each step {p}:",
          ",  ".join(f"{n} steps {p ** n:.0%}" for n in [3, 5, 10, 20]))

# %%
# PICTURE: the two curves.
draw_chain([(0.95, ROSE), (0.99, BLUE)])

# %% [markdown]
# About 60 of 100. With better steps, at 0.99, it is 90.
#
# **Keep:** if you can write down the steps, write them down.
#
# # Stop 3: survive a crash
#
# ## 5. A workflow that goes on after a crash
#
# **Why now:** the steps are fixed. What if the program stops in the middle?

# %%
# PICTURE: the crash of the story.
draw_replacement(crash=True)

# %% [markdown]
# ### A service that fails in the nasty way
#
# You send money by post and get no answer. Did it arrive? You cannot know.
#
# Our payment service fails in two ways. Sometimes the request is lost. Sometimes it
# charges, and only the reply is lost.

# %%
# CORE: one definition: a payment service that knows request keys.
class Timeout(Exception):
    pass

class PaymentService:
    def __init__(self, seed, p_before=0.1, p_after=0.1):
        self.r = np.random.default_rng(seed)
        self.p_before, self.p_after = p_before, p_after
        self.charges, self.seen = [], {}

    def charge(self, order, amount, key=None):
        if self.r.random() < self.p_before:
            raise Timeout("request lost")
        if key is not None and key in self.seen:
            return self.seen[key]          # seen before: same answer, no new charge
        self.charges.append((order, amount))
        receipt = f"receipt-{len(self.charges)}"
        if key is not None:
            self.seen[key] = receipt
        if self.r.random() < self.p_after:
            raise Timeout("reply lost")
        return receipt

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | first `if` | the request never arrived, so nothing happens |
# | second `if` | this key was used before: give the old receipt |
# | `self.charges.append` | money moves here |
# | `self.seen[key] = receipt` | remember the key and its answer |
# | last `if` | the money moved, but the caller hears nothing |
#
# A **key** like this is called an **idempotency key**. "Idempotent" means that doing it
# twice has the same effect as doing it once.

# %%
# CORE: try again after a timeout. Pauses double and have a random part.
def with_retries(fn, attempts=12, base=0.5, waits=None):
    for i in range(attempts):
        try:
            return fn()
        except Timeout:
            if i == attempts - 1:
                raise
            if waits is not None:          # pauses are written down, not slept
                waits.append(base * 2 ** i * rng.uniform(0.5, 1.5))

# %% [markdown]
# It retries only timeouts, at most 12 times. The random part keeps many callers from
# returning at the same moment.
#
# Now 2,000 customers pay 12 dollars each. The first run sends no key: that is the run
# with the mistake. **Predict:** what share pays more than once?

# %%
# CORE: 2,000 customers, with or without a key.
def experiment(use_key, n=2000):
    svc = PaymentService(seed=0)
    for order in range(n):
        key = f"{order}:charge" if use_key else None
        with_retries(lambda: svc.charge(order, 12, key=key))
    counts = np.bincount([o for o, _ in svc.charges], minlength=n)
    return (counts > 1).mean(), len(svc.charges) - n

# %%
# CORE: the run with the mistake (no key), then the repaired run.
for use_key in (False, True):
    share, extra = experiment(use_key)
    print(f"key = {str(use_key):5s}  charged more than once: {share:5.1%}"
          f"   extra charges: {extra}")

# %% [markdown]
# Without a key, 10.2% pay more than once: 223 extra charges. With a key, there are none.
# The failure rates are higher than in real life, so that the effect shows clearly.
#
# ### Save after each step
#
# A **journal** is our list of saved notes. It holds the result of every finished step.
# After a restart, the engine skips those steps.

# %%
# CORE: one definition: the journal and the engine that uses it.
class Crash(Exception):
    """Stands for the process being killed."""

class Journal:
    def __init__(self):
        self.rows = {}
    def load(self, run_id):
        return json.loads(self.rows.get(run_id, "{}"))   # as text, like on disk
    def save(self, run_id, results):
        self.rows[run_id] = json.dumps(results)

def run_workflow(run_id, steps, journal, crash_at=None, when="before"):
    results = journal.load(run_id)
    for name, step in steps:
        if name in results:
            continue
        out = step(results, f"{run_id}:{name}")
        if crash_at == name and when == "before":
            raise Crash(f"died after the effect of '{name}', before saving")
        results[name] = out
        journal.save(run_id, results)
        if crash_at == name:
            raise Crash(f"died after saving '{name}'")
    return results

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `results = journal.load(...)` | read what earlier attempts finished |
# | `if name in results` | this step is done: skip it |
# | `out = step(...)` | do the step, with the key `run:step` |
# | first `raise` | stop after the effect, before the note |
# | `journal.save(...)` | write the note |
# | second `raise` | stop after the note |

# %%
# CORE: the outside world. It lists every effect, so a repeat is visible.
class World:
    def __init__(self, honors_keys):
        self.effects, self.seen, self.honors_keys = [], set(), honors_keys
    def do(self, what, key):
        if self.honors_keys and key in self.seen:
            return what + " (already done)"
        self.seen.add(key)
        self.effects.append(what)
        return what

# %%
# CORE: the five steps of the replacement.
def replacement_steps(world):
    return [("look_up", lambda r, key: "order 1182"),
            ("reserve", lambda r, key: world.do("reserve", key)),
            ("charge", lambda r, key: world.do("charge", key)),
            ("book", lambda r, key: world.do("book", key)),
            ("email", lambda r, key: world.do("email", key))]

# %% [markdown]
# The key is built from the run name and the step name. So it is the same on every
# attempt.
#
# Now the crash of the story, three times. First run with a mistake: the program forgets
# everything and starts again. **Predict:** how often is the customer charged?

# %%
# CORE: the run with the mistake: start again with an empty journal.
world = World(honors_keys=False)
try:
    run_workflow("run81", replacement_steps(world), Journal(), crash_at="charge")
except Crash as e:
    print("crash:", e)
run_workflow("run81", replacement_steps(world), Journal())       # nothing was kept
print("effects:", world.effects)

# %% [markdown]
# Twice charged, and twice reserved. Now keep the journal, but send no key.
# **Predict:** is the customer safe?

# %%
# CORE: saved steps, but the service takes no key.
world, journal = World(honors_keys=False), Journal()
try:
    run_workflow("run81", replacement_steps(world), journal, crash_at="charge")
except Crash as e:
    print("crash:", e)
run_workflow("run81", replacement_steps(world), journal)
print("effects:", world.effects)

# %% [markdown]
# The reservation happened once, but the charge happened twice. The crash came before
# the note for the charge was saved.

# %%
# CORE: the repair: saved steps and a key.
world, journal = World(honors_keys=True), Journal()
try:
    run_workflow("run81", replacement_steps(world), journal, crash_at="charge")
except Crash as e:
    print("crash:", e)
print("journal after the crash:", journal.load("run81"))
print("effects so far         :", world.effects)

# %%
# CORE: start the program again.
final = run_workflow("run81", replacement_steps(world), journal)
print("effects after resuming :", world.effects)
print("charge step returned   :", final["charge"])

# %% [markdown]
# The journal did not know about the charge, so the engine asked again. The service
# knew the key. One charge.
#
# ### Every crash point
#
# Now we crash at each step, before or after saving, under all three designs. A cell
# shows how many effects happened twice.

# %%
# CORE: count the repeated effects after one crash and one restart.
def duplicates(design, crash_at, when):
    world, journal = World(honors_keys=(design == "journal + keys")), Journal()
    try:
        run_workflow("r", replacement_steps(world), journal, crash_at, when)
    except Crash:
        pass
    if design == "restart":
        journal = Journal()                  # nothing was kept
    run_workflow("r", replacement_steps(world), journal)
    return len(world.effects) - len(set(world.effects))

# %%
# CORE: the table: before saving / after saving.
names = ["reserve", "charge", "book", "email"]
print("repeated effects, by crash point (before saving / after saving)")
print(f"{'design':16s}" + "".join(f"{n:>12s}" for n in names))
for design in ["restart", "journal only", "journal + keys"]:
    print(f"{design:16s}" + "".join(
        f"{duplicates(design, n, 'before'):>8d} / {duplicates(design, n, 'after')}"
        for n in names))

# %% [markdown]
# Restart repeats more, the later the crash comes. The journal alone leaves exactly one
# repeat, if the crash falls between the effect and the save. With keys, every cell is 0.
#
# A model's answer is a step result too. Save it, so that a restart does not choose
# another path.
#
# **Keep:** save after each step. Send the same key again.
#
# # Stop 4: people and limits
#
# ## 6. An approval that can wait
#
# **Why now:** the program now survives a crash. So it can also stop on purpose and
# wait for a person.

# %%
# PICTURE: the three refunds that we will run.
draw_timeline()

# %% [markdown]
# The engine does not sit and wait. The step raises `Waiting`, and the program ends.
# The journal keeps the progress until somebody calls the engine again.

# %%
# CORE: one definition: the approval step.
class Waiting(Exception):
    pass

def approval_step(decisions, clock, deadline, limit=50):
    def step(results, key):
        amount = results["propose"]["amount"]
        if amount <= limit:
            return {"approved": True, "by": "rule"}
        if key in decisions:
            return {"approved": decisions[key], "by": "person"}
        if clock["now"] > deadline:
            return {"approved": False, "by": "deadline"}
        raise Waiting(f"refund of {amount} dollars needs a person")
    return step

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `amount <= limit` | small refunds are approved by a rule |
# | `key in decisions` | a person has answered: use that answer |
# | `clock["now"] > deadline` | too late: do not pay |
# | `raise Waiting(...)` | stop here, and save nothing for this step |

# %%
# CORE: the last step: pay only if the refund was approved.
def pay_step(run_id, amount, paid):
    def pay(results, key):
        if not results["approve"]["approved"]:
            return "escalated"                 # pass it on to another person
        paid.append((run_id, amount))
        return "paid"
    return pay

# %% [markdown]
# `paid` is the list of money that really left.

# %%
# CORE: the refund run: propose, approve, pay.
def refund_run(run_id, amount, decisions, clock, journal, paid):
    pay = pay_step(run_id, amount, paid)
    steps = [("propose", lambda r, key: {"amount": amount}),
             ("approve", approval_step(decisions, clock, deadline=48)), ("pay", pay)]
    try:
        return run_workflow(run_id, steps, journal)["pay"]
    except Waiting as w:
        return f"waiting: {w}"

# %%
# CORE: hour 0: three refunds arrive.
decisions, clock, journal, paid = {}, {"now": 0}, Journal(), []
for run_id, amount in [("A", 20), ("B", 180), ("C", 300)]:
    print("hour  0", run_id,
          refund_run(run_id, amount, decisions, clock, journal, paid))

# %% [markdown]
# A is paid at once. B and C wait, and no program runs.
#
# At hour 5 a person says yes to B. Nobody answers for C. **Predict:** at hour 60, is C
# paid, refused for good, or passed on to another person?

# %%
# CORE: a person answers for B, then time passes.
decisions["B:approve"] = True
clock["now"] = 5
print("hour  5", "B", refund_run("B", 180, decisions, clock, journal, paid))
clock["now"] = 60
print("hour 60", "C", refund_run("C", 300, decisions, clock, journal, paid))
print("hour 60", "B", refund_run("B", 180, decisions, clock, journal, paid),
      "(asked again, nothing repeated)")
print("payments:", paid)

# %% [markdown]
# C is **escalated**: it was not paid, and it goes to another person. B was paid once,
# even after a second call.
#
# **Keep:** a waiting run costs nothing. It needs a deadline.
#
# ## 7. When should an agent stop?
#
# **Why now:** open questions still need an agent. An agent can go on for a long time,
# and every step costs money.
#
# Our mock agent solves treasure hunts. Each record holds a clue that points to the next
# record. Some chains are broken, and the agent cannot know that.

# %%
# CORE: one task: a chain of 3 to 8 clues. One chain in five is broken.
def make_task(r, p_broken=0.2):
    length = int(r.integers(3, 9))
    order = r.permutation(30)[:length + 1]
    records = {int(order[i]): int(order[i + 1]) for i in range(length)}
    if r.random() < p_broken:
        del records[int(order[length // 2])]           # the chain ends in nothing
    return {"start": int(order[0]), "goal": int(order[-1]), "records": records}

# %%
# PICTURE: one healthy task and one broken task.
draw_task(make_task(np.random.default_rng(0), p_broken=0))
draw_task(make_task(np.random.default_rng(0), p_broken=1))

# %% [markdown]
# The mock model follows a clue correctly with chance 0.85. Without a clue, it opens
# records at random. The loop holds two limits: a number of steps and an amount of money.

# %%
# CORE: one definition: the agent loop with its two limits.
PRICE_IN, PRICE_OUT = 3 / 1e6, 15 / 1e6        # example prices, dollars per token

def run_agent(task, r, max_steps=15, max_cost=1.0, p_right=0.85):
    context, cost, here = 1500, 0.0, task["start"]
    for step in range(1, max_steps + 1):
        cost += context * PRICE_IN + 120 * PRICE_OUT
        found = task["records"].get(here)              # the tool result
        if here == task["goal"]:
            return {"answer": here, "steps": step, "cost": cost, "stop": "finished"}
        context += 600                 # the whole history is sent again next time
        if found is not None and r.random() < p_right:
            here = found
        elif found is None:
            here = int(r.integers(30))                 # lost: open a random record
        if cost > max_cost:
            return {"answer": None, "steps": step, "cost": cost, "stop": "cost cap"}
    return {"answer": None, "steps": max_steps, "cost": cost, "stop": "step cap"}

# %% [markdown]
# | Line | Meaning |
# |---|---|
# | `context`, `cost` | the tokens to send, and the money spent so far |
# | `cost += ...` | every step sends the whole history, so it costs more each time |
# | `here == task["goal"]` | the answer is found: stop |
# | `here = found` | follow the clue |
# | `here = int(r.integers(30))` | no clue: guess |
# | two last `return` | a limit ended the run without an answer |
#
# A **harness** runs many tasks and keeps score. It checks the final answer, never what
# the agent says about itself.
#
# $$\text{cost for each success} = \frac{\text{cost of all tasks}}{\text{solved tasks}}$$

# %%
# CORE: run many tasks and note which ones were solved.
def run_tasks(n, seed, **budget):
    r = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        task = make_task(r)
        out = run_agent(task, r, **budget)
        out["success"] = out["answer"] == task["goal"]
        rows.append(out)
    return rows

# %% [markdown]
# Success means that the final answer is the goal record.

# %%
# CORE: add up the score of all tasks.
def evaluate(n=1500, seed=0, **budget):
    rows = run_tasks(n, seed, **budget)
    ok = np.array([x["success"] for x in rows])
    cost = np.array([x["cost"] for x in rows])
    return {"success": ok.mean(), "steps": np.mean([x["steps"] for x in rows]),
            "cost": cost.mean(), "per_success": cost.sum() / max(1, ok.sum()),
            "wasted": cost[~ok].sum() / cost.sum()}

# %% [markdown]
# `wasted` is the share of all money that went into tasks that were not solved.
#
# **Predict:** we raise the step limit from 4 to 40. Does the cost for each success only
# fall, only rise, or fall and then rise?

# %%
# CORE: seven step limits.
print("step cap  success  mean steps  cost per task  cost per success  "
      "spent on failures")
for cap in [4, 6, 8, 10, 15, 25, 40]:
    m = evaluate(max_steps=cap, max_cost=99)
    print(f"{cap:8d} {m['success']:8.1%} {m['steps']:11.1f} {m['cost']:14.4f}"
          f" {m['per_success']:17.4f} {m['wasted']:18.0%}")

# %% [markdown]
# It falls and then rises. A small limit throws away tasks that were nearly done. A large
# limit pays for more steps on broken chains.

# %%
# CORE: every limit from 3 to 40.
caps = np.arange(3, 41)
ms = [evaluate(n=600, max_steps=int(c), max_cost=99) for c in caps]
print("cheapest cap per success:",
      int(caps[np.argmin([m["per_success"] for m in ms])]))

# %%
# PICTURE: success and cost against the limit.
draw_caps(caps, ms)

# %% [markdown]
# The right curve is jagged, because each limit is measured on 600 tasks.
#
# The cheapest limit here is 11. The lesson page finds 14, because it simulates other
# tasks with other costs.
#
# The cheapest limit is not always the best one. An unsolved task may cost a person ten
# minutes. That cost belongs in the sum, and it pushes the limit up.
#
# **Keep:** set the limit where the success curve bends.
#
# ### Is a difference real?
#
# You compare two versions of an agent on 100 tasks each. One is 2 points better.
# **Predict:** how far apart can two measurements of the **same** agent be?

# %%
# CORE: the same agent, 40 times on 100 new tasks.
rates = [evaluate(n=100, seed=s, max_steps=15, max_cost=99)["success"]
         for s in range(40)]
print(f"same agent, 40 evaluations of 100 tasks: from {min(rates):.0%}"
      f" to {max(rates):.0%}, standard deviation {np.std(rates):.1%}")

# %%
# PICTURE: the 40 results.
draw_spread(rates)

# %% [markdown]
# They run from 83% to 98%. So a gain of 2 points on 100 tasks proves little (week 43).
#
# ## Recap
#
# - Fingerprints save work, tombstones make deletions visible, and a brake stops an
#   empty source.
# - An edit waits for the job time plus, on average, half the interval.
# - Filter by rights before the search, and test it with random cases.
# - Write fixed steps as a workflow. Keep agents for open questions.
# - Saved steps and request keys together give each effect once.
# - A waiting run is a saved state with a deadline.
# - Judge agents by the final result and the cost for each success.
#
# ## On your own machine
#
# In a real system the journal is a database table or a workflow engine. The key often
# travels as a header. The shape stays the same.
#
# ```python
# response = http.post(
#     PAYMENTS_URL,
#     json={"order": order_id, "amount": 12},
#     headers={"Idempotency-Key": f"{run_id}:charge"},   # many services accept this
#     timeout=10,
# )
# ```
#
# Read how long your provider remembers a key. A retry after that time counts as a new
# request.
#
# Next: open the practice notebook and build these pieces yourself.
