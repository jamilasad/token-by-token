# %% [markdown]
# # Week 27 · Evaluating language models
#
# This notebook builds a small evaluation harness and then asks, for every number it prints, how much that number can be trusted.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. Perplexity and bits per token for a tiny language model
# 2. A task with 300 questions, and four imperfect "models" that answer them
# 3. Exact match and token-level F1
# 4. A harness that keeps every answer
# 5. Two more ways to score: multiple choice by likelihood, and code run against tests
# 6. Error bars: standard error, the bootstrap, and paired comparison
# 7. A judge with biases, the swap that removes one of them, and Cohen's kappa
# 8. What leaked test questions do to a score
#
# **How the real thing differs.** The "models" here are short rule-based functions, so everything is fast, repeatable and transparent. Replace a function by a call to a real model and the harness and the statistics stay the same.

# %%
import math, random, re, string
from collections import Counter
from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. Perplexity in practice
#
# A bigram character model with add-one smoothing, as in week 12. We measure the average surprise on text it has not seen, in three units.

# %%
train_text = ("the ferry leaves the island at noon and comes back before dark. the baker opens the shop at six and closes it at two. "
              "in winter the harbor is quiet and the boats stay in the bay. the lighthouse keeper writes the weather in a book every night. ") * 3
held_out = {"similar text": "the shop is closed in winter and the ferry stays in the harbor.",
            "same words, shuffled": "harbor winter ferry is stays closed the in the shop and in the.",
            "other text": "quantum flux jitter vexed my big sphinx of quartz."}
chars = sorted(set(train_text) | set("".join(held_out.values()))); V = len(chars)
pair, single = Counter(zip(train_text, train_text[1:])), Counter(train_text[:-1])

def nll(text):
    """Average negative log-likelihood per character, in nats."""
    return -np.mean([math.log((pair[a, b] + 1) / (single[a] + V)) for a, b in zip(text, text[1:])])

print(f"{'':>22} {'nats':>6} {'bits':>6} {'perplexity':>11}     (uniform guess: {V})")
for name, t in held_out.items():
    print(f"{name:>22} {nll(t):6.2f} {nll(t) / math.log(2):6.2f} {math.exp(nll(t)):11.1f}")

# %% [markdown]
# The three columns are the same measurement: bits = nats / ln 2, and perplexity = $e^{\text{nats}} = 2^{\text{bits}}$. Notice the second row. The shuffled sentence is nonsense, yet its perplexity is close to that of the real one, because a bigram model of characters sees almost no difference. Perplexity tells you how well *this model* predicts *this text*. It does not tell you whether the model is useful.
#
# One warning. Perplexity per token depends on the tokenizer. Two models with different tokenizers cut the same text into different numbers of tokens, so compare them per byte or per character.

# %%
total_bits, n_chars = 1200.0, 1000                           # suppose a text of 1,000 characters costs both models 1,200 bits
for name, n_tokens in [("model with short tokens", 400), ("model with long tokens", 250)]:
    b = total_bits / n_tokens
    print(f"{name}: {b:.2f} bits per token, perplexity {2 ** b:5.1f}, and {total_bits / n_chars:.2f} bits per character")

# %% [markdown]
# Equally good models, and one looks three times worse per token.
#
# ## 2. A task and four imperfect models
#
# We invent a small town archive, so that no one could know the answers in advance, and generate 300 questions with reference answers.

# %%
gen = random.Random(0)
ADJ, NOUN = ["old", "north", "stone", "red", "upper", "long", "little", "west", "new", "south", "lower", "green", "east", "river", "hill", "round", "white"], ["bridge", "mill", "tower", "station", "school", "market"]
FIRST, LAST = ["Ada", "Bruno", "Clara", "Emil", "Greta", "Hugo", "Ida", "Jonas"], ["Lind", "Moser", "Novak", "Petri", "Roth", "Sand", "Thorn", "Weiss"]
archive, items = {}, []
for a in ADJ:
    for n in NOUN:
        archive[f"{a} {n}"] = dict(year=str(gen.randint(1820, 1965)), builder=f"{gen.choice(FIRST)} {gen.choice(LAST)}", material=gen.choice(["gray granite", "red brick", "local oak", "white limestone"]))
QUESTIONS = {"year": "In which year was the {} finished?", "builder": "Who built the {}?", "material": "What is the {} made of?"}
every_question = [(place, kind) for place in archive for kind in QUESTIONS]
for i, (place, kind) in enumerate(gen.sample(every_question, 300)):      # 300 different questions
    items.append(dict(id=i, place=place, kind=kind, question=QUESTIONS[kind].format(place), reference=archive[place][kind]))
print(items[0]["question"], "->", items[0]["reference"]); print(items[1]["question"], "->", items[1]["reference"])

# %%
def noise(name, item):
    """A repeatable random generator for one model and one question."""
    return random.Random(f"{name}/{item['id']}")

def wrong_answer(item, r):
    others = [v[item["kind"]] for v in archive.values() if v[item["kind"]] != item["reference"]]
    return r.choice(others)

def terse(item):                                             # knows 78%, answers in the exact format
    r = noise("terse", item)
    return item["reference"] if r.random() < 0.78 else wrong_answer(item, r)

def chatty(item):                                            # knows 86%, but answers in full sentences
    r = noise("chatty", item)
    a = item["reference"] if r.random() < 0.86 else wrong_answer(item, r)
    return {"year": f"It was finished in {a}.", "builder": f"The builder was {a}.", "material": f"It is made of {a}."}[item["kind"]]

def partial(item):                                           # knows 80%, often gives half of the answer
    r = noise("partial", item)
    a = item["reference"] if r.random() < 0.80 else wrong_answer(item, r)
    return a.split()[-1] if r.random() < 0.5 else a

def terse_v2(item):                                          # terse, with some errors fixed and a few new ones
    r = noise("terse_v2", item); old = terse(item)
    if old != item["reference"]:
        return item["reference"] if r.random() < 0.22 else old
    return wrong_answer(item, r) if r.random() < 0.015 else old

models = dict(terse=terse, chatty=chatty, partial=partial, terse_v2=terse_v2)
for name, m in models.items():
    print(f"{name:>9}: {m(items[1])}")

# %% [markdown]
# ## 3. Exact match and F1
#
# **Exact match** asks whether the answer equals the reference. It is only fair after *normalization*: lowercase, no punctuation, no articles, single spaces.
#
# **Token F1** gives partial credit. Count the words the two answers share (respecting repeats), then
#
# $$\text{precision} = \frac{\text{shared}}{\text{words in the answer}}, \quad \text{recall} = \frac{\text{shared}}{\text{words in the reference}}, \quad F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$$

# %%
def normalize(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in {"a", "an", "the"})

def exact_match(pred, ref):
    return float(normalize(pred) == normalize(ref))

def f1(pred, ref):
    p, r = normalize(pred).split(), normalize(ref).split()
    shared = sum((Counter(p) & Counter(r)).values())
    if shared == 0:
        return float(p == r)
    precision, recall = shared / len(p), shared / len(r)
    return 2 * precision * recall / (precision + recall)

for pred, ref in [("The red brick.", "red brick"), ("brick", "red brick"), ("It is made of red brick.", "red brick"), ("white limestone", "red brick")]:
    print(f"{pred!r:28} vs {ref!r}:  exact {exact_match(pred, ref):.0f}   F1 {f1(pred, ref):.2f}")

# %% [markdown]
# ## 4. The harness
#
# A harness is a loop with good habits. It separates the task, the model and the metrics, and it **stores the answer and the score of every single item**. Averages can be computed later. Lost answers cannot be recovered.

# %%
@dataclass
class Result:
    model: str
    rows: list = field(default_factory=list)                 # one dictionary per question
    def scores(self, metric):
        return np.array([r[metric] for r in self.rows])

def evaluate(name, model, items, metrics):
    res = Result(name)
    for it in items:
        answer = model(it)
        res.rows.append(dict(id=it["id"], kind=it["kind"], question=it["question"], reference=it["reference"], answer=answer,
                             **{m: fn(answer, it["reference"]) for m, fn in metrics.items()}))
    return res

def contains(pred, ref):                                     # a looser rule: the reference appears inside the answer
    return float(normalize(ref) in normalize(pred))

metrics = dict(exact=exact_match, f1=f1, contains=contains)
results = {n: evaluate(n, m, items, metrics) for n, m in models.items()}
print(f"{'model':>10}" + "".join(f"{m:>10}" for m in metrics))
for n, r in results.items():
    print(f"{n:>10}" + "".join(f"{r.scores(m).mean():10.3f}" for m in metrics))

# %% [markdown]
# Look at `chatty`. We built it to know the most, and exact match gives it zero. The metric measured the format, not the knowledge. F1 punishes the extra words, and "contains" ranks it first. `partial` goes the other way.
#
# No metric is right by itself. So always **read the failures**. The rows make that easy.

# %%
for r in [r for r in results["chatty"].rows if r["exact"] == 0][:3] + [r for r in results["partial"].rows if r["exact"] == 0][:3]:
    print(f"{r['question']:<48} reference {r['reference']!r:20} answer {r['answer']!r}")
print("\nexact match by kind of question:")
for n in ["terse", "partial"]:
    print(f"{n:>10}", {k: round(float(np.mean([r['exact'] for r in results[n].rows if r['kind'] == k])), 2) for k in QUESTIONS})

# %% [markdown]
# The second table shows why slices matter. `partial` looks poor overall, and on questions with a one-word answer, the years, it is close to `terse`.
#
# ## 5. Two more ways to score
#
# **Multiple choice by likelihood.** A language model need not write "B". We can compute the probability it gives to each option and take the best. Options of different lengths are a trap: a longer option has more factors below 1, so its total probability is smaller. Averaging per character is one common correction. We use our bigram model.

# %%
question = "the baker opens the shop at "
options = ["six", "noon and closes it at two", "xqz"]
for o in options:
    text = question[-1] + o
    total = -nll(text) * (len(text) - 1)
    print(f"{o!r:28} total log-probability {total:7.2f}   per character {total / (len(text) - 1):6.2f}")

# %% [markdown]
# The two rules disagree here: the total favors the short option, and the average favors the long one. Benchmarks that report "the same" test with different rules give different scores.
#
# **Code against tests.** For programs there is a much better judge than text similarity: run them. We score three candidate answers to "return the median of a list".
#
# (Real harnesses run generated code in an isolated sandbox with time limits. We wrote these three strings ourselves.)

# %%
candidates = {
    "looks right": "def median(x):\n    x = sorted(x)\n    return x[len(x) // 2]",
    "is right": "def median(x):\n    x = sorted(x); n = len(x); m = n // 2\n    return x[m] if n % 2 else (x[m - 1] + x[m]) / 2",
    "does not run": "def median(x)\n    return sum(x)",
}
tests = [([3, 1, 2], 2), ([5], 5), ([4, 1, 3, 2], 2.5), ([1, 1, 9, 9], 5)]
def run_tests(code):
    space = {}
    try:
        exec(code, space)
        return [space["median"](list(x)) == want for x, want in tests]
    except Exception as e:
        return type(e).__name__
for name, code in candidates.items():
    print(f"{name:>13}: {run_tests(code)}")

# %% [markdown]
# The first candidate passes half of the tests, which happen to be the ones with an odd number of values. With weaker tests it would have passed them all. A code benchmark is only as good as its tests.
#
# ## 6. Error bars
#
# Our 300 questions are a sample of all the questions we could have asked. Another sample would give another score. For an accuracy $p$ on $n$ questions the **standard error**, the typical size of that wobble, is
#
# $$SE = \sqrt{\frac{p(1-p)}{n}}$$
#
# and $p \pm 1.96 \, SE$ is an approximate 95% confidence interval. We check the formula by brute force: draw thousands of samples from a huge pool where the truth is 0.80.

# %%
for n in [100, 500, 2000]:
    draws = rng.binomial(n, 0.80, size=20000) / n
    print(f"n = {n:4d}   spread of the measured accuracy {draws.std():.4f}   formula {math.sqrt(0.8 * 0.2 / n):.4f}   95% of samples fall in {np.percentile(draws, 2.5):.3f} to {np.percentile(draws, 97.5):.3f}")

# %% [markdown]
# With 100 questions, a model whose true accuracy is 0.80 can easily score 0.72 or 0.88.
#
# The formula works for right-or-wrong scores. The **bootstrap** works for any score. Treat your sample as if it were the world: draw $n$ items from it *with replacement*, compute the mean, and repeat many times. The spread of these means estimates the wobble.

# %%
def bootstrap_ci(scores, reps=4000, seed=0):
    r = np.random.default_rng(seed); n = len(scores)
    means = scores[r.integers(0, n, size=(reps, n))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])

fig, ax = plt.subplots(figsize=(6.2, 2.8))
for y, (n, r) in enumerate(results.items()):
    s = r.scores("contains"); lo, hi = bootstrap_ci(s); f_lo, f_hi = bootstrap_ci(r.scores("f1"))
    ax.errorbar(s.mean(), y + 0.12, xerr=[[s.mean() - lo], [hi - s.mean()]], fmt="o", color="#2747D4", capsize=4, label="contains" if y == 0 else None)
    m = r.scores("f1").mean(); ax.errorbar(m, y - 0.12, xerr=[[m - f_lo], [f_hi - m]], fmt="s", color="#17694A", capsize=4, label="F1" if y == 0 else None)
ax.set_yticks(range(4)); ax.set_yticklabels(results); ax.set_xlabel("score with 95% interval"); ax.legend(); ax.set_title("300 questions leave wide intervals"); plt.show()

# %% [markdown]
# ### Is version 2 better?
#
# `terse_v2` scores higher than `terse`. The two intervals overlap widely, and many people stop here and say "no difference". That is a mistake, because both models answered the **same questions**. Hard questions pull both scores down together, and this shared wobble cancels in the difference. So bootstrap the *difference per question*.

# %%
a, b = results["terse_v2"].scores("exact"), results["terse"].scores("exact")
diff = a - b
print(f"terse {b.mean():.3f} {bootstrap_ci(b).round(3)}   terse_v2 {a.mean():.3f} {bootstrap_ci(a).round(3)}")
print(f"questions: only v2 right {int((diff > 0).sum())}, only v1 right {int((diff < 0).sum())}, same result {int((diff == 0).sum())}")

r = np.random.default_rng(1); n = len(a); reps = 4000
idx = r.integers(0, n, size=(reps, n))
paired = diff[idx].mean(axis=1)                              # same questions for both models
unpaired = a[idx].mean(axis=1) - b[r.integers(0, n, size=(reps, n))].mean(axis=1)    # as if they had answered different questions
plt.figure(figsize=(6.2, 3)); bins = np.linspace(-0.1, 0.15, 60)
plt.hist(unpaired, bins, alpha=0.5, color="#B3261E", label="ignoring the pairing"); plt.hist(paired, bins, alpha=0.6, color="#17694A", label="paired")
plt.axvline(0, color="black", lw=1); plt.xlabel("difference in accuracy"); plt.ylabel("resamples"); plt.legend(); plt.title("Same data, two analyses"); plt.show()
for name, d in [("paired", paired), ("unpaired", unpaired)]:
    print(f"{name:>9}: difference {diff.mean():+.3f}, 95% interval {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f}")

# %% [markdown]
# Same answers, same questions, and two different conclusions. The paired interval stays above zero. The other one does not. The question from the lesson page, 82% against 80% on 500 questions, depends on this too.

# %%
def paired_interval(n, only_a, only_b, reps=10000):
    r = np.random.default_rng(0)
    c = r.multinomial(n, [only_a / n, only_b / n, 1 - (only_a + only_b) / n], size=reps)
    d = (c[:, 0] - c[:, 1]) / n
    return np.percentile(d, [2.5, 97.5])
for only_a, only_b in [(12, 2), (30, 20), (60, 50)]:
    lo, hi = paired_interval(500, only_a, only_b)
    print(f"A alone right on {only_a}, B alone on {only_b}:  +0.020, interval {lo:+.3f} to {hi:+.3f}   {'a real difference' if lo > 0 else 'cannot tell'}")

# %% [markdown]
# "2 points better" means nothing until you know on how many questions the systems disagree.
#
# ### Several seeds
#
# A second source of wobble is training itself. Retrain with a different random seed and the score moves, even on identical questions. We imitate a training method whose true accuracy varies by 1.5 points from seed to seed, and compare it with an identical method.

# %%
r = np.random.default_rng(3)
def score_of_run(n=2000):
    return r.binomial(n, np.clip(r.normal(0.80, 0.015), 0, 1)) / n
for k in [1, 3, 10]:
    gaps = [abs(np.mean([score_of_run() for _ in range(k)]) - np.mean([score_of_run() for _ in range(k)])) for _ in range(2000)]
    print(f"{k:2d} seeds per method: two IDENTICAL methods differ by more than 2 points in {100 * np.mean(np.array(gaps) > 0.02):4.1f}% of comparisons")

# %% [markdown]
# ## 7. A model as judge
#
# Long answers cannot be scored by matching words. A common way out is to ask a strong model which of two answers is better. Here is a mock judge that sees the true quality with some error and has two known weaknesses: it favors whichever answer is shown **first**, and it favors **longer** answers.

# %%
def judge(first, second, r, position_bias=0.8, length_bias=0.5):
    """Return True if the judge prefers the first answer. Answers are (quality, length in hundreds of words)."""
    lean = (first[0] - second[0]) + position_bias + length_bias * (first[1] - second[1])
    return r.random() < 1 / (1 + math.exp(-lean))

r = random.Random(0); N = 4000
def preference(qa, la, qb, lb, **kw):
    a_first = np.mean([judge((qa, la), (qb, lb), r, **kw) for _ in range(N)])
    b_first = np.mean([not judge((qb, lb), (qa, la), r, **kw) for _ in range(N)])
    return a_first, b_first, (a_first + b_first) / 2

print("share of comparisons won by A         A shown first   B shown first   average")
for name, args in [("equal quality, equal length", (0, 2, 0, 2)), ("A slightly better", (0.5, 2, 0, 2)), ("equal quality, A twice as long", (0, 4, 0, 2))]:
    print(f"{name:>32}" + "".join(f"{v:16.2f}" for v in preference(*args)))

# %% [markdown]
# Row 1: two equal answers, and the one shown first wins about 70% of the time. Asking in both orders and averaging gives back 0.5. Row 3: swapping does **not** repair the love of long answers. Position is something you can randomize away. Length belongs to the answer, so you have to control it, for example by comparing answers of similar length or by telling the judge to ignore it and checking that it does.
#
# ### Check the judge against people
#
# Before trusting a judge, compare it with human labels on a sample. The raw agreement can mislead when one label is common. **Cohen's kappa** corrects for the agreement expected by chance:
#
# $$\kappa = \frac{p_o - p_e}{1 - p_e}$$
#
# where $p_o$ is the observed agreement and $p_e$ the agreement of two raters who label at random with the same frequencies.

# %%
def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    p_o = np.mean(x == y)
    p_e = sum(np.mean(x == c) * np.mean(y == c) for c in np.union1d(x, y))
    return (p_o - p_e) / (1 - p_e)

r = np.random.default_rng(0)
human = (r.random(1000) < 0.9).astype(int)                   # people accept 90% of the answers
judges = {"always says 'good'": np.ones(1000, dtype=int),
          "random, 90% 'good'": (r.random(1000) < 0.9).astype(int),
          "mostly right": np.where(r.random(1000) < 0.95, human, 1 - human)}
for name, j in judges.items():
    k = kappa(human, j)
    print(f"{name:>20}: agreement {np.mean(human == j):.2f}   kappa {k:.2f}")

# %% [markdown]
# A judge that approves everything agrees with people nine times out of ten, and its kappa is zero. It has no ability to find the bad answers, which is what you hired it for.
#
# ## 8. Contamination
#
# Suppose some test questions, with their answers, were in the training data. A simulation with stated assumptions: the model can solve 60% of the questions by ability, and it recalls a leaked answer 90% of the time.

# %%
def contaminated_score(leaked, ability=0.6, recall=0.9, n=100000, seed=0):
    r = np.random.default_rng(seed)
    leak = r.random(n) < leaked; can = r.random(n) < ability; remembers = r.random(n) < recall
    right = can | (leak & remembers)
    return right.mean(), right[~leak].mean() if (~leak).any() else float("nan")

for q in [0, 0.05, 0.2, 0.5]:
    s, clean = contaminated_score(q)
    print(f"{100 * q:4.0f}% leaked: reported score {s:.3f}   on the clean questions {clean:.3f}   formula {0.6 + 0.4 * 0.9 * q:.3f}")

# %% [markdown]
# With a fifth of the questions leaked, the score rises by 7 points and the ability has not changed. The score on questions known to be clean gives the truth, which is why a private or freshly written test set is worth so much.
#
# A simple search for leaks uses the shingles of week 23: does a long run of words from the question occur in the training text?

# %%
def ngrams(text, n=6):
    w = normalize(text).split(); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
training_page = "Quiz night! In which year was the old mill finished? Answer: see below. Who built the red tower? We do not know."
corpus_grams = ngrams(training_page)
for q in ["In which year was the old mill finished?", "In which year was the west tower finished?"]:
    g = ngrams(q); print(f"{q:<45} {len(g & corpus_grams)} of {len(g)} six-word runs found in the training text")

# %% [markdown]
# ## On your own machine
#
# To evaluate a real model, only the function that answers changes. This block is not executed here, and `client` stands for whichever library you use.
#
# ```python
# def real_model(item):
#     prompt = f"Answer with the shortest possible phrase.\nQuestion: {item['question']}\nAnswer:"
#     return client.generate(model="your-model", prompt=prompt, temperature=0, max_tokens=20).strip()
#
# result = evaluate("your-model", real_model, items, metrics)
# print(result.scores("f1").mean(), bootstrap_ci(result.scores("f1")))
# ```
#
# Record the model version, the exact prompt, the temperature and the date next to the scores. Without them nobody can repeat the measurement, including you.
#
# ## Recap
#
# - Perplexity compares models on the same text and the same units, and says little about usefulness.
# - Every metric rewards something you did not mean. Keep all answers and read the failures.
# - Report an interval. Compare two systems on the same questions, question by question.
# - Judges have biases. Swap the order, watch the length, and measure kappa against people.
# - Leaked questions raise scores without raising ability.
#
# Next: open the practice notebook and write these pieces yourself.
