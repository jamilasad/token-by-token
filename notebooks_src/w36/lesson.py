# %% [markdown]
# # Week 36 · Prompting as programming
#
# This notebook treats prompts as code: built by functions, checked by a validator, and compared on a test set with error bars.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When you are surprised, stop and work out why.
#
# **What we build**
#
# 1. A function that assembles a prompt from its parts
# 2. A stand-in for a language model, with documented habits
# 3. Zero-shot against few-shot, and the effect of the example order
# 4. Step-by-step reasoning, and the reason why it can help
# 5. Structured output: parse, validate, retry
# 6. Constrained decoding with a small character model that cannot break the format
# 7. An evaluation loop with confidence intervals and a regression check
# 8. The arithmetic of prompt caching
#
# **Read this first.** Everything runs offline, so there is no real model here. `MockLLM` below is a small program with rules that we wrote ourselves, imitating habits that real models are known to have. Its accuracy numbers therefore say nothing about any real model. The *workflow* around it is the real thing, and it carries over unchanged.

# %%
import hashlib
import json
import math
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. A prompt is assembled, not typed
#
# A useful prompt has parts with different jobs. We build it with a function, so that every part can be changed, tested and put under version control on its own. The running example is a help desk: sort each incoming message into `billing`, `shipping` or `technical`.

# %%
LABELS = ["billing", "shipping", "technical"]

def build_prompt(message, system="", labels=None, examples=(), output_format=""):
    """Join the parts in a fixed order: stable things first, the changing message last."""
    parts = []
    if system:
        parts.append(system)
    if labels:
        parts.append("Choose exactly one category from: " + ", ".join(labels) + ".")
    if output_format:
        parts.append(output_format)
    for text, label in examples:
        parts.append(f"<message>{text}</message>\nCategory: {label}")
    parts.append(f"<message>{message}</message>\nCategory:")
    return "\n\n".join(parts)

EXAMPLES = [
    ("I was charged twice this month.", "billing"),
    ("My parcel has not arrived yet.", "shipping"),
    ("The app crashes when I log in.", "technical"),
    ("Please refund the delivery fee on my invoice.", "billing"),
    ("The tracking page shows an error, where is my parcel?", "shipping"),
]
print(build_prompt("The screen stays black after the update.", "You sort messages for a help desk.", LABELS, EXAMPLES[:2]))

# %% [markdown]
# The tags around each message are **delimiters**. They tell the model where data begins and ends, so that text inside a message is less likely to be mistaken for an instruction.
#
# ## 2. A stand-in for a model
#
# The class below has five habits. Read them, because every experiment in this notebook follows from them.

# %%
KEYWORDS = {
    "billing": ["charged", "refund", "invoice", "payment", "fee", "price"],
    "shipping": ["parcel", "arrived", "delivery", "tracking", "courier", "address"],
    "technical": ["crashes", "error", "log in", "password", "screen", "update"],
}
OWN_WORDS = {"billing": "payment problem", "shipping": "delivery question", "technical": "tech support"}

class MockLLM:
    """A deterministic imitation of a model, for testing the code AROUND a model.

    1. Messages that mention one topic are easy; messages that mention two are hard.
    2. On hard messages, each example in the prompt makes a right answer more likely (up to five).
    3. If the allowed labels appear nowhere, it invents its own wording.
    4. When it guesses, it leans towards the label of the LAST example it saw.
    5. Asked for JSON, it sometimes adds chatter or makes a type mistake, less often if told precisely what to do.
    """
    def __init__(self, seed=0):
        self.seed, self.calls = seed, 0

    def _luck(self, *parts):
        """A number in [0, 1) that depends only on its inputs: same prompt, same luck."""
        digest = hashlib.sha256(repr((self.seed,) + parts).encode()).hexdigest()
        return int(digest[:12], 16) / 16 ** 12

    def _category(self, prompt, sample):
        message = prompt.rsplit("<message>", 1)[1].split("</message>")[0]
        hits = {c: sum(w in message.lower() for w in words) for c, words in KEYWORDS.items()}
        truth = max(hits, key=hits.get)
        hard = sum(h > 0 for h in hits.values()) > 1
        shown = [line.split("Category:")[1].strip() for line in prompt.split("\n") if line.startswith("Category: ")]
        p_right = min(0.95, 0.40 + 0.09 * min(5, len(shown))) if hard else 0.96
        if self._luck("answer", prompt, sample) < p_right:
            return truth, shown
        wrong = [c for c in KEYWORDS if c != truth]
        if shown and shown[-1] in wrong and self._luck("lean", prompt, sample) < 0.7:
            return shown[-1], shown
        return wrong[int(self._luck("which", prompt, sample) * 2)], shown

    def complete(self, prompt, sample=0):
        """Return a text. `sample` plays the role of a random draw at temperature above zero."""
        self.calls += 1
        label, shown = self._category(prompt, sample)
        knows_labels = "Choose exactly one category" in prompt or bool(shown)
        if "JSON" not in prompt:
            return label if knows_labels else OWN_WORDS[label]
        order = [int(w) for w in prompt.rsplit("<message>", 1)[1].replace("#", " ").replace(".", " ").replace("<", " ").split() if w.isdigit()]
        record = {"category": label, "order_id": order[0] if order else None}
        if self._luck("type", prompt, sample) < (0.10 if "integer" in prompt else 0.45) and order:
            record["order_id"] = "#" + str(order[0])
        text = json.dumps(record)
        if self._luck("chatter", prompt, sample) < (0.08 if "Return only" in prompt else 0.50):
            text = "Sure, here is the JSON you asked for:\n" + text
        return text

llm = MockLLM()
print(llm.complete(build_prompt("My password does not work.")))
print(llm.complete(build_prompt("My password does not work.", labels=LABELS)))

# %% [markdown]
# Same model, same message. Without the list of labels it answers in its own words. That answer is reasonable, and useless to a program that expects one of three exact strings. Half of prompting is telling the model what it has no way of knowing.
#
# ## 3. Zero-shot and few-shot
#
# **Zero-shot** means instructions only. **Few-shot** means that the prompt also contains solved examples. To compare them we need messages with known answers. Here is a small generator, which makes about half of the messages hard by mentioning a second topic.

# %%
def make_eval_set(n, seed):
    rng = np.random.default_rng(seed)
    main = {
        "billing": ["I was charged a fee and my payment shows double", "Please refund the wrong price on my invoice"],
        "shipping": ["My parcel and the courier are both missing", "The delivery went to the wrong address"],
        "technical": ["The screen shows an error", "The update broke my password"],
    }
    side = {"billing": "about the payment", "shipping": "while I check the tracking", "technical": "when I log in"}
    data = []
    for i in range(n):
        label = LABELS[rng.integers(3)]
        text = main[label][rng.integers(2)]
        if rng.random() < 0.5:
            text += " " + side[LABELS[(LABELS.index(label) + 1 + rng.integers(2)) % 3]]
        data.append((f"{text}, order #{1000 + i}.", label))
    return data

def accuracy(prompt_function, data, model, sample=0):
    """prompt_function turns a message into a full prompt. Returns a list of 0/1 results."""
    return np.array([model.complete(prompt_function(text), sample).strip() == label for text, label in data], dtype=float)

dev = make_eval_set(200, seed=1)
for text, label in dev[:3]:
    print(f"{label:>10}  {text}")

system = "You sort messages for a help desk."
variants = {
    "bare question": lambda m: build_prompt(m),
    "labels listed": lambda m: build_prompt(m, system, LABELS),
    "labels + 1 example": lambda m: build_prompt(m, system, LABELS, EXAMPLES[:1]),
    "labels + 3 examples": lambda m: build_prompt(m, system, LABELS, EXAMPLES[:3]),
    "labels + 5 examples": lambda m: build_prompt(m, system, LABELS, EXAMPLES[:5]),
}
for name, f in variants.items():
    print(f"{name:>20}: {accuracy(f, dev, llm).mean():.2f}")

# %% [markdown]
# Learning from examples inside the prompt is called **in-context learning**. No weight changes. The examples are part of the input, and next-token prediction conditioned on them continues the pattern.
#
# The order of examples can matter too. Our mock leans towards the last label it saw. Look at which wrong answers it gives:

# %%
for last in LABELS:
    ordered = sorted(EXAMPLES[:3], key=lambda e: e[1] == last)          # put the example with this label at the end
    f = lambda m: build_prompt(m, system, LABELS, ordered)
    answers = [llm.complete(f(text)) for text, _ in dev]
    wrong = Counter(a for a, (_, label) in zip(answers, dev) if a != label)
    print(f"last example is {last:>9}: accuracy {np.mean([a == l for a, (_, l) in zip(answers, dev)]):.2f}   wrong answers by label {dict(wrong)}")

# %% [markdown]
# The errors pile up on whichever label came last. Real models have shown sensitivity to order as well, to differing degrees. So shuffle or balance your examples, and test more than one order before you conclude anything.
#
# ## 4. Step by step
#
# A model does a fixed amount of computation for each token it produces. If the answer must come out as the very next token, all the work has to fit into one pass. If the model first writes intermediate results, each of them gets its own pass, and later passes can read the earlier results back from the text.
#
# The toy below makes this mechanical. It can perform **one** arithmetic operation per token it writes, and it remembers only what is written down.

# %%
def one_operation_model(numbers, think_aloud):
    """Add a list of numbers with a budget of one addition per written token."""
    if not think_aloud:
        first_two = numbers[0] + numbers[1]                      # the only addition it has time for
        return f"{first_two + int(round(np.mean(numbers))) * (len(numbers) - 2)}"        # the rest is a guess
    written, total = [], numbers[0]
    for x in numbers[1:]:
        total = total + x                                        # one addition, then write the result down
        written.append(f"{total}")
    return " -> ".join(written)

rng = np.random.default_rng(0)
problem = rng.integers(1, 30, 5).tolist()
print("problem:", problem, " true sum:", sum(problem))
print("answer at once :", one_operation_model(problem, False))
print("step by step   :", one_operation_model(problem, True))
for k in [2, 3, 5, 8]:
    trials = [rng.integers(1, 30, k).tolist() for _ in range(500)]
    at_once = np.mean([int(one_operation_model(t, False)) == sum(t) for t in trials])
    steps = np.mean([int(one_operation_model(t, True).split(" -> ")[-1]) == sum(t) for t in trials])
    print(f"{k} numbers: at once {at_once:.2f}   step by step {steps:.2f}   tokens written {1} against {k - 1}")

# %% [markdown]
# For two numbers, steps bring nothing. The longer the chain of dependent operations, the more they help, and they cost extra tokens. A real model is not this rigid, and its written steps can contain mistakes or fail to reflect how it reached the answer. The rule of thumb survives: ask for steps when a problem *has* steps.
#
# ## 5. Structured output: parse, validate, retry
#
# A program needs more than a label. We ask for a JSON object with two fields. First, what comes back if we ask loosely?

# %%
loose = lambda m: build_prompt(m, system, LABELS, EXAMPLES[:3], "Answer in JSON with category and order_id.")
strict_format = ('Return only a JSON object, with no other text. Fields: "category" (one of the categories above) '
                 'and "order_id" (integer, or null if there is none).')
strict = lambda m: build_prompt(m, system, LABELS, EXAMPLES[:3], strict_format)
for text, _ in dev[:4]:
    print(repr(llm.complete(loose(text))))

# %% [markdown]
# Some answers have chatter in front, some have the number as text with a `#`. A person would not mind. `json.loads` minds the first, and the database minds the second.
#
# So we write down what a valid answer is, as data, and check against it. This is a **schema**. Real projects use a library for it. Fifteen lines are enough to see what such a library does.

# %%
SCHEMA = {
    "category": {"type": str, "allowed": LABELS},
    "order_id": {"type": int, "nullable": True},
}

def validate(record, schema):
    """Return a list of problems, empty if the record is valid."""
    if not isinstance(record, dict):
        return ["the answer must be a JSON object"]
    problems = [f'unexpected field "{k}"' for k in record if k not in schema]
    for name, rule in schema.items():
        if name not in record:
            problems.append(f'missing field "{name}"')
        elif record[name] is None:
            if not rule.get("nullable"):
                problems.append(f'"{name}" must not be null')
        elif type(record[name]) is not rule["type"]:
            problems.append(f'"{name}" must be of type {rule["type"].__name__}, got {record[name]!r}')
        elif "allowed" in rule and record[name] not in rule["allowed"]:
            problems.append(f'"{name}" must be one of {rule["allowed"]}, got {record[name]!r}')
    return problems

def parse(text):
    """Return (record, problems)."""
    try:
        record = json.loads(text)
    except json.JSONDecodeError as e:
        return None, [f"not valid JSON: {e.msg} at position {e.pos}"]
    return record, validate(record, SCHEMA)

for text in ['{"category": "billing", "order_id": 1002}', '{"category": "money", "order_id": "#7"}', 'Sure! {"category": "billing"}']:
    print(text, "->", parse(text)[1] or "valid")

# %%
def ask(prompt_function, message, model, attempts=3):
    """Ask, check, and if the answer is invalid ask again with the problems spelled out."""
    prompt = prompt_function(message)
    for attempt in range(attempts):
        record, problems = parse(model.complete(prompt, sample=attempt))
        if not problems:
            return record, attempt + 1
        # the correction goes in FRONT of the final message, so that the prompt still ends with the question
        note = "Your previous answer was rejected: " + "; ".join(problems) + ". Return only the corrected JSON, order_id as integer."
        prompt = prompt_function(message).replace(f"<message>{message}", note + f"\n\n<message>{message}")
    return None, attempts

for name, f in [("loose request", loose), ("strict request", strict)]:
    first = np.mean([not parse(llm.complete(f(t)))[1] for t, _ in dev])
    results = [ask(f, t, llm) for t, _ in dev]
    ok = np.mean([r is not None for r, _ in results])
    print(f"{name:>14}: valid at first try {first:.0%}   valid within 3 tries {ok:.0%}   calls per message {np.mean([n for _, n in results]):.2f}")

# %% [markdown]
# Better instructions raise the first number, and the retry loop takes care of most of the rest. Neither gives a guarantee. And note what validation cannot do: `{"category": "billing"}` for a shipping message is perfectly valid and wrong.
#
# ## 6. Constrained decoding: a guarantee
#
# If you control the decoding loop, you can do better than checking afterwards. At each step, find out which tokens could still lead to a valid answer, set the probability of all others to zero, and rescale. The model then *cannot* break the format.
#
# We use a real, if tiny, language model: a character-level model that counts which character follows the last six (the n-gram model of week 12). It is trained on a mixture of valid records and loose chat, so on its own it wanders.

# %%
moods = ["calm", "happy", "tired", "angry"]
rng = np.random.default_rng(0)
lines = []
for _ in range(3000):
    mood, score = moods[rng.choice(4, p=[0.4, 0.3, 0.2, 0.1])], rng.integers(1, 10)
    lines.append(rng.choice([
        f'{{"mood": "{mood}", "score": {score}}}', f'{{"mood": {mood}, score: {score}}}',
        f"I feel {mood} today, maybe {score} of 10", f'"mood": "very {mood}"'], p=[0.4, 0.2, 0.2, 0.2]))

ORDER, START, END = 6, "\x02", "\x03"
counts = defaultdict(Counter)
for line in lines:
    padded = START * ORDER + line + END
    for i in range(ORDER, len(padded)):
        counts[padded[i - ORDER:i]][padded[i]] += 1
alphabet = sorted({c for line in lines for c in line} | {END})

def next_char_probs(prefix):
    """Counts plus a little smoothing, so that no character is impossible."""
    seen = counts[(START * ORDER + prefix)[-ORDER:]]
    p = np.array([seen[c] + 0.01 for c in alphabet])
    return p / p.sum()

# Every valid record. The set is small, so we can list it. A prefix may be continued by any
# character that continues at least one valid record.
VALID = {f'{{"mood": "{m}", "score": {s}}}' for m in moods for s in range(1, 10)}

def allowed_next(prefix):
    return {(v + END)[len(prefix)] for v in VALID if (v + END).startswith(prefix)}

print("allowed at the start         :", allowed_next(""))
print('allowed after {"mood": "     :', allowed_next('{"mood": "'))
print('allowed after {"mood": "calm :', allowed_next('{"mood": "calm'))

# %%
def generate(rng, constrained, max_len=60):
    text = ""
    while len(text) < max_len:
        p = next_char_probs(text)
        if constrained:
            allowed = allowed_next(text)
            mask = np.array([c in allowed for c in alphabet])
            p = np.where(mask, p, 0)
            p = p / p.sum()
        c = alphabet[rng.choice(len(alphabet), p=p)]
        if c == END:
            break
        text += c
    return text

rng = np.random.default_rng(1)
free = [generate(rng, False) for _ in range(400)]
bound = [generate(rng, True) for _ in range(400)]
print("free       :", free[:3])
print("constrained:", bound[:3])
print(f"valid: free {np.mean([t in VALID for t in free]):.0%}   constrained {np.mean([t in VALID for t in bound]):.0%}")

# %% [markdown]
# One hundred percent, by construction. Real systems work with token vocabularies and with grammars that allow infinitely many strings, so they use an automaton in place of a list. The principle is the same.
#
# Does the mask change *what* is said? Look at the first characters. The free model starts with `{` only part of the time, and the constrained one is forced to. And at every masked step the remaining probabilities are rescaled locally, which is not the same as sampling freely and keeping the valid results. Compare the two:

# %%
print("average probability the model itself gave to allowed characters, by position:")
sample = bound[0]
mass = [sum(p for c, p in zip(alphabet, next_char_probs(sample[:i])) if c in allowed_next(sample[:i])) for i in range(len(sample))]
print(" ".join(f"{c}:{m:.2f}" for c, m in zip(sample, mass)))

many_free = [t for t in (generate(rng, False) for _ in range(3000)) if t in VALID]
many_bound = [generate(rng, True) for _ in range(1000)]
share = lambda texts: [round(float(np.mean([m in t for t in texts])), 2) for m in moods]
print("moods:", moods)
print("sample freely, keep valid:", share(many_free), f"  ({len(many_free)} of 3000 were valid)")
print("constrained              :", share(many_bound))

# %% [markdown]
# They are not the same: "calm" is clearly rarer under the constraint. Here is why. After `happy"` this model, which sees only six characters, cannot tell a record from the phrase `"very happy"`, and often wants to stop. Free sampling throws those texts away, so the longer moods lose share. The mask pushes every one of them through to the end. After `"calm"`, one letter shorter, the model can see the opening quote and knows that it is in a record.
#
# So a constraint guarantees the form and can shift the content. Look back at the line of probabilities: values below 1 mark the places where the mask intervened. If they come close to zero, the format is dragging the model somewhere it did not want to go. Leave it room, for example with a free-text field for reasoning *before* the field with the answer.
#
# ## 7. Did the change help?
#
# You try a new wording, and the score on 40 messages goes from 0.80 to 0.85. Is it better? Two sources of chance are at work: *which messages* are in the test set, and *which sample* the model happened to draw.

# %%
prompt_a = lambda m: build_prompt(m, system, LABELS, EXAMPLES[:3])
prompt_b = lambda m: build_prompt(m, system, LABELS, EXAMPLES[:4])
small = make_eval_set(40, seed=2)
print("prompt A, same 40 messages, five random draws:", [float(accuracy(prompt_a, small, llm, s).mean().round(3)) for s in range(5)])
print("prompt A, five different sets of 40 messages :", [float(accuracy(prompt_a, make_eval_set(40, 10 + s), llm).mean().round(3)) for s in range(5)])

# %% [markdown]
# Nothing about the prompt changed, and the score moves by several points. So report an interval. The **bootstrap** makes one without formulas: resample the test results with replacement many times, and see how much the average moves.

# %%
def bootstrap_interval(values, rounds=4000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (rounds, len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])

def compare(f, g, data, model):
    """Paired comparison: both prompts see the same messages, and we look at the differences."""
    a, b = accuracy(f, data, model), accuracy(g, data, model)
    low, high = bootstrap_interval(b - a)
    return a.mean(), b.mean(), low, high

for n in [40, 200, 1000, 4000]:
    a, b, low, high = compare(prompt_a, prompt_b, make_eval_set(n, seed=3), llm)
    verdict = "B is better" if low > 0 else "A is better" if high < 0 else "cannot tell"
    print(f"{n:5d} messages: A {a:.3f}   B {b:.3f}   difference {b - a:+.3f}  95% interval [{low:+.3f}, {high:+.3f}]   {verdict}")

# %% [markdown]
# By the rules of our mock, the fourth example raises the accuracy on hard messages by 9 points, so by roughly 4 or 5 points overall. A difference of that size cannot be seen with 40 messages.
#
# How often would a small test pick the wrong prompt?

# %%
def wrong_choice_rate(n, trials=300):
    big = make_eval_set(4000, seed=4)
    a, b = accuracy(prompt_a, big, llm), accuracy(prompt_b, big, llm)
    rng = np.random.default_rng(n)
    picks = [rng.integers(0, len(big), n) for _ in range(trials)]
    return np.mean([a[i].mean() > b[i].mean() for i in picks])

sizes = [20, 50, 100, 200, 500, 1000]
rates = [wrong_choice_rate(n) for n in sizes]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(sizes, rates, "o-", color="#B3261E"); ax.set_xscale("log"); ax.set_ylim(0, 0.5)
ax.set_xticks(sizes); ax.set_xticklabels(sizes)
ax.set_xlabel("messages in the test set"); ax.set_ylabel("how often the worse prompt wins"); ax.set_title("Small test sets choose badly")
plt.show()

# %% [markdown]
# Finally, a **regression check**: the prompt version of a unit test. Keep a list of cases that must never break, and refuse any prompt that loses one of them, or that falls clearly below the current version on the large set.

# %%
MUST_PASS = [("I was charged twice this month.", "billing"), ("The app crashes.", "technical"), ("My parcel is lost.", "shipping")]

def regression_check(new, old, data, model, tolerance=0.02):
    broken = [text for text, label in MUST_PASS if model.complete(new(text)).strip() != label]
    _, _, low, high = compare(old, new, data, model)
    return {"broken cases": broken, "accepted": bool(not broken and low > -tolerance), "change": (round(float(low), 3), round(float(high), 3))}

big = make_eval_set(1500, seed=5)
print("4 examples replace 3:", regression_check(prompt_b, prompt_a, big, llm))
print("labels forgotten    :", regression_check(lambda m: build_prompt(m, system), prompt_a, big, llm))

# %% [markdown]
# ## 8. The arithmetic of prompt caching
#
# A server can keep the KV cache (week 34) of a prompt it has already processed. If the next prompt starts with exactly the same tokens, that part need not be computed again. Only the **common prefix** counts: one changed token near the top, and everything after it is new.

# %%
def shared_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

def reusable_share(make_prompt, messages):
    """Average fraction of each prompt that is a prefix of the previous one (words stand in for tokens)."""
    prompts = [make_prompt(i, m).split() for i, m in enumerate(messages)]
    return np.mean([shared_prefix(a, b) / len(b) for a, b in zip(prompts, prompts[1:])])

messages = [t for t, _ in dev[:50]]
good = lambda i, m: build_prompt(m, system, LABELS, EXAMPLES, strict_format)
clock_first = lambda i, m: f"Time: 10:{i:02d}\n\n" + good(i, m)
clock_last = lambda i, m: good(i, m).replace(f"<message>{m}", f"Time: 10:{i:02d}\n\n<message>{m}")
for name, f in [("stable parts first", good), ("clock at the top", clock_first), ("clock moved to the end", clock_last)]:
    print(f"{name:>23}: {reusable_share(f, messages):.0%} of the prompt can be reused")

# %% [markdown]
# A clock in the first line destroys all reuse. Moved down, it costs almost nothing. Put what never changes first and what always changes last.
#
# ## Recap
#
# - A prompt has parts with separate jobs. Build it with code.
# - Say what the model cannot know: the labels, the format, the edge cases. Examples do this very efficiently.
# - Ask for steps when the problem has dependent steps.
# - Validate every structured answer, retry with the error message, and use constrained decoding where you need a guarantee of format.
# - Compare prompts on the same test set, with an interval, and keep a list of cases that must pass.
#
# ## On your own machine
#
# To move from the mock to a real model, replace one method. Everything else in this notebook stays. The pattern, with invented names:
#
# ```python
# class RealLLM:
#     def __init__(self, client, model_name, temperature=0.0):
#         self.client, self.model_name, self.temperature = client, model_name, temperature
#
#     def complete(self, prompt, sample=0):
#         reply = self.client.generate(model=self.model_name, prompt=prompt,
#                                      temperature=self.temperature, max_tokens=200)
#         return reply.text
#
# llm = RealLLM(make_client(api_key=os.environ["LLM_API_KEY"]), "some-model")
# print(compare(prompt_a, prompt_b, my_labeled_messages, llm))
# ```
#
# Read the key from the environment, never from the notebook. Save every prompt and reply to a file, so that you can inspect failures without paying for them twice.
#
# Next: the practice notebook.
