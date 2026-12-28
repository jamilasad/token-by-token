# %% [markdown]
# # Week 36 · Practice: prompting as programming
#
# Seven exercises: assembling prompts, reading answers safely, forcing a format, and deciding with statistics whether a change helped. Everything runs offline.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import json
import math
import numpy as np

# %% [markdown]
# ## Exercise 1 · A few-shot template
#
# Write `few_shot(instruction, examples, query)`. `examples` is a list of `(text, label)` pairs. The result is one string made of blocks separated by **one empty line**:
#
# 1. the instruction,
# 2. for each example the two lines `Text: ...` and `Label: ...`,
# 3. for the query the line `Text: ...`, followed by a line that is exactly `Label:` with nothing after it.
#
# <details><summary>Hint</summary>
#
# Collect the blocks in a list and join them with `"\n\n"`. Ending exactly after `Label:` leaves the model one natural thing to do: continue with a label.
#
# </details>

# %%
def few_shot(instruction, examples, query):
    ### BEGIN SOLUTION
    blocks = [instruction]
    blocks += [f"Text: {text}\nLabel: {label}" for text, label in examples]
    blocks.append(f"Text: {query}\nLabel:")
    return "\n\n".join(blocks)
    ### END SOLUTION

# %%
p = few_shot("Is the text positive or negative?", [("Lovely soup.", "positive"), ("Cold and late.", "negative")], "Great value.")
expected = "Is the text positive or negative?\n\nText: Lovely soup.\nLabel: positive\n\nText: Cold and late.\nLabel: negative\n\nText: Great value.\nLabel:"
assert p.endswith("Label:"), "the prompt should end with 'Label:' and no space or newline after it"
assert p == expected, f"unexpected layout:\n{p}"
assert few_shot("Go.", [], "x") == "Go.\n\nText: x\nLabel:", "with no examples this is a zero-shot prompt"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Balance and shuffle the examples
#
# Models can lean towards labels that are frequent or that come last. Write `pick_examples(pool, per_label, rng)`: choose `per_label` random examples of **each** label from the pool (a list of `(text, label)` pairs), and return them in random order. Use only the generator `rng` for randomness.

# %%
def pick_examples(pool, per_label, rng):
    ### BEGIN SOLUTION
    chosen = []
    for label in sorted({l for _, l in pool}):
        group = [e for e in pool if e[1] == label]
        chosen += [group[i] for i in rng.permutation(len(group))[:per_label]]
    return [chosen[i] for i in rng.permutation(len(chosen))]
    ### END SOLUTION

# %%
pool = [(f"text {i}", ["a", "a", "a", "b", "c"][i % 5]) for i in range(50)]
picked = pick_examples(pool, 2, np.random.default_rng(0))
labels = [l for _, l in picked]
assert sorted(labels) == ["a", "a", "b", "b", "c", "c"], f"expected two of each label, got {labels}"
assert len(set(picked)) == 6, "do not pick the same example twice"
last = [pick_examples(pool, 2, np.random.default_rng(s))[-1][1] for s in range(300)]
assert all(70 < last.count(l) < 130 for l in "abc"), "each label should come last about equally often: is the final order shuffled?"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Find the JSON in the chatter
#
# Models like to be polite: `Sure! Here it is: {...} Anything else?` Write `extract_json(text)`, which returns the first JSON **object** found in the text as a dictionary, or `None` if there is none.
#
# <details><summary>Hint</summary>
#
# `json.JSONDecoder().raw_decode(text, start)` tries to read a JSON value beginning at position `start`, and ignores what comes after it. Try it at every `{`, and catch `json.JSONDecodeError`.
#
# </details>

# %%
def extract_json(text):
    ### BEGIN SOLUTION
    decoder = json.JSONDecoder()
    for i, c in enumerate(text):
        if c == "{":
            try:
                return decoder.raw_decode(text, i)[0]
            except json.JSONDecodeError:
                continue
    return None
    ### END SOLUTION

# %%
assert extract_json('Sure! {"a": 1} Anything else?') == {"a": 1}, "chatter on both sides should be ignored"
assert extract_json('{"a": {"b": [1, 2]}, "c": "}"}') == {"a": {"b": [1, 2]}, "c": "}"}, "nested objects and braces inside strings must survive"
assert extract_json('In set notation {x} we get {"ok": true}') == {"ok": True}, "skip braces that do not start valid JSON"
assert extract_json("No idea, sorry.") is None and extract_json('{"a": 1') is None, "return None if there is no complete object"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Validate against a schema
#
# Write `problems(record, schema)`. The schema maps each required field to a dictionary with a `"type"` and, optionally, `"allowed"` (a list of permitted values). Return a list of strings, one per problem, each of which contains the field's name:
#
# - a field in the schema is missing,
# - a value has the wrong type (use `type(value) is not expected`, so that `True` does not pass as an integer),
# - a value has the right type but is not among the allowed ones,
# - a field is present that the schema does not know.
#
# An empty list means that the record is valid.

# %%
def problems(record, schema):
    ### BEGIN SOLUTION
    found = [f"unexpected field {name}" for name in record if name not in schema]
    for name, rule in schema.items():
        if name not in record:
            found.append(f"missing field {name}")
        elif type(record[name]) is not rule["type"]:
            found.append(f"{name} must be {rule['type'].__name__}")
        elif "allowed" in rule and record[name] not in rule["allowed"]:
            found.append(f"{name} must be one of {rule['allowed']}")
    return found
    ### END SOLUTION

# %%
schema = {"mood": {"type": str, "allowed": ["good", "bad"]}, "score": {"type": int}}
assert problems({"mood": "good", "score": 3}, schema) == [], "a valid record has no problems"
for bad, field in [({"mood": "good"}, "score"), ({"mood": "fine", "score": 3}, "mood"), ({"mood": "bad", "score": "3"}, "score"),
                   ({"mood": "bad", "score": True}, "score"), ({"mood": "bad", "score": 3, "note": ""}, "note")]:
    out = problems(bad, schema)
    assert len(out) == 1 and field in out[0], f"{bad} should give exactly one problem that names {field}, got {out}"
assert len(problems({}, schema)) == 2, "report every problem, not only the first"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Retry with feedback
#
# Write `ask(model, prompt, schema, attempts)`. `model` is a function from a prompt to a text. Use `extract_json` and `problems`. If the answer is valid, return the record. Otherwise call the model again with the **original** prompt plus an extra paragraph that contains every problem found (if no JSON was found, say `no JSON object found`). After `attempts` failed calls return `None`.
#
# The lesson keeps all earlier problems in the prompt. Here you write the other version: each new prompt starts again from the original and names only the **latest** problems. The prompt stays short, but the model can forget an earlier correction. The arguments of the lesson's `ask` are also different: here `model` comes first, and you pass the `schema`.

# %%
def ask(model, prompt, schema, attempts=3):
    ### BEGIN SOLUTION
    current = prompt
    for _ in range(attempts):
        record = extract_json(model(current))
        found = ["no JSON object found"] if record is None else problems(record, schema)
        if not found:
            return record
        current = prompt + "\n\nYour previous answer had these problems: " + "; ".join(found) + ". Please correct them."
    return None
    ### END SOLUTION

# %%
class Stubborn:
    """Fixes a problem only if it is told about it. Remembers the prompts it was given."""
    def __init__(self):
        self.prompts = []
    def __call__(self, prompt):
        self.prompts.append(prompt)
        if "no JSON" in prompt:
            return '{"mood": "good", "score": "7"}'
        if "score" in prompt.split("problems:")[-1] and "problems:" in prompt:
            return 'Here you are: {"mood": "good", "score": 7}'
        return "The mood is good, I would say seven."

m = Stubborn()
assert ask(m, "Rate the review.", schema) == {"mood": "good", "score": 7}, "should succeed at the third call"
assert len(m.prompts) == 3, f"expected 3 calls, got {len(m.prompts)}"
assert all(p.startswith("Rate the review.") for p in m.prompts), "always start from the original prompt"
assert "no JSON" not in m.prompts[2], "do not pile up old problems: build on the original prompt every time"
assert ask(lambda p: "no", "x", schema, attempts=2) is None, "give up after the allowed number of attempts"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Mask and renormalize
#
# One step of constrained decoding. `probs` maps each possible next token (a string) to its probability, `prefix` is the text so far, and `valid` is a set of all complete valid outputs. A token is allowed if `prefix + token` is the beginning of at least one valid output. Return a dictionary with the allowed tokens only, rescaled to sum to 1.
#
# Note that a token may be several characters long.

# %%
def constrain(probs, prefix, valid):
    ### BEGIN SOLUTION
    allowed = {t: p for t, p in probs.items() if any(v.startswith(prefix + t) for v in valid)}
    total = sum(allowed.values())
    return {t: p / total for t, p in allowed.items()}
    ### END SOLUTION

# %%
valid = {"yes", "no", "not sure"}
probs = {"y": 0.1, "yes": 0.2, "n": 0.05, "no": 0.15, "maybe": 0.4, "yesterday": 0.1}
out = constrain(probs, "", valid)
assert set(out) == {"y", "yes", "n", "no"}, f"wrong set of allowed tokens: {set(out)}"
assert math.isclose(sum(out.values()), 1.0), "rescale the probabilities so that they sum to 1"
assert math.isclose(out["yes"], 0.4), "0.2 out of a total of 0.5 is 0.4"
assert constrain({"t": 0.01, "x": 0.99}, "no", valid) == {"t": 1.0}, "an unlikely token becomes certain if it is the only one allowed"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Is prompt B really better?
#
# `a` and `b` are arrays of 0/1 results of two prompts on the **same** test cases. Write `paired_interval(a, b, rounds, rng)`, a 95 percent bootstrap interval for the average of `b - a`:
#
# 1. take the differences, case by case,
# 2. `rounds` times, draw as many cases as there are, with replacement, and compute the mean difference,
# 3. return the 2.5th and the 97.5th percentile of these means.
#
# Then write `verdict(low, high)` returning `"B"` if the whole interval is above 0, `"A"` if it is below 0, and otherwise `"unclear"`.

# %%
def paired_interval(a, b, rounds, rng):
    ### BEGIN SOLUTION
    d = np.asarray(b, float) - np.asarray(a, float)
    means = rng.choice(d, (rounds, len(d))).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))
    ### END SOLUTION

def verdict(low, high):
    ### BEGIN SOLUTION
    return "B" if low > 0 else "A" if high < 0 else "unclear"
    ### END SOLUTION

# %%
rng = np.random.default_rng(0)
def results(n, seed):
    r = np.random.default_rng(seed)
    difficulty = r.random(n)                                  # the same case is hard or easy for both prompts
    return (difficulty < 0.80).astype(int), (difficulty < 0.85).astype(int)

a, b = results(2000, 1)
low, high = paired_interval(a, b, 2000, rng)
print(f"2,000 cases: difference {b.mean() - a.mean():.3f}, interval [{low:.3f}, {high:.3f}] -> {verdict(low, high)}")
assert low < b.mean() - a.mean() < high and high - low < 0.03, "the interval should be narrow and contain the measured difference: did you resample DIFFERENCES?"
assert verdict(low, high) == "B" and verdict(-0.1, 0.1) == "unclear" and verdict(-0.2, -0.1) == "A"
a, b = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 0]), np.array([1, 1, 1, 1, 1, 0, 1, 0, 1, 1])
low, high = paired_interval(a, b, 2000, rng)
print(f"   10 cases: difference {b.mean() - a.mean():.3f}, interval [{low:.3f}, {high:.3f}] -> {verdict(low, high)}")
assert verdict(low, high) == "unclear", "ten cases with three changes prove nothing"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A team tunes its prompt for two weeks on the same 50 test messages, and reaches 98 percent. In production, the accuracy is 85 percent. What probably happened, and what should they change?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** They have overfitted the prompt to the test set, exactly as a model overfits its training data (week 9). Every decision to keep a wording because it scored better on those 50 messages used up some of their value as a test. They need a development set for tuning and a separate test set that is looked at rarely, both of them larger and drawn from real traffic.
# <!-- END SOLUTION -->
#
# **B.** With constrained decoding, every answer is valid JSON with an allowed category. Why do you still need an evaluation set?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The constraint guarantees the form and says nothing about the content. A valid category can be the wrong category. If the model would have preferred to answer something that the format does not allow, such as "I cannot tell", it is now forced to pick one of the options, and the error becomes harder to notice.
# <!-- END SOLUTION -->
#
# **C.** Your prompt starts with the user's name, followed by 3,000 tokens of instructions and examples that are the same for everybody. What does this do to prompt caching, and how do you fix it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Only an identical beginning can be reused. The name differs from user to user, so the 3,000 identical tokens after it have to be processed anew for each of them. Move the name to the end, next to the user's request, and the long stable part becomes a shared prefix.
# <!-- END SOLUTION -->
