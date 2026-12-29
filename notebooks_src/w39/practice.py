# %% [markdown]
# # Week 39 · Practice: tools and agents
#
# Seven exercises. You write the harness: checks, execution, the loop, retries, guards and memory. Then you do the arithmetic of reliability.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.
#
# Tools here are plain dictionaries: `{"func": a Python function, "params": schema, "effect": "read" or "irreversible"}`. A schema maps each argument name to `{"type": a Python type, "required": True or False}`.

# %%
import json
import math

import numpy as np

# %% [markdown]
# ## Exercise 1 · Validate a call
#
# Write `validate(args, params)`. Return a **list of problems** as strings, empty if the call is fine. Report, in any order:
#
# - each required argument that is missing;
# - each argument that is not in the schema;
# - each argument whose value has the wrong type. In Python `True` is also an `int`, so reject a boolean where an `int` is expected.
#
# Every message must contain the name of the argument concerned. The lesson's `validate` writes each type as a word, such as `"integer"`. Here `type` is a Python type, such as `int`.
#
# <details><summary>Hint</summary>
#
# `type(value) is rule["type"]` is a strict test: `type(True) is int` is `False`.
#
# </details>

# %%
def validate(args, params):
    ### BEGIN SOLUTION
    problems = [f"unknown argument '{k}'" for k in args if k not in params]
    for name, rule in params.items():
        if name not in args:
            if rule["required"]:
                problems.append(f"'{name}' is required")
        elif type(args[name]) is not rule["type"]:
            problems.append(f"'{name}' must be {rule['type'].__name__}, got {args[name]!r}")
    return problems
    ### END SOLUTION

# %%
PARAMS = {"route": {"type": str, "required": True}, "seats": {"type": int, "required": True}, "note": {"type": str, "required": False}}
assert validate({"route": "north", "seats": 2}, PARAMS) == [], "a correct call has no problems, and an optional argument may be absent"
p = validate({"seats": 2}, PARAMS)
assert len(p) == 1 and "route" in p[0], "report the missing argument by name"
p = validate({"route": "north", "seats": "2"}, PARAMS)
assert len(p) == 1 and "seats" in p[0], "the text '2' is not an int"
assert len(validate({"route": "north", "seats": True}, PARAMS)) == 1, "True should not pass as an int"
assert len(validate({"rout": "north", "seats": 1.5}, PARAMS)) == 3, "report all problems at once: one unknown, one missing, one wrong type"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Execute without crashing
#
# Write `execute(call, tools)`, where `call` is `{"name": ..., "arguments": {...}}`. Return a dictionary:
#
# - `{"result": value}` if all goes well;
# - `{"error": message}` if the tool does not exist (the message must list the **available tool names**), if validation finds problems, or if the function raises an exception (include the text of the exception).
#
# This function must never raise.
#
# The lesson's `execute` is different: it returns the value itself. Here, return `{"result": value}`, and each tool is a dictionary.

# %%
def execute(call, tools):
    ### BEGIN SOLUTION
    name = call["name"]
    if name not in tools:
        return {"error": f"no tool named '{name}'. Available: {', '.join(tools)}"}
    problems = validate(call["arguments"], tools[name]["params"])
    if problems:
        return {"error": "; ".join(problems)}
    try:
        return {"result": tools[name]["func"](**call["arguments"])}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    ### END SOLUTION

# %%
STOCK = {"tea": 12, "rope": 3}
def stock(item):
    if item not in STOCK:
        raise KeyError(f"no item {item}")
    return STOCK[item]

TOOLS = {"stock": {"func": stock, "params": {"item": {"type": str, "required": True}}, "effect": "read"},
         "add": {"func": lambda a, b: a + b, "params": {"a": {"type": int, "required": True}, "b": {"type": int, "required": True}}, "effect": "read"}}
assert execute({"name": "stock", "arguments": {"item": "tea"}}, TOOLS) == {"result": 12}
e = execute({"name": "stocks", "arguments": {}}, TOOLS)["error"]
assert "stock" in e and "add" in e, "tell the model which tools do exist"
assert "item" in execute({"name": "stock", "arguments": {}}, TOOLS)["error"], "pass on the validation problems"
assert "no item sail" in execute({"name": "stock", "arguments": {"item": "sail"}}, TOOLS)["error"], "an exception should become an error message"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The agent loop
#
# Write `run_agent(task, tools, model, max_steps)`.
#
# - Start with `messages = [{"role": "user", "content": task}]`.
# - `model(messages)` returns a dictionary with `"role"`, `"content"` and `"tool_call"` (a call, or `None`). Append it.
# - If there is no tool call, return `(content, messages)`.
# - Otherwise execute the call and append `{"role": "tool", "content": json.dumps(outcome)}`.
# - After `max_steps` model calls without an answer, return `("Stopped: step limit reached.", messages)`.
#
# In the lesson, `model` also gets the tools. Here it gets only the messages.

# %%
def run_agent(task, tools, model, max_steps=8):
    ### BEGIN SOLUTION
    messages = [{"role": "user", "content": task}]
    for _ in range(max_steps):
        reply = model(messages)
        messages.append(reply)
        if reply["tool_call"] is None:
            return reply["content"], messages
        messages.append({"role": "tool", "content": json.dumps(execute(reply["tool_call"], tools))})
    return "Stopped: step limit reached.", messages
    ### END SOLUTION

# %%
def call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_call": {"name": name, "arguments": arguments}}

def counting_model(messages):
    """A rule-based model: looks up two items, adds the numbers, answers."""
    results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    values = [r["result"] for r in results if "result" in r]
    if len(values) == 0:
        return call("stock", item="tea")
    if len(values) == 1:
        return call("stock", item="rope")
    if len(values) == 2:
        return call("add", a=values[0], b=values[1])
    return {"role": "assistant", "content": f"{values[2]} items in total", "tool_call": None}

answer, messages = run_agent("How many items are there?", TOOLS, counting_model)
assert answer == "15 items in total", f"got {answer!r}"
assert [m["role"] for m in messages] == ["user"] + ["assistant", "tool"] * 3 + ["assistant"], "append both the reply and the tool result, in that order"
answer, messages = run_agent("?", TOOLS, lambda m: call("stock", item="sail"), max_steps=3)
assert answer.startswith("Stopped") and len(messages) == 7, "3 model calls and 3 tool results after the user's message, then stop"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Retry only what may be retried
#
# Write `with_retry(func, retries)`. It calls `func()` and returns its value. If `func` raises `Temporary`, call it again, at most `retries` more times. If it still fails, let the last `Temporary` error through. Any **other** exception must pass through at once, without a retry.

# %%
class Temporary(Exception):
    pass

def with_retry(func, retries):
    ### BEGIN SOLUTION
    for attempt in range(retries + 1):
        try:
            return func()
        except Temporary:
            if attempt == retries:
                raise
    ### END SOLUTION

# %%
class Flaky:
    def __init__(self, failures, error=Temporary):
        self.failures, self.error, self.calls = failures, error, 0
    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error("not now")
        return "ok"

f = Flaky(2)
assert with_retry(f, retries=3) == "ok" and f.calls == 3, "two failures, then success: three calls"
f = Flaky(5)
try:
    with_retry(f, retries=2)
    raised = False
except Temporary:
    raised = True
assert raised and f.calls == 3, "retries=2 means at most 3 calls, and then the error is raised"
f = Flaky(1, ValueError)
try:
    with_retry(f, retries=3)
    raised = False
except ValueError:
    raised = True
assert raised and f.calls == 1, "a ValueError will not go away by itself: do not retry it"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Guard the dangerous tools
#
# Write `guarded_execute(call, tools, allowed, approve)`:
#
# - if the tool name is not in the set `allowed`, return an `{"error": ...}` containing the words `not allowed`, and run nothing;
# - if the tool's effect is `"irreversible"`, call `approve(call)`; if it returns `False`, return an `{"error": ...}` containing the word `declined`, and run nothing;
# - otherwise return `execute(call, tools)`.
#
# Do not ask a person to approve a call that is going to fail validation anyway. For a call to an irreversible tool with invalid arguments, return the validation error without calling `approve`.

# %%
def guarded_execute(call, tools, allowed, approve):
    ### BEGIN SOLUTION
    name = call["name"]
    if name not in allowed:
        return {"error": f"'{name}' is not allowed for this task"}
    if name in tools and tools[name]["effect"] == "irreversible" and not validate(call["arguments"], tools[name]["params"]):
        if not approve(call):
            return {"error": "a person declined this action"}
    return execute(call, tools)
    ### END SOLUTION

# %%
deleted, asked = [], []
def delete(item):
    deleted.append(item)
    return "deleted"
SHOP = dict(TOOLS, delete={"func": delete, "params": {"item": {"type": str, "required": True}}, "effect": "irreversible"})
def yes(c): asked.append(c); return True
def no(c): asked.append(c); return False

d = {"name": "delete", "arguments": {"item": "rope"}}
assert "not allowed" in guarded_execute(d, SHOP, {"stock"}, yes)["error"] and not asked and not deleted, "least privilege comes first: nobody is asked, nothing runs"
assert "declined" in guarded_execute(d, SHOP, {"stock", "delete"}, no)["error"] and not deleted, "a declined action must not run"
assert guarded_execute(d, SHOP, {"stock", "delete"}, yes) == {"result": "deleted"} and deleted == ["rope"]
n = len(asked)
assert "error" in guarded_execute({"name": "delete", "arguments": {}}, SHOP, {"delete"}, yes) and len(asked) == n, "do not bother a person with an invalid call"
assert guarded_execute({"name": "stock", "arguments": {"item": "tea"}}, SHOP, {"stock"}, no) == {"result": 12}, "reading needs no approval"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · The arithmetic of long tasks
#
# Write three functions.
#
# - `task_success(p, n, r=0, d=1.0)`: the chance that all $n$ steps succeed, where each step has up to $r$ retries and a failure is noticed with probability $d$. With $q=(1-p)d$, one step succeeds with probability $p(1+q+\dots+q^r)$.
# - `needed_per_step(target, n)`: the success rate per step needed for an unchecked $n$-step task to succeed with probability `target`.
# - `longest_task(p, target)`: the largest whole number of unchecked steps for which the task still succeeds with probability at least `target`.
#
# <details><summary>Hint</summary>
#
# The logarithm of a power puts the power in front (week 4): $\ln(p^n) = n\ln p$. So $p^n \ge t$ means $n\ln p \ge \ln t$. Because $\ln p$ is negative, dividing by it turns the inequality around: $n \le \ln t / \ln p$.
#
# </details>

# %%
def task_success(p, n, r=0, d=1.0):
    ### BEGIN SOLUTION
    q = (1 - p) * d
    return (p * sum(q ** i for i in range(r + 1))) ** n
    ### END SOLUTION

def needed_per_step(target, n):
    ### BEGIN SOLUTION
    return target ** (1 / n)
    ### END SOLUTION

def longest_task(p, target):
    ### BEGIN SOLUTION
    return math.floor(math.log(target) / math.log(p))
    ### END SOLUTION

# %%
assert math.isclose(task_success(0.95, 10), 0.95 ** 10), "without retries this is p to the power n"
assert math.isclose(task_success(0.95, 20, r=1), 0.9975 ** 20), "one retry with a perfect check: 0.95 * 1.05 per step"
assert math.isclose(task_success(0.95, 20, r=3, d=0.0), 0.95 ** 20), "retries without detection gain nothing"
assert math.isclose(needed_per_step(0.9, 20) ** 20, 0.9), "check your root"
n = longest_task(0.99, 0.5)
assert 0.99 ** n >= 0.5 > 0.99 ** (n + 1), "the task should still reach the target at n steps, and miss it at n + 1"
rng = np.random.default_rng(0)
tries = rng.random((40000, 5, 3)) < 0.8                       # 5 steps, up to 3 tries each, every failure noticed
assert abs(tries.any(axis=2).all(axis=1).mean() - task_success(0.8, 5, r=2)) < 0.01, "your formula should agree with a simulation"
print(f"✓ Exercise 6   at 99% per step, a task of {n} steps still succeeds half of the time")

# %% [markdown]
# ## Exercise 7 · Keep the context small
#
# Write `compact(messages, limit, summarize)`. The size of a list of messages is the total number of words in their `content`.
#
# - If the size is at most `limit`, or there are fewer than 4 messages, return the list unchanged.
# - Otherwise keep the **first** message (the task) and the **last two** messages (the most recent action and its result), and replace everything between them with one message `{"role": "system", "content": summarize(middle)}`.
#
# Do not change the list that was passed in.

# %%
def compact(messages, limit, summarize):
    ### BEGIN SOLUTION
    size = sum(len(m["content"].split()) for m in messages)
    if size <= limit or len(messages) < 4:
        return messages
    middle = messages[1:-2]
    return [messages[0], {"role": "system", "content": summarize(middle)}] + messages[-2:]
    ### END SOLUTION

# %%
long = [{"role": "user", "content": "count the stock please"}] + [{"role": "tool", "content": f"item {i} has {i * 2} pieces on the shelf"} for i in range(6)]
before = json.dumps(long)
short = compact(long, 20, lambda ms: f"{len(ms)} earlier results")
assert short[0] == long[0], "the task must survive"
assert short[1] == {"role": "system", "content": "4 earlier results"}, "everything between the task and the last two messages is summarized"
assert short[2:] == long[-2:] and len(short) == 4, "the two most recent messages stay as they are"
assert json.dumps(long) == before, "do not modify the original list"
assert compact(long, 1000, lambda ms: "x") == long, "below the limit nothing changes"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A tool `create_order` fails with a timeout. Your harness retries it automatically. What can go wrong, and how would you make the retry safe?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** A timeout does not say whether the order was created. A retry may create a second one. Send a unique request id with each order, so that the server recognizes a repeat and returns the first result. Or let the harness look up whether the order exists before it tries again.
# <!-- END SOLUTION -->
#
# **B.** Your agent finishes 60 percent of its 10-step tasks. A colleague proposes a second model call after each step that asks "Was that step correct?" What has to be true for this to help?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The check must notice real failures, it must not reject too many good steps, and a retry must have a fair chance of succeeding. If the checker makes the same mistakes as the worker, detection is close to zero and so is the gain. A check in code, such as a test, a total or a schema, is worth more where one exists.
# <!-- END SOLUTION -->
#
# **C.** You are asked to build an assistant that reads incoming customer email, looks up accounts, and replies automatically. Which parts would you fix in a workflow, which would you leave to the model, and where does a person come in?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** One reasonable design: code fetches the account of the verified sender and nobody else's, so that text in the email cannot ask for another customer's data. The model classifies the message and drafts a reply from what it was given. Sending waits for a person at first, and later perhaps only for unusual cases or anything that involves money. The system reads outside text, sees private data and sends messages, which is the dangerous combination from the lesson, so the access limits belong in code.
# <!-- END SOLUTION -->
