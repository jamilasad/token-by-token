# %% [markdown]
# # Week 50 · Capstone II: build
#
# Two project skeletons that you can copy: an experiment runner for the research path and a staged pipeline for the industry path. Then we use both to debug something.
#
# **How to use it.** Predict, then run. When you copy a skeleton into your own project, copy the checks as well: they are the part that saves time.
#
# **What we build**
#
# 1. A run described entirely by a config, with a seed, a log and checkpoints
# 2. The training playbook on a real (tiny) model: data, loss at the start, one batch, gradients, learning rate
# 3. The main comparison of the Positions project, one change at a time
# 4. A question-answering pipeline with stages, traces, a mock model and an evaluation hook
# 5. Finding a planted fault in it: trace, isolate, reproduce, fix, compare before and after
# 6. A mid-point review
#
# Everything is held in memory, so that the notebook works as a single file. The last section shows how the same thing looks on disk.

# %%
import copy
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, asdict, replace

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)

# %% [markdown]
# # Part A · The research skeleton
#
# ## 1. A run is a config
#
# Everything that could change the result goes into one object. If two runs have the same config they must give the same numbers. If a setting is not in the config, you will not remember it in week 51.

# %%
@dataclass(frozen=True)            # frozen: a config cannot be edited by accident after the run
class Config:
    position: str = "learned"      # "none", "learned" or "rotary"
    vocab: int = 12
    back: int = 2                  # the answer is the symbol this many steps earlier
    train_len: int = 16
    d: int = 32
    lr: float = 1e-2
    steps: int = 250
    batch: int = 64
    seed: int = 0

def run_id(cfg):
    """A short name computed from the settings: same settings, same name."""
    text = json.dumps(asdict(cfg), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:8]

base = Config()
print(run_id(base), asdict(base))
print(run_id(Config(seed=1)), "is a different run, because only the seed differs")

# %% [markdown]
# ## 2. Data and model
#
# The recall task and the baseline model come from the week 49 notebook. The model has a switch for the position scheme. The new option is **rotary** (week 19): each query and key is rotated by an angle proportional to its position, so that their dot product depends only on the distance between them.

# %%
def make_batch(cfg, n, length, gen):
    x = torch.randint(0, cfg.vocab, (n, length), generator=gen)
    y = torch.full_like(x, -100)                      # -100 is ignored by the loss
    y[:, cfg.back:] = x[:, :-cfg.back]
    return x, y

def rotate(h, offset=0):
    """Rotary positions: turn each pair of coordinates by position * frequency."""
    n, d = h.shape[-2], h.shape[-1]
    freq = 100.0 ** (-torch.arange(0, d, 2) / d)
    angle = (torch.arange(n) + offset)[:, None] * freq   # (n, d/2)
    a, b = h[..., 0::2], h[..., 1::2]
    out = torch.empty_like(h)
    out[..., 0::2] = a * angle.cos() - b * angle.sin()
    out[..., 1::2] = a * angle.sin() + b * angle.cos()
    return out

class TinyAttention(nn.Module):
    def __init__(self, cfg, max_len=64):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d)
        self.pos = nn.Embedding(max_len, cfg.d) if cfg.position == "learned" else None
        self.q, self.k, self.v = (nn.Linear(cfg.d, cfg.d, bias=False) for _ in range(3))
        self.out = nn.Linear(cfg.d, cfg.vocab)

    def forward(self, x):
        n = x.shape[1]
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(n))
        q, k = self.q(h), self.k(h)
        if self.cfg.position == "rotary":
            q, k = rotate(q), rotate(k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.cfg.d)
        future = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        return self.out(h + scores.masked_fill(future, float("-inf")).softmax(-1) @ self.v(h))

# %% [markdown]
# ### Test the new part before you train with it
#
# The plan listed "a rotary bug looks like a result" as a risk. A property test removes it: shifting **all** positions by the same amount must leave every score unchanged.

# %%
q, k = torch.randn(6, 32), torch.randn(6, 32)
here = rotate(q) @ rotate(k).T
shifted = rotate(q, offset=17) @ rotate(k, offset=17).T
print("scores unchanged by a common shift:", torch.allclose(here, shifted, atol=1e-4))
print("lengths unchanged by the rotation: ", torch.allclose(rotate(q).norm(dim=-1), q.norm(dim=-1), atol=1e-5))

# %% [markdown]
# ## 3. The runner
#
# One function takes a config and returns a record. It logs the loss and the gradient norm, evaluates on both frozen test sets, and keeps **checkpoints**. A checkpoint is everything needed to continue: weights, optimizer state, the state of the random generator and the step number.

# %%
RUNS = {}                # run id -> record; on disk this is the runs/ folder

def frozen_tests(cfg):
    return {n: make_batch(cfg, 400, n, torch.Generator().manual_seed(9000 + n)) for n in (16, 32)}

@torch.no_grad()
def evaluate(model, tests):
    model.eval()
    result = {}
    for length, (x, y) in tests.items():
        scored = y != -100
        result[length] = (model(x).argmax(-1)[scored] == y[scored]).float().mean().item()
    model.train()
    return result

def run(cfg, resume=None, log_every=25, save_at=()):
    torch.manual_seed(cfg.seed)
    model = TinyAttention(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(1000 + cfg.seed)
    start, log, ckpts, t0 = 0, [], {}, time.time()
    if resume is not None:
        model.load_state_dict(resume["model"]); opt.load_state_dict(copy.deepcopy(resume["opt"])); gen.set_state(resume["gen"])
        start, log = resume["step"], list(resume["log"])
    for step in range(start, cfg.steps):
        if step in save_at:
            ckpts[step] = copy.deepcopy(dict(model=model.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), step=step, log=log))
        x, y = make_batch(cfg, cfg.batch, cfg.train_len, gen)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()   # inf: measure, do not clip
        opt.step()
        if step % log_every == 0 or step == cfg.steps - 1:
            log.append(dict(step=step, loss=loss.item(), grad_norm=grad_norm))
    record = dict(id=run_id(cfg), config=asdict(cfg), log=log, test=evaluate(model, frozen_tests(cfg)), seconds=time.time() - t0, checkpoints=ckpts, model=model)
    RUNS[record["id"]] = record
    return record

# %% [markdown]
# ### The smallest end-to-end version
#
# Before anything is good, everything has to be connected. We run the whole chain with 5 training steps. The numbers are bad and that is fine: data, model, loss, evaluation, record and table all work.

# %%
def table(records):
    print(f"{'run':10s}{'position':10s}{'lr':>8s}{'seed':>5s}{'steps':>6s}{'loss':>8s}{'len 16':>8s}{'len 32':>8s}{'sec':>6s}")
    for r in records:
        c = r["config"]
        print(f"{r['id']:10s}{c['position']:10s}{c['lr']:8.4f}{c['seed']:5d}{c['steps']:6d}{r['log'][-1]['loss']:8.3f}{r['test'][16]:8.3f}{r['test'][32]:8.3f}{r['seconds']:6.1f}")

table([run(replace(base, steps=5))])

# %% [markdown]
# ### Can the runner be trusted?
#
# Two promises, two tests. The same config must give exactly the same numbers. A run that is interrupted and resumed must end exactly where the uninterrupted run ends.

# %%
short = replace(base, steps=60)
first = run(short, save_at=(30,))
second = run(short)
resumed = run(short, resume=first["checkpoints"][30])
print("same config, same loss:   ", first["log"][-1]["loss"] == second["log"][-1]["loss"])
print("resumed run, same loss:   ", first["log"][-1]["loss"] == resumed["log"][-1]["loss"])

# %% [markdown]
# If you forget the optimizer state or the generator state, the second line turns false. Try it: comment out `gen.set_state(...)` in the runner. Exact equality holds on one machine with one set of library versions. Across machines, expect tiny differences.
#
# ## 4. The playbook, step by step
#
# When a model does not train, go through the same five checks in the same order. Each takes a minute. Here they are on a healthy model, so that you know what healthy looks like.
#
# **Check 1. Look at the data the model receives**, after every transformation, in readable form.

# %%
x, y = make_batch(base, 2, 10, torch.Generator().manual_seed(3))
letters = "abcdefghijkl"
for row_x, row_y in zip(x, y):
    print("input :", " ".join(letters[i] for i in row_x))
    print("target:", " ".join("." if i == -100 else letters[i] for i in row_y))

# %% [markdown]
# **Check 2. The loss before training.** A model that knows nothing should spread its belief over the 12 symbols, and the loss should be about $\ln 12$. Much higher means the starting weights make confident wrong guesses. Much lower means that the answer is leaking into the input.

# %%
torch.manual_seed(0)
fresh = TinyAttention(base)
x, y = make_batch(base, 256, 16, torch.Generator().manual_seed(3))
loss0 = F.cross_entropy(fresh(x).flatten(0, 1), y.flatten(), ignore_index=-100).item()
print(f"loss at the start {loss0:.3f}    ln(12) = {math.log(12):.3f}")

# %% [markdown]
# It is somewhat above $\ln 12$, because the default embedding weights have spread 1 and the readout turns that into mild opinions. That is acceptable here. A value of 10 would not be.
#
# **Check 3. Overfit one batch.** Take eight sequences and train on nothing else. A working model must drive the loss close to zero, because it can memorize them. If it cannot, the fault is in the code and not in the amount of data.

# %%
def overfit_one_batch(break_it=None, steps=200):
    torch.manual_seed(0)
    model = TinyAttention(base)
    x, y = make_batch(base, 8, 16, torch.Generator().manual_seed(4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(steps):
        target = y
        if break_it == "labels reshuffled every step":
            target = torch.where(y == -100, y, torch.randint(0, 12, y.shape))
        loss = F.cross_entropy(model(x).flatten(0, 1), target.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        if break_it == "gradients thrown away":
            opt.zero_grad()
        opt.step()
        losses.append(loss.item())
    return losses

fig, ax = plt.subplots(figsize=(6.4, 3.4))
for fault, color in [(None, "#17694A"), ("labels reshuffled every step", "#C77700"), ("gradients thrown away", "#B3261E")]:
    curve = overfit_one_batch(fault)
    ax.plot(curve, color=color, label=f"{fault or 'healthy'} (ends at {curve[-1]:.3f})")
ax.axhline(math.log(12), color="#999999", ls=":", label="ln 12")
ax.set_xlabel("step"); ax.set_ylabel("loss on one batch"); ax.set_title("Only the healthy model can memorize eight sequences"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# Two different faults, two different pictures. With wrong labels the loss first moves and then stays near $\ln 12$, because there is nothing stable to learn. With no gradient it does not move at all.
#
# **Check 4. Gradient norms.** Compute one number per parameter group. You are looking for zeros (that part receives no signal) and for values that differ by many orders of magnitude.

# %%
loss = F.cross_entropy(fresh(x).flatten(0, 1), y.flatten(), ignore_index=-100)
fresh.zero_grad()
loss.backward()
for name, p in fresh.named_parameters():
    print(f"{name:14s} gradient norm {p.grad.norm().item():.4f}   weight norm {p.detach().norm().item():6.2f}")
rows = fresh.pos.weight.grad.norm(dim=1)
print(f"\nposition rows with a gradient: {(rows > 0).sum().item()} of {len(rows)}  (the training length is 16)")

# %% [markdown]
# The last line is the whole Positions project seen through a debugger: rows 16 and later of the learned table never receive a gradient, so they stay random.
#
# **Check 5. Sweep the learning rate** on a logarithmic scale, with short runs. Pick a value on the flat part, a little below the point where things break.

# %%
sweep = [run(replace(base, lr=lr, steps=150)) for lr in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0)]
table(sweep)

# %% [markdown]
# Too small and the run has hardly started after 150 steps. Too large and it ends worse than chance would. The baseline's setting sits in the good range, so we keep it.
#
# ## 5. The main comparison, one change at a time
#
# Now the question of the project. The three configs differ in **one** field. Everything else, including the seeds, is shared.

# %%
comparison = [run(replace(base, position=p, seed=s)) for p in ("none", "learned", "rotary") for s in (0, 1, 2)]
table(comparison)

# %%
def differences(a, b):
    return {k: (a["config"][k], b["config"][k]) for k in a["config"] if a["config"][k] != b["config"][k]}

print("learned vs rotary, seed 0, differs in:", differences(comparison[3], comparison[6]))
for p in ("none", "learned", "rotary"):
    vals = [r["test"][32] for r in comparison if r["config"]["position"] == p]
    print(f"{p:8s} length 32: mean {np.mean(vals):.3f}   lowest {min(vals):.3f}   highest {max(vals):.3f}")

# %% [markdown]
# The function `differences` is a small guard against the most common mistake in this phase. If it prints two fields, you are about to credit one change with the effect of another.
#
# The gap between learned and rotary at length 32 is far larger than the spread over seeds. Week 51 turns that sentence into an interval.
#
# ## 6. The journal
#
# The log says what happened. The **journal** says why you did it and what you concluded. One entry per run or group of runs, four fields, written the same day.

# %%
journal = []

def note(question, change, result, decision):
    journal.append(dict(entry=len(journal) + 1, question=question, change=change, result=result, decision=decision))

short_l, long_l = (np.mean([r["test"][n] for r in comparison if r["config"]["position"] == "learned"]) for n in (16, 32))
short_r, long_r = (np.mean([r["test"][n] for r in comparison if r["config"]["position"] == "rotary"]) for n in (16, 32))
note("Is the learning rate sensible?", "lr from 1e-4 to 1, 150 steps", "1e-2 lies in the good range", "keep 1e-2 for all schemes")
note("Does rotary survive double length?", "position: learned to rotary, 3 seeds", f"length 32: {long_l:.2f} to {long_r:.2f}", "run 5 seeds in week 51, then write")
for e in journal:
    print(f"{e['entry']}. {e['question']}\n   changed: {e['change']}\n   result:  {e['result']}\n   next:    {e['decision']}")

# %% [markdown]
# # Part B · The industry skeleton
#
# ## 7. A pipeline is a list of stages
#
# The Handbook tool takes a question and returns an answer with its source. We write it as named stages that pass a dictionary along. Each stage reads some keys and adds others, and a wrapper records what went in, what came out and how long it took. That record is the **trace** (industry week 44).

# %%
handbook = {
    "leave-1": "Full-time staff receive 25 days of paid leave each year. Unused days expire at the end of March.",
    "sick-1": "If you are ill, tell your manager before 9 in the morning. A doctor's note is needed after three days.",
    "travel-1": "Book trains through the travel desk. First class is allowed for journeys longer than four hours.",
    "travel-2": "Send the receipt within 30 days of your trip. Hotel costs are refunded up to 140 euros per night.",
    "laptop-1": "Keep your laptop locked when you leave the desk. Report a lost laptop to the security team within one hour.",
    "access-1": "Use the password manager for shared accounts. Passwords must have at least 14 characters.",
    "pay-1": "Salaries are paid on the 25th. If that is a weekend, payment arrives on the Friday before.",
    "remote-1": "Agree on home days with your team. You may work from home up to three days a week.",
}
cases = [   # question, right passage, a string the answer must contain
    ("How many days of paid leave do I get each year?", "leave-1", "25"),
    ("When is a doctor's note needed?", "sick-1", "three days"),
    ("Is first class allowed on journeys?", "travel-1", "four hours"),
    ("How much of the hotel costs are refunded per night?", "travel-2", "140"),
    ("Where do I report a lost laptop?", "laptop-1", "security team"),
    ("How many characters must passwords have?", "access-1", "14"),
    ("When are salaries paid?", "pay-1", "25th"),
    ("How many days a week may I work from home?", "remote-1", "three days"),
]
STOP = set("a an the of to is are be do does i you my your we it in on at for and or if can may how what when where who with by from that this must many much have get".split())
words = lambda text: {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}

# %% [markdown]
# ### The mock model
#
# The **mock** stands in for a real model. It is deterministic and free, and it behaves in one realistic way: it can only use what is in the prompt. It picks the sentence of the context that shares the most words with the question. If nothing matches, it says so.

# %%
def mock_model(prompt):
    context, question = prompt.split("QUESTION:")
    best, source, best_score = None, None, 0
    for line in context.splitlines():
        m = re.match(r"\[([\w-]+)\] (.*)", line)
        if not m:
            continue
        for sentence in re.split(r"(?<=\.)\s+", m.group(2)):
            score = len(words(sentence) & words(question))
            if score > best_score:
                best, source, best_score = sentence, m.group(1), score
    return json.dumps({"answer": best or "I could not find this in the handbook.", "source": source})

# %%
def retrieve(s):
    q = words(s["question"])
    ranked = sorted(handbook, key=lambda i: -len(q & words(handbook[i])))
    return {"passages": ranked[:s["k"]]}

def build_prompt(s):
    lines = [f"[{i}] {handbook[i]}"[:s["max_chars"]] for i in s["passages"]]
    return {"prompt": "Answer from the passages.\n" + "\n".join(lines) + "\nQUESTION: " + s["question"]}

def generate(s):
    return {"raw": mock_model(s["prompt"])}

def parse(s):
    out = json.loads(s["raw"])
    return {"answer": out["answer"], "source": out["source"]}

STAGES = [retrieve, build_prompt, generate, parse]
SETTINGS = {"k": 3, "max_chars": 80}

def ask(question, settings=SETTINGS, stages=STAGES):
    state, trace = {"question": question, **settings}, []
    for stage in stages:
        t0 = time.perf_counter()
        added = stage(state)
        trace.append(dict(stage=stage.__name__, ms=1000 * (time.perf_counter() - t0), added=added))
        state.update(added)
    return state, trace

state, trace = ask("When are salaries paid?")
print("answer:", state["answer"], "| source:", state["source"])
for t in trace:
    print(f"  {t['stage']:13s}{t['ms']:6.2f} ms   adds {list(t['added'])}")

# %% [markdown]
# End to end on the first try, with all four stages in their simplest form. Now the evaluation hook: one function that runs all cases, scores each **stage** where it can, and returns rows you can compare later.
#
# ## 8. Debugging an application

# %%
def evaluate_app(settings=SETTINGS, stages=STAGES):
    rows = []
    for question, passage, must_contain in cases:
        s, _ = ask(question, settings, stages)
        rows.append(dict(question=question, retrieved=passage in s["passages"], in_prompt=must_contain in s["prompt"], correct=must_contain in s["answer"], answer=s["answer"]))
    return rows

def summary(rows):
    return {k: f"{sum(r[k] for r in rows)}/{len(rows)}" for k in ("retrieved", "in_prompt", "correct")}

before = evaluate_app()
print(summary(before))
for r in before:
    if not r["correct"]:
        print("WRONG:", r["question"], "->", r["answer"])

# %% [markdown]
# Several answers are wrong. The tempting reaction is to rewrite the prompt or to blame the model. The stage scores say otherwise: the right passage is **retrieved** every time, but the fact is often no longer **in the prompt**. The fault lies between those two points.
#
# **Trace one failing request** and look at what the model really received.

# %%
failing = next(r["question"] for r in before if not r["correct"])
state, trace = ask(failing)
print(state["prompt"])

# %% [markdown]
# The passages are cut in the middle of a sentence. `max_chars` limits each line to 80 characters, and the fact often sits in the second sentence.
#
# **Make a minimal reproduction**: the smallest input that still shows the fault, with every other stage removed. It becomes a test that stays in the project.

# %%
def keeps_whole_passage(build):
    """The stage must not cut a passage. Independent of retrieval, model and parser."""
    s = {"question": "q", "passages": ["travel-2"], "max_chars": 80}
    return handbook["travel-2"] in build(s)["prompt"]

print("passes with the current stage:", keeps_whole_passage(build_prompt))

# %% [markdown]
# **Fix one thing.** We keep a limit, since prompts cannot grow without bound, but it now applies to the whole context and drops complete passages from the end.

# %%
def build_prompt_whole(s, budget=600):
    lines, used = [], 0
    for i in s["passages"]:
        line = f"[{i}] {handbook[i]}"
        if lines and used + len(line) > budget:
            break                                   # drop whole passages, never half of one
        lines.append(line)
        used += len(line)
    return {"prompt": "Answer from the passages.\n" + "\n".join(lines) + "\nQUESTION: " + s["question"]}

print("passes with the new stage:    ", keeps_whole_passage(build_prompt_whole))

# %% [markdown]
# **Evaluate before and after**, on all cases and case by case. An average can improve while single cases break, so list both directions.

# %%
after = evaluate_app(stages=[retrieve, build_prompt_whole, generate, parse])
print("before:", summary(before))
print("after: ", summary(after))
print("fixed: ", [a["question"] for a, b in zip(after, before) if a["correct"] and not b["correct"]])
print("broken:", [a["question"] for a, b in zip(after, before) if b["correct"] and not a["correct"]])

# %% [markdown]
# The order was: trace, isolate, reproduce, fix one thing, compare. We never touched the instructions or the model, and we now have a test that stops the fault from returning.
#
# These cases were also used to find the fault, so the final score is not a fair estimate for new questions. That needs the held-out set (week 51).
#
# # Part C · The mid-point review
#
# ## 9. Planned against actual
#
# Halfway through, compare the hours you planned for the finished items with the hours they took. The ratio predicts the rest better than your hopes do.

# %%
plan = [("task and tests", 2), ("metric, test set", 2), ("baselines", 3), ("learned positions", 3), ("rotary, tested", 4), ("comparison", 3), ("paper", 6), ("README", 3)]
actual = {"task and tests": 3.0, "metric, test set": 1.5, "baselines": 4.0, "learned positions": 3.5, "rotary, tested": 6.0}   # example numbers

done_planned = sum(h for n, h in plan if n in actual)
done_actual = sum(actual.values())
ratio = done_actual / done_planned
left_planned = sum(h for n, h in plan if n not in actual)
print(f"finished items: planned {done_planned} h, took {done_actual} h, ratio {ratio:.2f}")
print(f"still to do: planned {left_planned} h, at the same ratio {left_planned * ratio:.1f} h")
print(f"projected finish: {done_actual + left_planned * ratio:.1f} h of 34")

# %% [markdown]
# The projection lands just inside the budget, with almost no buffer. The honest decision here is to drop the optional items now. In your own review, write the decision into the journal, whatever it is.
#
# ## On your own machine
#
# The same runner with files. Each run gets its own folder, and nothing is ever overwritten.
#
# ```python
# from pathlib import Path
#
# folder = Path("runs") / run_id(cfg)
# folder.mkdir(parents=True, exist_ok=False)          # refuse to overwrite an old run
# (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
#
# with open(folder / "log.jsonl", "a") as f:          # one JSON object per line, written as you go
#     f.write(json.dumps({"step": step, "loss": loss.item()}) + "\n")
#
# torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, folder / "last.pt")
# ```
#
# For the application, replace `mock_model` with a call to a real model behind the **same** function signature, read the key from an environment variable, and keep the mock for your tests.
#
# ## Recap
#
# - A run is a config. The same config gives the same numbers, and a resumed run ends where an uninterrupted one does.
# - Five checks in a fixed order find most training faults: data, loss at the start, one batch, gradient norms, learning rate.
# - Configs that differ in one field are the only fair comparison.
# - In an application, score each stage. The first stage whose score drops contains the fault.
# - At the mid-point, the ratio of actual to planned hours decides what gets cut.
#
# Next: the practice notebook, which is a bug hunt.
