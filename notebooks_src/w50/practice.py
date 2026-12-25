# %% [markdown]
# # Week 50 · Practice: a bug hunt
#
# Someone has handed you a small language-model project. It runs without a single error message and most of its numbers are wrong. Six bugs are hidden in it. A seventh exercise is about applications.
#
# **How it works**
#
# - Each exercise shows a function from the project **as given**, and runs a check on it. The check fails and prints why.
# - Work out the cause before you type. Then write the corrected function in the next cell, replacing `raise NotImplementedError(...)`.
# - Run the check cell. It prints a tick when the bug is gone.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# None of these bugs stops the program. That is what makes them typical.

# %%
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)

def show(check, function):
    """Run a check on the function as given, and print the complaint and not a long traceback."""
    try:
        check(function)
        print("The check passes.")
    except AssertionError as e:
        print("The check fails:", e)

sentences = ["the cat sat on the mat", "the dog ran to the door", "a bird sang in the tree", "the cat ran to the tree", "a dog sat in the sun",
             "the bird sat on the door", "a cat slept on the mat", "the dog slept in the sun", "a bird ran on the sand", "the sun rose on the sea"]
rng = np.random.default_rng(0)
text = ". ".join(rng.choice(sentences, size=160)) + "."
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
print(len(data), "characters,", len(chars), "different ones")

# %% [markdown]
# ## Bug 1 · The test score is too good
#
# The project cuts the text into overlapping windows and splits the **windows** at random into training and test. The test loss is suspiciously close to the training loss.
#
# The function returns two lists of start positions. A window that starts at `i` covers the characters `i` to `i + length`, both included, because the target of the last input is one step further.

# %%
def split_given(n_chars, length, test_share=0.2, seed=0):
    starts = np.arange(n_chars - length)
    np.random.default_rng(seed).shuffle(starts)
    cut = int(len(starts) * test_share)
    return sorted(starts[cut:].tolist()), sorted(starts[:cut].tolist())        # train, test

def check_1(split):
    train, test = split(1000, 16)
    assert len(train) > 600 and 100 < len(test) < 260, f"expected roughly an 80/20 split, got {len(train)} and {len(test)}"
    covered = lambda starts: {i for s in starts for i in range(s, s + 17)}
    shared = covered(train) & covered(test)
    assert max(max(train), max(test)) + 16 < 1000, "a window runs past the end of the text"
    assert not shared, f"{len(shared)} characters appear in training windows and in test windows"

show(check_1, split_given)

# %% [markdown]
# Write `split_fixed` with the same signature. Split the **text** first, then list the windows inside each part.
#
# <details><summary>Hint</summary>
#
# Choose `cut = int(n_chars * (1 - test_share))`. Training text is `0 … cut - 1` and test text is `cut … n_chars - 1`. A window from `s` needs `s + length` to lie in the same part.
#
# </details>

# %%
def split_fixed(n_chars, length, test_share=0.2, seed=0):
    ### BEGIN SOLUTION
    cut = int(n_chars * (1 - test_share))
    train = list(range(0, cut - length))
    test = list(range(cut, n_chars - length))
    return train, test
    ### END SOLUTION

# %%
check_1(split_fixed)
print("✓ Bug 1 fixed")

# %% [markdown]
# ## Bug 2 · The loss goes to zero within seconds
#
# The model is meant to predict the **next** character. After a few dozen steps the training loss is almost zero, yet the generated text repeats one character for ever.

# %%
def batch_given(data, starts, length):
    x = torch.stack([data[s:s + length] for s in starts])
    y = torch.stack([data[s:s + length] for s in starts])
    return x, y

def check_2(get_batch):
    d = torch.arange(100) * 10
    x, y = get_batch(d, [3, 50], 5)
    assert x.shape == (2, 5) and y.shape == (2, 5), f"shapes should be (2, 5), got {tuple(x.shape)} and {tuple(y.shape)}"
    assert x[0].tolist() == [30, 40, 50, 60, 70], "the inputs should not change"
    assert not torch.equal(x, y), "the target equals the input, so the model learns to copy the character it is looking at"
    assert y[0].tolist() == [40, 50, 60, 70, 80], "each target should be the character one step after its input"

show(check_2, batch_given)

# %%
def batch_fixed(data, starts, length):
    ### BEGIN SOLUTION
    x = torch.stack([data[s:s + length] for s in starts])
    y = torch.stack([data[s + 1:s + length + 1] for s in starts])
    return x, y
    ### END SOLUTION

# %%
check_2(batch_fixed)
print("✓ Bug 2 fixed")

# %% [markdown]
# ## Bug 3 · Training gets worse the longer it runs
#
# The loss falls at first. Then it swings more and more, whatever the learning rate. Read the training step line by line and compare it with the loop from week 10.

# %%
def step_given(model, opt, x, y):
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    opt.step()
    return loss.item()

def check_3(train_step):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Embedding(5, 8), nn.Linear(8, 5))
    x, y = torch.randint(0, 5, (4, 6)), torch.randint(0, 5, (4, 6))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    before = [p.detach().clone() for p in model.parameters()]
    train_step(model, opt, x, y)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters())), "the step does not change the weights"
    train_step(model, opt, x, y)
    snapshot = copy.deepcopy(model)
    train_step(model, opt, x, y)                                   # the third step, compared with a step done by hand
    for p in snapshot.parameters():
        p.grad = None
    F.cross_entropy(snapshot(x).flatten(0, 1), y.flatten()).backward()
    with torch.no_grad():
        expected = [p - 0.1 * p.grad for p in snapshot.parameters()]
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(expected, model.parameters())), "the third update uses more than the current gradient: something is left over from earlier steps"

show(check_3, step_given)

# %%
def step_fixed(model, opt, x, y):
    ### BEGIN SOLUTION
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()
    ### END SOLUTION

# %%
check_3(step_fixed)
print("✓ Bug 3 fixed")

# %% [markdown]
# ## Bug 4 · Brilliant in training, useless when generating
#
# The training and test losses are both far too low, but sampling gives nonsense. Low on **held-out** data as well: so it is not overfitting. The model is seeing something at test time that it will not have when it generates.
#
# The function returns a matrix of attention weights from a matrix of scores, with the future hidden.
#
# <details><summary>Hint</summary>
#
# Print the weights for `torch.zeros(4, 4)`. In the first row, only the first entry may be different from zero. Then read what the `diagonal` argument of `torch.triu` means.
#
# </details>

# %%
def causal_weights_given(scores):
    n = scores.shape[-1]
    hide = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=2)
    return scores.masked_fill(hide, float("-inf")).softmax(-1)

def check_4(causal_weights):
    w = causal_weights(torch.zeros(4, 4))
    assert torch.isfinite(w).all(), "there are undefined numbers in the weights: is a whole row hidden?"
    assert torch.allclose(w.sum(-1), torch.ones(4)), "each row should sum to 1: hide before the softmax, not after"
    assert (w.diagonal() > 0).all(), "a token must be allowed to look at itself"
    leak = [(i, j) for i in range(4) for j in range(4) if j > i and w[i, j] > 0]
    assert not leak, f"position {leak[0][0]} can see position {leak[0][1]}, which is the answer it should predict"
    assert np.isclose(w[3, 0].item(), 0.25), "the past must stay visible"

show(check_4, causal_weights_given)

# %%
def causal_weights_fixed(scores):
    ### BEGIN SOLUTION
    n = scores.shape[-1]
    hide = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    return scores.masked_fill(hide, float("-inf")).softmax(-1)
    ### END SOLUTION

# %%
check_4(causal_weights_fixed)
print("✓ Bug 4 fixed")

# %% [markdown]
# ## Bug 5 · The same model gets a different score each time
#
# The model uses dropout (week 11). Evaluate it twice on the same data and the two losses differ, and both are worse than they should be.
#
# Your version must leave the model in the mode it found it in, because the training loop carries on afterwards.

# %%
def evaluate_given(model, x, y):
    with torch.no_grad():
        return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()

def check_5(evaluate):
    torch.manual_seed(2)
    model = nn.Sequential(nn.Embedding(5, 16), nn.Dropout(0.5), nn.Linear(16, 5))
    x, y = torch.randint(0, 5, (8, 6)), torch.randint(0, 5, (8, 6))
    model.train()
    a, b = evaluate(model, x, y), evaluate(model, x, y)
    assert a == b, f"two evaluations of the same model on the same data gave {a:.4f} and {b:.4f}"
    assert model.training, "the model was in training mode before the call and should be again after it"
    model.eval()
    evaluate(model, x, y)
    assert not model.training, "the model was in evaluation mode before the call and should stay there"

show(check_5, evaluate_given)

# %%
def evaluate_fixed(model, x, y):
    ### BEGIN SOLUTION
    was_training = model.training
    model.eval()
    with torch.no_grad():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    model.train(was_training)
    return loss
    ### END SOLUTION

# %%
check_5(evaluate_fixed)
print("✓ Bug 5 fixed")

# %% [markdown]
# ## Bug 6 · The reported number uses the wrong split
#
# During training the project saves the loss on three splits at every checkpoint. At the end it must pick **one** checkpoint and report its test loss. The function returns `(index of the chosen checkpoint, reported test loss)`.
#
# The given version looks harmless and reports a number that is too good on average. Why?

# %%
def report_given(history):
    best = min(range(len(history)), key=lambda i: history[i]["test"])
    return best, history[best]["test"]

def check_6(report):
    history = [dict(train=2.0, val=2.1, test=2.2), dict(train=1.2, val=1.40, test=1.55), dict(train=0.9, val=1.35, test=1.50), dict(train=0.6, val=1.42, test=1.44), dict(train=0.3, val=1.80, test=1.75)]
    chosen, value = report(history)
    assert chosen != 3, "checkpoint 3 was chosen because it has the lowest test loss, so the test set took part in a decision"
    assert chosen != 4, "checkpoint 4 has the lowest training loss, which rewards overfitting"
    assert chosen == 2, "the choice should be made on the validation split"
    assert value == 1.50, "after choosing, report the test loss of that checkpoint"

show(check_6, report_given)

# %%
def report_fixed(history):
    ### BEGIN SOLUTION
    best = min(range(len(history)), key=lambda i: history[i]["val"])
    return best, history[best]["test"]
    ### END SOLUTION

# %%
check_6(report_fixed)
print("✓ Bug 6 fixed")

# %% [markdown]
# How much does Bug 6 matter? Imagine 20 checkpoints that are all **equally good**, with true loss 1.5, measured with a little noise. Choosing on the test split reports the luckiest one:

# %%
noise = np.random.default_rng(0)
too_good, fair = [], []
for _ in range(2000):
    history = [dict(train=0.0, val=1.5 + noise.normal(0, 0.03), test=1.5 + noise.normal(0, 0.03)) for _ in range(20)]
    too_good.append(report_given(history)[1])
    fair.append(report_fixed(history)[1])
print(f"true loss 1.500   chosen on test: {np.mean(too_good):.3f}   chosen on validation: {np.mean(fair):.3f}")

# %% [markdown]
# ## All six together
#
# This cell needs no work from you. It trains the same small model three times: with every given function, with only Bug 3 repaired, and with every function repaired. Then it asks each one for an honest number: the loss when predicting the next character of the last fifth of the text, with a correct mask and dropout off.

# %%
class TinyLM(nn.Module):
    def __init__(self, vocab, weights, d=48, length=16):
        super().__init__()
        self.weights = weights
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(length, d)
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.drop = nn.Dropout(0.1)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.out = nn.Linear(d, vocab)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        h = h + self.weights(self.q(h) @ self.k(h).transpose(-2, -1) / math.sqrt(h.shape[-1])) @ self.v(h)
        return self.out(h + self.ff(self.drop(h)))

def project(split, get_batch, train_step, causal_weights, evaluate, steps=300):
    torch.manual_seed(0)
    train, test = split(len(data), 16)
    model = TinyLM(len(chars), causal_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    pick = np.random.default_rng(1)
    for _ in range(steps):
        train_step(model, opt, *get_batch(data, pick.choice(train, 32), 16))
    claimed = evaluate(model, *get_batch(data, test[:400], 16))
    model.weights = causal_weights_fixed                             # the honest exam, the same for both
    honest = evaluate_fixed(model, *batch_fixed(data, split_fixed(len(data), 16)[1], 16))
    return claimed, honest

as_given = project(split_given, batch_given, step_given, causal_weights_given, evaluate_given)
repaired = project(split_fixed, batch_fixed, step_fixed, causal_weights_fixed, evaluate_fixed)
only_3 = project(split_given, batch_given, step_fixed, causal_weights_given, evaluate_given)
for name, (claimed, honest) in [("as given", as_given), ("only bug 3 repaired", only_3), ("all repaired", repaired)]:
    print(f"{name:20s} claims a loss of {claimed:8.3f}   honest loss {honest:8.3f}")
print(f"guessing at random would give {math.log(len(chars)):.3f}")

# %% [markdown]
# Read the rows from top to bottom.
#
# - As given, the leftover gradients make training explode. That bug is loud, so you would find it first.
# - With only the loud bug repaired, the project looks finished: it claims a loss near zero. Its honest loss is worse than guessing at random. This is the dangerous state, because nothing on the screen asks you to keep looking.
# - Repaired, the claim and the honest number are close to each other. The claimed loss went **up** compared with the row above, and the model became far better.
#
# ## Exercise 7 · Shrink a failing request
#
# Now an application. A pipeline crashes or answers wrongly on a prompt of twelve lines, and you want the **minimal reproduction**: the smallest set of lines that still shows the fault.
#
# Write `shrink(lines, fails)`. `fails(lines)` returns `True` when the fault is still there. Go through the lines, try to remove each one, and keep the removal if the fault remains. Repeat until a complete pass removes nothing. Keep the original order.
#
# <details><summary>Hint</summary>
#
# Inside a `while` loop, walk over the indices. `shorter = lines[:i] + lines[i + 1:]`. If `fails(shorter)`, continue with `shorter` at the same index, otherwise move on to the next index.
#
# </details>

# %%
def shrink(lines, fails):
    ### BEGIN SOLUTION
    lines, changed = list(lines), True
    while changed:
        changed, i = False, 0
        while i < len(lines):
            shorter = lines[:i] + lines[i + 1:]
            if fails(shorter):
                lines, changed = shorter, True
            else:
                i += 1
    return lines
    ### END SOLUTION

# %%
prompt = ["You answer questions about invoices.", "Be polite.", "Answer in JSON.", "Example: {\"total\": 12}", "Never mention discounts.", "The customer is called Ada.",
          "Order 1: 3 lamps", "Order 2: 1 desk", "Note: price is {unknown}", "Order 3: 2 chairs", "Think step by step.", "What is the total?"]

calls = []
def fails(lines):
    """The planted fault: the template engine breaks when it meets an unquoted {name} after the word JSON was requested."""
    calls.append(len(lines))
    joined = "\n".join(lines)
    return "JSON" in joined and "{unknown}" in joined

original = list(prompt)
small = shrink(prompt, fails)
assert prompt == original, "do not change the list you were given: work on a copy"
assert fails(small), "the shrunken prompt no longer shows the fault"
assert small == ["Answer in JSON.", "Note: price is {unknown}"], f"two lines are enough, got {len(small)}: {small}"
assert shrink(["a", "b"], lambda ls: True) == [], "if the fault is there without any lines, the answer is the empty list"
print(f"✓ Exercise 7   from {len(prompt)} lines to {len(small)}:", small)

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Which of the six bugs would the test "overfit one batch" have caught, and which would it have missed?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It fails visibly only when training itself is broken, so the missing `zero_grad` is the one it has a chance to reveal, through a loss that swings and does not settle. Copying targets and seeing the future both make one batch **easier** to memorize, so the test passes with flying colors. The leak in the split, dropout during evaluation and the choice on the test split are about measurement, and the test never touches them. Passing the test means the learning machinery works. It does not mean that the task is the right one.
# <!-- END SOLUTION -->
#
# **B.** Four of the six bugs made a number look better than it should. Why are such bugs more dangerous than those that make it look worse?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** A bad number makes you search until you find the cause. A good number makes you celebrate and write it down. Nobody debugs success, so the bug survives into the report. The habit that helps is to treat a result better than expected as a symptom, and to ask which leak could have produced it.
# <!-- END SOLUTION -->
#
# **C.** You fix the prompt template and at the same time switch to a new model version. The score rises by six points. What do you know, and what would you do next?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** You know that the pair of changes scores higher on these cases, if the gain is larger than the noise. You do not know which change did it, or whether one of them did harm that the other covered. Run the two missing combinations: new template with the old model, and old template with the new model. With all four numbers you can see each effect and whether they depend on each other.
# <!-- END SOLUTION -->
