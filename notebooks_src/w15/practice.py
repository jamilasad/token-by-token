# %% [markdown]
# # Week 15 · Practice: a neural language model
#
# Six exercises that build the whole pipeline, and a small open task at the end.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# The exercises build on each other, so do them in order.

# %%
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

names = """
hazelden alderstow wrenton whitdale dunwell brightmere linford hazelwell ambershaw selden saltward otterwell ambermere goldton raventhorpe brookton
greenshaw sandburn bramlow salthill mossley millwick greenmouth keldhurst sandport greenby merness barrowstead silverstow kingsford longward elmlow
winhill fairburn dunward stonewick redwood foxhill thornness redness kingston swanward millport longley sandham caldwald saltport longfield rookridge
merhill oakness ottermere wrenridge greenthorpe yarthorpe rushburn wetherfield wethergate claywood swanworth swanstow bramcote keldford brightstead
corngate holmridge wildmere birchwald barrowwell bramwood otterridge yarfield merhurst marlwick selshaw colddale kingsstead ravenridge amberfield
bramwick keldgate saltridge clayton amberward woodhill chalhurst dunmouth fairward yarmere greenridge caldhurst wethershaw lincombe longdale millcote
wildden marlmere ravenley marlworth sandfield woodham thornbury sandby redford chalcombe dunness heronstow oakwell sandwald winward keldwald eastworth
alderthorpe rookdale sandthorpe standen rushness cornmouth pennfield wetherwell hazelstead larkness merworth larkstead merley selthorpe dunhill
fairden greencote eastwick claycote ravencote barrowcote selmouth alderstead brookhurst wildholt holmcombe thornwood seldale ashcote rookhurst
claydale marlwell keldham northstead keldton eastcote alderton birchmouth stonehurst yarley saltness cornmere alderwick goldholt rookgate otterby
birchshaw bramness amberwood woodward kingsburn dunbury kingsworth heronhurst saltham linstead caldley barrowhill ottermouth caldbury coldshaw linburn
saltthorpe woodley ottercombe ottercote glenstow amberham birchridge kingsdale faircote wincombe carnwick greenward wrenwell hazelham swanwald
chalfield milldale millbury elmhill heronwell linham greenwick rushfield silverwick mossward holmburn northhurst stoneworth silverness longcombe
marlbury reddale bramthorpe swanmouth northworth cornworth glenby holmdale bramham silverstead saltmere oakfield saltmouth keldburn longton elmden
wrenlow caldwood cornthorpe swanness ravenness wetherford stanton alderwell clayby claybury kingsport claywell mosswald selhurst kingslow carnden
larkwood yarshaw thornward greenstead stanmouth silverby brookford northgate brookden ravenbury kingsham mossford larkridge brookcombe linhill
ravenward oakwick keldlow dunholt hazelfield cornham woodness glenbury ambermouth heronmouth silvershaw wildstow stonestow wetherholt alderridge
carngate heronwood fernlow barrowridge elmford elmport cornhurst swanden penngate goldford alderlow whitwood pennley wildthorpe barrowbury rookburn
barrowport rookworth saltgate ravenstow stanport elmmere ashcombe dungate stanthorpe pennthorpe longford linwell fernton whitness goldham elmstow
stonewell fairwald
""".split()
symbols = list(".abcdefghijklmnopqrstuvwxyz")      # a list of 27 symbols: the dot, then a to z
stoi = {s: i for i, s in enumerate(symbols)}
print(len(names), "names")

# %% [markdown]
# ## Exercise 1 · Split without leaking
#
# Write `split_names(names, seed)`. It shuffles a **copy** of the list with `random.Random(seed)`, and returns three lists: 80% training, 10% validation, and the rest as test. Use `int(...)` for the cut points.

# %%
def split_names(names, seed):
    ### BEGIN SOLUTION
    items = list(names)
    random.Random(seed).shuffle(items)
    a, b = int(0.8 * len(items)), int(0.9 * len(items))
    return items[:a], items[a:b], items[b:]
    ### END SOLUTION

# %%
before = list(names)
tr, va, te = split_names(names, 0)
assert names == before, "do not change the list that was passed in"
assert (len(tr), len(va), len(te)) == (240, 30, 30), f"unexpected sizes {(len(tr), len(va), len(te))}"
assert set(tr) | set(va) | set(te) == set(names) and not set(tr) & set(va) and not set(tr) & set(te), "every name belongs to exactly one part"
assert split_names(names, 0)[1] == va and split_names(names, 1)[1] != va, "the split should depend on the seed and on nothing else"
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · The sliding window
#
# Write `build_dataset(some_names, n)`. It returns `X` of shape `(N, n)` and `Y` of shape `(N,)`, both tensors of integers. Pad the start with 0, and use the closing dot as the last target of every name.

# %%
def build_dataset(some_names, n):
    ### BEGIN SOLUTION
    X, Y = [], []
    for name in some_names:
        context = [0] * n
        for ch in name + ".":
            X.append(context)
            Y.append(stoi[ch])
            context = context[1:] + [stoi[ch]]
    return torch.tensor(X), torch.tensor(Y)
    ### END SOLUTION

# %%
X, Y = build_dataset(["fen"], 2)
assert X.tolist() == [[0, 0], [0, 6], [6, 5], [5, 14]], f"unexpected contexts {X.tolist()}"
assert Y.tolist() == [6, 5, 14, 0], "the targets should be f, e, n and the dot"
X, Y = build_dataset(tr, 4)
assert X.shape == (sum(len(w) + 1 for w in tr), 4), "one example per letter, plus one per name for the dot"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Forward pass from raw tensors
#
# Given `ids` of shape `(batch, n)` and the parameters, return the logits of shape `(batch, 27)`: look up, concatenate, tanh layer, output layer.
#
# <details><summary>Hint</summary>
#
# `E[ids]` has shape `(batch, n, d)`. Lay the last two axes end to end with `.flatten(1)`.
#
# </details>

# %%
def forward(ids, E, W1, b1, W2, b2):
    ### BEGIN SOLUTION
    x = E[ids].flatten(1)
    h = torch.tanh(x @ W1 + b1)
    return h @ W2 + b2
    ### END SOLUTION

# %%
g = torch.Generator().manual_seed(0)
E, W1, b1 = torch.randn(27, 5, generator=g), torch.randn(15, 11, generator=g), torch.randn(11, generator=g)
W2, b2 = torch.randn(11, 27, generator=g), torch.randn(27, generator=g)
ids = torch.tensor([[1, 2, 3], [3, 2, 1]])
out = forward(ids, E, W1, b1, W2, b2)
assert out.shape == (2, 27), f"expected (2, 27), got {tuple(out.shape)}"
assert not torch.allclose(out[0], out[1]), "abc and cba must give different logits: concatenate, do not add"
one = torch.tanh(torch.cat([E[1], E[2], E[3]]) @ W1 + b1) @ W2 + b2
assert torch.allclose(out[0], one, atol=1e-5), "the first letter should come first in the concatenated vector"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · A module and its parameter count
#
# Write the module with three layers named `emb`, `hidden` and `out`. Then write `count_parameters(n, d, hidden, vocab)`, which computes the number of parameters from the sizes alone, **without building the model**.

# %%
class NeuralLM(nn.Module):
    def __init__(self, n, d, hidden, vocab=27):
        super().__init__()
        ### BEGIN SOLUTION
        self.emb = nn.Embedding(vocab, d)
        self.hidden = nn.Linear(n * d, hidden)
        self.out = nn.Linear(hidden, vocab)
        ### END SOLUTION

    def forward(self, ids):
        ### BEGIN SOLUTION
        return self.out(torch.tanh(self.hidden(self.emb(ids).flatten(1))))
        ### END SOLUTION

def count_parameters(n, d, hidden, vocab=27):
    ### BEGIN SOLUTION
    return vocab * d + (n * d * hidden + hidden) + (hidden * vocab + vocab)
    ### END SOLUTION

# %%
assert NeuralLM(3, 6, 64)(torch.zeros(5, 3, dtype=torch.long)).shape == (5, 27), "one row of 27 logits per example"
for sizes in [(3, 6, 64), (1, 2, 8), (6, 10, 100)]:
    real = sum(p.numel() for p in NeuralLM(*sizes).parameters())
    assert count_parameters(*sizes) == real, f"for {sizes} the model has {real} parameters, you computed {count_parameters(*sizes)}"
print("✓ Exercise 4   n = 3, d = 6, hidden = 64 gives", count_parameters(3, 6, 64), "parameters")

# %% [markdown]
# ## Exercise 5 · Train it and beat the baseline
#
# Write `train(model, X, Y, steps, lr, batch, seed)`: plain SGD on random mini-batches. Draw the example numbers with the generator given in the code. Return the list of mini-batch losses.
#
# The check trains your model with context 3 and requires a validation loss clearly below that of a smoothed bigram table.

# %%
def train(model, X, Y, steps, lr, batch=64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    ### BEGIN SOLUTION
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        i = torch.randint(len(X), (batch,), generator=gen)
        loss = F.cross_entropy(model(X[i]), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
    ### END SOLUTION

# %%
counts = torch.ones(27, 27)
for w in tr:
    for a, b in zip("." + w, w + "."):
        counts[stoi[a], stoi[b]] += 1
P = counts / counts.sum(1, keepdim=True)
X1, Y1 = build_dataset(va, 1)
bigram = -P[X1[:, 0], Y1].log().mean().item()

X3, Y3 = build_dataset(tr, 3)
X3v, Y3v = build_dataset(va, 3)
torch.manual_seed(0)
model = NeuralLM(3, 6, 64)
losses = train(model, X3, Y3, steps=1500, lr=0.3)
assert len(losses) == 1500, "return one loss per step"
val = F.cross_entropy(model(X3v), Y3v).item()
assert val < bigram - 0.2, f"validation loss {val:.2f} should be well below the bigram's {bigram:.2f}"
print(f"✓ Exercise 5   bigram {bigram:.2f}, network {val:.2f}")

# %% [markdown]
# ## Exercise 6 · Search the learning rate
#
# Write `lr_search(rates, steps)`. For each rate: set `torch.manual_seed(0)`, build a fresh `NeuralLM(3, 6, 64)`, train it on `X3, Y3`, and record the loss on the **whole** training set afterwards. Return the list of losses.
#
# Then write `pick(rates, losses)`: return the largest rate that is strictly smaller than the rate with the lowest loss. That is the lesson's advice: take a rate a little under the one with the lowest loss. If the lowest loss belongs to the smallest rate, return that rate.

# %%
def lr_search(rates, steps=100):
    ### BEGIN SOLUTION
    out = []
    for lr in rates:
        torch.manual_seed(0)
        m = NeuralLM(3, 6, 64)
        train(m, X3, Y3, steps, lr)
        with torch.no_grad():
            out.append(F.cross_entropy(m(X3), Y3).item())
    return out
    ### END SOLUTION

def pick(rates, losses):
    ### BEGIN SOLUTION
    best = rates[losses.index(min(losses))]
    smaller = [r for r in rates if r < best]
    return max(smaller) if smaller else best
    ### END SOLUTION

# %%
rates = [0.001, 0.01, 0.1, 0.3, 1.0, 10.0]
found = lr_search(rates)
for r, l in zip(rates, found):
    print(f"   rate {r:<6} loss {l:.2f}")
assert found[0] > 3.0, "a rate of 0.001 should hardly move in 100 steps (did you start from a fresh model each time?)"
assert found[-1] > min(found) + 1, "a rate of 10 should do much worse than the best"
assert pick([0.1, 1.0, 10.0], [2.5, 2.0, 9.0]) == 0.1 and pick([0.1, 1.0], [1.0, 3.0]) == 0.1, "check the rule for the choice"
print("✓ Exercise 6   chosen rate:", pick(rates, found))

# %% [markdown]
# ## Exercise 7 · Sample with a temperature
#
# Write `sample_name(model, n, temperature, gen)`. Start from `n` zeros and repeat: compute the logits, divide them by `temperature`, apply softmax, draw one symbol, slide the window. Stop at the dot or after 20 letters. Return the name without the dot.
#
# A temperature below 1 makes the likely letters even more likely, and one above 1 evens them out. You will meet this knob again in week 22.
#
# **Then explore on your own:** which temperature gives the names you like best? How many are copies of training names?

# %%
@torch.no_grad()
def sample_name(model, n, temperature, gen):
    ### BEGIN SOLUTION
    context, out = [0] * n, ""
    while len(out) < 20:
        p = torch.softmax(model(torch.tensor([context]))[0] / temperature, dim=0)
        i = torch.multinomial(p, 1, generator=gen).item()
        if i == 0:
            break
        out += symbols[i]
        context = context[1:] + [i]
    return out
    ### END SOLUTION

# %%
gen = torch.Generator().manual_seed(1)
cold = [sample_name(model, 3, 0.05, gen) for _ in range(30)]
warm = [sample_name(model, 3, 1.0, gen) for _ in range(30)]
assert all("." not in w and len(w) <= 20 for w in cold + warm), "leave the dot out and stop after 20 letters"
assert len(set(cold)) < len(set(warm)), "a low temperature should give far less variety"
print("temperature 0.05:", sorted(set(cold))[:5])
print("temperature 1.0 :", warm[:8])
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A classmate shuffles all (context, target) examples and then puts 10% of them in the validation set. Their validation loss is better than yours. Why should you not be impressed?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Windows from one name now sit in both sets. If "brightmere" gives ten examples and nine are in training, the tenth is almost answered already. The score measures how well the model fills gaps in names it has seen, not how well it handles new names. Splitting by name removes the leak.
# <!-- END SOLUTION -->
#
# **B.** You double the context size from 3 to 6. Which layer grows, and why might the validation loss get worse even though the model sees more?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The hidden layer's weight matrix doubles, because it has one block of weights per position. The embedding table and the output layer stay as they are. The extra weights must be trained on the same number of examples, and each longer context is rarer, so the network can use the additional letters to recognize training names instead of learning general patterns.
# <!-- END SOLUTION -->
#
# **C.** You tried 50 combinations of settings and picked the one with the lowest validation loss, 1.52. The test loss is 1.61. Did something go wrong?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Probably not. With 50 tries, the winner is partly the best and partly the luckiest on that validation set, so its validation score is a little too good. The test set was not used for choosing and gives the fairer estimate. A gap like this is why the third split exists. Report 1.61.
# <!-- END SOLUTION -->
