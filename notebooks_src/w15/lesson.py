# %% [markdown]
# # Week 15 · A neural language model
#
# This notebook builds a character-level language model with a hidden layer, trains it on invented town names, and compares it with counting.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A dataset of (context, target) examples, split by name
# 2. The bigram baseline from week 12, scored on names it has not seen
# 3. The network, first with raw tensors and then as a module
# 4. A learning-rate search
# 5. Training, and a comparison on validation data
# 6. Hidden size and context size, tested one at a time
# 7. New names, and a look at the learned letter vectors

# %%
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

random.seed(0)
torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)

# %% [markdown]
# ## 1. The data
#
# 360 town names, all invented for this course by joining old-sounding parts. The parts are never told to the model.

# %%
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
stonewell fairwald ravencombe oakgate holmton blackwald thorncote stanshaw holmstow oakport greenwood fernham rookward selwick elmridge holmwick
rushward dunthorpe rushwell pennworth alderford caldstead birchcombe selworth ashmere caldlow eaststead yarbury brightshaw barrowfield northcombe
wrenmouth fernward linward larkthorpe greenlow kelddale hazeldale bramhurst caldholt marlhill brookby mosswood silverport linstow mercote millness
ravenlow ravenwell chalwell dundale coldby wildbury barrowmere larkward oakford pennton goldstead woodcombe keldport redlow fernbury
""".split()
print(len(names), "names, for example", names[:5])
print("shortest:", min(names, key=len), "  longest:", max(names, key=len))

# %% [markdown]
# The vocabulary has 27 symbols. Number 0 is a dot, which marks both the start and the end of a name.

# %%
symbols = ["."] + [chr(ord("a") + i) for i in range(26)]
stoi = {s: i for i, s in enumerate(symbols)}
V = len(symbols)
print(V, "symbols;  '.' ->", stoi["."], "  a ->", stoi["a"], "  z ->", stoi["z"])

# %% [markdown]
# Slide a window over each name. Look at the examples for one word and check them against the first figure on the lesson page.

# %%
def build_dataset(some_names, n):
    X, Y = [], []
    for name in some_names:
        context = [0] * n
        for ch in name + ".":
            X.append(context)
            Y.append(stoi[ch])
            context = context[1:] + [stoi[ch]]       # drop the oldest symbol, append the newest
    return torch.tensor(X), torch.tensor(Y)

X, Y = build_dataset(["wrenton"], 3)
for x, y in zip(X.tolist(), Y.tolist()):
    print("".join(symbols[i] for i in x), "->", symbols[y])
print("X:", tuple(X.shape), "  Y:", tuple(Y.shape))

# %% [markdown]
# Now the splits: 80% training, 10% validation, 10% test. We split the **names**, not the examples, so that no name has windows on both sides. The test names go in a drawer until the end.

# %%
shuffled = names[:]
random.shuffle(shuffled)
a, b = int(0.8 * len(names)), int(0.9 * len(names))
train_names, val_names, test_names = shuffled[:a], shuffled[a:b], shuffled[b:]
print("names   :", len(train_names), len(val_names), len(test_names))
print("overlap :", set(train_names) & set(val_names), set(train_names) & set(test_names))

n = 3
Xtr, Ytr = build_dataset(train_names, n)
Xva, Yva = build_dataset(val_names, n)
print("examples:", len(Xtr), "train,", len(Xva), "validation")

# %% [markdown]
# ### How empty would a count table be?
#
# With three letters of context there are 27 × 27 × 27 possible rows.

# %%
seen = {tuple(x) for x in Xtr.tolist()}
missing = sum(tuple(x) not in seen for x in Xva.tolist())
print(f"rows in the table: {V ** 3:,}   rows with at least one count: {len(seen)}")
print(f"validation contexts whose row is empty: {missing} of {len(Xva)} ({missing / len(Xva):.0%})")

# %% [markdown]
# Even on names built from the same parts, some contexts have never been seen, and most of the others only once or twice.
#
# ## 2. The baseline: a bigram model
#
# Any new model needs something to beat. Count pairs on the training names, add 1 to every count (week 12), normalize the rows, and score with the average negative log-likelihood.

# %%
counts = torch.zeros(V, V)
for name in train_names:
    s = "." + name + "."
    for c1, c2 in zip(s, s[1:]):
        counts[stoi[c1], stoi[c2]] += 1
P = (counts + 1) / (counts + 1).sum(dim=1, keepdim=True)

def bigram_loss(some_names):
    X1, Y1 = build_dataset(some_names, 1)
    return -P[X1[:, 0], Y1].log().mean().item()

print(f"knows nothing (log 27): {math.log(27):.3f}")
print(f"bigram, training      : {bigram_loss(train_names):.3f}")
print(f"bigram, validation    : {bigram_loss(val_names):.3f}   <- the number to beat")

# %% [markdown]
# ## 3. The network with raw tensors
#
# One forward pass by hand, with every shape printed. The sizes are $n = 3$ letters, $d = 6$ numbers per letter and 64 hidden units.

# %%
d, hidden = 6, 64
g = torch.Generator().manual_seed(1)
E = torch.randn(V, d, generator=g)
W1 = torch.randn(n * d, hidden, generator=g) / math.sqrt(n * d)
b1 = torch.zeros(hidden)
W2 = torch.randn(hidden, V, generator=g) * 0.01
b2 = torch.zeros(V)

ids = Xtr[:5]                        # a mini-batch of 5 contexts
e = E[ids]                           # look up
x = e.view(5, n * d)                 # concatenate: lay the three vectors end to end
h = torch.tanh(x @ W1 + b1)          # hidden layer
logits = h @ W2 + b2                 # one score per symbol
p = torch.softmax(logits, dim=1)
for name_, t in [("ids", ids), ("embeddings", e), ("concatenated", x), ("hidden", h), ("logits", logits), ("probabilities", p)]:
    print(f"{name_:>14}: {tuple(t.shape)}")

# %% [markdown]
# Is `view` really a concatenation? Check it for one example.

# %%
by_hand = torch.cat([E[ids[2, 0]], E[ids[2, 1]], E[ids[2, 2]]])
print("same as torch.cat:", torch.equal(x[2], by_hand))

# %% [markdown]
# The loss picks out the probability of the right answer in each row. Untrained, it should be close to $\log 27 \approx 3.30$.

# %%
manual = -p[torch.arange(5), Ytr[:5]].log().mean()
print(f"by hand: {manual.item():.4f}   F.cross_entropy: {F.cross_entropy(logits, Ytr[:5]).item():.4f}")

# %% [markdown]
# Now multiply the last weight matrix by 100, so that the untrained logits are large.

# %%
bad = F.cross_entropy(h @ (W2 * 100) + b2, Ytr[:5])
print(f"loss with large random logits: {bad.item():.2f}")

# %% [markdown]
# The model is now confidently wrong before it has seen anything. The first part of training would be spent on undoing that, which is why the output layer starts small.
#
# ### The same thing as a module

# %%
class NeuralLM(nn.Module):
    def __init__(self, n, d, hidden, vocab=V):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.hidden = nn.Linear(n * d, hidden)
        self.out = nn.Linear(hidden, vocab)
        with torch.no_grad():
            self.out.weight *= 0.1                   # start with nearly equal probabilities

    def forward(self, ids):
        x = self.emb(ids).flatten(1)                 # (batch, n * d)
        return self.out(torch.tanh(self.hidden(x)))  # (batch, vocab)

@torch.no_grad()
def evaluate(model, X, Y):
    return F.cross_entropy(model(X), Y).item()

torch.manual_seed(0)
model = NeuralLM(3, 6, 64)
print("parameters:", sum(p.numel() for p in model.parameters()), "= 162 + 1,216 + 1,755")
print(f"loss before training: {evaluate(model, Xtr, Ytr):.3f}")

# %% [markdown]
# ## 4. A learning-rate search
#
# Many short runs from the same start, one per learning rate, spaced evenly on a logarithmic scale.

# %%
def train(model, X, Y, steps, lr, batch=64, seed=0, every=None, Xv=None, Yv=None, decay_at=None):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    history = []
    for step in range(steps):
        if decay_at is not None and step == decay_at:
            opt.param_groups[0]["lr"] = lr / 10      # big steps first, then small ones to settle
        i = torch.randint(len(X), (batch,), generator=gen)
        loss = F.cross_entropy(model(X[i]), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if every and (step % every == 0 or step == steps - 1):
            history.append((step, evaluate(model, X, Y), evaluate(model, Xv, Yv)))
    return history

rates = [10 ** (-3 + 0.25 * i) for i in range(17)]
finals = []
for lr in rates:
    torch.manual_seed(0)                             # the same starting point every time
    m = NeuralLM(3, 6, 64)
    train(m, Xtr, Ytr, steps=150, lr=lr)
    finals.append(evaluate(m, Xtr, Ytr))
print("lowest loss at learning rate", round(rates[finals.index(min(finals))], 2))

# %%
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(rates, finals, "o-", color="#B3261E")
ax.axhline(math.log(27), color="#999999", ls=":", label="knows nothing")
ax.set_xscale("log"); ax.set_ylim(1, 8); ax.set_xlabel("learning rate"); ax.set_ylabel("training loss after 150 steps")
ax.set_title("Too small does nothing, too large diverges"); ax.legend()
plt.show()

# %% [markdown]
# The curve has the shape you saw on the page: flat, falling, a minimum, then a cliff. For a longer run we stay left of the minimum. We take 0.5.
#
# ## 5. Train, and compare with the baseline

# %%
torch.manual_seed(0)
model = NeuralLM(3, 6, 64)
history = train(model, Xtr, Ytr, steps=2500, lr=0.5, every=50, Xv=Xva, Yv=Yva, decay_at=1800)
steps, tr, va = zip(*history)
print(f"network, training  : {tr[-1]:.3f}")
print(f"network, validation: {va[-1]:.3f}")
print(f"bigram,  validation: {bigram_loss(val_names):.3f}")

# %%
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(steps, tr, color="#2747D4", label="training")
ax.plot(steps, va, color="#B8860B", label="validation")
ax.axhline(bigram_loss(val_names), color="#999999", ls="--", label="bigram, validation")
ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.set_title("The network passes the count table early on"); ax.legend()
plt.show()

# %% [markdown]
# As a perplexity (week 12), the difference is easier to feel: it is the number of equally likely letters the model is choosing between, on average.

# %%
print(f"perplexity on validation names:  bigram {math.exp(bigram_loss(val_names)):.1f}   network {math.exp(va[-1]):.1f}")

# %% [markdown]
# ## 6. Two experiments
#
# ### How many hidden units?
#
# To see overfitting clearly, train on only 60 names. Predict the shape of both curves before you run it.

# %%
Xs, Ys = build_dataset(train_names[:60], 3)
sizes, small = [2, 8, 32, 128], {}
for size in sizes:
    torch.manual_seed(0)
    m = NeuralLM(3, 6, size)
    small[size] = train(m, Xs, Ys, steps=1500, lr=0.5, every=50, Xv=Xva, Yv=Yva)
    print(f"hidden {size:3d}: training {small[size][-1][1]:.2f}   validation at the end {small[size][-1][2]:.2f}   best validation {min(q[2] for q in small[size]):.2f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, size in zip(axes, [2, 128]):
    st, tr_, va_ = zip(*small[size])
    ax.plot(st, tr_, color="#2747D4", label="training"); ax.plot(st, va_, color="#B8860B", label="validation")
    ax.set_title(f"{size} hidden units, 60 names"); ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# On the left the network is too small to learn the names. On the right it learns them by heart, and gets worse on new ones while it does so.
#
# ### How much context?
#
# Same network, same training names, different windows.

# %%
by_context = {}
for size in [1, 2, 3, 4, 6]:
    X_, Y_ = build_dataset(train_names, size)
    Xv_, Yv_ = build_dataset(val_names, size)
    torch.manual_seed(0)
    m = NeuralLM(size, 6, 64)
    hist = train(m, X_, Y_, steps=1500, lr=0.5, every=100, Xv=Xv_, Yv=Yv_, decay_at=1100)
    by_context[size] = hist[-1][2]
    print(f"context {size}: validation loss {hist[-1][2]:.3f}   parameters {sum(p.numel() for p in m.parameters()):,}")

# %% [markdown]
# With one letter of context the network can only do what the bigram table does, and the two scores are close: compare with the baseline above. The large gains come from the second and third letter. After that the validation loss stops improving and then gets worse. A longer window adds weights that have to be trained on the same few names, and the extra letters help the network to recognize training names more than they help it with new ones. More context needs more data.
#
# ## 7. New names

# %%
@torch.no_grad()
def sample_name(model, n, gen):
    context, out = [0] * n, ""
    while len(out) < 20:
        p = torch.softmax(model(torch.tensor([context]))[0], dim=0)
        i = torch.multinomial(p, 1, generator=gen).item()
        if i == 0:
            break
        out += symbols[i]
        context = context[1:] + [i]
    return out

gen = torch.Generator().manual_seed(7)
made = [sample_name(model, 3, gen) for _ in range(200)]
print("first 12:", ", ".join(made[:12]))
print(f"copied from the training names: {sum(m in train_names for m in made)} of {len(made)}")

# %% [markdown]
# For comparison, names from the bigram table:

# %%
def sample_bigram(gen):
    i, out = 0, ""
    while len(out) < 20:
        i = torch.multinomial(P[i], 1, generator=gen).item()
        if i == 0:
            break
        out += symbols[i]
    return out

gen = torch.Generator().manual_seed(7)
print(", ".join(sample_bigram(gen) for _ in range(12)))

# %% [markdown]
# ### What did the letters learn?
#
# Train once more with two numbers per letter, so that the embedding table can be drawn as it is.

# %%
torch.manual_seed(3)
flat = NeuralLM(3, 2, 64)
train(flat, Xtr, Ytr, steps=2500, lr=0.5, decay_at=1800)
xy = flat.emb.weight.detach()
freq = torch.bincount(Ytr, minlength=V)
fig, ax = plt.subplots(figsize=(5.4, 5))
for i, s in enumerate(symbols):
    if freq[i] < 5:
        continue                                     # letters that hardly occur keep their random start
    color = "#B3261E" if s in "aeiou" else "#17694A" if s == "." else "#2747D4"
    ax.scatter(*xy[i], s=170, color=color, alpha=0.18)
    ax.text(xy[i, 0], xy[i, 1], s, ha="center", va="center", fontsize=12, color=color, weight="bold")
ax.set_xlabel("first number"); ax.set_ylabel("second number"); ax.set_title("Letter embeddings (vowels in red, the dot in green)")
plt.show()
print("letters left out because they are too rare:", [symbols[i] for i in range(V) if freq[i] < 5])

# %% [markdown]
# In our run the vowels ended up on one side of the plane, away from the consonants. The model was never told which letters are vowels. It found that they do a similar job: they come after consonants, and consonants come after them. This is what makes sharing possible: a rule learned for "e" is partly learned for "a" as well.
#
# ### The edge of the window
#
# Two texts that end in the same three letters must get the same prediction, whatever came before.

# %%
def next_letter(text, n=3):
    ids = torch.tensor([[stoi[c] for c in ("." * n + text)[-n:]]])
    return torch.softmax(model(ids)[0], dim=0).detach()

p1, p2 = next_letter("wrenton"), next_letter("brighton")
print("identical predictions:", torch.equal(p1, p2))
p3, p4 = next_letter("bright"), next_letter("xxxxxght")
print("identical predictions:", torch.equal(p3, p4))

# %% [markdown]
# ## 8. The test set, once
#
# All choices are made, so we may open the drawer. This number is the one to report.

# %%
Xte, Yte = build_dataset(test_names, 3)
print(f"test loss:  network {evaluate(model, Xte, Yte):.3f}   bigram {bigram_loss(test_names):.3f}")

# %% [markdown]
# With only 36 test names, this number is itself uncertain: another random split would move it. Report it, and do not read meaning into the third digit.
#
# ## Recap
#
# - Examples come from a sliding window, and names are split before windows are cut.
# - Look up, concatenate, hidden layer, logits, softmax. Check that the first loss is near $\log V$.
# - Search the learning rate on a logarithmic scale and stay left of the cliff.
# - The network beats the bigram table because it sees more letters and shares what it learns between contexts.
# - It cannot see beyond its window.
#
# Modern language models keep the first and last parts of this design, the embedding table and the softmax over a vocabulary, and replace what lies between them.
#
# Next: open the practice notebook and write each of these pieces yourself.
