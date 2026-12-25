# %% [markdown]
# # Week 12 · Language models and n-grams
#
# This notebook builds a character-level language model by counting, scores it, breaks it, repairs it, and then finds the same model again with gradient descent.
#
# **How to use it.** Before you run a cell, say what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. The small word-level table from the lesson, checked by hand
# 2. A bigram table over characters, seen as a heatmap
# 3. A sampler that writes new names
# 4. Negative log-likelihood and perplexity
# 5. Smoothing, with k chosen on held-out names
# 6. N-grams of any length, and why they run out of data
# 7. The same bigram model as a single linear layer trained in PyTorch

# %%
import math
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

torch.set_printoptions(precision=2, sci_mode=False, linewidth=140)

# %% [markdown]
# ## 1. Three sentences
#
# The full stop marks the boundary between sentences.

# %%
tokens = ". the cat sat . the cat ran . the dog sat .".split()
vocab = [".", "the", "cat", "dog", "sat", "ran"]
stoi = {t: i for i, t in enumerate(vocab)}

N = torch.zeros(6, 6)
for a, b in zip(tokens, tokens[1:]):
    N[stoi[a], stoi[b]] += 1
P = N / N.sum(dim=1, keepdim=True)
print("counts:\n", N)
print("probabilities:\n", P)

# %% [markdown]
# Score "the cat sat ." starting after a full stop. By hand: $1 \cdot \frac{2}{3} \cdot \frac{1}{2} \cdot 1 = \frac{1}{3}$.

# %%
def sentence_prob(P, text):
    words = ["."] + text.split()
    factors = [P[stoi[a], stoi[b]].item() for a, b in zip(words, words[1:])]
    return math.prod(factors), factors

for text in ["the cat sat .", "the dog sat .", "the dog ran ."]:
    p, factors = sentence_prob(P, text)
    print(f"{text:15s} {[round(f, 2) for f in factors]}   product {p:.3f}")

# %% [markdown]
# "the dog ran" gets probability 0, because that pair never occurred. We return to this in section 5.
#
# ### Why `keepdim=True`?
#
# Without it, the row sums line up with the columns and the table is wrong, with no error.

# %%
bad = N / N.sum(dim=1)
print("row sums with keepdim:   ", P.sum(dim=1))
print("row sums without keepdim:", bad.sum(dim=1))

# %% [markdown]
# ## 2. Characters: a real data set, small enough to read
#
# These 272 place-style names were written for this course (some happen to exist). Tokens are now characters: the 26 letters and a dot for the start and end. Every fifth name is held back.

# %%
names = """
aldermoor ambleton appleby ashgrove ashmere aldwick arden amberlow astley avonlea barrowby beckford bellmere
birchley blackmoor blythe bramwell brandon briarwood broadmere bromley brookfield burnham burley byford calder
camberley carrow castleby chalford charlton cherwick cinderford claymore cliffton coldwell colmere copperhill
cranmere cresswell croftby crowley culverton dalebrook dalton danby darnley deepwell denholm derwick dovedale
drayton dunmere dunstead durley eastby eastmere edenfield elderwick elmstead elmwood embley enderby esham
evermoor fairford fallowby farnley fenwick ferndale fernley fieldham finchley flaxton fleetwood fordham foxley
foxmere frostwick fulmer garnby garstead gatley gilden glenfield glenmoor goldwick gorsley graceby grantham
graymoor greenholm grimsley grovely gullane haddon halewick hallam harborne hareby harrowmere hartley haverby
hawkley hazelwood heatherby hedgeley helmsby hillmere hollowell holmby honeywood hopton hornby huntley ingleby
inkford irondale ivybridge jarrow jessop juniper kelby kelmore kendale kestrel kilby kingsmere kirkley
knollwood lakeby lambourne langley larkfield laurel leafield ledbury leighton lindale lindley linwood lochmere
longford lowick luddon lyndale maplewood marlow marshby meadowby melbury merrow middleton milford millbrook
mistley moorby mossley motley netherby newbrook newmere norley northam northwick nutley oakdale oakham oakmere
oldbury orchard ormsby otterby overton oxley paddock pebbleton pendle pennywell peverley pickwell pinehurst
plumley poolewick poppyfield portby prestwick priory quarley quillham quinton radley ravenby redmere redwood
reedham ridgeby ripley riverby rockley rosedale rowanby rushford ryecroft saltby sandford sedgeley selwick
shadwell shelby sherwick silverdale skelby slateford snowdale somerby southam springfield stanley starling
stonebury stowell summerby sutton swanley swinford tadley tarnby teasel thistleby thornbury thornley tideswell
tilbury timberley torrow trentham tufton underhill upham upwood verley vinehall waldron walford warley waterby
wellbrook wendover westby westmere wharfdale whinfell whitby wickham wildmoor willowby windermoor winslow
winterby withern woodbury woodley wormley wrenby wychwood yarley yarrow yewdale yorley zelby zennor
""".split()

train_names = [w for i, w in enumerate(names) if i % 5 != 4]
held_names = [w for i, w in enumerate(names) if i % 5 == 4]
chars = ["."] + [chr(ord("a") + i) for i in range(26)]
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
print(len(names), "names;", len(train_names), "for training,", len(held_names), "held back; vocabulary size", V)

# %%
def pairs(words):
    """All bigrams as two tensors: current characters and next characters."""
    xs, ys = [], []
    for w in words:
        s = "." + w + "."
        for a, b in zip(s, s[1:]):
            xs.append(stoi[a]); ys.append(stoi[b])
    return torch.tensor(xs), torch.tensor(ys)

x, y = pairs(train_names)
x_held, y_held = pairs(held_names)
print("training pairs:", len(x), "  held-back pairs:", len(x_held))
print("first name:", train_names[0], "->", [chars[a] + chars[b] for a, b in zip(x[:9], y[:9])])

N = torch.zeros(V, V)
for a, b in zip(x.tolist(), y.tolist()):
    N[a, b] += 1
print("the five most common pairs:", [("".join(chars[i] for i in divmod(k, V)), int(c)) for c, k in zip(*[t.tolist() for t in N.flatten().topk(5)])])

# %%
fig, ax = plt.subplots(figsize=(9, 8.4))
ax.imshow(N, cmap="Blues", vmax=40)
for i in range(V):
    for j in range(V):
        if N[i, j] > 0:
            ax.text(j, i, int(N[i, j]), ha="center", va="center", fontsize=6.5, color="white" if N[i, j] > 24 else "#333333")
ax.set_xticks(range(V)); ax.set_xticklabels(chars); ax.set_yticks(range(V)); ax.set_yticklabels(chars)
ax.set_xlabel("next character"); ax.set_ylabel("current character"); ax.set_title("Bigram counts")
plt.show()

# %% [markdown]
# Read a few rows. The dot row shows how names begin. The dot column shows how they end: most often in "y", then "e", "d" and "n". After "q" comes "u" every time. Many cells are empty.

# %%
P = N / N.sum(dim=1, keepdim=True)
print("every row sums to 1:", torch.allclose(P.sum(dim=1), torch.ones(V)))
for c in "qb":
    top = P[stoi[c]].topk(4)
    print(f"after '{c}':", [(chars[i], round(p, 2)) for p, i in zip(top.values.tolist(), top.indices.tolist())])
print("empty cells:", f"{(N == 0).float().mean():.0%}")

# %% [markdown]
# ## 3. Write new names
#
# Start at the dot, look up its row, draw a character, repeat until the dot is drawn. `torch.multinomial` draws an index with the given probabilities.

# %%
def sample(P, g, max_len=20):
    out, i = "", 0
    while len(out) < max_len:
        i = torch.multinomial(P[i], 1, generator=g).item()
        if i == 0:
            break
        out += chars[i]
    return out

uniform = torch.full((V, V), 1 / V)
single = (N.sum(dim=0) / N.sum()).expand(V, V)                  # how common each character is, ignoring the last one
for name, table in [("uniform", uniform), ("single letters", single), ("bigram", P)]:
    g = torch.Generator().manual_seed(4)
    print(f"{name:15s}", [sample(table, g) for _ in range(7)])

# %% [markdown]
# The bigram names are not good, and they are clearly better than the other two rows. One character of memory already buys a lot.
#
# ## 4. Score the model
#
# The average negative log-likelihood: look up the probability of every pair that really occurred, take $-\ln$, average.

# %%
def nll(P, x, y):
    return -P[x, y].log().mean().item()

print(f"{'model':15s} {'NLL':>6s} {'perplexity':>11s}      (training names)")
for name, table in [("uniform", uniform), ("single letters", single), ("bigram", P)]:
    loss = nll(table, x, y)
    print(f"{name:15s} {loss:6.3f} {math.exp(loss):11.2f}")
print("ln(27) =", round(math.log(27), 3))

# %% [markdown]
# The uniform model scores exactly $\ln 27$, a perplexity of 27: as unsure as someone picking from all 27 characters. The bigram model behaves as if it had about 9 equally likely choices at each step.
#
# Where is the model surprised? Look at single names.

# %%
def surprises(P, word):
    s = "." + word + "."
    return [(b, round(-math.log(P[stoi[a], stoi[b]].item()), 1) if P[stoi[a], stoi[b]] > 0 else math.inf) for a, b in zip(s, s[1:])]

for word in ["willowby", "maplemoor", "zqxj"]:
    print(f"{word:10s}", surprises(P, word))

# %% [markdown]
# An infinite surprise means a probability of zero. One such pair spoils the score of a whole text. Do the held-back names contain any?

# %%
print("NLL on held-back names:", nll(P, x_held, y_held))
unseen = (P[x_held, y_held] == 0)
print("pairs never seen in training:", int(unseen.sum()), "of", len(x_held), " for example", sorted({chars[a] + chars[b] for a, b in zip(x_held[unseen], y_held[unseen])})[:12])

# %% [markdown]
# ## 5. Smoothing
#
# Add `k` to every count before dividing. Then no probability is zero.

# %%
def smooth(N, k):
    M = N + k
    return M / M.sum(dim=1, keepdim=True)

ks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
ppl_train = [math.exp(nll(smooth(N, k), x, y)) for k in ks]
ppl_held = [math.exp(nll(smooth(N, k), x_held, y_held)) for k in ks]
best_k = ks[ppl_held.index(min(ppl_held))]
print("best k on the held-back names:", best_k, "  perplexity", round(min(ppl_held), 2))

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(ks, ppl_train, "o-", color="#2747D4", label="training names")
ax.plot(ks, ppl_held, "o-", color="#C2410C", label="held-back names")
ax.axvline(best_k, color="k", ls=":", lw=1); ax.set_xscale("log"); ax.set_xlabel("k"); ax.set_ylabel("perplexity"); ax.legend(); ax.set_title("Choose k on data the model has not counted")
plt.show()

# %% [markdown]
# On the training names, smoothing only hurts. On the held-back names there is a best value in the middle. These are the same numbers as in the strip of the lesson's third figure.
#
# ## 6. Longer memory
#
# A dictionary from "the last n − 1 characters" to a `Counter` of what followed gives an n-gram model for any n.

# %%
class NGram:
    def __init__(self, words, n, k=0.1):
        self.n, self.k = n, k
        self.table = defaultdict(Counter)
        for context, c in self.split(words):
            self.table[context][c] += 1

    def split(self, words):
        """Every (context, next character) in a list of names."""
        out = []
        for w in words:
            s = "." * (self.n - 1) + w + "."
            out += [(s[i - self.n + 1:i], s[i]) for i in range(self.n - 1, len(s))]
        return out

    def prob(self, context, c):
        row = self.table.get(context, Counter())
        return (row[c] + self.k) / (sum(row.values()) + self.k * V)

    def perplexity(self, words):
        items = self.split(words)
        return math.exp(-sum(math.log(self.prob(ctx, c)) for ctx, c in items) / len(items))

    def unseen(self, words):
        items = self.split(words)
        return sum(self.table.get(ctx, Counter())[c] == 0 for ctx, c in items) / len(items)

    def generate(self, g):
        """Sample from the raw counts, so that only continuations seen in training can occur."""
        s = "." * (self.n - 1)
        out = ""
        while len(out) < 20:
            row = self.table[s[len(s) - self.n + 1:]]
            c = list(row)[torch.multinomial(torch.tensor(list(row.values()), dtype=torch.float), 1, generator=g).item()]
            if c == ".":
                break
            out += c; s += c
        return out

models = {n: NGram(train_names, n) for n in range(1, 7)}
print(" n   possible n-grams   unseen in held-back   perplexity: training   held-back")
for n, m in models.items():
    print(f"{n:2d} {27 ** n:18,d} {m.unseen(held_names):21.0%} {m.perplexity(train_names):23.2f} {m.perplexity(held_names):11.2f}")

# %%
for n in [1, 2, 3, 4, 6]:
    g = torch.Generator().manual_seed(1)
    made = [models[n].generate(g) for _ in range(200)]
    print(f"n = {n}: {', '.join(made[:6]):70s} copies of training names: {sum(w in train_names for w in made) / 200:.0%}")

# %% [markdown]
# Put the two outputs side by side. The names look better and better as n grows. The table above says that the model is getting worse from some point on, and the last column here says why: it is reciting. Good-looking samples are not evidence of a good model. Always check for copies and always use held-back data.
#
# ## 7. The same bigram model, by gradient descent
#
# A one-hot vector times a matrix picks out one row:

# %%
W = torch.randn(V, V, generator=torch.Generator().manual_seed(0))
one_hot = F.one_hot(x[:5], V).float()
print("one-hot input:", tuple(one_hot.shape), "  same as picking rows:", torch.allclose(one_hot @ W, W[x[:5]]))

# %% [markdown]
# So the network is `logits = W[x]`, followed by softmax inside the cross-entropy loss. Before training, all weights are zero, every character is equally likely, and the loss must be $\ln 27 = 3.296$.

# %%
W = torch.zeros(V, V, requires_grad=True)
losses = []
for step in range(1500):
    loss = F.cross_entropy(W[x], y)
    loss.backward()
    with torch.no_grad():
        W -= 50 * W.grad
    W.grad = None
    losses.append(loss.item())

target = nll(P, x, y)
print(f"loss at the start {losses[0]:.4f},  after 1,500 steps {losses[-1]:.4f},  count table {target:.4f}")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(losses, color="#2747D4", label="one linear layer, gradient descent")
ax.axhline(target, color="#17694A", ls="--", label="count table")
ax.set_xscale("log"); ax.set_xlabel("step (log scale)"); ax.set_ylabel("average NLL"); ax.legend(); plt.show()

# %% [markdown]
# The learning rate of 50 looks absurd next to week 9. It works here because the loss is averaged over about 1,800 pairs, so each row of `W` receives only a small share of the gradient.
#
# Are the two models the same, cell by cell?

# %%
learned = torch.softmax(W, dim=1).detach()
print("largest difference between any two cells:", round((learned - P).abs().max().item(), 3))
print("rows with many examples, difference:     ", round((learned - P)[N.sum(dim=1) > 30].abs().max().item(), 3))
print("after 'b', counted:", [f"{chars[i]} {P[stoi['b'], i]:.2f}" for i in P[stoi['b']].topk(4).indices.tolist()])
print("after 'b', learned:", [f"{chars[i]} {learned[stoi['b'], i]:.2f}" for i in learned[stoi['b']].topk(4).indices.tolist()])

# %% [markdown]
# ### Weight decay plays the role of smoothing
#
# Zero weights mean equal probabilities. So pulling `W` towards zero flattens every row, as add-k smoothing does.

# %%
def train_with_decay(strength, steps=400):
    W = torch.zeros(V, V, requires_grad=True)
    for _ in range(steps):
        loss = F.cross_entropy(W[x], y) + strength * (W ** 2).mean()
        loss.backward()
        with torch.no_grad():
            W -= 50 * W.grad
        W.grad = None
    return torch.softmax(W, dim=1).detach()

print("penalty   perplexity: training   held-back")
for strength in [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]:
    Q = train_with_decay(strength)
    print(f"{strength:7.2f} {math.exp(nll(Q, x, y)):23.2f} {math.exp(nll(Q, x_held, y_held)):11.2f}")
print(f"best add-k table: {min(ppl_held):.2f} on the held-back names")

# %% [markdown]
# The pattern matches section 5: a little is good for new names, a lot is bad for everything.
#
# ## Recap
#
# - A bigram model is a table of counts, divided row by row.
# - Sampling in a loop turns any next-token model into a text generator.
# - NLL is the loss, and perplexity is its exponential: an effective number of choices.
# - Smoothing removes zeros, and held-out data chooses how much.
# - Longer n-grams copy the training text and fail on new text.
# - A single linear layer trained with cross-entropy arrives at the count table.
#
# In week 15 the linear layer becomes a network with embeddings and hidden layers. The loss, the sampling loop and the held-out test stay exactly as they are here.
#
# Next: open the practice notebook and write these pieces yourself.
