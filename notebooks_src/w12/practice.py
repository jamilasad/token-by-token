# %% [markdown]
# # Week 12 · Practice: language models and n-grams
#
# Six exercises. You will build a bigram model, score it, tune it, and train its neural twin.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# Do not skip ahead to the solutions. Typing an answer you have just read teaches almost nothing.

# %%
import math
import torch
import torch.nn.functional as F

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
chars = list(".abcdefghijklmnopqrstuvwxyz")      # a list of 27 characters: the dot, then a to z
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
print(len(train_names), "training names,", len(held_names), "held back, vocabulary size", V)

# %% [markdown]
# ## Exercise 1 · Training pairs
#
# Write `make_pairs(words)`. Put a dot in front of and behind every word, and return two int64 tensors `(x, y)` with the index of every character and of the one that follows it.
#
# Do not create pairs that cross from one word to the next.

# %%
def make_pairs(words):
    ### BEGIN SOLUTION
    xs, ys = [], []
    for w in words:
        s = "." + w + "."
        for a, b in zip(s, s[1:]):
            xs.append(stoi[a])
            ys.append(stoi[b])
    return torch.tensor(xs), torch.tensor(ys)
    ### END SOLUTION

# %%
x, y = make_pairs(["ab", "c"])
assert x.tolist() == [0, 1, 2, 0, 3], f"for ['ab', 'c'] the inputs should be . a b . c, got {x.tolist()}"
assert y.tolist() == [1, 2, 0, 3, 0], f"the targets should be a b . c ., got {y.tolist()}"
assert x.dtype == torch.int64, "indices should be int64"
x, y = make_pairs(train_names)
x_held, y_held = make_pairs(held_names)
assert len(x) == sum(len(w) + 1 for w in train_names), "each name of length L gives L + 1 pairs"
print("✓ Exercise 1  ", len(x), "training pairs")

# %% [markdown]
# ## Exercise 2 · From pairs to probabilities
#
# Write `bigram_table(x, y, k)`: a `(V, V)` tensor of probabilities with add-k smoothing. Row `a`, column `b` is $P(b \mid a)$. A row that would have a sum of 0 (possible when `k = 0`) should be uniform.
#
# <details><summary>Hint</summary>
#
# Loop over the pairs, or use `N.index_put_((x, y), torch.ones(len(x)), accumulate=True)`. Use `keepdim=True` for the row sums. `torch.where(sums > 0, N / sums, torch.tensor(1 / V))` handles empty rows.
#
# </details>

# %%
def bigram_table(x, y, k=0.0):
    ### BEGIN SOLUTION
    N = torch.zeros(V, V)
    N.index_put_((x, y), torch.ones(len(x)), accumulate=True)
    N = N + k
    sums = N.sum(dim=1, keepdim=True)
    return torch.where(sums > 0, N / sums, torch.tensor(1 / V))
    ### END SOLUTION

# %%
tx, ty = make_pairs(["ab", "ac", "ab"])
T = bigram_table(tx, ty)
assert T.shape == (V, V), f"the table should be {V} x {V}"
assert torch.isclose(T[stoi["a"], stoi["b"]], torch.tensor(2 / 3)), "'a' is followed by 'b' in 2 of 3 cases; is each ROW divided by its own sum?"
assert torch.allclose(T.sum(dim=1), torch.ones(V)), "every row should sum to 1, including rows with no data"
T1 = bigram_table(tx, ty, k=1.0)
assert torch.isclose(T1[stoi["a"], stoi["z"]], torch.tensor(1 / 30)), "with k = 1 an unseen pair after 'a' should get (0 + 1) / (3 + 27)"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Negative log-likelihood and perplexity
#
# Write `perplexity(P, x, y)`: look up the probability of every pair, average the negative natural logarithms, and return the exponential as a Python float.

# %%
def perplexity(P, x, y):
    ### BEGIN SOLUTION
    return math.exp(-P[x, y].log().mean().item())
    ### END SOLUTION

# %%
toy = torch.full((V, V), 1 / V)
assert math.isclose(perplexity(toy, x, y), 27, rel_tol=1e-4), "a uniform model over 27 characters has perplexity 27"
toy[0, 1], toy[1, 2], toy[2, 0] = 0.5, 0.25, 0.125
assert math.isclose(perplexity(toy, torch.tensor([0, 1, 2]), torch.tensor([1, 2, 0])), 4.0, rel_tol=1e-5), "probabilities 1/2, 1/4, 1/8 give perplexity 4"
P0 = bigram_table(x, y)
assert perplexity(P0, x_held, y_held) == math.inf, "with k = 0 some held-back pair has probability 0, so perplexity is infinite"
print(f"✓ Exercise 3   bigram model on the training names: {perplexity(P0, x, y):.2f}")

# %% [markdown]
# ## Exercise 4 · Choose k
#
# Write `best_k(candidates)`. Return the `k` whose table, built from the **training** pairs, has the lowest perplexity on the **held-back** pairs.

# %%
def best_k(candidates):
    ### BEGIN SOLUTION
    return min(candidates, key=lambda k: perplexity(bigram_table(x, y, k), x_held, y_held))
    ### END SOLUTION

# %%
candidates = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
k = best_k(candidates)
scores = {c: perplexity(bigram_table(x, y, c), x_held, y_held) for c in candidates}
assert k in candidates, "return one of the candidates"
assert k != 0, "k = 0 is best only on the training names: which set did you measure on?"
assert scores[k] == min(scores.values()), "that is not the lowest held-back perplexity"
print(f"✓ Exercise 4   best k = {k}, held-back perplexity {scores[k]:.2f}")

# %% [markdown]
# ## Exercise 5 · Generate
#
# Write `generate(P, g)`. Start from the dot, sample with `torch.multinomial(row, 1, generator=g)`, and stop when the dot is drawn. Return the name without dots. Give up after 30 characters.
#
# <details><summary>Hint</summary>
#
# You do not know how long the name will be, so a `while` loop fits (week 1): `while len(out) < 30:`. Leave the loop with `break` when the dot is drawn. A `for` loop over `range(30)` works too.
#
# </details>

# %%
def generate(P, g):
    ### BEGIN SOLUTION
    i, out = 0, ""
    while len(out) < 30:
        i = torch.multinomial(P[i], 1, generator=g).item()
        if i == 0:
            break
        out += chars[i]
    return out
    ### END SOLUTION

# %%
cycle = torch.zeros(V, V)                                        # a table with only one possible path: . -> h -> i -> .
cycle[0, stoi["h"]] = cycle[stoi["h"], stoi["i"]] = cycle[stoi["i"], 0] = 1.0
assert generate(cycle, torch.Generator().manual_seed(0)) == "hi", "this table can only spell 'hi'"
g = torch.Generator().manual_seed(2)
made = [generate(P0, g) for _ in range(500)]
assert all(P0[stoi[a], stoi[b]] > 0 for w in made if 0 < len(w) < 30 for a, b in zip("." + w, w + ".")), "a pair with probability 0 was generated"
starts = sum(w[:1] == "b" for w in made) / 500
assert abs(starts - P0[0, stoi["b"]].item()) < 0.05, "names should begin with 'b' about as often as in the training list"
print("✓ Exercise 5  ", made[:8])

# %% [markdown]
# ## Exercise 6 · A neural trigram
#
# A bigram network uses one character of context. Now use **two**. Write `train_trigram(ctx, y, steps, lr)`.
#
# - `ctx` has shape `(T, 2)`: the two characters before each target.
# - Use two weight matrices of shape `(V, V)`, both starting at zero: `logits = W1[ctx[:, 0]] + W2[ctx[:, 1]]`.
# - Minimize the cross-entropy with plain gradient descent, and return `(W1, W2)`.
#
# This is not a full trigram table, which would need 27 × 27 × 27 numbers. It adds up one vote from each position, with only 2 × 27 × 27 numbers.
#
# <details><summary>Hint</summary>
#
# Create both tensors with `requires_grad=True`. Update them inside `torch.no_grad()` and set their `.grad` back to `None`. This is the loop from section 7 of the lesson notebook with one more matrix.
#
# </details>

# %%
def make_trigrams(words):
    ctx, ys = [], []
    for w in words:
        s = ".." + w + "."
        for i in range(2, len(s)):
            ctx.append([stoi[s[i - 2]], stoi[s[i - 1]]]); ys.append(stoi[s[i]])
    return torch.tensor(ctx), torch.tensor(ys)

def train_trigram(ctx, y, steps=400, lr=20.0):
    ### BEGIN SOLUTION
    W1 = torch.zeros(V, V, requires_grad=True)
    W2 = torch.zeros(V, V, requires_grad=True)
    for _ in range(steps):
        loss = F.cross_entropy(W1[ctx[:, 0]] + W2[ctx[:, 1]], y)
        loss.backward()
        with torch.no_grad():
            for W in (W1, W2):
                W -= lr * W.grad
                W.grad = None
    return W1, W2
    ### END SOLUTION

# %%
ctx, t = make_trigrams(train_names)
ctx_held, t_held = make_trigrams(held_names)
W1, W2 = train_trigram(ctx, t)

def ppl(ctx, t):
    with torch.no_grad():
        return math.exp(F.cross_entropy(W1[ctx[:, 0]] + W2[ctx[:, 1]], t).item())

assert W1.shape == (V, V) and W2.shape == (V, V), "return two (V, V) weight matrices"
assert ppl(ctx, t) < perplexity(P0, x, y), "with two characters of context the training perplexity should beat the bigram table"
print(f"                        training   held-back")
print(f"bigram table, best k     {perplexity(bigram_table(x, y, k), x, y):6.2f}      {scores[k]:6.2f}")
print(f"two-character network    {ppl(ctx, t):6.2f}      {ppl(ctx_held, t_held):6.2f}")
print("✓ Exercise 6")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Model A has perplexity 9 per character. Model B has perplexity 60 per word. Which one is better?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** You cannot tell from these numbers, because the units differ. A word contains several characters, so a character model multiplies many small uncertainties to predict one word. To compare the two, use the total negative log-likelihood each assigns to the same text, or divide both totals by the same unit, such as the number of characters.
# <!-- END SOLUTION -->
#
# **B.** A 6-gram model produces samples that look far better than those of a bigram model, but its held-back perplexity is worse. How can both be true?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The long contexts are mostly unique, so the model replays pieces of the training names, and those look fine because people wrote them. On new names it meets contexts it has never counted and has to fall back on the smoothed guess, which costs a lot of surprise. Good samples can be the result of copying, so check them against the training data.
# <!-- END SOLUTION -->
#
# **C.** The one-layer network with a single character of input can never score better on the training text than the count table. Why bother with gradient descent at all?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Because the method carries over to models that cannot be solved by counting. Once the network looks at several characters through embeddings and hidden layers, there is no table to fill in, but the loss, its gradient and the update rule are unchanged. The bigram case is useful as a test: we know the right answer, so we can check that training finds it.
# <!-- END SOLUTION -->
