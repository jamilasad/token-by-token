# %% [markdown]
# # Week 22 · Decoding: from probabilities to text
#
# A language model never outputs a word. It outputs a score for every word in its vocabulary, and a separate piece of code decides what to do with them. This notebook writes that code: every common strategy, each as a short function over a vector of scores, and then the cache that makes generation fast.
#
# **How to use it.** Predict, then run. For the sampling functions, work out by hand which tokens survive before you look.
#
# **What we build**
#
# 1. Greedy decoding, and the loop it falls into
# 2. Temperature, top-k, top-p and min-p as functions over logits
# 3. Beam search on a model small enough to check by hand
# 4. Repetition and frequency penalties, stop tokens and length limits
# 5. One prompt, several strategies, measured
# 6. A key-value cache: identical output, less work, timed

# %%
import math, time
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

# %% [markdown]
# ## 1. From logits to a choice
#
# Say a model has read "the cat sat on the" and gives these scores to eight candidate words. The scores, called **logits**, are made up for the example. Softmax turns them into probabilities.

# %%
words = ["mat", "floor", "sofa", "roof", "table", "moon", "idea", "of"]
logits = torch.tensor([3.0, 2.4, 2.2, 1.5, 1.2, 0.2, -1.0, -2.5])
probs = torch.softmax(logits, dim=-1)

def show(p, title=""):
    print(title)
    for w, v in zip(words, p.tolist()):
        print(f"  {w:>6} {v:6.3f} " + "#" * round(40 * v))

show(probs, "probabilities")

# %% [markdown]
# **Greedy decoding** takes the most probable word every time. It is one line, and it is deterministic: the same prompt always gives the same text.

# %%
def greedy(logits):
    return logits.argmax(dim=-1)

print("greedy picks:", words[greedy(logits)])

# %% [markdown]
# To see what greedy decoding does over many steps we need a model that writes. The smallest one is the bigram model of week 12: count which word follows which, and divide.

# %%
corpus = """the cat sat on the mat . the cat saw the dog . the dog ran to the door . the dog sat by the fire .
a bird sat on the roof . the bird saw a cat . the cat ran to the garden . a dog slept by the door .
the old dog slept on the mat . the old cat slept by the fire . a small bird sang in the garden .
the small cat saw a small bird . we saw the dog in the garden . we sat by the fire . the rain fell on the roof .
the rain fell on the garden . a cat slept in the garden . the dog saw the rain . we ran to the old garden .
the bird sang by the door .""".split()
vocab = sorted(set(corpus))
index = {w: i for i, w in enumerate(vocab)}
counts = torch.zeros(len(vocab), len(vocab))
for a, b in zip(corpus, corpus[1:]):
    counts[index[a], index[b]] += 1
bigram_logits = torch.log(counts / counts.sum(1, keepdim=True))       # log-probabilities work as logits; unseen pairs get -inf
print(len(corpus), "words in the corpus,", len(vocab), "in the vocabulary")

row = bigram_logits[index["the"]].exp()
print("after 'the':", {vocab[i]: round(row[i].item(), 2) for i in row.argsort(descending=True)[:5].tolist()})

# %%
def generate(prompt, choose, length=20):
    out = prompt.split()
    for _ in range(length):
        out.append(vocab[int(choose(bigram_logits[index[out[-1]]]))])
    return " ".join(out)

print(generate("we", greedy))

# %% [markdown]
# It is stuck: "the dog slept by the dog slept by". Greedy decoding has no way out, because the same context always gives the same choice, and here the context is one word. Large models look at thousands of tokens and still do this in open-ended writing. Once a phrase has appeared twice, "and then the same again" becomes a good prediction, and picking the top word each time confirms it.
#
# ## 2. Sampling, and how to shape it
#
# The alternative is to draw at random according to the probabilities. The danger is at the other end: a large vocabulary has thousands of unlikely words, and together they get picked now and then. Four controls are in common use. Each one is a function from logits to logits, so they can be chained.
#
# ### Temperature
#
# Divide the logits by $T$ before the softmax. $T < 1$ widens the gaps, so the favorites gain. $T > 1$ narrows them.

# %%
def with_temperature(logits, T):
    return logits / T

for T in [0.3, 0.7, 1.0, 1.5, 5.0]:
    p = torch.softmax(with_temperature(logits, T), dim=-1)
    entropy = -(p * p.log()).sum().item()
    print(f"T = {T:3.1f}   mat {p[0]:.3f}   moon {p[5]:.3f}   of {p[7]:.4f}   entropy {entropy:.2f} nats")
print(f"uniform over 8 words would have entropy {math.log(8):.2f}")

# %% [markdown]
# Temperature never removes a word and never changes the order. It changes how bold the draw is. As $T$ goes to 0, sampling becomes greedy decoding.
#
# ### Top-k
#
# Keep the `k` highest logits, set the rest to minus infinity (the same trick as the causal mask), and let softmax renormalize.

# %%
def top_k(logits, k):
    kth = logits.topk(min(k, logits.shape[-1])).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))

show(torch.softmax(top_k(logits, 3), dim=-1), "top-k with k = 3")

# %% [markdown]
# ### Nucleus sampling (top-p)
#
# A fixed `k` is too small when many words are fine and too large when only one is. Top-p adapts: sort the words by probability and keep the smallest group whose total reaches `p`.
#
# In code, a word is dropped if the total **before** it has already reached `p`. That way the word that crosses the line is kept, and at least one word always survives.

# %%
def top_p(logits, p):
    sorted_logits, order = logits.sort(dim=-1, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    before = sorted_probs.cumsum(dim=-1) - sorted_probs              # probability mass ahead of each word
    sorted_logits = sorted_logits.masked_fill(before >= p, float("-inf"))
    return torch.empty_like(logits).scatter(-1, order, sorted_logits)     # back to the original order

print("running total:", probs.sort(descending=True).values.cumsum(0))
show(torch.softmax(top_p(logits, 0.8), dim=-1), "top-p with p = 0.8")

# %% [markdown]
# Now the reason it exists. Compare a confident and an unsure distribution at the same `p`:

# %%
confident = torch.tensor([6.0, 1.0, 0.5, 0.2, 0.0, -0.5, -1.0, -2.0])
unsure = torch.tensor([1.10, 1.00, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60])
for name, l in [("confident", confident), ("unsure", unsure)]:
    print(f"{name:10s} words kept by top-p 0.9: {torch.isfinite(top_p(l, 0.9)).sum().item()}    by top-k 3: {torch.isfinite(top_k(l, 3)).sum().item()}")

# %% [markdown]
# ### Min-p
#
# A newer relative: keep every word whose probability is at least a fraction `m` of the **top** word's probability. One division, no sorting.

# %%
def min_p(logits, m):
    p = torch.softmax(logits, dim=-1)
    return logits.masked_fill(p < m * p.max(dim=-1, keepdim=True).values, float("-inf"))

print("min-p 0.1 keeps:", [w for w, l in zip(words, min_p(logits, 0.1)) if torch.isfinite(l)])

# %% [markdown]
# ### Putting them together

# %%
def sample(logits, T=1.0, k=None, p=None, m=None):
    if T == 0:
        return greedy(logits)
    logits = with_temperature(logits, T)
    if k is not None:
        logits = top_k(logits, k)
    if p is not None:
        logits = top_p(logits, p)
    if m is not None:
        logits = min_p(logits, m)
    return torch.multinomial(torch.softmax(logits, dim=-1), 1)[0]

torch.manual_seed(0)
tally = Counter(words[sample(logits, T=0.8, p=0.9)] for _ in range(2000))
expected = torch.softmax(top_p(with_temperature(logits, 0.8), 0.9), dim=-1)
for w, e in zip(words, expected.tolist()):
    print(f"{w:>6}   expected {e:.3f}   drawn {tally[w] / 2000:.3f}")

# %% [markdown]
# The order of the steps matters: here the temperature is applied first, so it changes which words top-p keeps. Libraries differ in this, so the same settings can behave differently in two of them.
#
# ## 3. Beam search
#
# Greedy decoding can walk past a good sentence because its first word was not the favorite. **Beam search** keeps several unfinished sentences, called beams. At every step it extends each beam with every possible next word, scores all the results by the total log-probability, and keeps the best `B`.

# %%
def beam_search(prompt, B, max_len=8, verbose=False):
    beams, finished = [(prompt.split(), 0.0)], []
    for step in range(max_len):
        candidates = []
        for tokens, score in beams:
            log_probs = bigram_logits[index[tokens[-1]]]
            for j in torch.isfinite(log_probs).nonzero().flatten().tolist():
                candidates.append((tokens + [vocab[j]], score + log_probs[j].item()))
        candidates.sort(key=lambda c: -c[1])
        kept = candidates[:B]
        if verbose:
            print(f"step {step + 1}: {len(candidates)} candidates, keep")
            for tokens, score in kept:
                print(f"    {math.exp(score):.4f}  {' '.join(tokens)}")
        finished += [c for c in kept if c[0][-1] == "."]               # a full stop ends a sentence
        beams = [c for c in kept if c[0][-1] != "."]
        if not beams:
            break
    return sorted(finished or beams, key=lambda c: -c[1])

best = beam_search("we", B=2, verbose=True)[0]

# %%
for B in [1, 2, 4, 16]:
    tokens, score = beam_search("we", B)[0]
    print(f"B = {B:2d}   probability {math.exp(score):.4f}   {' '.join(tokens)}")

# %% [markdown]
# With `B = 1` this is greedy decoding and it never reaches a full stop. A wider beam finds sentences with a higher total probability.
#
# Is wider always better? The model is so small that we can check **every** sentence of up to 8 words:

# %%
def all_sentences(tokens, score, left):
    if tokens[-1] == ".":
        yield tokens, score
    elif left > 0:
        log_probs = bigram_logits[index[tokens[-1]]]
        for j in torch.isfinite(log_probs).nonzero().flatten().tolist():
            yield from all_sentences(tokens + [vocab[j]], score + log_probs[j].item(), left - 1)

for prompt in ["we", "old", "bird"]:
    exact = max(all_sentences([prompt], 0.0, 8), key=lambda c: c[1])
    print(f"{prompt:5s} most probable sentence of all: {' '.join(exact[0]):28s} {math.exp(exact[1]):.4f}   beam 4 finds: {' '.join(beam_search(prompt, 4)[0][0])}")

# %% [markdown]
# Beam search does its job, and the job turns out to be the wrong one for stories. The most probable sentence is short and dull ("bird ."), because every extra word multiplies the probability by a number below 1. Dividing the score by the length softens this, and translation systems do so. Where there is close to one right answer, as in translation or transcription, beam search helps. For open-ended writing, the most probable text is not the best text, and sampling is the norm.
#
# ## 4. Penalties, stop tokens and length limits
#
# Two edits of the logits act on what has already been written.
#
# - **Repetition penalty:** for every token already present, divide its logit by `r > 1` if it is positive and multiply it by `r` if it is negative. Both make it less likely. It acts once, however often the token appeared.
# - **Frequency penalty:** subtract `alpha` times the number of times the token has appeared. It grows with every repeat.

# %%
def repetition_penalty(logits, previous, r):
    out = logits.clone()
    ids = torch.tensor(sorted(set(previous)), dtype=torch.long)
    out[ids] = torch.where(out[ids] > 0, out[ids] / r, out[ids] * r)
    return out

def frequency_penalty(logits, previous, alpha):
    counts = torch.bincount(torch.tensor(previous), minlength=len(logits))
    return logits - alpha * counts

already = [0, 0, 0, 2]                                             # "mat" three times, "sofa" once
print("original          ", logits)
print("repetition, r=1.5 ", repetition_penalty(logits, already, 1.5))
print("frequency, a=0.5  ", frequency_penalty(logits, already, 0.5))

# %% [markdown]
# Greedy decoding with a frequency penalty, on the prompt that looped before:

# %%
def penalized_greedy(prompt, alpha, length=20):
    ids = [index[w] for w in prompt.split()]
    for _ in range(length):
        ids.append(frequency_penalty(bigram_logits[ids[-1]], ids, alpha).argmax().item())
    return " ".join(vocab[i] for i in ids)

for alpha in [0.0, 0.3, 1.0]:
    print(f"alpha {alpha}: {penalized_greedy('we', alpha)}")

# %% [markdown]
# The loop is broken. Penalties are blunt, though. They also punish words that **should** repeat: "the", a person's name, a variable in a program. Use small values, and none at all for code.
#
# Generation also has to end. Two rules are used together: stop when the model produces a special end token (or a chosen stop string), and stop after a maximum number of tokens whatever happens.

# %%
def write(prompt, max_new=30, stop=".", **settings):
    ids = [index[w] for w in prompt.split()]
    for _ in range(max_new):
        ids.append(int(sample(bigram_logits[ids[-1]], **settings)))
        if vocab[ids[-1]] == stop:
            return " ".join(vocab[i] for i in ids), "stop token"
    return " ".join(vocab[i] for i in ids), "length limit"

torch.manual_seed(3)
for settings in [dict(T=0), dict(T=1.0)]:
    for _ in range(2):
        text, reason = write("the", max_new=12, **settings)
        print(f"T = {settings['T']}:  {text}   [ended by {reason}]")

# %% [markdown]
# ## 5. Measure the strategies
#
# "Repetitive" can be measured: the share of distinct three-word sequences among all three-word sequences in the output. 1.0 means nothing repeats. We also compute the average log-probability per word, which says how "likely" the model finds the text.

# %%
def stats(text):
    w = text.split()
    triples = list(zip(w, w[1:], w[2:]))
    lp = sum(bigram_logits[index[a], index[b]].item() for a, b in zip(w, w[1:])) / (len(w) - 1)
    return len(set(triples)) / len(triples), lp

torch.manual_seed(0)
strategies = {"greedy": dict(T=0), "T = 0.3": dict(T=0.3), "T = 1": dict(T=1.0), "top-k 2": dict(k=2), "top-p 0.7": dict(p=0.7), "T = 3": dict(T=3.0)}
for name, settings in strategies.items():
    runs = [stats(generate("the", lambda l: sample(l, **settings), length=60)) for _ in range(20)]
    print(f"{name:10s} distinct triples {sum(r[0] for r in runs) / 20:.2f}   average log-probability per word {sum(r[1] for r in runs) / 20:.2f}")
print()
for name in ["greedy", "top-p 0.7", "T = 3"]:
    print(f"{name:10s}", generate("the", lambda l: sample(l, **strategies[name]), length=22))

# %% [markdown]
# The two columns pull against each other. Text that the model finds most likely is repetitive, and variety costs likelihood. Decoding settings choose a point on that line. (Our bigram model has only 25 words and gives most pairs a probability of zero, so even at high temperature its text stays locally sensible. A real model has a long tail of poor choices, and that is what top-p and top-k cut off.)
#
# ## 6. The key-value cache
#
# So far the model was a table. With a transformer, generating is expensive, and most of the expense can be avoided.
#
# To produce token number `n + 1`, the plain loop feeds all `n` tokens through the model. For the next token it feeds all `n + 1`, and recomputes everything it computed a moment ago. But thanks to the causal mask, the keys and values of earlier tokens **cannot change** when a new token is added: they never see it. So store them. Each step then computes one query, one key and one value, for the newest token only.

# %%
class CachedAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, x, cache=None):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in self.qkv(x).split(d, dim=-1))
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)                       # old keys, then the new one
            v = torch.cat([cache[1], v], dim=2)
        # whole sequence at once: mask the future. One new token: everything stored is its past, so no mask is needed.
        z = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        return self.out(z.transpose(1, 2).reshape(B, T, d)), (k, v)

class SmallGPT(nn.Module):
    def __init__(self, vocab=200, d=128, layers=3, h=4, context=600):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(context, d)
        self.attn = nn.ModuleList([CachedAttention(d, h) for _ in range(layers)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(layers)])
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, ids, caches=None):
        seen = 0 if caches is None else caches[0][0].shape[2]          # how many tokens are already stored
        x = self.tok(ids) + self.pos(torch.arange(seen, seen + ids.shape[1]))
        new = []
        for i in range(len(self.attn)):
            a, c = self.attn[i](self.n1[i](x), None if caches is None else caches[i])
            new.append(c)
            x = x + a
            x = x + self.mlp[i](self.n2[i](x))
        return self.head(self.norm(x)), new

torch.manual_seed(0)
model = SmallGPT().eval()

# %% [markdown]
# Two details are easy to get wrong. The new token's **position** is the number of tokens already stored, not 0. And the mask is needed only when a whole sequence goes in at once. Now the two loops, using greedy decoding so that the outputs can be compared exactly. The model is untrained: we are testing speed and equality, not writing.

# %%
@torch.no_grad()
def generate_plain(ids, n):
    for _ in range(n):
        logits, _ = model(ids)                                        # the whole text, every time
        ids = torch.cat([ids, logits[:, -1:].argmax(-1)], dim=1)
    return ids

@torch.no_grad()
def generate_cached(ids, n):
    logits, caches = model(ids)                                       # the prompt, once
    for i in range(n):
        new = logits[:, -1:].argmax(-1)
        ids = torch.cat([ids, new], dim=1)
        if i < n - 1:
            logits, caches = model(new, caches)                       # one token in
    return ids

prompt = torch.randint(0, 200, (1, 10))
a, b = generate_plain(prompt, 100), generate_cached(prompt, 100)
print("same 100 tokens:", torch.equal(a, b))

with torch.no_grad():
    full, _ = model(a)
    logits, caches = model(a[:, :50])
    stepwise = [logits[:, -1]]
    for t in range(50, a.shape[1]):
        logits, caches = model(a[:, t:t + 1], caches)
        stepwise.append(logits[:, -1])
print("largest difference in any logit:", (full[:, 49:] - torch.stack(stepwise, dim=1)).abs().max().item())

# %% [markdown]
# Identical tokens, and logits equal up to rounding. The cache changes nothing about the result. Now the time.

# %%
lengths = [50, 100, 200, 400]
plain, cached = [], []
generate_plain(prompt, 5); generate_cached(prompt, 5)                 # warm up
for n in lengths:
    t = time.perf_counter(); generate_plain(prompt, n); plain.append(time.perf_counter() - t)
    t = time.perf_counter(); generate_cached(prompt, n); cached.append(time.perf_counter() - t)
    print(f"{n:3d} new tokens   plain {plain[-1]:6.2f} s   cached {cached[-1]:6.2f} s   {plain[-1] / cached[-1]:.1f} times faster")

# %%
def scores_computed(n, use_cache):
    """Attention scores computed per head and layer while generating n tokens from a one-token prompt."""
    return sum(t if use_cache else t * t for t in range(1, n + 1))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(lengths, plain, "o-", color="#B3261E", label="no cache"); axes[0].plot(lengths, cached, "o-", color="#17694A", label="KV cache")
axes[0].set_xlabel("tokens generated"); axes[0].set_ylabel("seconds"); axes[0].set_title("Measured time"); axes[0].legend()
ts = range(1, 401)
axes[1].plot(ts, [t * t for t in ts], color="#B3261E", label="no cache"); axes[1].plot(ts, list(ts), color="#17694A", label="KV cache")
axes[1].set_xlabel("position being generated"); axes[1].set_ylabel("attention scores for this token"); axes[1].set_title("Work per token"); axes[1].legend()
plt.tight_layout(); plt.show()
print(f"scores to generate 400 tokens: {scores_computed(400, False):,} without, {scores_computed(400, True):,} with the cache")

# %% [markdown]
# Exact timings depend on your machine, and the gap widens with length. Without a cache the work for token $t$ grows like $t^2$ scores; with it, like $t$.
#
# ### What the cache costs
#
# It trades computation for memory: two vectors (key and value) per token, per layer.

# %%
size = sum(k.numel() + v.numel() for k, v in caches)
layers, d, tokens = 3, 128, caches[0][0].shape[2]
print(f"numbers stored for {tokens} tokens: {size:,}  =  2 x {layers} layers x {tokens} tokens x {d}")
print(f"a model with 32 layers and width 4,096, 8,000 tokens, 2 bytes per number: {2 * 32 * 8000 * 4096 * 2 / 1e9:.1f} GB for one conversation")

# %% [markdown]
# That is why serving many long conversations at once is a memory problem. Week 34 is about what engineers do with that fact.
#
# ## Recap
#
# - Decoding is separate from the model: a function from logits to the next token.
# - Greedy decoding loops. Beam search finds more probable text, which helps translation and hurts stories.
# - Temperature reshapes; top-k, top-p and min-p cut the tail; penalties act on what was already written.
# - Stop tokens and a length limit end the text.
# - The KV cache stores keys and values, which cannot change under a causal mask. Same output, far less work, more memory.
#
# Next: the practice notebook. Then Phase 5, where the model gets real data and real scale.
