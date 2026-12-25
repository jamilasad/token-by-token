# %% [markdown]
# # Week 21 · Practice: build a GPT
#
# Seven exercises. You write the batch function, the block, the model and the generation loop again, this time from memory, and then use your model for two small experiments.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.
#
# The attention layer is given. You wrote it in week 18.

# %%
import math, random
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0)
torch.manual_seed(0)

names = ["mira", "tomas", "ada", "the baker", "the pilot"]
actions = ["buys", "paints", "repairs", "forgets", "carries"]
things = ["a red kite", "the old clock", "two lamps", "a small boat", "the blue door"]
times = ["on monday", "at noon", "in the rain", "before dinner"]
text = " ".join(f"{random.choice(names)} {random.choice(actions)} {random.choice(things)} {random.choice(times)}." for _ in range(400))
print(len(text), "characters.", text[:110])

class CausalSelfAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.qkv, self.out = h, nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in self.qkv(x).split(d, dim=-1))
        return self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d))

# %% [markdown]
# ## Exercise 1 · A character tokenizer
#
# Build `chars` (the sorted list of distinct characters in `text`) and write `encode` (string to list of integers) and `decode` (list of integers to string).

# %%
### BEGIN SOLUTION
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
### END SOLUTION

def encode(s):
    ### BEGIN SOLUTION
    return [stoi[c] for c in s]
    ### END SOLUTION

def decode(ids):
    ### BEGIN SOLUTION
    return "".join(chars[i] for i in ids)
    ### END SOLUTION

# %%
assert chars == sorted(chars) and len(chars) == len(set(text)), "chars should hold each distinct character once, sorted"
assert decode(encode("ada paints two lamps.")) == "ada paints two lamps.", "decode should undo encode"
assert max(encode(text)) == len(chars) - 1 and min(encode(text)) == 0, "ids should run from 0 to len(chars) - 1"
data = torch.tensor(encode(text))
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
print("✓ Exercise 1   vocabulary of", len(chars))

# %% [markdown]
# ## Exercise 2 · Batches
#
# Write `get_batch(source, block_size, batch_size)`. Pick `batch_size` random start positions and return `x` and `y`, both of shape `(batch_size, block_size)`, where `y` is `x` moved one character to the right in the source.
#
# <details><summary>Hint</summary>
#
# The last allowed start is `len(source) - block_size - 1`, because `y` needs one character after the window. `torch.randint(0, high, (n,))` never returns `high` itself.
#
# </details>

# %%
def get_batch(source, block_size, batch_size):
    ### BEGIN SOLUTION
    starts = torch.randint(0, len(source) - block_size, (batch_size,))
    x = torch.stack([source[s:s + block_size] for s in starts])
    y = torch.stack([source[s + 1:s + block_size + 1] for s in starts])
    return x, y
    ### END SOLUTION

# %%
ruler = torch.arange(50)                                    # a "text" whose characters are their own positions
seen = set()
for _ in range(300):
    x, y = get_batch(ruler, block_size=8, batch_size=4)
    assert x.shape == y.shape == (4, 8), f"expected shapes (4, 8), got {tuple(x.shape)} and {tuple(y.shape)}"
    assert torch.equal(y, x + 1), "y should be the character after each character of x"
    seen.update(y[:, -1].tolist())
assert 49 in seen, "the last character of the source is never used as a target: check the range of start positions"
assert len(seen) > 30, "start positions should be random"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · The block
#
# A pre-norm block with two layer norms, the given attention, and an MLP that expands four times with a GELU.

# %%
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        ### BEGIN SOLUTION
        self.norm1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, h)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        ### END SOLUTION

    def forward(self, x):
        ### BEGIN SOLUTION
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))
        ### END SOLUTION

# %%
block = Block(16, 4)
x = torch.randn(2, 6, 16)
assert block(x).shape == x.shape, "a block keeps the shape"
assert sum(p.numel() for p in block.parameters()) == 4 * 16 * 16 + (8 * 16 * 16 + 5 * 16) + 4 * 16, "expected 4d² for attention, 8d² + 5d for the MLP, 4d for the norms"
x2 = x.clone(); x2[:, 5] += 1
assert torch.allclose(block(x)[:, :5], block(x2)[:, :5], atol=1e-6), "a later token changed an earlier output"
big = 1000 * x
assert (block(big) - big).abs().max() < 100, "the branches should read a normalized copy, so a huge stream gets only a modest correction"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · The model and its loss
#
# Finish `forward`. Return `(logits, loss)`; `logits` has shape `(B, T, vocab)`, and `loss` is `None` when no targets are given.
#
# <details><summary>Hint</summary>
#
# `F.cross_entropy` wants a two-dimensional table of scores and a one-dimensional list of targets. Flatten the first two axes of the logits: `logits.view(B * T, -1)`, and the targets with `targets.view(B * T)`.
#
# </details>

# %%
class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, d=48, layers=2, h=4):
        super().__init__()
        self.block_size = block_size
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(block_size, d)
        self.blocks = nn.Sequential(*[Block(d, h) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, targets=None):
        B, T = ids.shape
        ### BEGIN SOLUTION
        x = self.tok(ids) + self.pos(torch.arange(T))
        logits = self.head(self.norm(self.blocks(x)))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        ### END SOLUTION

# %%
torch.manual_seed(0)
model = GPT(len(chars), block_size=32)
x, y = get_batch(train_data, 32, 16)
logits, loss = model(x, y)
assert logits.shape == (16, 32, len(chars)), f"logits have shape {tuple(logits.shape)}"
assert model(x)[1] is None, "without targets the loss should be None"
assert abs(loss.item() - math.log(len(chars))) < 0.1, f"an untrained model should start near ln(V) = {math.log(len(chars)):.2f}, got {loss.item():.2f}"
a, b = torch.full((1, 4), 3), torch.tensor([[3, 3, 3, 3]])
assert not torch.allclose(model(a)[0][0, 0], model(b)[0][0, 3], atol=1e-6), "the same character at different positions should give different logits: are positions added?"
print("✓ Exercise 4")

# %% [markdown]
# ## Exercise 5 · Generate
#
# Write the loop. At each step: keep only the last `model.block_size` tokens, run the model, take the logits of the **last** position, apply softmax, draw one token with `torch.multinomial`, append it. Return all ids, prompt included.

# %%
@torch.no_grad()
def generate(model, ids, length):
    ### BEGIN SOLUTION
    for _ in range(length):
        logits, _ = model(ids[:, -model.block_size:])
        probs = F.softmax(logits[:, -1], dim=-1)
        ids = torch.cat([ids, torch.multinomial(probs, 1)], dim=1)
    return ids
    ### END SOLUTION

# %%
class CountsUp:
    """A pretend model that is certain that the next token is the previous one plus 1 (modulo 10), and dislikes long inputs."""
    block_size = 5
    def __call__(self, ids, targets=None):
        assert ids.shape[1] <= self.block_size, "you fed the model more than block_size tokens: crop the context"
        return F.one_hot((ids + 1) % 10, 10).float() * 100, None

out = generate(CountsUp(), torch.tensor([[7]]), 12)
assert out.shape == (1, 13), f"expected the prompt plus 12 new tokens, got shape {tuple(out.shape)}"
assert out[0].tolist() == [7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9], f"got {out[0].tolist()}: use the logits of the last position"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Train it
#
# Write `train(model, steps, lr, batch_size)`: the standard loop with AdamW on `train_data`. Return the list of training losses. Then read what your model writes.

# %%
def train(model, steps=300, lr=3e-3, batch_size=16):
    ### BEGIN SOLUTION
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        _, loss = model(*get_batch(train_data, model.block_size, batch_size))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
    ### END SOLUTION

@torch.no_grad()
def validation_loss(model, count=60):
    starts = torch.linspace(0, len(val_data) - 34, count).long()          # always the same places
    T = model.block_size
    x = torch.stack([val_data[s:s + T] for s in starts]); y = torch.stack([val_data[s + 1:s + T + 1] for s in starts])
    return model(x, y)[1].item()

# %%
torch.manual_seed(0)
model = GPT(len(chars), block_size=32)
before = validation_loss(model)
losses = train(model)
after = validation_loss(model)
print(f"validation loss {before:.2f} -> {after:.2f}")
print(decode(generate(model, torch.tensor([encode("the ")]), 160)[0].tolist()))
assert len(losses) == 300, "return one loss per step"
assert after < 1.0, "the validation loss should drop below 1.0 on this simple corpus"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Two experiments
#
# Use your code to answer two questions with numbers. Write `experiment(settings)`: for each dictionary in the list, build a `GPT(len(chars), **setting)` right after `torch.manual_seed(0)`, train it with the default settings, and return the list of validation losses.
#
# 1. **Context length:** 2, 8 and 32 characters, with 2 layers.
# 2. **Depth:** 1, 2 and 3 layers, with 32 characters of context.
#
# Before you run it, predict which change matters more on this corpus.

# %%
def experiment(settings):
    ### BEGIN SOLUTION
    results = []
    for setting in settings:
        torch.manual_seed(0)
        m = GPT(len(chars), **setting)
        train(m)
        results.append(validation_loss(m))
    return results
    ### END SOLUTION

# %%
contexts = [2, 8, 32]
by_context = experiment([dict(block_size=c, layers=2) for c in contexts])
for c, l in zip(contexts, by_context):
    print(f"context {c:2d}   validation loss {l:.3f}")
depths = [1, 2, 3]
by_depth = experiment([dict(block_size=32, layers=n) for n in depths])
for n, l in zip(depths, by_depth):
    print(f"layers {n}     validation loss {l:.3f}")
assert abs(by_context[2] - by_depth[1]) < 1e-3, "the two experiments share one setting and should agree on it: did you reset the seed each time?"
assert by_context[0] > by_context[1] > by_context[2], "more context should help here"
print("✓ Exercise 7")

# %% [markdown]
# Context made a large difference and depth almost none. The sentences come from a simple template, so one layer is enough to follow it, provided it can see far enough back. On real text both matter, and you would find out the same way: change one thing, keep the rest fixed, and compare validation losses.
#
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** In exercise 7, what does the model with 2 characters of context get wrong, and why can no amount of training fix it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** It cannot know which word it is in the middle of. After "e " many different words can follow, and what decides between them (was the last word a name, an action or a thing?) lies further back than two characters. The information is not in its input, so training can only bring it to the best guess given two characters.
# <!-- END SOLUTION -->
#
# **B.** Someone forgets the shift and trains with `y = x`. What will the training loss do, and what will the model write?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The loss falls quickly to almost zero, because every position is asked to output the character it is given, which it can read directly. When generating, the model repeats the last character for ever: it has learned to copy. A loss that is too good to be true is the warning, as in week 18.
# <!-- END SOLUTION -->
#
# **C.** Your training loss is 0.30 and your validation loss is 0.72. A colleague suggests a larger model, another suggests more text. Whom do you listen to first?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** More text. The gap says that the model already fits the training text much better than unseen text, so it has capacity to spare. A larger model would mostly widen the gap. If both losses were high and close together, the larger model would be the better suggestion.
# <!-- END SOLUTION -->
