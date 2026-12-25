# %% [markdown]
# # Week 29 · Practice: instruction tuning
#
# Six exercises. You will write the plumbing that turns conversations into training batches, then use it to tune a small model.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)
IGNORE = -100

# %% [markdown]
# ## Exercise 1 · Render a chat
#
# Write `render(messages, add_generation_prompt)`. `messages` is a list of dictionaries with a `role` (`"system"`, `"user"` or `"assistant"`) and a `content` string. The output is one string:
#
# - it starts with `<bos>`,
# - each message becomes `<|role|>content<|end|>` with the role filled in and no extra spaces,
# - if `add_generation_prompt` is true, `<|assistant|>` is added at the very end.
#
# Raise a `ValueError` for any other role: a silent typo here is a very common bug.

# %%
def render(messages, add_generation_prompt=False):
    ### BEGIN SOLUTION
    out = "<bos>"
    for m in messages:
        if m["role"] not in ("system", "user", "assistant"):
            raise ValueError("unknown role: " + m["role"])
        out += f"<|{m['role']}|>{m['content']}<|end|>"
    return out + ("<|assistant|>" if add_generation_prompt else "")
    ### END SOLUTION

# %%
chat = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
assert render(chat) == "<bos><|system|>Be brief.<|end|><|user|>Hi<|end|>", f"got {render(chat)!r}"
assert render(chat, add_generation_prompt=True).endswith("<|end|><|assistant|>"), "with add_generation_prompt the string must end by handing over to the assistant"
try:
    render([{"role": "asistant", "content": "x"}])
    raise AssertionError("a misspelled role should raise ValueError")
except ValueError:
    pass
print("✓ Exercise 1  ", render(chat, True))

# %% [markdown]
# ## Exercise 2 · Labels for a conversation with several turns
#
# Now with token ids. `turns` is a list of `(role, ids)` pairs, where `role` is `"user"` or `"assistant"`. Build two lists of equal length:
#
# - `ids`: `BOS`, then for each turn the role marker (`USER` or `ASSISTANT`), the turn's ids, and `END`.
# - `labels`: the same numbers, except that everything the assistant does **not** produce is replaced by `IGNORE`. The assistant produces its own words and its own `END`. It does not produce its role marker.
#
# <details><summary>Hint</summary>
#
# Build both lists in the same loop. For an assistant turn append `[ASSISTANT] + words + [END]` to `ids`, and `[IGNORE] + words + [END]` to `labels`.
#
# </details>

# %%
PAD, BOS, USER, ASSISTANT, END = 0, 1, 2, 3, 4

def build_example(turns):
    ### BEGIN SOLUTION
    ids, labels = [BOS], [IGNORE]
    for role, words in turns:
        words = list(words)
        if role == "assistant":
            ids += [ASSISTANT] + words + [END]
            labels += [IGNORE] + words + [END]
        else:
            ids += [USER] + words + [END]
            labels += [IGNORE] * (len(words) + 2)
    return ids, labels
    ### END SOLUTION

# %%
ids, labels = build_example([("user", [10, 11]), ("assistant", [12]), ("user", [13]), ("assistant", [14, 15])])
assert ids == [1, 2, 10, 11, 4, 3, 12, 4, 2, 13, 4, 3, 14, 15, 4], f"check the ids: {ids}"
assert len(labels) == len(ids), "ids and labels must have the same length"
assert [t for t in labels if t != IGNORE] == [12, 4, 14, 15, 4], "only assistant words and the END after them should be scored"
assert labels[5] == IGNORE, "the assistant marker comes from the template, so it is not scored"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · Collate and shift
#
# `examples` is a list of `(ids, labels)` pairs of different lengths. Return two tensors `x` and `y` such that the model reads `x` and is scored against `y`:
#
# 1. pad all ids on the right with `PAD`, and all labels on the right with `IGNORE`, to the longest example in the batch,
# 2. shift: `x` is all but the last column of the ids, `y` is all but the first column of the labels.

# %%
def collate(examples):
    ### BEGIN SOLUTION
    longest = max(len(ids) for ids, _ in examples)
    ids = torch.tensor([i + [PAD] * (longest - len(i)) for i, _ in examples])
    labels = torch.tensor([l + [IGNORE] * (longest - len(l)) for _, l in examples])
    return ids[:, :-1], labels[:, 1:]
    ### END SOLUTION

# %%
a = build_example([("user", [10, 11, 12]), ("assistant", [13, 14])])
b = build_example([("user", [10]), ("assistant", [15])])
x, y = collate([a, b])
assert x.shape == y.shape == (2, len(a[0]) - 1), f"wrong shapes: {tuple(x.shape)} and {tuple(y.shape)}"
assert y[1].tolist()[-3:] == [IGNORE] * 3, "padding must be ignored by the loss"
where = (x[1] == ASSISTANT).nonzero().item()
assert y[1, where] == 15, "at the assistant marker the model should be asked for the first word of the answer"
print("✓ Exercise 3"); print(x); print(y)

# %% [markdown]
# ## Exercise 4 · The masked loss by hand
#
# Given `logits` of shape `(batch, time, vocab)` and `y` of shape `(batch, time)`, return the average of `-log p(target)` over the positions where `y` is not `IGNORE`. Do not use `F.cross_entropy`.
#
# <details><summary>Hint</summary>
#
# Make a mask `keep = y != IGNORE`. Then `logits[keep]` has shape `(kept, vocab)` and `y[keep]` has shape `(kept,)`. Continue with `F.log_softmax`.
#
# </details>

# %%
def masked_loss(logits, y):
    ### BEGIN SOLUTION
    keep = y != IGNORE
    logp = F.log_softmax(logits[keep], dim=-1)
    return -logp[torch.arange(len(logp)), y[keep]].mean()
    ### END SOLUTION

# %%
g = torch.Generator().manual_seed(0)
logits = torch.randn(*x.shape, 20, generator=g)
ref = F.cross_entropy(logits.reshape(-1, 20), y.reshape(-1), ignore_index=IGNORE)
assert torch.allclose(masked_loss(logits, y), ref), "does not match PyTorch: divide by the number of KEPT positions, not by all positions"
changed = logits.clone(); changed[y == IGNORE] += 5 * torch.randn_like(changed[y == IGNORE])
assert torch.allclose(masked_loss(changed, y), ref), "logits at ignored positions should not affect the loss"
print("✓ Exercise 4   loss:", round(ref.item(), 4))

# %% [markdown]
# ## Exercise 5 · Clean an instruction dataset
#
# `clean(rows, test_prompts, max_words)` takes a list of `(prompt, response)` strings and returns the rows to keep, in their original order. Drop a row if any of these holds:
#
# - the prompt or the response is empty after stripping spaces,
# - the response has more than `max_words` words,
# - the same prompt was already kept (compare after lower-casing and collapsing repeated spaces),
# - the prompt appears in `test_prompts` (same comparison): otherwise the test would be contaminated, as in week 27.
#
# <details><summary>Hint</summary>
#
# Write a helper `norm(s)` that returns `" ".join(s.lower().split())`. Keep a set of normalized prompts, and start it with the normalized test prompts.
#
# </details>

# %%
def clean(rows, test_prompts, max_words):
    ### BEGIN SOLUTION
    norm = lambda s: " ".join(s.lower().split())
    seen, kept = {norm(p) for p in test_prompts}, []
    for prompt, response in rows:
        key = norm(prompt)
        if not key or not response.strip() or len(response.split()) > max_words or key in seen:
            continue
        seen.add(key)
        kept.append((prompt, response))
    return kept
    ### END SOLUTION

# %%
rows = [("Name a color", "Blue"), ("name  a COLOR", "Red"), ("Add 2 and 3", "5"), ("  ", "hello"), ("Say hi", " "),
        ("Tell a story", "once upon a time there was a very long story"), ("Spell cat", "c a t")]
kept = clean(rows, test_prompts=["add 2 and  3"], max_words=6)
assert kept == [("Name a color", "Blue"), ("Spell cat", "c a t")], f"kept the wrong rows: {kept}"
print("✓ Exercise 5   kept", len(kept), "of", len(rows))

# %% [markdown]
# ## Exercise 6 · Tune a model with your own plumbing
#
# The next cell defines a small untrained model and a two-task dataset over letters. The prompt says `first` or `last`, then gives three letters, and the answer is the first or last of them. (With so small a task, no pretraining is needed.)
#
# Write `answer(model, prompt_ids, max_new)`: wrap the prompt with `BOS`, `USER`, `END` and `ASSISTANT`, then generate greedily one token at a time until the model emits `END` or `max_new` tokens have been produced. Return the list of new tokens **without** `END`, and a boolean saying whether it stopped by itself.
#
# Then write the training loop in `tune`, using your `build_example`, `collate` and `masked_loss`.

# %%
FIRST, LAST, A = 5, 6, 7                  # word ids; letters are 7 to 14
VOCAB = 15

class TinyGPT(nn.Module):
    def __init__(self, d=32, heads=4, layers=2, context=16):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(context, d)
        layer = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.ModuleList([layer() for _ in range(layers)])
        self.ln, self.lm_head = nn.LayerNorm(d), nn.Linear(d, VOCAB, bias=False)

    def forward(self, ids):
        T = ids.shape[1]
        causal = torch.full((T, T), float("-inf")).triu(1)
        x = self.tok(ids) + self.pos(torch.arange(T))
        for b in self.blocks:
            x = b(x, src_mask=causal)
        return self.lm_head(self.ln(x))

def sample_task(rng):
    abc = [A + rng.randrange(8) for _ in range(3)]
    which = rng.choice([FIRST, LAST])
    return [which] + abc, [abc[0] if which == FIRST else abc[-1]]

# %%
@torch.no_grad()
def answer(model, prompt_ids, max_new=4):
    ### BEGIN SOLUTION
    ids = [BOS, USER] + list(prompt_ids) + [END, ASSISTANT]
    new = []
    for _ in range(max_new):
        nxt = int(model(torch.tensor([ids + new]))[0, -1].argmax())
        if nxt == END:
            return new, True
        new.append(nxt)
    return new, False
    ### END SOLUTION

def tune(model, steps=250, batch=32, lr=3e-3):
    rng = random.Random(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        conversations = [sample_task(rng) for _ in range(batch)]          # (prompt ids, answer ids) pairs
        ### BEGIN SOLUTION
        x, y = collate([build_example([("user", q), ("assistant", a)]) for q, a in conversations])
        loss = masked_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        ### END SOLUTION
    return model

# %%
torch.manual_seed(0)
model = tune(TinyGPT())
rng = random.Random(99)
tests = [sample_task(rng) for _ in range(100)]
outs = [answer(model, q) for q, _ in tests]
right = sum(new == a for (new, _), (_, a) in zip(outs, tests)) / len(tests)
stopped = sum(done for _, done in outs) / len(tests)
assert stopped > 0.95, f"the model should learn to emit END; it stopped by itself in {stopped:.0%} of cases"
assert right > 0.95, f"exact match should be above 0.95, got {right:.2f}"
print(f"✓ Exercise 6   exact match {right:.2f}, stopped by itself {stopped:.2f}")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A colleague's fine-tuned model gives a good answer and then invents the user's next question, answers that, and so on until it hits the token limit. Name two likely causes.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Either the model never learned to emit the end token (it was missing from the training examples, or its label was masked out along with the padding, which happens when the padding token and the end token share an id), or the model does emit it but the generation code does not treat that token as a stop signal. Print the raw token ids, special tokens included, to tell the two apart.
# <!-- END SOLUTION -->
#
# **B.** Why is the loss on prompt tokens left out, when the base model was pretrained on exactly that kind of next-token loss?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** At inference the user writes the prompt and the model only writes responses, so that is the behavior to train. User text is often unpredictable, so its loss stays high and takes up much of the gradient. The model can also be pushed toward imitating users. Pretraining had a different aim: learning language from all available text.
# <!-- END SOLUTION -->
#
# **C.** You have budget to write either 2,000 examples of one task or 200 examples each of ten tasks. The assistant will face open-ended requests. Which do you choose?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The ten tasks, with varied wording. The base model already has many skills, and tuning mostly teaches it the format and the habit of answering. Many near-identical examples teach a narrow pattern, as the one-phrasing experiment in the lesson showed. If the product did only one thing, the answer would be the reverse.
# <!-- END SOLUTION -->
