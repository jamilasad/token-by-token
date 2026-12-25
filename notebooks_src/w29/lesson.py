# %% [markdown]
# # Week 29 · Instruction tuning and chat formats
#
# This notebook turns a model that continues text into a model that answers. You will see the base model fail to answer a question it has all the skills for, and then fix that with a small set of examples.
#
# **How to use it.** Before you run a cell, say out loud what you expect it to print. Then run it. When the output surprises you, stop and work out why.
#
# **What we build**
#
# 1. A tiny base model, pretrained on plain documents
# 2. A chat template with special tokens
# 3. A masked loss, so that only the assistant's words are learned
# 4. A batch of conversations of different lengths, padded correctly
# 5. The fine-tuned assistant, tested on prompts it has never seen
# 6. Three things that go wrong: no mask, the wrong template, and one-note data
#
# **How the real workflow differs.** A real base model is downloaded, has billions of weights, and is tuned on thousands to millions of conversations. Ours is pretrained here in seconds, and its world contains only eight letters, two numbers and four kinds of task. The code for the template, the mask and the padding is the same at any size.

# %%
import copy, random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.set_num_threads(1)          # tiny matrices: one thread is faster than several

# %% [markdown]
# ## 1. A base model that has read documents
#
# The pretraining text has two kinds of document. Statements contain the skills: spelling something backwards, counting letters, and so on. Question lists contain the way people ask, but as in many real documents, the questions are followed by more questions and not by answers.

# %%
letters = list("abcdefgh")
numbers = ["2", "3"]

# For each task: how people phrase it, and how the right answer is computed.
PHRASINGS = {
    "reverse": ["reverse {x}", "write {x} backwards", "please flip {x} around", "can you write {x} in reverse", "spell {x} in reverse order"],
    "last":    ["what is the last letter of {x}", "which letter ends {x}", "please give the final letter of {x}", "can you name the last letter of {x}", "tell me the letter at the end of {x}"],
    "repeat":  ["say {x} twice", "repeat {x} two times", "please write {x} two times", "can you repeat {x}", "give me {x} twice"],
    "count":   ["how many letters are in {x}", "count the letters of {x}", "please count {x}", "can you count the letters in {x}", "tell me how many letters {x} has"],
}
HELD_OUT = {                      # never used in fine-tuning; only for testing
    "reverse": "can you spell {x} backwards", "last": "give me the last letter of {x}",
    "repeat": "please say {x} two times", "count": "please count the letters in {x}",
}
ANSWER = {
    "reverse": lambda x: " ".join(reversed(x.split())),
    "last": lambda x: x.split()[-1],
    "repeat": lambda x: x + " " + x,
    "count": lambda x: str(len(x.split())),
}

def random_input(rng):
    return " ".join(rng.choice(letters) for _ in range(rng.choice([2, 3])))

STATEMENT = {"reverse": "{x} backwards is {y} .", "last": "{x} ends with {y} .", "repeat": "{x} twice is {y} .", "count": "{x} has {y} letters ."}

def document(rng):
    if rng.random() < 0.3:                                       # a list of questions, with no answers
        tasks = [rng.choice(list(PHRASINGS)) for _ in range(3)]
        return " ".join(rng.choice(PHRASINGS[t] + [HELD_OUT[t]]).format(x=random_input(rng)) + " ?" for t in tasks)
    parts = []
    for _ in range(2):                                           # two statements of fact
        task, x = rng.choice(list(PHRASINGS)), random_input(rng)
        parts.append(STATEMENT[task].format(x=x, y=ANSWER[task](x)))
    return " ".join(parts)

rng = random.Random(0)
docs = [document(rng) for _ in range(6000)]
for d in docs[:6]:
    print(d)

# %%
words = sorted({w for d in docs for w in d.split()} | set(numbers) | set(letters))
vocab = ["<pad>", "<bos>"] + words
stoi = {w: i for i, w in enumerate(vocab)}
PAD, BOS = 0, 1
encode = lambda text: [stoi[w] for w in text.split()]
decode = lambda ids: " ".join(vocab[int(i)] for i in ids)

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = [t.view(B, T, self.heads, D // self.heads).transpose(1, 2) for t in self.qkv(self.ln1(x)).chunk(3, dim=-1)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.ln2(x))

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=64, heads=4, layers=2, context=48):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.lm_head(self.ln(x))

def pad_to_longest(seqs, fill):
    out = torch.full((len(seqs), max(map(len, seqs))), fill)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out

torch.manual_seed(0)
base = TinyGPT(len(vocab))
opt = torch.optim.AdamW(base.parameters(), lr=3e-3)
doc_ids = [[BOS] + encode(d) for d in docs]
for step in range(400):
    ids = pad_to_longest(random.sample(doc_ids, 48), PAD)
    logits = base(ids[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, len(vocab)), ids[:, 1:].reshape(-1), ignore_index=PAD)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0 or step == 399:
        print(f"step {step:3d}   loss {loss.item():.3f}")

# %% [markdown]
# ### Ask it something
#
# Greedy decoding (week 22): always take the most likely next token.

# %%
@torch.no_grad()
def generate(model, prompts, stop=None, max_new=10):
    """Greedy decoding for a list of token-id lists of different lengths. Returns (new tokens, stopped?) for each."""
    lengths = torch.tensor([len(p) for p in prompts])
    ids = torch.full((len(prompts), int(lengths.max()) + max_new), PAD)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p)
    rows = torch.arange(len(prompts))
    for k in range(max_new):
        logits = model(ids[:, :int(lengths.max()) + k])
        ids[rows, lengths + k] = logits[rows, lengths + k - 1].argmax(-1)     # read each row at its own last token
    out = []
    for i, L in enumerate(lengths.tolist()):
        new = ids[i, L:].tolist()
        done = stop is not None and stop in new
        out.append((new[:new.index(stop)] if done else new, done))
    return out

questions = ["reverse c a f", "what is the last letter of d b", "how many letters are in b g e", "say b g twice"]
for text in ["c a f backwards is", "d b h has"] + questions:
    new, _ = generate(base, [[BOS] + encode(text)])[0]
    print(f"{text:32s} -> {decode(new)}")

# %% [markdown]
# Look closely. The base model **can** reverse letters and count them: give it the start of a statement and it finishes it correctly (then keeps going, because documents do). Ask it to reverse something and it continues the document it thinks it is in, a list of questions, by adding a question mark and more questions.
#
# Nothing is broken. "Continue this text" and "do what this text says" are different jobs, and it was trained for the first.
#
# ## 2. A chat template
#
# We need an unmistakable way to say who is speaking and when they have finished. Three new **special tokens** do that. They are single ids that can never appear in ordinary text.
#
# ```
# <bos> <|user|> reverse c a f <|end|> <|assistant|> f a c <|end|>
# ```
#
# The vocabulary grows by three, so the embedding table and the output head each need three new rows. The old rows are copied unchanged.

# %%
specials = ["<|user|>", "<|assistant|>", "<|end|>"]
for s in specials:
    if s not in stoi:
        stoi[s] = len(vocab); vocab.append(s)
USER, ASSISTANT, END = [stoi[s] for s in specials]

def with_new_tokens(model, new_size):
    torch.manual_seed(0)
    grown = TinyGPT(new_size)
    old = model.state_dict()
    fresh = grown.state_dict()
    for name, w in old.items():
        if name in ("tok.weight", "lm_head.weight"):
            fresh[name][:w.shape[0]] = w                 # keep the old rows
            fresh[name][w.shape[0]:] = w.mean(0)         # start new rows at the average old row
        else:
            fresh[name] = w.clone()
    grown.load_state_dict(fresh)
    return grown

chat_base = with_new_tokens(base, len(vocab))
print("embedding table:", tuple(base.tok.weight.shape), "->", tuple(chat_base.tok.weight.shape))

def render_prompt(question):
    """Everything up to the point where the assistant starts to speak."""
    return [BOS, USER] + encode(question) + [END, ASSISTANT]

print(decode(render_prompt("reverse c a f")))

# %% [markdown]
# ## 3. Mask the loss
#
# A training example is the prompt followed by the response and `<|end|>`. We want the model to learn to *write responses*. We do not want it to learn to write the user's side.
#
# So we make a second list, the **labels**: a copy of the ids where every prompt token is replaced by `-100`. PyTorch's cross-entropy skips targets with that value (it is the default `ignore_index`).

# %%
IGNORE = -100

def make_example(question, answer, mask_prompt=True):
    prompt = render_prompt(question)
    response = encode(answer) + [END]
    ids = prompt + response
    labels = ([IGNORE] * len(prompt) if mask_prompt else list(prompt)) + response
    return ids, labels

ids, labels = make_example("reverse c a f", "f a c")
print(f"{'position':>8} {'input token':>15} {'must predict':>15}")
for t in range(len(ids) - 1):
    target = labels[t + 1]
    print(f"{t:8d} {vocab[ids[t]]:>15} {'(ignored)' if target == IGNORE else vocab[target]:>15}")

# %% [markdown]
# The first scored prediction is made **at** `<|assistant|>`: having seen that token, the model must produce the first word of the answer. The last one is `<|end|>`, which is how it learns to stop.
#
# ## 4. Collate a batch
#
# Conversations have different lengths, so we pad. The ids are padded with `<pad>` and the labels with `-100`, so padding never counts toward the loss. We pad on the right, where the causal mask already prevents real tokens from seeing it.

# %%
def collate(examples):
    ids = pad_to_longest([e[0] for e in examples], PAD)
    labels = pad_to_longest([e[1] for e in examples], IGNORE)
    return ids[:, :-1], labels[:, 1:]                    # shift by one: position t predicts token t + 1

x, y = collate([make_example("reverse c a f", "f a c"), make_example("please count a b", "2")])
for row_x, row_y in zip(x, y):
    print("in :", decode(row_x)); print("out:", " ".join("·" if t == IGNORE else vocab[t] for t in row_y.tolist())); print()

# %% [markdown]
# ## 5. The instruction dataset and the training loop
#
# 800 short conversations over four tasks, five phrasings each. The test set uses other inputs (a quarter of all inputs is reserved for it). We also test on a sixth phrasing per task that is never used in fine-tuning.

# %%
def is_test_input(x):
    """A fixed quarter of all inputs is set aside for testing and never tuned on."""
    return sum(stoi[w] * 7 ** i for i, w in enumerate(x.split())) % 4 == 0

def make_dataset(n, seed, phrasings=PHRASINGS, test=False):
    r, out = random.Random(seed), []
    while len(out) < n:
        task = r.choice(list(PHRASINGS))
        x = random_input(r)
        if is_test_input(x) == test:
            out.append((task, x, r.choice(phrasings[task]).format(x=x), ANSWER[task](x)))
    return out

test_set = make_dataset(240, seed=1, test=True)
train_set = make_dataset(800, seed=2)
new_wording = [(t, x, HELD_OUT[t].format(x=x), a) for t, x, _, a in test_set]
for row in train_set[:4]:
    print(row)

# %%
def tune(data, mask_prompt=True, steps=250, seed=0):
    torch.manual_seed(seed); r = random.Random(seed)
    model = copy.deepcopy(chat_base)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    examples = [make_example(q, a, mask_prompt) for _, _, q, a in data]
    losses = []
    for step in range(steps):
        x, y = collate(r.sample(examples, 48))
        loss = F.cross_entropy(model(x).reshape(-1, len(vocab)), y.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return model, losses

def evaluate(model, data, render=render_prompt):
    """Exact match on the answer, and how often the model stopped by itself."""
    outs = generate(model, [render(q) for _, _, q, _ in data], stop=END)
    right = [decode(new) == a and done for (new, done), (_, _, _, a) in zip(outs, data)]
    return np.mean(right), np.mean([done for _, done in outs])

def report(name, model, data, **kw):
    acc, stopped = evaluate(model, data, **kw)
    print(f"{name:44s} exact match {acc:.2f}   stopped by itself {stopped:.2f}")
    return acc

report("before tuning", chat_base, test_set)
assistant, losses = tune(train_set)
report("after tuning, familiar wording", assistant, test_set)
report("after tuning, wording never tuned on", assistant, new_wording);

# %%
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(losses, color="#2747D4"); ax.set_xlabel("step"); ax.set_ylabel("loss on response tokens"); ax.set_title("Instruction tuning")
plt.show()
for q in questions + ["can you spell d e a backwards"]:
    before = decode(generate(chat_base, [[BOS] + encode(q)])[0][0])
    after, done = generate(assistant, [render_prompt(q)], stop=END)[0]
    print(f"{q}\n   base      : {before}\n   assistant : {decode(after)}{'  <|end|>' if done else '  (did not stop)'}")

# %% [markdown]
# The assistant answers and stops, and it does well on inputs it never saw. New *wording* is a different story, and we come back to it in part 6. Which tasks suffer most?

# %%
for task in PHRASINGS:
    rows = [r for r in test_set if r[0] == task]
    rows2 = [r for r in new_wording if r[0] == task]
    print(f"{task:8s} familiar wording {evaluate(assistant, rows)[0]:.2f}   new wording {evaluate(assistant, rows2)[0]:.2f}")

# %% [markdown]
# ## 6. Three ways to get it wrong
#
# ### A. Use a different template at inference
#
# The weights are the same. Only the way the prompt is wrapped changes.

# %%
wrappers = {
    "the training template": render_prompt,
    "no <|assistant|> marker": lambda q: [BOS, USER] + encode(q) + [END],
    "no <|end|> after the user": lambda q: [BOS, USER] + encode(q) + [ASSISTANT],
    "no template, raw question": lambda q: [BOS] + encode(q),
}
template_results = {name: report(name, assistant, test_set, render=w) for name, w in wrappers.items()}

# %% [markdown]
# Every wrapper is perfectly readable to a person. To the model they are token sequences it was never tuned on, and one missing marker is enough to ruin it. It still replies, and it still stops, so nothing looks broken from the outside. In a large model the drop is usually smaller, which makes this bug harder to notice: the model loads, answers, and is quietly worse.
#
# ### B. Skip the mask
#
# Now train on every token, prompts included. First, how much of the loss is about the prompt?

# %%
unmasked, _ = tune(train_set, mask_prompt=False)
x, y_all = collate([make_example(q, a, mask_prompt=False) for _, _, q, a in test_set])
_, y_resp = collate([make_example(q, a) for _, _, q, a in test_set])

@torch.no_grad()
def loss_split(model):
    nll = F.cross_entropy(model(x).transpose(1, 2), y_all, ignore_index=IGNORE, reduction="none")
    resp = y_resp != IGNORE
    prompt = (y_all != IGNORE) & ~resp
    return nll[prompt].mean().item(), nll[resp].mean().item(), prompt.sum().item(), resp.sum().item()

for name, m in [("masked", assistant), ("unmasked", unmasked)]:
    p, r, np_, nr = loss_split(m)
    print(f"{name:9s} loss per prompt token {p:.2f}   per response token {r:.3f}   ({np_} prompt tokens, {nr} response tokens)")
report("tuned without a mask", unmasked, test_set)
report("tuned without a mask, new wording", unmasked, new_wording);

# %% [markdown]
# Without the mask, most of the scored tokens belong to the user. Many of them cannot be predicted at all (which letters will someone ask about?), so that part of the loss never gets small and spends training effort on imitating users.
#
# Look at the loss per response token, the part we care about: after the same number of steps it is higher without the mask, and exact match is a little lower too. How much this hurts depends on the data. It matters most with long prompts and short answers.
#
# ### C. One phrasing per task
#
# Same number of examples, less variety.

# %%
narrow = {t: ps[:1] for t, ps in PHRASINGS.items()}
one_note, _ = tune(make_dataset(800, seed=2, phrasings=narrow))
same_words = [(t, x, narrow[t][0].format(x=x), a) for t, x, _, a in test_set]
report("one phrasing: tested on that phrasing", one_note, same_words)
report("one phrasing: tested on all familiar ones", one_note, test_set)
report("one phrasing: tested on new wording", one_note, new_wording)
report("five phrasings: tested on new wording", assistant, new_wording);

# %% [markdown]
# On its own phrasing the narrow model looks finished. Ask in other words and it falls down. If you had tested only with prompts that look like the training set, you would have shipped it.
#
# Look at the last line too. Even with five phrasings per task, wording that was never tuned on is answered far less reliably than familiar wording. Five is not many, and our base model has read very little. Variety in the data buys robustness, a larger pretrained base buys more of it, and only a test set with new wording can show how much you have.
#
# ## On your own machine
#
# Libraries store the template with the tokenizer, so that training and inference cannot drift apart. **Always use that stored template** and never type the markers by hand.
#
# ```python
# from transformers import AutoTokenizer, AutoModelForCausalLM
#
# name = "path-or-name-of-a-chat-model"
# tok = AutoTokenizer.from_pretrained(name)
# model = AutoModelForCausalLM.from_pretrained(name)
#
# messages = [
#     {"role": "system", "content": "You answer in one sentence."},
#     {"role": "user", "content": "Why is the sky blue?"},
# ]
# print(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))   # look at it
#
# enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
# out = model.generate(**enc, max_new_tokens=60)
# print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
# ```
#
# `add_generation_prompt=True` appends the marker that hands the turn to the assistant: experiment A showed what happens without it. For training, build `labels` as we did, with `-100` on everything the assistant did not write.
#
# ## Recap
#
# - A base model continues documents. Supervised fine-tuning on conversations changes which document it thinks it is in.
# - A chat template marks who speaks and where each turn ends. Use exactly the same one for training and inference.
# - Labels of `-100` keep prompts and padding out of the loss.
# - The model stops because it learned to emit the end token.
# - Vary the wording of your data, and test on wording and inputs you did not train on.
#
# Next: the practice notebook.
