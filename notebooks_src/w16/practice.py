# %% [markdown]
# # Week 16 · Practice: recurrence and attention
#
# Seven exercises, from one recurrent step to a decoder that looks back at its input.
#
# **How it works**
#
# - Replace each `raise NotImplementedError(...)` with your code.
# - Run the check cell underneath. It prints a tick when your code is right, and an assertion error with a message when it is not.
# - Stuck for more than ten minutes? Open the hint. Stuck after the hint? Read the matching part of the lesson notebook, close it, and write the code from memory.

# %%
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_ = torch.manual_seed(0)

# %% [markdown]
# ## Exercise 1 · Run an RNN over a batch
#
# Inputs `X` have shape `(batch, T, d_in)`. Return all hidden states, with shape `(batch, T, d_h)`. Start from zeros and use
#
# $$h_t = \tanh(x_t W_x + h_{t-1} W_h + b)$$
#
# where `W_x` has shape `(d_in, d_h)` and `W_h` has shape `(d_h, d_h)`. Vectors are rows here, which is convenient for batches.
#
# <details><summary>Hint</summary>
#
# Loop over `t`, take `X[:, t]`, collect the states in a list and finish with `torch.stack(states, dim=1)`.
#
# </details>

# %%
def rnn_forward(X, W_x, W_h, b):
    ### BEGIN SOLUTION
    h = torch.zeros(X.shape[0], W_h.shape[0])
    states = []
    for t in range(X.shape[1]):
        h = torch.tanh(X[:, t] @ W_x + h @ W_h + b)
        states.append(h)
    return torch.stack(states, dim=1)
    ### END SOLUTION

# %%
X = torch.randn(2, 5, 4)
W_x, W_h, b = torch.randn(4, 3), torch.randn(3, 3), torch.randn(3)
H = rnn_forward(X, W_x, W_h, b)
assert H.shape == (2, 5, 3), f"expected (2, 5, 3), got {tuple(H.shape)}"
ref = nn.RNN(4, 3, batch_first=True)
with torch.no_grad():
    ref.weight_ih_l0.copy_(W_x.T); ref.weight_hh_l0.copy_(W_h.T); ref.bias_ih_l0.copy_(b); ref.bias_hh_l0.zero_()
assert torch.allclose(H, ref(X)[0], atol=1e-5), "does not match nn.RNN"
assert torch.allclose(rnn_forward(X[:, :3], W_x, W_h, b), H[:, :3], atol=1e-6), "a state may depend only on inputs up to its own step"
print("✓ Exercise 1   matches nn.RNN")

# %% [markdown]
# ## Exercise 2 · How far does the signal reach?
#
# In an RNN with a single hidden unit and no tanh, the gradient that has travelled `k` steps back is multiplied by `w ** k`.
#
# Write `steps_until(w, fraction)`: the smallest whole number of steps `k` after which `abs(w) ** k` is at most `fraction`. Return `None` if that never happens.
#
# <details><summary>Hint</summary>
#
# Never happens when `abs(w) >= 1`. Otherwise solve $|w|^k = f$ with logarithms: $k = \log f / \log |w|$, rounded up. A plain loop is fine too.
#
# </details>

# %%
def steps_until(w, fraction):
    ### BEGIN SOLUTION
    if abs(w) >= 1:
        return None
    k, size = 0, 1.0
    while size > fraction:
        size *= abs(w)
        k += 1
    return k
    ### END SOLUTION

# %%
assert steps_until(0.5, 0.1) == 4, "0.5 ** 3 = 0.125 is still above 0.1, and 0.5 ** 4 = 0.0625 is below"
assert steps_until(1.0, 0.1) is None and steps_until(1.2, 0.5) is None, "a factor of 1 or more never shrinks the signal"
assert steps_until(-0.5, 0.1) == 4, "only the size of w matters"
print("✓ Exercise 2   steps until 1% is left:", {w: steps_until(w, 0.01) for w in (0.5, 0.9, 0.99)})

# %% [markdown]
# ## Exercise 3 · Clip the gradient
#
# Write `clip(grads, max_norm)`. `grads` is a list of tensors. Compute the length of **all of them together**, as if they were one long vector. If it is larger than `max_norm`, multiply every tensor by the same factor so that the total length becomes `max_norm`. Return the new list, and do not change the input.

# %%
def clip(grads, max_norm):
    ### BEGIN SOLUTION
    total = math.sqrt(sum((g ** 2).sum().item() for g in grads))
    factor = min(1.0, max_norm / total) if total > 0 else 1.0
    return [g * factor for g in grads]
    ### END SOLUTION

# %%
grads = [torch.tensor([3.0, 0.0]), torch.tensor([[4.0]])]
c = clip(grads, 1.0)
assert torch.allclose(c[0], torch.tensor([0.6, 0.0])) and torch.allclose(c[1], torch.tensor([[0.8]])), "the total length is 5, so everything should be divided by 5"
assert all(torch.equal(a, b) for a, b in zip(clip(grads, 10.0), grads)), "leave short gradients alone"
assert grads[0][0] == 3.0, "do not modify the tensors you were given"
assert torch.equal(clip([torch.zeros(2)], 1.0)[0], torch.zeros(2)), "a zero gradient must not lead to a division by zero"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · One LSTM step
#
# Write a step for row vectors in a batch. The matrix `W` has shape `(d_in + d_h, 4 * d_h)`, and `b` has shape `(4 * d_h,)`. The four blocks of the result are, in this order: **input gate, forget gate, candidate, output gate**. That is the order PyTorch uses. The `lstm_step` of the lesson notebook puts the forget gate first and lays out its matrix the other way round, so do not copy it: follow the order given here.
#
# <details><summary>Hint</summary>
#
# `z = torch.cat([x, h], dim=1) @ W + b`, then `i, f, g, o = z.chunk(4, dim=1)`. Gates get a sigmoid and the candidate gets a tanh.
#
# </details>

# %%
def lstm_step(x, h, c, W, b):
    ### BEGIN SOLUTION
    i, f, g, o = (torch.cat([x, h], dim=1) @ W + b).chunk(4, dim=1)
    c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
    h = torch.sigmoid(o) * torch.tanh(c)
    return h, c
    ### END SOLUTION

# %%
cell = nn.LSTMCell(4, 3)
W = torch.cat([cell.weight_ih, cell.weight_hh], dim=1).T.detach()
b = (cell.bias_ih + cell.bias_hh).detach()
x, h, c = torch.randn(5, 4), torch.randn(5, 3), torch.randn(5, 3)
h1, c1 = lstm_step(x, h, c, W, b)
h2, c2 = cell(x, (h, c))
assert torch.allclose(c1, c2, atol=1e-6), "the cell state differs from nn.LSTMCell: check the order of the blocks and which parts get a sigmoid"
assert torch.allclose(h1, h2, atol=1e-6), "the hidden state differs: it is the output gate times tanh of the NEW cell state"
print("✓ Exercise 4   matches nn.LSTMCell")

# %% [markdown]
# ## Exercise 5 · Program a memory by hand
#
# No training this time: choose the parameters yourself. Return `(W, b)` for your `lstm_step` with `d_in = 2` and `d_h = 1`, so that the cell does the following.
#
# - The input at each step is `[value, write]`, where `write` is 1 or 0.
# - When `write` is 1, the cell replaces its memory by (approximately) `tanh(value)`.
# - When `write` is 0, it keeps its memory and ignores `value`.
# - The output gate is always open.
#
# `W` has shape `(3, 4)`: the rows belong to value, write and the old hidden state; the columns to input gate, forget gate, candidate, output gate.
#
# <details><summary>Hint</summary>
#
# A gate is `sigmoid(20 * write - 10)`: about 1 when `write` is 1, and about 0 when it is 0. The forget gate must do the opposite. The candidate depends on `value` only, with weight 1.
#
# </details>

# %%
def memory_parameters():
    ### BEGIN SOLUTION
    W = torch.tensor([[0.0, 0.0, 1.0, 0.0],
                      [20.0, -20.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0, 0.0]])
    b = torch.tensor([-10.0, 10.0, 0.0, 10.0])
    return W, b
    ### END SOLUTION

# %%
W, b = memory_parameters()
assert W.shape == (3, 4) and b.shape == (4,), "W should be (3, 4) and b should be (4,)"
h, c = torch.zeros(1, 1), torch.zeros(1, 1)
trace = []
for value, write in [(0.5, 1), (2.0, 0), (-3.0, 0), (1.0, 0), (-0.8, 1), (0.3, 0), (2.5, 0)]:
    h, c = lstm_step(torch.tensor([[value, float(write)]]), h, c, W, b)
    trace.append(c.item())
want = [math.tanh(0.5)] * 4 + [math.tanh(-0.8)] * 3
assert all(abs(a - w) < 0.01 for a, w in zip(trace, want)), f"stored values {[round(v, 2) for v in trace]}, expected {[round(v, 2) for v in want]}"
print("✓ Exercise 5   memory over time:", [round(v, 2) for v in trace])

# %% [markdown]
# ## Exercise 6 · Additive attention
#
# Write Bahdanau's scoring for a batch. `s` has shape `(batch, d_s)` and `H` has shape `(batch, n, d_h)`. The parameters are `W` of shape `(d_s, d_a)`, `U` of shape `(d_h, d_a)` and `v` of shape `(d_a,)`.
#
# 1. scores: $e_j = \tanh(s W + h_j U) \cdot v$, of shape `(batch, n)`
# 2. weights: softmax over the input positions
# 3. context: the weighted average of the rows of `H`, of shape `(batch, d_h)`
#
# Return `(context, weights)`.
#
# <details><summary>Hint</summary>
#
# `(s @ W)[:, None]` has shape `(batch, 1, d_a)` and broadcasts against `H @ U`. For the context, `(weights[:, None] @ H).squeeze(1)`.
#
# </details>

# %%
def additive_attention(s, H, W, U, v):
    ### BEGIN SOLUTION
    scores = torch.tanh((s @ W)[:, None] + H @ U) @ v
    weights = torch.softmax(scores, dim=-1)
    return (weights[:, None] @ H).squeeze(1), weights
    ### END SOLUTION

# %%
s, H = torch.randn(2, 3), torch.randn(2, 5, 4)
W, U, v = torch.randn(3, 6), torch.randn(4, 6), torch.randn(6)
context, a = additive_attention(s, H, W, U, v)
assert context.shape == (2, 4) and a.shape == (2, 5), f"unexpected shapes {tuple(context.shape)}, {tuple(a.shape)}"
assert torch.allclose(a.sum(-1), torch.ones(2)), "the weights of each example should sum to 1"
e = torch.stack([torch.tanh(s[1] @ W + H[1, j] @ U) @ v for j in range(5)])
assert torch.allclose(a[1], torch.softmax(e, 0), atol=1e-6), "scores differ from the formula"
assert torch.allclose(context[1], sum(a[1, j] * H[1, j] for j in range(5)), atol=1e-6), "the context should be the weighted average of the encoder states"
flat, u = additive_attention(s, H, W, U, torch.zeros(6))
assert torch.allclose(u, torch.full((2, 5), 0.2)) and torch.allclose(flat, H.mean(1), atol=1e-6), "equal scores should give a plain average"
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Watch an alignment form
#
# A small model that must copy its input **shifted by one**: output `t` is input `t + 1`, and the last output is the first input. The encoder states and the decoder states are given to you: they are learned position vectors joined to the symbols, so that training takes seconds.
#
# Complete `forward` with your `additive_attention`, once per output step, and collect the weights into a tensor of shape `(batch, n, n)`. Then write `alignment_accuracy(weights)`: the share of output steps whose largest weight sits on the right input position.

# %%
n, K = 6, 8

class ShiftCopy(nn.Module):
    def __init__(self, d=12):
        super().__init__()
        self.sym = nn.Embedding(K, d)
        self.enc_pos = nn.Parameter(torch.randn(n, d) * 0.5)
        self.dec_state = nn.Parameter(torch.randn(n, d) * 0.5)
        self.W = nn.Parameter(torch.randn(d, 16) * 0.3)
        self.U = nn.Parameter(torch.randn(2 * d, 16) * 0.3)
        self.v = nn.Parameter(torch.randn(16) * 0.3)
        self.out = nn.Linear(2 * d, K)

    def forward(self, x):                                                        # x: (batch, n)
        H = torch.cat([self.sym(x), self.enc_pos.expand(len(x), -1, -1)], dim=-1)    # (batch, n, 2d)
        ### BEGIN SOLUTION
        logits, weights = [], []
        for t in range(n):
            s = self.dec_state[t].expand(len(x), -1)
            context, a = additive_attention(s, H, self.W, self.U, self.v)
            logits.append(self.out(context))
            weights.append(a)
        return torch.stack(logits, 1), torch.stack(weights, 1)
        ### END SOLUTION

def alignment_accuracy(weights):
    ### BEGIN SOLUTION
    right = (torch.arange(n) + 1) % n
    return (weights.argmax(-1) == right).float().mean().item()
    ### END SOLUTION

# %%
perfect = F.one_hot((torch.arange(n) + 1) % n, n).float()[None]
assert alignment_accuracy(perfect) == 1.0 and alignment_accuracy(torch.eye(n)[None]) == 0.0, "output t should look at input t + 1, and the last output at input 0"
torch.manual_seed(0)
model = ShiftCopy()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for step in range(201):
    x = torch.randint(0, K, (64, n))
    logits, w = model(x)
    loss = F.cross_entropy(logits.reshape(-1, K), x.roll(-1, dims=1).reshape(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        print(f"   step {step:3d}   loss {loss.item():.2f}   alignment {alignment_accuracy(w):.2f}")
assert w.shape == (64, n, n), "weights should have shape (batch, output steps, input positions)"
assert loss.item() < 0.1 and alignment_accuracy(w) > 0.95, "the model should learn the shift"
print("✓ Exercise 7")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** A friend trains a plain RNN on long documents. The loss falls smoothly, but the model never uses anything said more than a few sentences ago. The friend proposes gradient clipping. What do you say?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Clipping limits gradients that are too large. Here the problem is the opposite: the contributions from distant steps have shrunk to almost nothing, and clipping never makes anything larger. The remedy is an architecture with a more direct path, such as an LSTM with its cell state, or attention, which connects distant positions in one step.
# <!-- END SOLUTION -->
#
# **B.** With attention, the decoder can see every encoder state. Why did Bahdanau's encoder still read the sentence in both directions?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** In a network that reads only left to right, the state at position $j$ knows the words up to $j$ and nothing after. The meaning of a word can depend on what follows it. Joining the states of a left-to-right and a right-to-left reader gives each position a summary of the whole sentence, centered on that word, which is a better thing to attend to.
# <!-- END SOLUTION -->
#
# **C.** List what would have to change to use attention *inside* one sentence, with no recurrent network at all. What do you lose by dropping the recurrence?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Every word needs to play the role of the decoder state (the one who asks) and of the encoder states (the ones who are looked at), so both would be computed from the same word vectors. All positions could then be processed at the same time. What gets lost is order: the recurrence processed words one after another, and a weighted average does not care about sequence. Position information has to be added separately. You meet both points in weeks 17 and 19.
# <!-- END SOLUTION -->
