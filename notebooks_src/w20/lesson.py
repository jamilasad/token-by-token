# %% [markdown]
# # Week 20 · The Transformer block and full architecture
#
# You have attention (weeks 17 and 18) and positions (week 19). This notebook adds the remaining parts and assembles them, first into one block, then into a stack, then into the full encoder-decoder of 2017.
#
# **How to use it.** Predict, then run. For every cell that prints a parameter count, work the number out on paper first. By the end you should be able to count a transformer's parameters without a computer.
#
# **What we build**
#
# 1. Layer normalization by hand
# 2. The feed-forward network, and what attention cannot do without it
# 3. A pre-norm block, and what the residual stream does
# 4. A stack of blocks and a parameter count that matches a real model
# 5. Pre-norm against post-norm: activations and gradients by depth
# 6. The encoder-decoder, end to end

# %%
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=3, sci_mode=False)

# %% [markdown]
# ## 1. Layer normalization
#
# You met layer norm in week 11. In a transformer it is applied to **one token's vector at a time**: subtract the mean of its numbers, divide by their standard deviation, then apply a learned scale and shift. Other tokens and other sentences are not involved.
#
# By hand for $x = [2, 4, 6, 8]$: the mean is 5, the variance is $(9 + 1 + 1 + 9)/4 = 5$, the standard deviation is $\sqrt5 \approx 2.236$.

# %%
x = torch.tensor([2.0, 4.0, 6.0, 8.0])
by_hand = (x - 5) / math.sqrt(5)
print("by hand   :", by_hand)
print("PyTorch   :", F.layer_norm(x, (4,)))

# %%
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))
        self.shift = nn.Parameter(torch.zeros(d))
        self.eps = eps                                          # keeps us from dividing by zero

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)       # divide by d, not d - 1
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift

x = torch.randn(2, 5, 16) * 7 + 3                               # badly scaled input
norm = LayerNorm(16)
print("before: mean %.2f, std %.2f" % (x[0, 0].mean(), x[0, 0].std(unbiased=False)))
print("after : mean %.2f, std %.2f" % (norm(x)[0, 0].mean(), norm(x)[0, 0].std(unbiased=False)))
print("same as nn.LayerNorm:", torch.allclose(norm(x), nn.LayerNorm(16)(x), atol=1e-5))

# %% [markdown]
# ## 2. The feed-forward network
#
# After attention has moved information between tokens, each token's vector goes through a small MLP (week 9): expand to four times the width, apply a nonlinearity, project back.

# %%
class FeedForward(nn.Module):
    def __init__(self, d, expand=4):
        super().__init__()
        self.up = nn.Linear(d, expand * d)
        self.down = nn.Linear(expand * d, d)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))

ff = FeedForward(16)
x = torch.randn(2, 5, 16)
print("shape in and out:", tuple(x.shape), tuple(ff(x).shape))
alone = ff(x[:, 3:4])                                            # give it token 3 on its own
print("token 3 gets the same output with or without its neighbors:", torch.allclose(ff(x)[:, 3:4], alone, atol=1e-6))

# %% [markdown]
# The last line is what "position-wise" means. The same small network is applied to every token separately, so it moves no information between tokens. That is attention's job.
#
# ### What attention cannot do alone
#
# Once the weights are fixed, attention is a weighted sum of linear projections. For a sequence of one token the only weight is 1, and the layer is exactly linear. A linear layer cannot compute XOR ("one or the other, but not both"), which you saw in week 9. So give a model one token carrying two bits, and ask for their XOR.

# %%
class Attention(nn.Module):
    """Compact multi-head attention from week 18. Self-attention by default, cross-attention if context is given."""
    def __init__(self, d, h, causal=False):
        super().__init__()
        self.h, self.causal = h, causal
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, context=None):
        c = x if context is None else context
        def split(t):
            return t.view(t.shape[0], t.shape[1], self.h, -1).transpose(1, 2)
        z = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(c)), split(self.v(c)), is_causal=self.causal)
        return self.o(z.transpose(1, 2).reshape(x.shape))

bits = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])[:, None, :]      # 4 sequences of 1 token
xor = torch.tensor([0, 1, 1, 0])

def learn_xor(use_mlp):
    torch.manual_seed(1)
    parts = nn.ModuleDict(dict(inp=nn.Linear(2, 16), attn=Attention(16, 2), ff=FeedForward(16), out=nn.Linear(16, 2)))
    opt = torch.optim.Adam(parts.parameters(), lr=1e-2)
    for _ in range(300):
        x = parts["inp"](bits)
        x = x + parts["attn"](x)
        if use_mlp:
            x = x + parts["ff"](x)
        logits = parts["out"](x)[:, 0]
        loss = F.cross_entropy(logits, xor)
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item(), logits.argmax(-1).tolist()

for use_mlp in [False, True]:
    loss, answers = learn_xor(use_mlp)
    print(f"with feed-forward: {use_mlp!s:5}   loss {loss:.3f}   answers {answers}   (right: {xor.tolist()})")

# %% [markdown]
# Without the MLP the loss is stuck at $\ln 2 = 0.693$, the loss of a coin flip. With it, the problem is solved. Attention gathers, the MLP computes on what was gathered.
#
# ## 3. The block
#
# Now the whole block, in the pre-norm arrangement used by most models since GPT-2:
#
# ```
# x = x + attention(norm(x))
# x = x + feed_forward(norm(x))
# ```
#
# Read it as a **residual stream**: `x` flows straight through, and each sub-layer reads a normalized copy and adds its result back.

# %%
class Block(nn.Module):
    def __init__(self, d, h, causal=True, dropout=0.0):
        super().__init__()
        self.norm1, self.attn = LayerNorm(d), Attention(d, h, causal)
        self.norm2, self.ff = LayerNorm(d), FeedForward(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x

block = Block(d=16, h=4)
x = torch.randn(1, 5, 16)
print("block keeps the shape:", tuple(x.shape), "->", tuple(block(x).shape))

# %% [markdown]
# ### The stream is a running sum
#
# Because every step is an addition, the output is the input **plus** the contributions of all sub-layers. We can record each contribution and add them up ourselves.

# %%
torch.manual_seed(2)
blocks = nn.ModuleList([Block(16, 4) for _ in range(3)])
stream, contributions = x, {"embedding": x}
for i, b in enumerate(blocks):
    a = b.attn(b.norm1(stream)); stream = stream + a; contributions[f"block {i} attention"] = a
    m = b.ff(b.norm2(stream)); stream = stream + m; contributions[f"block {i} feed-forward"] = m

direct = x
for b in blocks:
    direct = b(direct)
print("sum of all contributions equals the output:", torch.allclose(sum(contributions.values()), direct, atol=1e-5))
for name, c in contributions.items():
    print(f"{name:22s} size for the last token: {c[0, -1].norm():.2f}")

# %% [markdown]
# This picture (one shared stream, many readers and writers) is how researchers think about transformers, and you will use it in the interpretability weeks.
#
# ## 4. A stack, and counting its parameters
#
# A GPT-style model is: token embedding plus position embedding, a stack of blocks, a final norm, and a linear layer to vocabulary scores. Here is the whole thing.

# %%
class TinyGPT(nn.Module):
    def __init__(self, vocab, d, layers, h, context):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(context, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(layers)])
        self.norm = LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))                           # (batch, n, vocab): one score per vocabulary entry

model = TinyGPT(vocab=100, d=64, layers=2, h=4, context=32)
print("logits:", tuple(model(torch.randint(0, 100, (3, 10))).shape))

# %% [markdown]
# Count by hand, for width $d$, vocabulary $V$, context $T$ and $L$ layers, with biases in the linear layers:
#
# | Part | Parameters |
# |---|---|
# | token embedding | $V d$ |
# | position embedding | $T d$ |
# | attention, per block | $4d^2 + 4d$ (four $d \times d$ matrices and their biases) |
# | feed-forward, per block | $8d^2 + 5d$ ($d \times 4d$ and back, biases $4d$ and $d$) |
# | two norms, per block | $4d$ (scale and shift, twice) |
# | final norm | $2d$ |
# | output layer | $V d$, or nothing extra if it shares the token embedding's matrix |

# %%
def count_parameters(vocab, d, layers, context, tied=False):
    parts = {
        "token embedding": vocab * d,
        "position embedding": context * d,
        "attention": layers * (4 * d * d + 4 * d),
        "feed-forward": layers * (8 * d * d + 5 * d),
        "norms": layers * 4 * d + 2 * d,
        "output layer": 0 if tied else vocab * d,
    }
    return parts, sum(parts.values())

parts, total = count_parameters(100, 64, 2, 32)
actual = sum(p.numel() for p in model.parameters())
print(f"formula {total:,}   model {actual:,}   equal: {total == actual}")

# %% [markdown]
# The formula never mentions the number of heads, as you know from week 18. Now use it on the published shape of the smallest GPT-2: vocabulary 50,257, width 768, 12 layers, context 1,024, with the output layer tied to the embedding.

# %%
parts, total = count_parameters(50257, 768, 12, 1024, tied=True)
for name, n in parts.items():
    print(f"{name:20s} {n:>12,}  {n / total:6.1%}  " + "#" * round(40 * n / total))
print(f"{'total':20s} {total:>12,}")

# %% [markdown]
# About 124 million, which is the size usually quoted for that model. Two thirds of each block sits in the feed-forward network ($8d^2$ against $4d^2$), which surprises most people the first time.
#
# ## 5. Pre-norm or post-norm?
#
# The 2017 paper put the norm **after** each addition: `x = norm(x + sublayer(x))`. Later models moved it inside the branch. Compare three stacks at initialization, 24 blocks deep: post-norm, pre-norm, and no norm at all. First, how large is a token's vector after each block?

# %%
class FlexBlock(nn.Module):
    def __init__(self, d, h, mode):
        super().__init__()
        self.mode, self.attn, self.ff = mode, Attention(d, h), FeedForward(d)
        self.n1, self.n2 = LayerNorm(d), LayerNorm(d)

    def forward(self, x):
        if self.mode == "pre":
            x = x + self.attn(self.n1(x))
            return x + self.ff(self.n2(x))
        if self.mode == "post":
            x = self.n1(x + self.attn(x))
            return self.n2(x + self.ff(x))
        x = x + self.attn(x)
        return x + self.ff(x)

def init_wide(module):
    """Every weight matrix drawn with standard deviation 1/sqrt(inputs), so a layer roughly keeps the scale of its input."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=1 / math.sqrt(module.in_features))
        nn.init.zeros_(module.bias)

def profile(mode, depth=24, d=64):
    torch.manual_seed(3)
    net = nn.ModuleList([FlexBlock(d, 4, mode) for _ in range(depth)])
    net.apply(init_wide)
    start = x = torch.randn(8, 16, d)
    size, similarity = [], []
    with torch.no_grad():
        for b in net:
            x = b(x)
            size.append(x.pow(2).mean().sqrt().item())
            similarity.append(F.cosine_similarity(x, start, dim=-1).mean().item())
    return size, similarity

fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
for mode, color, name in [("none", "#999999", "no norm"), ("post", "#B3261E", "post-norm"), ("pre", "#17694A", "pre-norm")]:
    size, similarity = profile(mode)
    axes[0].plot(range(1, 25), size, "o-", ms=3, color=color, label=name)
    if mode != "none":
        axes[1].plot(range(1, 25), similarity, "o-", ms=3, color=color, label=name)
    print(f"{name:10s} size after block 1: {size[0]:8.3g}   after block 24: {size[-1]:8.3g}   similarity to the input after block 24: {similarity[-1]:.2f}")
axes[0].set_yscale("log"); axes[0].set_xlabel("block"); axes[0].set_ylabel("typical size of an entry"); axes[0].set_title("Size of the activations"); axes[0].legend()
axes[1].set_xlabel("block"); axes[1].set_ylabel("cosine similarity"); axes[1].set_title("How much of the input is still in the stream"); axes[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# Three behaviors:
#
# - **No norm.** Each block's output is larger the larger its input, so the size multiplies from block to block and explodes.
# - **Post-norm.** The size is pinned to 1, because the last thing every block does is normalize. But look on the right: every one of those norms also shrinks what came before, and after a few blocks nothing of the original embedding is left in the stream. The direct path is broken 48 times.
# - **Pre-norm.** Each sub-layer sees a normalized input, so it adds a contribution of fixed size, and the stream grows slowly. The direct path from the embedding to the end is never touched, and part of it survives to the last block. The same holds for gradients on the way back.
#
# Post-norm models can be trained, as the original paper showed, but deep ones are touchier and usually rely on a careful learning-rate warm-up. Pre-norm needs one extra norm at the very end, because the stream leaves the last block unnormalized.
#
# ## 6. The encoder-decoder
#
# The original transformer was a translator with two stacks. An **encoder** block is self-attention (no mask) and a feed-forward network. A **decoder** block has three sub-layers: causal self-attention over the words written so far, cross-attention to the encoder's output, and a feed-forward network.

# %%
class EncoderDecoder(nn.Module):
    def __init__(self, vocab, d, h, layers, context):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(context, d)
        self.encoder = nn.ModuleList([Block(d, h, causal=False) for _ in range(layers)])
        self.decoder = nn.ModuleList([nn.ModuleDict(dict(
            n1=LayerNorm(d), self_attn=Attention(d, h, causal=True),
            n2=LayerNorm(d), cross=Attention(d, h),
            n3=LayerNorm(d), ff=FeedForward(d))) for _ in range(layers)])
        self.enc_norm, self.dec_norm = LayerNorm(d), LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def embed(self, ids):
        return self.tok(ids) + self.pos(torch.arange(ids.shape[1]))

    def encode(self, source):
        x = self.embed(source)
        for b in self.encoder:
            x = b(x)
        return self.enc_norm(x)

    def decode(self, target, memory):
        x = self.embed(target)
        for b in self.decoder:
            x = x + b["self_attn"](b["n1"](x))                  # look at the words written so far
            x = x + b["cross"](b["n2"](x), context=memory)      # look at the source sentence
            x = x + b["ff"](b["n3"](x))                         # think
        return self.head(self.dec_norm(x))

torch.manual_seed(0)
START, VOCAB, LENGTH = 10, 11, 6                                 # ten symbols and a start token
net = EncoderDecoder(VOCAB, d=48, h=4, layers=2, context=8)
source, target_in = torch.randint(0, 10, (3, 6)), torch.randint(0, 10, (3, 4))
memory = net.encode(source)
print("encoder output (memory):", tuple(memory.shape))
print("logits                 :", tuple(net.decode(target_in, memory).shape), "for a target of 4 tokens")

# %% [markdown]
# ### Train it on a toy translation
#
# "Translate" a sequence of digits into the same digits sorted in increasing order. During training the decoder is given the right answer shifted by one place: it starts with a start token and must predict the first digit, then sees the first digit and must predict the second, and so on. Feeding the correct previous tokens during training is called **teacher forcing**, and the causal mask is what keeps it honest.

# %%
opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
for step in range(301):
    source = torch.randint(0, 10, (64, LENGTH))
    target = source.sort(dim=1).values
    decoder_input = torch.cat([torch.full((64, 1), START), target[:, :-1]], dim=1)
    logits = net.decode(decoder_input, net.encode(source))
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f"step {step:3d}   loss {loss.item():.3f}")

# %% [markdown]
# Now without the answers: the encoder runs **once**, and the decoder runs once per output token, each time reading everything it has written so far.

# %%
@torch.no_grad()
def translate(source):
    memory = net.encode(source)
    written = torch.full((len(source), 1), START)
    for _ in range(LENGTH):
        next_token = net.decode(written, memory)[:, -1].argmax(-1, keepdim=True)
        written = torch.cat([written, next_token], dim=1)
    return written[:, 1:]

source = torch.randint(0, 10, (4, LENGTH))
for s, t in zip(source.tolist(), translate(source).tolist()):
    print(s, "->", t)
test = torch.randint(0, 10, (1000, LENGTH))
print("whole sequences right:", (translate(test) == test.sort(dim=1).values).all(dim=1).float().mean().item())

# %% [markdown]
# ### Counting the 2017 model
#
# The base model of the paper had $d = 512$, 6 encoder and 6 decoder layers and a feed-forward width of 2,048. With a shared vocabulary of about 37,000 entries used for both languages and for the output layer, no biases in attention, and fixed sinusoidal positions:

# %%
d, layers, vocab = 512, 6, 37000
attention, feed_forward, norm = 4 * d * d, 2 * d * (4 * d) + 4 * d + d, 2 * d
encoder = layers * (attention + feed_forward + 2 * norm)
decoder = layers * (2 * attention + feed_forward + 3 * norm)       # two attentions per decoder block
print(f"encoder {encoder:,}   decoder {decoder:,}   embeddings {vocab * d:,}   total {encoder + decoder + vocab * d:,}")

# %% [markdown]
# About 63 million, close to the 65 million the paper reports for its base model. Exact totals depend on the vocabulary size and on which layers have biases.
#
# ## Recap
#
# - A block is norm, attention, add, norm, feed-forward, add. Attention moves information between tokens; the feed-forward network computes on each token separately.
# - The stream is a running sum of contributions, and pre-norm keeps the direct path through it intact.
# - Per block, attention has about $4d^2$ parameters and the feed-forward network about $8d^2$.
# - Encoder: no mask. Decoder: causal mask. Encoder-decoder: both, joined by cross-attention.
#
# Next: the practice notebook. Then, in week 21, you train a decoder-only model of your own.
