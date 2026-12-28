# %% [markdown]
# # Week 38 · Practice: retrieval-augmented generation
#
# Seven exercises. In each one you write a piece of a RAG pipeline yourself, and in the last one you find a fault in somebody else's.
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
import re
from collections import Counter

import numpy as np

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

# A small invented collection: notes from a community garden.
DOCS = {
    "water": "Water the beds before nine in the morning. The tap by the shed is turned off from November to March.",
    "compost": "Put kitchen scraps in the green bin. Cooked food and meat do not belong in the compost. The compost is turned every two weeks.",
    "tools": "Tools are stored in the shed. The code for the lock is changed every month. Clean each tool before you put it back.",
    "plots": "A plot costs 30 crowns a year. A plot that is not used for eight weeks goes to the next person on the waiting list.",
    "bees": "The beehives stand behind the orchard. Keep three meters away from the hives. Call Ada if you see a swarm.",
    "harvest": "The shared harvest is on the first Saturday of each month. Bring a basket. Fruit from the orchard is shared equally.",
}
IDS = list(DOCS)

# %% [markdown]
# ## Exercise 1 · Chunks with overlap
#
# Write `chunk_words(text, size, overlap)`. Return a list of strings of at most `size` words. Each chunk begins `size - overlap` words after the previous one. Stop as soon as a chunk reaches the end of the text, so that the last chunk is never only a repeat of words already covered.
#
# Raise a `ValueError` if `overlap >= size`, because the window would never move forward.
#
# <details><summary>Hint</summary>
#
# Keep a `start` index. Append `words[start:start + size]`, then return if `start + size >= len(words)`, otherwise add `size - overlap` to `start`.
#
# </details>

# %%
def chunk_words(text, size, overlap=0):
    ### BEGIN SOLUTION
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words, start, out = text.split(), 0, []
    while True:
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            return out
        start += size - overlap
    ### END SOLUTION

# %%
letters = "a b c d e f g h i j"
assert chunk_words(letters, 4) == ["a b c d", "e f g h", "i j"], "without overlap the chunks should tile the text"
assert chunk_words(letters, 4, 2) == ["a b c d", "c d e f", "e f g h", "g h i j"], "with overlap 2, each chunk repeats the last 2 words; stop once the end is reached"
assert chunk_words("one two", 5) == ["one two"], "a short text is a single chunk"
try:
    chunk_words(letters, 3, 3)
    raise SystemExit("overlap >= size should raise ValueError")
except ValueError:
    pass
print("✓ Exercise 1")

# %% [markdown]
# ## Exercise 2 · Inverse document frequency
#
# Write `idf(term, token_lists)`, where `token_lists` is a list of tokenized documents:
#
# $$\text{idf}(t)=\ln\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)$$
#
# $N$ is the number of documents and $n_t$ is the number of documents that contain the term **at least once**. The `idf` in the lesson notebook takes other arguments. Here the second argument is a list of tokenized documents.

# %%
def idf(term, token_lists):
    ### BEGIN SOLUTION
    N = len(token_lists)
    n = sum(term in doc for doc in token_lists)
    return math.log(1 + (N - n + 0.5) / (n + 0.5))
    ### END SOLUTION

# %%
toks = [tokenize(DOCS[i]) for i in IDS]
twelve = [["pier"]] + [["ferry"]] * 6 + [["other"]] * 5
assert math.isclose(idf("pier", twelve), 2.1595, abs_tol=1e-3), "a word in 1 of 12 documents should have idf of about 2.16, as on the lesson page"
assert math.isclose(idf("ferry", twelve), 0.6931, abs_tol=1e-3), "a word in 6 of 12 documents should have idf of about 0.69"
assert idf("the", [["the", "the", "the"], ["cat"]]) == idf("cat", [["the", "the", "the"], ["cat"]]), "count documents, not occurrences"
assert idf("swarm", toks) > idf("the", toks) > 0, "rare words should be worth more than common ones"
print("✓ Exercise 2")

# %% [markdown]
# ## Exercise 3 · BM25
#
# Write `bm25_scores(query, token_lists, k1, b)`. Return a NumPy array with one score per document:
#
# $$\text{score}(q,d)=\sum_{t\in q}\text{idf}(t)\cdot\frac{f\,(k_1+1)}{f+k_1\left(1-b+b\,|d|/L\right)}$$
#
# Count each distinct query word once. $f$ is the number of times $t$ occurs in the document, $|d|$ is the document's length in tokens and $L$ is the average length. The BM25 functions of the lesson take other arguments. Here `query` is one string, so split it with `tokenize`.

# %%
def bm25_scores(query, token_lists, k1=1.5, b=0.75):
    ### BEGIN SOLUTION
    L = sum(len(d) for d in token_lists) / len(token_lists)
    scores = np.zeros(len(token_lists))
    for t in set(tokenize(query)):
        w = idf(t, token_lists)
        for i, d in enumerate(token_lists):
            f = d.count(t)
            scores[i] += w * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / L))
    return scores
    ### END SOLUTION

# %%
s = bm25_scores("where is the compost bin", toks)
assert s.shape == (6,), "return one score per document"
assert IDS[int(s.argmax())] == "compost", "the compost page should win"
assert np.allclose(bm25_scores("tractor", toks), 0), "a word in no document contributes nothing"
same = [["x"] + ["a"] * 9, ["x"] * 10]                              # equal lengths, so the length term is 1
one, ten = bm25_scores("x", same, b=0.75) / idf("x", same)
assert math.isclose(one, 1.0) and math.isclose(ten, 25 / 11.5), "with k1 = 1.5: one occurrence gives a factor of 1, ten give about 2.17"
length = bm25_scores("x", [["x", "a"], ["x"] + ["a"] * 30, ["b"]])
assert length[0] > length[1], "the same match should be worth less in a longer document"
flat = bm25_scores("x", [["x", "a"], ["x"] + ["a"] * 30, ["b"]], b=0)
assert math.isclose(flat[0], flat[1]), "b = 0 should switch the length penalty off"
print("✓ Exercise 3")

# %% [markdown]
# ## Exercise 4 · Reciprocal rank fusion
#
# Write `rrf(rankings, k)`. `rankings` is a list of ranked lists of ids, best first. Return a list of `(id, points)` pairs sorted from most to fewest points. An id at position $r$ (starting at **1**) earns $1/(k+r)$ from each list that contains it. Break ties alphabetically. The `rrf` in the lesson notebook returns only the ids. Here, return each id with its points.

# %%
def rrf(rankings, k=60):
    ### BEGIN SOLUTION
    points = Counter()
    for ranked in rankings:
        for r, doc in enumerate(ranked, start=1):
            points[doc] += 1 / (k + r)
    return sorted(points.items(), key=lambda p: (-p[1], p[0]))
    ### END SOLUTION

# %%
keyword = ["groups", "weather", "lost", "refunds", "luggage"]          # two example lists from two searches
vector = ["refunds", "changes", "weather", "luggage", "leave"]
fused = rrf([keyword, vector])
assert [d for d, _ in fused][:3] == ["refunds", "weather", "luggage"], "with k = 60, documents found by both lists should lead"
assert math.isclose(fused[0][1], 1 / 64 + 1 / 61), "refunds is 4th and 1st: ranks start at 1, not 0"
assert [d for d, _ in rrf([keyword, vector], k=0)][:2] == ["refunds", "groups"], "with k = 0 a single first place counts for much more"
print("✓ Exercise 4  ", [(d, round(p, 4)) for d, p in fused])

# %% [markdown]
# ## Exercise 5 · Assemble a cited context
#
# Write `assemble(passages, budget)`. `passages` is a ranked list of `(doc_id, text)`. Go through them in order:
#
# - skip a passage whose text is already included;
# - stop at the first passage that would push the total number of words over `budget`;
# - otherwise add it.
#
# Return `(context, labels)`: `context` is a string in which each passage appears as `[S1] text`, one per line, numbered in order, and `labels` is a dictionary from `"S1"` to the document id. Labels do not count toward the budget. The `assemble` in the lesson notebook has other inputs and another result. Here, skip a text only if it is exactly the same.

# %%
def assemble(passages, budget):
    ### BEGIN SOLUTION
    lines, labels, seen, used = [], {}, set(), 0
    for doc_id, text in passages:
        if text in seen:
            continue
        n = len(text.split())
        if used + n > budget:
            break
        used += n
        seen.add(text)
        name = f"S{len(labels) + 1}"
        labels[name] = doc_id
        lines.append(f"[{name}] {text}")
    return "\n".join(lines), labels
    ### END SOLUTION

# %%
ranked = [("a", "one two three"), ("a", "one two three"), ("b", "four five"), ("c", "six seven eight nine"), ("d", "ten")]
context, labels = assemble(ranked, budget=7)
assert labels == {"S1": "a", "S2": "b"}, f"the duplicate is skipped and the 4-word passage does not fit, got {labels}"
assert context == "[S1] one two three\n[S2] four five", "one labeled passage per line"
assert assemble(ranked, budget=2) == ("", {}), "if the first passage does not fit, the context is empty"
assert len(assemble(ranked, budget=100)[1]) == 4, "with a large budget only the duplicate is dropped"
print("✓ Exercise 5")

# %% [markdown]
# ## Exercise 6 · Recall, precision and citations
#
# Three small measuring tools.
#
# - `recall_at_k(ranked, relevant, k)`: the share of the relevant ids that appear in the first `k` results.
# - `precision_at_k(ranked, relevant, k)`: the share of the first `k` results that are relevant. Divide by `k`.
# - `bad_citations(answer, labels)`: a sorted list of the cited labels (such as `"S7"`) that do not exist in `labels`.
#
# <details><summary>Hint</summary>
#
# `re.findall(r"\[(S\d+)\]", answer)` returns every label cited in the answer.
#
# </details>

# %%
def recall_at_k(ranked, relevant, k):
    ### BEGIN SOLUTION
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)
    ### END SOLUTION

def precision_at_k(ranked, relevant, k):
    ### BEGIN SOLUTION
    return len(set(ranked[:k]) & set(relevant)) / k
    ### END SOLUTION

def bad_citations(answer, labels):
    ### BEGIN SOLUTION
    return sorted(set(re.findall(r"\[(S\d+)\]", answer)) - set(labels))
    ### END SOLUTION

# %%
ranked = ["p", "q", "r", "s", "t"]
assert recall_at_k(ranked, {"r", "z"}, 5) == 0.5 and precision_at_k(ranked, {"r", "z"}, 5) == 0.2, "the worked example from the lesson: recall 1/2, precision 1/5"
assert recall_at_k(ranked, {"r", "z"}, 2) == 0.0, "only the first k results count"
assert precision_at_k(ranked, {"p"}, 1) == 1.0
assert bad_citations("Free [S1]. Open daily [S7][S2]. Again [S7].", {"S1": "a", "S2": "b"}) == ["S7"], "report each unknown label once"
assert bad_citations("No citations at all.", {"S1": "a"}) == []
print("✓ Exercise 6")

# %% [markdown]
# ## Exercise 7 · Give every wrong answer an address
#
# A colleague hands you the logs of a RAG system. Each record has the `gold` text that the answer must contain, the `retrieved` passages, the `context` passages that survived assembly, and the final `answer`.
#
# Write `diagnose(record)` and return one of these strings:
#
# - `"ok"`: the answer contains the gold text;
# - `"retrieval"`: no retrieved passage contains it;
# - `"assembly"`: it was retrieved but is not in the context;
# - `"generation"`: it was in the context and the answer does not contain it.
#
# Then say what you would repair first in this system.

# %%
LOGS = [
    {"gold": "30 crowns", "retrieved": ["A plot costs 30 crowns a year."], "context": ["A plot costs 30 crowns a year."], "answer": "It costs 30 crowns a year [S1]."},
    {"gold": "three meters", "retrieved": ["The beehives stand behind the orchard."], "context": ["The beehives stand behind the orchard."], "answer": "I could not find this."},
    {"gold": "first Saturday", "retrieved": ["Bring a basket.", "The harvest is on the first Saturday."], "context": ["Bring a basket."], "answer": "Bring a basket [S1]."},
    {"gold": "two weeks", "retrieved": ["The compost is turned every two weeks."], "context": ["The compost is turned every two weeks."], "answer": "It is turned every month."},
    {"gold": "every month", "retrieved": ["Tools are stored in the shed.", "Clean each tool.", "The lock code is changed every month."], "context": ["Tools are stored in the shed.", "Clean each tool."], "answer": "I could not find this."},
    {"gold": "before nine", "retrieved": ["The tap is by the shed.", "Water the beds before nine."], "context": ["The tap is by the shed."], "answer": "Use the tap by the shed [S1]."},
]

def diagnose(record):
    ### BEGIN SOLUTION
    gold = record["gold"]
    if gold in record["answer"]:
        return "ok"
    if not any(gold in p for p in record["retrieved"]):
        return "retrieval"
    if not any(gold in p for p in record["context"]):
        return "assembly"
    return "generation"
    ### END SOLUTION

# %%
report = [diagnose(r) for r in LOGS]
assert report[:4] == ["ok", "retrieval", "assembly", "generation"], f"check the order of your tests, got {report[:4]}"
assert Counter(report)["assembly"] == 3, "three answers were found and then dropped before the prompt"
print("✓ Exercise 7  ", dict(Counter(report)))
print("Most losses are in assembly: raise the budget, or rerank so that the best passage comes first.")

# %% [markdown]
# ## Think it through
#
# No code. Write two or three sentences for each, then compare with the solutions notebook.
#
# **A.** Users search your parts catalog for codes such as `BX-4471`. A colleague proposes to replace keyword search with vectors, "because vectors understand meaning". What do you expect to happen?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** Searches for exact codes will probably get worse. Two codes that differ in one digit look nearly alike to an embedding model, while BM25 treats the exact code as a rare and therefore valuable word. Keep keyword search and add vectors next to it, fused by rank, then measure both kinds of query separately.
# <!-- END SOLUTION -->
#
# **B.** Your groundedness score is 0.98 and customers still complain about wrong answers. Name two explanations that fit both facts.
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The documents may be wrong or out of date, so that faithful answers repeat the error. Or the retrieved passage may be about something else (another product, another year), so that the answer is supported by its source and does not address the question asked. Correctness against reference answers would reveal both, and answer relevance the second.
# <!-- END SOLUTION -->
#
# **C.** Why can hypothetical-document retrieval tolerate an imaginary answer with wrong facts in it?
#
# <!-- BEGIN SOLUTION -->
# **Answer.** The imaginary answer is used only as a search key. A wrong number changes the meaning of the passage very little compared with its topic and wording, so the nearest real passages are still about the right subject. The final answer is written from those real passages, and the imaginary one is discarded. It can still mislead if the invented text drifts to another topic.
# <!-- END SOLUTION -->
