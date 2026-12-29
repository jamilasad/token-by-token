/* The forms of Python that the notebooks use. Drawn by TBT.renderPyRef on python.html.
   Each row: the form, what it means in one sentence, one example, and the week that teaches it.
   A form that a lesson newly explains gets a row here (tools/AUTHORING.md, "Taught before it is used"). */
window.PYREF = { groups: [
  { title: "Numbers and text", rows: [
    {"form": "a ** b", "means": "a to the power of b", "example": "2 ** 3  # 8", "week": "w01"},
    {"form": "a // b", "means": "whole division: how many times b fits into a", "example": "7 // 2  # 3", "week": "w01"},
    {"form": "a % b", "means": "the remainder: what is left over after whole division", "example": "7 % 2  # 1", "week": "w01"},
    {"form": "1e-3", "means": "a short way to write 0.001; the number after e moves the decimal point", "example": "1e-3 == 0.001  # True", "week": "w04"},
    {"form": "f\"{x:.2f}\"", "means": "puts x into the text, with two digits after the point", "example": "f\"loss {0.4567:.2f}\"  # 'loss 0.46'", "week": "w01"},
    {"form": "\" \".join(words)", "means": "glues a list of words into one text, with a space between them; the way back from split", "example": "\" \".join([\"the\", \"river\", \"bank\"])  # 'the river bank'", "week": "w01"}
  ] },
  { title: "Lists, dictionaries and sets", rows: [
    {"form": "items[-1]", "means": "the last item; -2 is the one before it", "example": "[\"the\", \"river\", \"bank\"][-1]  # 'bank'", "week": "w01"},
    {"form": "items[1:4]", "means": "a slice: the items at positions 1, 2 and 3; position 4 is left out", "example": "[10, 20, 30, 40, 50][1:4]  # [20, 30, 40]", "week": "w01"},
    {"form": "[0] * n", "means": "a list with n zeros", "example": "[0] * 4  # [0, 0, 0, 0]", "week": "w01"},
    {"form": "counts.get(key, 0)", "means": "the value of this key, or 0 if the key is missing", "example": "{\"the\": 2}.get(\"bank\", 0)  # 0", "week": "w01"},
    {"form": "counts.items()", "means": "all pairs of key and value, ready for a loop with two names", "example": "for word, n in {\"the\": 2, \"bank\": 1}.items(): print(word, n)", "week": "w01"},
    {"form": "set(items)", "means": "keeps each different item once, in no fixed order", "example": "len(set([\"the\", \"river\", \"the\"]))  # 2", "week": "w01"}
  ] },
  { title: "Loops and decisions", rows: [
    {"form": "for i, x in enumerate(items):", "means": "goes through the items and counts along from 0", "example": "for i, w in enumerate([\"the\", \"river\"]): print(i, w)", "week": "w01"},
    {"form": "for a, b in zip(xs, ys):", "means": "walks through two lists side by side, one pair at a time", "example": "for w, n in zip([\"the\", \"bank\"], [2, 1]): print(w, n)", "week": "w02"},
    {"form": "for name, (a, b) in pairs:", "means": "unpacks a pair that sits inside another pair", "example": "for name, (x, y) in [(\"river\", (3, 1))]: print(name, x, y)", "week": "w03"},
    {"form": "total += x", "means": "adds x to total and keeps the result under the same name", "example": "total = 5; total += 2  # total is 7", "week": "w01"},
    {"form": "while test:", "means": "repeats the block as long as the test is true", "example": "while n > 1: n = n // 2", "week": "w01"},
    {"form": "break, continue", "means": "break leaves the loop at once; continue jumps to the next round", "example": "if word == \".\": break", "week": "w01"},
    {"form": "elif test:", "means": "tried only when the tests above it were false", "example": "elif len(word) > 3: size = \"middle\"", "week": "w01"}
  ] },
  { title: "Functions and classes", rows: [
    {"form": "def f(x, n=5):", "means": "n has the default 5, so you may leave it out in a call", "example": "def cut(text, n=5): return text[:n]", "week": "w01"},
    {"form": "def f(x, limit=None):", "means": "an optional input; the function asks “if limit is None” to see whether you gave one", "example": "def cut(text, limit=None): return text if limit is None else text[:limit]", "week": "w01"},
    {"form": "lambda x: x + 1", "means": "a small function without a name, written in one line", "example": "sorted([3, -1, 2], key=lambda x: abs(x))  # [-1, 2, 3]", "week": "w02"},
    {"form": "f(*items)", "means": "one star in a call: hands over the items of a list as separate inputs", "example": "max(*[3, 7, 5])  # 7", "week": "w08"},
    {"form": "f(**settings)", "means": "two stars: hands over a dictionary as named inputs; in a def, collects named inputs into one", "example": "dict(**{\"lr\": 0.1, \"steps\": 200})  # {'lr': 0.1, 'steps': 200}", "week": "w11"},
    {"form": "def __init__(self, n):", "means": "runs when a new object is made; self is the object itself", "example": "def __init__(self, n): self.n = n", "week": "w01"},
    {"form": "class B(A):", "means": "B has everything that A has, plus the changes written below", "example": "class Net(nn.Module): pass", "week": "w01"},
    {"form": "with ...:", "means": "opens something for the lines of the block, and closes it by itself afterwards", "example": "with np.errstate(over=\"ignore\"): print(np.exp(1000.0))", "week": "w05"}
  ] },
  { title: "Shorter ways to write it", rows: [
    {"form": "x if test else y", "means": "a decision in one line: x when the test is true, else y", "example": "size = \"long\" if len(w) > 3 else \"short\"", "week": "w01"},
    {"form": "[f(x) for x in items if test]", "means": "builds a list in one line; the if part is optional", "example": "[len(w) for w in [\"the\", \"river\", \"bank\"] if w != \"the\"]  # [5, 4]", "week": "w01"},
    {"form": "{key: value for x in items}", "means": "builds a dictionary in one line, one pair in each round", "example": "{w: i for i, w in enumerate([\"the\", \"river\"])}  # {'the': 0, 'river': 1}", "week": "w01"},
    {"form": "{f(x) for x in items}", "means": "builds a set in one line, so each result is kept once", "example": "{len(w) for w in [\"the\", \"cat\"]}  # {3}", "week": "w01"},
    {"form": "sum(f(x) for x in items)", "means": "a loop inside a call: feeds the results to sum, join, any or all", "example": "sum(len(w) for w in [\"the\", \"river\"])  # 8", "week": "w01"},
    {"form": "a = 1; b = 2", "means": "two steps on one line; read them from left to right", "example": "opt.zero_grad(); loss.backward(); opt.step()", "week": "w10"}
  ] },
  { title: "NumPy and PyTorch", rows: [
    {"form": "x.sum(axis=0)", "means": "adds along axis 0, down the rows; PyTorch writes dim in place of axis", "example": "np.array([[1, 2], [3, 4]]).sum(axis=0)  # [4 6]", "week": "w02"},
    {"form": "(x > 1) & (x < 4)", "means": "true where both tests are true; | means at least one, ~ means not", "example": "x = np.arange(6); x[(x > 1) & (x < 4)]  # [2 3]", "week": "w02"},
    {"form": "x[:, None]", "means": "adds an axis of size 1, so that a row of numbers becomes a column", "example": "np.arange(3)[:, None].shape  # (3, 1)", "week": "w03"},
    {"form": "a @ b", "means": "the dot product of two vectors, or the matrix product of two tables", "example": "np.array([1, 2]) @ np.array([3, 4])  # 11", "week": "w03"},
    {"form": "torch.cat([a, b])", "means": "puts tables end to end along an axis they already have", "example": "torch.cat([torch.zeros(4), torch.zeros(4)]).shape  # torch.Size([8])", "week": "w10"},
    {"form": "torch.stack([a, b])", "means": "puts tables of the same shape on top of one another, on a new axis", "example": "torch.stack([torch.zeros(4), torch.zeros(4)]).shape  # torch.Size([2, 4])", "week": "w10"},
    {"form": "x.reshape(-1, 4)", "means": "same numbers in a new shape; -1 means: work out this size for me", "example": "torch.zeros(2, 3, 4).reshape(-1, 4).shape  # torch.Size([6, 4])", "week": "w10"},
    {"form": "x.flatten(0, 1)", "means": "joins axes 0 and 1 into one; without numbers it joins all axes", "example": "torch.zeros(2, 3, 4).flatten(0, 1).shape  # torch.Size([6, 4])", "week": "w10"},
    {"form": "p[torch.arange(n), y]", "means": "takes one item from each row: row 0 at y[0], row 1 at y[1], and so on", "example": "p[torch.arange(2), torch.tensor([1, 0])]  # p[0, 1] and p[1, 0]", "week": "w10"},
    {"form": "@torch.no_grad()", "means": "written above a def: PyTorch records nothing inside this function", "example": "@torch.no_grad()  # the next line is: def predict(x):", "week": "w10"}
  ] },
  { title: "Rare forms", rows: [
    {"form": "[a, *items]", "means": "a star inside a list: puts all items of the other list in this place", "example": "[1, *[2, 3]]  # [1, 2, 3]", "week": "w11"},
    {"form": "zip(*rows)", "means": "turns rows into columns: first all first items, then all second items", "example": "list(zip(*[(1, 2), (3, 4)]))  # [(1, 3), (2, 4)]", "week": "w12"},
    {"form": "defaultdict(list)", "means": "a dictionary that makes an empty list by itself when a key is new", "example": "groups = defaultdict(list); groups[\"w\"].append(\"water\")", "week": "w12"},
    {"form": "r\"[\\w']+\"", "means": "a search pattern: one or more letters, digits, underscores or apostrophes in a row", "example": "re.findall(r\"[\\w']+\", \"it's wet!\")  # [\"it's\", 'wet']", "week": "w13"},
    {"form": "a = d[key] = x", "means": "gives the same value two names at once", "example": "a = record[\"first\"] = 3", "week": "w20"},
    {"form": "@dataclass", "means": "written above a class: makes __init__ from lines with a name, a type and a default", "example": "n_layer: int = 12  # one line inside such a class", "week": "w24"},
    {"form": "def f(*parts):", "means": "one star in a def: collects any number of inputs under one name", "example": "def total(*parts): return sum(parts)", "week": "w36"},
    {"form": "{**old, \"day\": 12}", "means": "a copy of the dictionary old, with this one value changed or added", "example": "{**{\"day\": 5}, \"day\": 12}  # {'day': 12}", "week": "w49"}
  ] }
] };
