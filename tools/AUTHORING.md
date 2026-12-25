# Authoring guide for Token by Token

How to write one week of the course so that it matches every other week. Read this whole file, then read the
reference week end to end before writing anything:

- `lessons/w17-self-attention.html` (the lesson page, including the script at the bottom)
- `notebooks_src/w17/lesson.py` and `notebooks_src/w17/practice.py`

## 1. What one week consists of

| File | What it is |
|---|---|
| `lessons/<slug>.html` | The lesson page: prose, at least three interactive figures, a five-question checkpoint |
| `notebooks_src/<id>/lesson.py` | Lesson notebook source: the page's ideas rebuilt in code, one small step per cell |
| `notebooks_src/<id>/practice.py` | Practice notebook source: exercises with check cells, hints and marked solutions |
| a few entries in your glossary file | `assets/js/glossary/<file>.js`, 5 to 10 terms per week |

`<id>` and `<slug>` come from `assets/js/curriculum.js` (for example id `w17`, slug `w17-self-attention`). That file
also gives each week's title, summary and `concepts` list. **Every concept listed for your week must be taught on the
page and used in the notebooks.** Read the summaries of the weeks before and after yours so that you build on what was
taught and do not repeat or pre-empt it.

Do not edit shared files: `assets/js/curriculum.js`, `viz.js`, `site.js`, `boot.js`, `nbview.js`, `assets/css/site.css`,
anything in `tools/`, or another author's lessons. If the toolkit lacks something, draw it yourself with the canvas
context inside your own page. If you find a real bug in a shared file, work around it and report it.

## 2. The reader

Someone motivated, starting from zero, working alone, about nine hours a week. They have done the earlier weeks and
nothing else. So:

- Define every technical term the first time it appears, in plain words, and mark it `<span class="term">like this</span>`.
- Never write "simply", "obviously", "just" or "it is easy to see". Never skip a step in a derivation.
- Intuition first, then a figure they can play with, then the math, then the code. In that order.
- Use one small running example per section with real numbers, and carry it through.
- When something from an earlier week is needed, name the week ("the dot product from week 3").
- Say what goes wrong without the idea. People remember fixes to problems they have felt.

## 3. Voice and style

- Plain, direct, second person, short sentences. Explain like a patient colleague at a whiteboard.
- American spelling (normalize, behavior, color, tokenizer).
- No hype words (powerful, revolutionary, magic, seamless, unlock, delve, dive in, game-changing), no emoji, no
  exclamation marks, no rhetorical "Let's…" openers on every paragraph, no em dashes: use commas, colons or full stops.
- Do not quote or closely paraphrase any book, video, course or paper. All prose, examples, figures and code are
  original. Cite ideas by name in the text ("the 2017 paper by Vaswani and colleagues") without links.
- **No external links in lesson pages or notebooks.** The "Go deeper" list is generated from `curriculum.js`.
- Keep facts honest. Do not invent statistics, benchmark scores, prices or quotations. Where a number is only an
  example, say so ("say a model costs 3 dollars per million tokens"). Avoid claims that date quickly; describe model
  names and product details generically unless the history itself is the point. If you are not sure a fact is right,
  leave it out.
- Length: 1,800 to 3,000 words of prose per lesson page.

## 4. The lesson page

Copy the skeleton from week 17. The parts that must be present (the checker looks for them):

```html
<body data-page="lesson" data-id="w17">
<main id="main">
<article class="lesson">
  <header class="lesson-head"><h1>…</h1><p class="lede">…</p></header>
  <section id="where"><h2>Where we are</h2> … <ul class="objectives"><li>…</li></ul></section>
  <section id="…"><h2>…</h2> … <figure class="viz" id="v-…"><div class="viz-stage"></div><figcaption>…</figcaption></figure> … </section>
  …
  <section id="confusions"><h2>Common confusions</h2> … </section>
  <section id="lenses"><h2>Two ways to look at this week</h2>
    <div class="lenses">
      <div class="callout research"><span class="callout-title">Research lens</span><p>…</p></div>
      <div class="callout industry"><span class="callout-title">Industry lens</span><p>…</p></div>
    </div></section>
  <section id="recap" class="recap"><h2>Recap</h2><ul>…</ul></section>
  <section id="checkpoint"><h2>Checkpoint</h2><p>…</p><div id="quiz"></div></section>
</article>
</main>
<script src="../assets/js/curriculum.js"></script>
<script src="../assets/js/viz.js"></script>
<script src="../assets/js/site.js"></script>
<script>(function () { 'use strict'; /* your figures and TBT.quiz(...) */ })();</script>
</body>
```

- Do **not** write the header bar, sidebar, eyebrow, week plan, notebook cards, "Go deeper" list or previous/next
  links. `site.js` adds them from `curriculum.js`.
- `<title>` is `Week N · Title · Token by Token`; add a one-sentence `<meta name="description">`.
- One `h1`. Every `section` has an `id` and starts with an `h2`. Use `h3` inside sections.
- 5 to 8 content sections between "Where we are" and "Common confusions".
- Objectives: 4 to 6 things the learner will be able to *do*, each starting with a verb.
- Common confusions: 4 to 6 specific misconceptions, each stated in quotes in bold and then corrected.
- Both lenses, every week: what a researcher takes from this, and what an engineer shipping a product takes from it.
- Recap: 4 to 6 single-sentence takeaways.
- Math: inline `\( … \)`, display `\[ … \]` (wrap display math in `<div class="math-block">`). **Never use `$`** on a
  lesson page. Inside a JavaScript string write backslashes twice (`'\\(d_k\\)'`).
- Code: `<pre><code class="language-python">…</code></pre>`, at most about 20 lines per block, escaped (`&lt;`, `&amp;`).
  The page shows the key lines; the notebook has the full program.
- Other components: `<div class="callout key|warn">` with a `<span class="callout-title">`, plain `<table>`,
  `<blockquote>`. Tables scroll on small screens automatically.

### Checkpoint

```js
TBT.quiz('#quiz', [
  { q: 'Question (HTML and \\( math \\) allowed)', options: ['A', 'B', 'C', 'D'], answer: 0, why: 'Why the right answer is right, and where on the page it was taught.' },
  …five questions…
]);
```

Questions test understanding, not recall of a phrase: ask for a shape, a number worked out, a prediction ("what
happens if…"), or the reason for a design choice. Wrong options should be the mistakes people really make. Vary the
position of the right answer.

## 5. Figures

Every lesson has **at least three** interactive figures, and most sections that introduce an idea have one. A figure
earns its place if the learner can change something and see a consequence they could not have read off a formula.
Aim for this mix:

1. **A step-through** (`steps` control) that walks an algorithm one operation at a time with real numbers.
2. **A sandbox** with sliders, toggles or dragging where the learner can push the idea until it breaks.
3. One more of either kind, or an animated process (`animate: true`) with play and pause.

Rules:

- **Every number shown is computed in your code from stated inputs.** Run the real algorithm in JavaScript (tiny
  models, tiny data, seeded random numbers with `VZ.rng`). If something is hand-placed or simplified, say so in the caption.
- The board is always dark; use only `VZ.colors`. Keep the color roles: blue = inputs and queries, amber = weights,
  keys and "look here", green = outputs, values and correct, rose = loss, gradients, errors and negative.
- Lay out from `s.w` and `s.h`. Give a taller `height` on narrow screens and stack panels when `s.w < 620`. It must
  be legible at 340 px wide: no text under 11 px, no labels running off the edge, nothing overlapping.
- Anything that can be done by dragging or hovering must also be possible with a control (slider, button, segmented
  choice), for keyboard and touch users.
- The `figcaption` starts with a bold title and then says what is shown and what to try, in two to four sentences.
  It is also the text alternative for screen readers, so it must make sense without the picture.
- Transitions should be short (about half a second) and show cause and effect. Looping animation needs `animate: true`
  so that it gets a pause button. Nothing flashes.
- In the prose after a figure, tell the learner one or two specific things to try and what they should notice.

### `VZ.stage(target, options)`

```js
var stage = VZ.stage('#v-id', {
  height: function (w) { return w < 620 ? 520 : 400; },   // or a number; default is about 0.56 * width
  state: { lr: 0.1 },                                      // your own variables; controls add theirs by key
  animate: false,                                          // true: time runs, a Play/Pause button is added
  drag: false,                                             // true if the learner drags on the canvas (stops page scroll there)
  controls: [
    { type: 'slider', key: 'lr', label: 'Learning rate', min: 0.01, max: 1, step: 0.01, value: 0.1, fmt: function (v) { return v.toFixed(2); } },
    { type: 'toggle', key: 'momentum', label: 'Momentum', value: false },
    { type: 'select', key: 'surface', label: 'Surface', options: [['bowl', 'Bowl'], ['ravine', 'Ravine']] },
    { type: 'seg',    key: 'mode', label: 'Mode', options: [['a', 'First'], ['b', 'Second']] },      // segmented buttons
    { type: 'text',   key: 'text', label: 'Your text', value: 'hello', maxLength: 60 },
    { type: 'button', label: 'Reset', onClick: function (st, stage) { st.x = 0; } },
    { type: 'steps',  key: 'step', captions: ['What step 1 shows.', 'What step 2 shows.'] }           // Back / Next + caption line
  ],
  init: function (st, stage) {},                           // once, before the first draw
  onChange: function (key, value, st, stage) {},           // after any control changes: recompute derived data here
  tick: function (s, st, stage) {},                        // every frame while playing: advance a simulation by s.dt
  onPointer: function (type, p, s, st, stage) {},          // type: 'down' | 'move' | 'up' | 'leave'; p = {x, y} in canvas units
  draw: function (ctx, s, st, stage) {}                    // paint the whole board; called whenever something changed
});
```

`s` (the frame): `s.w`, `s.h` size in CSS pixels; `s.t` seconds of play time; `s.dt` seconds since last frame while
playing (0 when paused); `s.rdt` real seconds since last frame; `s.stepT` seconds since the step last changed (99 when
the reader prefers reduced motion, so `VZ.prog(s.stepT, …)` is already 1); `s.pointer` `{x, y, down, inside}`;
`s.reduced`; `s.prevStep`.

`stage`: `stage.set({key: value})` (updates controls too), `stage.redraw()`, `stage.kick(seconds)` (keep repainting
for a short transition), `stage.play()`, `stage.pause()`, `stage.goStep(i)`, `stage.caption(text)`, `stage.cursor('pointer')`.

`draw` must paint from state every time and must not assume how often it is called. A figure that is not
animating is painted once and then only when something changes, so a value eased with `VZ.follow` must start at its
final value on the first paint (pass `null` as the current value and it snaps). Keep simulations in `tick` or in
control handlers, not in `draw`. Keep `draw` cheap (under a few milliseconds): precompute in `init` / `onChange`.

### Helpers (all on `VZ`)

Math: `clamp(v,a,b)`, `lerp(a,b,t)`, `map(v,a,b,c,d)`, `ease(t)`, `easeOut(t)`, `prog(stepT, dur, delay)` → eased 0..1,
`follow(cur, target, s, rate)` → smooth approach, `range(n)`, `linspace(a,b,n)`, `sum`, `mean`, `max`, `min`, `argmax`,
`dot`, `norm`, `cosine`, `add`, `sub`, `scale(vec,k)`, `zeros(r,c)`, `transpose`, `matmul`, `matvec`, `softmax(arr, temp)`,
`sigmoid`, `rng(seed)` → `r()`, `r.normal()`, `r.int(n)`, `r.pick(arr)`, `sample(probs, u)`, `fmt(v, digits)`, `inRect(p, rect)`.

Color: `VZ.colors` = `bg, panel, grid, axis, ink, dim, faint, blue, amber, green, rose, violet, teal, orange, white`;
`VZ.series` (array for multiple lines); `mix(a,b,t)`, `alpha(color, a)`, `seq(v01, color)`, `div(v)` for −1..1
(rose, panel, blue), `on(fill)` → readable text color on that fill.

Drawing (first argument is always `ctx`):

- `text(ctx, str, x, y, {size, color, align, base, weight, mono, alpha, rotate})` (baseline defaults to middle), `measure(ctx, str, opts)`, `wrap(ctx, str, x, y, maxW, opts)` → height used
- `line(ctx, x1,y1,x2,y2, {color,width,dash,alpha})`, `arrow(…same…, head)`, `arc(ctx, x1,y1,x2,y2, {bend, head, …})` curved link
- `circle(ctx, x,y,r, {fill,stroke,width,alpha})`, `rrect(ctx, x,y,w,h,radius, {fill,stroke,width,dash,alpha})`, `poly(ctx, [[x,y],…], {fill,stroke})`
- `label(ctx, str, x, y, {color, fill, align, size})` text on a small plate; `legend(ctx, [{label,color}], x, y)`
- `plot(ctx, box, {xmin,xmax,ymin,ymax,xlabel,ylabel,xticks,yticks,xfmt,yfmt,grid,bare})` draws axes and returns `P` with `P.X(v)`, `P.Y(v)`, `P.invX(px)`, `P.invY(py)`, `P.inside(p)` and the inner rect `P.x,y,w,h`
- `curve(ctx, P, xs, ys, {color,width,dash,upTo,fill})`, `fn(ctx, P, f, {…})`, `dots(ctx, P, xs, ys, {color (string or fn(i)), r})`
- `heatmap(ctx, M, box, {scale:'seq'|'div', color, min, max, rowLabels, colLabels, labelW, values, fmt, hiRow, hiCol, hi:{r,c}, square})` → `{rect(r,c), cellAt(p)}`
- `bars(ctx, values, box, {labels, max, color (string or fn(i)), hi, vertical, labelW, fmt, values})` → `{rects, at(p)}`
- `chips(ctx, labels, x, y, {size, h, maxW, align, fill (string or fn(i)), stroke, hi, mono, alpha, dry})` token boxes, wraps lines → array of rects with `.height`, `.width`, `.at(p)`
- `vec(ctx, values, x, y, {cell, gap, vertical, scale, values, label, seq})` a vector as a strip of colored cells → rect
- `net(ctx, [3,4,2], box, {weight(l,i,j), act(l,i), labels, r})` layered network → node positions `pos[l][i]`

`box` and rects are `{x, y, w, h}`. For anything else, use the 2-D canvas API directly.

## 6. Notebooks

Sources are plain Python in "percent" format. `# %% [markdown]` starts a text cell (each line begins with `# `),
`# %%` starts a code cell. `tools/build_notebooks.py` turns them into `.ipynb` files, **runs** them and embeds the outputs.

Hard constraints (the build fails otherwise):

- Python 3.9 compatible. Libraries: the standard library, `numpy`, `matplotlib`, `torch` (2.x) only. Nothing else is
  installed: no pandas, scikit-learn, transformers, tiktoken, requests. Weeks 1 to 9 use no PyTorch.
- No network, no downloads, no files read from disk. Data is written inline or generated in code. A notebook must
  work as a single downloaded file.
- No `%` or `!` magics, no `input()`, no `display()`. Use `print` and matplotlib (`plt.show()`); the last expression
  of a cell is shown as in Jupyter.
- Each notebook runs in **under 60 seconds on a laptop CPU** (aim for under 20). Use tiny models and tiny data, and
  say in the text how the real thing differs in scale. Set seeds so that outputs are reproducible.
- When a topic needs something that cannot be run here (a large pretrained model, a paid API, a GPU cluster), build a
  small faithful stand-in that runs (a tiny model you pretrain in the notebook, a deterministic mock of a model API,
  a simulator), and end with a markdown-only section "On your own machine" that shows, in a fenced code block that is
  not executed, how the same step looks with the real tool. Keep that block generic and correct.

### `lesson.py`

- First cell is markdown: `# Week N · Title`, what the notebook builds, and how to use it (predict, then run).
- Alternate short markdown and short code cells. One idea per cell. Print shapes and intermediate values. Plot
  whenever a picture is clearer than numbers (label axes, give titles).
- Follow the order of the lesson page and reuse its running example and numbers, so page and notebook reinforce
  each other. Then go one step further than the page: a small experiment, or training something tiny to watch the
  idea work.
- Tell the learner what to notice in each output. End with a recap and a pointer to the practice notebook.
- 20 to 40 cells.

### `practice.py`

- First cell is markdown: `# Week N · Practice: topic` and the same "how it works" note as week 17.
- 5 to 7 exercises that rise in difficulty, from "write this function" to a small open task. Each has: a markdown
  cell stating the task precisely, a code cell with the part to write wrapped in solution markers, and a check cell
  of `assert`s with helpful messages that ends by printing `✓ Exercise n`.

  ```python
  def softmax(s):
      ### BEGIN SOLUTION
      e = np.exp(s - s.max(axis=-1, keepdims=True))
      return e / e.sum(axis=-1, keepdims=True)
      ### END SOLUTION
  ```

  The build removes what is between the markers for `practice.ipynb` and keeps it for `solutions.ipynb`. Your source
  file must run top to bottom with the solutions in place: that is what proves them. Never hard-code an expected
  number you have not produced by running the code.
- Hints go in `<details><summary>Hint</summary>` blocks in the markdown (blank line after the opening tag and before
  the closing one).
- Finish with "Think it through": two or three questions answered in prose, with the answers wrapped in
  `<!-- BEGIN SOLUTION -->` … `<!-- END SOLUTION -->` inside the markdown cell.
- Markdown subset that the in-browser reader supports: headings, paragraphs, bold, italic, inline code, fenced
  code, lists, tables, block quotes, `<details>`, and math with `$…$` and `$$…$$`.

## 7. Glossary

Append to your glossary file (create it if it is missing):

```js
(window.GLOSSARY = window.GLOSSARY || []).push(
  { term: 'Attention weight', def: 'A number between 0 and 1 saying how much one token draws on another; the weights for one token sum to 1.', week: 'w17' },
  …
);
```

One plain sentence per definition, written for someone who has not read the lesson.

## 8. Check your work

Run these from the course folder and fix everything they report before you say a week is done:

```bash
python3 tools/build_notebooks.py w17
python3 tools/check_pages.py lessons/w17-self-attention.html
```

The first runs both notebooks and fails on any error or timeout. The second opens the page in headless Chrome and:

- runs every figure at seven board widths (338, 420, 578, 620, 640, 700 and 900 px) with real fonts, drives every
  control, pointer path and a few seconds of animation at each, and reports script errors;
- reports any figure text that leaves the board or is drawn under 11 px (`layout:` errors). Most of these appear in
  the wide layout at its narrowest, so use the stacked layout until the wide one really fits;
- reports TeX errors (including those in quiz explanations), broken links, missing sections and thin prose.

Both tools queue behind other runs, so a call may wait a little.

The checker cannot see text that overlaps other text or shapes. For a last look, serve the folder
(`python3 -m http.server`) and open `tools/qa.html`: it loads every lesson in a real browser at desktop, tablet and
phone widths and reports errors, slow figures and sideways scrolling. Then look at each figure yourself at about
340, 650 and 900 px wide, and reread the prose once as the learner: is any term used before it is defined?
