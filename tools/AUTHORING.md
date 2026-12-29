# Authoring guide for Token by Token

How to write one week of the course so that it matches every other week. Read this whole file, then read the
reference week end to end before writing anything:

- `lessons/w17-self-attention.html` (the lesson page, including the script at the bottom)
- `notebooks_src/w17/lesson.py` and `notebooks_src/w17/practice.py`

**Version 2.** Lessons are being moved to a new format, described in section 9. Its reference is week 7:
`lessons/w07-neuron.html`, `notebooks_src/w07/lesson.py` and `notebooks_src/w07/practice.py`. A new or reworked
lesson follows section 9. Where sections 2 to 6 disagree with section 9, section 9 wins.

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
- Length: 1,800 to 3,000 words of prose per lesson page. (Version 2 has no word target: see section 9.)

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

**The control bar arranges itself.** Write the controls in the order that makes sense to read; the toolkit sorts
them into three groups, always in this order:

1. the step buttons (Next, Back, Replay, Reset, the step count, the key hints);
2. everything else that is clicked: Pause, action buttons, choices (`seg`, `select`), switches (`toggle`);
3. the knobs that are dragged or typed (`slider`, `text`), as an even grid below the buttons.

The grid takes as many columns as fit the board with a comfortable track, and it never leaves one knob alone on a
line: three knobs stand three across or stacked, never two and one. Labels, tracks and values line up down every
column. Labels up to about 100 px sit beside the track; longer ones sit above it. A single knob may share the
buttons' line. So:

- Keep a knob's label short (`w₁`, `Slope w`, `Learning rate`), and say the rest in the narration or the caption.
- Give `fmt` a fixed number of decimals, so the value does not change width while the knob is dragged.
- When knobs belong together in a shape, say so. `knobCols: 2` on the stage caps the columns (a 2 by 2 matrix
  stays two rows of two; `knobCols: 3` keeps three row knobs above three column knobs). `row: true` on a slider
  gives that knob a line of its own (a learning rate above four pay-out knobs).
- Do not reach into the bar from lesson code to move or restyle a control.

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
- `listing(ctx, box, lines, {head, pc, last, marks, size, rowH})` a code listing on the board: `pc` is the line that
  runs next (amber frame), `last` the line that just ran (green), `marks: {5: 'mistake'}` paints a line rose and
  writes the word (`'fixed'` is green) → `{h, rowY(i)}`
- build-up: `lin(stepT, dur, delay)` straight 0..1 progress, `token(ctx, x1,y1,x2,y2, p, text, color)` a value
  travels on a small plate, `pulse(ctx, x1,y1,x2,y2, p, color)` a dot runs along a link, `drawIn(ctx, P, p, fn)`
  what `fn` draws inside `P` appears from left to right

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
- 20 to 40 cells. (Version 2 has no cell limit: see section 9.)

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

## 9. Version 2 lesson format

Week 7 is the reference. The format comes from a learner's review of the first version. Their main points: the page
was plain, the language was hard on a first read, formulas arrived before pictures, and the figures did not say what
to do. Each rule below answers one of those points.

### The ten rules

1. **Write for a first skim by a non-native reader.** At most 20 words per sentence, one idea per sentence, at most
   three sentences per paragraph. No idioms. Say a symbol in words before you use it ("the gap, written e").
2. **One story, shown at the top.** After "Before you start", a short plan (`ol.storymap`) lists the stops of the
   week. Every numbered section opens with a "Why now" line that ties it to the section before. Never change
   subject without that bridge.
3. **Every section has the same shape:** why now, then a picture or simulator, then a few points, then the formula,
   then one line to keep, then one question. The formula is the summary of what the learner just saw. It never
   comes first.
4. **Show the problem before the math.** Each problem and each dataset gets a picture: first as things (emails in an
   inbox), then as dots on a chart. Each idea that has a shape gets its own picture (`figure.scene`, inline SVG).
5. **Build each formula from a failure.** Try the simplest idea, show with numbers why it fails, then repair it.
   (Add the gaps: they cancel. Drop the signs: better. Square them: big misses now cost more.) For a derivative,
   nudge a number and watch the result first; write the rule afterwards. Every symbol in a formula must already
   have appeared in a picture.
6. **Simulators are guided, and nothing just appears.** A simulator has a title, a step rail, one line of
   narration per step and Next, Back and Reset. The narration says what to look at and why. A control appears
   only at the step that introduces it, and that step says what the control does. Every number, point and curve
   is seen being made (see "Build-up" below). The last step is "Your turn", and it sets a task with an answer the
   reader can find ("drag the dot to the place where the slope is 0"), not only "try the sliders".
7. **Points and color instead of dense text.** Use `ul.points` for parallel facts and `ol.walk` for steps in order.
   Mark at most one phrase per paragraph with `<mark>`. Color always means the same thing, in text, formulas and
   boards: input blue, weight amber, bias violet, output green, error rose, truth teal.
8. **Earlier ideas are one click away.** "Before you start" is a flow of the earlier ideas the lesson needs. Each
   opens a one-minute recap in a side panel, so the reader keeps their place. Every mention of an earlier week in
   the text is a recap link, not a plain reference.
9. **Check after each idea.** One `TBT.check` question follows each main simulator. It asks for a number or a
   prediction, never for a phrase from the page.
10. **Code is read one line at a time.** Before a code block, a simulator or a table says what each line does with
    real values. In notebooks, code to read and code that only draws are in separate, labeled cells.

### Page pieces

```html
<article class="lesson v2">
  <section id="before"><h2>Before you start</h2> <p>…</p> <ol id="prereq"></ol></section>
  <section id="where"><h2>The plan for this week</h2>
    <ol class="storymap scene"><li><svg class="pic" viewBox="0 0 120 64" aria-hidden="true">…</svg>
        <strong>Meet the neuron</strong><span>Inputs, weights, a bias, one output.</span></li> …</ol>
    <ul class="objectives">…</ul></section>
  <section id="neuron" class="step" data-min="15"><h2>Meet the neuron</h2>
    <p class="why"><b>Why now</b> …</p>
    <ul class="points"><li class="x">…</li><li class="w">…</li></ul>
    <figure class="viz" id="v-neuron"><div class="viz-stage"></div><figcaption>…</figcaption></figure>
    <ol class="walk"><li><b>Name the pieces.</b> …</li> …</ol>
    <p class="keep"><b>Keep this</b> …</p>
    <div id="c1"></div>
  </section>
  …
</article>
<script src="../assets/js/curriculum.js"></script>
<script src="../assets/js/viz.js"></script>
<script src="../assets/js/site.js"></script>
<script src="../assets/js/recaps.js"></script>
```

- `section.step` is numbered automatically. `data-min` is your honest estimate of the minutes it takes.
- Role words in text: `<span class="k k-x">input</span>` with `k-x k-w k-b k-o k-e k-t`. In TeX: `\kx{x}`, `\kw{w}`,
  `\kb{b}`, `\ko{\hat{y}}`, `\ke{e}`, `\kt{y}`. List items take the same letters as classes (`<li class="w">`).
  Orange, the second class of a pair, is `k-n`, `\kn{…}` and `<li class="n">`. In a narration, a role word is
  `<em class="m-x">` (`m-x m-w m-b m-o m-e m-t m-n`); plain `<b>` is amber and marks the action, plain `<em>` is
  green, `<u>` is rose. A lesson whose own colour key gives amber or green to a thing puts class `say-plain` on
  its `article`: the stressed words of its narrations are then bold without a colour, and only role words have
  one.
  A name of code in a narration, a question or a reason may be `<code>`: on a board it takes the board's
  colours.
- Pictures that do not move: `<figure class="scene">` with an inline SVG and a `figcaption`; put several side by
  side in `<div class="scenes">`. Draw them with the shared shapes (see "Layout and pictures" below), never with
  colors written into the SVG, so that both themes work.
- "Common confusions", the two lenses, the recap and the checkpoint stay. The recap becomes "the page to keep": one
  table that puts the week's formulas side by side, then the takeaways.
- A confusion is corrected with numbers or a small picture, not with a second sentence that only says "no".
- `TBT.check('#c1', { q, options, answer, why })` adds a "Check yourself" box. Vary the position of the answer.
- `TBT.turn('#t1', { q, answer })` adds a "Your turn" box: a task with its answer hidden. See "Decide first" below.
- `TBT.prereqs('#prereq', ['weighted-sum', 'slope', …])` draws the flow. `<a data-recap="slope" href="w04-calculus.html#slope">`
  opens a recap from the text; the `href` is the fallback without scripts.
- **Recaps.** A recap has three points, one small figure (`testWidths: [300, 380]`) and the section it links to,
  and it fits on one small screen. Each week owns one file, `assets/js/recaps/w04.js`, with the recaps of its
  own ideas. The id of a recap is the week id, a hyphen and the number of the idea in that week's `concepts`
  list in `assets/js/curriculum.js`: `w04-4` is "the chain rule". A lesson loads the files of the weeks it links
  to, after `recaps.js`: `<script src="../assets/js/recaps/w04.js"></script>`. While a recap is not written yet,
  its stop in the flow shows the name of the idea and opens that lesson, and a text link follows its `href`; so
  link to the idea you need even if its recap is missing. The page test accepts such a link when its id names
  an idea of the course map and its `href` opens that week's lesson; it reports a misspelt id or a wrong `href`. `assets/js/recaps.js` holds the five older recaps that
  week 7 uses (`weighted-sum`, `slope`, `chain`, `surprise`, `descent`) and is the model for an entry.

### Layout and pictures

The look is called Studio (`design/system.md` has the reasons; the rules are in part 2 of `assets/css/site.css`).

- **One column.** Every block in a section (text, points, formula, table, picture, simulator, question) starts and
  ends on the same two edges. The reader picks how far apart they are with the width button in the header:
  narrow 45 rem, medium 58 rem (the default) or wide 72 rem; body text is 18, 19 or 20 px to match. Never give a
  block its own `width` or `max-width`, and never write `style="margin…"`. If something needs more room, make it
  scroll inside its own box. A board must read well from 338 px to 1152 px wide; the page test draws it at both.
- **One rhythm.** The space between two blocks depends only on what they are: text 1.15 rem, a box (points, walk,
  why, keep) 1.4 rem, a figure (simulator, picture, formula, table, code, question) 1.9 rem, a sub-heading
  2.75 rem. The stylesheet does this; do not add empty paragraphs or `<br>` to make space.
- **Panels.** The list of weeks is a drawer behind the "Weeks" button. The outline ("On this page") is a panel on
  the right edge that the reader can hide. Both are built by `site.js`; a lesson writes neither. The outline shows
  the section numbers, so keep `h2` titles short (they wrap after about 22 characters). At its foot the outline
  gathers the "Keep this" lines the reader has reached, under a fold with a count ("Keep this, 3 of 8"). So a
  "Keep this" line must make sense alone, out of its section: no "this" or "as above" that points at the text
  before it. Write one or two in a section.
- **Still pictures are cards on dotted paper**, built from a few shared shapes, so that every picture looks like
  part of the same set as the "Before you start" flow:
  - `class="dot fx"` a point with a light ring (`fx fw fb fo fe ft` are the six roles; `fn` is orange, the "no"
    class of a two-class picture; teal `ft` is "yes"). Wrap a group of points in `<g class="soft">` for a soft shadow.
  - `class="card"` a white plate; `class="zone-t"`, `zone-n`, `zone-b` a tinted region.
  - `class="border"` the thick ink line of a decision border; `class="axis"` an axis; `class="guide"` a thin dashed line.
  - a label: `<rect class="chip" rx="13" …/>` with `<text class="chip-t">` on it; `class="tt"` and `tn` are teal
    and orange words; `class="dim"` is a quiet axis name.
  - Text is at least 13 units in a small picture (viewBox about 220 wide) and 16 units in a wide one (about 440
    wide), so that it stays near 14 px on a phone. A wide picture is at most 16.5 rem high on screen.
- **The week plan** (`ol.storymap scene`) has four stops at most, each with a small picture
  (`<svg class="pic" viewBox="0 0 120 64">`, drawn with the same shapes) above its title.
- **Code lines are at most 84 characters** in a lesson and 88 in a notebook. Longer lines make the block scroll
  sideways. Break a long call after a comma.

### Movement

A lesson page moves a little, and a lesson writes nothing for it: `site.js` ("movement") adds the classes and the
end of `assets/css/site.css` holds the animations.

- **What moves.** A block below the window eases in the first time it comes into view; in a list of points,
  steps, stops or pictures the items follow one another. A display formula assembles from its pieces. In a
  simulator the new words slide in when the step changes, and the Next button asks for a press once. A right
  answer pops and throws a few dots in the teaching colours; a wrong one shakes.
- **The rules.** Movement shows order or answers an action; nothing moves for decoration while the reader reads.
  A block moves once and is still within 0.6 s. Only what can be clicked lifts under the pointer.
- **When it is off.** With "reduce motion" switched on in the system, in self-test mode (`?selftest=1`, so the
  page test is not affected) and when printing, nothing moves and nothing is hidden.
- **For a new component.** A direct child of a lesson `section` eases in without any work. If its items should
  follow one another, add its selector to `GROUP` in `motion()`. Do not add an animation of your own to a
  lesson; if a figure needs to show how a result is made, that belongs in its simulator (see "Build-up").
- **Checking it.** `python3 design/tools/motion_check.py lessons/wNN-name.html` scrolls the page as a reader
  would and fails if any block is still hidden afterwards. It needs a browser that really draws: the page test
  (`check_pages.py`) uses Chrome's virtual time, in which nothing ever comes into view, so it cannot see this.

### Guided simulators

```js
VZ.stage('#v-neuron', {
  title: 'Inside one neuron',                       // shows the header "Simulator · Inside one neuron"
  controls: [
    { type: 'steps', steps: [                       // the guide: one entry per step
      { say: 'A neuron is a small machine. Press <b>Next</b>.', set: { w1: 2, w2: 1 } },
      { say: function (st) { return 'Now z is <em>' + z(st) + '</em>.'; } },          // narration may read the state
      { say: '<b>Your turn.</b> Move the sliders. Try both weights at 0.' }
    ] },                                            // add play: 1800 for a Play button (milliseconds per step)
    { type: 'slider', key: 'w1', label: 'w₁', min: -3, max: 3, step: 0.5, value: 2, from: 2 },   // hidden before step index 2
    { type: 'seg', key: 'act', label: 'Activation', options: [['none', 'None'], ['sig', 'Squash']], at: [1, 2] }
  ],
  watch: function (st) { return [['w₁', '2.0', 'w'], ['z', '9.0'], ['output', '9.0', 'o']]; },   // the strip under the board
  reset: function (st, stage) {},                   // extra work for the Reset button, if state holds arrays or objects
  draw: function (ctx, s, st) { /* draw only what step st.step has reached */ }
});
```

- `set` puts controls in a known state when the step is entered, so Back and Reset always show the same thing.
- Each step changes one thing on the board. If a step needs two sentences to say what changed, split it.
- Write the narration last, with the board in front of you: every number it names must be on the board.
- Narration takes HTML: `<b>` for the action, `<em>` for the value to look at. Keys n, b and r work when the
  simulator has focus.
- A simulator with one step and no guide is still allowed for a small sandbox, but it needs a `title`, and the
  caption must say what each control does.
- Keys n, b and r go to the simulator under the pointer, else to the one the reader used last while it is on
  screen. You do nothing for this; do not bind other single letters.
- **On a phone the order is picture, values, step buttons, words.** When the board is under 620 px wide, the
  step buttons (Next, Back, Replay, Reset) sit right under the picture and its strip of values, and the rail and
  the narration come under the buttons. The other buttons and the knobs follow. So Next never moves when the
  words get longer, and no room is kept empty. On a wide board the words stay above the picture. So never write
  "above" or "below" for the picture in a narration: write "the chart", "the table", "the rose sticks".
  Two cases differ, and the toolkit handles both. **At a step that waits,** the question and its options stand
  directly under the picture, then the values and the buttons: the place the question is about and the options
  are in view together. **A simulator that is run by its own buttons** (one step, "Next line") has those buttons
  under the picture and its values, where Next would stand; the words follow, and Reset comes last.
- **The first step is played when the board comes into view.** If step 1 has `dur`, its build-up runs once when
  most of the board is on screen and nobody has used the simulator yet. Before that, and with reduced motion,
  the board shows the finished picture. Do not write your own script for this.
- Keep the narrations of one simulator about the same length, and split a step that needs many sentences: on a
  phone a long narration pushes the knobs far down.
- **A board is drawn twice: wide and narrow.** `draw` gets the board's width in `s.w`. Under 620 px, stack the
  panels of the board one under the other and give `height` as a function (`height: function (w) { return w <
  620 ? 520 : 380; }`). Keep the narrow board under about 560 px high, so that the picture and the step buttons
  fit one phone screen. Text on a board is never under 11 px.
- A step may wait for a choice (`ask`), a simulator may have several runs (`runs`), and a control may be shown
  only at some moments (`when`). See "Decide first" below.

### Build-up: nothing just appears

A learner asked where each number came from. The answer is to show it being made. Week 7's "The loss is a bowl"
is the reference.

- **A value is computed in view.** Show the recipe once in full, slowly: the gaps grow one by one, each becomes a
  square, the squares are added in a line of arithmetic on the board, the mean appears, and that number travels
  to the chart and lands as a point. Do the second case a little faster. Then run the rest fast ("41 values of
  w") so that the reader sees the many results trace the curve. Never show a finished curve first.
- **A change is a movement.** When a step changes a knob, the line turns or slides there and every number that
  depends on it follows. When a step adds a part, the part fades or draws in. Use `s.stepT` (seconds since the
  step began) with `VZ.prog(t, dur, delay)`; give the step `dur: seconds`, which keeps the frames running and
  shows the Replay button. With reduced motion `s.stepT` is 99, so the last frame must be the complete picture.
- **What is held still is said and marked.** If a simulator freezes a knob to keep the picture simple, the first
  step says so, the board marks that knob in every step ("b = 0.9, held still"), and the watch strip repeats it.
  A later simulator releases it, and the text between the two says that this is what happens.
- **A marked point gets a pointer.** When the narration names a point ("the lowest point"), an arrow or a label
  on the board points at it.
- **A slope is measured, not announced.** Draw the tangent, then the small triangle (so far across, so far up or
  down), and let the narration divide one by the other.
- **The last step has a task, and the task can be done.** Let the reader drag the thing itself (the dot on the
  curve, the ball in either picture), with a slider as the second way. Then make the answer findable: arrows
  that show which way to go and never vanish before the goal, a pull that drops the dot into the answer when it
  is close, and a button that takes one step for the reader ("One step downhill"). Say so when they have found it.
- **A slope line touches its curve at the point.** Draw it as a short stroke through the point, the same length
  everywhere. Never cut off heights to fit the picture: scale the picture to its highest value, or the point and
  its slope line are drawn at different heights and look detached (this happened at the corners of the 3D bowl).
- **Two kinds of things differ in color and in shape.** Spam is a teal envelope with a warning mark, normal is
  a plain orange envelope; the rows are labelled on the board ("spam = 1", "normal = 0"). Never show two classes
  as the same dot.
- The watch strip must show the animated value, not the final one: compute "the value on the board now" in one
  function and use it in both `draw` and `watch(st, s)`.
- The helpers `VZ.lin`, `VZ.token`, `VZ.pulse` and `VZ.drawIn` carry a value on a plate, run a pulse along an
  arrow and draw a line from left to right (week 7 has its own copies of them, from before they were shared).

### Decide first

These pieces come from the owner's Data Structures course (`design/delivery-strategy.md` has the study). They
make the learner decide before being told, and let a mistake run. Week 7 was the trial: see its sections "How
wrong is a line?" and "Let the neuron learn". The owner accepted the trial on 2026-12-28: every lesson uses
them. The same study proposed splitting a week into sittings of about an hour. The owner decided against that:
a lesson stays one page, and its length stays as it is.

**A "Your turn" box** is a task with its answer hidden behind the button "Show the answer".

```js
TBT.turn('#t1', {
  q: '<p>Here is a flat line at 6.6 seconds. Its five gaps are +3.6, +1.6, +0.6, −1.4 and −4.4. ' +
     '<strong>Add them. What score does this line get?</strong></p>',
  answer: '<p><strong>0.</strong> A perfect score for a useless line. Plus and minus cancelled.</p>'
});
```

- Put `<div id="t1"></div>` **before** the simulator or the text that gives the answer, never after it.
- The task takes about a minute and has one answer: a sum, a number, a direction, yes or no. Give every number
  it needs. Write the question itself in bold.
- If the task uses a word the page has not used yet, define the word in the box. If it is about a shape, put a
  small picture in `q` (a `figure.scene`; week 7 draws its picture from the data, in the script).
- The answer starts with the result in bold. Then it says why, in one or two sentences. Then it says what
  comes next ("The simulator shows two repairs.").
- `q` and `answer` take HTML and `\\( math \\)`. `note` replaces the line beside the button ("Decide first.
  Then look.").
- It is not a second "Check yourself". In a "Your turn" box the learner produces the answer, with no options to
  choose from, before the idea is taught. A "Check yourself" question comes after the idea, with options.
- Three to five boxes in a lesson are enough.

**A step that waits** is a step of a guided simulator that asks a question. Next is off until the learner
chooses.

```js
{ set: { mode: 'ab' }, dur: 1.4,
  say: 'Line A misses one message by 4. Line B misses four messages by 1 each. Without signs both score 4. ' +
       'Now we square each gap. <b>Which line gets the larger score?</b>',
  ask: { options: ['A', 'B', 'The same'], answer: 0, dur: 1.8,
         why: '<b>A.</b> Line A scores <em>16</em> and line B scores 4. One big miss now costs more than four small ones.' } }
```

- The learner chooses once. Then, right or wrong, the right option gets a tick, a wrong choice gets a cross, the
  narration becomes `why`, and Next works. Nobody is stuck at a question.
- `why` takes the place of the question on the board. So it must make sense alone: start with the right answer
  in bold, give the numbers, then the reason. It may be a function `(st, pick)`.
- `st.pick` is `null` before the choice and the number of the chosen option after it. `draw` shows the outcome
  only when `st.pick != null`. At the choice `s.stepT` starts again from 0, so the outcome is seen being made;
  `ask.dur` keeps the frames running, as `dur` does for the step. `ask.set` changes controls at the choice, as
  `set` does when the step is entered (week 7: the line moves to the best line only after the choice).
- The board must not show the answer before the choice. A watch strip keeps the same chips before and after:
  write `?` for a value that is not known yet, so the strip keeps its height.
- Ask for a prediction that the board answers at once. Give two to four options. A wrong option is a mistake
  people really make ("The same").
- Not the first step and not the last one. One or two such steps in a simulator.
- Keys n, b and r still work. At a step that waits, n moves the focus to the options. A jump on the rail stops
  at the first question without an answer. Back keeps the answers; Reset forgets them.

**Runs, and a run with a mistake.** A simulator may be played in several ways. The first run is the procedure
as written. Another run has one mistake in it, and the learner watches where it leads.

```js
VZ.stage('#v-code', {
  runs: [['ok', 'The loop as written'], ['plus', 'Plus in place of minus', 'broken'],
         ['big', 'A learning rate five times larger', 'broken']],
  reset: init,                                          // starts the chosen run again; it reads st.run
  controls: [ …,
    { type: 'button', label: 'Show the fix ▸', primary: true,
      when: function (st) { return st.over && !st.fixed; }, onClick: function (st) { st.fixed = true; } } ],
  draw: function (ctx, s, st) { /* reads st.run */ }
});
```

- `runs` puts a row of buttons under the header. `st.run` holds the id of the chosen run. Choosing a run starts
  the simulator again, as Reset does, and Reset keeps the run. A third item marks a run with a mistake: its
  button carries a rose dot.
- **A run with a mistake is computed, never drawn.** It is the same code as the first run with one sign or one
  number changed (week 7: `RUNS` holds the sign and the learning rate, and one function `line` runs all three).
- Change one thing in a run. Mark the changed lines in rose on the board, with the word "mistake".
- **Ask for a prediction first.** Put a "Your turn" box before each run with a mistake. Its answer may start the
  run: `<a class="btn" href="#v-code" data-run="plus">Watch it in the simulator</a>`.
- Stop the run when the failure is plain, after a few steps (week 7: three steps, four losses on the chart).
- **The last step puts the fix back on the board.** Show the repaired lines in green with the word "fixed", and
  the result of the repaired version beside the wrong one, as numbers ("2.56 after one step, not 18.39"). The
  narration says in one sentence what went wrong. No learner may leave with the wrong version in mind.
- **Tie a run to a picture the learner already has.** Week 7's button "Show it on the bowl" draws the steps of
  each run on the floor of the bowl from an earlier section, seen from above. Use a picture that is true for
  every knob that moves: the loop moves w and b, so it uses the floor of the two-knob bowl, not the one-knob
  curve, where the path would be false.
- `when: function (st)` on a control shows it only while the function returns true. Use it for a button that
  belongs to one run, or to the end of a run. (`from` and `at` are for step numbers.) A control with both is
  shown only when both agree: from its step on, and while `when` returns true.
- **Runs of different length.** `steps` may be one list for each run, keyed by the ids of `runs`:
  `{ type: 'steps', steps: { ok: [...nine steps], one: [...four steps] } }`. The rail, the count and Next follow
  the list of the run on the board. Use it when a run with a mistake is shorter than the first run, or when a
  step that waits asks something else in each run. A run that has no list of its own uses the first list.
- A run adds reading time. Raise the `data-min` of the section.

Before you say such a section is done: play every run to its end, answer each question wrong once and read
whether the reason still makes sense, and open the page 375 px wide.

### Phones

Every page must work on a phone 320 to 430 px wide: no sideways scrolling, nothing cut off, every button
reachable with a thumb. The shell and the toolkit do most of it (the panels, the order inside a simulator, the
knob grid, tables and code that scroll inside their own box). A lesson has three duties:

- Draw every board for a narrow width as well (see "A board is drawn twice" above).
- Give a wide table, a long formula or a code block no fixed width. They scroll inside their own box.
- **A long formula goes on in the next line** on a phone (under 640 px). It breaks after a relation or an
  operator of the top level (`=`, `+`, `-`). Put a part that must stay together in braces, `{a = b + c}`, and
  write `\allowbreak` where a break is welcome but no operator stands: two formulas side by side are
  `{…} \qquad\allowbreak\qquad {…}`. Look at every display formula at 375 px.
- **Code in a table** breaks only at a space, a hyphen or a `<wbr>` you put in (after a dot, a bracket, an
  underscore). It never breaks inside a name. A table with code has at most three columns; if it still does not
  fit, put the code above its explanation in one cell.
- **Text to read that stands in a code block** (a prompt, the answer of a model) is `<pre class="wrap">`: it
  wraps, and nobody scrolls sideways. On a phone the Copy button has its own band above the code.
- **Code on a board** (`mono: true`) is drawn sign by sign: `==`, `>=` and `**` stay two signs. Do not switch
  this off or on in a lesson.
- **The table of "the page to keep" fits a phone.** `python3 design/tools/tables.py <lesson>` lists the tables
  that hide something at 375 px. The phone audit does not report them, because a table may scroll inside its
  own box, and a learner does not see that a column is hidden. Three ways to make a table fit: put a third
  column as a second line into the second cell; give a table with formulas the class `fit` (on a phone its
  formulas may go on in the next line, and its type is one step smaller); join two long entries of one row
  into one cell (`colspan="2"`). A table of numbers with many columns may scroll: it fades at the side where
  more of it waits.
- Keep a number and its unit together: `12&nbsp;GB`, `61&nbsp;%`.
- **Walk every step at 375 px,** not only the first: the audit below sees each simulator at its first step.
- Check it:

  ```bash
  python3 design/tools/phone_audit.py lessons/w17-self-attention.html
  ```

  It loads the page 375 and 320 px wide and fails on a page that scrolls sideways, a part that sticks out, a
  simulator whose step buttons take two lines or whose bar overflows, and text under 12 px. Then look at each
  simulator at 375 px yourself: the audit cannot read what is drawn on a board.

- **When several sessions work at once, start every check through the queue:**
  `python3 design/tools/one.py python3 design/tools/phone_audit.py lessons/w17-self-attention.html`. It lets two
  heavy jobs run on the computer and makes the others wait. Use it for every tool that starts a browser and for
  notebook builds.

- Find texts on a board that lie on each other or leave the picture (needs the Python package `playwright`):

  ```bash
  python3 design/tools/overlap.py w17-self-attention 320
  ```

  It goes through every run, step, choice and slider of every simulator and prints each place once. Run it at
  320 px, where nearly all findings are; a lesson is fine when every simulator says "ok". On a busy computer it takes some
  minutes for a lesson, and `phone_audit.py` and `motion_check.py` take `--slow` to wait three times as long.

- Take pictures of chosen steps, wide or narrow, side by side in one sheet:

  ```bash
  python3 design/tools/look.py lessons/w17-self-attention.html --w 375 --out <scratch folder>/w17-phone.jpg \
      "v-pull|g5" "v-pull|g5,a" "v-qkv|last" "v-scale|r:nodiv,c:Finish this round"
  ```

  Each place is `figure id|presses|height`: `gN` goes to step N (steps that wait are answered rightly on the
  way), `a` answers the waiting step wrongly, `A` rightly, `r:id` chooses a run, `c:Label` presses a button,
  `last` goes to the last step. Motion is off, so each picture is the last frame of its step. The head of the
  file says the rest. Write the pictures to your scratch folder, not into the repository.

### Notebooks

- The first line of every code cell says what it is: `# CORE:` (read every line), `# PICTURE:` (only draws: look at
  the figure) or `# DRAWING TOOLS` (one cell near the top with all plotting helpers). The in-browser reader labels
  them and folds the tools cell. Picture cells are then one-line calls such as `draw_gaps(x, y, w=1.0, b=1.0)`.
- A core cell has at most about eight lines and one new idea. After it, a small table explains it line by line,
  or one sentence says what to notice in the output.
- Every problem and dataset is drawn before it is used. Follow the page's order, numbers and colors.
- Same language rules as the page. There is no cell limit: many short cells are better than few long ones (week 7
  has 114). The 60-second limit still holds.
- Practice: each exercise states the task, shows one worked input and output, and has a hint. Readers are weak in
  code: ask for three to six lines, not a whole program.

### Taught before it is used

The course has no prerequisites, so a lesson may use only what an earlier week taught. This holds for a form of
Python, an idea or a sign of mathematics, and a method of statistics.

- **Order.** Weeks 1 to 40 are for everybody. A week of a path may build on weeks 1 to 40 and on earlier weeks of
  its own path. Weeks 49 to 52 may build on weeks 1 to 40 only.
- **Python.** Weeks 1, 2 and 10 teach the forms; `python.html` ("The Python you meet in this course") lists them
  with the week of each (the data is `assets/js/pyref.js`). A form that is not on that list is either explained
  where it first appears, in one sentence or a line-by-line table, and then added to the list, or it is replaced
  by a form that is on it. A core cell never uses a name that only a picture cell defines: move the line that
  defines it into the core cell, or say in one sentence what the helper gives.
- **Before, not after.** One sentence in front of the code cell says what a new form does. The line-by-line table
  after the cell may repeat it, but it is never the first place. In a formula, a new sign is read aloud in the
  sentence before it or right below it.
- **Mathematics and statistics.** Weeks 3, 4 and 5 teach the base. A later week links back with a recap, and the
  recap must really cover the thing. A sign that the reader has not met is read aloud once ("the sign ∈ means: is
  in") and added to "Signs and letters" in the glossary (`assets/js/signs.js`). A letter that gets a second job
  is named as such ("this σ is the sigmoid, not the spread").
- **A reference to another week** ("week 5 explained this") is a promise. Open that week and check it.

### Before you say a version 2 lesson is done

Run the two commands of section 8, then read the page top to bottom as the learner and ask of every section: Do I
know why I am here? Did I see it before I read it? Is every control explained? Could I answer the check?

