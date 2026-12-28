# Token by Token

A self-paced, one-year course on large language models, as a website that runs from this folder.
It starts at a first line of Python and ends with training, fine-tuning, evaluating and shipping
language models, or doing research on them.

## Open it

Double-click `index.html`. Nothing needs to be installed to read the lessons, use the figures,
take the checkpoints or read the notebooks in the browser.

To run the notebooks yourself:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks
```

`setup.html` explains each step for someone who has never used a terminal.

## What is in the course

| | |
|---|---|
| Weeks | 52, at about 9 hours each |
| Lessons | 60 (40 core, 8 research path, 8 industry path, 4 capstone) |
| Notebooks | 180: a lesson notebook, a practice notebook and solutions for every lesson |
| Figures | 263 interactive figures (at least 3 per lesson), all computed live in the browser |
| Checkpoints | 5 questions per lesson with explanations (30 in the final review) |
| Glossary | about 520 terms, each linked to the week that teaches it |

Phases: foundations in code and math (weeks 1 to 6), neural networks from scratch (7 to 11),
language as data (12 to 16), the transformer (17 to 22), pretraining at scale (23 to 27),
fine-tuning and shaping behavior (28 to 32), efficient inference (33 to 35), building with LLMs
(36 to 40), then a research path or an industry path (41 to 48), and a capstone project (49 to 52).

## Where things are

```
index.html              home page and the 52-week roadmap
overview.html           the whole machine in ten minutes, before week 1
setup.html              installing Python, how to study, pacing, progress export
sources.html            companion videos, books, courses and papers, week by week
glossary.html           every term, one sentence each
viewer.html             reads a notebook in the browser
lessons/                one page per week
notebooks/<id>/         lesson.ipynb, practice.ipynb, solutions.ipynb (built files)
notebooks_src/<id>/     lesson.py and practice.py, the sources the notebooks are built from
assets/js/curriculum.js the whole course as data: weeks, summaries, companion sources
assets/js/viz.js        the figure toolkit ("the board")
assets/js/site.js       header, sidebar, week plan, quizzes, progress
tools/                  build and test scripts, and the authoring guide
DEPLOY.md               how to publish on GitHub Pages with Colab links
LICENSE.md              license terms for the writing and the code
```

## Changing it

Edit a lesson page or a notebook source, then:

```bash
python3 tools/build_notebooks.py w17                          # run the notebooks, embed outputs
python3 tools/check_pages.py lessons/w17-self-attention.html  # test the page in headless Chrome
```

The page test runs every figure at seven widths with real fonts and fails on script errors, text that leaves a
figure, formula errors and broken links. `tools/qa.html` (open it over `python3 -m http.server`) repeats the pass in a
real browser at desktop, tablet and phone widths.

`tools/AUTHORING.md` is the full guide: page skeleton, writing rules, the figure toolkit
reference, the notebook format, and the checks every week has to pass. To add or reorder weeks,
edit `assets/js/curriculum.js`; the roadmap, sidebar and sources page are generated from it.

## Publishing

The course can be hosted free as it is. `DEPLOY.md` has the steps for GitHub Pages and for
one-click "Open in Colab" links on every notebook, switched on by one setting (`repo`) in
`assets/js/curriculum.js`. `LICENSE.md` holds the license terms. `tools/build_meta.py` writes the
sharing tags and the sitemap.

Published at https://jamilasad.github.io/token-by-token/ from https://github.com/jamilasad/token-by-token .

## Notes

- All lessons, figures and notebooks are original. Companion sources are linked, not copied.
- Progress is stored in the browser's local storage and never leaves the machine.
- Formulas are typeset with KaTeX 0.16.11 (MIT license), bundled in `assets/vendor/katex`, so the whole course
  works offline. Only the links on the Sources page go to the web.
- The typefaces (Inter and JetBrains Mono, SIL Open Font License 1.1) are bundled in `assets/fonts`; nothing is
  loaded from a font service.
- Every notebook is sized to run on a laptop CPU in about a minute, with no downloads. Topics that
  need large models or paid services use small faithful stand-ins and say how the real thing differs.
