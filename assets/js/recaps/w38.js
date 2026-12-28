/* Recaps of Week 38: Retrieval-augmented generation.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w38-1'  why retrieval
     'w38-2'  chunking strategies
     'w38-3'  BM25 and hybrid search
     'w38-4'  context assembly and citation
     'w38-5'  RAG evaluation and failure modes
   Entry: { week: 'w38', hash: section id in lessons/w38-rag.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* the page of the handbook on the board of "Where to cut": 91 words, the answer is sentences 4 and 5 */
  var SENTS = [
    'Tickets are sold at the pier and on the website.',
    'A ticket is valid on the day printed on it.',
    'Children under six travel free with an adult.',
    'If the company cancels a sailing, passengers get a full refund.',
    'It arrives within 5 working days.',
    'A sailing that leaves late because of weather is not a cancelled sailing.',
    'Passengers may wait on board or in the hall.',
    'Hot drinks are free during a delay of more than one hour.',
    'Staff at the pier can book a seat on a later ferry.'
  ];
  var starts = [0];
  SENTS.forEach(function (t) { starts.push(starts[starts.length - 1] + t.split(' ').length); });
  var N = starts[SENTS.length], A0 = starts[3], A1 = starts[5];
  function cut(size, ov, sent) {
    var out = [], a = 0, i = 0;
    if (!sent) {
      while (a < N) { var e = Math.min(N, a + size); out.push([a, e]); if (e === N) break; a = e - ov; }
      return out;
    }
    while (i < SENTS.length) {
      var j = i + 1; while (j < SENTS.length && starts[j + 1] - starts[i] <= size) j++;
      out.push([starts[i], starts[j]]); i = j;
    }
    return out;
  }
  var HOW = { words: 'a cut after 40 words', over: '40 words, 15 of them repeated', ends: 'whole sentences, at most 30 words' };
  var CUTS = { words: cut(40, 0, false), over: cut(40, 15, false), ends: cut(30, 0, true) };

  /* the four passages of "Fill the budget", in the order of the two joined searches */
  var PASS = [
    { name: 'Refunds', n: 24 },
    { name: 'Refunds, short version', n: 20, copy: true },
    { name: 'Weather delays', n: 23 },
    { name: 'Winter timetable', n: 24 }
  ];
  function fill(budget) {
    var used = 0, stop = false, what = PASS.map(function (p, i) {
      if (stop) return 'after';
      if (p.copy && used > 0) return 'copy';
      if (used + p.n > budget) { stop = true; return 'full'; }
      used += p.n; return 'in';
    });
    return { what: what, used: used };
  }

  /* the six pieces of the first simulator, best first, with their similarity; P1 and P2 are needed */
  var PIECES = [
    ['P1', 'cancelled sailing: full refund', '0.77'],
    ['P2', 'on your card within 5 working days', '0.73'],
    ['P3', 'group trips: within 15 working days', '0.65'],
    ['P4', 'a late sailing is not cancelled', '0.58'],
    ['P5', 'dogs travel free on the open deck', '0.26'],
    ['P6', 'a dog must stay on a lead', '0.00']
  ];

  return {
    'w38-1': {
      week: 'w38', hash: 'why', short: 'Open the book', title: 'Give the model the page',
      points: [
        '<b>Retrieval</b>: a program finds the right passages and puts them into the prompt. The model reads instead of remembering.',
        'From memory, a model misses new and private facts. It also cannot show a source.',
        'Retrieval <b>reduces</b> invented answers. Some remain: the search can miss, or the model can misread the page.'
      ],
      caption: 'Compare the two books on the same question.',
      fig: function (el) {
        VZ.stage(el, { height: 190, testWidths: W, state: { book: 'open' },
          controls: [{ type: 'seg', key: 'book', label: '', options: [['closed', 'Closed book'], ['open', 'Open book']] }],
          draw: function (ctx, s, st) {
            var open = st.book === 'open', col = open ? C.green : C.rose, cx = 52, bx = 124, bw = s.w - bx - 10, by = 66;
            VZ.wrap(ctx, 'How long until my refund arrives if the ferry is cancelled?', 12, 14, s.w - 24, { size: 13, weight: 600, color: C.blue });
            if (open) {
              VZ.rrect(ctx, cx - 40, by, 38, 72, 4, { fill: C.panel, stroke: C.dim, width: 1.25 });
              VZ.rrect(ctx, cx + 2, by, 38, 72, 4, { fill: C.panel, stroke: C.dim, width: 1.25 });
              [14, 28, 42, 56].forEach(function (d) { VZ.line(ctx, cx - 33, by + d, cx - 9, by + d, { color: C.axis, width: 2 }); });
              [14, 42, 56].forEach(function (d) { VZ.line(ctx, cx + 9, by + d, cx + 33, by + d, { color: C.axis, width: 2 }); });
              VZ.line(ctx, cx + 9, by + 28, cx + 33, by + 28, { color: C.green, width: 5 });
            } else {
              VZ.rrect(ctx, cx - 28, by, 56, 72, 6, { fill: C.panel, stroke: C.dim, width: 1.25 });
              VZ.line(ctx, cx - 17, by + 1, cx - 17, by + 71, { color: C.axis, width: 2 });
              VZ.line(ctx, cx - 6, by + 22, cx + 18, by + 22, { color: C.axis, width: 2 });
              VZ.line(ctx, cx - 6, by + 34, cx + 12, by + 34, { color: C.axis, width: 2 });
            }
            VZ.arrow(ctx, 98, by + 36, bx - 5, by + 36, { color: C.dim, head: 7 });
            VZ.rrect(ctx, bx, by, bw, 72, 10, { fill: C.panel, stroke: col, width: 1.5 });
            VZ.text(ctx, 'the model answers', bx + bw / 2, by + 18, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, open ? '5 working days [S1]' : 'about two weeks?', bx + bw / 2, by + 47, { size: 15, weight: 700, color: col, align: 'center' });
            VZ.text(ctx, open ? 'right page' : 'not read', cx, by + 90, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, open ? 'in the prompt' : '', cx, by + 106, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, open ? 'S1 means “source 1”' : 'a guess from memory', bx + bw / 2, by + 90, { size: 12, color: C.dim, align: 'center' });
          } });
      }
    },

    'w38-2': {
      week: 'w38', hash: 'chunking', short: 'Where to cut', title: 'Where to cut',
      points: [
        '<b>Chunking</b> cuts long documents into pieces, called chunks. Where you cut decides what can be found.',
        '<b>Too small</b>: a chunk loses what is around it. <b>Too large</b>: it mixes topics and fills the prompt.',
        'Two repairs: <b>overlap</b> (start a chunk before the last one ends), or cut only where a <b>sentence ends</b>.'
      ],
      caption: 'A bar turns green when its chunk holds the whole answer.',
      fig: function (el) {
        VZ.stage(el, { height: 210, testWidths: W, state: { how: 'words' },
          controls: [{ type: 'seg', key: 'how', label: '', options: [['words', '40 words'], ['over', 'overlap'], ['ends', 'sentences']] }],
          draw: function (ctx, s, st) {
            var M = 10, X = function (i) { return M + (s.w - 2 * M) * i / N; }, ch = CUTS[st.how];
            var hit = -1, stored = 0;
            ch.forEach(function (c, i) { stored += c[1] - c[0]; if (hit < 0 && c[0] <= A0 && c[1] >= A1) hit = i; });
            VZ.text(ctx, 'a page of ' + N + ' words', M, 12, { size: 12, color: C.dim });
            VZ.text(ctx, 'green: the answer', s.w - M, 12, { size: 12, color: C.green, align: 'right', weight: 600 });
            VZ.rrect(ctx, X(0), 24, X(N) - X(0), 16, 3, { fill: C.axis });
            VZ.rrect(ctx, X(A0), 24, X(A1) - X(A0), 16, 2, { fill: C.green });
            ch.forEach(function (c, i) { if (i) VZ.line(ctx, X(c[0]), 20, X(c[0]), 44, { color: C.white, width: 2 }); });
            VZ.text(ctx, HOW[st.how], M, 58, { size: 12, color: C.dim });
            VZ.rrect(ctx, X(A0), 68, X(A1) - X(A0), ch.length * 22 + 2, 3, { fill: C.green, alpha: 0.16 });
            ch.forEach(function (c, i) {
              var y = 70 + i * 22, x = X(c[0]) + 1, w = X(c[1]) - X(c[0]) - 2, ok = c[0] <= A0 && c[1] >= A1, lab = (c[0] + 1) + ' to ' + c[1];
              var lw = VZ.measure(ctx, lab, { size: 11.5, mono: true });
              VZ.rrect(ctx, x, y, w, 18, 3, { fill: ok ? C.green : C.axis });
              if (w > lw + 10) VZ.text(ctx, lab, x + 5, y + 9.5, { size: 11.5, mono: true, color: ok ? VZ.on(C.green) : C.ink });
              else VZ.text(ctx, lab, x - 5, y + 9.5, { size: 11.5, mono: true, color: C.ink, align: 'right' });
            });
            VZ.text(ctx, hit >= 0 ? 'Whole: chunk ' + (hit + 1) + ' has the answer.' : 'Split: no chunk has the whole answer.', M, 175, { size: 13, weight: 700, color: hit >= 0 ? C.green : C.rose });
            VZ.text(ctx, 'words stored: ' + stored + ' for a page of ' + N, M, 196, { size: 12, color: C.dim });
          } });
      }
    },

    'w38-4': {
      week: 'w38', hash: 'context', short: 'Fill the prompt', title: 'Fill the prompt',
      points: [
        'Take passages from the top of the ranked list. <b>Skip a copy.</b> Stop when the next one does not fit the <b>budget</b>.',
        'Each passage gets a label like [S1]. <b>Code checks</b> that a cited label exists. A person can check the passage.',
        'A source can hold <b>orders for the model</b> (<b>prompt injection</b>). A warning in the prompt helps, but does not stop it.'
      ],
      caption: 'Move the budget. See what goes in and what stays out.',
      fig: function (el) {
        VZ.stage(el, { height: 210, testWidths: W, state: { budget: 60 },
          controls: [{ type: 'slider', key: 'budget', label: 'Budget (words)', min: 10, max: 120, step: 1, value: 60, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var M = 8, F = fill(st.budget), n = 0, labs = [];
            PASS.forEach(function (p, i) {
              var y = 9 + i * 29, w = F.what[i], inn = w === 'in', lab = '';
              if (inn) { lab = 'S' + (++n); labs.push({ t: lab, n: p.n, first: i === 0 }); }
              VZ.rrect(ctx, M, y, s.w - 2 * M, 25, 6, { fill: C.panel, alpha: inn ? 1 : 0.6 });
              VZ.text(ctx, p.name, M + 8, y + 13, { size: 12, weight: 700, color: inn ? C.ink : C.dim });
              var tag = inn ? '[' + lab + '] ' + p.n + ' words' : w === 'copy' ? 'a copy: skipped' : w === 'full' ? p.n + ': does not fit' : 'after the stop';
              VZ.text(ctx, tag, s.w - M - 8, y + 13, { size: 12, weight: 700, align: 'right', color: inn ? (i === 0 ? C.green : C.ink) : w === 'after' ? C.dim : C.rose });
            });
            VZ.text(ctx, 'budget: ' + F.used + ' of ' + st.budget + ' words used', M, 133, { size: 12.5, weight: 700 });
            var sc = (s.w - 2 * M) / 120, x = M;
            VZ.rrect(ctx, M, 143, st.budget * sc, 22, 4, { fill: C.panel, stroke: C.dim, width: 1.25 });
            labs.forEach(function (l) {
              var w = l.n * sc, col = l.first ? C.green : C.axis;
              VZ.rrect(ctx, x + 1, 144, w - 2, 20, 3, { fill: col });
              VZ.text(ctx, l.t, x + w / 2, 154.5, { size: 12, mono: true, weight: 700, align: 'center', color: VZ.on(col) });
              x += w;
            });
            VZ.wrap(ctx, n ? '[S1] holds the answer: “within 5 working days”.' : 'No source. The model must say that it could not find the answer.', M, 175, s.w - 2 * M, { size: 12.5, weight: 600, color: n ? C.green : C.rose });
          } });
      }
    },

    'w38-5': {
      week: 'w38', hash: 'evaluation', short: 'Recall and precision', title: 'Test the search',
      points: [
        '<b>Recall@k</b> judges the search: the share of needed pieces in the first k. <b>Precision@k</b>: the share of those k that is needed.',
        '<b>Groundedness</b>: do the passages support the answer? <b>Correctness</b>: is the answer true?',
        'Find the <b>first stage</b> where the answer is missing, and repair it. With low recall, do not change the prompt yet.'
      ],
      caption: 'P1 and P2 are needed. Move k to widen the frame.',
      fig: function (el) {
        VZ.stage(el, { height: 214, testWidths: W, state: { k: 3 },
          controls: [{ type: 'slider', key: 'k', label: 'k', min: 1, max: 6, step: 1, value: 3, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var M = 8, k = st.k, hit = Math.min(k, 2), rw = s.w - 2 * M;
            VZ.text(ctx, 'the six pieces, best first', M, 14, { size: 12, color: C.dim });
            VZ.text(ctx, 'similarity', s.w - M - 6, 14, { size: 12, color: C.violet, align: 'right' });
            PIECES.forEach(function (p, i) {
              var y = 26 + i * 22, need = i < 2, col = i < k ? C.ink : C.dim;
              VZ.rrect(ctx, M, y, rw, 20, 4, { fill: need ? VZ.alpha(C.green, 0.18) : C.panel });
              VZ.text(ctx, p[0], M + 6, y + 10.5, { size: 12, mono: true, weight: 700, color: need ? C.green : col });
              VZ.text(ctx, p[1], M + 28, y + 10.5, { size: 11.5, color: col });
              VZ.text(ctx, p[2], s.w - M - 6, y + 10.5, { size: 11.5, mono: true, weight: 700, color: C.violet, align: 'right' });
            });
            VZ.rrect(ctx, M - 4, 24, rw + 8, k * 22 + 1, 7, { stroke: C.white, width: 2.5 });
            [['recall@' + k, hit, 2], ['precision@' + k, hit, k]].forEach(function (r, j) {
              var y = 175 + j * 25, i;
              VZ.text(ctx, r[0], M, y, { size: 13, weight: 700 });
              for (i = 0; i < r[2]; i++) VZ.rrect(ctx, M + 96 + i * 14, y - 6, 11, 12, 3, { fill: i < r[1] ? C.green : C.panel, stroke: i < r[1] ? null : C.dim });
              VZ.text(ctx, r[1] + ' ÷ ' + r[2] + ' = ' + VZ.fmt(r[1] / r[2], 2), s.w - M, y, { size: 12.5, mono: true, weight: 700, align: 'right' });
            });
          } });
      }
    }
  };
})());
