/* Recaps of Week 35: Long context and alternative architectures.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w35-1'  quadratic cost of attention
     'w35-2'  sliding, sparse and linear attention
     'w35-3'  what long context does and does not buy
     'w35-4'  state-space models
     'w35-5'  diffusion language models in outline
   Entry: { week: 'w35', hash: section id in lessons/w35-long-context.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function commas(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  /* several pieces of text on one line: [[text, color, weight], ...] */
  function line(ctx, parts, x, y, size) {
    parts.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, { size: size || 13.5, weight: p[2] || 500, color: p[1] || C.ink }); });
  }

  return {
    'w35-1': {
      week: 'w35', hash: 'cost', short: 'Quadratic cost', title: 'Quadratic cost of attention',
      points: [
        'Each token looks at itself and every token before it. Each look is one <b>pair</b>: one score to compute.',
        'For \\(n\\) tokens, one head has about <b>half of n²</b> pairs: \\({1 + 2 + \\dots + n \\approx \\ke{\\frac{n^2}{2}}}\\)',
        '<b>Ten times the text</b> costs <b>a hundred times</b> the attention work. Twice the text costs four times.'
      ],
      caption: 'Make the text longer and watch the triangle of pairs grow.',
      fig: function (el) {
        function full(n) { return n * (n + 1) / 2; }
        VZ.stage(el, { height: 220, testWidths: W, state: { k: 1 },
          controls: [{ type: 'slider', key: 'k', label: 'Tokens', min: 1, max: 10, step: 1, value: 1, fmt: function (v) { return commas(v * 1000); } }],
          draw: function (ctx, s, st) {
            var k = st.k, S = 150, u = S / 10, x = 10, y = 14, i, j, tx = x + S + 14;
            VZ.poly(ctx, [[x, y], [x, y + S], [x + S, y + S]], { stroke: C.faint, width: 1.5, dash: [5, 4] });
            for (i = 0; i < k; i++) for (j = 0; j <= i; j++) {
              var X = x + j * u, Y = y + i * u, f = VZ.alpha(C.amber, 0.75);
              VZ.poly(ctx, [[X + 0.8, Y + 1.5], [X + 0.8, Y + u - 0.8], [X + u - 1.5, Y + u - 0.8]], { fill: f });
              if (i !== j) VZ.poly(ctx, [[X + 1.5, Y + 0.8], [X + u - 0.8, Y + 0.8], [X + u - 0.8, Y + u - 1.5]], { fill: f });
            }
            VZ.text(ctx, 'pairs', tx, 56, { size: 13, color: C.dim });
            VZ.text(ctx, commas(full(k * 1000)), tx, 80, { size: 16, weight: 700, color: C.amber });
            VZ.text(ctx, 'work', tx, 118, { size: 13, color: C.dim });
            VZ.text(ctx, '× ' + commas(full(k * 1000) / full(1000)), tx, 142, { size: 18, weight: 700, color: C.rose });
            line(ctx, [[commas(k * 1000) + ' tokens', C.ink, 700], [k === 1 ? ': the start' : ': ' + k + ' times the text', C.dim]], x, 188);
            VZ.text(ctx, 'the dashed triangle is 10,000 tokens', x, 208, { size: 12, color: C.dim });
          } });
      }
    },

    'w35-3': {
      week: 'w35', hash: 'use', short: 'Long context', title: 'What long context does and does not buy',
      points: [
        'The window says how much text a model <b>accepts</b>, not how reliably it <b>uses</b> it. Only a test can tell.',
        'In a number of models, passages in the <b>middle</b> of a very long input were used less reliably.',
        'So think about <b>sending less</b>: search first, or summarize in stages. No way is best for every question.'
      ],
      caption: 'A made-up text of 100 parts, 200 tokens each: choose a question and a way to send it.',
      fig: function (el) {
        /* the lesson's three ways and three questions */
        var TOK = { all: 20000, search: 600, sum: 2000 }, NAME = { all: 'Everything', search: 'Search', sum: 'Summaries' }, SENT = { all: '100 whole parts', search: 'the 3 best parts', sum: '100 short lines' }, BEST = [16, 49, 81];
        var CASE = {
          code: { q: 'What is the access code?', best: 'search',
            all: { ok: true, t: 'The code is in there. But you pay for 20,000 tokens, and it stands in the middle.' }, search: { ok: true, t: 'Search finds the part with the words “access code”. If it misses that part, the model never sees it.' }, sum: { ok: false, t: 'Here the short line of part 50 leaves out the code. What a summary drops is gone.' } },
          about: { q: 'What is the text about?', best: 'sum',
            all: { ok: true, t: 'Everything is there. But short lines give the same overview for a tenth of the tokens.' }, search: { ok: false, t: 'Three parts do not show the whole text. The other 97 stay unseen.' }, sum: { ok: true, t: 'One line for each part gives the overview. Exact details are lost, but nobody asked for them.' } },
          clash: { q: 'Do two parts disagree?', best: 'all',
            all: { ok: true, t: 'The question depends on every part, so all of them must be there. Test how well the model uses them.' }, search: { ok: false, t: 'Which words should it search for? Nobody knows yet which parts disagree.' }, sum: { ok: false, t: 'Two parts may differ in one small detail. A summary drops such details.' } }
        };
        VZ.stage(el, { height: 192, testWidths: W, state: { q: 'code', way: 'all' },
          controls: [{ type: 'select', key: 'q', label: 'Question', options: ['code', 'about', 'clash'].map(function (q) { return [q, CASE[q].q]; }), value: 'code' },
                     { type: 'seg', key: 'way', label: 'Send', options: [['all', 'All'], ['search', 'Search'], ['sum', 'Summaries']], value: 'all' }],
          draw: function (ctx, s, st) {
            var c = CASE[st.q], way = st.way, r = c[way], good = c.best === way, col = good ? C.green : r.ok ? C.ink : C.rose;
            var cs = Math.min(13, (s.w - 16) / 20), x = 8, gy = 6, F = st.q === 'code' ? 49 : -1;
            for (var i = 0; i < 100; i++) {
              var X = x + (i % 20) * cs, Y = gy + Math.floor(i / 20) * cs, sent = way === 'search' ? BEST.indexOf(i) >= 0 : true;
              VZ.rrect(ctx, X + 0.7, Y + 0.7, cs - 1.4, cs - 1.4, 1.5, { fill: i === F ? VZ.mix(C.panel, C.amber, 0.4) : C.panel });
              if (sent) { if (way === 'sum') VZ.rrect(ctx, X + 1.2, Y + cs / 2 - 1.1, cs - 2.4, 2.2, 1, { fill: i === F ? C.amber : C.ink, alpha: 0.85 }); else VZ.rrect(ctx, X + 0.7, Y + 0.7, cs - 1.4, cs - 1.4, 1.5, { fill: i === F ? C.amber : C.ink, alpha: i === F ? 1 : way === 'all' ? 0.55 : 0.9 }); }
            }
            var ty = gy + 5 * cs + 16;
            line(ctx, [[SENT[way] + ': ', C.dim], [commas(TOK[way]) + ' tokens', C.ink, 700]], x, ty, 13);
            VZ.text(ctx, good ? 'This is the best way.' : r.ok ? 'It works, but it sends too much.' : 'It cannot answer this.', x, ty + 26, { size: 14, weight: 700, color: col });
            VZ.wrap(ctx, r.t, x, ty + 41, s.w - 16, { size: 13, lh: 18 });
          } });
      }
    }
  };
})());
