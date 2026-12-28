/* Recaps of Research week 41: Reading papers and running experiments.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'r41-1'  reading a paper in passes
     'r41-2'  hypotheses and baselines
     'r41-3'  ablations
     'r41-4'  seeds, variance and significance
     'r41-5'  tracking and reporting
   Entry: { week: 'r41', hash: section id in lessons/r41-research-method.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function f1(v) { return VZ.fmt(v, 1).replace('-', '−'); }
  /* area under the standard bell to the left of z */
  function phi(z) {
    var t = 1 / (1 + 0.2316419 * Math.abs(z)), d = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
    var p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return z > 0 ? 1 - p : p;
  }

  return {
    'r41-1': {
      week: 'r41', hash: 'passes', short: 'Three passes', title: 'Read in three passes',
      points: [
        'Read a paper <b>three times</b>: first for the claim, then for the evidence, then to rebuild it.',
        '<b>Stop when you have what you need.</b> Few papers need the third pass.',
        'Always ask <b>which result would show the claim false</b>. If no result could, the claim was never tested.'
      ],
      caption: 'Choose a pass. You read the amber parts.',
      fig: function (el) {
        var PASS = {
          1: { on: ['title', 'abs', 'fig', 'conc'], q: 'What is claimed?', time: '10 minutes', note: 'the claim, in one sentence' },
          2: { on: ['table'], q: 'What is the evidence?', time: '1 hour', note: 'data, baseline and number of runs' },
          3: { on: ['method'], q: 'Could I rebuild it?', time: 'half a day or more', note: 'every setting, also the missing ones' }
        };
        VZ.stage(el, { height: 200, testWidths: W, state: { p: 1 },
          controls: [{ type: 'seg', key: 'p', label: 'Read', options: [[1, 'Pass 1'], [2, 'Pass 2'], [3, 'Pass 3']] }],
          draw: function (ctx, s, st) {
            var P = PASS[st.p], px = 8, py = 7, pw = Math.min(176, Math.round(s.w * 0.54)), ph = 186, half = (pw - 18) / 2, l = px + 6, r = l + half + 6;
            VZ.rrect(ctx, px, py, pw, ph, 8, { fill: C.panel, stroke: C.axis });
            [['title', 'Title', l, 6, pw - 12, 24], ['abs', 'Abstract', l, 34, pw - 12, 30], ['method', 'Method', l, 68, half, 80],
             ['fig', 'Figure', r, 68, half, 38], ['table', 'Table', r, 110, half, 38], ['conc', 'Conclusion', l, 152, pw - 12, 29]].forEach(function (b) {
              var on = P.on.indexOf(b[0]) >= 0, x = b[2], y = py + b[3], w = b[4], h = b[5], col = on ? C.amber : C.axis, i;
              VZ.rrect(ctx, x, y, w, h, 5, { fill: on ? VZ.mix(C.bg, C.amber, 0.22) : C.bg, stroke: on ? C.amber : C.grid, width: on ? 2 : 1 });
              VZ.text(ctx, b[1], x + 6, y + 11, { size: 12, weight: on ? 700 : 500, color: on ? C.ink : C.dim });
              if (b[0] === 'fig') { VZ.rrect(ctx, x + 10, y + h - 14, 12, 10, 2, { fill: col }); VZ.rrect(ctx, x + 28, y + h - 22, 12, 18, 2, { fill: col }); return; }
              if (b[0] === 'table') { for (i = 0; i < 6; i++) VZ.rrect(ctx, x + 6 + (i % 3) * (w - 12) / 3, y + 20 + Math.floor(i / 3) * 8, (w - 12) / 3 - 4, 6, 1, { fill: col, alpha: 0.8 }); return; }
              for (i = y + 22; i < y + h - 3; i += 9) VZ.line(ctx, x + 6, i, x + w - 8 - ((i - y) % 4) * 5, i, { color: col, width: 2, alpha: 0.7 });
            });
            var nx = px + pw + 14, nw = s.w - nx - 6, y = 14;
            y += VZ.wrap(ctx, P.q, nx, y, nw, { size: 15, weight: 700, color: C.ink }) + 10;
            y += VZ.wrap(ctx, P.time, nx, y, nw, { size: 14, weight: 600, color: C.amber }) + 22;
            VZ.text(ctx, 'write down:', nx, y, { size: 12, color: C.dim });
            VZ.wrap(ctx, P.note, nx, y + 14, nw, { size: 13, color: C.ink });
          } });
      }
    },

    'r41-2': {
      week: 'r41', hash: 'hypothesis', short: 'Hypothesis, baseline', title: 'Guess first, compare fairly',
      points: [
        'A <b>hypothesis</b> is a statement that an experiment could contradict. Before the first run, write down your prediction and <b>what would show it false</b>.',
        'The <b>baseline</b> is the method you compare with. Give it <b>the same number of trials</b> and the same computing.',
        '<b>Run the winner again</b> on new seeds. The best of many noisy trials is partly luck.'
      ],
      caption: 'Give the baseline 1 or 16 trials. Watch the gain.',
      fig: function (el) {
        VZ.stage(el, { height: 180, testWidths: W, state: { k: 1 },
          controls: [{ type: 'seg', key: 'k', label: 'Baseline trials', options: [[1, '1 trial'], [16, '16 trials']] }],
          draw: function (ctx, s, st) {
            var x0 = 12, bw = s.w - x0 - 68, NEW = 91.0, base = st.k === 1 ? 65.9 : 90.5, gain = NEW - base, xn = x0 + bw * NEW / 100, xb = x0 + bw * base / 100;
            [['new method: 16 trials', 16, NEW, C.teal, true, 12], ['baseline: ' + st.k + (st.k === 1 ? ' trial' : ' trials'), st.k, base, C.orange, false, 82]].forEach(function (m) {
              var y = m[5], i, xv = x0 + bw * m[2] / 100;
              VZ.text(ctx, m[0], x0, y, { size: 13, weight: 700, color: m[3] });
              for (i = 0; i < m[1]; i++) { if (m[4]) VZ.rrect(ctx, x0 + i * 11, y + 13, 8, 8, 1, { fill: m[3] }); else VZ.circle(ctx, x0 + i * 11 + 4, y + 17, 4.2, { fill: m[3] }); }
              VZ.rrect(ctx, x0, y + 29, xv - x0, 22, 4, { fill: m[3] });
              VZ.text(ctx, f1(m[2]) + '%', Math.max(xv, m[4] ? xv : xn) + 8, y + 40, { size: 14, mono: true, weight: 700, color: m[3] });
            });
            VZ.line(ctx, xn, 63, xn, 138, { color: C.amber, width: 1.5, dash: [3, 3] });
            VZ.rect(ctx, xb, 111, Math.max(2, xn - xb), 22, { fill: VZ.alpha(C.amber, 0.3), stroke: C.amber, width: 2 });
            VZ.text(ctx, 'gain you report:', x0, 162, { size: 13, color: C.dim });
            VZ.text(ctx, '+' + f1(gain) + ' points', x0 + 118, 162, { size: 16, mono: true, weight: 700, color: C.amber });
          } });
      }
    },

    'r41-3': {
      week: 'r41', hash: 'ablations', short: 'Ablation', title: 'Remove one part',
      points: [
        'An <b>ablation</b> takes away one part of a method, to see which part does the work.',
        'Keep everything else fixed, also the seeds, and <b>measure what is lost</b>.',
        'Parts can <b>interact</b>: the feed-forward layer adds 5.1 points with residual connections, and costs 11.9 without them.'
      ],
      caption: 'Remove one part and compare with the full model.',
      fig: function (el) {
        var OUT = { norm: [85.1, 'without normalization'], ff: [84.6, 'without feed-forward'], res: [61.1, 'without residual'] };
        VZ.stage(el, { height: 180, testWidths: W, state: { out: 'res' },
          controls: [{ type: 'seg', key: 'out', label: '', options: [['norm', 'Normalization'], ['ff', 'Feed-forward'], ['res', 'Residual']] }],
          draw: function (ctx, s, st) {
            var o = OUT[st.out], x0 = 12, gap = 6, w = (s.w - 2 * 8 - 2 * gap) / 3, bw = s.w - x0 - 68;
            [['norm', 'Normalization'], ['ff', 'Feed-forward'], ['res', 'Residual']].forEach(function (p, i) {
              var x = 8 + i * (w + gap), off = st.out === p[0];
              VZ.rrect(ctx, x, 8, w, 46, 7, { fill: off ? C.bg : C.panel, stroke: off ? C.rose : C.ink, width: 1.5, dash: off ? [4, 4] : null });
              VZ.text(ctx, p[1], x + w / 2, off ? 22 : 31, { size: 12, weight: 600, align: 'center', color: off ? C.dim : C.ink });
              if (off) VZ.text(ctx, '✗ off', x + w / 2, 41, { size: 13, weight: 700, align: 'center', color: C.rose });
            });
            [['full model', 89.7, C.blue, 72], [o[1], o[0], C.amber, 120]].forEach(function (m) {
              VZ.text(ctx, m[0], x0, m[3], { size: 13, weight: 700, color: m[2] });
              VZ.rrect(ctx, x0, m[3] + 11, bw * m[1] / 100, 20, 4, { fill: m[2] });
              VZ.text(ctx, f1(m[1]) + '%', x0 + bw * m[1] / 100 + 8, m[3] + 21, { size: 14, mono: true, weight: 700, color: m[2] });
            });
            VZ.text(ctx, 'change:', x0, 166, { size: 13, color: C.dim });
            VZ.text(ctx, f1(o[0] - 89.7) + ' points', x0 + 60, 166, { size: 16, mono: true, weight: 700, color: C.rose });
          } });
      }
    },

    'r41-4': {
      week: 'r41', hash: 'seeds', short: 'Seeds and luck', title: 'How much is luck?',
      points: [
        'A <b>seed</b> starts the random generator. Another seed gives another score, so <b>each run holds luck</b>.',
        'With \\(n\\) seeds for each method, the noise of the difference is \\(\\sigma\\sqrt{2/n}\\). Here \\(\\sigma\\) is the noise of one run.',
        'The <b>best of many tries</b> is high partly by luck. Say how many things you tried.'
      ],
      caption: 'A is truly 1 point better than B, and one run has noise 2. Move the number of seeds.',
      fig: function (el) {
        VZ.stage(el, { height: 188, testWidths: W, state: { n: 3 },
          controls: [{ type: 'slider', key: 'n', label: 'Seeds', min: 1, max: 40, step: 1, value: 3 }],
          draw: function (ctx, s, st) {
            var n = st.n, one = 2 / Math.sqrt(n), sd = 2 * Math.sqrt(2 / n), base = 112, h = 78, lo = -4, hi = 5;
            function X(v) { return 10 + (v - lo) / (hi - lo) * (s.w - 20); }
            VZ.text(ctx, 'B, the worse one', 8, 14, { size: 13, weight: 700, color: C.orange });
            VZ.text(ctx, 'A, the better one', s.w - 8, 14, { size: 13, weight: 700, color: C.teal, align: 'right' });
            [[0, C.orange], [1, C.teal]].forEach(function (m) {
              var pts = [[X(lo), base]], i, v;
              for (i = 0; i <= 180; i++) { v = lo + (hi - lo) * i / 180; pts.push([X(v), base - h * Math.exp(-(v - m[0]) * (v - m[0]) / (2 * one * one))]); }
              pts.push([X(hi), base]);
              VZ.poly(ctx, pts, { fill: VZ.alpha(m[1], 0.25) });
              VZ.poly(ctx, pts.slice(1, -1), { stroke: m[1], width: 2, close: false });
              VZ.line(ctx, X(m[0]), base - h, X(m[0]), base + 6, { color: m[1], width: 1.5, dash: [3, 3] });
            });
            VZ.line(ctx, 10, base, s.w - 10, base, { color: C.axis, width: 1.5 });
            VZ.line(ctx, X(0), base + 7, X(1), base + 7, { color: C.ink, width: 2 });
            VZ.text(ctx, '1 point apart', X(0.5), base + 18, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, 'noise of the difference:', 8, 150, { size: 13, color: C.dim });
            VZ.text(ctx, VZ.fmt(sd, 2), s.w - 8, 150, { size: 15, mono: true, weight: 700, color: C.amber, align: 'right' });
            VZ.text(ctx, 'B comes out ahead:', 8, 174, { size: 13, color: C.dim });
            VZ.text(ctx, f1(100 * phi(-1 / sd)) + '%', s.w - 8, 174, { size: 15, mono: true, weight: 700, color: C.rose, align: 'right' });
          } });
      }
    }
  };
})());
