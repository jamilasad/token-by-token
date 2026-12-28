/* Recaps of Week 49: Capstone I: scope and plan.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w49-1'  project menus for both paths
     'w49-2'  scoping to four weeks
     'w49-3'  baseline first
     'w49-4'  definition of done
     'w49-5'  risk list
   Entry: { week: 'w49', hash: section id in lessons/w49-capstone-plan.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  return {
    'w49-3': {
      week: 'w49', hash: 'baseline', short: 'Baseline first', title: 'Build the baseline first',
      points: [
        'A <b>baseline</b> is the simplest reasonable method for your task. Build it first.',
        'Use two: a <b>floor</b> with no intelligence, and the <b>simple method</b> that a sensible person would try first.',
        'The floor <b>checks your metric</b>. The simple method gives your number its meaning.'
      ],
      caption: 'Choose a run and read its score.',
      fig: function (el) {
        var KW = [1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1];
        VZ.stage(el, { height: 180, testWidths: W, state: { r: 'floor' },
          controls: [{ type: 'seg', key: 'r', label: 'Run', options: [['floor', 'Floor'], ['kw', 'Keyword search'], ['bad', 'Broken metric']] }],
          draw: function (ctx, s, st) {
            var bad = st.r === 'bad', kw = st.r === 'kw', top = bad ? 12 : 3, hits = 0, i, bw = (s.w - 16) / 12, mw = (s.w - 16) / 14, col = bad ? C.rose : C.violet;
            VZ.text(ctx, bad ? 'the metric counts all 12 passages' : 'the metric counts 3 of 12 passages', 8, 13, { size: 13, weight: 700, color: col });
            for (i = 0; i < 12; i++) VZ.rrect(ctx, 8 + i * bw + 1.5, 24, bw - 3, 22, 3, { fill: i < top ? VZ.mix(C.bg, col, 0.5) : C.panel, stroke: i < top ? col : C.grid, width: 1.5 });
            VZ.text(ctx, 'one mark for each question', 8, 66, { size: 12, color: C.dim });
            for (i = 0; i < 14; i++) {
              var hit = bad || (kw ? KW[i] === 1 : i < 5), x = 8 + i * mw + mw / 2, y = 88, r = Math.min(9, mw / 2 - 1.5);
              if (hit) { hits++; VZ.rrect(ctx, x - r, y - r, 2 * r, 2 * r, 3, { fill: bad ? C.rose : C.green }); }
              else { VZ.line(ctx, x - r * 0.6, y - r * 0.6, x + r * 0.6, y + r * 0.6, { color: C.rose, width: 2 }); VZ.line(ctx, x + r * 0.6, y - r * 0.6, x - r * 0.6, y + r * 0.6, { color: C.rose, width: 2 }); }
            }
            VZ.text(ctx, hits + ' of 14 = ' + VZ.fmt(hits / 14, 2), s.w / 2, 128, { size: 22, mono: true, weight: 700, align: 'center', color: col });
            VZ.text(ctx, bad ? 'This score cannot be true.' : kw ? 'It sorts by shared words.' : 'It never reads the question.', s.w / 2, 162, { size: 13, align: 'center', color: bad ? C.rose : C.dim });
          } });
      }
    },

    'w49-4': {
      week: 'w49', hash: 'done', short: 'Definition of done', title: 'Say when you are finished',
      points: [
        'A <b>definition of done</b> is a list of statements that are true or false on the last day. A stranger can check each one.',
        'A product sets a <b>threshold</b>, such as 34 of 40. A research project sets the <b>evidence</b>: seeds, comparisons and an interval.',
        'Write the metric before the method, and <b>freeze the test set</b> on the same day.'
      ],
      caption: 'Move your result in each project.',
      fig: function (el) {
        VZ.stage(el, { height: 160, testWidths: W, state: { p: 'h', n: 33 },
          controls: [{ type: 'seg', key: 'p', label: 'Project', options: [['h', 'Handbook'], ['r', 'Positions']] },
            { type: 'slider', key: 'n', label: 'Your result', min: 20, max: 40, step: 1, value: 33, fmt: function () { return ''; } }],
          draw: function (ctx, s, st) {
            var n = Math.round(st.n), pr = st.p === 'h', done = !pr || n >= 34, x0 = 12, w = s.w - 24, i;
            function X(v) { return x0 + w * v / 40; }
            if (pr) {
              VZ.text(ctx, n + ' of 40 right', x0, 18, { size: 16, mono: true, weight: 700, color: C.blue });
              VZ.rrect(ctx, x0, 42, w, 26, 5, { fill: C.panel });
              VZ.rrect(ctx, x0, 42, X(n) - x0, 26, 5, { fill: done ? C.green : C.rose });
              VZ.line(ctx, X(34), 34, X(34), 76, { color: C.amber, width: 3 });
              VZ.text(ctx, 'needed: 34', X(34), 88, { size: 13, weight: 700, align: 'center', color: C.amber });
            } else {
              var m = x0 + w * (0.16 + 0.68 * (n - 20) / 20), h = w * 0.11;
              VZ.text(ctx, '5 seeds and their interval', x0, 18, { size: 14, weight: 700, color: C.blue });
              VZ.line(ctx, x0, 55, x0 + w, 55, { color: C.axis, width: 1.5 });
              VZ.line(ctx, m - h, 55, m + h, 55, { color: C.amber, width: 3 });
              VZ.line(ctx, m - h, 45, m - h, 65, { color: C.amber, width: 3 }); VZ.line(ctx, m + h, 45, m + h, 65, { color: C.amber, width: 3 });
              for (i = 0; i < 5; i++) VZ.circle(ctx, m + h * [-0.7, -0.35, 0.05, 0.4, 0.75][i], 55, 4, { fill: C.blue });
              VZ.text(ctx, 'worse', x0, 82, { size: 12, color: C.dim }); VZ.text(ctx, 'better', x0 + w, 82, { size: 12, color: C.dim, align: 'right' });
            }
            VZ.text(ctx, done ? '✓ done' : '✗ not done', s.w / 2, 118, { size: 22, weight: 700, align: 'center', color: done ? C.green : C.rose });
            VZ.text(ctx, pr ? (done ? 'It reaches the threshold.' : 'It is under the threshold.') : 'wherever the interval lies', s.w / 2, 145, { size: 13, align: 'center', color: C.dim });
          } });
      }
    },

    'w49-5': {
      week: 'w49', hash: 'risks', short: 'Risk list', title: 'Sort your risks, test the top',
      points: [
        'List five <b>risks</b>: things that may happen and would hurt.',
        'Give each one a <b>likelihood</b> and an <b>impact</b> from 1 to 5. Sort the list by likelihood times impact.',
        'Test the top risk in the <b>first two days</b>. Write down when you will change course.'
      ],
      caption: 'Move risk D and watch the list.',
      fig: function (el) {
        VZ.stage(el, { height: 196, testWidths: W, state: { L: 2, I: 3 },
          controls: [{ type: 'slider', key: 'L', label: 'D: likelihood', min: 1, max: 5, step: 1, value: 2 },
            { type: 'slider', key: 'I', label: 'D: impact', min: 1, max: 5, step: 1, value: 3 }],
          draw: function (ctx, s, st) {
            var R = [['A', 4, 5, 'too easy'], ['B', 3, 4, 'seed noise'], ['C', 3, 5, 'rotary bug'], ['D', Math.round(st.L), Math.round(st.I), 'slow runs'], ['E', 4, 4, 'late paper']];
            var side = Math.min(160, s.w - 142), c = side / 5, x0 = 30, y0 = 6, i, l, cell = {};
            for (i = 1; i <= 5; i++) for (l = 1; l <= 5; l++) VZ.rrect(ctx, x0 + (l - 1) * c + 1, y0 + (5 - i) * c + 1, c - 2, c - 2, 4, { fill: VZ.mix(C.panel, i * l >= 15 ? C.rose : i * l >= 8 ? C.amber : C.green, 0.1 + 0.4 * i * l / 25) });
            VZ.text(ctx, 'likelihood →', x0 + side / 2, y0 + side + 16, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, 'impact →', 15, y0 + side / 2, { size: 12, color: C.dim, align: 'center', rotate: -Math.PI / 2 });
            R.forEach(function (r) { var q = r[1] + ',' + r[2]; (cell[q] = cell[q] || []).push(r); });
            Object.keys(cell).forEach(function (q) {
              cell[q].forEach(function (r, m) {
                var two = cell[q].length > 1, x = x0 + (r[1] - 1) * c + c * (two ? (m + 0.5) / 2 : 0.5), y = y0 + (5 - r[2]) * c + c / 2, d = r[0] === 'D';
                VZ.circle(ctx, x, y, two ? 8 : 10, { fill: d ? C.amber : C.ink, stroke: C.bg, width: 1.5 });
                VZ.text(ctx, r[0], x, y + 0.5, { size: 12, weight: 700, color: C.bg, align: 'center' });
              });
            });
            var X = x0 + side + 9;
            R.slice().sort(function (a, b) { return b[1] * b[2] - a[1] * a[2] || (a[0] < b[0] ? -1 : 1); }).forEach(function (r, k) {
              var p = r[1] * r[2], y = 22 + k * 32, d = r[0] === 'D';
              VZ.text(ctx, String(p), X + 18, y, { size: 14, mono: true, weight: 700, align: 'right', color: p >= 15 ? C.rose : p >= 8 ? C.amber : C.green });
              VZ.text(ctx, r[0] + ' ' + r[3], X + 24, y, { size: 12, weight: d ? 700 : 500, color: d ? C.amber : C.ink });
            });
          } });
      }
    }
  };
})());
