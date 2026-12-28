/* Recaps of Research week 48: Frontiers and choosing a problem.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'r48-1'  continual learning and memory
     'r48-2'  data and sample efficiency
     'r48-3'  agents and long horizons
     'r48-4'  choosing a tractable problem
     'r48-5'  writing a proposal
   Entry: { week: 'r48', hash: section id in lessons/r48-frontiers.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  return {
    'r48-4': {
      week: 'r48', hash: 'choosing', short: 'Tractable problem', title: 'Cut the question until it fits',
      points: [
        'A <b>tractable</b> problem has a first experiment that you can describe and run this week.',
        'Cut a wide question to <b>one model, one data pair, one change, one number</b>. The rest goes “for later”.',
        'Name a <b>result that would prove you wrong</b>. “Replaying 1% recovers at least half” fails with every result under 0.5.'
      ],
      caption: 'One square is one run. Move the cuts.',
      fig: function (el) {
        VZ.stage(el, { height: 192, testWidths: W, state: { k: 4 },
          controls: [{ type: 'slider', key: 'k', label: 'Cuts', min: 0, max: 4, step: 1, value: 4 }],
          draw: function (ctx, s, st) {
            var k = Math.round(st.k), m = k > 0 ? 1 : 4, d = k > 1 ? 1 : 3, c = k > 2 ? 2 : 6, runs = m * d * c * 3, i;
            var ROWS = [['4 models', '1 model'], ['3 data pairs', '1 data pair'], ['6 remedies', 'replay or not'], ['every number', '1 number']];
            var bw = (s.w - 16 - 6) / 2;
            ROWS.forEach(function (r, j) {
              var on = j < k, x = 8 + (j % 2) * (bw + 6), y = 6 + Math.floor(j / 2) * 34;
              VZ.rrect(ctx, x, y, bw, 28, 6, { fill: VZ.mix(C.bg, on ? C.green : C.rose, 0.18), stroke: on ? C.green : C.rose, width: 1.5 });
              VZ.text(ctx, r[on ? 1 : 0], x + bw / 2, y + 14.5, { size: 13, weight: 700, align: 'center' });
            });
            VZ.text(ctx, m + ' × ' + d + ' × ' + c + ' × 3 seeds =', 8, 90, { size: 14, mono: true });
            VZ.text(ctx, runs + ' runs', s.w - 8, 90, { size: 16, mono: true, weight: 700, align: 'right', color: k > 1 ? C.green : C.rose });
            var cols = 27, q = (s.w - 16) / cols, qh = Math.min(q, 10.5);
            for (i = 0; i < 216; i++) VZ.rrect(ctx, 8 + (i % cols) * q, 106 + Math.floor(i / cols) * qh, q - 2, qh - 2, 2, { fill: i < runs ? (k > 1 ? C.green : C.rose) : C.panel });
          } });
      }
    }
  };
})());
