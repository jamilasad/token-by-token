/* Recaps of Week 51: Capstone III: evaluate, write and present.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w51-1'  final evaluation
     'w51-2'  writing the report
     'w51-3'  figures that carry the result
     'w51-4'  demo and presentation
     'w51-5'  portfolio
   Entry: { week: 'w51', hash: section id in lessons/w51-capstone-evaluate-present.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  return {
    'w51-1': {
      week: 'w51', hash: 'protocol', short: 'Final evaluation', title: 'Fix the steps before the result',
      points: [
        'Before the final numbers, <b>freeze the code and the configs</b>. Use the <b>test set once</b>. A later change goes into the report.',
        'Give every method the <b>same seeds</b>, and compare them <b>seed by seed</b>.',
        'Report <b>four numbers</b>: the mean, the interval, the number of seeds and the worst run.'
      ],
      caption: 'Each line joins the two runs of one seed, at length 32. Choose the number of seeds.',
      fig: function (el) {
        var ROT = [0.993, 1.000, 0.905, 0.999, 1.000, 0.851, 1.000, 1.000], TAB = [0.526, 0.513, 0.516, 0.513, 0.513, 0.520, 0.518, 0.533], T = { 3: 4.303, 5: 2.776, 8: 2.365 };
        /* the factors and the rounding are those of the lesson. The mean of eight ends on a half and the lesson prints 0.968 */
        VZ.stage(el, { height: 198, testWidths: W, state: { n: 8 },
          controls: [{ type: 'seg', key: 'n', label: '', options: [[3, '3 seeds'], [5, '5 seeds'], [8, '8 seeds']] }],
          draw: function (ctx, s, st) {
            var n = +st.n, a = ROT.slice(0, n), mean = VZ.mean(a), sd = Math.sqrt(VZ.sum(a.map(function (v) { return (v - mean) * (v - mean); })) / (n - 1)), h = T[n] * sd / Math.sqrt(n), i, q = (s.w - 24) / 8;
            function Y(v) { return 34 + (1 - v) / 0.5 * 90; }
            VZ.poly(ctx, [[14, 7], [20, 13], [14, 19], [8, 13]], { fill: C.green });
            VZ.text(ctx, 'rotary', 26, 13.5, { size: 13, weight: 700, color: C.green });
            VZ.rect(ctx, 92, 8, 10, 10, { fill: C.blue });
            VZ.text(ctx, 'learned table', 108, 13.5, { size: 13, weight: 700, color: C.blue });
            for (i = 0; i < 8; i++) {
              var x = 12 + q * (i + 0.5), al = i < n ? 1 : 0.18, y = Y(ROT[i]), y2 = Y(TAB[i]);
              VZ.line(ctx, x, y + 7, x, y2 - 7, { color: C.axis, width: 1.5, alpha: al });
              VZ.poly(ctx, [[x, y - 6], [x + 6, y], [x, y + 6], [x - 6, y]], { fill: VZ.alpha(C.green, al) });
              VZ.rect(ctx, x - 5, y2 - 5, 10, 10, { fill: VZ.alpha(C.blue, al) });
            }
            VZ.text(ctx, 'rotary, mean and interval:', 8, 142, { size: 13, color: C.dim });
            VZ.text(ctx, (n === 8 ? '0.968' : VZ.fmt(mean, 3)) + ' ± ' + VZ.fmt(h, 3), 8, 163, { size: 17, mono: true, weight: 700, color: C.amber });
            VZ.text(ctx, n + ' seeds, worst run ' + VZ.fmt(Math.min.apply(null, a), 3), 8, 187, { size: 14, weight: 600 });
          } });
      }
    }
  };
})());
