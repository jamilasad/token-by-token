/* Recaps of Week 32: Distillation and synthetic data.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w32-1'  knowledge distillation
     'w32-2'  soft targets and temperature
     'w32-3'  synthetic data generation
     'w32-4'  filtering and deduplication
     'w32-5'  model collapse and its guards
   Entry: { week: 'w32', hash: section id in lessons/w32-distillation-synthetic-data.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  return {
    'w32-1': {
      week: 'w32', hash: 'soft', short: 'Distillation', title: 'Knowledge distillation',
      points: [
        'The <b>teacher</b> is the larger model, already trained. The <b>student</b> is the small model that learns.',
        'A <b>hard label</b> names one right word. <b>Soft targets</b> are the probabilities of the teacher, one for every word.',
        '<b>Knowledge distillation</b> is training the student to match the outputs of the teacher.'
      ],
      caption: 'Which word follows “the cat sat on the”? Choose a wrong guess, and compare its credit on the two sheets.',
      fig: function (el) {
        /* the lesson's six words and the made-up scores of its teacher */
        var WORDS = ['mat', 'rug', 'sofa', 'floor', 'moon', 'seven'], P = VZ.softmax([6, 4.8, 4.1, 3.9, -0.5, -2]);
        function pv(v) { return v === 0 || v === 1 ? String(v) : v < 0.0005 ? '<0.001' : VZ.fmt(v, 3); }
        VZ.stage(el, { height: 216, testWidths: W, state: { g: 1 },
          controls: [{ type: 'seg', key: 'g', label: 'Guess', options: [[1, 'rug'], [2, 'sofa'], [5, 'seven']], value: 1 }],
          draw: function (ctx, s, st) {
            var g = +st.g, lw = 52, cw = (s.w - 12 - lw) / 2, xa = 6 + lw, xb = xa + cw, bw = cw - 58;
            VZ.text(ctx, 'hard label', xa, 14, { size: 13, weight: 700, color: C.green });
            VZ.text(ctx, 'teacher', xb, 14, { size: 13, weight: 700, color: C.blue });
            WORDS.forEach(function (w, i) {
              var y = 37 + i * 24;
              if (i === g) VZ.rrect(ctx, 2, y - 11, s.w - 4, 22, 6, { fill: VZ.alpha(C.violet, 0.14), stroke: C.violet, width: 1.5 });
              VZ.text(ctx, w, 10, y, { size: 13, weight: 650 });
              [[xa, i === 0 ? 1 : 0, C.green], [xb, P[i], C.blue]].forEach(function (c) {
                VZ.rrect(ctx, c[0], y - 6, bw, 12, 3, { fill: C.panel });
                if (c[1] > 0) VZ.rrect(ctx, c[0], y - 6, Math.max(2, bw * c[1]), 12, 3, { fill: c[2] });
                VZ.text(ctx, pv(c[1]), c[0] + bw + 6, y, { size: 12, mono: true, weight: 650 });
              });
            });
            VZ.text(ctx, 'credit for “' + WORDS[g] + '”', 6, 188, { size: 13, color: C.dim });
            VZ.text(ctx, 'hard label: 0', 6, 205, { size: 13.5, weight: 700, color: C.green });
            VZ.text(ctx, 'teacher: ' + (P[g] < 0.0005 ? 'less than 0.001' : pv(P[g])), s.w - 6, 205, { size: 13.5, weight: 700, color: C.blue, align: 'right' });
          } });
      }
    }
  };
})());
