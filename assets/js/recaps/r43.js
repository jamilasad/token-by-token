/* Recaps of Research week 43: Interpretability II: features and circuits.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'r43-1'  superposition
     'r43-2'  sparse autoencoders
     'r43-3'  induction heads
     'r43-4'  circuits
     'r43-5'  steering with feature directions
   Entry: { week: 'r43', hash: section id in lessons/r43-interpretability-2.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  var LET = ['e', 't', 'f', 'c', 'd', 'r', 'l', 's'];   /* the block of the lesson's example: it repeats */

  return {
    'r43-3': {
      week: 'r43', hash: 'induction', short: 'Induction head', title: 'Find the earlier copy',
      points: [
        'An <b>induction head</b> follows one rule: find an earlier copy of the current token, and <b>predict the token that came after it</b>.',
        'It needs two heads. Layer 1 <b>labels each position with the token before it</b>.',
        'The head in layer 2 <b>looks for the label that equals the current token</b>, and copies what stands there.'
      ],
      caption: 'Move the current position and see where layer 2 looks and what it copies.',
      fig: function (el) {
        VZ.stage(el, { height: 188, testWidths: W, state: { t: 11 },
          controls: [{ type: 'slider', key: 't', label: 'Current position', min: 9, max: 15, step: 1, value: 11, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var i = st.t - 9, cw = (s.w - 12) / 8, h = 30, y1 = 24, y2 = 116;
            function mid(j) { return 6 + (j + 0.5) * cw; }
            VZ.text(ctx, 'first copy', 8, 11, { size: 12, color: C.dim });
            VZ.text(ctx, 'second copy', 8, y2 + h + 14, { size: 12, color: C.dim });
            [y1, y2].forEach(function (y, r) {
              LET.forEach(function (ch, j) {
                var now = r === 1 && j === i, src = r === 0 && j === i + 1, next = r === 1 && j === i + 1;
                var f = now ? VZ.mix(C.panel, C.blue, 0.6) : src ? VZ.mix(C.panel, C.amber, 0.45) : C.panel;
                VZ.rrect(ctx, mid(j) - cw / 2 + 2, y, cw - 4, h, 5, { fill: f, stroke: next ? C.green : src ? C.amber : null, width: 2.5, alpha: r === 1 && j > i + 1 ? 0.45 : 1 });
                VZ.text(ctx, ch, mid(j), y + h / 2 + 0.5, { size: 15, mono: true, weight: 700, align: 'center', color: VZ.on(f), alpha: r === 1 && j > i + 1 ? 0.45 : 1 });
              });
            });
            var tx = VZ.clamp(mid(i + 1), 62, s.w - 62);
            VZ.label(ctx, 'label: after ' + LET[i], tx, y1 + h + 15, { align: 'center', color: C.blue, stroke: C.blue });
            VZ.arrow(ctx, mid(i), y2 - 4, mid(i + 1), y1 + h + 29, { color: C.amber, width: 3, head: 10 });
            VZ.text(ctx, 'copies ' + LET[i + 1], s.w - 8, y2 + h + 14, { size: 15, mono: true, weight: 700, align: 'right', color: C.green });
          } });
      }
    },

    'r43-4': {
      week: 'r43', hash: 'circuits', short: 'Circuit', title: 'Two heads make a circuit',
      points: [
        'In a head, <b>queries and keys</b> decide where it looks. <b>Values and the output matrix</b> decide what it copies.',
        'When one head <b>reads what another head wrote</b>, the two heads <b>compose</b>. Together they are a circuit.',
        'A finished explanation has <b>four parts</b>: a rule in words, the parts that carry it out, a change that tests it, and the weights.'
      ],
      caption: 'Choose what to remove and watch the loss.',
      fig: function (el) {
        var LOSS = [0.01, 6.15, 3.45];
        VZ.stage(el, { height: 184, testWidths: W, state: { cut: 0 },
          controls: [{ type: 'seg', key: 'cut', label: '', options: [[0, 'nothing'], [1, 'layer 1'], [2, 'layer 2']] }],
          draw: function (ctx, s, st) {
            var c = st.cut, gap = 76, bw = (s.w - 16 - gap) / 2, x2 = 8 + bw + gap;
            [[1, 8, 'writes a label'], [2, x2, 'reads it, copies']].forEach(function (b) {
              var off = c === b[0];
              VZ.rrect(ctx, b[1], 10, bw, 56, 8, { fill: off ? C.bg : C.panel, stroke: off ? C.rose : C.violet, width: 2, dash: off ? [4, 4] : null });
              VZ.text(ctx, 'layer ' + b[0], b[1] + bw / 2, 28, { size: 14, weight: 700, align: 'center', color: off ? C.dim : C.ink });
              VZ.text(ctx, off ? '✗ removed' : c === 1 && b[0] === 2 ? 'finds no label' : b[2], b[1] + bw / 2, 49, { size: 12, align: 'center', color: off ? C.rose : C.dim });
            });
            var mx = 8 + bw + gap / 2;
            VZ.arrow(ctx, 8 + bw + 4, 52, x2 - 4, 52, { color: c ? C.faint : C.blue, width: 2.5, head: 8, dash: c ? [4, 4] : null });
            VZ.label(ctx, c === 1 ? 'no label' : 'after f', mx, 27, { align: 'center', color: c === 1 ? C.rose : C.blue, stroke: c === 1 ? C.rose : C.blue });
            var bx = 8, full = s.w - 16 - 52, gx = bx + full * 3.18 / 6.5, col = c ? C.rose : C.green;
            VZ.text(ctx, 'loss on repeated tokens', bx, 100, { size: 13, weight: 700 });
            VZ.rrect(ctx, bx, 118, full, 26, 5, { fill: C.panel });
            VZ.rrect(ctx, bx, 118, Math.max(3, full * LOSS[c] / 6.5), 26, 5, { fill: col });
            VZ.text(ctx, VZ.fmt(LOSS[c], 2), s.w - 8, 131, { size: 16, mono: true, weight: 700, align: 'right', color: col });
            VZ.line(ctx, gx, 112, gx, 154, { color: C.ink, width: 1.5, dash: [4, 4] });
            VZ.text(ctx, 'guessing 3.18', gx, 170, { size: 12.5, align: 'center', color: C.dim });
          } });
      }
    }
  };
})());
