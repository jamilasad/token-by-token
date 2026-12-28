/* Recaps of Research week 42: Interpretability I: looking inside.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'r42-1'  the residual stream view
     'r42-2'  logit lens
     'r42-3'  reading attention patterns
     'r42-4'  linear probes
     'r42-5'  activation patching
   Entry: { week: 'r42', hash: section id in lessons/r42-interpretability-1.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  var X = ['c', '4', 'a', '7', 'f', '1', 'h', '9', 'a'];   /* the example of the lesson; the last letter is the question */
  /* one row of nine cells, 8 px from both sides. o.fill(i), o.edge(i): a colour or null */
  function row(ctx, s, x, y, h, o) {
    var cw = (s.w - 12) / 9;
    x.forEach(function (t, i) {
      var f = (o && o.fill && o.fill(i)) || (i === 8 ? VZ.mix(C.panel, C.amber, 0.4) : C.panel), e = o && o.edge && o.edge(i);
      VZ.rrect(ctx, 6 + i * cw + 2, y, cw - 4, h, 5, { fill: f, stroke: e || null, width: 2.5 });
      VZ.text(ctx, t, 6 + (i + 0.5) * cw, y + h / 2 + 0.5, { size: 15, mono: true, weight: 700, align: 'center', color: VZ.on(f) });
    });
    return function (i) { return 6 + (i + 0.5) * cw; };
  }
  /* an arch from x1 to x2 that leaves y upwards (d < 0) or downwards (d > 0), with a head at x2 */
  function arch(ctx, x1, x2, y, d, o) {
    var p = [], k, u;
    for (k = 0; k <= 30; k++) { u = k / 30; p.push([x1 + (x2 - x1) * u, y + d * 4 * u * (1 - u)]); }
    VZ.poly(ctx, p, { stroke: o.color, width: o.width, dash: o.dash, close: false });
    VZ.arrow(ctx, p[28][0], p[28][1], p[30][0], p[30][1], { color: o.color, width: o.width, head: o.head || 7 });
  }

  return {
    'r42-3': {
      week: 'r42', hash: 'attention', short: 'Attention patterns', title: 'What an attention pattern shows',
      points: [
        'In an <b>attention pattern</b>, each row says <b>where one position took its information from</b>. Its weights add up to 1.',
        'A large weight suggests a story. <b>Delete the step</b> to test it.',
        'It shows where information <b>could</b> come from. <b>Only a change</b> shows what mattered.'
      ],
      caption: 'Choose what to delete in block 1, and watch the right answers.',
      fig: function (el) {
        VZ.stage(el, { height: 204, testWidths: W, state: { cut: 'none' },
          controls: [{ type: 'seg', key: 'cut', label: '', options: [['none', 'nothing'], ['last', 'last position'], ['digits', 'the digits']] }],
          draw: function (ctx, s, st) {
            var cl = st.cut === 'last', cd = st.cut === 'digits', y = 62, h = 28, b = y + h + 3, x = row(ctx, s, X, y, h, { edge: function (i) { return i === 3 && !cd ? C.green : null; } });
            VZ.text(ctx, cd ? 'block 2 no longer finds the right digit' : 'block 2: 98% on the right digit', s.w / 2, 13, { size: 13, weight: 600, align: 'center', color: cd ? C.rose : C.amber });
            if (!cd) arch(ctx, x(8), x(3), y - 3, -32, { color: C.amber, width: 3.5 });
            [1, 3, 5, 7].forEach(function (i) {
              arch(ctx, x(8), x(i), b, 14 + (8 - i) * 4.5, { color: cl ? C.rose : VZ.alpha(C.amber, 0.6), width: 1.5, dash: cl ? [3, 4] : null, head: 6 });
              arch(ctx, x(i), x(i - 1), b, 12, { color: cd ? C.rose : C.amber, width: 2.5, dash: cd ? [3, 3] : null, head: 6 });
              if (cd) VZ.text(ctx, '✗', (x(i) + x(i - 1)) / 2, b + 19, { size: 14, weight: 700, align: 'center', color: C.rose });
            });
            if (cl) VZ.text(ctx, '✗', x(6), b + 36, { size: 18, weight: 700, align: 'center', color: C.rose });
            VZ.text(ctx, 'block 1, deleted:', 8, 152, { size: 12, color: C.dim });
            VZ.text(ctx, cl ? 'at the last position' : cd ? 'at the digits' : 'nothing', 108, 152, { size: 12, weight: 700, color: cl || cd ? C.rose : C.dim });
            VZ.line(ctx, 8, 163, s.w - 8, 163, { color: C.grid, width: 1 });
            var v = cd ? 27 : 100, col = cd ? C.rose : C.green, bw = s.w - 16 - 52;
            VZ.text(ctx, 'right answers, 2,000 sequences', 8, 175, { size: 12, color: C.dim });
            VZ.rrect(ctx, 8, 185, bw, 14, 4, { fill: C.panel });
            VZ.rrect(ctx, 8, 185, bw * v / 100, 14, 4, { fill: col });
            VZ.text(ctx, v + '%', s.w - 8, 192, { size: 15, mono: true, weight: 700, align: 'right', color: col });
          } });
      }
    },

    'r42-4': {
      week: 'r42', hash: 'probes', short: 'Linear probe', title: 'A probe reads what is stored',
      points: [
        'A <b>linear probe</b> is a linear classifier trained to name a property from a state. You test it on <b>states that it did not see</b> in training.',
        'A probe may learn the task by itself. So train it on <b>random labels</b> too. The gap between the two results is its <b>selectivity</b>.',
        'A probe shows that a property is <b>present</b> and easy to read. It <b>never shows that the model uses it</b>.'
      ],
      caption: 'Choose the probe and compare its score on real letters with its score on random labels.',
      fig: function (el) {
        VZ.stage(el, { height: 180, testWidths: W, state: { big: 0 },
          controls: [{ type: 'seg', key: 'big', label: 'Probe', options: [[0, 'linear probe'], [1, 'larger probe']] }],
          draw: function (ctx, s, st) {
            var ctl = st.big ? 1 : 0.49, bw = s.w - 16 - 52, xa = 8 + bw * ctl, xb = 8 + bw;
            [['the real letter', 1, C.green, 14], ['random labels (control)', ctl, C.rose, 70]].forEach(function (m) {
              VZ.text(ctx, m[0], 8, m[3], { size: 13, weight: 700, color: m[2] });
              VZ.rrect(ctx, 8, m[3] + 12, bw, 24, 5, { fill: C.panel });
              VZ.rrect(ctx, 8, m[3] + 12, bw * m[1], 24, 5, { fill: m[2] });
              VZ.text(ctx, VZ.fmt(m[1], 2), s.w - 8, m[3] + 24, { size: 15, mono: true, weight: 700, align: 'right', color: m[2] });
            });
            var cx = 8 + bw * 0.125;
            VZ.line(ctx, cx, 23, cx, 53, { color: C.ink, width: 1.5, dash: [4, 4] }); VZ.line(ctx, cx, 79, cx, 112, { color: C.ink, width: 1.5, dash: [4, 4] });
            VZ.text(ctx, 'chance', cx + 5, 118, { size: 12, color: C.dim });
            if (!st.big) { VZ.line(ctx, xa, 134, xb, 134, { color: C.amber, width: 2.5 }); [xa, xb].forEach(function (v) { VZ.line(ctx, v, 127, v, 141, { color: C.amber, width: 2.5 }); }); }
            else VZ.line(ctx, xb, 127, xb, 141, { color: C.amber, width: 2.5 });
            VZ.text(ctx, 'selectivity ' + (st.big ? '0' : '0.51'), xb, 162, { size: 16, mono: true, weight: 700, align: 'right', color: C.amber });
            VZ.text(ctx, 'after attn 1', 8, 162, { size: 12, color: C.dim });
          } });
      }
    },

    'r42-5': {
      week: 'r42', hash: 'patching', short: 'Activation patching', title: 'Copy one state, watch the answer',
      points: [
        'A <b>clean</b> and a <b>corrupted</b> input differ in one respect and have different answers.',
        'Run the corrupted one again, with <b>one state overwritten</b> by the saved clean state.',
        '<b>Recovery</b> 0 means that the patch did nothing. Recovery 1 means that this state alone <b>brought the clean answer back</b>.'
      ],
      caption: 'The letters a and h changed places. Choose the clean state to copy.',
      fig: function (el) {
        var PICK = { d7: [[3], 0.29], both: [[3, 7], 1], last: [[8], 0] };
        VZ.stage(el, { height: 192, testWidths: W, state: { c: 'd7' },
          controls: [{ type: 'seg', key: 'c', label: '', options: [['d7', 'digit 7'], ['both', 'both digits'], ['last', 'last position']] }],
          draw: function (ctx, s, st) {
            var p = PICK[st.c][0], r = PICK[st.c][1], on = function (i) { return p.indexOf(i) >= 0; };
            var ok = VZ.mix(C.panel, C.blue, 0.55), bad = VZ.mix(C.panel, C.rose, 0.75);
            VZ.text(ctx, 'clean run, states after attn 1', 8, 11, { size: 12, color: C.blue, weight: 600 });
            var x = row(ctx, s, X, 22, 26, { fill: function () { return ok; }, edge: function (i) { return on(i) ? C.amber : null; } });
            VZ.text(ctx, 'corrupted run', 8, 62, { size: 12, color: C.rose, weight: 600 });
            row(ctx, s, ['c', '4', 'h', '7', 'f', '1', 'a', '9', 'a'], 84, 26, { fill: function (i) { return on(i) || [2, 3, 6, 7].indexOf(i) < 0 ? ok : bad; }, edge: function (i) { return on(i) ? C.amber : null; } });
            p.forEach(function (i) { VZ.arrow(ctx, x(i), 51, x(i), 82, { color: C.amber, width: 3, head: 9 }); });
            var x0 = 18, x1 = s.w - 18, y = 148, m = x0 + (x1 - x0) * r;
            VZ.text(ctx, 'recovery ' + VZ.fmt(r, 2), s.w / 2, 127, { size: 16, mono: true, weight: 700, align: 'center', color: C.amber });
            VZ.line(ctx, x0, y, x1, y, { color: C.axis, width: 4 });
            VZ.line(ctx, x0, y, m, y, { color: C.amber, width: 4 });
            VZ.circle(ctx, x0, y, 6, { fill: C.rose }); VZ.circle(ctx, x1, y, 6, { fill: C.blue });
            VZ.circle(ctx, m, y, 9, { fill: C.amber, stroke: C.bg, width: 2 });
            VZ.text(ctx, '0: corrupted', 8, 175, { size: 12.5, color: C.rose });
            VZ.text(ctx, '1: clean', s.w - 8, 175, { size: 12.5, color: C.blue, align: 'right' });
          } });
      }
    }
  };
})());
