/* Quick recaps of ideas from earlier weeks. A lesson lists the ones it needs in its "Before you start"
   flow (TBT.prereqs) and links to them from the text (<a data-recap="slope" href="...">). Each recap
   opens in the side panel with three short points, one small figure to play with, and a link to the
   full section. Keep every recap to what fits on one small screen.

   id: { week, hash (section id in that lesson), short (label on the flow), title, points: [html],
         caption (one sentence under the figure), fig: function (figureElement) } */
window.RECAPS = (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];   // recap figures live in a narrow panel: test them at panel widths
  function f(v, d) { return VZ.fmt(v, d == null ? 2 : d); }

  return {
    'weighted-sum': {
      week: 'w03', hash: 'dot', short: 'Weighted sum', title: 'Weighted sum (the dot product)',
      points: [
        'Take two lists of numbers. <b>Multiply each pair</b>, then <b>add</b> the results.',
        '\\(\\kw{w}\\cdot\\kx{x} = \\kw{w_1}\\kx{x_1} + \\kw{w_2}\\kx{x_2}\\). The answer is <b>one number</b>.',
        'A large <span class="k k-w">weight</span> lets its <span class="k k-x">input</span> count for more. A weight of 0 ignores it.'
      ],
      caption: 'Inputs are fixed at 2 and 3. Move the two weights and watch each product and the sum.',
      fig: function (el) {
        VZ.stage(el, { height: 190, testWidths: W, state: { w1: 1, w2: 0.5 },
          controls: [{ type: 'slider', key: 'w1', label: 'w₁', min: -2, max: 2, step: 0.1, value: 1, fmt: function (v) { return f(v, 1); } },
                     { type: 'slider', key: 'w2', label: 'w₂', min: -2, max: 2, step: 0.1, value: 0.5, fmt: function (v) { return f(v, 1); } }],
          draw: function (ctx, s, st) {
            var x = [2, 3], w = [st.w1, st.w2], p = [w[0] * x[0], w[1] * x[1]], mid = s.w * 0.56, sc = (s.w - mid - 16) / 6.2;
            [0, 1].forEach(function (i) {
              var y = 34 + i * 46;
              VZ.text(ctx, f(w[i], 1), 16, y, { size: 14, color: C.amber, mono: true, weight: 600 });
              VZ.text(ctx, '×', 58, y, { size: 14, color: C.dim });
              VZ.text(ctx, String(x[i]), 76, y, { size: 14, color: C.blue, mono: true, weight: 600 });
              VZ.text(ctx, '= ' + f(p[i], 1), 98, y, { size: 14, mono: true });
              VZ.line(ctx, mid, y - 14, mid, y + 14, { color: C.axis, width: 1 });
              VZ.rrect(ctx, p[i] >= 0 ? mid : mid + p[i] * sc, y - 9, Math.max(2, Math.abs(p[i]) * sc), 18, 4, { fill: p[i] >= 0 ? C.blue : C.rose });
            });
            VZ.line(ctx, 14, 112, s.w - 14, 112, { color: C.grid, width: 1 });
            VZ.text(ctx, 'sum', 16, 140, { size: 13, color: C.dim });
            VZ.text(ctx, f(p[0], 1) + ' + ' + f(p[1], 1) + ' = ' + f(p[0] + p[1], 1), 58, 140, { size: 15, mono: true, weight: 700, color: C.green });
          } });
      }
    },

    'slope': {
      week: 'w04', hash: 'slope', short: 'Slope', title: 'Slope (the derivative)',
      points: [
        'The slope answers one question: <b>if I nudge the input a little, how much does the output move?</b>',
        '<b>Positive</b> slope: the output goes up when the input goes up. <b>Negative</b> slope: it goes down.',
        'For the curve \\(y = x^2\\), the slope at \\(x\\) is \\(2x\\). At the bottom of the bowl the slope is 0.'
      ],
      caption: 'The curve is y = x². Move x and read the slope of the touching line.',
      fig: function (el) {
        VZ.stage(el, { height: 200, testWidths: W, state: { x: 1.5 },
          controls: [{ type: 'slider', key: 'x', label: 'x', min: -2.5, max: 2.5, step: 0.1, value: 1.5, fmt: function (v) { return f(v, 1); } }],
          draw: function (ctx, s, st) {
            var P = VZ.plot(ctx, { x: 4, y: 6, w: s.w - 8, h: s.h - 12 }, { xmin: -3, xmax: 3, ymin: -1, ymax: 9, yticks: [0, 4, 8] }), x = st.x, m = 2 * x;
            VZ.fn(ctx, P, function (v) { return v * v; }, { color: C.blue });
            VZ.fn(ctx, P, function (v) { return x * x + m * (v - x); }, { color: C.amber, width: 2 });
            VZ.circle(ctx, P.X(x), P.Y(x * x), 5, { fill: C.amber });
            VZ.label(ctx, 'slope = 2 × ' + f(x, 1) + ' = ' + f(m, 1), P.x + P.w - 6, P.y + 16, { align: 'right', color: C.amber, size: 12 });
          } });
      }
    },

    'chain': {
      week: 'w04', hash: 'chain', short: 'Chain rule', title: 'The chain rule',
      points: [
        'When one calculation feeds the next, a nudge at the start <b>passes through every link</b>.',
        'Each link <b>multiplies</b> the nudge by its own slope.',
        'So the total slope is <b>the slopes of the links multiplied together</b>.'
      ],
      caption: 'Two links: u = 3x, then y = u². Move x and see the two slopes and their product.',
      fig: function (el) {
        VZ.stage(el, { height: 190, testWidths: W, state: { x: 1 },
          controls: [{ type: 'slider', key: 'x', label: 'x', min: -2, max: 2, step: 0.1, value: 1, fmt: function (v) { return f(v, 1); } }],
          draw: function (ctx, s, st) {
            var x = st.x, u = 3 * x, y = u * u, bw = (s.w - 32 - 2 * 34) / 3, bx = [16, 16 + bw + 34, 16 + 2 * (bw + 34)], by = 26;
            [['x', f(x, 1), C.blue], ['u = 3x', f(u, 1), C.violet], ['y = u²', f(y, 1), C.green]].forEach(function (b, i) {
              VZ.rrect(ctx, bx[i], by, bw, 58, 8, { fill: C.panel, stroke: b[2], width: 1.5 });
              VZ.text(ctx, b[0], bx[i] + bw / 2, by + 20, { size: 12, color: C.dim, align: 'center' });
              VZ.text(ctx, b[1], bx[i] + bw / 2, by + 41, { size: 15, mono: true, weight: 700, align: 'center', color: b[2] });
              if (i < 2) VZ.arrow(ctx, bx[i] + bw + 5, by + 29, bx[i + 1] - 5, by + 29, { color: C.dim, head: 7 });
            });
            VZ.text(ctx, '× 3', bx[0] + bw + 17, by + 76, { size: 12.5, color: C.amber, align: 'center', weight: 600 });
            VZ.text(ctx, '× ' + f(2 * u, 1), bx[1] + bw + 17, by + 76, { size: 12.5, color: C.amber, align: 'center', weight: 600 });
            VZ.text(ctx, 'total slope = 3 × ' + f(2 * u, 1) + ' = ' + f(6 * u, 1), s.w / 2, by + 112, { size: 13.5, color: C.amber, align: 'center', weight: 700, mono: true });
            VZ.text(ctx, 'nudge x by 0.01 → y moves by about ' + f(0.06 * u, 2), s.w / 2, by + 136, { size: 12, color: C.dim, align: 'center' });
          } });
      }
    },

    'surprise': {
      week: 'w05', hash: 'cross-entropy', short: 'Surprise, −ln p', title: 'Surprise: the penalty −ln p',
      points: [
        'The model gives a chance \\(p\\) to <b>what really happened</b>.',
        'The penalty is \\(-\\ln p\\). If \\(p\\) is close to 1, the penalty is close to 0.',
        'If \\(p\\) is close to 0, the penalty is <b>very large</b>. Being sure and wrong costs the most.',
        '<b>Cross-entropy</b> is the average of this penalty over all the examples.'
      ],
      caption: 'Move p, the chance the model gave to what really happened, and read the penalty.',
      fig: function (el) {
        VZ.stage(el, { height: 200, testWidths: W, state: { p: 0.5 },
          controls: [{ type: 'slider', key: 'p', label: 'p', min: 0.01, max: 1, step: 0.01, value: 0.5, fmt: function (v) { return f(v, 2); } }],
          draw: function (ctx, s, st) {
            var P = VZ.plot(ctx, { x: 4, y: 6, w: s.w - 8, h: s.h - 12 }, { xmin: 0, xmax: 1, ymin: 0, ymax: 5, xticks: [0, 0.5, 1], yticks: [0, 2, 4] }), p = st.p, v = -Math.log(p);
            VZ.fn(ctx, P, function (q) { return -Math.log(Math.max(q, 0.004)); }, { color: C.rose, n: 200 });
            VZ.line(ctx, P.X(p), P.Y(0), P.X(p), P.Y(Math.min(v, 5)), { color: C.dim, width: 1, dash: [3, 3] });
            VZ.circle(ctx, P.X(p), P.Y(Math.min(v, 5)), 5, { fill: C.rose });
            VZ.label(ctx, '−ln ' + f(p, 2) + ' = ' + f(v, 2), P.x + P.w - 6, P.y + 16, { align: 'right', color: C.rose, size: 12 });
          } });
      }
    },

    'descent': {
      week: 'w06', hash: 'update', short: 'Step downhill', title: 'Gradient descent: step downhill',
      points: [
        'The slope tells which way is <b>uphill</b>. To make the loss smaller, step <b>the other way</b>.',
        '<b>new value = old value − learning rate × slope</b>',
        'A small learning rate is slow. A large one jumps over the bottom.'
      ],
      caption: 'The loss is a bowl with its bottom at 2. Press Step to move against the slope. Try a learning rate of 1.',
      fig: function (el) {
        VZ.stage(el, { height: 200, testWidths: W, state: { w: -1.5, lr: 0.2, n: 0 },
          controls: [{ type: 'button', label: 'Step', primary: true, onClick: function (st) { st.w = VZ.clamp(st.w - st.lr * 2 * (st.w - 2), -6, 10); st.n++; } },
                     { type: 'button', label: 'Reset', onClick: function (st) { st.w = -1.5; st.n = 0; } },
                     { type: 'slider', key: 'lr', label: 'Learning rate', min: 0.05, max: 1.05, step: 0.05, value: 0.2, fmt: function (v) { return f(v, 2); } }],
          draw: function (ctx, s, st) {
            var P = VZ.plot(ctx, { x: 4, y: 6, w: s.w - 8, h: s.h - 12 }, { xmin: -2.5, xmax: 6.5, ymin: 0, ymax: 20, yticks: [0, 10, 20] }), w = st.w, L = (w - 2) * (w - 2), g = 2 * (w - 2);
            VZ.fn(ctx, P, function (v) { return (v - 2) * (v - 2); }, { color: C.rose });
            VZ.circle(ctx, P.X(VZ.clamp(w, -2.5, 6.5)), P.Y(Math.min(L, 20)), 6, { fill: C.amber });
            VZ.label(ctx, 'slope ' + f(g, 1) + ' → step ' + f(-st.lr * g, 2), P.x + P.w - 6, P.y + 16, { align: 'right', color: C.amber, size: 12 });
            VZ.text(ctx, 'steps taken: ' + st.n, P.x + 8, P.y + 16, { size: 11.5, color: C.dim });
          } });
      }
    }
  };
})();
