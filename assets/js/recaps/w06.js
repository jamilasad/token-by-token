/* Recaps of Week 6: Optimization: gradient descent.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w06-1'  loss surfaces
     'w06-2'  the update rule and learning rate
     'w06-3'  stochastic gradient descent
     'w06-4'  momentum
     'w06-5'  Adam in outline
   Entry: { week: 'w06', hash: section id in lessons/w06-gradient-descent.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* two decimals with a real minus sign */
  function n2(v) { var t = Math.abs(v).toFixed(2); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function par(t) { return t.charAt(0) === '−' ? '(' + t + ')' : t; }
  /* one line of text in several colours, from x to the right */
  function seq(ctx, parts, x, y, size) {
    parts.forEach(function (p) {
      var o = { size: size, weight: p[2] || 600, color: p[1] || C.ink, mono: true };
      VZ.text(ctx, p[0], x, y, o); x += VZ.measure(ctx, p[0], o);
    });
  }

  return {
    'w06-2': {
      week: 'w06', hash: 'update', short: 'Update rule', title: 'The update rule',
      points: [
        'New value = old value − learning rate × <span class="k k-w">slope</span>: \\(\\kx{w} \\leftarrow \\kx{w} - \\eta\\,\\kw{L\'(w)}\\). This is <b>gradient descent</b>.',
        '<b>Step against the slope:</b> that is downhill. Near the bottom the slope is smaller, so the steps get shorter by themselves.',
        '<b>Learning rate</b> η too small: it needs very many steps. Too large: it jumps over the bottom, and can land higher each time (<b>divergence</b>).'
      ],
      caption: 'Press Step. A new learning rate starts again at w\u00a0=\u00a0−1 and takes three steps.',
      fig: function (el) {
        var RATES = [0.02, 0.1, 0.3, 0.5, 0.9, 1, 1.05];
        function f(w) { return (w - 2) * (w - 2) + 1; }
        VZ.stage(el, { height: 218, testWidths: W, state: { r: 1, n: 3 },
          onChange: function (key, v, st) { if (key === 'r') st.n = 3; },
          controls: [{ type: 'button', label: 'Step', primary: true, onClick: function (st) { st.n = st.n >= 10 ? 0 : st.n + 1; } },
                     { type: 'slider', key: 'r', label: 'Learning rate η', min: 0, max: 6, step: 1, value: 1, fmt: function (v) { return String(RATES[Math.round(v)]); } }],
          draw: function (ctx, s, st) {
            var lr = RATES[Math.round(st.r)], p = [-1], i;
            for (i = 0; i < st.n; i++) p.push(p[i] - lr * 2 * (p[i] - 2));
            var w = p[st.n], g = 2 * (w - 2), next = w - lr * g;
            seq(ctx, [['step ' + st.n + ':  '], ['w = ' + n2(w), C.blue, 700], [',  '], ['loss ' + n2(f(w)), C.rose, 700]], 8, 15, 12.5);
            seq(ctx, [['next: ', C.dim], [n2(w), C.blue, 700], [' − ' + lr + ' × '], [par(n2(g)), C.amber, 700], [' = '], [n2(next), C.blue, 700]], 8, 34, 12);
            var P = VZ.plot(ctx, { x: 4, y: 46, w: s.w - 8, h: 168 }, { xmin: -4, xmax: 8, ymin: 0, ymax: 40, xlabel: 'parameter w', ylabel: 'loss', xticks: [-4, -2, 0, 2, 4, 6, 8], yticks: [0, 10, 20, 30, 40], xfmt: function (v) { return (v < 0 ? '−' : '') + Math.abs(v); } });
            ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
            VZ.line(ctx, P.X(2), P.Y(1), P.X(2), P.Y(24), { color: C.green, width: 1.5, dash: [4, 4] });
            VZ.fn(ctx, P, f, { color: C.ink, width: 2.4, n: 200 });
            for (i = 0; i < st.n; i++) VZ.line(ctx, P.X(p[i]), P.Y(f(p[i])), P.X(p[i + 1]), P.Y(f(p[i + 1])), { color: C.blue, width: 1.5, dash: [3, 3] });
            for (i = 0; i < st.n; i++) VZ.circle(ctx, P.X(p[i]), P.Y(f(p[i])), 3.5, { fill: C.blue, alpha: 0.7 });
            /* the slope under your feet: a short piece of the touching line */
            var dx = P.X(1) - P.X(0), dy = (P.Y(1) - P.Y(0)) * g, len = Math.sqrt(dx * dx + dy * dy), ux = dx / len * 28, uy = dy / len * 28, px = P.X(w), py = P.Y(f(w));
            VZ.line(ctx, px - ux, py - uy, px + ux, py + uy, { color: C.amber, width: 3 });
            VZ.circle(ctx, px, py, 6.5, { fill: C.blue, stroke: C.ink, width: 1.5 });
            ctx.restore();
            VZ.label(ctx, 'bottom: w = 2, loss 1', P.X(2), P.Y(30), { size: 12, color: C.green, align: 'center', fill: C.bg });
            if (w < -4 || w > 8 || f(w) > 40) VZ.label(ctx, 'w has left the chart', P.X(2), P.Y(37), { size: 12, color: C.rose, align: 'center', fill: C.bg });
          } });
      }
    },

    'w06-3': {
      week: 'w06', hash: 'sgd', short: 'Small batches', title: 'Stochastic gradient descent',
      points: [
        'An exact step looks at all the data. A <b>mini-batch</b> is a few examples drawn at random. Their gradient is a cheap, noisy estimate.',
        'It is <b>right on average</b>. Its error shrinks with √B, where B is the batch size: 4 times the work gives half the error.',
        'Gradient descent with random batches is <b>SGD</b>. Many cheap rough steps beat a few exact ones.'
      ],
      caption: 'Choose a batch size, and see how far an estimate usually lands from the exact arrow.',
      fig: function (el) {
        var ERR = { 1: '6.50', 4: '3.25', 16: '1.63', 64: '0.81' };
        VZ.stage(el, { height: 196, testWidths: W, state: { B: 4 },
          controls: [{ type: 'seg', key: 'B', label: 'Batch size B', options: [[1, '1'], [4, '4'], [16, '16'], [64, '64']] }],
          draw: function (ctx, s, st) {
            var B = +st.B, u = 10, x0 = 8 + Math.max(0, (s.w - 300) / 2), y0 = 10;
            function X(v) { return x0 + (v + 11) * u; }
            function Y(v) { return y0 + (10 - v) * u; }
            VZ.line(ctx, X(-11), Y(0), X(4.5), Y(0), { color: C.axis, width: 1 });
            VZ.line(ctx, X(0), Y(-4.5), X(0), Y(10), { color: C.axis, width: 1 });
            var R = 6.5 / Math.sqrt(B) * u;
            VZ.circle(ctx, X(-3.45), Y(2.8), R, { fill: VZ.alpha(C.amber, 0.16), stroke: C.amber, width: 2 });
            VZ.arrow(ctx, X(0), Y(0), X(-3.45), Y(2.8), { color: C.white, width: 3, head: 10 });
            VZ.text(ctx, 'across: slope for w', x0, 167, { size: 11, color: C.dim });
            VZ.text(ctx, 'up: slope for b', x0, 182, { size: 11, color: C.dim });
            var lx = x0 + 168;
            VZ.text(ctx, 'exact arrow', lx, 20, { size: 12, weight: 700, color: C.white });
            VZ.text(ctx, '(−3.45, 2.80)', lx, 37, { size: 11.5, mono: true, color: C.white });
            VZ.text(ctx, 'typical error', lx, 68, { size: 12, weight: 700, color: C.amber });
            VZ.text(ctx, '(the ring)', lx, 85, { size: 11.5, color: C.amber });
            VZ.text(ctx, '6.50 ÷ √' + B, lx, 105, { size: 12, mono: true, color: C.amber });
            VZ.text(ctx, '= ' + ERR[B], lx, 123, { size: 14, weight: 700, mono: true, color: C.amber });
            VZ.text(ctx, 'work: ' + B + (B === 1 ? ' example' : ' examples'), lx, 153, { size: 11.5 });
          } });
      }
    },

    'w06-5': {
      week: 'w06', hash: 'adam', short: 'Adam', title: 'The Adam optimizer',
      points: [
        'Adam keeps two running averages for each parameter: \\(\\kt{m}\\) of its gradients, and \\(\\kt{v}\\) of their squares.',
        'It divides the mean by the usual size. The hats correct the start at 0:<br>\\({\\kx{w} \\leftarrow \\kx{w} - \\eta\\,\\dfrac{\\kt{\\hat m}}{\\sqrt{\\kt{\\hat v}} + \\epsilon}}\\)',
        'So every parameter gets a step of similar size, about the <b>learning rate</b> η or less, however large its gradient is.'
      ],
      caption: 'Learning rate 0.1, first step. Compare plain descent with Adam.',
      fig: function (el) {
        VZ.stage(el, { height: 184, testWidths: W, state: { m: 'adam' },
          controls: [{ type: 'seg', key: 'm', label: 'Method', options: [['plain', 'Plain descent'], ['adam', 'Adam']] }],
          draw: function (ctx, s, st) {
            var adam = st.m === 'adam', col = adam ? C.violet : C.blue, X0 = 14, u = (s.w - 30) / 2.05;
            [['A', '0.02', adam ? 0.1 : 0.002, 16, '0.002'], ['B', '20', adam ? 0.1 : 2, 90, '2']].forEach(function (k) {
              var y = k[3], v = k[2], X = X0 + v * u;
              seq(ctx, [['knob ' + k[0] + ': gradient ', C.dim], [k[1], C.amber, 700]], 8, y, 12.5);
              /* the step of the other method, as a number on the same row */
              VZ.text(ctx, adam ? 'plain: ' + k[4] : 'Adam: 0.1', s.w - 8, y, { size: 11.5, mono: true, color: adam ? C.blue : C.violet, align: 'right' });
              VZ.line(ctx, X0, y + 24, X0 + 2 * u, y + 24, { color: C.axis, width: 1.5 });
              VZ.line(ctx, X0, y + 17, X0, y + 31, { color: C.dim, width: 1.5 });
              VZ.line(ctx, X0, y + 24, X, y + 24, { color: col, width: 4 });
              VZ.circle(ctx, X, y + 24, 6, { fill: col });
              seq(ctx, [['step = 0.1 × ' + k[1] + (adam ? ' ÷ ' + k[1] : '') + ' = ', C.ink], [String(v), col, 700]], 8, y + 48, 12.5);
            });
            VZ.text(ctx, 'both lines use the same scale', s.w / 2, 168, { size: 11.5, color: C.dim, align: 'center' });
          } });
      }
    }
  };
})());
