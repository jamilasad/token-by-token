/* Recaps of Week 25: Compute and scaling laws.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w25-1'  GPU memory arithmetic
     'w25-2'  FLOPs and training cost
     'w25-3'  data-parallel training
     'w25-4'  power-law scaling of loss
     'w25-5'  compute-optimal model size
   Entry: { week: 'w25', hash: section id in lessons/w25-compute-scaling.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function commas(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  /* a number with a real minus sign, two decimals */
  function n2(v) { var t = VZ.fmt(Math.abs(v), 2); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* pieces of text on one line, centred on cx: [[text, color, weight], ...] */
  function line(ctx, parts, cx, y, size) {
    var x = cx - VZ.sum(parts.map(function (p) { return VZ.measure(ctx, p[0], { size: size, weight: p[2] || 500 }); })) / 2;
    parts.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, { size: size, weight: p[2] || 500, color: p[1] || C.ink }); });
  }

  return {
    'w25-1': {
      week: 'w25', hash: 'memory', short: 'GPU memory', title: 'GPU memory arithmetic',
      points: [
        'To <b>run</b> a model in 16-bit, count <b>2 bytes</b> for each parameter. So 7 billion parameters take 14 GB.',
        'To <b>train</b> it in 32-bit, count <b>16 bytes</b>: weights 4, gradients 4, and the two averages of AdamW 8. That is 112 GB.',
        'Then add the <b>activations</b>. They grow with the batch. A smaller <b>micro-batch</b> shrinks them, but not the other three parts.'
      ],
      caption: 'Switch between running and training, and move the size of the model. The white line is one GPU with 80 GB.',
      fig: function (el) {
        /* the lesson's estimate: width = 64 × layers, 16-bit activations, 8,192 tokens in each micro-batch */
        function act(p) { var L = Math.max(1, Math.round(Math.pow(p * 1e9 / 49152, 1 / 3))); return 16 * L * (64 * L) * 8192 * 2 / 1e9; }
        function gb(v) { return commas(v) + ' GB'; }
        VZ.stage(el, { height: 220, testWidths: W, state: { mode: 'train', p: 7 },
          controls: [{ type: 'seg', key: 'mode', label: 'The model has to', options: [['run', 'run'], ['train', 'train']], value: 'train' },
                     { type: 'slider', key: 'p', label: 'Parameters', min: 1, max: 20, step: 1, value: 7, fmt: function (v) { return v + ' billion'; } }],
          draw: function (ctx, s, st) {
            var p = st.p, train = st.mode === 'train', x0 = 8, w = s.w - 16;
            var rows = train ? [['weights', '4 × ' + p + ' billion', 4 * p, C.amber], ['gradients', '4 × ' + p + ' billion', 4 * p, C.orange], ['two averages', '8 × ' + p + ' billion', 8 * p, C.violet], ['activations', '8,192 tokens', act(p), C.blue]]
              : [['weights', '2 × ' + p + ' billion', 2 * p, C.amber]];
            var sum = VZ.sum(rows.map(function (r) { return r[2]; })), top = Math.max(170, sum * 1.04), gx = x0 + 80 / top * w, x = x0, fits = sum <= 80;
            VZ.text(ctx, 'one GPU: 80 GB', VZ.clamp(gx, x0 + 52, x0 + w - 52), 15, { size: 12.5, weight: 650, align: 'center' });
            VZ.rrect(ctx, x0, 27, w, 27, 5, { fill: C.panel });
            rows.forEach(function (r) { var bw = r[2] / top * w; VZ.rrect(ctx, x, 27, Math.max(1, bw - 1.5), 27, 4, { fill: r[3] }); x += bw; });
            VZ.line(ctx, gx, 23, gx, 59, { color: C.white, width: 2.25 });
            rows.forEach(function (r, i) {
              var y = 77 + i * 23;
              VZ.rrect(ctx, x0, y - 5, 10, 10, 3, { fill: r[3] });
              VZ.text(ctx, r[0], x0 + 17, y, { size: 13 });
              VZ.text(ctx, r[1], x0 + w - 62, y, { size: 12, color: C.dim, align: 'right' });
              VZ.text(ctx, gb(r[2]), x0 + w, y, { size: 13, weight: 700, color: r[3], align: 'right' });
            });
            VZ.line(ctx, x0, 170, x0 + w, 170, { color: C.axis, width: 1 });
            VZ.text(ctx, 'together', x0, 187, { size: 13.5, weight: 700 });
            VZ.text(ctx, gb(sum), x0 + w, 187, { size: 14, weight: 700, color: fits ? C.green : C.rose, align: 'right' });
            VZ.text(ctx, fits ? 'it fits: ' + gb(80 - sum) + ' are free' : 'too much: ' + gb(sum - 80) + ' over one GPU', s.w / 2, 210, { size: 13.5, weight: 700, color: fits ? C.green : C.rose, align: 'center' });
          } });
      }
    },

    'w25-3': {
      week: 'w25', hash: 'parallel', short: 'Data parallelism', title: 'Data-parallel training',
      points: [
        'Every GPU is a <b>worker</b> with its own full copy of the model, a <b>replica</b>. Each computes the gradient of its own part of the batch.',
        'Then the gradients are <b>averaged</b>. The parts are equal, so this is the gradient of the whole batch: \\(\\kn{g} = (\\kn{g_1} + \\dots + \\kn{g_W}) / W\\)',
        '<b>No weights are sent.</b> Equal copies that make equal updates stay equal.'
      ],
      caption: 'Take the step with and without the average, and compare the weights of the four copies.',
      fig: function (el) {
        /* the lesson's data and step: 16 examples, 3 weights, 4 workers, learning rate 0.4 */
        var r = VZ.rng(8), X = [], Y = [], W0 = [0.6, -0.4, 0.2], i;
        for (i = 0; i < 16; i++) { var x = [r.normal(), r.normal(), r.normal()]; X.push(x); Y.push(1.0 * x[0] + 0.7 * x[1] - 0.8 * x[2] + 0.5 * r.normal()); }
        var G = [0, 1, 2, 3].map(function (wk) { var g = [0, 0, 0]; for (var j = wk; j < 16; j += 4) { var e = VZ.dot(W0, X[j]) - Y[j]; for (var k = 0; k < 3; k++) g[k] += e * X[j][k] / 4; } return g; });
        var FULL = [0, 1, 2].map(function (k) { return VZ.mean(G.map(function (g) { return g[k]; })); });
        function step(g) { return W0.map(function (v, k) { return v - 0.4 * g[k]; }); }
        VZ.stage(el, { height: 220, testWidths: W, state: { run: 'avg', n: 1 },
          controls: [{ type: 'seg', key: 'run', label: 'Average?', options: [['avg', 'average'], ['alone', 'skip it']], value: 'avg' },
                     { type: 'seg', key: 'n', label: 'Weights', options: [[0, 'before the step'], [1, 'after it']], value: 1 }],
          draw: function (ctx, s, st) {
            var avg = st.run === 'avg', done = +st.n === 1, x0 = 6, lw = 44, cw = (s.w - x0 * 2 - lw - 8) / 6, wx = x0 + lw, gx = wx + 3 * cw + 8;
            function cells(cx, y, v, col, tint) { v.forEach(function (q, z) { VZ.rrect(ctx, cx + z * cw, y, cw - 3, 26, 5, { fill: VZ.mix(C.panel, col, tint) }); VZ.text(ctx, n2(q), cx + z * cw + (cw - 3) / 2, y + 13.5, { size: 12, mono: true, weight: 650, align: 'center' }); }); }
            VZ.text(ctx, 'weights', wx, 14, { size: 12.5, weight: 650, color: C.amber });
            VZ.text(ctx, 'own gradient', gx, 14, { size: 12.5, weight: 650, color: C.orange });
            for (var i = 0; i < 4; i++) {
              var y = 26 + i * 31;
              VZ.text(ctx, 'GPU ' + (i + 1), x0, y + 13, { size: 12, weight: 700 });
              if (!done) cells(wx, y, W0, C.amber, 0.24); else if (avg) cells(wx, y, step(FULL), C.green, 0.24); else cells(wx, y, step(G[i]), C.rose, 0.24);
              cells(gx, y, G[i], C.orange, 0.34);
            }
            VZ.line(ctx, x0, 151, s.w - x0, 151, { color: C.axis, width: 1 });
            VZ.text(ctx, avg ? 'average of the four' : 'no average', x0, 171, { size: 13, weight: 700, color: avg ? C.ink : C.rose });
            if (avg) cells(gx, 158, FULL, C.orange, 0.34);
            var msg = !done ? ['four copies, all equal', C.green] : avg ? ['still four equal copies', C.green] : ['four different models', C.rose];
            VZ.text(ctx, msg[0], s.w / 2, 206, { size: 13.5, weight: 700, color: msg[1], align: 'center' });
          } });
      }
    },

    'w25-4': {
      week: 'w25', hash: 'power', short: 'Power law', title: 'Power-law scaling of loss',
      points: [
        'The loss has a <b>floor</b> \\(\\kt{E}\\). Above it, the loss falls as a <b>power law</b> of the size: \\({L(x) = \\kt{E} + a\\,x^{-b}}\\)',
        'On <b>log-log axes</b> that is a straight line with slope \\(-b\\). With \\(b = 0.25\\), half the loss above the floor needs <b>16 times</b> the size.',
        'Extend a fitted line to about <b>ten times</b> beyond your data, then measure again. A line that ignores the floor promises <b>impossible</b> losses.'
      ],
      caption: 'Make the model 2, 4 or 16 times larger, and read how much of the loss above the floor is left.',
      fig: function (el) {
        /* the lesson's six dots and true line: loss = 2.0 + 40 · x^−0.25, x is a power of ten */
        var X = VZ.range(6).map(function (i) { return 5 + i * 0.6; });
        function truth(x) { return 2 + 40 * Math.pow(10, -0.25 * x); }
        var r = VZ.rng(35), ys = X.map(function (x) { return truth(x) * Math.exp(0.01 * r.normal()); });
        var lg = function (v) { return Math.log(v) / Math.LN10; };
        VZ.stage(el, { height: 220, testWidths: W, state: { k: 16 },
          controls: [{ type: 'seg', key: 'k', label: 'Size', options: [[1, '× 1'], [2, '× 2'], [4, '× 4'], [16, '× 16']], value: 16 }],
          draw: function (ctx, s, st) {
            var R = { x: 40, y: 27, w: s.w - 48, h: 149 }, k = +st.k;
            function PX(x) { return R.x + (x - 4.75) / 3.9 * R.w; }
            function PY(v) { return R.y + R.h - (lg(v - 2) - lg(0.3)) / (lg(3) - lg(0.3)) * R.h; }
            VZ.text(ctx, 'loss above the floor 2.0', 8, 14, { size: 12.5, weight: 650, color: C.teal });
            VZ.rrect(ctx, R.x, R.y, R.w, R.h, 0, { stroke: C.axis, width: 1 });
            [0.5, 1, 2].forEach(function (v) { VZ.line(ctx, R.x, PY(v + 2), R.x + R.w, PY(v + 2), { color: C.grid, width: 1 }); VZ.text(ctx, String(v), R.x - 6, PY(v + 2), { size: 12, color: C.dim, align: 'right' }); });
            ['0.1', '1', '10', '100'].forEach(function (t, i) { VZ.line(ctx, PX(5 + i), R.y, PX(5 + i), R.y + R.h, { color: C.grid, width: 1 }); VZ.text(ctx, t, PX(5 + i), R.y + R.h + 13, { size: 12, color: C.dim, align: 'center' }); });
            VZ.text(ctx, 'parameters, in millions; each step × 10', s.w / 2, R.y + R.h + 32, { size: 12, color: C.dim, align: 'center' });
            VZ.line(ctx, PX(4.8), PY(truth(4.8)), PX(8.3), PY(truth(8.3)), { color: C.teal, width: 2.5 });
            X.forEach(function (x, i) { VZ.circle(ctx, PX(x), PY(ys[i]), 5, { fill: C.blue, alpha: 0.55 }); });
            VZ.text(ctx, 'slope −0.25', R.x + R.w - 8, R.y + 16, { size: 12.5, weight: 700, color: C.teal, align: 'right' });
            var s0 = 5.6, x = s0 + lg(k), col = k === 16 ? C.green : C.ink, y = PY(truth(x));
            VZ.line(ctx, R.x, y, PX(x), y, { color: col, width: 1.25, dash: [5, 4] });
            VZ.line(ctx, PX(x), y, PX(x), R.y + R.h, { color: col, width: 1.25, dash: [5, 4] });
            VZ.circle(ctx, PX(s0), PY(truth(s0)), 6, { fill: C.ink, stroke: C.white });
            VZ.circle(ctx, PX(x), y, 7, { fill: col, stroke: C.white });
            var share = k === 1 ? '100 %' : Math.round(100 * Math.pow(k, -0.25)) + ' %';
            VZ.label(ctx, share + (k === 16 ? ' left: half' : ' left'), R.x + 6, R.y + R.h - 16, { size: 12.5, color: col });
          } });
      }
    },

    'w25-5': {
      week: 'w25', hash: 'optimal', short: 'Best size', title: 'Best model size',
      points: [
        'A budget \\(C\\) fixes the product \\(6PN\\). A <b>larger model</b> reads fewer tokens. A smaller model reads more.',
        'A model that is too small or too large loses. The <b>best size</b> lies between, and the valley is <b>flat</b> at the bottom.',
        'A study of 2022 found about <b>twenty tokens per parameter</b>. A model with many users is often made <b>smaller</b> than that.'
      ],
      caption: 'Choose a budget and move the model size to find the lowest loss. The formula is an illustration, not a measurement.',
      fig: function (el) {
        /* the lesson's formula: loss = 1.8 + 300 / P^0.3 + 737 / N^0.3, with N = C / 6P */
        var PS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 7, 9, 12, 15, 19, 23, 30, 40, 50, 70, 90, 120, 150, 200, 300, 400, 500, 700, 900, 1000];
        var BUD = { a: 1e22, b: 4.2e22, c: 1e24 };
        function loss(p, c) { var P = p * 1e9, N = c / 6 / P, m = 300 * Math.pow(P, -0.3), d = 737 * Math.pow(N, -0.3); return { l: 1.8 + m + d, m: m, n: N / 1e9 }; }
        function best(c) { return Math.sqrt(c / 6 / Math.pow(737 / 300, 1 / 0.3)) / 1e9; }
        function bil(v) { return v >= 9.95 ? commas(v) + ' billion' : VZ.fmt(v, 1).replace(/\.0$/, '') + ' billion'; }
        var lg = function (v) { return Math.log(v) / Math.LN10; };
        VZ.stage(el, { height: 220, testWidths: W, state: { b: 'b', i: 11 },
          controls: [{ type: 'seg', key: 'b', label: 'Budget', options: [['a', '10²²'], ['b', '4.2 × 10²²'], ['c', '10²⁴']], value: 'b' },
                     { type: 'slider', key: 'i', label: 'Model size', min: 0, max: PS.length - 1, step: 1, value: 11, fmt: function (v) { return bil(PS[v]); } }],
          draw: function (ctx, s, st) {
            var c = BUD[st.b], p = PS[st.i], v = loss(p, c), bp = best(c), bl = loss(bp, c).l;
            var P = VZ.plot(ctx, { x: 2, y: 2, w: s.w - 6, h: 170 }, { xmin: -1, xmax: 3, ymin: 1.4, ymax: 3.6, xlabel: 'parameters, in billions; each step × 10', xticks: [-1, 0, 1, 2, 3], xfmt: function (q) { return q < 0 ? '0.1' : commas(Math.pow(10, q)); }, yticks: [2, 2.5, 3, 3.5], yfmt: function (q) { return q.toFixed(1); }, zero: false });
            var qs = VZ.linspace(-1, 3, 90);
            var m = qs.map(function (q) { return [P.X(q), P.Y(1.8 + loss(Math.pow(10, q), c).m)]; }), top = qs.map(function (q) { return [P.X(q), P.Y(loss(Math.pow(10, q), c).l)]; });
            VZ.poly(ctx, m.concat([[P.X(3), P.Y(1.8)], [P.X(-1), P.Y(1.8)]]), { fill: VZ.alpha(C.amber, 0.18) });
            VZ.poly(ctx, top.concat(m.slice().reverse()), { fill: VZ.alpha(C.blue, 0.18) });
            VZ.line(ctx, P.x, P.Y(1.8), P.x + P.w, P.Y(1.8), { color: C.teal, width: 2, dash: [2, 5] });
            VZ.text(ctx, 'floor 1.8', P.x + P.w - 6, P.Y(1.8) + 9, { size: 12, color: C.teal, weight: 650, align: 'right' });
            VZ.curve(ctx, P, qs, qs.map(function (q) { return loss(Math.pow(10, q), c).l; }), { color: C.ink, width: 2.75 });
            VZ.text(ctx, 'model too small', P.x + 6, P.y + 11, { size: 12, color: C.amber, weight: 650 });
            VZ.text(ctx, 'data too small', P.x + P.w - 6, P.y + 11, { size: 12, color: C.blue, weight: 650, align: 'right' });
            var px = Math.max(P.X(lg(p)), P.x + 8), py = P.Y(v.l), bx = P.X(lg(bp));
            VZ.line(ctx, px, py, px, P.y + P.h, { color: C.ink, width: 1.25, dash: [4, 4] });
            VZ.circle(ctx, bx, P.Y(bl), 6, { fill: C.green, stroke: C.white });
            VZ.circle(ctx, px, py, 7, { stroke: C.white, width: 2.5 });
            VZ.label(ctx, 'best: ' + bil(bp), bx, P.Y(bl) - 24, { size: 12, align: 'center', color: C.green });
            line(ctx, [[bil(p), C.amber, 700], [' × ', C.dim], [bil(v.n) + ' tokens', C.blue, 700]], s.w / 2, 187, 13);
            line(ctx, [['loss ', C.dim], [VZ.fmt(v.l, 3), Math.abs(p / bp - 1) < 0.25 ? C.green : C.ink, 700], ['   lowest ', C.dim], [VZ.fmt(bl, 3), C.green, 700]], s.w / 2, 209, 13);
          } });
      }
    }
  };
})());
