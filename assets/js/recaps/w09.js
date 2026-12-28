/* Recaps of Week 9: Multilayer perceptrons.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w09-1'  hidden layers and activations
     'w09-2'  ReLU, tanh and GELU
     'w09-3'  universal approximation
     'w09-4'  the training loop
     'w09-5'  overfitting and validation
   Entry: { week: 'w09', hash: section id in lessons/w09-mlp.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number as short as it can be, with a real minus sign */
  function fv(v, d) { var t = String(+Math.abs(v).toFixed(d == null ? 2 : d)); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* a number with a fixed count of decimals */
  function nd(v, d) { var t = Math.abs(v).toFixed(d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* several pieces of text on one line, each with its own color, centered on cx: [[text, color], ...] */
  function line(ctx, parts, cx, y, size) {
    var o = function (p) { return { size: size || 12.5, mono: true, weight: 700, color: p[1] || C.ink }; };
    var x = cx - VZ.sum(parts.map(function (p) { return VZ.measure(ctx, p[0], o(p)); })) / 2;
    parts.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, o(p)); });
  }
  /* a small number on a dark back, so that no line runs through it */
  function tag(ctx, text, x, y, color) {
    var o = { size: 12, mono: true, weight: 700, align: 'center', color: color }, w = VZ.measure(ctx, text, o) + 6;
    VZ.rrect(ctx, x - w / 2, y - 8, w, 16, 4, { fill: C.bg });
    VZ.text(ctx, text, x, y, o);
  }
  /* area under the bell curve to the left of x (for GELU) */
  function phi(x) { return Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI); }
  function cdf(x) {
    var t = 1 / (1 + 0.2316419 * Math.abs(x));
    var p = phi(x) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return x > 0 ? 1 - p : p;
  }

  /* the two losses of the lesson's network with 12 tanh units, at steps 0, 40, 80, ... 2000 (computed with the lesson's own code) */
  var TRAIN = [0.331, 0.041, 0.037, 0.034, 0.031, 0.027, 0.023, 0.018, 0.013, 0.009, 0.006, 0.003, 0.002, 0.001, 0.001, 0.001,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  var VALID = [0.349, 0.104, 0.107, 0.11, 0.113, 0.116, 0.121, 0.127, 0.136, 0.147, 0.159, 0.169, 0.178, 0.184, 0.189, 0.192,
               0.193, 0.194, 0.194, 0.193, 0.193, 0.192, 0.191, 0.19, 0.19, 0.189, 0.188, 0.188, 0.187, 0.187, 0.187, 0.186,
               0.186, 0.186, 0.186, 0.186, 0.186, 0.186, 0.186, 0.186, 0.186, 0.186, 0.186, 0.186, 0.186, 0.183, 0.186, 0.186,
               0.186, 0.186, 0.186];

  return {
    'w09-1': {
      week: 'w09', hash: 'layer', short: 'Hidden layer', title: 'A hidden layer and its bend',
      points: [
        'A <b>hidden layer</b> is several neurons side by side on the same inputs. Each makes a weighted sum, then applies the <b>activation</b> \\(f\\).',
        'As matrices, one example in each row:<br>\\({\\kx{Z} = \\kx{X} \\kw{W_1} + \\kb{b_1}}\\), then \\({\\kx{A} = f(\\kx{Z})}\\).',
        '<b>Without a bend</b> in \\(f\\), all layers together can only draw a straight line. With ReLU, the layer moves the points until a line is enough.'
      ],
      caption: 'XOR: two classes in opposite corners. See where two hidden neurons put the four points.',
      fig: function (el) {
        /* h1 = max(0, x1 − x2), h2 = max(0, x2 − x1); class 0 is a blue circle, class 1 an amber square */
        var PTS = [[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0]];
        var SAY = {
          x: [['inputs (x₁, x₂)'], 'no straight line parts the classes'],
          none: [['h₁ = x₁ − x₂', 'h₂ = x₂ − x₁'], 'a row: no single cut works'],
          relu: [['h₁ = max(0, x₁ − x₂)', 'h₂ = max(0, x₂ − x₁)'], 'now one line parts them']
        };
        VZ.stage(el, { height: 217, testWidths: W, state: { m: 'relu' },
          controls: [{ type: 'seg', key: 'm', label: 'Show', options: [['x', 'Inputs'], ['none', 'No bend'], ['relu', 'ReLU']] }],
          draw: function (ctx, s, st) {
            var m = st.m, u = 49, ox = s.w / 2, oy = 80;
            function X(v) { return ox + v * u; } function Y(v) { return oy - v * u; }
            VZ.line(ctx, X(-1.7), Y(0), X(1.7), Y(0), { color: C.axis, width: 1 });
            VZ.line(ctx, X(0), Y(-1.3), X(0), Y(1.3), { color: C.axis, width: 1 });
            if (m === 'relu') VZ.line(ctx, X(-0.35), Y(0.85), X(1.05), Y(-0.55), { color: C.green, width: 2.6 });
            var seen = {};
            PTS.forEach(function (p) {
              var a = p[0] - p[1], b = -a;
              var q = m === 'x' ? [p[0], p[1]] : m === 'none' ? [a, b] : [Math.max(0, a), Math.max(0, b)];
              var key = q[0] + ',' + q[1], twice = seen[key]; seen[key] = true;
              if (p[2]) VZ.rrect(ctx, X(q[0]) - 7, Y(q[1]) - 7, 14, 14, 3, { fill: C.amber, stroke: C.bg, width: 1.5 });
              else VZ.circle(ctx, X(q[0]), Y(q[1]), 7.5, { fill: C.blue, stroke: C.bg, width: 1.5 });
              var name = '(' + p[0] + ', ' + p[1] + ')';
              if (m === 'x') tag(ctx, name, X(q[0]) + (p[0] ? 28 : -28), Y(q[1]) + (p[1] ? -8 : 10), C.ink);
              else if (!p[2]) { if (!twice) tag(ctx, '2 points', X(q[0]) - 36, Y(q[1]) + 13, C.blue); }
              else tag(ctx, name, X(q[0]) + (q[0] >= q[1] ? 29 : -29), Y(q[1]) - 9, C.ink);
            });
            var f = SAY[m][0];
            f.forEach(function (t, i) { VZ.text(ctx, t, s.w / 2, (f.length > 1 ? 160 : 169) + i * 18, { size: 12, align: 'center', mono: true, color: C.blue }); });
            VZ.text(ctx, SAY[m][1], s.w / 2, 201, { size: 12.5, align: 'center', weight: 700, color: m === 'relu' ? C.green : C.ink });
          } });
      }
    },

    'w09-2': {
      week: 'w09', hash: 'acts', short: 'ReLU, tanh, GELU', title: 'Three activation functions',
      points: [
        '<b>ReLU</b> is \\({\\max(0, x)}\\). Its <span class="k k-w">slope</span> is 1 or 0: it passes all of the gradient, or nothing.',
        '<b>tanh</b> runs from −1 to 1. Far from 0 it is <b>saturated</b>: its slope is close to 0, so almost no gradient passes.',
        '<b>GELU</b> is like ReLU far from 0, and round near 0. The slope decides how much gradient gets back to the weights.'
      ],
      caption: 'Blue: the function. Amber: its slope. Choose one and move the input.',
      fig: function (el) {
        var A = {
          relu: { f: function (x) { return x > 0 ? x : 0; }, d: function (x) { return x > 0 ? 1 : 0; }, y: [-0.6, 4.2], t: [0, 1, 2, 3, 4] },
          tanh: { f: Math.tanh, d: function (x) { var z = Math.tanh(x); return 1 - z * z; }, y: [-1.25, 1.35], t: [-1, 0, 1] },
          gelu: { f: function (x) { return x * cdf(x); }, d: function (x) { return cdf(x) + x * phi(x); }, y: [-0.6, 4.2], t: [0, 1, 2, 3, 4] }
        };
        VZ.stage(el, { height: 204, testWidths: W, state: { m: 'tanh', x: 2 },
          controls: [{ type: 'seg', key: 'm', label: 'Function', options: [['relu', 'ReLU'], ['tanh', 'tanh'], ['gelu', 'GELU']] },
                     { type: 'slider', key: 'x', label: 'Input', min: -4, max: 4, step: 0.25, value: 2, fmt: function (v) { return fv(v); } }],
          draw: function (ctx, s, st) {
            var D = A[st.m], x = st.x, d = D.d(x);
            var P = VZ.plot(ctx, { x: 4, y: 8, w: s.w - 8, h: 148 }, { xmin: -4, xmax: 4, ymin: D.y[0], ymax: D.y[1], xticks: [-4, -2, 0, 2, 4], yticks: D.t, xfmt: fv, yfmt: fv });
            function clip(v) { return VZ.clamp(v, -4, 4); }
            if (st.m === 'relu') {
              VZ.line(ctx, P.X(-4), P.Y(0), P.X(0), P.Y(0), { color: C.amber, width: 2.4 });
              VZ.line(ctx, P.X(0), P.Y(1), P.X(4), P.Y(1), { color: C.amber, width: 2.4 });
            } else VZ.fn(ctx, P, function (v) { return D.d(clip(v)); }, { color: C.amber, width: 2.4, n: 160 });
            VZ.fn(ctx, P, function (v) { return D.f(clip(v)); }, { color: C.blue, width: 3, n: 160 });
            VZ.line(ctx, P.X(x), P.y, P.X(x), P.y + P.h, { color: C.faint, width: 1.2, dash: [4, 4] });
            VZ.circle(ctx, P.X(x), P.Y(D.f(x)), 5.5, { fill: C.blue, stroke: C.ink, width: 1.5 });
            VZ.circle(ctx, P.X(x), P.Y(d), 5.5, { fill: C.amber, stroke: C.ink, width: 1.5 });
            line(ctx, [['output ' + nd(D.f(x), 3), C.blue], ['   slope ' + nd(d, 3), C.amber]], s.w / 2, 173, 12.5);
            line(ctx, [['a gradient of 1 passes on as ', C.ink], [nd(d, 3), C.rose]], s.w / 2, 189, 12);
          } });
      }
    },

    'w09-4': {
      week: 'w09', hash: 'loop', short: 'Training loop', title: 'The training loop',
      points: [
        'Training repeats four moves: <b>forward</b>, <b>loss</b>, <b>backward</b>, <b>update</b>.',
        'The backward pass only finds the <span class="k k-e">gradients</span>. The update changes the <span class="k k-w">weights</span>: new = old − learning rate × gradient.',
        'A weight that carried a 0 gets the gradient 0. So a ReLU unit that gave 0 learns nothing from this example.'
      ],
      caption: 'One example: inputs 1 and 2, target 1, learning rate 0.05. Go through the four moves.',
      fig: function (el) {
        var NAMES = ['Forward', 'Loss', 'Backward', 'Update'];
        VZ.stage(el, { height: 204, testWidths: W, state: { k: 0 },
          controls: [{ type: 'slider', key: 'k', label: 'Move', min: 0, max: 3, step: 1, value: 0, fmt: function (v) { return NAMES[Math.round(v)]; } }],
          draw: function (ctx, s, st) {
            var k = Math.round(st.k), back = k === 2, up = k === 3;
            var x0 = 30, x1 = s.w * 0.53, x2 = s.w - 40, y1 = 38, y2 = 124, yo = 81;
            /* from, to, weight, gradient, new weight, where the number stands on the line */
            var E = [[x0, y1, x1, y1, '0.5', '1.2', '0.44', 0.5], [x0, y1, x1, y2, '−1', '0', '−1', 0.27],
                     [x0, y2, x1, y1, '0.5', '2.4', '0.38', 0.27], [x0, y2, x1, y2, '0.25', '0', '0.25', 0.5],
                     [x1, y1, x2, yo, '1', '1.8', '0.91', 0.5], [x1, y2, x2, yo, '−0.8', '0', '−0.8', 0.5]];
            E.forEach(function (e) { VZ.line(ctx, e[0], e[1], e[2], e[3], { color: back ? VZ.alpha(C.rose, 0.6) : C.axis, width: 1.6 }); });
            E.forEach(function (e) {
              var t = e[7];
              tag(ctx, back ? e[5] : up ? e[6] : e[4], VZ.lerp(e[0], e[2], t), VZ.lerp(e[1], e[3], t), back ? C.rose : C.amber);
            });
            function node(x, y, text, color, w) {
              VZ.rrect(ctx, x - w / 2, y - 15, w, 30, 8, { fill: C.panel, stroke: color, width: 1.8 });
              VZ.text(ctx, text, x, y, { size: 13.5, mono: true, weight: 700, align: 'center', color: color });
            }
            node(x0, y1, '1', C.blue, 34); node(x0, y2, '2', C.blue, 34);
            node(x1, y1, up ? '1.14' : '1.5', C.blue, 48); node(x1, y2, '0', C.blue, 48);
            node(x2, yo, up ? '1.077' : '1.6', C.green, 60);
            VZ.text(ctx, 'unit 1', x1, 12, { size: 11.5, align: 'center', color: C.dim });
            VZ.text(ctx, 'unit 2: ReLU gave 0', x1, 148, { size: 11.5, align: 'center', color: C.dim });
            VZ.text(ctx, 'output', x2, yo - 27, { size: 11.5, align: 'center', color: C.dim });
            var a = [[['output 1.5×1 + 0×(−0.8) + 0.1 = ', C.ink], ['1.6', C.green]],
                     [['loss = (1.6 − 1)² = ', C.ink], ['0.36', C.rose]],
                     [['rose: the gradient of each weight', C.rose]],
                     [['1 − 0.05 × ', C.ink], ['1.8', C.rose], [' = ', C.ink], ['0.91', C.amber]]][k];
            var b = ['unit 1: 1×0.5 + 2×0.5 = 1.5', 'the target is 1', 'all weights of unit 2 get 0', 'loss: 0.36 → 0.006'][k];
            line(ctx, a, s.w / 2, 170, 12);
            VZ.text(ctx, b, s.w / 2, 189, { size: 12, mono: true, align: 'center', color: k === 3 ? C.green : C.dim, weight: 600 });
          } });
      }
    },

    'w09-5': {
      week: 'w09', hash: 'overfit', short: 'Overfitting', title: 'Overfitting and validation',
      points: [
        '<b>Overfitting:</b> the network bends through every noisy point. The training loss falls, but the <span class="k k-t">validation loss</span> rises.',
        'The <span class="k k-t">validation set</span> is only for measuring, never for gradients. <b>Early stopping:</b> keep the weights with the lowest validation loss.',
        '<b>Underfitting:</b> the network is too limited to follow even the pattern. With only 1 unit, more training does not help.'
      ],
      caption: '12 tanh units, 14 noisy training points. Move the step and watch the two losses part.',
      fig: function (el) {
        function big(v) { return v >= 1000 ? String(v).replace(/(\d)(\d{3})$/, '$1,$2') : String(v); }
        VZ.stage(el, { height: 210, testWidths: W, state: { n: 2000 },
          controls: [{ type: 'slider', key: 'n', label: 'Training step', min: 0, max: 2000, step: 40, value: 2000, fmt: function (v) { return big(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var n = Math.round(st.n), i = n / 40, xs = VALID.map(function (v, j) { return j * 40; });
            var P = VZ.plot(ctx, { x: 4, y: 8, w: s.w - 8, h: 146 }, { xmin: 0, xmax: 2000, ymin: 0, ymax: 0.36, xticks: [0, 500, 1000, 1500, 2000], yticks: [0, 0.1, 0.2, 0.3], xfmt: big, yfmt: fv });
            VZ.curve(ctx, P, xs, TRAIN, { color: C.blue, width: 2.8 });
            VZ.curve(ctx, P, xs, VALID, { color: C.teal, width: 2.8 });
            VZ.line(ctx, P.X(n), P.y, P.X(n), P.y + P.h, { color: n === 40 ? C.green : C.faint, width: 1.5, dash: [4, 4] });
            VZ.circle(ctx, P.X(n), P.Y(TRAIN[i]), 5, { fill: C.blue, stroke: C.bg, width: 1.5 });
            VZ.circle(ctx, P.X(n), P.Y(VALID[i]), 5.5, { fill: C.teal, stroke: n === 40 ? C.green : C.bg, width: 2 });
            /* the names of the curves, on a dark back, so that the dashed line does not run through them */
            tag(ctx, 'validation loss', P.X(1200), P.Y(0.19) - 15, C.teal);
            tag(ctx, 'training loss', P.X(1200), P.Y(0) - 14, C.blue);
            line(ctx, [['step ' + big(n) + ':  ', C.ink], [nd(TRAIN[i], 3), C.blue], [' and ', C.dim], [nd(VALID[i], 3), C.teal]], s.w / 2, 174, 12.5);
            VZ.text(ctx, n === 40 ? 'the lowest validation loss: stop here' : n < 40 ? 'both losses are still high' : 'lowest validation loss: 0.104 at step 40', s.w / 2, 194, { size: 12, align: 'center', weight: 600, color: n === 40 ? C.green : C.ink });
          } });
      }
    }
  };
})());
