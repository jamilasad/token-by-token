/* Recaps of Week 7: One neuron: regression and classification.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w07-1'  the artificial neuron
     'w07-2'  linear regression and MSE
     'w07-3'  logistic regression and sigmoid
     'w07-4'  binary cross-entropy
     'w07-5'  decision boundaries
   Entry: { week: 'w07', hash: section id in lessons/w07-neuron.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a short number with a real minus sign */
  function n(v, d) { var t = String(+Math.abs(v).toFixed(d == null ? 2 : d)); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function fx(v, d) { var t = Math.abs(v).toFixed(d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function par(t) { return t.charAt(0) === '−' ? '(' + t + ')' : t; }
  /* one line of text in several colours, centred on cx */
  function seq(ctx, parts, cx, y, size) {
    var o = parts.map(function (p) { return { size: size, weight: p[2] || 600, color: p[1] || C.ink, mono: true }; });
    var w = parts.map(function (p, i) { return VZ.measure(ctx, p[0], o[i]); });
    var x = cx - VZ.sum(w) / 2;
    parts.forEach(function (p, i) { VZ.text(ctx, p[0], x, y, o[i]); x += w[i]; });
  }
  function clip(ctx, x, y, w, h, fn) { ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip(); fn(); ctx.restore(); }

  /* the five messages of the lesson */
  var MX = [1, 2, 3, 4, 5], MY = [3, 5, 6, 8, 11];

  return {
    'w07-1': {
      week: 'w07', hash: 'neuron', short: 'Neuron', title: 'The artificial neuron',
      points: [
        'A neuron takes a few <span class="k k-x">inputs</span> and gives one <span class="k k-o">output</span>. Each input is multiplied by its own <span class="k k-w">weight</span>.',
        'Then the <span class="k k-b">bias</span> is added. The total is the <b>weighted sum</b>: \\(z = \\kw{w_1}\\kx{x_1} + \\kw{w_2}\\kx{x_2} + \\kb{b}\\)',
        'Last, z goes through the <b>activation function</b>. What comes out is the output. Training changes only the weights and the bias.'
      ],
      caption: 'Move the two weights. A weight near 0 makes the neuron ignore its input.',
      fig: function (el) {
        var X = [3, 2];
        function half(v) { return n(v, 1); }
        VZ.stage(el, { height: 196, testWidths: W, state: { w1: 2, w2: 1 },
          controls: [{ type: 'slider', key: 'w1', label: 'w₁', min: -3, max: 3, step: 0.5, value: 2, fmt: half },
                     { type: 'slider', key: 'w2', label: 'w₂', min: -3, max: 3, step: 0.5, value: 1, fmt: half }],
          draw: function (ctx, s, st) {
            var w = [st.w1, st.w2], z = w[0] * X[0] + w[1] * X[1] + 1, cy = 84, ys = [54, 114];
            var xs = s.w * 0.49, xa = s.w * 0.71, xo = s.w - 34;
            VZ.text(ctx, 'bias b = 1', xs, 17, { size: 12, weight: 700, color: C.violet, align: 'center' });
            VZ.arrow(ctx, xs, 28, xs, cy - 25, { color: C.violet, width: 2, head: 7 });
            [0, 1].forEach(function (i) {
              VZ.rrect(ctx, 8, ys[i] - 16, 64, 32, 7, { fill: C.panel, stroke: C.blue, width: 2 });
              VZ.text(ctx, (i ? 'x₂' : 'x₁') + ' = ' + X[i], 40, ys[i], { size: 13, weight: 700, mono: true, color: C.blue, align: 'center' });
              var x2 = xs - 24, y2 = cy + (i ? 8 : -8);
              VZ.line(ctx, 75, ys[i], x2, y2, { color: C.amber, width: 1.2 + Math.abs(w[i]), alpha: w[i] ? 1 : 0.3 });
              VZ.text(ctx, '× ' + half(w[i]), (75 + x2) / 2, (ys[i] + y2) / 2 + (i ? 17 : -17), { size: 12, weight: 700, color: C.amber, align: 'center' });
            });
            VZ.circle(ctx, xs, cy, 22, { fill: C.panel, stroke: C.ink, width: 2 });
            VZ.text(ctx, half(z), xs, cy, { size: 13.5, weight: 700, mono: true, align: 'center' });
            VZ.text(ctx, 'z', xs, cy + 36, { size: 12, color: C.dim, align: 'center' });
            VZ.arrow(ctx, xs + 24, cy, xa - 22, cy, { color: C.dim, width: 2, head: 7 });
            VZ.rrect(ctx, xa - 20, cy - 18, 40, 36, 7, { fill: C.panel, stroke: C.dim, width: 1.5 });
            VZ.line(ctx, xa - 12, cy + 10, xa + 12, cy - 10, { color: C.green, width: 2.5 });
            VZ.text(ctx, 'activation', xa, cy - 32, { size: 11, color: C.dim, align: 'center' });
            VZ.text(ctx, 'none', xa, cy + 36, { size: 11, color: C.dim, align: 'center' });
            VZ.arrow(ctx, xa + 22, cy, xo - 28, cy, { color: C.dim, width: 2, head: 7 });
            VZ.rrect(ctx, xo - 26, cy - 18, 52, 36, 7, { fill: C.panel, stroke: C.green, width: 2 });
            VZ.text(ctx, half(z), xo, cy, { size: 13.5, weight: 700, mono: true, color: C.green, align: 'center' });
            VZ.text(ctx, 'output', xo, cy - 32, { size: 11, color: C.green, align: 'center' });
            seq(ctx, [['z = ', C.dim], [par(half(w[0])), C.amber, 700], ['×'], ['3', C.blue, 700], [' + '], [par(half(w[1])), C.amber, 700], ['×'], ['2', C.blue, 700], [' + '], ['1', C.violet, 700], [' = '], [half(z), C.ink, 700]], s.w / 2, 157, 12.5);
            seq(ctx, [['no activation: ', C.dim], ['output', C.green, 700], [' = z', C.dim]], s.w / 2, 180, 12);
          } });
      }
    },

    'w07-2': {
      week: 'w07', hash: 'regression', short: 'Line and MSE', title: 'A line and its MSE',
      points: [
        '<b>Regression</b> predicts a number. A neuron with one input and no activation is a line: \\(\\ko{\\hat y} = \\kw{w}\\,\\kx{x} + \\kb{b}\\)',
        '<b>MSE:</b> take each <span class="k k-e">gap</span> (prediction − <span class="k k-t">truth</span>), square it, and take the mean. Smaller is better.',
        '<b>Training</b> repeats: predict, measure the loss, find the slopes, then move each knob a small step against its slope.'
      ],
      caption: 'Move w and b. The best line has an MSE of 0.22, at w\u00a0=\u00a01.9 and b\u00a0=\u00a00.9.',
      fig: function (el) {
        function one(v) { return n(v, 1); }
        VZ.stage(el, { height: 216, testWidths: W, state: { w: 1, b: 1 },
          controls: [{ type: 'slider', key: 'w', label: 'Slope w', min: 0, max: 4, step: 0.1, value: 1, fmt: one },
                     { type: 'slider', key: 'b', label: 'Intercept b', min: -3, max: 6, step: 0.1, value: 1, fmt: one }],
          draw: function (ctx, s, st) {
            var t = 0;
            MX.forEach(function (x, i) { var e = st.w * x + st.b - MY[i]; t += e * e; });
            seq(ctx, [['MSE = ', C.rose, 700], [fx(t / 5, 2), C.rose, 700]], s.w / 2, 15, 13.5);
            var P = VZ.plot(ctx, { x: 4, y: 28, w: s.w - 8, h: 184 }, { xmin: 0, xmax: 6, ymin: 0, ymax: 14, xlabel: 'length (tens of words)', ylabel: 'time (s)', xticks: [0, 1, 2, 3, 4, 5, 6], yticks: [0, 4, 8, 12] });
            clip(ctx, P.x, P.y, P.w, P.h, function () {
              MX.forEach(function (x, i) { VZ.line(ctx, P.X(x), P.Y(MY[i]), P.X(x), P.Y(st.w * x + st.b), { color: C.rose, width: 3 }); });
              VZ.line(ctx, P.X(0), P.Y(st.b), P.X(6), P.Y(6 * st.w + st.b), { color: C.green, width: 2.5 });
            });
            MX.forEach(function (x, i) { VZ.circle(ctx, P.X(x), P.Y(MY[i]), 5, { fill: C.teal, stroke: C.bg, width: 1.5 }); });
          } });
      }
    },

    'w07-3': {
      week: 'w07', hash: 'logistic', short: 'Sigmoid', title: 'The sigmoid gives a chance',
      points: [
        'The <b>sigmoid</b> \\(\\sigma(z) = \\dfrac{1}{1 + e^{-z}}\\) presses any number z into the range from 0 to 1. It never reaches 0 or 1.',
        'Read the <span class="k k-o">output</span> as a <b>chance</b>: this is <b>logistic regression</b>. Inside is the same weighted sum: \\(\\ko{p} = \\sigma(\\kw{w}\\,\\kx{x} + \\kb{b})\\)',
        'At z = 0 it gives exactly 0.5. A large z gives almost 1, a very negative z almost 0: σ(2) = 0.88, σ(−2) = 0.12.'
      ],
      caption: 'Move z. In the lesson, an email with 5 links has z\u00a0=\u00a01.5.',
      fig: function (el) {
        function one(v) { return n(v, 1); }
        VZ.stage(el, { height: 210, testWidths: W, state: { z: 1.5 },
          controls: [{ type: 'slider', key: 'z', label: 'z', min: -6, max: 6, step: 0.5, value: 1.5, fmt: one }],
          draw: function (ctx, s, st) {
            var z = st.z, p = VZ.sigmoid(z), pt = fx(p, p > 0.99 || p < 0.01 ? 3 : z === 0 ? 1 : 2);
            seq(ctx, [['z = ' + one(z), C.ink, 700], ['  →  ', C.dim], ['p = ' + pt, C.green, 700]], s.w / 2, 15, 13.5);
            var P = VZ.plot(ctx, { x: 4, y: 30, w: s.w - 8, h: 176 }, { xmin: -6, xmax: 6, ymin: -0.08, ymax: 1.08, xlabel: 'z', ylabel: 'p', xticks: [-6, -4, -2, 0, 2, 4, 6], yticks: [0, 0.5, 1], xfmt: one, yfmt: one, zero: false });
            VZ.line(ctx, P.x, P.Y(0.5), P.x + P.w, P.Y(0.5), { color: C.faint, width: 1, dash: [3, 4] });
            VZ.line(ctx, P.X(z), P.y + P.h, P.X(z), P.Y(p), { color: C.dim, width: 1.5, dash: [5, 4] });
            VZ.line(ctx, P.x, P.Y(p), P.X(z), P.Y(p), { color: C.dim, width: 1.5, dash: [5, 4] });
            VZ.fn(ctx, P, VZ.sigmoid, { color: C.green, width: 2.75, n: 200 });
            VZ.circle(ctx, P.X(z), P.Y(p), 6, { fill: C.green, stroke: C.ink, width: 1.5 });
          } });
      }
    },

    'w07-4': {
      week: 'w07', hash: 'bce', short: 'Penalty −ln p', title: 'Binary cross-entropy',
      points: [
        'The <span class="k k-e">penalty</span> is −ln of the chance given to the <span class="k k-t">truth</span>. When that chance is near 1, the penalty is near 0.',
        '<b>Being sure and wrong costs the most.</b> The penalty grows without limit as that chance falls to 0. At 0.1 it is 2.303.',
        '\\(\\ke{\\ell} = -[\\,\\kt{y}\\ln \\ko{p} + (1-\\kt{y})\\ln(1-\\ko{p})\\,]\\)<br>Here \\(\\kt{y}\\) is a switch: 1 for spam, 0 for normal. Only one part is left.'
      ],
      caption: 'p is the neuron’s chance of spam. Move it, then change what the email really is.',
      fig: function (el) {
        VZ.stage(el, { height: 214, testWidths: W, state: { p: 0.1, y: 1 },
          controls: [{ type: 'seg', key: 'y', label: 'Truth', options: [[1, 'Spam'], [0, 'Normal']] },
                     { type: 'slider', key: 'p', label: 'p (spam)', min: 0.01, max: 0.99, step: 0.01, value: 0.1, fmt: function (v) { return fx(v, 2); } }],
          draw: function (ctx, s, st) {
            var y = +st.y, t = y ? st.p : 1 - st.p, pen = -Math.log(t);
            seq(ctx, [['given to the truth: ', C.dim], [(y ? '' : '1 − ' + fx(st.p, 2) + ' = ') + fx(t, 2), C.teal, 700]], s.w / 2, 15, 12.5);
            seq(ctx, [['penalty: −ln ' + fx(t, 2) + ' = ' + fx(pen, 3), C.rose, 700]], s.w / 2, 34, 13);
            var P = VZ.plot(ctx, { x: 4, y: 46, w: s.w - 8, h: 164 }, { xmin: 0, xmax: 1, ymin: 0, ymax: 5, xlabel: 'chance given to the truth', ylabel: 'penalty', xticks: [0, 0.25, 0.5, 0.75, 1], yticks: [0, 1, 2, 3, 4, 5], xfmt: function (v) { return String(v); } });
            clip(ctx, P.x, P.y, P.w, P.h, function () { VZ.fn(ctx, P, function (q) { return -Math.log(Math.max(q, 0.004)); }, { color: C.rose, width: 2.5, n: 300 }); });
            VZ.line(ctx, P.X(t), P.Y(0), P.X(t), P.Y(pen), { color: C.dim, width: 1.5, dash: [4, 3] });
            VZ.circle(ctx, P.X(t), P.Y(pen), 6, { fill: C.rose, stroke: C.ink, width: 1.5 });
          } });
      }
    },

    'w07-5': {
      week: 'w07', hash: 'boundary', short: 'Decision border', title: 'The decision boundary',
      points: [
        'The neuron says spam when \\(\\ko{p} > 0.5\\), so when z > 0. The <b>decision boundary</b> is the place where z = 0.',
        'With two inputs it is a <b>straight line</b>. The <span class="k k-w">weights</span> set its direction. The <span class="k k-b">bias</span> slides it without turning it.',
        'Four clouds in opposite corners (<b>XOR</b>) cannot be parted by one straight line. That needs more than one neuron.'
      ],
      caption: 'Move b and w₁ (w₂ stays 2). See the line slide, then turn.',
      fig: function (el) {
        function one(v) { return n(v, 1); }
        VZ.stage(el, { height: 214, testWidths: W, state: { w1: 1, b: -6 },
          controls: [{ type: 'slider', key: 'b', label: 'b', min: -8, max: -3, step: 0.5, value: -6, fmt: one },
                     { type: 'slider', key: 'w1', label: 'w₁', min: -1, max: 3, step: 0.5, value: 1, fmt: one }],
          draw: function (ctx, s, st) {
            var w1 = st.w1, w2 = 2, b = st.b, u = 25, x0 = Math.max(8, (s.w - 288) / 2), y0 = 28, bw = 8 * u, bh = 6 * u;
            function X(v) { return x0 + v * u; }
            function Y(v) { return y0 + bh - v * u; }
            function x2(v) { return -(w1 * v + b) / w2; }
            var sl = -w1 / w2, ic = -b / w2;
            var eq = 'x₂ = ' + (sl ? n(sl) + '·x₁' + (ic ? ' + ' : '') : '') + (ic || !sl ? n(ic) : '');
            seq(ctx, [['z = 0:  ', C.dim], [eq, C.ink, 700]], s.w / 2, 15, 13);
            clip(ctx, x0, y0, bw, bh, function () {
              ctx.fillStyle = VZ.alpha(C.orange, 0.28); ctx.fillRect(x0, y0, bw, bh);
              VZ.poly(ctx, [[X(0), Y(x2(0))], [X(8), Y(x2(8))], [X(8), y0 - 200], [X(0), y0 - 200]], { fill: VZ.mix(C.bg, C.teal, 0.34) });
              VZ.line(ctx, X(0), Y(x2(0)), X(8), Y(x2(8)), { color: C.white, width: 2.5 });
              /* the weight vector starts on the line, at a place where the whole arrow stays in the picture */
              var nn = w1 * w1 + w2 * w2, nm = Math.sqrt(nn), lo = Math.max(0.4, 0.2 - 1.3 * w1 / nm), hi = 8 - Math.max(0.2, 1.3 * w1 / nm + 0.2);
              if (w1) {
                var xa = -(b + 0.2 * w2) / w1, xb = -(b + (5.9 - 1.3 * w2 / nm) * w2) / w1;
                lo = Math.max(lo, Math.min(xa, xb)); hi = Math.min(hi, Math.max(xa, xb));
              }
              var qx = VZ.clamp(4 - w1 * (w1 * 4 + w2 * 3 + b) / nn, lo, hi), qy = x2(qx);
              VZ.arrow(ctx, X(qx), Y(qy), X(qx + 1.3 * w1 / nm), Y(qy + 1.3 * w2 / nm), { color: C.amber, width: 3, head: 9 });
            });
            VZ.rrect(ctx, x0, y0, bw, bh, 0, { stroke: C.axis, width: 1 });
            var lx = x0 + bw + 10;
            [[C.teal, 'spam', 'z > 0', 46], [C.orange, 'normal', 'z < 0', 94]].forEach(function (q) {
              VZ.rrect(ctx, lx, q[3] - 6, 12, 12, 3, { fill: q[0] });
              VZ.text(ctx, q[1], lx + 17, q[3], { size: 12, weight: 700, color: q[0] });
              VZ.text(ctx, q[2], lx + 17, q[3] + 17, { size: 11.5, color: C.dim });
            });
            VZ.arrow(ctx, lx, 146, lx + 14, 146, { color: C.amber, width: 3, head: 7 });
            VZ.text(ctx, 'weights', lx + 17, 146, { size: 12, weight: 700, color: C.amber });
            VZ.text(ctx, 'across: links x₁   up: exclamation marks x₂', 8, 192, { size: 11, color: C.blue });
          } });
      }
    }
  };
})());
