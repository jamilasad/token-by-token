/* Recaps of Week 11: Making deep networks train.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w11-1'  activation and gradient statistics
     'w11-2'  Xavier and Kaiming initialization
     'w11-3'  batch norm and layer norm
     'w11-4'  residual connections
     'w11-5'  dropout, weight decay, AdamW and schedules
   Entry: { week: 'w11', hash: section id in lessons/w11-training-deep-nets.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* one line of text in several colors, centered at x or starting at x */
  function seq(ctx, parts, x, y, size, center) {
    var o = parts.map(function (p) { return { size: size, weight: p[2] || 600, color: p[1] || C.ink, mono: true }; });
    if (center) parts.forEach(function (p, i) { x -= VZ.measure(ctx, p[0], o[i]) / 2; });
    parts.forEach(function (p, i) { VZ.text(ctx, p[0], x, y, o[i]); x += VZ.measure(ctx, p[0], o[i]); });
  }

  return {
    'w11-1': {
      week: 'w11', hash: 'signal', short: 'Signal size', title: 'The size of the signal',
      points: [
        'Every layer multiplies the size of the numbers. After twenty layers, a factor of 0.8 leaves about 1%. A factor of 1.25 gives 87.',
        'Factors below 1: the gradient <b>vanishes</b> and the first layers do not learn. Above 1: it <b>explodes</b>.',
        '<b>Measure first:</b> at every layer, compute the typical size (root mean square) of the activations and of the gradients.'
      ],
      caption: 'One factor for each of 20 layers. Move it below and above 1.',
      fig: function (el) {
        var TICK = { '-2': '0.01', '-1': '0.1', '0': '1', '1': '10', '2': '100' };
        VZ.stage(el, { height: 204, testWidths: W, state: { f: 0.8 },
          controls: [{ type: 'slider', key: 'f', label: 'Factor per layer', min: 0.8, max: 1.25, step: 0.05, value: 0.8, fmt: function (v) { return nd(v); } }],
          draw: function (ctx, s, st) {
            var f = +(+st.f).toFixed(2), end = Math.pow(f, 20);
            var say = end < 0.1 ? nd(end, 3) : end < 10 ? nd(end, 2) : nd(end, 0);
            seq(ctx, [[String(f) + '²⁰ ≈ '], [say, C.blue, 700], [' after 20 layers', C.dim]], s.w / 2, 15, 13, true);
            var P = VZ.plot(ctx, { x: 4, y: 28, w: s.w - 8, h: 174 }, { xmin: 0, xmax: 20, ymin: -2.2, ymax: 2.2, xlabel: 'layer', xticks: [0, 5, 10, 15, 20], yticks: [-2, -1, 0, 1, 2], yfmt: function (v) { return TICK[String(v)] || ''; } });
            VZ.line(ctx, P.X(0), P.Y(0), P.X(20), P.Y(0), { color: C.dim, width: 1.2, dash: [5, 4] });
            for (var i = 0; i <= 20; i++) VZ.circle(ctx, P.X(i), P.Y(i * Math.log(f) / Math.LN10), 3.6, { fill: C.blue });
          } });
      }
    },

    'w11-2': {
      week: 'w11', hash: 'init', short: 'Starting weights', title: 'Xavier and Kaiming initialization',
      points: [
        'A sum of n random terms grows like \\(\\sqrt{n}\\). With 100 inputs of 1 and spread 1, a typical sum has the size 10.',
        '<b>Xavier</b> takes \\({\\kw{\\sigma} = 1/\\sqrt{n}}\\) for tanh. <b>Kaiming</b> takes \\({\\kw{\\sigma} = \\sqrt{2/n}}\\) for ReLU, which removes half of the squares.',
        'A bad start can stop a deep network. With ReLU and Xavier’s 0.1, twenty layers leave about 0.001 of the size.'
      ],
      caption: 'Each input is 1. Change the number of inputs n and compare the size of the sum.',
      fig: function (el) {
        var NS = [25, 100, 400, 1600];
        VZ.stage(el, { height: 204, testWidths: W, state: { i: 1 },
          controls: [{ type: 'slider', key: 'i', label: 'Inputs n', min: 0, max: 3, step: 1, value: 1, fmt: function (v) { return NS[Math.round(v)].toLocaleString('en-US'); } }],
          draw: function (ctx, s, st) {
            var n = NS[Math.round(st.i)], big = n.toLocaleString('en-US'), r = Math.sqrt(n), full = s.w - 82;
            var sx = String(+(1 / r).toFixed(3)), sk = String(+Math.sqrt(2 / n).toFixed(n > 100 ? 3 : 2));
            [['spread σ = 1', '1', r, String(r), C.dim],
             ['Xavier: σ = 1 ÷ √' + big + ' = ' + sx, sx, 1, '1', C.blue],
             ['Kaiming: σ = √(2 ÷ ' + big + ') ≈ ' + sk, sk, Math.SQRT2, '1.41', C.blue]].forEach(function (row, k) {
              var y = 18 + k * 56;
              VZ.text(ctx, row[0], 8, y, { size: 12, weight: 700, color: k ? C.amber : C.ink });
              var w = Math.max(3, row[2] / 40 * full);
              VZ.rrect(ctx, 8, y + 12, w, 16, 3, { fill: row[4] });
              VZ.text(ctx, 'sum: ' + row[3], 8 + w + 7, y + 20, { size: 12, mono: true, weight: 700, color: k ? C.blue : C.ink });
            });
            VZ.text(ctx, 'Kaiming, after ReLU: size 1 again', s.w / 2, 188, { size: 12, align: 'center', weight: 600 });
          } });
      }
    },

    'w11-3': {
      week: 'w11', hash: 'norm', short: 'Layer norm', title: 'Batch norm and layer norm',
      points: [
        'Normalization takes a group of numbers, <b>subtracts their mean</b> and <b>divides by their standard deviation</b>. Then a learned scale γ and shift β follow.',
        '<b>Batch norm</b> takes a column: one feature over the batch. It needs the other examples.',
        '<b>Layer norm</b> takes a row: one example over its features. It needs no other example. Language models use it.'
      ],
      caption: 'Four examples with four features. See which numbers form the group.',
      fig: function (el) {
        var X = [[1, 1, 5, 5], [-3, 1, 9, 3], [1, 3, 1, 3], [-3, 3, 5, 1]];
        VZ.stage(el, { height: 196, testWidths: W, state: { m: 'layer' },
          controls: [{ type: 'seg', key: 'm', label: 'Method', options: [['layer', 'Layer norm'], ['batch', 'Batch norm']] }],
          draw: function (ctx, s, st) {
            var row = st.m === 'layer', cw = 44, x0 = (s.w - 4 * cw - 28) / 2 + 28;
            X.forEach(function (r, i) {
              var y = 36 + i * 24;
              VZ.text(ctx, 'x' + (i + 1), x0 - 10, y, { size: 12, align: 'right', weight: 700 });
              r.forEach(function (v, j) {
                var on = row ? i === 0 : j === 0, both = i === 0 && j === 0;
                VZ.rrect(ctx, x0 + j * cw + 2, y - 10.5, cw - 4, 21, 4, { fill: on ? VZ.alpha(C.blue, 0.36) : C.panel, stroke: both ? C.ink : null, width: 2 });
                VZ.text(ctx, nd(v, 0), x0 + j * cw + cw / 2, y, { size: 12.5, mono: true, align: 'center', weight: on ? 700 : 500, color: on ? C.ink : C.dim });
              });
            });
            VZ.range(4).forEach(function (j) { VZ.text(ctx, 'f' + (j + 1), x0 + j * cw + cw / 2, 14, { size: 12, align: 'center', weight: 700 }); });
            VZ.text(ctx, row ? 'row x1: mean 3, standard deviation 2' : 'column f1: mean −1, standard deviation 2', s.w / 2, 141, { size: 12, align: 'center', weight: 600 });
            VZ.text(ctx, 'the number at x1, f1 becomes', s.w / 2, 160, { size: 12, align: 'center', color: C.dim });
            seq(ctx, [[row ? '(1 − 3) ÷ 2 = ' : '(1 − (−1)) ÷ 2 = '], [row ? '−1' : '1', C.blue, 700]], s.w / 2, 180, 14, true);
          } });
      }
    },

    'w11-4': {
      week: 'w11', hash: 'residual', short: 'Residual connection', title: 'Residual connections',
      points: [
        'A residual connection adds the input to what the block computes: \\({\\ko{y} = \\kx{x} + f(\\kx{x})}\\). The block learns only the change.',
        'Its slope is \\({\\ko{1} + \\kw{f\'(x)}}\\). A sum passes the gradient on unchanged, so one road back is a plain 1.',
        'No weight can close that road. A shortcut does not stop growth: for that you need normalization.'
      ],
      caption: 'A gradient of 1 comes back from the loss, through a block with the slope 0.5.',
      fig: function (el) {
        VZ.stage(el, { height: 180, testWidths: W, state: { m: 'res' },
          controls: [{ type: 'seg', key: 'm', label: 'Block', options: [['plain', 'Plain'], ['res', 'With shortcut']] }],
          draw: function (ctx, s, st) {
            var res = st.m === 'res', y = 80, bx = s.w / 2 - 52, bw = 104, xr = s.w - 10, xl = 10;
            VZ.line(ctx, bx + bw, y, xr - 34, y, { color: C.rose, width: 3 });
            VZ.arrow(ctx, bx, y, xl + 40, y, { color: C.rose, width: 3, head: 9 });
            VZ.rrect(ctx, bx, y - 22, bw, 44, 8, { fill: C.panel, stroke: C.amber, width: 1.5 });
            VZ.text(ctx, '× 0.5', s.w / 2, y, { size: 16, mono: true, weight: 700, align: 'center', color: C.amber });
            VZ.text(ctx, 'the block', s.w / 2, y + 36, { size: 11.5, align: 'center', color: C.dim });
            if (res) {
              var a = bx + bw + 22, b = bx - 22;
              VZ.line(ctx, a, y, a, 30, { color: C.green, width: 3 });
              VZ.line(ctx, a, 30, b, 30, { color: C.green, width: 3 });
              VZ.arrow(ctx, b, 30, b, y - 3, { color: C.green, width: 3, head: 9 });
              VZ.text(ctx, 'shortcut: × 1', s.w / 2, 16, { size: 12, weight: 700, align: 'center', color: C.green });
            }
            VZ.text(ctx, '1', xr, y, { size: 16, mono: true, weight: 700, align: 'right', color: C.rose });
            VZ.text(ctx, res ? '1.5' : '0.5', xl, y, { size: 16, mono: true, weight: 700, color: C.rose });
            VZ.text(ctx, 'loss', xr, y + 24, { size: 11.5, align: 'right', color: C.dim });
            VZ.text(ctx, 'input', xl, y + 24, { size: 11.5, color: C.dim });
            VZ.text(ctx, res ? 'two roads: 1 + 0.5 = 1.5' : 'one road, through the block: 0.5', s.w / 2, 143, { size: 12.5, align: 'center', weight: 700 });
            VZ.text(ctx, res ? 'the plain 1 is never multiplied' : '20 blocks: 0.5²⁰, about one millionth', s.w / 2, 164, { size: 12, align: 'center', color: C.dim });
          } });
      }
    },

    'w11-5': {
      week: 'w11', hash: 'regularize', short: 'Training tools', title: 'Dropout, weight decay and schedules',
      points: [
        '<b>Dropout</b> removes random activations in training only, and divides the others by 1\u00a0−\u00a0p. When the model answers, it does nothing.',
        '<b>Weight decay</b> pulls every weight toward 0. <b>AdamW</b> applies it to the weight itself, outside of Adam’s division.',
        '<b>Schedule:</b> a warmup raises the <span class="k k-n">learning rate</span> in a straight line. Then a cosine lowers it to a small value.'
      ],
      caption: 'Look at the three tools one after the other.',
      fig: function (el) {
        /* the two units that the lesson removes in its first training step (same random numbers) */
        var r = VZ.rng(1), a = Math.floor(r() * 10), b = Math.floor(r() * 9); if (b >= a) b++;
        function lr(t) { return t <= 100 ? 0.003 * t / 100 : 0.0003 + 0.5 * (0.003 - 0.0003) * (1 + Math.cos(Math.PI * (t - 100) / 900)); }
        VZ.stage(el, { height: 204, testWidths: W, state: { m: 'drop' },
          controls: [{ type: 'seg', key: 'm', label: 'Tool', options: [['drop', 'Dropout'], ['decay', 'Decay'], ['sched', 'Schedule']] }],
          draw: function (ctx, s, st) {
            if (st.m === 'drop') {
              var bw = (s.w - 16) / 10, base = 140, H = 64;
              VZ.text(ctx, 'training, p = 0.2: two of ten removed', s.w / 2, 16, { size: 12, align: 'center', weight: 700 });
              VZ.text(ctx, 'ten activations, each was 1', s.w / 2, 36, { size: 11.5, align: 'center', color: C.dim });
              for (var i = 0; i < 10; i++) {
                var x = 8 + i * bw, out = i === a || i === b;
                if (out) VZ.rrect(ctx, x + 3, base - H, bw - 6, H, 2, { stroke: C.dim, width: 1.3, dash: [3, 3] });
                else VZ.rrect(ctx, x + 2, base - 1.25 * H, bw - 4, 1.25 * H, 2, { fill: C.blue });
                VZ.text(ctx, out ? '0' : '1.25', x + bw / 2, base + 12, { size: 11, mono: true, align: 'center', color: out ? C.dim : C.blue });
              }
              VZ.text(ctx, 'sum: 8 × 1.25 = 10, as before', s.w / 2, 174, { size: 12.5, align: 'center', weight: 600 });
              VZ.text(ctx, 'answering: all ten stay 1', s.w / 2, 193, { size: 12, align: 'center', color: C.dim });
            } else if (st.m === 'decay') {
              VZ.text(ctx, 'only the pull: each step w × 0.999', s.w / 2, 14, { size: 12, align: 'center', weight: 700 });
              var P = VZ.plot(ctx, { x: 4, y: 28, w: s.w - 8, h: 174 }, { xmin: 0, xmax: 400, ymin: 0, ymax: 2.4, xlabel: 'step', xticks: [0, 100, 200, 300, 400], yticks: [0, 1, 2] });
              VZ.fn(ctx, P, function (t) { return 2 * Math.pow(0.999, t); }, { color: C.amber, width: 3, n: 200 });
              VZ.circle(ctx, P.X(0), P.Y(2), 4.5, { fill: C.amber });
              VZ.circle(ctx, P.X(400), P.Y(2 * Math.pow(0.999, 400)), 4.5, { fill: C.amber });
              VZ.text(ctx, 'weight 1.34', P.X(400), P.Y(0.8), { size: 12, weight: 700, align: 'right', color: C.amber });
              VZ.text(ctx, 'η = 0.01, λ = 0.1', P.X(10), P.Y(0.45), { size: 11.5, color: C.dim });
            } else {
              VZ.text(ctx, 'warmup: 100 of 1,000 steps', s.w / 2, 14, { size: 12, align: 'center', weight: 700 });
              var Q = VZ.plot(ctx, { x: 4, y: 28, w: s.w - 8, h: 174 }, { xmin: 0, xmax: 1000, ymin: 0, ymax: 0.0036, xlabel: 'step', xticks: [0, 100, 550, 1000], yticks: [0, 0.001, 0.002, 0.003], xfmt: function (v) { return v === 1000 ? '1,000' : String(v); } });
              VZ.fn(ctx, Q, lr, { color: C.orange, width: 3, n: 300 });
              [100, 550, 1000].forEach(function (t) { VZ.circle(ctx, Q.X(t), Q.Y(lr(t)), 4.5, { fill: C.orange }); });
              VZ.text(ctx, 'peak 0.003', Q.X(130), Q.Y(0.0033), { size: 12, weight: 700, color: C.orange });
              VZ.text(ctx, '0.00165', Q.X(575), Q.Y(0.0019), { size: 12, weight: 700, color: C.orange });
              VZ.text(ctx, 'end 0.0003', Q.X(1000), Q.Y(0.0011), { size: 12, weight: 700, align: 'right', color: C.orange });
            }
          } });
      }
    }
  };
})());
