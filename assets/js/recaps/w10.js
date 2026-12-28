/* Recaps of Week 10: PyTorch fundamentals.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w10-1'  tensors and devices
     'w10-2'  autograd in PyTorch
     'w10-3'  nn.Module and parameters
     'w10-4'  optimizers and the loop
     'w10-5'  Dataset and DataLoader
   Entry: { week: 'w10', hash: section id in lessons/w10-pytorch.html, short, title, points: [three html strings],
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
    'w10-2': {
      week: 'w10', hash: 'autograd', short: 'Autograd', title: 'Autograd in PyTorch',
      points: [
        '<code>requires_grad=True</code> records every operation on a tensor. <code>loss.backward()</code> walks the graph in reverse and puts the slopes in <code>.grad</code>.',
        '<code>backward()</code> <b>adds</b> to <code>.grad</code>. It does not replace it, and it changes no weight.',
        'So <b>clear the gradients</b> between two training steps with <code>optimizer.zero_grad()</code>. If you forget it, nothing warns you.'
      ],
      caption: 'Each press of backward() runs forward and backward again. Then press zero_grad().',
      fig: function (el) {
        VZ.stage(el, { height: 214, testWidths: W, state: { k: 1 },
          controls: [{ type: 'button', label: 'backward()', primary: true, onClick: function (st) { st.k = Math.min(9, st.k + 1); } },
                     { type: 'button', label: 'zero_grad()', onClick: function (st) { st.k = 0; } }],
          draw: function (ctx, s, st) {
            var k = st.k, mid = s.w / 2, bw = (s.w - 32) / 3;
            [['x (data)', '[2, 3]', C.blue], ['w', '[1.5, −0.5]', C.amber], ['b', '1', C.amber]].forEach(function (b, i) {
              var x = 8 + i * (bw + 8);
              VZ.rrect(ctx, x, 8, bw, 42, 6, { stroke: b[2], width: 1.5 });
              VZ.text(ctx, b[0], x + bw / 2, 20, { size: 11.5, align: 'center', color: C.dim });
              VZ.text(ctx, b[1], x + bw / 2, 38, { size: 12, align: 'center', mono: true, weight: 700, color: b[2] });
            });
            VZ.arrow(ctx, mid, 53, mid, 66, { color: C.dim, width: 1.5, head: 6 });
            seq(ctx, [['pred = (w·x).sum() + b = '], ['2.5', C.blue, 700]], mid, 78, 11.5, true);
            seq(ctx, [['loss = (2.5 − 1)² = '], ['2.25', C.blue, 700]], mid, 98, 11.5, true);
            VZ.rrect(ctx, 8, 112, s.w - 16, 70, 8, { stroke: C.rose, width: 1.5, dash: [5, 4] });
            seq(ctx, [['w.grad = ', C.dim], [k ? '[' + 6 * k + ', ' + 9 * k + ']' : 'None', C.rose, 700]], mid, 134, 14, true);
            seq(ctx, [['b.grad = ', C.dim], [k ? String(3 * k) : 'None', C.rose, 700]], mid, 162, 14, true);
            VZ.text(ctx, k === 0 ? 'Cleared. The weights did not change.' : k === 1 ? 'One backward pass' : k + ' backward passes, added up', mid, 199, { size: 12, align: 'center', weight: 600 });
          } });
      }
    },

    'w10-3': {
      week: 'w10', hash: 'modules', short: 'nn.Module', title: 'nn.Module and parameters',
      points: [
        'A model is an object. Its class is built on <code>nn.Module</code>. It <b>owns its parameters</b> and knows how to compute its output.',
        'A linear layer from n to m has <span class="k k-w">n × m weights</span> and <span class="k k-w">m biases</span>. Together they are its parameters.',
        'Layers in a plain Python list are <span class="k k-e">not found</span>: they never train, and there is no message. Use <code>nn.ModuleList</code>.'
      ],
      caption: 'A model with 2 inputs and 1 output. Change the hidden units and count the parameters.',
      fig: function (el) {
        VZ.stage(el, { height: 196, testWidths: W, state: { h: 8 },
          controls: [{ type: 'slider', key: 'h', label: 'Hidden units', min: 2, max: 16, step: 1, value: 8, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var h = Math.round(st.h), tx = s.w - 146, x0 = 14, x2 = tx - 22, x1 = (x0 + x2) / 2, cy = 91;
            var gap = Math.min(24, 150 / (h - 1)), inY = [cy - 30, cy + 30], hid = VZ.range(h).map(function (i) { return cy + (i - (h - 1) / 2) * gap; });
            hid.forEach(function (y) {
              inY.forEach(function (a) { VZ.line(ctx, x0, a, x1, y, { color: C.amber, width: 1, alpha: 0.45 }); });
              VZ.line(ctx, x1, y, x2, cy, { color: C.amber, width: 1, alpha: 0.45 });
            });
            inY.forEach(function (y) { VZ.circle(ctx, x0, y, 6, { fill: C.blue }); });
            hid.forEach(function (y) { VZ.circle(ctx, x1, y, 3.8, { fill: C.amber }); });
            VZ.circle(ctx, x2, cy, 6, { fill: C.amber });
            VZ.text(ctx, 'line: a weight', 8, 180, { size: 11, color: C.amber });
            VZ.text(ctx, 'amber dot: a bias', 108, 180, { size: 11, color: C.amber });
            VZ.text(ctx, 'fc1: 2 → ' + h, tx, 18, { size: 12, weight: 700 });
            VZ.text(ctx, '2×' + h + ' + ' + h + ' = ' + 3 * h, tx, 40, { size: 13, mono: true, color: C.amber, weight: 600 });
            VZ.text(ctx, 'fc2: ' + h + ' → 1', tx, 76, { size: 12, weight: 700 });
            VZ.text(ctx, h + '×1 + 1 = ' + (h + 1), tx, 98, { size: 13, mono: true, color: C.amber, weight: 600 });
            VZ.line(ctx, tx, 118, s.w - 8, 118, { color: C.axis, width: 1 });
            VZ.text(ctx, 'parameters', tx, 134, { size: 12, color: C.dim });
            VZ.text(ctx, 3 * h + ' + ' + (h + 1) + ' = ' + (4 * h + 1), tx, 156, { size: 15, mono: true, color: C.amber, weight: 700 });
          } });
      }
    },

    'w10-4': {
      week: 'w10', hash: 'loop', short: 'PyTorch loop', title: 'Optimizers and the training loop',
      points: [
        'The five lines: <b>clear, forward, loss, backward, step</b>. <code>zero_grad()</code> empties the old gradients. Without it they add up.',
        '<code>loss.backward()</code> fills <code>.grad</code>. Then <code>optimizer.step()</code> uses it to move the weights. Only this line moves them.',
        '<code>model.eval()</code> changes how some layers behave, for measuring or using the model; <code>model.train()</code> switches back before training goes on.'
      ],
      caption: 'Round 1 of fitting a line with one weight w and one bias b. Go through the five lines.',
      fig: function (el) {
        var CODE = ['optimizer.zero_grad()', 'pred = model(x)', 'loss = loss_fn(pred, y)', 'loss.backward()', 'optimizer.step()'];
        var SAY = ['Empties .grad. Nothing is in it yet.', 'Forward: computes 14 predictions.', 'Compares them with the 14 targets.', 'Fills .grad. The weights stay.', 'Moves the weights, against .grad.'];
        VZ.stage(el, { height: 217, testWidths: W, state: { n: 5 },
          controls: [{ type: 'slider', key: 'n', label: 'Line', min: 1, max: 5, step: 1, value: 5, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var n = Math.round(st.n), moved = n === 5, col2 = s.w * 0.5;
            CODE.forEach(function (c, i) {
              var y = 18 + i * 22, on = i === n - 1;
              if (on) VZ.rrect(ctx, 8, y - 10.5, s.w - 16, 21, 5, { fill: VZ.alpha(C.ink, 0.14), stroke: C.ink, width: 1 });
              VZ.text(ctx, String(i + 1), 18, y, { size: 11.5, color: C.dim, mono: true });
              VZ.text(ctx, c, 36, y, { size: 12.5, mono: true, weight: on ? 700 : 500, color: on ? C.ink : C.dim });
            });
            VZ.line(ctx, 8, 124, s.w - 8, 124, { color: C.axis, width: 1 });
            seq(ctx, [['w ', C.dim], [moved ? '−1.20 → −0.58' : '−1.20', C.amber, 700]], 8, 140, 12);
            seq(ctx, [['b ', C.dim], [moved ? '−0.80 → −0.35' : '−0.80', C.amber, 700]], 8, 160, 12);
            seq(ctx, [['loss ', C.dim], [n >= 3 ? '8.06' : '…', C.blue, 700]], col2 + 6, 140, 12);
            seq(ctx, [['w.grad ', C.dim], [n >= 4 ? '−4.16' : 'empty', C.rose, 700]], col2 + 6, 160, 12);
            seq(ctx, [['b.grad ', C.dim], [n >= 4 ? '−2.98' : 'empty', C.rose, 700]], col2 + 6, 180, 12);
            VZ.text(ctx, SAY[n - 1], s.w / 2, 202, { size: 12, align: 'center', weight: 600 });
          } });
      }
    }
  };
})());
