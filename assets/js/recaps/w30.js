/* Recaps of Week 30: Parameter-efficient fine-tuning.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w30-1'  low-rank matrices
     'w30-2'  the LoRA update and merging
     'w30-3'  rank and alpha
     'w30-4'  QLoRA
     'w30-5'  adapters, prefix tuning and DoRA
   Entry: { week: 'w30', hash: section id in lessons/w30-lora-peft.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* a table of numbers in one color; a stronger tint is a larger number */
  function grid(ctx, M, x, y, cw, ch, col, d, top) {
    M.forEach(function (row, i) { row.forEach(function (v, j) {
      var z = Math.min(1, Math.abs(v) / top);
      VZ.rrect(ctx, x + j * cw + 1, y + i * ch + 1, cw - 3, ch - 3, 5, { fill: VZ.mix(C.panel, col, 0.1 + 0.3 * z) });
      VZ.text(ctx, nd(v, d), x + j * cw + cw / 2 - 0.5, y + i * ch + ch / 2, { size: 13, mono: true, weight: 650, align: 'center' });
    }); });
  }
  function lock(ctx, x, y) {
    ctx.save(); ctx.strokeStyle = C.dim; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(x, y - 2, 3.2, Math.PI, 0); ctx.lineTo(x + 3.2, y + 1); ctx.moveTo(x - 3.2, y - 2); ctx.lineTo(x - 3.2, y + 1); ctx.stroke(); ctx.restore();
    VZ.rrect(ctx, x - 5.5, y, 11, 7, 1.5, { fill: C.dim });
  }

  return {
    'w30-1': {
      week: 'w30', hash: 'rank', short: 'Low rank', title: 'Low-rank matrices',
      points: [
        'A <b>rank-one</b> table is one column of labels times one row of labels. Every row is a multiple of the top labels.',
        'The <b>rank</b> is the smallest number of rank-one tables that add up to it. <b>Low rank</b> means far smaller than both sides.',
        'A table of rank \\(r\\) needs \\({r\\,(m + n)}\\) numbers, not \\(m\\,n\\). So <b>a few labels</b> can set a big table.'
      ],
      caption: 'Switch between the rank-one table and the sum of two, and compare the rows.',
      fig: function (el) {
        /* the lesson's labels */
        var U = [1, 2, -1], V = [3, 0, 1, -2], U2 = [0, 1, 1], V2 = [1, 1, 0, 2];
        VZ.stage(el, { height: 214, testWidths: W, state: { r: 1 },
          controls: [{ type: 'seg', key: 'r', options: [[1, 'rank one'], [2, 'rank two']], value: 1 }],
          draw: function (ctx, s, st) {
            var r = +st.r, side = U.map(function (u, i) { return r === 1 ? [u] : [u, U2[i]]; }), top = r === 1 ? [V] : [V, V2];
            var M = side.map(function (row) { return top[0].map(function (_, j) { return VZ.sum(row.map(function (u, q) { return u * top[q][j]; })); }); });
            var cw = 40, ch = 27, g = 8, x0 = (s.w - (r * cw + g + 4 * cw)) / 2, tx = x0 + r * cw + g, ty = 16 + (2 - r) * ch + r * ch + g;
            grid(ctx, top, tx, 16 + (2 - r) * ch, cw, ch, C.amber, 0, 1.5);
            grid(ctx, side, x0, ty, cw, ch, C.amber, 0, 1.5);
            grid(ctx, M, tx, ty, cw, ch, C.amber, 0, 14);
            VZ.rrect(ctx, tx - 1, ty - 1, 4 * cw + 1, 3 * ch + 1, 7, { stroke: C.amber, width: 1.5 });
            VZ.text(ctx, (r === 1 ? 7 : 14) + ' labels, 12 cells', s.w / 2, ty + 3 * ch + 15, { size: 13.5, weight: 700, color: C.amber, align: 'center' });
            VZ.text(ctx, r === 1 ? 'row 2 is 2 × row 1' : 'row 2 is no multiple of row 1', s.w / 2, ty + 3 * ch + 35, { size: 13, color: C.dim, align: 'center' });
          } });
      }
    },

    'w30-2': {
      week: 'w30', hash: 'merge', short: 'LoRA, merging', title: 'The LoRA update and merging',
      points: [
        'LoRA <b>freezes \\(W\\)</b> and trains two thin matrices beside it: \\(\\kw{B}\\) and \\(\\kw{A}\\). \\(\\kw{B}\\) starts at zero.',
        'The new weight: \\({W\' = W + \\frac{\\alpha}{r}\\,\\kw{B}\\kw{A}}\\). The number \\(\\alpha / r\\) is the <b>scale</b>.',
        '<b>Merging</b> adds the change into \\(W\\) once. The outputs stay the same, and the detour is gone.'
      ],
      caption: 'Move the scale, then switch to the merged table: the output stays the same.',
      fig: function (el) {
        /* the lesson's layer: input, frozen W, A and B of "The LoRA path" */
        var X = [1, 2, -1, 0.5], M = [[0.4, -0.2, 0.6, 1.0], [-0.5, 0.3, 0.2, 0.4], [0.8, 0.1, -0.3, -0.6]], A = [0.5, 1, 0, -1], B = [0.6, -0.4, 0.2];
        VZ.stage(el, { height: 190, testWidths: W, state: { v: 'two', a: 2 },
          controls: [{ type: 'seg', key: 'v', options: [['two', 'two paths'], ['one', 'merged']], value: 'two' },
                     { type: 'slider', key: 'a', label: 'Scale', min: 0, max: 3, step: 0.5, value: 2, fmt: function (v) { return VZ.fmt(v, 1); } }],
          draw: function (ctx, s, st) {
            var a = +st.a, wx = VZ.matvec(M, X), ax = VZ.dot(A, X), det = B.map(function (b) { return a * b * ax; }), out = wx.map(function (v, i) { return v + det[i]; });
            function col(v) { return v.map(function (q) { return [q]; }); }
            var y = 36, ch = 32;
            if (st.v === 'two') {
              var cw = 62, g = (s.w - 12 - 3 * cw) / 2, x1 = 6, x2 = x1 + cw + g, x3 = x2 + cw + g;
              VZ.text(ctx, 'W·x', x1 + cw / 2 + 7, 18, { size: 13, weight: 700, color: C.dim, align: 'center' }); lock(ctx, x1 + cw / 2 - 20, 17);
              VZ.text(ctx, 'detour', x2 + cw / 2, 18, { size: 13, weight: 700, color: C.amber, align: 'center' });
              VZ.text(ctx, 'output', x3 + cw / 2, 18, { size: 13, weight: 700, color: C.green, align: 'center' });
              grid(ctx, col(wx), x1, y, cw, ch, C.dim, 2, 3); grid(ctx, col(det), x2, y, cw, ch, C.amber, 2, 3); grid(ctx, col(out), x3, y, cw, ch, C.green, 2, 3);
              VZ.text(ctx, '+', x2 - g / 2, y + 1.5 * ch, { size: 20, weight: 700, color: C.dim, align: 'center' });
              VZ.text(ctx, '=', x3 - g / 2, y + 1.5 * ch, { size: 20, weight: 700, color: C.dim, align: 'center' });
              VZ.text(ctx, 'detour = scale × B × (A·x)', s.w / 2, 151, { size: 13, color: C.dim, align: 'center' });
              VZ.text(ctx, 'first row: ' + VZ.fmt(a, 1) + ' × 0.6 × 2.00 = ' + nd(det[0], 2), s.w / 2, 173, { size: 13, weight: 700, color: C.amber, align: 'center' });
            } else {
              var mer = M.map(function (row, i) { return row.map(function (w, j) { return w + a * B[i] * A[j]; }); }), c = 46, x0 = (s.w - 5 * c - 30) / 2, ox = x0 + 4 * c + 30;
              VZ.text(ctx, 'merged table W′', x0 + 2 * c, 18, { size: 13, weight: 700, color: C.green, align: 'center' });
              VZ.text(ctx, 'output', ox + c / 2, 18, { size: 13, weight: 700, color: C.green, align: 'center' });
              grid(ctx, mer, x0, y, c, ch, C.green, 2, 3); grid(ctx, col(out), ox, y, c, ch, C.green, 2, 3);
              VZ.arrow(ctx, x0 + 4 * c + 5, y + 1.5 * ch, ox - 5, y + 1.5 * ch, { color: C.dim, head: 7 });
              VZ.text(ctx, '12 numbers, as many as W', s.w / 2, 151, { size: 13, color: C.dim, align: 'center' });
              VZ.text(ctx, 'the same output as two paths', s.w / 2, 173, { size: 13, weight: 700, color: C.green, align: 'center' });
            }
          } });
      }
    },

    'w30-4': {
      week: 'w30', hash: 'qlora', short: 'QLoRA', title: 'QLoRA',
      points: [
        '<b>QLoRA</b> stores the frozen model in <b>4 bits</b>, with a LoRA correction in higher precision beside it.',
        '4 bits name only 16 values. For 7 billion weights, 14 GB become about <b>3.5 GB</b>, plus the scales.',
        'A tiny step on a 4-bit weight is <b>rounded away</b>. Small steps on the correction <b>add up</b>.'
      ],
      caption: 'Move the number of steps, and compare training the correction with training the 4-bit weight.',
      fig: function (el) {
        /* the lesson's weight: 16 levels from −1 to 1, base 0.333, needed 0.50, step 0.1 × what is missing */
        var BASE = -1 + 10 * 2 / 15, NEXT = BASE + 2 / 15, GOAL = 0.5;
        VZ.stage(el, { height: 184, testWidths: W, state: { run: 'ok', n: 20 },
          controls: [{ type: 'seg', key: 'run', label: 'Train', options: [['ok', 'a correction'], ['bad', 'the weight']], value: 'ok' },
                     { type: 'slider', key: 'n', label: 'Steps', min: 0, max: 20, step: 1, value: 20, fmt: String }],
          draw: function (ctx, s, st) {
            var ok = st.run === 'ok', n = +st.n, c = (GOAL - BASE) * (1 - Math.pow(0.9, n)), y = 84;
            function X(q) { return 24 + (q - 0.28) / 0.27 * (s.w - 48); }
            VZ.text(ctx, 'the job needs 0.50', X(GOAL), 18, { size: 12.5, weight: 700, color: C.teal, align: 'center' });
            VZ.line(ctx, X(GOAL), 32, X(GOAL), y + 10, { color: C.teal, width: 2.5 });
            VZ.line(ctx, X(0.28), y, X(0.55), y, { color: C.axis, width: 2 });
            [BASE, NEXT].forEach(function (q) { VZ.line(ctx, X(q), y - 12, X(q), y + 12, { color: C.ink, width: 2.5 }); VZ.text(ctx, VZ.fmt(q, 3), X(q), y + 27, { size: 12.5, mono: true, color: C.dim, align: 'center' }); });
            if (ok) {
              VZ.rrect(ctx, X(BASE), y - 5, X(BASE + c) - X(BASE), 10, 3, { fill: C.amber });
              lock(ctx, X(BASE), y - 27); VZ.circle(ctx, X(BASE), y, 8, { fill: C.dim }); VZ.circle(ctx, X(BASE + c), y, 6.5, { fill: C.green });
            } else VZ.circle(ctx, X(BASE), y, 8, { fill: C.rose });
            VZ.text(ctx, ok ? '0.333 + ' + VZ.fmt(c, 3) + (n > 1 ? ' ≈ ' + VZ.fmt(BASE + c, 2) : ' = ' + VZ.fmt(BASE + c, 3)) : n ? '0.333 + 0.017 = 0.350 → 0.333' : 'the weight: 0.333', s.w / 2, 141, { size: 14, mono: true, weight: 700, color: ok ? C.green : C.rose, align: 'center' });
            VZ.text(ctx, ok ? 'locked base + trained correction' : n ? 'rounded back every time: the step is lost' : 'no step yet', s.w / 2, 164, { size: 13, color: C.dim, align: 'center' });
          } });
      }
    },

    'w30-5': {
      week: 'w30', hash: 'family', short: 'Adapters, DoRA', title: 'Adapters, prefix tuning and DoRA',
      points: [
        '<b>DoRA</b> is LoRA with one more trained number for each output: the <b>length</b> of its weights. It can be merged.',
        '<b>Adapters</b> are small networks after frozen parts. They cannot be merged, so they cost time.',
        '<b>Prefix tuning</b> trains extra keys and values in every block. They take positions of the context.'
      ],
      caption: 'Press each method and see where its amber, trained numbers sit in one block of GPT-2 small.',
      fig: function (el) {
        /* the lesson's counts and typical settings */
        var M = {
          dora: ['DoRA, rank 8: 479,232', 'can be merged: free at use'],
          adapter: ['Adapters, 64 wide: 2,379,264', 'cannot be merged: costs time'],
          prefix: ['Prefix, 20 positions: 368,640', 'takes 20 positions of context']
        };
        VZ.stage(el, { height: 218, testWidths: W, state: { m: 'dora' },
          controls: [{ type: 'seg', key: 'm', options: [['dora', 'DoRA'], ['adapter', 'Adapters'], ['prefix', 'Prefix']], value: 'dora' }],
          draw: function (ctx, s, st) {
            var m = st.m, pair = m === 'dora', ix = 84, iw = s.w - 130, cx = ix + iw / 2;
            function box(y, label, w) { VZ.rrect(ctx, ix, y, w, 25, 6, { fill: C.panel, stroke: C.axis, width: 1.25 }); var tw = VZ.measure(ctx, label, { size: 12.5, weight: 600 }), x = ix + (w - tw - 17) / 2; lock(ctx, x + 5, y + 11); VZ.text(ctx, label, x + 17, y + 13, { size: 12.5, weight: 600, color: C.dim }); }
            VZ.rrect(ctx, ix - 7, 5, iw + 14, 87, 8, { stroke: C.faint, width: 1.25, dash: [5, 4] });
            VZ.text(ctx, '× 12', s.w - 6, 48, { size: 12.5, weight: 700, color: C.dim, align: 'right' });
            VZ.line(ctx, cx, 92, cx, 107, { color: C.axis, width: 2 }); VZ.line(ctx, cx, 132, cx, 139, { color: C.axis, width: 2 });
            box(19, 'feed-forward', iw); box(61, 'attention', pair ? iw - 70 : iw); box(107, 'embeddings', iw);
            for (var i = 0; i < 4; i++) VZ.rrect(ctx, cx - 49 + i * 25, 139, 22, 15, 4, { fill: VZ.mix(C.panel, C.blue, 0.65) });
            VZ.text(ctx, 'input tokens', cx, 167, { size: 12, color: C.dim, align: 'center' });
            if (pair) { var qx = ix + iw - 62; VZ.rrect(ctx, qx, 61, 8, 25, 2, { fill: C.amber }); VZ.text(ctx, 'B', qx + 17, 73.5, { size: 13, weight: 700, color: C.amber, align: 'center' }); VZ.rrect(ctx, qx + 27, 70, 34, 8, 2, { fill: C.amber }); VZ.text(ctx, 'A', qx + 44, 56, { size: 12.5, weight: 700, color: C.amber, align: 'center' }); }
            if (m === 'dora') { VZ.rrect(ctx, ix - 14, 61, 6, 25, 2, { fill: C.amber }); VZ.text(ctx, 'lengths', ix - 19, 74, { size: 12, weight: 650, color: C.amber, align: 'right' }); }
            if (m === 'prefix') { [0, 1].forEach(function (q) { VZ.rrect(ctx, ix - 29, 61 + q * 13.5, 18, 11, 3, { fill: C.amber }); }); VZ.text(ctx, 'keys,', ix - 35, 66, { size: 12, weight: 650, color: C.amber, align: 'right' }); VZ.text(ctx, 'values', ix - 35, 81, { size: 12, weight: 650, color: C.amber, align: 'right' }); }
            if (m === 'adapter') { [48, 9].forEach(function (y) { VZ.rrect(ctx, cx - 40, y, 80, 8, 3, { fill: C.amber }); }); VZ.text(ctx, 'adapter', ix - 11, 52, { size: 12, weight: 650, color: C.amber, align: 'right' }); }
            VZ.text(ctx, M[m][0], s.w / 2, 187, { size: 13.5, weight: 700, color: C.amber, align: 'center' });
            VZ.text(ctx, M[m][1], s.w / 2, 206, { size: 13, color: C.ink, align: 'center' });
          } });
      }
    }
  };
})());
