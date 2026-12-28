/* Recaps of Week 33: Quantization and compression.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w33-1'  floating point and integers
     'w33-2'  scale, zero point and rounding error
     'w33-3'  post-training quantization
     'w33-4'  GPTQ, AWQ and file formats in outline
     'w33-5'  pruning and sparsity
   Entry: { week: 'w33', hash: section id in lessons/w33-quantization.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* pieces of text on one line, centred on cx: [[text, color, weight], ...] */
  function line(ctx, parts, cx, y, size) {
    var o = function (p) { return { size: size, mono: true, weight: p[2] || 500, color: p[1] || C.dim }; };
    var x = cx - VZ.sum(parts.map(function (p) { return VZ.measure(ctx, p[0], o(p)); })) / 2;
    parts.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, o(p)); });
  }

  return {
    'w33-2': {
      week: 'w33', hash: 'affine', short: 'Scale, zero point', title: 'Scale, zero point and rounding error',
      points: [
        'The <b>scale</b> \\(\\kw{s}\\) is the gap between two levels. The <b>zero point</b> \\(\\kw{z}\\) is the integer that stands for 0.',
        'Store: \\({\\kw{q} = \\operatorname{round}(\\kx{x}/\\kw{s}) + \\kw{z}}\\), kept on the grid. Read back: \\({\\ko{\\hat{x}} = \\kw{s}\\,(\\kw{q} - \\kw{z})}\\)',
        'For a weight inside the grid, the <b>rounding error</b> is at most <b>half a scale</b>.'
      ],
      caption: 'Choose a weight and the number of bits, and follow the weight to its level and back.',
      fig: function (el) {
        /* the lesson's five weights and its asymmetric grid */
        var WS = [-0.62, -0.10, 0.04, 0.31, 0.95], BITS = [2, 3, 4, 5, 6, 8];
        VZ.stage(el, { height: 214, testWidths: W, state: { j: 3, b: 2 },
          controls: [{ type: 'seg', key: 'j', label: 'x', options: [0, 2, 3, 4].map(function (i) { return [i, nd(WS[i], 2)]; }), value: 3 },
                     { type: 'slider', key: 'b', label: 'Bits', min: 0, max: 5, step: 1, value: 2, fmt: function (v) { return String(BITS[v]); } }],
          draw: function (ctx, s, st) {
            var N = Math.pow(2, BITS[st.b]) - 1, sc = 1.57 / N, z = Math.round(0.62 / sc), x = WS[+st.j];
            var raw = x / sc, q = VZ.clamp(Math.round(raw) + z, 0, N), back = sc * (q - z), y = 46;
            function X(v) { return 14 + (v + 0.74) / 1.87 * (s.w - 28); }
            var S = String(+sc.toPrecision(4));
            VZ.text(ctx, (N + 1) + ' levels', s.w - 8, 14, { size: 12.5, weight: 650, color: C.amber, align: 'right' });
            VZ.text(ctx, 'five weights', 8, 14, { size: 12.5, weight: 650, color: C.blue });
            VZ.line(ctx, 6, y, s.w - 6, y, { color: C.axis, width: 2 });
            for (var i = 0; i <= N; i++) { var lx = X(sc * (i - z)); VZ.line(ctx, lx, y - 13, lx, y + 13, { color: C.amber, width: N > 31 ? 0.75 : 2, alpha: N > 63 ? 0.45 : 1 }); }
            WS.forEach(function (v, i) { VZ.circle(ctx, X(v), y, i === +st.j ? 6 : 4, { fill: C.blue, alpha: i === +st.j ? 1 : 0.55 }); });
            VZ.circle(ctx, X(back), y, 9.5, { stroke: C.green, width: 2.75 });
            if (Math.abs(back - x) > 0.0005) VZ.line(ctx, X(x), y, X(back), y, { color: C.rose, width: 4 });
            VZ.text(ctx, '0', X(-z * sc), y + 27, { size: 12, mono: true, color: C.amber, align: 'center' });
            VZ.text(ctx, String(N), X((N - z) * sc), y + 27, { size: 12, mono: true, color: C.amber, align: 'center' });
            VZ.text(ctx, 'z = ' + z, X(0), y + 27, { size: 12.5, mono: true, weight: 700, align: 'center' });
            line(ctx, [['s = 1.57 / ' + N + ' = '], [S, C.amber, 700]], s.w / 2, 101, 13);
            line(ctx, [[nd(x, 2), C.blue, 700], [' / ' + S + ' = ' + nd(raw, 2)]], s.w / 2, 127, 13);
            line(ctx, [['q = ' + nd(Math.round(raw), 0) + ' + ' + z + ' = '], [String(q), C.amber, 700]], s.w / 2, 150, 13);
            line(ctx, [[S + ' × (' + q + ' − ' + z + ') = '], [nd(back, 3), C.green, 700]], s.w / 2, 173, 13);
            line(ctx, [['error '], [nd(Math.abs(back - x), 3), C.rose, 700], ['   s / 2 = ' + nd(sc / 2, 3)]], s.w / 2, 200, 13);
          } });
      }
    },

    'w33-3': {
      week: 'w33', hash: 'ptq', short: 'After training', title: 'Post-training quantization',
      points: [
        '<b>Post-training quantization</b>: take a finished model, replace its weights by quantized ones, and train nothing.',
        'Each bit that you remove about <b>doubles the gap</b> between the levels.',
        'So the loss stays flat for a while, and then it climbs: <b>the cliff</b>. Measure it on your own model.'
      ],
      caption: 'Choose the bits and the scale, and read the loss of the tiny GPT from the notebook.',
      fig: function (el) {
        /* the validation losses of the lesson, copied from its notebook */
        var BITS = [8, 6, 5, 4, 3, 2], ROW = { 8: 0.2295, 6: 0.2311, 5: 0.2340, 4: 0.2404, 3: 0.3350, 2: 3.1486 }, ALL = { 8: 0.2297, 6: 0.2325, 5: 0.2333, 4: 0.2735, 3: 0.6934, 2: 4.4639 };
        function ls(v) { return v >= 1 ? VZ.fmt(v, 2) : VZ.fmt(v, 3); }
        VZ.stage(el, { height: 218, testWidths: W, state: { b: 4, sc: 'row' },
          controls: [{ type: 'seg', key: 'b', label: 'Bits', options: BITS.map(function (b) { return [b, String(b)]; }), value: 4 },
                     { type: 'seg', key: 'sc', label: 'Scale', options: [['all', 'one for all'], ['row', 'each row']], value: 'row' }],
          draw: function (ctx, s, st) {
            var b = +st.b, v = (st.sc === 'row' ? ROW : ALL)[b];
            VZ.text(ctx, 'validation loss, lower is better', 8, 14, { size: 12.5, weight: 650 });
            var P = VZ.plot(ctx, { x: 4, y: 26, w: s.w - 8, h: 132 }, { xmin: 9, xmax: 1.4, ymin: 0, ymax: 5, xticks: BITS, yticks: [0, 2, 4] });
            [[ALL, false], [ROW, true]].forEach(function (c) {
              for (var j = 1; j < BITS.length; j++) VZ.line(ctx, P.X(BITS[j - 1]), P.Y(c[0][BITS[j - 1]]), P.X(BITS[j]), P.Y(c[0][BITS[j]]), { color: C.amber, width: 2, dash: c[1] ? null : [4, 4] });
              BITS.forEach(function (q) { VZ.circle(ctx, P.X(q), P.Y(c[0][q]), 4, { fill: c[1] ? C.amber : C.bg, stroke: C.amber, width: 2 }); });
            });
            VZ.circle(ctx, P.X(b), P.Y(v), 8.5, { stroke: C.ink, width: 2 });
            VZ.circle(ctx, P.x + 14, P.y + 14, 4, { fill: C.amber }); VZ.text(ctx, 'each row', P.x + 24, P.y + 14, { size: 12, color: C.amber });
            VZ.circle(ctx, P.x + 14, P.y + 32, 4, { fill: C.bg, stroke: C.amber, width: 2 }); VZ.text(ctx, 'one for all', P.x + 24, P.y + 32, { size: 12, color: C.amber });
            line(ctx, [['loss '], [ls(v), v <= 0.25 ? C.green : C.rose, 700], ['   original 0.230']], s.w / 2, 179, 13);
            line(ctx, [['7 billion weights: '], [VZ.fmt(7 * (b + 0.5) / 8, 1) + ' GB', C.amber, 700], [', not 28']], s.w / 2, 202, 13);
          } });
      }
    },

    'w33-5': {
      week: 'w33', hash: 'pruning', short: 'Pruning', title: 'Pruning and sparsity',
      points: [
        '<b>Pruning</b> sets weights to 0, the smallest first. The <b>sparsity</b> is the share of zeros.',
        'Zeros in random places: each other weight needs <b>16 bits more</b> for its position. This saves memory only <b>above 50&nbsp;%</b>.',
        '<b>Whole rows</b> leave a smaller full matrix, faster on any hardware. The price is a <b>larger error</b>.'
      ],
      caption: 'Remove the weights below 0.12 or 0.20, or four whole rows, and compare the error and the bytes.',
      fig: function (el) {
        /* the lesson's matrix of 80 weights, its 200 inputs and its way to prune */
        var r = VZ.rng(21), SZ = [1, 0.5, 0.9, 0.35, 1.2, 0.7, 0.45, 1];
        var M = VZ.range(8).map(function (i) { return VZ.range(10).map(function () { return VZ.clamp(r.normal() * 0.4 * SZ[i], -1.1, 1.1); }); });
        var X = VZ.range(200).map(function () { return VZ.range(10).map(function () { return r.normal(); }); });
        var order = VZ.range(8).sort(function (a, b) { return VZ.norm(M[a]) - VZ.norm(M[b]); });
        function prune(thr, rows) {
          var dead = order.slice(0, rows), keep = M.map(function (row, i) { return row.map(function (v) { return rows ? dead.indexOf(i) < 0 : Math.abs(v) >= thr; }); }), num = 0, den = 0, left = 0;
          keep.forEach(function (q) { q.forEach(function (v) { if (v) left++; }); });
          X.forEach(function (x) { M.forEach(function (row, i) { var a = 0, c = 0; row.forEach(function (v, j) { a += v * x[j]; if (keep[i][j]) c += v * x[j]; }); num += (a - c) * (a - c); den += a * a; }); });
          return { keep: keep, rows: rows, gone: 80 - left, err: Math.sqrt(num / den), bytes: left * (rows ? 2 : 4) };
        }
        var D = { a: prune(0.12, 0), b: prune(0.2, 0), r: prune(0, 4) };
        VZ.stage(el, { height: 220, testWidths: W, state: { c: 'a' },
          controls: [{ type: 'seg', key: 'c', label: 'Remove', options: [['a', '< 0.12'], ['b', '< 0.20'], ['r', '4 rows']], value: 'a' }],
          draw: function (ctx, s, st) {
            var q = D[st.c], x0 = 8, w = s.w - 16, cw = w / 10, ch = 13.5, pc = function (v) { return Math.round(100 * v) + ' %'; };
            M.forEach(function (row, i) { row.forEach(function (v, j) {
              var x = x0 + j * cw, y = 4 + i * ch;
              if (q.keep[i][j]) VZ.rrect(ctx, x + 1, y + 1, cw - 2, ch - 2, 3, { fill: VZ.alpha(C.blue, 0.14 + 0.86 * Math.min(1, Math.abs(v) / 0.9)) });
              else VZ.rrect(ctx, x + 1.5, y + 1.5, cw - 3, ch - 3, 3, { stroke: C.axis, width: 1 });
            }); });
            VZ.text(ctx, 'zeros ' + q.gone + ' of 80, ' + pc(q.gone / 80), x0, 126, { size: 12.5 });
            VZ.text(ctx, 'error ' + pc(q.err), x0 + w, 126, { size: 13, weight: 700, color: C.rose, align: 'right' });
            [['full grid', 160, C.dim], [q.rows ? 'rows left' : 'with positions', q.bytes, q.bytes < 160 ? C.green : C.rose]].forEach(function (d, j) {
              var y = 152 + j * 24, bx = x0 + 100, bw = w - 100 - 70;
              VZ.text(ctx, d[0], x0, y, { size: 12.5, color: C.dim });
              VZ.rrect(ctx, bx, y - 6, bw * d[1] / 240, 12, 3, { fill: d[2] });
              VZ.text(ctx, d[1] + ' bytes', x0 + w, y, { size: 12.5, mono: true, weight: 700, align: 'right' });
            });
            VZ.text(ctx, q.bytes > 160 ? 'larger than the full grid' : q.rows ? 'half of the full grid' : 'only a little smaller', s.w / 2, 204, { size: 13.5, weight: 700, color: q.bytes < 160 ? C.green : C.rose, align: 'center' });
          } });
      }
    }
  };
})());
