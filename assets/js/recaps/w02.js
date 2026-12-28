/* Recaps of Week 2: NumPy and thinking in arrays.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w02-1'  shape, axis and dtype
     'w02-2'  indexing and slicing
     'w02-3'  broadcasting rules
     'w02-4'  vectorization
     'w02-5'  random numbers and seeds
   Entry: { week: 'w02', hash: section id in lessons/w02-numpy.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* one cell of a table. (x, y) is its upper left corner. o: fill, ink, stroke, dash, size, alpha */
  function cell(ctx, x, y, w, h, str, o) {
    o = o || {}; var fill = o.fill || C.panel;
    VZ.rrect(ctx, x + 1, y + 1, w - 2, h - 2, 4, { fill: fill, stroke: o.stroke || null, width: 1.4, dash: o.dash, alpha: o.alpha });
    VZ.text(ctx, str, x + w / 2, y + h / 2 + 0.5, { size: o.size || 12, mono: true, weight: 700, align: 'center', color: o.ink || C.ink, alpha: o.alpha });
  }
  /* pieces of text with their own colors, centered on cx: [[text, color], ...] */
  function parts(ctx, list, cx, y, size) {
    var x = cx - VZ.sum(list.map(function (p) { return VZ.measure(ctx, p[0], { size: size, mono: true, weight: 700 }); })) / 2;
    list.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, { size: size, mono: true, weight: 700, color: p[1] || C.ink }); });
  }
  return {
    'w02-1': {
      week: 'w02', hash: 'shape', short: 'Shape and dtype', title: 'Shape, axis and dtype',
      points: [
        'The <b>shape</b> has one number for each axis. This table has the shape (3,\u00a04): 3 rows and 4 columns.',
        '<b>Axis 0</b> goes from row to row, so from text to text. <b>Axis 1</b> goes from word to word.',
        'All items have one <b>dtype</b>, such as <code>int64</code> (whole numbers) or <code>float64</code> (decimals). In <code>int64</code>, 6.9 is stored as 6.'
      ],
      caption: 'Choose an axis and see which way it goes.',
      fig: function (el) {
        var T = [[6, 3, 1, 0], [4, 0, 3, 3], [10, 4, 2, 0]], ROWS = ['letter', 'report', 'story'], COLS = ['the', 'river', 'bank', 'loan'];
        VZ.stage(el, { height: 188, testWidths: W, state: { ax: 0 },
          controls: [{ type: 'seg', key: 'ax', label: 'Axis', options: [[0, 'Axis 0'], [1, 'Axis 1']] }],
          draw: function (ctx, s, st) {
            var one = st.ax === 1, cw = 44, ch = 25, x0 = Math.round((s.w - 4 * cw - 30) / 2) + 30, y0 = 25;
            COLS.forEach(function (n, j) { VZ.text(ctx, n, x0 + (j + 0.5) * cw, 15, { size: 12, align: 'center', color: one ? C.ink : C.dim, weight: one ? 700 : 500 }); });
            T.forEach(function (row, i) {
              VZ.text(ctx, ROWS[i], x0 - 8, y0 + (i + 0.5) * ch, { size: 12, align: 'right', color: one ? C.dim : C.ink, weight: one ? 500 : 700 });
              row.forEach(function (v, j) {
                var lit = one ? i === 0 : j === 0;
                cell(ctx, x0 + j * cw, y0 + i * ch, cw, ch, String(v), { fill: lit ? C.blue : VZ.mix(C.panel, C.blue, 0.2), ink: lit ? VZ.on(C.blue) : C.ink });
              });
            });
            if (one) VZ.arrow(ctx, x0 + 6, y0 + 3 * ch + 10, x0 + 4 * cw - 6, y0 + 3 * ch + 10, { color: C.ink, width: 2.5 });
            else VZ.arrow(ctx, x0 + 4 * cw + 12, y0 + 5, x0 + 4 * cw + 12, y0 + 3 * ch - 5, { color: C.ink, width: 2.5 });
            parts(ctx, [['shape (', C.dim], ['3', one ? C.dim : C.blue], [', ', C.dim], ['4', one ? C.blue : C.dim], [')', C.dim]], s.w / 2, 127, 17);
            VZ.text(ctx, one ? 'axis 1: 4 columns, one for each word' : 'axis 0: 3 rows, one for each text', s.w / 2, 150, { size: 12.5, align: 'center', weight: 700 });
            VZ.text(ctx, 'dtype int64: whole numbers only', s.w / 2, 172, { size: 12, align: 'center', color: C.dim });
          } });
      }
    },

    'w02-2': {
      week: 'w02', hash: 'indexing', short: 'Indexing, slicing', title: 'Indexing and slicing',
      points: [
        '<code>a[2,\u00a05]</code> is one number: row 2, then column 5. Both counts start at 0.',
        'A slice such as <code>1:4</code> takes 1, 2 and 3. It ends <b>before</b> the stop. A colon alone means all.',
        'A single number <b>removes its axis</b>. A slice keeps its axis, even when it takes one row only.'
      ],
      caption: 'Each number spells its place: 25 is in row 2, column 5. Choose what to select.',
      fig: function (el) {
        var SEL = [{ code: 'a[2, 5]', rows: [2], cols: [5], shape: '()', say: 'one number, no axis is left' },
                   { code: 'a[2, :]', rows: [2], cols: [0, 1, 2, 3, 4, 5, 6, 7], shape: '(8,)', say: 'row 2 with all its columns' },
                   { code: 'a[1:4, :]', rows: [1, 2, 3], cols: [0, 1, 2, 3, 4, 5, 6, 7], shape: '(3, 8)', say: 'rows 1, 2, 3: it stops before 4' }];
        VZ.stage(el, { height: 206, testWidths: W, state: { k: 2 },
          controls: [{ type: 'seg', key: 'k', label: 'Select', options: [[0, 'a[2, 5]'], [1, 'a[2, :]'], [2, 'a[1:4, :]']] }],
          draw: function (ctx, s, st) {
            var q = SEL[st.k], cw = Math.min(36, (s.w - 36) / 8), ch = 20, x0 = (s.w - 8 * cw - 18) / 2 + 18, y0 = 22;
            for (var j = 0; j < 8; j++) { var cj = q.cols.indexOf(j) >= 0; VZ.text(ctx, String(j), x0 + (j + 0.5) * cw, 13, { size: 11.5, mono: true, align: 'center', color: cj ? C.amber : C.dim, weight: cj ? 700 : 500 }); }
            for (var i = 0; i < 6; i++) {
              var ri = q.rows.indexOf(i) >= 0;
              VZ.text(ctx, String(i), x0 - 7, y0 + (i + 0.5) * ch, { size: 11.5, mono: true, align: 'right', color: ri ? C.amber : C.dim, weight: ri ? 700 : 500 });
              for (j = 0; j < 8; j++) {
                var on = ri && q.cols.indexOf(j) >= 0;
                cell(ctx, x0 + j * cw, y0 + i * ch, cw, ch, String(10 * i + j), { size: 11.5, fill: on ? C.amber : VZ.mix(C.panel, C.blue, 0.2), ink: on ? VZ.on(C.amber) : C.ink });
              }
            }
            parts(ctx, [[q.code, C.amber], ['  shape ', C.dim], [q.shape, C.green]], s.w / 2, 166, 14);
            VZ.text(ctx, q.say, s.w / 2, 190, { size: 12.5, align: 'center' });
          } });
      }
    },

    'w02-3': {
      week: 'w02', hash: 'broadcasting', short: 'Broadcasting', title: 'Broadcasting: two shapes',
      points: [
        '<b>Line up the two shapes from the right.</b> If one shape is shorter, put 1s on its left.',
        'Each pair of sizes must be <b>equal</b>, or <b>one of them 1</b>. If not, NumPy stops with a <span class="k k-e">ValueError</span>.',
        'An axis of size 1 is <b>repeated</b> to match the other one. NumPy makes no real copy, so this needs no memory.'
      ],
      caption: 'Choose the shape of b. Dashed cells are repeats.',
      fig: function (el) {
        var CASES = {
          '4': { q: [1, 4], right: '4 and 4: equal', left: '3 and 1: the 1 repeats', b: function (i, j) { return 100 * (j + 1); }, own: function (i) { return i === 0; } },
          '3': { q: [1, 3], right: '4 and 3: not equal, and no 1', left: '3 and 1: the 1 repeats', bad: true },
          '31': { q: [3, 1], right: '4 and 1: the 1 repeats', left: '3 and 3: equal', b: function (i) { return 100 * (i + 1); }, own: function (i, j) { return j === 0; } } };
        VZ.stage(el, { height: 208, testWidths: W, state: { b: '4' },
          controls: [{ type: 'seg', key: 'b', label: 'b', options: [['4', '(4,)'], ['3', '(3,)'], ['31', '(3, 1)']] }],
          draw: function (ctx, s, st) {
            var K = CASES[st.b], bad = !!K.bad, i, j;
            /* the two shapes over each other, and the shape of the result */
            [['a', [3, 4], C.blue, 18], ['b', K.q, C.amber, 45]].forEach(function (r) {
              VZ.text(ctx, r[0], 20, r[3], { size: 14, mono: true, weight: 700, align: 'right', color: r[2] });
              r[1].forEach(function (v, d) {
                var added = r[0] === 'b' && d === 0 && st.b !== '31';   /* a 1 that was put on the left */
                cell(ctx, 30 + d * 38, r[3] - 12, 36, 24, String(v), { size: 13, fill: added ? C.bg : VZ.mix(C.panel, r[2], 0.35), stroke: added ? r[2] : null, dash: added ? [3, 3] : null });
              });
            });
            VZ.line(ctx, 8, 62, 106, 62, { color: C.axis, width: 1.5 });
            if (bad) { VZ.text(ctx, '?', 48, 77, { size: 14, mono: true, weight: 700, align: 'center', color: C.rose }); VZ.text(ctx, '✗', 86, 77, { size: 15, weight: 700, align: 'center', color: C.rose }); }
            else [3, 4].forEach(function (v, d) { cell(ctx, 30 + d * 38, 65, 36, 24, String(v), { size: 13, fill: VZ.mix(C.panel, C.green, 0.35) }); });
            /* the table a */
            var aw = Math.min(34, (s.w - 126) / 4), ax = s.w - 8 - 4 * aw;
            VZ.text(ctx, 'a', ax + 2 * aw, 13, { size: 13, mono: true, weight: 700, align: 'center', color: C.blue });
            for (i = 0; i < 3; i++) for (j = 0; j < 4; j++) cell(ctx, ax + j * aw, 23 + i * 20, aw, 20, String(10 * (i + 1) + j), { size: 11.5, fill: VZ.mix(C.panel, C.blue, 0.25) });
            /* how each pair is judged, from the right */
            VZ.text(ctx, 'right pair: ' + K.right, 8, 102, { size: 12, weight: 700, color: bad ? C.rose : C.ink });
            VZ.text(ctx, 'left pair: ' + K.left, 8, 119, { size: 12, color: C.ink });
            var gw = Math.min(36, (s.w - 36) / 8), bx = 8, rx = s.w - 8 - 4 * gw, y0 = 142;
            VZ.text(ctx, bad ? 'b' : 'b, repeated', bx + 2 * gw, 134, { size: 12, weight: 700, align: 'center', color: C.amber });
            VZ.text(ctx, 'a + b', rx + 2 * gw, 134, { size: 12, weight: 700, align: 'center', color: bad ? C.rose : C.green });
            if (bad) {
              for (j = 0; j < 4; j++) cell(ctx, bx + j * gw, y0, gw, 20, j < 3 ? String(100 * (j + 1)) : '?', { size: 11.5, fill: j < 3 ? VZ.mix(C.panel, C.amber, 0.35) : C.bg, stroke: j < 3 ? null : C.rose, ink: j < 3 ? C.ink : C.rose });
              VZ.rrect(ctx, rx + 1, y0 + 1, 4 * gw - 2, 58, 6, { fill: VZ.alpha(C.rose, 0.16), stroke: C.rose, width: 1.5 });
              VZ.text(ctx, 'ValueError', rx + 2 * gw, y0 + 30, { size: 14, mono: true, weight: 700, align: 'center', color: C.rose });
              return;
            }
            for (i = 0; i < 3; i++) for (j = 0; j < 4; j++) {
              var own = K.own(i, j), v = K.b(i, j);
              cell(ctx, bx + j * gw, y0 + i * 20, gw, 20, String(v), { size: 11.5, fill: own ? VZ.mix(C.panel, C.amber, 0.35) : C.bg, stroke: own ? null : VZ.alpha(C.amber, 0.6), dash: own ? null : [3, 2], ink: own ? C.ink : C.dim });
              cell(ctx, rx + j * gw, y0 + i * 20, gw, 20, String(10 * (i + 1) + j + v), { size: 11.5, fill: VZ.mix(C.panel, C.green, 0.3) });
            }
          } });
      }
    },

    'w02-4': {
      week: 'w02', hash: 'vectorize', short: 'Whole arrays', title: 'Vectorization: whole arrays',
      points: [
        '<b>Vectorization</b> replaces a Python loop with one operation on whole arrays, such as <code>(a\u00a0*\u00a0b).sum()</code>.',
        'The <b>arithmetic is the same</b>: here 4 multiplications, either way. The answer is 37 both times.',
        'The loop prepares for every item. The array has one dtype, so it <b>prepares once</b>. That makes it much faster.'
      ],
      caption: 'Compare the loop with the array. The block widths are only a drawing.',
      fig: function (el) {
        var A = [6, 3, 1, 0], B = [3, 5, 4, 4];
        VZ.stage(el, { height: 217, testWidths: W, state: { m: 'array' },
          controls: [{ type: 'seg', key: 'm', label: 'Way', options: [['loop', 'Loop'], ['array', 'Array']] }],
          draw: function (ctx, s, st) {
            var arr = st.m === 'array', cw = Math.min(40, (s.w - 132) / 4), x0 = 50;
            [['a', A, C.blue], ['b', B, C.amber], ['a * b', A.map(function (v, i) { return v * B[i]; }), C.green]].forEach(function (r, i) {
              VZ.text(ctx, r[0], x0 - 7, 18 + i * 22, { size: 12.5, mono: true, weight: 700, align: 'right', color: r[2] });
              r[1].forEach(function (v, j) { cell(ctx, x0 + j * cw, 7 + i * 22, cw, 22, String(v), { fill: VZ.mix(C.panel, r[2], 0.3) }); });
            });
            var sx = x0 + 4 * cw + 12, sw = s.w - 8 - sx;
            VZ.text(ctx, 'sum', sx + sw / 2, 40, { size: 12, align: 'center', color: C.dim });
            cell(ctx, sx, 51, sw, 22, '37', { size: 13, fill: VZ.mix(C.panel, C.green, 0.45) });
            VZ.text(ctx, arr ? 'total = (a * b).sum()' : 'total = total + a[i] * b[i]', s.w / 2, 90, { size: 12.5, mono: true, weight: 700, align: 'center' });
            /* what each way does, block after block */
            var unit = (s.w - 16) / 4;
            function prep(x, y, w, a) { VZ.rrect(ctx, x, y, w, 20, 4, { fill: C.axis, alpha: a }); VZ.text(ctx, 'prepare', x + w / 2, y + 10.5, { size: 11, align: 'center', weight: 600, alpha: a }); }
            function mult(x, y, w, a) { VZ.rrect(ctx, x, y, w, 20, 4, { fill: C.green, alpha: a }); VZ.text(ctx, '×', x + w / 2, y + 10.5, { size: 13, align: 'center', weight: 800, color: VZ.on(C.green), alpha: a }); }
            var la = arr ? 0.32 : 1, aa = arr ? 1 : 0.32, i;
            VZ.text(ctx, 'loop: prepares 4 times', 8, 111, { size: 12, weight: 700, alpha: la });
            for (i = 0; i < 4; i++) { prep(8 + i * unit, 122, unit * 0.68, la); mult(8 + i * unit + unit * 0.68 + 2, 122, unit * 0.32 - 4, la); }
            VZ.text(ctx, 'array: prepares once', 8, 157, { size: 12, weight: 700, alpha: aa });
            prep(8, 168, unit * 0.68, aa);
            for (i = 0; i < 4; i++) mult(8 + unit * 0.68 + 2 + i * unit * 0.32, 168, unit * 0.32 - 4, aa);
            VZ.text(ctx, 'measured, 1,000,000 items: ' + (arr ? '0.52 ms' : '141 ms'), s.w / 2, 205, { size: 12, align: 'center', color: C.dim });
          } });
      }
    },

    'w02-5': {
      week: 'w02', hash: 'random', short: 'Random numbers', title: 'Random numbers and seeds',
      points: [
        'The <span class="k k-w">seed</span> says where the list of random numbers starts. The same seed gives the same numbers, in the same order.',
        'The <span class="k k-t">bell curve</span> (normal distribution): most numbers are close to 0. Few are beyond 2 or below −2.',
        'A small run can mislead. With 20 draws, two seeds look very different. With 5,000 they look alike.'
      ],
      caption: 'Change seed and draws. NumPy’s own numbers will differ.',
      fig: function (el) {
        /* the same lists as in the lesson */
        var L = [0, 1].map(function (seed) { var r = VZ.rng(1000 + seed * 77); return VZ.range(5000).map(function () { return r.normal(); }); });
        VZ.stage(el, { height: 188, testWidths: W, state: { sd: 0, n: 5000 },
          controls: [{ type: 'seg', key: 'sd', label: 'Seed', options: [[0, '0'], [1, '1']] },
                     { type: 'seg', key: 'n', label: 'Draws', options: [[20, '20'], [5000, '5,000']] }],
          draw: function (ctx, s, st) {
            var x = L[st.sd], n = st.n, h = VZ.range(16).map(function () { return 0; });
            for (var i = 0; i < n; i++) { var b = Math.floor((x[i] + 4) / 0.5); if (b >= 0 && b < 16) h[b]++; }
            VZ.text(ctx, 'seed ' + st.sd + ' gives: ' + x.slice(0, 3).map(function (v) { return nd(v); }).join(', ') + ', …', s.w / 2, 16, { size: 12.5, mono: true, weight: 700, align: 'center', color: C.blue });
            var px = 8, pw = s.w - 16, base = 146, H = 112, top = 0.36;
            function X(v) { return px + (v + 4) / 8 * pw; }
            function Y(v) { return base - v / top * H; }
            h.forEach(function (c, i) { if (c) VZ.rrect(ctx, X(-4 + i * 0.5) + 1, Y(c / n), pw / 16 - 2, base - Y(c / n), 2, { fill: C.blue }); });
            VZ.poly(ctx, VZ.linspace(-4, 4, 121).map(function (v) { return [X(v), Y(0.5 * Math.exp(-v * v / 2) / Math.sqrt(2 * Math.PI))]; }), { stroke: C.teal, width: 3, close: false });
            VZ.line(ctx, px, base + 0.5, px + pw, base + 0.5, { color: C.axis, width: 1 });
            [-4, -2, 0, 2, 4].forEach(function (v) { VZ.text(ctx, (v < 0 ? '−' : '') + Math.abs(v), VZ.clamp(X(v), px + 7, px + pw - 5), base + 12, { size: 11.5, align: 'center', color: C.dim }); });
            VZ.label(ctx, 'bell curve', X(2.4), Y(0.13), { size: 12, align: 'center', color: C.teal, fill: C.bg, weight: 700 });
            var avg = VZ.mean(x.slice(0, n));
            VZ.text(ctx, (n === 20 ? '20' : '5,000') + ' draws, average ' + nd(avg, 3), s.w / 2, 175, { size: 12.5, align: 'center', weight: 700 });
          } });
      }
    }
  };
})());
