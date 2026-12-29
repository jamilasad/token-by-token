/* Recaps of Week 3: Linear algebra you can see.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w03-1'  vectors, norms and angles
     'w03-2'  dot product and cosine similarity
     'w03-3'  matrices as transformations
     'w03-4'  matrix multiplication and shapes
     'w03-5'  projection and basis
     'w03-6'  rotation, sine and cosine
   Entry: { week: 'w03', hash: section id in lessons/w03-linear-algebra.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number as short as it can be, with a real minus sign; par: in brackets when negative */
  function fv(v, d) { var t = String(+Math.abs(v).toFixed(d == null ? 2 : d)); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function par(v) { var t = fv(v); return t.charAt(0) === '−' ? '(' + t + ')' : t; }
  /* pieces of text with their own colors, centered on cx: [[text, color], ...]. max: the room there is; the letters shrink to fit, to 11 px at least */
  function parts(ctx, list, cx, y, size, max) {
    function wide() { return VZ.sum(list.map(function (p) { return VZ.measure(ctx, p[0], { size: size, mono: true, weight: 700 }); })); }
    var w = wide();
    if (max && w > max) { size = Math.max(11, size * max / w); w = wide(); }
    var x = cx - w / 2;
    list.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, { size: size, mono: true, weight: 700, color: p[1] || C.ink }); });
  }
  /* a plane with the same unit u on both axes; (ox, oy): where (0, 0) lies. Faint lines at the whole numbers */
  function plane(ctx, ox, oy, u, xa, xb, ya, yb) {
    var P = { X: function (v) { return ox + v * u; }, Y: function (v) { return oy - v * u; } }, i;
    for (i = Math.ceil(xa); i <= xb; i++) VZ.line(ctx, P.X(i), P.Y(ya), P.X(i), P.Y(yb), { color: i ? C.grid : C.axis, width: 1 });
    for (i = Math.ceil(ya); i <= yb; i++) VZ.line(ctx, P.X(xa), P.Y(i), P.X(xb), P.Y(i), { color: i ? C.grid : C.axis, width: 1 });
    return P;
  }

  return {
    'w03-1': {
      week: 'w03', hash: 'vectors', short: 'Vectors, length', title: 'Vectors and their length',
      points: [
        'A <b>vector</b> is a list of numbers and also an arrow: \\(\\kx{a} = (3, 1)\\).',
        'Add and stretch item by item: \\({\\kx{a} + \\kw{b} = \\ko{(4, 3)}}\\) and \\(2\\kx{a} = \\ko{(6, 2)}\\).',
        'The <b>norm</b> is its length: \\(\\sqrt{3^2 + 1^2} \\approx \\ko{3.16}\\). Divide a vector by its norm, and its length is 1.'
      ],
      caption: 'Move the two numbers and watch the arrow and its length.',
      fig: function (el) {
        VZ.stage(el, { height: 218, testWidths: W, state: { x: 3, y: 1 },
          controls: [{ type: 'slider', key: 'x', label: 'Right', min: -4, max: 4, step: 1, value: 3, fmt: function (v) { return fv(v); } },
                     { type: 'slider', key: 'y', label: 'Up', min: -4, max: 4, step: 1, value: 1, fmt: function (v) { return fv(v); } }],
          draw: function (ctx, s, st) {
            var x = st.x, y = st.y, u = 17, P = plane(ctx, s.w / 2, 92, u, -4.3, 4.3, -4.3, 4.3), sx = x < 0 ? -1 : 1, sy = y < 0 ? -1 : 1;
            VZ.line(ctx, P.X(0), P.Y(0), P.X(x), P.Y(0), { color: C.ink, width: 1.8, dash: [4, 4] });
            VZ.line(ctx, P.X(x), P.Y(0), P.X(x), P.Y(y), { color: C.ink, width: 1.8, dash: [4, 4] });
            if (x || y) VZ.arrow(ctx, P.X(0), P.Y(0), P.X(x), P.Y(y), { color: C.blue, width: 3.5, head: 11 });
            else VZ.circle(ctx, P.X(0), P.Y(0), 5, { fill: C.blue });
            if (x && y) {
              VZ.label(ctx, fv(Math.abs(x)), P.X(x / 2), P.Y(0) + sy * 11, { size: 11.5, align: 'center', fill: C.bg });
              VZ.label(ctx, fv(Math.abs(y)), P.X(x) + sx * 13, P.Y(y / 2), { size: 11.5, align: 'center', fill: C.bg });
            }
            VZ.label(ctx, '(' + fv(x) + ', ' + fv(y) + ')', P.X(x) + sx * 30, VZ.clamp(P.Y(y) - sy * 8, 25, 165), { size: 12, align: 'center', color: C.blue, fill: C.bg, weight: 700 });
            var q = x * x + y * y;
            parts(ctx, [[fv(x * x) + ' + ' + fv(y * y) + ' = ' + fv(q), C.ink]], s.w / 2, 182, 13);
            parts(ctx, [['length = √' + fv(q) + (Math.sqrt(q) % 1 ? ' ≈ ' : ' = ') + fv(Math.sqrt(q)), C.green]], s.w / 2, 203, 13.5);
          } });
      }
    },

    'w03-2': {
      week: 'w03', hash: 'dot', short: 'Dot product', title: 'Dot product and cosine',
      points: [
        '<b>Dot product:</b> multiply the matching numbers, then add: \\(3 \\times 1 + 1 \\times 2 = \\ko{5}\\).',
        'Above 0 below 90°, <b>0 at a right angle</b>, negative past 90°. It also grows with length.',
        '<b>Cosine similarity</b> divides it by both lengths. Only the direction counts. The result lies between −1 and 1.'
      ],
      caption: 'Turn b, or make it longer. Which number changes?',
      fig: function (el) {
        VZ.stage(el, { height: 218, testWidths: W, state: { g: 45, two: false },
          controls: [{ type: 'slider', key: 'g', label: 'Angle', min: 0, max: 180, step: 5, value: 45, fmt: function (v) { return v + '°'; } },
                     { type: 'toggle', key: 'two', label: 'b twice as long' }],
          draw: function (ctx, s, st) {
            var k = st.two ? 2 : 1, ta = Math.atan2(1, 3), tb = ta + st.g * Math.PI / 180, lb = Math.sqrt(5) * k;
            var b = [lb * Math.cos(tb), lb * Math.sin(tb)], dot = 3 * b[0] + 1 * b[1], cos = dot / (Math.sqrt(10) * lb);
            var u = 23, P = plane(ctx, s.w / 2, 122, u, -4.7, 4.7, -1.6, 4.7), side = Math.sin(tb) < 0 ? -1 : 1;
            VZ.arrow(ctx, P.X(0), P.Y(0), P.X(3), P.Y(1), { color: C.blue, width: 5, head: 13 });
            VZ.arrow(ctx, P.X(0), P.Y(0), P.X(b[0]), P.Y(b[1]), { color: C.amber, width: 3, head: 11 });
            var pts = VZ.linspace(ta, tb, 30).map(function (t) { return [P.X(0) + 24 * Math.cos(t), P.Y(0) - 24 * Math.sin(t)]; });
            if (st.g === 90) {
              var c = Math.cos(ta) * 15, d = Math.sin(ta) * 15;
              VZ.poly(ctx, [[P.X(0) + c, P.Y(0) - d], [P.X(0) + c - d, P.Y(0) - d - c], [P.X(0) - d, P.Y(0) - c]], { stroke: C.violet, width: 2, close: false });
            } else if (st.g) VZ.poly(ctx, pts, { stroke: C.violet, width: 2.4, close: false });
            VZ.text(ctx, 'a', P.X(3) + 12, P.Y(1) + 9, { size: 14, weight: 700, color: C.blue, align: 'center' });
            VZ.label(ctx, 'b', P.X(b[0]) - side * 13 * Math.sin(tb), P.Y(b[1]) - side * 13 * Math.cos(tb), { size: 13, weight: 700, color: C.amber, align: 'center', fill: C.bg });
            parts(ctx, [['a · b = 3 × ', C.ink], [par(b[0]), C.amber], [' + 1 × ', C.ink], [par(b[1]), C.amber], [' = ', C.ink], [fv(dot), C.green]], s.w / 2, 182, 12, s.w - 16);
            parts(ctx, [['cosine = ' + fv(dot) + ' ÷ (3.16 × ' + fv(lb) + ') = ', C.ink], [fv(cos), C.green]], s.w / 2, 203, 12, s.w - 16);
          } });
      }
    },

    'w03-3': {
      week: 'w03', hash: 'matrices', short: 'Matrices move space', title: 'A matrix moves space',
      points: [
        'A <b>matrix</b> takes an arrow to a new arrow: each row is dotted with the arrow.',
        'Its <b>columns</b> are where (1, 0) and (0, 1) land. They decide where all other arrows go.',
        'A turn or a flip is a matrix. Straight lines stay straight, and (0, 0) does not move.'
      ],
      caption: 'Choose a matrix. The dashed F moves to the green F.',
      fig: function (el) {
        var F = [[0, 0], [0.4, 0], [0.4, 0.8], [1, 0.8], [1, 1.15], [0.4, 1.15], [0.4, 1.65], [1.3, 1.65], [1.3, 2], [0, 2]];
        var h = Math.SQRT1_2, M = { ex: [[2, 1], [0, 1]], turn: [[h, -h], [h, h]], flip: [[-1, 0], [0, 1]] };
        VZ.stage(el, { height: 212, testWidths: W, state: { m: 'ex' },
          controls: [{ type: 'seg', key: 'm', label: 'Matrix', options: [['ex', 'Example'], ['turn', 'Turn 45°'], ['flip', 'Flip']] }],
          draw: function (ctx, s, st) {
            var A = M[st.m], col = [C.blue, C.amber];
            for (var i = 0; i < 2; i++) for (var j = 0; j < 2; j++) VZ.text(ctx, fv(A[i][j]), 34 + j * 46, 22 + i * 24, { size: 14, mono: true, weight: 700, align: 'center', color: col[j] });
            VZ.poly(ctx, [[15, 10], [9, 10], [9, 58], [15, 58]], { stroke: C.dim, width: 1.8, close: false });
            VZ.poly(ctx, [[99, 10], [105, 10], [105, 58], [99, 58]], { stroke: C.dim, width: 1.8, close: false });
            VZ.text(ctx, '(1, 0) → (' + fv(A[0][0]) + ', ' + fv(A[1][0]) + ')', 120, 22, { size: 12.5, mono: true, weight: 700, color: C.blue });
            VZ.text(ctx, '(0, 1) → (' + fv(A[0][1]) + ', ' + fv(A[1][1]) + ')', 120, 46, { size: 12.5, mono: true, weight: 700, color: C.amber });
            var u = 40, P = plane(ctx, s.w / 2 - 1.6 * u, 184, u, -1.8, 4.9, -0.4, 2.6);
            function shape(Q, o) { VZ.poly(ctx, F.map(function (p) { var q = VZ.matvec(Q, p); return [P.X(q[0]), P.Y(q[1])]; }), o); }
            shape(A, { fill: VZ.alpha(C.green, 0.4), stroke: C.green, width: 2 });
            shape([[1, 0], [0, 1]], { stroke: C.ink, width: 1.4, dash: [4, 4] });
            [0, 1].forEach(function (j) { VZ.arrow(ctx, P.X(0), P.Y(0), P.X(A[0][j]), P.Y(A[1][j]), { color: col[j], width: 3.2, head: 10 }); });
            VZ.circle(ctx, P.X(0), P.Y(0), 4, { fill: C.ink });
          } });
      }
    },

    'w03-4': {
      week: 'w03', hash: 'matmul', short: 'Matrix product', title: 'Matrix multiplication',
      points: [
        'Row i, column j of \\(AB\\) is <b>row i of A dotted with column j of B</b>.',
        '\\((n, k)\\) @ \\((k, m)\\) gives \\((n, m)\\). The <b>inner sizes must match</b>, and they disappear.',
        '<b>Order matters:</b> in \\(ABv\\), B acts first. The <b>transpose</b> (<code>A.T</code>) turns rows into columns.'
      ],
      caption: 'Choose a place in AB and see what makes it.',
      fig: function (el) {
        var A = [[1, 2, 0], [3, 0, 1]], B = [[2, 1], [1, 0], [4, 3]], Z = VZ.matmul(A, B);
        VZ.stage(el, { height: 200, testWidths: W, state: { p: 0 },
          controls: [{ type: 'seg', key: 'p', label: 'Place', options: [[0, '0, 0'], [1, '0, 1'], [2, '1, 0'], [3, '1, 1']] }],
          draw: function (ctx, s, st) {
            var r = Math.floor(st.p / 2), c = st.p % 2, cw = 28, ch = 26, x0 = (s.w - 7 * cw - 48) / 2;
            function grid(Mx, x, y, name, color, on) {
              VZ.text(ctx, name, x + Mx[0].length * cw / 2, 15, { size: 13, weight: 700, align: 'center', color: color });
              Mx.forEach(function (row, i) { row.forEach(function (v, j) {
                var lit = on(i, j);
                VZ.rrect(ctx, x + j * cw + 1, y + i * ch + 1, cw - 2, ch - 2, 4, { fill: lit ? color : VZ.mix(C.panel, color, 0.22) });
                VZ.text(ctx, String(v), x + j * cw + cw / 2, y + i * ch + ch / 2 + 0.5, { size: 13, mono: true, weight: 700, align: 'center', color: lit ? VZ.on(color) : C.ink });
              }); });
              VZ.text(ctx, '(' + Mx.length + ', ' + Mx[0].length + ')', x + Mx[0].length * cw / 2, 122, { size: 12, mono: true, align: 'center', color: C.dim });
            }
            var xb = x0 + 3 * cw + 24, xz = xb + 2 * cw + 24;
            grid(A, x0, 43, 'A', C.blue, function (i) { return i === r; });
            grid(B, xb, 30, 'B', C.amber, function (i, j) { return j === c; });
            grid(Z, xz, 43, 'AB', C.green, function (i, j) { return i === r && j === c; });
            VZ.text(ctx, '@', x0 + 3 * cw + 12, 69, { size: 13, align: 'center', color: C.dim });
            VZ.text(ctx, '=', xb + 2 * cw + 12, 69, { size: 15, align: 'center', color: C.dim });
            VZ.text(ctx, 'row ' + r + ' of A, column ' + c + ' of B', s.w / 2, 146, { size: 12.5, align: 'center' });
            var list = [];
            B.forEach(function (row, i) { if (i) list.push([' + ', C.ink]); list.push([String(A[r][i]), C.blue], [' × ', C.ink], [String(row[c]), C.amber]); });
            list.push([' = ', C.ink], [String(Z[r][c]), C.green]);
            parts(ctx, list, s.w / 2, 167, 13);
            VZ.text(ctx, 'inner sizes: 3 and 3, they match', s.w / 2, 187, { size: 12, align: 'center', color: C.dim });
          } });
      }
    },

    'w03-6': {
      week: 'w03', hash: 'turn', short: 'Turn an arrow', title: 'Turn an arrow',
      points: [
        'An arrow of length 1 at the angle \\(\\kb{\\theta}\\) has its tip at \\((\\cos \\kb{\\theta}, \\sin \\kb{\\theta})\\): <b>cosine</b> across, <b>sine</b> up. In <b>radians</b>, half a turn is π ≈ 3.14.',
        'The <b>turn matrix</b> has the columns \\(\\kx{(\\cos \\theta, \\sin \\theta)}\\) and \\(\\kw{(-\\sin \\theta, \\cos \\theta)}\\).',
        'So \\((x_1, x_2)\\) lands on \\((x_1 \\cos \\kb{\\theta} - x_2 \\sin \\kb{\\theta},\\; x_1 \\sin \\kb{\\theta} + x_2 \\cos \\kb{\\theta})\\). Its length stays.'
      ],
      caption: 'Turn the two basic arrows. Their tips are the columns of the matrix.',
      fig: function (el) {
        VZ.stage(el, { height: 218, testWidths: W, state: { a: 30 },
          controls: [{ type: 'slider', key: 'a', label: 'Angle', min: -180, max: 180, step: 5, value: 30, fmt: function (v) { return fv(v) + '°'; } }],
          draw: function (ctx, s, st) {
            var a = st.a * Math.PI / 180, c = Math.cos(a), n = Math.sin(a), u = 74, ox = 14 + u, oy = 100, narrow = s.w < 340;
            if (narrow) { u = 66; ox = 12 + u; }
            VZ.line(ctx, ox - u, oy, ox + u, oy, { color: C.axis, width: 1 }); VZ.line(ctx, ox, oy - u, ox, oy + u, { color: C.axis, width: 1 });
            VZ.circle(ctx, ox, oy, u, { stroke: C.dim, width: 1.2 });
            var arc = [], i; for (i = 0; i <= 40; i++) arc.push([ox + 20 * Math.cos(a * i / 40), oy - 20 * Math.sin(a * i / 40)]);
            VZ.poly(ctx, arc, { stroke: C.violet, width: 3, close: false });
            VZ.arrow(ctx, ox, oy, ox - n * u, oy - c * u, { color: C.amber, width: 3.4, head: 11 });
            VZ.arrow(ctx, ox, oy, ox + c * u, oy - n * u, { color: C.blue, width: 3.4, head: 11 });
            /* the matrix, with the two tips as its columns */
            var mx = ox + u + (s.w - ox - u) / 2, dx = narrow ? 30 : 36, M = [[c, -n], [n, c]], col = [C.blue, C.amber], r, j;
            VZ.text(ctx, 'the matrix', mx, 48, { size: 12, align: 'center', color: C.dim });
            for (r = 0; r < 2; r++) for (j = 0; j < 2; j++) VZ.text(ctx, fv(M[r][j]), mx + (j ? dx : -dx), 78 + r * 30, { size: 14.5, mono: true, weight: 700, align: 'center', color: col[j] });
            [-1, 1].forEach(function (d) { var x = mx + d * (dx + 27); VZ.poly(ctx, [[x - d * 6, 62], [x, 62], [x, 124], [x - d * 6, 124]], { stroke: C.dim, width: 1.8, close: false }); });
            VZ.text(ctx, fv(st.a) + '° = ' + fv(a) + ' rad', mx, 148, { size: 12.5, align: 'center', weight: 700, color: C.violet });
            var o = { size: 12.5, mono: true, weight: 700, color: C.blue, align: narrow ? 'center' : 'right' };
            VZ.text(ctx, '(1, 0) → (' + fv(c) + ', ' + fv(n) + ')', narrow ? s.w / 2 : s.w / 2 - 6, narrow ? 184 : 200, o);
            o.color = C.amber; o.align = narrow ? 'center' : 'left';
            VZ.text(ctx, '(0, 1) → (' + fv(-n) + ', ' + fv(c) + ')', narrow ? s.w / 2 : s.w / 2 + 6, narrow ? 203 : 200, o);
          } });
      }
    }
  };
})());
