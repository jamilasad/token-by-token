/* Recaps of Week 24: Reproducing GPT-2.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w24-1'  GPT-2 architecture details
     'w24-2'  weight tying and init
     'w24-3'  AdamW groups, warmup and cosine decay
     'w24-4'  gradient clipping and accumulation
     'w24-5'  mixed precision and compilation
   Entry: { week: 'w24', hash: section id in lessons/w24-reproduce-gpt2.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function commas(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function sup(n) { return String(n).replace('-', '⁻').replace(/\d/g, function (q) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[+q]; }); }

  return {
    'w24-2': {
      week: 'w24', hash: 'tying', short: 'Tying and init', title: 'Weight tying and initialization',
      points: [
        '<b>Weight tying</b> means one table for two jobs: it turns a token into a vector, and it scores the next token.',
        'Start weights with a spread of <b>0.02</b>. Matrices that write into the stream use \\({0.02 / \\sqrt{2L}}\\).',
        'An untrained model should give a first loss near <b>ln V</b>. For 50,257 tokens that is 10.82.'
      ],
      caption: 'Take one training step with a shared table and with a copy. Compare the two rows of “cat”.',
      fig: function (el) {
        /* the lesson's four tokens, two numbers each, and its one training step */
        var W0 = [[1, 0.5], [0.9, 0.6], [-0.6, 0.8], [0.1, -0.9]], h = VZ.scale(W0[0], 0.8), p = VZ.softmax(W0.map(function (w) { return VZ.dot(w, h); }));
        var e = p.map(function (v, i) { return v - (i === 2 ? 1 : 0); }), gOut = VZ.scale(h, e[0]), gIn = [0, 1].map(function (j) { return 0.8 * VZ.sum(e.map(function (v, i) { return v * W0[i][j]; })); });
        var IN = VZ.sub(W0[0], VZ.scale(gIn, 0.2)), OUT = VZ.sub(W0[0], VZ.scale(gOut, 0.2)), ONE = VZ.sub(W0[0], VZ.scale(VZ.add(gOut, gIn), 0.2));
        VZ.stage(el, { height: 204, testWidths: W, state: { run: 'tie', n: 0 },
          controls: [{ type: 'seg', key: 'run', label: 'Table', options: [['tie', 'shared'], ['copy', 'copied']], value: 'tie' },
                     { type: 'seg', key: 'n', label: 'Training', options: [[0, 'before'], [1, 'after one step']], value: 0 }],
          draw: function (ctx, s, st) {
            var tie = st.run === 'tie', done = +st.n === 1, bw = (s.w - 24) / 2, a = !done ? W0[0] : tie ? ONE : IN, b = !done ? W0[0] : tie ? ONE : OUT;
            function row(v) { return '(' + nd(v[0], 2) + ', ' + nd(v[1], 2) + ')'; }
            ['job one: vector', 'job two: score'].forEach(function (t, i) { VZ.text(ctx, t, 8 + i * (bw + 8) + bw / 2, 15, { size: 12.5, weight: 650, align: 'center' }); });
            if (tie) {
              VZ.rrect(ctx, 8, 30, s.w - 16, 62, 8, { fill: VZ.mix(C.panel, C.amber, 0.2), stroke: C.amber, width: 1.5 });
              VZ.text(ctx, 'one table, row “cat”', s.w / 2, 48, { size: 12.5, color: C.dim, align: 'center' });
              VZ.text(ctx, row(a), s.w / 2, 73, { size: 15, mono: true, weight: 700, color: C.amber, align: 'center' });
            } else [a, b].forEach(function (v, i) {
              var x = 8 + i * (bw + 8);
              VZ.rrect(ctx, x, 30, bw, 62, 8, { fill: VZ.mix(C.panel, C.amber, 0.2), stroke: done ? C.rose : C.amber, width: 1.5 });
              VZ.text(ctx, 'table ' + (i + 1) + ', “cat”', x + bw / 2, 48, { size: 12.5, color: C.dim, align: 'center' });
              VZ.text(ctx, row(v), x + bw / 2, 73, { size: 14, mono: true, weight: 700, color: C.amber, align: 'center' });
            });
            var msg = tie ? ['one row, used by both jobs', C.green] : done ? ['two different rows now', C.rose] : ['two rows, equal for now', C.ink];
            VZ.text(ctx, msg[0], s.w / 2, 116, { size: 13.5, weight: 700, color: msg[1], align: 'center' });
            VZ.line(ctx, 8, 136, s.w - 8, 136, { color: C.axis, width: 1 });
            VZ.text(ctx, 'GPT-2 small, parameters', s.w / 2, 157, { size: 12.5, color: C.dim, align: 'center' });
            var tok = 50257 * 768, total = 124439808 + (tie ? 0 : tok);
            VZ.text(ctx, commas(total), s.w / 2, 185, { size: 16, mono: true, weight: 700, color: tie ? C.green : C.rose, align: 'center' });
          } });
      }
    },

    'w24-3': {
      week: 'w24', hash: 'optimizer', short: 'Step schedule', title: 'AdamW groups, warmup, cosine decay',
      points: [
        '<b>AdamW</b> decays the <b>matrices</b> only. Biases and the gains of a layer norm are left alone.',
        '<b>Warmup:</b> the learning rate rises in a straight line to its peak, while Adam’s estimate settles.',
        '<b>Cosine decay:</b> then it follows half a cosine wave down to a low floor, often a tenth of the peak.'
      ],
      caption: 'A run of 1,000 steps with 100 warmup steps. Move along the run.',
      fig: function (el) {
        /* the lesson's schedule, in units of 1e-4: peak 6, warmup 100 steps, floor a tenth of the peak */
        function lr(q) { return q < 100 ? 6 * q / 100 : 0.6 + 0.5 * (1 + Math.cos(Math.PI * (q - 100) / 900)) * 5.4; }
        VZ.stage(el, { height: 210, testWidths: W, state: { q: 550 },
          controls: [{ type: 'slider', key: 'q', label: 'Step', min: 0, max: 1000, step: 50, value: 550, fmt: function (v) { return commas(v); } }],
          draw: function (ctx, s, st) {
            var R = { x: 30, y: 46, w: s.w - 44, h: 132 }, q = st.q;
            function PX(x) { return R.x + x / 1000 * R.w; }
            function PY(v) { return R.y + R.h - v / 7 * R.h; }
            VZ.text(ctx, 'learning rate, × 10⁻⁴', 8, 14, { size: 12.5, color: C.dim });
            VZ.text(ctx, nd(lr(q), 1), s.w - 8, 14, { size: 15, mono: true, weight: 700, color: C.green, align: 'right' });
            VZ.text(ctx, q < 100 ? 'warmup' : 'cosine decay', s.w / 2, 34, { size: 13, weight: 700, align: 'center' });
            [0, 3, 6].forEach(function (v) { VZ.line(ctx, R.x, PY(v), R.x + R.w, PY(v), { color: C.grid, width: 1 }); VZ.text(ctx, String(v), R.x - 8, PY(v), { size: 12, color: C.dim, align: 'right' }); });
            VZ.rrect(ctx, R.x, R.y, PX(100) - R.x, R.h, 0, { fill: VZ.alpha(C.blue, 0.14) });
            var pts = VZ.range(201).map(function (i) { return [PX(i * 5), PY(lr(i * 5))]; });
            for (var i = 1; i < pts.length; i++) VZ.line(ctx, pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1], { color: C.green, width: 2.5 });
            VZ.circle(ctx, PX(q), PY(lr(q)), 6.5, { fill: C.ink, stroke: C.white });
            [0, 500, 1000].forEach(function (x) { VZ.text(ctx, commas(x), x === 1000 ? R.x + R.w : PX(x), R.y + R.h + 14, { size: 12, color: C.dim, align: x === 1000 ? 'right' : 'center' }); });
            VZ.text(ctx, 'training step', s.w / 2 + 40, R.y + R.h + 14, { size: 12, color: C.dim, align: 'left' });
          } });
      }
    },

    'w24-4': {
      week: 'w24', hash: 'accumulation', short: 'Clip, accumulate', title: 'Gradient clipping and accumulation',
      points: [
        'Run small <b>micro-batches</b>. Their gradients add up, and you update <b>once</b>.',
        '<b>Divide each loss</b> by the number of micro-batches. Then the gradient equals that of one big batch.',
        '<b>Clipping:</b> if the gradient is longer than c, multiply it by \\({c / \\lVert g \\rVert}\\). The direction stays.'
      ],
      caption: 'Four micro-batches of 4. Forget the division, then clip at 1, and read the length.',
      fig: function (el) {
        /* the lesson's regression data: 512 examples, two weights, four micro-batches of 4 */
        var r = VZ.rng(21), X = [], Y = [], G = [], i;
        for (i = 0; i < 512; i++) { var a = r.normal(), b = r.normal(); X.push([a, b]); Y.push(1.1 * a + 0.8 * b + 0.8 * r.normal()); }
        for (i = 0; i < 512; i++) G.push([-Y[i] * X[i][0], -Y[i] * X[i][1]]);
        var rr = VZ.rng(3 * 101 + 9), MG = VZ.range(4).map(function () { var g = [0, 0]; for (var q = 0; q < 4; q++) { var z = G[rr.int(512)]; g[0] += z[0] / 4; g[1] += z[1] / 4; } return g; });
        VZ.stage(el, { height: 214, testWidths: W, state: { div: 4, clip: 0 },
          controls: [{ type: 'seg', key: 'div', label: 'Loss', options: [[4, 'divide by 4'], [1, 'forget it']], value: 4 },
                     { type: 'seg', key: 'clip', label: 'Clip at 1', options: [[0, 'off'], [1, 'on']], value: 0 }],
          draw: function (ctx, s, st) {
            var div = +st.div, clip = +st.clip === 1, pts = [[0, 0]];
            MG.forEach(function (g) { pts.push(VZ.add(pts[pts.length - 1], VZ.scale(g, 1 / div))); });
            var sum = pts[4], len = VZ.norm(sum), fac = clip ? Math.min(1, 1 / len) : 1, out = VZ.scale(sum, fac);
            var k = 45, ox = s.w - 22, oy = 14;
            function PX(v) { return ox + v * k; }
            function PY(v) { return oy - v * k; }
            for (var i = 0; i < 4; i++) VZ.arrow(ctx, PX(pts[i][0]), PY(pts[i][1]), PX(pts[i + 1][0]), PY(pts[i + 1][1]), { color: C.orange, width: 2, head: 6, alpha: clip ? 0.4 : 1 });
            VZ.arrow(ctx, PX(0), PY(0), PX(out[0]), PY(out[1]), { color: C.green, width: 3, head: 9 });
            VZ.circle(ctx, PX(0), PY(0), 3.5, { fill: C.ink });
            VZ.text(ctx, 'each micro-batch', 8, 16, { size: 12.5, color: C.orange, weight: 650 });
            VZ.text(ctx, clip ? 'after clipping' : 'the stored sum', 8, 36, { size: 12.5, color: C.green, weight: 650 });
            VZ.text(ctx, '(' + nd(out[0], 2) + ', ' + nd(out[1], 2) + ')', s.w / 2, 176, { size: 13.5, mono: true, weight: 700, color: C.green, align: 'center' });
            VZ.text(ctx, 'length ' + nd(len * fac, 2) + (clip ? (len > 1 ? ', was ' + nd(len, 2) : '') : div === 4 ? ': as one big batch' : ': 4 times too long'), s.w / 2, 199, { size: 13.5, weight: 700, align: 'center', color: !clip && div === 1 ? C.rose : C.ink });
          } });
      }
    },

    'w24-5': {
      week: 'w24', hash: 'speed', short: 'Mixed precision', title: 'Mixed precision and compilation',
      points: [
        '<b>Mixed precision:</b> weights and optimizer stay in float32. Only the big matrix products run in 16 bits.',
        '<b>float16</b> loses tiny gradients. <b>bfloat16</b> has a wide range but few digits, so small updates are lost.',
        '<b>torch.compile</b> and fused attention make steps faster. They do not change what is learned.'
      ],
      caption: 'Switch between the two 16-bit formats. Rose marks a value that was lost.',
      fig: function (el) {
        /* bits for the size, bits for the digits, largest exponent; the lesson's rounding rules */
        var F = { bfloat16: [8, 7, 127], float16: [5, 10, 15] };
        function store(v, f) {
          var m = f[1], emax = f[2], e = Math.max(1 - emax, Math.floor(Math.log(Math.abs(v)) / Math.LN2 + 1e-12)), q = Math.pow(2, e - m), x = v / q, fl = Math.floor(x), d = x - fl;
          var out = (d > 0.5 || (d === 0.5 && fl % 2) ? fl + 1 : fl) * q; return Math.abs(out) >= Math.pow(2, emax + 1) ? Infinity : out;
        }
        function sci(v) { if (v === 0) return '0'; if (v === Infinity) return 'infinity'; var p = v.toExponential(4).split('e'); return p[0] + (+p[1] ? ' × 10' + sup(+p[1]) : ''); }
        VZ.stage(el, { height: 214, testWidths: W, state: { fmt: 'bfloat16' },
          controls: [{ type: 'seg', key: 'fmt', label: 'Format', options: [['bfloat16', 'bfloat16'], ['float16', 'float16']], value: 'bfloat16' }],
          draw: function (ctx, s, st) {
            var f = F[st.fmt], n = 16, cw = (s.w - 16) / 16, x0 = 8;
            for (var i = 0; i < n; i++) VZ.rrect(ctx, x0 + i * cw, 14, cw - 2, 16, 3, { fill: i === 0 ? C.dim : i <= f[0] ? C.blue : C.violet });
            VZ.text(ctx, f[0] + ' bits: size', x0, 60, { size: 12.5, color: C.blue, weight: 650 });
            VZ.text(ctx, f[1] + ' bits: digits', s.w - 8, 60, { size: 12.5, color: C.violet, weight: 650, align: 'right' });
            var tiny = store(1.2345e-8, f), big = store(1.2345e5, f), sum = store(1 + store(0.001, f), f);
            [['1.2345 × 10⁻⁸', sci(tiny), tiny === 0], ['1.2345 × 10⁵', sci(big), big === Infinity], ['1 + 0.001', String(+sum.toFixed(7)), sum === 1]].forEach(function (r, i) {
              var y = 98 + i * 42;
              VZ.rrect(ctx, 6, y - 17, s.w - 12, 34, 7, { fill: r[2] ? VZ.mix(C.panel, C.rose, 0.28) : C.panel });
              VZ.text(ctx, r[0], 14, y, { size: 13, mono: true });
              VZ.text(ctx, '→', s.w / 2 - 4, y, { size: 13, color: C.dim, align: 'center' });
              VZ.text(ctx, r[1], s.w - 14, y, { size: 13, mono: true, weight: 700, color: r[2] ? C.rose : C.green, align: 'right' });
            });
          } });
      }
    }
  };
})());
