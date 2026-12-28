/* Recaps of Week 19: Positional information.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w19-1'  permutation equivariance
     'w19-2'  sinusoidal encoding
     'w19-3'  learned positions
     'w19-4'  relative position and ALiBi
     'w19-5'  rotary embeddings (RoPE)
   Entry: { week: 'w19', hash: section id in lessons/w19-positional-encoding.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380], RAD = Math.PI / 180;

  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function pt(p) { return '(' + nd(p[0]) + ', ' + nd(p[1]) + ')'; }

  return {
    'w19-1': {
      week: 'w19', hash: 'blind', short: 'No word order', title: 'Attention cannot see word order',
      points: [
        'Reorder the tokens, and the outputs are only <b>reordered the same way</b>: <b>permutation equivariance</b>.',
        'A <span class="k k-b">score</span> never uses the places \\(i\\) and \\(j\\).',
        'So the model must be told about <span class="k k-n">position</span>, for example by adding a position vector to each word.'
      ],
      caption: 'Switch the positions on and compare “dog”.',
      fig: function (el) {
        /* the three word vectors and the three matrices of the lesson, through the six lines of week 17 */
        var WD = { dog: [1.6, 0.4], bites: [0.4, 1.5], man: [1.2, -0.6] }, SENT = [['dog', 'bites', 'man'], ['man', 'bites', 'dog']];
        var WQ = [[1, 1], [1, 0]], WK = [[1, -0.5], [0, -1]], WV = [[1, 0.5], [0, 1]];
        function newDog(b, on) {
          var X = SENT[b].map(function (w, i) { return on ? VZ.add(WD[w], [Math.sin(i), Math.cos(i)]) : WD[w]; });
          var S = VZ.matmul(VZ.matmul(X, WQ), VZ.transpose(VZ.matmul(X, WK)));
          var A = S.map(function (r) { return VZ.softmax(r.map(function (v) { return v / Math.sqrt(2); })); });
          return VZ.matmul(A, VZ.matmul(X, WV))[SENT[b].indexOf('dog')];
        }
        var Z = [[newDog(0, false), newDog(1, false)], [newDog(0, true), newDog(1, true)]];
        VZ.stage(el, { height: 192, testWidths: W, state: { on: false },
          controls: [{ type: 'toggle', key: 'on', label: 'Positions', value: false }],
          draw: function (ctx, s, st) {
            var on = !!st.on, z = Z[on ? 1 : 0], gap = Math.hypot(z[0][0] - z[1][0], z[0][1] - z[1][1]);
            var x0 = 24, cw = Math.min(80, (s.w - x0 - 8) / 3);
            SENT.forEach(function (toks, b) {
              var y = 4 + b * 38;
              VZ.text(ctx, String(b + 1), 10, y + 12, { size: 12, weight: 700, color: C.dim, align: 'center' });
              toks.forEach(function (w, i) {
                var cx = x0 + cw * (i + 0.5), dog = w === 'dog';
                VZ.rrect(ctx, cx - cw / 2 + 4, y, cw - 8, 24, 7, { fill: C.panel, stroke: dog ? C.blue : C.axis, width: dog ? 2.5 : 1 });
                VZ.text(ctx, w, cx, y + 12.5, { size: 12.5, mono: true, weight: 700, align: 'center', color: dog ? C.blue : C.ink });
                if (on) VZ.text(ctx, '+ pos ' + i, cx, y + 30, { size: 11, align: 'center', color: C.orange, weight: 600 });
              });
            });
            VZ.line(ctx, 10, 79, s.w - 10, 79, { color: C.grid, width: 1 });
            VZ.text(ctx, 'new vector of “dog”', 10, 94, { size: 12, color: C.dim });
            [0, 1].forEach(function (b) {
              VZ.text(ctx, (b + 1) + ':  ' + pt(z[b]), 10, 117 + b * 21, { size: 13, mono: true, weight: 700, color: C.green });
            });
            VZ.text(ctx, nd(gap) + ' apart', 10, 173, { size: 16, weight: 700 });
            /* the two resting places, with the same scale in both directions */
            var bx = s.w - 126, by = 87, bw = 118, bh = 100, u = 64;
            VZ.rrect(ctx, bx, by, bw, bh, 9, { fill: VZ.alpha(C.panel, 0.6) });
            function X(v) { return bx + bw / 2 + (v - 1.82) * u; }
            function Y(v) { return by + bh / 2 - (v - 0.67) * u; }
            if (gap < 0.005) {
              VZ.circle(ctx, X(z[0][0]), Y(z[0][1]), 9, { stroke: C.green, width: 2.5 });
              VZ.circle(ctx, X(z[0][0]), Y(z[0][1]), 4, { fill: C.green });
              VZ.text(ctx, '1 and 2', X(z[0][0]), Y(z[0][1]) - 19, { size: 11.5, color: C.green, align: 'center', weight: 600 });
            } else {
              VZ.line(ctx, X(z[0][0]), Y(z[0][1]), X(z[1][0]), Y(z[1][1]), { color: C.ink, width: 1.5, dash: [4, 4] });
              [0, 1].forEach(function (b) {
                VZ.circle(ctx, X(z[b][0]), Y(z[b][1]), 5, { fill: C.green });
                VZ.text(ctx, String(b + 1), X(z[b][0]) + (b ? -13 : 13), Y(z[b][1]), { size: 12, color: C.green, align: 'center', weight: 700 });
              });
            }
          } });
      }
    },

    'w19-2': {
      week: 'w19', hash: 'sinusoidal', short: 'Clock of positions', title: 'Sinusoidal encoding: a clock',
      points: [
        'Each pair of numbers is a <span class="k k-n">hand of a clock</span>: the sine and cosine of position × speed.',
        'Fast hands separate near positions. Slow hands say roughly where you are.',
        'Moving \\(k\\) steps is the <b>same rotation</b> everywhere. The vector is <b>added</b> to the word vector.'
      ],
      caption: 'Move the position. Here d = 4: two hands, speeds 1 and 0.01.',
      fig: function (el) {
        VZ.stage(el, { height: 192, testWidths: W, state: { p: 2 },
          controls: [{ type: 'slider', key: 'p', label: 'Position', min: 0, max: 12, step: 1, value: 2, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var p = Math.round(st.p), SP = [1, 0.01], R = 40, cw = Math.min(76, (s.w - 12) / 4), x0 = (s.w - 4 * cw) / 2;
            SP.forEach(function (sp, h) {
              var cx = x0 + cw * (1 + 2 * h), cy = 22 + R, a = p * sp;
              VZ.text(ctx, h ? 'slow hand' : 'fast hand', cx, 11, { size: 12, weight: 700, color: C.orange, align: 'center' });
              VZ.circle(ctx, cx, cy, R, { fill: C.panel, stroke: C.axis, width: 1.5 });
              VZ.line(ctx, cx, cy - R, cx, cy - R + 7, { color: C.dim, width: 2 });
              VZ.arrow(ctx, cx, cy, cx + Math.sin(a) * (R - 5), cy - Math.cos(a) * (R - 5), { color: C.orange, width: 3, head: 9 });
              VZ.circle(ctx, cx, cy, 3, { fill: C.orange });
              VZ.text(ctx, p + ' × ' + sp + ' = ' + (h ? VZ.fmt(a, 2) : p) + ' rad', cx, cy + R + 16, { size: 11.5, mono: true, color: C.dim, align: 'center' });
              [Math.sin(a), Math.cos(a)].forEach(function (v, j) {
                var x = x0 + cw * (2 * h + j), fill = VZ.mix(C.panel, C.orange, 0.08 + 0.34 * Math.abs(v));
                VZ.rrect(ctx, x + 2, 135, cw - 4, 30, 5, { fill: fill });
                VZ.text(ctx, nd(v, 3), x + cw / 2, 150.5, { size: 13, mono: true, weight: 700, align: 'center', color: VZ.on(fill) });
                VZ.text(ctx, j ? 'cos' : 'sin', x + cw / 2, 179, { size: 11.5, color: C.dim, align: 'center' });
              });
            });
          } });
      }
    },

    'w19-3': {
      week: 'w19', hash: 'learned', short: 'Learned positions', title: 'Learned positions',
      points: [
        'A second table has <b>one trainable row for each position</b>.',
        'Look up the row of the token and the row of the <span class="k k-n">position</span>, and <b>add</b> them.',
        'With 1,024 rows, position 1,024 has <b>no vector</b>: the program stops with an error.'
      ],
      caption: 'Move “dog” to another position.',
      fig: function (el) {
        var POS = ['0', '1', '2', '3', '1,023', '1,024'];
        VZ.stage(el, { height: 214, testWidths: W, state: { i: 2 },
          controls: [{ type: 'slider', key: 'i', label: 'Position of “dog”', min: 0, max: 5, step: 1, value: 2, fmt: function (v) { return POS[Math.round(v)]; } }],
          draw: function (ctx, s, st) {
            var i = Math.round(st.i), tw = Math.min(150, (s.w - 8 - 22) / 2), ch = 21, y0 = 24;
            var xl = (s.w - 2 * tw - 22) / 2, xr = xl + tw + 22;
            function row(x, y, name, color, lit) {
              VZ.rrect(ctx, x, y, tw, ch - 3, 5, { fill: lit ? VZ.mix(C.panel, color, 0.28) : C.panel, stroke: lit ? color : null, width: 1.5 });
              VZ.text(ctx, name, x + 6, y + (ch - 3) / 2 + 0.5, { size: 11.5, mono: true, weight: lit ? 700 : 500, color: lit ? C.ink : C.dim });
              for (var k = 0; k < 4; k++) VZ.rrect(ctx, x + tw - 62 + k * 14.5, y + 4, 11, ch - 11, 2.5, { fill: lit ? color : C.faint, alpha: lit ? 1 : 0.55 });
            }
            VZ.text(ctx, 'token table', xl + tw / 2, 11, { size: 12, weight: 700, align: 'center' });
            VZ.text(ctx, 'position table', xr + tw / 2, 11, { size: 12, weight: 700, color: C.orange, align: 'center' });
            ['the', 'dog', 'bites', 'man'].forEach(function (w, k) { row(xl, y0 + k * ch, w, C.ink, k === 1); });
            [0, 1, 2, 3].forEach(function (k) { row(xr, y0 + k * ch, POS[k], C.orange, i === k); });
            VZ.text(ctx, '⋮', xr + 14, y0 + 4 * ch + 8, { size: 13, color: C.dim, align: 'center' });
            var y4 = y0 + 5 * ch - 4;
            row(xr, y4, POS[4], C.orange, i === 4);
            VZ.rrect(ctx, xr, y4 + ch, tw, ch - 3, 5, { stroke: i === 5 ? C.rose : C.faint, width: i === 5 ? 2 : 1, dash: [4, 3] });
            VZ.text(ctx, '1,024  no row', xr + 6, y4 + ch + 9.5, { size: 11.5, mono: true, weight: i === 5 ? 700 : 500, color: i === 5 ? C.rose : C.faint });
            VZ.line(ctx, 10, 176, s.w - 10, 176, { color: C.grid, width: 1 });
            if (i < 5) {
              VZ.text(ctx, 'x = row “dog” + row ' + POS[i], s.w / 2, 196, { size: 13, mono: true, weight: 700, align: 'center' });
            } else {
              VZ.text(ctx, 'position 1,024 has no vector:', s.w / 2, 189, { size: 12.5, weight: 700, color: C.rose, align: 'center' });
              VZ.text(ctx, 'the program stops with an error', s.w / 2, 205, { size: 12.5, weight: 700, color: C.rose, align: 'center' });
            }
          } });
      }
    },

    'w19-5': {
      week: 'w19', hash: 'rope', short: 'Rotary positions', title: 'Rotary embeddings (RoPE)',
      points: [
        'RoPE <b>turns</b> each <span class="k k-x">query</span> and <span class="k k-t">key</span> by an <span class="k k-n">angle that grows with its position</span>.',
        'The <span class="k k-b">score</span> depends only on the two vectors and the <b>offset</b> \\(\\kn{m - n}\\).',
        'It works in <b>every</b> attention layer. <span class="k k-o">Values</span> are not turned. No parameters.'
      ],
      caption: 'Move m and n together: the score stays. One position turns 25°.',
      fig: function (el) {
        /* the two arrows of the lesson: directions 70° and 20°, lengths 1.25 and 1 */
        var AL = 70, BE = 20, LQ = 1.25, LK = 1, TH = 25;
        function fmtInt(v) { return String(Math.round(v)); }
        VZ.stage(el, { height: 184, testWidths: W, state: { m: 3, n: 1 },
          controls: [{ type: 'slider', key: 'm', label: 'Query at m', min: 0, max: 14, step: 1, value: 3, fmt: fmtInt },
                     { type: 'slider', key: 'n', label: 'Key at n', min: 0, max: 14, step: 1, value: 1, fmt: fmtInt }],
          draw: function (ctx, s, st) {
            var m = Math.round(st.m), n = Math.round(st.n), off = m - n;
            var half = Math.min(90, (s.w - 126) / 2), tx = Math.min(s.w - 122, 2 * half + 36), left = Math.max(0, (s.w - (tx + 122)) / 2);
            var cx = left + half + 2, cy = 92, U = (half - 18) / LQ;
            VZ.circle(ctx, cx, cy, U * LQ, { stroke: C.grid, width: 1 }); VZ.circle(ctx, cx, cy, U * LK, { stroke: C.grid, width: 1 });
            function xy(a, r) { return [cx + Math.cos(a * RAD) * r, cy - Math.sin(a * RAD) * r]; }
            function arc(a0, turn, r) {
              if (!turn) return;
              var k = Math.ceil(turn / 5), pts = [];
              for (var i = 0; i <= k; i++) pts.push(xy(a0 + turn * i / k, r));
              VZ.poly(ctx, pts, { close: false, stroke: C.orange, width: 2.5 });
              var e = pts[k], b = pts[k - 1];
              VZ.arrow(ctx, b[0], b[1], e[0] + (e[0] - b[0]) * 0.01, e[1] + (e[1] - b[1]) * 0.01, { color: C.orange, width: 2.5, head: 7 });
            }
            function hand(a, L, color, name, side) {
              var e = xy(a, U * L), r = U * L + 10, lab = xy(a + side * 12 / r / RAD, r);
              VZ.arrow(ctx, cx, cy, e[0], e[1], { color: color, width: 3, head: 10 });
              VZ.text(ctx, name, lab[0], lab[1], { size: 13.5, weight: 700, color: color, align: 'center' });
            }
            arc(AL, (m * TH) % 360, U * 0.62);
            arc(BE, (n * TH) % 360, U * 0.36);
            hand(BE + n * TH, LK, C.teal, 'k', -1);
            hand(AL + m * TH, LQ, C.blue, 'q', 1);
            var x = left + tx;
            VZ.text(ctx, 'turn of q', x, 14, { size: 11.5, color: C.dim });
            VZ.text(ctx, m + ' × 25° = ' + (m * TH) + '°', x, 31, { size: 12, mono: true, color: C.orange, weight: 700 });
            VZ.text(ctx, 'turn of k', x, 54, { size: 11.5, color: C.dim });
            VZ.text(ctx, n + ' × 25° = ' + (n * TH) + '°', x, 71, { size: 12, mono: true, color: C.orange, weight: 700 });
            VZ.text(ctx, 'offset m − n', x, 100, { size: 11.5, color: C.dim });
            VZ.text(ctx, nd(off, 0), x, 119, { size: 18, mono: true, color: C.orange, weight: 700 });
            VZ.text(ctx, 'score', x, 148, { size: 11.5, color: C.dim });
            VZ.text(ctx, nd(LQ * LK * Math.cos((AL - BE + off * TH) * RAD)), x, 169, { size: 20, mono: true, color: C.violet, weight: 700 });
          } });
      }
    }
  };
})());
