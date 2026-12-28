/* Recaps of Week 18: Multi-head, masked and cross-attention.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w18-1'  multiple heads and why
     'w18-2'  splitting and merging dimensions
     'w18-3'  the causal mask
     'w18-4'  padding masks
     'w18-5'  cross-attention
   Entry: { week: 'w18', hash: section id in lessons/w18-multi-head-masking.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }

  /* one cell of a grid: tinted with a role colour, or dark when there is no colour */
  function cell(ctx, x, y, w, h, color, strength, text) {
    var fill = color ? VZ.mix(C.panel, color, 0.08 + 0.42 * Math.max(0, Math.min(1, strength))) : C.panel;
    VZ.rrect(ctx, x + 1, y + 1, w - 2, h - 2, 4, { fill: fill });
    if (text) VZ.text(ctx, text, x + w / 2, y + h / 2 + 0.5, { size: 12, mono: true, align: 'center', color: color ? VZ.on(fill) : C.dim });
  }
  function frame(ctx, x, y, w, h, color, width) { VZ.rrect(ctx, x, y, w, h, 5, { stroke: color, width: width || 2 }); }

  return {
    'w18-1': {
      week: 'w18', hash: 'one-head', short: 'Several heads', title: 'One head, or several',
      points: [
        'One head gives each word <b>one weighted average</b>. “It” needs two findings: “dog” and “tired”.',
        'Several <b>heads</b> ask several questions at once, each with its own three matrices.',
        'Their <span class="k k-o">results</span> are placed <b>end to end</b>, not averaged.'
      ],
      caption: 'The blue ring is “it”. Compare one head with two.',
      fig: function (el) {
        var DOG = [4, 0], TIRED = [0, 2];
        VZ.stage(el, { height: 204, testWidths: W, state: { h: 1 },
          controls: [{ type: 'seg', key: 'h', label: '', options: [[1, 'One head'], [2, 'Two heads']] }],
          draw: function (ctx, s, st) {
            var two = +st.h === 2, n = two ? 2 : 1, bw = (s.w - 8 - (n - 1) * 6) / n;
            [0, 1].slice(0, n).forEach(function (h) {
              var x = 4 + h * (bw + 6), share = two ? (h ? [0, 1] : [1, 0]) : [0.5, 0.5];
              function X(v) { return VZ.map(v, -1, 5, x + 8, x + bw - 8); }
              function Y(v) { return VZ.map(v, -0.8, 2.8, 120, 28); }
              var ring = [share[0] * DOG[0] + share[1] * TIRED[0], share[0] * DOG[1] + share[1] * TIRED[1]];
              VZ.rrect(ctx, x, 20, bw, 108, 9, { fill: VZ.alpha(C.panel, 0.45) });
              VZ.text(ctx, two ? 'head ' + (h + 1) : 'one head', x + bw / 2, 10, { size: 12.5, weight: 700, align: 'center' });
              [DOG, TIRED].forEach(function (p, j) {
                if (share[j] > 0) VZ.line(ctx, X(ring[0]), Y(ring[1]), X(p[0]), Y(p[1]), { color: C.amber, width: 1 + 10 * share[j] });
                else VZ.line(ctx, X(ring[0]), Y(ring[1]), X(p[0]), Y(p[1]), { color: C.faint, width: 1.25, dash: [4, 4] });
              });
              [[DOG, 'dog', 18], [TIRED, 'tired', -17]].forEach(function (g) {
                VZ.circle(ctx, X(g[0][0]), Y(g[0][1]), 5, { fill: C.green, stroke: C.bg, width: 1.5 });
                VZ.text(ctx, g[1], X(g[0][0]), Y(g[0][1]) + g[2], { size: 12, weight: 600, color: C.green, align: 'center' });
              });
              VZ.circle(ctx, X(ring[0]), Y(ring[1]), 9, { stroke: C.blue, width: 3 });
              if (!two) VZ.text(ctx, '“it”', X(ring[0]) + 13, Y(ring[1]) - 12, { size: 12.5, weight: 700, color: C.blue });
            });
            VZ.text(ctx, 'what the next layer receives', s.w / 2, 142, { size: 12, color: C.dim, align: 'center' });
            var vals = two ? [4, 0, 0, 2] : [2, 1], cw = 46, gap = two ? 10 : 0, x0 = (s.w - vals.length * cw - gap) / 2;
            vals.forEach(function (v, i) { cell(ctx, x0 + i * cw + (i > 1 ? gap : 0), 152, cw, 28, C.green, v / 4, String(v)); });
            if (two) ['head 1', 'head 2'].forEach(function (t, h) { VZ.text(ctx, t, x0 + cw + h * (2 * cw + gap), 192, { size: 11.5, color: C.dim, align: 'center' }); });
            else VZ.text(ctx, 'half dog, half tired', s.w / 2, 192, { size: 11.5, color: C.dim, align: 'center' });
          } });
      }
    },

    'w18-2': {
      week: 'w18', hash: 'shapes', short: 'Cut into heads', title: 'Cut into heads, and back',
      points: [
        'Heads <b>divide</b> a token’s vector into parts: \\(d_{\\text{head}} = d_{\\text{model}} / h\\). They add <b>no parameter</b>.',
        'On the way in: <b>cut</b> (<code>view</code>), then <b>transpose</b>. The head axis moves in front of the token axis.',
        'On the way out: transpose, then join. A last matrix, \\(W_O\\), mixes what the heads found.'
      ],
      caption: 'A batch of 32 sentences, 4 tokens each, 8 numbers for each token. Choose the number of heads.',
      fig: function (el) {
        VZ.stage(el, { height: 196, testWidths: W, state: { h: 2 },
          controls: [{ type: 'seg', key: 'h', label: '', options: [[2, '2 heads'], [4, '4 heads']] }],
          draw: function (ctx, s, st) {
            var h = +st.h, dh = 8 / h, gap = 10, cw = Math.min(30, (s.w - 16 - (h - 1) * gap) / 8), x0 = (s.w - 8 * cw - (h - 1) * gap) / 2;
            VZ.text(ctx, 'one token: 8 numbers, ' + dh + ' for each head', s.w / 2, 11, { size: 12, color: C.dim, align: 'center' });
            for (var i = 0; i < 8; i++) cell(ctx, x0 + i * cw + Math.floor(i / dh) * gap, 22, cw, 24, C.ink, 0.35, '');
            for (var k = 0; k < h; k++) {
              var gx = x0 + k * (dh * cw + gap);
              frame(ctx, gx, 21, dh * cw, 26, C.ink, 1.5);
              VZ.text(ctx, 'head ' + (k + 1), gx + dh * cw / 2, 59, { size: 11.5, weight: 700, align: 'center' });
            }
            VZ.line(ctx, 10, 72, s.w - 10, 72, { color: C.grid, width: 1 });
            [['x', '(32, 4, 8)', 'batch, tokens, d_model'],
             ['cut', '(32, 4, ' + h + ', ' + dh + ')', 'batch, tokens, heads, d_head'],
             ['transpose', '(32, ' + h + ', 4, ' + dh + ')', 'batch, heads, tokens, d_head']].forEach(function (r, i) {
              var y = 89 + i * 39;
              VZ.text(ctx, r[0], 12, y, { size: 12.5, weight: 700, color: C.dim });
              VZ.text(ctx, r[1], 96, y, { size: 14, mono: true, weight: 700 });
              VZ.text(ctx, r[2], 96, y + 17, { size: 11.5, color: C.dim });
            });
          } });
      }
    },

    'w18-3': {
      week: 'w18', hash: 'causal', short: 'Causal mask', title: 'The causal mask: no reading ahead',
      points: [
        'A token may look at <b>itself and at earlier tokens</b> only. Else the model can copy the word that it must predict.',
        'Set every later <span class="k k-b">score</span> to \\(-\\infty\\) <b>before</b> the softmax. Its <span class="k k-w">weight</span> is then exactly 0.',
        'Each row still adds up to 1. So every position is an honest prediction of its next token.'
      ],
      caption: 'Switch the mask off and see where “river” looks.',
      fig: function (el) {
        /* last week's vectors and matrices for "the river bank flooded", as in the lesson */
        var TK = ['the', 'river', 'bank', 'flooded'], X = [[0.1, 0.05], [2.2, 0.3], [1.1, 1.1], [1.5, -0.5]];
        var Q = VZ.matmul(X, [[1, 1], [1, 0]]), K = VZ.matmul(X, [[1, -0.5], [0, -1]]);
        var S = VZ.matmul(Q, VZ.transpose(K)).map(function (r) { return r.map(function (v) { return v / Math.sqrt(2); }); });
        var OFF = S.map(function (r) { return VZ.softmax(r); });
        var ON = S.map(function (r, i) { return VZ.softmax(r.map(function (v, j) { return j > i ? -Infinity : v; })); });
        VZ.stage(el, { height: 196, testWidths: W, state: { on: true },
          controls: [{ type: 'toggle', key: 'on', label: 'Causal mask', value: true }],
          draw: function (ctx, s, st) {
            var A = st.on ? ON : OFF, lw = 56, sw = 40, cw = Math.min(52, (s.w - 12 - lw - sw) / 4), ch = 27;
            var x0 = (s.w - lw - sw - 4 * cw) / 2 + lw, y0 = 40, sx = x0 + 4 * cw + sw / 2 + 2;
            VZ.text(ctx, 'weights: a row asks, a column is read', s.w / 2, 11, { size: 12, weight: 700, color: C.amber, align: 'center' });
            VZ.text(ctx, 'sum', sx, y0 - 9, { size: 11.5, color: C.dim, align: 'center' });
            TK.forEach(function (w, i) {
              var y = y0 + i * ch;
              VZ.text(ctx, w, x0 + i * cw + cw / 2, y0 - 9, { size: 11.5, mono: true, color: C.dim, align: 'center' });
              VZ.text(ctx, w, x0 - 7, y + ch / 2, { size: 12, mono: true, align: 'right', color: C.blue, weight: i === 1 ? 700 : 500 });
              A[i].forEach(function (v, j) {
                if (j > i && st.on) cell(ctx, x0 + j * cw, y, cw, ch, null, 0, '0');
                else cell(ctx, x0 + j * cw, y, cw, ch, C.amber, v, nd(v));
              });
              VZ.text(ctx, nd(VZ.sum(A[i])), sx, y + ch / 2, { size: 12, mono: true, weight: 700, color: C.amber, align: 'center' });
            });
            if (!st.on) TK.forEach(function (_, i) { for (var j = i + 1; j < 4; j++) frame(ctx, x0 + j * cw + 2, y0 + i * ch + 2, cw - 4, ch - 4, C.rose); });
            frame(ctx, x0, y0 + ch, 4 * cw, ch, C.blue);
            var y1 = y0 + 4 * ch + 18;
            VZ.text(ctx, '“river” takes from later words:', s.w / 2, y1, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, st.on ? '0.00' : nd(A[1][2]) + ' + ' + nd(A[1][3]) + ' = ' + nd(A[1][2] + A[1][3]), s.w / 2, y1 + 20, { size: 14, mono: true, weight: 700, color: st.on ? C.amber : C.rose, align: 'center' });
          } });
      }
    },

    'w18-4': {
      week: 'w18', hash: 'padding', short: 'Padding mask', title: 'Padding masks',
      points: [
        'A short sentence in a batch is filled up with <b>padding tokens</b>. No token should spend attention on them.',
        'The <b>padding mask</b> depends on the data. The <b>causal mask</b> depends only on the positions.',
        'A pair is allowed only if <b>both</b> masks allow it.'
      ],
      caption: 'Change the real tokens of “it rained all night”. A lit cell is an allowed pair.',
      fig: function (el) {
        var TK = ['it', 'rained', 'all', 'night'];
        VZ.stage(el, { height: 194, testWidths: W, state: { len: 3 },
          controls: [{ type: 'slider', key: 'len', label: 'Real tokens', min: 1, max: 4, step: 1, value: 3, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var len = Math.round(st.len), lw = 58, cw = Math.min(52, (s.w - 16 - lw) / 4), ch = 27, x0 = (s.w - lw - 4 * cw) / 2 + lw, y0 = 40, rows = [];
            VZ.text(ctx, 'a row asks, a column is read', s.w / 2, 11, { size: 12, color: C.dim, align: 'center' });
            for (var i = 0; i < 4; i++) {
              var w = i < len ? TK[i] : '<pad>', col = i < len ? C.dim : C.faint, n = 0;
              VZ.text(ctx, w, x0 - 7, y0 + i * ch + ch / 2, { size: 12, mono: true, align: 'right', color: col });
              VZ.text(ctx, w, x0 + i * cw + cw / 2, y0 - 9, { size: 11.5, mono: true, align: 'center', color: col });
              for (var j = 0; j < 4; j++) {
                var ok = j <= i && j < len; if (ok) n++;
                cell(ctx, x0 + j * cw, y0 + i * ch, cw, ch, ok ? C.ink : null, 0.6, ok ? '' : '−∞');
              }
              rows.push(n);
            }
            if (len < 4) frame(ctx, x0 + len * cw, y0, (4 - len) * cw, 4 * ch, C.faint, 1.5);
            var y1 = y0 + 4 * ch + 18;
            VZ.text(ctx, 'allowed pairs, row by row:', s.w / 2, y1, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, rows.join(' + ') + ' = ' + VZ.sum(rows), s.w / 2, y1 + 20, { size: 14, mono: true, weight: 700, align: 'center' });
          } });
      }
    },

    'w18-5': {
      week: 'w18', hash: 'cross', short: 'Cross-attention', title: 'Cross-attention',
      points: [
        '<span class="k k-x">Queries</span> come from the sequence that is <b>written</b>. <span class="k k-t">Keys</span> and <span class="k k-o">values</span> come from the sequence that is <b>read</b>.',
        'The <span class="k k-w">weights</span> form a rectangle: one row for each word that asks, one column for each word that is read.',
        'The output has one row for each word that asks. The source is known in full, so no causal mask is needed.'
      ],
      caption: 'Choose the French word that asks and read its row.',
      fig: function (el) {
        var EN = ['the', 'black', 'cat', 'is', 'sleeping'], FR = ['le', 'chat', 'noir', 'dort'];
        /* word vectors placed by hand in the lesson on five meanings: article, cat, black, is, sleep */
        var KEY = [[2, 0, 0, 0, 0], [0, 0.3, 2, 0, 0], [0, 2, 0.2, 0, 0], [0.2, 0, 0, 1.6, 0.6], [0, 0.2, 0, 0.6, 2]];
        var QRY = [[2, 0.2, 0, 0, 0], [0.2, 2, 0.4, 0, 0], [0, 0.4, 2, 0, 0], [0, 0.2, 0, 1.2, 1.8]];
        var A = VZ.matmul(QRY, VZ.transpose(KEY)).map(function (r) { return VZ.softmax(r); });
        VZ.stage(el, { height: 194, testWidths: W, state: { q: 1 },
          controls: [{ type: 'seg', key: 'q', label: '', options: FR.map(function (w, i) { return [i, w]; }) }],
          draw: function (ctx, s, st) {
            var q = +st.q, lw = 40, cw = Math.min(58, (s.w - 12 - lw) / 5), ch = 27, x0 = (s.w - lw - 5 * cw) / 2 + lw, y0 = 40, top = VZ.argmax(A[q]);
            VZ.text(ctx, 'weights: a row asks, a column is read', s.w / 2, 11, { size: 12, weight: 700, color: C.amber, align: 'center' });
            EN.forEach(function (w, j) { VZ.text(ctx, w, x0 + j * cw + cw / 2, y0 - 9, { size: 11, mono: true, align: 'center', color: C.teal, weight: j === top ? 700 : 500 }); });
            FR.forEach(function (w, i) {
              VZ.text(ctx, w, x0 - 6, y0 + i * ch + ch / 2, { size: 12, mono: true, align: 'right', color: C.blue, weight: i === q ? 700 : 500 });
              A[i].forEach(function (v, j) { cell(ctx, x0 + j * cw, y0 + i * ch, cw, ch, C.amber, v, nd(v)); });
            });
            frame(ctx, x0, y0 + q * ch, 5 * cw, ch, C.blue);
            var y1 = y0 + 4 * ch + 18;
            VZ.text(ctx, 'largest weight of “' + FR[q] + '”:', s.w / 2, y1, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, nd(A[q][top]) + ' on “' + EN[top] + '”', s.w / 2, y1 + 20, { size: 14, mono: true, weight: 700, color: C.amber, align: 'center' });
          } });
      }
    }
  };
})());
