/* Recaps of Week 17: Self-attention from first principles.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w17-1'  static vs contextual embeddings
     'w17-2'  attention as a weighted average
     'w17-3'  queries, keys and values
     'w17-4'  scaled dot-product attention
     'w17-5'  why divide by √d
   Entry: { week: 'w17', hash: section id in lessons/w17-self-attention.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function pt(p) { return '(' + nd(p[0]) + ', ' + nd(p[1]) + ')'; }

  /* the word vectors of the lesson, placed by hand (across: rivers, up: money) */
  var VEC = {
    the: [0.1, 0.05], we: [-0.3, 0.12], sat: [0.3, -0.3], on: [0.05, 0.42], my: [-0.32, 0.38],
    river: [2.2, 0.3], bank: [1.1, 1.1], loan: [0.45, 2.3], approved: [0.1, 1.25], flooded: [1.5, -0.5]
  };
  var RIVER = ['we', 'sat', 'on', 'the', 'river', 'bank'], LOAN = ['the', 'bank', 'approved', 'my', 'loan'];

  function mix(a, X) {
    var z = [0, 0];
    a.forEach(function (w, j) { z[0] += w * X[j][0]; z[1] += w * X[j][1]; });
    return z;
  }
  /* simple attention for "bank": dot products, softmax, weighted average */
  function attend(toks) {
    var X = toks.map(function (t) { return VEC[t]; });
    var a = VZ.softmax(X.map(function (x) { return VZ.dot(VEC.bank, x); }));
    return { a: a, z: mix(a, X) };
  }

  /* queries, keys and values for "the river bank flooded", with the three matrices of the lesson */
  var TK = ['the', 'river', 'bank', 'flooded'];
  function fourWords() {
    var X = TK.map(function (t) { return VEC[t]; });
    var Q = VZ.matmul(X, [[1, 1], [1, 0]]), K = VZ.matmul(X, [[1, -0.5], [0, -1]]), V = VZ.matmul(X, [[1, 0.5], [0, 1]]);
    var S0 = VZ.matmul(Q, VZ.transpose(K));
    var S = S0.map(function (r) { return r.map(function (v) { return v / Math.sqrt(2); }); });
    var A = S.map(function (r) { return VZ.softmax(r); });
    return { Q: Q, K: K, V: V, S0: S0, S: S, A: A, Z: VZ.matmul(A, V) };
  }

  /* one tinted cell with its number (or two numbers, one above the other) */
  function cell(ctx, x, y, w, h, color, strength, lines, size) {
    var fill = VZ.mix(C.panel, color, 0.08 + 0.42 * Math.max(0, Math.min(1, strength)));
    VZ.rrect(ctx, x + 1, y + 1, w - 2, h - 2, 4, { fill: fill });
    lines.forEach(function (t, i) {
      VZ.text(ctx, t, x + w / 2, y + h / 2 + 0.5 + (i - (lines.length - 1) / 2) * 13, { size: size || 12, mono: true, align: 'center', color: VZ.on(fill) });
    });
  }

  return {
    'w17-1': {
      week: 'w17', hash: 'problem', short: 'Contextual vector', title: 'Static and contextual vectors',
      points: [
        'A <b>static embedding</b> is one vector for “bank” in <b>every sentence</b>.',
        'A <b>contextual embedding</b> is its vector after the other words have pulled on it.',
        'The <span class="k k-x">ring</span>, the word that asks, rests at the <b>weighted average</b> of the pegs.'
      ],
      caption: 'Switch the sentence and watch where “bank” comes to rest.',
      fig: function (el) {
        var LAB = { we: [-8, -2, 'right'], my: [-8, 0, 'right'], on: [0, -12, 'center'], the: [-7, 11, 'right'], sat: [9, 1, 'left'],
          river: [0, -13, 'center'], bank: [11, -11, 'left'], loan: [10, 0, 'left'], approved: [0, -12, 'center'] };
        VZ.stage(el, { height: 212, testWidths: W, state: { m: 'river' },
          controls: [{ type: 'seg', key: 'm', label: 'Sentence', options: [['alone', 'None'], ['river', 'River'], ['loan', 'Loan']] }],
          draw: function (ctx, s, st) {
            var alone = st.m === 'alone', toks = alone ? ['bank'] : st.m === 'loan' ? LOAN : RIVER;
            var r = alone ? null : attend(toks), home = VEC.bank, pos = alone ? home : r.z;
            var bh = 150;
            function X(v) { return VZ.map(v, -0.75, 2.6, 8, s.w - 8); }
            function Y(v) { return VZ.map(v, -0.5, 2.55, bh - 8, 10); }
            VZ.rrect(ctx, 2, 2, s.w - 4, bh, 10, { fill: VZ.alpha(C.panel, 0.45) });
            VZ.text(ctx, 'money ↑', 10, 16, { size: 11, color: C.dim });
            VZ.text(ctx, 'rivers →', s.w - 10, bh - 10, { size: 11, color: C.dim, align: 'right' });
            if (!alone) toks.forEach(function (t, j) {
              VZ.line(ctx, X(pos[0]), Y(pos[1]), X(VEC[t][0]), Y(VEC[t][1]), { color: C.amber, width: 1 + 10 * r.a[j], alpha: 0.32 + 0.68 * Math.min(1, r.a[j] * 2.5) });
            });
            toks.forEach(function (t) {
              var L = LAB[t], px = X(VEC[t][0]), py = Y(VEC[t][1]);
              VZ.circle(ctx, px, py, 4.5, { fill: C.ink, stroke: C.bg, width: 1.5 });
              VZ.text(ctx, t, px + L[0], py + L[1], { size: 12, weight: 600, align: L[2] });
            });
            if (!alone) {
              VZ.circle(ctx, X(home[0]), Y(home[1]), 9, { stroke: C.blue, width: 1.5, alpha: 0.6 });
              VZ.circle(ctx, X(pos[0]), Y(pos[1]), 5, { fill: C.green });
            }
            VZ.circle(ctx, X(pos[0]), Y(pos[1]), 9, { stroke: C.blue, width: 3 });
            VZ.text(ctx, 'static', 14, 174, { size: 12.5, color: C.blue, weight: 700 });
            VZ.text(ctx, pt(home), 110, 174, { size: 13, mono: true, color: C.blue, weight: 700 });
            VZ.text(ctx, 'contextual', 14, 198, { size: 12.5, color: C.green, weight: 700 });
            VZ.text(ctx, alone ? 'needs a sentence' : pt(pos), 110, 198, { size: alone ? 12 : 13, mono: !alone, color: alone ? C.dim : C.green, weight: alone ? 500 : 700 });
          } });
      }
    },

    'w17-2': {
      week: 'w17', hash: 'average', short: 'Weighted average', title: 'Attention is a weighted average',
      points: [
        '<b>Score:</b> the asking word’s vector, dotted with each word’s vector.',
        '<b>Share out:</b> softmax turns the scores into <span class="k k-w">shares</span> that are positive and add up to 1.',
        '<b>Mix:</b> the <span class="k k-o">new vector</span> is the weighted average of all the word vectors, with those shares.'
      ],
      caption: '“Bank” asks in “we sat on the river bank”. Move river’s score and watch the shares and the mix.',
      fig: function (el) {
        VZ.stage(el, { height: 204, testWidths: W, state: { sc: 2.75 },
          controls: [{ type: 'slider', key: 'sc', label: 'Score of “river”', min: -1, max: 5, step: 0.05, value: 2.75, fmt: function (v) { return nd(v); } }],
          draw: function (ctx, s, st) {
            var X = RIVER.map(function (t) { return VEC[t]; });
            var sc = X.map(function (x, i) { return RIVER[i] === 'river' ? st.sc : VZ.dot(VEC.bank, x); });
            var a = VZ.softmax(sc), z = mix(a, X);
            var barX = 132, barW = s.w - barX - 52;
            VZ.text(ctx, 'word', 12, 12, { size: 11.5, color: C.dim });
            VZ.text(ctx, 'score', 118, 12, { size: 11.5, color: C.violet, align: 'right', weight: 700 });
            VZ.text(ctx, 'share', barX, 12, { size: 11.5, color: C.amber, weight: 700 });
            RIVER.forEach(function (t, i) {
              var y = 35 + i * 22, hot = t === 'river';
              if (hot) VZ.rrect(ctx, 6, y - 11, s.w - 12, 22, 5, { fill: VZ.alpha(C.panel, 0.9) });
              VZ.text(ctx, t, 12, y, { size: 12.5, weight: t === 'bank' || hot ? 700 : 500, color: t === 'bank' ? C.blue : C.ink });
              VZ.text(ctx, nd(sc[i]), 118, y, { size: 12.5, mono: true, color: C.violet, align: 'right', weight: 600 });
              VZ.rrect(ctx, barX, y - 7, Math.max(2, a[i] * barW), 14, 3, { fill: C.amber });
              VZ.text(ctx, nd(a[i]), barX + Math.max(2, a[i] * barW) + 6, y, { size: 12, mono: true, color: C.amber });
            });
            VZ.line(ctx, 12, 164, s.w - 12, 164, { color: C.grid, width: 1 });
            VZ.text(ctx, 'mix: shares × word vectors', 12, 178, { size: 12, color: C.dim });
            VZ.text(ctx, 'new “bank” = ' + pt(z), 12, 196, { size: 13.5, mono: true, weight: 700, color: C.green });
          } });
      }
    },

    'w17-3': {
      week: 'w17', hash: 'qkv', short: 'Query, key, value', title: 'Queries, keys and values',
      points: [
        'A <span class="k k-x">query</span> is what a word looks for. A <span class="k k-t">key</span> is what a word offers to be found by.',
        'A <span class="k k-o">value</span> is what it hands over. Three learned matrices make all three.',
        'Query · key, divided by √2, is a <span class="k k-b">score</span>. Softmax makes <span class="k k-w">weights</span> that mix the values.'
      ],
      caption: 'Choose the word that asks in “the river bank flooded”.',
      fig: function (el) {
        var M = fourWords();
        VZ.stage(el, { height: 212, testWidths: W, state: { q: 2 },
          controls: [{ type: 'seg', key: 'q', label: '', options: TK.map(function (w, i) { return [i, w]; }) }],
          draw: function (ctx, s, st) {
            var q = +st.q, lw = 54, cw = Math.min(80, (s.w - lw - 10) / 4), x0 = lw + 4;
            VZ.text(ctx, 'query of “' + TK[q] + '” = ' + pt(M.Q[q]), 8, 11, { size: 12.5, color: C.blue, weight: 700 });
            var rows = [
              ['key', C.teal, 34, function (j) { return [nd(M.K[j][0]), nd(M.K[j][1])]; }, function () { return 0.3; }],
              ['q · key', C.violet, 21, function (j) { return [nd(M.S0[q][j])]; }, function (j) { return Math.abs(M.S0[q][j]) / 5; }],
              ['÷ √2', C.violet, 21, function (j) { return [nd(M.S[q][j])]; }, function (j) { return Math.abs(M.S[q][j]) / 3.5; }],
              ['weight', C.amber, 21, function (j) { return [nd(M.A[q][j])]; }, function (j) { return M.A[q][j]; }],
              ['value', C.green, 34, function (j) { return [nd(M.V[j][0]), nd(M.V[j][1])]; }, function () { return 0.3; }]
            ];
            TK.forEach(function (w, j) {
              VZ.text(ctx, w, x0 + j * cw + cw / 2, 33, { size: 12, align: 'center', weight: j === q ? 700 : 500, color: j === q ? C.blue : C.ink });
            });
            var y = 43;
            rows.forEach(function (row) {
              VZ.text(ctx, row[0], lw - 2, y + row[2] / 2, { size: 11.5, color: row[1], align: 'right', weight: 700 });
              TK.forEach(function (_, j) { cell(ctx, x0 + j * cw, y, cw, row[2], row[1], row[4](j), row[3](j)); });
              y += row[2] + 1;
            });
            VZ.text(ctx, 'new vector = ' + pt(M.Z[q]), 8, y + 14, { size: 13.5, mono: true, weight: 700, color: C.green });
          } });
      }
    },

    'w17-4': {
      week: 'w17', hash: 'formula', short: 'Attention formula', title: 'Scaled dot-product attention',
      points: [
        'Score every query against every key, and divide by \\(\\sqrt{d_k}\\). Apply softmax to each row, and mix the values.',
        'In one line: \\(\\operatorname{softmax}\\!\\left(\\dfrac{\\kx{Q}\\,\\kt{K}^{\\top}}{\\sqrt{d_k}}\\right) \\ko{V}\\)',
        'Each row of <span class="k k-w">weights</span> belongs to one word that asks. It adds up to 1.'
      ],
      caption: 'Move through the four moves for “the river bank flooded”. Here d_k = 2.',
      fig: function (el) {
        var M = fourWords();
        var MOVES = [
          ['1. score: Q Kᵀ', M.S0, C.violet, 5, 'one row for each word that asks'],
          ['2. divide by √2', M.S, C.violet, 3.5, 'the scores stay near 1'],
          ['3. softmax, each row', M.A, C.amber, 1, 'each row adds up to 1.00'],
          ['4. mix the values: × V', M.Z, C.green, 2.5, 'one new vector for each word']
        ];
        VZ.stage(el, { height: 180, testWidths: W, state: { m: 1 },
          controls: [{ type: 'slider', key: 'm', label: 'Move', min: 1, max: 4, step: 1, value: 1, fmt: function (v) { return String(Math.round(v)) + ' of 4'; } }],
          draw: function (ctx, s, st) {
            var k = Math.round(st.m) - 1, mv = MOVES[k], G = mv[1], lw = 66, cw = Math.min(56, (s.w - lw - 10) / 4), ch = 26;
            var cols = G[0].length, x0 = lw + (4 - cols) * cw / 2, y0 = 46;
            VZ.text(ctx, mv[0], 8, 12, { size: 13.5, weight: 700, color: mv[2] });
            if (k < 3) TK.forEach(function (w, j) { VZ.text(ctx, w, x0 + j * cw + cw / 2, 35, { size: 11.5, color: C.teal, align: 'center' }); });
            else VZ.text(ctx, 'new vector', x0 + cw, 35, { size: 11.5, color: C.green, align: 'center' });
            TK.forEach(function (w, i) {
              VZ.text(ctx, w, lw - 6, y0 + i * ch + ch / 2, { size: 12, color: C.blue, align: 'right' });
              G[i].forEach(function (v, j) { cell(ctx, x0 + j * cw, y0 + i * ch, cw, ch, mv[2], Math.abs(v) / mv[3], [nd(v)]); });
            });
            VZ.text(ctx, mv[4], s.w / 2, y0 + 4 * ch + 16, { size: 12, color: C.dim, align: 'center' });
          } });
      }
    },

    'w17-5': {
      week: 'w17', hash: 'scale', short: 'Divide by √d', title: 'Why divide by √d',
      points: [
        'A <span class="k k-b">score</span> is a sum of d products. With d numbers in each vector, it is typically about √d in size.',
        'A large gap between scores becomes a large ratio between <span class="k k-w">weights</span>. One word takes almost everything.',
        'Divide every score by \\(\\sqrt{d_k}\\). The scores stay near 1, so softmax keeps sharing.'
      ],
      caption: 'Make the vectors longer and compare the eight weights, without and with the division.',
      fig: function (el) {
        var DS = [4, 16, 64, 256];
        /* one random query and eight random keys, drawn as in the lesson (same seed, same order) */
        var walks = (function () {
          var r = VZ.rng(2495 * 7919 + 13), q = [], out = [], i, j;
          for (i = 0; i < 256; i++) q.push(r.normal());
          for (j = 0; j < 8; j++) { var w = [0], sum = 0; for (i = 0; i < 256; i++) { sum += q[i] * r.normal(); w.push(sum); } out.push(w); }
          return out;
        })();
        VZ.stage(el, { height: 190, testWidths: W, state: { i: 2 },
          controls: [{ type: 'slider', key: 'i', label: 'Numbers in a vector, d', min: 0, max: 3, step: 1, value: 2, fmt: function (v) { return String(DS[Math.round(v)]); } }],
          draw: function (ctx, s, st) {
            var d = DS[Math.round(st.i)], root = Math.sqrt(d), pw = (s.w - 24) / 2;
            VZ.text(ctx, 'typical score: about √' + d + ' = ' + root, s.w / 2, 12, { size: 13, weight: 700, color: C.violet, align: 'center' });
            [false, true].forEach(function (div, p) {
              var a = VZ.softmax(walks.map(function (w) { return div ? w[d] / root : w[d]; }));
              var x = 8 + p * (pw + 8), bw = (pw - 12) / 8, base = 150, hmax = 96;
              VZ.rrect(ctx, x, 28, pw, 158, 8, { fill: VZ.alpha(C.panel, 0.5) });
              VZ.text(ctx, div ? 'with ÷ √' + d : 'no division', x + pw / 2, 42, { size: 12, weight: 700, align: 'center', color: div ? C.ink : C.rose });
              a.forEach(function (v, j) { var h = Math.max(1.5, v * hmax); VZ.rrect(ctx, x + 6 + j * bw + 1, base - h, bw - 2, h, 2, { fill: C.amber }); });
              VZ.line(ctx, x + 6, base + 0.5, x + pw - 6, base + 0.5, { color: C.axis, width: 1 });
              VZ.text(ctx, 'largest weight', x + pw / 2, 162, { size: 11, color: C.dim, align: 'center' });
              VZ.text(ctx, nd(VZ.max(a)), x + pw / 2, 177, { size: 14, mono: true, weight: 700, color: C.amber, align: 'center' });
            });
          } });
      }
    }
  };
})());
