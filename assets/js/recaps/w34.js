/* Recaps of Week 34: Fast inference.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w34-1'  time to first token and tokens per second
     'w34-2'  KV cache in depth
     'w34-3'  static and continuous batching
     'w34-4'  speculative decoding
     'w34-5'  FlashAttention and paged attention
   Entry: { week: 'w34', hash: section id in lessons/w34-fast-inference.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380], NB = '\u00a0';
  function commas(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  /* several pieces of text on one line: [[text, color, weight], ...] */
  function line(ctx, parts, x, y, size) {
    parts.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, { size: size || 13.5, weight: p[2] || 500, color: p[1] || C.ink }); });
  }

  return {
    'w34-1': {
      week: 'w34', hash: 'phases', short: 'Two waiting times', title: 'Time to first token and tokens per second',
      points: [
        '<b>Prefill</b> reads the whole prompt in one pass. <b>Decoding</b> then writes one new token in each pass.',
        '<b>Time to first token</b> is the wait until something appears. It grows with the prompt.',
        '<b>Tokens per second</b> is how fast the text then flows, during decoding.'
      ],
      caption: 'On the example machine, a pass takes 20 ms plus 0.1 ms for each token in it; change the prompt and the answer.',
      fig: function (el) {
        /* the lesson's example machine */
        function request(n, out) { var pre = 0.020 + n * 0.0001, t = pre, times = [pre]; for (var i = 1; i < out; i++) { t += 0.020 + 0.0001; times.push(t); } return { pre: pre, times: times, total: t, tps: (out - 1) / (t - pre) }; }
        function secs(v) { return v < 0.9995 ? commas(v * 1000) + NB + 'ms' : VZ.fmt(v, 1) + NB + 's'; }
        VZ.stage(el, { height: 200, testWidths: W, state: { n: 1000, out: 200 },
          controls: [{ type: 'slider', key: 'n', label: 'Prompt tokens', min: 100, max: 8000, step: 100, value: 1000, fmt: commas },
                     { type: 'slider', key: 'out', label: 'Answer tokens', min: 10, max: 400, step: 10, value: 200, fmt: String }],
          draw: function (ctx, s, st) {
            var q = request(st.n, st.out), x = 10, w = s.w - 20, y = 46, h = 42;
            function X(v) { return x + v / q.total * w; }
            var px = X(q.pre), left = px > s.w / 2;
            VZ.rrect(ctx, x, y, w, h, 6, { fill: C.panel });
            VZ.rrect(ctx, x, y, Math.max(2, px - x), h, Math.min(5, px / 6), { fill: C.amber });
            for (var i = 1; i < q.times.length; i++) { var a = X(q.times[i - 1]), b = X(q.times[i]), g = Math.min(3, (b - a) * 0.42); VZ.rrect(ctx, a + g, y + 6, b - a - g, h - 12, Math.min(3, (b - a) / 4), { fill: C.green }); }
            VZ.arrow(ctx, px, y - 20, px, y - 2, { color: C.amber, width: 1.75, head: 7 });
            VZ.text(ctx, 'first token', px + (left ? -8 : 8), y - 16, { size: 12.5, weight: 650, color: C.amber, align: left ? 'right' : 'left' });
            VZ.text(ctx, '0', x, y + h + 13, { size: 12, color: C.dim });
            VZ.text(ctx, secs(q.total), x + w, y + h + 13, { size: 12, color: C.dim, align: 'right' });
            line(ctx, [['time to first token: ', C.dim], [secs(q.pre), C.amber, 700]], x, 133);
            line(ctx, [['tokens per second: ', C.dim], [VZ.fmt(q.tps, 1), C.green, 700]], x, 158);
            line(ctx, [['total time: ', C.dim], [secs(q.total), C.ink, 700]], x, 183);
          } });
      }
    },

    'w34-2': {
      week: 'w34', hash: 'kvcache', short: 'KV cache', title: 'KV cache in depth',
      points: [
        'With no memory, each new token sends <b>all earlier tokens</b> through the model again. That is mostly repetition.',
        'The mask hides later words, so old keys and values <b>never change</b>. Keep them: that is the <b>KV cache</b>.',
        'A new token makes <b>one query, one key and one value</b>. The query looks at all keys. Queries are not kept.'
      ],
      caption: 'A prompt of six words and seven passes: switch the cache off and count the tokens that go through the model.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { c: 'yes' },
          controls: [{ type: 'seg', key: 'c', label: 'Cache', options: [['yes', 'with the cache'], ['no', 'without it']], value: 'yes' }],
          draw: function (ctx, s, st) {
            var cached = st.c === 'yes', x = 8, lw = 52, rh = 19, cw = Math.min(22, (s.w - 2 * x - lw - 30) / 12), tot = 0;
            VZ.text(ctx, 'tokens through the model', x, 14, { size: 13, weight: 650 });
            for (var r = 0; r < 7; r++) {
              var y = 28 + r * rh, len = 6 + r;
              VZ.text(ctx, 'pass ' + (r + 1), x, y + rh / 2, { size: 12, color: C.dim });
              for (var c = 0; c < len; c++) {
                var isNew = r > 0 && c === len - 1, X = x + lw + c * cw;
                if (r > 0 && !isNew && cached) VZ.rrect(ctx, X + 1.5, y + 2.5, cw - 3, rh - 5, 3, { fill: VZ.mix(C.bg, C.amber, 0.12), stroke: VZ.mix(C.panel, C.amber, 0.45), width: 1.25 });
                else VZ.rrect(ctx, X + 1, y + 2, cw - 2, rh - 4, 3, { fill: r === 0 ? C.amber : isNew ? C.green : VZ.mix(C.panel, C.rose, 0.72) });
              }
              var m = r === 0 ? 6 : cached ? 1 : len; tot += m;
              VZ.text(ctx, String(m), x + lw + len * cw + 7, y + rh / 2, { size: 12.5, weight: 700, color: r === 0 ? C.amber : cached ? C.green : C.rose });
            }
            VZ.legend(ctx, [{ label: 'read', color: C.amber }, { label: 'new', color: C.green }, cached ? { label: 'kept', color: VZ.mix(C.panel, C.amber, 0.45) } : { label: 'again', color: VZ.mix(C.panel, C.rose, 0.72) }], x, 172);
            line(ctx, [['here: ', C.dim], [tot + ' tokens', cached ? C.green : C.rose, 700]], x, 190);
            line(ctx, [['1,000 in, 200 out: ', C.dim], [cached ? '1,199 tokens' : '219,900 tokens', cached ? C.green : C.rose, 700]], x, 209);
          } });
      }
    },

    'w34-5': {
      week: 'w34', hash: 'memory', short: 'Tiles and pages', title: 'FlashAttention and paged attention',
      points: [
        '<b>FlashAttention</b> works in small <b>tiles</b> and keeps two running sums for each query. The big table is never stored.',
        'The result is <b>the same</b>, apart from rounding, and the number of multiplications is still quadratic.',
        '<b>Paged attention</b> stores the KV cache in small <b>pages</b>, handed out when needed. So more requests fit.'
      ],
      caption: 'Choose a method: change the tile size, or compare reserved memory with pages of 4 cells.',
      fig: function (el) {
        /* the lesson's two servers, run for T steps: 128 cells, answers of at most 16 */
        var N = 128, MAXL = 16, SZ = [8, 16, 32, 64, 128, 256, 512];
        var r = VZ.rng(3), len = VZ.range(4000).map(function () { return 4 + r.int(6) + (r() < 0.25 ? r.int(7) : 0); });
        function run(pg, T) {
          var A = { next: 0, run: [], back: [] }, B = { next: 0, run: [], back: [], free: VZ.range(N / pg) }, t, i, j, row;
          function take(S) { return S.back.length ? S.back.shift() : S.next++; }
          function over(q) { return q.n >= len[q.id % 4000]; }
          for (t = 1; t <= T; t++) {
            A.run = A.run.filter(function (q) { return !over(q); }); var used = {}; A.run.forEach(function (q) { used[q.row] = 1; });
            j = 0; for (row = 0; row < N / MAXL && j < 4; row++) if (!used[row]) { A.run.push({ id: take(A), row: row, n: 0 }); j++; } A.run.forEach(function (q) { q.n++; });
            B.run = B.run.filter(function (q) { if (over(q)) { B.free = B.free.concat(q.pages); return false; } return true; });
            j = 0; while (B.free.length > 2 && j < 4) { B.run.push({ id: take(B), pages: [], n: 0 }); j++; }
            for (i = 0; i < B.run.length; i++) { var q = B.run[i]; if (q.n === q.pages.length * pg) { while (!B.free.length && B.run.length - 1 > i) { var v = B.run.pop(); B.free = B.free.concat(v.pages); B.back.unshift(v.id); } if (!B.free.length) continue; q.pages.push(B.free.shift()); } q.n++; }
          }
          return { A: A, B: B };
        }
        var S = run(4, 10);
        VZ.stage(el, { height: 220, testWidths: W, state: { m: 't', ti: 2, res: 'res' },
          controls: [{ type: 'seg', key: 'm', label: 'Method', options: [['t', 'tiles'], ['p', 'pages']], value: 't' },
                     { type: 'slider', key: 'ti', label: 'Tile size', min: 0, max: 6, step: 1, value: 2, fmt: function (i) { return String(SZ[i]); }, when: function (st) { return st.m === 't'; } },
                     { type: 'seg', key: 'res', label: 'Memory', options: [['res', 'reserve 16'], ['pages', 'pages of 4']], value: 'res', when: function (st) { return st.m === 'p'; } }],
          draw: function (ctx, s, st) {
            var x = 8, w = s.w - 16, i;
            if (st.m === 't') {
              var v = SZ[st.ti], q = 148, qy = 30, m = 512 / v, c = q / m, tx = x + q + 14;
              VZ.text(ctx, 'the table of scores: 512 × 512', x, 14, { size: 13, weight: 650 });
              VZ.rrect(ctx, x, qy, q, q, 3, { fill: C.panel, stroke: C.axis, width: 1.25 });
              if (c >= 2.5) for (i = 1; i < m; i++) { VZ.line(ctx, x + i * c, qy, x + i * c, qy + q, { color: VZ.alpha(C.dim, 0.45), width: c < 5 ? 0.6 : 1 }); VZ.line(ctx, x, qy + i * c, x + q, qy + i * c, { color: VZ.alpha(C.dim, 0.45), width: c < 5 ? 0.6 : 1 }); }
              VZ.rrect(ctx, x + Math.floor(m / 3) * c, qy + Math.floor(m / 2) * c, c, c, Math.min(4, c / 5), { fill: C.amber });
              VZ.text(ctx, 'in memory', tx, qy + 20, { size: 13, color: C.dim });
              VZ.text(ctx, v + ' × ' + v, tx, qy + 46, { size: 15, weight: 650 });
              VZ.text(ctx, '= ' + commas(v * v), tx, qy + 70, { size: 17, weight: 700, color: C.amber });
              VZ.text(ctx, commas(m * m) + (m === 1 ? ' tile' : ' tiles'), tx, qy + 112, { size: 13, color: C.dim });
              line(ctx, [['to compute: ', C.dim], ['262,144', C.ink, 700], [', always', C.dim]], x, 203);
              return;
            }
            var paged = st.res === 'pages', Sv = paged ? S.B : S.A, cw = w / 16, ch = 17, y0 = 28;
            VZ.text(ctx, paged ? 'pages of 4, on demand' : 'reserve 16 cells for each', x, 14, { size: 13, weight: 650 });
            for (i = 0; i < N; i++) VZ.rrect(ctx, x + (i % 16) * cw + 1, y0 + Math.floor(i / 16) * ch + 1, cw - 2, ch - 2, 2, { fill: C.panel });
            Sv.run.forEach(function (q) {
              var size = paged ? q.pages.length * 4 : MAXL, col = q.id === 0 ? C.blue : q.id % 2 ? C.amber : VZ.mix(C.panel, C.amber, 0.66);
              for (var j = 0; j < size; j++) {
                var k = paged ? q.pages[Math.floor(j / 4)] * 4 + j % 4 : q.row * MAXL + j, X = x + (k % 16) * cw + 1, Y = y0 + Math.floor(k / 16) * ch + 1;
                if (j < q.n) VZ.rrect(ctx, X, Y, cw - 2, ch - 2, 2, { fill: col }); else VZ.rrect(ctx, X + 0.5, Y + 0.5, cw - 3, ch - 3, 2, { fill: VZ.alpha(C.rose, 0.16), stroke: VZ.alpha(C.rose, 0.75), width: 1 });
              }
            });
            VZ.legend(ctx, [{ label: 'token', color: C.amber }, { label: 'first request', color: C.blue }, { label: 'empty', color: VZ.mix(C.panel, C.rose, 0.55) }], x, 180);
            line(ctx, [['on average ', C.dim], [(paged ? '67' : '28') + NB + '%', C.amber, 700], [' in use', C.dim]], x, 205);
          } });
      }
    }
  };
})());
