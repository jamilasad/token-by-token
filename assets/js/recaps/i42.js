/* Recaps of Industry week 42: Serving and infrastructure.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'i42-1'  serving engines
     'i42-2'  throughput vs latency
     'i42-3'  streaming and backpressure
     'i42-4'  autoscaling and capacity
     'i42-5'  gateways, fallbacks and caching
   Entry: { week: 'i42', hash: section id in lessons/i42-serving.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* "Four places on the machine": the tokens of the twelve answers, and who works in which place, and when */
  var LEN = [3, 9, 4, 6, 2, 8, 3, 5, 7, 2, 4, 6], ALL = VZ.sum(LEN), P = 4;
  function plan(together) {
    var free = [0, 0, 0, 0], b = [], next = 0, t = 0;
    while (next < LEN.length) {
      if (!together || free.every(function (f) { return f <= t; })) for (var p = 0; p < P && next < LEN.length; p++) if (free[p] <= t) { b.push({ i: next, p: p, s: t, e: t + LEN[next] }); free[p] = t + LEN[next]; next++; }
      t++;
    }
    return { b: b, T: VZ.max(free) };
  }
  var PLAN = { once: plan(false), all: plan(true) };

  /* "How many share the machine?": one step is 12 ms and 0.35 ms for each request */
  var FIX = 12, EACH = 0.35;
  function step(B) { return FIX + EACH * B; }
  function thou(v) { return Math.round(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ','); }

  return {
    'i42-1': {
      week: 'i42', hash: 'engine', short: 'Serving engine', title: 'What a serving engine does',
      points: [
        'A <b>serving engine</b> is the program that owns the processor. It runs one model for many requests at once. The requests that share a step are a <b>batch</b>.',
        '<b>Continuous batching</b>: after every step, finished requests leave, and <span class="k k-x">waiting</span> ones take their places.',
        'Each running request keeps a <span class="k k-b">KV cache</span> in memory until it ends. So memory limits how many requests fit.'
      ],
      caption: 'Each square is one token. Switch the rule and watch the empty places.',
      fig: function (el) {
        VZ.stage(el, { height: 204, testWidths: W, state: { rule: 'once' },
          controls: [{ type: 'seg', key: 'rule', label: '', options: [['once', 'Fill at once'], ['all', 'Wait for all']] }],
          draw: function (ctx, s, st) {
            var S = PLAN[st.rule], bad = st.rule === 'all', M = 6, x0 = M + 12, cw = (s.w - M - x0) / 24;
            VZ.text(ctx, 'four places; the number is the request', M, 15, { size: 12, color: C.dim });
            VZ.range(P).forEach(function (p) {
              var y = 27 + p * 29;
              VZ.text(ctx, String(p + 1), M + 3, y + 12, { size: 12, color: C.dim });
              VZ.rrect(ctx, x0, y, S.T * cw, 24, 3, { fill: C.panel });
              for (var j = 0; j < S.T; j++) if (!S.b.some(function (q) { return q.p === p && j >= q.s && j < q.e; })) VZ.rrect(ctx, x0 + j * cw + 1.5, y + 3, cw - 3, 18, 2, { stroke: C.dim, width: 1, dash: [2, 2] });
            });
            S.b.forEach(function (q) {
              var y = 27 + q.p * 29;
              /* one square for each token; the last one is shorter, so that a gap parts two requests */
              for (var j = q.s; j < q.e; j++) VZ.rrect(ctx, x0 + j * cw, y + 1, cw - (j === q.e - 1 ? 3 : 1), 22, 2, { fill: C.green });
              VZ.text(ctx, String(q.i + 1), x0 + q.s * cw + (cw - 1) / 2, y + 12.5, { size: 11, weight: 700, align: 'center', color: VZ.on(C.green) });
            });
            [0, 6, 12, 18, 24].forEach(function (v) { VZ.text(ctx, String(v), x0 + v * cw, 152, { size: 11.5, color: C.dim, align: v === 24 ? 'right' : v ? 'center' : 'left' }); });
            VZ.text(ctx, 'all twelve done after ' + S.T + ' steps', M, 171, { size: 13, weight: 700, color: bad ? C.rose : C.green });
            VZ.text(ctx, ALL + ' of ' + P * S.T + ' squares used = ' + VZ.fmt(100 * ALL / (P * S.T), 0) + '\u00a0%', M, 189, { size: 12, color: C.dim });
          } });
      }
    },

    'i42-2': {
      week: 'i42', hash: 'throughput', short: 'Share one machine', title: 'Throughput and latency',
      points: [
        '<b>Throughput</b> is the work done in a second for everybody. <b>Latency</b> is the time that one customer waits.',
        'A bigger <b>batch</b> serves more people, and each of them more slowly. So take the largest batch that keeps the time you promised.',
        'For a promise, use a <b>percentile</b>, not an average. Example: the time that 95 of 100 requests stay under. An average hides the slow ones.'
      ],
      caption: 'Move the batch. One bar grows while the other one shrinks.',
      fig: function (el) {
        VZ.stage(el, { height: 168, testWidths: W, state: { B: 64 },
          controls: [{ type: 'slider', key: 'B', label: 'Batch (requests)', min: 1, max: 128, step: 1, value: 64, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var M = 8, B = st.B, T = step(B), bw = s.w - 2 * M;
            VZ.text(ctx, 'one step: ' + FIX + ' + ' + EACH + ' × ' + B + ' = ' + VZ.fmt(T, 2) + ' ms', M, 15, { size: 12.5, mono: true, weight: 600 });
            [['the whole machine', 1000 * B / T, 1000 / EACH, C.green, 'the ceiling is 2,857'], ['each customer', 1000 / T, 1000 / step(1), C.amber, 'alone, one gets 81']].forEach(function (r, i) {
              var y = 40 + i * 68;
              VZ.text(ctx, r[0], M, y, { size: 13, weight: 700, color: r[3] });
              VZ.text(ctx, thou(r[1]) + ' tokens/s', s.w - M, y, { size: 13, mono: true, weight: 700, align: 'right', color: r[3] });
              VZ.rrect(ctx, M, y + 12, bw, 18, 4, { fill: C.panel });
              VZ.rrect(ctx, M, y + 12, Math.max(3, bw * r[1] / r[2]), 18, 4, { fill: r[3] });
              VZ.text(ctx, r[4], s.w - M, y + 42, { size: 11.5, color: C.dim, align: 'right' });
            });
          } });
      }
    },

    'i42-5': {
      week: 'i42', hash: 'gateway', short: 'Gateway, fallback', title: 'Gateway, fallback and cache',
      points: [
        'A <b>gateway</b> is one service that all model calls pass through. It holds the keys, applies the limits and handles failures.',
        'Set a <b>timeout</b> on each call. Before each retry, wait longer, by a random amount. A <b>fallback</b> is a second provider, smaller model or plain answer.',
        'A <b>cache</b> uses an earlier answer again, so there is no call. But a similar question can need a different answer.'
      ],
      caption: 'Let the model fail, or keep an answer in the cache. See who answers.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { fail: false, kept: false },
          controls: [
            { type: 'toggle', key: 'fail', label: 'The model fails', value: false },
            { type: 'toggle', key: 'kept', label: 'Answer in the cache', value: false }
          ],
          draw: function (ctx, s, st) {
            var M = 6, gw = Math.round((s.w - 2 * M) * 0.5), cx = M + gw / 2, rx = M + gw + 28, rw = s.w - M - rx, bw = (s.w - 2 * M - 12) / 2;
            var who = st.kept ? 'cache' : st.fail ? 'back' : 'model';
            function box(x, y, w, h, name, sub, col, on) {
              VZ.rrect(ctx, x, y, w, h, 8, { fill: C.panel, stroke: on ? col : C.axis, width: on ? 2.2 : 1 });
              VZ.text(ctx, name, x + w / 2, y + (sub ? 13 : h / 2 + 0.5), { size: 13, weight: 700, align: 'center', color: on ? col : C.dim });
              if (sub) VZ.text(ctx, sub, x + w / 2, y + 30, { size: 11.5, align: 'center', color: on ? C.ink : C.dim });
            }
            box(M, 8, s.w - 2 * M, 28, '“Can I return a tent?”', null, C.blue, true);
            VZ.arrow(ctx, cx, 37, cx, 55, { color: C.blue, head: 6 });
            box(M, 56, gw, 40, 'gateway', null, C.ink, true);
            box(rx, 56, rw, 40, 'cache', st.kept ? 'has an answer' : 'nothing kept', C.violet, st.kept);
            VZ.arrow(ctx, M + gw + 2, 76, rx - 2, 76, { color: st.kept ? C.violet : C.axis, head: 6 });
            var mx = M + bw / 2, fx = M + bw + 12 + bw / 2;
            VZ.arrow(ctx, cx, 98, mx, 122, { color: who === 'model' ? C.green : who === 'back' ? C.rose : C.axis, head: 6, dash: who === 'cache' ? [3, 3] : null });
            VZ.arrow(ctx, cx + 24, 98, fx, 122, { color: who === 'back' ? C.green : C.axis, head: 6, dash: who === 'back' ? null : [3, 3] });
            box(M, 124, bw, 42, 'model', who === 'cache' ? 'not called' : who === 'back' ? 'fails' : 'answers', who === 'back' ? C.rose : C.green, who !== 'cache');
            box(M + bw + 12, 124, bw, 42, 'fallback', who === 'back' ? 'answers' : 'not needed', C.green, who === 'back');
            var say = who === 'cache' ? 'The kept answer, with no call. Is it really the same question?' : who === 'back' ? 'First retries with longer waits. Still down: the fallback.' : 'The gateway sends the call to the model.';
            VZ.wrap(ctx, say, M, 184, s.w - 2 * M, { size: 12.5, weight: 600, line: 18 });
          } });
      }
    }
  };
})());
