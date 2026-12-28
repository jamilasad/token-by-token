/* Recaps of Industry week 44: Observability, LLMOps and cost.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'i44-1'  traces and spans
     'i44-2'  token and cost accounting
     'i44-3'  prompt and model versioning
     'i44-4'  CI for prompts
     'i44-5'  drift and incidents
   Entry: { week: 'i44', hash: section id in lessons/i44-llmops.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* the trace of the slow request of "Where did the time go?", with the example speeds of that board */
  function model(wait, pre, tok, i, o) { return wait + i / pre + o * tok; }
  var T1 = model(0.3, 6000, 0.02, 1650, 28), T2 = model(0.3, 6000, 0.02, 1900, 210), TC = model(0.15, 20000, 0.007, 120, 3);
  /* name, depth, seconds, colour; the start is added below */
  var SPANS = [
    ['answer request', 0, 0, 'violet'], ['check input', 1, TC, 'amber'], ['search help', 1, 0.23, 'blue'],
    ['embed question', 2, 0.03, 'blue'], ['vector search', 2, 0.08, 'blue'], ['re-rank', 2, 0.12, 'blue'],
    ['model turn 1', 1, T1, 'amber'], ['order lookup', 1, 2.25, 'teal'], ['attempt 1', 2, 2, 'teal'], ['attempt 2', 2, 0.25, 'teal'],
    ['model turn 2', 1, T2, 'amber'], ['check output', 1, 0.05, 'dim']
  ];
  var TOTAL = 0, at = [0, 0, 0];
  SPANS.forEach(function (p, i) {
    if (!i) return;
    var d = p[1], s = d === 1 ? at[1] : at[2];
    if (d === 1) { at[2] = at[1]; at[1] += p[2]; TOTAL += p[2]; }
    else at[2] += p[2];
    p[4] = s;
  });
  SPANS[0][2] = TOTAL; SPANS[0][4] = 0;

  /* the small real hash of "What was running?" (FNV-1a, 32 bits) */
  function print8(text) {
    var h = 0x811c9dc5;
    for (var i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return ('0000000' + (h >>> 0).toString(16)).slice(-8);
  }
  var P0 = 'You answer questions for Harbor. Use only the help pages. Returns are free for 30 days.';

  /* the ten piles of "The world changes": a normal month has 10 % in each */
  var EDGE = [-1.2816, -0.8416, -0.5244, -0.2533, 0, 0.2533, 0.5244, 0.8416, 1.2816], piles = null;
  function month() {
    if (piles) return piles;
    var r = VZ.rng(16), d, i, b, c, out = [];
    for (d = 0; d < 16; d++) {
      c = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      for (i = 0; i < 1000; i++) { var v = (d >= 15 ? 0.4 : 0) + r.normal(); b = 0; while (b < 9 && v > EDGE[b]) b++; c[b]++; }
      out.push(c);
    }
    piles = out; return out;
  }
  function psi(c) { return c.reduce(function (a, x) { var q = Math.max(x, 0.5) / 1000; return a + (q - 0.1) * Math.log(q / 0.1); }, 0); }

  return {
    'i44-1': {
      week: 'i44', hash: 'traces', short: 'Trace and spans', title: 'A trace is a tree of spans',
      points: [
        'A <b>span</b> is one piece of work, with a name, a start, an end and a status. A <span class="k k-b">trace</span> is all the spans of one request, as a tree.',
        'The tree shows <b>which step took the time</b>. Here writing the answer took 4.82 of 8.66 seconds, and 2 seconds were lost without a reply.',
        'A trace can hold what customers typed. So <b>redact</b> before you write: put a placeholder such as [ORDER] in place of private data.'
      ],
      caption: 'Open the request with the slider. An indented span belongs to the one above it.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { open: 3 },
          controls: [{ type: 'slider', key: 'open', label: 'Open', min: 1, max: 3, step: 1, value: 3, fmt: function (v) { return v === 1 ? 'the request' : v === 2 ? 'its parts' : 'all spans'; } }],
          draw: function (ctx, s, st) {
            var x0 = 116, ww = s.w - x0 - 42, rh = 17.2, deep = st.open - 1;
            SPANS.forEach(function (p, i) {
              var y = 6 + i * rh, shown = p[1] <= deep, bad = p[0] === 'attempt 1', col = bad ? C.rose : C[p[3]], x = x0 + p[4] / TOTAL * ww, w = Math.max(3, p[2] / TOTAL * ww);
              VZ.rrect(ctx, x0, y + 3, ww, 11, 3, { fill: C.panel, alpha: 0.6 });
              if (!shown) return;
              VZ.text(ctx, p[0], 4 + p[1] * 9, y + 9, { size: 11.5, color: bad ? C.rose : p[1] === 2 ? C.dim : C.ink, weight: bad || !p[1] ? 700 : 500 });
              VZ.rrect(ctx, x, y + 3, w, 11, 3, { fill: col });
              VZ.text(ctx, VZ.fmt(p[2], 2), s.w - 4, y + 9, { size: 11.5, mono: true, align: 'right', color: bad ? C.rose : C.dim, weight: bad ? 700 : 500 });
              if (bad) {
                var after = x + w + 5, lw = VZ.measure(ctx, 'no reply', { size: 11.5, weight: 700 });
                VZ.text(ctx, 'no reply', after + lw < x0 + ww ? after : x - 5, y + 9, { size: 11.5, weight: 700, color: C.rose, align: after + lw < x0 + ww ? 'left' : 'right' });
              }
            });
          } });
      }
    },

    'i44-3': {
      week: 'i44', hash: 'versions', short: 'Fingerprint', title: 'A fingerprint for each version',
      points: [
        'A <b>content hash</b> is a short fingerprint that a program computes from a text. The same text always gives the same fingerprint.',
        'Change <b>one character</b> and you get another fingerprint. So a change in a prompt cannot hide.',
        'A <b>release</b> is prompt, model, settings and data together, under one number such as r41. Write this number on every trace.'
      ],
      caption: 'Switch between 30 and 20 days. Compare the new fingerprint with the old one.',
      fig: function (el) {
        VZ.stage(el, { height: 218, testWidths: W, state: { d: '20' },
          controls: [{ type: 'seg', key: 'd', label: '', options: [['30', '30 days'], ['20', '20 days']] }],
          draw: function (ctx, s, st) {
            var M = 8, now = P0.replace('30 days', st.d + ' days'), F0 = print8(P0), F = print8(now), same = st.d === '30';
            VZ.rrect(ctx, M, 8, s.w - 2 * M, 80, 8, { fill: C.panel });
            VZ.text(ctx, 'the prompt', M + 8, 20, { size: 11.5, color: C.dim });
            var o = { size: 12, mono: true }, cw = VZ.measure(ctx, '0', o), x = M + 8, y = 40, hot = P0.indexOf('30 days'), n = 0;
            now.split(' ').forEach(function (word) {
              if (x + word.length * cw > s.w - M - 6) { x = M + 8; y += 17; }
              if (n <= hot && hot < n + word.length && !same) VZ.rrect(ctx, x + (hot - n) * cw - 1, y - 8, cw + 2, 16, 2, { fill: VZ.alpha(C.amber, 0.4), stroke: C.amber });
              VZ.text(ctx, word, x, y, o);
              x += (word.length + 1) * cw; n += word.length + 1;
            });
            var differ = 0, bw = Math.min(26, (s.w - 2 * M - 62) / 8);
            [['before', F0, C.blue, 98], ['now', F, same ? C.blue : C.amber, 144]].forEach(function (r) {
              VZ.text(ctx, r[0], M, r[3] + 17, { size: 12.5, weight: 700, color: r[2] });
              for (var i = 0; i < 8; i++) {
                var d = r[0] === 'now' && F[i] !== F0[i]; if (d) differ++;
                VZ.rrect(ctx, M + 62 + i * bw + 1, r[3], bw - 2, 34, 4, { fill: VZ.alpha(r[2], d ? 0.35 : 0.14), stroke: d ? r[2] : null });
                VZ.text(ctx, r[1][i], M + 62 + i * bw + bw / 2, r[3] + 17, { size: 16, mono: true, weight: 700, align: 'center' });
              }
            });
            VZ.text(ctx, same ? 'The same text: the same fingerprint.' : '1 character changed, ' + differ + ' of 8 signs differ.', M, 202, { size: 12.5, weight: 700, color: same ? C.green : C.amber });
          } });
      }
    },

    'i44-4': {
      week: 'i44', hash: 'release', short: 'Shadow release', title: 'Shadow first, then canary',
      points: [
        'A <b>shadow release</b> gets a copy of each real question. Its answers are stored, and no customer ever sees them. It may not act.',
        'A <b>canary release</b> gives the new release to a few real customers. The part grows in stages. If it is clearly worse, it drops to zero.',
        'Before both comes the <b>test gate</b>: run all test cases with the <span class="k k-x">old</span> and the <span class="k k-w">new release</span>, and compare.'
      ],
      caption: 'Switch between the two ways. Who gets an answer from the new release?',
      fig: function (el) {
        VZ.stage(el, { height: 202, testWidths: W, state: { way: 'shadow' },
          controls: [{ type: 'seg', key: 'way', label: '', options: [['shadow', 'Shadow'], ['canary', 'Canary']] }],
          draw: function (ctx, s, st) {
            var sh = st.way === 'shadow', M = 8, qw = 66, ew = 82, mx = (s.w - 84) / 2 - 1, ex = s.w - M - ew, mw = 84;
            function box(x, y, w, a, b, col, dash) {
              VZ.rrect(ctx, x, y, w, 46, 8, { fill: VZ.alpha(col, 0.13), stroke: col, width: 1.6, dash: dash || [] });
              VZ.text(ctx, a, x + w / 2, y + 15, { size: 12.5, weight: 700, align: 'center' });
              VZ.text(ctx, b, x + w / 2, y + 32, { size: 11.5, color: C.dim, align: 'center' });
            }
            box(M, 26, qw, 'question', sh ? 'real' : '100 real', C.dim);
            box(mx, 26, mw, 'old', 'release', C.blue);
            box(mx, 122, mw, 'new', 'release', C.amber);
            box(ex, 26, ew, 'customer', sh ? 'old answer' : '99 of 100', C.blue);
            if (sh) box(ex, 122, ew, 'stored', 'not seen', C.dim, [5, 4]); else box(ex, 122, ew, 'customer', '1 of 100', C.amber);
            VZ.arrow(ctx, M + qw + 2, 49, mx - 3, 49, { color: C.blue, head: 7 });
            VZ.arrow(ctx, mx + mw + 2, 49, ex - 3, 49, { color: C.blue, head: 7 });
            var tx = M + qw / 2;
            VZ.line(ctx, tx, 74, tx, 145, { color: C.amber, width: 1.8, dash: sh ? [5, 4] : [] });
            VZ.arrow(ctx, tx, 145, mx - 3, 145, { color: C.amber, head: 7, dash: sh ? [5, 4] : [] });
            VZ.arrow(ctx, mx + mw + 2, 145, ex - 3, 145, { color: C.amber, head: 7 });
            VZ.text(ctx, sh ? 'a copy' : 'a part', tx + 6, 133, { size: 11.5, color: C.amber, weight: 700 });
            VZ.text(ctx, sh ? 'No customer sees the new answer.' : 'A few customers get the new answer.', s.w / 2, 188, { size: 12.5, weight: 700, align: 'center', color: sh ? C.green : C.amber });
          } });
      }
    },

    'i44-5': {
      week: 'i44', hash: 'drift', short: 'Drift', title: 'Drift and incidents',
      points: [
        '<b>Drift</b> is a slow change: the questions change, the model behind a name changes, or the help pages get old.',
        'The <b>PSI</b> says how far ten piles are from a normal month. Many teams call under 0.1 a small change, and over 0.25 a large one.',
        'Drift says <b>different</b>, not <b>worse</b>: read examples first. When customers are hurt, it is an incident. Stop the harm first, understand it later.'
      ],
      caption: 'Each pile holds questions of one length, short on the left. Compare a quiet day with winter.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { day: 'd16' },
          controls: [{ type: 'seg', key: 'day', label: '', options: [['month', 'Month'], ['d1', 'Day 1'], ['d16', 'Day 16']] }],
          draw: function (ctx, s, st) {
            var M = 8, pw = (s.w - 2 * M) / 10, y1 = 140, sc = 540, k = st.day, c = k === 'month' ? null : month()[k === 'd1' ? 0 : 15];
            VZ.text(ctx, k === 'month' ? 'a normal month: 10 % each' : k === 'd1' ? 'day 1, quiet: 1,000 questions' : 'day 16, winter: 1,000 questions', M, 14, { size: 12.5, weight: 700, color: c ? C.amber : C.blue });
            for (var i = 0; i < 10; i++) {
              var x = M + i * pw, v = c ? c[i] / 1000 : 0.1;
              VZ.rrect(ctx, x + pw * 0.18, y1 - v * sc, pw * 0.64, v * sc, 2, { fill: c ? C.amber : C.blue });
              if (c) VZ.rrect(ctx, x + 2, y1 - 0.1 * sc, pw - 4, 0.1 * sc, 2, { stroke: C.blue, width: 1.8 });
            }
            VZ.line(ctx, M, y1, s.w - M, y1, { color: C.axis, width: 1.5 });
            VZ.text(ctx, '← short', M, 153, { size: 11.5, color: C.dim });
            VZ.text(ctx, 'blue: normal', s.w / 2, 153, { size: 11.5, color: C.blue, align: 'center' });
            VZ.text(ctx, 'long →', s.w - M, 153, { size: 11.5, color: C.dim, align: 'right' });
            var p = c ? psi(c) : 0, X = function (q) { return M + (s.w - 2 * M) * q / 0.3; }, over = p > 0.1;
            VZ.text(ctx, 'PSI ' + VZ.fmt(p, 3), M, 171, { size: 13.5, mono: true, weight: 700, color: over ? C.rose : C.green });
            VZ.rrect(ctx, M, 182, s.w - 2 * M, 12, 4, { fill: C.panel });
            if (p > 0) VZ.rrect(ctx, M, 182, Math.max(3, X(Math.min(p, 0.3)) - M), 12, 4, { fill: over ? C.rose : C.green });
            VZ.line(ctx, X(0.1), 178, X(0.1), 197, { color: C.white, width: 2 });
            VZ.line(ctx, X(0.25), 178, X(0.25), 197, { color: C.dim, width: 2 });
            VZ.text(ctx, '0.10', X(0.1), 206, { size: 11.5, color: C.ink, align: 'center' });
            VZ.text(ctx, '0.25', X(0.25), 206, { size: 11.5, color: C.dim, align: 'center' });
          } });
      }
    }
  };
})());
