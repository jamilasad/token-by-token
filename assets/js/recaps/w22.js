/* Recaps of Week 22: Decoding: from probabilities to text.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w22-1'  greedy and beam search
     'w22-2'  temperature
     'w22-3'  top-k and nucleus (top-p)
     'w22-4'  repetition penalties and stopping
     'w22-5'  the KV cache
   Entry: { week: 'w22', hash: section id in lessons/w22-decoding.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* numbers with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function group(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }

  /* the eight candidates after "the cat sat on the", with the lesson's made-up logits */
  var WORDS = ['mat', 'floor', 'sofa', 'roof', 'table', 'moon', 'idea', 'of'], Z = [3.0, 2.4, 2.2, 1.5, 1.2, 0.2, -1.0, -2.5];

  return {
    'w22-1': {
      week: 'w22', hash: 'beam', short: 'Greedy and beam', title: 'Greedy and beam search',
      points: [
        '<b>Greedy</b> decoding always takes the most probable token. In long text it can <span class="k k-e">run in a circle</span>.',
        '<b>Beam search</b> keeps the <b>B</b> most probable drafts at every step. With B = 1 it is greedy.',
        'Beam search suits tasks with <b>one right answer</b>. It makes open writing bland.'
      ],
      caption: 'A tiny word-pair model starts from “we”. Switch the beam width.',
      fig: function (el) {
        /* probabilities counted by the lesson from its 20 sentences */
        var GREEDY = 'we ran to the dog slept by the dog slept by the'.split(' ');
        var P = [1 / 3, 1, 1, 5 / 32, 2 / 7, 1 / 2, 1, 5 / 32, 2 / 7, 1 / 2, 1];
        var p1 = P.reduce(function (a, b) { return a * b; }, 1), pg = 1 / 3 * 5 / 32;
        function chips(ctx, s, words, y, fill) {
          return VZ.chips(ctx, words, 10, y, { size: 13, h: 24, padX: 6, gap: 4, maxW: s.w - 20, fill: fill }).height;
        }
        VZ.stage(el, { height: 184, testWidths: W, state: { B: 1 },
          controls: [{ type: 'seg', key: 'B', label: 'Beam width', options: [[1, '1 (greedy)'], [2, '2']] }],
          draw: function (ctx, s, st) {
            var h;
            if (+st.B === 1) {
              VZ.text(ctx, 'one draft', 10, 12, { size: 12.5, weight: 700 });
              h = chips(ctx, s, GREEDY.concat('…'), 24, function (i) { return i >= 3 && i < GREEDY.length ? VZ.mix(C.panel, C.rose, 0.45) : C.panel; });
              VZ.text(ctx, 'A circle of four words.', 10, 24 + h + 22, { size: 13, weight: 700, color: C.rose });
              VZ.text(ctx, 'It never reaches a full stop.', 10, 24 + h + 43, { size: 12.5 });
              VZ.text(ctx, 'probability so far: ' + nd(p1, 5), 10, 24 + h + 64, { size: 12.5, mono: true, color: C.green });
              return;
            }
            VZ.text(ctx, 'draft 1: probability ' + nd(pg, 3), 10, 12, { size: 12.5, weight: 700 });
            h = chips(ctx, s, ['we', 'ran', 'to', 'the', 'dog', '…'], 23, C.panel);
            var y = 23 + h + 22;
            VZ.text(ctx, 'draft 2: finished, ' + nd(pg, 3), 10, y, { size: 12.5, weight: 700, color: C.green });
            h = chips(ctx, s, ['we', 'ran', 'to', 'the', 'garden', '.'], y + 11, VZ.mix(C.panel, C.green, 0.45));
            y += 11 + h + 22;
            VZ.text(ctx, '0.333 × 1 × 1 × 0.156 × 1', 10, y, { size: 13, mono: true });
            VZ.text(ctx, '= ' + nd(pg, 3), 10, y + 20, { size: 13, mono: true, weight: 700, color: C.green });
          } });
      }
    },

    'w22-2': {
      week: 'w22', hash: 'sampling', short: 'Temperature', title: 'Temperature',
      points: [
        'Divide every <span class="k k-b">logit</span> by the temperature T. Then apply softmax.',
        '\\(\\ko{p_i} = \\dfrac{e^{\\kb{z_i}/T}}{\\sum_j e^{\\kb{z_j}/T}}\\)',
        'Below 1 the favorites gain. Above 1 the probabilities get flatter. <b>No word is removed</b>, and the order stays.'
      ],
      caption: 'Words after “the cat sat on the”, with made-up logits. Move T and watch “mat”.',
      fig: function (el) {
        VZ.stage(el, { height: 204, testWidths: W, state: { T: 1 },
          controls: [{ type: 'slider', key: 'T', label: 'Temperature T', min: 0.1, max: 3, step: 0.1, value: 1, fmt: function (v) { return VZ.fmt(v, 1); } }],
          draw: function (ctx, s, st) {
            var p = VZ.softmax(Z.map(function (z) { return z / st.T; })), x0 = 104, bw = s.w - x0 - 52;
            VZ.text(ctx, 'logit', 90, 11, { size: 11.5, weight: 700, color: C.violet, align: 'right' });
            VZ.text(ctx, 'probability', x0, 11, { size: 11.5, weight: 700, color: C.green });
            WORDS.forEach(function (w, i) {
              var y = 32 + i * 22.5, len = Math.max(2, p[i] * bw);
              VZ.text(ctx, w, 8, y, { size: 12.5, mono: true, weight: i ? 500 : 700 });
              VZ.text(ctx, nd(Z[i], 1), 90, y, { size: 12.5, mono: true, color: C.violet, align: 'right' });
              VZ.rrect(ctx, x0, y - 8, len, 16, 3, { fill: C.green });
              VZ.text(ctx, nd(p[i], 3), x0 + len + 6, y, { size: 12, mono: true, color: i ? C.ink : C.green, weight: i ? 500 : 700 });
            });
          } });
      }
    },

    'w22-4': {
      week: 'w22', hash: 'penalties', short: 'Penalties, stopping', title: 'Penalties and stopping',
      points: [
        'A <b>frequency penalty</b> subtracts an amount from a token’s <span class="k k-b">logit</span> for <b>each</b> time it was already written.',
        'It cannot tell a silly repeat from a needed one. <b>Use small values, and none for code.</b>',
        'Three rules <b>stop</b> the loop: an <b>end token</b>, a <b>stop string</b>, and a <b>hard limit</b> on new tokens.'
      ],
      caption: 'Say “mat” was already written 3 times. Move the penalty and watch its logit.',
      fig: function (el) {
        VZ.stage(el, { height: 176, testWidths: W, state: { a: 0.3 },
          controls: [{ type: 'slider', key: 'a', label: 'Penalty', min: 0, max: 1, step: 0.1, value: 0.3, fmt: function (v) { return VZ.fmt(v, 1); } }],
          draw: function (ctx, s, st) {
            var new0 = Z[0] - 3 * st.a, x0 = 62, unit = (s.w - x0 - 44) / 3;
            VZ.text(ctx, 'logit of “mat”, written 3 times', 8, 12, { size: 12, color: C.dim });
            VZ.text(ctx, '3.0 − 3 × ' + VZ.fmt(st.a, 1) + ' = ' + nd(new0, 1), 8, 36, { size: 16, mono: true, weight: 700, color: C.violet });
            [0, 1, 2, 3].forEach(function (i) {
              var y = 70 + i * 27, v = i ? Z[i] : Math.max(0, new0);
              VZ.text(ctx, WORDS[i], 8, y, { size: 13, mono: true, weight: i ? 500 : 700 });
              if (!i && st.a > 0) VZ.rrect(ctx, x0, y - 9, Z[0] * unit, 18, 4, { stroke: C.dim, width: 1.25, dash: [4, 3] });
              if (v > 0.001) VZ.rrect(ctx, x0, y - 9, v * unit, 18, 4, { fill: VZ.alpha(C.violet, i ? 0.5 : 1) });
              VZ.text(ctx, nd(i ? Z[i] : new0, 1), x0 + (i ? v : Z[0]) * unit + 6, y, { size: 12.5, mono: true, color: C.violet, weight: i ? 500 : 700 });
            });
          } });
      }
    },

    'w22-5': {
      week: 'w22', hash: 'cache', short: 'The KV cache', title: 'The key-value cache',
      points: [
        'A <b>causal mask</b> keeps earlier tokens unchanged. So we store their <span class="k k-t">keys</span> and <span class="k k-o">values</span>.',
        'For t tokens, the plain loop computes t² <span class="k k-b">scores</span>. The cache needs only t.',
        'Same output. The price is <b>memory</b>: a key and a value per token and layer.'
      ],
      caption: 'Each violet square is one attention score computed now. Make the text longer.',
      fig: function (el) {
        var N = 16;
        VZ.stage(el, { height: 220, testWidths: W, state: { t: 5 },
          controls: [{ type: 'slider', key: 't', label: 'Tokens', min: 1, max: N, step: 1, value: 5, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var t = Math.round(st.t), half = s.w / 2, g = Math.min(128, half - 12), c = g / N, top = 26, i, j;
            var x = [(half - g) / 2, half + (half - g) / 2];
            [['plain loop', t * t, t * (t + 1) * (2 * t + 1) / 6], ['with the cache', t, t * (t + 1) / 2]].forEach(function (m, k) {
              var cen = half * k + half / 2;
              VZ.text(ctx, m[0], cen, 12, { size: 13, weight: 700, align: 'center' });
              for (i = 0; i < N; i++) for (j = 0; j < N; j++) {
                var on = k ? i === t - 1 && j < t : i < t && j < t;
                VZ.rrect(ctx, x[k] + j * c + 0.5, top + i * c + 0.5, c - 1, c - 1, 1, { fill: on ? C.violet : C.panel, alpha: on || (i < t && j < t) ? 1 : 0.45 });
              }
              VZ.text(ctx, 'now: ' + group(m[1]), cen, 195, { size: 13.5, mono: true, weight: 700, align: 'center', color: C.violet });
              VZ.text(ctx, 'in all: ' + group(m[2]), cen, 213, { size: 12.5, mono: true, align: 'center' });
            });
            for (j = 0; j < t; j++) {
              VZ.rrect(ctx, x[1] + j * c + 0.5, 158, c - 1, 10, 2, { fill: C.teal });
              VZ.rrect(ctx, x[1] + j * c + 0.5, 171, c - 1, 10, 2, { fill: C.green });
            }
            VZ.text(ctx, 'stored keys →', x[0] + g, 163, { size: 11.5, weight: 700, color: C.teal, align: 'right' });
            VZ.text(ctx, 'stored values →', x[0] + g, 177, { size: 11.5, weight: 700, color: C.green, align: 'right' });
          } });
      }
    }
  };
})());
