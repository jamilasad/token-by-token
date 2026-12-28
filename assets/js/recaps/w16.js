/* Recaps of Week 16: Recurrent networks and the road to attention.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w16-1'  recurrent state and backprop through time
     'w16-2'  vanishing gradients
     'w16-3'  LSTM and GRU gates
     'w16-4'  encoder-decoder (seq2seq)
     'w16-5'  Bahdanau attention
   Entry: { week: 'w16', hash: section id in lessons/w16-rnn-seq2seq.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* a box tinted with a role colour, with an optional text */
  function box(ctx, x, y, w, h, col, text, size) {
    var fill = VZ.mix(C.panel, col, 0.45);
    VZ.rrect(ctx, x, y, w, h, 5, { fill: fill, stroke: col, width: 1 });
    if (text) VZ.text(ctx, text, x + w / 2, y + h / 2 + 0.5, { size: size || 12, mono: true, weight: 700, align: 'center', color: VZ.on(fill) });
  }

  return {
    'w16-1': {
      week: 'w16', hash: 'rnn', short: 'Recurrent state', title: 'The recurrent hidden state',
      points: [
        'One <span class="k k-o">hidden state</span> is updated at every token, from the <span class="k k-x">new token</span> and the old state.',
        'The <b>same weights</b> serve every step, so it can read a text of any length.',
        'Learning goes back through time: the <span class="k k-e">gradient</span> is multiplied once for every step, so it vanishes or explodes unless the factors stay close to 1.'
      ],
      caption: 'Read “water” letter by letter. Each column is the hidden state after that letter.',
      fig: function (el) {
        var H = [[0.90, 0.23, 0.03], [0.45, -0.23, -0.20], [-0.18, -0.49, -0.48], [0.37, -0.98, 0.19], [-0.89, -0.91, 0.82]];
        VZ.stage(el, { height: 152, testWidths: W, state: { n: 2 },
          controls: [{ type: 'slider', key: 'n', label: 'Letters read', min: 1, max: 5, step: 1, value: 2, fmt: function (v) { return Math.round(v) + ' of 5'; } }],
          draw: function (ctx, s, st) {
            var n = Math.round(st.n), cw = Math.min(70, (s.w - 8) / 5), x0 = (s.w - 5 * cw) / 2, bw = Math.min(48, cw - 12);
            'water'.split('').forEach(function (c, i) {
              var cx = x0 + (i + 0.5) * cw, on = i < n;
              box(ctx, cx - 15, 4, 30, 30, on ? C.blue : C.faint, c, 17);
              VZ.arrow(ctx, cx, 37, cx, 50, { color: on ? C.dim : C.grid, head: 5 });
              H[i].forEach(function (v, k) {
                var y = 53 + k * 24;
                if (on) box(ctx, cx - bw / 2, y, bw, 22, C.green, nd(v));
                else VZ.rrect(ctx, cx - bw / 2, y, bw, 22, 5, { stroke: C.grid, width: 1 });
              });
              if (i < 4) VZ.arrow(ctx, cx + bw / 2 + 1, 88, cx + cw - bw / 2 - 1, 88, { color: i + 1 < n ? C.green : C.grid, head: 6, width: 2 });
            });
            VZ.text(ctx, 'the same weights at every step', s.w / 2, 139, { size: 12, color: C.dim, align: 'center' });
          } });
      }
    },

    'w16-3': {
      week: 'w16', hash: 'lstm', short: 'LSTM gates', title: 'LSTM and GRU gates',
      points: [
        'An LSTM has a second vector, the <span class="k k-t">cell state</span>. It is copied from step to step.',
        '<span class="k k-w">Gates</span> from 0 (closed) to 1 (open) set what is kept (forget: 1 means keep), written (input) and shown (output).',
        '\\(\\kt{c_t} = \\kw{f_t} \\odot \\kt{c_{t-1}} + \\kw{i_t} \\odot \\kx{g_t}\\). Here \\(\\kx{g_t}\\) is the new value. A <b>GRU</b> has fewer gates.'
      ],
      caption: 'Set both gates. Can the 0.9 stay clear?',
      fig: function (el) {
        var G = [0, -0.6, 0.9, 0.2, -0.4, 0.1, -0.5, -0.6, 0.5, 0.6, -0.3, 0.5, -0.1, -0.6];
        function gate(key, label) { return { type: 'slider', key: key, label: label, min: 0, max: 1, step: 0.05, value: 1, fmt: function (v) { return nd(v); } }; }
        VZ.stage(el, { height: 188, testWidths: W, state: { f: 1, i: 1 },
          controls: [gate('f', 'Forget gate'), gate('i', 'Input gate')],
          draw: function (ctx, s, st) {
            var cw = Math.min(26, (s.w - 16) / G.length), x0 = (s.w - G.length * cw) / 2, x1 = x0 + G.length * cw, c = 0;
            var S = G.map(function (v) { c = st.f * c + st.i * v; return c; });
            function bars(vals, mid, unit, col) {
              VZ.line(ctx, x0, mid, x1, mid, { color: C.axis, width: 1 });
              vals.forEach(function (v, j) {
                var h = v * unit;
                VZ.rrect(ctx, x0 + j * cw + cw * 0.18, h >= 0 ? mid - h : mid, cw * 0.64, Math.max(1.5, Math.abs(h)), 2, { fill: col });
              });
            }
            VZ.text(ctx, 'offered at each step', x0, 9, { size: 12, weight: 700, color: C.blue });
            bars(G, 52, 22, C.blue);
            VZ.text(ctx, '0.9', x0 + 2.5 * cw, 25, { size: 11.5, mono: true, weight: 700, align: 'center' });
            VZ.text(ctx, 'stored: the cell state', x0, 79, { size: 12, weight: 700, color: C.teal });
            bars(S, 126, 34, C.teal);
            VZ.text(ctx, 'cell state at the end: ' + nd(c), s.w / 2, 176, { size: 13, mono: true, weight: 700, color: C.teal, align: 'center' });
          } });
      }
    },

    'w16-4': {
      week: 'w16', hash: 'seq2seq', short: 'Encoder-decoder', title: 'Encoder-decoder (seq2seq)',
      points: [
        'The <b>encoder</b> reads the input. Its last <span class="k k-o">state</span> is meant to sum up everything it has read.',
        'The <b>decoder</b> starts from that state and writes one token at a time. Each token becomes its next input, until an end token.',
        '<b>The bottleneck:</b> the whole input must fit into one vector of fixed size. The longer the input, the more is lost.'
      ],
      caption: 'Five words go in. One vector passes to the decoder, which writes four words.',
      fig: function (el) {
        VZ.stage(el, { height: 214, testWidths: W, state: {}, controls: [],
          draw: function (ctx, s) {
            var x0 = Math.max(6, (s.w - 300) / 2 + 6), step = 40, bw = 28, i, x;
            function mid(j) { return x0 + j * step + bw / 2; }
            var lx = x0 + 5 * step + 4;
            for (i = 0; i < 5; i++) {
              x = x0 + i * step;
              box(ctx, x, 6, bw, 18, C.blue);
              VZ.arrow(ctx, mid(i), 27, mid(i), 45, { color: C.dim, head: 6 });
              box(ctx, x, 48, bw, 30, C.green);
              if (i < 4) VZ.arrow(ctx, x + bw + 1, 63, x + step - 1, 63, { color: C.green, head: 5 });
            }
            VZ.text(ctx, 'input words', lx, 15, { size: 12, color: C.blue, weight: 700 });
            VZ.text(ctx, 'encoder', lx, 63, { size: 13, weight: 700 });
            VZ.line(ctx, mid(4), 78, mid(4), 101, { color: C.green, width: 4 });
            VZ.line(ctx, mid(4) + 2, 101, mid(0) - 2, 101, { color: C.green, width: 4 });
            VZ.arrow(ctx, mid(0), 101, mid(0), 127, { color: C.green, width: 4, head: 9 });
            VZ.text(ctx, 'one vector', mid(4) + 14, 93, { size: 13, weight: 700, color: C.green });
            VZ.text(ctx, 'say, 512 numbers', mid(4) - 4, 115, { size: 11.5, color: C.dim });
            for (i = 0; i < 4; i++) {
              x = x0 + i * step;
              box(ctx, x, 130, bw, 30, C.green);
              if (i < 3) VZ.arrow(ctx, x + bw + 1, 145, x + step - 1, 145, { color: C.green, head: 5 });
              VZ.arrow(ctx, mid(i), 163, mid(i), 182, { color: C.dim, head: 6 });
              VZ.rrect(ctx, x, 185, bw, 18, 5, { fill: C.panel, stroke: C.ink, width: 1 });
              if (i < 3) VZ.arrow(ctx, x + bw - 2, 185, x + step + 4, 162, { color: C.dim, head: 6, dash: [3, 3] });
            }
            VZ.text(ctx, 'decoder', lx, 145, { size: 13, weight: 700 });
            VZ.text(ctx, 'output words', x0 + 4 * step - 4, 194, { size: 12, weight: 700 });
          } });
      }
    },

    'w16-5': {
      week: 'w16', hash: 'attention', short: 'First attention', title: 'Bahdanau attention',
      points: [
        'Keep <b>all</b> encoder states. For each output word, the decoder gives every input word a <span class="k k-b">score</span>: how well it fits now.',
        'Softmax turns the scores into <span class="k k-w">weights</span>. They are positive and add up to 1.',
        'The <span class="k k-o">context vector</span> is the weighted average of the states: \\(\\ko{c_t} = \\sum_j \\kw{a_{tj}} \\ko{h_j}\\). Each output word gets its own.'
      ],
      caption: 'Move the score of “eat” and watch the weights and the context vector follow.',
      fig: function (el) {
        var WORDS = ['cats', 'eat', 'fish'], H = [[1, 0], [0, 1], [-1, 1]];
        VZ.stage(el, { height: 188, testWidths: W, state: { e: 0 },
          controls: [{ type: 'slider', key: 'e', label: 'Score of “eat”', min: -3, max: 5, step: 0.5, value: 0, fmt: function (v) { return nd(v, 1); } }],
          draw: function (ctx, s, st) {
            var sc = [2, st.e, 1], a = VZ.softmax(sc), ex = sc.map(Math.exp), tot = ex[0] + ex[1] + ex[2], c = [0, 0];
            a.forEach(function (w, i) { c[0] += w * H[i][0]; c[1] += w * H[i][1]; });
            var lw = 66, cw = Math.min(88, (s.w - lw - 6) / 3), x0 = lw;
            [['state', C.green, 36], ['score', C.violet, 60], ['e^score', C.dim, 84], ['weight', C.amber, 126]].forEach(function (r) {
              VZ.text(ctx, r[0], 8, r[2], { size: 12, weight: 700, color: r[1] });
            });
            WORDS.forEach(function (w, i) {
              var cx = x0 + (i + 0.5) * cw;
              VZ.text(ctx, w, cx, 12, { size: 13, weight: 700, color: C.blue, align: 'center' });
              VZ.text(ctx, '(' + nd(H[i][0], 0) + ', ' + nd(H[i][1], 0) + ')', cx, 36, { size: 12.5, mono: true, color: C.green, align: 'center', weight: 600 });
              VZ.text(ctx, nd(sc[i], sc[i] % 1 ? 1 : 0), cx, 60, { size: 13, mono: true, color: C.violet, align: 'center', weight: 700 });
              VZ.text(ctx, nd(ex[i]), cx, 84, { size: 12.5, mono: true, align: 'center' });
              VZ.text(ctx, nd(a[i], 3), cx, 126, { size: 13, mono: true, color: C.amber, align: 'center', weight: 700 });
              VZ.rrect(ctx, x0 + i * cw + 8, 138, cw - 16, 8, 3, { fill: C.panel });
              VZ.rrect(ctx, x0 + i * cw + 8, 138, Math.max(2, a[i] * (cw - 16)), 8, 3, { fill: C.amber });
            });
            VZ.line(ctx, x0 + 4, 96, x0 + 3 * cw - 4, 96, { color: C.axis, width: 1 });
            VZ.text(ctx, 'total ' + nd(tot), x0 + 1.5 * cw, 108, { size: 12, mono: true, color: C.dim, align: 'center' });
            VZ.text(ctx, 'context = (' + nd(c[0]) + ', ' + nd(c[1]) + ')', s.w / 2, 172, { size: 14, mono: true, weight: 700, color: C.green, align: 'center' });
          } });
      }
    }
  };
})());
