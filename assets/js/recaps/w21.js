/* Recaps of Week 21: Build a GPT from scratch.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w21-1'  data batches for next-token training
     'w21-2'  the model class
     'w21-3'  the training loop
     'w21-4'  loss curves and overfitting
     'w21-5'  generating text
   Entry: { week: 'w21', hash: section id in lessons/w21-build-gpt.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a space gets a visible sign, as in the lesson */
  function vis(c) { return c === ' ' ? '␣' : c; }
  function show(str) { return str.split('').map(vis).join(''); }
  /* one character in a tinted cell */
  function cell(ctx, ch, x, y, w, h, color, tint) {
    var fill = color ? VZ.mix(C.panel, color, tint == null ? 0.5 : tint) : C.panel;
    VZ.rrect(ctx, x + 1, y, w - 2, h, 4, { fill: fill });
    if (ch != null) VZ.text(ctx, vis(ch), x + w / 2, y + h / 2 + 0.5, { size: Math.min(15, Math.max(12, w * 0.62)), mono: true, weight: 600, align: 'center', color: VZ.on(fill) });
  }

  /* the recorded run of the lesson notebook: [step, training loss, validation loss] */
  var HIST = [[0, 3.307, 3.307], [50, 1.918, 1.943], [100, 1.589, 1.63], [150, 1.225, 1.258], [200, 0.984, 1.032], [250, 0.826, 0.859], [300, 0.692, 0.809], [350, 0.655, 0.783], [400, 0.519, 0.752], [450, 0.503, 0.744], [500, 0.417, 0.705], [550, 0.381, 0.712], [600, 0.34, 0.728], [650, 0.305, 0.743], [700, 0.291, 0.737]];

  return {
    'w21-1': {
      week: 'w21', hash: 'data', short: 'Shifted targets', title: 'Inputs and shifted targets',
      points: [
        'The <span class="k k-t">targets</span> y are the same window, moved <b>one character to the right</b>. Nobody labels anything.',
        'A window of T tokens holds <b>T prediction problems</b>: from 1 character of <span class="k k-x">context</span> up to T.',
        'The notebook’s batch is 24 windows of 48 tokens: 24 × 48 = <b>1,152</b> predictions.'
      ],
      caption: 'A window of 8 characters. The sign ␣ is a space. Move the position to read each problem.',
      fig: function (el) {
        var X = 'the bake', Y = 'he baker', TEXT = 'the baker finds a glass';
        VZ.stage(el, { height: 196, testWidths: W, state: { t: 3 },
          controls: [{ type: 'slider', key: 't', label: 'Position', min: 0, max: 7, step: 1, value: 3, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var t = Math.round(st.t), cw = Math.min(36, (s.w - 36) / 8), x0 = (s.w - 8 * cw - 22) / 2 + 22, i;
            var tw = Math.min(14, (s.w - 16) / TEXT.length), tx = (s.w - TEXT.length * tw) / 2;
            for (i = 0; i < TEXT.length; i++) VZ.text(ctx, vis(TEXT.charAt(i)), tx + (i + 0.5) * tw, 19, { size: 13, mono: true, align: 'center', weight: i < 8 ? 700 : 500, color: i < 8 ? C.ink : C.dim });
            VZ.rrect(ctx, tx - 3, 6, 8 * tw + 6, 26, 5, { stroke: C.ink, width: 2 });
            VZ.text(ctx, 'x', x0 - 14, 62, { size: 15, mono: true, weight: 700, color: C.blue });
            VZ.text(ctx, 'y', x0 - 14, 98, { size: 15, mono: true, weight: 700, color: C.teal });
            for (i = 0; i < 8; i++) {
              cell(ctx, X.charAt(i), x0 + i * cw, 48, cw, 28, C.blue, i <= t ? 0.55 : 0.1);
              cell(ctx, Y.charAt(i), x0 + i * cw, 84, cw, 28, C.teal, i === t ? 0.6 : 0.1);
              VZ.text(ctx, String(i), x0 + (i + 0.5) * cw, 123, { size: 11, mono: true, align: 'center', color: i === t ? C.ink : C.dim, weight: i === t ? 700 : 500 });
            }
            VZ.rrect(ctx, x0, 46, (t + 1) * cw, 32, 5, { stroke: C.ink, width: 2 });
            VZ.rrect(ctx, x0 + t * cw, 82, cw, 32, 5, { stroke: C.ink, width: 2 });
            VZ.text(ctx, 'given', 16, 156, { size: 12.5, color: C.dim });
            VZ.text(ctx, '“' + show(X.slice(0, t + 1)) + '”', 80, 156, { size: 16, mono: true, weight: 700, color: C.blue });
            VZ.text(ctx, 'predict', 16, 182, { size: 12.5, color: C.dim });
            VZ.text(ctx, '“' + vis(Y.charAt(t)) + '”', 80, 182, { size: 16, mono: true, weight: 700, color: C.teal });
          } });
      }
    },

    'w21-2': {
      week: 'w21', hash: 'model', short: 'The GPT class', title: 'The model class',
      points: [
        '<b>Two embedding tables</b>: a vector for each token and one for each position. Then a <b>stack of blocks</b> and a <b>final norm</b>.',
        'A linear layer, the <b>head</b>, gives <span class="k k-o">one score for each token</span> of the vocabulary, at every position.',
        'For the loss, windows and tokens are flattened into one list of predictions. The <span class="k k-e">loss</span> is their average.'
      ],
      caption: 'One batch of the notebook on its way through the model. Move through the lines.',
      fig: function (el) {
        var STAGES = [
          { tag: 'ids', head: 'the ids go in', dims: [['24', 'windows'], ['48', 'tokens']], color: C.blue, note: 'one whole number in each place' },
          { tag: 'tables', head: 'after the two tables', dims: [['24', 'windows'], ['48', 'tokens'], ['64', 'features']], color: C.ink, note: 'each id became 64 numbers' },
          { tag: 'blocks', head: 'after the blocks and the norm', dims: [['24', 'windows'], ['48', 'tokens'], ['64', 'features']], color: C.ink, note: 'the shape stays the same' },
          { tag: 'head', head: 'the logits, after the head', dims: [['24', 'windows'], ['48', 'tokens'], ['27', 'scores']], color: C.green, note: '64 features in, 27 scores out' },
          { tag: 'flat', head: 'flattened', dims: [['1152', 'predictions'], ['27', 'scores']], color: C.green, note: '24 × 48 = 1,152, and no number moves' },
          { tag: 'loss', head: 'the loss', dims: null, color: C.rose, note: 'before training: 3.307' }
        ];
        VZ.stage(el, { height: 178, testWidths: W, state: { i: 1 },
          controls: [{ type: 'slider', key: 'i', label: 'Line', min: 1, max: 6, step: 1, value: 1, fmt: function (v) { return Math.round(v) + ' of 6'; } }],
          draw: function (ctx, s, st) {
            var k = Math.round(st.i) - 1, g = STAGES[k], bw = (s.w - 8) / 6, i;
            VZ.text(ctx, g.head, s.w / 2, 14, { size: 13.5, weight: 700, align: 'center' });
            if (g.dims) {
              var n = g.dims.length, col = Math.min(96, (s.w - 24) / n), x0 = (s.w - n * col) / 2;
              VZ.text(ctx, '(', x0 - 2, 56, { size: 34, mono: true, color: g.color, align: 'center' });
              VZ.text(ctx, ')', x0 + n * col + 2, 56, { size: 34, mono: true, color: g.color, align: 'center' });
              g.dims.forEach(function (d, j) {
                var cx = x0 + (j + 0.5) * col;
                VZ.text(ctx, d[0], cx, 58, { size: 30, mono: true, weight: 700, align: 'center', color: g.color });
                VZ.text(ctx, d[1], cx, 87, { size: 12.5, align: 'center', color: C.dim });
              });
            } else VZ.text(ctx, 'one number', s.w / 2, 66, { size: 28, mono: true, weight: 700, align: 'center', color: C.rose });
            VZ.text(ctx, g.note, s.w / 2, 117, { size: 12, align: 'center', color: C.ink });
            for (i = 0; i < 6; i++) {
              var on = i === k, x = 4 + i * bw;
              VZ.rrect(ctx, x + 2, 142, bw - 4, 28, 6, { fill: on ? VZ.mix(C.panel, STAGES[i].color, 0.35) : C.panel, stroke: on ? STAGES[i].color : null, width: 2 });
              VZ.text(ctx, STAGES[i].tag, x + bw / 2, 156.5, { size: 11.5, align: 'center', weight: on ? 700 : 500, color: on ? C.ink : C.dim });
            }
          } });
      }
    },

    'w21-3': {
      week: 'w21', hash: 'train', short: 'Training loop', title: 'The training loop',
      points: [
        'Five moves: <b>draw</b> a batch, <b>compute</b> the loss, <b>clear</b> the old gradients, <b>go backward</b>, <b>take</b> an AdamW step.',
        'Train on <b>random windows</b>. Every 50 steps, measure on <b>fixed windows</b>.',
        'Measure on the <span class="k k-x">training text</span> and the <span class="k k-t">validation text</span>, with <b>gradients off</b>.'
      ],
      caption: 'The recorded run of the lesson notebook. Move the step and read both losses.',
      fig: function (el) {
        VZ.stage(el, { height: 206, testWidths: W, state: { step: 500 },
          controls: [{ type: 'slider', key: 'step', label: 'Step', min: 0, max: 700, step: 50, value: 500, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var k = VZ.clamp(Math.round(st.step / 50), 0, HIST.length - 1), r = HIST[k];
            var P = VZ.plot(ctx, { x: 2, y: 2, w: s.w - 4, h: 154 }, { xmin: 0, xmax: 700, ymin: 0, ymax: 3.5, xticks: [0, 350, 700], yticks: [0, 1, 2, 3] });
            var xs = HIST.map(function (h) { return h[0]; });
            VZ.curve(ctx, P, xs, HIST.map(function (h) { return h[1]; }), { color: C.blue });
            VZ.curve(ctx, P, xs, HIST.map(function (h) { return h[2]; }), { color: C.teal });
            VZ.line(ctx, P.X(r[0]), P.y, P.X(r[0]), P.y + P.h, { color: C.dim, width: 1, dash: [3, 3] });
            VZ.circle(ctx, P.X(r[0]), P.Y(r[2]), 5, { fill: C.teal });
            VZ.circle(ctx, P.X(r[0]), P.Y(r[1]), 4, { fill: C.blue });
            [['training', r[1], C.blue], ['validation', r[2], C.teal]].forEach(function (g, j) {
              var x = 14 + j * (s.w - 14) / 2;
              VZ.text(ctx, g[0], x, 171, { size: 12.5, weight: 700, color: g[2] });
              VZ.text(ctx, VZ.fmt(g[1], 3), x, 192, { size: 17, mono: true, weight: 700, color: g[2] });
            });
          } });
      }
    },

    'w21-5': {
      week: 'w21', hash: 'generate', short: 'Generation loop', title: 'Generating text',
      points: [
        '<b>Crop</b> to the <span class="k k-x">context</span>, the last <code>block_size</code> tokens. <b>Predict</b> at the last position only.',
        '<b>Sample</b> one token from the <span class="k k-o">probabilities</span>. <b>Append</b> it, and start again.',
        '<b>Without the crop</b>, the position table runs out of rows. The loop stops with an <span class="k k-e">error</span>.'
      ],
      caption: 'Block size 16. A small model of counts stands in for the transformer, as in the simulator.',
      fig: function (el) {
        /* the first round of the lesson's simulator: the same text, the same model of counts, the same seed */
        var PROMPT = 'a rope on the ';
        var TOP = [['b', 0.109], ['c', 0.087], ['l', 0.087], ['s', 0.087], ['t', 0.087], ['w', 0.087]];
        var MOVES = ['crop', 'predict', 'sample', 'append'];
        VZ.stage(el, { height: 206, testWidths: W, state: { i: 3 },
          controls: [{ type: 'slider', key: 'i', label: 'Move', min: 1, max: 4, step: 1, value: 3, fmt: function (v) { var k = Math.round(v); return k + ' ' + MOVES[k - 1]; } }],
          draw: function (ctx, s, st) {
            var m = MOVES[Math.round(st.i) - 1], cw = Math.min(20, (s.w - 16) / 16), x0 = (s.w - 16 * cw) / 2, i;
            var text = m === 'append' ? PROMPT + 'b' : PROMPT;
            for (i = 0; i < 16; i++) {
              var fresh = m === 'append' && i === PROMPT.length;
              cell(ctx, i < text.length ? text.charAt(i) : null, x0 + i * cw, 28, cw, 26, i < text.length ? (fresh ? C.green : C.blue) : null, fresh ? 0.8 : 0.45);
            }
            VZ.text(ctx, 'the frame: the last 16 characters', s.w / 2, 12, { size: 12, color: C.dim, align: 'center' });
            VZ.rrect(ctx, x0 - 2, 25, 16 * cw + 4, 32, 6, { stroke: C.ink, width: 2 });
            var lx = x0 + 13.5 * cw;
            if (m === 'crop') {
              VZ.text(ctx, 'Now 14 characters: all of them fit.', s.w / 2, 80, { size: 12.5, align: 'center' });
              VZ.line(ctx, 14, 102, s.w - 14, 102, { color: C.grid, width: 1 });
              VZ.text(ctx, 'Later in this run: 17 characters.', s.w / 2, 122, { size: 12.5, align: 'center' });
              var long = 'a rope on the bay', w2 = Math.min(18, (s.w - 16) / 17), x2 = (s.w - 17 * w2) / 2;
              for (i = 0; i < 17; i++) cell(ctx, long.charAt(i), x2 + i * w2, 140, w2, 26, i === 0 ? null : i < PROMPT.length ? C.blue : C.green, 0.45);
              VZ.rrect(ctx, x2 + w2 - 1, 137, 16 * w2 + 2, 32, 6, { stroke: C.ink, width: 2 });
              VZ.text(ctx, '↑ cropped: the model cannot read it', x2 + w2 / 2 - 4, 188, { size: 11.5, color: C.dim });
              return;
            }
            if (m === 'append') {
              VZ.arrow(ctx, x0 + 14.5 * cw, 92, x0 + 14.5 * cw, 62, { color: C.green, width: 2, head: 7 });
              VZ.text(ctx, '“b” is added to the text.', s.w / 2, 120, { size: 13.5, weight: 700, align: 'center', color: C.green });
              VZ.text(ctx, '14 characters → 15', s.w / 2, 146, { size: 12.5, align: 'center' });
              VZ.text(ctx, 'Then crop again.', s.w / 2, 172, { size: 12.5, align: 'center', color: C.dim });
              return;
            }
            VZ.arrow(ctx, lx, 58, lx, 76, { color: C.green, width: 2, head: 7 });
            VZ.text(ctx, m === 'predict' ? 'probabilities at the last position only' : 'one character is drawn by chance', s.w / 2, 87, { size: 12.5, align: 'center', weight: 700, color: C.green });
            var bw = (s.w - 24) / 6, base = 172;
            TOP.forEach(function (q, j) {
              var h = q[1] * 500, x = 12 + j * bw, hot = m === 'sample' && j === 0, off = m === 'sample' && j > 0;
              VZ.rrect(ctx, x + bw * 0.2, base - h, bw * 0.6, h, 3, { fill: off ? VZ.alpha(C.green, 0.3) : C.green });
              if (hot) VZ.rrect(ctx, x + 3, base - h - 20, bw - 6, h + 42, 6, { stroke: C.ink, width: 2 });
              VZ.text(ctx, VZ.fmt(q[1], 2), x + bw / 2, base - h - 9, { size: 11.5, mono: true, align: 'center', color: off ? C.dim : C.ink });
              VZ.text(ctx, q[0], x + bw / 2, base + 12, { size: 14, mono: true, weight: 700, align: 'center', color: off ? C.dim : C.ink });
            });
            VZ.text(ctx, m === 'predict' ? 'the 6 most likely of 16 characters' : 'drawn: “b”', s.w / 2, 199, { size: 12, align: 'center', color: m === 'predict' ? C.dim : C.green });
          } });
      }
    }
  };
})());
