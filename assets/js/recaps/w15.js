/* Recaps of Week 15: A neural language model.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w15-1'  context windows
     'w15-2'  embedding + MLP architecture
     'w15-3'  mini-batches and splits
     'w15-4'  learning-rate search
     'w15-5'  sampling from the model
   Entry: { week: 'w15', hash: section id in lessons/w15-neural-lm.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign */
  function nd(v) { var t = VZ.fmt(Math.abs(v), 2); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* one symbol on a tile in a role colour (col null: a plain tile) */
  function tile(ctx, ch, x, y, w, h, col) {
    var fill = col ? VZ.mix(C.panel, col, 0.55) : C.panel;
    VZ.rrect(ctx, x + 1.5, y, w - 3, h, Math.min(6, w / 4), { fill: fill });
    VZ.text(ctx, ch, x + w / 2, y + h / 2 + 0.5, { size: Math.min(17, w * 0.62), mono: true, weight: 700, align: 'center', color: col ? VZ.on(fill) : C.dim });
  }
  /* a row of numbers in tinted cells */
  function cells(ctx, V, x, y, cw, ch, col) {
    V.forEach(function (v, i) {
      var fill = VZ.mix(C.panel, col, 0.1 + 0.42 * Math.min(1, Math.abs(v) / 2));
      VZ.rrect(ctx, x + i * cw + 1.5, y, cw - 3, ch, 5, { fill: fill });
      VZ.text(ctx, nd(v), x + (i + 0.5) * cw, y + ch / 2 + 0.5, { size: 12, mono: true, weight: 600, align: 'center', color: VZ.on(fill) });
    });
  }

  return {
    'w15-1': {
      week: 'w15', hash: 'window', short: 'Context window', title: 'Context windows',
      points: [
        'The <span class="k k-x">context window</span> is what the model may read: the last n letters. The number n is the <b>context size</b>.',
        'The <span class="k k-t">target</span> is the letter that comes next. <b>Each place of the window gives one example.</b>',
        'At the start, <b>dots</b> fill the empty places. The last dot is a target too: the model must learn where names end.'
      ],
      caption: 'Move the window over “wrenton”, with a context of 3 letters.',
      fig: function (el) {
        var FULL = '...wrenton.'.split('');
        VZ.stage(el, { height: 148, testWidths: W, state: { pos: 1 },
          controls: [{ type: 'slider', key: 'pos', label: 'Position', min: 1, max: 8, step: 1, value: 1, fmt: function (v) { return Math.round(v) + ' of 8'; } }],
          draw: function (ctx, s, st) {
            var k = Math.round(st.pos) - 1, cw = Math.min(34, (s.w - 14) / FULL.length), x0 = (s.w - cw * FULL.length) / 2, y = 28, h = 36;
            FULL.forEach(function (c, i) { tile(ctx, c, x0 + i * cw, y, cw, h, i >= k && i < k + 3 ? C.blue : i === k + 3 ? C.teal : null); });
            VZ.rrect(ctx, x0 + k * cw - 1, y - 4, cw * 3 + 2, h + 8, 9, { stroke: C.blue, width: 2.5 });
            VZ.rrect(ctx, x0 + (k + 3) * cw, y - 4, cw, h + 8, 9, { stroke: C.teal, width: 2.5 });
            VZ.text(ctx, 'context', VZ.clamp(x0 + (k + 1.5) * cw, 30, s.w - 30), 13, { size: 12.5, weight: 700, color: C.blue, align: 'center' });
            VZ.text(ctx, 'target', VZ.clamp(x0 + (k + 3.5) * cw, 26, s.w - 26), y + h + 18, { size: 12.5, weight: 700, color: C.teal, align: 'center' });
            var ctxt = FULL.slice(k, k + 3).join(''), t = FULL[k + 3], end = t === '.';
            VZ.text(ctx, 'one example:', s.w / 2 - 66, 120, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, ctxt, s.w / 2 + 6, 120, { size: 18, mono: true, weight: 700, color: C.blue, align: 'center' });
            VZ.text(ctx, '→', s.w / 2 + 40, 120, { size: 15, color: C.dim, align: 'center' });
            VZ.text(ctx, t, s.w / 2 + 62, 120, { size: 18, mono: true, weight: 700, color: C.teal, align: 'center' });
            if (end) VZ.text(ctx, 'the end', s.w / 2 + 74, 120, { size: 11.5, color: C.dim });
          } });
      }
    },

    'w15-2': {
      week: 'w15', hash: 'model', short: 'Lookup, join, score', title: 'Embedding and MLP',
      points: [
        '<b>Look up</b> the row of each letter in one <span class="k k-w">table</span>. <b>Join</b> the rows end to end, oldest first, so the order is kept.',
        'A <b>hidden layer</b> combines the letters: <span class="k k-w">weights</span>, a <span class="k k-b">bias</span>, then tanh.',
        'A second layer gives one score (a <b>logit</b>) for each symbol. Softmax turns the scores into <span class="k k-o">probabilities</span>.'
      ],
      caption: 'Follow the context “for” through the four stages of a very small network.',
      fig: function (el) {
        var CH = ['f', 'o', 'r'], ROWS = [[1.86, -0.28], [-1.79, 0.88], [-0.23, 0.33]], X = [].concat.apply([], ROWS);
        var H = [1.00, -0.48, 0.98, -0.23, -0.60, 0.55], NEXT = [['d', 0.52], ['l', 0.13], ['t', 0.08], ['n', 0.07]];
        var NAME = ['look up', 'join', 'hidden layer', 'probabilities'];
        VZ.stage(el, { height: 180, testWidths: W, state: { k: 1 },
          controls: [{ type: 'slider', key: 'k', label: 'Stage', min: 1, max: 4, step: 1, value: 1, fmt: function (v) { return Math.round(v) + ' of 4'; } }],
          draw: function (ctx, s, st) {
            var k = Math.round(st.k), cw = Math.min(56, (s.w - 16) / 6), x0 = (s.w - 6 * cw) / 2, mid = s.w / 2;
            VZ.text(ctx, k + '. ' + NAME[k - 1], mid, 13, { size: 13.5, weight: 700, align: 'center' });
            if (k === 1) {
              CH.forEach(function (c, i) {
                var y = 34 + i * 40;
                tile(ctx, c, mid - 118, y, 34, 30, C.blue);
                VZ.arrow(ctx, mid - 76, y + 15, mid - 32, y + 15, { color: C.dim, head: 7 });
                cells(ctx, ROWS[i], mid - 22, y, 68, 30, C.amber);
              });
              VZ.text(ctx, 'each letter takes its row of the table', mid, 165, { size: 12, color: C.dim, align: 'center' });
            } else if (k === 2) {
              CH.forEach(function (c, i) {
                var x = x0 + i * 2 * cw;
                tile(ctx, c, x + cw - 16, 36, 32, 30, C.blue);
                VZ.arrow(ctx, x + cw, 70, x + cw, 86, { color: C.dim, head: 6 });
                VZ.line(ctx, x + 3, 128, x + 2 * cw - 3, 128, { color: C.amber, width: 2 });
              });
              cells(ctx, X, x0, 90, cw, 32, C.amber);
              VZ.text(ctx, 'oldest', x0 + 2, 142, { size: 11.5, color: C.dim });
              VZ.text(ctx, 'newest', x0 + 6 * cw - 2, 142, { size: 11.5, color: C.dim, align: 'right' });
              VZ.text(ctx, 'three rows of 2 become 6 numbers', mid, 165, { size: 12, color: C.dim, align: 'center' });
            } else if (k === 3) {
              cells(ctx, X, x0, 30, cw, 28, C.amber);
              VZ.arrow(ctx, mid - 88, 64, mid - 88, 108, { color: C.dim, head: 7 });
              VZ.text(ctx, 'weights', mid - 74, 77, { size: 12.5, weight: 700, color: C.amber });
              VZ.text(ctx, 'bias', mid - 8, 77, { size: 12.5, weight: 700, color: C.violet });
              VZ.text(ctx, 'tanh', mid + 34, 77, { size: 12.5, weight: 700 });
              VZ.text(ctx, 'every unit reads all 6', mid - 74, 96, { size: 11.5, color: C.dim });
              cells(ctx, H, x0, 114, cw, 32, C.ink);
              VZ.text(ctx, 'six hidden units', mid, 165, { size: 12, color: C.dim, align: 'center' });
            } else {
              var bx = 46, bw = s.w - bx - 54;
              NEXT.forEach(function (q, i) {
                var y = 43 + i * 29, len = q[1] / 0.6 * bw;
                VZ.text(ctx, q[0], 24, y, { size: 16, mono: true, weight: 700, align: 'center' });
                VZ.rrect(ctx, bx, y - 9, len, 18, 4, { fill: C.green });
                VZ.text(ctx, nd(q[1]), bx + len + 7, y, { size: 12.5, mono: true, weight: 700, color: C.green });
              });
              VZ.text(ctx, 'the 4 most likely of 27 symbols', mid, 165, { size: 12, color: C.dim, align: 'center' });
            }
          } });
      }
    },

    'w15-3': {
      week: 'w15', hash: 'training', short: 'Batches and splits', title: 'Batches and splits',
      points: [
        'A step uses a <b>mini-batch</b>, a small random set of examples. It is noisy, but quick.',
        '<span class="k k-x">Training</span> names give gradients. <span class="k k-t">Validation</span> names choose settings. <b>Test</b> names are used once.',
        '<b>Split by name</b>, not by example, or the model is tested on something nearly seen.'
      ],
      caption: 'Press the button: each mini-batch is a new random set from the training part only.',
      fig: function (el) {
        var rnd = VZ.rng(15);
        function draw32() {
          var all = VZ.range(128), on = {}, i;
          for (i = 0; i < 32; i++) on[all.splice(Math.floor(rnd() * all.length), 1)[0]] = true;
          return on;
        }
        VZ.stage(el, { height: 196, testWidths: W, state: { on: draw32() },
          controls: [{ type: 'button', label: 'New mini-batch', primary: true, onClick: function (st) { st.on = draw32(); } }],
          draw: function (ctx, s, st) {
            var w = s.w - 8, i;
            VZ.rrect(ctx, 4, 2, w, 114, 10, { fill: VZ.alpha(C.blue, 0.13), stroke: C.blue, width: 1.5 });
            VZ.text(ctx, 'training, about 80%', 14, 18, { size: 13, weight: 700, color: C.blue });
            VZ.text(ctx, 'gradients, and nothing else', 14, 36, { size: 12 });
            var sw = Math.min(14, (w - 20) / 32), gx = 4 + (w - 32 * sw) / 2;
            for (i = 0; i < 128; i++) VZ.rrect(ctx, gx + (i % 32) * sw + 1, 46 + Math.floor(i / 32) * 12, sw - 2, 9, 2, { fill: st.on[i] ? C.blue : VZ.alpha(C.ink, 0.16) });
            VZ.text(ctx, 'lit: one mini-batch, 32 examples', s.w / 2, 104, { size: 12, color: C.blue, weight: 700, align: 'center' });
            [['validation, about 10%', 'to choose settings', C.teal, 120], ['test, about 10%', 'once, at the end', C.dim, 158]].forEach(function (b) {
              VZ.rrect(ctx, 4, b[3], w, 36, 9, { fill: VZ.alpha(b[2], 0.13), stroke: b[2], width: 1.5 });
              VZ.text(ctx, b[0], 14, b[3] + 11, { size: 13, weight: 700, color: b[2] === C.dim ? C.ink : b[2] });
              VZ.text(ctx, b[1], 14, b[3] + 26, { size: 12 });
            });
          } });
      }
    },

    'w15-5': {
      week: 'w15', hash: 'limits', short: 'Sampling names', title: 'Sampling from the model',
      points: [
        '<b>To write a name,</b> start with dots and draw one letter with the <span class="k k-o">probabilities</span>.',
        'Slide the window and repeat until a dot (the end) is drawn. Always taking the top letter gives one name only.',
        'The model sees <b>only the last three letters</b>. Anything before them does not exist for it.'
      ],
      caption: 'Choose what the window holds and see which letters are likely next.',
      fig: function (el) {
        var NEXT = { 'for': [['d', 0.52], ['l', 0.13], ['t', 0.08], ['n', 0.07]], 'dal': [['end', 0.19], ['t', 0.14], ['d', 0.13]], '...': [['s', 0.15], ['h', 0.09], ['w', 0.08]] };
        VZ.stage(el, { height: 184, testWidths: W, state: { c: 'for' },
          controls: [{ type: 'seg', key: 'c', label: 'Window', options: [['for', 'for'], ['dal', 'dal'], ['...', '...']] }],
          draw: function (ctx, s, st) {
            var mid = s.w / 2, bx = 50, bw = s.w - bx - 54;
            st.c.split('').forEach(function (c, i) { tile(ctx, c, mid - 92 + i * 30, 8, 30, 32, C.blue); });
            VZ.rrect(ctx, mid - 93, 4, 92, 40, 9, { stroke: C.blue, width: 2.5 });
            VZ.arrow(ctx, mid + 9, 24, mid + 35, 24, { color: C.dim, head: 7 });
            VZ.text(ctx, 'next?', mid + 44, 24, { size: 14, weight: 700, color: C.green });
            NEXT[st.c].forEach(function (q, i) {
              var y = 60 + i * 28, len = q[1] / 0.6 * bw;
              VZ.text(ctx, q[0], 25, y, { size: q[0] === 'end' ? 13 : 16, mono: true, weight: 700, align: 'center' });
              VZ.rrect(ctx, bx, y - 9, len, 18, 4, { fill: C.green });
              VZ.text(ctx, nd(q[1]), bx + len + 7, y, { size: 12.5, mono: true, weight: 700, color: C.green });
            });
            VZ.text(ctx, 'only the most likely are shown', mid, 173, { size: 12, color: C.dim, align: 'center' });
          } });
      }
    }
  };
})());
