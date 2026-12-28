/* Recaps of Week 14: Embeddings.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w14-1'  one-hot vs dense vectors
     'w14-2'  the embedding table as lookup
     'w14-3'  skip-gram and negative sampling
     'w14-4'  cosine similarity and analogies
     'w14-5'  what embedding space encodes
   Entry: { week: 'w14', hash: section id in lessons/w14-embeddings.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign; whole numbers without a decimal point */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function short(v) { var r = Math.round(v * 10) / 10; return nd(r, r === Math.round(r) ? 0 : 1); }

  return {
    'w14-2': {
      week: 'w14', hash: 'lookup', short: 'Embedding lookup', title: 'The embedding table is a lookup',
      points: [
        'The <b>embedding table</b> E has one row for each token. Training changes its <span class="k k-w">numbers</span>.',
        'To embed <span class="k k-x">token number</span> i, <b>take row i</b>.',
        'Multiplying the one-hot vector by the table gives the same row: \\(\\kx{\\text{one-hot}(i)}\\, \\kw{E} = \\kw{E}[\\kx{i}]\\)'
      ],
      caption: 'Choose a token and see its row copied out.',
      fig: function (el) {
        /* the table of the lesson: same seed, same order */
        var toks = ['cat', 'dog', 'bread', 'rice', 'car', 'bus'], r = VZ.rng(5);
        var E = toks.map(function () { return VZ.range(4).map(function () { return Math.round(r.normal() * 9) / 10; }); });
        VZ.stage(el, { height: 212, testWidths: W, state: { tok: 2 },
          controls: [{ type: 'slider', key: 'tok', label: 'Token', min: 0, max: 5, step: 1, value: 2, fmt: function (v) { return toks[Math.round(v)]; } }],
          draw: function (ctx, s, st) {
            var i = Math.round(st.tok), lab = 68, cw = Math.min(52, (s.w - lab - 12) / 4), ch = 22, x0 = Math.round((s.w - lab - 4 * cw) / 2) + lab, y0 = 22;
            function row(vals, y, h) {
              vals.forEach(function (v, c) {
                var fill = VZ.mix(C.panel, C.amber, 0.08 + 0.42 * Math.min(1, Math.abs(v) / 1.7));
                VZ.rrect(ctx, x0 + c * cw + 1, y + 1, cw - 2, h - 2, 4, { fill: fill });
                VZ.text(ctx, nd(v, 1), x0 + c * cw + cw / 2, y + h / 2 + 0.5, { size: 12.5, mono: true, align: 'center', color: VZ.on(fill) });
              });
            }
            VZ.text(ctx, 'table E: 6 rows × 4 columns', x0 + 2 * cw, 10, { size: 12, weight: 700, color: C.amber, align: 'center' });
            toks.forEach(function (t, j) {
              var y = y0 + j * ch;
              VZ.text(ctx, j + ' ' + t, x0 - lab + 4, y + ch / 2, { size: 12.5, mono: true, weight: j === i ? 700 : 500, color: j === i ? C.blue : C.dim });
              row(E[j], y, ch);
            });
            VZ.rrect(ctx, x0, y0 + i * ch, cw * 4, ch, 5, { stroke: C.ink, width: 2 });
            VZ.text(ctx, 'the vector of “' + toks[i] + '”, row ' + i, x0 + 2 * cw, 169, { size: 12.5, weight: 700, align: 'center' });
            row(E[i], 181, 28);
            VZ.rrect(ctx, x0, 181, cw * 4, 28, 5, { stroke: C.ink, width: 2 });
          } });
      }
    },

    'w14-4': {
      week: 'w14', hash: 'cosine', short: 'Cosine similarity', title: 'Cosine similarity',
      points: [
        '<span class="k k-o">Cosine similarity</span> divides the lengths out and <b>keeps only the direction</b>.',
        '\\(\\ko{\\cos(a, b)} = \\dfrac{a \\cdot b}{\\lVert a \\rVert \\, \\lVert b \\rVert}\\)',
        '<b>1</b> means the same direction, <b>0</b> a right angle, and <b>−1</b> opposite directions.'
      ],
      caption: 'Make b longer, then turn it. Watch the cosine.',
      fig: function (el) {
        VZ.stage(el, { height: 210, testWidths: W, state: { f: 1, t: 0 },
          controls: [{ type: 'slider', key: 'f', label: 'Length of b', min: 1, max: 2, step: 0.1, value: 1, fmt: function (v) { return '× ' + nd(v, 1); } },
                     { type: 'slider', key: 't', label: 'Turn b', min: 0, max: 1, step: 0.05, value: 0, fmt: function (v) { return v <= 0 ? 'not turned' : v >= 1 ? 'right angle' : 'turning'; } }],
          draw: function (ctx, s, st) {
            /* a = (3, 4). b starts at (4, 3) and turns until it stands at a right angle to a: (4, −3) */
            var aA = Math.atan2(4, 3), from = aA - Math.atan2(3, 4), ang = from + st.t * (Math.PI / 2 - from);
            var lb = 5 * st.f, b = [lb * Math.cos(aA - ang), lb * Math.sin(aA - ang)], cos = Math.cos(ang), dot = 3 * b[0] + 4 * b[1];
            var u = 13, ox = 18, oy = 92;
            function X(v) { return ox + v * u; }
            function Y(v) { return oy - v * u; }
            VZ.line(ctx, ox, oy, X(8.6), oy, { color: C.axis, width: 1 });
            VZ.line(ctx, ox, Y(6.5), ox, Y(-6.3), { color: C.axis, width: 1 });
            VZ.arrow(ctx, ox, oy, X(3), Y(4), { color: C.blue, width: 3, head: 10 });
            VZ.arrow(ctx, ox, oy, X(b[0]), Y(b[1]), { color: C.ink, width: 3, head: 10 });
            VZ.text(ctx, 'a', X(3), Y(4) - 11, { size: 13, weight: 700, color: C.blue, align: 'center' });
            VZ.text(ctx, 'b', X(b[0]) + 9, Y(b[1]), { size: 13, weight: 700 });
            var tx = 160;
            VZ.text(ctx, 'a = (3, 4)', tx, 22, { size: 13, mono: true, weight: 700, color: C.blue });
            VZ.text(ctx, 'b = (' + short(b[0]) + ', ' + short(b[1]) + ')', tx, 44, { size: 13, mono: true, weight: 700 });
            [['dot product', short(dot)], ['length of a', '5'], ['length of b', short(lb)]].forEach(function (r, i) {
              VZ.text(ctx, r[0], tx, 84 + i * 26, { size: 12, color: C.dim });
              VZ.text(ctx, r[1], tx + 84, 84 + i * 26, { size: 13.5, mono: true, weight: 700 });
            });
            VZ.text(ctx, 'cosine = ' + short(dot) + ' ÷ (5 × ' + short(lb) + ') = ' + nd(cos, 2), s.w / 2, 196, { size: 13, mono: true, weight: 700, color: C.green, align: 'center' });
          } });
      }
    },

    'w14-5': {
      week: 'w14', hash: 'llm', short: 'What vectors record', title: 'What the embedding space records',
      points: [
        'An embedding space records how tokens are <b>used</b> in the training text. That is not the same as what they mean.',
        '<b>Opposites are close:</b> “hot” and “cold” fit into the same sentences. <b>Frequency leaves a mark</b> too: very common and very rare tokens often sit apart.',
        '<b>Single coordinates rarely mean anything.</b> Directions carry the information.'
      ],
      caption: 'Two arrows nearly agree, although their words mean opposite things.',
      fig: function (el) {
        VZ.stage(el, { height: 170, testWidths: W,
          draw: function (ctx, s) {
            /* the three arrows and their names must fit a panel of 300 px: the sideways reach shrinks a little there */
            var k = Math.min(1, (s.w - 112) / 192), left = 86 * k + 46, right = 106 * k + 50, ox = Math.round((s.w - left - right) / 2 + left), oy = 112;
            function arrow(dx, dy, word, lx, ly, square) {
              var x = ox + dx * k, y = oy + dy;
              VZ.arrow(ctx, ox, oy, x, y, { color: C.ink, width: 3, head: 10 });
              if (square) VZ.rrect(ctx, x - 5, y - 5, 10, 10, 2, { fill: C.ink });
              else VZ.circle(ctx, x, y, 5.5, { fill: C.ink });
              VZ.text(ctx, word, x + lx, y + ly, { size: 14, weight: 700, align: lx < 0 ? 'right' : 'left' });
            }
            arrow(84, -82, 'hot', 12, -4);
            arrow(106, -56, 'cold', 12, 4);
            arrow(-86, -30, 'bus', -12, 0, true);
            VZ.circle(ctx, ox, oy, 3.5, { fill: C.dim });
            VZ.text(ctx, 'close in use, opposite in meaning', s.w / 2, 148, { size: 13, weight: 700, align: 'center' });
          } });
      }
    }
  };
})());
