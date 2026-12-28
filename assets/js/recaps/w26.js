/* Recaps of Week 26: Model families and the modern architecture.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w26-1'  encoder-only models and masked LM
     'w26-2'  encoder-decoder models
     'w26-3'  the GPT lineage
     'w26-4'  RMSNorm, SwiGLU, RoPE and GQA
     'w26-5'  mixture-of-experts
   Entry: { week: 'w26', hash: section id in lessons/w26-model-families.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function commas(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }

  return {
    'w26-1': {
      week: 'w26', hash: 'mlm', short: 'Masked LM', title: 'Encoder-only models and masked LM',
      points: [
        'In an <b>encoder-only</b> model every word looks at <b>every word</b>, on both sides. It reads a finished text.',
        'It practices by <b>masked language modeling</b>: about <b>15 percent</b> of the tokens are chosen. The loss counts only these.',
        'It gets good at <b>reading</b>, such as labels and search. <b>Writing</b> is hard for it.'
      ],
      caption: 'The word “river” is hidden. Guess it from the word before it, and then from both sides.',
      fig: function (el) {
        /* the lesson's 24 sentences: the guesses are plain counts */
        var CORPUS = ['the river bank was flooded', 'the river bank was steep', 'the city bank was closed', 'the river bank was green', 'the old bank was closed', 'the river was cold', 'the river was high after the long storm', 'the boat was old', 'the storm was long', 'the field was flooded after the storm', 'the road was flooded after the long rain', 'the house was flooded after the big storm', 'after the long winter the river was high', 'after the long storm the road was closed', 'after the rain the field was green', 'the city was dark after the big storm', 'the old house was dark', 'the cellar was flooded after the rain', 'the long road was closed after the storm', 'the river bank was closed after the long storm', 'they slept after the long walk', 'she read after the long day', 'the shop was closed after the long night', 'the road was dry before the long summer'].map(function (x) { return ['^'].concat(x.split(' '), ['$']); });
        function rows(after) {
          var c = {}, n = 0;
          CORPUS.forEach(function (w) { for (var k = 1; k < w.length - 1; k++) if (w[k - 1] === 'the' && (after == null || w[k + 1] === after)) { c[w[k]] = (c[w[k]] || 0) + 1; n++; } });
          var L = Object.keys(c).map(function (k) { return [k, c[k]]; }).sort(function (p, q) { return q[1] - p[1] || (p[0] < q[0] ? -1 : 1); });
          var top = L.slice(0, 4), rest = n - VZ.sum(top.map(function (e) { return e[1]; }));
          if (rest > 0) top.push(['others', rest, true]);
          return { n: n, list: top };
        }
        var ONE = rows(null), BOTH = rows('bank');
        VZ.stage(el, { height: 214, testWidths: W, state: { use: 'one' },
          controls: [{ type: 'seg', key: 'use', label: 'Use', options: [['one', 'the word before'], ['both', 'both sides']], value: 'one' }],
          draw: function (ctx, s, st) {
            var both = st.use === 'both', g = both ? BOTH : ONE, c = both ? C.blue : C.green, T = ['the', 'river', 'bank', 'was', 'flooded'], cw = (s.w - 8) / 5;
            T.forEach(function (w, i) {
              var x = 4 + i * cw, hid = i === 1, seen = i === 0 || both && i === 2;
              VZ.rrect(ctx, x + 2, 4, cw - 4, 28, 6, { fill: hid ? VZ.mix(C.panel, C.rose, 0.55) : C.panel, stroke: seen ? c : null, width: 2 });
              VZ.text(ctx, hid ? '?' : w, x + cw / 2, 18.5, { size: 12.5, mono: true, weight: 600, align: 'center' });
            });
            VZ.text(ctx, both ? 'using both sides: “the … bank”' : 'using the word before it: “the”', 6, 50, { size: 12.5, weight: 650, color: c });
            VZ.text(ctx, g.n + ' places in the 24 sentences', 6, 70, { size: 12, color: C.dim });
            var lw = 64, vw = 44, bw = s.w - lw - vw - 8;
            g.list.forEach(function (e, q) {
              var y = 82 + q * 26, me = e[0] === 'river', share = e[1] / g.n;
              VZ.text(ctx, e[0], lw - 8, y + 8.5, { size: 12.5, mono: !e[2], align: 'right', color: me ? C.ink : C.dim, weight: me ? 700 : 500 });
              VZ.rrect(ctx, lw, y, bw, 17, 4, { fill: C.panel });
              VZ.rrect(ctx, lw, y, Math.max(2, bw * share), 17, 4, { fill: me ? c : VZ.alpha(e[2] ? C.dim : c, 0.4) });
              VZ.text(ctx, VZ.fmt(share, 2), s.w - 6, y + 8.5, { size: 12.5, mono: true, align: 'right', color: me ? C.ink : C.dim, weight: me ? 700 : 500 });
            });
          } });
      }
    },

    'w26-4': {
      week: 'w26', hash: 'gqa', short: 'Modern block', title: 'RMSNorm, SwiGLU, RoPE and GQA',
      points: [
        '<b>RMSNorm</b> only divides by the root mean square. <b>SwiGLU</b> has a gate for each number of the feed-forward part.',
        '<b>Rotary embeddings</b> (RoPE) turn each query and each key by an angle that depends on the position.',
        '<b>Grouped-query attention</b> (GQA): several query heads share one key head and one value head. The KV cache shrinks.'
      ],
      caption: 'Choose the number of groups and watch the memory of one conversation of 32,768 tokens.',
      fig: function (el) {
        /* the lesson's product: 2 × 32 layers × groups × 128 × tokens × 2 bytes; the weights take 14 GB */
        function cache(G) { return 2 * 32 * G * 128 * 32768 * 2 / 1e9; }
        function gb(v) { return VZ.fmt(v, v < 1 ? 2 : 1) + ' GB'; }
        VZ.stage(el, { height: 216, testWidths: W, state: { G: 8 },
          controls: [{ type: 'seg', key: 'G', label: 'Groups', options: [[32, '32'], [16, '16'], [8, '8'], [4, '4'], [1, '1']], value: 8 }],
          draw: function (ctx, s, st) {
            var G = +st.G, x0 = 6, w = s.w - 12, pitch = w / 32, per = 32 / G, i;
            VZ.text(ctx, '32 query heads', x0, 11, { size: 12.5, weight: 650, color: C.blue });
            for (i = 0; i < 32; i++) {
              var hx = x0 + (i + 0.5) * pitch, bx = x0 + (Math.floor(i / per) + 0.5) * per * pitch;
              VZ.line(ctx, hx, 36, bx, 58, { color: C.blue, width: 1.25, alpha: 0.75 });
              VZ.rrect(ctx, hx - pitch / 2 + 1, 22, pitch - 2, 15, 2, { fill: C.blue });
              VZ.rrect(ctx, bx - pitch / 2 + 1, 58, pitch - 2, 20, 2, { fill: C.amber });
            }
            VZ.text(ctx, G + (G === 1 ? ' group' : ' groups') + ' of keys and values', x0, 93, { size: 12.5, weight: 650, color: C.amber });
            [['cache of one conversation', cache(G), C.amber], ['weights of the model', 14, C.dim]].forEach(function (r, j) {
              var y = 120 + j * 50;
              VZ.text(ctx, r[0], x0, y, { size: 13, weight: 650, color: r[2] });
              VZ.text(ctx, gb(r[1]), x0 + w, y, { size: 13.5, mono: true, weight: 700, color: r[2], align: 'right' });
              VZ.rrect(ctx, x0, y + 12, w, 17, 4, { fill: C.panel });
              VZ.rrect(ctx, x0, y + 12, Math.max(2, w * r[1] / 18.5), 17, 4, { fill: r[2] });
            });
          } });
      }
    }
  };
})());
