/* Recaps of Week 13: Tokenization.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w13-1'  Unicode and UTF-8 bytes
     'w13-2'  character and word tokenizers
     'w13-3'  byte-pair encoding
     'w13-4'  WordPiece and unigram
     'w13-5'  special tokens and failure cases
   Entry: { week: 'w13', hash: section id in lessons/w13-tokenization.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  function tint(col, k) { return VZ.mix(C.panel, col, k); }
  /* one box with a symbol or a token in it */
  function chip(ctx, label, x, y, w, h, fill, size) {
    VZ.rrect(ctx, x, y, w, h, 6, { fill: fill });
    VZ.text(ctx, label, x + w / 2, y + h / 2 + 0.5, { size: size || 13, mono: true, weight: 600, align: 'center', color: VZ.on(fill) });
  }

  /* byte-pair encoding on the small corpus of the lesson, with its rule: the most frequent pair wins,
     and on a tie the pair seen first wins. ST[m]: the corpus after m merges. MG[m]: merge number m + 1. */
  var CORPUS = [['rain', 4], ['train', 3], ['trained', 2], ['rained', 2], ['main', 1]];
  function train() {
    var ws = CORPUS.map(function (p) { return { s: p[0].split(''), n: p[1] }; }), ST = [], MG = [];
    function keep() {
      ST.push({ ws: ws.map(function (w) { return { s: w.s.slice(), n: w.n }; }),
        total: VZ.sum(ws.map(function (w) { return w.s.length * w.n; })) });
    }
    function merge() {
      var count = new Map(), best = null, most = 0;
      ws.forEach(function (w) {
        for (var i = 0; i + 1 < w.s.length; i++) {
          var k = w.s[i] + ' ' + w.s[i + 1];
          count.set(k, (count.get(k) || 0) + w.n);
        }
      });
      count.forEach(function (n, k) { if (n > most) { most = n; best = k; } });
      var ab = best.split(' ');
      ws.forEach(function (w) {
        var out = [];
        for (var i = 0; i < w.s.length; i++) {
          if (w.s[i] === ab[0] && w.s[i + 1] === ab[1]) { out.push(ab[0] + ab[1]); i++; } else out.push(w.s[i]);
        }
        w.s = out;
      });
      MG.push({ a: ab[0], b: ab[1], neu: ab[0] + ab[1], n: most });
    }
    keep();
    for (var m = 0; m < 5; m++) { merge(); keep(); }
    return { ST: ST, MG: MG };
  }

  return {
    'w13-3': {
      week: 'w13', hash: 'bpe', short: 'BPE merges', title: 'Byte-pair encoding',
      points: [
        '<b>Count every pair</b> of neighboring symbols, over the whole corpus.',
        'Merge the <span class="k k-w">most frequent pair</span> into one <span class="k k-o">new symbol</span>, and repeat. A tie goes to the pair seen first.',
        'The <b>ordered list of merges is the tokenizer</b>. A new word replays it.'
      ],
      caption: 'Move the slider. The number before a word is its count.',
      fig: function (el) {
        var T = train();
        VZ.stage(el, { height: 208, testWidths: W, state: { m: 1 },
          controls: [{ type: 'slider', key: 'm', label: 'Merges', min: 0, max: 5, step: 1, value: 1, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var m = Math.round(st.m), S = T.ST[m], g = m ? T.MG[m - 1] : null;
            var x0 = Math.max(50, Math.round(s.w / 2 - 80));
            S.ws.forEach(function (w, i) {
              var y = 6 + i * 29, x = x0;
              VZ.text(ctx, w.n + ' ×', x0 - 10, y + 12.5, { size: 12.5, mono: true, color: C.amber, align: 'right' });
              w.s.forEach(function (c) {
                var bw = Math.max(21, c.length * 8.5 + 12);
                chip(ctx, c, x, y, bw, 25, g && c === g.neu ? tint(C.green, 0.8) : c.length > 1 ? tint(C.green, 0.42) : tint(C.blue, 0.28));
                x += bw + 3;
              });
            });
            VZ.line(ctx, 12, 154.5, s.w - 12, 154.5, { color: C.grid, width: 1 });
            VZ.text(ctx, g ? 'merge ' + m + ': ' + g.a + ' + ' + g.b + ', count ' + g.n : 'no merge yet: letters only',
              s.w / 2, 173, { size: 13, mono: true, weight: 700, color: g ? C.amber : C.dim, align: 'center' });
            VZ.text(ctx, 'symbols in the corpus: ' + S.total, s.w / 2, 196, { size: 13, weight: 700, align: 'center' });
          } });
      }
    },

    'w13-5': {
      week: 'w13', hash: 'quirks', short: 'Special tokens', title: 'Special tokens and odd habits',
      points: [
        'A <b>special token</b> stands for no letters. It marks, for example, who is speaking or where a document ends.',
        'Encode outside text with <b>special tokens switched off</b>, or a user can fake the end of a turn.',
        'A model receives <span class="k k-t">token numbers</span>, not letters. So spelling and digits can be hard for it.'
      ],
      caption: 'Switch between a chat and one number cut two ways.',
      fig: function (el) {
        /* [label, width, special?] */
        var CHAT = [
          [['[user]', 54, 1], ['Rain', 42, 0], ['?', 24, 0], ['[end of turn]', 104, 1]],
          [['[assistant]', 90, 1], ['Take', 42, 0], ['…', 24, 0], ['[end of turn]', 104, 1]],
          [['[end of document]', 132, 1]]
        ];
        VZ.stage(el, { height: 180, testWidths: W, state: { v: 'chat' },
          controls: [{ type: 'seg', key: 'v', label: '', options: [['chat', 'A chat'], ['num', 'One number']] }],
          draw: function (ctx, s, st) {
            var pale = tint(C.green, 0.3), x0 = Math.max(8, Math.round((s.w - 275) / 2));
            if (st.v === 'chat') {
              CHAT.forEach(function (r, i) {
                var x = x0;
                r.forEach(function (c) { chip(ctx, c[0], x, 10 + i * 38, c[1], 30, c[2] ? C.teal : pale, 12); x += c[1] + 4; });
              });
              chip(ctx, '', x0, 134, 16, 14, C.teal);
              VZ.text(ctx, 'solid teal: special tokens', x0 + 24, 141, { size: 12, color: C.dim });
              chip(ctx, '', x0, 156, 16, 14, pale);
              VZ.text(ctx, 'pale green: ordinary tokens', x0 + 24, 163, { size: 12, color: C.dim });
              return;
            }
            var cw = 30, left = Math.round((s.w - 5 * cw - 8) / 2);
            [[3, 'in one place', 24], [2, 'in another', 100]].forEach(function (row) {
              var cut = row[0], y = row[2];
              VZ.text(ctx, row[1], s.w / 2, y - 12, { size: 12, color: C.dim, align: 'center' });
              [[0, cut], [cut, 5]].forEach(function (p, k) {
                var x = left + p[0] * cw + k * 8;
                VZ.rrect(ctx, x, y, (p[1] - p[0]) * cw, 36, 8, { fill: pale, stroke: C.green, width: 1.5 });
                for (var i = p[0]; i < p[1]; i++) {
                  if (i === 2) VZ.rrect(ctx, left + i * cw + k * 8 + 5, y + 6, cw - 10, 24, 5, { fill: C.bg });
                  VZ.text(ctx, String(i + 1), left + i * cw + k * 8 + cw / 2, y + 19, { size: 17, mono: true, weight: 700, align: 'center', color: i === 2 ? C.rose : VZ.on(pale) });
                }
              });
            });
            VZ.text(ctx, 'the 3 means 300 in both,', s.w / 2, 152, { size: 12.5, align: 'center' });
            VZ.text(ctx, 'but it sits in another token', s.w / 2, 169, { size: 12.5, align: 'center' });
          } });
      }
    }
  };
})());
