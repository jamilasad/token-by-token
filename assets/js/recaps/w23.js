/* Recaps of Week 23: Training data at scale.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w23-1'  corpora and web data
     'w23-2'  cleaning and deduplication
     'w23-3'  quality filters
     'w23-4'  tokenized shards and sliding windows
     'w23-5'  data loader throughput
   Entry: { week: 'w23', hash: section id in lessons/w23-pretraining-data.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
    var sha = (function () {
      var K = [], H = [], n = 2, f = function (x) { return ((x - Math.floor(x)) * 4294967296) | 0; };
      for (; K.length < 64; n++) { var prime = true; for (var d = 2; d * d <= n; d++) if (n % d === 0) { prime = false; break; } if (prime) { if (H.length < 8) H.push(f(Math.sqrt(n))); K.push(f(Math.pow(n, 1 / 3))); } }
      function rot(x, k) { return (x >>> k) | (x << (32 - k)); }
      return function (text) {
        var b = unescape(encodeURIComponent(text)).split('').map(function (c) { return c.charCodeAt(0); }), len = b.length * 8, h = H.slice(), i, j;
        b.push(128); while (b.length % 64 !== 56) b.push(0);
        for (i = 7; i >= 0; i--) b.push(i > 3 ? 0 : (len >>> (i * 8)) & 255);
        for (j = 0; j < b.length; j += 64) {
          var w = [], v = h.slice();
          for (i = 0; i < 64; i++) {
            if (i < 16) w[i] = (b[j + 4 * i] << 24) | (b[j + 4 * i + 1] << 16) | (b[j + 4 * i + 2] << 8) | b[j + 4 * i + 3];
            else { var p = w[i - 15], q = w[i - 2]; w[i] = (w[i - 16] + (rot(p, 7) ^ rot(p, 18) ^ (p >>> 3)) + w[i - 7] + (rot(q, 17) ^ rot(q, 19) ^ (q >>> 10))) | 0; }
            var t1 = (v[7] + (rot(v[4], 6) ^ rot(v[4], 11) ^ rot(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i]) | 0, t2 = ((rot(v[0], 2) ^ rot(v[0], 13) ^ rot(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]))) | 0;
            v = [(t1 + t2) | 0, v[0], v[1], v[2], (v[3] + t1) | 0, v[4], v[5], v[6]];
          }
          h = h.map(function (x, k) { return (x + v[k]) | 0; });
        }
        return h.map(function (x) { return ('0000000' + (x >>> 0).toString(16)).slice(-8); }).join('');
      };
    })();

  return {
    'w23-2': {
      week: 'w23', hash: 'dedup', short: 'Remove copies', title: 'Cleaning and deduplication',
      points: [
        'A hash function turns a text into one number, its <b>fingerprint</b>. If the number is already in the set, <b>drop</b> the document.',
        '<b>Clean first, then hash.</b> A menu or a footer changes the number, so the copy hides.',
        'Near copies share most phrases: <b>Jaccard similarity</b>. Remove copies first, and <b>split</b> into training and validation second.'
      ],
      caption: 'The bread page comes again with a menu round it. Hash it with and without cleaning.',
      fig: function (el) {
        /* the lesson's two pages; the fingerprint is SHA-256 of the text in small letters with single spaces */
        var BREAD = 'Bread rises because the yeast eats sugar in the dough and gives off gas, and the gas is trapped in small bubbles.';
        function print8(t) { return sha(t.toLowerCase().split(/\s+/).filter(Boolean).join(' ')).slice(0, 8); }
        var SEEN = print8(BREAD), CLEAN = SEEN, RAW = print8('Home | Menu | ' + BREAD + ' | All rights reserved');
        VZ.stage(el, { height: 220, testWidths: W, state: { run: 'ok' },
          controls: [{ type: 'seg', key: 'run', label: 'Hash', options: [['ok', 'cleaned page'], ['raw', 'raw page']], value: 'ok' }],
          draw: function (ctx, s, st) {
            var ok = st.run === 'ok', h = ok ? CLEAN : RAW, dup = h === SEEN, cx = s.w / 2, col = dup ? C.green : C.rose;
            VZ.text(ctx, 'in the set (bread page):', 8, 15, { size: 12.5, color: C.dim });
            VZ.text(ctx, SEEN, s.w - 8, 15, { size: 13.5, mono: true, weight: 700, color: C.amber, align: 'right' });
            VZ.rrect(ctx, 6, 30, s.w - 12, 96, 8, { fill: C.panel, stroke: C.axis, width: 1 });
            [['Home | Menu', 46, true], ['Bread rises because the yeast', 68], ['eats sugar in the dough …', 87], ['All rights reserved', 110, true]].forEach(function (l) {
              var off = ok && l[2], w = VZ.text(ctx, l[0], 18, l[1], { size: 12.5, color: off ? C.faint : C.ink });
              if (off) { VZ.line(ctx, 16, l[1], 20 + w, l[1], { color: C.rose, width: 1.75 }); VZ.text(ctx, 'struck out', s.w - 16, l[1], { size: 12, color: C.rose, align: 'right' }); }
            });
            VZ.text(ctx, 'its number:', 8, 148, { size: 13, color: C.dim });
            VZ.text(ctx, h, s.w - 8, 148, { size: 15, mono: true, weight: 700, color: col, align: 'right' });
            VZ.text(ctx, dup ? 'already in the set: dropped' : 'a new number: kept', cx, 178, { size: 13.5, weight: 700, color: col, align: 'center' });
            VZ.text(ctx, dup ? 'one bread page in the corpus' : 'the bread text is there twice', cx, 202, { size: 13, color: C.dim, align: 'center' });
          } });
      }
    },

    'w23-4': {
      week: 'w23', hash: 'shards', short: 'Token windows', title: 'Token shards and sliding windows',
      points: [
        'Turn the text into tokens <b>once</b>. Save the small integers in many files of equal size, called <b>shards</b>.',
        'A window of <b>T + 1</b> tokens gives the input x and the target y, <b>shifted by one</b> token.',
        'The <b>stride</b> is the distance between two starts. A smaller stride gives more examples, <b>not more text</b>.'
      ],
      caption: 'T is 4. Choose a stride and step through the windows: blue is x, green is y.',
      fig: function (el) {
        /* the lesson's stream of 23 tokens */
        var TOK = 'the kettle sings when the water boils <end> bread rises because yeast makes gas <end> the tide comes in twice a day <end>'.split(' '), N = TOK.length, T = 4;
        function starts(S) { var o = []; for (var i = 0; i + T + 1 <= N; i += S) o.push(i); return o; }
        VZ.stage(el, { height: 214, testWidths: W, state: { S: 4, i: 0 },
          controls: [{ type: 'seg', key: 'S', label: 'Stride', options: [[2, '2'], [4, '4'], [6, '6']], value: 4 },
                     { type: 'button', label: 'Next', primary: true, onClick: function (st) { st.i++; } }],
          draw: function (ctx, s, st) {
            var S = +st.S, B = starts(S), n = st.i % B.length, a = B[n], cols = 5, x0 = 4, cw = (s.w - 2 * x0) / cols, rh = 31;
            var used = {}; B.forEach(function (b) { for (var j = 1; j <= T; j++) used[b + j] = 1; });
            var unused = VZ.range(N - 1).filter(function (j) { return !used[j + 1]; }).length;
            function frame(from, to, c, inset, wd) {
              for (var r = Math.floor(from / cols); r <= Math.floor((to - 1) / cols); r++) {
                var p = Math.max(from, r * cols), q = Math.min(to, (r + 1) * cols);
                VZ.rrect(ctx, x0 + (p - r * cols) * cw + inset, 4 + r * rh + inset, (q - p) * cw - 2 * inset, 28 - 2 * inset, 7, { stroke: c, width: wd });
              }
            }
            TOK.forEach(function (w, i) {
              var x = x0 + (i % cols) * cw, y = 4 + Math.floor(i / cols) * rh;
              VZ.rrect(ctx, x + 3, y + 3, cw - 6, 22, 5, { fill: C.panel });
              VZ.text(ctx, w, x + cw / 2, y + 14, { size: 12, weight: 600, align: 'center', color: w === '<end>' ? C.dim : C.ink });
            });
            frame(a + 1, a + T + 1, C.green, 4, 2);
            frame(a, a + T, C.blue, 0.5, 2.25);
            VZ.text(ctx, 'window ' + (n + 1) + ' of ' + B.length + ', start at ' + a, s.w / 2, 176, { size: 13.5, weight: 700, align: 'center' });
            VZ.text(ctx, 'tokens never used as a target: ' + unused, s.w / 2, 199, { size: 13, align: 'center', color: unused ? C.rose : C.green });
          } });
      }
    },

    'w23-5': {
      week: 'w23', hash: 'throughput', short: 'Loader speed', title: 'Data loader throughput',
      points: [
        'The GPU computes for this share of the time: \\({\\min(1,\\; L / G)}\\). L is the loader rate, G the GPU rate, in tokens per second.',
        'Keep L high: tokenize <b>in advance</b>, and run several <b>workers</b> side by side.',
        'A queue of ready batches hides a <b>short stall</b>. It cannot repair a <b>slow loader</b>.'
      ],
      caption: 'Each worker makes 100k tokens per second, and the GPU uses 400k. Add workers.',
      fig: function (el) {
        /* the lesson's example rates */
        VZ.stage(el, { height: 190, testWidths: W, state: { w: 2 },
          controls: [{ type: 'slider', key: 'w', label: 'Workers', min: 1, max: 6, step: 1, value: 2, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var L = st.w * 100, G = 400, u = Math.min(1, L / G), x0 = 68, w = s.w - x0 - 52;
            [['loader L', L, C.amber, 24], ['GPU G', G, C.ink, 58]].forEach(function (r) {
              VZ.text(ctx, r[0], 8, r[3], { size: 13 });
              VZ.rrect(ctx, x0, r[3] - 10, r[1] / 600 * w, 20, 4, { fill: VZ.mix(C.panel, r[2], 0.75) });
              VZ.text(ctx, r[1] + 'k', s.w - 8, r[3], { size: 13, weight: 700, mono: true, align: 'right' });
            });
            VZ.text(ctx, 'what the GPU does with its time', 8, 98, { size: 12.5, color: C.dim });
            VZ.rrect(ctx, 8, 112, s.w - 16, 30, 6, { fill: VZ.mix(C.panel, C.rose, 0.7) });
            VZ.rrect(ctx, 8, 112, (s.w - 16) * u, 30, 6, { fill: VZ.mix(C.panel, C.green, 0.7) });
            VZ.text(ctx, 'computes ' + Math.round(100 * u) + ' %', 8, 167, { size: 14, weight: 700, color: C.green });
            VZ.text(ctx, 'waits ' + Math.round(100 * (1 - u)) + ' %', s.w - 8, 167, { size: 14, weight: 700, color: u < 1 ? C.rose : C.dim, align: 'right' });
          } });
      }
    }
  };
})());
