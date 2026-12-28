/* Recaps of Week 12: Language models and n-grams.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w12-1'  next-token prediction
     'w12-2'  bigram counts and probabilities
     'w12-3'  sampling text
     'w12-4'  negative log-likelihood
     'w12-5'  perplexity and smoothing
   Entry: { week: 'w12', hash: section id in lessons/w12-language-models.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* The text of the lesson's first two sections (13 tokens) and the counts of its pairs */
  var TOK = '. the cat sat . the cat ran . the dog sat .'.split(' '), VOC = ['.', 'the', 'cat', 'dog', 'sat', 'ran'];
  /* how often each token came after a run of tokens */
  function after(run) {
    var n = VOC.map(function () { return 0; });
    for (var i = 0; i + run.length < TOK.length; i++) {
      if (run.every(function (t, q) { return TOK[i + q] === t; })) n[VOC.indexOf(TOK[i + run.length])]++;
    }
    return n;
  }

  /* The bigram counts of the 218 training names of the lesson. One row for each token, in the order of ABC;
     a letter and its count. */
  var ABC = '.abcdefghijklmnopqrstuvwxyz'.split('');
  var BI = ['a8b12c15d9e8f12g12h16i4j2k6l13m11n5o7p11q2r11s17t10u2v2w18y3z2', 'c1d7f1i1k4l18m15n7p2r22s6t4v2w1x1y3', 'a1b1e4i1l4o2r9u8y36', 'a4e1h7i1k15l1o3r4u1', '.25a12b2d3e13f1g4h3l5m2o5r2u2w4', '.31a7b9c2d8e3f1h2i1l31m1n14p1r42s6t3w6y39', 'a3d1e3i7l1o13r1t3', 'a3e4f2h1i1l3o2r6s1', 'a22b1e8f1g1i5l2m1o8t1u1w1', 'a1c13d4e6g1l10m1n15o1p2r4s1t2v2', 'e1u1', '.16d1e5f4h1i3l2m1w1', '.14a8b7d15e62f1i2l18m9o8t1u1v2w1y3', '.12a3b6e18i3l3m1o10s3w2', '.19b7c1d11e8f3g5h3i1k1l5m3n2o3s2t2u1w2y1', 'a3c2d9f2k4l7m2n20o20p3r33s3t2u2v5w15x2', '.1a1e5i2l4o2p2r3t1w2', 'u2', '.9a8b10c2d14e22f3h2i8k2l10m4n12o21r6s4t5u1w4y8', 'a1b2e4h6i1k1l5m1o3p1s2t15u2w2', '.2a3b4e6h8i2l7m2o16r2t2u1w2', 'a1f1i1l1m2n4p1r10s1t3', 'e11i1y1', '.7a4b4d1e11h3i18k1l1m2o10y1', 'l1m1t1', '.82a2b1c1e2m2n1t2w2', 'e2'];
  /* the 27 counts of one row */
  function countsOf(ch) {
    var n = ABC.map(function () { return 0; });
    BI[ABC.indexOf(ch)].replace(/(\D)(\d+)/g, function (_, c, v) { n[ABC.indexOf(c)] = +v; return ''; });
    return n;
  }

  /* a row of chips of one width, centred in the board */
  function chip(ctx, x, y, w, h, t, fill, o) {
    o = o || {};
    VZ.rrect(ctx, x + 2, y, w - 4, h, 6, { fill: fill, alpha: o.alpha });
    VZ.text(ctx, t, x + w / 2, y + h / 2 + 0.5, { size: o.size || 13, mono: true, weight: 600, align: 'center', color: VZ.on(fill), alpha: o.alpha });
  }

  return {
    'w12-1': {
      week: 'w12', hash: 'task', short: 'Next token', title: 'Predict the next token',
      points: [
        'A language model gives every possible next token a <span class="k k-o">probability</span>. They add up to 1.',
        'Every position after the first is <b>one example</b>, with its <span class="k k-t">answer</span> attached.',
        '<b>Multiply</b> them along a text to get the probability of the whole text.'
      ],
      caption: 'Move along “the cat sat .” All numbers are counted from the 13-token text.',
      fig: function (el) {
        var SENT = ['.', 'the', 'cat', 'sat', '.'];
        VZ.stage(el, { height: 206, testWidths: W, state: { i: 2 },
          controls: [{ type: 'slider', key: 'i', label: 'Token to predict', min: 1, max: 4, step: 1, value: 2, fmt: function (v) { return Math.round(v) + ' of 4'; } }],
          draw: function (ctx, s, st) {
            var i = Math.round(st.i), cw = Math.min(52, (s.w - 16) / 5), x0 = (s.w - 5 * cw) / 2, so = 1, f = [];
            for (var j = 1; j <= i; j++) {
              var n = after(SENT.slice(0, j)), p = n[VOC.indexOf(SENT[j])] / VZ.sum(n);
              so *= p; f.push(VZ.fmt(p, 2));
            }
            SENT.forEach(function (t, q) {
              var fill = q === i ? C.teal : q === i - 1 ? C.blue : q < i ? VZ.mix(C.panel, C.blue, 0.28) : C.panel;
              chip(ctx, x0 + q * cw, 4, cw, 26, t, fill, { alpha: q > i ? 0.4 : 1 });
            });
            var cnt = after(SENT.slice(0, i)), tot = VZ.sum(cnt), bx = 56, bw = s.w - bx - 112;
            VZ.text(ctx, 'next token: probability, count', 12, 45, { size: 11.5, color: C.dim });
            VOC.forEach(function (v, k) {
              var y = 61 + k * 17, p = cnt[k] / tot, real = v === SENT[i];
              VZ.text(ctx, v, bx - 8, y, { size: 12.5, mono: true, align: 'right', weight: real ? 700 : 500, color: real ? C.teal : C.ink });
              VZ.rrect(ctx, bx, y - 6, bw, 12, 3, { fill: C.panel });
              if (p) VZ.rrect(ctx, bx, y - 6, bw * p, 12, 3, { fill: C.green });
              VZ.text(ctx, p ? VZ.fmt(p, 2) : '0', bx + bw + 8, y, { size: 12, mono: true, color: p ? C.green : C.dim, weight: p ? 700 : 500 });
              if (p) VZ.text(ctx, cnt[k] + ' of ' + tot, s.w - 8, y, { size: 11.5, mono: true, color: C.amber, align: 'right' });
            });
            VZ.line(ctx, 12, 162, s.w - 12, 162, { color: C.grid, width: 1 });
            VZ.text(ctx, 'probability of the text so far', 12, 176, { size: 11.5, color: C.dim });
            VZ.text(ctx, (f.length > 1 ? f.join(' × ') + ' = ' : '') + VZ.fmt(so, 2), 12, 195, { size: 13, mono: true, weight: 700, color: C.green });
          } });
      }
    },

    'w12-2': {
      week: 'w12', hash: 'counting', short: 'Bigram counts', title: 'Counts become probabilities',
      points: [
        'A <b>bigram model</b> looks only at the <span class="k k-x">last token</span>. It chooses one row of the table.',
        'Training is counting pairs. Each pair of neighbors adds 1 to one <span class="k k-w">count</span>.',
        'Divide each count by the <b>sum of its row</b>. The results are <span class="k k-o">probabilities</span>.'
      ],
      caption: 'Choose a row of the table counted from “. the cat sat . the cat ran . the dog sat .”',
      fig: function (el) {
        VZ.stage(el, { height: 176, testWidths: W, state: { row: 'the' },
          controls: [{ type: 'seg', key: 'row', label: 'Row', options: [['the', 'the'], ['cat', 'cat'], ['.', '.']] }],
          draw: function (ctx, s, st) {
            var n = after([st.row]), sum = VZ.sum(n), cw = Math.min(46, (s.w - 16) / 7), x0 = (s.w - 7 * cw) / 2;
            VZ.text(ctx, 'next token →', x0 + 3 * cw, 10, { size: 11.5, color: C.teal, weight: 700, align: 'center' });
            VOC.forEach(function (v, j) { VZ.text(ctx, v, x0 + j * cw + cw / 2, 29, { size: 12.5, mono: true, weight: 600, align: 'center', color: C.teal }); });
            VZ.text(ctx, 'sum', x0 + 6.5 * cw, 29, { size: 12, align: 'center', color: C.dim });
            function cell(j, y, t, color, on) {
              var fill = on ? VZ.mix(C.panel, color, 0.42) : C.panel;
              VZ.rrect(ctx, x0 + j * cw + 1, y, cw - 2, 28, 4, { fill: fill });
              VZ.text(ctx, t, x0 + j * cw + cw / 2, y + 14.5, { size: 11.5, mono: true, weight: on ? 700 : 500, align: 'center', color: on ? VZ.on(fill) : C.dim });
            }
            n.forEach(function (c, j) { cell(j, 40, String(c), C.amber, c > 0); cell(j, 98, c ? VZ.fmt(c / sum, 2) : '0', C.green, c > 0); });
            cell(6, 40, String(sum), C.amber, true);
            cell(6, 98, VZ.fmt(1, 2), C.green, true);
            VZ.text(ctx, '↓  each count ÷ ' + sum + ', the sum of the row', s.w / 2, 83, { size: 12, align: 'center', color: C.ink });
            var parts = [];
            n.forEach(function (c, j) { if (c) parts.push(VOC[j]); });
            VZ.text(ctx, 'after “' + st.row + '”:', 12, 144, { size: 12, color: C.blue, weight: 700 });
            VZ.text(ctx, parts.map(function (v) { var c = n[VOC.indexOf(v)]; return v + ' ' + c + ' ÷ ' + sum + ' = ' + VZ.fmt(c / sum, 2); }).join(',  '), 12, 163, { size: 11.5, mono: true, weight: 700, color: C.green });
          } });
      }
    },

    'w12-3': {
      week: 'w12', hash: 'sampling', short: 'Sampling', title: 'Writing text by sampling',
      points: [
        'To write text, look up the row of the <span class="k k-x">last token</span>. For a new name, that token is the dot.',
        'Draw the next token by chance, with the <span class="k k-o">probabilities</span> of that row. A wide piece is hit more often.',
        'Add it to the text and <b>repeat</b>. A name ends when the dot is drawn.'
      ],
      caption: 'Press Draw. A new random number lands in one piece of the strip.',
      fig: function (el) {
        /* draw number d with the random numbers of the lesson's simulator (same seed, same order) */
        function walk(d) {
          var r = VZ.rng(15), name = '', done = false, q;
          for (var i = 0; i < d; i++) {
            if (done) name = '';
            var last = name ? name.charAt(name.length - 1) : '.', n = countsOf(last), sum = VZ.sum(n);
            var P = n.map(function (c) { return c / sum; }), u = r(), j = VZ.sample(P, u);
            q = { before: name, last: last, P: P, u: u, j: j };
            done = j === 0 || name.length >= 14;
            if (j) name += ABC[j];
          }
          return q;
        }
        VZ.stage(el, { height: 184, testWidths: W, state: { d: 1 },
          controls: [{ type: 'button', label: 'Draw', primary: true, onClick: function (st) { st.d = st.d >= 60 ? 1 : st.d + 1; } }],
          draw: function (ctx, s, st) {
            var q = walk(st.d), text = '.' + q.before, got = ABC[q.j], W0 = s.w - 24;
            var bw = Math.min(24, W0 / (text.length + 1));
            VZ.text(ctx, 'the name so far, and the new token', 12, 10, { size: 11.5, color: C.dim });
            text.split('').forEach(function (c, i) { chip(ctx, 12 + i * bw, 21, bw, 26, c, i === text.length - 1 ? C.blue : C.panel); });
            chip(ctx, 12 + text.length * bw, 21, bw, 26, got, C.green);
            VZ.text(ctx, 'the row of “' + q.last + '”, laid from 0 to 1', 12, 68, { size: 12, weight: 700, color: C.green });
            var a = 0, y = 90, h = 30, lo = 0, k = 0;
            VZ.rrect(ctx, 12, y, W0, h, 5, { fill: C.panel });
            q.P.forEach(function (p, i) {
              if (!p) return;
              var x = 12 + a * W0, w = p * W0, on = i === q.j;
              if (on) lo = a;
              a += p;
              var fill = on ? C.green : VZ.mix(C.panel, C.green, k++ % 2 ? 0.42 : 0.26);
              VZ.rrect(ctx, x + 0.5, y, Math.max(0.6, w - 1), h, 3, { fill: fill });
              if (w >= 10) VZ.text(ctx, ABC[i], x + w / 2, y + h / 2 + 0.5, { size: 12, mono: true, align: 'center', weight: 600, color: VZ.on(fill) });
            });
            var ux = 12 + q.u * W0;
            VZ.line(ctx, ux, y - 7, ux, y + h + 6, { color: C.white, width: 2.5 });
            VZ.text(ctx, '0', 12, y + h + 12, { size: 11, color: C.dim });
            VZ.text(ctx, '1', s.w - 12, y + h + 12, { size: 11, color: C.dim, align: 'right' });
            VZ.text(ctx, VZ.fmt(q.u, 2), VZ.clamp(ux, 40, s.w - 40), y + h + 16, { size: 12, mono: true, weight: 700, align: 'center' });
            VZ.text(ctx, 'it lands in the piece of “' + got + '”', 12, 154, { size: 12.5, weight: 700, color: C.green });
            VZ.text(ctx, 'from ' + VZ.fmt(lo, 3) + ' to ' + VZ.fmt(lo + q.P[q.j], 3) + (q.j ? '' : ': the name ends'), 12, 173, { size: 12, color: C.dim });
          } });
      }
    },

    'w12-4': {
      week: 'w12', hash: 'nll', short: 'Loss: −ln p', title: 'The loss: average surprise',
      points: [
        'The <span class="k k-e">surprise</span> at a <span class="k k-t">token that really came</span> is \\(-\\ln p\\).',
        'The <span class="k k-e">loss</span> is the average surprise, the negative log-likelihood (NLL).',
        '<span class="k k-e">Perplexity</span> \\(e^{\\text{NLL}}\\) is the number of equal choices that would be as hard.'
      ],
      caption: 'Make p of “sat” small. It raises the average a lot.',
      fig: function (el) {
        VZ.stage(el, { height: 204, testWidths: W, state: { p: 0.5 },
          controls: [{ type: 'slider', key: 'p', label: 'p of “sat”', min: 0.01, max: 1, step: 0.01, value: 0.5, fmt: function (v) { return VZ.fmt(v, 2); } }],
          draw: function (ctx, s, st) {
            var n1 = after(['.']), n2 = after(['the']), n4 = after(['sat']);
            var toks = ['the', 'cat', 'sat', '.'];
            var P = [n1[1] / VZ.sum(n1), n2[2] / VZ.sum(n2), st.p, n4[0] / VZ.sum(n4)];
            var su = P.map(function (p) { return Math.abs(Math.log(p)); }), tot = VZ.sum(su), nll = tot / 4;
            var x0 = 40, cw = (s.w - x0 - 8) / 4, base = 140, H = 64;
            VZ.text(ctx, 'p', 12, 44, { size: 13, weight: 700, color: C.green });
            VZ.text(ctx, '−ln p', 4, base - 10, { size: 11.5, weight: 700, color: C.rose });
            toks.forEach(function (t, i) {
              var x = x0 + i * cw, cx = x + cw / 2, h = su[i] / -Math.log(0.01) * H;
              chip(ctx, x, 4, cw, 26, t, C.teal);
              VZ.text(ctx, VZ.fmt(P[i], 2), cx, 44, { size: 13, mono: true, weight: 700, align: 'center', color: C.green });
              if (i === 2) VZ.rrect(ctx, x + 3, 34, cw - 6, 20, 5, { stroke: C.white, width: 1.5 });
              if (h > 0.5) VZ.rrect(ctx, cx - cw * 0.26, base - h, cw * 0.52, h, 3, { fill: C.rose });
              VZ.text(ctx, VZ.fmt(su[i], 2), cx, base - h - 9, { size: 12.5, mono: true, weight: 700, align: 'center', color: C.rose });
            });
            VZ.line(ctx, x0, base + 0.5, s.w - 8, base + 0.5, { color: C.axis, width: 1 });
            VZ.text(ctx, 'the surprises add up to ' + VZ.fmt(tot, 2), 12, 156, { size: 12, color: C.dim });
            VZ.text(ctx, 'average: ' + VZ.fmt(tot, 2) + ' ÷ 4 = ' + VZ.fmt(nll, 2), 12, 176, { size: 13.5, mono: true, weight: 700, color: C.rose });
            VZ.text(ctx, 'perplexity: e^' + VZ.fmt(nll, 2) + ' = ' + VZ.fmt(Math.exp(nll), 2), 12, 195, { size: 12.5, mono: true, color: C.rose });
          } });
      }
    },

    'w12-5': {
      week: 'w12', hash: 'smoothing', short: 'Smoothing', title: 'Add-k smoothing',
      points: [
        'A pair that was never counted has probability 0. Its <span class="k k-e">surprise</span> is infinite, so the whole text is impossible.',
        '<b>Add-k smoothing</b> adds <span class="k k-b">k</span> to every <span class="k k-w">count</span>. A larger k makes every row flatter.',
        'Choose k on <b>held-back text</b>, which the model did not count.'
      ],
      caption: 'After “z” the training names hold only “e”. Move k and watch the pair “zq”.',
      fig: function (el) {
        var KS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10];
        VZ.stage(el, { height: 188, testWidths: W, state: { i: 4 },
          controls: [{ type: 'slider', key: 'i', label: 'k', min: 0, max: KS.length - 1, step: 1, value: 4, fmt: function (v) { return String(KS[Math.round(v)]); } }],
          draw: function (ctx, s, st) {
            var k = KS[Math.round(st.i)], n = countsOf('z'), tot = VZ.sum(n) + 27 * k;
            var P = n.map(function (c) { return (c + k) / tot; }), pq = P[ABC.indexOf('q')], mx = VZ.max(P);
            var bw = (s.w - 16) / 27, base = 96, H = 58, ei = ABC.indexOf('e'), qi = ABC.indexOf('q');
            VZ.text(ctx, 'the row of “z”: each next letter', 12, 10, { size: 12, weight: 700, color: C.green });
            P.forEach(function (p, i) {
              var x = 8 + i * bw, h = p / mx * H;
              if (p) VZ.rrect(ctx, x + 1, base - h, bw - 2, h, 2, { fill: C.green });
              if (i === qi) VZ.rrect(ctx, x, base - 24, bw, 41, 3, { stroke: C.teal, width: 1.5 });
              VZ.text(ctx, ABC[i], x + bw / 2, base + 9, { size: 11, mono: true, align: 'center', color: i === qi ? C.teal : i === ei ? C.ink : C.dim, weight: i === qi || i === ei ? 700 : 500 });
            });
            VZ.line(ctx, 8, base + 0.5, s.w - 8, base + 0.5, { color: C.axis, width: 1 });
            VZ.text(ctx, VZ.fmt(P[ei], 2), 8 + (ei + 0.5) * bw, base - H - 9, { size: 12, mono: true, weight: 700, align: 'center', color: C.green });
            VZ.text(ctx, 'q after z:', 12, 126, { size: 12, color: C.teal, weight: 700 });
            VZ.text(ctx, '(0 + ' + k + ') ÷ (2 + 27 × ' + k + ')', 88, 126, { size: 12, mono: true });
            VZ.text(ctx, '= ' + (k ? VZ.fmt(pq, 3) : '0'), 88, 146, { size: 13, mono: true, weight: 700, color: C.green });
            VZ.text(ctx, 'surprise −ln p = ' + (k ? VZ.fmt(-Math.log(pq), 1) : '∞'), 12, 173, { size: 14, mono: true, weight: 700, color: C.rose });
          } });
      }
    }
  };
})());
