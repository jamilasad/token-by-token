/* Recaps of Week 27: Evaluating language models.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w27-1'  perplexity in practice
     'w27-2'  benchmarks and their limits
     'w27-3'  exact match, F1 and rubric scoring
     'w27-4'  LLM-as-judge
     'w27-5'  contamination and significance
   Entry: { week: 'w27', hash: section id in lessons/w27-evaluation.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380], NB = '\u00a0';
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function words(t) { return t.split(/\s+/).filter(Boolean); }
  /* text broken into lines of at most maxW; returns the y under the last line */
  function wrap(ctx, str, x, y, maxW, o) {
    var line = '';
    words(str).forEach(function (w) {
      var next = line ? line + ' ' + w : w;
      if (line && VZ.measure(ctx, next, o) > maxW) { VZ.text(ctx, line, x, y, o); y += o.size + 5; line = w; } else line = next;
    });
    VZ.text(ctx, line, x, y, o);
    return y + o.size + 5;
  }

  return {
    'w27-1': {
      week: 'w27', hash: 'perplexity', short: 'Perplexity', title: 'Perplexity in practice',
      points: [
        'For each token that really came next, take its probability \\(p\\). The <b>surprise</b> is \\(-\\log_2 p\\) bits.',
        '\\({\\text{perplexity} = 2^{\\text{bits}} = e^{\\text{loss}}}\\), with the <b>average</b> bits per token. A perplexity of 8 is like 8 equal choices.',
        'Compare models only on the <b>same text</b> and <b>per character</b>. It does not say if an answer is right.'
      ],
      caption: 'Change the sentence and see which words cost many bits, and what that does to the perplexity.',
      fig: function (el) {
        /* the lesson's small model: word pairs in twelve sentences, smoothing 0.1 */
        var CORPUS = ['the ferry leaves the island at noon', 'the ferry comes back before dark', 'the baker opens the shop at six', 'the baker closes the shop at noon', 'the shop is closed in winter', 'the harbor is quiet in winter', 'the boats stay in the harbor', 'the ferry leaves the harbor at six', 'the train leaves the station at noon', 'the keeper opens the gate at six', 'the school is closed at noon', 'the boats leave the island before dark'];
        var pair = {}, one = {}, vocab = {};
        CORPUS.forEach(function (t) { var w = ['^'].concat(words(t)); w.forEach(function (x, i) { if (i) { vocab[x] = 1; pair[w[i - 1] + ' ' + x] = (pair[w[i - 1] + ' ' + x] || 0) + 1; one[w[i - 1]] = (one[w[i - 1]] || 0) + 1; } }); });
        var V = Object.keys(vocab).length;
        function read(t) {
          var w = words(t), prev = ['^'].concat(w);
          var b = w.map(function (x, i) { return -Math.log(((pair[prev[i] + ' ' + x] || 0) + 0.1) / ((one[prev[i]] || 0) + 0.1 * V)) / Math.LN2; });
          return { w: w, b: b, avg: VZ.mean(b), ppl: Math.pow(2, VZ.mean(b)) };
        }
        var D = { ok: read('the ferry leaves the shop at noon'), odd: read('the ferry leaves the island at quiet'), mix: read('noon the at leaves shop the ferry') };
        VZ.stage(el, { height: 214, testWidths: W, state: { t: 'ok' },
          controls: [{ type: 'seg', key: 't', options: [['ok', 'new'], ['odd', 'odd ending'], ['mix', 'shuffled']], value: 'ok' }],
          draw: function (ctx, s, st) {
            var d = D[st.t], x0 = 4, cw = (s.w - 8) / 7, base = 150, H = 104;
            VZ.text(ctx, 'surprise of each word, in bits', 6, 11, { size: 12.5, weight: 650 });
            VZ.line(ctx, x0, base, s.w - x0, base, { color: C.axis, width: 1 });
            d.w.forEach(function (w, i) {
              var x = x0 + i * cw, h = d.b[i] / 8 * H;
              VZ.rrect(ctx, x + cw * 0.2, base - h, cw * 0.6, Math.max(2, h), 3, { fill: C.amber });
              VZ.text(ctx, VZ.fmt(d.b[i], 1), x + cw / 2, base - h - 9, { size: 12, mono: true, weight: 650, color: C.amber, align: 'center' });
              VZ.text(ctx, w, x + cw / 2, base + 13, { size: 12, weight: 650, align: 'center' });
            });
            VZ.text(ctx, 'average: ' + VZ.fmt(d.avg, 2) + ' bits', s.w / 2, 184, { size: 13, color: C.dim, align: 'center' });
            VZ.text(ctx, 'perplexity: ' + VZ.fmt(d.ppl, 1), s.w / 2, 203, { size: 14, weight: 700, color: C.amber, align: 'center' });
          } });
      }
    },

    'w27-2': {
      week: 'w27', hash: 'benchmarks', short: 'Benchmarks', title: 'Benchmarks and their limits',
      points: [
        'A <b>benchmark</b> is a fixed set of questions with a fixed way to score them.',
        'It goes stale: <b>saturation</b> (all good models near the top), <b>shortcuts</b> (right for the wrong reason), <b>leakage</b> (questions in the training data).',
        'When a measure becomes a target, it stops being a good measure. This is <b>Goodhart’s law</b>.'
      ],
      caption: 'Press each format and read how it is scored and where it is weak.',
      fig: function (el) {
        /* the lesson's table of four formats */
        var T = {
          mc: ['Multiple choice', 'the option with the highest probability, or the letter that the model writes', 'the prompt, the order and the length of the options change the result; the options alone can show the answer'],
          sa: ['Short answer', 'exact match or token F1, against an expected answer', 'punishes right answers in other words'],
          code: ['Code', 'run it against tests', 'weak tests accept wrong programs'],
          long: ['Long answer', 'people, or a judge model, with a list of points', 'costly, or biased']
        };
        VZ.stage(el, { height: 214, testWidths: W, state: { f: 'mc' },
          controls: [{ type: 'seg', key: 'f', options: [['mc', 'choice'], ['sa', 'short'], ['code', 'code'], ['long', 'long']], value: 'mc' }],
          draw: function (ctx, s, st) {
            var q = T[st.f], w = s.w - 24;
            VZ.text(ctx, q[0], 12, 16, { size: 15, weight: 700 });
            VZ.text(ctx, 'how it is scored', 12, 44, { size: 12.5, weight: 650, color: C.dim });
            var y = wrap(ctx, q[1], 12, 64, w, { size: 13 });
            y = Math.max(y + 12, 122);
            VZ.text(ctx, 'weakness', 12, y, { size: 12.5, weight: 650, color: C.rose });
            wrap(ctx, q[2], 12, y + 20, w, { size: 13 });
          } });
      }
    },

    'w27-3': {
      week: 'w27', hash: 'benchmarks', short: 'Exact match, F1', title: 'Exact match, F1 and rubrics',
      points: [
        '<b>Exact match</b> is 1 only if the answer equals the reference, after <b>normalization</b>: small letters, no punctuation, no “a”, “an”, “the”.',
        '\\({F_1 = \\dfrac{2 \\cdot \\text{precision} \\cdot \\text{recall}}{\\text{precision} + \\text{recall}}}\\) counts <b>shared words</b>. Neither rule reads the meaning.',
        'For a long answer, write a <b>rubric</b>: a short list of things that a good answer must do, each yes or no.'
      ],
      caption: 'Try three answers. Green words stand in both the answer and the reference.',
      fig: function (el) {
        /* three answers of the lesson; none of them has a word that normalization drops */
        var EX = { brick: ['It is made of red brick', 'red brick'], not: ['it was not built in 1884', 'it was built in 1884'], noon: ['shortly before noon', 'around 11:50'] };
        function score(a, r) {
          var A = words(a.toLowerCase()), R = words(r.toLowerCase()), used = [], inA = [], inR = [], n = 0;
          A.forEach(function (w, i) { for (var j = 0; j < R.length; j++) if (!used[j] && R[j] === w) { used[j] = inR[j] = true; inA[i] = true; n++; return; } });
          var P = n / A.length, Q = n / R.length;
          return { A: A, R: R, inA: inA, inR: inR, n: n, P: P, Q: Q, F: n ? 2 * P * Q / (P + Q) : 0, em: A.join(' ') === R.join(' ') ? 1 : 0 };
        }
        function chips(ctx, list, hit, y, maxW) {
          var x = 8;
          list.forEach(function (w, i) {
            var cw = VZ.measure(ctx, w, { size: 12.5, mono: true, weight: 600 }) + 12;
            if (x + cw > maxW) { x = 8; y += 29; }
            VZ.rrect(ctx, x, y, cw, 24, 5, { fill: hit[i] ? VZ.mix(C.panel, C.green, 0.4) : C.panel, stroke: hit[i] ? C.green : C.grid, width: 1.25 });
            VZ.text(ctx, w, x + cw / 2, y + 12.5, { size: 12.5, mono: true, weight: 600, align: 'center' });
            x += cw + 5;
          });
        }
        VZ.stage(el, { height: 220, testWidths: W, state: { a: 'brick' },
          controls: [{ type: 'seg', key: 'a', options: [['brick', 'red brick'], ['not', 'with “not”'], ['noon', 'noon']], value: 'brick' }],
          draw: function (ctx, s, st) {
            var q = score(EX[st.a][0], EX[st.a][1]);
            VZ.text(ctx, 'answer', 8, 9, { size: 12.5, weight: 650, color: C.dim });
            chips(ctx, q.A, q.inA, 20, s.w - 6);
            VZ.text(ctx, 'reference', 8, 89, { size: 12.5, weight: 650, color: C.dim });
            chips(ctx, q.R, q.inR, 100, s.w - 6);
            VZ.text(ctx, 'precision ' + q.n + ' of ' + q.A.length + ' = ' + VZ.fmt(q.P, 2), 8, 147, { size: 13 });
            VZ.text(ctx, 'recall ' + q.n + ' of ' + q.R.length + ' = ' + VZ.fmt(q.Q, 2), 8, 169, { size: 13 });
            VZ.line(ctx, 8, 185, s.w - 8, 185, { color: C.axis, width: 1 });
            VZ.text(ctx, 'F1 = ' + VZ.fmt(q.F, 2), 8, 205, { size: 15, weight: 700, color: C.amber });
            VZ.text(ctx, 'exact match = ' + q.em, s.w - 8, 205, { size: 14, weight: 700, color: C.amber, align: 'right' });
          } });
      }
    },

    'w27-4': {
      week: 'w27', hash: 'judge', short: 'LLM judge', title: 'LLM-as-judge',
      points: [
        'A strong model grades answers. <b>Pairwise</b> verdicts, which of two is better, are usually more consistent than scores.',
        'Ask in <b>both orders</b> and average: this removes <b>position bias</b>, but not the liking for longer answers.',
        'Check the judge against people with <b>Cohen’s kappa</b>, the agreement beyond chance: \\({\\kappa = \\dfrac{p_o - p_e}{1 - p_e}}\\)'
      ],
      caption: 'Compare the two orders and their average with the green line, which shows what a fair judge says.',
      fig: function (el) {
        /* the lesson's simulated judge: 1,000 verdicts in each order, seed 1 */
        function play(q, len, lb) {
          var r = VZ.rng(1 * 97 + 5), L = len * lb, a = 0, b = 0, i;
          for (i = 0; i < 1000; i++) { a += r() < VZ.sigmoid(q + 1 + L) ? 1 : 0; b += r() < VZ.sigmoid(q - 1 + L) ? 1 : 0; }
          return { A: a / 10, B: b / 10, avg: (a + b) / 20, fair: 100 * VZ.sigmoid(q) };
        }
        var CASE = { eq: [play(0, 0, 0), 'A and B are equally good'], better: [play(0.5, 0, 0), 'A is truly better by 0.5'], longer: [play(0, 2, 0.5), 'equal, but A is 200 words longer'] };
        VZ.stage(el, { height: 196, testWidths: W, state: { c: 'eq' },
          controls: [{ type: 'seg', key: 'c', label: 'Case', options: [['eq', 'equal'], ['better', 'A better'], ['longer', 'A longer']], value: 'eq' }],
          draw: function (ctx, s, st) {
            var d = CASE[st.c][0], x0 = 84, bw = s.w - x0 - 52, fx = x0 + bw * d.fair / 100, off = Math.abs(d.avg - d.fair) > 4;
            VZ.text(ctx, CASE[st.c][1], 8, 13, { size: 13, weight: 700 });
            [['A first', d.A, C.blue, 36], ['B first', d.B, C.blue, 70], ['average', d.avg, off ? C.rose : C.amber, 118]].forEach(function (r) {
              VZ.text(ctx, r[0], 8, r[3] + 10, { size: 13, weight: 650 });
              VZ.rrect(ctx, x0, r[3], bw, 20, 4, { fill: C.panel });
              VZ.rrect(ctx, x0, r[3], bw * r[1] / 100, 20, 4, { fill: r[2] });
              VZ.line(ctx, fx, r[3] - 4, fx, r[3] + 24, { color: C.green, width: 2.5 });
              VZ.text(ctx, VZ.fmt(r[1], 0) + NB + '%', s.w - 6, r[3] + 10, { size: 13.5, weight: 700, color: r[2], align: 'right' });
            });
            VZ.line(ctx, 8, 104, s.w - 8, 104, { color: C.grid, width: 1 });
            VZ.text(ctx, 'bars: how often A wins', 8, 160, { size: 12, color: C.dim });
            VZ.text(ctx, 'green line, a fair judge: ' + VZ.fmt(d.fair, 0) + NB + '%', 8, 180, { size: 12.5, weight: 650, color: C.green });
          } });
      }
    },

    'w27-5': {
      week: 'w27', hash: 'statistics', short: 'Is it real?', title: 'Contamination and significance',
      points: [
        'A score wobbles: \\({SE = \\sqrt{p(1-p)/n}}\\). 80&nbsp;% on 500 questions means <b>76.5 to 83.5</b>&nbsp;%.',
        'Compare two systems <b>question by question</b>. Only the questions that <b>exactly one</b> gets right count.',
        '<b>Leaked</b> test questions raise the score, not the ability. Keep a <b>private test set</b>.'
      ],
      caption: 'Both cases are 82\u00a0% against 80\u00a0%. Choose how many questions only A and only B get right, and look for zero.',
      fig: function (el) {
        /* the lesson's paired bootstrap: 2,000 draws of the 500 questions, with its seeds */
        function boot(dis) {
          var n = 500, gap = 10, d = Math.round(n * dis / 100), oa = (d + gap) / 2, ob = (d - gap) / 2, r = VZ.rng(3 * 7 + dis * 3 + 11), pa = oa / n, pb = pa + ob / n, v = [], q, i, x, y, u;
          for (q = 0; q < 2000; q++) { x = y = 0; for (i = 0; i < n; i++) { u = r(); if (u < pa) x++; else if (u < pb) y++; } v.push(x - y); }
          var srt = v.slice().sort(function (a, b) { return a - b; }), h = {};
          v.forEach(function (k) { h[k] = (h[k] || 0) + 1; });
          return { h: h, lo: 100 * srt[50] / n, hi: 100 * srt[1949] / n };
        }
        var B = { a: boot(10), b: boot(3) };
        var TOP = 0;
        [B.a, B.b].forEach(function (q) { Object.keys(q.h).forEach(function (k) { TOP = Math.max(TOP, q.h[k]); }); });
        VZ.stage(el, { height: 214, testWidths: W, state: { c: 'a' },
          controls: [{ type: 'seg', key: 'c', options: [['a', '30 and 20'], ['b', '13 and 3']], value: 'a' }],
          draw: function (ctx, s, st) {
            var q = B[st.c], x0 = 10, w = s.w - 20, yb = 130, lo = -3, hi = 7, u = w / (hi - lo) * 0.2, out = q.lo > 0.0001 || q.hi < -0.0001;
            function X(v) { return x0 + (v - lo) / (hi - lo) * w; }
            var one = st.c === 'a' ? [30, 20] : [13, 3];
            VZ.text(ctx, 'only A right: ' + one[0], 8, 11, { size: 12.5, weight: 650, color: C.blue });
            VZ.text(ctx, 'only B right: ' + one[1], s.w - 8, 11, { size: 12.5, weight: 650, color: C.orange, align: 'right' });
            VZ.text(ctx, '2,000 differences, A minus B', s.w / 2, 30, { size: 12, color: C.dim, align: 'center' });
            Object.keys(q.h).forEach(function (k) {
              var v = +k / 5, hh = q.h[k] / TOP * 84;
              if (v >= lo && v <= hi) VZ.rrect(ctx, X(v) - u / 2 + 0.5, yb - hh, Math.max(1, u - 1), hh, 1, { fill: C.amber });
            });
            VZ.line(ctx, x0, yb, x0 + w, yb, { color: C.axis, width: 1.5 });
            [-2, 0, 2, 4, 6].forEach(function (v) { VZ.line(ctx, X(v), yb, X(v), yb + 4, { color: C.axis, width: 1.5 }); VZ.text(ctx, nd(v, 0), X(v), yb + 14, { size: 12, color: C.dim, align: 'center' }); });
            VZ.line(ctx, X(0), 42, X(0), yb, { color: C.white, width: 2, dash: [5, 4] });
            var y = 157;
            VZ.line(ctx, X(q.lo), y, X(q.hi), y, { color: C.ink, width: 3 });
            VZ.line(ctx, X(q.lo), y - 6, X(q.lo), y + 6, { color: C.ink, width: 3 });
            VZ.line(ctx, X(q.hi), y - 6, X(q.hi), y + 6, { color: C.ink, width: 3 });
            VZ.text(ctx, 'middle 95' + NB + '%: ' + nd(q.lo, 1) + ' to ' + nd(q.hi, 1) + ' points', s.w / 2, 182, { size: 13, weight: 650, align: 'center' });
            VZ.text(ctx, out ? 'zero is outside: hard to explain by luck' : 'zero is inside: you cannot tell', s.w / 2, 203, { size: 13, weight: 700, color: out ? C.green : C.rose, align: 'center' });
          } });
      }
    }
  };
})());
