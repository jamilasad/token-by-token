/* Recaps of Industry week 43: Evaluation in production.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'i43-1'  building an eval set
     'i43-2'  regression suites
     'i43-3'  calibrating LLM judges
     'i43-4'  A/B tests and sample size
     'i43-5'  online signals
   Entry: { week: 'i43', hash: section id in lessons/i43-production-evals.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function thou(v) { return Math.round(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  function pct(v, d) { return VZ.fmt(100 * v, d || 0) + '\u00a0%'; }
  function mark(ctx, x, y, ok, r) {
    var o = { color: ok ? C.green : C.rose, width: 2.2 };
    if (ok) { VZ.line(ctx, x - r, y, x - r * 0.25, y + r * 0.75, o); VZ.line(ctx, x - r * 0.25, y + r * 0.75, x + r, y - r * 0.8, o); }
    else { VZ.line(ctx, x - r * 0.8, y - r * 0.8, x + r * 0.8, y + r * 0.8, o); VZ.line(ctx, x - r * 0.8, y + r * 0.8, x + r * 0.8, y - r * 0.8, o); }
  }

  /* "Collect real questions": samples of 200 from the simulator, with its seeds. share 0 means at random */
  function draw1(share, r) {
    var n = 200, nr = 0, i, okR = 0, okC = 0;
    if (share) nr = Math.round(share * n); else for (i = 0; i < n; i++) if (r() < 0.02) nr++;
    for (i = 0; i < nr; i++) if (r() < 0.6) okR++;
    for (i = 0; i < n - nr; i++) if (r() < 0.92) okC++;
    return { nr: nr, okR: okR };
  }
  function sample(share) {   /* the sample on the board, and the range of 95 of 100 over 400 samples */
    var q = VZ.rng(77), v = [], i, d;
    for (i = 0; i < 400; i++) { d = draw1(share, q); if (d.nr) v.push(d.okR / d.nr); }
    v.sort(function (a, b) { return a - b; });
    var one = draw1(share, VZ.rng(101));
    var rr = VZ.rng(share ? 2 * 31 + 7 : 1 * 31 + 7), idx = VZ.range(200), j, t;
    for (i = 199; i > 0; i--) { j = rr.int(i + 1); t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    return { nr: one.nr, okR: one.okR, lo: v[Math.floor(0.025 * v.length)], hi: v[Math.floor(0.975 * v.length)], idx: idx };
  }
  var SAMPLES = null;

  /* "Look at the flips": the fourteen cases and five releases of the simulator */
  var CASES = [['where is my order', 'track'], ['my parcel is late', 'track'], ['has it arrived yet', 'track'], ['i want my money back', 'refund'], ['refund order 5512', 'refund'],
    ['return this tent', 'return'], ['can i send it back', 'return'], ['the zip is broken', 'fault'], ['tent arrived broken', 'fault'], ['a pole snapped', 'fault'],
    ['cancel my order', 'cancel'], ['stop order 5512', 'cancel'], ['do you ship to norway', 'shipping'], ['cost of delivery', 'shipping']];
  var REL = [
    [['order', 'track'], ['refund', 'refund'], ['return', 'return'], ['broken', 'fault']],
    [['refund|money', 'refund'], ['cancel', 'cancel'], ['order', 'track'], ['return', 'return'], ['broken', 'fault']],
    [['refund|money', 'refund'], ['cancel', 'cancel'], ['order|parcel|arrived', 'track'], ['return', 'return'], ['broken', 'fault']],
    [['refund|money', 'refund'], ['cancel|stop', 'cancel'], ['ship|deliver', 'shipping'], ['order|parcel|arrived', 'track'], ['return', 'return'], ['broken', 'fault']],
    [['broken|snapped', 'fault'], ['return|back', 'return'], ['refund|money', 'refund'], ['cancel|stop', 'cancel'], ['ship|deliver', 'shipping'], ['order|parcel|arrived', 'track']]
  ];
  var OK = REL.map(function (rules) {
    return CASES.map(function (c) {
      for (var i = 0; i < rules.length; i++) if (new RegExp(rules[i][0]).test(c[0])) return rules[i][1] === c[1];
      return false;
    });
  });
  var SHOWN = [1, 3, 6, 8, 10, 11];

  /* "They agree, but by luck?": bp both pass, bf both fail, oa only Ann passes, ob only Ben passes */
  var PAIRS = { both: { bp: 130, oa: 20, ob: 10, bf: 40 }, tired: { bp: 95, oa: 0, ob: 5, bf: 0 } };
  function kappa(q) {
    var n = q.bp + q.oa + q.ob + q.bf, a = (q.bp + q.oa) / n, b = (q.bp + q.ob) / n;
    var seen = (q.bp + q.bf) / n, luck = a * b + (1 - a) * (1 - b);
    return { n: n, seen: seen, luck: luck, k: (seen - luck) / (1 - luck) };
  }

  /* "How many users?": 60 % against 63 %, the list of group sizes of the slider */
  var NS = [200, 500, 800, 1000, 1200, 1300, 1400, 1500, 1600, 1800, 2000, 2500, 3000, 4000, 4200, 5000, 6000, 8000, 10000, 12000, 14000, 16000, 16700, 18000, 20000];
  function Phi(x) {
    var t = 1 / (1 + 0.2316419 * Math.abs(x)), d = Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
    var p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return x > 0 ? 1 - p : p;
  }

  return {
    'i43-1': {
      week: 'i43', hash: 'evalset', short: 'Evaluation set', title: 'The evaluation set',
      points: [
        'One real question with its expected answer is a <b>case</b>. All cases together are the <b>evaluation set</b>.',
        'A random sample misses what is rare. So take enough of each group, or <b>slice</b>: here 60 safety questions out of 200.',
        'Then <b>weigh each group by its real share</b> of the traffic: 0.98 for common questions, 0.02 for safety questions.'
      ],
      caption: 'Switch the sample. Squares are safety questions. A short bar means a more certain result.',
      fig: function (el) {
        VZ.stage(el, { height: 214, testWidths: W, state: { how: 'random' },
          controls: [{ type: 'seg', key: 'how', label: '', options: [['random', 'at random'], ['strata', '60 of them rare']] }],
          draw: function (ctx, s, st) {
            ctx.translate(0, 5);
            if (!SAMPLES) SAMPLES = { random: sample(0), strata: sample(0.3) };
            var d = SAMPLES[st.how], M = 8, cols = 25, cell = Math.min(11.5, (s.w - 2 * M) / cols), x0 = (s.w - cols * cell) / 2, rare = st.how === 'strata';
            d.idx.forEach(function (v, q) {
              var x = x0 + (q % cols + 0.5) * cell, y = 4 + (Math.floor(q / cols) + 0.5) * cell, z = cell * 0.36;
              if (v < d.nr) VZ.rrect(ctx, x - z * 1.15, y - z * 1.15, z * 2.3, z * 2.3, 1.5, { fill: C.amber }); else VZ.circle(ctx, x, y, z * 0.85, { fill: C.blue, alpha: 0.6 });
            });
            VZ.text(ctx, 'safety answers good: ' + d.okR + ' of ' + d.nr, M, 111, { size: 13, weight: 700, color: C.amber });
            VZ.text(ctx, '95 of 100 samples say:', M, 134, { size: 12, color: C.dim });
            VZ.text(ctx, VZ.fmt(100 * d.lo, 0) + ' to ' + VZ.fmt(100 * d.hi, 0) + '\u00a0%', s.w - M, 134, { size: 13, weight: 700, align: 'right', color: rare ? C.green : C.rose });
            var X = function (v) { return M + 4 + v * (s.w - 2 * M - 8); }, col = rare ? C.green : C.rose;
            VZ.line(ctx, X(0), 158, X(1), 158, { color: C.axis, width: 1.5 });
            VZ.line(ctx, X(d.lo), 158, X(d.hi), 158, { color: col, width: 6 });
            VZ.line(ctx, X(d.lo), 150, X(d.lo), 166, { color: col, width: 2 });
            VZ.line(ctx, X(d.hi), 150, X(d.hi), 166, { color: col, width: 2 });
            VZ.line(ctx, X(0.6), 147, X(0.6), 171, { color: C.white, width: 2, dash: [4, 3] });
            VZ.text(ctx, 'truth 60\u00a0%', X(0.6), 182, { size: 12, weight: 700, align: 'center' });
            VZ.text(ctx, '0\u00a0%', M, 198, { size: 12, color: C.dim });
            VZ.text(ctx, '100\u00a0%', s.w - M, 198, { size: 12, color: C.dim, align: 'right' });
          } });
      }
    },

    'i43-2': {
      week: 'i43', hash: 'regression', short: 'Flipped cases', title: 'Look at the flips',
      points: [
        'A <b>release</b> is a new version for customers. A <b>regression</b> is something that worked before it and does not work after it.',
        'A <b>regression suite</b> runs <b>all cases for every release</b> and compares them, one by one. Code can check exact text, form and forbidden words.',
        'Look at the cases that <b>flipped</b>, not only at the total. If a <b>critical</b> case fails, the release is blocked.'
      ],
      caption: 'Choose a release. A ring marks a case that flipped since the release before.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { r: 3 },
          controls: [{ type: 'slider', key: 'r', label: 'Release', min: 2, max: 5, step: 1, value: 3, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            ctx.translate(0, 5);
            var M = 8, j = st.r - 1, xa = s.w - 82, xb = s.w - 30, fixed = 0, broke = 0, tot = 0, was = 0;
            OK[j].forEach(function (v, i) { if (v) tot++; if (OK[j - 1][i]) was++; if (v && !OK[j - 1][i]) fixed++; if (!v && OK[j - 1][i]) broke++; });
            VZ.text(ctx, '6 of the 14 cases', M, 10, { size: 12, color: C.dim });
            VZ.text(ctx, 'R' + (st.r - 1), xa, 10, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, 'R' + st.r, xb, 10, { size: 12, weight: 700, align: 'center' });
            SHOWN.forEach(function (c, i) {
              var y = 32 + i * 23, flip = OK[j][c] !== OK[j - 1][c];
              VZ.rrect(ctx, M, y - 10.5, s.w - 2 * M, 21, 5, { fill: C.panel });
              VZ.text(ctx, CASES[c][0], M + 8, y + 0.5, { size: 12, weight: flip ? 700 : 500 });
              mark(ctx, xa, y, OK[j - 1][c], 5);
              mark(ctx, xb, y, OK[j][c], 5);
              if (flip) VZ.circle(ctx, xb, y, 9.5, { stroke: C.white, width: 2 });
            });
            VZ.text(ctx, 'all 14: ' + was + ' passed, now ' + tot, M, 178, { size: 13, weight: 700 });
            VZ.text(ctx, fixed + ' fixed', M, 201, { size: 13, weight: 700, color: C.green });
            VZ.text(ctx, broke + ' broken', M + 80, 201, { size: 13, weight: 700, color: broke ? C.rose : C.dim });
          } });
      }
    },

    'i43-3': {
      week: 'i43', hash: 'labels', short: 'Labels and kappa', title: 'Cohen\u2019s kappa',
      points: [
        'A <b>label</b> is a judgment: pass or fail. Two people label the same answers without talking. Then count how often they agree.',
        'Some agreement is luck. <b>Kappa takes the luck away</b>: \\(\\kappa{=}\\frac{p_{\\text{observed}}-p_{\\text{luck}}}{1-p_{\\text{luck}}}\\). It is 0 when they are no better than luck.',
        'A model <span class="k k-b">judge</span> is checked against such labels. If two people agree on 85\u00a0%, do not expect much more from it.'
      ],
      caption: 'Switch the pair. High agreement can still mean kappa 0.',
      fig: function (el) {
        VZ.stage(el, { height: 196, testWidths: W, state: { who: 'both' },
          controls: [{ type: 'seg', key: 'who', label: '', options: [['both', 'Ann and Ben'], ['tired', 'tired Ben']] }],
          draw: function (ctx, s, st) {
            ctx.translate(0, 5);
            var q = PAIRS[st.who], v = kappa(q), M = 8, w = s.w - 2 * M, X = function (p) { return M + p * w; };
            VZ.text(ctx, v.n + ' answers, two labels for each', M, 10, { size: 12, color: C.dim });
            VZ.text(ctx, 'both pass ' + q.bp + ' · both fail ' + q.bf + ' · differ ' + (q.oa + q.ob), M, 31, { size: 12, weight: 700 });
            VZ.text(ctx, 'agree ' + pct(v.seen), VZ.clamp(X(v.seen), M + 36, s.w - M - 36), 62, { size: 13, weight: 700, align: 'center' });
            VZ.arrow(ctx, X(v.seen), 70, X(v.seen), 82, { color: C.white, width: 2, head: 7 });
            VZ.rrect(ctx, M, 84, w, 30, 4, { fill: C.panel, stroke: C.axis, width: 1.25 });
            VZ.rrect(ctx, M, 84, v.luck * w, 30, 4, { fill: C.axis });
            if (v.seen > v.luck + 1e-9) VZ.rrect(ctx, X(v.luck), 84, (v.seen - v.luck) * w, 30, 3, { fill: C.green });
            VZ.text(ctx, 'luck ' + pct(v.luck), X(v.luck / 2), 99.5, { size: 12.5, weight: 700, align: 'center' });
            VZ.text(ctx, '0\u00a0%', M, 128, { size: 11.5, color: C.dim });
            VZ.text(ctx, '100\u00a0%', s.w - M, 128, { size: 11.5, color: C.dim, align: 'right' });
            var up = Math.round(100 * (v.seen - v.luck)), room = Math.round(100 * (1 - v.luck));
            VZ.text(ctx, 'kappa = ' + up + ' ÷ ' + room + ' = ' + VZ.fmt(Math.abs(v.k) < 0.005 ? 0 : v.k, 2), M, 154, { size: 15, mono: true, weight: 700, color: up > 0 ? C.green : C.rose });
            VZ.text(ctx, 'points above luck ÷ room above luck', M, 177, { size: 12, color: C.dim });
          } });
      }
    },

    'i43-4': {
      week: 'i43', hash: 'abtest', short: 'A/B test', title: 'A/B test: how many users?',
      points: [
        'An <b>A/B test</b> splits the <b>users</b>, not the requests, into two groups at random. One gets the old version, one the new.',
        'Here 60\u00a0% may rise to 63\u00a0%. To find this in 80 of 100 tests, each group needs about <b>4,126 users</b>. Half the lift: four times as many.',
        '<b>Fix the number of users first, and look once.</b> If nothing changed, 95 of 100 results fall inside a range around 0. More users narrow it.'
      ],
      caption: 'Move the users. Gray: nothing changed. Green: the new version is really better.',
      fig: function (el) {
        VZ.stage(el, { height: 218, testWidths: W, state: { i: 3 },
          controls: [{ type: 'slider', key: 'i', label: 'Users in a group', min: 0, max: NS.length - 1, step: 1, value: 3, fmt: function (v) { return thou(NS[v]); } }],
          draw: function (ctx, s, st) {
            ctx.translate(0, 5);
            var n = NS[st.i], M = 8, sd = Math.sqrt((0.6 * 0.4 + 0.63 * 0.37) / n), L = 1.96 * sd;
            var z = 0.03 / sd, found = Math.round(100 * (Phi(z - 1.96) + Phi(-z - 1.96)));
            var X = function (v) { return M + (v + 0.1) / 0.22 * (s.w - 2 * M); }, base = 108, top = 36;
            function hill(c, col, a) {
              var pts = [], k;
              for (k = 0; k <= 220; k++) { var v = -0.1 + k * 0.001; pts.push([X(v), base - (base - top) * Math.exp(-0.5 * (v - c) * (v - c) / sd / sd)]); }
              VZ.poly(ctx, [[X(-0.1), base]].concat(pts, [[X(0.12), base]]), { fill: VZ.alpha(col, a) });
              VZ.poly(ctx, pts, { stroke: col, width: 2, close: false });
            }
            VZ.text(ctx, 'no change: 95 of 100 between the lines', M, 10, { size: 12, color: C.dim });
            hill(0, C.dim, 0.25);
            hill(0.03, C.green, 0.3);
            [-L, L].forEach(function (x) { VZ.line(ctx, X(x), 24, X(x), base, { color: C.white, width: 1.6, dash: [5, 4] }); });
            VZ.line(ctx, M, base, s.w - M, base, { color: C.axis, width: 1.25 });
            [[-0.06, '−6'], [0, '0'], [0.06, '+6']].forEach(function (t) { VZ.text(ctx, t[1], X(t[0]), 119, { size: 11.5, color: C.dim, align: 'center' }); });
            VZ.text(ctx, 'B minus A, in points', s.w - M, 132, { size: 11.5, color: C.dim, align: 'right' });
            VZ.text(ctx, 'found in ' + found + ' of 100 tests', M, 150, { size: 13, weight: 700, color: C.green });
            var cw = (s.w - 2 * M) / 25;
            for (var i = 0; i < 100; i++) VZ.rrect(ctx, M + (i % 25) * cw + 1, 161 + Math.floor(i / 25) * 11.5, cw - 2.5, 9, 2, i < found ? { fill: C.green } : { fill: C.panel, stroke: C.axis, width: 1 });
          } });
      }
    }
  };
})());
