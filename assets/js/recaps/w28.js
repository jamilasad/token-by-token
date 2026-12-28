/* Recaps of Week 28: Fine-tuning for classification.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w28-1'  transfer learning
     'w28-2'  replacing the output head
     'w28-3'  freezing and unfreezing layers
     'w28-4'  class imbalance and metrics
     'w28-5'  catastrophic forgetting
   Entry: { week: 'w28', hash: section id in lessons/w28-finetune-classification.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function commas(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  /* the two kinds of review: a complaint (bad word) is a rose square, a fine one (good word) a green circle */
  function mark(ctx, x, y, bad, r, hollow, gray) {
    var c = gray ? C.faint : bad ? C.rose : C.green, q = { fill: hollow ? VZ.mix(C.bg, c, 0.3) : c, stroke: hollow ? c : null, width: 1.75 };
    if (bad && !gray) VZ.rrect(ctx, x - r * 0.92, y - r * 0.92, r * 1.84, r * 1.84, 2, q); else VZ.circle(ctx, x, y, r, q);
  }

  return {
    'w28-1': {
      week: 'w28', hash: 'transfer', short: 'Transfer learning', title: 'Transfer learning',
      points: [
        'Reusing what was learned on one task for another task is called <b>transfer learning</b>.',
        'To <b>predict the next word</b>, the model already had to separate good words from bad ones. So a <b>few labels</b> are enough.',
        'With whole reviews and 48 labels, words without a label: <b>random weights 0.48</b>, pretrained body <b>0.81 to 0.83</b>.'
      ],
      caption: 'Switch between before and after pretraining: the line is made from the same ten labels.',
      fig: function (el) {
        /* the lesson's two maps and its line: gradient descent on the ten labeled words */
        var MAP = {
          before: [['tasty', 0, 0.58, 1.1], ['lovely', 0, -0.29, -0.47], ['superb', 0, -2.25, -1.02], ['bright', 0, -1.15, 0.7], ['friendly', 0, -2.99, -0.16], ['comfy', 0, -1.43, -0.33], ['quick', 0, 3.0, -0.55], ['fresh', 0, -0.39, -0.26], ['charming', 0, -1.96, -0.58], ['neat', 0, 2.25, 1.48], ['sturdy', 0, -0.95, -0.46], ['pleasant', 0, -1.1, 0.97], ['crisp', 0, 2.67, -1.25], ['cozy', 0, 0.44, -0.04], ['smooth', 0, -0.79, 3.39], ['delightful', 0, -1.1, -1.82], ['awful', 1, -0.14, 0.08], ['bland', 1, 3.12, 0.07], ['broken', 1, -2.23, 3.18], ['rude', 1, 0.36, 1.28], ['noisy', 1, 0.75, -2.61], ['dirty', 1, 0.52, -2.51], ['slow', 1, -0.58, -0.38], ['stale', 1, -1.64, 0.87], ['boring', 1, 2.67, 2.3], ['flimsy', 1, 0.38, 0.37], ['cold', 1, -0.74, -2.37], ['gloomy', 1, 1.47, -0.95], ['damp', 1, -1.68, -1.97], ['clumsy', 1, 1.05, 0.73], ['bitter', 1, 0.11, 1.96], ['dreadful', 1, 2.03, -0.72]],
          after: [['tasty', 0, -2.27, -0.28], ['lovely', 0, -2.06, -0.88], ['superb', 0, -2.59, -0.81], ['bright', 0, -2.05, -0.34], ['friendly', 0, -1.99, -1.0], ['comfy', 0, -1.23, 0.73], ['quick', 0, -2.5, 0.22], ['fresh', 0, -1.69, -0.22], ['charming', 0, -1.67, -0.37], ['neat', 0, -1.54, 0.14], ['sturdy', 0, -2.92, 0.65], ['pleasant', 0, -1.91, -0.61], ['crisp', 0, 0.46, 0.33], ['cozy', 0, -3.27, 2.14], ['smooth', 0, -1.35, -0.38], ['delightful', 0, -0.98, 0.38], ['awful', 1, 1.89, -0.95], ['bland', 1, 2.84, -0.06], ['broken', 1, 2.21, -0.88], ['rude', 1, 2.65, -1.1], ['noisy', 1, 2.88, -0.45], ['dirty', 1, 3.03, 0.19], ['slow', 1, 2.51, 0.31], ['stale', 1, 2.22, -0.21], ['boring', 1, 1.83, 0.25], ['flimsy', 1, 1.88, 0.22], ['cold', 1, 0.94, 0.16], ['gloomy', 1, 1.87, 3.66], ['damp', 1, 0.46, 0.36], ['clumsy', 1, 1.26, -0.34], ['bitter', 1, -0.59, -0.86], ['dreadful', 1, 1.69, 0.02]]
        };
        var SEEN = ['tasty', 'lovely', 'superb', 'bright', 'friendly', 'awful', 'bland', 'broken', 'rude', 'noisy'];
        function seen(a) { return SEEN.indexOf(a[0]) >= 0; }
        function train(M) {
          var S = M.filter(seen), w = [0, 0, 0];
          for (var t = 0; t < 3000; t++) { var g = [0, 0, 0]; S.forEach(function (a) { var e = VZ.sigmoid(w[0] * a[2] + w[1] * a[3] + w[2]) - a[1]; g[0] += e * a[2]; g[1] += e * a[3]; g[2] += e; }); w = w.map(function (x, i) { return x - 0.05 * (g[i] / S.length + 0.02 * (i < 2 ? x : 0)); }); }
          return w;
        }
        var LINE = { before: train(MAP.before), after: train(MAP.after) };
        function side(w, a) { return w[0] * a[2] + w[1] * a[3] + w[2] > 0 ? 1 : 0; }
        VZ.stage(el, { height: 220, testWidths: W, state: { map: 'after' },
          controls: [{ type: 'seg', key: 'map', label: 'Pretraining', options: [['before', 'Before'], ['after', 'After']], value: 'after' }],
          draw: function (ctx, s, st) {
            var M = MAP[st.map], w = LINE[st.map], u = Math.min((s.w - 134) / 7.6, 208 / 7.2), x0 = 6, y0 = (220 - 7.2 * u) / 2, H = 7.2 * u;
            function X(v) { return x0 + (v + 3.8) * u; } function Y(v) { return y0 + H - (v + 3.2) * u; }
            var B = [[-3.8, -3.2], [3.8, -3.2], [3.8, 4], [-3.8, 4]], bad = [], good = [], ends = [];
            B.forEach(function (p, i) { var n = B[(i + 1) % 4], a = w[0] * p[0] + w[1] * p[1] + w[2], b = w[0] * n[0] + w[1] * n[1] + w[2], px = [X(p[0]), Y(p[1])]; (a > 0 ? bad : good).push(px); if ((a > 0) !== (b > 0)) { var z = a / (a - b), c = [X(VZ.lerp(p[0], n[0], z)), Y(VZ.lerp(p[1], n[1], z))]; bad.push(c); good.push(c); ends.push(c); } });
            VZ.rrect(ctx, x0, y0, 7.6 * u, H, 8, { fill: VZ.alpha(C.panel, 0.55) });
            VZ.poly(ctx, bad, { fill: VZ.alpha(C.rose, 0.09) }); VZ.poly(ctx, good, { fill: VZ.alpha(C.green, 0.07) });
            if (ends.length === 2) VZ.line(ctx, ends[0][0], ends[0][1], ends[1][0], ends[1][1], { color: C.white, width: 2.25 });
            M.forEach(function (a) { mark(ctx, X(a[2]), Y(a[3]), a[1] === 1, 4.3, !seen(a)); if (a[0] === 'gloomy') VZ.circle(ctx, X(a[2]), Y(a[3]), 8.5, { stroke: C.ink, width: 1.5 }); });
            var rest = M.filter(function (a) { return !seen(a); }), ok = rest.filter(function (a) { return side(w, a) === a[1]; }).length;
            var x = x0 + 7.6 * u + 12;
            mark(ctx, x + 6, 20, false, 5); VZ.text(ctx, 'good word', x + 18, 20.5, { size: 12.5 });
            mark(ctx, x + 6, 40, true, 5); VZ.text(ctx, 'bad word', x + 18, 40.5, { size: 12.5 });
            VZ.circle(ctx, x + 6, 60, 6.5, { stroke: C.ink, width: 1.5 }); VZ.text(ctx, '“gloomy”', x + 18, 60.5, { size: 12.5 });
            VZ.text(ctx, 'filled: labeled', x, 85, { size: 12, color: C.dim });
            VZ.text(ctx, 'hollow: no label', x, 103, { size: 12, color: C.dim });
            VZ.text(ctx, ok + ' of ' + rest.length, x, 142, { size: 24, weight: 700, color: st.map === 'after' ? C.green : C.rose });
            VZ.text(ctx, 'unlabeled words', x, 169, { size: 12, color: C.dim });
            VZ.text(ctx, 'on the correct', x, 186, { size: 12, color: C.dim });
            VZ.text(ctx, 'side', x, 203, { size: 12, color: C.dim });
          } });
      }
    },

    'w28-2': {
      week: 'w28', hash: 'head', short: 'New head', title: 'Replacing the output head',
      points: [
        'The <b>body</b> is everything before the last layer. We keep it. The last layer, the <b>head</b>, we replace.',
        'The new head gives <b>one score for each class</b>, not one for each word. With \\(k\\) classes: \\({\\kw{d \\times k} + \\kw{k}}\\)',
        'GPT-2 small, two classes: <b>1,538</b> new numbers on a body of about 124 million.'
      ],
      caption: 'Switch between the old head and the new head, and see what stays the same.',
      fig: function (el) {
        /* the lesson's seeded vectors and weights */
        var WORDS = ['sadly', 'so', 'and', 'we', 'the', 'left', '.'], CLS = ['fine', 'complaint'], d = 6, r = VZ.rng(5);
        function rand(n, m, k) { return VZ.range(n).map(function () { return VZ.range(m).map(function () { return Math.round(r.normal() * k * 10) / 10; }); }); }
        var H = rand(4, d, 0.9), OLD = VZ.transpose(rand(d, 7, 0.7)), NEW = VZ.transpose(rand(d, 2, 0.7)), LAST = H[3];
        var LM = VZ.matvec(OLD, LAST), LOG = VZ.matvec(NEW, LAST), P = VZ.softmax(LOG), BEST = VZ.argmax(LM);
        VZ.stage(el, { height: 220, testWidths: W, state: { head: 'new' },
          controls: [{ type: 'seg', key: 'head', label: 'Head', options: [['old', 'Old'], ['new', 'New']], value: 'new' }],
          draw: function (ctx, s, st) {
            var old = st.head === 'old', nw = s.w < 290, x0 = nw ? 66 : 82, sc = nw ? 36 : 48, cw = (s.w - x0 - sc - 6) / 6, xs = s.w - 8, rh = 17, y1 = 28;
            function cell(v, x, y, h, c, top) { VZ.rrect(ctx, x + 1, y + 1, cw - 2, h - 2, 4, { fill: VZ.mix(C.panel, c, 0.12 + 0.4 * Math.min(1, Math.abs(v) / top)) }); VZ.text(ctx, nd(v, 1), x + cw / 2, y + h / 2 + 0.5, { size: 12, align: 'center', weight: 600 }); }
            var M = old ? OLD : NEW, names = old ? WORDS : CLS, c = old ? C.teal : C.amber, V = old ? LM : LOG, y = old ? y1 : y1 + 5 * rh;
            VZ.text(ctx, old ? 'old head: 7 rows, 42 weights' : 'new head: 2 rows, 12 weights', 8, 14, { size: 12.5, weight: 700, color: c });
            VZ.text(ctx, 'score', xs, 14, { size: 12, color: C.dim, align: 'right' });
            if (!old) {
              VZ.text(ctx, 'random weights: not trained yet', 8, 46, { size: 12.5, color: C.dim });
              VZ.text(ctx, 'as chances: fine ' + nd(P[0], 2), 8, 66, { size: 12.5, color: C.dim });
              VZ.text(ctx, 'complaint ' + nd(P[1], 2), 8, 84, { size: 12.5, color: C.dim });
            }
            M.forEach(function (row, i) {
              var yy = y + i * rh, best = old && i === BEST;
              VZ.text(ctx, names[i], x0 - 7, yy + rh / 2 + 0.5, { size: 12, mono: !nw, align: 'right', color: best || !old ? C.ink : C.dim, weight: best ? 700 : 500 });
              row.forEach(function (v, j) { cell(v, x0 + j * cw, yy, rh, c, 1.5); });
              VZ.text(ctx, nd(V[i], 2), xs, yy + rh / 2 + 0.5, { size: nw ? 12 : 12.5, mono: !nw, align: 'right', weight: best || !old ? 700 : 500, color: best || !old ? C.ink : C.dim });
            });
            VZ.text(ctx, 'gloomy', x0 - 7, 164.5, { size: 12, mono: !nw, align: 'right', weight: 700, color: C.blue });
            LAST.forEach(function (v, j) { cell(v, x0 + j * cw, 154, 20, C.blue, 1.7); });
            VZ.rrect(ctx, 6, 186, s.w - 12, 27, 7, { fill: VZ.mix(C.bg, C.blue, 0.5) });
            VZ.text(ctx, 'the body: trained, not changed', s.w / 2, 200, { size: 12.5, weight: 650, align: 'center' });
          } });
      }
    },

    'w28-3': {
      week: 'w28', hash: 'freeze', short: 'Freezing layers', title: 'Freezing and unfreezing layers',
      points: [
        'A parameter that is held fixed is called <b>frozen</b>. It gets no gradient, and the optimizer leaves it alone.',
        'Start with the <b>head alone</b>. Then open blocks <b>from the top</b>, the end next to the head.',
        'Give the open blocks a <b>smaller learning rate</b> than the head, for example ten times smaller.'
      ],
      caption: 'Open blocks of GPT-2 small from the top. Amber parts train, and gray parts are frozen.',
      fig: function (el) {
        /* the lesson's layer sizes for GPT-2 small with a two-class head */
        var L = 12, dm = 768, EMB = (50257 + 1024) * dm, BLOCK = 12 * dm * dm + 13 * dm, NORM = 2 * dm, HEAD = 2 * dm + 2, ALL = EMB + L * BLOCK + NORM + HEAD;
        function mem(n) { var b = n * 12; return b < 1e6 ? Math.round(b / 1e3) + ' kB' : b < 1e9 ? Math.round(b / 1e6) + ' MB' : VZ.fmt(b / 1e9, 1) + ' GB'; }
        VZ.stage(el, { height: 220, testWidths: W, state: { top: 1 },
          controls: [{ type: 'slider', key: 'top', label: 'Blocks open, from the top', min: 0, max: 12, step: 1, value: 1, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var n = st.top, train = n * BLOCK + (n ? NORM : 0) + HEAD, x = 20, nw = s.w < 340, tw = nw ? 70 : 80, bh = 11.6, yT = 36;
            function part(y, h, on) { VZ.rrect(ctx, x, y + 0.75, tw, h - 1.5, 3, { fill: on ? VZ.mix(C.panel, C.amber, 0.72) : C.panel, stroke: on ? null : C.grid, width: 1 }); }
            part(6, 20, true); VZ.text(ctx, 'new head', x + tw / 2, 16.5, { size: 12, weight: 700, align: 'center', color: C.bg });
            part(27, 8, n > 0);
            for (var i = 0; i < L; i++) part(yT + i * bh, bh, i < n);
            var yE = yT + L * bh + 3; part(yE, 34, false); VZ.text(ctx, 'tables', x + tw / 2, yE + 17.5, { size: 12, weight: 650, align: 'center', color: C.dim });
            VZ.text(ctx, nw ? '12' : 'block 12', x + tw + 7, yT + 6, { size: 12, color: C.dim }); VZ.text(ctx, nw ? '1' : 'block 1', x + tw + 7, yT + (L - 0.5) * bh, { size: 12, color: C.dim });
            if (n) { VZ.line(ctx, x - 3, 16, 9, 16, { color: C.amber, width: 2.25 }); VZ.arrow(ctx, 9, 16, 9, yT + (n - 0.5) * bh, { color: C.amber, width: 2.25, head: 8 }); }
            var sx = x + tw + (nw ? 30 : 70);
            VZ.text(ctx, 'numbers that train', sx, 16, { size: 12.5, weight: 650, color: C.amber });
            VZ.text(ctx, commas(train), sx, 40, { size: 19, mono: true, weight: 700 });
            VZ.text(ctx, VZ.fmt(100 * train / ALL, n ? 1 : 4) + ' % of the model', sx, 63, { size: 12.5, color: C.dim });
            VZ.text(ctx, 'extra memory', sx, 98, { size: 12.5, weight: 650, color: C.dim });
            VZ.text(ctx, mem(train), sx, 120, { size: 17, mono: true, weight: 700 });
            VZ.text(ctx, 'the gradient passes', sx, 156, { size: 12.5, weight: 650, color: C.dim });
            VZ.text(ctx, n + (n === 1 ? ' block' : ' blocks'), sx, 178, { size: 17, weight: 700 });
          } });
      }
    },

    'w28-4': {
      week: 'w28', hash: 'imbalance', short: 'Precision, recall', title: 'Rare classes: precision and recall',
      points: [
        'With a <b>rare</b> class, accuracy misleads: always “fine” scores 0.90 and finds nothing.',
        '<b>Precision</b>, the share of flags that were right: \\({TP/(TP+FP)}\\). <b>Recall</b>, the share of complaints found: \\({TP/(TP+FN)}\\)',
        'Compare with the lazy program. Choose the <b>threshold</b> on validation data.'
      ],
      caption: '1,000 reviews, 100 complaints: move the two counts.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { tp: 60, fp: 30 },
          controls: [{ type: 'slider', key: 'tp', label: 'Complaints found', min: 0, max: 100, step: 1, value: 60, fmt: function (v) { return String(v); } },
                     { type: 'slider', key: 'fp', label: 'False flags', min: 0, max: 200, step: 1, value: 30, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var tp = st.tp, fp = st.fp, fn = 100 - tp, tn = 900 - fp, flags = tp + fp, p = flags ? tp / flags : 0, rec = tp / 100, lab = 76, cw = (s.w - lab - 8) / 2;
            VZ.text(ctx, 'flagged', lab + cw / 2, 14, { size: 12.5, weight: 650, align: 'center' }); VZ.text(ctx, 'not flagged', lab + cw * 1.5, 14, { size: 12.5, weight: 650, align: 'center' });
            [['complaint', C.rose, [['TP', tp, true], ['FN', fn, false]]], ['fine', C.green, [['FP', fp, false], ['TN', tn, true]]]].forEach(function (row, i) {
              var y = 27 + i * 40;
              VZ.text(ctx, row[0], lab - 8, y + 18, { size: 12.5, weight: 650, color: row[1], align: 'right' });
              row[2].forEach(function (q, j) { var x = lab + j * cw, c = q[2] ? C.green : C.rose; VZ.rrect(ctx, x + 2, y, cw - 4, 36, 7, { fill: VZ.mix(C.bg, c, 0.16), stroke: VZ.alpha(c, 0.55), width: 1.25 }); VZ.text(ctx, q[0], x + 10, y + 18.5, { size: 12, color: C.dim }); VZ.text(ctx, String(q[1]), x + cw / 2 + 8, y + 18.5, { size: 16, mono: true, weight: 700, align: 'center' }); });
            });
            [['precision', flags ? tp + ' / ' + flags + ' = ' + VZ.fmt(p, 2) : 'no flags yet'], ['recall', tp + ' / 100 = ' + VZ.fmt(rec, 2)]].forEach(function (q, i) {
              var y = 128 + i * 27;
              VZ.text(ctx, q[0], lab - 8, y, { size: 13, weight: 700, align: 'right' }); VZ.text(ctx, q[1], lab + 4, y, { size: 14, mono: true, weight: 700 });
            });
            VZ.line(ctx, 8, 176, s.w - 8, 176, { color: C.grid, width: 1 });
            VZ.text(ctx, 'accuracy ' + VZ.fmt((tp + tn) / 1000, 2), s.w / 2, 190, { size: 13, weight: 650, align: 'center' });
            VZ.text(ctx, 'always “fine”: 0.90', s.w / 2, 208, { size: 12.5, color: C.dim, align: 'center' });
          } });
      }
    },

    'w28-5': {
      week: 'w28', hash: 'forgetting', short: 'Forgetting', title: 'Catastrophic forgetting',
      points: [
        'A model can lose old abilities while it learns new ones. This is called <b>catastrophic forgetting</b>.',
        'The new task score cannot show it. Put the <b>old head</b> back and measure the <b>next-word loss</b>, before and after.',
        'Against it: <b>mix in old text</b>, freeze more of the body, or take smaller and fewer steps.'
      ],
      caption: 'Watch only the new task, then measure both skills: true results of the lesson notebook.',
      fig: function (el) {
        /* the lesson's runs: [how it was trained, next-word loss afterwards, accuracy on the new task] */
        var RUN = [['head only', 0.824, 0.813], ['last block, 3e-4', 0.827, 0.827], ['all layers, 3e-5', 0.824, 0.835], ['all layers, 3e-4', 0.989, 0.830], ['all layers, 3e-3', 2.004, 0.845], ['3e-3 + old text', 0.817, 0.878]], BEFORE = 0.824, MAX = 2.2;
        VZ.stage(el, { height: 220, testWidths: W, state: { m: 'both' },
          controls: [{ type: 'seg', key: 'm', label: 'Measure', options: [['new', 'new task only'], ['both', 'both skills']], value: 'both' }],
          draw: function (ctx, s, st) {
            var both = st.m === 'both', x0 = 6, lw = 108, gap = 10, cw = (s.w - x0 * 2 - lw - gap) / 2, xa = x0 + lw, xb = xa + cw + gap, vw = 40, bw = cw - vw;
            VZ.text(ctx, 'new task', xa, 13, { size: 12.5, weight: 700, color: C.green }); VZ.text(ctx, 'accuracy', xa, 30, { size: 12, color: C.dim });
            VZ.text(ctx, 'old skill', xb, 13, { size: 12.5, weight: 700, color: C.teal }); VZ.text(ctx, 'loss', xb, 30, { size: 12, color: C.dim });
            RUN.forEach(function (r, i) {
              if (!both && i === 5) return;   /* the cure comes after the five runs, as in the lesson */
              var y = 44 + i * 26, bad = r[1] > BEFORE + 0.02;
              VZ.text(ctx, r[0], x0, y + 8, { size: 12, weight: 650 });
              VZ.rrect(ctx, xa, y, bw, 16, 4, { fill: C.panel }); VZ.rrect(ctx, xa, y, bw * r[2], 16, 4, { fill: C.green });
              VZ.text(ctx, VZ.fmt(r[2], 3), xa + cw, y + 8.5, { size: 12, mono: true, weight: 700, align: 'right' });
              VZ.rrect(ctx, xb, y, bw, 16, 4, { fill: C.panel });
              if (!both) { VZ.text(ctx, '?', xb + cw - 10, y + 8.5, { size: 13, mono: true, weight: 700, color: C.dim, align: 'right' }); return; }
              VZ.rrect(ctx, xb, y, bw * Math.min(r[1], BEFORE) / MAX, 16, 4, { fill: C.teal });
              if (bad) VZ.rrect(ctx, xb + bw * BEFORE / MAX, y, bw * (r[1] - BEFORE) / MAX, 16, 3, { fill: C.rose });
              VZ.text(ctx, VZ.fmt(r[1], 2), xb + cw, y + 8.5, { size: 12, mono: true, weight: 700, align: 'right', color: bad ? C.rose : C.ink });
            });
            if (both) VZ.line(ctx, xb + bw * BEFORE / MAX, 41, xb + bw * BEFORE / MAX, 196, { color: C.white, width: 1.5, dash: [4, 4] });
            VZ.text(ctx, both ? 'dashed: loss before fine-tuning, 0.82' : 'the best of the five has 0.845: ship it?', s.w / 2, 208, { size: 12.5, align: 'center', color: both ? C.dim : C.ink });
          } });
      }
    }
  };
})());
