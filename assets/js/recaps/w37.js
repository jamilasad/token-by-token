/* Recaps of Week 37: Embeddings and semantic search.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w37-1'  sentence embeddings
     'w37-2'  contrastive learning
     'w37-3'  nearest-neighbor search and HNSW
     'w37-4'  bi-encoders and rerankers
     'w37-5'  recall@k, MRR and nDCG
   Entry: { week: 'w37', hash: section id in lessons/w37-semantic-search.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* "Many arrows, one arrow": the made-up token arrows of request A, of B and C, and of one padding place */
  var REF = [1.0, 2.2], PLEASE = [1.4, 0.6], MONEY = [0.8, 2.0], BACK = [1.2, 1.0], APP = [-1.6, 1.0], CRASH = [-2.0, 0.6], PAD = [-1.0, -0.2], EMPTY = 4;
  function meanA(p) { return VZ.scale(VZ.add(VZ.add(REF, PLEASE), VZ.scale(PAD, p)), 1 / (2 + p)); }
  var MB = VZ.scale(VZ.add(MONEY, BACK), 0.5), MC = VZ.scale(VZ.add(APP, CRASH), 0.5);
  function num(v, d) { return VZ.fmt(v, d == null ? 2 : d).replace('-', '−'); }

  /* "Which document is mine?": the row of request 1, “How do I get my money back?” */
  var ROW = [['Refunds', 0.8], ['Parcels', 0.6], ['Passwords', 0.1]];

  /* "Walk from neighbor to neighbor": the 90 vectors of the simulator, its bottom layer only (nearest 4 linked),
     and its first query. The walk starts at vector 0. */
  function dist2(p, q) { return (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]); }
  var PTS = (function () { var r = VZ.rng(31), o = [], tries = 0; while (o.length < 90) { var p = [0.03 + r() * 0.94, 0.05 + r() * 0.9]; if (tries++ > 6000 || o.every(function (q) { return dist2(p, q) > 0.0036; })) o.push(p); } return o; })();
  var LINK = (function () {
    var g = PTS.map(function () { return {}; });
    PTS.forEach(function (p, i) { VZ.range(90).filter(function (j) { return j !== i; }).sort(function (a, b) { return dist2(p, PTS[a]) - dist2(p, PTS[b]); }).slice(0, 4).forEach(function (j) { g[i][j] = g[j][i] = 1; }); });
    return g.map(function (o) { return Object.keys(o).map(Number); });
  })();
  var Q = (function () { var r = VZ.rng(55), q; do { q = [0.05 + r() * 0.9, 0.08 + r() * 0.84]; } while (dist2(q, PTS[0]) < 0.12); return q; })();
  var NEAREST = VZ.range(90).sort(function (a, b) { return dist2(PTS[a], Q) - dist2(PTS[b], Q); })[0];
  /* one entry for each press: where the walk is, what it compared, whether it has stopped */
  var WALK = (function () {
    var at = 0, seen = { 0: 1 }, out = [{ at: 0, seen: { 0: 1 }, count: 1, moves: 0, path: [0], over: false }], path = [0], over = false;
    while (!over) {
      LINK[at].forEach(function (j) { seen[j] = 1; });
      var best = LINK[at].slice().sort(function (i, j) { return dist2(PTS[i], Q) - dist2(PTS[j], Q); })[0];
      if (dist2(PTS[best], Q) < dist2(PTS[at], Q)) { at = best; path = path.concat(at); } else over = true;
      var copy = {}; Object.keys(seen).forEach(function (k) { copy[k] = 1; });
      out.push({ at: at, seen: copy, count: Object.keys(copy).length, moves: path.length - 1, path: path, over: over });
    }
    return out;
  })();

  /* "Two stages": the five help articles and the two small stand-ins of the simulator */
  var MEAN = { ship: 'send', 'package': 'parcel' }, SMALL = ['a', 'from', 'to'];
  var QUERY = 'ship a package from Rome to Oslo';
  var DOCS = ['send a parcel from Oslo to Rome', 'send a parcel from Rome to Oslo', 'track a parcel from Rome to Oslo', 'send a letter from Rome to Paris', 'cancel a parcel from Lima to Oslo'];
  function senses(t) { return t.split(' ').filter(function (w) { return SMALL.indexOf(w) < 0; }).map(function (w) { return MEAN[w] || w; }); }
  var ART = (function () {
    var qs = senses(QUERY), all = qs.slice();
    DOCS.forEach(function (t) { senses(t).forEach(function (m) { if (all.indexOf(m) < 0) all.push(m); }); });
    function pile(t) { var s = senses(t); return all.map(function (m) { return s.filter(function (x) { return x === m; }).length; }); }
    return DOCS.map(function (t, i) {
      var ds = senses(t), at = qs.map(function (m) { return ds.indexOf(m); }), have = at.filter(function (p) { return p >= 0; }).length, right = 0;
      for (var j = 0; j < 3; j++) if (at[j] >= 0 && at[j + 1] > at[j]) right++;
      return { id: 'D' + (i + 1), text: t, one: VZ.cosine(pile(QUERY), pile(t)), two: have / 4 + right / 3 };
    });
  })();
  var FIRST = VZ.range(5).sort(function (a, b) { return ART[b].one - ART[a].one || a - b; });
  var SECOND = FIRST.slice(0, 3).sort(function (a, b) { return ART[b].two - ART[a].two; }).concat(FIRST.slice(3));

  /* "Score a ranking": the grades of the eight documents A to H */
  var G = [0, 2, 0, 0, 1, 0, 2, 0];
  function dcg(g) { return g.reduce(function (s, v, i) { return s + v / Math.log2(i + 2); }, 0); }

  return {
    'w37-1': {
      week: 'w37', hash: 'pooling', short: 'Text to arrow', title: 'One arrow for a whole text',
      points: [
        'A <b>sentence embedding</b> is one vector for a whole text. <b>Pooling</b> makes it from the token vectors, for example as their average.',
        'After training, texts with a similar meaning get arrows that point the same way. <b>Semantic search</b> returns the texts whose arrows are nearest.',
        'Leave the <b>padding</b>, the empty places of a batch, out of the average. If not, short texts end up in the wrong place.'
      ],
      caption: 'Count the padding by mistake, and see where the arrow of request A goes.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { pad: false },
          controls: [{ type: 'toggle', key: 'pad', label: 'Count the padding too', value: false }],
          draw: function (ctx, s, st) {
            var p = st.pad ? EMPTY : 0, m = meanA(p), M = 8;
            var u = Math.min((s.w - 2 * M) / 4.7, 56), ox = s.w / 2 + 0.1 * u, oy = 152;
            function X(v) { return ox + v[0] * u; }
            function Y(v) { return oy - v[1] * u; }
            function arr(v, col, wd, a, dash) { VZ.arrow(ctx, X([0, 0]), oy, X(v), Y(v), { color: col, width: wd, head: wd > 3 ? 11 : 7, alpha: a, dash: dash }); }
            VZ.line(ctx, ox - 2.2 * u, oy, ox + 2.2 * u, oy, { color: C.axis });
            VZ.text(ctx, 'A, “refund please”: ' + '(' + num(m[0]) + ', ' + num(m[1]) + ')', M, 15, { size: 12.5, weight: 700, color: st.pad ? C.rose : C.blue });
            arr(REF, C.blue, 1.6, 0.55); arr(PLEASE, C.blue, 1.6, 0.55);
            arr(MB, C.violet, 3.6, 1); arr(MC, C.violet, 3.6, 1);
            if (st.pad) { arr(PAD, C.dim, 1.6, 1, [4, 3]); VZ.text(ctx, 'padding ×4', X(PAD) - 2, Y(PAD) + 10, { size: 12, color: C.dim, align: 'center' }); }
            arr(m, st.pad ? C.rose : C.blue, 4.2, 1);
            VZ.text(ctx, 'A', X(m) + (st.pad ? -2 : 11), Y(m) + (st.pad ? -12 : 2), { size: 13, weight: 700, color: st.pad ? C.rose : C.blue, align: 'center' });
            VZ.text(ctx, 'B', X(MB) - 8, Y(MB) - 10, { size: 13, weight: 700, color: C.violet, align: 'center' });
            VZ.text(ctx, 'C', X(MC) - 11, Y(MC), { size: 13, weight: 700, color: C.violet, align: 'center' });
            var cb = VZ.cosine(m, MB), cc = VZ.cosine(m, MC);
            [['B “money back”', cb, cb > cc], ['C “app crashes”', cc, cc > cb]].forEach(function (r, i) {
              var y = 188 + i * 18, col = r[2] ? (i ? C.rose : C.green) : C.ink;
              VZ.text(ctx, 'cosine with ' + r[0], M, y, { size: 12.5, color: C.violet });
              VZ.text(ctx, num(r[1]), s.w - M, y, { size: 13, mono: true, weight: 700, align: 'right', color: col });
            });
          } });
      }
    },

    'w37-2': {
      week: 'w37', hash: 'contrastive', short: 'Which is mine?', title: 'Contrastive learning',
      points: [
        '<b>Contrastive learning</b> uses pairs that belong together. It pulls the two texts of a pair together, and pushes the other texts apart.',
        'Each <span class="k k-x">request</span> asks: which <span class="k k-b">document</span> of this batch is mine? The other documents are the <b>negatives</b>, and they are free.',
        'A softmax turns the similarities, divided by the <b>temperature</b> \\(\\tau\\), into shares. The loss is minus the logarithm of the right share.'
      ],
      caption: 'Move the temperature. A low one gives almost everything to the nearest document.',
      fig: function (el) {
        VZ.stage(el, { height: 194, testWidths: W, state: { tau: 0.2 },
          controls: [{ type: 'slider', key: 'tau', label: 'Temperature τ', min: 0.05, max: 1, step: 0.01, value: 0.2, fmt: function (v) { return VZ.fmt(v, 2); } }],
          draw: function (ctx, s, st) {
            var M = 8, P = VZ.softmax(ROW.map(function (r) { return r[1]; }), st.tau), bx = 134, bw = s.w - bx - M - 46;
            VZ.text(ctx, '“How do I get my money back?”', M, 15, { size: 13, weight: 700, color: C.blue });
            VZ.text(ctx, 'document', M, 38, { size: 12, color: C.dim });
            VZ.text(ctx, 'similarity', bx - 10, 38, { size: 12, color: C.dim, align: 'right' });
            VZ.text(ctx, 'share', s.w - M, 38, { size: 12, color: C.dim, align: 'right' });
            ROW.forEach(function (r, i) {
              var y = 52 + i * 32, col = i ? C.rose : C.green;
              VZ.text(ctx, r[0], M, y + 11, { size: 13, weight: i ? 600 : 700, color: C.violet });
              VZ.text(ctx, VZ.fmt(r[1], 1), bx - 14, y + 11, { size: 12.5, mono: true, align: 'right' });
              VZ.rrect(ctx, bx, y + 2, bw, 18, 4, { fill: C.panel });
              if (P[i] > 0.004) VZ.rrect(ctx, bx, y + 2, Math.max(2, bw * P[i]), 18, 4, { fill: col });
              VZ.text(ctx, VZ.fmt(P[i], 3), s.w - M, y + 11, { size: 12.5, mono: true, weight: 700, align: 'right' });
            });
            VZ.line(ctx, M, 152, s.w - M, 152, { color: C.axis });
            VZ.text(ctx, 'loss = −ln ' + VZ.fmt(P[0], 3) + ' = ' + VZ.fmt(-Math.log(P[0]), 2), M, 172, { size: 13.5, mono: true, weight: 700, color: C.rose });
          } });
      }
    },

    'w37-3': {
      week: 'w37', hash: 'graphs', short: 'Graph search', title: 'Walk from neighbor to neighbor',
      points: [
        '<b>Graph search</b> links each vector to a few near neighbors. It looks at the neighbors, and moves to the one closest to the <span class="k k-x">query</span>.',
        'It stops when no neighbor is closer. It is fast, but it can stop at a vector that is <b>not</b> the nearest.',
        '<b>HNSW</b> adds layers: long steps on a layer with few vectors first, then short ones. This crosses the map in fewer moves.'
      ],
      caption: 'Press Next move until the walk stops. This map has one layer only.',
      fig: function (el) {
        VZ.stage(el, { height: 212, testWidths: W, state: { n: 0 },
          controls: [
            { type: 'button', label: 'Next move ▸', primary: true, testClicks: 8, when: function (st) { return !WALK[st.n].over; }, onClick: function (st) { if (st.n < WALK.length - 1) st.n++; } },
            { type: 'button', label: 'Start again', when: function (st) { return WALK[st.n].over; }, onClick: function (st) { st.n = 0; } }
          ],
          draw: function (ctx, s, st) {
            var w = WALK[st.n], ms = Math.min(196, s.w - 100), x0 = Math.max(4, (s.w - ms - 96) / 2), y0 = (212 - ms) / 2;
            function u(v) { return x0 + 5 + v[0] * (ms - 10); }
            function v(p) { return y0 + 5 + (1 - p[1]) * (ms - 10); }
            VZ.rrect(ctx, x0, y0, ms, ms, 9, { fill: C.panel, alpha: 0.6 });
            LINK.forEach(function (l, i) { l.forEach(function (j) { if (i < j) VZ.line(ctx, u(PTS[i]), v(PTS[i]), u(PTS[j]), v(PTS[j]), { color: C.axis, width: 0.8 }); }); });
            PTS.forEach(function (p, i) { VZ.rrect(ctx, u(p) - 2.5, v(p) - 2.5, 5, 5, 1.5, { fill: w.seen[i] ? C.amber : C.violet }); });
            for (var i = 1; i < w.path.length; i++) { var a = PTS[w.path[i - 1]], b = PTS[w.path[i]]; VZ.arrow(ctx, u(a), v(a), u(b), v(b), { color: C.white, width: 2.4, head: 7 }); }
            VZ.circle(ctx, u(PTS[w.at]), v(PTS[w.at]), 7, { stroke: C.white, width: 2.2 });
            if (w.over) VZ.circle(ctx, u(PTS[NEAREST]), v(PTS[NEAREST]), 8, { stroke: C.rose, width: 2.6 });
            var qx = u(Q), qy = v(Q);
            VZ.line(ctx, qx - 7, qy, qx + 7, qy, { color: C.blue, width: 3 }); VZ.line(ctx, qx, qy - 7, qx, qy + 7, { color: C.blue, width: 3 });
            var tx = x0 + ms + 10;
            VZ.text(ctx, '+ query', tx, 18, { size: 12.5, weight: 700, color: C.blue });
            VZ.text(ctx, 'compared', tx, 48, { size: 12, color: C.amber });
            VZ.text(ctx, w.count + ' of 90', tx, 66, { size: 14, mono: true, weight: 700, color: C.amber });
            VZ.text(ctx, 'moves', tx, 92, { size: 12, color: C.dim });
            VZ.text(ctx, String(w.moves), tx, 110, { size: 14, mono: true, weight: 700 });
            if (w.over) {
              ['stopped:', 'the rose', 'ring is', 'nearer'].forEach(function (t, i) { VZ.text(ctx, t, tx, 140 + i * 16, { size: 12.5, weight: 700, color: C.rose }); });
            }
          } });
      }
    },

    'w37-4': {
      week: 'w37', hash: 'rerank', short: 'Two stages', title: 'Find fast, then read with care',
      points: [
        'First stage, a <b>bi-encoder</b>: it encodes query and document separately. It is fast, so it can find a short list among very many documents.',
        'Second stage, a <b>reranker</b>: it reads the query and one document <b>together</b>. It sees word order, and it sorts the short list.',
        'The reranker cannot bring back a document that the first stage dropped.'
      ],
      caption: 'Switch the stage. D1 and D2 are opposite trips with the same words.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { stage: 'one' },
          controls: [{ type: 'seg', key: 'stage', label: '', options: [['one', 'First stage'], ['two', 'Second stage']] }],
          draw: function (ctx, s, st) {
            var M = 8, two = st.stage === 'two', order = two ? SECOND : FIRST;
            VZ.text(ctx, '“' + QUERY + '”', M, 15, { size: 13, weight: 700, color: C.blue });
            VZ.text(ctx, two ? 'reads query and article together' : 'compares one vector with another', M, 35, { size: 12, color: C.dim });
            order.forEach(function (d, i) {
              var a = ART[d], inn = i < 3, y = 47 + i * 31 + (inn ? 0 : 16), win = two && i === 0;
              VZ.rrect(ctx, M - 4, y, s.w - 2 * M + 8, 27, 6, { fill: C.panel, stroke: win ? C.green : null, width: 1.8, alpha: inn ? 1 : 0.5 });
              VZ.text(ctx, a.id, M + 2, y + 14, { size: 12, mono: true, weight: 700, color: win ? C.green : C.violet });
              VZ.text(ctx, a.text, M + 24, y + 14, { size: 11.5, color: inn ? C.ink : C.dim });
              VZ.text(ctx, VZ.fmt(two && inn ? a.two : a.one, 2), s.w - M - 1, y + 14, { size: 12, mono: true, weight: 700, align: 'right', color: !inn ? C.dim : win ? C.green : two ? C.amber : C.violet });
            });
            VZ.text(ctx, two ? 'not on the short list: never read' : 'short list: the best three', M, 147, { size: 11.5, color: C.amber });
          } });
      }
    },

    'w37-5': {
      week: 'w37', hash: 'metrics', short: 'Score a ranking', title: 'Three numbers for a ranking',
      points: [
        '<b>Recall@k</b> asks: was it found? It is the share of all relevant documents that stands in the first \\(k\\) places.',
        '<b>Reciprocal rank</b> asks: how soon does the first good one come? It is 1 divided by its place. Its average over many questions is <b>MRR</b>.',
        '<b>nDCG@k</b> asks: how good is the whole order? Better grades and higher places count more. The best order scores 1.'
      ],
      caption: 'Move k, the number of places that the reader sees. Green dots are grades.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { k: 4 },
          controls: [{ type: 'slider', key: 'k', label: 'k', min: 1, max: 8, step: 1, value: 4, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var M = 8, k = st.k, cw = (s.w - 2 * M) / 8, top = G.slice(0, k), ideal = G.slice().sort(function (a, b) { return b - a; }).slice(0, k);
            var found = top.filter(Boolean).length, first = G.findIndex(function (g) { return g > 0; }) + 1, d = dcg(top), id = dcg(ideal);
            G.forEach(function (g, i) {
              var cx = M + (i + 0.5) * cw, inn = i < k, col = g ? C.green : C.violet;
              VZ.rrect(ctx, cx - 12, 9, 24, 24, 4, { fill: col, alpha: inn ? 1 : 0.35 });
              VZ.text(ctx, 'ABCDEFGH'.charAt(i), cx, 21.5, { size: 12, weight: 700, align: 'center', color: inn ? VZ.on(col) : C.ink });
              VZ.range(g).forEach(function (q) { VZ.circle(ctx, cx + (q - (g - 1) / 2) * 11, 43, 4, { fill: C.green, alpha: inn ? 1 : 0.4 }); });
              VZ.text(ctx, String(i + 1), cx, 59, { size: 11.5, mono: true, color: C.dim, align: 'center' });
            });
            var cut = M + k * cw;
            VZ.line(ctx, cut, 5, cut, 67, { color: C.ink, width: 2, dash: [5, 4] });
            [['recall@' + k, 'was it found?', found + ' ÷ 3 = ' + VZ.fmt(found / 3, 2)],
             ['reciprocal rank', 'how soon is the first good one?', '1 ÷ ' + first + ' = ' + VZ.fmt(1 / first, 2)],
             ['nDCG@' + k, 'how good is the whole order?', VZ.fmt(d, 2) + ' ÷ ' + VZ.fmt(id, 2) + ' = ' + VZ.fmt(d / id, 2)]].forEach(function (r, j) {
              var y = 75 + j * 48;
              VZ.rrect(ctx, M - 4, y, s.w - 2 * M + 8, 42, 6, { fill: C.panel });
              VZ.text(ctx, r[0], M + 3, y + 13, { size: 13, weight: 700 });
              VZ.text(ctx, r[1], M + 3, y + 30, { size: 12, color: C.dim });
              VZ.text(ctx, r[2], s.w - M - 3, y + 13, { size: 12.5, mono: true, weight: 700, align: 'right', color: C.amber });
            });
          } });
      }
    }
  };
})());
