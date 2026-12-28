/* Recaps of Industry week 41: LLM product and system design.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'i41-1'  requirements and success metrics
     'i41-2'  model selection
     'i41-3'  build vs buy vs fine-tune
     'i41-4'  reference architectures
     'i41-5'  cost and latency budgets
   Entry: { week: 'i41', hash: section id in lessons/i41-system-design.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function thou(v) { return Math.round(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  function pct(v, d) { return VZ.fmt(100 * v, d || 0) + '\u00a0%'; }
  /* the example prices of the lesson, in dollars for a million tokens, and the dollars of one call */
  var PRICE = { strong: { i: 4, o: 16 }, small: { i: 0.4, o: 1.6 } };
  function cost(m, i, o) { return (i * PRICE[m].i + o * PRICE[m].o) / 1e6; }
  var CS = cost('strong', 1800, 250), CM = cost('small', 1800, 250), DAY = 20000, DAYS = 30, LIMIT = 4000;

  /* the 600 example requests of "Two models, one router": difficulty, and the error of the router's guess */
  var R = VZ.rng(41), D = [], E = [];
  for (var i = 0; i < 600; i++) { D.push(Math.pow(R(), 1.3)); E.push(R.normal()); }
  function toStrong(i, th) { return D[i] + 0.1 * E[i] > th; }
  function qSmall(d) { return 0.97 - 0.75 * Math.pow(d, 1.5); }
  function qStrong(d) { return 0.98 - 0.28 * d * d; }
  function route(th) {
    var q = 0, k = 0, j;
    for (j = 0; j < 600; j++) { var u = toStrong(j, th); q += u ? qStrong(D[j]) : qSmall(D[j]); if (u) k++; }
    return { q: q / 600, k: k / 600, c: 1000 * (k * CS + (600 - k) * CM) / 600 };
  }
  var ALLS = route(9), ALLL = route(-9);

  /* the monthly bill of the boxes, as "One box, one requirement" computes it: 0 to 5 boxes added.
     70 of 100 go to the small model, 30 need a lookup, and the shop costs 900 dollars a month */
  function month(k) {
    var inp = 300 + (k >= 1 ? 1500 : 0), pS = k >= 2 ? 0.3 : 1, look = k >= 3 ? 0.3 : 0, c = k >= 2 ? cost('small', 200, 5) : 0;
    [['strong', pS], ['small', 1 - pS]].forEach(function (m) { c += m[1] * (cost(m[0], inp, 250) + look * cost(m[0], inp, 30)); });
    return c * DAY * DAYS + 30 * DAYS;
  }
  var BOXES = [['one prompt, one model', 'the start'], ['+ help-page search', 'our rules'], ['+ router, small model', 'the bill'],
    ['+ order lookup', 'my order?'], ['+ support staff', 'a refund'], ['+ logs and fallback', 'a bad day']];

  /* the five numbers of the receipt: what is asked, the wish, the number */
  var FIVE = [['right answers', 'good', 'at least 90\u00a0%'], ['first word', 'quick', 'within 1.5 s'], ['whole answer', 'quick', 'within 8 s'],
    ['cost a month', 'not too high', '4,000 dollars'], ['questions a day', 'many', '20,000']];

  return {
    'i41-1': {
      week: 'i41', hash: 'requirements', short: 'Harbor\u2019s five numbers', title: 'Harbor, and a number for each wish',
      points: [
        '<b>Harbor</b> is a shop that sells camping gear on the internet. <b>We invented it.</b> It wants an AI assistant on its help page.',
        '\u201cAdd an AI assistant\u201d is only a wish. So Harbor writes a <b>number</b> for each wish. A wish without a number cannot fail.',
        'Five numbers stay until the end. A design gets a tick when it keeps a number, and a cross when it breaks it.'
      ],
      caption: 'Switch between the wish and the number. Only a number can be checked.',
      fig: function (el) {
        VZ.stage(el, { height: 208, testWidths: W, state: { how: 'num' },
          controls: [{ type: 'seg', key: 'how', label: '', options: [['wish', 'the wish'], ['num', 'the number']] }],
          draw: function (ctx, s, st) {
            ctx.translate(0, 3);
            var M = 8, num = st.how === 'num';
            VZ.text(ctx, 'Harbor asks for', M, 12, { size: 13, weight: 700 });
            VZ.text(ctx, num ? 'can be checked' : 'cannot be checked', s.w - M, 12, { size: 12, weight: 700, align: 'right', color: num ? C.green : C.rose });
            FIVE.forEach(function (r, j) {
              var y = 24 + j * 31;
              VZ.rrect(ctx, M, y, s.w - 2 * M, 27, 6, { fill: C.panel });
              VZ.text(ctx, r[0], M + 8, y + 14, { size: 12, color: C.dim });
              VZ.text(ctx, num ? r[2] : r[1], s.w - M - 34, y + 14, { size: 13, weight: 700, align: 'right', color: num ? C.ink : C.dim });
              VZ.rrect(ctx, s.w - M - 24, y + 5, 17, 17, 3, { stroke: C.dim, width: 1.25 });
            });
            VZ.text(ctx, num ? 'times: for 95 of 100 requests' : 'who decides what \u201cquick\u201d is?', M, 191, { size: 12, color: C.dim });
          } });
      }
    },

    'i41-2': {
      week: 'i41', hash: 'routing', short: 'Router', title: 'A router picks the model',
      points: [
        'A <b>router</b> guesses how hard a request is, before any model answers it. Only the hard ones go to the <span class="k k-w">strong model</span>.',
        'Look for the <b>cheapest model that is good enough</b>, not the best. One request costs the <span class="k k-t">small model</span> a tenth as much.',
        'Compare a router with <b>a coin</b> that sends the same share without looking. A router is worth something only if it beats the coin.'
      ],
      caption: 'Move the threshold. The router only guesses, so some requests land on the wrong side.',
      fig: function (el) {
        VZ.stage(el, { height: 210, testWidths: W, state: { th: 0.6 },
          controls: [{ type: 'slider', key: 'th', label: 'Threshold', min: 0, max: 1, step: 0.01, value: 0.6, fmt: function (v) { return VZ.fmt(v, 2); } }],
          draw: function (ctx, s, st) {
            ctx.translate(0, 5);
            var M = 10, X = function (d) { return M + d * (s.w - 2 * M); }, v = route(st.th), j;
            VZ.circle(ctx, M + 4, 10, 3.5, { fill: C.teal });
            VZ.text(ctx, 'small', M + 12, 10, { size: 12, color: C.teal, weight: 700 });
            VZ.rrect(ctx, M + 60, 6.5, 7, 7, 0, { fill: C.amber });
            VZ.text(ctx, 'strong model', M + 72, 10, { size: 12, color: C.amber, weight: 700 });
            for (j = 0; j < 600; j += 3) {
              var x = X(D[j]), y = 26 + (j * 37) % 61;
              if (toStrong(j, st.th)) VZ.rrect(ctx, x - 2.5, y - 2.5, 5, 5, 0, { fill: C.amber }); else VZ.circle(ctx, x, y, 2.5, { fill: C.teal });
            }
            VZ.line(ctx, X(st.th), 20, X(st.th), 92, { color: C.white, width: 2, dash: [5, 4] });
            VZ.text(ctx, 'easy', M, 100, { size: 12, color: C.dim });
            VZ.text(ctx, 'hard', s.w - M, 100, { size: 12, color: C.dim, align: 'right' });
            [['to the strong model', pct(v.k), C.amber], ['right, with the router', pct(v.q, 1), C.ink],
             ['right, with a coin', pct(ALLS.q + (ALLL.q - ALLS.q) * v.k, 1), C.dim], ['cost of 1,000 requests', '$' + VZ.fmt(v.c, 2), C.ink]].forEach(function (r, i) {
              var y = 124 + i * 22;
              VZ.text(ctx, r[0], M, y, { size: 12.5, color: C.dim });
              VZ.text(ctx, r[1], s.w - M, y, { size: 13, mono: true, weight: 700, align: 'right', color: r[2] });
            });
          } });
      }
    },

    'i41-4': {
      week: 'i41', hash: 'architectures', short: 'Smallest design', title: 'One box, one requirement',
      points: [
        'The <b>architecture</b> is the drawing of the parts around the model. Start with the smallest: one prompt, one answer.',
        '<b>Each requirement must ask for its own box.</b> Every box adds cost, delay and a new way to fail.',
        'A <b>fallback</b> is a simpler path for when the main path fails. At Harbor, if no model answers, the program shows the search results.'
      ],
      caption: 'Add one box after the other. Watch the bill of the month.',
      fig: function (el) {
        VZ.stage(el, { height: 218, testWidths: W, state: { k: 0 },
          controls: [{ type: 'slider', key: 'k', label: 'Boxes added', min: 0, max: 5, step: 1, value: 0, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var M = 8, bw = s.w - 2 * M, m = month(st.k), ok = m <= LIMIT, col = ok ? C.green : C.rose, sc = bw / 8000;
            BOXES.forEach(function (b, i) {
              var y = 8 + i * 22, on = i <= st.k;
              VZ.rrect(ctx, M, y, bw, 19, 5, on ? { fill: C.panel, stroke: i === st.k ? C.white : null, width: 1.25 } : { stroke: C.grid, width: 1 });
              VZ.text(ctx, b[0], M + 7, y + 10, { size: 12, weight: on ? 700 : 500, color: on ? C.ink : C.dim, alpha: on ? 1 : 0.7 });
              VZ.text(ctx, b[1], s.w - M - 7, y + 10, { size: 12, color: C.dim, align: 'right', alpha: on ? 1 : 0.7 });
            });
            VZ.text(ctx, 'a month: $' + thou(m), M, 153, { size: 14, weight: 700, color: col });
            VZ.text(ctx, ok ? 'inside the limit' : 'over the limit', s.w - M, 153, { size: 12, weight: 700, color: col, align: 'right' });
            VZ.rrect(ctx, M, 164, bw, 14, 4, { fill: C.panel });
            VZ.rrect(ctx, M, 164, m * sc, 14, 4, { fill: col });
            VZ.line(ctx, M + LIMIT * sc, 160, M + LIMIT * sc, 182, { color: C.white, width: 2, dash: [4, 3] });
            VZ.text(ctx, 'limit $4,000', M + LIMIT * sc, 191, { size: 12, weight: 700, align: 'center' });
            VZ.text(ctx, 'example prices', s.w - M, 205, { size: 11.5, color: C.dim, align: 'right' });
          } });
      }
    },

    'i41-5': {
      week: 'i41', hash: 'cost', short: 'Cost and time', title: 'Cost and time budgets',
      points: [
        'Cost is <b>tokens × price × requests</b>. Example prices for a million tokens: <span class="k k-w">strong model</span> 4 dollars in, 16 out. <span class="k k-t">Small</span>: a tenth.',
        'Promise a time for <b>95 of 100 requests</b> (the <b>p95</b>), not for the average. An average hides the slow requests.',
        'In the busiest hour 1.16 requests arrive a second, and each stays 6 seconds: about <b>7 at once</b>. Buy more room than that.'
      ],
      caption: 'Each request has 1,800 tokens in and 250 out. Move the share of the strong model.',
      fig: function (el) {
        VZ.stage(el, { height: 180, testWidths: W, state: { m: 1 },
          controls: [{ type: 'slider', key: 'm', label: 'Strong model', min: 0, max: 1, step: 0.05, value: 1, fmt: function (v) { return pct(v); } }],
          draw: function (ctx, s, st) {
            ctx.translate(0, 4);
            var M = 8, bw = s.w - 2 * M, one = st.m * CS + (1 - st.m) * CM, day = DAY * one + 30, mon = DAYS * day;
            var ok = mon <= LIMIT, col = ok ? C.green : C.rose, sc = bw / 8000;
            VZ.text(ctx, 'one request, on average', M, 12, { size: 12, color: C.dim });
            VZ.text(ctx, '$' + VZ.fmt(one, 6).replace(/0{1,2}$/, ''), s.w - M, 12, { size: 13, mono: true, weight: 700, align: 'right' });
            VZ.text(ctx, 'one day, with $30 for the shop', M, 34, { size: 12, color: C.dim });
            VZ.text(ctx, '$' + VZ.fmt(day, 2), s.w - M, 34, { size: 13, mono: true, weight: 700, align: 'right' });
            VZ.text(ctx, '30 days: $' + thou(mon), M, 64, { size: 15, weight: 700, color: col });
            VZ.text(ctx, ok ? 'inside the limit' : 'over the limit', s.w - M, 64, { size: 12, weight: 700, color: col, align: 'right' });
            VZ.rrect(ctx, M, 78, bw, 20, 4, { fill: C.panel });
            VZ.rrect(ctx, M, 78, mon * sc, 20, 4, { fill: col });
            VZ.line(ctx, M + LIMIT * sc, 74, M + LIMIT * sc, 103, { color: C.white, width: 2, dash: [4, 3] });
            VZ.text(ctx, 'limit $4,000', M + LIMIT * sc, 114, { size: 12, weight: 700, align: 'center' });
            VZ.line(ctx, M, 130, s.w - M, 130, { color: C.grid, width: 1 });
            VZ.text(ctx, 'at once: 1.16 × 6 s ≈ 7 requests', M, 147, { size: 12.5, weight: 700, color: C.blue });
            VZ.text(ctx, 'example prices', M, 164, { size: 11.5, color: C.dim });
          } });
      }
    }
  };
})());
