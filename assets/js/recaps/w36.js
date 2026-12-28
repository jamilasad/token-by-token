/* Recaps of Week 36: Prompting as programming.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w36-1'  anatomy of a prompt
     'w36-2'  zero-shot and few-shot
     'w36-3'  step-by-step reasoning
     'w36-4'  structured output and schemas
     'w36-5'  testing prompts
   Entry: { week: 'w36', hash: section id in lessons/w36-prompting.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function pct(v) { return Math.round(100 * v) + '\u00a0%'; }

  /* "Build a prompt, part by part": the cards of the prompt. For each part that is taken away, the answer of the
     stand-in model and what the program can do with it (computed with the rules of the simulator) */
  var PARTS = [
    ['role', 'violet', 'You sort messages for a help desk.'],
    ['labels', 'violet', 'billing, shipping, technical'],
    ['format', 'violet', 'JSON with category, order_id'],
    ['example', 'teal', 'missing parcel, money: shipping'],
    ['context', 'amber', 'open order: 1042'],
    ['message', 'amber', 'My parcel is late. I want a refund.']
  ];
  var AWAY = ['nothing', 'role', 'labels', 'format', 'example', 'context'];
  var OUT = [
    ['{"category": "shipping", "order_id": 1042}', true, 'The program can use it.', 'All parts are there.'],
    ['{"category": "shipping", "order_id": 1042}', true, 'Still works here.', 'A real model often does better with a role.'],
    ['{"category": "shipping", "order_id": 1042}', true, 'Still works here.', 'The example already shows a label.'],
    ['Category: shipping', false, 'Cannot read it.', 'The answer is not JSON.'],
    ['{"category": "billing", "order_id": 1042}', false, 'Wrong team.', 'Late parcels go to shipping.'],
    ['{"category": "shipping", "order_id": null}', false, 'No order number.', 'The prompt never gave it.']
  ];

  /* "More examples, and which examples": the toy learner of the section, with the same seeds */
  var CURVE = null, KS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
  function curve() {
    if (CURVE) return CURVE;
    var CEN = [[-1, -0.6], [1.05, -0.5], [0.05, 1.1]], SD = 0.85;
    function pt(q, c) { var x = CEN[c][0] + q.normal() * SD; return { c: c, x: x, y: CEN[c][1] + q.normal() * SD }; }
    var q0 = VZ.rng(8), TEST = [], i;
    for (i = 0; i < 300; i++) TEST.push(pt(q0, i % 3));
    function vote(ex, x, y) {
      var d0 = 1e9, d1 = 1e9, d2 = 1e9, a = 0, b = 0, c = 0;
      for (var j = 0; j < ex.length; j++) {
        var e = ex[j], dx = e.x - x, dy = e.y - y, d = dx * dx + dy * dy;
        if (d < d0) { d2 = d1; c = b; d1 = d0; b = a; d0 = d; a = e.c; }
        else if (d < d1) { d2 = d1; c = b; d1 = d; b = e.c; }
        else if (d < d2) { d2 = d; c = e.c; }
      }
      return b === c ? b : a;
    }
    var q = VZ.rng(3);
    CURVE = KS.map(function (k) {
      var list = [];
      for (var p = 0; p < 200; p++) {
        var ex = [], n = 0, m, t;
        for (t = 0; t < 3; t++) for (m = 0; m < k; m++) ex.push(pt(q, t));
        for (m = 0; m < 300; m++) if (vote(ex, TEST[m].x, TEST[m].y) === TEST[m].c) n++;
        list.push(n / 300);
      }
      list.sort(function (x, y) { return x - y; });
      return [VZ.mean(list), list[20], list[179]];
    });
    return CURVE;
  }

  /* "Is the new prompt better?": A is right in 80 of 100 cases, B in 83 */
  var NS = [10, 20, 50, 100, 200, 500, 1000, 2000];
  function typical(n) { return 100 * Math.sqrt((0.8 * 0.2 + 0.83 * 0.17) / n); }

  return {
    'w36-1': {
      week: 'w36', hash: 'anatomy', short: 'Prompt parts', title: 'The parts of a prompt',
      points: [
        'A <b>prompt</b> is the text that you give the model. It tells what the model cannot know: labels, format, your rules and the data of this request.',
        '<b>System instructions</b> are the role and the lasting rules. The other parts: context, examples, the request, the output format.',
        'The model works with <b>the text in its prompt</b>. Mark a customer’s text, for example with &lt;message&gt; tags.'
      ],
      caption: 'Take one part away and read the answer. The model is a small stand-in.',
      fig: function (el) {
        VZ.stage(el, { height: 206, testWidths: W, state: { away: 0 },
          controls: [{ type: 'slider', key: 'away', label: 'Take away', min: 0, max: 5, step: 1, value: 0, fmt: function (v) { return AWAY[v]; } }],
          draw: function (ctx, s, st) {
            ctx.save(); ctx.translate(0, 6);
            var M = 8, k = st.away, o = OUT[k], col = o[1] ? C.green : C.rose;
            PARTS.forEach(function (p, i) {
              var y = 2 + i * 20, gone = k === i + 1, hue = C[p[1]];
              if (gone) {
                VZ.rrect(ctx, M, y, s.w - 2 * M, 18, 4, { stroke: C.dim, width: 1, dash: [4, 4] });
                VZ.text(ctx, p[0] + ': taken away', M + 9, y + 9.5, { size: 12, color: C.dim });
              } else {
                VZ.rrect(ctx, M, y, s.w - 2 * M, 18, 4, { fill: C.panel });
                VZ.rrect(ctx, M, y, 4, 18, 2, { fill: hue });
                VZ.text(ctx, p[0], M + 9, y + 9.5, { size: 11.5, weight: 700, color: hue });
                VZ.text(ctx, p[2], M + 68, y + 9.5, { size: 11.5 });
              }
            });
            VZ.text(ctx, 'the model answers:', M, 132, { size: 12, color: C.dim });
            VZ.text(ctx, o[0], M, 149, { size: 11, mono: true, weight: 700, color: col });
            VZ.text(ctx, o[2], M, 170, { size: 13, weight: 700, color: col });
            VZ.text(ctx, o[3], M, 187, { size: 12, color: C.dim });
            ctx.restore();
          } });
      }
    },

    'w36-2': {
      week: 'w36', hash: 'examples', short: 'Solved examples', title: 'Few-shot: show solved cases',
      points: [
        '<b>Few-shot</b> means: a few solved cases stand in the prompt. Zero-shot means none. The model’s <b>weights do not change</b>.',
        'Examples show the <b>format</b> of the answer, the set of <b>labels</b> and the <b>line</b> between unclear cases.',
        'Later examples bring little, and the choice matters. In a toy test, one example for each label gave 45\u00a0% with one pick and 75\u00a0% with another.'
      ],
      caption: 'A toy learner, not a language model. The line is the average of 200 picks, the band holds 80 of 100.',
      fig: function (el) {
        VZ.stage(el, { height: 212, testWidths: W, state: { k: 1 },
          controls: [{ type: 'slider', key: 'k', label: 'Examples for each label', min: 1, max: 12, step: 1, value: 1, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            ctx.save(); ctx.translate(0, 4);
            var c = curve(), k = st.k, v = c[k - 1];
            VZ.text(ctx, 'right on average: ' + pct(v[0]), 8, 12, { size: 13, weight: 700 });
            var P = VZ.plot(ctx, { x: 2, y: 22, w: s.w - 10, h: s.h - 34 }, { xmin: 0.4, xmax: 12.6, ymin: 0.4, ymax: 1,
              xticks: [1, 3, 5, 7, 9, 12], yticks: [0.4, 0.6, 0.8, 1], yfmt: function (z) { return Math.round(z * 100) + '\u00a0%'; },
              xlabel: 'examples for each label' });
            VZ.poly(ctx, KS.map(function (q, i) { return [P.X(q), P.Y(c[i][2])]; }).concat(KS.map(function (q, i) { return [P.X(q), P.Y(c[i][1])]; }).reverse()), { fill: VZ.alpha(C.ink, 0.13) });
            VZ.curve(ctx, P, KS, c.map(function (a) { return a[0]; }), { color: C.ink, width: 2.5 });
            VZ.line(ctx, P.X(k), P.Y(v[1]), P.X(k), P.Y(v[2]), { color: C.teal, width: 3 });
            VZ.circle(ctx, P.X(k), P.Y(v[0]), 5.5, { fill: C.teal, stroke: C.white, width: 2 });
            VZ.text(ctx, '80 of 100 picks: ' + Math.round(100 * v[1]) + ' to ' + pct(v[2]), P.x + P.w - 4, P.y + P.h - 10, { size: 12, color: C.teal, align: 'right', weight: 600 });
            ctx.restore();
          } });
      }
    },

    'w36-3': {
      week: 'w36', hash: 'steps', short: 'Steps first', title: 'Let it write its steps',
      points: [
        'A model writes one token in one <b>forward pass</b>, with a fixed amount of work. Written steps give it more passes. This is <b>chain-of-thought</b>.',
        'The next pass can read every written result. So the steps must come <b>before</b> the answer.',
        'Steps cost tokens. They can <b>sound right and be wrong</b>, so a step can build on a wrong number.'
      ],
      caption: 'A toy machine does one addition for each token that it writes. Switch the order.',
      fig: function (el) {
        VZ.stage(el, { height: 190, testWidths: W, state: { how: 'first' },
          controls: [{ type: 'seg', key: 'how', label: '', options: [['first', 'Answer first'], ['steps', 'Steps first']] }],
          draw: function (ctx, s, st) {
            ctx.save(); ctx.translate(0, 4);
            var M = 8, late = st.how === 'first';
            function chip(x, y, w, t, col, solid) {
              VZ.rrect(ctx, x, y, w, 28, 6, { fill: solid ? col : C.panel, stroke: col, width: 1.5 });
              VZ.text(ctx, t, x + w / 2, y + 14.5, { size: 14, mono: true, weight: 700, align: 'center', color: solid ? VZ.on(col) : col });
            }
            VZ.text(ctx, 'add these numbers', M, 10, { size: 12, color: C.dim });
            var cw = (s.w - 2 * M - 4 * 8) / 5;
            [12, 7, 25, 4, 19].forEach(function (v, i) { chip(M + i * (cw + 8), 20, cw, String(v), C.amber); });
            VZ.text(ctx, 'tokens written, from left to right', M, 66, { size: 12, color: C.dim });
            var toks = late ? [58, 19, 44, 48, 67] : [19, 44, 48, 67];
            toks.forEach(function (v, i) {
              var ans = late ? i === 0 : i === 3, x = M + i * (cw + 8);
              chip(x, 76, cw, String(v), ans ? (late ? C.rose : C.green) : C.dim, ans);
              VZ.text(ctx, ans ? 'answer' : 'step', x + cw / 2, 116, { size: 12, align: 'center', weight: ans ? 700 : 500, color: ans ? (late ? C.rose : C.green) : C.dim });
            });
            VZ.text(ctx, late ? '58 came after one pass.' : '67 is the true sum.', M, 148, { size: 13, weight: 700, color: late ? C.rose : C.green });
            VZ.text(ctx, late ? 'One addition and a guess. It stays.' : 'Four passes, one addition in each.', M, 169, { size: 12.5 });
            ctx.restore();
          } });
      }
    },

    'w36-4': {
      week: 'w36', hash: 'structured', short: 'Checked output', title: 'Check the answer, ask again',
      points: [
        '<b>Structured output</b> is an answer in a fixed form that code can read, usually JSON. A <b>schema</b> says which fields, types and values are valid.',
        '<b>Check</b> every answer before you use it. If it is wrong, ask again and <b>name the problem exactly</b>.',
        '<b>Limit the attempts</b>, here to three. Decide before what happens after the last one.'
      ],
      caption: 'Switch to the answer with one mistake and read what the check sends back.',
      fig: function (el) {
        VZ.stage(el, { height: 212, testWidths: W, state: { a: 'ok' },
          controls: [{ type: 'seg', key: 'a', label: '', options: [['ok', 'Valid'], ['bad', 'One mistake']] }],
          draw: function (ctx, s, st) {
            ctx.save(); ctx.translate(0, 6);
            var M = 8, bad = st.a === 'bad', w = s.w - 2 * M;
            VZ.text(ctx, 'the answer', M, 9, { size: 12, color: C.dim });
            VZ.rrect(ctx, M, 18, w, 30, 6, { fill: C.panel });
            var json = '{"category": "billing", "order_id": ' + (bad ? '"#1042"' : '1042') + '}'; if (s.w < 340) json = json.replace(/ /g, '');
            VZ.text(ctx, json, s.w / 2, 33.5, { size: 11, mono: true, weight: 700, align: 'center', color: bad ? C.rose : C.green });
            VZ.text(ctx, 'the schema', M, 62, { size: 12, color: C.dim });
            [['category', 'billing, shipping or technical', false], ['order_id', 'integer or null', bad]].forEach(function (r, i) {
              var y = 72 + i * 40, col = r[2] ? C.rose : C.green;
              VZ.rrect(ctx, M, y, w, 36, 6, { fill: C.panel, stroke: r[2] ? C.rose : null, width: 1.5 });
              VZ.text(ctx, r[0], M + 9, y + 12, { size: 12, mono: true, weight: 700 });
              VZ.text(ctx, r[1], M + 9, y + 27, { size: 11.5, color: C.dim });
              VZ.text(ctx, r[2] ? 'wrong' : 'right', M + w - 9, y + 12, { size: 12, weight: 700, align: 'right', color: col });
            });
            if (bad) VZ.wrap(ctx, 'Ask again: “order_id must be an integer, got "#1042"”', M, 170, w, { size: 12.5, weight: 700, color: C.rose });
            else VZ.text(ctx, 'No problems. The program uses it.', M, 170, { size: 12.5, weight: 700, color: C.green });
            ctx.restore();
          } });
      }
    },

    'w36-5': {
      week: 'w36', hash: 'testing', short: 'Test a prompt', title: 'Is the new prompt better?',
      points: [
        'To compare two prompts, run both on a set of cases with known right answers. The result is <b>partly luck</b>.',
        'The <b>typical error</b> says how far a test usually lands from the true gap. With 50 cases it is 7.8 points; the gap was 3.',
        '<b>Half the gap needs four times as many cases.</b> Four times the cases halve the typical error.'
      ],
      caption: 'Prompt A is right in 80 of 100 cases, B in 83. Move the number of cases.',
      fig: function (el) {
        VZ.stage(el, { height: 168, testWidths: W, state: { i: 2 },
          controls: [{ type: 'slider', key: 'i', label: 'Cases in a test', min: 0, max: 7, step: 1, value: 2, fmt: function (v) { return String(NS[v]); } }],
          draw: function (ctx, s, st) {
            ctx.save(); ctx.translate(0, 4);
            var M = 10, n = NS[st.i], e = typical(n), X = function (v) { return M + (s.w - 2 * M) * (v + 16) / 38; };
            VZ.text(ctx, 'typical error: ' + VZ.fmt(e, 1) + ' points', M, 12, { size: 13, weight: 700 });
            VZ.text(ctx, 'true gap: 3 points', M, 31, { size: 12.5, color: C.green, weight: 600 });
            VZ.rrect(ctx, X(-16), 46, X(0) - X(-16), 46, 4, { fill: VZ.alpha(C.rose, 0.18) });
            VZ.rrect(ctx, X(0), 46, X(22) - X(0), 46, 4, { fill: VZ.alpha(C.green, 0.12) });
            var lo = Math.max(-16, 3 - e), hi = Math.min(22, 3 + e);
            VZ.rrect(ctx, X(lo), 60, X(hi) - X(lo), 18, 4, { fill: VZ.alpha(C.ink, 0.45) });
            VZ.line(ctx, X(0), 44, X(0), 96, { color: C.ink, width: 1.5 });
            VZ.line(ctx, X(3), 50, X(3), 90, { color: C.green, width: 3 });
            [-10, 0, 10, 20].forEach(function (v) { VZ.text(ctx, v < 0 ? '−' + (-v) : String(v), X(v), 106, { size: 11.5, color: C.dim, align: 'center' }); });
            VZ.text(ctx, 'B minus A, in points', s.w / 2, 124, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, 'rose: A looks better', M, 146, { size: 12, color: C.rose });
            VZ.text(ctx, 'bar: 3 ± ' + VZ.fmt(e, 1), s.w - M, 146, { size: 12, align: 'right' });
            ctx.restore();
          } });
      }
    }
  };
})());
