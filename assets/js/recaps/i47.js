/* Recaps of Industry week 47: Fine-tuning in production and data flywheels.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'i47-1'  prompt vs RAG vs fine-tune
     'i47-2'  collecting and labeling data
     'i47-3'  continuous training
     'i47-4'  model routing and cascades
     'i47-5'  distilling for cost
   Entry: { week: 'i47', hash: section id in lessons/i47-finetuning-in-production.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  return {
    'i47-1': {
      week: 'i47', hash: 'decide', short: 'Which repair?', title: 'Which tool fixes what',
      points: [
        'Four tools can repair a failing system, and each fixes another kind of failure. So first sort the wrong answers by their cause.',
        '<b>Retrieval</b> changes what the model knows. <b>Fine-tuning</b> changes how it behaves. <b>Distillation</b> changes what it costs.',
        'Try <b>prompting first</b>, then documents, then training. Each step down makes your system slower to change.'
      ],
      caption: 'Move through the four failures and see which tool fixes each.',
      fig: function (el) {
        var TOOLS = [['Prompting', 'minutes'], ['Retrieval', 'one document edit'], ['Fine-tuning', 'days'], ['Distillation', 'days']];
        var FAIL = ['Unclear instructions, or no rules for the format.', 'Facts are missing, private or changing.', 'A style must always be the same.', 'Good, but too slow or too expensive.'];
        VZ.stage(el, { height: 216, testWidths: W, state: { f: 0 },
          controls: [{ type: 'slider', key: 'f', label: 'Failure', min: 0, max: 3, step: 1, value: 0, fmt: function (v) { return (Math.round(v) + 1) + ' of 4'; } }],
          draw: function (ctx, s, st) {
            var M = 8;
            VZ.wrap(ctx, FAIL[st.f], M, 14, s.w - 2 * M, { size: 13, weight: 700, color: C.rose });
            VZ.text(ctx, 'tool', M + 10, 56, { size: 12, color: C.dim });
            VZ.text(ctx, 'time to change it', s.w - M - 10, 56, { size: 12, color: C.dim, align: 'right' });
            TOOLS.forEach(function (t, i) {
              var y = 66 + i * 32, on = i === st.f;
              VZ.rrect(ctx, M, y, s.w - 2 * M, 28, 7, { fill: on ? VZ.alpha(C.green, 0.2) : C.panel, stroke: on ? C.green : null, width: 2 });
              VZ.text(ctx, t[0], M + 10, y + 14.5, { size: 13, weight: 700, color: on ? C.ink : C.dim });
              VZ.text(ctx, t[1], s.w - M - 10, y + 14.5, { size: 12.5, color: on ? C.ink : C.dim, align: 'right' });
            });
            VZ.text(ctx, 'try them from top to bottom ↓', M, 204, { size: 12, color: C.dim });
          } });
      }
    },

    'i47-2': {
      week: 'i47', hash: 'data', short: 'Three gates', title: 'The data flywheel',
      points: [
        'A <b>data flywheel</b> is a loop: people use a product, their messages become examples, and the examples make the model better.',
        'Each turn passes three gates: <b>permission</b>, <b>selection</b> and <b>quality</b>. At each gate, people must decide.',
        '“Nobody touched it” does not mean “it was right”. So people also label a small random sample, without seeing the model’s answer.'
      ],
      caption: 'Choose a gate and read its question.',
      fig: function (el) {
        var ASK = [['Permission: did they agree?', 'Saying no must be easy.'], ['Selection: what to label?', 'Random to measure, hard to train.'], ['Quality: is the label right?', 'Two people label one sample.']];
        VZ.stage(el, { height: 216, testWidths: W, state: { g: 0 },
          controls: [{ type: 'seg', key: 'g', label: '', options: [[0, 'gate 1'], [1, 'gate 2'], [2, 'gate 3']] }],
          draw: function (ctx, s, st) {
            var mid = s.w / 2, bw = 108, L = 6, R = s.w - 6 - bw;
            function box(x, y, a, b) {
              VZ.rrect(ctx, x, y, bw, 40, 8, { fill: C.panel });
              VZ.text(ctx, a, x + bw / 2, y + 13, { size: 12, align: 'center' });
              VZ.text(ctx, b, x + bw / 2, y + 29, { size: 12, align: 'center' });
            }
            function arrow(x1, y1, x2, y2) { VZ.arrow(ctx, x1, y1, x2, y2, { color: C.dim, head: 7 }); }
            function gate(n, x, y) {
              var on = st.g === n - 1;
              VZ.circle(ctx, x, y, 9, { fill: on ? C.white : C.bg, stroke: on ? C.white : C.dim, width: 1.5 });
              VZ.text(ctx, String(n), x, y + 0.5, { size: 12, weight: 700, align: 'center', color: on ? C.bg : C.ink });
            }
            var tx = mid - bw / 2, rx = R + bw / 2, lx = L + bw / 2;
            box(tx, 8, 'people use', 'the product');
            box(R, 64, 'messages turn', 'into examples');
            box(tx, 120, 'examples train', 'the model');
            box(L, 64, 'a better', 'product');
            arrow(tx + bw + 2, 20, rx + 10, 61);
            arrow(rx, 107, tx + bw + 3, 140);
            arrow(tx - 3, 140, lx, 107);
            arrow(lx, 61, tx - 3, 28);
            /* the gates stand on the line, before the head of the arrow */
            var x1 = tx + bw + 2, dx = rx + 10 - x1, dy = 41;
            gate(1, x1 + dx * 0.22, 20 + dy * 0.22);
            gate(2, x1 + dx * 0.6, 20 + dy * 0.6);
            gate(3, rx + (tx + bw + 3 - rx) * 0.4, 107 + 33 * 0.4);
            VZ.text(ctx, ASK[st.g][0], mid, 182, { size: 13.5, weight: 700, align: 'center' });
            VZ.text(ctx, ASK[st.g][1], mid, 204, { size: 12.5, color: C.dim, align: 'center' });
          } });
      }
    },

    'i47-4': {
      week: 'i47', hash: 'cascade', short: 'Small model first', title: 'Let a small model go first',
      points: [
        'A <b>cascade</b>: the <span class="k k-o">small model</span> answers first. If it is not sure enough, the message goes on to the <span class="k k-b">large model</span>.',
        'A message that goes on pays for both models. So the line decides the cost and the share of right answers.',
        '<b>Calibrated</b> means the confidence is honest: of all answers with “62\u00a0%”, 62 in 100 must be right. Check this first.'
      ],
      caption: 'Move the line. Squares go on to the large model, circles stay with the small one.',
      fig: function (el) {
        /* the 4,000 simulated messages of the simulator "The small one goes first", with its prices */
        var CN = 4000, CS = 0.2, CL = 4, r = VZ.rng(4), REQ = [], i;
        for (i = 0; i < CN; i++) { var z = 2.2 + 1.9 * r.normal(), p = VZ.sigmoid(z), pl = 0.90 + 0.08 * p; REQ.push({ p: p, ok: r() < p ? 1 : 0, big: r() < pl ? 1 : 0 }); }
        var CONF = REQ.map(function (q) { return q.p; }).sort(function (a, b) { return a - b; }), HUND = VZ.range(100).map(function (k) { return CONF[Math.floor((k + 0.5) * CN / 100)]; });
        var BIG = VZ.mean(REQ.map(function (q) { return q.big; }));
        function run(t) { var esc = 0, good = 0; REQ.forEach(function (q) { if (q.p < t) { esc++; good += q.big; } else good += q.ok; }); return { e: esc / CN, acc: good / CN, cost: CS + esc / CN * CL }; }
        function pc(v) { return VZ.fmt(100 * v, 1) + '\u00a0%'; }
        VZ.stage(el, { height: 186, testWidths: W, state: { t: 0.9 },
          controls: [{ type: 'slider', key: 't', label: 'The line', min: 0, max: 1, step: 0.01, value: 0.9, fmt: function (v) { return VZ.fmt(v, 2); } }],
          draw: function (ctx, s, st) {
            var M = 8, v = run(st.t), cw = (s.w - 2 * M) / 25, rad = 4.2, k;
            VZ.text(ctx, pc(v.e) + ' go on', M, 14, { size: 13, weight: 700, color: C.violet });
            VZ.text(ctx, pc(1 - v.e) + ' stay', s.w - M, 14, { size: 13, weight: 700, color: C.green, align: 'right' });
            for (k = 0; k < 100; k++) {
              var x = M + (k % 25 + 0.5) * cw, y = 33 + Math.floor(k / 25) * 13;
              if (HUND[k] < st.t) VZ.rrect(ctx, x - rad, y - rad, 2 * rad, 2 * rad, 1.5, { fill: C.violet }); else VZ.circle(ctx, x, y, rad, { fill: C.green });
            }
            var half = (s.w - 3 * M) / 2;
            [['1,000 messages', '$' + VZ.fmt(v.cost, 2), 'large alone: $' + VZ.fmt(CL, 2)], ['right answers', pc(v.acc), 'large alone: ' + pc(BIG)]].forEach(function (c, j) {
              var bx = M + j * (half + M), cx = bx + half / 2;
              VZ.rrect(ctx, bx, 93, half, 86, 9, { fill: C.panel });
              VZ.text(ctx, c[0], cx, 109, { size: 12, color: C.dim, align: 'center' });
              VZ.text(ctx, c[1], cx, 136, { size: 22, weight: 700, mono: true, align: 'center', color: j === 0 && v.cost > CL ? C.rose : C.ink });
              VZ.text(ctx, c[2], cx, 163, { size: 11.5, color: C.violet, align: 'center' });
            });
          } });
      }
    }
  };
})());
