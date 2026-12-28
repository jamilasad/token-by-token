/* Recaps of Research week 44: Reasoning and test-time compute.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'r44-1'  chain of thought
     'r44-2'  self-consistency
     'r44-3'  search and verifiers
     'r44-4'  reasoning tokens and budgets
     'r44-5'  training reasoning with RL
   Entry: { week: 'r44', hash: section id in lessons/r44-reasoning.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  /* a small box with one digit in it */
  function tile(ctx, cx, cy, w, h, str, col, round, o) {
    o = o || {};
    VZ.rrect(ctx, cx - w / 2, cy - h / 2, w, h, round == null ? 6 : round, { fill: o.empty ? C.bg : VZ.mix(C.bg, col, 0.3), stroke: col, width: 1.8 });
    VZ.text(ctx, str, cx, cy + 1, { size: 16, mono: true, weight: 700, align: 'center' });
  }

  return {
    'r44-1': {
      week: 'r44', hash: 'cot', short: 'Chain of thought', title: 'Written steps give more passes',
      points: [
        'A <b>chain of thought</b> is the steps that a model writes before its final answer.',
        'Each written token is <b>input for the next pass</b>. So the text is a memory, and every pass can be a small step.',
        'One wrong step can <b>spoil every later step</b>. All \\(n\\) steps are right with probability \\(q^n\\), with \\(q\\) for one step.'
      ],
      caption: 'Switch the way of writing, and compare.',
      fig: function (el) {
        var Q = [4, 7, 1, 8, 5, 2], SUMS = [4, 1, 2, 0, 5, 7];
        VZ.stage(el, { height: 190, testWidths: W, state: { m: 'sums' },
          controls: [{ type: 'seg', key: 'm', label: 'Writes', options: [['one', 'Answer only'], ['sums', 'Running sums']] }],
          draw: function (ctx, s, st) {
            var cw = Math.min(52, (s.w - 16) / 6), x0 = (s.w - 6 * cw) / 2 + cw / 2, y1 = 34, y2 = 118, one = st.m === 'one', i, x;
            VZ.text(ctx, 'the question: add the six digits', x0 - 15, 10, { size: 12, color: C.dim });
            VZ.text(ctx, 'written by the model', x0 - 15, 147, { size: 12, color: C.dim });
            for (i = 0; i < 6; i++) {
              x = x0 + i * cw;
              tile(ctx, x, y1, 30, 30, Q[i], C.blue);
              if (one) {
                VZ.arrow(ctx, x, y1 + 18, x0 + 5 * cw - (5 - i) * 4, y2 - 18, { color: C.blue, width: 1.5, head: 6 });
              } else {
                VZ.arrow(ctx, x, y1 + 18, x, y2 - 18, { color: C.blue, width: 2, head: 7 });
                if (i) VZ.arrow(ctx, x - cw + 13, y2 - 14, x - 7, y1 + 62, { color: C.amber, width: 2.5, head: 8 });
                tile(ctx, x, y2, 30, 30, SUMS[i], i === 5 ? C.green : C.violet);
              }
            }
            if (one) {
              tile(ctx, x0 + 5 * cw, y2, 30, 30, 7, C.violet);
              VZ.text(ctx, 'it writes 7 every time', x0 + 5 * cw - 24, y2 + 5, { size: 13, weight: 600, color: C.rose, align: 'right' });
            }
            VZ.text(ctx, 'right on 400 test questions:', 8, 175, { size: 13, color: C.dim });
            VZ.text(ctx, one ? '0.12' : '1.00', s.w - 8, 175, { size: 18, mono: true, weight: 700, color: one ? C.rose : C.green, align: 'right' });
          } });
      }
    },

    'r44-5': {
      week: 'r44', hash: 'rl', short: 'Training to reason', title: 'Reward what ended well',
      points: [
        'A program checks each final answer: <b>1 if right, 0 if wrong</b>. Chains that ended well become more likely.',
        'The <b>advantage</b> compares an answer with its group: \\(\\kw{A_i} = (r_i - \\bar r)/s\\). Here \\(\\bar r\\) is the mean, \\(s\\) the spread.',
        'A group <b>all right or all wrong teaches nothing</b>. Questions must be neither too easy nor too hard.'
      ],
      caption: 'Move the number of right answers.',
      fig: function (el) {
        var ORDER = [3, 7, 0, 5, 2, 6, 1, 4];
        function sg(v) { return (v > 0 ? '+' : '−') + VZ.fmt(Math.abs(v), 2); }
        VZ.stage(el, { height: 190, testWidths: W, state: { m: 2 },
          controls: [{ type: 'slider', key: 'm', label: 'Right in the group', min: 0, max: 8, step: 1, value: 2 }],
          draw: function (ctx, s, st) {
            var m = st.m, mean = m / 8, sd = Math.sqrt(mean * (1 - mean)), cw = (s.w - 12) / 8, zero = 100, i, x, right, a, h;
            var up = sd ? (1 - mean) / sd : 0, down = sd ? (0 - mean) / sd : 0;
            VZ.text(ctx, 'reward of each answer', 8, 10, { size: 12, color: C.dim });
            VZ.line(ctx, 6, zero, s.w - 6, zero, { color: C.axis, width: 1.5 });
            for (i = 0; i < 8; i++) {
              x = 6 + i * cw + cw / 2; right = ORDER.indexOf(i) < m;
              tile(ctx, x, 34, Math.min(30, cw - 6), 28, right ? 1 : 0, right ? C.green : C.rose, right ? 14 : 2);
              a = right ? up : down; h = a * 15;
              VZ.rrect(ctx, x - cw * 0.3, h >= 0 ? zero - h : zero, cw * 0.6, Math.max(2, Math.abs(h)), 2, { fill: !sd ? C.dim : right ? C.green : C.rose });
            }
            VZ.text(ctx, 'advantage:', 8, 58, { size: 12, color: C.dim });
            if (sd) {
              VZ.text(ctx, 'a right answer', 8, 155, { size: 13, color: C.green });
              VZ.text(ctx, sg(up), s.w - 8, 155, { size: 16, mono: true, weight: 700, color: C.green, align: 'right' });
              VZ.text(ctx, 'a wrong answer', 8, 178, { size: 13, color: C.rose });
              VZ.text(ctx, sg(down), s.w - 8, 178, { size: 16, mono: true, weight: 700, color: C.rose, align: 'right' });
            } else {
              VZ.text(ctx, 'every advantage is 0', s.w / 2, 155, { size: 15, weight: 700, color: C.amber, align: 'center' });
              VZ.text(ctx, 'the rewards teach nothing', s.w / 2, 178, { size: 13, color: C.dim, align: 'center' });
            }
          } });
      }
    }
  };
})());
