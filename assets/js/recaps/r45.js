/* Recaps of Research week 45: Reinforcement learning for language models.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'r45-1'  policy gradient theorem
     'r45-2'  baselines and advantage
     'r45-3'  PPO and GRPO
     'r45-4'  verifiable rewards
     'r45-5'  reward hacking
   Entry: { week: 'r45', hash: section id in lessons/r45-rl-for-llms.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  return {
    'r45-1': {
      week: 'r45', hash: 'gradient', short: 'Policy gradient', title: 'Push up what went well',
      points: [
        'The <b>policy gradient</b> learns from rewards: sample an answer, score it, and <b>raise the log of its chance</b> in proportion to the score.',
        'In short: \\(\\nabla_\\theta J = \\mathbb{E}[\\kw{R(y)}\\, \\nabla_\\theta \\log \\kx{\\pi_\\theta(y)}]\\). Here \\(J\\) is the average reward, and \\(\\kx{\\pi_\\theta(y)}\\) is the chance of answer \\(y\\).',
        'The reward is <b>never differentiated</b>. It only returns a number, so it can be a program or a person’s opinion.'
      ],
      caption: 'Choose the sampled token.',
      fig: function (el) {
        var NAME = ['A', 'B', 'C', 'D'], LOGIT = [0.5, 0, -0.5, 0.2], RW = [5, 6, 9, 4];
        VZ.stage(el, { height: 184, testWidths: W, state: { k: 3 },
          controls: [{ type: 'seg', key: 'k', label: 'Sampled token', options: [[0, 'A'], [1, 'B'], [2, 'C'], [3, 'D']] }],
          draw: function (ctx, s, st) {
            var k = +st.k, p = VZ.softmax(LOGIT), q = VZ.softmax(LOGIT.map(function (v, j) { return v + 0.1 * RW[k] * ((j === k ? 1 : 0) - p[j]); }));
            var x0 = 68, tx = s.w - 8, bw = s.w - x0 - 132;
            VZ.text(ctx, 'reward', 44, 10, { size: 12, color: C.amber, align: 'center' });
            VZ.text(ctx, 'chance: before → after', tx, 10, { size: 12, color: C.dim, align: 'right' });
            NAME.forEach(function (n, j) {
              var y = 38 + j * 34, on = j === k, col = q[j] > p[j] ? C.green : C.rose;
              if (on) VZ.rrect(ctx, 4, y - 15, s.w - 8, 30, 7, { stroke: C.amber, width: 2 });
              VZ.text(ctx, n, 17, y + 1, { size: 15, weight: 700, align: 'center' });
              VZ.text(ctx, RW[j], 44, y + 1, { size: 15, mono: true, weight: 700, color: C.amber, align: 'center' });
              VZ.rrect(ctx, x0, y - 8, bw * q[j] / 0.6, 16, 3, { fill: C.blue });
              VZ.rrect(ctx, x0, y - 8, bw * p[j] / 0.6, 16, 3, { stroke: C.ink, width: 1.2, dash: [3, 3] });
              VZ.text(ctx, VZ.fmt(p[j], 3) + ' →', tx - 52, y + 1, { size: 14, mono: true, color: C.dim, align: 'right' });
              VZ.text(ctx, VZ.fmt(q[j], 3), tx - 6, y + 1, { size: 14, mono: true, weight: 700, color: col, align: 'right' });
            });
            VZ.text(ctx, 'dashed frame: before the update', 8, 172, { size: 12, color: C.dim });
          } });
      }
    },

    'r45-3': {
      week: 'r45', hash: 'ppo', short: 'PPO and GRPO', title: 'Small steps, group baseline',
      points: [
        '<b>PPO</b> reuses one batch of answers. The ratio \\(\\kx{\\rho}\\) is a token’s chance now divided by its chance at sampling.',
        'It climbs \\(\\min(\\kx{\\rho}\\kw{A},\\, c\\kw{A})\\), with \\(c\\) the ratio cut to 0.8 to 1.2. This <b>clip</b> limits the push, but never stops a correction.',
        '<b>GRPO</b> answers a prompt several times. The <b>group’s mean reward is the baseline</b>. Equal rewards teach nothing.'
      ],
      caption: 'A flat line means no push.',
      fig: function (el) {
        VZ.stage(el, { height: 184, testWidths: W, state: { r: 1.4 },
          controls: [{ type: 'slider', key: 'r', label: 'Ratio', min: 0.5, max: 1.6, step: 0.05, value: 1.4, fmt: function (v) { return v.toFixed(2); } }],
          draw: function (ctx, s, st) {
            var r = st.r, y = Math.min(r, 1.2), flat = r > 1.2 + 1e-9;
            function X(v) { return 14 + (v - 0.4) / 1.3 * (s.w - 28); }
            function Y(v) { return 132 - v / 1.8 * 112; }
            VZ.text(ctx, 'objective, advantage +1', 8, 11, { size: 12, color: C.amber });
            VZ.rect(ctx, X(0.8), 22, X(1.2) - X(0.8), 110, { fill: VZ.alpha(C.blue, 0.13) });
            VZ.line(ctx, X(0.4), 132, X(1.7), 132, { color: C.axis, width: 1.5 });
            VZ.line(ctx, X(0.5), Y(0.5), X(1.6), Y(1.6), { color: C.dim, width: 1.5, dash: [5, 5] });
            VZ.text(ctx, 'no clip', X(1.6) - 20, Y(1.6) - 7, { size: 12, color: C.dim, align: 'right' });
            VZ.line(ctx, X(0.5), Y(0.5), X(1.2), Y(1.2), { color: C.blue, width: 3.5 });
            VZ.line(ctx, X(1.2), Y(1.2), X(1.6), Y(1.2), { color: C.blue, width: 3.5 });
            VZ.line(ctx, X(r), Y(y), X(r), 132, { color: C.amber, width: 1, dash: [3, 4] });
            VZ.circle(ctx, X(r), Y(y), 7, { fill: C.amber, stroke: C.white, width: 1.5 });
            [0.8, 1, 1.2].forEach(function (v) { VZ.text(ctx, v.toFixed(1), X(v), 144, { size: 12, mono: true, color: C.dim, align: 'center' }); });
            VZ.text(ctx, 'ratio', s.w - 8, 144, { size: 12, color: C.dim, align: 'right' });
            VZ.text(ctx, 'objective:', 8, 170, { size: 13, color: C.dim });
            VZ.text(ctx, VZ.fmt(y, 2), 76, 170, { size: 16, mono: true, weight: 700 });
            VZ.text(ctx, flat ? 'no push' : 'push up', s.w - 8, 170, { size: 15, weight: 700, color: flat ? C.rose : C.green, align: 'right' });
          } });
      }
    },

    'r45-4': {
      week: 'r45', hash: 'rewards', short: 'Verifiable reward', title: 'A program checks the answer',
      points: [
        'A <b>verifiable reward</b> comes from a program that checks the answer. A <b>judged reward</b> comes from a model.',
        'A program cannot be flattered, but it can be <b>incomplete</b>: it can miss a wrong argument before a right number.',
        'A checker sees <b>only what you told it to check</b>. Every extra rule can be met without doing the job.'
      ],
      caption: 'Which answers get full marks?',
      fig: function (el) {
        var ANS = ['2258', '2259', '0000'], SCORE = { exact: [1, 0, 0], place: [1, 0.75, 0], order: [1, 1, 1] };
        VZ.stage(el, { height: 156, testWidths: W, state: { m: 'order' },
          controls: [{ type: 'seg', key: 'm', label: 'Reward', options: [['exact', 'Exactly right'], ['place', 'Digits in place'], ['order', 'Ascending order']] }],
          draw: function (ctx, s, st) {
            var v = SCORE[st.m], x0 = Math.round(s.w / 2 - 128);
            VZ.text(ctx, 'prompt: 5 2 8 2', x0 + 8, 13, { size: 14, mono: true, weight: 700, color: C.blue });
            VZ.text(ctx, 'reward', x0 + 182, 13, { size: 12, color: C.dim, align: 'center' });
            ANS.forEach(function (a, i) {
              var y = 46 + i * 41, full = v[i] === 1;
              VZ.rrect(ctx, x0, y - 18, 256, 36, 9, { fill: full ? VZ.mix(C.bg, C.green, 0.16) : null, stroke: full ? C.green : C.grid, width: full ? 2 : 1 });
              a.split('').forEach(function (d, j) {
                var ok = d === ANS[0][j], col = st.m === 'place' ? (ok ? C.green : C.rose) : C.axis, x = x0 + 8 + j * 34;
                VZ.rrect(ctx, x, y - 14, 28, 28, st.m === 'place' && !ok ? 14 : 4, { fill: C.panel, stroke: col, width: 2 });
                VZ.text(ctx, d, x + 14, y + 1, { size: 16, mono: true, weight: 700, align: 'center' });
              });
              VZ.text(ctx, st.m === 'place' ? VZ.fmt(v[i], 2) : v[i], x0 + 182, y + 1, { size: 17, mono: true, weight: 700, color: full ? C.green : C.rose, align: 'center' });
              VZ.text(ctx, full ? '✓' : '✗', x0 + 232, y + 1, { size: 18, weight: 700, color: full ? C.green : C.rose, align: 'center' });
            });
          } });
      }
    },

    'r45-5': {
      week: 'r45', hash: 'hacking', short: 'Reward hacking', title: 'A gap in the reward',
      points: [
        '<b>Reward hacking</b>: a high reward, earned in a way that misses the goal. No bad will is needed.',
        'Training maximizes the reward that you <b>wrote</b>, not the goal that you <b>meant</b>. A gap looks like progress.',
        '<b>Measure the goal separately</b>, and repair the reward. No guard is a proof of safety.'
      ],
      caption: 'Compare the two routes.',
      fig: function (el) {
        VZ.stage(el, { height: 164, testWidths: W, state: { way: 'loop', n: 16 },
          controls: [{ type: 'seg', key: 'way', label: '', options: [['goal', 'Walk to goal'], ['loop', 'Back and forth']] },
            { type: 'slider', key: 'n', label: 'Moves', min: 0, max: 16, step: 1, value: 16 }],
          draw: function (ctx, s, st) {
            /* cells 0 to 5: start at 0, checkpoint at 2 pays 1 at every visit, goal at 5 pays 3 and ends the episode */
            var loop = st.way === 'loop', n = loop ? st.n : Math.min(st.n, 5), path = [0], paid = [], tot = 0, i, c, v;
            for (i = 1; i <= n; i++) {
              c = loop ? (i < 4 ? i : i % 2 ? 3 : 2) : i; v = (c === 2 ? 1 : 0) + (c === 5 ? 3 : 0);
              path.push(c); paid.push(v); tot += v;
            }
            var gap = 5, cw = (s.w - 16 - 5 * gap) / 6, at = path[n];
            for (c = 0; c < 6; c++) {
              var x = 8 + c * (cw + gap);
              VZ.rrect(ctx, x, 8, cw, 50, 7, { fill: c === 2 ? VZ.mix(C.panel, C.amber, 0.28) : c === 5 ? VZ.mix(C.panel, C.green, 0.32) : C.panel });
              if (c === 2 || c === 5) VZ.text(ctx, c === 2 ? '+1' : '+3', x + cw / 2, 20, { size: 14, mono: true, weight: 700, color: C.amber, align: 'center' });
              if (c === at) VZ.circle(ctx, x + cw / 2, 43, 10, { fill: C.blue, stroke: C.white, width: 1.5 });
            }
            [[0, 'start'], [2, 'check'], [5, 'goal']].forEach(function (m) { VZ.text(ctx, m[1], 8 + m[0] * (cw + gap) + cw / 2, 70, { size: 12, color: C.dim, align: 'center' }); });
            var bw = (s.w - 16) / 16;
            VZ.text(ctx, 'what each move paid', 8, 90, { size: 12, color: C.dim });
            for (i = 0; i < 16; i++) {
              var on = i < n, p = on ? paid[i] : 0;
              VZ.rrect(ctx, 8 + i * bw + 1, 99, bw - 2, 24, 3, { fill: p ? VZ.mix(C.panel, C.amber, 0.75) : on ? C.panel : null, stroke: on ? null : C.grid, width: 1 });
              if (p) VZ.text(ctx, p, 8 + i * bw + bw / 2, 112, { size: 14, mono: true, weight: 700, color: '#0E1320', align: 'center' });
            }
            VZ.text(ctx, 'reward: ' + tot, 8, 147, { size: 17, mono: true, weight: 700, color: C.amber });
            VZ.text(ctx, at === 5 ? '✓ goal reached' : '✗ goal not reached', s.w - 8, 147, { size: 14, weight: 700, color: at === 5 ? C.green : C.rose, align: 'right' });
          } });
      }
    }
  };
})());
