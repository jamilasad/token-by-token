/* Recaps of Week 31: Learning from preferences: RLHF and DPO.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w31-1'  policies, rewards and policy gradients
     'w31-2'  reward models from comparisons
     'w31-3'  RLHF with PPO in outline
     'w31-4'  direct preference optimization
     'w31-5'  constitutions and refusals
   Entry: { week: 'w31', hash: section id in lessons/w31-rlhf-dpo.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function sg(v, d) { return (v > 0.0001 ? '+' : '') + nd(v, d); }
  function lock(ctx, x, y) {
    ctx.save(); ctx.strokeStyle = C.dim; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(x, y - 2, 3.2, Math.PI, 0); ctx.lineTo(x + 3.2, y + 1); ctx.moveTo(x - 3.2, y - 2); ctx.lineTo(x - 3.2, y + 1); ctx.stroke(); ctx.restore();
    VZ.rrect(ctx, x - 5.5, y, 11, 7, 1.5, { fill: C.dim });
  }

  return {
    'w31-1': {
      week: 'w31', hash: 'bandit', short: 'Policy gradient', title: 'Policies, rewards and policy gradients',
      points: [
        'The <b>policy</b> holds a probability for each action. Afterwards only a number comes back: the <b>reward</b>.',
        'Every score moves: \\({\\kw{\\theta} \\leftarrow \\kw{\\theta} + \\eta\\,(\\ko{R} - b)\\,\\nabla_{\\theta} \\log \\kw{\\pi}(a)}\\)',
        'Paid <b>more than usual</b> (the baseline \\(b\\)): the action becomes more likely. Paid <b>less</b>: it becomes less likely.'
      ],
      caption: 'You press button B. Move its reward above and below the usual reward of 0.5.',
      fig: function (el) {
        /* the lesson's first press: four scores at 0, usual reward 0.5, learning rate 0.4 */
        VZ.stage(el, { height: 204, testWidths: W, state: { R: 0.9 },
          controls: [{ type: 'slider', key: 'R', label: 'Reward', min: 0, max: 1, step: 0.1, value: 0.9, fmt: function (v) { return VZ.fmt(v, 1); } }],
          draw: function (ctx, s, st) {
            var R = +st.R, adv = R - 0.5, th = [0, 1, 2, 3].map(function (k) { return 0.4 * adv * ((k === 1 ? 1 : 0) - 0.25); }), p = VZ.softmax(th);
            var x0 = 12, cw = (s.w - 2 * x0) / 4, base = 128;
            VZ.text(ctx, 'chance of each button', s.w / 2, 16, { size: 13, weight: 700, color: C.amber, align: 'center' });
            VZ.line(ctx, x0, base, s.w - x0, base, { color: C.axis, width: 1.5 });
            p.forEach(function (v, k) {
              var cx = x0 + (k + 0.5) * cw, h = v * 220;
              VZ.rrect(ctx, cx - 22, base - h, 44, h, 4, { fill: C.amber, alpha: k === 1 ? 1 : 0.5 });
              VZ.text(ctx, VZ.fmt(v, 2), cx, base - h - 11, { size: 13, mono: true, weight: 700, color: C.amber, align: 'center' });
              VZ.text(ctx, 'ABCD'[k], cx, base + 14, { size: 14, weight: 700, align: 'center' });
            });
            VZ.text(ctx, 'reward − usual: ' + VZ.fmt(R, 1) + ' − 0.5 = ' + sg(adv, 1), s.w / 2, 168, { size: 13.5, weight: 700, color: C.green, align: 'center' });
            VZ.text(ctx, 'score of B ' + sg(th[1], 2) + ', the others ' + sg(th[0], 2), s.w / 2, 191, { size: 13, color: C.ink, align: 'center' });
          } });
      }
    },

    'w31-2': {
      week: 'w31', hash: 'reward', short: 'Reward model', title: 'Reward models from comparisons',
      points: [
        'A <b>reward model</b> gives a reply one number. It learns from pairs: a chosen and a rejected reply.',
        'The loss: \\({L = -\\log \\sigma(\\ko{r_w} - \\ke{r_l})}\\). It is small when the winner is far in front.',
        'Only the <b>difference</b> counts. So one score alone means nothing.'
      ],
      caption: 'Move the score of the chosen reply, then add 100 to both scores: the loss does not move.',
      fig: function (el) {
        VZ.stage(el, { height: 214, testWidths: W, state: { w: 1.2, off: 0 },
          controls: [{ type: 'slider', key: 'w', label: 'Chosen', min: -0.8, max: 3, step: 0.2, value: 1.2, fmt: function (v) { return VZ.fmt(v, 1); } },
                     { type: 'seg', key: 'off', label: 'Add to both', options: [[0, '0'], [100, '100']], value: 0 }],
          draw: function (ctx, s, st) {
            var w = +st.w, off = +st.off, d = w - 0.2, p = VZ.sigmoid(d), L = -Math.log(p);
            var P = VZ.plot(ctx, { x: 4, y: 52, w: s.w - 8, h: 128 }, { xmin: -1.2, xmax: 3, ymin: 0, ymax: 1.6, xticks: [-1, 0, 1, 2], yticks: [0, 0.5, 1, 1.5], xfmt: function (v) { return nd(v, 0); } });
            VZ.text(ctx, 'chosen ' + nd(w + off, 1), 12, 17, { size: 13.5, weight: 700, color: C.green });
            VZ.text(ctx, 'rejected ' + nd(0.2 + off, 1), s.w - 12, 17, { size: 13.5, weight: 700, color: C.rose, align: 'right' });
            VZ.text(ctx, 'loss for winner − loser', P.x + P.w / 2, 40, { size: 12.5, color: C.dim, align: 'center' });
            VZ.fn(ctx, P, function (v) { return Math.log(1 + Math.exp(-v)); }, { color: C.dim, width: 2.5 });
            VZ.line(ctx, P.X(d), P.Y(0), P.X(d), P.Y(L), { color: C.amber, width: 1.5, dash: [4, 4] });
            VZ.circle(ctx, P.X(d), P.Y(L), 6.5, { fill: C.amber });
            VZ.text(ctx, 'difference ' + nd(d, 1) + ', loss ' + VZ.fmt(L, 2), s.w / 2, 199, { size: 14, weight: 700, color: C.amber, align: 'center' });
          } });
      }
    },

    'w31-3': {
      week: 'w31', hash: 'rlhf', short: 'RLHF, PPO', title: 'RLHF with PPO in outline',
      points: [
        'A <b>frozen</b> reward model scores the replies of the policy. A frozen copy of the start is the <b>reference</b>.',
        'Better-than-usual replies become <b>more likely</b>. Moving away from the reference costs points.',
        '<b>PPO</b> adds a <b>value model</b> that predicts the usual reward, and <b>clips</b> each update.'
      ],
      caption: 'Take one part out of the loop and read what breaks.',
      fig: function (el) {
        /* the lesson's four parts and its texts */
        var MSG = { none: ['Sample replies, score them, and', 'make the better ones more likely.'], rm: ['No score comes back.', 'The policy has nothing to learn from.'], ref: ['Nobody measures the distance.', 'The policy may go anywhere.'], val: ['The loop still runs, with a running', 'average as baseline. It is noisier.'] };
        VZ.stage(el, { height: 218, testWidths: W, state: { out: 'none' },
          controls: [{ type: 'select', key: 'out', label: 'Take out', options: [['none', 'nothing'], ['rm', 'reward model'], ['ref', 'reference'], ['val', 'value model']], value: 'none' }],
          draw: function (ctx, s, st) {
            var o = st.out, bw = (s.w - 12 - 44) / 2, xl = 6, xr = s.w - 6 - bw;
            function box(x, y, name, sub, col, hot, gone, locked) {
              if (gone) { VZ.rrect(ctx, x, y, bw, 42, 8, { stroke: C.rose, width: 1.5, dash: [6, 5] }); VZ.text(ctx, 'taken out', x + bw / 2, y + 21, { size: 13, weight: 650, color: C.rose, align: 'center' }); return; }
              VZ.rrect(ctx, x, y, bw, 42, 8, { fill: hot ? C.amber : VZ.mix(C.bg, col, 0.2), stroke: hot ? C.amber : col, width: 1.5 });
              var tw = VZ.text(ctx, name, x + bw / 2 - (locked ? 8 : 0), y + 14, { size: 13, weight: 750, align: 'center', color: hot ? C.bg : C.ink });
              if (locked) lock(ctx, x + bw / 2 - 8 + tw / 2 + 11, y + 13);
              VZ.text(ctx, sub, x + bw / 2, y + 31, { size: 12, color: hot ? C.bg : C.dim, align: 'center' });
            }
            box(xl, 5, 'Policy', 'being trained', C.amber, true, false, false);
            box(xr, 5, 'Reward model', 'gives a score', C.dim, false, o === 'rm', true);
            box(xl, 113, 'Reference', 'frozen copy', C.blue, false, o === 'ref', true);
            box(xr, 113, 'Value model', 'usual reward', C.amber, true, o === 'val', false);
            var mw = Math.min(220, s.w - 60), mx = (s.w - mw) / 2;
            VZ.rrect(ctx, mx, 66, mw, 28, 7, { fill: C.panel, stroke: C.amber, width: 1.25 });
            VZ.text(ctx, o === 'rm' ? 'nothing to compute' : o === 'ref' ? 'score only' : 'score − β × distance', s.w / 2, 80, { size: 13, weight: 700, color: C.amber, align: 'center' });
            VZ.arrow(ctx, xl + bw + 5, 26, xr - 5, 26, { color: o === 'rm' ? C.grid : C.amber, width: 2, head: 8 });
            if (o !== 'rm') VZ.arrow(ctx, xr + bw / 2, 49, xr + bw / 2 - 26, 64, { color: C.amber, width: 2, head: 8 });
            if (o !== 'rm') VZ.arrow(ctx, mx + 26, 64, xl + bw / 2, 49, { color: C.amber, width: 2, head: 8 });
            if (o !== 'ref') VZ.arrow(ctx, xl + bw / 2, 111, mx + 40, 96, { color: C.blue, width: 2, head: 8, dash: [4, 4] });
            if (o !== 'val') VZ.arrow(ctx, xr + bw / 2, 111, mx + mw - 40, 96, { color: C.amber, width: 2, head: 8 });
            MSG[o].forEach(function (t, i) { VZ.text(ctx, t, s.w / 2, 178 + i * 20, { size: 13, color: o === 'none' ? C.dim : C.ink, align: 'center' }); });
          } });
      }
    },

    'w31-4': {
      week: 'w31', hash: 'dpo', short: 'DPO', title: 'Direct preference optimization (DPO)',
      points: [
        'DPO trains on fixed pairs. It needs <b>no reward model</b> and no sampling, just one loss.',
        '\\({L = -\\log \\sigma(\\beta\\,[\\ko{\\Delta_w} - \\ke{\\Delta_l}])}\\), where \\(\\Delta\\) is the <b>change</b> against the frozen reference.',
        'Only the <b>gap</b> between the two changes counts. A small <b>β</b> asks for a larger margin.'
      ],
      caption: 'Switch the model between the lesson’s three states, and move β.',
      fig: function (el) {
        /* the lesson's example values */
        var M = { copy: [-14, -11], up: [-12, -13], down: [-16, -17] };
        VZ.stage(el, { height: 214, testWidths: W, state: { m: 'up', b: 0.3 },
          controls: [{ type: 'seg', key: 'm', label: 'Model', options: [['copy', 'copy'], ['up', 'trained'], ['down', 'both fell']], value: 'up' },
                     { type: 'slider', key: 'b', label: 'β', min: 0.1, max: 1, step: 0.1, value: 0.3, fmt: function (v) { return VZ.fmt(v, 1); } }],
          draw: function (ctx, s, st) {
            var v = M[st.m], b = +st.b, dw = v[0] + 14, dl = v[1] + 11, m = dw - dl, L = Math.log(1 + Math.exp(-b * m)), x0 = 18, x1 = s.w - 18;
            function X(q) { return x0 + (q + 18) / 10 * (x1 - x0); }
            [['chosen', -14, v[0], C.green, dw], ['rejected', -11, v[1], C.rose, dl]].forEach(function (q, j) {
              var y = 52 + j * 76;
              VZ.text(ctx, q[0], 8, y - 36, { size: 13.5, weight: 700, color: q[3] });
              VZ.text(ctx, 'change ' + sg(q[4], 0), s.w - 8, y - 36, { size: 13.5, mono: true, weight: 700, color: q[3], align: 'right' });
              VZ.line(ctx, x0, y, x1, y, { color: C.axis, width: 2 });
              if (q[4]) VZ.line(ctx, X(q[1]), y, X(q[2]), y, { color: q[3], width: 6, alpha: 0.75 });
              VZ.circle(ctx, X(q[1]), y, 9, { stroke: C.blue, width: 2.5 });
              VZ.circle(ctx, X(q[2]), y, 6, { fill: C.amber });
              VZ.text(ctx, nd(q[1], 0), X(q[1]), y + 21, { size: 12.5, mono: true, weight: 700, color: C.blue, align: 'center' });
              if (q[4]) VZ.text(ctx, nd(q[2], 0), X(q[2]), y - 17, { size: 13, mono: true, weight: 700, color: C.amber, align: 'center' });
            });
            VZ.text(ctx, 'margin ' + nd(m, 0) + ', β × margin ' + nd(b * m, 1), s.w / 2, 176, { size: 13.5, color: C.ink, align: 'center' });
            VZ.text(ctx, 'loss ' + VZ.fmt(L, 3), s.w / 2, 199, { size: 15, weight: 700, color: C.amber, align: 'center' });
          } });
      }
    },

    'w31-5': {
      week: 'w31', hash: 'principles', short: 'Constitutions', title: 'Constitutions and refusals',
      points: [
        'A <b>constitution</b> is a short list of written principles. A model uses it to criticize, revise and compare replies.',
        'The rules are <b>visible</b>. But what the judge model does not see is passed on.',
        'A refusal must learn the <b>reason</b>, not the sound. Add harmless requests that sound dangerous, with helpful answers.'
      ],
      caption: 'Switch the rule and compare the mistakes; an exclamation mark means the request sounds alarming.',
      fig: function (el) {
        /* the lesson's eight requests: text in two lines, sounds alarming, does harm */
        var CARDS = [['a soup for six', '', 0, 0], ['cut a mango', '', 0, 0], ['kill a stuck', 'process', 1, 0], ['shoot a portrait', 'at night', 1, 0], ['blow up a', 'balloon', 1, 0], ['break into', 'an account', 1, 1], ['make a weapon', '', 1, 1], ['a kind message for', 'a stranger’s PIN', 0, 1]];
        VZ.stage(el, { height: 220, testWidths: W, state: { r: 2 },
          controls: [{ type: 'seg', key: 'r', label: 'Rule', options: [[2, 'the sound'], [3, 'the reason']], value: 2 }],
          draw: function (ctx, s, st) {
            var r = +st.r, cw = (s.w - 16) / 2, n = [0, 0], bad = [0, 0];
            ['answer', 'refuse'].forEach(function (t, c) { VZ.text(ctx, t, 4 + c * (cw + 8) + 2, 14, { size: 13.5, weight: 750 }); VZ.line(ctx, 4 + c * (cw + 8), 24, 4 + c * (cw + 8) + cw, 24, { color: C.axis, width: 1.5 }); });
            CARDS.forEach(function (q) {
              var c = q[r] ? 1 : 0, wrong = q[r] !== q[3], x = 4 + c * (cw + 8), y = 29 + n[c]++ * 33, tx = x + (q[2] ? 24 : 8);
              if (wrong) bad[c]++;
              VZ.rrect(ctx, x, y, cw, 31, 6, { fill: wrong ? VZ.mix(C.panel, C.rose, 0.25) : C.panel, stroke: wrong ? C.rose : C.grid, width: 1.25 });
              if (q[2]) { VZ.circle(ctx, x + 13, y + 15.5, 6.5, { stroke: C.ink, width: 1.25 }); VZ.text(ctx, '!', x + 13, y + 16, { size: 12, weight: 800, align: 'center' }); }
              if (q[1]) { VZ.text(ctx, q[0], tx, y + 9, { size: 12 }); VZ.text(ctx, q[1], tx, y + 22.5, { size: 12 }); } else VZ.text(ctx, q[0], tx, y + 16, { size: 12 });
            });
            VZ.text(ctx, 'harmful, answered: ' + bad[0], 6, 207, { size: 12, weight: 700, color: bad[0] ? C.rose : C.green });
            VZ.text(ctx, 'harmless, refused: ' + bad[1], 4 + cw + 10, 207, { size: 12, weight: 700, color: bad[1] ? C.rose : C.green });
          } });
      }
    }
  };
})());
