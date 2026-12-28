/* Recaps of Week 50: Capstone II: build.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w50-1'  end-to-end first
     'w50-2'  one change at a time
     'w50-3'  run logs
     'w50-4'  debugging playbook
     'w50-5'  mid-point review
   Entry: { week: 'w50', hash: section id in lessons/w50-capstone-build.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  return {
    'w50-3': {
      week: 'w50', hash: 'log', short: 'Run logs', title: 'Every run leaves a record',
      points: [
        'All settings of a run, and its seed, stand in one <b>config</b>.',
        'The program writes the <b>run log</b> and a <b>checkpoint</b>, a saved state to go on from. You write the <b>journal</b>.',
        'The log lets you repeat a run. The journal lets you <b>remember why</b> you made it.'
      ],
      caption: 'Choose a part and read what it holds.',
      fig: function (el) {
        var P = {
          config: ['you set it before the run', 'sizes, learning rate, steps, data version and seed'],
          log: ['written by the program', 'the config, the loss over time, the final scores, the time'],
          ck: ['written by the program', 'weights, optimizer state, random generator state, step number'],
          j: ['written by you, in four lines', 'What did you ask? What did you change? What happened? What did you decide?']
        };
        VZ.stage(el, { height: 192, testWidths: W, state: { p: 'log' },
          controls: [{ type: 'seg', key: 'p', label: '', options: [['config', 'Config'], ['log', 'Run log'], ['ck', 'Checkpoint'], ['j', 'Journal']] }],
          draw: function (ctx, s, st) {
            var bx = 176, bw = s.w - bx - 8, cx = 124;
            function box(k, t, x, y, w, h) { var on = st.p === k; VZ.rrect(ctx, x, y, w, h, 7, { fill: VZ.mix(C.bg, on ? C.amber : C.violet, on ? 0.25 : 0.12), stroke: on ? C.amber : C.violet, width: on ? 2.5 : 1.5 }); VZ.text(ctx, t, x + w / 2, y + h / 2 + 0.5, { size: 13, weight: 700, align: 'center' }); }
            VZ.arrow(ctx, 83, 58, cx - 26, 58, { color: C.axis, width: 2, head: 7 });
            [24, 58, 92].forEach(function (y) { VZ.arrow(ctx, cx + 25, 58 + (y - 58) * 0.35, bx - 4, y, { color: C.axis, width: 2, head: 7 }); });
            box('config', 'Config', 8, 38, 72, 40);
            VZ.circle(ctx, cx, 58, 23, { fill: C.panel, stroke: C.ink, width: 1.5 }); VZ.text(ctx, 'run', cx, 58.5, { size: 13, weight: 700, align: 'center' });
            box('log', 'Run log', bx, 9, bw, 30); box('ck', 'Checkpoint', bx, 43, bw, 30); box('j', 'Journal', bx, 77, bw, 30);
            VZ.text(ctx, P[st.p][0], 8, 134, { size: 14, weight: 700, color: C.amber });
            VZ.wrap(ctx, P[st.p][1], 8, 154, s.w - 16, { size: 13, color: C.ink, lh: 18 });
          } });
      }
    },

    'w50-4': {
      week: 'w50', hash: 'debug-app', short: 'Debugging playbook', title: 'Find where it breaks',
      points: [
        'In an application, <b>trace one request</b> and find the <b>first stage with wrong output</b>. Later stages only got bad input.',
        'Make a small case that still shows the fault, and keep it as a test. <b>Score all cases</b> before and after the repair.',
        'For a training loss that stays high, make <b>five checks</b>: read one batch, first loss, overfit one batch, gradients, learning rates.'
      ],
      caption: 'Eight questions, before and after.',
      fig: function (el) {
        VZ.stage(el, { height: 190, testWidths: W, state: { v: 'b' },
          controls: [{ type: 'seg', key: 'v', label: '', options: [['b', 'Before the repair'], ['a', 'After the repair']] }],
          draw: function (ctx, s, st) {
            var bad = st.v === 'b', gap = 14, w = (s.w - 16 - 3 * gap) / 4, i;
            ['search', 'prompt', 'model', 'parse'].forEach(function (t, j) {
              var x = 8 + j * (w + gap), wrong = bad && j === 1;
              VZ.rrect(ctx, x, 8, w, 32, 6, { fill: wrong ? VZ.mix(C.bg, C.rose, 0.25) : C.panel, stroke: wrong ? C.rose : C.axis, width: wrong ? 2.5 : 1.5 });
              VZ.text(ctx, t, x + w / 2, 24.5, { size: 13, weight: 700, align: 'center' });
              if (j) VZ.arrow(ctx, x - gap + 1, 24, x - 1, 24, { color: C.axis, width: 2, head: 5 });
            });
            VZ.text(ctx, bad ? 'first wrong: lines are cut' : 'whole passages', 8 + w + gap + w / 2, 54, { size: 12, weight: 700, align: 'center', color: bad ? C.rose : C.green });
            [['right passage found', 8], ['fact in the prompt', bad ? 2 : 8], ['answer right', bad ? 2 : 8]].forEach(function (r, j) {
              var y = 78 + j * 40, q = (s.w - 74) / 8;
              VZ.text(ctx, r[0], 8, y, { size: 13 });
              for (i = 0; i < 8; i++) VZ.rrect(ctx, 8 + i * q, y + 10, q - 4, 14, 3, { fill: i < r[1] ? C.green : C.panel, stroke: i < r[1] ? null : C.rose, width: 1.2 });
              VZ.text(ctx, r[1] + ' of 8', s.w - 8, y + 17, { size: 14, mono: true, weight: 700, align: 'right', color: r[1] < 8 ? C.rose : C.green });
            });
          } });
      }
    },

    'w50-5': {
      week: 'w50', hash: 'midpoint', short: 'Mid-point review', title: 'Does the rest still fit?',
      points: [
        'Stop for thirty minutes in the middle. Compare the <b>planned hours</b> of the finished tasks with the <b>real hours</b>.',
        'Multiply the planned hours that are left by <b>your own ratio</b>. For example, 12 × 18 / 14 = 15.4 hours.',
        'Then decide and write it down: <b>go on, cut tasks, or make the question smaller</b>.'
      ],
      caption: 'The finished tasks were planned with 14 hours. Move the hours that they really took.',
      fig: function (el) {
        VZ.stage(el, { height: 164, testWidths: W, state: { h: 18 },
          controls: [{ type: 'slider', key: 'h', label: 'Real hours', min: 14, max: 24, step: 1, value: 18 }],
          draw: function (ctx, s, st) {
            var h = Math.round(st.h), go = 12 * h / 14, end = h + go, fit = end <= 34, x0 = 10, w = s.w - 20;
            function X(v) { return x0 + w * v / 45; }
            VZ.text(ctx, 'done: ' + h + ' h', x0, 14, { size: 13, weight: 700, color: C.amber });
            VZ.text(ctx, 'end: hour 34', X(34), 14, { size: 13, weight: 700, color: C.rose, align: 'center' });
            VZ.rrect(ctx, x0, 34, w, 28, 4, { fill: C.panel });
            VZ.rrect(ctx, x0, 34, X(h) - x0, 28, 4, { fill: C.amber });
            VZ.rrect(ctx, X(h) + 1, 35, X(end) - X(h) - 1, 26, 4, { fill: VZ.alpha(fit ? C.amber : C.rose, 0.25), stroke: fit ? C.amber : C.rose, width: 2, dash: [5, 4] });
            VZ.line(ctx, X(34), 24, X(34), 72, { color: C.rose, width: 3 });
            VZ.text(ctx, 'still to go:', x0, 88, { size: 13, color: C.dim });
            VZ.text(ctx, '12 × ' + h + ' / 14 = ' + VZ.fmt(go, 1) + ' h', x0, 111, { size: 16, mono: true, weight: 700 });
            VZ.text(ctx, 'ends at hour ' + VZ.fmt(end, 1), x0, 144, { size: 15, weight: 700, color: fit ? C.green : C.rose });
            VZ.text(ctx, fit ? '✓ it fits' : '✗ too late', s.w - 10, 144, { size: 15, weight: 700, align: 'right', color: fit ? C.green : C.rose });
          } });
      }
    }
  };
})());
