/* Recaps of Week 39: Tools and agents.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w39-1'  tool calling
     'w39-2'  the agent loop
     'w39-3'  planning and memory
     'w39-4'  Model Context Protocol
     'w39-5'  reliability over many steps
   Entry: { week: 'w39', hash: section id in lessons/w39-tools-agents.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* "The loop, one message at a time": the task with 4 adults and 2 bicycles */
  var MSGS = [
    ['x', 'customer: 4 adults, 2 bicycles?'],
    ['w', 'call: get_price "adults"'],
    ['e', 'error: no ticket \'adults\''],
    ['w', 'call: get_price "adult"'],
    ['t', 'result: price 12'],
    ['w', 'call: get_price "bicycle"'],
    ['t', 'result: price 3'],
    ['w', 'call: calculator 4*12 + 2*3'],
    ['t', 'result: 54'],
    ['o', 'answer: The total is 54 crowns.']
  ];

  return {
    'w39-1': {
      week: 'w39', hash: 'calls', short: 'A tool call', title: 'A tool call is a message',
      points: [
        'A <b>tool</b> is a function in your program that the model may ask for. The model <b>never runs anything</b>: it writes a request.',
        'The <b>harness</b>, the program around the model, checks the call. Then it runs the function and sends the result back as a message.',
        'If a check fails, send the <b>error back to the model</b>. Name the argument, the rule and the wrong value.'
      ],
      caption: 'A customer wants two seats on 4 May 2031. Switch between a right call and a wrong one.',
      fig: function (el) {
        VZ.stage(el, { height: 196, testWidths: W, state: { a: 'ok' },
          controls: [{ type: 'seg', key: 'a', label: '', options: [['ok', 'Right call'], ['bad', 'Wrong call']] }],
          draw: function (ctx, s, st) {
            ctx.save(); ctx.translate(0, 4);
            var M = 8, bad = st.a === 'bad', w = s.w - 2 * M;
            VZ.text(ctx, 'the model writes: book_seat', M, 10, { size: 12.5, weight: 700, color: C.amber });
            [['route', '"north"', false], ['date', bad ? '"4 May"' : '"2031-05-04"', bad], ['adults', bad ? '"2"' : '2', bad]].forEach(function (r, i) {
              var y = 20 + i * 24;
              VZ.rrect(ctx, M, y, w, 21, 4, { fill: C.panel, stroke: r[2] ? C.rose : null, width: 1.25 });
              VZ.text(ctx, r[0], M + 8, y + 11, { size: 12, mono: true, color: C.teal, weight: 700 });
              VZ.text(ctx, r[1], M + 72, y + 11, { size: 12, mono: true, color: r[2] ? C.rose : C.amber, weight: 700 });
              VZ.text(ctx, r[2] ? 'wrong' : 'right', M + w - 8, y + 11, { size: 12, weight: 700, align: 'right', color: r[2] ? C.rose : C.green });
            });
            var col = bad ? C.rose : C.green;
            VZ.rrect(ctx, M, 96, w, 90, 8, { fill: C.panel, stroke: col, width: 1.5 });
            VZ.text(ctx, bad ? 'the harness sends back' : 'the harness decides', M + 10, 110, { size: 12, weight: 700, color: col });
            VZ.wrap(ctx, bad ? 'Error: date must be text in the form YYYY-MM-DD, got "4 May"; adults must be a whole number from 1 to 8, got "2".'
              : 'All checks passed. The harness now runs book_seat and returns its result.', M + 10, 129, w - 20, { size: 12 });
            ctx.restore();
          } });
      }
    },

    'w39-2': {
      week: 'w39', hash: 'loop', short: 'The agent loop', title: 'An agent: a model in a loop',
      points: [
        'An <b>agent</b> is a model in a loop. It reads the messages, asks for a tool, reads the result, and goes round again.',
        '<b>The model decides the next step.</b> When it writes no call, that message is the answer, and the loop ends.',
        'The list of messages is <b>all that it knows</b> about the task. A harness needs limits, such as a largest number of steps.'
      ],
      caption: 'Press “Next message” and watch the list grow. An error is one more message to read.',
      fig: function (el) {
        VZ.stage(el, { height: 220, testWidths: W, state: { n: 3 },
          controls: [{ type: 'button', label: 'Next message', primary: true, onClick: function (st) { st.n = Math.min(MSGS.length, st.n + 1); } },
                     { type: 'button', label: 'Start again', onClick: function (st) { st.n = 1; } }],
          draw: function (ctx, s, st) {
            ctx.save(); ctx.translate(0, 6);
            var M = 8, HUE = { x: C.blue, w: C.amber, e: C.rose, t: C.teal, o: C.green };
            VZ.text(ctx, 'the list: ' + st.n + (st.n === 1 ? ' message' : ' messages'), M, 9, { size: 12, color: C.dim });
            MSGS.forEach(function (m, i) {
              var y = 18 + i * 19.1, on = i < st.n, col = HUE[m[0]];
              if (!on) { VZ.rrect(ctx, M, y, s.w - 2 * M, 17, 4, { stroke: C.grid, width: 1, dash: [3, 4] }); return; }
              VZ.rrect(ctx, M, y, s.w - 2 * M, 17, 4, { fill: C.panel });
              VZ.rrect(ctx, M, y, 4, 17, 2, { fill: col });
              VZ.text(ctx, String(i + 1), M + 22, y + 9, { size: 11, mono: true, color: C.dim, align: 'right' });
              VZ.text(ctx, m[1], M + 30, y + 9, { size: 12, color: col, weight: 600 });
            });
            ctx.restore();
          } });
      }
    },

    'w39-5': {
      week: 'w39', hash: 'reliability', short: 'Many steps', title: 'Many steps: the chances multiply',
      points: [
        'A task with many steps works only if <b>all</b> steps work. The chances multiply: \\(P(\\text{task}) = p^{\\,n}\\).',
        'With 0.95 for each step, 10 steps work with a chance of 0.60, and 20 steps with 0.36.',
        'A retry helps only if a <b>check notices</b> the failure. With a perfect check and one retry, 0.36 becomes 0.95.'
      ],
      caption: 'Each step works with a chance of 0.95. Move the number of steps, then switch on the check.',
      fig: function (el) {
        VZ.stage(el, { height: 204, testWidths: W, state: { n: 20, chk: false },
          controls: [{ type: 'slider', key: 'n', label: 'Steps', min: 1, max: 20, step: 1, value: 20, fmt: function (v) { return String(v); } },
                     { type: 'toggle', key: 'chk', label: 'Check and retry once', value: false }],
          draw: function (ctx, s, st) {
            ctx.save(); ctx.translate(0, 4);
            var n = st.n, one = st.chk ? 0.9975 : 0.95, v = Math.pow(one, n), col = st.chk ? C.green : C.rose, ns = [], i;
            for (i = 0; i <= 20; i++) ns.push(i);
            VZ.text(ctx, n + (n === 1 ? ' step: ' : ' steps: ') + VZ.fmt(v, 2), 8, 12, { size: 14, weight: 700, color: col });
            var P = VZ.plot(ctx, { x: 2, y: 24, w: s.w - 10, h: s.h - 34 }, { xmin: 0, xmax: 20.6, ymin: 0, ymax: 1.08,
              xticks: [0, 5, 10, 15, 20], yticks: [0, 0.5, 1], xlabel: 'number of steps' });
            VZ.curve(ctx, P, ns, ns.map(function (k) { return Math.pow(0.95, k); }), { color: C.rose, width: 2.4 });
            if (st.chk) VZ.curve(ctx, P, ns, ns.map(function (k) { return Math.pow(0.9975, k); }), { color: C.green, width: 2.6 });
            VZ.line(ctx, P.X(n), P.Y(0), P.X(n), P.Y(v), { color: C.dim, width: 1, dash: [3, 3] });
            VZ.circle(ctx, P.X(n), P.Y(v), 5.5, { fill: col, stroke: C.white, width: 1.5 });
            ctx.restore();
          } });
      }
    }
  };
})());
