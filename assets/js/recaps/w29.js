/* Recaps of Week 29: Instruction tuning and chat formats.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w29-1'  supervised fine-tuning
     'w29-2'  chat templates and special tokens
     'w29-3'  masking the loss
     'w29-4'  instruction datasets
     'w29-5'  evaluating responses
   Entry: { week: 'w29', hash: section id in lessons/w29-instruction-tuning.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];
  function words(t) { return t.split(' '); }
  function list(t, kind) { return words(t).map(function (w) { return [w, /^<.*>$/.test(w) ? 'sp' : kind]; }); }
  /* the lesson's colour key: marker amber, user blue, answer green, text of the base model gray, not graded dark */
  function tint(k) { return k === 'sp' ? C.amber : k === 'txt' ? VZ.mix(C.panel, C.dim, 0.2) : k === 'off' ? C.bg : VZ.mix(C.panel, k === 'usr' ? C.blue : C.green, 0.45); }
  /* a token in the code font, centred; a marker is drawn in three pieces so that the font does not join "<|" */
  function code(ctx, str, x, y, color) {
    var o = { size: 12, mono: true, weight: 600, color: color, align: 'center' };
    if (!/^<\|.*\|>$/.test(str)) { VZ.text(ctx, str, x, y, o); return; }
    o.align = 'left'; var w = VZ.measure(ctx, str, o), c = w / str.length, x0 = x - w / 2;
    VZ.text(ctx, '<', x0, y, o); VZ.text(ctx, str.slice(1, -1), x0 + c, y, o); VZ.text(ctx, '>', x0 + w - c, y, o);
  }
  function wide(ctx, str) { return VZ.measure(ctx, str, { size: 12, mono: true, weight: 600 }) + 10; }
  function tile(ctx, x, y, w, h, str, kind) {
    var f = tint(kind); VZ.rrect(ctx, x, y, w, h, 5, { fill: f, stroke: kind === 'off' ? C.grid : null, width: 1 });
    code(ctx, str, x + w / 2, y + h / 2 + 0.5, kind === 'off' ? C.dim : VZ.on(f));
  }
  /* boxes of the given widths that go on in the next line */
  function flow(Wd, x, y, maxW, line, gap) {
    var cx = x, cy = y;
    return Wd.map(function (w) { if (cx > x && cx + w > x + maxW + 0.5) { cx = x; cy += line; } var r = { x: cx, y: cy, w: w }; cx += w + gap; return r; });
  }

  return {
    'w29-1': {
      week: 'w29', hash: 'continue', short: 'Fine-tuning', title: 'Supervised fine-tuning',
      points: [
        'A <b>base model</b> continues documents. A question may get more questions.',
        '<b>Supervised fine-tuning (SFT)</b>: train on requests with good responses, with the same loss.',
        'Then an <b>answer comes next</b>. With new wording it is right less often: 0.53, not 0.96.'
      ],
      caption: 'Compare the model before and after tuning: real outputs.',
      fig: function (el) {
        /* [request, task, output before, answer after, right answer] and the lesson's [task, familiar, new wording] */
        var ROWS = [['reverse c a f', 0, '? please flip f a around ? please count the', 'f a c', 'f a c'],
          ['what is the last letter of d b', 1, '? please count the letters in h a a ?', 'b', 'b'],
          ['how many letters are in b g e', 3, '? please flip h d around ? please count the', '3', '3'],
          ['say b g twice', 2, '? please flip a a around ? please count the', 'b g b g', 'b g b g'],
          ['can you spell d e a backwards', 0, '? please flip e a around ? please count the', 'e a', 'a e d']];
        var TASKS = [['reverse', 0.98, 0.14], ['last letter', 1.00, 1.00], ['repeat', 0.87, 0.50], ['count', 1.00, 0.42]];
        VZ.stage(el, { height: 220, testWidths: W, state: { i: 0, m: 'a' },
          controls: [{ type: 'select', key: 'i', label: 'Request', options: ROWS.map(function (r, i) { return [i, r[0]]; }), value: 0 },
                     { type: 'seg', key: 'm', label: 'Tuning', options: [['b', 'Before'], ['a', 'After']], value: 'a' }],
          draw: function (ctx, s, st) {
            var r = ROWS[+st.i], after = st.m === 'a', ok = after && r[3] === r[4], T = TASKS[r[1]];
            function row(toks, y) {
              var R = flow(toks.map(function (q) { return wide(ctx, q[0]); }), 8, y, s.w - 16, 26, 3);
              toks.forEach(function (q, i) { tile(ctx, R[i].x, R[i].y, R[i].w, 22, q[0], q[1]); });
            }
            VZ.text(ctx, 'the request', 8, 14, { size: 12.5, weight: 650, color: C.blue });
            row(list(r[0], 'usr'), 25);
            VZ.text(ctx, 'the model writes', 8, 88, { size: 12.5, weight: 650, color: after ? C.green : C.dim });
            row(after ? list(r[3] + ' <|end|>', 'ans') : list(r[2], 'txt'), 99);
            VZ.text(ctx, !after ? 'no answer, no stop' : ok ? 'right, and it stops' : 'wrong: the answer is “' + r[4] + '”', 8, 163, { size: 13, weight: 700, color: ok ? C.green : C.rose });
            VZ.line(ctx, 8, 177, s.w - 8, 177, { color: C.grid, width: 1 });
            VZ.text(ctx, after ? '“' + T[0] + '”, right answers in the test:' : 'on the 240 test requests:', 8, 191, { size: 12.5, color: C.dim });
            VZ.text(ctx, after ? 'familiar ' + VZ.fmt(T[1], 2) + ', new wording ' + VZ.fmt(T[2], 2) : 'right in 0.00', 8, 208, { size: 13, weight: 700 });
          } });
      }
    },

    'w29-2': {
      week: 'w29', hash: 'template', short: 'Chat template', title: 'Chat templates and special tokens',
      points: [
        'A talk is written as <b>one row of tokens</b>, in a fixed layout: the <b>chat template</b>.',
        '<b>Special tokens</b> mark who speaks and where a turn ends. A request ends with the <b>assistant marker</b>.',
        'The template in use must be the template of the tuning, <b>token for token</b>.'
      ],
      caption: 'Take a marker out of the request and see what the same weights still get right.',
      fig: function (el) {
        /* the lesson's row and the notebook's table: [kept tokens, right answers, stopped by itself] */
        var ROW = list('<bos> <|user|> reverse c a f <|end|> <|assistant|>', 'usr');
        ROW[0][1] = 'sp';
        var HOW = { full: [[], 0.96, 1.00], nomark: [[7], 0.11, 1.00], noend: [[6], 0.11, 1.00], raw: [[1, 6, 7], 0.02, 0.99] };
        VZ.stage(el, { height: 220, testWidths: W, state: { h: 'full' },
          controls: [{ type: 'select', key: 'h', label: 'Template', value: 'full', options: [['full', 'all markers'], ['nomark', 'no assistant'], ['noend', 'no end marker'], ['raw', 'no template']] }],
          draw: function (ctx, s, st) {
            var h = HOW[st.h];
            VZ.text(ctx, 'the row that the model reads', 8, 14, { size: 12.5, weight: 650, color: C.dim });
            var R = flow(ROW.map(function (q) { return wide(ctx, q[0]); }), 8, 27, s.w - 16, 28, 4);
            ROW.forEach(function (q, i) {
              if (h[0].indexOf(i) < 0) { tile(ctx, R[i].x, R[i].y, R[i].w, 23, q[0], q[1]); return; }
              VZ.rrect(ctx, R[i].x, R[i].y, R[i].w, 23, 5, { stroke: C.rose, width: 1.5, dash: [4, 3] });
              code(ctx, q[0], R[i].x + R[i].w / 2, R[i].y + 12, C.rose);
            });
            VZ.text(ctx, h[0].length ? 'dashed: missing from the row' : 'all markers are there', 8, 99, { size: 12.5, weight: 650, color: h[0].length ? C.rose : C.green });
            [['right answers', h[1]], ['it stopped by itself', h[2]]].forEach(function (b, i) {
              var y = 124 + i * 46, w = s.w - 16 - 46;
              VZ.text(ctx, b[0], 8, y, { size: 13 });
              VZ.rrect(ctx, 8, y + 11, w, 15, 5, { fill: C.panel });
              VZ.rrect(ctx, 8, y + 11, Math.max(4, w * b[1]), 15, 5, { fill: C.green });
              VZ.text(ctx, VZ.fmt(b[1], 2), s.w - 8, y + 19, { size: 14, mono: true, weight: 700, align: 'right' });
            });
          } });
      }
    },

    'w29-3': {
      week: 'w29', hash: 'mask', short: 'Loss mask', title: 'Masking the loss',
      points: [
        'Make a second list, the <b>labels</b>. Every label that the assistant did not write becomes <b>−100</b>.',
        'The loss <b>skips</b> each −100. The model still <b>reads</b> that token.',
        'The <b>end marker</b> keeps its label. Without it, the model never learns to stop.'
      ],
      caption: 'Switch the mask off and on, and count the places that are graded.',
      fig: function (el) {
        /* the lesson's example: 8 prompt tokens, then f a c and the end marker; each label is the next token */
        var IDS = list('<bos> <|user|> reverse c a f <|end|> <|assistant|>', 'usr').concat(list('f a c', 'ans'), [['<|end|>', 'sp']]), NP = 8, NOPE = '−100';
        IDS[0][1] = 'sp';
        VZ.stage(el, { height: 220, testWidths: W, state: { on: true },
          controls: [{ type: 'toggle', key: 'on', label: 'Mask the prompt', value: true }],
          draw: function (ctx, s, st) {
            var on = st.on, N = IDS.length;
            function label(i) { return i + 1 < N && (!on || i + 1 >= NP) ? IDS[i + 1][0] : NOPE; }
            var Wd = IDS.map(function (q, i) { return Math.max(wide(ctx, q[0]), wide(ctx, NOPE), i + 1 < N ? wide(ctx, IDS[i + 1][0]) : 0); });
            var R = flow(Wd, 6, 25, s.w - 12, 50, 3), bh = 20;
            /* a narrow board needs a fourth line: then the boxes and the lines are smaller */
            if (R[N - 1].y > 125) { R = flow(Wd, 6, 25, s.w - 12, 39, 3); bh = 17; }
            VZ.text(ctx, 'upper: read · lower: must predict', 6, 14, { size: 12.5, color: C.dim });
            IDS.forEach(function (q, i) {
              var r = R[i], l = label(i), graded = l !== NOPE;
              tile(ctx, r.x, r.y, r.w, bh, q[0], q[1]);
              tile(ctx, r.x, r.y + bh + 2, r.w, bh, l, graded ? 'ans' : 'off');
              if (graded && i + 1 < NP) VZ.rrect(ctx, r.x, r.y + bh + 2, r.w, bh, 5, { stroke: C.rose, width: 2 });
            });
            VZ.text(ctx, on ? 'graded: 4 places, the answer' : 'graded: 11 places, 4 of them answer', s.w / 2, 190, { size: 13, weight: 700, align: 'center', color: on ? C.green : C.rose });
            VZ.text(ctx, on ? 'response loss 0.037 · right 96 %' : 'response loss 0.088 · right 93 %', s.w / 2, 208, { size: 12.5, align: 'center' });
          } });
      }
    }
  };
})());
