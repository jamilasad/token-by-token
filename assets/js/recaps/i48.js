/* Recaps of Industry week 48: Governance and shipping responsibly.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'i48-1'  privacy and data handling
     'i48-2'  licenses and copyright
     'i48-3'  bias and fairness testing
     'i48-4'  model and system cards
     'i48-5'  regulation and incident response
   Entry: { week: 'i48', hash: section id in lessons/i48-governance.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  return {
    'i48-1': {
      week: 'i48', hash: 'privacy', short: 'Hold less', title: 'Privacy: hold less',
      points: [
        '<b>Personal data</b> is any information about a person who can be identified. One piece can be enough, or several pieces together.',
        '<b>Hold less</b>: collect only what the task needs, and delete it on time. What you do not hold cannot leak.',
        '<b>Redaction</b> puts a placeholder like [EMAIL] in place of a detail. Rules find only fixed shapes: they miss an address written in words.'
      ],
      caption: 'Run the rules and compare what would be stored.',
      fig: function (el) {
        var PARTS = [['I paid with '], ['4111 1111 1111 1111', '[CARD]'], ['. Write to '], ['ana@example.com', '[EMAIL]'], [' or call '], ['+1 555 010 0199', '[PHONE]'], ['.']];
        VZ.stage(el, { height: 174, testWidths: W, state: { run: false },
          controls: [{ type: 'toggle', key: 'run', label: 'Run the rules' }],
          draw: function (ctx, s, st) {
            var M = 10, o = { size: 14, mono: true }, x = M, y = 43, max = s.w - M;
            VZ.text(ctx, st.run ? 'what Harbor would store' : 'the message', M, 14, { size: 12.5, color: C.dim, weight: 600 });
            PARTS.forEach(function (p) {
              var found = p.length > 1, str = found && st.run ? p[1] : p[0], col = found ? (st.run ? C.green : C.rose) : C.ink;
              /* a detail stays in one piece; the other words may break */
              (found ? [str] : str.match(/\s+|[^\s]+/g)).forEach(function (w) {
                var ww = VZ.measure(ctx, w, o);
                if (x + ww > max && x > M) { x = M; y += 26; if (/^\s+$/.test(w)) return; }
                if (found) VZ.rrect(ctx, x - 2, y - 11, ww + 4, 22, 4, { fill: VZ.alpha(col, 0.22) });
                VZ.text(ctx, w, x, y, { size: 14, mono: true, color: col, weight: found ? 700 : 400 });
                x += ww;
              });
            });
            VZ.text(ctx, st.run ? '3 details replaced' : '3 details of a person', M, 159, { size: 13, weight: 700, color: st.run ? C.green : C.rose });
          } });
      }
    },

    'i48-2': {
      week: 'i48', hash: 'licenses', short: 'Licenses add up', title: 'Licenses add up',
      points: [
        'A <b>license</b> is the text that says what you may do. You can download a model, but that does not always mean you may use it.',
        'A product has many parts, and each part brings its own terms. <b>The strictest license decides.</b>',
        'Keep a list of every part, with name, version, source, license and date. Respect opt-outs too, and ask a lawyer.'
      ],
      caption: 'Harbor’s parts, with invented licenses. Switch what Harbor wants to do.',
      fig: function (el) {
        var PARTS = [['base model', 'any use'], ['adapter', 'any use, name the author'], ['tuning dataset', 'research only'], ['embedding model', 'any use'], ['code', 'any use']];
        VZ.stage(el, { height: 192, testWidths: W, state: { use: 'research' },
          controls: [{ type: 'seg', key: 'use', label: '', options: [['research', 'research'], ['sell', 'sell it']] }],
          draw: function (ctx, s, st) {
            var M = 8, sell = st.use === 'sell';
            PARTS.forEach(function (p, i) {
              var y = 8 + i * 30, stop = sell && i === 2;
              VZ.rrect(ctx, M, y, s.w - 2 * M, 26, 6, { fill: stop ? VZ.alpha(C.rose, 0.2) : C.panel, stroke: stop ? C.rose : null, width: 2 });
              VZ.text(ctx, p[0], M + 8, y + 13.5, { size: 12.5, weight: 700 });
              VZ.text(ctx, p[1], s.w - M - 8, y + 13.5, { size: 12, color: stop ? C.rose : C.dim, weight: stop ? 700 : 500, align: 'right' });
            });
            VZ.text(ctx, sell ? 'The tuning dataset stops it.' : 'Every part allows research.', M, 177, { size: 13, weight: 700, color: sell ? C.rose : C.green });
          } });
      }
    }
  };
})());
