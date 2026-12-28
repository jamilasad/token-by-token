/* Recaps of Industry week 46: Production RAG and agents.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'i46-1'  indexing pipelines and freshness
     'i46-2'  access control in retrieval
     'i46-3'  workflows vs agents
     'i46-4'  human in the loop
     'i46-5'  retries, timeouts and recovery
   Entry: { week: 'i46', hash: section id in lessons/i46-production-rag-agents.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  return {
    'i46-1': {
      week: 'i46', hash: 'pipeline', short: 'Index pipeline', title: 'The index is a pipeline',
      points: [
        'An <b>indexing pipeline</b> is a job that runs often: connect, parse, chunk, embed, write. It keeps the search index up to date.',
        'It compares <b>fingerprints</b> and does only the work that changed. A fingerprint must cover the text <b>and</b> the access rights.',
        'A deleted document is simply missing, so the job compares names. It then writes a <b>tombstone</b>: a note that says what was deleted, and when.'
      ],
      caption: 'One day of edits at Harbor. Switch what the fingerprint covers, and compare the Bonus row.',
      fig: function (el) {
        VZ.stage(el, { height: 218, testWidths: W, state: { cover: 'text' },
          controls: [{ type: 'seg', key: 'cover', label: '', options: [['text', 'text only'], ['both', 'text and rights']] }],
          draw: function (ctx, s, st) {
            var M = 8, both = st.cover === 'both';
            var rows = [['Returns', '', 'leave'], ['Delivery', 'new text', 'embed'], ['Tent care', '', 'leave'], ['Bonus', 'only hr may read', both ? 'embed' : 'leave'], ['Lamp', '', 'leave'], ['Old stove', 'deleted', 'delete']];
            VZ.text(ctx, 'document', M + 8, 14, { size: 12, color: C.blue, weight: 600 });
            VZ.text(ctx, 'the edit', M + 92, 14, { size: 12, color: C.amber, weight: 600 });
            VZ.text(ctx, 'the job', s.w - M - 8, 14, { size: 12, color: C.dim, weight: 600, align: 'right' });
            rows.forEach(function (r, i) {
              var y = 26 + i * 25, bad = !both && r[0] === 'Bonus', col = r[2] === 'embed' ? C.violet : r[2] === 'delete' ? C.ink : C.dim;
              VZ.rrect(ctx, M, y, s.w - 2 * M, 22, 5, { fill: C.panel, stroke: bad ? C.rose : null, width: 1.6 });
              VZ.text(ctx, r[0], M + 8, y + 11.5, { size: 12.5, weight: 700, color: C.blue });
              VZ.text(ctx, r[1], M + 92, y + 11.5, { size: 12, color: C.amber });
              VZ.text(ctx, r[2], s.w - M - 8, y + 11.5, { size: 12.5, weight: 700, color: bad ? C.rose : col, align: 'right' });
            });
            VZ.text(ctx, both ? 'embed 2 · delete 1 · leave 3' : 'embed 1 · delete 1 · leave 4', M, 188, { size: 12.5, weight: 700 });
            VZ.text(ctx, both ? 'the new rights are in the index' : 'mistake: all staff still read Bonus', M, 206, { size: 12, weight: 600, color: both ? C.green : C.rose });
          } });
      }
    },

    'i46-4': {
      week: 'i46', hash: 'human', short: 'A person decides', title: 'A person in the loop',
      points: [
        '<b>A person in the loop</b>: some steps wait until a person says yes. The run saves its notes and ends. Waiting costs nothing.',
        'Every wait needs a <b>deadline</b> and a safe default. For a refund: pass the case to another person. Do not pay.',
        'The person sees the <b>exact action</b> and the reasons, and can approve, change or refuse. Also check a few other cases, chosen by chance.'
      ],
      caption: 'Ten refunds of one day. Move the limit: the larger ones wait for a person.',
      fig: function (el) {
        var LIST = [5, 8, 12, 15, 20, 25, 40, 60, 180, 300];
        VZ.stage(el, { height: 220, testWidths: W, state: { limit: 50 },
          controls: [{ type: 'slider', key: 'limit', label: 'Limit', min: 0, max: 300, step: 10, value: 50, fmt: function (v) { return '$' + Math.round(v); } }],
          draw: function (ctx, s, st) {
            var M = 8, x0 = 50, xw = s.w - x0 - 58, lim = st.limit, wait = LIST.filter(function (v) { return v > lim; }).length;
            var X = function (v) { return x0 + v / 300 * xw; };
            VZ.text(ctx, 'paid by the rule: ' + (LIST.length - wait), M, 14, { size: 12.5, weight: 700, color: C.green });
            VZ.text(ctx, 'waiting: ' + wait, s.w - M, 14, { size: 12.5, weight: 700, color: C.teal, align: 'right' });
            LIST.forEach(function (v, i) {
              var y = 27 + i * 19, w = v > lim, col = w ? C.teal : C.green;
              VZ.text(ctx, '$' + v, x0 - 7, y + 9, { size: 12, mono: true, weight: 600, align: 'right' });
              VZ.rrect(ctx, x0, y + 3, Math.max(3, X(v) - x0), 12, 3, { fill: w ? VZ.alpha(C.teal, 0.3) : C.green, stroke: w ? C.teal : null, width: 1.4, dash: [4, 3] });
              VZ.text(ctx, w ? 'waits' : 'paid', s.w - M, y + 9, { size: 12, weight: 700, color: col, align: 'right' });
            });
            VZ.line(ctx, X(lim), 25, X(lim), 213, { color: C.white, width: 2, dash: [5, 4] });
          } });
      }
    }
  };
})());
