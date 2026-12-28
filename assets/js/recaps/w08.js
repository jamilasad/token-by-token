/* Recaps of Week 8: Backpropagation: build an autograd engine.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w08-1'  computational graphs
     'w08-2'  forward and backward pass
     'w08-3'  local gradients
     'w08-4'  topological order
     'w08-5'  a Value class with autograd
   Entry: { week: 'w08', hash: section id in lessons/w08-backprop.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number as short as it can be, with a real minus sign; par: in brackets when negative */
  function fv(v, d) { var t = String(+Math.abs(v).toFixed(d == null ? 2 : d)); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function par(v) { var t = fv(v); return t.charAt(0) === '−' ? '(' + t + ')' : t; }
  /* several pieces of text on one line, each with its own color, centered on cx: [[text, color], ...] */
  function line(ctx, parts, cx, y, size) {
    var o = function (p) { return { size: size || 13, mono: true, weight: 700, color: p[1] || C.dim }; };
    var x = cx - VZ.sum(parts.map(function (p) { return VZ.measure(ctx, p[0], o(p)); })) / 2;
    parts.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, o(p)); });
  }
  /* a small number on a dark back, so that no arrow runs through it */
  function tag(ctx, text, x, y, color) {
    var o = { size: 12, mono: true, weight: 700, align: 'center', color: color }, w = VZ.measure(ctx, text, o) + 6;
    VZ.rrect(ctx, x - w / 2, y - 8, w, 16, 4, { fill: C.bg });
    VZ.text(ctx, text, x, y, o);
  }
  /* the graph of L = (a·b + c)², from left to right. box(id) draws one box; returns the places */
  var EDGES = [['a', 'q'], ['b', 'q'], ['q', 's'], ['c', 's'], ['s', 'L']];
  function graph(ctx, width, bh, ys, box, lit) {
    var bw = 48, step = (width - 16 - bw) / 3;
    function X(i) { return 8 + bw / 2 + i * step; }
    var at = { a: [X(0), ys[0]], b: [X(0), ys[1]], c: [X(0), ys[2]], q: [X(1), (ys[0] + ys[1]) / 2] };
    at.s = [X(2), (at.q[1] + ys[2]) / 2]; at.L = [X(3), at.s[1]];
    var mid = {};
    EDGES.forEach(function (e) {
      var A = at[e[0]], B = at[e[1]], x0 = A[0] + bw / 2, x1 = B[0] - bw / 2, k = e[0] + e[1];
      var dy = e[1] === 'L' ? 0 : (A[1] < B[1] ? -9 : 9);
      VZ.arrow(ctx, x0 + 1, A[1], x1 - 1, B[1] + dy, { color: lit && lit[k] ? C.rose : C.axis, width: lit && lit[k] ? 2.4 : 1.6, head: 7 });
      mid[k] = [(x0 + x1) / 2, (A[1] + B[1] + dy) / 2];
    });
    Object.keys(at).forEach(function (id) { box(id, at[id][0] - bw / 2, at[id][1] - bh / 2, bw, bh); });
    mid.at = at;
    return mid;
  }

  return {
    'w08-1': {
      week: 'w08', hash: 'graph', short: 'Computational graph', title: 'A formula is a graph',
      points: [
        'A <b>computational graph</b> has one box for every <span class="k k-x">value</span> and one arrow for each use of it.',
        'The <b>forward pass</b> fills in the values, from the inputs to the result. Boxes without incoming arrows are the inputs.',
        'Any formula breaks into small steps. Here \\({L = (a \\cdot b + c)^2}\\) becomes<br>\\({q = a \\cdot b}\\), \\({s = q + c}\\), \\({L = s^2}\\).'
      ],
      caption: 'Move c and see which boxes change: s and L. No arrow leads from c to q.',
      fig: function (el) {
        VZ.stage(el, { height: 196, testWidths: W, state: { c: 4 },
          controls: [{ type: 'slider', key: 'c', label: 'c', min: -8, max: 7, step: 0.5, value: 4, fmt: function (v) { return fv(v); } }],
          draw: function (ctx, s, st) {
            var c = st.c, sum = -6 + c, V = { a: 2, b: -3, c: c, q: -6, s: sum, L: sum * sum };
            var moved = c !== 4;
            var G = graph(ctx, s.w, 42, [33, 87, 141], function (id, x, y, w, h) {
              var hot = id === 'c' || (moved && (id === 's' || id === 'L'));
              VZ.rrect(ctx, x, y, w, h, 7, { fill: C.panel, stroke: hot ? C.blue : C.axis, width: hot ? 2 : 1.2 });
              VZ.text(ctx, id, x + w / 2, y + 12, { size: 12, color: C.dim, align: 'center', weight: 700 });
              VZ.text(ctx, fv(V[id]), x + w / 2, y + 30, { size: 13.5, mono: true, weight: 700, color: C.blue, align: 'center' });
            });
            /* each step stands next to the box that it makes */
            VZ.text(ctx, 'q = a·b', G.at.q[0], G.at.q[1] - 31, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, 's = q + c', G.at.s[0], G.at.s[1] + 34, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, 'L = s²', G.at.L[0], G.at.L[1] + 34, { size: 12, color: C.dim, align: 'center' });
            line(ctx, [['L = (−6 + ' + par(c) + ')² = '], [fv(V.L), C.blue]], s.w / 2, 179, 13);
          } });
      }
    },

    'w08-2': {
      week: 'w08', hash: 'backward', short: 'Backward pass', title: 'The backward pass',
      points: [
        'The <b>backward pass</b> starts with 1 at the result L. Then it goes back, against the arrows.',
        'Each arrow passes back: the <span class="k k-e">gradient</span> of its output × its <span class="k k-w">local gradient</span>. <b>One pass</b> gives every gradient.',
        'A value <b>used twice</b> gets a gradient from each use. <b>Add them</b> (<code>+=</code>). Every gradient starts at 0.'
      ],
      caption: 'Blue: values. Amber: local slopes. Rose: gradients. Go back step by step.',
      fig: function (el) {
        VZ.stage(el, { height: 214, testWidths: W, state: { k: 3 },
          controls: [{ type: 'slider', key: 'k', label: 'Steps back', min: 0, max: 3, step: 1, value: 3, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var k = Math.round(st.k), V = { a: 2, b: -3, c: 4, q: -6, s: -2, L: 4 };
            var G = { L: 1, s: -4, q: -4, c: -4, a: 12, b: -8 }, WHEN = { L: 0, s: 1, q: 2, c: 2, a: 3, b: 3 };
            var lit = [{}, { sL: 1 }, { qs: 1, cs: 1 }, { aq: 1, bq: 1 }][k];
            var mid = graph(ctx, s.w, 44, [34, 87, 140], function (id, x, y, w, h) {
              var have = WHEN[id] <= k, fresh = WHEN[id] === k;
              VZ.rrect(ctx, x, y, w, h, 7, { fill: C.panel, stroke: fresh ? C.rose : C.axis, width: fresh ? 2 : 1.2 });
              VZ.text(ctx, id + ' = ' + fv(V[id]), x + w / 2, y + 12, { size: 11.5, color: C.blue, align: 'center', weight: 700 });
              if (have) VZ.text(ctx, fv(G[id]), x + w / 2, y + 31, { size: 14, mono: true, weight: 700, color: C.rose, align: 'center' });
              else VZ.line(ctx, x + 14, y + 33, x + w - 14, y + 33, { color: C.dim, width: 1.5, dash: [3, 3] });
            }, lit);
            tag(ctx, '−3', mid.aq[0], mid.aq[1], C.amber);
            tag(ctx, '2', mid.bq[0], mid.bq[1], C.amber);
            tag(ctx, '1', mid.qs[0], mid.qs[1], C.amber);
            tag(ctx, '1', mid.cs[0], mid.cs[1], C.amber);
            tag(ctx, '−4', mid.sL[0], mid.sL[1] - 11, C.amber);
            var cx = s.w / 2;
            if (k === 0) line(ctx, [['start: the gradient of L is '], ['1', C.rose]], cx, 186);
            if (k === 1) line(ctx, [['s gets ', C.ink], ['1', C.rose], [' × '], ['(−4)', C.amber], [' = '], ['−4', C.rose]], cx, 186);
            if (k === 2) line(ctx, [['q and c get ', C.ink], ['−4', C.rose], [' × '], ['1', C.amber], [' = '], ['−4', C.rose]], cx, 186);
            if (k === 3) {
              line(ctx, [['a gets ', C.ink], ['−4', C.rose], [' × '], ['(−3)', C.amber], [' = '], ['12', C.rose]], cx, 178);
              line(ctx, [['b gets ', C.ink], ['−4', C.rose], [' × '], ['2', C.amber], [' = '], ['−8', C.rose]], cx, 196);
            }
          } });
      }
    },

    'w08-3': {
      week: 'w08', hash: 'local', short: 'Local gradient', title: 'The slope of one step',
      points: [
        'The <span class="k k-w">local gradient</span> is the slope of <b>one step</b>: how far its output moves if one input rises by 1.',
        '<b>Product:</b> each input gets the <b>other</b> one. <b>Sum:</b> 1. <b>Square</b> \\(x^2\\): \\({2x}\\). <b>Tanh:</b> nearly 0 far from 0.',
        '<b>Chain rule:</b> the <span class="k k-e">gradient</span> of an input is the gradient of the output × the local gradient.'
      ],
      caption: 'Choose a step. Amber is its slope, rose is what goes back.',
      fig: function (el) {
        var S = {
          mul: { name: 'q = a·b', ins: [['a', '2', '−3'], ['b', '−3', '2']], out: '−6', check: 'raise a by 1: q goes −6 → −9', back: [['q has '], ['−4', 1], [', so a gets '], ['−4', 1], [' × '], ['(−3)', 2], [' = '], ['12', 1]] },
          sum: { name: 's = q + c', ins: [['q', '−6', '1'], ['c', '4', '1']], out: '−2', check: 'raise q by 1: s goes −2 → −1', back: [['s has '], ['−4', 1], [', so q gets '], ['−4', 1], [' × '], ['1', 2], [' = '], ['−4', 1]] },
          sq: { name: 'L = s²', ins: [['s', '−2', '2s = −4']], out: '4', check: 'raise s by 0.01: L moves −0.0399', back: [['L has '], ['1', 1], [', so s gets '], ['1', 1], [' × '], ['(−4)', 2], [' = '], ['−4', 1]] }
        };
        VZ.stage(el, { height: 174, testWidths: W, state: { k: 'mul' },
          controls: [{ type: 'seg', key: 'k', label: 'Step', options: [['mul', 'Product'], ['sum', 'Sum'], ['sq', 'Square']] }],
          draw: function (ctx, s, st) {
            var D = S[st.k], two = D.ins.length === 2, x1 = s.w - 96;
            D.ins.forEach(function (r, i) {
              var y = two ? 30 + i * 62 : 61, ty = two ? 61 + (i ? 13 : -13) : 61;
              VZ.rrect(ctx, 8, y - 20, 76, 40, 7, { fill: C.panel, stroke: C.axis, width: 1.2 });
              VZ.text(ctx, r[0] + ' = ' + r[1], 46, y, { size: 13.5, mono: true, weight: 700, color: C.blue, align: 'center' });
              VZ.arrow(ctx, 87, y, x1 - 3, ty, { color: C.axis, width: 1.6 });
              tag(ctx, two ? 'slope ' + r[2] : r[2], (87 + x1) / 2, (y + ty) / 2, C.amber);
            });
            VZ.rrect(ctx, x1, 37, 88, 48, 8, { fill: C.panel, stroke: C.blue, width: 1.8 });
            VZ.text(ctx, D.name, x1 + 44, 51, { size: 12, color: C.dim, align: 'center', weight: 700 });
            VZ.text(ctx, D.out, x1 + 44, 71, { size: 15, mono: true, weight: 700, color: C.blue, align: 'center' });
            VZ.text(ctx, D.check, s.w / 2, 132, { size: 12.5, align: 'center', color: C.teal, weight: 600 });
            line(ctx, D.back.map(function (p) { return [p[0], p[1] === 1 ? C.rose : p[1] === 2 ? C.amber : C.ink]; }), s.w / 2, 156, 12.5);
          } });
      }
    },

    'w08-5': {
      week: 'w08', hash: 'engine', short: 'Value class', title: 'A Value class with autograd',
      points: [
        'A <code>Value</code> holds its <span class="k k-x">number</span>, its <span class="k k-e">grad</span> and its <b>sources</b>: each input with its <span class="k k-w">local gradient</span>.',
        '<code>backpropagate</code> reads the list of Values <b>from the end</b>:<br><code>source.grad += v.grad * local</code>',
        'With this engine, a <b>network with hidden units</b> learned: build the graph, pass back, update every weight, repeat.'
      ],
      caption: 'L\u00a0=\u00a0(a·b\u00a0+\u00a0c)² in the engine. Switch between the two passes and watch grad.',
      fig: function (el) {
        var R = [['a', '2', [], '12'], ['b', '−3', [], '−8'], ['c', '4', [], '−4'], ['q', '−6', [['a', '−3'], ['b', '2']], '−4'],
                 ['s', '−2', [['q', '1'], ['c', '1']], '−4'], ['L', '4', [['s', '−2'], ['s', '−2']], '1']];
        VZ.stage(el, { height: 204, testWidths: W, state: { m: 'back' },
          controls: [{ type: 'seg', key: 'm', label: 'After', options: [['fwd', 'Forward'], ['back', 'Backward']] }],
          draw: function (ctx, s, st) {
            var back = st.m === 'back', nx = 12, vx = 62, sx = 78, gx = s.w - 12, o = { size: 11.5, color: C.dim };
            VZ.text(ctx, 'number', vx, 16, { size: 11.5, color: C.dim, align: 'right' });
            VZ.text(ctx, 'sources, with slopes', sx, 16, o);
            VZ.text(ctx, 'grad', gx, 16, { size: 11.5, color: C.dim, align: 'right' });
            VZ.line(ctx, 8, 27, s.w - 8, 27, { color: C.axis, width: 1 });
            R.forEach(function (r, i) {
              var y = 41 + i * 22;
              VZ.text(ctx, r[0], nx, y, { size: 13, mono: true, weight: 700 });
              VZ.text(ctx, r[1], vx, y, { size: 13, mono: true, weight: 700, color: C.blue, align: 'right' });
              var x = sx;
              if (!r[2].length) VZ.text(ctx, 'none', x, y, o);
              r[2].forEach(function (p) {
                var m = { size: 12, mono: true, color: C.dim };
                x += VZ.text(ctx, '(' + p[0] + ', ', x, y, m);
                x += VZ.text(ctx, p[1], x, y, { size: 12, mono: true, color: C.amber, weight: 700 });
                x += VZ.text(ctx, ')', x, y, m) + 7;
              });
              VZ.text(ctx, back ? r[3] : '0', gx, y, { size: 13, mono: true, weight: 700, color: back ? C.rose : C.dim, align: 'right' });
            });
            VZ.line(ctx, 8, 168, s.w - 8, 168, { color: C.axis, width: 1 });
            VZ.text(ctx, back ? 'turns: L, s, c, q, b, a' : 'every grad starts at 0', s.w / 2, 185, { size: 12.5, align: 'center', weight: 600, color: C.ink });
          } });
      }
    }
  };
})());
