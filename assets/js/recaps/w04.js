/* Recaps of Week 4: Calculus for learning machines.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w04-1'  slope and derivative
     'w04-2'  partial derivatives
     'w04-3'  the gradient vector
     'w04-4'  the chain rule
     'w04-5'  numerical vs analytic gradients
     'w04-6'  powers and logarithms
   Entry: { week: 'w04', hash: section id in lessons/w04-calculus.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number as short as it can be, with a real minus sign; par: in brackets when negative */
  function fv(v, d) { var t = String(+Math.abs(v).toFixed(d == null ? 2 : d)); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function par(v) { var t = fv(v); return t.charAt(0) === '−' ? '(' + t + ')' : t; }
  /* a small chart without ticks: the box in pixels and the two ranges */
  function chart(ctx, x, y, w, h, xr, yr) { return VZ.plot(ctx, { x: x, y: y, w: w, h: h }, { bare: true, xmin: xr[0], xmax: xr[1], ymin: yr[0], ymax: yr[1] }); }
  /* a straight line through (x, y) with the slope m, from xa to xb */
  function through(ctx, P, x, y, m, xa, xb, o) {
    ctx.save(); ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip();
    VZ.line(ctx, P.X(xa), P.Y(y + m * (xa - x)), P.X(xb), P.Y(y + m * (xb - x)), o);
    ctx.restore();
  }

  return {
    'w04-1': {
      week: 'w04', hash: 'slope', short: 'Slope', title: 'Slope and derivative',
      points: [
        '<span class="k k-w">Slope</span> is rise ÷ run. The <b>derivative</b> is what the slopes head for as the step h shrinks to 0.',
        'If the derivative is 2, a nudge of 0.01 moves the output by about 0.02.',
        '\\(x^2\\) has the slope \\(\\kw{2x}\\), and \\(x^n\\) has \\(\\kw{n\\,x^{n-1}}\\). The slope of \\(e^x\\) is its own height.'
      ],
      caption: 'Make the step h smaller and watch the slope of y\u00a0=\u00a0x² at x\u00a0=\u00a01.',
      fig: function (el) {
        var H = [1, 0.1, 0.01, 0.001];
        VZ.stage(el, { height: 212, testWidths: W, state: { i: 0 },
          controls: [{ type: 'slider', key: 'i', label: 'Step h', min: 0, max: 3, step: 1, value: 0, fmt: function (v) { return String(H[Math.round(v)]); } }],
          draw: function (ctx, s, st) {
            var h = H[Math.round(st.i)], rise = (1 + h) * (1 + h) - 1, m = rise / h;
            var P = chart(ctx, 8, 8, s.w - 16, 152, [-0.6, 2.4], [-0.6, 4.6]);
            VZ.line(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), { color: C.axis, width: 1 });
            VZ.fn(ctx, P, function (v) { return v * v; }, { color: C.blue, width: 3 });
            through(ctx, P, 1, 1, m, 0.2, 2.3, { color: C.amber, width: 2.2 });
            VZ.line(ctx, P.X(1), P.Y(1), P.X(1 + h), P.Y(1), { color: C.ink, width: 1.8, dash: [4, 4] });
            VZ.line(ctx, P.X(1 + h), P.Y(1), P.X(1 + h), P.Y((1 + h) * (1 + h)), { color: C.teal, width: 3 });
            VZ.circle(ctx, P.X(1 + h), P.Y((1 + h) * (1 + h)), 4, { fill: C.blue });
            VZ.circle(ctx, P.X(1), P.Y(1), 5.5, { fill: C.amber, stroke: C.bg, width: 1.5 });
            VZ.text(ctx, 'x = 1', P.X(1) - 9, P.Y(1) - 10, { size: 12, align: 'right', color: C.amber, weight: 700 });
            VZ.text(ctx, 'y = x²', 12, 17, { size: 12, color: C.blue, weight: 700 });
            VZ.text(ctx, 'rise ' + fv(rise, 6) + ' ÷ run ' + fv(h, 3) + ' = ' + fv(m, 3), s.w / 2, 174, { size: 13, mono: true, weight: 700, align: 'center', color: C.amber });
            VZ.text(ctx, 'The slopes head for 2.', s.w / 2, 196, { size: 12.5, align: 'center' });
          } });
      }
    },

    'w04-2': {
      week: 'w04', hash: 'partial', short: 'Partial derivative', title: 'Partial derivatives',
      points: [
        'A <b>partial derivative</b> is the <span class="k k-w">slope</span> for one input, while all the others are held still.',
        'For \\(L = x^2 + 3y^2\\): \\({\\dfrac{\\partial L}{\\partial x} = \\kw{2x}}\\) and \\({\\dfrac{\\partial L}{\\partial y} = \\kw{6y}}\\).',
        'At \\((2, 1)\\) the slopes are <b>4 and 6</b>, one for each input.'
      ],
      caption: 'Choose which input moves. The other one stays still.',
      fig: function (el) {
        VZ.stage(el, { height: 204, testWidths: W, state: { k: 'x' },
          controls: [{ type: 'seg', key: 'k', label: 'Move', options: [['x', 'Move x'], ['y', 'Move y']] }],
          draw: function (ctx, s, st) {
            var w = (s.w - 24) / 2;
            [['x', 'x moves, y = 1', [-1, 3.2], 2, 4, function (v) { return v * v + 3; }],
             ['y', 'y moves, x = 2', [-1, 1.8], 1, 6, function (v) { return 4 + 3 * v * v; }]].forEach(function (r, i) {
              var x0 = 8 + i * (w + 8), on = st.k === r[0];
              ctx.save(); ctx.globalAlpha *= on ? 1 : 0.35;
              VZ.rrect(ctx, x0, 4, w, 144, 8, { fill: C.panel });
              VZ.text(ctx, r[1], x0 + w / 2, 19, { size: 12, weight: 700, align: 'center' });
              var P = chart(ctx, x0 + 6, 30, w - 12, 92, r[2], [0, 13]), at = r[3];
              VZ.line(ctx, P.x, P.Y(0), P.x + P.w, P.Y(0), { color: C.axis, width: 1 });
              VZ.fn(ctx, P, r[5], { color: C.blue, width: 3 });
              var d = i ? 0.45 : 0.9;
              through(ctx, P, at, 7, r[4], at - d, at + d, { color: C.amber, width: 2.4 });
              VZ.circle(ctx, P.X(at), P.Y(7), 5, { fill: C.blue, stroke: C.bg, width: 1.5 });
              VZ.text(ctx, 'slope ' + r[4], x0 + w / 2, 135, { size: 13, weight: 700, align: 'center', color: C.amber });
              ctx.restore();
            });
            var x = st.k === 'x';
            VZ.text(ctx, (x ? 'x = 2.01, y = 1:  L = 7.0401' : 'x = 2, y = 1.01:  L = 7.0603'), s.w / 2, 167, { size: 12, mono: true, align: 'center', color: C.teal });
            VZ.text(ctx, (x ? '0.0401 ÷ 0.01 = 4.01, near 4' : '0.0603 ÷ 0.01 = 6.03, near 6'), s.w / 2, 189, { size: 12, mono: true, align: 'center', weight: 700, color: C.amber });
          } });
      }
    },

    'w04-3': {
      week: 'w04', hash: 'gradient', short: 'Gradient', title: 'The gradient',
      points: [
        'The <span class="k k-e">gradient</span> is the list of all partial derivatives. At \\((2, 1)\\) it is \\(\\ke{(4, 6)}\\).',
        'It points the way of <b>steepest rise</b>. Against it, L falls fastest.',
        'So step the other way: \\({(2, 1) - 0.1 \\times \\ke{(4, 6)} = (1.6, 0.4)}\\). L falls from 7 to 3.04.'
      ],
      caption: 'Turn the step and read how fast L changes.',
      fig: function (el) {
        VZ.stage(el, { height: 214, testWidths: W, state: { a: 0 },
          controls: [{ type: 'slider', key: 'a', label: 'Angle to gradient', min: 0, max: 180, step: 5, value: 0, fmt: function (v) { return v + '°'; } }],
          draw: function (ctx, s, st) {
            var u = 34, ox = s.w / 2 - 0.3 * u, oy = 6 + 2.8 * u;
            function X(v) { return ox + v * u; } function Y(v) { return oy - v * u; }
            ctx.save(); ctx.beginPath(); ctx.rect(4, 4, s.w - 8, 160); ctx.clip();
            [1, 3, 7].forEach(function (L) {
              VZ.poly(ctx, VZ.linspace(0, 2 * Math.PI, 90).map(function (t) { return [X(Math.sqrt(L) * Math.cos(t)), Y(Math.sqrt(L / 3) * Math.sin(t))]; }), { stroke: L === 7 ? C.blue : C.axis, width: L === 7 ? 2.4 : 1.2 });
            });
            ctx.restore();
            VZ.label(ctx, 'L = 7', X(-2.2), Y(-0.85), { size: 11.5, color: C.blue, fill: C.bg, align: 'center' });
            var g = Math.atan2(6, 4), a = g + st.a * Math.PI / 180, len = Math.hypot(4, 6) * 0.25;
            VZ.arrow(ctx, X(2), Y(1), X(3), Y(2.5), { color: C.rose, width: 6, head: 14 });
            VZ.arrow(ctx, X(2), Y(1), X(2 + len * Math.cos(a)), Y(1 + len * Math.sin(a)), { color: C.teal, width: 2.6, head: 10 });
            VZ.circle(ctx, X(2), Y(1), 5.5, { fill: C.blue, stroke: C.bg, width: 1.5 });
            VZ.text(ctx, '(4, 6)', X(3) + 9, Y(2.5) + 4, { size: 12, weight: 700, color: C.rose });
            var rate = Math.hypot(4, 6) * Math.cos(st.a * Math.PI / 180);
            var say = st.a === 0 ? 'along the gradient: fastest rise' : st.a === 90 ? 'along the level line: no change' : st.a === 180 ? 'against the gradient: fastest fall' : st.a < 90 ? 'L rises, but more slowly' : 'L falls, but more slowly';
            VZ.text(ctx, 'the step changes L at the rate ' + fv(rate), s.w / 2, 178, { size: 12.5, weight: 700, align: 'center', color: C.teal });
            VZ.text(ctx, say, s.w / 2, 199, { size: 12.5, align: 'center' });
          } });
      }
    },

    'w04-4': {
      week: 'w04', hash: 'chain', short: 'Chain rule', title: 'The chain rule',
      points: [
        'When one step feeds the next, each step <b>multiplies</b> a nudge by its own <span class="k k-w">local slope</span>.',
        'The slope of the chain is the <b>product</b>, not the sum: \\(\\kw{\\frac{dy}{dx}} = \\kw{\\frac{dy}{dv}} \\cdot \\kw{\\frac{dv}{du}} \\cdot \\kw{\\frac{du}{dx}}\\)',
        '<b>One slope of 0 stops the nudge.</b> The rule is a promise for small nudges.'
      ],
      caption: 'Move x. At x\u00a0=\u00a00.5 the middle slope is 0.',
      fig: function (el) {
        VZ.stage(el, { height: 190, testWidths: W, state: { x: 1.5 },
          controls: [{ type: 'slider', key: 'x', label: 'x', min: -0.5, max: 2, step: 0.25, value: 1.5, fmt: function (v) { return fv(v); } }],
          draw: function (ctx, s, st) {
            function yOf(x) { var u = 2 * x - 1; return 3 - 0.5 * u * u; }
            var x = st.x, u = 2 * x - 1, v = u * u, y = yOf(x), m = 2 * u, gap = 26, bw = (s.w - 16 - 3 * gap) / 4;
            [['x', x], ['u', u], ['v', v], ['y', y]].forEach(function (b, i) {
              var bx = 8 + i * (bw + gap);
              VZ.rrect(ctx, bx, 8, bw, 50, 8, { fill: C.panel, stroke: C.blue, width: 1.5 });
              VZ.text(ctx, b[0], bx + bw / 2, 22, { size: 12, color: C.dim, align: 'center' });
              VZ.text(ctx, fv(b[1]), bx + bw / 2, 43, { size: 14, mono: true, weight: 700, align: 'center', color: C.blue });
              if (i < 3) {
                var mid = bx + bw + gap / 2;
                VZ.arrow(ctx, bx + bw + 3, 33, bx + bw + gap - 3, 33, { color: C.dim, head: 7 });
                VZ.text(ctx, ['2x − 1', 'u²', '3 − 0.5v'][i], mid, 74, { size: 11.5, align: 'center', color: C.dim });
                VZ.text(ctx, '× ' + par([2, m, -0.5][i]), mid, 93, { size: 12.5, align: 'center', weight: 700, color: C.amber });
              }
            });
            var total = 2 * m * -0.5;
            VZ.text(ctx, 'slope: 2 × ' + par(m) + ' × (−0.5) = ' + fv(total), s.w / 2, 121, { size: 12.5, mono: true, weight: 700, align: 'center', color: C.amber });
            VZ.text(ctx, 'Nudge x by 0.1. y moves by:', s.w / 2, 147, { size: 12, align: 'center' });
            VZ.text(ctx, 'chain says ' + fv(total * 0.1, 3) + ', real ' + fv(yOf(x + 0.1) - y, 3), s.w / 2, 170, { size: 12.5, mono: true, align: 'center', color: C.teal });
          } });
      }
    },

    'w04-5': {
      week: 'w04', hash: 'numerical', short: 'Check by nudging', title: 'Check a slope with a nudge',
      points: [
        '<b>Analytic:</b> rules give a formula. <b>Numerical:</b> nudge the input, run the function again, and divide.',
        '<span class="k k-t">Central difference:</span> \\({(f(x+h) - f(x-h)) / 2h}\\). It is much more exact than a nudge to one side.',
        'The nudge knows no formula, so it can catch a wrong one. A good h is near \\(10^{-5}\\).'
      ],
      caption: 'f(x)\u00a0=\u00a0(2x − 1)² at x\u00a0=\u00a01.5. Nudge to one side, then to both.',
      fig: function (el) {
        VZ.stage(el, { height: 204, testWidths: W, state: { m: 'one' },
          controls: [{ type: 'seg', key: 'm', label: 'Nudge', options: [['one', 'One side'], ['both', 'Both sides']] }],
          draw: function (ctx, s, st) {
            var both = st.m === 'both', gap = 8, bw = (s.w - 16 - 2 * gap) / 3;
            function X(i) { return 8 + i * (bw + gap) + bw / 2; }
            VZ.text(ctx, 'f(x) = (2x − 1)², h = 0.1', s.w / 2, 16, { size: 12.5, weight: 700, align: 'center', color: C.blue });
            [['1.4', '3.24'], ['1.5', '4'], ['1.6', '4.84']].forEach(function (r, i) {
              var used = i === 2 || i === (both ? 0 : 1);
              ctx.save(); ctx.globalAlpha *= used ? 1 : 0.4;
              VZ.rrect(ctx, X(i) - bw / 2, 30, bw, 48, 8, { fill: C.panel, stroke: used ? C.teal : null, width: 1.8 });
              VZ.text(ctx, 'x = ' + r[0], X(i), 44, { size: 12, align: 'center', color: C.dim });
              VZ.text(ctx, 'f = ' + r[1], X(i), 64, { size: 13, mono: true, weight: 700, align: 'center', color: C.blue });
              ctx.restore();
            });
            var x0 = X(both ? 0 : 1), x1 = X(2);
            VZ.poly(ctx, [[x0, 82], [x0, 90], [x1, 90], [x1, 82]], { stroke: C.teal, width: 2, close: false });
            VZ.text(ctx, both ? 'distance 0.2' : 'distance 0.1', (x0 + x1) / 2, 104, { size: 11.5, align: 'center', color: C.teal });
            VZ.text(ctx, both ? '(4.84 − 3.24) ÷ 0.2 = 8' : '(4.84 − 4) ÷ 0.1 = 8.4', s.w / 2, 128, { size: 13, mono: true, weight: 700, align: 'center', color: C.teal });
            VZ.text(ctx, 'formula: 2u × 2 = 8', s.w / 2, 150, { size: 13, mono: true, weight: 700, align: 'center', color: C.amber });
            VZ.text(ctx, both ? 'The nudge agrees with the formula.' : 'Close to 8, but too high:', s.w / 2, 172, { size: 12.5, align: 'center' });
            VZ.text(ctx, both ? 'The formula passes the check.' : 'the curve bends upward.', s.w / 2, 189, { size: 12.5, align: 'center' });
          } });
      }
    },

    'w04-6': {
      week: 'w04', hash: 'powers', short: 'Powers and logs', title: 'Powers and logarithms',
      points: [
        'Multiply powers of one number: <b>add</b> the powers. Divide: <b>subtract</b> them. A minus sign means 1 divided by. A power of \\(1/n\\) is the <b>n-th root</b>: \\(9^{1/2} = 3\\) and \\(8^{1/3} = 2\\).',
        'A <b>logarithm</b> asks for the power: \\(\\log_2 8 = 3\\), because \\(2^3 = \\kx{8}\\).',
        'So a product becomes a sum, a <b>ratio becomes a difference</b>, and a power becomes a factor: \\(\\log(p^7) = 7 \\log p\\). Also \\(\\log(1/p) = -\\log p\\).'
      ],
      caption: 'Each block multiplies by 2. Change the number of blocks.',
      fig: function (el) {
        VZ.stage(el, { height: 176, testWidths: W, state: { k: 3 },
          controls: [{ type: 'slider', key: 'k', label: 'Power', min: -3, max: 5, step: 1, value: 3, fmt: function (v) { return fv(v); } }],
          draw: function (ctx, s, st) {
            var k = Math.round(st.k), n = Math.abs(k), neg = k < 0, v = Math.pow(2, n), val = neg ? '1/' + v : String(v);
            var b = 38, gap = 6, x0 = s.w / 2 - (5 * b + 4 * gap) / 2, y = 34, i, x;
            VZ.text(ctx, k === 0 ? 'No block: we stay at 1.' : neg ? '1 divided by ' + (n === 1 ? 'one block' : n + ' blocks') : n === 1 ? 'One block' : n + ' blocks', s.w / 2, 17, { size: 12.5, align: 'center' });
            for (i = 0; i < 5; i++) {
              x = x0 + i * (b + gap);
              if (i >= n) VZ.rrect(ctx, x, y, b, b, 7, { stroke: C.grid, width: 1.4, dash: [4, 4] });
              else {
                VZ.rrect(ctx, x, y, b, b, 7, neg ? { stroke: C.blue, width: 1.8, dash: [4, 4], fill: C.bg } : { fill: VZ.alpha(C.blue, 0.4), stroke: C.blue, width: 1.8 });
                VZ.text(ctx, neg ? '÷ 2' : '× 2', x + b / 2, y + b / 2, { size: 12.5, weight: 700, align: 'center' });
              }
            }
            var up = fv(k), o = { size: 21, weight: 700, mono: true, color: C.blue }, u = { size: 14, weight: 700, mono: true, color: C.ink }, rest = ' = ' + val;
            var w = VZ.measure(ctx, '2', o) + VZ.measure(ctx, up, u) + VZ.measure(ctx, rest, o);
            x = s.w / 2 - w / 2; x += VZ.text(ctx, '2', x, 104, o); x += VZ.text(ctx, up, x, 96, u); VZ.text(ctx, rest, x, 104, o);
            VZ.text(ctx, 'The reverse question: which power gives ' + val + '?', s.w / 2, 136, { size: 12, align: 'center', color: C.dim });
            VZ.text(ctx, 'log₂ ' + (neg ? '(' + val + ')' : val) + ' = ' + fv(k), s.w / 2, 157, { size: 14.5, weight: 700, align: 'center' });
          } });
      }
    }
  };
})());
