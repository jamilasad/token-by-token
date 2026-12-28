/* Recaps of Week 5: Probability and information.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w05-1'  distributions and sampling
     'w05-2'  conditional probability and Bayes
     'w05-3'  softmax and logits
     'w05-4'  entropy and cross-entropy
     'w05-5'  maximum likelihood and KL
   Entry: { week: 'w05', hash: section id in lessons/w05-probability.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function bits(q) { return q > 0 ? Math.max(0, -Math.log(q) / Math.LN2) : 0; }
  function big(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }

  /* a number of any size, ending at x (right side). Large ones are written with a raised power of ten */
  function power(ctx, v, x, y, color) {
    var o = { size: 12, mono: true, color: color, align: 'right' };
    if (v < 10000) { VZ.text(ctx, v < 0.005 ? '≈ 0' : VZ.fmt(v, v < 100 ? 2 : 0), x, y, o); return; }
    var k = Math.floor(Math.log(v) / Math.LN10), up = String(k);
    var w = VZ.measure(ctx, up, { size: 11, mono: true });
    VZ.text(ctx, up, x, y - 5, { size: 11, mono: true, color: color, align: 'right' });
    VZ.text(ctx, VZ.fmt(v / Math.pow(10, k), 1) + '×10', x - w - 1, y, o);
  }

  /* the four words of the lesson, their chances and their letters */
  var WORDS = ['mat', 'sofa', 'floor', 'roof'], CH4 = [0.5, 0.25, 0.15, 0.1], LETTERS = [3, 4, 5, 4];
  function shade(i) { return VZ.mix(C.panel, C.blue, [0.82, 0.5, 0.66, 0.36][i]); }

  return {
    'w05-1': {
      week: 'w05', hash: 'distributions', short: 'Chances, sampling', title: 'Chances and sampling',
      points: [
        'A <b>distribution</b> gives every outcome a <span class="k k-x">chance</span>, none below 0. Together they <b>sum to 1</b>.',
        'To <b>sample</b> is to pick one at random. Over many picks, each comes about as often as its chance.',
        '<b>Expectation:</b> each number times its chance, added up. The average of many draws comes close to it.'
      ],
      caption: 'Draw one word, or many: 100, then 10,000, then a new start.',
      fig: function (el) {
        /* the same list of random numbers as in the lesson (seed 2) */
        var r = VZ.rng(2), U = [], I = [], N = [[0, 0, 0, 0]], k, u, j, row;
        for (k = 1; k <= 10000; k++) {
          u = r(); j = VZ.sample(CH4, u); U.push(u); I.push(j);
          row = N[k - 1].slice(); row[j]++; N.push(row);
        }
        VZ.stage(el, { height: 218, testWidths: W, state: { n: 1 },
          controls: [{ type: 'button', label: 'Draw one', primary: true, onClick: function (st) { st.n = Math.min(10000, st.n + 1); } },
                     { type: 'button', label: 'Many draws', onClick: function (st) { st.n = st.n < 100 ? 100 : st.n < 10000 ? 10000 : 1; } }],
          draw: function (ctx, s, st) {
            var n = st.n, rx = 8, rw = s.w - 16, c = 0, one = n <= 100;
            ctx.save(); ctx.translate(0, 5);
            VZ.text(ctx, one ? 'draw ' + n + ': u = ' + nd(U[n - 1]) + ' → ' + WORDS[I[n - 1]] : big(n) + ' draws', rx, 11, { size: 13, weight: 700 });
            CH4.forEach(function (v, i) {
              var x = rx + c * rw, w = v * rw, fill = shade(i);
              VZ.rrect(ctx, x + 0.5, 26, w - 1, 30, 4, { fill: fill });
              VZ.text(ctx, WORDS[i], x + w / 2, 35, { size: 11.5, weight: 700, align: 'center', color: VZ.on(fill) });
              VZ.text(ctx, nd(v), x + w / 2, 48, { size: 11, align: 'center', color: VZ.on(fill) });
              c += v;
            });
            /* the mark of u stands above and below the ruler, so that it never crosses a word */
            if (one) [[18, 27], [55, 66]].forEach(function (q) { VZ.line(ctx, rx + U[n - 1] * rw, q[0], rx + U[n - 1] * rw, q[1], { color: C.ink, width: 3 }); });
            /* shares of the draws (gray) against the true chances (blue marks) */
            var cw = rw / 4, base = 148, H = 60, sum = 0;
            VZ.text(ctx, 'gray: share of draws', rx, 76, { size: 11, color: C.dim });
            VZ.text(ctx, 'blue: chance', s.w - 8, 76, { size: 11, color: C.blue, align: 'right' });
            CH4.forEach(function (v, i) {
              var cx = rx + (i + 0.5) * cw, share = N[n][i] / n;
              sum += N[n][i] * LETTERS[i];
              if (share > 0) VZ.rrect(ctx, cx - 18, base - share * H, 36, share * H, 3, { fill: C.dim });
              VZ.line(ctx, cx - 26, base - v * H, cx + 26, base - v * H, { color: C.blue, width: 3 });
              VZ.text(ctx, WORDS[i] + ' ' + nd(share, n > 100 ? 3 : 2), cx, 161, { size: 11.5, align: 'center' });
            });
            VZ.line(ctx, rx, base + 0.5, rx + rw, base + 0.5, { color: C.axis, width: 1 });
            VZ.text(ctx, 'letters per word, average: ' + nd(sum / n), rx, 182, { size: 12, weight: 600 });
            VZ.text(ctx, 'expectation: 3.65', rx, 199, { size: 12, weight: 600, color: C.blue });
            ctx.restore();
          } });
      }
    },

    'w05-2': {
      week: 'w05', hash: 'conditional', short: 'With a condition', title: 'Chances with a condition',
      points: [
        '\\(P(A \\mid \\kt{B})\\): keep only the cases that match <span class="k k-t">what you know</span>, B. Then divide by how many are left.',
        '<b>The order matters.</b> Bayes’ rule turns it around: \\(P(A \\mid \\kt{B}) = \\dfrac{P(\\kt{B} \\mid A)\\,P(A)}{\\kt{P(B)}}\\)',
        '<b>In a chain, chances multiply:</b> 0.20 × 0.05 × 0.30 = 0.003 for “the cat sat”.'
      ],
      caption: 'Choose what you know, and see which of the 100 days stay.',
      fig: function (el) {
        VZ.stage(el, { height: 198, testWidths: W, state: { m: 'cloudy' },
          controls: [{ type: 'seg', key: 'm', label: 'Known', options: [['all', 'Nothing'], ['cloudy', 'Cloudy'], ['rainy', 'Rain']] }],
          draw: function (ctx, s, st) {
            var m = st.m, step = Math.min(15, (s.w - 16) / 20), x0 = (s.w - 20 * step) / 2;
            ctx.save(); ctx.translate(0, 7);
            function block(n, rain, top, cloudy) {
              for (var i = 0; i < n; i++) {
                var x = x0 + (i % 20 + 0.5) * step, y = top + Math.floor(i / 20) * 14, wet = i < rain;
                var on = m === 'all' || (m === 'cloudy' ? cloudy : wet);
                VZ.circle(ctx, x, y, 4, { fill: wet ? C.blue : C.dim, alpha: on ? 1 : 0.18 });
                if (on && m !== 'all') VZ.circle(ctx, x, y, 6, { stroke: C.teal, width: 1.5 });
              }
            }
            VZ.text(ctx, 'cloudy morning: 38 days', x0, 9, { size: 11.5, weight: 700 });
            block(38, 24, 25, true);
            VZ.text(ctx, 'clear morning: 62 days', x0, 58, { size: 11.5, weight: 700 });
            block(62, 6, 74, false);
            VZ.circle(ctx, x0 + 4, 132, 4, { fill: C.blue });
            VZ.text(ctx, 'rain later', x0 + 13, 132, { size: 11.5 });
            VZ.circle(ctx, x0 + 92, 132, 4, { fill: C.dim });
            VZ.text(ctx, 'dry', x0 + 101, 132, { size: 11.5 });
            var say = m === 'all' ? ['all 100 days stay', 'P(rain) = 30 ÷ 100 = 0.30']
              : m === 'cloudy' ? ['38 cloudy days stay', 'P(rain | cloudy) = 24 ÷ 38 = 0.63']
              : ['30 rainy days stay', 'P(cloudy | rain) = 24 ÷ 30 = 0.80'];
            VZ.text(ctx, say[0], s.w / 2, 156, { size: 12.5, align: 'center', weight: 700, color: m === 'all' ? C.ink : C.teal });
            VZ.text(ctx, say[1], s.w / 2, 177, { size: 13, align: 'center', weight: 700, mono: true, color: C.blue });
            ctx.restore();
          } });
      }
    },

    'w05-3': {
      week: 'w05', hash: 'softmax', short: 'Softmax', title: 'Softmax: scores to chances',
      points: [
        '<b>Logits</b> are raw <span class="k k-w">scores</span>. They can be negative. <b>Softmax</b> raises e to each score and divides by the total.',
        'The <span class="k k-x">chances</span> are above 0 and <b>sum to 1</b>. <b>Only the gaps</b> between scores count.',
        '<b>Temperature</b> T divides the scores first. Below 1 the favorite gains. Above 1 the chances come closer.'
      ],
      caption: 'Move mat’s score or T, and watch all four chances.',
      fig: function (el) {
        var STOPS = [0.1, 0.2, 0.5, 1, 2, 5, 10];
        VZ.stage(el, { height: 178, testWidths: W, state: { z: 2, ti: 3 },
          controls: [{ type: 'slider', key: 'z', label: 'Score of mat', min: -3, max: 5, step: 0.5, value: 2, fmt: function (v) { return nd(v, 1); } },
                     { type: 'slider', key: 'ti', label: 'Temperature T', min: 0, max: 6, step: 1, value: 3, fmt: function (v) { return String(STOPS[Math.round(v)]); } }],
          draw: function (ctx, s, st) {
            var T = STOPS[Math.round(st.ti)], z = [st.z, 1, 0, -1];
            var e = z.map(function (v) { return Math.exp(v / T); }), total = VZ.sum(e);
            var bx = 162, bw = s.w - bx - 52;
            ctx.save(); ctx.translate(0, 5);
            VZ.text(ctx, 'score', 80, 11, { size: 11.5, color: C.amber, weight: 700, align: 'right' });
            VZ.text(ctx, T === 1 ? 'e^score' : 'e^(score/T)', 154, 11, { size: 11.5, color: C.amber, weight: 700, align: 'right' });
            VZ.text(ctx, 'chance', bx, 11, { size: 11.5, color: C.blue, weight: 700 });
            WORDS.forEach(function (w, i) {
              var y = 33 + i * 23, p = e[i] / total;
              VZ.text(ctx, w, 8, y, { size: 12.5, weight: 700 });
              VZ.text(ctx, nd(z[i], 1), 80, y, { size: 12.5, mono: true, color: C.amber, align: 'right' });
              power(ctx, e[i], 154, y, C.amber);
              VZ.rrect(ctx, bx, y - 8, Math.max(1.5, p * bw), 16, 3, { fill: C.blue });
              VZ.text(ctx, p < 0.0005 ? '≈ 0' : p > 0.9995 ? '≈ 1' : nd(p, 3), s.w - 6, y, { size: 12, mono: true, color: C.blue, align: 'right' });
            });
            VZ.line(ctx, 8, 116, s.w - 8, 116, { color: C.axis, width: 1 });
            VZ.text(ctx, 'total', 8, 131, { size: 12, color: C.dim });
            power(ctx, total, 154, 131, C.amber);
            VZ.text(ctx, '1', s.w - 6, 131, { size: 12, mono: true, color: C.blue, align: 'right', weight: 700 });
            var gap = Math.abs(st.z - 1) / T;
            var lead = st.z === 1 ? 'mat and sofa are equal'
              : (T === 1 ? '' : 'after ÷ T, ') + (st.z > 1 ? 'mat leads sofa by ' : 'sofa leads mat by ') + nd(gap, gap < 0.1 ? 2 : 1);
            VZ.text(ctx, lead, 8, 158, { size: 12, weight: 600 });
            ctx.restore();
          } });
      }
    },

    'w05-4': {
      week: 'w05', hash: 'cross-entropy', short: 'Cross-entropy', title: 'Surprise and cross-entropy',
      points: [
        '<span class="k k-e">Surprise</span> is −log of a chance. <b>Entropy</b> is the average surprise when your chances are the true ones.',
        '<b>Cross-entropy</b> is the average surprise of a model \\(\\kw{q}\\) in the world \\(\\kx{p}\\). It is lowest when \\(\\kw{q} = \\kx{p}\\).',
        'In training it is the average of \\(-\\ln\\) of the <span class="k k-w">model’s chance</span> for the <b>right answer</b>.'
      ],
      caption: 'Counted in bits (log₂). Move the model’s chance of mat.',
      fig: function (el) {
        var P = [0.5, 0.25, 0.25], NAMES = ['mat', 'sofa', 'floor'];
        VZ.stage(el, { height: 217, testWidths: W, state: { m: 0.25 },
          controls: [{ type: 'slider', key: 'm', label: 'Model: mat', min: 0.01, max: 0.74, step: 0.01, value: 0.25, fmt: function (v) { return nd(v); } }],
          draw: function (ctx, s, st) {
            var q = [st.m, 0.25, 0.75 - st.m], h = q.map(bits);
            var H = VZ.sum(P.map(function (p, i) { return p * bits(p); }));
            var CE = VZ.sum(P.map(function (p, i) { return p * h[i]; }));
            var right = Math.abs(st.m - 0.5) < 0.005;
            var x0 = 8, full = s.w - 16, base = 132, top = 46, ymax = Math.max(2.3, VZ.max(h));
            function Y(v) { return base - v / ymax * (base - top); }
            VZ.text(ctx, 'model:', x0, 16, { size: 11.5, weight: 700, color: C.amber });
            VZ.text(ctx, q.map(function (v, i) { return NAMES[i] + ' ' + nd(v); }).join(', '), x0 + 46, 16, { size: 11.5, color: C.amber });
            var x = x0, tags = [];
            P.forEach(function (p, i) {
              var w = p * full;
              VZ.rrect(ctx, x + 1, Y(h[i]), w - 2, base - Y(h[i]), 3, { fill: VZ.alpha(C.rose, 0.55) });
              tags.push([nd(h[i]) + (w > 100 ? ' bits' : ''), x + w / 2, Y(h[i]) - 10]);
              VZ.text(ctx, NAMES[i] + ' ' + nd(p), x + w / 2, base + 12, { size: 11.5, align: 'center', color: C.blue });
              x += w;
            });
            VZ.line(ctx, x0, base + 0.5, x0 + full, base + 0.5, { color: C.axis, width: 1 });
            VZ.line(ctx, x0, Y(CE), x0 + full, Y(CE), { color: right ? C.green : C.ink, width: 2, dash: [6, 4] });
            /* the heights are written last, each on a dark back, so that the dashed line never crosses a number */
            tags.forEach(function (t) {
              var o = { size: 11.5, align: 'center', color: C.rose, weight: 700 }, w = VZ.measure(ctx, t[0], o) + 8;
              VZ.rrect(ctx, t[1] - w / 2, t[2] - 8, w, 16, 4, { fill: C.bg });
              VZ.text(ctx, t[0], t[1], t[2], o);
            });
            VZ.text(ctx, 'world:', x0, base + 30, { size: 11, color: C.blue });
            VZ.text(ctx, 'a block is as wide as the chance', x0 + 40, base + 30, { size: 11, color: C.dim });
            /* a piece of the dashed line, so that the reader knows what it is */
            VZ.line(ctx, x0, 183, x0 + 22, 183, { color: right ? C.green : C.ink, width: 2, dash: [6, 4] });
            VZ.text(ctx, 'cross-entropy: ' + nd(CE) + ' bits', x0 + 30, 183, { size: 13.5, weight: 700, color: right ? C.green : C.rose });
            VZ.text(ctx, '= entropy ' + nd(H) + ' + price ' + nd(CE - H), x0 + 30, 202, { size: 12.5, color: C.ink });
          } });
      }
    },

    'w05-5': {
      week: 'w05', hash: 'mle', short: 'Best fit, KL', title: 'Maximum likelihood and KL',
      points: [
        '<b>Maximum likelihood:</b> choose the <span class="k k-w">parameter</span> that makes the data you saw as likely as possible.',
        'That is the lowest average \\(-\\ln\\), a <b>cross-entropy</b>. For a coin, the best \\(\\kw{\\theta}\\) is the share of heads.',
        '<b>KL divergence</b> = cross-entropy − entropy: the price of a wrong belief (1.75 − 1.5 = 0.25 bits). It is 0 only for the truth.'
      ],
      caption: '10 flips gave 7 heads. Move θ, the model’s chance of heads, to the lowest average −ln.',
      fig: function (el) {
        function nll(th) { return -0.7 * Math.log(th) - 0.3 * Math.log(1 - th); }
        VZ.stage(el, { height: 208, testWidths: W, state: { th: 0.5 },
          controls: [{ type: 'slider', key: 'th', label: 'θ', min: 0.2, max: 0.95, step: 0.01, value: 0.5, fmt: function (v) { return nd(v); } }],
          draw: function (ctx, s, st) {
            var th = st.th, best = Math.abs(th - 0.7) < 0.005;
            var P = VZ.plot(ctx, { x: 4, y: 8, w: s.w - 8, h: 152 }, { xmin: 0, xmax: 1, ymin: 0.5, ymax: 1.3, xticks: [0, 0.5, 0.7, 1], yticks: [0.6, 0.9, 1.2], xfmt: function (v) { return String(v); }, yfmt: function (v) { return String(v); } });
            VZ.fn(ctx, P, function (v) { return nll(VZ.clamp(v, 1e-6, 1 - 1e-6)); }, { color: C.rose, n: 400 });
            VZ.line(ctx, P.X(0.7), P.Y(nll(0.7)), P.X(0.7), P.y + P.h, { color: C.green, width: 1.5, dash: [4, 4] });
            VZ.circle(ctx, P.X(th), P.Y(nll(th)), 6, { fill: best ? C.green : C.amber });
            VZ.text(ctx, 'average −ln p', P.x + P.w / 2, Math.max(17, P.y + 12), { size: 12, align: 'center', color: C.rose });
            VZ.text(ctx, 'θ = ' + nd(th) + ':  average ' + nd(nll(th), 3) + ' nats', s.w / 2, 174, { size: 12.5, align: 'center', weight: 700, color: best ? C.green : C.amber });
            VZ.text(ctx, 'lowest: 0.611 at θ = 0.70', s.w / 2, 192, { size: 12, align: 'center', color: C.green });
          } });
      }
    }
  };
})());
