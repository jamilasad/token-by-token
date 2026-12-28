/* Recaps of Week 20: The Transformer block and full architecture.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w20-1'  the residual stream
     'w20-2'  pre-norm vs post-norm
     'w20-3'  the feed-forward network
     'w20-4'  encoder, decoder and encoder-decoder
     'w20-5'  counting parameters
   Entry: { week: 'w20', hash: section id in lessons/w20-transformer-block.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* a number with a real minus sign, and a whole number with commas */
  function nd(v, d) { var t = VZ.fmt(Math.abs(v), d == null ? 2 : d); return (v < 0 && +t !== 0 ? '−' : '') + t; }
  function group(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }

  /* a small box with one word in it */
  function box(ctx, x, y, w, h, color, text) {
    VZ.rrect(ctx, x, y, w, h, 6, { fill: C.panel, stroke: color, width: 1.5 });
    VZ.text(ctx, text, x + w / 2, y + h / 2 + 0.5, { size: 12, weight: 700, align: 'center' });
  }
  /* the plus sign on the stream */
  function plus(ctx, x, y, color) {
    VZ.circle(ctx, x, y, 10, { fill: C.bg, stroke: color, width: 2 });
    VZ.line(ctx, x - 5, y, x + 5, y, { color: color, width: 2 });
    VZ.line(ctx, x, y - 5, x, y + 5, { color: color, width: 2 });
  }

  return {
    'w20-1': {
      week: 'w20', hash: 'stream', short: 'Residual stream', title: 'The residual stream',
      points: [
        'Each token has <b>one vector that travels up</b> through the model: the <b>residual stream</b>.',
        'A sub-layer reads a <span class="k k-x">copy</span> and <span class="k k-o">adds</span> its result: \\(x + f(x)\\). <b>Nothing is replaced.</b>',
        'So every sub-layer gives vectors of one size. The gradient has a direct road back.'
      ],
      caption: 'Add the two sub-layers one by one.',
      fig: function (el) {
        VZ.stage(el, { height: 200, testWidths: W, state: { n: 0 },
          controls: [{ type: 'slider', key: 'n', label: 'Sub-layers added', min: 0, max: 2, step: 1, value: 0, fmt: function (v) { return String(Math.round(v)); } }],
          draw: function (ctx, s, st) {
            var n = Math.round(st.n), x = 108, bx = 140, bw = Math.min(180, s.w - bx - 8);
            VZ.line(ctx, x, 196, x, 14, { color: C.ink, width: 6 });
            VZ.arrow(ctx, x, 24, x, 6, { color: C.ink, width: 4, head: 11 });
            function value(y, text, on) { if (on) VZ.text(ctx, text, x - 16, y, { size: 13.5, mono: true, weight: 700, align: 'right' }); }
            value(184, '(3, 1)', true);
            value(102, '(2, 3)', n >= 1);
            value(22, '(2.5, 3.5)', n >= 2);
            [['attention', '(−1, 2)', 140], ['feed-forward', '(0.5, 0.5)', 60]].forEach(function (g, i) {
              var y = g[2], on = n > i, read = on ? C.blue : C.faint, add = on ? C.green : C.faint;
              /* the copy goes in at the bottom of the box, the result comes out at its top */
              VZ.line(ctx, x + 4, y + 24, bx - 12, y + 24, { color: read, width: 2 });
              VZ.arrow(ctx, bx - 12, y + 24, bx, y + 12, { color: read, width: 2, head: 7 });
              VZ.rrect(ctx, bx, y - 22, bw, 40, 8, { fill: C.panel, stroke: on ? C.dim : C.faint, width: 1.25 });
              VZ.text(ctx, g[0], bx + bw / 2, y - 11, { size: 12, weight: 700, align: 'center', color: on ? C.ink : C.faint });
              VZ.text(ctx, on ? 'adds ' + g[1] : 'not yet added', bx + bw / 2, y + 7, { size: 12, mono: on, weight: on ? 700 : 500, align: 'center', color: add });
              VZ.arrow(ctx, bx, y - 2, x + 11, y - 2, { color: add, width: 2.5, head: 8 });
              if (on) plus(ctx, x, y - 2, C.green);
              else VZ.circle(ctx, x, y - 2, 5, { fill: C.bg, stroke: C.faint, width: 1.5 });
            });
          } });
      }
    },

    'w20-2': {
      week: 'w20', hash: 'prepost', short: 'Pre-norm, post-norm', title: 'Pre-norm or post-norm',
      points: [
        '<b>Post-norm</b> (2017): \\(x \\leftarrow \\operatorname{Norm}(x + f(x))\\). The norm touches the <b>stream</b>.',
        '<b>Pre-norm</b> (most models since GPT-2): \\(x \\leftarrow x + f(\\operatorname{Norm}(x))\\). Only the <span class="k k-x">copy</span> is normalized.',
        'In a deep stack, pre-norm lets a part of the input <b>reach the top</b>. Post-norm does not.'
      ],
      caption: 'The bars are cosines with the input, in blocks at their random start.',
      fig: function (el) {
        /* the cosines of the page's simulator, after 0, 1, 8, 16 and 32 blocks */
        var LEFT = { pre: [1, 0.72, 0.38, 0.26, 0.21], post: [1, 0.65, 0.09, -0.07, -0.02] }, AT = [0, 1, 8, 16, 32];
        VZ.stage(el, { height: 216, testWidths: W, state: { m: 'pre' },
          controls: [{ type: 'seg', key: 'm', label: '', options: [['pre', 'Pre-norm'], ['post', 'Post-norm']] }],
          draw: function (ctx, s, st) {
            var pre = st.m === 'pre', y = 56, a = 34, w = s.w;
            VZ.line(ctx, 10, y, w - 14, y, { color: C.ink, width: 5 });
            VZ.arrow(ctx, w - 24, y, w - 4, y, { color: C.ink, width: 4, head: 10 });
            VZ.text(ctx, 'stream', 10, y + 17, { size: 11.5, color: C.dim });
            var end = pre ? w * 0.82 : w * 0.64;
            VZ.line(ctx, a, y, a, 20, { color: C.blue, width: 2 });
            VZ.line(ctx, a, 20, end, 20, { color: C.blue, width: 2 });
            VZ.line(ctx, end, 20, end, y - 24, { color: C.green, width: 2.5 });
            VZ.arrow(ctx, end, y - 24, end, y - 10, { color: C.green, width: 2.5, head: 8 });
            if (pre) {
              box(ctx, w * 0.25, 8, 56, 24, C.blue, 'norm');
              box(ctx, w * 0.54, 8, 46, 24, C.dim, 'f');
              VZ.line(ctx, w * 0.54 + 46, 20, end, 20, { color: C.green, width: 2.5 });
            } else {
              box(ctx, w * 0.33, 8, 46, 24, C.dim, 'f');
              VZ.line(ctx, w * 0.33 + 46, 20, end, 20, { color: C.green, width: 2.5 });
              box(ctx, w * 0.75, y - 12, 56, 24, C.ink, 'norm');
            }
            plus(ctx, end, y, C.green);
            VZ.line(ctx, 10, 86, w - 10, 86, { color: C.grid, width: 1 });
            VZ.text(ctx, 'what is left of the input', w / 2, 100, { size: 12, color: C.dim, align: 'center' });
            var cw = (w - 16) / 5, base = 184, H = 58;
            VZ.line(ctx, 8, base, w - 8, base, { color: C.axis, width: 1 });
            LEFT[st.m].forEach(function (v, i) {
              var cx = 8 + cw * (i + 0.5), h = Math.max(2, Math.abs(v) * H);
              VZ.rrect(ctx, cx - 14, v >= 0 ? base - h : base, 28, h, 2, { fill: VZ.mix(C.panel, C.ink, 0.75) });
              VZ.text(ctx, nd(v), cx, (v >= 0 ? base - h : base) - 9, { size: 12, mono: true, weight: 700, align: 'center' });
              VZ.text(ctx, String(AT[i]), cx, 198, { size: 11.5, mono: true, color: C.dim, align: 'center' });
            });
            VZ.text(ctx, 'blocks passed', w / 2, 211, { size: 11, color: C.dim, align: 'center' });
          } });
      }
    },

    'w20-3': {
      week: 'w20', hash: 'ffn', short: 'Feed-forward network', title: 'The feed-forward network',
      points: [
        'Attention moves information <b>between</b> tokens. This network computes on <b>each token alone</b>.',
        'It widens the vector about 4 times, <b>bends</b> it (GELU), and narrows it again.',
        'One linear layer cannot compute “one or the other, but not both” (XOR).'
      ],
      caption: 'Set the weight of h₂ and find XOR. Here the bend is ReLU.',
      fig: function (el) {
        var ROWS = [[0, 0], [1, 0], [0, 1], [1, 1]], WANT = [0, 1, 1, 0];
        VZ.stage(el, { height: 196, testWidths: W, state: { w: 0 },
          controls: [{ type: 'slider', key: 'w', label: 'Weight of h₂', min: -3, max: 0, step: 0.5, value: 0, fmt: function (v) { return nd(v, 1); } }],
          draw: function (ctx, s, st) {
            var w = st.w, good = 0, rel = [28, 28, 40, 40, 58, 58], sum = VZ.sum(rel), TW = Math.min(360, s.w - 12), x = (s.w - TW) / 2, cx = [];
            rel.forEach(function (q) { cx.push(x + q * TW / sum / 2); x += q * TW / sum; });
            ['a', 'b', 'h₁', 'h₂', 'out', 'wanted'].forEach(function (h, i) {
              VZ.text(ctx, h, cx[i], 12, { size: 12, weight: 700, align: 'center', color: i < 2 ? C.blue : i === 4 ? C.green : i === 5 ? C.dim : C.ink });
            });
            VZ.line(ctx, 6, 24, s.w - 6, 24, { color: C.axis, width: 1 });
            ROWS.forEach(function (r, i) {
              var h1 = r[0] + r[1], h2 = Math.max(0, h1 - 1), out = h1 + w * h2, ok = Math.abs(out - WANT[i]) < 1e-9, y = 40 + i * 27;
              if (ok) good++;
              [String(r[0]), String(r[1]), String(h1), String(h2)].forEach(function (t, c) {
                VZ.text(ctx, t, cx[c], y, { size: 13.5, mono: true, align: 'center', color: c < 2 ? C.blue : C.ink });
              });
              VZ.text(ctx, nd(out, out % 1 ? 1 : 0) + (ok ? ' ✓' : ' ✗'), cx[4], y, { size: 13.5, mono: true, weight: 700, align: 'center', color: ok ? C.green : C.rose });
              VZ.text(ctx, String(WANT[i]), cx[5], y, { size: 13.5, mono: true, align: 'center', color: C.dim });
            });
            VZ.line(ctx, 6, 138, s.w - 6, 138, { color: C.grid, width: 1 });
            VZ.text(ctx, 'h₂ = a + b − 1, then ReLU', s.w / 2, 155, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, 'out = h₁ + (' + nd(w, 1) + ') × h₂', s.w / 2, 172, { size: 12.5, mono: true, align: 'center' });
            VZ.text(ctx, good + ' of 4 rows right', s.w / 2, 189, { size: 13, weight: 700, align: 'center', color: good === 4 ? C.green : C.rose });
          } });
      }
    },

    'w20-4': {
      week: 'w20', hash: 'architecture', short: 'Three families', title: 'Encoder, decoder, and both',
      points: [
        '<b>Encoder:</b> a token sees the <b>whole input</b>. Good for classifying and searching.',
        '<b>Decoder:</b> a token sees only itself and <b>what came before</b>. Good for generating text.',
        '<b>Encoder-decoder:</b> the decoder also reads the source through <b>cross-attention</b>. Good for translation.'
      ],
      caption: 'A lit cell: the row’s token can see the column’s token.',
      fig: function (el) {
        var EN = ['the', 'black', 'cat', 'is', 'sleeping'], FR = ['le', 'chat', 'noir', 'dort'];
        VZ.stage(el, { height: 202, testWidths: W, state: { f: 'enc' },
          controls: [{ type: 'seg', key: 'f', label: '', options: [['enc', 'Encoder'], ['dec', 'Decoder'], ['both', 'Both']] }],
          draw: function (ctx, s, st) {
            var f = st.f, rows = f === 'enc' ? EN : FR, lw = 56, gap = f === 'both' ? 10 : 0;
            var parts = f === 'enc' ? [[EN, false]] : f === 'dec' ? [[FR, true]] : [[FR, true], [EN, false]];
            var n = 0; parts.forEach(function (p) { n += p[0].length; });
            var cw = Math.min(30, (s.w - 8 - lw - gap) / n), ch = 20, y0 = 80;
            var x = (s.w - lw - n * cw - gap) / 2 + lw;
            rows.forEach(function (w, i) { VZ.text(ctx, w, x - 7, y0 + i * ch + ch / 2, { size: 12, mono: true, align: 'right' }); });
            parts.forEach(function (p, k) {
              var toks = p[0], causal = p[1], x0 = x;
              toks.forEach(function (w, j) {
                VZ.text(ctx, w, x0 + j * cw + cw / 2, y0 - 6, { size: 11.5, mono: true, color: C.dim, rotate: -Math.PI / 2, align: 'left' });
                rows.forEach(function (_, i) {
                  var ok = !causal || j <= i;
                  VZ.rrect(ctx, x0 + j * cw + 1, y0 + i * ch + 1, cw - 2, ch - 2, 4, { fill: ok ? VZ.mix(C.panel, C.ink, 0.6) : C.panel });
                });
              });
              if (f === 'both') VZ.text(ctx, k ? 'the source' : 'own past', x0 + toks.length * cw / 2, y0 + rows.length * ch + 12, { size: 11.5, weight: 700, align: 'center' });
              x += toks.length * cw + gap;
            });
            var y1 = y0 + rows.length * ch + (f === 'both' ? 29 : 12);
            VZ.text(ctx, f === 'enc' ? 'every token sees the whole input' : f === 'dec' ? 'no token sees a later one' : 'the right block is cross-attention',
              s.w / 2, y1, { size: 12, color: C.dim, align: 'center' });
          } });
      }
    },

    'w20-5': {
      week: 'w20', hash: 'count', short: 'Counting parameters', title: 'Counting the parameters of a block',
      points: [
        'Attention: \\(4d^2 + 4d\\). Feed-forward: \\(8d^2 + 5d\\). Two norms: \\(4d\\).',
        'Together about \\(12d^2\\), <b>two thirds</b> of it in the feed-forward network.',
        'The number of <b>heads does not appear</b>. Double \\(d\\), and a block grows almost four times.'
      ],
      caption: 'Move the width d. The smallest GPT-2 has d = 768.',
      fig: function (el) {
        VZ.stage(el, { height: 184, testWidths: W, state: { d: 768 },
          controls: [{ type: 'slider', key: 'd', label: 'Width d', min: 64, max: 1024, step: 64, value: 768, fmt: function (v) { return group(v); } }],
          draw: function (ctx, s, st) {
            var d = Math.round(st.d), P = [['attention', '4d² + 4d', 4 * d * d + 4 * d, 0.5], ['feed-forward', '8d² + 5d', 8 * d * d + 5 * d, 0.86], ['two norms', '4d', 4 * d, 0.3]];
            var total = P[0][2] + P[1][2] + P[2][2], L = 10, R = s.w - 10;
            P.forEach(function (p, i) {
              var y = 14 + i * 25;
              VZ.rrect(ctx, L, y - 6, 12, 12, 3, { fill: VZ.mix(C.panel, C.ink, p[3]) });
              VZ.text(ctx, p[0], L + 18, y, { size: 12 });
              VZ.text(ctx, p[1], L + 106, y, { size: 11.5, mono: true, color: C.dim });
              VZ.text(ctx, group(p[2]), R, y, { size: 12.5, mono: true, weight: 700, align: 'right' });
            });
            var x = L;
            P.forEach(function (p) {
              var w = (R - L) * p[2] / total;
              VZ.rrect(ctx, x, 90, Math.max(1.5, w - 1.5), 30, 2, { fill: VZ.mix(C.panel, C.ink, p[3]) });
              x += w;
            });
            VZ.text(ctx, 'attention 1/3', L + (R - L) / 6, 133, { size: 11.5, color: C.dim, align: 'center' });
            VZ.text(ctx, 'feed-forward 2/3', L + (R - L) * 2 / 3, 133, { size: 11.5, color: C.dim, align: 'center' });
            VZ.text(ctx, 'one block: 12d² + 13d', s.w / 2, 153, { size: 12, color: C.dim, align: 'center' });
            VZ.text(ctx, group(total), s.w / 2, 173, { size: 17, mono: true, weight: 700, align: 'center' });
          } });
      }
    }
  };
})());
