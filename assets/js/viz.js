/* VZ: the visualization toolkit behind every interactive figure in Token by Token.
   One call, VZ.stage(target, options), gives a responsive HiDPI canvas ("the board"), declared
   controls, a play/pause loop that stops off screen, reduced-motion handling and a self-test.
   Everything else here is small math and drawing helpers. See tools/AUTHORING.md for the reference. */
(function () {
  'use strict';
  var VZ = window.VZ = {};
  var reduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  var SANS = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif';
  var MONO = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace';
  VZ.SANS = SANS; VZ.MONO = MONO; VZ.reduced = reduced;

  /* The board palette. Roles are kept the same in every lesson:
     blue = inputs and queries, amber = weights, keys and "look here", green = values, outputs and correct,
     rose = loss, gradients, errors and negative, violet / teal / orange = further series. */
  var C = VZ.colors = {
    bg: '#0E1320', panel: '#172033', grid: '#222C44', axis: '#44517A', ink: '#E9EDF6', dim: '#A3AEC8', faint: '#66739A',
    blue: '#6FA8FF', amber: '#FFC857', green: '#5EDCA4', rose: '#FF7D93', violet: '#B9A2FF', teal: '#4FD1D9', orange: '#FF9F5A',
    white: '#FFFFFF'
  };
  VZ.series = [C.blue, C.amber, C.green, C.rose, C.violet, C.teal, C.orange];
  /* The stylesheet is the source of the palette: the --vz-* variables colour the chrome around the canvas, and
     the same values are copied in here, so the two cannot drift apart. The objects are filled in place, because
     lesson scripts keep a reference to them. A page without those variables keeps the values above. */
  var HUES = ['blue', 'amber', 'green', 'rose', 'violet', 'teal', 'orange'], onFill = '#0E1320';
  VZ.readPalette = function () {
    var cs; try { cs = window.getComputedStyle(document.documentElement); } catch (e) { return; }
    function v(name) { return (cs.getPropertyValue(name) || '').trim(); }
    Object.keys(C).forEach(function (k) { var x = v('--vz-' + k); if (/^#[0-9a-fA-F]{3,8}$|^rgb/.test(x)) C[k] = x; });
    HUES.forEach(function (k, i) { VZ.series[i] = C[k]; });
    var ink = v('--vz-on-fill'); if (/^#[0-9a-fA-F]{3,8}$/.test(ink)) onFill = ink;
    var fs = v('--vz-font-sans'), fm = v('--vz-font-mono');
    VZ.SANS = (fs ? fs + ', ' : '') + SANS; VZ.MONO = (fm ? fm + ', ' : '') + MONO;
  };
  VZ.readPalette();

  function report(msg) {
    (window.__tbtErrors = window.__tbtErrors || []).push(String(msg));
    if (window.console) console.error('[viz] ' + msg);
  }
  VZ.report = report;

  /* ------------------------------------------------------------------ math */
  VZ.clamp = function (v, a, b) { return v < a ? a : v > b ? b : v; };
  VZ.lerp = function (a, b, t) { return a + (b - a) * t; };
  VZ.map = function (v, a, b, c, d) { return c + (v - a) / (b - a) * (d - c); };
  VZ.ease = function (t) { t = VZ.clamp(t, 0, 1); return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; };
  VZ.easeOut = function (t) { t = VZ.clamp(t, 0, 1); return 1 - Math.pow(1 - t, 3); };
  /* progress 0..1 of a transition that starts `delay` seconds into a step and lasts `dur` seconds */
  VZ.prog = function (stepT, dur, delay) { return VZ.ease(((stepT || 0) - (delay || 0)) / (dur || 0.6)); };
  /* move `cur` smoothly toward `target` using the real frame time; snaps when motion is reduced or on first use */
  VZ.follow = function (cur, target, s, rate) { if (cur == null || !isFinite(cur) || (s && s.reduced)) return target; return cur + (target - cur) * (1 - Math.exp(-(rate || 9) * ((s && s.rdt) || 0.016))); };
  VZ.range = function (n) { var a = []; for (var i = 0; i < n; i++) a.push(i); return a; };
  VZ.linspace = function (a, b, n) { var o = []; for (var i = 0; i < n; i++) o.push(n === 1 ? a : a + (b - a) * i / (n - 1)); return o; };
  VZ.sum = function (a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s; };
  VZ.mean = function (a) { return a.length ? VZ.sum(a) / a.length : 0; };
  VZ.max = function (a) { var m = -Infinity; for (var i = 0; i < a.length; i++) if (a[i] > m) m = a[i]; return m; };
  VZ.min = function (a) { var m = Infinity; for (var i = 0; i < a.length; i++) if (a[i] < m) m = a[i]; return m; };
  VZ.argmax = function (a) { var m = 0; for (var i = 1; i < a.length; i++) if (a[i] > a[m]) m = i; return m; };
  VZ.dot = function (a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  VZ.norm = function (a) { return Math.sqrt(VZ.dot(a, a)); };
  VZ.cosine = function (a, b) { var d = VZ.norm(a) * VZ.norm(b); return d ? VZ.dot(a, b) / d : 0; };
  VZ.add = function (a, b) { return a.map(function (v, i) { return v + b[i]; }); };
  VZ.sub = function (a, b) { return a.map(function (v, i) { return v - b[i]; }); };
  VZ.scale = function (a, k) { return a.map(function (v) { return v * k; }); };
  VZ.zeros = function (r, c) { var m = []; for (var i = 0; i < r; i++) { var row = []; for (var j = 0; j < c; j++) row.push(0); m.push(row); } return m; };
  VZ.transpose = function (A) { return A[0].map(function (_, j) { return A.map(function (r) { return r[j]; }); }); };
  VZ.matmul = function (A, B) {
    var n = A.length, m = B[0].length, k = B.length, out = VZ.zeros(n, m);
    for (var i = 0; i < n; i++) for (var j = 0; j < m; j++) { var s = 0; for (var q = 0; q < k; q++) s += A[i][q] * B[q][j]; out[i][j] = s; }
    return out;
  };
  VZ.matvec = function (A, v) { return A.map(function (r) { return VZ.dot(r, v); }); };
  VZ.softmax = function (a, temp) {
    var t = temp || 1, m = VZ.max(a), e = a.map(function (v) { return Math.exp((v - m) / t); }), s = VZ.sum(e);
    return e.map(function (v) { return v / s; });
  };
  VZ.sigmoid = function (x) { return 1 / (1 + Math.exp(-x)); };
  /* Seeded random numbers, so a figure looks the same on every visit. r() in [0,1); r.normal(); r.int(n); r.pick(arr) */
  VZ.rng = function (seed) {
    var s = (seed == null ? 1 : seed) >>> 0;
    function r() { s += 0x6D2B79F5; var t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
    r.normal = function () { var u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    r.int = function (n) { return Math.floor(r() * n); };
    r.pick = function (arr) { return arr[Math.floor(r() * arr.length)]; };
    return r;
  };
  /* sample an index from a probability array with a uniform number u in [0,1) */
  VZ.sample = function (p, u) { var c = 0; for (var i = 0; i < p.length; i++) { c += p[i]; if (u < c) return i; } return p.length - 1; };
  VZ.fmt = function (v, d) { if (!isFinite(v)) return String(v); return Number(v).toFixed(d == null ? 2 : d); };
  VZ.inRect = function (p, r) { return !!r && p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h; };

  /* ---------------------------------------------------------------- colour */
  function rgb(c) {
    if (c.charAt(0) === '#') {
      var h = c.slice(1); if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
      return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
    }
    var m = c.match(/[\d.]+/g) || [0, 0, 0]; return [+m[0], +m[1], +m[2]];
  }
  VZ.mix = function (a, b, t) { var A = rgb(a), B = rgb(b); t = VZ.clamp(t, 0, 1); return 'rgb(' + Math.round(A[0] + (B[0] - A[0]) * t) + ',' + Math.round(A[1] + (B[1] - A[1]) * t) + ',' + Math.round(A[2] + (B[2] - A[2]) * t) + ')'; };
  VZ.alpha = function (c, a) { var A = rgb(c); return 'rgba(' + A[0] + ',' + A[1] + ',' + A[2] + ',' + a + ')'; };
  /* sequential: 0 = board panel, 1 = full colour */
  VZ.seq = function (v, color) { return VZ.mix(C.panel, color || C.amber, VZ.clamp(v, 0, 1)); };
  /* diverging: -1 = rose, 0 = panel, +1 = blue */
  VZ.div = function (v) { v = VZ.clamp(v, -1, 1); return v >= 0 ? VZ.mix(C.panel, C.blue, v) : VZ.mix(C.panel, C.rose, -v); };
  /* readable text colour on top of a fill produced by seq/div */
  VZ.on = function (fill) { var A = rgb(fill); return (0.299 * A[0] + 0.587 * A[1] + 0.114 * A[2]) > 150 ? onFill : C.ink; };

  /* --------------------------------------------------------------- drawing */
  function font(o) { return (o.weight || 500) + ' ' + (o.size || 13) + 'px ' + (o.mono ? VZ.MONO : VZ.SANS); }
  VZ.text = function (ctx, str, x, y, o) {
    o = o || {}; ctx.save();
    ctx.font = font(o); ctx.fillStyle = o.color || C.ink; ctx.textAlign = o.align || 'left'; ctx.textBaseline = o.base || 'middle';
    if (o.mono) ctx.textRendering = 'optimizeSpeed';   /* code: the font must not join == or >= into one sign */
    if (o.alpha != null) ctx.globalAlpha *= VZ.clamp(o.alpha, 0, 1);
    if (o.rotate) { ctx.translate(x, y); ctx.rotate(o.rotate); ctx.fillText(String(str), 0, 0); }
    else ctx.fillText(String(str), x, y);
    var w = ctx.measureText(String(str)).width;
    if (VZ.audit && VZ._aud && ctx.globalAlpha > 0.15 && String(str).trim()) {
      /* tools: note text that leaves the board or is too small, in board coordinates (so rotated and shifted text is judged correctly) */
      var al = o.align || 'left', lx = o.rotate ? 0 : x, ly = o.rotate ? 0 : y, x0 = al === 'center' ? lx - w / 2 : al === 'right' ? lx - w : lx;
      var m = ctx.getTransform(), d = VZ._aud.dpr, W = VZ._aud.w, H = VZ._aud.h, sz = (o.size || 13) * Math.hypot(m.a, m.b) / d;
      var ax = (m.a * x0 + m.c * ly + m.e) / d, ay = (m.b * x0 + m.d * ly + m.f) / d, bx = (m.a * (x0 + w) + m.c * ly + m.e) / d, by = (m.b * (x0 + w) + m.d * ly + m.f) / d;
      var over = Math.max(-ax, -bx, ax - W, bx - W, 0), base = o.base || 'middle', up = base === 'top' ? 0 : base === 'middle' ? sz / 2 : sz * 0.8, down = base === 'top' ? sz : base === 'middle' ? sz / 2 : sz * 0.2;
      var straight = Math.abs(m.b) < 1e-6, offTB = straight ? (ay - up < -2 || ay + down > H + 2) : (Math.min(ay, by) < 0 || Math.max(ay, by) > H);
      if (over > 2 || offTB || sz < 10.9) {
        var key = VZ._aud.id + '|' + str + '|' + VZ._aud.w;
        if (!VZ._audSeen[key]) { VZ._audSeen[key] = 1; VZ.auditLog.push(VZ._aud.id + ' @' + VZ._aud.w + 'px: "' + String(str).slice(0, 40) + '" ' + (sz < 10.9 ? 'is ' + (Math.round(sz * 10) / 10) + 'px' : over > 2 ? 'runs ' + Math.round(over) + 'px off the side' : 'is off the top or bottom')); }
      }
    }
    ctx.restore(); return w;
  };
  VZ.audit = false; VZ.auditLog = []; VZ._audSeen = {}; VZ._aud = null;
  VZ.measure = function (ctx, str, o) { o = o || {}; ctx.save(); ctx.font = font(o); if (o.mono) ctx.textRendering = 'optimizeSpeed'; var w = ctx.measureText(String(str)).width; ctx.restore(); return w; };
  /* wrapped paragraph; returns the height used */
  VZ.wrap = function (ctx, str, x, y, maxW, o) {
    o = o || {}; var lh = o.lh || Math.round((o.size || 13) * 1.45), words = String(str).split(/\s+/), line = '', yy = y, lines = [];
    for (var i = 0; i < words.length; i++) {
      var test = line ? line + ' ' + words[i] : words[i];
      if (VZ.measure(ctx, test, o) > maxW && line) { lines.push(line); line = words[i]; } else line = test;
    }
    if (line) lines.push(line);
    var oo = Object.assign({}, o, { base: 'top' });
    lines.forEach(function (l) { VZ.text(ctx, l, x, yy, oo); yy += lh; });
    return lines.length * lh;
  };
  function strokeSet(ctx, o) {
    ctx.strokeStyle = o.color || C.dim; ctx.lineWidth = o.width || 1.5; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.setLineDash(o.dash || []); if (o.alpha != null) ctx.globalAlpha *= VZ.clamp(o.alpha, 0, 1);
  }
  VZ.line = function (ctx, x1, y1, x2, y2, o) { o = o || {}; ctx.save(); strokeSet(ctx, o); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.restore(); };
  VZ.arrow = function (ctx, x1, y1, x2, y2, o) {
    o = o || {}; var head = o.head == null ? 9 : o.head, ang = Math.atan2(y2 - y1, x2 - x1), len = Math.hypot(x2 - x1, y2 - y1);
    if (len < 0.5) return;
    ctx.save(); strokeSet(ctx, o); var hx = x2 - Math.cos(ang) * Math.min(head * 0.8, len), hy = y2 - Math.sin(ang) * Math.min(head * 0.8, len);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(hx, hy); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = o.color || C.dim; ctx.beginPath();
    ctx.moveTo(x2, y2); ctx.lineTo(x2 - head * Math.cos(ang - 0.42), y2 - head * Math.sin(ang - 0.42)); ctx.lineTo(x2 - head * Math.cos(ang + 0.42), y2 - head * Math.sin(ang + 0.42));
    ctx.closePath(); ctx.fill(); ctx.restore();
  };
  /* curved link between two points; bend > 0 bows upward for a left-to-right link */
  VZ.arc = function (ctx, x1, y1, x2, y2, o) {
    o = o || {}; var bend = o.bend == null ? 0.35 : o.bend, mx = (x1 + x2) / 2, my = (y1 + y2) / 2, dx = x2 - x1, dy = y2 - y1;
    var cx = mx + dy * bend, cy = my - dx * bend;
    ctx.save(); strokeSet(ctx, o); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.quadraticCurveTo(cx, cy, x2, y2); ctx.stroke();
    if (o.head) {
      var ang = Math.atan2(y2 - cy, x2 - cx), h = o.head; ctx.setLineDash([]); ctx.fillStyle = o.color || C.dim; ctx.beginPath();
      ctx.moveTo(x2, y2); ctx.lineTo(x2 - h * Math.cos(ang - 0.42), y2 - h * Math.sin(ang - 0.42)); ctx.lineTo(x2 - h * Math.cos(ang + 0.42), y2 - h * Math.sin(ang + 0.42)); ctx.closePath(); ctx.fill();
    }
    ctx.restore();
  };
  VZ.circle = function (ctx, x, y, r, o) {
    o = o || {}; ctx.save(); if (o.alpha != null) ctx.globalAlpha *= VZ.clamp(o.alpha, 0, 1);
    ctx.beginPath(); ctx.arc(x, y, Math.max(0, r), 0, Math.PI * 2);
    if (o.fill) { ctx.fillStyle = o.fill; ctx.fill(); }
    if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.width || 1.5; ctx.stroke(); }
    ctx.restore();
  };
  /* a plain rectangle: the same options as rrect, no corner radius */
  VZ.rect = function (ctx, x, y, w, h, o) { VZ.rrect(ctx, x, y, w, h, 0, o); };
  VZ.rrect = function (ctx, x, y, w, h, r, o) {
    o = o || {}; r = Math.max(0, Math.min(r || 0, Math.abs(w) / 2, Math.abs(h) / 2));
    ctx.save(); if (o.alpha != null) ctx.globalAlpha *= VZ.clamp(o.alpha, 0, 1);
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r); ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h); ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r); ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.closePath();
    if (o.fill) { ctx.fillStyle = o.fill; ctx.fill(); }
    if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.width || 1.5; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  };
  VZ.poly = function (ctx, pts, o) {
    o = o || {}; if (!pts.length) return; ctx.save(); if (o.alpha != null) ctx.globalAlpha *= VZ.clamp(o.alpha, 0, 1);
    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); for (var i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    if (o.close !== false) ctx.closePath();
    if (o.fill) { ctx.fillStyle = o.fill; ctx.fill(); }
    if (o.stroke) { ctx.strokeStyle = o.stroke; ctx.lineWidth = o.width || 1.5; ctx.lineJoin = 'round'; ctx.setLineDash(o.dash || []); ctx.stroke(); }
    ctx.restore();
  };
  /* text on a small rounded plate, for callouts. align: left | center | right (of the anchor x) */
  VZ.label = function (ctx, str, x, y, o) {
    o = o || {}; var size = o.size || 12, w = VZ.measure(ctx, str, { size: size, weight: o.weight || 600, mono: o.mono }) + 14, h = size + 10;
    var lx = o.align === 'center' ? x - w / 2 : o.align === 'right' ? x - w : x;
    VZ.rrect(ctx, lx, y - h / 2, w, h, 6, { fill: o.fill || C.panel, stroke: o.stroke || null, alpha: o.alpha });
    VZ.text(ctx, str, lx + 7, y + 0.5, { size: size, weight: o.weight || 600, color: o.color || C.ink, mono: o.mono, alpha: o.alpha });
    return { x: lx, y: y - h / 2, w: w, h: h };
  };
  /* legend row: items = [{label, color}] ; returns total width */
  VZ.legend = function (ctx, items, x, y, o) {
    o = o || {}; var cx = x, size = o.size || 12;
    items.forEach(function (it) {
      VZ.rrect(ctx, cx, y - 5, 10, 10, 3, { fill: it.color });
      cx += 16; cx += VZ.text(ctx, it.label, cx, y + 0.5, { size: size, color: C.dim }) + 16;
    });
    return cx - x;
  };

  function niceTicks(min, max, count) {
    var span = max - min; if (!(span > 0)) return [min];
    var step = Math.pow(10, Math.floor(Math.log10(span / (count || 5)))), err = (span / (count || 5)) / step;
    if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2;
    var out = [], start = Math.ceil(min / step - 1e-9) * step;
    for (var v = start; v <= max + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : +v.toPrecision(12));
    return out;
  }
  VZ.ticks = niceTicks;
  /* Axes. box = {x,y,w,h} (outer). o = {xmin,xmax,ymin,ymax,xlabel,ylabel,xticks,yticks,grid,xfmt,yfmt,zero}.
     Returns P with X(v), Y(v), invX(px), invY(py) and the inner rectangle x,y,w,h. */
  VZ.plot = function (ctx, box, o) {
    o = o || {}; var ml = o.ylabel ? 52 : 38, mr = 12, mt = 10, mb = o.xlabel ? 42 : 24;
    if (o.bare) { ml = mr = mt = mb = 0; }
    var ih = Math.max(10, box.h - mt - mb), yf0 = o.yfmt || function (v) { return String(v); };
    if (!o.bare) {   /* widen the left margin when tick labels are wide, so they never meet the axis title */
      var yt0 = o.yticks || niceTicks(o.ymin, o.ymax, Math.max(2, Math.round(ih / 50))), wmax = 0;
      yt0.forEach(function (v) { wmax = Math.max(wmax, VZ.measure(ctx, yf0(v), { size: 11 })); });
      ml = Math.max(ml, Math.ceil(wmax) + 12 + (o.ylabel ? 22 : 0));
    }
    var ix = box.x + ml, iy = box.y + mt, iw = Math.max(10, box.w - ml - mr);
    var P = { x: ix, y: iy, w: iw, h: ih, xmin: o.xmin, xmax: o.xmax, ymin: o.ymin, ymax: o.ymax };
    P.X = function (v) { return ix + (v - o.xmin) / (o.xmax - o.xmin) * iw; };
    P.Y = function (v) { return iy + ih - (v - o.ymin) / (o.ymax - o.ymin) * ih; };
    P.invX = function (px) { return o.xmin + (px - ix) / iw * (o.xmax - o.xmin); };
    P.invY = function (py) { return o.ymin + (iy + ih - py) / ih * (o.ymax - o.ymin); };
    P.inside = function (p) { return p.x >= ix && p.x <= ix + iw && p.y >= iy && p.y <= iy + ih; };
    if (o.bare) return P;
    var xt = o.xticks || niceTicks(o.xmin, o.xmax, Math.max(2, Math.round(iw / 80)));
    var yt = o.yticks || niceTicks(o.ymin, o.ymax, Math.max(2, Math.round(ih / 50)));
    var xf = o.xfmt || function (v) { return String(v); }, yf = o.yfmt || function (v) { return String(v); };
    xt.forEach(function (v) {
      var px = P.X(v); if (o.grid !== false) VZ.line(ctx, px, iy, px, iy + ih, { color: C.grid, width: 1 });
      var lab = xf(v), half = VZ.measure(ctx, lab, { size: 11 }) / 2, lx = VZ.clamp(px, box.x + half + 2, box.x + box.w - half - 2);   // keep wide end labels on the board
      VZ.text(ctx, lab, lx, iy + ih + 12, { size: 11, color: C.dim, align: 'center' });
    });
    yt.forEach(function (v) {
      var py = P.Y(v); if (o.grid !== false) VZ.line(ctx, ix, py, ix + iw, py, { color: C.grid, width: 1 });
      VZ.text(ctx, yf(v), ix - 7, py, { size: 11, color: C.dim, align: 'right' });
    });
    if (o.zero !== false) {
      if (o.ymin < 0 && o.ymax > 0) VZ.line(ctx, ix, P.Y(0), ix + iw, P.Y(0), { color: C.axis, width: 1.5 });
      if (o.xmin < 0 && o.xmax > 0) VZ.line(ctx, P.X(0), iy, P.X(0), iy + ih, { color: C.axis, width: 1.5 });
    }
    ctx.save(); ctx.strokeStyle = C.axis; ctx.lineWidth = 1; ctx.strokeRect(ix + 0.5, iy + 0.5, iw - 1, ih - 1); ctx.restore();
    if (o.xlabel) VZ.text(ctx, o.xlabel, ix + iw / 2, iy + ih + 30, { size: 12, color: C.dim, align: 'center' });
    if (o.ylabel) VZ.text(ctx, o.ylabel, box.x + 12, iy + ih / 2, { size: 12, color: C.dim, align: 'center', rotate: -Math.PI / 2 });
    return P;
  };
  function clipTo(ctx, P) { ctx.beginPath(); ctx.rect(P.x, P.y, P.w, P.h); ctx.clip(); }
  /* polyline through data points; o = {color,width,dash,alpha,upTo (0..1 fraction drawn), fill (colour under curve)} */
  VZ.curve = function (ctx, P, xs, ys, o) {
    o = o || {}; var n = Math.max(0, Math.min(xs.length, Math.ceil(xs.length * (o.upTo == null ? 1 : o.upTo)))); if (n < 1) return;
    ctx.save(); clipTo(ctx, P);
    if (o.fill && n > 1) { ctx.beginPath(); ctx.moveTo(P.X(xs[0]), P.Y(P.ymin)); for (var k = 0; k < n; k++) ctx.lineTo(P.X(xs[k]), P.Y(ys[k])); ctx.lineTo(P.X(xs[n - 1]), P.Y(P.ymin)); ctx.closePath(); ctx.fillStyle = o.fill; ctx.fill(); }
    strokeSet(ctx, { color: o.color || C.blue, width: o.width || 2.25, dash: o.dash, alpha: o.alpha });
    ctx.beginPath(); for (var i = 0; i < n; i++) { var px = P.X(xs[i]), py = P.Y(ys[i]); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); } ctx.stroke(); ctx.restore();
  };
  /* a function over the plot; o.from and o.to draw only a part of it */
  VZ.fn = function (ctx, P, f, o) { o = o || {}; var xs = VZ.linspace(o.from == null ? P.xmin : Math.max(P.xmin, o.from), o.to == null ? P.xmax : Math.min(P.xmax, o.to), o.n || 160); VZ.curve(ctx, P, xs, xs.map(f), o); };
  VZ.dots = function (ctx, P, xs, ys, o) {
    o = o || {}; ctx.save(); clipTo(ctx, { x: P.x - 6, y: P.y - 6, w: P.w + 12, h: P.h + 12 });
    for (var i = 0; i < xs.length; i++) { var col = typeof o.color === 'function' ? o.color(i) : (o.color || C.blue); VZ.circle(ctx, P.X(xs[i]), P.Y(ys[i]), o.r || 3.5, { fill: col, stroke: o.stroke, alpha: o.alpha }); }
    ctx.restore();
  };

  /* Heatmap of a 2-D array. o = {min,max,scale:'seq'|'div',color,rowLabels,colLabels,labelW,values,fmt,hi:{r,c},hiRow,hiCol,square,gap,alpha(r,c)}
     Returns {rect(r,c), cellAt(p)} for hit-testing. */
  VZ.heatmap = function (ctx, M, box, o) {
    o = o || {}; var rows = M.length, cols = rows ? M[0].length : 0; if (!rows || !cols) return { rect: function () { return null; }, cellAt: function () { return null; } };
    var lm = o.rowLabels ? (o.labelW || 58) : 0, tm = o.colLabels ? 22 : 0, gap = o.gap == null ? 2 : o.gap;
    var cw = (box.w - lm) / cols, ch = (box.h - tm) / rows;
    if (o.square) { cw = ch = Math.min(cw, ch); }
    var x0 = box.x + lm + (o.square ? ((box.w - lm) - cw * cols) / 2 : 0), y0 = box.y + tm;
    var flat = [].concat.apply([], M), mn = o.min == null ? VZ.min(flat) : o.min, mx = o.max == null ? VZ.max(flat) : o.max;
    var mabs = Math.max(Math.abs(mn), Math.abs(mx)) || 1, f = o.fmt || function (v) { return VZ.fmt(v, 2); };
    var showVals = o.values !== false && cw >= 38 && ch >= 18;
    for (var r = 0; r < rows; r++) for (var c = 0; c < cols; c++) {
      var v = M[r][c], fill = o.scale === 'div' ? VZ.div(v / mabs) : VZ.seq(mx > mn ? (v - mn) / (mx - mn) : 0, o.color);
      var a = o.alpha ? o.alpha(r, c) : 1;
      VZ.rrect(ctx, x0 + c * cw + gap / 2, y0 + r * ch + gap / 2, cw - gap, ch - gap, Math.min(5, cw / 6), { fill: fill, alpha: a });
      if (showVals) VZ.text(ctx, f(v), x0 + c * cw + cw / 2, y0 + r * ch + ch / 2 + 0.5, { size: Math.min(12, Math.max(11, cw / 4.2)), color: VZ.on(fill), align: 'center', mono: true, alpha: a });
    }
    if (o.rowLabels) o.rowLabels.forEach(function (l, i) { VZ.text(ctx, l, x0 - 8, y0 + i * ch + ch / 2, { size: 12, color: o.hiRow === i || (o.hi && o.hi.r === i) ? C.ink : C.dim, align: 'right', mono: o.monoLabels !== false, weight: o.hiRow === i ? 700 : 500 }); });
    if (o.colLabels) o.colLabels.forEach(function (l, i) { VZ.text(ctx, l, x0 + i * cw + cw / 2, box.y + 10, { size: 12, color: o.hiCol === i || (o.hi && o.hi.c === i) ? C.ink : C.dim, align: 'center', mono: o.monoLabels !== false, weight: o.hiCol === i ? 700 : 500 }); });
    if (o.hiRow != null && o.hiRow >= 0 && o.hiRow < rows) VZ.rrect(ctx, x0, y0 + o.hiRow * ch, cw * cols, ch, 6, { stroke: C.amber, width: 2 });
    if (o.hiCol != null && o.hiCol >= 0 && o.hiCol < cols) VZ.rrect(ctx, x0 + o.hiCol * cw, y0, cw, ch * rows, 6, { stroke: C.amber, width: 2 });
    if (o.hi && o.hi.r >= 0 && o.hi.c >= 0 && o.hi.r < rows && o.hi.c < cols) VZ.rrect(ctx, x0 + o.hi.c * cw, y0 + o.hi.r * ch, cw, ch, 6, { stroke: C.white, width: 2.5 });
    return {
      x: x0, y: y0, cw: cw, ch: ch, w: cw * cols, h: ch * rows,
      rect: function (r, c) { return { x: x0 + c * cw, y: y0 + r * ch, w: cw, h: ch, cx: x0 + c * cw + cw / 2, cy: y0 + r * ch + ch / 2 }; },
      cellAt: function (p) { var c = Math.floor((p.x - x0) / cw), r = Math.floor((p.y - y0) / ch); return (r >= 0 && r < rows && c >= 0 && c < cols) ? { r: r, c: c } : null; }
    };
  };

  /* Bar chart. Horizontal by default (good for "next token" lists). o = {labels,max,color (string | fn(i)),fmt,hi,vertical,labelW,values,mono} */
  VZ.bars = function (ctx, vals, box, o) {
    o = o || {}; var n = vals.length, mx = o.max == null ? Math.max(1e-9, VZ.max(vals.map(Math.abs))) : o.max, f = o.fmt || function (v) { return VZ.fmt(v, 2); }, rects = [];
    function col(i) { return typeof o.color === 'function' ? o.color(i) : (o.hi === i ? C.amber : (o.color || C.blue)); }
    if (o.vertical) {
      var lb = o.labels ? 20 : 0, bw = box.w / n, base = box.y + box.h - lb, hmax = box.h - lb - 16;
      for (var i = 0; i < n; i++) {
        var h = Math.abs(vals[i]) / mx * hmax, bx = box.x + i * bw + bw * 0.14, wv = bw * 0.72;
        VZ.rrect(ctx, bx, base - h, wv, h, Math.min(4, wv / 4), { fill: col(i) });
        if (o.values !== false && bw >= 30) VZ.text(ctx, f(vals[i]), bx + wv / 2, base - h - 8, { size: 11, color: C.dim, align: 'center', mono: true });
        if (o.labels) VZ.text(ctx, o.labels[i], bx + wv / 2, base + 11, { size: 11.5, color: o.hi === i ? C.ink : C.dim, align: 'center', mono: o.mono !== false });
        rects.push({ x: box.x + i * bw, y: box.y, w: bw, h: box.h });
      }
      VZ.line(ctx, box.x, base + 0.5, box.x + box.w, base + 0.5, { color: C.axis, width: 1 });
    } else {
      var lw = o.labels ? (o.labelW || 72) : 0, vw = o.values === false ? 0 : 46, rh = box.h / n, wmax = Math.max(10, box.w - lw - vw);
      for (var j = 0; j < n; j++) {
        var w = Math.abs(vals[j]) / mx * wmax, by = box.y + j * rh + rh * 0.16, bh = rh * 0.68;
        VZ.rrect(ctx, box.x + lw, by, wmax, bh, Math.min(5, bh / 3), { fill: C.panel });
        VZ.rrect(ctx, box.x + lw, by, Math.max(w, 2), bh, Math.min(5, bh / 3), { fill: col(j) });
        if (o.labels) VZ.text(ctx, o.labels[j], box.x + lw - 8, by + bh / 2 + 0.5, { size: Math.min(13, Math.max(11, rh * 0.5)), color: o.hi === j ? C.ink : C.dim, align: 'right', mono: o.mono !== false, weight: o.hi === j ? 700 : 500 });
        if (vw) VZ.text(ctx, f(vals[j]), box.x + lw + wmax + 8, by + bh / 2 + 0.5, { size: 11.5, color: C.dim, mono: true });
        rects.push({ x: box.x, y: box.y + j * rh, w: box.w, h: rh });
      }
    }
    return { rects: rects, at: function (p) { for (var k = 0; k < rects.length; k++) if (VZ.inRect(p, rects[k])) return k; return -1; } };
  };

  /* A row (or wrapped rows) of token boxes. Returns rects with x,y,w,h,cx,cy and .height / .width on the array.
     o = {size,h,padX,gap,maxW,align:'left'|'center',fill (string|fn(i)),color (string|fn(i)),stroke (fn(i)|string),hi,mono,alpha (fn(i)),dry} */
  VZ.chips = function (ctx, labels, x, y, o) {
    o = o || {}; var size = o.size || 14, h = o.h || size + 16, padX = o.padX == null ? 10 : o.padX, gap = o.gap == null ? 6 : o.gap, mono = o.mono !== false;
    var ws = labels.map(function (l) { return Math.max(h * 0.9, VZ.measure(ctx, l, { size: size, mono: mono, weight: 600 }) + padX * 2); });
    var rowsArr = [[]], rw = 0, maxW = o.maxW || Infinity;
    ws.forEach(function (w, i) { var row = rowsArr[rowsArr.length - 1]; if (row.length && rw + w > maxW) { rowsArr.push([i]); rw = w + gap; } else { row.push(i); rw += w + gap; } });
    var rects = [], yy = y, widest = 0;
    rowsArr.forEach(function (row) {
      var tw = row.reduce(function (s, i) { return s + ws[i]; }, 0) + gap * (row.length - 1), xx = o.align === 'center' && isFinite(maxW) ? x + (maxW - tw) / 2 : x;
      widest = Math.max(widest, tw);
      row.forEach(function (i) { rects[i] = { x: xx, y: yy, w: ws[i], h: h, cx: xx + ws[i] / 2, cy: yy + h / 2 }; xx += ws[i] + gap; });
      yy += h + gap;
    });
    rects.height = yy - y - gap; rects.width = widest;
    if (!o.dry) labels.forEach(function (l, i) {
      var r = rects[i], a = o.alpha ? o.alpha(i) : 1, fill = typeof o.fill === 'function' ? o.fill(i) : (o.fill || C.panel);
      var stroke = typeof o.stroke === 'function' ? o.stroke(i) : (o.hi === i ? C.amber : (o.stroke || null));
      VZ.rrect(ctx, r.x, r.y, r.w, r.h, 7, { fill: fill, stroke: stroke, width: 2, alpha: a });
      VZ.text(ctx, l, r.cx, r.cy + 0.5, { size: size, mono: mono, weight: 600, align: 'center', color: typeof o.color === 'function' ? o.color(i) : (o.color || VZ.on(fill)), alpha: a });
    });
    rects.at = function (p) { for (var k = 0; k < rects.length; k++) if (VZ.inRect(p, rects[k])) return k; return -1; };
    return rects;
  };

  /* A vector as a strip of cells coloured by value. o = {cell,gap,vertical,scale (value mapped to full colour),values,label,alpha,seq (colour for 0..1 data)} */
  VZ.vec = function (ctx, v, x, y, o) {
    o = o || {}; var cell = o.cell || 18, gap = o.gap == null ? 2 : o.gap, sc = o.scale || Math.max(1e-9, VZ.max(v.map(Math.abs)));
    for (var i = 0; i < v.length; i++) {
      var cx = o.vertical ? x : x + i * (cell + gap), cy = o.vertical ? y + i * (cell + gap) : y, fill = o.seq ? VZ.seq(v[i] / sc, o.seq) : VZ.div(v[i] / sc);
      VZ.rrect(ctx, cx, cy, cell, cell, Math.min(4, cell / 5), { fill: fill, alpha: o.alpha });
      if (o.values && cell >= 30) VZ.text(ctx, VZ.fmt(v[i], o.digits == null ? 1 : o.digits), cx + cell / 2, cy + cell / 2 + 0.5, { size: Math.min(12, cell / 3), mono: true, align: 'center', color: VZ.on(fill), alpha: o.alpha });
    }
    var w = o.vertical ? cell : v.length * (cell + gap) - gap, h = o.vertical ? v.length * (cell + gap) - gap : cell;
    if (o.label) VZ.text(ctx, o.label, o.vertical ? x + cell / 2 : x - 8, o.vertical ? y - 10 : y + cell / 2, { size: 12, color: o.labelColor || C.dim, align: o.vertical ? 'center' : 'right', alpha: o.alpha, mono: !!o.monoLabel });
    return { x: x, y: y, w: w, h: h, cx: x + w / 2, cy: y + h / 2 };
  };

  /* A layered network diagram. sizes = [3,4,2]. o = {r, weight(l,i,j) -> -1..1, act(l,i) -> -1..1, labels:[...], maxNodes}
     Returns positions pos[l][i] = {x,y}. */
  VZ.net = function (ctx, sizes, box, o) {
    o = o || {}; var L = sizes.length, pos = [], r = o.r || Math.max(6, Math.min(16, box.h / (VZ.max(sizes) * 3)));
    for (var l = 0; l < L; l++) {
      var n = sizes[l], x = L === 1 ? box.x + box.w / 2 : box.x + r + (box.w - 2 * r) * l / (L - 1), col = [];
      for (var i = 0; i < n; i++) col.push({ x: x, y: box.y + box.h * (i + 1) / (n + 1) });
      pos.push(col);
    }
    for (l = 0; l < L - 1; l++) for (i = 0; i < sizes[l]; i++) for (var j = 0; j < sizes[l + 1]; j++) {
      var wgt = o.weight ? o.weight(l, i, j) : 0.25, a = pos[l][i], b = pos[l + 1][j];
      VZ.line(ctx, a.x + r, a.y, b.x - r, b.y, { color: o.weight ? (wgt >= 0 ? C.blue : C.rose) : C.axis, width: 0.6 + Math.min(1, Math.abs(wgt)) * 2.6, alpha: o.weight ? 0.25 + Math.min(1, Math.abs(wgt)) * 0.7 : 0.55 });
    }
    for (l = 0; l < L; l++) for (i = 0; i < sizes[l]; i++) {
      var v = o.act ? o.act(l, i) : 0, p = pos[l][i];
      VZ.circle(ctx, p.x, p.y, r, { fill: o.act ? VZ.div(v) : C.panel, stroke: C.dim, width: 1.5 });
    }
    if (o.labels) o.labels.forEach(function (t, li) { if (t && pos[li]) VZ.text(ctx, t, pos[li][0].x, box.y + box.h - 2, { size: 11.5, color: C.dim, align: 'center', base: 'bottom' }); });
    pos.r = r; return pos;
  };

  /* ----------------------------------------------------------------- stage */
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  /* Build-up helpers: nothing just appears. All of them read the seconds since the step began (s.stepT).
     lin: a straight 0..1 progress (VZ.prog is the eased one). token: a value travels on a small plate from one
     place to another while p goes from 0 to 1. pulse: a dot runs along a link. drawIn: whatever fn draws inside
     the plot or box P appears from left to right. */
  VZ.lin = function (t, dur, delay) { return VZ.clamp(((t || 0) - (delay || 0)) / (dur || 0.5), 0, 1); };
  VZ.token = function (ctx, x1, y1, x2, y2, p, text, color) { if (p <= 0 || p >= 1) return; var K = VZ.colors, q = VZ.ease(p); VZ.label(ctx, text, VZ.lerp(x1, x2, q), VZ.lerp(y1, y2, q), { color: color || K.ink, size: 12, align: 'center', mono: true, fill: K.bg, stroke: color || K.ink }); };
  VZ.pulse = function (ctx, x1, y1, x2, y2, p, color) { if (p > 0 && p < 1) VZ.circle(ctx, VZ.lerp(x1, x2, p), VZ.lerp(y1, y2, p), 4.5, { fill: color || VZ.colors.amber }); };
  VZ.drawIn = function (ctx, P, p, fn) { ctx.save(); ctx.beginPath(); ctx.rect(P.x - 2, P.y - 4, (P.w + 4) * p, P.h + 8); ctx.clip(); fn(); ctx.restore(); };
  /* A code listing on a board, for a simulator that runs code one line at a time (week 7, "The training loop,
     line by line"). lines: array of strings. o = { head: a line above the numbered ones ('for step in range(2000):'),
     pc: index of the line that runs next (amber frame), last: index of the line that just ran (green),
     marks: { index: word } paints a line and writes the word at its right end: rose, or green for 'fixed',
     size, rowH }. Returns { h: height used, rowY: function (i) }, so that an arrow can start at a line. */
  VZ.listing = function (ctx, box, lines, o) {
    o = o || {}; var K = VZ.colors, rh = o.rowH || 25, size = o.size || (box.w < 300 ? 12 : 12.5), off = o.head ? 1 : 0, n = lines.length + off, y0 = box.y + 14, x = box.x;
    function rowY(i) { return y0 + (i + off) * rh; }
    VZ.rrect(ctx, x - 4, box.y - 4, box.w + 8, n * rh + 14, 8, { fill: K.panel });
    if (o.head) VZ.text(ctx, o.head, x + 6, y0, { size: size, mono: true, color: K.dim });
    lines.forEach(function (str, i) {
      var y = rowY(i), word = o.marks && o.marks[i], mark = word === 'fixed' ? K.green : K.rose;
      if (word) VZ.rrect(ctx, x, y - 11, box.w, 22, 5, { fill: VZ.alpha(mark, 0.14) });
      if (i === o.pc) VZ.rrect(ctx, x, y - 11, box.w, 22, 5, { fill: VZ.alpha(K.amber, 0.2), stroke: K.amber, width: 1.5 });
      VZ.text(ctx, String(i + 1), x + 8, y, { size: 11, color: K.faint, mono: true });
      VZ.text(ctx, str, x + 30, y + 0.5, { size: size, mono: true, color: word ? mark : i === o.last ? K.green : K.ink, weight: word || i === o.pc ? 700 : 500 });
      if (word) VZ.text(ctx, word, x + box.w - 8, y + 0.5, { size: 11, color: mark, weight: 700, align: 'right' });
    });
    return { h: n * rh + 14, rowY: rowY };
  };

  VZ.stages = [];

  VZ.stage = function (target, opts) {
    var fig = typeof target === 'string' ? document.querySelector(target) : target;
    if (!fig) { report('VZ.stage: target not found: ' + target); return null; }
    opts = opts || {};
    var id = fig.id || (typeof target === 'string' ? target : 'stage' + VZ.stages.length);
    var mount = fig.classList.contains('viz-stage') ? fig : fig.querySelector('.viz-stage');
    if (!mount) { mount = el('div', 'viz-stage'); fig.insertBefore(mount, fig.firstChild); }
    mount.innerHTML = ''; mount.classList.add('is-mounted');
    var wrap = el('div', 'viz-canvas'), canvas = el('canvas'), stepCap = el('p', 'viz-step'), bar = el('div', 'viz-controls');
    /* A guided simulator adds: a header that names it, a rail of steps with the narration ABOVE the picture
       (read what to do, then look), and a watch strip of the live values below it. */
    var head = el('div', 'viz-head'), top = el('div', 'viz-top'), rail = el('div', 'viz-rail'), say = el('div', 'viz-say'), watchEl = el('div', 'viz-watch');
    head.hidden = top.hidden = watchEl.hidden = true; say.setAttribute('aria-live', 'polite'); top.appendChild(rail); top.appendChild(say);
    wrap.appendChild(canvas); mount.appendChild(head); mount.appendChild(top); mount.appendChild(wrap); mount.appendChild(watchEl); mount.appendChild(stepCap); mount.appendChild(bar);
    /* Two more parts, both empty unless the lesson asks for them: the row of runs under the header (opts.runs),
       and the choice of a step that waits, under the narration (a step with ask). */
    var runsEl = el('div', 'viz-runs'), askEl = el('div', 'viz-ask'); runsEl.hidden = askEl.hidden = true;
    mount.insertBefore(runsEl, top); top.appendChild(askEl);
    /* On a narrow board (under 620 px, where lessons stack their panels) the order is: picture, values, the step
       buttons, then the rail and the narration: the stylesheet does this for .is-narrow. The buttons stand above
       the words, so Next keeps its place whatever the length of the narration, and no room is kept empty.
       On a wide board the words are above the picture. A step that waits needs more room there, for its options:
       the box of the words has that room from the moment the question is asked, and then keeps it, so that Next
       does not jump at the choice or after it. askHeight is set by the steps control. */
    var narrow = false, wordsW = 0, baseH = 0, heldH = 0, measureWords = null, askHeight = null, holdWords = false;
    function fitWords() {
      var w = wrap.clientWidth; if (!w || top.hidden) return;
      var nw = w < 620;
      if (nw !== narrow) { narrow = nw; mount.classList.toggle('is-narrow', nw); wordsW = 0; lastFit = ''; tidy(); }
      if (narrow || !holdWords) { if (top.style.minHeight) top.style.minHeight = ''; return; }
      if (w !== wordsW) { wordsW = w; heldH = 0; baseH = narrow && measureWords ? measureWords() : 0; }
      var ask = askHeight ? askHeight() : 0;   /* 0 unless the step on the board asks a question */
      if (narrow && !ask) { top.style.minHeight = ''; baseH = Math.max(baseH, Math.ceil(top.getBoundingClientRect().height)); }   /* a narration that depends on the state may be longer than it was when measured */
      if (!narrow) heldH = Math.max(heldH, ask);
      var need = Math.max(narrow ? baseH : heldH, ask);
      top.style.minHeight = need ? need + 'px' : '';
    }
    /* The bar always has the same three groups, in this order: the step buttons, then everything else that is clicked
       (choices, switches, action buttons), then everything that is dragged or typed, laid out as an even grid.
       A group with nothing to show is hidden. The grid gets as many columns as fit the bar with a comfortable
       track, chosen so that no knob is left alone on a line: 3 knobs are 3 across or stacked, never 2 + 1. */
    var navG = el('div', 'vc-group vc-nav'), optG = el('div', 'vc-group vc-opts'), gridG = el('div', 'vc-group vc-grid');
    bar.appendChild(navG); bar.appendChild(optG); bar.appendChild(gridG);
    function textW(node, str) {   /* natural width of a text in the node's own font, whatever the layout is now */
      var cs = getComputedStyle(node), m = VZ._mctx || (VZ._mctx = document.createElement('canvas').getContext('2d'));
      m.font = cs.fontStyle + ' ' + cs.fontWeight + ' ' + cs.fontSize + ' ' + cs.fontFamily;
      return m.measureText(str == null ? node.textContent : str).width;
    }
    var lastFit = '';
    function tidy() {
      [navG, optG, gridG].forEach(function (g) {
        var n = 0; for (var i = 0; i < g.children.length; i++) if (!g.children[i].hidden) n++;
        g.hidden = !n; if (g === gridG) g.setAttribute('data-n', n);
      });
      /* a knob marked row: true takes a line of its own; the others share the columns */
      var cells = [], n = 0; for (var i = 0; i < gridG.children.length; i++) { var ch = gridG.children[i]; if (!ch.hidden) { cells.push(ch); if (!ch._row) n++; } }
      var box = bar.clientWidth ? bar : gridG, bw = box.clientWidth; if (!cells.length || !bw) return;   /* on a narrow board the bar has no box of its own */
      n = n || 1;
      var rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16, bcs = getComputedStyle(box);
      var avail = bw - parseFloat(bcs.paddingLeft) - parseFloat(bcs.paddingRight), og = 1.9 * rem, ig = 0.65 * rem, lab = 0, body = 0;
      cells.forEach(function (cell) {
        var l = cell.querySelector('.vc-label'), o = cell.querySelector('output');
        if (l) lab = Math.max(lab, textW(l));
        body = Math.max(body, o ? 7 * rem + ig + 4 + Math.max(textW(o, cell._long || o.textContent), parseFloat(o.style.minWidth) * textW(o, '0') || 0) : 10 * rem);
      });
      /* Two arrangements. Short labels sit beside their track (label, track, value). Long labels sit above it,
         so that knobs with long names still stand side by side instead of in a tall stack. */
      var colsFor = function (need) {
        var most = Math.max(1, Math.min(opts.knobCols || 4, n, Math.floor((avail + og) / (need + og)))), cols = 1, c;
        for (c = most; c > 1 && cols === 1; c--) if (n % c === 0) cols = c;                 /* full rows */
        for (c = most; c > 2 && cols === 1; c--) if (n % c >= 2) cols = c;                  /* or a last row of two or more */
        if (cols === 1 && n > 4 && most > 1) cols = most;                                  /* many knobs: a short last row beats a tall stack */
        return cols;
      };
      var needSide = Math.ceil(Math.min(lab, avail * 0.45) + ig + body), needTop = Math.ceil(Math.max(Math.min(lab, avail), body));
      var cS = colsFor(needSide), cT = colsFor(needTop), top = lab > 6.5 * rem || (cS === 1 && cT > 1);
      var cols = top ? cT : cS, need = top ? needTop : needSide;
      var fit = cols + '|' + need + '|' + top + '|' + Math.round(avail) + '|' + (box === bar);
      if (fit === lastFit) return; lastFit = fit;
      gridG.classList.toggle('is-top', top);
      gridG.style.setProperty('--cols', cols); gridG.style.setProperty('--need', need + 'px');
      gridG.style.maxWidth = box === bar ? Math.round(cols * (need + 10 * rem) + (cols - 1) * og) + 'px' : '';   /* on a narrow board the grid is a row of its own, edge to edge */
    }
    stepCap.hidden = true; stepCap.setAttribute('aria-live', 'polite');
    if (opts.title) { head.hidden = false; head.appendChild(el('span', 'viz-kind', opts.kind || 'Simulator')); head.appendChild(el('span', 'viz-name', opts.title)); }
    var lastSay = null, lastWatch = null;
    function escH(v) { return String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
    var capEl = fig.querySelector('figcaption');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', opts.label || (capEl ? capEl.textContent.trim() : 'Interactive figure'));
    var ctx = canvas.getContext('2d'), dpr = 1, st = Object.assign({}, opts.state || {});
    var S = { w: 0, h: 0, t: 0, dt: 0, rdt: 0, stepT: 99, state: st, pointer: { x: -9999, y: -9999, down: false, inside: false }, playing: false, reduced: reduced, colors: C, prevStep: 0 };
    var api = { id: id, el: fig, canvas: canvas, state: st, S: S, opts: opts, mount: mount };
    mount.addEventListener('pointerenter', function () { hoverStage = api; });
    mount.addEventListener('pointerleave', function () { if (hoverStage === api) hoverStage = null; });
    mount.addEventListener('pointerdown', function () { usedStage = api; });
    mount.addEventListener('focusin', function () { usedStage = api; });
    var stepStart = -1e9, ctrls = [], raf = 0, last = 0, visible = true, kickUntil = 0, dirty = true, failed = false, playBtn = null;
    var stepHides = null, firstStep = null;   /* set by the steps control */

    /* ---- runs ----
       runs: [['ok', 'The loop as written'], ['plus', 'Plus in place of minus', 'broken'], ...] puts a row of buttons
       under the header: several ways to play the same simulator. st.run holds the id of the chosen run; draw, say
       and reset read it. Choosing a run starts the simulator again from its first step, as Reset does, and Reset
       keeps the run. A third item marks a run in which something is wrong on purpose. stage.run(id) chooses one. */
    var curRun = null, runList = null;
    if (opts.runs && opts.runs.length) {
      runList = opts.runs.map(function (r) { return Array.isArray(r) ? r : [r, String(r)]; });
      curRun = st.run == null ? runList[0][0] : st.run; st.run = curRun;
      runsEl.hidden = false; runsEl.setAttribute('role', 'group'); runsEl.setAttribute('aria-label', 'Run');
      runsEl.appendChild(el('span', 'viz-runs-label', opts.runsLabel || 'Run'));
      var runBtns = runList.map(function (r) {
        var b = el('button', 'viz-run' + (r[2] ? ' is-broken' : ''), r[1]); b.type = 'button';
        if (r[2]) { b.setAttribute('aria-label', r[1] + ' (a run with a mistake)'); b.title = 'A run with a mistake'; }
        b.addEventListener('click', function () { pickRun(r[0]); }); runsEl.appendChild(b); return b;
      });
      var syncRuns = function () { runBtns.forEach(function (b, i) { b.setAttribute('aria-pressed', runList[i][0] === curRun ? 'true' : 'false'); }); };
      var pickRun = function (rid) {
        curRun = rid; st.run = rid; syncRuns();
        if (api.keys) api.keys('reset');
        else { try { if (opts.reset) opts.reset(st, api); } catch (e) { report(id + ' reset: ' + e); } }
        changed('run');
      };
      api.run = function (rid) { if (runList.some(function (r) { return r[0] === rid; })) pickRun(rid); };
      syncRuns();
      /* self-test: every other run is played with every control, then the first run is put back */
      var runRec = { key: 'run', sync: syncRuns };
      runRec.test = function () {
        runList.forEach(function (r, ri) { if (!ri) return; pickRun(r[0]); paint(); ctrls.forEach(function (c) { if (c !== runRec && c.test) c.test(); }); });
        pickRun(runList[0][0]); paint();
      };
      ctrls.push(runRec);
    }

    function heightFor(w) {
      if (typeof opts.height === 'function') return Math.round(opts.height(w));
      if (typeof opts.height === 'number') return opts.height;
      return Math.round(VZ.clamp(w * 0.56, 300, 460));
    }
    function size(force) {
      var w = Math.round(force || wrap.clientWidth); if (!w) return false;
      var h = heightFor(w); dpr = Math.min(2, window.devicePixelRatio || 1);
      if (w === S.w && h === S.h && canvas.width === Math.round(w * dpr)) return true;
      S.w = w; S.h = h; canvas.style.height = h + 'px'; canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
      return true;
    }
    function paint() {
      if (!S.w && !size()) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, S.w, S.h);
      ctx.fillStyle = C.bg; ctx.fillRect(0, 0, S.w, S.h);
      ctx.save(); VZ._aud = VZ.audit ? { id: id, w: S.w, h: S.h, dpr: dpr } : null;
      try { if (opts.draw) opts.draw(ctx, S, st, api); }
      catch (e) {
        if (!failed) report(id + ' draw: ' + (e && e.stack ? e.stack.split('\n').slice(0, 3).join(' | ') : e));
        failed = true; ctx.restore(); ctx.save(); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        VZ.text(ctx, 'This figure hit an error: ' + (e && e.message ? e.message : e), 16, 24, { color: C.rose, size: 13 });
      }
      ctx.restore();
      if (opts.watch) {
        try {
          var hw = (opts.watch(st, S) || []).map(function (x) { return '<span class="vw' + (x[2] ? ' vw-' + x[2] : '') + '"><b>' + escH(x[0]) + '</b>' + escH(x[1]) + '</span>'; }).join('');
          if (hw !== lastWatch) { lastWatch = hw; watchEl.hidden = !hw; watchEl.innerHTML = hw; }
        } catch (e) { if (!failed) report(id + ' watch: ' + e); failed = true; }
      }
    }
    function frame(now) {
      raf = 0; var dt = Math.min(0.05, Math.max(0, (now - last) / 1000)); last = now;
      S.dt = S.playing ? dt : 0; S.rdt = dt; if (S.playing) S.t += dt; S.stepT = reduced ? 99 : Math.min(99, (now - stepStart) / 1000);
      if (S.playing && opts.tick) { try { opts.tick(S, st, api); } catch (e) { report(id + ' tick: ' + e); S.playing = false; } }
      paint(); dirty = false;
      if (!raf && visible && (S.playing || now < kickUntil)) raf = requestAnimationFrame(frame);   // !raf: a redraw asked for during this frame already scheduled the next one
    }
    function request() { if (!raf && visible) { last = performance.now(); raf = requestAnimationFrame(frame); } dirty = true; }
    api.redraw = request;
    api.kick = function (sec) { kickUntil = Math.max(kickUntil, performance.now() + (sec == null ? 1.2 : sec) * 1000); request(); };
    api.play = function () { S.playing = true; syncPlay(); request(); };
    api.pause = function () { S.playing = false; syncPlay(); request(); };
    api.toggle = function () { if (S.playing) api.pause(); else api.play(); };
    api.cursor = function (c) { canvas.style.cursor = c || ''; };
    api.caption = function (text) { stepCap.hidden = !text; stepCap.textContent = text || ''; };
    api.set = function (obj) { Object.keys(obj).forEach(function (k) { st[k] = obj[k]; }); ctrls.forEach(function (c) { if (c.sync) c.sync(); }); api.kick(opts.settle == null ? 0.8 : opts.settle); };
    function changed(key) {
      if (opts.onChange) { try { opts.onChange(key, st[key], st, api); } catch (e) { report(id + ' onChange(' + key + '): ' + e); } }
      ctrls.forEach(function (c) { if (c.sync && c.key !== key) c.sync(); });
      api.kick(opts.settle == null ? 0.8 : opts.settle);
    }
    function syncPlay() { if (playBtn) { playBtn.textContent = S.playing ? 'Pause' : 'Play'; playBtn.setAttribute('aria-pressed', S.playing ? 'true' : 'false'); } }

    /* ---- controls ---- */
    function addControl(c) {
      var rec = { key: c.key, def: c }, node;
      if (c.type === 'slider') {
        if (st[c.key] == null) st[c.key] = c.value == null ? c.min : c.value;
        node = el('label', 'vc vc-slider'); var lab = el('span', 'vc-label', c.label || c.key), inp = el('input'), out = el('output');
        inp.type = 'range'; inp.min = c.min; inp.max = c.max; inp.step = c.step || 'any'; inp.value = st[c.key];
        var f = c.fmt || function (v) { return String(Math.round(v * 100) / 100); };
        out.textContent = f(st[c.key]); node.appendChild(lab); node.appendChild(inp); node.appendChild(out);
        /* reserve room for the longest value the knob can show, so the track does not change length while it is dragged */
        try {
          var probe = [c.min, c.max, st[c.key]], stp = +c.step, cnt = stp > 0 ? Math.round((c.max - c.min) / stp) : 0;
          if (cnt > 0 && cnt <= 240) for (var pi = 1; pi < cnt; pi++) probe.push(+(c.min + pi * stp).toFixed(6));
          var longest = probe.reduce(function (m, v) { var t = String(f(v)); return t.length > m.length ? t : m; }, '00');
          out.style.minWidth = Math.min(14, longest.length) + 'ch'; node._long = longest;
        } catch (e) {}
        inp.addEventListener('input', function () { st[c.key] = parseFloat(inp.value); out.textContent = f(st[c.key]); changed(c.key); });
        rec.sync = function () { if (parseFloat(inp.value) !== st[c.key]) inp.value = st[c.key]; out.textContent = f(st[c.key]); };
        rec.test = function () { [c.min, c.max, (c.min + c.max) / 2, c.value == null ? c.min : c.value].forEach(function (v) { inp.value = v; inp.dispatchEvent(new Event('input')); paint(); }); };
      } else if (c.type === 'toggle') {
        if (st[c.key] == null) st[c.key] = !!c.value;
        node = el('label', 'vc vc-toggle'); var cb = el('input'); cb.type = 'checkbox'; cb.checked = !!st[c.key];
        node.appendChild(cb); node.appendChild(el('span', null, c.label || c.key));
        cb.addEventListener('change', function () { st[c.key] = cb.checked; changed(c.key); });
        rec.sync = function () { cb.checked = !!st[c.key]; };
        rec.test = function () { for (var i = 0; i < 2; i++) { cb.checked = !cb.checked; cb.dispatchEvent(new Event('change')); paint(); } };
      } else if (c.type === 'select' || c.type === 'seg') {
        var optsList = (c.options || []).map(function (o) { return Array.isArray(o) ? o : [o, String(o)]; });
        if (st[c.key] == null) st[c.key] = c.value == null ? optsList[0][0] : c.value;
        if (c.type === 'select') {
          node = el('label', 'vc vc-select'); node.appendChild(el('span', 'vc-label', c.label || c.key)); var sel = el('select');
          optsList.forEach(function (o, i) { var op = el('option', null, o[1]); op.value = String(i); sel.appendChild(op); });
          var idxOf = function () { for (var i = 0; i < optsList.length; i++) if (optsList[i][0] === st[c.key]) return i; return 0; };
          sel.value = String(idxOf()); node.appendChild(sel);
          sel.addEventListener('change', function () { st[c.key] = optsList[+sel.value][0]; changed(c.key); });
          rec.sync = function () { sel.value = String(idxOf()); };
          rec.test = function () { optsList.forEach(function (_, i) { sel.value = String(i); sel.dispatchEvent(new Event('change')); paint(); }); sel.value = '0'; sel.dispatchEvent(new Event('change')); };
        } else {
          node = el('div', 'vc vc-seg'); node.setAttribute('role', 'group'); if (c.label) { node.setAttribute('aria-label', c.label); node.appendChild(el('span', 'vc-label', c.label)); }
          var btns = optsList.map(function (o) {
            var b = el('button', 'vc-segbtn', o[1]); b.type = 'button';
            b.addEventListener('click', function () { st[c.key] = o[0]; rec.sync(); changed(c.key); }); node.appendChild(b); return b;
          });
          rec.sync = function () { btns.forEach(function (b, i) { b.setAttribute('aria-pressed', optsList[i][0] === st[c.key] ? 'true' : 'false'); }); };
          rec.sync();
          rec.test = function () { btns.forEach(function (b) { b.click(); paint(); }); btns[0].click(); };
        }
      } else if (c.type === 'button') {
        node = el('button', 'vc vc-btn' + (c.primary ? ' is-primary' : ''), c.label || 'Run'); node.type = 'button';
        node.addEventListener('click', function () { try { if (c.onClick) c.onClick(st, api); } catch (e) { report(id + ' button "' + c.label + '": ' + e); } ctrls.forEach(function (k) { if (k.sync) k.sync(); }); api.kick(opts.settle == null ? 0.8 : opts.settle); });
        rec.test = function () { for (var i = 0; i < (c.testClicks || 3); i++) { node.click(); paint(); } };
      } else if (c.type === 'text') {
        if (st[c.key] == null) st[c.key] = c.value || '';
        node = el('label', 'vc vc-text'); node.appendChild(el('span', 'vc-label', c.label || c.key)); var ti = el('input'); ti.type = 'text'; ti.value = st[c.key];
        ti.maxLength = c.maxLength || 80; ti.spellcheck = false; ti.autocomplete = 'off'; if (c.placeholder) ti.placeholder = c.placeholder; node.appendChild(ti);
        ti.addEventListener('input', function () { st[c.key] = ti.value; changed(c.key); });
        rec.sync = function () { if (ti.value !== st[c.key]) ti.value = st[c.key]; };
        rec.test = function () { var keep = ti.value; ['', 'a', 'the quick brown fox 123 !?', keep].forEach(function (v) { ti.value = v.slice(0, ti.maxLength > 0 ? ti.maxLength : 80); ti.dispatchEvent(new Event('input')); paint(); }); };   // a reader cannot type past maxLength either
      } else if (c.type === 'steps') {
        /* Two shapes. captions: [...]  a caption under the picture (the original form).
           steps: [{ say: 'html' | function (st), set: {key: value} | function (st, stage) }, ...]  a guided simulator:
           a clickable rail, narration above the picture, Next / Back / Reset (and Play with play: ms), keys n b r.
           Other controls may carry from: n (shown from step n on) or at: [n, m] (shown only at those steps). */
        /* steps may also be one list for each run: steps: { ok: [...], plus: [...] }, keyed by the ids of opts.runs.
           A run with a mistake is usually shorter, and a step that waits may ask something else in each run. The
           rail, the count and Next follow the list of the run on the board. */
        var key = c.key || 'step', lists = (c.steps && !Array.isArray(c.steps) && typeof c.steps === 'object') ? c.steps : null, list = lists ? null : (c.steps || null), count = 0;
        var useRun = function () {
          if (lists) list = lists[st.run] || lists[Object.keys(lists)[0]] || [];
          count = list ? list.length : (c.count || (c.captions ? c.captions.length : 1));
        };
        useRun();
        var everyStep = lists ? Object.keys(lists).reduce(function (a, k) { return a.concat(lists[k] || []); }, []) : (list || []);
        var maxCount = lists ? Math.max.apply(null, Object.keys(lists).map(function (k) { return (lists[k] || []).length; }).concat([1])) : count;
        if (st[key] == null) st[key] = 0;
        node = el('div', 'vc vc-steps'); var prev = el('button', 'vc-btn', 'Back'), pos = el('span', 'vc-pos'), next = el('button', 'vc-btn is-primary', list ? 'Next \u25B8' : 'Next');
        prev.type = next.type = 'button';
        if (list) { node.appendChild(next); node.appendChild(prev); } else { node.appendChild(prev); node.appendChild(pos); node.appendChild(next); }
        var segs = [], timer = 0, playB = null, resetB = null, replayB = null, st0 = null;
        var stopPlay = function () { if (timer) { clearInterval(timer); timer = 0; if (playB) playB.textContent = '\u25B6 Play'; } };
        /* A step may wait for a choice: ask: { options: ['A', 'B'], answer: 0, why: 'html' | function (st, pick),
           set: {...}, dur: seconds }. Next stays off until the reader picks once. Then, right or wrong, the right
           option is marked, the narration gives the reason (why) and Next works. st.pick is the option chosen at
           the step on the board (null before the choice). The step clock starts again at the pick, so that draw can show the
           result being made, and ask.set is applied at the pick, as set is applied when the step is entered.
           A jump forward stops at the first step that has no answer yet. Reset forgets the answers. */
        var picks = {}, askFor = -1, askMark = '', askUI = null, fitSay = null, askH = {}, askW = 0;
        var asks = function (i) { return (list && list[i] && list[i].ask) || null; };
        var waitAt = function (i) { return !!asks(i) && picks[i] == null; };
        var gate = function (i) { for (var j = 0; j < i; j++) if (waitAt(j)) return j; return i; };
        var hasAsk = everyStep.some(function (sp) { return !!(sp && sp.ask); });
        if (hasAsk) { holdWords = true; if (st.pick === undefined) st.pick = null; }
        var whyOf = function (a, j) { var t = ''; try { t = typeof a.why === 'function' ? a.why(st, j) : (a.why || ''); } catch (e) { report(id + ' ask.why: ' + e); } return t; };
        var askBuild = function (a, into) {   /* the options, and one short line beside them: what to do, then how it went */
          var row = el('div', 'viz-ask-opts'), hint = el('span', 'viz-ask-hint', 'Choose one. Then Next works.');
          row.setAttribute('role', 'group'); row.setAttribute('aria-label', 'Choose an answer');
          var btns = (a.options || []).map(function (o) { var b = el('button', 'viz-ask-opt'); b.type = 'button'; b.innerHTML = o; row.appendChild(b); return b; });
          into.appendChild(row); into.appendChild(hint);
          return { btns: btns, hint: hint };
        };
        var askMarks = function () {   /* show what was chosen and what is right */
          var i = st[key], a = asks(i), got = picks[i]; if (!a || !askUI) return;
          askUI.btns.forEach(function (b, j) {
            b.classList.toggle('is-right', got != null && j === a.answer); b.classList.toggle('is-wrong', got != null && j === got && j !== a.answer);
            if (got == null) { b.removeAttribute('aria-disabled'); b.removeAttribute('aria-label'); return; }
            b.setAttribute('aria-disabled', 'true');
            if (j === a.answer || j === got) b.setAttribute('aria-label', b.textContent + (j !== a.answer ? ': your answer, not right' : j === got ? ': your answer, right' : ': the right answer'));
          });
          askUI.hint.textContent = got == null ? 'Choose one. Then Next works.' : got === a.answer ? 'Right.' : 'Not right. The tick marks the right answer.';   /* said in words too, not by colour alone */
          askEl.classList.toggle('is-done', got != null);
        };
        var askNudge = function () {   /* Next was asked for before the choice: point at the options */
          if (!askUI || !askUI.btns.length) return; try { askUI.btns[0].focus(); } catch (e) {}
          askEl.classList.remove('is-nudged'); void askEl.offsetWidth; askEl.classList.add('is-nudged');
        };
        var putSet = function (set) {
          var o = typeof set === 'function' ? set(st, api) : set;
          if (o) Object.keys(o).forEach(function (k) { st[k] = o[k]; if (opts.onChange) { try { opts.onChange(k, st[k], st, api); } catch (e) { report(id + ' onChange(' + k + '): ' + e); } } });
        };
        var applySet = function (i) {
          var sp = list && list[i]; if (!sp) return;
          if (sp.set) putSet(sp.set);
          if (sp.ask && sp.ask.set && picks[i] != null) putSet(sp.ask.set);
        };
        var go = function (i, force) {
          i = VZ.clamp(i, 0, count - 1); if (hasAsk) i = gate(i);
          if (i === st[key] && !force) return;
          S.prevStep = st[key]; st[key] = i; stepStart = performance.now(); S.stepT = reduced ? 99 : 0;
          if (hasAsk) st.pick = picks[i] == null ? null : picks[i];
          applySet(i); ctrls.forEach(function (k) { if (k.sync) k.sync(); }); changed(key);
          var spd = list && list[i] && list[i].dur;   /* dur: seconds this step's animation runs */
          if (asks(i) && picks[i] != null) spd = asks(i).dur;
          api.kick(spd ? spd + 0.5 : (opts.stepDuration == null ? 2.2 : opts.stepDuration));
        };
        var pick = function (j, again) {   /* one choice for each visit of the step; again: the self-test tries every option */
          var i = st[key], a = asks(i); if (!a || !(j >= 0 && j < a.options.length) || (picks[i] != null && !again)) return false;
          picks[i] = j; st.pick = j; stepStart = performance.now(); S.stepT = reduced ? 99 : 0;
          applySet(i); changed('pick');
          api.kick(a.dur ? a.dur + 0.5 : (opts.stepDuration == null ? 2.2 : opts.stepDuration)); return true;
        };
        /* Heights are measured on copies of the words that are never shown: the rail, the narration and, for a
           step that waits, its options. A step that waits is measured twice, with its question and with its reason. */
        var sayOf = function (sp) { var html = ''; try { html = typeof sp.say === 'function' ? sp.say(st, api) : (sp.say || ''); } catch (e) {} return html; };
        var ghostTop = function (html, a) {
          var t = el('div', 'viz-top'), s2 = el('div', 'viz-say'); s2.innerHTML = html; t.appendChild(rail.cloneNode(true)); t.appendChild(s2);
          if (a) { var g = el('div', 'viz-ask'); askBuild(a, g); t.appendChild(g); }
          return t;
        };
        var ghostMax = function (tops) {
          var box = el('div', 'viz-ghost'), hMax = 0; box.setAttribute('aria-hidden', 'true'); box.style.width = top.offsetWidth + 'px';
          tops.forEach(function (t) { box.appendChild(t); }); mount.appendChild(box);
          tops.forEach(function (t) { hMax = Math.max(hMax, t.offsetHeight); }); mount.removeChild(box);
          return hMax ? hMax + 2 : 0;
        };
        if (list) {
          measureWords = function () { return ghostMax(list.filter(function (sp) { return !sp.ask; }).map(function (sp) { return ghostTop(sayOf(sp), null); })); };
          askHeight = function () {
            var i = st[key], a = asks(i); if (!a) return 0;
            if (askW !== top.offsetWidth) { askW = top.offsetWidth; askH = {}; }
            if (askH[i] == null) askH[i] = ghostMax([ghostTop(sayOf(list[i]), a), ghostTop(whyOf(a, a.answer), a)]);
            return askH[i];
          };
        }
        if (list) {
          top.hidden = false;
          VZ.range(maxCount).forEach(function (i) { var b = el('button', 'viz-seg'); b.type = 'button'; b.setAttribute('aria-label', 'Go to step ' + (i + 1) + ' of ' + count); b.addEventListener('click', function () { stopPlay(); go(i); }); rail.appendChild(b); segs.push(b); });
          if (c.play) {
            playB = el('button', 'vc-btn', '\u25B6 Play'); playB.type = 'button';
            playB.addEventListener('click', function () {
              if (timer) { stopPlay(); return; }
              if (st[key] >= count - 1) go(0, true);
              playB.textContent = '\u275A\u275A Pause';
              timer = setInterval(function () { if (st[key] >= count - 1 || waitAt(st[key])) stopPlay(); else go(st[key] + 1); }, typeof c.play === 'number' ? c.play : 1800);
            });
            node.appendChild(playB);
          }
          /* a step that builds something over time (it has dur) can be watched again */
          replayB = el('button', 'vc-btn vc-replay'); replayB.innerHTML = '\u21BB<span class="vc-word"> Replay</span>'; replayB.setAttribute('aria-label', 'Replay this step'); replayB.type = 'button'; replayB.hidden = true;   /* on a phone only the sign is shown */
          replayB.addEventListener('click', function () { stopPlay(); go(st[key], true); });
          node.appendChild(replayB);
          resetB = el('button', 'vc-btn', 'Reset'); resetB.type = 'button';
          resetB.addEventListener('click', function () {
            stopPlay(); if (st0) Object.keys(st0).forEach(function (k) { st[k] = st0[k]; });
            picks = {}; askFor = -1; if (curRun != null) st.run = curRun;   /* the answers are forgotten; the run stays */
            if (lists) { useRun(); askH = {}; wordsW = 0; segs.forEach(function (b, i) { b.hidden = i >= count; b.setAttribute('aria-label', 'Go to step ' + (i + 1) + ' of ' + count); }); }
            try { if (opts.reset) opts.reset(st, api); } catch (e) { report(id + ' reset: ' + e); }
            go(0, true);
          });
          node.appendChild(resetB); node.appendChild(pos);
          var keys = el('span', 'vc-keys'); keys.innerHTML = '<span>Keys</span><kbd>n</kbd><kbd>b</kbd><kbd>r</kbd>'; keys.title = 'Keyboard: n next, b back, r reset. The keys go to the simulator under the pointer, or to the one you used last.'; node.appendChild(keys);
          api.keys = function (act) { if (act === 'next') { stopPlay(); if (waitAt(st[key])) askNudge(); go(st[key] + 1); } else if (act === 'back') { stopPlay(); go(st[key] - 1); } else if (act === 'reset') resetB.click(); };
        }
        prev.addEventListener('click', function () { stopPlay(); go(st[key] - 1); }); next.addEventListener('click', function () { stopPlay(); go(st[key] + 1); });
        stepHides = function (d) { return d.at ? d.at.indexOf(st[key]) < 0 : d.from != null ? st[key] < d.from : false; };
        firstStep = function () {   /* see "first look" below */
          if (st[key] !== 0 || Object.keys(picks).length || !(list && list[0] && list[0].dur)) return;
          stepStart = performance.now(); S.stepT = 0; api.kick(list[0].dur + 0.5);
        };
        rec.key = key;
        rec.sync = function () {
          pos.textContent = list ? (st[key] + 1) + ' / ' + count : 'Step ' + (st[key] + 1) + ' of ' + count; prev.disabled = st[key] <= 0; next.disabled = st[key] >= count - 1;
          if (c.captions) { stepCap.hidden = false; stepCap.textContent = c.captions[st[key]] || ''; }
          if (list) {
            segs.forEach(function (b, i) { b.className = 'viz-seg' + (i < st[key] ? ' is-done' : i === st[key] ? ' is-on' : ''); });
            var sp = list[st[key]] || {}, html = '';
            try { html = typeof sp.say === 'function' ? sp.say(st, api) : (sp.say || ''); } catch (e) { report(id + ' say: ' + e); }
            if (asks(st[key]) && picks[st[key]] != null) html = whyOf(asks(st[key]), picks[st[key]]);   /* after the choice the narration gives the reason */
            if (html !== lastSay) { lastSay = html; say.innerHTML = html; if (VZ.onSay) VZ.onSay(say); }
            if (replayB) replayB.hidden = !sp.dur;
            var a = asks(st[key]), refit = html !== fitSay; fitSay = html;
            if (waitAt(st[key])) next.disabled = true;
            next.title = waitAt(st[key]) ? 'Choose an answer first' : '';
            if (mount.classList.contains('is-asking') !== !!a) mount.classList.toggle('is-asking', !!a);   /* on a phone the question stands under the picture */
            if (askFor !== st[key]) {   /* a new step: take the old choice away and build this step's, if it has one */
              askFor = st[key]; askEl.innerHTML = ''; askEl.hidden = !a; askUI = null; askMark = ''; refit = true;
              if (a) { askUI = askBuild(a, askEl); askUI.btns.forEach(function (b, j) { b.addEventListener('click', function () { pick(j); }); }); if (VZ.onSay) VZ.onSay(askEl); }
            }
            var mk = a ? st[key] + ':' + picks[st[key]] : '';
            if (mk !== askMark) { askMark = mk; askMarks(); refit = true; }
            if (a && picks[st[key]] != null && replayB) replayB.hidden = !a.dur;
            if (refit && (narrow || holdWords)) fitWords();
            var shown = false;   /* refit the bar only when a control appeared or left */
            ctrls.forEach(function (k) { var d = k.def; if (d && k.node && (d.from != null || d.at)) { var h = stepHides(d); if (!h && d.when) { try { h = !d.when(st, api); } catch (e) {} } if (k.node.hidden !== h) { k.node.hidden = h; shown = true; } } });
            if (shown) tidy();
          }
        };
        if (lists) segs.forEach(function (b, i) { b.hidden = i >= count; });
        rec.afterInit = function () { st0 = {}; Object.keys(st).forEach(function (k) { var v = st[k]; if (v === null || typeof v !== 'object') st0[k] = v; }); applySet(st[key]); };
        rec.sync(); api.goStep = go;
        if (list && maxCount === 1) mount.classList.add('one-step');   /* run by its own buttons: on a phone they stand where Next would */
        if (list && maxCount === 1) { next.hidden = prev.hidden = pos.hidden = rail.hidden = true; if (keys) keys.hidden = true; }   /* one step: narration and Reset only */
        rec.test = function () {
          for (var i = 0; i < count; i++) {
            go(i); var end = (list && list[i] && list[i].dur) || 0; [0, 0.2, 0.5, 1, 99].concat(end ? [0.12, 0.3, 0.45, 0.6, 0.72, 0.85, 0.95].map(function (f) { return f * end; }) : []).forEach(function (t) { S.stepT = t; paint(); }); S.stepT = 99;
            var qa = asks(i);   /* a step that waits is answered with every option in turn, the right one last, so the walk can go on */
            if (qa) (qa.options || []).map(function (_, j) { return j; }).filter(function (j) { return j !== qa.answer; }).concat([qa.answer]).forEach(function (j) {
              pick(j, true); [0, 0.2, 0.5, 1, 99].concat(qa.dur ? [0.3, 0.6, 0.85].map(function (f) { return f * qa.dur; }) : []).forEach(function (t) { S.stepT = t; paint(); }); S.stepT = 99;
            });
          }
          for (i = count - 1; i >= 0; i--) { go(i); S.stepT = 99; paint(); }
          if (resetB) { resetB.click(); paint(); }
        };
      } else { report(id + ': unknown control type ' + c.type); return; }
      if (c.title) node.title = c.title;
      /* when: function (st, stage) shows a control only while it returns true (a button that belongs to one run,
         or to the end of a run). Use it for what the step number cannot say; from and at are for steps. A control
         with both is shown only when both agree: at its steps, and while when returns true. */
      if (c.when) {
        var sync0 = rec.sync;
        rec.sync = function () {
          if (sync0) sync0();
          var hide = false; try { hide = !c.when(st, api); } catch (e) { report(id + ' when: ' + e); }
          if (!hide && stepHides && (c.from != null || c.at)) hide = stepHides(c);
          if (node.hidden !== hide) { node.hidden = hide; tidy(); }
        };
      }
      rec.node = node; ctrls.push(rec);
      if (c.row) { node._row = true; node.style.gridColumn = '1 / -1'; }
      (c.type === 'steps' ? navG : (c.type === 'slider' || c.type === 'text') ? gridG : optG).appendChild(node);
    }
    if (opts.animate) {
      playBtn = el('button', 'vc vc-btn vc-play', 'Pause'); playBtn.type = 'button'; playBtn.addEventListener('click', api.toggle);
      S.playing = !reduced; syncPlay();
    }
    (opts.controls || []).forEach(addControl);
    if (playBtn) optG.insertBefore(playBtn, optG.firstChild);   /* Pause leads the other run buttons (One step, Restart) */
    if (!navG.children.length && !optG.children.length && !gridG.children.length) bar.hidden = true;
    if (!navG.children.length) mount.classList.add('no-steps');   /* on a phone its main buttons stand where Next would */

    /* ---- pointer ---- */
    if (opts.onPointer) {
      if (opts.drag) canvas.style.touchAction = 'none';
      var pt = function (e) { var r = canvas.getBoundingClientRect(); return { x: (e.clientX - r.left) * (S.w / (r.width || 1)), y: (e.clientY - r.top) * (S.h / (r.height || 1)) }; };
      var fire = function (type, e) {
        var p = pt(e); S.pointer.x = p.x; S.pointer.y = p.y; S.pointer.inside = type !== 'leave'; if (type === 'down') S.pointer.down = true; if (type === 'up' || type === 'leave') S.pointer.down = false;
        try { opts.onPointer(type, p, S, st, api); } catch (err) { report(id + ' onPointer(' + type + '): ' + err); }
        ctrls.forEach(function (c) { if (c.sync) c.sync(); }); api.kick(0.4);
      };
      canvas.addEventListener('pointerdown', function (e) { if (opts.drag && canvas.setPointerCapture) { try { canvas.setPointerCapture(e.pointerId); } catch (x) {} } fire('down', e); });
      canvas.addEventListener('pointermove', function (e) { fire('move', e); });
      canvas.addEventListener('pointerup', function (e) { fire('up', e); });
      canvas.addEventListener('pointerleave', function (e) { fire('leave', e); });
    }

    /* ---- lifecycle ---- */
    /* resize on the next frame: changing the canvas inside the observer's own callback makes the browser report a "ResizeObserver loop" */
    if (window.ResizeObserver) new ResizeObserver(function () { requestAnimationFrame(function () { tidy(); if (size()) request(); }); }).observe(wrap);
    else window.addEventListener('resize', function () { if (size()) request(); });
    if (window.IntersectionObserver) new IntersectionObserver(function (en) { visible = en[en.length - 1].isIntersecting; if (visible) request(); }, { rootMargin: '120px' }).observe(wrap);
    /* First look: a first step that builds something over time (it has dur) is played once, when most of the board
       has come into view and nobody has used the simulator yet. Until then the board shows the finished picture. */
    if (window.IntersectionObserver && !reduced && !/[?&]selftest/.test(location.search)) {
      var look = new IntersectionObserver(function (en) {
        if (!en[en.length - 1].isIntersecting) return; look.disconnect();
        if (firstStep) { try { firstStep(); } catch (e) { report(id + ' first look: ' + e); } }
      }, { threshold: 0.6 });
      look.observe(canvas);
    }
    try { if (opts.init) opts.init(st, api); } catch (e) { report(id + ' init: ' + e); }
    ctrls.forEach(function (c) { if (c.afterInit) c.afterInit(); });
    ctrls.forEach(function (c) { if (c.sync) c.sync(); });
    tidy(); api.tidy = tidy;
    /* the words: their place and their height follow the width of the board, and the fonts once they have arrived */
    if (window.ResizeObserver) new ResizeObserver(function () { requestAnimationFrame(fitWords); }).observe(wrap);
    api.tidy = function () { tidy(); wordsW = 0; fitWords(); };
    fitWords();
    size(); request();

    /* Exercises every control, pointer path and a few seconds of animation so that a broken
       code path is reported by tools/check_pages.py instead of being found by a learner. */
    api._test = function (forceW) {
      try {
        if (forceW) size(forceW); else if (!S.w) size(720);
        paint();
        ctrls.forEach(function (c) { if (c.test) c.test(); });
        if (opts.onPointer) {
          var pts = [];
          for (var gy = 0.1; gy < 1; gy += 0.2) for (var gx = 0.05; gx < 1; gx += 0.1) pts.push({ x: gx * S.w, y: gy * S.h });
          pts.forEach(function (p, i) {
            S.pointer.x = p.x; S.pointer.y = p.y; S.pointer.inside = true;
            opts.onPointer('move', p, S, st, api); if (i % 7 === 0) { S.pointer.down = true; opts.onPointer('down', p, S, st, api); opts.onPointer('move', { x: p.x + 9, y: p.y + 6 }, S, st, api); S.pointer.down = false; opts.onPointer('up', p, S, st, api); }
            if (i % 5 === 0) paint();
          });
          opts.onPointer('leave', { x: -1, y: -1 }, S, st, api); S.pointer.inside = false; paint();
        }
        var was = S.playing; S.playing = true;
        for (var k = 0; k < 240; k++) { S.dt = 0.05; S.rdt = 0.05; S.t += 0.05; S.stepT += 0.05; if (opts.tick) opts.tick(S, st, api); if (k % 6 === 0) paint(); }
        S.playing = was;
        if (forceW) { S.w = 0; if (!size()) size(720); paint(); }
      } catch (e) { report(id + ' selftest: ' + (e && e.stack ? e.stack.split('\n').slice(0, 3).join(' | ') : e)); }
    };
    /* for tools/qa.html: paint now, or run one simulated animation frame, without waiting for the browser */
    api.paint = paint;
    api._step = function (dt) { S.dt = dt; S.rdt = dt; S.t += dt; if (opts.tick) opts.tick(S, st, api); paint(); };
    VZ.stages.push(api);
    return api;
  };

  /* Keys n, b and r drive one simulator: the one that holds the focus, else the one under the pointer, else the
     one the reader used last while part of it is still on screen. A key typed into a field is never taken. */
  var hoverStage = null, usedStage = null;
  function onScreen(s) { var r = s.mount.getBoundingClientRect(); return r.bottom > 0 && r.top < (window.innerHeight || 0) && r.width > 0; }
  document.addEventListener('keydown', function (e) {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    var t = e.target, tg = t && t.tagName; if (tg === 'INPUT' || tg === 'SELECT' || tg === 'TEXTAREA' || (t && t.isContentEditable)) return;
    /* the letter typed; on a keyboard layout without Latin letters, the position of the key */
    var kk = /^[a-z]$/i.test(e.key || '') ? e.key.toLowerCase() : (e.code || '').replace(/^Key/, '').toLowerCase();
    var act = kk === 'n' ? 'next' : kk === 'b' ? 'back' : kk === 'r' ? 'reset' : ''; if (!act) return;
    var m = t && t.closest ? t.closest('.viz-stage') : null, s = null;
    if (m) s = VZ.stages.filter(function (x) { return x.mount === m; })[0];
    if (!s || !s.keys) s = hoverStage && hoverStage.keys ? hoverStage : (usedStage && usedStage.keys && onScreen(usedStage) ? usedStage : null);
    if (!s) return;
    s.keys(act); e.preventDefault();
  });

  /* Repaint every board when the theme changes (the palette may differ) and once the web fonts have arrived
     (the first frames are drawn with the fallback font). */
  VZ.repaint = function () { VZ.readPalette(); VZ.stages.forEach(function (s) { try { s.tidy(); s.paint(); } catch (e) {} }); };
  if (window.MutationObserver) new MutationObserver(VZ.repaint).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(VZ.repaint, function () {});

  /* Drives every figure at eight widths from phone to the widest page setting (including the common layout breakpoints), with the text audit on.
     Text that leaves the board or is under 11 px is reported as a layout error (at most three per figure and width). */
  VZ.selfTest = function (widths) {
    VZ.audit = true; VZ.auditLog = []; VZ._audSeen = {};
    widths = widths || [338, 420, 578, 620, 640, 700, 900, 1152];
    VZ.stages.forEach(function (s) { (s.opts.testWidths || widths).forEach(function (w) { s._test(w); }); });
    VZ.audit = false;
    var count = {};
    VZ.auditLog.forEach(function (m) { var k = m.split(': "')[0]; count[k] = (count[k] || 0) + 1; if (count[k] <= 3) report('layout: ' + m); });
    return (window.__tbtErrors || []).slice();
  };
})();
