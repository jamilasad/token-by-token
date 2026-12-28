/* Recaps of Week 1: Python from zero.
   One entry for each idea of this week that another lesson links to. The id of a recap is the week id, a
   hyphen and the number of the idea in this week's `concepts` list in assets/js/curriculum.js:
     'w01-1'  values, names and types
     'w01-2'  lists, dicts and loops
     'w01-3'  functions and scope
     'w01-4'  classes and objects
     'w01-5'  reading error messages
   Entry: { week: 'w01', hash: section id in lessons/w01-python.html, short, title, points: [three html strings],
            caption, fig: function (figureElement) }. assets/js/recaps.js has five finished examples.
   A lesson that links to these ideas loads this file after recaps.js. */
window.RECAPS = window.RECAPS || {};
Object.assign(window.RECAPS, (function () {
  'use strict';
  var C = VZ.colors, W = [300, 380];

  /* pieces of code with their own colors: [[text, color], ...]. From x to the right, or centered on x with mid */
  function parts(ctx, list, x, y, size, mid, alpha) {
    if (mid) x -= VZ.sum(list.map(function (p) { return VZ.measure(ctx, p[0], { size: size, mono: true, weight: 700 }); })) / 2;
    list.forEach(function (p) { x += VZ.text(ctx, p[0], x, y, { size: size, mono: true, weight: 700, color: p[1] || C.ink, alpha: alpha }); });
  }
  /* a value: a dark plate with a green edge, or another color. (cx, cy) is its middle */
  function val(ctx, str, cx, cy, w, h, o) {
    o = o || {}; var col = o.col || C.green;
    VZ.rrect(ctx, cx - w / 2, cy - h / 2, w, h, 7, { fill: VZ.mix(C.bg, col, 0.17), stroke: o.hi || col, width: o.hi ? 2.5 : 1.5 });
    VZ.text(ctx, str, cx, cy + 0.5, { size: o.size || 13, mono: true, weight: 700, align: 'center' });
  }
  return {
    'w01-1': {
      week: 'w01', hash: 'values', short: 'Values and types', title: 'Values, names and types',
      points: [
        'Every value has a <b>type</b>: <code>int</code> (whole number), <code>float</code> (with a decimal point), <code>str</code> (text, in quotes) or <code>bool</code>.',
        '<code>a\u00a0=\u00a03</code> ties the <span class="k k-x">name</span> a to the <span class="k k-o">value</span> 3. Python works out the right side first.',
        'The type decides what <code>+</code> does. <code>"3"\u00a0+\u00a04</code> stops with a <span class="k k-e">TypeError</span>: Python does not guess.'
      ],
      caption: 'Choose a line and see what Python answers.',
      fig: function (el) {
        var L = [{ a: ['3', 'int'], b: ['4', 'int'], r: '7', t: 'an int', say: '+ adds two numbers' },
                 { a: ['"3"', 'str'], b: ['"4"', 'str'], r: '"34"', t: 'a str', say: '+ joins two texts' },
                 { a: ['"3"', 'str'], b: ['4', 'int'], r: 'TypeError', say: 'a text and a number do not fit' },
                 { a: ['3', 'int'], b: ['0.5', 'float'], r: '3.5', t: 'a float', say: 'both are numbers, so + adds' }];
        VZ.stage(el, { height: 190, testWidths: W, state: { k: 2 },
          controls: [{ type: 'seg', key: 'k', label: 'Line', options: [[0, '3 + 4'], [1, '"3" + "4"'], [2, '"3" + 4'], [3, '3 + 0.5']] }],
          draw: function (ctx, s, st) {
            var q = L[st.k], mid = s.w / 2, err = q.r === 'TypeError';
            [[q.a, mid - 70], [q.b, mid + 70]].forEach(function (p) {
              val(ctx, p[0][0], p[1], 30, 76, 34, { size: 17 });
              VZ.text(ctx, p[0][1], p[1], 62, { size: 13, mono: true, align: 'center', color: C.dim });
            });
            VZ.text(ctx, '+', mid, 30, { size: 22, mono: true, weight: 700, align: 'center', color: C.amber });
            VZ.arrow(ctx, mid, 50, mid, 90, { color: C.dim, width: 2 });
            val(ctx, q.r, mid, 112, err ? 130 : 90, 34, { size: 17, col: err ? C.rose : C.green });
            VZ.text(ctx, err ? 'Python stops' : q.t, mid, 143, { size: 13, mono: !err, align: 'center', color: err ? C.rose : C.dim });
            VZ.text(ctx, q.say, mid, 172, { size: 13, weight: 700, align: 'center' });
          } });
      }
    },

    'w01-2': {
      week: 'w01', hash: 'collections', short: 'Lists and loops', title: 'Lists, dictionaries, loops',
      points: [
        'A <b>list</b> finds a value by its position, from 0. A <b>dictionary</b> finds it by its key: <code>counts["river"]</code>.',
        'A <b>loop</b> runs its indented lines once for each item. Lines that are not indented run once.',
        '<code>b\u00a0=\u00a0a</code> gives one list a second name, not a copy. <code>b\u00a0=\u00a0a.copy()</code> makes a second list.'
      ],
      caption: 'Read the words one by one. get(w,\u00a00) gives the count so far, or 0 for a new word.',
      fig: function (el) {
        var WORDS = ['the', 'river', 'bank', 'by', 'the', 'river'], KEYS = ['the', 'river', 'bank', 'by'];
        VZ.stage(el, { height: 220, testWidths: W, state: { n: 5 },
          controls: [{ type: 'slider', key: 'n', label: 'Words read', min: 0, max: 6, step: 1, value: 5, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var n = st.n, cw = (s.w - 16) / 6, seen = WORDS.slice(0, n);
            WORDS.forEach(function (w, i) {
              var cx = 8 + (i + 0.5) * cw;
              val(ctx, w, cx, 18, cw - 4, 26, { size: 12, hi: i === n - 1 ? C.amber : null });
              VZ.text(ctx, String(i), cx, 40, { size: 11, mono: true, align: 'center', color: C.dim });
            });
            VZ.listing(ctx, { x: 12, y: 53, w: s.w - 24 }, ['counts = {}', 'for w in words:', '    counts[w] = counts.get(w, 0) + 1'], { pc: n ? 2 : 0, rowH: 22, size: 11 });
            parts(ctx, n ? [['w', C.blue], [' is ', C.dim], ['"' + WORDS[n - 1] + '"', C.green]] : [['the loop has not begun', C.dim]], s.w / 2, 142, 12.5, true);
            VZ.text(ctx, 'counts', 8, 158, { size: 12, mono: true, weight: 700, color: C.blue });
            var any = false, bw = (s.w - 24) / 2;
            KEYS.forEach(function (k, i) {
              var c = seen.filter(function (w) { return w === k; }).length; if (!c) return; any = true;
              val(ctx, "'" + k + "': " + c, 8 + bw / 2 + (i % 2) * (bw + 8), 177 + Math.floor(i / 2) * 22, bw, 20, { size: 12, hi: k === WORDS[n - 1] ? C.amber : null });
            });
            if (!any) VZ.text(ctx, 'empty', 8, 177, { size: 12, color: C.dim });
          } });
      }
    },

    'w01-3': {
      week: 'w01', hash: 'functions', short: 'Functions', title: 'Functions and scope',
      points: [
        'A <b>function</b> takes its inputs, called <b>arguments</b>, into <b>parameters</b>. <code>return</code> ends it and hands a value back.',
        'Each call gets its own <b>frame</b> of names. These local names are gone when the function returns.',
        'Python looks for a name in the frame that runs, then among the global names. It does not look in the caller’s frame.'
      ],
      caption: 'Move through one call of greet("ada"), and watch the frames come and go.',
      fig: function (el) {
        var CODE = [['message = greet("ada")'],
                    ['def greet(name):', '    text = greeting + " " + name'],
                    ['def shout(text):', '    loud = text.upper()', '    return loud'],
                    ['message = greet("ada")']];
        var SAY = ['before the call', 'inside greet', 'inside shout', 'after the call'];
        VZ.stage(el, { height: 216, testWidths: W, state: { m: 3 },
          controls: [{ type: 'slider', key: 'm', label: 'Moment', min: 1, max: 4, step: 1, value: 3, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var k = st.m - 1, code = CODE[k];
            VZ.rrect(ctx, 8, 4, s.w - 16, 56, 8, { fill: C.panel });
            code.forEach(function (l, i) {
              var y = 32 + (i - (code.length - 1) / 2) * 17, now = i === code.length - 1;
              if (now) VZ.rrect(ctx, 12, y - 8, s.w - 24, 16, 4, { fill: VZ.alpha(C.amber, 0.22), stroke: C.amber, width: 1.2 });
              VZ.text(ctx, l, 20, y + 0.5, { size: 11.5, mono: true, weight: now ? 700 : 500 });
            });
            function frame(y, title, names, top, waits) {
              VZ.rrect(ctx, 8, y, s.w - 16, 44, 8, { fill: C.bg, stroke: top ? C.amber : C.axis, width: top ? 2 : 1.2 });
              VZ.text(ctx, title, 16, y + 12, { size: 11.5, weight: 700, color: top ? C.amber : C.dim });
              if (waits) VZ.text(ctx, 'waits', s.w - 16, y + 12, { size: 11.5, color: C.dim, align: 'right' });
              var list = [];
              names.forEach(function (p, i) { if (i) list.push(['   ', C.ink]); list.push([p[0], C.blue], [' = ', C.dim], [p[1], C.green]); });
              parts(ctx, list, 16, y + 30, 11);
            }
            function gone(y, title) {
              VZ.rrect(ctx, 8, y, s.w - 16, 44, 8, { stroke: C.axis, width: 1.2, dash: [4, 4] });
              VZ.text(ctx, title, s.w / 2, y + 22, { size: 11.5, align: 'center', color: C.dim });
            }
            var g = [['greeting', '"hello"']]; if (k === 3) g.push(['message', '"HELLO ADA"']);
            frame(166, 'global names', g, k === 0 || k === 3);
            if (k === 1 || k === 2) frame(118, 'frame of greet', [['name', '"ada"'], ['text', '"hello ada"']], k === 1, k === 2);
            else gone(118, k ? 'the frame of greet is gone' : 'no call yet');
            if (k === 2) frame(70, 'frame of shout', [['text', '"hello ada"'], ['loud', '"HELLO ADA"']], true);
            else if (k === 3) gone(70, 'the frame of shout is gone');
            else VZ.text(ctx, SAY[k], s.w / 2, 92, { size: 12.5, align: 'center', weight: 700 });
          } });
      }
    },

    'w01-4': {
      week: 'w01', hash: 'classes', short: 'Classes, objects', title: 'Classes and objects',
      points: [
        'A <b>class</b> describes a kind of object. <code>__init__</code> runs by itself when an object is made: <code>vocab\u00a0=\u00a0Vocabulary()</code>.',
        '<code>self</code> is the object itself. Data such as <code>self.word_to_id</code> is an <b>attribute</b>: it stays on the object.',
        'A <b>method</b> is a function of a class. <code>vocab.add("the")</code> works on the data of <code>vocab</code>.'
      ],
      caption: 'Add the words. The fourth call adds "the" a second time.',
      fig: function (el) {
        var CALLS = ['the', 'river', 'bank', 'the'];
        VZ.stage(el, { height: 204, testWidths: W, state: { n: 3 },
          controls: [{ type: 'slider', key: 'n', label: 'Calls of add', min: 0, max: 4, step: 1, value: 3, fmt: function (v) { return String(v); } }],
          draw: function (ctx, s, st) {
            var n = st.n, list = [], w = n ? CALLS[n - 1] : '';
            CALLS.slice(0, n).forEach(function (x) { if (list.indexOf(x) < 0) list.push(x); });
            var id = list.indexOf(w);
            VZ.rrect(ctx, 8, 4, s.w - 16, 26, 6, { fill: VZ.alpha(C.amber, 0.18), stroke: C.amber, width: 1.3 });
            parts(ctx, n ? [['vocab.add("' + w + '")', C.ink], [' returns ', C.dim], [String(id), C.green]] : [['vocab = Vocabulary()', C.ink]], s.w / 2, 17.5, 12.5, true);
            VZ.rrect(ctx, 8, 38, s.w - 16, 140, 9, { fill: C.panel });
            parts(ctx, [['vocab', C.blue], [': one object', C.dim]], 18, 54, 12);
            var cw = (s.w - 16 - 30) / 2;
            [['word_to_id', 18], ['id_to_word', 28 + cw]].forEach(function (c, side) {
              VZ.text(ctx, c[0], c[1], 76, { size: 12, mono: true, weight: 700, color: C.blue });
              VZ.text(ctx, side ? 'id to word' : 'word to id', c[1], 92, { size: 11, color: C.dim });
              list.forEach(function (x, i) {
                val(ctx, side ? i + ': "' + x + '"' : '"' + x + '": ' + i, c[1] + cw / 2, 114 + i * 24, cw, 21, { size: 12, hi: x === w ? C.amber : null });
              });
              if (!list.length) VZ.text(ctx, side ? '[]' : '{}', c[1], 114, { size: 14, mono: true, weight: 700, color: C.green });
            });
            VZ.text(ctx, !n ? '__init__ made both empty' : n === 4 ? '"the" is known: nothing is added' : 'a new word: both halves are filled', s.w / 2, 193, { size: 12.5, align: 'center', weight: 700 });
          } });
      }
    }
  };
})());
