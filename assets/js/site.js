/* Token by Token: page shell. Builds the header, the lesson sidebar and week plan, notebook
   cards, "go deeper" links, previous / next, quizzes, progress (kept in this browser only),
   code highlighting and math typesetting. All content comes from curriculum.js. */
(function () {
  'use strict';
  var CO = window.COURSE, TBT = window.TBT = {}, body = document.body, page = body.dataset.page || 'doc';
  var base = body.dataset.base != null ? body.dataset.base : (/\/lessons\/[^/]*$/.test(location.pathname) ? '../' : '');
  var selftest = /[?&]selftest/.test(location.search);
  TBT.base = base;
  var SITE = (CO && CO.site) || {};
  /* Address that opens a built notebook in Google Colab; empty until curriculum.js names the public repository. */
  TBT.colab = function (id, kind) {
    if (!SITE.repo) return '';
    var sub = (SITE.path || '').replace(/^\/+|\/+$/g, '');
    return 'https://colab.research.google.com/github/' + SITE.repo + '/blob/' + (SITE.branch || 'main') + '/' + (sub ? sub + '/' : '') + 'notebooks/' + id + '/' + kind + '.ipynb';
  };
  function report(m) { (window.__tbtErrors = window.__tbtErrors || []).push(String(m)); }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function h(tag, attrs, html) {
    var e = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { if (attrs[k] == null || attrs[k] === false) return; if (k === 'class') e.className = attrs[k]; else e.setAttribute(k, attrs[k] === true ? '' : attrs[k]); });
    if (html != null) e.innerHTML = html; return e;
  }
  TBT.esc = esc; TBT.h = h;

  /* ---------------------------------------------------------------- storage */
  function read(key, fallback) { try { var v = localStorage.getItem(key); return v == null ? fallback : JSON.parse(v); } catch (e) { return fallback; } }
  function write(key, val) { try { localStorage.setItem(key, JSON.stringify(val)); } catch (e) {} }
  var TASKS = ['read', 'lesson', 'practice', 'check'];
  var progress = read('tbt.progress.v1', {});
  TBT.progress = {
    get: function (id) { return progress[id] || {}; },
    set: function (id, key, val) { (progress[id] = progress[id] || {})[key] = val; write('tbt.progress.v1', progress); document.dispatchEvent(new CustomEvent('tbt:progress')); },
    done: function (id) { var p = progress[id] || {}; return TASKS.every(function (t) { return !!p[t]; }); },
    started: function (id) { var p = progress[id] || {}; return TASKS.some(function (t) { return !!p[t]; }); }
  };
  TBT.path = function () { var p = read('tbt.path', 'both'); return p === 'research' || p === 'industry' ? p : 'both'; };
  TBT.setPath = function (p) { write('tbt.path', p); document.dispatchEvent(new CustomEvent('tbt:path')); };
  function onPath(w) { var p = TBT.path(); return !(p === 'research' && w.track === 'industry') && !(p === 'industry' && w.track === 'research'); }
  TBT.active = function () { return CO.weeks.filter(onPath); };
  function lessonHref(w) { return base + 'lessons/' + w.slug + '.html'; }
  TBT.lessonHref = lessonHref;
  function numLabel(w) { return (w.track === 'research' ? 'R' : w.track === 'industry' ? 'I' : '') + w.n; }

  /* ----------------------------------------------------------------- header */
  function buildHeader() {
    var skip = h('a', { class: 'skip', href: '#main' }, 'Skip to content');
    var head = h('header', { class: 'site-head' });
    var here = location.pathname.split('/').pop() || 'index.html';
    function nav(href, label) { return '<a href="' + base + href + '"' + (here === href.split('#')[0] && href.indexOf('#') < 0 ? ' aria-current="page"' : '') + '>' + label + '</a>'; }
    head.innerHTML =
      (page === 'lesson' ? '<button class="head-btn menu-btn" type="button" aria-controls="sidebar" aria-expanded="false">Weeks</button>' : '') +
      '<a class="brand" href="' + base + 'index.html"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>Token by Token</a>' + (SITE.stage ? '<span class="tag stage">' + esc(SITE.stage) + '</span>' : '') +
      '<nav class="site-nav" aria-label="Site">' + nav('index.html#roadmap', 'Roadmap') + nav('setup.html', 'Setup') + nav('sources.html', 'Sources') + nav('glossary.html', 'Glossary') + '</nav>' +
      '<button class="head-btn theme-btn" type="button"></button>';
    body.insertBefore(head, body.firstChild); body.insertBefore(skip, head);
    var tb = head.querySelector('.theme-btn'), order = ['system', 'light', 'dark'];
    function label() { var p = document.documentElement.dataset.themePref || 'system'; tb.textContent = p === 'system' ? 'Auto' : p === 'light' ? 'Light' : 'Dark'; tb.setAttribute('aria-label', 'Color theme: ' + p + '. Activate to change.'); }
    tb.addEventListener('click', function () {
      var p = order[(order.indexOf(document.documentElement.dataset.themePref || 'system') + 1) % 3];
      try { localStorage.setItem('tbt.theme', p); } catch (e) {}
      var dark = p === 'dark' || (p === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches);
      document.documentElement.dataset.theme = dark ? 'dark' : 'light'; document.documentElement.dataset.themePref = p; label();
    });
    label();
    var foot = h('footer', { class: 'site-foot' }, '<div class="wrap"><span>Token by Token' + (SITE.stage ? ' (' + esc(SITE.stage) + ')' : '') + '. Original lessons, figures and notebooks; companion sources are credited on the <a href="' + base + 'sources.html">Sources</a> page. <a href="' + base + 'LICENSE.md">License</a>' + (SITE.repo ? ' · <a href="https://github.com/' + esc(SITE.repo) + '/issues" rel="noopener">Report a problem</a>' : '') + '</span><span>Progress is stored only in this browser.</span></div>');
    body.appendChild(foot);
  }

  /* ----------------------------------------------------------- highlighting */
  var PY = /(#[^\n]*)|((?:[rbfuRBFU]{1,2})?(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))|(\b(?:0x[\da-fA-F_]+|\d[\d_]*\.?[\d_]*(?:[eE][+-]?\d+)?)\b)|(\b(?:def|class|return|if|elif|else|for|while|in|not|and|or|import|from|as|with|try|except|finally|raise|assert|lambda|yield|pass|break|continue|None|True|False|is|global|nonlocal|del|async|await)\b)|(\b(?:print|len|range|sum|min|max|abs|int|float|str|bool|list|dict|set|tuple|zip|enumerate|sorted|reversed|open|isinstance|super|type|map|filter|any|all|round|iter|next|getattr|setattr|hasattr|self)\b)|(@[\w.]+)/g;
  TBT.highlight = function (code, lang) {
    if (lang && !/^(py|python)$/.test(lang)) return esc(code);
    var out = '', last = 0, m, after = false; PY.lastIndex = 0;
    function plain(s) { if (after) { var mm = /^(\s+)([A-Za-z_]\w*)/.exec(s); if (mm) return mm[1] + '<span class="tk-f">' + esc(mm[2]) + '</span>' + esc(s.slice(mm[0].length)); } return esc(s); }
    while ((m = PY.exec(code))) {
      out += plain(code.slice(last, m.index)); after = false;
      var cls = m[1] ? 'c' : m[2] ? 's' : m[3] ? 'n' : m[4] ? 'k' : m[5] ? 'b' : 'd';
      if (m[4] && (m[4] === 'def' || m[4] === 'class')) after = true;
      out += '<span class="tk-' + cls + '">' + esc(m[0]) + '</span>'; last = m.index + m[0].length;
    }
    return out + plain(code.slice(last));
  };
  TBT.highlightAll = function (root) {
    Array.prototype.forEach.call((root || document).querySelectorAll('pre > code'), function (c) {
      if (c.dataset.hl) return; c.dataset.hl = '1';
      var lang = (c.className.match(/language-(\w+)/) || [])[1] || 'python';
      c.innerHTML = TBT.highlight(c.textContent, lang);
      var pre = c.parentNode, b = h('button', { class: 'copy-btn', type: 'button' }, 'Copy');
      b.addEventListener('click', function () { var t = c.textContent; if (navigator.clipboard) navigator.clipboard.writeText(t).then(function () { b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1400); }, function () {}); });
      pre.appendChild(b); pre.setAttribute('tabindex', '0');
    });
  };

  /* ------------------------------------------------------------------- math */
  var KATEX = base + 'assets/vendor/katex/', mathLoading = null;   // KaTeX 0.16.11, bundled so formulas work offline
  TBT.mathState = 'none';
  function loadScript(src) { return new Promise(function (res, rej) { var s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = function () { rej(new Error('offline')); }; document.head.appendChild(s); }); }
  /* Typesets \( \) and \[ \] (and $ $ when dollars is true, for notebooks) with the bundled KaTeX. If its files are missing, the TeX stays readable as written. */
  var mathJobs = [];
  TBT.math = function (root, dollars) { var job = typeset(root, dollars); mathJobs.push(job); return job; };
  function typeset(root, dollars) {
    root = root || document.body;
    if (!/\\\(|\\\[|\$/.test(root.textContent)) return Promise.resolve();
    if (!mathLoading) {
      var css = h('link', { rel: 'stylesheet', href: KATEX + 'katex.min.css' }); document.head.appendChild(css);
      mathLoading = loadScript(KATEX + 'katex.min.js').then(function () { return loadScript(KATEX + 'contrib/auto-render.min.js'); });
    }
    return mathLoading.then(function () {
      var d = [{ left: '$$', right: '$$', display: true }, { left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }];
      if (dollars) d.push({ left: '$', right: '$', display: false });
      window.renderMathInElement(root, { delimiters: d, throwOnError: false, trust: true, strict: false, macros: { '\\kx': '\\htmlClass{m-x}{#1}', '\\kw': '\\htmlClass{m-w}{#1}', '\\kb': '\\htmlClass{m-b}{#1}', '\\ko': '\\htmlClass{m-o}{#1}', '\\ke': '\\htmlClass{m-e}{#1}', '\\kt': '\\htmlClass{m-t}{#1}' }, ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option', 'canvas'] });
      TBT.mathState = 'ok';
      Array.prototype.forEach.call(root.querySelectorAll('.katex-error'), function (e) { report('TeX error: ' + (e.getAttribute('title') || '') + ' in "' + e.textContent.slice(0, 80) + '"'); });
    }, function () { TBT.mathState = 'offline'; });
  };

  /* ------------------------------------------------------------------- quiz */
  /* TBT.quiz('#quiz', [{ q: 'html', options: ['html', ...], answer: 0, why: 'html' }, ...]) */
  TBT.quiz = function (target, qs) {
    var root = typeof target === 'string' ? document.querySelector(target) : target;
    if (!root) { report('quiz: target not found ' + target); return; }
    var id = body.dataset.id || location.pathname, answered = 0, right = 0;
    root.classList.add('quiz'); root.innerHTML = '';
    var score = h('p', { class: 'quiz-score', 'aria-live': 'polite', hidden: true });
    qs.forEach(function (Q, qi) {
      if (!Q || !Q.q || !Array.isArray(Q.options) || Q.options.length < 2 || !(Q.answer >= 0 && Q.answer < Q.options.length) || !Q.why) report('quiz: question ' + (qi + 1) + ' is malformed');
      var fs = h('fieldset'), name = 'q' + qi + '-' + Math.random().toString(36).slice(2, 7);
      fs.appendChild(h('legend', null, '<span class="qn">' + (qi + 1) + '.</span>' + Q.q));
      var opts = h('div', { class: 'opts' });
      (Q.options || []).forEach(function (o, oi) { opts.appendChild(h('label', { class: 'opt' }, '<input type="radio" name="' + name + '" value="' + oi + '"><span>' + o + '</span><span class="mark" aria-hidden="true"></span>')); });
      var foot = h('div', { class: 'qfoot' }), btn = h('button', { class: 'btn', type: 'button' }, 'Check answer'), why = h('p', { class: 'why', 'aria-live': 'polite' });
      foot.appendChild(btn); foot.appendChild(why); fs.appendChild(opts); fs.appendChild(foot); root.appendChild(fs);
      var done = false;
      btn.addEventListener('click', function () {
        var pick = fs.querySelector('input:checked'); if (!pick) { why.textContent = 'Choose an answer first.'; return; }
        var labels = opts.querySelectorAll('.opt'), ok = +pick.value === Q.answer;
        Array.prototype.forEach.call(labels, function (l, i) { l.classList.remove('is-right', 'is-wrong'); l.querySelector('.mark').textContent = ''; if (i === Q.answer) { l.classList.add('is-right'); l.querySelector('.mark').textContent = 'Correct answer'; } else if (i === +pick.value) { l.classList.add('is-wrong'); l.querySelector('.mark').textContent = 'Your answer'; } });
        why.innerHTML = '<strong>' + (ok ? 'Right. ' : 'Not quite. ') + '</strong>' + Q.why; TBT.math(why);
        if (!done) { done = true; answered++; if (ok) right++; }
        if (answered === qs.length) {
          score.hidden = false; score.textContent = 'Checkpoint: ' + right + ' of ' + qs.length + ' on the first try. ' + (right >= Math.ceil(qs.length * 0.8) ? 'You are ready for the next week.' : 'Reread the sections behind the ones you missed, then try the practice notebook.');
          TBT.progress.set(id, 'quiz', right + '/' + qs.length); TBT.progress.set(id, 'check', true);
        }
      });
    });
    root.appendChild(score);
    TBT.math(root);
    if (selftest) {   /* explanations are normally typeset on click; in self-test typeset them all so TeX errors are caught */
      var probe = h('div', { hidden: true }, qs.map(function (Q) { return '<p>' + (Q.why || '') + '</p>'; }).join(''));
      root.appendChild(probe); TBT.math(probe);
    }
  };

  /* -------------------------------------------------------- check yourself */
  /* One question right after a section, answered with one click: TBT.check('#c1', { q, options, answer, why }) */
  var checkN = 0;
  TBT.check = function (target, Q) {
    var root = typeof target === 'string' ? document.querySelector(target) : target;
    if (!root) { report('check: target not found ' + target); return; }
    if (!Q || !Q.q || !Array.isArray(Q.options) || !(Q.answer >= 0 && Q.answer < Q.options.length) || !Q.why) report('check: question is malformed (' + target + ')');
    checkN++; root.classList.add('check'); root.innerHTML = '';
    root.appendChild(h('p', { class: 'check-h' }, 'Check yourself <span>' + checkN + '</span>'));
    root.appendChild(h('p', { class: 'check-q' }, Q.q));
    var opts = h('div', { class: 'check-opts' }), why = h('p', { class: 'check-why', 'aria-live': 'polite', hidden: true });
    (Q.options || []).forEach(function (o, i) {
      var b = h('button', { type: 'button', class: 'check-opt' }, o);
      b.addEventListener('click', function () {
        Array.prototype.forEach.call(opts.children, function (x, j) { x.classList.remove('is-right', 'is-wrong'); if (j === Q.answer) x.classList.add('is-right'); });
        if (i !== Q.answer) b.classList.add('is-wrong');
        why.hidden = false; why.innerHTML = '<strong>' + (i === Q.answer ? 'Yes. ' : 'Not quite. ') + '</strong>' + Q.why; TBT.math(why);
      });
      opts.appendChild(b);
    });
    root.appendChild(opts); root.appendChild(why); TBT.math(root);
    if (selftest) { var probe = h('div', { hidden: true }, '<p>' + (Q.why || '') + '</p>'); root.appendChild(probe); TBT.math(probe); }
  };

  /* ------------------------------------------------------------ recap panel */
  /* Quick recaps of earlier weeks open beside the lesson, so the reader keeps their place.
     Content comes from assets/js/recaps.js (window.RECAPS). Any link with data-recap="id" opens one;
     TBT.prereqs('#prereq', ['id', ...]) draws the "before you start" flow of recap buttons. */
  var recapPanel = null, recapNodes = {}, recapBack = null;
  TBT.recapIds = [];
  function buildRecapPanel() {
    recapPanel = h('aside', { class: 'recap-panel', id: 'recap-panel', 'aria-label': 'Quick recap', hidden: true });
    recapPanel.innerHTML = '<div class="recap-head"><span class="recap-kind">Quick recap</span><button class="head-btn recap-close" type="button">Close</button></div><div class="recap-body"></div>';
    document.body.appendChild(recapPanel);
    recapPanel.querySelector('.recap-close').addEventListener('click', TBT.recapClose);
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && recapPanel && !recapPanel.hidden) TBT.recapClose(); });
  }
  TBT.recap = function (id) {
    var R = (window.RECAPS || {})[id]; if (!R) { report('recap: unknown id ' + id); return; }
    if (!recapPanel) buildRecapPanel();
    var w = CO.byId[R.week], bodyEl = recapPanel.querySelector('.recap-body');
    if (!recapNodes[id]) {
      var n = h('div', { class: 'recap-card' });
      n.innerHTML = '<p class="recap-from">' + (w ? CO.label(w) + ' · ' + esc(w.short) : '') + '</p><h2 tabindex="-1">' + esc(R.title) + '</h2>' +
        '<ul class="recap-points">' + (R.points || []).map(function (x) { return '<li>' + x + '</li>'; }).join('') + '</ul>' +
        (R.fig ? '<figure class="viz mini" id="recap-fig-' + id + '"><div class="viz-stage"></div><figcaption>' + (R.caption || '') + '</figcaption></figure>' : '') +
        (w ? '<p><a class="btn" href="' + lessonHref(w) + (R.hash ? '#' + R.hash : '') + '">Open this part of ' + CO.label(w).toLowerCase() + '</a></p>' : '');
      recapNodes[id] = n; bodyEl.appendChild(n);
      recapPanel.hidden = false;   /* the figure needs a size before it is drawn */
      if (R.fig && window.VZ) { try { R.fig(n.querySelector('figure')); } catch (e) { report('recap ' + id + ': ' + e); } }
      TBT.math(n);
    }
    Object.keys(recapNodes).forEach(function (k) { recapNodes[k].hidden = k !== id; });
    if (recapPanel.hidden || !document.body.classList.contains('recap-open')) recapBack = document.activeElement;
    recapPanel.hidden = false; document.body.classList.add('recap-open');
    var hd = recapNodes[id].querySelector('h2'); if (hd && !selftest) hd.focus({ preventScroll: true });
    window.dispatchEvent(new Event('resize'));
  };
  TBT.recapClose = function () {
    if (!recapPanel) return; recapPanel.hidden = true; document.body.classList.remove('recap-open');
    if (recapBack && recapBack.focus) recapBack.focus({ preventScroll: true }); window.dispatchEvent(new Event('resize'));
  };
  TBT.prereqs = function (target, ids) {
    var root = typeof target === 'string' ? document.querySelector(target) : target; if (!root) { report('prereqs: target not found ' + target); return; }
    root.classList.add('prereq'); root.innerHTML = '';
    ids.forEach(function (id) {
      var R = (window.RECAPS || {})[id]; if (!R) { report('prereqs: unknown recap ' + id); return; }
      var w = CO.byId[R.week]; TBT.recapIds.push(id);
      var li = h('li'), b = h('button', { type: 'button', class: 'prereq-node' }, '<small>' + (w ? CO.label(w) : '') + '</small><strong>' + esc(R.short || R.title) + '</strong>');
      b.addEventListener('click', function () { TBT.recap(id); }); li.appendChild(b); root.appendChild(li);
    });
  };
  document.addEventListener('click', function (e) {
    var a = e.target && e.target.closest ? e.target.closest('a[data-recap]') : null;
    if (a && (window.RECAPS || {})[a.dataset.recap]) { e.preventDefault(); TBT.recap(a.dataset.recap); }
  });
  if (window.VZ) window.VZ.onSay = function (node) { TBT.math(node); };

  /* ----------------------------------------------------------------- lesson */
  function buildLesson() {
    var id = body.dataset.id, w = CO.byId[id], main = document.getElementById('main'), art = main && main.querySelector('article.lesson');
    if (!w || !art) { report('lesson: unknown id "' + id + '" or missing article.lesson'); return; }
    var phase = CO.phaseById[w.phase];
    /* shell */
    var shell = h('div', { class: 'shell' }), side = h('aside', { class: 'sidebar', id: 'sidebar', 'aria-label': 'All weeks' }), col = h('div', { class: 'lesson-col' });
    body.insertBefore(shell, main); shell.appendChild(side); shell.appendChild(col); col.appendChild(main);
    function fillSide() {
      side.innerHTML = '';
      CO.phases.forEach(function (p) {
        var ws = CO.weeks.filter(function (x) { return x.phase === p.id; }); if (!ws.some(onPath)) return;
        var nDone = ws.filter(function (x) { return TBT.progress.done(x.id); }).length;
        var d = h('details', p.id === w.phase ? { open: true } : null);
        d.appendChild(h('summary', null, '<span class="num">' + p.n + '</span><span>' + esc(p.title) + '</span><span class="count">' + nDone + '/' + ws.length + '</span>'));
        var ol = h('ol');
        ws.forEach(function (x) { ol.appendChild(h('li', { class: TBT.progress.done(x.id) ? 'done' : null }, '<a href="' + lessonHref(x) + '"' + (x.id === id ? ' aria-current="page"' : '') + '><span class="n">' + numLabel(x) + '</span><span>' + esc(x.short) + '</span></a>')); });
        d.appendChild(ol); side.appendChild(d);
      });
    }
    fillSide(); document.addEventListener('tbt:progress', fillSide);
    var mb = document.querySelector('.menu-btn');
    if (mb) {
      var close = function () { side.classList.remove('is-open'); mb.setAttribute('aria-expanded', 'false'); };
      mb.addEventListener('click', function () { var open = side.classList.toggle('is-open'); mb.setAttribute('aria-expanded', open ? 'true' : 'false'); if (open) { var cur = side.querySelector('[aria-current]'); if (cur) cur.focus(); } });
      document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && side.classList.contains('is-open')) { close(); mb.focus(); } });
      document.addEventListener('click', function (e) { if (side.classList.contains('is-open') && !side.contains(e.target) && e.target !== mb) close(); });
    }
    /* head: eyebrow and week plan */
    var head = art.querySelector('.lesson-head'), h1 = head && head.querySelector('h1');
    if (!head || !h1) { report('lesson: missing header.lesson-head with an h1'); return; }
    var tag = w.track === 'research' ? '<span class="tag research">Research path</span>' : w.track === 'industry' ? '<span class="tag industry">Industry path</span>' : w.track === 'capstone' ? '<span class="tag capstone">Capstone</span>' : '';
    head.insertBefore(h('p', { class: 'eyebrow' }, '<span>' + CO.label(w) + ' of 52</span><span aria-hidden="true">·</span><span>Phase ' + phase.n + ': ' + esc(phase.title) + '</span>' + tag), h1);
    var nbv = function (kind) { return base + 'viewer.html?nb=' + id + '/' + kind; };
    var plan = h('div', { class: 'plan' });
    var items = [
      ['read', 'Read and play', 'This page and every figure on it. About 2 to 3 hours.', '#' + ((art.querySelector('section[id]') || {}).id || 'main')],
      ['lesson', 'Lesson notebook', 'Run each cell and predict the output first. About 2 to 3 hours.', nbv('lesson')],
      ['practice', 'Practice notebook', 'Exercises with checks, hints and solutions. About 3 hours.', nbv('practice')],
      ['check', 'Checkpoint', 'Five questions at the end of this page. About 20 minutes.', '#checkpoint']
    ];
    plan.innerHTML = '<div class="plan-head">This week’s plan <span>about ' + w.hours + ' hours, in any order that suits you</span></div><ol>' + items.map(function (it) {
      return '<li><input type="checkbox" id="task-' + it[0] + '" data-task="' + it[0] + '"><label for="task-' + it[0] + '"><a href="' + it[3] + '">' + it[1] + '</a><small>' + it[2] + '</small></label></li>';
    }).join('') + '</ol>';
    head.appendChild(plan);
    function syncPlan() { var p = TBT.progress.get(id); Array.prototype.forEach.call(plan.querySelectorAll('input'), function (c) { c.checked = !!p[c.dataset.task]; }); }
    plan.addEventListener('change', function (e) { if (e.target.dataset.task) TBT.progress.set(id, e.target.dataset.task, e.target.checked); });
    syncPlan(); document.addEventListener('tbt:progress', syncPlan);

    /* notebooks */
    var nb = h('section', { id: 'notebooks' });
    nb.innerHTML = '<h2>Notebooks for this week</h2><p>Read them here, ' + (SITE.repo ? 'run them in Colab with one click, ' : '') + 'or download the <code>.ipynb</code> files and run them in Jupyter (see <a href="' + base + 'setup.html">Setup</a>). Every notebook runs on a laptop CPU in about a minute.</p>' +
      '<div class="nb-cards">' + [
        ['lesson', 'Lesson notebook', 'The ideas on this page rebuilt in code, one small step per cell, with the outputs shown.'],
        ['practice', 'Practice notebook', 'Your turn. Each exercise has a check cell that tells you whether your code is right, and a hint if you are stuck.'],
        ['solutions', 'Solutions', 'Worked solutions with outputs. Open only after a real attempt: the struggle is where the learning happens.']
      ].map(function (k) { return '<div class="nb-card"><h3>' + k[1] + '</h3><p>' + k[2] + '</p><div class="row">' + (TBT.colab(id, k[0]) ? '<a href="' + TBT.colab(id, k[0]) + '" rel="noopener">Open in Colab</a>' : '') + '<a href="' + nbv(k[0]) + '">Read in the browser</a><a href="' + base + 'notebooks/' + id + '/' + k[0] + '.ipynb" download>Download .ipynb</a></div></div>'; }).join('') + '</div>';
    var check = art.querySelector('#checkpoint');
    if (check) art.insertBefore(nb, check); else { art.appendChild(nb); report('lesson: missing section#checkpoint'); }

    /* go deeper */
    if (w.res && w.res.length) {
      var dp = h('section', { id: 'deeper' });
      dp.innerHTML = '<h2>Go deeper</h2><p>This lesson stands on its own. These are the companion sources that cover the same ground in another voice, and the original papers.</p><ul class="deeper">' + w.res.map(function (k) {
        var r = CO.res[k]; if (!r) { report('curriculum: unknown resource ' + k); return ''; }
        return '<li><span class="kind">' + esc(r[3]) + '</span><span><a href="' + r[2] + '" rel="noopener">' + esc(r[0]) + '</a> <span class="by">' + esc(r[1]) + '</span></span></li>';
      }).join('') + '</ul>';
      art.appendChild(dp);
    }
    /* previous / next along the chosen path */
    var act = TBT.active(), i = act.indexOf(w), pv = i > 0 ? act[i - 1] : null, nx = i >= 0 && i < act.length - 1 ? act[i + 1] : null;
    if (i < 0) { var all = CO.weeks, j = all.indexOf(w); pv = all[j - 1] || null; nx = all[j + 1] || null; }
    var pager = h('nav', { class: 'pager', 'aria-label': 'Previous and next week' });
    pager.innerHTML = (pv ? '<a class="prev" href="' + lessonHref(pv) + '"><small>Previous · ' + CO.label(pv) + '</small><strong>' + esc(pv.title) + '</strong></a>' : '') + (nx ? '<a class="next" href="' + lessonHref(nx) + '"><small>Next · ' + CO.label(nx) + '</small><strong>' + esc(nx.title) + '</strong></a>' : '');
    art.appendChild(pager);

    /* on this page */
    var heads = Array.prototype.filter.call(art.querySelectorAll('section > h2'), function (x) { return !!x.parentNode.id; });
    if (heads.length > 1) {
      var toc = h('nav', { class: 'toc', 'aria-label': 'On this page' });
      toc.innerHTML = '<h2>On this page</h2><ol>' + heads.map(function (x) { return '<li><a href="#' + x.parentNode.id + '">' + esc(x.textContent) + '</a></li>'; }).join('') + '</ol>';
      col.appendChild(toc);
      if (window.IntersectionObserver) {
        var links = {}; Array.prototype.forEach.call(toc.querySelectorAll('a'), function (a) { links[a.getAttribute('href').slice(1)] = a; });
        var io = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) { Object.keys(links).forEach(function (k) { links[k].classList.remove('is-active'); }); if (links[e.target.id]) links[e.target.id].classList.add('is-active'); } }); }, { rootMargin: '-20% 0px -70% 0px' });
        heads.forEach(function (x) { io.observe(x.parentNode); });
      }
    }
    /* the time estimate of a story section is shown beside its heading */
    Array.prototype.forEach.call(art.querySelectorAll('section.step[data-min] > h2'), function (x) { x.dataset.min = x.parentNode.dataset.min; });
    /* wide tables scroll in their own box */
    Array.prototype.forEach.call(art.querySelectorAll('table'), function (t) { if (!t.parentNode.classList.contains('table-scroll')) { var d = h('div', { class: 'table-scroll', tabindex: '0', role: 'region', 'aria-label': 'Table' }); t.parentNode.insertBefore(d, t); d.appendChild(t); } });
  }

  /* ---------------------------------------------------------------- roadmap */
  TBT.renderRoadmap = function (root) {
    root = typeof root === 'string' ? document.querySelector(root) : root; if (!root) return;
    function draw() {
      var path = TBT.path(), act = TBT.active(), doneN = act.filter(function (w) { return TBT.progress.done(w.id); }).length;
      var next = act.filter(function (w) { return !TBT.progress.done(w.id); })[0] || act[act.length - 1];
      var html = '<div class="road-tools"><div class="seg" role="group" aria-label="Path for weeks 41 to 48">' +
        [['both', 'Both paths'], ['research', 'Research'], ['industry', 'Industry']].map(function (o) { return '<button type="button" data-path="' + o[0] + '" aria-pressed="' + (path === o[0]) + '">' + o[1] + '</button>'; }).join('') + '</div>' +
        '<p class="progress-line"><strong>' + doneN + ' of ' + act.length + '</strong> weeks complete' + (next ? ' · next: <a href="' + lessonHref(next) + '">' + CO.label(next) + ', ' + esc(next.short) + '</a>' : '') + '</p></div>';
      /* the year at a glance: one cell per calendar week */
      var cells = '', legend = '', seenPhase = {};
      for (var n = 1; n <= 52; n++) {
        var ws = act.filter(function (w) { return w.n === n; }), w = ws[0]; if (!w) continue;
        var all = ws.every(function (x) { return TBT.progress.done(x.id); }), gap = !seenPhase[w.phase] && n > 1; seenPhase[w.phase] = true;
        cells += '<a href="#wk-' + w.id + '" class="' + (all ? 'done ' : '') + (next && next.n === n ? 'cur ' : '') + (gap ? 'gap-l' : '') + '" title="Week ' + n + ': ' + esc(ws.map(function (x) { return x.short; }).join(' / ')) + (all ? ' (complete)' : '') + '"><span class="sr">Week ' + n + ': ' + esc(ws.map(function (x) { return x.title; }).join(' or ')) + (all ? ', complete' : '') + '</span></a>';
      }
      var spans = [['Foundations', 6], ['Neural nets', 5], ['Language', 5], ['Transformer', 6], ['Pretraining', 5], ['Fine-tuning', 5], ['Speed', 3], ['Building', 5], ['Your path', 8], ['Capstone', 4]];
      spans.forEach(function (s) { legend += '<span style="grid-column: span ' + s[1] + '">' + s[0] + '</span>'; });
      html += '<div class="year" aria-label="The year, one cell per week">' + cells + '</div><div class="year-legend" aria-hidden="true">' + legend + '</div>';
      CO.phases.forEach(function (p) {
        var ws = CO.weeks.filter(function (w) { return w.phase === p.id; }); if (!ws.some(onPath)) return;
        html += '<div class="phase" id="phase-' + p.id + '"><div class="phase-info"><span class="when">' + esc(p.weeks) + '</span><h3>' + esc(p.title) + '</h3><p>' + esc(p.blurb) + '</p></div><ol class="weeks">' +
          ws.map(function (w) {
            var st = TBT.progress.done(w.id) ? 'Complete' : TBT.progress.started(w.id) ? 'In progress' : '';
            return '<li id="wk-' + w.id + '"><a href="' + lessonHref(w) + '"><span class="n">' + numLabel(w) + '</span><span class="t">' + esc(w.title) + '</span><span class="state">' + st + '</span><span class="s">' + esc(w.sum) + '</span></a></li>';
          }).join('') + '</ol></div>';
      });
      root.innerHTML = html;
      Array.prototype.forEach.call(root.querySelectorAll('[data-path]'), function (b) { b.addEventListener('click', function () { TBT.setPath(b.dataset.path); }); });
      var cont = document.querySelector('[data-continue]');
      if (cont && next) { cont.href = lessonHref(next); cont.textContent = doneN || TBT.progress.started(next.id) ? 'Continue: ' + CO.label(next).toLowerCase() : 'Start week 1'; }
    }
    draw(); document.addEventListener('tbt:path', draw); document.addEventListener('tbt:progress', draw);
  };

  /* ---------------------------------------------------------------- sources */
  TBT.renderSources = function (root) {
    root = typeof root === 'string' ? document.querySelector(root) : root; if (!root) return;
    var used = {}; CO.weeks.forEach(function (w) { w.res.forEach(function (k) { (used[k] = used[k] || []).push(w); }); });
    var groups = [
      ['Andrej Karpathy', function (r) { return r[1] === 'Andrej Karpathy'; }, 'Build-it-yourself videos and code. Weeks 8, 12 to 15, 21 and 24 follow the same build order as his <em>Zero to Hero</em> series, so each video works as a second explanation of that week.'],
      ['CampusX', function (r) { return /CampusX|Nitish/.test(r[1]); }, 'Slow, intuition-first lectures (in Hindi and English) that derive each transformer part from the problem it solves. Weeks 16 to 20 take that same problem-first route. Lecture titles are given so that you can find them in the channel’s playlists.'],
      ['Sebastian Raschka', function (r) { return r[1] === 'Sebastian Raschka'; }, 'A book-length, code-complete path from tokenizer to fine-tuned assistant, plus articles on current architectures. Weeks 13, 17 to 24 and 28 to 30 line up with its chapters.'],
      ['Visual explanations', function (r) { return /3Blue1Brown|Jay Alammar|Harvard NLP/.test(r[1]); }, 'Animation and diagram led explanations of the same ideas.'],
      ['Courses and books', function (r) { return (r[3] === 'course' || r[3] === 'book' || /python\.org|numpy\.org|pytorch\.org/.test(r[1])) && !/Karpathy|Raschka/.test(r[1]); }, 'University courses, free books and official tutorials.'],
      ['Papers', function (r) { return r[3] === 'paper'; }, 'The original papers, linked from the week where each idea is taught.'],
      ['Articles and documentation', function (r) { return true; }, 'Long-form surveys, engineering guides and standards.']
    ];
    var taken = {}, html = '';
    groups.forEach(function (g) {
      var keys = Object.keys(CO.res).filter(function (k) { return !taken[k] && used[k] && g[1](CO.res[k]); }); if (!keys.length) return;
      keys.forEach(function (k) { taken[k] = true; });
      html += '<h2 id="' + g[0].toLowerCase().replace(/[^a-z]+/g, '-') + '">' + g[0] + '</h2><p>' + g[2] + '</p><ul class="res-list">' + keys.map(function (k) {
        var r = CO.res[k];
        return '<li><a href="' + r[2] + '" rel="noopener">' + esc(r[0]) + '</a>' + (g[0] === 'Papers' || g[0] === 'Courses and books' || g[0] === 'Articles and documentation' || g[0] === 'Visual explanations' ? ' <span class="by">' + esc(r[1]) + '</span>' : '') +
          '<span class="where">Used in ' + used[k].map(function (w) { return '<a href="' + lessonHref(w) + '">' + CO.label(w).toLowerCase() + '</a>'; }).join(', ') + '</span></li>';
      }).join('') + '</ul>';
    });
    root.innerHTML = html;
  };

  /* --------------------------------------------------------------- glossary */
  TBT.renderGlossary = function (root, input) {
    root = document.querySelector(root); input = document.querySelector(input); if (!root) return;
    /* several weeks may define the same term: keep the definition from the earliest week and link the others */
    var seen = {}, items = [];
    (window.GLOSSARY || []).filter(function (g) { return g && g.term && g.def; }).sort(function (a, b) { return CO.order.indexOf(a.week) - CO.order.indexOf(b.week); }).forEach(function (g) {
      var k = g.term.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
      if (seen[k]) { if (seen[k].weeks.indexOf(g.week) < 0) seen[k].weeks.push(g.week); return; }
      seen[k] = { term: g.term, def: g.def, weeks: [g.week] }; items.push(seen[k]);
    });
    items.sort(function (a, b) { return a.term.toLowerCase() < b.term.toLowerCase() ? -1 : 1; });
    function draw() {
      var q = (input && input.value || '').trim().toLowerCase();
      var show = items.filter(function (g) { return !q || g.term.toLowerCase().indexOf(q) >= 0 || g.def.toLowerCase().indexOf(q) >= 0; });
      root.innerHTML = show.length ? show.map(function (g) {
        var links = g.weeks.map(function (id) { var w = CO.byId[id]; return w ? ' <a href="' + lessonHref(w) + '">' + CO.label(w) + '</a>' : ''; }).join('');
        return '<div><dt>' + esc(g.term) + '</dt><dd>' + g.def + links + '</dd></div>';
      }).join('') : '<p class="empty">No term matches “' + esc(q) + '”.</p>';
      TBT.math(root);
    }
    if (input) input.addEventListener('input', draw); draw();
    var count = document.querySelector('[data-gloss-count]'); if (count) count.textContent = items.length;
  };

  /* ------------------------------------------------------------------- init */
  buildHeader();
  if (page === 'lesson') buildLesson();
  TBT.highlightAll(document);
  var mathDone = TBT.math(document.querySelector('main') || document.body);

  function finishSelfTest() {
    var errs = window.__tbtErrors || [];
    try {
      if (page === 'lesson') {
        Array.prototype.forEach.call(document.querySelectorAll('figure.viz'), function (f) { if (!f.querySelector('.viz-stage.is-mounted')) errs.push('figure #' + (f.id || '?') + ' has no mounted stage'); if (!f.querySelector('figcaption')) errs.push('figure #' + (f.id || '?') + ' has no figcaption'); });
        if (!document.querySelector('.quiz fieldset')) errs.push('no checkpoint quiz was rendered');
        if (document.querySelectorAll('figure.viz').length < 2) errs.push('fewer than two interactive figures');
      }
      Array.prototype.forEach.call(document.querySelectorAll('a[data-recap]'), function (a) { if (TBT.recapIds.indexOf(a.dataset.recap) < 0) TBT.recapIds.push(a.dataset.recap); });
      TBT.recapIds.forEach(function (rid) { TBT.recap(rid); });
      if (window.VZ) window.VZ.selfTest();
      if (TBT.recapIds.length) TBT.recapClose();
    } catch (e) { errs.push('selftest: ' + e); }
    var de = document.documentElement;
    de.dataset.stages = window.VZ ? window.VZ.stages.length : 0; de.dataset.math = TBT.mathState;
    de.dataset.errors = JSON.stringify(window.__tbtErrors || []); de.dataset.selftest = 'done';
  }
  if (selftest) {
    window.addEventListener('load', function () {
      var waited = false, go = function () { if (!waited) { waited = true; setTimeout(finishSelfTest, 150); } };
      Promise.all(mathJobs).then(go, go); setTimeout(go, 8000);
    });
  }
})();
