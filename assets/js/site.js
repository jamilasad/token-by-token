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
  var ICON = {
    menu: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 5.5h14M3 10h14M3 14.5h14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
    list: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M8 5.5h9M8 10h9M8 14.5h9" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><circle cx="3.8" cy="5.5" r="1.3" fill="currentColor"/><circle cx="3.8" cy="10" r="1.3" fill="currentColor"/><circle cx="3.8" cy="14.5" r="1.3" fill="currentColor"/></svg>',
    close: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l10 10M15 5L5 15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
    width: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M2.5 10h15M6 6.5 2.5 10 6 13.5M14 6.5 17.5 10 14 13.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    hide: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l5 5-5 5M11 5l5 5-5 5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>'
  };
  function buildHeader() {
    var skip = h('a', { class: 'skip', href: '#main' }, 'Skip to content');
    var head = h('header', { class: 'site-head' });
    var here = location.pathname.split('/').pop() || 'index.html';
    function nav(href, label) { return '<a href="' + base + href + '"' + (here === href.split('#')[0] && href.indexOf('#') < 0 ? ' aria-current="page"' : '') + '>' + label + '</a>'; }
    head.innerHTML =
      (page === 'lesson' ? '<button class="head-btn menu-btn" type="button" aria-controls="sidebar" aria-expanded="false" aria-label="All weeks">' + ICON.menu + '<span>Weeks</span></button>' : '') +
      '<a class="brand" href="' + base + 'index.html"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>Token by Token</a>' + (SITE.stage ? '<span class="tag stage">' + esc(SITE.stage) + '</span>' : '') +
      '<nav class="site-nav" aria-label="Site">' + nav('index.html#roadmap', 'Roadmap') + nav('setup.html', 'Setup') + nav('sources.html', 'Sources') + nav('glossary.html', 'Glossary') + '</nav>' +
      '<span class="head-tools">' + (page !== 'home' ? '<button class="head-btn width-btn" type="button">' + ICON.width + '<span></span></button>' : '') + (page === 'lesson' ? '<button class="head-btn toc-btn" type="button" aria-controls="toc" aria-expanded="false" aria-label="On this page" hidden>' + ICON.list + '<span>On this page</span></button>' : '') +
      '<button class="head-btn theme-btn" type="button"></button></span>';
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
    /* page width: one button that steps through narrow, medium and wide; kept in this browser */
    var wb = head.querySelector('.width-btn'), widths = ['narrow', 'medium', 'wide'];
    if (wb) {
      var wlabel = function () { var v = document.documentElement.dataset.width || 'medium'; wb.querySelector('span').textContent = v.charAt(0).toUpperCase() + v.slice(1); wb.setAttribute('aria-label', 'Page width: ' + v + '. Activate to change.'); wb.title = 'Page width'; };
      wb.addEventListener('click', function () {
        var v = widths[(widths.indexOf(document.documentElement.dataset.width || 'medium') + 1) % 3];
        document.documentElement.dataset.width = v; try { localStorage.setItem('tbt.width', v); } catch (e) {}
        wlabel();
      });
      wlabel();
    }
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
      window.renderMathInElement(root, { delimiters: d, throwOnError: false, trust: true, strict: false, macros: { '\\kx': '\\htmlClass{m-x}{#1}', '\\kw': '\\htmlClass{m-w}{#1}', '\\kb': '\\htmlClass{m-b}{#1}', '\\ko': '\\htmlClass{m-o}{#1}', '\\ke': '\\htmlClass{m-e}{#1}', '\\kt': '\\htmlClass{m-t}{#1}', '\\kn': '\\htmlClass{m-n}{#1}' }, ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option', 'canvas'] });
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

  /* -------------------------------------------------------------- your turn */
  /* A task to do before reading on, with the answer hidden until the reader asks for it:
     TBT.turn('#t1', { q: 'html', answer: 'html', note: 'one short line beside the button (optional)' })
     The answer is in the page from the start (hidden), so its formulas are typeset and checked like any other. */
  var turnN = 0;
  TBT.turn = function (target, T) {
    var root = typeof target === 'string' ? document.querySelector(target) : target;
    if (!root) { report('turn: target not found ' + target); return; }
    if (!T || !T.q || !T.answer) report('turn: needs a question (q) and an answer (' + target + ')');
    T = T || {}; turnN++; root.classList.add('turn'); root.innerHTML = '';
    var aid = 'turn-a-' + turnN;
    root.appendChild(h('p', { class: 'turn-h' }, 'Your turn <span>' + turnN + '</span>'));
    root.appendChild(h('div', { class: 'turn-q' }, /^\s*</.test(T.q || '') ? T.q : '<p>' + (T.q || '') + '</p>'));
    var foot = h('div', { class: 'turn-foot' }), btn = h('button', { type: 'button', class: 'turn-btn', 'aria-expanded': 'false', 'aria-controls': aid }, 'Show the answer');
    var ans = h('div', { class: 'turn-a', id: aid, hidden: true }, '<p class="turn-a-h">Answer</p><div class="turn-a-body">' + (/^\s*</.test(T.answer || '') ? T.answer : '<p>' + (T.answer || '') + '</p>') + '</div>');
    foot.appendChild(btn); foot.appendChild(h('span', { class: 'turn-note' }, T.note == null ? 'Decide first. Then look.' : T.note));
    btn.addEventListener('click', function () {
      var open = ans.hidden; ans.hidden = !open;
      btn.setAttribute('aria-expanded', open ? 'true' : 'false'); btn.textContent = open ? 'Hide the answer' : 'Show the answer';
      root.classList.toggle('is-open', open);
    });
    root.appendChild(foot); root.appendChild(ans); TBT.math(root);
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
      var R = (window.RECAPS || {})[id];
      if (!R) {
        /* 'w04-2' names idea 2 of week 4 in the course map. While that week's recap is not written yet, the
           stop shows the name of the idea and opens the lesson itself. */
        var m = /^([a-z]\d\d)-(\d+)$/.exec(id), w0 = m && CO.byId[m[1]], idea = w0 && w0.concepts && w0.concepts[+m[2] - 1];
        if (!idea) { report('prereqs: unknown recap ' + id); return; }
        var li0 = h('li'), a0 = h('a', { class: 'prereq-node', href: w0.slug + '.html' }, '<small>' + CO.label(w0) + '</small><strong>' + esc(idea.charAt(0).toUpperCase() + idea.slice(1)) + '</strong>');
        li0.appendChild(a0); root.appendChild(li0); return;
      }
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
  /* A link to a simulator may also choose one of its runs: <a href="#v-code" data-run="plus">. The link scrolls
     to the figure as any link does; this only presses the run's button. */
  document.addEventListener('click', function (e) {
    var a = e.target && e.target.closest ? e.target.closest('a[data-run][href^="#"]') : null; if (!a || !window.VZ) return;
    var fid = a.getAttribute('href').slice(1), s = window.VZ.stages.filter(function (x) { return x.el && x.el.id === fid; })[0];
    if (s && s.run) s.run(a.dataset.run); else report('data-run: no simulator with runs at #' + fid);
  });

  /* ----------------------------------------------------------------- lesson */
  function buildLesson() {
    var id = body.dataset.id, w = CO.byId[id], main = document.getElementById('main'), art = main && main.querySelector('article.lesson');
    if (!w || !art) { report('lesson: unknown id "' + id + '" or missing article.lesson'); return; }
    var phase = CO.phaseById[w.phase];
    /* shell */
    var shell = h('div', { class: 'shell' }), side = h('aside', { class: 'sidebar', id: 'sidebar', 'aria-label': 'All weeks' }), col = h('div', { class: 'lesson-col' }), scrim = h('div', { class: 'scrim' });
    body.insertBefore(shell, main); shell.appendChild(side); shell.appendChild(col); col.appendChild(main); body.appendChild(scrim);
    /* the list of weeks is a drawer: it slides in from the left edge over the page */
    side.innerHTML = '<div class="drawer-head"><p>Token by Token</p><b>All weeks</b><span class="drawer-bar" aria-hidden="true"><i></i></span><button class="drawer-close" type="button" aria-label="Close the list of weeks">' + ICON.close + '</button></div><div class="drawer-body"></div>';
    var sideBody = side.querySelector('.drawer-body');
    function fillSide() {
      var act = TBT.active(), nAll = act.filter(function (x) { return TBT.progress.done(x.id); }).length;
      side.querySelector('.drawer-head p').textContent = nAll + ' of ' + act.length + ' weeks complete';
      side.querySelector('.drawer-bar i').style.width = (100 * nAll / Math.max(1, act.length)) + '%';
      sideBody.innerHTML = '';
      CO.phases.forEach(function (p) {
        var ws = CO.weeks.filter(function (x) { return x.phase === p.id; }); if (!ws.some(onPath)) return;
        var nDone = ws.filter(function (x) { return TBT.progress.done(x.id); }).length;
        var d = h('details', p.id === w.phase ? { open: true } : null);
        d.appendChild(h('summary', null, '<span class="num">' + p.n + '</span><span>' + esc(p.title) + '</span><span class="count">' + nDone + '/' + ws.length + '</span>'));
        var ol = h('ol');
        ws.forEach(function (x) { ol.appendChild(h('li', { class: TBT.progress.done(x.id) ? 'done' : null }, '<a href="' + lessonHref(x) + '"' + (x.id === id ? ' aria-current="page"' : '') + '><span class="n">' + numLabel(x) + '</span><span>' + esc(x.short) + '</span></a>')); });
        d.appendChild(ol); sideBody.appendChild(d);
      });
    }
    fillSide(); document.addEventListener('tbt:progress', fillSide);
    var mb = document.querySelector('.menu-btn'), tocSet = function () {};
    function navSet(on) {
      body.classList.toggle('nav-open', on); if (mb) mb.setAttribute('aria-expanded', on ? 'true' : 'false');
      if (on) {
        if (body.classList.contains('toc-over')) tocSet(false);
        var cur = side.querySelector('[aria-current]');
        if (cur) { sideBody.scrollTop = Math.max(0, cur.offsetTop - sideBody.clientHeight / 2); cur.focus({ preventScroll: true }); } else side.querySelector('.drawer-close').focus();
      } else if (mb && side.contains(document.activeElement)) mb.focus();
    }
    if (mb) mb.addEventListener('click', function () { navSet(!body.classList.contains('nav-open')); });
    side.querySelector('.drawer-close').addEventListener('click', function () { navSet(false); });
    scrim.addEventListener('click', function () { if (body.classList.contains('nav-open')) navSet(false); if (body.classList.contains('toc-over')) tocSet(false); });
    document.addEventListener('keydown', function (e) {
      if (e.key !== 'Escape') return;
      if (body.classList.contains('nav-open')) navSet(false); else if (body.classList.contains('toc-over')) tocSet(false, true);
    });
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
      /* The outline is a panel on the right edge of the window. On a wide window it is docked and the lesson makes
         room for it; on a small one it lies over the page and closes after a choice. The reader can hide it, and
         the header button brings it back; the choice for wide windows is remembered in this browser. */
      var toc = h('nav', { class: 'toc', id: 'toc', 'aria-label': 'On this page' }), stepN = 0;
      toc.innerHTML = '<div class="toc-head"><h2>On this page</h2><button class="toc-hide" type="button" aria-label="Hide the outline of this page">' + ICON.hide + '</button></div><ol>' + heads.map(function (x) {
        var step = x.parentNode.classList.contains('step');
        return '<li><a href="#' + x.parentNode.id + '">' + (step ? '<span class="n">' + (++stepN) + '</span>' : '') + '<span>' + esc(x.textContent) + '</span></a></li>';
      }).join('') + '</ol>';
      body.appendChild(toc);
      var tb = document.querySelector('.toc-btn'), tocList = toc.querySelector('ol'), wide = window.matchMedia('(min-width: 1180px)');
      tocSet = function (on, byReader) {
        body.classList.toggle('toc-open', on); body.classList.toggle('toc-over', on && !wide.matches);
        if (tb) tb.setAttribute('aria-expanded', on ? 'true' : 'false');
        if (byReader && wide.matches) write('tbt.toc', on ? 'on' : 'off');
        if (byReader && !on && tb && toc.contains(document.activeElement)) tb.focus();
      };
      var tocAuto = function () { tocSet(wide.matches && read('tbt.toc', 'on') !== 'off'); };
      if (tb) { tb.hidden = false; tb.addEventListener('click', function () { tocSet(!body.classList.contains('toc-open'), true); if (body.classList.contains('toc-over')) { var a = toc.querySelector('a.is-active') || toc.querySelector('a'); if (a) a.focus({ preventScroll: true }); } }); }
      toc.querySelector('.toc-hide').addEventListener('click', function () { tocSet(false, true); });
      toc.addEventListener('click', function (e) { if (body.classList.contains('toc-over') && e.target.closest && e.target.closest('a')) tocSet(false); });
      if (wide.addEventListener) wide.addEventListener('change', tocAuto); else if (wide.addListener) wide.addListener(tocAuto);
      tocAuto();
      if (window.IntersectionObserver) {
        var links = {}; Array.prototype.forEach.call(toc.querySelectorAll('a'), function (a) { links[a.getAttribute('href').slice(1)] = a; });
        var io = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) {
          Object.keys(links).forEach(function (k) { links[k].classList.remove('is-active'); links[k].removeAttribute('aria-current'); });
          var a = links[e.target.id]; if (!a) return; a.classList.add('is-active'); a.setAttribute('aria-current', 'true');
          var top = a.offsetTop; if (top < tocList.scrollTop || top + a.offsetHeight > tocList.scrollTop + tocList.clientHeight) tocList.scrollTop = Math.max(0, top - tocList.clientHeight / 2);
        } }); }, { rootMargin: '-20% 0px -70% 0px' });
        heads.forEach(function (x) { io.observe(x.parentNode); });
      }
      /* The "Keep this" lines of the lesson, gathered at the foot of the outline: what the reader has learned so
         far. A line joins the list once the reader has reached it on the page (or passed it by a jump), so the
         list never tells what has not been read yet. The list is folded and shows a count; whether the reader
         keeps it open is remembered in this browser. A lesson writes nothing for this. */
      var keeps = Array.prototype.slice.call(art.querySelectorAll('section[id] > p.keep'));
      if (keeps.length) {
        var kd = h('details', { class: 'toc-keep' }), kn = 0, kT = 0, kseen = keeps.map(function () { return false; });
        kd.innerHTML = '<summary><span class="toc-keep-t">Keep this</span><span class="toc-keep-c"></span></summary><p class="toc-keep-0">Each “Keep this” line of the lesson is added here when you reach it.</p><ul></ul>';
        toc.appendChild(kd);
        var kc = kd.querySelector('.toc-keep-c'), kl = kd.querySelector('ul'), stepSecs = Array.prototype.slice.call(art.querySelectorAll('section.step'));
        if (read('tbt.keep', 'closed') === 'open') kd.open = true;
        kd.addEventListener('toggle', function () { write('tbt.keep', kd.open ? 'open' : 'closed'); });
        var kcount = function () { kc.textContent = kn + ' of ' + keeps.length; kd.classList.toggle('has-lines', kn > 0); };
        var kadd = function (p, i) {
          if (!p.id) p.id = 'keep-' + (i + 1);
          var num = stepSecs.indexOf(p.parentNode) + 1, copy = p.cloneNode(true), lead = copy.firstElementChild;
          if (lead && lead.tagName === 'B' && copy.firstChild === lead) copy.removeChild(lead);   /* the label "Keep this" is the title of the list */
          var li = h('li'), a = h('a', { href: '#' + p.id }, num ? '<span class="n">' + num + '</span>' : ''), body = h('span');
          while (copy.firstChild) body.appendChild(copy.firstChild);
          a.appendChild(body); li.appendChild(a); kl.appendChild(li); kn++; kcount(); TBT.math(li);
          if (kn > 1 || window.scrollY > 0) { kc.classList.remove('is-new'); void kc.offsetWidth; kc.classList.add('is-new'); }
        };
        var kscan = function () {
          kT = 0; var line = window.innerHeight * 0.9;
          keeps.forEach(function (p, i) { if (!kseen[i] && p.getBoundingClientRect().top < line) { kseen[i] = true; kadd(p, i); } });
          if (kn === keeps.length) window.removeEventListener('scroll', kscroll);
        };
        var kscroll = function () { if (!kT) kT = setTimeout(kscan, 200); };
        window.addEventListener('scroll', kscroll, { passive: true });
        kcount(); window.addEventListener('load', function () { setTimeout(kscan, 300); });
      }
    }
    /* the lesson rail under the header: one link per numbered section, so the reader sees where they are */
    var steps = Array.prototype.slice.call(art.querySelectorAll('section.step[id]')), siteHead = document.querySelector('.site-head');
    if (steps.length > 1 && siteHead) {
      var rail = h('nav', { class: 'lesson-rail', 'aria-label': 'Sections of this lesson' });
      steps.forEach(function (st, i) { var hh = st.querySelector('h2'), t = 'Section ' + (i + 1) + ': ' + (hh ? hh.textContent : ''); rail.appendChild(h('a', { href: '#' + st.id, title: t, 'aria-label': t })); });
      siteHead.parentNode.insertBefore(rail, siteHead.nextSibling); body.classList.add('has-rail');
      var railSync = function () {
        var line = window.innerHeight * 0.4, cur = -1;
        steps.forEach(function (st, i) { if (st.getBoundingClientRect().top < line) cur = i; });
        var past = steps[steps.length - 1].getBoundingClientRect().bottom < line;
        Array.prototype.forEach.call(rail.children, function (a, i) { a.className = past || i < cur ? 'is-done' : i === cur ? 'is-on' : ''; if (i === cur && !past) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); });
      };
      window.addEventListener('scroll', railSync, { passive: true }); window.addEventListener('resize', railSync); railSync();
    }
    /* panels slide only after the first paint, so nothing moves while the page loads */
    setTimeout(function () { body.classList.add('is-ready'); }, 120);
    /* the time estimate of a story section is shown beside its heading */
    Array.prototype.forEach.call(art.querySelectorAll('section.step[data-min] > h2'), function (x) { x.dataset.min = x.parentNode.dataset.min; });
    /* wide tables scroll in their own box */
    Array.prototype.forEach.call(art.querySelectorAll('table'), function (t) { if (!t.parentNode.classList.contains('table-scroll')) { var d = h('div', { class: 'table-scroll', tabindex: '0', role: 'region', 'aria-label': 'Table' }); t.parentNode.insertBefore(d, t); d.appendChild(t); } });
    /* a table that is wider than its box fades at the side where more of it waits */
    var boxes = art.querySelectorAll('.table-scroll');
    function more(d) { var rest = d.scrollWidth - d.clientWidth - d.scrollLeft; d.classList.toggle('more-right', rest > 20); d.classList.toggle('more-left', d.scrollLeft > 20); }   /* under 20 px only the edge of the last cell is hidden */
    function moreAll() { Array.prototype.forEach.call(boxes, more); }
    Array.prototype.forEach.call(boxes, function (d) { d.addEventListener('scroll', function () { more(d); }, { passive: true }); });
    moreAll(); window.addEventListener('resize', moreAll); window.addEventListener('load', moreAll);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(moreAll);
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

  /* --------------------------------------------------------------- signs and letters, forms of Python
     Two small reference lists, drawn from data like the glossary: assets/js/signs.js (how to read a sign, and
     the letters with several jobs) and assets/js/pyref.js (the forms of Python that the notebooks use). Each row
     names the week that explains it. */
  function weekLink(id) { var w = CO.byId[id]; return w ? ' <a href="' + lessonHref(w) + '">' + CO.label(w) + '</a>' : ''; }
  function ticks(t) { return esc(t).replace(/`([^`]+)`/g, '<code>$1</code>'); }
  TBT.renderSigns = function (root) {
    root = document.querySelector(root); var S = window.SIGNS; if (!root || !S) return;
    var html = '<dl class="gloss signs">' + (S.signs || []).map(function (g) {
      return '<div><dt>\\(' + esc(g.sign) + '\\)</dt><dd><b>' + esc(g.say) + ':</b> ' + ticks(g.means) + '.' + weekLink(g.week) + '</dd></div>';
    }).join('') + '</dl>';
    if ((S.letters || []).length) html += '<h3>One letter, several jobs</h3><dl class="gloss signs">' + S.letters.map(function (g) {
      return '<div><dt>\\(' + esc(g.letter) + '\\)</dt><dd><ul>' + g.jobs.map(function (j) { return '<li>' + ticks(j.job) + weekLink(j.week) + '</li>'; }).join('') + '</ul></dd></div>';
    }).join('') + '</dl>';
    root.innerHTML = html; TBT.math(root);
  };
  TBT.renderPyRef = function (root, input) {
    root = document.querySelector(root); input = document.querySelector(input); var P = window.PYREF; if (!root || !P) return;
    function draw() {
      var q = (input && input.value || '').trim().toLowerCase();
      var html = (P.groups || []).map(function (g) {
        var rows = g.rows.filter(function (r) { return !q || (r.form + ' ' + r.means + ' ' + (r.example || '')).toLowerCase().indexOf(q) >= 0; });
        return rows.length ? '<h2>' + esc(g.title) + '</h2><dl class="gloss pyref">' + rows.map(function (r) {
          return '<div><dt><code>' + esc(r.form) + '</code></dt><dd>' + ticks(r.means) + weekLink(r.week) + (r.example ? '<code class="ex">' + esc(r.example) + '</code>' : '') + '</dd></div>';
        }).join('') + '</dl>' : '';
      }).join('');
      root.innerHTML = html || '<p class="empty">No form matches “' + esc(q) + '”.</p>';
    }
    if (input) input.addEventListener('input', draw); draw();
    var count = document.querySelector('[data-pyref-count]'); if (count) count.textContent = (P.groups || []).reduce(function (n, g) { return n + g.rows.length; }, 0);
  };

  /* --------------------------------------------------------------- movement
     A lesson page moves a little, to show order and to answer the reader. This only adds and removes classes;
     the animations are at the end of site.css ("movement"), and the rules are in tools/AUTHORING.md.
     1. Blocks below the window wait, and ease in the first time they come into view. In a list of points,
        steps, stops or pictures the items follow one another.
     2. A display formula assembles from its pieces, left to right.
     3. In a simulator, new words slide in when the step changes, and the Next button asks for a press once.
     4. A right answer pops and throws a few dots in the teaching colours; a wrong one shakes.
     It does not run when the system asks for reduced motion, in self-test mode, or in a browser without
     IntersectionObserver. Then nothing is hidden either. A lesson needs no markup for any of this. */
  function motion() {
    var GROUP = 'ul.points, ol.walk, ol.storymap, ol.prereq, ul.objectives, .scenes, .nb-cards, .lenses, ul.inbox';
    var HUES = ['--v-o', '--v-w', '--v-x', '--v-e', '--v-b', '--v-t'];
    if (!window.IntersectionObserver || (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches)) return;
    function each(sel, fn, root) { Array.prototype.forEach.call((root || document).querySelectorAll(sel), fn); }
    function below(el) { return el.getBoundingClientRect().top > window.innerHeight * 0.94; }
    function pieces(block) {   /* the top-level parts of a typeset formula, in reading order */
      var out = [];
      each('.katex-display .katex-html > .base', function (b) { Array.prototype.forEach.call(b.children, function (c) { if (!c.classList.contains('strut')) out.push(c); }); }, block);
      return out;
    }
    /* once a block has arrived it is an ordinary block again, so its own hover and press rules are not slowed down */
    function show(el) {
      if (!el.classList.contains('rv') || el.classList.contains('is-in')) return;
      el.classList.add('is-in'); setTimeout(function () { el.classList.remove('rv', 'is-in'); el.style.removeProperty('--rv-d'); }, 1400);
    }
    function arrive(el) {
      if (el.classList.contains('al-group')) { el.classList.remove('al-group'); Array.prototype.forEach.call(el.children, show); }
      else if (el.classList.contains('al-math')) {
        el.classList.add('is-built');
        setTimeout(function () { el.classList.remove('al-math', 'is-built'); each('.mb-piece', function (p) { p.classList.remove('mb-piece'); p.style.removeProperty('--mb-d'); }, el); }, 2600);
      } else if (el.classList.contains('al-wait')) el.classList.remove('al-wait');
      else show(el);
    }
    /* what is still waiting. The observer says when a block comes into view; a look at the waiting blocks after
       each scroll is the safety net, so that a block is never left hidden if the observer is late. */
    var waiting = [], sweepT = 0;
    function land(el) { var i = waiting.indexOf(el); if (i < 0) return; waiting.splice(i, 1); seen.unobserve(el); arrive(el); }
    function sweep() { sweepT = 0; var H = window.innerHeight; waiting.slice().forEach(function (el) { var r = el.getBoundingClientRect(); if (r.top < H * 0.93 && r.bottom > 0) land(el); }); }
    var seen = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) land(e.target); }); }, { rootMargin: '0px 0px -7% 0px', threshold: 0.01 });
    window.addEventListener('scroll', function () { if (waiting.length && !sweepT) sweepT = setTimeout(sweep, 160); }, { passive: true });
    each('article.lesson section > *', function (el) {
      if (!below(el)) return;
      if (el.matches(GROUP)) {
        el.classList.add('al-group');
        Array.prototype.forEach.call(el.children, function (c, i) { c.classList.add('rv'); c.style.setProperty('--rv-d', Math.min(i, 8) * 0.07 + 's'); });
      } else if (el.classList.contains('math-block') && pieces(el).length > 1) {
        el.classList.add('al-math');
        pieces(el).forEach(function (p, i) { p.classList.add('mb-piece'); p.style.setProperty('--mb-d', Math.min(0.15 + i * 0.07, 1.4) + 's'); });
      } else el.classList.add('rv');
      waiting.push(el); seen.observe(el);
    });
    each('article.lesson.v2 section.step', function (s) { if (below(s)) { s.classList.add('al-wait'); waiting.push(s); seen.observe(s); } });
    /* a control that takes the keyboard focus is shown at once, wherever it is in the window */
    document.addEventListener('focusin', function (e) { var b = e.target.closest && e.target.closest('.rv'); if (b) show(b); });
    /* simulators */
    var sims = new IntersectionObserver(function (es) { es.forEach(function (e) {
      if (!e.isIntersecting) return; sims.unobserve(e.target);
      var b = e.target.querySelector('.vc-steps .vc-btn.is-primary'); if (!b) return;
      b.classList.add('al-nudge'); setTimeout(function () { b.classList.remove('al-nudge'); }, 2400);
    }); }, { threshold: 0.75 });
    each('figure.viz', function (f) { sims.observe(f); });
    var says = new MutationObserver(function (ms) { ms.forEach(function (m) {
      var n = m.target.nodeType === 1 ? m.target : m.target.parentNode, s = n && n.closest && n.closest('.viz-say');
      if (!s || s.textContent === s._said) return; s._said = s.textContent;
      s.classList.remove('al-say'); void s.offsetWidth; s.classList.add('al-say');
    }); });
    each('.viz-say', function (s) { s._said = s.textContent; says.observe(s, { childList: true, characterData: true, subtree: true }); });
    /* answers */
    function cheer(opt) {
      opt.classList.remove('al-pop'); void opt.offsetWidth; opt.classList.add('al-pop');
      var b = h('span', { class: 'al-burst', 'aria-hidden': 'true' });
      for (var i = 0; i < 14; i++) {
        var d = document.createElement('i');
        d.style.setProperty('--a', (i * (360 / 14) + (i % 2 ? 9 : -6)) + 'deg'); d.style.setProperty('--d', (44 + (i * 37) % 34) + 'px');
        d.style.setProperty('--c', 'var(' + HUES[i % HUES.length] + ')'); d.style.setProperty('--t', ((i % 3) * 0.03) + 's');
        b.appendChild(d);
      }
      opt.appendChild(b); setTimeout(function () { b.remove(); opt.classList.remove('al-pop'); }, 950);
    }
    function shake(opt) { opt.classList.remove('al-shake'); void opt.offsetWidth; opt.classList.add('al-shake'); setTimeout(function () { opt.classList.remove('al-shake'); }, 420); }
    function judged(opt) { if (!opt) return; if (opt.classList.contains('is-right')) cheer(opt); else if (opt.classList.contains('is-wrong')) shake(opt); }
    document.addEventListener('click', function (e) {
      var t = e.target, opt = t.closest && t.closest('.check-opt'), set = !opt && t.closest && t.closest('.quiz fieldset');
      if (opt) setTimeout(function () { judged(opt); }, 40);
      else if (set && t.closest('.btn')) setTimeout(function () { var c = set.querySelector('input:checked'); judged(c && c.closest('.opt')); }, 40);
    }, true);
  }

  /* ------------------------------------------------------------------- init */
  buildHeader();
  if (page === 'lesson') buildLesson();
  TBT.highlightAll(document);
  var mathDone = TBT.math(document.querySelector('main') || document.body);
  /* movement starts once the lesson's own script has built its figures and the formulas are typeset */
  if (page === 'lesson' && !selftest) {
    window.addEventListener('load', function () {
      var begun = false, go = function () {
        if (begun) return; begun = true;
        try { motion(); } catch (e) {   /* never leave a block hidden because of a mistake here */
          report('motion: ' + e);
          Array.prototype.forEach.call(document.querySelectorAll('.rv, .al-wait, .mb-piece'), function (x) { x.classList.remove('rv', 'al-wait', 'mb-piece'); });
        }
      };
      Promise.all(mathJobs).then(go, go); setTimeout(go, 3000);
    });
  }

  function finishSelfTest() {
    var errs = window.__tbtErrors || [];
    try {
      if (page === 'lesson') {
        Array.prototype.forEach.call(document.querySelectorAll('figure.viz'), function (f) { if (!f.querySelector('.viz-stage.is-mounted')) errs.push('figure #' + (f.id || '?') + ' has no mounted stage'); if (!f.querySelector('figcaption')) errs.push('figure #' + (f.id || '?') + ' has no figcaption'); });
        if (!document.querySelector('.quiz fieldset')) errs.push('no checkpoint quiz was rendered');
        if (document.querySelectorAll('figure.viz').length < 2) errs.push('fewer than two interactive figures');
      }
      /* A link to a recap that is not written yet is not a fault: the reader follows its href. It must name an
         idea of the course map ('w04-4'), and its href must open that week's lesson. */
      Array.prototype.forEach.call(document.querySelectorAll('a[data-recap]'), function (a) {
        var rid = a.dataset.recap;
        if ((window.RECAPS || {})[rid]) { if (TBT.recapIds.indexOf(rid) < 0) TBT.recapIds.push(rid); return; }
        var m = /^([a-z]\d\d)-(\d+)$/.exec(rid), w0 = m && CO.byId[m[1]], idea = w0 && w0.concepts && w0.concepts[+m[2] - 1];
        if (!idea) { errs.push('recap: unknown id ' + rid); return; }
        if ((a.getAttribute('href') || '').split('#')[0].split('/').pop() !== w0.slug + '.html') errs.push('recap link ' + rid + ': its href should open ' + w0.slug + '.html');
      });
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
