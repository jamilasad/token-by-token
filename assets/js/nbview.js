/* Notebook reader: shows a built notebook (notebooks/<id>/<kind>.js) inside the site, so the
   course works when opened straight from disk. A small markdown renderer covers what the
   notebooks use: headings, lists, tables, code, quotes, <details> hints and math. */
(function () {
  'use strict';
  var CO = window.COURSE, TBT = window.TBT, esc = TBT.esc, root = document.getElementById('nb');
  var q = new URLSearchParams(location.search), nb = q.get('nb') || '';
  var m = /^([a-z]\d\d)\/(lesson|practice|solutions)$/.exec(nb), w = m && CO.byId[m[1]];
  if (!m || !w) { root.innerHTML = '<p class="empty">No notebook was named. Open one from a lesson page, under “Notebooks for this week”.</p>'; return; }
  var id = m[1], kind = m[2], names = { lesson: 'Lesson notebook', practice: 'Practice notebook', solutions: 'Solutions' };
  document.title = names[kind] + ' · ' + CO.label(w) + ' · Token by Token';

  function inline(s) {
    var keep = [];
    function stash(html) { keep.push(html); return '\u0001' + (keep.length - 1) + '\u0001'; }
    s = s.replace(/(`+)([\s\S]*?)\1/g, function (_, t, c) { return stash('<code>' + esc(c.trim()) + '</code>'); });
    s = s.replace(/\$\$[\s\S]+?\$\$|\\\$|\$(?!\s)[^$\n]+?\$/g, function (x) { return stash(x === '\\$' ? '$' : esc(x)); });
    s = s.replace(/<\/?(?:details|summary|br|sub|sup|kbd|b|i|em|strong|span|div|code|u|mark)\b[^>]*>/gi, function (x) { return stash(x); });
    s = esc(s);
    s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, '<img alt="$1" src="$2">');
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2">$1</a>');
    s = s.replace(/\*\*([^*]+?)\*\*/g, '<strong>$1</strong>').replace(/(^|[\s(])\*([^*\s][^*]*?)\*(?=[\s).,;:!?]|$)/g, '$1<em>$2</em>').replace(/(^|[\s(])_([^_\s][^_]*?)_(?=[\s).,;:!?]|$)/g, '$1<em>$2</em>');
    return s.replace(/\u0001(\d+)\u0001/g, function (_, i) { return keep[+i]; });
  }
  function md(src) {
    var lines = src.replace(/\r/g, '').split('\n'), out = [], i = 0;
    function listAt(start, indent) {
      var ordered = /^\s*\d+[.)]\s/.test(lines[start]), html = ordered ? '<ol>' : '<ul>', k = start;
      while (k < lines.length) {
        var mm = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(lines[k]);
        if (!mm || mm[1].length < indent) break;
        if (mm[1].length > indent) { var sub = listAt(k, mm[1].length); html = html.replace(/<\/li>$/, '') + sub.html + '</li>'; k = sub.next; continue; }
        var text = mm[3]; k++;
        while (k < lines.length && lines[k].trim() && !/^\s*([-*+]|\d+[.)])\s+/.test(lines[k]) && /^\s+/.test(lines[k])) { text += ' ' + lines[k].trim(); k++; }
        html += '<li>' + inline(text) + '</li>';
      }
      return { html: html + (ordered ? '</ol>' : '</ul>'), next: k };
    }
    while (i < lines.length) {
      var l = lines[i];
      if (!l.trim()) { i++; continue; }
      var f = /^```(\w*)\s*$/.exec(l);
      if (f) { var code = []; i++; while (i < lines.length && !/^```\s*$/.test(lines[i])) code.push(lines[i++]); i++; out.push('<pre><code class="language-' + (f[1] || 'text') + '">' + esc(code.join('\n')) + '</code></pre>'); continue; }
      if (/^\$\$/.test(l.trim())) { var mth = [l]; if (!/\$\$\s*$/.test(l.trim().slice(2)) ) { i++; while (i < lines.length) { mth.push(lines[i]); if (/\$\$\s*$/.test(lines[i])) break; i++; } } i++; out.push('<div class="math-block">' + esc(mth.join('\n')) + '</div>'); continue; }
      var hd = /^(#{1,5})\s+(.*)$/.exec(l);
      if (hd) { out.push('<h' + hd[1].length + '>' + inline(hd[2]) + '</h' + hd[1].length + '>'); i++; continue; }
      if (/^(-{3,}|\*{3,})\s*$/.test(l)) { out.push('<hr>'); i++; continue; }
      if (/^\s*<\/?(details|summary|div|table|img|p|br|hr)\b/i.test(l)) { var raw = []; while (i < lines.length && lines[i].trim()) raw.push(lines[i++]); out.push(raw.map(function (x) { return /^\s*</.test(x) ? x.replace(/>([^<]+)</g, function (_, t) { return '>' + inline(t) + '<'; }) : inline(x); }).join('\n')); continue; }
      if (/^>\s?/.test(l)) { var bq = []; while (i < lines.length && /^>\s?/.test(lines[i])) bq.push(lines[i++].replace(/^>\s?/, '')); out.push('<blockquote>' + md(bq.join('\n')) + '</blockquote>'); continue; }
      if (/^\s*([-*+]|\d+[.)])\s+/.test(l)) { var ls = listAt(i, /^(\s*)/.exec(l)[1].length); out.push(ls.html); i = ls.next; continue; }
      if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(lines[i + 1])) {
        /* a bar with a backslash in front (\|) belongs to the cell: it does not end it */
        var row = function (x) { return x.trim().replace(/\\\|/g, '\u0001').replace(/^\||\|$/g, '').split('|').map(function (c) { return c.trim().replace(/\u0001/g, '|'); }); };
        var th = row(l), t = '<div class="table-scroll"><table><thead><tr>' + th.map(function (c) { return '<th>' + inline(c) + '</th>'; }).join('') + '</tr></thead><tbody>'; i += 2;
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) { t += '<tr>' + row(lines[i]).map(function (c) { return '<td>' + inline(c) + '</td>'; }).join('') + '</tr>'; i++; }
        out.push(t + '</tbody></table></div>'); continue;
      }
      var para = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,5}\s|```|>\s?|\s*([-*+]|\d+[.)])\s+|\s*<\/?(details|summary|div|table)\b|\$\$)/.test(lines[i])) para.push(lines[i++]);
      if (!para.length) { para.push(lines[i++]); }
      out.push('<p>' + inline(para.join('\n')) + '</p>');
    }
    return out.join('\n');
  }
  TBT.md = md;

  function render(nbj) {
    var html = '<div class="nb-top"><div><p class="eyebrow"><a href="' + TBT.lessonHref(w) + '">' + CO.label(w) + ': ' + esc(w.title) + '</a></p>' +
      '<nav class="nb-tabs" aria-label="Notebooks for this week">' + ['lesson', 'practice', 'solutions'].map(function (k) { return '<a href="viewer.html?nb=' + id + '/' + k + '"' + (k === kind ? ' aria-current="page"' : '') + '>' + names[k] + '</a>'; }).join('') + '</nav></div>' +
      '<span class="nb-actions">' + (TBT.colab(id, kind) ? '<a class="btn primary" href="' + TBT.colab(id, kind) + '" rel="noopener">Open in Colab</a>' : '') + '<a class="btn" href="notebooks/' + id + '/' + kind + '.ipynb" download>Download .ipynb</a></span></div>';
    html += '<p class="nb-help">A form of Python that you do not know? Look it up in <a href="python.html">the Python you meet in this course</a>.</p>';
    if (kind === 'practice') html += '<p class="callout key"><span class="callout-title">This one is meant to be run</span>Reading a practice notebook teaches little. ' + (TBT.colab(id, kind) ? 'Open it in Colab, or download it and open it in Jupyter, and' : 'Download it, open it in Jupyter and') + ' replace each <code>raise NotImplementedError</code> with your own code until the check cells pass.</p>';
    (nbj.cells || []).forEach(function (c) {
      var src = Array.isArray(c.source) ? c.source.join('') : (c.source || '');
      if (c.cell_type === 'markdown') { html += '<div class="nb-cell nb-md">' + md(src) + '</div>'; return; }
      /* a cell may say what it is on its first line: code to read, code that only draws, or drawing helpers */
      var kind = /^# CORE\b/.test(src) ? 'core' : /^# PICTURE\b/.test(src) ? 'picture' : /^# DRAWING TOOLS\b/.test(src) ? 'tools' : '';
      var tag = { core: 'Read this code', picture: 'Picture only', tools: 'Drawing tools' }[kind];
      var pre = '<pre><code class="language-python">' + esc(src) + '</code></pre>';
      html += '<div class="nb-cell nb-code' + (kind ? ' is-' + kind : '') + '"><div class="gut" aria-hidden="true">' + (c.execution_count ? '[' + c.execution_count + ']' : '[ ]') + '</div><div class="nb-src">' + (tag ? '<span class="nb-kind">' + tag + '</span>' : '') +
        (kind === 'tools' ? '<details><summary>Helper code for the pictures. Run it once. You do not need to read it.</summary>' + pre + '</details>' : pre) + '</div>';
      (c.outputs || []).forEach(function (o) {
        if (o.output_type === 'stream') html += '<div class="nb-out">' + esc(Array.isArray(o.text) ? o.text.join('') : o.text) + '</div>';
        else if (o.output_type === 'error') html += '<div class="nb-out err">' + esc((o.traceback || []).join('\n').replace(/\u001b\[[0-9;]*m/g, '')) + '</div>';
        else if (o.data && o.data['image/png']) html += '<div class="nb-out"><img alt="Figure produced by the cell above" src="data:image/png;base64,' + o.data['image/png'] + '"></div>';
        else if (o.data && o.data['text/plain']) html += '<div class="nb-out">' + esc(Array.isArray(o.data['text/plain']) ? o.data['text/plain'].join('') : o.data['text/plain']) + '</div>';
      });
      html += '</div>';
    });
    root.innerHTML = html;
    TBT.highlightAll(root);
    TBT.math(root, true);
  }
  window.__TBT_NB = render;
  var s = document.createElement('script');
  s.src = 'notebooks/' + id + '/' + kind + '.js';
  s.onerror = function () { root.innerHTML = '<p class="empty">This notebook has not been built yet. From the course folder run <code>python3 tools/build_notebooks.py ' + id + '</code>.</p>'; };
  document.head.appendChild(s);
})();
