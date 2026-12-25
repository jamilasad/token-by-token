#!/usr/bin/env python3
"""Build the course notebooks.

Source of truth:  notebooks_src/<id>/lesson.py  and  notebooks_src/<id>/practice.py
written in "percent" format (cells start with `# %%`, markdown cells with `# %% [markdown]`).

For each week this writes, in notebooks/<id>/ :
    lesson.ipynb      executed, outputs embedded
    practice.ipynb    solutions removed, not executed
    solutions.ipynb   executed, outputs embedded
plus a .js copy of each one so that viewer.html can show it when the site is opened from disk.

In practice.py, wrap the part a learner must write in
        ### BEGIN SOLUTION
        ...
        ### END SOLUTION
The source file must run from top to bottom as it stands; that is what proves the solutions.

Usage:  python3 tools/build_notebooks.py [w17 w18 ...] [--force] [--no-exec]
"""
import ast, base64, contextlib, hashlib, io, json, linecache, os, re, shutil, subprocess, sys, tempfile, time, traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'notebooks_src')
OUT = os.path.join(ROOT, 'notebooks')
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from _slots import slot  # noqa: E402

TIME_WARN, TIME_LIMIT, MAX_TEXT = 75, 300, 6000


# ------------------------------------------------------------------ parsing
def parse(text):
    cells, cur = [], None
    for line in text.split('\n'):
        m = re.match(r'^# %%(.*)$', line)
        if m:
            if cur:
                cells.append(cur)
            rest = m.group(1).strip()
            if rest.startswith('[markdown]') or rest.startswith('[md]'):
                cur = {'type': 'markdown', 'lines': [], 'tags': []}
            else:
                cur = {'type': 'code', 'lines': [], 'tags': re.findall(r'"([\w-]+)"', rest) if 'tags' in rest else []}
            continue
        if cur is None:
            if not line.strip():
                continue
            cur = {'type': 'code', 'lines': [], 'tags': []}
        cur['lines'].append(line)
    if cur:
        cells.append(cur)
    out = []
    for c in cells:
        lines = c['lines']
        if c['type'] == 'markdown':
            lines = [re.sub(r'^# ?', '', l) if l.startswith('#') else l for l in lines]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if lines:
            out.append({'type': c['type'], 'source': '\n'.join(lines), 'tags': c['tags']})
    return out


def strip_solutions(src, keep):
    out, skipping = [], False
    for line in src.split('\n'):
        if re.match(r'\s*### BEGIN SOLUTION', line):
            if not keep:
                ind = re.match(r'\s*', line).group(0)
                out += [ind + '# YOUR CODE HERE', ind + 'raise NotImplementedError("Replace this line with your code.")']
                skipping = True
            continue
        if re.match(r'\s*### END SOLUTION', line):
            skipping = False
            continue
        if not skipping:
            out.append(line)
    return '\n'.join(out)


def strip_md_solutions(src, keep):
    if keep:
        return re.sub(r'<!-- (BEGIN|END) SOLUTION -->\n?', '', src)
    return re.sub(r'<!-- BEGIN SOLUTION -->.*?<!-- END SOLUTION -->', '*Write your answer here.*', src, flags=re.S)


def variant(cells, kind):
    out = []
    for c in cells:
        c = dict(c)
        if kind in ('practice', 'solutions'):
            keep = kind == 'solutions'
            c['source'] = strip_solutions(c['source'], keep) if c['type'] == 'code' else strip_md_solutions(c['source'], keep)
        out.append(c)
    return out


# ---------------------------------------------------------------- execution
def run_cells(cells):
    """Runs code cells in one namespace, like a kernel. Returns (ok, message)."""
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import warnings
    warnings.filterwarnings('ignore')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ns, n = {'__name__': '__main__'}, 0
    for c in cells:
        if c['type'] != 'code':
            continue
        n += 1
        c['execution_count'], outs, buf, err = n, [], io.StringIO(), io.StringIO()
        failed = None
        name = '<cell %d>' % n
        linecache.cache[name] = (len(c['source']), None, [l + '\n' for l in c['source'].split('\n')], name)   # so tracebacks show the source line
        try:
            tree = ast.parse(c['source'])
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                exec(compile(tree, '<cell %d>' % n, 'exec'), ns)
                val = eval(compile(last, '<cell %d>' % n, 'eval'), ns) if last is not None else None
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            failed, val = e, None
        text = buf.getvalue()
        if len(text) > MAX_TEXT:
            text = text[:MAX_TEXT] + '\n... (output shortened)\n'
        if text:
            outs.append({'output_type': 'stream', 'name': 'stdout', 'text': text})
        if failed is None and val is not None and type(val).__name__ != 'Generator':   # a trailing torch.manual_seed(0) is not worth showing
            r = repr(val)
            if len(r) > MAX_TEXT:
                r = r[:MAX_TEXT] + ' ...'
            outs.append({'output_type': 'execute_result', 'execution_count': n, 'metadata': {}, 'data': {'text/plain': r}})
        for num in plt.get_fignums():
            b = io.BytesIO()
            plt.figure(num).savefig(b, format='png', dpi=105, bbox_inches='tight', facecolor='white')
            outs.append({'output_type': 'display_data', 'metadata': {}, 'data': {'image/png': base64.b64encode(b.getvalue()).decode('ascii'), 'text/plain': '<Figure>'}})
        plt.close('all')
        if failed is not None:
            tb = traceback.format_exception(type(failed), failed, failed.__traceback__)
            tb = [l for l in tb if 'build_notebooks.py' not in l]
            outs.append({'output_type': 'error', 'ename': type(failed).__name__, 'evalue': str(failed), 'traceback': [''.join(tb).rstrip()]})
        c['outputs'] = outs
        if failed is not None and 'raises-exception' not in c['tags']:
            return False, 'cell %d raised %s: %s\n--- cell source ---\n%s\n--- traceback ---\n%s' % (n, type(failed).__name__, failed, c['source'], ''.join(tb))
    return True, ''


def child(path_in, path_out):
    cells = json.load(open(path_in))
    ok, msg = run_cells(cells)
    json.dump({'ok': ok, 'msg': msg, 'cells': cells}, open(path_out, 'w'))


def execute(cells, label):
    work = tempfile.mkdtemp(prefix='tbt-nb-')
    try:
        fin, fout = os.path.join(work, 'in.json'), os.path.join(work, 'out.json')
        json.dump(cells, open(fin, 'w'))
        env = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONHASHSEED='0')
        t0 = time.time()
        with slot('nb', 2):
            t0 = time.time()
            try:
                p = subprocess.run([sys.executable, os.path.abspath(__file__), '--child', fin, fout], cwd=work, env=env, capture_output=True, text=True, timeout=TIME_LIMIT)
            except subprocess.TimeoutExpired:
                return None, 'timed out after %d s (limit). Make the notebook lighter.' % TIME_LIMIT, TIME_LIMIT
        dt = time.time() - t0
        if not os.path.exists(fout):
            return None, 'kernel crashed:\n' + (p.stderr or '')[-3000:], dt
        res = json.load(open(fout))
        return (res['cells'] if res['ok'] else None), res['msg'], dt
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ writing
def to_ipynb(cells, title, src_hash):
    nb_cells = []
    for i, c in enumerate(cells):
        cid = hashlib.md5(('%d:%s' % (i, c['source'])).encode()).hexdigest()[:12]
        lines = c['source'].split('\n')
        source = [l + '\n' for l in lines[:-1]] + [lines[-1]]
        if c['type'] == 'markdown':
            nb_cells.append({'cell_type': 'markdown', 'id': cid, 'metadata': {}, 'source': source})
        else:
            meta = {'tags': c['tags']} if c.get('tags') else {}
            nb_cells.append({'cell_type': 'code', 'id': cid, 'metadata': meta, 'execution_count': c.get('execution_count'), 'outputs': c.get('outputs', []), 'source': source})
    return {'cells': nb_cells, 'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}, 'title': title, 'tbt': {'src_hash': src_hash}}}


def write(nb, wid, kind):
    d = os.path.join(OUT, wid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, kind + '.ipynb'), 'w') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')
    with open(os.path.join(d, kind + '.js'), 'w') as f:
        f.write('window.__TBT_NB && window.__TBT_NB(' + json.dumps(nb, ensure_ascii=False).replace('\u2028', '\\u2028').replace('\u2029', '\\u2029') + ');\n')


def fresh(wid, kind, h):
    p = os.path.join(OUT, wid, kind + '.ipynb')
    try:
        return json.load(open(p))['metadata']['tbt']['src_hash'] == h and os.path.exists(p[:-6] + '.js')
    except Exception:  # noqa: BLE001
        return False


def title_of(cells, fallback):
    for c in cells:
        if c['type'] == 'markdown':
            m = re.match(r'#\s+(.*)', c['source'])
            if m:
                return m.group(1).strip()
    return fallback


def build(wid, force, no_exec):
    problems = []
    for name in ('lesson', 'practice'):
        path = os.path.join(SRC, wid, name + '.py')
        if not os.path.exists(path):
            problems.append('%s/%s.py is missing' % (wid, name))
            continue
        text = open(path, encoding='utf-8').read()
        h = hashlib.md5((text + ('|noexec' if no_exec else '')).encode()).hexdigest()
        cells = parse(text)
        if not cells or cells[0]['type'] != 'markdown' or not cells[0]['source'].startswith('# '):
            problems.append('%s/%s.py must start with a markdown cell whose first line is a "# Title"' % (wid, name))
        nsol = text.count('### BEGIN SOLUTION')
        if name == 'practice' and nsol < 3:
            problems.append('%s/practice.py has %d solution blocks; at least 3 exercises are expected' % (wid, nsol))
        if name == 'practice' and nsol != text.count('### END SOLUTION'):
            problems.append('%s/practice.py has unbalanced BEGIN/END SOLUTION markers' % wid)
        kinds = ['lesson'] if name == 'lesson' else ['practice', 'solutions']
        if not force and all(fresh(wid, k, h) for k in kinds):
            print('  %s/%s: up to date' % (wid, name))
            continue
        title = title_of(cells, wid + ' ' + name)
        for kind in kinds:
            v = variant(cells, kind)
            if kind != 'practice' and not no_exec:
                done, msg, dt = execute(v, '%s/%s' % (wid, kind))
                if done is None:
                    problems.append('%s/%s failed after %.0f s: %s' % (wid, kind, dt, msg))
                    continue
                v = done
                note = '  (slow: aim for under %d s)' % TIME_WARN if dt > TIME_WARN else ''
                print('  %s/%s: executed in %.1f s%s' % (wid, kind, dt, note))
            else:
                print('  %s/%s: written' % (wid, kind))
            write(to_ipynb(v, title + (' (solutions)' if kind == 'solutions' else ''), h), wid, kind)
    return problems


def main():
    args = sys.argv[1:]
    if args and args[0] == '--child':
        child(args[1], args[2])
        return
    force, no_exec = '--force' in args, '--no-exec' in args
    ids = [a for a in args if not a.startswith('--')] or sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)) and not d.startswith(('_', '.')))
    problems = []
    for wid in ids:
        print(wid)
        problems += build(wid, force, no_exec)
    if problems:
        print('\nFAILED (%d):' % len(problems))
        for p in problems:
            print(' - ' + p)
        sys.exit(1)
    print('\nAll notebooks built.')


if __name__ == '__main__':
    main()
