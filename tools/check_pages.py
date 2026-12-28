#!/usr/bin/env python3
"""Open pages in headless Chrome in self-test mode and report anything broken.

Self-test mode (?selftest=1) makes each page exercise every control, pointer path and a few
seconds of animation of every figure, then publish the script errors it collected.
On top of that this tool checks, from the files on disk: local links and assets exist, lesson
ids match the curriculum, lessons carry no external links (those live in curriculum.js),
lessons are long enough, and each lesson's three notebooks have been built.

Usage:  python3 tools/check_pages.py [lessons/w17-self-attention.html ...] [--static]
        (no arguments: every page of the site;  --static: skip the browser)
"""
import html, json, os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from _slots import slot  # noqa: E402

CHROME = [p for p in ('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/Applications/Chromium.app/Contents/MacOS/Chromium',
                      '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser') if os.path.exists(p)]
MIN_WORDS = 1500


def curriculum():
    text = open(os.path.join(ROOT, 'assets/js/curriculum.js'), encoding='utf-8').read()
    return dict(re.findall(r"W\('(\w+)',\s*\d+,\s*'([\w-]+)'", text))


def static_checks(path, cur):
    errs, warns = [], []
    text = open(path, encoding='utf-8').read()
    rel = os.path.relpath(path, ROOT)
    here = os.path.dirname(path)
    markup = re.sub(r'(<script(?![^>]*\bsrc=)[^>]*>).*?(</script>)', r'\1\2', text, flags=re.S)   # ignore strings inside inline scripts
    for m in re.finditer(r'(?:href|src)="([^"#?][^"]*)"', markup):
        url = m.group(1)
        if re.match(r'^(https?:|mailto:|data:|javascript:)', url):
            continue
        target = os.path.normpath(os.path.join(here, url.split('#')[0].split('?')[0]))
        if not os.path.exists(target):
            errs.append('broken local link: ' + url)
    if rel.startswith('lessons' + os.sep):
        m = re.search(r'<body[^>]*data-id="(\w+)"', text)
        wid = m.group(1) if m else None
        if not wid or wid not in cur:
            errs.append('body data-id is missing or not in curriculum.js')
        elif cur[wid] + '.html' != os.path.basename(path):
            errs.append('file name should be %s.html for id %s' % (cur[wid], wid))
        else:
            for k in ('lesson', 'practice', 'solutions'):
                if not os.path.exists(os.path.join(ROOT, 'notebooks', wid, k + '.ipynb')):
                    errs.append('notebook not built: notebooks/%s/%s.ipynb (run tools/build_notebooks.py %s)' % (wid, k, wid))
        own = re.sub(r'<!-- share:start.*?<!-- share:end -->', '', text, flags=re.S)   # the page's own address, written by tools/build_meta.py
        if re.search(r'href="https?:', own):
            errs.append('external link in a lesson page: put sources in curriculum.js instead')
        art = re.search(r'<article[^>]*>(.*?)</article>', text, flags=re.S)
        body = re.sub(r'<(script|style|pre)[^>]*>.*?</\1>', ' ', art.group(1) if art else '', flags=re.S)
        words = len(re.sub(r'<[^>]+>', ' ', body).split())
        if words < MIN_WORDS:
            warns.append('only %d words of prose (aim for %d or more)' % (words, MIN_WORDS))
        for need, label in (('class="lesson-head"', 'header.lesson-head'), ('id="checkpoint"', 'section#checkpoint'), ('class="recap"', 'section.recap'),
                            ('class="objectives"', 'ul.objectives'), ('callout research', 'research lens'), ('callout industry', 'industry lens')):
            if need not in text:
                errs.append('missing ' + label)
        if re.search(r'(?<![\\$])\$[^$\n]{1,60}\$', re.sub(r'<(script|pre|code)[^>]*>.*?</\1>', '', text, flags=re.S)):
            warns.append('found $...$ in page text: lesson pages use \\( \\) and \\[ \\] for math')
    return errs, warns


def browser_check(path, extra=''):
    if not CHROME:
        return ['Chrome not found; browser checks skipped'], {}
    prof = os.path.join(ROOT, 'tools', '.cache', 'chrome-%d' % os.getpid())
    os.makedirs(prof, exist_ok=True)
    url = 'file://' + path.replace(' ', '%20') + '?selftest=1' + extra
    try:
        with slot('chrome', 2):
            p = subprocess.run([CHROME[0], '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check', '--disable-extensions',
                                '--hide-scrollbars', '--window-size=1280,1800', '--user-data-dir=' + prof, '--virtual-time-budget=20000', '--dump-dom', url],
                               capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return ['browser timed out'], {}
    finally:
        shutil.rmtree(prof, ignore_errors=True)
    m = re.search(r'<html[^>]*>', p.stdout)
    tag = m.group(0) if m else ''
    if 'data-selftest="done"' not in tag:
        return ['self-test did not finish (a script probably stopped the page): ' + (p.stderr.strip().split('\n')[-1][:200] if p.stderr else '')], {}
    em = re.search(r'data-errors="([^"]*)"', tag)
    errs = json.loads(html.unescape(em.group(1))) if em else []
    info = {'stages': (re.search(r'data-stages="(\d+)"', tag) or [0, '0'])[1], 'math': (re.search(r'data-math="(\w+)"', tag) or [0, '?'])[1]}
    return errs, info


def main():
    if '--help' in sys.argv or '-h' in sys.argv:   # print the text at the top and start nothing
        print(__doc__); return
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    static_only = '--static' in sys.argv
    cur = curriculum()
    if args:
        files = [os.path.abspath(a) for a in args]
    else:
        files = sorted(os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.endswith('.html') and f != '404.html')
        files += sorted(os.path.join(ROOT, 'lessons', f) for f in os.listdir(os.path.join(ROOT, 'lessons')) if f.endswith('.html'))
    bad = 0
    for f in files:
        rel = os.path.relpath(f, ROOT)
        if not os.path.exists(f):
            print('FAIL  %s\n      file not found' % rel)
            bad += 1
            continue
        errs, warns = static_checks(f, cur)
        info = {}
        if not static_only:
            extra = '&nb=w17/lesson' if rel == 'viewer.html' else ''
            berrs, info = browser_check(f, extra)
            errs += berrs
        status = 'FAIL' if errs else 'ok  '
        bad += 1 if errs else 0
        print('%s  %s%s' % (status, rel, ('   [figures: %s, math: %s]' % (info.get('stages'), info.get('math'))) if info else ''))
        for e in errs:
            print('      ERROR  ' + str(e)[:600])
        for w in warns:
            print('      warn   ' + w)
    print('\n%d page(s) checked, %d failing.' % (len(files), bad))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
