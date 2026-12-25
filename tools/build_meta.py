#!/usr/bin/env python3
"""Write the sharing tags and the sitemap for the published site.

Reads the publishing settings in assets/js/curriculum.js (`repo`, and `url` if the site has its own
domain). For every page it writes a block of tags in <head> (canonical address, title, description
and the sharing image that chat apps and social sites show for a link), and it writes sitemap.xml.
Run it again after adding a page or changing a title or description. With no `repo` and no `url`
it removes the tags and the sitemap, so that a copy used only from disk carries no web address.

Usage:  python3 tools/build_meta.py
"""
import os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, END = '<!-- share:start (written by tools/build_meta.py) -->', '<!-- share:end -->'
SKIP = {'404.html', 'viewer.html'}


def settings():
    text = open(os.path.join(ROOT, 'assets/js/curriculum.js'), encoding='utf-8').read()
    def get(key):
        m = re.search(r"\b%s:\s*'([^']*)'" % key, text)
        return m.group(1).strip() if m else ''
    url, repo = get('url'), get('repo')
    if not url and '/' in repo:
        owner, name = repo.split('/', 1)
        url = 'https://%s.github.io/%s/' % (owner.lower(), name)
    return (url.rstrip('/') + '/') if url else ''


def block(base, rel, title, desc, kind):
    loc = base + ('' if rel == 'index.html' else rel)
    q = lambda s: s.replace('"', '&quot;')
    lines = [START,
             '<link rel="canonical" href="%s">' % loc,
             '<meta property="og:site_name" content="Token by Token">',
             '<meta property="og:type" content="%s">' % kind,
             '<meta property="og:title" content="%s">' % q(title),
             '<meta property="og:description" content="%s">' % q(desc),
             '<meta property="og:url" content="%s">' % loc,
             '<meta property="og:image" content="%sassets/share.png">' % base,
             '<meta property="og:image:width" content="1200">',
             '<meta property="og:image:height" content="630">',
             '<meta property="og:image:alt" content="Token by Token: learn large language models, token by token.">',
             '<meta name="twitter:card" content="summary_large_image">',
             END]
    return '\n'.join(lines) + '\n', loc


def main():
    base = settings()
    pages = sorted(f for f in os.listdir(ROOT) if f.endswith('.html') and f not in SKIP)
    pages += sorted('lessons/' + f for f in os.listdir(os.path.join(ROOT, 'lessons')) if f.endswith('.html'))
    locs, changed = [], 0
    for rel in pages:
        path = os.path.join(ROOT, rel)
        text = old = open(path, encoding='utf-8').read()
        text = re.sub(re.escape(START) + r'.*?' + re.escape(END) + r'\n?', '', text, flags=re.S)
        if base:
            t = re.search(r'<title>(.*?)</title>', text, flags=re.S)
            d = re.search(r'<meta name="description" content="([^"]*)"', text)
            if not t or not d:
                print('skipped (no title or description): ' + rel)
                continue
            tags, loc = block(base, rel, t.group(1).strip(), d.group(1).strip(), 'article' if rel.startswith('lessons/') else 'website')
            anchor = text.find('<link rel="stylesheet"')
            if anchor < 0:
                print('skipped (no stylesheet link to anchor on): ' + rel)
                continue
            text = text[:anchor] + tags + text[anchor:]
            locs.append(loc)
        if text != old:
            open(path, 'w', encoding='utf-8').write(text)
            changed += 1
    sm = os.path.join(ROOT, 'sitemap.xml')
    if base:
        with open(sm, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n')
            for loc in locs:
                f.write('  <url><loc>%s</loc></url>\n' % loc)
            f.write('</urlset>\n')
        print('%d pages tagged for %s (%d files changed); sitemap.xml lists %d addresses.' % (len(locs), base, changed, len(locs)))
    else:
        if os.path.exists(sm):
            os.remove(sm)
        print('No repository or address is set: sharing tags and sitemap removed (%d files changed).' % changed)


if __name__ == '__main__':
    main()
