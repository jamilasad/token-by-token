# Publishing Token by Token

This puts the course on the web for free: the site on GitHub Pages, and every notebook one click
away from running in Google Colab. The course is a folder of plain files with no server behind it,
so there is nothing to build and nothing to keep running.

The course is published from the repository `jamilasad/token-by-token` at
https://jamilasad.github.io/token-by-token/ . The steps below record how that was set up, and how to
do it again for a copy.

## Decide first

| Decision | Where it lives | Default that is in place |
|---|---|---|
| Who owns the copyright | first line of `LICENSE.md` | the GitHub account name; replace it with your name or organization if you prefer |
| License for the writing | `LICENSE.md` | CC BY-NC-SA 4.0: free to share and adapt with credit, not for commercial use, same license for adaptations |
| License for the code | `LICENSE.md` | MIT |
| "Beta" tag beside the title | `stage` in `assets/js/curriculum.js` | `'beta'`; set it to `''` to remove the tag |

The non-commercial default is the cautious choice, because a license can be loosened later and
cannot be tightened for copies people already hold. If you want others to be able to reuse the
lessons commercially, change it to CC BY 4.0 before the first release. This is not legal advice.

Two more things worth doing before a public launch:

- Check that the name "Token by Token" is free to use for a course, and for a domain if you want one.
- The lessons pass every automated check, and nobody has yet read all sixty end to end. The beta
  tag says so honestly. Remove it after a full read-through.

## Publish

1. **Keep the folder somewhere permanent.** Publishing works from a Git repository, so the course
   folder has to live in a place that will not be cleaned up.

2. **Create an empty public repository** on GitHub, for example `token-by-token`. Do not add a
   README or a license there: the folder already has both. It has to be public for Colab to open the
   notebooks and for free GitHub Pages.

3. **Name the repository in the course settings.** In `assets/js/curriculum.js`, set

   ```js
   repo: 'your-name/token-by-token',
   ```

   This one line switches on the "Open in Colab" link on every notebook, the Colab note on the
   Setup page, and the "Report a problem" link in the footer. Leave `path` empty when the course is
   the root of the repository.

4. **Put your name in `LICENSE.md`.**

5. **Write the sharing tags and run the checks once more.**

   ```bash
   python3 tools/build_meta.py
   python3 tools/build_notebooks.py
   python3 tools/check_pages.py
   ```

   The first writes each page's address, title, description and sharing image into its head, and
   writes `sitemap.xml`. The second should end with "All notebooks built." and the third with
   "0 failing."

6. **Commit and push.** From the course folder:

   ```bash
   git init -b main
   git add .
   git commit -m "Token by Token: first public version"
   git remote add origin https://github.com/your-name/token-by-token.git
   git push -u origin main
   ```

7. **Switch on GitHub Pages.** In the repository on GitHub: Settings, then Pages. Under "Build and
   deployment" choose the source "Deploy from a branch", the branch `main` and the folder `/ (root)`,
   and save. After a minute or two the course is at `https://your-name.github.io/token-by-token/`.
   (GitHub renames these menus from time to time; look for the Pages settings of the repository.)

8. **Test what a learner will do.**
   - Open the site, then a lesson, and move a figure.
   - Under "Notebooks for this week" choose "Open in Colab" for the lesson notebook, then
     Runtime, Run all. It should finish in about a minute with no errors.
   - Do the same for one practice notebook: the first check cell should fail with
     `NotImplementedError` until the exercise is solved. That is the intended behavior.
   - Open the site on a phone.

## Updating the course

Edit, rebuild, check, commit, push. GitHub Pages republishes by itself within a minute or two.
After adding a page or changing a title or description, run `python3 tools/build_meta.py` as well.

```bash
python3 tools/build_notebooks.py w17
python3 tools/check_pages.py lessons/w17-self-attention.html
git add . && git commit -m "Week 17: clearer attention figure" && git push
```

Colab always opens the version of a notebook that is on the `main` branch.

## What learners should know

- **Progress** (ticks, quiz scores, chosen path) is kept in the learner's own browser and nowhere
  else. It does not follow them to another device; the Setup page has export and import buttons.
- **Colab** needs a Google account. Work is kept only if the learner uses "Save a copy in Drive".
- **Privacy.** The site sets no cookies, loads nothing from other sites and has no analytics. The
  host (GitHub) sees ordinary web requests, as with any website.
- **Offline.** Anyone can download the repository as a zip, open `index.html` and use the whole
  course without a connection.

## Files that exist for publishing

| File | Why |
|---|---|
| `.nojekyll` | tells GitHub Pages to serve the files as they are, without its site generator |
| `404.html` | shown for a missing address; links back to the roadmap |
| `.gitignore` | keeps the local Python environment and scratch files out of the repository |
| `LICENSE.md` | the license terms |
| `assets/favicon.svg` | the icon in the browser tab |
| `assets/share.png` | the picture chat apps and social sites show for a link to the course |
| `sitemap.xml` | the list of pages, for search engines; written by `tools/build_meta.py` |

## Other hosts

Cloudflare Pages and Netlify work the same way: connect the GitHub repository, leave the
build command empty and set the output folder to the repository root. Keep the GitHub repository
public either way, because the Colab links read from it.

## Not set up

- **A custom domain.** Add it in the Pages settings; GitHub then creates a `CNAME` file in the repository.
- **Search listing.** `sitemap.xml` exists, and nothing has been submitted to a search engine. A
  `robots.txt` only works at the top of a domain, so it is left out while the site lives under
  `github.io/token-by-token/`; add one if the course moves to its own domain.
- **Python inside the browser.** Running the first nine weeks with no account at all is possible
  with JupyterLite, but it is not included.
- **Hosted models.** The notebooks train their own small models. Nothing in the course calls a paid
  model service.
