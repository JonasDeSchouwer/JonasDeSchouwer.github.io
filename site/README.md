# Astro site

The new site, built with [Astro](https://astro.build) and MDX. The Jekyll site at the
repository root is still the live site; Jekyll ignores this folder (`exclude: site` in
`_config.yml`).

## Commands

Run from the repository root (pixi provides Node.js and pnpm):

| Command                  | Action                                              |
| ------------------------ | --------------------------------------------------- |
| `pixi run site-dev`      | Dev server at <http://localhost:4321>, live reload  |
| `pixi run site-build`    | Static build into `site/dist/`                      |
| `pixi run site-preview`  | Serve `site/dist/` locally                          |

Type-check with `pixi run site-check`.

## Writing a post

One folder per post, with its figures next to it:

```
src/content/blog/<slug>/index.mdx   -> /blog/<slug>/
src/content/blog/<slug>/figure.png
```

Frontmatter (schema in `src/content.config.ts`):

```yaml
title: …
description: One or two sentences. *Italics* work.
date: 2026-10-22
bibliography: ../path/to/refs.bib   # relative to the post file (optional)
citeKey: lastname2026short          # for the "Cite this post" BibTeX (optional)
draft: true                         # hidden in production builds (optional)
```

### Syntax

| Write                                   | Get                                                          |
| --------------------------------------- | ------------------------------------------------------------ |
| `$$x^2$$` inside a sentence             | Inline math (KaTeX, rendered at build time)                  |
| `$$` on its own lines                   | Display math. Wide equations extend into the margin.         |
| `[@key]`, `[@a; @b]`                    | (Author, Year) citation with a hover preview                 |
| `@key`                                  | Author (Year), narrative citation                            |
| `[^id]` + `[^id]: text`                 | Numbered sidenote in the right margin (tap to open on phones) |
| `<Figure src={img} alt="…">caption</Figure>` | Figure; add `wide` to use the margin width too          |
| `<FigureRow>…</FigureRow>`              | Figures side by side (wide by default)                       |
| `<Note title="…">…</Note>`              | Callout box                                                  |
| `<Quiz id="…" questions={[…]}>answer</Quiz>` | Multiple-choice quiz with a reveal button               |

Import images at the top of the MDX file (`import plot from './plot.png'`). Astro
converts PNG/JPEG to responsive WebP. SVGs are served as they are. The components need
no import; `src/pages/blog/[...slug].astro` provides them.

The reference list is generated at the end of the post from the cited keys only.
`src/plugins/bib.mjs` formats it; `src/plugins/remark-citations.mjs` handles the
citation syntax; `src/plugins/remark-sidenotes.mjs` turns footnotes into sidenotes. In
`pixi run site-dev`, saving the `.bib` file reloads the post.

MDX differs from kramdown in a few places: no `{:.class}` or `{#id}` attributes, use
`{/* … */}` for comments, and `{` `}` outside math and code start a JS expression.

## Layout

`src/styles/global.css` holds the design tokens (colors, fonts, column widths) and the
site chrome; `src/styles/post.css` holds the post layout:

- ≥ 1280 px: contents list | text (680 px) | sidenotes
- 1024–1279 px: text | sidenotes; the contents list folds into the article
- < 1024 px: one column; sidenotes open on tap

## Deploying (not set up yet)

The custom domain is in `../CNAME`. To switch the live site to this build: copy
`../CNAME` to `public/CNAME`, then publish `site/dist/` with GitHub Actions
(`withastro/action` with `path: site`) and set *Settings → Pages → Source* to
*GitHub Actions*.
