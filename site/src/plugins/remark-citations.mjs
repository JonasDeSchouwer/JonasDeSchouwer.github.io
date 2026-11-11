// Pandoc-style citations from a BibTeX file.
//
//   [@gu2024minillm]                    -> (Gu et al., 2024)
//   [@gu2024minillm; @agarwal2024gkd]   -> (Gu et al., 2024; Agarwal et al., 2024)
//   @gu2024minillm                      -> Gu et al. (2024)        (only if the key exists)
//
// The .bib file is set per post in frontmatter, relative to the post file:
//   bibliography: ../path/to/refs.bib
//
// Each citation links to its entry in a "References" section that this plugin
// appends to the end of the document. Only cited entries are listed, sorted by
// author label and year. Equal labels in the same year get a/b suffixes.

import path from 'node:path';
import { visit, SKIP } from 'unist-util-visit';
import { loadBib, formatReference, authorLabel, year, el, text } from './bib.mjs';

const KEY = String.raw`[A-Za-z][\w.:\-]*\w`;
const CITE_RE = new RegExp(
  String.raw`\[(@${KEY}(?:\s*;\s*@${KEY})*)\]` + // [1] parenthetical group
    String.raw`|(?<![\w@.])@(${KEY})`, // [2] narrative
  'g',
);

/** mdast node that remark-rehype turns into the given hast element. */
const hastNode = (hast) => ({
  type: 'citation',
  data: { hName: hast.tagName, hProperties: hast.properties, hChildren: hast.children },
});

export default function remarkCitations() {
  return (tree, file) => {
    const fm = file.data.astro?.frontmatter ?? {};
    if (!fm.bibliography) return;
    const bibPath = path.resolve(path.dirname(file.path), fm.bibliography);
    const bib = loadBib(bibPath);

    const isSkipped = (parent) => parent && (parent.type === 'link' || parent.type === 'linkReference');

    // Pass 1: find cited keys, in order of first use.
    const cited = new Set();
    visit(tree, 'text', (node, _i, parent) => {
      if (isSkipped(parent)) return;
      for (const m of node.value.matchAll(CITE_RE)) {
        if (m[1]) for (const k of m[1].split(';')) cited.add(k.trim().slice(1));
        else if (bib.has(m[2])) cited.add(m[2]);
      }
    });
    if (cited.size === 0) return;

    for (const key of cited) {
      if (!bib.has(key)) file.message(`Unknown citation key "${key}" (not in ${fm.bibliography})`);
    }
    const keys = [...cited].filter((k) => bib.has(k));

    // Disambiguate equal "Label, Year" pairs with a, b, c, ... (in sorted order).
    const sortKey = (k) => `${authorLabel(bib.get(k))}\u0000${year(bib.get(k))}\u0000${k}`.toLowerCase();
    keys.sort((a, b) => sortKey(a).localeCompare(sortKey(b)));
    const yearLabel = new Map();
    const groups = new Map();
    for (const k of keys) {
      const g = `${authorLabel(bib.get(k))}|${year(bib.get(k))}`;
      groups.set(g, [...(groups.get(g) ?? []), k]);
    }
    for (const ks of groups.values()) {
      ks.forEach((k, i) => yearLabel.set(k, year(bib.get(k)) + (ks.length > 1 ? String.fromCharCode(97 + i) : '')));
    }

    const cite = (key, narrative) => {
      const entry = bib.get(key);
      if (!entry) return el('span', { className: ['cite', 'cite-missing'], title: 'Unknown citation key' }, [`?${key}`]);
      const label = narrative
        ? `${authorLabel(entry)} (${yearLabel.get(key)})`
        : `${authorLabel(entry)}, ${yearLabel.get(key)}`;
      return el('a', { className: ['cite'], href: `#ref-${key}`, dataRef: key }, [label]);
    };

    // Pass 2: replace citation text with links.
    visit(tree, 'text', (node, index, parent) => {
      if (isSkipped(parent) || index === undefined) return;
      const out = [];
      let last = 0;
      for (const m of node.value.matchAll(CITE_RE)) {
        let hast;
        if (m[1]) {
          const items = m[1].split(';').map((k) => cite(k.trim().slice(1), false));
          const children = ['('];
          items.forEach((item, i) => children.push(...(i ? ['; ', item] : [item])));
          children.push(')');
          hast = el('span', { className: ['cite-group'] }, children);
        } else if (bib.has(m[2])) {
          hast = cite(m[2], true);
        } else continue;
        if (m.index > last) out.push(text(node.value.slice(last, m.index)));
        out.push(hastNode(hast));
        last = m.index + m[0].length;
      }
      if (out.length === 0) return;
      if (last < node.value.length) out.push(text(node.value.slice(last)));
      parent.children.splice(index, 1, ...out);
      return [SKIP, index + out.length];
    });

    // Append the reference list.
    tree.children.push(
      { type: 'heading', depth: 2, children: [text('References')] },
      hastNode(
        el(
          'ol',
          { className: ['references'] },
          keys.map((k) => el('li', { id: `ref-${k}` }, formatReference(bib.get(k), yearLabel.get(k)))),
        ),
      ),
    );
  };
}
