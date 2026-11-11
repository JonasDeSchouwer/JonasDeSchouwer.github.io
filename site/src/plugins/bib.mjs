// Load a BibTeX file and format its entries as hast nodes (author-year style).
//
// The same .bib file feeds the Typst paper and the blog post. We use the
// parser's *verbatim* mode and do the (small) LaTeX cleanup ourselves, because
// the normalizing mode always sentence-cases titles ("Mini{LLM}: Knowledge
// Distillation…" -> "MiniLLM: knowledge distillation…"), and we want titles
// exactly as written.

import fs from 'node:fs';
import { parseVerbatim } from '@retorquere/bibtex-parser/js';

/** Max authors listed in a reference before we cut to "et al.". */
const MAX_AUTHORS = 10;
const SHOWN_WHEN_CUT = 6;

const cache = new Map(); // absolute path -> { mtimeMs, entries: Map<key, Entry> }

/** Every .bib file loaded so far, so the dev server can watch them (see watch-bib.mjs). */
export const loadedBibFiles = new Set();
export const bibHooks = { onLoad: (/** @type {string} */ _path) => {} };

/**
 * Parse a .bib file once per modification time.
 * @returns {Map<string, {key: string, type: string, fields: Record<string, string>}>}
 */
export function loadBib(absPath) {
  if (!loadedBibFiles.has(absPath)) {
    loadedBibFiles.add(absPath);
    bibHooks.onLoad(absPath);
  }
  const { mtimeMs } = fs.statSync(absPath);
  const hit = cache.get(absPath);
  if (hit && hit.mtimeMs === mtimeMs) return hit.entries;

  const library = parseVerbatim(fs.readFileSync(absPath, 'utf8'));
  for (const err of library.errors) {
    console.warn(`[bib] ${absPath}: ${err.error ?? JSON.stringify(err)}`);
  }
  const entries = new Map(
    library.entries.map((e) => [
      e.key,
      { key: e.key, type: e.type, fields: Object.fromEntries(Object.entries(e.fields).map(([k, v]) => [k.toLowerCase(), v])) },
    ]),
  );
  cache.set(absPath, { mtimeMs, entries });
  return entries;
}

// ---------------------------------------------------------------------------
// LaTeX -> plain text (covers what research .bib files usually contain)
// ---------------------------------------------------------------------------

const ACCENTS = {
  "'": '́', '`': '̀', '^': '̂', '"': '̈', '~': '̃',
  '=': '̄', '.': '̇', u: '̆', v: '̌', H: '̋', c: '̧', k: '̨', r: '̊',
};
const SYMBOLS = { ss: 'ß', ae: 'æ', AE: 'Æ', oe: 'œ', OE: 'Œ', o: 'ø', O: 'Ø', aa: 'å', AA: 'Å', l: 'ł', L: 'Ł', i: 'ı', j: 'ȷ' };

export function delatex(s) {
  if (s == null) return undefined;
  let t = String(s);
  t = t.replace(/\\url\{([^}]*)\}/g, '$1');
  // Accents: \'e, \'{e}, {\'e}, \"{u}, \c{c}, \v s
  t = t.replace(/\\([`'^"~=.])\s*\{?\s*(\\?[A-Za-z])\s*\}?/g, (_, a, ch) => (ch.replace('\\', '') + ACCENTS[a]).normalize('NFC'));
  t = t.replace(/\\([uvHckr])\s*\{\s*(\\?[A-Za-z])\s*\}/g, (_, a, ch) => (ch.replace('\\', '') + ACCENTS[a]).normalize('NFC'));
  t = t.replace(/\\(ss|ae|AE|oe|OE|aa|AA|o|O|l|L|i|j)(?![A-Za-z])\s?/g, (_, n) => SYMBOLS[n]);
  // Formatting commands: keep their argument.
  t = t.replace(/\\(?:emph|textit|textbf|textsc|texttt|textrm|textsf|mathrm|mbox|text)\s*\{/g, '{');
  t = t.replace(/\\([&%$#_{}])/g, '$1');
  t = t.replace(/``|''/g, (q) => (q === '``' ? '“' : '”')).replace(/(^|[\s({])`/g, '$1‘').replace(/'/g, '’');
  t = t.replace(/---/g, '—').replace(/--/g, '–').replace(/~/g, ' ');
  t = t.replace(/\\[A-Za-z]+\s*/g, ''); // unknown commands: drop the command, keep text
  t = t.replace(/[{}]/g, '');
  return t.replace(/\s+/g, ' ').trim();
}

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

/** Split on a separator, but only at brace depth 0. */
function splitTopLevel(s, re) {
  const out = [];
  let depth = 0;
  let last = 0;
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '{') depth++;
    else if (s[i] === '}') depth--;
    else if (depth === 0) {
      re.lastIndex = i;
      const m = re.exec(s);
      if (m && m.index === i) {
        out.push(s.slice(last, i));
        last = i + m[0].length;
        i = last - 1;
      }
    }
  }
  out.push(s.slice(last));
  return out.map((x) => x.trim()).filter(Boolean);
}

/**
 * @returns {{ creators: {last: string, full: string}[], others: boolean }}
 */
function parseNames(raw) {
  if (!raw) return { creators: [], others: false };
  const parts = splitTopLevel(raw, /\s+and\s+/y);
  let others = false;
  const creators = [];
  for (const p of parts) {
    if (p === 'others') {
      others = true;
      continue;
    }
    // "{Thinking Machines Lab}": an organization, never split.
    if (/^\{.*\}$/.test(p) && splitTopLevel(p.slice(1, -1), /\s+and\s+/y).length === 1 && !p.slice(1, -1).includes('{')) {
      const name = delatex(p);
      creators.push({ last: name, full: name });
      continue;
    }
    const commas = splitTopLevel(p, /,/y);
    let first, last;
    if (commas.length >= 2) {
      [last, first] = [commas[0], commas.slice(1).reverse().join(' ')];
    } else {
      const words = splitTopLevel(p, /\s+/y);
      // von-part: first lowercase word starts the last name (e.g. "Ludwig van Beethoven")
      let i = words.findIndex((w, j) => j > 0 && j < words.length - 1 && /^[a-z]/.test(w));
      if (i < 0) i = words.length - 1;
      first = words.slice(0, i).join(' ');
      last = words.slice(i).join(' ');
    }
    last = delatex(last);
    first = delatex(first ?? '');
    creators.push({ last, full: first ? `${first} ${last}` : last });
  }
  return { creators, others };
}

const names = (entry) => parseNames(entry.fields.author ?? entry.fields.editor);
const field = (entry, name) => delatex(entry.fields[name]) || undefined;

/** "Gu et al.", "Lu & Thinking Machines Lab", "Bishop". */
export function authorLabel(entry) {
  const { creators: cs, others } = names(entry);
  if (cs.length === 0) return entry.key;
  if (cs.length === 1 && !others) return cs[0].last;
  if (cs.length === 2 && !others) return `${cs[0].last} & ${cs[1].last}`;
  return `${cs[0].last} et al.`;
}

export const year = (entry) => field(entry, 'year') ?? 'n.d.';

function authorList(entry) {
  const { creators, others } = names(entry);
  const n = creators.map((c) => c.full);
  if (n.length === 0) return '';
  if (others || n.length > MAX_AUTHORS) return `${n.slice(0, others ? n.length : SHOWN_WHEN_CUT).join(', ')}, et al.`;
  if (n.length === 1) return n[0];
  if (n.length === 2) return `${n[0]} and ${n[1]}`;
  return `${n.slice(0, -1).join(', ')}, and ${n.at(-1)}`;
}

// ---------------------------------------------------------------------------
// Venue and link
// ---------------------------------------------------------------------------

const ARXIV_IN_TEXT = /arXiv[:\s]*(\d{4}\.\d{4,5})(v\d+)?/i;

function arxivId(entry) {
  const eprint = field(entry, 'eprint');
  const prefix = field(entry, 'archiveprefix') ?? field(entry, 'eprinttype');
  if (eprint && (!prefix || /arxiv/i.test(prefix))) return eprint;
  for (const name of ['journal', 'howpublished']) {
    const m = field(entry, name)?.match(ARXIV_IN_TEXT);
    if (m) return m[1];
  }
  return undefined;
}

function venue(entry) {
  const journal = field(entry, 'journal');
  if (journal && ARXIV_IN_TEXT.test(journal)) return 'arXiv preprint';
  const name =
    field(entry, 'booktitle') ??
    journal ??
    field(entry, 'howpublished')?.replace(/,?\s*https?:\/\/\S+/, '') ??
    field(entry, 'publisher') ??
    field(entry, 'institution') ??
    field(entry, 'school') ??
    field(entry, 'organization');
  const vol = journal ? field(entry, 'volume') : undefined;
  const num = field(entry, 'number');
  const pages = field(entry, 'pages');
  const details = [vol && num ? `${vol}(${num})` : (vol ?? num), pages].filter(Boolean).join(', ');
  return [name, details].filter(Boolean).join(' ');
}

const hostname = (url) => {
  try {
    return new URL(url).hostname.replace(/^www\./, '');
  } catch {
    return 'link';
  }
};

/** [{ href, label }] links for an entry, most useful first. */
function links(entry) {
  const out = [];
  const id = arxivId(entry);
  const url = field(entry, 'url') ?? field(entry, 'howpublished')?.match(/https?:\/\/\S+/)?.[0];
  const doi = field(entry, 'doi');
  if (id) out.push({ href: `https://arxiv.org/abs/${id}`, label: `arXiv:${id}` });
  else if (doi) out.push({ href: `https://doi.org/${doi}`, label: `doi:${doi}` });
  else if (url) out.push({ href: url, label: hostname(url) });
  return out;
}

// ---------------------------------------------------------------------------
// hast helpers and the formatted reference
// ---------------------------------------------------------------------------

export const text = (value) => ({ type: 'text', value });
export const el = (tagName, properties = {}, children = []) => ({
  type: 'element',
  tagName,
  properties,
  children: children.map((c) => (typeof c === 'string' ? text(c) : c)),
});

/** hast children for one bibliography entry. */
export function formatReference(entry, yearLabel = year(entry)) {
  const title = field(entry, 'title') ?? entry.key;
  const v = venue(entry);
  const parts = [
    el('span', { className: ['ref-authors'] }, [authorList(entry)]),
    ` (${yearLabel}). `,
    el('span', { className: ['ref-title'] }, [/[.?!]$/.test(title) ? title : `${title}.`]),
    ' ',
  ];
  if (v) parts.push(el('em', { className: ['ref-venue'] }, [v]), '. ');
  for (const { href, label } of links(entry)) {
    parts.push(el('a', { href, className: ['ref-link'] }, [label]), ' ');
  }
  return parts;
}
