// Turn GFM footnotes ([^id] + [^id]: text) into Tufte-style sidenotes.
//
// Output per footnote reference:
//   <label for="sn-…" class="sidenote-number">1</label>
//   <input type="checkbox" id="sn-…" class="margin-toggle">
//   <span class="sidenote"><span class="sidenote-num">1</span> …</span>
//
// Wide screens show the note in the right margin. Narrow screens hide it until
// the reader taps the number (the checkbox toggles it). No JavaScript needed.

import { visit, SKIP } from 'unist-util-visit';

const node = (hName, hProperties, extra = {}) => ({ type: 'sidenotePart', data: { hName, hProperties }, ...extra });

export default function remarkSidenotes() {
  return (tree) => {
    const defs = new Map();
    visit(tree, 'footnoteDefinition', (def, index, parent) => {
      defs.set(def.identifier, def);
      parent.children.splice(index, 1);
      return [SKIP, index];
    });
    if (defs.size === 0) return;

    let n = 0;
    visit(tree, 'footnoteReference', (ref, index, parent) => {
      const def = defs.get(ref.identifier);
      if (!def || index === undefined) return;
      n += 1;
      const id = `sn-${n}`;

      // A sidenote lives inside a <p>, so its paragraphs must become spans.
      const body = def.children.map((child) =>
        child.type === 'paragraph'
          ? { ...child, data: { hName: 'span', hProperties: { className: ['sidenote-p'] } } }
          : child,
      );
      const number = { type: 'text', value: String(n) };

      const parts = [
        node('label', { htmlFor: id, className: ['sidenote-number'], ariaLabel: `Note ${n}` }, { children: [number] }),
        node('input', { type: 'checkbox', id, className: ['margin-toggle'] }),
        node(
          'span',
          { className: ['sidenote'], role: 'note' },
          {
            children: [node('span', { className: ['sidenote-num'], ariaHidden: 'true' }, { children: [{ ...number }] }), ...body],
          },
        ),
      ];
      parent.children.splice(index, 1, ...parts);
      return [SKIP, index + parts.length];
    });
  };
}
