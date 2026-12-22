// A deliberately small Markdown subset, rendered to DOM nodes.
//
// Memory bodies are untrusted, so nothing here produces HTML text: every
// construct becomes createElement + text nodes, and anything outside the
// subset stays literal text. Supported: paragraphs, ATX headings (shown one
// level down so a memory cannot out-shout the page), - / * / 1. lists,
// > quotes, ``` fences, `code`, **bold**, *em* / _em_, and [text](url) for
// http(s) URLs only (other schemes, javascript: included, stay text).
//
// Bodies are about code, so a single * or _ counts only around whole words
// (`standsAlone`): ENGRAMDB_DATA_DIR and *.rs keep every character. A ** is
// rarely anything but bold, so it counts unless it is a glob's or an
// expression's (`isBold`): src/** and x**2 keep theirs.

import { h } from './dom.js';

const BEFORE = /[\s([{"'“‘\u2013\u2014-]/;
const AFTER = /[\s)\]}"'”’.,;:!?\u2013\u2014-]/;

/**
 * Whether the emphasis `marked` (its marks included) at `at` in `text` is
 * emphasis and not part of a name, a glob or an expression: nothing but
 * space, a quote, a bracket or a dash before it, the same or punctuation
 * after it, and content that neither starts with a dot nor starts or ends
 * with a space. Stricter than CommonMark, which reads two globs in one
 * sentence as emphasis.
 */
function standsAlone(text, at, marked, content) {
  const end = at + marked.length;
  return (at === 0 || BEFORE.test(text[at - 1])) && (end === text.length || AFTER.test(text[end])) && !/^[\s.]|\s$/.test(content);
}

/**
 * Whether the `**` pair `marked` at `at` in `text` is bold. Not when its
 * content starts or ends with a space or ends in an opening bracket
 * (`f(**a) and g(**b)`), when it sits inside one word or expression
 * (`x**2 + (y)**2`) or among arguments (`f(**a,**b)`), or when a slash says that both marks are path segments:
 * on the two sides of one mark (`a/**` + `/b`), or on the path side of each
 * (`src/**,tests/**`).
 */
function isBold(text, at, marked, content) {
  const before = text[at - 1] || '';
  const after = text[at + marked.length] || '';
  if (/^\s|[\s([{]$/.test(content)) return false;
  if (/[\w)\]}]/.test(before) && /[\w([{]/.test(after)) return false;
  if (/[([{,]/.test(before) && /,$/.test(content) && /\w/.test(after)) return false;
  const pre = before === '/';
  const post = after === '/';
  const lead = content.startsWith('/');
  const trail = content.endsWith('/');
  return !((pre && (lead || trail)) || (post && (lead || trail)) || (lead && trail));
}

function inline(text) {
  const out = [];
  // Order matters: code spans first, so their content is never re-parsed.
  const re = /(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)|\*\*([^*]+)\*\*|\*([^*\s][^*]*)\*|_([^_\s][^_]*)_|\[([^\]]+)\]\(([^)\s]+)\)/g;
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    const emphasis = m[3] ?? m[4] ?? m[5];
    if (emphasis !== undefined && !(m[3] !== undefined ? isBold : standsAlone)(text, m.index, m[0], emphasis)) {
      // Plain text: go on right after its opening mark.
      re.lastIndex = m.index + (m[3] !== undefined ? 2 : 1);
      continue;
    }
    if (m.index > last) out.push(text.slice(last, m.index));
    if (m[1]) out.push(h('code', null, m[2]));
    else if (m[3] !== undefined) out.push(h('strong', null, ...inline(m[3])));
    else if (m[4] !== undefined) out.push(h('em', null, ...inline(m[4])));
    else if (m[5] !== undefined) out.push(h('em', null, ...inline(m[5])));
    else if (m[6] !== undefined) {
      const url = safeUrl(m[7]);
      out.push(url ? h('a', { href: url, rel: 'noopener noreferrer', target: '_blank' }, m[6]) : m[0]);
    }
    last = re.lastIndex;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function safeUrl(raw) {
  try {
    const u = new URL(raw);
    return u.protocol === 'http:' || u.protocol === 'https:' ? u.href : null;
  } catch (_) {
    return null;
  }
}

/** Render `src` into an array of block nodes. */
export function renderMarkdown(src) {
  const lines = String(src || '').replace(/\r\n?/g, '\n').split('\n');
  const blocks = [];
  let para = [];
  let list = null;
  const flushPara = () => {
    if (para.length) blocks.push(h('p', null, ...inline(para.join(' '))));
    para = [];
  };
  const flushList = () => {
    if (list) blocks.push(list.el);
    list = null;
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^\s*```/);
    if (fence) {
      flushPara();
      flushList();
      const body = [];
      i += 1;
      while (i < lines.length && !/^\s*```/.test(lines[i])) body.push(lines[i++]);
      blocks.push(h('pre', null, h('code', null, body.join('\n'))));
      continue;
    }
    if (!line.trim()) {
      flushPara();
      flushList();
      continue;
    }
    const head = line.match(/^(#{1,6})\s+(.*)$/);
    if (head) {
      flushPara();
      flushList();
      const level = Math.min(6, head[1].length + 2);
      blocks.push(h('h' + level, null, ...inline(head[2])));
      continue;
    }
    const quote = line.match(/^>\s?(.*)$/);
    if (quote) {
      flushPara();
      flushList();
      blocks.push(h('blockquote', null, ...inline(quote[1])));
      continue;
    }
    const item = line.match(/^\s*(?:([-*+])|(\d+)[.)])\s+(.*)$/);
    if (item) {
      flushPara();
      const tag = item[1] ? 'ul' : 'ol';
      if (!list || list.tag !== tag) {
        flushList();
        list = { tag, el: h(tag) };
      }
      list.el.appendChild(h('li', null, ...inline(item[3])));
      continue;
    }
    if (list && /^\s{2,}\S/.test(line)) {
      // A continuation line of the last list item.
      const li = list.el.lastChild;
      li.appendChild(document.createTextNode(' '));
      for (const n of inline(line.trim())) li.append(n);
      continue;
    }
    flushList();
    para.push(line.trim());
  }
  flushPara();
  flushList();
  return blocks;
}
