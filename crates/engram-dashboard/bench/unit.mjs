// Unit checks of the frontend's pure functions, in node with no
// dependencies: each check imports an export of web/js/ and compares what
// it returns. A check, not a bench: prints every failure and exits 1 if
// there was one. `node bench/unit.mjs`.
//
// Only modules whose top level touches no browser global can be imported
// here (dom.js reads `document` inside its functions only, so a view that
// imports it still loads). app.js boots at import, which is why its pure
// parts live in route.js.

import { filtered, merge, emptyTally } from '../web/js/graph/tally.js';
import { kindLabel } from '../web/js/relations.js';
import { stepIndex } from '../web/js/graph/walk.js';
import { parseHash, needsCatalog, href } from '../web/js/route.js';
import { scopeKey, scopeFromKey, scopeKeys, scopesFromKeys } from '../web/js/scopes.js';
import { roundAspect, roundWidth, shortLabel, MAX_LAYOUT_WIDTH } from '../web/js/graph/input.js';
import { fmt, plural, shortId, label, score } from '../web/js/format.js';
import { moreLink } from '../web/js/views/overview.js';
import { typeOptions, nextTopScope } from '../web/js/views/memories.js';
import { graphLink } from '../web/js/views/relations.js';
import { renderMarkdown } from '../web/js/markdown.js';
import { CORE } from '../web/js/graph/strings.js';
import { schemaWords } from '../web/js/views/common.js';

let failed = 0;
let ran = 0;
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/** One check: `got` must equal `want` (compared as JSON). */
export function eq(name, got, want) {
  ran++;
  if (!same(got, want)) {
    failed++;
    console.error(`FAIL ${name}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
  }
}

/** One check that `cond` holds. */
export function ok(name, cond, detail) {
  ran++;
  if (!cond) {
    failed++;
    console.error(`FAIL ${name}${detail === undefined ? '' : ': ' + JSON.stringify(detail)}`);
  }
}

// ---------------------------------------------------------------------------
// graph/tally.js
// ---------------------------------------------------------------------------
{
  const all = { kinds: ['contradicts', 'supports', 'related_to'], proposed: true, rejected: true };
  const t = { count: 6, kinds: { contradicts: { proposed: 2, rejected: 1 }, supports: { confirmed: 3 } } };
  eq('filtered: everything on', filtered(t, all), { count: 6, contradictions: 2, proposed: 2, kinds: { contradicts: 3, supports: 3 } });
  eq('filtered: rejected off', filtered(t, { ...all, rejected: false }).count, 5);
  eq('filtered: proposed off', filtered(t, { ...all, proposed: false }).count, 4);
  eq('filtered: a kind no chip names is left out', filtered({ kinds: { future: { confirmed: 2 } } }, all).count, 0);
  eq('filtered: no tally', filtered(undefined, all).count, 0);
  // E14: `counts.hidden_kinds` (kind → status → n) under the chips.
  const hiddenKinds = { kinds: { supports: { confirmed: 2, rejected: 3 }, related_to: { proposed: 1 } } };
  eq('filtered: hidden relations with Rejected off', filtered(hiddenKinds, { ...all, rejected: false }).count, 3);
  eq('filtered: hidden relations with everything on', filtered(hiddenKinds, all).count, 6);
  const a = { count: 1, kinds: { supports: { confirmed: 1 } } };
  merge(a, { count: 2, kinds: { supports: { confirmed: 1, proposed: 1 } } });
  eq('merge adds counts per kind and status', a, { count: 3, kinds: { supports: { confirmed: 2, proposed: 1 } } });

  // E10: a kind is any string; prototype member names are counts too.
  const weird = ['constructor', '__proto__', 'toString'];
  const server = () => JSON.parse('{"count":3,"kinds":{"constructor":{"confirmed":1},"__proto__":{"proposed":1},"toString":{"rejected":1}}}');
  const before = Object.getOwnPropertyNames(Object.prototype).length;
  const m = merge(merge(emptyTally(), server()), server());
  eq('merge: prototype-named kinds are counted', weird.map((k) => m.kinds[k] && Object.values(m.kinds[k])[0]), [2, 2, 2]);
  eq('merge: total', m.count, 6);
  const fw = filtered(m, { kinds: weird, proposed: true, rejected: true });
  eq('filtered: prototype-named kinds', [fw.count, fw.proposed, ...weird.map((k) => fw.kinds[k])], [6, 2, 2, 2, 2]);
  ok('merge and filtered add nothing to Object.prototype', Object.getOwnPropertyNames(Object.prototype).length === before && !Object.hasOwn(Object.prototype, 'confirmed') && !Object.hasOwn(Object, 'confirmed'));
  eq('kindLabel(constructor)', kindLabel('constructor'), 'constructor');
  eq('kindLabel(__proto__)', kindLabel('__proto__'), '  proto  ');
  eq('kindLabel(derived_from)', kindLabel('derived_from'), 'Derived from');
}

// ---------------------------------------------------------------------------
// graph/walk.js (E5)
// ---------------------------------------------------------------------------
{
  const walk = [4, 0, 2, 1, 3];
  eq('stepIndex: ] with nothing focused starts at the first', stepIndex(walk, -1, 1), 0);
  eq('stepIndex: [ with nothing focused starts at the last', stepIndex(walk, -1, -1), 4);
  eq('stepIndex: memory 0 is a memory, not "nothing"', stepIndex(walk, 0, 1), 2);
  eq('stepIndex: ] from the last wraps', stepIndex(walk, 3, 1), 0);
  eq('stepIndex: [ from the first wraps', stepIndex(walk, 4, -1), 4);
  eq('stepIndex: [ from the middle', stepIndex(walk, 2, -1), 1);
  eq('stepIndex: a memory not in the walk starts at an end', stepIndex(walk, 9, 1), 0);
  eq('stepIndex: empty walk', stepIndex([], -1, 1), -1);
}

// ---------------------------------------------------------------------------
// graph/input.js
// ---------------------------------------------------------------------------
{
  eq('roundAspect rounds to 0.05', roundAspect(0.612), 0.6);
  eq('roundAspect clamps low', roundAspect(0.1), 0.3);
  eq('roundAspect clamps high', roundAspect(9), 3);
  eq('roundWidth rounds to 40', roundWidth(1000), 1000);
  eq('roundWidth clamps to the maximum', roundWidth(1e6), MAX_LAYOUT_WIDTH);
  // E13: an unmeasured box is the default width, never 0 (a 400 now).
  for (const w of [0, 10, NaN, -5, Infinity]) eq(`roundWidth(${w}) is the default`, roundWidth(w), 800);
  eq('roundWidth(25) clamps up to 40', roundWidth(25), 40);
  eq('roundAspect(NaN) is 0.6', roundAspect(NaN), 0.6);
  eq('shortLabel cuts at a clause break', shortLabel('Use flock for writes: always'), 'Use flock for writes');
  ok('shortLabel stays short', shortLabel('a very long summary that goes on and on and on').length <= 25);
}

// ---------------------------------------------------------------------------
// format.js
// ---------------------------------------------------------------------------
{
  eq('fmt small integer', fmt(42), '42');
  eq('fmt thousands', fmt(12345), '12,345');
  eq('fmt null', fmt(null), '0');
  eq('plural one', plural(1, 'memory', 'memories'), '1 memory');
  eq('plural many', plural(3, 'memory', 'memories'), '3 memories');
  eq('shortId of a uuid', shortId('0193a6f0-1234-7000-8000-00000000abcd'), '0193a6f0…abcd');
  eq('label', label('needs_review'), 'Needs review');
  for (const v of [null, undefined, NaN, Infinity, 'x', '']) eq(`score(${String(v)})`, score(v), '0.00');
  eq('score(0.5)', score(0.5), '0.50');
  eq('score(1.234)', score(1.234), '1.23');
}

// ---------------------------------------------------------------------------
// views/overview.js
// ---------------------------------------------------------------------------
{
  eq('moreLink proposed_contradiction', moreLink('proposed_contradiction'), ['relations', 'status=proposed&kind=contradicts']);
  eq('moreLink proposed_edge', moreLink('proposed_edge'), ['relations', 'status=proposed']);
  eq('moreLink challenged', moreLink('challenged'), ['memories', 'status=challenged']);
  eq('moreLink needs_review', moreLink('needs_review'), ['memories', 'status=needs_review']);
  eq('moreLink stale', moreLink('stale'), ['memories', 'sort=last_read&dir=asc']);
  eq('moreLink never_read', moreLink('never_read'), ['memories', 'sort=last_read&dir=asc']);
  eq('moreLink unknown', moreLink('future_reason'), null);
}

// ---------------------------------------------------------------------------
// views/memories.js (E6)
// ---------------------------------------------------------------------------
{
  const types = [{ name: 'decision', count: 3 }];
  eq('typeOptions: a kept type absent from the facets is listed at 0', typeOptions(types, 'hazard'), [...types, { name: 'hazard', count: 0 }]);
  eq('typeOptions: a type in the facets is not repeated', typeOptions(types, 'decision'), types);
  eq('typeOptions: no type filter', typeOptions(types, ''), types);
  // facets [a, c, d], top_scope=a,b; pressing c: d is still off.
  eq('nextTopScope: membership, not size', nextTopScope(new Set(['a', 'b', 'c']), ['a', 'c', 'd']), 'a,b,c');
  eq('nextTopScope: every facet on clears', nextTopScope(new Set(['a', 'b', 'c', 'd']), ['a', 'c', 'd']), '');
  eq('nextTopScope: none on', nextTopScope(new Set(), ['a']), '\u2205');
}

// ---------------------------------------------------------------------------
// views/relations.js (E17)
// ---------------------------------------------------------------------------
{
  const row = { src: 'm1', status: 'proposed', from: { top_scope: 'a,b', invalidated: false }, to: { invalidated: true } };
  const small = graphLink(row, 140);
  eq('graphLink: a small store carries memory_scope, not top_scope', [small.get('top_scope'), small.get('memory_scope'), small.get('memory'), small.get('invalidated')], [null, 'a%2Cb', 'm1', '1']);
  const big = graphLink(row, 151);
  eq('graphLink: a big store carries both', [big.get('top_scope'), big.get('memory_scope')], ['a%2Cb', 'a%2Cb']);
  eq('graphLink: no scope is -', graphLink({ ...row, from: { top_scope: '' } }, 10).get('memory_scope'), '-');
}

// ---------------------------------------------------------------------------
// scopes.js (E19)
// ---------------------------------------------------------------------------
{
  for (const x of ['', '-', 'a,b', '50%', '\u2205', 'storage', 'a b']) eq(`scopeFromKey(scopeKey(${JSON.stringify(x)}))`, scopeFromKey(scopeKey(x)), x);
  eq('scopeKey: no scope is -', scopeKey(''), '-');
  eq('scopeKey: a scope named - is not "no scope"', scopeKey('-'), '%2D');
  eq('scopeKey: commas are escaped', scopeKey('a,b'), 'a%2Cb');
  eq('scopeKey: a plain name is unchanged', scopeKey('storage'), 'storage');
  eq('scopeKeys / scopesFromKeys round trip', scopesFromKeys(scopeKeys(['-', '', 'a,b'])), ['-', '', 'a,b']);
  eq('scopeFromKey: a bad escape reads as itself', scopeFromKey('%E0%A4%A'), '%E0%A4%A');
}

// ---------------------------------------------------------------------------
// route.js (E8, E9)
// ---------------------------------------------------------------------------
{
  const r = (hash) => {
    const x = parseHash(hash);
    return { ...x, query: x.query.toString() };
  };
  eq('parseHash: a bad escape is notfound', parseHash('#/p/x/m/%E0%A4%A').view, 'notfound');
  eq('parseHash: empty', r(''), { view: 'overview', id: null, query: '' });
  eq('parseHash: projects', r('#/projects'), { view: 'projects', query: '' });
  eq('parseHash: overview', r('#/p/abc'), { view: 'overview', id: 'abc', query: '' });
  eq('parseHash: memories with a query', r('#/p/abc/memories?status=challenged'), { view: 'memories', id: 'abc', query: 'status=challenged' });
  eq('parseHash: detail', r('#/p/abc/m/m%2F1'), { view: 'detail', id: 'abc', mid: 'm/1', query: '' });
  eq('parseHash: graph', r('#/p/abc/graph?top_scope=a%252Cb').view, 'graph');
  eq('parseHash: relations', r('#/p/abc/relations').view, 'relations');
  eq('parseHash: doctor', r('#/p/abc/doctor').view, 'doctor');
  eq('href round trip', parseHash(href('detail', 'p 1', 'm/2')).mid, 'm/2');
  const cat = { projects: [{ id: 'a', available: true }, { id: 'b', available: false }] };
  eq('needsCatalog: projects view', needsCatalog({ view: 'projects' }, cat), true);
  eq('needsCatalog: an available project', needsCatalog({ view: 'memories', id: 'a' }, cat), false);
  eq('needsCatalog: the overview shows its last write', needsCatalog({ view: 'overview', id: 'a' }, cat), true);
  eq('needsCatalog: an unavailable project', needsCatalog({ view: 'memories', id: 'b' }, cat), true);
  eq('needsCatalog: an unknown project', needsCatalog({ view: 'graph', id: 'c' }, cat), true);
  eq('needsCatalog: no project', needsCatalog({ view: 'overview', id: null }, cat), false);
}

// ---------------------------------------------------------------------------
// markdown.js, over the few DOM calls it makes
// ---------------------------------------------------------------------------
{
  globalThis.Node = class {
    constructor(tag, text) {
      Object.assign(this, { tag, text, kids: [] });
    }
    appendChild(c) {
      this.kids.push(c);
    }
    setAttribute() {}
    toString() {
      const inner = this.kids.join('');
      return this.tag === undefined ? this.text : `<${this.tag}>${inner}</${this.tag}>`;
    }
  };
  globalThis.document = { createElement: (tag) => new Node(tag), createTextNode: (text) => new Node(undefined, text) };
  const md = (src) => renderMarkdown(src).join('');
  for (const plain of [
    'Set ENGRAMDB_DATA_DIR before the run; call foo_bar_baz() then.',
    'Match *.rs and *.md files.',
    'src/*.rs, tests/*.rs',
    'src/** and tests/**/*.rs',
    'a/**/b/**/c',
    'src/**,tests/**',
    '**/src/**',
    'x**2 + y**2',
    'f(**a) and g(**b)',
    '(a)**2 + (b)**2',
    'x[0]**2+y[0]**2',
    '2**(n)+2**(m)',
    'f(**a,**b)',
    '{**a,**b}',
    '(*.rs,*.md)',
    'a * b * c, 2*3*4, x_1 _y',
    'def __init__(self): a_ and _b_c',
  ])
    eq(`markdown: ${plain} stays as written`, md(plain), `<p>${plain.trim()}</p>`);
  eq('markdown: emphasis around words', md('an _important_ word, *also* (_this_), **and** *this one*.'), '<p>an <em>important</em> word, <em>also</em> (<em>this</em>), <strong>and</strong> <em>this one</em>.</p>');
  for (const [src, want] of [
    ['**.env** must', '<strong>.env</strong> must'],
    ['**Note:**text', '<strong>Note:</strong>text'],
    ['**read**/**write**', '<strong>read</strong>/<strong>write</strong>'],
    ['(**read**), **a,** b', '(<strong>read</strong>), <strong>a,</strong> b'],
    ['key=**value**', 'key=<strong>value</strong>'],
    ['→ **Fix**…', '→ <strong>Fix</strong>…'],
    ['**粗体**文字', '<strong>粗体</strong>文字'],
    ['**src/** holds it', '<strong>src/</strong> holds it'],
  ])
    eq(`markdown: bold in ${src}`, md(src), `<p>${want}</p>`);
  eq('markdown: emphasis after a name with underscores', md('A_B_C is _set_'), '<p>A_B_C is <em>set</em></p>');
  eq('markdown: nested', md('**bold _and_ code `a_b_c`**'), '<p><strong>bold <em>and</em> code <code>a_b_c</code></strong></p>');
}

// ---------------------------------------------------------------------------
// graph/strings.js, views/common.js: counts and versions in words
// ---------------------------------------------------------------------------
{
  eq('proposed contradictions: all shown', CORE.alertContradictions(1, 1), '1 proposed contradiction awaiting review.');
  eq('proposed contradictions: some shown', CORE.alertContradictions(117, 505), '117 of 505 proposed contradictions awaiting review are shown here.');
  ok('schema: an older index', /schema \(0\.8\.0\) is behind this binary's \(0\.9\.0\)/.test(schemaWords({ stored: '0.8.0', current: '0.9.0' })));
  ok('schema: a current index that owes a rebuild', /index must be rebuilt/.test(schemaWords({ stored: '0.9.0', current: '0.9.0' })));
}

if (failed) {
  console.error(`${failed} of ${ran} checks failed`);
  process.exit(1);
}
console.log(`${ran} checks passed`);
