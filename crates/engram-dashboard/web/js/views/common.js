// Pieces shared by several views.

import { h } from '../dom.js';
import { warnGlyph } from '../scopes.js';

export function errorBox(e) {
  const status = e && e.status;
  let title = 'Something went wrong';
  if (status === 404) title = 'Not found';
  else if (status === 409) title = 'Unavailable';
  else if (status === 401) title = 'Not signed in';
  else if (status === 0) title = 'Disconnected';
  return h('div', { class: 'error-box', role: 'alert' }, h('b', null, title), h('p', null, (e && e.message) || String(e)));
}

/** A section heading; `title` is its text, or `{ text, id }` for one a refresh can return focus to. */
/**
 * A project the catalog holds as unavailable (a gone path, an unmounted
 * drive, a store-less sub-project): why, and *Try again*, which re-renders
 * the view — and a route to an unavailable project refetches the catalog
 * first (app.js), so a drive mounted meanwhile shows without a reload.
 */
export function unavailable(p, ctx, eyebrow) {
  return [
    projHead(eyebrow || 'Project', p.name, p.path ? [h('span', { class: 'mono' }, p.path)] : []),
    h(
      'div',
      { class: 'note warn', role: 'status' },
      `Unavailable: ${p.unavailable_reason || 'no readable store'}. `,
      h('button', { type: 'button', class: 'btn sm', onclick: () => ctx.refresh() }, 'Try again'),
    ),
  ];
}

export function secHead(title, ...aside) {
  const t = title !== null && typeof title === 'object' && !title.nodeType && 'text' in title ? title : { text: title };
  return h('div', { class: 'sec-head' }, h('h2', t.id ? { id: t.id, tabindex: '-1' } : null, t.text), aside.length ? h('div', { class: 'sec-aside' }, aside) : null);
}

export function projHead(eyebrow, title, metaLines) {
  return h(
    'div',
    { class: 'proj-head' },
    h('div', null, h('div', { class: 'eyebrow' }, eyebrow), h('h1', { id: 'view-title' }, title)),
    h('div', { class: 'meta' }, (metaLines || []).flatMap((l, i) => (i ? [h('br'), l] : [l]))),
  );
}

/** Status / epistemic pill. */
export function pill(text, cls) {
  return h('span', { class: ['ep', cls] }, text);
}

export function statusPill(row) {
  if (row.invalidated_at && Date.parse(row.invalidated_at) <= Date.now()) return pill('invalidated', 'invalidated');
  if (row.status === 'challenged') return pill('challenged', 'challenged');
  if (row.status === 'needs_review') return pill('needs review', 'needs_review');
  return null;
}

/**
 * The red banner over a view that has something to review: challenged
 * memories, proposed contradictions. `lead` is its bold first word.
 */
export function alertBanner(lead, text, why, action) {
  return h(
    'div',
    { class: 'alert-banner', role: 'status' },
    warnGlyph(22),
    h('span', null, h('b', null, `${lead}: `), text),
    action || null,
    why ? h('span', { class: 'why' }, why) : null,
  );
}

/**
 * Why a store needs an upgrade. An index can owe a rebuild while its version
 * is current (one that was lost, or whose rebuild was cut short).
 */
export function schemaWords(schema) {
  return schema.stored === schema.current
    ? "This store's index must be rebuilt. "
    : `This store's schema (${schema.stored || 'unknown'}) is behind this binary's (${schema.current}). `;
}

export function schemaNote(schema, staleness) {
  const notes = [];
  if (schema && schema.needs_migration) {
    notes.push(
      h(
        'div',
        { class: 'note warn' },
        schemaWords(schema),
        'The dashboard only reads, so it does not do that; run any engramdb command in the project. ',
        'Some figures may be missing until then.',
      ),
    );
  }
  if (staleness) notes.push(h('div', { class: 'note warn' }, staleness));
  return notes;
}
