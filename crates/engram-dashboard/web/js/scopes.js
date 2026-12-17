// Scopes and memory shapes: each top-level logical scope has a colour slot
// and a two-letter badge; each memory is drawn with a shape for its type.

import { h, s } from './dom.js';

const SLOTS = 7;

/**
 * The colour class of a scope's colour slot: "0".."6", or "none" for no
 * scope.
 *
 * Slots are decided by the server (`color_slot` on rows, `slot` on scope
 * counts): one rank per top scope over the whole store, so a scope has the
 * same colour on every page. Nothing here keeps state.
 */
export function slot(n) {
  return n === null || n === undefined ? 'none' : String(n % SLOTS);
}

/** 0 for the first seven scopes, then 1 (a round badge) and 2 (a ringed square), so an eighth scope never repeats a badge exactly. */
export function variant(n) {
  return n === null || n === undefined ? 0 : Math.min(2, Math.floor(n / SLOTS));
}

export function code(scope) {
  if (!scope) return '—';
  const letters = scope.replace(/[^A-Za-z0-9]/g, '');
  return (letters.slice(0, 2) || scope.slice(0, 2)).toUpperCase();
}

export function scopeName(scope) {
  return scope || 'No scope';
}

/** "storage scope", or "No scope" (never "No scope scope"). */
export function scopeLabel(scope) {
  return scope ? `${scope} scope` : 'No scope';
}

/** A top-level scope's two-letter badge. `n` is its server-assigned colour slot. */
export function badge(scope, n, large) {
  const name = scopeLabel(scope);
  const v = variant(n);
  return h(
    'span',
    { class: ['badge', 'b-' + slot(n), v && 'v-' + v, large && 'lg'], title: name, role: 'img', 'aria-label': name },
    code(scope),
  );
}

/** A memory type's shape, centred on 0,0 (stroke comes from the parent). */
export function typeShape(type, r) {
  switch (type) {
    case 'convention':
    case 'preference': {
      const q = r * 0.92;
      return [s('rect', { class: 'sh', x: -q, y: -q, width: 2 * q, height: 2 * q, rx: r * (type === 'preference' ? 0.6 : 0.28) })];
    }
    case 'hazard': {
      const k = r * 1.25;
      return [s('path', { class: 'sh', d: `M0,${-k} L${k},0 L0,${k} L${-k},0Z` })];
    }
    case 'debug': {
      const k = r * 1.2;
      return [s('path', { class: 'sh', d: `M0,${-k} L${k},${k * 0.8} L${-k},${k * 0.8}Z` })];
    }
    case 'context':
      return [s('circle', { class: 'sh', r }), s('circle', { class: 'dot', r: r * 0.36 })];
    case 'relationship':
      return [s('circle', { class: 'sh', r }), s('circle', { class: 'sh', r: r * 0.45 })];
    default:
      return [s('circle', { class: 'sh', r })];
  }
}

/** A 16px shape for a memory type, stroked in its scope's colour (`n`: the scope's colour slot). */
export function kindIcon(type, n) {
  return s(
    'svg',
    { width: 16, height: 16, viewBox: '-8 -8 16 16', 'aria-hidden': 'true', class: 'stroke-' + slot(n) },
    typeShape(type, 4.6),
  );
}

export function warnGlyph(size = 18) {
  return s(
    'svg',
    { width: size, height: size, viewBox: '-12 -12 24 24', 'aria-hidden': 'true', class: 'warn-glyph' },
    s('path', { class: 'tri', d: 'M0,-10.5 L11,8.5 L-11,8.5Z' }),
    s('rect', { class: 'mark', x: -1.4, y: -4.5, width: 2.8, height: 7.5, rx: 1 }),
    s('circle', { class: 'mark', cx: 0, cy: 5.6, r: 1.6 }),
  );
}

// Null prototype: a stored type may be any lowercase name, `constructor`
// included, and must never read an inherited property.
export const TYPE_LABEL = Object.assign(Object.create(null), {
  context: 'Context',
  convention: 'Convention',
  decision: 'Decision',
  debug: 'Debug',
  hazard: 'Hazard',
  intent: 'Intent',
  preference: 'Preference',
  relationship: 'Relationship',
  handoff: 'Handoff',
});

/**
 * A top scope as it goes into a comma-joined `top_scope=` (and
 * `from_scope=` / `to_scope=` / `touches=`) value: `-` for no scope, else
 * the name percent-encoded with a literal `-` written `%2D`, so a scope
 * named `-` is not "no scope" and a comma in a name never splits the list
 * (the server's `api::scope_key` decodes it).
 */
export function scopeKey(name) {
  if (!name) return '-';
  return encodeURIComponent(name).replace(/-/g, '%2D');
}

/** The scope name a [`scopeKey`] stands for (`''`: no scope). A key that is not valid percent-encoding reads as itself. */
export function scopeFromKey(key) {
  if (key === '-' || key === '' || key === null || key === undefined) return '';
  try {
    return decodeURIComponent(key);
  } catch (_) {
    return key;
  }
}

/** A `top_scope=` list of scope names. */
export const scopeKeys = (names) => names.map(scopeKey).join(',');

/** The scope names of a `top_scope=` list. */
export const scopesFromKeys = (raw) => (raw ? String(raw).split(',').map(scopeFromKey) : []);
