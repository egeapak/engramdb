// Graph view: memories are nodes, shaped by type and grouped by top scope;
// relations are the typed edges between them.
//
// **Core and styles.** This module is the core: data loading, the filters
// and their hash state, selection / pin / hover, the keyboard, the details
// card, the relations table, review, counts and the core strings. How the
// graph *looks* is the picked style's (graph/themes/<id>/index.js): its
// layout, memory glyphs, relation drawing, backdrop, legend, CSS under
// `[data-graph-style=<id>]` and optional flavour strings. Core text goes
// through `t(key)` (graph/strings.js), the style's strings first. The core
// builds each memory's `<g class="node">` and each relation's `<g>` (with
// its handlers, aria and hit path) and asks the style for what goes inside.
//
// The server bounds the graph (`/graph?limit=`, "showing N of M") and lays
// it out: the scope overview, an opened scope and the style's own layout
// (graph/layouts.js `LAYOUTS`: Plain's scope-force, Grid's grid) come with
// the response, which waits for them (a "busy" answer is retried, a failure
// shown with a retry). No layout runs in the browser. Every layout is
// deterministic, so the same store draws the same graph.
//
// **Steady graph.** The page asks the server for every edge kind and status
// (only `invalidated` and `top_scope`, which change the memory set, go to the
// server) and lays out that one fixed set; the kind / proposed / rejected
// chips only change which relations are *drawn*, in place, so toggling them
// never moves a memory or the viewport. Layouts are cached per input and
// the viewport per project, so a reload after a review lands where it was.
//
// **Interaction.** Hover (or keyboard focus) shows a small tooltip and
// focuses a memory: `.has-focus` on the <svg> fades everything (one class,
// so a hover never walks every memory), `.on` lights the memory, its
// relations and its neighbours, and `.nb` marks the neighbours (their labels
// show even where the layout placed none). Only those elements are touched,
// through the adjacency drawEdges keeps; each style's CSS says what faded and
// lit look like. A click selects the memory (or pins a relation): the
// details panel (../graph/details.js) replaces the summary card and states
// its relations in words, proposed ones with their review controls. The
// panel is never rebuilt by a hover, so a review in it keeps its state.
// Drag pans; the wheel zooms only once the graph is engaged (clicked or
// focused) or with Ctrl/⌘ held, so the page still scrolls past it. Keys on
// the focused graph: arrows pan, +/- zoom, 0 fits, ] and [ step through the
// memories — or, with a memory selected, through its panel's rows, focusing
// each neighbour (on a stacked phone layout focus stays on the row and the
// neighbour is ringed, `.cur`), each row said in words through a live
// region — Enter selects the focused memory (or opens the focused row's
// scope), Escape clears the selection and returns focus to the graph (from
// the panel too). A focus re-places the lit labels among themselves
// (`relabel`, O(degree)) so revealed labels never overlap; one with no spot
// is hidden and named in the tooltip, which sits in the box corner away
// from the memory. After a review the first end of the relation still drawn
// is selected again (the reviewer's memory, else — when it was superseded —
// the other), with the result read out. The relations table below lists the proposed relations and
// expands to all of them: the keyboard and screen-reader way to every edge.
//
// **Three render paths.** A store with more than OVERVIEW_MIN memories (after
// the status filters) opens on the scope overview (./graph-overview.js: one
// disc per top scope, bands between them), unless the hash says `all=1`
// ("Show all memories", still bounded by the server's limit). A scope opened
// from it (`top_scope=<name>`) is laid out by the server's scope-force
// whatever the style, sub-scopes as regions, and its relations to other
// scopes are faint stubs ending in one tag per far scope (../graph/opened.js).
// Everything else — every store of OVERVIEW_MIN memories or fewer, and the
// show-all graph — is the style's own full graph, drawn as it always was.
// On a graph of more than OVERVIEW_MIN memories zoomed to 3× Fit or more,
// only relations with both ends on screen are drawn whole, the rest as
// short stubs (recomputed when a pan or zoom settles, never per frame).

import { h, mount, afterPaint } from '../dom.js';
import { api } from '../api.js';
import { fmt, ago, plural, shortId, label, score } from '../format.js';
import { badge, scopeName, scopeKey, scopeFromKey, kindIcon, TYPE_LABEL } from '../scopes.js';
import { KINDS, kindLabel } from '../relations.js';
import { LAYOUTS } from '../graph/layouts.js';
import { decodeForce, decodeGrid, serverKey } from '../graph/server-layout.js';
import { shortLabel, roundAspect, roundWidth } from '../graph/input.js';
import { along } from '../graph/geometry.js';
import { reads, radius } from '../graph/radius.js';
import { makeT } from '../graph/strings.js';
import { STYLES, styleById, storeStyle, useStyle } from '../graph/themes/index.js';
import { filtered } from '../graph/tally.js';
import { drawRegions, placeTags } from '../graph/opened.js';
import { svgSurface } from '../graph/surface-svg.js';
import { canvasSurface, canvasSupported } from '../graph/canvas/host.js';
import { memoryPanel } from '../graph/details.js';
import { placeLabels } from '../graph/labels.js';
import { stepIndex } from '../graph/walk.js';
import { projHead, secHead, alertBanner, errorBox, unavailable } from './common.js';
import { reviewControls } from './review.js';
import { OVERVIEW_MIN, renderOverview } from './graph-overview.js';

// ---------------------------------------------------------------------------
// Page state
// ---------------------------------------------------------------------------

/** The last viewport per project + layout, so a re-render keeps it. */
const viewports = new Map();
/** Per project: what to pin, and say, when the graph comes back after a review
 * (the page reloads to show the new status): {node: memory id, text}. */
const afterReviewPins = new Map();
/** Set when the Style select changed: the re-render puts focus back on it. */
let refocusStyle = false;
/** The live graph box's resize observer; a new render disconnects the old one. */
let resizeObs = null;
/** The drawn graph's surface `dispose` (canvas), run when the graph leaves the page or the next one renders. */
let liveSurface = null;

/** FNV-1a over a layout's cache key: the zoom kept per laid-out graph. */
function hashKey(str) {
  let a = 0x811c9dc5;
  let b = 0x01000193 ^ str.length;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    a = Math.imul(a ^ c, 0x01000193);
    b = Math.imul(b ^ c, 0x5bd1e995);
  }
  return (a >>> 0).toString(16) + (b >>> 0).toString(16) + '.' + str.length;
}

/**
 * Roughly how much of the drawn graph page is not the graph box (heading,
 * filters, tools, legend): with the box it decides whether the page will
 * scroll, so the probe below takes the width a scrollbar leaves.
 */
const PAGE_EXTRA = 300;

/**
 * The box a graph view will draw in, measured before its data arrives (the
 * server lays out for the box's shape): a hidden copy of the view's grid in
 * `main`, inside a zero-height wrapper so the loading page never scrolls.
 * The page's scrollbar is set, for the measurement only, to what the drawn
 * page will have (it scrolls when the box plus PAGE_EXTRA is taller than
 * the window), since a classic scrollbar narrows the box. A wrong guess
 * only costs a little: the server's layout, made for this shape, is fitted
 * into the drawn box. Returns { aspect, width } rounded as the server takes
 * them.
 */
export function measureBox(main, loadingEl) {
  const box = h('div', { class: 'graph-box' });
  mount(main, loadingEl, h('div', { class: 'g-probe', 'aria-hidden': 'true' }, h('div', { class: 'g-grid' }, h('div', { class: 'g-main' }, box), h('aside', { class: 'g-card' }))));
  const root = document.documentElement;
  const scrolls = root.scrollHeight > root.clientHeight;
  const willScroll = (box.clientHeight || 500) + PAGE_EXTRA > window.innerHeight;
  const before = root.style.overflowY;
  if (scrolls !== willScroll) root.style.overflowY = willScroll ? 'scroll' : 'hidden';
  const w = box.clientWidth || 800;
  const ht = box.clientHeight || 500;
  root.style.overflowY = before;
  return { aspect: roundAspect(ht / w), width: roundWidth(w) };
}

/** Retries of a "busy" /graph (the server's layout queue full), and the wait before each. */
const BUSY_RETRIES = [1000, 2000, 3000, 5000];

/**
 * `/graph` with `params`, waiting for the server's layout: a 503
 * `layout_busy` is retried after a pause (a few times), any other failure
 * thrown. While the answer takes longer than a moment, `note` says it is
 * being laid out.
 */
async function fetchGraph(ctx, params, note, t) {
  const slow = setTimeout(() => {
    if (note.isConnected) note.textContent = t('layingOutServer');
  }, 400);
  try {
    for (let attempt = 0; ; attempt++) {
      try {
        return await api.graph(ctx.project.id, params);
      } catch (e) {
        if (!(e && e.status === 503 && e.code === 'layout_busy') || attempt >= BUSY_RETRIES.length || ctx.isStale()) throw e;
        if (note.isConnected) note.textContent = t('layoutBusy');
        await new Promise((r) => setTimeout(r, BUSY_RETRIES[attempt]));
        if (ctx.isStale()) throw e;
      }
    }
  } finally {
    clearTimeout(slow);
  }
}

/** An error and a button that renders the view again. */
function failed(ctx, e, t) {
  return h('div', { class: 'g-failed' }, errorBox(e), h('button', { type: 'button', class: 'btn sm', onclick: () => ctx.refresh() }, t('retry')));
}

// ---------------------------------------------------------------------------
// Filters (kept in the hash query, so a view can be linked and reloaded)
// ---------------------------------------------------------------------------

function filtersOf(query) {
  const kinds = (query.get('kinds') || '').split(',').filter((k) => KINDS.includes(k));
  return {
    kinds: kinds.length ? kinds : KINDS.slice(),
    proposed: query.get('proposed') !== '0',
    invalidated: query.get('invalidated') === '1',
    rejected: query.get('rejected') === '1',
    top_scope: query.get('top_scope') || '',
    // "Show all memories": the full graph even above OVERVIEW_MIN.
    all: query.get('all') === '1',
    // Only a style named in the hash: none means this browser's stored pick.
    style: styleById(query.get('style')) ? query.get('style') : '',
    // A memory to select once drawn (a link from the Relations tab); taken
    // out of the hash once used, so a later click is not undone by it.
    memory: query.get('memory') || '',
    // The top-level scope (a scopeKey) that memory is in, so a link that
    // lands on the overview can open its scope instead (E17); dropped with
    // `memory`.
    memory_scope: query.get('memory_scope') || '',
  };
}

function filterQuery(f) {
  const q = new URLSearchParams();
  if (f.kinds.length !== KINDS.length) q.set('kinds', f.kinds.join(','));
  if (!f.proposed) q.set('proposed', '0');
  if (f.invalidated) q.set('invalidated', '1');
  if (f.rejected) q.set('rejected', '1');
  if (f.top_scope) q.set('top_scope', f.top_scope);
  if (f.all) q.set('all', '1');
  if (f.style) q.set('style', f.style);
  if (f.memory) q.set('memory', f.memory);
  if (f.memory && f.memory_scope) q.set('memory_scope', f.memory_scope);
  return q.toString();
}

/** The Relations tab's hash query for the graph's filters. */
function relationsQuery(f) {
  const q = new URLSearchParams();
  if (f.kinds.length !== KINDS.length) q.set('kind', f.kinds.join(','));
  if (f.rejected && !f.proposed) q.set('status', 'confirmed,rejected');
  else if (f.rejected) q.set('status', 'all');
  else if (!f.proposed) q.set('status', 'confirmed');
  if (f.invalidated) q.set('include_invalidated', '1');
  if (f.top_scope && !f.top_scope.includes(',')) q.set('touches', f.top_scope);
  return q.toString();
}

function hashOf(ctx, f) {
  const qs = filterQuery(f);
  return ctx.href('graph', ctx.project.id) + (qs ? '?' + qs : '');
}

/** Whether relation `e` is drawn under the display filters. */
function shows(f, e) {
  if (!f.kinds.includes(e.kind)) return false;
  if (e.status === 'proposed' && !f.proposed) return false;
  if (e.status === 'rejected' && !f.rejected) return false;
  return true;
}

/** From this zoom (× the Fit scale) a big graph draws only on-screen relations whole. */
const CUT_ZOOM = 3;

/** Above this many far-scope stubs, they are drawn faint until highlighted. */
const STUBS_FAINT = 50;

/** A far scope's tag text, for sizing ("storage · 12  ⚠ 2"). */
function tagText(name, count, contradictions) {
  return `${scopeName(name)} · ${fmt(count)}${contradictions ? `  ⚠ ${fmt(contradictions)}` : ''}`;
}

/** A relation's far-end state, in words (`live` is not shown). */
const FAR_END = { dangling: 'far end deleted', invalidated: 'far end invalidated', unknown: 'far end not checked' };

// ---------------------------------------------------------------------------
// Geometry and text helpers
// ---------------------------------------------------------------------------

/**
 * The filter rows (kinds, proposed / rejected / invalidated, the top-scope
 * picker) into `filterBox`; shared by the graph and the scope overview.
 * `setFilters(next)` applies a display filter in place; the invalidated chip
 * and the picker change the memory set, so they go through the hash.
 */
function buildFilters(filterBox, ctx, f, g, theme, setFilters) {
  const chip = (pressed, content, onclick, title) => h('button', { type: 'button', class: 'chip', 'aria-pressed': String(pressed), onclick, title }, content);
  const kindChips = KINDS.map((k) =>
    chip(f.kinds.includes(k), [theme.edgeSample(k, 'confirmed', 26), kindLabel(k)], () => {
      const on = f.kinds.includes(k);
      // Never filter everything out: the last kind cannot be switched off.
      if (on && f.kinds.length === 1) return;
      setFilters({ kinds: on ? f.kinds.filter((x) => x !== k) : KINDS.filter((x) => x === k || f.kinds.includes(x)) });
    }),
  );
  const toggles = [
    chip(f.proposed, 'Proposed', () => setFilters({ proposed: !f.proposed }), 'Relations awaiting review'),
    chip(f.rejected, 'Rejected', () => setFilters({ rejected: !f.rejected }), 'Relations a reviewer rejected'),
    // These two change the memories, so they reload the graph.
    chip(f.invalidated, 'Invalidated', () => (location.hash = hashOf(ctx, { ...f, invalidated: !f.invalidated })), 'Memories whose validity window closed'),
  ];
  const sel = h(
    'select',
    { 'aria-label': 'Top-level scope shown', onchange: (ev) => (location.hash = hashOf(ctx, { ...f, top_scope: ev.target.value, all: ev.target.value ? f.all : false })) },
    h('option', { value: '' }, 'All top-level scopes'),
    g.scopes.map((l) => h('option', { value: scopeKey(l.name), selected: scopeKey(l.name) === f.top_scope }, `${scopeName(l.name)} (${fmt(l.count)})`)),
  );
  // Keep keyboard focus on the chip that was pressed.
  const active = document.activeElement;
  const was = active && filterBox.contains(active) ? [...filterBox.querySelectorAll('button, select')].indexOf(active) : -1;
  mount(
    filterBox,
    h(
      'div',
      { class: 'filt' },
      h('div', { class: 'filt-row', role: 'group', 'aria-label': 'Relation kinds shown' }, h('span', { class: 'eyebrow lab' }, 'Show'), kindChips),
      h('div', { class: 'filt-row', role: 'group', 'aria-label': 'Include' }, h('span', { class: 'eyebrow lab' }, 'Include'), toggles, h('label', { class: 'sel' }, sel)),
    ),
  );
  if (was >= 0) {
    const again = filterBox.querySelectorAll('button, select')[was];
    if (again) again.focus();
  }
}

// ---------------------------------------------------------------------------
// The view
// ---------------------------------------------------------------------------

export async function renderGraph(main, ctx) {
  if (liveSurface) {
    liveSurface();
    liveSurface = null;
  }
  if (resizeObs) {
    resizeObs.disconnect();
    resizeObs = null;
  }
  const p = ctx.project;
  const f = filtersOf(ctx.route.query);
  // The render path (module docs), chosen before any style hook runs: the
  // overview asks with `summary_over=OVERVIEW_MIN`, so a store at or under
  // it comes back whole (and is drawn exactly as before) while a larger one
  // sends its totals only, in the same one request.
  const wantOverview = !f.top_scope && !f.all;
  const theme = useStyle(f.style);
  const t = makeT(theme);
  if (!p.available) {
    mount(main, unavailable(p, ctx, 'Graph'));
    return;
  }
  // Ask the server for the layouts it computes (graph/server-layout.js):
  // the scope overview, the style's own when it is a server layout, and an
  // opened scope (scope-force by sub-scope) when one scope is picked: the
  // server knows the store's size, so it lays that out only when the store
  // has an overview (more than OVERVIEW_MIN memories, as `opened` below
  // decides), else the style's own when it asked. It answers with the one
  // that fits its response, and waits for it.
  const note = h('p', { class: 'loading', role: 'status' }, t('loading'));
  const box = measureBox(main, note);
  const singleScope = f.top_scope && !f.top_scope.includes(',');
  const asked = [wantOverview && 'scope-overview', Object.hasOwn(LAYOUTS, theme.layout.name) && theme.layout.name, singleScope && 'opened'].filter(Boolean);
  let g;
  try {
    // Every kind and status: the display filters apply here (module docs).
    g = await fetchGraph(ctx, {
      include_proposed: 'true',
      include_rejected: 'true',
      include_invalidated: f.invalidated ? 'true' : 'false',
      top_scope: f.top_scope || undefined,
      summary_over: wantOverview ? String(OVERVIEW_MIN) : undefined,
      layout: asked.length ? asked.join(',') : undefined,
      layout_aspect: asked.length ? String(box.aspect) : undefined,
      layout_width: asked.length ? String(box.width) : undefined,
      layout_open_over: singleScope ? String(OVERVIEW_MIN) : undefined,
    }, note, t);
  } catch (e) {
    if (ctx.isStale()) return;
    mount(main, projHead('Graph', t('title', p.name), []), failed(ctx, e, t));
    return;
  }
  if (ctx.isStale()) return;
  // Timing marks for the browser bench (bench/browser/); a mark is a few
  // hundred nanoseconds and nothing reads them otherwise.
  performance.mark('graph:data');

  if (g.summary) {
    // The overview draws no memory to select. A link that names one (the
    // Relations tab's Show in graph) also names its scope: open that scope
    // instead, where the memory is drawn. The link decides by the store's
    // size under its own filters, which this answer can disagree with (an
    // invalidated end adds memories), so this is where it is settled.
    if (f.memory && f.memory_scope) {
      f.top_scope = f.memory_scope;
      f.memory_scope = '';
      f.all = false;
      history.replaceState(null, '', hashOf(ctx, f));
      ctx.refresh({ scroll: false });
      return;
    }
    const memoryLost = !!f.memory;
    f.memory = '';
    f.memory_scope = '';
    if (memoryLost) history.replaceState(null, '', hashOf(ctx, f));
    renderOverview(main, ctx, g, {
      t,
      memoryLost,
      f,
      hashOf,
      styleControl,
      failed: (e) => failed(ctx, e, t),
      filters: (box, onChange) => {
        const apply = (next) => {
          Object.assign(f, next);
          history.replaceState(null, '', hashOf(ctx, f));
          buildFilters(box, ctx, f, g, theme, apply);
          onChange();
        };
        buildFilters(box, ctx, f, g, theme, apply);
      },
    });
    if (refocusStyle) {
      refocusStyle = false;
      const sel = main.querySelector('.g-style select');
      if (sel) sel.focus();
    }
    performance.mark('graph:overview-built');
    return;
  }
  // A big graph (an opened scope, or show-all past OVERVIEW_MIN) draws only
  // on-screen relations whole once zoomed in (module docs).
  const big = g.nodes.length > OVERVIEW_MIN;
  // The opened-scope path is the overview's drill-in, so only a store that
  // has an overview gets it: a smaller one filtered by the picker keeps the
  // style's own graph (Grid stays Grid).
  const storeTotal = g.scopes.reduce((n, l) => n + l.count, 0);
  const opened = f.top_scope && !f.top_scope.includes(',') && storeTotal > OVERVIEW_MIN ? f.top_scope : null;
  // Show-all's way back sits in the tools row instead (one button), so the
  // full graph's box stays where it always was.
  // Back to the overview keeps focus for the overview to put on the scope
  // that was opened (views/graph-overview.js), not on the page heading.
  function backTo(hash) {
    return (ev) => {
      if (ev.button || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
      ev.preventDefault();
      ctx.navigate(hash, { keepFocus: true });
    };
  }
  const backToOverview = !opened && f.all && storeTotal > OVERVIEW_MIN ? h('a', { class: 'btn sm', href: hashOf(ctx, { ...f, all: false }), onclick: backTo(hashOf(ctx, { ...f, all: false })) }, t('crumbAll')) : null;
  const crumbs =
    opened
      ? h(
          'nav',
          { class: 'g-crumbs', 'aria-label': t('crumbsAria') },
          h('a', { href: hashOf(ctx, { ...f, top_scope: '', all: false }), onclick: backTo(hashOf(ctx, { ...f, top_scope: '', all: false })) }, t('crumbAll')),
          h('span', { class: 'sep', 'aria-hidden': 'true' }, ' › '),
          h('span', { 'aria-current': 'page' }, scopeName(scopeFromKey(opened))),
        )
      : null;

  // Controls rendered before the layout is ready call through here; they do
  // nothing until the graph exists.
  const ctl = { zoom() {}, fit() {}, pinEdge() {}, redraw() {} };
  const byId = new Map(g.nodes.map((n, i) => [n.id, i]));
  const card = h('aside', { class: 'g-card', 'aria-label': 'Details' });
  const tip = h('div', { class: 'g-tip', role: 'presentation', hidden: true });
  const hint = h('div', { class: 'g-hint', hidden: true }, t('wheelHint'));
  const graphBox = h('div', {
    class: 'graph-box',
    tabindex: '0',
    role: 'group',
    'aria-label': t('graphAria', p.name, g.shown_nodes),
  });
  const legendBox = h('div', { class: 'legend' });
  const tableBox = h('div');
  const alertBox = h('div');
  const notesBox = h('div');
  const filterBox = h('div');

  mount(
    main,
    projHead('Graph', t('title', p.name), t('intro')),
    alertBox,
    filterBox,
    notesBox,
    h(
      'div',
      { class: 'g-grid' },
      h(
        'div',
        { class: 'g-main' },
        crumbs,
        h(
          'div',
          { class: 'graph-tools' },
          h('button', { type: 'button', class: 'btn sm', 'aria-label': 'Zoom in', onclick: () => ctl.zoom(1 / 1.4) }, '+'),
          h('button', { type: 'button', class: 'btn sm', 'aria-label': 'Zoom out', onclick: () => ctl.zoom(1.4) }, '−'),
          h('button', { type: 'button', class: 'btn sm', onclick: () => ctl.fit() }, 'Fit'),
          backToOverview,
          h('span', { class: 'faint' }, t('toolsHint')),
          styleControl(),
        ),
        graphBox,
        legendBox,
      ),
      card,
    ),
    tableBox,
  );
  if (refocusStyle) {
    refocusStyle = false;
    const sel = main.querySelector('.g-style select');
    if (sel) sel.focus();
  }

  // The style picker: saved for this browser and named in the hash, so a
  // link copied now shows the same style; re-renders through the hash change
  // (the layout and viewport caches keep a shared layout where it was) and
  // keeps keyboard focus on the select, since a select fires `change` on
  // each arrow key.
  function styleControl() {
    return h(
      'label',
      { class: 'sel g-style' },
      h('span', { class: 'faint' }, t('styleLabel')),
      h(
        'select',
        {
          'aria-label': t('styleAria'),
          onchange: (ev) => {
            storeStyle(ev.target.value);
            refocusStyle = true;
            ctx.navigate(hashOf(ctx, { ...f, style: ev.target.value }), { keepFocus: true });
          },
        },
        STYLES.map((st) => h('option', { value: st.id, selected: st.id === theme.id }, st.name)),
      ),
    );
  }

  // ---- the parts that follow the display filters --------------------------
  const visible = () => g.edges.map((e, k) => k).filter((k) => shows(f, g.edges[k]));

  function setFilters(next) {
    Object.assign(f, next);
    history.replaceState(null, '', hashOf(ctx, f));
    ctl.redraw();
  }

  function renderFilters() {
    buildFilters(filterBox, ctx, f, g, theme, setFilters);
  }

  // Every proposed contradiction between the memories the status filters
  // admit, drawn or not (the limit, an opened scope).
  const allContradictions = (g.scope_edges || []).reduce((n, row) => n + (((row.kinds || {}).contradicts || {}).proposed || 0), 0);

  function renderNotes(ks) {
    const shown = ks.map((k) => g.edges[k]);
    const contradictions = ks.filter((k) => g.edges[k].kind === 'contradicts' && g.edges[k].status === 'proposed');
    mount(
      alertBox,
      contradictions.length
        ? alertBanner(
            'Attention',
            t('alertContradictions', contradictions.length, allContradictions),
            null,
            h('button', { type: 'button', class: 'btn sm solid', onclick: () => ctl.pinEdge(contradictions[0], true) }, 'Review first'),
          )
        : null,
    );
    const notes = [];
    if (g.truncated) {
      notes.push(h('div', { class: 'note', role: 'status' }, `Showing ${fmt(g.shown_nodes)} of ${fmt(g.total_nodes)} memories: the most connected first, then the most read. Pick a top-level scope to see the rest.`));
    }
    const dangling = shown.filter((e) => e.state === 'dangling' && (e.dst_store || !byId.has(e.dst))).length;
    const unknown = shown.filter((e) => e.state === 'unknown').length;
    if (dangling || unknown) {
      const bits = [];
      if (dangling) bits.push(t('noteDangling', dangling));
      if (unknown) bits.push(t('noteUnknown', unknown));
      notes.push(h('div', { class: 'note' }, bits.join('; ') + '.'));
    }
    mount(notesBox, notes);
  }

  renderFilters();
  renderNotes(visible());

  if (!g.nodes.length) {
    mount(graphBox, h('p', { class: 'graph-empty muted' }, f.top_scope ? t('emptyScope') : t('empty')));
    mount(card, h('div', { class: 'eyebrow' }, 'Details'), h('p', { class: 'hint' }, 'Nothing to show.'));
    return;
  }
  // The layout: the server's, sent with this response and keyed by its node
  // and edge order (an opened scope is scope-force by sub-scope whatever the
  // style; otherwise the style's own, graph/layouts.js). scope-force's
  // carries each memory's region (`lay.groups`: its sub-scope in an opened
  // scope) and, for an opened scope, the far scopes' directions.
  const labels = g.nodes.map((n) => shortLabel(n.summary));
  const layoutName = opened ? 'scope-force' : theme.layout.name;
  // The box's size, read once here, while the page is cheap to lay out (no
  // graph in it yet), and kept current by the resize observer below: every
  // read of it while the graph is built would force a style and layout pass
  // over thousands of new SVG elements, and the paint does that pass anyway.
  const boxSize = { w: graphBox.clientWidth, h: graphBox.clientHeight };
  let res;
  try {
    const lay = layoutName === 'grid' ? decodeGrid(g.layout, g) : decodeForce(g.layout, g, opened ? 'sub' : 'top');
    res = { key: serverKey(g.layout), lay, source: 'server' };
  } catch (e) {
    mount(graphBox, failed(ctx, e, t));
    return;
  }
  const groupKeys = res.lay.groups || g.nodes.map((n) => n.top_scope || '');
  // `source`: where the layout came from (always the server now), for the
  // browser bench.
  performance.mark('graph:layout', { detail: { source: res.source } });
  const lay = res.lay;
  const viewKey = p.id + '|' + hashKey(res.key);

  // ---- the surface: what draws the graph ---------------------------------------
  // A canvas style (`renderer = 'canvas'`, Plain) draws through the core
  // canvas host (../graph/canvas/host.js), an SVG one (Grid) through
  // ../graph/surface-svg.js; both have the same members (surface-svg.js
  // docs), so nothing below names a style. An opened scope is laid out by
  // scope-force for every style: a canvas style draws it only when that is
  // its own layout (its backdrop expects it); any other draws the core's
  // neutral SVG regions. A browser with no 2D canvas gets the SVG hooks.
  const P = (i) => [lay.pos[2 * i], lay.pos[2 * i + 1]];
  const ownLayout = theme.layout.name === layoutName;
  const asCanvas = theme.renderer === 'canvas' && !!theme.canvas && (!opened || ownLayout) && canvasSupported();
  // An opened scope's regions are its sub-scopes: a style laid out by
  // scope-force draws them as its own regions (it reads each node's group
  // as its top scope).
  const backdropOf = opened && ownLayout ? { ...g, nodes: g.nodes.map((n, i) => ({ ...n, top_scope: groupKeys[i] })) } : g;
  let edgeEls = [];
  let adj = [];
  // The view a zoom gesture started from, while one runs (gestureTo), and
  // whether a pan (canvas) or a zoom started it.
  let shown = null;
  let shownBy = null;
  let gestureTimer = null;
  const cb = {
    hover: (sel) => hover(sel),
    pin: (sel, focusCard) => pin(sel, focusCard),
    unpin: () => unpin(),
    quiet: () => quietFocus,
    busy: () => !!shown,
    dragged: () => dragged,
  };
  let surface = null;
  if (asCanvas) {
    surface = canvasSurface({ g: backdropOf, lay, labels, theme, box: graphBox, boxSize, cb, ariaLabel: (m) => t('canvasAria', g.nodes.length, m) });
    performance.mark('graph:backdrop');
  }
  if (!surface) {
    // The style's backdrop: under the relations and over them (Grid: scope
    // lines and their badges); the neutral regions for another style's
    // opened scope.
    const backdrop = !opened ? theme.drawBackdrop(g, lay) || {} : ownLayout ? theme.drawBackdrop(backdropOf, lay) || {} : drawRegions(groupKeys, lay);
    performance.mark('graph:backdrop');
    surface = svgSurface({ g, lay, labels, theme, backdrop, cb });
  }
  performance.mark('graph:nodes');
  // The surface's own box, which a zoom gesture transforms (gestureTo): a
  // transform on the <svg> itself re-lays it out and re-paints it.
  const pane = h('div', { class: 'g-pane' }, surface.el);
  mount(graphBox, pane, tip, hint);
  if (surface.dispose) liveSurface = surface.dispose;
  performance.mark('graph:mounted');

  // ---- an opened scope's far scopes: one tag each, stubs into it ----------
  // Placed once from the unfiltered counts (so a display filter never moves
  // a tag; one with nothing left under the filters is not drawn).
  let viewBounds = lay.bounds;
  const tagByName = new Map();
  if (opened && g.stub_scopes && g.stub_scopes.length) {
    const bw = boxSize.w || 800;
    const bh = boxSize.h || 500;
    // Each far scope's direction on the scope overview (the server's).
    const dirs = lay.dirs || new Map();
    const tags = g.stub_scopes
      .slice()
      .sort((a, b) => b.count - a.count || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
      .map((sc) => ({ name: sc.name, text: tagText(sc.name, sc.count, sc.contradictions) }));
    const placed = placeTags(lay.bounds, dirs, tags, bw, bh);
    viewBounds = placed.bounds;
    for (const tg of placed.tags) tagByName.set(tg.name, tg);
  }

  /** Stubs from memories to their far scope's tag, and the tags, under the display filters. */
  function drawStubs() {
    if (!tagByName.size) return;
    const stubs = [];
    for (const st of g.stubs || []) {
      const i = byId.get(st.node);
      const tg = tagByName.get(st.scope);
      const ft = filtered(st, f);
      if (i === undefined || !tg || !ft.count) continue;
      const [x, y] = P(i);
      let [x2, y2] = [tg.ax, tg.ay];
      // Zoomed in (cut mode): a stub whose memory is off screen is not
      // drawn, one whose tag is off screen is cut short, like a relation.
      if (cutMode) {
        const sc = (boxSize.w || 1) / view.w;
        const inView = (qx, qy) => qx >= view.x && qx <= view.x + view.w && qy >= view.y && qy <= view.y + view.h;
        if (!inView(x, y)) continue;
        if (!inView(x2, y2)) {
          const dx = x2 - x;
          const dy = y2 - y;
          const len = Math.sqrt(dx * dx + dy * dy) || 1;
          const reach = Math.min(len, 30 / sc);
          x2 = x + (dx / len) * reach;
          y2 = y + (dy / len) * reach;
        }
      }
      stubs.push({ i, x1: x, y1: y, x2, y2, w: 0.8 + 0.45 * Math.min(4, ft.count - 1), contra: !!ft.contradictions });
    }
    // Many stubs would veil the memories: past STUBS_FAINT they are drawn
    // fainter and come up with their memory's highlight.
    surface.setStubs(stubs, stubs.length > STUBS_FAINT);
    const tags = [];
    for (const sc of g.stub_scopes) {
      const tg = tagByName.get(sc.name);
      const ft = filtered(sc, f);
      if (!tg || !ft.count) continue;
      tags.push({ tg, name: sc.name, count: ft.count, contradictions: ft.contradictions, aria: t('tagAria', scopeName(sc.name), ft.count, ft.contradictions), go: () => (location.hash = hashOf(ctx, { ...f, top_scope: scopeKey(sc.name) })) });
    }
    surface.setTags(tags);
  }

  // ---- relations (redrawn when the display filters change) ----------------
  // Built relations by index, kept while what they were drawn for
  // (`builtKey`: the scale, and the view in cut mode) holds. A display
  // filter then only hides and shows them instead of building every drawn
  // relation again: at 487 relations that was half of a toggle (SVG). They
  // stay in index order, as a rebuild would put them, so a toggle never
  // changes what overlaps what. A relation is built the first time it is
  // shown (`undefined`: not yet; `null`: nothing to draw).
  let built = [];
  let builtKey = null;
  function buildEdge(k, scale, onScreen) {
    const e = g.edges[k];
    const si = byId.get(e.src);
    const ti = e.dst_store || !byId.has(e.dst) ? -1 : byId.get(e.dst);
    if (cutMode && ti >= 0) {
      const a = P(si);
      const b = P(ti);
      const ina = onScreen(a);
      const inb = onScreen(b);
      if (!ina && !inb) return null;
      if (!ina || !inb) {
        // A short piece at the end on screen, still drawn source → target
        // so a style's direction cue (taper, chevron) keeps its meaning.
        const [p0, p1] = ina ? [a, b] : [b, a];
        const dx = p1[0] - p0[0];
        const dy = p1[1] - p0[1];
        const len = Math.sqrt(dx * dx + dy * dy) || 1;
        const reach = Math.min(len, 30 / scale);
        const q = [p0[0] + (dx / len) * reach, p0[1] + (dy / len) * reach];
        const pts = ina ? [a, q] : [q, b];
        const ends = ina ? { rs: radius(g.nodes[si]) + 4, rt: 0, stub: true, scale } : { rs: 0, rt: radius(g.nodes[ti]) + 4, stub: false, scale };
        return surface.edge(k, e, pts, ends, true);
      }
    }
    // `scale`: screen px per layout unit now, for a style that sizes
    // what it draws along a relation by the zoom.
    return surface.edge(k, e, lay.routes[k], { rs: radius(g.nodes[si]) + 4, rt: ti >= 0 ? radius(g.nodes[ti]) + 4 : 9, stub: ti < 0, scale }, false);
  }
  function drawEdges() {
    const ks = visible();
    const scale = view ? (boxSize.w || 1) / view.w : 1;
    drawnScale = scale;
    // Zoomed to 3× Fit or more on a big graph: a relation with one end off
    // screen is drawn as a short stub from the end on screen, and one with
    // both ends off is not drawn (module docs).
    cutMode = big && !!view && fitView().w / view.w >= CUT_ZOOM;
    const pad = 8 / scale;
    const onScreen = (q) => q[0] >= view.x - pad && q[0] <= view.x + view.w + pad && q[1] >= view.y - pad && q[1] <= view.y + view.h + pad;
    // In cut mode a relation's build depends on the view only through which
    // of its ends are on screen: the key is that, per relation, so a
    // settled pan that put no relation on or off screen rebuilds nothing
    // (and a canvas then copies the pan instead of drawing it again).
    let key = `${scale}`;
    if (cutMode) {
      const ends = new Array(g.edges.length);
      const on = (i) => onScreen([lay.pos[2 * i], lay.pos[2 * i + 1]]);
      for (let k = 0; k < g.edges.length; k++) {
        const e = g.edges[k];
        const ti = e.dst_store || !byId.has(e.dst) ? -1 : byId.get(e.dst);
        ends[k] = ti < 0 ? 0 : (on(byId.get(e.src)) ? 1 : 0) + (on(ti) ? 2 : 0);
      }
      key = `cut|${scale}|${ends.join('')}`;
    }
    if (key !== builtKey) {
      builtKey = key;
      built = new Array(g.edges.length);
      surface.resetEdges();
    }
    edgeEls = new Array(g.edges.length).fill(null);
    adj = g.nodes.map(() => []);
    const want = new Uint8Array(g.edges.length);
    for (const k of ks) {
      const e = g.edges[k];
      const si = byId.get(e.src);
      const ti = e.dst_store || !byId.has(e.dst) ? -1 : byId.get(e.dst);
      // Adjacency counts every visible relation, drawn whole, cut or not
      // (the hub ring, tooltip and card must not change with the view).
      adj[si].push(k);
      if (ti >= 0) adj[ti].push(k);
      if (built[k] === undefined) built[k] = buildEdge(k, scale, onScreen);
      if (built[k]) {
        edgeEls[k] = built[k];
        want[k] = 1;
      }
    }
    surface.placeEdges(built, want);
    for (let i = 0; i < g.nodes.length; i++) surface.setHub(i, adj[i].length >= 2);
    return ks;
  }

  // ---- pan / zoom -----------------------------------------------------------
  let view = viewports.get(viewKey) || null;
  let drawnScale = null;
  let settleTimer = null;
  let cutMode = false;
  /** A view settled: the relations are rebuilt when the zoom moved far, or in (or out of) cut mode. */
  function settle(now) {
    if (drawnScale === null) return;
    const cutNow = big && fitView().w / view.w >= CUT_ZOOM;
    if (cutNow || cutNow !== cutMode || (theme.redrawOnZoom && theme.redrawOnZoom(drawnScale, now))) {
      drawEdges();
      drawStubs();
      highlight(hovered || pinned);
    }
  }
  function apply() {
    if (shown) {
      clearTimeout(gestureTimer);
      shown = null;
      shownBy = null;
      pane.classList.remove('zooming');
      surface.gesture(false);
      pane.style.transform = '';
    }
    const scale = (boxSize.w || 1) / view.w;
    surface.show(view, scale);
    if (surface.composited) {
      // A canvas draws the settled view in this task (the transform comes
      // off in it too, so no frame shows either half alone), and the
      // relation rules run first so it draws once.
      settle(scale);
    } else if (theme.zoomed || theme.redrawOnZoom || big) {
      // A style that sizes detail along a relation by the zoom may ask for
      // the relations to be redrawn once a zoom settles far enough from the
      // one they were drawn at (Plain: dashes, chevrons, zigzags). Only
      // then, and only the relations: never per frame. A big graph also
      // redraws when a view settles in (or out of) the zoomed-in cut mode,
      // and on every settle while in it, since what is on screen moved.
      clearTimeout(settleTimer);
      settleTimer = setTimeout(() => {
        if (!surface.el.isConnected) return;
        const now = (boxSize.w || 1) / view.w;
        surface.settled(now);
        settle(now);
      }, 160);
    }
    viewports.set(viewKey, { ...view });
    while (viewports.size > 8) viewports.delete(viewports.keys().next().value);
  }
  /** The view Fit shows: every memory (and an opened scope's tags). */
  function fitView() {
    const b = viewBounds;
    const aspect = (boxSize.h || 400) / (boxSize.w || 600);
    // Keep the box's aspect so a drag maps 1:1 and nothing is distorted.
    let w = b.w;
    let hh = b.w * aspect;
    if (hh < b.h) {
      hh = b.h;
      w = b.h / aspect;
    }
    return { x: b.x + (b.w - w) / 2, y: b.y + (b.h - hh) / 2, w, h: hh };
  }
  // The view object fit() last set: any other move makes a new one.
  let fitted = null;
  function fit() {
    view = fitView();
    fitted = view;
    apply();
  }
  /** Whether the view is what Fit shows for the box as it is now (to half a unit). */
  function atFit() {
    if (!view || view === fitted) return true;
    const f = fitView();
    return Math.abs(view.x - f.x) < 0.5 && Math.abs(view.y - f.y) < 0.5 && Math.abs(view.w - f.w) < 0.5 && Math.abs(view.h - f.h) < 0.5;
  }
  /** The view `factor` times as wide, around (cx, cy) (default: its centre). */
  function zoomedView(factor, cx, cy) {
    const px = cx ?? view.x + view.w / 2;
    const py = cy ?? view.y + view.h / 2;
    const w = Math.min(Math.max(view.w * factor, 120), viewBounds.w * 6 + 2000);
    const k = w / view.w;
    return { x: px - (px - view.x) * k, y: py - (py - view.y) * k, w, h: view.h * k };
  }
  function zoom(factor, cx, cy) {
    view = zoomedView(factor, cx, cy);
    apply();
  }
  // A wheel or pinch zoom (and, on a canvas surface, a drag pan) moves the
  // drawn map as one composited layer (a CSS transform of the surface from
  // the view it shows, `shown`) and sets the view only once the gesture
  // settles: re-painting every memory and relation at each step cost most
  // of a zoom frame (measured in docs/contributors/dashboard-performance.md).
  // Anything else that moves the view goes through apply(), which settles a
  // gesture first.
  function gestureTo(next, by) {
    if (!shown) {
      shown = { ...view };
      shownBy = by;
      pane.classList.add('zooming');
      surface.gesture(true);
    }
    view = next;
    const a = shown.w / view.w;
    const bx = ((shown.x - view.x) * (boxSize.w || 1)) / view.w;
    const by2 = ((shown.y - view.y) * (boxSize.h || 1)) / view.h;
    pane.style.transform = `translate(${bx}px, ${by2}px) scale(${a})`;
    clearTimeout(gestureTimer);
    gestureTimer = setTimeout(apply, 160);
  }
  function gestureZoom(factor, cx, cy) {
    gestureTo(zoomedView(factor, cx, cy), 'zoom');
  }
  function centerOn(x, y) {
    view = { ...view, x: x - view.w / 2, y: y - view.h / 2 };
    apply();
  }
  const pointerEl = surface.pointerEl;
  const toMap = (clientX, clientY) => {
    // Mid-gesture the surface's box is transformed and shows `shown` whole.
    const v = shown || view;
    const rect = pointerEl.getBoundingClientRect();
    return [v.x + ((clientX - rect.left) / rect.width) * v.w, v.y + ((clientY - rect.top) / rect.height) * v.h];
  };
  // From the observed box size: reading clientWidth here, right after the
  // tooltip is mounted, forced a layout on every hover.
  const toScreen = (x, y) => {
    const w = boxSize.w || graphBox.clientWidth;
    const hh = boxSize.h || graphBox.clientHeight;
    return [((x - view.x) / view.w) * w, ((y - view.y) / view.h) * hh];
  };

  let dragged = false;
  const pointers = new Map();
  let start = null;
  // A gesture restarts whenever the number of fingers changes, so a pinch
  // never compounds and lifting one finger does not jump the view.
  function restart() {
    const pts = [...pointers.values()];
    start = { view: { ...view }, x: pts[0] ? pts[0][0] : 0, y: pts[0] ? pts[0][1] : 0, dist: null, n: pts.length };
    if (pts.length >= 2) start.dist = Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) || 1;
  }
  pointerEl.addEventListener('pointerdown', (ev) => {
    pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
    if (pointers.size === 1) dragged = false;
    restart();
    // Engage the graph: focus it so the wheel zooms from now on.
    if (!graphBox.contains(document.activeElement)) graphBox.focus({ preventScroll: true });
  });
  pointerEl.addEventListener('pointermove', (ev) => {
    if (!pointers.has(ev.pointerId) || !start) return;
    pointers.set(ev.pointerId, [ev.clientX, ev.clientY]);
    if (pointers.size !== start.n) restart();
    if (shown && shownBy !== 'pan' && pointers.size < 2) apply();
    const rect = pointerEl.getBoundingClientRect();
    if (pointers.size >= 2 && start.dist) {
      const [a, b] = [...pointers.values()];
      const dist = Math.hypot(a[0] - b[0], a[1] - b[1]) || 1;
      const [cx, cy] = toMap((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
      // Target width relative to the gesture's start, as a factor of now.
      gestureZoom((start.view.w * start.dist) / dist / view.w, cx, cy);
      dragged = true;
      return;
    }
    const dx = ev.clientX - start.x;
    const dy = ev.clientY - start.y;
    if (!dragged && Math.hypot(dx, dy) < 4) return;
    if (!dragged) pointerEl.setPointerCapture(ev.pointerId);
    dragged = true;
    const next = { ...view, x: start.view.x - (dx / rect.width) * view.w, y: start.view.y - (dy / rect.height) * view.h };
    // A canvas pans as a gesture too (it would redraw everything per move).
    if (surface.composited) gestureTo(next, 'pan');
    else {
      view = next;
      apply();
    }
  });
  const end = (ev) => {
    pointers.delete(ev.pointerId);
    if (pointers.size) restart();
    else start = null;
    // A pan settles when the pointer lifts.
    if (shown && shownBy === 'pan' && !pointers.size) apply();
    // `dragged` stays set through the click that follows the pointerup.
    setTimeout(() => {
      if (!pointers.size) dragged = false;
    }, 0);
  };
  pointerEl.addEventListener('pointerup', end);
  pointerEl.addEventListener('pointercancel', end);
  let hintTimer = null;
  graphBox.addEventListener(
    'wheel',
    (ev) => {
      const engaged = graphBox.contains(document.activeElement) || ev.ctrlKey || ev.metaKey;
      if (!engaged) {
        // Let the page scroll; say how to zoom.
        hint.hidden = false;
        clearTimeout(hintTimer);
        hintTimer = setTimeout(() => (hint.hidden = true), 1400);
        return;
      }
      ev.preventDefault();
      // Only when shown: setting it again re-lays out the box on every step.
      if (!hint.hidden) hint.hidden = true;
      const [cx, cy] = toMap(ev.clientX, ev.clientY);
      gestureZoom(Math.exp(ev.deltaY * 0.0015), cx, cy);
    },
    { passive: false },
  );

  // Keyboard: the graph is one tab stop; ] and [ walk the memories, or the
  // selected memory's panel rows (stepRow).
  const selectedRows = () => !!(pinned && pinned.node !== undefined && panelRows.length);
  // Top to bottom, then left to right; sorted on the first step, since a
  // 2k-memory sort cost the first paint ~1.3 ms (measured).
  let walk = null;
  function stepNode(dir) {
    if (!walk) walk = [...g.nodes.keys()].sort((a, b) => lay.pos[2 * a + 1] - lay.pos[2 * b + 1] || lay.pos[2 * a] - lay.pos[2 * b]);
    // -1 for the graph box itself (no memory focused): the walk starts at an end.
    const at = stepIndex(walk, surface.nodeIndexOf(document.activeElement), dir);
    if (at < 0) return;
    const i = walk[at];
    const [x, y] = P(i);
    if (x < view.x || x > view.x + view.w || y < view.y || y > view.y + view.h) centerOn(x, y);
    surface.focusNode(i);
  }
  graphBox.addEventListener('keydown', (ev) => {
    const onNode = ev.target !== graphBox && surface.nodeIndexOf(ev.target) >= 0;
    if (ev.target !== graphBox && !onNode) return;
    const step = ev.shiftKey ? 0.5 : 0.15;
    const keys = {
      // A new object, never a write into it: atFit() knows Fit's by identity.
      ArrowLeft: () => (view = { ...view, x: view.x - view.w * step }),
      ArrowRight: () => (view = { ...view, x: view.x + view.w * step }),
      ArrowUp: () => (view = { ...view, y: view.y - view.h * step }),
      ArrowDown: () => (view = { ...view, y: view.y + view.h * step }),
    };
    if (keys[ev.key]) {
      keys[ev.key]();
      apply();
    } else if (ev.key === '+' || ev.key === '=') zoom(1 / 1.3);
    else if (ev.key === '-' || ev.key === '_') zoom(1.3);
    else if (ev.key === '0') fit();
    else if ((ev.key === ']' || ev.key === '[') && selectedRows()) stepRow(ev.key === ']' ? 1 : -1);
    else if (ev.key === ']') stepNode(1);
    else if (ev.key === '[') stepNode(-1);
    else if (ev.key === 'Enter' && !onNode && selectedRows() && rowAt >= 0 && panelRows[rowAt].go) panelRows[rowAt].go();
    else if (ev.key === 'Escape') {
      unpin();
      graphBox.focus();
    } else return;
    ev.preventDefault();
  });
  // The panel takes ] / [ and Escape too, so stepping goes on from a row
  // (a review's own confirm step keeps its Escape: it stops it there).
  card.addEventListener('keydown', (ev) => {
    if ((ev.key === ']' || ev.key === '[') && selectedRows()) {
      ev.preventDefault();
      stepRow(ev.key === ']' ? 1 : -1);
    } else if (ev.key === 'Escape' && pinned) {
      ev.preventDefault();
      unpin();
      graphBox.focus();
    }
  });
  if (view) apply();
  else fit();
  performance.mark('graph:view');
  if (typeof ResizeObserver === 'function') {
    let lastW = boxSize.w;
    let lastH = boxSize.h;
    const obs = new ResizeObserver(() => {
      if (!graphBox.isConnected) {
        obs.disconnect();
        if (resizeObs === obs) resizeObs = null;
        if (surface.dispose) surface.dispose();
        return;
      }
      // Layout is clean here: reading the box costs nothing.
      const w = graphBox.clientWidth;
      const hh = graphBox.clientHeight;
      if (Math.abs(w - lastW) > 2) {
        // Asked of the old box, before boxSize moves. A view at Fit stays
        // at Fit; a zoomed or panned one (a scrollbar coming or going, a
        // window resize) keeps its centre and its pixels per unit, so the
        // memory the reader was looking at stays put.
        const wasFit = atFit();
        const oldW = boxSize.w || w;
        boxSize.w = w;
        boxSize.h = hh;
        lastW = w;
        lastH = hh;
        if (wasFit || !w || !hh) fit();
        else {
          const cx = view.x + view.w / 2;
          const cy = view.y + view.h / 2;
          const vw = (view.w * w) / oldW;
          const vh = (vw * hh) / w;
          view = { x: cx - vw / 2, y: cy - vh / 2, w: vw, h: vh };
          apply();
        }
        return;
      }
      boxSize.w = w;
      boxSize.h = hh;
      if (surface.composited && view && (boxSize.w !== lastW || boxSize.h !== lastH)) {
        // A canvas keeps its own view of the box (the SVG's viewBox does
        // this itself): any other change re-fits that view to the new box,
        // or hit testing and the drawing would use the old height.
        lastW = boxSize.w;
        lastH = boxSize.h;
        apply();
      }
    });
    obs.observe(graphBox);
    resizeObs = obs;
  }

  // ---- highlighting, the tooltip and the card -----------------------------
  // Set while ] / [ moves focus to a neighbour: its focus is not a hover.
  let quietFocus = false;
  let pinned = null; // {edge: k} | {node: i}
  let hovered = null; // the same, while hovered or focused
  /**
   * What a focus lights, for the surface to draw (surface-svg.js
   * `highlight`): a memory, its relations, stubs and neighbours (`.nb`),
   * or a relation and its two ends; plus the lit labels placed again among
   * themselves (`relabel`).
   */
  function highlight(sel) {
    hiddenNames = [];
    if (!sel) {
      surface.highlight(null);
      return;
    }
    const plan = { on: [], nb: new Set(), edges: [], stubsOf: -1, moves: [], nolbl: [] };
    const seen = new Set();
    const markNode = (i, nb) => {
      if (!seen.has(i)) {
        seen.add(i);
        plan.on.push(i);
      }
      if (nb) plan.nb.add(i);
    };
    if (sel.node !== undefined) {
      plan.stubsOf = sel.node;
      for (const k of adj[sel.node]) {
        if (edgeEls[k]) plan.edges.push(k);
        const e = g.edges[k];
        for (const id of [e.src, e.dst]) if (byId.has(id) && !(id === e.dst && e.dst_store) && byId.get(id) !== sel.node) markNode(byId.get(id), true);
      }
      // Last, so a self-relation never marks the focused memory a neighbour.
      markNode(sel.node, false);
      relabel(plan, [sel.node, ...neighboursOf(sel.node)]);
    } else {
      const e = g.edges[sel.edge];
      if (edgeEls[sel.edge]) plan.edges.push(sel.edge);
      const ends = [];
      for (const id of [e.src, e.dst]) if (!(id === e.dst && e.dst_store) && byId.has(id)) ends.push(byId.get(id));
      for (const i of ends) markNode(i);
      relabel(plan, ends);
    }
    surface.highlight(plan);
  }

  /** Memory `i`'s neighbours on the graph (indices, once each, not `i`). */
  function neighboursOf(i) {
    const out = new Set();
    for (const k of adj[i]) {
      const e = g.edges[k];
      for (const id of [e.src, e.dst]) if (byId.has(id) && !(id === e.dst && e.dst_store) && byId.get(id) !== i) out.add(byId.get(id));
    }
    return [...out];
  }

  // The labels a focus shows are placed again among themselves, so none
  // overlaps another (the layout placed them against every memory, and many
  // had no spot there). O(degree): only the lit memories take part; the
  // focused one (first) is placed first and always shown. A label that still
  // finds no spot is hidden (`.nolbl`) and named in the tooltip instead (the
  // panel lists every neighbour anyway). The surface puts moved labels back
  // on the next highlight.
  let hiddenNames = [];
  function relabel(plan, idx) {
    if (idx.length < 2) return;
    const pos = [];
    const nodes = idx.map((i, at) => {
      const [x, y] = P(i);
      pos.push(x, y);
      const n = g.nodes[i];
      return { id: n.id, r: radius(n), label: labels[i], degree: at === 0 ? 1e9 : n.degree, weight: reads(n) };
    });
    const out = placeLabels(nodes, pos, [], { corners: true });
    out.forEach((lp, at) => {
      const i = idx[at];
      if (!lay.labels[i]) return;
      if (!lp.placed && at > 0) {
        plan.nolbl.push(i);
        hiddenNames.push(labels[i]);
        return;
      }
      plan.moves.push([i, lp.x, lp.y, lp.anchor]);
    });
  }

  /**
   * Hover / focus: highlight and a tooltip. Never touches the card.
   *
   * Leaving is applied a frame later and cancelled by the next enter: moving
   * from one memory to the next fires leave then enter in one task, and
   * taking `.has-focus` off the <svg> and putting it back costs Blink an
   * invalidation walk over every memory and relation each time (measured
   * ~8 ms at 800 memories, against ~1 ms for the enter alone).
   */
  let leaveFrame = 0;
  function hover(sel) {
    if (!sel) {
      // Nothing hovered (a leave the map made moving under the pointer).
      if (!hovered && !leaveFrame) return;
      if (!leaveFrame) {
        leaveFrame = requestAnimationFrame(() => {
          leaveFrame = 0;
          showHover(null);
        });
      }
      return;
    }
    if (leaveFrame) {
      cancelAnimationFrame(leaveFrame);
      leaveFrame = 0;
    }
    showHover(sel);
  }
  function showHover(sel) {
    hovered = sel;
    highlight(sel || pinned);
    if (!sel) {
      tip.hidden = true;
      return;
    }
    let x;
    let y;
    // A memory's tooltip sits in the corner of the box away from it, so it
    // never covers the neighbour labels its focus just revealed; none for the
    // selected memory, whose panel says it all.
    let corner = false;
    if (sel.node !== undefined) {
      if (pinned && pinned.node === sel.node) {
        tip.hidden = true;
        return;
      }
      const n = g.nodes[sel.node];
      [x, y] = P(sel.node);
      corner = true;
      const more = hiddenNames.length ? h('span', { class: 'tip-more' }, t('tipMore', hiddenNames.slice(0, 4), hiddenNames.length)) : null;
      mount(tip, h('strong', null, n.summary), h('span', { class: 'muted' }, ` · ${TYPE_LABEL[n.type] || n.type} · ${plural(adj[sel.node].length, 'relation')}`), more);
    } else {
      const e = g.edges[sel.edge];
      const m = along(lay.routes[sel.edge], 0.5);
      x = m.x;
      y = m.y;
      const name = (id) => (byId.has(id) && !(id === e.dst && e.dst_store) ? shortLabel(g.nodes[byId.get(id)].summary, 32) : shortId(id));
      mount(tip, h('strong', null, kindLabel(e.kind)), h('span', { class: 'muted' }, ` (${label(e.status)}) · ${name(e.src)} ${e.symmetric ? '↔' : '→'} ${name(e.dst)}`));
    }
    const [sx, sy] = toScreen(x, y);
    // Measured in the next frame, not here: reading its size now would force
    // the style recalc the focus classes just queued, inside the handler, and
    // then the frame recalculates again (graph.js module docs: hover cost).
    tip.hidden = false;
    tip.classList.add('measuring');
    const at = ++tipSeq;
    requestAnimationFrame(() => {
      if (at !== tipSeq || tip.hidden) return;
      const w = graphBox.clientWidth;
      const bh = graphBox.clientHeight;
      tip.style.maxWidth = Math.min(320, w - 16) + 'px';
      const tw = tip.offsetWidth;
      const th = tip.offsetHeight;
      if (corner) {
        tip.style.left = (sx < w / 2 ? w - tw - 8 : 8) + 'px';
        tip.style.top = (sy < bh / 2 ? bh - th - 8 : 8) + 'px';
      } else {
        tip.style.left = Math.max(8, Math.min(w - tw - 8, sx - tw / 2)) + 'px';
        tip.style.top = Math.max(8, sy - th - 14) + 'px';
      }
      tip.classList.remove('measuring');
    });
  }
  let tipSeq = 0;

  function pin(sel, focusCard) {
    pinned = sel;
    if (reviewNote && !(sel.node !== undefined && g.nodes[sel.node].id === reviewNote.node)) reviewNote = null;
    clearCur();
    let x;
    let y;
    if (sel.edge !== undefined) {
      const m = along(lay.routes[sel.edge], 0.5);
      x = m.x;
      y = m.y;
    } else [x, y] = P(sel.node);
    const inView = x > view.x && x < view.x + view.w && y > view.y && y < view.y + view.h;
    if (!inView || focusCard) centerOn(x, y);
    tip.hidden = true;
    highlight(pinned);
    renderCard();
    // On a narrow screen the card is below the graph: bring it into view.
    const stacked = window.matchMedia && window.matchMedia('(max-width: 980px)').matches;
    if (stacked) card.scrollIntoView({ block: 'start', behavior: 'smooth' });
    if (focusCard || stacked) {
      const head = card.querySelector('h3');
      if (head) {
        head.setAttribute('tabindex', '-1');
        head.focus({ preventScroll: !stacked && !focusCard });
      }
    }
  }
  function unpin() {
    if (!pinned) return;
    pinned = null;
    reviewNote = null;
    clearCur();
    highlight(null);
    renderCard();
  }

  function edgeEnd(e, which) {
    const id = which === 'src' ? e.src : e.dst;
    const i = byId.get(id);
    if (which === 'dst' && e.dst_store) {
      return h('span', null, h('span', { class: 'muted' }, e.state === 'unknown' ? 'In a store that cannot be checked here ' : e.state === 'dangling' ? 'Deleted, in store ' : 'In store '), h('span', { class: 'mono' }, `${shortId(e.dst_store)} · ${shortId(id)}`));
    }
    if (i === undefined) return h('span', null, h('span', { class: 'muted' }, 'Deleted memory '), h('span', { class: 'mono' }, shortId(id)));
    return h('a', { href: ctx.href('detail', p.id, id) }, g.nodes[i].summary);
  }

  // The review's result stays readable across the reload that shows the new
  // status: the reloaded graph pins the edge's source memory (from the
  // panel: the selected memory) and repeats it.
  let reviewNote = null;
  // The selected memory's panel rows, in panel order, and the one ] / [
  // last moved to (-1: none). A live region says which row that is when it
  // is not a memory on the graph (focus then stays on the graph box).
  let panelRows = [];
  let rowAt = -1;
  const announce = h('p', { class: 'sr-only', 'aria-live': 'polite' });
  // The neighbour the current row names, ringed (`.cur`) while focus stays
  // in the panel (a stacked phone layout, where the graph is off screen).
  let curNode = -1;
  function clearCur() {
    if (curNode >= 0) surface.setCur(curNode, false);
    curNode = -1;
  }
  function stepRow(dir) {
    if (rowAt >= 0 && panelRows[rowAt]) panelRows[rowAt].li.classList.remove('cur');
    clearCur();
    rowAt = rowAt < 0 ? (dir > 0 ? 0 : panelRows.length - 1) : (rowAt + dir + panelRows.length) % panelRows.length;
    const row = panelRows[rowAt];
    row.li.classList.add('cur');
    // Stacked (phone): the graph is far above the panel, so focus stays on
    // the row's own button and the neighbour is only ringed. Otherwise
    // focus goes to the neighbour on the graph (quietly: the selection's
    // highlight stays).
    const stacked = window.matchMedia && window.matchMedia('(max-width: 980px)').matches;
    quietFocus = true;
    try {
      if (row.node !== null) {
        const [x, y] = P(row.node);
        if (x < view.x || x > view.x + view.w || y < view.y || y > view.y + view.h) centerOn(x, y);
        surface.setCur(row.node, true);
        curNode = row.node;
      }
      const btn = row.li.querySelector('button');
      if (stacked && btn) {
        btn.focus({ preventScroll: true });
        row.li.scrollIntoView({ block: 'nearest' });
      } else {
        row.li.scrollIntoView({ block: 'nearest' });
        if (row.node !== null) surface.focusNode(row.node);
        else graphBox.focus({ preventScroll: true });
      }
    } finally {
      quietFocus = false;
    }
    // Always said in words ("Supported by: …"): a focused memory's own name
    // carries no direction. Cleared first so the same row twice is said twice.
    announce.textContent = '';
    requestAnimationFrame(() => {
      if (panelRows[rowAt] === row) announce.textContent = row.text;
    });
  }
  // `ids`: the memories to come back to, in order; the first still drawn
  // after the reload is selected (a loser the review superseded is gone
  // unless the Invalidated filter is on, so its other end takes over).
  const afterReview = (ids) => (out, text) => {
    afterReviewPins.set(p.id, { ids, text });
    // (Not after a navigation: the result would be pinned and announced the
    // next time this graph is opened, however much later.)
    setTimeout(() => {
      if (!ctx.isStale()) ctx.refresh();
      else if (afterReviewPins.get(p.id) && afterReviewPins.get(p.id).ids === ids) afterReviewPins.delete(p.id);
    }, 900);
  };
  const otherEnd = (e, id) => (e.dst_store ? null : e.src === id ? e.dst : e.src);
  /** The review's result line: empty when inserted, its text set a moment
   * later, so a screen reader announces it (a live region that arrives with
   * its text already in it often is not). */
  function noteEl(rn) {
    const el = h('p', { class: 'review-status', role: 'status', 'aria-live': 'polite', tabindex: '-1' });
    if (rn.said) el.textContent = rn.text;
    else
      setTimeout(() => {
        if (!el.isConnected) return;
        el.textContent = rn.text;
        rn.said = true;
      }, 120);
    return el;
  }

  /** The card shows the pinned memory or relation, or the graph summary. */
  function renderCard() {
    const sel = pinned;
    const top = (what) => h('div', { class: 'card-top' }, h('div', { class: 'eyebrow' }, `${what} · pinned`), h('button', { type: 'button', class: 'btn sm ghost', onclick: () => unpin() }, 'Unpin'));
    if (sel && sel.edge !== undefined) {
      panelRows = [];
      rowAt = -1;
      const e = g.edges[sel.edge];
      const src = g.nodes[byId.get(e.src)];
      const dstNode = !e.dst_store && byId.has(e.dst) ? g.nodes[byId.get(e.dst)] : null;
      mount(
        card,
        top('Relation'),
        h('h3', null, theme.edgeSample(e.kind, e.status, 40), ' ', kindLabel(e.kind)),
        h(
          'dl',
          null,
          h('dt', null, e.symmetric ? 'Between' : 'From'),
          h('dd', null, edgeEnd(e, 'src')),
          h('dt', null, e.symmetric ? 'And' : 'To'),
          h('dd', null, edgeEnd(e, 'dst')),
          h('dt', null, 'Status'),
          h('dd', null, h('span', { class: ['ep', 'st-' + e.status] }, label(e.status))),
          h('dt', null, 'Origin'),
          h('dd', null, `${e.origin} · ${score(e.confidence)}`),
          h('dt', null, 'Since'),
          h('dd', null, ago(e.created_at)),
          e.note ? [h('dt', null, 'Note'), h('dd', { class: 'clamp' }, e.note)] : null,
        ),
        e.state === 'dangling' ? h('p', { class: 'hint' }, 'The far end was deleted. The relation stays in the source file until someone unlinks it.') : null,
        e.state === 'unknown' ? h('p', { class: 'hint' }, 'The far end is in another store that this dashboard could not open, so it is unknown, not missing.') : null,
        e.status === 'proposed'
          ? [h('div', { class: 'eyebrow' }, 'Review'), reviewControls({ ...e, src_summary: src && src.summary, dst_summary: dstNode && dstNode.summary }, ctx, { onDone: afterReview([e.src, otherEnd(e, e.src)].filter(Boolean)) })]
          : null,
      );
      return;
    }
    if (sel && sel.node !== undefined) {
      const n = g.nodes[sel.node];
      const note = reviewNote && reviewNote.node === n.id ? noteEl(reviewNote) : null;
      const panel = memoryPanel({
        g,
        byId,
        i: sel.node,
        ks: adj[sel.node],
        f,
        t,
        theme,
        ctx,
        writes: !!(ctx.state.session && ctx.state.session.allow_writes),
        note,
        onClear: () => {
          unpin();
          graphBox.focus();
        },
        onSelect: (j) => pin({ node: j }, true),
        onOpenScope: (name) => (location.hash = hashOf(ctx, { ...f, top_scope: scopeKey(name) })),
        review: (e) => {
          const src = byId.has(e.src) ? g.nodes[byId.get(e.src)] : null;
          const dst = !e.dst_store && byId.has(e.dst) ? g.nodes[byId.get(e.dst)] : null;
          // After the reload, the selected memory comes back selected.
          return reviewControls({ ...e, src_summary: src && src.summary, dst_summary: dst && dst.summary }, ctx, { viewer: n.id, onDone: afterReview([n.id, otherEnd(e, n.id)].filter(Boolean)) });
        },
      });
      panelRows = panel.rows;
      rowAt = -1;
      mount(card, panel.parts, announce);
      return;
    }
    panelRows = [];
    rowAt = -1;
    const ks = visible();
    const shown = ks.map((k) => g.edges[k]);
    const proposed = shown.filter((e) => e.status === 'proposed');
    // Relations to undrawn memories, under the same chips as the drawn ones.
    const notDrawn = filtered({ kinds: (g.counts && g.counts.hidden_kinds) || {} }, f).count;
    mount(
      card,
      h('div', { class: 'eyebrow' }, 'Details'),
      reviewNote && reviewNote.node === null ? noteEl(reviewNote) : null,
      h('h3', null, t('cardTitle')),
      h('p', { class: 'hint' }, t('cardHint')),
      h(
        'dl',
        null,
        h('dt', null, 'Top-level scopes'),
        h('dd', null, fmt(g.scopes.filter((l) => l.name && l.shown > 0).length)),
        h('dt', null, 'Memories'),
        h('dd', null, g.truncated ? `${fmt(g.shown_nodes)} of ${fmt(g.total_nodes)}` : fmt(g.shown_nodes)),
        h('dt', null, 'Relations'),
        h('dd', null, ks.length === g.edges.length ? fmt(ks.length) : `${fmt(ks.length)} of ${fmt(g.edges.length)} (filtered)`),
        h('dt', null, 'Proposed'),
        h('dd', null, `${fmt(proposed.length)}${proposed.some((e) => e.kind === 'contradicts') ? ` (${fmt(proposed.filter((e) => e.kind === 'contradicts').length)} contradictions)` : ''}`),
        tagByName.size ? [h('dt', null, 'To other scopes'), h('dd', null, `${plural(g.stub_scopes.reduce((n, sc) => n + filtered(sc, f).count, 0), 'relation')} (tags around the graph)`)] : null,
        notDrawn ? [h('dt', null, 'Not drawn'), h('dd', null, `${plural(notDrawn, 'relation')} to memories not drawn here (past the memory limit)`)] : null,
      ),
    );
  }

  // ---- legend (the style's) -------------------------------------------------
  // The legend names the scopes drawn, with their drawn memories.
  // Below the graph, so built just after the first paint, like the table.
  afterPaint(() => {
    if (!ctx.isStale()) mount(legendBox, theme.legend({ ...g, scopes: g.scopes.filter((l) => l.shown > 0).map((l) => ({ ...l, count: l.shown })) }, t));
  });
  performance.mark('graph:legend');

  // ---- the relations table: proposed first, the rest on request -----------
  const PAGE = 100;
  let showAll = false;
  let limit = PAGE;
  /** The first draw's table, waiting for the frame after it (redraw). */
  let tableLater = false;
  let tableKs = null;
  /** One row of the table: relation `e` (index `k`). */
  const tableRow = ({ e, k }) =>
    h(
      'tr',
      { class: 'plain-row' },
      h('td', { class: 't' }, edgeEnd(e, 'src')),
      h('td', null, h('span', { class: 'kind' }, theme.edgeSample(e.kind, e.status, 30), kindLabel(e.kind))),
      h('td', { class: 't' }, edgeEnd(e, 'dst')),
      h('td', null, h('span', { class: ['ep', 'st-' + e.status] }, label(e.status)), e.state !== 'live' ? h('span', { class: 'faint' }, ` · ${FAR_END[e.state] || e.state}`) : null),
      h('td', null, e.origin),
      h('td', { class: 'n' }, score(e.confidence)),
      h('td', null, h('button', { type: 'button', class: 'btn sm', onclick: () => pin({ edge: k }, true) }, e.status === 'proposed' ? 'Review' : 'Show in graph')),
    );
  /** Rows built per idle slice when the table is built after a paint (each row draws a relation sample). */
  const TABLE_SLICE = 10;
  // `sliced`: built after a paint, so its rows past the first slice follow
  // in later idle slices (a whole page of them was a long task at a 4×
  // slower CPU); every other build is whole, since its caller may focus a row.
  function renderTable(ks, sliced = false) {
    tableLater = false;
    const rows = ks
      .map((k) => ({ e: g.edges[k], k }))
      .sort((a, b) => (a.e.status === 'proposed' ? 0 : 1) - (b.e.status === 'proposed' ? 0 : 1) || (a.e.kind === 'contradicts' ? 0 : 1) - (b.e.kind === 'contradicts' ? 0 : 1));
    const proposed = rows.filter((r) => r.e.status === 'proposed');
    const listed = showAll ? rows : proposed;
    const toggle = rows.length > proposed.length
      ? h(
          'button',
          {
            type: 'button',
            class: 'btn sm',
            'aria-expanded': String(showAll),
            onclick: () => {
              showAll = !showAll;
              limit = PAGE;
              renderTable(visible());
            },
          },
          showAll ? 'Show proposed only' : `Show all ${fmt(rows.length)} relations`,
        )
      : null;
    const more =
      listed.length > limit
        ? h(
            'button',
            {
              type: 'button',
              class: 'btn sm',
              onclick: (ev) => {
                limit += PAGE;
                const at = limit - PAGE;
                renderTable(visible());
                const row = tableBox.querySelectorAll('tbody tr')[at];
                const b = row && row.querySelector('button');
                if (b) b.focus();
                else ev.target.blur();
              },
            },
            `Show ${fmt(Math.min(PAGE, listed.length - limit))} more`,
          )
        : null;
    let tbody = null;
    mount(
      tableBox,
      secHead(
        'Relations',
        h('span', { class: 'faint num' }, showAll ? plural(rows.length, 'relation') : `${plural(proposed.length, 'proposed relation')} of ${fmt(rows.length)}`),
        toggle,
        h('a', { class: 'btn sm', href: ctx.href('relations', p.id, relationsQuery(f)) }, t('openInRelations')),
      ),
      listed.length
        ? h(
            'div',
            { class: 'tbox' },
            h(
              'table',
              { class: 'edges-table' },
              h('caption', { class: 'sr-only' }, showAll ? `Relations in the graph of ${p.name}, proposed ones first.` : `Proposed relations in the graph of ${p.name}.`),
              h(
                'thead',
                null,
                h('tr', null, ['From', 'Relation', 'To', 'Status', 'Origin', 'Confidence', ''].map((col, i) => h('th', { scope: 'col', class: i === 5 ? 'n' : null }, col))),
              ),
              (tbody = h('tbody', null, listed.slice(0, sliced ? Math.min(limit, TABLE_SLICE) : limit).map(tableRow))),
            ),
          )
        : h('p', { class: 'muted' }, rows.length ? 'Nothing awaits review here.' : 'No relations with these filters. Agents add relations with the link tool; NLI and embedding similarity propose them as memories are created.'),
      more,
    );
    if (!sliced || !tbody) return;
    const all = listed.slice(0, limit);
    const step = (at) => {
      // (A later build replaced this one: it stops.)
      if (at >= all.length || !tbody.isConnected || ctx.isStale()) return;
      tbody.append(...all.slice(at, at + TABLE_SLICE).map(tableRow));
      afterPaint(() => step(at + TABLE_SLICE));
    };
    afterPaint(() => step(TABLE_SLICE));
  }

  // `first`: the initial draw, which sets the bench's `graph:edges` mark.
  function redraw(first) {
    const ks = drawEdges();
    drawStubs();
    // A canvas draws now, so `graph:edges` includes its drawing.
    surface.flush();
    if (first === true) performance.mark('graph:edges');
    if (pinned && pinned.edge !== undefined && !edgeEls[pinned.edge]) pinned = null;
    highlight(pinned);
    // The first draw's filters and notes were built before the layout, from
    // the same filters (`ks` is `visible()`), so only a later redraw rebuilds them.
    if (first !== true) {
      renderFilters();
      renderNotes(ks);
    }
    // Below the graph, and its rows cost the first paint ~13 ms of layout
    // and a display filter ~4 ms of script (docs/contributors/dashboard-performance.md):
    // built just after the frame that shows the graph, from the latest
    // redraw's relations, unless something rebuilds it first.
    tableKs = ks;
    if (!tableLater) {
      tableLater = true;
      afterPaint(() => {
        if (tableLater && !ctx.isStale()) renderTable(tableKs, true);
      });
    }
    renderCard();
  }

  ctl.zoom = zoom;
  ctl.fit = fit;
  ctl.pinEdge = (k, focus) => pin({ edge: k }, focus);
  ctl.redraw = () => redraw(false);
  redraw(true);
  performance.mark('graph:built');
  const back = afterReviewPins.get(p.id);
  if (back) {
    afterReviewPins.delete(p.id);
    const id = back.ids.find((x) => byId.has(x));
    if (id === undefined) {
      // Neither end is drawn now: the summary card carries the result.
      reviewNote = { node: null, text: back.text };
      renderCard();
      const el = card.querySelector('.review-status');
      if (el) el.focus();
    } else {
      reviewNote = { node: id, text: id === back.ids[0] ? back.text : `${back.text} ${t('reviewMoved')}` };
      pin({ node: byId.get(id) }, true);
    }
  }
  if (f.memory) {
    const want = f.memory;
    f.memory = '';
    f.memory_scope = '';
    history.replaceState(null, '', hashOf(ctx, f));
    if (!byId.has(want)) notesBox.append(h('div', { class: 'note', role: 'status' }, t('noteMemoryNotDrawn')));
    else if (!back) pin({ node: byId.get(want) }, true);
  }
}
