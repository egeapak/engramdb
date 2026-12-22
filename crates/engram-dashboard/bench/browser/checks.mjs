// Browser checks of the graph view's interaction and accessibility, for
// either surface (the canvas host Plain draws through, the SVG Grid draws
// through): what a keyboard, a screen reader and a pointer get. Not embedded.
// Run by hand (README.md), and by CI's `frontend-browser` job against the
// runner's Chrome and a debug binary.
//
//   (cd bench/browser && npm ci)
//   node bench/browser/checks.mjs --stores /tmp/dash-bench \
//     [--bin target/release/engramdb] [--assets web] [--views s60:full,s1k:all,s10k:open]
//     [--styles plain,grid] [--dpr 2] [--viewport 1280x860] [--json out.json]
//     [--chrome /usr/bin/google-chrome] [--dump-dir out/]
//
// `--dump-dir`: when a copied-versus-whole or theme pixel bound fails, write
// both drawings and a mask of the differing pixels there as PNG files. The
// failure's detail says where the pixels differ (`box`) and what share of
// them carry colour fringes (`fringeNow`, `fringeKept`) either way.
//
// Per view and style it checks:
//   a11y_list      one focusable element per drawn memory, with the SVG `<g>`'s
//                  aria label (the canvas's list against Grid's SVG, in order)
//   banner_total   a graph cut at its limit gives the store's total of proposed
//                  contradictions beside the number drawn
//   canvas_role    a canvas surface's picture has role="img" and a label
//   keyboard       ] walks memories top to bottom (roving focus; from the graph
//                  box the first ] lands on the topmost memory, the first [
//                  on the bottommost), Enter selects
//                  (the panel's heading takes focus), ] / [ then walk the panel
//                  rows (focus on the neighbour, the live region speaks), Escape
//                  clears and returns focus to the graph
//   hover          the pointer over a memory names it in the tooltip (30
//                  memories) and shows the pointer cursor
//   click          a click on a memory selects it
//   relation       a relation pinned from the relations table is centred and
//                  carded; the pointer at its middle names it, a click pins it
//   filters        a display filter moves no memory, and (canvas) changes the
//                  drawn pixels when it hides relations, which come back
//                  when it is undone (to antialiasing: < 0.05 % of pixels
//                  off by more than 8 levels); the picture's label counts
//                  the relations shown; a drawing built from copies (margin,
//                  pans) is within antialiasing of one drawn whole (< 0.2 %
//                  of pixels off by more than 8 levels)
//   zoom           a wheel gesture settles (no transform left on the pane)
//   resize_view    a 16 px narrower window (a scrollbar) keeps a zoomed,
//                  panned view's centre and scale; at Fit the view re-fits
//   pan            (canvas) with a memory selected, a drag moves one flattened
//                  canvas that looks exactly like the layers it stands for, and
//                  the layers come back when it settles
//   patch          (canvas) after 12 hovers (each moving the patch canvas and
//                  redrawing it in a canvas that only grows) the picture
//                  equals the same hover drawn after the pointer left: no
//                  trail of an earlier patch
//   theme          (canvas) the drawing follows a light / dark switch (most
//                  of its pixels change) and comes back identical
//   resize         (canvas) after a height-only resize of the window the
//                  pointer still names the memory under it
//   tags           (opened scope) the pointer over a far-scope tag shows the
//                  pointer cursor, a click and Enter on its link open that scope
//   dispose        (canvas) leaving the graph empties every canvas the host held
//   console        no page error, no console error (a CSP violation is one)

import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
// The driver: `playwright-core` pinned in ./package.json (`npm ci` here; it
// carries no browser download), else a `playwright` found some other way (a
// global install through NODE_PATH, as these scripts were first run).
function loadChromium() {
  for (const name of ['playwright-core', 'playwright']) {
    try {
      return require(name).chromium;
    } catch (e) {
      if (e.code !== 'MODULE_NOT_FOUND') throw e;
    }
  }
  console.error('Playwright is not installed. Run `npm ci` in crates/engram-dashboard/bench/browser (see README.md).');
  process.exit(2);
}
const chromium = loadChromium();

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith('--') ? [...acc, [a.slice(2), all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : '1']] : acc), []),
);
if (!args.stores) {
  console.error('usage: node bench/browser/checks.mjs --stores <dir> [options]');
  process.exit(2);
}
const stores = resolve(args.stores);
// `--viewport 1600x1100`: the page size (the graph box is the page's width less the card, and min(70vh, 720px) tall).
const VIEWPORT = (([w, hh]) => ({ width: Number(w) || 1280, height: Number(hh) || 860 }))(String(args.viewport || '1280x860').split('x'));
const bin = args.bin ? resolve(args.bin) : fileURLToPath(new URL('../../../../target/release/engramdb', import.meta.url));
const VIEWS = (args.views || 's60:full,s1k:all,s10k:open').split(',').map((v) => v.split(':'));
const STYLES = (args.styles || 'plain,grid').split(',');
const children = new Set();

function startDashboard(size, port) {
  const env = {
    ...process.env,
    ENGRAMDB_DATA_DIR: join(stores, 'data'),
    ENGRAMDB_CONFIG_DIR: join(stores, 'conf'),
    ENGRAMDB_REGISTRY_PATH: join(stores, 'conf', 'registry.json'),
    ENGRAMDB_MODEL_CACHE_DIR: join(stores, 'models'),
    ENGRAMDB_OFFLINE: '1',
    ENGRAMDB_IN_PROCESS: '1',
    ENGRAMDB_DASHBOARD_CACHE_DIR: join(stores, 'cache'),
  };
  const argv = ['dashboard', '--no-open', '--json', '--port', String(port)];
  if (args.assets) argv.push('--assets-dir', resolve(args.assets));
  const child = spawn(bin, argv, { cwd: join(stores, size), env, stdio: ['ignore', 'pipe', 'inherit'] });
  children.add(child);
  child.on('exit', () => children.delete(child));
  return new Promise((res, rej) => {
    let out = '';
    const timer = setTimeout(() => rej(new Error('no token URL: ' + out)), 30000);
    child.stdout.on('data', (d) => {
      out += d;
      const m = out.match(/http[^"\s]*#token=[0-9a-f]+/);
      if (m) {
        clearTimeout(timer);
        res({ url: m[0], child });
      }
    });
    child.on('exit', (c) => rej(new Error(`dashboard exited (${c}): ${out}`)));
  });
}

/** The drawn memories' accessible elements, in document order: { i, label, x, y } (centre, client px). */
const MEMORIES = () => {
  const els = [...document.querySelectorAll('.g-a11y-node, svg.graph .nodes .node')];
  // relative to the box, so a page scroll moves nothing
  const o = document.querySelector('.graph-box').getBoundingClientRect();
  return els.map((el) => {
    const r = el.getBoundingClientRect();
    return { i: +el.getAttribute('data-i'), label: el.getAttribute('aria-label'), x: r.left - o.left + r.width / 2, y: r.top - o.top + r.height / 2 };
  });
};

/**
 * The largest channel difference between two PNG screenshots, compared in
 * the page (createImageBitmap on a Blob: no decoder here, no data: URL for
 * the CSP to refuse).
 */
async function maxDiff(p, a, b) {
  return p.evaluate(
    async ([a, b]) => {
      const px = async (b64) => {
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        const bm = await createImageBitmap(new Blob([bytes], { type: 'image/png' }));
        const c = new OffscreenCanvas(bm.width, bm.height).getContext('2d');
        c.drawImage(bm, 0, 0);
        return c.getImageData(0, 0, bm.width, bm.height).data;
      };
      const [x, y] = [await px(a), await px(b)];
      if (x.length !== y.length) return 255;
      let max = 0;
      for (let i = 0; i < x.length; i++) max = Math.max(max, Math.abs(x[i] - y[i]));
      return max;
    },
    [a.toString('base64'), b.toString('base64')],
  );
}

/** The shown big layer's pixels, in the page: a digest and the array kept for `pixelDiff`. */
const LAYER_PIXELS = (keep) => {
  const c = [...document.querySelectorAll('.g-canvas canvas.g-cv-base, .g-canvas canvas.g-cv-dim')].find((x) => !x.hidden);
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  if (keep) window.__px = d;
  let h = 2166136261;
  for (let i = 0; i < d.length; i += 4) h = Math.imul(h ^ (d[i] | (d[i + 1] << 8) | (d[i + 2] << 16)), 16777619);
  return h >>> 0;
};
/** The share of pixels (any channel off by > 8) that differ from the kept ones, and the largest difference. */
const PIXEL_DIFF = () => {
  const c = [...document.querySelectorAll('.g-canvas canvas.g-cv-base, .g-canvas canvas.g-cv-dim')].find((x) => !x.hidden);
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  const k = window.__px;
  if (!k || k.length !== d.length) return { share: 1, max: 255 };
  let n = 0;
  let max = 0;
  for (let i = 0; i < d.length; i += 4) {
    const m = Math.max(Math.abs(d[i] - k[i]), Math.abs(d[i + 1] - k[i + 1]), Math.abs(d[i + 2] - k[i + 2]));
    if (m > 8) n++;
    if (m > max) max = m;
  }
  return { share: n / (d.length / 4), max };
};

/**
 * Why a pixel bound failed, in the page: where the differing pixels are, how
 * many of them carry colour fringes (LCD text antialiasing paints R, G and B
 * apart; a grey-on-white drawing keeps them equal), and the two drawings plus
 * a mask as PNG data URLs, for `--dump-dir`.
 */
const PIXEL_DUMP = (images) => {
  const c = [...document.querySelectorAll('.g-canvas canvas.g-cv-base, .g-canvas canvas.g-cv-dim')].find((x) => !x.hidden);
  const w = c.width;
  const d = c.getContext('2d').getImageData(0, 0, w, c.height).data;
  const k = window.__px;
  if (!k || k.length !== d.length) return null;
  const mask = new Uint8ClampedArray(d.length).fill(255);
  const spread = (a, i) => Math.max(a[i], a[i + 1], a[i + 2]) - Math.min(a[i], a[i + 1], a[i + 2]);
  let n = 0;
  let fringeNow = 0;
  let fringeKept = 0;
  const box = [Infinity, Infinity, -1, -1];
  for (let i = 0; i < d.length; i += 4) {
    const m = Math.max(Math.abs(d[i] - k[i]), Math.abs(d[i + 1] - k[i + 1]), Math.abs(d[i + 2] - k[i + 2]));
    if (m <= 8) continue;
    n++;
    const x = (i / 4) % w;
    const y = Math.floor(i / 4 / w);
    box[0] = Math.min(box[0], x);
    box[1] = Math.min(box[1], y);
    box[2] = Math.max(box[2], x);
    box[3] = Math.max(box[3], y);
    if (spread(d, i) > 24) fringeNow++;
    if (spread(k, i) > 24) fringeKept++;
    mask[i + 1] = mask[i + 2] = 0;
  }
  const png = (data) => {
    const cv = document.createElement('canvas');
    cv.width = w;
    cv.height = c.height;
    cv.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data), w, c.height), 0, 0);
    return cv.toDataURL('image/png');
  };
  const out = { differing: n, box: n ? box : null, fringeNow: n ? fringeNow / n : 0, fringeKept: n ? fringeKept / n : 0, size: [w, c.height] };
  if (images) out.images = { kept: png(k), now: png(d), mask: png(mask) };
  return out;
};

/** Until the canvas host owes nothing (its margin and hidden layer are drawn in idle time). */
const layersIdle = (p) => p.waitForFunction(() => { const c = document.querySelector('.g-canvas'); return !c || c.graphDebug.idle(); }, null, { timeout: 10000 });

/** Hover `n` memories inside the box: how many the tooltip names. */
async function hoverHits(p, n) {
  const box = await p.evaluate(() => {
    const r = document.querySelector('.graph-box').getBoundingClientRect();
    return { x: r.left, y: r.top, w: r.width, h: r.height, vh: innerHeight };
  });
  // inside the box and the window (a short window cuts the box off)
  const inBox = (await p.evaluate(MEMORIES)).filter((m) => m.x > 12 && m.x < box.w - 12 && m.y > 12 && m.y < box.h - 12 && m.y + box.y < box.vh - 12).map((m) => ({ ...m, x: m.x + box.x, y: m.y + box.y }));
  let hits = 0;
  let tried = 0;
  const misses = [];
  const cursors = new Set();
  for (let k = 0; k < Math.min(n, inBox.length); k++) {
    const m = inBox[Math.floor((k * inBox.length) / Math.min(n, inBox.length))];
    await p.mouse.move(m.x, m.y);
    await p.waitForTimeout(40);
    const r = await p.evaluate(() => {
      const tip = document.querySelector('.g-tip');
      return { tip: tip && !tip.hidden ? (tip.querySelector('strong') || {}).textContent : null, cursor: getComputedStyle(document.querySelector('.g-canvas') || document.querySelector('svg.graph .node')).cursor };
    });
    tried++;
    cursors.add(r.cursor);
    if (r.tip === summaryOf(m.label)) hits++;
    else misses.push({ want: summaryOf(m.label), got: r.tip });
  }
  return { box, inBox, tried, hits, cursors, misses };
}

async function openView(p, view) {
  const pid = await p.evaluate(() => location.hash.split('/')[2]);
  const q = view === 'all' ? 'all=1' : view === 'open' ? 'top_scope=storage' : '';
  await p.evaluate(([pid, q]) => (location.hash = `#/p/${pid}/graph${q ? '?' + q : ''}`), [pid, q]);
  await p.waitForSelector('.graph-box .g-pane', { timeout: 60000 });
  // the canvas's accessible list is built in idle slices after the first paint
  await p.waitForFunction(() => { const c = document.querySelector('.g-canvas'); return !c || c.graphDebug.listDone(); }, null, { timeout: 30000 });
  await p.waitForTimeout(600);
}

const summaryOf = (label) => label.replace(/ \([^()]*\)$/, '');

async function check(browser, url, size, view, style) {
  const ctx = await browser.newContext({ viewport: VIEWPORT, deviceScaleFactor: Number(args.dpr || 1), colorScheme: 'light' });
  await ctx.addInitScript((st) => {
    try {
      localStorage.setItem('engramdb.graphStyle', st);
    } catch (_) {}
  }, style);
  const p = await ctx.newPage();
  const errors = [];
  p.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
  p.on('console', (m) => {
    if (m.type() !== 'error') return;
    const from = m.location().url || '';
    errors.push('console: ' + m.text() + (from ? ' @ ' + from.replace(/token=[0-9a-f]+/, 'token=…') : ''));
  });
  await p.goto(url);
  await p.waitForSelector('.nav a[href*="/graph"]');
  await openView(p, view);
  const out = { size, view, style, checks: {} };
  const ok = (name, pass, detail) => (out.checks[name] = { pass: !!pass, ...(detail === undefined ? {} : { detail }) });
  // A failed pixel bound says where and how the drawings differ, and with
  // `--dump-dir` leaves both drawings and a mask of the differing pixels.
  const explain = async (name) => {
    const why = await p.evaluate(PIXEL_DUMP, !!args['dump-dir']);
    if (why && why.images) {
      mkdirSync(args['dump-dir'], { recursive: true });
      for (const [k, url] of Object.entries(why.images)) writeFileSync(join(args['dump-dir'], `${size}-${view}-${style}-${name}-${k}.png`), Buffer.from(url.split(',')[1], 'base64'));
      delete why.images;
    }
    return why;
  };
  const canvas = await p.evaluate(() => !!document.querySelector('.g-canvas'));
  out.surface = canvas ? 'canvas' : 'svg';

  // a11y list
  const mems = await p.evaluate(MEMORIES);
  out.memories = mems.length;
  out.labels = mems.map((m) => m.label);
  const shown = await p.evaluate(() => {
    const dd = [...document.querySelectorAll('.g-card dt')].find((d) => d.textContent === 'Memories');
    return dd ? dd.nextElementSibling.textContent : '';
  });
  const shownN = Number((shown.split(' of ')[0] || '').replace(/[^0-9]/g, ''));
  ok('a11y_list', mems.length > 0 && mems.length === shownN && mems.every((m, k) => m.i === k && m.label && / relations?\)$/.test(m.label)), { elements: mems.length, card: shown });
  // A banner that counts fewer than the store's proposed contradictions says
  // so. The total here is the Relations API's, not the graph's own.
  const banner = await p.evaluate(async () => {
    const headers = { Authorization: `Bearer ${sessionStorage.getItem('engramdb.dashboard.token')}` };
    const url = `/api/projects/${location.hash.split('/')[2]}/relations?kind=contradicts&status=proposed&limit=1`;
    const { total } = await (await fetch(url, { headers })).json();
    const text = (document.querySelector('.alert-banner') || {}).textContent || '';
    const num = (re) => Number(((text.match(re) || [])[1] || '').replace(/,/g, ''));
    return { total, text, of: num(/ of ([\d,]+) proposed contradiction/), plain: num(/([\d,]+) proposed contradiction/) };
  });
  ok('banner_total', !banner.text || (Number.isInteger(banner.total) && (banner.of || banner.plain) === banner.total), banner);
  if (canvas) {
    // On an element that is never hidden (the layers swap under a focus).
    const role = await p.evaluate(() => {
      const c = document.querySelector('.g-canvas [role="img"]');
      return c && !c.hidden && c.tagName !== 'CANVAS' ? c.getAttribute('aria-label') : null;
    });
    ok('canvas_role', !!role, role);
  }

  // keyboard
  await p.focus('.graph-box');
  const walk = [];
  for (let k = 0; k < 6; k++) {
    await p.keyboard.press(']');
    walk.push(await p.evaluate(() => {
      const a = document.activeElement;
      const r = a.getBoundingClientRect();
      return { i: +a.getAttribute('data-i'), label: a.getAttribute('aria-label'), tab: a.getAttribute('tabindex'), y: r.top + r.height / 2 };
    }));
  }
  const ys = walk.map((w) => w.y);
  // `]` walks by layout y; a centre-on jump moves the screen between steps,
  // so compare against the memory's own order in the walk instead: every
  // step lands on a memory element with roving tabindex -1.
  const roving = walk.every((w) => Number.isInteger(w.i) && w.i >= 0 && w.tab === '-1' && w.label);
  await p.keyboard.press('Enter');
  await p.waitForTimeout(150);
  const sel = await p.evaluate(() => ({ head: (document.querySelector('.g-card h3') || {}).textContent || '', focus: document.activeElement.tagName }));
  const want = summaryOf(walk[walk.length - 1].label);
  // ] / [ with a memory selected walk its panel rows.
  await p.focus('.graph-box');
  await p.keyboard.press(']');
  await p.waitForTimeout(100);
  const row = await p.evaluate(() => ({
    i: document.activeElement.getAttribute('data-i'),
    cls: document.activeElement.className && String(document.activeElement.className.baseVal ?? document.activeElement.className),
    said: (document.querySelector('.g-card [aria-live="polite"].sr-only') || {}).textContent || '',
    rows: document.querySelectorAll('.g-card li.pr-row').length,
  }));
  await p.keyboard.press('Escape');
  await p.waitForTimeout(100);
  const cleared = await p.evaluate(() => ({ box: document.activeElement === document.querySelector('.graph-box'), head: (document.querySelector('.g-card h3') || {}).textContent || '' }));
  // With the graph box focused (nothing selected), the first ] lands on the
  // topmost memory and the first [ on the bottommost: the walk starts at an
  // end rather than treating "no memory" as memory 0.
  await p.keyboard.press('[');
  const lastI = await p.evaluate(() => +document.activeElement.getAttribute('data-i'));
  const yOf = (i) => (mems.find((m) => m.i === i) || { y: NaN }).y;
  const ysAll = mems.map((m) => m.y);
  const ends = { first: walk[0].i, firstY: yOf(walk[0].i), minY: Math.min(...ysAll), last: lastI, lastY: yOf(lastI), maxY: Math.max(...ysAll) };
  const endsOk = Math.abs(ends.firstY - ends.minY) < 0.5 && Math.abs(ends.lastY - ends.maxY) < 0.5;
  ok('keyboard', roving && endsOk && sel.head.includes(want) && sel.focus === 'H3' && (row.rows === 0 || (row.said && row.i !== null)) && cleared.box && cleared.head === 'Select a memory or relation', { walk: walk.map((w) => w.i), ys: ys.map(Math.round), ends, selected: sel, row, cleared });

  // hover: 30 memories, pointer at each centre
  await p.keyboard.press('0');
  await p.waitForTimeout(300);
  const hv = await hoverHits(p, 30);
  const { box, inBox } = hv;
  ok('hover', hv.tried > 0 && hv.hits >= Math.floor(hv.tried * 0.9) && hv.cursors.has('pointer'), { tried: hv.tried, hits: hv.hits, cursors: [...hv.cursors], misses: hv.misses.slice(0, 3) });
  // click a memory
  const target = inBox[Math.floor(inBox.length / 2)];
  await p.mouse.move(target.x, target.y);
  await p.mouse.click(target.x, target.y);
  await p.waitForTimeout(150);
  const head = await p.evaluate(() => (document.querySelector('.g-card h3') || {}).textContent || '');
  ok('click', head.includes(summaryOf(target.label)), { want: summaryOf(target.label), head });
  await p.mouse.move(box.x + 2, box.y + 2);
  await p.keyboard.press('Escape');

  // a relation pinned from the table
  const pinned = await p.evaluate(async () => {
    const all = [...document.querySelectorAll('button')].find((b) => /^Show all \d/.test(b.textContent));
    if (all) all.click();
    await new Promise((r) => setTimeout(r, 100));
    const btn = [...document.querySelectorAll('.edges-table button')].find((b) => b.textContent === 'Show in graph' || b.textContent === 'Review');
    if (!btn) return null;
    btn.click();
    await new Promise((r) => setTimeout(r, 300));
    const kind = (document.querySelector('.g-card h3') || {}).textContent || '';
    return { kind: kind.trim(), eyebrow: (document.querySelector('.g-card .eyebrow') || {}).textContent || '' };
  });
  if (pinned) {
    // pin() centred the relation's middle: the pointer there names it.
    await p.mouse.move(box.x + box.w / 2, box.y + box.h / 2);
    await p.waitForTimeout(60);
    const tip = await p.evaluate(() => {
      const tip = document.querySelector('.g-tip');
      return tip && !tip.hidden ? tip.textContent : null;
    });
    await p.keyboard.press('Escape');
    await p.mouse.click(box.x + box.w / 2, box.y + box.h / 2);
    await p.waitForTimeout(150);
    const again = await p.evaluate(() => (document.querySelector('.g-card .eyebrow') || {}).textContent || '');
    // On a dense graph a memory or a later relation can sit over the pinned
    // relation's middle (the SVG stacks them the same way), so the pointer
    // there must hit *something*; it names the pinned kind when nothing does.
    ok('relation', pinned.eyebrow === 'Relation · pinned' && !!tip && (tip.startsWith(pinned.kind) || size !== 's60') && /pinned|selected/.test(again), { pinned, tip, again });
  }
  await p.mouse.move(box.x + 2, box.y + 2);

  // a display filter moves no memory
  await p.keyboard.press('Escape');
  await p.mouse.move(box.x + 2, box.y + 2);
  // (after the pin's view move has settled: read until two reads agree)
  let before = await p.evaluate(MEMORIES);
  for (let k = 0; k < 20; k++) {
    await p.waitForTimeout(100);
    const again = await p.evaluate(MEMORIES);
    const same = again.length === before.length && again.every((m, j) => m.x === before[j].x && m.y === before[j].y);
    before = again;
    if (same) break;
  }
  const drawn = () => p.evaluate(() => { const c = document.querySelector('.g-canvas'); return c ? { n: c.graphDebug.relationsDrawn(), label: c.querySelector('[role="img"]').getAttribute('aria-label') } : null; });
  const d0 = await drawn();
  // A drawing built from copies (the margin grown, a pan) is not bit-exact
  // with one drawn whole: Skia antialiases a path the canvas edge clips by a
  // different route, a few levels on edge pixels. So the copies are held to
  // a bound here, and the baseline for the undo below is drawn whole.
  let copied = null;
  if (canvas) {
    await p.evaluate(LAYER_PIXELS, true);
    await p.evaluate(() => document.querySelector('.g-canvas').graphDebug.redrawAll());
    await layersIdle(p);
    copied = await p.evaluate(PIXEL_DIFF);
    if (copied.share >= 0.002) copied.why = await explain('copied');
    await p.evaluate(LAYER_PIXELS, true);
  }
  await p.evaluate(() => [...document.querySelectorAll('.chip')].find((b) => b.textContent === 'Proposed').click());
  await p.waitForTimeout(150);
  if (canvas) await layersIdle(p);
  const after = await p.evaluate(MEMORIES);
  const d1 = await drawn();
  const px1 = canvas ? await p.evaluate(PIXEL_DIFF) : null;
  await p.evaluate(() => [...document.querySelectorAll('.chip')].find((b) => b.textContent === 'Proposed').click());
  await p.waitForTimeout(150);
  if (canvas) await layersIdle(p);
  const px2 = canvas ? await p.evaluate(PIXEL_DIFF) : null;
  const moved = before.filter((m, k) => !after[k] || Math.abs(m.x - after[k].x) >= 0.01 || Math.abs(m.y - after[k].y) >= 0.01);
  // Hiding relations must show in the pixels (and the label), and undoing it
  // restore them: to antialiasing, since a filter redraws only what changed
  // (the memories whose look it changed, by rectangle) and a path clipped by
  // a rectangle is antialiased by another route (< 0.05 % of pixels off by
  // more than 8 levels).
  const drew = !canvas || ((d1.n < d0.n ? px1.share > 0 && d1.label !== d0.label : px1.max === 0) && px2.share < 0.0005 && copied.share < 0.002);
  ok('filters', before.length === after.length && moved.length === 0 && drew, { before: before.length, after: after.length, moved: moved.length, drawn: [d0, d1], pixels: [px1, px2], copiedVsWhole: copied });

  // zoom gesture settles
  await p.focus('.graph-box');
  await p.evaluate(async () => {
    const b = document.querySelector('.graph-box');
    const r = b.getBoundingClientRect();
    for (let k = 0; k < 8; k++) {
      await new Promise((res) => requestAnimationFrame(res));
      b.dispatchEvent(new WheelEvent('wheel', { deltaY: -80, clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, bubbles: true, cancelable: true }));
    }
  });
  const mid = await p.evaluate(() => document.querySelector('.g-pane').style.transform);
  await p.waitForTimeout(450);
  const settled = await p.evaluate(() => document.querySelector('.g-pane').style.transform);
  ok('zoom', mid !== '' && settled === '', { mid, settled });

  // resize_view: a width change (a scrollbar coming or going, 16 px) keeps
  // a zoomed and panned view's centre and scale; at Fit it re-fits.
  {
    await p.keyboard.press('ArrowRight');
    await p.keyboard.press('ArrowDown');
    await p.waitForTimeout(250);
    const at = async () => {
      const box = await p.evaluate(() => { const r = document.querySelector('.graph-box').getBoundingClientRect(); return { w: r.width, h: r.height }; });
      return { box, mems: (await p.evaluate(MEMORIES)).map((m) => ({ i: m.i, dx: m.x - box.w / 2, dy: m.y - box.h / 2 })) };
    };
    const near = (a) => a.mems.filter((m) => Math.abs(m.dx) < a.box.w / 4 && Math.abs(m.dy) < a.box.h / 4);
    const moved = (a, b) => {
      const by = new Map(b.mems.map((m) => [m.i, m]));
      return near(a).map((m) => Math.hypot(m.dx - by.get(m.i).dx, m.dy - by.get(m.i).dy)).reduce((x, y) => Math.max(x, y), 0);
    };
    const z0 = await at();
    await p.setViewportSize({ width: VIEWPORT.width - 16, height: VIEWPORT.height });
    await p.waitForTimeout(400);
    const z1 = await at();
    // at Fit: the narrower box re-fits, so a later Fit moves nothing
    await p.keyboard.press('0');
    await p.waitForTimeout(250);
    await p.setViewportSize(VIEWPORT);
    await p.waitForTimeout(400);
    const f1 = await at();
    await p.keyboard.press('0');
    await p.waitForTimeout(250);
    const f2 = await at();
    const kept = moved(z0, z1);
    const refit = moved(f1, f2);
    ok('resize_view', z1.box.w < z0.box.w && near(z0).length > 0 && kept < 1.5 && refit < 1.5, { width: [z0.box.w, z1.box.w], near: near(z0).length, kept, refit });
  }

  if (canvas) {
    // pan with a selection: one canvas mid-gesture, the same picture moved
    await p.evaluate(() => document.querySelectorAll('.g-a11y-node')[0].focus());
    await p.keyboard.press('Enter');
    await p.waitForTimeout(300);
    const shot = (clip) => p.screenshot({ clip });
    const b = await (await p.$('.graph-box')).boundingBox();
    // (inset: the box's top edge carries page UI that may cast a shadow mid-drag)
    const clip = { x: b.x + 100, y: b.y + 120, width: b.width - 200, height: b.height - 200 };
    await p.mouse.move(b.x + 6, b.y + b.height - 6);
    await p.waitForTimeout(200);
    const before = await shot(clip);
    await p.mouse.down();
    await p.mouse.move(b.x + 66, b.y + b.height - 6, { steps: 6 });
    const during = await p.evaluate(() => ({ t: document.querySelector('.g-pane').style.transform, shown: [...document.querySelectorAll('.g-canvas canvas')].filter((c) => !c.hidden).length }));
    const moved = await shot({ ...clip, x: clip.x + 60 });
    if (args.dump) { writeFileSync(args.dump + '-a.png', before); writeFileSync(args.dump + '-b.png', moved); }
    await p.mouse.up();
    await p.waitForTimeout(300);
    const after = await p.evaluate(() => [...document.querySelectorAll('.g-canvas canvas')].filter((c) => !c.hidden).length);
    await p.keyboard.press('Escape');
    // One colour level of rounding from drawing the overlay into the layer
    // under it is allowed.
    const diff = await maxDiff(p, before, moved);
    ok('pan', /translate\(60px, 0px\)/.test(during.t) && during.shown === 1 && diff <= 1 && after === 2, { during, after, maxChannelDiff: diff });

    // partial overlay redraws add up to a full one (at Fit, so most memories are in the box)
    await p.keyboard.press('0');
    await p.waitForTimeout(300);
    const inside = (await p.evaluate(MEMORIES)).filter((m) => m.x > 30 && m.x < b.width - 30 && m.y > 30 && m.y < b.height - 30);
    const full = { x: b.x, y: b.y, width: b.width, height: b.height };
    for (let k = 0; k < 12; k++) {
      const m = inside[(k * 7919) % inside.length];
      await p.mouse.move(b.x + m.x, b.y + m.y);
      await p.waitForTimeout(40);
    }
    await p.waitForTimeout(100);
    const partial = await shot(full);
    // the same overlay drawn whole
    const last = inside[(11 * 7919) % inside.length];
    // (the pointer leaves, the overlay is hidden, and comes back whole)
    await p.mouse.move(b.x + 4, b.y + 4);
    await p.waitForTimeout(100);
    await p.mouse.move(b.x + last.x, b.y + last.y);
    await p.waitForTimeout(100);
    const whole = await shot(full);
    const pd = await maxDiff(p, partial, whole);
    if (args.dump) { writeFileSync(args.dump + '-p.png', partial); writeFileSync(args.dump + '-w.png', whole); }
    ok('patch', pd <= 1 && inside.length >= 12, { maxChannelDiff: pd, memories: inside.length });
    await p.mouse.move(b.x + 4, b.y + 4);
    await p.waitForTimeout(100);
    // Every part follows the switch: most pixels change, and all come back.
    // (The baseline is drawn whole, as the switch draws: a drawing straight
    // from the scene or built from copies differs from it by rounding.)
    await p.evaluate(() => document.querySelector('.g-canvas').graphDebug.redrawAll());
    await layersIdle(p);
    await p.evaluate(LAYER_PIXELS, true);
    await p.click('#theme-btn');
    await p.waitForTimeout(150);
  if (canvas) await layersIdle(p);
    const dark = await p.evaluate(PIXEL_DIFF);
    await p.click('#theme-btn');
    await p.waitForTimeout(150);
  if (canvas) await layersIdle(p);
    const back = await p.evaluate(PIXEL_DIFF);
    if (back.share >= 0.0005) back.why = await explain('theme-back');
    ok('theme', dark.share > 0.5 && back.share < 0.0005, { dark, back });

    // a height-only resize: the pointer still names the memory under it
    await p.setViewportSize({ width: 1280, height: 700 });
    await p.waitForTimeout(400);
    await p.keyboard.press('0');
    await p.waitForTimeout(300);
    const rz = await hoverHits(p, 15);
    await p.setViewportSize({ width: 1280, height: 860 });
    await p.waitForTimeout(300);
    ok('resize', rz.tried > 0 && rz.hits >= Math.floor(rz.tried * 0.9) && rz.box.h !== box.h, { tried: rz.tried, hits: rz.hits, height: [box.h, rz.box.h], misses: rz.misses.slice(0, 3) });
  }
  if (view === 'open') {
    // far-scope tags: the pointer, a click, and Enter on the link
    await p.keyboard.press('0');
    await p.waitForTimeout(300);
    const tag = await p.evaluate(() => {
      const b = document.querySelector('.graph-box').getBoundingClientRect();
      const all = [...document.querySelectorAll('.g-a11y-tag, svg.graph .xs-tag')].map((el, j) => {
        const r = el.getBoundingClientRect();
        return { j, x: r.left + r.width / 2, y: r.top + r.height / 2, label: el.getAttribute('aria-label') };
      });
      return all.find((t) => t.x > b.left + 8 && t.x < b.right - 8 && t.y > b.top + 8 && t.y < Math.min(b.bottom, innerHeight) - 8) || null;
    });
    let detail = { tag };
    let pass = !!tag;
    if (tag) {
      await p.mouse.move(tag.x, tag.y);
      await p.waitForTimeout(60);
      const cur = await p.evaluate(() => getComputedStyle(document.querySelector('.g-canvas') || document.querySelector('svg.graph .xs-tag')).cursor);
      const hash0 = await p.evaluate(() => location.hash);
      await p.mouse.click(tag.x, tag.y);
      await p.waitForTimeout(300);
      const hash1 = await p.evaluate(() => location.hash);
      await openView(p, view);
      await p.evaluate((j) => document.querySelectorAll('.g-a11y-tag, svg.graph .xs-tag')[j].focus(), tag.j);
      await p.keyboard.press('Enter');
      await p.waitForTimeout(300);
      const hash2 = await p.evaluate(() => location.hash);
      pass = cur === 'pointer' && hash1 !== hash0 && /top_scope=/.test(hash1) && hash2 === hash1;
      detail = { cur, hash0, hash1, hash2 };
    }
    ok('tags', pass, detail);
  }
  if (canvas) {
    // Leaving the graph lets go of the host: its canvases are emptied (the
    // listeners it kept on the document and media queries are removed with
    // them, host.js `dispose`).
    const gone = await p.evaluate(async () => {
      const host = document.querySelector('.g-canvas');
      if (!host) return { missing: true };
      const before = host.graphDebug.backingBytes();
      location.hash = location.hash.replace(/\/graph.*$/, '/memories');
      await new Promise((r) => setTimeout(r, 600));
      return { before, connected: host.isConnected, after: host.graphDebug.backingBytes(), canvases: [...host.querySelectorAll('canvas')].map((c) => c.width * c.height) };
    });
    ok('dispose', gone.before > 0 && !gone.connected && gone.after === 0 && gone.canvases.every((n) => n === 0), gone);
  }
  ok('console', errors.length === 0, errors.slice(0, 5));
  await ctx.close();
  return out;
}

const browser = await chromium.launch(args.chrome ? { executablePath: args.chrome } : {});
const rows = [];
let port = Number(args.port || 7480);
let failed = 0;
try {
  const bySize = new Map();
  for (const [size, view] of VIEWS) bySize.set(size, [...(bySize.get(size) || []), view]);
  for (const [size, views] of bySize) {
    const { url, child } = await startDashboard(size, port++);
    try {
      for (const view of views) {
        const res = {};
        for (const style of STYLES) res[style] = await check(browser, url, size, view, style);
        // The canvas's accessible list says what Grid's SVG says, memory by memory.
        if (res.plain && res.grid) {
          const same = JSON.stringify(res.plain.labels) === JSON.stringify(res.grid.labels);
          res.plain.checks.same_labels_as_svg = { pass: same, detail: { plain: res.plain.labels.length, grid: res.grid.labels.length } };
        }
        for (const r of Object.values(res)) {
          delete r.labels;
          const bad = Object.entries(r.checks).filter(([, c]) => !c.pass);
          failed += bad.length;
          rows.push(r);
          console.log(`${size} ${view} ${r.style} (${r.surface}, ${r.memories} memories): ${bad.length ? 'FAIL ' + bad.map(([k, c]) => `${k} ${JSON.stringify(c.detail)}`).join('; ') : 'ok ' + Object.keys(r.checks).join(' ')}`);
        }
      }
    } finally {
      child.kill();
    }
  }
} finally {
  for (const c of children) c.kill();
  await browser.close();
  if (args.json) writeFileSync(args.json, JSON.stringify(rows, null, 1));
}
process.exit(failed ? 1 : 0);
