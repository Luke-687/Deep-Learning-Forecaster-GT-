// =====================================================================
// Summit Stake: shared day state, home page, test bench, router.
// build.py makes two pages from this one file: blocks between BENCH markers are only in the unlinked bench page
// (summit-stake-bench.html), blocks between LINKED markers only in the page RunSummitStake.py serves (summit-stake.html).
// Plain script: Home, Slabs and Docs need nothing but this file. The 3D mountain (startMountain, below it in the page)
// fetches three.js and starts the first time the Mountain page is opened; both share window.SummitStake.
// =====================================================================
(() => {
'use strict';
const $ = id => document.getElementById(id);
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const pad2 = n => String(n).padStart(2, '0');
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const SKYLINE = /*__SKYLINE__*/;

// ---------------------------------------------------------------------
// The terrain: a 16 × 16 km grid of elevations (AWS Terrain Tiles / USGS 3DEP), packed by pack-terrain.py. The Slabs map and
// the 3D mountain share one unpacked copy, made the first time either page is opened (about 10 ms).
// ---------------------------------------------------------------------
const TERRAIN = /*__TERRAIN__*/;
let terrainGrid = null;
function terrain() {
  if (terrainGrid) return terrainGrid;
  const N = TERRAIN.size, bytes = atob(TERRAIN.data), dm = new Int32Array(N * N), h = new Float32Array(N * N);
  let at = 0, byte = 0, left = 0, mean = 64 * 16;
  const bit = () => { if (!left) { byte = bytes.charCodeAt(at++); left = 8; } return (byte >> --left) & 1; };
  for (let i = 0; i < dm.length; i++) {
    // guess() in pack-terrain.py: carry on the slope from the heights already known to the west and north
    const r = i / N | 0, c = i % N, w = i ? dm[c ? i - 1 : i - N] : 0, n = r ? dm[i - N] : w, nw = r ? (c ? dm[i - N - 1] : n) : w;
    const guess = (2 * (w + n - nw) + (2 * w - (c > 1 ? dm[i - 2] : w)) + (2 * n - (r > 1 ? dm[i - 2 * N] : n))) >> 2;
    let k = 31 - Math.clz32(mean >> 4 || 1), miss = 0;           // then read how far off the guess was
    while (bit()) miss++;
    for (; k > 0; k--) miss = miss << 1 | bit();
    mean += miss - (mean >> 4);
    dm[i] = guess + (miss & 1 ? -(miss + 1 >> 1) : miss >> 1);
    h[i] = dm[i] * TERRAIN.scale;                                 // decimetres to metres
  }
  const [lat0, lon0] = TERRAIN.center;
  return terrainGrid = { n: N, ext: TERRAIN.km, h, lat0, lon0, kmLon: 111.2 * Math.cos(lat0 * Math.PI / 180) };   // row 0 = north
}

// ---------------------------------------------------------------------
// Tuckerman Ravine adjustment: PLACEHOLDER PHYSICS, replace freely.
//  1. Direct snowfall at the bowl's elevation, from the same orographic
//     curve the 3D model uses (the summit gauge gets 100%).
//  2. Wind loading. Westerly wind strips snow off the open alpine plateau
//     above the headwall (Bigelow Lawn and the summit cone) and drops it in
//     the lee of the bowl. Sized with Tabler's blowing-snow transport equation
//        Qt = 0.5 · T · Srwe · (1 − 0.14^(F/T))
//     T = 3000 m maximum transport distance, F = fetch of open terrain upwind
//     of the headwall (1,550 m toward 285°, measured on the DEM),
//     Srwe = θ(wind) · snowfall, the share of new snow the wind relocates.
//     The load is spread over the bowl's lee catchment L, and wind-packed snow
//     is about 3× denser than new snow, so it adds less depth.
//  3. Direction. Only wind from the west-northwest quarter loads the bowl.
// ---------------------------------------------------------------------
const TUCK = { elevM: 1420, fetchM: 1550, T: 3000, L: 350, densityRatio: 0.3, loadsFromDeg: 285, eMin: 337.2, eMax: 1915.8 };
const oro = e => 0.5 + 0.5 * Math.pow((e - TUCK.eMin) / (TUCK.eMax - TUCK.eMin), 0.9);   // same curve as the 3D model
const windTheta = mph => mph <= 15 ? 0 : 0.85 * (1 - Math.exp(-(mph - 15) / 25));          // share of new snow moved by wind
function tuckermanAdjust(windMph, windFromDeg) {
  const direct = oro(TUCK.elevM);
  const dir = Math.max(0, Math.cos((windFromDeg - TUCK.loadsFromDeg) * Math.PI / 180));
  const transport = 0.5 * TUCK.T * (1 - Math.pow(0.14, TUCK.fetchM / TUCK.T));            // Qt / Srwe, metres
  const theta = windTheta(windMph);
  const loading = transport / TUCK.L * TUCK.densityRatio * theta * dir;
  return { direct, loading, factor: direct + loading, theta, dir };
}

// ---------------------------------------------------------------------
// Day state. The model gives a daily total for each of the next 7 days (the JMA model it reads carries the pressure
// levels it needs about 11 days out, so a week leaves headroom at the far end).
// One day is in view at a time; its snow piles onto the stakes at a fixed 10 inches per minute until it
// reaches that day's total. `level` (summit inches on the stake right now) drives every page; Tuckerman is
// always level × the wind-loading factor of the day in view.
// No melt is simulated: the snow on the ground when the model boots up (the first day of the outlook) never
// leaves, so each day starts on top of every earlier day's snow. `base` / `tuckBase` hold that snowpack.
// ---------------------------------------------------------------------
// The season's summit snowfall before the outlook starts: 28.2 in from July 1 through Dec 14 2026 (Mount Washington Observatory
// F6 forms: Oct 4.0, Nov 18.7, Dec 1-14 5.5). Only the bench starts from it. With the model linked the season is summed from the
// server's snowfall accuracy record instead: NOAA's report for every day it has posted, the newest prediction for the rest.
const START_SNOWPACK_IN = 28.2;                       // snow on the ground before the first day of the outlook, inches
const RATE_IN_PER_MIN = 10;
const OUTLOOK_DAYS = 7;
const isoOf = d => `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
const todayISO = () => isoOf(new Date());
const addDays = (iso, n) => { const [y, m, d] = iso.split('-').map(Number); return isoOf(new Date(y, m - 1, d + n)); };
// bench demo until the model is linked: a week of storms, a thaw and dry spells
// [inches, chance %, wind mph, wind from °, high °F, low °F, rain inches]
// The temperatures and rain are forecast weather for the avalanche page only (Open-Meteo has them); the snow model never sees them.
const DEMO = [[6.5, 80, 45, 270, 21, 12, 0], [2.0, 60, 35, 315, 14, 3, 0], [0, 10, 20, 270, 17, 5, 0], [0, 5, 15, 180, 27, 14, 0], [1.2, 40, 25, 225, 30, 21, 0],
  [9.8, 95, 55, 270, 24, 11, 0], [4.1, 85, 70, 315, 10, -3, 0]];
const FIELDS = ['total', 'chance', 'windMph', 'windDir', 'hiF', 'loF', 'rainIn'];
/*<BENCH>*/const STORE = 'summitStake.bench.v3';                 // { "YYYY-MM-DD": { total, chance, windMph, windDir, hiF, loF, rainIn } }, so saved days keep their dates/*</BENCH>*/
function clean(f) {
  f.total = clamp(Math.round((+f.total || 0) * 100) / 100, 0, 60);
  f.chance = clamp(Math.round(+f.chance || 0), 0, 100); f.windMph = clamp(Math.round(+f.windMph || 0), 0, 110);
  f.windDir = ((Math.round(+f.windDir || 0) % 360) + 360) % 360;
  f.hiF = clamp(Math.round(+f.hiF || 0), -40, 70); f.loF = clamp(Math.round(+f.loF || 0), -50, f.hiF);
  f.rainIn = clamp(Math.round((+f.rainIn || 0) * 100) / 100, 0, 4);
  return f;
}
function load() {
  let saved = {};
  /*<BENCH>*/try { const v = JSON.parse(localStorage.getItem(STORE)); if (v && typeof v === 'object') saved = v; } catch (e) { /* storage blocked */ }/*</BENCH>*/
  const t = todayISO();
  return Array.from({ length: OUTLOOK_DAYS }, (_, i) => {
    const date = addDays(t, i), demo = DEMO[i % DEMO.length], s = saved[date] || {};
    return clean({ date, ...Object.fromEntries(FIELDS.map((k, j) => [k, s[k] != null ? s[k] : demo[j]])) });
  });
}
/*<BENCH>*/
function save(days) {
  try { localStorage.setItem(STORE, JSON.stringify(Object.fromEntries(days.map(d => [d.date, Object.fromEntries(FIELDS.map(k => [k, d[k]]))])))); }
  catch (e) { /* storage blocked */ }
}
/*</BENCH>*/

const clock = { running: false, last: 0, drawn: 0 };       // see tick() at the end
const listeners = new Set();
const SS = {
  days: load(), dayIndex: 0, adj: null, version: 0, level: 0, playing: false, RATE_IN_PER_MIN, OUTLOOK_DAYS,
  startSnowpack: START_SNOWPACK_IN, base: 0, tuckBase: 0,
  model: null,                                        // the linked network's outlook details (model, issued, stale, sanity), or null on the demo
  /** The day in view. */
  get f() { return this.days[this.dayIndex]; },
  /** Change one day: { date, total, chance, windMph, windDir, hiF, loF, rainIn }. A date inside the outlook picks that day; no date means the day in view. */
  setForecast(patch = {}, { persist = true } = {}) {
    const i = patch.date ? this.days.findIndex(d => d.date === patch.date) : this.dayIndex;
    if (i < 0) return false;
    this._patch(i, patch); this._commit(persist);
    return true;
  },
  /** The model's hook: the whole outlook at once. A list of days, today first, or each one carrying its date.
   *  Snow (total, chance) comes from the model; wind, hiF/loF (°F) and rainIn are forecast weather for the same days. */
  setOutlook(list = [], { persist = true } = {}) {
    list.forEach((p, j) => { const i = p.date ? this.days.findIndex(d => d.date === p.date) : j; if (i >= 0 && i < this.days.length) this._patch(i, p); });
    this._commit(persist);
  },
  /** Show another day of the outlook; its snow falls again from an empty stake. */
  selectDay(i) {
    i = clamp(Math.round(+i || 0), 0, this.days.length - 1);
    if (i === this.dayIndex) return;
    this.dayIndex = i; this.playing = false; this._commit(false);
    if (REDUCED) this.showFull(); else this.replay();
  },
  _patch(i, { date, ...rest }) { clean(Object.assign(this.days[i], rest)); },
  /** Set the snowpack the model boots up with (inches on the ground at both stakes before the first day). */
  setStartSnowpack(inches) { this.startSnowpack = clamp(+inches || 0, 0, 600); this._commit(false); },
  _commit(persist) {
    const f = this.f;
    this.adj = tuckermanAdjust(f.windMph, f.windDir);
    this.base = this.tuckBase = this.startSnowpack;                       // no melt: every earlier day is still on the ground
    for (const d of this.days.slice(0, this.dayIndex)) { this.base += d.total; this.tuckBase += d.total * tuckermanAdjust(d.windMph, d.windDir).factor; }
    this.level = this.playing ? Math.min(this.level, f.total) : f.total;    // edits show the new total straight away
    this.version++;
    /*<BENCH>*/if (persist) save(this.days);                   // the bench page keeps its edits in this browser/*</BENCH>*/
    emit('forecast');
  },
  get total() { return this.f.total; },
  get tuckTotal() { return this.total * this.adj.factor; },
  cum() { return this.level; },
  tuck() { return this.level * this.adj.factor; },
  get progress() { return this.total > 0 ? this.level / this.total : 1; },
  /** Start the snowfall again from an empty stake. */
  replay() { this.level = 0; this.playing = this.total > 0; this.version++; emit('play'); wake(); },
  showFull() { this.level = this.total; this.playing = false; this.version++; emit('play'); },
  step(dt) {
    if (!this.playing) return;
    this.level = Math.min(this.total, this.level + dt * RATE_IN_PER_MIN / 60);
    if (this.level >= this.total) { this.playing = false; emit('play'); }
  },
  /** Midnight has passed on a page left open: start the outlook from the new today, keeping the picked day if it is still in it. */
  rollDay() {
    if (this.days[0].date === todayISO()) return false;
    const picked = this.f.date;
    this.days = load();
    this.dayIndex = Math.max(0, this.days.findIndex(d => d.date === picked));
    /*<LINKED>*/if (this.outlook) return this.linkModel(this.outlook);/*</LINKED>*/
    this._commit(false);
    return true;
  },
  terrain,
  mountain: null,                                     // once it is running: { frame(dt), moving() }, from glue.js
  clearing: () => wipe.clearing,
  /*<LINKED>*/
  outlook: null,                                      // the last outlook taken, kept so a new day can be cut from it
  /** Take a whole outlook from the network: { model, issued, stale, sanity, days: [{ date, total, chance, windMph, windDir, hiF, loF, rainIn }] }.
   *  Days are matched by date; a day the outlook does not cover is zeroed and flagged rather than left on demo numbers. */
  linkModel(outlook) {
    if (!outlook || !Array.isArray(outlook.days) || !outlook.days.length) return false;
    const { days, ...info } = outlook, byDate = new Map(days.map(d => [d.date, d]));
    this.outlook = outlook; this.model = info;
    // snow already on the ground: every day of the season before today, from the server's accuracy record
    info.season = seasonSoFar(info.record, this.days[0].date);   // read back by the docs' season panel
    if (info.season) this.startSnowpack = clamp(info.season.inches, 0, 600);
    this.days.forEach(d => { d.noModel = !byDate.has(d.date); });
    this.setOutlook(this.days.map(d => byDate.get(d.date) || { date: d.date, total: 0, chance: 0, rainIn: 0 }), { persist: false });
    emit('model');
    return true;
  },
  /*</LINKED>*/
  on(fn) { listeners.add(fn); return () => listeners.delete(fn); },
  tuckermanAdjust, TUCK,
};
function emit(kind) { listeners.forEach(fn => fn(kind)); }
function wake() { if (!clock.running) { clock.running = true; requestAnimationFrame(tick); } }
window.SummitStake = SS;

/*<LINKED>*/
// ---------------------------------------------------------------------
// Model link. Integration/RunSummitStake.py serves this page with the neural network's outlook written in where the
// marker below sits, so the page opens on the model's numbers. Opened straight from disk the marker stays null and the
// demo days run instead, tagged TEST DATA. An open page asks api/status (1 KB) for news every 15 minutes and whenever someone comes
// back to it, and fetches the outlook again only when there is some: a new run, a failed one, or a new report from NOAA.
// ---------------------------------------------------------------------
// The season so far, summed the way Integration/SnowfallAccuracy.py sums it: each day before `before` counts NOAA's report once it has
// posted, otherwise the newest prediction made for it (the last in its history), otherwise nothing. Summed in mm, shown in inches
function seasonSoFar(record, before) {
  if (!Array.isArray(record) || !record.length) return null;
  const s = { start: record[0].date, inches: 0, noaaIn: 0, noaaDays: 0, noaaThrough: null, modelIn: 0, modelDates: [], missingDates: [] };
  let noaaMm = 0, modelMm = 0;
  for (const day of record) {
    if (day.date >= before) break;
    if (day.noaaMm != null) { noaaMm += day.noaaMm; s.noaaDays++; s.noaaThrough = day.date; }
    else if (day.history.length) { modelMm += day.history[day.history.length - 1].expectedMm; s.modelDates.push(day.date); }
    else s.missingDates.push(day.date);
  }
  s.noaaIn = noaaMm / 25.4; s.modelIn = modelMm / 25.4; s.inches = s.noaaIn + s.modelIn;
  return s;
}
const MODEL_OUTLOOK = /*__MODEL_OUTLOOK__*/null;
if (MODEL_OUTLOOK) SS.linkModel(MODEL_OUTLOOK);
const newsIn = o => { const n = o.noaa || {}; return [o.issued, !!o.stale, n.through, n.waiting, n.lastSync && n.lastSync.at].join('|'); };
const SERVED = /^https?:$/.test(location.protocol);
let checkedAt = 0, nextRun = null;
async function refreshModel() {
  checkedAt = Date.now();
  try {
    const ask = async path => { const r = await fetch(path, { cache: 'no-store' }); if (!r.ok) throw new Error(r.status); return r.json(); };
    const status = await ask('api/status');
    nextRun = status.nextRun || null;
    if (!SS.model || newsIn(status) !== newsIn(SS.model)) SS.linkModel(await ask('api/outlook')); else syncRunLine();
  } catch (e) { /* the server has stopped: keep what is on screen */ }
}
/*</LINKED>*/

const fmtDate = (iso, opts) => { const [y, m, d] = iso.split('-').map(Number); return new Date(y, m - 1, d).toLocaleDateString('en-US', opts); };
const DIRS = { 0: 'N', 45: 'NE', 90: 'E', 135: 'SE', 180: 'S', 225: 'SW', 270: 'W', 315: 'NW' };
const dir8 = deg => ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round((((deg % 360) + 360) % 360) / 45) % 8];   // the model's winds come in any degree

// ---------------------------------------------------------------------
// Router (#/home, #/mountain, #/slabs, #/docs) and the bench drawer
// ---------------------------------------------------------------------
const PAGES = ['home', 'mountain', 'slabs', 'docs', 'lost'];
const TITLES = { home: 'Summit Stake · Mount Washington daily snowfall', mountain: 'The Mountain · Summit Stake', slabs: 'Slabs · Summit Stake',
  docs: 'Docs · Summit Stake', lost: 'Trail closed · Summit Stake' };
let page = 'home', scrollTarget = null;
function wantedPage() {
  const name = (location.hash.match(/^#\/?([^?#]*)/) || [])[1] || '';
  if (name === '' || name === 'home') return 'home';
  if (name === 'planner' || name === 'avalanche') return 'slabs';   // earlier Stage 3 addresses
  return PAGES.includes(name) && name !== 'lost' ? name : 'lost';
}
function route() {
  if (wipe.busy) return;                                          // plow() reads the address again under full cover and once it is done
  if (!route.ran || wantedPage() === page || REDUCED || document.hidden) showPage(wantedPage()); else plow();
}
/** Swap the page. Returns a promise when the page has something to load first, so the plow can wait for it a moment. */
function showPage(next) {
  const changed = next !== page; page = next;
  for (const p of PAGES) $('page-' + p).hidden = p !== page;
  document.querySelectorAll('.trails a').forEach(a => a.dataset.page === page ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  document.body.dataset.page = page;
  document.title = TITLES[page];
  if (scrollTarget && $(scrollTarget)) { $(scrollTarget).scrollIntoView(); scrollTarget = null; }
  else if (changed) window.scrollTo(0, 0);
  layoutAll(); layoutAvy();                                       // each lays out only its own page
  if (page === 'lost') startContinue(); else clearInterval(startContinue.timer);
  if (changed || !route.ran) typeDialogs(); route.ran = true;
  if (page === 'mountain') emit('open');                          // its snow falls again each time it is opened
  wake();
  return page === 'mountain' ? loadMountain() : null;
}
window.addEventListener('hashchange', route);
// a link that names a spot on another page (data-to): go there, then scroll to it
document.addEventListener('click', e => {
  const a = e.target.closest('a[data-to]'); if (!a) return;
  scrollTarget = a.dataset.to;
  if (location.hash === a.getAttribute('href')) { e.preventDefault(); $(scrollTarget).scrollIntoView(); scrollTarget = null; }
});

// ---------- changing page: a plow shoves a bank of snow across the screen. The page swaps once the snow covers it, then the
// blade follows the bank through and leaves the new page cleared, with a few crumbs behind. It pushes right toward a later
// tab and left toward an earlier one. The nav stays on top; the whole trip takes about 0.85 s ----------
const PUSH_MS = 390, CLEAR_MS = 460, HOLD_MS = 700;      // cover, uncover, and the longest to wait under the snow for a page that is still loading
const SNOW_TONES = ['#7fa0b8', '#a9c7da', '#cddfea', '#e2eef5', '#ffffff'];
const BLADE = [['#0b1a1f', 1], ['#8f2e14', 3], ['#c8371b', 4], ['#ec6a3e', 1], ['stripe', 4], ['#0b1a1f', 1]], BLADE_W = 14;   // colour, width: back to front
const wipe = { cv: null, art: null, scene: null, busy: false, clearing: null };
const easeNoise = (y, cell, s) => { const v = y / cell, j = Math.floor(v), f = v - j, g = f * f * (3 - 2 * f); return hash(j, 0, s) * (1 - g) + hash(j + 1, 0, s) * g; };
function snowball(r, contrast = 1) {                      // one clump of snow, lit from the upper left
  const cv = document.createElement('canvas'), c = cv.getContext('2d'); cv.width = cv.height = 2 * r + 1;
  for (let y = -r; y <= r; y++) for (let x = -r; x <= r; x++) {
    if (x * x + y * y > (r + 0.35) ** 2 * (0.86 + 0.28 * hash(Math.round(Math.atan2(y, x) * 2.2), r, 9))) continue;     // a slightly lumpy outline
    const lit = (contrast < 1 ? 2.75 : 2.5) - (x * 0.62 + y * 0.78) / (r + 0.5) * 2.1 * contrast;
    c.fillStyle = SNOW_TONES[clamp(Math.floor(lit + bay(x + r, y + r)), 0, 4)]; c.fillRect(x + r, y + r, 1, 1);
  }
  return cv;
}
function wipeArt() {                                      // drawn once, on the first page change
  const T = 144, tile = document.createElement('canvas'), c = tile.getContext('2d'); tile.width = tile.height = T;
  c.fillStyle = SNOW_TONES[2]; c.fillRect(0, 0, T, T);
  const soft = [5, 7, 9, 12, 16].map(r => snowball(r, 0.55)), N = 300;     // churned snow: soft clumps over one another, on a tile that wraps
  for (let i = 0; i < N; i++) {
    const b = soft[Math.min(4, Math.floor((1 - i / N) * 3 + hash(i, 1, 31) * 2.2))], r = b.width >> 1, x = Math.round(hash(i, 2, 31) * T), y = Math.round(hash(i, 3, 31) * T);
    for (const dx of [-T, 0, T]) for (const dy of [-T, 0, T]) c.drawImage(b, x + dx - r, y + dy - r);
  }
  return { tile, balls: [4, 6, 8, 11, 14].map(r => snowball(r)), loose: [1, 2, 3].map(r => snowball(r)) };
}
function wipeScene(cols, rows) {                          // the bank for this screen size
  const lean = Math.round(Math.min(cols * 0.2, rows * 0.34)), n = Math.round(rows / 2.6);
  const bank = Array.from({ length: n }, (_, i) => {      // clumps along the front: the big ones low, the small ones at the lip
    const y = (i + hash(i, 1, 3)) / n * (rows + 16) - 8, k = hash(i, 2, 3);
    return { y, s: Math.min(4, Math.floor(k * 3.2 + y / rows * 1.9)), dx: (k < 0.3 ? 5 : 0) - hash(i, 3, 3) * 15, ph: hash(i, 4, 3) };
  }).sort((a, b) => b.dx - a.dx);
  const spray = Array.from({ length: n }, (_, i) => { const k = hash(i, 5, 5);
    return { y: hash(i, 1, 5) * rows, ph: hash(i, 2, 5), far: 10 + hash(i, 3, 5) ** 2 * 60, up: 5 + hash(i, 4, 5) * 22, s: k < 0.18 ? 2 : k < 0.5 ? 1 : 0 }; });
  return { cols, rows, bank, spray, reach: lean + 26, base: y => lean * Math.pow(Math.max(0, y) / rows, 1.5) };   // base: the foot of the bank runs ahead of its top
}
function drawPush(g, sc, t, clearing) {
  const { cols, rows, base, reach } = sc, { tile, balls, loose } = wipe.art, end = cols + 16;
  const X = Math.round(clearing ? -reach + t * (cols + reach + 60) : -reach + t * (end + reach));
  const at = (b, x, y) => { if (x > -30 && x < cols + 4) g.drawImage(b, Math.round(x), Math.round(y)); };
  g.clearRect(0, 0, cols, rows);
  const snow = g.createPattern(tile, 'repeat'); snow.setTransform(new DOMMatrix([1, 0, 0, 1, clearing ? end + X + reach : X, 0])); g.fillStyle = snow;
  g.beginPath();
  if (!clearing) {
    if (t >= 1) { g.fillRect(0, 0, cols, rows); return; }
    for (const p of sc.spray) { const q = (p.ph + t * 2.6) % 1; at(loose[p.s], X + base(p.y) + 4 + p.far * q, p.y - p.up * 4 * q * (1 - q) + q * 10); }     // thrown ahead
    for (const p of sc.bank) { const q = (p.ph + t * 2.2) % 1, b = balls[p.s], r = b.width >> 1; at(b, X + base(p.y) + p.dx + Math.sin(q * 6.28) * 2.5 - r, p.y + q * 7 - r); }   // rolling
    for (let y = 0; y < rows; y++) { const e = Math.round(X + base(y) - 11 + 4 * easeNoise(y, 9, 7)); if (e > 0) g.rect(0, y, e, 1); }
    g.fill();
  } else {
    for (let y = 0; y < rows; y++) { const e = Math.max(0, Math.round(X + base(y))); if (e < cols) g.rect(e, y, cols - e, 1); }
    g.fill();
    for (let y = 0; y < rows; y++) {
      const b = Math.round(base(y)), stripe = (y + b >> 3) % 2 ? '#c8371b' : '#f2b636'; let x = X + b - BLADE_W;
      if (x > cols || x < -BLADE_W) continue;
      for (const [c, w] of BLADE) { g.fillStyle = c === 'stripe' ? stripe : c; g.fillRect(x, y, w, 1); x += w; }
    }
    for (const p of sc.spray) { const q = (p.ph + t * 2.2) % 1; if (q < 0.9) at(loose[Math.max(0, p.s - (q > 0.6 ? 1 : 0))], X + base(p.y) - BLADE_W - 4 - p.far * q, p.y + q * q * 24); }   // crumbs
  }
}
const nextFrame = () => new Promise(requestAnimationFrame), pause = ms => new Promise(done => setTimeout(done, ms));
async function sweep(ms, draw) { const t0 = await nextFrame(); for (let t = 0; t < 1;) { t = Math.min((await nextFrame() - t0) / ms, 1); draw(t); } }
async function plow() {
  wipe.busy = true;
  if (!wipe.cv) { wipe.cv = document.createElement('canvas'); wipe.cv.id = 'wipe'; wipe.cv.setAttribute('aria-hidden', 'true'); document.body.append(wipe.cv); wipe.art = wipeArt(); }
  const cv = wipe.cv, g = cv.getContext('2d');
  while (wantedPage() !== page) {
    const cols = Math.ceil(innerWidth / K), rows = Math.ceil(innerHeight / K);
    if (!wipe.scene || wipe.scene.cols !== cols || wipe.scene.rows !== rows) wipe.scene = wipeScene(cols, rows);
    cv.width = cols; cv.height = rows; cv.style.width = cols * K + 'px'; cv.style.height = rows * K + 'px';
    cv.style.transform = PAGES.indexOf(wantedPage()) < PAGES.indexOf(page) ? 'scaleX(-1)' : '';
    cv.hidden = false;
    await sweep(PUSH_MS, t => drawPush(g, wipe.scene, t, false));
    while (wantedPage() !== page) await Promise.race([showPage(wantedPage()), pause(HOLD_MS)]);      // under full cover; pressed again meanwhile: the latest page wins
    await nextFrame(); await nextFrame();                  // let the new page lay out before the blade starts moving
    wipe.clearing = sweep(CLEAR_MS, t => drawPush(g, wipe.scene, t, true));
    await wipe.clearing; wipe.clearing = null;
  }
  cv.hidden = true; wipe.busy = false;
}

// ---------- the 3D mountain: three.js is fetched and the scene built the first time the page is opened, never for the other pages ----------
let mountain = null;
function loadMountain() {
  if (mountain) return mountain;
  const slow = setTimeout(() => { $('loadHelp').hidden = false; }, 9000);
  mountain = startMountain().then(() => { $('loading').classList.add('hide'); wake(); }, err => {
    console.error('mountain', err);
    $('loadSay').textContent = "THE MOUNTAIN DIDN'T LOAD"; $('loadSay').classList.remove('blink');
    $('loadHelp').hidden = false; $('loadRetry').hidden = false;
  }).finally(() => clearTimeout(slow));
  return mountain;
}
$('loadRetry').onclick = () => location.reload();                  // browsers remember a failed import until the page is reloaded
// a pointer heading for the Mountain tab is head start enough to fetch three.js
document.querySelectorAll('a[href="#/mountain"]').forEach(a => { for (const e of ['pointerenter', 'touchstart', 'focus']) a.addEventListener(e, () => { import('three').catch(() => {}); }, { once: true, passive: true }); });

// ---------- trail closed: an arcade continue screen that counts down and goes home ----------
function startContinue() {
  clearInterval(startContinue.timer);
  $('lostWhere').textContent = decodeURIComponent(location.hash || '#');
  let n = 9; $('lostCount').textContent = n;
  startContinue.timer = setInterval(() => {
    if (--n > 0) { $('lostCount').textContent = n; return; }
    clearInterval(startContinue.timer); $('lostCount').textContent = '0'; location.hash = '#/home';
  }, 1000);
}

/*<BENCH>*/const wide = () => innerWidth > 1300;/*</BENCH>*/
// One game pixel, in CSS px. The canvas and every UI border, bevel and Jersey heading use it.
let K = 3;
function setPixelScale() {
  const k = clamp(Math.round((innerHeight - 72) / 250), 3, 5);     // never 2: below 3 the type hierarchy inverts
  if (k === K && setPixelScale.ran) { fitTopbar(); return; }
  K = k; setPixelScale.ran = true;
  document.documentElement.style.setProperty('--p', K + 'px');
  document.querySelectorAll('[data-pixel]').forEach(el => { el.innerHTML = pixelSVG(ICONS[el.dataset.pixel], K); });
  document.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML = pixelSVG(ICONS[el.dataset.icon], K); });
  for (const id in lastHud) delete lastHud[id];                    // icons baked into HUD text must be redrawn at the new size
  fitTopbar();
}
function fitTopbar() {                                             // four trails need room: drop the wordmark and date if they'd collide
  const bar = document.querySelector('.topbar'), q = sel => bar.querySelector(sel);
  bar.classList.remove('tight');
  if (innerWidth <= 900) return;                                   // the trails sit at the bottom of the screen there
  const gap = parseFloat(getComputedStyle(bar).columnGap) || 0, padX = parseFloat(getComputedStyle(bar).paddingLeft) * 2;
  const span = el => { let l = Infinity, r = -Infinity; for (const c of el.children) { const b = c.getBoundingClientRect(); if (b.width) { l = Math.min(l, b.left); r = Math.max(r, b.right); } } return r > l ? r - l : 0; };
  const side = Math.max(span(q('.brand')), span(q('.bar-right')));   // what each side needs, not the column it stretches to
  if (2 * side + q('.trails').scrollWidth + 2 * gap + padX > bar.clientWidth) bar.classList.add('tight');
}
window.pixelFonts.then(() => { fitTopbar(); queueLayout(); });      // the pixel fonts change every width once they load
/*<BENCH>*/
function setBench(open) {
  if (wide()) { $('shell').classList.toggle('bench-closed', !open); document.body.classList.remove('bench-open'); }
  else document.body.classList.toggle('bench-open', open);
  $('benchToggle').setAttribute('aria-expanded', String(open));
}
const benchIsOpen = () => wide() ? !$('shell').classList.contains('bench-closed') : document.body.classList.contains('bench-open');
$('benchToggle').onclick = () => setBench(!benchIsOpen());
$('scrim').onclick = () => setBench(false);
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !wide() && benchIsOpen()) setBench(false); });
/*</BENCH>*/

// ---------------------------------------------------------------------
// Test bench
// ---------------------------------------------------------------------
const shortDate = iso => fmtDate(iso, { weekday: 'short', month: 'short', day: 'numeric' }).replace(/,/g, '').toUpperCase();

/*<BENCH>*/
function syncBench() {
  const f = SS.f;
  $('dVal').textContent = shortDate(f.date);
  if (document.activeElement !== $('bTotal')) $('bTotal').value = f.total.toFixed(1);
  $('bTotalRange').value = Math.min(f.total, 30);
  $('bChance').value = f.chance; $('bChanceVal').textContent = f.chance + '%';
  document.querySelectorAll('#bDirs button').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.d === f.windDir)));
  $('bWind').value = f.windMph; $('bWindVal').textContent = `${f.windMph} MPH ${dir8(f.windDir)}`;
  $('bHi').value = f.hiF; $('bHiVal').textContent = f.hiF + '°F'; $('bLo').value = f.loF; $('bLoVal').textContent = f.loF + '°F';
  $('bRain').value = f.rainIn; $('bRainVal').textContent = f.rainIn.toFixed(2) + ' IN';
  $('bTime').textContent = `${(f.total / RATE_IN_PER_MIN * 60).toFixed(0)} SEC`;
  const a = SS.adj;
  $('bTuckNote').innerHTML = a.loading > 0.005
    ? `Tuckerman gets <b>x${a.factor.toFixed(2)}</b> the summit: x${a.direct.toFixed(2)} falls straight into the bowl, plus x${a.loading.toFixed(2)} blown off the plateau. The wind moves ${Math.round(a.theta * 100)}% of new snow.`
    : `No loading: ${f.windMph <= 15 ? 'the wind is too light to move snow' : 'the wind is not blowing into the bowl'}. Tuckerman gets x${a.factor.toFixed(2)}, its own snowfall only.`;
}
const setF = patch => SS.setForecast(patch);
$('bTotal').oninput = e => { const v = parseFloat(e.target.value); if (v >= 0) setF({ total: v }); };
$('bTotal').onchange = $('bTotal').onblur = () => { $('bTotal').value = SS.f.total.toFixed(1); };   // never leave "-5" in the field
$('bTotalRange').oninput = e => setF({ total: +e.target.value });
const nudge = d => e => setF({ total: SS.f.total + d * (e.shiftKey ? 1 : 0.5) });
$('bMinus').onclick = nudge(-1); $('bPlus').onclick = nudge(1);
$('bChance').oninput = e => setF({ chance: +e.target.value });
document.querySelectorAll('#bDirs button').forEach(b => b.onclick = () => setF({ windDir: +b.dataset.d }));
$('bWind').oninput = e => setF({ windMph: +e.target.value });
$('bHi').oninput = e => setF({ hiF: +e.target.value, loF: Math.min(SS.f.loF, +e.target.value) });
$('bLo').oninput = e => setF({ loF: +e.target.value, hiF: Math.max(SS.f.hiF, +e.target.value) });
$('bRain').oninput = e => setF({ rainIn: +e.target.value });
$('bReplay').onclick = () => SS.replay();
$('bFull').onclick = () => SS.showFull();
$('bClear').onclick = () => setF({ total: 0 });
$('bCopyNext').onclick = () => {                    // carry a storm into the next day, then move there to adjust it
  const i = SS.dayIndex; if (i >= SS.days.length - 1) return;
  SS.setForecast({ ...Object.fromEntries(FIELDS.map(k => [k, SS.f[k]])), date: SS.days[i + 1].date }); SS.selectDay(i + 1);
};
$('bClearAll').onclick = () => SS.setOutlook(SS.days.map(() => ({ total: 0 })));
/*</BENCH>*/
$('replay').onclick = () => SS.replay();

// ---------------------------------------------------------------------
// The 7-day outlook. Two ways to change the day in view: the strip on Home and the calendar in the bench.
// Both call SS.selectDay. The Mountain ignores it and always shows today (glue.js).
// ---------------------------------------------------------------------
const WD = ['S', 'M', 'T', 'W', 'T', 'F', 'S'];
const weekday = iso => { const [y, m, d] = iso.split('-').map(Number); return new Date(y, m - 1, d).getDay(); };
const relDay = i => i === 0 ? 'TODAY' : i === 1 ? 'TOMORROW' : `IN ${i} DAYS`;
const mk = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html) e.innerHTML = html; return e; };
function dayCells(host, cls, html, cols) {                 // the dates go in with each sync: they move on at midnight
  const cells = SS.days.map((_, i) => { const b = mk('button', cls, html); b.type = 'button'; b.onclick = () => SS.selectDay(i); host.append(b); return b; });
  host.addEventListener('keydown', e => {                    // arrow keys walk the days and keep focus on the picked one
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[e.key];
    if (!step || !e.target.closest('button')) return;
    e.preventDefault(); SS.selectDay(SS.dayIndex + step); cells[SS.dayIndex].focus();
  });
  return cells;
}
const homeCells = dayCells($('oDays'), 'od', '<s><i></i></s><b></b>', 0);
/*<BENCH>*/
const benchHeads = SS.days.map(() => { const h = mk('span', 'wh'); $('bDays').append(h); return h; });
const benchCells = dayCells($('bDays'), 'bd', '<b></b><span></span>', 7);
/*</BENCH>*/
const step = d => () => SS.selectDay(SS.dayIndex + d);
for (const [prev, next] of [['oPrev', 'oNext']/*<BENCH>*/, ['dPrev', 'dNext']/*</BENCH>*/]) { $(prev).onclick = step(-1); $(next).onclick = step(1); }
function syncOutlook() {
  const top = Math.max(2, ...SS.days.map(d => d.total)), i0 = SS.dayIndex;      // bars scale to the outlook's own biggest day (the model's days are often an inch or two)
  SS.days.forEach((d, i) => {
    const on = String(i === i0), snow = d.total > 0, lab = `${shortDate(d.date)}: ${snow ? d.total.toFixed(1) + ' INCHES' : 'NO SNOW'}`;
    const h = homeCells[i];
    h.querySelector('b').textContent = WD[weekday(d.date)];
    h.setAttribute('aria-pressed', on); h.setAttribute('aria-label', lab); h.title = lab; h.classList.toggle('dry', !snow); h.classList.toggle('today', i === 0);
    h.querySelector('i').style.height = snow ? Math.max(14, d.total / top * 100) + '%' : '';
    /*<BENCH>*/const c = benchCells[i];
    benchHeads[i].textContent = WD[weekday(d.date)]; c.querySelector('b').textContent = +d.date.slice(8);
    c.setAttribute('aria-pressed', on); c.setAttribute('aria-label', lab); c.classList.toggle('dry', !snow); c.classList.toggle('today', i === 0);
    c.querySelector('span').textContent = snow ? d.total.toFixed(1) : '-';/*</BENCH>*/
  });
  const date = shortDate(SS.f.date), rel = relDay(i0), first = String(i0 === 0), last = String(i0 === SS.days.length - 1);
  $('heroDate').innerHTML = `${date} <b>${rel}</b>`; $('dateChip').textContent = date;
  /*<BENCH>*/$('dVal').textContent = date; $('bRel').textContent = rel;/*</BENCH>*/
  for (const id of ['oPrev'/*<BENCH>*/, 'dPrev'/*</BENCH>*/]) $(id).setAttribute('aria-disabled', first);
  for (const id of ['oNext'/*<BENCH>*/, 'dNext', 'bCopyNext'/*</BENCH>*/]) $(id).setAttribute('aria-disabled', last);
}
/*<BENCH>*/$('benchClose').onclick = () => setBench(false);/*</BENCH>*/

/*<LINKED>*/
// what the page is showing: the network's live outlook, or an old one the server kept when Open-Meteo could not be reached.
// The chip on Home says which; hovering it gives the model, when it forecast, and any input-check warning.
const timeOf = iso => new Date(iso).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
// A forecast is old when its run failed (the server says so) or when it is over a day old because no run ever started. The two
// spare hours cover a nightly run that begins late.
const OLD_MS = 26 * 3600e3, isOld = m => !!m.stale || Date.now() - Date.parse(m.issued) > OLD_MS;
function syncModelLink() {
  const m = SS.model, hl = $('hLink'), old = !!m && isOld(m);
  hl.classList.toggle('live', !!m && !old); hl.classList.toggle('stale', old);
  if (!m) return;
  const md = m.model || {}, when = m.issued ? timeOf(m.issued) : '?', s = m.sanity;
  hl.textContent = old ? 'OLD FORECAST' : 'LIVE MODEL';
  hl.title = `${md.file || 'model'} (${md.architecture || '?'}, dropout ${md.dropout}, ${md.fitValidationSplit || '?'} fit-validation years), forecast issued ${when}`
    + (old ? '. There is no newer one yet.' : '')
    + (s && s.worstDeviation > s.warnThreshold ? `. Input check: ${s.suspectFeatures.join(', ')} sit up to ${s.worstDeviation} deviations from the training data.` : '');
  syncRunLine();
}
// the credits' run line: the model file, when it last ran, and when the server says the next run is (00 UTC until it has said)
function syncRunLine() {
  const m = SS.model, line = $('runLine'); if (!line || !m || !m.issued) return;
  const local = (d, o) => d.toLocaleString('en-US', o).toUpperCase();
  const last = new Date(m.issued), now = new Date(), next = nextRun ? new Date(nextRun) : new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1));
  line.innerHTML = `MODEL <b>${(m.model && m.model.label) || '?'}</b><br>RAN ${local(last, { weekday: 'short', hour: 'numeric', minute: '2-digit' })}`
    + (isOld(m) ? ' (OLD)' : '') + ` · NEXT ${local(next, { hour: 'numeric', minute: '2-digit' })}`;
}
SS.on(kind => { if (kind === 'model') syncModelLink(); });
/*</LINKED>*/

// ---------------------------------------------------------------------
// HERO: a hand-built pixel-art scene. Every pixel is drawn into a small
// buffer (about 360 × 280) and scaled up by a whole number with
// nearest-neighbour sampling, so each game pixel stays a crisp square.
// Colours come from one palette; gradients are ordered (Bayer) dithers.
// ---------------------------------------------------------------------
const hero = $('hero'), stage = document.querySelector('.hero-stage'), canvas = $('scene'), ctx = canvas.getContext('2d');
const C32 = h => { const n = parseInt(h.slice(1), 16); return ((255 << 24) | ((n & 255) << 16) | (((n >> 8) & 255) << 8) | (n >> 16)) >>> 0; };
const P = Object.fromEntries(Object.entries({
  ink: '#0b1a1f', tag: '#0b2a2f', cream: '#f6efdc', mustard: '#f2b636',
  sky0: '#0e5c63', sky1: '#17777a', sky2: '#2a9a94', sky3: '#5fc4b5', sky4: '#a6e3d4', sky5: '#e9edd6',
  ov0: '#4a6468', ov1: '#5e787b', ov2: '#7b9496', ov3: '#9db1b1', ov4: '#bccbca', ov5: '#d7dedb',
  sun0: '#fff2c4', sun1: '#f7c95b', sun2: '#f08a3c',
  cl0: '#ffffff', cl1: '#e8f4f2', cl2: '#bfdcd8',
  far0: '#7fb6d6', far1: '#9cc8e0', far2: '#b7dbea', farE: '#d2ebf4',
  mid0: '#4f8fbd', mid1: '#6aa6cb', mid2: '#86bcd9', midE: '#a9d2e7',
  nea0: '#2c6593', nea1: '#3f7aa8', nea2: '#5a98c3', neaE: '#79b0d3',
  soil0: '#22323a', soil1: '#2b3d45',
  rock0: '#2f3e44', rock1: '#45575c', rock2: '#5f7374', rock3: '#8aa09c', lich0: '#b6c46c', lich1: '#d9c46a',
  snow0: '#ffffff', snow1: '#f1f8fb', snow2: '#e2eef5', snow3: '#cddfea', snowS: '#a9c7da',
  paint0: '#fbf5e3', paint1: '#ece3cb', paint2: '#cdbf9c', wood0: '#a8774a', wood1: '#7d5634', wood2: '#5a3c23',
  side0: '#8d7b62', side1: '#74644f', side2: '#5b4e3d', mark: '#1a1712', red: '#c8371b',
  bolt0: '#e8e4da', bolt1: '#9c968a', bolt2: '#5a564e', rust: '#8a4a1c',
  enA0: '#5fc4b5', enA1: '#2a9a94', enA2: '#17777a', enR0: '#ec6a3e', enR1: '#c8371b', enR2: '#8f2e14',
  roof0: '#a0744a', roof1: '#7a5233', roof2: '#4b301b', rime0: '#ffffff', rime1: '#d2ebf4',
  dusk0: '#1b2a4e', dusk1: '#2e3d6b', dusk2: '#5a4f86', dusk3: '#a0628a', dusk4: '#e07a5f', dusk5: '#f4b860',
  nig0: '#060b1a', nig1: '#0a1328', nig2: '#0f1c36', nig3: '#152645', nig4: '#1c3153', nig5: '#243c60',
  ovn0: '#141c28', ovn1: '#1a2432', ovn2: '#212c3b', ovn3: '#283545', ovn4: '#303e4f', ovn5: '#384858',
  dcl0: '#fbe3cf', dcl1: '#f0b9a4', dcl2: '#b97f96', ncl0: '#56657f', ncl1: '#43526b', ncl2: '#334158',
  moon0: '#f4f1e1', moon1: '#d6d3bf', moon2: '#b3b09c', moonD: '#22304c', moonR: '#34436a',
}).map(([k, v]) => [k, C32(v)]));
const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map(v => (v + 0.5) / 16);
const bay = (x, y) => BAYER[((y & 3) << 2) | (x & 3)];
const hash = (x, y, s) => { let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(s, 1442695041)) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); h ^= h >>> 16; return (h >>> 0) / 4294967296; };

// a 3×5 pixel font for everything painted inside the scene (signs, stake numbers, tags)
const FONT = {
  0: '111101101101111', 1: '010110010010111', 2: '111001111100111', 3: '111001111001111', 4: '101101111001001',
  5: '111100111001111', 6: '111100111101111', 7: '111001001010010', 8: '111101111101111', 9: '111101111001111',
  A: '010101111101101', B: '110101110101110', C: '011100100100011', D: '110101101101110', E: '111100110100111',
  F: '111100110100100', G: '011100101101011', H: '101101111101101', I: '111010010010111', J: '001001001101010',
  K: '101101110101101', L: '100100100100111', M: '1000111011101011000110001', N: '1000111001101011001110001', O: '010101101101010',
  P: '110101110100100', Q: '010101101110011', R: '110101110101101', S: '011100010001110', T: '111010010010010',
  U: '101101101101111', V: '101101101101010', W: '1000110001101011101110001', X: '101101010101101', Y: '101101010010010',
  Z: '111001010100111', '.': '000000000000010', ',': '000000000010100', ':': '000010000010000', '-': '000000111000000',
  '/': '001001010100100', '"': '101101000000000', '×': '000101010101000', '·': '000000010000000', ' ': '000000000000000',
};
const glyphW = ch => (FONT[ch] || FONT[' ']).length / 5;
const textW = s => [...String(s).toUpperCase()].reduce((w, ch) => w + glyphW(ch) + 1, 0) - 1;

// ---------- the pixel buffer ----------
let KC = 3, IW = 0, IH = 0, G = 0, PPI = 4, STAKE_IN = 48, img = null, buf = null;
function px(x, y, c) { if (x >= 0 && y >= 0 && x < IW && y < IH) buf[y * IW + x] = c; }
function rect(x, y, w, h, c) {
  const x0 = Math.max(0, x), y0 = Math.max(0, y), x1 = Math.min(IW, x + w), y1 = Math.min(IH, y + h);
  for (let yy = y0; yy < y1; yy++) buf.fill(c, yy * IW + x0, yy * IW + x1);
}
function text3(s, x, y, c) {
  for (const ch of String(s).toUpperCase()) { const g = FONT[ch] || FONT[' '], w = g.length / 5; for (let i = 0; i < g.length; i++) if (g[i] === '1') px(x + i % w, y + (i / w | 0), c); x += w + 1; }
}

let xS = 0, xT = 0, mx = 0, tSec = 0, mouseX = 0;
hero.addEventListener('pointermove', e => { const r = hero.getBoundingClientRect(); mouseX = (e.clientX - r.left) / r.width - .5; });
const STAKE_DEF = {
  S: { seed: 7, sign: ['SUMMIT', '6,288 FT'], en: ['enA0', 'enA1', 'enA2'], bolts: [20, 34], rust: 5, knot: 27, rimeK: 1 },
  T: { seed: 19, sign: ['TUCKERMAN', 'BOWL 4,660'], en: ['enR0', 'enR1', 'enR2'], bolts: [17, 31], rust: 4, knot: 23, rimeK: 0.4 },
};

// ---------- sky, sun, moon, clouds, the real Presidential skyline ----------
// The sky follows the real clock: the sun sits where it is over the summit right now (low-precision USNO solar
// coordinates, good to about a degree), the sky runs through dusk into night, and after sunset a moon rises opposite
// the sun, so there is always one at night, showing tonight's real phase. The view faces south: east is on the left.
const SKYC = ['sky0', 'sky1', 'sky2', 'sky3', 'sky4', 'sky5'].map(k => P[k]);
const OVC = ['ov0', 'ov1', 'ov2', 'ov3', 'ov4', 'ov5'].map(k => P[k]);
const DUSKC = ['dusk0', 'dusk1', 'dusk2', 'dusk3', 'dusk4', 'dusk5'].map(k => P[k]);
const NIGHTC = ['nig0', 'nig1', 'nig2', 'nig3', 'nig4', 'nig5'].map(k => P[k]);
const OVNC = ['ovn0', 'ovn1', 'ovn2', 'ovn3', 'ovn4', 'ovn5'].map(k => P[k]);
const SITE = { lat: 44.2706, lon: -71.3033 };
const DAYSKY = { alt: 30, az: 180, phase: 0.5, dusk: 0, night: 0 };     // the booklet cover is always drawn by day
function skyState(date) {
  const D = Math.PI / 180, n = date.getTime() / 864e5 - 10957.5;      // days since J2000.0
  const g = (357.529 + 0.98560028 * n) * D, q = 280.459 + 0.98564736 * n;
  const lam = (q + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * D, eps = (23.439 - 3.6e-7 * n) * D;   // the sun's ecliptic longitude
  const ra = Math.atan2(Math.cos(eps) * Math.sin(lam), Math.cos(lam)), dec = Math.asin(Math.sin(eps) * Math.sin(lam));
  const H = (280.46061837 + 360.98564736629 * n + SITE.lon) * D - ra, phi = SITE.lat * D;   // hour angle from local sidereal time
  const alt = Math.asin(Math.sin(phi) * Math.sin(dec) + Math.cos(phi) * Math.cos(dec) * Math.cos(H)) / D;
  const az = (Math.atan2(-Math.cos(dec) * Math.sin(H), Math.sin(dec) * Math.cos(phi) - Math.cos(dec) * Math.sin(phi) * Math.cos(H)) / D + 360) % 360;
  const moonLon = 218.316 + 13.176396 * n + 6.289 * Math.sin((134.963 + 13.064993 * n) * D);   // the Moon's mean longitude + its main term
  return { alt, az, phase: ((moonLon - lam / D) % 360 + 360) % 360 / 360,                    // 0 new, 0.25 first quarter, 0.5 full
    dusk: clamp((6 - alt) / 8, 0, 1), night: clamp(-alt / 10, 0, 1) };                       // golden hour → civil twilight → night
}
let skyNow = skyState(new Date()), skyAt = 0;
// sky position → screen. Azimuth 60°–300° spans the open sky (right of the score cards on wide screens).
// Altitude 0° sits on the far ridgeline (from the summit nothing stands higher, so the sun is up until it sets);
// the highest sun (~69° at midsummer) sits just under the stake signs.
let skyX0 = 0, skyHorizon = 0;
const skyXY = (az, alt, R) => {
  const yH = skyHorizon || IH * 0.45, yTop = Math.min(signBox(xS).sy0 + 19 + R + 2, yH - R);
  return { x: Math.round(skyX0 + (IW - skyX0) * (0.04 + 0.92 * clamp((az - 60) / 240, 0, 1)) - mx * 0.2),
    y: Math.round(alt >= 0 ? yH - Math.sqrt(Math.min(alt / 69, 1)) * (yH - yTop) : yH + Math.min(-alt, 4) / 2 * R) };
};
function drawSky(ov, sk = DAYSKY) {
  for (let y = 0; y < IH; y++) {
    const v = clamp(y / (G * 0.98), 0, 1) * 5, s = Math.min(Math.floor(v), 4), f = v - s;
    for (let x = 0; x < IW; x++) {
      let pal = SKYC;
      if (sk.dusk > 0 && bay(x + 1, y + 2) < sk.dusk) pal = DUSKC;
      if (sk.night > 0 && bay(x + 3, y) < sk.night) pal = NIGHTC;
      if (bay(x + 2, y + 1) < ov) pal = sk.night > 0.5 ? OVNC : OVC;
      buf[y * IW + x] = f > bay(x, y) ? pal[s + 1] : pal[s];
    }
  }
}
function drawStars(ov, sk) {                                               // fixed, a few twinkling, more as the night deepens
  if (sk.night <= 0 || ov >= 0.5) return;
  const N = Math.round(IW * IH / 700);
  for (let i = 0; i < N; i++) {
    if (hash(i, 3, 41) > sk.night) continue;
    const x = Math.floor(hash(i, 1, 41) * IW), y = Math.floor(hash(i, 2, 41) * IH * 0.6);
    const tw = REDUCED ? 1 : Math.sin(tSec * (0.8 + hash(i, 4, 41) * 2.2) + i);
    if (tw < -0.55) continue;
    px(x, y, hash(i, 5, 41) < 0.35 ? P.rime1 : P.cream);
    if (hash(i, 6, 41) < 0.07 && tw > 0.6) { px(x - 1, y, P.nig5); px(x + 1, y, P.nig5); px(x, y - 1, P.nig5); px(x, y + 1, P.nig5); }
  }
}
function drawSun(ov, sk) {
  if (ov > 0.62 || sk.alt < -4) return;
  const R = Math.round(IH * 0.1), { x: cx, y: cy } = skyXY(sk.az, sk.alt, R), veiled = ov > 0.12;
  for (let dy = -R; dy <= R; dy++) {
    const v = dy / R;
    if (!veiled && v > 0.18 && ((v - 0.18) * 5.2) % 1 < 0.22 + 0.3 * (v - 0.18)) continue;   // the 70s stripes across the lower half
    const half = Math.floor(Math.sqrt(R * R - dy * dy)), y = cy + dy;
    for (let dx = -half; dx <= half; dx++) {
      const x = cx + dx;
      if (veiled) { if (half - Math.abs(dx) < 2 && bay(x, y) < 0.5) continue; px(x, y, P.ov5); continue; }   // the sun through cloud
      const t = v + 1;
      px(x, y, t < 0.85 ? (t > 0.55 && bay(x, y) < (t - 0.55) / 0.3 ? P.sun1 : P.sun0) : (t < 1.4 ? P.sun1 : (bay(x, y) < (t - 1.4) / 0.6 ? P.sun2 : P.sun1)));
    }
  }
}
const CRATERS = [[-0.32, -0.28, 0.22], [0.28, 0.18, 0.2], [-0.12, 0.46, 0.15], [0.42, -0.38, 0.13], [-0.5, 0.2, 0.12]];
function drawMoon(ov, sk) {
  if (ov > 0.62 || sk.night <= 0) return;
  const R = Math.max(5, Math.round(IH * 0.055)), { x: cx, y: cy } = skyXY((sk.az + 180) % 360, -sk.alt, R);
  const k = Math.cos(sk.phase * 2 * Math.PI), waxing = sk.phase < 0.5, veiled = ov > 0.12;
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
    const u = (dx + 0.5) / (R + 0.5), v = (dy + 0.5) / (R + 0.5), r2 = u * u + v * v;
    if (r2 > 1) continue;
    const x = cx + dx, y = cy + dy;
    if (bay(x, y) > sk.night * 1.6) continue;                              // fades in through twilight
    if (veiled) { if (bay(x, y) < 0.5) px(x, y, P.ovn5); continue; }
    const w = Math.sqrt(1 - v * v), lit = waxing ? u > k * w : u < -k * w;   // waxing is lit on the right, as seen from the north
    if (!lit) { px(x, y, r2 > 0.78 ? P.moonR : P.moonD); continue; }       // the dark side, faint with earthshine
    const crater = CRATERS.some(([a, b, c]) => (u - a) ** 2 + (v - b) ** 2 < c * c);
    px(x, y, crater ? (bay(x, y) < 0.5 ? P.moon2 : P.moon1) : r2 > 0.8 && bay(x, y) < 0.5 ? P.moon1 : P.moon0);
  }
}
const CLOUDS = [{ x: 0.12, y: 0.16, w: 22 }, { x: 0.47, y: 0.08, w: 30 }, { x: 0.9, y: 0.22, w: 18 }];
const CLC = ['cl0', 'cl1', 'cl2'].map(k => P[k]), DCLC = ['dcl0', 'dcl1', 'dcl2'].map(k => P[k]), NCLC = ['ncl0', 'ncl1', 'ncl2'].map(k => P[k]);
function drawClouds(ov, windFlow, sk = DAYSKY) {
  for (const c of CLOUDS) {
    const w = c.w, h = Math.round(w * 0.32), span = IW + w * 2;
    const cx = Math.round(((c.x * IW + tSec * 1.5 * (windFlow || 0.3)) % span + span) % span - w), cy = Math.round(c.y * IH);
    for (let dy = -h; dy <= 1; dy++) for (let dx = -w / 2; dx <= w / 2; dx++) {
      const u = dx / (w / 2);
      const top = -h * (0.55 + 0.45 * Math.cos(u * 2.6)) * (Math.abs(u) < 1 ? 1 : 0);
      if (dy < top) continue;
      const x = cx + Math.round(dx), y = cy + dy, tier = dy >= 0 ? 2 : dy > top + 1 ? 1 : 0;
      let col = CLC[tier];
      if (sk.dusk > 0 && bay(x, y + 1) < sk.dusk) col = DCLC[tier];         // lit pink from below at sunset
      if (sk.night > 0 && bay(x + 1, y) < sk.night) col = NCLC[tier];
      if (ov > 0.2 && bay(x, y) < ov) col = sk.night > 0.5 ? (dy >= 0 ? P.ovn3 : P.ovn4) : (dy >= 0 ? P.ov3 : P.ov4);
      px(x, y, col);
    }
  }
}
const RIDGES = [
  { prof: SKYLINE.layers[0], base: .80, h: .48, c: ['far0', 'far1', 'far2'], edge: 'farE', par: .3 },
  { prof: SKYLINE.layers[1], base: .86, h: .36, c: ['mid0', 'mid1', 'mid2'], edge: 'midE', par: .6 },
  { prof: SKYLINE.layers[2], base: .93, h: .27, c: ['nea0', 'nea1', 'nea2'], edge: 'neaE', par: 1 },
];
function ridgeTop(L, x) {
  const n = L.prof.length, u = clamp(x / IW * 0.94 + 0.03, 0, 1) * (n - 1), i = Math.floor(u), f = u - i;
  return IH * L.base - (L.prof[i] * (1 - f) + L.prof[Math.min(i + 1, n - 1)] * f - 350) / (1930 - 350) * IH * L.h;
}
function drawRidges(ov) {
  for (const L of RIDGES) {
    const n = L.prof.length, base = IH * L.base, hh = IH * L.h, cs = L.c.map(k => P[k]);
    for (let x = 0; x < IW; x++) {
      const u = clamp((x - mx * L.par) / IW * 0.94 + 0.03, 0, 1) * (n - 1), i = Math.floor(u), f = u - i;
      const e = L.prof[i] * (1 - f) + L.prof[Math.min(i + 1, n - 1)] * f;
      const top = Math.round(base - (e - 350) / (1930 - 350) * hh);
      for (let y = Math.max(0, top); y < IH; y++) {
        if (y === top) { buf[y * IW + x] = P[L.edge]; continue; }
        const v = clamp((y - top) / Math.max(base - top, 6), 0, 1) * 2, s = Math.min(Math.floor(v), 1), fr = v - s;
        let col = fr > bay(x, y) ? cs[s + 1] : cs[s];
        if (ov > 0.1 && bay(x + 1, y + 3) < ov * 0.45) col = P.ov3;
        buf[y * IW + x] = col;
      }
    }
  }
}

// ---------- ground: summit felsenmeer (frost-shattered rock) ----------
let rocks = [], boulders = [];
function rasterRock(list, cx, base, w, h, r) {
  const x0 = Math.round(cx - w / 2), tops = [];
  for (let i = 0; i <= w; i++) {
    const u = i / w, arch = Math.pow(Math.sin(u * Math.PI), 0.55) * (0.85 + 0.25 * Math.sin(u * 7 + cx));
    const top = Math.round(base - h * arch), x = x0 + i;
    tops.push([x, top]);
    for (let y = top; y <= base; y++) {
      const d = y - top, hsh = hash(x, y, 31);
      let c = u < 0.3 ? P.rock2 : u < 0.68 ? P.rock1 : P.rock0;
      if (d === 0) c = u < 0.62 ? P.rock3 : P.rock2;
      else if (d === 1 && u < 0.45) c = P.rock2;
      if (hsh < 0.035 && d < h * 0.6) c = hsh < 0.018 ? P.lich0 : P.lich1;
      else if (hsh > 0.93) c = P.rock0;
      list.push(x, y, c);
    }
  }
  return tops;
}
function buildGround() {
  const r = rng(91); rocks = []; boulders = [];
  for (let x = -4; x < IW + 4; x += 3 + Math.floor(r() * 9)) {
    if (Math.abs(x - xS) < 18 || Math.abs(x - xT) < 18) continue;          // the stakes' plots are cleared
    rasterRock(rocks, x, G + 2 + Math.floor(r() * Math.max(2, IH - G - 6)), 5 + Math.floor(r() * 14), 2 + Math.floor(r() * 9), r);
  }
  boulders = [
    { list: [], tops: null }, { list: [], tops: null },
  ];
  boulders[0].tops = rasterRock(boulders[0].list, Math.round(IW * 0.025), IH + 6, Math.max(44, Math.round(IW * 0.16)), Math.round(IH * 0.2), r);
  boulders[1].tops = rasterRock(boulders[1].list, Math.round(IW * 0.985), IH + 8, Math.max(48, Math.round(IW * 0.18)), Math.round(IH * 0.24), r);
}
const blit = list => { for (let i = 0; i < list.length; i += 3) px(list[i], list[i + 1], list[i + 2]); };
function drawGround() {
  for (let y = G + 1; y < IH; y++) for (let x = 0; x < IW; x++) buf[y * IW + x] = bay(x * 3, y) < 0.35 ? P.soil1 : P.soil0;
  blit(rocks);
}

// ---------- one wooden snow stake ----------
function signBox(xc) { return { sx0: xc - 25, sw: 50, sh: 19, sy0: G - STAKE_IN * PPI - 3 - 19 }; }
function drawStake(xc, o) {
  const yTop = G - STAKE_IN * PPI - 3, yBot = G + 6;
  // weathered side of the post (raw wood), drawn as a parallelogram for depth
  for (let x = 8; x <= 10; x++) for (let y = yTop - (x - 8); y <= yBot; y++) {
    const g = hash(x, y >> 2, o.seed + 5);
    px(xc + x, y, g < .25 ? P.side2 : g < .55 ? P.side1 : P.side0);
  }
  const ky = G - o.knot * PPI;
  px(xc + 9, ky - 1, P.wood2); px(xc + 9, ky, P.ink); px(xc + 9, ky + 1, P.wood2); px(xc + 8, ky, P.wood2);
  // painted face, worn through to bare wood along the edges and near the ground
  for (let y = yTop; y <= yBot; y++) for (let x = -8; x <= 7; x++) {
    const h = hash(x, y >> 1, o.seed), edge = x <= -7 || x >= 6, low = y > G - 3 * PPI;
    let c = x === -8 ? P.paint0 : x === 7 ? P.paint2 : P.paint1;
    if ((edge && h < 0.3) || (low && h < 0.16) || h < 0.01) c = h < 0.09 ? P.wood1 : P.wood0;
    px(xc + x, y, c);
  }
  // inch scale: a tick every inch, a red band every six, numbers where they fit
  for (let i = 0; i <= STAKE_IN; i++) {
    const y = G - i * PPI;
    if (i % 6 === 0 && i > 0) {
      for (let x = -8; x <= 7; x++) if (x < -4 || x > 4 || PPI < 3) px(xc + x, y, P.red);
      if (PPI >= 3 || i % 12 === 0) text3(i, xc - (textW(String(i)) >> 1), y - 2, P.red);
    } else {
      if (PPI < 2 && i % 2) continue;                                         // at 1 px per inch, tick every other inch
      for (let k = 0; k < (i % 2 ? 2 : 4); k++) px(xc - 8 + k, y, P.mark);
      if (PPI >= 4 && i % 2 === 0 && i > 0) text3(i, xc - (textW(String(i)) >> 1), y - 2, P.mark);
    }
  }
  // two lag bolts with rust running down the paint
  for (const b of o.bolts) {
    const y = G - b * PPI;
    px(xc + 4, y, P.bolt0); px(xc + 5, y, P.bolt1); px(xc + 4, y + 1, P.bolt1); px(xc + 5, y + 1, P.bolt2);
    for (let k = 2; k < 2 + o.rust; k++) if (hash(4, y + k, o.seed) < 1 - (k - 2) / o.rust) px(xc + 4, y + k, P.rust);
  }
  // outline, so the stake reads against snow and sky alike
  for (let y = yTop; y <= yBot; y++) px(xc - 9, y, P.ink);
  for (let y = yTop - 3; y <= yBot; y++) px(xc + 11, y, P.ink);
  // the enamel sign
  const { sx0, sw, sh, sy0 } = signBox(xc), [e0, e1, e2] = o.en.map(k => P[k]);
  rect(xc - 8, yTop, 16, 2, P.paint2);                                    // shadow under the sign
  rect(sx0, sy0, sw, sh, P.ink); rect(sx0 + 1, sy0 + 1, sw - 2, sh - 2, e1);
  rect(sx0 + 1, sy0 + 1, sw - 2, 1, e0); rect(sx0 + 1, sy0 + sh - 2, sw - 2, 1, e2);
  rect(sx0 + 3, sy0 + 2, sw - 6, 1, P.cream); rect(sx0 + 3, sy0 + sh - 3, sw - 6, 1, P.cream);
  rect(sx0 + 2, sy0 + 3, 1, sh - 6, P.cream); rect(sx0 + sw - 3, sy0 + 3, 1, sh - 6, P.cream);
  for (const [bx, by] of [[1, 1], [sw - 2, 1], [1, sh - 2], [sw - 2, sh - 2]]) px(sx0 + bx, sy0 + by, P.bolt0);
  text3(o.sign[0], xc - (textW(o.sign[0]) >> 1), sy0 + 4, P.cream);
  text3(o.sign[1], xc - (textW(o.sign[1]) >> 1), sy0 + 10, P.cream);
  // little gabled roof over the sign
  for (let k = 0; k < 8; k++) {
    const half = 28 - k * 3, y = sy0 - 1 - k;
    for (let x = -half; x < half; x++) px(xc + x, y, k === 0 ? P.roof2 : (x < -half + 3 || x >= half - 3) ? P.roof0 : (hash(x, y, 3) < 0.12 ? P.roof2 : P.roof1));
    px(xc - half - 1, y, P.ink); px(xc + half, y, P.ink);
  }
  rect(xc - 7, sy0 - 9, 14, 1, P.ink);
}
const roofTop = (xc, x) => { const { sy0 } = signBox(xc), d = x >= xc ? x - xc + 1 : xc - x; return sy0 - 1 - clamp(Math.floor((28 - d) / 3), 0, 7); };
function drawCap(xc, L, seed) {
  const c = Math.min(Math.round(L * PPI * 0.5), 9);
  if (c < 1) return;
  for (let x = xc - 29; x <= xc + 28; x++) {
    const t = roofTop(xc, x) - 1, extra = c > 2 && hash(x, 0, seed) > 0.72 ? 1 : 0;
    for (let k = 0; k < c + extra; k++) px(x, t - k, k === 0 ? P.snow2 : k === c + extra - 1 ? P.snow0 : P.snow1);
  }
  const eave = signBox(xc).sy0 - 1;                                           // cornice curling off the lee (east) eave
  for (let j = 0; j <= Math.ceil(c * 0.6); j++) for (let y = eave - c + 1 + j; y <= eave + (j >> 1); y++) px(xc + 29 + j, y, y === eave + (j >> 1) ? P.snow2 : P.snow0);
}
function drawRime(xc, k, seed, snowTop) {
  if (k <= 0.02) return;
  const { sx0, sy0, sh } = signBox(xc);
  const spike = (x0, y, s) => {
    const len = Math.round((1 + hash(y, s, seed) * 4) * k);
    for (let i = 0; i < len; i++) px(x0 - i, y, i === 0 ? P.rime0 : P.rime1);
    if (len > 2) px(x0 - len, y - 1, P.rime1);
  };
  for (let y = sy0 - 8; y < sy0; y++) if (hash(y, 2, seed) < 0.8) spike(xc - (28 - (sy0 - 1 - y) * 3) - 2, y, 1);   // roof's west slope
  for (let y = sy0; y < sy0 + sh; y++) if (hash(y, 3, seed) < 0.75) spike(sx0 - 1, y, 2);
  for (let y = sy0 + sh; y < snowTop - 2; y++) if (hash(y, 4, seed) < 0.45) spike(xc - 10, y, 3);
}

// ---------- the snow surface between and around the stakes (inches) ----------
const PH = [1.7, 4.2, 0.6], SU = 8 / 36;                     // SU converts the original vector units to game pixels
function surfaceIn(x, Ls, Lt) {
  const a = xS + 55 * SU, b = xT - 55 * SU;
  let L;
  if (x <= a) L = Ls; else if (x >= b) L = Lt; else { const u = (x - a) / (b - a), e = u * u * (3 - 2 * u); L = Ls + (Lt - Ls) * e; }
  const m = Math.max(Ls, Lt);
  L += m * 0.045 * (Math.sin(x / SU * 0.013 + PH[0]) + 0.6 * Math.sin(x / SU * 0.031 + PH[1]) + 0.3 * Math.sin(x / SU * 0.077 + PH[2]));
  for (const [sx, s] of [[xS, Ls], [xT, Lt]]) {
    const d = x - sx;
    L -= Math.min(s * 0.12, 1.4) * Math.exp(-(((d + 34 * SU) / (28 * SU)) ** 2));   // shallow scour hollow on the windward side
    L += Math.min(s * 0.10, 2.0) * Math.exp(-(((d - 80 * SU) / (46 * SU)) ** 2));   // drift tail in the lee
  }
  // within a post's footprint the surface is exactly the stake's reading, easing into the drift outside it
  for (const [sx, s] of [[xS, Ls], [xT, Lt]]) { const w = clamp((Math.abs(x - sx - 1) - 12) / 8, 0, 1); L = s + (L - s) * w; }
  return Math.max(0, L);
}
let surfTop = new Int16Array(0);
function drawSnow(Ls, Lt) {
  if (surfTop.length !== IW) surfTop = new Int16Array(IW);
  for (let x = 0; x < IW; x++) {
    const L = surfaceIn(x, Ls, Lt), top = G - Math.round(L * PPI);
    surfTop[x] = top;
    if (L < 0.02) continue;
    const thin = L < 0.3 ? L / 0.3 : 1;                       // first dusting comes in as a dither
    for (let y = Math.max(0, top); y < IH; y++) {
      if (thin < 1 && bay(x, y) > thin) continue;
      const d = y - top;
      buf[y * IW + x] = d === 0 ? P.snow0 : d === 1 ? P.snow1 : d < 7 ? (bay(x, y) < (d - 1) / 6 ? P.snow2 : P.snow1) : (bay(x, y) < Math.min(1, (d - 7) / 28) ? P.snow3 : P.snow2);
    }
  }
  // blue shadows thrown east by a low southern sun
  if (Math.max(Ls, Lt) > 0.3) for (const xc of [xS, xT]) for (let x = xc + 12; x < xc + 28; x++) {
    if (x < 0 || x >= IW) continue;
    const f = 1 - (x - xc - 12) / 16;
    for (let y = surfTop[x]; y < surfTop[x] + 2; y++) if (bay(x, y) < 0.6 * f) px(x, y, P.snowS);
  }
}
function drawBoulders(m) {
  for (const b of boulders) {
    blit(b.list);
    const c = Math.min(Math.round(m * PPI * 0.6), 12);
    if (c < 1) continue;
    for (const [x, top] of b.tops) { const e = hash(x, 9, 5) > 0.7 ? 1 : 0; for (let k = 1; k <= c + e; k++) px(x, top - k + 1, k === 1 ? P.snow2 : k === c + e ? P.snow0 : P.snow1); }
  }
}
function drawTag(xc, L) {
  const s = L.toFixed(1) + '"', w = textW(s) + 4;
  let x = xc + 13; if (x + w > IW - 1) x = xc - 12 - w;
  const { sy0, sh } = signBox(xc), y = clamp(Math.min(surfTop[clamp(x, 0, IW - 1)] || G, G) - 11, sy0 + sh + 4, IH - 9);
  rect(x, y, w, 9, P.tag); rect(x, y + 9, w, 1, P.ink); text3(s, x + 2, y + 2, P.cream);
}
function drawGoal(xc, goal, L) {          // the projection marked on the post: the snow climbs to this line
  if (!SS.playing || goal - L < 0.05) return;
  const y = G - Math.round(goal * PPI), s = goal.toFixed(1) + '"', w = textW(s) + 4, x = xc - 13 - w;
  for (let k = -8; k <= 7; k++) { if ((k + 8) % 3 !== 2) px(xc + k, y, P.mustard); px(xc + k, y + 1, P.ink); }
  rect(x, y - 4, w, 9, P.mustard); rect(x, y + 5, w, 1, P.ink); text3(s, x + 2, y - 2, P.ink);
  for (let k = 0; k < 4; k++) rect(x + w + k, y - 3 + k, 1, 7 - 2 * k, P.mustard);   // arrow tip pointing at the line
}
function drawWind(Ls, Lt) {
  const a = SS.adj;
  if (!(a.loading > 0.01 && Lt > 0.05)) return;
  const x0 = xS + 26, x1 = xT - 26; if (x1 - x0 < 30) return;
  let yBase = G; for (let x = x0; x <= x1; x++) yBase = Math.min(yBase, G - Math.round(surfaceIn(x, SS.total, SS.tuckTotal) * PPI));   // above the day's final snow, clear of the goal tags
  const y0 = Math.max(signBox(xS).sy0 + 40, yBase - 22);
  for (let i = 0, n = x1 - x0; i <= n; i++) if (i % 4 < 2) px(x0 + i, Math.round(y0 - Math.sin(i / n * Math.PI) * 5), P.ink);
  for (let k = 1; k <= 3; k++) { px(x1 - k, y0 - k, P.ink); px(x1 - k, y0 + k, P.ink); }
  const s = 'WIND ×' + a.factor.toFixed(2), w = textW(s), xm = ((x0 + x1) >> 1) - (w >> 1);
  rect(xm - 2, y0 - 16, w + 4, 9, P.cream); rect(xm - 2, y0 - 7, w + 4, 1, P.ink); text3(s, xm, y0 - 14, P.ink);
}

// ---------- falling snow and spindrift ----------
const parts = [], drift = [];
function drawFlakes(dt, intensity, windMph, windDir, Ls, Lt) {
  const want = Math.round(intensity * (REDUCED ? 40 : 220));
  while (parts.length < want) parts.push({ x: Math.random() * IW, y: Math.random() * IH, s: 0.5 + Math.random(), big: Math.random() < 0.22, ph: Math.random() * 6.28 });
  if (parts.length > want) parts.length = want;
  const flow = -Math.sin(windDir * Math.PI / 180) * (windMph / 45);
  for (const p of parts) {
    p.y += (12 + p.s * 12) * dt; p.ph += dt * 2;
    p.x += (flow * 22 * p.s + Math.sin(p.ph) * 4) * dt;
    if (p.y > IH + 2) { p.y = -2; p.x = Math.random() * IW; }
    if (p.x > IW + 4) p.x -= IW + 8; else if (p.x < -4) p.x += IW + 8;
    const x = Math.round(p.x), y = Math.round(p.y);
    px(x, y, P.snow0); if (p.big) { px(x + 1, y, P.snow0); px(x, y + 1, P.snow1); px(x + 1, y + 1, P.snow1); }
  }
  const theta = windTheta(windMph), wantD = theta * Math.max(Ls, Lt) > 0.2 ? Math.round(theta * (REDUCED ? 12 : 50)) : 0;
  while (drift.length < wantD) drift.push({ x: Math.random() * IW, h: Math.random(), l: 3 + Math.floor(Math.random() * 5), s: 0.6 + Math.random() * 0.8 });
  if (drift.length > wantD) drift.length = wantD;
  for (const d of drift) {
    d.x += flow * windMph * 2.6 * d.s * dt;
    if (d.x > IW + 10) d.x = -10; else if (d.x < -10) d.x = IW + 10;
    const x = Math.round(d.x), y = (surfTop[clamp(x, 0, IW - 1)] || G) - 1 - Math.floor(d.h * 4), dir = flow >= 0 ? -1 : 1;
    for (let k = 0; k < d.l; k++) if (k % 3 !== 2) px(x + dir * k, y, k === 0 ? P.snow0 : P.rime1);
  }
}

// Most of the scene holds still, so it is kept in three layers that are only redrawn when something in them changes: the sky;
// the land (ridges, ground, stakes), clear above the skyline; and the land again with the day's snow on it. Each frame lays
// the snowy land over the sky and draws just what moves: stars, clouds, sun and moon, sparkles, flakes and the tags.
const layers = { sky: null, land: null, snow: null, skyKey: '', landKey: '', snowKey: '', solid: 0 };
function onLayer(layer, draw) { const screen = buf; buf = layer; draw(); buf = screen; }
const dither = v => Math.ceil(v * 16 - 0.5);                                   // how many of the 16 dither steps v is past: between steps the art is the same
function syncLayers(ov, sk, Ls, Lt) {
  const L = layers, skyKey = `${skyAt}|${dither(ov)}`, landKey = `${mx}|${dither(ov * 0.45)}|${ov > 0.1}|${STAKE_IN}`;
  if (L.skyKey !== skyKey) { L.skyKey = skyKey; onLayer(L.sky, () => drawSky(ov, sk)); }
  if (L.landKey !== landKey) {
    L.landKey = landKey; L.snowKey = ''; L.land.fill(0);
    onLayer(L.land, () => {
      drawRidges(ov); drawGround();
      drawStake(xS, STAKE_DEF.S); drawStake(xT, STAKE_DEF.T);
      for (const xc of [xS, xT]) { rect(xc - 14, G, 30, 2, P.paint1); rect(xc - 14, G + 2, 30, 1, P.ink); }   // the cleared snow boards
    });
  }
  const snowKey = `${Math.round(Ls * 50)}|${Math.round(Lt * 50)}|${SS.playing}`;     // while it piles up, every 0.02 in
  if (L.snowKey !== snowKey) {
    L.snowKey = snowKey; L.snow.set(L.land);
    onLayer(L.snow, () => {
      drawSnow(Ls, Lt);
      drawCap(xS, Ls, 3); drawCap(xT, Lt, 4);
      drawRime(xS, STAKE_DEF.S.rimeK * (0.55 + 0.45 * Math.min(1, Ls / 6)), 8, surfTop[clamp(xS - 10, 0, IW - 1)]);
      drawRime(xT, STAKE_DEF.T.rimeK * (0.5 + 0.5 * Math.min(1, Lt / 8)), 20, surfTop[clamp(xT - 10, 0, IW - 1)]);
      drawBoulders(Math.max(Ls, Lt));
    });
    L.solid = (Math.floor(L.snow.lastIndexOf(0) / IW) + 1) * IW;               // from this row down the land covers everything
  }
}
const SHADED = new Set([P.snow1, P.snow2, P.snow3]);
function renderScene(dt, Ls, Lt, snowingNow, rate, ov) {
  const f = SS.f, m = Math.max(Ls, Lt);
  if (tSec - skyAt > 20) { skyNow = skyState(new Date()); skyAt = tSec; }      // the sky moves slowly: check the clock every 20 s
  const sk = skyNow, { sky, snow } = layers;
  syncLayers(ov, sk, Ls, Lt);
  buf.set(sky.subarray(0, layers.solid));
  drawStars(ov, sk); drawClouds(ov, -Math.sin(f.windDir * Math.PI / 180) * f.windMph / 45, sk); drawSun(ov, sk); drawMoon(ov, sk);
  for (let i = 0; i < layers.solid; i++) if (snow[i]) buf[i] = snow[i];
  buf.set(snow.subarray(layers.solid), layers.solid);
  if (m > 0.3) for (let i = 0; i < 18; i++) {                                    // sparkles in the shaded snow
    const x = Math.floor(hash(i, 1, 77) * IW), y = surfTop[x] + 4 + Math.floor(hash(i, 2, 77) * 18);
    if (Math.sin(tSec * 2.4 + i * 1.7) > 0.86 && y < IH && SHADED.has(buf[y * IW + x])) { px(x, y, P.snow0); px(x - 1, y, P.rime1); px(x + 1, y, P.rime1); px(x, y - 1, P.rime1); px(x, y + 1, P.rime1); }
  }
  const intensity = snowingNow ? clamp(0.3 + rate / 1.2, 0.3, 1) : SS.total > 0 ? 0.1 : 0;
  drawFlakes(dt, intensity, f.windMph, f.windDir, Ls, Lt);
  drawWind(Ls, Lt); drawGoal(xS, SS.total, Ls); drawGoal(xT, SS.tuckTotal, Lt); drawTag(xS, Ls); drawTag(xT, Lt);                          // readouts sit on top of the falling snow
  ctx.putImageData(img, 0, 0);
}

// The stakes are as tall as the day needs: 48, 72 or 96 inches, with whole pixels per inch.
function setStakeScale() {
  const need = Math.max(SS.total, SS.tuckTotal);
  STAKE_IN = need <= 44 ? 48 : need <= 68 ? 72 : 96;
  PPI = clamp(Math.floor((G - 34) / STAKE_IN), 1, 6);
}
function layoutHero() {
  const r = stage.getBoundingClientRect();
  if (r.width < 10 || r.height < 10) return;
  const stacked = innerWidth <= 900, hudRight = stacked ? 0 : document.querySelector('.hud').getBoundingClientRect().right - r.left;
  const fit = [r.width, r.height, K, stacked, Math.ceil(hudRight)].join();
  if (fit === layoutHero.fit) return;                                       // nothing moved: leave the falling flakes alone
  layoutHero.fit = fit;
  KC = r.width / K < 170 ? 2 : K;                                           // narrow stage: smaller game pixels so both stakes fit
  stage.style.setProperty('--p', KC + 'px');                               // the CRT lines follow the canvas pixel
  IW = Math.ceil(r.width / KC); IH = Math.ceil(r.height / KC);
  canvas.width = IW; canvas.height = IH;
  canvas.style.width = IW * KC + 'px'; canvas.style.height = IH * KC + 'px';
  img = ctx.createImageData(IW, IH); buf = new Uint32Array(img.data.buffer);
  for (const k of ['sky', 'land', 'snow']) { layers[k] = new Uint32Array(IW * IH); layers[k + 'Key'] = ''; }
  G = Math.round(IH * 0.88);
  setStakeScale();
  // two stakes, never overlapping and never off the canvas; clear of the score bug when there is room
  const GAP = 66;
  skyX0 = 0;
  if (stacked) { xS = Math.round(IW * 0.3); xT = Math.round(IW * 0.7); }
  else {
    const hudX = Math.ceil(hudRight / KC);
    skyX0 = clamp(hudX + 4, 0, IW * 0.6);                                    // the sun and moon never pass behind the score cards
    xS = Math.round(Math.max(IW * 0.55, hudX + 34));
    xT = Math.round(Math.min(Math.max(xS + 92, IW * 0.8), IW - 36));
  }
  if (xT - xS < GAP) { const mid = (xS + xT) / 2; xS = Math.round(mid - GAP / 2); xT = xS + GAP; }
  if (xT > IW - 30) { xT = IW - 30; xS = xT - GAP; }
  if (xS < 30) { xS = 30; xT = Math.max(xT, xS + GAP); }
  buildGround();
  let sum = 0, cnt = 0;                                                     // the average far ridgeline under the open sky
  for (let x = Math.round(skyX0); x < IW; x += 2, cnt++) sum += ridgeTop(RIDGES[0], x);
  skyHorizon = cnt ? sum / cnt : IH * 0.45;
  parts.length = 0; drift.length = 0;
}

// ---------- pixel icons for the header and page labels ----------
const ICON_COL = { k: '#0b1a1f', a: '#2a9a94', y: '#f2b636', c: '#f6efdc', r: '#c8371b', m: '#4f8fbd', d: '#2c6593', w: '#ffffff', g: '#3a9a52', b: '#2c6593', K: '#0b1a1f', W: '#f6efdc', C: 'currentColor' };
const ICONS = {
  badge: ['..kkkkkkkkkkkk..', '.kaaaaaaaaaaaak.', 'kaayyaaaaaaaaaak', 'kayyyyaaaaacaaak', 'kaayyaaaaaaraaak', 'kaaaaaamaaacaaak', 'kaaaaammmaacaaak', 'kaaaammwmmarmaak',
    'kaammmmmmmmcmmak', 'kammmddmmmmcmmmk', 'kmmmddddmmmrmmmk', 'kmmddddddmmcddmk', 'kwwwwwwwwwwcwwwk', 'kwwwwwwwwwwwwwwk', '.kwwwwwwwwwwwwk.', '..kkkkkkkkkkkk..'],
  circle: ['..WWWW..', '.WggggW.', 'WggggggW', 'WggggggW', 'WggggggW', 'WggggggW', '.WggggW.', '..WWWW..'],
  square: ['WWWWWWWW', 'WbbbbbbW', 'WbbbbbbW', 'WbbbbbbW', 'WbbbbbbW', 'WbbbbbbW', 'WbbbbbbW', 'WWWWWWWW'],
  diamond: ['...WW...', '..WKKW..', '.WKKKKW.', 'WKKKKKKW', 'WKKKKKKW', '.WKKKKW.', '..WKKW..', '...WW...'],
  ddiamond: ['...WW......WW...', '..WKKW....WKKW..', '.WKKKKW..WKKKKW.', 'WKKKKKKWWKKKKKKW', 'WKKKKKKWWKKKKKKW', '.WKKKKW..WKKKKW.', '..WKKW....WKKW..', '...WW......WW...'],
  play: ['C...', 'CC..', 'CCC.', 'CCCC', 'CCC.', 'CC..', 'C...'],
  left: ['...C', '..CC', '.CCC', 'CCCC', '.CCC', '..CC', '...C'],
  plus: ['..C..', '..C..', 'CCCCC', '..C..', '..C..'],
  minus: ['.....', '.....', 'CCCCC', '.....', '.....'],
  close: ['C...C', '.C.C.', '..C..', '.C.C.', 'C...C'],
  down: ['CCCCC', '.CCC.', '..C..'],
  replay: ['C...C', 'C..CC', 'C.CCC', 'CCCCC', 'C.CCC', 'C..CC', 'C...C'],
  reset: ['...CCCCC...', '..C.....C..', '.C.......C.', '.C....CCCCC', '.......CCC.', '..C.....C..', '.CCC.......', 'CCCCC....C.', '.C.......C.', '..C.....C..', '...CCCCC...'],
  gem: ['...C...', '..CCC..', '.CCCCC.', 'CCCCCCC', '.CCCCC.', '..CCC..', '...C...'],
};
function pixelSVG(rows, s) {
  const w = rows[0].length, h = rows.length; let r = '';
  rows.forEach((row, y) => { for (let x = 0; x < w;) { const ch = row[x]; let e = x; while (e < w && row[e] === ch) e++; if (ch !== '.') r += `<rect x="${x}" y="${y}" width="${e - x}" height="1" fill="${ICON_COL[ch]}"/>`; x = e; } });
  return `<svg width="${w * s}" height="${h * s}" viewBox="0 0 ${w} ${h}" shape-rendering="crispEdges">${r}</svg>`;
}

// ---------- the booklet cover on the Docs page: the same stake, drawn small ----------
function drawManual() {
  const cv = $('manualArt'); if (!cv) return;
  const save = { IW, IH, G, PPI, img, buf, xS, xT, rocks, boulders, mx };
  IW = 96; IH = 104; G = 96; PPI = 1; mx = 0; xS = 48; xT = -999;
  cv.width = IW; cv.height = IH;
  const c2 = cv.getContext('2d'); img = c2.createImageData(IW, IH); buf = new Uint32Array(img.data.buffer);
  drawSky(0); drawRidges(0); rocks = []; boulders = [];
  for (let y = G + 1; y < IH; y++) for (let x = 0; x < IW; x++) buf[y * IW + x] = P.soil0;
  drawStake(xS, { ...STAKE_DEF.S, sign: ['SUMMIT', 'STAKE'] });
  for (let x = 0; x < IW; x++) { const top = G - 7 - Math.round(Math.sin(x * 0.2) * 1.5); for (let y = top; y < IH; y++) buf[y * IW + x] = y === top ? P.snow0 : (bay(x, y) < (y - top) / 20 ? P.snow2 : P.snow1); }
  drawCap(xS, 8, 3); drawRime(xS, 0.9, 8, G - 7);
  c2.putImageData(img, 0, 0);
  ({ IW, IH, G, PPI, img, buf, xS, xT, rocks, boulders, mx } = save);
}
drawManual();

// ---------- HUD: scoreboard, press start, scrubber, bench readouts ----------
const lastHud = {};
let overcast = 0;
const pad = v => { const s = v.toFixed(1); return s.length < 4 ? s.padStart(4, '0') : s; };

const setText = (id, v, html) => { if (lastHud[id] === v) return; lastHud[id] = v; html ? ($(id).innerHTML = v) : ($(id).textContent = v); };
// ---------- team-card portraits, drawn from the terrain: the whole massif, and Tuckerman's cirque alone ----------
const TUCK_BOWL = /*__TUCKBOWL__*/;       // elevations (m) across the bowl, south → north, 300 m east of the headwall
const thumbs = ['thumbS', 'thumbT'].map(id => { const c = $(id), x = c.getContext('2d'), im = x.createImageData(c.width, c.height); return { c, x, im, b: new Uint32Array(im.data.buffer), W: c.width, H: c.height }; });
function drawThumb(t, prof, lo, hi, frac, bowl) {
  const { W, H, b } = t, put = (x, y, c) => { if (x >= 0 && y >= 0 && x < W && y < H) b[y * W + x] = c; };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) b[y * W + x] = bay(x, y) < y / H * 1.4 ? P.sky4 : P.sky3;
  const tops = [], n = prof.length;
  for (let x = 0; x < W; x++) {
    const u = x / (W - 1) * (n - 1), i = Math.floor(u), f = u - i, e = prof[i] * (1 - f) + prof[Math.min(i + 1, n - 1)] * f;
    const top = Math.round(H - 2 - (e - lo) / (hi - lo) * (H - 6)); tops.push(top);
    for (let y = Math.max(0, top); y < H; y++) { const d = (y - top) / (H - top + 1); put(x, y, y === top ? P.farE : d < 0.35 ? (bay(x, y) < d / 0.35 ? P.far1 : P.far0) : (bay(x, y) < (d - 0.35) / 0.65 ? P.nea1 : P.mid0)); }
  }
  // a little stake marks where each readout comes from: 2 px wide, banded, outlined so it reads at any size
  const stake = (sx, base, h) => {
    for (let k = 0; k < h; k++) { const c = (k >> 1) % 2 ? P.red : P.paint0; put(sx, base - 1 - k, c); put(sx + 1, base - 1 - k, c); put(sx - 1, base - 1 - k, P.ink); put(sx + 2, base - 1 - k, P.ink); }
    put(sx, base - 1 - h, P.ink); put(sx + 1, base - 1 - h, P.ink);
  };
  const floorY = Math.max(...tops), floorX = tops.indexOf(floorY), peakY = Math.min(...tops), peakX = tops.indexOf(peakY);
  if (bowl) stake(floorX, floorY, 12);                                    // planted on the bowl floor; the snow buries its foot
  if (frac > 0) {
    if (bowl) {                                                            // snow fills the cirque from the floor up
      const rim = Math.min(...tops.slice(Math.floor(W * 0.2), Math.ceil(W * 0.8)));
      const fill = Math.round(floorY - frac * (floorY - rim) * 0.45);
      for (let x = 0; x < W; x++) for (let y = fill; y < tops[x]; y++) {
        if (Math.abs(x - floorX - 0.5) < 1 && y < floorY) continue;       // leave the buried stake showing through the fill line
        put(x, y, y === fill ? P.snow0 : bay(x, y) < (y - fill) / 6 ? P.snow2 : P.snow1);
      }
    }
    const t = Math.max(1, Math.round(frac * 2));                          // a fresh blanket on every slope
    for (let x = 0; x < W; x++) for (let k = 0; k < t; k++) put(x, tops[x] - 1 - k + t, k === 0 ? P.snow0 : P.snow1);
  }
  if (!bowl) stake(peakX, peakY, 8);                                     // on the summit itself
  t.x.putImageData(t.im, 0, 0);
}
let thumbKey = '';
function updateThumbs() {
  const key = SS.progress.toFixed(2) + SS.version;
  if (key === thumbKey) return; thumbKey = key;
  const p0 = SKYLINE.layers[0], i0 = Math.floor(p0.length * 0.2), i1 = Math.ceil(p0.length * 0.8);
  drawThumb(thumbs[0], p0.slice(i0, i1), 700, 2350, SS.progress, false);   // headroom above the peak for its stake
  drawThumb(thumbs[1], TUCK_BOWL, 1200, 1640, SS.progress, true);
}

function updateHero(dt) {
  const Ls = SS.cum(), Lt = SS.tuck();
  tSec += dt; mx = REDUCED ? 0 : Math.round(-mouseX * 10);               // ridges slide a few game pixels with the pointer
  const snowingNow = SS.playing, rate = RATE_IN_PER_MIN * 60 / 12;        // 10 in/min is a blizzard: render it as one
  overcast += ((snowingNow ? 0.75 : 0) - overcast) * Math.min(dt * 1.4, 1);
  if (page === 'home' && buf) { renderScene(dt, Ls, Lt, snowingNow, rate, overcast); updateThumbs(); }
  setText('scoreS', pad(SS.total)); setText('scoreT', pad(SS.tuckTotal));       // the day's projection, shown from the first frame
  const done = (SS.progress * 100).toFixed(1) + '%';
  if (lastHud.bars !== done) lastHud.bars = $('barS').style.width = $('barT').style.width = done;
  setText('tuckFactor', 'x' + SS.adj.factor.toFixed(2));
  setText('statusChip', SS.total <= 0 ? (SS.dayIndex ? 'NO SNOW' : 'NO SNOW TODAY') : 'FINAL'); $('statusChip').hidden = SS.playing;   // no tag while the snow is falling
  /*<BENCH>*/setText('bSoFar', Ls.toFixed(1)); setText('bStatus', SS.total <= 0 ? 'DRY' : SS.playing ? 'SNOWING' : 'FINAL');/*</BENCH>*/
}

// ---------- RPG dialog boxes: the page intro types itself out; a click finishes it. The words still to come are there but
// clear, so the box is full size from the start and nothing below it moves ----------
const dialogs = [...document.querySelectorAll('.dialog')].map(el => { const p = el.querySelector('p'); return { el, p, text: p.textContent, timer: 0 }; });
function typeDialogs() {
  for (const d of dialogs) {
    clearInterval(d.timer);
    if (d.el.closest('.page').hidden) continue;
    const finish = () => { clearInterval(d.timer); d.p.textContent = d.text; d.el.classList.add('done'); };
    if (REDUCED) { finish(); continue; }
    let n = 0; d.el.classList.remove('done');
    const typed = document.createTextNode(''), rest = mk('span', 'untyped'); rest.textContent = d.text; d.p.replaceChildren(typed, rest);
    d.timer = setInterval(() => { n += 2; if (n >= d.text.length) finish(); else { typed.data = d.text.slice(0, n); rest.textContent = d.text.slice(n); } }, 50);   // about 40 characters a second
    d.el.onclick = finish;
  }
}

function layoutAll() { if (page !== 'home') return; layoutHero(); updateHero(0); }
let layoutQueued = false;
function queueLayout() {                              // the window, the stage and the map can all report one resize: lay out once for it
  if (layoutQueued) return; layoutQueued = true;
  requestAnimationFrame(() => { layoutQueued = false; layoutAll(); layoutAvy(); });
}
addEventListener('resize', () => { /*<BENCH>*/if (!wide()) document.body.classList.remove('bench-open'); /*</BENCH>*/setPixelScale(); queueLayout(); });
new ResizeObserver(queueLayout).observe(stage);

/*__STAGE3__*/

// ---------------------------------------------------------------------
// wiring + the one clock
// ---------------------------------------------------------------------
SS.on(kind => { if (kind === 'forecast') { /*<BENCH>*/syncBench(); /*</BENCH>*/syncOutlook(); syncAvy(); if (buf) setStakeScale(); } });
/*<LINKED>*/syncModelLink();/*</LINKED>*/
setPixelScale();
SS._commit(false);
/*<LINKED>*/
// ---------------------------------------------------------------------
// DOCS: forecast vs. what fell. The server's snowfall accuracy record holds every date of the season with every
// prediction the model made for it and, once it posts, NOAA's report for the summit station: the label the network
// trained on, so the one thing a forecast is scored against. The server starts asking NOAA for a day 3 days after it.
// ---------------------------------------------------------------------
//The daily run fires at 00 UTC, which is the evening before in New Hampshire, so the window's first day
//can already be over in UTC terms and carry a negative lead. Those are labelled rather than shown as +-1
const leadLabel = n => n < 0 ? 'DAY AFTER' : n === 0 ? 'SAME DAY' : `${n} DAY${n > 1 ? 'S' : ''} AHEAD`;
const leadWords = n => n < 0 ? 'the day after' : n === 0 ? 'the same day' : `${n} day${n > 1 ? 's' : ''} ahead`;
const daysBetween = (a, b) => Math.round((Date.parse(a) - Date.parse(b)) / 864e5);   // two ISO dates, a minus b
const dayName = iso => fmtDate(iso, { weekday: 'short', month: 'short', day: 'numeric' }).toUpperCase();
const monDay = iso => fmtDate(iso, { month: 'short', day: 'numeric' }).toUpperCase();
const inch = v => `${(+v).toFixed(1)} IN`;
const signed = (v, dp = 1) => (v > 0.5 / 10 ** dp ? '+' : v < -0.5 / 10 ** dp ? '-' : '') + Math.abs(v).toFixed(dp);
const plus = (iso, n) => { const [y, m, d] = iso.split('-').map(Number); return new Date(Date.UTC(y, m - 1, d + n)).toISOString().slice(0, 10); };
// dates as ranges of consecutive days, so Nov 21-23 and Dec 13-15 read as two stretches rather than one
const span = list => { const runs = [];
  list.forEach(iso => { const r = runs[runs.length - 1]; if (r && plus(r[1], 1) === iso) r[1] = iso; else runs.push([iso, iso]); });
  return runs.map(([a, b]) => a === b ? monDay(a) : `${monDay(a)} - ${monDay(b)}`).join(', '); };
const localToday = () => SS.days[0].date;
function dayStatus(day) {
  if (day.noaaIn != null) return { k: 'scored', chip: `NOAA ${day.noaaIn.toFixed(1)} IN` };
  if (day.date < localToday()) return { k: 'wait', chip: 'WAITING' };
  return { k: 'ahead', chip: day.date === localToday() ? 'TODAY' : 'AHEAD' };
}
let recDays = [], recChosen = null;
const dd = { open: false, active: 0 };

function renderRecord() {
  const btn = $('recBtn'), list = $('recList'), rows = $('driftList'), note = $('driftNote'), target = $('recTarget');
  if (!btn) return;
  recDays = ((SS.model && SS.model.record) || []).filter(day => day.history && day.history.length).sort((a, b) => b.date.localeCompare(a.date));
  renderAccuracy(); renderSeason();
  if (!recDays.length) {                                  // a brand new server
    btn.disabled = true; btn.innerHTML = '<span class="o-day">NOTHING RECORDED YET</span>'; list.innerHTML = ''; rows.innerHTML = ''; target.innerHTML = '';
    $('recPrev').disabled = $('recNext').disabled = true;
    note.textContent = 'Fills in as the model runs. Each day gets one more forecast every evening, up to seven.';
    return;
  }
  btn.disabled = false;
  // keep the chosen day across a refresh, otherwise open on the newest day NOAA has reported, else the newest day that is over
  if (!recDays.some(day => day.date === recChosen)) recChosen = (recDays.find(day => day.noaaIn != null)
    || recDays.find(day => day.date < localToday()) || recDays[recDays.length - 1]).date;
  const runs = n => `${n} FORECAST${n > 1 ? 'S' : ''}`;
  list.innerHTML = recDays.map((day, i) => { const st = dayStatus(day);
    return `<li role="option" id="recOpt${i}" data-i="${i}" class="st-${st.k}" aria-selected="${day.date === recChosen}">`
      + `<span class="o-day">${dayName(day.date)}</span><span class="o-runs">${runs(day.history.length)}</span><span class="chip">${st.chip}</span></li>`; }).join('');
  const at = recDays.findIndex(entry => entry.date === recChosen), day = recDays[at], st = dayStatus(day);
  btn.className = `dd-btn st-${st.k}`;
  btn.innerHTML = `<span class="o-day">${dayName(day.date)}</span><span class="o-runs">${runs(day.history.length)}</span><span class="chip">${st.chip}</span><span class="caret" aria-hidden="true"></span>`;
  $('recPrev').disabled = at >= recDays.length - 1; $('recNext').disabled = at <= 0;   // the list runs newest first

  // the day being forecast, large and on its own, so it never reads as one of the days a forecast was made on
  const history = [...day.history].sort((a, b) => a.time.localeCompare(b.time)), missed = day.missed || [];
  target.className = `rec-target st-${st.k}`;
  target.innerHTML = `<span class="t-lbl">FORECASTS FOR</span><b class="t-day">${dayName(day.date)}</b><span class="chip">${st.chip}</span>`
    + `<i class="t-sub">${runs(history.length)}, MADE ${span([...new Set(history.map(run => run.issued))])}`
    + (missed.length ? `. ${missed.length} RUN DAY${missed.length > 1 ? 'S' : ''} LEFT NO FORECAST` : '') + '</i>';

  // every run in the order it was made, a row for each run day that left nothing, then what fell; one scale for all of it
  const truth = day.noaaMm != null ? day.noaaMm : null, over = day.date < localToday(), newest = history[history.length - 1];
  const widest = Math.max(0.1, ...history.map(run => run.total), day.noaaIn || 0);
  const bar = v => `<i class="bar"><b style="width:${Math.round(v / widest * 100)}%"></b></i>`;
  const miss = run => truth == null ? '' : (run.expectedMm - truth) / 25.4;
  const timeline = [...history.map(run => ({ key: run.time, run })), ...missed.map(iso => ({ key: `${iso}T00:00:00`, missed: iso }))]
    .sort((a, b) => a.key.localeCompare(b.key));
  let html = `<li class="head" aria-hidden="true"><span class="h-made">HOW FAR AHEAD<br>MADE (UTC)</span><span class="h-amt">PREDICTED SNOW</span>`
    + `<span class="pct" title="the network's confidence that any snow falls">SNOW<br>CHANCE</span><span class="err">${truth == null ? '' : 'MISS'}</span></li>`;
  html += timeline.map(({ run, missed: runDay }) => {
    if (runDay) {
      const lead = daysBetween(day.date, runDay);
      return `<li class="run missed" aria-label="No forecast recorded from ${dayName(runDay)}, ${leadWords(lead)}">`
        + `<span class="made"><b>${leadLabel(lead)}</b><i>NOTHING ON ${dayName(runDay)}</i></span><span class="wait">NO FORECAST RECORDED THAT DAY</span></li>`;
    }
    const m = miss(run), time = run.time.slice(11, 16);
    return `<li class="run${run === newest ? ' newest' : ''}" aria-label="Made ${dayName(run.issued)} at ${time} UTC, ${leadWords(run.leadDays)}: `
      + `${run.total.toFixed(1)} inches, ${run.chance} percent chance of snow${m === '' ? '' : `, off by ${signed(m)} inches${run.scored ? '' : ', not scored'}`}${run === newest ? ', the newest forecast' : ''}">`
      + `<span class="made"><b>${leadLabel(run.leadDays)}</b><i>MADE ${dayName(run.issued)} <span class="tm">${time}</span></i></span>${bar(run.total)}<span class="amt">${inch(run.total)}</span>`
      + `<span class="pct">${run.chance}%</span><span class="err${m === '' ? '' : !run.scored ? ' off' : m > 0.05 ? ' high' : m < -0.05 ? ' low' : ' hit'}">${m === '' ? '' : signed(m)}</span></li>`;
  }).join('');
  if (over || truth != null) {
    const lag = (SS.model.noaa && SS.model.noaa.lagDays) || 3, asked = plus(day.date, lag);
    html += '<li class="meas-head">WHAT FELL</li>' + (truth != null
      ? `<li class="meas noaa"><span class="made"><b>NOAA REPORT</b><i>SCORED AGAINST</i></span>${bar(day.noaaIn)}<span class="amt">${inch(day.noaaIn)}</span><span class="pct"></span><span class="err"></span></li>`
      : `<li class="meas none"><span class="made"><b>NOAA REPORT</b><i>PENDING</i></span><span class="wait">${asked > localToday() ? `ASKED FOR FROM ${monDay(asked)}` : 'NOT POSTED YET, ASKED FOR EVERY RUN'}</span></li>`);
  }
  rows.innerHTML = html;

  const first = history[0], moved = newest.total - first.total;
  const drift = history.length < 2 ? `It was forecast once, ${leadWords(first.leadDays)}.`
    : `It went from ${first.total.toFixed(1)} to ${newest.total.toFixed(1)} in (${first.chance}% to ${newest.chance}% chance) between ${leadWords(first.leadDays)} and ${leadWords(newest.leadDays)}. `
      + 'The red one is the newest, and the one the rest of the site uses.';
  if (truth != null) {
    // the runs the scores count: made before the day began, and only the first run of each day
    const forecasts = history.filter(run => run.scored);
    if (!forecasts.length) note.textContent = `NOAA measured ${day.noaaIn.toFixed(1)} in. All of these runs came after the day started, so none of them count.`;
    else {
      const last = forecasts[forecasts.length - 1], right = forecasts.filter(run => (run.chance >= 50) === (truth > 0)).length, m = miss(last);
      note.textContent = `NOAA measured ${day.noaaIn.toFixed(1)} in. The last forecast that counts (${leadWords(last.leadDays)}) said ${last.total.toFixed(1)} in, `
        + (Math.abs(m) <= 0.05 ? 'dead on. ' : `${Math.abs(m).toFixed(1)} in too ${m > 0 ? 'high' : 'low'}. `)
        + `${right} of ${forecasts.length} got snow vs. no snow right. Grey misses are late or second runs, which don't count.`;
    }
  } else if (over) {
    note.textContent = `Waiting on NOAA. Their number usually shows up about a week later. ${drift}`;
  } else note.textContent = `${drift} Nothing to check it against yet.`;
}
// step one day earlier or later without opening the list
function recStep(delta) {
  const i = recDays.findIndex(day => day.date === recChosen) + delta;
  if (i < 0 || i >= recDays.length) return;
  recChosen = recDays[i].date; ddOpen(false); renderRecord();
}
$('recPrev').onclick = () => recStep(1);
$('recNext').onclick = () => recStep(-1);
// the step buttons take the dropdown button's height, measured once the docs page is showing
new ResizeObserver(() => { const h = $('recBtn').offsetHeight; if (h) $('recDD').parentNode.style.setProperty('--dd-h', `${h}px`); }).observe($('recBtn'));

// the custom dropdown: a button and a listbox, driven by mouse, touch or keys (arrows, Home, End, Enter, Escape)
function ddOpen(open, refocus) {
  const btn = $('recBtn'), list = $('recList');
  if (open && (btn.disabled || !recDays.length)) return;
  dd.open = open; list.hidden = !open; btn.setAttribute('aria-expanded', String(open));
  if (open) { ddActive(Math.max(0, recDays.findIndex(day => day.date === recChosen)), true); list.focus({ preventScroll: true }); }
  else if (refocus) btn.focus({ preventScroll: true });
}
function ddActive(i, scroll) {
  const list = $('recList'), opts = list.children;
  if (!opts.length) return;
  dd.active = clamp(i, 0, opts.length - 1);
  [...opts].forEach((o, k) => o.classList.toggle('active', k === dd.active));
  list.setAttribute('aria-activedescendant', opts[dd.active].id);
  if (scroll) opts[dd.active].scrollIntoView({ block: 'nearest' });
}
function ddPick(i) { recChosen = recDays[i].date; ddOpen(false, true); renderRecord(); }
$('recBtn').onclick = () => ddOpen(!dd.open, true);
$('recBtn').onkeydown = e => { if (['ArrowDown', 'ArrowUp', 'Enter', ' '].includes(e.key)) { e.preventDefault(); ddOpen(true); } };
$('recList').onkeydown = e => {
  const step = { ArrowDown: 1, ArrowUp: -1, PageDown: 6, PageUp: -6, Home: -1e9, End: 1e9 }[e.key];
  if (step) ddActive(dd.active + step, true);
  else if (e.key === 'Enter' || e.key === ' ') ddPick(dd.active);
  else if (e.key === 'Escape') ddOpen(false, true);
  else { if (e.key === 'Tab') ddOpen(false); return; }
  e.preventDefault();
};
$('recList').onclick = e => { const o = e.target.closest('[role="option"]'); if (o) ddPick(+o.dataset.i); };
$('recList').onpointermove = e => { const o = e.target.closest('[role="option"]'); if (o && +o.dataset.i !== dd.active) ddActive(+o.dataset.i, false); };
document.addEventListener('pointerdown', e => { if (dd.open && !$('recDD').contains(e.target)) ddOpen(false); });

// how accurate it has been: every scored forecast, then the same numbers by lead time so the drop-off shows
function renderAccuracy() {
  const sc = SS.model && SS.model.scores, info = SS.model && SS.model.model, seen = SS.model && SS.model.noaa;
  const stats = $('accStats'), body = $('accRows'), note = $('accNote');
  const test = info && info.testMaeMm != null
    ? `On the ${info.testYears.join('-')} test set it was ${(info.testMaeMm / 25.4).toFixed(2)} in off a day, and right about snow vs. no snow ${Math.round(info.accuracy * 100)}% of the time.` : '';
  const tile = (k, v, d) => `<div><span>${k}</span><b>${v}</b><i>${d}</i></div>`;
  if (!sc || !sc.overall) {
    stats.innerHTML = tile('SCORED', '0', 'FORECASTS') + tile('MEAN MISS', '--', 'IN A DAY') + tile('BIAS', '--', 'IN A DAY') + tile('SNOW OR NOT', '--', 'CALLED RIGHT');
    body.innerHTML = ''; $('accTable').hidden = true;
    const firstDay = recDays.length ? recDays[recDays.length - 1].date : null;
    note.textContent = 'Nothing scored yet. NOAA runs about a week behind'
      + (seen && seen.through ? ` (they're through ${monDay(seen.through)})` : '')
      + (firstDay ? ` and the first forecast is for ${monDay(firstDay)}.` : '.') + (test ? ' ' + test : '');
    return;
  }
  const o = sc.overall;
  stats.innerHTML = tile('SCORED', o.n, `${o.days} DAY${o.days > 1 ? 'S' : ''}`) + tile('MEAN MISS', `${o.maeIn.toFixed(2)} IN`, `NO SNOW ${o.zeroMaeIn.toFixed(2)}`)
    + tile('BIAS', `${signed(o.biasIn, 2)} IN`, Math.abs(o.biasIn) < 0.005 ? 'EVEN' : o.biasIn > 0 ? 'TOO HIGH' : 'TOO LOW') + tile('SNOW OR NOT', `${Math.round(o.accuracy * 100)}%`, 'CALLED RIGHT');
  const worst = Math.max(0.01, ...sc.byLead.map(row => row.maeIn));
  $('accTable').hidden = false;
  body.innerHTML = sc.byLead.map(row => `<tr><th scope="row">${leadLabel(row.leadDays)}</th><td class="o-hide">${row.n}</td>`
    + `<td class="mb"><i class="bar"><b style="width:${Math.round(row.maeIn / worst * 100)}%"></b></i><span>${row.maeIn.toFixed(2)}</span></td>`
    + `<td>${signed(row.biasIn, 2)}</td><td>${Math.round(row.accuracy * 100)}%</td></tr>`).join('');
  note.textContent = `Checked against NOAA's daily snowfall at the summit (station ${seen ? seen.station : '?'}), the same record the model trained on. `
    + `NO SNOW is how far off you'd be saying zero every day. Late runs and second runs on a day don't count. ${test}`;
}

// the season so far, the same sum the map starts from: NOAA's report for every day it has posted, the newest forecast for the few days NOAA
// hasn't reached yet, and nothing for a day with neither (one NOAA never posted, or one from before this model was running)
function renderSeason() {
  const box = $('seasonBox'), s = SS.model && SS.model.season;
  if (!box) return;
  if (!s) { box.innerHTML = ''; return; }
  const days = n => `${n} day${n === 1 ? '' : 's'}`;
  box.innerHTML = `<div class="season-total"><b>${SS.startSnowpack.toFixed(1)} IN</b><span>${monDay(s.start)} - ${monDay(plus(localToday(), -1))}</span></div>`
    + `<ul class="season-rows">`
    + `<li class="m"><b>${inch(s.noaaIn)}</b><span>NOAA${s.noaaThrough ? ` TO ${monDay(s.noaaThrough)}` : ''}</span><i>${days(s.noaaDays)} measured</i></li>`
    + `<li class="p"><b>${inch(s.modelIn)}</b><span>FORECAST${s.modelDates.length ? ` ${span(s.modelDates)}` : ''}</span><i>${s.modelDates.length
        ? `${days(s.modelDates.length)} NOAA hasn't posted yet. Using the latest forecast until they do` : 'NOAA is all caught up'}</i></li>`
    + (s.missingDates.length ? `<li class="x"><b>${inch(0)}</b><span>NO DATA ${span(s.missingDates)}</span><i>${days(s.missingDates.length)} with nothing from NOAA or the model. Counted as zero</i></li>` : '')
    + `</ul>`;
}
function renderDocsRecord() { try { renderRecord(); } catch (e) { console.error('docs record', e); } }
SS.on(kind => { if (kind === 'model') renderDocsRecord(); });
renderDocsRecord();
/*</LINKED>*/

// ---------- Easter egg: the Konami code (or five quick taps on the logo) blows a short squall across the screen ----------
const KONAMI = ['ArrowUp', 'ArrowUp', 'ArrowDown', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ArrowLeft', 'ArrowRight', 'b', 'a'];
let konamiAt = 0, logoTaps = [];
addEventListener('keydown', e => {
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  konamiAt = key === KONAMI[konamiAt] ? konamiAt + 1 : key === KONAMI[0] ? 1 : 0;
  if (konamiAt === KONAMI.length) { konamiAt = 0; squall(); }
});
document.querySelector('.brand').addEventListener('click', () => {
  const now = Date.now(); logoTaps = logoTaps.filter(t => now - t < 2000).concat(now);
  if (logoTaps.length >= 5) { logoTaps = []; squall(); }
});
function squall() {
  if (squall.on) return; squall.on = true;
  const toast = document.createElement('div'); toast.className = 'toast'; toast.setAttribute('role', 'status');
  toast.textContent = '30 FREE INCHES. NOT IN THE FORECAST.'; document.body.appendChild(toast);
  const done = () => { toast.remove(); cv && cv.remove(); squall.on = false; };
  if (REDUCED) { setTimeout(done, 3500); return; }
  var cv = document.createElement('canvas'); cv.id = 'squall'; cv.setAttribute('aria-hidden', 'true'); document.body.appendChild(cv);
  const w = cv.width = Math.ceil(innerWidth / K), h = cv.height = Math.ceil(innerHeight / K), c = cv.getContext('2d');
  const flakes = Array.from({ length: Math.round(w * h / 90) }, () => ({ x: Math.random() * w * 1.3 - w * 0.3, y: Math.random() * -h, v: 1 + Math.random() * 2.5, s: Math.random() < 0.2 ? 2 : 1 }));
  const FRAMES = 60;                                      // 12 frames a second for 5 seconds: choppy on purpose
  let f = 0;
  const tick = () => {
    c.clearRect(0, 0, w, h);
    const keep = f < FRAMES - 12 ? 1 : (FRAMES - f) / 12;  // the last second thins out
    flakes.forEach((p, i) => {
      p.y += p.v; p.x += p.v * 0.6;                         // blowing in from the west-northwest, like most storms up there
      if (p.y > h) { p.y = -2; p.x = Math.random() * w * 1.3 - w * 0.3; }
      if (i / flakes.length < keep) { c.fillStyle = p.s > 1 ? '#ffffff' : '#f6efdc'; c.fillRect(Math.round(p.x), Math.round(p.y), p.s, p.s); }
    });
    if (++f < FRAMES) setTimeout(tick, 83); else done();
  };
  tick();
}

if (REDUCED) SS.showFull(); else SS.replay();          // the snow starts falling as the page opens
/*<BENCH>*/setBench(wide());/*</BENCH>*/
route();
// One clock runs every page, at 30 frames a second whatever the screen's own rate, and only while something is moving: Docs is
// still, so it stops there until the next page. Turning the mountain by hand is the one thing drawn at the screen's full rate.
const FRAME_MS = 1000 / 30;
function tick(now) {
  if (page === 'docs' && !SS.playing) { clock.running = false; return; }
  requestAnimationFrame(tick);
  const full = page === 'mountain' && SS.mountain && SS.mountain.moving();
  if (!full && now - clock.drawn < FRAME_MS - 3) return;
  const dt = Math.min((now - clock.last) / 1000, 0.1); clock.last = clock.drawn = now;
  SS.step(dt);
  updateHero(dt);
  if (page === 'slabs') updateAvy(dt);
  if (page === 'mountain' && SS.mountain) SS.mountain.frame(dt);
}
wake();

// A page can be left open for days, so it looks up once a minute and whenever someone comes back to it: has midnight passed, and
// does the server have news? It asks the server every 15 minutes, sooner on coming back or once the next run is due.
function checkIn(maxAge) {
  if (document.hidden) return;
  SS.rollDay();
  /*<LINKED>*/
  syncModelLink();
  const due = nextRun && Date.now() > Date.parse(nextRun) + 60e3;
  if (SERVED && (due || Date.now() - checkedAt > maxAge)) refreshModel();
  /*</LINKED>*/
}
/*<LINKED>*/const CHECK_MS = 15 * 60e3;/*</LINKED>*//*<BENCH>*/const CHECK_MS = 0;/*</BENCH>*/
setInterval(() => checkIn(CHECK_MS), 60e3);
document.addEventListener('visibilitychange', () => checkIn(60e3));
addEventListener('pageshow', () => checkIn(60e3));            // also fires as the page first opens
})();
