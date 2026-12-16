
// =====================================================================
// SLABS · Stage 3, black diamond: the Tuckerman wind and storm slab projection.
// The 14 colour tiles, the day's report, the slope-by-slope map, the four ski routes and the chart all read the same
// numbers: slabOutlook() above for the weather, the DEM for every slope's aspect and steepness.
// =====================================================================
Object.assign(ICON_COL, { i: '#d2ebf4', s: '#86bcd9', l: '#7fb6d6' });
Object.assign(ICONS, {
  warn: ['....k....', '...kyk...', '...kyk...', '..kykyk..', '..kykyk..', '.kyykyyk.', '.kyyyyyk.', 'kyyykyyyk', 'kkkkkkkkk'],   // the warning panel's sign
  // the caution sign for high-risk days: a finer 13 × 11 drawing
  caution: ['......k......', '.....kyk.....', '.....kyk.....', '....kykyk....', '....kykyk....', '...kyykyyk...', '...kyykyyk...',
    '..kyyyyyyyk..', '..kyyykyyyk..', '.kyyyyyyyyyk.', 'kkkkkkkkkkkkk'],
  // the two problems, drawn for an ink tile: snow falling onto a slab; wind streaming over a ridge into a lee pillow
  pStorm: ['...wwww......', '..wiiiiwww...', '.wiiiiiiiiw..', 'wiiiiiiiiiiw.', '.wwwwwwwwww..', '.............', '..w...w...w..',
    '....w...w...w', '..w...w...w..', 'wwwwwwwwwwwww', 'mmmmmmmmmmmmm'],
  pWind: ['iiiii........', '.....ii......', 'iiiiii.i.....', '.......i.....', '.iiii........', '.....mw......', '....mmwww....',
    '...mmmwwwww..', '..mmmmmwwwwww', '.mmmmmmmwwwww', 'mmmmmmmmmmmmm'],
});
Object.assign(FONT, { '+': '000010111010000', '%': '101001010100101', '°': '010101010000000', "'": '010010000000000' });
const f1 = v => v.toFixed(1);
const DIR_WORD = { N: 'north', NNE: 'north-northeast', NE: 'northeast', ENE: 'east-northeast', E: 'east', ESE: 'east-southeast', SE: 'southeast', SSE: 'south-southeast',
  S: 'south', SSW: 'south-southwest', SW: 'southwest', WSW: 'west-southwest', W: 'west', WNW: 'west-northwest', NW: 'northwest', NNW: 'north-northwest' };
const SIZE_WORD = D => D <= 1.5 ? 'SMALL' : D < 3 ? 'LARGE' : 'VERY LARGE';
const mixHex = (a, b, t) => '#' + [0, 2, 4].map(i => Math.round(parseInt(a.slice(1 + i, 3 + i), 16) * (1 - t) + parseInt(b.slice(1 + i, 3 + i), 16) * t).toString(16).padStart(2, '0')).join('');
const LV32 = DANGER.map(l => l && [C32(l.c), C32(mixHex(l.c, '#0b1a1f', 0.26)), C32(mixHex(l.c, '#ffffff', 0.28))]);   // base, shaded, lit
const longDate = iso => fmtDate(iso, { weekday: 'long', month: 'long', day: 'numeric' }).toUpperCase();
const STORM_HEX = '#b9a8e6', WIND_HEX = '#86bcd9';

// ---------- the ravine: every steep DEM cell inside the cirque, with its aspect and slope ----------
let RAVINE = RAVINE_FALLBACK, ravineFromDEM = false;
// the cirque: below the Alpine Garden rim, east of the headwall's top, and north of Boott Spur's crest (traced on the DEM)
const CREST = [[-71.306, 44.2565], [-71.302, 44.2565], [-71.298, 44.2550], [-71.294, 44.2530], [-71.290, 44.2535], [-71.286, 44.2535], [-71.282, 44.2545], [-71.278, 44.2550]];
function crestLat(lon) {
  if (lon <= CREST[0][0]) return CREST[0][1];
  for (let k = 1; k < CREST.length; k++) if (lon <= CREST[k][0]) { const [x0, y0] = CREST[k - 1], [x1, y1] = CREST[k]; return y0 + (y1 - y0) * (lon - x0) / (x1 - x0); }
  return CREST[CREST.length - 1][1];
}
const inRavine = (lat, lon, e) => lon > -71.3045 && lon < -71.2795 && lat < 44.2672 && lat > crestLat(lon) && e > 1150;
function buildRavine() {
  const D = demData(); if (!D) return false;
  const n = D.n, m = D.ext * 1000 / (n - 1), H = (r, c) => D.h[r * n + c], cells = [];
  for (let r = 1; r < n - 1; r++) {
    const lat = D.lat0 - ((r / (n - 1)) * D.ext - D.ext / 2) / 111.2; if (lat <= 44.2525 || lat >= 44.2672) continue;
    for (let c = 1; c < n - 1; c++) {
      const lon = D.lon0 + ((c / (n - 1)) * D.ext - D.ext / 2) / D.kmLon; if (!inRavine(lat, lon, H(r, c))) continue;
      const gx = (H(r, c + 1) - H(r, c - 1)) / (2 * m), gy = (H(r + 1, c) - H(r - 1, c)) / (2 * m), slope = Math.atan(Math.hypot(gx, gy)) * 180 / Math.PI;
      if (slope >= AVY.SLOPE_MIN) cells.push({ aspect: (Math.atan2(-gx, gy) * 180 / Math.PI + 360) % 360, slope });
    }
  }
  if (cells.length) { RAVINE = cells; ravineFromDEM = true; }
  return ravineFromDEM;
}

// ---------- the outlook: weather per day, then slab on every aspect, the ravine's worst slope and the four routes ----------
let AV = [];
const avyExtras = [];                          // panels that plug in here: { layout(S), sync(), draw() } (see wip/slabs-chart.js)
const better = (a, b) => !a || b.level > a.level || (b.level === a.level && b.L > a.L);
function assess() {
  const out = slabOutlook(SS.days, SS.startSnowpack);
  return out.map((o, i) => {
    const byAsp = Array.from({ length: 360 }, (_, a) => slabOn(out, a, i));        // wind slab on a slope of each whole-degree aspect
    let peak = { load: 0, today: 0, aspect: 0 }, windR = null, stormR = null;        // the day's risk is its worst slope in the ravine
    const kinds = new Map();                                                         // whole-degree aspect × steepness band → its rating
    for (const c of RAVINE) {
      const a = Math.round(c.aspect) % 360, s = byAsp[a], r = rateSlope(o, s, c.slope);
      kinds.set(a * 3 + bandOf(c.slope), r);
      if (s.load > peak.load) peak = { ...s, aspect: c.aspect };
      if (better(windR, r.wind)) windR = r.wind;
      if (better(stormR, r.storm)) stormR = r.storm;
    }
    // the day's slab index: the highest on any slope at the day's worst level (only those can top it)
    let windIdx = 0, stormIdx = 0;
    for (const [key, r] of kinds) {
      const sl = BAND_SLOPE[key % 3];
      if (r.wind.level === windR.level) windIdx = Math.max(windIdx, slabIndex(byAsp[Math.floor(key / 3)], AVY.CRIT_IN, sl, o.pack));
      if (r.storm.level === stormR.level) stormIdx = Math.max(stormIdx, slabIndex({ load: o.storm, today: o.soft }, o.critS, sl, o.pack));
    }
    const routes = AVY_ROUTES.map(R => { const s = slabOn(out, R.aspect, i); return { ...R, s, r: rateSlope(o, s, R.slope), x: indexSlope(o, s, R.slope), lee: leeOf(R.aspect, o.d.windDir) }; });
    return { ...o, byAsp, level: Math.max(windR.level, stormR.level), index: Math.max(windIdx, stormIdx), windIdx, stormIdx, windR, stormR, peak, routes };   // o.storm stays the storm slab's inches
  }).map((o, i, a) => ({ ...o, trend: i ? o.level - a[i - 1].level : 0, itrend: i ? o.index - a[i - 1].index : 0 }));
}

// ---------- a pixel canvas: game pixels in a buffer, scaled up by CSS ----------
function pixCanvas(cv) {
  return {
    cv, ctx: cv.getContext('2d'), W: 0, H: 0, S: 3, img: null, buf: null,
    size(W, H, S) {
      if (W === this.W && H === this.H && S === this.S) return false;
      Object.assign(this, { W, H, S }); cv.width = W; cv.height = H; cv.style.width = W * S + 'px'; cv.style.height = H * S + 'px';
      this.img = this.ctx.createImageData(W, H); this.buf = new Uint32Array(this.img.data.buffer); return true;
    },
    px(x, y, c) { x |= 0; y |= 0; if (x >= 0 && y >= 0 && x < this.W && y < this.H) this.buf[y * this.W + x] = c; },
    rect(x, y, w, h, c) { for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) this.px(x + i, y + j, c); },
    text(s, x, y, c) { for (const ch of String(s).toUpperCase()) { const g = FONT[ch] || FONT[' '], w = g.length / 5; for (let i = 0; i < g.length; i++) if (g[i] === '1') this.px(x + i % w, y + (i / w | 0), c); x += w + 1; } },
    tag(s, cx, y, fg = P.cream, bg = P.ink) { const w = textW(s) + 4, x = clamp(Math.round(cx - w / 2), 1, this.W - w - 1); y = clamp(Math.round(y), 1, this.H - 10); this.rect(x, y, w, 9, bg); this.text(s, x + 2, y + 2, fg); return [x, y, w]; },
    line(x0, y0, x1, y1, c) {
      x0 = Math.round(x0); y0 = Math.round(y0); x1 = Math.round(x1); y1 = Math.round(y1);
      const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1; let e = dx + dy;
      for (;;) { this.px(x0, y0, c); if (x0 === x1 && y0 === y1) break; const e2 = 2 * e; if (e2 >= dy) { e += dy; x0 += sx; } if (e2 <= dx) { e += dx; y0 += sy; } }
    },
    arrow(cx, cy, toDeg, r, c) {                 // points where the wind is going
      const a = toDeg * Math.PI / 180, ux = Math.sin(a), uy = -Math.cos(a), vx = -uy, vy = ux, hx = cx + ux * r, hy = cy + uy * r;
      this.line(cx - ux * r, cy - uy * r, hx, hy, c);
      this.line(hx, hy, hx - ux * 2 + vx * 2, hy - uy * 2 + vy * 2, c); this.line(hx, hy, hx - ux * 2 - vx * 2, hy - uy * 2 - vy * 2, c);
    },
    sprite(rows, x0, y0, pal) { rows.forEach((row, y) => { for (let x = 0; x < row.length; x++) if (row[x] !== '.') this.px(x0 + x, y0 + y, pal[row[x]]); }); },
    flush() { this.ctx.putImageData(this.img, 0, 0); },
  };
}
const pixScale = () => innerWidth < 700 ? Math.max(2, K - 1) : K;

// ---------- the 14 tiles: colour alone, and the caution sign on high-risk days ----------
const avTiles = dayCells($('aDays'), 'adt', () => '<span class="dw"></span><b><span class="cau" aria-hidden="true"></span></b>', 7);

function syncAvy() {
  AV = assess();
  const i0 = SS.dayIndex, o = AV[i0], cau = pixelSVG(ICONS.caution, Math.max(2, K - 1));    // about two thirds of the tile's colour block
  document.querySelector('.cau-key .ico').innerHTML = cau;
  AV.forEach((a, i) => {
    const t = avTiles[i], L = DANGER[a.level], hot = a.level >= 4;
    t.style.setProperty('--c', L.c);
    t.setAttribute('aria-pressed', String(i === i0)); t.classList.toggle('today', i === 0); t.classList.toggle('hot', hot);
    t.querySelector('.dw').innerHTML = `<i>${shortDate(a.d.date).split(' ')[0]} </i>${+a.d.date.slice(8)}`;
    t.querySelector('.cau').innerHTML = hot ? cau : '';
    t.title = `${shortDate(a.d.date)}: slab index ${a.index}, ${L.n.toLowerCase()}`;
    t.setAttribute('aria-label', `${shortDate(a.d.date)}: slab index ${a.index} of 100, level ${a.level} of 5, ${L.n.toLowerCase()}${hot ? ', high risk' : ''}`);
  });
  renderBrief(o);
  renderRoutes(o);
  avMap.key = ''; avyExtras.forEach(x => x.sync());
  $('avyMap').setAttribute('aria-label', `Map of Tuckerman Ravine, every slope over 30 degrees coloured by projected slab risk for ${shortDate(o.d.date)}. ` +
    o.routes.map((R, k) => `Route ${k + 1}, ${R.name.toLowerCase()}: slab index ${R.x.index}, ${DANGER[R.r.level].n.toLowerCase()}`).join('; ') + '.');
}

// ---------- the day's report: the level in words and numbers, why, and the two slabs ----------
const pips = (n, of) => `<span class="pips" aria-hidden="true">${Array.from({ length: of }, (_, k) => `<i${k < n ? ' class="on"' : ''}></i>`).join('')}</span>`;
function renderBrief(o) {
  const d = o.d, L = DANGER[o.level], dir = compass(d.windDir), th = Math.round(o.adj.theta * 100), facing = compass(o.peak.aspect);
  $('aDate').textContent = longDate(d.date);
  $('aConf').innerHTML = `CONFIDENCE ${pips(o.conf, 3)} <b>${['', 'LOW', 'MEDIUM', 'HIGH'][o.conf]}</b>`;
  $('aLevel').style.setProperty('--c', L.c); $('aLevel').style.setProperty('--i', L.ink);
  $('aNum').textContent = o.index; $('aIdx').textContent = `SLAB INDEX · ${o.index} OF 100`; $('aName').textContent = `LEVEL ${o.level} OF 5 · ${L.n}`;
  const seg = Math.min(4, Math.floor(o.index / 20));
  $('aMark').style.setProperty('--seg', seg); $('aMark').style.setProperty('--f', (o.index - 20 * seg) / 20);
  const prev = o.i ? AV[o.i - 1] : null, pts = n => `${n} point${n === 1 ? '' : 's'}`;
  $('aTrend').textContent = !prev ? 'First day of the outlook' : (o.itrend > 0 ? `Up ${pts(o.itrend)} from the day before` : o.itrend < 0 ? `Down ${pts(-o.itrend)} from the day before` : 'Same as the day before')
    + (o.trend ? ` (level ${prev.level} to ${o.level})` : '');
  $('aSay').textContent = L.say.replace(/^Wind slab avalanches/, 'Slab avalanches').replace(/wind slabs on lee slopes/, 'slabs on steep slopes').replace(/Natural wind slab/, 'Natural slab').replace(/fresh drifts/, 'fresh slabs');
  // one sentence for the problem that sets the level
  const windActive = o.peak.today >= AVY.ACTIVE * AVY.CRIT_IN, stormLeads = o.stormR.level > o.windR.level || (o.stormR.level === o.windR.level && o.stormR.L > o.windR.L);
  $('aHead').innerHTML = o.pack < AVY.MIN_PACK_IN ? `<b>Too little snow to slide.</b> The bowl holds ${f1(o.pack)} in.`
    : stormLeads && o.stormR.L ? `<b>Storm slab leads.</b> ${f1(d.total)} in of new snow with a ${d.windMph} mph wind leaves ${f1(o.storm)} in of soft slab on every steep slope, against ${+o.critS.toFixed(1)} in that turns critical${d.hiF < AVY.COLD_F ? ' in this cold' : ''}.`
    : windActive ? `<b>Wind slab leads.</b> A ${d.windMph} mph ${DIR_WORD[dir]} wind moves ${th}% of the new snow onto ${facing}-facing slopes, where up to ${f1(o.peak.load)} in of slab now sits, against ${AVY.CRIT_IN} in that turns critical.`
    : o.peak.load >= 0.3 * AVY.CRIT_IN ? `<b>Wind slab leads.</b> No new loading today: up to ${f1(o.peak.load)} in of slab from the last few days is still settling on ${facing}-facing slopes (${AVY.CRIT_IN} in is critical).`
    : `<b>Little slab anywhere.</b> ${d.total ? `${f1(d.total)} in of new snow` : 'No new snow'}, ${d.windMph <= 15 ? `and a ${d.windMph} mph wind too light to move it` : `and little loose snow for a ${d.windMph} mph wind to move`}.`;
  // the two slabs, worse first
  const routesAt = (k, rr) => o.routes.filter(R => R.r[k].level === rr.level && rr.level > 1).map(R => R.name);
  const rows = [
    { k: 'wind', ico: 'pWind', name: 'WIND SLAB', r: o.windR, x: o.windIdx, where: o.peak.load > 0.05 ? `Worst on ${facing}-facing slopes${routesAt('wind', o.windR).length ? ': ' + routesAt('wind', o.windR).join(', ') : ''}` : 'No wind-loaded slopes',
      load: `${f1(o.peak.load)} in of slab, ${AVY.CRIT_IN} in is critical`, note: windActive ? `Loading now: ${d.windMph} mph from the ${dir} moves ${th}% of the new snow` : d.windMph <= 15 ? `Wind ${d.windMph} mph: too light to move snow` : 'Not loading today' },
    { k: 'storm', ico: 'pStorm', name: 'STORM SLAB', r: o.stormR, x: o.stormIdx, where: o.storm > 0.05 ? 'Every slope over 30°' : 'No new soft slab',
      load: `${f1(o.storm)} in of slab, ${+o.critS.toFixed(1)} in is critical${d.hiF < AVY.COLD_F ? ' in this cold' : ''}`, note: o.soft > 0.05 ? `${f1(o.soft)} in of today's snow stays where it falls` : 'No new snow left in place today' },
  ].sort((a, b) => b.x - a.x || b.r.L - a.r.L);
  $('aProbs').innerHTML = rows.map(p => { const Lp = DANGER[p.r.level]; return `<li style="--c:${Lp.c};--i:${Lp.ink}">
    <span class="pic" aria-hidden="true">${pixelSVG(ICONS[p.ico], K)}</span>
    <div class="pt"><div class="ph"><b>${p.name}</b><span class="lvchip"><em>${p.x}</em> · LEVEL ${p.r.level} · ${Lp.n}</span></div>
      <span class="where">${p.where}</span><span class="load">${p.load}</span>
      <span class="meta">${p.r.L ? `Likelihood ${pips(p.r.L, 5)} ${LIKELY[p.r.L].toLowerCase()} · size D${p.r.D}, ${SIZE_WORD(p.r.D).toLowerCase()}` : 'Likelihood: none'}</span>
      <span class="note">${p.note}</span></div></li>`; }).join('');
}

// ---------- the four ski routes under the map ----------
function renderRoutes(o) {
  $('aRoutes').innerHTML = o.routes.map((R, k) => {
    const L = DANGER[R.r.level], worse = R.r.storm.level > R.r.wind.level || (R.r.storm.level === R.r.wind.level && R.r.storm.L > R.r.wind.L) ? R.r.storm : R.r.wind;
    return `<li style="--c:${L.c};--i:${L.ink}">
      <div class="rh"><span class="rn">${k + 1}</span><b>${R.name}</b><span class="rl"><em>${R.x.index}</em> · LEVEL ${R.r.level} · ${L.n}</span></div>
      <div class="rb"><span class="rs">Faces ${compass(R.aspect)} ${R.aspect}° · ${R.slope}° average, ${R.steep}° max</span><span class="rs">${R.ft[0].toLocaleString('en-US')} to ${R.ft[1].toLocaleString('en-US')} ft</span>
        <span class="rw"><i style="background:${WIND_HEX}"></i>Wind slab ${f1(R.s.load)} in${o.d.windMph > 15 ? (R.lee < 0.1 ? ' · not in the lee today' : ` · ${Math.round(R.lee * 100)}% lee today`) : ''}</span>
        <span class="rw"><i style="background:${STORM_HEX}"></i>Storm slab ${f1(o.storm)} in</span>
        ${worse.L ? `<span class="rm">${pips(worse.L, 5)} ${LIKELY[worse.L].toLowerCase()} · D${worse.D}</span>` : ''}</div></li>`;
  }).join('');
}

// ---------- the map: every slope over 30° in the ravine coloured by its own projected risk, the routes, blowing snow ----------
const AMAP = { w: -71.315, e: -71.278, s: 44.2530, n: 44.2674 };
const AMAP_ASPECT = ((AMAP.e - AMAP.w) * 111.2 * Math.cos(44.26 * Math.PI / 180)) / ((AMAP.n - AMAP.s) * 111.2);
const AMAP_LABELS = [['ALPINE GARDEN', 44.2668, -71.2895, 3], ['BIGELOW LAWN', 44.2590, -71.3112, -4], ['BOOTT SPUR', 44.2552, -71.2995, -4], ['HERMIT LAKE', 44.2610, -71.2855, 5]];
const TER = ['#0f2a30', '#16394a', '#1f4d5c', '#2b6170', '#3b7684'].map(C32);       // bare alpine, night-mode hillshade
const TERS = ['#2b4753', '#3a5b68', '#4d717e', '#628794', '#7d9fab'].map(C32);      // snow-covered alpine, kept dark so the colours read
const TERF = ['#0b1d16', '#10291d', '#173825', '#20492f', '#2b5a3a'].map(C32);      // forest
const STEEP = C32('#8aa3ad');                                                       // steep, but outside the ravine: not rated
const avMap = Object.assign(pixCanvas($('avyMap')), { geo: null, base: null, key: '', flakes: [] });
$('aKey').innerHTML = DANGER.slice(1).map((L, k) => `<span><i style="background:${L.c}"></i>${k + 1} ${L.n}</span>`).join('') +
  '<span class="note">Dotted 30-34° · solid 35-49° · dark 50°+</span><span><i class="nr"></i>Steep, outside the ravine: not rated</span><span><i class="bs"></i>Blowing snow</span>';

let DEMH = null;
function demData() {                 // the inlined DEM loads after this script, so it is decoded on first use
  if (DEMH) return DEMH;
  const D = window.MTW_DEM; if (!D) return null;
  const bin = atob(D.data), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const u16 = new Uint16Array(u8.buffer), h = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) h[i] = u16[i] * D.scale;
  return (DEMH = { n: D.size, ext: D.extentMeters / 1000, h, lat0: D.center[0], lon0: D.center[1], kmLon: 111.2 * Math.cos(D.center[0] * Math.PI / 180) });
}
function demAt(D, lat, lon) {         // bilinear, metres
  const n = D.n, c = ((lon - D.lon0) * D.kmLon + D.ext / 2) / D.ext * (n - 1), r = (-(lat - D.lat0) * 111.2 + D.ext / 2) / D.ext * (n - 1);
  const x0 = clamp(Math.floor(c), 0, n - 2), y0 = clamp(Math.floor(r), 0, n - 2), tx = clamp(c - x0, 0, 1), ty = clamp(r - y0, 0, 1), h = D.h;
  const a = h[y0 * n + x0], b = h[y0 * n + x0 + 1], cc = h[(y0 + 1) * n + x0], d = h[(y0 + 1) * n + x0 + 1];
  return (a * (1 - tx) + b * tx) * (1 - ty) + (cc * (1 - tx) + d * tx) * ty;
}
const mapLL = (x, y) => [AMAP.n - (y + 0.5) / avMap.H * (AMAP.n - AMAP.s), AMAP.w + (x + 0.5) / avMap.W * (AMAP.e - AMAP.w)];
const toAMap = (lat, lon) => [(lon - AMAP.w) / (AMAP.e - AMAP.w) * avMap.W, (AMAP.n - lat) / (AMAP.n - AMAP.s) * avMap.H];
function buildGeo() {
  const D = demData(), m = avMap, { W, H } = m; if (!D) return false;
  const h = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const [la, lo] = mapLL(x, y); h[y * W + x] = demAt(D, la, lo); }
  const pxM = (AMAP.e - AMAP.w) * D.kmLon * 1000 / W, at = (x, y) => h[clamp(y, 0, H - 1) * W + clamp(x, 0, W - 1)];
  const slope = new Float32Array(W * H), aspect = new Float32Array(W * H), shade = new Float32Array(W * H), rav = new Uint8Array(W * H);
  const lx = -0.5, ly = -0.5, lz = Math.SQRT1_2;                                   // light from the northwest
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const gx = (at(x + 1, y) - at(x - 1, y)) / (2 * pxM), gy = (at(x, y + 1) - at(x, y - 1)) / (2 * pxM), k = y * W + x;   // gy: toward the south
    slope[k] = Math.atan(Math.hypot(gx, gy)) * 180 / Math.PI;
    aspect[k] = (Math.atan2(-gx, gy) * 180 / Math.PI + 360) % 360;
    const nx = -gx * 1.5, ny = -gy * 1.5, nl = Math.hypot(nx, ny, 1); shade[k] = (nx * lx + ny * ly + lz) / nl;
    const [la, lo] = mapLL(x, y); rav[k] = inRavine(la, lo, h[k]) ? 1 : 0;
  }
  m.geo = { h, slope, aspect, shade, rav, pxM };
  return true;
}
const slopeBand = s => s < AVY.SLOPE_MIN ? -1 : s < AVY.SLOPE_PRIME ? 0 : s < AVY.SLOPE_SHED ? 1 : 2;
function buildMapBase(o) {
  const m = avMap, g = m.geo, { W, H } = m, B = m.base || (m.base = new Uint32Array(W * H));
  const depth = SS.base + SS.total;                                                // summit-equivalent snow on the ground by the end of the day
  // risk for every aspect (whole degrees) and slope band, for this day
  const bandSlope = [32, 42, 52], lvTab = o.byAsp.map(s => bandSlope.map(sl => rateSlope(o, s, sl).level));
  m.cellLevel = k => { const b = slopeBand(g.slope[k]); return b < 0 || !g.rav[k] ? 0 : lvTab[Math.round(g.aspect[k]) % 360][b]; };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const k = y * W + x, e = g.h[k], v = clamp((g.shade[k] - 0.3) / 0.6, 0, 1) * 4, t = Math.min(4, Math.floor(v) + (v % 1 > bay(x, y) ? 1 : 0));
    const ez = e + (bay(x + 1, y + 2) - 0.5) * 50, snowy = depth * oro(e) > 3 && ez >= 1300;
    let c = ez < 1300 ? (depth * oro(e) > 3 && hash(x, y, 5) < 0.18 ? TERS[Math.max(0, t - 1)] : TERF[t]) : (snowy ? TERS : TER)[t];
    const band = Math.floor(e / 100);                                              // 100 m contours
    if (band !== Math.floor(g.h[Math.min(k + 1, W * H - 1)] / 100) || band !== Math.floor(g.h[Math.min(k + W, W * H - 1)] / 100)) c = (ez < 1300 ? TERF : snowy ? TERS : TER)[Math.max(0, t - 2)];
    const sb = slopeBand(g.slope[k]);
    if (sb >= 0 && g.rav[k]) {                                                     // rated: the colour is the risk, the texture is the steepness
      const col = LV32[m.cellLevel(k)];
      if (sb === 0) { if ((x + y) % 2 === 0) c = col[0]; }
      else if (sb === 1) c = col[t < 2 ? 1 : t > 3 ? 2 : 0];
      else c = col[1];
    } else if (sb >= 0 && (x + y) % 3 === 0) c = STEEP;                            // steep elsewhere: shown, not rated
    B[k] = c;
  }
}
function layoutAvy() {
  if (page !== 'slabs') return;
  const S = pixScale(), box = $('avyMap').parentElement;
  const W = Math.max(100, Math.floor(box.clientWidth / S)), H = Math.round(W / AMAP_ASPECT);
  if (avMap.size(W, H, S)) { avMap.geo = null; avMap.base = null; avMap.key = ''; avMap.flakes.length = 0; }
  avyExtras.forEach(x => x.layout(S));
  syncAvy();
}

function drawMap(dt) {
  const m = avMap, o = AV[SS.dayIndex]; if (!o || !m.W) return;
  if (!m.geo && !buildGeo()) return;
  const key = [SS.dayIndex, SS.version, m.W, ravineFromDEM].join('|');
  if (key !== m.key) { buildMapBase(o); m.key = key; }
  const { W, H, buf } = m, d = o.d, g = m.geo;
  buf.set(m.base);
  // blowing snow: streaks stream off the plateau downwind and drop out where the ground falls away into the lee
  const moving = d.windMph > 15 ? o.adj.theta : 0, supply = Math.min(1, (d.total + o.looseIn) / 4);
  const want = REDUCED ? 0 : Math.round(W * H / 55 * moving * (0.25 + 0.75 * supply));
  const a = (d.windDir + 180) * Math.PI / 180, ux = Math.sin(a), uy = -Math.cos(a), sp = 10 + d.windMph * 0.55;
  while (m.flakes.length < want) m.flakes.push({ x: Math.random() * W, y: Math.random() * H, life: 0.6 + Math.random() * 2.2 });
  m.flakes.length = Math.min(m.flakes.length, want);
  for (const f of m.flakes) {
    const k0 = clamp(f.y | 0, 0, H - 1) * W + clamp(f.x | 0, 0, W - 1);
    f.x += ux * sp * dt; f.y += uy * sp * dt; f.life -= dt;
    const k1 = clamp(f.y | 0, 0, H - 1) * W + clamp(f.x | 0, 0, W - 1);
    if (g.h[k1] < g.h[k0] - g.pxM * 0.2 && Math.random() < 0.35) f.life -= 0.5;    // dropping off an edge: the snow settles out
    if (f.life <= 0 || f.x < -2 || f.y < -2 || f.x > W + 2 || f.y > H + 2) {
      Object.assign(f, { x: Math.random() * W, y: Math.random() * H, life: 0.6 + Math.random() * 2.2 });
      if (Math.random() < 0.5) { if (Math.abs(ux) > Math.abs(uy)) f.x = ux > 0 ? 0 : W - 1; else f.y = uy > 0 ? 0 : H - 1; }
    }
    m.px(f.x - ux * 2, f.y - uy * 2, TERS[3]); m.px(f.x - ux, f.y - uy, P.snow2); m.px(f.x, f.y, P.snow0);
  }
  for (const [t, la, lo, dy] of AMAP_LABELS) { const [x, y] = toAMap(la, lo); if (W >= 150 || t.length < 12) m.tag(t, x, y + dy - 4); }
  // the four routes: a ringed dot on the slope, a leader out over the floor, the number in the route's colour
  o.routes.forEach((R, k) => {
    const [x, y] = toAMap(R.at[0], R.at[1]), [dx, dy] = R.tag, tx = x + dx, ty = y + dy, lv = R.r.level;
    m.line(x, y, tx, ty, P.cream);
    m.rect(Math.round(x) - 1, Math.round(y) - 1, 3, 3, P.ink); m.px(x, y, P.cream);
    const [bx, by, bw] = m.tag(String(k + 1), tx, ty - 4, DANGER[lv].ink === '#ffffff' ? P.cream : P.ink, LV32[lv][0]);
    m.rect(bx - 1, by - 1, bw + 2, 1, P.ink); m.rect(bx - 1, by + 9, bw + 2, 1, P.ink); m.rect(bx - 1, by, 1, 9, P.ink); m.rect(bx + bw, by, 1, 9, P.ink);
  });
  // the wind, bottom right: an arrow downwind (gold while it loads), north, scale
  const wl = d.windMph > 0 ? `${compass(d.windDir)} ${d.windMph} MPH` : 'CALM', ww = textW(wl) + 4, [tx, ty] = m.tag(wl, W - 3 - ww / 2, H - 11);
  m.rect(tx - 10, ty, 10, 9, P.ink); if (d.windMph > 0) m.arrow(tx - 5, ty + 4, d.windDir + 180, 3, o.peak.today >= AVY.ACTIVE * AVY.CRIT_IN ? P.mustard : P.cream);
  m.tag('N', W - 7, 3, P.ink, P.cream); for (let j = 0; j < 3; j++) m.rect(W - 7 - j, 13 + j, 1 + 2 * j, 1, P.cream);
  const px500 = Math.round(500 / g.pxM); m.rect(3, H - 11, px500 + textW('500 M') + 7, 9, P.ink); m.rect(5, H - 6, px500, 2, P.cream);
  m.rect(5, H - 8, 1, 2, P.cream); m.rect(4 + px500, H - 8, 1, 2, P.cream); m.text('500 M', 8 + px500, H - 9, P.cream);
  m.flush();
}
// hover: what the DEM and the projection say about the slope under the pointer
avMap.cv.addEventListener('pointermove', e => {
  const m = avMap, g = m.geo, tip = $('tip'), o = AV[SS.dayIndex]; if (!g || !o || !m.cellLevel) return;
  const r = m.cv.getBoundingClientRect(), x = Math.floor((e.clientX - r.left) / r.width * m.W), y = Math.floor((e.clientY - r.top) / r.height * m.H);
  if (x < 0 || y < 0 || x >= m.W || y >= m.H) { tip.style.display = 'none'; return; }
  const k = y * m.W + x, lv = m.cellLevel(k), asp = Math.round(g.aspect[k]) % 360;
  tip.innerHTML = `${Math.round(g.h[k] * 3.28084).toLocaleString('en-US')} FT · ${Math.round(g.slope[k])}° · FACES ${compass(asp)}` +
    (lv ? `<br>WIND SLAB ${f1(o.byAsp[asp].load)} IN · STORM SLAB ${f1(o.storm)} IN<br>INDEX ${indexSlope(o, o.byAsp[asp], g.slope[k]).index} · LEVEL ${lv} · ${DANGER[lv].n}` : g.slope[k] >= AVY.SLOPE_MIN ? '<br>OUTSIDE THE RAVINE: NOT RATED' : '<br>UNDER 30°: NOT AVALANCHE TERRAIN');
  tip.style.display = 'block'; tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px';
});
avMap.cv.addEventListener('pointerleave', () => { $('tip').style.display = 'none'; });

// ---------- optional panels: the 14-day chart is a work in progress, kept in wip/ and built in only on request ----------
/*__WIP_CHART_JS__*/

function updateAvy(dt) {
  if (!ravineFromDEM && window.MTW_DEM && buildRavine()) syncAvy();               // the terrain arrives after this script: re-rate with every real slope
  if (page !== 'slabs' || document.hidden) return;
  drawMap(dt); avyExtras.forEach(x => x.draw());
}
new ResizeObserver(() => layoutAvy()).observe($('avyMap').parentElement);   // the bench opening or closing resizes it too
