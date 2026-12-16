// =====================================================================
// WORK IN PROGRESS · the SLABS page's 14-day chart, "NEW SNOW AND SLABS, 14 DAYS".
// Not part of summit-stake.html: build.py injects this file (with wip/slabs-chart.html and .css) only when
// WIP_CHART = True. It runs inside avy.js's scope and plugs into the page through avyExtras.
// =====================================================================
ICONS.cautionS = ['...k...', '..kyk..', '..kkk..', '.kykyk.', '.kyyyk.', 'kyykyyk', 'kkkkkkk'];   // the caution sign for narrow columns
const WARN_PAL = { k: P.ink, y: P.mustard };
// ---------- the chart: risk colour, new snow and both slabs, wind and temperature for 14 days ----------
// The graphics are pixels on the canvas; every word and number sits on top as real text in VT323, so it stays sharp.
const avChart = Object.assign(pixCanvas($('avyChart')), { key: '', textKey: '', hover: -1 });
const CHART_H0 = 129, CH0 = { gut: 34, risk: [3, 10], load: [16, 46], wind: [65, 19], temp: [87, 30], date: [119, 9] };   // at the page's own pixel size
let CH = { ...CH0, f: 1 };                                                          // scaled to the chart's finer pixels in layoutAvy
const colX = i => { const c = avChart, w = (c.W - CH.gut - 2) / AV.length; return [Math.round(CH.gut + i * w), Math.round(CH.gut + (i + 1) * w) - 1]; };
const chartScale = () => Math.max(12, ...AV.map(a => Math.max(a.d.total, a.peak.load, a.storm, a.critS)));
function drawChart() {
  const c = avChart; if (!c.W || !AV.length) return;
  const key = [SS.version, SS.dayIndex, c.hover, c.W, ravineFromDEM].join('|'); if (key === c.key) return; c.key = key;
  const { W, H } = c, grid = C32('#16303a'), dim = C32('#5b7a7c'), ice = C32(WIND_HEX), lilac = C32(STORM_HEX), rain = C32('#4f8fbd');
  c.rect(0, 0, W, H, C32('#0d1f25'));
  for (const [y, h] of [CH.risk, CH.load, CH.wind, CH.temp]) c.rect(CH.gut, y, W - CH.gut, h, C32('#10262d'));
  const yMax = Math.ceil(chartScale() / 6) * 6, [ly, lh] = CH.load, yOf = v => ly + lh - 1 - Math.round(clamp(v / yMax, 0, 1) * (lh - 2));
  for (const v of [yMax / 2, yMax]) { const y = yOf(v); for (let x = CH.gut; x < W; x += 2) c.px(x, y, grid); }
  const yc = yOf(AVY.CRIT_IN); for (let x = CH.gut + (CH.gut & 1); x < W; x += 2) c.px(x, yc, ice);   // critical wind slab, in the wind bar's colour (even pixels)
  const f = CH.f, [ty, th] = CH.temp, tTop = ty + Math.round(3 * f), tBot = ty + Math.round(18 * f), tOf = f => tBot - Math.round(clamp((f + 15) / 60, 0, 1) * (tBot - tTop)), y32 = tOf(32);
  for (let x = CH.gut; x < W; x += 2) c.px(x, y32, C32('#2a6a86'));
  AV.forEach((a, i) => {
    const [x0, x1] = colX(i), w = x1 - x0 + 1, cx = (x0 + x1) / 2, d = a.d;
    if (i % 2) for (const [yy, hh] of [CH.load, CH.wind, CH.temp]) c.rect(x0, yy, w, hh, C32('#122b33'));
    // risk: colour alone, with the caution sign on high-risk days where the column is wide enough
    const [ry, rh] = CH.risk; c.rect(x0 + 1, ry, w - 2, rh, LV32[a.level][0]);
    if (a.level >= 4) {                                                              // the caution sign, centred with room around it
      const ic = rh >= 14 && w >= 17 ? ICONS.caution : w >= 9 ? ICONS.cautionS : null;
      if (ic) c.sprite(ic, Math.round(cx - ic[0].length / 2), ry + Math.floor((rh - ic.length) / 2), WARN_PAL);
    }
    // new snow (cream), storm slab (lilac), the most-loaded slope's wind slab (ice); a slab past its critical takes the risk colour
    const bw = Math.max(1, Math.floor((w - 4) / 3)), y0 = yOf(0), bar = (k, v, col) => { if (v > 0.05) c.rect(x0 + 1 + k * (bw + 1), yOf(v), bw, y0 - yOf(v) + 1, col); };
    bar(0, d.total, P.cream);
    bar(1, a.storm, a.storm >= a.critS ? LV32[Math.max(3, a.stormR.level)][0] : lilac);
    bar(2, a.peak.load, a.peak.load >= AVY.CRIT_IN ? LV32[Math.max(3, a.windR.level)][0] : ice);
    const ys = yOf(a.critS); for (let x = x0 + 1 - (x0 & 1); x < x1; x += 2) c.px(x, ys, lilac);   // critical storm slab, lower in the cold (odd pixels)
    // wind: an arrow downwind, gold while it is loading slopes
    const [wy] = CH.wind, wc = a.peak.today >= AVY.ACTIVE * AVY.CRIT_IN ? P.mustard : d.windMph > 15 ? C32('#a6e3d4') : dim;
    if (d.windMph > 0) c.arrow(cx, wy + Math.round(4 * f), d.windDir + 180, Math.round((w >= 9 ? 3 : 2) * f), wc);
    // temperature: the day's high-low, cold days ice blue (slabs last), days above freezing gold; rain as a blue drop
    const tc = d.hiF >= 32 ? P.mustard : d.hiF < AVY.COLD_F ? ice : P.cream, bw3 = Math.round((w >= 9 ? 3 : 2) * f), bx = Math.round(cx - bw3 / 2);
    c.rect(bx, tOf(d.hiF), bw3, Math.max(1, tOf(d.loF) - tOf(d.hiF) + 1), tc);
    if (d.rainIn >= AVY.RAIN_IN) { const ry2 = ty + 1, u = Math.max(1, Math.round(f)); c.rect(bx + bw3 + u, ry2, u, u, rain); c.rect(bx + bw3, ry2 + u, 3 * u, 2 * u, rain); }
  });
  const frame = (i, col) => { const [x0, x1] = colX(i); for (let y = 1; y < H - 1; y++) { c.px(x0 - 1, y, col); c.px(x1 + 1, y, col); } c.rect(x0 - 1, 1, x1 - x0 + 3, 1, col); c.rect(x0 - 1, H - 2, x1 - x0 + 3, 1, col); };
  if (c.hover >= 0 && c.hover !== SS.dayIndex) frame(c.hover, dim);
  frame(SS.dayIndex, P.mustard);
  c.flush();
  chartText(yMax, yOf, tOf, y32);
}
// the words and numbers over the chart, positioned on the same game-pixel grid
function chartText(yMax, yOf, tOf, y32) {
  const c = avChart, S = c.S, tk = [SS.version, c.W, S, ravineFromDEM].join('|'); if (tk === c.textKey) return; c.textKey = tk;
  const big = pixScale() >= 3, out = [], put = (t, x, y, cls, col) => out.push(`<span class="${cls}" style="left:${x * S}px;top:${y * S}px${col ? ';color:' + col : ''}">${t}</span>`);
  const lineH = big ? 25 / S : 18 / S;                                            // one text line, in game pixels
  const label = (name, unit, [y, h], low) => {
    const two = unit && h * S >= 2 * (big ? 25 : 18) + 4, top = low ? y + h - (two ? 2 : 1) * lineH - 1 : y + 1;
    put(name, 2, top, 'lb'); if (two) put(unit, 2, top + lineH, 'lb u');
  };
  label('RISK', '', CH.risk); label('SNOW', 'IN', CH.load, true); label('WIND', 'MPH', CH.wind); label('TEMP', '°F', CH.temp, true);
  for (const v of [yMax / 2, yMax]) put(v, CH.gut - 2, yOf(v) - lineH / 2, 'ax');
  put(32, CH.gut - 2, y32 - lineH / 2, 'ax', '#5f9fc0');
  AV.forEach((a, i) => {
    const [x0, x1] = colX(i), cx = (x0 + x1) / 2, d = a.d, load = a.peak.today >= AVY.ACTIVE * AVY.CRIT_IN;
    put(d.windMph, cx, CH.wind[0] + Math.round(9 * CH.f), 'cn', load ? '#f2b636' : d.windMph > 15 ? '#a6e3d4' : '#5b7a7c');
    put(d.hiF, cx, CH.temp[0] + CH.temp[1] - lineH - 1, 'cn', d.hiF >= 32 ? '#f2b636' : d.hiF < AVY.COLD_F ? WIND_HEX : '#a6e3d4');
    put(+d.date.slice(8), cx, CH.date[0], 'cn', i === 0 ? '#f2b636' : '#a6e3d4');
  });
  const box = $('avyChartText'); box.className = 'ac-text' + (big ? '' : ' sm'); box.innerHTML = out.join('');
}
const chartCol = e => { const c = avChart, r = c.cv.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * c.W; if (x < CH.gut) return -1; return clamp(Math.floor((x - CH.gut) / ((c.W - CH.gut - 2) / AV.length)), 0, AV.length - 1); };
avChart.cv.addEventListener('pointermove', e => { const i = chartCol(e); if (i !== avChart.hover) { avChart.hover = i; avChart.cv.style.cursor = i >= 0 ? 'pointer' : ''; } });
avChart.cv.addEventListener('pointerleave', () => { avChart.hover = -1; });
avChart.cv.addEventListener('click', e => { const i = chartCol(e); if (i >= 0) SS.selectDay(i); });

avyExtras.push({
  layout(S) {
    const SC = Math.max(2, S - 1), f = S / SC;                                        // the chart: finer pixels, same height on screen
    CH = Object.fromEntries(Object.entries(CH0).map(([k, v]) => [k, Array.isArray(v) ? v.map(n => Math.round(n * f)) : Math.round(v * f)]));
    CH.f = f;
    const CW = Math.max(120, Math.floor($('avyChart').parentElement.clientWidth / SC));
    if (avChart.size(CW, Math.round(CHART_H0 * f), SC)) { avChart.key = ''; avChart.textKey = ''; }
  },
  sync() {
    avChart.key = ''; avChart.textKey = '';
    $('avyChart').setAttribute('aria-label', 'Chart of the next 14 days: slab risk, new snow, storm slab, wind slab, wind and temperature. ' + AV.map(a => `${shortDate(a.d.date)} level ${a.level}`).join(', '));
  },
  draw() { drawChart(); },
});
