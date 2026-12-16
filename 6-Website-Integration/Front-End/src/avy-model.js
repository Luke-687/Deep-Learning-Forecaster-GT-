// ---------------------------------------------------------------------
// SLAB PROJECTION. The two avalanche problems the weather builds directly, from the new snow (the model) and the wind
// (the forecast): STORM SLAB, new snow the wind leaves where it falls, on every steep slope; and WIND SLAB, snow the
// wind moves and drops on the lee slopes, Tuckerman's main problem (westerly wind strips the plateau into the bowl).
// For a slope of a given aspect and steepness, each day: inches of each slab on it → how likely it is to release
// (load ÷ critical load) and how big (slab depth → destructive size) → a level on the North American danger scale;
// the slope takes the worse of the two.
// The thresholds are first guesses from the literature, kept in AVY to be retuned against MWAC's archive.
// ---------------------------------------------------------------------
const AVY = {
  CRIT_IN: 8,          // 20 cm of wind slab: the top of the 10-20 cm that is critical under strong wind (Tyrol avalanche service);
                       // the top, because the rating is read on the single most exposed slope, which takes the full lee load
  CRIT_STORM_IN: 12,   // 30 cm of new snow: Atwater's (1954) storm threshold, Avalanche Canada's 24-h critical loading
  COLD_CRIT: 2 / 3,    // in cold (highs under COLD_F) new snow stays loose and weak: 8 in becomes critical (Tyrol: 10-20 cm)
  TAU_DAYS: 1.5,       // a slab settles to 1/e in this many days: most reactive during and 1-2 days after the wind (CAIC)
  COLD_F: 15, COLD_X: 1.4,   // highs under 15°F: settling slows, so slabs stay touchy longer
  WARM_X: 0.6,               // highs above freezing, or rain: settling speeds up
  TAU_LOOSE: 2,        // new snow lying loose upwind stays available to the wind for about this many days
  RAIN_IN: 0.05,       // rain (or a high above freezing) wets the surface: nothing loose left to blow
  ACTIVE: 0.15,        // a day adding this share of the critical load is still loading: one step likelier
  MIN_PACK_IN: 4,      // less snow than this in the bowl: nothing to slide
  SLOPE_MIN: 30,       // slab avalanches start on slopes of 30° and steeper
  SLOPE_PRIME: 35,     // most start between 35° and 50°; 30-34° is one step less likely
  SLOPE_SHED: 50,      // 50° and steeper sheds new snow in small sluffs: one step less likely
  INDEX_TOP: 3.5,      // slab index: load ÷ critical where a slope's top level counts as full (100 at EXTREME)
};
const LIKELY = ['NONE', 'UNLIKELY', 'POSSIBLE', 'LIKELY', 'VERY LIKELY', 'ALMOST CERTAIN'];
const DANGER = [null,
  { n: 'LOW', s: 'LOW', c: '#50b848', ink: '#0b1a1f', say: 'Wind slab avalanches are unlikely. Watch for fresh drifts on isolated features.' },
  { n: 'MODERATE', s: 'MOD', c: '#fff200', ink: '#0b1a1f', say: 'Wind slab avalanches are possible on specific lee features. Find them and avoid them.' },
  { n: 'CONSIDERABLE', s: 'CONS', c: '#f7941e', ink: '#0b1a1f', say: 'People are likely to trigger wind slabs on lee slopes. Choose terrain conservatively.' },
  { n: 'HIGH', s: 'HIGH', c: '#ed1c24', ink: '#ffffff', say: 'Natural wind slab avalanches are likely, human-triggered ones very likely. Stay out of avalanche terrain.' },
  { n: 'EXTREME', s: 'EXT', c: '#8a3fbf', ink: '#ffffff', say: 'Very large natural avalanches are certain. Avoid all avalanche terrain and its runouts.' },
];
// likelihood (rows) × size class (small D1-1.5 · large D2-2.5 · very large D3+) → danger level.
// A simplified lookup in the spirit of the Conceptual Model of Avalanche Hazard (Statham et al. 2018), not an official matrix.
const MATRIX = [[1, 1, 1], [1, 1, 2], [1, 2, 3], [2, 3, 3], [3, 4, 4], [3, 4, 5]];
const likelihoodOf = r => r < 0.3 ? 0 : r < 0.6 ? 1 : r < 1 ? 2 : r < 1.5 ? 3 : r < 2.5 ? 4 : 5;     // load ÷ critical load
// Canadian destructive size from slab depth. Tuckerman's paths drop 200-300 m, so even a thin slab runs far enough to bury someone (D2).
const sizeOf = inches => inches < 2 ? 1 : inches < 4 ? 1.5 : inches < 10 ? 2 : inches < 18 ? 2.5 : inches < 30 ? 3 : 3.5;
const sizeClass = D => D <= 1.5 ? 0 : D < 3 ? 1 : 2;
const dangerOf = (L, D) => MATRIX[L][sizeClass(D)];

// The four major ski routes, each measured on the 31 m DEM: the steep (≥30°) cells within 75 m of the point.
// `tag` is where the route's number sits on the map, in map pixels from the point (out over the ravine floor).
const AVY_ROUTES = [
  { name: 'HILLMAN\'S HIGHWAY', aspect: 46, slope: 40, steep: 44, ft: [4550, 5060], at: [44.2557, -71.2920], tag: [8, -9] },
  { name: 'LEFT GULLY', aspect: 20, slope: 37, steep: 43, ft: [4730, 5100], at: [44.2588, -71.2950], tag: [8, -9] },
  { name: 'CENTER BOWL', aspect: 80, slope: 40, steep: 46, ft: [4860, 5240], at: [44.2612, -71.2998], tag: [11, 0] },
  { name: 'RIGHT GULLY', aspect: 158, slope: 42, steep: 47, ft: [4490, 4940], at: [44.2632, -71.2968], tag: [7, 10] },
];
// Until the DEM has loaded: the ravine's steep cells as their aspects (10° bins), all at 40°.
const RAVINE_FALLBACK = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175, 185, 195, 355].map(aspect => ({ aspect, slope: 40 }));
const COMPASS16 = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
const compass = deg => COMPASS16[Math.round((((deg % 360) + 360) % 360) / 22.5) % 16];
// how squarely a slope faces downwind: 1 dead lee, 0 side-on or windward
const leeOf = (aspect, windFrom) => Math.max(0, Math.cos((aspect - (windFrom + 180)) * Math.PI / 180));

// The weather side, day by day: the storm slab on every steep slope, the wind slab delivered to a dead-lee slope,
// and how fast old slab settles.
function slabOutlook(days, startSnowpack) {
  let loose = 0, pack = startSnowpack, storm = 0;
  return days.map((d, i) => {
    const adj = tuckermanAdjust(d.windMph, d.windDir), th = adj.theta, S = d.total;
    const warm = d.hiF >= 32 || d.rainIn >= AVY.RAIN_IN, tx = d.hiF < AVY.COLD_F ? AVY.COLD_X : warm ? AVY.WARM_X : 1;
    const looseIn = warm ? 0 : loose * Math.exp(-1 / (AVY.TAU_LOOSE * tx));          // loose snow lying upwind as the day starts
    // the share of today's snow the wind moves, plus loose snow it picks up, lands in the lee (Tabler transport, tuckermanAdjust)
    const blown = S * (adj.direct * th + adj.loading) + looseIn * adj.loading;
    const soft = S * adj.direct * (1 - th), keep = Math.exp(-1 / (AVY.TAU_DAYS * tx));   // the snow the wind leaves alone: storm slab
    storm = storm * keep + soft;
    loose = (looseIn + S) * (1 - th);
    pack += S * adj.factor;
    const lead = i <= 2 ? 3 : i <= 6 ? 2 : 1, unsure = S >= 1 && d.chance >= 30 && d.chance <= 70;
    const critS = AVY.CRIT_STORM_IN * (d.hiF < AVY.COLD_F ? AVY.COLD_CRIT : 1);
    return { i, d, adj, blown, soft, storm, critS, keep, looseIn, loose, pack, conf: Math.max(1, lead - (unsure ? 1 : 0)) };
  });
}
// wind slab on a slope facing `aspect` by the end of day i, and how much of it day i added
function slabOn(out, aspect, i) {
  let load = 0, today = 0;
  for (let j = 0; j <= i; j++) { today = out[j].blown * leeOf(aspect, out[j].d.windDir); load = load * out[j].keep + today; }
  return { load, today };
}
function rateSlab(s, crit, slope, pack) {
  if (slope < AVY.SLOPE_MIN || pack < AVY.MIN_PACK_IN) return { L: 0, D: 1, level: 1 };
  let L = likelihoodOf(s.load / crit);
  if (L && s.today >= AVY.ACTIVE * crit) L = Math.min(5, L + 1);
  if (L && (slope < AVY.SLOPE_PRIME || slope >= AVY.SLOPE_SHED)) L--;
  const D = sizeOf(s.load);
  return { L, D, level: L ? dangerOf(L, D) : 1 };
}
// The slab index, 0-100: a finer number inside the five levels, twenty points a level, so it always agrees with the colour
// (0-19 LOW, 20-39 MODERATE, 40-59 CONSIDERABLE, 60-79 HIGH, 80-100 EXTREME). Where a slope sits inside its level is how far
// its slab has grown through the range of slab depths that keep that level, with the day's share of fresh loading held fixed:
// 40 has just crossed into CONSIDERABLE, 59 is one more push from HIGH. A slope that cannot slide (too gentle, too little snow) is 0.
function slabIndex(s, crit, slope, pack) {
  const share = s.load > 0 ? s.today / s.load : 0, top = Math.max(AVY.INDEX_TOP * crit, s.load);
  const at = x => rateSlab({ load: x, today: x * share }, crit, slope, pack).level;     // the level never drops as the slab deepens
  if (at(top) === 1) return 0;
  const edge = (a, b, ok) => { for (let k = 0; k < 24; k++) { const m = (a + b) / 2; if (ok(m)) b = m; else a = m; } return b; };   // first depth where ok turns true
  const lv = at(s.load), lo = lv === 1 ? 0 : edge(0, s.load, x => at(x) >= lv), hi = at(top) > lv ? edge(s.load, top, x => at(x) > lv) : top;
  const p = hi > lo ? clamp((s.load - lo) / (hi - lo), 0, 1) : 1;
  return Math.min(lv === 5 ? 100 : 20 * lv - 1, Math.floor(20 * (lv - 1) + 20 * p));
}
// rateSlab only reads which steepness band a slope is in, so one slope per band stands in for all of them
const BAND_SLOPE = [32, 42, 52], bandOf = slope => slope < AVY.SLOPE_PRIME ? 0 : slope < AVY.SLOPE_SHED ? 1 : 2;
function indexSlope(o, windSlab, slope) {
  const wind = slabIndex(windSlab, AVY.CRIT_IN, slope, o.pack), storm = slabIndex({ load: o.storm, today: o.soft }, o.critS, slope, o.pack);
  return { wind, storm, index: Math.max(wind, storm) };
}
// one slope, one day: both slabs, and the worse of the two sets its level
function rateSlope(o, windSlab, slope) {
  const wind = rateSlab(windSlab, AVY.CRIT_IN, slope, o.pack), storm = rateSlab({ load: o.storm, today: o.soft }, o.critS, slope, o.pack);
  return { wind, storm, level: Math.max(wind.level, storm.level) };
}
