// =====================================================================
// Mountain page: today only. Home is where the week lives; this map always
// shows the current day (SS.days[0]), whichever day Home has picked. The snow
// on the ground is the season so far (SS.startSnowpack: NOAA's reports where
// they have posted, the model's newest forecast for the days NOAA still lags
// on), and today's forecast falls on top of it. Nothing melts.
// =====================================================================
const SS = window.SummitStake;
const $ = id => document.getElementById(id);
const viewer = $('viewer');
const pad2 = n => String(n).padStart(2, '0');
const REDUCED_MOTION = matchMedia('(prefers-reduced-motion: reduce)').matches;
// today's snowfall, kept apart from Home's day clock so picking another day on Home never changes the map
const today = () => SS.days[0];
const DAY = { level: 0, playing: false };
function replayToday() {                               // the snow falls again each time the map is opened
  const t = today().total;
  DAY.playing = !REDUCED_MOTION && t > 0; DAY.level = DAY.playing ? 0 : t;
}
function stepToday(dt) {
  const t = today().total;
  if (!DAY.playing) { DAY.level = t; return; }         // an outlook refresh shows the new total straight away
  DAY.level = Math.min(t, DAY.level + dt * SS.RATE_IN_PER_MIN / 60);
  if (DAY.level >= t) DAY.playing = false;
}
const shown = {};                                      // what each readout says now, so a frame that changes nothing touches nothing
const put = (id, text) => { if (shown[id] !== text) { shown[id] = text; $(id).textContent = text; } };
const putVar = (id, name, v) => { if (shown[id] !== v) { shown[id] = v; $(id).style.setProperty(name, v); } };

// ---------- snowpack: the season so far, then today on top ----------
// The season's snow already covers the whole range. Today's storm reaches the summit cone first and
// spreads down to the valley floor while its first couple of inches fall; it is rebuilt from 0 → level
// on top of the season's snow, so a replay starts clean.
function frontAt(l, total = today().total) {
  const Lf = Math.max(0.6, Math.min(2.5, total * 0.4));
  return E_MAX - (E_MAX - E_MIN + 300) * Math.pow(Math.min(l / Lf, 1), 0.85);
}
function fall(total, l = total) {                      // deltas telescope to exactly l at the summit band
  const STEPS = 64;
  for (let k = 0; k < STEPS; k++) { const l0 = l * k / STEPS, l1 = l * (k + 1) / STEPS; if (l1 > l0) deposit(l1 - l0, frontAt((l0 + l1) / 2, total)); }
}
const baseBands = new Float32Array(NB);
function baseDepthAt(e) {                              // the season's snow before today, same lookup as bandDepthAt
  const f = Math.min(Math.max((e - E_MIN) / (E_MAX - E_MIN), 0), 1) * (NB - 1), i = Math.floor(f), j = Math.min(i + 1, NB - 1), t = f - i;
  return baseBands[i] * (1 - t) + baseBands[j] * t;
}
let baseKey = '', bandKey = '';
function syncBands() {
  const bk = String(SS.startSnowpack);
  if (bk !== baseKey) {
    baseKey = bk; bandKey = '';
    bands.fill(0);
    deposit(SS.startSnowpack, E_MIN - 400);            // the season so far covers the whole range
    baseBands.set(bands);
  }
  const T = today().total, L = DAY.level, key = T + ':' + L.toFixed(5);
  if (key === bandKey) return;
  bandKey = key;
  bands.set(baseBands);
  fall(T, L);
  bandTex.needsUpdate = true;
}

// ---------- the sun, where it really is over the summit right now ----------
function solarHoursNow() {
  const d = new Date(), doy = Math.floor((d - Date.UTC(d.getUTCFullYear(), 0, 0)) / 864e5);
  const B = 2 * Math.PI * (doy - 81) / 364, eot = 9.87 * Math.sin(2 * B) - 7.53 * Math.cos(B) - 1.5 * Math.sin(B);   // equation of time, minutes
  sunDeclination = 23.44 * Math.sin(2 * Math.PI * (284 + doy) / 365);
  const utcH = d.getUTCHours() + d.getUTCMinutes() / 60;
  return ((utcH + LON0 / 15 + eot / 60) % 24 + 24) % 24;                   // local apparent solar time at 71.30°W
}

// ---------- view ----------
// The map always draws in pixels, with names and snow; the only control is a reset button that appears
// once the camera has left the start view.
let lightingDirty = true, overcast = 0, viewKey = '';
// Load-in view: below the cloud deck (lowest layer ~1.72 km), looking up into Tuckerman Ravine with the summit cone
// above it. Picked from three rounds of test renders; portrait screens get a wider framing so the bowl stays in shot.
const START = { wide: { p: [2.8, 1.48, 1.6], t: [0.5, 1.33, 0.55] }, tall: { p: [3.2, 1.50, 2.7], t: [0.65, 1.28, 0.75] } };
const startView = () => START[innerWidth / Math.max(innerHeight, 1) < 0.8 ? 'tall' : 'wide'];
let homeView = startView(), camTween = null;
camera.position.set(...homeView.p); controls.target.set(...homeView.t);
const offStart = () => camera.position.distanceTo(new THREE.Vector3(...homeView.p)) > 0.005 || controls.target.distanceTo(new THREE.Vector3(...homeView.t)) > 0.005;
const resetBtn = $('mReset');
resetBtn.onclick = () => {
  camTween = { t: 0, p0: camera.position.clone(), t0: controls.target.clone(), p1: new THREE.Vector3(...homeView.p), t1: new THREE.Vector3(...homeView.t) };
  resetBtn.hidden = true; canvas.focus();
};
controls.addEventListener('start', () => { camTween = null; });    // grabbing the view cancels a reset in flight
function syncReset() { const show = !camTween && offStart(); if (resetBtn.hidden === show) resetBtn.hidden = !show; }

// ---------- meter ----------
let meterScale = 0;
const niceScale = v => [6, 12, 18, 24, 36, 48, 60, 72, 96].find(s => v <= s) || Math.ceil(v / 24) * 24;
function drawTicks(scale) {
  const t = $('ticks'); t.innerHTML = '';
  for (let i = 0, n = 6; i <= n; i++) {
    const v = scale * i / n, d = document.createElement('div');
    d.style.bottom = (i / n * 100) + '%'; d.textContent = Number.isInteger(v) ? v : v.toFixed(1); t.appendChild(d);
  }
}
const MONTHS = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC'];
const dayLabel = iso => { const [, m, d] = iso.split('-').map(Number); return 'TODAY, ' + MONTHS[m - 1] + ' ' + d; };   // under "SNOW THROUGH"
function updateMeter() {                               // the summit: the season so far, and how much of today's forecast has fallen
  const d = today(), T = d.total, L = DAY.level, base = SS.startSnowpack;
  const depth = base + L, end = base + T, sc = niceScale(Math.max(end, 6));
  if (sc !== meterScale) { meterScale = sc; drawTicks(sc); }
  put('mDate', dayLabel(d.date));
  putVar('fillBase', '--b', (base / sc * 100).toFixed(2) + '%');
  putVar('fill', '--fp', (depth / sc * 100).toFixed(2) + '%');
  putVar('fillQueued', '--q', (end / sc * 100).toFixed(2) + '%');
  put('totalIn', depth.toFixed(1));
  put('totalCm', (depth * 2.54).toFixed(1) + ' CM');
  put('todayIn', '+' + L.toFixed(1));
  put('todayOf', T > 0 ? `OF ${T.toFixed(1)} IN DUE` : 'NO SNOW DUE');
  const now = new Date(); put('mClock', pad2(now.getHours()) + ':' + pad2(now.getMinutes()));
  put('queuedTotal', (T - L).toFixed(1));
  put('mTuck', (base + L * SS.tuckermanAdjust(d.windMph, d.windDir).factor).toFixed(1));
}

// ---------- hover probe ----------
const tip = $('tip');
const ray = new THREE.Raycaster();
let hoverXY = null, tipKey = '';
canvas.addEventListener('pointermove', e => { hoverXY = [e.clientX, e.clientY]; });
canvas.addEventListener('pointerleave', () => { hoverXY = null; tipKey = ''; tip.style.display = 'none'; });
canvas.addEventListener('pointerdown', () => { tip.style.display = 'none'; });
function updateTip() {
  const key = hoverXY && hoverXY + '|' + bandKey + viewKey;
  if (!hoverXY || key === tipKey) return;               // same spot, same view, same snow
  tipKey = key;
  const [cx, cy] = hoverXY, r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2((cx - r.left) / r.width * 2 - 1, -(cy - r.top) / r.height * 2 + 1), camera);
  const t = raycastTerrain(ray.ray.origin, ray.ray.direction);
  if (t === null) { tip.style.display = 'none'; return; }
  const p = ray.ray.origin.clone().addScaledVector(ray.ray.direction, t);
  tip.style.display = 'block'; tip.style.left = (cx + 14) + 'px'; tip.style.top = (cy + 14) + 'px';
  const e = heightAtXZ(p.x, p.z), all = localDepth(p.x, p.z), D = bandDepthAt(e);
  const today = D > 1e-3 ? all * Math.max(0, 1 - baseDepthAt(e) / D) : 0;     // today's share of the snow at this height
  tip.textContent = `${Math.round(e * 3.28084).toLocaleString()} FT   SNOW ${all.toFixed(1)} IN   TODAY +${today.toFixed(1)} IN`;
}

// ---------- pixel mode: low-resolution render + ordered-dither palette mapping ----------
// The scene renders at 1/K of the screen resolution (K = the site's game-pixel size) and is scaled up
// with nearest-neighbour sampling. Each shader then nudges its colour by a 4×4 Bayer threshold and snaps
// it to the nearest colour in the home page's palette, so the mountain is drawn in the same 24 colours
// as the stakes instead of a blurry downscale.
const PAL_HEX = ['#0b1a1f', '#22323a', '#2f3e44', '#45575c', '#5f7374', '#8aa09c', '#24372b', '#3d5640', '#6f7653', '#9a8f6e',
  '#7fa0b8', '#a9c7da', '#cddfea', '#e2eef5', '#ffffff', '#17777a', '#2a9a94', '#5fc4b5', '#a6e3d4', '#4f8fbd', '#7fb6d6', '#7b9496', '#bccbca', '#f6efdc'];
const PAL_GLSL = 'const vec3 PAL[' + PAL_HEX.length + '] = vec3[](' + PAL_HEX.map(h => {
  const n = parseInt(h.slice(1), 16); return `vec3(${((n >> 16) / 255).toFixed(4)},${(((n >> 8) & 255) / 255).toFixed(4)},${((n & 255) / 255).toFixed(4)})`;
}).join(',') + ');';
const POSTERIZE = `
  if (uPixel > 0.5) {
    vec2 bq = mod(floor(gl_FragCoord.xy), 4.0);
    float b0 = mod(2.0 * mod(bq.x, 2.0) + 3.0 * mod(bq.y, 2.0), 4.0);
    float b1 = mod(2.0 * floor(bq.x / 2.0) + 3.0 * floor(bq.y / 2.0), 4.0);
    vec3 c = gl_FragColor.rgb + ((4.0 * b0 + b1 + 0.5) / 16.0 - 0.5) * 0.11;
    float best = 1e9; vec3 pick = c;
    for (int i = 0; i < ${PAL_HEX.length}; i++) { vec3 d = (c - PAL[i]) * vec3(0.30, 0.59, 0.11); float e = dot(d, d); if (e < best) { best = e; pick = PAL[i]; } }
    gl_FragColor.rgb = pick;
  }`;
const pixelK = () => parseInt(getComputedStyle(document.documentElement).getPropertyValue('--p')) || 3;
terrainUniforms.uPixel = { value: 1 };            // shared by the terrain and the diorama skirt
skyMat.uniforms.uPixel = { value: 1 };
skyMat.uniforms.uNight = { value: 0 };
const SKY_BANDS = `
  if (uPixel > 0.5) {
    const vec3 SK[6] = vec3[](vec3(.0549,.3608,.3882), vec3(.0902,.4667,.4784), vec3(.1647,.6039,.5804), vec3(.3725,.7686,.7098), vec3(.6510,.8902,.8314), vec3(.9137,.9294,.8392));
    const vec3 OV[6] = vec3[](vec3(.2902,.3922,.4078), vec3(.3686,.4706,.4824), vec3(.4824,.5804,.5882), vec3(.6157,.6941,.6941), vec3(.7373,.7961,.7922), vec3(.8431,.8706,.8588));
    vec2 bq = mod(floor(gl_FragCoord.xy), 4.0);
    float b0 = mod(2.0 * mod(bq.x, 2.0) + 3.0 * mod(bq.y, 2.0), 4.0), b1 = mod(2.0 * floor(bq.x / 2.0) + 3.0 * floor(bq.y / 2.0), 4.0);
    float th = (4.0 * b0 + b1 + 0.5) / 16.0;
    float v = clamp(1.0 - max(d.y, 0.0) * 2.4, 0.0, 1.0) * 5.0; int i = int(min(floor(v), 4.0));
    const vec3 NT[6] = vec3[](vec3(.0431,.1020,.1216), vec3(.0627,.1569,.2275), vec3(.0784,.1961,.2902), vec3(.1098,.2471,.3608), vec3(.1725,.3451,.5020), vec3(.2471,.4353,.6039));
    bool ov = fract(th * 7.31) < uOver, nt = fract(th * 3.17) < uNight;
    vec3 lo = nt ? NT[i] : ov ? OV[i] : SK[i], hi = nt ? NT[i + 1] : ov ? OV[i + 1] : SK[i + 1];
    gl_FragColor.rgb = (fract(v) > th) ? hi : lo;
  }`;
skyMat.fragmentShader = 'uniform float uPixel;\nuniform float uNight;\n' + skyMat.fragmentShader.replace('#include <colorspace_fragment>', '#include <colorspace_fragment>' + SKY_BANDS);
skyMat.needsUpdate = true;
for (const m of [terrainMat, skirtMat]) {
  m.fragmentShader = 'uniform float uPixel;\n' + PAL_GLSL + '\n' + m.fragmentShader.replace('#include <colorspace_fragment>', '#include <colorspace_fragment>' + POSTERIZE);
  m.needsUpdate = true;
}

// ---------- layout ----------
function resize() {
  const r = viewer.getBoundingClientRect();
  viewW = Math.max(1, Math.round(r.width)); viewH = Math.max(1, Math.round(r.height));
  renderer.setPixelRatio(1 / pixelK());
  renderer.setSize(viewW, viewH, false);
  camera.aspect = viewW / viewH; camera.fov = camera.aspect < 0.8 ? 58 : 40;
  const meter = $('meter');                            // short windows: drop the meter's least needed rows until it fits
  meter.classList.remove('tight', 'tighter');
  if (meter.scrollHeight > meter.clientHeight + 1) meter.classList.add('tight');
  if (meter.scrollHeight > meter.clientHeight + 1) meter.classList.add('tighter');
  const v = r, m = meter.getBoundingClientRect();
  if (m.width > v.width * 0.6) camera.setViewOffset(viewW, viewH, 0, -(m.bottom - v.top) / 2, viewW, viewH);
  else camera.setViewOffset(viewW, viewH, -(m.right - v.left) / 2, 0, viewW, viewH);
  camera.updateProjectionMatrix();
  blockRects = [[m.left - v.left, m.top - v.top, m.right - v.left, m.bottom - v.top]];
  flakeUniforms.uPix.value = 0.55;
  const sv = startView();                              // a phone turned sideways gets the other start framing
  if (sv !== homeView) { if (!camTween && !offStart()) { camera.position.set(...sv.p); controls.target.set(...sv.t); } homeView = sv; }
}
new ResizeObserver(resize).observe(viewer);
resize();
window.pixelFonts.then(() => { for (const p of PLACES) p.w = 0; viewKey = ''; resize(); });   // the pixel fonts change the meter's height and the names' widths once they load
updateAtmosphere(solarHoursNow(), 0);
applyExaggeration();

// ---------- one frame, called by the site's clock (tick() in app.js) while this page is showing ----------
let elapsed = 0, lastSunKey = '', flakeTime = 0, handsOn = 0, still = 0;
function trackView() {                                 // has the camera moved since the last frame?
  const key = camera.matrixWorld.elements.join() + camera.projectionMatrix.elements.join();
  still = key === viewKey ? still + 1 : 0; viewKey = key;
}
function frame(dt) {
  elapsed += dt; handsOn -= dt;
  if (viewW > 1) {
    stepToday(dt);
    syncBands();
    const stormy = today().total > 0, piling = DAY.playing;  // a snowy day snows here the whole time; heaviest while it piles up
    if (stormy) flakeTime += dt;
    const targetOver = stormy ? (piling ? 0.8 : 0.6) : 0;
    overcast += (targetOver - overcast) * Math.min(dt * 0.8, 1);
    updateAtmosphere(solarHoursNow(), overcast);
    skyMat.uniforms.uNight.value = THREE.MathUtils.smoothstep(-THREE.MathUtils.radToDeg(atmo.sunEl), -2, 8);
    const sunKey = atmo.sunDir.toArray().map(v => v.toFixed(4)).join();
    if (lightingDirty || sunKey !== lastSunKey) { shadowPass.uniforms.uSun.value.copy(atmo.sunDir); runPass(shadowPass, shadowRT); lightingDirty = false; lastSunKey = sunKey; }
    terrainUniforms.uOver.value = overcast; terrainUniforms.uFogDen.value = 0.009 + overcast * 0.010; terrainUniforms.uTime.value = elapsed;
    skyMat.uniforms.uOver.value = overcast;
    const front = piling ? frontAt(DAY.level) : E_MIN - 400;
    const intensityTarget = stormy ? (piling ? 1 : 0.55) : 0;   // the share of the flakes that are falling
    flakeUniforms.uIntensity.value += (intensityTarget - flakeUniforms.uIntensity.value) * Math.min(dt * (intensityTarget > 0 ? 1.5 : 4), 1);
    flakeUniforms.uTime.value = flakeTime; flakeUniforms.uFront.value = front;
    flakeUniforms.uLight.value.setRGB(1.15, 1.17, 1.2);
    flakes.visible = flakeUniforms.uIntensity.value > 0.02;
    cloudUniforms.uAmt.value += ((stormy ? 1 : 0) - cloudUniforms.uAmt.value) * Math.min(dt * 0.6, 1);
    cloudUniforms.uTime.value = elapsed;
    cloudUniforms.uFrontR.value = 2 + 14 * THREE.MathUtils.clamp((E_MAX - front) / (E_MAX - E_MIN), 0, 1);
    cloudUniforms.uCol.value.copy(atmo.horizon).multiplyScalar(1.05);
    for (const c of clouds) c.visible = cloudUniforms.uAmt.value > 0.01;
    if (camTween) {
      camTween.t = Math.min(camTween.t + dt / 1.4, 1);
      const k = camTween.t * camTween.t * (3 - 2 * camTween.t);
      camera.position.lerpVectors(camTween.p0, camTween.p1, k); controls.target.lerpVectors(camTween.t0, camTween.t1, k);
      if (camTween.t >= 1) camTween = null;
    }
    controls.update();
    renderer.render(scene, camera);
    trackView();
    if (still < 9) updateLabels(true);                  // names only move with the camera; every 8th pass checks which are behind a ridge
    updateMeter();
    syncReset();
    updateTip();
  }
}
controls.addEventListener('start', () => { handsOn = Infinity; });
controls.addEventListener('end', () => { handsOn = 1; });      // the view glides on for a moment after letting go
for (const e of ['wheel', 'keydown']) canvas.addEventListener(e, () => { if (handsOn < 1) handsOn = 1; }, { passive: true });
document.addEventListener('visibilitychange', () => { if (document.hidden) handsOn = 0; });
SS.on(kind => { if (kind === 'open') replayToday(); });         // the page was opened again
replayToday();
SS.mountain = { frame, moving: () => handsOn > 0 || !!camTween, camera, controls, bands, syncBands };
