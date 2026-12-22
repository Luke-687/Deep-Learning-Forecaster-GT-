// =====================================================================
// The 3D mountain engine: terrain, light, sky, falling snow, clouds and labels, on three.js.
// build.py wraps this file and glue.js, which drives it, in one async function, startMountain(). app.js calls that the
// first time the Mountain page is opened (loadMountain), so no other page waits for three.js or needs it.
// =====================================================================
const [THREE, { OrbitControls }] = await Promise.all([import('three'), import('three/addons/controls/OrbitControls.js')]);
await window.SummitStake.clearing();            // if the plow is uncovering the page right now, let it finish: building the scene takes a moment

// =====================================================================
// Terrain data
// =====================================================================
const T = window.SummitStake.terrain();         // unpacked once by app.js and shared with the Slabs map
const H = T.h, N = T.n;                // heights in metres, 512 × 512, row 0 = north
const EXT = T.ext, HALF = EXT / 2;     // 16 km
const BASE = 300;                      // meters -> y = 0
const DX = EXT * 1000 / (N - 1);       // meters between samples
const LAT0 = T.lat0, LON0 = T.lon0;
let E_MIN = Infinity, E_MAX = -Infinity;
for (let i = 0; i < H.length; i++) { if (H[i] < E_MIN) E_MIN = H[i]; if (H[i] > E_MAX) E_MAX = H[i]; }

function boxBlur(src, r) {
  const tmp = new Float32Array(N * N), out = new Float32Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let s = 0, c = 0;
    for (let k = -r; k <= r; k++) { const xx = x + k; if (xx >= 0 && xx < N) { s += src[y * N + xx]; c++; } }
    tmp[y * N + x] = s / c;
  }
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let s = 0, c = 0;
    for (let k = -r; k <= r; k++) { const yy = y + k; if (yy >= 0 && yy < N) { s += tmp[yy * N + x]; c++; } }
    out[y * N + x] = s / c;
  }
  return out;
}
const Hs = boxBlur(boxBlur(H, 3), 3);

// gradients (dh/dx east, dh/dz south), meters per meter
const GX = new Float32Array(N * N), GZ = new Float32Array(N * N);
const gradTexData = new Uint16Array(N * N * 4);
const toHalf = THREE.DataUtils.toHalfFloat;
for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
  const xl = Math.max(x - 1, 0), xr = Math.min(x + 1, N - 1), yu = Math.max(y - 1, 0), yd = Math.min(y + 1, N - 1);
  const i = y * N + x;
  const gx = (H[y * N + xr] - H[y * N + xl]) / ((xr - xl) * DX);
  const gz = (H[yd * N + x] - H[yu * N + x]) / ((yd - yu) * DX);
  const sx = (Hs[y * N + xr] - Hs[y * N + xl]) / ((xr - xl) * DX);
  const sz = (Hs[yd * N + x] - Hs[yu * N + x]) / ((yd - yu) * DX);
  GX[i] = gx; GZ[i] = gz;
  gradTexData[i * 4] = toHalf(gx); gradTexData[i * 4 + 1] = toHalf(gz);
  gradTexData[i * 4 + 2] = toHalf(sx); gradTexData[i * 4 + 3] = toHalf(sz);
}
// plan curvature (Laplacian of smoothed heights), normalised by its std-dev: + = convex ridge/knob, − = hollow
const curvData = new Uint16Array(N * N);
const CURV = new Float32Array(N * N);
{
  let sq = 0;
  for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
    const i = y * N + x;
    const lap = Hs[i - 1] + Hs[i + 1] + Hs[i - N] + Hs[i + N] - 4 * Hs[i];
    CURV[i] = -lap; sq += lap * lap;
  }
  const sd = Math.sqrt(sq / (N * N)) || 1;
  for (let i = 0; i < N * N; i++) { CURV[i] = Math.max(-3, Math.min(3, CURV[i] / sd)); curvData[i] = toHalf(CURV[i]); }
}
const heightTexData = new Uint16Array(N * N);
for (let i = 0; i < N * N; i++) heightTexData[i] = toHalf(H[i] - BASE);

function dataTex(data, format, type, filter) {
  const t = new THREE.DataTexture(data, N, N, format, type);
  t.minFilter = t.magFilter = filter; t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
  t.needsUpdate = true; return t;
}
const heightTex = dataTex(heightTexData, THREE.RedFormat, THREE.HalfFloatType, THREE.LinearFilter);
const gradTex = dataTex(gradTexData, THREE.RGBAFormat, THREE.HalfFloatType, THREE.LinearFilter);
const curvTex = dataTex(curvData, THREE.RedFormat, THREE.HalfFloatType, THREE.LinearFilter);

// Snow is tracked per elevation band: 256 bands between E_MIN and E_MAX (inches of new snow).
const NB = 256;
const bands = new Float32Array(NB);
const bandTex = new THREE.DataTexture(bands, NB, 1, THREE.RedFormat, THREE.FloatType);
bandTex.minFilter = bandTex.magFilter = THREE.NearestFilter; bandTex.needsUpdate = true;
const bandElev = i => E_MIN + (E_MAX - E_MIN) * i / (NB - 1);
// orographic enhancement: summit gauge receives 100% of the requested amount, valleys less
const oro = e => 0.5 + 0.5 * Math.pow((e - E_MIN) / (E_MAX - E_MIN), 0.9);
function bandDepthAt(e) {
  const f = Math.min(Math.max((e - E_MIN) / (E_MAX - E_MIN), 0), 1) * (NB - 1);
  const i = Math.floor(f), j = Math.min(i + 1, NB - 1), t = f - i;
  return bands[i] * (1 - t) + bands[j] * t;
}

// =====================================================================
// Renderer / scene
// =====================================================================
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
if (!renderer.capabilities.isWebGL2) { document.getElementById('loading').textContent = 'This simulation needs WebGL 2.'; throw new Error('WebGL2'); }
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.82;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 400);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true; controls.dampingFactor = 0.08;
controls.minDistance = 1.2; controls.maxDistance = 48;
controls.maxPolarAngle = Math.PI * 0.49;
controls.screenSpacePanning = false;
controls.keyPanSpeed = 20;
controls.listenToKeyEvents(canvas);   // arrow keys pan only when the 3D view has focus

const exag = 1;                        // true relief

// ---------------- shared GLSL ----------------
const GLSL_COMMON = /* glsl */`
  const float EXT = ${EXT.toFixed(4)};
  const float HALF = ${HALF.toFixed(4)};
  const float NTEX = ${N.toFixed(1)};
  const float BASE_M = ${BASE.toFixed(1)};
  vec2 demUV(vec2 xz) { return ((xz + HALF) / EXT) * ((NTEX - 1.0) / NTEX) + 0.5 / NTEX; }
  vec2 rtUV(vec2 xz) { return (xz + HALF) / EXT; }
  float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
  vec2 hash22(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy) * 2.0 - 1.0; }
  // gradient noise (quintic) remapped to 0..1 — no grid-aligned blockiness when magnified
  float vnoise(vec2 p) {
    p = mat2(0.8, -0.6, 0.6, 0.8) * p + 17.0;
    vec2 i = floor(p), f = fract(p); vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = dot(hash22(i), f), b = dot(hash22(i + vec2(1,0)), f - vec2(1,0));
    float c = dot(hash22(i + vec2(0,1)), f - vec2(0,1)), d = dot(hash22(i + vec2(1,1)), f - vec2(1,1));
    return clamp(0.5 + 0.9 * mix(mix(a, b, u.x), mix(c, d, u.x), u.y), 0.0, 1.0);
  }
  // horizon colour: warm only toward the sun's azimuth, cool elsewhere
  vec3 horizonCol(vec3 d, vec3 sun, vec3 hor, vec3 horSun) {
    float w = max(dot(normalize(d.xz + 1e-5), normalize(sun.xz + 1e-5)), 0.0);
    return mix(hor, horSun, w * w * w);
  }
  float fbm(vec2 p) { float s = 0.0, a = 0.5; mat2 m = mat2(1.6, 1.2, -1.2, 1.6);
    for (int i = 0; i < 5; i++) { s += a * vnoise(p); p = m * p; a *= 0.5; } return s / 0.97; }
`;

// =====================================================================
// Ray-traced lighting passes (heightfield ray marching on the GPU)
// =====================================================================
const passCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const passScene = new THREE.Scene();
const passQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
passScene.add(passQuad);
const PASS_VERT = `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
function makeRT(size) {
  return new THREE.WebGLRenderTarget(size, size, { type: THREE.UnsignedByteType, format: THREE.RGBAFormat,
    minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false });
}
const shadowRT = makeRT(2048);
const aoRT = makeRT(512);

const shadowPass = new THREE.ShaderMaterial({
  uniforms: { uH: { value: heightTex }, uSun: { value: new THREE.Vector3(0, 1, 0) }, uExag: { value: exag }, uMaxH: { value: 0 } },
  vertexShader: PASS_VERT,
  fragmentShader: GLSL_COMMON + /* glsl */`
    uniform sampler2D uH; uniform vec3 uSun; uniform float uExag, uMaxH; varying vec2 vUv;
    float Ht(vec2 xz) { return texture2D(uH, demUV(xz)).r * uExag; }
    void main() {
      vec2 xz = vUv * EXT - HALF;
      float h0 = Ht(xz) + 1.5;
      vec2 d = normalize(uSun.xz + 1e-6);
      float tanE = uSun.y / max(length(uSun.xz), 1e-4);
      const float TAN_PEN = 0.022;          // ~1.3 deg penumbra (sun disc + atmospheric blur)
      float vis = 1.0, t = 12.0;
      for (int i = 0; i < 140; i++) {
        vec2 p = xz + d * (t / 1000.0);
        if (abs(p.x) > HALF || abs(p.y) > HALF) break;
        float hr = h0 + t * tanE;
        if (hr > uMaxH) break;
        float ht = Ht(p);
        vis = min(vis, 0.5 + 0.5 * (hr - ht) / (t * TAN_PEN));
        if (vis <= 0.0) break;
        t = t * 1.035 + 6.0;
      }
      vis = clamp(vis, 0.0, 1.0);
      gl_FragColor = vec4(vis * vis * (3.0 - 2.0 * vis), 0.0, 0.0, 1.0);
    }`
});

const aoPass = new THREE.ShaderMaterial({
  uniforms: { uH: { value: heightTex }, uExag: { value: exag } },
  vertexShader: PASS_VERT,
  fragmentShader: GLSL_COMMON + /* glsl */`
    uniform sampler2D uH; uniform float uExag; varying vec2 vUv;
    float Ht(vec2 xz) { return texture2D(uH, demUV(xz)).r * uExag; }
    void main() {
      vec2 xz = vUv * EXT - HALF;
      float h0 = Ht(xz);
      float occ = 0.0, jitter = hash12(vUv * 913.0);
      const int DIRS = 20;
      for (int k = 0; k < DIRS; k++) {
        float a = (float(k) + jitter) * 6.2831853 / float(DIRS);
        vec2 d = vec2(cos(a), sin(a));
        float maxS = 0.0, t = 25.0;
        for (int i = 0; i < 26; i++) {
          vec2 p = xz + d * (t / 1000.0);
          p = clamp(p, -HALF, HALF);
          float dh = Ht(p) - h0;
          maxS = max(maxS, dh / sqrt(dh * dh + t * t));
          t *= 1.2;
        }
        occ += maxS;
      }
      float ao = 1.0 - occ / float(DIRS);
      gl_FragColor = vec4(ao, 0.0, 0.0, 1.0);
    }`
});

function runPass(mat, rt) {
  passQuad.material = mat;
  renderer.setRenderTarget(rt);
  renderer.render(passScene, passCam);
  renderer.setRenderTarget(null);
}

// =====================================================================
// Sky / atmosphere
// =====================================================================
const atmo = {
  sunDir: new THREE.Vector3(), sunColor: new THREE.Color(), zenith: new THREE.Color(), horizon: new THREE.Color(), horizonSun: new THREE.Color(),
  fog: new THREE.Color(), overcast: 0, sunEl: 0
};
function lerpC(a, b, t) { return new THREE.Color().copy(a).lerp(b, t); }
let sunDeclination = -20.5;                // degrees; set from today's date by the mountain page
function updateAtmosphere(hours, overcast) {
  // Solar geometry for 44.27N: hours = local apparent solar time, declination from the date
  const lat = THREE.MathUtils.degToRad(LAT0), dec = THREE.MathUtils.degToRad(sunDeclination);
  const ha = THREE.MathUtils.degToRad(15 * (hours - 12));
  const sinEl = Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(ha);
  const el = Math.asin(sinEl);
  const az = Math.atan2(-Math.sin(ha), Math.tan(dec) * Math.cos(lat) - Math.sin(lat) * Math.cos(ha)); // from north, clockwise
  const elL = Math.max(el, THREE.MathUtils.degToRad(1.5));
  atmo.sunDir.set(Math.sin(az) * Math.cos(elL), Math.sin(elL), -Math.cos(az) * Math.cos(elL)).normalize();
  atmo.sunEl = el;
  const day = THREE.MathUtils.smoothstep(THREE.MathUtils.radToDeg(el), 0, 22);
  const clearZen = lerpC(new THREE.Color(0.10, 0.16, 0.34), new THREE.Color(0.08, 0.24, 0.62), day);
  const dayHor = new THREE.Color(0.56, 0.68, 0.84);
  const clearHor = lerpC(new THREE.Color(0.50, 0.55, 0.70), dayHor, day);        // away from the sun
  const clearHorSun = lerpC(new THREE.Color(0.98, 0.64, 0.40), new THREE.Color(0.68, 0.74, 0.84), day);
  const grey = new THREE.Color(0.50, 0.53, 0.57).multiplyScalar(0.55 + 0.45 * day);
  const greyHor = new THREE.Color(0.62, 0.64, 0.67).multiplyScalar(0.55 + 0.45 * day);
  atmo.zenith.copy(clearZen).lerp(grey, overcast);
  atmo.horizon.copy(clearHor).lerp(greyHor, overcast);
  atmo.horizonSun.copy(clearHorSun).lerp(greyHor, overcast);
  atmo.sunColor.copy(lerpC(new THREE.Color(1.0, 0.55, 0.30), new THREE.Color(1.0, 0.93, 0.84), day))
    .multiplyScalar(3.1 * (1 - 0.82 * overcast) * THREE.MathUtils.smoothstep(THREE.MathUtils.radToDeg(el), -1, 4));
  atmo.fog.copy(atmo.horizon);
  atmo.overcast = overcast;
}

const skyMat = new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false,
  uniforms: { uSun: { value: atmo.sunDir }, uZen: { value: atmo.zenith }, uHor: { value: atmo.horizon }, uHorSun: { value: atmo.horizonSun },
    uSunCol: { value: atmo.sunColor }, uOver: { value: 0 } },
  vertexShader: `varying vec3 vDir; void main(){ vDir = position; vec4 p = projectionMatrix * modelViewMatrix * vec4(position,1.0); gl_Position = p.xyww; }`,
  fragmentShader: GLSL_COMMON + /* glsl */`
    uniform vec3 uSun, uZen, uHor, uHorSun, uSunCol; uniform float uOver; varying vec3 vDir;
    void main() {
      vec3 d = normalize(vDir);
      float h = max(d.y, 0.0);
      vec3 hor = horizonCol(d, uSun, uHor, uHorSun);
      vec3 col = mix(hor, uZen, 1.0 - exp(-h * 4.5));
      col = mix(col, hor * 0.78, smoothstep(0.0, -0.12, d.y));        // below-horizon haze, soft transition
      float mu = max(dot(d, uSun), 0.0);
      col += uSunCol * (0.035 * pow(mu, 8.0) + 0.12 * pow(mu, 64.0)) * (1.0 - uOver);
      col += uSunCol * smoothstep(0.9993, 0.9997, mu) * 6.0 * (1.0 - uOver);   // sun disc
      gl_FragColor = vec4(col, 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`
});
const sky = new THREE.Mesh(new THREE.SphereGeometry(300, 48, 24), skyMat);
sky.frustumCulled = false; sky.renderOrder = -1;
scene.add(sky);

// =====================================================================
// Terrain mesh
// =====================================================================
const terrainGeo = new THREE.PlaneGeometry(EXT, EXT, N - 1, N - 1);
terrainGeo.rotateX(-Math.PI / 2);   // row 0 → z = -HALF (north), matches DEM row order
const posAttr = terrainGeo.attributes.position;

const terrainUniforms = {
  uGrad: { value: gradTex }, uCurv: { value: curvTex }, uSnowVis: { value: 10 }, uShadow: { value: shadowRT.texture }, uAO: { value: aoRT.texture }, uBands: { value: bandTex },
  uEMin: { value: E_MIN }, uEMax: { value: E_MAX }, uExag: { value: exag },
  uSunDir: { value: atmo.sunDir }, uSunCol: { value: atmo.sunColor }, uZen: { value: atmo.zenith }, uHor: { value: atmo.horizon }, uHorSun: { value: atmo.horizonSun },
  uFogCol: { value: atmo.fog }, uFogDen: { value: 0.012 }, uOver: { value: 0 }, uTime: { value: 0 }
};
const SNOW_GLSL = /* glsl */`
  uniform sampler2D uGrad, uCurv, uAO, uBands;
  uniform float uEMin, uEMax, uExag, uSnowVis;
  float bandDepth(float e) {
    float f = clamp((e - uEMin) / (uEMax - uEMin), 0.0, 1.0) * 255.0;
    int i = int(floor(f)); int j = min(i + 1, 255);
    return mix(texelFetch(uBands, ivec2(i, 0), 0).r, texelFetch(uBands, ivec2(j, 0), 0).r, fract(f));
  }
  // redistribution of the band depth D by wind (lee loading, ridge scouring), terrain shelter and slope shedding
  float snowFactor(vec2 grad, float ao, float curv, float e, float D, float nLarge) {
    float slope = length(grad);
    vec2 downhill = slope > 1e-4 ? -grad / slope : vec2(0.0);
    float lee = dot(downhill, normalize(vec2(0.82, 0.42)));     // prevailing WNW wind → loads ESE-facing ravines
    float windF = (1.0 + 0.45 * lee * smoothstep(0.05, 0.4, slope)) * mix(1.3, 0.9, smoothstep(0.6, 0.95, ao)) * (0.85 + 0.3 * nLarge);
    windF *= 1.0 - 0.12 * clamp(curv, -1.5, 1.5);                 // knobs scoured, hollows filled
    windF = max(windF, mix(0.4, 0.9, smoothstep(1450.0, 1650.0, e)));   // rime & wind-pack keep the summit cone white
    float shed = 1.0 - 0.88 * smoothstep(0.85 + D / 40.0, 1.7 + D / 30.0, slope);   // steep rock sheds, until buried
    return windF * shed;
  }
`;
const terrainMat = new THREE.ShaderMaterial({
  uniforms: terrainUniforms,
  vertexShader: GLSL_COMMON + SNOW_GLSL + /* glsl */`
    varying vec3 vWorld;
    varying float vBareY;
    void main() {
      vec4 w = modelMatrix * vec4(position, 1.0);
      vBareY = w.y;
      // raise the surface by the snowpack (drawn ×uSnowVis so metre-scale depth reads at mountain scale)
      float e = w.y / uExag * 1000.0 + BASE_M;
      float D = bandDepth(e);
      if (D > 0.0) {
        vec2 grad = texture2D(uGrad, demUV(w.xz)).xy;
        float ao = texture2D(uAO, rtUV(w.xz)).r, curv = texture2D(uCurv, demUV(w.xz)).r;
        float dep = D * snowFactor(grad, ao, curv, e, D, 0.5);
        float openGround = mix(0.25, 1.0, smoothstep(1350.0, 1450.0, e));
        w.y += dep * 0.0254 * uSnowVis * openGround * uExag / 1000.0;
      }
      vWorld = w.xyz;
      gl_Position = projectionMatrix * viewMatrix * w;
    }`,
  fragmentShader: GLSL_COMMON + SNOW_GLSL + /* glsl */`
    uniform sampler2D uShadow;
    uniform float uFogDen, uOver, uTime;
    uniform vec3 uSunDir, uSunCol, uZen, uHor, uHorSun, uFogCol;
    varying vec3 vWorld;
    varying float vBareY;

    void main() {
      vec2 xz = vWorld.xz;
      vec2 uvD = demUV(xz), uvR = rtUV(xz);
      float e = vBareY / uExag * 1000.0 + BASE_M;          // bare-ground elevation (m)
      float curv = texture2D(uCurv, uvD).r;
      vec4 g = texture2D(uGrad, uvD);
      vec2 grad = g.xy;
      float slope = length(grad);                           // tan(slope angle), true scale
      vec2 wm = xz * 1000.0;                                // meters
      float dist = length(cameraPosition - vWorld);
      float foot = dist * 0.9;                              // ≈ metres per pixel at this distance
      float fade11 = 1.0 - smoothstep(3.0, 9.0, foot);      // band-limit fine noise → no shimmer / mosaic
      float fade4 = 1.0 - smoothstep(1.2, 3.5, foot);
      float nLarge = fbm(wm / 520.0);
      float nMid = vnoise(wm / 60.0);
      float nFine = mix(0.5, vnoise(wm / 11.0), fade11) * 0.6 + mix(0.5, vnoise(wm / 4.3), fade4) * 0.4;
      float ao = texture2D(uAO, uvR).r;

      // ---------------- land cover (late autumn, leaf-off) ----------------
      float treeline = 1390.0 + (nLarge - 0.5) * 220.0 + (0.85 - ao) * 250.0;     // sheltered ravines hold trees higher
      float forest = 1.0 - smoothstep(treeline - 45.0, treeline + 35.0, e);
      forest *= 1.0 - smoothstep(0.85, 1.35, slope);                               // cliffs & headwalls are bare
      float krumm = smoothstep(treeline - 180.0, treeline - 10.0, e);             // stunted fir near the line
      float hardwood = 1.0 - smoothstep(720.0, 980.0, e + (nLarge - 0.5) * 260.0);
      float alpineZ = smoothstep(1450.0, 1650.0, e);
      float rock = clamp(smoothstep(0.45, 1.0, slope) + smoothstep(1500.0, 1800.0, e) * (0.25 + 0.45 * nMid)
                         + alpineZ * (smoothstep(0.2, 1.4, curv) * 0.6 - smoothstep(-0.2, -1.2, curv) * 0.4), 0.0, 1.0);

      vec3 conifer = vec3(0.026, 0.036, 0.028) * (0.75 + 0.5 * nFine);
      vec3 krummC  = vec3(0.036, 0.042, 0.030) * (0.8 + 0.4 * nFine);
      vec3 hwood   = mix(vec3(0.060, 0.052, 0.045), vec3(0.072, 0.060, 0.050), nMid) * (0.85 + 0.3 * nFine);
      float hemlock = smoothstep(0.60, 0.78, nMid * 0.6 + nFine * 0.4) * mix(0.35, 1.0, fade11);
      hwood = mix(hwood, conifer, hemlock);                                        // scattered hemlock/spruce
      float coniferous = (1.0 - hardwood) + hardwood * hemlock;
      vec3 canopyC = mix(mix(conifer, krummC, krumm), hwood, hardwood);
      vec3 tundra  = mix(vec3(0.085, 0.075, 0.050), vec3(0.100, 0.088, 0.058), nMid);
      vec3 rockC   = vec3(0.075, 0.078, 0.080) * (0.86 + 0.28 * nFine);
      vec3 alpine  = mix(tundra, rockC, rock);
      vec3 ground  = mix(alpine, canopyC, forest);

      // ---------------- snow cover ----------------
      float D = bandDepth(e);
      float depth = D * snowFactor(grad, ao, curv, e, D, nLarge);
      forest *= 1.0 - krumm * smoothstep(30.0, 90.0, depth) * 0.85;   // krummholz disappears under deep snow
      float patchT = nMid * 0.35 + nFine * 0.3;
      // open ground (tundra / rock / clearings): boulder fields & ribs need real depth before they bury
      float rib = smoothstep(0.6, 1.2, curv) * smoothstep(0.55, 1.0, slope);
      float needOpen = mix(mix(3.5, 6.0, rock), 30.0, rib);
      float covOpen = smoothstep(patchT * 0.8, patchT * 0.8 + 0.55, depth / needOpen);
      // forest = sky-view gaps (snowy floor) + canopy (dark needles, partially snow-loaded, self-shadowed)
      float covFloor = smoothstep(patchT * 0.8, patchT * 0.8 + 0.55, depth / 3.0);
      float gap = mix(mix(0.05, 0.18, krumm), 0.13, hardwood * (1.0 - hemlock));
      float loadN = mix(mix(0.10, 0.45, smoothstep(3.0, 30.0, depth)) + 0.2 * smoothstep(30.0, 90.0, depth),
                        mix(0.10, 0.35, smoothstep(3.0, 24.0, depth)) + 0.15 * smoothstep(24.0, 80.0, depth), 1.0 - coniferous);
      loadN *= smoothstep(0.3, 2.0, depth);
      float cov = mix(covOpen, gap * covFloor + (1.0 - gap) * loadN * 0.3, forest);   // "whiteness" for spec & normals
      // normals: fine terrain → smoothed "blanket" as snow deepens (open ground only)
      vec3 Nf = normalize(vec3(-grad.x * uExag, 1.0, -grad.y * uExag));
      vec3 Ns = normalize(vec3(-g.z * uExag, 1.0, -g.w * uExag));
      float blanket = covOpen * smoothstep(3.0, 100.0, depth) * (1.0 - forest);
      vec3 N = normalize(mix(Nf, Ns, blanket * 0.6));
      // wind-sculpted drifts / sastrugi on open snow (elongated along the WNW wind)
      vec2 wr = mat2(0.89, 0.46, -0.46, 0.89) * wm;
      vec2 sg = vec2(vnoise(wr * vec2(1.0 / 90.0, 1.0 / 30.0)), vnoise(wr * vec2(1.0 / 90.0, 1.0 / 30.0) + 9.1)) - 0.5;
      N = normalize(N + vec3(sg.x, 0.0, sg.y) * 0.16 * covOpen * smoothstep(2.0, 20.0, depth) * (1.0 - forest));
      // micro relief (band-limited)
      vec2 mb = vec2(vnoise(wm / 7.0 + 3.1), vnoise(wm / 7.0 - 5.7)) - 0.5;
      N = normalize(N + vec3(mb.x, 0.0, mb.y) * mix(0.28, 0.06, cov) * fade11);

      vec3 snowAlb = vec3(0.86, 0.89, 0.93) * (0.95 + 0.05 * nFine);
      vec3 alpineAlb = mix(alpine, snowAlb, covOpen);
      vec3 floorAlb = mix(vec3(0.05, 0.045, 0.04), snowAlb, covFloor);
      vec3 canopyAlb = mix(canopyC, vec3(0.22, 0.23, 0.245) * (0.8 + 0.4 * nFine), loadN) * mix(1.0, 0.55, smoothstep(0.0, 2.0, depth));
      vec3 forestAlb = mix(canopyAlb, floorAlb, gap) * 0.87;
      vec3 albedo = mix(alpineAlb, forestAlb, forest);

      // ---------------- lighting ----------------
      vec3 L = normalize(uSunDir);
      float sh = texture2D(uShadow, uvR).r;
      sh = mix(sh, 1.0, uOver * 0.9);
      float ndl = max(dot(N, L), 0.0);
      vec3 V = normalize(cameraPosition - vWorld);
      vec3 sun = uSunCol * ndl * sh;
      vec3 skyAmb = mix(uHor, uZen, 0.55 + 0.45 * N.y) * (0.55 + 0.45 * N.y);
      skyAmb = mix(skyAmb, vec3(dot(skyAmb, vec3(0.333))), 0.65 * cov);  // tame royal-blue shade on snow
      vec3 amb = skyAmb * ao * mix(0.95, 1.35, uOver) * mix(1.0, 0.7, forest);   // canopy self-shading
      amb += uSunCol * 0.05 * cov * (1.0 - 0.5 * N.y);                   // snow-to-snow interreflection fills shade
      vec3 bounce = vec3(0.35, 0.36, 0.38) * (1.0 - N.y) * 0.25 * (0.15 + 0.85 * cov);
      vec3 col = albedo * (sun + amb + bounce * uSunCol.r * 0.3);

      // snow specular + sparkle
      vec3 Hh = normalize(L + V);
      float ndh = max(dot(N, Hh), 0.0);
      float fres = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
      col += uSunCol * sh * cov * (pow(ndh, 24.0) * 0.06 + fres * 0.05);
      float sp = hash12(floor(wm / 3.0) + floor(uTime * 0.0));
      col += uSunCol * sh * cov * step(0.9965, sp) * pow(ndh, 6.0) * 0.8 * (1.0 - uOver);

      // aerial perspective
      float fog = 1.0 - exp(-dist * uFogDen);
      col = mix(col, horizonCol(-V, uSunDir, uHor, uHorSun) * 0.85, fog);

      gl_FragColor = vec4(col, 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`
});
const terrain = new THREE.Mesh(terrainGeo, terrainMat);
terrain.frustumCulled = false;
scene.add(terrain);

// ---------------- diorama skirt + plinth ----------------
const SKIRT_BOTTOM = -0.32;
const skirtGeo = new THREE.BufferGeometry();
{
  const pos = [], nor = [], idx = [];
  const sides = [
    { f: i => [i, 0], n: [0, 0, -1] },            // north
    { f: i => [N - 1, i], n: [1, 0, 0] },          // east
    { f: i => [N - 1 - i, N - 1], n: [0, 0, 1] },  // south
    { f: i => [0, N - 1 - i], n: [-1, 0, 0] },     // west
  ];
  for (const s of sides) {
    const start = pos.length / 3;
    for (let i = 0; i < N; i++) {
      const [c, r] = s.f(i);
      const x = -HALF + c * EXT / (N - 1), z = -HALF + r * EXT / (N - 1);
      pos.push(x, 0, z, x, SKIRT_BOTTOM, z);
      nor.push(...s.n, ...s.n);
    }
    for (let i = 0; i < N - 1; i++) {
      const a = start + i * 2, b = a + 1, c2 = a + 2, d = a + 3;
      idx.push(a, b, c2, b, d, c2);
    }
  }
  skirtGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  skirtGeo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  skirtGeo.setIndex(idx);
  skirtGeo.userData.sides = sides;
}
skirtGeo.setAttribute('aBareTop', new THREE.Float32BufferAttribute(new Float32Array(skirtGeo.attributes.position.count), 1));
skirtGeo.setAttribute('aIsTop', new THREE.Float32BufferAttribute(
  Float32Array.from({ length: skirtGeo.attributes.position.count }, (_, k) => (k % 2 === 0 ? 1 : 0)), 1));
const skirtMat = new THREE.ShaderMaterial({
  uniforms: terrainUniforms,
  side: THREE.DoubleSide,
  vertexShader: GLSL_COMMON + SNOW_GLSL + /* glsl */`
    attribute float aBareTop, aIsTop;
    varying vec3 vW; varying vec3 vN; varying float vBareTop;
    void main(){
      vec4 w = modelMatrix * vec4(position, 1.0);
      // top edge follows the snow-raised terrain surface exactly (same formula as the terrain vertex shader)
      float e = aBareTop / uExag * 1000.0 + BASE_M;
      float D = bandDepth(e);
      if (aIsTop > 0.5 && D > 0.0) {
        vec2 grad = texture2D(uGrad, demUV(w.xz)).xy;
        float ao = texture2D(uAO, rtUV(w.xz)).r, curv = texture2D(uCurv, demUV(w.xz)).r;
        float openGround = mix(0.25, 1.0, smoothstep(1350.0, 1450.0, e));
        w.y += D * snowFactor(grad, ao, curv, e, D, 0.5) * 0.0254 * uSnowVis * openGround * uExag / 1000.0;
      }
      vW = w.xyz; vN = normal; vBareTop = aBareTop;
      gl_Position = projectionMatrix * viewMatrix * w;
    }`,
  fragmentShader: GLSL_COMMON + /* glsl */`
    uniform vec3 uSunDir, uSunCol, uZen, uHor, uHorSun; uniform float uFogDen, uOver;
    varying vec3 vW; varying vec3 vN; varying float vBareTop;
    void main(){
      float along = vW.x + vW.z;
      float strata = fbm(vec2(along * 2.2, vW.y * 30.0));
      float grain = vnoise(vec2(along * 40.0, vW.y * 55.0));
      vec3 granite = mix(vec3(0.070, 0.066, 0.062), vec3(0.120, 0.114, 0.106), strata) * (0.88 + 0.24 * grain);
      float soilBand = smoothstep(vBareTop - 0.035, vBareTop - 0.008, vW.y);
      vec3 alb = mix(granite, vec3(0.045, 0.034, 0.024), soilBand);          // thin organic soil under the surface
      float snowBand = step(vBareTop + 0.0005, vW.y);                          // snowpack cross-section
      alb = mix(alb, vec3(0.80, 0.84, 0.90), snowBand);
      vec3 n = normalize(vN);
      vec3 amb = mix(vec3(0.30, 0.31, 0.33), mix(uHor, uZen, 0.5) * 0.6, 0.35);
      vec3 col = alb * (uSunCol * max(dot(n, uSunDir), 0.0) * (1.0 - 0.8 * uOver) + amb);
      float fog = 1.0 - exp(-length(cameraPosition - vW) * uFogDen);
      col = mix(col, horizonCol(normalize(vW - cameraPosition), uSunDir, uHor, uHorSun) * 0.85, fog);
      gl_FragColor = vec4(col, 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`
});
const skirt = new THREE.Mesh(skirtGeo, skirtMat);
skirt.frustumCulled = false;
scene.add(skirt);

const plinth = new THREE.Mesh(
  new THREE.BoxGeometry(EXT + 0.5, 0.26, EXT + 0.5),
  new THREE.MeshStandardMaterial({ color: 0x15181c, roughness: 0.55, metalness: 0.1 })
);
plinth.position.y = SKIRT_BOTTOM - 0.13;
scene.add(plinth);
const hemi = new THREE.HemisphereLight(0xbfd4ee, 0x202020, 0.9);
const dirLight = new THREE.DirectionalLight(0xffffff, 1.5);
scene.add(hemi, dirLight);

function applyExaggeration() {
  const k = exag / 1000;
  for (let i = 0; i < N * N; i++) posAttr.setY(i, (H[i] - BASE) * k);
  posAttr.needsUpdate = true;
  terrainGeo.computeBoundingSphere();
  const sp = skirtGeo.attributes.position, bt = skirtGeo.attributes.aBareTop; const sides = skirtGeo.userData.sides;
  let v = 0;
  for (const s of sides) for (let i = 0; i < N; i++) {
    const [c, r] = s.f(i), y = (H[r * N + c] - BASE) * k;
    sp.setY(v, y); bt.setX(v, y); bt.setX(v + 1, y); v += 2;
  }
  sp.needsUpdate = true; bt.needsUpdate = true;
  terrainUniforms.uExag.value = exag;
  shadowPass.uniforms.uExag.value = exag; aoPass.uniforms.uExag.value = exag;
  shadowPass.uniforms.uMaxH.value = (E_MAX - BASE) * exag + 5;
  flakeUniforms.uExag.value = exag; flakeUniforms.uTop.value = (E_MAX - BASE) * k + 1.4;
  for (const c of clouds) c.position.y = (E_MAX - BASE) * k + c.userData.h;
  runPass(aoPass, aoRT);
  lightingDirty = true;
  placeLabels();
}

// =====================================================================
// Falling snow particles
// =====================================================================
const FLAKES = 13200;                  // all of them fall while the snow piles up, about half on a snowy day after that
const flakeGeo = new THREE.BufferGeometry();
{
  const seeds = new Float32Array(FLAKES * 4);
  for (let i = 0; i < FLAKES * 4; i++) seeds[i] = Math.random();
  flakeGeo.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 4));
  flakeGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(FLAKES * 3), 3));
}
const flakeUniforms = {
  uTime: { value: 0 }, uExag: { value: exag }, uTop: { value: 3 }, uFront: { value: 99999 }, uIntensity: { value: 0 },
  uH: { value: heightTex }, uWind: { value: new THREE.Vector2(0.06, 0.02) }, uPix: { value: renderer.getPixelRatio() },
  uLight: { value: new THREE.Color(1, 1, 1) }
};
const flakeMat = new THREE.ShaderMaterial({
  uniforms: flakeUniforms, transparent: true, depthWrite: false,
  vertexShader: GLSL_COMMON + /* glsl */`
    attribute vec4 aSeed;
    uniform float uTime, uExag, uTop, uFront, uIntensity, uPix; uniform vec2 uWind; uniform sampler2D uH;
    varying float vA;
    void main() {
      float fall = 0.16 + 0.10 * aSeed.w;                         // stylised km/s so motion reads at mountain scale
      float span = uTop + 0.3;
      float y = uTop - mod(aSeed.y * span + uTime * fall, span);
      float sway = sin(uTime * (0.8 + aSeed.z) + aSeed.w * 40.0) * 0.05;
      vec2 xz = mod(aSeed.xz * EXT + uWind * uTime + vec2(sway, -sway * 0.6), EXT) - HALF;
      float th = texture2D(uH, demUV(xz)).r;
      float ty = th / 1000.0 * uExag;
      float e = th + BASE_M;
      float front = smoothstep(uFront - 220.0, uFront + 20.0, e);   // storm spreads down from the summit
      float above = step(ty, y);
      float on = step(fract(aSeed.w * 7.31 + aSeed.y * 3.17), uIntensity);   // not aSeed.z: that is also the flake's north-south position
      vA = front * above * on * smoothstep(uTop, uTop - 0.4, y);
      vec4 mv = modelViewMatrix * vec4(xz.x, y, xz.y, 1.0);
      float d = -mv.z;
      vA *= smoothstep(45.0, 8.0, d);
      gl_PointSize = uPix * clamp(18.0 / d, 1.7, 6.5) * (0.75 + 0.5 * aSeed.w);
      gl_Position = projectionMatrix * mv;
      if (vA < 0.001) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    }`,
  fragmentShader: /* glsl */`
    uniform vec3 uLight; varying float vA;
    void main() {
      float r = length(gl_PointCoord - 0.5);
      float a = smoothstep(0.5, 0.15, r) * vA * 0.85;
      if (a < 0.01) discard;
      gl_FragColor = vec4(uLight, a);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`
});
const flakes = new THREE.Points(flakeGeo, flakeMat);
flakes.frustumCulled = false;
scene.add(flakes);

// ---------------- storm clouds: three stacked, drifting layers hugging the summit ----------------
const cloudUniforms = { uTime: { value: 0 }, uAmt: { value: 0 }, uFrontR: { value: 0 }, uCol: { value: new THREE.Color() },
  uSunCol: { value: atmo.sunColor } };
const CLOUD_LAYERS = [0.10, 0.28, 0.50];     // km above the summit
const cloudMat = i => new THREE.ShaderMaterial({
  uniforms: { ...cloudUniforms, uLayer: { value: i } }, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  vertexShader: `varying vec3 vW; void main(){ vec4 w = modelMatrix*vec4(position,1.0); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`,
  fragmentShader: GLSL_COMMON + /* glsl */`
    uniform float uTime, uAmt, uFrontR, uLayer; uniform vec3 uCol, uSunCol; varying vec3 vW;
    void main(){
      vec2 p = vW.xz + vec2(uLayer * 3.7, -uLayer * 2.1);
      vec2 drift = vec2(-uTime * (0.025 + 0.012 * uLayer), uTime * 0.008);
      float n = fbm(p * (0.42 - 0.08 * uLayer) + drift);
      float d = fbm(p * 1.3 + drift * 1.6 + 7.0);
      n = smoothstep(0.40 - 0.05 * uLayer, 0.78, n * 0.8 + d * 0.25);
      float r = length(p - vec2(uLayer * 3.7, -uLayer * 2.1));
      float mask = smoothstep(uFrontR + 2.0, uFrontR - 1.0, r) * smoothstep(HALF + 0.3, HALF - 1.2, max(abs(vW.x), abs(vW.z)));
      float camAbove = smoothstep(-0.1, 0.6, cameraPosition.y - vW.y);
      float a = n * mask * uAmt * mix(0.46, 0.38, camAbove) * (1.0 - 0.18 * uLayer);
      if (a < 0.003) discard;
      // lit tops seen from above, grey bases from below; thicker parts darker
      vec3 col = mix(uCol * (0.62 - 0.25 * n), uCol * 1.05 + uSunCol * 0.04, camAbove);
      gl_FragColor = vec4(col, a);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`
});
const clouds = CLOUD_LAYERS.map((h, i) => {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(EXT * 1.05, EXT * 1.05).rotateX(-Math.PI / 2), cloudMat(i));
  m.frustumCulled = false; m.renderOrder = 3 + (2 - i); m.userData.h = h; scene.add(m); return m;
});

// =====================================================================
// Heightfield helpers (CPU) — sampling, ray casting, labels
// =====================================================================
function heightAtXZ(x, z) {   // meters
  const fx = (x + HALF) / EXT * (N - 1), fz = (z + HALF) / EXT * (N - 1);
  if (fx < 0 || fz < 0 || fx > N - 1 || fz > N - 1) return null;
  const x0 = Math.min(Math.floor(fx), N - 2), z0 = Math.min(Math.floor(fz), N - 2), tx = fx - x0, tz = fz - z0;
  const a = H[z0 * N + x0], b = H[z0 * N + x0 + 1], c = H[(z0 + 1) * N + x0], d = H[(z0 + 1) * N + x0 + 1];
  return (a * (1 - tx) + b * tx) * (1 - tz) + (c * (1 - tx) + d * tx) * tz;
}
const yOf = m => (m - BASE) * exag / 1000;
function raycastTerrain(origin, dir, maxT = 80) {
  let t = 0, prevT = 0, step = 0.02;
  for (let i = 0; i < 4000 && t < maxT; i++) {
    const x = origin.x + dir.x * t, z = origin.z + dir.z * t, y = origin.y + dir.y * t;
    const h = heightAtXZ(x, z);
    if (h !== null && y <= yOf(h)) {
      let lo = prevT, hi = t;
      for (let k = 0; k < 20; k++) {
        const m = (lo + hi) / 2, hm = heightAtXZ(origin.x + dir.x * m, origin.z + dir.z * m);
        if (hm !== null && origin.y + dir.y * m <= yOf(hm)) hi = m; else lo = m;
      }
      return hi;
    }
    prevT = t; t += step; step = Math.min(step * 1.01, 0.08);
  }
  return null;
}
function latLonToXZ(lat, lon) {
  return [(lon - LON0) * 111.2 * Math.cos(THREE.MathUtils.degToRad(LAT0)), -(lat - LAT0) * 111.2];
}
const PLACES = [
  { n: 'Mount Washington', lat: 44.2706, lon: -71.3033, sub: '6,288 ft', major: true },
  { n: 'Mt Monroe', lat: 44.2551, lon: -71.3214, sub: '5,372 ft' },
  { n: 'Mt Clay', lat: 44.2866, lon: -71.3176, sub: '5,533 ft' },
  { n: 'Mt Jefferson', lat: 44.3043, lon: -71.3170, sub: '5,716 ft' },
  { n: 'Mt Adams', lat: 44.3203, lon: -71.2909, sub: '5,799 ft' },
  { n: 'Mt Madison', lat: 44.3284, lon: -71.2776, sub: '5,367 ft' },
  { n: 'Mt Eisenhower', lat: 44.2405, lon: -71.3503, sub: '4,760 ft' },
  { n: 'Boott Spur', lat: 44.2464, lon: -71.2886, sub: '5,500 ft' },
  { n: 'Tuckerman Ravine', lat: 44.2598, lon: -71.2945 },
  { n: 'Huntington Ravine', lat: 44.2695, lon: -71.2862 },
  { n: 'Great Gulf', lat: 44.2960, lon: -71.2860 },
  { n: 'Pinkham Notch', lat: 44.2573, lon: -71.2531, sub: '2,032 ft' },
];
const labelLayer = document.getElementById('labels');
for (const p of PLACES) {
  const el = document.createElement('div');
  el.className = 'plabel' + (p.major ? ' major' : '');
  el.innerHTML = `<b>${p.n}</b>${p.sub ? `<small>${p.sub}</small>` : ''}`;
  labelLayer.appendChild(el);
  p.el = el; p.pos = new THREE.Vector3();
  [p.x, p.z] = latLonToXZ(p.lat, p.lon);
  // snap peaks to the local DEM maximum so the pin sits on the summit
  if (p.sub && p.n !== 'Pinkham Notch') {
    let best = -1, bx = p.x, bz = p.z;
    for (let dz = -0.25; dz <= 0.25; dz += 0.03125) for (let dx = -0.25; dx <= 0.25; dx += 0.03125) {
      const h = heightAtXZ(p.x + dx, p.z + dz); if (h !== null && h > best) { best = h; bx = p.x + dx; bz = p.z + dz; }
    }
    p.x = bx; p.z = bz;
  }
  p.visible = true;
}
function placeLabels() {
  for (const p of PLACES) { const h = heightAtXZ(p.x, p.z) ?? BASE; p.pos.set(p.x, yOf(h) + 0.03, p.z); }
}
let labelFrame = 0;
const tmpV = new THREE.Vector3(), tmpD = new THREE.Vector3();
let blockRects = [];   // viewer-relative rects of overlays (labels hidden underneath)
let viewW = 1, viewH = 1;   // 3D viewer size in CSS px
function updateLabels(show) {
  labelLayer.style.display = show ? '' : 'none';
  if (!show) return;
  const w = viewW, h = viewH;
  const checkOcc = (labelFrame++ % 8) === 0;
  const placed = [];
  // PLACES is in priority order: summit first, then peaks, then features
  for (const p of PLACES) {
    tmpV.copy(p.pos).project(camera);
    let on = tmpV.z < 1 && Math.abs(tmpV.x) < 1.05 && Math.abs(tmpV.y) < 1.05;
    if (checkOcc && on) {
      tmpD.copy(p.pos).sub(camera.position); const dist = tmpD.length(); tmpD.normalize();
      const t = raycastTerrain(camera.position, tmpD, dist);
      p.visible = t === null || t > dist - 0.25;
    }
    const sx = (tmpV.x * 0.5 + 0.5) * w, sy = (-tmpV.y * 0.5 + 0.5) * h;
    if (on && p.visible) {
      if (!p.w) { p.w = p.el.offsetWidth || 90; p.h = p.el.offsetHeight || 36; }
      const r = [sx - p.w / 2 - 3, sy - p.h - 2, sx + p.w / 2 + 3, sy];
      const hit = q => r[0] < q[2] && r[2] > q[0] && r[1] < q[3] && r[3] > q[1];
      const offscreen = r[0] < 2 || r[2] > w - 2 || r[1] < 2;
      if (offscreen || placed.some(hit) || blockRects.some(hit)) on = false; else placed.push(r);
    }
    p.el.style.opacity = on && p.visible ? '1' : '0';
    p.el.style.transform = `translate(${sx}px, ${sy}px) translate(-50%, -100%)`;
  }
}

// =====================================================================
// Snow on the ground
// =====================================================================
function deposit(delta, front) {
  // summit band: oro = 1 and mask = 1 always, so bands[NB-1] tracks the meter total exactly
  for (let i = 0; i < NB; i++) {
    const e = bandElev(i);
    const mask = THREE.MathUtils.clamp((e - front) / 150 + 1, 0, 1);
    bands[i] += delta * oro(e) * mask;
  }
}
// ---------------- snow depth at a point, for the hover readout (mirrors the shader, noise averaged out) ----------------
const ss = (a, b, v) => { const t = Math.min(Math.max((v - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
const LEE = [0.82 / Math.hypot(0.82, 0.42), 0.42 / Math.hypot(0.82, 0.42)];
function surfaceFactor(i, D) {   // mirrors snowFactor() in SNOW_GLSL (AO & noise omitted)
  const e = H[i], gx = GX[i], gz = GZ[i], slope = Math.hypot(gx, gz);
  const lee = slope > 1e-4 ? (-gx / slope) * LEE[0] + (-gz / slope) * LEE[1] : 0;
  let windF = (1 + 0.45 * lee * ss(0.05, 0.4, slope)) * (1 - 0.12 * Math.max(-1.5, Math.min(1.5, CURV[i])));
  windF = Math.max(windF, 0.4 + 0.5 * ss(1450, 1650, e));
  return windF * (1 - 0.88 * ss(0.85 + D / 40, 1.7 + D / 30, slope));
}
function localDepth(x, z) {
  const fx = Math.round((x + HALF) / EXT * (N - 1)), fz = Math.round((z + HALF) / EXT * (N - 1));
  const i = fz * N + fx;
  const D = bandDepthAt(H[i]);
  return D * surfaceFactor(i, D);
}
