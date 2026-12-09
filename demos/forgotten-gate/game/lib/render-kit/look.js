// Look: the picture as one parameter object, so it can be fitted to reference frames.
//
// createLook() wires the render kit and makes the things that decide how a frame looks into
// parameters: a sky whose light is the scene's light (sun, ambient and reflections all come from
// the same sky parameters), distance haze, a display-space grade, and procedural surfaces
// (concrete, asphalt, painted metal, brick, wood ... with dirt, wear, rust and wetness) that need
// no textures and no UVs.
//
// Everything is driven by `look.params`, a plain JSON object (see DEFAULT_LOOK). The defaults are
// neutral: no haze, grain, vignette, dirt or clouds appears unless a parameter asks for it, so
// nothing is added that the reference does not show. The game makes the discrete choices (which
// surface a wall is, indoors or outdoors); every number can be changed live with `look.set(patch)`,
// which is how the look fitter tunes a build against reference frames without recompiling
// anything. See README.md.

import * as THREE from './three.js';
import { Pass, FullScreenQuad } from './jsm/postprocessing/Pass.js';
import { RenderKit, qualityFromQuery } from './render-kit.js';

export { THREE, qualityFromQuery };

export const DEFAULT_LOOK = {
  version: 1,
  sky: {
    mode: 'sky',            // 'sky' (outdoors) or 'room' (enclosed: ambient from ceiling/walls/floor colours)
    sunAzimuth: 135,        // degrees, 0 = +z, 90 = +x (where the sun is, seen from the scene)
    sunElevation: 38,       // degrees above the horizon; below about -6 is night
    sunIntensity: null,     // null = from the elevation
    sunColor: null,         // '#rrggbb' or null = from the elevation
    haze: 0.1,              // 0 clear .. 1 milky
    clouds: 0,              // 0 none .. 1 overcast
    cloudScale: 1,
    zenith: null,           // '#rrggbb' overrides (display colours)
    horizon: null,
    ground: '#57534c',
    brightness: 1,          // multiplies the sky and the light it gives
    ambient: 1,             // multiplies only the light the sky gives to surfaces
    room: { ceiling: '#b9b4aa', walls: '#8d8880', floor: '#4a4640', level: 0.6 },
  },
  fog: { density: 0, height: 40, base: 0, glow: 0.6, color: null },
  post: {
    exposure: 1, toneMapping: 'agx',
    contrast: 1, saturation: 1, temperature: 0, tint: 0, lift: 0, gain: 1,
    vignette: 0, grain: 0,
    bloom: { strength: 0.2, radius: 0.4, threshold: 2.5 },
  },
  shadows: { extent: 60, far: 400 },
  surfaces: {},
};

export const SURFACE_TYPES = ['generic', 'concrete', 'asphalt', 'plaster', 'painted_metal', 'bare_metal', 'brick',
  'tile', 'wood', 'glass', 'ground', 'grass', 'fabric'];
const SURFACE_DEFAULTS = {
  generic: { roughness: 0.8 }, concrete: { roughness: 0.9 }, asphalt: { roughness: 0.9 }, plaster: { roughness: 0.92 },
  painted_metal: { roughness: 0.45 }, bare_metal: { roughness: 0.38, metalness: 1 }, brick: { roughness: 0.9 },
  tile: { roughness: 0.22 }, wood: { roughness: 0.62 }, glass: { roughness: 0.06 }, ground: { roughness: 0.95 },
  grass: { roughness: 0.92 }, fabric: { roughness: 0.95 },
};
// Words in a material or mesh name that pick a surface type for adopt().
const NAME_HINTS = [
  [/asphalt|road|tarmac|street|lane/, 'asphalt'], [/concrete|cement|pavement|sidewalk|curb|kerb|pillar|column/, 'concrete'],
  [/brick/, 'brick'], [/tile/, 'tile'], [/wood|plank|timber|crate|bench/, 'wood'], [/glass|window|windshield|screen/, 'glass'],
  [/grass|lawn/, 'grass'], [/dirt|soil|sand|mud|ground|terrain/, 'ground'], [/plaster|stucco|wall|facade|ceiling/, 'plaster'],
  [/steel|iron|chrome|alumin|rail|pipe|metal/, 'bare_metal'], [/paint|car|body|door|container|panel|sign/, 'painted_metal'],
  [/cloth|fabric|shirt|trouser|jacket|seat|carpet|rubber|tyre|tire/, 'fabric'],
];

// ---------------------------------------------------------------- small helpers

const clamp01 = (x) => Math.min(1, Math.max(0, x));
const lerp = (a, b, t) => a + (b - a) * t;
const linear = (hex) => new THREE.Color(hex);  // sRGB hex -> scene-linear
function merge(target, patch) {
  for (const [key, value] of Object.entries(patch || {})) {
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      if (!target[key] || typeof target[key] !== 'object') target[key] = {};
      merge(target[key], value);
    } else {
      target[key] = value;
    }
  }
  return target;
}
const clone = (value) => JSON.parse(JSON.stringify(value));

// Sky colours by sun elevation (degrees): [elevation, zenith, horizon, sun colour, sun intensity].
const SKY_KEYS = [
  [-14, [0.004, 0.007, 0.02], [0.012, 0.016, 0.03], [0.55, 0.65, 1.0], 0.05],
  [-5, [0.035, 0.06, 0.17], [0.34, 0.2, 0.2], [1.0, 0.42, 0.2], 0.12],
  [2, [0.11, 0.2, 0.46], [0.9, 0.52, 0.26], [1.0, 0.55, 0.26], 1.5],
  [10, [0.14, 0.29, 0.66], [0.72, 0.68, 0.66], [1.0, 0.84, 0.64], 2.5],
  [30, [0.16, 0.33, 0.76], [0.6, 0.73, 0.9], [1.0, 0.95, 0.87], 3.1],
  [90, [0.15, 0.32, 0.78], [0.56, 0.71, 0.92], [1.0, 0.97, 0.92], 3.3],
];

/** Sky and sunlight colours (scene-linear arrays) for a `sky` parameter block. */
export function skyColors(sky) {
  const elevation = Math.max(-14, Math.min(90, sky.sunElevation));
  let i = 0;
  while (i < SKY_KEYS.length - 2 && elevation > SKY_KEYS[i + 1][0]) i++;
  const [e0, z0, h0, s0, i0] = SKY_KEYS[i];
  const [e1, z1, h1, s1, i1] = SKY_KEYS[i + 1];
  const t = clamp01((elevation - e0) / (e1 - e0));
  const mix3 = (a, b) => a.map((v, k) => lerp(v, b[k], t));
  let zenith = mix3(z0, z1), horizon = mix3(h0, h1), sun = mix3(s0, s1), intensity = lerp(i0, i1, t);
  const haze = clamp01(sky.haze), clouds = clamp01(sky.clouds);
  const grey = (c, amount, lift) => { const l = (c[0] * 0.21 + c[1] * 0.72 + c[2] * 0.07) * lift; return c.map((v) => lerp(v, l, amount)); };
  zenith = grey(zenith, haze * 0.55 + clouds * clouds * 0.5, 1.25);
  horizon = grey(horizon, haze * 0.45 + clouds * clouds * 0.6, 1.05);
  intensity *= 1 - 0.88 * clamp01((clouds - 0.45) / 0.55) ** 1.5;  // an overcast deck hides the sun
  intensity *= 1 - 0.35 * haze;
  if (sky.zenith) zenith = linear(sky.zenith).toArray();
  if (sky.horizon) horizon = linear(sky.horizon).toArray();
  if (sky.sunColor) sun = linear(sky.sunColor).toArray();
  if (sky.sunIntensity != null) intensity = sky.sunIntensity;
  const b = sky.brightness ?? 1;
  return { zenith: zenith.map((v) => v * b), horizon: horizon.map((v) => v * b), sun, intensity: intensity * b,
           ground: linear(sky.ground || '#57534c').toArray().map((v) => v * b * 0.5) };
}

function sunDirection(sky, out = new THREE.Vector3()) {
  const az = THREE.MathUtils.degToRad(sky.sunAzimuth), el = THREE.MathUtils.degToRad(sky.sunElevation);
  return out.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
}

// ---------------------------------------------------------------- GLSL

const NOISE = /* glsl */`
float lkHash(vec3 p) { p = fract(p * 0.3183099 + vec3(0.1, 0.2, 0.3)); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float lkHash2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float lkNoise(vec3 x) {
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(lkHash(i), lkHash(i + vec3(1, 0, 0)), f.x), mix(lkHash(i + vec3(0, 1, 0)), lkHash(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(lkHash(i + vec3(0, 0, 1)), lkHash(i + vec3(1, 0, 1)), f.x), mix(lkHash(i + vec3(0, 1, 1)), lkHash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
`;

const SKY_GLSL = /* glsl */`
uniform vec3 uSun, uZenith, uHorizon, uGround, uSunColor, uCeiling, uWalls, uFloor;
uniform float uHaze, uClouds, uCloudScale, uDisk, uRoom;
${NOISE}
float lkCloud(vec2 p) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < 5; i++) { s += a * lkNoise(vec3(p, 1.7 * float(i))); p = p * 2.07 + vec2(11.3, 4.1); a *= 0.5; }
  return s;
}
vec3 lkSky(vec3 d) {
  if (uRoom > 0.5) {
    vec3 c = mix(uFloor, uWalls, smoothstep(-0.55, -0.15, d.y));
    return mix(c, uCeiling, smoothstep(0.25, 0.65, d.y));
  }
  float h = d.y;
  vec3 col = mix(uHorizon, uZenith, pow(clamp(h, 0.0, 1.0), 0.42 + 0.3 * uHaze));
  float mu = max(dot(d, uSun), 0.0);
  float low = 1.0 - clamp(uSun.y * 2.4, 0.0, 1.0);
  float az = max(dot(normalize(d.xz + 1e-5), normalize(uSun.xz + 1e-5)), 0.0);
  col += uSunColor * 0.5 * low * pow(az, 5.0) * exp(-max(h, 0.0) * 6.0);          // glow along the horizon under a low sun
  col += uSunColor * (0.1 * pow(mu, 6.0) + 0.5 * pow(mu, 90.0)) * (0.35 + uHaze);  // aureole round the sun
  if (uClouds > 0.001 && h > 0.0) {
    vec2 uv = d.xz / (h + 0.06) * 0.42 * uCloudScale;
    float c = lkCloud(uv);
    float density = smoothstep(0.66 - 0.62 * uClouds, 0.86 - 0.56 * uClouds, c) * smoothstep(0.0, 0.14, h);
    float toSun = lkCloud(uv + normalize(uSun.xz + 1e-5) * 0.22);
    float lit = clamp(0.55 + (c - toSun) * 3.0, 0.0, 1.0);                         // thinner toward the sun = brighter
    vec3 ambient = uZenith * 0.55 + uHorizon * 0.55;
    vec3 cloud = mix(ambient * 0.45, ambient + uSunColor * (0.22 + 0.5 * pow(mu, 4.0)), lit);
    col = mix(col, cloud, density);
  }
  col += uSunColor * uDisk * 14.0 * smoothstep(0.99975, 0.99992, dot(d, uSun)) * (1.0 - clamp(uClouds * 1.6 - 0.7, 0.0, 1.0));
  return mix(col, uGround, smoothstep(0.0, -0.05, h));
}`;

const SURFACE_GLSL = /* glsl */`
uniform vec4 uLkA;  // dirt, wear, rust, wet
uniform vec4 uLkB;  // scale, variation, bump, seed
uniform vec4 uLkC;  // pattern size (m), unused
varying vec3 vLkPos;
varying vec3 vLkNrm;
float lkHeight;
float lkFw;
${NOISE}
// Band-limited noise: a frequency the pixel can no longer resolve fades to its mean instead of shimmering.
float lkN(vec3 p, float freq) { return mix(0.5, lkNoise(p * freq), clamp(1.3 - lkFw * freq * 1.6, 0.0, 1.0)); }
float lkFbm(vec3 p, float freq) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < LK_OCT; i++) { s += a * lkN(p + float(i) * 3.7, freq); freq *= 2.03; a *= 0.5; }
  return s / (1.0 - a);
}
vec2 lkPlanar(vec3 p, vec3 n) { vec3 a = abs(n); return a.y >= a.x && a.y >= a.z ? p.xz : (a.x >= a.z ? p.zy : p.xy); }
float lkEdge(vec2 f, float w) {  // 1 on the joint of a unit cell, band-limited
  float e = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
  return 1.0 - smoothstep(w, w + max(0.012, lkFw * 2.0), e);
}
void lkSurface(vec3 p, vec3 n, inout vec3 col, inout float rough, inout float metal) {
  float S = max(uLkB.x, 0.05);
  p += uLkB.w * 17.31;
  float h = 0.0;
  float big = lkFbm(p, 0.31 * S);
  col *= 1.0 + (big - 0.5) * 2.0 * uLkB.y;
#if LK_TYPE == 0
  float fine = lkN(p, 24.0 * S); col *= 0.95 + 0.1 * fine; h = fine * 0.25;
#elif LK_TYPE == 1
  float g = lkFbm(p, 2.6 * S), fine = lkN(p, 70.0 * S);
  float pores = smoothstep(0.74, 0.9, lkN(p, 42.0 * S));
  col *= (0.84 + 0.3 * g) * (0.94 + 0.12 * fine) * (1.0 - 0.3 * pores);
  rough *= 0.92 + 0.16 * g; h = g * 0.7 + fine * 0.2 - pores * 0.6;
  if (uLkC.x > 0.0) { float j = lkEdge(fract(lkPlanar(p, n) / uLkC.x), 0.004 / uLkC.x); col *= 1.0 - 0.45 * j; h -= j * 2.0; }
#elif LK_TYPE == 2
  float ag = lkN(p, 110.0 * S), ag2 = lkN(p + 5.0, 47.0 * S), patches = lkFbm(p, 0.9 * S);
  col *= (0.72 + 0.56 * ag * (0.6 + 0.8 * ag2)) * (0.86 + 0.28 * patches);
  col += 0.06 * smoothstep(0.78, 0.95, ag) * ag2;
  vec2 q = lkPlanar(p, n) * 0.55 * S; vec2 w = q + 0.6 * vec2(lkNoise(vec3(q * 2.0, 3.0)), lkNoise(vec3(q * 2.0, 9.0)));
  float crack = lkEdge(fract(w), 0.003) * smoothstep(0.6, 0.74, lkNoise(vec3(q * 0.6, 5.0)));
  col *= 1.0 - 0.35 * crack; rough *= 0.92 + 0.14 * ag; h = ag * 0.6 - crack * 2.0;
#elif LK_TYPE == 3
  float m = lkFbm(p, 1.1 * S), fine = lkN(p, 46.0 * S);
  col *= (0.93 + 0.14 * m) * (0.97 + 0.06 * fine); h = fine * 0.3 + m * 0.35;
#elif LK_TYPE == 4
  float peel = lkN(p, 85.0 * S); h = peel * 0.07; rough *= 0.9 + 0.2 * lkFbm(p, 3.0 * S);
#elif LK_TYPE == 5
  vec2 q = lkPlanar(p, n); float br = lkN(vec3(q.x * 0.02, q.y, 1.3), 240.0 * S), bl = lkFbm(p, 1.7 * S);
  col *= (0.86 + 0.28 * br) * (0.9 + 0.2 * bl); rough = rough * (0.75 + 0.5 * br) * (0.85 + 0.3 * bl); h = br * 0.08;
#elif LK_TYPE == 6
  vec2 q = lkPlanar(p, n) * S; float row = floor(q.y / 0.075); q = vec2(q.x / 0.24 + 0.5 * mod(row, 2.0), q.y / 0.075);
  vec2 f = fract(q); float id = lkHash2(vec2(floor(q.x), row));
  float ex = min(f.x, 1.0 - f.x), ey = min(f.y, 1.0 - f.y), aa = max(0.01, lkFw * 8.0);
  float mortar = 1.0 - smoothstep(0.02, 0.02 + aa, ex) * smoothstep(0.065, 0.065 + aa * 3.0, ey);
  float fade = clamp(1.4 - lkFw * 30.0, 0.0, 1.0);
  col *= mix(1.0, 0.72 + 0.56 * id, fade) * (0.9 + 0.2 * lkN(p, 55.0));
  col = mix(col, vec3(0.5, 0.48, 0.45) * (0.85 + 0.3 * lkN(p, 30.0)), mortar * fade * 0.9);
  rough = mix(rough, 0.97, mortar * fade); h = (1.0 - mortar) * 1.4 * fade + lkN(p, 60.0) * 0.25;
#elif LK_TYPE == 7
  float size = uLkC.x > 0.0 ? uLkC.x : 0.3; vec2 q = lkPlanar(p, n) / size; vec2 f = fract(q);
  float grout = lkEdge(f, 0.012), id = lkHash2(floor(q)), fade = clamp(1.4 - lkFw / size * 3.0, 0.0, 1.0);
  col *= mix(1.0, 0.93 + 0.14 * id, fade); col = mix(col, col * 0.42, grout * fade);
  rough = mix(rough * (0.9 + 0.3 * lkFbm(p, 2.0)), 0.9, grout * fade); h = (1.0 - grout) * fade;
#elif LK_TYPE == 8
  vec2 q = lkPlanar(p, n) * S; float width = uLkC.x > 0.0 ? uLkC.x : 0.14; float plank = floor(q.y / width);
  float off = lkHash2(vec2(plank, 7.0)), fy = fract(q.y / width);
  float grain = lkN(vec3(q.x * 0.045 + off * 4.0, q.y, off * 9.0), 55.0), rings = lkN(vec3(q.x * 0.05 + off * 13.0, q.y, 2.0), 13.0);
  float gap = 1.0 - smoothstep(0.0, 0.03 + lkFw / width, min(fy, 1.0 - fy));
  col *= (0.74 + 0.3 * grain + 0.16 * rings) * (0.86 + 0.28 * off) * (1.0 - 0.55 * gap);
  rough *= 0.9 + 0.25 * grain; h = grain * 0.35 - gap * 1.6;
#elif LK_TYPE == 9
  rough = min(rough, 0.1) + 0.05 * lkFbm(p, 1.6);
#elif LK_TYPE == 10
  float g = lkFbm(p, 1.4 * S), pebble = smoothstep(0.7, 0.86, lkN(p, 24.0 * S));
  col *= 0.68 + 0.64 * g; col = mix(col, col * 1.4 + 0.02, pebble * 0.55); h = g + pebble * 0.9;
#elif LK_TYPE == 11
  float g = lkFbm(p, 0.7 * S), blades = lkN(vec3(p.x, p.y * 0.15, p.z), 60.0 * S), dry = lkFbm(p + 9.0, 0.22 * S);
  col *= (0.62 + 0.6 * g) * (0.78 + 0.44 * blades); col = mix(col, col * vec3(1.35, 1.12, 0.6), smoothstep(0.55, 0.8, dry) * 0.5); h = blades;
#else
  float weave = lkN(p, 140.0 * S); col *= 0.92 + 0.16 * weave; h = weave * 0.18;
#endif
  float up = clamp(n.y, 0.0, 1.0), wall = 1.0 - abs(n.y);
  if (uLkA.x > 0.0) {  // dirt: broad grime, vertical wash streaks on walls
    float grime = smoothstep(0.38, 0.78, lkFbm(p + 3.7, 0.85));
    float streak = smoothstep(0.45, 0.82, lkN(vec3(p.x, p.y * 0.05, p.z), 7.0)) * wall;
    float m = clamp(uLkA.x * (0.75 * grime + 0.6 * streak), 0.0, 1.0);
    col = mix(col, col * vec3(0.4, 0.36, 0.31), m); rough = mix(rough, 0.96, m * 0.7);
  }
  if (uLkA.y > 0.0) {  // wear: chips through paint to the substrate, lighter scuffs elsewhere
    float chip = smoothstep(0.0, 0.05, lkFbm(p + 9.1, 4.5 * S) * 0.7 + lkN(p, 33.0 * S) * 0.3 - (0.98 - uLkA.y * 0.6));
#if LK_TYPE == 4
    col = mix(col, vec3(0.3, 0.29, 0.27), chip); metal = mix(metal, 0.9, chip); rough = mix(rough, 0.5, chip); h -= chip * 0.7;
#else
    col = mix(col, col * 1.22 + 0.03, chip * 0.6); rough = mix(rough, min(rough + 0.18, 1.0), chip); h -= chip * 0.3;
#endif
  }
  if (uLkA.z > 0.0) {  // rust: patches, with runs down vertical faces
    float r2 = lkN(p + 5.0, 28.0 * S);
    float rustMask = smoothstep(0.0, 0.14, lkFbm(p + 21.0, 2.0 * S) * 0.8 + r2 * 0.2 - (0.96 - uLkA.z * 0.62));
    float run = wall * uLkA.z * 0.55 * smoothstep(0.5, 0.9, lkN(vec3(p.x, p.y * 0.07, p.z), 9.0));
    float m = clamp(rustMask + run, 0.0, 1.0);
    col = mix(col, mix(vec3(0.3, 0.11, 0.04), vec3(0.52, 0.25, 0.08), r2), m);
    metal *= 1.0 - m; rough = mix(rough, 0.93, m); h += m * 0.5;
  }
  if (uLkA.w > 0.0) {  // wetness: darker and glossier, standing water in the low spots of up-facing surfaces
    float low = lkFbm(vec3(p.x, 0.0, p.z) + 31.0, 0.23);
    float puddle = up * up * (1.0 - smoothstep(uLkA.w * 0.56 - 0.07, uLkA.w * 0.56, low));
    float damp = uLkA.w * mix(0.5, 1.0, up);
    col *= mix(1.0, 0.58, damp * (1.0 - metal)); rough = mix(rough, 0.3, damp * 0.8);
    rough = mix(rough, 0.035, puddle); col = mix(col, col * 0.72, puddle); h *= 1.0 - puddle;
  }
  lkHeight = h;
}
vec3 lkPerturb(vec3 surfPos, vec3 surfNorm, vec2 dHdxy, float faceDirection) {
  vec3 vSigmaX = normalize(dFdx(surfPos)), vSigmaY = normalize(dFdy(surfPos));
  vec3 R1 = cross(vSigmaY, surfNorm), R2 = cross(surfNorm, vSigmaX);
  float fDet = dot(vSigmaX, R1) * faceDirection;
  vec3 vGrad = sign(fDet) * (dHdxy.x * R1 + dHdxy.y * R2);
  return normalize(abs(fDet) * surfNorm - vGrad);
}`;

function installSurface(material, type, space, low) {
  const uniforms = { uLkA: { value: new THREE.Vector4() }, uLkB: { value: new THREE.Vector4(1, 0.12, 1, 0) }, uLkC: { value: new THREE.Vector4() } };
  material.userData.lk = { type, uniforms };
  const index = Math.max(0, SURFACE_TYPES.indexOf(type));
  material.defines = { ...(material.defines || {}), LK_TYPE: index, LK_OCT: low ? 2 : 4 };
  material.customProgramCacheKey = () => `lk:${index}:${space}:${low ? 1 : 0}`;
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vLkPos;\nvarying vec3 vLkNrm;')
      .replace('#include <project_vertex>', /* glsl */`#include <project_vertex>
  mat4 lkModel = modelMatrix;
  #ifdef USE_INSTANCING
    lkModel = modelMatrix * instanceMatrix;
  #endif
  vLkNrm = normalize(mat3(lkModel) * objectNormal);
  ${space === 'object'
    ? 'vLkPos = position * vec3(length(lkModel[0].xyz), length(lkModel[1].xyz), length(lkModel[2].xyz));'
    : 'vLkPos = (lkModel * vec4(transformed, 1.0)).xyz;'}`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <clipping_planes_pars_fragment>', `#include <clipping_planes_pars_fragment>\n${SURFACE_GLSL}`)
      .replace('#include <metalnessmap_fragment>', /* glsl */`#include <metalnessmap_fragment>
  {
    lkFw = max(length(dFdx(vLkPos)), length(dFdy(vLkPos)));
    vec3 lkCol = diffuseColor.rgb; float lkR = roughnessFactor, lkM = metalnessFactor;
    lkSurface(vLkPos, normalize(vLkNrm), lkCol, lkR, lkM);
    diffuseColor.rgb = lkCol; roughnessFactor = clamp(lkR, 0.03, 1.0); metalnessFactor = clamp(lkM, 0.0, 1.0);
  }`)
      .replace('#include <normal_fragment_maps>', low ? '#include <normal_fragment_maps>' : /* glsl */`#include <normal_fragment_maps>
  normal = lkPerturb(-vViewPosition, normal, vec2(dFdx(lkHeight), dFdy(lkHeight)) * 0.0035 * uLkB.z, faceDirection);`);
  };
  material.needsUpdate = true;
  return material;
}

// ---------------------------------------------------------------- post passes

/** Distance haze from scene depth: thicker near the ground, glowing toward the sun. */
class HazePass extends Pass {
  constructor(camera) {
    super();
    this.camera = camera;
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null }, tDepth: { value: null },
        uInvProj: { value: new THREE.Matrix4() }, uCamWorld: { value: new THREE.Matrix4() },
        uFog: { value: new THREE.Vector3(1, 1, 1) }, uGlow: { value: new THREE.Vector3() }, uSun: { value: new THREE.Vector3(0, 1, 0) },
        uDensity: { value: 0 }, uHeight: { value: 40 }, uBase: { value: 0 },
      },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: /* glsl */`
        uniform sampler2D tDiffuse, tDepth; uniform mat4 uInvProj, uCamWorld;
        uniform vec3 uFog, uGlow, uSun; uniform float uDensity, uHeight, uBase; varying vec2 vUv;
        void main() {
          vec4 src = texture2D(tDiffuse, vUv);
          float depth = texture2D(tDepth, vUv).x;
          if (depth >= 1.0 || uDensity <= 0.0) { gl_FragColor = src; return; }
          vec4 view = uInvProj * vec4(vUv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0); view /= view.w;
          vec3 ray = (uCamWorld * vec4(view.xyz, 0.0)).xyz; float dist = length(ray); vec3 rd = ray / max(dist, 1e-4);
          vec3 eye = uCamWorld[3].xyz;
          // exponential height fog, integrated along the ray
          float k = rd.y / uHeight; float span = abs(k) < 1e-4 ? dist : (1.0 - exp(-dist * k)) / k;
          float amount = 1.0 - exp(-uDensity * exp(-(eye.y - uBase) / uHeight) * span);
          vec3 fog = uFog + uGlow * pow(max(dot(rd, uSun), 0.0), 8.0);
          gl_FragColor = vec4(mix(src.rgb, fog, clamp(amount, 0.0, 1.0)), src.a);
        }`,
      depthTest: false, depthWrite: false,
    });
    this.quad = new FullScreenQuad(this.material);
  }
  render(renderer, writeBuffer, readBuffer) {
    const u = this.material.uniforms;
    u.tDiffuse.value = readBuffer.texture;
    u.tDepth.value = readBuffer.depthTexture;
    u.uInvProj.value.copy(this.camera.projectionMatrixInverse);
    u.uCamWorld.value.copy(this.camera.matrixWorld);
    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.quad.render(renderer);
  }
  dispose() { this.material.dispose(); this.quad.dispose(); }
}

/** Display-space grade: white balance, lift/gain, contrast, saturation, vignette, grain. */
class GradePass extends Pass {
  constructor() {
    super();
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null }, uWhite: { value: new THREE.Vector3(1, 1, 1) }, uLift: { value: 0 }, uGain: { value: 1 },
        uContrast: { value: 1 }, uSaturation: { value: 1 }, uVignette: { value: 0 }, uGrain: { value: 0 }, uSeed: { value: 0 },
      },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: /* glsl */`
        uniform sampler2D tDiffuse; uniform vec3 uWhite; uniform float uLift, uGain, uContrast, uSaturation, uVignette, uGrain, uSeed;
        varying vec2 vUv;
        void main() {
          vec4 src = texture2D(tDiffuse, vUv);
          vec3 c = src.rgb * uWhite * uGain + uLift * (1.0 - src.rgb);
          c = (c - 0.5) * uContrast + 0.5;
          c = mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, uSaturation);
          vec2 q = vUv - 0.5; c *= 1.0 - uVignette * smoothstep(0.25, 0.95, dot(q, q) * 2.2);
          float n = fract(sin(dot(vUv * vec2(1920.0, 1080.0) + uSeed, vec2(12.9898, 78.233))) * 43758.5453);
          c += (n - 0.5) * uGrain * (1.0 - 0.6 * dot(c, vec3(0.3333)));
          gl_FragColor = vec4(clamp(c, 0.0, 1.0), src.a);
        }`,
      depthTest: false, depthWrite: false,
    });
    this.quad = new FullScreenQuad(this.material);
  }
  render(renderer, writeBuffer, readBuffer) {
    this.material.uniforms.tDiffuse.value = readBuffer.texture;
    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.quad.render(renderer);
  }
  dispose() { this.material.dispose(); this.quad.dispose(); }
}

// ---------------------------------------------------------------- the look

export class Look {
  constructor({ renderer, scene, camera, width, height, assetBase = '', quality = 'auto', maxPixelRatio = 1, params = {} }) {
    this.params = merge(clone(DEFAULT_LOOK), params);
    const post = this.params.post;
    this.kit = new RenderKit({
      renderer, scene, camera, width, height, assetBase, quality, maxPixelRatio, environment: null,
      toneMapping: post.toneMapping, exposure: post.exposure, bloom: post.bloom, depth: true,
    });
    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;
    this.enabled = this.kit.enabled;
    this.low = !this.kit.preset.post;
    this._surfaces = new Map();
    this._skyKey = '';
    this._frame = 0;

    const uniforms = {
      uSun: { value: new THREE.Vector3(0, 1, 0) }, uZenith: { value: new THREE.Vector3() }, uHorizon: { value: new THREE.Vector3() },
      uGround: { value: new THREE.Vector3() }, uSunColor: { value: new THREE.Vector3() }, uCeiling: { value: new THREE.Vector3() },
      uWalls: { value: new THREE.Vector3() }, uFloor: { value: new THREE.Vector3() },
      uHaze: { value: 0 }, uClouds: { value: 0 }, uCloudScale: { value: 1 }, uRoom: { value: 0 },
    };
    const skyMaterial = (disk) => new THREE.ShaderMaterial({
      uniforms: { ...uniforms, uDisk: { value: disk } }, side: THREE.BackSide, depthWrite: false, fog: false,
      vertexShader: 'varying vec3 vDir; void main() { vDir = position; vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_Position = p.xyww; }',
      fragmentShader: `${SKY_GLSL}\nvarying vec3 vDir;\nvoid main() { gl_FragColor = vec4(lkSky(normalize(vDir)), 1.0);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}`,
    });
    this._skyUniforms = uniforms;
    this.sky = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16), skyMaterial(1));
    this.sky.name = 'look-sky';
    this.sky.frustumCulled = false;
    this.sky.renderOrder = -1000;
    this.sky.onBeforeRender = (_r, _s, cam) => { this.sky.position.setFromMatrixPosition(cam.matrixWorld); this.sky.updateMatrixWorld(); };
    // The same sky without the sun disk lights the scene: the directional light is the sun there.
    this._envScene = new THREE.Scene();
    this._envScene.add(new THREE.Mesh(this.sky.geometry, skyMaterial(0)));
    this._envTarget = new THREE.WebGLCubeRenderTarget(96, { type: THREE.HalfFloatType });
    this._envCamera = new THREE.CubeCamera(0.1, 10, this._envTarget);
    this._pmrem = new THREE.PMREMGenerator(renderer);

    this.sun = new THREE.DirectionalLight(0xffffff, 1);
    this.sun.name = 'look-sun';
    this.ambient = new THREE.HemisphereLight(0xffffff, 0x444444, 0);
    this.ambient.name = 'look-ambient';
    this._focus = new THREE.Vector3();

    if (this.kit.composer) {
      this.hazePass = new HazePass(camera);
      this.kit.composer.insertPass(this.hazePass, 1);
      this.kit._overlayIndex++;
      this.gradePass = new GradePass();
      this.kit.composer.insertPass(this.gradePass, this.kit.composer.passes.indexOf(this.kit.lutPass));
    }
    this.setScene(scene);
    this.ready = this.kit.ready.then(() => { this.apply(); return this; });
  }

  /** Move the sky, sun and ambient light to another scene (and tell the kit). */
  setScene(scene) {
    this.scene = scene;
    if (this.kit.scene !== scene) this.kit.setScene(scene);
    if (!this.enabled) return;
    scene.add(this.sky, this.sun, this.sun.target, this.ambient);
    this.kit.configureSun(this.sun, this.params.shadows);
    this._skyKey = '';
    this.apply();
  }

  setCamera(camera) {
    this.camera = camera;
    this.kit.setCamera(camera);
    if (this.hazePass) this.hazePass.camera = camera;
  }

  setSize(width, height, maxPixelRatio) { this.kit.setSize(width, height, maxPixelRatio); }

  /** Change parameters (a partial object, merged) and apply them. Nothing is recompiled. */
  set(patch) {
    merge(this.params, patch);
    this.apply();
    return this.params;
  }

  /** Push `params` into the scene. */
  apply() {
    if (!this.enabled) return;
    const { sky, fog, post } = this.params;
    const room = sky.mode === 'room';
    const colors = skyColors(sky);
    const direction = sunDirection(sky);
    const u = this._skyUniforms;
    u.uSun.value.copy(direction);
    u.uZenith.value.fromArray(colors.zenith);
    u.uHorizon.value.fromArray(colors.horizon);
    u.uGround.value.fromArray(colors.ground);
    u.uSunColor.value.fromArray(colors.sun).multiplyScalar(colors.intensity);
    u.uHaze.value = clamp01(sky.haze);
    u.uClouds.value = clamp01(sky.clouds);
    u.uCloudScale.value = sky.cloudScale ?? 1;
    u.uRoom.value = room ? 1 : 0;
    const level = (sky.room?.level ?? 0.6) * (sky.brightness ?? 1);
    u.uCeiling.value.copy(linear(sky.room?.ceiling ?? '#b9b4aa')).multiplyScalar(level);
    u.uWalls.value.copy(linear(sky.room?.walls ?? '#8d8880')).multiplyScalar(level);
    u.uFloor.value.copy(linear(sky.room?.floor ?? '#4a4640')).multiplyScalar(level);
    this.sky.visible = !room;

    const night = !room && sky.sunElevation < -6;
    this.sun.visible = !room || sky.sunIntensity != null;
    this.sun.color.fromArray(colors.sun);
    this.sun.intensity = room ? (sky.sunIntensity ?? 0) : colors.intensity;
    // A sun below the horizon would light the scene from underneath: at night the light is the moon, high up.
    const light = night ? direction.clone().set(-direction.x, 0.75, -direction.z).normalize() : direction.clone().setY(Math.max(direction.y, 0.06)).normalize();
    this._sunOffset = light.multiplyScalar(Math.min(this.params.shadows.far * 0.5, 200));
    this.sun.userData.renderKitSun.offset.copy(this._sunOffset);
    this.kit.followSun(this.sun, this._focus);

    // The scene's ambient light and reflections are this sky.
    const key = JSON.stringify([sky, this.low]);
    if (key !== this._skyKey) {
      this._skyKey = key;
      if (this.low) {
        const top = room ? u.uCeiling.value : new THREE.Vector3().fromArray(colors.zenith).lerp(new THREE.Vector3().fromArray(colors.horizon), 0.5);
        const bottom = room ? u.uFloor.value : new THREE.Vector3().fromArray(colors.ground);
        this.ambient.color.setRGB(top.x, top.y, top.z);
        this.ambient.groundColor.setRGB(bottom.x, bottom.y, bottom.z);
        this.ambient.intensity = Math.PI * (sky.ambient ?? 1);
      } else {
        this.ambient.intensity = 0;
        const target = this.renderer.getRenderTarget();
        this._envCamera.update(this.renderer, this._envScene);
        const env = this._pmrem.fromCubemap(this._envTarget.texture);
        this.renderer.setRenderTarget(target);
        if (this._env) this._env.dispose();
        this._env = env;
        this.scene.environment = env.texture;
      }
    }
    this.scene.environmentIntensity = sky.ambient ?? 1;

    const fogColor = fog.color ? linear(fog.color) : new THREE.Color().setRGB(...(room ? u.uWalls.value.toArray() : colors.horizon));
    if (this.hazePass) {
      const h = this.hazePass.material.uniforms;
      h.uFog.value.set(fogColor.r, fogColor.g, fogColor.b);
      h.uGlow.value.fromArray(colors.sun).multiplyScalar(room ? 0 : colors.intensity * 0.12 * (fog.glow ?? 0.6));
      h.uSun.value.copy(direction);
      h.uDensity.value = Math.max(0, fog.density);
      h.uHeight.value = Math.max(1, fog.height);
      h.uBase.value = fog.base ?? 0;
      this.scene.fog = null;
    } else {
      this.scene.fog = fog.density > 0 ? new THREE.FogExp2(fogColor, fog.density * 0.7) : null;
    }

    this.renderer.toneMappingExposure = post.exposure;
    if (this.gradePass) {
      const g = this.gradePass.material.uniforms;
      const t = post.temperature ?? 0, m = post.tint ?? 0;
      g.uWhite.value.set(1 + 0.25 * t - 0.1 * m, 1 + 0.2 * m, 1 - 0.25 * t - 0.1 * m);
      g.uLift.value = post.lift ?? 0;
      g.uGain.value = post.gain ?? 1;
      g.uContrast.value = post.contrast ?? 1;
      g.uSaturation.value = post.saturation ?? 1;
      g.uVignette.value = post.vignette ?? 0;
      g.uGrain.value = post.grain ?? 0;
    }
    if (this.kit.bloomPass && post.bloom) {
      this.kit.bloomPass.strength = post.bloom.strength ?? 0.2;
      this.kit.bloomPass.radius = post.bloom.radius ?? 0.4;
      this.kit.bloomPass.threshold = post.bloom.threshold ?? 2.5;
    }
    for (const [name, material] of this._surfaces) this._applySurface(name, material);
  }

  // ---------------------------------------------------------------- surfaces

  _applySurface(name, material) {
    const p = this.params.surfaces[name];
    const lk = material.userData.lk;
    if (!p || !lk) return;
    if (p.color != null) material.color.set(p.color);
    material.roughness = p.roughness ?? material.roughness;
    material.metalness = p.metalness ?? material.metalness;
    lk.uniforms.uLkA.value.set(p.dirt ?? 0, p.wear ?? 0, p.rust ?? 0, p.wet ?? 0);
    lk.uniforms.uLkB.value.set(p.scale ?? 1, p.variation ?? 0.12, p.bump ?? 1, p.seed ?? 0);
    lk.uniforms.uLkC.value.set(p.size ?? 0, 0, 0, 0);
  }

  /**
   * A procedural surface material. `name` identifies it in `params.surfaces` (values there win over
   * `defaults`, so a saved look.json or the fitter controls it); `defaults.type` picks the recipe
   * (see SURFACE_TYPES), or pass a type as the name. Other defaults: color, roughness, metalness, dirt,
   * wear, rust, wet (0..1), scale, variation, bump, size (pattern metres for concrete/tile/wood),
   * space ('world', or 'object' for things that move), plus any MeshStandardMaterial parameter.
   */
  surface(name, defaults = {}) {
    const existing = this._surfaces.get(name);
    if (existing) return existing;
    const { type: givenType, space = 'world', color = 0x9a9a9a, roughness, metalness, dirt, wear, rust, wet, scale, variation, bump, size, seed, ...rest } = defaults;
    const saved = this.params.surfaces[name] || {};
    const type = saved.type ?? givenType ?? (SURFACE_TYPES.includes(name) ? name : 'generic');
    const base = SURFACE_DEFAULTS[type] || SURFACE_DEFAULTS.generic;
    const material = new THREE.MeshStandardMaterial({ ...rest });
    material.name = `look:${name}`;
    if (!this.enabled) {
      material.color.set(saved.color ?? color);
      this._surfaces.set(name, material);
      return material;
    }
    const entry = {
      type, color: `#${new THREE.Color(color).getHexString()}`, roughness: roughness ?? base.roughness,
      metalness: metalness ?? base.metalness ?? 0, dirt: dirt ?? 0, wear: wear ?? 0, rust: rust ?? 0, wet: wet ?? 0,
      scale: scale ?? 1, variation: variation ?? 0.08, bump: bump ?? 1, size: size ?? 0, seed: seed ?? (this._surfaces.size * 0.37) % 1,
      ...saved, type,
    };
    this.params.surfaces[name] = entry;
    installSurface(material, type, space, this.low);
    if (type === 'glass') material.envMapIntensity = 1.4;
    this._surfaces.set(name, material);
    this._applySurface(name, material);
    return material;
  }

  /**
   * Give every plain-colour material under `root` a procedural surface, keeping its colour. The
   * type comes from `mesh.userData.surface` / `material.userData.surface`, else from words in the
   * material or mesh name (road, concrete, brick, wood, glass, metal ...), else 'generic'.
   * Textured, emissive-only, basic, line and shader materials are left alone.
   */
  adopt(root, { skip = null } = {}) {
    if (!this.enabled) return 0;
    this.kit.standardize(root, skip ? { skip } : {});
    const converted = new Map();
    let count = 0;
    root.traverse((mesh) => {
      if (!mesh.isMesh || mesh === this.sky || (skip && skip(mesh))) return;
      const list = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const next = list.map((material) => {
        if (!material?.isMeshStandardMaterial || material.userData.lk || material.map || material.transparent && material.opacity < 0.2) return material;
        if (converted.has(material)) return converted.get(material);
        const label = `${material.name || ''} ${mesh.name || ''}`.toLowerCase();
        const hinted = mesh.userData.surface || material.userData.surface || NAME_HINTS.find(([re]) => re.test(label))?.[1] || 'generic';
        const hex = material.color.getHexString();
        const name = (material.name && !material.name.startsWith('pbr')) ? material.name : `${hinted}-${hex}`;
        const dynamic = mesh.isSkinnedMesh || mesh.userData.dynamic || material.userData.dynamic;
        const surface = this.surface(name, {
          type: hinted, color: material.color, roughness: material.roughness, metalness: material.metalness,
          space: dynamic ? 'object' : 'world', emissive: material.emissive, emissiveIntensity: material.emissiveIntensity,
          transparent: material.transparent, opacity: material.opacity, side: material.side, flatShading: material.flatShading,
          vertexColors: material.vertexColors,
        });
        converted.set(material, surface);
        count++;
        return surface;
      });
      mesh.material = Array.isArray(mesh.material) ? next : next[0];
    });
    return count;
  }

  // ---------------------------------------------------------------- frame

  /** Render one frame. `focus` (a Vector3, default the camera) is where the sun's shadow box is centred. */
  render(delta, focus = null) {
    if (this.enabled) {
      this._focus.copy(focus || this.camera.getWorldPosition(this._focus));
      this.kit.followSun(this.sun, this._focus);
      if (this.gradePass) this.gradePass.material.uniforms.uSeed.value = (this._frame++ % 97) * 1.37;
    }
    this.kit.render(delta);
  }

  /**
   * Render the scene from a pose and return it as RGBA bytes (`width` x `height`, top row first).
   * pose: { position: [x, y, z], quaternion: [x, y, z, w] } or { position, target: [x, y, z] }, optional fov.
   */
  capture(pose, width = 160, height = 90) {
    const camera = this.camera;
    const saved = { position: camera.position.clone(), quaternion: camera.quaternion.clone(), fov: camera.fov };
    if (pose) {
      camera.position.fromArray(pose.position);
      if (pose.quaternion) camera.quaternion.fromArray(pose.quaternion); else if (pose.target) camera.lookAt(...pose.target);
      if (pose.fov && camera.isPerspectiveCamera) { camera.fov = pose.fov; camera.updateProjectionMatrix(); }
      camera.updateMatrixWorld(true);
    }
    const grain = this.gradePass?.material.uniforms.uGrain;
    const keptGrain = grain?.value;
    if (grain) grain.value = 0;  // a measurement must not depend on the frame counter
    this.render(0);
    if (grain) grain.value = keptGrain;
    if (!this._captureCanvas || this._captureCanvas.width !== width || this._captureCanvas.height !== height) {
      this._captureCanvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height)
        : Object.assign(document.createElement('canvas'), { width, height });
      this._captureContext = this._captureCanvas.getContext('2d', { willReadFrequently: true });
    }
    this._captureContext.drawImage(this.renderer.domElement, 0, 0, width, height);
    const pixels = this._captureContext.getImageData(0, 0, width, height).data;
    if (pose) {
      camera.position.copy(saved.position);
      camera.quaternion.copy(saved.quaternion);
      if (camera.isPerspectiveCamera && camera.fov !== saved.fov) { camera.fov = saved.fov; camera.updateProjectionMatrix(); }
      camera.updateMatrixWorld(true);
    }
    return pixels;
  }

  /** Every number a fitter may tune: [{ path, min, max, wrap? }], paths into `params`. */
  fitSpace() {
    const room = this.params.sky.mode === 'room';
    const space = room ? [
      { path: 'sky.room.level', min: 0.05, max: 3 },
    ] : [
      { path: 'sky.sunAzimuth', min: 0, max: 360, wrap: true }, { path: 'sky.sunElevation', min: -12, max: 85 },
      { path: 'sky.haze', min: 0, max: 1 }, { path: 'sky.clouds', min: 0, max: 1 }, { path: 'sky.brightness', min: 0.2, max: 3 },
      { path: 'fog.density', min: 0, max: 0.05 }, { path: 'fog.height', min: 3, max: 200 },
    ];
    space.push({ path: 'sky.ambient', min: 0.1, max: 3 }, { path: 'post.exposure', min: 0.2, max: 4 },
      { path: 'post.contrast', min: 0.6, max: 1.6 }, { path: 'post.saturation', min: 0, max: 1.8 },
      { path: 'post.temperature', min: -1, max: 1 }, { path: 'post.tint', min: -1, max: 1 },
      { path: 'post.lift', min: -0.1, max: 0.2 }, { path: 'post.vignette', min: 0, max: 0.8 });
    for (const [name, p] of Object.entries(this.params.surfaces)) {
      const key = `surfaces.${name}`;
      space.push({ path: `${key}.color`, color: true }, { path: `${key}.roughness`, min: 0.03, max: 1 },
        { path: `${key}.dirt`, min: 0, max: 1 }, { path: `${key}.wet`, min: 0, max: 1 });
      if (p.type === 'painted_metal' || p.type === 'bare_metal') space.push({ path: `${key}.rust`, min: 0, max: 1 }, { path: `${key}.wear`, min: 0, max: 1 });
    }
    return space;
  }

  dispose() {
    this.sky.removeFromParent();
    this.sun.removeFromParent();
    this.ambient.removeFromParent();
    this._envTarget.dispose();
    this._pmrem.dispose();
    if (this._env) this._env.dispose();
  }
}

/**
 * Create the look for one renderer. `look` is a parameter object, or the URL of a look.json
 * (missing file = defaults). Options otherwise as createRenderKit. Sets `globalThis.__look`.
 */
export async function createLook({ look = null, ...options }) {
  let params = look && typeof look === 'object' ? look : {};
  if (typeof look === 'string') {
    try {
      const response = await fetch(look);
      if (response.ok) params = await response.json();
    } catch { params = {}; }
  }
  const instance = new Look({ ...options, params });
  await instance.ready;
  globalThis.__look = instance;
  return instance;
}
