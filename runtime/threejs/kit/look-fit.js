// Look fitter: tune a Look's numbers until the build's frames match reference frames.
//
// The build is rendered from the reference's camera poses (look.capture) and compared with the
// reference pictures; a derivative-free search moves every parameter listed by look.fitSpace()
// to lower the difference. Rendering is repeatable and takes milliseconds on a GPU, so this is a
// plain optimisation: no model call, nothing compiled, a few thousand frames.
//
// The comparison is made on a coarse grid of colour statistics (mean and spread of lightness and
// two colour axes per cell, plus the frame's lightness histogram), not pixel by pixel, so a camera
// or a wall that is a little off does not pull the colours the wrong way.

const GRID = [8, 5];
const FINE = [16, 9];  // lightness only: where the shadows and the bright faces are
const BINS = 12;

function oklab(r, g, b) {
  // sRGB bytes -> OKLab
  const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
  r = lin(r); g = lin(g); b = lin(b);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
          1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
          0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}

/**
 * Colour statistics of an RGBA frame: per grid cell [meanL, meanA, meanB, stdL, stdChroma], a finer
 * lightness grid, and a lightness histogram. Pixels with alpha 0 in `mask` (default: the frame itself)
 * are left out, as is the outer `margin` fraction of the frame.
 */
export function frameStats(pixels, width, height, margin = 0, mask = pixels) {
  const [gx, gy] = GRID;
  const x0 = Math.round(width * margin), x1 = width - x0, y0 = Math.round(height * margin), y1 = height - y0;
  const cells = Array.from({ length: gx * gy }, () => [0, 0, 0, 0, 0, 0, 0]);
  const histogram = new Float64Array(BINS);
  const fine = new Float64Array(FINE[0] * FINE[1] * 2);
  let total = 0;
  for (let y = y0; y < y1; y++) {
    const cy = Math.min(gy - 1, Math.floor(((y - y0) / (y1 - y0)) * gy));
    for (let x = x0; x < x1; x++) {
      const i = (y * width + x) * 4;
      if (mask[i + 3] === 0) continue;
      const [L, A, B] = oklab(pixels[i], pixels[i + 1], pixels[i + 2]);
      const cell = cells[cy * gx + Math.min(gx - 1, Math.floor(((x - x0) / (x1 - x0)) * gx))];
      cell[0] += L; cell[1] += A; cell[2] += B; cell[3] += L * L; cell[4] += A * A + B * B; cell[5] += 1;
      histogram[Math.min(BINS - 1, Math.floor(L * BINS))] += 1;
      const f = (Math.min(FINE[1] - 1, Math.floor(((y - y0) / (y1 - y0)) * FINE[1])) * FINE[0]
        + Math.min(FINE[0] - 1, Math.floor(((x - x0) / (x1 - x0)) * FINE[0]))) * 2;
      fine[f] += L; fine[f + 1] += 1;
      total += 1;
    }
  }
  const out = cells.map((c) => {
    if (!c[5]) return null;
    const n = c[5], L = c[0] / n, A = c[1] / n, B = c[2] / n;
    return [L, A, B, Math.sqrt(Math.max(0, c[3] / n - L * L)), Math.sqrt(Math.max(0, c[4] / n - A * A - B * B))];
  });
  let run = 0;
  const cumulative = Array.from(histogram, (v) => (run += v / Math.max(1, total)));
  const light = Array.from({ length: FINE[0] * FINE[1] }, (_, i) => (fine[i * 2 + 1] ? fine[i * 2] / fine[i * 2 + 1] : null));
  return { cells: out, cumulative, light };
}

/** Distance between two frameStats: 0 = same; about 1 = as different as black and mid grey. */
export function statsDistance(a, b) {
  let sum = 0, n = 0;
  for (let i = 0; i < a.cells.length; i++) {
    const p = a.cells[i], q = b.cells[i];
    if (!p || !q) continue;
    sum += Math.abs(p[0] - q[0]) + 1.5 * (Math.abs(p[1] - q[1]) + Math.abs(p[2] - q[2])) + 0.6 * Math.abs(p[3] - q[3]) + 0.6 * Math.abs(p[4] - q[4]);
    n++;
  }
  let emd = 0;
  for (let i = 0; i < a.cumulative.length; i++) emd += Math.abs(a.cumulative[i] - b.cumulative[i]);
  let light = 0, m = 0;
  for (let i = 0; i < a.light.length; i++) if (a.light[i] !== null && b.light[i] !== null) { light += Math.abs(a.light[i] - b.light[i]); m++; }
  return 2 * ((n ? sum / n : 0) + 0.5 * emd / a.cumulative.length + (m ? light / m : 0));
}

const get = (object, path) => path.split('.').reduce((o, k) => (o == null ? undefined : o[k]), object);
function patchFor(path, value) {
  const keys = path.split('.');
  const root = {};
  keys.reduce((o, k, i) => (o[k] = i === keys.length - 1 ? value : {}), root);
  return root;
}
const hexToRgb = (hex) => { const v = parseInt(String(hex).replace('#', ''), 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255].map((c) => c / 255); };
const rgbToHex = (rgb) => `#${rgb.map((c) => Math.round(Math.min(1, Math.max(0, c)) * 255).toString(16).padStart(2, '0')).join('')}`;

/**
 * Fit `look` to reference shots.
 *
 * @param {Look} look
 * @param {Array<{pose: object, pixels: Uint8ClampedArray}>} shots  Reference RGBA frames (`width` x `height`,
 *        alpha 0 = ignore that pixel) with the camera pose each was seen from (see Look.capture).
 * @param {object} [o]
 * @param {number} [o.width=160] @param {number} [o.height=90]
 * @param {number} [o.margin=0]        Outer fraction of the frame to ignore (HUD).
 * @param {number} [o.sweeps=8]        Passes over all parameters.
 * @param {number} [o.budgetMs=180000] Stop after this long.
 * @param {(path: string) => boolean} [o.include]  Which fitSpace paths to tune (default all).
 * @returns {{before: number, after: number, evaluations: number, ms: number, changed: object, params: object, perShot: number[][]}}
 */
export function fitLook(look, shots, { width = 160, height = 90, margin = 0, sweeps = 8, budgetMs = 180000, include = null } = {}) {
  const started = performance.now();
  const targets = shots.map((shot) => frameStats(shot.pixels, width, height, margin));
  let evaluations = 0;
  // The build is measured through each reference's own mask (privacy boxes, HUD margin).
  const perShot = () => shots.map((shot, i) => statsDistance(
    frameStats(look.capture(shot.pose, width, height), width, height, margin, shot.pixels), targets[i]));
  const loss = () => { evaluations++; const d = perShot(); return d.reduce((a, b) => a + b, 0) / d.length; };

  // One scalar per number; a colour is three.
  const scalars = [];
  for (const item of look.fitSpace()) {
    if (include && !include(item.path)) continue;
    if (item.color) {
      const rgb = hexToRgb(get(look.params, item.path) ?? '#808080');
      rgb.forEach((_, k) => scalars.push({ path: item.path, min: 0, max: 1, step: 0.1, minStep: 0.006,
        read: () => rgb[k], write: (v) => { rgb[k] = v; look.set(patchFor(item.path, rgbToHex(rgb))); } }));
    } else {
      const range = item.max - item.min;
      scalars.push({ ...item, step: range * 0.15, minStep: range * 0.004,
        read: () => get(look.params, item.path), write: (v) => look.set(patchFor(item.path, v)) });
    }
  }
  const fix = (s, v) => (s.wrap ? s.min + ((((v - s.min) % (s.max - s.min)) + (s.max - s.min)) % (s.max - s.min)) : Math.min(s.max, Math.max(s.min, v)));
  const initial = new Map(scalars.map((s) => [s, s.read()]));
  const before = loss();
  const beforeShots = perShot();
  let best = before;

  // The sun's direction has several local optima (a shadow on the wrong side can score like one on
  // the right side): try a coarse grid first.
  // It is repeated after the first passes: once colours and exposure are close, shadows decide.
  const azimuth = scalars.find((s) => s.path === 'sky.sunAzimuth'), elevation = scalars.find((s) => s.path === 'sky.sunElevation');
  const sunGrid = () => {
    if (!azimuth || !elevation) return;
    let pick = [azimuth.read(), elevation.read()];
    for (const el of [6, 18, 32, 48, 66]) {
      for (let az = 0; az < 360; az += 24) {
        azimuth.write(az); elevation.write(el);
        const value = loss();
        if (value < best - 1e-5) { best = value; pick = [az, el]; }
      }
    }
    azimuth.write(pick[0]); elevation.write(pick[1]);
    azimuth.step = Math.max(azimuth.step, 12); elevation.step = Math.max(elevation.step, 6);
  };
  sunGrid();

  // Pattern search: try each number up and down, keep what lowers the loss, halve the step otherwise.
  let order = scalars.slice();
  for (let sweep = 0; sweep < sweeps && performance.now() - started < budgetMs; sweep++) {
    let improved = false;
    for (const s of order) {
      if (s.dead || s.step < s.minStep) continue;
      const current = s.read();
      let bestValue = current, bestLoss = best, moved = false, sensitive = false;
      for (const direction of [1, -1]) {
        const candidate = fix(s, current + direction * s.step);
        if (candidate === current) continue;
        s.write(candidate);
        const value = loss();
        if (Math.abs(value - best) > 1e-7) sensitive = true;
        if (value < bestLoss - 1e-5) { bestLoss = value; bestValue = candidate; moved = true; }
      }
      s.write(bestValue);
      if (moved) { best = bestLoss; s.step *= 1.25; improved = true; } else { s.step *= 0.5; }
      if (!sensitive && sweep === 0) s.dead = true;  // nothing in these shots shows this parameter
      if (performance.now() - started > budgetMs) break;
    }
    order = order.filter((s) => !s.dead);
    if (sweep === 0 || sweep === 2) sunGrid();
    if (!improved && order.every((s) => s.step < s.minStep)) break;
  }

  const changed = {};
  for (const s of scalars) {
    const value = get(look.params, s.path);
    if (JSON.stringify(value) !== JSON.stringify(initial.get(s)) || typeof value === 'string') {
      const rounded = typeof value === 'number' ? Math.round(value * 1e4) / 1e4 : value;
      Object.assign(changed, mergeDeep(changed, patchFor(s.path, rounded)));
    }
  }
  look.apply();
  return { before, after: best, evaluations, ms: Math.round(performance.now() - started), changed,
           params: JSON.parse(JSON.stringify(look.params)), perShot: [beforeShots, perShot()],
           untouched: scalars.filter((s) => s.dead).map((s) => s.path).filter((p, i, a) => a.indexOf(p) === i) };
}

function mergeDeep(target, patch) {
  for (const [key, value] of Object.entries(patch)) {
    if (value && typeof value === 'object') target[key] = mergeDeep(target[key] && typeof target[key] === 'object' ? target[key] : {}, value);
    else target[key] = value;
  }
  return target;
}

/**
 * Decode an image URL (or data URL) to RGBA bytes at `width` x `height`. Pure black pixels (boxes
 * burnt into a reference) get alpha 0 so they are ignored.
 */
export async function loadPixels(url, width = 160, height = 90) {
  const bitmap = await createImageBitmap(await (await fetch(url)).blob());
  const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : Object.assign(document.createElement('canvas'), { width, height });
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height).data;
  for (let i = 0; i < pixels.length; i += 4) if (pixels[i] + pixels[i + 1] + pixels[i + 2] === 0) pixels[i + 3] = 0;
  return pixels;
}
