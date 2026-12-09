import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { tagObject } from './lib/render-kit/spatial.js';

const archZ = -11.85;
export const gateZ = -33.2;
const backZ = 5;
const halfWidth = 5.65;
const innerWidth = 5.22;
const playerRadius = 0.29;
const sillBack = gateZ - 0.45;
const landingLength = 4.6;
const landingEnd = sillBack - landingLength;
const gateReach = 3.75;
const gateOpenSeconds = 0.95;
const gateOpenAngle = THREE.MathUtils.degToRad(98);
const kitIds = ['wall_solid', 'floor_tile_large', 'pillar', 'wall_broken', 'column', 'rubble_large'];

async function loadKit() {
  const response = await fetch(new URL('./assets/kit/catalog.json', import.meta.url));
  if (!response.ok) throw new Error('Ruins kit catalog could not be loaded.');
  const { assets } = await response.json();
  const loader = new GLTFLoader();
  const models = await Promise.all(kitIds.map(async (id) => {
    const entry = assets.find((asset) => asset.id === id);
    if (!entry) throw new Error('Missing catalog asset ' + id);
    const { scene } = await loader.loadAsync(new URL(entry.path, import.meta.url).href);
    return [id, scene];
  }));
  return new Map(models);
}

// The seed depends on each stone's coordinates, so extending the corridor preserves earlier stones.
function variation(x, y, z) {
  const value = Math.sin(x * 78.233 + y * 36.177 + z * 19.193) * 43758.5453;
  return value - Math.floor(value);
}

function tracePolygon(path, points) {
  points.forEach(([x, y], index) => {
    if (index === 0) path.moveTo(x, y);
    else path.lineTo(x, y);
  });
  path.closePath();
  return path;
}

function beveledGeometry(points, depth, bevel, opening) {
  const outline = tracePolygon(new THREE.Shape(), points);
  if (opening) outline.holes.push(tracePolygon(new THREE.Path(), opening));
  const geometry = new THREE.ExtrudeGeometry(outline, {
    depth: depth - 2 * bevel, bevelEnabled: true, bevelThickness: bevel,
    bevelSize: bevel, bevelSegments: 2, steps: 1, curveSegments: 1,
  });
  return geometry.translate(0, 0, bevel - depth / 2);
}

function chamferedRectangle(width, height, cut) {
  const x = width / 2;
  const y = height / 2;
  return [
    [-x + cut, -y], [x - cut, -y], [x, -y + cut], [x, y - cut],
    [x - cut, y], [-x + cut, y], [-x, y - cut], [-x, -y + cut],
  ];
}

function chippedRectangle(width, height, cut, seed, y, z) {
  const x = width / 2;
  const top = height / 2;
  const chip = (corner) => cut * (0.42 + variation(seed + corner, y, z));
  return [
    [-x + chip(1), -top], [x - chip(2), -top], [x, -top + chip(3)],
    [x - chip(4) * 0.12, top - chip(5)], [x - chip(6), top],
    [-x + chip(7), top - chip(8) * 0.12], [-x, top - chip(9)], [-x, -top + chip(10)],
  ];
}

export async function buildCorridor(scene, look, { gateOpen = false } = {}) {
  const kit = await loadKit();
  const colliders = [];
  const stoneGeometries = new Map();
  const kitMaterials = new Map();

  function surface(name, color, roughness) {
    return look.surface(name, {
      type: 'generic', color, roughness, variation: 0.18, dirt: 0.12, bump: 0.1,
    });
  }
  const mortar = surface('mortar', '#303640', 0.98);
  const wall = surface('wall', '#646b73', 0.92);
  const arch = surface('arch', '#b5a18a', 0.88);
  const pillar = surface('pillar', '#8c867e', 0.88);
  const gateStone = surface('gate-stone', '#535961', 0.95);
  const gateInset = surface('gate-inset', '#585f67', 0.91);
  const floorStones = ['#6a6970', '#72716f', '#6e6e75', '#636871', '#696d74']
    .map((color, index) => surface(index === 0 ? 'floor' : 'floor-stone-' + index, color, 0.93));
  const wallStones = ['#56606d', '#5b616b', '#535d69', '#5a616d', '#515966']
    .map((color, index) => surface('ashlar-' + index, color, 0.93));
  const bronze = look.surface('gate', {
    type: 'bare_metal', color: '#a68857', roughness: 0.65, metalness: 0.28, variation: 0.05, bump: 0.15,
  });
  const flameShell = new THREE.MeshBasicMaterial({ color: '#ffb53f', toneMapped: false });
  const flameCore = new THREE.MeshBasicMaterial({ color: '#fff0a1', toneMapped: false });
  const iron = new THREE.MeshStandardMaterial({ color: '#5c4532', roughness: 0.79, metalness: 0.18 });

  function mount(object, parent, x, y, z) {
    object.position.set(x, y, z);
    parent.add(object);
    return object;
  }

  function mesh(geometry, material, x, y, z, parent = scene) {
    const object = new THREE.Mesh(geometry, material);
    object.receiveShadow = true;
    return mount(object, parent, x, y, z);
  }

  function block(x, y, z, w, h, d, material, parent = scene) {
    return mesh(new THREE.BoxGeometry(w, h, d), material, x, y, z, parent);
  }

  function stone(x, y, z, w, h, d, material, parent = scene, bevel = 0.055) {
    const key = [w, h, d, bevel].join('/');
    if (!stoneGeometries.has(key)) {
      const outline = chamferedRectangle(w - 2 * bevel, h - 2 * bevel, bevel * 0.55);
      stoneGeometries.set(key, beveledGeometry(outline, d, bevel));
    }
    return mesh(stoneGeometries.get(key), material, x, y, z, parent);
  }

  function ashlar(x, y, z, w, h, d, stones, parent, bevel) {
    const cut = Math.min(0.16, Math.min(w, h) * 0.15);
    const outline = chippedRectangle(w - 2 * bevel, h - 2 * bevel, cut, x, y, z);
    const material = stones[Math.floor(variation(x, y + 0.9, z) * stones.length)];
    return mesh(beveledGeometry(outline, d, bevel), material, x, y, z, parent);
  }

  function kitPiece(id, x, y, z, scale, tint, parent = scene) {
    const object = kit.get(id).clone(true);
    const materialId = id + '/' + tint;
    object.traverse((part) => {
      if (!part.isMesh) return;
      if (!kitMaterials.has(materialId)) {
        const material = part.material.clone();
        material.color.set(tint);
        material.roughness = 0.88;
        kitMaterials.set(materialId, material);
      }
      part.material = kitMaterials.get(materialId);
      part.receiveShadow = true;
    });
    object.scale.set(...scale);
    return mount(object, parent, x, y, z);
  }

  function barrier(x, z, width, depth, yaw = 0) {
    const collider = {
      x, z, halfWidth: width / 2, halfDepth: depth / 2,
      cos: Math.cos(yaw), sin: Math.sin(yaw),
    };
    colliders.push(collider);
    return collider;
  }

  function ceiling(x, y, z, width, depth) {
    mesh(new THREE.PlaneGeometry(width, depth), wall, x, y, z).rotation.x = Math.PI / 2;
  }

  // The level slab lane and its uninterrupted central joint.
  const floorBack = backZ + 0.5;
  block(0, -0.15, (sillBack + floorBack) / 2, 2 * halfWidth + 0.6, 0.2, floorBack - sillBack, mortar);
  const floorColumns = [-5.68, -3.03, 0, 3.03, 5.68];
  for (let row = 0; row < 12; row++) {
    const start = 5.35 - row * 3.55 + 1.775;
    const end = Math.max(start - 3.55, sillBack);
    const z = (start + end) / 2;
    const length = start - end;
    for (let column = 0; column < 4; column++) {
      const left = floorColumns[column];
      const width = floorColumns[column + 1] - left;
      const x = left + width / 2;
      kitPiece('floor_tile_large', x, -0.13, z, [width / 4, 1, length / 4], '#a9a9ae');
      const slab = ashlar(x, -0.083, z, width - 0.035, length - 0.04, 0.166, floorStones, scene, 0.061);
      slab.rotation.x = -Math.PI / 2;
    }
  }

  const approachWall = tagObject(new THREE.Group(), 'slate-wall', 'r000-approach-left-wall');
  scene.add(approachWall);
  for (const side of [-1, 1]) {
    for (const segment of [
      { first: archZ, last: backZ, width: halfWidth, height: 5.4 },
      { first: gateZ - 0.5, last: archZ, width: innerWidth, height: 5.0 },
    ]) {
      const span = segment.last - segment.first;
      const count = Math.ceil(span / 3.85);
      const length = span / count;
      const parent = side < 0 && segment.last === archZ ? approachWall : scene;
      for (let i = 0; i < count; i++) {
        const z = segment.first + (i + 0.5) * length;
        const masonry = kitPiece('wall_solid', side * (segment.width + 0.35), 0, z,
          [length / 4, segment.height / 4, 0.78], '#a8b0bc', parent);
        masonry.rotation.y = side * -Math.PI / 2;
        stone(side * (segment.width - 0.03), 0.22, z, 0.55, 0.43, length - 0.014, wall, parent);
      }
      const rows = [0.40, 1.61, 2.85, 4.16, segment.height];
      for (let row = 0; row < rows.length - 1; row++) {
        const height = rows[row + 1] - rows[row];
        const y = rows[row] + height / 2;
        let start = segment.first;
        let course = 0;
        while (start < segment.last - 0.05) {
          const width = 2.50 + variation(side + row, y, start) * 0.64;
          const firstWidth = row % 2 === 0 ? width : width * 0.53;
          const measured = Math.min(course === 0 ? firstWidth : width, segment.last - start);
          const length = segment.last - start - measured < 0.28 ? segment.last - start : measured;
          const face = ashlar(side * (segment.width - 0.03), y, start + length / 2,
            length - 0.022, height - 0.035, 0.43, wallStones, parent, 0.056);
          face.rotation.y = side * -Math.PI / 2;
          start += length;
          course++;
        }
      }
      barrier(side * (segment.width + 0.3), (segment.first + segment.last) / 2, 1.1, span);
    }
  }

  for (let column = -1; column <= 1; column++) {
    kitPiece('wall_solid', column * 3.82, 0, backZ + 0.5, [0.955, 1.35, 1], '#a8b0bc');
  }
  barrier(0, backZ + 0.5, 2 * halfWidth + 1, 1);

  // Each voussoir is a stone solid with a chipped bevel and a joint through the arch depth.
  const openingArch = tagObject(new THREE.Group(), 'stone-arch', 'r000-opening-arch');
  mount(openingArch, scene, 0, 0, archZ);
  const archColors = ['#a58b73', '#ac8f74', '#b7977b', '#a98b70', '#b09276'];
  const archStones = archColors.map((color, i) => surface('voussoir-' + i, color, 0.89));
  const spring = 1.59;
  const halfOpening = 3.47;
  for (let index = 0; index < 11; index++) {
    const keystone = index === 5;
    const start = (index * Math.PI / 11) + 0.014;
    const end = ((index + 1) * Math.PI / 11) - 0.014;
    const outerX = keystone ? 4.45 : 4.36;
    const outerY = keystone ? 3.63 : 3.47;
    const innerY = keystone ? 2.50 : 2.68;
    const points = [
      [Math.cos(start) * halfOpening, spring + Math.sin(start) * innerY],
      [Math.cos(start) * outerX, spring + Math.sin(start) * outerY],
      [Math.cos(end) * outerX, spring + Math.sin(end) * outerY],
      [Math.cos(end) * halfOpening, spring + Math.sin(end) * innerY],
    ];
    mesh(beveledGeometry(points, keystone ? 1.5 : 1.31, 0.045),
      archStones[(index * 3 + 1) % archStones.length], 0, 0, 0, openingArch);

    const beyondRing = (angle) => {
      const x = Math.cos(angle) * 4.30;
      const y = Math.sin(angle) * 3.43;
      const factor = Math.min(5.66 / Math.abs(x), 3.77 / y);
      return [x * factor, spring + y * factor];
    };
    const first = index * Math.PI / 11;
    const last = (index + 1) * Math.PI / 11;
    const outside = [
      [Math.cos(first) * 4.26, spring + Math.sin(first) * 3.39],
      beyondRing(first), beyondRing(last),
      [Math.cos(last) * 4.26, spring + Math.sin(last) * 3.39],
    ];
    mesh(beveledGeometry(outside, 0.65, 0.028), wallStones[index % wallStones.length], 0, 0, 0.06, openingArch);
  }
  for (const side of [-1, 1]) {
    const x = side * 3.93;
    stone(x, 0.28, 0, 1.27, 0.56, 1.5, arch, openingArch);
    stone(x, 1.05, 0.01, 0.94, 0.95, 1.32, archStones[2], openingArch);
    stone(x, 1.56, 0, 0.99, 0.18, 1.36, archStones[1], openingArch, 0.035);
    block(side * 4.97, 2.55, -0.10, 1.46, 5.10, 0.87, wall, openingArch);
    stone(side * 4.76, 0.3, 0.06, 1.45, 0.59, 1.44, archStones[3], openingArch);
    barrier(side * 4.68, archZ, 2.65, 1.47);
  }
  block(0, 5.35, -0.09, 11.35, 0.45, 0.8, wall, openingArch);

  const entrancePilaster = tagObject(new THREE.Group(), 'diamond-pilaster', 'r000-diamond-pilaster');
  mount(entrancePilaster, openingArch, -4.34, 0, 0.44);
  stone(0, 0.27, 0, 1.37, 0.54, 0.81, archStones[3], entrancePilaster);
  stone(0, 0.61, 0, 1.34, 0.25, 0.85, arch, entrancePilaster);
  stone(0, 1.86, 0, 1.19, 2.28, 0.72, archStones[1], entrancePilaster);
  stone(0, 1.87, 0.38, 0.78, 1.70, 0.13, archStones[3], entrancePilaster, 0.032);
  stone(0, 2.06, 0.49, 0.41, 0.41, 0.18, arch, entrancePilaster, 0.038).rotation.z = Math.PI / 4;
  stone(0, 3.11, 0, 1.32, 0.32, 0.83, archStones[2], entrancePilaster);
  stone(0, 3.44, 0, 1.45, 0.39, 0.92, archStones[1], entrancePilaster);

  const torch = tagObject(new THREE.Group(), 'amber-sconce', 'r000-amber-sconce');
  mount(torch, openingArch, 4.35, 2.49, 0.43);
  stone(0, -0.15, 0.04, 0.44, 0.80, 0.16, iron, torch, 0.033);
  for (const y of [-0.43, 0.15]) {
    mesh(new THREE.IcosahedronGeometry(0.054, 0), iron, 0, y, 0.13, torch);
  }
  block(0, -0.085, 0.27, 0.14, 0.16, 0.4, iron, torch).rotation.x = 0.34;
  const basket = mount(new THREE.Group(), torch, 0, 0, 0.41);
  mesh(new THREE.CylinderGeometry(0.13, 0.087, 0.27, 6), iron, 0, 0.06, 0, basket);
  mesh(new THREE.CylinderGeometry(0.29, 0.18, 0.13, 8), iron, 0, 0.205, 0, basket);

  const rim = mesh(new THREE.TorusGeometry(0.325, 0.032, 5, 8), iron, 0, 0.58, 0, basket);
  rim.rotation.x = Math.PI / 2;
  for (let index = 0; index < 8; index++) {
    const support = mount(new THREE.Group(), basket, 0, 0, 0);
    support.rotation.y = index * Math.PI / 4;
    block(0, 0.43, 0.30, 0.046, 0.48, 0.046, iron, support).rotation.x = 0.16;
  }
  const ember = mount(new THREE.Group(), basket, 0, 0.26, 0);
  mesh(new THREE.CylinderGeometry(0.095, 0.23, 0.40, 6), flameShell, 0, 0.20, 0, ember);
  mesh(new THREE.ConeGeometry(0.16, 0.57, 6), flameCore, 0.014, 0.33, 0.04, ember).rotation.z = -0.12;
  const torchIntensity = 37;
  const torchLight = new THREE.PointLight('#ff9227', torchIntensity, 10.0, 2);
  mount(torchLight, scene, 4.14, 3.02, archZ + 1.18);
  mount(new THREE.PointLight('#e29c57', 5.8, 6.5, 2), scene, 3.40, 1.24, archZ + 1.52);

  const beam = tagObject(new THREE.Group(), 'stone-ceiling-beam', 'r000-approach-ceiling-beam');
  scene.add(beam);
  // The first bay has a broad masonry footing that tapers into the left wall.
  const footingZ = -16.30;
  const footingOutline = [[-5.40, 0.05], [-4.21, 0.05], [-4.73, 0.74], [-5.18, 1.26], [-5.40, 1.26]];
  mesh(beveledGeometry(footingOutline, 7.85, 0.045), wallStones[1], 0, 0, footingZ, approachWall);
  barrier(-4.81, footingZ, 1.2, 7.85);
  for (const side of [-1, 1]) {
    stone(side * 4.73, 4.62, (gateZ + archZ) / 2, 0.96, 0.54, archZ - gateZ, wall, beam);
    stone(side * 4.55, 4.35, (gateZ + archZ) / 2, 0.59, 0.16, archZ - gateZ, pillar, beam);
    if (side > 0) {
      const returnYaw = 0.065;
      const returnStone = stone(4.83, 0.37, -18.85, 0.71, 0.7, 8.8, wall);
      returnStone.rotation.y = returnYaw;
      barrier(returnStone.position.x, returnStone.position.z, 0.71, 8.8, returnYaw);
    }

    for (const [index, x, z, height] of [[0, 3.91, -23.55, 4.31], [1, 2.83, -29.9, 3.82]]) {
      if (index === 0) {
        stone(side * 4.75, height / 2, z, 0.79, height, 1.23, wall);
        barrier(side * 4.75, z, 0.79, 1.23);
      }
      const post = kitPiece('pillar', side * x, 0, z, [1.11, height / 4, 1.18], '#b1b4b8');
      tagObject(post, 'engaged-pier', 'r000-' + (side < 0 ? 'left' : 'right') + '-pier-' + index);
      barrier(side * x, z, 1.65, 1.75);
    }
  }
  for (const z of [-15.0, -23.7, -30.0]) {
    stone(0, 4.60, z, 10.6, 0.55, 0.83, wall, beam);
  }
  for (const z of [-8.1, -2.4, 3.3]) {
    stone(0, 5.14, z, 11.45, 0.54, 0.55, archStones[3]);
  }
  ceiling(0, 5.27, (archZ + backZ) / 2, 2 * halfWidth + 0.3, backZ - archZ);
  ceiling(0, 4.94, (gateZ + archZ) / 2, 2 * innerWidth + 0.4, archZ - gateZ + 0.3);

  // Keep the original gate silhouette and leave a real aperture through the end wall.
  const gate = tagObject(new THREE.Group(), 'sealed-stone-gate', 'r000-twin-leaf-gate');
  mount(gate, scene, 0, 0, gateZ);
  const jamb = tagObject(new THREE.Group(), 'doorway-recess', 'r001-gate-jamb-reveal');
  gate.add(jamb);
  const outline = [[-2.44, 0.04], [2.44, 0.04], [2.44, 2.52], [1.70, 3.32], [-1.70, 3.32], [-2.44, 2.52]];
  const aperture = [[-2.21, 0.12], [2.21, 0.12], [2.21, 2.48], [1.60, 3.10], [-1.60, 3.10], [-2.21, 2.48]];
  mesh(beveledGeometry(outline, 0.72, 0.06, aperture), pillar, 0, 0, -0.20, jamb);
  const perimeter = [[-2.26, 0.08], [2.26, 0.08], [2.26, 2.50], [1.62, 3.12], [-1.62, 3.12], [-2.26, 2.50]];
  for (let i = 0; i < perimeter.length; i++) {
    const [ax, ay] = perimeter[i];
    const [bx, by] = perimeter[(i + 1) % perimeter.length];
    stone((ax + bx) / 2, (ay + by) / 2, 0.24, Math.hypot(bx - ax, by - ay), 0.078, 0.086,
      bronze, jamb, 0.016).rotation.z = Math.atan2(by - ay, bx - ax);
  }

  const flank = tagObject(new THREE.Group(), 'gate-masonry', 'r001-gate-flank-masonry');
  mount(flank, scene, 0, 0, gateZ);
  const headStone = surface('gate-head-course', '#23303f', 0.94);
  const crown = [[-2.48, 2.50], [-1.70, 3.30], [1.70, 3.30], [2.48, 2.50], [2.48, 5.12], [-2.48, 5.12]];
  mesh(beveledGeometry(crown, 1.04, 0.027), wall, 0, 0, -0.71, flank);
  for (const side of [-1, 1]) {
    kitPiece('wall_solid', side * 3.92, 0, -0.72, [0.77, 1.27, 1], '#989fa8', flank);
    for (const [row, y] of [0.49, 1.49, 2.49, 3.49, 4.49].entries()) {
      const split = row % 2 === 0 ? 3.65 : 4.25;
      for (const [from, to] of [[2.40, split], [split, 5.49]]) {
        ashlar(side * (from + to) / 2, y, -0.22, to - from - 0.025, 0.965, 0.23, wallStones, flank, 0.045);
      }
    }
    barrier(side * 3.89, gateZ - 0.46, 3.38, 1.25);
  }
  for (const [x, width] of [[-1.68, 1.56], [0, 1.76], [1.68, 1.56]]) {
    ashlar(x, 3.66, -0.23, width - 0.02, 0.70, 0.28, wallStones, flank, 0.054);
    stone(x, 4.55, -0.27, width - 0.02, 1.08, 0.27, headStone, flank, 0.052);
  }
  for (const x of [-1.07, 1.07]) {
    stone(x, 3.49, -0.06, 0.42, 0.25, 0.24, wall, flank, 0.039);
  }

  const sill = tagObject(new THREE.Group(), 'slab-sill', 'r001-threshold-slab-contact');
  mount(sill, scene, 0, 0, gateZ);
  for (const side of [-1, 1]) {
    stone(side * 1.18, -0.065, -0.24, 2.34, 0.16, 0.61, floorStones[1], sill, 0.042);
  }

  let openingTime = gateOpen ? gateOpenSeconds : null;
  const leaves = [];
  for (const side of [-1, 1]) {
    const hingeX = side * 2.14;
    const hinge = mount(new THREE.Group(), gate, hingeX, 0, 0.18);
    const leaf = [[0.044, 0.13], [2.15, 0.13], [2.15, 2.46], [1.57, 3.0], [0.044, 3.0]];
    const panel = [[0.19, 0.28], [1.89, 0.28], [1.89, 2.37], [1.44, 2.75], [0.19, 2.75]];
    mesh(beveledGeometry(leaf.map(([x, y]) => [side * x - hingeX, y]), 0.24, 0.026),
      gateStone, 0, 0, 0, hinge);
    mesh(beveledGeometry(panel.map(([x, y]) => [side * x - hingeX, y]), 0.08, 0.025),
      gateInset, 0, 0, 0.13, hinge);
    stone(side * 0.085 - hingeX, 1.59, 0.16, 0.09, 2.91, 0.1, bronze, hinge, 0.017);
    if (side < 0) block(-hingeX - 0.035, 1.56, -0.105, 0.19, 2.88, 0.047, mortar, hinge);
    const localX = -side * 1.07;
    const localZ = 0.035;
    const collider = barrier(hingeX + localX, gateZ + hinge.position.z + localZ, 2.24, 0.36);
    leaves.push({ side, hinge, collider, localX, localZ });
  }

  function positionGateLeaves(progress) {
    for (const { side, hinge, collider, localX, localZ } of leaves) {
      const yaw = -side * progress * gateOpenAngle;
      hinge.rotation.y = yaw;
      collider.cos = Math.cos(yaw);
      collider.sin = Math.sin(yaw);
      collider.x = hinge.position.x + localX * collider.cos + localZ * collider.sin;
      collider.z = gateZ + hinge.position.z - localX * collider.sin + localZ * collider.cos;
    }
  }
  if (gateOpen) positionGateLeaves(1);

  // The original paired curb stones form the top step to the courtyard.
  const landing = tagObject(new THREE.Group(), 'stone-threshold-landing', 'r001-threshold-landing');
  scene.add(landing);
  const landingWidth = 5.45;
  const landingCenter = sillBack - landingLength / 2;
  const curbCenter = landingEnd + 0.11;
  const curbDepth = 0.39;
  const curbTop = 0.25;
  const curbOuterZ = curbCenter - curbDepth / 2;
  block(0, -0.28, landingCenter, landingWidth, 0.50, landingLength, mortar, landing);
  const bays = 3;
  const bayDepth = landingLength / bays;
  for (let row = 0; row < bays; row++) {
    const z = sillBack - (row + 0.5) * bayDepth;
    const joint = row === 1 ? 0.41 : 0;
    for (const [left, right] of [[-landingWidth / 2, joint], [joint, landingWidth / 2]]) {
      const slab = ashlar((left + right) / 2, -0.10, z,
        right - left - 0.035, bayDepth - 0.035, 0.20, floorStones, landing, 0.061);
      slab.rotation.x = -Math.PI / 2;
    }
  }
  for (const side of [-1, 1]) {
    const x = side * (landingWidth / 2 - 0.13);
    stone(x, 0.08, landingCenter - 0.21, 0.26, 0.30, landingLength - 0.42, wall, landing, 0.060);
    barrier(x, landingCenter, 0.26, landingLength);
    stone(side * landingWidth / 4, curbTop - 0.26, curbCenter,
      landingWidth / 2 - 0.025, 0.52, curbDepth, wallStones[3], landing, 0.068);
  }

  const ruins = tagObject(new THREE.Group(), 'distant-ruined-masonry', 'r001-moonlit-ruins');
  scene.add(ruins);
  const flankRuins = tagObject(new THREE.Group(), 'ruined-courtyard-flank', 'r002-right-ruin-flank');
  ruins.add(flankRuins);
  const sandWidth = 112;
  const sandDepth = 91;
  const sandStart = gateZ - 0.34;
  const sandZ = sandStart - sandDepth / 2;
  function sandHeight(x, z) {
    const distance = gateZ - z;
    const rise = THREE.MathUtils.smoothstep(distance, 4.5, 16);
    return -0.62 + rise * (0.23 * Math.sin(0.25 * x + 0.14 * distance)
      + 0.23 * Math.cos(distance * 0.28) + 0.11 * Math.sin(x * 0.6 - distance * 0.49));
  }

  // Blend the descent into the same sand surface and UV coordinates as the courtyard.
  const rampRun = 2.1;
  const rampHalfWidth = 2.83;
  function rampHeight(x, z) {
    const slope = 1 - THREE.MathUtils.clamp((curbOuterZ - z) / rampRun, 0, 1);
    const shoulder = 1 - THREE.MathUtils.smoothstep(Math.abs(x), 2.32, rampHalfWidth);
    const base = sandHeight(x, z);
    return THREE.MathUtils.lerp(base - 0.04, curbTop, shoulder * slope);
  }

  function sandSurface(width, depth, columns, rows, centerZ, heightAt) {
    const geometry = new THREE.PlaneGeometry(width, depth, columns, rows).rotateX(-Math.PI / 2);
    const { position, uv } = geometry.attributes;
    const colors = new Float32Array(position.count * 3);
    for (let i = 0; i < position.count; i++) {
      const x = position.getX(i);
      const z = centerZ + position.getZ(i);
      const lightness = 0.82 + 0.12 * Math.sin(x * 0.17 + z * 0.39) + 0.06 * Math.cos(x * 0.47 - z * 0.24);
      position.setY(i, heightAt(x, z));
      uv.setXY(i, x / sandWidth + 0.5, (sandStart - z) / sandDepth);
      colors.fill(lightness, i * 3, i * 3 + 3);
    }
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geometry.computeVertexNormals();
    return geometry;
  }
  const sand = look.kit.pbr('sand_01', {
    repeat: [sandWidth / 5.4, sandDepth / 5.4], tint: '#7c899e', normalScale: 0.75, vertexColors: true,
  });
  await sand.userData.loaded;
  mesh(sandSurface(sandWidth, sandDepth, 88, 72, sandZ, sandHeight), sand, 0, 0, sandZ);
  const rampOverlap = 0.12;
  const rampZ = curbOuterZ + (rampOverlap - rampRun) / 2;
  mesh(sandSurface(2 * rampHalfWidth, rampRun + rampOverlap, 24, 12, rampZ, rampHeight), sand, 0, 0, rampZ);

  const kitBounds = new Map(['wall_broken', 'column', 'rubble_large']
    .map((id) => [id, new THREE.Box3().setFromObject(kit.get(id))]));

  for (const [id, x, distance, scale, yaw, tint] of [
    ['wall_broken', -7.8, 16.8, [1.28, 0.48, 1.2], -0.27, '#717985'],
    ['column', -5.7, 19.3, [1.75, 2.35, 1.75], 0.19, '#9198a4'],
    ['rubble_large', -2.8, 22.4, [0.58, 0.32, 0.66], -0.37, '#666e7b'],
    ['wall_broken', 7.7, 19.7, [1.22, 0.65, 1.32], 0.34, '#727c8c'],
    ['column', 5.4, 22.8, [1.52, 1.78, 1.52], -0.28, '#929aa7'],
    ['column', 9.5, 17.4, [1.55, 2.21, 1.55], 0.58, '#868f9e'],
    ['rubble_large', 12.5, 24.4, [0.91, 0.40, 0.82], 0.32, '#697381'],
    ['wall_broken', -14.7, 28.2, [2.08, 0.57, 1.65], 0.20, '#627187'],
    ['wall_broken', 2.3, 31.5, [1.86, 0.42, 1.42], -0.31, '#65758c'],
    ['wall_broken', 17.5, 33.8, [1.53, 0.46, 1.58], -0.18, '#647184'],
  ]) {
    const z = gateZ - distance;
    const parent = x > 0 && distance < 25 ? flankRuins : ruins;
    kitPiece(id, x, sandHeight(x, z) - 0.06, z, scale, tint, parent).rotation.y = yaw;
    const bounds = kitBounds.get(id);
    const [sx, , sz] = scale;
    const localX = (bounds.min.x + bounds.max.x) * sx / 2;
    const localZ = (bounds.min.z + bounds.max.z) * sz / 2;
    barrier(x + localX * Math.cos(yaw) + localZ * Math.sin(yaw),
      z - localX * Math.sin(yaw) + localZ * Math.cos(yaw),
      (bounds.max.x - bounds.min.x) * sx, (bounds.max.z - bounds.min.z) * sz, yaw);
  }
  function scatterStone(x, z, size, yaw, parent = scene) {
    const rock = ashlar(x, sandHeight(x, z) + size * 0.11, z,
      size, size * 0.33, size * 0.73, wallStones, parent, size * 0.068);
    rock.rotation.y = yaw;
    if (size >= 0.75) barrier(x, z, size, size * 0.73, yaw);
  }

  for (let i = 0; i < 32; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const distance = 7 + variation(i, 1, 15) * 24.5;
    const x = side * (2.0 + variation(i, 0, 28) * 14.5);
    const z = gateZ - distance;
    const size = 0.3 + variation(i, 4, 9) * 1.12;
    scatterStone(x, z, size, variation(i, 8, 3) * Math.PI);
  }
  for (const [x, z, size, yaw] of [
    [17.3, -55.6, 0.94, 0.28], [21.8, -59.1, 0.58, -0.21],
    [19.7, -63.9, 1.14, -0.52], [25.3, -66.2, 0.79, 0.70],
  ]) {
    scatterStone(x, z, size, yaw, flankRuins);
  }
  const moon = new THREE.MeshBasicMaterial({ color: '#d1e2f2', toneMapped: false, fog: false });
  mesh(new THREE.SphereGeometry(0.53, 16, 10), moon, -7.2, 12.3, gateZ - 60);
  mount(new THREE.PointLight('#9db9ef', 245, 24, 2), scene, -4.3, 6.0, gateZ - 13);
  mount(new THREE.PointLight('#afc8f2', 1900, 38, 2), scene, -9.5, 12, gateZ - 28);
  mount(new THREE.PointLight('#9ab1d6', 230, 23, 2), scene, 19, 9.5, gateZ - 22.3);

  mount(new THREE.PointLight('#c1d3f1', 50, 24, 2), scene, -1.4, 3.06, -17.0);
  mount(new THREE.PointLight('#b7c9e8', 38, 20, 2), scene, 0.9, 3.24, -27.6);
  mount(new THREE.PointLight('#dfd5ca', 40, 19, 2), scene, -1.1, 3.62, -6.4);
  mount(new THREE.PointLight('#c3d5ed', 13, 9, 2), scene, 0, 2.85, gateZ + 3.1);

  function groundHeightAt(x, z) {
    if (z >= sandStart) return 0;
    if (Math.abs(x) <= landingWidth / 2 && z >= curbOuterZ) {
      return z <= curbCenter + curbDepth / 2 ? curbTop : 0;
    }
    const base = sandHeight(x, z);
    return z < curbOuterZ && z >= curbOuterZ - rampRun ? Math.max(base, rampHeight(x, z)) : base;
  }

  function blocked(x, z) {
    if (z < sandStart - sandDepth + playerRadius || Math.abs(x) > sandWidth / 2 - playerRadius) return true;
    if (z >= sandStart && Math.abs(x) > halfWidth) return true;
    return colliders.some((box) => {
      const offsetX = x - box.x;
      const offsetZ = z - box.z;
      const localX = offsetX * box.cos - offsetZ * box.sin;
      const localZ = offsetX * box.sin + offsetZ * box.cos;
      const dx = Math.max(Math.abs(localX) - box.halfWidth, 0);
      const dz = Math.max(Math.abs(localZ) - box.halfDepth, 0);
      return dx * dx + dz * dz < playerRadius * playerRadius;
    });
  }

  return {
    groundHeightAt,
    interact(position) {
      const distance = Math.hypot(position.x, position.z - (gateZ + 0.18));
      if (openingTime === null && distance <= gateReach) openingTime = 0;
    },
    move(position, dx, dz) {
      if (dx && !blocked(position.x + dx, position.z)) position.x += dx;
      if (dz && !blocked(position.x, position.z + dz)) position.z += dz;
    },
    update(seconds, dt) {
      const flicker = Math.sin(seconds * 5.1) + 0.45 * Math.sin(seconds * 12.3);
      torchLight.intensity = torchIntensity + 1.6 * flicker;
      ember.scale.y = 1 + 0.065 * flicker;
      if (openingTime === null || openingTime >= gateOpenSeconds) return;
      openingTime = Math.min(openingTime + dt, gateOpenSeconds);
      positionGateLeaves(THREE.MathUtils.smoothstep(openingTime, 0, gateOpenSeconds));
    },
  };
}
