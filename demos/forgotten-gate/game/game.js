import * as THREE from 'three';
import { createLook, qualityFromQuery } from './lib/render-kit/look.js';
import { installSceneProbe, installTopDownProbe } from './lib/render-kit/spatial.js';
import { buildCorridor, gateZ } from './corridor.js';

const startId = 'round-000-start';
const opening = { position: [0, 1.65, 0], yaw_deg: 0, pitch_deg: -0.25 };
const checkpoints = new Map([
  [startId, opening],
  ['round-001-start', { ...opening, position: [0, 1.65, -16.669] }],
  ['round-002-start', {
    position: [0, 1.65, -35.484], yaw_deg: 0, pitch_deg: -0.25, gateOpen: true,
  }],
]);
const movementKeys = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD']);
const walkSpeed = 1.12;
const mouseSensitivity = THREE.MathUtils.degToRad(0.1);
const maxPitch = THREE.MathUtils.degToRad(84);
const corridorFov = 60;
const doorwayFov = 124;

async function start() {
  const canvas = document.querySelector('canvas');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#202731');
  const camera = new THREE.PerspectiveCamera(32, 1, 0.045, 85);
  const query = new URLSearchParams(location.search);
  const checkpointId = query.get('checkpoint');
  const pose = checkpoints.get(checkpointId) ?? opening;
  let yaw = THREE.MathUtils.degToRad(pose.yaw_deg);
  let pitch = THREE.MathUtils.degToRad(pose.pitch_deg);
  camera.rotation.order = 'YXZ';
  camera.position.fromArray(pose.position);
  camera.rotation.set(pitch, -yaw, 0);

  function resizeCamera() {
    // Open the lens on approach to the gate and retain the wide view in the courtyard.
    const distanceBeforeGate = camera.position.z - gateZ;
    const wideAngle = 1 - THREE.MathUtils.smoothstep(distanceBeforeGate, 2.3, 6.8);
    const horizontalFov = THREE.MathUtils.degToRad(THREE.MathUtils.lerp(corridorFov, doorwayFov, wideAngle));
    camera.aspect = innerWidth / innerHeight;
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(horizontalFov / 2) / camera.aspect));
    camera.updateProjectionMatrix();
  }
  resizeCamera();
  renderer.setSize(innerWidth, innerHeight, false);
  const look = await createLook({
    renderer, scene, camera,
    width: innerWidth, height: innerHeight, maxPixelRatio: devicePixelRatio,
    assetBase: new URL('./assets/', import.meta.url).href,
    quality: qualityFromQuery(location.search, 'low'),
    look: './look.json',
  });
  look.sky.visible = true;
  if (look.kit.aoPass) look.kit.aoPass.enabled = false;
  const corridor = await buildCorridor(scene, look, { gateOpen: pose.gateOpen });
  const eyeHeight = 1.65;
  const keys = new Set();

  canvas.addEventListener('click', () => {
    canvas.focus({ preventScroll: true });
    if (document.pointerLockElement !== canvas) canvas.requestPointerLock?.()?.catch(() => {});
  });
  document.addEventListener('mousemove', (event) => {
    // A focused view can also track the mouse on browsers that decline pointer capture.
    const focusedView = event.target === canvas && document.activeElement === canvas;
    if (document.pointerLockElement !== canvas && !focusedView) return;
    yaw = THREE.MathUtils.euclideanModulo(yaw + event.movementX * mouseSensitivity + Math.PI, 2 * Math.PI) - Math.PI;
    pitch = THREE.MathUtils.clamp(pitch - event.movementY * mouseSensitivity, -maxPitch, maxPitch);
    camera.rotation.set(pitch, -yaw, 0);
  });
  addEventListener('keydown', (event) => {
    if (event.code === 'KeyE') {
      event.preventDefault();
      if (!event.repeat) corridor.interact(camera.position);
      return;
    }
    if (!movementKeys.has(event.code)) return;
    event.preventDefault();
    if (document.activeElement !== canvas) canvas.focus({ preventScroll: true });
    keys.add(event.code);
  });
  addEventListener('keyup', (event) => keys.delete(event.code));
  addEventListener('blur', () => keys.clear());
  document.addEventListener('pointerlockchange', () => {
    if (document.pointerLockElement === canvas) return;
    keys.clear();
    canvas.blur();
  });
  addEventListener('resize', () => {
    resizeCamera();
    look.setSize(innerWidth, innerHeight, devicePixelRatio);
  });

  installSceneProbe({
    scene, camera,
    getShot: () => checkpoints.has(checkpointId) ? checkpointId : 'spawn',
    groundHeightAt: corridor.groundHeightAt,
  });
  installTopDownProbe({ renderer, scene, getCentre: () => camera.position });

  let lastFrame;
  let elapsed = 0;
  function frame(now) {
    const dt = lastFrame === undefined ? 0 : THREE.MathUtils.clamp((now - lastFrame) / 1000, 0, 0.2);
    lastFrame = now;
    elapsed += dt;
    corridor.update(elapsed, dt);
    const forward = Number(keys.has('KeyW')) - Number(keys.has('KeyS'));
    const right = Number(keys.has('KeyD')) - Number(keys.has('KeyA'));
    if (forward || right) {
      // Short collision steps keep walking speed consistent through slow frames.
      const steps = Math.max(1, Math.ceil(dt / 0.05));
      const distance = walkSpeed * dt / (steps * Math.hypot(forward, right));
      const dx = (Math.sin(yaw) * forward + Math.cos(yaw) * right) * distance;
      const dz = (-Math.cos(yaw) * forward + Math.sin(yaw) * right) * distance;
      for (let step = 0; step < steps; step++) {
        corridor.move(camera.position, dx, dz);
      }
      resizeCamera();
    }
    const ground = corridor.groundHeightAt(camera.position.x, camera.position.z);
    camera.position.y = THREE.MathUtils.damp(camera.position.y, ground + eyeHeight, 18, dt);
    look.render(dt);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

start().catch((error) => {
  const message = document.querySelector('#load-error');
  message.textContent = 'The Forgotten Gate could not load.';
  message.hidden = false;
  console.error(error);
  throw error;
});
