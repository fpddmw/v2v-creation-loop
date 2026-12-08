"""Real headless Chromium E2E tests for `v2v.core.verify` (`replay`, `controls`, `look_fit`, `grade_match`, `seam`)."""

import json
import subprocess

from v2v.core import imagine, verify, workspace
from v2v.internal.ffmpeg import ffmpeg_exe

THREE_TEST_GAME_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>html, body { margin: 0; height: 100%; overflow: hidden; } canvas { display: block; width: 100%; height: 100%; }</style>
</head>
<body>
<script type="module">
import * as THREE from './lib/three.module.js';
import { createLook, qualityFromQuery } from './lib/render-kit/look.js';
import * as spatial from './lib/render-kit/spatial.js';

const params = new URLSearchParams(location.search);
const ckpt = params.get('checkpoint');
const width = window.innerWidth || 1280;
const height = window.innerHeight || 720;

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(width, height, false);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 200);
scene.add(camera);

const look = await createLook({
  renderer, scene, camera, width, height,
  maxPixelRatio: 1,
  quality: qualityFromQuery('?render=low'),
  look: 'look.json',
});

const floor = new THREE.Mesh(
  new THREE.BoxGeometry(80, 0.5, 80),
  look.surface('floor', { type: 'concrete', color: 0x6a727a })
);
floor.position.set(0, -0.25, 0);
scene.add(floor);

const pillarA = new THREE.Mesh(
  new THREE.BoxGeometry(1.4, 3.2, 1.4),
  look.surface('pillar', { type: 'plaster', color: 0xd4a373 })
);
pillarA.position.set(-2.2, 1.6, 0.0);
scene.add(pillarA);
spatial.tagObject(pillarA, 'pillar', 'r000-pillar-1');

const pillarB = new THREE.Mesh(
  new THREE.BoxGeometry(1.4, 3.2, 1.4),
  look.surface('pillar2', { type: 'brick', color: 0xa44a3f })
);
pillarB.position.set(2.2, 1.6, -4.0);
scene.add(pillarB);
spatial.tagObject(pillarB, 'pillar', 'r001-pillar-2');

look.adopt(scene);

const player = { x: 0, y: 1.65, z: 6.0, yaw: 0, pitch: 0 };
if (ckpt === 'round-001-start') {
  player.z = 3.0;
}
function syncCamera() {
  camera.position.set(player.x, player.y, player.z);
  camera.rotation.order = 'YXZ';
  camera.rotation.y = player.yaw;
  camera.rotation.x = player.pitch;
}
syncCamera();

spatial.installSceneProbe({
  getCamera: () => camera,
  scene,
  getShot: () => ckpt || 'spawn',
  groundHeightAt: () => 0,
});
spatial.installTopDownProbe({
  renderer,
  scene,
  getCentre: () => camera.position,
});

const held = new Set();
window.addEventListener('keydown', (e) => held.add(e.code));
window.addEventListener('keyup', (e) => held.delete(e.code));
renderer.domElement.addEventListener('click', () => renderer.domElement.requestPointerLock?.());
document.addEventListener('mousemove', (e) => {
  if (document.pointerLockElement === renderer.domElement) {
    player.yaw -= (e.movementX || 0) * (0.1 * Math.PI / 180);
    player.pitch = Math.max(-1.4, Math.min(1.4, player.pitch - (e.movementY || 0) * (0.1 * Math.PI / 180)));
  }
});

let last = performance.now();
function tick(now) {
  const dt = Math.min(Math.max((now - last) / 1000, 0), 0.05);
  last = now;
  const fwd = (held.has('KeyW') ? 1 : 0) - (held.has('KeyS') ? 1 : 0);
  const str = (held.has('KeyD') ? 1 : 0) - (held.has('KeyA') ? 1 : 0);
  const mag = Math.hypot(fwd, str);
  if (mag > 0) {
    const speed = 4.0;
    const nf = fwd / mag;
    const ns = str / mag;
    const sx = Math.sin(player.yaw);
    const cx = Math.cos(player.yaw);
    player.x += (-sx * nf + cx * ns) * speed * dt;
    player.z += (-cx * nf - sx * ns) * speed * dt;
  }
  syncCamera();
  look.render(dt);
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def test_real_chromium_replay_controls_look_fit_grade_and_seam(tmp_path):
    game = tmp_path / "game"
    workspace.init(game, engine="threejs", pbr_cache=tmp_path / "no-pbr")
    (game / "index.html").write_text(THREE_TEST_GAME_HTML, encoding="utf-8")
    (game / "creation_routes.json").write_text(
        json.dumps(
            {
                "outbound": [{"keys": ["KeyW"], "ms": 700, "dx": 0, "dy": 0}],
                "return_path": [{"keys": ["KeyS"], "ms": 700, "dx": 0, "dy": 0}],
            }
        ),
        encoding="utf-8",
    )

    clip = tmp_path / "ref.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x352:rate=12:duration=2.5", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    sched = imagine.compile_actions(
        [{"movement": "forward", "yaw": "gentle_right", "pitch": "still", "weight": 3}],
        latent_frames=12,
        out_path=tmp_path / "actions.json",
    )
    session_dir = tmp_path / "session"
    workspace.compile_trace(tmp_path / "actions.json", clip, session_dir=session_dir, title="E2E")

    # 1. Fixed-step replay
    replay_res = verify.replay(
        game, session_dir, tmp_path / "replay_out", checkpoint="round-000-start", seconds=2, every_seconds=1, align_videos=True
    )
    assert replay_res.passed, replay_res.issues
    assert "how_to_read" not in json.dumps(replay_res.raw)
    assert (tmp_path / "replay_out" / "sheet-01.jpg").is_file()
    assert (tmp_path / "replay_out" / "probe.json").is_file()

    # 2. Controls probe
    ctrl_res = verify.controls(game, tmp_path / "controls_out")
    assert ctrl_res.passed, ctrl_res.issues
    assert ctrl_res.metrics["passed"] > 0 and ctrl_res.metrics["failed"] == 0

    # 3. Look fit
    look_res = verify.look_fit(game, tmp_path / "replay_out", tmp_path / "look_out", times=[1.0])
    assert look_res.passed
    assert (game / "look.json").is_file()

    # 4. Grade match
    grade_res = verify.grade_match(game, tmp_path / "replay_out", tmp_path / "grade_out", every_seconds=1.0)
    assert grade_res.passed
    assert (tmp_path / "grade_out" / "grade.cube").is_file()

    # 5. Seam verification (with historical landmark tolerance and return walk)
    seam_res = verify.seam(
        game,
        {"id": "round-001-start", "pose": {"position": [0.0, 1.65, 3.0], "yaw_deg": 0.0, "pitch_deg": 0.0}, "objects": ["r000-pillar-1", "r001-pillar-2"]},
        historical=[{"id": "round-000-start", "pose": {"position": [0.0, 1.65, 6.0], "yaw_deg": 0.0, "pitch_deg": 0.0}, "objects": ["r000-pillar-1"]}],
        out_dir=tmp_path / "seam_out",
    )
    assert seam_res.passed
    assert seam_res.metrics["outbound_distance_m"] >= 1.0
    assert seam_res.metrics["return_error_m"] <= 2.0
    assert (tmp_path / "seam_out" / "next_anchor.png").is_file()
    assert (tmp_path / "seam_out" / "frontier_topdown.png").is_file()
