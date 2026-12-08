"""Tests for the Video Agent Harness: Style Pack, curated KayKit kit, ExplorationPlan, sanity, interaction capture, and playthrough."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

from v2v.contracts import (
    MOTION_PRIMITIVES,
    ContractError,
    CreationDelta,
    ExplorationPlan,
    WorldIntent,
    WorldState,
    load_contract,
    read_json,
)
from v2v.core import imagine, verify, vision, workspace
from v2v.internal.ffmpeg import clip_info, ffmpeg_exe

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin" / "v2v"


STYLE_KIT_GATE_GAME_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>html, body { margin: 0; height: 100%; overflow: hidden; } canvas { display: block; width: 100%; height: 100%; }</style>
  <script type="importmap">{"imports":{"three":"./lib/three.module.js","three/addons/":"./lib/addons/"}}</script>
</head>
<body>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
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
const camera = new THREE.PerspectiveCamera(62, width / height, 0.1, 150);
scene.add(camera);

const look = await createLook({
  renderer, scene, camera, width, height,
  maxPixelRatio: 1,
  quality: qualityFromQuery('?render=low'),
  look: 'look.json',
});

const loader = new GLTFLoader();
const loadKit = (id) => new Promise((resolve, reject) => loader.load(`./assets/kit/${id}.glb`, (g) => resolve(g.scene), undefined, reject));
const [floorProto, archProto, pillarProto, doorwayProto, torchProto] = await Promise.all([
  loadKit('floor_tile_large'),
  loadKit('wall_arched'),
  loadKit('pillar_decorated'),
  loadKit('wall_doorway'),
  loadKit('torch_lit'),
]);

for (let z = 8; z >= -8; z -= 4) {
  for (let x = -4; x <= 4; x += 4) {
    const tile = floorProto.clone(true);
    tile.position.set(x, 0, z);
    scene.add(tile);
  }
}

const arch = archProto.clone(true);
arch.position.set(0, 0, 2.0);
scene.add(arch);
spatial.tagObject(arch, 'arch', 'r000-arch-1');

const pillar = pillarProto.clone(true);
pillar.position.set(-2.1, 0, 3.2);
scene.add(pillar);
spatial.tagObject(pillar, 'pillar', 'r000-pillar-1');

const gateZ = 0.6;
const doorway = doorwayProto.clone(true);
doorway.position.set(0, 0, gateZ);
scene.add(doorway);
const doorLeaf = doorway.getObjectByName('wall_doorway_door') || doorway;
spatial.tagObject(doorway, 'gate', 'r001-gate-1');

const torchL = torchProto.clone(true);
torchL.position.set(-1.5, 0, gateZ + 0.7);
scene.add(torchL);

const torchLight = new THREE.PointLight(0xe89947, 5.0, 9.0, 1.5);
torchLight.position.set(0, 1.8, gateZ + 1.0);
scene.add(torchLight);

look.adopt(scene);

let gateOpen = false;
const player = { x: 0, y: 1.65, z: 6.0, yaw: 0, pitch: 0 };
if (ckpt === 'round-001-start') {
  player.z = 3.2;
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
window.addEventListener('keydown', (e) => {
  held.add(e.code);
  if (e.code === 'KeyE' && !e.repeat && Math.abs(player.z - gateZ) < 3.0) {
    gateOpen = !gateOpen;
    if (doorLeaf === doorway) {
      doorLeaf.position.x = gateOpen ? 3.5 : 0.0;
    } else {
      doorLeaf.rotation.y = gateOpen ? -1.45 : 0.0;
      doorLeaf.position.x = gateOpen ? -1.6 : 0.0;
    }
  }
});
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
    const nextX = player.x + (-sx * nf + cx * ns) * speed * dt;
    const nextZ = player.z + (-cx * nf - sx * ns) * speed * dt;
    if (!(!gateOpen && player.z >= gateZ + 0.65 && nextZ < gateZ + 0.65 && Math.abs(nextX) < 1.8)) {
      player.x = nextX;
      player.z = nextZ;
    }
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


def test_shared_library_and_video_skills_integrity():
    pack = workspace.load_style_pack("ancient-ruins")
    assert pack["style_id"] == "ancient-ruins"
    assert Path(pack["style_md_path"]).is_file()
    assert len(pack["assets"]) == 26
    assert any(Path(p).name == "kit_showcase.png" for p in pack["references"])
    assert (ROOT / "library" / "assets" / "LICENSES.md").is_file()

    for name in MOTION_PRIMITIVES:
        prim = imagine.load_motion_primitive(name)
        assert prim["id"] == name and prim["segments"] and prim["reduced_rotation_segments"]

    for rel in (
        "skills/video/bootstrap/SKILL.md",
        "skills/video/bootstrap/references/image-prompting.md",
        "skills/video/director/SKILL.md",
        "skills/video/director/references/matrix-game-2.md",
        "skills/video/director/references/camera-and-continuity.md",
        "skills/video/review/SKILL.md",
        "skills/video/review/references/failure-diagnosis.md",
    ):
        assert (ROOT / rel).is_file(), f"Missing video skill/ref: {rel}"


def test_exploration_plan_validation_and_compilation(tmp_path):
    caps = imagine.provider_capabilities("matrix-game-2")
    assert caps["supports_text_prompt"] is False
    assert caps["fps"] == 12.0
    assert caps["resolution"] == [640, 352]

    plan = ExplorationPlan(
        round_id=2,
        goal="Cross opened stone doorway",
        frontier_id="round-002-start",
        motion_template="cross-threshold",
        anchor_policy="capture_after_interaction",
        pre_interaction={"entity": "r001-gate-1", "action": "KeyE"},
        preserve_landmarks=["r000-arch-1", "r001-gate-1"],
        generation={"provider": "matrix-game-2", "latent_frames": 15, "seed": 42},
    )
    plan_file = plan.save(tmp_path / "exploration_plan.json")
    assert isinstance(load_contract(plan_file), ExplorationPlan)

    sched_normal = imagine.compile_from_plan(plan_file, out_path=tmp_path / "actions_normal.json")
    assert len(sched_normal.keyboard) == 57 and sched_normal.fps == 12.0

    reduced_plan = ExplorationPlan.from_dict({**plan.to_dict(), "motion_template": "reveal-left", "reduce_rotation": True})
    sched_reduced = imagine.compile_from_plan(reduced_plan)
    sched_full = imagine.compile_from_plan({**plan.to_dict(), "motion_template": "reveal-left", "reduce_rotation": False})
    assert sum(abs(row[1]) for row in sched_reduced.mouse) < sum(abs(row[1]) for row in sched_full.mouse)

    # Hard guards against unsupported modalities or missing pre_interaction
    with pytest.raises(ContractError):
        ExplorationPlan(
            round_id=1,
            goal="Invalid text prompt",
            frontier_id="round-001-start",
            motion_template="advance",
            generation={"provider": "matrix-game-2", "latent_frames": 15, "seed": 1, "prompt": "forbidden"},
        )
    with pytest.raises(ContractError):
        ExplorationPlan(
            round_id=1,
            goal="Missing pre-interaction",
            frontier_id="round-001-start",
            motion_template="cross-threshold",
            anchor_policy="capture_after_interaction",
            pre_interaction=None,
        )
    with pytest.raises(ContractError):
        ExplorationPlan(
            round_id=0,
            goal="Bad template",
            frontier_id="round-000-start",
            motion_template="backflip",
        )

    # WorldIntent & CreationDelta extended contract roundtrip
    intent = WorldIntent(
        premise="Forgotten Gate",
        player_experience="Explore with WASD, mouse look, KeyE",
        image_prompt="Ancient stone archway",
        style_pack="ancient-ruins",
        visual_style="Stylized low poly ruins",
        landmarks=["wall_arched", "pillar_decorated"],
        exploration_goal="Walk under opening archway",
        initial_motion_template="advance",
    )
    world = WorldState(
        idea="Forgotten Gate",
        style_pack="ancient-ruins",
        intent=intent,
        round_feedback=[{"round_id": 0, "video_feedback": {"ok": True}, "build_feedback": {"passed": True}}],
    )
    assert isinstance(load_contract(world.save(tmp_path / "world.json")), WorldState)

    delta = CreationDelta.from_dict(
        {
            "usable": False,
            "reason": "Camera stationary while torch flickered",
            "connection": "",
            "verdict": {"continuity": "pass", "novelty": "fail", "geometry": "weak", "buildability": "pass"},
            "failure_type": "insufficient_exploration",
            "evidence_frames": [0, 3, 5],
            "retry_hint": {"motion_template": "advance", "reduce_rotation": True},
        }
    )
    assert delta.failure_type == "insufficient_exploration"


def test_vision_check_sanity(tmp_path):
    good_clip = tmp_path / "good.mp4"
    blank_clip = tmp_path / "blank.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x352:rate=12:duration=2.0", "-pix_fmt", "yuv420p", str(good_clip)],
        check=True,
    )
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:size=640x352:rate=12:duration=2.0", "-pix_fmt", "yuv420p", str(blank_clip)],
        check=True,
    )
    good_obs = vision.observe(good_clip, out_dir=tmp_path / "obs_good")
    good_san = vision.check_sanity(good_obs, out_path=tmp_path / "sanity_good.json")
    assert good_san["ok"] is True

    blank_obs = vision.observe(blank_clip, out_dir=tmp_path / "obs_blank")
    blank_san = vision.check_sanity(blank_obs)
    assert blank_san["ok"] is False and any("flat or collapsed" in msg for msg in blank_san["issues"])


def test_style_pack_kit_threejs_chromium_capture_seam_and_playthrough(tmp_path):
    game = tmp_path / "ruins_game"
    rep = workspace.init(game, engine="threejs", style="ancient-ruins", pbr_cache=tmp_path / "no-pbr")
    assert rep.style_pack == "ancient-ruins"
    assert (game / "look.json").is_file()
    assert len(rep.kit_assets) == 26
    assert (game / "assets" / "kit" / "wall_doorway.glb").is_file()

    (game / "index.html").write_text(STYLE_KIT_GATE_GAME_HTML, encoding="utf-8")
    routes = {
        "outbound": [{"keys": ["KeyW"], "ms": 480, "dx": 0, "dy": 0}],
        "return_path": [{"keys": ["KeyS"], "ms": 480, "dx": 0, "dy": 0}],
        "from_spawn": [{"keys": ["KeyW"], "ms": 1150, "dx": 0, "dy": 0}],
        "interaction": {
            "id": "r001-gate-1",
            "required_key": "KeyE",
            "blocked_probe": [{"keys": ["KeyW"], "ms": 450, "dx": 0, "dy": 0}],
            "trigger": [{"keys": ["KeyE"], "ms": 80, "dx": 0, "dy": 0}],
            "settle_ms": 250,
            "pass_probe": [{"keys": ["KeyW"], "ms": 550, "dx": 0, "dy": 0}],
            "use_post_interaction_anchor": True,
        },
        "playthrough": [
            {"keys": ["KeyW"], "ms": 1150, "dx": 0, "dy": 0},
            {"keys": ["KeyE"], "ms": 80, "dx": 0, "dy": 0},
            {"keys": ["KeyW"], "ms": 550, "dx": 0, "dy": 0},
            {"keys": ["KeyS"], "ms": 1500, "dx": 0, "dy": 0},
        ],
    }
    (game / "creation_routes.json").write_text(json.dumps(routes, indent=2), encoding="utf-8")

    # 1. Runtime capture-anchor (`KeyE` opens real KayKit wall_doorway_door -> 640x352 anchor.png + views)
    cap = verify.capture_interaction_anchor(game, "round-001-start", tmp_path / "capture_out")
    assert cap["pixel_diff"] >= 1.5
    with Image.open(cap["anchor_path"]) as img:
        assert img.size == (640, 352)
    assert len(cap["views"]) == 3 and Path(cap["topdown_path"]).is_file()

    # 2. Seam verification with required interaction (`blocked_probe` < 0.85, `pass_probe` > blocked + 0.3)
    seam_res = verify.seam(
        game,
        {"id": "round-001-start", "pose": {"position": [0.0, 1.65, 3.2], "yaw_deg": 0.0, "pitch_deg": 0.0}, "objects": ["r000-arch-1", "r001-gate-1"]},
        historical=[{"id": "round-000-start", "pose": {"position": [0.0, 1.65, 6.0], "yaw_deg": 0.0, "pitch_deg": 0.0}, "objects": ["r000-arch-1", "r000-pillar-1"]}],
        out_dir=tmp_path / "seam_out",
        require_interaction=True,
    )
    assert seam_res.passed
    assert seam_res.metrics["interaction_passed"] is True
    assert seam_res.metrics["interaction_blocked_advance_m"] < 0.85
    assert seam_res.metrics["interaction_pass_advance_m"] >= 0.5

    # 3. Continuous playthrough video from root spawn
    play = verify.record_playthrough(game, tmp_path / "play_out")
    mp4 = Path(play["video_path"])
    assert mp4.is_file() and clip_info(mp4)["duration"] > 0.5
    assert "KeyE" in play["used_keys"] and play["max_distance_from_spawn_m"] > 4.0


def test_video_harness_cli_subcommands(tmp_path):
    cap_proc = subprocess.run([str(BIN), "imagine", "capabilities"], capture_output=True, text=True, check=True)
    assert json.loads(cap_proc.stdout)["provider"] == "matrix-game-2"

    style_proc = subprocess.run([str(BIN), "workspace", "style-info", "--style", "ancient-ruins"], capture_output=True, text=True, check=True)
    assert style_proc.stdout and json.loads(style_proc.stdout)["style_id"] == "ancient-ruins"

    plan = ExplorationPlan(
        round_id=0,
        goal="Explore corridor",
        frontier_id="round-000-start",
        motion_template="advance",
        anchor_policy="bootstrap_image",
    )
    plan_file = plan.save(tmp_path / "plan.json")
    subprocess.run([str(BIN), "imagine", "validate-plan", "--plan", str(plan_file)], capture_output=True, text=True, check=True)
    comp_proc = subprocess.run(
        [str(BIN), "imagine", "compile-plan", "--plan", str(plan_file), "--out", str(tmp_path / "actions.json")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(json.loads(comp_proc.stdout)["keyboard"]) == 57
