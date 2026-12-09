"""Tests for Agent-Native `v2v.loop`: stations, budget ledger, 0s receipt reuse, feedback, invalidation, and E2E."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw
import pytest

from v2v.contracts import CreationDelta, ExplorationPlan, Task, WorldIntent, WorldState, read_json
from v2v.core import imagine, verify, vision, workspace
from v2v.internal.ffmpeg import clip_info, ffmpeg_exe
from v2v.loop import AgentRunResult, CodexRunner, CreationLoop, LoopConfig, init_rollout_budget

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin" / "v2v"


def _make_fixture_assets(tmp_path: Path) -> tuple[Path, Path]:
    anchor = tmp_path / "cold_anchor.png"
    img = Image.new("RGB", (640, 352), (48, 62, 82))
    draw = ImageDraw.Draw(img)
    draw.rectangle([210, 80, 430, 310], fill=(168, 142, 108), outline=(220, 200, 160), width=4)
    draw.rectangle([275, 145, 365, 310], fill=(24, 30, 38))
    img.save(anchor)

    clip = tmp_path / "fixture_rollout.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x352:rate=12:duration=2.0", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    return anchor, clip


def _render_ruins_html(*, round_id: int, world_state: dict) -> str:
    r1_pos = ((world_state.get("frontier") or {}).get("pose") or {}).get("position") or [0.0, 1.65, 3.4]
    r1_z = float(r1_pos[2])
    gate_z = r1_z - 2.4
    has_gate = "true" if round_id >= 1 else "false"
    r0_ckpt = next((c for c in (world_state.get("checkpoints") or []) if c.get("id") == "round-000-start"), None)
    r0_pos = (r0_ckpt or {}).get("pose", {}).get("position", [0.0, 1.65, 6.0])
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>html, body {{ margin: 0; height: 100%; overflow: hidden; }} canvas {{ display: block; width: 100%; height: 100%; }}</style>
  <script type="importmap">{{"imports":{{"three":"./lib/three.module.js","three/addons/":"./lib/addons/"}}}}</script>
</head>
<body>
<script type="module">
import * as THREE from 'three';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
import {{ createLook, qualityFromQuery }} from './lib/render-kit/look.js';
import * as spatial from './lib/render-kit/spatial.js';

const params = new URLSearchParams(location.search);
const ckpt = params.get('checkpoint');
const width = window.innerWidth || 1280;
const height = window.innerHeight || 720;

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(width, height, false);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(62, width / height, 0.1, 150);
scene.add(camera);

const look = await createLook({{
  renderer, scene, camera, width, height,
  maxPixelRatio: 1,
  quality: qualityFromQuery('?render=low'),
  look: 'look.json',
}});

const loader = new GLTFLoader();
const loadKit = (id) => new Promise((res, rej) => loader.load(`./assets/kit/${{id}}.glb`, (g) => res(g.scene), undefined, rej));
const [floorProto, archProto, pillarProto, doorwayProto, torchProto] = await Promise.all([
  loadKit('floor_tile_large'),
  loadKit('wall_arched'),
  loadKit('pillar_decorated'),
  loadKit('wall_doorway'),
  loadKit('torch_lit'),
]);

for (let z = 8; z >= -8; z -= 4) {{
  for (let x = -4; x <= 4; x += 4) {{
    const tile = floorProto.clone(true);
    tile.position.set(x, 0, z);
    scene.add(tile);
  }}
}}

const arch = archProto.clone(true);
arch.position.set(0, 0, 2.0);
scene.add(arch);
spatial.tagObject(arch, 'arch', 'r000-arch-1');

const pillar = pillarProto.clone(true);
pillar.position.set(-2.1, 0, 3.2);
scene.add(pillar);
spatial.tagObject(pillar, 'pillar', 'r000-pillar-1');

const hasGate = {has_gate};
const gateZ = {gate_z:.3f};
let gateOpen = false;
let doorLeaf = null;
let doorway = null;
if (hasGate) {{
  doorway = doorwayProto.clone(true);
  doorway.position.set(0, 0, gateZ);
  scene.add(doorway);
  doorLeaf = doorway.getObjectByName('wall_doorway_door') || doorway;
  spatial.tagObject(doorway, 'gate', 'r001-gate-1');

  const torch = torchProto.clone(true);
  torch.position.set(-1.5, 0, gateZ + 0.7);
  scene.add(torch);
  const pt = new THREE.PointLight(0xe89947, 5.0, 9.0, 1.5);
  pt.position.set(0, 1.8, gateZ + 1.0);
  scene.add(pt);
}}

look.adopt(scene);

const player = {{ x: {float(r0_pos[0]):.3f}, y: 1.65, z: {float(r0_pos[2]):.3f}, yaw: 0, pitch: 0 }};
if (ckpt === 'round-001-start') {{
  player.x = {float(r1_pos[0]):.3f};
  player.y = 1.65;
  player.z = {r1_z:.3f};
}}
function syncCamera() {{
  camera.position.set(player.x, player.y, player.z);
  camera.rotation.order = 'YXZ';
  camera.rotation.y = player.yaw;
  camera.rotation.x = player.pitch;
}}
syncCamera();

spatial.installSceneProbe({{
  getCamera: () => camera,
  scene,
  getShot: () => ckpt || 'spawn',
  groundHeightAt: () => 0,
}});
spatial.installTopDownProbe({{
  renderer,
  scene,
  getCentre: () => camera.position,
}});

const held = new Set();
window.addEventListener('keydown', (e) => {{
  held.add(e.code);
  if (hasGate && e.code === 'KeyE' && !e.repeat && Math.abs(player.z - gateZ) < 3.0) {{
    gateOpen = !gateOpen;
    if (doorLeaf === doorway) {{
      doorLeaf.position.x = gateOpen ? 3.5 : 0.0;
    }} else {{
      doorLeaf.rotation.y = gateOpen ? -1.45 : 0.0;
      doorLeaf.position.x = gateOpen ? -1.6 : 0.0;
    }}
  }}
}});
window.addEventListener('keyup', (e) => held.delete(e.code));
renderer.domElement.addEventListener('click', () => renderer.domElement.requestPointerLock?.());
document.addEventListener('mousemove', (e) => {{
  if (document.pointerLockElement === renderer.domElement) {{
    player.yaw -= (e.movementX || 0) * (0.1 * Math.PI / 180);
    player.pitch = Math.max(-1.4, Math.min(1.4, player.pitch - (e.movementY || 0) * (0.1 * Math.PI / 180)));
  }}
}});

let last = performance.now();
function tick(now) {{
  const dt = Math.min(Math.max((now - last) / 1000, 0), 0.05);
  last = now;
  const fwd = (held.has('KeyW') ? 1 : 0) - (held.has('KeyS') ? 1 : 0);
  const str = (held.has('KeyD') ? 1 : 0) - (held.has('KeyA') ? 1 : 0);
  const mag = Math.hypot(fwd, str);
  if (mag > 0) {{
    const speed = 4.0;
    const nf = fwd / mag;
    const ns = str / mag;
    const sx = Math.sin(player.yaw);
    const cx = Math.cos(player.yaw);
    const nextX = player.x + (-sx * nf + cx * ns) * speed * dt;
    const nextZ = player.z + (-cx * nf - sx * ns) * speed * dt;
    if (!(hasGate && !gateOpen && player.z >= gateZ + 0.65 && nextZ < gateZ + 0.65 && Math.abs(nextX) < 1.8)) {{
      player.x = nextX;
      player.z = nextZ;
    }}
  }}
  syncCamera();
  look.render(dt);
  requestAnimationFrame(tick);
}}
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


class _AutonomousStubRunner:
    name = "autonomous-stub"

    def __init__(self, fixture_video: Path, *, force_unusable_video: bool = False, break_coding: bool = False) -> None:
        self.fixture_video = fixture_video
        self.force_unusable_video = force_unusable_video
        self.break_coding = break_coding
        self.calls: list[tuple[str, int, bool]] = []
        self.saw_round_feedback: dict[int, dict] = {}

    def run(self, task: Task, task_path: Path, log_dir: Path) -> AgentRunResult:
        is_video = task.phase in {"bootstrap", "plan"}
        self.calls.append(("video" if is_video else "coding", task.round_id, bool(task.previous_failure)))

        if is_video:
            if "round_feedback" in task.inputs:
                self.saw_round_feedback[task.round_id] = read_json(task.inputs["round_feedback"])
            rdir = Path(task.workspace_dir)
            if task.round_id == 0:
                intent = WorldIntent(
                    premise="Forgotten Gate ancient stone ruins",
                    player_experience="First-person exploration using WASD, mouse look, KeyE",
                    image_prompt="Ancient stylized stone archway corridor",
                    style_pack="ancient-ruins",
                    visual_style="Stylized low poly KayKit ruins",
                    landmarks=["r000-arch-1", "r000-pillar-1"],
                    exploration_goal="Explore stone corridor",
                    initial_motion_template="advance",
                )
                Path(task.outputs["brief"]).write_text(json.dumps(intent.__dict__, indent=2), encoding="utf-8")
                anchor_res = imagine.anchor_from_brief(
                    task.outputs["brief"],
                    Path(task.outputs["anchor"]).parent,
                    source_image=task.inputs["source_image"],
                )
                anchor_path = anchor_res.anchor_path
            else:
                anchor_path = Path(task.inputs["anchor"])

            plan = ExplorationPlan(
                round_id=task.round_id,
                goal=f"Round {task.round_id} exploration",
                frontier_id=task.checkpoint_id or f"round-{task.round_id:03d}-start",
                motion_template="advance",
                anchor_policy="bootstrap_image" if task.round_id == 0 else "current_frontier",
                preserve_landmarks=["r000-arch-1"] if task.round_id > 0 else [],
                generation={"provider": "matrix-game-2", "latent_frames": 12, "seed": 42 + task.round_id},
            )
            plan_path = Path(task.outputs["exploration_plan"])
            plan.save(plan_path)
            imagine.validate_plan(plan_path)
            actions_path = Path(task.outputs["actions"])
            imagine.compile_from_plan(plan_path, out_path=actions_path)

            rollout_res = imagine.rollout(
                anchor_path,
                actions_path,
                rdir / "rollout",
                fixture_video=self.fixture_video,
                latent_frames=12,
                seed=42 + task.round_id,
                budget_file=task.inputs["budget"],
            )
            obs = vision.observe(rollout_res.video_path, round_id=task.round_id, out_dir=rdir / "observe")
            vision.check_sanity(obs, out_path=rdir / "observe" / "sanity.json")

            if self.force_unusable_video:
                delta = CreationDelta(
                    usable=False,
                    reason="Static flicker without spatial discovery",
                    connection="",
                    verdict={"continuity": "pass", "novelty": "fail", "geometry": "weak", "buildability": "weak"},
                    failure_type="insufficient_exploration",
                    evidence_frames=[0, 2, 4],
                    retry_hint={"motion_template": "advance", "reduce_rotation": True},
                )
            else:
                delta = CreationDelta(
                    usable=True,
                    reason="Clear forward exploration with buildable stone geometry",
                    connection="Continues forward along stone corridor",
                    shared_landmarks=["r000-arch-1"] if task.round_id > 0 else [],
                    visible_additions=[
                        {
                            "id": f"r{task.round_id:03d}-feature-1",
                            "frames": [0, 2, 4],
                            "observation": "Archway & doorway threshold",
                            "implementation": "Assemble with KayKit modular stone pieces",
                        }
                    ],
                    verdict={"continuity": "pass", "novelty": "pass", "geometry": "pass", "buildability": "pass"},
                )
            Path(task.outputs["delta"]).write_text(json.dumps(delta.__dict__, indent=2), encoding="utf-8")
            if delta.usable:
                trace = workspace.compile_trace(
                    actions_path,
                    obs.video.path,
                    motion=obs.motion,
                    session_dir=rdir / "session",
                    origin="fixture",
                    title=f"round-{task.round_id:03d}",
                )
                trace.save(rdir / "action_trace.json")
            return AgentRunResult(ok=True, runner=self.name)

        # Coding Station
        cand = Path(task.workspace_dir)
        if self.break_coding:
            Path(task.outputs["index_html"]).write_text("<html><body><script>throw new Error('broken');</script></body></html>", encoding="utf-8")
            Path(task.outputs["creation_routes"]).write_text(
                json.dumps(
                    {
                        "outbound": [{"keys": ["KeyW"], "ms": 420, "dx": 0, "dy": 0}],
                        "return_path": [{"keys": ["KeyS"], "ms": 420, "dx": 0, "dy": 0}],
                    }
                ),
                encoding="utf-8",
            )
            return AgentRunResult(ok=True, runner=self.name)

        world_state = read_json(task.inputs["world_state"])
        html = _render_ruins_html(round_id=task.round_id, world_state=world_state)
        Path(task.outputs["index_html"]).write_text(html, encoding="utf-8")
        if task.round_id == 0:
            routes = {
                "outbound": [{"keys": ["KeyW"], "ms": 650, "dx": 0, "dy": 0}],
                "return_path": [{"keys": ["KeyS"], "ms": 650, "dx": 0, "dy": 0}],
            }
        else:
            routes = {
                "outbound": [{"keys": ["KeyW"], "ms": 420, "dx": 0, "dy": 0}],
                "return_path": [{"keys": ["KeyS"], "ms": 420, "dx": 0, "dy": 0}],
                "from_spawn": [{"keys": ["KeyW"], "ms": 1100, "dx": 0, "dy": 0}],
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
                    {"keys": ["KeyW"], "ms": 1100, "dx": 0, "dy": 0},
                    {"keys": ["KeyE"], "ms": 80, "dx": 0, "dy": 0},
                    {"keys": ["KeyW"], "ms": 550, "dx": 0, "dy": 0},
                    {"keys": ["KeyS"], "ms": 1450, "dx": 0, "dy": 0},
                ],
            }
        Path(task.outputs["creation_routes"]).write_text(json.dumps(routes, indent=2), encoding="utf-8")

        # On Round 0, Coding Agent self-verifies completely into canonical verify dirs -> 0s receipt reuse at Accept!
        if task.round_id == 0:
            hist = read_json(task.inputs["historical_checkpoints"])["checkpoints"]
            verify.seam(cand, task.checkpoint_id, historical=hist, out_dir=task.inputs["verify_seam_dir"])
            verify.controls(cand, task.inputs["verify_controls_dir"], checkpoint=task.checkpoint_id)
            verify.replay(cand, task.inputs["session"], task.inputs["verify_replay_dir"], checkpoint=task.checkpoint_id)
        else:
            # On Round 1, simulate self-testing followed by an unverified trailing edit -> stale receipt forces Accept re-check!
            verify.controls(cand, task.inputs["verify_controls_dir"], checkpoint=task.checkpoint_id)
            html_file = Path(task.outputs["index_html"])
            html_file.write_text(html_file.read_text(encoding="utf-8") + "\n<!-- post-test edit -->\n", encoding="utf-8")

        return AgentRunResult(ok=True, runner=self.name)


def test_agent_native_two_round_loop_receipt_reuse_feedback_and_gate(tmp_path):
    anchor, clip = _make_fixture_assets(tmp_path)
    run_dir = tmp_path / "run_e2e"
    runner = _AutonomousStubRunner(clip)
    cfg = LoopConfig(
        run_dir=run_dir,
        idea="Forgotten Gate courtyard",
        style="ancient-ruins",
        rounds=2,
        gate_round=1,
        source_image=anchor,
        fixture_video=clip,
        latent_frames=12,
        pbr_cache=tmp_path / "no-pbr",
    )
    loop = CreationLoop(cfg, runner=runner)
    final_status = loop.run(resume=True)
    assert final_status["status"] == "completed"

    # 1. Round 0 reused ALL 3 verification receipts without re-running Chromium in r0:accept!
    r0_summary = read_json(run_dir / "rounds" / "round-000" / "verify" / "summary.json")
    assert r0_summary["reused_receipts"] == {"seam": True, "controls": True, "replay": True}

    # 2. Round 1 Video Station received Round 0's Video+Build feedback!
    assert 1 in runner.saw_round_feedback
    fb = runner.saw_round_feedback[1]
    assert fb["video_feedback"]["rollouts_used"] == 1
    assert fb["build_feedback"]["reused_receipts"]["seam"] is True

    # 3. Round 1 detected post-test edit, ran full interaction verification cleanly!
    r1_summary = read_json(run_dir / "rounds" / "round-001" / "verify" / "summary.json")
    assert r1_summary["reused_receipts"]["controls"] is False
    seam_r1 = read_json(run_dir / "rounds" / "round-001" / "verify" / "seam" / "seam_report.json")
    assert seam_r1["interaction"]["passed"] is True
    assert seam_r1["interaction"]["blocked_advance_m"] < 0.85
    assert seam_r1["interaction"]["pass_advance_m"] >= 0.5

    # 4. Single cumulative git repo (2 commits) + standalone delivery + playthrough MP4
    git_count = subprocess.check_output(["git", "-C", str(run_dir / "accepted_game"), "rev-list", "--count", "HEAD"], text=True).strip()
    assert int(git_count) == 2
    assert (run_dir / "delivery" / "game" / "assets" / "kit" / "wall_doorway.glb").is_file()
    mp4 = run_dir / "delivery" / "playthrough" / "playthrough.mp4"
    assert mp4.is_file() and clip_info(mp4)["duration"] > 0.5


def test_rollout_budget_hard_cap_and_unusable_video_stops(tmp_path):
    anchor, clip = _make_fixture_assets(tmp_path)
    actions = imagine.compile_actions(
        [{"movement": "forward", "yaw": "still", "pitch": "still", "weight": 3}],
        latent_frames=12,
        out_path=tmp_path / "actions.json",
    )
    budget = init_rollout_budget(tmp_path / "budget.json", round_id=0, max_rollouts=2)
    imagine.rollout(anchor, tmp_path / "actions.json", tmp_path / "r1", fixture_video=clip, latent_frames=12, budget_file=budget)
    imagine.rollout(anchor, tmp_path / "actions.json", tmp_path / "r2", fixture_video=clip, latent_frames=12, budget_file=budget)
    with pytest.raises(RuntimeError, match="Rollout budget exhausted"):
        imagine.rollout(anchor, tmp_path / "actions.json", tmp_path / "r3", fixture_video=clip, latent_frames=12, budget_file=budget)

    run_dir = tmp_path / "unusable_run"
    runner = _AutonomousStubRunner(clip, force_unusable_video=True)
    cfg = LoopConfig(
        run_dir=run_dir,
        idea="Unusable video test",
        rounds=1,
        gate_round=None,
        source_image=anchor,
        fixture_video=clip,
        latent_frames=12,
        pbr_cache=tmp_path / "no-pbr",
    )
    res = CreationLoop(cfg, runner=runner).run()
    assert res["status"] == "failed"
    assert res["stages"]["r0:video"]["status"] == "failed"
    assert not any(station == "coding" for station, _, _ in runner.calls)


def test_upstream_edit_invalidation_and_accept_isolation(tmp_path):
    anchor, clip = _make_fixture_assets(tmp_path)

    # 1. Upstream edit invalidation
    run_inv = tmp_path / "run_inv"
    runner = _AutonomousStubRunner(clip)
    cfg_inv = LoopConfig(
        run_dir=run_inv,
        idea="Invalidation",
        rounds=1,
        gate_round=None,
        source_image=anchor,
        fixture_video=clip,
        latent_frames=12,
        pbr_cache=tmp_path / "no-pbr",
    )
    loop_inv = CreationLoop(cfg_inv, runner=runner)
    assert loop_inv.run()["status"] == "completed"

    delta_file = run_inv / "rounds" / "round-000" / "delta.json"
    delta_data = read_json(delta_file)
    delta_data["connection"] = "EDITED_CONNECTION_TEXT"
    delta_file.write_text(json.dumps(delta_data, indent=2), encoding="utf-8")

    step_res = loop_inv.step(resume=True)
    assert step_res["stage"] == "r0:coding"
    st = loop_inv.status()
    assert st["stages"]["r0:video"]["status"] == "completed"
    assert st["stages"]["r0:coding"]["status"] == "completed"
    assert st["stages"]["r0:accept"]["status"] == "invalidated"
    assert st["stages"]["deliver"]["status"] == "invalidated"
    assert not (run_inv / "accepted_game" / "index.html").exists()

    # 2. Failed repair leaves prior accepted game untouched & fails fast on boot crash
    run_iso = tmp_path / "run_iso"
    cfg_iso = LoopConfig(
        run_dir=run_iso,
        idea="Isolation",
        rounds=2,
        gate_round=None,
        source_image=anchor,
        fixture_video=clip,
        latent_frames=12,
        pbr_cache=tmp_path / "no-pbr",
    )
    loop_iso = CreationLoop(cfg_iso, runner=_AutonomousStubRunner(clip))
    for _ in range(3):  # r0:video, r0:coding, r0:accept
        loop_iso.step(resume=True)
    r0_commit = WorldState.load(run_iso / "world_state.json").game_commit
    assert r0_commit

    broken_runner = _AutonomousStubRunner(clip, break_coding=True)
    res_fail = CreationLoop(cfg_iso, runner=broken_runner).run(resume=True)
    assert res_fail["status"] == "failed"
    assert res_fail["stages"]["r1:accept"]["status"] == "failed"
    assert res_fail["stages"]["r1:accept"]["attempts"] == 2
    assert WorldState.load(run_iso / "world_state.json").accepted_rounds == [0]
    head = subprocess.check_output(["git", "-C", str(run_iso / "accepted_game"), "rev-parse", "HEAD"], text=True).strip()
    assert head == r0_commit


def test_manual_runner_pause_after_and_codex_command(tmp_path, monkeypatch):
    anchor, clip = _make_fixture_assets(tmp_path)

    # Manual pause at r0:video
    manual_dir = tmp_path / "manual_run"
    cfg_m = LoopConfig(
        run_dir=manual_dir,
        idea="Manual station",
        rounds=1,
        gate_round=None,
        source_image=anchor,
        fixture_video=clip,
        runner_kind="manual",
        pbr_cache=tmp_path / "no-pbr",
    )
    paused = CreationLoop(cfg_m).step(resume=True)
    assert paused["stage"] == "r0:video"
    assert paused["status"] == "paused_for_manual"
    assert (manual_dir / "rounds" / "round-000" / "task_video.json").is_file()
    assert (manual_dir / "rounds" / "round-000" / "budget.json").is_file()
    assert (manual_dir / "rounds" / "round-000" / "video_logs" / "MANUAL_INSTRUCTIONS.txt").is_file()

    # pause_after=("video",) pauses cleanly after autonomous Video Station succeeds
    pause_dir = tmp_path / "pause_after_run"
    cfg_p = LoopConfig(
        run_dir=pause_dir,
        idea="Pause after video",
        rounds=1,
        gate_round=None,
        source_image=anchor,
        fixture_video=clip,
        pause_after=("video",),
        pbr_cache=tmp_path / "no-pbr",
    )
    res_p = CreationLoop(cfg_p, runner=_AutonomousStubRunner(clip)).run(resume=True)
    assert res_p["status"] == "paused"
    assert res_p["stages"]["r0:video"]["status"] == "completed"
    assert res_p["stages"]["r0:coding"]["status"] == "pending"

    # CodexRunner command construction + credential isolation (mocked subprocess)
    from v2v.providers import OpenAIImageProvider

    tmp_key_file = tmp_path / "grant_auth.json"
    tmp_key_file.write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "sk-grant-img-only"}), encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-never-reach-codex")
    monkeypatch.setenv("V2V_IMAGE_API_KEY_FILE", str(tmp_key_file))
    assert OpenAIImageProvider().api_key == "sk-grant-img-only"

    codex_sub = tmp_path / "codex-sub"
    codex = CodexRunner(codex_bin="/usr/bin/env", repo_root=tmp_path, codex_home=codex_sub)
    loaded_task = Task.load(manual_dir / "rounds" / "round-000" / "task_video.json")
    cmd, prompt = codex.build_command(loaded_task, manual_dir / "rounds" / "round-000" / "task_video.json", tmp_path / "last.txt")
    assert "--full-auto" not in cmd
    assert cmd[1:4] == ["--ask-for-approval", "never", "exec"]
    assert "--sandbox" in cmd and cmd[cmd.index("--sandbox") + 1] == "danger-full-access"
    assert "gpt-6.2-sol" in cmd and "model_reasoning_effort=xhigh" in cmd
    assert "--image" in cmd and str(anchor.resolve()) in cmd
    assert "without_section" not in prompt

    captured_env: dict[str, str] = {}

    def _fake_run(argv, **kw):
        captured_env.update(kw.get("env") or {})
        return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    out = codex.run(loaded_task, manual_dir / "rounds" / "round-000" / "task_video.json", tmp_path / "codex_logs")
    assert out.ok and (tmp_path / "codex_logs" / "codex.log").is_file()
    assert "OPENAI_API_KEY" not in captured_env
    assert captured_env.get("V2V_IMAGE_API_KEY_FILE") == str(tmp_key_file)
    assert captured_env.get("CODEX_HOME") == str(codex_sub.resolve())


def test_loop_and_budget_cli_help():
    p_loop = subprocess.run([str(BIN), "loop", "--help"], capture_output=True, text=True, check=True)
    assert "run" in p_loop.stdout and "step" in p_loop.stdout and "status" in p_loop.stdout
    p_roll = subprocess.run([str(BIN), "imagine", "rollout", "--help"], capture_output=True, text=True, check=True)
    assert "--budget" in p_roll.stdout
    p_pre = subprocess.run([str(BIN), "imagine", "preflight", "--help"], capture_output=True, text=True, check=True)
    assert "--ssh" in p_pre.stdout
