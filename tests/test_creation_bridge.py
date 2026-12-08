"""Regression checks for the native creation task and input bridge."""

import json
import os

from bench_builder.video_agent_inventory import inventory_status
from recreate.creation.loop import matrix_actions
from recreate.creation.matrix_entry import load_actions
from recreate.creation.wm_recording import compile_trace


def test_matrix_script_emits_native_recording_edges(tmp_path):
    scheduled = matrix_actions([
        {"movement": "idle", "yaw": "right", "pitch": "still", "weight": 1},
        {"movement": "forward_left", "yaw": "still", "pitch": "still", "weight": 7},
    ], 15)
    path = tmp_path / "actions.json"
    path.write_text(json.dumps(scheduled))
    actions = load_actions(path, 15)
    assert len(actions["keyboard"]) == 57
    assert len(actions["mouse"]) == 57
    events, basis = compile_trace(actions, 12, 57 / 12, {"sample_fps": 6, "samples": [
        [0, 20, 0, True], [1 / 6, 20, 0, True], [2 / 6, 20, 0, True],
    ]})
    assert basis[0]["source"] == "measured"
    assert any(event["event"] == "mouse_move" and event["dx"] > 0 for event in events)
    edges = [(event["event"], event["code"], event["time_ns"]) for event in events if "code" in event]
    assert edges == [
        ("key_press", "KeyW", round(7e9 / 12)), ("key_press", "KeyA", round(7e9 / 12)),
        ("key_release", "KeyW", 4_750_000_000), ("key_release", "KeyA", 4_750_000_000),
    ]
    assert [event["seq"] for event in events] == list(range(len(events)))


def test_native_creation_inventory_rejects_wrong_evidence_timestamp(tmp_path):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    samples = tmp_path / "samples" / "reference"
    samples.mkdir(parents=True)
    frame = samples / "frame.png"
    frame.touch()
    row = {"path": "samples/reference/frame.png", "image_size": [10, 10], "timestamp_seconds": 0.2}
    (samples / "frames.json").write_text(json.dumps({"frames": [row]}))
    (tmp_path / "input-manifest.json").write_text('{"creation_mode": true}')
    (analysis / "creation_measurements.json").write_text('{"view":{"frames":[]}, "motion":{"samples":[]}, "sample":{"frames":[]}}')
    item = {"id": "f", "frame_path": row["path"], "image_size": row["image_size"], "timestamp_seconds": 0.2}
    design = {"observable_requirements": [{"id": "r", "evidence_refs": ["f"]}], "evidence": [item],
              "creation_delta": {"visible_additions": ["r"], "shared_landmarks": [],
                                 "inferred_fill": [], "ignored_artifacts": []}}
    path = analysis / "game_design.json"
    path.write_text(json.dumps(design))
    assert inventory_status(tmp_path / "samples", analysis)["ready"]
    item["timestamp_seconds"] = 0.3
    path.write_text(json.dumps(design))
    assert not inventory_status(tmp_path / "samples", analysis)["ready"]


def test_tool_bridge_only_accepts_round_bound_native_tools(tmp_path, monkeypatch):
    from recreate import tools
    from recreate.creation.bridge import call_bridge, serve_tools

    seen = []

    def call(name, tool, args):
        seen.append((name, tool, args))
        return {"checkpoint": "round-001-start"}

    monkeypatch.setattr(tools, "call", call)
    with serve_tools("creation-test", tmp_path) as config:
        assert call_bridge(config, "creation-test", "replay_compare", {"seconds": 5}) == {
            "checkpoint": "round-001-start",
        }
        assert "error" in call_bridge(config, "other-round", "replay_compare", {})
        assert "error" in call_bridge(config, "creation-test", "unrelated_tool", {})
    assert seen == [("creation-test", "replay_compare", {"seconds": 5})]
    assert not config.exists()


def test_creation_tools_deduplicates_video_reference_server(monkeypatch):
    from recreate import tools

    footage = {"name": "footage", "command": "python", "args": []}
    video_ref = {"name": "video_reference", "command": "python", "args": []}
    replay = {"name": "replay", "command": "python", "args": []}
    monkeypatch.setattr(tools, "footage_server", lambda _name: footage)
    monkeypatch.setattr(tools, "build_servers", lambda _name: [video_ref, replay])

    monkeypatch.setattr(tools, "load", lambda _name: {"creation": {"round": 0}})
    assert [s["name"] for s in tools.servers("c")] == ["footage", "replay"]

    monkeypatch.setattr(tools, "load", lambda _name: {})
    assert [s["name"] for s in tools.servers("normal")] == ["video_reference", "replay"]


def test_creation_instruction_uses_recording_folder_not_imported_id():
    from bench_builder.video_build_task import instruction_for

    text = instruction_for(
        {"creation_delta": {"connection": "door"}, "observable_requirements": [], "evidence": []},
        title="Demo",
        recording_id="imported-wm-r000",
        duration=4.75,
    )
    assert "recordings/wm-r000/" in text
    assert "recordings/imported-wm-r000/" not in text


def test_short_creation_clip_scores_motion_check_with_min_bins_3():
    from bench_builder import motion_track as mt

    rows = [
        {"t": i / 6.0, "pan": 0.05 if i >= 6 else 0.0, "tilt": 0.0, "expand": 0.04 if i >= 6 else 0.0,
         "energy": 0.06 if i >= 6 else 0.0, "spread": 0.0, "confidence": 1.0, "change": 0.02, "cut": False}
        for i in range(24)
    ]
    track = {"schema": mt.TRACK_SCHEMA, "fps": 6.0, "duration": 4.0, "rows": rows, "cuts": []}
    assert mt.compare_motion(track, track)["score"] is None
    scored = mt.compare_motion(track, track, min_bins=3)
    assert isinstance(scored["score"], float) and 0.0 < scored["score"] <= 1.0


def test_commit_game_is_idempotent_and_deduplicates_excludes(tmp_path):
    from recreate.creation.loop import GENERATED, commit_game

    game = tmp_path / "game"
    game.mkdir()
    (game / "index.html").write_text("<html></html>\n", encoding="utf-8")
    first = commit_game(game, 0)
    second = commit_game(game, 0)
    assert first == second
    lines = [
        line for line in (game / ".git" / "info" / "exclude").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(lines) == len(GENERATED)
    assert len(set(lines)) == len(GENERATED)


def test_creation_build_prompt_is_clean_and_preserves_native_core(tmp_path):
    from dataclasses import replace
    import subprocess
    from imageio_ffmpeg import get_ffmpeg_exe
    from bench_builder import program_bench as pb
    from bench_builder.development_inputs import freeze
    from bench_builder.replay_compare_tools import prepare_replay_compare
    from bench_builder.usage_policy import BUILDER_DISCIPLINE
    from bench_builder.video_build_task import prepare_gameplay_task, write_silent_session
    from recreate import building
    from recreate.creation.loop import build_context

    pkg = tmp_path / "video-creation-clean"
    (pkg / "video_agent" / "analysis").mkdir(parents=True)
    (pkg / "reference_video").mkdir(parents=True)
    (pkg / "starter").mkdir(parents=True)
    (pkg / "starter" / "index.html").write_text("<html></html>\n", encoding="utf-8")
    clip = pkg / "reference_video" / "clip.mp4"
    subprocess.run([
        get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=12",
        "-frames:v", "6", str(clip),
    ], check=True)
    (pkg / "benchmark.json").write_text(json.dumps({
        "schema_version": 1, "task_id": pkg.name, "name": "Creation Clean", "engine": "webgame",
        "source": {"kind": "local_task", "origin": "creation_world_model", "record_id": "v:1"},
        "inputs": {"starter": "starter"},
        "agent_prompt": "Recreate the visible game experience in the reference video.",
    }), encoding="utf-8")
    (pkg / "video_agent" / "analysis" / "motion_track.json").write_text(json.dumps({"fps": 6, "rows": []}))
    (pkg / "video_agent" / "analysis" / "game_design.json").write_text(json.dumps({
        "source_mode": "gameplay",
        "player_camera": {"mode": "first_person", "hfov_deg": 60.0, "eye_height_m": 1.65},
        "creation_delta": {"connection": "arch", "visible_additions": []},
        "observable_requirements": [{"id": "r001-f01", "evidence_refs": ["f0"]}],
        "evidence": [],
    }))
    session_dir = write_silent_session(clip, pkg / "recordings" / "wm-r001", title="Creation Clean")
    (session_dir / "input.jsonl").write_text('{"time_ns":0,"seq":0,"event":"key_press","code":"KeyW"}\n')

    task = prepare_gameplay_task(pkg, "imported-wm-r001")
    rev = freeze(task, "default")
    task = pb.load_task(pkg)
    task = replace(task, development_inputs=rev)

    run_dir = tmp_path / "run"
    candidate = run_dir / "candidate"
    (run_dir / "public-inputs" / "recordings" / "wm-r001").mkdir(parents=True)
    (run_dir / "public-inputs" / "recordings" / "wm-r001" / "input.jsonl").write_text("{}\n")
    (run_dir / "public-inputs" / "recordings" / "wm-r001" / "session_metadata.json").write_text("{}\n")
    (candidate / "lib").mkdir(parents=True)
    (candidate / "lib" / "three.module.js").write_text("export const REVISION = '185';\n", encoding="utf-8")

    prompt = pb.agent_harness_prompt_text(
        task, mode="lite", build_round=1, goal_mode=False, autoplay_demo=False,
        browser_broker_available=False, completion_threshold_percent=100,
        progress_tools_available=False, independent_review=False,
        creation_mode=True, continuation_candidate=True,
    )
    prompt += BUILDER_DISCIPLINE.replace(
        " A fresh\n  session must read this checkpoint and the latest review (`verification/latest-review.md`, kept\n  by the Harness) before modifying the candidate.",
        "",
    )
    from bench_builder.render_kit import prepare_render_kit
    prompt = prepare_render_kit(prompt, candidate=candidate, allow_fetch=False)
    prompt = building._spatial(prompt, run_dir, candidate)
    prompt, _ = prepare_replay_compare(
        prompt, run_dir=run_dir, candidate=candidate, plugin_id="own-agent",
        engine="webgame", align_videos=True, independent_review=False, creation_mode=True,
    )
    prompt += build_context({"world_state": {"places": [], "features": []}}, {"id": "round-001-start"})
    prompt_path = run_dir / "prompt.md"
    prompt_path.write_text(prompt, encoding="utf-8")
    doc = building.instructions(
        "creation-clean",
        {"candidate": candidate, "prompt": prompt_path, "tools": ["video_reference", "reference_replay"]},
        100,
        tool_prefix="../agent/tool",
        inherited=True,
        creation=True,
    )

    for forbidden in (
        "Godot", ".gdignore", "create_goal", "audio_track.json", "space_track.json",
        "nitrogen/gamepad.jsonl", "Story beats", "rule_probes", "None m above the floor",
        "60–120 s", "latest-review.md", "terminal_transition",
        "Recreate the visible game experience", "starts as the pipeline's starter page",
    ):
        assert forbidden not in doc, f"Unexpected leakage in creation BUILD.md: {forbidden}"

    for required in (
        "createRenderKit", "createLook", "look_fit", "spatial.js", "installSceneProbe",
        "replay_compare", "fixed-step clock", "controls_check", "Token budget", "creation_routes.json",
    ):
        assert required in doc, f"Missing native core guidance in creation BUILD.md: {required}"


def test_creation_analyze_skill_snapshot_trims_irrelevant_sections(tmp_path):
    from bench_builder.video_agent_skill import snapshot_skill

    analysis = tmp_path / "pkg" / "video_agent" / "analysis"
    analysis.mkdir(parents=True)
    skill = snapshot_skill(analysis, tmp_path / "run", tmp_path / "run", native_codex=False, creation_mode=True)
    text = skill.read_text(encoding="utf-8")
    assert "## Cinematic sources" not in text
    assert "## Input timeline" not in text
    assert "## Discover and specify" in text
    assert "## Evidence and completion" in text


def test_bridge_compacts_how_to_read_and_blocks_unused_tools(tmp_path, monkeypatch):
    from recreate import tools
    from recreate.creation.bridge import call_bridge, serve_tools, write_tool_wrapper

    monkeypatch.setattr(tools, "call", lambda _n, _t, _a: {
        "scorecard": {"values": {"scene": 0.8}},
        "how_to_read": "Very long boilerplate instructions...",
    })
    with serve_tools("creation-test", tmp_path) as config:
        result = call_bridge(config, "creation-test", "replay_compare", {"seconds": 5})
        assert result == {"scorecard": {"values": {"scene": 0.8}}}
        for blocked in ("rule_probes", "beat_timeline", "update_progress"):
            assert "error" in call_bridge(config, "creation-test", blocked, {})
        wrapper = write_tool_wrapper(tmp_path, "creation-test", config)
        assert wrapper.is_file() and (wrapper.stat().st_mode & 0o100)
        assert "RECREATE_CREATION_TOOL_BRIDGE=" in wrapper.read_text(encoding="utf-8")


def test_matrix_actions_supports_1_to_6_segments_and_gentle_turns():
    single = matrix_actions([
        {"movement": "forward", "yaw": "gentle_right", "pitch": "gentle_up", "weight": 3},
    ], 15)
    assert len(single["keyboard"]) == 57
    assert single["mouse"][0] == [0.04, 0.04]


def test_replay_worker_shims_ffmpeg_when_missing_from_path(tmp_path, monkeypatch):
    import shutil
    from bench_builder.replay_compare_tools import _ensure_ffmpeg_on_path

    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, path=None: None if name == "ffmpeg" and path is None else real_which(name, path=path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    _ensure_ffmpeg_on_path(tmp_path)
    shim = tmp_path / ".bin" / "ffmpeg"
    assert shim.exists()
    assert str(tmp_path / ".bin") in os.environ["PATH"]


def test_historical_landmark_check_allows_partial_occlusion():
    import pytest
    from recreate.creation.play import _check_historical_landmarks

    _check_historical_landmarks({"a", "b", "c", "d"}, {"a", "c"}, "round-000-start")
    with pytest.raises(ValueError, match="retained 1/4"):
        _check_historical_landmarks({"a", "b", "c", "d"}, {"a"}, "round-000-start")
    with pytest.raises(ValueError, match="retained 0/2"):
        _check_historical_landmarks({"a", "b"}, set(), "round-000-start")


def test_wm_recording_fallback_deduplicates_pointer_lock_and_carries_yaw():
    scheduled = matrix_actions([
        {"movement": "idle", "yaw": "right", "pitch": "still", "weight": 2},
        {"movement": "forward", "yaw": "left", "pitch": "still", "weight": 2},
    ], 15)
    # Force fallback with empty confident samples and fractional scale via tiny yaw values
    scheduled["mouse"] = [[0.0, 0.002] for _ in range(len(scheduled["mouse"]))]
    events, basis = compile_trace(scheduled, 12, 57 / 12, {"sample_fps": 6, "samples": []})
    assert basis == [{"start": 0.0, "end": 57 / 12, "source": "estimated_from_conditioning"}]
    locks = [event for event in events if event["event"] == "pointer_lock"]
    assert len(locks) == 1
    moves = [event for event in events if event["event"] == "mouse_move"]
    assert len(moves) >= 1 and sum(event["dx"] for event in moves) > 0


def test_agent_build_handles_minimal_workspace_json_and_restores_build_md(tmp_path, monkeypatch):
    from recreate.creation import agent

    run_dir = tmp_path / "run"
    candidate = run_dir / "candidate"
    agent_dir = run_dir / "agent"
    candidate.mkdir(parents=True)
    agent_dir.mkdir(parents=True)
    (agent_dir / "video-tools-mcp.json").write_text(
        json.dumps({"mcpServers": [{"name": "video_reference"}, {"name": "reference_replay"}]}),
        encoding="utf-8",
    )
    prompt_path = run_dir / "prompt.md"
    prompt_path.write_text("Minimal creation prompt body.\n", encoding="utf-8")
    round_dir = tmp_path / "round"
    round_dir.mkdir()
    sheet = round_dir / "evidence.jpg"
    sheet.touch()
    build_doc = tmp_path / "work" / "creation-repair" / "BUILD.md"
    seen = {}

    monkeypatch.setattr(agent, "project_instructions", lambda _name: build_doc)

    def fake_codex(args, prompt, cwd, log, **kwargs):
        wrapper = agent_dir / "tool"
        doc_text = build_doc.read_text(encoding="utf-8")
        seen["prompt"] = prompt
        seen["doc_during"] = doc_text
        seen["wrapper_exists"] = wrapper.is_file()
        seen["wrapper_exec"] = os.access(wrapper, os.X_OK)
        seen["wrapper_path"] = str(wrapper)
        seen["cwd"] = cwd

    monkeypatch.setattr(agent, "codex", fake_codex)
    prepared = {"run": run_dir, "candidate": candidate, "prompt": prompt_path}
    native = {"name": "creation-repair", "sheet": sheet}
    agent.build(object(), prepared, round_dir, native, failure="retry walk", round_id=1)

    assert seen["cwd"] == candidate
    assert seen["wrapper_exists"] and seen["wrapper_exec"]
    assert f"Read ONLY {build_doc}" in seen["prompt"]
    assert seen["wrapper_path"] in seen["doc_during"]
    assert "inherits the accepted game" in seen["doc_during"]
    assert not (agent_dir / "tool").exists()
    restored = build_doc.read_text(encoding="utf-8")
    assert "uv run python -m recreate tool creation-repair" in restored
    assert seen["wrapper_path"] not in restored
