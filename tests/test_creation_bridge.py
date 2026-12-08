"""Regression checks for the native creation task and input bridge."""

import json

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


def test_verify_native_requires_satisfied_build_progress(tmp_path, monkeypatch):
    import pytest
    from recreate import building
    from recreate.creation import play

    candidate = tmp_path / "candidate"
    candidate.mkdir()
    round_dir = tmp_path / "round"
    round_dir.mkdir()
    monkeypatch.setattr(building, "progress", lambda _name: {
        "passed": 0, "total": 2, "targetPercent": 100, "targetSatisfied": False, "runtimeSatisfied": False,
        "runtimeChecks": [{"id": "startup", "status": "pending"}],
    })
    monkeypatch.setattr(play, "native_tool", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected")))
    with pytest.raises(ValueError, match="Native build progress is incomplete"):
        play.verify_native(
            {"candidate": candidate, "run": tmp_path},
            {"name": "creation-test", "meta": {"duration_seconds": 4.75}, "checkpoint": {"id": "round-000-start"}},
            round_dir,
            [],
        )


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
