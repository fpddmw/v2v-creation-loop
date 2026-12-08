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
