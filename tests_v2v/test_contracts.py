"""Tests for versioned `v2v.contracts` schemas and validation boundaries."""

import json
import pytest

from v2v.contracts import (
    ActionSchedule,
    ActionSegment,
    ActionTrace,
    CameraPose,
    Checkpoint,
    ContractError,
    CreationDelta,
    CreationRoutes,
    Observation,
    RouteStep,
    Task,
    VerificationIssue,
    VerificationResult,
    VideoMeta,
    WorldIntent,
    WorldState,
    load_contract,
)


def test_task_world_checkpoint_observation_verification_roundtrip(tmp_path):
    task = Task(
        phase="build",
        engine="threejs",
        round_id=1,
        inherited=True,
        workspace_dir="/tmp/game",
        skills=["skills/engines/threejs/core/SKILL.md"],
        inputs={"anchor": "/tmp/anchor.png"},
        outputs={"routes": "/tmp/game/creation_routes.json"},
        checkpoint_id="round-001-start",
    )
    task_file = task.save(tmp_path / "task.json")
    loaded_task = load_contract(task_file)
    assert isinstance(loaded_task, Task) and loaded_task.round_id == 1

    world = WorldState(
        idea="Stone courtyard",
        engine="threejs",
        intent=WorldIntent(premise="Explore an ancient courtyard", player_experience="First-person walk"),
    )
    world_file = world.save(tmp_path / "world_state.json")
    assert isinstance(load_contract(world_file), WorldState)

    ckpt = Checkpoint(
        id="round-001-start",
        description="Start at the stone arch",
        pose=CameraPose(position=[0.0, 1.65, 2.0], yaw_deg=0.0, pitch_deg=0.0, hfov_deg=70.0),
        objects=["r000-arch-1"],
    )
    assert isinstance(load_contract(ckpt.save(tmp_path / "checkpoint.json")), Checkpoint)

    obs = Observation(
        round_id=1,
        video=VideoMeta(id="clip", path="/tmp/clip.mp4", duration_seconds=4.0, fps=12.0, width=640, height=352),
        delta=CreationDelta(
            usable=True,
            reason="coherent",
            connection="Through archway",
            shared_landmarks=["r000-arch-1"],
            visible_additions=[{"id": "r001-f01", "frames": [0, 1], "observation": "fountain", "implementation": "add fountain"}],
        ),
    )
    assert isinstance(load_contract(obs.save(tmp_path / "obs.json")), Observation)

    ver = VerificationResult(
        kind="seam",
        passed=True,
        summary="outbound=2.1m",
        metrics={"outbound_distance_m": 2.1},
        issues=[VerificationIssue(code="info", message="ok", severity="info")],
    )
    assert isinstance(load_contract(ver.save(tmp_path / "ver.json")), VerificationResult)


def test_contract_validation_errors(tmp_path):
    with pytest.raises(ContractError):
        Task(phase="invalid", engine="threejs", round_id=0, inherited=False, workspace_dir="/tmp/g")

    with pytest.raises(ContractError):
        CreationRoutes.from_dict({"outbound": [], "return_path": [{"keys": ["KeyW"], "ms": 500, "dx": 0, "dy": 0}]})

    with pytest.raises(ContractError):
        RouteStep.from_dict({"keys": ["InvalidKey"], "ms": 500, "dx": 0, "dy": 0})

    with pytest.raises(ContractError):
        CreationDelta(usable=True, reason="empty", connection="none", visible_additions=[])

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": "v2v.task.v999"}), encoding="utf-8")
    with pytest.raises(ContractError):
        load_contract(bad)

    with pytest.raises(ContractError):
        ActionTrace(events=[], fps=12.0, duration_seconds=1.0)

    with pytest.raises(ContractError):
        ActionSchedule(keyboard=[[0, 0, 0, 0]], mouse=[[0.0, 0.0]], latent_frames=15, segments=[ActionSegment("forward")])
