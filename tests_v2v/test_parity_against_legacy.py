"""Side-by-side behavioral and numerical parity checks between legacy (`bench_builder`/`recreate`) and `v2v`."""

import json
import subprocess

from v2v.internal.ffmpeg import ffmpeg_exe
from v2v.core import imagine as v2v_imagine, vision as v2v_vision, workspace as v2v_workspace
from v2v.internal import (
    grade_match as v2v_grade,
    motion_track as v2v_motion,
    replay_fidelity as v2v_fidelity,
    spatial_measure as v2v_spatial_measure,
)

from bench_builder import (
    grade_match as legacy_grade,
    motion_track as legacy_motion,
    replay_fidelity as legacy_fidelity,
    spatial_measure as legacy_spatial_measure,
)
from bench_builder.render_kit import install as legacy_render_kit_install
from recreate.creation.loop import matrix_actions as legacy_matrix_actions
from recreate.creation.wm_recording import compile_trace as legacy_compile_trace


def _make_textured_clip(path, *, seconds=2.0, fps=12):
    subprocess.run(
        [
            ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=640x360:rate={fps}:duration={seconds}",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_compile_actions_and_compile_trace_exact_parity(tmp_path):
    segments = [
        {"movement": "idle", "yaw": "gentle_right", "pitch": "still", "weight": 1},
        {"movement": "forward_left", "yaw": "still", "pitch": "gentle_up", "weight": 5},
    ]
    old_sched = legacy_matrix_actions(segments, 15, retry=1)
    new_sched = v2v_imagine.compile_actions(segments, 15, retry=1)
    assert new_sched.keyboard == old_sched["keyboard"]
    assert new_sched.mouse == old_sched["mouse"]

    act_path = tmp_path / "actions.json"
    act_path.write_text(json.dumps(old_sched), encoding="utf-8")
    clip = tmp_path / "clip.mp4"
    _make_textured_clip(clip, seconds=3.0, fps=12)

    motion = {"sample_fps": 6, "samples": [[0, 20, 0, True], [1 / 6, 20, 0, True], [2 / 6, 20, 0, True]]}
    old_events, old_basis = legacy_compile_trace(old_sched, 12.0, 3.0, motion)
    new_trace = v2v_workspace.compile_trace(act_path, clip, motion=motion, session_dir=tmp_path / "session")
    assert new_trace.mouse_calibration == old_basis
    assert new_trace.events == old_events
    assert (tmp_path / "session" / "input.jsonl").is_file()
    assert (tmp_path / "session" / "session_metadata.json").is_file()


def test_motion_track_and_spatial_measure_exact_parity(tmp_path):
    clip = tmp_path / "clip.mp4"
    _make_textured_clip(clip, seconds=2.0, fps=12)

    old_mt = legacy_motion.measure_motion(clip, fps=6.0)
    new_mt = v2v_motion.measure_motion(clip, fps=6.0)
    assert new_mt == old_mt

    old_cmp = legacy_motion.compare_motion(old_mt, old_mt, min_bins=2)
    new_cmp = v2v_motion.compare_motion(new_mt, new_mt, min_bins=2)
    assert new_cmp == old_cmp

    from PIL import Image

    img_dir = tmp_path / "frames"
    sampled = v2v_vision.sample(clip, out_dir=img_dir, count=2, width=320)
    with Image.open(sampled["frames"][0]["path"]) as im:
        rgb = im.convert("RGB")
        assert v2v_spatial_measure.estimate_view(rgb) == legacy_spatial_measure.estimate_view(rgb)


def test_replay_fidelity_grade_match_and_workspace_init_parity(tmp_path):
    from v2v.internal.ffmpeg import ensure_ffmpeg_on_path

    ensure_ffmpeg_on_path(tmp_path)
    clip = tmp_path / "clip.mp4"
    _make_textured_clip(clip, seconds=2.0, fps=12)

    f1 = legacy_fidelity.grab(clip, 0.5)
    f2 = v2v_fidelity.grab(clip, 0.5)
    assert f1 is not None and f2 is not None and (f1 == f2).all()

    g1 = legacy_grade.oklab_to_srgb(legacy_grade.srgb_to_oklab(f1 / 255.0))
    g2 = v2v_grade.oklab_to_srgb(v2v_grade.srgb_to_oklab(f2 / 255.0))
    assert abs(g1 - g2).max() < 1e-6

    legacy_cand = tmp_path / "legacy_game"
    (legacy_cand / "lib").mkdir(parents=True)
    (legacy_cand / "lib" / "three.module.js").write_text("export const REVISION = '185';\n", encoding="utf-8")
    legacy_report = legacy_render_kit_install(legacy_cand, cache=tmp_path / "empty_cache", allow_fetch=False)

    new_cand = tmp_path / "new_game"
    new_report = v2v_workspace.init(new_cand, engine="threejs", pbr_cache=tmp_path / "empty_cache", allow_fetch=False)
    assert (new_cand / "lib" / "three.module.js").is_file()
    assert (new_cand / "lib" / "render-kit" / "spatial.js").is_file()
    assert (new_cand / "lib" / "render-kit" / "look.js").is_file()
    assert new_report.addons_revision == legacy_report.addons_revision
    assert new_report.materials == legacy_report.materials
