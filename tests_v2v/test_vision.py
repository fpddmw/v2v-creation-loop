"""Tests for `v2v.core.vision` against a real synthesized video."""

import subprocess

from v2v.contracts import Observation
from v2v.core import vision
from v2v.internal.ffmpeg import ffmpeg_exe


def test_vision_pipeline_end_to_end(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=12:duration=2.0", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    m = vision.meta(clip)
    assert m.width == 640 and m.height == 360 and m.duration_seconds > 1.5

    obs = vision.observe(clip, round_id=0, out_dir=tmp_path / "obs", count=4, sample_width=320)
    assert isinstance(obs, Observation)
    assert len(obs.frames) == 4
    assert (tmp_path / "obs" / "evidence.jpg").is_file()
    assert (tmp_path / "obs" / "observation.json").is_file()
    assert obs.motion["summary"]["pairs"] >= 2
    assert len(obs.motion_track["rows"]) >= 2
