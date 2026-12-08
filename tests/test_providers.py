"""Tests for Model Provider SDK (`WorldModelProvider`, `ImageGenProvider`, `Asset3DProvider`)."""

from pathlib import Path
from PIL import Image

from v2v.providers import (
    Asset3DProvider,
    FixtureVideoProvider,
    ImageGenProvider,
    LocalImageProvider,
    Tripo3DProvider,
    WorldModelProvider,
)


def test_local_image_and_fixture_video_providers(tmp_path):
    src_img = tmp_path / "src.png"
    Image.new("RGB", (800, 600), (40, 120, 200)).save(src_img)
    img_provider = LocalImageProvider(src_img)
    assert isinstance(img_provider, ImageGenProvider)
    assert img_provider.preflight()["ok"]
    img_res = img_provider.generate("a tower", tmp_path / "img_out")
    assert img_res.anchor_path.is_file()
    with Image.open(img_res.anchor_path) as anchor:
        assert anchor.size == (640, 352)

    src_vid = tmp_path / "fixture.mp4"
    src_vid.write_bytes(b"fake-mp4-bytes")
    actions = tmp_path / "actions.json"
    actions.write_text('{"keyboard": [], "mouse": []}', encoding="utf-8")
    wm_provider = FixtureVideoProvider(src_vid)
    assert isinstance(wm_provider, WorldModelProvider)
    assert wm_provider.preflight()["ok"]
    wm_res = wm_provider.rollout(img_res.anchor_path, actions, tmp_path / "rollout")
    assert wm_res.video_path.is_file() and wm_res.provider == "fixture"


def test_tripo3d_provider_protocol_and_ledger_isolation(tmp_path):
    provider = Tripo3DProvider(tmp_path / "game", ledger_path=tmp_path / "ledger.json")
    assert isinstance(provider, Asset3DProvider)
    listed = provider.assets_list()
    assert listed["tasks"] == [] and listed["run_budget_credits"] == 3000
