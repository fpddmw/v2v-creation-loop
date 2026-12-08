"""Tests for `v2v.core.workspace` lifecycle: init, inherit, snapshot, deliver, doctor."""

import json

from v2v.core import workspace


def test_workspace_init_inherit_snapshot_deliver_and_doctor(tmp_path):
    r0 = tmp_path / "round0"
    rep0 = workspace.init(r0, engine="threejs", pbr_cache=tmp_path / "empty-pbr")
    assert (r0 / "index.html").is_file()
    assert (r0 / "lib" / "three.module.js").is_file()
    assert (r0 / "lib" / "render-kit" / "spatial.js").is_file()
    assert (r0 / "lib" / "render-kit" / "three.js").read_text(encoding="utf-8").strip().endswith("'../three.module.js';")
    assert rep0.three_revision == "185"

    # Custom file + verification noise should behave properly on snapshot & inherit & deliver
    (r0 / "scene.js").write_text("// custom scene v1\n", encoding="utf-8")
    (r0 / "verification").mkdir()
    (r0 / "verification" / "temp.log").write_text("noise\n", encoding="utf-8")
    (r0 / "creation_routes.json").write_text("{}\n", encoding="utf-8")

    c0 = workspace.snapshot(r0, round_id=0)
    assert c0 == workspace.snapshot(r0, round_id=0)

    r1 = tmp_path / "round1"
    workspace.init(r1, engine="threejs", from_game=r0, pbr_cache=tmp_path / "empty-pbr")
    assert (r1 / "scene.js").read_text(encoding="utf-8") == "// custom scene v1\n"
    assert not (r1 / "verification").exists()

    delivered = workspace.deliver(r1, tmp_path / "delivery")
    assert (tmp_path / "delivery" / "game" / "scene.js").is_file()
    assert not (tmp_path / "delivery" / "game" / "creation_routes.json").exists()
    assert json.loads((tmp_path / "delivery" / "delivery.json").read_text(encoding="utf-8"))["file_count"] == delivered["file_count"]

    doc = workspace.doctor()
    assert doc["runtime_threejs"] and doc["runtime_kit"] and doc["gamegym"] is True
