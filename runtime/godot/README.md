# Godot Runtime SDK (Reserved Slot)

This directory is the reserved runtime slot for a future Godot engine family.
When Godot support is implemented, this directory will hold a self-contained Godot addon providing:

1. Startup `?checkpoint=<id>` / `checkpoint_scenes.json` state restoration matching `v2v.checkpoint.v1`.
2. Scene & camera telemetry probe exporting camera pose (`position`, `yaw_deg`, `pitch_deg`, `roll_deg`, `hfov_deg`) and tagged objects matching `v2v/internal/spatial_compare.py`.
3. Look parameter binding matching `v2v.verification.v1`.

It is kept completely separate from `runtime/threejs/` and does not share Python prompt boilerplate.
