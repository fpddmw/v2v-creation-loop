# Matrix-Game 2.0 Universal Operational Reference

Exact runtime interface verified against `SkyworkAI/Matrix-Game` (`inference.py`, MIT) and `v2v/providers/matrix_driver.py`.

## 1. Supported Inputs vs Unsupported Modalities

| Channel | Specification in `v2v` | Enforcement |
| :--- | :--- | :--- |
| **Initial visual anchor** | Single RGB image resized/cropped to **`640 × 352`** | Multi-image conditioning NOT supported (`max_anchor_images = 1`) |
| **Keyboard tensor** | `(4 * (latent_frames - 1) + 1, 4)` binary `[W, S, A, D]` | Compiled deterministically from `library/motion/*.json` |
| **Mouse tensor** | `(4 * (latent_frames - 1) + 1, 2)` float `[pitch, yaw]` | Compiled deterministically; sample `0.1` scale is model-space units, **NOT `0.1°`** |
| **Latent frames** | Positive multiple of `3` (default **`15`** → **`57`** RGB frames; safe range `6..18`) | Enforced by `imagine.validate_plan()` and `matrix_driver.py` |
| **Text prompt** | **Removed / Unsupported** (`supports_text_prompt = false`) | Passing `prompt` or `text_prompt` fails `validate_plan()` |
| **Global maps / WorldState** | **Unsupported by model** | Read ONLY by Video Director & Analyzer; never sent to Matrix-Game |

## 2. Critical Timing & Calibration Pitfalls
1. **Export Timeline vs Inference Throughput**: Offline video export uses **12 FPS** (`57` frames ≈ `4.75 s`). Do NOT treat reported ~25 FPS streaming inference throughput as clip timeline duration.
2. **Mouse Conditioning ≠ Exact Physical Displacement**: Requesting `forward` + `yaw=0.04` may drift faster/slower or curve slightly depending on foreground geometry. Treat `ActionSchedule` as *requested controls*, `MotionTrack` as *observed visual motion*, `ActionTrace` as *compiled replay trace*, and `probe.json` as *actual runtime state*.
3. **Horizon & Anchor Cleanliness**: Matrix-Game preserves details present in the `640 × 352` anchor frame; facing straight into a blank stone wall starves depth parallax and causes texture swimming or collapse.
