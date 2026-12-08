---
name: video-observation
description: Evidence-linked video analysis discipline using v2v vision tools — sampling, coordinate provenance, camera geometry, and avoiding hallucination.
---

# Video Observation

1. **Survey before zooming in**:
   - Start with video metadata (`v2v vision meta <video>`) and an evenly spaced low-resolution contact sheet (`v2v vision sample ...`).
   - Run `v2v vision measure-view` (for horizon, roll, FOV, normalized 0..1 grids) and `v2v vision measure-motion` / `motion-track` (for pan/tilt/expand/cuts) before writing numerical camera claims.

2. **Chronological & visual provenance**:
   - Every claimed feature or event must cite inspected frame indices and exact timestamps (`timestamp_seconds`).
   - State native resolution vs resized inspection coordinates explicitly; enlargement does not add missing detail.
   - Record only what visual evidence actually establishes—treat uncertain occluded regions as unverified rather than inventing details.

3. **Output format**:
   - Produce clean structured JSON matching `v2v.observation.v1` (`Observation` / `CreationDelta`) when handing off to builders or automated loops.
