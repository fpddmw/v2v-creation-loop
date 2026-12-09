"""Agent-Native CreationLoop orchestrator: coarse stations + rollout budget ledger + receipt reuse."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping

from v2v.contracts import (
    ActionSchedule,
    ActionTrace,
    CreationDelta,
    CreationRoutes,
    ExplorationPlan,
    Observation,
    PlaceRecord,
    Task,
    VerificationIssue,
    VerificationResult,
    WorldIntent,
    WorldState,
    atomic_write_json,
    read_json,
    sha256_file,
)
from v2v.core import imagine, verify, vision, workspace

from .agents import AgentRunner, CodexRunner, ManualPause, ManualRunner, build_station_skills
from .policies import (
    ALLOWED_PLAYER_CONTROLS,
    DEFAULT_GATE_ROUND,
    DEFAULT_ROUNDS,
    DEFAULT_STYLE_PACK,
    LoopPolicy,
    build_round_feedback,
    check_receipt_valid,
    evaluate_verification,
    init_rollout_budget,
)
from .state import RunState, fingerprint_inputs, stage_order, sync_accepted_game


@dataclass
class LoopConfig:
    run_dir: Path | str
    idea: str = ""
    engine: str = "threejs"
    style: str = DEFAULT_STYLE_PACK
    rounds: int = DEFAULT_ROUNDS
    gate_round: int | None = DEFAULT_GATE_ROUND
    source_image: Path | str | None = None
    image_model: str = "gpt-image-1.5"
    world_model_ssh: str | None = None
    fixture_video: Path | str | None = None
    latent_frames: int = 15
    seed: int = 42
    enable_look_fit: bool = False
    pbr_cache: Path | str | None = None
    kit_cache: Path | str | None = None
    runner_kind: str = "manual"
    codex_bin: str | None = None
    codex_model: str | None = None
    codex_reasoning: str | None = None
    pause_after: tuple[str, ...] = ()
    policy: LoopPolicy = field(default_factory=LoopPolicy)

    def resolved_policy(self) -> LoopPolicy:
        return LoopPolicy(
            rounds=self.rounds,
            max_rollouts_per_round=self.policy.max_rollouts_per_round,
            max_repairs_per_round=self.policy.max_repairs_per_round,
            gate_round=self.gate_round,
            required_interaction_key=self.policy.required_interaction_key,
            style_pack=self.style,
        )


def _safe_verify(kind: str, fn: Callable[[], VerificationResult], out_dir: Path) -> VerificationResult:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        res = VerificationResult(
            kind=kind,
            passed=False,
            summary=f"{type(exc).__name__}: {exc}",
            issues=[VerificationIssue(code=type(exc).__name__.lower(), message=str(exc))],
        )
        res.save(out_dir / "verification.json")
        return res


class CreationLoop:
    """Thin Agent-Native Harness: `r{r}:video` -> `r{r}:coding` -> `r{r}:accept` -> `deliver`."""

    def __init__(self, config: LoopConfig, *, runner: AgentRunner | None = None) -> None:
        self.config = config
        self.policy = config.resolved_policy()
        self.state = RunState.load_or_create(
            config.run_dir,
            idea=config.idea,
            engine=config.engine,
            style=config.style,
            rounds=self.policy.rounds,
            gate_round=self.policy.gate_round,
        )
        if runner is not None:
            self.runner: AgentRunner = runner
        elif config.runner_kind == "codex":
            self.runner = CodexRunner(
                codex_bin=config.codex_bin,
                model=config.codex_model,
                reasoning_effort=config.codex_reasoning,
            )
        else:
            self.runner = ManualRunner()

    def status(self) -> dict[str, Any]:
        return {
            "schema_version": self.state.SCHEMA_VERSION,
            "run_dir": self.state.run_dir,
            "idea": self.state.idea,
            "style": self.state.style,
            "status": self.state.status,
            "active_stage": self.state.active_stage,
            "next_stage": self.state.next_incomplete_stage(),
            "rounds": self.state.rounds,
            "gate_round": self.state.gate_round,
            "stages": {
                k: {"status": v.status, "attempts": v.attempts, "error": v.error}
                for k, v in self.state.stages.items()
            },
        }

    def step(self, *, resume: bool = True) -> dict[str, Any]:
        """Execute one next incomplete or invalidated coarse station (`video`, `coding`, `accept`, or `deliver`)."""
        order = stage_order(self.state.rounds)
        if not resume:
            self.state.invalidate_from(order[0])

        for key in order:
            executed = self._process_stage(key, resume=resume)
            if executed:
                return {
                    "stage": key,
                    "status": self.state.status,
                    "stage_record": {
                        "status": self.state.stages[key].status,
                        "attempts": self.state.stages[key].attempts,
                        "artifacts": self.state.stages[key].artifacts,
                        "error": self.state.stages[key].error,
                    },
                    "next_stage": self.state.next_incomplete_stage(),
                }
        return {"stage": None, "status": self.state.status, "next_stage": None}

    def run(self, *, resume: bool = True) -> dict[str, Any]:
        """Run all stations sequentially until completed, paused, or failed."""
        order = stage_order(self.state.rounds)
        if not resume:
            self.state.invalidate_from(order[0])
        for key in order:
            executed = self._process_stage(key, resume=True)
            if self.state.status in {"paused_for_manual", "failed"}:
                break
            if executed and ":" in key:
                station = key.split(":", 1)[1]
                if station in self.config.pause_after:
                    self.state.status = "paused"
                    self.state.save()
                    break
        return self.status()

    def deliver_now(self) -> dict[str, Any]:
        self._run_deliver(resume=False)
        return self.status()

    def _ensure_initial_world(self) -> Path:
        snap_key = "init"
        raw = self.state.world_snapshots.get(snap_key)
        if raw and Path(raw).is_file():
            return Path(raw)
        world = WorldState(
            idea=self.state.idea,
            engine=self.state.engine,
            style_pack=self.state.style,
            frontier={
                "checkpoint_id": "round-000-start",
                "anchor_path": str((self.state.bootstrap_dir / "anchor.png").resolve()),
                "views": [],
                "landmarks": [],
            },
        )
        self.state.save_world_state(world, snapshot_key=snap_key)
        self.state.save()
        return Path(self.state.world_snapshots[snap_key])

    def _prev_world_snapshot_path(self, round_id: int) -> Path:
        if round_id == 0:
            return self._ensure_initial_world()
        snap_key = f"r{round_id - 1}"
        raw = self.state.world_snapshots.get(snap_key)
        if raw and Path(raw).is_file():
            return Path(raw)
        raise RuntimeError(f"Missing world snapshot {snap_key!r} required before round {round_id}")

    def _process_stage(self, key: str, *, resume: bool) -> bool:
        try:
            if key == "deliver":
                return self._run_deliver(resume=resume)
            round_part, station = key.split(":", 1)
            round_id = int(round_part[1:])
            dispatch = {
                "video": self._run_video_station,
                "coding": self._run_coding_station,
                "accept": self._run_accept_station,
            }
            return dispatch[station](round_id, resume=resume)
        except ManualPause as pause:
            rec = self.state.stages.get(key)
            self.state.mark_waiting_manual(key, input_fp=rec.input_fingerprint if rec else "", error=pause.instructions)
            return True

    def _run_video_station(self, round_id: int, *, resume: bool) -> bool:
        key = f"r{round_id}:video"
        rdir = self.state.round_dir(round_id)
        rdir.mkdir(parents=True, exist_ok=True)
        snap_path = self._prev_world_snapshot_path(round_id)
        prev_world = WorldState.load(snap_path)
        frontier = dict(prev_world.frontier or {})

        style_info = workspace.load_style_pack(self.policy.style_pack)
        caps_path = rdir / "provider_capabilities.json"
        budget_path = rdir / "budget.json"
        plan_path = rdir / "exploration_plan.json"
        actions_path = rdir / "actions.json"
        obs_path = rdir / "observe" / "observation.json"
        sanity_path = rdir / "observe" / "sanity.json"
        delta_path = rdir / "delta.json"
        trace_path = rdir / "action_trace.json"
        session_dir = rdir / "session"
        brief_path = self.state.bootstrap_dir / "brief.json"
        anchor_in = (
            Path(str(frontier.get("anchor_path"))).resolve()
            if round_id > 0 and frontier.get("anchor_path")
            else (self.state.bootstrap_dir / "anchor.png").resolve()
        )
        src_img = Path(self.config.source_image).resolve() if (round_id == 0 and self.config.source_image) else None
        prev_feedback_path = self.state.round_dir(round_id - 1) / "round_feedback.json" if round_id > 0 else None

        input_fp = fingerprint_inputs(
            {
                "round_id": round_id,
                "world_snap": {"file": str(snap_path)},
                "style_md": {"file": style_info["style_md_path"]},
                "style_prompt": {"file": str(Path(style_info["style_dir"]) / "prompt.json")},
                "source_image": {"file": str(src_img)} if src_img else None,
                "frontier_anchor": {"file": str(anchor_in)} if round_id > 0 else None,
                "round_feedback": {"file": str(prev_feedback_path)} if (prev_feedback_path and prev_feedback_path.is_file()) else None,
                "gate_round": self.policy.gate_round,
            }
        )
        required = [plan_path, actions_path, obs_path, delta_path, trace_path, session_dir / "input.jsonl"]
        if round_id == 0:
            required.extend([brief_path, anchor_in])

        prior_rec = self.state.stages[key]
        preserve_manual_budget = bool(
            resume and prior_rec.status == "waiting_manual" and prior_rec.input_fingerprint == input_fp and budget_path.is_file()
        )
        if resume and self.state.reconcile_stage(key, input_fp, required):
            return False

        self.state.stages[key].input_fingerprint = input_fp
        atomic_write_json(caps_path, imagine.provider_capabilities("matrix-game-2"))
        if not preserve_manual_budget:
            init_rollout_budget(budget_path, round_id, max_rollouts=self.policy.max_rollouts_per_round)

        inputs: dict[str, str] = {
            "world_state": str(snap_path),
            "provider_capabilities": str(caps_path),
            "budget": str(budget_path),
            "style_md": str(style_info["style_md_path"]),
            "style_prompt": str(Path(style_info["style_dir"]) / "prompt.json"),
            "asset_catalog": str((imagine.LIBRARY_ROOT / "assets" / "catalog.json").resolve()),
            "motion_primitives_dir": str((imagine.LIBRARY_ROOT / "motion").resolve()),
        }
        if src_img is not None:
            inputs["source_image"] = str(src_img)
        if round_id > 0:
            inputs["anchor"] = str(anchor_in)
            for idx, vpath in enumerate(frontier.get("views") or []):
                inputs[f"frontier_view_{idx}"] = str(vpath)
            if self.state.accepted_game_dir.is_dir():
                inputs["accepted_game_dir"] = str(self.state.accepted_game_dir)
            if prev_feedback_path is not None and prev_feedback_path.is_file():
                inputs["round_feedback"] = str(prev_feedback_path)
        for idx, rpath in enumerate(style_info.get("references") or []):
            inputs[f"style_reference_{idx}"] = str(rpath)

        outputs: dict[str, str] = {
            "exploration_plan": str(plan_path),
            "actions": str(actions_path),
            "observation": str(obs_path),
            "delta": str(delta_path),
        }
        if round_id == 0:
            self.state.bootstrap_dir.mkdir(parents=True, exist_ok=True)
            outputs["brief"] = str(brief_path)
            outputs["anchor"] = str(anchor_in)

        notes = [
            f"Autonomous Video Agent Station for Round {round_id} (goal: Buildable Imagination under Style Pack {self.policy.style_pack!r}).",
            f"Hard budget ledger: pass `--budget {budget_path}` to `./bin/v2v imagine rollout` (max {self.policy.max_rollouts_per_round} rollouts).",
            f"Do NOT invent unsupported Matrix-Game args; default latent_frames={self.config.latent_frames}, seed={self.config.seed + round_id * 100}.",
            "Write exploration_plan.json -> validate-plan -> (optional capture-anchor) -> compile-plan -> rollout -> vision observe/sanity -> final usable delta.json.",
        ]
        if round_id == 0:
            notes.append(
                f"Round 0 anchor command: run `./bin/v2v imagine anchor --brief {brief_path} --out {self.state.bootstrap_dir}` (pass the directory, not anchor.png) to produce {anchor_in}."
            )
        if self.config.fixture_video:
            notes.append(f"Use fixture world-model video: --fixture {Path(self.config.fixture_video).resolve()}")
        elif self.config.world_model_ssh:
            notes.append(f"Use Matrix-Game SSH host: --ssh {self.config.world_model_ssh}")
        if self.policy.gate_round is not None and round_id == self.policy.gate_round:
            notes.append(
                f"Gate-Setup Round (round {round_id}): the accepted game does NOT yet have a {self.policy.required_interaction_key} "
                "gate trigger — Coding Station in THIS round will build it. Do NOT expect Matrix-Game to open the closed "
                "gate or enter the room beyond it. Advance into the close-up gate approach/threshold to expose jambs, "
                "flanking masonry, piers, and threshold floor contact; treat close-up doorway/threshold geometry as usable "
                "buildable novelty (not a failure)."
            )
        elif self.policy.gate_round is not None and round_id == self.policy.gate_round + 1:
            notes.append(
                f"Post-Gate Round: the accepted game has a verified {self.policy.required_interaction_key} gate built in "
                f"Round {self.policy.gate_round}. Set pre_interaction + anchor_policy='capture_after_interaction' and run "
                f"`./bin/v2v verify capture-anchor --game {self.state.accepted_game_dir} "
                f"--checkpoint round-{self.policy.gate_round:03d}-start --after-pass --out {rdir / 'post_open_anchor'}` before rollout "
                "so the player opens the gate and steps cleanly onto the outer threshold landing overlooking unexplored space. "
                "Use latent_frames=15 (or 18 on retry) with advance/cross-threshold/reveal-right to explore brand-new space beyond the landing."
            )

        task = Task(
            phase="plan" if round_id > 0 else "bootstrap",
            engine=self.state.engine,
            round_id=round_id,
            inherited=round_id > 0,
            workspace_dir=str(rdir),
            skills=build_station_skills("video", round_id=round_id, engine=self.state.engine),
            inputs=inputs,
            outputs=outputs,
            checkpoint_id=str(frontier.get("checkpoint_id") or f"round-{round_id:03d}-start"),
            notes=notes,
        )
        task_path = rdir / "task_video.json"
        task.save(task_path)
        self.runner.run(task, task_path, rdir / "video_logs")

        # Hard exit verification (Python enforces bounds without dictating agent choices).
        budget = read_json(budget_path)
        used = int(budget.get("used") or 0)
        if used > int(budget.get("max_rollouts") or self.policy.max_rollouts_per_round):
            raise RuntimeError(f"Rollout budget exceeded in {budget_path}: used={used}")
        if round_id == 0:
            WorldIntent.from_dict(read_json(brief_path))
        plan = imagine.validate_plan(plan_path)
        ActionSchedule.load(actions_path)
        obs = Observation.load(obs_path)
        delta = CreationDelta.from_dict(read_json(delta_path))
        sanity = vision.check_sanity(obs, out_path=sanity_path)

        obs.delta = delta
        obs.save(obs_path)

        if not sanity["ok"] or not delta.usable:
            reason = "; ".join(sanity["issues"]) if not sanity["ok"] else delta.reason
            self.state.mark_failed(
                key,
                input_fp=input_fp,
                error=f"Video Station failed R2V feasibility gate: {reason}",
                artifacts={"exploration_plan": str(plan_path), "delta": str(delta_path), "sanity": str(sanity_path)},
                attempts=max(1, used),
            )
            return True

        if not (trace_path.is_file() and (session_dir / "input.jsonl").is_file() and (session_dir / "session_metadata.json").is_file()):
            trace = workspace.compile_trace(
                actions_path,
                obs.video.path,
                motion=obs.motion,
                session_dir=session_dir,
                origin="fixture" if self.config.fixture_video else "matrix-game",
                title=f"round-{round_id:03d}",
            )
            trace.save(trace_path)
        else:
            ActionTrace.load(trace_path)

        cap_report_path = rdir / "post_open_anchor" / "capture_report.json"
        post_open_art: dict[str, str] = {}
        if cap_report_path.is_file():
            post_open_art["post_open_capture"] = str(cap_report_path)
            anchor_captured = str(read_json(cap_report_path).get("anchor_path") or "")
            if anchor_captured and Path(anchor_captured).is_file():
                post_open_art["anchor"] = anchor_captured

        self.state.mark_completed(
            key,
            input_fp=input_fp,
            artifacts={
                **({"brief": str(brief_path), "anchor": str(anchor_in)} if round_id == 0 else {}),
                **post_open_art,
                "exploration_plan": str(plan_path),
                "actions": str(actions_path),
                "observation": str(obs_path),
                "motion_track": str(rdir / "observe" / "motion_track.json"),
                "sanity": str(sanity_path),
                "delta": str(delta_path),
                "action_trace": str(trace_path),
                "session": str(session_dir),
                "budget": str(budget_path),
                "video": obs.video.path,
            },
            attempts=max(1, used),
            output_fp=sha256_file(delta_path),
        )
        return True

    def _run_coding_station(self, round_id: int, *, resume: bool) -> bool:
        key = f"r{round_id}:coding"
        rdir = self.state.round_dir(round_id)
        snap_path = self._prev_world_snapshot_path(round_id)
        prev_world = WorldState.load(snap_path)
        video_art = self.state.stages[f"r{round_id}:video"].artifacts
        candidate_dir = self.state.candidate_dir(round_id)
        vroot = self.state.verify_dir(round_id)

        input_fp = fingerprint_inputs(
            {
                "world_snap": {"file": str(snap_path)},
                "delta": {"file": str(video_art["delta"])},
                "observation": {"file": str(video_art["observation"])},
                "action_trace": {"file": str(video_art["action_trace"])},
                "style": self.policy.style_pack,
                "from_game": str(self.state.accepted_game_dir) if round_id > 0 else None,
            }
        )
        prior_rec = self.state.stages[key]
        preserve_manual_workspace = bool(
            resume
            and prior_rec.status == "waiting_manual"
            and prior_rec.input_fingerprint == input_fp
            and (candidate_dir / "lib" / "three.module.js").is_file()
        )
        if resume and self.state.reconcile_stage(
            key, input_fp, [candidate_dir / "index.html", candidate_dir / "creation_routes.json"]
        ):
            return False

        self.state.stages[key].input_fingerprint = input_fp
        if not preserve_manual_workspace:
            workspace.init(
                candidate_dir,
                engine=self.state.engine,
                from_game=self.state.accepted_game_dir if round_id > 0 else None,
                pbr_cache=self.config.pbr_cache,
                kit_cache=self.config.kit_cache,
                style=self.policy.style_pack,
            )

        hist_path = rdir / "historical_checkpoints.json"
        historical_routes = [
            list(p.outbound["outbound"])
            for p in prev_world.places
            if isinstance(p.outbound, Mapping) and p.outbound.get("outbound")
        ]
        atomic_write_json(hist_path, {"checkpoints": list(prev_world.checkpoints), "routes": historical_routes})
        for sub in ("seam", "controls", "replay"):
            (vroot / sub).mkdir(parents=True, exist_ok=True)

        frontier = dict(prev_world.frontier or {})
        ckpt_id = str(frontier.get("checkpoint_id") or f"round-{round_id:03d}-start")
        style_info = workspace.load_style_pack(self.policy.style_pack)

        inputs = {
            "world_state": str(snap_path),
            "historical_checkpoints": str(hist_path),
            "exploration_plan": str(video_art["exploration_plan"]),
            "observation": str(video_art["observation"]),
            "delta": str(video_art["delta"]),
            "action_schedule": str(video_art["actions"]),
            "motion_track": str(video_art["motion_track"]),
            "action_trace": str(video_art["action_trace"]),
            "session": str(video_art["session"]),
            "evidence_sheet": str(rdir / "observe" / "evidence.jpg"),
            "style_md": str(style_info["style_md_path"]),
            "kit_catalog": str(candidate_dir / "assets" / "kit" / "catalog.json"),
            "verify_seam_dir": str(vroot / "seam"),
            "verify_controls_dir": str(vroot / "controls"),
            "verify_replay_dir": str(vroot / "replay"),
        }
        if frontier.get("anchor_path"):
            inputs["anchor"] = str(frontier["anchor_path"])
        if round_id == 0 and video_art.get("anchor"):
            inputs["anchor"] = str(video_art["anchor"])
        post_cap_raw = video_art.get("post_open_capture")
        post_cap = read_json(post_cap_raw) if (post_cap_raw and Path(post_cap_raw).is_file()) else None
        if post_cap is not None:
            inputs["post_open_capture"] = str(post_cap_raw)
            if post_cap.get("anchor_path"):
                inputs["anchor"] = str(post_cap["anchor_path"])

        require_interaction = self.policy.gate_round is not None and round_id == self.policy.gate_round
        notes = [
            f"Supported player controls ONLY: {', '.join(ALLOWED_PLAYER_CONTROLS)}.",
            f"Shared Style Pack {self.policy.style_pack!r}: load curated CC0 GLBs from assets/kit/catalog.json & keep look.json aligned.",
            "NEVER add replay-only teleports, setPose() shortcuts, or video overlays.",
            f"You may self-verify inside this station into {vroot}/{{seam,controls,replay}}; clean matching receipts will be reused in 0s at Accept!",
            f"Historical checkpoints to restore on ?checkpoint=<id>: {[c.get('id') for c in prev_world.checkpoints] + [ckpt_id]}",
        ]
        if require_interaction:
            notes.extend(
                [
                    f"Gate Round: implement a real {self.policy.required_interaction_key}-triggered gate (blocks while closed, opens & clears collision on {self.policy.required_interaction_key}).",
                    "Do NOT prebuild the world beyond the closed gate yet; stop at the gate threshold seam.",
                    "Stand-off framing: stop `outbound` 2.0-2.4 m in front of the closed gate (close enough that Matrix-Game clears the doorway in <2s, yet far enough that `before_interaction.png` and `interaction_after.png` frame the full doorway jambs and opening leaves) with `KeyE` interaction reach >= 3.5 m.",
                    "Short threshold apron + rich depth backdrop: behind the opened gate, build ONLY a short 4-5 m walkable stone threshold landing beyond the sill (just enough for `pass_probe` to step 2.0-2.5 m past the gate, ending at a clear stone step/collider — NEVER build a 25-40 m slab highway!). Keep `look.sky.visible = true` (moonlit twilight sky, NO opaque fog/mist cylinder) and surround the unwalkable distance beyond the 5 m landing (15-35 m away) with textured moonlit ruins ground/sand and distant low ruined masonry/pillar silhouettes against the twilight horizon so Matrix-Game has crisp parallax seeds to invent the Round 2 chamber without Round 1 prebuilding playable rooms.",
                    "Include `interaction` in creation_routes.json and pass `--require-interaction` when self-verifying seam.",
                ]
            )
        if self.policy.gate_round is not None and round_id == self.policy.gate_round + 1:
            notes.extend(
                [
                    "Post-gate round: preserve all historical geometry + interactive gate, build newly imagined world beyond the opened gate.",
                    "Include `from_spawn` and continuous `playthrough` (`spawn -> ... -> KeyE -> ... -> return to spawn`) in creation_routes.json.",
                ]
            )
            if post_cap is not None:
                notes.append(
                    f"Post-gate checkpoint pose: ?checkpoint={ckpt_id} must start with the gate OPEN at the exact pose in "
                    "task.inputs.post_open_capture (`capture_report.json['pose']`) so replay and seam start at the exact Matrix-Game "
                    "post-open landing anchor; normal root spawn (no ?checkpoint) must still start at round-000-start with the gate "
                    "CLOSED so `from_spawn` and `playthrough` open it with KeyE."
                )

        task = Task(
            phase="build",
            engine=self.state.engine,
            round_id=round_id,
            inherited=round_id > 0,
            workspace_dir=str(candidate_dir),
            skills=build_station_skills("coding", round_id=round_id, engine=self.state.engine),
            inputs=inputs,
            outputs={
                "index_html": str(candidate_dir / "index.html"),
                "creation_routes": str(candidate_dir / "creation_routes.json"),
            },
            checkpoint_id=ckpt_id,
            notes=notes,
        )
        task_path = rdir / "task_coding.json"
        task.save(task_path)
        self.runner.run(task, task_path, rdir / "coding_logs")

        if not (candidate_dir / "index.html").is_file() or not (candidate_dir / "creation_routes.json").is_file():
            raise RuntimeError(f"Coding Station did not produce index.html and creation_routes.json in {candidate_dir}")
        CreationRoutes.from_dict(read_json(candidate_dir / "creation_routes.json"))

        self.state.mark_completed(
            key,
            input_fp=input_fp,
            artifacts={
                "candidate_dir": str(candidate_dir),
                "index_html": str(candidate_dir / "index.html"),
                "creation_routes": str(candidate_dir / "creation_routes.json"),
                "historical_checkpoints": str(hist_path),
            },
            attempts=1,
            output_fp=verify.game_tree_sha256(candidate_dir),
        )
        return True

    def _run_accept_station(self, round_id: int, *, resume: bool) -> bool:
        key = f"r{round_id}:accept"
        rdir = self.state.round_dir(round_id)
        candidate_dir = self.state.candidate_dir(round_id)
        snap_path = self._prev_world_snapshot_path(round_id)
        prev_world = WorldState.load(snap_path)
        video_art = self.state.stages[f"r{round_id}:video"].artifacts
        coding_art = self.state.stages[f"r{round_id}:coding"].artifacts
        session_dir = Path(video_art["session"])
        vroot = self.state.verify_dir(round_id)
        summary_path = vroot / "summary.json"
        seam_report_path = vroot / "seam" / "seam_report.json"

        def current_input_fp() -> str:
            return fingerprint_inputs(
                {
                    "candidate": {"dir": str(candidate_dir)},
                    "delta": {"file": str(video_art["delta"])},
                    "session_input": {"file": str(session_dir / "input.jsonl")},
                    "world_snap": {"file": str(snap_path)},
                }
            )

        input_fp = current_input_fp()
        if resume and self.state.reconcile_stage(
            key, input_fp, [summary_path, seam_report_path, self.state.accepted_game_dir / "index.html", self.state.world_state_path]
        ):
            return False

        self.state.stages[key].input_fingerprint = input_fp
        frontier = dict(prev_world.frontier or {})
        ckpt_id = str(frontier.get("checkpoint_id") or f"round-{round_id:03d}-start")
        ckpt_spec: dict[str, Any] = {"id": ckpt_id}
        if frontier.get("pose"):
            ckpt_spec["pose"] = frontier["pose"]
        if frontier.get("landmarks"):
            ckpt_spec["objects"] = list(frontier["landmarks"])
        post_cap_raw = video_art.get("post_open_capture")
        if post_cap_raw and Path(post_cap_raw).is_file():
            post_cap = read_json(post_cap_raw)
            if post_cap.get("pose"):
                ckpt_spec["pose"] = post_cap["pose"]
            cap_objs = [
                o.get("instance_id") or o.get("type_id")
                for o in (post_cap.get("visible_objects") or [])
                if o.get("instance_id") or o.get("type_id")
            ]
            if cap_objs:
                ckpt_spec["objects"] = cap_objs
        historical = list(prev_world.checkpoints)
        historical_ids = [c.get("id") for c in historical]
        historical_routes = [
            list(p.outbound["outbound"])
            for p in prev_world.places
            if isinstance(p.outbound, Mapping) and p.outbound.get("outbound")
        ]
        require_interaction = self.policy.gate_round is not None and round_id == self.policy.gate_round
        session_input_hash = sha256_file(session_dir / "input.jsonl")

        def verify_once(attempt_dir: Path, *, allow_reuse: bool) -> dict[str, Any]:
            cand_hash = verify.game_tree_sha256(candidate_dir)
            reused = {"seam": False, "controls": False, "replay": False}

            seam_res = (
                check_receipt_valid(
                    vroot / "seam" / "verification.json",
                    expected_kind="seam",
                    expected_tree_sha256=cand_hash,
                    expected_fields={
                        "checkpoint": ckpt_id,
                        "historical_ids": historical_ids,
                        "require_interaction": require_interaction,
                        "required_interaction_key": self.policy.required_interaction_key,
                    },
                )
                if allow_reuse
                else None
            )
            if seam_res is not None:
                reused["seam"] = True
                active_seam_dir = vroot / "seam"
            else:
                active_seam_dir = attempt_dir / "seam"
                seam_res = _safe_verify(
                    "seam",
                    lambda: verify.seam(
                        candidate_dir,
                        ckpt_spec,
                        historical=historical,
                        historical_routes=historical_routes,
                        out_dir=active_seam_dir,
                        require_interaction=require_interaction,
                        required_interaction_key=self.policy.required_interaction_key,
                    ),
                    active_seam_dir,
                )

            boot_failed = (not seam_res.passed) and any(
                tok in seam_res.summary for tok in ("Browser runtime errors on load", "installSceneProbe", "Timeout", "canvas")
            )
            if boot_failed:
                controls_res = VerificationResult(
                    kind="controls",
                    passed=False,
                    summary="Skipped controls: candidate failed page boot/probe check",
                    issues=[VerificationIssue(code="boot_failed", message=seam_res.summary)],
                )
                controls_res.save(attempt_dir / "controls" / "verification.json")
                replay_res = VerificationResult(
                    kind="replay",
                    passed=False,
                    summary="Skipped replay: candidate failed page boot/probe check",
                    issues=[VerificationIssue(code="boot_failed", message=seam_res.summary)],
                )
                replay_res.save(attempt_dir / "replay" / "verification.json")
                active_replay_dir = attempt_dir / "replay"
            else:
                controls_res = (
                    check_receipt_valid(
                        vroot / "controls" / "verification.json",
                        expected_kind="controls",
                        expected_tree_sha256=cand_hash,
                        expected_fields={"checkpoint": ckpt_id, "mode": "first_person"},
                    )
                    if allow_reuse
                    else None
                )
                if controls_res is not None:
                    reused["controls"] = True
                else:
                    controls_res = _safe_verify(
                        "controls",
                        lambda: verify.controls(candidate_dir, attempt_dir / "controls", checkpoint=ckpt_id),
                        attempt_dir / "controls",
                    )

                replay_res = (
                    check_receipt_valid(
                        vroot / "replay" / "verification.json",
                        expected_kind="replay",
                        expected_tree_sha256=cand_hash,
                        expected_fields={"checkpoint": ckpt_id, "session_input_sha256": session_input_hash},
                    )
                    if allow_reuse
                    else None
                )
                if replay_res is not None:
                    reused["replay"] = True
                    active_replay_dir = vroot / "replay"
                else:
                    active_replay_dir = attempt_dir / "replay"
                    replay_res = _safe_verify(
                        "replay",
                        lambda: verify.replay(candidate_dir, session_dir, active_replay_dir, checkpoint=ckpt_id),
                        active_replay_dir,
                    )

            look_res: VerificationResult | None = None
            if self.config.enable_look_fit and replay_res.passed:
                try:
                    look_res = verify.look_fit(candidate_dir, active_replay_dir, attempt_dir / "look_fit")
                except Exception:  # noqa: BLE001
                    look_res = None

            summary = evaluate_verification(
                replay_res,
                controls_res,
                seam_res,
                require_interaction=require_interaction,
                look_fit_res=look_res,
                reused=reused,
            )
            return {
                "summary": summary,
                "seam_dir": active_seam_dir,
                "replay_dir": active_replay_dir,
            }

        last_summary: dict[str, Any] = {}
        active_seam_dir = vroot / "seam"
        coding_attempts = 1

        for attempt in range(1 + self.policy.max_repairs_per_round):
            attempt_dir = vroot if attempt == 0 else (vroot / f"repair-{attempt}")
            outcome = verify_once(attempt_dir, allow_reuse=True)
            last_summary = outcome["summary"]
            last_summary["attempt"] = attempt + 1
            active_seam_dir = outcome["seam_dir"]
            atomic_write_json(attempt_dir / "summary.json", last_summary)

            if last_summary["passed"]:
                if active_seam_dir != vroot / "seam":
                    canon_seam = vroot / "seam"
                    if canon_seam.exists():
                        shutil.rmtree(canon_seam)
                    shutil.copytree(active_seam_dir, canon_seam)
                    seam_report_path = canon_seam / "seam_report.json"
                if attempt_dir != vroot:
                    atomic_write_json(summary_path, last_summary)
                break

            if attempt < self.policy.max_repairs_per_round:
                coding_attempts += 1
                prev_task = Task.load(rdir / "task_coding.json")
                repair_task = Task(
                    phase="build",
                    engine=prev_task.engine,
                    round_id=round_id,
                    inherited=prev_task.inherited,
                    workspace_dir=str(candidate_dir),
                    skills=prev_task.skills,
                    inputs={**prev_task.inputs, "verify_summary": str(attempt_dir / "summary.json")},
                    outputs=prev_task.outputs,
                    checkpoint_id=prev_task.checkpoint_id,
                    previous_failure=last_summary["failure_summary"],
                    notes=prev_task.notes,
                )
                repair_task_path = rdir / f"task_repair_{attempt + 1}.json"
                repair_task.save(repair_task_path)
                self.runner.run(repair_task, repair_task_path, rdir / f"repair_logs_{attempt + 1}")

        if not last_summary.get("passed"):
            self.state.mark_failed(
                key,
                input_fp=current_input_fp(),
                error=last_summary.get("failure_summary") or "Verification failed after repair budget",
                artifacts={"summary": str((vroot / f"repair-{self.policy.max_repairs_per_round}" if self.policy.max_repairs_per_round else vroot) / "summary.json")},
                attempts=coding_attempts,
            )
            return True

        # Atomic commit to accepted_game + WorldState + dual round_feedback.json
        sync_accepted_game(candidate_dir, self.state.accepted_game_dir)
        commit = workspace.snapshot(self.state.accepted_game_dir, round_id=round_id, message=f"Accept round {round_id:03d}")

        world = WorldState.load(snap_path)
        seam_report = read_json(seam_report_path)
        delta_obj = CreationDelta.from_dict(read_json(video_art["delta"]))
        plan_obj = ExplorationPlan.load(video_art["exploration_plan"])
        budget_used = int(read_json(video_art["budget"]).get("used") or 1)

        feedback = build_round_feedback(
            round_id,
            plan_obj,
            delta_obj,
            last_summary,
            seam_report,
            budget_used=budget_used,
            coding_attempts=coding_attempts,
        )
        feedback_path = rdir / "round_feedback.json"
        atomic_write_json(feedback_path, feedback)

        probe_for_ckpt = next(
            (row for row in seam_report.get("checkpoint_probes") or [] if row.get("checkpoint") == ckpt_id),
            None,
        )
        ckpt_pose = (probe_for_ckpt or {}).get("camera") or seam_report.get("starting_pose")
        ckpt_objects = list((probe_for_ckpt or {}).get("objects") or [])

        world.game_dir = str(self.state.accepted_game_dir)
        world.game_commit = commit
        if round_id not in world.accepted_rounds:
            world.accepted_rounds.append(round_id)
        if not any(c.get("id") == ckpt_id for c in world.checkpoints):
            world.checkpoints.append(
                {
                    "id": ckpt_id,
                    "description": delta_obj.connection or f"Round {round_id} entrance",
                    "pose": ckpt_pose,
                    "objects": ckpt_objects,
                }
            )
        world.places.append(
            PlaceRecord(
                round_id=round_id,
                name=f"round-{round_id:03d}",
                checkpoint_id=ckpt_id,
                description=delta_obj.connection,
                outbound={"outbound": seam_report.get("outbound") or []},
                landmarks=ckpt_objects,
            )
        )
        for addition in delta_obj.visible_additions:
            world.features.append({"round_id": round_id, **dict(addition)})
        world.round_feedback.append(feedback)

        frontier_objs = [
            obj.get("instance_id") or obj.get("type_id")
            for obj in seam_report.get("frontier_objects") or []
            if obj.get("instance_id") or obj.get("type_id")
        ]
        world.frontier = {
            "checkpoint_id": f"round-{round_id + 1:03d}-start",
            "anchor_path": str(seam_report["next_anchor"]),
            "anchor_sha256": str(seam_report.get("next_anchor_sha256") or ""),
            "pose": seam_report.get("frontier"),
            "views": list(seam_report.get("views") or []),
            "landmarks": frontier_objs,
        }
        if seam_report.get("interaction"):
            inter = dict(seam_report["interaction"])
            world.interactions.append(
                {
                    "id": inter.get("id"),
                    "round_id": round_id,
                    "required_key": inter.get("required_key"),
                    "passed": bool(inter.get("passed")),
                    "post_interaction_anchor": inter.get("post_interaction_anchor"),
                    "pixel_diff": inter.get("pixel_diff"),
                }
            )

        self.state.save_world_state(world, snapshot_key=f"r{round_id}")
        self.state.mark_completed(
            key,
            input_fp=current_input_fp(),
            artifacts={
                "accepted_game": str(self.state.accepted_game_dir),
                "commit": commit,
                "world_state": str(self.state.world_state_path),
                "summary": str(summary_path),
                "seam_report": str(seam_report_path),
                "round_feedback": str(feedback_path),
                "next_anchor": str(seam_report["next_anchor"]),
            },
            attempts=coding_attempts,
            output_fp=commit,
        )
        return True

    def _run_deliver(self, *, resume: bool) -> bool:
        last_accept = f"r{self.state.rounds - 1}:accept"
        if self.state.stages[last_accept].status != "completed":
            raise RuntimeError(f"Cannot deliver before {last_accept} completes")

        routes_path = self.state.accepted_game_dir / "creation_routes.json"
        input_fp = fingerprint_inputs(
            {
                "accepted_game": {"dir": str(self.state.accepted_game_dir)},
                "world_state": {"file": str(self.state.world_state_path)},
                "routes": {"file": str(routes_path)},
            }
        )
        delivery_dir = self.state.delivery_dir
        summary_path = delivery_dir / "run_summary.json"
        playthrough_mp4 = delivery_dir / "playthrough" / "playthrough.mp4"
        if resume and self.state.reconcile_stage(
            "deliver", input_fp, [delivery_dir / "game" / "index.html", playthrough_mp4, summary_path]
        ):
            return False

        self.state.stages["deliver"].input_fingerprint = input_fp
        world = WorldState.load(self.state.world_state_path)
        manifest = workspace.deliver(
            self.state.accepted_game_dir,
            delivery_dir,
            extra_metadata={
                "idea": world.idea,
                "style_pack": world.style_pack,
                "accepted_rounds": world.accepted_rounds,
                "game_commit": world.game_commit,
                "interactions": world.interactions,
            },
        )
        play_report = verify.record_playthrough(
            self.state.accepted_game_dir,
            delivery_dir / "playthrough",
            routes_path=routes_path,
        )
        rounds_summary = {
            f"r{r}": {
                "video": self.state.stages[f"r{r}:video"].artifacts,
                "coding": self.state.stages[f"r{r}:coding"].artifacts,
                "accept": self.state.stages[f"r{r}:accept"].artifacts,
            }
            for r in range(self.state.rounds)
        }
        atomic_write_json(
            summary_path,
            {
                "schema_version": "v2v.loop_delivery.v1",
                "idea": world.idea,
                "style_pack": world.style_pack,
                "delivery": manifest,
                "playthrough": play_report,
                "world_state": str(self.state.world_state_path),
                "rounds": rounds_summary,
            },
        )
        self.state.mark_completed(
            "deliver",
            input_fp=input_fp,
            artifacts={
                "delivery_game": manifest["game_dir"],
                "delivery_manifest": str(delivery_dir / "delivery.json"),
                "playthrough_video": str(play_report["video_path"]),
                "run_summary": str(summary_path),
            },
            output_fp=sha256_file(play_report["video_path"]),
        )
        return True
