"""Visual-first creation stages backed by the native Recreate-AAA workflow."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from math import ceil
import os
from pathlib import Path
import shutil
import sys

from recreate import building, project
from . import agent, contracts
from .models import explore, generate_initial_image, matrix_preflight, read_json, sha256, write_json
from .play import verify_native

MOVEMENT = {
    "idle": (0, 0, 0, 0), "forward": (1, 0, 0, 0), "back": (0, 1, 0, 0),
    "left": (0, 0, 1, 0), "right": (0, 0, 0, 1),
    "forward_left": (1, 0, 1, 0), "forward_right": (1, 0, 0, 1),
}
STAGES = ("init", "explore", "imagine", "analyze", "build", "verify", "deliver")
GENERATED = (
    "/.runtime/", "/node_modules/", "/reference_screenshots/", "/verification/",
    "/candidate_screenshots/", "/.agents/", "/tools/", "/builder_checks.json",
    "/GAMEPLAY.md", "/game_design.json", "/EVIDENCE.md", "/checkpoints.json",
    "/motion_track.json", "/space_track.json", "/audio_track.json", "/feel_track.json",
)


def matrix_actions(segments, latent_frames, retry=0):
    count = 4 * (latent_frames - 1) + 1
    if not 1 <= len(segments) <= 6 or any(type(item["weight"]) is not int or not 1 <= item["weight"] <= 8
                                          for item in segments):
        raise ValueError("Use one to six exploration segments with weights from one to eight")
    weight = sum(item["weight"] for item in segments)
    consumed = 0
    keyboard, mouse = [], []
    yaw_map = {"still": 0, "gentle_left": -0.04, "left": -0.1, "gentle_right": 0.04, "right": 0.1}
    pitch_map = {"still": 0, "gentle_down": -0.04, "down": -0.1, "gentle_up": 0.04, "up": 0.1}
    for item in segments:
        end = round(count * (consumed + item["weight"]) / weight)
        n = end - len(keyboard)
        keyboard += [list(MOVEMENT[item["movement"]]) for _ in range(n)]
        yaw = yaw_map[item["yaw"]]
        pitch = pitch_map[item["pitch"]]
        mouse += [[pitch * (1 - retry * 0.2), yaw * (1 - retry * 0.2)] for _ in range(n)]
        consumed += item["weight"]
    if not any(row[0] or row[1] or row[2] or row[3] for row in keyboard):
        raise ValueError("Exploration must include translation so it can discover a new area")
    return {"keyboard": keyboard, "mouse": mouse}


def commit_game(game, round_id):
    if not (game / ".git").is_dir():
        agent.git(game, "init", "-q")
    exclude = game / ".git" / "info" / "exclude"
    existing = set(exclude.read_text(encoding="utf-8").splitlines()) if exclude.is_file() else set()
    missing = [pattern for pattern in GENERATED if pattern not in existing]
    if missing:
        with exclude.open("a", encoding="utf-8") as stream:
            stream.write("\n" + "\n".join(missing) + "\n")
    agent.git(game, "add", "--all")
    changed = agent.git(game, "diff", "--cached", "--name-only").splitlines()
    if not any(path.endswith((".html", ".js", ".mjs", ".css")) and not path.startswith("lib/render-kit/")
               for path in changed):
        try:
            subject = agent.git(game, "log", "-1", "--pretty=%s")
            head = agent.git(game, "rev-parse", "HEAD")
        except Exception:
            subject = ""
            head = ""
        if subject == f"Accept creation round {round_id}" and head:
            return head
        raise ValueError("Candidate has no new playable source changes")
    agent.git(game, "-c", "user.name=Recreate Creation", "-c", "user.email=creation@localhost",
              "commit", "-qm", f"Accept creation round {round_id}")
    return agent.git(game, "rev-parse", "HEAD")


def build_context(world, checkpoint):
    return f"""
## Creation round

This target was generated for an original game. Use the frozen `game_design.json` `creation_delta` and
`lib/render-kit/spatial.js`. Current checkpoint: {json.dumps(checkpoint, ensure_ascii=False)}.
Accepted world so far: {json.dumps(world["world_state"], ensure_ascii=False)}.

- **Normal play vs checkpoints**: Preserve the playable spawn and standard WASD + pointer-lock mouse look
  at the normal URL. Implement `?checkpoint=<id>` for every checkpoint in `public-inputs` to restore exact
  position and heading for replay/inspection.
- **Probes**: Install `installSceneProbe` and `installTopDownProbe` on the Three.js scene/camera, and tag
  distinctive landmarks with `tagObject`.
- **`creation_routes.json` contract** (placed at game root):
  - `outbound` and `return_path`: arrays of 1–20 steps `{{"keys":["KeyW"],"ms":500,"dx":0,"dy":0}}`.
  - Allowed keys: `KeyW`, `KeyA`, `KeyS`, `KeyD`, `Space`, `ShiftLeft`, `KeyE`, `KeyF`.
  - `ms`: integer 20–2500; `dx`/`dy`: integer mouse pixel deltas in `-2000..2000`.
  - `outbound` starts at the current checkpoint, moves at least 1 m through the new area, and ends facing
    unexplored space with at least one `tagObject`-tagged landmark clearly visible as the seam for next round.
  - `return_path` walks back within 2.0 m of the outbound start under normal collision.
  - On extension rounds (`round > 0`), keep the continuous path from normal `spawn` through prior areas
    unobstructed (or provide an optional `from_spawn` array of up to 60 steps).
- **What NOT to do**: Do NOT implement gamepad/analog-stick input, WebAudio soundtracks, `update_progress` /
  `builder_checks.json`, or zip archives, and do NOT re-read `../prompt.md`.
"""


class Creation:
    def __init__(self, args, root):
        self.args = args
        self.root = root
        self.state_path = root / "state.json"
        self.world_path = root / "world_design.json"
        self.state = read_json(self.state_path) if self.state_path.is_file() else {
            "game": None, "accepted": [], "stage": "new", "provider": "fixture" if args.fixture_video else "matrix-game",
        }
        self.world = read_json(self.world_path) if self.world_path.is_file() else None
        if self.world and len(self.world["accepted_rounds"]) > len(self.state["accepted"]):
            previous = self.world["accepted_rounds"][-1]
            self.state.update(accepted=self.world["accepted_rounds"].copy(), game=previous["candidate"])

    @property
    def round_id(self):
        return len(self.state["accepted"])

    @property
    def folder(self):
        return self.root / f"round_{self.round_id:03d}"

    def mark(self, stage, **fields):
        if stage in {"accepted", "complete"}:
            self.state.pop("error", None)
            self.state.pop("failed_stage", None)
        self.state.update(stage=stage, round=self.round_id, **fields)
        write_json(self.state_path, self.state)
        print(f"[{stage}] round {self.round_id}", flush=True)

    def init(self):
        if self.world:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self.mark("intent")
        self.world = agent.initialize_design(self.args, self.root)
        self.world.update(checkpoints=[], world_state={"places": [], "features": []})
        write_json(self.world_path, self.world)
        self.mark("initialized")

    def explore(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        file = self.folder / "observation.json"
        if file.is_file():
            return
        self.mark("explore")
        anchor = self.folder / "anchor.png"
        if self.round_id:
            previous = self.root / f"round_{self.round_id - 1:03d}"
            feedback = read_json(previous / "validation.json")
            shutil.copyfile(previous / feedback["observation"], anchor)
            for name in feedback["views"]:
                shutil.copyfile(previous / name, self.folder / name)
            if sha256(anchor) != feedback["observation_sha256"]:
                raise ValueError("The next conditioning image differs from the verified game screenshot")
            plan = agent.plan_exploration(self.args, self.world, feedback, anchor, self.folder)
            observation = {"source": "game_render", "pose": feedback["frontier"],
                           "objects": feedback["frontier_objects"],
                           "game_commit": self.state["accepted"][-1]["game_commit"], "exploration": plan}
        else:
            if self.args.fixture_video:
                import imageio_ffmpeg
                from .models import run_logged
                run_logged([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
                            "-i", self.args.fixture_video[0], "-vf", "scale=640:352", "-frames:v", "1", str(anchor)],
                           self.folder / "image_fixture.log")
            else:
                generate_initial_image(self.world["intent"]["image_prompt"], self.folder, self.args.image_model,
                                       self.args.image_base_url)
            observation = {"source": "fixture_image" if self.args.fixture_video else "generated_image",
                           "exploration": self.world["intent"]["opening"]}
        write_json(file, {**observation, "anchor_sha256": sha256(anchor)})
        self.mark("observed")

    def imagine(self):
        self.explore()
        file = self.folder / "target.json"
        if file.is_file():
            return
        if not self.args.fixture_video:
            matrix_preflight(self.args)
        previous = sorted(self.folder.glob("attempt_[0-9][0-9]"))
        attempt = len(previous)
        if attempt > self.args.video_retries:
            raise RuntimeError("Exploration retry budget spent")
        self.mark("imagine")
        observation = read_json(self.folder / "observation.json")
        directory = self.folder / f"attempt_{attempt:02d}"
        directory.mkdir()
        actions = directory / "actions.json"
        write_json(actions, matrix_actions(observation["exploration"]["segments"], self.args.latent_frames, attempt))
        video = directory / "exploration.mp4"
        if self.args.fixture_video:
            shutil.copyfile(self.args.fixture_video[min(self.round_id, len(self.args.fixture_video) - 1)], video)
        else:
            generated = explore(self.args, self.folder / "anchor.png", actions, directory,
                                self.args.seed + self.round_id * 3 + attempt)
            shutil.copyfile(generated, video)
        name = f"creation-{hashlib.sha256(str(self.root).encode()).hexdigest()[:12]}-r{self.round_id:03d}-a{attempt}"
        write_json(file, {"name": name, "attempt": directory.name, "video": str(video), "actions": str(actions)})
        self.mark("imagined")

    def analyze(self):
        if (self.folder / "native.json").is_file():
            return True
        self.imagine()
        self.mark("analyze")
        target = read_json(self.folder / "target.json")
        observation = read_json(self.folder / "observation.json")
        directory = self.folder / target["attempt"]
        native = contracts.prepare_round(target["name"], Path(target["video"]), Path(target["actions"]),
                                         observation, self.world, self.round_id, directory,
                                         fixture=bool(self.args.fixture_video))
        proposal = agent.analyze(self.args, self.world, self.folder / "anchor.png", observation,
                                 native, directory, self.round_id)
        if not proposal["usable"]:
            (self.folder / "target.json").unlink()
            self.mark("target_rejected", native_task=native["name"], error=proposal["reason"])
            return False
        contract = contracts.handoff_round(native, proposal, self.world)
        write_json(self.folder / "game_design.json", contract)
        write_json(self.folder / "native.json", {key: native[key] for key in
                   ("name", "meta", "recording_id", "checkpoint")} | {"sheet": str(native["sheet"])})
        shutil.copyfile(target["video"], self.folder / "exploration.mp4")
        self.mark("analyzed", native_task=native["name"], error=None)
        return True

    def build(self, *, repair=False, prepare_only=False):
        while not self.analyze():
            pass
        failure = self.state.get("error", "") if repair else ""
        self.mark("build")
        native = read_json(self.folder / "native.json")
        native["sheet"] = Path(native["sheet"])
        file = self.folder / "workspace.json"
        if file.is_file():
            data = read_json(file)
            prepared = {key: Path(value) for key, value in data.items()}
        else:
            base = Path(self.state["game"]) if self.state["game"] else None
            prepared = building.prepare(native["name"], [*building.CORE_FEATURES, "render_kit"], base_candidate=base,
                                        creation_context=build_context(self.world, native["checkpoint"]))
            write_json(file, {key: str(prepared[key]) for key in ("run", "candidate", "prompt")})
        if prepare_only:
            self.mark("workspace_ready", native_task=native["name"], workspace=str(prepared["candidate"]))
            print(project.folder(native["name"]) / building.INSTRUCTIONS)
            return
        agent.build(self.args, prepared, self.folder, native, failure=failure, round_id=self.round_id)
        self.mark("built", native_task=native["name"], workspace=str(prepared["candidate"]))

    def verify(self):
        if not (self.folder / "workspace.json").is_file():
            raise ValueError("Prepare and build the native candidate before verification")
        self.mark("verify")
        native = read_json(self.folder / "native.json")
        prepared = {key: Path(value) for key, value in read_json(self.folder / "workspace.json").items()}
        historical_routes = [
            place["outbound"] for place in self.world["world_state"].get("places", []) if place.get("outbound")
        ]
        feedback = verify_native(prepared, native, self.folder, self.world["checkpoints"], historical_routes)
        game = prepared["candidate"]
        commit = commit_game(game, self.round_id)
        feedback.update(game_commit=commit, native_task=native["name"], native_run=str(prepared["run"]))
        write_json(self.folder / "validation.json", feedback)
        self.world["checkpoints"].append(native["checkpoint"])
        additions = read_json(self.folder / "game_design.json")["creation_delta"]
        self.world["world_state"]["features"].extend(additions["visible_additions"])
        self.world["world_state"]["places"].append({
            "round": self.round_id, "connection": additions["connection"],
            "start": feedback["starting_pose"], "frontier": feedback["frontier"],
            "outbound": feedback["outbound"],
        })
        accepted = {"round": self.round_id, "game_commit": commit, "native_task": native["name"],
                    "candidate": str(game), "scorecard": feedback["scorecard"]}
        data = project.load(native["name"])
        data["creation"]["verification"] = str(self.folder / "validation.json")
        project.save(native["name"], data)
        self.world["accepted_rounds"].append(accepted)
        write_json(self.world_path, self.world)
        self.state["accepted"].append(accepted)
        self.mark("accepted", game=str(game), error=None)

    def deliver(self):
        if not self.state["accepted"]:
            raise ValueError("Verify a native candidate before delivery")
        from recreate import deliver
        native_name = self.state["accepted"][-1]["native_task"]
        if deliver.main([native_name]):
            raise RuntimeError(f"Native delivery rejected {native_name}")
        self.mark("complete", delivery=str(project.folder(native_name) / "delivery"))

    def run(self):
        self.init()
        while self.round_id < self.args.rounds:
            if (self.state["stage"] in {"failed", "repair"} and (self.folder / "workspace.json").is_file()
                    and self.state.get("failed_stage") in {"verify", "repair", None}):
                self.build(repair=bool(self.state.get("error")))
            elif not (self.folder / "workspace.json").is_file() or self.state["stage"] not in {"built", "verify"}:
                self.build()
            try:
                self.verify()
            except Exception as error:
                self.mark("repair", error=str(error))
                self.build(repair=True)
                self.verify()
        self.deliver()


def main(argv):
    commands = (*STAGES, "run", "status")
    action, argv = (argv[0], argv[1:]) if argv and argv[0] in commands else ("run", argv)
    parser = argparse.ArgumentParser(prog=f"python -m recreate create {action}", description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--idea")
    source.add_argument("--idea-file", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    if action == "build":
        parser.add_argument("--prepare-only", action="store_true", help="Prepare native workspace for your own builder")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--fixture-video", action="append", help="Local test-only video, optionally repeat for each round")
    parser.add_argument("--image-model", default="gpt-image-1.5")
    parser.add_argument("--image-base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--codex", default=os.getenv("CODEX_CLI", "codex"))
    parser.add_argument("--codex-model", default=os.getenv("CODEX_MODEL"))
    parser.add_argument("--agent-timeout", type=int, default=1200)
    parser.add_argument("--matrix-dir", default=os.getenv("MATRIX_GAME_DIR"))
    parser.add_argument("--matrix-checkpoint", default=os.getenv("MATRIX_GAME_CHECKPOINT"))
    parser.add_argument("--matrix-vae-dir", default=os.getenv("MATRIX_GAME_VAE_DIR"))
    parser.add_argument("--matrix-python", default=os.getenv("MATRIX_GAME_PYTHON", "python"))
    parser.add_argument("--matrix-ssh", default=os.getenv("MATRIX_GAME_SSH"))
    parser.add_argument("--latent-frames", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--video-retries", type=int)
    args = parser.parse_args(argv)
    if args.idea_file:
        args.idea = args.idea_file.read_text(encoding="utf-8")
    if action != "run" and not args.run_dir:
        parser.error("Specify --run-dir for an individual stage")
    root = (args.run_dir or project.WORK / "creation" /
            datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")).resolve()
    settings = root / "settings.json"
    saved = read_json(settings) if settings.is_file() else {}
    for field, default in (("latent_frames", 15), ("seed", 42), ("video_retries", 2)):
        if getattr(args, field) is None:
            setattr(args, field, saved.get(field, default))
    if args.latent_frames < 3 or args.latent_frames % 3 or not 0 <= args.seed <= 2**32 - 10:
        parser.error("Use a positive multiple of three latent frames and a 32-bit seed")
    if args.video_retries < 0:
        parser.error("--video-retries must be zero or positive")
    if saved:
        if action == "run" and not args.resume:
            parser.error("Use --resume for an existing run")
        args.idea = saved["idea"]
        args.fixture_video = saved["fixture_video"]
        args.rounds = args.rounds or saved["rounds"]
    else:
        if action not in {"run", "init"} or not args.idea or not args.idea.strip():
            parser.error("Start a creation with --idea or --idea-file")
        args.rounds = args.rounds or 3
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if not saved:
        args.fixture_video = [str(Path(path).resolve(strict=True)) for path in args.fixture_video or []]
        root.mkdir(parents=True, exist_ok=True)
        write_json(settings, {name: getattr(args, name) for name in
                              ("idea", "rounds", "fixture_video", "latent_frames", "seed", "video_retries")})
    creation = Creation(args, root)
    if action == "status":
        project.emit(creation.state)
        return 0
    try:
        outcome = creation.build(prepare_only=args.prepare_only) if action == "build" else getattr(creation, action)()
        if outcome is False:
            return 1
    except (Exception, SystemExit) as error:
        creation.mark("failed", failed_stage=creation.state["stage"], error=str(error))
        print(f"Creation failed: {error}", file=sys.stderr)
        return 1
    return 0
