"""Process and service adapters for the creation workflow."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageOps


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run_logged(command, log, *, cwd=None, text_input=None, timeout=1800):
    with log.open("ab") as output:
        process = subprocess.run(
            command, cwd=cwd, input=text_input, text=True,
            stdin=subprocess.DEVNULL if text_input is None else None,
            stdout=output, stderr=subprocess.STDOUT, timeout=timeout,
        )
    if process.returncode:
        raise RuntimeError(f"{command[0]} exited {process.returncode}. See {log}")


def generate_initial_image(prompt, round_dir, model, base_url):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY for cold-start image generation")
    settings = {
        "model": model, "prompt": prompt, "size": "1536x1024",
        "quality": "medium", "n": 1,
    }
    request = Request(
        f"{base_url.rstrip('/')}/images/generations", data=json.dumps(settings).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    write_json(round_dir / "image_request.json", settings)
    try:
        with urlopen(request, timeout=300) as response:
            request_id = response.headers.get("x-request-id")
            payload = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Image inference failed with HTTP {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach the image generation endpoint: {exc.reason}") from exc
    raw = base64.b64decode(payload["data"][0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        image.convert("RGB").save(round_dir / "imagined.png")
        ImageOps.fit(image.convert("RGB"), (640, 352)).save(round_dir / "anchor.png")
    write_json(round_dir / "image_result.json", {
        "model": model, "request_id": request_id, "anchor_sha256": sha256(round_dir / "anchor.png"),
    })


def matrix_preflight(args):
    for tool in ("git", args.codex):
        if not shutil.which(tool):
            raise ValueError(f"Required executable not found: {tool}")
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY for cold-start image generation")
    if not all((args.matrix_dir, args.matrix_checkpoint, args.matrix_vae_dir)):
        raise ValueError("Set MATRIX_GAME_DIR, MATRIX_GAME_CHECKPOINT, and MATRIX_GAME_VAE_DIR or their CLI flags")
    paths = (args.matrix_dir, args.matrix_checkpoint, args.matrix_vae_dir)
    if args.matrix_ssh:
        if not re.fullmatch(r"[\w.][\w.@-]*", args.matrix_ssh):
            raise ValueError("Matrix SSH target must be a host alias or user@host")
        if any(not path.startswith("/") for path in paths):
            raise ValueError("Remote Matrix-Game paths must be absolute")
    else:
        args.matrix_dir, args.matrix_checkpoint, args.matrix_vae_dir = map(
            lambda path: str(Path(path).expanduser().resolve()), paths
        )
    checks = shlex.join([
        args.matrix_python, "-c",
        "from pathlib import Path; import sys, torch; "
        "root, ckpt, vae = map(Path, sys.argv[1:]); "
        "assert (root / 'inference.py').is_file(), 'Matrix-Game inference.py missing'; "
        "assert ckpt.is_file(), 'Universal checkpoint missing'; "
        "assert (vae / 'Wan2.1_VAE.pth').is_file(), 'Wan VAE missing'; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'",
        args.matrix_dir, args.matrix_checkpoint, args.matrix_vae_dir,
    ])
    result = subprocess.run(
        _ssh(args.matrix_ssh, checks) if args.matrix_ssh else shlex.split(checks),
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
    )
    if result.returncode:
        raise RuntimeError(f"Matrix-Game preflight failed: {result.stderr.strip() or result.stdout.strip()}")


def _ssh(host, command):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command]


def _video_name(path):
    name = read_json(path)["video"]
    if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+\.mp4", name):
        raise ValueError("Expected a relative MP4 filename in the Matrix-Game result")
    return name


def explore(args, anchor, actions, attempt_dir, seed):
    driver = Path(__file__).with_name("matrix_entry.py")
    log = attempt_dir / "matrix.log"
    local_results = attempt_dir / "matrix"
    local_results.mkdir()
    options = [
        "--upstream", args.matrix_dir, "--checkpoint", args.matrix_checkpoint,
        "--vae-dir", args.matrix_vae_dir, "--latent-frames", str(args.latent_frames), "--seed", str(seed),
    ]
    write_json(attempt_dir / "inference.json", {
        "model": "Matrix-Game 2.0 Universal", "seed": seed, "latent_frames": args.latent_frames,
        "anchor_sha256": sha256(anchor), "actions_sha256": sha256(actions),
    })
    if args.matrix_ssh:
        host = args.matrix_ssh
        remote = subprocess.check_output(
            _ssh(host, "mktemp -d /tmp/recreate-creation.XXXXXXXX"), text=True, timeout=30,
        ).strip()
        if not re.fullmatch(r"/tmp/recreate-creation\.[A-Za-z0-9]+", remote):
            raise RuntimeError("Matrix host returned an invalid working directory")
        scp = ["scp", "-q", "-o", "BatchMode=yes"]
        try:
            run_logged([*scp, str(driver), str(anchor), str(actions), f"{host}:{remote}/"], log, timeout=120)
            command = [
                args.matrix_python, f"{remote}/matrix_entry.py", *options,
                "--anchor", f"{remote}/{anchor.name}", "--actions", f"{remote}/{actions.name}",
                "--output", f"{remote}/output",
            ]
            run_logged(_ssh(host, shlex.join(command)), log)
            run_logged([*scp, f"{host}:{remote}/output/result.json", str(local_results)], log, timeout=120)
            name = _video_name(local_results / "result.json")
            run_logged([*scp, f"{host}:{remote}/output/{name}", str(local_results)], log, timeout=120)
        finally:
            try:
                run_logged(_ssh(host, f"rm -r -- {shlex.quote(remote)}"), log, timeout=30)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                with log.open("a", encoding="utf-8") as output:
                    print(f"Remote temporary directory cleanup failed: {exc}", file=output)
    else:
        run_logged([
            args.matrix_python, str(driver), *options, "--anchor", str(anchor),
            "--actions", str(actions), "--output", str(local_results),
        ], log)
    video = local_results / _video_name(local_results / "result.json")
    if not video.is_file() or not video.stat().st_size:
        raise RuntimeError(f"Matrix-Game did not write {video}")
    return video
