"""Task-owned startup entrances, independent of imported GameGym sessions."""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlencode


def read(task):
    path = task.package_dir / 'checkpoints.json'
    return json.loads(path.read_text()) if path.exists() else {'checkpoints': [], 'recordings': {}}


def save(task, value):
    from .development_inputs import _write, recordings
    entries = value.get('checkpoints', [])
    associations = value.get('recordings', {})
    if not isinstance(entries, list) or not isinstance(associations, dict):
        raise ValueError('Expected a checkpoint list and recording association object')
    if any(not isinstance(e, dict) for e in entries):
        raise ValueError('Each checkpoint must be an object')
    ids = set()
    for entry in entries:
        key = entry.get('id', '')
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', key) or key in ids:
            raise ValueError('Checkpoint IDs must be unique letters, numbers, hyphens or underscores')
        if not isinstance(entry.get('description'), str) or not entry['description'].strip():
            raise ValueError('Each checkpoint needs an initial-state description')
        ids.add(key)
    available = recordings(task)
    if any(sid not in available or not isinstance(key, str) or key not in ids for sid, key in associations.items()):
        raise ValueError('Checkpoint associations must name existing recordings and checkpoints')
    value = {'checkpoints': [{'id': e['id'], 'description': e['description']} for e in entries],
             'recordings': associations}
    _write(task.package_dir / 'checkpoints.json', value)
    return value


def for_recording(task, recording_id):
    value = read(task)
    key = value['recordings'].get(recording_id)
    return next((e for e in value['checkpoints'] if e['id'] == key), None)


def for_session(task, session):
    if not read(task)['recordings']:
        return None
    from .development_inputs import recordings
    item = next((r for r in recordings(task).values() if r.session_dir.resolve() == Path(session).resolve()), None)
    return for_recording(task, item.session_id) if item else None


def launch_url(url, checkpoint):
    return url + ('&' if '?' in url else '?') + urlencode({'checkpoint': checkpoint['id']}) if checkpoint else url


def select_godot_scene(project: Path, checkpoint):
    """Change only the disposable export project; scene layout belongs to the agent."""
    mapping = json.loads((project / 'checkpoint_scenes.json').read_text())
    scene = mapping.get(checkpoint['id'])
    if not isinstance(scene, str) or not scene.startswith('res://'):
        raise ValueError('checkpoint_scenes.json must map the checkpoint ID to a res:// scene path')
    relative = scene.removeprefix('res://')
    target = (project / relative).resolve()
    if not target.is_relative_to(project.resolve()) or not target.is_file():
        raise ValueError('Checkpoint scene must exist inside the candidate project')
    path = project / 'project.godot'
    text = path.read_text()
    setting = 'run/main_scene=' + json.dumps(scene)
    if re.search(r'^run/main_scene=.*$', text, re.M):
        text = re.sub(r'^run/main_scene=.*$', lambda _: setting, text, flags=re.M)
    elif '[application]' in text:
        text = text.replace('[application]', '[application]\n' + setting, 1)
    else:
        text += '\n[application]\n' + setting + '\n'
    path.write_text(text)


INSTRUCTIONS = '''If checkpoints.json is supplied, implement its named startup entrances.
For web games, read the checkpoint URL query parameter during normal startup (for example ?checkpoint=chapter1-start). Without it, use your normal startup. No global hook or readiness flag is required.
For Godot, implement entrance scenes and provide checkpoint_scenes.json in the project root mapping each checkpoint ID to your chosen res:// scene path. Evaluation selects that main scene in a disposable export.
Initialize the playable state described for the entrance; the internal architecture is your choice. Recording associations identify the entrance from which each input trace begins.
Complete recording directories include original videos, input.jsonl and session_metadata.json plus any other supplied artifacts. Canonical input time_ns values are nanoseconds relative to the recording origin; preserve their timing and consult the session metadata for duration. No trace-replay tool is bound by this instruction; use only tools actually available to you.
'''


def instructions_for(engine: str = 'webgame') -> str:
    """Checkpoint startup instructions scoped to the active engine."""
    if engine.casefold() == 'godot':
        return INSTRUCTIONS
    return '\n'.join(
        line for line in INSTRUCTIONS.splitlines() if not line.startswith('For Godot,')
    ) + '\n'
