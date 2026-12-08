"""Architecture invariant tests: zero legacy imports, zero prompt slicing, valid skill/AgentMD links."""

import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_v2v_has_zero_legacy_imports_or_prompt_slicing():
    for py in (ROOT / "v2v").rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "bench_builder" not in text, f"Legacy bench_builder import in {py}"
        assert "import recreate" not in text and "from recreate" not in text, f"Legacy recreate import in {py}"
        assert "without_section" not in text and "BUILDER_DISCIPLINE" not in text, f"Prompt slicing in {py}"


def test_agents_md_and_skills_index_links_are_valid():
    agents = ROOT / "AGENTS.md"
    assert agents.is_file()
    agents_text = agents.read_text(encoding="utf-8")
    assert len(agents_text.splitlines()) <= 80
    assert "skills/INDEX.md" in agents_text

    skills_root = ROOT / ("skills_new" if (ROOT / "skills_new").is_dir() else "skills")
    index = skills_root / "INDEX.md"
    assert index.is_file()
    links = re.findall(r"\[[^\]]+\]\(([^)#]+\.(?:md))\)", index.read_text(encoding="utf-8"))
    assert len(links) >= 9
    for rel in links:
        assert (skills_root / rel).is_file(), f"Broken skill link in INDEX.md: {rel}"


def test_bin_v2v_is_executable():
    assert os.access(ROOT / "bin" / "v2v", os.X_OK)
