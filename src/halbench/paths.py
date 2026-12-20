"""Where HALBench's files live.

Every module resolves repository files through this one place instead of
`Path(__file__).parent`. The released data, reference tables and prompts sit
at the repository root (next to `pyproject.toml`), not inside the package, so
the root has to be found:

1. `HALBENCH_ROOT`, if set (absolute path to a HALBench checkout);
2. otherwise the checkout this package was imported from
   (`src/halbench/paths.py` -> two levels up), which is what an editable
   `uv sync` install gives;
3. otherwise the current working directory or its closest parent that is a
   checkout (a non-editable install run from inside a checkout), falling back
   to the current working directory itself.

A relative path given on a command line (e.g. `--panel data/halbench_panel.jsonl`)
is resolved against `REPO_ROOT`, not against the caller's working directory,
exactly as the scripts did when they lived at the repository root.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent


def _is_repo_root(p: Path) -> bool:
    return (p / "pyproject.toml").is_file() and (p / "refs").is_dir()


def _find_repo_root() -> Path:
    env = os.environ.get("HALBENCH_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    src_checkout = PACKAGE_DIR.parent.parent
    if _is_repo_root(src_checkout):
        return src_checkout
    cwd = Path.cwd().resolve()
    for p in (cwd, *cwd.parents):
        if _is_repo_root(p):
            return p
    return cwd


REPO_ROOT = _find_repo_root()
DATA_DIR = REPO_ROOT / "data"
REFS_DIR = REPO_ROOT / "refs"
REPRODUCTION_DIR = REPO_ROOT / "reproduction"
OUTPUTS_DIR = REPO_ROOT / "outputs"
SCRIPTS_DIR = REPO_ROOT / "scripts"
# HAL response cache (gitignored). Only used when HALBENCH_FORCE_LIVE != 1.
CACHE_DIR = Path(os.environ.get("HALBENCH_CACHE_DIR", str(DATA_DIR / "cache")))
# Support files and runtime directories of the pi / Claude Code / Codex arms.
PI_SANDBOX_DIR = Path(os.environ.get("HALBENCH_PI_SANDBOX",
                                     str(REPO_ROOT / "pi_sandbox")))

# The released files.
EVAL_SET = DATA_DIR / "halbench_263.jsonl"
PANEL = DATA_DIR / "halbench_panel.jsonl"
STRUCTURAL_PANEL = DATA_DIR / "halbench_structural.jsonl"
MANIFEST = DATA_DIR / "halbench_manifest.json"
CANDIDATE_POOL = DATA_DIR / "halbench_candidates_sample.jsonl"


def repo_path(p: str | Path) -> Path:
    """`p` unchanged if absolute, else `REPO_ROOT / p`."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p
