"""Record actual code/environment at run time, separately from reported protocol."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _command(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.DEVNULL,
                                       timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_provenance(config: dict) -> dict:
    root = Path(__file__).resolve().parents[2]
    packages = {}
    for package in ("torch", "transformers", "vllm", "tokenizers", "datasets"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    # Hash source/configs, including untracked review changes; HEAD alone is
    # insufficient when a working tree is dirty. Do not collect env vars/tokens.
    files = [root / "README.md", root / "pyproject.toml"]
    for directory in ("quantlab", "scripts", "configs"):
        files.extend(p for p in (root / directory).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".yaml", ".yml"))
    files.extend(root.glob("requirements*.txt"))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(files) if p.is_file()}
    source_digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    torch = sys.modules.get("torch")
    is_own_repo = _command(["git", "rev-parse", "--show-toplevel"], root) == str(root)
    return {
        "git_commit": _command(["git", "rev-parse", "HEAD"], root) if is_own_repo else None,
        "git_status": _command(["git", "status", "--porcelain"], root) if is_own_repo else None,
        "source_sha256": source_digest,
        "source_files_sha256": hashes,
        "python": sys.version,
        "os": platform.platform(),
        "cpu": platform.processor(),
        "packages": packages,
        "torch_cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "gpu": _command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                         "--format=csv,noheader"], root),
        "checkpoint_inputs": [{"actor_id": a["actor_id"], "model_id": a["model_id"],
                               "revision": a.get("backend_kwargs", {}).get("revision"),
                               "tokenizer": a.get("backend_kwargs", {}).get("tokenizer", a["model_id"]),
                               "tokenizer_revision": a.get("backend_kwargs", {}).get(
                                   "tokenizer_revision", a.get("backend_kwargs", {}).get("revision")),
                               "quantization": a.get("quantization"),
                               "quantization_config": a.get("quantization_config", {})}
                              for a in config.get("actors", [])],
        "checkpoint_revision_note": "null means unpinned; no historical revision is inferred",
        "seed_note": "See config.json for evaluation/sampling/engine seeds. "
                     "These do not establish any historical quantization-run seed.",
    }
