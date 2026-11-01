"""Freeze manifest: hashes of code, tests, config, protocol, data, split and environment.

No scientific metric exists at freeze time. Verification rejects mutated, missing or extra
relevant files, a changed config/environment, and an already existing output directory.
"""
import datetime
import glob
import hashlib
import json
import os
import platform
import sys

from .config import config_hash, scientific_config, technical_smoke_config

CODE_DIRS = ("mts", "tests")
PROTOCOL_GLOBS = ("PROTOCOL.txt", "docs/protocol*.txt", "docs/final_pro_amendment.txt", "docs/implementation_handoff.txt")


class FreezeError(RuntimeError):
    pass


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def relevant_files(project_root):
    files = []
    for d in CODE_DIRS:
        base = os.path.join(project_root, d)
        for root, dirs, names in os.walk(base):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for n in names:
                if n.endswith(".pyc") or n == ".DS_Store":
                    continue
                files.append(os.path.relpath(os.path.join(root, n), project_root))
    for pattern in PROTOCOL_GLOBS:
        files += [os.path.relpath(p, project_root) for p in glob.glob(os.path.join(project_root, pattern))]
    return sorted(set(files))


def environment_record():
    import matplotlib
    import numpy
    import torch
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def _config_for_mode(mode):
    if mode == "scientific":
        return scientific_config()
    if mode == "technical_smoke":
        return technical_smoke_config()
    raise FreezeError(f"unknown mode {mode}")


def create_freeze(project_root, mode, manifest_path, output_dir, data_provider=None):
    project_root = os.path.abspath(project_root)
    if os.path.exists(manifest_path):
        raise FreezeError(f"refusing to overwrite existing freeze manifest {manifest_path}")
    if os.path.exists(output_dir):
        raise FreezeError(f"output directory already exists: {output_dir}")
    cfg = _config_for_mode(mode)
    if data_provider is None:
        from .data import DataProvider
        data_provider = DataProvider(cfg)
    files = {rel: _sha256(os.path.join(project_root, rel)) for rel in relevant_files(project_root)}
    manifest = {
        "freeze_version": 1,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": mode,
        "project_root": project_root,
        "config": cfg,
        "config_sha256": config_hash(cfg),
        "files": files,
        "data_file_sha256": data_provider.file_hashes,
        "split_sha256": data_provider.split_hashes,
        "split_counts": {k: int(len(v)) for k, v in data_provider.split.items()},
        "role_counts": {k: int(len(v)) for k, v in data_provider.role_ids.items()},
        "environment": environment_record(),
        "output_dir": os.path.abspath(output_dir),
        "contains_scientific_metrics": False,
    }
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def verify_freeze(manifest_path, project_root=None, check_environment=True):
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    root = os.path.abspath(project_root or manifest["project_root"])
    expected = manifest["files"]
    current = relevant_files(root)
    problems = []
    for rel in sorted(set(expected) - set(current)):
        problems.append(f"missing: {rel}")
    for rel in sorted(set(current) - set(expected)):
        problems.append(f"extra: {rel}")
    for rel in sorted(set(expected) & set(current)):
        if _sha256(os.path.join(root, rel)) != expected[rel]:
            problems.append(f"mutated: {rel}")
    cfg = _config_for_mode(manifest["mode"])
    if cfg != manifest["config"] or config_hash(cfg) != manifest["config_sha256"]:
        problems.append("config differs from frozen config")
    if check_environment:
        env = environment_record()
        for k in ("python", "torch", "numpy", "matplotlib", "python_executable"):
            if env[k] != manifest["environment"][k]:
                problems.append(f"environment {k}: {env[k]} != frozen {manifest['environment'][k]}")
    if manifest.get("contains_scientific_metrics"):
        problems.append("freeze manifest claims to contain scientific metrics")
    if problems:
        raise FreezeError("freeze verification failed:\n  " + "\n  ".join(problems))
    manifest["_manifest_sha256"] = _sha256(manifest_path)
    return manifest


def verify_data_against_freeze(manifest, provider):
    problems = []
    if provider.file_hashes != manifest["data_file_sha256"]:
        problems.append("MNIST training file hashes differ from freeze")
    if provider.split_hashes != manifest["split_sha256"]:
        problems.append("split hashes differ from freeze")
    if problems:
        raise FreezeError("; ".join(problems))
