"""Conservative package-only scan; it cannot prove an arbitrary file is safe."""
import json
from pathlib import Path

PRIVATE_FIELDS = {"rows", "query_rows", "reference_rows", "query_ordinal", "pool128", "pool32",
                  "event_id", "tree_entry", "constituent_ordinal", "identities", "per_query",
                  "query_scores", "embeddings", "raw_data", "example"}
PRIVATE_SUFFIXES = {".root", ".pt", ".pth", ".ckpt", ".npz", ".npy", ".parquet", ".h5", ".hdf5"}
PRIVATE_NAMES = ("private", "checkpoint", "constituent_keys", "selection-private", "jet-keys")


def scan(root):
    root = Path(root)
    errors = []
    if not root.is_dir():
        return [f"not a directory: {root}"]
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() in PRIVATE_SUFFIXES or any(n in relative.lower() for n in PRIVATE_NAMES):
            if path.name == "checkpoints.json":  # aggregate authenticated hashes, not weights
                pass
            else:
                errors.append(f"private artifact pattern: {relative}")
        if path.suffix.lower() != ".json":
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            errors.append(f"invalid JSON: {relative}: {exc}")
            continue
        def walk(item):
            if isinstance(item, dict):
                for key, val in item.items():
                    if key in PRIVATE_FIELDS:
                        errors.append(f"private field {key}: {relative}")
                    walk(val)
            elif isinstance(item, list):
                for val in item:
                    walk(val)
        walk(value)
    return errors
