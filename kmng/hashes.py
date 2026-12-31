"""Generate/verify only package-local aggregate deliverables, never private files."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifests" / "artifact-hashes.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def contents():
    return {p.relative_to(HERE).as_posix(): digest(p) for p in sorted(HERE.rglob("*"))
            if p.is_file() and p != MANIFEST and "__pycache__" not in p.parts
            and p.suffix in {".py", ".md", ".json", ".txt"} and "private" not in p.parts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    actual = contents()
    if a.write:
        MANIFEST.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {len(actual)} package-local hashes")
        return
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if actual != expected:
        changed = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
        raise SystemExit("Package hash mismatch: " + ", ".join(changed))
    print(f"Verified {len(actual)} package-local hashes")


if __name__ == "__main__":
    main()
