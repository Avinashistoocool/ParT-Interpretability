"""Immutable production source access for an independently authorized rerun."""
import hashlib
import subprocess
import sys
import types
from pathlib import Path

REV = "cbf55f2e35e4341578cf66aeac1153957f8e6c2b"
NETWORK = {
    "part": "6c10be384d76a359cab8998f66ed66d7a166e7518768e447af73f0fc7e0c6443",
    "gds-v3": "f67bfbd07eb3b19c7c5c771807bc38b3fce59dc6e7a8cf6d50537061d6d92e3c",
}
RECIPE = "1e57458fa6997ae36666797b506acfa24aa2947fad5ae1b19b2c3d7fabdc22d2"
RECIPE_MODULE = "31b67a72714bccce2a4f4e13f451ad723fd6b221c115afc3f12fc40b04643a28"


def frozen(path, expected, checkout):
    if checkout is None:
        raise ValueError("An authorized production checkout is required (--production-checkout)")
    source = subprocess.check_output(["git", "-C", str(checkout), "show", f"{REV}:{path}"])
    staged = source.replace(b"\n", b"\r\n")  # The recorded production stage used Windows CRLF.
    if hashlib.sha256(staged).hexdigest() != expected:
        raise ValueError(f"{path}: authenticated production digest mismatch")
    return source


def load_frozen_recipe(checkout):
    path = "gds_part_v3.py"
    source = frozen(path, RECIPE_MODULE, checkout)
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    mod = types.ModuleType("gds_part_v3")
    sys.modules[mod.__name__] = mod
    exec(compile(source, f"{REV}:{path}", "exec"), mod.__dict__)
    return mod


def checkout_path(value):
    if value is None:
        return None
    path = Path(value).resolve()
    if not path.is_dir():
        raise ValueError(f"Production checkout is not a directory: {path}")
    return path
