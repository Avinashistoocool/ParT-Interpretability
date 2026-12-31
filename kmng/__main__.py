"""Package entry point; real evaluation is opt-in and never publishes artifacts."""
import argparse
import json
from pathlib import Path
import sys

from .privacy import scan


def synthetic(out):
    import numpy as np
    from .epoch50 import rank

    rng = np.random.default_rng(809)
    x = np.zeros((220, 17))
    v = np.ones((220, 4))
    z = rng.normal(size=(220, 128))
    q, r = np.arange(20), np.arange(20, 220)
    pool, small, _, ranks = rank(q, r, x, v, {"synthetic": z})
    labels = np.arange(220) % 10
    precision = (labels[r][ranks["synthetic"]["latent_all"]] == labels[q, None]).mean(1)
    out.mkdir(parents=True, exist_ok=True)
    report = {"kind": "synthetic only; not measured results", "seed": 809,
              "pool_shape": list(pool.shape), "nested_shape": list(small.shape),
              "synthetic_precision": precision.tolist()}
    (out / "synthetic.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


def main():
    p = argparse.ArgumentParser(description="KMNG reproducibility: aggregate artifacts and authorized evaluation")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("synthetic", help="run a deterministic synthetic-only numerical smoke (no data/checkpoints)").add_argument("--out", type=Path, required=True)
    sub.add_parser("privacy", help="scan aggregate deliverables for known private artifact patterns").add_argument("path", type=Path)
    sub.add_parser("hashes", help="verify public package-local hashes")
    for name in ("evaluate", "gate", "verify"):
        sub.add_parser(name, help="forward arguments to the corresponding real evaluator; use --help")
    if len(sys.argv) > 1 and sys.argv[1] in ("evaluate", "gate", "verify"):
        cmd = sys.argv.pop(1)
        if cmd == "evaluate":
            from .epoch50 import main as target
        elif cmd == "gate":
            from .gate import main as target
        else:
            from .verify import main as target
        target()
        return
    args = p.parse_args()
    if args.command == "hashes":
        from .hashes import main as target
        sys.argv = ["kmng hashes"]
        target()
    elif args.command == "synthetic":
        synthetic(args.out)
    elif args.command == "privacy":
        errors = scan(args.path)
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            raise SystemExit(1)
        print("Privacy scan passed (known artifact and field patterns only)")


if __name__ == "__main__":
    main()
