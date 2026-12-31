import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import torch


REV = "cbf55f2e35e4341578cf66aeac1153957f8e6c2b"
NETWORK = {
    "part": "6c10be384d76a359cab8998f66ed66d7a166e7518768e447af73f0fc7e0c6443",
    "gds-v3": "f67bfbd07eb3b19c7c5c771807bc38b3fce59dc6e7a8cf6d50537061d6d92e3c",
}
RECIPE = "1e57458fa6997ae36666797b506acfa24aa2947fad5ae1b19b2c3d7fabdc22d2"
RUNS = {(arm, seed) for arm in NETWORK for seed in (11, 23, 37)}
STREAM = ("sample_order_sha256", "valid_sample_order_sha256", "train_jets", "valid_jets", "class_distribution")


def verify_hash(path, expected):
    with path.open("rb") as stream:
        found = hashlib.file_digest(stream, "sha256").hexdigest()
    if not re.fullmatch(r"[a-f0-9]{64}", expected) or found != expected:
        raise ValueError(f"{path.name}: authenticated digest mismatch")
    return found


def verify_history(history, steps, val_steps):
    if [r["epoch"] for r in history] != list(range(1, 51)):
        raise ValueError("Missing or out-of-order epoch history")
    updates = []
    for r in history:
        backoffs = r["amp_backoffs"]
        skips = [b["batch"] for b in backoffs]
        if (r["attempted_steps"] != steps or r["successful_updates"] != steps-len(skips)
                or skips != sorted(set(skips)) or any(not 1 <= b <= steps for b in skips)
                or not all(math.isfinite(b["scale_before"]) for b in backoffs)
                or (r["train_jets"], r["valid_jets"]) != (steps*512, val_steps*512)
                or sum(r["class_distribution"].values()) != r["valid_jets"]
                or not all(re.fullmatch(r"[a-f0-9]{64}", r[f]) for f in STREAM[:2])):
            raise ValueError(f"Invalid order/count/backoff evidence at epoch {r['epoch']}")
        updates.append(r["successful_updates"])
    return updates


def audit(manifest, directory):
    if manifest["production_commit"] != REV:
        raise ValueError("Wrong immutable production source")
    records = manifest["runs"]
    if len(records) != 6 or {(r["arm"], r["seed"]) for r in records} != RUNS:
        raise ValueError("Exactly six declared paired runs required")
    reports, histories = {}, {}
    for r in records:
        arm, seed = r["arm"], r["seed"]
        name = f"{arm}-s{seed}"
        run = directory / name
        model = run / "net_epoch-49_state.pt"
        resume = run / "resume_epoch_50.pt"
        model_hash = verify_hash(model, r["model_sha256"])
        resume_hash = verify_hash(resume, r["resume_sha256"])
        weight = torch.load(model, map_location="cpu", weights_only=True)
        # Permit RNG objects only after verifying the trusted immutable resume digest.
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        contract, history = saved["contract"], saved["history"]
        expected = {"arm": arm, "seed": seed, "epochs": 50, "batch_size": 512, "ema": False,
                    "held_out_test": False, "weaver_core": "0.4.17", "network_sha256": NETWORK[arm],
                    "data_config_sha256": RECIPE}
        if (saved["schema_version"] != 4 or saved["epoch"] != 50 or saved["completed_epoch"] != 50
                or saved["phase"] != "train" or saved["pending_metrics"] is not None
                or any(contract[k] != v for k,v in expected.items())):
            raise ValueError(f"{name}: wrong completion/authenticated model contract")
        if weight.keys() != saved["model"].keys() or any(
                not torch.isfinite(v).all() or v.dtype != saved["model"][k].dtype
                or not torch.equal(v, saved["model"][k]) for k,v in weight.items()):
            raise ValueError(f"{name}: model-only/resume tensor mismatch or nonfinite weights")
        steps = contract["steps_per_epoch"]
        updates = verify_history(history, steps, contract["validation_steps"])
        if saved["attempted_steps"] != 50*steps or saved["successful_updates"] != sum(updates):
            raise ValueError(f"{name}: counters disagree with history")
        histories[arm, seed] = history
        reports[name] = {"model_sha256": model_hash, "resume_sha256": resume_hash, "epoch": 50,
                         "updates_per_epoch": updates, "total_updates": sum(updates), "conditions": expected}
    for seed in (11,23,37):
        a,b = (histories[arm,seed] for arm in ("part","gds-v3"))
        for ra,rb in zip(a,b,strict=True):
            if any(ra[f] != rb[f] for f in STREAM):
                raise ValueError(f"Seed {seed}: matched stream mismatch at epoch {ra['epoch']}")
    return {"production_commit": REV, "history_stream_match": True, "runs": reports,
            "warning": "Strict frozen-architecture load and independent shard identity are still required."}


def main():
    p = argparse.ArgumentParser(description="Verify six authorized exact-epoch artifacts, without scoring.")
    p.add_argument("--authenticated-manifest", type=Path, required=True)
    p.add_argument("--checkpoint-directory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads(a.authenticated_manifest.read_text(encoding="utf-8"))
    a.output.write_text(json.dumps(audit(manifest, a.checkpoint_directory), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
