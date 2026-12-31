"""Sanitize explicitly authorized aggregate evidence; never reads selection rows."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, required=True)
    a = p.parse_args()
    root = a.evidence
    manifest = read(root / "kmng-epoch50-confirm-results-manifest.json")
    results = read(root / "kmng-epoch50-confirm-results.json")
    gate = read(root / "kmng-epoch50-gate-intervention.json")
    audit = read(root / "kmng-final-checkpoint-audit.json")
    source = read(root / "kmng-validation-source-audit.json")
    # Inspect only aggregate metadata from the private selection, not its rows.
    selection = read(root / "kmng-epoch50-selection-private.json")
    if digest(root / "kmng-epoch50-confirm-results.json") != manifest["result_sha256"] or digest(root / "kmng-epoch50-selection-private.json") != manifest["selection_sha256"]:
        raise ValueError("Historical result/selection digest mismatch")
    if gate["primary_sha256"] != manifest["result_sha256"] or gate["selection_sha256"] != manifest["selection_sha256"]:
        raise ValueError("Gate provenance mismatch")
    assert results.pop("example", None) is not None
    assert set(gate) == {"interpretation", "primary_sha256", "selection_sha256", "script_sha256", "restoration", "banks"}
    write(HERE / "figures" / "aggregate.json", results)
    write(HERE / "figures" / "gate.json", gate)
    methods = ("kinematic", "input17", "latent128", "latent_all", "input32", "latent32")
    table = {}
    for method in methods:
        table[method] = {}
        for arm in ("part", "gds-v3"):
            cells = [results["banks"][str(b)]["macro"][f"{arm}-s{s}/{method}"]["mean"] for s in (11, 23, 37) for b in (1, 2, 3)]
            table[method][arm] = {"mean": sum(cells)/len(cells), "observed_range": [min(cells), max(cells)]}
        cells = [results["banks"][str(b)]["macro"][f"paired-s{s}/{method}"]["mean"] for s in (11, 23, 37) for b in (1, 2, 3)]
        table[method]["gds_minus_part"] = {"mean": sum(cells)/len(cells), "observed_range": [min(cells), max(cells)]}
    paired = {str(s): {str(b): results["banks"][str(b)]["macro"][f"paired-s{s}/latent128"] for b in (1, 2, 3)} for s in (11, 23, 37)}
    gate_table = {str(s): {str(b): gate["banks"][str(b)]["macro"][f"gds-v3-s{s}/identity_minus_on/latent128"] for b in (1, 2, 3)} for s in (11, 23, 37)}
    write(HERE / "figures" / "summary.json", {"unit": "fraction (multiply by 100 for percentage points)", "macro": table, "primary_paired": paired, "gate_identity_minus_on_128": gate_table})
    assert selection["intersection"] == 0 and selection["discovery_exclusions"] == 2256
    write(HERE / "manifests" / "selection.json", {"selection_sha256": manifest["selection_sha256"], "protocol_sha256": manifest["protocol_sha256"], "selection_policy": "private exact shard/entry/slot rows; never shipped", "query_jets": 2000, "reference_banks": 3, "jets_per_reference_bank": 2000, "jets_per_class_per_split": 200, "classes": 10, "distinct_source_keys": 8000, "discovery_exclusion_keys": selection["discovery_exclusions"], "discovery_exclusion_sha256": selection["exclusion_sha256"], "intersection": selection["intersection"], "validation": selection["validation"], "source_audit_sha256": digest(root / "kmng-validation-source-audit.json"), "shards": source["shards"], "discovery_mapping_sha256": source["mapping_sha256"], "discovery_keys_sha256": source["discovery_keys_sha256"]})
    assert audit["history_stream_match"] is True
    checkpoints = {name: {k: value[k] for k in ("model_sha256", "resume_sha256", "epoch", "total_updates", "conditions")} for name, value in audit["runs"].items()}
    write(HERE / "manifests" / "checkpoints.json", {"production_commit": audit["production_commit"], "history_stream_match": audit["history_stream_match"], "runs": checkpoints, "policy": "authorized custodian only; not included", "warning": audit["warning"]})
    historical = {k: v for k, v in manifest.items() if k != "weights"}
    historical.update({"gate_sha256": digest(root / "kmng-epoch50-gate-intervention.json"), "gate_script_sha256": gate["script_sha256"], "checkpoint_audit_sha256": digest(root / "kmng-final-checkpoint-audit.json"), "production_commit": audit["production_commit"], "hash_scope": "historical private inputs/outputs and historical script bytes; not adapted package scripts", "released_checkpoint_sha256": "61e752f80d7c237d4b18b97705df416a8518dd9e3d5a78a8bbdeebadd787fec0"})
    write(HERE / "manifests" / "run.json", historical)


if __name__ == "__main__":
    main()
