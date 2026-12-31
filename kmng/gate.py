import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import epoch50 as runner
from .epoch50 import METHODS, digest, embed, get_model, inputs, intervals, rank, verify_hash, write
from .source import checkout_path


def main():
    p = argparse.ArgumentParser(description="Post-confirmation inference-only identity Q/K intervention")
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--production-checkout", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--query-arrays", type=Path, help="Private NPZs for optional exact comparison; not required")
    args = p.parse_args()
    OUT = runner.OUT = args.private.resolve()
    runner.PRODUCTION = checkout_path(args.production_checkout)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    primary = OUT/"kmng-epoch50-confirm-results.json"
    provenance = json.loads(primary.with_name(primary.stem+"-manifest.json").read_text())
    verify_hash(primary, provenance["result_sha256"])
    selection = OUT/"kmng-epoch50-selection-private.json"
    verify_hash(selection, provenance["selection_sha256"])
    verify_hash(selection, runner.SELECTION)
    manifest = json.loads(selection.read_text())
    data = inputs(args.val, manifest)
    keys = manifest["rows"]
    slots, labels, banks = (np.array([r[k] for r in keys]) for k in ("slot","class","bank"))
    x, v = [a[np.arange(len(keys)), :, slots].astype(np.float64) for a in data[:2]]
    stable = np.array(sorted(range(len(keys)), key=lambda i:(keys[i]["shard"],keys[i]["entry"])))
    q = stable[banks[stable] == 0]
    evidence, embeddings = {}, {}
    for seed in (11,23,37):
        arm = f"gds-v3-s{seed}"
        print(f"Intervention {arm}", flush=True)
        model = get_model(arm, OUT/"kmng-weights-private", {"runs":provenance["weights"]})
        # Settle Weaver's eval trimmer and TorchScript profiling before comparing.
        embed(model,data,slots,args.device)
        baseline = embed(model,data,slots,args.device)
        counts = [0]*8

        def hook(i):
            def identity(_module, _inputs, output):
                counts[i] += 1
                return tuple(torch.ones_like(g) for g in output)
            return identity

        handles = [block.relational_gate.register_forward_hook(hook(i))
                   for i, block in enumerate(model.blocks)]
        try:
            neutral = embed(model,data,slots,args.device)
        finally:
            for h in handles:
                h.remove()
        restored = embed(model,data,slots,args.device)
        np.testing.assert_array_equal(baseline, restored)
        assert len(handles) == 8 and min(counts) == max(counts) > 0
        delta = np.linalg.norm(baseline-neutral,axis=1)
        evidence[arm] = {"raw_embeddings_restored_exactly":True,"gate_calls":counts,
                         "median_embedding_shift":float(np.median(delta))}
        embeddings[f"{arm}/on"], embeddings[f"{arm}/identity"] = baseline, neutral
        del model
    result = {}
    rng = np.random.default_rng(5011)
    for b in (1,2,3):
        r = stable[banks[stable] == b]
        pool, small, _, ranks = rank(q,r,x,v,embeddings)
        contrasts = {}
        def compare(prior):
            if prior is not None:
                for key, actual in (("query_rows",q),("reference_rows",r),("pool128",pool),("pool32",small)):
                    np.testing.assert_array_equal(prior[key],actual)
            for arm in evidence:
                for method in METHODS:
                    on, neutral = ((labels[r][ranks[f"{arm}/{mode}"][method]]==labels[q,None]).mean(1)
                                   for mode in ("on","identity"))
                    if prior is not None:
                        np.testing.assert_array_equal(prior[f"{arm}/{method}"],on)
                    if method.startswith("latent"):
                        contrasts[f"{arm}/identity_minus_on/{method}"] = neutral-on
                    else:
                        np.testing.assert_array_equal(neutral,on)
        if args.query_arrays:
            with np.load(args.query_arrays/f"kmng-epoch50-confirm-results-bank{b}-private.npz") as prior:
                compare(prior)
        else:
            compare(None)
        result[b] = intervals(contrasts,labels[q],10000,rng)
    write(OUT/"kmng-epoch50-gate-intervention.json", {
        "interpretation":"Inference reliance only; not a trained neutral-gate control",
        "primary_sha256":provenance["result_sha256"],"selection_sha256":provenance["selection_sha256"],
        "script_sha256":digest(Path(__file__)),"restoration":evidence,"banks":result})


if __name__ == "__main__":
    main()
