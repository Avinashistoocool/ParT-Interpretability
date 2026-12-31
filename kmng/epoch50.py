import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile

import awkward as ak
import numpy as np
from scipy.spatial.distance import cdist
import torch
import uproot
from weaver.utils.data.config import DataConfig
from weaver.utils.dataset import _preprocess

from .source import REV, NETWORK, RECIPE, checkout_path, load_frozen_recipe, frozen
from .verify import verify_hash


HERE = Path(__file__).resolve().parent
OUT = HERE / "private"
PRODUCTION = None
LOCK = "4f6f6f27d45d2af1c8df66d0d4de546aefea65c1bac80c9a4d561a5e1e4897e2"
SELECTION = "4a0d7e2781bcb730bb528bb3ed709395d7d613eb065c43494a31c6cfd6dd3b82"
RELEASE = "61e752f80d7c237d4b18b97705df416a8518dd9e3d5a78a8bbdeebadd787fec0"
CLASSES = ("QCD", "Hbb", "Hcc", "Hgg", "H4q", "Hqql", "Zqq", "Wqq", "Tbqq", "Tbl")
BLOCKS = ([0,1,2,3,4,15,16], [11,12,13,14], [5], [6,7,8,9,10])
METHODS = ("kinematic", "input17", "latent128", "latent_all", "input32", "latent32")
CONTRASTS = {"input17_minus_kinematic": ("input17","kinematic"),
             "latent128_minus_kinematic": ("latent128","kinematic"),
             "latent128_minus_input17": ("latent128","input17"),
             "latent32_minus_input32": ("latent32","input32")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_key(*fields):
    return hashlib.sha256("|".join(map(str, ("KMNG50-v1", *fields))).encode()).digest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def key_file(path, shard, entry):
    with path.open(newline="") as f:
        return {(r[shard], int(r[entry])) for r in csv.DictReader(f)}


def cfg():
    source = frozen("configs/JetClass_full_2925bdb.yaml", RECIPE, PRODUCTION)
    with tempfile.TemporaryDirectory() as loc:
        path = Path(loc) / "production.yaml"
        path.write_bytes(source)
        config = DataConfig.load(str(path), load_observers=False, load_reweight_info=False)
    assert tuple(config.label_value) == tuple("label_"+x for x in CLASSES)
    return config


def discovery_exclusions(audit):
    matched = OUT / "kmng-discovery-jet-keys-private.csv"
    verify_hash(matched, audit["mapping_sha256"])
    discovery = OUT / "discovery"
    released = discovery / "constituent_keys.csv"
    orig_views = json.loads((discovery/"metrics.json").read_text(encoding="utf-8"))
    exclude = key_file(matched, "validation_shard", "tree_entry") | key_file(released, "shard", "entry")
    for spec in orig_views["shards"].values():
        lo, hi = spec["entries"]
        exclude.update((spec["file"], i) for i in range(lo, hi+1))
    exclusions = "\n".join(f"{shard}\t{entry}" for shard,entry in sorted(exclude)).encode()
    return exclude, hashlib.sha256(exclusions).hexdigest()


def source_audit():
    private = OUT/"kmng-validation-source-audit.json"
    return json.loads((private if private.exists() else HERE/"manifests"/"selection.json").read_text())


def select(val, target):
    verify_hash(HERE/"protocol.md", LOCK)
    if target.exists():
        raise FileExistsError(f"Will not replace frozen selection: {target}")
    target.parent.mkdir(parents=True,exist_ok=True)
    audit = source_audit()
    exclude, exclusion_sha = discovery_exclusions(audit)
    picks = []
    for label, shard in enumerate(audit["shards"]):
        name = shard["name"]
        path = val/name
        verify_hash(path, shard["sha256"])
        with uproot.open(path) as root:
            tree = root["tree"]
            n = np.asarray(ak.num(tree["part_energy"].array(), axis=1))
        assert len(n) == shard["entries"]
        eligible = sorted((sha_key("split", name, i), i) for i,a in enumerate(n)
                          if a > 0 and (name,i) not in exclude)[:800]
        assert len(eligible) == 800
        for order, (_, i) in enumerate(eligible):
            slot = int.from_bytes(sha_key("particle", name, i), "big") % min(n[i].item(),128)
            picks.append({"shard":name,"entry":i,"slot":slot,"class":label,"bank":order//200})
    ids = {(r["shard"],r["entry"]) for r in picks}
    assert len(picks)==len(ids)==8000 and not ids & exclude
    write(target, {"protocol_sha256":LOCK, "validation":"_120 entry-disjoint fallback; not shard-disjoint",
                   "discovery_exclusions":len(exclude), "intersection":0,
                   "exclusion_sha256":exclusion_sha,
                   "shards":audit["shards"],"rows":picks})


def verify_selection(manifest):
    audit = source_audit()
    exclude, exclusion_sha = discovery_exclusions(audit)
    assert manifest["shards"] == audit["shards"] and manifest["exclusion_sha256"] == exclusion_sha
    keys = manifest["rows"]
    ids = {(r["shard"],r["entry"]) for r in keys}
    assert len(keys) == len(ids) == 8000 and not ids & exclude
    for label, shard in enumerate(manifest["shards"]):
        rows = [r for r in keys if r["shard"] == shard["name"]]
        assert len(rows) == 800
        assert all(r["class"] == label and 0 <= r["entry"] < shard["entries"]
                   and 0 <= r["slot"] < 128 for r in rows)
        assert [sum(r["bank"] == b for r in rows) for b in range(4)] == [200]*4


def inputs(val, manifest):
    assert manifest["protocol_sha256"] == LOCK and manifest["intersection"] == 0
    verify_selection(manifest)
    config = cfg()
    keys = manifest["rows"]
    k = ("pf_features","pf_vectors","pf_mask")
    blocks = []
    for shard in manifest["shards"]:
        name = shard["name"]
        path = val/name
        verify_hash(path, shard["sha256"])
        items = sorted((r["entry"],i,r) for i,r in enumerate(keys) if r["shard"]==name)
        pointers = np.array([entry for entry,_,_ in items])
        tree_start = 0
        with uproot.open(path) as f:
            for block in f["tree"].iterate(sorted(config.train_load_branches),step_size=5000):
                last = tree_start+len(block)
                l,r = np.searchsorted(pointers,[tree_start,last])
                if l != r:
                    sel = items[l:r]
                    batch, _ = _preprocess(block[pointers[l:r]-tree_start],config,
                                             {"training":True,"reweight":False,"shuffle":False})
                    idx = np.array([i for _,i,_ in sel])
                    labels = np.array([row["class"] for _,_,row in sel])
                    slots = np.array([row["slot"] for _,_,row in sel])
                    arrays = [batch["_"+s] for s in k]
                    np.testing.assert_array_equal(batch[config.label_names[0]], labels)
                    assert arrays[2][np.arange(len(idx)),0,slots].all()
                    blocks.append((idx,arrays))
                tree_start=last
    idx = np.concatenate([i for i,_ in blocks])
    assert np.array_equal(np.sort(idx),np.arange(len(keys)))
    sort = np.argsort(idx)
    result = [np.concatenate([a[j] for _,a in blocks])[sort] for j in range(len(k))]
    assert all(np.isfinite(a).all() for a in result)
    return result


def get_model(arm, root, audit=None):
    recipe = load_frozen_recipe(PRODUCTION)
    model = recipe.build_v3_model() if arm.startswith("gds-v3") else recipe.build_official_model()
    if arm == "released":
        path = OUT/"released"/"ParT_full.pt"
        expected = RELEASE
    else:
        path = root/arm/"net_epoch-49_state.pt"
        expected = audit["runs"][arm]["model_sha256"]
        family = arm.rsplit("-s",1)[0]
        net = "networks/gds_part_v3.py" if family == "gds-v3" else "networks/official_part_2925bdb.py"
        frozen(net, NETWORK[family], PRODUCTION)
    verify_hash(path,expected)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("mod."):v for k,v in state.items()},strict=True)
    return model.eval()


def embed(model, tensors, slots, device):
    model.to(device)
    capture = []
    handle = model.blocks[7].register_forward_hook(lambda m,i,out: capture.append(out))
    result = []
    try:
        with torch.inference_mode():
            lengths = tensors[2].sum(axis=(1,2))
            order = np.argsort(lengths, kind="stable")
            for indices in np.array_split(order, (len(order)+63)//64):
                if not len(indices):
                    continue
                size = int(lengths[indices].max())
                f,v,mask = (torch.from_numpy(a[indices, :, :size].copy()).to(device) for a in tensors)
                model(f, v=v, mask=mask.bool())
                assert len(capture) == 1
                z = capture.pop()[slots[indices],np.arange(len(indices))]
                result.append(z.cpu().numpy())
    finally:
        handle.remove()
    z=np.concatenate(result)[np.argsort(order)]
    assert z.shape==(len(slots),128) and np.isfinite(z).all()
    return z.astype(np.float64)


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def rank(q, r, x, v, model_data):
    p = np.column_stack((np.log(np.hypot(v[:,0],v[:,1])),x[:,15],x[:,16]))
    assert np.isfinite(p).all()
    circular = np.mean(np.exp(1j*p[r,2]))
    scale=np.array([*p[r,:2].std(0),np.sqrt(-2*np.log(np.clip(abs(circular),1e-300,1)))])
    scale[scale==0]=1
    delta=p[q,None]-p[r]
    delta[:,:,2]=wrap(delta[:,:,2])
    d=np.sum((delta/scale)**2,axis=2)
    pool=np.argsort(d,kind="stable")[:,:128]
    f=x.copy()
    f[:,16]=wrap(f[:,16]-np.angle(circular))
    widths=np.percentile(f[r],[25,75],axis=0)
    widths=widths[1]-widths[0]
    widths[widths==0]=1
    f-=np.median(f[r],axis=0)
    diff=f[q,None]-f[r[pool]]
    diff[:,:,16]=wrap(diff[:,:,16])
    diff[:,:,[*BLOCKS[0],*BLOCKS[1]]]/=widths[[*BLOCKS[0],*BLOCKS[1]]]
    d17=sum(np.mean(diff[:,:,g]**2,axis=2) for g in BLOCKS)/4
    stable=np.argsort(pool,axis=1,kind="stable")
    pool_id=np.take_along_axis(pool,stable,1)
    i17=np.take_along_axis(pool_id,np.argsort(np.take_along_axis(d17,stable,1),axis=1,kind="stable"),1)
    small=i17[:,:32]
    ranks={}
    for name,z in model_data.items():
        lat=cdist(z[q],z[r],metric="sqeuclidean")
        def restrict(p):
            p=np.sort(p,axis=1)
            return np.take_along_axis(p,np.argsort(np.take_along_axis(lat,p,1),axis=1,kind="stable"),1)[:,:15]
        ranks[name]={"kinematic":pool[:,:15],"input17":i17[:,:15],"input32":small[:,:15],
                     "latent128":restrict(pool),"latent32":restrict(small),
                     "latent_all":np.argsort(lat,axis=1,kind="stable")[:,:15]}
    return pool,small,d,ranks


def intervals(scores, labels, draws, rng):
    all_names=list(scores)
    stack=np.column_stack(list(scores.values()))
    groups=[np.flatnonzero(labels==i) for i in range(10)]
    means=[]
    class_report={}
    for i, ids in enumerate(groups):
        one=np.empty((draws,len(all_names)))
        for j in range(0,draws,100):
            block=min(100, draws-j)
            one[j:j+block]=stack[rng.choice(ids,(block,len(ids)))].mean(axis=1)
        means.append(one)
        ci=np.percentile(one,[2.5,97.5],axis=0).T
        class_report[CLASSES[i]]={n:{"mean":float(v),"ci95":c.tolist()}
                       for n,v,c in zip(all_names,stack[ids].mean(0),ci,strict=True)}
    ci=np.percentile(np.mean(means,axis=0),[2.5,97.5],axis=0).T
    return {"macro":{n:{"mean":float(v),"ci95":c.tolist()}
                     for n,v,c in zip(all_names,stack.mean(0),ci,strict=True)},
            "by_class":class_report}


def evaluate(tensors, manifest, model_data, result, smoke, query_arrays=False):
    keys=manifest["rows"]
    labels=np.array([r["class"] for r in keys])
    slots=np.array([r["slot"] for r in keys])
    banks=np.array([r["bank"] for r in keys])
    x,v=[a[np.arange(len(keys)),:,slots].astype(np.float64) for a in tensors[:2]]
    stable=sorted(range(len(keys)),key=lambda i:(keys[i]["shard"],keys[i]["entry"]))
    q=np.array([i for i in stable if banks[i]==0])
    rng_boot=np.random.default_rng(5011)
    rng_perm=np.random.default_rng(5012)
    reports={}
    example=[]
    for b in (1,2,3):
        r=np.array([i for i in stable if banks[i]==b])
        y, yr=labels[q], labels[r]
        pool,small,d,ranks=rank(q,r,x,v,model_data)
        arrays={}
        select_contrasts={}
        for name, rr in ranks.items():
            for method, ids in rr.items():
                arrays[f"{name}/{method}"]=(yr[ids]==y[:,None]).mean(1)
            for contrast,(a,c) in CONTRASTS.items():
                ka,kc=f"{name}/{a}",f"{name}/{c}"
                arrays[f"{name}/{contrast}"]=arrays[ka]-arrays[kc]
                select_contrasts[f"{name}/{contrast}"]=(rr[a],rr[c])
            if not smoke:
                old=arrays[f"{name}/latent128_minus_kinematic"]
                for comparison in ("latent128_minus_input17","latent32_minus_input32"):
                    new=arrays[f"{name}/{comparison}"]
                    for ix in np.flatnonzero((old*new<0)|((old>0)&(new==0))):
                        example.append((0 if old[ix]*new[ix]<0 else 1,name.rsplit("-s",1)[0],
                                        int(name.rsplit("-s",1)[1]),b,int(ix),comparison,
                                        float(old[ix]),float(new[ix]),int((yr[pool[ix]]==y[ix]).sum()),
                                        int((yr[small[ix]]==y[ix]).sum()),
                                        float(np.sqrt(d[ix,pool[ix,0]])),float(np.sqrt(d[ix,pool[ix,-1]])),
                                        {m:int((yr[ids[ix]]==y[ix]).sum()) for m,ids in rr.items()}))
        if not smoke:
            for seed in (11,23,37):
                for name in (*METHODS,*CONTRASTS):
                    arrays[f"paired-s{seed}/{name}"]=arrays[f"gds-v3-s{seed}/{name}"]-arrays[f"part-s{seed}/{name}"]
        composition={}
        for name,ids in {"128":pool,"32":small}.items():
            count=(yr[ids]==y[:,None]).sum(1)
            composition[name]={cls:{"mean_matches":float(count[y==j].mean()),
                                    "mean_ceiling":float(np.minimum(15,count[y==j]).mean()/15),
                                    "mean_reference_composition":np.bincount(yr[ids[y==j]].ravel(),minlength=10).astype(float).tolist()}
                               for j,cls in enumerate(CLASSES)}
            for stats in composition[name].values():
                stats["mean_reference_composition"]=[n/200 for n in stats["mean_reference_composition"]]
        # A weighted jet incidence matrix avoids constructing 15-neighbor labels per permutation.
        n_perm=20 if smoke else 1000
        bank_perms=np.stack([rng_perm.permutation(yr) for _ in range(n_perm)])
        perms={}
        for name,(lhs,rhs) in select_contrasts.items():
            mat=np.zeros((len(r),10))
            for ids,s in ((lhs,1),(rhs,-1)):
                np.add.at(mat,(ids.flatten(),np.repeat(y,15)),s/(15*len(q)))
            perms[name]=mat[np.arange(len(r)),bank_perms].sum(1)
        if not smoke:
            for seed in (11,23,37):
                for name in CONTRASTS:
                    perms[f"paired-s{seed}/{name}"]=perms[f"gds-v3-s{seed}/{name}"]-perms[f"part-s{seed}/{name}"]
        report=intervals(arrays,y,200 if smoke else 10000,rng_boot)
        report["pool_composition"]=composition
        report["permutation"]={n:{"null_mean":float(s.mean()),"null_ci95":np.percentile(s,[2.5,97.5]).tolist(),
                                  "two_sided_tail_fraction":float((1+(abs(s)>=abs(arrays[n].mean())).sum())/(len(s)+1))}
                               for n,s in perms.items()}
        reports[str(b)]=report
        if not smoke and query_arrays:
            np.savez_compressed(result.with_name(result.stem+f"-bank{b}-private.npz"),
                                query_rows=q, reference_rows=r, pool128=pool,pool32=small,**arrays)
        print(f"Bank {b} scored",flush=True)
    spread={}
    def summary(v):
        return {"values":v,"range":[min(v),max(v)],"sample_sd":float(np.std(v,ddof=1))}
    if not smoke:
        for cls in ("macro",*CLASSES):
            def metric(bank, key):
                base=reports[str(bank)]
                return (base["macro"] if cls=="macro" else base["by_class"][cls])[key]["mean"]
            spread[cls]={method:{"across_seeds_by_bank":{b:summary([metric(b,f"paired-s{s}/{method}") for s in (11,23,37)]) for b in (1,2,3)},
                                 "across_banks_by_seed":{s:summary([metric(b,f"paired-s{s}/{method}") for b in (1,2,3)]) for s in (11,23,37)}}
                         for method in (*METHODS,*CONTRASTS)}
    chosen=None
    if example:
        priority,arm,seed,b,ix,contrast,old,new,n128,n32,dnear,dfar,counts=min(
            example,key=lambda record:record[:6])
        chosen=dict(kind="strict reversal" if priority==0 else "strict gain becomes zero",
                    arm=arm,seed=seed,bank=b,query_ordinal=ix,contrast=contrast,latent_minus_kinematic=old,
                    revised_contrast=new,matches128=n128,matches32=n32,
                    query_class=CLASSES[labels[q[ix]]],relevant_in_top15=counts,
                    kinematic_distance_range=[dnear,dfar])
    payload = {"status":"software smoke on released ParT; not evidence" if smoke else "epoch 50 confirmation",
               "banks":reports,"seed_bank_spread":spread}
    if query_arrays and chosen is not None:
        payload["example"] = chosen
    write(result, payload)


def main():
    global OUT, PRODUCTION
    p=argparse.ArgumentParser(description="KMNG epoch-50 evaluation; raw identity/arrays are opt-in private only")
    p.add_argument("mode",choices=("freeze","smoke","confirm"))
    p.add_argument("--val",type=Path,required=True)
    p.add_argument("--private",type=Path,required=True,help="Authorized private working directory (not a public output)")
    p.add_argument("--production-checkout",type=Path,required=True,help="Authorized checkout containing immutable production commit")
    p.add_argument("--selection",type=Path)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--query-arrays",action="store_true",help="Explicitly write private per-query NPZs and example; never publish")
    a=p.parse_args()
    OUT=a.private.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    PRODUCTION=checkout_path(a.production_checkout)
    selection=a.selection or OUT/"kmng-epoch50-selection-private.json"
    torch.set_num_threads(3)
    verify_hash(HERE/"protocol.md",LOCK)
    if a.mode=="freeze":
        select(a.val,selection)
        verify_hash(selection,SELECTION)
        return
    verify_hash(selection,SELECTION)
    manifest=json.loads(selection.read_text())
    smoke=a.mode=="smoke"
    root=OUT/"kmng-weights-private"
    audit=None
    if not smoke:
        from .verify import audit as verify
        audit=verify(json.loads((OUT/"kmng-authenticated-digests.json").read_text()),root)
        write(OUT/"kmng-final-checkpoint-audit.json",audit)
    data=inputs(a.val,manifest)
    slots=np.array([r["slot"] for r in manifest["rows"]])
    arms=["released"] if smoke else [f"{m}-s{s}" for m in ("part","gds-v3") for s in (11,23,37)]
    z={}
    for arm in arms:
        print(f"Extracting {arm}",flush=True)
        model=get_model(arm,root,audit)
        z[arm]=embed(model,data,slots,a.device)
        del model
    result=OUT/f"kmng-epoch50-{a.mode}-results.json"
    evaluate(data,manifest,z,result,smoke,query_arrays=a.query_arrays)
    write(result.with_name(result.stem+"-manifest.json"),{"result_sha256":digest(result),
          "selection_sha256":digest(selection),"protocol_sha256":LOCK,
          "weights":RELEASE if smoke else audit["runs"],
          "environment":{key:importlib.metadata.version(key) for key in
                         ("weaver-core","torch","numpy","scipy","uproot","awkward")},
          "device":a.device,"masks":"production valid-key masks",
          "script_sha256":digest(Path(__file__))})


if __name__=="__main__":
    main()
